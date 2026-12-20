"""PyTorch interface of the engine: the same CUDA library and semantics as nablaengine.jax_ffi, on torch's current CUDA
stream."""
import ctypes
import hashlib
import json
import math
import os
import threading
from pathlib import Path

import numpy as np
from nablaengine.terrain import DEVICE_ORDER, TERRAIN_ABI

ITERATIONS, SUBSTEPS, CLAMP_KV, NORMAL = 10, 4, 0, 3
CLAMP_SOFT, GRAD_DECAY = 0.2, 1.0
DIAG = ("fwd_calls", "fwd_worlds", "fwd_unsupported_worlds", "fwd_iteration_limit_worlds", "tape_records",
        "refact_records", "nonconv_records", "singular_records", "bwd_calls", "bwd_rows", "nonfinite_rows",
        "nonfinite_qpos_rows", "nonfinite_qvel_rows", "nonfinite_ctrl_rows", "nonfinite_cotangent_rows",
        "replay_mismatch_worlds", "fwd_contact_overflow_worlds", "fwd_row_overflow_worlds")
OVERFLOW_CONTACTS, OVERFLOW_ROWS = 4, 16
_OVERFLOW_WARN = [os.environ.get("DK_OVERFLOW_WARN", "0") not in ("", "0")]
NONFINITE_QPOS, NONFINITE_QVEL, NONFINITE_CTRL, NONFINITE_COT, NONFINITE_SHIFT = 1, 2, 4, 8, 16
UPLOAD_ERR_FUSED_SMEM = -2
VARIANTS = tuple((kv, n) for kv in (0, 1, 2) for n in (0, 1, 2, 3))
FWD_UNIT = "dk_fwd"
ARTIFACT_VERSION = 1
SOURCES = ("cuda.py", "jax_ffi.py", "torch_ffi.py", "fixtures.py", "engines.py", "ccd.py", "terrain.py", "terrain_native.py",
           "g1_engine/*.py", "forest_engine/*.py",
           "model/*.py")


def _tag(v):
    return f"dk_kv{v[0]}_n{v[1]}"


_LOCK = threading.Lock()
_STATE = {}
_READY = set()
_BUILT = {}
_DIAG = {}
_DIAG_ON = [True]


def _err(msg, exc=TypeError):
    return exc(f"nablaengine.torch_ffi: {msg}")


TORCH_UNIT = r"""
#include <cuda_runtime.h>
// the diagnostic counters of jax_ffi's FFI unit (k_diag_fwd / k_diag_bwd, the same counts) into a caller's
// (NDIAG,) uint64 array: one launch per forward / backward instead of one elementwise kernel per count
@DEFINES@
// One lane per output link. Broadcast active contacts in table order. Never
// use atomics across warps (or worlds) to add forces on the same link.
template<bool Peak>
__global__ void reduce_links(int batch, const float* raw, const long long* slots, int npair, int ns, int nl,
                             int mc, int cw, int width, float* force, float* pos, float* normal) {
  const int lane = threadIdx.x & 31, link = 32 * blockIdx.y + lane;
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int b = Peak ? row : row / ns;
  if (b >= batch) return;
  const float* winner = nullptr;
  float best = -1.f;
  for (int s = Peak ? 0 : row % ns; s < (Peak ? ns : row % ns + 1); ++s) {
    const float* table = raw + (size_t)b * width + (size_t)s * mc * cw;
    float x = 0.f, y = 0.f, z = 0.f;
    for (int base = 0; base < mc; base += 32) {
      const int c = base + lane;
      const float* t = table + c * cw;
      const int p = c < mc ? (int)t[0] : -1;
      const long long slot = (unsigned)p < (unsigned)npair ? slots[p] : -1;
      const bool valid = slot >= 0 && slot < nl;
      float fx = valid ? t[8] : 0.f, fy = valid ? t[9] : 0.f, fz = valid ? t[10] : 0.f;
      unsigned mask = __ballot_sync(0xffffffffu, valid);
      while (mask) {
        int k = __ffs(mask) - 1;
        mask &= mask - 1;
        const int dst = __shfl_sync(0xffffffffu, (int)slot, k);
        const float a = __shfl_sync(0xffffffffu, fx, k);
        const float d = __shfl_sync(0xffffffffu, fy, k);
        const float e = __shfl_sync(0xffffffffu, fz, k);
        if (link == dst) {
          x += a; y += d; z += e;
          if (Peak) {
            const float mag = a*a + d*d + e*e;
            if (mag > best) { best = mag; winner = table + (base + k) * cw; }
          }
        }
      }
    }
    if (link < nl) {
      const size_t off = ((size_t)b * ns * nl + s * nl + link) * 3;
      force[off] = x; force[off+1] = y; force[off+2] = z;
    }
  }
  if (Peak && link < nl) {
    const size_t off = ((size_t)b * nl + link) * 3;
    for (int j = 0; j < 3; ++j) {
      pos[off+j] = winner ? winner[2+j] : 0.f;
      normal[off+j] = winner ? winner[5+j] : 0.f;
    }
  }
}
extern "C" int dk_torch_reduce_contacts(cudaStream_t st, int batch, const float* raw, const long long* slots,
                                        int npair, int ns, int nl, int mc, int cw, int width,
                                        float* force, float* pos, float* normal) {
  dim3 grid(((pos ? batch : batch * ns) + 3) / 4, (nl + 31) / 32);
  if (pos)
    reduce_links<true><<<grid,128,0,st>>>(batch,raw,slots,npair,ns,nl,mc,cw,width,force,pos,normal);
  else
    reduce_links<false><<<grid,128,0,st>>>(batch,raw,slots,npair,ns,nl,mc,cw,width,force,pos,normal);
  return (int)cudaGetLastError();
}
namespace {
__device__ __forceinline__ void diag_add(unsigned long long* d, int k, unsigned v) {
  __syncwarp();
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0 && v) atomicAdd(&d[k], (unsigned long long)v);
}
__device__ __forceinline__ bool all_finite(const float* x, int n) {
  bool ok = true;
  for (int i = 0; i < n; i++) ok &= isfinite(x[i]);
  return ok;
}
__global__ void k_tdiag_fwd(unsigned long long* d, int nw, int nsub, int iterations, const int* info,
                            const float* tape) {
  unsigned unsup = 0, lim = 0, refact = 0, nonconv = 0, sing = 0, ocon = 0, orow = 0;
  for (int w = blockIdx.x * blockDim.x + threadIdx.x; w < nw; w += gridDim.x * blockDim.x) {
    unsup += info[4 * w + 3] != 0;
    ocon += (info[4 * w + 3] & OVERFLOW_CONTACTS) != 0; orow += (info[4 * w + 3] & OVERFLOW_ROWS) != 0;
    lim += info[4 * w] >= iterations;
    if (tape)
      for (int k = 0; k < nsub; k++) {
        unsigned f = __float_as_uint(tape[((size_t)w * nsub + k) * REC_WORDS + OFF_FLAGS]);
        refact += (f & TAPE_REFACT) != 0; nonconv += (f & TAPE_NONCONV) != 0; sing += (f & TAPE_SINGULAR) != 0;
      }
  }
  diag_add(d, D_FWD_UNSUPPORTED_WORLDS, unsup); diag_add(d, D_FWD_ITERATION_LIMIT_WORLDS, lim);
  diag_add(d, D_REFACT_RECORDS, refact); diag_add(d, D_NONCONV_RECORDS, nonconv);
  diag_add(d, D_SINGULAR_RECORDS, sing);
  diag_add(d, D_FWD_CONTACT_OVERFLOW_WORLDS, ocon); diag_add(d, D_FWD_ROW_OVERFLOW_WORLDS, orow);
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    atomicAdd(&d[D_FWD_CALLS], 1ull); atomicAdd(&d[D_FWD_WORLDS], (unsigned long long)nw);
    if (tape) atomicAdd(&d[D_TAPE_RECORDS], (unsigned long long)nw * nsub);
  }
}
__global__ void k_tdiag_bwd(unsigned long long* d, int nw, const float* gq, const float* gv, const float* gu,
                            const float* cq, const float* cv, int* info, int gw) {
  unsigned rows = 0, rq = 0, rv = 0, ru = 0, rc = 0, rm = 0;
  for (int w = blockIdx.x * blockDim.x + threadIdx.x; w < nw; w += gridDim.x * blockDim.x) {
    unsigned b = (all_finite(gq + (size_t)w * NQ, NQ) ? 0u : (unsigned)NONFINITE_QPOS)
                 | (all_finite(gv + (size_t)w * NV, NV) ? 0u : (unsigned)NONFINITE_QVEL)
                 | (all_finite(gu + (size_t)w * gw, gw) ? 0u : (unsigned)NONFINITE_CTRL)
                 | (all_finite(cq + (size_t)w * NQ, NQ) && all_finite(cv + (size_t)w * NV, NV) ? 0u
                                                                                                : (unsigned)NONFINITE_COT);
    int f = info[w];
    info[w] = f | (int)(b << NONFINITE_SHIFT);
    rows += (b & 7u) != 0; rq += (b & NONFINITE_QPOS) != 0; rv += (b & NONFINITE_QVEL) != 0;
    ru += (b & NONFINITE_CTRL) != 0; rc += (b & NONFINITE_COT) != 0; rm += (f & ADJ_REPLAY_MISMATCH) != 0;
  }
  diag_add(d, D_NONFINITE_ROWS, rows); diag_add(d, D_NONFINITE_QPOS_ROWS, rq); diag_add(d, D_NONFINITE_QVEL_ROWS, rv);
  diag_add(d, D_NONFINITE_CTRL_ROWS, ru); diag_add(d, D_NONFINITE_COTANGENT_ROWS, rc);
  diag_add(d, D_REPLAY_MISMATCH_WORLDS, rm);
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    atomicAdd(&d[D_BWD_CALLS], 1ull); atomicAdd(&d[D_BWD_ROWS], (unsigned long long)nw);
  }
}
unsigned diag_grid(long long nw) { long long g = (nw + 255) / 256; return (unsigned)(g < 1 ? 1 : g > 160 ? 160 : g); }
}  // namespace
extern "C" int dk_torch_diag_fwd(cudaStream_t st, unsigned long long* d, int nw, int nsub, int iterations,
                                 const int* info, const float* tape) {
  k_tdiag_fwd<<<diag_grid(nw), 256, 0, st>>>(d, nw, nsub, iterations, info, tape);
  return (int)cudaGetLastError();
}
extern "C" int dk_torch_diag_bwd_width(cudaStream_t st, unsigned long long* d, int nw, const float* gq, const float* gv,
                                 const float* gu, const float* cq, const float* cv, int* info, int gw) {
  k_tdiag_bwd<<<diag_grid(nw), 256, 0, st>>>(d, nw, gq, gv, gu, cq, cv, info, gw);
  return (int)cudaGetLastError();
}
"""


def _torch_unit(m, rec_words=None):
    from nablaengine import engines
    E = engines.modules(m)
    g1_adjoint, g1_tape = E.adjoint, E.tape
    defs = [f"#define {k} {v}" for k, v in (
        ("NQ", m.nq), ("NV", m.nv), ("NU", m.nu), ("REC_WORDS", rec_words or g1_tape.rec_words(m)),
        ("OFF_FLAGS", g1_tape.layout(m)["flags"][0]), ("TAPE_REFACT", f"{g1_tape.FLAG_REFACT}u"),
        ("TAPE_NONCONV", f"{g1_tape.FLAG_NONCONV}u"), ("TAPE_SINGULAR", f"{g1_tape.FLAG_SINGULAR}u"),
        ("ADJ_REPLAY_MISMATCH", g1_adjoint.ADJ_REPLAY_MISMATCH), ("NONFINITE_QPOS", NONFINITE_QPOS),
        ("NONFINITE_QVEL", NONFINITE_QVEL), ("NONFINITE_CTRL", NONFINITE_CTRL), ("NONFINITE_COT", NONFINITE_COT),
        ("NONFINITE_SHIFT", NONFINITE_SHIFT), ("OVERFLOW_CONTACTS", OVERFLOW_CONTACTS),
        ("OVERFLOW_ROWS", OVERFLOW_ROWS))]
    defs += [f"#define D_{name.upper()} {i}" for i, name in enumerate(DIAG)]
    return TORCH_UNIT.replace("@DEFINES@", "\n".join(defs))


def cache_dir():
    """$DK_CACHE_DIR, else $XDG_CACHE_HOME/nablaengine, else ~/.cache/nablaengine (as jax_ffi.cache_dir)."""
    d = Path(os.environ.get("DK_CACHE_DIR") or Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
             / "nablaengine")
    d.mkdir(parents=True, exist_ok=True)
    return d


def sources_sha256():
    """sha256 over the package files the library is generated from (SOURCES, sorted by path) and the default model
    files (the .mjb and its meta.json of $DK_FIXTURES, else of the checkout's fixtures/mjlab or the packaged copy)
    where they are installed."""
    from nablaengine import _paths
    root = Path(__file__).resolve().parent
    files = sorted({f for pat in SOURCES for f in root.glob(pat)})
    fix = Path(os.environ.get("DK_FIXTURES") or _paths.default_fixtures())
    files += [f for f in (fix / "g1_train.mjb", fix / "g1_meta.json") if f.exists()]
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def build(arch, model_dir=None, model=None, foot_pairs=None, set_current=True, terrain=None, com_body=None,
          params=None, max_contacts=None, max_rows=None, motor_limits=None, contact_forces=False, actuator=None,
          contact_surrogate=False, foot_wrench=None, contact_frame=False, contact_grad=False, noslip_pairs=None,
          foot_normal=False, capacity_diag=False, sleeping=False, sleep_tol=1e-6, islands=False):
    """Generate and compile the library for the model and architecture arch (sm_XY) and write its artifact into the
    cache directory: the library libdk_g1_torch_<arch>_<key>.so (the CUDA runtime linked statically), the packed model
    constants (.npy) and the model facts (.json); returns the .json's path. Needs mujoco 3.17 and nvcc (CUDA 12.x), no
    torch and no JAX; cached (the same sources reuse the library). set_current: make it the architecture's artifact
    that init() loads by default (torch_<arch>_current.json); False for another model's, loaded by its path. terrain:
    a nablaengine.terrain.TerrainConfig for a terrain build (never made current; set_terrain() uploads the terrain).
    New native full-body forest builds default to z_cull=True. Set z_cull=False to opt out.
    com_body: the body that takes the per-world COM offset (as jax_ffi.init). params: per-world physics parameters
    (as jax_ffi.init; never made current). max_contacts, max_rows: the capacities per world (as jax_ffi.init; a build
    with them is never made current). actuator: an actuator model (nablaengine.actuators, as jax_ffi.init; never made
    current); motor_limits: its permanent alias. contact_forces: the contact table with the forces (as jax_ffi.init; a G1 build with them is never made
    current; "substeps", foot_wrench, contact_frame as jax_ffi.init). contact_surrogate: the backward's contact-gradient
    surrogates (as jax_ffi.init; never made current). contact_grad: the contact output's VJP (as jax_ffi.init; never
    made current). foot_normal: the foot / toe-weight contact words (as jax_ffi.init; never made current).
    capacity_diag: the forward info's capacity counts, info (B, 6) (as jax_ffi.init; never made current)."""
    import nablaengine
    from nablaengine import jax_ffi
    from nablaengine import actuators
    from nablaengine.params import as_params
    params, act = as_params(params), actuators.resolve(actuator, motor_limits, "torch_ffi.build")
    motor = act.motor if act is not None else None
    if params or act is not None:
        set_current = False
    from nablaengine import engines
    m, fp, com = jax_ffi._model(model_dir, model, foot_pairs, com_body)
    E = engines.modules(m)
    actuators.check_engine(act, E.forest, "torch_ffi.build")
    actuators.check_bam_build(act, "torch_ffi.build", terrain, params,
                              contact_forces or foot_wrench not in (None, False) or contact_frame)
    m = actuators.prepare_model(act, m)
    bam = act.bam if act is not None else None
    g1_kin, g1_step, g1_tape = E.kinematics, E.step, E.tape
    engines.require(m, fp, com, "torch_ffi.build")
    mc_in, mr_in, mc, nefc = jax_ffi.capacity(m, terrain, max_contacts, max_rows)
    if mc_in is not None or mr_in is not None:
        set_current = False
    cspec = jax_ffi.contact_spec(m, contact_forces, foot_wrench, contact_frame, terrain, foot_normal)
    if cspec is None and contact_grad:
        from nablaengine.g1_engine import contact_forces as _cf
        cspec = _cf.as_spec("last", None, False, terrain is not None, m)
    if cspec is not None:
        contact_forces = cspec
        set_current = False
    if contact_surrogate or contact_grad or capacity_diag or sleeping or islands:
        set_current = False
    nsp = jax_ffi._noslip_pairs(m, fp, noslip_pairs)
    if nsp is not None:
        set_current = False
    if terrain is not None and terrain.z_cull is None:
        from dataclasses import replace
        body = isinstance(terrain.geoms, str) and terrain.geoms == "body"
        terrain = replace(terrain, z_cull=bool(E.forest and terrain.mode == "native" and body))
    plan = jax_ffi.build_plan(m, fp, arch, terrain, com, params, mc_in, mr_in, motor, contact_forces,
                              **({"bam": bam} if bam is not None else {}),
                              **({"surrogate": True} if contact_surrogate else {}),
                              **({"contact_grad": True} if contact_grad else {}),
                              **({"noslip_pairs": nsp} if nsp is not None else {}),
                              capacity_diag=capacity_diag, sleeping=sleeping, sleep_tol=sleep_tol, islands=islands,
                              compact_grid=terrain is not None)
    if terrain is not None:
        from nablaengine import terrain as _terrain
        set_current = False
        tgeoms = [[int(g), int(p), int(f)] for g, p, f in _terrain.robot_terrain_geoms(m, fp, terrain.geoms)]
    units = {k: v for k, v in plan["units"].items() if k != "dk_ffi.cu"}
    defines = {k: v for k, v in plan["defines"].items() if k in units}
    unit_arch = {k: v for k, v in (plan["unit_arch"] or {}).items() if k in units}
    rec = jax_ffi._record_words(g1_tape, m, mc, terrain, mr_in, motor, bam, params, sleeping)
    units["dk_torch.cu"], defines["dk_torch.cu"] = _torch_unit(m, rec), []
    if capacity_diag:
        from nablaengine._optional import FOREST, load as _load
        _capd = _load("nablaengine.forest_engine", FOREST, "capacity_diag")
        units["dk_torch.cu"] = _capd.torch_unit(units["dk_torch.cu"])
    nov = terrain.velocity_words() + terrain.material_words() if terrain is not None else 0
    # The sign of nsub selects a per-substep ctrl without changing the launch ABI.
    # DK_CTRL_GW is the shared control gradient row width, including shared parameter gradients.
    schedule = E.forest and bam is None
    gw = m.nu + (params.width(m.nv) + 1 if params else 0) + nov
    for name in units:
        if schedule and name != "dk_torch.cu":
            defines[name] = [*defines.get(name, []), f"-DDK_CTRL_GW={gw}"]
    if unit_arch:
        adj = unit_arch.get(f"{_tag(VARIANTS[0])}.cu")
        if adj:
            unit_arch["dk_torch.cu"] = adj
    consts = np.ascontiguousarray(plan["consts"], np.float32)
    path, built, key = jax_ffi._build(units, defines, arch, None, consts, unit_arch or None, prefix="libdk_g1_torch")
    try:
        g1_kin.check_model(m)
        kin_error = None
    except AssertionError as e:
        kin_error = f"the model does not meet the kinematics outputs' assumptions ({e!r})"
    stem = path.with_suffix("")
    np.save(stem.with_suffix(".npy"), consts)
    meta = dict(artifact_version=ARTIFACT_VERSION, ctrl_schedule=schedule, engine=E.name, adj_stage=jax_ffi.adj_stage(E, m),
                com_layout=jax_ffi.com_layout(m, terrain, params), com_body=com, library=path.name, consts=stem.with_suffix(".npy").name, key=key,
                arch=arch, version=nablaengine.__version__, sources_sha256=sources_sha256(),
                terrain=terrain.key() if terrain is not None else None, terrain_abi=TERRAIN_ABI,
                compact_grid=terrain is not None,
                terrain_geoms=tgeoms if terrain is not None else None,
                com_words=(((g1_step.com_words(m) if E.forest else 3) + (terrain.com_words() - 3 if terrain is not None else 0))
                           + params.width(m.nv) + (2 + 3 * int(m.ntree) + int(m.nq) + int(m.nv) if sleeping == "persistent" else 0)),
                params=params.key() if params else None, param_words=params.width(m.nv) if params else 0,
                obj_vel_words=terrain.velocity_words() if terrain is not None else 0,
                obj_mat_words=terrain.material_words() if terrain is not None else 0,
                motor_limits=motor.key(m) if motor is not None else None,
                actuator=act.key(m) if act is not None else None, **jax_ffi._act_info(m, bam),
                clamp_implicit=(list(E.step.clamp_implicit()) if hasattr(E.step, "clamp_implicit") else None),
                tree_chol=jax_ffi._tree_chol_info(E, m),
                tree_chol_mode=os.environ.get("DK_TREE_CHOL") or "0",
                forest_tree_chol_mode=os.environ.get("DK_FOREST_TREE_CHOL") or "0",
                con_words=jax_ffi.con_words(m, contact_forces), contact_forces=jax_ffi.contact_info(m, cspec),
                contact_surrogate=bool(contact_surrogate), contact_grad=bool(contact_grad), noslip_pairs=list(nsp) if nsp is not None else None,
                sleeping=sleeping, sleep_tol=float(sleep_tol), islands=bool(islands),
                sleep_state_words=(2 + 3 * int(m.ntree) + int(m.nq) + int(m.nv) if sleeping == "persistent" else 0),
                ntree=int(m.ntree) if E.forest else 0,
                capacity_diag=bool(capacity_diag), info_words=6 if capacity_diag else 4,
                consts_sha256=hashlib.sha256(consts.tobytes()).hexdigest(), rec_words=rec,
                nq=m.nq, nv=m.nv, nu=m.nu, nbody=m.nbody,
                maxcon=mc, nefc=nefc, elliptic=bool(int(m.opt.cone) == 1),
                off_flags=int(g1_tape.layout(m)["flags"][0]), forward_unit=plan["forward_unit"],
                variants=[list(v) for v in VARIANTS], kinematics_error=kin_error, timestep=float(m.opt.timestep),
                foot_pairs=[int(p) for p in fp], arch_flags=plan["arch_flags"],
                forward_defines=plan["forward_defines"], built=built,
                forward="fused" if "-DDK_SPLIT=0" in plan["forward_defines"] else "split",
                forest_fused_mode=(os.environ.get("DK_FOREST_FUSED") or "0").strip(),
                default_model=model_dir is None and model is None)
    js = stem.with_suffix(".json")
    js.write_text(json.dumps(meta, indent=1) + "\n")
    _BUILT[str(js)] = (m, params)
    if set_current:
        (cache_dir() / f"torch_{arch}_current.json").write_text(json.dumps({"artifact": js.name}) + "\n")
    return js


def _artifact_path(arch, artifact):
    a = artifact or os.environ.get("DK_TORCH_ARTIFACT")
    if a:
        return Path(a)
    ptr = cache_dir() / f"torch_{arch}_current.json"
    return cache_dir() / json.loads(ptr.read_text())["artifact"] if ptr.exists() else None


def _stale(js, arch):
    if js is None or not js.exists():
        return "no artifact"
    meta = json.loads(js.read_text())
    # Reject incompatible artifacts even when selected via DK_TORCH_ARTIFACT
    # or the cache pointer. Rebuilding a default model could change the robot.
    if meta.get("artifact_version") != ARTIFACT_VERSION:
        raise _err(f"artifact {js}: expected artifact_version={ARTIFACT_VERSION}. Rebuild the artifact.", RuntimeError)
    if meta.get("terrain_abi") != TERRAIN_ABI:
        raise _err(f"artifact {js}: terrain_abi={meta.get('terrain_abi')}, expected {TERRAIN_ABI}. "
                   "Rebuild the artifact.", RuntimeError)
    required_fields = {"engine", "terrain", "actuator", "act_words", "act_layout", "bam", "contact_surrogate",
                       "contact_grad", "noslip_pairs", "contact_forces", "sleeping", "islands", "sleep_tol",
                       "capacity_diag", "info_words"}
    missing = required_fields.difference(meta)
    if missing:
        raise _err(f"artifact {js}: missing {', '.join(sorted(missing))}. Rebuild the artifact.", RuntimeError)
    schedule = meta["engine"] == "forest" and meta["bam"] is None
    for field, required in (("ctrl_schedule", schedule), ("compact_grid", meta["terrain"] is not None)):
        if meta.get(field) is not required:
            raise _err(f"artifact {js}: expected {field}={required}. Rebuild the artifact.", RuntimeError)
    if meta["arch"] != arch:
        return f"built for {meta['arch']}, the GPU is {arch}"
    if not (js.parent / meta["library"]).exists() or not (js.parent / meta["consts"]).exists():
        return "its library or constants file is missing"
    if meta.get("default_model") and meta["sources_sha256"] != sources_sha256():
        return "built from other package sources (the package changed since): rebuild it"
    want = "g1" if (os.environ.get("DK_ENGINE") or "").strip().lower() in ("tree", "g1") else "forest"
    if meta.get("default_model") and meta.get("engine", want) != want:
        return f"built for the {meta['engine']} engine, $DK_ENGINE selects the {want} engine"
    if meta.get("tree_chol_mode", "0") != (os.environ.get("DK_TREE_CHOL") or "0"):
        return f"built with DK_TREE_CHOL={meta.get('tree_chol_mode', '0')}, the environment has another value"
    fused = (os.environ.get("DK_FOREST_FUSED") or "0").strip()
    if fused not in ("0", "1"):
        raise _err(f"$DK_FOREST_FUSED={fused!r}: 0 or 1")
    if meta.get("forest_fused_mode", "0") != fused:
        return f"built with DK_FOREST_FUSED={meta.get('forest_fused_mode', '0')}, the environment has another value"
    if meta.get("forest_tree_chol_mode", "0") != (os.environ.get("DK_FOREST_TREE_CHOL") or "0"):
        return (f"built with DK_FOREST_TREE_CHOL={meta.get('forest_tree_chol_mode', '0')}, the environment has another "
                "value")
    return None


def init(device=None, artifact=None, model_dir=None, model=None, foot_pairs=None, terrain=None, com_body=None,
         params=None, max_contacts=None, max_rows=None, motor_limits=None, contact_forces=False, actuator=None,
         contact_surrogate=False, foot_wrench=None, contact_frame=False, contact_grad=False, noslip_pairs=None,
         foot_normal=False, capacity_diag=False, sleeping=False, sleep_tol=1e-6, islands=False):
    """Load the library and upload the model constants to device (default torch's current CUDA device); idempotent
    per device, one library per process. The library comes from an artifact (build()): artifact (a .json path),
    else $DK_TORCH_ARTIFACT, else the cache's current artifact for the GPU's architecture. Loading an artifact needs
    torch, NumPy and the NVIDIA driver only: no nvcc, mujoco or JAX. Without a usable artifact (none, or one of other
    package sources), init() builds one first (mujoco and nvcc needed then). model_dir / model / foot_pairs: another
    model than the default (as jax_ffi.init): built (or found in the cache) for it, not made current. Returns the
    artifact's facts (path, key, arch, sizes, ...; engine, adj_stage, com_body, com_layout as jax_ffi.init's, lists
    for tuples). The first call on a device synchronizes it once: call this
    before capturing a CUDA graph. terrain: a nablaengine.terrain.TerrainConfig: a terrain build (in progress;
    set_terrain() uploads the terrain data; raycast() measures it). params: per-world physics parameters
    (nablaengine.params.PhysicsParams or field names; com is then (B, info["com_words"]), as jax_ffi.init).
    max_contacts, max_rows: the contact and constraint-row capacity per world (as jax_ffi.init; info["maxcon"] /
    info["nefc"]). actuator: an actuator model (nablaengine.actuators, e.g. "unitree_g1"; as jax_ffi.init;
    info["actuator"], info["motor_limits"]); motor_limits: its permanent alias. contact_forces: the contact table with
    the forces (as jax_ffi.init; info["con_words"] 12; "substeps", foot_wrench, contact_frame as jax_ffi.init,
    info["contact_forces"]). contact_surrogate: the backward's contact-gradient surrogates
    (as jax_ffi.init; step / backward cone_mu=, impulse_clip=). contact_grad: the contact output's VJP (as
    jax_ffi.init: step(contacts=True) returns a differentiable contact output, backward(g_contacts=)). foot_normal:
    the foot / toe-weight contact words and contact_table()'s foot_normal (as jax_ffi.init). capacity_diag: the forward
    info's capacity counts, info (B, 6) (as jax_ffi.init; capacity_counts())."""
    import torch
    dev = _device_index(device)
    with _LOCK:
        if not _STATE:
            _load(torch, dev, artifact, model_dir, model, foot_pairs, terrain, com_body, params, max_contacts, max_rows,
                  motor_limits, contact_forces, actuator, contact_surrogate, foot_wrench, contact_frame, contact_grad, noslip_pairs,
                  foot_normal, capacity_diag, sleeping, sleep_tol, islands)
        elif (artifact is not None or model_dir is not None or model is not None or terrain is not None
              or params is not None or max_contacts is not None or max_rows is not None
              or motor_limits is not None or actuator is not None or contact_forces or contact_surrogate
              or foot_wrench not in (None, False) or contact_frame or contact_grad
              or noslip_pairs is not None or foot_normal or capacity_diag or sleeping or islands):
            raise _err("init(artifact / model ...) after the library is loaded: one library per process", RuntimeError)
        cc = torch.cuda.get_device_capability(dev)
        if f"sm_{cc[0]}{cc[1]}" != _STATE["info"]["arch"]:
            raise _err(f"cuda:{dev} is sm_{cc[0]}{cc[1]}, the loaded library is {_STATE['info']['arch']} (one "
                       "architecture per process)", RuntimeError)
        if dev not in _READY:
            _upload(dev)
        return _STATE["info"]


def _load(torch, dev, artifact, model_dir, model, foot_pairs, terrain=None, com_body=None, params=None,
          max_contacts=None, max_rows=None, motor_limits=None, contact_forces=False, actuator=None,
          contact_surrogate=False, foot_wrench=None, contact_frame=False, contact_grad=False, noslip_pairs=None,
          foot_normal=False, capacity_diag=False, sleeping=False, sleep_tol=1e-6, islands=False):
    cc = torch.cuda.get_device_capability(dev)
    arch = os.environ.get("DK_ARCH") or f"sm_{cc[0]}{cc[1]}"
    if (model_dir is not None or model is not None or terrain is not None or params or max_contacts is not None
            or (artifact is None and (sleeping or islands))
            or max_rows is not None or motor_limits is not None or actuator is not None or contact_forces
            or contact_surrogate or foot_wrench not in (None, False) or contact_frame or contact_grad
            or noslip_pairs is not None or foot_normal or capacity_diag):
        js = build(arch, model_dir, model, foot_pairs, set_current=False, terrain=terrain, com_body=com_body,
                   params=params, max_contacts=max_contacts, max_rows=max_rows, motor_limits=motor_limits,
                   contact_forces=contact_forces, actuator=actuator, contact_surrogate=contact_surrogate,
                   foot_wrench=foot_wrench, contact_frame=contact_frame, contact_grad=contact_grad,
                   noslip_pairs=noslip_pairs, **({"foot_normal": True} if foot_normal else {}),
                   capacity_diag=capacity_diag, sleeping=sleeping, sleep_tol=sleep_tol, islands=islands)
    else:
        js = _artifact_path(arch, artifact)
        why = _stale(js, arch)
        if why and artifact is not None:
            raise _err(f"artifact {js}: {why}", RuntimeError)
        if why:
            try:
                js = build(arch)
            except ImportError as e:
                raise _err(f"no usable artifact for {arch} ({why}), and building one needs mujoco 3.17 and nvcc: "
                           f"run `python -m nablaengine.torch_ffi build` where they are installed, or set "
                           f"DK_TORCH_ARTIFACT ({e})", RuntimeError) from e
    meta = json.loads(js.read_text())
    if (sleeping and (meta.get("sleeping") != sleeping or float(sleep_tol) != meta["sleep_tol"])) or (islands and not meta.get("islands")):
        raise ValueError("requested tree schedule does not match the artifact")
    consts = np.ascontiguousarray(np.load(js.parent / meta["consts"]), np.float32)
    if hashlib.sha256(consts.tobytes()).hexdigest() != meta["consts_sha256"]:
        raise _err(f"{meta['consts']} does not match its artifact {js}", RuntimeError)
    lib = ctypes.cdll.LoadLibrary(str(js.parent / meta["library"]))
    info = dict(meta, path=str(js.parent / meta["library"]), artifact=str(js))
    try:
        fns = _bind(lib, info)
    except AttributeError as e:
        raise _err(f"artifact {js}: missing native symbol ({e}). Rebuild the artifact.", RuntimeError) from e
    m, params = _BUILT.get(str(js), (None, None))
    _STATE.update(lib=lib, info=info, fns=fns, consts=consts, off_flags=int(meta["off_flags"]), m=m, params=params)
    import atexit
    atexit.register(_exit_report)
    _custom_ops()


_TERRAIN = {}


class _Bank(ctypes.Structure):
    _fields_ = [("rows", ctypes.c_void_p), ("ids", ctypes.c_void_p), ("count", ctypes.c_int)]


def set_terrain(terrain, device=None, cell=1.0, *, world_terrain_id=None, compact=True):
    """Upload one Terrain or, with terrain_bank=True, a sequence and contiguous CUDA int32 (B,) IDs.

    compact=False forces dense CSR for a reference measurement.
    The selector is borrowed. Update it in place between independent rollouts only.
    Keep the upload and IDs unchanged until the last corresponding backward finishes.
    """
    import torch
    from nablaengine import jax_ffi
    from nablaengine.terrain import device_pack
    dev = _device_index(device)
    init(dev)
    cfg = _STATE["info"].get("terrain")
    if not cfg:
        raise _err("set_terrain needs a terrain build: init(terrain=TerrainConfig(...))", RuntimeError)
    bank = cfg.get("terrain_bank")
    scenes = list(terrain) if isinstance(terrain, (list, tuple)) else [terrain]
    ids = world_terrain_id
    if bank:
        if ids is None or ids.ndim != 1 or not ids.numel() or not scenes:
            raise ValueError("terrain_bank needs nonempty terrains and world_terrain_id (B,)")
        _check("world_terrain_id", ids, ids.shape, dev, torch.int32)
        if ids.min().item() < 0 or ids.max().item() >= len(scenes):
            raise ValueError("world_terrain_id outside the terrain bank")
    elif len(scenes) != 1 or ids is not None:
        raise ValueError("build with TerrainConfig(terrain_bank=True) for multiple terrains")
    uploads, rows = [], []
    with torch.cuda.device(dev):
        for scene in scenes:
            packed = device_pack(scene, cell, z_cull=cfg.get("z_cull", False), compact=compact)
            jax_ffi._terrain_material_check(packed, _STATE["info"])
            packed["material"] = scene.material_upload(cfg)
            tens = {}
            for k in DEVICE_ORDER:
                x = np.ascontiguousarray(packed[k]).reshape(-1)
                tens[k] = torch.from_numpy(x if x.size else np.zeros(1, x.dtype)).to(f"cuda:{dev}")
            uploads.append(tens)
            rows.append([tens[k].data_ptr() for k in DEVICE_ORDER])
        table = None
        if bank:
            table = torch.tensor(rows, dtype=torch.int64, device=dev)
            ptrs = _Bank(table.data_ptr(), ids.data_ptr(), len(rows))
        else:
            ptrs = (ctypes.c_void_p * len(DEVICE_ORDER))(*rows[0])
        for f in _STATE["fns"]["set_terrain"]:
            _rc(f(dev, ctypes.byref(ptrs)), "the terrain upload")
        torch.cuda.synchronize(dev)
    _STATE["terrain_sand"] = packed["sand"]
    _TERRAIN[dev] = dict(uploads=uploads, ids=ids, table=table, scenes=scenes, cell=cell, compact=compact)


def _terrain_batch(dev, batch):
    if (_STATE["info"].get("terrain") or {}).get("terrain_bank"):
        if dev not in _TERRAIN or len(_TERRAIN[dev]["ids"]) != batch:
            raise ValueError("set_terrain world_terrain_id must match the batch size")
        return True
    return False





def grid_pattern(size=(1.0, 1.0), resolution=0.1, direction=(0.0, 0.0, -1.0), device=None):
    """(offsets (N, 3), directions (N, 3)) of a grid of parallel rays in the frame, as mjlab's
    GridPatternCfg(size, resolution, direction).generate_rays."""
    import torch
    x = torch.arange(-size[0] / 2, size[0] / 2 + resolution * 0.5, resolution, device=device, dtype=torch.float32)
    y = torch.arange(-size[1] / 2, size[1] / 2 + resolution * 0.5, resolution, device=device, dtype=torch.float32)
    gx, gy = torch.meshgrid(x, y, indexing="xy")
    off = torch.zeros((gx.numel(), 3), device=device, dtype=torch.float32)
    off[:, 0], off[:, 1] = gx.flatten(), gy.flatten()
    d = torch.tensor(direction, device=device, dtype=torch.float32)
    return off, (d / d.norm()).unsqueeze(0).expand(gx.numel(), 3).clone()


def _yaw_rotation(rot):
    import torch
    x = rot[:, :, 0].clone()
    x[:, 2] = 0
    xn = x.norm(dim=1)
    sing = xn < 0.1
    if sing.any():
        y = rot[:, :, 1].clone()
        y[:, 2] = 0
        y = y / y.norm(dim=1).clamp(min=1e-6).unsqueeze(-1)
        xy = torch.zeros_like(y)
        xy[:, 0], xy[:, 1] = y[:, 1], -y[:, 0]
        x[sing] = xy[sing]
        xn[sing] = 1.0
    x = x / xn.clamp(min=1e-6).unsqueeze(-1)
    out = torch.zeros((rot.shape[0], 3, 3), device=rot.device, dtype=rot.dtype)
    out[:, 0, 0], out[:, 1, 0], out[:, 0, 1], out[:, 1, 1], out[:, 2, 2] = x[:, 0], x[:, 1], -x[:, 1], x[:, 0], 1
    return out


def raycast(pos, rot, offsets, directions, alignment="base", max_distance=10.0, *,
            objects=None, com=None, scene=None, robot=None, xpos=None, xquat=None, return_ids=False):
    """Height scan / depth rays against the terrain of a terrain build (set_terrain), as mjlab's RayCastSensor: rays
    from the frame at pos (B, 3) with rotation rot (B, 3, 3; e.g. a body's from kinematics()), pattern offsets and unit
    directions (N, 3) in the frame (grid_pattern), alignment "base" (the frame's rotation), "yaw" (its yaw only) or
    "world" (none). Returns dict(distances (B, N): to the nearest terrain hit, -1 for none or beyond max_distance,
    normals_w (B, N, 3): its world normal (0 for none), hit_pos_w (B, N, 3): the hit (the ray origin for none)).
    Static by default. Pass objects (B,K,15) or packed com for slots. Pass sensors.torch_rays.BodyScene
    with xpos and xquat for moving MJCF geometry. Extended calls also return geom_ids (raycore categories,
    6 << 24 plus original geom ID for BodyScene). Warm up once outside graph capture. Forward only."""
    import torch
    dev = _device_index(pos.device)
    init(dev)
    if "terrain_rays" not in _STATE["fns"]:
        raise _err("raycast needs a terrain build: init(terrain=TerrainConfig(...)) and set_terrain()", RuntimeError)
    if alignment == "base":
        R = rot
    elif alignment == "yaw":
        R = _yaw_rotation(rot)
    elif alignment == "world":
        R = torch.eye(3, device=rot.device, dtype=rot.dtype).unsqueeze(0).expand(rot.shape[0], -1, -1)
    else:
        raise ValueError(f"alignment {alignment!r}: 'base', 'yaw' or 'world'")
    B, N = pos.shape[0], offsets.shape[0]
    bank = _terrain_batch(dev, B)
    origins = (pos.unsqueeze(1) + torch.einsum("bij,nj->bni", R, offsets)).contiguous()
    rays = torch.einsum("bij,nj->bni", R, directions).contiguous()
    gid = None
    if objects is not None or com is not None or scene is not None or robot is not None or return_ids:
        from nablaengine.sensors.raycore import ID_MASK
        from nablaengine.sensors.torch_rays import SceneRays
        if com is not None:
            if objects is not None:
                raise ValueError("Supply objects or com, not both")
            _check("com", com, (B, _com_words()), dev)
            start, width = _STATE["info"]["com_layout"].get("objects", (0, 0))
            objects = com[:, start:start+width].reshape(B, width // 15, 15)
        data = _TERRAIN.get(dev)
        if data is None:
            raise ValueError("set_terrain before casting extended rays")
        with torch.no_grad(), torch.cuda.device(dev):
            if "rays" not in data:
                data["rays"] = SceneRays(pos.device, _uploaded=data)
            args = (pos, R, offsets, directions, max_distance)
            dist, gid, nrm = data["rays"].cast(*args, objects=objects, normals=True)
            if robot is not None:
                d, mesh, normal = robot.cast(*args, xpos=xpos, xquat=xquat, normals=True)
                closer = (d >= 0) & ((dist < 0) | (d < dist))
                gid = torch.where(closer, mesh, gid)
                dist = torch.where(closer, d, dist)
                nrm = torch.where(closer[..., None], normal, nrm)
            if scene is not None:
                d, slot, normal = scene.rays.cast(*args, objects=scene.slots(xpos, xquat), normals=True)
                closer = (d >= 0) & ((dist < 0) | (d < dist))
                body_ids = scene.geom_ids[slot.clamp_min(0) & ID_MASK]
                gid = torch.where(closer, (6 << 24) + body_ids, gid)
                dist = torch.where(closer, d, dist)
                nrm = torch.where(closer[..., None], normal, nrm)
    else:
        dist = torch.empty((B, N), dtype=torch.float32, device=pos.device)
        nrm = torch.empty((B, N, 3), dtype=torch.float32, device=pos.device)
        with torch.cuda.device(dev):
            st = torch.cuda.current_stream(dev).cuda_stream
            _rc(_STATE["fns"]["terrain_rays"](st, N if bank else B * N, origins.data_ptr(), rays.data_ptr(), float(max_distance),
                                              dist.data_ptr(), nrm.data_ptr(), *([B] if bank else [])), "the terrain rays")
    hit = dist >= 0
    hit_pos = torch.where(hit.unsqueeze(-1), origins + rays * dist.clamp(min=0).unsqueeze(-1), origins)
    result = dict(distances=dist, normals_w=nrm, hit_pos_w=hit_pos)
    if gid is not None:
        result["geom_ids"] = gid
    return result

def _device_index(device):
    import torch
    if device is None:
        return torch.cuda.current_device()
    d = torch.device(device)
    if d.type != "cuda":
        raise _err(f"device must be a CUDA device, got {d}")
    return torch.cuda.current_device() if d.index is None else d.index


def _bind(lib, info):
    vp, i32, f32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    fwd = info["forward_unit"]
    fns = dict(forward=getattr(lib, f"{fwd}_forward"), work_bytes=getattr(lib, f"{fwd}_work_bytes"),
               kin=getattr(lib, f"{fwd}_kinematics"), kin_vjp=getattr(lib, f"{fwd}_kinematics_vjp"))
    fns["forward"].argtypes = [vp, i32] + [vp] * 6 + [i32, i32] + [vp] * (9 if info.get("act_words") else 7)
    fns["work_bytes"].argtypes, fns["work_bytes"].restype = [i32], ctypes.c_longlong
    fns["kin"].argtypes = [vp, i32] + [vp] * 8
    fns["kin_vjp"].argtypes = [vp, i32] + [vp] * 12
    fns["adjoint"] = {}
    for v in VARIANTS:
        t = _tag(v)
        f = getattr(lib, f"{t}_adjoint")
        f.argtypes = ([vp, i32, i32] + [vp] * 9 + [vp, f32] + ([vp] * 3 if info.get("act_words") else [])
                      + ([f32, f32] if info.get("contact_surrogate") else [])
                      + ([vp] if info.get("contact_grad") else []))
        fns["adjoint"][v] = f
        sz = np.zeros(9, np.int64)
        getattr(lib, f"{t}_sizes").argtypes = [vp]
        getattr(lib, f"{t}_sizes")(sz.ctypes.data)
        want = (info["rec_words"], info["nq"], info["nv"], info["maxcon"], v[0], v[1], info["off_flags"])
        if tuple(int(x) for x in sz[2:9]) != tuple(int(x) for x in want):
            raise _err(f"unit {t}: compiled sizes {sz.tolist()} do not match the artifact {want}", RuntimeError)
    units = [_tag(v) for v in VARIANTS] + ([fwd] if fwd == FWD_UNIT else [])
    fns["upload"] = []
    for u in units:
        f = getattr(lib, f"{u}_upload")
        f.argtypes = [vp, vp]
        fns["upload"].append((u, f))
    if info.get("terrain"):
        fns["set_terrain"] = []
        for u in units:
            f = getattr(lib, f"{u}_set_terrain")
            f.argtypes = [i32, vp]
            fns["set_terrain"].append(f)
        fns["terrain_rays"] = getattr(lib, f"{units[0]}_terrain_rays")
        extra = [i32] if info["terrain"].get("terrain_bank") else []
        fns["terrain_rays"].argtypes = [vp, i32, vp, vp, f32, vp, vp] + extra
    fns["dk_torch_diag_fwd"] = lib.dk_torch_diag_fwd
    fns["dk_torch_diag_fwd"].argtypes = [vp, vp, i32, i32, i32, vp, vp]
    fns["dk_torch_diag_bwd_width"] = lib.dk_torch_diag_bwd_width
    fns["dk_torch_diag_bwd_width"].argtypes = [vp, vp, i32] + [vp] * 6 + [i32]
    fns["reduce_contacts"] = lib.dk_torch_reduce_contacts
    fns["reduce_contacts"].argtypes = [vp, i32, vp, vp] + [i32] * 6 + [vp] * 3
    return fns


def _upload(dev):
    import torch
    with torch.cuda.device(dev):
        if torch.cuda.is_current_stream_capturing():
            raise _err(f"the model constants are not on cuda:{dev} yet: call torch_ffi.init({dev}) before capturing a "
                       "CUDA graph", RuntimeError)
        st = torch.cuda.current_stream(dev)
        c = _STATE["consts"]
        for unit, f in _STATE["fns"]["upload"]:
            rc = f(c.ctypes.data, st.cuda_stream)
            if rc == UPLOAD_ERR_FUSED_SMEM:
                raise _err(f"DK_FOREST_FUSED=1: the fused forward's struct Sim exceeds the shared memory per block of "
                           f"cuda:{dev}; unset DK_FOREST_FUSED (the split forward)", RuntimeError)
            if rc:
                raise _err(f"constant upload of {unit} on cuda:{dev} failed ({rc})", RuntimeError)
        st.synchronize()
        _DIAG[dev] = torch.zeros(len(DIAG), dtype=torch.int64, device=f"cuda:{dev}")
    _READY.add(dev)


def _ready(t):
    dev = t.device.index
    if dev not in _READY:
        init(dev)
    return dev


def _on(dev):
    import contextlib
    import torch
    return contextlib.nullcontext() if torch.cuda.current_device() == dev else torch.cuda.device(dev)


def _on_input_device(fn):
    import functools

    @functools.wraps(fn)
    def run(first, *args):
        if getattr(first, "is_cuda", False):
            with _on(first.device.index):
                return fn(first, *args)
        return fn(first, *args)
    return run


def _ptr(t):
    return None if t is None else ctypes.c_void_p(t.data_ptr())


def _check(name, x, shape, dev, dtype=None):
    import torch
    dtype = dtype or torch.float32
    if not isinstance(x, torch.Tensor):
        raise _err(f"{name} must be a torch.Tensor, got {type(x).__name__}")
    if x.dtype != dtype or tuple(x.shape) != tuple(shape) or x.device.type != "cuda" or not x.is_contiguous():
        raise _err(f"{name} must be a contiguous {dtype} CUDA tensor {tuple(shape)}, got {x.dtype} {tuple(x.shape)} on "
                   f"{x.device}{'' if x.is_contiguous() else ' (not contiguous)'}")
    if dev is not None and x.device.index != dev:
        raise _err(f"{name} is on {x.device}, the other tensors on cuda:{dev}")


def _rc(rc, what):
    if rc:
        raise _err(f"{what} failed (CUDA error {rc})", RuntimeError)


def _soft(clamp_kv, clamp_soft):
    if int(clamp_kv) != 2:
        if clamp_soft is not None:
            raise _err(f"clamp_soft is the soft clamp's (clamp_kv=2), not clamp_kv={clamp_kv}", ValueError)
        return None
    d = float(CLAMP_SOFT if clamp_soft is None else clamp_soft)
    if not (math.isfinite(d) and d >= 0.0):
        raise _err(f"clamp_soft must be finite and >= 0, got {clamp_soft}", ValueError)
    return d


def _sur(cone_mu, impulse_clip):
    mu = float(np.float32(cone_mu or 0.0))
    if not (math.isfinite(mu) and mu >= 0.0):
        raise _err(f"cone_mu must be finite and >= 0, got {cone_mu}", ValueError)
    if impulse_clip is None:
        return mu, 0.0
    clip = float(np.float32(impulse_clip))
    if not clip > 0.0:
        raise _err(f"impulse_clip must be > 0 (None: off), got {impulse_clip}", ValueError)
    return mu, (0.0 if clip == math.inf else clip)


def sleep_state(com, *, reset=False, min_awake=10):
    """Views of persistent state in com; reset before an independent rollout.

    com is mutable in persistent forward calls. Keep one buffer per rollout;
    do not share it across concurrent streams. Backward only reads its physics
    parameters and the taped mask, so later state updates do not change replay.
    """
    if not _STATE or _STATE["info"].get("sleeping") != "persistent":
        raise ValueError('build with sleeping="persistent" first')
    if not isinstance(min_awake, int) or not 1 <= min_awake <= 1000000:
        raise ValueError("min_awake must be an integer in 1..1000000")
    import torch
    meta = _STATE["info"]
    _check("com", com, (com.shape[0], meta["com_words"]), _device_index(com.device))
    state = com[:, -meta["sleep_state_words"]:]
    if reset:
        state.zero_()
        state[:, 0] = min_awake
    n = meta["ntree"]
    return dict(counter=state[:, 2:2+n], island_bits=state[:, 2+n:2+3*n].view(torch.int32),
                min_awake=state[:, 0])


def _com_words():
    return int(_STATE["info"].get("com_words", 3)) if _STATE else 3


def _kin_lib():
    e = _STATE["info"].get("kinematics_error")
    if e:
        raise _err(e, ValueError)


def _forest_kin(x):
    if not _STATE:
        init(x.device if getattr(x, "is_cuda", False) else None)
    info = _STATE["info"]
    if info.get("engine") != "forest" or not info.get("kinematics_error"):
        return None
    if "dq" in _STATE:
        return _STATE["dq"]
    if "fixtures" in (info.get("com_layout") or {}):
        raise _err("the kinematics outputs of a model with per-world fixture placements are not available "
                   f"({info['kinematics_error']})", ValueError)
    if _STATE.get("m") is None:
        raise _err(f"{info['kinematics_error']}; the general kinematics (nablaengine.dyn_query) need the model: load "
                   "this library with init(model=..., ...) instead of a prebuilt artifact", ValueError)
    from nablaengine import dyn_query
    dq = dyn_query.torch_init(model=_STATE["m"], foot_pairs=info["foot_pairs"], com_body=info["com_body"],
                              params=_STATE["params"], com_layout=info["com_layout"])
    if int(dq["com_words"]) != _com_words():
        raise _err(f"the general kinematics take com rows of {dq['com_words']} floats, the step {_com_words()}",
                   RuntimeError)
    _STATE["dq"] = dyn_query
    return dyn_query


def _check_kin_inputs(qpos, qvel, com):
    dev = _ready(qpos)
    nq, nv, _, _, _ = _sizes()
    B = qpos.shape[0]
    for name, x, shape in (("qpos", qpos, (B, nq)), ("qvel", qvel, (B, nv)), ("com", com, (B, _com_words()))):
        _check(name, x, shape, dev)
    return dev


_LAST_CON = {}


def last_contacts(device=None):
    """The contacts of the last substep of the most recent forward / step on device (default the current one), as a
    dict of tensors over (B, maxcon): valid (pair >= 0), pair (the model's contact pair index; -1 past the world's
    contacts), dist, pos (world), normal (world, the contact frame's first axis); with the forest engine also force
    (the contact force in world coordinates, on the pair's second geom in the engine's geom order: the frame's normal
    points from the first geom to the second) and force_normal (its normal component, >= 0). Overwritten by the next
    forward on the device; not differentiable. None before any forward."""
    con = _LAST_CON.get(_device_index(device))
    return None if con is None else contact_table(con)


def contact_table(con, substeps=None):
    """The contact output of forward / step (contacts=True), (B, width), as last_contacts' dict (and as
    jax_ffi.contact_table: per-substep tables, foot wrenches, tangents, terrain element with those options)."""
    import torch
    from nablaengine.g1_engine import contact_forces as _cf
    out = _cf.decode(con, _STATE["info"], substeps, _STATE.get("terrain_sand"))
    out["pair"] = out["pair"].to(torch.int32)
    out["valid"] = out["pair"] >= 0
    return out


def reduce_contacts(raw_contacts, pair_to_slot, num_slots, substeps=SUBSTEPS, *, peaks=False):
    """Reduce a step(contacts=True) buffer to world forces (B,S,L,3).

    pair_to_slot is a contiguous int64 CUDA vector. Invalid pairs and slots
    outside [0,L) are ignored. peaks=True also returns peak_pos and peak_normal
    (B,L,3) of the individual contact with largest squared world force over S.
    First table entry wins ties. Empty links return zeros. Last-only tables
    require substeps=1. The CUDA kernel runs on the current stream. Differentiable
    inputs use Torch operations to preserve the contact VJP.
    """
    import torch
    dev = _ready(raw_contacts)
    info = _STATE["info"]
    mc, cw = info["maxcon"], info["con_words"]
    if cw < 12 or not 1 <= substeps <= 32 or not 1 <= num_slots <= 65535:
        raise ValueError("need force words, 1..32 substeps and 1..65535 link slots")
    if substeps != 1 and (info.get("contact_forces") or {}).get("mode") != "substeps":
        raise ValueError("multiple substeps require contact_forces='substeps'")
    B, L, S = raw_contacts.shape[0], num_slots, substeps
    _check("raw_contacts", raw_contacts, (B, _con_width(S)), dev)
    _check("pair_to_slot", pair_to_slot, (pair_to_slot.numel(),), dev, torch.int64)
    n = pair_to_slot.numel()
    if not (torch.is_grad_enabled() and raw_contacts.requires_grad):
        fn = _STATE["fns"]["reduce_contacts"]
        force = raw_contacts.new_empty((B, S, L, 3))
        pos = raw_contacts.new_empty((B, L, 3)) if peaks else None
        normal = torch.empty_like(pos) if peaks else None
        if B:
            with _on(dev):
                _rc(fn(torch.cuda.current_stream(dev).cuda_stream, B, _ptr(raw_contacts), _ptr(pair_to_slot),
                       n, S, L, mc, cw, raw_contacts.shape[1], _ptr(force), _ptr(pos), _ptr(normal)),
                    "contact reduction")
    else:
        table = raw_contacts[:, :S * mc * cw].reshape(B, S, mc, cw)
        pair = table[..., 0].long()
        slot = torch.cat((pair_to_slot, pair_to_slot.new_full((1,), L)))[pair.clamp(-1, n)]
        slot = torch.where((slot >= 0) & (slot < L), slot, L)
        xyz = []
        for component in table[..., 8:11].unbind(-1):
            out = table.new_zeros((B, S, L + 1))
            out.scatter_add_(2, slot, torch.where(slot < L, component, 0.))
            xyz.append(out[:, :, :L])
        force = torch.stack(xyz, -1)
        if peaks:
            slot = slot.reshape(B, S * mc)
            mag = table[..., 8:11].square().sum(-1).reshape(B, S * mc)
            top = mag.new_full((B, L + 1), -1.).scatter_reduce_(1, slot, mag, "amax")
            ids = torch.arange(S * mc, device=table.device)
            idx = torch.where(mag == top.gather(1, slot), ids, S * mc)
            first = slot.new_full((B, L + 1), S * mc).scatter_reduce_(1, slot, idx, "amin")[:, :L]
            selected = table.reshape(B, S * mc, cw).gather(
                1, first.clamp_max(S * mc - 1)[..., None].expand(-1, -1, cw))
            values = torch.where((first < S * mc)[..., None], selected[..., 2:8], 0.)
            pos, normal = values.split(3, dim=-1)
    result = dict(force_xyz=force)
    if peaks:
        result.update(peak_pos=pos, peak_normal=normal)
    return result


def _sizes():
    i = _STATE["info"]
    return i["nq"], i["nv"], i["nu"], i["nbody"], i["rec_words"]


def tape_bytes(nworld, substeps=SUBSTEPS, steps=1):
    """Bytes of the tapes of `steps` differentiated control steps."""
    if not _STATE:
        init()
    return 4 * _STATE["info"]["rec_words"] * substeps * nworld * steps



@_on_input_device
def _forward_impl(qpos, qvel, warm, ctrl, friction, com, iterations, substeps, tape, kinematics, act=None):
    import torch
    dev = _ready(qpos)
    if kinematics:
        _kin_lib()
    nq, nv, nu, nb, rec = _sizes()
    B = qpos.shape[0]
    _terrain_batch(dev, B)
    scheduled = isinstance(ctrl, torch.Tensor) and ctrl.ndim == 3
    if scheduled and not _STATE["info"]["ctrl_schedule"]:
        raise _err("scheduled forward requires a forest build without BAM", ValueError)
    for name, x, shape in (("qpos", qpos, (B, nq)), ("qvel", qvel, (B, nv)), ("warm", warm, (B, nv)),
                           ("ctrl", ctrl, (B, substeps, nu) if scheduled else (B, nu)),
                           ("friction", friction, (B,)), ("com", com, (B, _com_words()))):
        _check(name, x, shape, dev)
    aw = int(_STATE["info"].get("act_words", 0))
    if aw and act is None:
        raise _err(f"this build has the BAM servo model: pass its state act= (B, {aw}) float32 "
                   "(nablaengine.actuators.bam.initial_state; docs/actuators.md)", ValueError)
    if not aw and act is not None:
        raise _err("act= is the state of a stateful actuator model (actuator='bam'); this build has none", ValueError)
    if aw:
        _check("act", act, (B, aw), dev)
        if kinematics:
            raise _err("kinematics=True is not available with the BAM servo model yet", ValueError)
    if substeps < 1 or substeps > 32 or iterations < 0:
        raise _err("substeps in 1..32 and iterations >= 0", ValueError)
    kw = dict(dtype=torch.float32, device=qpos.device)
    q1, v1, w1 = torch.empty((B, nq), **kw), torch.empty((B, nv), **kw), torch.empty((B, nv), **kw)
    info = torch.empty((B, int(_STATE["info"]["info_words"])), dtype=torch.int32, device=qpos.device)
    tp = torch.empty((B, substeps * rec), **kw) if tape else torch.empty((0, substeps * rec), **kw)
    kin = _kin_empty(B, qpos.device) if kinematics else []
    oact = [torch.empty((B, aw), **kw)] if aw else []
    if B == 0:
        return [q1, v1, w1, info, tp] + kin + oact
    fns = _STATE["fns"]
    con = torch.empty((B, _con_width(substeps)), **kw)
    _LAST_CON[dev] = con
    work = torch.empty((max(int(fns["work_bytes"](B)), 1),), dtype=torch.uint8, device=qpos.device)
    st = torch.cuda.current_stream(dev).cuda_stream
    _rc(fns["forward"](st, B, *map(_ptr, (qpos, qvel, warm, ctrl, friction, com)), iterations,
                       -substeps if scheduled else substeps, _ptr(q1),
                       _ptr(v1), _ptr(w1), _ptr(info), _ptr(con), _ptr(tp) if tape else None,
                       *((_ptr(act), _ptr(oact[0])) if aw else ()), _ptr(work)),
        "the forward launch")
    if kinematics:
        _rc(fns["kin"](st, B, _ptr(q1), _ptr(v1), _ptr(com), *map(_ptr, kin)), "the kinematics launch")
    if _DIAG_ON[0]:
        _diag_forward(dev, st, info, tp if tape else None, iterations, substeps)
    return [q1, v1, w1, info, tp] + kin + oact


def _kin_empty(B, device):
    import torch
    nq, _, _, nb, _ = _sizes()
    return [torch.empty(s, dtype=torch.float32, device=device) for s in
            ((B, nq), (B, nb, 3), (B, nb, 4), (B, nb, 6), (B, nb, 3))]


@_on_input_device
def _backward_impl(tape, friction, com, g_qpos, g_qvel, ctrl, kin_state, kin_cot, substeps, clamp_kv, normal,
                   clamp_soft, act=None, g_act=None, cone_mu=0.0, impulse_clip=0.0, g_contacts=None):
    import torch
    dev = _ready(tape)
    if kin_state:
        _kin_lib()
    nq, nv, nu, nb, rec = _sizes()
    B = tape.shape[0]
    _terrain_batch(dev, B)
    for name, x, shape in (("tape", tape, (B, substeps * rec)), ("friction", friction, (B,)), ("com", com, (B, _com_words())),
                           ("g_qpos", g_qpos, (B, nq)), ("g_qvel", g_qvel, (B, nv))):
        _check(name, x, shape, dev)
    v = (int(clamp_kv), int(normal))
    if v not in VARIANTS:
        raise _err(f"no adjoint variant clamp_kv={clamp_kv} normal={normal}", ValueError)
    aw = int(_STATE["info"].get("act_words", 0))
    if aw:
        if act is None:
            raise _err(f"this build has the BAM servo model: backward needs the step's input state act= (B, {aw})",
                       ValueError)
        if v[0] == 2 or kin_state:
            raise _err("the BAM servo model's adjoint: clamp_kv 0 or 1 (the same there: its servo force has no kv), "
                       "no kinematics outputs", ValueError)
        if g_act is None:
            g_act = torch.zeros((B, aw), dtype=torch.float32, device=tape.device)
        _check("act", act, (B, aw), dev)
        _check("g_act", g_act, (B, aw), dev)
    elif act is not None or g_act is not None:
        raise _err("act= / g_act= belong to a build with the BAM servo model", ValueError)
    scheduled = ctrl is not None and ctrl.ndim == 3
    if scheduled and (not _STATE["info"]["ctrl_schedule"] or not 1 <= substeps <= 32):
        raise _err("scheduled backward requires a forest build without BAM and substeps in 1..32", ValueError)
    if not scheduled and (v[0] == 2) != (ctrl is not None):
        raise _err("clamp_kv=2 (the soft clamp) needs the step's ctrl; 0 and 1 take none", ValueError)
    sur = _STATE["info"].get("contact_surrogate")
    if not sur and (cone_mu or impulse_clip):
        raise _err("cone_mu / impulse_clip need a library built with init(contact_surrogate=True)", ValueError)
    if ctrl is not None:
        _check("ctrl", ctrl, (B, substeps, nu) if scheduled else (B, nu), dev)
    cgrad = bool(_STATE["info"].get("contact_grad"))
    if g_contacts is not None:
        if not cgrad:
            raise _err("g_contacts needs a library built with init(contact_grad=True)", ValueError)
        _check("g_contacts", g_contacts, (B, _con_width(substeps)), dev)
    kw = dict(dtype=torch.float32, device=tape.device)
    npw = int(_STATE["info"].get("param_words", 0))
    nov = int(_STATE["info"].get("obj_vel_words", 0))
    nov += int(_STATE["info"].get("obj_mat_words", 0))
    gq, gv = torch.empty((B, nq), **kw), torch.empty((B, nv), **kw)
    gu = torch.empty((B, (nu * substeps if scheduled else nu) + (npw + 1 if npw else 0) + nov), **kw)
    info = torch.empty((B,), dtype=torch.int32, device=tape.device)
    ga = [torch.empty((B, aw), **kw)] if aw else []
    if B == 0:
        return [gq, gv, gu, info] + ga
    fns = _STATE["fns"]
    st = torch.cuda.current_stream(dev).cuda_stream
    cq, cv = g_qpos, g_qvel
    if kin_state:
        q1, v1 = kin_state
        _check("qpos'", q1, (B, nq), dev)
        _check("qvel'", v1, (B, nv), dev)
        for name, x, shape in zip(("g_qpos_n", "g_xpos", "g_xquat", "g_cvel", "g_subtree_com"), kin_cot,
                                  ((B, nq), (B, nb, 3), (B, nb, 4), (B, nb, 6), (B, nb, 3))):
            _check(name, x, shape, dev)
        cq, cv = torch.empty((B, nq), **kw), torch.empty((B, nv), **kw)
        _rc(fns["kin_vjp"](st, B, _ptr(q1), _ptr(v1), _ptr(com), *map(_ptr, kin_cot), _ptr(g_qpos), _ptr(g_qvel),
                           _ptr(cq), _ptr(cv)), "the kinematics VJP launch")
    _rc(fns["adjoint"][v](st, B, -substeps if scheduled else substeps, _ptr(tape), _ptr(friction), _ptr(com),
                          _ptr(cq), _ptr(cv), _ptr(gq), _ptr(gv), _ptr(gu), _ptr(info), _ptr(ctrl),
                          ctypes.c_float(clamp_soft),
                          *((_ptr(act), _ptr(g_act), _ptr(ga[0])) if aw else ()),
                          *((ctypes.c_float(cone_mu), ctypes.c_float(impulse_clip if impulse_clip else math.inf))
                            if sur else ()), *((_ptr(g_contacts),) if cgrad else ())),
        "the adjoint launch")
    if _DIAG_ON[0]:
        _diag_backward(dev, st, gq, gv, gu, cq, cv, info)
    return [gq, gv, gu, info] + ga


@_on_input_device
def _kinematics_impl(qpos, qvel, com):
    import torch
    dev = _ready(qpos)
    _kin_lib()
    nq, nv, _, _, _ = _sizes()
    B = qpos.shape[0]
    for name, x, shape in (("qpos", qpos, (B, nq)), ("qvel", qvel, (B, nv)), ("com", com, (B, _com_words()))):
        _check(name, x, shape, dev)
    out = _kin_empty(B, qpos.device)
    if B:
        st = torch.cuda.current_stream(dev).cuda_stream
        _rc(_STATE["fns"]["kin"](st, B, _ptr(qpos), _ptr(qvel), _ptr(com), *map(_ptr, out)), "the kinematics launch")
    return out


@_on_input_device
def _kinematics_backward_impl(qpos, qvel, com, g_qpos_n, g_xpos, g_xquat, g_cvel, g_subtree_com):
    import torch
    dev = _ready(qpos)
    _kin_lib()
    nq, nv, _, nb, _ = _sizes()
    B = qpos.shape[0]
    for name, x, shape in (("qpos", qpos, (B, nq)), ("qvel", qvel, (B, nv)), ("com", com, (B, _com_words())),
                           ("g_qpos_n", g_qpos_n, (B, nq)), ("g_xpos", g_xpos, (B, nb, 3)),
                           ("g_xquat", g_xquat, (B, nb, 4)), ("g_cvel", g_cvel, (B, nb, 6)),
                           ("g_subtree_com", g_subtree_com, (B, nb, 3))):
        _check(name, x, shape, dev)
    kw = dict(dtype=torch.float32, device=qpos.device)
    gq, gv = torch.empty((B, nq), **kw), torch.empty((B, nv), **kw)
    if B:
        st = torch.cuda.current_stream(dev).cuda_stream
        _rc(_STATE["fns"]["kin_vjp"](st, B, _ptr(qpos), _ptr(qvel), _ptr(com), _ptr(g_qpos_n), _ptr(g_xpos),
                                     _ptr(g_xquat), _ptr(g_cvel), _ptr(g_subtree_com), None, None, _ptr(gq), _ptr(gv)),
            "the kinematics VJP launch")
    return [gq, gv]


_OPS = {}
_IMPL = dict(forward=lambda *a: _forward_impl(*a), backward=lambda *a: _backward_impl(*a),
             kinematics=lambda *a: _kinematics_impl(*a), kinematics_backward=lambda *a: _kinematics_backward_impl(*a))


def _ops():
    import torch
    if not torch.compiler.is_compiling():
        return _IMPL
    ops = _custom_ops()
    if _STATE["info"].get("sleeping") == "persistent":
        return dict(ops, forward=ops["forward_persistent"])
    return ops


def _custom_ops():
    if _OPS:
        return _OPS
    import torch
    from typing import List, Optional
    from torch import Tensor

    @torch.library.custom_op("nablaengine::forward", mutates_args=())
    def forward_op(qpos: Tensor, qvel: Tensor, warm: Tensor, ctrl: Tensor, friction: Tensor, com: Tensor,
                   iterations: int, substeps: int, tape: bool, kinematics: bool,
                   act: Optional[Tensor] = None) -> List[Tensor]:
        return _forward_impl(qpos, qvel, warm, ctrl, friction, com, iterations, substeps, tape, kinematics, act)

    @forward_op.register_fake
    def _(qpos, qvel, warm, ctrl, friction, com, iterations, substeps, tape, kinematics, act=None):
        nq, nv, _, nb, rec = _fake_sizes()
        B = qpos.shape[0]
        out = [qpos.new_empty((B, nq)), qpos.new_empty((B, nv)), qpos.new_empty((B, nv)),
               qpos.new_empty((B, int(_STATE["info"].get("info_words", 4))), dtype=torch.int32),
               qpos.new_empty((B if tape else 0, substeps * rec))]
        if kinematics:
            out += [qpos.new_empty(s) for s in ((B, nq), (B, nb, 3), (B, nb, 4), (B, nb, 6), (B, nb, 3))]
        if act is not None:
            out.append(act.new_empty(act.shape))
        return out

    forward_fake = _

    @torch.library.custom_op("nablaengine::forward_persistent", mutates_args=("com",))
    def forward_persistent_op(qpos: Tensor, qvel: Tensor, warm: Tensor, ctrl: Tensor, friction: Tensor, com: Tensor,
                             iterations: int, substeps: int, tape: bool, kinematics: bool,
                             act: Optional[Tensor] = None) -> List[Tensor]:
        return _forward_impl(qpos, qvel, warm, ctrl, friction, com, iterations, substeps, tape, kinematics, act)

    forward_persistent_op.register_fake(forward_fake)

    @torch.library.custom_op("nablaengine::backward", mutates_args=())
    def backward_op(tape: Tensor, friction: Tensor, com: Tensor, g_qpos: Tensor, g_qvel: Tensor,
                    ctrl: Optional[Tensor], kin_state: List[Tensor], kin_cot: List[Tensor], substeps: int,
                    clamp_kv: int, normal: int, clamp_soft: float, act: Optional[Tensor] = None,
                    g_act: Optional[Tensor] = None, cone_mu: float = 0.0, impulse_clip: float = 0.0,
                    g_contacts: Optional[Tensor] = None) -> List[Tensor]:
        return _backward_impl(tape, friction, com, g_qpos, g_qvel, ctrl, kin_state, kin_cot, substeps, clamp_kv,
                              normal, clamp_soft, act, g_act, cone_mu, impulse_clip, g_contacts)

    @backward_op.register_fake
    def _(tape, friction, com, g_qpos, g_qvel, ctrl, kin_state, kin_cot, substeps, clamp_kv, normal, clamp_soft,
          act=None, g_act=None, cone_mu=0.0, impulse_clip=0.0, g_contacts=None):
        nq, nv, nu, _, _ = _fake_sizes()
        if ctrl is not None and ctrl.ndim == 3:
            nu *= substeps
        B = tape.shape[0]
        npw = int(_STATE["info"].get("param_words", 0))
        nov = int(_STATE["info"].get("obj_vel_words", 0)) + int(_STATE["info"].get("obj_mat_words", 0))
        return [tape.new_empty((B, nq)), tape.new_empty((B, nv)),
                tape.new_empty((B, nu + (npw + 1 if npw else 0) + nov)),
                tape.new_empty((B,), dtype=torch.int32)] + ([act.new_empty(act.shape)] if act is not None else [])

    @torch.library.custom_op("nablaengine::kinematics", mutates_args=())
    def kinematics_op(qpos: Tensor, qvel: Tensor, com: Tensor) -> List[Tensor]:
        return _kinematics_impl(qpos, qvel, com)

    @kinematics_op.register_fake
    def _(qpos, qvel, com):
        nq, _, _, nb, _ = _fake_sizes()
        B = qpos.shape[0]
        return [qpos.new_empty(s) for s in ((B, nq), (B, nb, 3), (B, nb, 4), (B, nb, 6), (B, nb, 3))]

    @torch.library.custom_op("nablaengine::kinematics_backward", mutates_args=())
    def kinematics_backward_op(qpos: Tensor, qvel: Tensor, com: Tensor, g_qpos_n: Tensor, g_xpos: Tensor,
                               g_xquat: Tensor, g_cvel: Tensor, g_subtree_com: Tensor) -> List[Tensor]:
        return _kinematics_backward_impl(qpos, qvel, com, g_qpos_n, g_xpos, g_xquat, g_cvel, g_subtree_com)

    @kinematics_backward_op.register_fake
    def _(qpos, qvel, com, g_qpos_n, g_xpos, g_xquat, g_cvel, g_subtree_com):
        nq, nv, _, _, _ = _fake_sizes()
        B = qpos.shape[0]
        return [qpos.new_empty((B, nq)), qpos.new_empty((B, nv))]

    _OPS.update(forward_persistent=forward_persistent_op, forward=forward_op, backward=backward_op, kinematics=kinematics_op,
                kinematics_backward=kinematics_backward_op)
    return _OPS


def _fake_sizes():
    if not _STATE:
        init()
    return _sizes()



def _diag_forward(dev, st, info, tape, iterations, substeps):
    _rc(_STATE["fns"]["dk_torch_diag_fwd"](st, _ptr(_DIAG[dev]), info.shape[0], substeps, iterations, _ptr(info),
                                            _ptr(tape)), "the forward diagnostics launch")


def _diag_backward(dev, st, gq, gv, gu, cq, cv, info):
    fn = _STATE["fns"]["dk_torch_diag_bwd_width"]
    _rc(fn(st, _ptr(_DIAG[dev]), info.shape[0], *map(_ptr, (gq, gv, gu, cq, cv, info)), gu.shape[1]),
        "the backward diagnostics launch")


def set_diagnostics(enabled):
    """Switch the device counters and the backward's non-finite bits on (the default) or off; returns the previous
    setting. They are one small kernel per forward and per backward (dk_torch_diag_fwd / _bwd); off leaves the
    counters as they are and the backward's info with the adjoint's flags only.
    Outputs and gradients are the same either way. A captured CUDA graph keeps the setting of its capture."""
    prev = _DIAG_ON[0]
    _DIAG_ON[0] = bool(enabled)
    return prev


def diagnostics(device=None):
    """The device's counters (int64 (len(DIAG),) CUDA tensor, DIAG order), added up by every call since init or the
    last reset; not copied or synchronized (graph-safe to read into another tensor)."""
    dev = _device_index(device)
    if dev not in _READY:
        init(dev)
    return _DIAG[dev]


def read_diagnostics(device=None, reset=True):
    """The device's counters as {name: int} (synchronizes); reset=True zeroes them afterwards. With
    set_overflow_warnings(True) it warns (warn_overflow) when worlds exceeded the contact or constraint-row capacity."""
    d = diagnostics(device)
    out = dict(zip(DIAG, (int(x) for x in d.cpu())))
    if reset:
        d.zero_()
    if _OVERFLOW_WARN[0]:
        warn_overflow(out)
    return out


def warn_overflow(d, where="nablaengine"):
    """A RuntimeWarning when the counters d count worlds whose contacts or constraint rows exceeded the per-world
    capacity (the loaded library's info["maxcon"] / info["nefc"]): the ones beyond were dropped, so those worlds miss
    support and friction forces (as jax_ffi.warn_overflow). The worlds of a call: info[:, 3] & OVERFLOW_CONTACTS /
    OVERFLOW_ROWS of forward(). init(max_contacts=, max_rows=) raises the capacities."""
    import warnings
    nc, nr = d.get("fwd_contact_overflow_worlds", 0), d.get("fwd_row_overflow_worlds", 0)
    info = _STATE["info"] if _STATE else {}
    maxcon, nefc = info.get("maxcon", 64), info.get("nefc", 192)
    if nc or nr:
        warnings.warn(f"{where}: {nc} world-steps exceeded the contact capacity ({maxcon} per world) and {nr} the "
                      f"constraint-row capacity ({nefc}); their extra contacts / rows were dropped, so those worlds miss "
                      f"support and friction forces (e.g. deep interpenetration; init(max_contacts=, max_rows=) raises "
                      f"the capacities). See docs/api_torch.md, Diagnostics.", RuntimeWarning, stacklevel=3)
    return nc + nr


def capacity_counts(info):
    """(contacts_found, rows_needed), two (B,) int32 tensors, from forward()'s info of a build with
    init(capacity_diag=True) (info (B, 6)): as jax_ffi.capacity_counts (per world the largest over the call's substeps
    of the contacts found and the constraint rows needed before the capacities truncate them)."""
    if info.dim() != 2 or info.shape[1] != 6:
        raise _err(f"capacity_counts: info of shape {tuple(info.shape)}; the counts need a build with "
                   "init(capacity_diag=True), whose forward info is (B, 6)", ValueError)
    return info[:, 4], info[:, 5]


def set_overflow_warnings(enabled):
    """Switch the capacity-overflow warnings on or off (default off, or $DK_OVERFLOW_WARN=1): when on,
    read_diagnostics warns (warn_overflow) if worlds exceeded the per-world contact or
    constraint-row capacity, and the counts nobody read are reported once more at exit. The counters and info's bits
    are kept either way. Returns the previous setting."""
    prev = _OVERFLOW_WARN[0]
    _OVERFLOW_WARN[0] = bool(enabled)
    return prev


def _exit_report():
    try:
        if not (_DIAG_ON[0] and _OVERFLOW_WARN[0]):
            return
        for dev in sorted(_DIAG):
            warn_overflow(dict(zip(DIAG, (int(x) for x in _DIAG[dev].cpu()))), where=f"nablaengine (cuda:{dev})")
    except Exception:
        pass



def _make_step_fn():
    import torch

    class _Step(torch.autograd.Function):
        @staticmethod
        def forward(ctx, qpos, qvel, warm, ctrl, friction, com, iterations, substeps, clamp_kv, normal, clamp_soft,
                    grad_decay, kin, sur=(0.0, 0.0), con=False):
            r = _ops()["forward"](qpos, qvel, warm, ctrl, friction, com, iterations, substeps, True, kin)
            q1, v1, w1, info, tp = r[:5]
            saved_com = com.clone() if _STATE["info"].get("sleeping") == "persistent" else com
            ctx.save_for_backward(tp, friction, saved_com, ctrl, q1, v1)
            ctx.opts = (substeps, clamp_kv, normal, clamp_soft, grad_decay, kin, sur, con)
            ctx.mark_non_differentiable(w1)
            return (q1, v1, w1) + tuple(r[5:]) + ((_last_con(qpos, substeps).clone(),) if con else ())

        @staticmethod
        def backward(ctx, g_q1, g_v1, g_w1, *g_kin):
            tp, friction, com, ctrl, q1, v1 = ctx.saved_tensors
            substeps, clamp_kv, normal, clamp_soft, grad_decay, kin, sur, con = ctx.opts
            g_con = None
            if con:
                g_con = g_kin[-1].contiguous() if g_kin[-1] is not None else None
                g_kin = g_kin[:-1]
            g_q1 = torch.zeros_like(q1) if g_q1 is None else g_q1.contiguous()
            g_v1 = torch.zeros_like(v1) if g_v1 is None else g_v1.contiguous()
            kin_state, kin_cot = [], []
            if kin and any(g is not None for g in g_kin):
                kin_state = [q1, v1]
                kin_cot = [torch.zeros(s, dtype=torch.float32, device=q1.device) if g is None else g.contiguous()
                           for g, s in zip(g_kin, _kin_shapes(q1.shape[0]))]
            gq, gv, gu, _ = _ops()["backward"](tp, friction, com, g_q1, g_v1,
                                               ctrl if clamp_kv == 2 or ctrl.ndim == 3 else None,
                                               kin_state, kin_cot, substeps, clamp_kv, normal,
                                               0.0 if clamp_soft is None else clamp_soft, None, None, *sur, g_con)
            if grad_decay != 1.0:
                gq, gv = gq * grad_decay, gv * grad_decay
            gcom, gfr, nu = None, None, ctrl.shape[-1] * (substeps if ctrl.ndim == 3 else 1)
            npw, nov = int(_STATE["info"].get("param_words", 0)), int(_STATE["info"].get("obj_vel_words", 0))
            nov += int(_STATE["info"].get("obj_mat_words", 0))
            physical_end = com.shape[1] - int(_STATE["info"].get("sleep_state_words", 0))
            if npw or nov:
                gcom = torch.zeros_like(com)
            if npw:
                gcom[:, physical_end - npw:physical_end] = gu[:, nu:nu + npw]
                gfr = gu[:, nu + npw].contiguous()
            if nov:
                gcom[:, physical_end - npw - nov:physical_end - npw] = gu[:, gu.shape[1] - nov:]
            gu = gu[:, :nu].view_as(ctrl)
            return gq, gv, None, gu, gfr, gcom, None, None, None, None, None, None, None, None, None

    return _Step


def _make_step_act_fn():
    import torch

    class _StepAct(torch.autograd.Function):
        """A BAM build's step: (qpos, qvel, warm, ctrl, friction, com, act) -> (qpos', qvel', warm', act'),
        differentiable in qpos, qvel, ctrl and act."""
        @staticmethod
        def forward(ctx, qpos, qvel, warm, ctrl, friction, com, act, iterations, substeps, clamp_kv, normal,
                    grad_decay):
            r = _ops()["forward"](qpos, qvel, warm, ctrl, friction, com, iterations, substeps, True, False, act)
            q1, v1, w1, info, tp, a1 = r
            ctx.save_for_backward(tp, friction, com, act, q1, v1)
            ctx.opts = (substeps, clamp_kv, normal, grad_decay)
            ctx.mark_non_differentiable(w1)
            return q1, v1, w1, a1

        @staticmethod
        def backward(ctx, g_q1, g_v1, g_w1, g_a1):
            tp, friction, com, act, q1, v1 = ctx.saved_tensors
            substeps, clamp_kv, normal, grad_decay = ctx.opts
            g_q1 = torch.zeros_like(q1) if g_q1 is None else g_q1.contiguous()
            g_v1 = torch.zeros_like(v1) if g_v1 is None else g_v1.contiguous()
            g_a1 = torch.zeros_like(act) if g_a1 is None else g_a1.contiguous()
            gq, gv, gu, _, ga = _ops()["backward"](tp, friction, com, g_q1, g_v1, None, [], [], substeps, clamp_kv,
                                                   normal, 0.0, act, g_a1)
            if grad_decay != 1.0:
                gq, gv, ga = gq * grad_decay, gv * grad_decay, ga * grad_decay
            return gq, gv, None, gu, None, None, ga, None, None, None, None, None

    return _StepAct


def _kin_shapes(B):
    nq, _, _, nb, _ = _sizes()
    return (B, nq), (B, nb, 3), (B, nb, 4), (B, nb, 6), (B, nb, 3)


def _make_kin_fn():
    import torch

    class _Kin(torch.autograd.Function):
        @staticmethod
        def forward(ctx, qpos, qvel, com):
            out = _ops()["kinematics"](qpos, qvel, com)
            ctx.save_for_backward(qpos, qvel, com)
            return tuple(out)

        @staticmethod
        def backward(ctx, *g):
            qpos, qvel, com = ctx.saved_tensors
            g = [torch.zeros(s, dtype=torch.float32, device=qpos.device) if x is None else x.contiguous()
                 for x, s in zip(g, _kin_shapes(qpos.shape[0]))]
            gq, gv = _ops()["kinematics_backward"](qpos, qvel, com, *g)
            return gq, gv, None

    return _Kin


_FNS = {}


def _fn(name, make):
    if name not in _FNS:
        _FNS[name] = make()
    return _FNS[name]


def _con_width(substeps):
    i = _STATE["info"]
    cf, mc, cw = i.get("contact_forces"), int(i["maxcon"]), int(i.get("con_words", 8))
    if not cf:
        return mc * cw
    nf = len(cf["feet"])
    return (int(substeps) if cf["mode"] == "substeps" else 1) * mc * cw + (int(substeps) * nf * 6 + nf if nf else 0)


def _last_con(x, substeps=SUBSTEPS):
    import torch
    con = _LAST_CON.get(_device_index(x.device))
    if con is None or con.shape[0] != x.shape[0]:
        con = torch.empty((x.shape[0], _con_width(substeps)), dtype=torch.float32, device=x.device)
    return con


def step(qpos, qvel, warm, ctrl, friction, com, *, iterations=ITERATIONS, substeps=SUBSTEPS, clamp_kv=CLAMP_KV,
         normal=NORMAL, clamp_soft=None, grad_decay=GRAD_DECAY, kinematics=False, contacts=False, act=None,
         cone_mu=0.0, impulse_clip=None):
    """ctrl is (B,nu) shared or (B,substeps,nu) with one gradient per substep. The latter uses
    a forest build without BAM. grad_decay scales the incoming state gradient once per control interval.
    One control step: (qpos', qvel', warm'); kinematics=True: (qpos', qvel', warm', qpos_n, xpos, xquat, cvel,
    subtree_com), the output state's kinematics. Options as jax_ffi.step (clamp_kv, normal, clamp_soft and
    grad_decay act on the backward only). Differentiable in qpos, qvel and ctrl when any input requires grad (then the
    forward also writes the tape); warm' is not differentiable. contacts=True returns the raw contact buffer after
    warm', covering all substeps for contact_forces="substeps". Decode it with contact_table() or reduce_contacts().
    Contact gradients require a contact_grad build. act: the BAM servo model's state
    (B, info["act_words"]) in a BAM build (required there, refused elsewhere): (qpos', qvel', warm', act'[,
    contacts]), differentiable in act too (clamp_kv 0 or 1, the same there; no kinematics outputs; docs/actuators.md).
    cone_mu, impulse_clip: the backward's contact-gradient surrogates (as jax_ffi.step; a contact_surrogate build).
    On a forest model the library's kinematics kernels do not cover (info["kinematics_error"]), kinematics=True
    composes the step with nablaengine.dyn_query's kinematics of its output state (as jax_ffi.step)."""
    import torch
    if isinstance(ctrl, torch.Tensor) and ctrl.ndim == 3:
        if not _STATE:
            _ready(qpos)
        if not 1 <= substeps <= 32 or ctrl.shape != (qpos.shape[0], substeps, _STATE["info"]["nu"]):
            raise _err("scheduled ctrl must have shape (B, substeps, nu), substeps in 1..32", ValueError)
        ctrl = ctrl.contiguous()
    if kinematics and act is None and _forest_kin(qpos) is not None and not _STATE["info"].get("act_words"):
        r = step(qpos, qvel, warm, ctrl, friction, com, iterations=iterations, substeps=substeps, clamp_kv=clamp_kv,
                 normal=normal, clamp_soft=clamp_soft, grad_decay=grad_decay, contacts=contacts, cone_mu=cone_mu,
                 impulse_clip=impulse_clip)
        return tuple(r) + tuple(_general_kin(r[0], r[1], com))
    if act is not None or (_STATE and _STATE["info"].get("act_words")):
        args = (qpos, qvel, warm, ctrl, friction, com, act)
        if torch.is_grad_enabled() and any(isinstance(x, torch.Tensor) and x.requires_grad for x in args):
            if kinematics or int(clamp_kv) not in (0, 1) or int(normal) not in (0, 1, 2, 3):
                raise _err("the BAM servo model's step: clamp_kv 0 or 1, normal in 0..3, no kinematics outputs",
                           ValueError)
            gd = float(grad_decay)
            if not math.isfinite(gd):
                raise _err(f"grad_decay must be finite, got {grad_decay}", ValueError)
            if act is None:
                raise _err("this build has the BAM servo model: pass its state act=", ValueError)
            r = _fn("step_act", _make_step_act_fn).apply(*args, int(iterations), int(substeps), int(clamp_kv),
                                                         int(normal), gd)
            return tuple(r) + ((_last_con(qpos, substeps),) if contacts else ())
        r = _ops()["forward"](qpos, qvel, warm, ctrl, friction, com, int(iterations), int(substeps), False,
                              bool(kinematics), act)
        return tuple(r[:3]) + (r[-1],) + ((_last_con(qpos, substeps),) if contacts else ())
    if contacts and _STATE and _STATE["info"].get("contact_grad") and torch.is_grad_enabled() and any(
            isinstance(x, torch.Tensor) and x.requires_grad for x in (qpos, qvel, warm, ctrl, friction, com)):
        if int(clamp_kv) not in (0, 1, 2) or int(normal) not in (0, 1, 2, 3):
            raise _err("clamp_kv in {0, 1, 2}, normal in 0..3", ValueError)
        gd = float(grad_decay)
        if not math.isfinite(gd):
            raise _err(f"grad_decay must be finite, got {grad_decay}", ValueError)
        r = _fn("step", _make_step_fn).apply(qpos, qvel, warm, ctrl, friction, com, int(iterations), int(substeps),
                                             int(clamp_kv), int(normal), _soft(clamp_kv, clamp_soft), gd,
                                             bool(kinematics), _sur(cone_mu, impulse_clip), True)
        return tuple(r[:3]) + (r[-1],) + tuple(r[3:-1])
    if contacts:
        r = step(qpos, qvel, warm, ctrl, friction, com, iterations=iterations, substeps=substeps, clamp_kv=clamp_kv,
                 normal=normal, clamp_soft=clamp_soft, grad_decay=grad_decay, kinematics=kinematics, cone_mu=cone_mu,
                 impulse_clip=impulse_clip)
        return tuple(r[:3]) + (_last_con(qpos, substeps),) + tuple(r[3:])
    if int(clamp_kv) not in (0, 1, 2) or int(normal) not in (0, 1, 2, 3):
        raise _err("clamp_kv in {0, 1, 2}, normal in 0..3", ValueError)
    soft = _soft(clamp_kv, clamp_soft)
    gd = float(grad_decay)
    if not math.isfinite(gd):
        raise _err(f"grad_decay must be finite, got {grad_decay}", ValueError)
    args = (qpos, qvel, warm, ctrl, friction, com)
    if torch.is_grad_enabled() and any(isinstance(x, torch.Tensor) and x.requires_grad for x in args):
        return _fn("step", _make_step_fn).apply(*args, int(iterations), int(substeps), int(clamp_kv), int(normal),
                                                soft, gd, bool(kinematics), _sur(cone_mu, impulse_clip))
    r = _ops()["forward"](*args, int(iterations), int(substeps), False, bool(kinematics))
    return tuple(r[:3]) + tuple(r[5:])


def kinematics(qpos, qvel, com):
    """Differentiable kinematics outputs of states (qpos, qvel, com): (qpos_n, xpos, xquat, cvel, subtree_com), as
    jax_ffi.kinematics (gradients for qpos and qvel, none for com); kinematics(q', v', com) of a step's output is
    bitwise step(..., kinematics=True)'s. On a forest model the library's kinematics kernels do not cover
    (info["kinematics_error"]: several trees, free bodies other than body 1, slides) it runs nablaengine.dyn_query's
    general kinematics (torch_kinematics, with autograd), as jax_ffi.kinematics does."""
    if _forest_kin(qpos) is not None:
        return _general_kin(qpos, qvel, com)
    return _fn("kin", _make_kin_fn).apply(qpos, qvel, com)


def _general_kin(qpos, qvel, com):
    _check_kin_inputs(qpos, qvel, com)
    with _on(qpos.device.index):
        return tuple(_STATE["dq"].torch_kinematics(qpos, qvel, com))


def forward(qpos, qvel, warm, ctrl, friction, com, *, iterations=ITERATIONS, substeps=SUBSTEPS, tape=False,
            kinematics=False, contacts=False, act=None):
    """One control step without autograd: (qpos', qvel', warm', info (B, info["info_words"]) int32[, contacts][, tape][, the
    kinematics outputs]), as jax_ffi.forward (contacts=True: as step's). act: a BAM build's state (B,
    info["act_words"]): (qpos', qvel', warm', act', info[, contacts][, tape]), as jax_ffi.forward. kinematics=True on a
    model the library's kinematics kernels do not cover: dyn_query's kinematics of the output state (as step)."""
    if kinematics and act is None and _forest_kin(qpos) is not None:
        import torch
        r = forward(qpos, qvel, warm, ctrl, friction, com, iterations=iterations, substeps=substeps, tape=tape,
                    contacts=contacts)
        with torch.no_grad():
            return tuple(r) + _general_kin(r[0], r[1], com)
    if act is not None:
        r = _ops()["forward"](qpos, qvel, warm, ctrl, friction, com, int(iterations), int(substeps), bool(tape),
                              bool(kinematics), act)
        return (tuple(r[:3]) + (r[-1], r[3]) + ((_last_con(qpos, substeps),) if contacts else ()) + ((r[4],) if tape else ()))
    r = _ops()["forward"](qpos, qvel, warm, ctrl, friction, com, int(iterations), int(substeps), bool(tape),
                          bool(kinematics))
    return (tuple(r[:4]) + ((_last_con(qpos, substeps),) if contacts else ()) + ((r[4],) if tape else ())
            + tuple(r[5:]))


def backward(tape, friction, com, g_qpos, g_qvel, *, substeps=SUBSTEPS, clamp_kv=CLAMP_KV, normal=NORMAL, ctrl=None,
             clamp_soft=None, kinematics=None, act=None, g_act=None, cone_mu=0.0, impulse_clip=None,
             g_contacts=None):
    """After a scheduled forward, pass ctrl=(B,S,nu) for every clamp mode to get per-substep gradients.
    The adjoint of one control step from its tape: (g_qpos, g_qvel, g_ctrl, info (B,) int32), as
    jax_ffi.backward (kinematics: None or (qpos', qvel', g_qpos_n, g_xpos, g_xquat, g_cvel, g_subtree_com)). A BAM
    build: act (the step's input state) and g_act (the cotangent of act'; None: zeros) -> (g_qpos, g_qvel, g_ctrl,
    g_act, info), as jax_ffi.backward. cone_mu, impulse_clip: the contact-gradient surrogates (as jax_ffi.backward).
    g_contacts: the contact output's cotangent (a contact_grad build; as jax_ffi.backward). kinematics on a model the
    library's kinematics kernels do not cover: their cotangents are pulled back by dyn_query's kinematics VJP and added
    to g_qpos, g_qvel before the adjoint (as jax_ffi.backward)."""
    if kinematics is not None and act is None and _forest_kin(tape) is not None:
        kin = tuple(kinematics)
        if len(kin) != 7:
            raise _err("kinematics = (qpos', qvel', g_qpos_n, g_xpos, g_xquat, g_cvel, g_subtree_com)", ValueError)
        _check_kin_inputs(kin[0], kin[1], com)
        with _on(tape.device.index):
            gq, gv = _STATE["dq"].torch_kinematics_backward(kin[0], kin[1], com, *kin[2:])
        return backward(tape, friction, com, g_qpos + gq, g_qvel + gv, substeps=substeps, clamp_kv=clamp_kv,
                        normal=normal, ctrl=ctrl, clamp_soft=clamp_soft, cone_mu=cone_mu, impulse_clip=impulse_clip,
                        g_contacts=g_contacts)
    if _STATE and _STATE["info"].get("act_words"):
        if int(clamp_kv) == 2 or kinematics is not None:
            raise _err("the BAM servo model's adjoint: clamp_kv 0 or 1 (the same there: its servo force has no kv), "
                       "no kinematics outputs", ValueError)
        gq, gv, gu, info, ga = _ops()["backward"](tape, friction, com, g_qpos, g_qvel, None, [], [], int(substeps),
                                                  int(clamp_kv), int(normal), 0.0, act, g_act)
        return gq, gv, gu, ga, info
    soft = _soft(clamp_kv, clamp_soft)
    if soft is not None and ctrl is None:
        raise _err("clamp_kv=2 (the soft clamp) needs the step's ctrl", ValueError)
    ks, kc = ([], []) if kinematics is None else (list(kinematics[:2]), list(kinematics[2:]))
    if kinematics is not None and len(kc) != 5:
        raise _err("kinematics = (qpos', qvel', g_qpos_n, g_xpos, g_xquat, g_cvel, g_subtree_com)", ValueError)
    sur = _sur(cone_mu, impulse_clip)
    scheduled = ctrl is not None and ctrl.ndim == 3
    r = tuple(_ops()["backward"](tape, friction, com, g_qpos, g_qvel,
                                 ctrl if soft is not None or scheduled else None, ks, kc,
                                 int(substeps), int(clamp_kv), int(normal), 0.0 if soft is None else soft, None, None,
                                 *(sur if sur is not None else (0.0, 0.0)), g_contacts))
    nu = int(_STATE["info"]["nu"])
    npw, nov = int(_STATE["info"].get("param_words", 0)), int(_STATE["info"].get("obj_vel_words", 0))
    nom = int(_STATE["info"].get("obj_mat_words", 0))
    if not (scheduled or npw or nov or nom):
        return r
    if scheduled:
        nu *= int(substeps)
    gu = r[2][:, :nu].view_as(ctrl) if scheduled else r[2][:, :nu]
    extra = (r[2][:, nu:nu + npw], r[2][:, nu + npw]) if npw else ()
    gw = r[2].shape[1]
    if nov:
        extra += (r[2][:, gw - nom - nov:gw - nom],)
    if nom:
        extra += (r[2][:, gw - nom:],)
    return (r[0], r[1], gu, r[3]) + extra


def _make_scale_fn():
    import torch

    class _Scale(torch.autograd.Function):
        @staticmethod
        def forward(ctx, gamma, *xs):
            ctx.gamma = gamma
            return tuple(x.view_as(x) for x in xs)

        @staticmethod
        def backward(ctx, *g):
            return (None,) + tuple(None if x is None else x * ctx.gamma for x in g)

    return _Scale


def scale_grad(tree, gamma):
    """The identity on a pytree of tensors whose cotangent the backward multiplies by gamma (floating tensors only;
    others pass through), as jax_ffi.scale_grad: put it on the whole carried state at the top of each rollout step for
    an exact decay^n per step boundary (see jax_ffi's module docstring)."""
    import torch
    from torch.utils import _pytree
    g = float(gamma)
    if not math.isfinite(g):
        raise _err(f"scale_grad's gamma must be finite, got {gamma}", ValueError)
    leaves, spec = _pytree.tree_flatten(tree)
    idx = [i for i, x in enumerate(leaves) if isinstance(x, torch.Tensor) and x.is_floating_point()]
    if idx:
        out = _fn("scale", _make_scale_fn).apply(g, *(leaves[i] for i in idx))
        for i, x in zip(idx, out):
            leaves[i] = x
    return _pytree.tree_unflatten(leaves, spec)


def _main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m nablaengine.torch_ffi",
                                 description="build the PyTorch interface's library and artifact (mujoco and nvcc "
                                             "needed here; the processes that load it need neither)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build for one or more architectures and make them current")
    b.add_argument("--arch", action="append", help="sm_XY, repeatable (default: $DK_ARCH, else the first GPU's)")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        from nablaengine import cuda
        for arch in a.arch or [cuda.arch()]:
            print(f"nablaengine.torch_ffi: artifact {build(arch)}")


if __name__ == "__main__":
    _main()

