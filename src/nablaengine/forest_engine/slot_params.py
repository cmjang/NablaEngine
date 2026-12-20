"""Per-world dynamic slot parameters (nablaengine.params fields body_pose, geom_size, jnt_range) in the forest engine.

Allows a fixed pool of K articulated (hinge/slide root) or free-body slots in one compiled model to be placed at
different per-world poses, sizes, and joint limits at reset time (with body_inertial / dof_damping / dof_frictionloss
for per-world mass and dynamics). A build without these fields is unchanged.
"""
import copy
import dataclasses
import re

import numpy as np

from nablaengine.forest_engine import object_size as OS

FIELDS = ("body_pose", "geom_size", "geom_pos", "jnt_range", "terrain_mask")
_SSZ_ARG = "const float* ssz, "


def active(params):
    return bool(params) and bool(set(FIELDS) & set(params.fields))


def targets(m, params):
    """Resolve pose_bodies, size_geoms, range_joints to validated integer model ids."""
    import mujoco
    from nablaengine.forest_engine import step

    out = {}
    if "body_pose" in params.fields:
        bids = []
        for b in params.pose_bodies:
            bid = b if isinstance(b, int) else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)
            if not 1 <= bid < m.nbody:
                raise ValueError(f"PhysicsParams pose_bodies: no moving body {b!r}")
            bids.append(int(bid))
        out["body_pose"] = bids

    if "geom_size" in params.fields:
        cg = step.collision_geoms(m)
        gids = []
        for g in params.size_geoms:
            gid = g if isinstance(g, int) else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            if not 0 <= gid < m.ngeom:
                raise ValueError(f"PhysicsParams size_geoms: no geom {g!r}")
            if gid not in cg:
                raise ValueError(f"PhysicsParams size_geoms: geom {g!r} is not in any contact pair")
            if int(m.geom_bodyid[gid]) == 0:
                raise ValueError(f"PhysicsParams size_geoms: geom {g!r} is on the world body")
            if int(m.geom_type[gid]) not in (
                int(mujoco.mjtGeom.mjGEOM_SPHERE),
                int(mujoco.mjtGeom.mjGEOM_CAPSULE),
                int(mujoco.mjtGeom.mjGEOM_BOX),
                int(mujoco.mjtGeom.mjGEOM_CYLINDER),
                int(mujoco.mjtGeom.mjGEOM_ELLIPSOID),
            ):
                raise ValueError(f"PhysicsParams size_geoms: geom {g!r} must be an analytic primitive")
            gids.append(int(gid))
        out["geom_size"] = gids

    if "geom_pos" in params.fields:
        cg = step.collision_geoms(m)
        pgids = []
        for g in params.pos_geoms:
            gid = g if isinstance(g, int) else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            if not 0 <= gid < m.ngeom:
                raise ValueError(f"PhysicsParams pos_geoms: no geom {g!r}")
            if gid not in cg:
                raise ValueError(f"PhysicsParams pos_geoms: geom {g!r} is not in any contact pair")
            if int(m.geom_bodyid[gid]) == 0:
                raise ValueError(f"PhysicsParams pos_geoms: geom {g!r} is on the world body")
            pgids.append(int(gid))
        out["geom_pos"] = pgids

    if "jnt_range" in params.fields:
        jids = []
        for j in params.range_joints:
            jid = j if isinstance(j, int) else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            if not 0 <= jid < m.njnt:
                raise ValueError(f"PhysicsParams range_joints: no joint {j!r}")
            jt = int(m.jnt_type[jid])
            if jt not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                raise ValueError(f"PhysicsParams range_joints: joint {j!r} must be a hinge or slide")
            if not bool(m.jnt_limited[jid]):
                raise ValueError(f"PhysicsParams range_joints: joint {j!r} must have limited='true' in the model")
            jids.append(int(jid))
        out["jnt_range"] = jids

    return out


def check(m, params, terrain=None):
    if not active(params):
        return
    if "object_size" in params.fields and "geom_size" in params.fields:
        raise ValueError("PhysicsParams: use either geom_size (multi-geom) or object_size (single-geom), not both")
    if "terrain_mask" in params.fields and terrain is None:
        # Allowed at world_params.check (where terrain isn't passed); enforced at jax_ffi if terrain is None
        pass
    targets(m, params)


def resolve(m, params):
    if not active(params):
        return params
    ids = targets(m, params)
    kw = {}
    if "body_pose" in ids:
        kw["pose_bodies"] = tuple(ids["body_pose"])
    if "geom_size" in ids:
        kw["size_geoms"] = tuple(ids["geom_size"])
    if "geom_pos" in ids:
        kw["pos_geoms"] = tuple(ids["geom_pos"])
    if "jnt_range" in ids:
        kw["range_joints"] = tuple(ids["jnt_range"])
    return dataclasses.replace(params, **kw)


def bound_model(m, params):
    """Return a copy of m with conservative bounding radii/AABBs for size_geoms using size_max."""
    if not active(params) or "geom_size" not in params.fields:
        return m
    import mujoco

    mb = copy.deepcopy(m)
    ids = targets(m, params)["geom_size"]
    for gid, mx_t in zip(ids, params.size_max):
        mx = np.asarray(mx_t, np.float64)
        gt = int(m.geom_type[gid])
        mb.geom_size[gid] = mx
        if gt == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            r = float(mx[0])
            aabb = np.array([r, r, r], np.float64)
        elif gt == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            r = float(mx[0] + mx[1])
            aabb = np.array([mx[0], mx[0], mx[0] + mx[1]], np.float64)
        elif gt == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            r = float(np.hypot(mx[0], mx[1]))
            aabb = np.array([mx[0], mx[0], mx[1]], np.float64)
        elif gt == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            r = float(np.max(mx))
            aabb = mx.copy()
        else:  # box
            r = float(np.linalg.norm(mx))
            aabb = mx.copy()
        mb.geom_rbound[gid] = r
        mb.geom_aabb[gid] = np.concatenate([np.zeros(3), aabb])
    return mb


def _apply_body_pose(src, m, params, lay):
    bids = targets(m, params)["body_pose"]
    tab = [-1] * int(m.nbody)
    for k, b in enumerate(bids):
        tab[b] = k
    hdr = (
        f"#define PW_BPOSE {lay['body_pose'][0]}  // per-world body_pose (forest_engine.slot_params)\n"
        f"__device__ const signed char c_pw_pose[NB] = {{{', '.join(map(str, tab))}}};\n"
        "__device__ __forceinline__ const float* slot_bpos(const float* pw, int b) {\n"
        "  const int k = c_pw_pose[b];\n"
        "  return k >= 0 ? pw + PW_BPOSE + 7 * k : c_pos + 3 * b;\n"
        "}\n"
        "__device__ __forceinline__ const float* slot_bquat(const float* pw, int b) {\n"
        "  const int k = c_pw_pose[b];\n"
        "  return k >= 0 ? pw + PW_BPOSE + 7 * k + 3 : c_quat + 4 * b;\n"
        "}\n"
    )
    anchor_def = (
        "__device__ __forceinline__ void fwd_body(int b, const float* Qp, const float* Xp, const float* Wp, const float* Vp,\n"
        "                                         const float* ALp, const float* Ap, const float* qpos, const float* qvel,\n"
        "                                         const float* qacc, float* Q, float* X, float* W, float* V, float* AL,\n"
        "                                         float* A) {"
    )
    anchor_def_new = (
        "__device__ __forceinline__ void fwd_body(int b, const float* Qp, const float* Xp, const float* Wp, const float* Vp,\n"
        "                                         const float* ALp, const float* Ap, const float* qpos, const float* qvel,\n"
        "                                         const float* qacc, float* Q, float* X, float* W, float* V, float* AL,\n"
        "                                         float* A, const float* pw = nullptr) {"
    )
    if src.count(anchor_def) != 1:
        raise RuntimeError(f"slot_params (body_pose): fwd_body def found {src.count(anchor_def)} times")
    src = src.replace(anchor_def, hdr + anchor_def_new, 1)

    old_pos = "  fwd_hinge_pos(Qp, Xp, c_quat + 4 * b, c_pos + 3 * b, q0, X);"
    new_pos = "  fwd_hinge_pos(Qp, Xp, pw ? slot_bquat(pw, b) : c_quat + 4 * b, pw ? slot_bpos(pw, b) : c_pos + 3 * b, q0, X);"
    if src.count(old_pos) != 1:
        raise RuntimeError(f"slot_params (body_pose): fwd_hinge_pos call found {src.count(old_pos)} times")
    src = src.replace(old_pos, new_pos, 1)

    for old_call, new_call in (
        (
            "fwd_body(b, Qp, Xp, Wp, Vp, ALp, Ap, s.qpos, s.qvel, s.zero, Qb, Xb, Wb, Vb, ALb, Ab);",
            "fwd_body(b, Qp, Xp, Wp, Vp, ALp, Ap, s.qpos, s.qvel, s.zero, Qb, Xb, Wb, Vb, ALb, Ab, s.pw);",
        ),
        (
            "fwd_body(b, Qp, Xp, s.W[p], s.V[p], s.AL[p], s.A[p], s.q, s.v, s.a, s.Q[b], s.X[b], s.W[b], s.V[b],\n"
            "               s.AL[b], s.A[b]);",
            "fwd_body(b, Qp, Xp, s.W[p], s.V[p], s.AL[p], s.A[p], s.q, s.v, s.a, s.Q[b], s.X[b], s.W[b], s.V[b],\n"
            "               s.AL[b], s.A[b], s.pw);",
        ),
    ):
        if old_call in src:
            src = src.replace(old_call, new_call)
    return src


def _apply_jnt_range(src, m, params, lay):
    jids = targets(m, params)["jnt_range"]
    dofs = [int(m.jnt_dofadr[j]) for j in jids]
    tab = [-1] * int(m.nv)
    for k, d in enumerate(dofs):
        tab[d] = k
    n_jr = len(jids)
    hdr = (
        f"#define PW_JRANGE {lay['jnt_range'][0]}  // per-world jnt_range (forest_engine.slot_params)\n"
        f"#define NSLOT_JRANGE {n_jr}\n"
        f"__device__ const signed char c_pw_jrange[NV] = {{{', '.join(map(str, tab))}}};\n"
        "__device__ __forceinline__ float slot_jlo(const float* jrw, int i) {\n"
        "  const int k = c_pw_jrange[i];\n"
        "  return (jrw && k >= 0) ? jrw[2 * k] : c_jrange[2 * i];\n"
        "}\n"
        "__device__ __forceinline__ float slot_jhi(const float* jrw, int i) {\n"
        "  const int k = c_pw_jrange[i];\n"
        "  return (jrw && k >= 0) ? jrw[2 * k + 1] : c_jrange[2 * i + 1];\n"
        "}\n"
    )
    old_ld = (
        "__device__ __forceinline__ void limit_dists(int i, float q, float* dmin, float* dmax) {\n"
        "  *dmin = RSUB(q, c_jrange[2 * i]);\n"
        "  *dmax = RSUB(c_jrange[2 * i + 1], q);\n"
        "}"
    )
    new_ld = (
        hdr
        + "__device__ __forceinline__ void limit_dists(int i, float q, float* dmin, float* dmax, const float* jrw = nullptr) {\n"
        "  *dmin = RSUB(q, slot_jlo(jrw, i));\n"
        "  *dmax = RSUB(slot_jhi(jrw, i), q);\n"
        "}"
    )
    if src.count(old_ld) != 1:
        raise RuntimeError(f"slot_params (jnt_range): limit_dists def found {src.count(old_ld)} times")
    src = src.replace(old_ld, new_ld, 1)

    # Pass jrw into SimNT / Hand if persistent_sleep's sleep_finish calls limit_dists inside k_post.
    has_sleep_finish = "void sleep_finish(" in src
    if has_sleep_finish:
        for st_name in ("Sim", "SimP", "SimNT", "Adj", "Hand"):
            mark = f"struct {st_name} {{"
            if st_name == "Hand":
                src = src.replace(mark, mark + f"\n  float jrw[2 * NSLOT_JRANGE];  // (slot_params)", 1)
            else:
                src = src.replace(mark, mark + "\n  const float* jrw;  // (slot_params)", 1)
        # Load jrw from s.pw in Sim / SimP and hand over to Hand / SimNT
        load_mark = "  if (lane == 0) s.dampw = s.pw + (PW_DAMP >= 0 ? PW_DAMP : 0);\n"
        if load_mark in src:
            src = src.replace(load_mark, load_mark + "  if (lane == 0) s.jrw = s.pw + PW_JRANGE;  // (slot_params)\n")
        # Also set s.jrw on SimNT from g.jrw (in host.py / step.py)
        hand_copy = "s.qsm = g.qsm; s.dampw = g.dampw;"
        if hand_copy in src:
            src = src.replace(hand_copy, hand_copy + " s.jrw = g.jrw;")

    # Rewrite limit_dists(i, q, &a, &b) calls: sleep_finish runs inside k_post (SimNT has s.jrw),
    # all other call sites (k_pre, k_substep, k_adjoint) have s.pw.
    def _sub_ld(text, arg):
        return re.sub(
            r"limit_dists\(([^,\n]+),\s*([^,\n]+),\s*(&[^,\n]+),\s*(&[^)\n]+)\)",
            rf"limit_dists(\1, \2, \3, \4, {arg})",
            text,
        )

    if has_sleep_finish:
        sf_start = src.index("void sleep_finish(")
        sf_end = src.index("\n}\n", sf_start) + 3
        src = (
            _sub_ld(src[:sf_start], "s.pw + PW_JRANGE")
            + _sub_ld(src[sf_start:sf_end], "s.jrw")
            + _sub_ld(src[sf_end:], "s.pw + PW_JRANGE")
        )
    else:
        src = _sub_ld(src, "s.pw + PW_JRANGE")
    # Adjoint debug limit force sign (adjoint.py:1308)
    old_dbg = "acc = (q - c_jrange[2 * i] < c_jrange[2 * i + 1] - q ? 1.f : -1.f) * dbg[DBG_LIM_FORCE + i];"
    new_dbg = (
        "acc = (q - slot_jlo(s.pw + PW_JRANGE, i) < slot_jhi(s.pw + PW_JRANGE, i) - q ? 1.f : -1.f) * "
        "dbg[DBG_LIM_FORCE + i];"
    )
    if old_dbg in src:
        src = src.replace(old_dbg, new_dbg)
    return src


def _apply_geom_size(src, m, params, lay):
    from nablaengine.forest_engine import step

    cg = step.collision_geoms(m)
    gids = targets(m, params)["geom_size"]
    n_gs = len(gids)
    # Note: terrain builds append one pseudo geom row (NGEOMC + 1)
    ng_arr = len(cg) + (1 if "#define HAS_TERRAIN 1" in src else 0)
    tab = [-1] * ng_arr
    inv = []
    for k, gid in enumerate(gids):
        gi = cg.index(gid)
        tab[gi] = k
        inv.append(gi)

    gsize_ptr_re = re.compile(r"c_gsize\s*\+\s*3\s*\*\s*(\w+(?:\(\w+\))?)")
    gsize_idx_re = re.compile(r"c_gsize\[3\s*\*\s*(\w+)(?:\s*\+\s*(\d+))?\]")
    n0 = len(gsize_ptr_re.findall(src)) + len(gsize_idx_re.findall(src))
    if not n0:
        raise RuntimeError("slot_params (geom_size): no c_gsize read in engine text")
    src = gsize_ptr_re.sub(r"GSZ(\1)", src)
    src = gsize_idx_re.sub(lambda mt: f"GSZ({mt.group(1)})[{mt.group(2) or '0'}]", src)
    src = OS._GINDEX.sub(r"GIX(\1)", src)
    code = re.sub(r"//[^\n]*", "", src)
    rest = [x for x in re.findall(r"c_gsize[^\n]*", code) if not x.startswith("c_gsize[")]
    reads = re.findall(r"c_gsize\[[^\]]*\]", code)
    decl = [x for x in reads if re.fullmatch(r"c_gsize\[(\d+|NGEOMC \* 3|\(NGEOMC \+ 1\) \* 3)\]", x)]
    if rest or len(reads) != len(decl):
        raise RuntimeError(f"slot_params (geom_size): c_gsize reads left: {rest + [x for x in reads if x not in decl]}")

    hand = "  float gx[NGEOMC][3], gq[NGEOMC][4];  // k_pre_a's geom poses, for k_ccd\n"
    if hand in src:
        if src.count(hand) != 1:
            raise RuntimeError("slot_params (geom_size): struct Hand's geom poses found more than once")
        src = src.replace(hand, hand + "  float ssz[3 * NSLOT_GSIZE];  // per-world slot sizes (slot_params)\n")

    fns = OS.functions(src)
    takes, local = set(), set()
    while True:
        names = takes | OS._aliases(src, takes)
        changed = False
        for name, start, (pa, pb), body in fns:
            if body is None or name in takes or name in local:
                continue
            b = src[body[0]:body[1]]
            if "GSZ(" in b or "GIX(" in b or OS._calls(b, names):
                if "__global__" in src[start:pa]:
                    raise RuntimeError(f"slot_params (geom_size): kernel {name} needs slot sizes")
                if OS._has_state(src[pa:pb]):
                    local.add(name)
                else:
                    takes.add(name)
                    changed = True
        if not changed:
            break

    names = takes | OS._aliases(src, takes)
    edits = []
    for name, start, (pa, pb), body in fns:
        if name in takes:
            edits.append((pa, 0, _SSZ_ARG))
        if body is not None and name in local:
            edits.append((body[0], 0, "\n  const float* ssz = s.pw + PW_GSIZE;  // (slot_params)"))
    call = re.compile(r"\b(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True)) + r")(\s*\()")
    heads = {pa for name, _, (pa, _b), _ in fns if name in takes}
    for mt in call.finditer(src):
        if mt.end() in heads:
            continue
        edits.append((mt.end(), 0, "ssz, "))
    for pos, n, ins in sorted(edits, key=lambda e: e[0], reverse=True):
        src = src[:pos] + ins + src[pos + n:]

    defs = (
        f"#define PW_GSIZE {lay['geom_size'][0]}  // per-world geom_size (forest_engine.slot_params)\n"
        f"#define NSLOT_GSIZE {n_gs}\n"
        f"__device__ const signed char c_pw_gsize[{ng_arr}] = {{{', '.join(map(str, tab))}}};\n"
        f"__device__ const short c_pw_gsize_inv[{n_gs}] = {{{', '.join(map(str, inv))}}};\n"
        "#define GSZ(g) (c_pw_gsize[g] >= 0 ? ssz + 3 * c_pw_gsize[g] : c_gsize + 3 * (g))\n"
        "#define GIX(p) ((p) >= ssz && (p) < ssz + 3 * NSLOT_GSIZE ? "
        "c_pw_gsize_inv[(int)((p) - ssz) / 3] : (int)((p) - c_gsize) / 3)\n"
    )
    return defs + src


def _apply_geom_pos(src, m, params, lay):
    from nablaengine.forest_engine import step

    cg = step.collision_geoms(m)
    gids = targets(m, params)["geom_pos"]
    ng_arr = len(cg) + (1 if "#define HAS_TERRAIN 1" in src else 0)
    tab = [-1] * ng_arr
    for k, gid in enumerate(gids):
        tab[cg.index(gid)] = k
    hdr = (
        f"#define PW_GPOS {lay['geom_pos'][0]}  // per-world geom_pos (forest_engine.slot_params)\n"
        f"__device__ const signed char c_pw_gpos[{ng_arr}] = {{{', '.join(map(str, tab))}}};\n"
        "__device__ __forceinline__ const float* slot_gpos(const float* pw, int g) {\n"
        "  const int k = c_pw_gpos[g];\n"
        "  return (pw && k >= 0) ? pw + PW_GPOS + 3 * k : c_gpos + 3 * g;\n"
        "}\n"
    )
    old_def = "__device__ __forceinline__ void geom_pose(int g, const float* Qb, const float* Xb, float* gx, float* gq) {"
    new_def = "__device__ __forceinline__ void geom_pose(int g, const float* Qb, const float* Xb, float* gx, float* gq, const float* pw = nullptr) {"
    if src.count(old_def) != 1:
        raise RuntimeError(f"slot_params (geom_pos): geom_pose def found {src.count(old_def)} times")
    src = src.replace(old_def, hdr + new_def, 1)

    old_rot = "  qrot_rn(Qb, c_gpos + 3 * g, t);"
    new_rot = "  qrot_rn(Qb, slot_gpos(pw, g), t);"
    if src.count(old_rot) != 1:
        raise RuntimeError(f"slot_params (geom_pos): c_gpos read found {src.count(old_rot)} times")
    src = src.replace(old_rot, new_rot, 1)

    for old_call, new_call in (
        ("geom_pose(g, s.Q[b], s.X[b], s.gx[g], s.gq[g]);", "geom_pose(g, s.Q[b], s.X[b], s.gx[g], s.gq[g], s.pw);"),
        ("geom_pose(g, s.Q[b], s.X[b], s.sgx[g], s.sgq[g]);", "geom_pose(g, s.Q[b], s.X[b], s.sgx[g], s.sgq[g], s.pw);"),
    ):
        if old_call in src:
            src = src.replace(old_call, new_call)
    return src


def _apply_terrain_mask(src, m, params, lay):
    if "#define HAS_TERRAIN 1" not in src:
        return src
    k_mask = int(params.terrain_mask_count)
    hdr = (
        f"#define PW_TMASK {lay['terrain_mask'][0]}  // per-world static terrain element mask (forest_engine.slot_params)\n"
        f"#define NSLOT_TMASK {k_mask}\n"
        "__device__ __forceinline__ bool slot_ter_masked(const float* pw, int e) {\n"
        "#pragma unroll\n"
        "  for (int m = 0; m < NSLOT_TMASK; m++) {\n"
        "    const int me = (int)pw[PW_TMASK + m];\n"
        "    if (me >= 0 && me == e) return true;\n"
        "  }\n"
        "  return false;\n"
        "}\n"
    )
    anchor = "          int e = g_ter.citems[k];\n"
    if src.count(anchor) != 1:
        raise RuntimeError(f"slot_params (terrain_mask): collide_terrain element loop found {src.count(anchor)} times")
    src = src.replace(anchor, anchor + "          if (slot_ter_masked(s.pw, e)) continue;  // (slot_params)\n", 1)
    return hdr + src


def engine(src, m, params):
    if not active(params):
        return src
    lay = params.layout(m.nv)
    if "body_pose" in params.fields:
        src = _apply_body_pose(src, m, params, lay)
    if "geom_pos" in params.fields:
        src = _apply_geom_pos(src, m, params, lay)
    if "jnt_range" in params.fields:
        src = _apply_jnt_range(src, m, params, lay)
    if "geom_size" in params.fields:
        src = _apply_geom_size(src, m, params, lay)
    if "terrain_mask" in params.fields:
        src = _apply_terrain_mask(src, m, params, lay)
    return src


def host(src, engine_src, params):
    """Patch host.KERNEL for slot_params (k_pre_a -> k_ccd geom sizes; Hand jrw copy for persistent_sleep)."""
    if not active(params):
        return src
    if "jnt_range" in params.fields and "void sleep_finish(" in engine_src:
        split_mark = "  if (lane == 0) g.dampw = s.dampw;"
        if split_mark in src:
            src = src.replace(
                split_mark,
                split_mark
                + "\n  for (int i = lane; i < 2 * NSLOT_JRANGE; i += 32) g.jrw[i] = s.pw[PW_JRANGE + i];  // (slot_params)",
            )
        load_mark = "  if (lane == 0) s.dampw = s.pw + (PW_DAMP >= 0 ? PW_DAMP : 0);\n"
        if load_mark in src:
            src = src.replace(load_mark, load_mark + "  if (lane == 0) s.jrw = s.pw + PW_JRANGE;  // (slot_params)\n")
        hand_copy = "s.qsm = g.qsm; s.dampw = g.dampw;"
        if hand_copy in src:
            src = src.replace(hand_copy, hand_copy + " s.jrw = g.jrw;")

    if "geom_size" in params.fields:
        takes = {name for name, _, (pa, pb), _ in OS.functions(engine_src) if engine_src.startswith(_SSZ_ARG, pa)}
        if not takes:
            raise RuntimeError("slot_params (geom_size): no function takes ssz in engine text")
        names = takes | OS._aliases(engine_src, takes) | OS._aliases(src, takes)
        old = "  Hand& g = work[w];\n  const int g1 = PG1(pair), g2 = PG2(pair), t1 = c_gtype[g1], t2 = c_gtype[g2];\n"
        copy_ = (
            "  for (int i = lane; i < NGEOMC; i += 32) {\n    for (int t = 0; t < 3; t++) g.gx[i][t] = s.gx[i][t];\n"
            "    for (int t = 0; t < 4; t++) g.gq[i][t] = s.gq[i][t];\n  }\n"
        )
        if "k_ccd" in src:
            if src.count(old) != 1 or src.count(copy_) != 1:
                raise RuntimeError("slot_params (geom_size): k_ccd / k_pre_a anchors not found once")
            src = src.replace(
                old,
                old.replace(
                    "  Hand& g = work[w];\n",
                    "  Hand& g = work[w];\n  const float* ssz = g.ssz;  // (slot_params: k_pre_a's)\n",
                ),
            )
            src = src.replace(
                copy_,
                copy_
                + "  for (int i = lane; i < 3 * NSLOT_GSIZE; i += 32) g.ssz[i] = s.pw[PW_GSIZE + i];  // (slot_params)\n",
            )
        for name, start, (pa, pb), body in reversed(OS.functions(src)):
            if body is None:
                continue
            b = src[body[0]:body[1]]
            if "GSZ(" in b or "c_gsize" in b:
                raise RuntimeError(f"slot_params (geom_size): host function {name} reads a geom size")
            nb = re.sub(r"\b(" + "|".join(map(re.escape, names)) + r")(\s*\()", r"\1\2ssz, ", b)
            if nb != b:
                if name != "k_ccd":
                    raise RuntimeError(f"slot_params (geom_size): host function {name} calls narrowphase")
                src = src[:body[0]] + nb + src[body[1]:]
    return src
