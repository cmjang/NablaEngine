"""forest_engine.level_tree alone (the level-scheduled factor, solve and M v of models with more than 64 dofs): robot, random
and given trees, random matrices on the tree's pattern, against NumPy in float64. Run it on a new model before training:
one wrong row here is a wrong gradient there (ptxas 12.6 miscompiled an earlier form of the code on one random tree).

  python scripts/forest/level_tree_check.py [--seeds 0,12] [--xml model.xml ...] [--arch sm_86]"""
import argparse
import ctypes
import random
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from nablaengine.forest_engine import level_tree

WORLDS = 256


def chain(par, p, n):
    for _ in range(n):
        par.append(p)
        p = len(par) - 1
    return p


def g1(fingers, obj=0):
    """G1's tree: base, two legs, waist, two arms with these fingers; obj dofs above the base (the fill of grasped objects)."""
    par = []
    b = chain(par, chain(par, -1, obj) if obj else -1, 6)
    for _ in range(2):
        chain(par, b, 6)
    w = chain(par, b, 3)
    for _ in range(2):
        a = chain(par, w, 7)
        for n in fingers:
            chain(par, a, n)
    return par


def rand_tree(seed):
    R = random.Random(seed)
    par = []
    r = chain(par, -1, 6) if R.random() < .4 else -1
    b = chain(par, r if R.random() < .5 else -1, R.randint(3, 7))
    n = R.randint(66, 126)
    if R.random() < .5:
        b = chain(par, b, R.randint(1, 3))
    for _ in range(R.randint(0, 4)):
        chain(par, R.choice([b, 0]), R.randint(2, 7))
    for _ in range(R.randint(1, 4)):
        a = chain(par, b, R.randint(1, 7))
        for _ in range(R.randint(2, 6)):
            e = chain(par, a, R.randint(1, 5))
            if R.random() < .15:
                for _ in range(2):
                    chain(par, e, R.randint(1, 3))
    while len(par) < n:
        chain(par, R.choice([b, -1]), R.randint(2, 6))
    return par if len(par) <= 126 else rand_tree(seed + 1000)


def model_trees(path):
    import mujoco
    from nablaengine.forest_engine import nv128
    m = mujoco.MjModel.from_xml_path(path)
    H, Q = nv128.level_plans(m)
    if H is None:
        return {}
    name = Path(path).stem
    return {f"{name}:H": H["par"]} | ({f"{name}:M": Q["par"]} if Q is not None and Q is not H else {})


KERNEL = """
#define NV {nv}
#define NNZ {nnz}
__global__ void k(const float* A, const float* b, float* L, float* x, float* x2, float* mv) {{
  __shared__ float M[NNZ], R[NNZ], y[NV], z[NV], q[NV];
  const int l = threadIdx.x, w = blockIdx.x;
  for (int e = l; e < NNZ; e += 32) {{ M[e] = A[w * NNZ + e]; R[e] = -7.f; }}
  for (int e = l; e < NV; e += 32) y[e] = z[e] = b[w * NV + e];
  __syncwarp();
  t_mv(M, y, q, t_row, l);
  t_chol<true>(M, R, y, t_row, l);
  t_solve(R, z, t_row, l);
  for (int e = l; e < NNZ; e += 32) L[w * NNZ + e] = R[e];
  for (int e = l; e < NV; e += 32) {{ x[w * NV + e] = y[e]; x2[w * NV + e] = z[e]; mv[w * NV + e] = q[e]; }}
}}
extern "C" int go(const float* A, const float* b, float* L, float* x, float* x2, float* mv, int n) {{
  const size_t sa = 4ul * n * NNZ, sb = 4ul * n * NV;
  float* d[6];
  const size_t sz[6] = {{sa, sb, sa, sb, sb, sb}};
  for (int i = 0; i < 6; i++) if (cudaMalloc(d + i, sz[i])) return -1;
  cudaMemcpy(d[0], A, sa, cudaMemcpyHostToDevice);
  cudaMemcpy(d[1], b, sb, cudaMemcpyHostToDevice);
  k<<<n, 32>>>(d[0], d[1], d[2], d[3], d[4], d[5]);
  float* out[4] = {{L, x, x2, mv}};
  for (int i = 0; i < 4; i++) cudaMemcpy(out[i], d[i + 2], sz[i + 2], cudaMemcpyDeviceToHost);
  const int e = cudaGetLastError();
  for (float* p : d) cudaFree(p);
  return e;
}}
"""


def build(name, par, work, arch):
    P = level_tree.plan(par)
    if P is None:
        return None
    st = np.concatenate([[0], np.cumsum([d + 1 for d in P["dep"]])])
    G = level_tree.gen(P, "t")
    stem = name.replace(":", "_")
    cu, so = work / f"{stem}.cu", work / f"{stem}.so"
    cu.write_text(level_tree.COMMON + G.tables() + G.row_table("t_row", list(st[:-1])) + G.chol() + G.solve() + G.mv()
                  + KERNEL.format(nv=len(par), nnz=int(st[-1])))
    r = subprocess.run(["nvcc", "-shared", "-Xcompiler", "-fPIC", f"-arch={arch}", "-O3", "-std=c++17", "-o", str(so), str(cu)],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{name}: {r.stderr[-2000:]}")
    return P, st, so


def check(name, par, built):
    P, st, so = built
    nv, nnz, dep = len(par), int(st[-1]), P["dep"]
    rng = np.random.default_rng(0)
    path = []
    for i in range(nv):
        a, j = [], i
        while j >= 0:
            a.append(j)
            j = par[j]
        path.append(a[::-1])
    R = np.zeros((WORLDS, nv, nv))
    for i in range(nv):
        R[:, i, path[i]] = .3 * rng.normal(size=(WORLDS, len(path[i])))
        R[:, i, i] = rng.uniform(.5, 2, WORLDS)
    A, b = np.einsum("wki,wkj->wij", R, R), rng.normal(size=(WORLDS, nv))
    Af, Rf = np.zeros((WORLDS, nnz), np.float32), np.zeros((WORLDS, nnz))
    for i in range(nv):
        Af[:, st[i]:st[i + 1]], Rf[:, st[i]:st[i + 1]] = A[:, i, path[i]], R[:, i, path[i]]
    bf = b.astype(np.float32)
    out = [np.zeros_like(Af)] + [np.zeros_like(bf) for _ in range(3)]
    ptr = [a.ctypes.data_as(ctypes.c_void_p) for a in (Af, bf, *out)]
    err = ctypes.CDLL(str(so)).go(*ptr, WORLDS)
    X = np.linalg.solve(A, b[..., None])[..., 0]
    ref = np.linalg.solve(A.astype(np.float32), bf[..., None])[..., 0]
    rel = lambda a, t: np.abs(a - t).max(1) / np.abs(t).max(1)
    e = [rel(o, t) for o, t in zip(out, (Rf, X, X, np.einsum("wij,wj->wi", A, b)))]
    r = float(np.median(rel(ref, X)))
    med = [float(np.median(x)) for x in e]
    worst = max(float(x.max()) for x in e[:3])
    ok = err == 0 and all(np.isfinite(o).all() for o in out) and worst < 200 * float(rel(ref, X).max()) + 1e-4 and med[0] < 2e-5 and max(med[1:3]) < 20 * r + 1e-6 and float(e[3].max()) < 1e-5
    print(f"{name:14} nv {nv:3} levels {P['D']:2} slots {P['S']}  R {med[0]:.0e}  solve {med[1]:.0e} {med[2]:.0e} (dense float32 "
          f"{r:.0e})  M v {med[3]:.0e}  worst {worst:.0e}  {'ok' if ok else 'BAD'}", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="0,12", help="random trees lo,hi")
    ap.add_argument("--xml", nargs="*", default=[])
    ap.add_argument("--arch", default="sm_86")
    a = ap.parse_args()
    trees = {"g1_67": g1([4] * 4), "g1_83": g1([4, 5, 5, 5, 5]), "g1_83_obj": g1([4, 5, 5, 5, 5], 6),
             "g1_83_2obj": g1([4, 5, 5, 5, 5], 13), "g1_deep": g1([4] * 4, 18)}
    trees["g1_83_flip"] = [82 - p if p >= 0 else -1 for p in reversed(trees["g1_83"])]
    for s in range(*map(int, a.seeds.split(","))):
        trees[f"rand{s}"] = rand_tree(s)
    for x in a.xml:
        t = model_trees(x)
        if not t:
            print(f"{x}: not placed (the serial code stays)")
        trees |= t
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(12) as ex:
        built = dict(zip(trees, ex.map(lambda kv: build(*kv, Path(d), a.arch), trees.items())))
        bad = [n for n, b in built.items() if b is not None and not check(n, trees[n], b)]
    print(f"{len(trees)} trees, {sum(b is None for b in built.values())} not placed, bad: {bad or 'none'}")
    raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()
