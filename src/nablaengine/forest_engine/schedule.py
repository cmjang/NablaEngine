"""Optional one-warp tree scheduling for forest's packed solver (up to 128 DOFs, 64 trees).

Collision detection always sees the whole forest. Scheduling is local to a
substep, including in reverse, where the tape supplies the mask and pair ids.
"""

import math
import os


def _edit(src, anchor, replacement):
    if src.count(anchor) != 1:
        raise ValueError(f"forest schedule expected one occurrence of {anchor!r}")
    return src.replace(anchor, replacement)


def host(src):
    for anchor, copy in (
        ("g.ncon = s.ncon; g.nefc = s.nefc;", "g.awake = s.awake;"),
        ("s.ncon = g.ncon; s.nefc = nefc;", "s.awake = g.awake;"),
    ):
        src = _edit(src, anchor, anchor + " " + copy)
    return src


_DEVICE = r"""
using TreeBits = unsigned long long;
__device__ const unsigned char tree_id[NV] = {@IDS@};
__device__ const TreeBits tree_dofs[NTREE] = {@DOFS@};

__device__ __forceinline__ bool live(TreeBits awake, int i) {
  return (awake >> tree_id[i]) & 1ull;
}
__device__ __forceinline__ TreeBits warp_union(TreeBits a) {
#pragma unroll
  for (int i = 16; i; i >>= 1) a |= __shfl_xor_sync(0xffffffffu, a, i);
  return a;
}

// One bit per DOF. World contacts and local limit/friction rows never join trees.
// Reverse traverses the same edges, even at a change of contact zone.
template<bool REPLAY, class S>
__device__ inline void partition(S& s, int lane, int n) {
  __syncwarp();
  TreeBits lo = lane < NTREE && ((s.awake >> lane) & 1ull) ? tree_dofs[lane] : 0;
  TreeBits hi = lane+32 < NTREE && ((s.awake >> (lane+32)) & 1ull) ? tree_dofs[lane+32] : 0;
  if constexpr (@ISLANDS@) {
    for (int base = 0; base < n; base += 32) {
      int c = base+lane, edge = -1;
      if (c < n) {
        int pr;
        if constexpr (REPLAY) pr = s.con[c] & 65535u;
        else pr = s.con_pair[c];
        int a = c_gbody[PG1(pr)], b = c_gbody[PG2(pr)];
        if (a && b) {
          int i = tree_id[c_dadr[a]], j = tree_id[c_dadr[b]];
          if (i != j) edge = min(i,j) + 64*max(i,j);
        }
      }
      // All members hold their entire component. Merge both sets for
      // every distinct edge, so a chain of any length needs only one pass.
      unsigned same = __match_any_sync(0xffffffffu, edge);
      unsigned edges = __ballot_sync(0xffffffffu, edge >= 0 && lane == __ffs(same)-1);
      while (edges) {
        int e = __shfl_sync(0xffffffffu, edge, __ffs(edges)-1);
        edges &= edges-1;
        int i = e & 63, j = e >> 6;
        TreeBits x = __shfl_sync(0xffffffffu, i < 32 ? lo : hi, i & 31);
        TreeBits y = __shfl_sync(0xffffffffu, j < 32 ? lo : hi, j & 31);
        if (lo & (x | y)) lo = x | y;
        if (hi & (x | y)) hi = x | y;
      }
    }
  } else {
    lo = hi = warp_union(lo | hi);
  }
  if (lane < NTREE) s.block[lane] = lo;
  if (lane+32 < NTREE) s.block[lane+32] = hi;
  __syncwarp();
}

__device__ __forceinline__ float rcp_step(float d);
__device__ __forceinline__ float div_fast(float y, float d, float r2);

// Each lane owns one or two rows. At a given iteration each block works
// on its own next pivot. All reads and writes stay within that block.
template<bool FACTOR, bool MASS, bool REUSE = false, class S>
__device__ __noinline__ void block_solve(S& s, const float* A, float* b, int lane) {
  constexpr int R = (NV+31)/32;
  TreeBits group[R], cols[R];
  float rhs[R], diag[R], rcp[R];
  float* L = s.L;
  __syncwarp();
#pragma unroll
  for (int r = 0; r < R; r++) {
    int i = lane + 32*r;
    TreeBits mask = 0;
    if (i < NV && live(s.awake,i)) {
      int t = tree_id[i];
      if constexpr (MASS) mask = tree_dofs[t];
      else mask = s.block[t];
    }
    group[r] = cols[r] = mask;
    rhs[r] = mask ? b[i] : 0.f;
    if constexpr (!FACTOR) {
      diag[r] = mask ? L[TRI(i,i)] : 1.f;
      rcp[r] = REUSE ? 1.f/diag[r] : rcp_step(diag[r]);
    }
  }
  bool more = true;
  while (more) {
    float x[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
      int i = lane + 32*r, j = __ffsll(cols[r])-1;
      if (j < 0 || i < j) continue;
      if constexpr (FACTOR) {
        float d = A[TRI(i,j)];
        for (TreeBits p = group[r] ^ cols[r]; p; p &= p-1) {
          int k = __ffsll(p)-1;
          d = __fmaf_rn(-L[TRI(i,k)],L[TRI(j,k)],d);
        }
        if (i == j) {
          d = fmaxf(d,1e-30f);
          float inv;
          asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(d));
          inv *= __fmaf_rn(-0.5f*d*inv,inv,1.5f);
          s.diag_inv[i] = inv;
          L[TRI(i,i)] = d*inv;
          rhs[r] *= inv;
        }
        x[r] = d;
      } else if (i == j) {
        rhs[r] = REUSE ? rhs[r]*rcp[r] : div_fast(rhs[r],diag[r],rcp[r]);
      }
      if (i == j) b[i] = rhs[r];
    }
    __syncwarp();
    bool left = false;
#pragma unroll
    for (int r = 0; r < R; r++) {
      int i = lane + 32*r, j = __ffsll(cols[r])-1;
      if (j >= 0 && i > j) {
        if constexpr (FACTOR) L[TRI(i,j)] = x[r]*s.diag_inv[j];
        rhs[r] = __fmaf_rn(-L[TRI(i,j)],b[j],rhs[r]);
      }
      cols[r] &= cols[r]-1;
      left |= cols[r] != 0;
    }
    __syncwarp();
    more = __any_sync(0xffffffffu,left);
  }
#pragma unroll
  for (int r = 0; r < R; r++) cols[r] = group[r];
  do {
    bool left = false;
#pragma unroll
    for (int r = 0; r < R; r++) {
      int i = lane + 32*r, j = 63-__clzll(cols[r]);
      if (i == j) {
        // Keep the baseline FP32 summation order. chol_resolve processes
        // the tail and then descending groups of eight, each ascending.
        for (TreeBits p = group[r] ^ cols[r]; p;) {
          int k = 63-__clzll(p);
          if constexpr (REUSE) {
            int first = min(32, k & ~7);
            k = first + __ffsll(p >> first)-1;
          } else if constexpr (FACTOR) {
            if ((MASS && CHOL_TREES) || (!MASS && CHOL_COMPS && __popcll(group[r]) <= CB))
              k = __ffsll(p)-1;
            else if (CHOL_BCAST && k >= 32) k = 31+__ffsll(p >> 32);
          }
          rhs[r] = __fmaf_rn(-L[TRI(k,i)],b[k],rhs[r]);
          p ^= 1ull << k;
        }
        if constexpr (FACTOR) b[i] = rhs[r]*s.diag_inv[i];
        else b[i] = REUSE ? rhs[r]*rcp[r] : div_fast(rhs[r],diag[r],rcp[r]);
      }
      if (j >= 0) cols[r] ^= 1ull << j;
      left |= cols[r] != 0;
    }
    __syncwarp();
    more = __any_sync(0xffffffffu,left);
  } while (more);
}
"""


# Keep connected components in tree space for the wide solver. Each lane
# expands its component into two words just once before triangular solves.
_WIDE = r"""
struct Columns {
  TreeBits lo, hi;
  __device__ operator bool() const { return lo || hi; }
  __device__ int first() const { return lo ? __ffsll(lo)-1 : hi ? 63+__ffsll(hi) : -1; }
  __device__ int last() const { return hi ? 127-__clzll(hi) : 63-__clzll(lo); }
  __device__ void pop() { if (lo) lo &= lo-1; else hi &= hi-1; }
  __device__ void erase(int k) {
    if (k < 64) lo &= ~(1ull << k);
    else hi &= ~(1ull << (k-64));
  }
  __device__ Columns operator^(Columns b) const { return {lo ^ b.lo, hi ^ b.hi}; }
};
__device__ const Columns wide_dofs[NTREE] = {@WIDE@};
__device__ __forceinline__ Columns expand_trees(TreeBits trees) {
  Columns c = {};
  for (; trees; trees &= trees-1) {
    int t = __ffsll(trees)-1;
    c.lo |= wide_dofs[t].lo;
    c.hi |= wide_dofs[t].hi;
  }
  return c;
}
"""


def _wide_device(dofs):
    masks = [int(v[:-3], 16) for v in dofs]
    wide = ",".join(f"{{{v & ((1<<64)-1)}ull,{v>>64}ull}}" for v in masks)
    src = _WIDE.replace("@WIDE@", wide)
    dev = _DEVICE.replace("using TreeBits = unsigned long long;", "using TreeBits = unsigned long long;\n" + src)
    dev = dev.replace("@DOFS@", ",".join(f"{1<<i}ull" for i in range(len(masks))))
    # Wide dense triangular solves descend in DOF order without the small
    # solver's special cases for 32/64 lanes.
    a = dev.index("          if constexpr (REUSE) {")
    b = dev.index("          rhs[r] = __fmaf_rn", a)
    dev = dev[:a] + dev[b:]
    for old, new in (
        ("TreeBits group[R]", "Columns group[R]"),
        ("group[r] = cols[r] = mask;", "group[r] = cols[r] = expand_trees(mask);"),
        ("__ffsll(cols[r])-1", "cols[r].first()"),
        ("63-__clzll(cols[r])", "cols[r].last()"),
        ("TreeBits p = group", "Columns p = group"),
        ("p &= p-1", "p.pop()"),
        ("__ffsll(p)-1", "p.first()"),
        ("63-__clzll(p)", "p.last()"),
        ("cols[r] &= cols[r]-1;", "cols[r].pop();"),
        ("p ^= 1ull << k;", "p.erase(k);"),
        ("cols[r] ^= 1ull << j;", "cols[r].erase(j);"),
    ):
        dev = dev.replace(old, new)
    return dev


def _solves(src, m, sleeping, islands):
    ids, dofs = [], []
    for t, (start, n) in enumerate(zip(m.tree_dofadr, m.tree_dofnum)):
        ids.extend([str(t)] * int(n))
        dofs.append(hex(((1 << int(n)) - 1) << int(start)) + "ull")
    code = (
        (_wide_device(dofs) if m.nv > 64 else _DEVICE).replace("@IDS@", ",".join(ids))
        .replace("@DOFS@", ",".join(dofs))
        .replace("@ISLANDS@", "true" if islands else "false")
    )
    src = _edit(src, "struct Sim {", code + "\nstruct Sim {")
    for name in ("Sim", "SimNT", "Adj", "SimP", "Hand"):
        if name == "Hand" and not sleeping:
            continue
        fields = "TreeBits awake;" if sleeping else "static constexpr TreeBits awake = ~0ull;"
        if name != "Hand":
            fields += " float diag_inv[NV];"
        if name not in ("Hand", "SimP"):
            fields += " TreeBits block[NTREE];"
        if islands and name in ("Sim", "SimNT"):
            fields += " unsigned peers[MAXCON];"
        anchor = "struct " + name + " {"
        end = src.index("\n", src.index(anchor))
        src = src[:end] + "\n  " + fields + src[end:]
    mark = "  // Newton solver from the warm start"
    src = _edit(src, mark, "  partition<false>(s, lane, ncon);\n" + mark)
    # The implicitfast free-body gyroscopic correction solves three
    # additional Q right hand sides (one also uses s.lam).
    start = src.index("void adj_solves(")
    cut = src.index("s.L[e] = __ldcs(rec + OFF_LH", start)
    qsolve = src[start:cut]
    for vec in ("y", "lam", "ny"):
        qsolve = qsolve.replace(
            f"tri_solve_packed(s.L, s.{vec}, lane);", f"block_solve<false,true>(s, s.L, s.{vec}, lane);"
        )
    if "block_solve<false,true>(s, s.L, s.y, lane);" not in qsolve:
        raise ValueError("forest schedule missing implicit solve")
    src = src[:start] + qsolve + src[cut:]
    mark = "  tri_solve_packed(s.L, s.lam, lane);"
    src = _edit(
        src,
        mark,
        """  partition<true>(s, lane, s.hdr & 255);
  block_solve<false,false>(s, s.L, s.lam, lane);""",
    )
    src = _edit(src, "CHOL_H_SOLVE(s.L, s.L, s.p, lane, s.cbuf);", "block_solve<true,false>(s, s.L, s.p, lane);")
    src = _edit(src, "chol_resolve(s.L, s.p, lane, s.cbuf);", "block_solve<false,false,true>(s, s.L, s.p, lane);")
    for a, b in (("M", "qacc0"), ("L", "tmp")):
        src = _edit(
            src,
            f"CHOL_M_SOLVE(s.{a}, s.L, s.{b}, lane, s.cbuf);",
            f"block_solve<true,true>(s, s.{a}, s.{b}, lane);",
        )
    if islands:
        mark = "    world[q] = __ballot_sync(0xffffffffu, w);"
        src = _edit(
            src,
            mark,
            mark
            + """
    int body = b1 ? b1 : b2;
    TreeBits key = c < ncon && body ? s.block[tree_id[c_dadr[body]]] : 0;
    unsigned peers = __match_any_sync(0xffffffffu, key);
    if (c < ncon) s.peers[c] = peers;""",
        )
        mark = "  for (unsigned m = act[q] & (pass ? ~world[q] : world[q]); m;) {"
        src = _edit(
            src,
            mark,
            """  for (unsigned pool = act[q] & (pass ? ~world[q] : world[q]); pool;)
  for (unsigned m = pool & s.peers[32*q + __ffs(pool)-1]; m;) {""",
        )
        src = _edit(src, "    m &= ~gm;", "    m &= ~gm; pool &= ~gm;")
    return src


def engine(src, m, params, sleeping, sleep_tol, islands, bam):
    if m.nv > 64:
        from nablaengine.forest_engine import nv128
        if nv128.sparse(m):
            raise ValueError("Wide schedules require packed factors. Set DK_NV128_MCHOL=dense for this build")
    if m.ntree > 64 or m.neq or m.ntendon or bam is not None:
        raise ValueError("tree schedules require packed forest (at most 64 trees) without equality, tendon or BAM")
    if m.opt.noslip_iterations or os.getenv("DK_FOREST_TREE_CHOL", "0") != "0":
        raise ValueError("tree scheduling requires noslip_iterations=0 and DK_FOREST_TREE_CHOL=0")
    if sleeping and not (math.isfinite(sleep_tol) and 1e-37 <= sleep_tol <= 3e38):
        raise ValueError("sleep_tol must be a positive normal FP32 value")
    src = _solves(src, m, sleeping, islands)
    return _sleep(src, m, params, sleep_tol) if sleeping else src


_WAKE = r"""
  __syncwarp();
  TreeBits votes = 0;
  for (int i = lane; i < NV; i += 32) {
    s.qsm[i] = 0.f;
    int a = ACT_OF(i);
    bool on = !(fabsf(s.qvel[i]) < @TOL@) || c_floss[i] > 0.f;
    if (a >= 0)
      on |= ctrl[a] != 0.f || c_ctrlr[2*i] > 0.f || c_ctrlr[2*i+1] < 0.f ||
            @KQ@ * s.qpos[DQADR(i)] != 0.f;
    if (c_jlim[i] != 0.f) {
      float lo, hi;
      limit_dists(i, s.qpos[DQADR(i)], &lo, &hi);
      on |= fminf(lo,hi) < 0.f;
    }
    if (on) votes |= 1ull << tree_id[i];
  }
#if defined(PW_XFRC) && PW_XFRC >= 0
  for (int b = lane+1; b < NB; b += 32) {
    int slot = XFRC_SLOT(b);
    if (slot >= 0)
      for (int j = 0; j < 6; j++)
        if (s.pw[PW_XFRC + 9*slot + j] != 0.f) votes |= 1ull << tree_id[c_dadr[b]];
  }
#endif
  for (int c = lane; c < min(s.ncon, MAXCON); c += 32) {
    int pr = s.con_pair[c], a = c_gbody[PG1(pr)], b = c_gbody[PG2(pr)];
    if (a) votes |= 1ull << tree_id[c_dadr[a]];
    if (b) votes |= 1ull << tree_id[c_dadr[b]];
  }
  votes = warp_union(votes);
  if (!lane) s.awake = votes;
  __syncwarp();
"""

_BIAS = """
  __syncwarp();
  // RNE at rest also detects gravity loads, including pendula and free fall.
  TreeBits loads = 0;
  for (int i = lane; i < NV; i += 32)
    if (s.qsm[i] != 0.f) loads |= 1ull << tree_id[i];
  loads = warp_union(loads);
  if (!lane) s.awake |= loads;
  __syncwarp();
"""

_STOP = """
  __syncwarp();
  for (int b = 1 + lane; b < NB; b += 32) if (!live(s.awake, c_dadr[b])) {
    for (int k = 0; k < (JT_OF(b) == JFREE ? 7 : 1); k++) s.qbar[c_qadr[b]+k] = 0.f;
    for (int k = 0; k < (JT_OF(b) == JFREE ? 6 : 1); k++) s.vbar[c_dadr[b]+k] = 0.f;
  }
  __syncwarp();
"""


def _guard(text):
    for key in ("b >= 1 && b < NB", "b >= 1", "d == L", "c_depth[b] == L"):
        text = text.replace(f"if ({key})", f"if ({key} && live(s.awake,c_dadr[b]))")
    return text.replace("&& c_nchild[b] > 0)", "&& c_nchild[b] > 0 && live(s.awake,c_dadr[b]))")


def _sleep(src, m, params, tol):
    # Move the existing collision phase ahead of the dynamics. AL and A now
    # span collision, so they must not alias the candidate / geom pose scratch.
    overlay = "float AL[NB][3], A[NB][3], F[NB][3], N[NB][3], J[NB][10];"
    if src.count(overlay) != 2:
        raise ValueError("unexpected forest collision overlay")
    src = src.replace(overlay, "float F[NB][3], N[NB][3], J[NB][10];")
    for name in ("Sim", "SimP"):
        mark = "struct " + name + " {"
        src = _edit(src, mark, mark + "\n  float AL[NB][3], A[NB][3];")
    first = src.index("  if constexpr (PHASE != 1) {")
    collision = src.index("  // collision\n  if constexpr (PHASE == 2)", first)
    end = src.index("  PROF(2);", collision) + len("  PROF(2);")
    after_bias = src.index("\n", src.index(" torques(b,", first))
    motion = src[first:after_bias]
    if any(m.opt.gravity) or (params and "gravity" in params.fields):
        motion += _BIAS
    else:
        motion = _guard(motion)
    crb = src[after_bias:collision]
    crb = crb.replace(
        "if (b >= 1 && b < NB && JT_OF(b)", "if (b >= 1 && b < NB && live(s.awake,c_dadr[b]) && JT_OF(b)"
    )
    crb = crb.replace(
        "if (b >= 1) {  // (nb64: NB > 32, the rows", "if (b >= 1 && live(s.awake,c_dadr[b])) {  // the rows"
    )
    crb = _edit(crb, "if (i < NV) {\n      float act", "if (i < NV && live(s.awake,i)) {\n      float act")
    kq = "AKP(i)" if "AKP(i) * s.qpos" in crb else "c_kq[i]"
    wake = _WAKE.replace("@TOL@", f"{tol:.9e}f").replace("@KQ@", kq)
    src = src[:first] + src[collision:end] + wake + motion + crb + src[end:]
    mark = "  partition<false>(s, lane, ncon);"
    src = _edit(
        src,
        mark,
        mark
        + """
  for (int i = lane; i < NV; i += 32) if (!live(s.awake,i)) s.qacc[i] = 0.f;
  __syncwarp();""",
    )
    # OFF_RESERVED already stores nlim for nv128. Preserve it before the mask.
    lo, hi = (" + 1", " + 2") if m.nv > 64 else ("", " + 1")
    mask = f"""__stcs(rec + OFF_RESERVED{lo}, __uint_as_float((unsigned)s.awake));
      __stcs(rec + OFF_RESERVED{hi}, __uint_as_float((unsigned)(s.awake >> 32)));"""
    if m.nv > 64:
        mark = "__stcs(rec + OFF_RESERVED, __uint_as_float((unsigned)(s.nefc_dof - NFLOSS)));"
        src = _edit(src, mark, mark + "\n      " + mask)
    else:
        src = _edit(src, "__stcs(rec + OFF_RESERVED, 0.f);", mask)
    src = _edit(src, "s.qvel[i] += h * s.tmp[i];", "if (live(s.awake,i)) s.qvel[i] += h * s.tmp[i];")
    src = _edit(
        src, "  // free joints: integrate_root;", " if (live(s.awake,c_dadr[b]))  // free joints: integrate_root;"
    )
    src = _edit(
        src,
        "s.hdr = (int)hd;",
        f"""s.hdr = (int)hd;
    s.awake = __float_as_uint(__ldcs(rec + OFF_RESERVED{lo})) |
              ((TreeBits)__float_as_uint(__ldcs(rec + OFF_RESERVED{hi})) << 32);""",
    )
    start = src.index("void adj_poses(")
    end = src.index("void adj_integrator(", start)
    src = src[:start] + _guard(src[start:end]) + src[end:]
    # No taped contact can read a sleeping body's pose or joint axis.
    # The reduction still shuffles across all lanes, including inactive ones.
    start = src.index("void adj_contacts(Adj&")
    geom = src.index("  // geom_poses (step.py)", start)
    prefix = src[:geom]
    body = src[geom:].replace(
        "    const int b = c_gbody[g];",
        "    const int b = c_gbody[g]; if (b && !live(s.awake,c_dadr[b])) continue;",
        1,
    )
    for b in ("lane", "bl"):
        key = f"const bool body = {b} >= 1 && {b} < NB"
        body = body.replace(key + ";", key + f" && live(s.awake,c_dadr[{b}]);")
    src = prefix + body
    src = src.replace(
        "r[k] = b < NB ? s.X[b][k] - s.X[p][k] : 0.f;",
        "r[k] = b >= 1 && b < NB && live(s.awake,i) ? s.X[b][k] - s.X[p][k] : 0.f;",
    )
    src = _edit(src, "s.abar[i] = h * s.vbar[i];", "s.abar[i] = live(s.awake,i) ? h * s.vbar[i] : 0.f;")
    src = src.replace("fg_solve(s, f, h);", "if (live(s.awake,c_fg_dof[f])) fg_solve(s, f, h);")
    src = src.replace(
        "    const int d0 = c_fg_dof[f];", "    const int d0 = c_fg_dof[f]; if (!live(s.awake,d0)) continue;"
    )
    src = src.replace("if (!JT_FREE_DOF(i)) s.", "if (!JT_FREE_DOF(i) && live(s.awake,i)) s.")
    src = src.replace("if (!JT_FREE_B(b)) continue;", "if (!JT_FREE_B(b) || !live(s.awake,c_dadr[b])) continue;")
    src = _edit(
        src,
        "  APROF(APROF_RECORD);",
        """  APROF(APROF_RECORD);
  if (!s.awake) {
    for (int i = lane; i < NQ; i += 32) s.qbar[i] = 0.f;
    for (int i = lane; i < NV; i += 32) s.vbar[i] = 0.f;
    __syncwarp();
    return;
  }""",
    )
    mark = "  adj_compose(s, lane" + (", rec" if "adj_compose(s, lane, rec)" in src else "") + ");  // A8"
    return _edit(src, mark, mark + _STOP)
