"""Optional one-warp tree scheduling for forest (up to 128 DOFs, 64 trees).

Boolean sleeping retains the stateless schedule. Persistent sleeping carries
per-world counters and island links in com and filters inactive collision pairs.
Reverse uses the taped masks and pair ids rather than the current sleep state.
"""

import math
import os
import re


def _edit(src, anchor, replacement):
    if src.count(anchor) != 1:
        raise ValueError(f"forest schedule expected one occurrence of {anchor!r}")
    return src.replace(anchor, replacement)


def host(src, persistent=False):
    for anchor, copy in (
        ("g.ncon = s.ncon; g.nefc = s.nefc;", "g.awake = s.awake;"),
        ("s.ncon = g.ncon; s.nefc = nefc;", "s.awake = g.awake;"),
    ):
        src = _edit(src, anchor, anchor + " " + copy)
    if persistent:
        src = src.replace("load_fixtures(s, com, w, lane);", "load_fixtures(s, com, w, lane); if (!lane) s.sleep = const_cast<float*>(com) + (size_t)w * SLEEP_STRIDE + SLEEP_OFF;")
        src = src.replace("g.awake = s.awake;", "g.awake = s.awake; g.sleep = s.sleep; g.busy = s.busy;")
        src = src.replace("s.awake = g.awake;", "s.awake = g.awake; s.sleep = g.sleep; s.busy = g.busy;")
        src = stride(src)
    return src


def stride(src):
    return src.replace("w * COM_WORDS", "w * SLEEP_STRIDE").replace("w * COM_STRIDE", "w * SLEEP_STRIDE")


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
    from nablaengine.forest_engine import nv128
    if nv128.sparse(m):
        src = _sparse_solves(src, m, sleeping)
    elif islands and not sleeping and 48 < m.nv <= 64 and m.tree_dofnum[0] > 32:
        src = _register_islands(src, int(m.tree_dofnum[0]))
    else:
        src = _masked_solves(src)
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


def _register_islands(src, leading):
    """Large leading tree: use register Cholesky with a disconnected trailing block.

    The first tree spans more than a warp, so solving the small trailing
    islands in lockstep with it saves few pivots. Skip the cross-block Schur
    updates when it is isolated. The mass matrices are always tree-local.
    The saved packed factor already encodes the partition (zero cross terms),
    so the regular triangular solves can consume it directly in reverse.
    """
    head = "void chol_solve_reg(const float* A, float* L, float* b, int lane)"
    src = _edit(src, head, head[:-1] + ", bool coupled = false)")
    update = "      float ljk = __shfl_sync(0xffffffffu, j < 32 ? a0[k] : a1[k], j & 31);"
    src = _edit(src, update, f"      if (k < {leading} && j >= {leading} && !coupled) continue;\n" + update)
    return _edit(src, "CHOL_H_SOLVE(s.L, s.L, s.p, lane, s.cbuf);",
                 "chol_solve_reg(s.L, s.L, s.p, lane, s.block[0] != tree_dofs[0]);")


def _masked_solves(src):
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
    return src


def _sparse_solves(src, m, sleeping):
    """Keep nv128's factor formats and pivot order, with uniform pivot skips.

    An inactive tree has an identity factor and zero RHS. This also makes
    dense fallback and surrogate reconstruction safe consumers of the tape.
    Static Hessian fill may span trees; contact wake votes ensure that every
    nonzero cross-tree entry has two awake endpoints.
    """
    if not sleeping:
        return src
    from nablaengine.forest_engine import nv128
    st = nv128.storage(m)
    # Sparse solver definitions precede Sim; make the mask primitive visible.
    a = src.index("using TreeBits =")
    b = src.index("__device__ __forceinline__ TreeBits warp_union", a)
    # _wide_device also inserts Columns here; all of this is independent of S.
    declarations = src[a:b]
    src = src[:a] + src[b:]
    at = src.index("// (nv128 stage 3) chol_solve_tree")
    src = src[:at] + declarations + src[at:]

    # The scheduled sparse implementation uses loop factors. The diagnostic
    # straight-line mass backend has a different generated register layout.
    if nv128.mchol() != "loop":
        raise ValueError("sparse sleeping requires DK_NV128_MCHOL=loop (the default)")
    names = {"chol_solve_tree": ("nvt", False), "chol_solve_tree_m": ("nvm", False),
             "chol_solve_tree_c": ("nvc", False), "chol_solve_hp": ("nvh", True),
             "chol_resolve_hp_vsolve": ("chol_resolve_hp", True),
             "hp_solve_packed_vsolve": ("hp_solve_packed", True),
             "chol_resolve_hp_fsolve_m": ("chol_resolve_hp", True),
             "chol_resolve_hp_back": ("chol_resolve_hp", True)}
    # Add the mask explicitly, including the vector-solve helpers. Default
    # all-awake preserves internal low-rank helper calls.
    funcs = names | {n: (None, False) for n in
                     ("tree_solve_packed", "chol_resolve_hp", "hp_solve_packed")}
    for name, (pfx, permuted) in funcs.items():
        pattern = r"(void " + name + r"\([^\n]*?)(\) \{)"
        src = re.sub(pattern, lambda x: x[1] + ", TreeBits awake = ~0ull" + x[2], src)
        start = src.find("void " + name + "(")
        if start < 0:
            continue
        a = src.index("{", start)
        end = src.index("\n}\n", a) + 2
        body = src[a:end]
        if pfx:
            pivot = f"{pfx}_pk[k]" if permuted else "k"
            body = re.sub(r"(for \(int k = [^\n]+\n)",
                          lambda x: x[1] + f"    if (!live(awake, {pivot})) continue;\n", body)
            body = re.sub(r"(const int i = " + pfx + r"_rf\[q\][^\n]+\n)",
                          lambda x: x[1] + f"    if (!live(awake, {pfx + '_pk[i]' if permuted else 'i'})) continue;\n", body)
            # Factor register loads: inactive rows must never read stale CRB
            # scratch. Initialize them to the identity instead.
            for t in range((m.nv + 31)//32):
                dof = f"p{t}" if permuted else f"lane + {32*t}"
                body = re.sub(rf"(a{t}_\d+ = d{t} > \d+) \?", rf"\1 && live(awake, {dof}) ?", body)
                body = re.sub(rf"(g{t} = d{t} >= 0 \? )(.*?)( : 0.f)",
                              rf"\1(live(awake, {dof}) ? \2 : 1.f)\3", body)
        if name == "tree_solve_packed":
            # Each generated straight-line block corresponds to one DOF.
            par = [int(x) for x in m.dof_parentid]
            order = nv128.tree(par)
            pivots = iter(order["leaves_first"] + order["root_first"])
            body = re.sub(r"  \{ const float d =", lambda _: f"  if (live(awake, {next(pivots)})) {{ const float d =", body)
        # All RHS loads, including permuted register vectors.
        body = re.sub(r"(\? )(b\[([^\[\]]+|[^\[\]]*\[[^\]]*\][^\[\]]*)\])", r"\1(live(awake, \3) ? \2 : 0.f)", body)
        for helper in ("chol_resolve_hp", "hp_solve_packed"):
            body = body.replace(f"{helper}_vsolve(L, y, lane);", f"{helper}_vsolve(L, y, lane, awake);")
        # Loop mass factors write finished rows inside their pivot loops.
        # Supply identity entries for skipped pivots after all input loads.
        if name.startswith("chol_solve_tree"):
            layout = st["tl"] if name.endswith("_m") else st["cl"] if name.endswith("_c") else None
            tri = layout["tri"] if layout else list(range(m.nv*(m.nv+1)//2))
            rows, cols = [], []
            for e in tri:
                i = (math.isqrt(8*e+1)-1)//2
                rows.append(i)
                cols.append(e-i*(i+1)//2)
            table = f"{name}_sleep"
            declarations = (f"__device__ const unsigned char {table}_r[{len(tri)}] = {{" + ','.join(map(str,rows)) + "};\n" +
                            f"__device__ const unsigned char {table}_c[{len(tri)}] = {{" + ','.join(map(str,cols)) + "};\n")
            mark = "  __syncwarp();  // (A and b read: L may alias A)"
            init = f"\n  for (int e = lane; e < {len(tri)}; e += 32) if (!live(awake, {table}_r[e])) L[e] = {table}_r[e] == {table}_c[e] ? 1.f : 0.f;\n  __syncwarp();"
            if mark not in body:
                raise ValueError("missing sparse factor input barrier")
            body = body.replace(mark, mark + init)
            # Place tables before the function's declaration.
            line = src.rfind("\n", 0, start) + 1
            src = src[:a] + body + src[end:]
            src = src[:line] + declarations + src[line:]
        else:
            src = src[:a] + body + src[end:]
    if "sur_ridx" in src:
        src = _edit(src, "        float h = 0.f;\n        for (int r = 0; r < NV; r++) {",
                    """        if (!live(s.awake,i) || !live(s.awake,j)) {
          s.L[TRI(i,j)] = i == j ? 1.f : 0.f;
          continue;
        }
        float h = 0.f;
        for (int r = 0; r < NV; r++) {""")
        src = _edit(src, "    chol_solve_dense(s.L, s.L, s.lam, lane);",
                    "    partition<true>(s, lane, s.hdr & 255);\n"
                    "    block_solve<true,false>(s, s.L, s.lam, lane);")
    # Calls in simulation/adjoint functions (not helper implementations).
    src = re.sub(r"(chol_solve_hp\(s\.[^;\n]*?, lane)(\))", r"\1, true, s.awake\2", src)
    src = re.sub(r"(chol_solve_hp\(s\.[^;\n]*?, lane, false)(\))", r"\1, s.awake\2", src)
    for name in funcs.keys() - {"chol_solve_hp"}:
        src = re.sub(r"(" + name + r"\(s\.[^;\n]*?, lane)(\))", r"\1, s.awake\2", src)
    src = src.replace("chol_solve_tree(A, L, b, lane)", "chol_solve_tree(A, L, b, lane, s.awake)")
    return src


def engine(src, m, params, sleeping, sleep_tol, islands, bam):
    if m.ntree > 64 or m.ntendon or bam is not None:
        raise ValueError("tree schedules require forest (at most 64 trees) without tendon or BAM")
    if m.neq:
        import mujoco

        # A joint equality within one tree cannot connect two islands. Sleeping
        # would additionally need to account for equality forces in wake votes.
        for e in range(m.neq):
            if sleeping or m.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT:
                raise ValueError("tree schedules only support joint equalities with sleeping=False")
            j1, j2 = m.eq_obj1id[e], m.eq_obj2id[e]
            if j2 >= 0 and m.body_treeid[m.jnt_bodyid[j1]] != m.body_treeid[m.jnt_bodyid[j2]]:
                raise ValueError("islands require both equality joints to belong to the same tree")
    if m.opt.noslip_iterations or os.getenv("DK_FOREST_TREE_CHOL", "0") != "0":
        raise ValueError("tree scheduling requires noslip_iterations=0 and DK_FOREST_TREE_CHOL=0")
    if sleeping and not (math.isfinite(sleep_tol) and 1e-37 <= sleep_tol <= 3e38):
        raise ValueError("sleep_tol must be a positive normal FP32 value")
    src = _solves(src, m, sleeping, islands)
    return _sleep(src, m, params, sleep_tol, sleeping == "persistent") if sleeping else src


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


def _sleep(src, m, params, tol, persistent=False):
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
    if not persistent and (any(m.opt.gravity) or (params and "gravity" in params.fields)):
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
    if persistent:
        from . import persistent_sleep
        collision_code, wake = persistent_sleep.prepare(src[collision:end], wake)
        src = src[:first] + wake + collision_code + motion + crb + src[end:]
    else:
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
    src = src.replace("const int b = c_gbody[g];\n#if NFIX\n    if (c_fixg[g] >= 0) { geom_pose(g, s.fixq[c_fixg[g]], s.fixx[c_fixg[g]], s.sgx[g]",
                      "const int b = c_gbody[g]; if (b && !live(s.awake,c_dadr[b])) continue;\n#if NFIX\n    if (c_fixg[g] >= 0) { geom_pose(g, s.fixq[c_fixg[g]], s.fixx[c_fixg[g]], s.sgx[g]")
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
    src = _edit(src, mark, mark + _STOP)
    if persistent:
        src = persistent_sleep.finish(src, m, tol)
    return src
