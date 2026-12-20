"""Level-scheduled R' R factorization, solves and M v on a dof tree, one warp (forest_engine.nv128, more than 64 dofs).

chol_solve_hp and the tree factors eliminate one dof at a time: nv dependent steps. Two dofs neither of which is the
other's ancestor do not depend on each other, so a tree needs only as many steps as it is deep (a G1 with two five-finger
hands: 83 dofs, 21 levels). plan() places the rows on (slot, lane) cells so that, at every level of a phase, a lane holds
descendants of at most one pivot; emit() writes the code, one block per level:

  leaf chains (fingers, legs), right-looking: the pivot's row is shuffled to the lanes of its chain, which update their rows;
  chains above a branching (arms, waist, base), left-looking: a pivot's row minus the sum over its subtree's rows, a
  butterfly over the aligned block of 2^k lanes that holds the subtree.

Phases: "side" (leaf chains that hang off the trunk next to a larger subtree: legs; their lanes also hold rows of the main
phase), then "main". Rows are stored root first (row start + an ancestor's depth), as nv128.tlayout / clayout do.
plan() returns None for a tree it does not place or that gains nothing; the caller keeps the serial code."""
import re

SLOTS = 4  # rows per lane at most
REGS = 112  # registers of the rows held at once at most
GAIN = 0.6  # levels per dof at most


def plan(par):
    """The schedule of the forest par (a dof's parent or -1; any order), or None. dict: nv, dep, S (slots), cell[s][l]
    (dof or -1), where (dof -> (s, l)), kind (dof -> "L" left-looking, "R" / "S" leaf chain of the main / side phase),
    top (dof -> its chain's first depth), bot (its last), piv[phase][d] (lane -> the pivot above or at it), block[d] (the
    butterfly's steps)."""
    nv = len(par)
    kids = [[j for j in range(nv) if par[j] == i] for i in range(nv)]
    dep = [0] * nv
    for i in range(nv):
        j = par[i]
        while j >= 0:
            dep[i] += 1
            j = par[j]
    if max(dep) > 62:
        return None

    def chain(r):  # (the dofs of the unbranched run from r, the chains below it)
        c = [r]
        while len(kids[c[-1]]) == 1:
            c.append(kids[c[-1]][0])
        return c, [chain(k) for k in kids[c[-1]]]

    level = [chain(r) for r in range(nv) if par[r] < 0]
    trunk, side = [], []
    while sum(1 for c in level if c[1]) == 1:  # one subtree that branches: the trunk goes on into it
        side += [c for c in level if not c[1]]
        big = next(c for c in level if c[1])
        trunk += big[0]
        level = big[1]
    levels = max(dep) + 1 + (max(dep[c[0][-1]] for c in side) - min(dep[c[0][0]] for c in side) + 1 if side else 0)
    if levels > GAIN * nv:
        return None

    def width(X, s):  # (lanes of chain X's subtree with s rows per lane, dofs in it); a branching one: 2^k lanes
        c, sub = X
        if not sub:
            return -(-len(c) // s), len(c)
        w = [width(k, s) for k in sub]
        n = len(c) + sum(x[1] for x in w)
        lanes = max(sum(x[0] for x in w), -(-n // s))
        return 1 << (lanes - 1).bit_length(), n

    def put(X, s, l0, cell):
        c, sub = X
        w, _ = width(X, s)
        if not sub:
            for t, d in enumerate(c):
                cell[t // w][l0 + t % w] = d
            return
        l = l0
        for k in sorted(sub, key=lambda k: (not k[1], -width(k, s)[0])):  # the 2^k blocks first: aligned
            put(k, s, l, cell)
            l += width(k, s)[0]
        free = [(a, x) for a in range(s) for x in range(l0, l0 + w) if cell[a][x] < 0]
        for (a, x), d in zip(free, c):
            cell[a][x] = d

    def place(s, S):
        ws = [width(X, s)[0] for X in level]
        if sum(ws) > 32:
            return None
        cell = [[-1] * 32 for _ in range(S)]
        l = 0
        for X in sorted(level, key=lambda X: (not X[1], -width(X, s)[0])):
            put(X, s, l, cell)
            l += width(X, s)[0]
        free = lambda x: [a for a in reversed(range(S)) if cell[a][x] < 0]
        for u in range(1, S + 1):  # the side chains on lanes of their own, u rows per lane
            c2, x = [list(r) for r in cell], 0
            for c, _ in sorted(side, key=lambda X: -len(X[0])):
                todo = list(c)
                while todo and x < 32:
                    for a in free(x)[:u]:
                        if todo:
                            c2[a][x] = todo.pop(0)
                    x += 1
                if todo:
                    break
            else:
                cell = c2
                break
        else:
            return None
        holes = [(a, x) for a in reversed(range(S)) for x in range(32) if cell[a][x] < 0]
        if len(holes) < len(trunk):
            return None
        for (a, x), d in zip(holes, trunk):
            cell[a][x] = d
        return cell

    cell = next((c for S in range(1, SLOTS + 1) for s in range(1, S + 1) for c in [place(s, S)] if c), None)
    if cell is None:
        return None
    S = len(cell)
    where = {cell[a][l]: (a, l) for a in range(S) for l in range(32) if cell[a][l] >= 0}
    assert len(where) == nv, "level_tree: a dof without a cell"
    if sum(max(dep[d] for d in r if d >= 0) + 1 for r in cell) > REGS:
        return None
    kind, top, bot = ["L"] * nv, [0] * nv, [0] * nv

    def walk(X, ph):
        c, sub = X
        for d in c:
            kind[d], top[d], bot[d] = "L" if sub else ph, dep[c[0]], dep[c[-1]]
        for k in sub:
            walk(k, ph)

    for X in level:
        walk(X, "R")
    for X in side:
        walk(X, "S")
    for d in trunk:
        top[d], bot[d] = dep[d], dep[d]
    D = max(dep) + 1
    piv = {"M": [[-1] * 32 for _ in range(D)], "S": [[-1] * 32 for _ in range(D)]}
    def reads(j, l):
        p = piv["S" if kind[j] == "S" else "M"][dep[j]]
        assert p[l] in (-1, j), "level_tree: two pivots on a lane"
        p[l] = j

    for i in range(nv):
        _, l = where[i]
        j = i
        while j >= 0:
            reads(j, l)
            j = par[j]
        j = i
        while kind[i] != "L" and kids[j]:  # a leaf chain's rows are also updated by the pivots below them
            j = kids[j][0]
            reads(j, l)
    block = [[] for _ in range(D)]  # per level with left-looking pivots: (lane distance, the lanes that add or None = all)
    for d in range(D):
        span = {}
        for p in (i for i in range(nv) if dep[i] == d and kind[i] == "L"):
            ls = [l for l in range(32) if piv["M"][d][l] == p]
            k = next(k for k in range(6) if len({l >> k for l in ls}) == 1)
            for l in range(ls[0] >> k << k, (ls[0] >> k << k) + (1 << k)):
                assert l not in span, "level_tree: subtrees without blocks of their own"
                span[l] = k
        for k in reversed(range(max(span.values(), default=0))):
            on = [l for l in span if span[l] > k]
            block[d].append((1 << k, None if len(on) == len(span) else on))
        for ph in "MS":  # a lane without a pivot reads some pivot's values (finite); it does not use them
            have = [p for p in piv[ph][d] if p >= 0]
            if have:
                piv[ph][d] = [p if p >= 0 else have[0] for p in piv[ph][d]]
    return dict(nv=nv, par=list(par), dep=dep, S=S, cell=cell, where=where, kind=kind, top=top, bot=bot, piv=piv,
                block=block, D=D)


def _arr(ty, name, v):
    return f"__device__ const {ty} {name}[{len(v)}] = {{{', '.join(map(str, v))}}};\n"


class _Gen:
    """The code of one plan under the name prefix pfx."""

    def __init__(self, P, pfx):
        self.P, self.pfx = P, pfx
        self.at = {}  # (kind, d) -> slots with such a pivot
        for i in range(P["nv"]):
            self.at.setdefault((P["kind"][i], P["dep"][i]), set()).add(P["where"][i][0])
        self.width = [max(P["dep"][d] for d in r if d >= 0) + 1 for r in P["cell"]]

    def rows(self, a):
        return [d for d in self.P["cell"][a] if d >= 0]

    def below(self, kind, d):
        """slots with a row strictly below a pivot of this kind at depth d (in its subtree)."""
        P = self.P
        if kind == "L":
            f = lambda i: (P["dep"][i] if P["kind"][i] == "L" else P["top"][i]) > d
        else:
            f = lambda i: P["kind"][i] == kind and P["top"][i] <= d < P["dep"][i]
        return [a for a in range(P["S"]) if any(f(i) for i in self.rows(a))]

    def above(self, kind, d):
        """(slot, the depths its rows have) strictly above a leaf chain's pivot at depth d, in the chain."""
        P = self.P
        o = []
        for a in range(P["S"]):
            e = sorted({P["dep"][i] for i in self.rows(a) if P["kind"][i] == kind and P["dep"][i] < d <= P["bot"][i]})
            if e:
                o.append((a, e))
        return o

    def tables(self):
        """Per cell: the dof, its depth, kind, the chain's first and last depth; per phase, level and lane the pivot's lane."""
        P = self.P
        w = []
        for a in range(P["S"]):
            for l in range(32):
                i = P["cell"][a][l]
                w.append(f"{i | P['dep'][i] << 7 | P['top'][i] << 13 | P['bot'][i] << 19 | 'LRS'.index(P['kind'][i]) << 25 | 1 << 27}u"
                         if i >= 0 else "0u")
        s = _arr("unsigned", f"{self.pfx}_cell", w)
        for ph in "MS":
            if any(p[0] >= 0 for p in P["piv"][ph]):
                v = []
                for k in range(0, P["D"], 6):
                    for l in range(32):
                        v.append("%du" % sum((P["where"][P["piv"][ph][d][l]][1] if P["piv"][ph][d][l] >= 0 else l) << 5 * (d - k)
                                             for d in range(k, min(k + 6, P["D"]))))
                s += _arr("unsigned", f"{self.pfx}_src{ph}", v)
        if self.gated():  # log2 of the lane's block, 3 bits per level
            s += _arr("unsigned", f"{self.pfx}_span", ["%du" % sum(
                max([o.bit_length() for o, on in P["block"][d] if on is None or l in on], default=0) << 3 * (d - k)
                for d in range(k, min(k + 10, P["D"]))) for k in range(0, P["D"], 10) for l in range(32)])
        return s

    def gated(self):
        return any(on is not None for b in self.P["block"] for _, on in b)

    def row_table(self, name, start):
        """row starts (start[dof]) of one storage layout."""
        return _arr("unsigned short", name, [start[i] if i >= 0 else 0 for r in self.P["cell"] for i in r])

    def head(self, body):
        """The lane's cells unpacked: the declarations that body reads."""
        P, o = self.P, []
        for a in range(P["S"]):
            w = f"w{a}"
            o += [("unsigned", w, f"{self.pfx}_cell[{32 * a} + lane]"), ("int", f"p{a}", f"{w} & 127u"),  # the dof
                  ("int", f"d{a}", f"{w} >> 27 ? (int)({w} >> 7 & 63u) : -1"),  # its depth
                  ("int", f"k{a}", f"{w} >> 27 ? (int)({w} >> 25 & 3u) : -1"),  # its chain's kind, first and last depth
                  ("int", f"h{a}", f"(int)({w} >> 13 & 63u)"), ("int", f"b{a}", f"(int)({w} >> 19 & 63u)"),
                  # a pivot at depth d: its value == d
                  ("int", f"L{a}", f"k{a} == 0 ? d{a} : -1"), ("int", f"M{a}", f"k{a} == 0 || k{a} == 1 ? d{a} : -1"),
                  ("int", f"S{a}", f"k{a} == 2 ? d{a} : -1"), ("int", f"R{a}", f"k{a} == 1 ? d{a} : -1"),
                  # below a pivot of the main phase at depth d, below one of a branching chain: value > d
                  ("int", f"mm{a}", f"k{a} == 2 ? h{a} : d{a}"), ("int", f"ll{a}", f"k{a} > 0 ? h{a} : d{a}"),
                  # in a side chain below its pivot at depth d: (unsigned)(d - h) < value
                  ("unsigned", f"ds{a}", f"k{a} == 2 ? (unsigned)(d{a} - h{a}) : 0u")]
            # in a leaf chain above its pivot at depth d: (unsigned)(d - 1 - depth) < value
            o += [("unsigned", f"up{k}{a}", f"k{a} == {c} ? (unsigned)(b{a} - d{a}) : 0u") for c, k in ((1, "R"), (2, "S"))]
        o += [("unsigned", f"c{ph}{k}", f"{self.pfx}_src{ph}[{32 * k} + lane]") for ph in "MS" for k in range((P["D"] + 5) // 6)]
        o += [("unsigned", f"g{k}", f"{self.pfx}_span[{32 * k} + lane]") for k in range((P["D"] + 9) // 10)]
        used, keep = set(re.findall(r"\w+", "\n".join(body))), []
        for ty, name, e in reversed(o):
            if name in used:
                used |= set(re.findall(r"\w+", e))
                keep.append(f"  const {ty} {name} = {e};")
        return keep[::-1]

    def src(self, kind, d):
        ph = "S" if kind == "S" else "M"
        lanes = {self.P["where"][p][1] for p in self.P["piv"][ph][d]}
        return str(lanes.pop()) if len(lanes) == 1 else f"c{ph}{d // 6} >> {5 * (d % 6)} & 31u"

    # The tests compare integers. Bits of mask words (m & 1 << d) are one instruction too, but ptxas 12.6 loads the
    # predicates of neighbouring bits together (R2P) and then lost one that was still in use: M v wrong on a random tree.
    def piv(self, kinds, d):
        """slots with a pivot of the kinds at depth d -> test text per slot."""
        v = "M" if kinds == "LR" else kinds
        return {a: f"({v}{a} == {d})" for a in sorted({a for k in kinds for a in self.at.get((k, d), ())})}

    @staticmethod
    def is_up(k, a, d):
        return f"((unsigned)({d - 1} - d{a}) < up{k}{a})"

    @staticmethod
    def sel(Q, f):
        """the value f(slot) of the lane's pivot slot."""
        q = list(Q)
        e = f(q[0])
        for a in q[1:]:
            e = f"({Q[a]} ? {f(a)} : {e})"
        return e

    def bfly(self, d, var="t"):
        """var := its sum over the lane's block at level d."""
        return " ".join(f"{var} += __shfl_xor_sync(0xffffffffu, {var}, {o});" if on is None else
                        f"{{ const float u_ = __shfl_xor_sync(0xffffffffu, {var}, {o}); if ((g{d // 10} >> {3 * (d % 10)} & 7u) >= {o.bit_length()}u) {var} += u_; }}"
                        for o, on in self.P["block"][d])

    def bfly_batch(self, d, vars_):
        """Interleave butterfly steps across independent accumulators vars_ to hide __shfl_xor_sync latency."""
        out = []
        for o, on in self.P["block"][d]:
            if on is None:
                for v in vars_:
                    out.append(f"{v} += __shfl_xor_sync(0xffffffffu, {v}, {o});")
            else:
                out.append(f"{{ const bool ok_ = (g{d // 10} >> {3 * (d % 10)} & 7u) >= {o.bit_length()}u;")
                for v in vars_:
                    out.append(f"  const float u_{v} = __shfl_xor_sync(0xffffffffu, {v}, {o}); if (ok_) {v} += u_{v};")
                out.append("}")
        return " ".join(out)

    def cell_loads(self, A, b, atab=None):
        P, o = self.P, []
        for a in range(P["S"]):
            o.append(f"  const int r{a} = row[{32 * a} + lane];")
        for a in range(P["S"]):
            idx = f"{atab}[r{a} + j]" if atab else f"r{a} + j"
            o += [f"  float a{a}[{self.width[a]}], y{a} = d{a} >= 0 ? {b}[p{a}] : 0.f;", "#pragma unroll",
                  f"  for (int j = 0; j < {self.width[a]}; j++) a{a}[j] = j <= d{a} ? {A}[{idx}] : 0.f;"]
        return o

    def chol(self, name=None, atab=None):
        P, S, D = self.P, range(self.P["S"]), self.P["D"]
        fn = name or f"{self.pfx}_chol"
        o = [f"// A = R' R and b := A^-1 b (A, L: rows on one layout, row: its row starts; A == L allowed; STORE false: L untouched)",
             "template <bool STORE>",
             f"__device__ __noinline__ void {fn}(const float* A, float* L, float* b, const unsigned short* row, int lane) {{",
             "  __syncwarp();"]
        n = len(o)
        o += self.cell_loads("A", "b", atab=atab)
        o.append("  float " + ", ".join(f"i{a} = 1.f" for a in S) + ";  // 1 / R_pp")
        o.append("  __syncwarp();")
        for kind in "SRL":
            for d in reversed(range(D)):
                if (kind, d) in self.at and kind != "L":
                    o += self._right(kind, d)
                elif (kind, d) in self.at:
                    o += self._left(d)
        o.append("  if (STORE) {")
        for a in S:
            o += ["#pragma unroll", f"    for (int j = 0; j < {self.width[a]}; j++) if (j <= d{a}) L[r{a} + j] = a{a}[j];"]
        o.append("  }")
        o += self._down(lambda a, d: f"a{a}[{d}]") + self._out("b", "y") + ["}"]
        o[n:n] = self.head(o[n:])
        return "\n".join(o) + "\n"

    def _right(self, kind, d):
        Q, U = self.piv(kind, d), self.above(kind, d)
        o = [f"  {{  // level {d}: leaf chains", f"    const int s_ = {self.src(kind, d)};",
             f"    const float x = fmaxf({self.sel(Q, lambda a: f'a{a}[{d}]')}, 1e-30f), inv = nvl_rsqrt(x), wy = {self.sel(Q, lambda a: f'y{a}')} * inv;",
             f"    float w[{max(d, 1)}]{''.join(f', c{a} = 0.f' for a, _ in U)};"]
        for j in range(d):
            o.append(f"    w[{j}] = {self.sel(Q, lambda a: f'a{a}[{j}]')} * inv;")
        for a, t in Q.items():
            o.append(f"    if {t} {{ i{a} = inv; y{a} = wy; a{a}[{d}] = x * inv;" + "".join(f" a{a}[{j}] = w[{j}];" for j in range(d)) + " }")
        if U:
            o.append("    const float ry = __shfl_sync(0xffffffffu, wy, s_);")
            for j in range(d):
                o.append(f"    w[{j}] = __shfl_sync(0xffffffffu, w[{j}], s_);")
            for a, e in U:
                o.append(f"    if {self.is_up(kind, a, d)} {{" + "".join(f" if (d{a} == {x}) c{a} = w[{x}];" for x in e) + " }")
                o += [f"    a{a}[{j}] = XNF(c{a}, w[{j}], a{a}[{j}]);" for j in range(max(e) + 1)]
                o.append(f"    y{a} = XNF(c{a}, ry, y{a});")
        return o + ["  }"]

    def _left(self, d):
        Q, C = self.piv("L", d), self.below("L", d)
        f, o = self.bfly(d), [f"  {{  // level {d}: sums over the subtrees", "    float inv, t, x;"]
        for a in C:
            o.append(f"    const float c{a} = ll{a} > {d} ? a{a}[{d}] : 0.f;")
        def dot_expr(j):
            v = (lambda a: f"a{a}[{j}]") if j >= 0 else (lambda a: f"y{a}")
            e = ""
            for a in C:
                e = f"__fmaf_rn(c{a}, {v(a)}, {e})" if e else f"c{a} * {v(a)}"
            return v, e
        # Pivot diagonal j = d first (computes inv = 1 / R_dd)
        v, e = dot_expr(d)
        o.append(f"    t = {e}; {f} x = {self.sel(Q, v)} - t;")
        o.append("    x = fmaxf(x, 1e-30f); inv = nvl_rsqrt(x);" + "".join(f" if {t} i{a} = inv;" for a, t in Q.items()))
        o.append("    x *= inv;" + "".join(f" if {t} {v(a)} = x;" for a, t in Q.items()))
        # Remaining j = d-1 .. 0 and rhs (-1) are independent: batch 4 at a time to hide __shfl_xor_sync latency
        rest = list(range(d - 1, -1, -1)) + [-1]
        for k in range(0, len(rest), 4):
            grp = rest[k:k + 4]
            if len(grp) == 1:
                v, e = dot_expr(grp[0])
                o.append(f"    t = {e}; {f} x = ({self.sel(Q, v)} - t) * inv;" + "".join(f" if {t} {v(a)} = x;" for a, t in Q.items()))
            else:
                vs = [f"t{u}" for u in range(len(grp))]
                inits = [f"float {vs[u]} = {dot_expr(j)[1]};" for u, j in enumerate(grp)]
                o.append("    { " + " ".join(inits))
                o.append("      " + self.bfly_batch(d, vs))
                for u, j in enumerate(grp):
                    v, _ = dot_expr(j)
                    o.append(f"      x = ({self.sel(Q, v)} - {vs[u]}) * inv;" + "".join(f" if {t} {v(a)} = x;" for a, t in Q.items()))
                o.append("    }")
        return o + ["  }"]

    def _phases(self, down):
        D = range(self.P["D"])
        m = [("LR", d) for d in D if self.piv("LR", d)]
        s = [("S", d) for d in D if self.piv("S", d)]
        return m + s if down else s[::-1] + m[::-1]

    def _targets(self, kinds, d):
        """the rows strictly below the pivots at depth d: slot -> test text."""
        t = {}
        for k in kinds:
            if (k, d) in self.at:
                for a in self.below(k, d):
                    t[a] = f"((unsigned)({d} - h{a}) < ds{a})" if k == "S" else f"(mm{a} > {d})"
        return dict(sorted(t.items()))

    def _down(self, ent):
        """R x = y, a level at a time from the roots; ent(slot, d): the row's entry at depth d."""
        o = ["  // R x = y, from the roots"]
        for kinds, d in self._phases(True):
            Q, T = self.piv(kinds, d), self._targets(kinds, d)
            o += [f"  if {t} y{a} *= i{a};" for a, t in Q.items()]
            if T:
                o.append(f"  {{ const float x = __shfl_sync(0xffffffffu, {self.sel(Q, lambda a: f'y{a}')}, {self.src(kinds[-1], d)});")
                o += [f"    if {t} y{a} = XNF({ent(a, d)}, x, y{a});" for a, t in T.items()] + ["  }"]
        return o

    def _out(self, b, y):
        return [f"  if (d{a} >= 0) {b}[p{a}] = {y}{a};" for a in range(self.P["S"])] + ["  __syncwarp();"]

    def solve(self):
        S = range(self.P["S"])
        o = ["// b := (R' R)^-1 b, R as chol stores it",
             f"__device__ __noinline__ void {self.pfx}_solve(const float* L, float* b, const unsigned short* row, int lane) {{",
             "  __syncwarp();"]
        n = len(o)
        for a in S:
            o.append(f"  const int r{a} = row[{32 * a} + lane];")
        for a in S:
            o.append(f"  float y{a} = d{a} >= 0 ? b[p{a}] : 0.f; const float i{a} = __frcp_rn(d{a} >= 0 ? L[r{a} + d{a}] : 1.f);")
        for kinds, d in self._phases(False):
            for k in kinds:
                if k != "L" and (k, d) in self.at:
                    Q, U = self.piv(k, d), self.above(k, d)
                    o += [f"  if {t} y{a} *= i{a};" for a, t in Q.items()]
                    if U:
                        o += [f"  {{ const int s_ = {self.src(k, d)}, q_ = __shfl_sync(0xffffffffu, {self.sel(Q, lambda a: f'r{a}')}, s_);",
                              f"    const float z = __shfl_sync(0xffffffffu, {self.sel(Q, lambda a: f'y{a}')}, s_);"]
                        o += [f"    if {self.is_up(k, a, d)} y{a} = XNF(L[q_ + d{a}], z, y{a});" for a, _ in U] + ["  }"]
            if "L" in kinds and ("L", d) in self.at:
                o.append("  { float t = 0.f;")
                o += [f"    if (ll{a} > {d}) t = __fmaf_rn(L[r{a} + {d}], y{a}, t);" for a in self.below("L", d)]
                o.append(f"    {self.bfly(d)}")
                o += [f"    if {t} y{a} = (y{a} - t) * i{a};" for a, t in self.piv("L", d).items()] + ["  }"]
        o += self._down(lambda a, d: f"L[r{a} + {d}]") + ["  __syncwarp();"] + self._out("b", "y") + ["}"]
        o[n:n] = self.head(o[n:])
        return "\n".join(o) + "\n"

    def mv(self):
        S = range(self.P["S"])
        o = ["// out = M v, M symmetric, its rows on the layout of row",
             f"__device__ __noinline__ void {self.pfx}_mv(const float* M, const float* v, float* out, const unsigned short* row, int lane) {{"]
        n = len(o)
        o += self.cell_loads("M", "v")
        for a in S:
            o.append(f"  float z{a} = 0.f;\n#pragma unroll\n  for (int j = 0; j < {self.width[a]}; j++) if (j == d{a}) z{a} = a{a}[j] * y{a};")
        for kinds, d in self._phases(True):
            Q, T = self.piv(kinds, d), self._targets(kinds, d)
            leaf = [k for k in kinds if k != "L" and (k, d) in self.at and self.above(k, d)]
            if T or leaf:
                o.append(f"  {{ const int s_ = {self.src(kinds[-1], d)}; const float x = __shfl_sync(0xffffffffu, "
                         f"{self.sel(Q, lambda a: f'y{a}')}, s_);")
                o += [f"    if {t} z{a} = __fmaf_rn(a{a}[{d}], x, z{a});" for a, t in T.items()]
                for k in leaf:
                    q, U = self.piv(k, d), self.above(k, d)
                    for e in sorted({x for _, v in U for x in v}):
                        o.append(f"    {{ const float w = __shfl_sync(0xffffffffu, {self.sel(q, lambda a: f'a{a}[{e}]')}, s_);")
                        o += [f"      if ({self.is_up(k, a, d)} && d{a} == {e}) z{a} = __fmaf_rn(w, x, z{a});" for a, v in U if e in v]
                        o.append("    }")
                o.append("  }")
            if "L" in kinds and ("L", d) in self.at:
                o.append("  { float t = 0.f;")
                o += [f"    if (ll{a} > {d}) t = __fmaf_rn(a{a}[{d}], y{a}, t);" for a in self.below("L", d)]
                o.append(f"    {self.bfly(d)}")
                o += [f"    if {t} z{a} += t;" for a, t in self.piv("L", d).items()] + ["  }"]
        o += self._out("out", "z") + ["}"]
        o[n:n] = self.head(o[n:])
        return "\n".join(o) + "\n"


COMMON = r"""
#define XNF(a, b, c) __fmaf_rn(-(a), (b), (c))  // c - a b
__device__ __forceinline__ float nvl_rsqrt(float x) {  // x > 0 (the pivots: at least 1e-30); one Newton step
  float i;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(i) : "f"(x));
  return i * __fmaf_rn(-(0.5f * x * i), i, 1.5f);
}
"""


def gen(P, pfx):
    return _Gen(P, pfx)


def apply_small(src, m):
    """Level-scheduled tree Cholesky + solves for <= 64 DOF models whose tree plan() places (e.g. 49-DOF G1+hands)
    and whose Hessian keeps M's tree pattern (tree_chol.hessian_ok). Reads A directly from the packed lower triangle
    (no Sim/Hand/tape layout changes), stores R in tlayout inside L[0..NNZ-1], enables Newton factor reuse via
    nvl_solve, and cuts adjoint tape reads to NNZ words. No-op for models plan() rejects (e.g. 35-DOF G1)."""
    import os
    import mujoco
    from nablaengine.forest_engine import nv128, tree_chol
    if (m.nv > 64 or not nv128.level_mode() or tree_chol.mode() != "0"
            or os.environ.get("DK_FOREST_CHOL_BLK", "0").strip() not in ("", "0")
            or int(m.opt.cone) != int(mujoco.mjtCone.mjCONE_PYRAMIDAL)
            or not nv128.tree_ok(m) or not tree_chol.hessian_ok(m)):
        return src
    par = [int(p) for p in m.dof_parentid]
    P = plan(par)
    if P is None:
        return src
    tl = nv128.tlayout(par)
    nnz = tl["nnz"]
    G = gen(P, "nvl")
    lst = lambda v: ", ".join(map(str, v))
    has_sur = "adj_sur_hessian(" in src
    dev = (
        COMMON
        + f"#define NNZ_NVL {nnz}\n"
        + f"__device__ const unsigned short nvl_tri[{nnz}] = {{{lst(tl['tri'])}}};\n"
        + G.tables()
        + G.row_table("nvl_rh", tl["tbase"])
        + G.chol(name="nvl_chol_tri", atab="nvl_tri")
        + (G.chol(name="nvl_chol") if has_sur else "")
        + G.solve()
    )
    if "__global__ void k_adjoint(" in src:
        dev += nv128.tri_mul_rtr_t(par)
    edits = [
        ("struct Sim {\n", dev + "struct Sim {\n", 1),
        ("  CHOL_M_SOLVE(s.M, s.L, s.qacc0, lane, s.cbuf);\n",
         "  nvl_chol_tri<false>(s.M, nullptr, s.qacc0, nvl_rh, lane);\n", 1),
        ("  CHOL_M_SOLVE(s.L, s.L, s.tmp, lane, s.cbuf);\n",
         "  nvl_chol_tri<true>(s.L, s.L, s.tmp, nvl_rh, lane);\n", 1),
        ("      CHOL_H_SOLVE(s.L, s.L, s.p, lane, s.cbuf);\n",
         "      nvl_chol_tri<true>(s.L, s.L, s.p, nvl_rh, lane);\n", 1),
        (tree_chol.ANCHOR_REUSE,
         tree_chol.ANCHOR_REUSE.replace(
             "#if NEWTON_REUSE || NEWTON_REUSE_WIDE\n",
             "#ifndef NEWTON_REUSE_NVL\n#define NEWTON_REUSE_NVL 1\n#endif\n#if NEWTON_REUSE_NVL\n",
         ).replace("chol_resolve(s.L, s.p, lane, s.cbuf);", "nvl_solve(s.L, s.p, nvl_rh, lane);"), 1),
    ]
    if "__global__ void k_adjoint(" in src:
        edits += [
            ("  for (int e = lane; e < NTRI; e += 32) s.L[e] = __ldcs(rec + OFF_LQ + e);\n",
             "  for (int e = lane; e < NNZ_NVL; e += 32) s.L[e] = __ldcs(rec + OFF_LQ + e);\n", 1),
            ("  for (int e = lane; e < NTRI; e += 32) s.L[e] = __ldcs(rec + OFF_LH + e);\n",
             "  for (int e = lane; e < NNZ_NVL; e += 32) s.L[e] = __ldcs(rec + OFF_LH + e);\n", 1),
            ("  tri_solve_packed(s.L, s.y, lane);\n",
             "  nvl_solve(s.L, s.y, nvl_rh, lane);\n", 1),
            ("  tri_solve_packed(s.L, s.lam, lane);\n",
             "  nvl_solve(s.L, s.lam, nvl_rh, lane);\n", 1),
        ]
    for a, b, n in edits:
        if src.count(a) != n:
            raise RuntimeError(f"level_tree.apply_small: {a[:60]!r} found {src.count(a)} times, expected {n}")
        src = src.replace(a, b)
    if "__global__ void k_adjoint(" in src:
        src = src.replace("tri_mul_llt(s.L, ", "tri_mul_rtr(s.L, ")
    if has_sur:
        T = nv128.tree(par)
        nv = m.nv
        slot = [nnz] * (nv * (nv + 1) // 2)
        for q, e in enumerate(tl["tri"]):
            slot[e] = q
        doff, desc_flat = [0], []
        for u in range(nv):
            desc_flat.extend(T["desc"][u])
            doff.append(len(desc_flat))
        tables = (
            f"__device__ const unsigned short nvs_slot[NTRI] = {{{lst(slot)}}};\n"
            f"__constant__ unsigned short sur_cb[{nv}] = {{{lst(tl['tbase'])}}};\n"
            f"__constant__ unsigned char sur_dep[{nv}] = {{{lst(tl['depth'])}}};\n"
            f"__constant__ unsigned short sur_doff[{nv + 1}] = {{{lst(doff)}}};\n"
            f"__device__ const unsigned char sur_desc[{max(len(desc_flat), 1)}] = {{{lst(desc_flat or [0])}}};\n"
        )
        src = src.replace("struct Adj {", tables + "struct Adj {", 1)
        start = src.index("  for (int i = NV - 1; i >= 0; i--) {  // H = L L'")
        end = src.index("  const unsigned below", start)
        # In M's dof tree par[i] < i, every descendant r of u has r > u, so roots-first is u = 0 .. NV - 1
        rebuild = (
            "  // In-place H = R' R on M's tree pattern (roots first: desc[u] all have r > u, still holding R)\n"
            "  for (int u = 0; u < NV; u++) {\n"
            "    const int cu = sur_cb[u], du = sur_dep[u], d0 = sur_doff[u], d1 = sur_doff[u + 1];\n"
            "    float acc[2] = {0.f, 0.f};\n"
            "    const float ruu = s.L[cu + du];\n"
            "    for (int t = 0; t < 2; t++) {\n"
            "      const int e = lane + 32 * t;\n"
            "      if (e <= du) {\n"
            "        float h = ruu * s.L[cu + e];\n"
            "        for (int k = d0; k < d1; k++) {\n"
            "          const int cr = sur_cb[sur_desc[k]];\n"
            "          h = __fmaf_rn(s.L[cr + du], s.L[cr + e], h);\n"
            "        }\n"
            "        acc[t] = h;\n"
            "      }\n"
            "    }\n"
            "    __syncwarp();\n"
            "    for (int t = 0; t < 2; t++) {\n"
            "      const int e = lane + 32 * t;\n"
            "      if (e <= du) s.L[cu + e] = acc[t];\n"
            "    }\n"
            "    __syncwarp();\n"
            "  }\n"
        )
        src = src[:start] + rebuild + src[end:]
        src = src.replace(
            "          s.L[TRI(da, db)] += acc;\n",
            "          const int sl = nvs_slot[TRI(da, db)];\n"
            "          if (sl < NNZ_NVL) s.L[sl] += acc;\n",
            1,
        )
        src = src.replace(
            "    chol_solve_compact(s.L, s.L, s.lam, lane);\n",
            "    nvl_chol<false>(s.L, nullptr, s.lam, nvl_rh, lane);\n",
            1,
        )
    return src
