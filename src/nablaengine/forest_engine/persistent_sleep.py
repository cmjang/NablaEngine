"""Persistent tree scheduling; mutable state is explicitly owned by each com row."""
import re


def words(m):
    return 2 + 3 * int(m.ntree) + int(m.nq) + int(m.nv)


def prepare(collision, wake):
    # Input motion is a wake event, not gravity or static support.
    wake = wake[:wake.index('  for (int c = lane;')]
    # The threshold has already been substituted by schedule.py.
    wake = re.sub(r'!\(fabsf\(s.qvel\[i\]\) < [^)]*\)',
                  '(s.sleep[1] == 0.f || s.qvel[i] != s.sleep[2+3*NTREE+NQ+i])', wake)
    wake += r'''
  for (int b = lane+1; b < NB; b += 32)
    for (int j = 0; j < (JT_OF(b) == JFREE ? 7 : 1); j++)
      if (s.sleep[1] != 0.f && s.qpos[c_qadr[b]+j] != s.sleep[2+3*NTREE+c_qadr[b]+j])
        votes |= 1ull << tree_id[c_dadr[b]];
  votes = warp_union(votes);
  if (!lane) {
    float* st = s.sleep;
    int minimum = st[0] >= 1.f ? (int)st[0] : 10;
    if (st[1] == 0.f) {
      for (int t = 0; t < NTREE; t++) {
        st[2+t] = -minimum;
        sleep_link(st,t,1ull << t);
      }
      st[1] = 1.f;
    }
    s.busy = votes;
    for (int t = 0; t < NTREE; t++)
      if (votes & (1ull << t)) votes |= sleep_group(st,t);
    s.awake = 0;
    for (int t = 0; t < NTREE; t++) {
      if (votes & (1ull << t)) st[2+t] = -minimum;
      if (st[2+t] < 0.f) s.awake |= 1ull << t;
    }
  }
  __syncwarp();
'''
    collision = r'''
  TreeBits before_collision;
  do {
    before_collision = s.awake;
    if (!lane) s.ncon = 0;
    __syncwarp();
''' + collision + r'''
    TreeBits hits = 0;
    for (int c = lane; c < min(s.ncon,MAXCON); c += 32) {
      int pr = s.con_pair[c], a = c_gbody[PG1(pr)], b = c_gbody[PG2(pr)];
      if (a && b && (live(s.awake,c_dadr[a]) || live(s.awake,c_dadr[b])))
        hits |= (1ull << tree_id[c_dadr[a]]) | (1ull << tree_id[c_dadr[b]]);
    }
    hits = warp_union(hits) & ~s.awake;
    if (!lane) {
      for (int t = 0; t < NTREE; t++)
        if (hits & (1ull << t)) hits |= sleep_group(s.sleep,t);
      s.awake |= hits;
      for (int t = 0; t < NTREE; t++)
        if (hits & (1ull << t)) s.sleep[2+t] = -(s.sleep[0] >= 1.f ? s.sleep[0] : 10.f);
    }
    __syncwarp();
  } while (before_collision != s.awake);
  for (int i = lane; i < NV; i += 32) if (!live(s.awake,i)) s.qvel[i] = 0.f;
  __syncwarp();
'''
    return collision, wake


_HELPERS = r'''
__device__ inline TreeBits sleep_group(const float* s, int t) {
  return __float_as_uint(s[2+NTREE+2*t]) | ((TreeBits)__float_as_uint(s[3+NTREE+2*t]) << 32);
}
__device__ inline void sleep_link(float* s, int t, TreeBits mask) {
  s[2+NTREE+2*t] = __uint_as_float((unsigned)mask);
  s[3+NTREE+2*t] = __uint_as_float((unsigned)(mask >> 32));
}
template<class S>
__device__ void sleep_finish(S& s, int lane, float* rec) {
  TreeBits moving = s.busy;
  for (int i = lane; i < NV; i += 32) {
    if (!(fabsf(s.qvel[i]) < SLEEP_TOL)) moving |= 1ull << tree_id[i];
    if (c_jlim[i] != 0.f) {
      float lo, hi;
      limit_dists(i, s.qpos[DQADR(i)], &lo, &hi);
      if (fminf(lo,hi) < 0.f) moving |= 1ull << tree_id[i];
    }
  }
  moving = warp_union(moving);
  if (!lane) {
    float* st = s.sleep;
    float minimum = st[0] >= 1.f ? st[0] : 10.f;
    TreeBits groups[NTREE];
    for (int t = 0; t < NTREE; t++) groups[t] = 1ull << t;
    for (int c = 0; c < min(s.ncon,MAXCON); c++) {
      int pr = s.con_pair[c], a = c_gbody[PG1(pr)], b = c_gbody[PG2(pr)];
      if (!a || !b) continue;
      TreeBits joined = groups[tree_id[c_dadr[a]]] | groups[tree_id[c_dadr[b]]];
      for (int t = 0; t < NTREE; t++) if (groups[t] & joined) groups[t] = joined;
    }
    TreeBits ready = 0, zero = 0;
    for (int t = 0; t < NTREE; t++) if ((s.awake >> t) & 1ull) {
      st[2+t] = (moving >> t) & 1ull ? -minimum : fminf(-1.f,st[2+t]+1.f);
      if (st[2+t] == -1.f && !((moving >> t) & 1ull)) ready |= 1ull << t;
    }
    for (int t = 0; t < NTREE; t++) if ((s.awake >> t) & 1ull) {
      sleep_link(st,t,groups[t]);
      if ((groups[t] & ready) == groups[t]) { st[2+t] = 0.f; zero |= 1ull << t; }
    }
    if (rec) {
      __stcs(rec + OFF_SLEEP_ZERO, __uint_as_float((unsigned)zero));
      __stcs(rec + OFF_SLEEP_ZERO + 1, __uint_as_float((unsigned)(zero >> 32)));
    }
  }
  __syncwarp();
  for (int i = lane; i < NV; i += 32) if (s.sleep[2+tree_id[i]] == 0.f) {
    s.qvel[i] = 0.f; s.qacc[i] = 0.f;
  }
  for (int i = lane; i < NQ; i += 32) s.sleep[2+3*NTREE+i] = s.qpos[i];
  for (int i = lane; i < NV; i += 32) s.sleep[2+3*NTREE+NQ+i] = s.qvel[i];
  __syncwarp();
}
'''


def finish(src, m, tol):
    from .schedule import _edit, stride
    for name in ('Sim', 'SimP', 'SimNT', 'Hand'):
        src = _edit(src, 'struct '+name+' {', 'struct '+name+' {\n  float* sleep; TreeBits busy;')
    src = _edit(src, 'struct Adj {', 'struct Adj {\n  float sleep_qbar[NQ];')
    at = src.index('template <int PHASE = 0, class S>\n__device__ void substep_pre')
    src = src[:at] + _HELPERS.replace('SLEEP_TOL', f'{tol:.9e}f') + src[at:]
    # pair_bound precedes tree_id declarations; use a local body-to-tree table.
    ids = ','.join(str(int(m.body_treeid[b])) if b else '0' for b in range(m.nbody))
    mark = '__device__ __forceinline__ bool pair_bound(const S& s, int pr, const float* fn) {'
    src = _edit(src, mark, mark + '\n  const int bt[NB] = {'+ids+'};\n'
                '  int a = c_gbody[PG1(pr)], b = c_gbody[PG2(pr)];\n'
                '  if (!(a && ((s.awake >> bt[a]) & 1ull)) && !(b && ((s.awake >> bt[b]) & 1ull))) return false;')
    # Terrain has a separate candidate pipeline. Gate each narrowphase entry
    # as well, including native heightfields and round terrain elements.
    for name in ('terrain_box', 'terrain_round', 'terrain_hfield'):
        pattern = r'(void ' + name + r'\(S& s, int pair, int g,[^\n]*\{)'
        guard = ('\n  const int bt[NB] = {' + ids + '};\n'
                 '  if (!((s.awake >> bt[c_gbody[g]]) & 1ull)) return;')
        src = re.sub(pattern, lambda match: match[0] + guard, src)
    src = _edit(src, '  PROF(11);', '  sleep_finish(s, lane, rec);\n  PROF(11);')
    src = _edit(src, '  APROF(APROF_RECORD);', """  APROF(APROF_RECORD);
  const TreeBits zero_velocity = __float_as_uint(__ldcs(rec + OFF_SLEEP_ZERO)) |
      ((TreeBits)__float_as_uint(__ldcs(rec + OFF_SLEEP_ZERO + 1)) << 32);
  for (int i = lane; i < NV; i += 32) if (live(zero_velocity,i)) s.vbar[i] = 0.f;
  __syncwarp();""")
    # Preserve incoming position cotangents through all skipped adjoint stages.
    src = _edit(src, '  APROF(APROF_RECORD);', '  APROF(APROF_RECORD);\n  for (int i = lane; i < NQ; i += 32) s.sleep_qbar[i] = s.qbar[i];\n  __syncwarp();')
    src = src.replace('for (int i = lane; i < NQ; i += 32) s.qbar[i] = 0.f;', '')
    src = src.replace('s.qbar[c_qadr[b]+k] = 0.f;', 's.qbar[c_qadr[b]+k] = s.sleep_qbar[c_qadr[b]+k];')
    return stride(src)
