#!/usr/bin/env python3
"""Kaggle Santa 2026 solver v5.

On top of v4 (251,964 steps on the 1000 scored puzzles):
  - deeper recursive plans (depth 3) as the default shared configuration
  - capped resident powers of two: only 2^0..2^24 stay in dedicated
    registers, the freed registers go to the value cache and ~7 setup
    steps are saved (P=24 measured best; P=31 kept as another config)
  - pool-aware inverse plans: a subvalue v may be built as u op a /
    a op u for a value a already in the pool, with u planned
    recursively -- near-sharing of intermediates across targets
  - randomised restarts of the shared solver (noise in candidate
    scoring) for a more diverse program pool
  - trace merging: the programs from all configurations are merged
    into one derivation pool (value -> alternative (op, a, b)
    derivations) and a minimum-cost DAG covering all targets is
    extracted with an ILP (scipy/HiGHS), then scheduled into the
    48 registers with liveness analysis and rematerialisation
  - the v4 configurations are included, so v5 is never worse than v4
    on any puzzle
"""
import csv, json, random, sys
from functools import lru_cache
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

import solver_v3 as v3
import solver_v4 as v4
from solver_v2 import build_cost, verify
from solver_v3 import Solver3, approx_cost, naf_w
from solver_v4 import SharedSolver, Solver4, dead_code_elim

naf_w = lru_cache(maxsize=None)(naf_w)
v4.factorize = lru_cache(maxsize=None)(v4.factorize)
_P_APPROX_CACHE = {}
_POP16 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.int64)


def _naf_bound(p):
    """Largest v whose top NAF digit is <= p: 2^p + 2^(p-2) + ..."""
    return sum(1 << k for k in range(p, -1, -2))


class Solver5(SharedSolver):
    """SharedSolver + capped powers + pool-aware inverse plans + noise."""

    def __init__(self, starts, targets, limit, pcap=24, invop=True,
                 noise=0.0, seed=0, **kw):
        kw.setdefault("depth", 3)
        self.pcap = pcap
        self.invop = invop
        self.noise = noise
        self.rng5 = random.Random(seed)
        fake_limit = min(limit, (1 << (pcap + 1)) - 1)
        super().__init__(starts, targets, fake_limit, **kw)
        self.limit = limit  # only P / register layout used the fake limit
        self._p_approx_memo = {}
        self._inv_cache = {}

    # -- P-aware approximate build cost ---------------------------------
    def p_approx(self, u):
        if u <= 1:
            return 0
        memo = _P_APPROX_CACHE
        key = (self.P, u)
        if key in memo:
            return memo[key]
        if u.bit_length() <= self.P + 1:
            c = max(1, naf_w(u) - 1)
        else:
            s = min(self.P, u.bit_length() // 2)
            lo = u & ((1 << s) - 1)
            c = (self.p_approx(u >> s) + 1
                 + (self.p_approx(lo) + 1 if lo else 0))
        memo[key] = c
        return c

    def mult_shortlist(self, v, ms, mc, k):
        cache = getattr(self, "_ms_cache", None)
        if cache is None:
            cache = self._ms_cache = {}
        key = (v, id(ms), k)
        if key in cache:
            return cache[key]
        lo = max(16, min(v >> 33, 1 << max(4, self.P - 2)))
        mask = ((ms >= lo) & (ms < v) & (ms <= self.limit)
                & (ms <= _naf_bound(self.P)))
        if not np.any(mask):
            cache[key] = []
            return []
        M = ms[mask]
        cm = mc[mask]
        q = (v + M // 2) // M
        prod = q * M
        r = v - prod
        ok = (q >= 1) & (prod <= self.limit)
        if not np.any(ok):
            cache[key] = []
            return []
        M, cm, q, r = M[ok], cm[ok], q[ok], r[ok]

        def wproxy(x):
            x = np.abs(x)
            return _POP16[(x ^ (x >> 1)).view(np.uint16)
                          .reshape(-1, 4)].sum(axis=1) * 0.7

        cq = np.where(q <= 1, 0, np.maximum(1, wproxy(q) - 1))
        cr = np.where(r == 0, 0, np.maximum(1, wproxy(r) - 1) + 1)
        total = cm + cq + 1 + cr
        if len(total) > k:
            idx = np.argpartition(total, k)[:k]
        else:
            idx = np.arange(len(total))
        idx = idx[np.argsort(total[idx])]
        out = [(int(M[i]), int(q[i]), int(r[i])) for i in idx]
        cache[key] = out
        return out

    # -- plan: P-aware subcosts + pool-aware inverse candidates ----------
    def plan(self, v, depth):
        if v in self.pool:
            return (0, ("copy",))
        key = (v, depth)
        if key in self.plan_memo:
            return self.plan_memo[key]
        best = (10 ** 9, None)
        sub = depth - 1

        def consider(cost, node):
            nonlocal best
            if cost < best[0]:
                best = (cost, node)

        def subcost(u):
            if u == 0 or u in self.pool:
                return 0
            if sub >= 1:
                return self.plan(u, sub)[0]
            return self.p_approx(u)

        if self.naf_ok(v):
            consider(build_cost(v), ("naf",))
        split_cands = []
        for s in range(4, self.P + 1):
            hi, lo = v >> s, v & ((1 << s) - 1)
            if hi == 0:
                continue
            if (hi << s) <= self.limit:
                split_cands.append(
                    (self.p_approx(hi) + 1
                     + (self.p_approx(lo) + 1 if lo else 0), s, hi, lo, +1))
            if lo:
                hi2, lo2 = hi + 1, (1 << s) - lo
                if (hi2 << s) <= self.limit:
                    split_cands.append(
                        (self.p_approx(hi2) + 1 + self.p_approx(lo2) + 1,
                         s, hi2, lo2, -1))
        split_cands.sort()
        for _, s, hi, lo, sign in split_cands[:3]:
            c = subcost(hi) + 1 + (subcost(lo) + 1 if lo else 0)
            consider(c, ("split", s, hi, lo, sign))
        if v.bit_length() >= (18 if depth >= 2 else 20):
            if depth >= 2:
                cands = self.mult_shortlist(v, v3.MS_TOP, v3.MC_TOP,
                                            self.mult_k)
            else:
                cands = self.mult_shortlist(v, v3.MS_W2, v3.MC_W2,
                                            self.sub_mult_k)
            for M, q, r in cands:
                if not self.naf_ok(M):
                    continue
                cm = 0 if M in self.pool else max(1, naf_w(M) - 1)
                c = cm + subcost(q) + 1 + (subcost(abs(r)) + 1 if r else 0)
                consider(c, ("mult", M, q, r))
        start_cands = []
        for a in set(self.starts):
            if a <= 1:
                continue
            q = round(v / a)
            if q < 1 or q * a > self.limit:
                continue
            r = v - q * a
            start_cands.append((self.p_approx(q) + 1
                                + (self.p_approx(abs(r)) + 1 if r else 0),
                                a, q, r))
        start_cands.sort()
        for _, a, q, r in start_cands[:2]:
            c = subcost(q) + 1 + (subcost(abs(r)) + 1 if r else 0)
            consider(c, ("mult", a, q, r))
        assert best[1] is not None, f"no plan for {v}"
        self.plan_memo[key] = best
        if self.invop and depth >= 2:
            inv = self._invop_plan(v, depth, best)
            if inv[0] < best[0]:
                return inv
        return best

    def _invop_plan(self, v, depth, best):
        """v = u op a / a op u for a in pool, u planned recursively."""
        key = (v, depth, frozenset(self.pool))
        if key in self._inv_cache:
            return self._inv_cache[key]
        cands = []
        for a in list(self.pool):
            if a <= 1:
                continue
            us = []
            if v > a:
                us.append((v - a, ("+", "ua")))
            us.append((v + a, ("-", "ua")))
            if a > v:
                us.append((a - v, ("-", "au")))
            if v % a == 0 and v // a > 1:
                us.append((v // a, ("*", "ua")))
            if a % v == 0 and a // v > 1:
                us.append((a // v, ("/", "au")))
            if v * a <= self.limit:
                us.append((v * a, ("/", "ua")))
            for u, node_op in us:
                if u <= 1 or u == v:
                    continue
                est = (0 if u in self.pool else approx_cost(u)) + 1
                if est < best[0]:
                    cands.append((est, u, a, node_op))
        cands.sort()
        seen = set()
        for est, u, a, (op, side) in cands[:24]:
            if u in seen:
                continue
            seen.add(u)
            if u in self.pool:
                c = 1
            else:
                try:
                    c = self.plan(u, depth - 1)[0] + 1
                except Exception:
                    continue
            if c < best[0]:
                best = (c, ("invop", op, side, a, u))
        self._inv_cache[key] = best
        return best

    def near_factor_candidates(self, t):
        cache = getattr(self, "_nf_cache", None)
        if cache is None:
            cache = self._nf_cache = {}
        if t not in cache:
            cache[t] = list(super().near_factor_candidates(t))
        yield from cache[t]

    def _execute_node(self, v, node, dest, depth):
        if node[0] == "invop":
            _, op, side, a, u = node
            sub = max(1, depth - 1)
            areg = self.pool[a]
            self.protected.append(areg)
            ureg = self.get_operand(u, dest, sub)
            self.protected.remove(areg)
            if side == "ua":
                self.emit(op, ureg, areg, dest, v)
            else:
                self.emit(op, areg, ureg, dest, v)
        else:
            super()._execute_node(v, node, dest, depth)

    def discounted(self, t, cands):
        score, cost, node = super().discounted(t, cands)
        if not self.noise:
            return score, cost, node
        # re-pick with noise on the discounted score
        W = self.future_weights(exclude=t)
        best = None
        for c, nd in cands:
            bonus = 0.0
            if self.alpha:
                for val in self.expanded_subs(nd):
                    if val in self.pool or val == t:
                        continue
                    saving = min(approx_cost(val), v4.SAVE_CAP)
                    if saving < 2:
                        continue
                    w = W.get(val, 0.0)
                    if val in self.remaining_set:
                        bonus += saving + min(approx_cost(val), v4.SAVE_CAP)
                    elif w > 0:
                        bonus += self.alpha * min(w, 2.0) * saving
            s = c - bonus + self.rng5.uniform(0, self.noise)
            if best is None or s < best[0]:
                best = (s, c, nd)
        return best


# --------------------------------------------------------------------------
# Trace merging: minimum-cost DAG extraction + register scheduling
# --------------------------------------------------------------------------

def _derivations(starts, programs):
    """value -> set of (op, a, b) derivations seen in any program.
    Leaves (starting values and 1) need no derivation."""
    leaves = set(starts) | {1}
    deriv = defaultdict(set)
    pos = {}
    for pi, prog in enumerate(programs):
        regs = [None] * 48
        for i, v in enumerate(starts):
            regs[i] = v
        for step, (op, i, j, d) in enumerate(prog):
            a, b = regs[i], regs[j]
            v = {"+": a + b, "-": a - b, "*": a * b, "/": a // b}[op]
            if v not in leaves and a != v and b != v:
                deriv[v].add((op, a, b))
            if v not in pos or step < pos[v]:
                pos[v] = step
            regs[d] = v
    return leaves, deriv, pos


def _extract_dag(starts, targets, limit, programs, time_limit=20.0):
    """ILP: choose derivations minimising the number of built values.
    Returns {value: (op, a, b)} for the chosen DAG, or None."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix

    leaves, deriv, pos = _derivations(starts, programs)
    # prune: keep only ancestors of targets that are reachable from leaves
    target_set0 = set(targets)
    ancestors = set()
    stack = [t for t in target_set0 if t in deriv]
    while stack:
        v = stack.pop()
        if v in ancestors:
            continue
        ancestors.add(v)
        for op, a, b in deriv[v]:
            for u in (a, b):
                if u in deriv and u not in ancestors:
                    stack.append(u)
    reachable = set(leaves)
    changed = True
    while changed:
        changed = False
        for v in ancestors:
            if v not in reachable and any(
                    a in reachable and b in reachable
                    for op, a, b in deriv[v]):
                reachable.add(v)
                changed = True
    values = [v for v in deriv
              if v not in leaves and v in ancestors and v in reachable]
    vindex = {v: i for i, v in enumerate(values)}
    edges = []          # (value, op, a, b)
    for v in values:
        for (op, a, b) in deriv[v]:
            if (a in leaves or a in vindex) and (b in leaves or b in vindex):
                edges.append((v, op, a, b))
    nv, ne = len(values), len(edges)
    if nv == 0 or ne == 0:
        return None
    # variables: x_v (value built), y_e (derivation used), level_v
    # level prevents cycles: level_v >= level_u + 1 - M(1-y_e) for u in {a,b}
    M = nv + 1
    nvar = nv + ne + nv
    c = np.zeros(nvar)
    c[:nv] = 1.0
    for ei, (v, op, a, b) in enumerate(edges):
        # tie-break: prefer derivations with fewer non-leaf operands
        c[nv + ei] = 1e-4 * ((a not in leaves) + (b not in leaves))
    integrality = np.ones(nvar)
    integrality[nv + ne:] = 0
    bounds = Bounds(np.zeros(nvar),
                    np.concatenate([np.ones(nv + ne),
                                    np.full(nv, float(M))]))
    rows, lbs, ubs = [], [], []

    def add_row(coefs, lb, ub):
        rows.append(coefs)
        lbs.append(lb)
        ubs.append(ub)

    edges_of = defaultdict(list)
    for ei, (v, op, a, b) in enumerate(edges):
        edges_of[v].append(ei)
    target_set = set(targets)
    for v in values:
        vi = vindex[v]
        # sum_e y_e = x_v  (exactly one derivation if built)
        co = {vi: -1.0}
        for ei in edges_of[v]:
            co[nv + ei] = 1.0
        add_row(co, 0.0, 0.0)
        if v in target_set:
            add_row({vi: 1.0}, 1.0, 1.0)
    for ei, (v, op, a, b) in enumerate(edges):
        # y_e <= x_v ; y_e <= x_a ; y_e <= x_b (non-leaf operands)
        add_row({nv + ei: 1.0, vindex[v]: -1.0}, -np.inf, 0.0)
        for u in (a, b):
            if u not in leaves:
                add_row({nv + ei: 1.0, vindex[u]: -1.0}, -np.inf, 0.0)
                # level_v - level_u + M*y_e <= M - 1
                add_row({nv + ne + vindex[v]: 1.0,
                         nv + ne + vindex[u]: -1.0,
                         nv + ei: float(M)}, -np.inf, float(M - 1))
    A = lil_matrix((len(rows), nvar))
    for ri, co in enumerate(rows):
        for ci, val in co.items():
            A[ri, ci] = val
    res = milp(c, integrality=integrality, bounds=bounds,
               constraints=LinearConstraint(A.tocsr(), lbs, ubs),
               options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    if not res.success and res.x is None:
        return None
    x = res.x
    dag = {}
    for ei, (v, op, a, b) in enumerate(edges):
        if x[nv + ei] > 0.5:
            dag[v] = (op, a, b)
    if not target_set.issubset(set(dag) | leaves):
        return None
    return dag


def _schedule(starts, targets, limit, dag, programs=(), strategy='pos'):
    """Schedule a derivation DAG into 48 registers.

    Topological order prioritised by first appearance in the source
    traces (keeps liveness close to a real program), farthest-next-use
    eviction, rematerialisation of evicted values on demand."""
    import heapq
    leaves = set(starts) | {1}
    _, _, pos = _derivations(starts, list(programs)) if programs else (None, None, {})
    consumers = defaultdict(set)
    indeg = {}
    for v, (op, a, b) in dag.items():
        deps = {u for u in (a, b) if u in dag}
        indeg[v] = len(deps)
        for u in deps:
            consumers[u].add(v)
    if isinstance(strategy, tuple) and strategy[0] == 'rand':
        rng = random.Random(strategy[1])
        prio = {v: rng.random() for v in dag}
        heap = [(prio[v], v) for v in dag if indeg[v] == 0]
        heapq.heapify(heap)
        order = []
        while heap:
            _, v = heapq.heappop(heap)
            order.append(v)
            for w in consumers[v]:
                indeg[w] -= 1
                if indeg[w] == 0:
                    heapq.heappush(heap, (prio[w], w))
    elif isinstance(strategy, tuple) and strategy[0] == 'dfsrand':
        rng = random.Random(strategy[1])
        order = []
        seen = set()
        def visit(v):
            if v in seen or v not in dag:
                return
            seen.add(v)
            ops = list(dag[v][1:])
            rng.shuffle(ops)
            for u in ops:
                visit(u)
            order.append(v)
        tgts = [t for t in targets if t in dag]
        rng.shuffle(tgts)
        for t in tgts:
            visit(t)
        rest = list(dag)
        rng.shuffle(rest)
        for v in rest:
            visit(v)
    elif strategy == 'dfs':
        order = []
        seen = set()
        def visit(v):
            if v in seen or v not in dag:
                return
            seen.add(v)
            for u in dag[v][1:]:
                visit(u)
            order.append(v)
        for t in sorted((t for t in targets if t in dag),
                        key=lambda t: pos.get(t, 10 ** 9)):
            visit(t)
        for v in sorted(dag, key=lambda v: pos.get(v, 10 ** 9)):
            visit(v)
    elif strategy == 'level':
        level = {}
        def lev(v):
            if v not in dag:
                return 0
            if v not in level:
                level[v] = 1 + max(lev(u) for u in dag[v][1:])
            return level[v]
        order = sorted(dag, key=lambda v: (lev(v), pos.get(v, 10 ** 9)))
    else:
        heap = [(pos.get(v, 10 ** 9), v) for v in dag if indeg[v] == 0]
        heapq.heapify(heap)
        order = []
        while heap:
            _, v = heapq.heappop(heap)
            order.append(v)
            for w in consumers[v]:
                indeg[w] -= 1
                if indeg[w] == 0:
                    heapq.heappush(heap, (pos.get(w, 10 ** 9), w))
    if len(order) != len(dag):
        raise RuntimeError("cyclic DAG")
    uses = defaultdict(list)
    for idx, v in enumerate(order):
        for u in dag[v][1:]:
            if u in dag:
                uses[u].append(idx)
    prog = []
    reg_of = {}
    val_of = {}
    for i, v in enumerate(starts):
        reg_of.setdefault(v, i)
        val_of[i] = v
    free = [r for r in range(48) if r not in val_of]

    def alloc(protected, cur_idx):
        if free:
            return free.pop()
        cand = []
        for v, r in reg_of.items():
            if v in leaves or r in protected:
                continue
            nxt = [i for i in uses[v] if i > cur_idx]
            cand.append((nxt[0] if nxt else 10 ** 9, r, v))
        if not cand:
            raise RuntimeError("no register available")
        cand.sort(reverse=True)
        _, r, v = cand[0]
        del reg_of[v]
        del val_of[r]
        return r

    def operand(u, cur_idx, protected):
        if u in reg_of:
            return reg_of[u]
        if u == 1:
            r = alloc(protected, cur_idx)
            prog.append(["/", 0, 0, r])
            reg_of[1] = r
            val_of[r] = 1
            return r
        if u in leaves:
            raise RuntimeError(f"leaf {u} lost")
        return emit(u, cur_idx, protected)

    def emit(v, cur_idx, protected=frozenset()):
        op, a, b = dag[v]
        ra = operand(a, cur_idx, protected)
        rb = operand(b, cur_idx, protected | {ra})
        dest = None
        for u, r in ((a, ra), (b, rb)):
            if (u in dag and r not in protected
                    and not [i for i in uses[u] if i > cur_idx]):
                dest = r
                if reg_of.get(u) == r:
                    del reg_of[u]
                break
        if dest is None:
            dest = alloc(protected | {ra, rb}, cur_idx)
        prog.append([op, ra, rb, dest])
        reg_of[v] = dest
        val_of[dest] = v
        return dest

    for idx, v in enumerate(order):
        if v not in reg_of:
            emit(v, idx)
    return prog


def merge_programs(starts, targets, limit, programs):
    """Best program from trace merging, or None if it does not help."""
    if len(programs) < 2:
        return None
    dag = _extract_dag(starts, targets, limit, programs)
    if dag is None:
        return None
    best = None
    strategies = ["pos", "dfs", "level"] + \
        [("dfsrand", s) for s in range(12)] + \
        [("rand", s) for s in range(12)]
    for strategy in strategies:
        try:
            prog = _schedule(starts, targets, limit, dag, programs,
                             strategy=strategy)
            prog = dead_code_elim(starts, targets, prog)
            n = verify(starts, targets, limit, prog)
        except Exception:
            continue
        if best is None or n < best[1]:
            best = (prog, n)
            if n <= len(dag) + (0 if 1 in set(starts) else 1):
                break
    return best


CONFIGS = [
    (Solver5, dict(alpha=0.3, pcap=24, depth=3)),
    (Solver5, dict(alpha=0.15, pcap=31, depth=2, noise=1.5, seed=1)),
    (Solver5, dict(alpha=0.3, pcap=28, depth=2, noise=1.5, seed=2)),
    (SharedSolver, dict(alpha=0.3, depth=2)),          # v4 config
    (Solver4, dict(depth=2, mult_k=60, sub_mult_k=24,
                   diff_k=16, ratio_k=16)),            # v4 config
    (Solver3, dict()),                                 # v4 config
]


def solve_one(args):
    pid, starts, targets, limit = args
    best_prog, best_n = None, None
    programs = []
    for cls, kw in CONFIGS:
        try:
            prog = cls(starts, targets, limit, **kw).solve()
            prog = dead_code_elim(starts, targets, prog)
            n = verify(starts, targets, limit, prog)
        except Exception:
            continue
        programs.append(prog)
        if best_n is None or n < best_n:
            best_prog, best_n = prog, n
    assert best_prog is not None, pid
    merged = merge_programs(starts, targets, limit, programs)
    if merged is not None and merged[1] < best_n:
        best_prog, best_n = merged
    return pid, best_prog, best_n


def run(puzzles_csv, out_csv=None, procs=4):
    rows = list(csv.DictReader(open(puzzles_csv)))
    jobs = [(r["id"], json.loads(r["starting_values"]),
             json.loads(r["targets"]), int(r["value_limit"])) for r in rows]
    if procs > 1:
        results = []
        ckpt = (out_csv + ".partial") if out_csv else None
        with Pool(procs) as pool:
            for i, res in enumerate(
                    pool.imap_unordered(solve_one, jobs), 1):
                results.append(res)
                if ckpt:
                    with open(ckpt, "a", newline="") as f:
                        csv.writer(f).writerow(
                            [res[0], json.dumps(res[1],
                                                 separators=(",", ":"))])
                if i % 50 == 0 or i == len(jobs):
                    print(f"done {i}/{len(jobs)}", flush=True)
        order = {j[0]: k for k, j in enumerate(jobs)}
        results.sort(key=lambda r: order[r[0]])
    else:
        results = [solve_one(j) for j in jobs]
    total = sum(n for _, _, n in results)
    worst = max(n for _, _, n in results)
    if out_csv:
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "program"])
            for pid, prog, _ in results:
                w.writerow([pid, json.dumps(prog, separators=(",", ":"))])
    print(f"puzzles={len(rows)} total_steps={total} "
          f"mean={total/len(rows):.1f} worst={worst} all_verified=True")
    return total


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
