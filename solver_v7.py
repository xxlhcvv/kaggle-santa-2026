#!/usr/bin/env python3
"""Kaggle Santa 2026 solver v7.

On top of v6 (221,357 steps on the 1000 scored puzzles):
  - CP-SAT (OR-Tools) minimum-DAG extraction instead of HiGHS ILP:
    the enriched extraction that hit the 30s HiGHS limit (incumbent
    only, gap ~2%) solves to proven optimality in <1s with CP-SAT,
    which unlocks much larger enrichment pools.  Falls back to the
    v6 scipy/HiGHS extraction when ortools is not installed
    (pip install ortools).
  - enrichment with larger caps (cap_new=800 new intermediates,
    10 derivations/value, closure cap 6) and candidate ranking:
    new intermediates are kept by how many targets they serve,
    derivations by operand reuse, instead of first-come order.
    Each seed trace (prior / plain-merged / best config) is
    enriched separately -- enriching over all traces at once makes
    the extraction pool intractable even for CP-SAT.
  - enrichment iterated to a fixed point on the current best
    (up to 3 rounds).
  - register scheduling with rematerialisation-cost-aware eviction
    and pinning of the 8 highest-fanout values, many random
    restarts (independent-family DAGs lost ~10% to scheduling
    under the v5 farthest-next-use eviction).
  - per-config 180s timeout (a few puzzles make a config explode).
  - 8 noisy trace configurations (v6's 4 plus 4 new, one depth-3).
  - plain trace merge also via CP-SAT extraction.
  - prior program (v6 submission) included as a trace, so v7 <= v6
    per puzzle; checkpoint/resume via <out>.partial.

Usage: python3 solver_v7.py puzzles.csv submission_v7.csv [prior.csv]
"""
import csv, json, os, signal, sys, time
from collections import defaultdict, Counter
from multiprocessing import Pool

import solver_v5 as v5
import solver_v6 as v6
from solver_v2 import verify
from solver_v4 import dead_code_elim
from solver_v5 import Solver5

try:
    from ortools.sat.python import cp_model
    HAVE_CP = True
except Exception:
    HAVE_CP = False

CAP_NEW = 800
CAP_PER_VALUE = 10
CLOSURE_CAP = 6
MAX_ROUNDS = 3
CP_TIME = 20.0


def enrich(starts, targets, limit, programs,
           cap_per_value=CAP_PER_VALUE, cap_new=CAP_NEW,
           closure_cap=CLOSURE_CAP):
    """Synthetic derivations from the trace value pool, ranked caps."""
    leaves, deriv, pos = v5._derivations(starts, programs)
    pool = set(leaves) | set(deriv)
    for ds in deriv.values():
        for op, a, b in ds:
            pool.add(a); pool.add(b)
    pool = sorted(v for v in pool if 0 < v <= limit)
    poolset = set(pool)
    # operand reuse score: how often a value is used in traces/targets
    reuse = Counter()
    for ds in deriv.values():
        for op, a, b in ds:
            reuse[a] += 1; reuse[b] += 1
    for t in targets:
        reuse[t] += 3
    closure = defaultdict(list)

    def cadd(v, d):
        if v <= 0 or v > limit or d[1] == v or d[2] == v:
            return
        lst = closure[v]
        if d in lst:
            return
        if len(lst) < closure_cap:
            lst.append(d)
        else:
            # keep derivations whose operands are most reused
            score = reuse[d[1]] + reuse[d[2]]
            worst = min(range(len(lst)),
                        key=lambda i: reuse[lst[i][1]] + reuse[lst[i][2]])
            if score > reuse[lst[worst][1]] + reuse[lst[worst][2]]:
                lst[worst] = d

    for a in pool:
        for b in pool:
            cadd(a + b, ('+', a, b))
            if a > b:
                cadd(a - b, ('-', a, b))
            if a > 1 and b > 1 and a * b <= limit:
                cadd(a * b, ('*', a, b))
            if b > 1 and a % b == 0 and a // b > 1:
                cadd(a // b, ('/', a, b))

    extra = defaultdict(set)
    for v in deriv:
        cand = [d for d in closure.get(v, ()) if d not in deriv[v]]
        cand.sort(key=lambda d: -(reuse[d[1]] + reuse[d[2]]))
        for d in cand[:cap_per_value]:
            extra[v].add(d)

    # new intermediates w: target one op from w, w one op from pool.
    # collect all, rank by number of target links, then cap.
    links = defaultdict(list)          # w -> [(target, link_deriv)]
    for t in targets:
        if t in leaves:
            continue
        for a in pool:
            if a <= 1:
                continue
            cand = [(t - a, '+'), (t + a, '-w'), (a - t, '-a')]
            if t % a == 0 and t // a > 1:
                cand.append((t // a, '*'))
            if a % t == 0 and a // t > 1:
                cand.append((a // t, '/a'))
            if t * a <= limit:
                cand.append((t * a, '/w'))
            for w, kind in cand:
                if w <= 1 or w > limit or w in poolset or w == t:
                    continue
                if w not in closure:
                    continue
                link = {'+': ('+', w, a), '-w': ('-', w, a),
                        '-a': ('-', a, w), '*': ('*', w, a),
                        '/w': ('/', w, a), '/a': ('/', a, w)}[kind]
                links[w].append((t, link))
    ranked = sorted(links, key=lambda w: -len({t for t, _ in links[w]}))
    for w in ranked[:cap_new]:
        cand = sorted(closure[w],
                      key=lambda d: -(reuse[d[1]] + reuse[d[2]]))
        for d in cand[:4]:
            extra[w].add(d)
        per_target = Counter()
        for t, link in links[w]:
            if per_target[t] < 4 and len(extra[t]) < cap_per_value + 16:
                extra[t].add(link)
                per_target[t] += 1
    return extra


def extract_dag_cp(starts, targets, limit, programs, extra,
                   time_limit=CP_TIME):
    leaves, deriv, pos = v5._derivations(starts, programs)
    for v, ds in extra.items():
        deriv[v] |= ds
    target_set = set(targets)
    ancestors = set()
    stack = [t for t in target_set if t in deriv]
    while stack:
        v = stack.pop()
        if v in ancestors:
            continue
        ancestors.add(v)
        for op, a, b in deriv[v]:
            for u in (a, b):
                if u in deriv and u not in ancestors:
                    stack.append(u)
    depth = {v: 0 for v in leaves}
    changed = True
    while changed:
        changed = False
        for v in ancestors:
            for op, a, b in deriv[v]:
                if a in depth and b in depth:
                    d = max(depth[a], depth[b]) + 1
                    if v not in depth or d < depth[v]:
                        depth[v] = d
                        changed = True
    values = [v for v in deriv
              if v not in leaves and v in ancestors and v in depth]
    vset = set(values)
    edges = []
    for v in values:
        for (op, a, b) in deriv[v]:
            if (a in leaves or a in vset) and (b in leaves or b in vset):
                edges.append((v, op, a, b))
    if not values or not edges:
        return None
    m = cp_model.CpModel()
    x = {v: m.NewBoolVar(f"x{i}") for i, v in enumerate(values)}
    maxlev = max(depth[v] for v in values) + 40
    lev = {v: m.NewIntVar(depth[v], maxlev, f"l{i}")
           for i, v in enumerate(values)}
    y = []
    edges_of = defaultdict(list)
    for ei, (v, op, a, b) in enumerate(edges):
        yv = m.NewBoolVar(f"y{ei}")
        y.append(yv)
        edges_of[v].append(ei)
        for u in (a, b):
            if u not in leaves:
                m.AddImplication(yv, x[u])
                m.Add(lev[v] >= lev[u] + 1).OnlyEnforceIf(yv)
    for v in values:
        m.Add(sum(y[ei] for ei in edges_of[v]) == x[v])
        if v in target_set:
            m.Add(x[v] == 1)
    m.Minimize(sum(x.values()))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = float(time_limit)
    s.parameters.num_workers = 1
    st = s.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    dag = {}
    for ei, (v, op, a, b) in enumerate(edges):
        if s.Value(y[ei]):
            dag[v] = (op, a, b)
    if not target_set.issubset(set(dag) | leaves):
        return None
    return dag


def _schedule2(starts, targets, limit, dag, programs=(),
               strategy="dfs", evict="cheap", pin=8):
    """Register scheduling with rematerialisation-cost-aware eviction
    and pinning of the highest-fanout values (powers of two etc.)."""
    import heapq, random
    leaves = set(starts) | {1}
    _, _, pos = v5._derivations(starts, list(programs)) if programs \
        else (None, None, {})
    consumers = defaultdict(set)
    indeg = {}
    for v, (op, a, b) in dag.items():
        deps = {u for u in (a, b) if u in dag}
        indeg[v] = len(deps)
        for u in deps:
            consumers[u].add(v)
    fan = Counter()
    for v, (op, a, b) in dag.items():
        fan[a] += 1; fan[b] += 1
    pinned = {v for v, _ in fan.most_common(pin) if v in dag}
    sub = {}
    def subsize(v):
        if v not in dag:
            return 0
        if v not in sub:
            sub[v] = 1 + sum(subsize(u) for u in set(dag[v][1:])
                             if u in dag)
        return sub[v]
    for v in dag:
        subsize(v)
    if isinstance(strategy, tuple) and strategy[0] == "rand":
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
    elif isinstance(strategy, tuple):  # dfsrand
        rng = random.Random(strategy[1])
        order, seen = [], set()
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
    elif strategy == "level":
        level = {}
        def lev(v):
            if v not in dag:
                return 0
            if v not in level:
                level[v] = 1 + max(lev(u) for u in dag[v][1:])
            return level[v]
        order = sorted(dag, key=lambda v: (lev(v), pos.get(v, 10 ** 9)))
    elif strategy == "pos":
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
    else:  # dfs
        order, seen = [], set()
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
    if len(order) != len(dag):
        raise RuntimeError("cyclic DAG")
    uses = defaultdict(list)
    for idx, v in enumerate(order):
        for u in dag[v][1:]:
            if u in dag:
                uses[u].append(idx)
    prog, reg_of, val_of = [], {}, {}
    for i, v in enumerate(starts):
        reg_of.setdefault(v, i)
        val_of[i] = v
    free = [r for r in range(48) if r not in val_of]

    def alloc(protected, cur):
        if free:
            return free.pop()
        cand = []
        for v, r in reg_of.items():
            if v in leaves or r in protected or v in pinned:
                continue
            nxt = [i for i in uses[v] if i > cur]
            d = (nxt[0] - cur) if nxt else 10 ** 6
            score = d / max(1, sub.get(v, 1)) if evict == "cheap" else d
            cand.append((score, r, v))
        if not cand:
            for v, r in reg_of.items():
                if v not in leaves and r not in protected:
                    cand.append((0, r, v))
        cand.sort(reverse=True)
        _, r, v = cand[0]
        del reg_of[v]; del val_of[r]
        return r

    def operand(u, cur, protected):
        if u in reg_of:
            return reg_of[u]
        if u == 1:
            r = alloc(protected, cur)
            prog.append(["/", 0, 0, r])
            reg_of[1] = r; val_of[r] = 1
            return r
        if u in leaves:
            raise RuntimeError("leaf lost")
        return emit(u, cur, protected)

    def emit(v, cur, protected=frozenset()):
        op, a, b = dag[v]
        ra = operand(a, cur, protected)
        rb = operand(b, cur, protected | {ra})
        dest = None
        for u, r in ((a, ra), (b, rb)):
            if (u in dag and r not in protected
                    and not [i for i in uses[u] if i > cur]):
                dest = r
                if reg_of.get(u) == r:
                    del reg_of[u]
                break
        if dest is None:
            dest = alloc(protected | {ra, rb}, cur)
        prog.append([op, ra, rb, dest])
        reg_of[v] = dest; val_of[dest] = v
        return dest

    for idx, v in enumerate(order):
        if v not in reg_of:
            emit(v, idx)
    return prog


def schedule_best(starts, targets, limit, dag, programs):
    best = None
    trials = [("dfs", "cheap", 8), ("pos", "cheap", 8),
              ("level", "cheap", 8), ("dfs", "far", 0)]
    trials += [(("dfsrand", s), "cheap", 8) for s in range(120)]
    trials += [(("dfsrand", s), "far", 8) for s in range(40)]
    trials += [(("rand", s), "cheap", 8) for s in range(40)]
    for strategy, evict, pin in trials:
        try:
            prog = _schedule2(starts, targets, limit, dag, programs,
                              strategy=strategy, evict=evict, pin=pin)
            prog = dead_code_elim(starts, targets, prog)
            n = verify(starts, targets, limit, prog)
        except Exception:
            continue
        if best is None or n < best[1]:
            best = (prog, n)
            if n <= len(dag) + (0 if 1 in set(starts) else 1):
                break
    return best


def merge_enriched(starts, targets, limit, programs,
                   time_limit=CP_TIME):
    extra = enrich(starts, targets, limit, programs)
    if HAVE_CP:
        dag = extract_dag_cp(starts, targets, limit, programs, extra,
                             time_limit=time_limit)
    else:
        dag = v6.extract_dag(starts, targets, limit, programs, extra,
                             time_limit=30.0)
    if dag is None:
        return None
    return schedule_best(starts, targets, limit, dag, programs)


def merge_plain(starts, targets, limit, programs):
    if HAVE_CP:
        dag = extract_dag_cp(starts, targets, limit, programs, {},
                             time_limit=CP_TIME)
        if dag is None:
            return None
        return schedule_best(starts, targets, limit, dag, programs)
    return v5.merge_programs(starts, targets, limit, programs)


CONFIGS = [
    dict(alpha=0.3, pcap=22, depth=2, noise=1.5, seed=3),
    dict(alpha=0.5, pcap=24, depth=2, noise=2.5, seed=4),
    dict(alpha=0.3, pcap=26, depth=2, noise=1.5, seed=6),
    dict(alpha=0.15, pcap=24, depth=2, noise=3.0, seed=7),
    dict(alpha=0.3, pcap=24, depth=3, noise=1.0, seed=11),
    dict(alpha=0.0, pcap=20, depth=2, noise=2.0, seed=12),
    dict(alpha=0.6, pcap=28, depth=2, noise=2.0, seed=13),
    dict(alpha=0.3, pcap=24, depth=2, noise=4.0, seed=14),
]


def solve_one(args):
    pid, starts, targets, limit, prior = args
    programs = []
    best_prog, best_n = None, None
    if prior is not None:
        try:
            n = verify(starts, targets, limit, prior)
            programs.append(prior)
            best_prog, best_n = prior, n
        except Exception:
            pass
    for kw in CONFIGS:
        try:
            # per-config timeout: a few puzzles make a config explode
            signal.signal(signal.SIGALRM,
                          lambda *a: (_ for _ in ()).throw(TimeoutError()))
            signal.setitimer(signal.ITIMER_REAL, 180)
            try:
                prog = Solver5(starts, targets, limit, **kw).solve()
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            prog = dead_code_elim(starts, targets, prog)
            n = verify(starts, targets, limit, prog)
        except Exception:
            continue
        programs.append(prog)
        if best_n is None or n < best_n:
            best_prog, best_n = prog, n
    assert best_prog is not None, pid
    # plain merge over prior + two shortest config traces only
    ranked = sorted(programs, key=len)
    plain = merge_plain(starts, targets, limit, ranked[:3])
    if plain is not None and plain[1] < best_n:
        best_prog, best_n = plain
    # enrich individual traces separately (all-traces pool makes the
    # extraction intractable); prior, plain-merged and best config
    seeds = []
    for p in [prior, best_prog, ranked[0] if ranked else None]:
        if p is not None and all(p is not q for q in seeds):
            seeds.append(p)
    for seed_prog in seeds:
        merged = merge_enriched(starts, targets, limit, [seed_prog])
        if merged is not None and merged[1] < best_n:
            best_prog, best_n = merged
    # iterate enrichment on the current best to a fixed point
    for _ in range(MAX_ROUNDS):
        merged = merge_enriched(starts, targets, limit, [best_prog])
        if merged is None or merged[1] >= best_n:
            break
        best_prog, best_n = merged
    return pid, best_prog, best_n


def run(puzzles_csv, out_csv=None, prior_csv=None, procs=4):
    rows = list(csv.DictReader(open(puzzles_csv)))
    prior = {}
    if prior_csv and os.path.exists(prior_csv):
        prior = {r["id"]: json.loads(r["program"])
                 for r in csv.DictReader(open(prior_csv))}
    jobs = [(r["id"], json.loads(r["starting_values"]),
             json.loads(r["targets"]), int(r["value_limit"]),
             prior.get(r["id"])) for r in rows]
    results = {}
    ckpt = (out_csv + ".partial") if out_csv else None
    if ckpt and os.path.exists(ckpt):
        for r in csv.reader(open(ckpt)):
            if len(r) == 2:
                results[r[0]] = json.loads(r[1])
        print(f"resumed {len(results)} from checkpoint", flush=True)
    todo = [j for j in jobs if j[0] not in results]
    if procs > 1 and todo:
        with Pool(procs) as pool:
            for i, res in enumerate(pool.imap_unordered(solve_one, todo), 1):
                results[res[0]] = res[1]
                if ckpt:
                    with open(ckpt, "a", newline="") as f:
                        csv.writer(f).writerow(
                            [res[0], json.dumps(res[1],
                                                 separators=(",", ":"))])
                if i % 25 == 0 or i == len(todo):
                    print(f"done {i}/{len(todo)}", flush=True)
    else:
        for j in todo:
            res = solve_one(j)
            results[res[0]] = res[1]
    total, worst = 0, 0
    for pid, starts, targets, limit, _ in jobs:
        n = verify(starts, targets, limit, results[pid])
        total += n
        worst = max(worst, n)
    if out_csv:
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "program"])
            for pid, *_ in jobs:
                w.writerow([pid, json.dumps(results[pid],
                                             separators=(",", ":"))])
    print(f"puzzles={len(rows)} total_steps={total} "
          f"mean={total/len(rows):.1f} worst={worst} all_verified=True")
    return total


if __name__ == "__main__":
    run(sys.argv[1],
        sys.argv[2] if len(sys.argv) > 2 else None,
        sys.argv[3] if len(sys.argv) > 3 else None)
