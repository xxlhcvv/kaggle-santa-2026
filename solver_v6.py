#!/usr/bin/env python3
"""Kaggle Santa 2026 solver v6.

On top of v5 (233,001 steps on the 1000 scored puzzles):
  - derivation-pool synthetic enrichment: from the pool of values seen
    in the traces, build the one-step pair closure (a+b, a-b, a*b,
    a/b).  Existing values gain alternative derivations from pool
    pairs, and new intermediate values w are introduced when a target
    is one operation away from w (t = w op a) and w itself is one
    operation away from pool values.  This is the controlled version
    of the enrichment that timed out in v5 exploration: caps on new
    values / derivations per value keep the ILP tractable.
  - ILP extraction with per-value level bounds (shortest derivation
    depth) and a time limit, taking the incumbent; the enriched pool
    is merged over the v5 program (reused as a trace, guaranteeing
    no regression) plus four new noisy depth-2 configurations for
    trace diversity.
  - a second enrichment round on the merged program.
  - checkpoint/resume via <out>.partial.

Usage: python3 solver_v6.py puzzles.csv submission_v6.csv [prior.csv]
prior.csv is the v5 submission for the same puzzles (optional but
recommended: guarantees v6 <= v5 per puzzle).
"""
import csv, json, os, sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

import solver_v5 as v5
from solver_v2 import verify
from solver_v4 import dead_code_elim
from solver_v5 import Solver5

ILP_TIME = 30.0
ILP_TIME2 = 15.0
CAP_NEW = 300
CAP_PER_VALUE = 6


def enrich(starts, targets, limit, programs,
           cap_per_value=CAP_PER_VALUE, cap_new=CAP_NEW):
    """Synthetic derivations from the trace value pool (see docstring)."""
    leaves, deriv, pos = v5._derivations(starts, programs)
    pool = set(leaves) | set(deriv)
    for ds in deriv.values():
        for op, a, b in ds:
            pool.add(a); pool.add(b)
    pool = sorted(v for v in pool if 0 < v <= limit)
    poolset = set(pool)
    closure = defaultdict(list)

    def cadd(v, d):
        if v <= 0 or v > limit or d[1] == v or d[2] == v:
            return
        if len(closure[v]) < 4 and d not in closure[v]:
            closure[v].append(d)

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
        for d in closure.get(v, ()):
            if d not in deriv[v] and len(extra[v]) < cap_per_value:
                extra[v].add(d)
    newvals = set()
    for t in targets:
        if t in leaves:
            continue
        for a in pool:
            if a <= 1:
                continue
            ws = [(t - a, ('+', a)), (t + a, ('-w', a)), (a - t, ('-a', a))]
            if t % a == 0 and t // a > 1:
                ws.append((t // a, ('*', a)))
            if a % t == 0 and a // t > 1:
                ws.append((a // t, ('/a', a)))
            if t * a <= limit:
                ws.append((t * a, ('/w', a)))
            for w, (kind, a) in ws:
                if w <= 1 or w > limit or w in poolset or w == t:
                    continue
                if w not in closure:
                    continue
                if w not in newvals and len(newvals) >= cap_new:
                    continue
                newvals.add(w)
                for d in closure[w][:2]:
                    extra[w].add(d)
                link = {'+': ('+', w, a), '-w': ('-', w, a),
                        '-a': ('-', a, w), '*': ('*', w, a),
                        '/w': ('/', w, a), '/a': ('/', a, w)}[kind]
                if len(extra[t]) < cap_per_value + 8:
                    extra[t].add(link)
    return extra


def extract_dag(starts, targets, limit, programs, extra,
                time_limit=ILP_TIME):
    """Minimum-DAG ILP over trace + synthetic derivations.

    Level variables prevent cycles; per-value level lower bounds come
    from the shortest derivation depth.  On time limit the incumbent
    is used if one exists."""
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix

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
    vindex = {v: i for i, v in enumerate(values)}
    edges = []
    for v in values:
        for (op, a, b) in deriv[v]:
            if (a in leaves or a in vindex) and (b in leaves or b in vindex):
                edges.append((v, op, a, b))
    nv, ne = len(values), len(edges)
    if not nv or not ne:
        return None
    maxlev = max(depth[v] for v in values) + 40
    nvar = nv + ne + nv
    c = np.zeros(nvar)
    c[:nv] = 1.0
    for ei, (v, op, a, b) in enumerate(edges):
        c[nv + ei] = 1e-4 * ((a not in leaves) + (b not in leaves))
    integrality = np.ones(nvar)
    integrality[nv + ne:] = 0
    lb = np.concatenate([np.zeros(nv + ne),
                         np.array([depth[v] for v in values], float)])
    ub = np.concatenate([np.ones(nv + ne), np.full(nv, float(maxlev))])
    edges_of = defaultdict(list)
    for ei, (v, op, a, b) in enumerate(edges):
        edges_of[v].append(ei)
    rows, lbs, ubs = [], [], []

    def add(co, l, u):
        rows.append(co); lbs.append(l); ubs.append(u)

    for v in values:
        co = {vindex[v]: -1.0}
        for ei in edges_of[v]:
            co[nv + ei] = 1.0
        add(co, 0.0, 0.0)
        if v in target_set:
            add({vindex[v]: 1.0}, 1.0, 1.0)
    M = maxlev + 1
    for ei, (v, op, a, b) in enumerate(edges):
        for u in (a, b):
            if u not in leaves:
                add({nv + ei: 1.0, vindex[u]: -1.0}, -np.inf, 0.0)
                add({nv + ne + vindex[v]: 1.0,
                     nv + ne + vindex[u]: -1.0,
                     nv + ei: float(M)}, -np.inf, float(M - 1))
    A = lil_matrix((len(rows), nvar))
    for ri, co in enumerate(rows):
        for ci, val in co.items():
            A[ri, ci] = val
    res = milp(c, integrality=integrality, bounds=Bounds(lb, ub),
               constraints=LinearConstraint(A.tocsr(), lbs, ubs),
               options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    if res.x is None:
        return None
    dag = {}
    for ei, (v, op, a, b) in enumerate(edges):
        if res.x[nv + ei] > 0.5:
            dag[v] = (op, a, b)
    if not target_set.issubset(set(dag) | leaves):
        return None
    return dag


def merge_enriched(starts, targets, limit, programs,
                   time_limit=ILP_TIME):
    extra = enrich(starts, targets, limit, programs)
    dag = extract_dag(starts, targets, limit, programs, extra,
                      time_limit=time_limit)
    if dag is None:
        return None
    best = None
    strategies = ["pos", "dfs", "level"] + \
        [("dfsrand", s) for s in range(12)] + \
        [("rand", s) for s in range(12)]
    for strategy in strategies:
        try:
            prog = v5._schedule(starts, targets, limit, dag, programs,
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
    dict(alpha=0.3, pcap=22, depth=2, noise=1.5, seed=3),
    dict(alpha=0.5, pcap=24, depth=2, noise=2.5, seed=4),
    dict(alpha=0.3, pcap=26, depth=2, noise=1.5, seed=6),
    dict(alpha=0.15, pcap=24, depth=2, noise=3.0, seed=7),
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
            prog = Solver5(starts, targets, limit, **kw).solve()
            prog = dead_code_elim(starts, targets, prog)
            n = verify(starts, targets, limit, prog)
        except Exception:
            continue
        programs.append(prog)
        if best_n is None or n < best_n:
            best_prog, best_n = prog, n
    assert best_prog is not None, pid
    # plain trace merge first (cheap), then enrichment on the single
    # best trace only: enriching over all traces makes the pool (and
    # ILP) too large for the incumbent to improve within the limit.
    plain = v5.merge_programs(starts, targets, limit, programs)
    if plain is not None and plain[1] < best_n:
        best_prog, best_n = plain
    merged = merge_enriched(starts, targets, limit, [best_prog],
                            time_limit=ILP_TIME)
    if merged is not None and merged[1] < best_n:
        best_prog, best_n = merged
        merged2 = merge_enriched(starts, targets, limit, [merged[0]],
                                 time_limit=ILP_TIME2)
        if merged2 is not None and merged2[1] < best_n:
            best_prog, best_n = merged2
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
    # final full verification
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
