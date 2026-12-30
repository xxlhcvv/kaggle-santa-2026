#!/usr/bin/env python3
"""Kaggle Santa 2026 solver v4.

On top of v3 (257,310 steps on the 1000 scored puzzles):
  - deeper recursive plans (depth 3) with wider candidate shortlists
  - pool meet-in-the-middle: cost-2 (a op b) op c and cost-3
    (a op b) op (c op d) constructions from values already in registers
  - near-factorisation t = a*b +/- r for sparse r (factor t -/+ r)
  - dead-code elimination post-pass
  - shared-intermediate lookahead (SharedSolver): wide candidate
    decompositions for all targets, subvalue reuse weights, discounted
    candidate scoring, value-aware cache eviction
  - several configurations per puzzle, shortest wins; the v3 default
    configuration is one of them, so v4 is never worse than v3
"""
import csv, json, math, random, sys
from collections import Counter, defaultdict

import numpy as np
from multiprocessing import Pool

import solver_v3 as v3
from solver_v2 import verify, build_cost
from solver_v3 import Solver3, approx_cost, factorize, naf_w


class Solver4(Solver3):
    def __init__(self, starts, targets, limit, depth=3, lookahead=0.0,
                 seed=0, noise=0.0, **kw):
        super().__init__(starts, targets, limit, **kw)
        self.depth = depth
        self.lookahead = lookahead
        self.rng = random.Random(seed)
        self.noise = noise
        self._s1 = None
        self._s1_snapshot = None

    _pop_table = np.array([bin(i).count("1") for i in range(256)],
                          dtype=np.int64)

    def mult_shortlist(self, v, ms, mc, k):
        cache = getattr(self, "_ms_cache", None)
        if cache is None:
            cache = self._ms_cache = {}
        key = (v, id(ms), k)
        if key in cache:
            return cache[key]
        lo = max(16, v >> 33)
        mask = (ms >= lo) & (ms < v) & (ms <= self.limit)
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
            return self._pop_table[(x ^ (x >> 1)).view(np.uint8)
                                   .reshape(-1, 8)].sum(axis=1) * 0.7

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

    # -- pool meet-in-the-middle -------------------------------------
    def s1_table(self):
        snap = frozenset(self.pool)
        if self._s1_snapshot == snap:
            return self._s1
        pool = list(self.pool)
        s1 = {}
        lim = self.limit
        for a in pool:
            for b in pool:
                s = a + b
                if s <= lim and s not in s1:
                    s1[s] = ("+", a, b)
                if a > b:
                    d = a - b
                    if d not in s1:
                        s1[d] = ("-", a, b)
                if a > 1 and b > 1:
                    p = a * b
                    if p <= lim and p not in s1:
                        s1[p] = ("*", a, b)
                if b > 1 and a % b == 0:
                    q = a // b
                    if q not in s1:
                        s1[q] = ("/", a, b)
        self._s1 = s1
        self._s1_snapshot = snap
        return s1

    def _inverse(self, t, c):
        """Yield (u, (op, side)) with u op c == t or c op u == t."""
        if t > c:
            yield (t - c, ("+", "uc"))
        yield (t + c, ("-", "uc"))
        if c > t:
            yield (c - t, ("-", "cu"))
        if c > 1 and t % c == 0:
            yield (t // c, ("*", "uc"))
        if t > 0 and c % t == 0:
            yield (c // t, ("/", "cu"))
        if t * c <= self.limit:
            yield (t * c, ("/", "uc"))

    def pool_mitm_candidates(self, t):
        s1 = self.s1_table()
        for c in list(self.pool):
            for u, node in self._inverse(t, c):
                if u in s1 and u not in self.pool:
                    yield (2, ("mitm2", s1[u], node, c, u))
        for u, (op1, a, b) in s1.items():
            if u in self.pool:
                continue
            for w, (op, side) in self._inverse(t, u):
                if w in s1 and w not in self.pool and w != u:
                    # _inverse treats w as first operand; flip for emit
                    flipped = (op, "cu" if side == "uc" else "uc")
                    yield (3, ("mitm3", (op1, a, b), s1[w], flipped, u, w))
                    return

    # -- near factorisation -------------------------------------------
    def near_factor_candidates(self, t):
        if t < 10 ** 8:
            return
        rs = set()
        for k in range(0, 23):
            rs.add(1 << k)
            for j in range(0, k):
                rs.add((1 << k) + (1 << j))
                rs.add((1 << k) - (1 << j))
        scored = []
        for r in rs:
            if r >= t:
                continue
            for sgn in (1, -1):
                m = t - sgn * r
                if m <= 1:
                    continue
                mm, small = m, 1
                for p in range(2, 200):
                    while mm % p == 0:
                        mm //= p
                        small *= p
                if small > 1 and mm > 1:
                    a, b = (small, mm) if small < mm else (mm, small)
                    est = approx_cost(a) + approx_cost(b) + approx_cost(r) + 2
                    scored.append((est, a, b, sgn * r))
        scored.sort()
        seen = set()
        for _, a, b, r in scored[:6]:
            if (a, b, r) in seen:
                continue
            seen.add((a, b, r))
            c = (self.comp_cost(a, 1) + self.comp_cost(b, 1) + 1
                 + self.comp_cost(abs(r), 1) + 1)
            yield (c, ("nearfac", a, b, r))

    def target_candidates(self, t):
        for a in list(self.pool):
            if t - a > 0 and t - a in self.pool:
                yield (1, ("poolop", "+", a, t - a))
            if a > t and a - t in self.pool:
                yield (1, ("poolop", "-", a, a - t))
            if a > 1 and t % a == 0 and t // a in self.pool:
                yield (1, ("poolop", "*", a, t // a))
        yield from self.pool_mitm_candidates(t)
        try:
            yield self.plan(t, self.depth)
        except Exception:
            pass
        if self.use_factor and t >= 10 ** 6:
            divs = {1}
            for p in factorize(t):
                divs |= {d * p for d in list(divs)}
                if len(divs) > 4096:
                    break
            pairs = sorted((approx_cost(d) + approx_cost(t // d) + 1, d)
                           for d in divs if 1 < d < t)
            for _, a in pairs[:4]:
                b = t // a
                c = self.comp_cost(a, 1) + self.comp_cost(b, 1) + 1
                yield (c, ("mult", a, b, 0))
        yield from self.near_factor_candidates(t)
        pool_vals = [a for a in self.pool
                     if a > 1 and (a & (a - 1)) != 0]
        diff_cands, ratio_cands = [], []
        for p in pool_vals:
            d = abs(t - p)
            if d:
                diff_cands.append((approx_cost(d) + 1, p, d, 1 if t > p else -1))
            q = round(t / p)
            for qq in {q - 1, q, q + 1}:
                if qq >= 2 and qq * p <= self.limit:
                    r = t - qq * p
                    ratio_cands.append((approx_cost(qq) + 1 +
                                        (approx_cost(abs(r)) + 1 if r else 0),
                                        p, qq, r))
        diff_cands.sort()
        for _, p, d, sign in diff_cands[:self.diff_k]:
            yield (self.comp_cost(d, 1) + 1, ("diff", p, d, sign))
        ratio_cands.sort()
        seen = set()
        for _, p, q, r in ratio_cands:
            if (p, q) in seen:
                continue
            seen.add((p, q))
            if len(seen) > self.ratio_k:
                break
            c = self.comp_cost(q, 1) + 1 + (self.comp_cost(abs(r), 1) + 1 if r else 0)
            yield (c, ("mult", p, q, r))

    def _execute_node(self, v, node, dest, depth):
        kind = node[0]
        sub = max(1, depth - 1)
        if kind == "mitm2":
            _, (op1, a, b), (op, side), c, u = node
            ureg = self.alloc_cache()
            if ureg is None or ureg == dest:
                ureg = self.free_scratch(dest)[0]
                self.emit(op1, self.pool[a], self.pool[b], ureg, u)
            else:
                self.emit(op1, self.pool[a], self.pool[b], ureg, u)
                self.pool[u] = ureg
                self.cache_val[ureg] = u
            self._emit_op(op, side, ureg, self.pool[c], dest, v)
        elif kind == "mitm3":
            _, (op1, a, b), (op2, c, d), (op, side), u, w = node
            ureg = self.free_scratch(dest)[0]
            self.emit(op1, self.pool[a], self.pool[b], ureg, u)
            self.protected.append(ureg)
            wreg = self.alloc_cache()
            if wreg is None or wreg == dest:
                wreg = [r for r in self.free_scratch(dest) if r != ureg][0]
                self.emit(op2, self.pool[c], self.pool[d], wreg, w)
            else:
                self.emit(op2, self.pool[c], self.pool[d], wreg, w)
                self.pool[w] = wreg
                self.cache_val[wreg] = w
            self.protected.remove(ureg)
            self._emit_op(op, side, ureg, wreg, dest, v)
        elif kind == "nearfac":
            _, a, b, r = node
            areg = self.get_operand(a, dest, sub)
            self.protected.append(areg)
            breg = self.get_operand(b, dest, sub)
            self.protected.remove(areg)
            self.emit("*", areg, breg, dest, a * b)
            rreg = self.get_operand(abs(r), dest, sub)
            self.emit("+" if r > 0 else "-", dest, rreg, dest, v)
        else:
            super()._execute_node(v, node, dest, depth)

    def _emit_op(self, op, side, ureg, creg, dest, v):
        if side == "uc":
            self.emit(op, ureg, creg, dest, v)
        else:
            self.emit(op, creg, ureg, dest, v)

    def estimate(self, t):
        try:
            est = self.plan(t, min(2, self.depth))[0]
        except Exception:
            est = approx_cost(t)
        for p in self.pool:
            if p <= 1 or (p & (p - 1)) == 0:
                continue
            d = abs(t - p)
            if d:
                est = min(est, approx_cost(d) + 1)
            q = round(t / p)
            if q >= 2 and q * p <= self.limit:
                r = t - q * p
                est = min(est, approx_cost(q) + 1 +
                          (approx_cost(abs(r)) + 1 if r else 0))
        return est

    def solve(self):
        self.setup()
        remaining = [t for t in self.targets if t not in self.covered]
        while remaining:
            remaining = [t for t in remaining if t not in self.covered]
            if not remaining:
                break
            if self.order == "greedy":
                if self.noise:
                    t = min(remaining, key=lambda x: self.estimate(x)
                            + self.rng.uniform(0, self.noise))
                else:
                    t = min(remaining, key=lambda x: (self.estimate(x), x))
            elif self.order == "desc":
                t = remaining[-1]
            else:
                t = remaining[0]
            remaining.remove(t)
            cands = list(self.target_candidates(t))
            if self.noise:
                best = min(cands, key=lambda c: c[0]
                           + self.rng.uniform(0, self.noise))
            else:
                best = min(cands, key=lambda c: c[0])
            node = best[1]
            refs = []

            def collect(o):
                if isinstance(o, int) and o in self.pool:
                    refs.append(o)
                elif isinstance(o, (tuple, list)):
                    for y in o:
                        collect(y)
            collect(node)
            ref_regs = [self.pool[x] for x in set(refs)]
            self.protected.extend(ref_regs)
            dest = self.alloc_cache()
            if dest is None:
                dest = self.free_scratch(-1)[0]
                self.execute_node(t, node, dest, self.depth)
            else:
                self.execute_node(t, node, dest, self.depth)
                self.pool[t] = dest
                self.cache_val[dest] = t
            for reg in ref_regs:
                if reg in self.protected:
                    self.protected.remove(reg)
            assert t in self.covered, f"target {t} not covered"
        assert self.covered == self.target_set, "uncovered targets"
        assert len(self.prog) <= 4096
        return self.prog


DELTA = 3
SAVE_CAP = 12


def node_subvalues(node):
    """[(value, role)] that executing node would build as operands."""
    kind = node[0]
    if kind == "split":
        _, s, hi, lo, sign = node
        out = [(hi, "hi")]
        if lo:
            out.append((lo, "lo"))
        return out
    if kind == "mult":
        _, M, q, r = node
        out = [(M, "M")]
        if q > 1:
            out.append((q, "q"))
        if r:
            out.append((abs(r), "r"))
        return out
    if kind == "diff":
        return [(node[2], "d")]
    if kind == "nearfac":
        _, a, b, r = node
        return [(a, "a"), (b, "b"), (abs(r), "r")]
    if kind == "poolop":
        return []          # operands already in pool
    if kind in ("mitm2", "mitm3"):
        return []          # operands already in pool
    return []              # naf / copy


class SharedSolver(Solver4):
    def __init__(self, starts, targets, limit, alpha=0.5, prebuild_k=0,
                 value_evict=True, keep_shared=True, order_beta=0.0,
                 wide_k=24, **kw):
        kw.setdefault("depth", 3)
        kw.setdefault("mult_k", 24)
        kw.setdefault("sub_mult_k", 12)
        kw.setdefault("diff_k", 10)
        kw.setdefault("ratio_k", 10)
        super().__init__(starts, targets, limit, **kw)
        self.alpha = alpha
        self.prebuild_k = prebuild_k
        self.value_evict = value_evict
        self.keep_shared = keep_shared
        self.order_beta = order_beta
        self.wide_k = wide_k
        self.sub_weight = {}     # target -> {subvalue: weight}
        self.remaining_set = set()
        self.stats = Counter()
        self.role_df = Counter()       # role -> # (target,subvalue) pairs shared
        self.df_hist = Counter()
        self.shared_examples = []

    # -- candidate enumeration -----------------------------------------
    def comp(self, u):
        if u <= 1 or u in self.pool:
            return 0
        return self.plan(u, 1)[0]

    def node_cost(self, t, node):
        kind = node[0]
        if kind == "naf":
            return build_cost(t)
        if kind == "split":
            _, s, hi, lo, sign = node
            return self.comp(hi) + 1 + (self.comp(lo) + 1 if lo else 0)
        if kind == "mult":
            _, M, q, r = node
            if q * M > self.limit:
                return None
            return (self.comp(M) + (self.comp(q) if q > 1 else 0) + 1
                    + (self.comp(abs(r)) + 1 if r else 0))
        if kind == "diff":
            return self.comp(node[2]) + 1
        if kind == "nearfac":
            _, a, b, r = node
            if a * b > self.limit:
                return None
            return self.comp(a) + self.comp(b) + 1 + self.comp(abs(r)) + 1
        return None  # poolop/mitm cost supplied by caller

    def wide_candidates(self, t):
        """Pool-independent-ish candidate decompositions for target t."""
        cache = getattr(self, "_wide_cache", None)
        if cache is None:
            cache = self._wide_cache = {}
        if t in cache:
            return cache[t]
        out = {}

        def add(node):
            c = self.node_cost(t, node)
            if c is not None and (node not in out or c < out[node]):
                out[node] = c

        if self.naf_ok(t):
            add(("naf",))
        # all splits
        for s in range(4, self.P + 1):
            hi, lo = t >> s, t & ((1 << s) - 1)
            if hi == 0:
                continue
            if (hi << s) <= self.limit:
                add(("split", s, hi, lo, +1))
            if lo:
                hi2, lo2 = hi + 1, (1 << s) - lo
                if (hi2 << s) <= self.limit:
                    add(("split", s, hi2, lo2, -1))
        # sparse multipliers (wide shortlist)
        if t.bit_length() >= 18:
            for M, q, r in self.mult_shortlist(t, v3.MS_TOP, v3.MC_TOP,
                                               self.wide_k):
                if self.naf_ok(M):
                    add(("mult", M, q, r))
        # start-value multipliers
        for a in set(self.starts):
            if a <= 1:
                continue
            q = round(t / a)
            if q >= 1 and q * a <= self.limit:
                add(("mult", a, q, t - q * a))
        # exact factor pairs
        if self.use_factor and t >= 10 ** 6:
            divs = {1}
            for p in factorize(t):
                divs |= {d * p for d in list(divs)}
                if len(divs) > 4096:
                    break
            pairs = sorted((approx_cost(d) + approx_cost(t // d) + 1, d)
                           for d in divs if 1 < d < t)
            for _, a in pairs[:4]:
                add(("mult", a, t // a, 0))
        # near factorisation (reuse Solver4 generator, cost recomputed)
        for c, node in self.near_factor_candidates(t):
            add(node)
        result = [(c, node) for node, c in out.items()]
        cache[t] = result
        return result

    def expanded_subs(self, node):
        cache = getattr(self, "_expanded_cache", None)
        if cache is None:
            cache = self._expanded_cache = {}
        if node in cache:
            return cache[node]
        result = self._expanded_subs(node)
        cache[node] = result
        return result

    def _expanded_subs(self, node):
        """Level-1 subvalues + level-2 via plan(u,1); {value: role}."""
        subs = {}
        for val, role in node_subvalues(node):
            if val > 1 and (val & (val - 1)) != 0:
                subs.setdefault(val, role)
        for val in list(subs):
            if val in self.pool or val.bit_length() < 14:
                continue
            try:
                sub_node = self.plan(val, 1)[1]
            except Exception:
                continue
            for v2_, role2 in node_subvalues(sub_node):
                if v2_ > 1 and (v2_ & (v2_ - 1)) != 0:
                    subs.setdefault(v2_, role2 + "2")
        return subs

    # -- precomputation / statistics ------------------------------------
    def precompute(self, remaining):
        per_target = {}
        for t in remaining:
            cands = self.wide_candidates(t)
            if not cands:
                per_target[t] = {}
                continue
            best = min(c for c, _ in cands)
            weights = {}
            roles = {}
            for c, node in cands:
                if c > best + DELTA:
                    continue
                w = math.exp(-(c - best) / 3.0)
                for val, role in self.expanded_subs(node).items():
                    if val == t or approx_cost(val) < 3:
                        continue  # trivial subvalues recur but save ~nothing
                    if w > weights.get(val, 0.0):
                        weights[val] = w
                        roles[val] = role
            per_target[t] = weights
            self._roles = getattr(self, "_roles", {})
            self._roles[t] = roles
        self.sub_weight = per_target
        # statistics: document frequency across targets
        df = Counter()
        for t, weights in per_target.items():
            for val in weights:
                df[val] += 1
        self.df = df
        n = len(remaining)
        shared = {v: d for v, d in df.items() if d >= 2}
        self.stats["targets"] += n
        self.stats["distinct_subs"] += len(df)
        self.stats["shared_subs_df>=2"] += len(shared)
        self.stats["shared_subs_df>=3"] += sum(1 for d in df.values() if d >= 3)
        self.stats["sub_occurrences"] += sum(df.values())
        self.stats["shared_occurrences"] += sum(d for d in df.values() if d >= 2)
        # optimistic saving bound: each extra reuse saves approx_cost(v)
        self.stats["optimistic_saving"] += sum(
            (d - 1) * approx_cost(v) for v, d in shared.items())
        tgt_with_shared = sum(
            1 for t, w in per_target.items()
            if any(df[v] >= 2 for v in w))
        self.stats["targets_with_shared"] += tgt_with_shared
        for v, d in df.items():
            self.df_hist[min(d, 6)] += 1
            if d >= 2:
                for t, w in per_target.items():
                    if v in w:
                        self.role_df[self._roles[t][v]] += 1
        top = sorted(shared.items(),
                     key=lambda kv: -(kv[1] - 1) * approx_cost(kv[0]))[:5]
        self.shared_examples = [
            (d, v.bit_length(), approx_cost(v)) for v, d in top]

    def future_weights(self, exclude=None):
        key = (frozenset(self.remaining_set), exclude)
        cache = getattr(self, "_fw_cache", None)
        if cache is None:
            cache = self._fw_cache = {}
        if key in cache:
            return cache[key]
        W = defaultdict(float)
        for t in self.remaining_set:
            if t == exclude:
                continue
            for v, w in self.sub_weight.get(t, {}).items():
                W[v] += w
        cache[key] = W
        return W

    # -- cache policy -----------------------------------------------------
    def alloc_cache(self):
        if not self.value_evict:
            return super().alloc_cache()
        W = self.future_weights()
        best_reg, best_key = None, None
        for idx, reg in enumerate(self.cache_lru):  # LRU first
            if reg in self.protected:
                continue
            val = self.cache_val.get(reg)
            if val is None:
                key = (-1.0, idx)
            else:
                retention = min(W.get(val, 0.0), 2.0) * approx_cost(val)
                if val in self.target_set:
                    retention += 0.5   # diff/ratio base usefulness
                key = (retention, idx)
            if best_key is None or key < best_key:
                best_key, best_reg = key, reg
        if best_reg is None:
            return None
        self.cache_lru.remove(best_reg)
        self.cache_lru.append(best_reg)
        old = self.cache_val.pop(best_reg, None)
        if old is not None and self.pool.get(old) == best_reg:
            del self.pool[old]
        return best_reg

    def get_operand(self, v, dest, depth, keep=False):
        if (self.keep_shared and not keep and v not in self.pool
                and approx_cost(v) >= 3):
            W = self.future_weights()
            if W.get(v, 0.0) >= 0.3:
                keep = True
        return super().get_operand(v, dest, depth, keep=keep)

    # -- scoring ------------------------------------------------------------
    def discounted(self, t, cands):
        if self.alpha == 0:
            cost, node = min(cands, key=lambda c: c[0])
            return cost, cost, node
        W = self.future_weights(exclude=t)
        best = None
        for cost, node in cands:
            bonus = 0.0
            for val in self.expanded_subs(node):
                if val in self.pool or val == t:
                    continue
                saving = min(approx_cost(val), SAVE_CAP)
                if saving < 2:
                    continue
                w = W.get(val, 0.0)
                if val in self.remaining_set:
                    # building it also covers that target outright
                    bonus += saving + min(approx_cost(val), SAVE_CAP)
                elif w > 0:
                    bonus += self.alpha * min(w, 2.0) * saving
            score = cost - bonus
            if best is None or score < best[0]:
                best = (score, cost, node)
        return best  # (score, cost, node)

    def solve(self):
        self.setup()
        remaining = [t for t in self.targets if t not in self.covered]
        self.remaining_set = set(remaining)
        self.precompute(remaining)
        if self.prebuild_k:
            W = self.future_weights()
            ranked = sorted(
                ((W[v] * approx_cost(v) - self.comp(v), v)
                 for v in W if v not in self.pool),
                reverse=True)
            built = 0
            for gain, v in ranked:
                if built >= self.prebuild_k or gain <= 0:
                    break
                if v in self.covered:
                    continue
                self.get_operand(v, -1, 2, keep=True)
                built += 1
            self.stats["prebuilt"] += built
        while remaining:
            remaining = [t for t in remaining if t not in self.covered]
            self.remaining_set = set(remaining)
            if not remaining:
                break
            if self.order_beta:
                W = self.future_weights()

                def key(x):
                    pot = sum(min(W.get(v, 0.0), 2.0)
                              * min(approx_cost(v), SAVE_CAP)
                              for v in self.sub_weight.get(x, {})
                              if v not in self.pool)
                    return (self.estimate(x) - self.order_beta * pot, x)
                t = min(remaining, key=key)
            else:
                t = min(remaining, key=lambda x: (self.estimate(x), x))
            remaining.remove(t)
            self.remaining_set = set(remaining)
            # candidate pool: Solver4's pool-aware candidates + wide ones
            cand_map = {}
            for cost, node in self.target_candidates(t):
                if node[0] == "nearfac" and node[1] * node[2] > self.limit:
                    continue
                if node[0] == "mult" and node[1] * node[2] > self.limit:
                    continue
                if node not in cand_map or cost < cand_map[node]:
                    cand_map[node] = cost
            for cost, node in self.wide_candidates(t):
                # wide costs are pool-stale; recompute against live pool
                c = self.node_cost(t, node)
                if c is not None and (node not in cand_map
                                      or c < cand_map[node]):
                    cand_map[node] = c
            cands = [(c, node) for node, c in cand_map.items()]
            score, cost, node = self.discounted(t, cands)
            refs = []

            def collect(o):
                if isinstance(o, int) and o in self.pool:
                    refs.append(o)
                elif isinstance(o, (tuple, list)):
                    for y in o:
                        collect(y)
            collect(node)
            ref_regs = [self.pool[x] for x in set(refs)]
            self.protected.extend(ref_regs)
            dest = self.alloc_cache()
            if dest is None:
                dest = self.free_scratch(-1)[0]
                self.execute_node(t, node, dest, self.depth)
            else:
                self.execute_node(t, node, dest, self.depth)
                self.pool[t] = dest
                self.cache_val[dest] = t
            for reg in ref_regs:
                if reg in self.protected:
                    self.protected.remove(reg)
            assert t in self.covered, f"target {t} not covered"
        assert self.covered == self.target_set, "uncovered targets"
        assert len(self.prog) <= 4096
        return self.prog



def dead_code_elim(starts, targets, prog):
    target_set = set(targets)
    prog = [list(p) for p in prog]
    while True:
        regs = [None] * 48
        for i, v in enumerate(starts):
            regs[i] = v
        covered = set(starts) & target_set
        first_hit = [False] * len(prog)
        for idx, (op, i, j, d) in enumerate(prog):
            a, b = regs[i], regs[j]
            v = {"+": a + b, "-": a - b, "*": a * b, "/": a // b}[op]
            if v in target_set and v not in covered:
                first_hit[idx] = True
                covered.add(v)
            regs[d] = v
        needed = [False] * 48
        keep = [True] * len(prog)
        for idx in range(len(prog) - 1, -1, -1):
            op, i, j, d = prog[idx]
            if not needed[d] and not first_hit[idx]:
                keep[idx] = False
            else:
                needed[d] = False
                needed[i] = True
                needed[j] = True
        if all(keep):
            return prog
        prog = [p for p, k in zip(prog, keep) if k]


CONFIGS = [
    (SharedSolver, dict(alpha=0.3, depth=2)),
    (Solver4, dict(depth=2, mult_k=60, sub_mult_k=24, diff_k=16,
                   ratio_k=16)),
    (Solver3, dict()),
]


def solve_one(args):
    pid, starts, targets, limit = args
    best_prog, best_n = None, None
    for cls, kw in CONFIGS:
        try:
            prog = cls(starts, targets, limit, **kw).solve()
            prog = dead_code_elim(starts, targets, prog)
            n = verify(starts, targets, limit, prog)
        except Exception:
            continue
        if best_n is None or n < best_n:
            best_prog, best_n = prog, n
    assert best_prog is not None, pid
    return pid, best_prog, best_n


def run(puzzles_csv, out_csv=None, procs=4):
    rows = list(csv.DictReader(open(puzzles_csv)))
    jobs = [(r["id"], json.loads(r["starting_values"]),
             json.loads(r["targets"]), int(r["value_limit"])) for r in rows]
    if procs > 1:
        with Pool(procs) as pool:
            results = pool.map(solve_one, jobs)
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
