#!/usr/bin/env python3
"""Kaggle Santa 2026 solver v3.

Improvements over v2 (323,697 steps on the 1000 scored puzzles):
  - sparse-multiplier search: t = q*M + r for every M with signed-digit
    weight <= 3 (top bit <= 31), shortlisted with numpy, instead of only
    M = 2^s +/- 1
  - recursive subvalue plans: q / r / hi / lo are built with their own
    optimised plan (split / sparse multiplier / start multiplier), not
    just signed-digit (NAF) form
  - a register cache keeps built targets and large subvalues alive;
    later targets reuse them via pool combinations, difference to any
    cached value, and ratio t = q*p + r against any cached value
  - per puzzle, the v2 program is also computed and the shorter wins,
    so v3 is never worse than v2 on any puzzle
Registers: starts + powers of two + 6 scratch + cache (rest), total <= 48.
"""
import csv, json, math, random, sys
from functools import lru_cache
from multiprocessing import Pool

import numpy as np

import solver_v2 as v2
from solver_v2 import naf, build_cost, verify


# ---------------------------------------------------------------- sparse Ms
def _sparse_ms(max_weight):
    vals = {}
    for a in range(4, 32):
        for b in range(0, a):
            for s in (1, -1):
                v = (1 << a) + s * (1 << b)
                if v > 1:
                    vals[v] = 1  # build cost = weight - 1
            if max_weight >= 3:
                for c in range(0, b):
                    for s1 in (1, -1):
                        for s2 in (1, -1):
                            v = (1 << a) + s1 * (1 << b) + s2 * (1 << c)
                            if v > 1:
                                vals.setdefault(v, 2)
    items = sorted(vals.items())
    return (np.array([k for k, _ in items], dtype=np.int64),
            np.array([c for _, c in items], dtype=np.int64))


MS_W2, MC_W2 = _sparse_ms(2)
MS_W3, MC_W3 = _sparse_ms(3)


def _sparse_ms_top():
    # weight<=3 plus structured weight-4: 2^a +/- 2^b +/- 2^c +/- 1
    vals = {int(v): int(c) for v, c in zip(MS_W3, MC_W3)}
    for a in range(5, 32):
        for b in range(2, a):
            for c in range(1, b):
                for s1 in (1, -1):
                    for s2 in (1, -1):
                        for s3 in (1, -1):
                            v = (1 << a) + s1 * (1 << b) + s2 * (1 << c) + s3
                            if v > 1:
                                vals.setdefault(v, 3)
    items = sorted(vals.items())
    return (np.array([k for k, _ in items], dtype=np.int64),
            np.array([c for _, c in items], dtype=np.int64))


MS_TOP, MC_TOP = _sparse_ms_top()


def _naf_w_arr(x):
    x = np.abs(x.copy())
    w = np.zeros(x.shape, dtype=np.int64)
    bits = int(x.max()).bit_length() + 1 if x.size else 0
    for _ in range(bits):
        odd = x & 1
        w += odd
        x = (x >> 1) + (odd & ((x >> 1) & 1))
    return w


def naf_w(v):
    w = 0
    while v:
        if v & 1:
            w += 1
            v = (v + 1) // 2 if v & 3 == 3 else (v - 1) // 2
        else:
            v //= 2
    return w


@lru_cache(maxsize=None)
def approx_cost(v):
    """Pool-independent rough build cost, for shortlisting only."""
    if v <= 1:
        return 0
    if v.bit_length() <= 32:
        return max(1, naf_w(v) - 1)
    s = v.bit_length() // 2
    return approx_cost(v >> s) + 1 + approx_cost(v & ((1 << s) - 1)) + 1



def _is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _pollard(n, rng):
    if n % 2 == 0:
        return 2
    while True:
        x = rng.randrange(2, n)
        y, c, d = x, rng.randrange(1, n), 1
        while d == 1:
            x = (x * x + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            d = math.gcd(abs(x - y), n)
        if d != n:
            return d


def factorize(n):
    """Prime factors of n (with multiplicity), Pollard rho."""
    out = []
    rng = random.Random(12345)

    def rec(m):
        if m == 1:
            return
        for p in range(2, 1000):
            if p * p > m:
                break
            while m % p == 0:
                out.append(p)
                m //= p
        if m == 1:
            return
        if _is_prime(m):
            out.append(m)
            return
        d = _pollard(m, rng)
        rec(d)
        rec(m // d)

    rec(n)
    return out


class Solver3:
    def __init__(self, starts, targets, limit, scratch_n=4, order='greedy',
                 mult_k=12, sub_mult_k=8, diff_k=6, ratio_k=6, use_factor=True):
        self.scratch_n, self.order = scratch_n, order
        self.mult_k, self.sub_mult_k = mult_k, sub_mult_k
        self.diff_k, self.ratio_k, self.use_factor = diff_k, ratio_k, use_factor
        self.starts = list(starts)
        self.targets = sorted(set(targets))
        self.target_set = set(targets)
        self.limit = limit
        self.prog = []
        self.covered = set(v for v in starts if v in self.target_set)
        n = len(starts)
        self.P = 31
        while self.P > 0 and (1 << self.P) > limit:
            self.P -= 1
        # register layout: starts | powers | scratch(6) | cache(rest)
        self.pool = {}          # value -> register (kept alive)
        for i, v in enumerate(starts):
            self.pool.setdefault(v, i)
        self.pow_reg = {}
        nxt = n
        for k in range(self.P + 1):
            if (1 << k) in self.pool:
                self.pow_reg[k] = self.pool[1 << k]
            else:
                self.pow_reg[k] = nxt
                nxt += 1
        self.scratch = list(range(nxt, nxt + scratch_n))
        nxt += scratch_n
        assert nxt <= 48, "register overflow"
        self.cache_regs = list(range(nxt, 48))
        self.cache_lru = list(self.cache_regs)  # least recently used first
        self.cache_val = {}     # reg -> value
        self.protected = []     # regs that must not be evicted right now
        self.plan_memo = {}
        self.one = None

    # -- low level -----------------------------------------------------
    def emit(self, op, i, j, d, value):
        assert 0 < value <= self.limit, f"intermediate {value} over limit"
        self.prog.append([op, i, j, d])
        if value in self.target_set:
            self.covered.add(value)
        return d

    def setup(self):
        if 1 in self.pool:
            self.one = self.pool[1]
        else:
            r = self.pow_reg[0]
            self.emit("/", 0, 0, r, 1)
            self.one = r
            self.pool[1] = r
        for k in range(1, self.P + 1):
            if (1 << k) in self.pool:
                continue
            prev = self.pow_reg[k - 1]
            r = self.pow_reg[k]
            self.emit("+", prev, prev, r, 1 << k)
            self.pool[1 << k] = r

    def build_naf(self, v, dest):
        digits = naf(v)
        assert digits[0][0] <= self.P, f"{v} too big for NAF build"
        if len(digits) == 1:
            k = digits[0][0]
            if self.pow_reg[k] != dest:
                self.emit("*", self.pow_reg[k], self.one, dest, v)
            return
        (k1, _), (k2, s2) = digits[0], digits[1]
        cur = (1 << k1) + s2 * (1 << k2)
        self.emit("+" if s2 > 0 else "-", self.pow_reg[k1], self.pow_reg[k2], dest, cur)
        for k, sign in digits[2:]:
            cur += sign * (1 << k)
            self.emit("+" if sign > 0 else "-", dest, self.pow_reg[k], dest, cur)
        assert cur == v

    def naf_ok(self, v):
        """NAF build of v stays within P and the value limit."""
        if v <= 0 or v > self.limit:
            return False
        digits = naf(v)
        if digits[0][0] > self.P:
            return False
        if len(digits) == 1:
            return True
        cur = (1 << digits[0][0]) + digits[1][1] * (1 << digits[1][0])
        if cur > self.limit or cur <= 0:
            return False
        for k, sign in digits[2:]:
            cur += sign * (1 << k)
            if cur > self.limit or cur <= 0:
                return False
        return True

    # -- planning --------------------------------------------------------
    def comp_cost(self, v, depth):
        """Cost to obtain v as an operand (0 if already in pool)."""
        if v == 0 or v in self.pool:
            return 0
        return self.plan(v, depth)[0]

    def mult_shortlist(self, v, ms, mc, k):
        lo = max(16, v >> 33)
        mask = (ms >= lo) & (ms < v) & (ms <= self.limit)
        if not np.any(mask):
            return []
        M = ms[mask]
        cm = mc[mask]
        q = (v + M // 2) // M
        prod = q * M
        r = v - prod
        ok = (q >= 1) & (prod <= self.limit)
        if not np.any(ok):
            return []
        M, cm, q, r = M[ok], cm[ok], q[ok], r[ok]
        wq = _naf_w_arr(q)
        wr = _naf_w_arr(r)
        cq = np.where(q <= 1, 0, np.maximum(1, wq - 1))
        cr = np.where(r == 0, 0, np.maximum(1, wr - 1) + 1)
        total = cm + cq + 1 + cr
        if len(total) > k:
            idx = np.argpartition(total, k)[:k]
        else:
            idx = np.arange(len(total))
        idx = idx[np.argsort(total[idx])]
        return [(int(M[i]), int(q[i]), int(r[i])) for i in idx]

    def plan(self, v, depth):
        """(cost, node) to build v into a register. depth 1 or 2."""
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
            return approx_cost(u) if self.naf_ok(u) or u.bit_length() <= 32 else 10 ** 9

        # direct NAF
        if self.naf_ok(v):
            consider(build_cost(v), ("naf",))
        # splits
        split_cands = []
        for s in range(4, self.P + 1):
            hi, lo = v >> s, v & ((1 << s) - 1)
            if hi == 0:
                continue
            if (hi << s) <= self.limit:
                split_cands.append((approx_cost(hi) + 1 + (approx_cost(lo) + 1 if lo else 0),
                                    s, hi, lo, +1))
            if lo:
                hi2, lo2 = hi + 1, (1 << s) - lo
                if (hi2 << s) <= self.limit:
                    split_cands.append((approx_cost(hi2) + 1 + approx_cost(lo2) + 1,
                                        s, hi2, lo2, -1))
        split_cands.sort()
        for _, s, hi, lo, sign in split_cands[:3]:
            c = subcost(hi) + 1 + (subcost(lo) + 1 if lo else 0)
            consider(c, ("split", s, hi, lo, sign))
        # sparse multipliers
        if v.bit_length() >= (18 if depth >= 2 else 20):
            if depth >= 2:
                cands = self.mult_shortlist(v, MS_TOP, MC_TOP, self.mult_k)
            else:
                cands = self.mult_shortlist(v, MS_W2, MC_W2, self.sub_mult_k)
            for M, q, r in cands:
                cm = 0 if M in self.pool else max(1, naf_w(M) - 1)
                if not self.naf_ok(M):
                    continue
                c = cm + subcost(q) + 1 + (subcost(abs(r)) + 1 if r else 0)
                consider(c, ("mult", M, q, r))
        # starting-value multipliers (shortlist by approx cost first)
        start_cands = []
        for a in set(self.starts):
            if a <= 1:
                continue
            q = round(v / a)
            if q < 1:
                continue
            r = v - q * a
            if q * a > self.limit:
                continue
            start_cands.append((approx_cost(q) + 1 +
                                (approx_cost(abs(r)) + 1 if r else 0), a, q, r))
        start_cands.sort()
        for _, a, q, r in start_cands[:2]:
            c = subcost(q) + 1 + (subcost(abs(r)) + 1 if r else 0)
            consider(c, ("mult", a, q, r))
        assert best[1] is not None, f"no plan for {v}"
        self.plan_memo[key] = best
        return best

    # -- execution -------------------------------------------------------
    def alloc_cache(self):
        for reg in list(self.cache_lru):
            if reg in self.protected:
                continue
            self.cache_lru.remove(reg)
            self.cache_lru.append(reg)
            old = self.cache_val.pop(reg, None)
            if old is not None and self.pool.get(old) == reg:
                del self.pool[old]
            return reg
        return None

    def touch_cache(self, reg):
        if reg in self.cache_lru:
            self.cache_lru.remove(reg)
            self.cache_lru.append(reg)

    def free_scratch(self, dest):
        return [r for r in self.scratch if r != dest and r not in self.protected]

    def get_operand(self, v, dest, depth, keep=False):
        """Return a register holding v. dest is the parent destination."""
        if v in self.pool:
            reg = self.pool[v]
            self.touch_cache(reg)
            return reg
        if keep or v in self.target_set or v.bit_length() >= 14:
            reg = self.alloc_cache()
            if reg is not None and reg != dest:
                self.build_value(v, reg, depth)
                self.pool[v] = reg
                self.cache_val[reg] = v
                return reg
        temps = self.free_scratch(dest)
        assert temps, "no scratch register"
        reg = temps[0]
        self.build_value(v, reg, depth)
        return reg

    def build_value(self, v, dest, depth):
        if v in self.pool:
            reg = self.pool[v]
            if reg != dest:
                self.emit("*", reg, self.one, dest, v)
            return
        cost, node = self.plan(v, depth)
        self.execute_node(v, node, dest, depth)

    def execute_node(self, v, node, dest, depth):
        self.protected.append(dest)
        try:
            self._execute_node(v, node, dest, depth)
        finally:
            self.protected.remove(dest)

    def _execute_node(self, v, node, dest, depth):
        kind = node[0]
        sub = max(1, depth - 1)
        if kind == "copy":
            reg = self.pool[v]
            if reg != dest:
                self.emit("*", reg, self.one, dest, v)
        elif kind == "naf":
            self.build_naf(v, dest)
        elif kind == "split":
            _, s, hi, lo, sign = node
            hreg = self.get_operand(hi, dest, sub)
            self.emit("*", hreg, self.pow_reg[s], dest, hi << s)
            if lo:
                lreg = self.get_operand(lo, dest, sub)
                self.emit("+" if sign > 0 else "-", dest, lreg, dest, v)
        elif kind == "mult":
            _, M, q, r = node
            qreg = self.get_operand(q, dest, sub) if q > 1 else self.one
            self.protected.append(qreg)
            mreg = self.get_operand(M, dest, sub)
            self.protected.remove(qreg)
            self.emit("*", qreg, mreg, dest, q * M)
            if r:
                rreg = self.get_operand(abs(r), dest, sub)
                self.emit("+" if r > 0 else "-", dest, rreg, dest, v)
        elif kind == "diff":
            _, p, d, sign = node
            preg = self.pool[p]
            self.protected.append(preg)
            dreg = self.get_operand(d, dest, sub)
            self.protected.remove(preg)
            self.emit("+" if sign > 0 else "-", preg, dreg, dest, v)
        elif kind == "poolop":
            _, op, a, b = node
            self.emit(op, self.pool[a], self.pool[b], dest, v)
        else:
            raise AssertionError(kind)

    # -- per-target candidates -------------------------------------------
    def target_candidates(self, t):
        """Yield (cost, node) options for building target t."""
        # pool combinations (1 step)
        for a in list(self.pool):
            if t - a > 0 and t - a in self.pool:
                yield (1, ("poolop", "+", a, t - a))
            if a > t and a - t in self.pool:
                yield (1, ("poolop", "-", a, a - t))
            if a > 1 and t % a == 0 and t // a in self.pool:
                yield (1, ("poolop", "*", a, t // a))
        # generic plan
        yield self.plan(t, 2)
        # exact factorisation t = a * b (Pollard rho)
        if self.use_factor and t >= 10 ** 6:
            divs = {1}
            for p in factorize(t):
                divs |= {d * p for d in list(divs)}
                if len(divs) > 4096:
                    break
            pairs = sorted((approx_cost(d) + approx_cost(t // d) + 1, d)
                           for d in divs if 1 < d < t)
            for _, a in pairs[:3]:
                b = t // a
                c = self.comp_cost(a, 1) + self.comp_cost(b, 1) + 1
                yield (c, ("mult", a, b, 0))
        # difference / ratio against cached values (not powers of two)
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
            c = self.comp_cost(d, 1) + 1
            yield (c, ("diff", p, d, sign))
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

    def estimate(self, t):
        est = self.plan(t, 2)[0]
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
                t = min(remaining, key=lambda x: (self.estimate(x), x))
            elif self.order == "desc":
                t = remaining[-1]
            else:
                t = remaining[0]
            remaining.remove(t)
            best = min(self.target_candidates(t), key=lambda c: c[0])
            # protect pool registers referenced by the chosen node
            node = best[1]
            refs = [x for x in node[1:] if isinstance(x, int) and x in self.pool]
            self.protected.extend(self.pool[x] for x in refs)
            dest = self.alloc_cache()
            if dest is None:
                dest = self.free_scratch(-1)[0]
                self.execute_node(t, node, dest, 2)
            else:
                self.execute_node(t, node, dest, 2)
                self.pool[t] = dest
                self.cache_val[dest] = t
            for x in refs:
                if x in self.pool:
                    self.protected.remove(self.pool[x])
            assert t in self.covered, f"target {t} not covered"
        assert self.covered == self.target_set, "uncovered targets"
        assert len(self.prog) <= 4096
        return self.prog


def solve_one(args):
    pid, starts, targets, limit = args
    best_prog, best_n = None, None
    try:
        prog = Solver3(starts, targets, limit).solve()
        n = verify(starts, targets, limit, prog)
        best_prog, best_n = prog, n
    except Exception:
        best_prog, best_n = None, None
    prog2 = v2.Solver(starts, targets, limit).solve()
    n2 = verify(starts, targets, limit, prog2)
    if best_n is None or n2 < best_n:
        best_prog, best_n = prog2, n2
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
