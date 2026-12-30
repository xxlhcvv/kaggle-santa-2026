#!/usr/bin/env python3
"""Kaggle Santa 2026 solver v2.

Improvements over v1 (baseline 85,543 steps on 200 practice puzzles):
  - build a value from its signed-digit (NAF) form starting with an op that
    combines the top two digits, instead of a copy (*1) first
  - per target, choose the cheapest representation among:
      direct NAF, split t = hi*2^s +/- lo over all s,
      t = q*(2^s +/- 1) + r, t = q*a + r for a starting value a,
      previous target + difference, exact factorisation t = a*b,
      sum/difference/product of two pool values
  - every candidate is rejected if any intermediate would exceed the
    puzzle's value limit
Registers: starts + acc/scratch/tmp + powers of two up to 2^P (P<=31,
shrunk if many starting values), always < 48.
"""
import csv, json, sys

MAX_P = 31


def _primes(n=10000):
    sieve = [True] * n
    out = []
    for i in range(2, n):
        if sieve[i]:
            out.append(i)
            for j in range(i * i, n, i):
                sieve[j] = False
    return out


PRIMES = _primes()


def naf(v):
    """Signed digits of v>0 as [(bit, sign)] highest first."""
    digits, k = [], 0
    while v:
        if v & 1:
            sign = 1 if (v & 3) == 1 else -1
            digits.append((k, sign))
            v -= sign
        v >>= 1
        k += 1
    return list(reversed(digits))


def build_cost(v):
    """Ops to build v into a register from powers of two (v fits in P bits)."""
    if v == 0:
        return 0
    return max(1, len(naf(v)) - 1)


class Solver:
    def __init__(self, starts, targets, limit):
        self.starts = starts
        self.targets = sorted(set(targets))
        self.target_set = set(targets)
        self.limit = limit
        self.prog = []
        self.covered = set(v for v in starts if v in self.target_set)
        n = len(starts)
        self.acc, self.scratch, self.tmp = n, n + 1, n + 2
        max_bit = max(self.targets).bit_length() if self.targets else 1
        # powers of two we can afford; need P >= ceil(max_bit/2) for splits
        budget = 48 - (n + 3)
        self.P = min(MAX_P, budget - 1, max_bit)
        self.P = max(self.P, min(max_bit, (max_bit + 1) // 2))
        while self.P > 0 and (1 << self.P) > limit:
            self.P -= 1
        assert n + 3 + self.P + 1 <= 48, "register overflow"
        self.pow_reg = {}
        self.pool = {}  # value -> register, kept alive
        for i, v in enumerate(starts):
            self.pool.setdefault(v, i)
        self.prev_val = None
        self.prev_reg = None

    # -- low level -----------------------------------------------------
    def emit(self, op, i, j, d, value):
        assert 0 < value <= self.limit, f"intermediate {value} over limit"
        self.prog.append([op, i, j, d])
        if value in self.target_set:
            self.covered.add(value)
        return d

    def setup(self):
        # 1 first (may already be a starting value)
        if 1 in self.pool:
            self.one = self.pool[1]
            self.pow_reg[0] = self.one
        else:
            r = len(self.starts) + 3
            self.emit("/", 0, 0, r, 1)
            self.one = r
            self.pow_reg[0] = r
            self.pool[1] = r
        base = len(self.starts) + 3
        for k in range(1, self.P + 1):
            if (1 << k) in self.pool:
                self.pow_reg[k] = self.pool[1 << k]
                continue
            r = base + k
            prev = self.pow_reg[k - 1]
            self.emit("+", prev, prev, r, 1 << k)
            self.pow_reg[k] = r
            self.pool[1 << k] = r

    def build_into(self, v, dest):
        """Build v (0 < v < 2^(P+1)) into dest from powers of two."""
        digits = naf(v)
        assert digits[-1][0] >= 0 and digits[0][0] <= self.P, f"{v} too big to build"
        if len(digits) == 1:
            k = digits[0][0]
            self.emit("*", self.pow_reg[k], self.one, dest, v)
            return
        (k1, _), (k2, s2) = digits[0], digits[1]
        cur = (1 << k1) + s2 * (1 << k2)
        self.emit("+" if s2 > 0 else "-", self.pow_reg[k1], self.pow_reg[k2], dest, cur)
        for k, sign in digits[2:]:
            cur += sign * (1 << k)
            self.emit("+" if sign > 0 else "-", dest, self.pow_reg[k], dest, cur)
        assert cur == v

    def buildable(self, v):
        return v > 0 and naf(v)[0][0] <= self.P

    def build_partials_ok(self, v):
        """True if building v via NAF never exceeds the limit."""
        digits = naf(v)
        if len(digits) == 1:
            return v <= self.limit
        cur = (1 << digits[0][0]) + digits[1][1] * (1 << digits[1][0])
        if cur > self.limit:
            return False
        for k, sign in digits[2:]:
            cur += sign * (1 << k)
            if cur > self.limit:
                return False
        return True

    # -- candidate representations --------------------------------------
    def candidates(self, t):
        """Yield (cost, kind, params) for building t into acc."""
        P, lim = self.P, self.limit
        # pool combinations
        for a, ra in self.pool.items():
            if t - a > 0 and t - a in self.pool:
                yield (1, "pool_add", (ra, self.pool[t - a]))
            if a > t and a - t in self.pool:
                yield (1, "pool_sub", (ra, self.pool[a - t]))
            if a > 1 and t % a == 0 and t // a in self.pool:
                yield (1, "pool_mul", (ra, self.pool[t // a]))
        # previous target + difference
        if self.prev_val is not None and 0 < t - self.prev_val:
            d = t - self.prev_val
            if self.buildable(d) and self.build_partials_ok(d):
                yield (build_cost(d) + 1, "prev_diff", (d,))
        # direct
        if self.buildable(t) and self.build_partials_ok(t):
            yield (build_cost(t), "direct", ())
        # splits t = hi*2^s + lo  /  (hi+1)*2^s - (2^s-lo)
        for s in range(4, P + 1):
            hi, lo = t >> s, t & ((1 << s) - 1)
            if hi == 0 or not self.buildable(hi):
                continue
            if self.build_partials_ok(hi) and (lo == 0 or (self.buildable(lo) and self.build_partials_ok(lo))):
                c = build_cost(hi) + 1 + (build_cost(lo) + 1 if lo else 0)
                yield (c, "split", (s, hi, lo, +1))
            if lo:
                hi2, lo2 = hi + 1, (1 << s) - lo
                if self.buildable(hi2) and self.buildable(lo2) and (hi2 << s) <= lim \
                        and self.build_partials_ok(hi2) and self.build_partials_ok(lo2):
                    c = build_cost(hi2) + 1 + build_cost(lo2) + 1
                    yield (c, "split", (s, hi2, lo2, -1))
        # multipliers M = 2^s +/- 1 built on the fly
        for s in range(6, P + 1):
            for delta in (-1, +1):
                M = (1 << s) + delta
                q = round(t / M)
                if q <= 0 or not self.buildable(q):
                    continue
                r = t - q * M
                if (r and not self.buildable(abs(r))) or q * M > lim:
                    continue
                if not self.build_partials_ok(q):
                    continue
                if r and not self.build_partials_ok(abs(r)):
                    continue
                c = 1 + build_cost(q) + 1 + (build_cost(abs(r)) + 1 if r else 0)
                yield (c, "mult", (s, delta, q, r))
        # starting-value multipliers t = q*a + r
        for a, ra in list(self.pool.items()):
            if a <= 1 or a.bit_length() > P + 1:
                continue
            q = round(t / a)
            if q <= 0 or not self.buildable(q):
                continue
            r = t - q * a
            if (r and not self.buildable(abs(r))) or q * a > lim:
                continue
            if not self.build_partials_ok(q):
                continue
            if r and not self.build_partials_ok(abs(r)):
                continue
            c = build_cost(q) + 1 + (build_cost(abs(r)) + 1 if r else 0)
            yield (c, "start_mult", (ra, a, q, r))
        # exact factorisation with a small factor
        for a in PRIMES:
            if a * a > t:
                break
            if t % a == 0:
                b = t // a
                if self.buildable(b) and self.buildable(a) \
                        and self.build_partials_ok(a) and self.build_partials_ok(b):
                    yield (build_cost(a) + build_cost(b) + 1, "factor", (a, b))
                break

    def execute(self, t, kind, params):
        acc, scr, tmp = self.acc, self.scratch, self.tmp
        if kind == "direct":
            self.build_into(t, acc)
        elif kind == "pool_add":
            self.emit("+", params[0], params[1], acc, t)
        elif kind == "pool_sub":
            self.emit("-", params[0], params[1], acc, t)
        elif kind == "pool_mul":
            self.emit("*", params[0], params[1], acc, t)
        elif kind == "prev_diff":
            self.build_into(params[0], scr)
            self.emit("+", self.prev_reg, scr, acc, t)
        elif kind == "split":
            s, hi, lo, sign = params
            self.build_into(hi, scr)
            self.emit("*", scr, self.pow_reg[s], acc, hi << s)
            if lo:
                self.build_into(lo, scr)
                self.emit("+" if sign > 0 else "-", acc, scr, acc, t)
        elif kind == "mult":
            s, delta, q, r = params
            M = (1 << s) + delta
            self.emit("+" if delta > 0 else "-", self.pow_reg[s], self.one, tmp, M)
            self.build_into(q, scr)
            self.emit("*", scr, tmp, acc, q * M)
            if r:
                self.build_into(abs(r), scr)
                self.emit("+" if r > 0 else "-", acc, scr, acc, t)
        elif kind == "start_mult":
            ra, a, q, r = params
            self.build_into(q, scr)
            self.emit("*", scr, ra, acc, q * a)
            if r:
                self.build_into(abs(r), scr)
                self.emit("+" if r > 0 else "-", acc, scr, acc, t)
        elif kind == "factor":
            a, b = params
            self.build_into(a, scr)
            self.build_into(b, tmp)
            self.emit("*", scr, tmp, acc, t)
        else:
            raise AssertionError(kind)
        self.prev_val, self.prev_reg = t, acc

    def solve(self):
        self.setup()
        for t in self.targets:
            if t in self.covered:
                if t in self.pool:
                    self.prev_val, self.prev_reg = t, self.pool[t]
                continue
            best = min(self.candidates(t), key=lambda c: c[0], default=None)
            assert best is not None, f"no candidate for {t}"
            self.execute(t, best[1], best[2])
        assert self.covered == self.target_set, "uncovered targets"
        assert len(self.prog) <= 4096
        return self.prog


def verify(starts, targets, limit, prog):
    regs = [None] * 48
    for i, v in enumerate(starts):
        regs[i] = v
    covered = set(v for v in starts if v in set(targets))
    for op, i, j, d in prog:
        a, b = regs[i], regs[j]
        assert a is not None and b is not None, "undefined source register"
        assert 0 <= d < 48
        if op == "+": v = a + b
        elif op == "-":
            assert a > b, "subtraction not positive"
            v = a - b
        elif op == "*": v = a * b
        elif op == "/":
            assert a % b == 0, "division not exact"
            v = a // b
        else:
            raise AssertionError(f"bad op {op}")
        assert 0 < v <= limit, "value out of range"
        regs[d] = v
        if v in set(targets):
            covered.add(v)
    assert covered == set(targets), f"missing {set(targets) - covered}"
    assert len(prog) <= 4096
    return len(prog)


def run(puzzles_csv, out_csv=None):
    rows = list(csv.DictReader(open(puzzles_csv)))
    total, worst = 0, 0
    out = []
    for r in rows:
        starts = json.loads(r["starting_values"])
        targets = json.loads(r["targets"])
        limit = int(r["value_limit"])
        prog = Solver(starts, targets, limit).solve()
        n = verify(starts, targets, limit, prog)
        total += n
        worst = max(worst, n)
        out.append((r["id"], json.dumps(prog, separators=(",", ":"))))
    if out_csv:
        with open(out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "program"])
            w.writerows(out)
    print(f"puzzles={len(rows)} total_steps={total} "
          f"mean={total/len(rows):.1f} worst={worst} all_verified=True")
    return total


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
