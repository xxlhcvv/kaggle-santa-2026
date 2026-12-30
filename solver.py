#!/usr/bin/env python3
"""Kaggle Santa 2026 (Elf Calculator) baseline solver + verifier.

Baseline strategy (validity first, optimisation later):
  - make 1, then powers of two 2^0..2^31 in fixed registers
  - build any target t as hi*2^31 + lo, where hi/lo are sums of powers
    (one add per set bit), with shortcuts: already-in-pool, sum of two
    pool values, previous target + small-popcount difference.
Register budget: starts + 1 + 32 powers + scratch/acc/prev slots < 48.
"""
import csv, json, sys

SPLIT = 31  # hi = t >> 31, lo = t & (2^31 - 1)


class Puzzle:
    def __init__(self, starts, targets, limit):
        self.starts = starts
        self.targets = sorted(targets)
        self.limit = limit
        self.prog = []          # [op, i, j, d]
        self.reg = {}           # value -> register (pool we keep alive)
        self.next_free = len(starts)
        for i, v in enumerate(starts):
            self.reg.setdefault(v, i)
        self.covered = set(v for v in starts if v in set(targets))
        # scratch registers (values here are transient)
        self.scratch = self.alloc()
        self.acc = self.alloc()
        self.prev_reg = None
        self.prev_val = None

    def alloc(self):
        r = self.next_free
        self.next_free += 1
        assert r < 48, "register overflow"
        return r

    def emit(self, op, i, j, d, value):
        assert 0 < value <= self.limit, f"value {value} over limit"
        self.prog.append([op, i, j, d])
        if value in self.target_set:
            self.covered.add(value)
        return d

    def setup(self):
        self.target_set = set(self.targets)
        if 1 not in self.reg:
            r = self.alloc()
            self.emit("/", 0, 0, r, 1)
            self.reg[1] = r
        self.one = self.reg[1]
        # powers of two up to 2^31 (only as high as the biggest target needs)
        max_bit = max(self.targets).bit_length()
        self.split = min(SPLIT, max(1, max_bit // 2)) if max_bit > SPLIT else max(1, max_bit // 2)
        self.pow_reg = {0: self.one}
        top = self.top = max(self.split, max_bit - self.split - 1)
        for k in range(1, top + 1):
            if (1 << k) in self.reg:
                self.pow_reg[k] = self.reg[1 << k]
                continue
            r = self.alloc()
            prev = self.pow_reg[k - 1]
            self.emit("+", prev, prev, r, 1 << k)
            self.pow_reg[k] = r
            self.reg[1 << k] = r

    @staticmethod
    def naf(v):
        """Non-adjacent form digits: list of (bit, sign), highest first."""
        digits, k = [], 0
        while v:
            if v & 1:
                sign = 1 if (v & 3) == 1 else -1
                digits.append((k, sign))
                v -= sign
            v >>= 1
            k += 1
        return list(reversed(digits))

    def build_sum_of_powers(self, v, dest):
        """dest = v via signed powers of two (NAF). Returns dest."""
        digits = self.naf(v)
        assert digits and digits[0][1] == 1
        first = digits[0][0]
        if first > self.top:  # fall back to plain bits if power not built
            digits = [(k, 1) for k in range(v.bit_length()) if v >> k & 1][::-1]
            first = digits[0][0]
        self.emit("*", self.pow_reg[first], self.one, dest, 1 << first)
        cur = 1 << first
        for k, sign in digits[1:]:
            cur += sign * (1 << k)
            assert cur > 0
            self.emit("+" if sign > 0 else "-", dest, self.pow_reg[k], dest, cur)
        assert cur == v
        return dest

    def build(self, t):
        """Produce target t in self.acc (or note it is already covered)."""
        if t in self.covered and t in self.reg:
            self.prev_reg, self.prev_val = self.reg[t], t
            return
        # shortcut: sum of two pool values
        for a, ra in list(self.reg.items()):
            b = t - a
            if b > 0 and b in self.reg:
                self.emit("+", ra, self.reg[b], self.acc, t)
                self.prev_reg, self.prev_val = self.acc, t
                return
        # shortcut: previous target + difference with fewer set bits
        if self.prev_val is not None and 0 < t - self.prev_val:
            d = t - self.prev_val
            if d.bit_length() - 1 <= self.top and len(self.naf(d)) + 1 < len(self.naf(t)) + 2:
                self.build_sum_of_powers(d, self.scratch)
                self.emit("+", self.prev_reg, self.scratch, self.acc, t)
                self.prev_reg, self.prev_val = self.acc, t
                return
        hi, lo = t >> self.split, t & ((1 << self.split) - 1)
        if hi == 0:
            self.build_sum_of_powers(t, self.acc)
        else:
            self.build_sum_of_powers(hi, self.scratch)
            self.emit("*", self.scratch, self.pow_reg[self.split], self.acc, hi << self.split)
            if lo:
                self.build_sum_of_powers(lo, self.scratch)
                self.emit("+", self.acc, self.scratch, self.acc, t)
        self.prev_reg, self.prev_val = self.acc, t

    def solve(self):
        self.setup()
        for t in self.targets:
            if t not in self.covered:
                self.build(t)
            else:
                # covered at start; keep prev pointer sane if we hold it
                if t in self.reg:
                    self.prev_reg, self.prev_val = self.reg[t], t
        assert self.covered == set(self.targets), "uncovered targets"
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
        prog = Puzzle(starts, targets, limit).solve()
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
