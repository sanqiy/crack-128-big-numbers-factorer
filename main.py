"""Prime factorisation of up to 128 integers, 2 <= X <= 2**62 - 1.

Input (/input/<id>.in, or stdin when no input file is mounted):
    first integer N, then N integers.
Output (/output/<id>.out, or stdout):
    one line per integer: its prime factors with multiplicity, in
    non-decreasing order, separated by single spaces.

Pipeline per number: strip prime factors up to 1000 by trial division,
settle what remains with deterministic Miller-Rabin for 64-bit inputs
(built-in modular pow does the heavy lifting in C), take perfect
squares apart with isqrt, and split any other composite with Brent's
Pollard rho using batched gcd. Whole-number results are memoised, so
repeated inputs in the batch cost one dict lookup. Standard library
only; no network, no randomness -- the rho polynomials are tried in a
fixed order, so output is deterministic.
"""

import os
import sys
from math import gcd, isqrt


def _sieve(limit):
    """All primes <= limit, via a bytearray sieve of Eratosthenes."""
    flags = bytearray(b"\x01") * (limit + 1)
    flags[0:2] = b"\x00\x00"
    for p in range(2, isqrt(limit) + 1):
        if flags[p]:
            step = p
            start = p * p
            flags[start::step] = b"\x00" * ((limit - start) // step + 1)
    return [p for p in range(2, limit + 1) if flags[p]]


_SMALL_PRIMES = _sieve(1000)

# Product of every small prime. One C-level gcd against it tells whether
# trial division can find anything at all: for a large prime or a product
# of two large primes the gcd is 1 and all 168 divisions are skipped.
_PRIMORIAL = 1
for _p in _SMALL_PRIMES:
    _PRIMORIAL *= _p

# Testing these bases is exact for every n < 2**64.
_MR_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def _is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in _MR_BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _rho_factor(n):
    """A non-trivial factor of composite n (Brent's Pollard rho)."""
    if n % 2 == 0:
        return 2
    c = 1
    while True:
        y = 2
        span = 1
        product = 1
        g = 1
        anchor = y
        checkpoint = y
        while g == 1:
            anchor = y
            for _ in range(span):
                y = (y * y + c) % n
            done = 0
            while done < span and g == 1:
                checkpoint = y
                batch = min(64, span - done)
                for _ in range(batch):
                    y = (y * y + c) % n
                    product = (product * (anchor - y)) % n
                g = gcd(product, n)
                done += batch
            span <<= 1
        if g == n:
            # The batch overshot: replay it one step at a time.
            g = 1
            while g == 1:
                checkpoint = (checkpoint * checkpoint + c) % n
                g = gcd(anchor - checkpoint, n)
        if g != n:
            return g
        c += 1  # this polynomial cycled; try the next one


_memo = {}


def _factorise(n):
    """Sorted prime factors of n, with multiplicity."""
    cached = _memo.get(n)
    if cached is not None:
        return cached
    factors = []
    pending = [n]
    while pending:
        m = pending.pop()
        if m == 1:
            continue
        if gcd(m, _PRIMORIAL) > 1:
            for p in _SMALL_PRIMES:
                if p * p > m:
                    break
                while m % p == 0:
                    factors.append(p)
                    m //= p
        if m == 1:
            continue
        if _is_prime(m):
            factors.append(m)
            continue
        root = isqrt(m)
        if root * root == m:
            pending.append(root)
            pending.append(root)
            continue
        d = _rho_factor(m)
        pending.append(d)
        pending.append(m // d)
    factors.sort()
    _memo[n] = factors
    return factors


def solve(data):
    numbers = list(map(int, data.split()))
    if not numbers:
        return ""
    count = numbers[0]
    values = numbers[1 : 1 + count]
    if len(values) < count:  # tolerate a missing or short count
        values = numbers[1:] if len(numbers) > 1 else numbers
    lines = [
        " ".join(map(str, _factorise(x))) if x > 1 else "" for x in values
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def main():
    try:
        names = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
    except OSError:
        names = []
    if names:
        os.makedirs("/output", exist_ok=True)
        for name in names:
            with open("/input/" + name, "rb") as handle:
                result = solve(handle.read())
            with open("/output/" + name[:-3] + ".out", "w") as handle:
                handle.write(result)
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
