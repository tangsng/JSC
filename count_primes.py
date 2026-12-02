# count_primes.py -- one-pass count of NTT primes per bit length for each ring dimension
import math
import sys
sys.path.insert(0, ".")
from ckks_core import is_prime

for N in (4096, 8192, 16384):
    step = 2 * N
    row = []
    for b in range(20, 31):
        lo, hi = 1 << (b - 1), 1 << b
        k = (lo + step - 1) // step
        cnt, first = 0, None
        while True:
            q = k * step + 1
            if q >= hi:
                break
            if is_prime(q):
                cnt += 1
                if first is None:
                    first = q
            k += 1
        row.append((b, cnt, round(math.log2(first), 2) if first else None))
    print(N, row, flush=True)
