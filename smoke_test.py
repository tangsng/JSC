#!/usr/bin/env python3
"""Smoke test: verify that all tensor operators required by the CKKS RNS/NTT
implementation (int64 modular arithmetic, discrete sampling, complex128 FFT)
are available and numerically exact on the H100 GPU."""
import platform
import sys
import time

import torch

print("python :", sys.version.split()[0])
print("torch   :", torch.__version__)
print("cuda    :", torch.version.cuda)
print("device  :", torch.cuda.get_device_name(0))
print("host    :", platform.node())
print()

dev = torch.device("cuda:0")
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"[{'OK ' if cond else 'FAIL'}] {name}")


# 1. int64 modular arithmetic on GPU (exactness of add / sub / mul / remainder)
q = (1 << 30) - 35  # a 30-bit odd number, used only for exactness testing here
a = torch.randint(0, q, (10_000_000,), dtype=torch.int64, device=dev)
b = torch.randint(0, q, (10_000_000,), dtype=torch.int64, device=dev)
c = ((a + b) % q).cpu()
ref = ((a.cpu() + b.cpu()) % q)
check("int64 add + remainder exact", torch.equal(c, ref))
c = ((a * b) % q).cpu()
ref = ((a.cpu() * b.cpu()) % q)
check("int64 mul (30-bit operands) exact", torch.equal(c, ref))
c = ((a - b) % q).cpu()
ref = ((a.cpu() - b.cpu()) % q)
check("int64 sub with negative wrap (Python-style mod)", torch.equal(c, ref))

# 2. big-prime products: operands < 2^31 -> product < 2^62, still exact
p = (1 << 31) - 19
x = torch.randint(0, p, (1_000_000,), dtype=torch.int64, device=dev)
y = torch.randint(0, p, (1_000_000,), dtype=torch.int64, device=dev)
c = ((x * y) % p).cpu()
ref = ((x.cpu() * y.cpu()) % p)
check("int64 mul (31-bit operands) exact", torch.equal(c, ref))

# 3. in-place free reshaping / views on int64
v = torch.arange(64, dtype=torch.int64, device=dev).view(4, 2, 8)
check("int64 view/reshape", v.shape == (4, 2, 8))

# 4. complex128 FFT on GPU (needed for CKKS encoding / decoding)
z = torch.randn(256, dtype=torch.float64, device=dev)
zc = torch.complex(z, torch.zeros_like(z))
Z = torch.fft.fft(zc)
z2 = torch.fft.ifft(Z).real
check("complex128 fft/ifft roundtrip (err<1e-12)", (z2 - z).abs().max().item() < 1e-12)

# 5. sampling primitives
u = torch.rand(1000, dtype=torch.float64, device=dev)
check("float64 rand", u.min() >= 0 and u.max() < 1)
cum = torch.cumsum(torch.ones(41, dtype=torch.float64) / 41, 0)
idx = torch.searchsorted(cum.to(dev), u)
check("searchsorted on float64", idx.shape == (1000,))
perm = torch.rand(8192, device=dev).argsort()
check("argsort (for fixed-weight secret sampling)", perm.shape == (8192,))

# 6. throughput micro-benchmark of int64 NTT-like butterflies
N, L = 8192, 7
t = torch.randint(0, 1 << 30, (L, N), dtype=torch.int64, device=dev)
w = torch.randint(0, 1 << 30, (N,), dtype=torch.int64, device=dev)
torch.cuda.synchronize()
t0 = time.time()
for _ in range(200):
    t = ((t * w) % ((1 << 30) - 1))
torch.cuda.synchronize()
dt = time.time() - t0
print(f"       int64 mul+mod on (7x8192) x200 : {dt:.3f}s  ({200*L*N*2/dt/1e6:.1f} Mops/s)")

# 7. float64 throughput (for encoding FFTs)
a = torch.randn(4096, 8192, dtype=torch.float64, device=dev)
torch.cuda.synchronize()
t0 = time.time()
for _ in range(20):
    b = a @ a.T
torch.cuda.synchronize()
dt = time.time() - t0
print(f"       float64 matmul 4096x8192 x20 : {dt:.3f}s  ({20*2*4096*4096*8192/dt/1e12:.1f} TFLOP/s)")

print()
print("SMOKE_RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
