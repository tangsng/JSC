# -*- coding: utf-8 -*-
"""
test_ckks.py -- correctness tests of ckks_core.py against exact references.

1. NTT vs. naive negacyclic multiplication (small N with a small prime, and the real N).
2. RNS rescale vs. exact Python big-integer division with rounding.
3. Encode/decode round trip; encrypt/decrypt; ct*pt; ct*ct (+relin); rescale after ct*ct.
4. Per-slot noise variance vs. the closed-form analytical model.
Run:  python3 test_ckks.py            (on the GPU server)
"""
import math
import sys
import time

import numpy as np
import torch

from ckks_core import CKKS, RNSContext, find_ntt_prime, sample_discrete_gaussian

PASS = True


def check(name, cond, info=""):
    global PASS
    PASS &= bool(cond)
    print(f"[{'OK ' if cond else 'FAIL'}] {name}  {info}", flush=True)


# ---------------------------------------------------------------- 1. NTT ----
def naive_negacyclic(a, b, q):
    """Exact negacyclic product in Z[x]/(x^n+1) (q = 0 -> no modular reduction)."""
    n = len(a)
    c = [0] * n
    for i in range(n):
        if a[i] == 0:
            continue
        for j in range(n):
            if b[j] == 0:
                continue
            k = i + j
            if k >= n:
                c[k - n] -= a[i] * b[j]
            else:
                c[k] += a[i] * b[j]
    if q:
        c = [x % q for x in c]
    return c


def test_ntt():
    for (N, nbits) in [(16, 20), (64, 20), (8192, 30)]:
        q = find_ntt_prime(nbits, N)
        ctx = RNSContext(N, [q], DEV)
        rng = np.random.default_rng(1)
        a = rng.integers(0, q, N, dtype=np.int64) % 1000
        b = rng.integers(0, q, N, dtype=np.int64) % 1000
        ta = torch.as_tensor(a, device=DEV)[None, None, :]
        tb = torch.as_tensor(b, device=DEV)[None, None, :]
        got = ctx.intt(ctx.mul(ctx.ntt(ta), ctx.ntt(tb)))[0, 0].cpu().numpy()
        if N <= 64:
            ref = np.array(naive_negacyclic(a.tolist(), b.tolist(), q))
        else:
            # exact reference: c_i = sum_j a_j b_{(i-j) mod N} * sign(i-j); products < 2^20, sums < 2^33
            j = np.arange(N)
            conv = np.empty(N, dtype=np.int64)
            for i in range(N):
                k = (i - j) % N
                sgn = np.where(i - j >= 0, 1, -1)
                conv[i] = np.dot(a, b[k] * sgn)
            ref = conv % q
        check(f"NTT negacyclic product N={N}, q={q}", np.array_equal(got, ref))
    # multi-limb, batched: product in R_Q with Q = q0*q1*q2, checked limb by limb against exact big ints
    N, Bt = 16, 5
    primes = [find_ntt_prime(20, N, k) for k in range(3)]
    ctx = RNSContext(N, primes, DEV)
    rng = np.random.default_rng(3)
    a = rng.integers(0, 1000, (Bt, N), dtype=np.int64)
    b = rng.integers(0, 1000, (Bt, N), dtype=np.int64)
    ta = torch.as_tensor(np.stack([a % p for p in primes], 1), device=DEV)   # (B,L,N)
    tb = torch.as_tensor(np.stack([b % p for p in primes], 1), device=DEV)
    got = ctx.intt(ctx.mul(ctx.ntt(ta), ctx.ntt(tb))).cpu().numpy()
    ok = True
    for bi in range(Bt):
        ref_full = np.array(naive_negacyclic(a[bi].tolist(), b[bi].tolist(), 0), dtype=object)  # exact signed ints
        for li, p in enumerate(primes):
            ok &= np.array_equal(got[bi, li], ref_full % p)
    check("NTT negacyclic product, 3 limbs x batch 5", ok)


# ------------------------------------------------------------- 2. rescale ----
def test_rescale():
    N = 16
    primes = [find_ntt_prime(20, N, 0), find_ntt_prime(21, N, 1)]
    ctx = RNSContext(N, primes, DEV)
    Q = primes[0] * primes[1]
    rng = np.random.default_rng(2)
    a_int = rng.integers(0, Q, N, dtype=np.int64)
    residues = torch.as_tensor(np.stack([a_int % p for p in primes], 0), device=DEV)[None]
    got = ctx.intt(ctx.rescale(ctx.ntt(residues)))[0].cpu().numpy()
    ref_int = (a_int + primes[1] // 2) // primes[1]            # round-half-up division
    ref = np.stack([ref_int % p for p in primes[:-1]], 0)       # result lives in R_{Q/q1} (first prime only)
    check("RNS rescale == round(a/q) (exact)", np.array_equal(got, ref))


# ------------------------------------------------------------ 3/4. scheme ----
def per_slot_var(e):
    """e: (B,N/2) complex -> mean |e|^2 per slot (N/2,)"""
    return (e.real ** 2 + e.imag ** 2).mean(0).cpu().numpy()


def test_scheme(N=8192, seed=0):
    primes = [find_ntt_prime(30, N, k) for k in range(3)]
    ck = CKKS(N, primes, sigma=3.2, h=64, device=DEV, seed=seed)
    ck.keygen()
    B = 128
    n = N // 2
    gen = torch.Generator(device=DEV).manual_seed(seed + 1)
    D0 = 1 << 30
    z1 = (torch.rand((B, n), dtype=torch.float64, device=DEV, generator=gen) * 2 - 1)   # in (-1,1)
    z2 = (torch.rand((B, n), dtype=torch.float64, device=DEV, generator=gen) * 2 - 1)
    cvec = (torch.rand((1, n), dtype=torch.float64, device=DEV, generator=gen) * 2 - 1)
    pt1 = ck.encode(z1, D0, 1, 2)
    pt2 = ck.encode(z2, D0, 1, 2)
    ptc = ck.encode(cvec, D0, 1, 2)

    # --- encode/decode round trip: error = canonical embedding of the +-0.5 coefficient rounding,
    #     variance N/12 per slot -> max over B*N/2 slots is about sqrt(N/12) * 4.5 ~ 120
    dec_pt = ck.enc.slots_real(torch.as_tensor(pt1.M, device=DEV)) / D0
    enc_err = (dec_pt - z1).abs().max().item() * D0
    enc_var = ((dec_pt - z1) ** 2).mean().item() * D0 ** 2
    check("encode/decode round-trip error ~ sqrt(N/12)*4.5 (integer units)", enc_err < 9 * math.sqrt(N / 12.0),
          f"max err = {enc_err:.1f}, variance/N(1/12) = {enc_var / (N / 12.0):.3f}")

    # --- encrypt / decrypt
    ct1 = ck.encrypt(pt1)
    ct2 = ck.encrypt(pt2)
    dec = ck.decrypt(ct1)
    err = (dec - z1).abs().max().item() * D0
    check("encrypt/decrypt decodes to the message (err*Delta < 2^16)", err < (1 << 16), f"max err*Delta = {err:.1f}")

    v = N * 3.2 ** 2
    e1 = ck.invariant_noise(ct1)
    V1 = per_slot_var(e1)
    ratio = V1.mean() / v
    check("fresh noise variance == N*sigma^2 (pk encryption)", abs(ratio - 1) < 0.05, f"measured/predicted = {ratio:.4f}")
    # Gaussian tail: max |e| over all slots should be close to sqrt(V * 2 ln(#slots))
    maxe = e1.abs().max().item()
    print(f"       fresh: max|e| = {maxe:.0f}, 2^({math.log2(maxe):.2f});  theory max ~ {math.sqrt(v * 2 * math.log(B * n)):.0f}")

    # --- ct * pt
    ct1c = ck.multiply_plain(ct1, ptc)
    e1c = ck.invariant_noise(ct1c)
    V1c = per_slot_var(e1c)
    c_can = ck.enc.evaluate(torch.as_tensor(ptc.M / D0, device=DEV))[0]       # canonical embedding of the encoded plaintext c
    pred = (c_can.real ** 2 + c_can.imag ** 2).cpu().numpy() * D0 ** 2 * v
    ratio = V1c.mean() / pred.mean()
    check("ct*pt noise variance == Delta_c^2 |c|^2 N sigma^2", abs(ratio - 1) < 0.05, f"measured/predicted = {ratio:.4f}")

    # --- ct * ct + relin
    p12 = ck.multiply(ct1, ct2)
    e12 = ck.invariant_noise(p12)
    V12 = per_slot_var(e12)
    s_can = ck.enc.evaluate(ck.s_coeff_int.to(torch.float64)[None, :])[0]
    # relin error: v * sum_{limbs} sum_{digits} E[d^2];  first two digits: (2^{2w}-1)/12, last digit <= 2^8 range
    w = ck.w_digit
    e_last = (2 ** (2 * (31 - 2 * w))) / 12.0
    v_rel = v * 3 * (2 * ((1 << (2 * w)) - 1) / 12.0 + e_last)
    pred = (D0 ** 2) * ((z1 ** 2).mean(0).cpu().numpy() * v + (z2 ** 2).mean(0).cpu().numpy() * v) + v * v + v_rel
    ratio = V12.mean() / pred.mean()
    check("ct*ct (relin) noise variance == Delta^2(|z1|^2+|z2|^2) v + v^2 + v_relin",
          abs(ratio - 1) < 0.05, f"measured/predicted = {ratio:.4f}")
    dec12 = ck.decrypt(p12)
    err = (dec12 - z1 * z2).abs().max().item() * (D0 ** 2)
    check("ct*ct decodes to z1*z2", err < (1 << 50), f"max err*Delta^2 = {err:.3e} (2^{math.log2(err):.1f})")

    # --- rescale after ct*ct
    r12 = ck.rescale(p12)
    q_drop = primes[2]
    e_r = ck.invariant_noise(r12)
    V_r = per_slot_var(e_r)
    # rounding: (rho0 + rho1 s)/q,  E|sigma(rho)|^2 = q^2 N/12,  E|sigma(s)_k|^2 = |s_can_k|^2 (fixed secret)
    pred_r = (V12 + (q_drop ** 2) * (N / 12.0) * (1 + (s_can.real ** 2 + s_can.imag ** 2).cpu().numpy())) / q_drop ** 2
    ratio = V_r.mean() / pred_r.mean()
    check("rescale noise variance == (V* + N/12 (1+|sigma(s)|^2)) / q^2", abs(ratio - 1) < 0.05, f"measured/predicted = {ratio:.4f}")
    dec_r = ck.decrypt(r12)
    err = (dec_r - z1 * z2).abs().max().item() * r12.scale
    check("rescaled ct decodes to z1*z2 at the new scale", err < (1 << 20), f"max err*Delta' = {err:.1f}")

    # --- timing
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        _ = ck.multiply(ct1, ct2)
    torch.cuda.synchronize()
    t_mul = (time.time() - t0) / 10
    t0 = time.time()
    for _ in range(10):
        _ = ck.rescale(p12)
    torch.cuda.synchronize()
    t_res = (time.time() - t0) / 10
    print(f"       timing (B={B}, N={N}): ct*ct+relin {t_mul*1e3:.1f} ms/batch, rescale {t_res*1e3:.1f} ms/batch")


if __name__ == "__main__":
    DEV = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("device:", DEV, torch.cuda.get_device_name(0) if DEV.type == "cuda" else "")
    test_ntt()
    test_rescale()
    test_scheme()
    print("\nUNIT_TEST_RESULT:", "PASS" if PASS else "FAIL")
    sys.exit(0 if PASS else 1)
