# -*- coding: utf-8 -*-
"""
run_experiments.py -- all experiments of the paper, executed on one GPU.

  Exp 1  noise-model validation (measured vs analytical variance, several N)
  Exp 2  chain optimisation: max precision under budget / min bits for a target
         precision, DP vs uniform and greedy baselines (analytical model)
  Exp 3  GPU validation: run the optimised and the uniform chain through the real
         CKKS implementation and compare measured vs predicted precision per level
  Exp 4  precision-vs-budget sweep (analytical)
  Exp 5  GPU runtimes of the primitives

All numbers written to results/*.csv come from real executions; nothing is synthesised.
Usage:  python3 run_experiments.py [--quick]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from fractions import Fraction

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ckks_core import CKKS, find_ntt_prime  # noqa: E402
from noise_model import (CB, SchemeParams, SizeTable, Circuit, Chain, best_chain, min_bits_chain,  # noqa: E402
                         baseline_uniform, baseline_greedy, baseline_greedy_sc, baseline_seal, evaluate_chain)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RES, exist_ok=True)
# HomomorphicEncryption.org security standard (128-bit classical, sparse ternary secret h = 64):
# max log2(n*Q).  We use the conservative reading log2(Q) <= T(N) - log2(N).
TABLE_LOG2_NQ = {4096: 109, 8192: 218, 16384: 438}
CLASSES = (23, 26, 29)           # candidate prime classes (nominal bit lengths); >= 19 distinct NTT
                                # primes of each class exist for every N used (see count_primes.py)
IOTA = 2                        # integer-part headroom of the messages (|m| < 2)
DEV = torch.device("cuda:0")
LOG = []


def log(msg):
    print(msg, flush=True)
    LOG.append(msg)


def write_csv(name, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(RES, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    log(f"  wrote {name} ({len(rows)} rows)")


def budget_cb(N):
    return int(round(CB * (TABLE_LOG2_NQ[N] - math.log2(N))))


def size_table(N):
    return SizeTable.from_primes(CLASSES, [find_ntt_prime(b, N, 0) for b in CLASSES])


CLASSES_EXT = (23, 26, 29, 40, 60)   # analytical extension: includes the 40/60-bit library primes
CLASSES_SEAL = (40, 60)              # SEAL / OpenFHE default convention


def size_table_ext(N):
    return SizeTable.from_primes(CLASSES_EXT, [find_ntt_prime(b, N, 0) for b in CLASSES_EXT])


def size_table_seal(N):
    return SizeTable.from_primes(CLASSES_SEAL, [find_ntt_prime(b, N, 0) for b in CLASSES_SEAL])


class PrimeFactory:
    """Distinct NTT primes, counted per bit length."""

    def __init__(self, N):
        self.N, self.count = N, {}

    def get(self, bits):
        idx = self.count.get(bits, 0)
        self.count[bits] = idx + 1
        return find_ntt_prime(bits, self.N, idx)


def chain_primes(chain: Chain, N: int):
    """Prime chain for the implementation: tail limbs first, then the dropped primes in
    reverse dropping order (the last limb is dropped first)."""
    pf = PrimeFactory(N)
    return [pf.get(b) for b in chain.tail] + [pf.get(b) for b in reversed(chain.dropped)]


def chain_str(ch):
    if ch is None:
        return "None"
    return (f"S0={ch.S0_bits:.0f} dropped={ch.dropped} Sc={[s // CB for s in ch.const_scales]} "
            f"tail={ch.tail} bits={ch.total_bits:.2f} P={ch.final_precision:.2f}")


def cstats(e):
    """per-slot complex variance (N/2,) from a (B,N/2) complex noise"""
    return (e.real ** 2 + e.imag ** 2).mean(0).cpu().numpy()


def bootstrap_ci_batch(e, n_boot=400, seed=0):
    """Mean |e|^2 over all slots and ciphertexts, with a bootstrap over CIPHERTEXTS (the slots of one
    noise polynomial are not independent, so the ciphertext is the statistical unit)."""
    per_ct = (e.real ** 2 + e.imag ** 2).mean(1).cpu().numpy()          # (B,)
    return bootstrap_ci(per_ct, n_boot, seed)


def bootstrap_ci(per_slot, n_boot=400, seed=0):
    rng = np.random.default_rng(seed)
    m = per_slot.mean()
    boots = np.array([rng.choice(per_slot, size=per_slot.size, replace=True).mean() for _ in range(n_boot)])
    return float(m), float(m - np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5) - m)


# --------------------------------------------------------------------------- #
#  Exp 1 : noise model validation
# --------------------------------------------------------------------------- #
def exp1_noise_validation(B=256):
    log("\n=== Exp 1: noise-model validation ===")
    rows = []
    for N in (4096, 8192, 16384):
        prm = SchemeParams(N=N)
        primes = [find_ntt_prime(29, N, k) for k in range(4)]
        ck = CKKS(N, primes, sigma=prm.sigma, h=prm.h, device=DEV, seed=N)
        ck.keygen()
        gen = torch.Generator(device=DEV).manual_seed(N + 1)
        n = N // 2
        z1 = torch.rand((B, n), dtype=torch.float64, device=DEV, generator=gen) * 2 - 1
        z2 = torch.rand((B, n), dtype=torch.float64, device=DEV, generator=gen) * 2 - 1
        cvec = torch.rand((1, n), dtype=torch.float64, device=DEV, generator=gen) * 2 - 1
        D0 = 1 << 29
        pt1, pt2, ptc = ck.encode(z1, D0, 1, 3), ck.encode(z2, D0, 1, 3), ck.encode(cvec, D0, 1, 3)
        ct1, ct2, ct3 = ck.encrypt(pt1), ck.encrypt(pt2), ck.encrypt(pt1)
        v, venc = prm.v, prm.v_enc
        q_drop = primes[3]
        s_can = ck.enc.evaluate(ck.s_coeff_int.to(torch.float64)[None, :])[0].cpu().numpy()
        s2 = s_can.real ** 2 + s_can.imag ** 2

        def rec(tag, e, pred_per_slot):
            ps = cstats(e)
            m, lo, hi = bootstrap_ci(ps)
            pred = pred_per_slot.mean()
            mx = e.abs().max().item()
            pred_max = float(np.sqrt(pred) * math.sqrt(2 * math.log(e.shape[0] * e.shape[1])))
            rows.append(dict(N=N, operation=tag, trials=B, measured_var=m, ci_low=m - lo, ci_high=hi, predicted_var=pred,
                             ratio=m / pred, ci_ratio_low=(m - lo) / pred, ci_ratio_high=(m + hi) / pred,
                             measured_max=mx, predicted_max=pred_max, max_ratio=mx / pred_max))
            log(f"  N={N:5d} {tag:<18s} measured/predicted = {m / pred:.4f}  [{(m - lo) / pred:.4f}, {(m + hi) / pred:.4f}]  max ratio {mx / pred_max:.3f}")

        e1 = ck.invariant_noise(ct1)
        rec("fresh", e1, np.full(n, v))
        e1c = ck.invariant_noise(ck.multiply_plain(ct1, ptc))
        cc = ck.enc.evaluate(torch.as_tensor(ptc.M / D0, dtype=torch.float64, device=DEV))[0]
        rec("ct*pt", e1c, (cc.real ** 2 + cc.imag ** 2).cpu().numpy() * D0 ** 2 * v)
        p12 = ck.multiply(ct1, ct2)
        e12 = ck.invariant_noise(p12)
        prm.w_digit = ck.w_digit
        v_rel = prm.v_relin(ck.L, math.log2(primes[0]))      # key-switching term: v * L * sum_j E[d_j^2] (Theorem 3.3)
        z1s = (z1 ** 2).mean(0).cpu().numpy()
        z2s = (z2 ** 2).mean(0).cpu().numpy()
        rec("ct*ct (relin)", e12, D0 ** 2 * (z1s + z2s) * v + v * v + v_rel)
        r12 = ck.rescale(p12)
        rec("rescale(ct*ct)", ck.invariant_noise(r12), (cstats(e12) + q_drop ** 2 * venc * (1 + s2)) / q_drop ** 2)
        rec("rescale(fresh)", ck.invariant_noise(ck.rescale(ct1)), (cstats(e1) + q_drop ** 2 * venc * (1 + s2)) / q_drop ** 2)
        c4 = ck.add(ck.add(ct1, ct2), ck.add(ct3, ck.encrypt(pt2)))
        rec("sum of 4", ck.invariant_noise(c4), 4 * np.full(n, v))
        # end-to-end error of a fresh ciphertext (real slots): includes encoding rounding; the real
        # part of the canonical-embedding noise has half the complex variance
        err = (ck.decrypt(ct1) - z1).cpu().numpy() * D0
        m, lo, hi = bootstrap_ci((err ** 2).mean(0))
        pred_e2e = (v + venc) / 2.0
        mx = float(np.abs(err).max())
        pred_max = float(math.sqrt(pred_e2e) * math.sqrt(2 * math.log(B * n)))
        rows.append(dict(N=N, operation="fresh (end-to-end, real slots)", trials=B, measured_var=m, ci_low=m - lo, ci_high=hi,
                         predicted_var=pred_e2e, ratio=m / pred_e2e, ci_ratio_low=(m - lo) / pred_e2e, ci_ratio_high=(m + hi) / pred_e2e,
                         measured_max=mx, predicted_max=pred_max, max_ratio=mx / pred_max))
        log(f"  N={N:5d} {'fresh (e2e real)':<18s} measured/predicted = {m / pred_e2e:.4f}  [{(m - lo) / pred_e2e:.4f}, {(m + hi) / pred_e2e:.4f}]  max ratio {mx / pred_max:.3f}")
        del ck, ct1, ct2, ct3
        torch.cuda.empty_cache()
    write_csv("exp1_noise_validation.csv", rows)


# --------------------------------------------------------------------------- #
#  Exp 2 : chain optimisation (analytical)
# --------------------------------------------------------------------------- #
def make_circuit(kind, D):
    return Circuit(f"{kind}-D{D}", D, kind, msg_bound=1.0, const_bound=(0.5 if kind == "hadamard" else 1.0))


CONFIGS = [("square", 2), ("square", 3), ("hadamard", 3), ("hadamard", 5), ("hadamard", 7)]


def exp1b_digit_scaling(B=256):
    """Exp 1b: the relinearisation-noise formula across digit decompositions.

    At the parameters of Exp 1 the key-switching term (~1e11) is negligible against the message
    term (~1e22), so Exp 1 does not resolve it.  Here the same 28-bit limbs are decomposed into
    3, 4, 6 and 8 balanced digits (bases 2^11, 2^8, 2^5, 2^4), i.e. the digit counts that the
    DP (ext.) column uses for 40- and 60-bit limbs, and the term v*L*sum_j E[d_j^2] is measured
    in a configuration in which it dominates: L = 16 limbs, sigma = 1, scale 2^4.
    (a) the empirical second moments of the digits of real ciphertext components are compared
        with the formula sum_j E[d_j^2] = (n-1)(2^{2w}-1)/12 + 2^{2(b-(n-1)w)}/12;
    (b) the measured variance of ct*ct + relin is compared with the prediction."""
    log("\n=== Exp 1b: relinearisation noise vs digit decomposition ===")
    rows = []
    N, L = 8192, 16
    prm = SchemeParams(N=N, sigma=1.0)
    for w, nd in ((11, 3), (8, 4), (5, 6), (4, 8)):      # digit counts 3, 4, 6, 8 of the same 28-bit limbs
        primes = [find_ntt_prime(29, N, k) for k in range(L)]
        ck = CKKS(N, primes, sigma=prm.sigma, h=prm.h, device=DEV, seed=N, w_digit=w, n_digits=nd)
        ck.keygen()
        gen = torch.Generator(device=DEV).manual_seed(N + 1)
        n = N // 2
        z1 = torch.rand((B, n), dtype=torch.float64, device=DEV, generator=gen) * 2 - 1
        z2 = torch.rand((B, n), dtype=torch.float64, device=DEV, generator=gen) * 2 - 1
        D0 = 1 << 4
        pt1, pt2 = ck.encode(z1, D0, 1, L - 1), ck.encode(z2, D0, 1, L - 1)
        ct1, ct2 = ck.encrypt(pt1), ck.encrypt(pt2)
        # (a) empirical digit moments of the quadratic component c2 = c1_a * c1_b
        c2 = ck.ctx.mul(ct1.c1, ct2.c1)
        x_all = ck.ctx.intt(c2)
        q = ck.ctx.q[:L]
        x_all = x_all - q[None, :, None] * (2 * x_all >= q[None, :, None])
        emp = []
        for i in range(L):
            x = x_all[:, i:i + 1, :]
            for j in range(nd):
                half = 1 << (w - 1)
                d = ((x + half) % (1 << w)) - half
                emp.append(float((d.double() ** 2).mean().item()))
                x = (x - d) >> w
        emp_sum = float(np.mean([sum(emp[k * nd:(k + 1) * nd]) for k in range(L)]))
        limb_bits = math.log2(primes[0])
        prm.w_digit = w
        n_full = max(1, math.ceil(limb_bits / w)) - 1
        assert n_full == nd - 1, (w, nd, n_full)
        sum_d2 = n_full * ((1 << (2 * w)) - 1) / 12.0 + 2.0 ** (2 * (limb_bits - n_full * w)) / 12.0
        # (b) end-to-end relin noise
        e12 = ck.invariant_noise(ck.multiply(ct1, ct2))
        ps = cstats(e12)
        m, lo, hi = bootstrap_ci(ps)
        v, venc = prm.v, prm.v_enc
        v_rel = prm.v_relin(L, limb_bits)          # N * v * L * sum_j E[d_j^2]  (Theorem 3.3)
        assert abs(v_rel / (prm.N * v * L * sum_d2) - 1) < 1e-9
        z1s = (z1 ** 2).mean(0).cpu().numpy()
        z2s = (z2 ** 2).mean(0).cpu().numpy()
        pred = D0 ** 2 * (z1s + z2s) * v + v * v + v_rel
        rest = float((D0 ** 2 * (z1s + z2s) * v + v * v).mean())
        v_rel_meas = m - rest
        rows.append(dict(N=N, L=L, sigma=prm.sigma, w_digit=w, n_digits=nd, trials=B,
                         sum_e_d2_formula=sum_d2, sum_e_d2_measured=emp_sum, ratio_digit_moments=emp_sum / sum_d2,
                         predicted_v_rel=v_rel, measured_v_rel=v_rel_meas, relin_share_pred=v_rel / pred.mean(),
                         ratio_relin=v_rel_meas / v_rel, ratio_total=m / pred.mean(),
                         ci_ratio_low=(m - lo) / pred.mean(), ci_ratio_high=(m + hi) / pred.mean()))
        log(f"  w={w:2d} n={nd}: sum E[d^2] formula {sum_d2:9.4g}  empirical {emp_sum:9.4g}  (ratio {emp_sum / sum_d2:.4f}) | "
            f"V_rel predicted {v_rel:10.4e} measured {v_rel_meas:10.4e} (ratio {v_rel_meas / v_rel:.4f}; key-switch share {v_rel / pred.mean():.3f}) | total ratio {m / pred.mean():.4f}")
        del ck, ct1, ct2, c2, x_all
        torch.cuda.empty_cache()
    write_csv("exp1b_digit_scaling.csv", rows)


def exp2_chain_optimisation():
    log("\n=== Exp 2: chain optimisation (analytical model) ===")
    rows_max, rows_min = [], []
    for N in (4096, 8192, 16384):
        prm, st, B = SchemeParams(N=N), size_table(N), budget_cb(N)
        stx, sts = size_table_ext(N), size_table_seal(N)
        log(f"  N={N}: budget log2(Q) <= {B / CB:.2f} bits; prime classes {CLASSES} -> actual sizes "
            f"{[round(st.bits(b), 3) for b in CLASSES]}; extended {CLASSES_EXT} -> {[round(stx.bits(b), 2) for b in CLASSES_EXT]}")
        for kind, D in CONFIGS:
            c = make_circuit(kind, D)
            dp = best_chain(prm, st, c, B, IOTA)
            dpx = best_chain(prm, stx, c, B, IOTA)          # extended classes, analytical only
            dpk = best_chain(prm, st, c, B - 60 * CB, IOTA)  # fair variant: 60-bit key-switching prime reserved (as in the libraries)
            uni = baseline_uniform(prm, st, c, B, IOTA)
            gre = baseline_greedy(prm, st, c, B, IOTA)
            gsc = baseline_greedy_sc(prm, st, c, B, IOTA)      # ablation: scale-filling with a free S_c
            sea = baseline_seal(prm, c, B, IOTA, sts)
            for name, ch in (("dp", dp), ("dp_ext", dpx), ("dp_ks", dpk), ("uniform", uni), ("greedy", gre), ("greedy_sc", gsc), ("seal", sea)):
                rows_max.append(dict(N=N, budget_bits=round(B / CB, 2), circuit=c.name, D=D, method=name,
                                     feasible=int(ch.feasible) if ch else 0,
                                     S0=(ch.S0_bits if ch else ""), dropped=(" ".join(map(str, ch.dropped)) if ch else ""),
                                     const_scales=(" ".join(str(s // CB) for s in ch.const_scales) if ch else ""),
                                     tail=(" ".join(map(str, ch.tail)) if ch else ""), total_bits=(round(ch.total_bits, 2) if ch else ""),
                                     n_limbs=(ch.n_limbs if ch else ""), final_precision=(round(ch.final_precision, 3) if ch else ""),
                                     predicted_per_level=(" ".join(f"{p:.2f}" for p in ch.predicted_precision) if ch else "")))
            log(f"  N={N:5d} B={B / CB:6.1f} {c.name:<12s} DP {dp.final_precision if dp else float('nan'):7.2f} ({dp.total_bits if dp else 0:.1f} b) | "
                f"uniform {uni.final_precision if uni else float('nan'):7.2f} ({uni.total_bits if uni else 0:.1f} b) | greedy {gre.final_precision if gre else float('nan'):7.2f} ({gre.total_bits if gre else 0:.1f} b) | "
                f"DP-ext {dpx.final_precision if dpx else float('nan'):7.2f} ({dpx.total_bits if dpx else 0:.1f} b) | greedy+freeS_c {(f'{gsc.final_precision:.2f}' if gsc and gsc.feasible else 'infeasible')} | SEAL {sea.final_precision if (sea and sea.feasible) else 'infeasible'}")
            for Ps in (10.0, 15.0, 20.0, 25.0, 30.0):
                m = min_bits_chain(prm, st, c, Ps, B, IOTA)
                g_min = min_budget_for(baseline_greedy, prm, st, c, Ps, B)
                u_min = min_budget_for(baseline_uniform, prm, st, c, Ps, B)
                rows_min.append(dict(N=N, circuit=c.name, D=D, target_precision=Ps,
                                    dp_bits=(round(m.total_bits, 2) if m else "infeasible"), dp_limbs=(m.n_limbs if m else ""),
                                    dp_chain=(chain_str(m) if m else "infeasible"),
                                    greedy_bits=(round(g_min / CB, 2) if g_min is not None else "infeasible"),
                                    uniform_bits=(round(u_min / CB, 2) if u_min is not None else "infeasible")))
                log(f"      target {Ps:4.1f} bits: DP {(str(round(m.total_bits, 2)) + ' bits / ' + str(m.n_limbs) + ' limbs') if m else 'infeasible'}  "
                    f"greedy {(str(round(g_min / CB, 2)) + ' bits') if g_min is not None else 'infeasible'}  uniform {(str(round(u_min / CB, 2)) + ' bits') if u_min is not None else 'infeasible'}")
    write_csv("exp2_max_precision.csv", rows_max)
    write_csv("exp2_min_bits.csv", rows_min)


def min_budget_for(baseline, prm, st, c, Ps, B_cap):
    """Smallest budget (centi-bits) for which the baseline chain is feasible and reaches P >= Ps."""
    for B in range(40 * CB, B_cap + 1, CB // 2):
        ch = baseline(prm, st, c, B, IOTA)
        if ch is not None and ch.feasible and ch.final_precision >= Ps:
            return ch.total_cb
    return None


# --------------------------------------------------------------------------- #
#  Exp 3 : GPU validation of the chains
# --------------------------------------------------------------------------- #
def run_chain_on_gpu(ck, chain, circuit, x, gen, chain_inv=None):
    """Execute the circuit on the real implementation with the given chain; returns per-level
    measured statistics.  x: (B,N/2) inputs.  chain_inv: the same chain evaluated with the
    invariant-noise-only model (v_enc = 0)."""
    N = ck.N
    ref = x.clone()
    rows = []
    S0 = chain.S0 // CB                                   # initial scale 2^S0 (S0 whole bits)
    ct = ck.encrypt(ck.encode(x, 1 << S0, 1, ck.L - 1))
    scale = Fraction(1 << S0, 1)
    rows.append(level_stats(ck, chain, chain_inv, 0, ct, ck.invariant_noise(ct), ck.decrypt(ct), ref))
    for k in range(circuit.D):
        if circuit.kind == "square":
            ct = ck.multiply(ct, ct)
            ref = ref * ref
        else:
            Sc = chain.const_scales[k] // CB
            cvec = (torch.rand((1, N // 2), dtype=torch.float64, device=DEV, generator=gen) * 2 - 1) * circuit.const_bound
            bvec = (torch.rand((1, N // 2), dtype=torch.float64, device=DEV, generator=gen) * 2 - 1) * 0.5
            prod_scale = scale * (1 << Sc)
            pt_c = ck.encode(cvec, 1 << Sc, 1, ct.level)
            ct = ck.multiply_plain(ct, pt_c)
            pt_b = ck.encode(bvec, prod_scale.numerator, prod_scale.denominator, ct.level)
            pt_b.scale = ct.scale                         # exactly the product scale (same float)
            ct = ck.add_plain(ct, pt_b)                    # plaintext addition: no extra noise
            ref = ref * cvec + bvec
            scale = prod_scale
        ct = ck.rescale(ct)
        scale = scale / ck.ctx.primes[ct.level + 1]
        rows.append(level_stats(ck, chain, chain_inv, k + 1, ct, ck.invariant_noise(ct), ck.decrypt(ct), ref))
    return rows


def level_stats(ck, chain, chain_inv, level, ct, e, dec, ref):
    Vm = float(cstats(e).mean())
    err = (dec - ref).cpu().numpy()
    e2e_var = float((err ** 2).mean())
    P_noise = math.log2(ct.scale) - 0.5 * math.log2(Vm)
    P_e2e = -0.5 * math.log2(e2e_var)
    P_e2e_max = -math.log2(float(np.abs(err).max()))
    pred_inv = (chain_inv.predicted_precision[level] if chain_inv is not None else float("nan"))
    pred_e2e = chain.predicted_precision[level] + 0.5      # real part of the canonical noise: half the variance
    return dict(level=level, n_limbs=ct.n_limbs, modulus_bits=ck.ctx.Q[ct.n_limbs].bit_length() - 1,
                scale_bits=math.log2(ct.scale), invariant_var=Vm, precision_invariant=P_noise,
                predicted_invariant=pred_inv, precision_e2e=P_e2e, precision_e2e_max=P_e2e_max,
                predicted_precision=chain.predicted_precision[level], predicted_e2e=pred_e2e,
                ciphertext_bytes=ct.size_bytes, max_abs_err=float(np.abs(err).max()))


def exp3_gpu_validation(B=128):
    log("\n=== Exp 3: GPU validation of optimised vs uniform chains ===")
    rows, chains_rows = [], []
    cases = [(8192, "square", 2), (8192, "square", 3), (8192, "hadamard", 3), (8192, "hadamard", 5), (8192, "hadamard", 7), (16384, "square", 3)]
    for N, kind, D in cases:
        prm, st, B_budget = SchemeParams(N=N), size_table(N), budget_cb(N)
        c = make_circuit(kind, D)
        for method in ("dp", "uniform"):
            chain = best_chain(prm, st, c, B_budget, IOTA) if method == "dp" else baseline_uniform(prm, st, c, B_budget, IOTA)
            if chain is None:
                continue
            primes = chain_primes(chain, N)
            log(f"  N={N} {c.name} method={method}: {chain_str(chain)}")
            log(f"      primes (tail first): {[int(math.log2(p)) for p in primes]} = {primes}")
            ck = CKKS(N, primes, sigma=prm.sigma, h=prm.h, device=DEV, seed=1234)
            ck.keygen()
            gen = torch.Generator(device=DEV).manual_seed(99)
            x = torch.rand((B, N // 2), dtype=torch.float64, device=DEV, generator=gen) * 2 - 1
            if kind == "square":
                x = 0.75 + 0.25 * x                     # in [0.5, 1): all powers stay <= 1
            chain_inv = evaluate_chain(SchemeParams(N=N, v_enc_override=0.0), st, c, chain.dropped, chain.tail,
                                       chain.S0, IOTA, const_scales=chain.const_scales)
            t0 = time.time()
            stats = run_chain_on_gpu(ck, chain, c, x, gen, chain_inv)
            dt = time.time() - t0
            for s in stats:
                rows.append(dict(N=N, circuit=c.name, method=method, trials=B, **s))
                log(f"     level {s['level']}: limbs={s['n_limbs']} Q={s['modulus_bits']} b  scale={s['scale_bits']:.1f} b  "
                    f"P_inv={s['precision_invariant']:.2f} (pred {s['predicted_invariant']:.2f})  "
                    f"P_e2e={s['precision_e2e']:.2f} (max {s['precision_e2e_max']:.2f}; pred {s['predicted_e2e']:.2f})  "
                    f"ct={s['ciphertext_bytes'] / 1024:.0f} KiB")
            chains_rows.append(dict(N=N, circuit=c.name, method=method, S0=chain.S0_bits, dropped=" ".join(map(str, chain.dropped)),
                                    const_scales=" ".join(str(s // CB) for s in chain.const_scales),
                                    tail=" ".join(map(str, chain.tail)), primes=" ".join(map(str, primes)),
                                    total_bits=round(chain.total_bits, 3), n_limbs=chain.n_limbs,
                                    predicted_final=round(chain.predicted_precision[-1], 3),
                                    measured_final=round(stats[-1]["precision_e2e"], 3),
                                    measured_final_max=round(stats[-1]["precision_e2e_max"], 3),
                                    measured_final_invariant=round(stats[-1]["precision_invariant"], 3),
                                    ciphertext_kib=round(stats[0]["ciphertext_bytes"] / 1024, 1), seconds=round(dt, 2)))
            log(f"     final: predicted {chain.predicted_precision[-1] + 0.5:.2f} (e2e)  measured {stats[-1]['precision_e2e']:.2f}  ({dt:.1f} s)")
            del ck
            torch.cuda.empty_cache()
    write_csv("exp3_gpu_validation.csv", rows)
    write_csv("exp3_chains.csv", chains_rows)


# --------------------------------------------------------------------------- #
#  Exp 4 : precision vs budget sweep (analytical)
# --------------------------------------------------------------------------- #
def exp4_budget_sweep():
    log("\n=== Exp 4: precision vs budget (analytical) ===")
    rows = []
    N = 8192
    prm, st = SchemeParams(N=N), size_table(N)
    Bmax = budget_cb(N)
    for kind, D in (("square", 2), ("square", 3), ("hadamard", 5), ("hadamard", 7)):
        c = make_circuit(kind, D)
        for B in range(60 * CB, Bmax + 1, 4 * CB):
            dp = best_chain(prm, st, c, B, IOTA)
            gre = baseline_greedy(prm, st, c, B, IOTA)
            uni = baseline_uniform(prm, st, c, B, IOTA)
            rows.append(dict(circuit=c.name, D=D, budget_bits=round(B / CB, 2),
                             dp=(round(dp.final_precision, 3) if dp else ""), dp_bits=(round(dp.total_bits, 2) if dp else ""),
                             dp_limbs=(dp.n_limbs if dp else ""),
                             greedy=(round(gre.final_precision, 3) if (gre and gre.feasible) else ""),
                             uniform=(round(uni.final_precision, 3) if uni else "")))
    write_csv("exp4_budget_sweep.csv", rows)


# --------------------------------------------------------------------------- #
#  Exp 5 : GPU runtimes
# --------------------------------------------------------------------------- #
def exp5_gpu_runtime():
    log("\n=== Exp 5: GPU runtimes (H100) ===")
    rows = []
    for N in (8192, 16384):
        primes = [find_ntt_prime(29, N, k) for k in range(7)]
        ck = CKKS(N, primes, device=DEV, seed=5)
        ck.keygen()
        for B in (1, 32, 128):
            gen = torch.Generator(device=DEV).manual_seed(B)
            z1 = torch.rand((B, N // 2), dtype=torch.float64, device=DEV, generator=gen)
            z2 = torch.rand((B, N // 2), dtype=torch.float64, device=DEV, generator=gen)
            pt1, pt2 = ck.encode(z1, 1 << 29, 1, 6), ck.encode(z2, 1 << 29, 1, 6)
            ct1, ct2 = ck.encrypt(pt1), ck.encrypt(pt2)
            ptc = ck.encode(z1[:1], 1 << 29, 1, 6)

            def timeit(fn, reps=10):
                fn()
                torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(reps):
                    fn()
                torch.cuda.synchronize()
                return (time.time() - t0) / reps

            t_ntt = timeit(lambda: ck.ctx.ntt(ck.ctx.intt(ct1.c0)))
            t_mul = timeit(lambda: ck.multiply(ct1, ct2))
            prod = ck.multiply(ct1, ct2)
            t_res = timeit(lambda: ck.rescale(prod))
            t_pt = timeit(lambda: ck.multiply_plain(ct1, ptc))
            t_add = timeit(lambda: ck.add(ct1, ct2))
            t_enc = timeit(lambda: ck.encrypt(pt1), 3)
            for op, t in (("negacyclic NTT (7 limbs)", t_ntt), ("ct*ct + relin", t_mul), ("rescale", t_res),
                          ("ct*pt", t_pt), ("add", t_add), ("encrypt", t_enc)):
                rows.append(dict(N=N, batch=B, operation=op, ms_per_batch=t * 1e3, us_per_op=t / B * 1e6))
                log(f"  N={N:5d} B={B:4d} {op:<22s} {t * 1e3:8.3f} ms/batch  {t / B * 1e6:9.1f} us/op")
        del ck
        torch.cuda.empty_cache()
    write_csv("exp5_gpu_runtime.csv", rows)


# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
#  Exp 6 : GPU validation of slot rotations and of a DAG with rotations
# --------------------------------------------------------------------------- #
def exp6_rotations(B=256):
    """Validates Remark rem:dag on the GPU.
    (A) single slot rotations at N in {4096, 8192, 16384} and offsets 1, 2, 3, -1: the invariant
        noise of the rotated ciphertext is the automorphism of the input noise plus one
        key-switching term N v L sum_j E[d_j^2] (digits of one component, the same term as the
        relinearisation); level and scale are unchanged; the decoded slots are permuted.
    (B) the rotate-and-add tree that sums all N/2 slots (the DAG of CKKS inner products), 12
        levels at N = 8192 without rescaling: per wire, V <- 2 V + V_ks.
    (C) the same tree applied to the output of the optimised depth-2 squaring chain (a mixed DAG)."""
    log("\n=== Exp 6: rotations and a DAG with rotations ===")
    rows, tree_rows = [], []

    # ---------------- (A) single rotations ----------------
    for N in (4096, 8192, 16384):
        prm = SchemeParams(N=N)
        primes = [find_ntt_prime(29, N, k) for k in range(4)]
        ck = CKKS(N, primes, sigma=prm.sigma, h=prm.h, device=DEV, seed=N)
        ck.keygen()
        gen = torch.Generator(device=DEV).manual_seed(N + 7)
        n = N // 2
        z = torch.rand((B, n), dtype=torch.float64, device=DEV, generator=gen) * 2 - 1
        ct = ck.encrypt(ck.encode(z, 1 << 29, 1, 3))
        e0 = ck.invariant_noise(ct)
        V0 = (e0.real ** 2 + e0.imag ** 2).mean(0)                       # per-slot variance of the input noise
        dec0 = ck.decrypt(ct)
        vks = prm.v_relin(4, math.log2(primes[0]))                        # key-switching term of one component
        for r in (1, 2, 3, -1):
            ctr = ck.rotate(ct, r)
            assert ctr.level == ct.level and ctr.scale == ct.scale
            er = ck.invariant_noise(ctr)
            m, lo, hi = bootstrap_ci_batch(er)
            pred = float(V0.mean()) + vks
            perm_t = torch.as_tensor(ck.slot_permutation(pow(5, r, 2 * N)), device=DEV)
            dec_r = ck.decrypt(ctr)
            dev_perm = float((dec_r - dec0[:, perm_t]).abs().max())        # slots permuted: differs only by the noise
            dev_ref = float((dec_r - z[:, perm_t]).abs().max())
            dev_unperm = float((dec_r - dec0).abs().max())                 # without the permutation: O(1) differences
            rows.append(dict(N=N, rotation=r, trials=B, measured_var=m, ci_low=m - lo, ci_high=m + hi,
                             v_input=float(V0.mean()), v_ks=vks, predicted_var=pred, ratio=m / pred,
                             ci_ratio_low=(m - lo) / pred, ci_ratio_high=(m + hi) / pred,
                             level=ctr.level, scale_bits=math.log2(ctr.scale),
                             max_dev_permuted=dev_perm, max_dev_vs_reference=dev_ref, max_dev_unpermuted=dev_unperm))
            log(f"  N={N:5d} rotate {r:+d}: measured/predicted = {m / pred:.4f}  [{(m - lo) / pred:.4f}, {(m + hi) / pred:.4f}]"
                f"  level {ctr.level}, scale 2^{math.log2(ctr.scale):.0f}  max|dec_rot - dec_0[perm]| = {dev_perm:.2e}"
                f"  vs unpermuted {dev_unperm:.2e}")
        del ck, ct, dec0
        torch.cuda.empty_cache()
    write_csv("exp6_rotations.csv", rows)

    # ---------------- key-to-key variation ----------------
    # The evaluation keys are shared by the whole batch, so their realisation is a source of variation
    # that a bootstrap over ciphertexts cannot see; quantify it by re-drawing the Galois keys (same
    # secret key, same ciphertexts) for 8 seeds at N = 8192, offset 1.
    N = 8192
    prm = SchemeParams(N=N)
    primes = [find_ntt_prime(29, N, k) for k in range(4)]
    ck = CKKS(N, primes, sigma=prm.sigma, h=prm.h, device=DEV, seed=N)
    ck.keygen()
    gen = torch.Generator(device=DEV).manual_seed(N + 7)
    z = torch.rand((B, N // 2), dtype=torch.float64, device=DEV, generator=gen) * 2 - 1
    ct = ck.encrypt(ck.encode(z, 1 << 29, 1, 3))
    e0 = ck.invariant_noise(ct)
    vks = prm.v_relin(4, math.log2(primes[0]))
    pred = float((e0.real ** 2 + e0.imag ** 2).mean()) + vks
    key_rows = []
    for ks_seed in range(8):
        ck.gen.manual_seed(1000 + ks_seed)
        ck.gk = {}
        er = ck.invariant_noise(ck.rotate(ct, 1))
        m = float((er.real ** 2 + er.imag ** 2).mean())
        key_rows.append(dict(N=N, rotation=1, key_seed=ks_seed, trials=B, measured_var=m, predicted_var=pred, ratio=m / pred))
        log(f"  key-to-key (N=8192, rotate +1), key seed {ks_seed}: measured/predicted = {m / pred:.4f}")
    kr = np.array([r["ratio"] for r in key_rows])
    log(f"  key-to-key variation over 8 keys: mean {kr.mean():.4f}, std {kr.std(ddof=1):.4f}")
    write_csv("exp6_keyseeds.csv", key_rows)
    del ck, ct
    torch.cuda.empty_cache()

    # ---------------- (B) the slot-summing tree on a fresh ciphertext ----------------
    N = 8192
    prm = SchemeParams(N=N)
    primes = [find_ntt_prime(29, N, k) for k in range(4)]
    ck = CKKS(N, primes, sigma=prm.sigma, h=prm.h, device=DEV, seed=N + 1)
    ck.keygen()
    gen = torch.Generator(device=DEV).manual_seed(N + 11)
    n = N // 2
    z = torch.rand((B, n), dtype=torch.float64, device=DEV, generator=gen) * 2 - 1
    ct = ck.encrypt(ck.encode(z, 1 << 40, 1, 3))
    ref = z.clone()
    vks = prm.v_relin(4, math.log2(primes[0]))
    e = ck.invariant_noise(ct)
    m, lo, hi = bootstrap_ci_batch(e)
    pred = prm.v
    tree_rows.append(dict(case="fresh", N=N, level=0, trials=B, measured_var=m, ci_low=m - lo, ci_high=m + hi,
                           predicted_var=pred, ratio=m / pred, scale_bits=math.log2(ct.scale), n_limbs=ct.n_limbs, chain=""))
    levels = int(math.log2(n))
    for i in range(levels):
        r = 2 ** i
        ctr = ck.rotate(ct, r)
        perm_t = torch.as_tensor(ck.slot_permutation(pow(5, r, 2 * N)), device=DEV)
        ref = ref + ref[:, perm_t]
        ct = ck.add(ct, ctr)
        e = ck.invariant_noise(ct)
        m, lo, hi = bootstrap_ci_batch(e)
        pred = 2.0 * pred + vks
        tree_rows.append(dict(case="fresh", N=N, level=i + 1, trials=B, measured_var=m, ci_low=m - lo, ci_high=m + hi,
                               predicted_var=pred, ratio=m / pred, scale_bits=math.log2(ct.scale), n_limbs=ct.n_limbs, chain=""))
        log(f"  tree(fresh) level {i + 1:2d}: measured/predicted = {m / pred:.4f}  [{(m - lo) / pred:.4f}, {(m + hi) / pred:.4f}]  V = {m:.3e}")
    err = (ck.decrypt(ct) - ref[:, :1]).cpu().numpy()                   # every slot holds the total sum
    e2e_m, e2e_lo, e2e_hi = bootstrap_ci((err ** 2).mean(1))
    tree_rows.append(dict(case="fresh", N=N, level=-1, trials=B, measured_var=e2e_m, ci_low=e2e_m - e2e_lo, ci_high=e2e_m + e2e_hi,
                           predicted_var=pred / 2.0 / ct.scale ** 2, predicted_var_int=pred / 2.0, ratio=e2e_m / (pred / 2.0 / ct.scale ** 2), scale_bits=math.log2(ct.scale), n_limbs=ct.n_limbs, chain=""))
    log(f"  tree(fresh) end-to-end: measured/predicted = {e2e_m / (pred / 2.0 / ct.scale ** 2):.4f}  [{(e2e_m - e2e_lo) / (pred / 2.0 / ct.scale ** 2):.4f}, {(e2e_m + e2e_hi) / (pred / 2.0 / ct.scale ** 2):.4f}]  (real slots, half the variance)")
    del ck, ct, ctr
    torch.cuda.empty_cache()

    # ---------------- (C) the tree after a Hadamard chain designed with headroom for the sum ----------------
    # A chain optimised for iota = 2 spends its modulus on the scale and leaves no room for summing
    # 4096 slots; the chain of a DAG must therefore be designed for the DAG: here with iota = 14
    # (15 bits of headroom), after which the 12-level slot sum fits.
    prm, st, B_budget = SchemeParams(N=N), size_table(N), budget_cb(N)
    c = make_circuit("hadamard", 3)
    chain = best_chain(prm, st, c, B_budget, 14)
    primes = chain_primes(chain, N)
    ck = CKKS(N, primes, sigma=prm.sigma, h=prm.h, device=DEV, seed=4321)
    ck.keygen()
    gen = torch.Generator(device=DEV).manual_seed(321)
    x = torch.rand((B, n), dtype=torch.float64, device=DEV, generator=gen) * 2 - 1
    S0 = chain.S0 // CB
    ct = ck.encrypt(ck.encode(x, 1 << S0, 1, ck.L - 1))
    ref = x.clone()
    scale = Fraction(1 << S0, 1)
    for k in range(c.D):
        Sc = chain.const_scales[k] // CB
        cvec = (torch.rand((1, n), dtype=torch.float64, device=DEV, generator=gen) * 2 - 1) * c.const_bound
        bvec = (torch.rand((1, n), dtype=torch.float64, device=DEV, generator=gen) * 2 - 1) * 0.5
        prod_scale = scale * (1 << Sc)
        pt_c = ck.encode(cvec, 1 << Sc, 1, ct.level)
        ct = ck.multiply_plain(ct, pt_c)
        pt_b = ck.encode(bvec, prod_scale.numerator, prod_scale.denominator, ct.level)
        pt_b.scale = ct.scale
        ct = ck.add_plain(ct, pt_b)
        ref = ref * cvec + bvec
        scale = prod_scale
        ct = ck.rescale(ct)
        scale = scale / ck.ctx.primes[ct.level + 1]
    S_fin = math.log2(ct.scale)
    pred_model = 2.0 ** (2.0 * (S_fin - chain.final_precision))            # worst-case model at the chain output
    vks = prm.v_relin(ct.n_limbs, math.log2(primes[0]))
    e = ck.invariant_noise(ct)
    m, lo, hi = bootstrap_ci_batch(e)
    # end-to-end error at the chain output (integer units): invariant noise (real part: V/2) plus the
    # quantisation Q of the plaintext constants (Remark rem:e2e), which the tree sums with the slots
    err0 = (ck.decrypt(ct) - ref).cpu().numpy() * ct.scale
    e2e0 = float((err0 ** 2).mean())
    Q = e2e0 - m / 2.0
    log(f"  chain output end-to-end variance (int. units) {e2e0:.4e} = invariant {m / 2.0:.4e} + quantisation {Q:.4e}"
        f"  (e2e precision {S_fin - 0.5 * math.log2(e2e0):.2f} bits vs model {chain.final_precision + 0.5:.2f})")
    tree_rows.append(dict(case="after hadamard-D3 (iota=14)", N=N, level=0, trials=B, measured_var=m, ci_low=m - lo, ci_high=m + hi,
                           predicted_var=pred_model, ratio=m / pred_model, scale_bits=S_fin, n_limbs=ct.n_limbs,
                           e2e_var_int=e2e0, quantisation_var_int=Q,
                           chain=f"S0={S0} Sc={[q // CB for q in chain.const_scales]} dropped={chain.dropped} tail={chain.tail}"))
    log(f"  chain(had-D3, iota=14) output: P model {chain.final_precision:.2f} bits, measured/predicted variance {m / pred_model:.4f}"
        f"  chain {chain_str(chain)}")
    pred = m                                                                 # the tree recurrence starts from the measured output
    for i in range(levels):
        r = 2 ** i
        ctr = ck.rotate(ct, r)
        perm_t = torch.as_tensor(ck.slot_permutation(pow(5, r, 2 * N)), device=DEV)
        ref = ref + ref[:, perm_t]
        ct = ck.add(ct, ctr)
        e = ck.invariant_noise(ct)
        m, lo, hi = bootstrap_ci_batch(e)
        pred = 2.0 * pred + vks
        tree_rows.append(dict(case="after hadamard-D3 (iota=14)", N=N, level=i + 1, trials=B, measured_var=m, ci_low=m - lo, ci_high=m + hi,
                               predicted_var=pred, ratio=m / pred, scale_bits=S_fin, n_limbs=ct.n_limbs, chain=""))
        log(f"  tree(after had-D3) level {i + 1:2d}: measured/predicted = {m / pred:.4f}  [{(m - lo) / pred:.4f}, {(m + hi) / pred:.4f}]  V = {m:.3e}")
    err = (ck.decrypt(ct) - ref[:, :1]).cpu().numpy()
    e2e_m, e2e_lo, e2e_hi = bootstrap_ci((err ** 2).mean(1))
    pred_e2e = (pred / 2.0 + (2 ** levels) * Q) / ct.scale ** 2          # invariant noise + the summed quantisation
    tree_rows.append(dict(case="after hadamard-D3 (iota=14)", N=N, level=-1, trials=B, measured_var=e2e_m, ci_low=e2e_m - e2e_lo, ci_high=e2e_m + e2e_hi,
                           predicted_var=pred_e2e, predicted_var_int=pred / 2.0 + (2 ** levels) * Q, ratio=e2e_m / pred_e2e,
                           scale_bits=S_fin, n_limbs=ct.n_limbs, chain=""))
    log(f"  tree(after had-D3) end-to-end prediction: invariant {pred / 2.0:.4e} + summed quantisation {(2 ** levels) * Q:.4e} (int. units)")
    log(f"  tree(after had-D3) end-to-end: measured/predicted = {e2e_m / pred_e2e:.4f}  [{(e2e_m - e2e_lo) / pred_e2e:.4f}, {(e2e_m + e2e_hi) / pred_e2e:.4f}]")
    write_csv("exp6_tree.csv", tree_rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0)
    log(f"host={os.uname().nodename} device={torch.cuda.get_device_name(0)} torch={torch.__version__} cuda={torch.version.cuda}")
    log(f"NVIDIA-SMI: {os.popen('nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader').read().strip()}")
    json.dump(dict(device=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
                   host=os.uname().nodename, time=time.strftime('%Y-%m-%d %H:%M:%S'), table_log2_nQ=TABLE_LOG2_NQ,
                   classes=CLASSES, iota=IOTA),
              open(os.path.join(RES, "environment.json"), "w"), indent=2)
    B = 64 if args.quick else 256
    exp1_noise_validation(B)
    exp1b_digit_scaling(B)
    exp2_chain_optimisation()
    exp3_gpu_validation(64 if args.quick else 128)
    exp6_rotations(B)
    exp4_budget_sweep()
    exp5_gpu_runtime()
    log("\nALL_EXPERIMENTS_DONE")
    with open(os.path.join(RES, "run_summary.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG))
