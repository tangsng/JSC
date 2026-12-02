# -*- coding: utf-8 -*-
"""
noise_model.py -- analytical noise model of the CKKS-type scheme and the
modulus-chain design optimiser (exact dynamic programming over a Pareto frontier).

Noise model (variance of the canonical-embedding noise per slot, integer units at
the current scale).  Let v = N sigma^2 be the variance of the canonical embedding
of a fresh Gaussian error polynomial, h the Hamming weight of the secret and
L the number of limbs of the current modulus Q_l.

  fresh (public key)      V = v
  ct * pt                 V' = Delta_c^2 ||c||_inf^2 V                 (plaintext c at scale Delta_c)
  ct * ct (+ relin)       V' = Delta_1^2 ||m_2||^2 V_2 + Delta_2^2 ||m_1||^2 V_1 + V_1 V_2 + V_relin
      squaring (m_1 = m_2 = m, V_1 = V_2 = V):  V' = 4 Delta^2 ||m||^2 V + V^2 + V_relin
      V_relin = v * L * sum_digits E[d^2], balanced base-2^w digits: two full digits
                contribute (2^(2w)-1)/12 each and the last digit 2^(2(b-2w))/12.
  add of k ciphertexts    V' = sum V_i   (scales must match)
  rescale / mod-switch    V' = V / q^2 + (N/12)(1 + h)
  encoding of a real message / plaintext constant: additional variance N/12.

Precision of a ciphertext (in bits):  P = log2(Delta) - 0.5 log2(V);  for real slots the
relevant error is the real part of the canonical noise, whose variance is V/2, so the
end-to-end precision of real messages is P + 0.5.

Chain design.  All scales and prime sizes are handled as integers in units of 0.01 bit
("centi-bits") using the *actual* log2 of the candidate primes, so that the analytical
chain is exactly the chain that is later instantiated.  A chain is a sequence of dropped
primes b_1..b_D (one per level) followed by a tail of limbs that are never dropped.  With
S_k the scale at level k and u_k the size dropped so far, the state (u_k, S_k) together with
the minimal achievable noise variance V_k is Markov, so an exact DP over the Pareto
frontier of (u_k, S_k) -> min V_k solves
    max P_D   s.t.  sum of all prime sizes <= B  and  S_k + iota + 1 <= (remaining modulus)
(iota = integer-part headroom of the message) and its dual  min bits  s.t.  P_D >= P*.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

CB = 100  # centi-bits per bit


# --------------------------------------------------------------------------- #
#  Parameters of the analytical model
# --------------------------------------------------------------------------- #
@dataclass
class SchemeParams:
    N: int                 # ring dimension
    sigma: float = 3.2     # discrete Gaussian parameter
    h: int = 64            # Hamming weight of the secret
    w_digit: int = 11      # relinearisation digit width
    n_digits: int = 3      # digits per limb
    v_enc_override: Optional[float] = None   # set 0.0 for invariant-noise-only predictions

    @property
    def v(self) -> float:
        """Canonical-embedding variance of a fresh Gaussian polynomial."""
        return self.N * self.sigma ** 2

    @property
    def v_enc(self) -> float:
        """Canonical-embedding variance of the +-0.5 encoding rounding."""
        return self.N / 12.0 if self.v_enc_override is None else self.v_enc_override

    @property
    def v_rescale(self) -> float:
        """Canonical-embedding variance of the rescale rounding (rho0 + rho1 s)/q:
        (N/12)(1 + E|sigma(s)|^2) with E|sigma(s)|^2 = h."""
        return (self.N / 12.0) * (1 + self.h)

    def v_relin(self, n_limbs: int, limb_bits: float) -> float:
        """Key-switching (relinearisation) noise for a ciphertext with n_limbs limbs: balanced
        base-2^w digits of the centred limb residues, the number of digits adapting to the limb
        size (ceil(limb_bits / w)) so that the last digit never exceeds w bits.  For the limbs of
        at most 33 bits used in the GPU implementation this is the three-digit formula of
        Theorem 3.3; for 40- and 60-bit limbs it uses four and six digits.  The factor N is
        confirmed on the GPU by Exp 1b (ratios within one percent of one across digit bases)."""
        w = self.w_digit
        # a centred residue x (|x| < q/2 = 2^{b-1}) needs n = ceil(b/w) balanced digits; after n-1 full
        # digits the remainder lies in (-2^{b-(n-1)w}, 2^{b-(n-1)w}), i.e. 2^{b-(n-1)w+1} values, whose
        # variance is 2^{2(b-(n-1)w)}/12 (a full digit when b-(n-1)w = w).
        n_full = max(1, math.ceil(limb_bits / w)) - 1
        e_d2 = n_full * ((1 << (2 * w)) - 1) / 12.0 + (2.0 ** (2 * (limb_bits - n_full * w))) / 12.0
        # each digit polynomial d_j has canonical coefficients of mean square N*E[d_j^2] (Lemma 3.2)
        # and the key error contributes another factor N*sigma^2 = v, hence the factor N.
        return self.N * self.v * n_limbs * e_d2


class SizeTable:
    """Candidate prime size classes (nominal bit lengths) with their actual log2 sizes in
    centi-bits.  `cb[nominal] = round(100 * log2(q))` for the first NTT prime with that bit
    length; distinct primes of the same class differ by < 0.01 bit, which is ignored."""

    def __init__(self, classes: Sequence[int], log2_sizes: Sequence[float]):
        self.classes = list(classes)
        self.cb: Dict[int, int] = {c: int(round(CB * s)) for c, s in zip(classes, log2_sizes)}

    @classmethod
    def from_primes(cls, classes: Sequence[int], primes: Sequence[int]) -> "SizeTable":
        return cls(classes, [math.log2(p) for p in primes])

    def bits(self, nominal: int) -> float:
        return self.cb[nominal] / CB


# --------------------------------------------------------------------------- #
#  Circuit families for the chain-design problem (one wire, D levels)
# --------------------------------------------------------------------------- #
@dataclass
class Circuit:
    """How (S, V) propagate from level k-1 (after rescale) to level k (after the homomorphic
    operation, before the rescale of level k).  Scales are in centi-bits."""
    name: str
    D: int                                   # number of levels (rescales)
    kind: str                                # 'square' | 'hadamard'
    msg_bound: float = 1.0                   # ||m|| bound of the encrypted data
    const_bound: float = 1.0                 # ||c|| bound of plaintext constants (hadamard)

    def step(self, prm: SchemeParams, S: int, V: float, n_limbs: int, limb_bits: float,
             S_c: Optional[int] = None) -> Tuple[int, float]:
        """(S, V) right after the homomorphic operation at the current level (before rescale).
        S_c is the plaintext (constant) scale in centi-bits, a per-level decision for 'hadamard'."""
        if self.kind == "square":
            d2 = 2.0 ** (2 * S / CB)
            Vn = 4 * d2 * self.msg_bound ** 2 * V + V * V + prm.v_relin(n_limbs, limb_bits)
            return 2 * S, Vn
        if self.kind == "hadamard":
            assert S_c is not None
            # amplification by the constant plus the quantisation error of the constant itself:
            # sigma(acc * eps_c) = sigma(acc) * sigma(eps_c),  Var = Delta^2 |acc|^2 (N/12)
            Vn = (2.0 ** (2 * S_c / CB)) * self.const_bound ** 2 * V + (2.0 ** (2 * S / CB)) * self.msg_bound ** 2 * prm.v_enc
            return S + S_c, Vn
        raise ValueError(self.kind)


# --------------------------------------------------------------------------- #
#  Chains
# --------------------------------------------------------------------------- #
@dataclass
class Chain:
    S0: int                                # initial scale, centi-bits
    dropped: List[int]                     # nominal bit lengths of the dropped primes (dropping order)
    tail: List[int]                        # nominal bit lengths of the never-dropped primes
    total_cb: int                          # actual log2 of the full modulus, centi-bits
    final_precision: float                 # predicted precision after the last level (complex noise), bits
    predicted_precision: List[float]       # precision after each level (0..D), bits
    predicted_S: List[float]               # log2 scale after each level, bits
    feasible: bool = True
    name: str = ""
    const_scales: List[int] = field(default_factory=list)   # per-level plaintext scales (centi-bits, hadamard)

    @property
    def S0_bits(self) -> float:
        return self.S0 / CB

    @property
    def n_limbs(self) -> int:
        return len(self.dropped) + len(self.tail)

    @property
    def total_bits(self) -> float:
        return self.total_cb / CB

    def ciphertext_bytes(self, N: int) -> int:
        return 2 * self.n_limbs * N * 8


# --------------------------------------------------------------------------- #
#  Propagation of the model through a given chain
# --------------------------------------------------------------------------- #
def evaluate_chain(prm: SchemeParams, st: SizeTable, circuit: Circuit, dropped: List[int], tail: List[int],
                   S0: int, iota: int, name: str = "", kappa: float = 8.0,
                   const_scales: Optional[List[int]] = None) -> Chain:
    """Propagate the analytical model through a given chain and check feasibility level by level."""
    consts = list(const_scales or [])
    S, V = int(S0), prm.v + prm.v_enc
    Ps, Ss, feasible = [S / CB - 0.5 * math.log2(V)], [S / CB], True
    remaining = sum(st.cb[b] for b in dropped) + sum(st.cb[b] for b in tail)
    if S + (iota + 1) * CB > remaining or 0.5 * math.log2(V) + math.log2(kappa) + 1 > remaining / CB:
        feasible = False
    for k, b in enumerate(dropped):
        S_c = consts[k] if consts else None
        beta = st.cb[b]
        S_pre, V_pre = circuit.step(prm, S, V, n_limbs=len(dropped) - k + len(tail), limb_bits=beta / CB, S_c=S_c)
        S, V = S_pre - beta, V_pre / 2.0 ** (2 * beta / CB) + prm.v_rescale
        remaining -= beta
        Ps.append(S / CB - 0.5 * math.log2(V))
        Ss.append(S / CB)
        if S <= 0 or S + (iota + 1) * CB > remaining or 0.5 * math.log2(V) + math.log2(kappa) + 1 > remaining / CB:
            feasible = False
    return Chain(int(S0), list(dropped), list(tail), sum(st.cb[b] for b in dropped) + sum(st.cb[b] for b in tail),
                 Ps[-1], Ps, Ss, feasible, name, consts)


# --------------------------------------------------------------------------- #
#  The chain-design dynamic program (centi-bit integers)
# --------------------------------------------------------------------------- #
def _decisions(circuit: Circuit, classes: Sequence[int], sc_min: int = 10, sc_max: int = 60):
    """Per-level decisions: (b,) for 'square', (b, S_c) for 'hadamard'.  S_c is the plaintext
    scale in whole bits (a power of two, needed for exact encoding); it is not a prime and is
    therefore not tied to the prime classes: it ranges freely over [sc_min, sc_max] and is bounded
    in practice only by the feasibility constraint."""
    if circuit.kind == "square":
        return [(b, None) for b in classes]
    return [(b, sc * CB) for b in classes for sc in range(sc_min, sc_max + 1)]


def _min_tail(st: SizeTable, need_cb: int) -> Optional[Tuple[int, List[int]]]:
    """Non-empty tail (multiset of candidate primes) whose actual size is >= need_cb with the
    smallest total size (unbounded knapsack over the size classes)."""
    classes = sorted(st.classes)
    cap = need_cb + max(st.cb[c] for c in classes)
    INF = 10 ** 12
    tot = [INF] * (cap + 1)
    choice = [None] * (cap + 1)
    for c in classes:
        w = st.cb[c]
        if w <= cap and w < tot[w]:
            tot[w], choice[w] = w, c
    for s0 in range(1, cap + 1):
        if tot[s0] == INF:
            continue
        for c in classes:
            s1 = s0 + st.cb[c]
            if s1 <= cap and tot[s0] + st.cb[c] < tot[s1]:
                tot[s1], choice[s1] = tot[s0] + st.cb[c], c
    best = None
    for s0 in range(max(need_cb, 1), cap + 1):
        if tot[s0] < INF and (best is None or tot[s0] < best[1]):
            best = (s0, tot[s0])
    if best is None:
        return None
    s0, total = best
    parts = []
    while s0 > 0:
        c = choice[s0]
        parts.append(c)
        s0 -= st.cb[c]
    return total, parts


def pareto_frontier(prm: SchemeParams, st: SizeTable, circuit: Circuit, B_cb: int, iota: int,
                    P_min: float = -1e9, kappa: float = 8.0, sc_min: int = 10, sc_max: int = 60) -> List[Chain]:
    """Exact DP over the Pareto frontier of final states.

    After level k the state is (u_k = size dropped so far, S_k = scale), both in centi-bits,
    carrying the minimal achievable variance V_k: the future scale path does not depend on V
    and the future variance and the feasibility constraints are monotone in V, so only the
    minimum-variance state per (u_k, S_k) can be optimal.  Returns all final chains."""
    D = circuit.D
    V0 = prm.v + prm.v_enc                     # public-key error + encoding rounding of the input
    dec = _decisions(circuit, st.classes, sc_min, sc_max)
    states: Dict[Tuple[int, int], Tuple[float, Tuple, List[float], List[float]]] = {}
    for S0 in range(min(st.classes), B_cb // CB + 1):            # initial scale: a power of two
        P0 = S0 - 0.5 * math.log2(V0)
        if P0 < P_min or (S0 + iota + 1) * CB > B_cb or 0.5 * math.log2(V0) + math.log2(kappa) + 1 > B_cb / CB:
            continue
        states[(0, S0 * CB)] = (V0, tuple(), [P0], [float(S0)])
    for k in range(D):
        nxt: Dict[Tuple[int, int], Tuple[float, Tuple, List[float], List[float]]] = {}
        for (u, S), (V, path, Ps, Ss) in states.items():
            for b, S_c in dec:
                beta = st.cb[b]
                u2 = u + beta
                if u2 > B_cb:
                    continue
                remaining = B_cb - u2
                S_pre, V_pre = circuit.step(prm, S, V, n_limbs=D - k + 1, limb_bits=beta / CB, S_c=S_c)
                S2 = S_pre - beta
                V2 = V_pre / 2.0 ** (2 * beta / CB) + prm.v_rescale
                if S2 <= 0 or S2 + (iota + 1) * CB > remaining:
                    continue
                if 0.5 * math.log2(V2) + math.log2(kappa) + 1 > remaining / CB:
                    continue
                P2 = S2 / CB - 0.5 * math.log2(V2)
                if P2 < P_min:
                    continue
                key = (u2, S2)
                if key not in nxt or V2 < nxt[key][0]:
                    nxt[key] = (V2, path + ((b, S_c),), Ps + [P2], Ss + [S2 / CB])
        states = nxt
        if not states:
            return []
    out = []
    for (u, S), (V, path, Ps, Ss) in states.items():
        mt = _min_tail(st, S + (iota + 1) * CB)
        if mt is None or u + mt[0] > B_cb:
            continue
        tail_cb, tail = mt
        dropped = [b for b, _ in path]
        consts = [] if circuit.kind == "square" else [sc for _, sc in path]
        out.append(Chain(int(round(Ss[0] * CB)), dropped, tail, u + tail_cb, Ps[-1], Ps, Ss, True, "dp", consts))
    return out


def best_chain(prm: SchemeParams, st: SizeTable, circuit: Circuit, B_cb: int, iota: int,
               P_cap: float = 50.0, **kw) -> Optional[Chain]:
    """Maximum final precision under a modulus budget of B_cb centi-bits (objective capped at
    P_cap bits, the precision that double-precision inputs can carry)."""
    fr = pareto_frontier(prm, st, circuit, B_cb, iota, **kw)
    # among chains that reach the saturation cap, prefer the one with the fewest modulus bits
    return max(fr, key=lambda c: (min(c.final_precision, P_cap), -c.total_cb)) if fr else None


def min_bits_chain(prm: SchemeParams, st: SizeTable, circuit: Circuit, P_star: float, B_cap_cb: int,
                   iota: int, **kw) -> Optional[Chain]:
    """Minimum modulus size achieving a final precision of at least P_star (dual view)."""
    fr = [c for c in pareto_frontier(prm, st, circuit, B_cap_cb, iota, **kw) if c.final_precision >= P_star]
    return min(fr, key=lambda c: c.total_cb) if fr else None


# --------------------------------------------------------------------------- #
#  Baseline chains
# --------------------------------------------------------------------------- #
def baseline_uniform(prm: SchemeParams, st: SizeTable, circuit: Circuit, B_cb: int, iota: int) -> Optional[Chain]:
    """Textbook choice: uniform primes of the largest class b with (D+1) limbs within the budget,
    initial scale S0 = floor(beta_b) - iota - 1 (as large as the final single-limb modulus can
    hold); the unused budget is left on the table."""
    for b in sorted(st.classes, reverse=True):
        if (circuit.D + 1) * st.cb[b] <= B_cb:
            S0 = int(math.floor(st.cb[b] / CB)) - iota - 1
            if S0 < 1:
                return None
            consts = [] if circuit.kind == "square" else [S0 * CB] * circuit.D
            return evaluate_chain(prm, st, circuit, [b] * circuit.D, [b], S0 * CB, iota, "uniform", const_scales=consts)
    return None


def baseline_greedy(prm: SchemeParams, st: SizeTable, circuit: Circuit, B_cb: int, iota: int) -> Optional[Chain]:
    """Scale-filling heuristic: dropped primes of the largest class, the largest power-of-two
    initial scale that keeps every level feasible, and the smallest tail that holds the final
    scale; S_c = largest class size for 'hadamard'."""
    bmax = max(st.classes)
    dropped = [bmax] * circuit.D
    sc_max = int(math.floor(st.cb[bmax] / CB)) * CB            # plaintext scale ~ largest prime size
    consts = [] if circuit.kind == "square" else [sc_max] * circuit.D
    best, best_tail = None, None
    for S0 in range(min(st.classes), B_cb // CB + 1):
        S, ok = S0 * CB, True
        for k, b in enumerate(dropped):
            S_pre, _ = circuit.step(prm, S, prm.v, 1, st.cb[b] / CB, consts[k] if consts else None)
            S = S_pre - st.cb[b]
            if S <= 0 or S + (iota + 1) * CB > B_cb - sum(st.cb[x] for x in dropped[: k + 1]):
                ok = False
                break
        if not ok:
            continue
        mt = _min_tail(st, S + (iota + 1) * CB)           # the final scale must fit in the tail
        if mt is not None and sum(st.cb[x] for x in dropped) + mt[0] <= B_cb:
            best, best_tail = S0 * CB, mt
    if best is None:
        return None
    return evaluate_chain(prm, st, circuit, dropped, best_tail[1], best, iota, "greedy", const_scales=consts)


def baseline_greedy_sc(prm: SchemeParams, st: SizeTable, circuit: Circuit, B_cb: int, iota: int,
                       sc_min: int = 10, sc_max: int = 60) -> Optional[Chain]:
    """Ablation: the scale-filling heuristic of baseline_greedy, but with the plaintext scale S_c
    chosen freely in [sc_min, sc_max] instead of being tied to the largest prime class.  Separates
    the gain that comes from freeing S_c (Proposition 3.7) from the gain that comes from mixing
    prime sizes."""
    bmax = max(st.classes)
    dropped = [bmax] * circuit.D
    best = None
    for S0 in range(min(st.classes), B_cb // CB + 1):
        for sc in range(sc_min, sc_max + 1):
            consts = [sc * CB] * circuit.D if circuit.kind == "hadamard" else []
            S, ok = S0 * CB, True
            for k, b in enumerate(dropped):
                S_pre, _ = circuit.step(prm, S, prm.v, 1, st.cb[b] / CB, consts[k] if consts else None)
                S = S_pre - st.cb[b]
                if S <= 0 or S + (iota + 1) * CB > B_cb - sum(st.cb[x] for x in dropped[: k + 1]):
                    ok = False
                    break
            if not ok:
                continue
            mt = _min_tail(st, S + (iota + 1) * CB)
            if mt is None or sum(st.cb[x] for x in dropped) + mt[0] > B_cb:
                continue
            ch = evaluate_chain(prm, st, circuit, dropped, mt[1], S0 * CB, iota, "greedy_sc", const_scales=consts)
            if ch.feasible and (best is None or (min(ch.final_precision, 50.0), -ch.total_cb) > (min(best.final_precision, 50.0), -best.total_cb)):
                best = ch
    return best


def baseline_seal(prm: SchemeParams, circuit: Circuit, B_cb: int, iota: int, st_seal: SizeTable,
                  scale_bits: int = 40, prime_bits: int = 40, special_bits: int = 60) -> Optional[Chain]:
    """SEAL / OpenFHE library default, e.g. SEAL's CKKS example with coefficient modulus
    {60, 40, 40, 60} and scale 2^40 at N = 8192: a fixed scale Delta = 2^40, chain primes of 40 bits
    (matching the scale, so that the scale stays constant under rescaling), a never-dropped 60-bit
    first prime and a 60-bit key-switching (``special'') prime.  Both 60-bit primes count towards the
    security budget, which applies to the full key modulus, so the chain costs D*40 + 120 bits.
    The 40- and 60-bit primes cannot be represented in our int64-exact RNS, so this baseline is
    evaluated analytically."""
    dropped = [prime_bits] * circuit.D
    tail = [special_bits, special_bits]            # never-dropped q0 and the key-switching prime
    S0 = scale_bits * CB
    consts = [] if circuit.kind == "square" else [scale_bits * CB] * circuit.D
    if sum(st_seal.cb[b] for b in dropped) + sum(st_seal.cb[b] for b in tail) > B_cb:
        return None
    return evaluate_chain(prm, st_seal, circuit, dropped, tail, S0, iota, "seal", const_scales=consts)
