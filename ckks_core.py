# -*- coding: utf-8 -*-
"""
ckks_core.py -- A compact GPU-accelerated (PyTorch, int64) implementation of the
CKKS approximate homomorphic encryption scheme in the RNS representation.

Design choices (all chosen so that every intermediate value is *exactly*
representable in a signed 64-bit integer, i.e. no hidden floating-point error
in the scheme itself):

  * Every RNS prime q satisfies q < 2^31 and q = 1 (mod 2N).  The product of
    two residues is then < 2^62 and the sum of a reduced product and a reduced
    residue is < 2^63, so int64 modular arithmetic is exact on the GPU.
  * Negacyclic NTT is realised as "twist by psi^i + cyclic NTT with omega=psi^2".
  * Rescale-to-nearest in RNS uses round(a/q) = (a - r')/q with r' the
    *centred* residue of a modulo q, followed by a CRT basis conversion.
  * Relinearisation keys are generated per level (no key modulus-switching) and
    use balanced base-2^w digits of the centred residues, which removes the
    deterministic DC term of the key-switching error.
  * Messages are real vectors of N/2 values; the CKKS canonical-embedding
    encoder/decoder is implemented with complex128 FFTs on the GPU, and the
    integer rounding of the scaled coefficients is done in exact arithmetic.

Implemented primitives: fresh (public-key) encryption, addition, ct*pt,
ct*ct (+ relinearisation), rescale, decryption, and the measurement of the
invariant noise in the canonical embedding.

Tensor convention: a polynomial in R_{Q_l} is a tensor of shape (B, L, N) with
B = batch size (B = 1 for single polynomials), L = level+1 limbs, N = degree.
Ciphertexts are stored in the NTT domain.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

# --------------------------------------------------------------------------- #
#  Number-theoretic helpers (pure Python, set-up time only)
# --------------------------------------------------------------------------- #


def is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for n < 3.3e24."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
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


def find_ntt_prime(n_bits: int, N: int, index: int = 0) -> int:
    """The `index`-th (0-based) prime q with 2^(n_bits-1) < q < 2^n_bits and q = 1 (mod 2N).

    Distinct indices give distinct primes, so a modulus chain can hold several
    primes of equal bit length.
    """
    lo, hi = 1 << (n_bits - 1), 1 << n_bits
    step = 2 * N
    k = (lo + step - 1) // step
    cnt = 0
    while True:
        q = k * step + 1
        if q >= hi:
            raise ValueError(f"no {n_bits}-bit NTT prime for N={N}")
        if is_prime(q):
            if cnt == index:
                return q
            cnt += 1
        k += 1


def _factorize(n: int) -> List[int]:
    fs, p = [], 2
    while p * p <= n:
        while n % p == 0:
            fs.append(p)
            n //= p
        p += 1
    if n > 1:
        fs.append(n)
    return fs


def primitive_root(order: int, q: int) -> int:
    """Smallest g >= 2 whose multiplicative order modulo q is exactly `order`."""
    phi = q - 1
    assert phi % order == 0
    for g in range(2, q):
        if pow(g, order, q) != 1:
            continue
        if all(pow(g, order // p, q) != 1 for p in _factorize(order)):
            return g
    raise ValueError("no primitive root")


def _bit_reverse_permutation(N: int) -> torch.Tensor:
    bits = int(math.log2(N))
    idx = torch.arange(N, dtype=torch.int64)
    rev = torch.zeros_like(idx)
    for b in range(bits):
        rev = (rev << 1) | ((idx >> b) & 1)
    return rev


# --------------------------------------------------------------------------- #
#  NTT tables for one prime
# --------------------------------------------------------------------------- #
class NTTTables:
    def __init__(self, N: int, q: int, device: torch.device):
        self.N, self.q = N, q
        assert (q - 1) % (2 * N) == 0
        psi = primitive_root(2 * N, q)          # primitive 2N-th root
        omega = psi * psi % q                   # primitive N-th root
        psi_inv = pow(psi, -1, q)
        self.fwd_tw, self.inv_tw = [], []       # stage s (half block size m = 2^s) uses w = omega^(N/2m)
        for s in range(int(math.log2(N))):
            m = 1 << s
            w = pow(omega, N // (2 * m), q)
            self.fwd_tw.append(torch.tensor([pow(w, j, q) for j in range(m)], dtype=torch.int64))
            self.inv_tw.append(torch.tensor([pow(pow(w, -1, q), j, q) for j in range(m)], dtype=torch.int64))
        self.psi = torch.tensor([pow(psi, i, q) for i in range(N)], dtype=torch.int64)
        self.psi_inv = torch.tensor([pow(psi_inv, i, q) for i in range(N)], dtype=torch.int64)
        self.n_inv = pow(N, -1, q)


# --------------------------------------------------------------------------- #
#  RNS context: prime chain q_0..q_{L-1}; level l uses limbs 0..l
# --------------------------------------------------------------------------- #
class RNSContext:
    def __init__(self, N: int, primes: Sequence[int], device: torch.device):
        self.device, self.N = device, N
        self.primes: List[int] = [int(p) for p in primes]
        self.L = len(self.primes)
        for p in self.primes:
            assert p < (1 << 31) and (p - 1) % (2 * N) == 0 and is_prime(p)
        self.q = torch.tensor(self.primes, dtype=torch.int64, device=device)  # (L,)
        tabs = [NTTTables(N, p, device) for p in self.primes]
        # stack per-limb tables so that all limbs transform together
        self.bitrev = _bit_reverse_permutation(N).to(device)
        self.fwd_tw = [torch.stack([t.fwd_tw[s] for t in tabs], 0).to(device).unsqueeze(1) for s in range(len(tabs[0].fwd_tw))]  # (L,1,m)
        self.inv_tw = [torch.stack([t.inv_tw[s] for t in tabs], 0).to(device).unsqueeze(1) for s in range(len(tabs[0].inv_tw))]
        self.psi = torch.stack([t.psi for t in tabs], 0).to(device)[None]            # (1,L,N)
        self.psi_inv = torch.stack([t.psi_inv for t in tabs], 0).to(device)[None]
        self.n_inv = torch.tensor([t.n_inv for t in tabs], dtype=torch.int64, device=device)[None, :, None]  # (1,L,1)
        # moduli Q_l and CRT constants for the rescale at every level
        self.Q = [1]
        for p in self.primes:
            self.Q.append(self.Q[-1] * p)
        self.level_bits = [int(self.Q[l + 1].bit_length() - 1) for l in range(self.L)]
        self.rescale_const: List[Optional[torch.Tensor]] = [None]
        for l in range(1, self.L):
            Ql, Qprev = self.Q[l + 1], self.Q[l]
            rows = []
            for i in range(l):
                qi = self.primes[i]
                qhat_inv = pow(Ql // qi, -1, qi)
                rows.append([(qhat_inv * (Qprev // qi)) % self.primes[j] for j in range(l)])
            self.rescale_const.append(torch.tensor(rows, dtype=torch.int64, device=device))  # (l, l)

    # ---- batched transforms over limbs (input (B, L, N); uses first L limbs) ----
    def _ntt_cyclic(self, a: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Iterative Cooley-Tukey: bit-reverse the input, then butterflies with Y twiddled first."""
        N, L, B = self.N, q.shape[0], a.shape[0]
        q4 = q[None, :, None, None]                                      # aligns with (B, L, nblocks, m)
        a = a[..., self.bitrev]
        for s in range(len(self.fwd_tw)):
            m = 1 << s
            v = a.reshape(B, L, N // (2 * m), 2, m)
            X, Y = v[..., 0, :], v[..., 1, :]
            T = (Y * self.fwd_tw[s][:L]) % q4
            a = torch.stack(((X + T) % q4, (X - T) % q4), -2).reshape(B, L, N)
        return a

    def _intt_cyclic(self, a: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Inverse cyclic NTT: the same CT structure with inverse twiddles (input bit-reversed,
        natural output order), followed by the 1/N scaling."""
        N, L, B = self.N, q.shape[0], a.shape[0]
        q4 = q[None, :, None, None]
        a = a[..., self.bitrev]
        for s in range(len(self.inv_tw)):
            m = 1 << s
            v = a.reshape(B, L, N // (2 * m), 2, m)
            X, Y = v[..., 0, :], v[..., 1, :]
            T = (Y * self.inv_tw[s][:L]) % q4
            a = torch.stack(((X + T) % q4, (X - T) % q4), -2).reshape(B, L, N)
        return (a * self.n_inv[:, :L]) % q[None, :, None]

    def ntt(self, a: torch.Tensor) -> torch.Tensor:
        q = self.q[: a.shape[-2]]
        return self._ntt_cyclic((a * self.psi[:, : q.shape[0]]) % q[None, :, None], q)

    def intt(self, a: torch.Tensor) -> torch.Tensor:
        q = self.q[: a.shape[-2]]
        a = self._intt_cyclic(a, q)
        return (a * self.psi_inv[:, : q.shape[0]]) % q[None, :, None]

    def mul(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        q = self.q[: a.shape[-2]]
        return (a * b) % q[None, :, None]

    def add(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        q = self.q[: a.shape[-2]]
        return (a + b) % q[None, :, None]

    def sub(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        q = self.q[: a.shape[-2]]
        return (a - b) % q[None, :, None]

    def scalarmul(self, a: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Multiply every coefficient of limb i by the integer c[i] (< 2^31)."""
        q = self.q[: a.shape[-2]]
        return (a * c[:, None]) % q[None, :, None]

    def rescale(self, a: torch.Tensor) -> torch.Tensor:
        """Round-to-nearest division by the last limb prime: (B,L,N)->(B,L-1,N), NTT domain in/out."""
        lvl = a.shape[-2] - 1
        if lvl == 0:
            raise ValueError("cannot rescale a single-limb polynomial")
        q, qt = self.q[: lvl + 1], self.q[:lvl]
        B = a.shape[0]
        coeff = self.intt(a)
        q_last = q[lvl]
        r = coeff[:, lvl: lvl + 1, :]                                   # residues mod q_lvl
        rc = r - q_last * (2 * r >= q_last)                            # centred residue r'
        out = torch.zeros((B, lvl, self.N), dtype=torch.int64, device=self.device)
        for i in range(lvl):
            d = (coeff[:, i: i + 1, :] - rc) % q[i]                     # (B,1,N) in [0,q_i)
            out = (out + d * self.rescale_const[lvl][i].view(1, lvl, 1)) % qt[None, :, None]
        return self.ntt(out)

    def crt_reconstruct(self, coeff: torch.Tensor) -> List[np.ndarray]:
        """Exact integer reconstruction of coefficient-domain residues (B,L,N) -> list of B object arrays (N,)."""
        lvl1, B = coeff.shape[-2], coeff.shape[0]
        Q = self.Q[lvl1]
        residues = coeff.cpu().numpy()
        basis = [((Q // p) * pow(Q // p, -1, p)) % Q for p in self.primes[:lvl1]]
        out = []
        for b in range(B):
            vals = np.zeros(self.N, dtype=object)
            for i in range(lvl1):
                vals += residues[b, i].astype(object) * basis[i]
            out.append(vals % Q)
        return out


# --------------------------------------------------------------------------- #
#  CKKS encoder for real messages: slot k <-> root zeta^(5^k mod 2N)
# --------------------------------------------------------------------------- #
class CKKSEncoder:
    def __init__(self, N: int, device: torch.device):
        self.N = N
        n = N // 2
        idx, cur = [], 1
        while len(idx) < n:
            idx.append((cur - 1) // 2)
            cur = cur * 5 % (2 * N)
        self.slot_perm = torch.tensor(idx, dtype=torch.int64, device=device)
        i = torch.arange(N, dtype=torch.float64, device=device)
        self.zeta_pos = torch.exp(1j * math.pi * i / N)      # zeta^{+i},  zeta = e^{i pi / N}
        self.zeta_neg = self.zeta_pos.conj()                # zeta^{-i}

    def inverse_embedding(self, z: torch.Tensor) -> torch.Tensor:
        """Real slots z (B,N/2) -> real coefficient vector mu of the polynomial with sigma(mu) = z.

        Slot j lives at the root zeta^(5^j mod 2N), i.e. at natural index k_j = (5^j mod 2N - 1)/2.
        For mu to have real coefficients the evaluation vector v must be conjugate-symmetric,
        v_{N-1-k} = conj(v_k), so z_j is also written at index N-1-k_j (the conjugate root).
        With v_k = mu(zeta^(2k+1)) one has  mu_i = fft(v)_i * zeta^(-i) / N."""
        B, n = z.shape[0], self.N // 2
        v = torch.zeros((B, self.N), dtype=torch.complex128, device=z.device)
        v[:, self.slot_perm] = z.to(torch.complex128)                  # scatter slots to their roots
        v[:, self.N - 1 - self.slot_perm] = z.to(torch.complex128)     # ... and to the conjugate roots
        return (torch.fft.fft(v) * self.zeta_neg[None, :] / self.N).real.contiguous()

    def evaluate(self, poly: torch.Tensor) -> torch.Tensor:
        """Canonical embedding of a real polynomial (B,N) at the slot roots -> complex (B,N/2).

        v_k = sum_i mu_i zeta^{(2k+1)i} = N * ifft(mu * zeta^i)_k, slot j reads index (5^j mod 2N -1)/2."""
        vals = torch.fft.ifft(poly.to(torch.complex128) * self.zeta_pos[None, :]) * self.N
        return vals[:, self.slot_perm]

    def slots_real(self, poly: torch.Tensor) -> torch.Tensor:
        return self.evaluate(poly).real.contiguous()

    def negacyclic_mul_float(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Exact-to-1e-15 product in R[x]/(x^N+1) for float64 polynomials (B,N) via length-2N FFT."""
        B, N = a.shape[0], self.N
        A = torch.fft.fft(a.to(torch.complex128), n=2 * N)
        Bf = torch.fft.fft(b.to(torch.complex128), n=2 * N)
        c = torch.fft.ifft(A * Bf).real
        return (c[:, :N] - c[:, N:]).contiguous()


# --------------------------------------------------------------------------- #
#  Samplers (GPU, batched)
# --------------------------------------------------------------------------- #
def sample_discrete_gaussian(shape: Tuple[int, ...], sigma: float, device, gen) -> torch.Tensor:
    """Discrete Gaussian over Z with parameter sigma (rejection-free inverse CDF), int64."""
    B = int(math.ceil(8 * sigma))
    t = torch.arange(-B, B + 1, dtype=torch.float64, device=device)
    w = torch.exp(-t * t / (2.0 * sigma * sigma))
    cdf = torch.cumsum(w, 0)
    cdf = cdf / cdf[-1]
    u = torch.rand(shape, dtype=torch.float64, device=device, generator=gen)
    return torch.searchsorted(cdf, u.reshape(-1)).reshape(shape).to(torch.int64) - B


def sample_uniform(shape: Tuple[int, ...], q: torch.Tensor, device, gen) -> torch.Tensor:
    """Uniform polynomial(s) in R_{Q}: (B,L,N) with limb i uniform in [0,q_i)."""
    B, L, N = shape
    u = torch.rand((B, L, N), dtype=torch.float64, device=device, generator=gen)
    return (u * q[:L].to(torch.float64)[None, :, None]).floor().to(torch.int64) % q[:L][None, :, None]


def sample_ternary_hamming(N: int, h: int, device, gen) -> torch.Tensor:
    """+-1 vector of length N with exactly h non-zero entries (random positions & signs)."""
    scores = torch.rand(N, dtype=torch.float64, device=device, generator=gen)
    pos = torch.topk(scores, h).indices
    signs = torch.randint(0, 2, (h,), device=device, generator=gen) * 2 - 1
    s = torch.zeros(N, dtype=torch.int64, device=device)
    s[pos] = signs
    return s


# --------------------------------------------------------------------------- #
#  Data types
# --------------------------------------------------------------------------- #
@dataclass
class Ciphertext:
    """(c0, c1) in R_{Q_level} in the NTT domain, shape (B, level+1, N)."""
    c0: torch.Tensor
    c1: torch.Tensor
    level: int
    scale: float          # the exact scale as a float (Delta)
    mu: torch.Tensor      # ideal plaintext polynomial / scale (B,N) float64 (for noise measurement)
    B: int

    @property
    def n_limbs(self) -> int:
        return self.c0.shape[-2]

    @property
    def size_bytes(self) -> int:
        return 2 * self.c0.shape[-2] * self.c0.shape[-1] * 8


@dataclass
class Plaintext:
    p: torch.Tensor       # (B, L, N) NTT domain
    level: int
    scale: float
    M: torch.Tensor       # the exact integer polynomial (B,N) as float64 (for ideal-plaintext tracking)


# --------------------------------------------------------------------------- #
#  The scheme
# --------------------------------------------------------------------------- #
class CKKS:
    def __init__(self, N: int, primes: Sequence[int], sigma: float = 3.2, h: int = 64,
                 device: Optional[torch.device] = None, seed: int = 0, w_digit: int = 11, n_digits: int = 3):
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.N, self.sigma, self.h = N, sigma, h
        self.ctx = RNSContext(N, primes, self.device)
        self.enc = CKKSEncoder(N, self.device)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)
        self.L = self.ctx.L
        self._keys_ready = False
        self.pk: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * self.L
        self.rlk: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * self.L
        self.gk: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}   # Galois keys, per (level, g)
        self.w_digit, self.n_digits = w_digit, n_digits   # balanced base-2^w digits, n per limb (n*w must exceed the limb size)

    # ---------------- key generation ----------------
    def keygen(self):
        ctx, N, L = self.ctx, self.N, self.L
        self.s_coeff_int = sample_ternary_hamming(N, self.h, self.device, self.gen)          # (N,) in {-1,0,1}
        twisted = torch.stack([(self.s_coeff_int * ctx.psi[0, i]) % ctx.q[i] for i in range(L)], 0)[None]  # (1,L,N)
        self.s_ntt = ctx._ntt_cyclic(twisted, ctx.q)[0]                                      # (L,N) NTT domain
        self._keys_ready = True

    def _pk_batch(self, level: int, B: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """B independent public keys (b = -a*s + e, a) at the given level, shape (B,L,N) each.
        Independent keys are needed for statistically sound noise measurements."""
        ctx, nl = self.ctx, level + 1
        a = ctx.ntt(sample_uniform((B, nl, self.N), ctx.q, self.device, self.gen))
        e = self._gaussian_poly_batch(nl, B)
        b = ctx.sub(e, ctx.mul(a, self.s_ntt[None, :nl]))
        return b, a

    def _gaussian_poly(self, nl: int) -> torch.Tensor:
        """One discrete-Gaussian polynomial (1,N) shared by all limbs, in the NTT domain (1,nl,N).
        (A polynomial in R_Q must have residues of the *same* integer polynomial in every limb.)"""
        e = sample_discrete_gaussian((1, self.N), self.sigma, self.device, self.gen)
        return self.ctx.ntt(e % self.ctx.q[None, :nl, None])

    def _gaussian_poly_batch(self, nl: int, B: int) -> torch.Tensor:
        """B independent discrete-Gaussian polynomials, NTT domain (B,nl,N)."""
        e = sample_discrete_gaussian((B, self.N), self.sigma, self.device, self.gen)
        return self.ctx.ntt(e[:, None, :] % self.ctx.q[None, :nl, None])

    def _pk(self, level: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Public key (b = -a*s + e, a) at the given level, generated on demand."""
        if self.pk[level] is None:
            ctx, nl = self.ctx, level + 1
            a = ctx.ntt(sample_uniform((1, nl, self.N), ctx.q, self.device, self.gen))
            e = self._gaussian_poly(nl)
            b = ctx.sub(e, ctx.mul(a, self.s_ntt[None, :nl]))
            self.pk[level] = (b, a)
        return self.pk[level]

    def _relin_key(self, level: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Relinearisation keys for c2*s^2 -> (., s) at the given level (balanced digits)."""
        if self.rlk[level] is not None:
            return self.rlk[level]
        ctx, nl, N = self.ctx, level + 1, self.N
        Ql = ctx.Q[level + 1]
        s2 = ctx.mul(self.s_ntt[None, :nl], self.s_ntt[None, :nl])            # s^2 in R_{Q_l} (NTT)
        bs, as_ = [], []
        for i in range(nl):
            qhat, qhat_inv = Ql // ctx.primes[i], pow(Ql // ctx.primes[i], -1, ctx.primes[i])
            for j in range(self.n_digits):
                Bint = (1 << (self.w_digit * j)) * qhat * qhat_inv              # exact integer constant
                bconst = torch.tensor([Bint % ctx.primes[k] for k in range(nl)], dtype=torch.int64, device=self.device)
                a = ctx.ntt(sample_uniform((1, nl, N), ctx.q, self.device, self.gen))
                e = self._gaussian_poly(nl)
                b = ctx.add(ctx.sub(e, ctx.mul(a, self.s_ntt[None, :nl])), ctx.scalarmul(s2, bconst))
                bs.append(b)
                as_.append(a)
        self.rlk[level] = (torch.cat(bs, 0), torch.cat(as_, 0))              # (n_blobs, nl, N)
        return self.rlk[level]

    # ---------------- Galois automorphisms (slot rotations) ----------------
    def _automorph_src(self, g: int):
        """Source indices and signs of X -> X^g on the coefficients modulo X^N+1:
        (sum_k a_k X^k)[X:=X^g] has coefficient  sign[j] * a[src[j]]  at position j."""
        N = self.N
        src, sgn = [0] * N, [0] * N
        for k in range(N):
            jg = (k * g) % (2 * N)
            j = jg % N
            src[j], sgn[j] = k, (-1 if jg >= N else 1)
        return (torch.tensor(src, dtype=torch.int64, device=self.device),
                torch.tensor(sgn, dtype=torch.int64, device=self.device))

    def slot_permutation(self, g: int) -> List[int]:
        """Slot map of X -> X^g: slot j of the image holds slot perm[j] of the original, where
        zeta^(g 5^j) = zeta^(5^perm[j]) (mod 2N), i.e. 5^perm[j] = g 5^j (mod 2N)."""
        N, M = self.N, 2 * self.N
        dlog = {pow(5, p, M): p for p in range(N // 2)}
        return [dlog[(g * pow(5, j, M)) % M] for j in range(N // 2)]

    def automorphism(self, ct: Ciphertext, g: int):
        """Apply X -> X^g to both ciphertext components (NTT domain, exact) and to the tracked
        plaintext polynomial; returns (c0', c1', mu').  The level and the scale do not change."""
        ctx, nl = self.ctx, ct.n_limbs
        src, sgn = self._automorph_src(g)

        def apply(t: torch.Tensor) -> torch.Tensor:
            x = ctx.intt(t)                                                  # residues in [0, q)
            y = torch.gather(x, 2, src[None, None, :].expand_as(x)) * sgn[None, None, :]
            return ctx.ntt(y % ctx.q[None, :nl, None])

        mu = torch.gather(ct.mu, 1, src[None, :].expand_as(ct.mu)) * sgn[None, :].to(torch.float64)
        return apply(ct.c0), apply(ct.c1), mu

    def _galois_key(self, level: int, g: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Key-switching keys from s(X^g) to s at the given level (balanced digits), generated on demand."""
        key = (level, g)
        if key not in self.gk:
            ctx, nl, N = self.ctx, level + 1, self.N
            Ql = ctx.Q[level + 1]
            src, sgn = self._automorph_src(g)
            s_g_coeff = torch.gather(self.s_coeff_int, 0, src) * sgn                   # s(X^g), (N,)
            twisted = torch.stack([(s_g_coeff * ctx.psi[0, i]) % ctx.q[i] for i in range(nl)], 0)[None]
            s_g = ctx._ntt_cyclic(twisted, ctx.q[:nl])[0]                                 # (nl, N) NTT domain
            bs, as_ = [], []
            for i in range(nl):
                qhat, qhat_inv = Ql // ctx.primes[i], pow(Ql // ctx.primes[i], -1, ctx.primes[i])
                for j in range(self.n_digits):
                    Bint = (1 << (self.w_digit * j)) * qhat * qhat_inv
                    bconst = torch.tensor([Bint % ctx.primes[k] for k in range(nl)], dtype=torch.int64, device=self.device)
                    a = ctx.ntt(sample_uniform((1, nl, N), ctx.q, self.device, self.gen))
                    e = self._gaussian_poly(nl)
                    b = ctx.add(ctx.sub(e, ctx.mul(a, self.s_ntt[None, :nl])), ctx.scalarmul(s_g[None], bconst))
                    bs.append(b)
                    as_.append(a)
            self.gk[key] = (torch.cat(bs, 0), torch.cat(as_, 0))
        return self.gk[key]

    def _key_switch(self, c0: torch.Tensor, c1: torch.Tensor, keys: Tuple[torch.Tensor, torch.Tensor], level: int):
        """(c0, c1) encrypting under s' -> (c0 + sum d*b, sum d*a) encrypting under s, with the balanced
        base-2^w digits d of the centred residues of c1 (exact decomposition)."""
        ctx, nl, B = self.ctx, level + 1, c1.shape[0]
        b_all, a_all = keys
        q = ctx.q[:nl]
        x_all = ctx.intt(c1)
        x_all = x_all - q[None, :, None] * (2 * x_all >= q[None, :, None])       # centred residues
        acc_b = torch.zeros((B, nl, self.N), dtype=torch.int64, device=self.device)
        acc_a = torch.zeros_like(acc_b)
        blob = 0
        for i in range(nl):
            x = x_all[:, i: i + 1, :]
            for _ in range(self.n_digits):
                half = 1 << (self.w_digit - 1)
                d = ((x + half) % (1 << self.w_digit)) - half
                x = (x - d) >> self.w_digit
                d_ntt = ctx.ntt(d % q[None, :, None])
                acc_b = ctx.add(acc_b, ctx.mul(d_ntt, b_all[blob]))
                acc_a = ctx.add(acc_a, ctx.mul(d_ntt, a_all[blob]))
                blob += 1
            assert int(x.abs().max()) == 0, "digit decomposition incomplete"
        return ctx.add(c0, acc_b), acc_a

    def rotate(self, ct: Ciphertext, r: int) -> Ciphertext:
        """Rotate the slots by r positions: Galois automorphism X -> X^g with g = 5^r mod 2N followed by
        key switching from s(X^g) to s.  Level and scale are unchanged; the noise is the automorphism
        of the input noise plus one key-switching term N v L sum_j E[d_j^2] (digits of one component)."""
        g = pow(5, r, 2 * self.N)
        c0, c1, mu = self.automorphism(ct, g)
        keys = self._galois_key(ct.level, g)
        n0, n1 = self._key_switch(c0, c1, keys, ct.level)
        return Ciphertext(n0, n1, ct.level, ct.scale, mu, ct.B)

    # ---------------- encoding ----------------
    def encode(self, z: torch.Tensor, scale_num: int, scale_den: int, level: int) -> Plaintext:
        """Encode real slots z (B,N/2) with exact scale scale_num/scale_den at the given level."""
        ctx, nl = self.ctx, level + 1
        mu = self.enc.inverse_embedding(z)                                   # (B,N) float64
        M = _exact_round_scaled(mu, scale_num, scale_den)                    # (B,N) object array of integers
        residues = np.stack([np.mod(M, p) for p in ctx.primes[:nl]], axis=1).astype(np.int64)  # (B,L,N)
        p_ntt = ctx.ntt(torch.as_tensor(residues, device=self.device))
        return Plaintext(p_ntt, level, scale_num / scale_den, M.astype(np.float64))

    # ---------------- encryption / decryption ----------------
    def encrypt(self, pt: Plaintext, independent_pk: bool = True) -> Ciphertext:
        """Public-key encryption ct = (b + M, a).  With independent_pk=True a fresh key is drawn for
        every ciphertext in the batch (default, for sound statistics); otherwise the cached key
        at that level is reused (as a real deployment would)."""
        B = pt.p.shape[0]
        if independent_pk:
            b, a = self._pk_batch(pt.level, B)
        else:
            b, a = self._pk(pt.level)
            b = b.expand(B, -1, -1)
            a = a.expand(B, -1, -1)
        c0 = self.ctx.add(b, pt.p)
        mu = torch.as_tensor(pt.M, dtype=torch.float64, device=self.device) / pt.scale
        return Ciphertext(c0, a.contiguous(), pt.level, pt.scale, mu, B)

    def decrypt_integers(self, ct: Ciphertext) -> List[np.ndarray]:
        """Exact integer polynomial c0 + c1*s mod Q_level (centred), one object array per ciphertext."""
        ctx, nl = self.ctx, ct.n_limbs
        t = ctx.add(ct.c0, ctx.mul(ct.c1, self.s_ntt[None, :nl]))
        vals = ctx.crt_reconstruct(ctx.intt(t))
        Q = ctx.Q[nl]
        return [np.where(v >= Q // 2, v - Q, v) for v in vals]

    def decrypt(self, ct: Ciphertext) -> torch.Tensor:
        """Decode to real slots (B,N/2): uses float64 reconstruction (relative error 1e-16)."""
        ints = self.decrypt_integers(ct)
        arr = np.stack([np.array([float(x) for x in v]) for v in ints], 0)
        return self.enc.slots_real(torch.as_tensor(arr, device=self.device)) / ct.scale

    def invariant_noise(self, ct: Ciphertext) -> torch.Tensor:
        """Noise polynomial e = (c0 + c1 s) - Delta*mu in the canonical embedding (B,N/2 complex).

        The subtraction is done in exact integer arithmetic (object arrays) so that
        the measurement itself introduces no floating-point error."""
        ints = self.decrypt_integers(ct)
        P = ct.mu.detach().cpu().numpy() * ct.scale
        Pr = np.array([[int(x) for x in np.round(row)] for row in P], dtype=object)
        e = np.stack([(ints[b] - Pr[b]).astype(np.float64) for b in range(ct.B)], 0)
        return self.enc.evaluate(torch.as_tensor(e, device=self.device))

    # ---------------- homomorphic operations ----------------
    def add(self, x: Ciphertext, y: Ciphertext) -> Ciphertext:
        assert x.level == y.level and x.scale == y.scale, "scales must match for addition"
        return Ciphertext(self.ctx.add(x.c0, y.c0), self.ctx.add(x.c1, y.c1), x.level, x.scale,
                          x.mu + y.mu, x.B)

    def add_plain(self, x: Ciphertext, pt: Plaintext) -> Ciphertext:
        """Add a plaintext (same scale and level); introduces no noise."""
        assert x.level == pt.level and abs(x.scale - pt.scale) <= 1e-9 * max(1.0, x.scale)
        mu = x.mu + torch.as_tensor(pt.M, dtype=torch.float64, device=self.device) / pt.scale
        return Ciphertext(self.ctx.add(x.c0, pt.p), x.c1, x.level, x.scale, mu, x.B)

    def multiply_plain(self, x: Ciphertext, pt: Plaintext) -> Ciphertext:
        assert x.level == pt.level
        mu = self.enc.negacyclic_mul_float(x.mu, torch.as_tensor(pt.M, dtype=torch.float64, device=self.device) / pt.scale)
        return Ciphertext(self.ctx.mul(x.c0, pt.p), self.ctx.mul(x.c1, pt.p), x.level, x.scale * pt.scale, mu, x.B)

    def _relinearize(self, c0: torch.Tensor, c1: torch.Tensor, c2: torch.Tensor, level: int):
        """(c0, c1, c2) -> (c0 + sum d*b, c1 + sum d*a) with balanced base-2^w digits of c2."""
        ctx, nl, B = self.ctx, level + 1, c2.shape[0]
        b_all, a_all = self._relin_key(level)
        q = ctx.q[:nl]
        x_all = ctx.intt(c2)
        x_all = x_all - q[None, :, None] * (2 * x_all >= q[None, :, None])       # centred residues
        acc_b = torch.zeros((B, nl, self.N), dtype=torch.int64, device=self.device)
        acc_a = torch.zeros_like(acc_b)
        blob = 0
        for i in range(nl):
            x = x_all[:, i: i + 1, :]                                          # (B,1,N) working copy
            for _ in range(self.n_digits):
                half = 1 << (self.w_digit - 1)
                d = ((x + half) % (1 << self.w_digit)) - half                 # balanced digit in [-half, half)
                x = (x - d) >> self.w_digit                                    # exact: (x - d) divisible by 2^w
                d_ntt = ctx.ntt(d % q[None, :, None])                           # same integer digit for every limb
                acc_b = ctx.add(acc_b, ctx.mul(d_ntt, b_all[blob]))
                acc_a = ctx.add(acc_a, ctx.mul(d_ntt, a_all[blob]))
                blob += 1
            assert int(x.abs().max()) == 0, "digit decomposition incomplete"
        return ctx.add(c0, acc_b), ctx.add(c1, acc_a)

    def multiply(self, x: Ciphertext, y: Ciphertext) -> Ciphertext:
        """ct*ct at the same level, followed by relinearisation (no rescale)."""
        assert x.level == y.level
        ctx = self.ctx
        c0 = ctx.mul(x.c0, y.c0)
        c1 = ctx.add(ctx.mul(x.c0, y.c1), ctx.mul(x.c1, y.c0))
        c2 = ctx.mul(x.c1, y.c1)
        r0, r1 = self._relinearize(c0, c1, c2, x.level)
        mu = self.enc.negacyclic_mul_float(x.mu, y.mu)
        return Ciphertext(r0, r1, x.level, x.scale * y.scale, mu, x.B)

    def rescale(self, x: Ciphertext) -> Ciphertext:
        q = self.ctx.primes[x.level]
        return Ciphertext(self.ctx.rescale(x.c0), self.ctx.rescale(x.c1), x.level - 1, x.scale / q, x.mu, x.B)


# --------------------------------------------------------------------------- #
#  Exact rounding of a scaled float64 vector: round(mu * num / den) with Python ints
# --------------------------------------------------------------------------- #
def _exact_round_scaled(mu: torch.Tensor, num: int, den: int) -> np.ndarray:
    m = mu.detach().cpu().numpy()
    B, N = m.shape
    out = np.empty((B, N), dtype=object)
    for b in range(B):
        row = m[b]
        for i in range(N):
            p, q = float(row[i]).as_integer_ratio()          # mu = p / 2^k exactly
            n_, d_ = p * num, q * den
            # round half up: floor((2n + d) / 2d) with Python floor division
            out[b, i] = (2 * n_ + d_) // (2 * d_)
    return out
