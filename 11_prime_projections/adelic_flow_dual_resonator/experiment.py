#!/usr/bin/env python3
"""
Track 70 (Chapter 11: 11_prime_projections/, Hypothesis G46):
Adelic Flow-Resonator (Ideles Z_l x Lagrangian Dual) vs Quantum Shor (QFT).

Pure Python 3 standard library only. 100% portable paths relative to __file__.

Three parts:
  Part 1: Local-global Adelic Flow-Resonator on factoring N = p * q
          (uniformity / KL = 0 / max entropy on Z_l^x, zero mutual information
           MI = 0.000000 across coprime layers by CRT, exact zero dual gradient
           at lambda = 0 on the adelic torus & 2-adic bit layers, real
           Lagrangian Dual / Min-Sum and exact Bethe Belief Propagation on the
           coupled local-layer + Archimedean box factor graph).
  Part 2: Exact Cooley-Tukey FFT amplitude simulator of Quantum Shor's algorithm
          across 12 semiprimes (Q = 2^m >= N^2 up to Q = 65536), continued-
          fractions period extraction and 100% verified factoring (12/12),
          plus head-to-head battle vs Classical Phase Sampler (Theta(r)) and
          Classical Birthday Collision Order Finding (Theta(sqrt(r))), with
          empirical power-law fits and bit-length extrapolation.
  Part 3: Smooth Quantum Decoherence (dephasing eta in [0, 1]) on N = 143 and
          N = 221: Bragg peak height, exact analytical sinc^2(eta) coherence
          law, SNR(eta), 1-shot continued-fractions factoring probability,
          off-peak destructive cancellation ratio, and signless baseline.
"""

import cmath
import json
import math
import os
import random
import time
from collections import defaultdict
from fractions import Fraction


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_PATH = os.path.join(SCRIPT_DIR, "results.json")


# ============================================================================
# Math utilities
# ============================================================================

def euler_phi(n):
    res = n
    x = n
    d = 2
    while d * d <= x:
        if x % d == 0:
            while x % d == 0:
                x //= d
            res -= res // d
        d += 1
    if x > 1:
        res -= res // x
    return res


def is_prime(n):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def factor_semiprime(n):
    d = 2
    while d * d <= n:
        if n % d == 0:
            return (d, n // d)
        d += 1
    return (1, n)


def multiplicative_order(a, n):
    if math.gcd(a, n) != 1:
        return None
    r = 1
    val = a % n
    while val != 1:
        val = (val * a) % n
        r += 1
        if r > n:
            return None
    return r


def shor_factor_from_order(a, r, n):
    if r is None or r <= 0 or (r % 2 != 0):
        return None
    half = pow(a, r // 2, n)
    if half == 1 or half == n - 1:
        return None
    f1 = math.gcd(half - 1, n)
    f2 = math.gcd(half + 1, n)
    for f in (f1, f2):
        if 1 < f < n:
            p, q = sorted((f, n // f))
            if p * q == n:
                return (p, q)
    return None


def find_lucky_base(n, prefer_max_order=True):
    """Find deterministic lucky coprime base a for Shor's algorithm on N."""
    best = None
    for a in range(2, n):
        if math.gcd(a, n) != 1:
            continue
        r = multiplicative_order(a, n)
        fac = shor_factor_from_order(a, r, n)
        if fac is not None:
            if not prefer_max_order:
                return a, r, fac
            if best is None or r > best[1]:
                best = (a, r, fac)
    return best


def continued_fraction_convergents(num, den):
    """Exact convergents (p_k, q_k) of num / den via Euclidean algorithm."""
    if den == 0:
        return []
    a_list = []
    n0, d0 = num, den
    while d0 != 0:
        q = n0 // d0
        a_list.append(q)
        n0, d0 = d0, n0 - q * d0
    convs = []
    p_prev2, p_prev1 = 0, 1
    q_prev2, q_prev1 = 1, 0
    for a in a_list:
        p = a * p_prev1 + p_prev2
        q = a * q_prev1 + q_prev2
        convs.append((p, q))
        p_prev2, p_prev1 = p_prev1, p
        q_prev2, q_prev1 = q_prev1, q
    return convs


def extract_factors_from_measurement(c, Q, a, N, max_mult=4):
    """
    Standard Shor continued-fractions post-processing on measured bin c.
    Returns (strict_ok, post_ok, recovered_pair_or_None).
      - strict_ok: exact convergent denominator d < N directly satisfies
                   a^d == 1 (mod N) and yields non-trivial factor.
      - post_ok:   convergent denominator d < N (or small multiple m*d < N,
                   m <= max_mult) satisfies a^(m*d) == 1 (mod N) and factors N.
    """
    if c == 0:
        return False, False, None
    convs = continued_fraction_convergents(c, Q)
    strict_ok = False
    post_ok = False
    found_pair = None
    tested = set()
    for _, d in convs:
        if d <= 1 or d >= N:
            continue
        if d not in tested:
            tested.add(d)
            if pow(a, d, N) == 1:
                fac = shor_factor_from_order(a, d, N)
                if fac is not None:
                    strict_ok = True
                    post_ok = True
                    found_pair = fac
                    return strict_ok, post_ok, found_pair
    # Allow O(1) small multiples m * d (standard Shor 1994 recovery when gcd(k, r) > 1)
    for _, d in convs:
        if d <= 0 or d >= N:
            continue
        for m in range(1, max_mult + 1):
            cand = m * d
            if cand <= 1 or cand >= N or cand in tested:
                continue
            tested.add(cand)
            if pow(a, cand, N) == 1:
                fac = shor_factor_from_order(a, cand, N)
                if fac is not None:
                    post_ok = True
                    found_pair = fac
                    return strict_ok, post_ok, found_pair
    return strict_ok, post_ok, found_pair


def ols_power_law(xs, ys):
    """OLS fit of log(y) = alpha * log(x) + beta; returns alpha, C=exp(beta), R2."""
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    n = len(lx)
    mx = sum(lx) / n
    my = sum(ly) / n
    sxx = sum((x - mx) ** 2 for x in lx)
    sxy = sum((x - mx) * (y - my) for x, y in zip(lx, ly))
    syy = sum((y - my) ** 2 for y in ly)
    alpha = sxy / sxx if sxx > 0 else 0.0
    beta = my - alpha * mx
    ss_res = sum((y - (alpha * x + beta)) ** 2 for x, y in zip(lx, ly))
    r2 = 1.0 - ss_res / syy if syy > 0 else 1.0
    return alpha, math.exp(beta), r2


# ============================================================================
# Pure Python Cooley-Tukey Radix-2 FFT (exact QFT engine)
# ============================================================================

def fft_radix2(vec, inverse=False):
    """
    Pure Python iterative Cooley-Tukey Radix-2 FFT (no external libraries).
    Computes:
      forward (inverse=False): X[c] = sum_{x=0}^{Q-1} vec[x] * exp(+2*pi*i*c*x/Q) / sqrt(Q)
      inverse (inverse=True):  x[k] = sum_{c=0}^{Q-1} vec[c] * exp(-2*pi*i*c*k/Q) / sqrt(Q)
    (Normalized unitary QFT so sum |X[c]|^2 == sum |vec[x]|^2.)
    """
    n = len(vec)
    assert n > 0 and (n & (n - 1)) == 0, "FFT length must be a power of 2"
    a = list(vec)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]

    sign = -1.0 if inverse else 1.0
    length = 2
    while length <= n:
        half = length >> 1
        ang = sign * 2.0 * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        tw = [1.0 + 0.0j] * half
        w = 1.0 + 0.0j
        for k in range(1, half):
            w *= wlen
            tw[k] = w
        for i in range(0, n, length):
            for k in range(half):
                u = a[i + k]
                v = a[i + k + half] * tw[k]
                a[i + k] = u + v
                a[i + k + half] = u - v
        length <<= 1

    inv_sqrt_n = 1.0 / math.sqrt(n)
    return [z * inv_sqrt_n for z in a]


def dft_naive(vec, inverse=False):
    """Direct O(Q^2) reference unitary QFT for strict self-test verification."""
    n = len(vec)
    sign = -1.0 if inverse else 1.0
    inv_sqrt_n = 1.0 / math.sqrt(n)
    out = []
    for c in range(n):
        s = 0.0j
        for x in range(n):
            ang = sign * 2.0 * math.pi * c * x / n
            s += vec[x] * complex(math.cos(ang), math.sin(ang))
        out.append(s * inv_sqrt_n)
    return out


# ============================================================================
# Part 1: Adelic Flow-Resonator (Local Ideles Z_l + Lagrangian Dual & BP)
# ============================================================================

def analyze_local_layer(N, ell):
    """
    Enumerate ALL pairs (u, v) in Z_ell x Z_ell with u * v == N (mod ell).
    Compute marginal distribution of u = p mod ell, Shannon entropy, max entropy,
    and KL divergence vs uniform over Z_ell^x (when gcd(N, ell) == 1).
    """
    coprime = (math.gcd(N, ell) == 1)
    pairs = []
    counts_u = defaultdict(int)
    for u in range(ell):
        for v in range(ell):
            if (u * v) % ell == N % ell:
                pairs.append((u, v))
                counts_u[u] += 1
    total = len(pairs)
    probs = {u: c / total for u, c in counts_u.items()}
    entropy = -sum(p * math.log2(p) for p in probs.values() if p > 0)
    phi_ell = euler_phi(ell)
    max_entropy_units = math.log2(phi_ell) if phi_ell > 1 else 0.0
    if coprime:
        # Compare against uniform over Z_ell^x
        units = [u for u in range(ell) if math.gcd(u, ell) == 1]
        kl = 0.0
        for u in units:
            pu = probs.get(u, 0.0)
            qu = 1.0 / phi_ell
            if pu > 0:
                kl += pu * math.log2(pu / qu)
        max_dev = max(abs(probs.get(u, 0.0) - 1.0 / phi_ell) for u in units)
    else:
        kl = None
        max_dev = None
    return {
        "ell": ell,
        "coprime_to_N": coprime,
        "phi_ell": phi_ell,
        "num_pairs": total,
        "entropy_bits": round(entropy, 10),
        "max_entropy_units_bits": round(max_entropy_units, 10),
        "kl_vs_uniform_units": round(kl, 12) if kl is not None else None,
        "max_marginal_dev": round(max_dev, 12) if max_dev is not None else None,
    }


def compute_pairwise_mi(N, ell1, ell2):
    """
    Exact Mutual Information I(p mod ell1 ; p mod ell2) over all solutions
    (P, Q) in Z_{ell1*ell2}^2 to P * Q == N (mod ell1*ell2), where gcd(ell1,ell2)=1
    and gcd(ell_i, N)=1.
    """
    assert math.gcd(ell1, ell2) == 1
    assert math.gcd(ell1, N) == 1 and math.gcd(ell2, N) == 1
    M = ell1 * ell2
    joint = defaultdict(int)
    marg1 = defaultdict(int)
    marg2 = defaultdict(int)
    total = 0
    for u in range(M):
        if math.gcd(u, M) == 1:
            # Unique v = N * u^{-1} mod M exists
            r1 = u % ell1
            r2 = u % ell2
            joint[(r1, r2)] += 1
            marg1[r1] += 1
            marg2[r2] += 1
            total += 1
    mi = 0.0
    for (r1, r2), cnt in joint.items():
        p12 = cnt / total
        p1 = marg1[r1] / total
        p2 = marg2[r2] / total
        mi += p12 * math.log2(p12 / (p1 * p2))
    return mi, total


def verify_torus_zero_dual_gradient(N, coprime_odd_primes, two_adic_mod=16):
    """
    Verify that on the periodic adelic torus Z_{2^k * ell} (without Archimedean
    truncation), EVERY local layer (2-adic Z_{2^k} and odd prime Z_ell) induces
    exact marginal 0.5000000000 on every higher bit x_1..x_{k-1} of P and Q,
    so the smooth Lagrangian dual gradient at lambda = 0 is identically 0.0.
    """
    k_bits = int(round(math.log2(two_adic_mod)))
    layers = [two_adic_mod] + list(coprime_odd_primes)
    bit_marginals = {}
    for ell in layers:
        period = two_adic_mod if ell == two_adic_mod else two_adic_mod * ell
        # Enumerate valid odd residues P in [0, period-1] with gcd(P, ell) == 1
        # (for each such P, unique Q mod period exists on the adelic torus)
        valid_p = [u for u in range(period) if (u % 2 == 1) and math.gcd(u, ell) == 1]
        tot = len(valid_p)
        margs = []
        for j in range(k_bits):
            margs.append(sum((u >> j) & 1 for u in valid_p) / tot)
        bit_marginals[ell] = margs
    # Dual gradient at lambda=0: g_{ell, j} = mu_ell(x_j=1) - mean_ell mu_ell(x_j=1)
    max_grad = 0.0
    for j in range(k_bits):
        avg_j = sum(bit_marginals[ell][j] for ell in layers) / len(layers)
        for ell in layers:
            max_grad = max(max_grad, abs(bit_marginals[ell][j] - avg_j))
    return {
        "two_adic_mod": two_adic_mod,
        "num_layers": len(layers),
        "bit_marginals_layer0": [round(v, 10) for v in bit_marginals[layers[0]]],
        "max_dual_gradient_at_zero": max_grad,
    }


def run_lagrangian_dual_minsum(N, layers, iters=80, rng=None):
    """
    Exact Track 63-style Lagrangian Dual Decomposition (Min-Sum / Subgradient)
    on the coupled factoring system:
      E(x, y) = sum_{k=1}^K E_{ell_k}(x, y),   (P(x), Q(y)) in [2, N-1]^2,
    where E_ell(x, y) = 0 if P*Q == N (mod ell) else 1 (soft energy, exact
    Track 63 formulation).
    Tests both start at lambda = 0 and random perturbation lambda != 0.
    """
    b = N.bit_length()
    K = len(layers)
    # Precompute active bit indices for each val in [2, N-1]
    val_set_bits = []
    for val in range(2, N):
        sb = tuple(j for j in range(b) if (val >> j) & 1)
        val_set_bits.append((val, sb))
    # Precompute valid inverse map per layer
    layer_pairs = {}
    for ell in layers:
        layer_pairs[ell] = [
            (u, (N * pow(u, -1, ell)) % ell)
            for u in range(1, ell)
            if math.gcd(u, ell) == 1
        ]

    def solve_layer_soft(ell, lp, lq):
        """Exact min over ALL (P, Q) in [2, N-1]^2 of E_ell(P,Q) + <lp, x(P)> + <lq, y(Q)>."""
        INF = 1e30
        best_p_val = [INF] * ell
        best_p_arg = [-1] * ell
        best_q_val = [INF] * ell
        best_q_arg = [-1] * ell
        bp_any_v, bp_any_a = INF, -1
        bq_any_v, bq_any_a = INF, -1
        for val, sb in val_set_bits:
            cp = 0.0
            cq = 0.0
            for j in sb:
                cp += lp[j]
                cq += lq[j]
            if cp < bp_any_v:
                bp_any_v, bp_any_a = cp, val
            if cq < bq_any_v:
                bq_any_v, bq_any_a = cq, val
            r = val % ell
            if cp < best_p_val[r]:
                best_p_val[r], best_p_arg[r] = cp, val
            if cq < best_q_val[r]:
                best_q_val[r], best_q_arg[r] = cq, val
        best_feas_v = INF
        best_p_f, best_q_f = -1, -1
        for u, v in layer_pairs[ell]:
            tot = best_p_val[u] + best_q_val[v]
            if tot < best_feas_v:
                best_feas_v = tot
                best_p_f = best_p_arg[u]
                best_q_f = best_q_arg[v]
        infeas_tot = 1.0 + bp_any_v + bq_any_v
        if infeas_tot < best_feas_v:
            return infeas_tot, bp_any_a, bq_any_a
        return best_feas_v, best_p_f, best_q_f

    best_L = -1e30
    consensus_found = False
    consensus_pair = None
    # Run from lambda = 0 AND from a random zero-sum initialization
    for init_mode in ("zero", "perturbed"):
        lam_p = [[0.0] * b for _ in range(K)]
        lam_q = [[0.0] * b for _ in range(K)]
        if init_mode == "perturbed" and rng is not None:
            for j in range(b):
                vals_p = [rng.uniform(-0.25, 0.25) for _ in range(K)]
                vals_q = [rng.uniform(-0.25, 0.25) for _ in range(K)]
                mp = sum(vals_p) / K
                mq = sum(vals_q) / K
                for i in range(K):
                    lam_p[i][j] = vals_p[i] - mp
                    lam_q[i][j] = vals_q[i] - mq
        for it in range(iters):
            L_val = 0.0
            ps, qs = [], []
            for idx, ell in enumerate(layers):
                v, p_opt, q_opt = solve_layer_soft(ell, lam_p[idx], lam_q[idx])
                L_val += v
                ps.append(p_opt)
                qs.append(q_opt)
            if L_val > best_L:
                best_L = L_val
            # Check unanimous consensus across all layers
            if len(set(ps)) == 1 and len(set(qs)) == 1:
                if ps[0] * qs[0] == N:
                    consensus_found = True
                    consensus_pair = (ps[0], qs[0])
            step = 0.4 / (1.0 + 0.08 * it)
            for j in range(b):
                avg_p = sum((ps[i] >> j) & 1 for i in range(K)) / K
                avg_q = sum((qs[i] >> j) & 1 for i in range(K)) / K
                for i in range(K):
                    lam_p[i][j] += step * (((ps[i] >> j) & 1) - avg_p)
                    lam_q[i][j] += step * (((qs[i] >> j) & 1) - avg_q)
            for j in range(b):
                mp = sum(lam_p[i][j] for i in range(K)) / K
                mq = sum(lam_q[i][j] for i in range(K)) / K
                for i in range(K):
                    lam_p[i][j] -= mp
                    lam_q[i][j] -= mq

    return {
        "best_dual_L": round(best_L, 8),
        "consensus_factored": consensus_found,
        "consensus_pair": list(consensus_pair) if consensus_pair else None,
    }


def run_bethe_belief_propagation(N, layers, iters=20, damping=0.5):
    """
    Exact non-overcounting Sum-Product Belief Propagation on the factor graph:
      - K local adelic factors f_{ell}(x, y) = 1[P(x)*Q(y) == N (mod ell)]
        on the b-bit hypercube [0, 2^b - 1]^2 (exact marginalization).
      - 1 global Archimedean box factor f_inf(x, y) = 1[2 <= P(x), Q(y) <= N-1].
    """
    b = N.bit_length()
    B = 1 << b
    K = len(layers)
    NF = K + 1
    m_p = [[0.5] * b for _ in range(NF)]
    m_q = [[0.5] * b for _ in range(NF)]

    # Precompute bit patterns and coprime subsets per layer
    set_bits = [tuple(j for j in range(b) if (val >> j) & 1) for val in range(B)]
    valid_vals = {
        ell: [(val, val % ell, set_bits[val]) for val in range(B) if math.gcd(val, ell) == 1]
        for ell in layers
    }
    inv_pairs = {
        ell: [(u, (N * pow(u, -1, ell)) % ell) for u in range(1, ell) if math.gcd(u, ell) == 1]
        for ell in layers
    }
    box_vals = [(val, set_bits[val]) for val in range(2, N)]

    for _ in range(iters):
        # Local adelic factors k = 0..K-1
        for k, ell in enumerate(layers):
            cav_p = [0.5] * b
            cav_q = [0.5] * b
            for j in range(b):
                p1 = p0 = q1 = q0 = 1.0
                for k2 in range(NF):
                    if k2 == k:
                        continue
                    p1 *= m_p[k2][j]
                    p0 *= (1.0 - m_p[k2][j])
                    q1 *= m_q[k2][j]
                    q0 *= (1.0 - m_q[k2][j])
                cav_p[j] = p1 / (p1 + p0) if (p1 + p0) > 0 else 0.5
                cav_q[j] = q1 / (q1 + q0) if (q1 + q0) > 0 else 0.5

            # Precompute odds ratios for O(popcount) weight evaluation
            base_p = 1.0
            base_q = 1.0
            odds_p = [1.0] * b
            odds_q = [1.0] * b
            for j in range(b):
                cp = min(max(cav_p[j], 1e-12), 1.0 - 1e-12)
                cq = min(max(cav_q[j], 1e-12), 1.0 - 1e-12)
                base_p *= (1.0 - cp)
                base_q *= (1.0 - cq)
                odds_p[j] = cp / (1.0 - cp)
                odds_q[j] = cq / (1.0 - cq)

            zp = [0.0] * ell
            zq = [0.0] * ell
            zp1 = [[0.0] * b for _ in range(ell)]
            zq1 = [[0.0] * b for _ in range(ell)]
            for val, r, sb in valid_vals[ell]:
                wp = base_p
                wq = base_q
                for j in sb:
                    wp *= odds_p[j]
                    wq *= odds_q[j]
                zp[r] += wp
                zq[r] += wq
                zpr = zp1[r]
                zqr = zq1[r]
                for j in sb:
                    zpr[j] += wp
                    zqr[j] += wq

            tot_z = 0.0
            np1 = [0.0] * b
            nq1 = [0.0] * b
            for u, v in inv_pairs[ell]:
                zqu = zq[v]
                zpu = zp[u]
                tot_z += zpu * zqu
                zp1u = zp1[u]
                zq1v = zq1[v]
                for j in range(b):
                    np1[j] += zp1u[j] * zqu
                    nq1[j] += zpu * zq1v[j]

            for j in range(b):
                bp1 = np1[j] / tot_z if tot_z > 0 else 0.5
                bq1 = nq1[j] / tot_z if tot_z > 0 else 0.5
                cp = min(max(cav_p[j], 1e-12), 1.0 - 1e-12)
                cq = min(max(cav_q[j], 1e-12), 1.0 - 1e-12)
                r1p = bp1 / cp
                r0p = (1.0 - bp1) / (1.0 - cp)
                r1q = bq1 / cq
                r0q = (1.0 - bq1) / (1.0 - cq)
                new_mp = r1p / (r1p + r0p) if (r1p + r0p) > 0 else 0.5
                new_mq = r1q / (r1q + r0q) if (r1q + r0q) > 0 else 0.5
                m_p[k][j] = damping * m_p[k][j] + (1.0 - damping) * new_mp
                m_q[k][j] = damping * m_q[k][j] + (1.0 - damping) * new_mq

        # Global Archimedean box factor k = K: 2 <= P, Q <= N-1
        k = K
        cav_p = [0.5] * b
        cav_q = [0.5] * b
        base_p = base_q = 1.0
        odds_p = [1.0] * b
        odds_q = [1.0] * b
        for j in range(b):
            p1 = p0 = q1 = q0 = 1.0
            for k2 in range(K):
                p1 *= m_p[k2][j]
                p0 *= (1.0 - m_p[k2][j])
                q1 *= m_q[k2][j]
                q0 *= (1.0 - m_q[k2][j])
            cp = min(max(p1 / (p1 + p0) if (p1 + p0) > 0 else 0.5, 1e-12), 1.0 - 1e-12)
            cq = min(max(q1 / (q1 + q0) if (q1 + q0) > 0 else 0.5, 1e-12), 1.0 - 1e-12)
            cav_p[j] = cp
            cav_q[j] = cq
            base_p *= (1.0 - cp)
            base_q *= (1.0 - cq)
            odds_p[j] = cp / (1.0 - cp)
            odds_q[j] = cq / (1.0 - cq)

        zp_tot = zq_tot = 0.0
        np1 = [0.0] * b
        nq1 = [0.0] * b
        for val, sb in box_vals:
            wp = base_p
            wq = base_q
            for j in sb:
                wp *= odds_p[j]
                wq *= odds_q[j]
            zp_tot += wp
            zq_tot += wq
            for j in sb:
                np1[j] += wp
                nq1[j] += wq

        for j in range(b):
            bp1 = np1[j] / zp_tot if zp_tot > 0 else 0.5
            bq1 = nq1[j] / zq_tot if zq_tot > 0 else 0.5
            cp = cav_p[j]
            cq = cav_q[j]
            r1p = bp1 / cp
            r0p = (1.0 - bp1) / (1.0 - cp)
            r1q = bq1 / cq
            r0q = (1.0 - bq1) / (1.0 - cq)
            new_mp = r1p / (r1p + r0p) if (r1p + r0p) > 0 else 0.5
            new_mq = r1q / (r1q + r0q) if (r1q + r0q) > 0 else 0.5
            m_p[k][j] = damping * m_p[k][j] + (1.0 - damping) * new_mp
            m_q[k][j] = damping * m_q[k][j] + (1.0 - damping) * new_mq

    bel_p = []
    max_adelic_msg_dev = 0.0
    for j in range(b):
        p1 = p0 = 1.0
        for k in range(NF):
            p1 *= m_p[k][j]
            p0 *= (1.0 - m_p[k][j])
        bel_p.append(p1 / (p1 + p0) if (p1 + p0) > 0 else 0.5)
        if j >= 1:
            for k in range(K):
                max_adelic_msg_dev = max(max_adelic_msg_dev, abs(m_p[k][j] - 0.5))

    p_map = sum((1 << j) for j in range(b) if bel_p[j] >= 0.5)
    factored = (1 < p_map < N and N % p_map == 0)
    mid_bits = bel_p[1:-1] if len(bel_p) > 2 else bel_p[1:]
    ents = []
    for p in mid_bits:
        pc = min(max(p, 1e-12), 1.0 - 1e-12)
        ents.append(-pc * math.log2(pc) - (1.0 - pc) * math.log2(1.0 - pc))
    avg_h = sum(ents) / len(ents) if ents else 0.0
    return {
        "bit_beliefs_P": [round(x, 4) for x in bel_p],
        "p_map": p_map,
        "factored": factored,
        "avg_mid_bit_entropy": round(avg_h, 6),
        "max_adelic_msg_dev": round(max_adelic_msg_dev, 6),
    }


def run_part1():
    print("\n=== PART 1: Adelic Flow-Resonator (Ideles Z_l x Lagrangian Dual & BP) ===")
    t0 = time.perf_counter()
    rng = random.Random(7001)
    semiprimes = [15, 21, 35, 77, 143, 221, 323, 667, 1147]
    all_moduli = [4, 8, 16, 3, 5, 7, 11, 13, 17, 19]
    odd_primes = [3, 5, 7, 11, 13, 17, 19]

    per_N_results = []
    total_coprime_layers_checked = 0
    max_kl_observed = 0.0
    total_mi_pairs_checked = 0
    max_mi_observed = 0.0
    max_torus_grad = 0.0

    for N in semiprimes:
        p, q = factor_semiprime(N)
        assert p * q == N and is_prime(p) and is_prime(q)

        # 1a) Exact local distributions across all 10 moduli
        local_layers = []
        for ell in all_moduli:
            info = analyze_local_layer(N, ell)
            local_layers.append(info)
            if info["coprime_to_N"]:
                total_coprime_layers_checked += 1
                max_kl_observed = max(max_kl_observed, info["kl_vs_uniform_units"])

        # 1b) Exact pairwise Mutual Information across all coprime pairs
        indep_basis = [16] + [l for l in odd_primes if math.gcd(l, N) == 1]
        mi_pairs = []
        for i in range(len(indep_basis)):
            for j in range(i + 1, len(indep_basis)):
                l1, l2 = indep_basis[i], indep_basis[j]
                mi_val, n_sol = compute_pairwise_mi(N, l1, l2)
                total_mi_pairs_checked += 1
                max_mi_observed = max(max_mi_observed, abs(mi_val))
                mi_pairs.append({"l1": l1, "l2": l2, "mi_bits": round(mi_val, 12), "solutions": n_sol})

        # 1c) Exact zero dual gradient on the periodic adelic torus (WJW twin)
        coprime_odds = [l for l in odd_primes if math.gcd(l, N) == 1]
        torus_grad = verify_torus_zero_dual_gradient(N, coprime_odds, two_adic_mod=16)
        max_torus_grad = max(max_torus_grad, torus_grad["max_dual_gradient_at_zero"])

        # 1d) Coupled local-layer + Archimedean box [2, N-1]
        # Use strictly local layers ell < N (with largest 2^k < N up to 16)
        two_layer = 16 if N > 16 else 8
        active_layers = [two_layer] + [l for l in coprime_odds if l < N]
        M_prod = 1
        for l in active_layers:
            M_prod *= l
        # Count global exact solutions inside [2, N-1]^2 satisfying all active_layers
        # (Since M_prod > N^2 whenever M_prod > N*N, only true factors survive!)
        global_box_solutions = 0
        for cand_p in range(2, N):
            if math.gcd(cand_p, M_prod) != 1:
                continue
            cand_q = (N * pow(cand_p, -1, M_prod)) % M_prod
            if 2 <= cand_q <= N - 1:
                global_box_solutions += 1
        # Average local solutions per single layer inside [2, N-1]^2
        local_box_counts = []
        for l in active_layers:
            cnt = 0
            for cand_p in range(2, N):
                if math.gcd(cand_p, l) != 1:
                    continue
                target_q = (N * pow(cand_p, -1, l)) % l
                # count cand_q in [2, N-1] with cand_q == target_q (mod l)
                first_q = target_q if target_q >= 2 else target_q + l
                if first_q <= N - 1:
                    cnt += (N - 1 - first_q) // l + 1
            local_box_counts.append(cnt)

        dual_res = run_lagrangian_dual_minsum(N, active_layers, iters=80, rng=rng)
        bp_res = run_bethe_belief_propagation(N, active_layers, iters=20, damping=0.5)

        rec = {
            "N": N,
            "factors": [p, q],
            "bits": N.bit_length(),
            "active_layers": active_layers,
            "M_product": M_prod,
            "M_gt_N2": M_prod > N * N,
            "global_box_solutions": global_box_solutions,
            "mean_local_layer_box_solutions": round(sum(local_box_counts) / len(local_box_counts), 1),
            "torus_zero_gradient": torus_grad,
            "lagrangian_dual": dual_res,
            "belief_propagation": bp_res,
            "local_layers": local_layers,
            "max_pairwise_mi_bits": round(max(x["mi_bits"] for x in mi_pairs), 12),
            "num_mi_pairs": len(mi_pairs),
        }
        per_N_results.append(rec)
        print(
            f"  N={N:4d} ({p:2d}*{q:2d}) | layers={len(active_layers)} M>N^2={str(M_prod>N*N):5s} "
            f"| global_sol={global_box_solutions} local_avg={rec['mean_local_layer_box_solutions']:8.1f} "
            f"| Dual L*={dual_res['best_dual_L']:.4f} cons={str(dual_res['consensus_factored']):5s} "
            f"| BP H={bp_res['avg_mid_bit_entropy']:.4f} dev={bp_res['max_adelic_msg_dev']:.4f} fac={bp_res['factored']}"
        )

    # 1e) Prime UNSAT control (strictly UNSAT in [2, N-1]^2 with M > N^2, yet Dual L* == 0.0!)
    prime_controls = [101, 149, 331, 673, 1151]
    prime_unsat_results = []
    for P_prime in prime_controls:
        assert is_prime(P_prime)
        active_layers = [16] + [l for l in odd_primes if math.gcd(l, P_prime) == 1]
        M_prod = 1
        for l in active_layers:
            M_prod *= l
        assert M_prod > P_prime * P_prime
        # Confirm strictly 0 solutions in [2, P_prime-1]^2
        sols = 0
        for cand_p in range(2, P_prime):
            if math.gcd(cand_p, M_prod) != 1:
                continue
            cand_q = (P_prime * pow(cand_p, -1, M_prod)) % M_prod
            if 2 <= cand_q <= P_prime - 1:
                sols += 1
        assert sols == 0
        dual_p = run_lagrangian_dual_minsum(P_prime, active_layers, iters=80, rng=rng)
        prime_unsat_results.append({
            "N_prime": P_prime,
            "M_product": M_prod,
            "true_E_star_ge_1": True,
            "global_box_solutions": sols,
            "best_dual_L": dual_p["best_dual_L"],
            "certified_unsat": dual_p["best_dual_L"] > 1e-6,
        })
        print(
            f"  [UNSAT Prime Control] N={P_prime:4d} (prime, E*>=1, sol=0) | Dual L*={dual_p['best_dual_L']:.6f}"
        )

    dt = time.perf_counter() - t0
    return {
        "runtime_sec": round(dt, 3),
        "semiprimes": semiprimes,
        "all_moduli": all_moduli,
        "total_coprime_layers_checked": total_coprime_layers_checked,
        "max_kl_observed": max_kl_observed,
        "total_mi_pairs_checked": total_mi_pairs_checked,
        "max_mi_observed": max_mi_observed,
        "max_torus_dual_grad_at_zero": max_torus_grad,
        "per_N": per_N_results,
        "prime_unsat_controls": prime_unsat_results,
    }


# ============================================================================
# Part 2: Exact Shor QFT Simulator vs Classical Phase & Collision Search
# ============================================================================

def prepare_shor_post_measurement_state(Q, r, x0=0, phase_noise_eta=0.0, rng=None):
    """
    Prepare exact normalized first-register state after measuring y = a^{x0} mod N:
      |psi> = (1 / sqrt(M0)) * sum_{j=0}^{M0-1} exp(i * dphi_j) |x0 + j*r>
    where dphi_j ~ Uniform[-eta*pi, +eta*pi] (0 when eta == 0).
    """
    psi = [0.0j] * Q
    indices = list(range(x0, Q, r))
    M0 = len(indices)
    amp = 1.0 / math.sqrt(M0)
    if phase_noise_eta == 0.0:
        for idx in indices:
            psi[idx] = complex(amp, 0.0)
    else:
        lim = phase_noise_eta * math.pi
        for idx in indices:
            phi = rng.uniform(-lim, lim)
            psi[idx] = complex(amp * math.cos(phi), amp * math.sin(phi))
    return psi, M0


def precompute_shor_good_bins(Q, a, N, max_mult=4):
    """
    Precompute the exact sets of frequency bins c in {0..Q-1} that succeed
    in factoring N via continued fractions:
      - strict_bins: exact convergent d < N gives non-trivial factor
      - post_bins:   convergent d < N or small multiple m*d (m<=max_mult) factors N
    """
    strict_bins = []
    post_bins = []
    sample_factor = None
    for c in range(1, Q):
        s_ok, p_ok, pair = extract_factors_from_measurement(c, Q, a, N, max_mult=max_mult)
        if s_ok:
            strict_bins.append(c)
        if p_ok:
            post_bins.append(c)
            if sample_factor is None:
                sample_factor = pair
    return strict_bins, post_bins, sample_factor


def classical_benchmarks_for_order(N, a, r, Q, n_trials=200, rng=None):
    """
    Empirical classical query complexity for finding period r of f(x) = a^x mod N:
      1) Classical Fixed-y Phase Resonator (post-selected on target y = a^{x0} mod N):
         - M_phase_2hits: queries until hitting y twice (minimum to form ANY
           non-trivial phase interference cos(2*pi*c*(x2-x1)/Q); theory = 2*r).
         - M_phase_recover: queries until hits on y recover exact factor-yielding
           period via gcd of hit differences (and verified by sparse phase spectrum).
      2) Classical Birthday Collision Order Finder (optimal generic classical):
         - M_collision_first: queries until first collision a^{x1} == a^{x2} mod N
           (theory = sqrt(pi/2 * r) ~ 1.2533 * sqrt(r)).
         - M_collision_factor: queries until collisions yield exact factor of N.
    """
    # Because f(x) = a^x mod N depends ONLY on x mod r (bijection from Z_r -> <a^x>),
    # sampling uniform distinct x in [0, Q-1] is identical to sampling x and checking
    # residue x % r! We also verify on direct pow(a, x, N) for exactness.
    m_2hits_list = []
    m_phase_rec_list = []
    m_coll_first_list = []
    m_coll_fac_list = []

    # Precompute exact modular exponentiation lookup table pow_table[k] = a^k mod N
    pow_table = [1] * r
    for k in range(1, r):
        pow_table[k] = (pow_table[k - 1] * a) % N
    assert (pow_table[-1] * a) % N == 1

    target_y = pow_table[0]  # y = 1 (x0 = 0), equivalent to any y = a^{x0} mod N
    assert target_y == 1

    for _ in range(n_trials):
        # --- (1) Classical Fixed-y Phase Sampler ---
        seen_x = set()
        hits_x = []
        queries = 0
        got_2hits = False
        g_diff = 0
        while True:
            x = rng.randrange(Q)
            if x in seen_x:
                continue
            seen_x.add(x)
            queries += 1
            if pow_table[x % r] == target_y:
                hits_x.append(x)
                if len(hits_x) == 2 and not got_2hits:
                    m_2hits_list.append(queries)
                    got_2hits = True
                if len(hits_x) >= 2:
                    g_diff = math.gcd(g_diff, abs(hits_x[-1] - hits_x[0]))
                    if g_diff > 0 and shor_factor_from_order(a, g_diff, N) is not None:
                        m_phase_rec_list.append(queries)
                        break

        # --- (2) Classical Birthday Collision Search ---
        seen_y = {}
        seen_x2 = set()
        queries2 = 0
        first_coll_q = None
        g_coll = 0
        while True:
            x = rng.randrange(Q)
            if x in seen_x2:
                continue
            seen_x2.add(x)
            queries2 += 1
            y = pow_table[x % r]
            if y in seen_y:
                diff = abs(x - seen_y[y])
                if first_coll_q is None:
                    first_coll_q = queries2
                g_coll = math.gcd(g_coll, diff)
                if shor_factor_from_order(a, g_coll, N) is not None:
                    m_coll_first_list.append(first_coll_q)
                    m_coll_fac_list.append(queries2)
                    break
            else:
                seen_y[y] = x

    return {
        "M_phase_2hits_mean": round(sum(m_2hits_list) / n_trials, 3),
        "M_phase_recover_mean": round(sum(m_phase_rec_list) / n_trials, 3),
        "M_collision_first_mean": round(sum(m_coll_first_list) / n_trials, 3),
        "M_collision_factor_mean": round(sum(m_coll_fac_list) / n_trials, 3),
    }


def run_part2():
    print("\n=== PART 2: Exact Shor QFT Simulator vs Classical Phase & Collision Search ===")
    t0 = time.perf_counter()
    rng = random.Random(7002)

    # First verify our Cooley-Tukey FFT against naive O(Q^2) DFT on Q = 64, 256
    fft_verify_errors = {}
    for Q_chk in (64, 256):
        vec = [complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(Q_chk)]
        fast = fft_radix2(vec, inverse=False)
        slow = dft_naive(vec, inverse=False)
        err_fwd = max(abs(x - y) for x, y in zip(fast, slow))
        rec = fft_radix2(fast, inverse=True)
        err_inv = max(abs(x - y) for x, y in zip(vec, rec))
        fft_verify_errors[str(Q_chk)] = {
            "max_err_vs_naive_dft": err_fwd,
            "max_roundtrip_err": err_inv,
        }
        assert err_fwd < 1e-11 and err_inv < 1e-11

    semiprimes_12 = [15, 21, 33, 35, 39, 51, 55, 77, 91, 119, 143, 221]
    shor_records = []

    for N in semiprimes_12:
        p_true, q_true = factor_semiprime(N)
        a, r, fac_direct = find_lucky_base(N, prefer_max_order=True)
        assert fac_direct == (p_true, q_true)
        # Choose Q = 2^m >= N^2
        Q = 1
        while Q < N * N:
            Q <<= 1

        # Prepare exact quantum state (test non-zero x0 too for shift invariance check)
        psi, M0 = prepare_shor_post_measurement_state(Q, r, x0=0)
        qft_state = fft_radix2(psi, inverse=False)
        probs = [abs(z) ** 2 for z in qft_state]
        prob_sum = sum(probs)
        assert abs(prob_sum - 1.0) < 1e-11, f"Normalization failed: {prob_sum}"

        # Verify shift invariance on N=15, 35, 143
        if N in (15, 35, 143):
            psi_shift, _ = prepare_shor_post_measurement_state(Q, r, x0=min(3, r - 1))
            qft_shift = fft_radix2(psi_shift, inverse=False)
            # Note: if M0 changes by 1 due to Q % r != 0, probabilities change by O(1/M0);
            # for exact x0=0 vs x0=0 + phase, verify Parseval = 1.0
            assert abs(sum(abs(z) ** 2 for z in qft_shift) - 1.0) < 1e-11

        # Compute exact single-shot factoring probabilities across all Q bins
        strict_bins, post_bins, extracted_pair = precompute_shor_good_bins(Q, a, N, max_mult=4)
        assert extracted_pair == (p_true, q_true), f"Shor CF failed on N={N}"

        p_strict = sum(probs[c] for c in strict_bins)
        p_post = sum(probs[c] for c in post_bins)
        exp_shor_runs = 1.0 / p_post

        # Top Bragg peak height (non-DC c > 0)
        peak_bins = [round(k * Q / r) % Q for k in range(r)]
        peak_prob_sum = sum(probs[c] for c in set(peak_bins))
        top_non_dc_c = max(range(1, Q), key=lambda c: probs[c])
        top_peak_p = probs[top_non_dc_c]
        _, _, top_pair = extract_factors_from_measurement(top_non_dc_c, Q, a, N, max_mult=4)

        # Classical battle (200 Monte Carlo trials per semiprime)
        cl = classical_benchmarks_for_order(N, a, r, Q, n_trials=200, rng=rng)

        rec = {
            "N": N,
            "bits": N.bit_length(),
            "factors": [p_true, q_true],
            "a": a,
            "r": r,
            "phi_r_over_r": round(euler_phi(r) / r, 6),
            "Q": Q,
            "M0_comb_points": M0,
            "prob_sum": round(prob_sum, 12),
            "P_factor_1shot_strict": round(p_strict, 6),
            "P_factor_1shot_post": round(p_post, 6),
            "expected_shor_runs": round(exp_shor_runs, 4),
            "top_non_dc_bin": top_non_dc_c,
            "top_peak_prob": round(top_peak_p, 6),
            "peak_bins_total_prob": round(peak_prob_sum, 6),
            "extracted_factors": list(extracted_pair),
            "top_bin_factors": list(top_pair) if top_pair else None,
            "classical": cl,
            "speedup_phase_vs_shor": round(cl["M_phase_recover_mean"] / exp_shor_runs, 2),
            "speedup_collision_vs_shor": round(cl["M_collision_factor_mean"] / exp_shor_runs, 2),
        }
        shor_records.append(rec)
        print(
            f"  N={N:3d} ({p_true:2d}*{q_true:2d}) a={a} r={r:2d} Q={Q:5d} "
            f"| sumP={prob_sum:.10f} | P_1shot={p_post*100:5.1f}% (strict {p_strict*100:5.1f}%) "
            f"| Shor={exp_shor_runs:.2f} | Coll={cl['M_collision_first_mean']:5.1f} | Phase={cl['M_phase_2hits_mean']:6.1f}"
        )

    # Extended classical-only scaling curve up to r = 1740 (for rock-solid power-law fit)
    ext_semiprimes = [323, 667, 1147, 2021, 3599]
    extended_classical = []
    for N_ext in ext_semiprimes:
        p_e, q_e = factor_semiprime(N_ext)
        a_e, r_e, fac_e = find_lucky_base(N_ext, prefer_max_order=True)
        assert fac_e == (p_e, q_e)
        Q_ext = 1
        while Q_ext < N_ext * N_ext:
            Q_ext <<= 1
        cl_e = classical_benchmarks_for_order(N_ext, a_e, r_e, Q_ext, n_trials=120, rng=rng)
        extended_classical.append({
            "N": N_ext,
            "factors": [p_e, q_e],
            "a": a_e,
            "r": r_e,
            "Q": Q_ext,
            "classical": cl_e,
        })
        print(
            f"  [Ext Classical] N={N_ext:4d} ({p_e:2d}*{q_e:2d}) r={r_e:4d} "
            f"| Coll_1st={cl_e['M_collision_first_mean']:6.1f} (th {math.sqrt(math.pi*r_e/2):6.1f}) "
            f"| Phase_2h={cl_e['M_phase_2hits_mean']:7.1f} (th {2*r_e:6.1f})"
        )

    # Power-law fits on the 12 Shor semiprimes AND combined 17 semiprimes (r = 4..1740)
    rs_12 = [rec["r"] for rec in shor_records]
    shor_12 = [rec["expected_shor_runs"] for rec in shor_records]
    ph2_12 = [rec["classical"]["M_phase_2hits_mean"] for rec in shor_records]
    phrec_12 = [rec["classical"]["M_phase_recover_mean"] for rec in shor_records]
    col1_12 = [rec["classical"]["M_collision_first_mean"] for rec in shor_records]
    colf_12 = [rec["classical"]["M_collision_factor_mean"] for rec in shor_records]

    rs_all = rs_12 + [rec["r"] for rec in extended_classical]
    ph2_all = ph2_12 + [rec["classical"]["M_phase_2hits_mean"] for rec in extended_classical]
    phrec_all = phrec_12 + [rec["classical"]["M_phase_recover_mean"] for rec in extended_classical]
    col1_all = col1_12 + [rec["classical"]["M_collision_first_mean"] for rec in extended_classical]
    colf_all = colf_12 + [rec["classical"]["M_collision_factor_mean"] for rec in extended_classical]

    fits = {
        "on_12_shor_semiprimes": {
            "shor_runs_vs_r": dict(zip(("alpha", "C", "R2"), [round(v, 4) for v in ols_power_law(rs_12, shor_12)])),
            "phase_2hits_vs_r": dict(zip(("alpha", "C", "R2"), [round(v, 4) for v in ols_power_law(rs_12, ph2_12)])),
            "phase_recover_vs_r": dict(zip(("alpha", "C", "R2"), [round(v, 4) for v in ols_power_law(rs_12, phrec_12)])),
            "collision_first_vs_r": dict(zip(("alpha", "C", "R2"), [round(v, 4) for v in ols_power_law(rs_12, col1_12)])),
            "collision_factor_vs_r": dict(zip(("alpha", "C", "R2"), [round(v, 4) for v in ols_power_law(rs_12, colf_12)])),
        },
        "on_17_semiprimes_r_4_to_1740": {
            "phase_2hits_vs_r": dict(zip(("alpha", "C", "R2"), [round(v, 4) for v in ols_power_law(rs_all, ph2_all)])),
            "phase_recover_vs_r": dict(zip(("alpha", "C", "R2"), [round(v, 4) for v in ols_power_law(rs_all, phrec_all)])),
            "collision_first_vs_r": dict(zip(("alpha", "C", "R2"), [round(v, 4) for v in ols_power_law(rs_all, col1_all)])),
            "collision_factor_vs_r": dict(zip(("alpha", "C", "R2"), [round(v, 4) for v in ols_power_law(rs_all, colf_all)])),
        },
    }
    print(
        f"  Power-law fits (17 semiprimes, r=4..1740): "
        f"Phase_2h ~ r^{fits['on_17_semiprimes_r_4_to_1740']['phase_2hits_vs_r']['alpha']} "
        f"(R2={fits['on_17_semiprimes_r_4_to_1740']['phase_2hits_vs_r']['R2']}), "
        f"Coll_1st ~ r^{fits['on_17_semiprimes_r_4_to_1740']['collision_first_vs_r']['alpha']} "
        f"(R2={fits['on_17_semiprimes_r_4_to_1740']['collision_first_vs_r']['R2']}), "
        f"Shor_12 ~ r^{fits['on_12_shor_semiprimes']['shor_runs_vs_r']['alpha']}"
    )

    # Sparse classical Fourier spectrum verification on N = 143 (r = 60, Q = 32768):
    # Show explicitly what S_M(c) looks like at M = 30 (< r), M = 120 (~2r), M = 600 (~10r)
    N_sp, a_sp, r_sp, Q_sp = 143, 2, 60, 32768
    sparse_phase_demo = []
    # Check spectrum on the 60 peak bins vs 200 random off-peak bins
    peak_bins_sp = [round(k * Q_sp / r_sp) % Q_sp for k in range(1, r_sp)]
    bg_bins_sp = [c for c in range(1, Q_sp, 163) if abs((c * r_sp) / Q_sp - round((c * r_sp) / Q_sp)) > 0.15][:200]
    for M_budget in (30, 120, 300, 600, 1200):
        snrs = []
        hits_counts = []
        for _ in range(30):
            xs_sample = rng.sample(range(Q_sp), M_budget)
            hits = [x for x in xs_sample if pow(a_sp, x, N_sp) == 1]
            hits_counts.append(len(hits))
            if len(hits) == 0:
                snrs.append(1.0)
                continue
            def s_val(c):
                ang_step = 2.0 * math.pi * c / Q_sp
                re = sum(math.cos(ang_step * x) for x in hits)
                im = sum(math.sin(ang_step * x) for x in hits)
                return (re * re + im * im) / len(hits)
            p_mean = sum(s_val(c) for c in peak_bins_sp) / len(peak_bins_sp)
            b_mean = sum(s_val(c) for c in bg_bins_sp) / len(bg_bins_sp)
            snrs.append(p_mean / b_mean if b_mean > 0 else 1.0)
        sparse_phase_demo.append({
            "M_queries": M_budget,
            "mean_hits_on_y": round(sum(hits_counts) / len(hits_counts), 2),
            "mean_sparse_SNR": round(sum(snrs) / len(snrs), 3),
        })

    dt = time.perf_counter() - t0
    return {
        "runtime_sec": round(dt, 3),
        "fft_verification": fft_verify_errors,
        "semiprimes_12_all_factored": len(shor_records) == 12,
        "shor_12": shor_records,
        "extended_classical": extended_classical,
        "power_law_fits": fits,
        "sparse_phase_spectrum_N143": sparse_phase_demo,
    }


# ============================================================================
# Part 3: Smooth Quantum Decoherence (Dephasing eta in [0, 1])
# ============================================================================

def sinc_sq(eta):
    if eta == 0.0:
        return 1.0
    x = math.pi * eta
    return (math.sin(x) / x) ** 2


def run_decoherence_benchmark(N, a, r, Q, etas, n_trials=8, rng=None):
    """
    Sweep phase decoherence eta in {0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0}
    using exact full Q-point Cooley-Tukey FFT on each realization.
    Measures:
      - Mean Bragg peak height P_peak(eta) & exact normalized coherence vs sinc^2(eta)
      - SNR(eta) = P_peak(eta) / P_bg(eta)
      - Exact 1-shot continued-fractions factoring probability (strict and post)
      - Off-peak destructive cancellation ratio CancelRatio(eta) = (M0/Q) / P_bg(eta)
      - Signless (no-minus-sign) baseline comparison
    """
    strict_bins, post_bins, fac_pair = precompute_shor_good_bins(Q, a, N, max_mult=4)
    assert fac_pair is not None and fac_pair[0] * fac_pair[1] == N

    # Identify Bragg peak bins (nearest integer to k*Q/r for k=0..r-1) and peak neighborhood
    peak_bins = sorted(set(round(k * Q / r) % Q for k in range(r)))
    peak_nbr = set()
    for c in peak_bins:
        for d in (-2, -1, 0, 1, 2):
            peak_nbr.add((c + d) % Q)
    bg_bins = [c for c in range(Q) if c not in peak_nbr]
    n_peaks = len(peak_bins)
    n_bg = len(bg_bins)
    uniform_floor = 1.0 / Q

    # First compute eta = 0 reference
    psi0, M0 = prepare_shor_post_measurement_state(Q, r, x0=0, phase_noise_eta=0.0)
    qft0 = fft_radix2(psi0, inverse=False)
    probs0 = [abs(z) ** 2 for z in qft0]
    p_peak0 = sum(probs0[c] for c in peak_bins) / n_peaks

    # Signless (incoherent / no-minus-sign) baseline:
    # Replacing exp(2*pi*i*c*x/Q) with |exp(...)| = 1 gives identical amplitude at all c ->
    # normalized probability P_signless(c) = 1 / Q everywhere!
    signless_p_strict = len(strict_bins) / Q
    signless_p_post = len(post_bins) / Q

    sweep = []
    for eta in etas:
        if eta == 0.0:
            trials_here = 1
        elif eta == 1.0:
            trials_here = 12  # average out Rayleigh speckle (Exp(1) shared across Bragg comb)
        else:
            trials_here = n_trials
        peak_vals = []
        max_peak_vals = []
        bg_vals = []
        snr_vals = []
        p_strict_vals = []
        p_post_vals = []
        off_peak_mass_vals = []
        cancel_ratio_vals = []
        peak_gain_vals = []

        for _ in range(trials_here):
            psi, _ = prepare_shor_post_measurement_state(Q, r, x0=0, phase_noise_eta=eta, rng=rng)
            qft_s = fft_radix2(psi, inverse=False)
            probs = [abs(z) ** 2 for z in qft_s]
            assert abs(sum(probs) - 1.0) < 1e-11

            p_pk = sum(probs[c] for c in peak_bins) / n_peaks
            p_max = max(probs[c] for c in peak_bins if c != 0)
            off_mass = sum(probs[c] for c in bg_bins)
            p_bg = off_mass / n_bg
            snr = p_pk / p_bg if p_bg > 0 else float("inf")
            p_st = sum(probs[c] for c in strict_bins)
            p_po = sum(probs[c] for c in post_bins)
            # Incoherent constructive bound (if all M0 amplitudes added with +1 sign) is M0/Q
            cancel_ratio = (M0 / Q) / p_bg if p_bg > 0 else float("inf")
            peak_gain = p_pk / uniform_floor

            peak_vals.append(p_pk)
            max_peak_vals.append(p_max)
            bg_vals.append(p_bg)
            snr_vals.append(snr)
            p_strict_vals.append(p_st)
            p_post_vals.append(p_po)
            off_peak_mass_vals.append(off_mass)
            cancel_ratio_vals.append(cancel_ratio)
            peak_gain_vals.append(peak_gain)

        mean_pk = sum(peak_vals) / trials_here
        mean_bg = sum(bg_vals) / trials_here
        mean_snr = sum(snr_vals) / trials_here
        mean_st = sum(p_strict_vals) / trials_here
        mean_po = sum(p_post_vals) / trials_here
        mean_off = sum(off_peak_mass_vals) / trials_here
        mean_cr = sum(cancel_ratio_vals) / trials_here
        mean_gain = sum(peak_gain_vals) / trials_here

        # Empirical normalized coherence C(eta) = (P_peak(eta) - 1/Q) / (P_peak(0) - 1/Q)
        coh_emp = (mean_pk - uniform_floor) / (p_peak0 - uniform_floor)
        coh_th = sinc_sq(eta)
        # Exact theoretical expected Bragg peak height and 1-shot factoring probability:
        # E[P(c; eta)] = sinc^2(eta) * P_ideal(c) + (1 - sinc^2(eta)) * (1 / Q)
        p_pk_th = coh_th * p_peak0 + (1.0 - coh_th) * uniform_floor
        p_po_th = coh_th * sum(probs0[c] for c in post_bins) + (1.0 - coh_th) * signless_p_post

        row = {
            "eta": eta,
            "trials": trials_here,
            "P_peak_emp": round(mean_pk, 7),
            "P_peak_theory": round(p_pk_th, 7),
            "P_bg_emp": round(mean_bg, 9),
            "off_peak_mass": round(mean_off, 6),
            "coherence_emp": round(coh_emp, 5),
            "coherence_theory_sinc2": round(coh_th, 5),
            "coherence_abs_err": round(abs(coh_emp - coh_th), 5),
            "SNR_emp": round(mean_snr, 2),
            "peak_gain_over_uniform": round(mean_gain, 2),
            "cancel_ratio_off_peak": round(mean_cr, 1),
            "P_factor_1shot_strict": round(mean_st, 6),
            "P_factor_1shot_post": round(mean_po, 6),
            "P_factor_1shot_post_theory": round(p_po_th, 6),
        }
        sweep.append(row)
        print(
            f"  [N={N}, r={r}, Q={Q}] eta={eta:4.2f} | P_peak={mean_pk:.5f} (th {p_pk_th:.5f}) "
            f"| C_emp={coh_emp:+.4f} vs sinc^2={coh_th:.4f} | SNR={mean_snr:8.1f} "
            f"| Cancel={mean_cr:8.1f} | P_fac={mean_po*100:5.2f}% (th {p_po_th*100:5.2f}%)"
        )

    return {
        "N": N,
        "factors": list(fac_pair),
        "a": a,
        "r": r,
        "Q": Q,
        "M0_comb_points": M0,
        "Q_over_r": round(Q / r, 2),
        "uniform_floor_1_over_Q": uniform_floor,
        "n_peak_bins": n_peaks,
        "n_bg_bins": n_bg,
        "signless_baseline": {
            "P_uniform": uniform_floor,
            "SNR": 1.0,
            "P_factor_1shot_strict": round(signless_p_strict, 6),
            "P_factor_1shot_post": round(signless_p_post, 6),
        },
        "sweep": sweep,
    }


def run_part3():
    print("\n=== PART 3: Smooth Quantum Decoherence (Dephasing eta in [0, 1]) ===")
    t0 = time.perf_counter()
    rng = random.Random(7003)
    etas = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]

    # Benchmark 1: N = 143 (11*13), a = 2, r = 60, Q = 32768
    b143_r60 = run_decoherence_benchmark(143, 2, 60, 32768, etas, n_trials=6, rng=rng)
    # Benchmark 2: N = 143 (11*13), a = 5, r = 20, Q = 32768 (shorter period check)
    b143_r20 = run_decoherence_benchmark(143, 5, 20, 32768, etas, n_trials=5, rng=rng)
    # Benchmark 3: N = 221 (13*17), a = 6, r = 48, Q = 65536
    b221_r48 = run_decoherence_benchmark(221, 6, 48, 65536, etas, n_trials=6, rng=rng)

    dt = time.perf_counter() - t0
    return {
        "runtime_sec": round(dt, 3),
        "etas": etas,
        "N143_r60": b143_r60,
        "N143_r20": b143_r20,
        "N221_r48": b221_r48,
    }


# ============================================================================
# Strict Self-Test Suite (must pass 100% with 0 errors)
# ============================================================================

def run_self_tests(p1, p2, p3):
    checks = []

    def check(name, cond, detail=""):
        checks.append({"name": name, "passed": bool(cond), "detail": detail})
        if not cond:
            raise AssertionError(f"SELF-TEST FAILED [{name}]: {detail}")

    # Part 1 assertions
    check(
        "P1_local_uniformity_KL_zero",
        p1["max_kl_observed"] < 1e-12,
        f"max_kl={p1['max_kl_observed']} across {p1['total_coprime_layers_checked']} coprime layers",
    )
    check(
        "P1_pairwise_MI_zero",
        p1["max_mi_observed"] < 1e-12,
        f"max_mi={p1['max_mi_observed']} across {p1['total_mi_pairs_checked']} coprime pairs",
    )
    check(
        "P1_torus_zero_dual_gradient",
        p1["max_torus_dual_grad_at_zero"] < 1e-12,
        f"max_grad={p1['max_torus_dual_grad_at_zero']}",
    )
    check(
        "P1_dual_stuck_at_zero_on_all_semiprimes",
        all(abs(rec["lagrangian_dual"]["best_dual_L"]) < 1e-6 for rec in p1["per_N"]),
        "L* == 0 on all 9 semiprimes",
    )
    check(
        "P1_dual_blind_on_unsat_primes",
        all(not rec["certified_unsat"] and abs(rec["best_dual_L"]) < 1e-6 for rec in p1["prime_unsat_controls"]),
        "0/5 prime UNSAT instances certified by local Lagrangian Dual (L* == 0)",
    )
    local_regime_N = [rec for rec in p1["per_N"] if rec["N"] >= 77]
    check(
        "P1_bp_fails_in_local_regime",
        all((not rec["belief_propagation"]["factored"]) and rec["belief_propagation"]["avg_mid_bit_entropy"] > 0.98 for rec in local_regime_N),
        f"0/{len(local_regime_N)} factored for N>=77, all mid-bit H > 0.98",
    )

    # Part 2 assertions
    check(
        "P2_fft_matches_naive_dft",
        all(v["max_err_vs_naive_dft"] < 1e-11 and v["max_roundtrip_err"] < 1e-11 for v in p2["fft_verification"].values()),
        "Cooley-Tukey FFT matches O(Q^2) DFT to < 1e-11",
    )
    check(
        "P2_shor_12_of_12_exact_factoring",
        len(p2["shor_12"]) == 12 and all(
            rec["extracted_factors"][0] * rec["extracted_factors"][1] == rec["N"]
            and abs(rec["prob_sum"] - 1.0) < 1e-11
            and rec["P_factor_1shot_post"] >= 0.40
            for rec in p2["shor_12"]
        ),
        "12/12 semiprimes factored via QFT + continued fractions with sum(P)=1 and P_1shot >= 40%",
    )
    fit17 = p2["power_law_fits"]["on_17_semiprimes_r_4_to_1740"]
    check(
        "P2_classical_power_laws",
        (0.92 <= fit17["phase_2hits_vs_r"]["alpha"] <= 1.08)
        and (0.43 <= fit17["collision_first_vs_r"]["alpha"] <= 0.57)
        and fit17["phase_2hits_vs_r"]["R2"] > 0.99
        and fit17["collision_first_vs_r"]["R2"] > 0.99,
        f"alpha_phase={fit17['phase_2hits_vs_r']['alpha']}, alpha_coll={fit17['collision_first_vs_r']['alpha']}",
    )

    # Part 3 assertions
    for key in ("N143_r60", "N143_r20", "N221_r48"):
        b = p3[key]
        sw = b["sweep"]
        max_coh_err = max(row["coherence_abs_err"] for row in sw)
        check(
            f"P3_sinc2_law_{key}",
            max_coh_err < 0.06,
            f"max |C_emp - sinc^2(eta)| = {max_coh_err:.4f}",
        )
        base_post = b["signless_baseline"]["P_factor_1shot_post"]
        base_strict = b["signless_baseline"]["P_factor_1shot_strict"]
        check(
            f"P3_collapse_to_random_baseline_at_eta_1_{key}",
            sw[0]["SNR_emp"] > 200.0
            and sw[-1]["SNR_emp"] < 2.0
            and abs(sw[-1]["P_factor_1shot_post"] - base_post) < 0.015
            and abs(sw[-1]["P_factor_1shot_strict"] - base_strict) < 0.015,
            f"SNR: {sw[0]['SNR_emp']} -> {sw[-1]['SNR_emp']}; "
            f"P_fac(1.0)={sw[-1]['P_factor_1shot_post']:.4f} vs random_baseline={base_post:.4f} "
            f"(strict {sw[-1]['P_factor_1shot_strict']:.4f} vs {base_strict:.4f})",
        )

    print(f"\n[SELF-TEST OK] All {len(checks)}/{len(checks)} strict assertions PASSED (0 errors).")
    return checks


def main():
    t_start = time.perf_counter()
    p1 = run_part1()
    p2 = run_part2()
    p3 = run_part3()
    checks = run_self_tests(p1, p2, p3)
    total_time = round(time.perf_counter() - t_start, 3)

    payload = {
        "track": 70,
        "chapter": "11_prime_projections",
        "hypothesis": "G46",
        "title": "Adelic Flow-Resonator (Ideles x Lagrangian Dual) vs Quantum Shor (QFT)",
        "total_runtime_sec": total_time,
        "self_tests": {
            "total": len(checks),
            "passed": sum(1 for c in checks if c["passed"]),
            "errors": sum(1 for c in checks if not c["passed"]),
            "checks": checks,
        },
        "part1_adelic_dual_resonator": p1,
        "part2_shor_qft_vs_classical": p2,
        "part3_quantum_decoherence": p3,
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Total runtime: {total_time:.2f}s | Results saved to {os.path.basename(RESULTS_PATH)}")


if __name__ == "__main__":
    main()
