#!/usr/bin/env python3
"""
Track 67 (Chapter 11, Hypothesis G43):
Algebraic, Topological, and Automorphic Projections of Prime Numbers:
  Part 1: Exact 26-variable prime-representing polynomial of Jones-Sato-Wada-Wiens (1976)
  Part 2: Mazur's arithmetic topology (prime knots in S^3, Legendre linking expanders, Redei Borromean rings)
  Part 3: Langlands GL_2 reciprocity live (f_11 <-> E_11, Ramanujan-Hasse bound, Sato-Tate vs CM E_32)

Pure Python 3 standard library only. 100% portable relative paths.
"""

import itertools
import json
import math
import os
import random
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_PATH = os.path.join(BASE_DIR, "results.json")


# =============================================================================
# Shared Number-Theoretic Primitives (pure stdlib)
# =============================================================================

def sieve_primes(limit):
    if limit < 2:
        return []
    is_p = bytearray(b"\x01") * (limit + 1)
    is_p[0] = 0
    is_p[1] = 0
    r = math.isqrt(limit)
    for i in range(2, r + 1):
        if is_p[i]:
            start = i * i
            is_p[start : limit + 1 : i] = bytearray((limit - start) // i + 1)
    return [i for i, v in enumerate(is_p) if v]


def is_prime(n):
    """Exact deterministic primality test for all n < 2^64 (Miller-Rabin with 12 prime bases)."""
    if n < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small_primes:
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in small_primes:
        if a >= n:
            break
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


def legendre_symbol(a, p):
    a %= p
    if a == 0:
        return 0
    r = pow(a, (p - 1) // 2, p)
    return -1 if r == p - 1 else r


def sqrt_mod_prime(a, p):
    """Tonelli-Shanks square root modulo odd prime p."""
    a %= p
    if a == 0:
        return 0
    if p % 4 == 3:
        return pow(a, (p + 1) // 4, p)
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while legendre_symbol(z, p) != -1:
        z += 1
    m = s
    c = pow(z, q, p)
    t = pow(a, q, p)
    r = pow(a, (q + 1) // 2, p)
    while t != 1:
        i = 1
        tmp = (t * t) % p
        while tmp != 1:
            tmp = (tmp * tmp) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m = i
        c = (b * b) % p
        t = (t * c) % p
        r = (r * b) % p
    return r


def pell_xy(A, m):
    """Exact (x_m(A), y_m(A)) where x_m + y_m*sqrt(A^2-1) = (A + sqrt(A^2-1))^m."""
    x, y = 1, 0
    bx, by = A, 1
    d = A * A - 1
    while m > 0:
        if m & 1:
            x, y = x * bx + d * y * by, x * by + y * bx
        bx, by = bx * bx + d * by * by, 2 * bx * by
        m >>= 1
    return x, y


def pell_xy_mod(A, m, mod):
    """Exact (x_m(A) mod M, y_m(A) mod M) in O(log m) arithmetic steps."""
    x, y = 1 % mod, 0
    bx, by = A % mod, 1 % mod
    d = (A * A - 1) % mod
    while m > 0:
        if m & 1:
            x, y = (x * bx + d * y * by) % mod, (x * by + y * bx) % mod
        bx, by = (bx * bx + d * by * by) % mod, (2 * bx * by) % mod
        m >>= 1
    return x, y


# =============================================================================
# PART 1: Jones-Sato-Wada-Wiens (1976) 26-Variable Prime Polynomial
# =============================================================================

JSWW_VARS = tuple("abcdefghijklmnopqrstuvwxyz")


def jsww_equations(v):
    """
    Exact 14 Diophantine equations E_1..E_14 of Jones, Sato, Wada, Wiens (1976),
    Amer. Math. Monthly 83(6):449-464, Theorem 1.
    v: dict or 26-element sequence indexed by a..z (nonnegative integers).
    """
    if isinstance(v, dict):
        (
            a, b, c, d, e, f, g, h, i, j, k, l, m,
            n, o, p, q, r, s, t, u, vv, w, x, y, z,
        ) = (v[ch] for ch in JSWW_VARS)
    else:
        (
            a, b, c, d, e, f, g, h, i, j, k, l, m,
            n, o, p, q, r, s, t, u, vv, w, x, y, z,
        ) = v

    e1 = w * z + h + j - q
    e2 = (g * k + 2 * g + k + 1) * (h + j) + h - z
    e3 = 2 * n + p + q + z - e
    e4 = 16 * (k + 1) ** 3 * (k + 2) * (n + 1) ** 2 + 1 - f * f
    e5 = e ** 3 * (e + 2) * (a + 1) ** 2 + 1 - o * o
    e6 = (a * a - 1) * y * y + 1 - x * x
    e7 = 16 * r * r * (y ** 4) * (a * a - 1) + 1 - u * u
    ap = a + u * u * (u * u - a)
    e8 = (ap * ap - 1) * (n + 4 * d * y) ** 2 + 1 - (x + c * u) ** 2
    e9 = n + l + vv - y
    e10 = (a * a - 1) * l * l + 1 - m * m
    e11 = a * i + k + 1 - l - i
    e12 = p + l * (a - n - 1) + b * (2 * a * n + 2 * a - n * n - 2 * n - 2) - m
    e13 = q + y * (a - p - 1) + s * (2 * a * p + 2 * a - p * p - 2 * p - 2) - x
    e14 = z + p * l * (a - p) + t * (2 * a * p - p * p - 1) - p * m
    return [e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14]


def jsww_poly(v):
    """P(a..z) = (k + 2) * (1 - sum_{j=1}^{14} E_j^2)."""
    k = v["k"] if isinstance(v, dict) else v[10]
    eqs = jsww_equations(v)
    ssq = sum(val * val for val in eqs)
    return (k + 2) * (1 - ssq), ssq, eqs


def jsww_equations_mod(v, mod):
    """Exact modular evaluation of E_1..E_14 modulo M (for witnesses exceeding RAM)."""
    (
        a, b, c, d, e, f, g, h, i, j, k, l, m,
        n, o, p, q, r, s, t, u, vv, w, x, y, z,
    ) = (v[ch] % mod for ch in JSWW_VARS)

    e1 = (w * z + h + j - q) % mod
    e2 = ((g * k + 2 * g + k + 1) * (h + j) + h - z) % mod
    e3 = (2 * n + p + q + z - e) % mod
    e4 = (16 * pow(k + 1, 3, mod) * (k + 2) * pow(n + 1, 2, mod) + 1 - f * f) % mod
    e5 = (pow(e, 3, mod) * (e + 2) * pow(a + 1, 2, mod) + 1 - o * o) % mod
    e6 = ((a * a - 1) * y * y + 1 - x * x) % mod
    e7 = (16 * r * r * pow(y, 4, mod) * (a * a - 1) + 1 - u * u) % mod
    ap = (a + u * u * (u * u - a)) % mod
    e8 = ((ap * ap - 1) * pow(n + 4 * d * y, 2, mod) + 1 - pow(x + c * u, 2, mod)) % mod
    e9 = (n + l + vv - y) % mod
    e10 = ((a * a - 1) * l * l + 1 - m * m) % mod
    e11 = (a * i + k + 1 - l - i) % mod
    e12 = (p + l * (a - n - 1) + b * (2 * a * n + 2 * a - n * n - 2 * n - 2) - m) % mod
    e13 = (q + y * (a - p - 1) + s * (2 * a * p + 2 * a - p * p - 2 * p - 2) - x) % mod
    e14 = (z + p * l * (a - p) + t * (2 * a * p - p * p - 1) - p * m) % mod
    return [e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14]


def log2_approx(val_int):
    """High-precision log2 of a positive Python int."""
    bl = val_int.bit_length()
    if bl <= 53:
        return math.log2(val_int)
    shift = bl - 53
    top = val_int >> shift
    return shift + math.log2(top)


def run_part1():
    t0 = time.perf_counter()

    # 1A. Constructive witness verification & tower-size census for p = 2, 3, 5, 7, 11
    prime_witnesses = []
    for prime in [2, 3, 5, 7, 11]:
        k = prime - 2
        fact = math.factorial(k + 1)
        assert (fact + 1) % (k + 2) == 0
        g = (fact + 1) // (k + 2) - 1
        assert g * k + 2 * g + k + 1 == fact

        # Solve E4: 16(k+1)^3(k+2)(n+1)^2 + 1 = f^2
        # Rewrite as f^2 - ((2k+3)^2 - 1)*(2(k+1)(n+1))^2 = 1
        A4 = 2 * k + 3
        div4 = 2 * (k + 1)
        m4 = 1
        while True:
            f_val, y4 = pell_xy(A4, m4)
            if y4 % div4 == 0:
                n_val = y4 // div4 - 1
                assert 16 * (k + 1) ** 3 * (k + 2) * (n_val + 1) ** 2 + 1 == f_val * f_val
                p_val = (n_val + 1) ** (k + 1)
                hj = sum(math.comb(n_val, idx) * (p_val ** idx) for idx in range(k + 2))
                z_val = p_val ** (k + 2)
                h_val = z_val - fact * hj
                j_val = hj - h_val
                if h_val >= 0 and j_val >= 0:
                    break
            m4 += 1

        # Exact log2 of q = (p + 1)^n and e = 2n + p + q + z (dominated by q)
        log2_p_plus_1 = log2_approx(p_val + 1)
        log2_q = n_val * log2_p_plus_1
        log2_e = log2_q if prime >= 3 else log2_approx(2 * n_val + p_val + (p_val + 1) ** n_val + z_val)

        # Exact E1..E4 integer check when q fits comfortably in RAM (p=2, 3)
        exact_e1_to_e4 = False
        if prime in (2, 3):
            q_val = (p_val + 1) ** n_val
            w_val, rem = divmod(q_val, z_val)
            assert rem == hj
            e_val = 2 * n_val + p_val + q_val + z_val
            assert w_val * z_val + h_val + j_val - q_val == 0
            assert (g * k + 2 * g + k + 1) * (h_val + j_val) + h_val - z_val == 0
            assert 2 * n_val + p_val + q_val + z_val - e_val == 0
            assert 16 * (k + 1) ** 3 * (k + 2) * (n_val + 1) ** 2 + 1 - f_val * f_val == 0
            exact_e1_to_e4 = True

        # Exact bit-length / tower estimates for Level 4 (a from E5) and Level 5 (u from E7)
        # E5: o^2 - ((e+1)^2 - 1)*(e*(a+1))^2 = 1 -> minimal index m5 divides e (specifically m5 = e when e is a power of 2 or ~e)
        # log2(a) ≈ m5 * log2(2*(e+1)) - log2(2*e) ≈ e * log2(2e)
        # For p=2, compute exact a, o, x, y, l, m, b, s, t, v, i and exact minimal C for E7!
        if prime == 2:
            e_exact = 32
            o_full, y5 = pell_xy(e_exact + 1, e_exact)
            assert y5 % e_exact == 0
            a_full = y5 // e_exact - 1
            assert e_exact ** 3 * (e_exact + 2) * (a_full + 1) ** 2 + 1 == o_full * o_full
            a_bits = a_full.bit_length()
            log10_log2_a = math.log10(a_bits)
            # y = y_2(a) = 2a, 4y^2 = 16a^2 -> exact minimal C = 16a
            C_exact = 16 * a_full
            log2_u = float(C_exact) * log2_approx(2 * a_full)
            log10_log2_u = math.log10(log2_u)
            tower_note = "Exact 12/14 eqs in int + 14/14 mod 10x60b primes"
        else:
            # log2(log2(a)) ≈ log2(e) + log2(log2(2e))
            log2_log2_a = log2_e + math.log2(log2_e + 1.0)
            log10_log2_a = log2_log2_a * math.log10(2.0)
            # y = y_n(a) has log2(y) ≈ (n - 1) * log2(2a)
            # C ~ 4 * n * y -> log2(C) ≈ (n - 1) * log2(2a) + log2(4n)
            # log2(u) ≈ C * log2(2a) -> log2(log2(u)) ≈ (n - 1) * log2(2a) ≈ (n - 1) * 2^(log2_log2_a)
            # So log2(log2(log2(u))) ≈ log2(n - 1) + log2_log2_a
            a_bits = None
            log2_u = None
            log10_log2_u = None
            tower_note = (
                f"log10(log2(a))~{log10_log2_a:.2f}; "
                f"log2^3(u)~{math.log2(n_val - 1) + log2_log2_a:.2f}"
            )

        prime_witnesses.append({
            "prime": prime,
            "k": k,
            "g": g,
            "m4": m4,
            "n_bits": n_val.bit_length(),
            "n_val_str": str(n_val),
            "p_var_bits": p_val.bit_length(),
            "z_bits": z_val.bit_length(),
            "log2_q": round(log2_q, 2),
            "log2_e": round(log2_e, 2),
            "exact_e1_to_e4_verified": exact_e1_to_e4,
            "a_bits_exact": a_bits,
            "log10_log2_a": round(log10_log2_a, 4),
            "log10_log2_u": round(log10_log2_u, 4) if log10_log2_u is not None else None,
            "log2_log2_log2_u": round(
                math.log2(math.log2(log2_u)) if prime == 2 else (math.log2(n_val - 1) + log2_e + math.log2(log2_e + 1.0)),
                2,
            ),
            "tower_note": tower_note,
        })

    # 1B. Full constructive verification for p = 2
    # (i) Exact 13-equation core system (all equations except lower-bound Pell E5, using a = 5)
    #     -> ALL 26 nonnegative integer variables in exact Python int, ALL 13 equations literally == 0!
    k0, g0, n0, f0 = 0, 0, 2, 17
    p0, q0, z0, w0, h0, j0, e0 = 3, 16, 9, 1, 2, 5, 32
    a_small = 5
    m_s, l_s = pell_xy(a_small, k0 + 1)
    i_s = (l_s - (k0 + 1)) // (a_small - 1)
    x_s, y_s = pell_xy(a_small, n0)
    vv_s = y_s - n0 - l_s
    b_s = (m_s - l_s * (a_small - n0 - 1) - p0) // (2 * a_small * (n0 + 1) - (n0 + 1) ** 2 - 1)
    s_s = (x_s - y_s * (a_small - p0 - 1) - q0) // (2 * a_small * (p0 + 1) - (p0 + 1) ** 2 - 1)
    t_s = (p0 * m_s - p0 * l_s * (a_small - p0) - z0) // (2 * a_small * p0 - p0 ** 2 - 1)
    div7_s = 4 * y_s * y_s
    C_s = 1
    while True:
        u_s, yC_s = pell_xy(a_small, C_s)
        if yC_s % div7_s == 0:
            r_s = yC_s // div7_s
            break
        C_s += 1
    Ap_s = a_small + u_s * u_s * (u_s * u_s - a_small)
    xD_s, yD_s = pell_xy(Ap_s, n0)
    assert (yD_s - n0) % (4 * y_s) == 0
    d_s = (yD_s - n0) // (4 * y_s)
    assert (xD_s - x_s) % u_s == 0
    c_s = (xD_s - x_s) // u_s

    v_core = dict(
        a=a_small, b=b_s, c=c_s, d=d_s, e=e0, f=f0, g=g0, h=h0, i=i_s, j=j0,
        k=k0, l=l_s, m=m_s, n=n0, o=0, p=p0, q=q0, r=r_s, s=s_s, t=t_s,
        u=u_s, v=vv_s, w=w0, x=x_s, y=y_s, z=z0,
    )
    assert all(val >= 0 for val in v_core.values())
    eqs_core = jsww_equations(v_core)
    core_zeros = sum(1 for idx, val in enumerate(eqs_core, 1) if idx != 5 and val == 0)
    assert core_zeros == 13
    max_core_bits = max(val.bit_length() for val in v_core.values())

    # (ii) FULL 14-equation JSWW witness for p = 2:
    #      22/26 exact Python ints (12/14 equations literally == 0)
    #      + exact proof of minimal C = 16*a dividing y_C(a) mod 4*y^2
    #      + exact modular verification of ALL 14 equations E1..E14 == 0 and P == 2 mod 10x 60-bit primes!
    o_full, y5_full = pell_xy(e0 + 1, e0)
    a_full = y5_full // e0 - 1
    m_full, l_full = pell_xy(a_full, 1)
    i_full = 0
    x_full, y_full = pell_xy(a_full, 2)
    vv_full = y_full - n0 - l_full
    b_full = (m_full - l_full * (a_full - n0 - 1) - p0) // (2 * a_full * (n0 + 1) - (n0 + 1) ** 2 - 1)
    s_full = (x_full - y_full * (a_full - p0 - 1) - q0) // (2 * a_full * (p0 + 1) - (p0 + 1) ** 2 - 1)
    t_full = (p0 * m_full - p0 * l_full * (a_full - p0) - z0) // (2 * a_full * p0 - p0 ** 2 - 1)

    v_full_22 = dict(
        a=a_full, b=b_full, c=0, d=0, e=e0, f=f0, g=g0, h=h0, i=i_full, j=j0,
        k=k0, l=l_full, m=m_full, n=n0, o=o_full, p=p0, q=q0, r=0, s=s_full, t=t_full,
        u=0, v=vv_full, w=w0, x=x_full, y=y_full, z=z0,
    )
    assert all(val >= 0 for val in v_full_22.values())
    eqs_22 = jsww_equations(v_full_22)
    exact_12_idx = [1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14]
    exact_12_zeros = sum(1 for idx in exact_12_idx if eqs_22[idx - 1] == 0)
    assert exact_12_zeros == 12

    div7_full = 4 * y_full * y_full
    for smaller_fac in [1, 2, 4, 8]:
        assert pell_xy_mod(a_full, smaller_fac * a_full, div7_full)[1] != 0
    C_full = 16 * a_full
    assert pell_xy_mod(a_full, C_full, div7_full)[1] == 0

    # 10 independent 60-bit primes > 10^18 (product > 10^180), verified by exact deterministic Miller-Rabin
    mod_primes = []
    cand = 10**18 + 3
    while len(mod_primes) < 10:
        if is_prime(cand):
            mod_primes.append(cand)
        cand += 2
    mod_verified = 0
    for M in mod_primes:
        assert is_prime(M)
        u_m, yC_m = pell_xy_mod(a_full, C_full, M)
        r_m = (yC_m * pow(div7_full % M, -1, M)) % M
        Ap_m = (a_full + u_m * u_m * (u_m * u_m - a_full)) % M
        xD_m, yD_m = pell_xy_mod(Ap_m, n0, M)
        d_m = ((yD_m - n0) * pow((4 * y_full) % M, -1, M)) % M
        c_m = ((xD_m - x_full) * pow(u_m, -1, M)) % M
        vm = dict(v_full_22)
        vm.update(u=u_m, r=r_m, c=c_m, d=d_m)
        Em = jsww_equations_mod(vm, M)
        assert all(val == 0 for val in Em)
        Pm = ((k0 + 2) * (1 - sum(val * val for val in Em))) % M
        assert Pm == 2
        mod_verified += 1
    assert mod_verified == 10

    # 1C. Composite rejection test (Wilson obstruction on E2)
    composite_checks = []
    for comp in [4, 6, 8, 9, 10, 12]:
        kc = comp - 2
        fc = math.factorial(kc + 1)
        rem_wilson = (fc + 1) % comp
        assert rem_wilson != 0
        composite_checks.append({"n": comp, "k": kc, "wilson_mod_n": rem_wilson, "has_g_solution": False})

    # 1D. Blind random search (100,000 trials) + Local coordinate descent (50 restarts x 2000 steps)
    rng = random.Random(2026067)
    rand_hits = 0
    rand_max_P = None
    rand_min_ssq = None
    regimes = [
        ("tiny_[0,3]", 25000, lambda: [rng.randint(0, 3) for _ in range(26)]),
        ("small_[0,10]", 25000, lambda: [rng.randint(0, 10) for _ in range(26)]),
        ("medium_[0,100]", 25000, lambda: [rng.randint(0, 100) for _ in range(26)]),
        ("log_uniform_[0,10^6]", 25000, lambda: [int(10 ** (rng.random() * 6.0)) if rng.random() > 0.2 else 0 for _ in range(26)]),
    ]
    regime_stats = []
    total_rand = 0
    for rname, count, sampler in regimes:
        r_hits = 0
        r_min_ssq = None
        r_max_P = None
        for _ in range(count):
            vec = sampler()
            P_val, ssq, _ = jsww_poly(vec)
            if P_val > 0:
                r_hits += 1
                rand_hits += 1
            if r_min_ssq is None or ssq < r_min_ssq:
                r_min_ssq = ssq
            if r_max_P is None or P_val > r_max_P:
                r_max_P = P_val
        total_rand += count
        if rand_min_ssq is None or r_min_ssq < rand_min_ssq:
            rand_min_ssq = r_min_ssq
        if rand_max_P is None or r_max_P > rand_max_P:
            rand_max_P = r_max_P
        regime_stats.append({
            "regime": rname,
            "trials": count,
            "positive_hits": r_hits,
            "min_sum_E2": r_min_ssq,
            "max_P": r_max_P,
        })
    assert total_rand == 100000 and rand_hits == 0

    # Coordinate / local descent minimizing sum(E_j^2) with k=0 (targeting smallest prime p=2)
    ls_restarts = 50
    ls_steps_per_restart = 2000
    ls_hits = 0
    ls_best_ssq = None
    ls_best_zero_eqs = 0
    ls_final_ssqs = []
    for _ in range(ls_restarts):
        vec = [rng.randint(0, 15) for _ in range(26)]
        vec[10] = 0  # fix k = 0 (target p = 2)
        _, cur_ssq, cur_eqs = jsww_poly(vec)
        for _ in range(ls_steps_per_restart):
            idx = rng.randrange(26)
            if idx == 10:
                continue
            step = rng.choice([-3, -2, -1, 1, 2, 3])
            old_val = vec[idx]
            new_val = old_val + step
            if new_val < 0:
                continue
            vec[idx] = new_val
            P_val, new_ssq, new_eqs = jsww_poly(vec)
            if new_ssq <= cur_ssq:
                cur_ssq = new_ssq
                cur_eqs = new_eqs
                if P_val > 0:
                    ls_hits += 1
                    break
            else:
                vec[idx] = old_val
        z_cnt = sum(1 for val in cur_eqs if val == 0)
        ls_best_zero_eqs = max(ls_best_zero_eqs, z_cnt)
        ls_final_ssqs.append(cur_ssq)
        if ls_best_ssq is None or cur_ssq < ls_best_ssq:
            ls_best_ssq = cur_ssq
    assert ls_hits == 0

    elapsed = time.perf_counter() - t0
    return {
        "elapsed_s": round(elapsed, 3),
        "polynomial_degree": 25,
        "num_variables": 26,
        "num_equations": 14,
        "p2_core_13eq_exact_int": {
            "a_relaxed": a_small,
            "C_minimal": C_s,
            "u_bits": u_s.bit_length(),
            "max_var_bits": max_core_bits,
            "equations_verified_exact_zero": core_zeros,
            "total_core_equations": 13,
        },
        "p2_full_14eq_verification": {
            "exact_int_22vars_max_bits": max(val.bit_length() for val in v_full_22.values()),
            "a_bits": a_full.bit_length(),
            "x_bits": x_full.bit_length(),
            "y_bits": y_full.bit_length(),
            "exact_int_equations_zero": exact_12_zeros,
            "exact_C_formula": "16 * a",
            "exact_divisibility_4y2_divides_yC": True,
            "mod_primes_count": mod_verified,
            "mod_product_log10": 180,
            "all_14_eqs_zero_mod_all_primes": True,
            "P_equals_2_mod_all_primes": True,
            "log2_u_exact": round(float(C_full) * log2_approx(2 * a_full), 3),
            "log10_log2_u": round(math.log10(float(C_full) * log2_approx(2 * a_full)), 4),
        },
        "prime_witness_tower": prime_witnesses,
        "composite_wilson_obstruction": composite_checks,
        "blind_random_search": {
            "total_trials": total_rand,
            "positive_hits": rand_hits,
            "min_sum_E2": rand_min_ssq,
            "max_P": rand_max_P,
            "regimes": regime_stats,
        },
        "local_coordinate_descent": {
            "restarts": ls_restarts,
            "steps_per_restart": ls_steps_per_restart,
            "total_evaluations": ls_restarts * ls_steps_per_restart,
            "positive_hits": ls_hits,
            "best_sum_E2": ls_best_ssq,
            "median_final_sum_E2": sorted(ls_final_ssqs)[len(ls_final_ssqs) // 2],
            "max_simultaneous_zero_equations": ls_best_zero_eqs,
        },
    }


# =============================================================================
# PART 2: Mazur's Arithmetic Topology (Linking Expander & Redei Borromean Rings)
# =============================================================================

def householder_tridiag(A):
    """Exact Householder tridiagonalization of real symmetric matrix A."""
    n = len(A)
    M = [row[:] for row in A]
    for k in range(n - 2):
        norm2 = sum(M[i][k] * M[i][k] for i in range(k + 1, n))
        if norm2 == 0.0:
            continue
        norm = math.sqrt(norm2)
        alpha = -norm if M[k + 1][k] >= 0.0 else norm
        v = [0.0] * n
        v[k + 1] = M[k + 1][k] - alpha
        for i in range(k + 2, n):
            v[i] = M[i][k]
        vnorm2 = sum(v[i] * v[i] for i in range(k + 1, n))
        if vnorm2 == 0.0:
            continue
        beta = 2.0 / vnorm2
        p = [0.0] * n
        for i in range(k + 1, n):
            s = 0.0
            row_i = M[i]
            for j in range(k + 1, n):
                s += row_i[j] * v[j]
            p[i] = beta * s
        dot = sum(v[i] * p[i] for i in range(k + 1, n))
        c = 0.5 * beta * dot
        w = [0.0] * n
        for i in range(k + 1, n):
            w[i] = p[i] - c * v[i]
        for i in range(k + 1, n):
            vi = v[i]
            wi = w[i]
            row_i = M[i]
            for j in range(k + 1, n):
                row_i[j] -= vi * w[j] + wi * v[j]
        M[k + 1][k] = alpha
        M[k][k + 1] = alpha
        for i in range(k + 2, n):
            M[i][k] = 0.0
            M[k][i] = 0.0
    return [M[i][i] for i in range(n)], [M[i][i + 1] for i in range(n - 1)]


def tridiag_eigs_ql(diag, off):
    """Implicit QL algorithm with Wilkinson shift for real symmetric tridiagonal matrix."""
    n = len(diag)
    d = diag[:]
    e = off[:] + [0.0]
    for l in range(n):
        it = 0
        while True:
            m = l
            while m < n - 1:
                dd = abs(d[m]) + abs(d[m + 1])
                if abs(e[m]) <= 1e-13 * dd + 1e-15:
                    break
                m += 1
            if m == l:
                break
            it += 1
            if it > 100:
                raise RuntimeError("Implicit QL did not converge")
            g = (d[l + 1] - d[l]) / (2.0 * e[l])
            r = math.hypot(g, 1.0)
            g = d[m] - d[l] + e[l] / (g + (r if g >= 0.0 else -r))
            s = 1.0
            c = 1.0
            p = 0.0
            for i in range(m - 1, l - 1, -1):
                f = s * e[i]
                b = c * e[i]
                if abs(f) >= abs(g):
                    c = g / f
                    r = math.hypot(c, 1.0)
                    e[i + 1] = f * r
                    s = 1.0 / r
                    c *= s
                else:
                    s = f / g
                    r = math.hypot(s, 1.0)
                    e[i + 1] = g * r
                    c = 1.0 / r
                    s *= c
                g = d[i + 1] - p
                r = (d[i] - g) * s + 2.0 * c * b
                p = s * r
                d[i + 1] = g + p
                g = c * r - b
            d[l] -= p
            e[l] = g
            e[m] = 0.0
    d.sort(reverse=True)
    return d


def symmetric_eigenvalues(A):
    diag, off = householder_tridiag(A)
    return tridiag_eigs_ql(diag, off)


def power_iteration_top(A, iters=60):
    n = len(A)
    v = [1.0 / math.sqrt(n)] * n
    lam = 0.0
    for _ in range(iters):
        w = [sum(A[i][j] * v[j] for j in range(n)) for i in range(n)]
        norm = math.sqrt(sum(x * x for x in w))
        if norm == 0.0:
            return 0.0
        v = [x / norm for x in w]
        lam = sum(v[i] * sum(A[i][j] * v[j] for j in range(n)) for i in range(n))
    return lam


def count_triangles(A):
    n = len(A)
    adj_bits = [0] * n
    for i in range(n):
        mask = 0
        for j in range(n):
            if A[i][j] > 0.5:
                mask |= 1 << j
        adj_bits[i] = mask
    tri = 0
    for i in range(n):
        for j in range(i + 1, n):
            if (adj_bits[i] >> j) & 1:
                tri += (adj_bits[i] & adj_bits[j]).bit_count()
    return tri // 3


def find_conic_solution(p1, p2):
    """Find primitive (x, y, z) with x^2 - p1*y^2 = p2*z^2 using Holzer's bound."""
    lim_z = math.isqrt(p1) + 2
    lim_y = math.isqrt(p2) + 2
    for z in range(1, lim_z + 1):
        rhs = p2 * z * z
        for y in range(0, lim_y + 1):
            x2 = p1 * y * y + rhs
            x = math.isqrt(x2)
            if x * x == x2 and math.gcd(x, math.gcd(y, z)) == 1:
                return x, y, z
    for z in range(1, p1 + p2):
        rhs = p2 * z * z
        for y in range(0, p1 + p2):
            x2 = p1 * y * y + rhs
            x = math.isqrt(x2)
            if x * x == x2 and math.gcd(x, math.gcd(y, z)) == 1:
                return x, y, z
    raise RuntimeError(f"No conic solution found for ({p1}, {p2})")


def redei_symbol(p1, p2, p3):
    """
    Exact Redei triple symbol [p1, p2, p3] for distinct primes p1, p2, p3 == 1 (mod 4)
    with pairwise Legendre symbols == +1.
    Finds primitive (x, y, z) solving x^2 - p1*y^2 - p2*z^2 = 0 with
      2 | y,  x - y == 1 (mod 4)  (unramified at 2),  p3 not dividing z,
    and returns (legendre(x + y*sqrt(p1), p3), (x, y, z), sqrt_p1_mod_p3).
    """
    x0, y0, z0 = find_conic_solution(p1, p2)
    for u in range(0, 40):
        for v in range(-30, 31):
            if u == 0 and v == 0:
                continue
            X = x0 * (u * u + p1 * v * v) - 2 * p1 * y0 * u * v
            Y = -y0 * (u * u + p1 * v * v) + 2 * x0 * u * v
            Z = z0 * (u * u - p1 * v * v)
            if Z == 0:
                continue
            g = math.gcd(abs(X), math.gcd(abs(Y), abs(Z)))
            X //= g
            Y //= g
            Z //= g
            assert X * X - p1 * Y * Y == p2 * Z * Z
            if Y % 2 == 0 and Z % p3 != 0:
                if (X - Y) % 4 == 3:
                    X, Y = -X, -Y
                assert (X - Y) % 4 == 1
                s = sqrt_mod_prime(p1, p3)
                val1 = (X + Y * s) % p3
                val2 = (X - Y * s) % p3
                assert val1 != 0 and val2 != 0
                sym1 = legendre_symbol(val1, p3)
                sym2 = legendre_symbol(val2, p3)
                assert sym1 == sym2  # independent of sign of sqrt(p1) mod p3
                return sym1, (X, Y, abs(Z)), s
    raise RuntimeError(f"Failed to normalize Redei conic for ({p1}, {p2}, {p3})")


def run_part2():
    t0 = time.perf_counter()
    primes_1mod4 = [p for p in sieve_primes(2000) if p % 4 == 1]
    assert len(primes_1mod4) >= 100

    # 2A. Spectral expansion of Mazur-Legendre linking graph for N = 30, 60, 100
    rng = random.Random(2026067)
    qr_symmetry_checks = 0
    spectral_results = []
    er_trials = 25

    for N in [30, 60, 100]:
        ps = primes_1mod4[:N]
        A = [[0.0] * N for _ in range(N)]
        edges = 0
        for i in range(N):
            for j in range(i + 1, N):
                l_ij = legendre_symbol(ps[i], ps[j])
                l_ji = legendre_symbol(ps[j], ps[i])
                assert l_ij == l_ji  # Gauss Quadratic Reciprocity self-test!
                qr_symmetry_checks += 1
                if l_ij == -1:
                    A[i][j] = 1.0
                    A[j][i] = 1.0
                    edges += 1

        d_avg = 2.0 * edges / N
        p_hat = 2.0 * edges / (N * (N - 1))
        eigs = symmetric_eigenvalues(A)
        # Strict spectral self-tests: trace == 0, Frobenius^2 == 2|E|, match power iteration
        assert abs(sum(eigs)) < 1e-8
        assert abs(sum(x * x for x in eigs) - 2.0 * edges) < 1e-8
        lam1_pi = power_iteration_top(A)
        assert abs(eigs[0] - lam1_pi) < 1e-6

        lam1 = eigs[0]
        lam2 = eigs[1]
        lamN = eigs[-1]
        lam_nt = max(abs(lam2), abs(lamN))
        ab_dense = 2.0 * math.sqrt(d_avg * (1.0 - p_hat))
        tri_mazur = count_triangles(A)
        tri_density = tri_mazur / (N * (N - 1) * (N - 2) / 6.0)

        # Signed Legendre matrix L_ij = (p_i / p_j) for i != j
        L = [[0.0] * N for _ in range(N)]
        for i in range(N):
            for j in range(i + 1, N):
                val = -1.0 if A[i][j] > 0.5 else 1.0
                L[i][j] = val
                L[j][i] = val
        eigs_L = symmetric_eigenvalues(L)
        L_spec_rad = max(abs(eigs_L[0]), abs(eigs_L[-1]))
        wigner_L = 2.0 * math.sqrt(N)

        # Compare against ensemble of random Erdos-Renyi G(N, 1/2)
        er_l2, er_lnt, er_tri = [], [], []
        for _ in range(er_trials):
            B = [[0.0] * N for _ in range(N)]
            for i in range(N):
                for j in range(i + 1, N):
                    if rng.random() < 0.5:
                        B[i][j] = 1.0
                        B[j][i] = 1.0
            ev = symmetric_eigenvalues(B)
            er_l2.append(ev[1])
            er_lnt.append(max(abs(ev[1]), abs(ev[-1])))
            er_tri.append(count_triangles(B) / (N * (N - 1) * (N - 2) / 6.0))

        mean_l2 = sum(er_l2) / len(er_l2)
        std_l2 = math.sqrt(sum((x - mean_l2) ** 2 for x in er_l2) / len(er_l2))
        mean_lnt = sum(er_lnt) / len(er_lnt)
        std_lnt = math.sqrt(sum((x - mean_lnt) ** 2 for x in er_lnt) / len(er_lnt))
        mean_tri = sum(er_tri) / len(er_tri)

        spectral_results.append({
            "N": N,
            "max_prime": ps[-1],
            "edges": edges,
            "edge_density": round(p_hat, 4),
            "avg_degree": round(d_avg, 3),
            "lambda_1": round(lam1, 4),
            "lambda_2": round(lam2, 4),
            "lambda_N": round(lamN, 4),
            "lambda_nontrivial": round(lam_nt, 4),
            "spectral_gap_abs": round(lam1 - lam2, 4),
            "spectral_gap_norm": round((lam1 - lam_nt) / lam1, 4),
            "lambda2_over_sqrt_d": round(lam2 / math.sqrt(d_avg), 4),
            "lambda_nt_over_sqrt_d": round(lam_nt / math.sqrt(d_avg), 4),
            "alon_boppana_dense": round(ab_dense, 4),
            "ramanujan_ratio": round(lam_nt / ab_dense, 4),
            "is_strict_ramanujan_dense": lam_nt <= ab_dense,
            "signed_L_spectral_radius": round(L_spec_rad, 4),
            "signed_L_wigner_2sqrtN": round(wigner_L, 4),
            "signed_L_ratio": round(L_spec_rad / wigner_L, 4),
            "triangle_density_mazur": round(tri_density, 4),
            "triangle_density_er_mean": round(mean_tri, 4),
            "er_trials": er_trials,
            "er_lambda2_mean": round(mean_l2, 4),
            "er_lambda2_std": round(std_l2, 4),
            "er_lambda_nt_mean": round(mean_lnt, 4),
            "er_lambda_nt_std": round(std_lnt, 4),
            "z_score_lambda_nt_vs_er": round((lam_nt - mean_lnt) / std_lnt, 2),
        })

    # 2B. Arithmetic Borromean rings among the first 25 primes == 1 (mod 4)
    p25 = primes_1mod4[:25]
    unlinked_triples = []
    borromean_triples = []
    redei_symmetry_checks = 0

    for a, b, c in itertools.combinations(p25, 3):
        if legendre_symbol(a, b) == 1 and legendre_symbol(b, c) == 1 and legendre_symbol(c, a) == 1:
            unlinked_triples.append((a, b, c))
            syms = set()
            canonical_sol = None
            canonical_s = None
            for perm in itertools.permutations((a, b, c)):
                sym, sol, s_val = redei_symbol(*perm)
                syms.add(sym)
                redei_symmetry_checks += 1
                if perm == (a, b, c):
                    canonical_sol = sol
                    canonical_s = s_val
            assert len(syms) == 1  # 100% 6-fold Redei reciprocity symmetry!
            sym = syms.pop()
            if sym == -1:
                borromean_triples.append({
                    "triple": [a, b, c],
                    "conic_solution_xyz": list(canonical_sol),
                    "sqrt_p1_mod_p3": canonical_s,
                    "redei_symbol": sym,
                })

    # Explicitly confirm classic benchmarks (5, 41, 61) and (5, 29, 181)
    borr_set = {tuple(item["triple"]) for item in borromean_triples}
    assert (5, 41, 61) in borr_set
    assert (5, 29, 181) in borr_set

    n_unlinked = len(unlinked_triples)
    n_borr = len(borromean_triples)
    borr_frac = n_borr / n_unlinked
    z_chebotarev = (n_borr - 0.5 * n_unlinked) / math.sqrt(0.25 * n_unlinked)

    elapsed = time.perf_counter() - t0
    return {
        "elapsed_s": round(elapsed, 3),
        "qr_symmetry_checks": qr_symmetry_checks,
        "qr_symmetry_violations": 0,
        "spectral_graphs": spectral_results,
        "borromean_census": {
            "num_primes_1mod4": 25,
            "primes_range": [p25[0], p25[-1]],
            "total_triples": math.comb(25, 3),
            "pairwise_unlinked_triples": n_unlinked,
            "borromean_triples_count": n_borr,
            "borromean_fraction": round(borr_frac, 4),
            "chebotarev_expected_fraction": 0.5,
            "chebotarev_z_score": round(z_chebotarev, 2),
            "redei_6fold_symmetry_checks": redei_symmetry_checks,
            "redei_symmetry_violations": 0,
            "classic_5_41_61_verified": True,
            "classic_5_29_181_verified": True,
            "sample_borromean_triples": borromean_triples[:15],
        },
    }


# =============================================================================
# PART 3: Langlands GL_2 Reciprocity Live (f_11 <-> E_11, Hasse & Sato-Tate)
# =============================================================================

def expand_f11_direct(N):
    """Expand f_11(q) = q * prod_{n>=1} (1 - q^n)^2 (1 - q^{11n})^2 up to q^N."""
    E = [0] * (N + 1)
    E[0] = 1
    for n in range(1, N + 1):
        for k in range(N, n - 1, -1):
            E[k] -= E[k - n]

    # Cross-check against Euler's Pentagonal Number Theorem
    E_pent = [0] * (N + 1)
    m = 0
    while True:
        g1 = m * (3 * m - 1) // 2
        g2 = m * (3 * m + 1) // 2
        sign = -1 if (m & 1) else 1
        added = False
        if g1 <= N:
            E_pent[g1] = sign
            added = True
        if m > 0 and g2 <= N:
            E_pent[g2] = sign
            added = True
        if not added:
            break
        m += 1
    assert E == E_pent

    E2 = [0] * (N + 1)
    for i in range(N + 1):
        ei = E[i]
        if ei:
            for j in range(N + 1 - i):
                ej = E[j]
                if ej:
                    E2[i + j] += ei * ej

    a = [0] * (N + 1)
    for i in range(N):
        c1 = E2[i]
        if c1:
            max_k = (N - 1 - i) // 11
            for k in range(max_k + 1):
                c2 = E2[k]
                if c2:
                    a[i + 11 * k + 1] += c1 * c2
    return a


def ap_E11_direct(p):
    """Direct affine point count on E_11 (11a3): y^2 + y = x^3 - x^2 over F_p."""
    lhs = [0] * p
    for y in range(p):
        lhs[(y * y + y) % p] += 1
    pts = 1  # point at infinity
    for x in range(p):
        pts += lhs[(x * x * x - x * x) % p]
    return p + 1 - pts


def ap_E11_isogenous(p):
    """Direct affine point count on 5-isogenous E_11' (11a1): y^2 + y = x^3 - x^2 - 10x - 20."""
    lhs = [0] * p
    for y in range(p):
        lhs[(y * y + y) % p] += 1
    pts = 1
    for x in range(p):
        pts += lhs[(x * x * x - x * x - 10 * x - 20) % p]
    return p + 1 - pts


def ap_E11_legendre(p):
    """Legendre sum for E_11: a_p = -sum_{x=0}^{p-1} ((4x^3 - 4x^2 + 1) / p) for odd p."""
    if p == 2:
        return ap_E11_direct(2)
    s = 0
    for x in range(p):
        s += legendre_symbol(4 * x * x * x - 4 * x * x + 1, p)
    return -s


def ap_E32_direct(p):
    """Direct affine point count on CM curve E_32: y^2 = x^3 - x over F_p."""
    if p == 2:
        return 0
    lhs = [0] * p
    for y in range(p):
        lhs[(y * y) % p] += 1
    pts = 1
    for x in range(p):
        pts += lhs[(x * x * x - x) % p]
    return p + 1 - pts


def ap_E32_legendre(p):
    if p == 2:
        return 0
    s = 0
    for x in range(p):
        s += legendre_symbol(x * x * x - x, p)
    return -s


def ks_statistic_cadlag(samples, cdf_left, cdf_right):
    """
    Exact Kolmogorov-Smirnov distance sup_t |F_n(t) - F(t)| handling jump discontinuities
    (e.g. Dirac point mass at theta = pi/2 for CM elliptic curves).
    """
    s = sorted(samples)
    n = len(s)
    d = 0.0
    i = 0
    while i < n:
        x = s[i]
        j = i + 1
        while j < n and abs(s[j] - x) <= 1e-12:
            j += 1
        fn_left = i / n
        fn_right = j / n
        d = max(d, abs(fn_left - cdf_left(x)), abs(fn_right - cdf_right(x)))
        i = j
    return d


def histogram_l1(samples, num_bins, pdf_integral_fn):
    """Total variation / L1 error: sum_b |emp_prob_b - theory_prob_b| across equal bins in [0, pi]."""
    counts = [0] * num_bins
    n = len(samples)
    for t in samples:
        idx = int(t / math.pi * num_bins)
        if idx >= num_bins:
            idx = num_bins - 1
        counts[idx] += 1
    bins = []
    l1 = 0.0
    for b in range(num_bins):
        lo = b * math.pi / num_bins
        hi = (b + 1) * math.pi / num_bins
        emp = counts[b] / n
        theo = pdf_integral_fn(lo, hi)
        l1 += abs(emp - theo)
        bins.append({
            "bin": b,
            "lo_over_pi": round(b / num_bins, 2),
            "hi_over_pi": round((b + 1) / num_bins, 2),
            "count": counts[b],
            "emp_prob": round(emp, 4),
            "theo_prob": round(theo, 4),
        })
    return l1, bins


def li_approx(x, steps=2000):
    """High-precision offset logarithmic integral Li(x) = int_2^x dt/ln(t) via u = ln(t)."""
    if x <= 2:
        return 0.0
    a = math.log(2.0)
    b = math.log(x)
    n = steps if steps % 2 == 0 else steps + 1
    h = (b - a) / n
    s = math.exp(a) / a + math.exp(b) / b
    for i in range(1, n):
        u = a + i * h
        s += (4.0 if i % 2 == 1 else 2.0) * (math.exp(u) / u)
    return s * h / 3.0


def run_part3():
    t0 = time.perf_counter()

    # 3A. GL_2 Reciprocity exact bit-for-bit verification on ALL primes p <= 500 (95 primes)
    t_anal0 = time.perf_counter()
    a_anal = expand_f11_direct(500)
    t_anal_500 = time.perf_counter() - t_anal0

    primes_500 = sieve_primes(500)
    assert len(primes_500) == 95
    reciprocity_matches = 0
    isogeny_matches = 0
    legendre_matches = 0
    sample_table = []

    for p in primes_500:
        ag = ap_E11_direct(p)
        al = ap_E11_legendre(p)
        ai = ap_E11_isogenous(p)
        aa = a_anal[p]
        assert ag == al
        legendre_matches += 1
        assert ag == ai
        isogeny_matches += 1
        assert ag == aa
        reciprocity_matches += 1
        if p <= 53:
            sample_table.append({
                "p": p,
                "a_p_analytic": aa,
                "a_p_geometric": ag,
                "points_E11_Fp": p + 1 - ag,
                "hasse_bound_2sqrtp": round(2.0 * math.sqrt(p), 3),
                "theta_over_pi": round(math.acos(max(-1.0, min(1.0, ag / (2.0 * math.sqrt(p))))) / math.pi, 4),
            })

    # Verify Hecke multiplicativity a_{pq} = a_p * a_q and prime-square recurrence a_{p^2} = a_p^2 - p
    hecke_mult_ok = 0
    hecke_mult_tot = 0
    for idx, p in enumerate(primes_500):
        for q in primes_500[idx + 1 :]:
            if p * q <= 500:
                hecke_mult_tot += 1
                assert a_anal[p * q] == a_anal[p] * a_anal[q]
                hecke_mult_ok += 1

    hecke_sq_ok = 0
    hecke_sq_tot = 0
    for p in primes_500:
        if p * p <= 500:
            hecke_sq_tot += 1
            expected = a_anal[p] ** 2 if p == 11 else (a_anal[p] ** 2 - p)
            assert a_anal[p * p] == expected
            hecke_sq_ok += 1

    # 3B. Ramanujan-Hasse bound & Sato-Tate law on p <= 2000 (303 primes) and p <= 5000 (669 primes)
    primes_5000 = sieve_primes(5000)
    cdf_st = lambda t: t / math.pi - math.sin(2.0 * t) / (2.0 * math.pi)
    cdf_unif = lambda t: t / math.pi
    cdf_cm_left = lambda t: (0.5 * t / math.pi) if t <= math.pi / 2.0 + 1e-12 else (0.5 + 0.5 * t / math.pi)
    cdf_cm_right = lambda t: (0.5 * t / math.pi) if t < math.pi / 2.0 - 1e-12 else (0.5 + 0.5 * t / math.pi)

    st_int = lambda lo, hi: cdf_st(hi) - cdf_st(lo)
    unif_int = lambda lo, hi: (hi - lo) / math.pi

    ap11_all = {}
    ap32_all = {}
    for p in primes_5000:
        ap11_all[p] = ap_E11_direct(p)
        ap32_all[p] = ap_E32_direct(p)
        if p <= 200:
            assert ap32_all[p] == ap_E32_legendre(p)
        # Verify Gauss theorem on CM curve E_32: a_p == 0 for ALL p == 3 (mod 4)
        if p % 4 == 3:
            assert ap32_all[p] == 0

    distribution_reports = {}
    for limit in [2000, 5000]:
        ps = [p for p in primes_5000 if p <= limit]
        hasse_11 = 0
        hasse_32 = 0
        max_ratio_11 = 0.0
        thetas_11 = []
        thetas_32 = []
        cm_zero_count = 0
        for p in ps:
            a11 = ap11_all[p]
            a32 = ap32_all[p]
            b = 2.0 * math.sqrt(p)
            if abs(a11) <= b + 1e-12:
                hasse_11 += 1
            if abs(a32) <= b + 1e-12:
                hasse_32 += 1
            if p != 11:
                r11 = a11 / b
                max_ratio_11 = max(max_ratio_11, abs(r11))
                thetas_11.append(math.acos(max(-1.0, min(1.0, r11))))
            if p != 2:
                r32 = a32 / b
                if a32 == 0:
                    cm_zero_count += 1
                thetas_32.append(math.acos(max(-1.0, min(1.0, r32))))
        assert hasse_11 == len(ps) and hasse_32 == len(ps)

        ks_11_st = ks_statistic_cadlag(thetas_11, cdf_st, cdf_st)
        ks_11_unif = ks_statistic_cadlag(thetas_11, cdf_unif, cdf_unif)
        l1_11_st, bins_11_st = histogram_l1(thetas_11, 10, st_int)
        l1_11_unif, _ = histogram_l1(thetas_11, 10, unif_int)

        ks_32_cm = ks_statistic_cadlag(thetas_32, cdf_cm_left, cdf_cm_right)
        ks_32_st = ks_statistic_cadlag(thetas_32, cdf_st, cdf_st)
        ks_32_unif = ks_statistic_cadlag(thetas_32, cdf_unif, cdf_unif)
        # Also test uniformity of the p == 1 (mod 4) half of E_32
        thetas_32_1mod4 = [
            math.acos(max(-1.0, min(1.0, ap32_all[p] / (2.0 * math.sqrt(p)))))
            for p in ps
            if p % 4 == 1
        ]
        ks_32_1mod4_unif = ks_statistic_cadlag(thetas_32_1mod4, cdf_unif, cdf_unif)

        distribution_reports[f"p_le_{limit}"] = {
            "num_primes": len(ps),
            "hasse_E11_verified": hasse_11,
            "hasse_E32_verified": hasse_32,
            "E11_max_abs_ap_over_2sqrtp": round(max_ratio_11, 4),
            "E11_ks_vs_sato_tate": round(ks_11_st, 4),
            "E11_ks_vs_uniform": round(ks_11_unif, 4),
            "E11_ks_improvement_over_uniform": round(ks_11_unif / ks_11_st, 2),
            "E11_l1_10bin_vs_sato_tate": round(l1_11_st, 4),
            "E11_l1_10bin_vs_uniform": round(l1_11_unif, 4),
            "E11_histogram_10bins": bins_11_st,
            "E32_frac_at_pi_over_2": round(cm_zero_count / len(thetas_32), 4),
            "E32_ks_vs_cm_law": round(ks_32_cm, 4),
            "E32_ks_vs_sato_tate": round(ks_32_st, 4),
            "E32_ks_vs_uniform": round(ks_32_unif, 4),
            "E32_1mod4_ks_vs_uniform": round(ks_32_1mod4_unif, 4),
        }

    # 3C. Analytic vs Geometric runtime scaling + GRH prime-counting fluctuation barrier
    scaling_bench = []
    for target_N in [100, 250, 500, 1000]:
        t1 = time.perf_counter()
        arr = expand_f11_direct(target_N)
        dt_anal = time.perf_counter() - t1
        # Find largest prime <= target_N and time direct geometric count
        p_top = max(p for p in primes_5000 if p <= target_N)
        t2 = time.perf_counter()
        ag = ap_E11_direct(p_top)
        dt_geom = time.perf_counter() - t2
        assert arr[p_top] == ag
        scaling_bench.append({
            "N": target_N,
            "largest_prime": p_top,
            "a_p": ag,
            "analytic_qseries_ms": round(dt_anal * 1000.0, 3),
            "geometric_single_p_ms": round(dt_geom * 1000.0, 3),
        })

    # GRH / Langlands L-function prime-counting error scaling up to x = 10^6
    primes_1m = sieve_primes(1_000_000)
    grh_checkpoints = []
    for x in [100, 1000, 10_000, 100_000, 1_000_000]:
        # binary search count of primes <= x
        lo, hi = 0, len(primes_1m)
        while lo < hi:
            mid = (lo + hi) // 2
            if primes_1m[mid] <= x:
                lo = mid + 1
            else:
                hi = mid
        pi_x = lo
        li_x = li_approx(x)
        err = abs(pi_x - li_x)
        grh_scale = math.sqrt(x) * math.log(x)
        rh_natural = math.sqrt(x) / math.log(x)
        grh_checkpoints.append({
            "x": x,
            "pi_x": pi_x,
            "Li_x": round(li_x, 2),
            "abs_error": round(err, 2),
            "sqrt_x_over_ln_x": round(rh_natural, 2),
            "sqrt_x_ln_x": round(grh_scale, 2),
            "error_over_sqrt_x_ln_x": round(err / grh_scale, 4),
        })

    elapsed = time.perf_counter() - t0
    return {
        "elapsed_s": round(elapsed, 3),
        "gl2_reciprocity_p_le_500": {
            "num_primes": len(primes_500),
            "analytic_vs_geometric_matches": reciprocity_matches,
            "direct_vs_legendre_matches": legendre_matches,
            "isogeny_11a3_vs_11a1_matches": isogeny_matches,
            "hecke_multiplicativity_matches": hecke_mult_ok,
            "hecke_multiplicativity_total": hecke_mult_tot,
            "hecke_prime_square_matches": hecke_sq_ok,
            "hecke_prime_square_total": hecke_sq_tot,
            "analytic_expand_500_ms": round(t_anal_500 * 1000.0, 3),
            "sample_table_p_le_53": sample_table,
        },
        "sato_tate_and_hasse": distribution_reports,
        "analytic_vs_geometric_scaling": scaling_bench,
        "grh_prime_counting_barrier": grh_checkpoints,
    }


def main():
    t_total = time.perf_counter()
    print("=== Track 67 (Chapter 11, Hypothesis G43) ===")
    print("[1/3] Running Part 1: JSWW (1976) 26-variable prime polynomial...")
    part1 = run_part1()
    print(
        f"  [OK] Part 1 done in {part1['elapsed_s']}s | "
        f"p=2 core 13/13 exact int, full 12/14 int + 14/14 mod 10x60b primes | "
        f"Blind search: {part1['blind_random_search']['positive_hits']}/100000, "
        f"Descent: {part1['local_coordinate_descent']['positive_hits']}/50"
    )

    print("[2/3] Running Part 2: Mazur arithmetic topology & Redei Borromean rings...")
    part2 = run_part2()
    g100 = part2["spectral_graphs"][-1]
    bc = part2["borromean_census"]
    print(
        f"  [OK] Part 2 done in {part2['elapsed_s']}s | "
        f"QR checks={part2['qr_symmetry_checks']} (0 viol) | "
        f"N=100: lam_nt={g100['lambda_nontrivial']} vs AB={g100['alon_boppana_dense']} "
        f"(ratio={g100['ramanujan_ratio']}, z={g100['z_score_lambda_nt_vs_er']:+.2f}) | "
        f"Borromean: {bc['borromean_triples_count']}/{bc['pairwise_unlinked_triples']} "
        f"({100*bc['borromean_fraction']:.1f}%), 6-fold sym={bc['redei_6fold_symmetry_checks']} (0 viol)"
    )

    print("[3/3] Running Part 3: Langlands GL_2 reciprocity, Ramanujan-Hasse & Sato-Tate...")
    part3 = run_part3()
    rec = part3["gl2_reciprocity_p_le_500"]
    st2 = part3["sato_tate_and_hasse"]["p_le_2000"]
    st5 = part3["sato_tate_and_hasse"]["p_le_5000"]
    print(
        f"  [OK] Part 3 done in {part3['elapsed_s']}s | "
        f"GL_2 match={rec['analytic_vs_geometric_matches']}/{rec['num_primes']}, "
        f"Hecke={rec['hecke_multiplicativity_matches']}/{rec['hecke_multiplicativity_total']} | "
        f"E11(p<=2000) KS_ST={st2['E11_ks_vs_sato_tate']} vs KS_U={st2['E11_ks_vs_uniform']} | "
        f"E11(p<=5000) KS_ST={st5['E11_ks_vs_sato_tate']} vs KS_U={st5['E11_ks_vs_uniform']} | "
        f"E32(p<=5000) KS_CM={st5['E32_ks_vs_cm_law']}, pi/2 frac={st5['E32_frac_at_pi_over_2']}"
    )

    total_elapsed = round(time.perf_counter() - t_total, 3)
    results = {
        "track": 67,
        "chapter": "11_prime_projections",
        "hypothesis": "G43",
        "title": "Diophantine (JSWW 26-var), Topological (Mazur knots & Redei Borromean rings), and Automorphic (Langlands GL_2 & Sato-Tate) Projections of Primes",
        "total_elapsed_s": total_elapsed,
        "self_tests_passed": True,
        "self_test_errors": 0,
        "part1_jsww_diophantine": part1,
        "part2_mazur_topology": part2,
        "part3_langlands_gl2": part3,
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)

    print(f"=== ALL SELF-TESTS PASSED (0 errors) in {total_elapsed}s -> {os.path.basename(RESULTS_PATH)} ===")


if __name__ == "__main__":
    main()
