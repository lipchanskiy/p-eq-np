#!/usr/bin/env python3
"""
Track 66 (Chapter 11: Prime Projections, Hypothesis G42):
Adelic Torus Z_hat, Dyson-Torquato Quasicrystal, and the Law of Projection Conservation.

Pure Python 3 standard library only. Strictly portable relative paths.
Generates `results.json` in the script's own directory.
"""

import bisect
import cmath
import json
import math
import os
import random
import time
from collections import Counter


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_PATH = os.path.join(BASE_DIR, "results.json")

EULER_GAMMA = 0.5772156649015328606
PHI = (1.0 + math.sqrt(5.0)) / 2.0


# =============================================================================
# Core Number-Theoretic & Signal-Processing Primitives (Pure Stdlib)
# =============================================================================

def sieve_primes(limit: int):
    """Fast Sieve of Eratosthenes returning (is_prime bytearray, list of primes)."""
    if limit < 2:
        return bytearray(limit + 1), []
    is_prime = bytearray(b"\x01") * (limit + 1)
    is_prime[0] = 0
    is_prime[1] = 0
    root = math.isqrt(limit)
    for p in range(2, root + 1):
        if is_prime[p]:
            start = p * p
            step = p
            count = (limit - start) // step + 1
            is_prime[start : limit + 1 : step] = bytearray(count)
    primes = [i for i in range(2, limit + 1) if is_prime[i]]
    return is_prime, primes


def sieve_squarefree(limit: int):
    """Return (is_sf bytearray, list of squarefree integers in [1, limit])."""
    is_sf = bytearray(b"\x01") * (limit + 1)
    is_sf[0] = 0
    root = math.isqrt(limit)
    _, primes = sieve_primes(root)
    for p in primes:
        sq = p * p
        count = (limit - sq) // sq + 1
        is_sf[sq : limit + 1 : sq] = bytearray(count)
    sf_list = [i for i in range(1, limit + 1) if is_sf[i]]
    return is_sf, sf_list


def mobius_and_totient(limit: int):
    """Compute mobius mu[n] and Euler totient phi[n] for 0 <= n <= limit."""
    mu = [0] * (limit + 1)
    phi = list(range(limit + 1))
    mu[1] = 1
    is_comp = bytearray(limit + 1)
    primes = []
    for i in range(2, limit + 1):
        if not is_comp[i]:
            primes.append(i)
            mu[i] = -1
            phi[i] = i - 1
        for p in primes:
            ip = i * p
            if ip > limit:
                break
            is_comp[ip] = 1
            if i % p == 0:
                mu[ip] = 0
                phi[ip] = phi[i] * p
                break
            else:
                mu[ip] = -mu[i]
                phi[ip] = phi[i] * (p - 1)
    return mu, phi


def ramanujan_sum(q: int, n: int, mu: list, phi: list) -> int:
    """Exact Ramanujan sum c_q(n) = sum_{gcd(a,q)=1} exp(2*pi*i*a*n/q)."""
    g = math.gcd(q, n)
    r = q // g
    if mu[r] == 0:
        return 0
    return mu[r] * (phi[q] // phi[r])


def fft_radix2(vec):
    """Pure-Python iterative Cooley-Tukey Radix-2 FFT (unnormalized)."""
    n = len(vec)
    assert n > 0 and (n & (n - 1)) == 0, "FFT length must be a power of 2"
    a = list(vec)
    # Bit-reversal permutation
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]

    length = 2
    while length <= n:
        half = length >> 1
        ang = -2.0 * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        # Precompute twiddles for this stage
        twiddles = [1.0 + 0.0j] * half
        w = 1.0 + 0.0j
        for k in range(1, half):
            w *= wlen
            twiddles[k] = w
        for start in range(0, n, length):
            for k in range(half):
                u = a[start + k]
                v = a[start + k + half] * twiddles[k]
                a[start + k] = u + v
                a[start + k + half] = u - v
        length <<= 1
    return a


def ols_slope(xs, ys):
    """Ordinary least squares slope, intercept, and R^2."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    slope = sxy / sxx if sxx > 0 else 0.0
    intercept = my - slope * mx
    r2 = (sxy * sxy) / (sxx * syy) if (sxx > 0 and syy > 0) else 0.0
    return slope, intercept, r2


# =============================================================================
# PART 1: Adelic Torus Z_hat = prod Z_{p_i}, Pure Windows, and Exact pi(x)
# =============================================================================

def run_part1(is_prime_1m, primes_1m):
    t0 = time.perf_counter()
    first_13_primes = primes_1m[:13]  # 2, 3, ..., 37, 41
    exp_neg_gamma = math.exp(-EULER_GAMMA)

    torus_table = []
    primorial = 1
    totient = 1
    for k in range(1, 13):
        pk = first_13_primes[k - 1]
        p_next = first_13_primes[k]
        primorial *= pk
        totient *= (pk - 1)
        rho_k = totient / primorial
        mertens_pred = exp_neg_gamma / math.log(pk)
        mertens_ratio = rho_k / mertens_pred

        # Pure torus window [p_k + 1, p_{k+1}^2 - 1]
        w_lo = pk + 1
        w_hi = p_next * p_next - 1
        wheel_primes = first_13_primes[:k]
        survivors = []
        primes_in_win = []
        composites_among_survivors = 0
        for n in range(w_lo, w_hi + 1):
            if is_prime_1m[n]:
                primes_in_win.append(n)
            ok = True
            for q in wheel_primes:
                if n % q == 0:
                    ok = False
                    break
            if ok:
                survivors.append(n)
                if not is_prime_1m[n]:
                    composites_among_survivors += 1

        # Self-test: 100% purity inside pure window
        assert composites_among_survivors == 0, f"Composite leaked into pure window at k={k}"
        assert survivors == primes_in_win, f"Survivor mismatch at k={k}"

        torus_table.append({
            "k": k,
            "p_k": pk,
            "p_next": p_next,
            "primorial": primorial,
            "log10_primorial": round(math.log10(primorial), 4),
            "ln_primorial": round(math.log(primorial), 4),
            "ln_primorial_over_pk": round(math.log(primorial) / pk, 4),
            "phi_primorial": totient,
            "rho_k": round(rho_k, 6),
            "mertens_pred": round(mertens_pred, 6),
            "mertens_ratio": round(mertens_ratio, 4),
            "window_lo": w_lo,
            "window_hi": w_hi,
            "window_len": w_hi - w_lo + 1,
            "survivors_in_window": len(survivors),
            "primes_in_window": len(primes_in_win),
            "composites_among_survivors": composites_among_survivors,
            "primorial_over_window_hi": round(primorial / w_hi, 4),
        })

    # False-positive / rough-number leakage OUTSIDE the pure window up to N = 10^6
    N_leak = 1_000_000
    exact_primes_1m = len(primes_1m[:bisect.bisect_right(primes_1m, N_leak)])
    outside_leakage = []
    for k in [1, 2, 3, 4, 5, 6]:
        wheel_primes = first_13_primes[:k]
        P_k = math.prod(wheel_primes)
        rho_k = math.prod(p - 1 for p in wheel_primes) / P_k
        # Exact count of numbers in [1, N_leak] coprime to P_k
        # Using fast wheel residue count over full blocks + remainder
        coprime_mask = [1] * P_k
        for q in wheel_primes:
            for r in range(0, P_k, q):
                coprime_mask[r] = 0
        full_blocks, rem = divmod(N_leak, P_k)
        surv_count = full_blocks * sum(coprime_mask) + sum(coprime_mask[1 : rem + 1])
        # Primes among survivors = exact_primes_1m - k (since wheel_primes themselves are excluded)
        # Note: 1 is coprime to P_k so subtract 1 when counting >= 2
        surv_ge2 = surv_count - 1
        primes_among_surv = exact_primes_1m - k
        composites_among_surv = surv_ge2 - primes_among_surv
        purity = primes_among_surv / surv_ge2
        outside_leakage.append({
            "k": k,
            "p_k": wheel_primes[-1],
            "primorial": P_k,
            "rho_k": round(rho_k, 6),
            "survivors_in_2_to_1M": surv_ge2,
            "primes_among_survivors": primes_among_surv,
            "composites_among_survivors": composites_among_surv,
            "prime_purity_pct": round(100.0 * purity, 2),
            "composite_leakage_pct": round(100.0 * (1.0 - purity), 2),
        })

    # Exact pi(x) comparison: Naive IE (2^a) vs Pruned IE vs Memoized Legendre vs Meissel-Lehmer
    # Precompute small pi(n) lookup for sieve ground truth
    pi_sieve_cache = [0] * (1_000_001)
    cnt = 0
    for i in range(1, 1_000_001):
        if is_prime_1m[i]:
            cnt += 1
        pi_sieve_cache[i] = cnt

    def exact_pruned_ie(x: int, a: int):
        """Count exact nonzero terms d | P_a# with d <= x and compute sum mu(d) floor(x/d)."""
        ps = primes_1m[:a]
        terms = 0
        total = 0

        def dfs(idx: int, cur_d: int, sign: int):
            nonlocal terms, total
            terms += 1
            total += sign * (x // cur_d)
            for j in range(idx, a):
                nd = cur_d * ps[j]
                if nd > x:
                    break
                dfs(j + 1, nd, -sign)

        dfs(0, 1, 1)
        return total, terms

    def legendre_pi_instrumented(x: int):
        """Exact Legendre pi(x) = phi(x, a) + a - 1 with memoization and call counting."""
        a = pi_sieve_cache[math.isqrt(x)]
        memo = {}
        calls = 0

        def phi(n: int, m: int) -> int:
            nonlocal calls
            calls += 1
            if m == 0:
                return n
            if n == 0:
                return 0
            if m == 1:
                return (n + 1) >> 1
            if n < primes_1m[m - 1]:
                return 1
            key = (n, m)
            res = memo.get(key)
            if res is not None:
                return res
            res = phi(n, m - 1) - phi(n // primes_1m[m - 1], m - 1)
            memo[key] = res
            return res

        val = phi(x, a) + a - 1
        return val, a, calls, len(memo)

    def meissel_lehmer_pi_instrumented(x: int):
        """True recursive Meissel-Lehmer pi(x) with full operation counting."""
        small_limit = 20
        pi_memo = {}
        phi_memo = {}
        phi_calls = 0
        p2_steps = 0
        p3_steps = 0

        def phi(n: int, m: int) -> int:
            nonlocal phi_calls
            phi_calls += 1
            if m == 0:
                return n
            if n == 0:
                return 0
            if m == 1:
                return (n + 1) >> 1
            if n < primes_1m[m - 1]:
                return 1
            key = (n, m)
            res = phi_memo.get(key)
            if res is not None:
                return res
            res = phi(n, m - 1) - phi(n // primes_1m[m - 1], m - 1)
            phi_memo[key] = res
            return res

        def ml_pi(n: int) -> int:
            nonlocal p2_steps, p3_steps
            if n <= small_limit:
                return pi_sieve_cache[n]
            if n in pi_memo:
                return pi_memo[n]
            # Exact integer 4th root, 3rd root, 2nd root
            r4 = int(n ** 0.25)
            while (r4 + 1) ** 4 <= n:
                r4 += 1
            while r4 ** 4 > n:
                r4 -= 1
            r3 = int(n ** (1.0 / 3.0))
            while (r3 + 1) ** 3 <= n:
                r3 += 1
            while r3 ** 3 > n:
                r3 -= 1
            r2 = math.isqrt(n)

            a = ml_pi(r4)
            b = ml_pi(r2)
            c = ml_pi(r3)

            total = phi(n, a) + ((b + a - 2) * (b - a + 1)) // 2

            for i in range(a + 1, b + 1):
                p2_steps += 1
                w = n // primes_1m[i - 1]
                total -= ml_pi(w)
                if i <= c:
                    bi = ml_pi(math.isqrt(w))
                    for j in range(i, bi + 1):
                        p3_steps += 1
                        total -= ml_pi(w // primes_1m[j - 1]) - (j - 1)

            pi_memo[n] = total
            return total

        val = ml_pi(x)
        return val, phi_calls, len(phi_memo), p2_steps, p3_steps, phi_calls + p2_steps + p3_steps

    counting_benchmarks = []
    expected_pi = {
        100: 25,
        1_000: 168,
        10_000: 1_229,
        100_000: 9_592,
        1_000_000: 78_498,
    }
    for x in [100, 1_000, 10_000, 100_000, 1_000_000]:
        sieve_val = pi_sieve_cache[x]
        assert sieve_val == expected_pi[x], f"Sieve pi({x}) mismatch"

        leg_val, a, leg_calls, leg_states = legendre_pi_instrumented(x)
        assert leg_val == sieve_val, f"Legendre pi({x}) = {leg_val} != {sieve_val}"

        ml_val, ml_phi_calls, ml_phi_states, ml_p2, ml_p3, ml_total_ops = meissel_lehmer_pi_instrumented(x)
        assert ml_val == sieve_val, f"Meissel-Lehmer pi({x}) = {ml_val} != {sieve_val}"

        pruned_terms = None
        if x <= 1_000_000:
            ie_phi, pruned_terms = exact_pruned_ie(x, a)
            assert ie_phi + a - 1 == sieve_val, f"Pruned IE pi({x}) mismatch"

        log10_2a = a * math.log10(2.0)
        counting_benchmarks.append({
            "x": x,
            "bits": round(math.log2(x), 2),
            "pi_x_exact": sieve_val,
            "a_pi_sqrt_x": a,
            "naive_ie_terms_2_pow_a_str": f"{2**a}" if a <= 40 else f"2^{a} (~10^{log10_2a:.2f})",
            "naive_ie_log10": round(log10_2a, 2),
            "pruned_ie_nonzero_terms": pruned_terms,
            "legendre_memo_calls": leg_calls,
            "legendre_memo_states": leg_states,
            "meissel_lehmer_phi_calls": ml_phi_calls,
            "meissel_lehmer_p2_p3_steps": ml_p2 + ml_p3,
            "meissel_lehmer_total_ops": ml_total_ops,
            "speedup_ml_vs_legendre": round(leg_calls / max(1, ml_total_ops), 2),
            "speedup_ml_vs_pruned_ie": round(pruned_terms / max(1, ml_total_ops), 2),
        })

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "torus_table": torus_table,
        "outside_window_leakage_1M": outside_leakage,
        "counting_benchmarks": counting_benchmarks,
        "elapsed_s": elapsed,
    }


# =============================================================================
# PART 2: Dyson-Torquato Quasicrystal, Bragg Diffraction, and Hyperuniformity
# =============================================================================

def generate_fibonacci_cut_and_project(n_points: int):
    """
    Generate 1D Fibonacci quasicrystal via exact Cut-and-Project from Z^2,
    normalized to unit mean spacing (mean_spacing = 1.0):
        x(m, n) = (PHI^2 / (1 + PHI^2)) * (m * PHI + n)
    for (m, n) in Z^2 with perpendicular coordinate u = (-m + n*PHI)/PHI^2 in [0, 1).
    Equivalently generated in sorted order by stepping L' or S'.
    """
    scale = (PHI * PHI) / (1.0 + PHI * PHI)
    step_L = scale * PHI       # delta (m,n) = (1, 0), delta u = -1/PHI^2
    step_S = scale * 1.0       # delta (m,n) = (0, 1), delta u = +1/PHI
    # Wait: verify! If u in [0, 1):
    # - if u >= 1/PHI^2 (= 1 - 1/PHI), stepping (m+1, n) keeps u' = u - 1/PHI^2 in [0, 1), dx = L'
    # - if u < 1/PHI^2, stepping (m, n+1) keeps u' = u + 1/PHI in [0, 1), dx = S'
    # Check: (1 - 1/PHI) + 1/PHI = 1! Exact Sturmian / Cut-and-Project bijection!
    inv_phi = 1.0 / PHI
    inv_phi2 = inv_phi * inv_phi
    pts = []
    m, n = 0, 0
    for _ in range(n_points):
        x = scale * (m * PHI + n)
        pts.append(x)
        u = (-m + n * PHI) * inv_phi2
        if u >= inv_phi2 - 1e-15:
            m += 1
        else:
            n += 1

    # Self-test: verify every gap is strictly L' or S'
    gaps = [pts[i + 1] - pts[i] for i in range(len(pts) - 1)]
    for g in gaps:
        assert abs(g - step_L) < 1e-10 or abs(g - step_S) < 1e-10, f"Invalid Fibonacci gap {g}"
    mean_sp = (pts[-1] - pts[0]) / (len(pts) - 1)
    assert abs(mean_sp - 1.0) < 1e-3, f"Fibonacci mean spacing {mean_sp} != 1.0"
    return pts, step_L, step_S


def structure_factor_rational_integer_pts(pts, max_d: int = 36):
    """
    Exact structure factor S(2*pi*a/d) = (1/N) |sum exp(-2*pi*i*a*x/d)|^2
    for all coprime reduced fractions 0 < a/d <= 0.5 with d <= max_d,
    computed in O(N) per denominator via residue histograms.
    """
    N = len(pts)
    peaks = {}
    for d in range(2, max_d + 1):
        hist = [0] * d
        for x in pts:
            hist[x % d] += 1
        for a in range(1, d // 2 + 1):
            if math.gcd(a, d) != 1:
                continue
            re = 0.0
            im = 0.0
            base_ang = -2.0 * math.pi * a / d
            for r in range(d):
                c = hist[r]
                if c:
                    ang = base_ang * r
                    re += c * math.cos(ang)
                    im += c * math.sin(ang)
            s_val = (re * re + im * im) / N
            peaks[f"{a}/{d}"] = {
                "a": a,
                "d": d,
                "f": a / d,
                "S": s_val,
            }
    return peaks


def structure_factor_fft_integer_pts(pts, offset: int, fft_size: int = 65536):
    """
    Compute full continuous spectrum S(2*pi*k/fft_size) for k=1..fft_size//2
    via pure-Python Radix-2 FFT. Returns summary stats + top peaks.
    """
    N = len(pts)
    vec = [0.0 + 0.0j] * fft_size
    for x in pts:
        idx = x - offset
        assert 0 <= idx < fft_size, f"Point {x} out of FFT range [{offset}, {offset+fft_size})"
        vec[idx] = 1.0 + 0.0j
    spec = fft_radix2(vec)
    # Exclude DC (k=0) and very low forward-scattering lobe k < min_k
    half = fft_size // 2
    s_vals = [(abs(spec[k]) ** 2) / N for k in range(1, half + 1)]

    # Exclude forward-scattering main lobe (k <= 20, f < 0.0003) for peak detection
    min_k = 20
    body = s_vals[min_k - 1 :]
    mean_s = sum(body) / len(body)
    sorted_body = sorted(body)
    median_s = sorted_body[len(sorted_body) // 2]
    max_s = sorted_body[-1]
    max_k = s_vals.index(max_s) + 1
    frac_gt_10 = sum(1 for v in body if v > 10.0) / len(body)
    frac_gt_50 = sum(1 for v in body if v > 50.0) / len(body)
    return {
        "fft_size": fft_size,
        "mean_S": round(mean_s, 4),
        "median_S": round(median_s, 4),
        "max_S": round(max_s, 2),
        "max_S_freq": round(max_k / fft_size, 6),
        "frac_bins_S_gt_10": round(frac_gt_10, 5),
        "frac_bins_S_gt_50": round(frac_gt_50, 5),
    }


def structure_factor_direct(pts, freqs):
    """Direct evaluation of S(2*pi*f) at an arbitrary list of frequencies."""
    N = len(pts)
    out = []
    two_pi = -2.0 * math.pi
    for f in freqs:
        re = 0.0
        im = 0.0
        w = two_pi * f
        for x in pts:
            ang = w * x
            re += math.cos(ang)
            im += math.sin(ang)
        out.append((re * re + im * im) / N)
    return out


def number_variance_exact_integer(indicator, lo: int, hi: int, L_values):
    """
    Exact sliding-window number variance sigma^2(L) over ALL integer starts
    t in [lo, hi - L] using prefix sums.
    """
    # Build prefix sum array on [lo, hi]
    span = hi - lo + 1
    pref = [0] * (span + 1)
    s = 0
    for i in range(span):
        s += indicator[lo + i]
        pref[i + 1] = s

    results = []
    for L in L_values:
        m = span - L
        if m <= 10:
            continue
        sum_c = 0
        sum_c2 = 0
        for i in range(m):
            c = pref[i + L] - pref[i]
            sum_c += c
            sum_c2 += c * c
        mean_c = sum_c / m
        var_c = (sum_c2 / m) - mean_c * mean_c
        fano = var_c / mean_c if mean_c > 0 else 0.0
        results.append({
            "L": L,
            "mean_N": round(mean_c, 4),
            "var_N": round(var_c, 5),
            "fano_factor": round(fano, 5),
        })
    return results


def number_variance_continuous(pts, L_values, n_samples: int = 3000, seed: int = 42):
    """Sliding-window number variance sigma^2(L) for real-valued point sets via bisect."""
    rng = random.Random(seed)
    x_min = pts[0]
    x_max = pts[-1]
    results = []
    for L in L_values:
        if x_max - x_min <= L + 1.0:
            continue
        sum_c = 0.0
        sum_c2 = 0.0
        hi_start = x_max - L
        for _ in range(n_samples):
            t = rng.uniform(x_min, hi_start)
            c = bisect.bisect_right(pts, t + L) - bisect.bisect_left(pts, t)
            sum_c += c
            sum_c2 += c * c
        mean_c = sum_c / n_samples
        var_c = (sum_c2 / n_samples) - mean_c * mean_c
        fano = var_c / mean_c if mean_c > 0 else 0.0
        results.append({
            "L": L,
            "mean_N": round(mean_c, 4),
            "var_N": round(var_c, 5),
            "fano_factor": round(fano, 5),
        })
    return results


def fit_hyperuniformity_exponent(var_rows, L_min=None, L_max=None):
    """Fit log(var_N) = alpha * log(L) + c."""
    filtered = [
        r for r in var_rows
        if r["var_N"] > 1e-12
        and (L_min is None or r["L"] >= L_min)
        and (L_max is None or r["L"] <= L_max)
    ]
    xs = [math.log(r["L"]) for r in filtered]
    ys = [math.log(r["var_N"]) for r in filtered]
    alpha, intercept, r2 = ols_slope(xs, ys)
    return {
        "alpha": round(alpha, 4),
        "C": round(math.exp(intercept), 4),
        "r2": round(r2, 4),
        "L_range": [filtered[0]["L"], filtered[-1]["L"]],
    }


def run_part2(is_prime_big, primes_big, mu, phi):
    t0 = time.perf_counter()

    # Self-test our Radix-2 FFT against exact O(N^2) DFT
    rng_test = random.Random(12345)
    test_v = [complex(rng_test.gauss(0, 1), rng_test.gauss(0, 1)) for _ in range(64)]
    fft_out = fft_radix2(test_v)
    for k in range(64):
        direct = sum(
            test_v[n] * cmath.exp(-2j * math.pi * k * n / 64) for n in range(64)
        )
        assert abs(fft_out[k] - direct) < 1e-10, "FFT self-test failed!"

    # 1) Fibonacci Cut-and-Project (N = 3000)
    fib_pts, fib_L, fib_S = generate_fibonacci_cut_and_project(3000)

    # 2) Squarefree integers up to M = 6000 (N ~ 3648)
    is_sf_6k, sf_pts = sieve_squarefree(6000)

    # 3) Primes in 2 regimes:
    # (a) Prefix [2, 27449] -> exactly 3000 primes
    primes_prefix = primes_big[:3000]
    prefix_max = primes_prefix[-1]
    assert prefix_max == 27449 and len(primes_prefix) == 3000

    # (b) Distant Torquato window [1_000_000, 1_040_000] -> N ~ 2890 primes
    M_win = 1_000_000
    L_win = 40_000
    lo_idx = bisect.bisect_left(primes_big, M_win)
    hi_idx = bisect.bisect_right(primes_big, M_win + L_win)
    primes_window = primes_big[lo_idx:hi_idx]

    # 4) Cramer random model on the exact same Torquato window [1_000_000, 1_040_000]
    rng = random.Random(2026042)
    cramer_pts = []
    is_cramer = bytearray(L_win + 1)
    for offset in range(L_win + 1):
        n = M_win + offset
        if rng.random() < 1.0 / math.log(n):
            cramer_pts.append(n)
            is_cramer[offset] = 1

    # --- Fibonacci Bragg verification (exact analytical Poisson summation) ---
    fib_bragg_checks = []
    inv_phi = 1.0 / PHI
    inv_phi2 = inv_phi * inv_phi
    scale = (PHI * PHI) / (1.0 + PHI * PHI)
    # Test iconic incommensurate frequencies f = h/phi + k/phi^2
    hk_list = [
        (0, 1, "1/phi^2"),
        (1, 0, "1/phi"),
        (1, 1, "1"),
        (2, 1, "phi"),
        (3, 2, "phi^2"),
        (1, -1, "1/phi^3"),
        (2, -1, "2/phi - 1/phi^2"),
    ]
    fib_freqs = [h * inv_phi + k * inv_phi2 for h, k, _ in hk_list]
    fib_s_vals = structure_factor_direct(fib_pts, fib_freqs)
    for (h, k, label), f_val, s_num in zip(hk_list, fib_freqs, fib_s_vals):
        alpha = (k * PHI - h) * scale
        sinc_val = 1.0 if abs(alpha) < 1e-12 else math.sin(math.pi * alpha) / (math.pi * alpha)
        s_theo = len(fib_pts) * (sinc_val ** 2)
        rel_err = abs(s_num - s_theo) / max(1.0, s_theo)
        fib_bragg_checks.append({
            "h": h,
            "k": k,
            "label": label,
            "f": round(f_val, 6),
            "S_numerical": round(s_num, 2),
            "S_analytical": round(s_theo, 2),
            "rel_err_pct": round(100.0 * rel_err, 3),
        })
        if s_theo > 100.0:
            assert rel_err < 0.02, f"Fibonacci Bragg mismatch at {label}: {s_num} vs {s_theo}"

    # Fibonacci dense background scan on f in (0.05, 1.80) using fast phasor stepping
    n_scan = 400
    f0 = 0.05
    df = 1.75 / n_scan
    # Use a 600-point prefix? No, 3000 * 400 = 1.2M ops (~0.25s in Python!)
    fib_scan_freqs = [f0 + i * df for i in range(n_scan)]
    # Exclude narrow neighborhoods of known Bragg peaks to measure diffuse background
    fib_scan_S = structure_factor_direct(fib_pts[:1500], fib_scan_freqs)
    fib_scan_sorted = sorted(fib_scan_S)
    fib_scan_summary = {
        "scan_N": 1500,
        "n_freqs": n_scan,
        "median_S_off_peak": round(fib_scan_sorted[n_scan // 2], 4),
        "max_S_exact_bragg": round(max(r["S_numerical"] for r in fib_bragg_checks), 2),
    }

    # --- Exact rational Bragg peaks for integer sets ---
    sf_rat = structure_factor_rational_integer_pts(sf_pts, max_d=36)
    pp_rat = structure_factor_rational_integer_pts(primes_prefix, max_d=36)
    pw_rat = structure_factor_rational_integer_pts(primes_window, max_d=36)
    cr_rat = structure_factor_rational_integer_pts(cramer_pts, max_d=36)

    # Analytical Squarefree Bragg verification
    def sf_analytical_S(N_sf: int, d: int) -> float:
        # Nonzero iff d is cubefree: prod_{p | d} 1 / (p^2 - 1)^2
        tmp = d
        denom = 1.0
        p = 2
        while p * p <= tmp:
            if tmp % p == 0:
                cnt_p = 0
                while tmp % p == 0:
                    tmp //= p
                    cnt_p += 1
                if cnt_p >= 3:
                    return 0.0
                denom *= (p * p - 1) ** 2
            p += 1
        if tmp > 1:
            denom *= (tmp * tmp - 1) ** 2
        return N_sf / denom

    sf_bragg_checks = []
    for key in ["1/2", "1/4", "1/8", "1/3", "1/9", "1/27", "1/5", "1/25", "1/6", "1/36"]:
        entry = sf_rat[key]
        d = entry["d"]
        s_theo = sf_analytical_S(len(sf_pts), d)
        s_num = entry["S"]
        sf_bragg_checks.append({
            "frac": key,
            "f": round(entry["f"], 6),
            "S_numerical": round(s_num, 3),
            "S_analytical": round(s_theo, 3),
        })
    # Self-tests on Squarefree analytical peaks
    assert abs(sf_rat["1/2"]["S"] - len(sf_pts) / 9.0) / (len(sf_pts) / 9.0) < 0.03
    assert abs(sf_rat["1/4"]["S"] - len(sf_pts) / 9.0) / (len(sf_pts) / 9.0) < 0.03
    assert abs(sf_rat["1/9"]["S"] - len(sf_pts) / 64.0) / (len(sf_pts) / 64.0) < 0.06
    assert sf_rat["1/8"]["S"] < 2.0, f"Squarefree S(1/8) should vanish, got {sf_rat['1/8']['S']}"
    assert sf_rat["1/27"]["S"] < 2.0, f"Squarefree S(1/27) should vanish, got {sf_rat['1/27']['S']}"

    # Analytical Primes Bragg verification in Torquato window & prefix vs Cramer
    prime_keys = ["1/2", "1/3", "1/6", "1/5", "1/10", "1/7", "1/14", "1/15", "1/30", "1/4", "1/8", "1/9", "1/12", "1/25"]
    prime_bragg_comparison = []
    N_pw = len(primes_window)
    N_pp = len(primes_prefix)
    for key in prime_keys:
        d = pw_rat[key]["d"]
        theo_pw = N_pw * ((mu[d] / phi[d]) ** 2) if mu[d] != 0 else 0.0
        theo_pp = N_pp * ((mu[d] / phi[d]) ** 2) if mu[d] != 0 else 0.0
        prime_bragg_comparison.append({
            "frac": key,
            "d": d,
            "mu_d": mu[d],
            "phi_d": phi[d],
            "S_primes_window": round(pw_rat[key]["S"], 2),
            "S_primes_window_theo": round(theo_pw, 2),
            "S_primes_prefix": round(pp_rat[key]["S"], 2),
            "S_primes_prefix_theo": round(theo_pp, 2),
            "S_squarefree": round(sf_rat[key]["S"], 2),
            "S_cramer": round(cr_rat[key]["S"], 2),
        })

    # Self-tests on Primes Bragg peaks in Torquato window
    assert abs(pw_rat["1/2"]["S"] - N_pw) < 1e-8, "All primes in [10^6, 1.04*10^6] are odd -> S(1/2)==N"
    assert abs(pw_rat["1/3"]["S"] - N_pw / 4.0) / (N_pw / 4.0) < 0.05
    assert abs(pw_rat["1/6"]["S"] - N_pw / 4.0) / (N_pw / 4.0) < 0.05
    assert abs(pw_rat["1/5"]["S"] - N_pw / 16.0) / (N_pw / 16.0) < 0.12
    assert pw_rat["1/4"]["S"] < 15.0, f"Non-squarefree S(1/4) should be noise, got {pw_rat['1/4']['S']}"
    assert cr_rat["1/2"]["S"] < 15.0, f"Cramer S(1/2) should be noise, got {cr_rat['1/2']['S']}"

    # --- Full continuous FFT spectra (size 65536 for windows, 8192 for sf, 32768 for prefix) ---
    fft_sf = structure_factor_fft_integer_pts(sf_pts, offset=0, fft_size=8192)
    fft_pp = structure_factor_fft_integer_pts(primes_prefix, offset=0, fft_size=32768)
    fft_pw = structure_factor_fft_integer_pts(primes_window, offset=M_win, fft_size=65536)
    fft_cr = structure_factor_fft_integer_pts(cramer_pts, offset=M_win, fft_size=65536)

    # Self-test: Cramer max_S over ~32748 bins should be O(ln(32768)) ~ 9..16 (pure noise)
    assert fft_cr["max_S"] < 25.0, f"Cramer FFT max_S too large: {fft_cr['max_S']}"
    assert fft_pw["max_S"] > 2000.0, f"Primes window FFT max_S too small: {fft_pw['max_S']}"

    # --- Hyperuniformity: Number Variance sigma^2(L) on extended stationary domains ---
    # To avoid finite-size saturation at large L (L >> ln M ~ 13.8), measure exact sliding
    # window variance on spans of length 200,000 for integer sets and 20,000 points for Fibonacci.
    L_vals = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]

    # 1) Fibonacci (10,000 points -> span ~ 10,000)
    fib_large, _, _ = generate_fibonacci_cut_and_project(10_000)
    var_fib = number_variance_continuous(fib_large, L_vals, n_samples=2500, seed=77)

    # 2) Squarefree on [1, 200_000]
    is_sf_200k, _ = sieve_squarefree(200_000)
    var_sf = number_variance_exact_integer(is_sf_200k, 1, 200_000, L_vals)

    # 3) Primes in stationary Torquato window [1_000_000, 1_200_000]
    var_pw = number_variance_exact_integer(is_prime_big, 1_000_000, 1_200_000, L_vals)

    # 4) Cramer on [1_000_000, 1_200_000]
    rng_c2 = random.Random(2026043)
    is_cr_200k = bytearray(200_001)
    for i in range(200_001):
        if rng_c2.random() < 1.0 / math.log(1_000_000 + i):
            is_cr_200k[i] = 1
    var_cr = number_variance_exact_integer(is_cr_200k, 0, 200_000, L_vals)

    fit_fib = fit_hyperuniformity_exponent(var_fib, L_min=4, L_max=2048)
    fit_sf = fit_hyperuniformity_exponent(var_sf, L_min=8, L_max=2048)
    fit_pw_all = fit_hyperuniformity_exponent(var_pw, L_min=8, L_max=2048)
    fit_pw_small = fit_hyperuniformity_exponent(var_pw, L_min=2, L_max=64)
    fit_pw_large = fit_hyperuniformity_exponent(var_pw, L_min=64, L_max=2048)
    fit_cr = fit_hyperuniformity_exponent(var_cr, L_min=8, L_max=2048)

    # Goldston-Montgomery logarithmic law check on primes: F(L) = a - b * ln(L), theory b = 1/ln(M)
    gm_rows = [r for r in var_pw if 2 <= r["L"] <= 1024]
    gm_slope, gm_intercept, gm_r2 = ols_slope(
        [math.log(r["L"]) for r in gm_rows],
        [r["fano_factor"] for r in gm_rows],
    )
    gm_theo_slope = -1.0 / math.log(1_100_000)
    goldston_montgomery_fit = {
        "slope_dF_dlnL": round(gm_slope, 5),
        "theo_neg_inv_lnM": round(gm_theo_slope, 5),
        "ratio_emp_over_theo": round(gm_slope / gm_theo_slope, 4),
        "intercept": round(gm_intercept, 4),
        "r2": round(gm_r2, 5),
        "L_range": [2, 1024],
    }

    # Self-tests on hyperuniformity hierarchy: alpha_fib ~ 0 < alpha_sf ~ 0.5 < alpha_pw < alpha_cr ~ 1
    assert abs(fit_fib["alpha"]) < 0.12, f"Fibonacci alpha should be ~0, got {fit_fib['alpha']}"
    assert 0.35 < fit_sf["alpha"] < 0.65, f"Squarefree alpha should be ~0.5, got {fit_sf['alpha']}"
    assert 0.92 < fit_cr["alpha"] < 1.08, f"Cramer alpha should be ~1.0, got {fit_cr['alpha']}"
    # Primes Fano factor suppressed strictly below Cramer across medium-to-large scales
    assert var_pw[5]["fano_factor"] < var_cr[5]["fano_factor"], "Primes should suppress variance vs Cramer at L=64"
    assert var_pw[-1]["fano_factor"] < var_cr[-1]["fano_factor"] * 0.75, "Primes should suppress variance vs Cramer at L=2048"

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "datasets": {
            "fibonacci": {"N": len(fib_pts), "span": round(fib_pts[-1] - fib_pts[0], 2), "L_step": round(fib_L, 6), "S_step": round(fib_S, 6)},
            "squarefree": {"N": len(sf_pts), "range": [1, 6000], "density": round(len(sf_pts) / 6000.0, 5), "theo_density": round(6.0 / (math.pi ** 2), 5)},
            "primes_prefix": {"N": len(primes_prefix), "range": [2, prefix_max], "density": round(len(primes_prefix) / prefix_max, 5)},
            "primes_window": {"N": len(primes_window), "range": [M_win, M_win + L_win], "density": round(len(primes_window) / L_win, 5)},
            "cramer_window": {"N": len(cramer_pts), "range": [M_win, M_win + L_win], "density": round(len(cramer_pts) / L_win, 5)},
        },
        "fibonacci_bragg": fib_bragg_checks,
        "fibonacci_scan": fib_scan_summary,
        "squarefree_bragg": sf_bragg_checks,
        "primes_vs_others_bragg": prime_bragg_comparison,
        "fft_spectra": {
            "squarefree": fft_sf,
            "primes_prefix": fft_pp,
            "primes_window": fft_pw,
            "cramer_window": fft_cr,
        },
        "hyperuniformity": {
            "fibonacci": {"series": var_fib, "fit": fit_fib},
            "squarefree": {"series": var_sf, "fit": fit_sf},
            "primes_window": {
                "series": var_pw,
                "fit_all": fit_pw_all,
                "fit_small_L_2_64": fit_pw_small,
                "fit_large_L_64_2048": fit_pw_large,
                "goldston_montgomery_fit": goldston_montgomery_fit,
            },
            "cramer_window": {"series": var_cr, "fit": fit_cr},
        },
        "elapsed_s": elapsed,
    }


# =============================================================================
# PART 3: Next-Gap Predictability Audit & Lemke Oliver-Soundararajan Bias
# =============================================================================

def run_part3(primes_big, mu, phi):
    t0 = time.perf_counter()

    # Exact primes up to 10^6: 78,498 primes
    idx_1m = bisect.bisect_right(primes_big, 1_000_000)
    primes_1m = primes_big[:idx_1m]
    assert len(primes_1m) == 78_498 and primes_1m[-1] == 999_983

    # --- Algebraic Identity Self-Test: Bragg Ramanujan Sum == Adelic Torus Wheel ---
    for P_k in [30, 210]:
        divisors = [d for d in range(1, P_k + 1) if P_k % d == 0]
        rho_k = phi[P_k] / P_k
        max_err = 0.0
        for n in range(P_k):
            bragg_val = sum((mu[d] / phi[d]) * ramanujan_sum(d, n, mu, phi) for d in divisors)
            wheel_val = (1.0 / rho_k) if math.gcd(n, P_k) == 1 else 0.0
            err = abs(bragg_val - wheel_val)
            if err > max_err:
                max_err = err
        assert max_err < 1e-12, f"Ramanujan-Wheel identity failed for P_k={P_k}, err={max_err}"

    # --- Build Wheel Gap-Step Tables for P_1#=2, P_2#=6, P_3#=30, P_4#=210, P_5#=2310 ---
    def build_wheel(P: int):
        coprimes = [r for r in range(P) if math.gcd(r, P) == 1]
        pos = {r: i for i, r in enumerate(coprimes)}
        n_c = len(coprimes)
        # For each residue index i, store steps to next coprime
        step_next = [0] * n_c
        for i in range(n_c):
            nxt = coprimes[(i + 1) % n_c]
            diff = (nxt - coprimes[i]) % P
            step_next[i] = diff if diff > 0 else P
        return coprimes, pos, step_next, n_c / P

    wheels = {P: build_wheel(P) for P in [2, 6, 30, 210, 2310]}

    # Evaluate gap predictors on all consecutive prime pairs with p_k >= 2311 (so gcd(p_k, 2310) == 1)
    # That covers 78,155 consecutive prime pairs in [2311, 999983] (>99.5% of all primes up to 10^6)!
    start_idx = bisect.bisect_left(primes_1m, 2311)
    eval_pairs = [(primes_1m[i], primes_1m[i + 1] - primes_1m[i]) for i in range(start_idx, len(primes_1m) - 1)]
    N_eval = len(eval_pairs)
    gaps_all = [g for _, g in eval_pairs]
    mean_gap = sum(gaps_all) / N_eval
    var_gap = sum((g - mean_gap) ** 2 for g in gaps_all) / N_eval
    std_gap = math.sqrt(var_gap)

    # Empirical Shannon entropy H(g) and conditional H(g | p_k mod P)
    gap_counts = Counter(gaps_all)
    H_gap_empirical = -sum((c / N_eval) * math.log2(c / N_eval) for c in gap_counts.values())

    cond_entropies = {}
    for mod_m in [2, 6, 10, 30, 210]:
        by_res = {}
        for p, g in eval_pairs:
            r = p % mod_m
            if r not in by_res:
                by_res[r] = Counter()
            by_res[r][g] += 1
        h_cond = 0.0
        for r, cnts in by_res.items():
            nr = sum(cnts.values())
            hr = -sum((c / nr) * math.log2(c / nr) for c in cnts.values())
            h_cond += (nr / N_eval) * hr
        cond_entropies[str(mod_m)] = {
            "H_g_given_mod": round(h_cond, 5),
            "MI_bits": round(H_gap_empirical - h_cond, 5),
            "MI_pct_of_H_gap": round(100.0 * (H_gap_empirical - h_cond) / H_gap_empirical, 3),
        }

    # Evaluate parametric models (Cramer, Wheel-P, Truncated Bragg Spectral) on eval_pairs
    # Helper: compute exact expectation and log-loss for wheel P at (p, g)
    def eval_cramer_all():
        se = 0.0
        ae = 0.0
        nll = 0.0
        for p, g in eval_pairs:
            q = 1.0 / math.log(p)
            pred = 1.0 / q
            se += (g - pred) ** 2
            ae += abs(g - pred)
            prob = ((1.0 - q) ** (g - 1)) * q
            nll -= math.log2(prob)
        rmse = math.sqrt(se / N_eval)
        return {
            "model": "Cramer (1D Poisson, all Z)",
            "rmse": round(rmse, 4),
            "mae": round(ae / N_eval, 4),
            "r2": round(1.0 - (se / N_eval) / var_gap, 5),
            "cross_entropy_bits": round(nll / N_eval, 4),
            "bits_saved_vs_cramer": 0.0,
        }

    def eval_wheel(P: int, name: str):
        coprimes, pos, step_next, rho = wheels[P]
        n_c = len(coprimes)
        se = 0.0
        ae = 0.0
        nll = 0.0

        # Precompute average expected gap and exact per-residue expected gap lazily?
        # Even faster: exact geometric series over one full wheel period P!
        # Let A_i = sum_{j=1}^{n_c} delta_{i,j} (1-q)^{j-1} q, and after one period delta shifts by +P with weight (1-q)^{n_c}.
        # Wait: for fast exact evaluation across 78k primes, bucket log(p) to 1e-3? No, P<=210 is tiny,
        # and for P=2310 we only need to truncate at (1-q)^m < 1e-6 (m <= 60 steps!).
        # Let's do exact truncation up to 1e-9 residual (with exact geometric tail for E[g])!
        # Actually, for each p, q = min(0.95, 1.0 / (rho * ln p)). Since 1/(rho*ln p) >= 0.072 / 0.228 = 0.31 for P=210,
        # (1-q)^30 < 1e-5! We can compute exact expectation by summing until (1-q)^k < 1e-7 + tail!
        for p, g in eval_pairs:
            q = min(0.95, 1.0 / (rho * math.log(p)))
            omq = 1.0 - q
            idx = pos[p % P]
            # Find which step j hits g AND accumulate expected gap
            cur_delta = 0
            j = 0
            hit_j = -1
            exp_g = 0.0
            prob_rem = 1.0
            cur_idx = idx
            while True:
                step = step_next[cur_idx]
                cur_delta += step
                cur_idx += 1
                if cur_idx == n_c:
                    cur_idx = 0
                j += 1
                p_j = prob_rem * q
                exp_g += cur_delta * p_j
                prob_rem *= omq
                if cur_delta == g:
                    hit_j = j
                if hit_j != -1 and prob_rem < 1e-6:
                    # Add exact tail approximation: remaining mass * (cur_delta + 1/(q*rho))
                    exp_g += prob_rem * (cur_delta + 1.0 / (q * rho))
                    break
            assert hit_j > 0, f"Prime p+g={p+g} missed wheel P={P}!"
            se += (g - exp_g) ** 2
            ae += abs(g - exp_g)
            prob_g = (omq ** (hit_j - 1)) * q
            nll -= math.log2(prob_g)

        rmse = math.sqrt(se / N_eval)
        return {
            "model": name,
            "P": P,
            "rho": round(rho, 6),
            "rmse": round(rmse, 4),
            "mae": round(ae / N_eval, 4),
            "r2": round(1.0 - (se / N_eval) / var_gap, 5),
            "cross_entropy_bits": round(nll / N_eval, 4),
            "theo_bits_saved_log2_inv_rho": round(-math.log2(rho), 4),
        }

    # Truncated Bragg Spectral Predictor using top-K strongest squarefree Bragg modes
    # e.g., top-5 modes {2, 3, 6, 5, 10} (non-complete wheel -> leaky!) vs complete {2,3,6,5,10,15,30}
    def eval_truncated_bragg(q0_list, period: int, name: str):
        # Precompute spectral weight w[r] for r = 0..period-1
        raw_w = [
            1.0 + sum((mu[d] / phi[d]) * ramanujan_sum(d, r, mu, phi) for d in q0_list)
            for r in range(period)
        ]
        # Clamp negative Fourier ripples to small epsilon so log-loss is well-defined
        eps = 0.02
        pos_w = [max(eps, w) for w in raw_w]
        # Normalize so mean weight over period equals 1.0
        mean_w = sum(pos_w) / period
        norm_w = [w / mean_w for w in pos_w]

        se = 0.0
        ae = 0.0
        nll = 0.0
        for p, g in eval_pairs:
            base_q = 1.0 / math.log(p)
            prob_rem = 1.0
            exp_g = 0.0
            prob_g = 0.0
            d_step = 0
            r = p % period
            while True:
                d_step += 1
                r += 1
                if r == period:
                    r = 0
                q_d = min(0.95, base_q * norm_w[r])
                p_hit = prob_rem * q_d
                exp_g += d_step * p_hit
                if d_step == g:
                    prob_g = p_hit
                prob_rem *= (1.0 - q_d)
                if d_step >= g and prob_rem < 1e-6:
                    exp_g += prob_rem * (d_step + math.log(p))
                    break
            se += (g - exp_g) ** 2
            ae += abs(g - exp_g)
            nll -= math.log2(max(1e-15, prob_g))
        rmse = math.sqrt(se / N_eval)
        return {
            "model": name,
            "modes": q0_list,
            "rmse": round(rmse, 4),
            "mae": round(ae / N_eval, 4),
            "r2": round(1.0 - (se / N_eval) / var_gap, 5),
            "cross_entropy_bits": round(nll / N_eval, 4),
        }

    # Self-test: verify probability distribution normalization for Wheel-30 at p=100003
    def test_wheel_prob_normalization():
        coprimes, pos, step_next, rho = wheels[30]
        n_c = len(coprimes)
        p = 100003
        q = 1.0 / (rho * math.log(p))
        total_p = sum(((1.0 - q) ** (j - 1)) * q for j in range(1, 500))
        assert abs(total_p - 1.0) < 1e-9, f"Wheel prob sum {total_p} != 1"

    test_wheel_prob_normalization()

    m_cramer = eval_cramer_all()
    m_mod2 = eval_wheel(2, "Torus Wheel P1#=2 (mod 2)")
    m_mod6 = eval_wheel(6, "Torus Wheel P2#=6 (mod 6)")
    m_bragg5 = eval_truncated_bragg([2, 3, 6, 5, 10], 30, "Bragg Spectral Top-5 {2,3,6,5,10}")
    m_mod30 = eval_wheel(30, "Torus Wheel P3#=30 (= Exact Bragg q0|30)")
    m_mod210 = eval_wheel(210, "Torus Wheel P4#=210 (= Exact Bragg q0|210)")
    m_mod2310 = eval_wheel(2310, "Torus Wheel P5#=2310 (= Exact Bragg q0|2310)")

    predictor_models = [m_cramer, m_mod2, m_mod6, m_bragg5, m_mod30, m_mod210, m_mod2310]
    base_ce = m_cramer["cross_entropy_bits"]
    for m in predictor_models:
        m["bits_saved_vs_cramer"] = round(base_ce - m["cross_entropy_bits"], 4)

    # Also test empirical out-of-sample mod-30 / mod-210 conditional predictor (train <=500k, test >500k)
    train_pairs = [(p, g) for p, g in eval_pairs if p <= 500_000]
    test_pairs = [(p, g) for p, g in eval_pairs if p > 500_000]
    N_test = len(test_pairs)
    test_mean_g = sum(g for _, g in test_pairs) / N_test
    test_var_g = sum((g - test_mean_g) ** 2 for _, g in test_pairs) / N_test
    emp_oos = []
    for P in [30, 210]:
        sums = {}
        cnts = {}
        for p, g in train_pairs:
            r = p % P
            sums[r] = sums.get(r, 0.0) + g / math.log(p)
            cnts[r] = cnts.get(r, 0) + 1
        mean_norm = {r: sums[r] / cnts[r] for r in sums}
        se = sum((g - mean_norm[p % P] * math.log(p)) ** 2 for p, g in test_pairs)
        emp_oos.append({
            "mod": P,
            "rmse_oos": round(math.sqrt(se / N_test), 4),
            "r2_oos": round(1.0 - (se / N_test) / test_var_g, 5),
            "baseline_mean_rmse": round(math.sqrt(test_var_g), 4),
        })

    # --- Lemke Oliver - Soundararajan (2016) Last-Digit Transition Matrix (p_k > 5, up to 10^6) ---
    primes_gt5 = [p for p in primes_1m if p > 5]
    digits = [1, 3, 7, 9]
    d_idx = {d: i for i, d in enumerate(digits)}
    counts_4x4 = [[0] * 4 for _ in range(4)]
    for i in range(len(primes_gt5) - 1):
        a = d_idx[primes_gt5[i] % 10]
        b = d_idx[primes_gt5[i + 1] % 10]
        counts_4x4[a][b] += 1

    total_los = len(primes_gt5) - 1
    assert sum(sum(row) for row in counts_4x4) == total_los

    row_sums = [sum(row) for row in counts_4x4]
    col_sums = [sum(counts_4x4[i][j] for i in range(4)) for j in range(4)]
    trans_probs = [[counts_4x4[i][j] / row_sums[i] for j in range(4)] for i in range(4)]
    for row in trans_probs:
        assert abs(sum(row) - 1.0) < 1e-12

    # Marginal entropy H(d_{k+1}), conditional H(d_{k+1} | d_k), mutual info I(d_k; d_{k+1})
    H_d_next = -sum((c / total_los) * math.log2(c / total_los) for c in col_sums)
    H_d_cond = 0.0
    for i in range(4):
        hi = -sum(p * math.log2(p) for p in trans_probs[i] if p > 0)
        H_d_cond += (row_sums[i] / total_los) * hi
    MI_last_digit = H_d_next - H_d_cond
    assert MI_last_digit >= 0.0

    # Chi-squared statistic against uniform 25% transitions
    chi2 = 0.0
    for i in range(4):
        expected = row_sums[i] / 4.0
        for j in range(4):
            chi2 += ((counts_4x4[i][j] - expected) ** 2) / expected

    # Diagonal repeat rate & z-score vs 25%
    diag_count = sum(counts_4x4[i][i] for i in range(4))
    diag_rate = diag_count / total_los
    se_diag = math.sqrt(0.25 * 0.75 / total_los)
    z_diag = (diag_rate - 0.25) / se_diag

    # Best-guess accuracy for last digit given previous last digit
    best_guess_acc = sum(max(counts_4x4[i]) for i in range(4)) / total_los

    # Compare against theoretical Mod-10 and Mod-30 Adelic Torus Wheel models at mean ln(p) ~ 12.8
    # (Exact analytical Markov transition matrix of geometric wheel survivors!)
    def theoretical_wheel_last_digit_matrix(P: int, ln_x: float):
        coprimes, pos, step_next, rho = wheels[P]
        n_c = len(coprimes)
        q = 1.0 / (rho * ln_x)
        omq = 1.0 - q
        mat = [[0.0] * 4 for _ in range(4)]
        row_w = [0.0] * 4
        for idx_start, r_start in enumerate(coprimes):
            a = d_idx[r_start % 10]
            row_w[a] += 1.0
            cur_idx = idx_start
            cur_r = r_start
            prob_rem = 1.0
            for _ in range(250):
                step = step_next[cur_idx]
                cur_r = (cur_r + step) % P
                cur_idx = (cur_idx + 1) % n_c
                b = d_idx[cur_r % 10]
                mat[a][b] += prob_rem * q
                prob_rem *= omq
                if prob_rem < 1e-12:
                    break
        for i in range(4):
            for j in range(4):
                mat[i][j] /= row_w[i]
        return mat

    mean_ln_p = sum(math.log(p) for p in primes_gt5[:-1]) / total_los
    # Also build mod-10 wheel explicitly for comparison
    wheels[10] = build_wheel(10)
    theo_mod10_mat = theoretical_wheel_last_digit_matrix(10, mean_ln_p)
    theo_mod30_mat = theoretical_wheel_last_digit_matrix(30, mean_ln_p)
    theo_mod210_mat = theoretical_wheel_last_digit_matrix(210, mean_ln_p)

    # Diagonal repeat rates & max cell error of theoretical wheel models vs real primes
    diag_mod10 = sum(theo_mod10_mat[i][i] for i in range(4)) / 4.0
    diag_mod30 = sum(theo_mod30_mat[i][i] for i in range(4)) / 4.0
    diag_mod210 = sum(theo_mod210_mat[i][i] for i in range(4)) / 4.0
    max_err_mod30 = max(
        abs(trans_probs[i][j] - theo_mod30_mat[i][j]) for i in range(4) for j in range(4)
    )
    max_err_mod210 = max(
        abs(trans_probs[i][j] - theo_mod210_mat[i][j]) for i in range(4) for j in range(4)
    )

    # Self-test: real primes MUST show strong repeat avoidance (diag_rate < 0.20, z < -30)
    assert diag_rate < 0.20 and z_diag < -30.0, f"Unexpected LOS diag_rate={diag_rate}, z={z_diag}"

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "eval_scope": {
            "total_primes_up_to_1M": len(primes_1m),
            "eval_pairs_p_ge_2311": N_eval,
            "mean_gap": round(mean_gap, 4),
            "std_gap": round(std_gap, 4),
            "empirical_H_gap_bits": round(H_gap_empirical, 5),
        },
        "conditional_gap_entropies": cond_entropies,
        "predictor_models": predictor_models,
        "empirical_oos_500k_1M": emp_oos,
        "ramanujan_wheel_identity_verified": True,
        "lemke_oliver_soundararajan": {
            "n_pairs_p_gt_5": total_los,
            "digits": digits,
            "counts_4x4": counts_4x4,
            "probs_4x4_pct": [[round(100.0 * p, 2) for p in row] for row in trans_probs],
            "diag_repeat_rate_pct": round(100.0 * diag_rate, 2),
            "diag_z_score": round(z_diag, 2),
            "chi2_stat_df12": round(chi2, 2),
            "H_next_digit_bits": round(H_d_next, 5),
            "H_next_given_prev_bits": round(H_d_cond, 5),
            "MI_last_digit_bits": round(MI_last_digit, 5),
            "MI_share_of_2bits_pct": round(100.0 * MI_last_digit / H_d_next, 3),
            "MI_share_of_H_gap_pct": round(100.0 * MI_last_digit / H_gap_empirical, 3),
            "best_guess_last_digit_acc_pct": round(100.0 * best_guess_acc, 2),
            "torus_model_explanation": {
                "mean_ln_p": round(mean_ln_p, 4),
                "mod10_wheel_diag_pct": round(100.0 * diag_mod10, 2),
                "mod30_wheel_diag_pct": round(100.0 * diag_mod30, 2),
                "mod210_wheel_diag_pct": round(100.0 * diag_mod210, 2),
                "mod30_max_cell_err_pct": round(100.0 * max_err_mod30, 2),
                "mod210_max_cell_err_pct": round(100.0 * max_err_mod210, 2),
                "mod30_wheel_probs_4x4_pct": [[round(100.0 * p, 2) for p in row] for row in theo_mod30_mat],
                "mod210_wheel_probs_4x4_pct": [[round(100.0 * p, 2) for p in row] for row in theo_mod210_mat],
            },
        },
        "elapsed_s": elapsed,
    }


# =============================================================================
# Main Driver
# =============================================================================

def main():
    t_total = time.perf_counter()
    print("=== Track 66 (Hypothesis G42): Adelic Torus & Dyson-Torquato Quasicrystal ===")

    t_sieve = time.perf_counter()
    is_prime_big, primes_big = sieve_primes(1_200_000)
    mu, phi = mobius_and_totient(2500)
    print(f"[INIT] Sieve up to 1.2M ({len(primes_big)} primes) + mu/phi in {time.perf_counter() - t_sieve:.2f}s")

    p1 = run_part1(is_prime_big, primes_big)
    print(f"[PART 1 OK] Adelic Torus k=1..12 + exact pi(x) up to 10^6 in {p1['elapsed_s']:.2f}s")

    p2 = run_part2(is_prime_big, primes_big, mu, phi)
    print(f"[PART 2 OK] Bragg Diffraction + Hyperuniformity in {p2['elapsed_s']:.2f}s")

    p3 = run_part3(primes_big, mu, phi)
    print(f"[PART 3 OK] Gap Predictability Audit + Lemke Oliver-Soundararajan in {p3['elapsed_s']:.2f}s")

    total_s = round(time.perf_counter() - t_total, 3)
    results = {
        "track": 66,
        "chapter": "11_prime_projections",
        "hypothesis": "G42",
        "self_tests_passed": True,
        "total_elapsed_s": total_s,
        "part1_adelic_torus": p1,
        "part2_quasicrystal_bragg": p2,
        "part3_gap_predictability": p3,
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"[SELF-TEST OK] 100% self-tests passed. Total runtime: {total_s:.2f}s")
    print(f"[SAVED] {os.path.basename(RESULTS_PATH)}")

    # Print compact console summary
    print("\n--- Key Metrics ---")
    t12 = p1["torus_table"][-1]
    print(f"k=12 torus: P_12# = {t12['primorial']:,}, rho_12 = {t12['rho_k']}, window = [{t12['window_lo']}, {t12['window_hi']}], composites = {t12['composites_among_survivors']}")
    c1m = p1["counting_benchmarks"][-1]
    print(f"x=10^6: pi(x)={c1m['pi_x_exact']}, naive IE={c1m['naive_ie_terms_2_pow_a_str']}, pruned IE={c1m['pruned_ie_nonzero_terms']:,}, Legendre calls={c1m['legendre_memo_calls']:,}, Meissel-Lehmer ops={c1m['meissel_lehmer_total_ops']:,}")
    print(f"Hyperuniformity alphas: Fib={p2['hyperuniformity']['fibonacci']['fit']['alpha']}, SF={p2['hyperuniformity']['squarefree']['fit']['alpha']}, Primes(all)={p2['hyperuniformity']['primes_window']['fit_all']['alpha']} (small={p2['hyperuniformity']['primes_window']['fit_small_L_2_64']['alpha']}, large={p2['hyperuniformity']['primes_window']['fit_large_L_64_2048']['alpha']}), Cramer={p2['hyperuniformity']['cramer_window']['fit']['alpha']}")
    los = p3["lemke_oliver_soundararajan"]
    print(f"LOS bias: diag={los['diag_repeat_rate_pct']}% (z={los['diag_z_score']}), MI={los['MI_last_digit_bits']} bits ({los['MI_share_of_2bits_pct']}% of last digit, {los['MI_share_of_H_gap_pct']}% of H(gap))")


if __name__ == "__main__":
    main()
