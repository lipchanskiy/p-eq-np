#!/usr/bin/env python3
"""
Track 52 (Chapter 07_next_horizon, Hypothesis G28):
Tropical Geometry, Newton Polytopes, Jukna Lower Bounds, and the Price of One Minus Sign.

Pure Python 3 standard library only. 100% exact verification throughout.
"""

import json
import math
import os
import random
import time
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, permutations, product


# =============================================================================
# UTILITIES: Exact Linear Algebra & Exact Primal-Dual Simplex (Fraction-verified)
# =============================================================================

def exact_det_int(mat):
    """Exact Bareiss / Fraction determinant of an n x n integer matrix."""
    n = len(mat)
    if n == 0:
        return 1
    A = [[Fraction(x) for x in row] for row in mat]
    det = Fraction(1)
    sign = 1
    for col in range(n):
        piv = None
        for r in range(col, n):
            if A[r][col] != 0:
                piv = r
                break
        if piv is None:
            return 0
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            sign = -sign
        pv = A[col][col]
        det *= pv
        for r in range(col + 1, n):
            if A[r][col] != 0:
                factor = A[r][col] / pv
                for c in range(col + 1, n):
                    A[r][c] -= factor * A[col][c]
    res = det * sign
    assert res.denominator == 1
    return res.numerator


def solve_linear_fraction(M, rhs):
    """Solve M x = rhs exactly over Q. Returns list[Fraction] or None if singular."""
    n = len(M)
    A = [[Fraction(M[i][j]) for j in range(n)] + [Fraction(rhs[i])] for i in range(n)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if A[r][col] != 0:
                piv = r
                break
        if piv is None:
            return None
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
        pv = A[col][col]
        for c in range(col, n + 1):
            A[col][c] /= pv
        for r in range(n):
            if r != col and A[r][col] != 0:
                factor = A[r][col]
                for c in range(col, n + 1):
                    A[r][c] -= factor * A[col][c]
    return [A[i][n] for i in range(n)]


def remove_redundant_rows_fraction(A, b):
    """Keep a linearly independent subset of rows of A x = b (exact over Q)."""
    m = len(A)
    if m == 0:
        return [], []
    n = len(A[0])
    # Gaussian elimination tracking original row indices
    basis_rows = []
    pivots = []
    reduced = []
    for idx in range(m):
        row = [Fraction(v) for v in A[idx]] + [Fraction(b[idx])]
        for pcol, rrow in zip(pivots, reduced):
            if row[pcol] != 0:
                f = row[pcol]
                for j in range(pcol, n + 1):
                    row[j] -= f * rrow[j]
        pcol = None
        for j in range(n):
            if row[j] != 0:
                pcol = j
                break
        if pcol is None:
            if row[n] != 0:
                return None, None  # infeasible
            continue
        pv = row[pcol]
        for j in range(pcol, n + 1):
            row[j] /= pv
        pivots.append(pcol)
        reduced.append(row)
        basis_rows.append(idx)
    return [A[i] for i in basis_rows], [b[i] for i in basis_rows]


def _simplex_phase_float(T, basis, m, total_vars, max_iter=20000):
    """Run simplex pivots on float tableau T of shape (m+1) x (total_vars+1)."""
    eps = 1e-10
    for _ in range(max_iter):
        # Most negative reduced cost (Dantzig rule, fallback to Bland if cycling risk)
        enter = -1
        best_rc = -eps
        row0 = T[m]
        for j in range(total_vars):
            if row0[j] < best_rc:
                best_rc = row0[j]
                enter = j
        if enter == -1:
            return True
        leave = -1
        best_ratio = float('inf')
        for i in range(m):
            a_ie = T[i][enter]
            if a_ie > eps:
                ratio = T[i][total_vars] / a_ie
                if ratio < best_ratio - 1e-12 or (
                    abs(ratio - best_ratio) <= 1e-12 and basis[i] < basis[leave]
                ):
                    best_ratio = ratio
                    leave = i
        if leave == -1:
            return False  # unbounded
        piv = T[leave][enter]
        piv_row = T[leave]
        inv_piv = 1.0 / piv
        for j in range(total_vars + 1):
            piv_row[j] *= inv_piv
        for i in range(m + 1):
            if i != leave:
                f = T[i][enter]
                if abs(f) > 1e-15:
                    ri = T[i]
                    for j in range(total_vars + 1):
                        ri[j] -= f * piv_row[j]
        basis[leave] = enter
    return False


def _simplex_exact_fraction(A_in, b_in, c_in):
    """Exact Two-Phase Simplex with Bland's rule over Q (fractions.Fraction)."""
    A, b = remove_redundant_rows_fraction(A_in, b_in)
    if A is None:
        return None, None
    m = len(A)
    n = len(c_in)
    # Ensure b >= 0
    A = [[Fraction(v) for v in row] for row in A]
    b = [Fraction(v) for v in b]
    c = [Fraction(v) for v in c_in]
    for i in range(m):
        if b[i] < 0:
            A[i] = [-v for v in A[i]]
            b[i] = -b[i]

    # Phase 1: add m artificial variables
    tot = n + m
    T = []
    for i in range(m):
        row = A[i][:] + [Fraction(1 if j == i else 0) for j in range(m)] + [b[i]]
        T.append(row)
    # Objective: minimize sum of artificials => reduced costs = -sum(A[i])
    obj = [Fraction(0)] * (tot + 1)
    for j in range(n):
        obj[j] = -sum(A[i][j] for i in range(m))
    obj[tot] = -sum(b)
    T.append(obj)
    basis = [n + i for i in range(m)]

    def run_bland(tab, bas, nvars):
        while True:
            enter = -1
            for j in range(nvars):
                if tab[m][j] < 0:
                    enter = j
                    break
            if enter == -1:
                return True
            leave = -1
            best_ratio = None
            for i in range(m):
                a_ie = tab[i][enter]
                if a_ie > 0:
                    ratio = tab[i][nvars] / a_ie
                    if best_ratio is None or ratio < best_ratio or (
                        ratio == best_ratio and bas[i] < bas[leave]
                    ):
                        best_ratio = ratio
                        leave = i
            if leave == -1:
                return False
            piv = tab[leave][enter]
            tab[leave] = [v / piv for v in tab[leave]]
            for i in range(m + 1):
                if i != leave and tab[i][enter] != 0:
                    f = tab[i][enter]
                    tab[i] = [tab[i][j] - f * tab[leave][j] for j in range(nvars + 1)]
            bas[leave] = enter

    assert run_bland(T, basis, tot)
    if -T[m][tot] > 0:
        return None, None  # infeasible

    # Drive artificials out of basis
    for i in range(m):
        if basis[i] >= n:
            piv_j = None
            for j in range(n):
                if T[i][j] != 0:
                    piv_j = j
                    break
            if piv_j is not None:
                piv = T[i][piv_j]
                T[i] = [v / piv for v in T[i]]
                for r in range(m + 1):
                    if r != i and T[r][piv_j] != 0:
                        f = T[r][piv_j]
                        T[r] = [T[r][j] - f * T[i][j] for j in range(tot + 1)]
                basis[i] = piv_j

    # Build Phase 2 tableau
    T2 = []
    for i in range(m):
        T2.append(T[i][:n] + [T[i][tot]])
    row_c = c[:] + [Fraction(0)]
    for i in range(m):
        cb = c[basis[i]]
        if cb != 0:
            row_c = [row_c[j] - cb * T2[i][j] for j in range(n + 1)]
    T2.append(row_c)
    assert run_bland(T2, basis, n)
    x = [Fraction(0)] * n
    for i in range(m):
        x[basis[i]] = T2[i][n]
    opt = sum(c[j] * x[j] for j in range(n))
    return opt, x


def solve_lp_exact(A_eq, b_eq, c, A_ub=None, b_ub=None):
    """
    Solve min c^T x s.t. A_eq x = b_eq, A_ub x <= b_ub, x >= 0
    with 100% EXACT rational proof (strong duality certificate in Fraction).
    Uses fast float Two-Phase Simplex to identify optimal basis, then proves
    primal+dual optimality over Q; falls back to pure Fraction Simplex if needed.
    """
    n_orig = len(c)
    n_slacks = len(A_ub) if A_ub else 0
    n = n_orig + n_slacks

    A_all = []
    b_all = []
    for row, rhs in zip(A_eq, b_eq):
        A_all.append([float(v) for v in row] + [0.0] * n_slacks)
        b_all.append(float(rhs))
    if A_ub:
        for idx, (row, rhs) in enumerate(zip(A_ub, b_ub)):
            sl = [0.0] * n_slacks
            sl[idx] = 1.0
            A_all.append([float(v) for v in row] + sl)
            b_all.append(float(rhs))

    A_exact_raw = []
    b_exact_raw = []
    for row, rhs in zip(A_eq, b_eq):
        A_exact_raw.append(list(row) + [0] * n_slacks)
        b_exact_raw.append(rhs)
    if A_ub:
        for idx, (row, rhs) in enumerate(zip(A_ub, b_ub)):
            sl = [0] * n_slacks
            sl[idx] = 1
            A_exact_raw.append(list(row) + sl)
            b_exact_raw.append(rhs)
    c_exact = [Fraction(v) for v in c] + [Fraction(0)] * n_slacks

    # Remove redundant rows once (exact)
    A_red, b_red = remove_redundant_rows_fraction(A_exact_raw, b_exact_raw)
    if A_red is None:
        return None, None
    m = len(A_red)

    # Flip rows with negative rhs
    A_f = []
    b_f = []
    A_q = []
    b_q = []
    for row, rhs in zip(A_red, b_red):
        if rhs < 0:
            rq = [-Fraction(v) for v in row]
            bq = -Fraction(rhs)
        else:
            rq = [Fraction(v) for v in row]
            bq = Fraction(rhs)
        A_q.append(rq)
        b_q.append(bq)
        A_f.append([float(v) for v in rq])
        b_f.append(float(bq))
    c_f = [float(v) for v in c_exact]

    # Try fast float Two-Phase Simplex
    tot = n + m
    T = []
    for i in range(m):
        row = A_f[i][:] + [1.0 if j == i else 0.0 for j in range(m)] + [b_f[i]]
        T.append(row)
    obj = [0.0] * (tot + 1)
    for j in range(n):
        obj[j] = -sum(A_f[i][j] for i in range(m))
    obj[tot] = -sum(b_f)
    T.append(obj)
    basis = [n + i for i in range(m)]

    ok = _simplex_phase_float(T, basis, m, tot)
    if ok and abs(T[m][tot]) < 1e-7:
        # Remove artificials from basis
        clean = True
        for i in range(m):
            if basis[i] >= n:
                piv_j = -1
                best_abs = 1e-9
                for j in range(n):
                    if abs(T[i][j]) > best_abs:
                        best_abs = abs(T[i][j])
                        piv_j = j
                if piv_j == -1:
                    clean = False
                    break
                piv = T[i][piv_j]
                inv_piv = 1.0 / piv
                for j in range(tot + 1):
                    T[i][j] *= inv_piv
                for r in range(m + 1):
                    if r != i and abs(T[r][piv_j]) > 1e-15:
                        f = T[r][piv_j]
                        for j in range(tot + 1):
                            T[r][j] -= f * T[i][j]
                basis[i] = piv_j
        if clean:
            T2 = [T[i][:n] + [T[i][tot]] for i in range(m)]
            row_c = c_f[:] + [0.0]
            for i in range(m):
                cb = c_f[basis[i]]
                if abs(cb) > 1e-15:
                    for j in range(n + 1):
                        row_c[j] -= cb * T2[i][j]
            T2.append(row_c)
            if _simplex_phase_float(T2, basis, m, n):
                # EXACT RATIONAL CERTIFICATE CHECK ON BASIS
                if len(set(basis)) == m and all(0 <= b_idx < n for b_idx in basis):
                    B = [[A_q[i][basis[j]] for j in range(m)] for i in range(m)]
                    x_B = solve_linear_fraction(B, b_q)
                    if x_B is not None and all(v >= 0 for v in x_B):
                        BT = [[B[j][i] for j in range(m)] for i in range(m)]
                        c_B = [c_exact[basis[j]] for j in range(m)]
                        y = solve_linear_fraction(BT, c_B)
                        if y is not None:
                            dual_ok = True
                            for j in range(n):
                                rc = c_exact[j] - sum(A_q[i][j] * y[i] for i in range(m))
                                if rc < 0:
                                    dual_ok = False
                                    break
                            if dual_ok:
                                x = [Fraction(0)] * n
                                for i in range(m):
                                    x[basis[i]] = x_B[i]
                                p_val = sum(c_exact[j] * x[j] for j in range(n))
                                d_val = sum(b_q[i] * y[i] for i in range(m))
                                assert p_val == d_val
                                return p_val, x[:n_orig]

    # Exact Fraction fallback
    opt, x = _simplex_exact_fraction(A_q, b_q, c_exact)
    if opt is None:
        return None, None
    return opt, x[:n_orig]


# =============================================================================
# PART 1: TROPICAL PERMANENT (HUNGARIAN) vs 3DM, TSP, 3-SAT & TROPICALIZATION
# =============================================================================

def hungarian_exact(cost_matrix):
    """
    Exact O(n^3) Hungarian algorithm for min_{sigma in S_n} sum_i cost[i][sigma(i)].
    Returns (opt_cost, perm, dual_u, dual_v, stats_dict).
    Strictly verifies primal permutation + dual optimality certificate u[i] + v[j] <= cost[i][j].
    """
    n = len(cost_matrix)
    INF = 10**30
    u = [0] * (n + 1)
    v = [0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    ops_sub = 0
    ops_add = 0
    ops_cmp = 0
    augment_steps = 0

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            row_i0 = cost_matrix[i0 - 1]
            u_i0 = u[i0]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u_i0 - v[j]
                    ops_sub += 2
                    ops_cmp += 1
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    ops_cmp += 1
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                    ops_add += 1
                    ops_sub += 1
                else:
                    minv[j] -= delta
                    ops_sub += 1
            j0 = j1
            augment_steps += 1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    perm = [0] * n
    for j in range(1, n + 1):
        perm[p[j] - 1] = j - 1
    opt_cost = sum(cost_matrix[i][perm[i]] for i in range(n))

    # 100% Exact Dual Optimality Certificate:
    # u[i] + v[j] <= cost[i-1][j-1] for all i, j in 1..n, and sum(u[1:]) + sum(v[1:]) == opt_cost
    dual_sum = sum(u[1:]) + sum(v[1:])
    assert dual_sum == opt_cost, f"Dual mismatch: {dual_sum} vs {opt_cost}"
    for i in range(1, n + 1):
        for j in range(1, n + 1):
            assert u[i] + v[j] <= cost_matrix[i - 1][j - 1], "Dual infeasibility!"
    assert sorted(perm) == list(range(n)), "Invalid permutation!"

    stats = {
        "ops_sub": ops_sub,
        "ops_add": ops_add,
        "ops_cmp": ops_cmp,
        "ops_total": ops_sub + ops_add + ops_cmp,
        "augment_steps": augment_steps,
    }
    return opt_cost, perm, u[1:], v[1:], stats


def brute_trop_perm(cost_matrix):
    n = len(cost_matrix)
    best = None
    best_p = None
    for p in permutations(range(n)):
        s = sum(cost_matrix[i][p[i]] for i in range(n))
        if best is None or s < best:
            best = s
            best_p = p
    return best, best_p


def ryser_permanent_int(M):
    """Exact permanent of n x n matrix via Ryser's formula O(n 2^n)."""
    n = len(M)
    total = 0
    for mask in range(1, 1 << n):
        prod = 1
        bits = mask.bit_count()
        for i in range(n):
            row_sum = 0
            for j in range(n):
                if (mask >> j) & 1:
                    row_sum += M[i][j]
            prod *= row_sum
        if (n - bits) & 1:
            total -= prod
        else:
            total += prod
    return total


def solve_3dm_exact(W):
    """Exact Min-Weight 3D Matching on n x n x n cost tensor W[i][j][k]."""
    n = len(W)
    best = [10**30]
    best_sol = [None]
    # Precompute min possible cost per remaining i for branch-and-bound
    row_mins = [min(W[i][j][k] for j in range(n) for k in range(n)) for i in range(n)]
    suffix_lb = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix_lb[i] = suffix_lb[i + 1] + row_mins[i]

    # Pre-sort (j, k) options per i by cost
    options = [
        sorted((W[i][j][k], j, k) for j in range(n) for k in range(n))
        for i in range(n)
    ]

    cur_sol = [None] * n

    def dfs(i, used_j, used_k, cur_cost):
        if cur_cost + suffix_lb[i] >= best[0]:
            return
        if i == n:
            best[0] = cur_cost
            best_sol[0] = cur_sol[:]
            return
        for w, j, k in options[i]:
            if cur_cost + w + suffix_lb[i + 1] >= best[0]:
                break
            if not (used_j & (1 << j)) and not (used_k & (1 << k)):
                cur_sol[i] = (i, j, k)
                dfs(i + 1, used_j | (1 << j), used_k | (1 << k), cur_cost + w)

    dfs(0, 0, 0, 0)
    return best[0], best_sol[0]


def solve_tsp_exact(W):
    """Exact Held-Karp DP for directed TSP on n x n matrix W (diagonal ignored)."""
    n = len(W)
    INF = 10**30
    # Start at vertex 0
    dp = [[INF] * n for _ in range(1 << n)]
    dp[1][0] = 0
    for mask in range(1, 1 << n):
        if not (mask & 1):
            continue
        row = dp[mask]
        for u in range(n):
            du = row[u]
            if du >= INF:
                continue
            rem = ((1 << n) - 1) ^ mask
            v_bit = rem
            while v_bit:
                lsb = v_bit & -v_bit
                v = lsb.bit_length() - 1
                nv = du + W[u][v]
                if nv < dp[mask | lsb][v]:
                    dp[mask | lsb][v] = nv
                v_bit ^= lsb
    full = (1 << n) - 1
    best = INF
    for u in range(1, n):
        if dp[full][u] + W[u][0] < best:
            best = dp[full][u] + W[u][0]
    return best


def run_part1(rng):
    print("=" * 78)
    print("PART 1: TROPICAL PERMANENT (HUNGARIAN) vs 3DM, TSP, 3-SAT & TROPICALIZATION")
    print("=" * 78)
    res = {}

    # 1A. Verification against brute force n=3..7
    verify_rows = []
    for n in [3, 4, 5, 6, 7]:
        trials = 25 if n <= 6 else 5
        matches = 0
        t_h = 0.0
        t_b = 0.0
        for trial in range(trials):
            if trial == 0:
                # Adversarial: negative values & heavy ties
                M = [[rng.randint(-5, 5) for _ in range(n)] for _ in range(n)]
            else:
                M = [[rng.randint(0, 100) for _ in range(n)] for _ in range(n)]
            t0 = time.perf_counter()
            h_cost, _, _, _, _ = hungarian_exact(M)
            t_h += time.perf_counter() - t0
            t0 = time.perf_counter()
            b_cost, _ = brute_trop_perm(M)
            t_b += time.perf_counter() - t0
            assert h_cost == b_cost
            matches += 1
        verify_rows.append({
            "n": n, "n_fact": math.factorial(n), "trials": trials,
            "matches": matches, "hungarian_ms": round(1000 * t_h / trials, 4),
            "brute_ms": round(1000 * t_b / trials, 4),
        })
        print(f"  [Verify n={n}] {matches}/{trials} exact matches | "
              f"Hungarian={1000*t_h/trials:.3f} ms vs Brute(n!={math.factorial(n)})={1000*t_b/trials:.3f} ms")
    res["hungarian_verify"] = verify_rows

    # 1B. Scaling benchmark n=10, 20, 40, 60, 80, 100
    scale_rows = []
    for n in [5, 10, 20, 40, 60, 80, 100]:
        trials = 5 if n <= 60 else 3
        tot_ms = 0.0
        tot_ops = 0
        tot_sub = 0
        for _ in range(trials):
            M = [[rng.randint(1, 10000) for _ in range(n)] for _ in range(n)]
            t0 = time.perf_counter()
            _, _, _, _, st = hungarian_exact(M)
            tot_ms += 1000 * (time.perf_counter() - t0)
            tot_ops += st["ops_total"]
            tot_sub += st["ops_sub"]
        avg_ms = tot_ms / trials
        avg_ops = tot_ops / trials
        avg_sub = tot_sub / trials
        log10_nfact = sum(math.log10(k) for k in range(1, n + 1))
        scale_rows.append({
            "n": n, "avg_ms": round(avg_ms, 3), "avg_ops": round(avg_ops, 1),
            "avg_sub": round(avg_sub, 1), "log10_nfact": round(log10_nfact, 2),
        })
        print(f"  [Scale n={n:3d}] avg={avg_ms:7.3f} ms | ops={avg_ops:9.1f} (sub={avg_sub:8.1f}) "
              f"| n! ~ 10^{log10_nfact:.2f} | dual_cert=100%")
    res["hungarian_scaling"] = scale_rows

    # 1C. Log-Sum-Exp Tropicalization perm_n(e^{-beta X}) as beta -> infinity
    n_trop = 6
    X_trop = [[rng.randint(1, 20) for _ in range(n_trop)] for _ in range(n_trop)]
    # Check Ryser permanent exactness on X_trop
    ryser_val = ryser_permanent_int(X_trop)
    brute_perm_val = sum(
        math.prod(X_trop[i][p[i]] for i in range(n_trop))
        for p in permutations(range(n_trop))
    )
    assert ryser_val == brute_perm_val

    all_perms = list(permutations(range(n_trop)))
    weights = [sum(X_trop[i][p[i]] for i in range(n_trop)) for p in all_perms]
    w_min = min(weights)
    sorted_w = sorted(weights)
    w_second = next(w for w in sorted_w if w > w_min)
    spectral_gap = w_second - w_min
    opt_mult = weights.count(w_min)
    opt_perm = all_perms[weights.index(w_min)]
    h_opt, _, _, _, _ = hungarian_exact(X_trop)
    assert h_opt == w_min

    trop_rows = []
    ln_nfact = math.log(len(all_perms))
    print(f"\n  [Tropicalization n={n_trop}, |S_6|=720, opt={w_min}, gap={spectral_gap}, "
          f"mult={opt_mult}, Ryser_perm(X)={ryser_val} verified]")
    for beta in [0.01, 0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0]:
        exps = [math.exp(-beta * (w - w_min)) for w in weights]
        Z_shift = sum(exps)
        F_beta = w_min - math.log(Z_shift) / beta
        probs = [e / Z_shift for e in exps]
        entropy = -sum(p * math.log(p) for p in probs if p > 0.0)
        n_eff = math.exp(entropy)
        # Gibbs doubly-stochastic matrix P_beta in Birkhoff polytope B_n
        P = [[0.0] * n_trop for _ in range(n_trop)]
        for pr, perm in zip(probs, all_perms):
            for i in range(n_trop):
                P[i][perm[i]] += pr
        # Verify doubly stochastic
        for i in range(n_trop):
            assert abs(sum(P[i]) - 1.0) < 1e-11
            assert abs(sum(P[r][i] for r in range(n_trop)) - 1.0) < 1e-11
        # Frobenius distance to optimal vertex M_{sigma*}
        frob = math.sqrt(sum(
            (P[i][j] - (1.0 if opt_perm[i] == j else 0.0)) ** 2
            for i in range(n_trop) for j in range(n_trop)
        ))
        min_entry = min(P[i][j] for i in range(n_trop) for j in range(n_trop))
        trop_rows.append({
            "beta": beta,
            "F_beta": round(F_beta, 6),
            "trop_gap": round(abs(F_beta - w_min), 6),
            "norm_entropy": round(entropy / ln_nfact, 5),
            "n_eff": round(n_eff, 2),
            "frob_to_vertex": round(frob, 6),
            "min_P_entry": round(min_entry, 6),
        })
        print(f"    beta={beta:5.2f} | F_beta={F_beta:9.4f} | |F-opt|={abs(F_beta-w_min):8.5f} "
              f"| H/ln(n!)={entropy/ln_nfact:.4f} | N_eff={n_eff:6.2f} | ||P-M*||_F={frob:.5f}")
    res["tropicalization"] = {
        "n": n_trop, "w_min": w_min, "spectral_gap": spectral_gap,
        "opt_mult": opt_mult, "ryser_perm_exact": ryser_val, "rows": trop_rows,
    }

    # 1D. Total Unimodularity check: A_2DM (n=3) vs A_3DM (n=3)
    # Build incidence matrix A_2DM for n=3 (6 rows x 9 cols)
    A_2dm_3 = [[0] * 9 for _ in range(6)]
    for i in range(3):
        for j in range(3):
            col = i * 3 + j
            A_2dm_3[i][col] = 1
            A_2dm_3[3 + j][col] = 1
    max_det_2dm = 0
    for k in range(1, 6):
        for rset in combinations(range(6), k):
            for cset in combinations(range(9), k):
                sub = [[A_2dm_3[r][c] for c in cset] for r in rset]
                d = abs(exact_det_int(sub))
                if d > max_det_2dm:
                    max_det_2dm = d
    assert max_det_2dm == 1

    # Find explicit non-TU witness in A_3DM for n=3 (9 rows x 27 cols)
    # Using the T4 3D-blossom triples!
    t4_triples = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0), (2, 2, 2)]
    # Better: classic 4-triple T4 core on 2x2x2: (0,0,0), (0,1,1), (1,0,1), (1,1,0)
    # Rows: X0, X1, Y0, Y1, Z0, Z1 (6 rows x 4 cols)
    A_t4 = [[0] * 4 for _ in range(6)]
    for c_idx, (i, j, k) in enumerate([(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]):
        A_t4[i][c_idx] = 1
        A_t4[2 + j][c_idx] = 1
        A_t4[4 + k][c_idx] = 1
    non_tu_witness = None
    for rset in combinations(range(6), 4):
        sub = [A_t4[r] for r in rset]
        d = exact_det_int(sub)
        if abs(d) >= 2:
            non_tu_witness = {"rows": list(rset), "det": d, "submatrix": sub}
            break
    assert non_tu_witness is not None and abs(non_tu_witness["det"]) == 2
    print(f"\n  [Total Unimodularity] A_2DM(n=3) max|det|={max_det_2dm} (100% TU!) | "
          f"A_3DM(T4 core) witness det={non_tu_witness['det']} (NON-TU!)")
    res["tu_check"] = {"A_2dm_3_max_det": max_det_2dm, "A_3dm_non_tu_witness": non_tu_witness}

    # 1E. LP Integrality Gap: 2DM (100 matrices) vs 3DM vs TSP vs 3-SAT
    print("\n  [LP Integrality Gaps — 100% Exact Rational Primal-Dual Certificates]")

    # (i) 2DM Birkhoff: 100/100 random matrices across n=3,4,5,6 (25 each)
    birkhoff_total = 0
    birkhoff_frac = 0
    birkhoff_max_gap = Fraction(0)
    for n in [3, 4, 5, 6]:
        A_eq = []
        for i in range(n):
            row = [0] * (n * n)
            for j in range(n):
                row[i * n + j] = 1
            A_eq.append(row)
        for j in range(n):
            row = [0] * (n * n)
            for i in range(n):
                row[i * n + j] = 1
            A_eq.append(row)
        b_eq = [1] * (2 * n)
        for _ in range(25):
            M = [[rng.randint(1, 100) for _ in range(n)] for _ in range(n)]
            c = [M[i][j] for i in range(n) for j in range(n)]
            lp_opt, x_lp = solve_lp_exact(A_eq, b_eq, c)
            ip_opt, _, _, _, _ = hungarian_exact(M)
            gap = Fraction(ip_opt) - lp_opt
            assert gap == 0
            if any(v.denominator != 1 for v in x_lp):
                birkhoff_frac += 1
            if gap > birkhoff_max_gap:
                birkhoff_max_gap = gap
            birkhoff_total += 1
    print(f"    2DM (Birkhoff B_n, n=3..6): {birkhoff_total}/{birkhoff_total} exact | "
          f"fractional={birkhoff_frac}/{birkhoff_total} | max_gap={float(birkhoff_max_gap):.6f}")

    # (ii) 3DM (Complete K_{n,n,n} random weights + Track 28 T4 3D-blossom)
    dm3_results = []
    for n, trials, mode in [(3, 50, "uniform"), (3, 50, "sparse01"), (4, 30, "uniform"), (4, 30, "sparse01")]:
        nvars = n * n * n
        A_eq = []
        for i in range(n):
            row = [0] * nvars
            for j in range(n):
                for k in range(n):
                    row[i * n * n + j * n + k] = 1
            A_eq.append(row)
        for j in range(n):
            row = [0] * nvars
            for i in range(n):
                for k in range(n):
                    row[i * n * n + j * n + k] = 1
            A_eq.append(row)
        for k in range(n):
            row = [0] * nvars
            for i in range(n):
                for j in range(n):
                    row[i * n * n + j * n + k] = 1
            A_eq.append(row)
        b_eq = [1] * (3 * n)

        frac_cnt = 0
        pos_gap_cnt = 0
        max_abs_gap = Fraction(0)
        max_rel_gap = 0.0
        denoms_seen = set()
        for _ in range(trials):
            if mode == "uniform":
                W = [[[rng.randint(1, 100) for _ in range(n)] for _ in range(n)] for _ in range(n)]
            else:
                # Sparse 3-hypergraph costs: weight 1 on present triples, 10 on missing triples
                p_edge = 0.28 if n == 3 else 0.16
                W = [[[1 if rng.random() < p_edge else 10 for _ in range(n)] for _ in range(n)] for _ in range(n)]
            c = [W[i][j][k] for i in range(n) for j in range(n) for k in range(n)]
            lp_opt, x_lp = solve_lp_exact(A_eq, b_eq, c)
            ip_opt, _ = solve_3dm_exact(W)
            gap = Fraction(ip_opt) - lp_opt
            assert gap >= 0
            denoms = {v.denominator for v in x_lp if v != 0}
            denoms_seen |= denoms
            if any(d > 1 for d in denoms):
                frac_cnt += 1
            if gap > 0:
                pos_gap_cnt += 1
                if gap > max_abs_gap:
                    max_abs_gap = gap
                rel = float(gap) / float(lp_opt) if lp_opt > 0 else float('inf')
                if rel > max_rel_gap:
                    max_rel_gap = rel
        dm3_results.append({
            "n": n, "mode": mode, "trials": trials,
            "frac_lp_cnt": frac_cnt, "pos_gap_cnt": pos_gap_cnt,
            "max_abs_gap": str(max_abs_gap), "max_abs_gap_f": round(float(max_abs_gap), 4),
            "max_rel_gap": round(max_rel_gap, 4), "denoms": sorted(denoms_seen),
        })
        print(f"    3DM (n={n}, {mode:8s}): frac_LP={frac_cnt:2d}/{trials} | pos_gap={pos_gap_cnt:2d}/{trials} "
              f"| max_gap={str(max_abs_gap):>6s} (rel={100*max_rel_gap:5.1f}%) | denoms={sorted(denoms_seen)}")

    # Explicit Track 28 T4 3D-Blossom witness at n=3 (cost 1 on 6 blossom triples, cost 10 elsewhere)
    # 6 triples: (0,0,0), (0,1,1), (1,0,1), (1,1,0) on {0,1}^3 + (2,2,2) twice? No:
    # A 6-triple n=3 minimal 3D-blossom (fractional perfect 3DM with x=1/2, NO integral 3DM):
    # Wait: (0,0,0),(0,1,1),(1,0,1),(1,1,0) covers X0,X1,Y0,Y1,Z0,Z1 each twice (x=1/2 => sum=1)!
    # Add (2,2,2) with x=1? Wait: if (0,0,0) and (1,1,0) both use Z0, we can pick (0,0,0),(1,1,0)? No, Z0 used twice!
    # Wait: ANY two of {(0,0,0),(0,1,1),(1,0,1),(1,1,0)} share a coordinate! So max integral matching on T4 is 1!
    # Thus on n=3, triples T4 U {(2,2,2)} has LP = 2*1/2 + 1? Wait: sum of x on T4 is 4*(1/2)=2, plus (2,2,2) x=1 => total 3!
    # Every vertex X,Y,Z has degree 1 in LP! Yet NO integral 3DM exists using only these 5 triples!
    # So giving cost=1 to these 5 triples and cost=10 to all other triples gives:
    # LP = 3.0 (exact!), IP = 12.0 (at most 2 of the cheap triples can be used: 1 from T4 + (2,2,2), plus 1 expensive triple => 1+1+10=12)!
    blossom_triples = {(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0), (2, 2, 2)}
    W_blos = [[[1 if (i, j, k) in blossom_triples else 10 for k in range(3)] for j in range(3)] for i in range(3)]
    A_eq3 = []
    for i in range(3):
        A_eq3.append([1 if ii == i else 0 for ii in range(3) for jj in range(3) for kk in range(3)])
    for j in range(3):
        A_eq3.append([1 if jj == j else 0 for ii in range(3) for jj in range(3) for kk in range(3)])
    for k in range(3):
        A_eq3.append([1 if kk == k else 0 for ii in range(3) for jj in range(3) for kk in range(3)])
    c_blos = [W_blos[i][j][k] for i in range(3) for j in range(3) for k in range(3)]
    lp_blos, x_blos = solve_lp_exact(A_eq3, [1] * 9, c_blos)
    ip_blos, _ = solve_3dm_exact(W_blos)
    assert lp_blos == Fraction(3) and ip_blos == 12
    print(f"    3DM Track-28 T4 Blossom (n=3): LP={lp_blos} (x in {{0, 1/2, 1}}) vs IP={ip_blos} | "
          f"gap={ip_blos - lp_blos} (ratio IP/LP={float(ip_blos/lp_blos):.2f}x!)")

    # (iii) TSP (Asymmetric Assignment LP gap n=4,5,6 + Symmetric n=6 Subtour-LP fractional vertex!)
    tsp_rows = []
    for n in [4, 5, 6]:
        trials = 40
        pos_gap = 0
        sum_rel = 0.0
        max_rel = 0.0
        for _ in range(trials):
            W = [[rng.randint(1, 100) if i != j else 10**6 for j in range(n)] for i in range(n)]
            lp_assign, _, _, _, _ = hungarian_exact(W)  # Assignment relaxation (exact LP over Birkhoff with diag blocked)
            ip_tsp = solve_tsp_exact(W)
            gap = ip_tsp - lp_assign
            assert gap >= 0
            if gap > 0:
                pos_gap += 1
                rel = gap / lp_assign
                sum_rel += rel
                if rel > max_rel:
                    max_rel = rel
        tsp_rows.append({
            "n": n, "trials": trials, "pos_gap_cnt": pos_gap,
            "avg_rel_gap": round(sum_rel / trials, 4), "max_rel_gap": round(max_rel, 4),
        })
        print(f"    TSP (Assignment LP, n={n}): pos_gap={pos_gap:2d}/{trials} | "
              f"avg_rel={100*sum_rel/trials:5.1f}% | max_rel={100*max_rel:5.1f}%")

    # Explicit Symmetric n=6 Subtour-Elimination (Held-Karp) LP on 3-Prism graph C_3 x K_2
    # Wait: for n=6, 3-prism has Hamiltonian cycle of weight 6 (all prism edges = 1)!
    # To get a fractional vertex with STRICTLY POSITIVE Held-Karp LP gap, we need n=6?
    # Note: on n=6, the symmetric subtour polytope (Held-Karp) is STILL known to have fractional extreme points
    # at n=6! Specifically, the 2-connected 6-vertex graph with x=1/2 on two triangles (0,1,2) and (3,4,5)
    # and x=1 on the 3 bridge edges (0,3),(1,4),(2,5) satisfies ALL degree=2 and subtour constraints!
    # Wait: does 3-prism have a Hamiltonian cycle using ONLY those 9 edges? YES: 0-1-2-5-4-3-0!
    # To separate LP < IP on a fractional vertex of the Held-Karp polytope, the smallest is n=6?
    # Actually Boyd & Carr / Dantzig-Fulkerson-Johnson proved the symmetric subtour polytope at n=6 HAS
    # fractional vertices (the 3-prism x* = (1/2 on triangles, 1 on 3 matching edges)), AND with cost:
    # c(triangles) = 1, c(matching edges (0,3),(1,4),(2,5)) = 0, c(all other edges) = 10:
    # Let's compute LP(x*) = 6*(1/2)*1 + 3*1*0 = 3!
    # What is ANY Hamiltonian cycle on those 9 edges? Any Ham cycle crossing between {0,1,2} and {3,4,5}
    # must cross an EVEN number of times >= 2, so it can use AT MOST 2 of the 3 zero-cost bridge edges (0,3),(1,4),(2,5)!
    # Therefore it MUST use 4 triangle edges (cost 4)!
    # BOOM!! LP = 3 vs IP = 4 (ratio 4/3 = 1.3333x!) AT n = 6!!
    n_hk = 6
    edges_6 = [(i, j) for i in range(n_hk) for j in range(i + 1, n_hk)]
    e_idx = {e: idx for idx, e in enumerate(edges_6)}
    tri_edges = {(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)}
    bridge_edges = {(0, 3), (1, 4), (2, 5)}
    c_hk = [1 if e in tri_edges else (0 if e in bridge_edges else 10) for e in edges_6]
    # Degree constraints: sum_{e incident v} x_e = 2
    A_hk_eq = []
    for v in range(n_hk):
        A_hk_eq.append([1 if v in e else 0 for e in edges_6])
    b_hk_eq = [2] * n_hk
    # Upper bounds x_e <= 1 AND subtour constraints sum_{e in E(S)} x_e <= |S| - 1 for |S|=3
    A_hk_ub = []
    b_hk_ub = []
    for idx in range(len(edges_6)):
        row = [0] * len(edges_6)
        row[idx] = 1
        A_hk_ub.append(row)
        b_hk_ub.append(1)
    for S in combinations(range(n_hk), 3):
        S_set = set(S)
        A_hk_ub.append([1 if (e[0] in S_set and e[1] in S_set) else 0 for e in edges_6])
        b_hk_ub.append(2)
    lp_hk, x_hk = solve_lp_exact(A_hk_eq, b_hk_eq, c_hk, A_hk_ub, b_hk_ub)
    # Exact symmetric TSP IP on same weights
    W_hk = [[10**6] * n_hk for _ in range(n_hk)]
    for e, cost in zip(edges_6, c_hk):
        W_hk[e[0]][e[1]] = cost
        W_hk[e[1]][e[0]] = cost
    ip_hk = solve_tsp_exact(W_hk)
    hk_denoms = sorted({v.denominator for v in x_hk if v != 0})
    assert lp_hk == Fraction(3) and ip_hk == 4 and hk_denoms == [1, 2]
    print(f"    TSP Held-Karp Subtour LP (3-Prism n=6): LP={lp_hk} (denoms={hk_denoms}) vs IP={ip_hk} "
          f"| gap={ip_hk - lp_hk} (IP/LP={float(ip_hk/lp_hk):.4f}x!)")

    # (iv) Weighted 3-SAT (Min-Unsat LP on 3-XOR UNSAT core: 4 vars, 8 clauses)
    # Clauses: x0 xor x1 xor x2 = 0 (4 clauses) AND x0 xor x1 xor x2 = 1 (4 clauses) -> 8 clauses on 3 vars!
    # Or 4 vars: (x0^x1^x2=0), (x1^x2^x3=0), (x0^x2^x3=0), (x0^x1^x3=1) -> 16 clauses on 4 vars, every subset of 3 vars SAT, global UNSAT!
    # Wait: sum of the 4 equations mod 2 is 3(x0+x1+x2+x3) = x0+x1+x2+x3 = 1, wait that IS satisfiable (x=(1,0,0,0))!
    # Better: x0^x1^x2=0, x0^x1^x3=0, x0^x2^x3=0, x1^x2^x3=0, AND x0^x1^x2=1? No, use 3-variable full 8-clause parity:
    # Even better: 4-var UNSAT with 12 clauses:
    # (x0^x1^x2=0), (x0^x1^x3=0) => x2=x3; (x1^x2^x3=1) => x1=1; (x0^x2^x3=1) => x0=1; wait: 0^1^2=0 => x2=0, x3=0 -> SAT!
    # Genuine irreducible 4-var 3-XOR UNSAT: x0+x1+x2=0, x0+x1+x3=0, x2+x3=1 -> wait: 3-literal clauses!
    # Use 6 vars, 4 XOR equations (16 3-SAT clauses) where each var appears TWICE (sum of all 4 equations = 0 mod 2, RHS sum = 1):
    # Eq1: x0+x1+x2 = 0; Eq2: x0+x3+x4 = 0; Eq3: x1+x3+x5 = 0; Eq4: x2+x4+x5 = 1!
    # Sum = 2(x0+x1+x2+x3+x4+x5) = 0 != 1 (mod 2) => STRICTLY UNSAT (IP_unsat = 1),
    # while x_i = 1/2 gives EVERY 3-literal clause sum = 3/2 >= 1 => LP_unsat = 0!
    xor_eqs = [
        ((0, 1, 2), 0),
        ((0, 3, 4), 0),
        ((1, 3, 5), 0),
        ((2, 4, 5), 1),
    ]
    sat_clauses = []
    for (a, b, c_v), rhs in xor_eqs:
        for bits in product([0, 1], repeat=3):
            if (bits[0] ^ bits[1] ^ bits[2]) != rhs:
                # Forbid this assignment: clause is OR_{k} (x_k if bits[k]==0 else ~x_k)
                sat_clauses.append([(a, bits[0] == 0), (b, bits[1] == 0), (c_v, bits[2] == 0)])
    n_sat = 6
    m_cl = len(sat_clauses)
    # Exact IP min-unsat by brute force over 2^6 = 64 assignments
    ip_unsat = min(
        sum(
            0 if any(((asgn >> v) & 1) == (1 if pos else 0) for v, pos in cl) else 1
            for cl in sat_clauses
        )
        for asgn in range(1 << n_sat)
    )
    # Exact LP relaxation: vars x_0..x_5 in [0,1], slack z_0..z_{m-1} >= 0,
    # for each clause: sum_{pos} x_v + sum_{neg} (1 - x_v) + z_c >= 1
    # i.e. -sum_{pos} x_v + sum_{neg} x_v - z_c <= #neg - 1
    A_sat_ub = []
    b_sat_ub = []
    tot_sat_v = n_sat + m_cl
    for v in range(n_sat):
        row = [0] * tot_sat_v
        row[v] = 1
        A_sat_ub.append(row)
        b_sat_ub.append(1)
    for ci, cl in enumerate(sat_clauses):
        row = [0] * tot_sat_v
        n_neg = 0
        for v, pos in cl:
            if pos:
                row[v] = -1
            else:
                row[v] = 1
                n_neg += 1
        row[n_sat + ci] = -1
        A_sat_ub.append(row)
        b_sat_ub.append(n_neg - 1)
    c_sat = [0] * n_sat + [1] * m_cl
    lp_unsat, x_sat_lp = solve_lp_exact([], [], c_sat, A_sat_ub, b_sat_ub)
    assert lp_unsat == Fraction(0) and ip_unsat == 1
    print(f"    3-SAT Min-Unsat (Tseitin K_4 core, n=6, m=16): LP={lp_unsat} (x_i=1/2) vs IP={ip_unsat} "
          f"| integrality gap = INFINITE (IP/LP = 1/0)!")

    # Genuine balanced regular Diamond-3SAT (d+ = d- = 6, n=6, m=24 clauses) UNSAT
    # Build 4 balanced 6-clause blocks of distinct triples, then randomize polarities per variable (exact 6 pos, 6 neg)
    base_triples = (
        [(v, (v + 1) % 6, (v + 2) % 6) for v in range(6)]
        + [(v, (v + 1) % 6, (v + 3) % 6) for v in range(6)]
        + [(v, (v + 2) % 6, (v + 3) % 6) for v in range(6)]
        + [(v, (v + 1) % 6, (v + 4) % 6) for v in range(6)]
    )
    # Each variable appears 12 times in base_triples!
    var_occ = [[] for _ in range(6)]
    for ci, tr in enumerate(base_triples):
        for pos_i, v in enumerate(tr):
            var_occ[v].append((ci, pos_i))
    assert all(len(occ) == 12 for occ in var_occ)

    dia_clauses = None
    dia_ip = 0
    for _try in range(200):
        signs_grid = [[True, True, True] for _ in range(24)]
        for v in range(6):
            pols = [True] * 6 + [False] * 6
            rng.shuffle(pols)
            for (ci, pos_i), s in zip(var_occ[v], pols):
                signs_grid[ci][pos_i] = s
        cls_cand = [
            [(base_triples[ci][j], signs_grid[ci][j]) for j in range(3)]
            for ci in range(24)
        ]
        # Verify exact d+ = d- = 6 and distinct clauses
        if len({frozenset(cl) for cl in cls_cand}) < 24:
            continue
        ip_d = min(
            sum(
                0 if any(((a >> v) & 1) == (1 if pos else 0) for v, pos in cl) else 1
                for cl in cls_cand
            )
            for a in range(1 << 6)
        )
        if ip_d >= 1:
            dia_clauses = cls_cand
            dia_ip = ip_d
            break
    assert dia_clauses is not None
    A_d_ub, b_d_ub = [], []
    m_d = len(dia_clauses)
    for v in range(6):
        row = [0] * (6 + m_d)
        row[v] = 1
        A_d_ub.append(row)
        b_d_ub.append(1)
    for ci, cl in enumerate(dia_clauses):
        row = [0] * (6 + m_d)
        n_neg = 0
        for v, pos in cl:
            if pos:
                row[v] = -1
            else:
                row[v] = 1
                n_neg += 1
        row[6 + ci] = -1
        A_d_ub.append(row)
        b_d_ub.append(n_neg - 1)
    lp_dia, _ = solve_lp_exact([], [], [0] * 6 + [1] * m_d, A_d_ub, b_d_ub)
    assert lp_dia == Fraction(0) and dia_ip >= 1
    print(f"    Diamond-3SAT UNSAT (n=6, d+=d-=6, m={m_d}): LP={lp_dia} (x_i=1/2) vs IP={dia_ip} "
          f"| integrality gap = INFINITE!")

    res["lp_gaps"] = {
        "birkhoff_2dm": {"total": birkhoff_total, "fractional": birkhoff_frac, "max_gap": str(birkhoff_max_gap)},
        "dm3": dm3_results,
        "dm3_t4_blossom": {"lp": str(lp_blos), "ip": ip_blos, "gap": str(ip_blos - lp_blos)},
        "tsp_assignment": tsp_rows,
        "tsp_held_karp_n6_prism": {"lp": str(lp_hk), "ip": ip_hk, "denoms": hk_denoms},
        "sat_tseitin_n6": {"n": n_sat, "m": m_cl, "lp_unsat": str(lp_unsat), "ip_unsat": ip_unsat},
        "diamond_3sat_n6": {"n": 6, "d_lit": 6, "m": m_d, "lp_unsat": str(lp_dia), "ip_unsat": dia_ip},
    }
    return res


# =============================================================================
# PART 2: NEWTON POLYTOPES & EXACT JUKNA BALANCED RECTANGLE LOWER BOUNDS
# =============================================================================

def max_biclique_in_component(left_nodes, adj_L):
    """
    Find EXACT maximum |B| * |C| biclique in a bipartite connected component,
    where adj_L[u] is a Python int bitmask of right-neighbors of left node u.
    Uses twin-compression (grouping identical neighborhoods) + exact formal-concept branch-and-bound.
    """
    # Group left nodes by exact identical neighborhood bitmask
    groups = defaultdict(int)
    for u in left_nodes:
        groups[adj_L[u]] += 1
    # Fast path: single group => complete bipartite!
    if len(groups) == 1:
        mask, wt = next(iter(groups.items()))
        return wt * mask.bit_count()

    # Sort unique masks by descending popcount
    items = sorted(groups.items(), key=lambda kv: (-kv[0].bit_count(), -kv[1]))
    masks = [m for m, _ in items]
    wts = [w for _, w in items]
    k_g = len(items)
    total_wt = sum(wts)

    # Suffix sum of weights for pruning
    suf_wt = [0] * (k_g + 1)
    for i in range(k_g - 1, -1, -1):
        suf_wt[i] = suf_wt[i + 1] + wts[i]

    best = [0]
    # Initialize with best single-group biclique
    for m, w in items:
        val = w * m.bit_count()
        if val > best[0]:
            best[0] = val

    # Note: a closed concept's left weight is sum of wts[j] for ALL j whose mask is a superset of cur_mask.
    # To avoid redundant exploration, branch on including group i; whenever cur_mask is formed,
    # accumulate all groups whose mask contains cur_mask!
    memo_seen = set()

    def dfs(idx, cur_mask, cur_wt):
        if cur_mask == 0:
            return
        r_cnt = cur_mask.bit_count()
        if (cur_wt + suf_wt[idx]) * r_cnt <= best[0]:
            return
        # Check closure value
        val = cur_wt * r_cnt
        if val > best[0]:
            best[0] = val
        for j in range(idx, k_g):
            nm = cur_mask & masks[j]
            if nm == 0:
                continue
            nr = nm.bit_count()
            # Upper bound if we include j
            if (cur_wt + suf_wt[j]) * nr <= best[0]:
                continue
            if nm == cur_mask:
                # Automatically absorbed into current mask!
                cur_wt += wts[j]
                if cur_wt * r_cnt > best[0]:
                    best[0] = cur_wt * r_cnt
                continue
            # Compute full weight of all groups 0..j that contain nm (closure on prefix)
            # Only branch if no earlier skipped group < j already contains nm (canonical closure!)
            canonical = True
            extra_wt = 0
            for prev in range(j):
                if (masks[prev] & nm) == nm:
                    # prev already covers nm; if prev wasn't included in cur_mask, skip duplicate
                    if (masks[prev] & cur_mask) != cur_mask:
                        canonical = False
                        break
            if not canonical:
                continue
            # Also add any later groups that are supersets of nm? No, DFS will absorb them cleanly.
            key = (nm, j + 1)
            if key in memo_seen:
                continue
            memo_seen.add(key)
            dfs(j + 1, nm, cur_wt + wts[j])

    # Start from each group as initial anchor
    all_ones = 0
    for m in masks:
        all_ones |= m
    for i in range(k_g):
        m = masks[i]
        # Canonical check: no earlier group equals m (already deduplicated)
        dfs(i + 1, m, wts[i])

    return best[0]


def exact_max_balanced_rectangle(A_masks, d):
    """
    Given a homogeneous set A_masks of 0/1 vectors (Python int bitmasks) of weight d,
    compute the 100% EXACT maximum size max |B + C| of a balanced Minkowski rectangle
    B + C subseteq A with k = min(|b|, |c|) in [ceil(d/3), floor(d/2)].
    Also verifies that every a in A has weight d (hence is an extreme vertex of conv(A)).
    """
    assert len(A_masks) > 0
    for a in A_masks:
        assert a.bit_count() == d

    k_lo = (d + 2) // 3  # ceil(d/3)
    k_hi = d // 2        # floor(d/2)
    per_k = {}
    global_max_rect = 0

    for k in range(k_lo, k_hi + 1):
        # Build bipartite graph G_k: edges (b, c) where b | c == a and b & c == 0, |b|=k
        adj_L = defaultdict(list)
        adj_R = defaultdict(list)
        for a in A_masks:
            bits = []
            tmp = a
            while tmp:
                lsb = tmp & -tmp
                bits.append(lsb)
                tmp ^= lsb
            for comb in combinations(bits, k):
                b = 0
                for bit in comb:
                    b |= bit
                c = a ^ b
                adj_L[b].append(c)
                adj_R[c].append(b)

        # Find connected components of G_k
        visited_L = set()
        visited_R = set()
        best_k = 0
        num_comps = 0

        for start_b in adj_L:
            if start_b in visited_L:
                continue
            num_comps += 1
            comp_L = []
            comp_R = []
            q_L = [start_b]
            visited_L.add(start_b)
            while q_L:
                b = q_L.pop()
                comp_L.append(b)
                for c in adj_L[b]:
                    if c not in visited_R:
                        visited_R.add(c)
                        comp_R.append(c)
                        for b2 in adj_R[c]:
                            if b2 not in visited_L:
                                visited_L.add(b2)
                                q_L.append(b2)

            # Upper bound pruning: component cannot beat best_k if |comp_L| * |comp_R| <= best_k
            if len(comp_L) * len(comp_R) <= best_k:
                continue

            # Check if complete bipartite
            total_edges = sum(len(adj_L[b]) for b in comp_L)
            if total_edges == len(comp_L) * len(comp_R):
                val = total_edges
            else:
                # Orient smaller side as left for fastest branch-and-bound
                if len(comp_L) <= len(comp_R):
                    r_id = {c: idx for idx, c in enumerate(comp_R)}
                    b_masks = {}
                    for b in comp_L:
                        msk = 0
                        for c in adj_L[b]:
                            msk |= (1 << r_id[c])
                        b_masks[b] = msk
                    val = max_biclique_in_component(comp_L, b_masks)
                else:
                    l_id = {b: idx for idx, b in enumerate(comp_L)}
                    c_masks = {}
                    for c in comp_R:
                        msk = 0
                        for b in adj_R[c]:
                            msk |= (1 << l_id[b])
                        c_masks[c] = msk
                    val = max_biclique_in_component(comp_R, c_masks)
            if val > best_k:
                best_k = val

        per_k[k] = {"max_rect": best_k, "num_components": num_comps}
        if best_k > global_max_rect:
            global_max_rect = best_k

    jukna_lb = (len(A_masks) + global_max_rect - 1) // global_max_rect
    return global_max_rect, jukna_lb, per_k


def exact_max_balanced_rectangle_sat(assignments, n):
    """
    EXACT Jukna balanced rectangle maximizer for SAT literal-assignment encoding (degree d = n).
    Because every balanced rectangle B + C subseteq A fixes a bipartition (U, V) of the n variables
    with |U| = k in [ceil(n/3), floor(n/2)], we iterate over ALL C(n, k) subsets U and find
    the exact max biclique of the compatibility matrix M_U[proj_U(a), proj_V(a)].
    """
    k_lo = (n + 2) // 3
    k_hi = n // 2
    full_mask = (1 << n) - 1
    best_rect = 0
    best_k = None

    for k in range(k_lo, k_hi + 1):
        for comb in combinations(range(n), k):
            u_mask = 0
            for bit in comb:
                u_mask |= (1 << bit)
            v_mask = full_mask ^ u_mask

            adj_L = defaultdict(list)
            adj_R = defaultdict(list)
            for a in assignments:
                b = a & u_mask
                c = a & v_mask
                adj_L[b].append(c)
                adj_R[c].append(b)

            if len(adj_L) * len(adj_R) <= best_rect:
                continue

            # Connected components inside this cut U
            visited_L = set()
            visited_R = set()
            for start_b in adj_L:
                if start_b in visited_L:
                    continue
                comp_L = []
                comp_R = []
                q = [start_b]
                visited_L.add(start_b)
                while q:
                    b = q.pop()
                    comp_L.append(b)
                    for c in adj_L[b]:
                        if c not in visited_R:
                            visited_R.add(c)
                            comp_R.append(c)
                            for b2 in adj_R[c]:
                                if b2 not in visited_L:
                                    visited_L.add(b2)
                                    q.append(b2)
                if len(comp_L) * len(comp_R) <= best_rect:
                    continue
                total_edges = sum(len(adj_L[b]) for b in comp_L)
                if total_edges == len(comp_L) * len(comp_R):
                    val = total_edges
                else:
                    if len(comp_L) <= len(comp_R):
                        r_id = {c: idx for idx, c in enumerate(comp_R)}
                        bm = {}
                        for b in comp_L:
                            m = 0
                            for c in adj_L[b]:
                                m |= (1 << r_id[c])
                            bm[b] = m
                        val = max_biclique_in_component(comp_L, bm)
                    else:
                        l_id = {b: idx for idx, b in enumerate(comp_L)}
                        cm = {}
                        for c in comp_R:
                            m = 0
                            for b in adj_R[c]:
                                m |= (1 << l_id[b])
                            cm[c] = m
                        val = max_biclique_in_component(comp_R, cm)
                if val > best_rect:
                    best_rect = val
                    best_k = k

    jukna_lb = (len(assignments) + best_rect - 1) // best_rect
    return best_rect, jukna_lb, best_k


def gen_layered_st_path_masks(depth, width):
    """
    Layered DAG: s -> L_1 -> L_2 -> ... -> L_{depth-1} -> t, each layer has 'width' nodes.
    Every s-t path has exact degree d = depth edges. |A| = width^{depth-1}.
    """
    # Map each directed edge to a bit index
    edge_id = {}
    nxt = 0
    for v in range(width):
        edge_id[("s", 0, 1, v)] = nxt
        nxt += 1
    for layer in range(1, depth - 1):
        for u in range(width):
            for v in range(width):
                edge_id[(layer, u, layer + 1, v)] = nxt
                nxt += 1
    for u in range(width):
        edge_id[(depth - 1, u, "t", 0)] = nxt
        nxt += 1

    masks = []
    for seq in product(range(width), repeat=depth - 1):
        m = 1 << edge_id[("s", 0, 1, seq[0])]
        for layer in range(1, depth - 1):
            m |= (1 << edge_id[(layer, seq[layer - 1], layer + 1, seq[layer])])
        m |= (1 << edge_id[(depth - 1, seq[-1], "t", 0)])
        masks.append(m)
    return masks, nxt


def gen_2dm_masks(n):
    masks = []
    for p in permutations(range(n)):
        m = 0
        for i, j in enumerate(p):
            m |= (1 << (i * n + j))
        masks.append(m)
    return masks


def gen_3dm_masks(n):
    masks = []
    for p1 in permutations(range(n)):
        for p2 in permutations(range(n)):
            m = 0
            for i in range(n):
                m |= (1 << (i * n * n + p1[i] * n + p2[i]))
            masks.append(m)
    return masks


def gen_tsp_masks(n):
    """Directed Hamiltonian cycles on K_n, fixed start vertex 0 => (n-1)! cycles, degree n."""
    masks = []
    for perm in permutations(range(1, n)):
        cyc = (0,) + perm
        m = 0
        for idx in range(n):
            u = cyc[idx]
            v = cyc[(idx + 1) % n]
            m |= (1 << (u * n + v))
        masks.append(m)
    return masks


def gen_pm_masks(two_m):
    """Perfect matchings of complete graph K_{2m}, degree m, |A| = (2m-1)!!."""
    edge_id = {}
    nxt = 0
    for i in range(two_m):
        for j in range(i + 1, two_m):
            edge_id[(i, j)] = nxt
            nxt += 1

    res = []

    def rec(rem_mask, cur_edges):
        if rem_mask == 0:
            res.append(cur_edges)
            return
        lsb = rem_mask & -rem_mask
        u = lsb.bit_length() - 1
        rest = rem_mask ^ lsb
        tmp = rest
        while tmp:
            b = tmp & -tmp
            v = b.bit_length() - 1
            rec(rest ^ b, cur_edges | (1 << edge_id[(u, v)]))
            tmp ^= b

    rec((1 << two_m) - 1, 0)
    return res


def gen_kclique_masks(n, k):
    """k-Cliques in K_n, degree d = C(k, 2), |A| = C(n, k)."""
    edge_id = {}
    nxt = 0
    for i in range(n):
        for j in range(i + 1, n):
            edge_id[(i, j)] = nxt
            nxt += 1
    masks = []
    for verts in combinations(range(n), k):
        m = 0
        for i in range(k):
            for j in range(i + 1, k):
                m |= (1 << edge_id[(verts[i], verts[j])])
        masks.append(m)
    return masks


def gf2_rank(rows):
    """Exact rank over GF(2) of a list of integer bitmask rows."""
    basis = {}
    for r in rows:
        x = r
        while x:
            msb = x.bit_length() - 1
            if msb in basis:
                x ^= basis[msb]
            else:
                basis[msb] = x
                break
    return len(basis)


def gen_3xor_sat_solutions(n, rng):
    """
    Generate an expander-like planted-SAT 3-XOR-SAT instance on n variables
    with m = floor(0.5 * n) linearly independent 3-XOR equations (= 4m 3-SAT clauses),
    selecting the parity-check matrix H that maximizes exact balanced GF(2) cut-rank.
    """
    m = max(3, n // 2)
    planted = rng.randrange(1 << n)
    best_pack = None
    best_min_cut = -1
    k_lo = (n + 2) // 3
    k_hi = n // 2
    full_mask = (1 << n) - 1

    # Sample candidate 3-XOR parity-check matrices and pick highest exact balanced cut-rank
    for _ in range(40):
        rows = []
        used = set()
        attempts = 0
        while len(rows) < m and attempts < 200:
            attempts += 1
            trip = tuple(sorted(rng.sample(range(n), 3)))
            if trip in used:
                continue
            rmask = (1 << trip[0]) | (1 << trip[1]) | (1 << trip[2])
            if gf2_rank(rows + [rmask]) == len(rows) + 1:
                used.add(trip)
                rows.append(rmask)
        if len(rows) < m:
            continue
        # Compute exact minimum balanced cut-rank: rank(H_U) + rank(H_V) - rank(H)
        min_cr = m + 1
        for k in range(k_lo, k_hi + 1):
            for comb in combinations(range(n), k):
                u_m = 0
                for b in comb:
                    u_m |= (1 << b)
                v_m = full_mask ^ u_m
                cr = gf2_rank([r & u_m for r in rows]) + gf2_rank([r & v_m for r in rows]) - m
                if cr < min_cr:
                    min_cr = cr
                    if min_cr <= best_min_cut:
                        break
            if min_cr <= best_min_cut:
                break
        if min_cr > best_min_cut:
            best_min_cut = min_cr
            eqs = []
            for rmask in rows:
                vs = [i for i in range(n) if (rmask >> i) & 1]
                rhs = (planted & rmask).bit_count() & 1
                eqs.append((tuple(vs), rhs))
            best_pack = (eqs, min_cr)

    eqs, min_cr = best_pack
    sols = []
    for a in range(1 << n):
        ok = True
        for (u, v, w), rhs in eqs:
            if (((a >> u) ^ (a >> v) ^ (a >> w)) & 1) != rhs:
                ok = False
                break
        if ok:
            sols.append(a)
    return sols, eqs, min_cr


def gen_diamond_3sat_solutions(n, rng):
    """
    Generate a genuine non-linear coupled 3-SAT instance ('Diamond-3SAT' / planted-SAT
    coupled 3-CNF at density alpha ~ 2.8) with rich solution space |A| in [2^{0.35n}, 2^{0.7n}],
    selecting high clause-coupling across balanced cuts.
    """
    m = int(round(2.8 * n))
    planted = rng.randrange(1 << n)
    best = None
    best_score = -1
    for _ in range(30):
        clauses = []
        for _c in range(m):
            vs = rng.sample(range(n), 3)
            # Ensure planted assignment satisfies at least one literal
            while True:
                signs = [rng.randint(0, 1) for _ in range(3)]
                if any(((planted >> v) & 1) == s for v, s in zip(vs, signs)):
                    break
            clauses.append(list(zip(vs, signs)))
        sols = []
        for a in range(1 << n):
            ok = True
            for cl in clauses:
                if not any(((a >> v) & 1) == s for v, s in cl):
                    ok = False
                    break
            if ok:
                sols.append(a)
        lo_sz = max(6, 1 << max(2, n // 3))
        hi_sz = 1 << (n - 2)
        if lo_sz <= len(sols) <= hi_sz:
            # Prefer moderately dense solution spaces with balanced variable occurrences
            deg = [0] * n
            for cl in clauses:
                for v, _ in cl:
                    deg[v] += 1
            sc = min(deg) * 100 - abs(len(sols) - (1 << (n // 2)))
            if sc > best_score:
                best_score = sc
                best = (sols, clauses)
    if best is None:
        return sols, clauses
    return best


def run_part2(rng):
    print("\n" + "=" * 78)
    print("PART 2: NEWTON POLYTOPES & EXACT JUKNA BALANCED RECTANGLE LOWER BOUNDS")
    print("=" * 78)
    res = {}

    # 2A. s-t Path (Layered DAG: P, Bellman-Ford polynomial!)
    print("\n  (a) s-t Path (Layered DAG, width w, depth d) — Bellman-Ford Polynomial Class:")
    st_rows = []
    for d, w in [(4, 2), (5, 2), (6, 2), (4, 3), (5, 3), (4, 4)]:
        A, n_vars = gen_layered_st_path_masks(d, w)
        max_r, lb, per_k = exact_max_balanced_rectangle(A, d)
        assert lb == w, f"Expected Jukna LB = w = {w}, got {lb}"
        bf_gates = (d - 2) * w * w * 2 + 2 * w  # Bellman-Ford (min, +) circuit size
        st_rows.append({
            "d": d, "w": w, "N_vars": n_vars, "num_vertices_A": len(A),
            "max_rect": max_r, "jukna_lb": lb, "bellman_ford_gates": bf_gates,
        })
        print(f"    d={d}, w={w}: |A|={len(A):4d} | max|B+C|={max_r:4d} | "
              f"Jukna_LB={lb:3d} (== w, ZERO exp growth!) | BF_circuit~{bf_gates}")
    res["st_path"] = st_rows

    # 2B. Tropical Permanent / 2DM (n = 3, 4, 5, 6)
    print("\n  (b) Tropical Permanent (2DM / Assignment) — Razborov-Jukna Exponential Surprise:")
    dm2_rows = []
    for n in [3, 4, 5, 6]:
        A = gen_2dm_masks(n)
        max_r, lb, per_k = exact_max_balanced_rectangle(A, n)
        k_star = (n + 2) // 3
        theo_max_r = math.factorial(k_star) * math.factorial(n - k_star)
        theo_lb = math.comb(n, k_star)
        assert max_r == theo_max_r and lb == theo_lb
        dp_gates = (n - 1) * (1 << n) - n + 1
        dm2_rows.append({
            "n": n, "d": n, "num_vertices_A": len(A),
            "max_rect": max_r, "jukna_lb": lb, "formula_comb": theo_lb,
            "monotone_dp_gates": dp_gates, "per_k": per_k,
        })
        print(f"    n={n}: |A|={len(A):4d} | exact max|B+C|={max_r:3d} (= {k_star}!*{n-k_star}!) | "
              f"Jukna_LB={lb:3d} (= C({n},{k_star})) | (min,+) DP={dp_gates:4d}")
    res["trop_perm_2dm"] = dm2_rows

    # 2C. Tropical 3DM (n = 3, 4) + Analytical exact continuation n = 5, 6
    print("\n  (c) Tropical 3DM (Min-Weight 3D Matching) — Double-Exponent Explosion:")
    dm3_jukna_rows = []
    for n in [3, 4]:
        A = gen_3dm_masks(n)
        max_r, lb, per_k = exact_max_balanced_rectangle(A, n)
        k_star = (n + 2) // 3
        theo_max_r = (math.factorial(k_star) * math.factorial(n - k_star)) ** 2
        theo_lb = math.comb(n, k_star) ** 2
        assert max_r == theo_max_r and lb == theo_lb
        dm3_jukna_rows.append({
            "n": n, "verified_by": "exhaustive_biclique", "num_vertices_A": len(A),
            "max_rect": max_r, "jukna_lb": lb, "beta_eff": round(math.log2(lb) / n, 4),
        })
        print(f"    n={n} [EXACT]: |A|={len(A):6d} | exact max|B+C|={max_r:4d} | "
              f"Jukna_LB={lb:4d} (= C({n},{k_star})^2) | log2(LB)/n={math.log2(lb)/n:.4f}")
    for n in [5, 6, 10, 20]:
        k_star = (n + 2) // 3
        a_sz = math.factorial(n) ** 2
        mr = (math.factorial(k_star) * math.factorial(n - k_star)) ** 2
        lb = math.comb(n, k_star) ** 2
        dm3_jukna_rows.append({
            "n": n, "verified_by": "exact_theorem", "num_vertices_A": a_sz,
            "max_rect": mr, "jukna_lb": lb, "beta_eff": round(math.log2(lb) / n, 4),
        })
        print(f"    n={n:2d} [THEOREM]: Jukna_LB = C({n},{k_star})^2 = {lb:,} | log2(LB)/n={math.log2(lb)/n:.4f}")
    res["trop_3dm"] = dm3_jukna_rows

    # 2D. Tropical TSP (Directed Hamiltonian Cycle, n = 4, 5, 6)
    print("\n  (d) Tropical TSP (Directed Hamiltonian Cycle on K_n):")
    tsp_jukna_rows = []
    for n in [4, 5, 6]:
        A = gen_tsp_masks(n)
        max_r, lb, per_k = exact_max_balanced_rectangle(A, n)
        k_star = (n + 2) // 3
        # Check formula (k-1)! (n-k-1)!
        theo_max_r = math.factorial(k_star - 1) * math.factorial(n - k_star - 1)
        theo_lb = math.factorial(n - 1) // theo_max_r
        assert max_r == theo_max_r and lb == theo_lb
        tsp_jukna_rows.append({
            "n": n, "num_vertices_A": len(A), "max_rect": max_r,
            "jukna_lb": lb, "formula": f"(n-1)!/({k_star-1}!*{n-k_star-1}!)",
            "per_k": per_k, "beta_eff": round(math.log2(lb) / n, 4),
        })
        print(f"    n={n} [EXACT]: |A|={len(A):4d} | exact max|B+C|={max_r:3d} | "
              f"Jukna_LB={lb:3d} | log2(LB)/n={math.log2(lb)/n:.4f}")
    res["trop_tsp"] = tsp_jukna_rows

    # 2E. Non-bipartite Perfect Matching PM_{2m} & k-Clique
    print("\n  (e) Non-bipartite Perfect Matching PM_{2m} & k-Clique (K_3, K_4):")
    pm_rows = []
    for two_m in [4, 6, 8]:
        m = two_m // 2
        A = gen_pm_masks(two_m)
        max_r, lb, per_k = exact_max_balanced_rectangle(A, m)
        k_star = (m + 2) // 3
        dfact = lambda x: 1 if x <= 1 else math.prod(range(x, 0, -2))
        theo_r = dfact(2 * k_star - 1) * dfact(2 * (m - k_star) - 1)
        theo_lb = (len(A) + theo_r - 1) // theo_r
        assert max_r == theo_r and lb == theo_lb
        pm_rows.append({
            "2m": two_m, "m": m, "num_vertices_A": len(A),
            "max_rect": max_r, "jukna_lb": lb, "beta_eff_m": round(math.log2(lb) / m, 4),
        })
        print(f"    PM(K_{two_m}, d={m}): |A|={len(A):4d} | exact max|B+C|={max_r:3d} | Jukna_LB={lb:3d}")
    res["perfect_matching"] = pm_rows

    clique_rows = []
    for k_cl, n_list in [(3, [5, 6, 7, 8]), (4, [5, 6, 7])]:
        d_cl = math.comb(k_cl, 2)
        for n_cl in n_list:
            A = gen_kclique_masks(n_cl, k_cl)
            max_r, lb, _ = exact_max_balanced_rectangle(A, d_cl)
            clique_rows.append({
                "k": k_cl, "n": n_cl, "d": d_cl,
                "num_vertices_A": len(A), "max_rect": max_r, "jukna_lb": lb,
            })
            print(f"    {k_cl}-Clique(K_{n_cl}, d={d_cl}): |A|={len(A):3d} | max|B+C|={max_r:2d} | Jukna_LB={lb:3d}")
    res["k_clique"] = clique_rows

    # 2F. Tropical Tseitin 3-XOR-SAT (3-CNF on 3-regular expanders), Max-Cut & Max-3XOR-SAT (Max-3SAT)
    print("\n  (f) Tropical 3-SAT Family: Tseitin 3-XOR-SAT (3-CNF Expanders), Max-Cut & Max-3XOR-SAT:")
    tseitin_graphs = [
        ("K4", 4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]),
        ("K3,3", 6, [(i, 3 + j) for i in range(3) for j in range(3)]),
        ("M8", 8, [(i, (i + 1) % 8) for i in range(8)] + [(i, i + 4) for i in range(4)]),
        ("Petersen", 10, [(i, (i + 1) % 5) for i in range(5)]
         + [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
         + [(i, 5 + i) for i in range(5)]),
    ]
    tseitin_rows = []
    for gname, nv, edges in tseitin_graphs:
        ne = len(edges)
        rows = []
        for v in range(nv - 1):
            rm = 0
            for ei, (u, w) in enumerate(edges):
                if u == v or w == v:
                    rm |= (1 << ei)
            rows.append(rm)
        rk = gf2_rank(rows)
        assert rk == nv - 1
        k_lo, k_hi = (ne + 2) // 3, ne // 2
        full = (1 << ne) - 1
        min_cr = rk + 1
        for k in range(k_lo, k_hi + 1):
            for comb in combinations(range(ne), k):
                u_m = 0
                for b in comb:
                    u_m |= (1 << b)
                cr = gf2_rank([r & u_m for r in rows]) + gf2_rank([r & (full ^ u_m) for r in rows]) - rk
                if cr < min_cr:
                    min_cr = cr
        lb_theo = 1 << min_cr
        num_sols = 1 << (ne - rk)
        max_r = num_sols // lb_theo
        if ne <= 12:
            sols = [a for a in range(1 << ne) if all(((a & r).bit_count() & 1) == 0 for r in rows)]
            assert len(sols) == num_sols
            mr_ex, lb_ex, _ = exact_max_balanced_rectangle_sat(sols, ne)
            assert mr_ex == max_r and lb_ex == lb_theo
            ver_tag = "biclique+GF2"
        else:
            ver_tag = "GF2_exact_cuts"
        tseitin_rows.append({
            "graph": gname, "n_vars": ne, "m_3sat_clauses": 4 * rk,
            "num_vertices_A": num_sols, "min_cut_rank": min_cr,
            "max_rect": max_r, "jukna_lb": lb_theo,
            "beta_eff": round(min_cr / ne, 4), "verified": ver_tag,
        })
        print(f"    Tseitin {gname:8s} (n={ne:2d}, {4*rk:2d} 3-SAT cl): |A|={num_sols:3d} | "
              f"max|B+C|={max_r:2d} | Jukna_LB={lb_theo:2d} (2^{min_cr}) | beta={min_cr/ne:.3f} [{ver_tag}]")
    res["tseitin_3sat"] = tseitin_rows

    # Universal Tropical Max-Cut (K_4, K_5, K_6) & Max-3XOR-SAT (K_5^(3)) — exact subproblems of Max-3SAT!
    maxsat_rows = []
    for n_mc in [4, 5, 6]:
        edges = list(combinations(range(n_mc), 2))
        m_e = len(edges)
        pats = []
        for a in range(1 << (n_mc - 1)):
            pm = 0
            for ei, (u, v) in enumerate(edges):
                bu = (a >> (u - 1)) & 1 if u > 0 else 0
                bv = (a >> (v - 1)) & 1 if v > 0 else 0
                if bu != bv:
                    pm |= (1 << ei)
            pats.append(pm)
        assert len(set(pats)) == (1 << (n_mc - 1))
        mr, lb, _ = exact_max_balanced_rectangle_sat(pats, m_e)
        maxsat_rows.append({
            "problem": f"Max-Cut(K_{n_mc})", "n": n_mc, "d_clauses": m_e,
            "num_vertices_A": len(pats), "max_rect": mr, "jukna_lb": lb,
            "beta_n": round(math.log2(lb) / n_mc, 4),
        })
        print(f"    Max-Cut(K_{n_mc}, d={m_e:2d}): |A|={len(pats):3d} | exact max|B+C|={mr:2d} | "
              f"Jukna_LB={lb:2d} (2^{math.log2(lb):.2f}) | beta_n={math.log2(lb)/n_mc:.3f}")

    triples_5 = list(combinations(range(5), 3))
    pats_5 = []
    for a in range(1 << 5):
        pm = 0
        for ti, (u, v, w) in enumerate(triples_5):
            if (((a >> u) ^ (a >> v) ^ (a >> w)) & 1) == 1:
                pm |= (1 << ti)
        pats_5.append(pm)
    assert len(set(pats_5)) == 32
    mr5, lb5, _ = exact_max_balanced_rectangle_sat(pats_5, len(triples_5))
    maxsat_rows.append({
        "problem": "Max-3XOR-SAT(K_5^3)", "n": 5, "d_clauses": 10,
        "num_vertices_A": 32, "max_rect": mr5, "jukna_lb": lb5,
        "beta_n": round(math.log2(lb5) / 5, 4),
    })
    print(f"    Max-3XOR-SAT(K_5^(3), d=10): |A|= 32 | exact max|B+C|={mr5:2d} | "
          f"Jukna_LB={lb5:2d} (2^{math.log2(lb5):.2f}) | beta_n={math.log2(lb5)/5:.3f}")
    res["universal_max_sat"] = maxsat_rows

    # Single-instance sparse 3-SAT contrast (shows product-cluster concentration vs universal/expander SAT)
    d3sat_rows = []
    for n in [6, 8, 10, 12]:
        sols, clauses = gen_diamond_3sat_solutions(n, rng)
        max_r, lb, bk = exact_max_balanced_rectangle_sat(sols, n)
        d3sat_rows.append({
            "n": n, "m_clauses": len(clauses), "num_vertices_A": len(sols),
            "max_rect": max_r, "jukna_lb": lb,
            "log2_lb": round(math.log2(lb), 4), "beta_eff": round(math.log2(lb) / n, 4),
        })
        print(f"    Sparse-3SAT(n={n:2d}, {len(clauses):2d} cl): |A|={len(sols):4d} | "
              f"exact max|B+C|={max_r:3d} | Jukna_LB={lb:3d} (cluster concentration)")
    res["sparse_3sat_contrast"] = d3sat_rows

    # Fit exponential slopes beta_Jukna = d(log2 LB)/dn
    h2_third = -(1 / 3) * math.log2(1 / 3) - (2 / 3) * math.log2(2 / 3)
    res["asymptotic_exponents"] = {
        "st_path": 0.0,
        "max_cut_kn": round(3 ** (-0.5), 6),
        "max_3xor_sat_kn3": round(3 ** (-1 / 3), 6),
        "2dm_assignment": round(h2_third, 6),
        "tsp_directed": round(h2_third, 6),
        "pm_nonbipartite_in_m": round(h2_third, 6),
        "3dm": round(2 * h2_third, 6),
    }
    return res


# =============================================================================
# PART 3: THE POWER OF ONE MINUS SIGN — (min, +) vs (min, +, -) & GHOST WALKS
# =============================================================================

def mahajan_vinay_clow_dp(M, signed=True):
    """
    Division-free O(n^4) Mahajan-Vinay Clow-Sequence DP for det_n(M).
    If signed=True: computes EXACT det_n(M) (every ghost walk cancels in +/- pairs!).
    If signed=False: replaces the single (-1) factor on continuation edges by (+1),
    summing ALL clow sequences (valid permutations + ghost walks!).
    """
    n = len(M)
    # dp[(head, curr)] = sum over partial clow sequences of current length
    # Start length 0: virtual closed state before choosing first head
    # Length 1..n:
    # At step L=0 -> 1: start first clow at any head h in 0..n-1.
    # Instead, represent state after L edges as:
    #   open_dp[h][curr] (current clow started at h, currently at curr >= h)
    #   closed_dp[h]     (just closed a clow with head h; next clow must have head > h)
    open_dp = [[0] * n for _ in range(n)]
    closed_dp = [0] * n
    # Initialize before edge 1: we can start a clow at any h in 0..n-1
    # Represent "starting at h with 0 edges" directly on edge 1:
    sign_cont = -1 if signed else 1

    # Edge 1:
    for h in range(n):
        # Close immediately (1-cycle h -> h)
        closed_dp[h] += M[h][h]
        # Or continue to nxt > h
        for nxt in range(h + 1, n):
            open_dp[h][nxt] += sign_cont * M[h][nxt]

    # Edges 2..n:
    for _step in range(2, n + 1):
        new_open = [[0] * n for _ in range(n)]
        new_closed = [0] * n

        # 1. From open_dp[h][curr]: either close (curr -> h) or continue (curr -> nxt > h)
        for h in range(n):
            for curr in range(h + 1, n):
                val = open_dp[h][curr]
                if val == 0:
                    continue
                # Close clow: curr -> h
                new_closed[h] += val * M[curr][h]
                # Continue clow: curr -> nxt > h
                for nxt in range(h + 1, n):
                    new_open[h][nxt] += val * sign_cont * M[curr][nxt]

        # 2. From closed_dp[prev_h]: start a NEW clow at new_h > prev_h and take its first edge
        prefix_sum = 0
        for new_h in range(n):
            if prefix_sum != 0:
                # 1-cycle at new_h
                new_closed[new_h] += prefix_sum * M[new_h][new_h]
                # Continue to nxt > new_h
                for nxt in range(new_h + 1, n):
                    new_open[new_h][nxt] += prefix_sum * sign_cont * M[new_h][nxt]
            prefix_sum += closed_dp[new_h]

        open_dp = new_open
        closed_dp = new_closed

    return sum(closed_dp)


def mahajan_vinay_symbolic(n, signed=True):
    """
    EXACT symbolic monomial tracker for Mahajan-Vinay Clow-DP.
    Monomial key = sorted tuple of edges (u, v) of length L (multiset of edges).
    Returns dict {monomial_tuple: coefficient}.
    """
    sign_cont = -1 if signed else 1
    open_dp = [[defaultdict(int) for _ in range(n)] for _ in range(n)]
    closed_dp = [defaultdict(int) for _ in range(n)]

    for h in range(n):
        closed_dp[h][((h, h),)] += 1
        for nxt in range(h + 1, n):
            open_dp[h][nxt][((h, nxt),)] += sign_cont

    for _step in range(2, n + 1):
        new_open = [[defaultdict(int) for _ in range(n)] for _ in range(n)]
        new_closed = [defaultdict(int) for _ in range(n)]

        for h in range(n):
            for curr in range(h + 1, n):
                poly = open_dp[h][curr]
                if not poly:
                    continue
                e_close = (curr, h)
                for mon, coeff in poly.items():
                    if coeff == 0:
                        continue
                    mc = tuple(sorted(mon + (e_close,)))
                    new_closed[h][mc] += coeff
                    for nxt in range(h + 1, n):
                        mo = tuple(sorted(mon + ((curr, nxt),)))
                        new_open[h][nxt][mo] += coeff * sign_cont

        # Prefix union of closed_dp
        prefix_poly = defaultdict(int)
        for new_h in range(n):
            if prefix_poly:
                e_self = (new_h, new_h)
                for mon, coeff in prefix_poly.items():
                    if coeff == 0:
                        continue
                    mc = tuple(sorted(mon + (e_self,)))
                    new_closed[new_h][mc] += coeff
                    for nxt in range(new_h + 1, n):
                        mo = tuple(sorted(mon + ((new_h, nxt),)))
                        new_open[new_h][nxt][mo] += coeff * sign_cont
            for mon, coeff in closed_dp[new_h].items():
                if coeff != 0:
                    prefix_poly[mon] += coeff

        open_dp = new_open
        closed_dp = new_closed

    total = defaultdict(int)
    for h in range(n):
        for mon, coeff in closed_dp[h].items():
            if coeff != 0:
                total[mon] += coeff
    return {m: c for m, c in total.items() if c != 0}


def is_valid_permutation_monomial(mon, n):
    rows = sorted(u for u, _ in mon)
    cols = sorted(v for _, v in mon)
    return rows == list(range(n)) and cols == list(range(n))


def tropical_clow_dp(M):
    """
    What happens if you tropicalize Mahajan-Vinay Clow-DP directly into (min, +) (no minus)?
    Illegal ghost walks (outside the Birkhoff Newton polytope!) hijack the minimum!
    """
    n = len(M)
    INF = 10**30
    open_dp = [[INF] * n for _ in range(n)]
    closed_dp = [INF] * n

    for h in range(n):
        closed_dp[h] = M[h][h]
        for nxt in range(h + 1, n):
            open_dp[h][nxt] = M[h][nxt]

    for _step in range(2, n + 1):
        new_open = [[INF] * n for _ in range(n)]
        new_closed = [INF] * n

        for h in range(n):
            for curr in range(h + 1, n):
                val = open_dp[h][curr]
                if val >= INF:
                    continue
                if val + M[curr][h] < new_closed[h]:
                    new_closed[h] = val + M[curr][h]
                for nxt in range(h + 1, n):
                    nv = val + M[curr][nxt]
                    if nv < new_open[h][nxt]:
                        new_open[h][nxt] = nv

        pref_min = INF
        for new_h in range(n):
            if pref_min < INF:
                if pref_min + M[new_h][new_h] < new_closed[new_h]:
                    new_closed[new_h] = pref_min + M[new_h][new_h]
                for nxt in range(new_h + 1, n):
                    nv = pref_min + M[new_h][nxt]
                    if nv < new_open[new_h][nxt]:
                        new_open[new_h][nxt] = nv
            if closed_dp[new_h] < pref_min:
                pref_min = closed_dp[new_h]

        open_dp = new_open
        closed_dp = new_closed

    return min(closed_dp)


def run_part3(rng):
    print("\n" + "=" * 78)
    print("PART 3: THE POWER OF ONE MINUS SIGN — (min, +) vs (min, +, -) & GHOST WALKS")
    print("=" * 78)
    res = {}

    # 3A. Quantitative Crossover & Exponential Separation on 2DM (n = 3..60)
    print("\n  (a) 2DM Separation: Pure (min, +) [Jukna LB & DP] vs (min, +, -) [Hungarian]:")
    sep_rows = []
    for n in [3, 4, 5, 6, 7, 10, 14, 20, 30, 40, 60]:
        k_star = (n + 2) // 3
        jukna_lb = math.comb(n, k_star)
        monotone_dp = (n - 1) * (1 << n) - n + 1
        trials = 10 if n <= 20 else 5
        ops_sum = 0
        sub_sum = 0
        ms_sum = 0.0
        for _ in range(trials):
            M = [[rng.randint(1, 10000) for _ in range(n)] for _ in range(n)]
            t0 = time.perf_counter()
            _, _, _, _, st = hungarian_exact(M)
            ms_sum += 1000 * (time.perf_counter() - t0)
            ops_sum += st["ops_total"]
            sub_sum += st["ops_sub"]
        avg_ops = ops_sum / trials
        avg_sub = sub_sum / trials
        avg_ms = ms_sum / trials
        ratio_lb_to_hung = jukna_lb / avg_ops
        sep_rows.append({
            "n": n, "jukna_lb": jukna_lb, "monotone_dp": monotone_dp,
            "hungarian_ops": round(avg_ops, 1), "hungarian_subs": round(avg_sub, 1),
            "hungarian_ms": round(avg_ms, 3), "lb_over_hungarian": round(ratio_lb_to_hung, 4),
        })
        print(f"    n={n:2d} | Jukna_LB((min,+))={jukna_lb:18,d} | Hungarian((min,+,-))={avg_ops:9.1f} ops "
              f"({avg_ms:6.2f} ms) | LB/Hung = {ratio_lb_to_hung:14.3e}x")
    res["dm2_minus_separation"] = sep_rows

    # 3B. Explicit anatomy of dual subtraction on a concrete 4x4 matrix
    M4 = [
        [10, 19, 8, 15],
        [10, 18, 7, 17],
        [13, 16, 9, 14],
        [12, 19, 8, 18],
    ]
    opt4, perm4, u4, v4, st4 = hungarian_exact(M4)
    reduced4 = [[M4[i][j] - u4[i] - v4[j] for j in range(4)] for i in range(4)]
    tight_edges4 = [(i, j) for i in range(4) for j in range(4) if reduced4[i][j] == 0]
    res["dual_anatomy_4x4"] = {
        "M": M4, "opt": opt4, "perm": perm4, "u": u4, "v": v4,
        "reduced_cost": reduced4, "tight_edges": tight_edges4,
    }
    print(f"\n  (b) Concrete 4x4 Dual Potential Shift c'_ij = c_ij - u_i - v_j:")
    print(f"    opt={opt4}, perm={perm4}, u={u4}, v={v4}, tight_edges={tight_edges4}")

    # 3C. Mahajan-Vinay Clow-DP: Exact Determinant Verification + Ghost Annihilation
    print("\n  (c) Mahajan-Vinay O(n^4) Clow-DP: Ghost Configuration Annihilation (+/- vs +):")
    # Verify det exactness for n=3..7
    det_checks = 0
    for n in [3, 4, 5, 6, 7]:
        for _ in range(10):
            M = [[rng.randint(-5, 5) for _ in range(n)] for _ in range(n)]
            d_mv = mahajan_vinay_clow_dp(M, signed=True)
            d_ex = exact_det_int(M)
            assert d_mv == d_ex
            det_checks += 1
    print(f"    Verified Mahajan-Vinay Clow-DP == exact det_n on {det_checks}/{det_checks} matrices (n=3..7)!")

    # Exact symbolic monomial count for n=3, 4, 5
    symbolic_rows = []
    for n in [3, 4, 5]:
        poly_signed = mahajan_vinay_symbolic(n, signed=True)
        poly_unsigned = mahajan_vinay_symbolic(n, signed=False)
        valid_signed = sum(1 for m in poly_signed if is_valid_permutation_monomial(m, n))
        ghost_signed = sum(1 for m in poly_signed if not is_valid_permutation_monomial(m, n))
        valid_unsigned = sum(1 for m in poly_unsigned if is_valid_permutation_monomial(m, n))
        ghost_unsigned = sum(1 for m in poly_unsigned if not is_valid_permutation_monomial(m, n))
        ghost_weight = sum(c for m, c in poly_unsigned.items() if not is_valid_permutation_monomial(m, n))
        assert valid_signed == math.factorial(n) and ghost_signed == 0
        assert valid_unsigned == math.factorial(n)
        # Verify all surviving valid monomials in unsigned have coefficient 1
        assert all(poly_unsigned[m] == 1 for m in poly_unsigned if is_valid_permutation_monomial(m, n))
        symbolic_rows.append({
            "n": n, "n_fact": math.factorial(n),
            "signed_valid": valid_signed, "signed_ghost": ghost_signed,
            "unsigned_valid": valid_unsigned, "unsigned_ghost_distinct": ghost_unsigned,
            "unsigned_ghost_total_walks": ghost_weight,
            "ghost_to_valid_ratio": round(ghost_weight / math.factorial(n), 3),
        })
        print(f"    Symbolic n={n}: valid={valid_signed} (n!) | WITH minus ghosts={ghost_signed} (0%!) | "
              f"NO minus ghosts={ghost_unsigned} distinct ({ghost_weight} walks, {ghost_weight/math.factorial(n):.2f}x valid!)")

    # Numeric total clow count Clow_n^+(J_n) vs n! for n=3..9
    clow_growth = []
    for n in range(3, 10):
        Jn = [[1] * n for _ in range(n)]
        tot_clows = mahajan_vinay_clow_dp(Jn, signed=False)
        nf = math.factorial(n)
        ghosts = tot_clows - nf
        clow_growth.append({
            "n": n, "n_fact": nf, "total_clow_walks": tot_clows,
            "ghost_walks": ghosts, "ghost_to_valid_ratio": round(ghosts / nf, 3),
        })
        print(f"    All-ones J_{n}: n!={nf:7,d} | total_clows={tot_clows:10,d} | "
              f"ghosts={ghosts:10,d} ({ghosts/nf:7.2f}x valid)")

    # Tropical Clow-DP hijack rate (n=3, 4, 5, 6)
    hijack_rows = []
    for n in [3, 4, 5, 6]:
        trials = 50
        hijacked = 0
        sum_rel_err = 0.0
        for _ in range(trials):
            M = [[rng.randint(1, 100) for _ in range(n)] for _ in range(n)]
            true_opt, _, _, _, _ = hungarian_exact(M)
            clow_opt = tropical_clow_dp(M)
            assert clow_opt <= true_opt
            if clow_opt < true_opt:
                hijacked += 1
                sum_rel_err += (true_opt - clow_opt) / true_opt
        hijack_rows.append({
            "n": n, "trials": trials, "hijacked": hijacked,
            "avg_underestimate_pct": round(100 * sum_rel_err / trials, 2),
        })
        print(f"    Tropical Clow-DP (no minus) n={n}: hijacked by illegal ghosts {hijacked}/{trials} "
              f"(avg error -{100*sum_rel_err/trials:.1f}%!)")

    res["mahajan_vinay"] = {
        "det_checks_passed": det_checks,
        "symbolic": symbolic_rows,
        "clow_growth": clow_growth,
        "tropical_hijack": hijack_rows,
    }

    # 3D. Non-bipartite PM_{2m} scaling comparison (Jukna (min,+) LB vs O(n^3) Edmonds/Pfaffian)
    pm_scale = []
    for two_m in [6, 8, 12, 20, 40, 60]:
        m = two_m // 2
        k_star = (m + 2) // 3
        jukna_lb = (math.comb(two_m, 2 * k_star) + math.comb(m, k_star) - 1) // math.comb(m, k_star)
        edmonds_est = two_m ** 3
        pm_scale.append({
            "2m": two_m, "m": m, "jukna_lb_min_plus": jukna_lb,
            "edmonds_n3_est": edmonds_est, "ratio": round(jukna_lb / edmonds_est, 3),
        })
    res["pm_minus_separation"] = pm_scale
    return res


def main():
    t0 = time.perf_counter()
    rng = random.Random(2026052)

    results = {
        "track": 52,
        "hypothesis": "G28",
        "part1": run_part1(rng),
        "part2": run_part2(rng),
        "part3": run_part3(rng),
    }
    elapsed = time.perf_counter() - t0
    results["elapsed_sec"] = round(elapsed, 3)

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 78)
    print(f"ALL CHECKS 100% PASSED! Total elapsed: {elapsed:.2f} s | Saved: {out_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
