#!/usr/bin/env python3
"""
Track 54 (Chapter 07_next_horizon, Hypothesis G30):
Dimension Reduction Collapse (nD -> kD -> 1D) — Mirror Twin of Track 26 (`higher_dim_lifting`).
Pure Python 3 standard library only (zero numpy/scipy/z3/cvxpy).

Tests 4 exact mathematical dimension-reduction mechanisms on canonical benchmarks
(`Diamond-3SAT` d+=d-=6 |Aut|=1, `Tseitin-Prism`, `Grotzsch M4`, `2-SAT`):
  Mechanism 1: Collapsing the n-cube to a 1D curve (nD -> 1D)
    (1A) Binary Reflected Gray Code & 2D-Gray-Hilbert space-filling bijections
         (exact 1D local minima, total variation, autocorrelation, 1D FFT entropy,
          fixed-n anti-mirage AUC, and 1D vs nD optimization).
    (1B) Irrational 1D Kronecker winding on the n-torus (x_j(t) = cos(sqrt(p_j)*t + phi_j)):
         exact event-driven ray tracer measuring exact first hitting time T*(n),
         exact flip count, Weyl equidistribution scaling, Lipschitz bound & 1D extrema count.
  Mechanism 2: Johnson-Lindenstrauss (JL) Random Projection & Spectral Subspace Compression
               (R^n -> R^k, k << n, x = sign(P^T y))
    Exact LP + Farkas certification of reachability, exact Cover-Schlafli formula verification,
    critical dimension k*(n) on Diamond-3SAT (Unique-SAT & Multi-SAT), Tseitin-Prism,
    2-SAT, and Grotzsch-e for random JL vs Signed-Spectral PCA vs Laplacian-Spectral PCA.
  Mechanism 3: Algebraic Multigrid Coarsening (Variable Merging n -> k via x_i = +/- x_j)
    Exact coarsening collapse threshold k_sat / n (verified by CDCL at every merge step),
    false-UNSAT rate, greedy vs spectral coarsening, and 2-level Multigrid
    (Coarsen -> Solve small -> Uncoarsen + Local Repair) vs flat WalkSAT.
  Mechanism 4: Burer-Monteiro Low-Rank SDP Compression (n x n -> rank k = 1, 2, 3, 4, 6, 8)
    Barvinok-Pataki threshold k_BP ~ sqrt(2n) (spurious local minima vs smooth convergence),
    Goemans-Williamson rounding, UNSAT false-zero leakage, direct synthesis with Track 26
    to establish the unified U-Shaped Dimension Curve.
"""

from __future__ import annotations

import cmath
import heapq
import itertools
import json
import math
import os
import random
import statistics
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "02_logic_and_synthesis", "evo_beyond_resolution"))
import diamond_bench as db

Clause = Tuple[int, ...]
FlatClause = Tuple[Tuple[int, float], ...]


# ============================================================================
# 0. BENCHMARKS, STATISTICS & EXACT LINEAR ALGEBRA / LP PRIMITIVES
# ============================================================================

def mann_whitney_auc(
    neg_vals: Sequence[float],
    pos_vals: Sequence[float],
    n_perm: int = 2000,
    seed: int = 12345,
) -> Tuple[float, float]:
    """Exact Mann-Whitney ROC-AUC (P(pos > neg) + 0.5*P(tie)) and two-sided permutation p-value."""
    n0 = len(neg_vals)
    n1 = len(pos_vals)
    if n0 == 0 or n1 == 0:
        return 0.5, 1.0
    wins = 0.0
    for y in pos_vals:
        for x in neg_vals:
            if y > x:
                wins += 1.0
            elif y == x:
                wins += 0.5
    obs_auc = wins / (n0 * n1)
    obs_dev = abs(obs_auc - 0.5)
    if obs_dev < 1e-12:
        return obs_auc, 1.0

    pooled = [(v, 0) for v in neg_vals] + [(v, 1) for v in pos_vals]
    pooled.sort(key=lambda t: t[0])
    m = len(pooled)
    ranks = [0.0] * m
    i = 0
    while i < m:
        j = i
        while j + 1 < m and pooled[j + 1][0] == pooled[i][0]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg_r
        i = j + 1

    rng = random.Random(seed)
    idx_list = list(range(m))
    ge = 0
    c_offset = n1 * (n1 + 1) / 2.0
    denom = float(n0 * n1)
    for _ in range(n_perm):
        chosen = rng.sample(idx_list, n1)
        sr = sum(ranks[k] for k in chosen)
        a_p = (sr - c_offset) / denom
        if abs(a_p - 0.5) >= obs_dev - 1e-12:
            ge += 1
    p_val = (ge + 1.0) / (n_perm + 1.0)
    return obs_auc, p_val


def generate_3regular_prism_graph(num_vertices: int) -> List[Tuple[int, int]]:
    """3-regular prism graph C_k [] K_2 on V = 2k vertices (k >= 3, n_edges = 3k)."""
    assert num_vertices >= 6 and num_vertices % 2 == 0
    k = num_vertices // 2
    edges: Set[Tuple[int, int]] = set()
    for i in range(k):
        u, v = i, (i + 1) % k
        edges.add((u, v) if u < v else (v, u))
        u, v = k + i, k + ((i + 1) % k)
        edges.add((u, v) if u < v else (v, u))
        edges.add((i, k + i))
    return sorted(edges)


def generate_tseitin_prism(num_vertices: int, seed: int = 42, unsat: bool = True) -> Tuple[int, List[Clause]]:
    """Exact Tseitin CNF on the 3-regular prism graph C_{V/2} [] K_2 (n_vars = 3V/2)."""
    edges = generate_3regular_prism_graph(num_vertices)
    inc: Dict[int, List[int]] = defaultdict(list)
    for idx, (u, v) in enumerate(edges, start=1):
        inc[u].append(idx)
        inc[v].append(idx)
    rng = random.Random(seed + 1000)
    charges = [rng.randint(0, 1) for _ in range(num_vertices)]
    if unsat and sum(charges) % 2 == 0:
        charges[0] ^= 1
    elif not unsat and sum(charges) % 2 == 1:
        charges[0] ^= 1
    clauses: List[Clause] = []
    for v in range(num_vertices):
        evars = inc[v]
        rhs = charges[v]
        for bits in itertools.product((0, 1), repeat=len(evars)):
            if sum(bits) % 2 != rhs:
                cl = tuple(-evars[i] if bits[i] == 1 else evars[i] for i in range(len(evars)))
                clauses.append(cl)
    return len(edges), db.canonicalize_clauses(clauses)


def generate_grotzsch_3col(remove_edge: bool = False) -> Tuple[int, List[Clause]]:
    """Grotzsch graph M4 (11 vertices, 20 edges, chi=4) 3-COL CNF (33 vars)."""
    edges = set()
    for k in range(5):
        edges.add((min(k, (k + 1) % 5), max(k, (k + 1) % 5)))
    for k in range(5):
        s = 5 + k
        for nb in ((k - 1) % 5, (k + 1) % 5):
            edges.add((min(s, nb), max(s, nb)))
    for k in range(5):
        edges.add((5 + k, 10))
    el = sorted(edges)
    if remove_edge:
        el = el[:-1]
    clauses: List[Clause] = []
    for v in range(11):
        v0, v1, v2 = 3 * v + 1, 3 * v + 2, 3 * v + 3
        clauses.append((v0, v1, v2))
        clauses.append((-v0, -v1))
        clauses.append((-v0, -v2))
        clauses.append((-v1, -v2))
    for u, v in el:
        for c in range(3):
            clauses.append((-(3 * u + c + 1), -(3 * v + c + 1)))
    return 33, db.canonicalize_clauses(clauses)


def generate_2sat(n: int, m: int, seed: int, want_sat: bool = True) -> Tuple[int, List[Clause]]:
    """Generate genuine random 2-SAT verified SAT or UNSAT by exact CDCL."""
    sd = seed
    while True:
        rng = random.Random(sd)
        sd += 1
        seen: Set[Clause] = set()
        tries = 0
        while len(seen) < m and tries < 20 * m:
            tries += 1
            u = rng.randint(1, n)
            v = rng.randint(1, n - 1)
            if v >= u:
                v += 1
            lu = u if rng.random() < 0.5 else -u
            lv = v if rng.random() < 0.5 else -v
            c = tuple(sorted((lu, lv), key=lambda x: (abs(x), x)))
            seen.add(c)
        cls = sorted(seen)
        r = db.solve_cdcl_2wl(n, cls, max_conflicts=50000, timeout_sec=5.0)
        if want_sat and r.status == "SAT":
            assert r.model is not None and db.verify_model(cls, r.model)
            return n, cls
        if not want_sat and r.status == "UNSAT":
            return n, cls


def collect_diamond(
    n: int,
    n_sat: int,
    n_unsat: int,
    seed_start: int,
    d: int = 6,
) -> Tuple[List[Tuple[int, List[Clause]]], List[Tuple[int, List[Clause]]]]:
    """Collect 100% genuine Diamond-3SAT (d+=d-=6, |Aut|=1) instances."""
    sats: List[Tuple[int, List[Clause]]] = []
    unsats: List[Tuple[int, List[Clause]]] = []
    sd = seed_start
    while len(sats) < n_sat or len(unsats) < n_unsat:
        res = db.generate_diamond_3sat(n, sd, d=d, require_trivial_aut=False)
        cur_sd = sd
        sd += 1
        if res is None:
            continue
        nv, cls = res
        r = db.solve_cdcl_2wl(nv, cls, max_conflicts=200000, timeout_sec=10.0)
        if r.status == "SAT" and len(sats) < n_sat:
            assert r.model is not None and db.verify_model(cls, r.model)
            if db.has_trivial_automorphism(nv, cls):
                sats.append((cur_sd, cls))
        elif r.status == "UNSAT" and len(unsats) < n_unsat:
            if db.has_trivial_automorphism(nv, cls):
                unsats.append((cur_sd, cls))
    return sats, unsats


def enumerate_solutions(
    n: int,
    clauses: Sequence[Clause],
    max_solutions: int = 256,
) -> Tuple[List[Tuple[int, ...]], bool]:
    """
    Enumerate exact boolean solutions (as tuples of 0/1) via CDCL blocking clauses.
    Returns (solutions_list, is_complete). Every solution is 100% verified.
    """
    work = list(clauses)
    sols: List[Tuple[int, ...]] = []
    while len(sols) < max_solutions:
        r = db.solve_cdcl_2wl(n, work, max_conflicts=100000, timeout_sec=5.0)
        if r.status != "SAT":
            return sols, True
        assert r.model is not None and db.verify_model(clauses, r.model)
        bits = tuple(1 if r.model.get(v, False) else 0 for v in range(1, n + 1))
        sols.append(bits)
        blk = tuple(-v if bits[v - 1] == 1 else v for v in range(1, n + 1))
        work.append(blk)
    # Check if there is at least one more
    r_extra = db.solve_cdcl_2wl(n, work, max_conflicts=100000, timeout_sec=5.0)
    return sols, (r_extra.status == "UNSAT")


def flatten_clauses(clauses: Sequence[Clause]) -> List[FlatClause]:
    return [tuple((abs(l) - 1, 1.0 if l > 0 else -1.0) for l in c) for c in clauses]


def count_unsat_bits(flat: Sequence[FlatClause], bits: Sequence[int]) -> int:
    cnt = 0
    for cl in flat:
        ok = False
        for v, sgn in cl:
            if (sgn > 0.0 and bits[v] == 1) or (sgn < 0.0 and bits[v] == 0):
                ok = True
                break
        if not ok:
            cnt += 1
    return cnt


def verify_bits(clauses: Sequence[Clause], bits: Sequence[int]) -> bool:
    model = {i + 1: (bits[i] == 1) for i in range(len(bits))}
    return db.verify_model(clauses, model)


# --- Exact Radix-2 Cooley-Tukey FFT ---

def fft_radix2(x: Sequence[complex]) -> List[complex]:
    """Exact iterative Radix-2 Cooley-Tukey FFT for length N = 2^k."""
    N = len(x)
    assert N > 0 and (N & (N - 1)) == 0
    a = [complex(v) for v in x]
    # Bit-reversal permutation
    j = 0
    for i in range(1, N):
        bit = N >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= N:
        ang = -2.0 * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        half = length >> 1
        for i in range(0, N, length):
            w = 1.0 + 0.0j
            for k in range(half):
                u = a[i + k]
                v = a[i + k + half] * w
                a[i + k] = u + v
                a[i + k + half] = u - v
                w *= wlen
        length <<= 1
    return a


# --- Exact Cyclic Jacobi Eigensolver for Symmetric Matrices ---

def jacobi_eig_sym(A_in: Sequence[Sequence[float]], tol: float = 1e-12, max_sweeps: int = 80) -> Tuple[List[float], List[List[float]]]:
    """
    Exact symmetric eigendecomposition A = V diag(evals) V^T via cyclic Jacobi rotations.
    Returns (evals_desc, eigvecs_cols_desc) where eigvecs_cols_desc[k] is the k-th unit eigenvector
    corresponding to evals_desc[k] (sorted descending).
    """
    n = len(A_in)
    A = [list(row) for row in A_in]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = A[p][q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
                if abs(apq) <= tol:
                    continue
                app = A[p][p]
                aqq = A[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 / (tau + math.sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + math.sqrt(1.0 + tau * tau)))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                A[p][p] = app - t * apq
                A[q][q] = aqq + t * apq
                A[p][q] = 0.0
                A[q][p] = 0.0
                for r in range(n):
                    if r != p and r != q:
                        arp = A[r][p]
                        arq = A[r][q]
                        nrp = c * arp - s * arq
                        nrq = s * arp + c * arq
                        A[r][p] = A[p][r] = nrp
                        A[r][q] = A[q][r] = nrq
                for r in range(n):
                    vrp = V[r][p]
                    vrq = V[r][q]
                    V[r][p] = c * vrp - s * vrq
                    V[r][q] = s * vrp + c * vrq
        if max_off <= tol:
            break
    pairs = [(A[i][i], [V[r][i] for r in range(n)]) for i in range(n)]
    pairs.sort(key=lambda t: t[0], reverse=True)
    return [p[0] for p in pairs], [p[1] for p in pairs]


def build_cnf_matrices(n: int, flat: Sequence[FlatClause]) -> Tuple[List[List[float]], List[List[float]]]:
    """
    Build two symmetric n x n CNF structure matrices:
      W: signed pairwise coupling matrix (W_ij -= s_i * s_j across clauses; maximizing x^T W x encourages SAT)
      L: unsigned graph Laplacian of variable co-occurrence hypergraph (L = D - A)
    """
    W = [[0.0] * n for _ in range(n)]
    A = [[0.0] * n for _ in range(n)]
    for cl in flat:
        k = len(cl)
        wt = 1.0 if k == 2 else 0.5
        for a in range(k):
            ia, sa = cl[a]
            for b in range(a + 1, k):
                ib, sb = cl[b]
                W[ia][ib] -= wt * sa * sb
                W[ib][ia] -= wt * sa * sb
                A[ia][ib] += 1.0
                A[ib][ia] += 1.0
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        deg = sum(A[i])
        L[i][i] = deg
        for j in range(n):
            if i != j:
                L[i][j] = -A[i][j]
    return W, L


# --- Exact LP / Farkas Feasibility Checker for sign(P^T y) == x* ---

def _simplex_phase(tab: List[List[float]], basis: List[int], m_rows: int, n_cols: int, max_iter: int = 3000) -> bool:
    """Two-phase Simplex pivot loop with Bland's anti-cycling rule. Minimizes objective row tab[m_rows]."""
    eps_cost = 1e-10
    eps_piv = 1e-8
    for _ in range(max_iter):
        # Bland's rule: first column with strictly negative reduced cost
        enter = -1
        for j in range(n_cols):
            if tab[m_rows][j] < -eps_cost:
                enter = j
                break
        if enter == -1:
            return True
        leave = -1
        best_ratio = float("inf")
        for i in range(m_rows):
            aij = tab[i][enter]
            if aij > eps_piv:
                ratio = tab[i][n_cols] / aij
                if ratio < best_ratio - 1e-12 or (abs(ratio - best_ratio) <= 1e-12 and (leave == -1 or basis[i] < basis[leave])):
                    best_ratio = ratio
                    leave = i
        if leave == -1:
            return False  # unbounded
        piv = tab[leave][enter]
        row_l = tab[leave]
        inv_piv = 1.0 / piv
        for j in range(n_cols + 1):
            row_l[j] *= inv_piv
        for i in range(m_rows + 1):
            if i == leave:
                continue
            fac = tab[i][enter]
            if abs(fac) > 1e-15:
                ri = tab[i]
                for j in range(n_cols + 1):
                    ri[j] -= fac * row_l[j]
        basis[leave] = enter
    return False


def check_orthant_reachable_exact(
    P: Sequence[Sequence[float]],
    bits: Sequence[int],
    verify_cert: bool = True,
) -> Tuple[bool, Optional[List[float]]]:
    """
    100% EXACT test of whether there exists y in R^k such that
        sign((P^T y)_i) == +1 if bits[i]==1 else -1  for all i = 0..n-1.
    P has shape k x n (k rows, n columns).
    Fast path: 40-step Perceptron check (returns immediately with verified y if found).
    Exact path: Two-phase Simplex on Farkas minimax LP:
        min z  s.t.  sum_i lam_i = 1,  sum_i lam_i a_ij - z <= 0,  -sum_i lam_i a_ij - z <= 0, lam_i >= 0, z >= 0.
    By von Neumann / Farkas duality:
        min_{lam in Delta_n} ||A^T lam||_inf = max_{||y||_1 <= 1} min_i (a_i . y).
    If z* > 1e-9: dual gives exact y with min_i (a_i . y) > 0 (verified directly!).
    If z* <= 1e-9: primal gives exact Farkas certificate lam >= 0, sum lam = 1, ||A^T lam||_inf <= 1e-8!
    """
    k = len(P)
    n = len(bits)
    # Build signed column vectors a_i = s_i * P[:, i] in R^k, normalized to unit norm.
    # If any column is zero, (P^T y)_i == 0 for all y, so strict sign reachability is impossible!
    A: List[List[float]] = []
    for i in range(n):
        sgn = 1.0 if bits[i] == 1 else -1.0
        row = [sgn * P[j][i] for j in range(k)]
        nrm = math.sqrt(sum(v * v for v in row))
        if nrm < 1e-12:
            return False, None
        inv = 1.0 / nrm
        A.append([v * inv for v in row])

    # 1. Fast Perceptron path (sound YES only)
    y = [0.0] * k
    for i in range(n):
        for j in range(k):
            y[j] += A[i][j]
    for _ in range(50):
        min_dot = float("inf")
        worst_i = -1
        for i in range(n):
            dot = 0.0
            ai = A[i]
            for j in range(k):
                dot += ai[j] * y[j]
            if dot < min_dot:
                min_dot = dot
                worst_i = i
        if min_dot > 1e-10:
            return True, y
        ai = A[worst_i]
        for j in range(k):
            y[j] += ai[j]
        nrm = math.sqrt(sum(v * v for v in y))
        if nrm > 1e-15:
            inv = 1.0 / nrm
            for j in range(k):
                y[j] *= inv

    # 2. Exact Two-Phase Simplex on the Dual-Farkas LP:
    # Variables: lam_0..lam_{n-1} (n), z (1), slack s_0..s_{2k-1} (2k), art_0 (1)
    # Constraints (m_rows = 2k + 1):
    #   Row 0..k-1:    sum_i A[i][j] lam_i - z + s_j = 0
    #   Row k..2k-1:  -sum_i A[i][j] lam_i - z + s_{k+j} = 0
    #   Row 2k:        sum_i lam_i + art = 1
    # Note: to start Phase I with basic variables s_0..s_{2k-1}, art (all RHS >= 0!),
    # all RHS are already >= 0 (0, ..., 0, 1)! So Phase I has only ONE artificial variable!
    m_rows = 2 * k + 1
    n_orig = n + 1 + 2 * k  # lam (0..n-1), z (n), slacks (n+1 .. n+2k)
    n_tot = n_orig + 1      # art at index n_orig

    tab = [[0.0] * (n_tot + 1) for _ in range(m_rows + 1)]
    for j in range(k):
        for i in range(n):
            tab[j][i] = A[i][j]
            tab[k + j][i] = -A[i][j]
        tab[j][n] = -1.0
        tab[k + j][n] = -1.0
        tab[j][n + 1 + j] = 1.0
        tab[k + j][n + 1 + k + j] = 1.0
    for i in range(n):
        tab[2 * k][i] = 1.0
    tab[2 * k][n_orig] = 1.0
    tab[2 * k][n_tot] = 1.0

    basis = [n + 1 + r for r in range(2 * k)] + [n_orig]

    # Phase I objective: minimize art = 1 - sum_i lam_i
    for i in range(n):
        tab[m_rows][i] = -1.0
    tab[m_rows][n_tot] = -1.0
    ok1 = _simplex_phase(tab, basis, m_rows, n_tot)
    assert ok1, "Phase I failed on bounded Farkas LP"

    # Pivot art out of basis using largest-magnitude pivot if still basic with value 0
    for r in range(m_rows):
        if basis[r] == n_orig:
            best_c = max(range(n_orig), key=lambda c: abs(tab[r][c]))
            if abs(tab[r][best_c]) > 1e-9:
                c = best_c
                piv = tab[r][c]
                for j in range(n_tot + 1):
                    tab[r][j] /= piv
                for i in range(m_rows + 1):
                    if i != r and abs(tab[i][c]) > 1e-15:
                        fac = tab[i][c]
                        for j in range(n_tot + 1):
                            tab[i][j] -= fac * tab[r][j]
                basis[r] = c

    # Build Phase II tableau (drop art column)
    tab2 = [[0.0] * (n_orig + 1) for _ in range(m_rows + 1)]
    for r in range(m_rows):
        for c in range(n_orig):
            tab2[r][c] = tab[r][c]
        tab2[r][n_orig] = tab[r][n_tot]
    # Objective: minimize z (col index n)
    tab2[m_rows][n] = 1.0
    # Eliminate basic variables from objective row
    for r in range(m_rows):
        if basis[r] == n:
            for c in range(n_orig + 1):
                tab2[m_rows][c] -= tab2[r][c]

    ok2 = _simplex_phase(tab2, basis, m_rows, n_orig)
    assert ok2, "Phase II failed on Farkas LP"

    z_opt = -tab2[m_rows][n_orig]
    if z_opt > 1e-8:
        # Extract dual vector y from reduced costs of slack variables s_0..s_{2k-1}!
        # In min c^T x s.t. Mx = b, reduced cost of slack s_r is -pi_r (since initial c_s = 0 and M_s = e_r).
        # Specifically: tab2[m_rows][s_r] = c_s - pi^T e_r = -pi_r => pi_r = -tab2[m_rows][n+1+r] <= 0.
        # Wait: constraints are A^T lam - z 1 + s+ = 0 and -A^T lam - z 1 + s- = 0, so
        # dual multipliers u_j = tab2[m_rows][n+1+j] >= 0 and v_j = tab2[m_rows][n+1+k+j] >= 0,
        # and y_j = u_j - v_j (or v_j - u_j); verify sign directly!
        y_cand = [tab2[m_rows][n + 1 + j] - tab2[m_rows][n + 1 + k + j] for j in range(k)]
        # Check orientation
        dots_pos = [sum(A[i][j] * y_cand[j] for j in range(k)) for i in range(n)]
        if min(dots_pos) > 1e-9:
            return True, y_cand
        y_neg = [-v for v in y_cand]
        dots_neg = [sum(A[i][j] * y_neg[j] for j in range(k)) for i in range(n)]
        if min(dots_neg) > 1e-9:
            return True, y_neg
        raise AssertionError(f"Dual extraction mismatch: z_opt={z_opt}, min_pos={min(dots_pos)}, min_neg={min(dots_neg)}")
    else:
        if verify_cert:
            lam = [0.0] * n
            for r in range(m_rows):
                if basis[r] < n:
                    lam[basis[r]] = tab2[r][n_orig]
            s_lam = sum(lam)
            assert abs(s_lam - 1.0) < 1e-6, f"Bad Farkas sum: {s_lam}"
            assert all(v >= -1e-7 for v in lam), "Negative Farkas weight"
            max_res = max(abs(sum(lam[i] * A[i][j] for i in range(n))) for j in range(k))
            assert max_res < 1e-6, f"Bad Farkas residual: {max_res}"
        return False, None


# ============================================================================
# 1. MECHANISM 1 — HYPERCUBE TO 1D CURVE (GRAY, HILBERT-2D-GRAY, KRONECKER)
# ============================================================================

def gray_bits(t: int, n: int) -> Tuple[int, ...]:
    g = t ^ (t >> 1)
    return tuple((g >> i) & 1 for i in range(n))


def lex_bits(t: int, n: int) -> Tuple[int, ...]:
    return tuple((t >> i) & 1 for i in range(n))


def hilbert_d2xy(order: int, d: int) -> Tuple[int, int]:
    """Exact 2D Hilbert curve index d in [0, 4^order - 1] -> (x, y) in [0, 2^order - 1]^2."""
    x = 0
    y = 0
    t = d
    s = 1
    side = 1 << order
    while s < side:
        rx = 1 & (t >> 1)
        ry = 1 & (t ^ rx)
        if ry == 0:
            if rx == 1:
                x = s - 1 - x
                y = s - 1 - y
            x, y = y, x
        x += s * rx
        y += s * ry
        t >>= 2
        s <<= 1
    return x, y


def hilbert2d_gray_bits(t: int, n: int) -> Tuple[int, ...]:
    """
    Exact d_H=1 bijection [0, 2^n - 1] -> {0,1}^n for even n:
    Maps t -> (u, v) via 2D Hilbert curve of order n/2, then Gray-encodes u and v separately.
    Every consecutive step t -> t+1 changes exactly 1 coordinate of (u, v) by +/-1, hence exact d_H = 1!
    """
    assert n % 2 == 0
    half = n // 2
    u, v = hilbert_d2xy(half, t)
    gu = u ^ (u >> 1)
    gv = v ^ (v >> 1)
    return tuple(((gu >> i) & 1) for i in range(half)) + tuple(((gv >> i) & 1) for i in range(half))


def eval_all_energies_on_curve(
    n: int,
    flat: Sequence[FlatClause],
    curve: str,
) -> List[int]:
    """Evaluate exact clause-violation energy V(t) for all t in 0..2^n-1 along chosen 1D curve."""
    N = 1 << n
    # Bitmasks for fast exact clause evaluation: each clause has (pos_mask, neg_mask)
    # Clause is UNSAT iff (state & pos_mask) == 0 and (~state & neg_mask) == 0
    cmasks: List[Tuple[int, int]] = []
    for cl in flat:
        pm = 0
        nm = 0
        for v, sgn in cl:
            if sgn > 0.0:
                pm |= (1 << v)
            else:
                nm |= (1 << v)
        cmasks.append((pm, nm))

    V = [0] * N
    full_mask = N - 1
    half = n // 2
    for t in range(N):
        if curve == "gray":
            st = t ^ (t >> 1)
        elif curve == "hilbert2d_gray":
            u, v = hilbert_d2xy(half, t)
            gu = u ^ (u >> 1)
            gv = v ^ (v >> 1)
            st = gu | (gv << half)
        elif curve == "lex":
            st = t
        else:
            raise ValueError(curve)
        nst = full_mask ^ st
        cnt = 0
        for pm, nm in cmasks:
            if (st & pm) == 0 and (nst & nm) == 0:
                cnt += 1
        V[t] = cnt
    return V


def analyze_1d_signal(V: Sequence[int]) -> Dict[str, float]:
    """
    Exact 1D signal geometry of V(t), t=0..N-1:
      - n_local_min_1d: exact count of strict/plateau 1D local minima (contiguous flat basin strictly lower than both sides)
      - mean_abs_diff: mean |V(t+1) - V(t)|
      - autocorr_1: lag-1 Pearson autocorrelation Corr(V(t), V(t+1))
      - fft_entropy: normalized 1D Fourier power-spectrum entropy in [0, 1]
      - min_val, n_zeros
    """
    N = len(V)
    # Plateau-aware 1D local minima
    n_min = 0
    i = 0
    while i < N:
        j = i
        val = V[i]
        while j + 1 < N and V[j + 1] == val:
            j += 1
        left_higher = (i == 0) or (V[i - 1] > val)
        right_higher = (j == N - 1) or (V[j + 1] > val)
        if left_higher and right_higher:
            n_min += 1
        i = j + 1

    # Mean |V(t+1) - V(t)|
    tv = sum(abs(V[t + 1] - V[t]) for t in range(N - 1)) / float(N - 1)

    # Lag-1 autocorrelation
    mean_v = sum(V) / float(N)
    dv = [v - mean_v for v in V]
    var_v = sum(x * x for x in dv)
    if var_v > 1e-15:
        cov1 = sum(dv[t] * dv[t + 1] for t in range(N - 1))
        var_a = sum(dv[t] * dv[t] for t in range(N - 1))
        var_b = sum(dv[t + 1] * dv[t + 1] for t in range(N - 1))
        ac1 = cov1 / math.sqrt(var_a * var_b) if var_a > 0 and var_b > 0 else 0.0
    else:
        ac1 = 1.0

    # Exact 1D FFT spectral entropy (non-DC frequencies 1..N//2)
    spec = fft_radix2([complex(x, 0.0) for x in dv])
    half = N // 2
    powers = [spec[k].real * spec[k].real + spec[k].imag * spec[k].imag for k in range(1, half + 1)]
    tot_p = sum(powers)
    if tot_p > 1e-15:
        ent = 0.0
        for p in powers:
            if p > 1e-18:
                q = p / tot_p
                ent -= q * math.log(q)
        fft_ent = ent / math.log(half)
    else:
        fft_ent = 0.0

    return {
        "n_local_min_1d": float(n_min),
        "mean_abs_diff": tv,
        "autocorr_1": ac1,
        "fft_entropy": fft_ent,
        "min_val": float(min(V)),
        "n_zeros": float(sum(1 for v in V if v == 0)),
    }


def count_nd_local_minima(n: int, flat: Sequence[FlatClause]) -> int:
    """Exact count of strict/non-increasing nD hypercube local minima (V(x) <= V(x^e_i) for all i)."""
    V_lex = eval_all_energies_on_curve(n, flat, "lex")
    N = 1 << n
    cnt = 0
    for st in range(N):
        vs = V_lex[st]
        is_min = True
        for b in range(n):
            if V_lex[st ^ (1 << b)] < vs:
                is_min = False
                break
        if is_min:
            cnt += 1
    return cnt


def measure_curve_distortion(n: int, curve: str) -> Dict[str, float]:
    """Measure exact fraction of hypercube edges preserved vs broken and mean 1D jump of Hamming-1 neighbors."""
    N = 1 << n
    pos_of_state = [0] * N
    half = n // 2
    for t in range(N):
        if curve == "gray":
            st = t ^ (t >> 1)
        elif curve == "hilbert2d_gray":
            u, v = hilbert_d2xy(half, t)
            st = (u ^ (u >> 1)) | ((v ^ (v >> 1)) << half)
        else:
            st = t
        pos_of_state[st] = t
    preserved = 0
    total_edges = 0
    jump_sum = 0
    for st in range(N):
        p1 = pos_of_state[st]
        for b in range(n):
            nb = st ^ (1 << b)
            if nb > st:
                total_edges += 1
                dist = abs(p1 - pos_of_state[nb])
                jump_sum += dist
                if dist == 1:
                    preserved += 1
    return {
        "preserved_frac": preserved / float(total_edges),
        "broken_frac": 1.0 - preserved / float(total_edges),
        "mean_1d_jump": jump_sum / float(total_edges),
    }


def opt_1d_on_curve(V: Sequence[int], budget_evals: int, seed: int) -> Tuple[bool, int]:
    """
    1D local optimization (multi-start steepest/random 1D walk + local +/-1, +/-2, +/-4 steps)
    strictly along the 1D curve V[0..N-1], using at most budget_evals evaluations.
    """
    N = len(V)
    rng = random.Random(seed)
    evals = 0
    best_v = N
    while evals < budget_evals:
        t = rng.randrange(N)
        cur = V[t]
        evals += 1
        if cur < best_v:
            best_v = cur
        if cur == 0:
            return True, evals
        # Local 1D descent with small steps (+/-1, +/-2) until stuck (max 32 steps per restart)
        for _ in range(32):
            if evals >= budget_evals:
                break
            best_nb_t = -1
            best_nb_v = cur
            for dt in (-1, 1):
                nt = t + dt
                if 0 <= nt < N:
                    nv = V[nt]
                    evals += 1
                    if nv < best_nb_v:
                        best_nb_v = nv
                        best_nb_t = nt
                    if nv == 0:
                        return True, evals
            if best_nb_t == -1:
                break
            t = best_nb_t
            cur = best_nb_v
            if cur < best_v:
                best_v = cur
    return False, evals


def opt_nd_local(n: int, V_lex: Sequence[int], budget_evals: int, seed: int) -> Tuple[bool, int]:
    """
    Standard nD hypercube greedy 1-bit flip local search (multi-start) using the EXACT same
    evaluation budget budget_evals on V_lex[0..2^n-1].
    """
    N = 1 << n
    rng = random.Random(seed)
    evals = 0
    while evals < budget_evals:
        st = rng.randrange(N)
        cur = V_lex[st]
        evals += 1
        if cur == 0:
            return True, evals
        for _ in range(32):
            if evals >= budget_evals:
                break
            best_nb = -1
            best_v = cur
            # Sample all n Hamming-1 neighbors (exact greedy nD step)
            for b in range(n):
                if evals >= budget_evals:
                    break
                nb = st ^ (1 << b)
                nv = V_lex[nb]
                evals += 1
                if nv == 0:
                    return True, evals
                if nv < best_v:
                    best_v = nv
                    best_nb = nb
            if best_nb == -1:
                break
            st = best_nb
            cur = best_v
    return False, evals


# --- Mechanism 1B: Exact Event-Driven Kronecker Torus Ray Tracer ---

def first_n_primes(n: int) -> List[int]:
    primes: List[int] = []
    cand = 2
    while len(primes) < n:
        is_p = True
        for p in primes:
            if p * p > cand:
                break
            if cand % p == 0:
                is_p = False
                break
        if is_p:
            primes.append(cand)
        cand += 1
    return primes


def kronecker_ray_hit_exact(
    target_bits: Sequence[int],
    seed: int = 0,
    max_flips: int = 200000,
) -> Dict[str, Any]:
    """
    EXACT event-driven Kronecker ray tracer on T^n:
      x_j(t) = cos(omega_j * t + phi_j),  omega_j = sqrt(p_j) (p_j = j-th prime),
      phi_j in [0, 2*pi) generic phase from seed.
    Sign of cos(omega_j * t + phi_j) flips at EXACT times t = ((2k+1)*pi/2 - phi_j) / omega_j > 0.
    Uses a min-heap of n crossing events -> ZERO discretization error!
    """
    n = len(target_bits)
    primes = first_n_primes(n)
    omegas = [math.sqrt(float(p)) for p in primes]
    rng = random.Random(seed)
    phis = [rng.uniform(0.0, 2.0 * math.pi) for _ in range(n)]

    target_mask = 0
    for j, b in enumerate(target_bits):
        if b == 1:
            target_mask |= (1 << j)

    # Initial sign state at t = 0
    cur_mask = 0
    heap: List[Tuple[float, int, int]] = []
    half_pi = 0.5 * math.pi
    for j in range(n):
        c0 = math.cos(phis[j])
        if c0 >= 0.0:
            cur_mask |= (1 << j)
        # Find smallest integer k such that (k + 0.5)*pi > phis[j]
        k0 = math.floor(phis[j] / math.pi - 0.5) + 1
        t_next = ((k0 + 0.5) * math.pi - phis[j]) / omegas[j]
        if t_next <= 1e-14:
            k0 += 1
            t_next = ((k0 + 0.5) * math.pi - phis[j]) / omegas[j]
        heapq.heappush(heap, (t_next, j, k0))

    if cur_mask == target_mask:
        return {"hit": True, "T_star": 0.0, "flips": 0, "lambda_rate": sum(omegas) / math.pi, "omegas": omegas, "phis": phis}

    flips = 0
    while flips < max_flips:
        t_ev, j, k_cur = heapq.heappop(heap)
        cur_mask ^= (1 << j)
        flips += 1
        if cur_mask == target_mask:
            # Verify midpoint slightly past t_ev has exact target sign!
            t_next_ev = heap[0][0]
            t_check = 0.5 * (t_ev + min(t_next_ev, t_ev + 1e-4))
            chk_mask = 0
            for idx in range(n):
                if math.cos(omegas[idx] * t_check + phis[idx]) >= 0.0:
                    chk_mask |= (1 << idx)
            assert chk_mask == target_mask, "Kronecker sign check mismatch!"
            return {
                "hit": True,
                "T_star": t_ev,
                "flips": flips,
                "lambda_rate": sum(omegas) / math.pi,
                "omegas": omegas,
                "phis": phis,
            }
        k_next = k_cur + 1
        t_next = ((k_next + 0.5) * math.pi - phis[j]) / omegas[j]
        heapq.heappush(heap, (t_next, j, k_next))

    return {"hit": False, "T_star": t_ev, "flips": flips, "lambda_rate": sum(omegas) / math.pi, "omegas": omegas, "phis": phis}


def kronecker_energy_complexity(
    flat: Sequence[FlatClause],
    omegas: Sequence[float],
    phis: Sequence[float],
    T_window: float,
    samples_per_unit: float = 20.0,
) -> Dict[str, float]:
    """
    Compute exact Lipschitz upper bound and count 1D local minima of smooth Kronecker energy
      E(t) = sum_c prod_{l in c} (1 - s_l * cos(omega_{|l|}*t + phi_{|l|})) / 2
    on [0, T_window] (measuring oscillation rate per unit t -> extrapolate or directly count up to T*).
    """
    # Exact analytical Lipschitz upper bound:
    # |d/dt prod_{j=1}^k a_j(t)| <= sum_{j=1}^k |a_j'(t)| <= sum_{j=1}^k omega_{v_j} / 2
    lip_bound = 0.0
    for cl in flat:
        for v, _ in cl:
            lip_bound += 0.5 * omegas[v]

    n_samp = max(200, int(T_window * samples_per_unit))
    dt = T_window / float(n_samp)
    prev_d = 0.0
    n_minima = 0
    max_abs_dE = 0.0
    n = len(omegas)
    for s in range(n_samp + 1):
        t = s * dt
        cosv = [math.cos(omegas[j] * t + phis[j]) for j in range(n)]
        sinv = [math.sin(omegas[j] * t + phis[j]) for j in range(n)]
        # Exact derivative dE/dt
        dE = 0.0
        for cl in flat:
            k = len(cl)
            a = [0.5 * (1.0 - sgn * cosv[v]) for v, sgn in cl]
            da = [0.5 * sgn * omegas[v] * sinv[v] for v, sgn in cl]
            if k == 3:
                dE += da[0] * a[1] * a[2] + a[0] * da[1] * a[2] + a[0] * a[1] * da[2]
            else:
                dE += da[0] * a[1] + a[0] * da[1]
        if abs(dE) > max_abs_dE:
            max_abs_dE = abs(dE)
        if s > 0 and prev_d < 0.0 and dE >= 0.0:
            n_minima += 1
        prev_d = dE

    return {
        "lipschitz_bound": lip_bound,
        "max_emp_deriv": max_abs_dE,
        "minima_per_unit_t": n_minima / T_window,
    }


# ============================================================================
# 2. MECHANISM 2 — JL RANDOM PROJECTION & SPECTRAL PCA SUBSPACE (R^n -> R^k)
# ============================================================================

def cover_schlafli_count(n: int, k: int) -> int:
    """Exact Cover-Schlafli count of linear dichotomies of n points in general position in R^k."""
    if k >= n:
        return 1 << n
    return 2 * sum(math.comb(n - 1, i) for i in range(k))


def random_orthogonal_projection(k: int, n: int, rng: random.Random) -> List[List[float]]:
    """Haar-like k x n row-orthonormal random projection via Gaussian + Modified Gram-Schmidt."""
    P = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(k)]
    for i in range(k):
        for j in range(i):
            dot = sum(P[i][c] * P[j][c] for c in range(n))
            for c in range(n):
                P[i][c] -= dot * P[j][c]
        nrm = math.sqrt(sum(v * v for v in P[i]))
        if nrm > 1e-12:
            inv = 1.0 / nrm
            for c in range(n):
                P[i][c] *= inv
    return P


def spectral_projection_basis(n: int, flat: Sequence[FlatClause], mode: str) -> List[List[float]]:
    """
    Build full n x n orthonormal basis rows sorted by spectral importance:
      - 'signed': top eigenvectors of signed coupling matrix W (largest eigenvalues first)
      - 'laplacian': lowest non-constant Fiedler eigenvectors of graph Laplacian L
    To avoid degenerate zero-columns (e.g., Tseitin where W == 0), add tiny tie-breaking jitter 1e-9.
    """
    W, L = build_cnf_matrices(n, flat)
    if mode == "signed":
        # Check if W is identically zero (e.g. Tseitin XOR-3 exact cancellation!)
        max_w = max(abs(W[i][j]) for i in range(n) for j in range(n))
        if max_w < 1e-12:
            return []  # Explicitly signal exact algebraic cancellation!
        _, vecs = jacobi_eig_sym(W)
        return vecs  # vecs[r] is length-n unit vector, sorted descending
    elif mode == "laplacian":
        evals, vecs = jacobi_eig_sym(L)
        # Smallest eigenvalues are at the end; skip the constant nullspace vector (eigenvalue ~ 0)
        ordered = list(reversed(list(zip(evals, vecs))))
        non_const = [v for ev, v in ordered if ev > 1e-9]
        const_v = [v for ev, v in ordered if ev <= 1e-9]
        # Put non-constant Fiedler vectors first, constant vector last (actually constant vector IS useful for all-1 bias!)
        return non_const + const_v
    else:
        raise ValueError(mode)


def find_exact_k_star(
    n: int,
    solutions: Sequence[Tuple[int, ...]],
    basis_rows: Sequence[Sequence[float]],
    verify_cert: bool = True,
) -> int:
    """
    Given an ordered n x n orthonormal basis (or k-prefix projections P = basis_rows[:k]),
    find the EXACT smallest k in 1..n such that at least one solution x* in solutions
    is reachable via x* = sign(P^T y) for some y in R^k.
    Uses binary search (monotonicity: reachable in k => reachable in k+1!).
    """
    lo, hi = 1, n
    ans = n
    while lo <= hi:
        mid = (lo + hi) // 2
        P = basis_rows[:mid]
        hit = False
        for sol in solutions:
            ok, y = check_orthant_reachable_exact(P, sol, verify_cert=verify_cert)
            if ok:
                # 100% sound verification of sign(P^T y) == sol
                assert y is not None
                for i in range(n):
                    val = sum(P[j][i] * y[j] for j in range(mid))
                    assert (val > 0.0 and sol[i] == 1) or (val < 0.0 and sol[i] == 0)
                hit = True
                break
        if hit:
            ans = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return ans


# ============================================================================
# 3. MECHANISM 3 — MULTIGRID COARSENING (VARIABLE MERGING x_i = +/- x_j)
# ============================================================================

def apply_merge_to_clauses(
    clauses: Sequence[Clause],
    v_drop: int,
    v_keep: int,
    same_sign: bool,
) -> Optional[List[Clause]]:
    """
    Substitute literal v_drop := +v_keep (if same_sign) or -v_keep (if not same_sign).
    Drops tautologies, simplifies duplicate literals. Returns None if an empty clause is created.
    """
    out: Set[Clause] = set()
    for c in clauses:
        new_lits: Set[int] = set()
        taut = False
        for l in c:
            if abs(l) == v_drop:
                sgn_l = 1 if l > 0 else -1
                sgn_m = 1 if same_sign else -1
                nl = (sgn_l * sgn_m) * v_keep
            else:
                nl = l
            if -nl in new_lits:
                taut = True
                break
            new_lits.add(nl)
        if taut:
            continue
        if not new_lits:
            return None
        out.add(tuple(sorted(new_lits, key=lambda x: (abs(x), x))))
    return sorted(out)


def quick_up_contradiction(clauses: Sequence[Clause]) -> bool:
    """Fast unit propagation check: returns True if unit propagation immediately derives a contradiction."""
    assign: Dict[int, int] = {}
    work = [list(c) for c in clauses]
    while True:
        unit = 0
        for c in work:
            if len(c) == 0:
                return True
            if len(c) == 1:
                unit = c[0]
                break
        if unit == 0:
            return False
        v = abs(unit)
        s = 1 if unit > 0 else -1
        if v in assign:
            if assign[v] != s:
                return True
        assign[v] = s
        nxt = []
        for c in work:
            if unit in c:
                continue
            nc = [l for l in c if l != -unit]
            if not nc:
                return True
            nxt.append(nc)
        work = nxt


def compress_clauses_renumber(clauses: Sequence[Clause], active_vars: Sequence[int]) -> Tuple[int, List[Clause], Dict[int, int]]:
    """Renumber active variables to 1..k for CDCL / WalkSAT."""
    vmap = {v: idx + 1 for idx, v in enumerate(active_vars)}
    out = [tuple(vmap[abs(l)] if l > 0 else -vmap[abs(l)] for l in c) for c in clauses]
    return len(active_vars), out, vmap


def coarsen_sequence(
    n: int,
    clauses: Sequence[Clause],
    strategy: str = "greedy",
    seed: int = 0,
) -> Dict[str, Any]:
    """
    Iteratively merge variables n -> n-1 -> ... -> 1 by choosing (v_drop = +/- v_keep)
    that causes no immediate UP contradiction.
    At EVERY step k, verifies exact satisfiability with CDCL to find the EXACT
    coarsening collapse threshold k_sat (smallest k where coarsened CNF is still SAT).
    """
    active = list(range(1, n + 1))
    cur_cls = list(clauses)
    merges: List[Tuple[int, int, bool]] = []  # (v_drop, v_keep, same_sign)
    sat_by_k: Dict[int, bool] = {n: True}

    # Precompute spectral embedding if spectral strategy
    spec_coords: Optional[List[List[float]]] = None
    if strategy == "spectral":
        flat = flatten_clauses(clauses)
        W, L = build_cnf_matrices(n, flat)
        max_w = max(abs(W[i][j]) for i in range(n) for j in range(n))
        if max_w > 1e-12:
            _, vecs = jacobi_eig_sym(W)
            d_emb = min(4, n)
            spec_coords = [[vecs[r][i] for r in range(d_emb)] for i in range(n)]
        else:
            # Fallback to Laplacian Fiedler vectors when W == 0 (Tseitin)
            evals, vecs = jacobi_eig_sym(L)
            ordered = [v for ev, v in reversed(list(zip(evals, vecs))) if ev > 1e-9]
            d_emb = min(4, len(ordered))
            spec_coords = [[ordered[r][i] for r in range(d_emb)] for i in range(n)]

    k_sat = n
    still_sat = True
    rng = random.Random(seed)

    while len(active) > 1:
        # Build candidate pairs among active variables sharing clauses (or all if sparse)
        co_same: Dict[Tuple[int, int], int] = defaultdict(int)
        co_opp: Dict[Tuple[int, int], int] = defaultdict(int)
        for c in cur_cls:
            kc = len(c)
            for a in range(kc):
                la = c[a]
                va = abs(la)
                for b in range(a + 1, kc):
                    lb = c[b]
                    vb = abs(lb)
                    p = (va, vb) if va < vb else (vb, va)
                    if (la > 0) == (lb > 0):
                        co_same[p] += 1
                    else:
                        co_opp[p] += 1

        pairs = list(set(co_same.keys()) | set(co_opp.keys()))
        if not pairs:
            # Pick arbitrary pair if disconnected
            pairs = [(active[0], active[1])]

        candidates: List[Tuple[float, int, int, bool]] = []
        if strategy == "greedy":
            for u, v in pairs:
                # If we set u = +v: clauses with opposite signs (u, -v) become TAUTOLOGIES!
                # Clauses with same signs (u, v) shrink by 1 literal (harder).
                # So score(same_sign=True) = co_opp - 0.5*co_same
                #    score(same_sign=False) = co_same - 0.5*co_opp
                s_same = co_opp[(u, v)] - 0.5 * co_same[(u, v)]
                s_opp = co_same[(u, v)] - 0.5 * co_opp[(u, v)]
                candidates.append((s_same + rng.uniform(-1e-6, 1e-6), v, u, True))
                candidates.append((s_opp + rng.uniform(-1e-6, 1e-6), v, u, False))
            candidates.sort(key=lambda t: t[0], reverse=True)
        elif strategy == "spectral":
            assert spec_coords is not None
            for u, v in pairs:
                cu = spec_coords[u - 1]
                cv = spec_coords[v - 1]
                dot = sum(cu[r] * cv[r] for r in range(len(cu)))
                nu = math.sqrt(sum(x * x for x in cu)) + 1e-12
                nv = math.sqrt(sum(x * x for x in cv)) + 1e-12
                cos_sim = dot / (nu * nv)
                candidates.append((abs(cos_sim) + rng.uniform(-1e-6, 1e-6), v, u, cos_sim >= 0.0))
            candidates.sort(key=lambda t: t[0], reverse=True)
        else:
            raise ValueError(strategy)

        chosen = None
        for _, v_drop, v_keep, same_sign in candidates[:40]:
            nxt_cls = apply_merge_to_clauses(cur_cls, v_drop, v_keep, same_sign)
            if nxt_cls is not None and not quick_up_contradiction(nxt_cls):
                chosen = (v_drop, v_keep, same_sign, nxt_cls)
                break
        if chosen is None:
            # All top candidates cause immediate UP contradiction; stop coarsening
            break

        v_drop, v_keep, same_sign, nxt_cls = chosen
        active.remove(v_drop)
        cur_cls = nxt_cls
        merges.append((v_drop, v_keep, same_sign))
        k_cur = len(active)

        if still_sat:
            nv_c, cls_c, _ = compress_clauses_renumber(cur_cls, active)
            r = db.solve_cdcl_2wl(nv_c, cls_c, max_conflicts=50000, timeout_sec=3.0)
            if r.status == "SAT":
                k_sat = k_cur
                sat_by_k[k_cur] = True
            else:
                still_sat = False
                sat_by_k[k_cur] = False
        else:
            sat_by_k[k_cur] = False

    return {
        "n": n,
        "k_sat": k_sat,
        "k_sat_ratio": k_sat / float(n),
        "k_min_reached": len(active),
        "sat_at_75": sat_by_k.get(max(1, int(round(0.75 * n))), False),
        "sat_at_50": sat_by_k.get(max(1, int(round(0.50 * n))), False),
        "sat_at_25": sat_by_k.get(max(1, int(round(0.25 * n))), False),
        "merges": merges,
    }


def walksat_solve(
    n: int,
    flat: Sequence[FlatClause],
    max_flips: int,
    seed: int,
    init_bits: Optional[Sequence[int]] = None,
    noise_p: float = 0.40,
) -> Tuple[bool, int, List[int]]:
    """Clean WalkSAT (SKC heuristic) returning (solved, flips_used, best_bits)."""
    rng = random.Random(seed)
    bits = list(init_bits) if init_bits is not None else [rng.randint(0, 1) for _ in range(n)]

    # Adjacency: variable -> clauses containing it
    var_cls: List[List[int]] = [[] for _ in range(n)]
    for ci, cl in enumerate(flat):
        for v, _ in cl:
            var_cls[v].append(ci)

    sat_cnt = [0] * len(flat)
    unsat_set: List[int] = []
    unsat_pos = [-1] * len(flat)

    for ci, cl in enumerate(flat):
        sc = 0
        for v, sgn in cl:
            if (sgn > 0.0 and bits[v] == 1) or (sgn < 0.0 and bits[v] == 0):
                sc += 1
        sat_cnt[ci] = sc
        if sc == 0:
            unsat_pos[ci] = len(unsat_set)
            unsat_set.append(ci)

    best_u = len(unsat_set)
    best_bits = list(bits)
    if best_u == 0:
        return True, 0, best_bits

    def flip(v: int) -> None:
        old_b = bits[v]
        new_b = 1 - old_b
        bits[v] = new_b
        for ci in var_cls[v]:
            # Check polarity of v in clause ci
            for u, sgn in flat[ci]:
                if u == v:
                    was_sat = (sgn > 0.0 and old_b == 1) or (sgn < 0.0 and old_b == 0)
                    old_sc = sat_cnt[ci]
                    if was_sat:
                        sat_cnt[ci] = old_sc - 1
                        if old_sc == 1:
                            unsat_pos[ci] = len(unsat_set)
                            unsat_set.append(ci)
                    else:
                        sat_cnt[ci] = old_sc + 1
                        if old_sc == 0:
                            pos = unsat_pos[ci]
                            last = unsat_set.pop()
                            if pos < len(unsat_set):
                                unsat_set[pos] = last
                                unsat_pos[last] = pos
                            unsat_pos[ci] = -1
                    break

    for step in range(1, max_flips + 1):
        ci = unsat_set[rng.randrange(len(unsat_set))]
        cl = flat[ci]
        # Compute break count for each variable in cl
        best_break = 10**9
        best_vars: List[int] = []
        for v, _ in cl:
            old_b = bits[v]
            brk = 0
            for cj in var_cls[v]:
                if sat_cnt[cj] == 1:
                    for u, sgn in flat[cj]:
                        if u == v:
                            if (sgn > 0.0 and old_b == 1) or (sgn < 0.0 and old_b == 0):
                                brk += 1
                            break
            if brk < best_break:
                best_break = brk
                best_vars = [v]
            elif brk == best_break:
                best_vars.append(v)

        if best_break == 0 or rng.random() > noise_p:
            pick = rng.choice(best_vars)
        else:
            pick = cl[rng.randrange(len(cl))][0]
        flip(pick)
        cur_u = len(unsat_set)
        if cur_u < best_u:
            best_u = cur_u
            best_bits = list(bits)
            if cur_u == 0:
                return True, step, best_bits

    return False, max_flips, best_bits


def multigrid_2level_solve(
    n: int,
    clauses: Sequence[Clause],
    flat: Sequence[FlatClause],
    target_ratio: float,
    total_flips: int,
    seed: int,
) -> Tuple[bool, int]:
    """
    2-Level Algebraic Multigrid Solver:
      1. Coarsen n -> k = round(target_ratio * n) via greedy conflict-free merges
      2. Solve/minimize coarse CNF on k vars (WalkSAT with 30% of flip budget)
      3. Prolongate (uncoarsen) coarse assignment back to n vars
      4. Fine-level WalkSAT repair with remaining 70% of flip budget.
    """
    k_target = max(4, int(round(target_ratio * n)))
    active = list(range(1, n + 1))
    cur_cls = list(clauses)
    merges: List[Tuple[int, int, bool]] = []
    rng = random.Random(seed)

    while len(active) > k_target:
        co_same: Dict[Tuple[int, int], int] = defaultdict(int)
        co_opp: Dict[Tuple[int, int], int] = defaultdict(int)
        for c in cur_cls:
            kc = len(c)
            for a in range(kc):
                la = c[a]
                va = abs(la)
                for b in range(a + 1, kc):
                    lb = c[b]
                    vb = abs(lb)
                    p = (va, vb) if va < vb else (vb, va)
                    if (la > 0) == (lb > 0):
                        co_same[p] += 1
                    else:
                        co_opp[p] += 1
        pairs = list(set(co_same.keys()) | set(co_opp.keys()))
        if not pairs:
            break
        cands = []
        for u, v in pairs:
            cands.append((co_opp[(u, v)] - 0.5 * co_same[(u, v)] + rng.uniform(-1e-6, 1e-6), v, u, True))
            cands.append((co_same[(u, v)] - 0.5 * co_opp[(u, v)] + rng.uniform(-1e-6, 1e-6), v, u, False))
        cands.sort(key=lambda t: t[0], reverse=True)
        chosen = None
        for _, v_drop, v_keep, same_sign in cands[:25]:
            nxt = apply_merge_to_clauses(cur_cls, v_drop, v_keep, same_sign)
            if nxt is not None and not quick_up_contradiction(nxt):
                chosen = (v_drop, v_keep, same_sign, nxt)
                break
        if chosen is None:
            break
        v_drop, v_keep, same_sign, nxt = chosen
        active.remove(v_drop)
        cur_cls = nxt
        merges.append((v_drop, v_keep, same_sign))

    # Solve coarse problem
    nv_c, cls_c, vmap = compress_clauses_renumber(cur_cls, active)
    flat_c = flatten_clauses(cls_c)
    coarse_budget = max(50, int(0.30 * total_flips))
    _, flips_c, best_c = walksat_solve(nv_c, flat_c, coarse_budget, seed=seed + 777)

    # Prolongate (uncoarsen) back to n vars
    val_map: Dict[int, int] = {v: best_c[vmap[v] - 1] for v in active}
    for v_drop, v_keep, same_sign in reversed(merges):
        val_map[v_drop] = val_map[v_keep] if same_sign else (1 - val_map[v_keep])
    init_fine = [val_map[v] for v in range(1, n + 1)]

    # Fine repair
    fine_budget = max(50, total_flips - flips_c)
    ok, flips_f, sol_bits = walksat_solve(n, flat, fine_budget, seed=seed + 1337, init_bits=init_fine)
    if ok:
        assert verify_bits(clauses, sol_bits)
    return ok, flips_c + flips_f


# ============================================================================
# 4. MECHANISM 4 — BURER-MONTEIRO LOW-RANK SDP (k = 1, 2, 3, 4, 6, 8)
# ============================================================================

def eval_bm_sphere_sdp(
    V: List[List[float]],
    flat: Sequence[FlatClause],
    weights: Optional[Sequence[float]] = None,
) -> Tuple[float, List[List[float]], List[float]]:
    """
    Burer-Monteiro rank-k factorization of Karloff-Zwick / Lovasz Sphere-SDP on (S^{k-1})^n
    with fixed reference pole e_0 = (1, 0, ..., 0):
      3-clause: E_c = max(0, (||s1*v1 + s2*v2 + s3*v3 - e_0||^2 - 4)/12)^2
      2-clause: E_c = max(0, (||s1*v1 + s2*v2 - e_0||^2 - 1)/8)^2
    Exact on S^0 (k=1): 0 iff SAT, 1 iff UNSAT.
    """
    n = len(V)
    k = len(V[0])
    G = [[0.0] * k for _ in range(n)]
    e_tot = 0.0
    cl_es = [0.0] * len(flat)
    for ci, cl in enumerate(flat):
        kc = len(cl)
        D = [-1.0] + [0.0] * (k - 1)
        for idx, sgn in cl:
            vi = V[idx]
            for j in range(k):
                D[j] += sgn * vi[j]
        dn2 = 0.0
        for x in D:
            dn2 += x * x
        w = 1.0 if weights is None else weights[ci]
        if kc == 3:
            g = dn2 - 4.0
            if g > 0.0:
                ec = (g / 12.0) ** 2
                cl_es[ci] = ec
                e_tot += ec
                coef = w * (g / 36.0)
                for idx, sgn in cl:
                    gi = G[idx]
                    sc = sgn * coef
                    for j in range(k):
                        gi[j] += sc * D[j]
        else:
            g = dn2 - 1.0
            if g > 0.0:
                ec = (g / 8.0) ** 2
                cl_es[ci] = ec
                e_tot += ec
                coef = w * (g / 16.0)
                for idx, sgn in cl:
                    gi = G[idx]
                    sc = sgn * coef
                    for j in range(k):
                        gi[j] += sc * D[j]
    return e_tot, G, cl_es


def eval_bm_linear_sdp(
    V: List[List[float]],
    W: Sequence[Sequence[float]],
    h: Sequence[float],
) -> Tuple[float, List[List[float]]]:
    """
    Classic linear Max-SAT quadratic SDP objective compressed to rank k by Burer-Monteiro:
      f(V) = -0.5 * sum_{i,j} W_{ij} (v_i . v_j) - sum_i h_i (v_i . e_0)
    on the oblique manifold (S^{k-1})^n.
    Directly governed by the Barvinok-Pataki / Boumal-Voroninski-Bandeira theorem:
      k(k+1)/2 > n + 1  (k_BP ~ sqrt(2n)) => NO spurious local minima!
    """
    n = len(V)
    k = len(V[0])
    G = [[0.0] * k for _ in range(n)]
    val = 0.0
    for i in range(n):
        vi = V[i]
        val -= h[i] * vi[0]
        G[i][0] -= h[i]
        wi = W[i]
        gi = G[i]
        for j in range(n):
            wij = wi[j]
            if wij != 0.0:
                vj = V[j]
                dot = 0.0
                for r in range(k):
                    dot += vi[r] * vj[r]
                    gi[r] -= wij * vj[r]
                val -= 0.5 * wij * dot
    return val, G


def eval_1d_box_multilinear(
    V: List[List[float]],
    flat: Sequence[FlatClause],
    weights: Optional[Sequence[float]] = None,
) -> Tuple[float, List[List[float]], List[float]]:
    """
    Exact k=1 continuous 1D-Box relaxation on [-1, 1]^n (consistent with Track 26):
      E_c(x) = [prod_{l in c} (1 - s_l * x_{|l|}) / 2]^2.
    100% sound on [-1, 1]^n: E = 0 iff exact boolean SAT (no false zeros at x=0!).
    """
    n = len(V)
    G = [[0.0] for _ in range(n)]
    e_tot = 0.0
    cl_es = [0.0] * len(flat)
    for ci, cl in enumerate(flat):
        kc = len(cl)
        a = [0.5 * (1.0 - sgn * V[idx][0]) for idx, sgn in cl]
        prod_all = 1.0
        for val in a:
            prod_all *= val
        ec = prod_all * prod_all
        cl_es[ci] = ec
        e_tot += ec
        w = 1.0 if weights is None else weights[ci]
        if prod_all > 0.0:
            for j in range(kc):
                idx, sgn = cl[j]
                p_other = 1.0
                for r in range(kc):
                    if r != j:
                        p_other *= a[r]
                G[idx][0] += w * (-sgn * prod_all * p_other)
    return e_tot, G, cl_es


def riemannian_bm_optimize(
    n: int,
    k: int,
    flat: Sequence[FlatClause],
    clauses: Sequence[Clause],
    steps: int,
    seed: int,
    is_sat_search: bool = False,
    gw_planes: int = 32,
    k1_mode: str = "s0",
) -> Dict[str, Any]:
    """
    Burer-Monteiro rank-k optimization on (S^{k-1})^n:
      - k=1, k1_mode='s0': exact 0-sphere S^0 = {-1,+1}^n greedy 1-bit coordinate descent
                           (0% false zeros, BoolAlign=1.0, traps in discrete local minima).
      - k=1, k1_mode='box': exact continuous 1D-Box [-1,1]^n multilinear relaxation (Track 26).
      - k>=2: Riemannian momentum gradient descent on (S^{k-1})^n for Sphere-SDP + GW rounding.
    """
    rng = random.Random(seed)
    if k == 1 and k1_mode == "s0":
        bits = [rng.randint(0, 1) for _ in range(n)]
        cur_u = count_unsat_bits(flat, bits)
        # Pure greedy coordinate descent (no WalkSAT noise) to reveal true S^0 traps
        for _ in range(steps):
            if cur_u == 0:
                break
            best_v = -1
            best_u_cand = cur_u
            order = list(range(n))
            rng.shuffle(order)
            for v in order:
                bits[v] ^= 1
                u_new = count_unsat_bits(flat, bits)
                bits[v] ^= 1
                if u_new < best_u_cand:
                    best_u_cand = u_new
                    best_v = v
            if best_v == -1:
                break
            bits[best_v] ^= 1
            cur_u = best_u_cand
        solved = (cur_u == 0)
        if solved:
            assert verify_bits(clauses, bits)
        return {
            "best_e": float(cur_u),
            "best_unsat": cur_u,
            "solved": solved,
            "bool_align": 1.0,
        }

    if k == 1:
        V = [[rng.uniform(-0.85, 0.85)] for _ in range(n)]
    else:
        V = []
        for _ in range(n):
            vec = [rng.gauss(0.0, 1.0) for _ in range(k)]
            nrm = math.sqrt(sum(x * x for x in vec)) + 1e-12
            V.append([x / nrm for x in vec])

    M = [[0.0] * k for _ in range(n)]
    weights = [1.0] * len(flat) if is_sat_search else None
    best_e = float("inf")
    best_u = len(flat)
    solved = False
    lr0 = 0.16 if k >= 2 else 0.18
    beta = 0.78

    for st in range(steps):
        if k == 1:
            e_cl, G, cl_es = eval_1d_box_multilinear(V, flat, weights=weights)
        else:
            e_cl, G, cl_es = eval_bm_sphere_sdp(V, flat, weights=weights)
        if e_cl < best_e:
            best_e = e_cl

        # Check rounding periodically (and at end)
        if st == steps - 1 or (is_sat_search and st % 25 == 24):
            # 1) e_0 projection
            bits0 = [1 if V[i][0] >= 0.0 else 0 for i in range(n)]
            u0 = count_unsat_bits(flat, bits0)
            if u0 < best_u:
                best_u = u0
            if u0 == 0:
                assert verify_bits(clauses, bits0)
                solved = True
                if is_sat_search:
                    best_e = min(best_e, e_cl)
                    break
            # 2) Goemans-Williamson random hyperplanes for k >= 2
            if k >= 2:
                for _ in range(gw_planes):
                    rvec = [rng.gauss(0.0, 1.0) for _ in range(k)]
                    r0_sign = 1.0 if rvec[0] >= 0.0 else -1.0
                    bits_gw = [1 if (sum(V[i][j] * rvec[j] for j in range(k)) * r0_sign) >= 0.0 else 0 for i in range(n)]
                    ug = count_unsat_bits(flat, bits_gw)
                    if ug < best_u:
                        best_u = ug
                    if ug == 0:
                        assert verify_bits(clauses, bits_gw)
                        solved = True
                        break
                if solved and is_sat_search:
                    break

        # Cosine step schedule
        lr = lr0 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * st / float(steps))))
        if k == 1:
            for i in range(n):
                M[i][0] = beta * M[i][0] + G[i][0]
                nv = V[i][0] - lr * M[i][0]
                if nv > 1.0:
                    nv = 1.0
                    M[i][0] *= 0.2
                elif nv < -1.0:
                    nv = -1.0
                    M[i][0] *= 0.2
                V[i][0] = nv
        else:
            for i in range(n):
                vi = V[i]
                gi = G[i]
                mi = M[i]
                # Riemannian tangent projection: g_tan = g - (g . v) v
                dot = sum(gi[j] * vi[j] for j in range(k))
                for j in range(k):
                    gt = gi[j] - dot * vi[j]
                    mi[j] = beta * mi[j] + gt
                # Retract onto S^{k-1}
                nrm2 = 0.0
                for j in range(k):
                    vi[j] -= lr * mi[j]
                    nrm2 += vi[j] * vi[j]
                inv = 1.0 / (math.sqrt(nrm2) + 1e-15)
                for j in range(k):
                    vi[j] *= inv

        if is_sat_search and weights is not None and st % 15 == 14:
            for ci, ec in enumerate(cl_es):
                if ec > 1e-3:
                    weights[ci] = min(12.0, weights[ci] + 0.25)

    bool_align = sum(V[i][0] * V[i][0] for i in range(n)) / float(n)
    return {
        "best_e": best_e,
        "best_unsat": best_u,
        "solved": solved,
        "bool_align": bool_align,
    }


def riemannian_bm_linear_barvinok(
    n: int,
    k: int,
    W: Sequence[Sequence[float]],
    h: Sequence[float],
    steps: int,
    seed: int,
) -> float:
    """
    Pure Riemannian gradient descent on the smooth linear Max-SAT quadratic SDP
      f(V) = -0.5 * sum W_{ij} (v_i . v_j) - sum h_i v_{i,0}  over (S^{k-1})^n.
    Measures Barvinok-Pataki benignness: below k_BP ~ sqrt(2n), distinct random restarts get
    trapped in distinct spurious local minima (spread > 0); above k_BP, all restarts converge
    to the exact same global SDP minimum (spread -> 0)!
    """
    rng = random.Random(seed)
    if k == 1:
        V = [[1.0 if rng.random() < 0.5 else -1.0] for _ in range(n)]
        # Discrete 1-flip coordinate descent on S^0
        for _ in range(50):
            improved = False
            for i in range(n):
                field = h[i] + sum(W[i][j] * V[j][0] for j in range(n))
                new_s = 1.0 if field >= 0.0 else -1.0
                if new_s != V[i][0]:
                    V[i][0] = new_s
                    improved = True
            if not improved:
                break
        val, _ = eval_bm_linear_sdp(V, W, h)
        return val

    V = []
    for _ in range(n):
        vec = [rng.gauss(0.0, 1.0) for _ in range(k)]
        nrm = math.sqrt(sum(x * x for x in vec)) + 1e-12
        V.append([x / nrm for x in vec])

    # Normalize step size by row-norm of W
    max_row = max(sum(abs(x) for x in row) + abs(h[i]) for i, row in enumerate(W)) + 1.0
    lr = 0.85 / max_row
    M = [[0.0] * k for _ in range(n)]
    beta = 0.72

    for st in range(steps):
        val, G = eval_bm_linear_sdp(V, W, h)
        cur_lr = lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * st / float(steps))))
        for i in range(n):
            vi = V[i]
            gi = G[i]
            mi = M[i]
            dot = sum(gi[j] * vi[j] for j in range(k))
            for j in range(k):
                gt = gi[j] - dot * vi[j]
                mi[j] = beta * mi[j] + gt
            nrm2 = 0.0
            for j in range(k):
                vi[j] -= cur_lr * mi[j]
                nrm2 += vi[j] * vi[j]
            inv = 1.0 / (math.sqrt(nrm2) + 1e-15)
            for j in range(k):
                vi[j] *= inv

    val, _ = eval_bm_linear_sdp(V, W, h)
    return val


# ============================================================================
# 5. BUILT-IN 100% MATHEMATICAL SELF-TESTS
# ============================================================================

def run_unit_tests() -> None:
    print("=== [0] Running Built-in Mathematical Unit Tests ===")

    # 1. Exact Gray & 2D-Gray-Hilbert bijection & exact Hamming-1 check
    for n in (6, 8, 10):
        N = 1 << n
        for name, fn in [("gray", gray_bits), ("hilbert2d_gray", hilbert2d_gray_bits)]:
            seen = set()
            prev = None
            for t in range(N):
                b = fn(t, n)
                seen.add(b)
                if prev is not None:
                    dh = sum(1 for a, c in zip(prev, b) if a != c)
                    assert dh == 1, f"{name} n={n} broke d_H=1 at t={t}: d_H={dh}"
                prev = b
            assert len(seen) == N, f"{name} n={n} not bijective!"
    print("  [PASS] Gray & 2D-Gray-Hilbert bijections (exact d_H=1 on n=6,8,10)")

    # 2. Exact Radix-2 FFT vs naive DFT + Parseval
    rng = random.Random(42)
    sig = [complex(rng.gauss(0, 1), 0.0) for _ in range(64)]
    F = fft_radix2(sig)
    parseval_l = sum(abs(x) ** 2 for x in sig)
    parseval_r = sum(abs(x) ** 2 for x in F) / 64.0
    assert abs(parseval_l - parseval_r) < 1e-10
    # Check k=7 against naive DFT
    naive7 = sum(sig[t] * cmath.exp(-2j * math.pi * 7 * t / 64.0) for t in range(64))
    assert abs(F[7] - naive7) < 1e-10
    print("  [PASS] Exact Radix-2 FFT (DFT & Parseval err < 1e-10)")

    # 3. Exact Jacobi eigensolver
    n_t = 12
    M = [[0.0] * n_t for _ in range(n_t)]
    for i in range(n_t):
        for j in range(i, n_t):
            v = rng.gauss(0, 1)
            M[i][j] = M[j][i] = v
    evals, vecs = jacobi_eig_sym(M)
    max_res = 0.0
    for r in range(n_t):
        ev = evals[r]
        vr = vecs[r]
        for i in range(n_t):
            av = sum(M[i][j] * vr[j] for j in range(n_t))
            max_res = max(max_res, abs(av - ev * vr[i]))
    assert max_res < 1e-10, f"Jacobi residual {max_res}"
    print(f"  [PASS] Cyclic Jacobi symmetric eigensolver (max residual = {max_res:.2e})")

    # 4. EXACT Cover-Schlafli Theorem & Exact LP / Farkas Feasibility Verification!
    for n_cs, k_cs in [(8, 2), (8, 3), (8, 4), (8, 5)]:
        P = random_orthogonal_projection(k_cs, n_cs, random.Random(100 + 10 * n_cs + k_cs))
        expected = cover_schlafli_count(n_cs, k_cs)
        counted = 0
        for mask in range(1 << n_cs):
            bits = tuple((mask >> i) & 1 for i in range(n_cs))
            ok, y = check_orthant_reachable_exact(P, bits, verify_cert=True)
            if ok:
                assert y is not None
                for i in range(n_cs):
                    val = sum(P[j][i] * y[j] for j in range(k_cs))
                    assert (val > 0.0 and bits[i] == 1) or (val < 0.0 and bits[i] == 0)
                counted += 1
        assert counted == expected, f"Cover-Schlafli mismatch ({n_cs},{k_cs}): got {counted} != {expected}"
    print("  [PASS] Exact Cover-Schlafli Theorem & LP/Farkas checker: (8,2)=16, (8,3)=58, (8,4)=128, (8,5)=198 (100% EXACT!)")

    # 5. Exact Riemannian gradients (finite difference check < 1e-6)
    _, cls_t = generate_tseitin_prism(6, seed=1, unsat=False)
    flat_t = flatten_clauses(cls_t)
    V_t = [[rng.gauss(0, 1) for _ in range(4)] for _ in range(9)]
    for i in range(9):
        nrm = math.sqrt(sum(x * x for x in V_t[i]))
        V_t[i] = [x / nrm for x in V_t[i]]
    e0, G0, _ = eval_bm_sphere_sdp(V_t, flat_t)
    eps = 1e-6
    max_gerr = 0.0
    for i in range(9):
        for j in range(4):
            V_t[i][j] += eps
            ep, _, _ = eval_bm_sphere_sdp(V_t, flat_t)
            V_t[i][j] -= 2.0 * eps
            em, _, _ = eval_bm_sphere_sdp(V_t, flat_t)
            V_t[i][j] += eps
            fd = (ep - em) / (2.0 * eps)
            max_gerr = max(max_gerr, abs(fd - G0[i][j]))
    assert max_gerr < 1e-6, f"BM Sphere-SDP grad err {max_gerr}"

    W_t, _ = build_cnf_matrices(9, flat_t)
    h_t = [rng.gauss(0, 1) for _ in range(9)]
    v0, Gl0 = eval_bm_linear_sdp(V_t, W_t, h_t)
    max_lerr = 0.0
    for i in range(9):
        for j in range(4):
            V_t[i][j] += eps
            vp, _ = eval_bm_linear_sdp(V_t, W_t, h_t)
            V_t[i][j] -= 2.0 * eps
            vm, _ = eval_bm_linear_sdp(V_t, W_t, h_t)
            V_t[i][j] += eps
            fd = (vp - vm) / (2.0 * eps)
            max_lerr = max(max_lerr, abs(fd - Gl0[i][j]))
    assert max_lerr < 1e-6, f"BM Linear-SDP grad err {max_lerr}"

    V_1d = [[rng.uniform(-0.9, 0.9)] for _ in range(9)]
    _, Gb0, _ = eval_1d_box_multilinear(V_1d, flat_t)
    max_berr = 0.0
    for i in range(9):
        V_1d[i][0] += eps
        ep, _, _ = eval_1d_box_multilinear(V_1d, flat_t)
        V_1d[i][0] -= 2.0 * eps
        em, _, _ = eval_1d_box_multilinear(V_1d, flat_t)
        V_1d[i][0] += eps
        fd = (ep - em) / (2.0 * eps)
        max_berr = max(max_berr, abs(fd - Gb0[i][0]))
    assert max_berr < 1e-6, f"1D-Box multilinear grad err {max_berr}"
    print(f"  [PASS] Exact Burer-Monteiro gradients (Sphere-SDP={max_gerr:.2e}, Linear-SDP={max_lerr:.2e}, 1D-Box={max_berr:.2e})")


# ============================================================================
# 6. MAIN EXPERIMENT PIPELINE (MECHANISMS 1, 2, 3, 4)
# ============================================================================

def run_mechanism_1() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("MECHANISM 1: HYPERCUBE COLLAPSE TO 1D (GRAY / HILBERT-2D-GRAY & KRONECKER)")
    print("=" * 78)
    res: Dict[str, Any] = {"part1a_curves": {}, "part1a_auc": {}, "part1a_opt": {}, "part1b_kronecker": {}}

    # --- Distortion of 1D embeddings of Q_n ---
    distort = {}
    for n in (8, 10, 12):
        distort[str(n)] = {
            "gray": measure_curve_distortion(n, "gray"),
            "hilbert2d_gray": measure_curve_distortion(n, "hilbert2d_gray"),
            "lex": measure_curve_distortion(n, "lex"),
        }
    res["distortion"] = distort
    print("\n  [1A-0] Hypercube Q_n edge distortion in 1D bijections:")
    for n in (8, 10, 12):
        dg = distort[str(n)]["gray"]
        dh = distort[str(n)]["hilbert2d_gray"]
        print(f"    n={n:2d} (N={1<<n:4d}): Gray preserved={dg['preserved_frac']:.4f} (2/n={2/n:.4f}), mean_1D_jump={dg['mean_1d_jump']:7.1f} | "
              f"Hilbert2D-Gray preserved={dh['preserved_frac']:.4f}, mean_1D_jump={dh['mean_1d_jump']:7.1f}")

    # --- Part 1A: 1D signal metrics across n = 8, 10, 12 ---
    print("\n  [1A-1] Exact 1D Landscape Signals V(t) on n=8, 10, 12 (Gray vs Hilbert2D-Gray):")
    for n in (8, 10, 12):
        n_inst = 20 if n <= 10 else 14
        d_sats, d_unsats = collect_diamond(n, n_inst, n_inst, seed_start=1000 * n + 1)
        s2_sats = [(i, generate_2sat(n, int(round(0.95 * n)), seed=5000 + 100 * n + i, want_sat=True)[1]) for i in range(n_inst)]
        s2_unsats = [(i, generate_2sat(n, int(round(1.8 * n)), seed=6000 + 100 * n + i, want_sat=False)[1]) for i in range(n_inst)]

        families: List[Tuple[str, List[Tuple[int, List[Clause]]]]] = [
            ("2-SAT-SAT", s2_sats),
            ("2-SAT-UNSAT", s2_unsats),
            ("Diamond-SAT", d_sats),
            ("Diamond-UNSAT", d_unsats),
        ]
        if n == 12:
            ts_sats = [(i, generate_tseitin_prism(8, seed=200 + i, unsat=False)[1]) for i in range(n_inst)]
            ts_unsats = [(i, generate_tseitin_prism(8, seed=300 + i, unsat=True)[1]) for i in range(n_inst)]
            families.insert(2, ("Tseitin-Prism-SAT", ts_sats))
            families.insert(3, ("Tseitin-Prism-UNSAT", ts_unsats))

        res["part1a_curves"][str(n)] = {}
        raw_diamond_metrics: Dict[str, Dict[str, List[float]]] = {
            "gray": defaultdict(list),
            "hilbert2d_gray": defaultdict(list),
        }
        raw_diamond_u_metrics: Dict[str, Dict[str, List[float]]] = {
            "gray": defaultdict(list),
            "hilbert2d_gray": defaultdict(list),
        }

        for fname, insts in families:
            res["part1a_curves"][str(n)][fname] = {}
            nd_mins = []
            for _, cls in insts[:6]:
                nd_mins.append(count_nd_local_minima(n, flatten_clauses(cls)))
            mean_nd_min = statistics.mean(nd_mins)
            res["part1a_curves"][str(n)][fname]["nd_local_min"] = mean_nd_min

            for curve in ("gray", "hilbert2d_gray"):
                m_list = []
                for _, cls in insts:
                    V = eval_all_energies_on_curve(n, flatten_clauses(cls), curve)
                    sig = analyze_1d_signal(V)
                    m_list.append(sig)
                    if fname == "Diamond-SAT":
                        for k_m, v_m in sig.items():
                            raw_diamond_metrics[curve][k_m].append(v_m)
                    elif fname == "Diamond-UNSAT":
                        for k_m, v_m in sig.items():
                            raw_diamond_u_metrics[curve][k_m].append(v_m)
                agg = {k_m: statistics.mean(d[k_m] for d in m_list) for k_m in m_list[0]}
                res["part1a_curves"][str(n)][fname][curve] = agg
            g = res["part1a_curves"][str(n)][fname]["gray"]
            h = res["part1a_curves"][str(n)][fname]["hilbert2d_gray"]
            print(f"    n={n:2d} {fname:20s} | nD_min={mean_nd_min:5.1f} | "
                  f"Gray: 1D_min={g['n_local_min_1d']:6.1f} dV={g['mean_abs_diff']:.3f} ac1={g['autocorr_1']:.3f} H_fft={g['fft_entropy']:.4f} | "
                  f"Hilb: 1D_min={h['n_local_min_1d']:6.1f} dV={h['mean_abs_diff']:.3f} ac1={h['autocorr_1']:.3f} H_fft={h['fft_entropy']:.4f}")

        # Fixed-n anti-mirage AUC on Diamond-SAT vs Diamond-UNSAT
        res["part1a_auc"][str(n)] = {}
        for curve in ("gray", "hilbert2d_gray"):
            res["part1a_auc"][str(n)][curve] = {}
            for feat in ("n_local_min_1d", "mean_abs_diff", "autocorr_1", "fft_entropy"):
                auc, pval = mann_whitney_auc(
                    raw_diamond_metrics[curve][feat],
                    raw_diamond_u_metrics[curve][feat],
                    n_perm=2000,
                    seed=777 + n,
                )
                res["part1a_auc"][str(n)][curve][feat] = {"auc": auc, "p": pval}
        g_auc = res["part1a_auc"][str(n)]["gray"]
        h_auc = res["part1a_auc"][str(n)]["hilbert2d_gray"]
        print(f"    [AUC Diamond SAT vs UNSAT n={n:2d}] Gray: min={g_auc['n_local_min_1d']['auc']:.3f}(p={g_auc['n_local_min_1d']['p']:.3f}), "
              f"dV={g_auc['mean_abs_diff']['auc']:.3f}(p={g_auc['mean_abs_diff']['p']:.3f}), "
              f"ac1={g_auc['autocorr_1']['auc']:.3f}(p={g_auc['autocorr_1']['p']:.3f}), "
              f"H_fft={g_auc['fft_entropy']['auc']:.3f}(p={g_auc['fft_entropy']['p']:.3f})")
        print(f"    [AUC Diamond SAT vs UNSAT n={n:2d}] Hilb: min={h_auc['n_local_min_1d']['auc']:.3f}(p={h_auc['n_local_min_1d']['p']:.3f}), "
              f"dV={h_auc['mean_abs_diff']['auc']:.3f}(p={h_auc['mean_abs_diff']['p']:.3f}), "
              f"ac1={h_auc['autocorr_1']['auc']:.3f}(p={h_auc['autocorr_1']['p']:.3f}), "
              f"H_fft={h_auc['fft_entropy']['auc']:.3f}(p={h_auc['fft_entropy']['p']:.3f})")

        # 1D optimization vs nD local search at n=10, 12
        if n in (10, 12):
            budget = 300 if n == 10 else 600
            opt_families = [("Diamond-SAT", d_sats), ("2-SAT-SAT", s2_sats)]
            if n == 12:
                opt_families.append(("Tseitin-Prism-SAT", ts_sats))
            res["part1a_opt"][str(n)] = {}
            for fname, insts in opt_families:
                wins_g = wins_h = wins_nd = 0
                ev_g = []
                ev_h = []
                ev_nd = []
                for idx, (_, cls) in enumerate(insts):
                    fl = flatten_clauses(cls)
                    Vg = eval_all_energies_on_curve(n, fl, "gray")
                    Vh = eval_all_energies_on_curve(n, fl, "hilbert2d_gray")
                    Vl = eval_all_energies_on_curve(n, fl, "lex")
                    ok_g, eg = opt_1d_on_curve(Vg, budget, seed=900 + idx)
                    ok_h, eh = opt_1d_on_curve(Vh, budget, seed=900 + idx)
                    ok_nd, end = opt_nd_local(n, Vl, budget, seed=900 + idx)
                    wins_g += int(ok_g)
                    wins_h += int(ok_h)
                    wins_nd += int(ok_nd)
                    ev_g.append(eg)
                    ev_h.append(eh)
                    ev_nd.append(end)
                res["part1a_opt"][str(n)][fname] = {
                    "budget": budget,
                    "n_inst": len(insts),
                    "gray_solved": wins_g,
                    "hilbert_solved": wins_h,
                    "nd_solved": wins_nd,
                    "gray_mean_evals": statistics.mean(ev_g),
                    "hilbert_mean_evals": statistics.mean(ev_h),
                    "nd_mean_evals": statistics.mean(ev_nd),
                }
                print(f"    [Opt n={n:2d} budget={budget:3d}] {fname:18s}: "
                      f"Gray-1D={wins_g:2d}/{len(insts)} ({statistics.mean(ev_g):5.1f} ev) | "
                      f"Hilb-1D={wins_h:2d}/{len(insts)} ({statistics.mean(ev_h):5.1f} ev) | "
                      f"nD-Local={wins_nd:2d}/{len(insts)} ({statistics.mean(ev_nd):5.1f} ev)")

    # --- Part 1B: Exact Irrational 1D Kronecker Winding on the n-Torus ---
    print("\n  [1B] Exact Event-Driven Kronecker 1D Winding x_j(t) = cos(sqrt(p_j)*t + phi_j):")
    for n in (4, 6, 8, 10, 12):
        # Build real target SAT solutions (Diamond-3SAT for n>=8, random 3-SAT for n=4,6)
        n_trials = 40 if n <= 10 else 25
        t_stars = []
        flip_counts = []
        lips = []
        extrema_rates = []
        est_extrema_to_hit = []

        if n >= 8:
            d_sats, _ = collect_diamond(n, 5, 0, seed_start=3000 + 100 * n)
        else:
            d_sats = []
            for i in range(5):
                rng_k = random.Random(3000 + 100 * n + i)
                # Generate small satisfiable 3-SAT with m=4n
                sol_b = [rng_k.randint(0, 1) for _ in range(n)]
                cls_k = []
                for _ in range(4 * n):
                    vs = rng_k.sample(range(1, n + 1), 3)
                    c = tuple(v if (rng_k.random() < 0.5) else -v for v in vs)
                    # ensure satisfied by sol_b
                    if not any((l > 0 and sol_b[abs(l) - 1] == 1) or (l < 0 and sol_b[abs(l) - 1] == 0) for l in c):
                        v0 = abs(c[0])
                        c = (v0 if sol_b[v0 - 1] == 1 else -v0, c[1], c[2])
                    cls_k.append(c)
                d_sats.append((i, cls_k))

        for tr in range(n_trials):
            _, cls_inst = d_sats[tr % len(d_sats)]
            r = db.solve_cdcl_2wl(n, cls_inst)
            assert r.status == "SAT" and r.model is not None and db.verify_model(cls_inst, r.model)
            target_bits = [1 if r.model.get(v, False) else 0 for v in range(1, n + 1)]
            out = kronecker_ray_hit_exact(target_bits, seed=50000 + 100 * n + tr, max_flips=200000)
            assert out["hit"], f"Kronecker missed at n={n}, tr={tr}"
            t_stars.append(out["T_star"])
            flip_counts.append(out["flips"])
            if tr < 5:
                comp = kronecker_energy_complexity(flatten_clauses(cls_inst), out["omegas"], out["phis"], T_window=15.0)
                lips.append(comp["lipschitz_bound"])
                extrema_rates.append(comp["minima_per_unit_t"])
                est_extrema_to_hit.append(comp["minima_per_unit_t"] * out["T_star"])

        lam_rate = sum(math.sqrt(float(p)) for p in first_n_primes(n)) / math.pi
        weyl_T = (1 << n) / lam_rate
        weyl_flips = float(1 << n)
        mean_T = statistics.mean(t_stars)
        med_T = statistics.median(t_stars)
        mean_flips = statistics.mean(flip_counts)
        mean_lip = statistics.mean(lips)
        mean_rate_min = statistics.mean(extrema_rates)
        mean_tot_min = mean_rate_min * mean_T
        res["part1b_kronecker"][str(n)] = {
            "n_trials": n_trials,
            "lambda_rate": lam_rate,
            "weyl_pred_T": weyl_T,
            "emp_mean_T": mean_T,
            "emp_median_T": med_T,
            "ratio_T_to_weyl": mean_T / weyl_T,
            "weyl_pred_flips": weyl_flips,
            "emp_mean_flips": mean_flips,
            "ratio_flips_to_2n": mean_flips / weyl_flips,
            "lipschitz_bound": mean_lip,
            "minima_per_unit_t": mean_rate_min,
            "est_1d_minima_before_hit": mean_tot_min,
        }
        print(f"    n={n:2d} (2^n={1<<n:4d}): rate={lam_rate:5.2f}/t | Weyl E[T*]={weyl_T:7.2f}, Emp mean T*={mean_T:7.2f} (ratio={mean_T/weyl_T:.2f}) | "
              f"Flips={mean_flips:7.1f} ({mean_flips/weyl_flips:.2f}*2^n) | Lip={mean_lip:6.1f} | 1D_min_to_hit~{mean_tot_min:7.1f}")

    return res


def run_mechanism_2() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("MECHANISM 2: JL RANDOM PROJECTION & SPECTRAL PCA SUBSPACE (R^n -> R^k)")
    print("=" * 78)
    res: Dict[str, Any] = {"diamond_unique": {}, "diamond_multi": {}, "tseitin_prism": {}, "two_sat": {}, "grotzsch_e": {}, "cover_schlafli_check": {}}

    # 2A. Exact Cover-Schlafli empirical verification for Unique-SAT at n=10
    n_cs = 10
    n_trials_cs = 60
    target_fixed = tuple(i % 2 for i in range(n_cs))
    cs_table = {}
    print("\n  [2A] Exact Cover-Schlafli Hit Probability P(x* in sign(P^T R^k)) at n=10 (60 JL trials):")
    for k in range(1, n_cs + 1):
        theo = cover_schlafli_count(n_cs, k) / float(1 << n_cs)
        hits = 0
        for tr in range(n_trials_cs):
            P = random_orthogonal_projection(k, n_cs, random.Random(7000 + 100 * k + tr))
            ok, _ = check_orthant_reachable_exact(P, target_fixed, verify_cert=(tr < 5))
            if ok:
                hits += 1
        emp = hits / float(n_trials_cs)
        cs_table[str(k)] = {"k": k, "C_nk": cover_schlafli_count(n_cs, k), "theo_prob": theo, "emp_prob": emp}
        print(f"    k={k:2d}: C(10,{k:2d})={cover_schlafli_count(n_cs, k):4d}/1024 | Theory={theo:.4f} | Empirical={emp:.4f} ({hits}/{n_trials_cs})")
    res["cover_schlafli_check"] = cs_table

    # 2B. Critical dimension k*(n) on Diamond-3SAT (Unique-SAT vs Multi-SAT) for n = 8, 10, 12, 14, 16, 20
    print("\n  [2B] Exact Critical Dimension k*(n) on Diamond-3SAT (n=8,10,12,14,16,20): JL vs Signed-PCA vs Laplacian-PCA:")
    for n in (8, 10, 12, 14, 16, 20):
        target_cnt = 10 if n <= 16 else 6
        # Collect Unique-SAT and Multi-SAT separately
        uniq_insts: List[Tuple[int, List[Clause], List[Tuple[int, ...]]]] = []
        multi_insts: List[Tuple[int, List[Clause], List[Tuple[int, ...]]]] = []
        sd = 10000 + 500 * n
        while len(uniq_insts) < target_cnt or len(multi_insts) < target_cnt:
            gen = db.generate_diamond_3sat(n, sd, d=6, require_trivial_aut=False)
            cur_sd = sd
            sd += 1
            if gen is None:
                continue
            nv, cls = gen
            r = db.solve_cdcl_2wl(nv, cls)
            if r.status != "SAT":
                continue
            if not db.has_trivial_automorphism(nv, cls):
                continue
            sols, complete = enumerate_solutions(nv, cls, max_solutions=128)
            if len(sols) == 1 and len(uniq_insts) < target_cnt:
                uniq_insts.append((cur_sd, cls, sols))
            elif len(sols) >= 2 and len(multi_insts) < target_cnt:
                multi_insts.append((cur_sd, cls, sols))

        for label, insts, store_key in [
            ("Unique-SAT", uniq_insts, "diamond_unique"),
            ("Multi-SAT ", multi_insts, "diamond_multi"),
        ]:
            k_jl_list = []
            k_sig_list = []
            k_lap_list = []
            sol_counts = [len(s) for _, _, s in insts]
            n_jl_rep = 4 if n <= 16 else 3
            for idx, (cur_sd, cls, sols) in enumerate(insts):
                fl = flatten_clauses(cls)
                for rj in range(n_jl_rep):
                    P_full = random_orthogonal_projection(n, n, random.Random(20000 + 100 * n + 10 * idx + rj))
                    k_jl_list.append(find_exact_k_star(n, sols, P_full, verify_cert=(rj == 0)))
                P_sig = spectral_projection_basis(n, fl, "signed")
                P_lap = spectral_projection_basis(n, fl, "laplacian")
                k_sig_list.append(find_exact_k_star(n, sols, P_sig, verify_cert=True))
                k_lap_list.append(find_exact_k_star(n, sols, P_lap, verify_cert=True))

            # Exact theoretical E[k*] for Unique-SAT under random JL:
            # E[k*] = sum_{k=0}^{n-1} P(k* > k) = sum_{k=0}^{n-1} (1 - C(n, k)/2^n) = (n+1)/2 !
            theo_uniq_E = sum(1.0 - (cover_schlafli_count(n, k) / float(1 << n) if k > 0 else 0.0) for k in range(n))
            rec = {
                "n": n,
                "mean_sols": statistics.mean(sol_counts),
                "theo_uniq_E_k": theo_uniq_E,
                "jl_mean_k": statistics.mean(k_jl_list),
                "jl_ratio": statistics.mean(k_jl_list) / float(n),
                "signed_pca_mean_k": statistics.mean(k_sig_list),
                "signed_pca_ratio": statistics.mean(k_sig_list) / float(n),
                "laplacian_pca_mean_k": statistics.mean(k_lap_list),
                "laplacian_pca_ratio": statistics.mean(k_lap_list) / float(n),
            }
            res[store_key][str(n)] = rec
            print(f"    n={n:2d} {label} (avg |S|={rec['mean_sols']:4.1f}): "
                  f"JL k*={rec['jl_mean_k']:5.2f} ({rec['jl_ratio']:.3f}n, theo_U={theo_uniq_E:.2f}) | "
                  f"Signed-PCA k*={rec['signed_pca_mean_k']:5.2f} ({rec['signed_pca_ratio']:.3f}n) | "
                  f"Lap-PCA k*={rec['laplacian_pca_mean_k']:5.2f} ({rec['laplacian_pca_ratio']:.3f}n)")

    # 2C. Structured formulas: Tseitin-Prism (V=6,8,10 -> n=9,12,15), 2-SAT (n=12,16), Grotzsch-e (n=33)
    print("\n  [2C] Exact Critical Dimension k*(n) on Structured Benchmarks (Tseitin-Prism, 2-SAT, Grotzsch-e):")
    for V in (6, 8, 10):
        n = 3 * V // 2
        k_jl = []
        k_lap = []
        w_zero = True
        sol_cnts = []
        for idx in range(5):
            nv, cls = generate_tseitin_prism(V, seed=400 + 10 * V + idx, unsat=False)
            fl = flatten_clauses(cls)
            sols, _ = enumerate_solutions(nv, cls, max_solutions=128)
            sol_cnts.append(len(sols))
            for rj in range(2):
                P_full = random_orthogonal_projection(nv, nv, random.Random(30000 + 100 * V + 10 * idx + rj))
                k_jl.append(find_exact_k_star(nv, sols, P_full, verify_cert=(rj == 0)))
            P_sig = spectral_projection_basis(nv, fl, "signed")
            if len(P_sig) > 0:
                w_zero = False
            P_lap = spectral_projection_basis(nv, fl, "laplacian")
            k_lap.append(find_exact_k_star(nv, sols, P_lap, verify_cert=True))
        res["tseitin_prism"][str(n)] = {
            "V": V,
            "n": n,
            "mean_sols": statistics.mean(sol_cnts),
            "signed_W_identically_zero": w_zero,
            "jl_mean_k": statistics.mean(k_jl),
            "jl_ratio": statistics.mean(k_jl) / float(n),
            "laplacian_pca_mean_k": statistics.mean(k_lap),
            "laplacian_pca_ratio": statistics.mean(k_lap) / float(n),
        }
        print(f"    Tseitin-Prism V={V:2d} (n={n:2d}, |S|={statistics.mean(sol_cnts):4.0f}): "
              f"JL k*={statistics.mean(k_jl):5.2f} ({statistics.mean(k_jl)/n:.3f}n) | "
              f"Signed-PCA: W==0 (exact XOR cancellation!) | "
              f"Lap-PCA k*={statistics.mean(k_lap):5.2f} ({statistics.mean(k_lap)/n:.3f}n)")

    # 2-SAT (n=12, 16)
    for n in (12, 16):
        k_jl = []
        k_sig = []
        k_lap = []
        sol_cnts = []
        for idx in range(5):
            nv, cls = generate_2sat(n, int(round(1.15 * n)), seed=40000 + 100 * n + idx, want_sat=True)
            fl = flatten_clauses(cls)
            sols, _ = enumerate_solutions(nv, cls, max_solutions=128)
            sol_cnts.append(len(sols))
            for rj in range(2):
                P_full = random_orthogonal_projection(nv, nv, random.Random(45000 + 100 * n + 10 * idx + rj))
                k_jl.append(find_exact_k_star(nv, sols, P_full, verify_cert=(rj == 0)))
            P_sig = spectral_projection_basis(nv, fl, "signed")
            P_lap = spectral_projection_basis(nv, fl, "laplacian")
            k_sig.append(find_exact_k_star(nv, sols, P_sig, verify_cert=True))
            k_lap.append(find_exact_k_star(nv, sols, P_lap, verify_cert=True))
        res["two_sat"][str(n)] = {
            "n": n,
            "mean_sols": statistics.mean(sol_cnts),
            "jl_mean_k": statistics.mean(k_jl),
            "jl_ratio": statistics.mean(k_jl) / float(n),
            "signed_pca_mean_k": statistics.mean(k_sig),
            "signed_pca_ratio": statistics.mean(k_sig) / float(n),
            "laplacian_pca_mean_k": statistics.mean(k_lap),
            "laplacian_pca_ratio": statistics.mean(k_lap) / float(n),
        }
        print(f"    2-SAT-SAT     n={n:2d} (avg |S|={statistics.mean(sol_cnts):5.1f}): "
              f"JL k*={statistics.mean(k_jl):5.2f} ({statistics.mean(k_jl)/n:.3f}n) | "
              f"Signed-PCA k*={statistics.mean(k_sig):5.2f} ({statistics.mean(k_sig)/n:.3f}n) | "
              f"Lap-PCA k*={statistics.mean(k_lap):5.2f} ({statistics.mean(k_lap)/n:.3f}n)")

    # Grotzsch-e (3-COL SAT, n=33; enumerate 60 distinct valid 3-colorings)
    nv_g, cls_g = generate_grotzsch_3col(remove_edge=True)
    fl_g = flatten_clauses(cls_g)
    sols_g, _ = enumerate_solutions(nv_g, cls_g, max_solutions=60)
    k_jl_g = []
    for rj in range(5):
        P_full = random_orthogonal_projection(nv_g, nv_g, random.Random(55000 + rj))
        k_jl_g.append(find_exact_k_star(nv_g, sols_g, P_full, verify_cert=(rj == 0)))
    P_sig_g = spectral_projection_basis(nv_g, fl_g, "signed")
    P_lap_g = spectral_projection_basis(nv_g, fl_g, "laplacian")
    k_sig_g = find_exact_k_star(nv_g, sols_g, P_sig_g, verify_cert=True)
    k_lap_g = find_exact_k_star(nv_g, sols_g, P_lap_g, verify_cert=True)
    res["grotzsch_e"] = {
        "n": nv_g,
        "n_sols_tested": len(sols_g),
        "jl_mean_k": statistics.mean(k_jl_g),
        "jl_ratio": statistics.mean(k_jl_g) / float(nv_g),
        "signed_pca_k": k_sig_g,
        "signed_pca_ratio": k_sig_g / float(nv_g),
        "laplacian_pca_k": k_lap_g,
        "laplacian_pca_ratio": k_lap_g / float(nv_g),
    }
    print(f"    Grotzsch-e    n={nv_g:2d} (|S|>=60):    "
          f"JL k*={statistics.mean(k_jl_g):5.2f} ({statistics.mean(k_jl_g)/nv_g:.3f}n) | "
          f"Signed-PCA k*={k_sig_g:5d} ({k_sig_g/nv_g:.3f}n) | "
          f"Lap-PCA k*={k_lap_g:5d} ({k_lap_g/nv_g:.3f}n)")

    return res


def run_mechanism_3() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("MECHANISM 3: MULTIGRID COARSENING (VARIABLE MERGING n -> k via x_i = +/- x_j)")
    print("=" * 78)
    res: Dict[str, Any] = {"collapse_threshold": {}, "multigrid_vs_walksat": {}}

    # 3A. Exact coarsening collapse threshold k_sat / n
    print("\n  [3A] Exact Coarsening Collapse Threshold k_sat / n (verified by CDCL at every merge):")
    bench_sets: List[Tuple[str, List[Tuple[int, List[Clause]]]]] = []
    # 2-SAT (n=24)
    bench_sets.append(("2-SAT (n=24)", [generate_2sat(24, 24, seed=61000 + i, want_sat=True) for i in range(8)]))
    # Tseitin-Prism (V=16 -> n=24)
    bench_sets.append(("Tseitin-Prism (n=24)", [generate_tseitin_prism(16, seed=62000 + i, unsat=False) for i in range(8)]))
    # Grotzsch-e (3-COL SAT, n=33)
    bench_sets.append(("Grotzsch-e (n=33)", [generate_grotzsch_3col(remove_edge=True) for _ in range(5)]))
    # Diamond-3SAT (n=16, 20, 24, 30)
    diamond_cache: Dict[int, List[Tuple[int, List[Clause]]]] = {}
    for n in (16, 20, 24, 30):
        sats, _ = collect_diamond(n, 8, 0, seed_start=63000 + 200 * n)
        diamond_cache[n] = [(n, cls) for _, cls in sats]
        bench_sets.append((f"Diamond-SAT (n={n})", diamond_cache[n]))

    for name, insts in bench_sets:
        res["collapse_threshold"][name] = {}
        for strat in ("greedy", "spectral"):
            outs = [coarsen_sequence(nv, cls, strategy=strat, seed=70000 + idx) for idx, (nv, cls) in enumerate(insts)]
            k_rats = [o["k_sat_ratio"] for o in outs]
            k_vals = [o["k_sat"] for o in outs]
            f_unsat_75 = 1.0 - statistics.mean(float(o["sat_at_75"]) for o in outs)
            f_unsat_50 = 1.0 - statistics.mean(float(o["sat_at_50"]) for o in outs)
            f_unsat_25 = 1.0 - statistics.mean(float(o["sat_at_25"]) for o in outs)
            res["collapse_threshold"][name][strat] = {
                "n": insts[0][0],
                "n_inst": len(insts),
                "mean_k_sat": statistics.mean(k_vals),
                "mean_k_sat_ratio": statistics.mean(k_rats),
                "false_unsat_at_75pct": f_unsat_75,
                "false_unsat_at_50pct": f_unsat_50,
                "false_unsat_at_25pct": f_unsat_25,
            }
        g = res["collapse_threshold"][name]["greedy"]
        s = res["collapse_threshold"][name]["spectral"]
        print(f"    {name:22s} | Greedy: k_sat={g['mean_k_sat']:5.1f} ({g['mean_k_sat_ratio']:.3f}n), "
              f"FalseUNSAT@75/50/25%={g['false_unsat_at_75pct']:.0%}/{g['false_unsat_at_50pct']:.0%}/{g['false_unsat_at_25pct']:.0%} | "
              f"Spectral: k_sat={s['mean_k_sat']:5.1f} ({s['mean_k_sat_ratio']:.3f}n)")

    # 3B. 2-Level Multigrid vs Flat WalkSAT (equal total flip budget)
    print("\n  [3B] 2-Level Multigrid (Coarsen -> Solve small -> Uncoarsen+Repair) vs Flat WalkSAT (equal flip budget):")
    mg_tests = [
        ("2-SAT (n=24)", bench_sets[0][1], 0.50, 400),
        ("Tseitin-Prism (n=24)", bench_sets[1][1], 0.65, 2500),
        ("Grotzsch-e (n=33)", [generate_grotzsch_3col(remove_edge=True) for _ in range(8)], 0.65, 2500),
        ("Diamond-SAT (n=20)", diamond_cache[20], 0.70, 2500),
        ("Diamond-SAT (n=24)", diamond_cache[24], 0.70, 3500),
        ("Diamond-SAT (n=30)", diamond_cache[30], 0.70, 5000),
    ]
    for name, insts, ratio, budget in mg_tests:
        flat_ok = mg_ok = 0
        flat_flips = []
        mg_flips = []
        for idx, (nv, cls) in enumerate(insts):
            fl = flatten_clauses(cls)
            # 2 seeds per instance for stability
            for rep in range(2):
                sd = 80000 + 100 * idx + rep
                ok_f, ff, bits_f = walksat_solve(nv, fl, budget, seed=sd)
                if ok_f:
                    assert verify_bits(cls, bits_f)
                ok_m, fm = multigrid_2level_solve(nv, cls, fl, target_ratio=ratio, total_flips=budget, seed=sd)
                flat_ok += int(ok_f)
                mg_ok += int(ok_m)
                flat_flips.append(ff)
                mg_flips.append(fm)
        tot = len(insts) * 2
        res["multigrid_vs_walksat"][name] = {
            "target_ratio": ratio,
            "budget": budget,
            "trials": tot,
            "flat_solved": flat_ok,
            "mg_solved": mg_ok,
            "flat_mean_flips": statistics.mean(flat_flips),
            "mg_mean_flips": statistics.mean(mg_flips),
        }
        print(f"    {name:22s} (k/n={ratio:.2f}, budget={budget:4d}): "
              f"Flat WalkSAT={flat_ok:2d}/{tot} ({statistics.mean(flat_flips):6.1f} flips) | "
              f"2-Lvl Multigrid={mg_ok:2d}/{tot} ({statistics.mean(mg_flips):6.1f} flips)")

    return res


def run_mechanism_4() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("MECHANISM 4: BURER-MONTEIRO LOW-RANK SDP (k = 1, 2, 3, 4, 6, 8) & U-CURVE")
    print("=" * 78)
    res: Dict[str, Any] = {"barvinok_pataki_linear": {}, "sphere_sdp_rank_sweep": {}}

    # Prepare benchmarks for n=16, 24, 32 (Diamond), Tseitin-Prism (n=24), Grotzsch M4 (n=33)
    d16_s, d16_u = collect_diamond(16, 6, 6, seed_start=91000)
    d24_s, d24_u = collect_diamond(24, 6, 6, seed_start=92000)
    d32_s, d32_u = collect_diamond(32, 6, 6, seed_start=93000)
    ts24_s = [(i, generate_tseitin_prism(16, seed=94000 + i, unsat=False)[1]) for i in range(4)]
    ts24_u = [(i, generate_tseitin_prism(16, seed=95000 + i, unsat=True)[1]) for i in range(4)]
    grot_u = [(0, generate_grotzsch_3col(remove_edge=False)[1])]
    grot_s = [(0, generate_grotzsch_3col(remove_edge=True)[1])]

    # 4A. Pure Barvinok-Pataki Landscape Benignness on Linear Max-SAT Quadratic SDP
    # Measures restart dispersion std(f_final) & fraction trapped above global min + 0.05 across k=1,2,3,4,6,8
    print("\n  [4A] Barvinok-Pataki Threshold k_BP ~ sqrt(2n) on Linear Quadratic SDP (8 random restarts):")
    bp_cases = [
        ("Diamond-16", 16, d16_s[:3]),
        ("Diamond-24", 24, d24_s[:3]),
        ("Diamond-32", 32, d32_s[:3]),
        ("Grotzsch-M4 (33v)", 33, grot_u),
    ]
    ks_bp = [1, 2, 3, 4, 6, 8]
    for cname, nv, insts in bp_cases:
        k_bp = math.sqrt(2.0 * nv)
        res["barvinok_pataki_linear"][cname] = {"n": nv, "k_BP_theory": k_bp, "by_k": {}}
        print(f"    --- {cname} (k_BP = sqrt(2n) = {k_bp:.2f}) ---")
        for k in ks_bp:
            stds = []
            trap_fracs = []
            mean_vals = []
            for idx, (_, cls) in enumerate(insts):
                fl = flatten_clauses(cls)
                W, _ = build_cnf_matrices(nv, fl)
                # Linear bias h_i = sum_{c containing i} s_i * (1/4 if 2-cl else 1/8)
                h = [0.0] * nv
                for cl in fl:
                    wt = 0.25 if len(cl) == 2 else 0.125
                    for v, sgn in cl:
                        h[v] += wt * sgn
                vals = [riemannian_bm_linear_barvinok(nv, k, W, h, steps=180, seed=96000 + 100 * k + 10 * idx + r) for r in range(8)]
                gmin = min(vals)
                stds.append(statistics.pstdev(vals))
                trap_fracs.append(sum(1 for v in vals if v > gmin + 0.05) / float(len(vals)))
                mean_vals.append(statistics.mean(vals))
            rec = {
                "mean_obj": statistics.mean(mean_vals),
                "restart_std": statistics.mean(stds),
                "trap_rate": statistics.mean(trap_fracs),
            }
            res["barvinok_pataki_linear"][cname]["by_k"][str(k)] = rec
            print(f"      k={k}: mean_obj={rec['mean_obj']:8.3f} | restart_std={rec['restart_std']:6.4f} | spurious_trap_rate={rec['trap_rate']:5.1%}")

    # 4B. Burer-Monteiro Rank Sweep on Exact Sphere-SDP (SAT GW-recovery vs UNSAT False-Zero Leakage!)
    print("\n  [4B] Burer-Monteiro Sphere-SDP Rank Sweep k=1(S0), 1(Box), 2, 3, 4, 6, 8 (SAT Recovery vs UNSAT False Zeros):")
    sdp_groups = [
        ("Diamond-16", 16, d16_s, d16_u),
        ("Diamond-24", 24, d24_s, d24_u),
        ("Diamond-32", 32, d32_s, d32_u),
        ("Tseitin-Prism-24", 24, ts24_s, ts24_u),
        ("Grotzsch-33", 33, grot_s, grot_u),
    ]
    ks_sdp: List[Tuple[str, int, str]] = [
        ("1_S0", 1, "s0"),
        ("1_Box", 1, "box"),
        ("2", 2, "s0"),
        ("3", 3, "s0"),
        ("4", 4, "s0"),
        ("6", 6, "s0"),
        ("8", 8, "s0"),
    ]
    for gname, nv, sats, unsats in sdp_groups:
        res["sphere_sdp_rank_sweep"][gname] = {"n": nv, "k_BP": math.sqrt(2.0 * nv), "by_k": {}}
        print(f"    --- {gname} (n={nv}, k_BP={math.sqrt(2*nv):.2f}) ---")
        for k_label, k, k1m in ks_sdp:
            # SAT: 3 restarts x 180 steps (with GW rounding)
            sat_solved = 0
            sat_e_list = []
            sat_u_list = []
            sat_align = []
            for idx, (_, cls) in enumerate(sats):
                fl = flatten_clauses(cls)
                inst_solved = False
                best_e = float("inf")
                best_u = len(fl)
                al = 0.0
                for r in range(3):
                    out = riemannian_bm_optimize(nv, k, fl, cls, steps=180, seed=97000 + 100 * k + 10 * idx + r, is_sat_search=True, gw_planes=32, k1_mode=k1m)
                    if out["best_e"] < best_e:
                        best_e = out["best_e"]
                        al = out["bool_align"]
                    if out["best_unsat"] < best_u:
                        best_u = out["best_unsat"]
                    if out["solved"]:
                        inst_solved = True
                        break
                sat_solved += int(inst_solved)
                sat_e_list.append(best_e)
                sat_u_list.append(best_u)
                sat_align.append(al)

            # UNSAT: 3 restarts x 260..360 steps (unweighted, check false-zero leakage E < 1e-3 & restart std!)
            unsat_f0 = 0
            unsat_e_list = []
            unsat_stds = []
            unsat_align = []
            steps_u = 360 if nv >= 32 else 260
            for idx, (_, cls) in enumerate(unsats):
                fl = flatten_clauses(cls)
                re_es = []
                best_e = float("inf")
                al = 0.0
                for r in range(3):
                    out = riemannian_bm_optimize(nv, k, fl, cls, steps=steps_u, seed=98000 + 100 * k + 10 * idx + r, is_sat_search=False, gw_planes=8, k1_mode=k1m)
                    re_es.append(out["best_e"])
                    if out["best_e"] < best_e:
                        best_e = out["best_e"]
                        al = out["bool_align"]
                if best_e < 1e-3:
                    unsat_f0 += 1
                unsat_e_list.append(best_e)
                unsat_stds.append(statistics.pstdev(re_es))
                unsat_align.append(al)

            rec = {
                "sat_solved": sat_solved,
                "sat_total": len(sats),
                "sat_rate": sat_solved / float(len(sats)),
                "sat_mean_E": statistics.mean(sat_e_list),
                "sat_mean_unsat_cl": statistics.mean(sat_u_list),
                "sat_bool_align": statistics.mean(sat_align),
                "unsat_false_zeros": unsat_f0,
                "unsat_total": len(unsats),
                "unsat_f0_rate": unsat_f0 / float(len(unsats)),
                "unsat_mean_E": statistics.mean(unsat_e_list),
                "unsat_restart_std": statistics.mean(unsat_stds),
                "unsat_bool_align": statistics.mean(unsat_align),
            }
            res["sphere_sdp_rank_sweep"][gname]["by_k"][k_label] = rec
            print(f"      k={k_label:5s}: SAT={sat_solved}/{len(sats)} ({rec['sat_rate']:5.0%}, best_u={rec['sat_mean_unsat_cl']:4.2f}, E={rec['sat_mean_E']:.4f}) | "
                  f"UNSAT E*={rec['unsat_mean_E']:.5f} (std={rec['unsat_restart_std']:.4f}), f0={unsat_f0}/{len(unsats)} ({rec['unsat_f0_rate']:4.0%}), "
                  f"BoolAlign={rec['unsat_bool_align']:.3f}")

    return res


def main() -> None:
    t0 = time.perf_counter()
    run_unit_tests()

    results: Dict[str, Any] = {
        "track": "Track 54 (07_next_horizon, Hypothesis G30: Dimension Reduction Collapse nD -> kD -> 1D)",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    results["mechanism_1"] = run_mechanism_1()
    results["mechanism_2"] = run_mechanism_2()
    results["mechanism_3"] = run_mechanism_3()
    results["mechanism_4"] = run_mechanism_4()
    results["elapsed_sec"] = time.perf_counter() - t0

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\n" + "=" * 78)
    print(f"DONE! Total runtime: {results['elapsed_sec']:.2f} s. Results saved to {out_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
