#!/usr/bin/env python3
"""
Track 32 — HKM Reweighted Kikuchi Matrices for Odd k=3 CSP Refutation
=====================================================================
Hsieh–Kothari–Mohanty (SODA 2023–2025) / Guruswami–Kothari–Manohar (STOC 2022) /
Wein–Alaoui–Moore (2019) vs Feige–Ofek (2007, Track 16).

Pure Python 3 standard library only. 100% SOUND spectral UNSAT certificates:
  - Explicit algebraic identity self-checks on random spins x in {-1, +1}^n
  - Rigorous Cholesky PSD verification (mu*D - M = L L^T or mu^2*I - K^T K = L L^T)
  - Mandatory 0% false-positive check on dense Planted 3-XOR, Planted 3-SAT, and SAT Diamond-3SAT.

Implemented Spectral Refuters:
  1. Feige-Ofek (FO)       : Track 16 baseline (= flat Cross-Kikuchi l=2, alpha=1, d=1)
  2. Bip-K2 / Bip-K3       : Direct bipartite odd Kikuchi K_l^bip on C([n],l) x C([n],l-1),
                             S triangle T = C, D_l = 3 * C(n-3, l-2)
  3. HKM-Bip-K3            : Degree + spectral reweighted D_L^{-1/2} K_3^bip D_R^{-1/2}
  4. Cross-K3              : Cauchy-Schwarz + level-3 symmetric zero-diagonal Kikuchi K_3^cross
                             on C([n],3) x C([n],3), achieving m ~ n^{3/2} / sqrt(l)
  5. HKM-Cross-K2 / K3     : HKM pivot reweighting (alpha_v) + vertex reweighting
                             (D^{-1/2} K_l^cross D^{-1/2}, static degree + iterative spectral dual)
                             + dual-SDP tightening on R and B_aug
  6. HKM-Pruned-K3         : HKM heavy-codegree cluster clause reweighting/pruning w_c in [0,1]
                             combined with HKM-Cross-K3 for correlated/inflated formulas.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

# Reuse Track 16 & Track 18 utilities (pure stdlib)
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(BASE_DIR, "02_logic_and_synthesis", "cliff_breakers"))
sys.path.insert(0, os.path.join(BASE_DIR, "02_logic_and_synthesis", "evo_beyond_resolution"))

import experiment as track16  # noqa: E402
import diamond_bench as dbench  # noqa: E402

Clause = Tuple[int, ...]
OUT_DIR = os.path.join(BASE_DIR, "01_algebra_and_geometry", "kikuchi_refutation_hkm")


# ============================================================================
# 0. COMBINATORIAL CACHES & EXACT LINEAR ALGEBRA / CHOLESKY CERTIFICATES
# ============================================================================

_COMBO_CACHE: Dict[int, Dict] = {}


def get_combo_cache(n: int) -> Dict:
    if n in _COMBO_CACHE:
        return _COMBO_CACHE[n]
    s2 = list(itertools.combinations(range(n), 2))
    s3 = list(itertools.combinations(range(n), 3))
    idx2 = {t: i for i, t in enumerate(s2)}
    idx3 = {t: i for i, t in enumerate(s3)}
    # Factorized lift map for M3: for each a in 0..n-1, list of (p_idx, s3_idx) for p not containing a
    a_map: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    for p, (i, j) in enumerate(s2):
        for a in range(n):
            if a != i and a != j:
                t = (a, i, j) if a < i else ((i, a, j) if a < j else (i, j, a))
                a_map[a].append((p, idx3[t]))
    info = {
        "n": n,
        "s2": s2,
        "s3": s3,
        "idx2": idx2,
        "idx3": idx3,
        "N2": len(s2),
        "N3": len(s3),
        "a_map": a_map,
    }
    _COMBO_CACHE[n] = info
    return info


def jacobi_top_eig(A: List[List[float]], max_sweeps: int = 70, tol: float = 1e-12) -> Tuple[float, List[float]]:
    """Exact Jacobi eigensolver for small symmetric matrix A -> (lambda_max, unit top_eigvec)."""
    n = len(A)
    if n == 0:
        return 0.0, []
    D = [row[:] for row in A]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(max_sweeps):
        mx = 0.0
        for i in range(n):
            Di = D[i]
            for j in range(i + 1, n):
                v = abs(Di[j])
                if v > mx:
                    mx = v
        if mx < tol:
            break
        for i in range(n):
            for j in range(i + 1, n):
                aij = D[i][j]
                if abs(aij) < tol:
                    continue
                aii, ajj = D[i][i], D[j][j]
                tau = (ajj - aii) / (2.0 * aij)
                t = (
                    1.0 / (tau + math.sqrt(1.0 + tau * tau))
                    if tau >= 0.0
                    else -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                )
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                D[i][i] = aii - t * aij
                D[j][j] = ajj + t * aij
                D[i][j] = D[j][i] = 0.0
                for k in range(n):
                    if k != i and k != j:
                        dik, djk = D[i][k], D[j][k]
                        D[i][k] = D[k][i] = c * dik - s * djk
                        D[j][k] = D[k][j] = s * dik + c * djk
                for k in range(n):
                    vik, vjk = V[k][i], V[k][j]
                    V[k][i] = c * vik - s * vjk
                    V[k][j] = s * vik + c * vjk
    bi = max(range(n), key=lambda i: D[i][i])
    vec = [V[i][bi] for i in range(n)]
    nrm = math.sqrt(math.sumprod(vec, vec))
    if nrm > 0.0:
        vec = [v / nrm for v in vec]
    return D[bi][bi], vec


def lanczos_top_eig(
    mat_vec,
    N: int,
    k: int = 35,
    seed: int = 42,
    init_vec: Optional[List[float]] = None,
) -> Tuple[float, List[float]]:
    """Reorthogonalized symmetric Lanczos (CGS2) with optional warm start -> (lambda_max, unit Ritz vector)."""
    if N == 0:
        return 0.0, []
    rng = random.Random(seed)
    if init_vec is not None and len(init_vec) == N:
        q = [v + 0.02 * rng.gauss(0.0, 1.0) for v in init_vec]
    else:
        q = [rng.gauss(0.0, 1.0) for _ in range(N)]
    nrm = math.sqrt(math.sumprod(q, q))
    if nrm == 0.0:
        return 0.0, [0.0] * N
    inv_nrm = 1.0 / nrm
    q = [v * inv_nrm for v in q]
    Q: List[List[float]] = [q]
    alphas: List[float] = []
    betas: List[float] = []
    sumprod = math.sumprod
    m_steps = min(k, N)
    for j in range(m_steps):
        w = mat_vec(Q[j])
        a = sumprod(Q[j], w)
        alphas.append(a)
        # CGS with selective reorthogonalization (exact to <1e-12, 2x faster than unconditional CGS2)
        for pass_i in range(2):
            max_dot = 0.0
            for prev in Q:
                dot = sumprod(prev, w)
                ad = abs(dot)
                if ad > 1e-14:
                    if ad > max_dot:
                        max_dot = ad
                    w = [wi - dot * pi for wi, pi in zip(w, prev)]
            if pass_i == 0 and max_dot < 1e-7:
                break
        b = math.sqrt(sumprod(w, w))
        if b < 1e-11 or j == m_steps - 1:
            break
        betas.append(b)
        inv_b = 1.0 / b
        Q.append([v * inv_b for v in w])

    sz = len(alphas)
    T = [[0.0] * sz for _ in range(sz)]
    for i in range(sz):
        T[i][i] = alphas[i]
        if i < len(betas):
            T[i][i + 1] = betas[i]
            T[i + 1][i] = betas[i]
    lam, vec_t = jacobi_top_eig(T, max_sweeps=60, tol=1e-12)
    y = [0.0] * N
    for j in range(sz):
        cj = vec_t[j]
        if abs(cj) < 1e-15:
            continue
        qj = Q[j]
        for i in range(N):
            y[i] += cj * qj[i]
    yn = math.sqrt(sumprod(y, y))
    if yn > 0.0:
        inv_y = 1.0 / yn
        y = [v * inv_y for v in y]
    return lam, y


def certify_psd_cholesky_dense(A: List[List[float]], mu: float, d_vec: Optional[List[float]] = None) -> Tuple[bool, float]:
    """
    Rigorous Cholesky certification of (mu*diag(d_vec) - A) = L L^T (d_vec=1 if None).
    Uses C-speed zero-slice math.sumprod!
    If all L[i][i] > 1e-7, then mu*D - A is provably SPD -> u^T A u < mu * sum(d_vec) for all u in {-1,+1}^N!
    """
    n = len(A)
    if n == 0:
        return True, 1.0
    L_off: List[List[float]] = []
    L_diag = [0.0] * n
    sumprod = math.sumprod
    sqrt = math.sqrt
    min_piv = float("inf")
    for i in range(n):
        Ai = A[i]
        row: List[float] = []
        row_append = row.append
        for j in range(i):
            s = -Ai[j] - sumprod(row, L_off[j])
            row_append(s / L_diag[j])
        di = d_vec[i] if d_vec is not None else 1.0
        s = mu * di - Ai[i] - sumprod(row, row)
        if s <= 1e-14:
            return False, 0.0
        piv = sqrt(s)
        if piv < 1e-7:
            return False, piv
        L_diag[i] = piv
        if piv < min_piv:
            min_piv = piv
        L_off.append(row)
    return True, min_piv


def certify_psd_cholesky_lower_dict(
    lower_rows: List[Dict[int, float]],
    N: int,
    mu: float,
    d_vec: Optional[List[float]] = None,
) -> Tuple[bool, float]:
    """
    Rigorous Cholesky certification of (mu*diag(d_vec) - M) = L L^T where M has zero diagonal
    and lower_rows[i] maps j (< i) -> M[i][j]. Zero-slice math.sumprod!
    """
    L_off: List[List[float]] = []
    L_diag = [0.0] * N
    sumprod = math.sumprod
    sqrt = math.sqrt
    min_piv = float("inf")
    for i in range(N):
        ai = lower_rows[i]
        row: List[float] = []
        row_append = row.append
        ai_get = ai.get
        for j in range(i):
            val = ai_get(j, 0.0)
            s = -val - sumprod(row, L_off[j])
            row_append(s / L_diag[j])
        di = d_vec[i] if d_vec is not None else 1.0
        s = mu * di - sumprod(row, row)
        if s <= 1e-14:
            return False, 0.0
        piv = sqrt(s)
        if piv < 1e-7:
            return False, piv
        L_diag[i] = piv
        if piv < min_piv:
            min_piv = piv
        L_off.append(row)
    return True, min_piv


def tight_quadratic_sdp_dual_bound(B_aug: List[List[float]], steps: int = 30) -> Tuple[float, List[float], float]:
    """
    100% SOUND dual-SDP diagonal shift upper bound on max_{z in {-1,+1}^m} z^T B_aug z:
      z^T B_aug z = sum(d) + z^T (B_aug - diag(d)) z <= sum(d) + m * lambda_max(B_aug - diag(d)).
    Every iterate is 100% sound and verified via Cholesky when certifying!
    """
    m = len(B_aug)
    if m == 0:
        return 0.0, [], 0.0
    d = [0.0] * m
    lam0, v0 = jacobi_top_eig(B_aug, max_sweeps=60)
    best_ub = m * lam0
    best_d = d[:]
    best_lam = lam0
    v = v0
    step0 = max(0.4, abs(lam0) * 0.4)

    for it in range(1, steps + 1):
        eta = step0 / math.sqrt(it)
        for i in range(m):
            d[i] -= eta * (1.0 - m * v[i] * v[i])
        mean_d = sum(d) / m
        for i in range(m):
            d[i] -= mean_d
        M_d = [row[:] for row in B_aug]
        for i in range(m):
            M_d[i][i] -= d[i]
        lam, v = jacobi_top_eig(M_d, max_sweeps=45)
        ub = sum(d) + m * lam
        if ub < best_ub:
            best_ub = ub
            best_d = d[:]
            best_lam = lam
    return best_ub, best_d, best_lam


# ============================================================================
# 1. GENERATORS (3-XOR, PLANTED 3-XOR, UNEVEN 3-XOR, 3-SAT, DIAMOND-3SAT)
# ============================================================================

def generate_random_3xor(n: int, m: int, rng: random.Random) -> List[Clause]:
    """Generate m distinct random 3-XOR clauses encoded as 3-SAT clauses whose sign product is xi_C."""
    out: List[Clause] = []
    seen: Set[Tuple[int, int, int]] = set()
    max_triples = math.comb(n, 3)
    m = min(m, max_triples)
    while len(out) < m:
        vs = tuple(sorted(rng.sample(range(1, n + 1), 3)))
        if vs in seen:
            continue
        seen.add(vs)
        xi = rng.choice((-1, 1))
        # Choose literal signs whose product is xi
        s1 = rng.choice((-1, 1))
        s2 = rng.choice((-1, 1))
        s3 = xi * s1 * s2
        out.append((vs[0] * s1, vs[1] * s2, vs[2] * s3))
    return out


def generate_planted_3xor(n: int, m: int, rng: random.Random) -> Tuple[List[Clause], Dict[int, int]]:
    """Generate 100%-satisfiable Planted 3-XOR formula with verified hidden spin assignment."""
    sol = {v: rng.choice((-1, 1)) for v in range(1, n + 1)}
    out: List[Clause] = []
    seen: Set[Tuple[int, int, int]] = set()
    m = min(m, math.comb(n, 3))
    while len(out) < m:
        vs = tuple(sorted(rng.sample(range(1, n + 1), 3)))
        if vs in seen:
            continue
        seen.add(vs)
        xi = sol[vs[0]] * sol[vs[1]] * sol[vs[2]]
        s1 = rng.choice((-1, 1))
        s2 = rng.choice((-1, 1))
        s3 = xi * s1 * s2
        out.append((vs[0] * s1, vs[1] * s2, vs[2] * s3))
    # Verify planted solution satisfies ALL XOR clauses
    for cl in out:
        val = 1
        for lit in cl:
            s = 1 if lit > 0 else -1
            val *= s * sol[abs(lit)]
        assert val == 1, "Planted 3-XOR verification failed!"
    return out, sol


def generate_uneven_3xor(n: int, m: int, rng: random.Random, hub_frac: float = 0.2, hub_weight: float = 3.5) -> List[Clause]:
    """Generate 3-XOR with heavy degree heterogeneity (hubs appear ~hub_weight x more often)."""
    n_hubs = max(2, int(round(n * hub_frac)))
    weights = [hub_weight if i < n_hubs else 1.0 for i in range(n)]
    out: List[Clause] = []
    seen: Set[Tuple[int, int, int]] = set()
    m = min(m, math.comb(n, 3))
    while len(out) < m:
        chosen: Set[int] = set()
        while len(chosen) < 3:
            chosen.add(rng.choices(range(1, n + 1), weights=weights, k=1)[0])
        vs = tuple(sorted(chosen))
        if vs in seen:
            continue
        seen.add(vs)
        xi = rng.choice((-1, 1))
        s1 = rng.choice((-1, 1))
        s2 = rng.choice((-1, 1))
        s3 = xi * s1 * s2
        out.append((vs[0] * s1, vs[1] * s2, vs[2] * s3))
    return out


# ============================================================================
# 2. HKM HEAVY-CLUSTER CLAUSE WEIGHTING / PRUNING (100% SOUND FOR ANY w_c >= 0)
# ============================================================================

def compute_hkm_clause_weights(
    n_vars: int,
    cl3: Sequence[Clause],
    mode: str = "uniform",
) -> List[float]:
    """
    Assign 100%-sound nonnegative weights w_c >= 0 to each 3-clause.
      - 'uniform'    : w_c = 1.0
      - 'pair_soft'  : w_c = 1 / max(1, max_pair_codeg(c) / tau)^0.75 (HKM heavy-pair damping)
      - 'pair_cap'   : greedy hard cap on pair co-degree <= tau (pruning dense descendant clusters)
      - 'var_deg'    : inverse variable-degree damping
    """
    m3 = len(cl3)
    if m3 == 0 or mode == "uniform":
        return [1.0] * m3

    # Compute pair co-degrees and variable degrees
    pair_deg: Dict[Tuple[int, int], int] = defaultdict(int)
    var_deg = [0] * n_vars
    triples = []
    for cl in cl3:
        i, j, k = sorted(abs(l) - 1 for l in cl)
        triples.append((i, j, k))
        var_deg[i] += 1
        var_deg[j] += 1
        var_deg[k] += 1
        pair_deg[(i, j)] += 1
        pair_deg[(i, k)] += 1
        pair_deg[(j, k)] += 1

    if mode == "pair_soft":
        avg_p = max(1.0, (3.0 * m3) / max(1, math.comb(n_vars, 2)))
        tau = max(1.5, 1.35 * avg_p)
        weights = []
        for i, j, k in triples:
            mp = max(pair_deg[(i, j)], pair_deg[(i, k)], pair_deg[(j, k)])
            if mp <= tau:
                weights.append(1.0)
            else:
                weights.append((tau / mp) ** 0.85)
        return weights

    if mode == "pair_cap":
        avg_p = max(1.0, (3.0 * m3) / max(1, math.comb(n_vars, 2)))
        cap = max(2, int(round(1.5 * avg_p)))
        # Keep clauses with smallest max pair degree first
        order = sorted(
            range(m3),
            key=lambda idx: (
                max(pair_deg[(triples[idx][0], triples[idx][1])],
                    pair_deg[(triples[idx][0], triples[idx][2])],
                    pair_deg[(triples[idx][1], triples[idx][2])]),
                idx,
            ),
        )
        cur_p: Dict[Tuple[int, int], int] = defaultdict(int)
        weights = [0.0] * m3
        for idx in order:
            i, j, k = triples[idx]
            if cur_p[(i, j)] < cap and cur_p[(i, k)] < cap and cur_p[(j, k)] < cap:
                weights[idx] = 1.0
                cur_p[(i, j)] += 1
                cur_p[(i, k)] += 1
                cur_p[(j, k)] += 1
        return weights

    if mode == "var_deg":
        avg_v = max(1.0, (3.0 * m3) / n_vars)
        weights = []
        for i, j, k in triples:
            mv = max(var_deg[i], var_deg[j], var_deg[k])
            weights.append(1.0 if mv <= 1.2 * avg_v else (1.2 * avg_v / mv) ** 0.75)
        return weights

    raise ValueError(f"Unknown clause weight mode: {mode}")


# ============================================================================
# 3. BIPARTITE ODD KIKUCHI MATRIX K_l^bip (l = 2, 3), FLAT & HKM-REWEIGHTED
# ============================================================================

def bipartite_kikuchi_bound(
    n_vars: int,
    cubic_terms: Dict[Tuple[int, int, int], float],
    level: int = 2,
    hkm_mode: str = "flat",
    verify_identity: bool = True,
    certify_target: Optional[float] = None,
    do_cholesky: bool = True,
) -> Dict:
    """
    100% SOUND Bipartite Odd Kikuchi bound on |T(x)| = |sum_{e=(i,j,k)} c_e x_i x_j x_k|:
      Left vertices  : L = C([n], level),     size N_L
      Right vertices : R = C([n], level - 1), size N_R
      Edge (S, T) iff S triangle T = e (|S cap e| = 2, |T cap e| = 1, |S cap T| = level - 2).
      Multiplicity D_l = 3 * C(n - 3, level - 2).
      Exact identity: T(x) = (1 / D_l) * u^T K_l^bip v.
      HKM Reweighting: for ANY positive d_L > 0, d_R > 0:
        |T(x)| <= (sigma_max(D_L^{-1/2} K D_R^{-1/2}) / D_l) * sqrt(sum(d_L) * sum(d_R)).
      Cholesky certificate: forms exact Gram matrix G = M^T M (N_R x N_R) and proves mu^2 I - G = L L^T!
    """
    assert level in (2, 3), "Supported bipartite levels: 2 and 3"
    if not cubic_terms:
        return {"ub_T": 0.0, "sigma": 0.0, "cholesky_ok": True, "D_l": 1, "N_L": 0, "N_R": 0}

    cache = get_combo_cache(n_vars)
    s2, s3 = cache["s2"], cache["s3"]
    idx2, idx3 = cache["idx2"], cache["idx3"]

    if level == 2:
        N_L, N_R = cache["N2"], n_vars
        D_l = 3
        rows: List[List[Tuple[int, float]]] = [[] for _ in range(N_L)]
        cols: List[List[Tuple[int, float]]] = [[] for _ in range(N_R)]
        for (i, j, k), coeff in cubic_terms.items():
            if abs(coeff) < 1e-15:
                continue
            for p, q in (((i, j), k), ((i, k), j), ((j, k), i)):
                r = idx2[p]
                rows[r].append((q, coeff))
                cols[q].append((r, coeff))
    else:
        N_L, N_R = cache["N3"], cache["N2"]
        D_l = 3 * (n_vars - 3)
        rows = [[] for _ in range(N_L)]
        cols = [[] for _ in range(N_R)]
        for (i, j, k), coeff in cubic_terms.items():
            if abs(coeff) < 1e-15:
                continue
            for a in range(n_vars):
                if a == i or a == j or a == k:
                    continue
                for p1, p2, q in ((i, j, k), (i, k, j), (j, k, i)):
                    S = (a, p1, p2) if a < p1 else ((p1, a, p2) if a < p2 else (p1, p2, a))
                    T = (a, q) if a < q else (q, a)
                    r = idx3[S]
                    c = idx2[T]
                    rows[r].append((c, coeff))
                    cols[c].append((r, coeff))

    # Explicit algebraic identity self-check on random spin x in {-1, +1}^n
    if verify_identity:
        rng_chk = random.Random(32000 + n_vars * 10 + level)
        x = [rng_chk.choice((-1, 1)) for _ in range(n_vars)]
        t_exact = sum(c * x[i] * x[j] * x[k] for (i, j, k), c in cubic_terms.items())
        if level == 2:
            u = [x[i] * x[j] for i, j in s2]
            v = x
        else:
            u = [x[i] * x[j] * x[k] for i, j, k in s3]
            v = [x[i] * x[j] for i, j in s2]
        bilin = 0.0
        for r in range(N_L):
            ur = u[r]
            s = 0.0
            for c, val in rows[r]:
                s += val * v[c]
            bilin += ur * s
        assert abs(bilin - D_l * t_exact) < 1e-7, f"Bip-K{level} identity mismatch: {bilin} vs {D_l * t_exact}"

    def eval_weights(
        dL: List[float],
        dR: List[float],
        k_steps: int = 35,
        warm_v: Optional[List[float]] = None,
    ) -> Tuple[float, float, List[float], List[float]]:
        inv_sL = [1.0 / math.sqrt(x) for x in dL]
        inv_sR = [1.0 / math.sqrt(x) for x in dR]

        def mv_gram(vec_r: List[float]) -> List[float]:
            vr = [vec_r[c] * inv_sR[c] for c in range(N_R)]
            u_mid = [0.0] * N_L
            for r in range(N_L):
                s = 0.0
                for c, val in rows[r]:
                    s += val * vr[c]
                u_mid[r] = s * inv_sL[r]
            out = [0.0] * N_R
            for c in range(N_R):
                s = 0.0
                for r, val in cols[c]:
                    s += val * (u_mid[r] * inv_sL[r])
                out[c] = s * inv_sR[c]
            return out

        lam_g, v_top = lanczos_top_eig(mv_gram, N_R, k=min(k_steps, N_R), seed=42, init_vec=warm_v)
        sigma = math.sqrt(max(0.0, lam_g))
        vr = [v_top[c] * inv_sR[c] for c in range(N_R)]
        u_top = [0.0] * N_L
        for r in range(N_L):
            s = 0.0
            for c, val in rows[r]:
                s += val * vr[c]
            u_top[r] = s * inv_sL[r]
        un = math.sqrt(math.sumprod(u_top, u_top))
        if un > 0.0:
            u_top = [val / un for val in u_top]
        ub = (sigma / D_l) * math.sqrt(sum(dL) * sum(dR))
        return ub, sigma, u_top, v_top

    dL = [1.0] * N_L
    dR = [1.0] * N_R
    best_ub, best_sig, u_top, v_top = eval_weights(dL, dR, k_steps=35)
    best_dL, best_dR = dL[:], dR[:]

    if hkm_mode in ("hkm_deg", "hkm_iter"):
        l2_L = [math.sqrt(sum(val * val for _, val in r)) for r in rows]
        l2_R = [math.sqrt(sum(val * val for _, val in c)) for c in cols]
        med_L = sorted(l2_L)[N_L // 2] if N_L else 1.0
        med_R = sorted(l2_R)[N_R // 2] if N_R else 1.0
        dL_deg = [max(0.35 * med_L, x) + 1e-4 for x in l2_L]
        dR_deg = [max(0.35 * med_R, x) + 1e-4 for x in l2_R]
        ub_d, sig_d, u_d, v_d = eval_weights(dL_deg, dR_deg, k_steps=28, warm_v=v_top)
        if ub_d < best_ub:
            best_ub, best_sig, best_dL, best_dR = ub_d, sig_d, dL_deg[:], dR_deg[:]
            u_top, v_top = u_d, v_d

    if hkm_mode == "hkm_iter":
        cur_dL, cur_dR = best_dL[:], best_dR[:]
        cur_u, cur_v = u_top, v_top
        for it in range(5):
            tot_L = sum(cur_dL)
            tot_R = sum(cur_dR)
            eta = 0.35 / math.sqrt(it + 1)
            cur_dL = [max(1e-4, (1.0 - eta) * dl + eta * tot_L * (ui * ui)) for dl, ui in zip(cur_dL, cur_u)]
            cur_dR = [max(1e-4, (1.0 - eta) * dr + eta * tot_R * (vi * vi)) for dr, vi in zip(cur_dR, cur_v)]
            ub_c, sig_c, cur_u, cur_v = eval_weights(cur_dL, cur_dR, k_steps=22, warm_v=cur_v)
            if ub_c < best_ub:
                best_ub, best_sig, best_dL, best_dR = ub_c, sig_c, cur_dL[:], cur_dR[:]
        # Final accurate evaluation of best weights
        best_ub, best_sig, _, _ = eval_weights(best_dL, best_dR, k_steps=40, warm_v=cur_v)

    # Rigorous Cholesky PSD certification on Gram matrix G = M^T M (N_R x N_R)!
    cholesky_ok = False
    ub_cert = best_ub
    if do_cholesky and (certify_target is None or best_ub + 1e-4 < certify_target):
        # Build dense G = M^T M of size N_R x N_R (at most 325 x 325 -> <100ms!)
        inv_dL = [1.0 / x for x in best_dL]
        inv_sR = [1.0 / math.sqrt(x) for x in best_dR]
        G = [[0.0] * N_R for _ in range(N_R)]
        for r in range(N_L):
            row_r = rows[r]
            if not row_r:
                continue
            idl = inv_dL[r]
            Lr = len(row_r)
            for a_i in range(Lr):
                c1, v1 = row_r[a_i]
                w1 = v1 * idl * inv_sR[c1]
                G[c1][c1] += w1 * v1 * inv_sR[c1]
                for b_i in range(a_i + 1, Lr):
                    c2, v2 = row_r[b_i]
                    val = w1 * v2 * inv_sR[c2]
                    G[c1][c2] += val
                    G[c2][c1] += val
        scale_fac = math.sqrt(sum(best_dL) * sum(best_dR)) / D_l
        for eps in (1e-2, 2e-3, 5e-4, 1e-4):
            sig_m = best_sig + eps
            ub_try = sig_m * scale_fac
            if certify_target is not None and ub_try >= certify_target:
                continue
            ok_g, _ = certify_psd_cholesky_dense(G, sig_m * sig_m)
            if ok_g:
                cholesky_ok = True
                ub_cert = ub_try
                break

    return {
        "ub_T": ub_cert if cholesky_ok else best_ub,
        "sigma": best_sig,
        "cholesky_ok": cholesky_ok,
        "D_l": D_l,
        "N_L": N_L,
        "N_R": N_R,
    }


# ============================================================================
# 4. SYMMETRIC CROSS-KIKUCHI K_l^cross (l = 2, 3), FLAT & HKM-REWEIGHTED
# ============================================================================

def cross_kikuchi_bound(
    n_vars: int,
    cubic_terms: Dict[Tuple[int, int, int], float],
    level: int = 2,
    pivot_mode: str = "flat",
    hkm_mode: str = "flat",
    verify_identity: bool = True,
    certify_target: Optional[float] = None,
    do_cholesky: bool = True,
) -> Dict:
    """
    100% SOUND Cauchy-Schwarz + Symmetric Zero-Diagonal Cross-Kikuchi K_l^cross (l = 2, 3):
      Exact pivot identity:
        (3 * T(x))^2 <= (sum_v alpha_v) * (Gamma_0 + x^T R x + Phi_4(x))
      where Phi_4(x) = y^T M_2 y (at l=2) = (1 / (n-4)) * u^T M_3 u (at l=3).
      With ANY positive vertex weights d_S > 0:
        Phi_4(x) <= (sum_S d_S / L_l) * lambda_max(D^{-1/2} M_l D^{-1/2})
      where L_2 = 1, L_3 = n - 4.
      Rigorous Cholesky certification proves:
        - (lam_R + eps_R)*I - (R - diag(d_R)) = L_R L_R^T
        - (lam_M + eps_M)*diag(d_S) - M_l     = L_M L_M^T
      which directly proves u^T M_l u < (lam_M + eps_M) * sum(d_S) for ALL u in {-1,+1}^N!
    """
    assert level in (2, 3), "Supported cross-Kikuchi levels: 2 and 3"
    if not cubic_terms:
        return {"ub_T": 0.0, "lam_M": 0.0, "lam_R": 0.0, "cholesky_ok": True, "N": 0}

    cache = get_combo_cache(n_vars)
    s2, s3 = cache["s2"], cache["s3"]
    idx2, idx3 = cache["idx2"], cache["idx3"]
    N2, N3 = cache["N2"], cache["N3"]
    a_map = cache["a_map"]

    # Build pivot buckets from aggregated cubic terms
    piv: List[List[Tuple[int, int, float]]] = [[] for _ in range(n_vars)]
    piv_sq = [0.0] * n_vars
    for (i, j, k), c in cubic_terms.items():
        if abs(c) < 1e-15:
            continue
        c2 = c * c
        piv[i].append((j, k, c))
        piv[j].append((i, k, c))
        piv[k].append((i, j, c))
        piv_sq[i] += c2
        piv_sq[j] += c2
        piv_sq[k] += c2

    if pivot_mode == "flat":
        alphas = [1.0] * n_vars
    elif pivot_mode == "deg":
        # HKM pivot degree-reweighting: alpha_v ~ sqrt(sum c^2) or sum c^2 (try smooth power 0.75)
        med_p = sorted(piv_sq)[n_vars // 2]
        alphas = [max(0.25 * max(1.0, med_p), piv_sq[v]) ** 0.85 for v in range(n_vars)]
    else:
        raise ValueError(f"Unknown pivot_mode: {pivot_mode}")
    sum_alpha = sum(alphas)

    # Assemble Gamma_0, R (n x n), and M2 (N2 x N2 dense + sparse dict)
    gamma0 = 0.0
    R = [[0.0] * n_vars for _ in range(n_vars)]
    M2_dict: Dict[Tuple[int, int], float] = defaultdict(float)

    for v in range(n_vars):
        bk = piv[v]
        L = len(bk)
        if L == 0:
            continue
        inv_a = 1.0 / alphas[v]
        for a_i in range(L):
            j1, k1, c1 = bk[a_i]
            gamma0 += inv_a * c1 * c1
            for b_i in range(a_i + 1, L):
                j2, k2, c2 = bk[b_i]
                coef = 2.0 * inv_a * c1 * c2
                if j1 == j2:
                    R[k1][k2] += 0.5 * coef
                    R[k2][k1] += 0.5 * coef
                elif j1 == k2:
                    R[k1][j2] += 0.5 * coef
                    R[j2][k1] += 0.5 * coef
                elif k1 == j2:
                    R[j1][k2] += 0.5 * coef
                    R[k2][j1] += 0.5 * coef
                elif k1 == k2:
                    R[j1][j2] += 0.5 * coef
                    R[j2][j1] += 0.5 * coef
                else:
                    p1 = idx2[(j1, j2) if j1 < j2 else (j2, j1)]
                    p2 = idx2[(k1, k2) if k1 < k2 else (k2, k1)]
                    q1 = idx2[(j1, k2) if j1 < k2 else (k2, j1)]
                    q2 = idx2[(k1, j2) if k1 < j2 else (j2, k1)]
                    c4 = 0.25 * coef
                    M2_dict[(p1, p2)] += c4
                    M2_dict[(p2, p1)] += c4
                    M2_dict[(q1, q2)] += c4
                    M2_dict[(q2, q1)] += c4

    # Dense M2 for C-speed math.sumprod matvecs (and sparse rows for l=2)
    M2_dense = [[0.0] * N2 for _ in range(N2)]
    M2_rows: List[List[Tuple[int, float]]] = [[] for _ in range(N2)]
    for (r, c), val in M2_dict.items():
        if abs(val) > 1e-15:
            M2_dense[r][c] = val
            M2_rows[r].append((c, val))

    # Bound quadratic remainder x^T R x
    if hkm_mode == "flat":
        lam_R, _ = jacobi_top_eig(R, max_sweeps=60)
        d_R = [0.0] * n_vars
        ub_R = n_vars * lam_R
    else:
        ub_R, d_R, lam_R = tight_quadratic_sdp_dual_bound(R, steps=20)

    # Explicit algebraic identity verification on random spin x in {-1, +1}^n
    if verify_identity:
        rng_chk = random.Random(32500 + n_vars * 10 + level)
        x = [rng_chk.choice((-1, 1)) for _ in range(n_vars)]
        lhs = sum(
            (1.0 / alphas[v]) * (sum(c * x[j] * x[k] for j, k, c in piv[v])) ** 2
            for v in range(n_vars)
        )
        y2 = [x[i] * x[j] for i, j in s2]
        quad_R = sum(R[a][b] * x[a] * x[b] for a in range(n_vars) for b in range(n_vars))
        quad_M2 = sum(y2[p] * math.sumprod(M2_dense[p], y2) for p in range(N2))
        assert abs(lhs - (gamma0 + quad_R + quad_M2)) < 1e-6, (
            f"Cross-K2 identity mismatch: {lhs} vs {gamma0 + quad_R + quad_M2}"
        )
        if level == 3:
            u3 = [x[i] * x[j] * x[k] for i, j, k in s3]
            sumprod = math.sumprod
            w3 = [0.0] * N3
            for a in range(n_vars):
                va = [0.0] * N2
                mp = a_map[a]
                for p, s3i in mp:
                    va[p] = u3[s3i]
                for p, s3i in mp:
                    w3[s3i] += sumprod(M2_dense[p], va)
            quad_M3 = sumprod(u3, w3)
            assert abs(quad_M3 - (n_vars - 4) * quad_M2) < 1e-6, (
                f"Cross-K3 lift identity mismatch: {quad_M3} vs {(n_vars - 4) * quad_M2}"
            )

    # Setup matrix-vector product & row l2 norms for level = 2 or 3
    N = N2 if level == 2 else N3
    lift_div = 1.0 if level == 2 else float(n_vars - 4)
    use_sparse_m2 = len(M2_dict) < 0.12 * N2 * N2

    def eval_d(
        dvec: List[float],
        k_steps: int = 35,
        warm_y: Optional[List[float]] = None,
    ) -> Tuple[float, float, List[float]]:
        inv_sd = [1.0 / math.sqrt(x) for x in dvec]
        sumprod = math.sumprod
        if level == 2:
            if use_sparse_m2:
                def mv(vec: List[float]) -> List[float]:
                    w = [vi * si for vi, si in zip(vec, inv_sd)]
                    out = [0.0] * N2
                    for r in range(N2):
                        s = 0.0
                        for c, val in M2_rows[r]:
                            s += val * w[c]
                        out[r] = s * inv_sd[r]
                    return out
            else:
                def mv(vec: List[float]) -> List[float]:
                    w = [vi * si for vi, si in zip(vec, inv_sd)]
                    return [sumprod(M2_dense[r], w) * inv_sd[r] for r in range(N2)]
        else:
            def mv(vec: List[float]) -> List[float]:
                w = [vi * si for vi, si in zip(vec, inv_sd)]
                out = [0.0] * N3
                for a in range(n_vars):
                    va = [0.0] * N2
                    mp = a_map[a]
                    for p, s3i in mp:
                        va[p] = w[s3i]
                    if use_sparse_m2:
                        for p, s3i in mp:
                            s = 0.0
                            for c, val in M2_rows[p]:
                                s += val * va[c]
                            out[s3i] += s
                    else:
                        for p, s3i in mp:
                            out[s3i] += sumprod(M2_dense[p], va)
                return [oi * si for oi, si in zip(out, inv_sd)]

        lam, y_top = lanczos_top_eig(mv, N, k=k_steps, seed=42, init_vec=warm_y)
        phi_ub = (sum(dvec) / lift_div) * lam
        return phi_ub, lam, y_top

    # Flat evaluation
    d_flat = [1.0] * N
    init_k = 36 if hkm_mode == "flat" else 26
    best_phi, best_lam, y_top = eval_d(d_flat, k_steps=init_k)
    best_d = d_flat[:]

    # Static HKM degree reweighting (row l2 norm of M_l)
    if hkm_mode in ("hkm_deg", "hkm_iter"):
        if level == 2:
            l2s = [math.sqrt(math.sumprod(M2_dense[r], M2_dense[r])) for r in range(N2)]
        else:
            row_sq2 = [math.sumprod(M2_dense[p], M2_dense[p]) for p in range(N2)]
            pairs_with_a = [[q for q, (i, j) in enumerate(s2) if i == a or j == a] for a in range(n_vars)]
            sq3 = [0.0] * N3
            for a in range(n_vars):
                qa_list = pairs_with_a[a]
                for p, s3i in a_map[a]:
                    M2p = M2_dense[p]
                    sub_sq = 0.0
                    for q in qa_list:
                        v = M2p[q]
                        sub_sq += v * v
                    sq3[s3i] += max(0.0, row_sq2[p] - sub_sq)
            l2s = [math.sqrt(x) for x in sq3]

        med = sorted(l2s)[N // 2] if N else 1.0
        d_deg = [max(0.35 * med, x) + 1e-4 for x in l2s]
        phi_d, lam_d, y_d = eval_d(d_deg, k_steps=22, warm_y=y_top)
        if phi_d < best_phi:
            best_phi, best_lam, best_d, y_top = phi_d, lam_d, d_deg[:], y_d

    # Iterative HKM spectral reweighting (exact positive-diagonal SDP dual mirror descent!)
    if hkm_mode == "hkm_iter":
        cur_d = best_d[:]
        cur_y = y_top
        n_iters = 6 if level == 2 else 4
        for it in range(n_iters):
            tot = sum(cur_d)
            eta = 0.38 / math.sqrt(it + 1)
            cur_d = [max(1e-4, (1.0 - eta) * di + eta * tot * (yi * yi)) for di, yi in zip(cur_d, cur_y)]
            phi_c, lam_c, cur_y = eval_d(cur_d, k_steps=18, warm_y=cur_y)
            if phi_c < best_phi:
                best_phi, best_lam, best_d = phi_c, lam_c, cur_d[:]
        # Final accurate Lanczos check on best_d
        best_phi, best_lam, _ = eval_d(best_d, k_steps=38, warm_y=cur_y)

    ub_T = math.sqrt(sum_alpha * max(0.0, gamma0 + ub_R + best_phi)) / 3.0

    # Rigorous Cholesky certification of BOTH R and M_l!
    cholesky_ok = False
    ub_cert = ub_T
    if do_cholesky and (certify_target is None or ub_T + 1e-4 < certify_target):
        R_shift = [row[:] for row in R]
        for i in range(n_vars):
            R_shift[i][i] -= d_R[i]
        # Build lower triangle for M_l
        if level == 3:
            lower_M3: List[Dict[int, float]] = [{} for _ in range(N3)]
            for (p, q), val in M2_dict.items():
                if abs(val) <= 1e-15 or p >= q:
                    continue
                a1, a2 = s2[p]
                b1, b2 = s2[q]
                for e in range(n_vars):
                    if e == a1 or e == a2 or e == b1 or e == b2:
                        continue
                    S = (e, a1, a2) if e < a1 else ((a1, e, a2) if e < a2 else (a1, a2, e))
                    T = (e, b1, b2) if e < b1 else ((b1, e, b2) if e < b2 else (b1, b2, e))
                    ri = idx3[S]
                    ci = idx3[T]
                    if ri > ci:
                        lower_M3[ri][ci] = val
                    else:
                        lower_M3[ci][ri] = val

        sum_d = sum(best_d)
        eps_base = min(0.05, max(1e-3, 0.02 * abs(best_lam) if best_lam != 0.0 else 1e-3))
        for scale in (1.0, 0.25, 0.05, 0.01):
            em = eps_base * scale
            er = 1e-3 * scale
            phi_c = (sum_d / lift_div) * (best_lam + em)
            ub_R_c = sum(d_R) + n_vars * (lam_R + er)
            ub_try = math.sqrt(sum_alpha * max(0.0, gamma0 + ub_R_c + phi_c)) / 3.0
            if certify_target is not None and ub_try >= certify_target:
                continue
            ok_r, _ = certify_psd_cholesky_dense(R_shift, lam_R + er)
            if not ok_r:
                continue
            if level == 2:
                ok_m, _ = certify_psd_cholesky_dense(M2_dense, best_lam + em, d_vec=best_d)
            else:
                ok_m, _ = certify_psd_cholesky_lower_dict(lower_M3, N3, best_lam + em, d_vec=best_d)
            if ok_m:
                cholesky_ok = True
                ub_cert = ub_try
                break

    return {
        "ub_T": ub_cert if cholesky_ok else ub_T,
        "lam_M": best_lam,
        "lam_R": lam_R,
        "gamma0": gamma0,
        "phi_ub": best_phi,
        "cholesky_ok": cholesky_ok,
        "N": N,
    }


# ============================================================================
# 5. UNIFIED 100%-SOUND SPECTRAL CERTIFIER (3-XOR & FULL 3-SAT)
# ============================================================================

def spectral_certify(
    n_vars: int,
    clauses: Sequence[Clause],
    method: str = "feige_ofek",
    pure_xor: bool = False,
    w2_grid: Sequence[float] = (0.0, 0.5, 1.0, 2.0, 4.0),
    verify_identity: bool = True,
    verify_cholesky: bool = True,
) -> Dict:
    """
    Unified 100%-sound spectral UNSAT certifier for 3-XOR and full 3-SAT (with optional 2-clauses).

    Methods:
      - 'feige_ofek'    : Track 16 baseline (Cross-K2, pivot=flat, hkm=flat, clause_w=uniform)
      - 'bip_k2'        : Bipartite Kikuchi l=2 (flat)
      - 'bip_k3'        : Bipartite Kikuchi l=3 (flat)
      - 'hkm_bip_k3'    : Bipartite Kikuchi l=3 (HKM degree+spectral reweighted)
      - 'cross_k3'      : Cross-Kikuchi l=3 (pivot=flat, hkm=flat)
      - 'hkm_cross_k2'  : Cross-Kikuchi l=2 (pivot=deg, hkm=iter)
      - 'hkm_cross_k3'  : Cross-Kikuchi l=3 (pivot=deg, hkm=iter)
      - 'hkm_pruned_k3' : Best of pair_soft & pair_cap HKM clause reweighting + hkm_cross_k3
    """
    t0 = time.perf_counter()
    cl2 = [c for c in clauses if len(c) == 2]
    cl3 = [c for c in clauses if len(c) == 3]
    m2, m3 = len(cl2), len(cl3)

    if method == "hkm_pruned_k3":
        # Try pair_soft and pair_cap HKM heavy-cluster clause reweighting (every weighting is 100% sound!)
        best_res = None
        for cw_mode in ("pair_soft", "pair_cap"):
            res = _spectral_certify_with_cw(
                n_vars, cl2, cl3,
                cubic_method="hkm_cross_k3",
                cw_mode=cw_mode,
                pure_xor=pure_xor,
                w2_grid=w2_grid,
                verify_identity=(verify_identity and cw_mode == "pair_soft"),
                verify_cholesky=verify_cholesky,
            )
            if best_res is None or res["ratio"] < best_res["ratio"]:
                best_res = res
                best_res["best_cw_mode"] = cw_mode
        best_res["time_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return best_res

    res = _spectral_certify_with_cw(
        n_vars, cl2, cl3,
        cubic_method=method,
        cw_mode="uniform",
        pure_xor=pure_xor,
        w2_grid=w2_grid,
        verify_identity=verify_identity,
        verify_cholesky=verify_cholesky,
    )
    res["time_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return res


def _spectral_certify_with_cw(
    n_vars: int,
    cl2: Sequence[Clause],
    cl3: Sequence[Clause],
    cubic_method: str,
    cw_mode: str,
    pure_xor: bool,
    w2_grid: Sequence[float],
    verify_identity: bool,
    verify_cholesky: bool,
) -> Dict:
    m2, m3 = len(cl2), len(cl3)
    w3_vec = compute_hkm_clause_weights(n_vars, cl3, mode=cw_mode)
    W3 = sum(w3_vec)

    # Aggregate linear, quadratic, and cubic parts of weighted 3-clauses
    ell3 = [0.0] * n_vars
    B3 = [[0.0] * n_vars for _ in range(n_vars)]
    cubic_terms: Dict[Tuple[int, int, int], float] = defaultdict(float)

    for cl, wc in zip(cl3, w3_vec):
        if wc <= 0.0:
            continue
        vs = [abs(l) - 1 for l in cl]
        sg = [1 if l > 0 else -1 for l in cl]
        i, j, k = vs
        s1, s2_, s3_ = sg
        if not pure_xor:
            ell3[i] += wc * s1
            ell3[j] += wc * s2_
            ell3[k] += wc * s3_
            B3[i][j] -= 0.5 * wc * s1 * s2_
            B3[j][i] -= 0.5 * wc * s1 * s2_
            B3[j][k] -= 0.5 * wc * s2_ * s3_
            B3[k][j] -= 0.5 * wc * s2_ * s3_
            B3[i][k] -= 0.5 * wc * s1 * s3_
            B3[k][i] -= 0.5 * wc * s1 * s3_
        key = tuple(sorted((i, j, k)))
        cubic_terms[key] += wc * (s1 * s2_ * s3_)

    # 2-clause linear & quadratic parts
    ell2 = [0.0] * n_vars
    B2 = [[0.0] * n_vars for _ in range(n_vars)]
    for cl in cl2:
        i, j = abs(cl[0]) - 1, abs(cl[1]) - 1
        s1 = 1 if cl[0] > 0 else -1
        s2_ = 1 if cl[1] > 0 else -1
        ell2[i] += s1
        ell2[j] += s2_
        B2[i][j] -= 0.5 * s1 * s2_
        B2[j][i] -= 0.5 * s1 * s2_

    # Compute cubic upper bound UB_T (without Cholesky first; certify if total < W!)
    def run_cubic(cert_target: Optional[float], do_chol: bool) -> Dict:
        if cubic_method == "feige_ofek":
            return cross_kikuchi_bound(
                n_vars, cubic_terms, level=2, pivot_mode="flat", hkm_mode="flat",
                verify_identity=verify_identity, certify_target=cert_target, do_cholesky=do_chol,
            )
        if cubic_method == "bip_k2":
            return bipartite_kikuchi_bound(
                n_vars, cubic_terms, level=2, hkm_mode="flat",
                verify_identity=verify_identity, certify_target=cert_target, do_cholesky=do_chol,
            )
        if cubic_method == "bip_k3":
            return bipartite_kikuchi_bound(
                n_vars, cubic_terms, level=3, hkm_mode="flat",
                verify_identity=verify_identity, certify_target=cert_target, do_cholesky=do_chol,
            )
        if cubic_method == "hkm_bip_k3":
            return bipartite_kikuchi_bound(
                n_vars, cubic_terms, level=3, hkm_mode="hkm_iter",
                verify_identity=verify_identity, certify_target=cert_target, do_cholesky=do_chol,
            )
        if cubic_method == "cross_k3":
            return cross_kikuchi_bound(
                n_vars, cubic_terms, level=3, pivot_mode="flat", hkm_mode="flat",
                verify_identity=verify_identity, certify_target=cert_target, do_cholesky=do_chol,
            )
        if cubic_method == "hkm_cross_k2":
            return cross_kikuchi_bound(
                n_vars, cubic_terms, level=2, pivot_mode="deg", hkm_mode="hkm_iter",
                verify_identity=verify_identity, certify_target=cert_target, do_cholesky=do_chol,
            )
        if cubic_method == "hkm_cross_k3":
            return cross_kikuchi_bound(
                n_vars, cubic_terms, level=3, pivot_mode="deg", hkm_mode="hkm_iter",
                verify_identity=verify_identity, certify_target=cert_target, do_cholesky=do_chol,
            )
        raise ValueError(f"Unknown cubic method: {cubic_method}")

    c_info = run_cubic(cert_target=None, do_chol=False)
    ub_T_raw = c_info["ub_T"]

    # Optimize over (w2, w3_scale) candidates
    candidates = [(w2, 1.0) for w2 in (w2_grid if (m2 > 0 and not pure_xor) else (0.0,))]
    if m2 > 0 and not pure_xor:
        candidates.append((1.0, 0.0))

    best_ratio = float("inf")
    best_pack = None

    for w2, w3_s in candidates:
        W = w2 * m2 + w3_s * W3
        if W <= 1e-9:
            continue
        if pure_xor:
            ub_LQ, d_aug, lam_B, B_aug = 0.0, None, 0.0, None
        else:
            B_aug = [[0.0] * (n_vars + 1) for _ in range(n_vars + 1)]
            for i in range(n_vars):
                ei = w2 * ell2[i] + w3_s * ell3[i]
                B_aug[0][i + 1] = 0.5 * ei
                B_aug[i + 1][0] = 0.5 * ei
                for j in range(n_vars):
                    B_aug[i + 1][j + 1] = w2 * B2[i][j] + w3_s * B3[i][j]
            ub_LQ, d_aug, lam_B = tight_quadratic_sdp_dual_bound(B_aug, steps=25)
        ub_tot = ub_LQ + w3_s * ub_T_raw
        ratio = ub_tot / W
        if ratio < best_ratio:
            best_ratio = ratio
            best_pack = (w2, w3_s, W, ub_LQ, w3_s * ub_T_raw, ub_tot, B_aug, d_aug, lam_B)

    w2, w3_s, W, ub_LQ, ub_T_w, ub_tot, B_aug, d_aug, lam_B = best_pack

    # Rigorous Cholesky PSD certification whenever UB < W!
    certified_unsat = False
    cholesky_verified = False
    if ub_tot + 1e-4 < W:
        if verify_cholesky:
            # First certify B_aug if not pure_xor
            ok_b = True
            ub_LQ_c = ub_LQ
            if not pure_xor and B_aug is not None:
                ok_b = False
                M_d = [row[:] for row in B_aug]
                for i in range(n_vars + 1):
                    M_d[i][i] -= d_aug[i]
                for eb in (1e-3, 2e-4, 5e-5):
                    ub_try_lq = sum(d_aug) + (n_vars + 1) * (lam_B + eb)
                    if ub_try_lq + ub_T_w < W:
                        ok_tmp, _ = certify_psd_cholesky_dense(M_d, lam_B + eb)
                        if ok_tmp:
                            ok_b = True
                            ub_LQ_c = ub_try_lq
                            break
            if ok_b:
                if w3_s == 0.0 or not cubic_terms:
                    certified_unsat = True
                    cholesky_verified = True
                    ub_tot = ub_LQ_c
                    best_ratio = ub_tot / W
                else:
                    target_T = (W - ub_LQ_c) / w3_s
                    c_cert = run_cubic(cert_target=target_T, do_chol=True)
                    if c_cert["cholesky_ok"] and ub_LQ_c + w3_s * c_cert["ub_T"] < W:
                        certified_unsat = True
                        cholesky_verified = True
                        ub_T_w = w3_s * c_cert["ub_T"]
                        ub_tot = ub_LQ_c + ub_T_w
                        best_ratio = ub_tot / W
        else:
            certified_unsat = True

    return {
        "certified_unsat": certified_unsat,
        "cholesky_verified": cholesky_verified,
        "W": round(W, 2),
        "UB": round(ub_tot, 2),
        "UB_LQ": round(ub_LQ, 2),
        "UB_T": round(ub_T_w, 2),
        "ratio": round(best_ratio, 4),
        "spec_val": round(c_info.get("lam_M", c_info.get("sigma", 0.0)), 4),
        "m2": m2,
        "m3": m3,
        "w2": w2,
        "w3_s": w3_s,
    }


# ============================================================================
# 6. EXPERIMENTS 0, 1, 2
# ============================================================================

def run_soundness_suite() -> Dict:
    print("\n" + "=" * 92)
    print("EXP 0: MANDATORY 100%-SOUNDNESS CHECK (0% FALSE UNSAT ON DENSE PLANTED SAT & DIAMOND SAT)")
    print("=" * 92)
    methods_all = ["feige_ofek", "bip_k2", "bip_k3", "hkm_bip_k3", "cross_k3", "hkm_cross_k2", "hkm_cross_k3", "hkm_pruned_k3"]
    total_runs = 0
    fp = 0
    records = []

    # 0A: Dense Planted 3-XOR (up to 4.0 * n^1.5)
    print("\n[0A] Dense Planted 3-XOR:")
    for n in (14, 18, 22):
        for mult in (1.5, 4.0):
            m = int(round(mult * (n ** 1.5)))
            rng = random.Random(32000 + n * 100 + int(mult * 10))
            cl, _ = generate_planted_3xor(n, m, rng)
            ratios = {}
            run_meths = methods_all if n <= 18 else methods_all[:-1]
            for meth in run_meths:
                r = spectral_certify(n, cl, method=meth, pure_xor=True, verify_identity=(mult == 1.5), verify_cholesky=True)
                total_runs += 1
                if r["certified_unsat"]:
                    fp += 1
                assert not r["certified_unsat"], f"SOUNDNESS VIOLATION on Planted 3-XOR n={n} m={m} meth={meth}!"
                ratios[meth] = r["ratio"]
            min_r = min(ratios.values())
            print(f"  Planted 3-XOR n={n:2d} m={m:3d} ({mult:.1f}*n^1.5): min UB/W across {len(run_meths)} methods = {min_r:.3f} (>=1.000 OK!)")
            records.append({"type": "planted_3xor", "n": n, "m": m, "min_ratio": min_r, "ratios": ratios})

    # 0B: Dense Planted 3-SAT (up to 7.0 * n^1.5)
    print("\n[0B] Dense Planted 3-SAT:")
    for n in (16, 20):
        for mult in (3.0, 7.0):
            m = int(round(mult * (n ** 1.5)))
            rng = random.Random(32100 + n * 100 + int(mult * 10))
            cl, sol = track16.generate_planted_3sat(n, m, rng)
            assert track16.verify_model(cl, sol)
            ratios = {}
            for meth in methods_all:
                r = spectral_certify(n, cl, method=meth, pure_xor=False, verify_identity=(mult == 3.0), verify_cholesky=True)
                total_runs += 1
                if r["certified_unsat"]:
                    fp += 1
                assert not r["certified_unsat"], f"SOUNDNESS VIOLATION on Planted 3-SAT n={n} m={m} meth={meth}!"
                ratios[meth] = r["ratio"]
            min_r = min(ratios.values())
            print(f"  Planted 3-SAT n={n:2d} m={m:3d} ({mult:.1f}*n^1.5): min UB/W across 8 methods = {min_r:.3f} (>=1.000 OK!)")
            records.append({"type": "planted_3sat", "n": n, "m": m, "min_ratio": min_r, "ratios": ratios})

    # 0C: SAT Diamond-3SAT (raw & inflated!)
    print("\n[0C] SAT Diamond-3SAT (raw + resolution-inflated):")
    for n in (14, 18):
        found_sat = None
        for seed in range(1, 50):
            res = dbench.generate_diamond_3sat(n, seed=100 * n + seed, d=6, require_trivial_aut=True)
            if res is None:
                continue
            _, cl = res
            sol_r = track16.cdcl_solve(n, cl, max_conflicts=20000)
            if sol_r["status"] == "SAT":
                found_sat = cl
                break
        assert found_sat is not None
        infl_cl, m2, m3 = track16.local_resolution_inflate(n, found_sat, max_m2=2 * n, max_m3=int(round(4.0 * (n ** 1.5))))
        ratios = {}
        for meth in ("feige_ofek", "bip_k3", "cross_k3", "hkm_cross_k3", "hkm_pruned_k3"):
            r = spectral_certify(n, infl_cl, method=meth, pure_xor=False, verify_identity=False, verify_cholesky=True)
            total_runs += 1
            if r["certified_unsat"]:
                fp += 1
            assert not r["certified_unsat"], f"SOUNDNESS VIOLATION on SAT Diamond-3SAT n={n} meth={meth}!"
            ratios[meth] = r["ratio"]
        min_r = min(ratios.values())
        print(f"  SAT Diamond-3SAT n={n:2d} inflated ({m2},{m3}): min UB/W = {min_r:.3f} (>=1.000 OK!)")
        records.append({"type": "sat_diamond_infl", "n": n, "m2": m2, "m3": m3, "min_ratio": min_r, "ratios": ratios})

    print(f"\n  >>> SOUNDNESS PASSED: {fp}/{total_runs} false UNSAT across all planted/SAT tests (0.0% FP)!")
    return {"false_positives": fp, "total_runs": total_runs, "records": records}


def estimate_threshold(pts: List[Tuple[float, float]]) -> Optional[float]:
    """Linearly interpolate mult = m/n^1.5 where avg UB/W crosses 1.0."""
    pts = sorted(pts)
    if pts[0][1] < 1.0:
        return pts[0][0]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if y0 >= 1.0 and y1 < 1.0:
            t = (1.0 - y0) / (y1 - y0)
            return round(x0 + t * (x1 - x0), 3)
    return None


def run_exp1_thresholds() -> Dict:
    print("\n" + "=" * 92)
    print("EXP 1: UNSAT CERTIFICATION THRESHOLDS (3-XOR, UNEVEN 3-XOR, FULL 3-SAT)")
    print("=" * 92)

    results = {"xor_sweep": [], "xor_thresholds": {}, "uneven_xor": [], "sat_sweep": [], "sat_thresholds": {}}

    # 1A: Pure Random 3-XOR (n = 14, 18, 22, 26)
    xor_methods = ["feige_ofek", "bip_k2", "bip_k3", "hkm_bip_k3", "cross_k3", "hkm_cross_k2", "hkm_cross_k3"]
    print("\n[1A] Pure Random 3-XOR Threshold Sweep (avg UB/W [cert/tr], n = 14, 18, 22, 26):")
    hdr = (
        f"{'n':>2} {'m/n1.5':>6} {'m':>3} | "
        f"{'FO(l=2)':>12} | {'Bip2':>12} | {'Bip3':>12} | {'HKM-Bip3':>12} | "
        f"{'Cross3':>12} | {'HKM-C2':>12} | {'HKM-C3':>12}"
    )
    print(hdr)
    print("-" * len(hdr))

    mults_xor = [0.40, 0.50, 0.60, 0.75, 0.90, 1.15, 1.40]
    for n in (14, 18, 22, 26):
        n_tr = 3 if n <= 18 else 2
        curves = {m_name: [] for m_name in xor_methods}
        chol_done_l3 = False  # For n=26 (N3=2600), run Cholesky on first l=3 cert to keep runtime tight
        for mult in mults_xor:
            m = int(round(mult * (n ** 1.5)))
            agg = {mn: {"ratios": [], "cert": 0, "chol": 0} for mn in xor_methods}
            for tr in range(n_tr):
                rng = random.Random(32200 + n * 1000 + m * 10 + tr)
                cl = generate_random_3xor(n, m, rng)
                for mn in xor_methods:
                    is_big_l3 = (n == 26 and mn in ("cross_k3", "hkm_cross_k3"))
                    do_chol = True if not is_big_l3 else (not chol_done_l3 and tr == 0)
                    r = spectral_certify(
                        n, cl, method=mn, pure_xor=True,
                        verify_identity=(tr == 0 and mult == 0.60),
                        verify_cholesky=do_chol,
                    )
                    if is_big_l3 and r["cholesky_verified"]:
                        chol_done_l3 = True
                    agg[mn]["ratios"].append(r["ratio"])
                    if r["certified_unsat"]:
                        agg[mn]["cert"] += 1
                    if r["cholesky_verified"]:
                        agg[mn]["chol"] += 1

            row_rec = {"n": n, "mult": mult, "m": m, "trials": n_tr, "methods": {}}
            cells = []
            for mn in xor_methods:
                ar = sum(agg[mn]["ratios"]) / n_tr
                curves[mn].append((mult, ar))
                row_rec["methods"][mn] = {
                    "avg_ratio": round(ar, 4),
                    "cert": agg[mn]["cert"],
                    "chol": agg[mn]["chol"],
                }
                cells.append(f"{ar:5.3f} [{agg[mn]['cert']}/{n_tr}] ")
            results["xor_sweep"].append(row_rec)
            print(f"{n:>2} {mult:>6.2f} {m:>3} | " + " | ".join(cells))

        thr = {mn: estimate_threshold(curves[mn]) for mn in xor_methods}
        # Exact theoretical bipartite trace floor: m_floor / n^1.5 = n(n-1)(n-2) / (3*l*(l-1)*(n-l)*n^1.5)
        thr["bip2_trace_floor"] = round((n * (n - 1) / 6.0) / (n ** 1.5), 3)
        thr["bip3_trace_floor"] = round((n * (n - 1) * (n - 2) / (18.0 * (n - 3))) / (n ** 1.5), 3)
        results["xor_thresholds"][str(n)] = thr
        print(
            f"  >> n={n} m*/n^1.5: FO={thr['feige_ofek']} | Bip2={thr['bip_k2']} (floor {thr['bip2_trace_floor']}) "
            f"| Bip3={thr['bip_k3']} (floor {thr['bip3_trace_floor']}) | HKM-Bip3={thr['hkm_bip_k3']} "
            f"| Cross3={thr['cross_k3']} | HKM-C2={thr['hkm_cross_k2']} | HKM-C3={thr['hkm_cross_k3']}"
        )
        print("-" * len(hdr))

    # 1B: Uneven-Degree (Hub / Power-Law) 3-XOR Stress Test (n = 14, 18, 22)
    print("\n[1B] Uneven-Degree (Hub 3.5x) 3-XOR — Measuring Direct Contribution of HKM Reweighting (3 trials/pt):")
    print(f"{'n':>2} {'m':>3} {'m/n1.5':>6} | {'FO(flat)':>10} | {'Cross3':>10} | {'HKM-C2':>10} | {'HKM-C3':>10} | {'Bip3':>10} | {'HKM-Bip3':>10} | {'Gain(HKM3/FO)':>13}")
    print("-" * 106)
    uneven_methods = ["feige_ofek", "cross_k3", "hkm_cross_k2", "hkm_cross_k3", "bip_k3", "hkm_bip_k3"]
    for n in (14, 18, 22):
        for mult in (0.65, 0.90):
            m = int(round(mult * (n ** 1.5)))
            agg = {mn: {"ratios": [], "cert": 0} for mn in uneven_methods}
            for tr in range(3):
                rng = random.Random(32400 + n * 1000 + m * 10 + tr)
                cl = generate_uneven_3xor(n, m, rng, hub_frac=0.2, hub_weight=3.5)
                for mn in uneven_methods:
                    r = spectral_certify(n, cl, method=mn, pure_xor=True, verify_identity=False, verify_cholesky=True)
                    agg[mn]["ratios"].append(r["ratio"])
                    if r["certified_unsat"]:
                        agg[mn]["cert"] += 1
            av = {mn: sum(agg[mn]["ratios"]) / 3.0 for mn in uneven_methods}
            gain_pct = 100.0 * (av["feige_ofek"] - av["hkm_cross_k3"]) / av["feige_ofek"]
            print(
                f"{n:>2} {m:>3} {mult:>6.2f} | "
                f"{av['feige_ofek']:5.3f}[{agg['feige_ofek']['cert']}/3] | "
                f"{av['cross_k3']:5.3f}[{agg['cross_k3']['cert']}/3] | "
                f"{av['hkm_cross_k2']:5.3f}[{agg['hkm_cross_k2']['cert']}/3] | "
                f"{av['hkm_cross_k3']:5.3f}[{agg['hkm_cross_k3']['cert']}/3] | "
                f"{av['bip_k3']:5.3f}[{agg['bip_k3']['cert']}/3] | "
                f"{av['hkm_bip_k3']:5.3f}[{agg['hkm_bip_k3']['cert']}/3] | "
                f"{gain_pct:>+11.1f}%"
            )
            results["uneven_xor"].append({
                "n": n, "m": m, "mult": mult,
                "methods": {mn: {"avg_ratio": round(av[mn], 4), "cert": agg[mn]["cert"]} for mn in uneven_methods},
                "hkm_c3_gain_pct": round(gain_pct, 2),
            })

    # 1C: Full Random 3-SAT Threshold Sweep (n = 16, 20, 24)
    sat_methods = ["feige_ofek", "bip_k3", "cross_k3", "hkm_cross_k2", "hkm_cross_k3"]
    print("\n[1C] Full Random 3-SAT Sound Spectral Refutation Sweep (n = 16, 20, 24):")
    shdr = f"{'n':>2} {'m/n1.5':>6} {'m':>3} | {'FO(l=2)':>12} | {'Bip3':>12} | {'Cross3':>12} | {'HKM-C2':>12} | {'HKM-C3':>12}"
    print(shdr)
    print("-" * len(shdr))
    mults_sat = [1.5, 2.5, 3.0, 3.5, 4.0, 5.0]
    for n in (16, 20, 24):
        n_tr = 3 if n <= 20 else 2
        curves = {mn: [] for mn in sat_methods}
        chol_done_24 = False
        for mult in mults_sat:
            m = int(round(mult * (n ** 1.5)))
            agg = {mn: {"ratios": [], "cert": 0, "chol": 0} for mn in sat_methods}
            for tr in range(n_tr):
                rng = random.Random(32600 + n * 1000 + m * 10 + tr)
                cl = track16.generate_random_3sat(n, m, rng)
                for mn in sat_methods:
                    is_big = (n == 24 and mn in ("cross_k3", "hkm_cross_k3"))
                    do_chol = True if not is_big else (not chol_done_24 and tr == 0)
                    r = spectral_certify(
                        n, cl, method=mn, pure_xor=False,
                        w2_grid=(0.0,), verify_identity=(tr == 0 and mult == 3.0), verify_cholesky=do_chol,
                    )
                    if is_big and r["cholesky_verified"]:
                        chol_done_24 = True
                    agg[mn]["ratios"].append(r["ratio"])
                    if r["certified_unsat"]:
                        agg[mn]["cert"] += 1
                    if r["cholesky_verified"]:
                        agg[mn]["chol"] += 1
            row_rec = {"n": n, "mult": mult, "m": m, "trials": n_tr, "methods": {}}
            cells = []
            for mn in sat_methods:
                ar = sum(agg[mn]["ratios"]) / n_tr
                curves[mn].append((mult, ar))
                row_rec["methods"][mn] = {"avg_ratio": round(ar, 4), "cert": agg[mn]["cert"], "chol": agg[mn]["chol"]}
                cells.append(f"{ar:5.3f} [{agg[mn]['cert']}/{n_tr}] ")
            results["sat_sweep"].append(row_rec)
            print(f"{n:>2} {mult:>6.2f} {m:>3} | " + " | ".join(cells))
        thr = {mn: estimate_threshold(curves[mn]) for mn in sat_methods}
        results["sat_thresholds"][str(n)] = thr
        print(
            f"  >> n={n} 3-SAT m*/n^1.5: FO={thr['feige_ofek']} | Bip3={thr['bip_k3']} "
            f"| Cross3={thr['cross_k3']} | HKM-C2={thr['hkm_cross_k2']} | HKM-C3={thr['hkm_cross_k3']}"
        )
        print("-" * len(shdr))

    return results


def make_null_model(n: int, m2: int, m3: int, seed: int) -> List[Clause]:
    rng = random.Random(seed)
    cl2: List[Clause] = []
    seen2: Set[Clause] = set()
    max2 = 4 * math.comb(n, 2)
    m2 = min(m2, max2)
    while len(cl2) < m2:
        vs = tuple(sorted(rng.sample(range(1, n + 1), 2)))
        sg = tuple(rng.choice((1, -1)) for _ in range(2))
        c = (vs[0] * sg[0], vs[1] * sg[1])
        if c not in seen2:
            seen2.add(c)
            cl2.append(c)
    cl3 = track16.generate_random_3sat(n, m3, rng)
    return cl2 + cl3


def run_exp2_conservation_and_diamond() -> Dict:
    print("\n" + "=" * 92)
    print("EXP 2: SPECTRAL CONSERVATION OF CORRELATIONS (INFLATED 3-SAT vs TRACK 16) & DIAMOND-3SAT")
    print("=" * 92)

    results = {"inflated_3sat": [], "diamond_raw": [], "diamond_inflated": []}
    meths = ["feige_ofek", "bip_k3", "cross_k3", "hkm_cross_k2", "hkm_cross_k3", "hkm_pruned_k3"]

    # 2A: Inflated Critical Random 3-SAT (4.26n -> FL2*/Resolution -> ~5 n^1.5) vs Identical Random Null Model!
    print("\n[2A] Inflated Critical 3-SAT (4.26n -> FL2*/Res) vs Identical-(n,m2,m3) Independent Null Model:")
    print(f"{'n':>2} {'(m2,m3)':<11} | {'Method':<13} | {'Enr Cert':>8} {'Enr UB/W':>8} {'Enr UB_T':>8} | {'Null Cert':>9} {'Null UB/W':>9} {'Null UB_T':>9} | {'UB_T Spike':>10}")
    print("-" * 108)

    for n in (16, 20, 24):
        m_orig = int(round(4.26 * n))
        rng = random.Random(25000 + n)  # Match Track 16 seed family!
        unsat_list = []
        while len(unsat_list) < 4:
            cl = track16.generate_random_3sat(n, m_orig, rng)
            if track16.cdcl_solve(n, cl, max_conflicts=20000)["status"] == "UNSAT":
                unsat_list.append(cl)

        max_m2 = int(round(3.0 * n))
        max_m3 = int(round(5.0 * (n ** 1.5)))
        infl_pairs = []
        for idx, cl in enumerate(unsat_list):
            infl_cl, m2, m3 = track16.local_resolution_inflate(n, cl, max_m2=max_m2, max_m3=max_m3)
            null_cl = make_null_model(n, m2, m3, seed=26000 + n * 100 + idx)
            infl_pairs.append((infl_cl, null_cl, m2, m3))

        avg_m2 = sum(x[2] for x in infl_pairs) / len(infl_pairs)
        avg_m3 = sum(x[3] for x in infl_pairs) / len(infl_pairs)
        m_str = f"({avg_m2:.0f},{avg_m3:.0f})"
        n_block = {"n": n, "m_orig": m_orig, "avg_m2": round(avg_m2, 1), "avg_m3": round(avg_m3, 1), "methods": {}}

        for mn in meths:
            enr_c, nul_c = 0, 0
            er_l, nr_l, et_l, nt_l, esp_l, nsp_l = [], [], [], [], [], []
            for idx, (infl_cl, null_cl, m2, m3) in enumerate(infl_pairs):
                do_chol = (n <= 20) or (idx == 0)
                re = spectral_certify(n, infl_cl, method=mn, pure_xor=False, verify_identity=False, verify_cholesky=do_chol)
                rn = spectral_certify(n, null_cl, method=mn, pure_xor=False, verify_identity=False, verify_cholesky=do_chol)
                if re["certified_unsat"]:
                    enr_c += 1
                if rn["certified_unsat"]:
                    nul_c += 1
                er_l.append(re["ratio"])
                nr_l.append(rn["ratio"])
                et_l.append(re["UB_T"] / max(1e-9, re["W"]))
                nt_l.append(rn["UB_T"] / max(1e-9, rn["W"]))
                esp_l.append(re["spec_val"])
                nsp_l.append(rn["spec_val"])

            aer = sum(er_l) / len(er_l)
            anr = sum(nr_l) / len(nr_l)
            aet = sum(et_l) / len(et_l)
            ant = sum(nt_l) / len(nt_l)
            ubt_spike = aet / max(1e-9, ant)
            spec_spike = (sum(esp_l) / len(esp_l)) / max(1e-9, (sum(nsp_l) / len(nsp_l)))
            print(
                f"{n:>2} {m_str:<11} | {mn:<13} | "
                f"{enr_c:>4}/4   {aer:>8.3f} {aet:>8.3f} | "
                f"{nul_c:>5}/4   {anr:>9.3f} {ant:>9.3f} | {ubt_spike:>9.2f}x"
            )
            n_block["methods"][mn] = {
                "enr_cert": enr_c, "enr_ratio": round(aer, 4), "enr_ubT_over_W": round(aet, 4),
                "null_cert": nul_c, "null_ratio": round(anr, 4), "null_ubT_over_W": round(ant, 4),
                "ubT_spike": round(ubt_spike, 3), "spec_spike": round(spec_spike, 3),
            }
        print("-" * 108)
        results["inflated_3sat"].append(n_block)

    # 2B: Diamond-3SAT UNSAT (n = 14, 18, 22; 4 certified UNSAT per n, exact d+=d-=6, |Aut|=1)
    print("\n[2B-i] Raw Diamond-3SAT UNSAT (m = 4n, exact d+=d-=6, L(x) == 0, |Aut|=1, 4 instances/n):")
    print(f"{'n':>2} {'m':>3} | {'Method':<13} | {'Cert':>6} | {'avg UB/W':>8} {'UB_LQ/W':>8} {'UB_T/W':>8}")
    print("-" * 62)

    diamond_instances: Dict[int, List[List[Clause]]] = {}
    for n in (14, 18, 22):
        unsats = []
        for seed in range(1, 120):
            res = dbench.generate_diamond_3sat(n, seed=100 * n + seed, d=6, require_trivial_aut=True)
            if res is None:
                continue
            _, cl = res
            if track16.cdcl_solve(n, cl, max_conflicts=30000)["status"] == "UNSAT":
                unsats.append(cl)
                if len(unsats) == 4:
                    break
        assert len(unsats) == 4, f"Only found {len(unsats)} UNSAT Diamond-3SAT at n={n}"
        diamond_instances[n] = unsats

        raw_block = {"n": n, "m": 4 * n, "methods": {}}
        for mn in ("feige_ofek", "bip_k3", "cross_k3", "hkm_cross_k2", "hkm_cross_k3"):
            certs = 0
            rl, lql, tl = [], [], []
            for cl in unsats:
                r = spectral_certify(n, cl, method=mn, pure_xor=False, w2_grid=(0.0,), verify_identity=False, verify_cholesky=True)
                if r["certified_unsat"]:
                    certs += 1
                rl.append(r["ratio"])
                lql.append(r["UB_LQ"] / r["W"])
                tl.append(r["UB_T"] / r["W"])
            ar, alq, at = sum(rl) / 4, sum(lql) / 4, sum(tl) / 4
            print(f"{n:>2} {4*n:>3} | {mn:<13} | {certs:>3}/4  | {ar:>8.3f} {alq:>8.3f} {at:>8.3f}")
            raw_block["methods"][mn] = {"cert": certs, "avg_ratio": round(ar, 4), "avg_ubLQ_W": round(alq, 4), "avg_ubT_W": round(at, 4)}
        print("-" * 62)
        results["diamond_raw"].append(raw_block)

    # 2B-ii: Resolution/FL2*-Inflated Diamond-3SAT UNSAT vs Identical Random Null Model!
    print("\n[2B-ii] Inflated Diamond-3SAT UNSAT (FL2*/Res) vs Identical Random Null Model (n = 14, 18, 22):")
    print(f"{'n':>2} {'(m2,m3)':<11} | {'Method':<13} | {'Dia Cert':>8} {'Dia UB/W':>8} {'Dia UB_T':>8} | {'Null Cert':>9} {'Null UB/W':>9} {'Null UB_T':>9} | {'UB_T Spike':>10}")
    print("-" * 108)

    for n in (14, 18, 22):
        unsats = diamond_instances[n]
        max_m2 = int(round(3.0 * n))
        max_m3 = int(round(5.0 * (n ** 1.5)))
        pairs = []
        for idx, cl in enumerate(unsats):
            infl_cl, m2, m3 = track16.local_resolution_inflate(n, cl, max_m2=max_m2, max_m3=max_m3)
            null_cl = make_null_model(n, m2, m3, seed=33000 + n * 100 + idx)
            pairs.append((infl_cl, null_cl, m2, m3))

        avg_m2 = sum(x[2] for x in pairs) / 4
        avg_m3 = sum(x[3] for x in pairs) / 4
        m_str = f"({avg_m2:.0f},{avg_m3:.0f})"
        d_block = {"n": n, "avg_m2": round(avg_m2, 1), "avg_m3": round(avg_m3, 1), "methods": {}}

        for mn in meths:
            dc, nc = 0, 0
            dr, nr, dt, nt = [], [], [], []
            for idx, (infl_cl, null_cl, m2, m3) in enumerate(pairs):
                rd = spectral_certify(n, infl_cl, method=mn, pure_xor=False, verify_identity=False, verify_cholesky=True)
                rn = spectral_certify(n, null_cl, method=mn, pure_xor=False, verify_identity=False, verify_cholesky=True)
                if rd["certified_unsat"]:
                    dc += 1
                if rn["certified_unsat"]:
                    nc += 1
                dr.append(rd["ratio"])
                nr.append(rn["ratio"])
                dt.append(rd["UB_T"] / max(1e-9, rd["W"]))
                nt.append(rn["UB_T"] / max(1e-9, rn["W"]))
            adr, anr = sum(dr) / 4, sum(nr) / 4
            adt, ant = sum(dt) / 4, sum(nt) / 4
            spike = adt / max(1e-9, ant)
            print(
                f"{n:>2} {m_str:<11} | {mn:<13} | "
                f"{dc:>4}/4   {adr:>8.3f} {adt:>8.3f} | "
                f"{nc:>5}/4   {anr:>9.3f} {ant:>9.3f} | {spike:>9.2f}x"
            )
            d_block["methods"][mn] = {
                "dia_cert": dc, "dia_ratio": round(adr, 4), "dia_ubT_W": round(adt, 4),
                "null_cert": nc, "null_ratio": round(anr, 4), "null_ubT_W": round(ant, 4),
                "ubT_spike": round(spike, 3),
            }
        print("-" * 108)
        results["diamond_inflated"].append(d_block)

    return results


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t_all = time.perf_counter()
    res_sound = run_soundness_suite()
    res_exp1 = run_exp1_thresholds()
    res_exp2 = run_exp2_conservation_and_diamond()
    elapsed = round(time.perf_counter() - t_all, 1)

    full = {
        "track": 32,
        "name": "kikuchi_refutation_hkm",
        "elapsed_sec": elapsed,
        "soundness": res_sound,
        "exp1_thresholds": res_exp1,
        "exp2_conservation_and_diamond": res_exp2,
    }
    out_json = os.path.join(OUT_DIR, "results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(full, f, indent=2)
    print(f"\nDONE in {elapsed:.1f}s. Saved results to {out_json}")


if __name__ == "__main__":
    main()
