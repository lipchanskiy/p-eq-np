#!/usr/bin/env python3
"""
Track 61 (Chapter 09_cross_track_hybrids, Hypothesis G37 — Cocktail 4):
Signed-PCA Dimension Reduction (Track 54) x M04 RefractoryApoptosis (Track 23)
/ 4D Quat-Div (Track 26) / WalkSAT.

Pure Python 3 standard library only (zero numpy/scipy/z3/cvxpy).
All paths are strictly relative to os.path.dirname(os.path.abspath(__file__)).

Anti-Mirage Protocol:
  - 100% clause-by-clause verification of every reported SAT model (db.verify_model).
  - 0% false SAT soundness gate on UNSAT benchmarks (Diamond-UNSAT, Grotzsch M4, Tseitin-Prism-UNSAT).
  - Equal total budget comparison BOTH by work-equivalent flips/steps (deducting Phase 1 probes)
    AND by strict equal wall-clock time INCLUDING Jacobi Signed-PCA eigendecomposition cost!
  - Exact two-sided Sign Test & McNemar binomial p-values (math.comb) on paired instances.
  - Explicit detection and clean automatic fallback on Tseitin-Prism where W == 0 identically.
"""

from __future__ import annotations

import itertools
import json
import math
import multiprocessing as mp
import os
import random
import statistics
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "02_logic_and_synthesis", "evo_beyond_resolution"))
import diamond_bench as db

Clause = Tuple[int, ...]
FlatClause = Tuple[Tuple[int, float], ...]


# ============================================================================
# 0. EXACT STATISTICS, BENCHMARKS & SPECTRAL LINEAR ALGEBRA
# ============================================================================

def sign_test_pvalue(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign test p-value."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(1 << n)
    return min(1.0, 2.0 * tail)


def mcnemar_pvalue(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial test p-value for paired binary outcomes."""
    return sign_test_pvalue(b, c)


def pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    dx = math.sqrt(sum((xs[i] - mx) ** 2 for i in range(n)))
    dy = math.sqrt(sum((ys[i] - my) ** 2 for i in range(n)))
    if dx < 1e-15 or dy < 1e-15:
        return 0.0
    return num / (dx * dy)


def flatten_clauses(clauses: Sequence[Clause]) -> List[FlatClause]:
    return [tuple((abs(l) - 1, 1.0 if l > 0 else -1.0) for l in c) for c in clauses]


def build_var_occ(n: int, clauses: Sequence[Clause]) -> List[List[Tuple[int, int]]]:
    occ: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    for ci, c in enumerate(clauses):
        for l in c:
            occ[abs(l) - 1].append((ci, 1 if l > 0 else -1))
    return occ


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


def min_hamming_to_solutions(bits: Sequence[int], solutions: Sequence[Tuple[int, ...]]) -> int:
    best = len(bits)
    for sol in solutions:
        d = 0
        for a, b in zip(bits, sol):
            if a != b:
                d += 1
        if d < best:
            best = d
    return best


def generate_3regular_prism_graph(num_vertices: int) -> List[Tuple[int, int]]:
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


def generate_2sat(n: int, m: int, seed: int) -> Tuple[int, List[Clause]]:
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
        if r.status == "SAT":
            assert r.model is not None and db.verify_model(cls, r.model)
            return n, cls


def generate_random_3col_sat(num_v: int, num_e: int, seed: int) -> Tuple[int, List[Clause]]:
    """Generate genuine random 3-colorable graph CNF (3*num_v vars, verified SAT by CDCL)."""
    sd = seed
    while True:
        rng = random.Random(sd)
        sd += 1
        all_edges = [(u, v) for u in range(num_v) for v in range(u + 1, num_v)]
        edges = rng.sample(all_edges, num_e)
        clauses: List[Clause] = []
        for v in range(num_v):
            v0, v1, v2 = 3 * v + 1, 3 * v + 2, 3 * v + 3
            clauses.append((v0, v1, v2))
            clauses.append((-v0, -v1))
            clauses.append((-v0, -v2))
            clauses.append((-v1, -v2))
        for u, v in edges:
            for c in range(3):
                clauses.append((-(3 * u + c + 1), -(3 * v + c + 1)))
        cls = db.canonicalize_clauses(clauses)
        r = db.solve_cdcl_2wl(3 * num_v, cls, max_conflicts=50000, timeout_sec=5.0)
        if r.status == "SAT":
            assert r.model is not None and db.verify_model(cls, r.model)
            return 3 * num_v, cls


def enumerate_solutions(
    n: int, clauses: Sequence[Clause], max_solutions: int = 12
) -> Tuple[List[Tuple[int, ...]], bool]:
    """Enumerate verified boolean solutions via CDCL blocking clauses."""
    work = list(clauses)
    sols: List[Tuple[int, ...]] = []
    while len(sols) < max_solutions:
        r = db.solve_cdcl_2wl(n, work, max_conflicts=150000, timeout_sec=3.0)
        if r.status != "SAT":
            return sols, True
        assert r.model is not None and db.verify_model(clauses, r.model)
        bits = tuple(1 if r.model.get(v, False) else 0 for v in range(1, n + 1))
        sols.append(bits)
        blk = tuple(-v if bits[v - 1] == 1 else v for v in range(1, n + 1))
        work.append(blk)
    r_extra = db.solve_cdcl_2wl(n, work, max_conflicts=100000, timeout_sec=2.0)
    return sols, (r_extra.status == "UNSAT")


def _worker_diamond_gen(args: Tuple[int, int, int]) -> Tuple[int, str, Optional[List[Clause]]]:
    n, sd, d = args
    res = db.generate_diamond_3sat(n, sd, d=d, require_trivial_aut=False)
    if res is None:
        return sd, "NONE", None
    nv, cls = res
    r = db.solve_cdcl_2wl(nv, cls, max_conflicts=200000, timeout_sec=8.0)
    if r.status == "SAT":
        assert r.model is not None and db.verify_model(cls, r.model)
        if db.has_trivial_automorphism(nv, cls):
            return sd, "SAT", cls
        return sd, "AUT", None
    if r.status == "UNSAT":
        if db.has_trivial_automorphism(nv, cls):
            return sd, "UNSAT", cls
        return sd, "AUT", None
    return sd, "UNK", None


def collect_diamond_parallel(
    pool: Any, n: int, n_sat: int, n_unsat: int, seed_start: int, d: int = 6
) -> Tuple[List[Tuple[int, List[Clause]]], List[Tuple[int, List[Clause]]]]:
    sats: List[Tuple[int, List[Clause]]] = []
    unsats: List[Tuple[int, List[Clause]]] = []
    sd = seed_start
    batch = 64
    while len(sats) < n_sat or len(unsats) < n_unsat:
        jobs = [(n, sd + i, d) for i in range(batch)]
        sd += batch
        for seed_i, st, cls in pool.map(_worker_diamond_gen, jobs):
            if st == "SAT" and len(sats) < n_sat and cls is not None:
                sats.append((seed_i, cls))
            elif st == "UNSAT" and len(unsats) < n_unsat and cls is not None:
                unsats.append((seed_i, cls))
    return sats, unsats


# --- Exact Symmetric Spectral Primitives (Track 54 identical definitions) ---

def build_cnf_matrices(n: int, flat: Sequence[FlatClause]) -> Tuple[List[List[float]], List[List[float]]]:
    """
    Exact Track 54 CNF structure matrices:
      W: signed pairwise coupling matrix (W_ij -= w_c * s_i * s_j; max x^T W x encourages SAT)
      L: unsigned co-occurrence graph Laplacian (L = D - A)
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
                val = -wt * sa * sb
                W[ia][ib] += val
                W[ib][ia] += val
                A[ia][ib] += 1.0
                A[ib][ia] += 1.0
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        L[i][i] = sum(A[i])
        for j in range(n):
            if i != j:
                L[i][j] = -A[i][j]
    return W, L


def jacobi_eig_sym(
    A_in: Sequence[Sequence[float]], tol: float = 1e-10, max_sweeps: int = 60
) -> Tuple[List[float], List[List[float]]]:
    """Exact cyclic Jacobi symmetric eigensolver. Returns (evals_desc, eigvecs_rows_desc)."""
    n = len(A_in)
    A = [list(row) for row in A_in]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n - 1):
            Ap = A[p]
            for q in range(p + 1, n):
                apq = Ap[q]
                aapq = abs(apq)
                if aapq > max_off:
                    max_off = aapq
                if aapq <= tol:
                    continue
                app = Ap[p]
                aqq = A[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 / (tau + math.sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + math.sqrt(1.0 + tau * tau)))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                Ap[p] = app - t * apq
                A[q][q] = aqq + t * apq
                Ap[q] = 0.0
                A[q][p] = 0.0
                Aq = A[q]
                for r in range(n):
                    if r != p and r != q:
                        arp = Ap[r]
                        arq = Aq[r]
                        nrp = c * arp - s * arq
                        nrq = s * arp + c * arq
                        Ap[r] = A[r][p] = nrp
                        Aq[r] = A[r][q] = nrq
                for r in range(n):
                    Vr = V[r]
                    vrp = Vr[p]
                    vrq = Vr[q]
                    Vr[p] = c * vrp - s * vrq
                    Vr[q] = s * vrp + c * vrq
        if max_off <= tol:
            break
    pairs = [(A[i][i], [V[r][i] for r in range(n)]) for i in range(n)]
    pairs.sort(key=lambda x: x[0], reverse=True)
    return [p[0] for p in pairs], [p[1] for p in pairs]


def block_power_top_k(
    W: Sequence[Sequence[float]], k: int, n_iters: int = 18, seed: int = 123
) -> List[List[float]]:
    """
    Fast sparse shifted Block Power / Subspace Iteration for top-k eigenvectors of symmetric W.
    Shifts W_s = W + shift * I (shift = Gershgorin bound) so largest algebraic eigenvalues dominate!
    Cost: O(k * nnz(W) * n_iters) instead of O(n^3) full Jacobi.
    """
    n = len(W)
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    shift = 0.0
    for i in range(n):
        row_abs = 0.0
        Wi = W[i]
        for j in range(n):
            v = Wi[j]
            if abs(v) > 1e-12:
                adj[i].append((j, v))
                row_abs += abs(v)
        if row_abs > shift:
            shift = row_abs
    shift += 1.0

    rng = random.Random(seed)
    Q = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(k)]

    def orthonormalize(M: List[List[float]]) -> None:
        for r in range(len(M)):
            vr = M[r]
            for prev in range(r):
                vp = M[prev]
                dot = sum(vr[i] * vp[i] for i in range(n))
                for i in range(n):
                    vr[i] -= dot * vp[i]
            nrm = math.sqrt(sum(x * x for x in vr))
            if nrm > 1e-12:
                inv = 1.0 / nrm
                for i in range(n):
                    vr[i] *= inv

    orthonormalize(Q)
    for _ in range(n_iters):
        Z = [[0.0] * n for _ in range(k)]
        for r in range(k):
            qr = Q[r]
            zr = Z[r]
            for i in range(n):
                acc = shift * qr[i]
                for j, w_ij in adj[i]:
                    acc += w_ij * qr[j]
                zr[i] = acc
        orthonormalize(Z)
        Q = Z
    return Q


def compute_signed_pca(
    n: int, flat: Sequence[FlatClause], method: str = "jacobi", k_only: Optional[int] = None
) -> Tuple[Optional[List[List[float]]], Optional[List[float]], bool, float]:
    """
    Build Signed-PCA basis from signed coupling matrix W.
    Returns (basis_rows_desc, evals_desc, is_fallback_zero_W, elapsed_ms).
    Automatically detects W == 0 (e.g. Tseitin-Prism XOR cancellation) in O(m) time!
    """
    t0 = time.perf_counter()
    W, _ = build_cnf_matrices(n, flat)
    max_w = max(abs(W[i][j]) for i in range(n) for j in range(n))
    if max_w < 1e-12:
        return None, None, True, (time.perf_counter() - t0) * 1000.0
    if method == "jacobi":
        evals, vecs = jacobi_eig_sym(W)
        return vecs, evals, False, (time.perf_counter() - t0) * 1000.0
    elif method == "block_power":
        assert k_only is not None
        vecs = block_power_top_k(W, k_only, n_iters=22, seed=101 + n)
        return vecs, None, False, (time.perf_counter() - t0) * 1000.0
    raise ValueError(method)


def compute_lap_pca(n: int, flat: Sequence[FlatClause]) -> Tuple[List[List[float]], float]:
    """Build Lap-PCA basis (lowest non-constant Fiedler eigenvectors of unsigned L = D - A)."""
    t0 = time.perf_counter()
    _, L = build_cnf_matrices(n, flat)
    evals, vecs = jacobi_eig_sym(L)
    ordered = list(reversed(list(zip(evals, vecs))))
    non_const = [v for ev, v in ordered if ev > 1e-9]
    const_v = [v for ev, v in ordered if ev <= 1e-9]
    return non_const + const_v, (time.perf_counter() - t0) * 1000.0


# ============================================================================
# 1. PHASE 1 WARM-START SAMPLERS (RANDOM, LAP-PCA, SIGNED-PCA, SIGNED-PCA-GRAD)
# ============================================================================

def warmstart_random(
    n: int, flat: Sequence[FlatClause], clauses: Sequence[Clause], budget: int, rng: random.Random
) -> Tuple[List[int], int, int]:
    best_bits = [rng.randint(0, 1) for _ in range(n)]
    best_v = count_unsat_bits(flat, best_bits)
    evals = 1
    if best_v == 0:
        assert verify_bits(clauses, best_bits)
        return best_bits, 0, evals
    for _ in range(budget - 1):
        bits = [rng.randint(0, 1) for _ in range(n)]
        v = count_unsat_bits(flat, bits)
        evals += 1
        if v < best_v:
            best_v = v
            best_bits = bits
            if v == 0:
                assert verify_bits(clauses, best_bits)
                return best_bits, 0, evals
    return best_bits, best_v, evals


def warmstart_subspace_sample(
    n: int,
    flat: Sequence[FlatClause],
    clauses: Sequence[Clause],
    basis_k: Optional[Sequence[Sequence[float]]],
    budget: int,
    rng: random.Random,
) -> Tuple[List[int], int, int, bool]:
    """
    Sample y in R^k (plus deterministic +/- top eigenvector probes), project x = sign(P^T y),
    return (best_bits, best_v, evals_used, used_fallback).
    If basis_k is None (W == 0, e.g. Tseitin), cleanly falls back to random sampling.
    """
    if basis_k is None or len(basis_k) == 0:
        bits, bv, ev = warmstart_random(n, flat, clauses, budget, rng)
        return bits, bv, ev, True

    k = len(basis_k)
    best_bits: List[int] = []
    best_v = len(flat) + 1
    evals = 0

    # Deterministic +/- first eigenvector probes (often strong global bias)
    for sgn0 in (1.0, -1.0):
        if evals >= budget:
            break
        v0 = basis_k[0]
        bits = [1 if (sgn0 * v0[i]) >= 0.0 else 0 for i in range(n)]
        vv = count_unsat_bits(flat, bits)
        evals += 1
        if vv < best_v:
            best_v = vv
            best_bits = bits
            if vv == 0:
                assert verify_bits(clauses, best_bits)
                return best_bits, 0, evals, False

    while evals < budget:
        y = [rng.gauss(0.0, 1.0) for _ in range(k)]
        bits = [0] * n
        for i in range(n):
            acc = 0.0
            for r in range(k):
                acc += y[r] * basis_k[r][i]
            bits[i] = 1 if acc >= 0.0 else 0
        vv = count_unsat_bits(flat, bits)
        evals += 1
        if vv < best_v:
            best_v = vv
            best_bits = bits
            if vv == 0:
                assert verify_bits(clauses, best_bits)
                return best_bits, 0, evals, False

    return best_bits, best_v, evals, False


def eval_subspace_tanh_energy_grad(
    y: Sequence[float],
    P: Sequence[Sequence[float]],
    flat: Sequence[FlatClause],
    weights: Optional[Sequence[float]] = None,
    gamma: float = 2.0,
) -> Tuple[float, List[float], List[float], List[float]]:
    """
    Smooth clause energy in compressed R^k subspace:
      z_i = gamma * sum_r P[r][i] * y[r],  s_i = tanh(z_i) in (-1, 1)
      E_c = (prod_{(i, sgn) in c} (1 - sgn * s_i)/2)^2.
    Returns (e_cl, grad_y, s_vec, cl_es).
    """
    k = len(P)
    n = len(P[0])
    s = [0.0] * n
    ds = [0.0] * n
    for i in range(n):
        acc = 0.0
        for r in range(k):
            acc += P[r][i] * y[r]
        th = math.tanh(gamma * acc)
        s[i] = th
        ds[i] = gamma * (1.0 - th * th)

    gs = [0.0] * n
    e_cl = 0.0
    cl_es = [0.0] * len(flat)
    for ci, cl in enumerate(flat):
        kc = len(cl)
        a = [0.5 * (1.0 - sgn * s[idx]) for idx, sgn in cl]
        prod_all = 1.0
        for val in a:
            prod_all *= val
        ec = prod_all * prod_all
        cl_es[ci] = ec
        e_cl += ec
        w = 1.0 if weights is None else weights[ci]
        if prod_all > 0.0:
            for j in range(kc):
                idx, sgn = cl[j]
                p_other = 1.0
                for q in range(kc):
                    if q != j:
                        p_other *= a[q]
                gs[idx] += w * (-sgn * prod_all * p_other)

    gy = [0.0] * k
    for i in range(n):
        g_zi = gs[i] * ds[i]
        if g_zi != 0.0:
            for r in range(k):
                gy[r] += g_zi * P[r][i]
    return e_cl, gy, s, cl_es


def warmstart_signed_pca_grad(
    n: int,
    flat: Sequence[FlatClause],
    clauses: Sequence[Clause],
    basis_k: Optional[Sequence[Sequence[float]]],
    budget_steps: int,
    rng: random.Random,
) -> Tuple[List[int], int, int, bool]:
    """
    Phase 1 continuous gradient search in compressed R^k Signed-PCA subspace,
    evaluating rounded sign(P^T y) at every step (at most budget_steps steps).
    """
    if basis_k is None or len(basis_k) == 0:
        bits, bv, ev = warmstart_random(n, flat, clauses, budget_steps, rng)
        return bits, bv, ev, True

    k = len(basis_k)
    m = len(flat)
    gamma = math.sqrt(float(n) / max(1, k))
    restarts = 2 if budget_steps >= 20 else 1
    per_r = max(1, budget_steps // restarts)

    best_bits = [0] * n
    best_v = m + 1
    evals = 0

    for _ in range(restarts):
        y = [rng.gauss(0.0, 0.7) for _ in range(k)]
        vel = [0.0] * k
        w = [1.0] * m
        for _st in range(per_r):
            if evals >= budget_steps:
                break
            _, gy, s, cl_es = eval_subspace_tanh_energy_grad(y, basis_k, flat, w, gamma=gamma)
            bits = [1 if s[i] >= 0.0 else 0 for i in range(n)]
            vv = count_unsat_bits(flat, bits)
            evals += 1
            if vv < best_v:
                best_v = vv
                best_bits = bits
                if vv == 0:
                    assert verify_bits(clauses, best_bits)
                    return best_bits, 0, evals, False
            gnorm = math.sqrt(sum(g * g for g in gy))
            lr = 0.45 / (1.0 + 0.35 * gnorm)
            for r in range(k):
                vel[r] = 0.70 * vel[r] - lr * gy[r]
                y[r] += vel[r]
            # Normalize y gently if it explodes
            yn = math.sqrt(sum(v * v for v in y))
            if yn > 4.0 * math.sqrt(k):
                sc = (4.0 * math.sqrt(k)) / yn
                for r in range(k):
                    y[r] *= sc
            # Mild dynamic weights
            mean_w = 0.0
            for ci in range(m):
                w[ci] = min(15.0, w[ci] * (1.0 + 0.5 * cl_es[ci]) * 0.99 + 0.01)
                mean_w += w[ci]
            inv = m / (mean_w + 1e-12)
            for ci in range(m):
                w[ci] *= inv

    return best_bits, best_v, evals, False


# ============================================================================
# 2. FULL SOLVERS: WALKSAT, M04 (TRACK 23), 4D QUAT-DIV (TRACK 26), kD QUAT-DIV
# ============================================================================

def _init_unsat_state(clauses: Sequence[Clause], assign: Sequence[int]) -> Tuple[List[int], List[int], List[int]]:
    m = len(clauses)
    sat_cnt = [0] * m
    unsat: List[int] = []
    pos_u = [-1] * m
    for ci, c in enumerate(clauses):
        cnt = 0
        for l in c:
            v = abs(l) - 1
            if (l > 0 and assign[v] == 1) or (l < 0 and assign[v] == 0):
                cnt += 1
        sat_cnt[ci] = cnt
        if cnt == 0:
            pos_u[ci] = len(unsat)
            unsat.append(ci)
    return sat_cnt, unsat, pos_u


def run_walksat(
    n: int,
    clauses: Sequence[Clause],
    occ: Sequence[Sequence[Tuple[int, int]]],
    max_flips: int,
    seed: int,
    init_assign: Optional[Sequence[int]] = None,
    p_noise: float = 0.40,
    deadline: Optional[float] = None,
    restart_every: int = 0,
    trace_solutions: Optional[Sequence[Tuple[int, ...]]] = None,
) -> Dict[str, Any]:
    """Canonical Track 23 WalkSAT with optional warm-start, wall-clock deadline, and trajectory stats."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    assign = list(init_assign) if init_assign is not None else [rng.randint(0, 1) for _ in range(n)]
    init_copy = list(assign)
    sat_cnt, unsat, pos_u = _init_unsat_state(clauses, assign)
    v0 = len(unsat)
    max_v_seen = v0
    min_v_seen = v0
    init_dh = min_hamming_to_solutions(assign, trace_solutions) if trace_solutions else -1

    def flip_v(v: int) -> None:
        ov = assign[v]
        assign[v] = 1 - ov
        for ci, sgn in occ[v]:
            was = (sgn == 1 and ov == 1) or (sgn == -1 and ov == 0)
            if was:
                sat_cnt[ci] -= 1
                if sat_cnt[ci] == 0:
                    pos_u[ci] = len(unsat)
                    unsat.append(ci)
            else:
                if sat_cnt[ci] == 0:
                    p = pos_u[ci]
                    last = unsat.pop()
                    if p < len(unsat):
                        unsat[p] = last
                        pos_u[last] = p
                    pos_u[ci] = -1
                sat_cnt[ci] += 1

    fl = 0
    while fl < max_flips:
        u_len = len(unsat)
        if u_len == 0:
            assert verify_bits(clauses, assign)
            dh_moved = sum(1 for a, b in zip(init_copy, assign) if a != b)
            return {
                "solved": True, "flips": fl, "ms": (time.perf_counter() - t0) * 1000.0,
                "v0": v0, "min_v": 0, "max_v_barrier": max_v_seen - v0,
                "init_dh": init_dh, "dh_moved": dh_moved,
            }
        if u_len > max_v_seen:
            max_v_seen = u_len
        if u_len < min_v_seen:
            min_v_seen = u_len
        if deadline is not None and (fl & 63) == 0 and time.perf_counter() >= deadline:
            break
        if restart_every > 0 and fl > 0 and (fl % restart_every) == 0:
            assign = [rng.randint(0, 1) for _ in range(n)]
            sat_cnt, unsat, pos_u = _init_unsat_state(clauses, assign)
            continue

        ci = unsat[rng.randrange(u_len)]
        c = clauses[ci]
        best_v = -1
        best_brk = 10**9
        zero_vs: List[int] = []
        for l in c:
            v = abs(l) - 1
            cur = assign[v]
            brk = 0
            for cj, sgn in occ[v]:
                if sat_cnt[cj] == 1 and ((sgn == 1 and cur == 1) or (sgn == -1 and cur == 0)):
                    brk += 1
            if brk == 0:
                zero_vs.append(v)
            if brk < best_brk:
                best_brk = brk
                best_v = v
        if zero_vs:
            v_pick = zero_vs[rng.randrange(len(zero_vs))]
        elif rng.random() < p_noise:
            v_pick = abs(c[rng.randrange(len(c))]) - 1
        else:
            v_pick = best_v
        flip_v(v_pick)
        fl += 1

    if not unsat:
        assert verify_bits(clauses, assign)
        dh_moved = sum(1 for a, b in zip(init_copy, assign) if a != b)
        return {
            "solved": True, "flips": fl, "ms": (time.perf_counter() - t0) * 1000.0,
            "v0": v0, "min_v": 0, "max_v_barrier": max_v_seen - v0,
            "init_dh": init_dh, "dh_moved": dh_moved,
        }
    return {
        "solved": False, "flips": fl, "ms": (time.perf_counter() - t0) * 1000.0,
        "v0": v0, "min_v": min_v_seen, "max_v_barrier": max_v_seen - v0,
        "init_dh": init_dh, "dh_moved": -1,
    }


def run_m04(
    n: int,
    clauses: Sequence[Clause],
    occ: Sequence[Sequence[Tuple[int, int]]],
    max_flips: int,
    seed: int,
    init_assign: Optional[Sequence[int]] = None,
    deadline: Optional[float] = None,
    restart_every: int = 0,
    restart_basis: Optional[Sequence[Sequence[float]]] = None,
    flat: Optional[Sequence[FlatClause]] = None,
    restart_probes: int = 12,
    trace_solutions: Optional[Sequence[Tuple[int, ...]]] = None,
) -> Dict[str, Any]:
    """
    Canonical Track 23 M04_RefractoryApoptosis (exact hyperparams: tau_ref=max(3,n//7),
    apoptosis threshold=18.0, top-of-3 weighted unsat clause, noise=0.08).
    Supports optional warm-start, periodic random or Signed-PCA restarts (deducting probe cost!),
    and hard wall-clock deadline.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    m = len(clauses)
    assign = list(init_assign) if init_assign is not None else [rng.randint(0, 1) for _ in range(n)]
    init_copy = list(assign)
    sat_cnt, unsat, pos_u = _init_unsat_state(clauses, assign)
    v0 = len(unsat)
    max_v_seen = v0
    min_v_seen = v0
    init_dh = min_hamming_to_solutions(assign, trace_solutions) if trace_solutions else -1

    ref_until = [0] * n
    cw = [1.0] * m
    tau_ref = max(3, n // 7)
    work_per_probe = max(1, m // 12)

    def flip_v(v: int) -> None:
        ov = assign[v]
        assign[v] = 1 - ov
        for ci, sgn in occ[v]:
            was = (sgn == 1 and ov == 1) or (sgn == -1 and ov == 0)
            if was:
                sat_cnt[ci] -= 1
                if sat_cnt[ci] == 0:
                    pos_u[ci] = len(unsat)
                    unsat.append(ci)
            else:
                if sat_cnt[ci] == 0:
                    p = pos_u[ci]
                    last = unsat.pop()
                    if p < len(unsat):
                        unsat[p] = last
                        pos_u[last] = p
                    pos_u[ci] = -1
                sat_cnt[ci] += 1

    fl = 0
    work_flips = 0
    while work_flips < max_flips:
        u_len = len(unsat)
        if u_len == 0:
            assert verify_bits(clauses, assign)
            dh_moved = sum(1 for a, b in zip(init_copy, assign) if a != b)
            return {
                "solved": True, "flips": work_flips, "ms": (time.perf_counter() - t0) * 1000.0,
                "v0": v0, "min_v": 0, "max_v_barrier": max_v_seen - v0,
                "init_dh": init_dh, "dh_moved": dh_moved,
            }
        if u_len > max_v_seen:
            max_v_seen = u_len
        if u_len < min_v_seen:
            min_v_seen = u_len
        if deadline is not None and (fl & 63) == 0 and time.perf_counter() >= deadline:
            break

        if restart_every > 0 and fl > 0 and (fl % restart_every) == 0:
            if restart_basis is not None and flat is not None:
                rem_probes = min(restart_probes, max(1, (max_flips - work_flips) // work_per_probe))
                new_x, nv, ev_used, _ = warmstart_subspace_sample(n, flat, clauses, restart_basis, rem_probes, rng)
                work_flips += ev_used * work_per_probe
                assign = new_x
                if nv == 0:
                    assert verify_bits(clauses, assign)
                    return {
                        "solved": True, "flips": work_flips, "ms": (time.perf_counter() - t0) * 1000.0,
                        "v0": v0, "min_v": 0, "max_v_barrier": max_v_seen - v0,
                        "init_dh": init_dh, "dh_moved": -1,
                    }
            else:
                assign = [rng.randint(0, 1) for _ in range(n)]
            sat_cnt, unsat, pos_u = _init_unsat_state(clauses, assign)
            ref_until = [0] * n
            cw = [1.0] * m
            fl += 1
            continue

        ci = unsat[rng.randrange(u_len)]
        if u_len > 2:
            for _ in range(2):
                cand = unsat[rng.randrange(u_len)]
                if cw[cand] > cw[ci]:
                    ci = cand
        cw[ci] += 1.0
        if cw[ci] > 18.0:
            cw[ci] = 1.0
        c = clauses[ci]
        best_v = -1
        best_sc = 1e18
        fallback_v = -1
        fallback_sc = 1e18
        for l in c:
            v = abs(l) - 1
            cur = assign[v]
            wbrk = 0.0
            for cj, sgn in occ[v]:
                if sat_cnt[cj] == 1 and ((sgn == 1 and cur == 1) or (sgn == -1 and cur == 0)):
                    wbrk += cw[cj]
            if wbrk < fallback_sc:
                fallback_sc = wbrk
                fallback_v = v
            if fl >= ref_until[v] or wbrk == 0.0:
                if wbrk < best_sc:
                    best_sc = wbrk
                    best_v = v
        v_pick = best_v if best_v != -1 else fallback_v
        if rng.random() < 0.08:
            v_pick = abs(c[rng.randrange(len(c))]) - 1
        flip_v(v_pick)
        ref_until[v_pick] = fl + tau_ref
        fl += 1
        work_flips += 1

    if not unsat:
        assert verify_bits(clauses, assign)
        dh_moved = sum(1 for a, b in zip(init_copy, assign) if a != b)
        return {
            "solved": True, "flips": work_flips, "ms": (time.perf_counter() - t0) * 1000.0,
            "v0": v0, "min_v": 0, "max_v_barrier": max_v_seen - v0,
            "init_dh": init_dh, "dh_moved": dh_moved,
        }
    return {
        "solved": False, "flips": work_flips, "ms": (time.perf_counter() - t0) * 1000.0,
        "v0": v0, "min_v": min_v_seen, "max_v_barrier": max_v_seen - v0,
        "init_dh": init_dh, "dh_moved": -1,
    }


# --- Track 26 4D Quat-Div & Compressed kD Quat-Div ---

def eval_quat_div_energy_grad(
    U: Sequence[Sequence[float]],
    flat: Sequence[FlatClause],
    weights: Optional[Sequence[float]] = None,
) -> Tuple[float, List[List[float]], List[float]]:
    """Exact Track 26 SU(2) Hurwitz Quat-Div energy ||Q_c||^2 = (prod_k (1 - s_k q_{v_k,0})/2)^2."""
    n = len(U)
    G = [[0.0, 0.0, 0.0, 0.0] for _ in range(n)]
    e_cl = 0.0
    cl_es = [0.0] * len(flat)
    for ci, cl in enumerate(flat):
        k = len(cl)
        a = [0.5 * (1.0 - sgn * U[idx][0]) for idx, sgn in cl]
        prod_all = 1.0
        for val in a:
            prod_all *= val
        ec = prod_all * prod_all
        cl_es[ci] = ec
        e_cl += ec
        w = 1.0 if weights is None else weights[ci]
        if prod_all > 0.0:
            for j in range(k):
                idx, sgn = cl[j]
                p_other = 1.0
                for r in range(k):
                    if r != j:
                        p_other *= a[r]
                G[idx][0] += w * (-sgn * prod_all * p_other)
    return e_cl, G, cl_es


def round_quat_check(
    U: Sequence[Sequence[float]],
    clauses: Sequence[Clause],
    flat: Sequence[FlatClause],
    rng: random.Random,
    n_gw: int = 8,
) -> Tuple[bool, int]:
    n = len(U)
    bits0 = [1 if U[i][0] >= 0.0 else 0 for i in range(n)]
    u0 = count_unsat_bits(flat, bits0)
    if u0 == 0:
        assert verify_bits(clauses, bits0)
        return True, 0
    best_u = u0
    for _ in range(n_gw):
        g = [rng.gauss(0.0, 1.0) for _ in range(4)]
        if g[0] < 0.0:
            g = [-x for x in g]
        bits = [1 if (U[i][0] * g[0] + U[i][1] * g[1] + U[i][2] * g[2] + U[i][3] * g[3]) >= 0.0 else 0 for i in range(n)]
        uc = count_unsat_bits(flat, bits)
        if uc == 0:
            assert verify_bits(clauses, bits)
            return True, 0
        if uc < best_u:
            best_u = uc
    return False, best_u


def _init_quat_from_soft_spins(
    n: int, soft_s: Optional[Sequence[float]], rng: random.Random, warm_scale: float = 0.70
) -> List[List[float]]:
    """Initialize U in (S^3)^n either uniformly random or softly biased toward soft_s in [-1, 1]^n."""
    U: List[List[float]] = []
    if soft_s is None:
        for _ in range(n):
            v = [rng.gauss(0.0, 1.0) for _ in range(4)]
            nm = math.sqrt(sum(x * x for x in v)) + 1e-12
            U.append([x / nm for x in v])
    else:
        for i in range(n):
            u0 = max(-0.88, min(0.88, warm_scale * soft_s[i]))
            rad = math.sqrt(max(1e-6, 1.0 - u0 * u0))
            t = [rng.gauss(0.0, 1.0) for _ in range(3)]
            tn = math.sqrt(sum(x * x for x in t)) + 1e-12
            U.append([u0, rad * t[0] / tn, rad * t[1] / tn, rad * t[2] / tn])
    return U


def run_4d_quat_div(
    n: int,
    clauses: Sequence[Clause],
    flat: Sequence[FlatClause],
    total_steps: int,
    restarts: int,
    seed: int,
    warm_soft_s: Optional[Sequence[float]] = None,
    deadline: Optional[float] = None,
) -> Dict[str, Any]:
    """Exact Track 26 4D Quat-Div solver on (S^3)^n with optional warm-start on restart 0."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    m = len(flat)
    steps_per_r = max(1, total_steps // restarts)
    best_u = m
    best_e = 1e18
    steps_done = 0

    for r in range(restarts):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        U = _init_quat_from_soft_spins(n, warm_soft_s if r == 0 else None, rng, warm_scale=0.70)
        V = [[0.0, 0.0, 0.0, 0.0] for _ in range(n)]
        w = [1.0] * m
        for st in range(steps_per_r):
            if deadline is not None and (st & 7) == 0 and time.perf_counter() >= deadline:
                break
            e_cl, G, cl_es = eval_quat_div_energy_grad(U, flat, w)
            steps_done += 1
            if e_cl < best_e:
                best_e = e_cl

            gn2 = 0.0
            TG: List[List[float]] = []
            for i in range(n):
                ui = U[i]
                g0 = G[i][0]
                dot_g = g0 * ui[0]
                tgi = [g0 - dot_g * ui[0], -dot_g * ui[1], -dot_g * ui[2], -dot_g * ui[3]]
                TG.append(tgi)
                gn2 += tgi[0] * tgi[0] + tgi[1] * tgi[1] + tgi[2] * tgi[2] + tgi[3] * tgi[3]
            lr = 0.55 / (1.0 + 0.35 * math.sqrt(gn2))

            for i in range(n):
                ui = U[i]
                vi = V[i]
                tgi = TG[i]
                dot_v = vi[0] * ui[0] + vi[1] * ui[1] + vi[2] * ui[2] + vi[3] * ui[3]
                for j in range(4):
                    tv = vi[j] - dot_v * ui[j]
                    vi[j] = 0.72 * tv - lr * tgi[j]
                    ui[j] += vi[j]
                nm = math.sqrt(ui[0] * ui[0] + ui[1] * ui[1] + ui[2] * ui[2] + ui[3] * ui[3]) + 1e-12
                inv = 1.0 / nm
                ui[0] *= inv; ui[1] *= inv; ui[2] *= inv; ui[3] *= inv

            mean_w = 0.0
            for ci in range(m):
                w[ci] = min(25.0, w[ci] * (1.0 + 0.8 * cl_es[ci]) * 0.99 + 0.01)
                mean_w += w[ci]
            inv_w = m / (mean_w + 1e-12)
            for ci in range(m):
                w[ci] *= inv_w

            if st % 8 == 7 or st == steps_per_r - 1 or e_cl < 1e-5:
                ok, uc = round_quat_check(U, clauses, flat, rng, n_gw=8)
                if uc < best_u:
                    best_u = uc
                if ok:
                    return {
                        "solved": True, "steps": steps_done,
                        "ms": (time.perf_counter() - t0) * 1000.0,
                        "min_unsat": 0, "best_e": best_e,
                    }

    return {
        "solved": False, "steps": steps_done,
        "ms": (time.perf_counter() - t0) * 1000.0,
        "min_unsat": best_u, "best_e": best_e,
    }


def eval_kd_quat_div_energy_grad(
    Q: Sequence[Sequence[float]],
    P: Sequence[Sequence[float]],
    flat: Sequence[FlatClause],
    weights: Optional[Sequence[float]] = None,
    gamma: float = 2.0,
) -> Tuple[float, List[List[float]], List[float], List[float]]:
    """
    Compressed k-dimensional Quat-Div directly inside Signed-PCA subspace P (k x n):
      Each mode r = 0..k-1 carries a unit quaternion Q[r] in S^3.
      Induced soft spin: s_i = tanh(gamma * sum_r P[r][i] * Q[r][0]).
      Hurwitz clause energy: E_c = (prod_{(i, sgn) in c} (1 - sgn * s_i)/2)^2.
      Exact chain-rule gradient dE/dQ[r][0] = sum_i (dE/ds_i) * gamma*(1 - s_i^2) * P[r][i].
    """
    y = [Q[r][0] for r in range(len(Q))]
    e_cl, gy, s, cl_es = eval_subspace_tanh_energy_grad(y, P, flat, weights, gamma=gamma)
    G = [[gy[r], 0.0, 0.0, 0.0] for r in range(len(Q))]
    return e_cl, G, s, cl_es


def run_kd_quat_div(
    n: int,
    clauses: Sequence[Clause],
    flat: Sequence[FlatClause],
    basis_k: Optional[Sequence[Sequence[float]]],
    total_steps: int,
    restarts: int,
    seed: int,
    handoff_full_steps: int = 0,
    deadline: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Compressed k-dimensional Quat-Div on (S^3)^k inside Signed-PCA subspace.
    If handoff_full_steps > 0, runs compressed kD Quat-Div for Phase 1 (total_steps - handoff_full_steps)
    then lifts the best soft spin s_best into full nD 4D Quat-Div for Phase 2 (handoff_full_steps)!
    Automatically falls back to full 4D Quat-Div if basis_k is None (W == 0, Tseitin).
    """
    t0 = time.perf_counter()
    if basis_k is None or len(basis_k) == 0:
        res = run_4d_quat_div(n, clauses, flat, total_steps, restarts, seed, None, deadline)
        res["fallback"] = True
        return res

    rng = random.Random(seed)
    k = len(basis_k)
    m = len(flat)
    gamma = math.sqrt(float(n) / max(1, k))
    phase1_steps = max(1, total_steps - handoff_full_steps)
    p1_restarts = max(1, restarts if handoff_full_steps == 0 else min(2, restarts))
    steps_per_r = max(1, phase1_steps // p1_restarts)

    best_u = m
    best_e = 1e18
    best_s: Optional[List[float]] = None
    steps_done = 0

    for _r in range(p1_restarts):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        Q = _init_quat_from_soft_spins(k, None, rng)
        V = [[0.0, 0.0, 0.0, 0.0] for _ in range(k)]
        w = [1.0] * m
        for st in range(steps_per_r):
            if deadline is not None and (st & 7) == 0 and time.perf_counter() >= deadline:
                break
            e_cl, G, s, cl_es = eval_kd_quat_div_energy_grad(Q, basis_k, flat, w, gamma=gamma)
            steps_done += 1
            if e_cl < best_e:
                best_e = e_cl
            gn2 = 0.0
            TG: List[List[float]] = []
            for r_i in range(k):
                qi = Q[r_i]
                g0 = G[r_i][0]
                dot_g = g0 * qi[0]
                tgi = [g0 - dot_g * qi[0], -dot_g * qi[1], -dot_g * qi[2], -dot_g * qi[3]]
                TG.append(tgi)
                gn2 += tgi[0] * tgi[0] + tgi[1] * tgi[1] + tgi[2] * tgi[2] + tgi[3] * tgi[3]
            lr = 0.55 / (1.0 + 0.35 * math.sqrt(gn2))
            for r_i in range(k):
                qi = Q[r_i]
                vi = V[r_i]
                tgi = TG[r_i]
                dot_v = vi[0] * qi[0] + vi[1] * qi[1] + vi[2] * qi[2] + vi[3] * qi[3]
                for j in range(4):
                    tv = vi[j] - dot_v * qi[j]
                    vi[j] = 0.72 * tv - lr * tgi[j]
                    qi[j] += vi[j]
                nm = math.sqrt(qi[0] * qi[0] + qi[1] * qi[1] + qi[2] * qi[2] + qi[3] * qi[3]) + 1e-12
                inv = 1.0 / nm
                qi[0] *= inv; qi[1] *= inv; qi[2] *= inv; qi[3] *= inv

            mean_w = 0.0
            for ci in range(m):
                w[ci] = min(25.0, w[ci] * (1.0 + 0.8 * cl_es[ci]) * 0.99 + 0.01)
                mean_w += w[ci]
            inv_w = m / (mean_w + 1e-12)
            for ci in range(m):
                w[ci] *= inv_w

            if st % 5 == 4 or st == steps_per_r - 1 or e_cl < 1e-5:
                bits = [1 if s[i] >= 0.0 else 0 for i in range(n)]
                uc = count_unsat_bits(flat, bits)
                if uc < best_u:
                    best_u = uc
                    best_s = list(s)
                if uc == 0:
                    assert verify_bits(clauses, bits)
                    return {
                        "solved": True, "steps": steps_done,
                        "ms": (time.perf_counter() - t0) * 1000.0,
                        "min_unsat": 0, "best_e": best_e, "fallback": False,
                    }

    if handoff_full_steps > 0 and (deadline is None or time.perf_counter() < deadline):
        p2 = run_4d_quat_div(
            n, clauses, flat, handoff_full_steps, max(1, restarts - 1),
            seed + 777, warm_soft_s=best_s, deadline=deadline,
        )
        return {
            "solved": p2["solved"],
            "steps": steps_done + p2["steps"],
            "ms": (time.perf_counter() - t0) * 1000.0,
            "min_unsat": min(best_u, p2["min_unsat"]),
            "best_e": min(best_e, p2["best_e"]),
            "fallback": False,
        }

    return {
        "solved": False, "steps": steps_done,
        "ms": (time.perf_counter() - t0) * 1000.0,
        "min_unsat": best_u, "best_e": best_e, "fallback": False,
    }


# ============================================================================
# 3. UNIT TESTS & UNSAT SOUNDNESS GATE (0% FALSE SAT)
# ============================================================================

def run_unit_tests(unsat_suite: List[Tuple[str, int, List[Clause]]]) -> Dict[str, Any]:
    print("=" * 92, flush=True)
    print("UNIT TESTS & UNSAT SOUNDNESS GATE (Jacobi, Finite-Diff Gradients, Tseitin W==0, 0% False SAT)", flush=True)
    print("=" * 92, flush=True)

    # 1. Jacobi orthogonality & reconstruction
    rng = random.Random(2026)
    n_t = 14
    A = [[0.0] * n_t for _ in range(n_t)]
    for i in range(n_t):
        for j in range(i, n_t):
            v = rng.gauss(0.0, 1.0)
            A[i][j] = A[j][i] = v
    evals, vecs = jacobi_eig_sym(A)
    max_orth = 0.0
    for i in range(n_t):
        for j in range(n_t):
            dot = sum(vecs[i][r] * vecs[j][r] for r in range(n_t))
            err = abs(dot - (1.0 if i == j else 0.0))
            if err > max_orth:
                max_orth = err
    max_rec = 0.0
    for i in range(n_t):
        for j in range(n_t):
            rec = sum(evals[r] * vecs[r][i] * vecs[r][j] for r in range(n_t))
            err = abs(rec - A[i][j])
            if err > max_rec:
                max_rec = err
    assert max_orth < 1e-9 and max_rec < 1e-9, f"Jacobi error: orth={max_orth}, rec={max_rec}"

    # 2. Tseitin-Prism W == 0 exact algebraic cancellation & auto-fallback
    n_ts, cls_ts = generate_tseitin_prism(16, seed=42, unsat=False)
    flat_ts = flatten_clauses(cls_ts)
    vecs_ts, _, is_fb, ms_ts = compute_signed_pca(n_ts, flat_ts, method="jacobi")
    assert is_fb and vecs_ts is None, "Tseitin-Prism MUST trigger W == 0 fallback!"

    # 3. Finite-difference gradient check for 4D Quat-Div & Compressed kD Quat-Div
    n_g, cls_g = generate_grotzsch_3col(remove_edge=True)
    flat_g = flatten_clauses(cls_g)
    vecs_g, _, is_fb_g, _ = compute_signed_pca(n_g, flat_g, method="jacobi")
    assert not is_fb_g and vecs_g is not None
    ws = [rng.uniform(0.5, 2.5) for _ in range(len(flat_g))]

    # 4D Quat-Div gradient
    U = _init_quat_from_soft_spins(n_g, None, rng)
    _, G_4d, _ = eval_quat_div_energy_grad(U, flat_g, ws)
    eps = 1e-6
    max_err_4d = 0.0
    for i in range(min(10, n_g)):
        U[i][0] += eps
        ep = sum(ws[ci] * ec for ci, ec in enumerate(eval_quat_div_energy_grad(U, flat_g, None)[2]))
        U[i][0] -= 2.0 * eps
        em = sum(ws[ci] * ec for ci, ec in enumerate(eval_quat_div_energy_grad(U, flat_g, None)[2]))
        U[i][0] += eps
        fd = (ep - em) / (2.0 * eps)
        max_err_4d = max(max_err_4d, abs(fd - G_4d[i][0]))
    assert max_err_4d < 1e-5, f"4D Quat-Div grad err: {max_err_4d}"

    # Compressed kD Quat-Div gradient
    k_g = 8
    P_g = vecs_g[:k_g]
    Q = _init_quat_from_soft_spins(k_g, None, rng)
    gamma_g = math.sqrt(n_g / float(k_g))
    _, G_kd, _, _ = eval_kd_quat_div_energy_grad(Q, P_g, flat_g, ws, gamma=gamma_g)
    max_err_kd = 0.0
    for r in range(k_g):
        Q[r][0] += eps
        ep = sum(ws[ci] * ec for ci, ec in enumerate(eval_kd_quat_div_energy_grad(Q, P_g, flat_g, None, gamma=gamma_g)[3]))
        Q[r][0] -= 2.0 * eps
        em = sum(ws[ci] * ec for ci, ec in enumerate(eval_kd_quat_div_energy_grad(Q, P_g, flat_g, None, gamma=gamma_g)[3]))
        Q[r][0] += eps
        fd = (ep - em) / (2.0 * eps)
        max_err_kd = max(max_err_kd, abs(fd - G_kd[r][0]))
    assert max_err_kd < 1e-5, f"kD Quat-Div grad err: {max_err_kd}"

    # 4. UNSAT Soundness Gate: 0% false SAT across ALL solvers
    false_sat = 0
    total_unsat_checks = 0
    for lbl, nv, cls in unsat_suite:
        flat = flatten_clauses(cls)
        occ = build_var_occ(nv, cls)
        vecs_u, _, _, _ = compute_signed_pca(nv, flat, method="jacobi")
        k_u = max(2, round(0.25 * nv))
        P_u = vecs_u[:k_u] if vecs_u is not None else None
        r_ws = run_walksat(nv, cls, occ, 400, seed=11)
        r_m04 = run_m04(nv, cls, occ, 400, seed=12)
        x0, v0, _, _ = warmstart_subspace_sample(nv, flat, cls, P_u, 40, random.Random(13))
        r_m04w = run_m04(nv, cls, occ, 400, seed=14, init_assign=x0)
        r_q4 = run_4d_quat_div(nv, cls, flat, 60, 1, seed=15)
        r_qk = run_kd_quat_div(nv, cls, flat, P_u, 60, 1, seed=16, handoff_full_steps=30)
        for res_ok in (v0 == 0, r_ws["solved"], r_m04["solved"], r_m04w["solved"], r_q4["solved"], r_qk["solved"]):
            total_unsat_checks += 1
            if res_ok:
                false_sat += 1
    assert false_sat == 0, f"UNSAT soundness violated: {false_sat} false SAT!"
    print(f"  PASS: Jacobi orth={max_orth:.2e}, rec={max_rec:.2e}; 4D-Quat grad={max_err_4d:.2e}; "
          f"kD-Quat grad={max_err_kd:.2e}; Tseitin W==0 fallback=True ({ms_ts:.2f}ms); "
          f"UNSAT gate=0/{total_unsat_checks} false SAT!", flush=True)
    return {
        "jacobi_orth_err": max_orth,
        "jacobi_rec_err": max_rec,
        "grad_4d_err": max_err_4d,
        "grad_kd_err": max_err_kd,
        "tseitin_fallback": True,
        "unsat_false_sat": false_sat,
        "unsat_total_checks": total_unsat_checks,
    }


# ============================================================================
# 4. WORKER FUNCTIONS FOR PARALLEL PART 1, PART 2, PART 3
# ============================================================================

def _worker_part1_instance(args: Tuple[str, int, int, List[Clause]]) -> Dict[str, Any]:
    """
    Part 1 diagnostic on a single verified SAT instance:
      - Enumerate solutions (Unique-SAT vs Multi-SAT).
      - Compute Jacobi Signed-PCA & Lap-PCA (timing both).
      - Measure subspace capture ||P_W x*||^2 / n & top-1 overlap |<v1, x*>|/sqrt(n).
      - Measure V(x0) and normalized Hamming distance d_H(x0, x*)/n at B_init = 50, 200 for:
        Random, Lap-PCA (0.25n), Signed-PCA (0.20n, 0.25n, 0.35n), Signed-PCA-Grad (0.25n).
      - Measure Corr(V(x), d_H(x, x*)) inside Signed-PCA (0.25n) vs Random {0,1}^n.
    """
    fam, n, sd, clauses = args
    flat = flatten_clauses(clauses)
    sols, is_complete = enumerate_solutions(n, clauses, max_solutions=12)
    assert len(sols) >= 1
    is_unique = (len(sols) == 1 and is_complete)

    vecs_sig, evals_sig, is_fb, ms_jac_sig = compute_signed_pca(n, flat, method="jacobi")
    vecs_lap, ms_jac_lap = compute_lap_pca(n, flat)
    k25 = max(2, round(0.25 * n))
    _, _, _, ms_bp = compute_signed_pca(n, flat, method="block_power", k_only=k25)

    # Geometric alignment of true solution x* with Signed-PCA eigenspace
    if vecs_sig is not None:
        # Best alignment across known solutions
        best_cap = 0.0
        best_top1 = 0.0
        P25 = vecs_sig[:k25]
        for sol in sols:
            sv = [1.0 if b == 1 else -1.0 for b in sol]
            cap = sum((sum(P25[r][i] * sv[i] for i in range(n))) ** 2 for r in range(k25)) / float(n)
            top1 = abs(sum(P25[0][i] * sv[i] for i in range(n))) / math.sqrt(float(n))
            if cap > best_cap:
                best_cap = cap
            if top1 > best_top1:
                best_top1 = top1
        # Lap-PCA capture for comparison
        L25 = vecs_lap[:k25]
        best_lap_cap = max(
            sum((sum(L25[r][i] * (1.0 if b == 1 else -1.0) for i, b in enumerate(sol))) ** 2 for r in range(k25)) / float(n)
            for sol in sols
        )
    else:
        best_cap = 0.0
        best_top1 = 0.0
        best_lap_cap = 0.0

    # Energy-Hamming correlation diagnostic (120 samples in Random vs Signed-PCA 0.25n)
    rng_c = random.Random(sd * 31 + 77)
    r_vs, r_dhs = [], []
    for _ in range(120):
        xb = [rng_c.randint(0, 1) for _ in range(n)]
        r_vs.append(float(count_unsat_bits(flat, xb)))
        r_dhs.append(min_hamming_to_solutions(xb, sols) / float(n))
    corr_rand = pearson_corr(r_vs, r_dhs)

    if vecs_sig is not None:
        P25 = vecs_sig[:k25]
        s_vs, s_dhs = [], []
        for _ in range(120):
            y = [rng_c.gauss(0.0, 1.0) for _ in range(k25)]
            xb = [1 if sum(y[r] * P25[r][i] for r in range(k25)) >= 0.0 else 0 for i in range(n)]
            s_vs.append(float(count_unsat_bits(flat, xb)))
            s_dhs.append(min_hamming_to_solutions(xb, sols) / float(n))
        corr_sig = pearson_corr(s_vs, s_dhs)
        mean_v_sub = statistics.mean(s_vs)
        mean_dh_sub = statistics.mean(s_dhs)
    else:
        corr_sig = corr_rand
        mean_v_sub = statistics.mean(r_vs)
        mean_dh_sub = statistics.mean(r_dhs)

    budgets_out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for B in (50, 200):
        b_res: Dict[str, Dict[str, float]] = {}
        # (a) Random
        xb, bv, _ = warmstart_random(n, flat, clauses, B, random.Random(sd * 17 + B))
        b_res["Random"] = {"V": float(bv), "dH": min_hamming_to_solutions(xb, sols) / float(n), "hit": 1.0 if bv == 0 else 0.0}
        # (b) Lap-PCA (0.25n)
        xb, bv, _, _ = warmstart_subspace_sample(n, flat, clauses, vecs_lap[:k25], B, random.Random(sd * 19 + B))
        b_res["Lap-PCA(0.25n)"] = {"V": float(bv), "dH": min_hamming_to_solutions(xb, sols) / float(n), "hit": 1.0 if bv == 0 else 0.0}
        # (c) Signed-PCA (0.20n, 0.25n, 0.35n)
        for frac, tag in ((0.20, "Signed-PCA(0.20n)"), (0.25, "Signed-PCA(0.25n)"), (0.35, "Signed-PCA(0.35n)")):
            kk = max(2, round(frac * n))
            Pk = vecs_sig[:kk] if vecs_sig is not None else None
            xb, bv, _, fb_used = warmstart_subspace_sample(n, flat, clauses, Pk, B, random.Random(sd * 23 + B + kk))
            b_res[tag] = {
                "V": float(bv), "dH": min_hamming_to_solutions(xb, sols) / float(n),
                "hit": 1.0 if bv == 0 else 0.0, "fb": 1.0 if fb_used else 0.0,
            }
        # (d) Signed-PCA-Grad (0.25n)
        P25_opt = vecs_sig[:k25] if vecs_sig is not None else None
        xb, bv, _, fb_used = warmstart_signed_pca_grad(n, flat, clauses, P25_opt, B, random.Random(sd * 29 + B))
        b_res["Signed-PCA-Grad(0.25n)"] = {
            "V": float(bv), "dH": min_hamming_to_solutions(xb, sols) / float(n),
            "hit": 1.0 if bv == 0 else 0.0, "fb": 1.0 if fb_used else 0.0,
        }
        budgets_out[str(B)] = b_res

    return {
        "fam": fam, "n": n, "seed": sd, "n_sols": len(sols), "is_unique": is_unique,
        "is_fallback": is_fb, "ms_jac_sig": ms_jac_sig, "ms_jac_lap": ms_jac_lap, "ms_bp": ms_bp,
        "subspace_cap_sig": best_cap, "subspace_cap_lap": best_lap_cap, "top1_overlap": best_top1,
        "corr_rand": corr_rand, "corr_sig": corr_sig,
        "mean_v_rand": statistics.mean(r_vs), "mean_dh_rand": statistics.mean(r_dhs),
        "mean_v_sub": mean_v_sub, "mean_dh_sub": mean_dh_sub,
        "budgets": budgets_out,
    }


def _worker_part2_instance(
    args: Tuple[str, int, int, List[Clause], int, int, float, Optional[List[Tuple[int, ...]]]]
) -> Dict[str, Any]:
    """
    Part 2 & 3 worker for one SAT instance:
      (A) Equal Work-Equivalent Budget Tournament (8 solver configs, deducting Phase 1 probe work!)
      (B) Strict Equal Wall-Clock Time Tournament (INCLUDING Jacobi cost, plus Block-Power comparison!)
    """
    fam, n, sd, clauses, flip_budget, quat_steps, wall_ms, sols = args
    flat = flatten_clauses(clauses)
    occ = build_var_occ(n, clauses)
    m = len(clauses)
    k25 = max(2, round(0.25 * n))
    work_per_probe = max(1, m // 12)
    b_init = 50
    deduct_flips = min(flip_budget // 3, b_init * work_per_probe)

    # Build Signed-PCA once (exact Jacobi) and Block-Power once (for timing comparison)
    vecs_sig, _, is_fb, ms_jac = compute_signed_pca(n, flat, method="jacobi")
    P25 = vecs_sig[:k25] if vecs_sig is not None else None
    vecs_bp, _, _, ms_bp = compute_signed_pca(n, flat, method="block_power", k_only=k25)
    P25_bp = vecs_bp[:k25] if vecs_bp is not None else None

    # --- (A) EQUAL WORK-EQUIVALENT BUDGET TOURNAMENT ---
    eq_work: Dict[str, Dict[str, Any]] = {}

    # 1. WalkSAT (Rand)
    r_ws = run_walksat(n, clauses, occ, flip_budget, seed=sd * 101 + 1, trace_solutions=sols)
    eq_work["WalkSAT(Rand)"] = r_ws

    # 2. Signed-PCA -> WalkSAT (work-fair: deduct Phase 1 probe work!)
    t_p1 = time.perf_counter()
    x0_ws, v0_ws, ev_ws, _ = warmstart_subspace_sample(n, flat, clauses, P25, b_init, random.Random(sd * 101 + 2))
    ms_p1_ws = (time.perf_counter() - t_p1) * 1000.0
    p1_work_ws = ev_ws * work_per_probe
    if v0_ws == 0:
        eq_work["SignedPCA->WalkSAT"] = {
            "solved": True, "flips": p1_work_ws, "ms": ms_jac + ms_p1_ws, "ms_no_jac": ms_p1_ws,
            "v0": 0, "min_v": 0, "max_v_barrier": 0, "init_dh": 0, "dh_moved": 0,
        }
    else:
        rem = max(50, flip_budget - p1_work_ws)
        r_wsw = run_walksat(n, clauses, occ, rem, seed=sd * 101 + 2, init_assign=x0_ws, trace_solutions=sols)
        r_wsw["flips"] += p1_work_ws
        r_wsw["ms_no_jac"] = ms_p1_ws + r_wsw["ms"]
        r_wsw["ms"] = ms_jac + ms_p1_ws + r_wsw["ms"]
        eq_work["SignedPCA->WalkSAT"] = r_wsw

    # 3. M04 (Rand)
    r_m04 = run_m04(n, clauses, occ, flip_budget, seed=sd * 101 + 3, trace_solutions=sols)
    eq_work["M04(Rand)"] = r_m04

    # 4. Signed-PCA -> M04 (work-fair)
    t_p1 = time.perf_counter()
    x0_m, v0_m, ev_m, _ = warmstart_subspace_sample(n, flat, clauses, P25, b_init, random.Random(sd * 101 + 4))
    ms_p1_m = (time.perf_counter() - t_p1) * 1000.0
    p1_work_m = ev_m * work_per_probe
    if v0_m == 0:
        eq_work["SignedPCA->M04"] = {
            "solved": True, "flips": p1_work_m, "ms": ms_jac + ms_p1_m, "ms_no_jac": ms_p1_m,
            "v0": 0, "min_v": 0, "max_v_barrier": 0, "init_dh": 0, "dh_moved": 0,
        }
    else:
        rem = max(50, flip_budget - p1_work_m)
        r_m04w = run_m04(n, clauses, occ, rem, seed=sd * 101 + 4, init_assign=x0_m, trace_solutions=sols)
        r_m04w["flips"] += p1_work_m
        r_m04w["ms_no_jac"] = ms_p1_m + r_m04w["ms"]
        r_m04w["ms"] = ms_jac + ms_p1_m + r_m04w["ms"]
        eq_work["SignedPCA->M04"] = r_m04w

    # 5. Signed-PCA-Restart -> M04 (periodic restarts from Signed-PCA every flip_budget//4!)
    t_p1 = time.perf_counter()
    x0_mr, v0_mr, ev_mr, _ = warmstart_subspace_sample(n, flat, clauses, P25, 25, random.Random(sd * 101 + 5))
    ms_p1_mr = (time.perf_counter() - t_p1) * 1000.0
    p1_work_mr = ev_mr * work_per_probe
    if v0_mr == 0:
        eq_work["SignedPCA-Rst->M04"] = {
            "solved": True, "flips": p1_work_mr, "ms": ms_jac + ms_p1_mr, "ms_no_jac": ms_p1_mr,
            "v0": 0, "min_v": 0, "max_v_barrier": 0, "init_dh": 0, "dh_moved": 0,
        }
    else:
        rem = max(50, flip_budget - p1_work_mr)
        rst_period = max(200, rem // 4)
        r_mr = run_m04(
            n, clauses, occ, rem, seed=sd * 101 + 5, init_assign=x0_mr,
            restart_every=rst_period, restart_basis=P25, flat=flat, restart_probes=15,
        )
        r_mr["flips"] += p1_work_mr
        r_mr["ms_no_jac"] = ms_p1_mr + r_mr["ms"]
        r_mr["ms"] = ms_jac + ms_p1_mr + r_mr["ms"]
        eq_work["SignedPCA-Rst->M04"] = r_mr

    # 6. 4D Quat-Div (Rand)
    r_q4 = run_4d_quat_div(n, clauses, flat, quat_steps, restarts=3, seed=sd * 101 + 6)
    eq_work["4D-QuatDiv(Rand)"] = r_q4

    # 7. Signed-PCA -> 4D Quat-Div (Phase 1 probes deducted as step-equivalents: ~15 steps for 50 probes)
    t_p1 = time.perf_counter()
    x0_q, v0_q, ev_q, _ = warmstart_subspace_sample(n, flat, clauses, P25, b_init, random.Random(sd * 101 + 7))
    ms_p1_q = (time.perf_counter() - t_p1) * 1000.0
    step_deduct = max(1, ev_q // 3)
    if v0_q == 0:
        eq_work["SignedPCA->4D-QuatDiv"] = {
            "solved": True, "steps": step_deduct, "ms": ms_jac + ms_p1_q, "ms_no_jac": ms_p1_q, "min_unsat": 0,
        }
    else:
        soft_x0 = [1.0 if b == 1 else -1.0 for b in x0_q]
        r_q4w = run_4d_quat_div(
            n, clauses, flat, max(30, quat_steps - step_deduct), restarts=3, seed=sd * 101 + 7, warm_soft_s=soft_x0
        )
        r_q4w["steps"] += step_deduct
        r_q4w["ms_no_jac"] = ms_p1_q + r_q4w["ms"]
        r_q4w["ms"] = ms_jac + ms_p1_q + r_q4w["ms"]
        eq_work["SignedPCA->4D-QuatDiv"] = r_q4w

    # 8a. Pure Compressed kD Quat-Div in Signed-PCA subspace
    r_kd_pure = run_kd_quat_div(n, clauses, flat, P25, quat_steps, restarts=3, seed=sd * 101 + 8, handoff_full_steps=0)
    r_kd_pure["ms_no_jac"] = r_kd_pure["ms"]
    r_kd_pure["ms"] = ms_jac + r_kd_pure["ms"]
    eq_work["kD-QuatDiv(Pure)"] = r_kd_pure

    # 8b. Two-phase Compressed kD Quat-Div -> Full 4D Quat-Div (30% kD + 70% full)
    r_kd_2ph = run_kd_quat_div(
        n, clauses, flat, P25, quat_steps, restarts=3, seed=sd * 101 + 9,
        handoff_full_steps=int(0.70 * quat_steps),
    )
    r_kd_2ph["ms_no_jac"] = r_kd_2ph["ms"]
    r_kd_2ph["ms"] = ms_jac + r_kd_2ph["ms"]
    eq_work["kD-QuatDiv->4D-QuatDiv"] = r_kd_2ph

    # --- (B) STRICT EQUAL WALL-CLOCK TOURNAMENT (INCLUDING JACOBI / BLOCK-POWER COST!) ---
    eq_wall: Dict[str, Dict[str, Any]] = {}
    if wall_ms > 0.0:
        # 1. WalkSAT (Rand, multi-restart within wall_ms)
        dl = time.perf_counter() + wall_ms / 1000.0
        r = run_walksat(n, clauses, occ, 10**7, seed=sd * 211 + 1, deadline=dl, restart_every=max(800, n * 40))
        eq_wall["WalkSAT(Rand)"] = {"solved": r["solved"], "ms": r["ms"]}

        # 2. M04 (Rand, multi-restart within wall_ms)
        dl = time.perf_counter() + wall_ms / 1000.0
        r = run_m04(n, clauses, occ, 10**7, seed=sd * 211 + 2, deadline=dl, restart_every=max(1000, n * 50))
        eq_wall["M04(Rand)"] = {"solved": r["solved"], "ms": r["ms"]}

        # 3. Signed-PCA(Jacobi) -> M04 (pays FULL Jacobi wall-clock out of wall_ms!)
        t_s = time.perf_counter()
        dl = t_s + wall_ms / 1000.0
        vs_live, _, _, _ = compute_signed_pca(n, flat, method="jacobi")
        if time.perf_counter() >= dl:
            eq_wall["SignedPCA(Jac)->M04"] = {"solved": False, "ms": (time.perf_counter() - t_s) * 1000.0}
        else:
            Pk_live = vs_live[:k25] if vs_live is not None else None
            x0_l, v0_l, _, _ = warmstart_subspace_sample(n, flat, clauses, Pk_live, 40, random.Random(sd * 211 + 3))
            if v0_l == 0:
                eq_wall["SignedPCA(Jac)->M04"] = {"solved": True, "ms": (time.perf_counter() - t_s) * 1000.0}
            else:
                r = run_m04(n, clauses, occ, 10**7, seed=sd * 211 + 3, init_assign=x0_l, deadline=dl,
                            restart_every=max(1000, n * 50), restart_basis=Pk_live, flat=flat, restart_probes=12)
                eq_wall["SignedPCA(Jac)->M04"] = {"solved": r["solved"], "ms": (time.perf_counter() - t_s) * 1000.0}

        # 4. Signed-PCA(BlockPower) -> M04 (pays fast top-k Block-Power out of wall_ms!)
        t_s = time.perf_counter()
        dl = t_s + wall_ms / 1000.0
        vs_bp_l, _, _, _ = compute_signed_pca(n, flat, method="block_power", k_only=k25)
        if time.perf_counter() >= dl:
            eq_wall["SignedPCA(BP)->M04"] = {"solved": False, "ms": (time.perf_counter() - t_s) * 1000.0}
        else:
            Pk_bp_l = vs_bp_l[:k25] if vs_bp_l is not None else None
            x0_l, v0_l, _, _ = warmstart_subspace_sample(n, flat, clauses, Pk_bp_l, 40, random.Random(sd * 211 + 4))
            if v0_l == 0:
                eq_wall["SignedPCA(BP)->M04"] = {"solved": True, "ms": (time.perf_counter() - t_s) * 1000.0}
            else:
                r = run_m04(n, clauses, occ, 10**7, seed=sd * 211 + 4, init_assign=x0_l, deadline=dl,
                            restart_every=max(1000, n * 50), restart_basis=Pk_bp_l, flat=flat, restart_probes=12)
                eq_wall["SignedPCA(BP)->M04"] = {"solved": r["solved"], "ms": (time.perf_counter() - t_s) * 1000.0}

        # 5. 4D Quat-Div (Rand) within wall_ms (proper 120-step restarts!)
        dl = time.perf_counter() + wall_ms / 1000.0
        r = run_4d_quat_div(n, clauses, flat, 120 * 40, restarts=40, seed=sd * 211 + 5, deadline=dl)
        eq_wall["4D-QuatDiv(Rand)"] = {"solved": r["solved"], "ms": r["ms"]}

        # 6. Signed-PCA(Jacobi) -> 4D Quat-Div within wall_ms (paying FULL Jacobi cost!)
        t_s = time.perf_counter()
        dl = t_s + wall_ms / 1000.0
        vs_j_q, _, _, _ = compute_signed_pca(n, flat, method="jacobi")
        if time.perf_counter() >= dl:
            eq_wall["SignedPCA(Jac)->4D-Quat"] = {"solved": False, "ms": (time.perf_counter() - t_s) * 1000.0}
        else:
            Pk_j_q = vs_j_q[:k25] if vs_j_q is not None else None
            x0_l, v0_l, _, _ = warmstart_subspace_sample(n, flat, clauses, Pk_j_q, 40, random.Random(sd * 211 + 6))
            if v0_l == 0:
                eq_wall["SignedPCA(Jac)->4D-Quat"] = {"solved": True, "ms": (time.perf_counter() - t_s) * 1000.0}
            else:
                soft_l = [1.0 if b == 1 else -1.0 for b in x0_l]
                r = run_4d_quat_div(n, clauses, flat, 120 * 40, restarts=40, seed=sd * 211 + 6, warm_soft_s=soft_l, deadline=dl)
                eq_wall["SignedPCA(Jac)->4D-Quat"] = {"solved": r["solved"], "ms": (time.perf_counter() - t_s) * 1000.0}

        # 7. Signed-PCA(BP) -> 4D Quat-Div within wall_ms (paying fast Block-Power cost!)
        t_s = time.perf_counter()
        dl = t_s + wall_ms / 1000.0
        vs_bp_q, _, _, _ = compute_signed_pca(n, flat, method="block_power", k_only=k25)
        if time.perf_counter() >= dl:
            eq_wall["SignedPCA(BP)->4D-Quat"] = {"solved": False, "ms": (time.perf_counter() - t_s) * 1000.0}
        else:
            Pk_bp_q = vs_bp_q[:k25] if vs_bp_q is not None else None
            x0_l, v0_l, _, _ = warmstart_subspace_sample(n, flat, clauses, Pk_bp_q, 40, random.Random(sd * 211 + 7))
            if v0_l == 0:
                eq_wall["SignedPCA(BP)->4D-Quat"] = {"solved": True, "ms": (time.perf_counter() - t_s) * 1000.0}
            else:
                soft_l = [1.0 if b == 1 else -1.0 for b in x0_l]
                r = run_4d_quat_div(n, clauses, flat, 120 * 40, restarts=40, seed=sd * 211 + 7, warm_soft_s=soft_l, deadline=dl)
                eq_wall["SignedPCA(BP)->4D-Quat"] = {"solved": r["solved"], "ms": (time.perf_counter() - t_s) * 1000.0}

    return {
        "fam": fam, "n": n, "seed": sd, "is_fallback": is_fb,
        "ms_jac": ms_jac, "ms_bp": ms_bp, "deduct_flips": deduct_flips,
        "eq_work": eq_work, "eq_wall": eq_wall,
    }


# ============================================================================
# 5. MAIN EXPERIMENT PIPELINE & REPORT SUMMARY PRINTING
# ============================================================================

def main() -> None:
    t_global = time.perf_counter()
    n_workers = min(8, os.cpu_count() or 4)
    print("=" * 92, flush=True)
    print("TRACK 61 (Chapter 09_cross_track_hybrids, Hypothesis G37 — Cocktail 4):", flush=True)
    print("Signed-PCA (T54) x M04 RefractoryApoptosis (T23) / 4D Quat-Div (T26) / WalkSAT", flush=True)
    print(f"Pure Python 3 stdlib | Workers: {n_workers}", flush=True)
    print("=" * 92, flush=True)

    # ------------------------------------------------------------------------
    # Step 0: Collect 100% genuine benchmarks in parallel
    # ------------------------------------------------------------------------
    t0 = time.perf_counter()
    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context()
    with ctx.Pool(processes=n_workers) as pool:
        diamond_sat: Dict[int, List[Tuple[int, List[Clause]]]] = {}
        diamond_unsat: Dict[int, List[Tuple[int, List[Clause]]]] = {}
        counts_cfg = [(24, 16, 2), (32, 18, 4), (40, 18, 4), (48, 18, 4), (56, 16, 4)]
        for n_val, n_s, n_u in counts_cfg:
            sats, unsats = collect_diamond_parallel(pool, n_val, n_s, n_u, seed_start=61000 + n_val * 1000)
            diamond_sat[n_val] = sats
            diamond_unsat[n_val] = unsats

        grotzsch_sat = generate_grotzsch_3col(remove_edge=True)
        grotzsch_unsat = generate_grotzsch_3col(remove_edge=False)
        tseitin_sat_list = [(100 + i, generate_tseitin_prism(16, seed=200 + i, unsat=False)[1]) for i in range(6)]
        tseitin_unsat = generate_tseitin_prism(16, seed=999, unsat=True)
        twosat_list = [(300 + i, generate_2sat(36, 48, seed=3000 + i * 37)[1]) for i in range(10)]
        threecol_list = [(400 + i, generate_random_3col_sat(15, 33, seed=4000 + i * 53)[1]) for i in range(10)]

        print(f"\nBenchmarks collected in {time.perf_counter() - t0:.2f}s "
              f"(Diamond-SAT n=24..56: {sum(len(v) for v in diamond_sat.values())} insts, "
              f"Diamond-UNSAT: {sum(len(v) for v in diamond_unsat.values())} insts).", flush=True)

        # Unit tests & UNSAT Soundness Gate
        unsat_suite: List[Tuple[str, int, List[Clause]]] = [
            ("Grotzsch-M4", grotzsch_unsat[0], grotzsch_unsat[1]),
            ("Tseitin-Prism-24", tseitin_unsat[0], tseitin_unsat[1]),
        ]
        for n_val in (32, 40, 48, 56):
            for idx, (sd, cls) in enumerate(diamond_unsat[n_val]):
                unsat_suite.append((f"Diamond-{n_val}-U{idx}", n_val, cls))
        unit_res = run_unit_tests(unsat_suite)

        # --------------------------------------------------------------------
        # PART 1: Diagnostic of Start Quality (V(x0) & Hamming d_H(x0, x*))
        # --------------------------------------------------------------------
        print("\n" + "=" * 92, flush=True)
        print("PART 1: WARM-START DIAGNOSTIC — V(x0), HAMMING d_H(x0, x*)/n & SUBSPACE ALIGNMENT", flush=True)
        print("=" * 92, flush=True)
        p1_jobs: List[Tuple[str, int, int, List[Clause]]] = []
        for n_val in (24, 32, 40, 48, 56):
            for sd, cls in diamond_sat[n_val]:
                p1_jobs.append((f"Diamond-{n_val}", n_val, sd, cls))
        for i in range(6):
            p1_jobs.append(("Grotzsch-e", grotzsch_sat[0], 700 + i, grotzsch_sat[1]))
        for sd, cls in tseitin_sat_list:
            p1_jobs.append(("Tseitin-Prism-24", 24, sd, cls))

        p1_raw = pool.map(_worker_part1_instance, p1_jobs)

        # Cache solutions for Part 3 trajectory tracing
        sols_cache: Dict[Tuple[str, int], List[Tuple[int, ...]]] = {}
        for n_val in (32, 40, 48, 56):
            for sd, cls in diamond_sat[n_val]:
                # Quick 1-solution reference for Part 3 trajectory distance if needed
                r_sol = db.solve_cdcl_2wl(n_val, cls, max_conflicts=100000, timeout_sec=2.0)
                if r_sol.status == "SAT" and r_sol.model is not None:
                    sols_cache[(f"Diamond-{n_val}", sd)] = [
                        tuple(1 if r_sol.model.get(v, False) else 0 for v in range(1, n_val + 1))
                    ]

        # Summarize Part 1 by family + Unique vs Multi split
        p1_by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in p1_raw:
            p1_by_fam[row["fam"]].append(row)

        p1_summary: Dict[str, Any] = {}
        methods_p1 = [
            "Random", "Lap-PCA(0.25n)",
            "Signed-PCA(0.20n)", "Signed-PCA(0.25n)", "Signed-PCA(0.35n)",
            "Signed-PCA-Grad(0.25n)",
        ]

        print("\n  [1A] Geometric Alignment & Eigendecomposition Cost (Jacobi vs Block-Power):", flush=True)
        print(f"  {'Benchmark':<18} | {'Inst (U/M)':>10} | {'||Px*||^2/n':>11} | {'LapCap':>7} | {'|<v1,x*>|':>9} | "
              f"{'Corr_R':>7} | {'Corr_S':>7} | {'Jac ms':>7} | {'BP ms':>6} | {'FB%':>4}", flush=True)
        print("  " + "-" * 108, flush=True)
        for fam in ("Diamond-24", "Diamond-32", "Diamond-40", "Diamond-48", "Diamond-56", "Grotzsch-e", "Tseitin-Prism-24"):
            rows = p1_by_fam[fam]
            n_u = sum(1 for r in rows if r["is_unique"])
            n_m = len(rows) - n_u
            cap_s = statistics.mean(r["subspace_cap_sig"] for r in rows)
            cap_l = statistics.mean(r["subspace_cap_lap"] for r in rows)
            ov1 = statistics.mean(r["top1_overlap"] for r in rows)
            cr = statistics.mean(r["corr_rand"] for r in rows)
            cs = statistics.mean(r["corr_sig"] for r in rows)
            mj = statistics.mean(r["ms_jac_sig"] for r in rows)
            mb = statistics.mean(r["ms_bp"] for r in rows)
            fb = 100.0 * statistics.mean(1.0 if r["is_fallback"] else 0.0 for r in rows)
            print(f"  {fam:<18} | {len(rows):>2} ({n_u:>2}/{n_m:<2})  | {cap_s:>11.3f} | {cap_l:>7.3f} | {ov1:>9.3f} | "
                  f"{cr:>+7.3f} | {cs:>+7.3f} | {mj:>7.1f} | {mb:>6.1f} | {fb:>3.0f}%", flush=True)
            p1_summary[fam] = {
                "count": len(rows), "n_unique": n_u, "n_multi": n_m,
                "cap_sig": cap_s, "cap_lap": cap_l, "top1_overlap": ov1,
                "corr_rand": cr, "corr_sig": cs, "ms_jac": mj, "ms_bp": mb, "fb_pct": fb,
                "budgets": {},
            }

        for B_str in ("50", "200"):
            print(f"\n  [1B] Start Quality at B_init = {B_str} probes: Mean V(x0) / Mean d_H(x0, x*)/n:", flush=True)
            print(f"  {'Benchmark':<17} | {'Random':>14} | {'Lap(0.25n)':>14} | {'Sig(0.20n)':>14} | "
                  f"{'Sig(0.25n)':>14} | {'Sig(0.35n)':>14} | {'SigGrad(.25)':>14}", flush=True)
            print("  " + "-" * 116, flush=True)
            for fam in ("Diamond-24", "Diamond-32", "Diamond-40", "Diamond-48", "Diamond-56", "Grotzsch-e", "Tseitin-Prism-24"):
                rows = p1_by_fam[fam]
                cells = []
                b_dict: Dict[str, Any] = {}
                for m_name in methods_p1:
                    mv = statistics.mean(r["budgets"][B_str][m_name]["V"] for r in rows)
                    md = statistics.mean(r["budgets"][B_str][m_name]["dH"] for r in rows)
                    mh = 100.0 * statistics.mean(r["budgets"][B_str][m_name]["hit"] for r in rows)
                    b_dict[m_name] = {"mean_V": mv, "mean_dH": md, "hit_pct": mh}
                    cells.append(f"{mv:>5.2f}/{md:.3f}")
                # Paired sign test of Signed-PCA(0.25n) vs Random on V and dH
                v_w = sum(1 for r in rows if r["budgets"][B_str]["Signed-PCA(0.25n)"]["V"] < r["budgets"][B_str]["Random"]["V"])
                v_l = sum(1 for r in rows if r["budgets"][B_str]["Signed-PCA(0.25n)"]["V"] > r["budgets"][B_str]["Random"]["V"])
                d_w = sum(1 for r in rows if r["budgets"][B_str]["Signed-PCA(0.25n)"]["dH"] < r["budgets"][B_str]["Random"]["dH"])
                d_l = sum(1 for r in rows if r["budgets"][B_str]["Signed-PCA(0.25n)"]["dH"] > r["budgets"][B_str]["Random"]["dH"])
                b_dict["sig25_vs_rand_V"] = {"w": v_w, "l": v_l, "p": sign_test_pvalue(v_w, v_l)}
                b_dict["sig25_vs_rand_dH"] = {"w": d_w, "l": d_l, "p": sign_test_pvalue(d_w, d_l)}
                p1_summary[fam]["budgets"][B_str] = b_dict
                print(f"  {fam:<17} | " + " | ".join(f"{c:>14}" for c in cells), flush=True)

        # Unique-SAT vs Multi-SAT pooled across Diamond n=24..56
        diam_rows = [r for r in p1_raw if r["fam"].startswith("Diamond-")]
        uniq_rows = [r for r in diam_rows if r["is_unique"]]
        multi_rows = [r for r in diam_rows if not r["is_unique"]]
        p1_split: Dict[str, Any] = {}
        print("\n  [1C] Diamond-SAT Pooled Unique-SAT vs Multi-SAT (B_init = 50 & 200):", flush=True)
        for tag, sub in (("Unique-SAT", uniq_rows), ("Multi-SAT", multi_rows), ("All-Diamond", diam_rows)):
            p1_split[tag] = {"count": len(sub)}
            for B_str in ("50", "200"):
                rv = statistics.mean(r["budgets"][B_str]["Random"]["V"] for r in sub)
                rd = statistics.mean(r["budgets"][B_str]["Random"]["dH"] for r in sub)
                lv = statistics.mean(r["budgets"][B_str]["Lap-PCA(0.25n)"]["V"] for r in sub)
                ld = statistics.mean(r["budgets"][B_str]["Lap-PCA(0.25n)"]["dH"] for r in sub)
                sv = statistics.mean(r["budgets"][B_str]["Signed-PCA(0.25n)"]["V"] for r in sub)
                sdh = statistics.mean(r["budgets"][B_str]["Signed-PCA(0.25n)"]["dH"] for r in sub)
                gv = statistics.mean(r["budgets"][B_str]["Signed-PCA-Grad(0.25n)"]["V"] for r in sub)
                gdh = statistics.mean(r["budgets"][B_str]["Signed-PCA-Grad(0.25n)"]["dH"] for r in sub)
                vw = sum(1 for r in sub if r["budgets"][B_str]["Signed-PCA(0.25n)"]["V"] < r["budgets"][B_str]["Random"]["V"])
                vl = sum(1 for r in sub if r["budgets"][B_str]["Signed-PCA(0.25n)"]["V"] > r["budgets"][B_str]["Random"]["V"])
                dw = sum(1 for r in sub if r["budgets"][B_str]["Signed-PCA(0.25n)"]["dH"] < r["budgets"][B_str]["Random"]["dH"])
                dl = sum(1 for r in sub if r["budgets"][B_str]["Signed-PCA(0.25n)"]["dH"] > r["budgets"][B_str]["Random"]["dH"])
                pv = sign_test_pvalue(vw, vl)
                pd = sign_test_pvalue(dw, dl)
                p1_split[tag][B_str] = {
                    "Rand": [rv, rd], "Lap25": [lv, ld], "Sig25": [sv, sdh], "SigGrad25": [gv, gdh],
                    "V_wl": [vw, vl, pv], "dH_wl": [dw, dl, pd],
                }
                print(f"    {tag:<11} (N={len(sub):>2}) B={B_str:<3}: Rand={rv:.2f}/{rd:.3f} | Lap={lv:.2f}/{ld:.3f} | "
                      f"Sig25={sv:.2f}/{sdh:.3f} (V:{vw}W/{vl}L p={pv:.4g}, dH:{dw}W/{dl}L p={pd:.4g}) | "
                      f"SigGrad={gv:.2f}/{gdh:.3f}", flush=True)

        # --------------------------------------------------------------------
        # PART 2: Full Solver Tournament (Equal Work Budget & Equal Wall-Clock)
        # --------------------------------------------------------------------
        print("\n" + "=" * 92, flush=True)
        print("PART 2: FULL SOLVER TOURNAMENT — EQUAL WORK BUDGET & EQUAL WALL-CLOCK (INCL. JACOBI!)", flush=True)
        print("=" * 92, flush=True)

        # Tight, discriminating budgets calibrated per n so differences are clearly visible
        p2_jobs = []
        diamond_cfg = [
            # (n, flip_budget, quat_steps, wall_ms)
            (32, 1800, 300, 65.0),
            (40, 2600, 360, 110.0),
            (48, 3600, 420, 180.0),
            (56, 4800, 480, 270.0),
        ]
        for n_val, fl_b, q_st, w_ms in diamond_cfg:
            for sd, cls in diamond_sat[n_val]:
                p2_jobs.append((f"Diamond-{n_val}", n_val, sd, cls, fl_b, q_st, w_ms, sols_cache.get((f"Diamond-{n_val}", sd))))

        # Structured benchmarks
        for i in range(10):
            p2_jobs.append(("Grotzsch-e", 33, 800 + i, grotzsch_sat[1], 1200, 240, 0.0, None))
        for sd, cls in twosat_list:
            p2_jobs.append(("2-SAT-36", 36, sd, cls, 800, 180, 0.0, None))
        for sd, cls in threecol_list:
            p2_jobs.append(("3-COL-45", 45, sd, cls, 1600, 300, 0.0, None))
        for sd, cls in tseitin_sat_list:
            p2_jobs.append(("Tseitin-24", 24, sd, cls, 1200, 240, 0.0, None))

        p2_raw = pool.map(_worker_part2_instance, p2_jobs)

    p2_by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in p2_raw:
        p2_by_fam[row["fam"]].append(row)

    discrete_solvers = ["WalkSAT(Rand)", "SignedPCA->WalkSAT", "M04(Rand)", "SignedPCA->M04", "SignedPCA-Rst->M04"]
    quat_solvers = ["4D-QuatDiv(Rand)", "SignedPCA->4D-QuatDiv", "kD-QuatDiv(Pure)", "kD-QuatDiv->4D-QuatDiv"]
    fams_order = ["Diamond-32", "Diamond-40", "Diamond-48", "Diamond-56", "Grotzsch-e", "2-SAT-36", "3-COL-45", "Tseitin-24"]

    p2_summary: Dict[str, Any] = {"eq_work": {}, "eq_wall": {}, "paired_tests": {}, "part3_trap": {}}

    print("\n  [2A] EQUAL WORK-EQUIVALENT BUDGET — DISCRETE SOLVERS (% solved | median flips | mean total ms):", flush=True)
    for fam in fams_order:
        rows = p2_by_fam[fam]
        p2_summary["eq_work"][fam] = {}
        print(f"\n  --- {fam} (N={len(rows)}, mean Jacobi={statistics.mean(r['ms_jac'] for r in rows):.1f}ms, "
              f"BP={statistics.mean(r['ms_bp'] for r in rows):.1f}ms) ---", flush=True)
        for s_name in discrete_solvers:
            sub = [r["eq_work"][s_name] for r in rows]
            n_sol = sum(1 for x in sub if x["solved"])
            pct = 100.0 * n_sol / len(sub)
            med_fl = statistics.median(x["flips"] for x in sub)
            med_fl_sol = statistics.median([x["flips"] for x in sub if x["solved"]]) if n_sol > 0 else float("nan")
            mean_ms = statistics.mean(x["ms"] for x in sub)
            mean_ms_nj = statistics.mean(x.get("ms_no_jac", x["ms"]) for x in sub)
            p2_summary["eq_work"][fam][s_name] = {
                "solved": n_sol, "total": len(sub), "pct": pct,
                "med_flips_all": med_fl, "med_flips_solved": None if math.isnan(med_fl_sol) else med_fl_sol,
                "mean_ms_tot": mean_ms, "mean_ms_no_jac": mean_ms_nj,
            }
            print(f"    {s_name:<22}: {n_sol:>2}/{len(sub):<2} ({pct:>5.1f}%) | med_fl={med_fl:>6.0f} | "
                  f"ms(incl.Jac)={mean_ms:>6.1f} | ms(noJac)={mean_ms_nj:>5.1f}", flush=True)

        for s_name in quat_solvers:
            sub = [r["eq_work"][s_name] for r in rows]
            n_sol = sum(1 for x in sub if x["solved"])
            pct = 100.0 * n_sol / len(sub)
            med_st = statistics.median(x["steps"] for x in sub)
            mean_ms = statistics.mean(x["ms"] for x in sub)
            mean_ms_nj = statistics.mean(x.get("ms_no_jac", x["ms"]) for x in sub)
            p2_summary["eq_work"][fam][s_name] = {
                "solved": n_sol, "total": len(sub), "pct": pct,
                "med_steps_all": med_st, "mean_ms_tot": mean_ms, "mean_ms_no_jac": mean_ms_nj,
            }
            print(f"    {s_name:<22}: {n_sol:>2}/{len(sub):<2} ({pct:>5.1f}%) | med_st={med_st:>6.0f} | "
                  f"ms(incl.Jac)={mean_ms:>6.1f} | ms(noJac)={mean_ms_nj:>5.1f}", flush=True)

    # Pooled Diamond-SAT (N=70 across n=32, 40, 48, 56) paired statistical tests
    diam_p2 = [r for r in p2_raw if r["fam"].startswith("Diamond-")]
    print("\n  [2B] POOLED DIAMOND-SAT (N=70, n=32..56) — PAIRED STATISTICAL TESTS (Equal Work Budget):", flush=True)
    pairs_to_test = [
        ("SignedPCA->WalkSAT", "WalkSAT(Rand)", "flips"),
        ("SignedPCA->M04", "M04(Rand)", "flips"),
        ("SignedPCA-Rst->M04", "M04(Rand)", "flips"),
        ("SignedPCA->4D-QuatDiv", "4D-QuatDiv(Rand)", "steps"),
        ("kD-QuatDiv(Pure)", "4D-QuatDiv(Rand)", "steps"),
        ("kD-QuatDiv->4D-QuatDiv", "4D-QuatDiv(Rand)", "steps"),
    ]
    for a_name, b_name, metric in pairs_to_test:
        sol_a = sum(1 for r in diam_p2 if r["eq_work"][a_name]["solved"])
        sol_b = sum(1 for r in diam_p2 if r["eq_work"][b_name]["solved"])
        # McNemar discordances
        mc_win = sum(1 for r in diam_p2 if r["eq_work"][a_name]["solved"] and not r["eq_work"][b_name]["solved"])
        mc_los = sum(1 for r in diam_p2 if not r["eq_work"][a_name]["solved"] and r["eq_work"][b_name]["solved"])
        p_mc = mcnemar_pvalue(mc_win, mc_los)
        # Paired sign test on work (winner = solved while other failed, or both solved with fewer flips/steps)
        w_cnt = 0
        l_cnt = 0
        for r in diam_p2:
            ra, rb = r["eq_work"][a_name], r["eq_work"][b_name]
            if ra["solved"] and not rb["solved"]:
                w_cnt += 1
            elif rb["solved"] and not ra["solved"]:
                l_cnt += 1
            elif ra["solved"] and rb["solved"]:
                if ra[metric] < rb[metric]:
                    w_cnt += 1
                elif ra[metric] > rb[metric]:
                    l_cnt += 1
        p_sg = sign_test_pvalue(w_cnt, l_cnt)
        med_a = statistics.median(r["eq_work"][a_name][metric] for r in diam_p2)
        med_b = statistics.median(r["eq_work"][b_name][metric] for r in diam_p2)
        ms_a = statistics.mean(r["eq_work"][a_name]["ms"] for r in diam_p2)
        ms_b = statistics.mean(r["eq_work"][b_name]["ms"] for r in diam_p2)
        p2_summary["paired_tests"][f"{a_name}_vs_{b_name}"] = {
            "sol_a": sol_a, "sol_b": sol_b, "total": len(diam_p2),
            "mcnemar_w": mc_win, "mcnemar_l": mc_los, "p_mcnemar": p_mc,
            "sign_w": w_cnt, "sign_l": l_cnt, "p_sign": p_sg,
            "med_a": med_a, "med_b": med_b, "ms_a": ms_a, "ms_b": ms_b,
        }
        print(f"    {a_name:<23} vs {b_name:<18}: {sol_a:>2}/{len(diam_p2)} vs {sol_b:>2}/{len(diam_p2)} | "
              f"McNemar +{mc_win}/-{mc_los} (p={p_mc:.4g}) | Work {w_cnt}W/{l_cnt}L (p={p_sg:.4g}) | "
              f"med={med_a:.0f} vs {med_b:.0f} | ms={ms_a:.1f} vs {ms_b:.1f}", flush=True)

    # Strict Equal Wall-Clock Tournament
    print("\n  [2C] STRICT EQUAL WALL-CLOCK TOURNAMENT (INCLUDING JACOBI / BLOCK-POWER OVERHEAD!):", flush=True)
    wall_names = [
        "WalkSAT(Rand)", "M04(Rand)", "SignedPCA(Jac)->M04", "SignedPCA(BP)->M04",
        "4D-QuatDiv(Rand)", "SignedPCA(Jac)->4D-Quat", "SignedPCA(BP)->4D-Quat",
    ]
    print(f"  {'Benchmark (Budget)':<20} | " + " | ".join(f"{w[:13]:>13}" for w in wall_names), flush=True)
    print("  " + "-" * 130, flush=True)
    for n_val, _, _, w_ms in diamond_cfg:
        fam = f"Diamond-{n_val}"
        rows = p2_by_fam[fam]
        p2_summary["eq_wall"][fam] = {"budget_ms": w_ms}
        cells = []
        for wn in wall_names:
            ns = sum(1 for r in rows if r["eq_wall"][wn]["solved"])
            pct = 100.0 * ns / len(rows)
            med_ms = statistics.median(r["eq_wall"][wn]["ms"] for r in rows)
            p2_summary["eq_wall"][fam][wn] = {"solved": ns, "total": len(rows), "pct": pct, "med_ms": med_ms}
            cells.append(f"{ns:>2}/{len(rows)} ({pct:>4.0f}%)")
        print(f"  {fam + f' ({w_ms:.0f}ms)':<20} | " + " | ".join(f"{c:>13}" for c in cells), flush=True)

    # Pooled wall-clock summary + McNemar
    p2_summary["eq_wall"]["Pooled_Diamond"] = {}
    cells_all = []
    for wn in wall_names:
        ns = sum(1 for r in diam_p2 if r["eq_wall"][wn]["solved"])
        pct = 100.0 * ns / len(diam_p2)
        med_ms = statistics.median(r["eq_wall"][wn]["ms"] for r in diam_p2)
        p2_summary["eq_wall"]["Pooled_Diamond"][wn] = {"solved": ns, "total": len(diam_p2), "pct": pct, "med_ms": med_ms}
        cells_all.append(f"{ns:>2}/{len(diam_p2)} ({pct:>4.0f}%)")
    print("  " + "-" * 130, flush=True)
    print(f"  {'POOLED (N=70)':<20} | " + " | ".join(f"{c:>13}" for c in cells_all), flush=True)
    for a_w, b_w in [
        ("SignedPCA(Jac)->M04", "M04(Rand)"),
        ("SignedPCA(BP)->M04", "M04(Rand)"),
        ("SignedPCA(Jac)->4D-Quat", "4D-QuatDiv(Rand)"),
        ("SignedPCA(BP)->4D-Quat", "4D-QuatDiv(Rand)"),
    ]:
        mw = sum(1 for r in diam_p2 if r["eq_wall"][a_w]["solved"] and not r["eq_wall"][b_w]["solved"])
        ml = sum(1 for r in diam_p2 if not r["eq_wall"][a_w]["solved"] and r["eq_wall"][b_w]["solved"])
        pm = mcnemar_pvalue(mw, ml)
        med_a = p2_summary["eq_wall"]["Pooled_Diamond"][a_w]["med_ms"]
        med_b = p2_summary["eq_wall"]["Pooled_Diamond"][b_w]["med_ms"]
        p2_summary["eq_wall"][f"McNemar_{a_w}_vs_{b_w}"] = {"w": mw, "l": ml, "p": pm, "med_ms_a": med_a, "med_ms_b": med_b}
        print(f"    Wall-Clock McNemar {a_w:<23} vs {b_w:<16}: +{mw}/-{ml} (p={pm:.4g}) | med_ms={med_a:.1f} vs {med_b:.1f}", flush=True)

    # ------------------------------------------------------------------------
    # PART 3: Mechanistic Analysis of the Warm-Start Trap / Basin Escape
    # ------------------------------------------------------------------------
    print("\n" + "=" * 92, flush=True)
    print("PART 3: WARM-START TRAP & BASIN-ESCAPE MECHANISTIC DIAGNOSTIC (Diamond-SAT n=32..56)", flush=True)
    print("=" * 92, flush=True)
    for s_name in ("WalkSAT(Rand)", "SignedPCA->WalkSAT", "M04(Rand)", "SignedPCA->M04"):
        sub = [r["eq_work"][s_name] for r in diam_p2]
        sol_sub = [x for x in sub if x["solved"]]
        v0_mean = statistics.mean(x["v0"] for x in sub)
        bar_mean = statistics.mean(x["max_v_barrier"] for x in sub)
        bar_sol = statistics.mean(x["max_v_barrier"] for x in sol_sub) if sol_sub else 0.0
        dh0_list = [x["init_dh"] / float(r["n"]) for r, x in zip(diam_p2, sub) if x["init_dh"] >= 0]
        dhm_list = [x["dh_moved"] / float(r["n"]) for r, x in zip(diam_p2, sub) if x["solved"] and x["dh_moved"] >= 0]
        local_hits = sum(1 for v in dhm_list if v < 0.25)
        rec = {
            "mean_v0": v0_mean,
            "mean_barrier_all": bar_mean,
            "mean_barrier_solved": bar_sol,
            "mean_init_dh_norm": statistics.mean(dh0_list) if dh0_list else None,
            "mean_dh_moved_norm": statistics.mean(dhm_list) if dhm_list else None,
            "local_basin_hit_frac": (local_hits / len(dhm_list)) if dhm_list else None,
            "n_solved": len(sol_sub),
        }
        p2_summary["part3_trap"][s_name] = rec
        dhm_str = f"{rec['mean_dh_moved_norm']:.3f} (local<0.25n: {100*rec['local_basin_hit_frac']:.1f}%)" if rec["mean_dh_moved_norm"] is not None else "n/a"
        print(f"  {s_name:<20}: V(x0)={v0_mean:>5.2f} | max_barrier(all/sol)={bar_mean:>5.2f}/{bar_sol:>5.2f} | "
              f"dH_init/n={rec['mean_init_dh_norm']:.3f} | dH_moved/n={dhm_str}", flush=True)

    # Save structured JSON results
    total_sec = time.perf_counter() - t_global
    payload = {
        "meta": {
            "track": 61,
            "hypothesis": "G37",
            "elapsed_sec": total_sec,
            "workers": n_workers,
        },
        "unit_tests": unit_res,
        "part1_summary": p1_summary,
        "part1_unique_multi_split": p1_split,
        "part2_summary": p2_summary,
    }
    out_json = os.path.join(THIS_DIR, "results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nDONE in {total_sec:.2f}s. Saved results to {os.path.relpath(out_json, REPO_ROOT)}.", flush=True)


if __name__ == "__main__":
    main()
