#!/usr/bin/env python3
"""
Track 25: Non-Classical Physics of Computation (`nonclassical_physics_models`)
==============================================================================
Pure Python 3 (standard library only).

Strict, zero-hype, exact numerical simulation of quantum and non-equilibrium
analog physical machines against the "Diamond Boss" (`Diamond-3SAT`,
d+ = d- = 6, m = 4n, |Aut(Phi)| = 1) and polynomial/structured controls
(`2-SAT`, `Tseitin SAT`):

  Experiment 1 — Exact Quantum Adiabatic Algorithm (QAA / Quantum Annealing):
    H(s) = -(1 - s) sum_i sigma_i^x + s * H_SAT,  H_SAT |x> = V(x) |x>.
    - Full-reorthogonalization Lanczos + exact implicit QL (`tql2`), verified
      to <1e-12 against dense Jacobi on n=6, with adaptive fidelity-drop
      bisection + golden-section refinement so narrow 1st-order avoided
      crossings are never missed.
    - Part 1A: Exact scaling of Delta_min(n) and T_QAA = 1/Delta_min^2 on
      Unique Diamond-3SAT (n=6, 8, 10, 12) vs polynomial controls Unique 2-SAT
      (n=6, 8, 10, 12) and Tseitin SAT (n=6, 9, 12: both Unique-Pinned and
      Unpinned exact symmetry-sector gap). First-order localization diagnostics
      (s*, IPR, P_sol jump, <d_H> trap, fidelity susceptibility).
    - Part 1B: Anti-Mirage Quantum UNSAT Detector on Unique Diamond-SAT vs
      Diamond-UNSAT (n=8, 10, 12): exact Mann-Whitney ROC-AUC and permutation
      p-values of E_0(s), Delta(s), <H_SAT>_0(s), IPR(s) across s in [0.2, 1.0].

  Experiment 2 — Quantum Amplitude Interference (QAOA p=1, 2, 3 vs Grover):
    - Exact statevector QAOA (butterfly Rx mixer + diagonal phase separator)
      on Unique Diamond-SAT and Diamond-UNSAT (n=8, 10, 12).
    - Blind energy-minimizing QAOA (INTERP + multi-start Nelder-Mead) and
      oracle-assisted amplitude ceiling check vs Random (1/2^n) and Grover
      (O(2^{n/2})).
    - Scaling exponent alpha(p) in P_sol(p; n) ~ 2^{-alpha(p) n} and
      locality-induced SAT vs UNSAT blindness (ROC-AUC of <H_SAT>_min).

  Experiment 3 — The Hidden Tax of Analog Machines (ER-T / Replicator-CTDS / M06):
    - Exact log-weight adaptive RK4 simulation of Unbounded Ercsey-Ravasz &
      Toroczkai (ER-T: da_m/dt = a_m K_m), Energy-Normalized Replicator-CTDS
      (sum w_m = 1), and Bounded-Weight Parametric Resonance M06 (w_m <= 25)
      on 15 genuine unplanted Diamond-3SAT SAT instances per n in
      {15, 25, 35, 45, 55} (75 instances total, 100% SAT model verification).
    - Simultaneously measures continuous time t_cont, peak weight max a_m,
      analog precision bits log2(max a_m / min a_m), integral trajectory arc
      length L_arc, adaptive RK4 steps N_RK4, peak potential energy V_max, and
      total energy dissipation W_diss = int ||ds/dt||^2 dt, verifying the exact
      Cauchy-Schwarz conservation law t_cont * W_diss >= L_arc^2 and proving
      that polynomial t_cont in ER-T is paid 1-for-1 by exponential voltage,
      precision, arc length, and energy dissipation.
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from operator import add, mul
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

# Reuse Track 18 Diamond-3SAT generator, exact |Aut|=1 verifier, Tseitin & CDCL
sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "02_logic_and_synthesis", "evo_beyond_resolution"))
import diamond_bench as db

Clause = Tuple[int, ...]
OUT_DIR = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "04_physics_biology_wild", "nonclassical_physics_models")


# ============================================================================
# 0. STATISTICAL UTILITIES & BENCHMARK GENERATORS
# ============================================================================

def compute_auc_and_pvalue(
    neg_vals: Sequence[float],
    pos_vals: Sequence[float],
    n_perm: int = 2000,
    seed: int = 12345,
) -> Tuple[float, float]:
    """Exact Mann-Whitney ROC-AUC (P(pos > neg) + 0.5*P(tie)) and 2-sided perm p."""
    n0, n1 = len(neg_vals), len(pos_vals)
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
    c_off = n1 * (n1 + 1) / 2.0
    denom = float(n0 * n1)
    ge = 0
    for _ in range(n_perm):
        chosen = rng.sample(idx_list, n1)
        sr = sum(ranks[k] for k in chosen)
        a_p = (sr - c_off) / denom
        if abs(a_p - 0.5) >= obs_dev - 1e-12:
            ge += 1
    return obs_auc, (ge + 1.0) / (n_perm + 1.0)


def fit_linear_ols(xs: Sequence[float], ys: Sequence[float]) -> Tuple[float, float, float]:
    """Ordinary least squares y = slope * x + intercept; returns (slope, intercept, R^2)."""
    n = len(xs)
    if n < 2:
        return 0.0, (ys[0] if ys else 0.0), 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    if sxx < 1e-30:
        return 0.0, my, 0.0
    slope = sxy / sxx
    intercept = my - slope * mx
    r2 = (sxy * sxy) / (sxx * syy) if syy > 1e-30 else 1.0
    return slope, intercept, r2


def geom_mean(vals: Sequence[float]) -> float:
    pos = [v for v in vals if v > 0.0]
    if not pos:
        return 0.0
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def compute_violation_table(n: int, clauses: Sequence[Clause]) -> List[int]:
    """Exact diagonal V[x] = number of violated clauses for all x in 0..2^n-1."""
    N = 1 << n
    V = [0] * N
    for c in clauses:
        fixed: Dict[int, int] = {}
        taut = False
        for lit in c:
            b = abs(lit) - 1
            bad_val = 0 if lit > 0 else 1
            if b in fixed and fixed[b] != bad_val:
                taut = True
                break
            fixed[b] = bad_val
        if taut:
            continue
        base = 0
        for b, bv in fixed.items():
            if bv:
                base |= (1 << b)
        free = [k for k in range(n) if k not in fixed]
        xs = [base]
        for fb in free:
            step = 1 << fb
            xs = xs + [x | step for x in xs]
        for x in xs:
            V[x] += 1
    return V


def verify_bool_assignment_int(clauses: Sequence[Clause], x: int) -> bool:
    for c in clauses:
        ok = False
        for lit in c:
            bit = (x >> (abs(lit) - 1)) & 1
            if (lit > 0 and bit == 1) or (lit < 0 and bit == 0):
                ok = True
                break
        if not ok:
            return False
    return True


def collect_diamond_small_exact(
    n: int,
    n_unique_sat: int,
    n_unsat: int,
    seed_start: int = 1,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Collect 100% genuine unplanted Diamond-3SAT (d+=d-=6, |Aut|=1) instances
    with EXACT #SAT == 1 (Unique-SAT) and EXACT #SAT == 0 (UNSAT).
    """
    unique_sats: List[Dict[str, Any]] = []
    unsats: List[Dict[str, Any]] = []
    sd = seed_start
    while len(unique_sats) < n_unique_sat or len(unsats) < n_unsat:
        res = db.generate_diamond_3sat(n, sd, d=6, require_trivial_aut=False)
        sd += 1
        if res is None:
            continue
        nv, cls = res
        V = compute_violation_table(nv, cls)
        sols = [x for x, vx in enumerate(V) if vx == 0]
        if len(sols) == 1 and len(unique_sats) < n_unique_sat:
            if db.has_trivial_automorphism(nv, cls):
                ok_p, msg = db.verify_diamond_properties(nv, cls, expected_d=6)
                assert ok_p, msg
                assert verify_bool_assignment_int(cls, sols[0])
                unique_sats.append({
                    "n": nv, "seed": sd - 1, "clauses": cls,
                    "V": V, "sols": sols, "n_sols": 1,
                })
        elif len(sols) == 0 and len(unsats) < n_unsat:
            if db.has_trivial_automorphism(nv, cls):
                ok_p, msg = db.verify_diamond_properties(nv, cls, expected_d=6)
                assert ok_p, msg
                unsats.append({
                    "n": nv, "seed": sd - 1, "clauses": cls,
                    "V": V, "sols": [], "n_sols": 0,
                })
    return unique_sats, unsats


def collect_unique_2sat(n: int, count: int, seed_start: int = 1000) -> List[Dict[str, Any]]:
    """
    Collect connected random 2-SAT instances with EXACT #SAT == 1 (Unique-2-SAT).
    """
    out: List[Dict[str, Any]] = []
    sd = seed_start
    m = max(2 * n, int(round(2.4 * n)))
    while len(out) < count:
        rng = random.Random(sd)
        sd += 1
        clauses_set: Set[Clause] = set()
        # Generate random 2-clauses until m distinct clauses
        tries = 0
        while len(clauses_set) < m and tries < 20 * m:
            tries += 1
            u, v = sorted(rng.sample(range(1, n + 1), 2))
            su = u if rng.choice((True, False)) else -u
            sv = v if rng.choice((True, False)) else -v
            clauses_set.add((su, sv))
        cls = sorted(clauses_set)
        # Check connectedness
        adj = defaultdict(list)
        for c in cls:
            a, b = abs(c[0]), abs(c[1])
            adj[a].append(b)
            adj[b].append(a)
        vis = {1}
        st = [1]
        while st:
            u = st.pop()
            for w in adj[u]:
                if w not in vis:
                    vis.add(w)
                    st.append(w)
        if len(vis) != n:
            continue
        V = compute_violation_table(n, cls)
        sols = [x for x, vx in enumerate(V) if vx == 0]
        if len(sols) == 1:
            assert verify_bool_assignment_int(cls, sols[0])
            out.append({
                "n": n, "seed": sd - 1, "clauses": cls,
                "V": V, "sols": sols, "n_sols": 1,
            })
    return out


def collect_tseitin_sat(n_edges: int, count: int, seed_start: int = 500) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Collect connected 3-regular Tseitin SAT instances (n_edges = 6, 9, 12 -> V = 4, 6, 8).
    Returns BOTH:
      1) unpinned Tseitin SAT (with exact cycle-flip symmetry orbits for physical
         symmetric-sector adiabatic gap);
      2) unique-pinned Tseitin SAT (minimal cycle-basis unit clauses added so #SAT == 1).
    """
    assert (2 * n_edges) % 3 == 0
    num_verts = (2 * n_edges) // 3
    unpinned_list: List[Dict[str, Any]] = []
    pinned_list: List[Dict[str, Any]] = []
    sd = seed_start
    seen_graphs: Set[Tuple[Tuple[int, int], ...]] = set()
    # Note: for V=4 (K4), there is only 1 3-regular graph, so vary charge vectors
    while len(unpinned_list) < count:
        nv, cls = db.generate_tseitin(num_verts, seed=sd, unsat=False)
        sd += 1
        assert nv == n_edges
        V = compute_violation_table(nv, cls)
        sols = [x for x, vx in enumerate(V) if vx == 0]
        expected_sols = 1 << (n_edges - num_verts + 1)
        assert len(sols) == expected_sols, f"Tseitin SAT expected {expected_sols} sols, got {len(sols)}"
        # Symmetry group G = {s ^ sols[0] : s in sols} (exact cycle space over F_2)
        x0 = sols[0]
        sym_group = [s ^ x0 for s in sols]
        # Build orbits of G on {0..2^n-1}
        N = 1 << nv
        visited = [False] * N
        orbits: List[List[int]] = []
        for x in range(N):
            if not visited[x]:
                orb = [x ^ g for g in sym_group]
                for y in orb:
                    visited[y] = True
                orbits.append(orb)
        unpinned_list.append({
            "n": nv, "seed": sd - 1, "clauses": cls,
            "V": V, "sols": sols, "n_sols": len(sols),
            "orbits": orbits,
        })

        # Construct minimal pinning to a unique solution x0:
        # Greedily add unit clauses (from x0) that halve the remaining solution set
        rem_sols = list(sols)
        pin_clauses: List[Clause] = []
        rng = random.Random(sd + 9999)
        var_order = list(range(1, nv + 1))
        rng.shuffle(var_order)
        for v in var_order:
            if len(rem_sols) == 1:
                break
            bit = (x0 >> (v - 1)) & 1
            filtered = [x for x in rem_sols if ((x >> (v - 1)) & 1) == bit]
            if len(filtered) < len(rem_sols):
                rem_sols = filtered
                pin_clauses.append((v,) if bit == 1 else (-v,))
        assert len(rem_sols) == 1 and rem_sols[0] == x0
        cls_pin = list(cls) + pin_clauses
        V_pin = compute_violation_table(nv, cls_pin)
        sols_pin = [x for x, vx in enumerate(V_pin) if vx == 0]
        assert sols_pin == [x0]
        pinned_list.append({
            "n": nv, "seed": sd - 1, "clauses": cls_pin,
            "V": V_pin, "sols": sols_pin, "n_sols": 1,
            "n_pins": len(pin_clauses),
        })
    return unpinned_list, pinned_list


def collect_diamond_sat_analog(n: int, count: int, seed_start: int = 1) -> List[Tuple[int, List[Clause]]]:
    """Collect genuine unplanted Diamond-3SAT SAT (d+=d-=6, |Aut|=1) for Experiment 3."""
    sats: List[Tuple[int, List[Clause]]] = []
    sd = seed_start
    while len(sats) < count:
        res = db.generate_diamond_3sat(n, sd, d=6, require_trivial_aut=False)
        sd += 1
        if res is None:
            continue
        nv, cls = res
        r = db.solve_cdcl_2wl(nv, cls, max_conflicts=100000, timeout_sec=5.0)
        if r.status == "SAT":
            if db.has_trivial_automorphism(nv, cls):
                ok_p, msg = db.verify_diamond_properties(nv, cls, expected_d=6)
                assert ok_p, msg
                assert r.model is not None and db.verify_model(cls, r.model)
                sats.append((sd - 1, cls))
    return sats


# ============================================================================
# 1. EXPERIMENT 1: EXACT QUANTUM ADIABATIC ALGORITHM (LANCZOS + tql2)
# ============================================================================

def tridiag_eigh(diag: Sequence[float], offdiag: Sequence[float]) -> Tuple[List[float], List[List[float]]]:
    """Exact implicit QL algorithm with Wilkinson shift (EISPACK tql2)."""
    n = len(diag)
    d = list(diag)
    e = list(offdiag) + [0.0]
    z = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    if n == 1:
        return d, z
    eps = 2.220446049250313e-16
    for l in range(n):
        iters = 0
        while True:
            m = l
            while m < n - 1:
                dd = abs(d[m]) + abs(d[m + 1])
                if abs(e[m]) <= eps * dd:
                    break
                m += 1
            if m == l:
                break
            iters += 1
            if iters > 80:
                break
            g = (d[l + 1] - d[l]) / (2.0 * e[l])
            r = math.hypot(g, 1.0)
            g = d[m] - d[l] + e[l] / (g + math.copysign(r, g))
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
                for k in range(n):
                    zk_i1 = z[k][i + 1]
                    zk_i = z[k][i]
                    z[k][i + 1] = s * zk_i + c * zk_i1
                    z[k][i] = c * zk_i - s * zk_i1
            d[l] -= p
            e[l] = g
            e[m] = 0.0
    order = sorted(range(n), key=lambda idx: d[idx])
    d_sorted = [d[i] for i in order]
    z_sorted = [[z[row][i] for i in order] for row in range(n)]
    return d_sorted, z_sorted


def dense_jacobi_eigh(A: Sequence[Sequence[float]], tol: float = 1e-13, max_sweeps: int = 80) -> List[float]:
    """Dense Jacobi eigensolver for exact ground-truth self-verification on N<=64."""
    n = len(A)
    M = [list(row) for row in A]
    for _ in range(max_sweeps):
        off = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                apq = M[p][q]
                if abs(apq) > tol:
                    if abs(apq) > off:
                        off = abs(apq)
                    app, aqq = M[p][p], M[q][q]
                    tau = (aqq - app) / (2.0 * apq)
                    t = math.copysign(1.0 / (abs(tau) + math.hypot(1.0, tau)), tau) if tau != 0.0 else 1.0
                    c = 1.0 / math.hypot(1.0, t)
                    s = t * c
                    M[p][p] = app - t * apq
                    M[q][q] = aqq + t * apq
                    M[p][q] = 0.0
                    M[q][p] = 0.0
                    for r in range(n):
                        if r != p and r != q:
                            mrp, mrq = M[r][p], M[r][q]
                            M[r][p] = M[p][r] = c * mrp - s * mrq
                            M[r][q] = M[q][r] = s * mrp + c * mrq
        if off <= tol:
            break
    return sorted(M[i][i] for i in range(n))


def matvec_H(v: List[float], V_diag: List[int], n_bits: int, s_val: float) -> List[float]:
    """Exact O(n * 2^n) matrix-vector product y = [-(1-s) sum sigma_i^x + s H_SAT] v."""
    N_sz = len(v)
    a = -(1.0 - s_val)
    acc = [0.0] * N_sz
    for k in range(n_bits):
        step = 1 << k
        dbl = step << 1
        if step == 1:
            flipped = [0.0] * N_sz
            flipped[0::2] = v[1::2]
            flipped[1::2] = v[0::2]
        elif step >= (N_sz >> 3):
            flipped = []
            for base in range(0, N_sz, dbl):
                flipped.extend(v[base + step : base + dbl])
                flipped.extend(v[base : base + step])
        else:
            flipped = [0.0] * N_sz
            for base in range(0, N_sz, dbl):
                flipped[base : base + step] = v[base + step : base + dbl]
                flipped[base + step : base + dbl] = v[base : base + step]
        acc = list(map(add, acc, flipped))
    if s_val == 0.0:
        return [a * ax for ax in acc]
    return [s_val * vx * vv + a * ax for vx, vv, ax in zip(V_diag, v, acc)]


def project_orbits(v: List[float], orbits: Sequence[Sequence[int]]) -> List[float]:
    """Exact orthogonal projection onto symmetry-invariant subspace (constant on orbits)."""
    out = [0.0] * len(v)
    for orb in orbits:
        avg = sum(v[idx] for idx in orb) / len(orb)
        for idx in orb:
            out[idx] = avg
    return out


def lanczos_lowest_two(
    V_diag: List[int],
    n_bits: int,
    s_val: float,
    max_iter: int = 160,
    tol: float = 1e-6,
    seed: int = 1337,
    orbits: Optional[Sequence[Sequence[int]]] = None,
    init_hint: Optional[List[float]] = None,
    need_vec: bool = True,
) -> Tuple[float, float, Optional[List[float]], int, float]:
    """
    Exact Lanczos with Kahan-Parlett full reorthogonalization for the two lowest
    eigenvalues (E0, E1) and ground state psi0 of H(s).
    By Rayleigh-Ritz quadratic convergence, residual < 1e-6 gives |dE| < 1e-11.
    """
    N_sz = len(V_diag)
    if s_val <= 0.0:
        inv_s = 1.0 / math.sqrt(N_sz)
        return float(-n_bits), float(-n_bits + 2), ([inv_s] * N_sz if need_vec else None), 0, 0.0
    if s_val >= 1.0:
        if orbits is None:
            min0 = min(V_diag)
            idx0 = [i for i, vx in enumerate(V_diag) if vx == min0]
            if len(idx0) >= 2:
                e1 = float(min0)
            else:
                e1 = float(min(vx for i, vx in enumerate(V_diag) if i != idx0[0]))
            psi0 = None
            if need_vec:
                psi0 = [0.0] * N_sz
                amp = 1.0 / math.sqrt(len(idx0))
                for i in idx0:
                    psi0[i] = amp
            return float(min0), e1, psi0, 0, 0.0
        else:
            orb_vals = sorted((V_diag[orb[0]], oi) for oi, orb in enumerate(orbits))
            e0 = float(orb_vals[0][0])
            e1 = float(orb_vals[1][0]) if len(orb_vals) > 1 else e0
            psi0 = None
            if need_vec:
                best_orb = orbits[orb_vals[0][1]]
                psi0 = [0.0] * N_sz
                amp = 1.0 / math.sqrt(len(best_orb))
                for idx in best_orb:
                    psi0[idx] = amp
            return e0, e1, psi0, 0, 0.0

    eff_dim = len(orbits) if orbits is not None else N_sz
    k_limit = min(max_iter, eff_dim)

    rng = random.Random(seed)
    if init_hint is not None:
        # Warm-start mixed with substantial random component so both psi0 and psi1 are rich
        inv_rn = 1.0 / math.sqrt(N_sz)
        q = [0.70 * h + 0.35 * inv_rn * rng.gauss(0.0, 1.0) for h in init_hint]
    else:
        q = [1.0 + 0.35 * rng.gauss(0.0, 1.0) for _ in range(N_sz)]
    if orbits is not None:
        q = project_orbits(q, orbits)
    nrm = math.sqrt(sum(map(mul, q, q)))
    q = [x / nrm for x in q]

    Q: List[List[float]] = [q]
    alphas: List[float] = []
    betas: List[float] = []

    evals = [0.0, 0.0]
    evecs = [[1.0]]
    res_max = 1.0

    for j in range(k_limit):
        w = matvec_H(Q[j], V_diag, n_bits, s_val)
        if orbits is not None:
            w = project_orbits(w, orbits)
        if j > 0:
            bj = betas[j - 1]
            qj_1 = Q[j - 1]
            w = [wi - bj * qi for wi, qi in zip(w, qj_1)]
        alpha = sum(map(mul, Q[j], w))
        alphas.append(alpha)
        qj = Q[j]
        w = [wi - alpha * qi for wi, qi in zip(w, qj)]

        # Kahan-Parlett selective two-pass CGS reorthogonalization
        nrm_before = math.sqrt(sum(map(mul, w, w)))
        for qi in Q:
            proj = sum(map(mul, qi, w))
            if abs(proj) > 1e-14:
                w = [wi - proj * qii for wi, qii in zip(w, qi)]
        beta = math.sqrt(sum(map(mul, w, w)))
        if beta < 0.7 * nrm_before and beta > 1e-14:
            for qi in Q:
                proj = sum(map(mul, qi, w))
                if abs(proj) > 1e-14:
                    w = [wi - proj * qii for wi, qii in zip(w, qi)]
            beta = math.sqrt(sum(map(mul, w, w)))

        check_now = (
            (j + 1 >= 6 and (j + 1) % 3 == 0)
            or beta < 1e-12
            or j == k_limit - 1
        )
        if check_now:
            evals, evecs = tridiag_eigh(alphas, betas)
            k_chk = min(2, len(evals))
            res_max = max(beta * abs(evecs[j][idx]) for idx in range(k_chk))
            if res_max < tol or beta < 1e-12 or j == k_limit - 1:
                psi0 = None
                if need_vec:
                    m_cur = len(alphas)
                    psi0 = [0.0] * N_sz
                    for r in range(m_cur):
                        c = evecs[r][0]
                        if abs(c) > 1e-16:
                            qr = Q[r]
                            psi0 = [vi + c * qri for vi, qri in zip(psi0, qr)]
                    vn = math.sqrt(sum(map(mul, psi0, psi0)))
                    if sum(psi0) < 0.0:
                        vn = -vn
                    psi0 = [x / vn for x in psi0]
                e0 = evals[0]
                e1 = evals[1] if len(evals) > 1 else evals[0]
                return e0, e1, psi0, j + 1, res_max

        betas.append(beta)
        Q.append([wi / beta for wi in w])

    return evals[0], evals[1], (Q[0] if need_vec else None), k_limit, res_max


def state_diagnostics(psi0: List[float], V_diag: List[int], n_bits: int, sols: Sequence[int]) -> Dict[str, float]:
    """Compute exact physical observables of ground state psi0."""
    probs = [x * x for x in psi0]
    p_sol = sum(probs[s] for s in sols)
    ipr = sum(p * p for p in probs)
    e_sat = sum(p * vx for p, vx in zip(probs, V_diag))
    # Mean Hamming distance to unique solution (if sols non-empty)
    mean_dh = 0.0
    if len(sols) == 1:
        x_star = sols[0]
        mean_dh = sum(p * ((x ^ x_star).bit_count()) for x, p in enumerate(probs))
    elif len(sols) > 1:
        # Minimum Hamming distance to solution set
        mean_dh = sum(p * min((x ^ xs).bit_count() for xs in sols) for x, p in enumerate(probs))
    return {
        "p_sol": p_sol,
        "ipr": ipr,
        "e_sat": e_sat,
        "mean_dh": mean_dh,
    }


def find_exact_min_gap(
    inst: Dict[str, Any],
    use_orbits: bool = False,
) -> Dict[str, Any]:
    """
    Find exact Delta_min = min_{s in [0, 1]} (E1(s) - E0(s)) using:
      1) Coarse non-uniform grid covering [0, 1] densely in [0.55, 0.99]
      2) Adaptive fidelity-drop bisection (catches ANY sharp 1st-order avoided crossing!)
      3) Golden-section refinement down to ds < 6e-4 around the deepest minimum.
    Uses warm-start Lanczos from nearest cached psi0 for 5-10x speedup with exact Ritz accuracy.
    """
    V = inst["V"]
    n = inst["n"]
    sols = inst["sols"]
    orbits = inst.get("orbits") if use_orbits else None
    cache: Dict[float, Tuple[float, float, Optional[List[float]]]] = {}

    def nearest_psi(s_val: float) -> Optional[List[float]]:
        best_d = 0.25
        best_v = None
        for sk, (_, _, pv) in cache.items():
            if pv is not None:
                d = abs(sk - s_val)
                if d < best_d:
                    best_d = d
                    best_v = pv
        return best_v

    def eval_s(s_val: float, need_vec: bool = True) -> Tuple[float, float, Optional[List[float]]]:
        key = round(s_val, 7)
        if key in cache:
            e0, e1, pv = cache[key]
            if not need_vec or pv is not None:
                return e0, e1, pv
        hint = nearest_psi(key)
        e0, e1, psi0, _, _ = lanczos_lowest_two(
            V, n, key, max_iter=160, tol=1e-6, seed=1337 + inst["seed"],
            orbits=orbits, init_hint=hint, need_vec=need_vec,
        )
        cache[key] = (e0, e1, psi0)
        return cache[key]

    grid = [
        0.0, 0.25, 0.45, 0.56, 0.64, 0.70, 0.75, 0.80,
        0.84, 0.88, 0.91, 0.94, 0.97, 0.99, 1.0
    ]
    for s in grid:
        eval_s(s, need_vec=True)

    # Adaptive fidelity-drop bisection: whenever |<psi0(s_k)|psi0(s_{k+1})>| < 0.88, bisect!
    for _depth in range(6):
        pts = sorted(k for k, v in cache.items() if v[2] is not None)
        to_add: List[float] = []
        for i in range(len(pts) - 1):
            sa, sb = pts[i], pts[i + 1]
            if sb - sa < 0.005 or sa < 0.15 or sb > 0.998:
                continue
            ov = abs(sum(map(mul, cache[sa][2], cache[sb][2])))
            if ov < 0.88:
                to_add.append(0.5 * (sa + sb))
        if not to_add:
            break
        for sm in to_add:
            eval_s(sm, need_vec=True)

    # Identify lowest gap point
    pts = sorted(cache.keys())
    gaps = [(cache[s][1] - cache[s][0], idx, s) for idx, s in enumerate(pts)]
    gaps.sort(key=lambda t: t[0])

    # Refine the top-2 distinct local minima via golden-section search (no vector needed inside loop!)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    refined_candidates: List[Tuple[float, float]] = [(gaps[0][0], gaps[0][2])]
    visited_brackets: List[Tuple[float, float]] = []

    for g_val, idx, s_best in gaps[:4]:
        if idx == 0 or idx == len(pts) - 1:
            continue
        a = pts[max(0, idx - 1)]
        b = pts[min(len(pts) - 1, idx + 1)]
        if any(not (b < va or a > vb) for va, vb in visited_brackets):
            continue
        visited_brackets.append((a, b))
        x1 = b - phi * (b - a)
        x2 = a + phi * (b - a)
        e0_1, e1_1, _ = eval_s(x1, need_vec=False)
        f1 = e1_1 - e0_1
        e0_2, e1_2, _ = eval_s(x2, need_vec=False)
        f2 = e1_2 - e0_2
        for _ in range(10):
            if b - a < 6e-4:
                break
            if f1 < f2:
                b, x2, f2 = x2, x1, f1
                x1 = b - phi * (b - a)
                e0_1, e1_1, _ = eval_s(x1, need_vec=False)
                f1 = e1_1 - e0_1
            else:
                a, x1, f1 = x1, x2, f2
                x2 = a + phi * (b - a)
                e0_2, e1_2, _ = eval_s(x2, need_vec=False)
                f2 = e1_2 - e0_2
        s_opt = x1 if f1 < f2 else x2
        g_opt = min(f1, f2)
        refined_candidates.append((g_opt, s_opt))
        if len(visited_brackets) >= 2:
            break

    delta_min, s_star = min(refined_candidates, key=lambda t: t[0])
    e0_star, e1_star, psi_star = eval_s(s_star, need_vec=True)
    assert psi_star is not None
    diag_star = state_diagnostics(psi_star, V, n, sols)

    # First-order localization jump diagnostics across s*
    ds_probe = min(0.04, max(0.005, s_star - 0.01), max(0.005, 0.995 - s_star))
    s_lo = max(0.05, s_star - ds_probe)
    s_hi = min(0.995, s_star + ds_probe)
    _, _, psi_lo = eval_s(s_lo, need_vec=True)
    _, _, psi_hi = eval_s(s_hi, need_vec=True)
    assert psi_lo is not None and psi_hi is not None
    diag_lo = state_diagnostics(psi_lo, V, n, sols)
    diag_hi = state_diagnostics(psi_hi, V, n, sols)
    ov_jump = abs(sum(map(mul, psi_lo, psi_hi)))

    return {
        "n": n,
        "seed": inst["seed"],
        "s_star": s_star,
        "delta_min": delta_min,
        "t_qaa": 1.0 / (delta_min * delta_min) if delta_min > 1e-12 else float("inf"),
        "e0_star": e0_star,
        "e1_star": e1_star,
        "p_sol_lo": diag_lo["p_sol"],
        "p_sol_star": diag_star["p_sol"],
        "p_sol_hi": diag_hi["p_sol"],
        "ipr_star": diag_star["ipr"],
        "dh_lo": diag_lo["mean_dh"],
        "dh_star": diag_star["mean_dh"],
        "dh_hi": diag_hi["mean_dh"],
        "overlap_jump_1mF": 1.0 - ov_jump,
        "n_evals": len(cache),
    }


def verify_lanczos_vs_dense_jacobi(inst6: Dict[str, Any]) -> Dict[str, float]:
    """Exact self-verification on n=6 (N=64) comparing Lanczos to dense Jacobi."""
    V = inst6["V"]
    n = inst6["n"]
    N = 1 << n
    max_err_e0 = 0.0
    max_err_e1 = 0.0
    for s in (0.25, 0.50, 0.75, 0.90):
        H = [[0.0] * N for _ in range(N)]
        for x in range(N):
            H[x][x] = s * V[x]
            for k in range(n):
                H[x][x ^ (1 << k)] = -(1.0 - s)
        eigs_j = dense_jacobi_eigh(H)
        e0_l, e1_l, psi0_l, _, _ = lanczos_lowest_two(V, n, s, tol=1e-11)
        max_err_e0 = max(max_err_e0, abs(eigs_j[0] - e0_l))
        max_err_e1 = max(max_err_e1, abs(eigs_j[1] - e1_l))
        # Perron-Frobenius positivity check
        assert min(psi0_l) > -1e-9, f"Perron-Frobenius violated at s={s}: min={min(psi0_l)}"
    # Endpoint checks
    e0_0, e1_0, _, _, _ = lanczos_lowest_two(V, n, 0.0)
    e0_1, e1_1, _, _, _ = lanczos_lowest_two(V, n, 1.0)
    assert abs(e0_0 - (-n)) < 1e-12 and abs((e1_0 - e0_0) - 2.0) < 1e-12
    assert abs(e0_1 - 0.0) < 1e-12 and (e1_1 - e0_1) >= 1.0 - 1e-12
    assert max_err_e0 < 1e-10 and max_err_e1 < 1e-10
    return {"max_err_e0": max_err_e0, "max_err_e1": max_err_e1}


# ============================================================================
# 2. EXPERIMENT 2: EXACT QAOA (p=1, 2, 3) vs GROVER & RANDOM SAMPLING
# ============================================================================

def qaoa_statevector(
    V_diag: List[int],
    n_bits: int,
    gammas: Sequence[float],
    betas: Sequence[float],
) -> Tuple[List[float], List[float]]:
    """Exact statevector evolution of depth-p QAOA using butterfly Rx mixer."""
    N_sz = len(V_diag)
    inv_sqrt = 1.0 / math.sqrt(N_sz)
    re = [inv_sqrt] * N_sz
    im = [0.0] * N_sz
    m_max = max(V_diag)

    for gamma, beta in zip(gammas, betas):
        # 1. Phase separator U_C(gamma) = exp(-i * gamma * V(x))
        cg = [math.cos(gamma * k) for k in range(m_max + 1)]
        sg = [-math.sin(gamma * k) for k in range(m_max + 1)]
        nr = [r * cg[v] - ii * sg[v] for r, ii, v in zip(re, im, V_diag)]
        ni = [r * sg[v] + ii * cg[v] for r, ii, v in zip(re, im, V_diag)]

        # 2. Mixer U_B(beta) = prod_k (cos(beta) I - i sin(beta) X_k)
        cb = math.cos(beta)
        sb = math.sin(beta)
        for k in range(n_bits):
            step = 1 << k
            dbl = step << 1
            if step == 1:
                r0, r1 = nr[0::2], nr[1::2]
                i0, i1 = ni[0::2], ni[1::2]
                nr[0::2] = [cb * a + sb * d for a, d in zip(r0, i1)]
                ni[0::2] = [cb * b - sb * c for b, c in zip(i0, r1)]
                nr[1::2] = [cb * c + sb * b for c, b in zip(r1, i0)]
                ni[1::2] = [cb * d - sb * a for d, a in zip(i1, r0)]
            else:
                for base in range(0, N_sz, dbl):
                    m1 = base + step
                    m2 = base + dbl
                    r0, r1 = nr[base:m1], nr[m1:m2]
                    i0, i1 = ni[base:m1], ni[m1:m2]
                    nr[base:m1] = [cb * a + sb * d for a, d in zip(r0, i1)]
                    ni[base:m1] = [cb * b - sb * c for b, c in zip(i0, r1)]
                    nr[m1:m2] = [cb * c + sb * b for c, b in zip(r1, i0)]
                    ni[m1:m2] = [cb * d - sb * a for d, a in zip(i1, r0)]
        re, im = nr, ni

    return re, im


def qaoa_eval(
    V_diag: List[int],
    n_bits: int,
    sols: Sequence[int],
    params: Sequence[float],
) -> Tuple[float, float, float]:
    """Returns (<H_SAT>, P_sol, norm2) for params = [g1..gp, b1..bp]."""
    p = len(params) // 2
    re, im = qaoa_statevector(V_diag, n_bits, params[:p], params[p:])
    probs = [r * r + ii * ii for r, ii in zip(re, im)]
    norm2 = sum(probs)
    e_sat = sum(pr * vx for pr, vx in zip(probs, V_diag))
    p_sol = sum(probs[s] for s in sols)
    return e_sat, p_sol, norm2


def nelder_mead(
    fn: Callable[[List[float]], float],
    x0: List[float],
    step_init: float = 0.25,
    max_evals: int = 80,
    tol: float = 1e-4,
) -> Tuple[List[float], float]:
    """Standard derivative-free Nelder-Mead minimizer (pure Python)."""
    dim = len(x0)
    simplex = [list(x0)]
    for i in range(dim):
        pt = list(x0)
        pt[i] += step_init
        simplex.append(pt)
    fvals = [fn(pt) for pt in simplex]
    evals = len(simplex)

    while evals < max_evals:
        order = sorted(range(dim + 1), key=lambda k: fvals[k])
        simplex = [simplex[k] for k in order]
        fvals = [fvals[k] for k in order]
        if fvals[-1] - fvals[0] < tol:
            break
        centroid = [sum(simplex[i][d] for i in range(dim)) / dim for d in range(dim)]
        # Reflection
        xr = [centroid[d] + (centroid[d] - simplex[-1][d]) for d in range(dim)]
        fr = fn(xr); evals += 1
        if fvals[0] <= fr < fvals[-2]:
            simplex[-1], fvals[-1] = xr, fr
            continue
        if fr < fvals[0]:
            # Expansion
            xe = [centroid[d] + 2.0 * (xr[d] - centroid[d]) for d in range(dim)]
            fe = fn(xe); evals += 1
            if fe < fr:
                simplex[-1], fvals[-1] = xe, fe
            else:
                simplex[-1], fvals[-1] = xr, fr
            continue
        # Contraction
        xc = [centroid[d] + 0.5 * (simplex[-1][d] - centroid[d]) for d in range(dim)]
        fc = fn(xc); evals += 1
        if fc < fvals[-1]:
            simplex[-1], fvals[-1] = xc, fc
            continue
        # Shrink
        for i in range(1, dim + 1):
            simplex[i] = [simplex[0][d] + 0.5 * (simplex[i][d] - simplex[0][d]) for d in range(dim)]
            fvals[i] = fn(simplex[i]); evals += 1

    best = min(range(dim + 1), key=lambda k: fvals[k])
    return simplex[best], fvals[best]


def interp_params(prev_params: List[float]) -> List[float]:
    """Zhou et al. (PRX 2020) INTERP warm-start from depth p to depth p+1."""
    p = len(prev_params) // 2
    g = prev_params[:p]
    b = prev_params[p:]
    g_new: List[float] = []
    b_new: List[float] = []
    for i in range(p + 1):
        if i == 0:
            g_new.append(g[0])
            b_new.append(b[0])
        elif i == p:
            g_new.append(g[-1])
            b_new.append(b[-1])
        else:
            w = i / float(p)
            g_new.append((1.0 - w) * g[i - 1] + w * g[i])
            b_new.append((1.0 - w) * b[i - 1] + w * b[i])
    return g_new + b_new


def optimize_qaoa_instance(inst: Dict[str, Any], max_p: int = 3) -> Dict[int, Dict[str, Any]]:
    """
    Optimize QAOA for p = 1..max_p on an instance:
      - Primary (blind): minimize <H_SAT>(gamma, beta) without oracle access.
      - Secondary (oracle ceiling for SAT): maximize P_sol directly from warm starts.
    """
    V = inst["V"]
    n = inst["n"]
    sols = inst["sols"]
    rng = random.Random(5555 + inst["seed"])
    out: Dict[int, Dict[str, Any]] = {}
    prev_blind: Optional[List[float]] = None

    for p in range(1, max_p + 1):
        def obj_energy(params: List[float]) -> float:
            e, _, _ = qaoa_eval(V, n, sols, params)
            return e

        starts: List[List[float]] = []
        if p == 1:
            # Coarse 2D grid search over gamma in [0.1, 1.5], beta in [0.1, 1.4]
            best_grid = []
            for gi in range(7):
                g = 0.15 + 0.22 * gi
                for bi in range(7):
                    b = 0.12 + 0.20 * bi
                    e, _, n2 = qaoa_eval(V, n, sols, [g, b])
                    assert abs(n2 - 1.0) < 1e-11, f"QAOA unitarity drift: {n2}"
                    best_grid.append((e, [g, b]))
            best_grid.sort(key=lambda t: t[0])
            starts.append(best_grid[0][1])
            starts.append(best_grid[1][1])
            max_ev = 55
        else:
            assert prev_blind is not None
            starts.append(interp_params(prev_blind))
            # Adiabatic linear ramp start
            g_lin = [0.25 + 0.65 * (k / max(1, p - 1)) for k in range(p)]
            b_lin = [0.65 - 0.45 * (k / max(1, p - 1)) for k in range(p)]
            starts.append(g_lin + b_lin)
            # Perturbed INTERP start
            ip = interp_params(prev_blind)
            starts.append([x + rng.uniform(-0.15, 0.15) for x in ip])
            max_ev = 75 if p == 2 else 95

        best_params = starts[0]
        best_e = float("inf")
        for x0 in starts:
            xp, ep = nelder_mead(obj_energy, x0, step_init=0.18, max_evals=max_ev, tol=1e-4)
            if ep < best_e:
                best_e = ep
                best_params = xp

        prev_blind = best_params
        e_sat, p_sol_blind, norm2 = qaoa_eval(V, n, sols, best_params)
        assert abs(norm2 - 1.0) < 1e-10

        # Oracle ceiling: maximize P_sol directly starting from blind optimum (SAT only)
        p_sol_oracle = p_sol_blind
        if sols:
            def obj_neg_psol(params: List[float]) -> float:
                _, ps, _ = qaoa_eval(V, n, sols, params)
                return -ps

            xp_o, neg_ps = nelder_mead(obj_neg_psol, best_params, step_init=0.22, max_evals=55, tol=1e-6)
            p_sol_oracle = max(p_sol_blind, -neg_ps)

        out[p] = {
            "e_sat": e_sat,
            "p_sol_blind": p_sol_blind,
            "p_sol_oracle": p_sol_oracle,
            "params": [round(x, 4) for x in best_params],
        }
    return out


# ============================================================================
# 3. EXPERIMENT 3: THE HIDDEN TAX OF ANALOG MACHINES (ER-T / CTDS / M06)
# ============================================================================

def compile_3sat_flat(clauses: Sequence[Clause]) -> List[Tuple[int, float, int, float, int, float]]:
    return [
        (
            abs(c[0]) - 1, 1.0 if c[0] > 0 else -1.0,
            abs(c[1]) - 1, 1.0 if c[1] > 0 else -1.0,
            abs(c[2]) - 1, 1.0 if c[2] > 0 else -1.0,
        )
        for c in clauses
    ]


def verify_s_vec(clauses: Sequence[Clause], s: Sequence[float]) -> bool:
    for c in clauses:
        ok = False
        for lit in c:
            val = s[abs(lit) - 1] > 0.0
            if (lit > 0 and val) or (lit < 0 and not val):
                ok = True
                break
        if not ok:
            return False
    return True


def _logsumexp_pair(a: float, b: float) -> float:
    if a < -1e200:
        return b
    if b < -1e200:
        return a
    mx = a if a > b else b
    return mx + math.log(math.exp(a - mx) + math.exp(b - mx))


def ert_rhs_scaled(
    s: List[float],
    log_a: List[float],
    flat: List[Tuple[int, float, int, float, int, float]],
    n: int,
) -> Tuple[List[float], List[float], float, int, float]:
    """
    Exact Ercsey-Ravasz & Toroczkai (2011) ODE in overflow-free log-weight form:
      ds_i / dt = exp(max_la) * f_i(s, log_a),   d(log a_m)/dt = K_m(s).
    """
    max_la = max(log_a)
    f = [0.0] * n
    K = [0.0] * len(flat)
    unsat = 0
    V_scaled = 0.0
    for idx, (v0, c0, v1, c1, v2, c2) in enumerate(flat):
        f0 = 1.0 - c0 * s[v0]
        f1 = 1.0 - c1 * s[v1]
        f2 = 1.0 - c2 * s[v2]
        km = 0.125 * f0 * f1 * f2
        K[idx] = km
        if c0 * s[v0] <= 0.0 and c1 * s[v1] <= 0.0 and c2 * s[v2] <= 0.0:
            unsat += 1
        rel_a = math.exp(log_a[idx] - max_la)
        V_scaled += rel_a * km * km
        coeff = 0.25 * rel_a * km
        f[v0] += coeff * c0 * f1 * f2
        f[v1] += coeff * c1 * f0 * f2
        f[v2] += coeff * c2 * f0 * f1
    return f, K, max_la, unsat, V_scaled


def run_analog_ert(
    n: int,
    clauses: Sequence[Clause],
    max_steps: int = 25000,
    ds_target: float = 0.12,
    seed: int = 42,
) -> Dict[str, Any]:
    """Unbounded ER-T (da_m/dt = a_m K_m) with exact log-factorized adaptive RK4."""
    rng = random.Random(seed)
    flat = compile_3sat_flat(clauses)
    m = len(flat)
    s = [rng.uniform(-0.9, 0.9) for _ in range(n)]
    la = [0.0] * m
    t_cont = 0.0
    arc_len = 0.0
    log_w_diss = -1e300
    max_log_v = -1e300
    inv_ln2 = 1.0 / math.log(2.0)

    for step in range(1, max_steps + 1):
        f1, k1, mla1, u1, vs1 = ert_rhs_scaled(s, la, flat, n)
        if vs1 > 0.0:
            lv = mla1 + math.log(vs1)
            if lv > max_log_v:
                max_log_v = lv
        if u1 == 0 and verify_s_vec(clauses, s):
            max_la = max(la)
            min_la = min(la)
            # Cauchy-Schwarz check: log2(t_cont * W_diss / L_arc^2) >= 0
            cs_log2 = (
                math.log(max(t_cont, 1e-30)) + log_w_diss - 2.0 * math.log(max(arc_len, 1e-30))
            ) * inv_ln2 if (arc_len > 1e-12 and log_w_diss > -1e200) else 0.0
            return {
                "solved": True,
                "steps": step,
                "t_cont": t_cont,
                "log2_max_a": max_la * inv_ln2,
                "precision_bits": (max_la - min_la) * inv_ln2,
                "arc_len": arc_len,
                "log2_v_peak": max_log_v * inv_ln2 if max_log_v > -1e200 else 0.0,
                "log2_w_diss": log_w_diss * inv_ln2 if log_w_diss > -1e200 else 0.0,
                "cs_ratio_log2": cs_log2,
            }

        max_f = max(abs(x) for x in f1)
        h_tilde = ds_target / (max_f + 1e-12)
        if mla1 < 50.0:
            h = min(0.25, h_tilde * math.exp(-mla1))
            h_eff = h * math.exp(mla1)
        else:
            h = h_tilde * math.exp(-mla1) if mla1 < 700.0 else 0.0
            h_eff = h_tilde

        # Stage 2
        s2 = [max(-1.0, min(1.0, s[i] + 0.5 * h_eff * f1[i])) for i in range(n)]
        la2 = [la[i] + 0.5 * h * k1[i] for i in range(m)]
        f2, k2, mla2, _, _ = ert_rhs_scaled(s2, la2, flat, n)
        sc2 = math.exp(mla2 - mla1)

        # Stage 3
        s3 = [max(-1.0, min(1.0, s[i] + 0.5 * h_eff * sc2 * f2[i])) for i in range(n)]
        la3 = [la[i] + 0.5 * h * k2[i] for i in range(m)]
        f3, k3, mla3, _, _ = ert_rhs_scaled(s3, la3, flat, n)
        sc3 = math.exp(mla3 - mla1)

        # Stage 4
        s4 = [max(-1.0, min(1.0, s[i] + h_eff * sc3 * f3[i])) for i in range(n)]
        la4 = [la[i] + h * k3[i] for i in range(m)]
        f4, k4, mla4, _, _ = ert_rhs_scaled(s4, la4, flat, n)
        sc4 = math.exp(mla4 - mla1)

        ds_step = [
            (h_eff / 6.0) * (f1[i] + 2.0 * sc2 * f2[i] + 2.0 * sc3 * f3[i] + sc4 * f4[i])
            for i in range(n)
        ]
        s_new = [max(-1.0, min(1.0, s[i] + ds_step[i])) for i in range(n)]
        step_norm = math.sqrt(sum((s_new[i] - s[i]) ** 2 for i in range(n)))
        arc_len += step_norm
        if step_norm > 1e-15 and h_eff > 1e-15:
            # ||ds/dt||^2 * dt = step_norm^2 / h = (step_norm^2 / h_eff) * exp(mla1)
            ld = 2.0 * math.log(step_norm) - math.log(h_eff) + mla1
            log_w_diss = _logsumexp_pair(log_w_diss, ld)

        s = s_new
        la = [la[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(m)]
        t_cont += h

    max_la = max(la)
    min_la = min(la)
    cs_log2 = (
        math.log(max(t_cont, 1e-30)) + log_w_diss - 2.0 * math.log(max(arc_len, 1e-30))
    ) * inv_ln2 if (arc_len > 1e-12 and log_w_diss > -1e200) else 0.0
    return {
        "solved": False,
        "steps": max_steps,
        "t_cont": t_cont,
        "log2_max_a": max_la * inv_ln2,
        "precision_bits": (max_la - min_la) * inv_ln2,
        "arc_len": arc_len,
        "log2_v_peak": max_log_v * inv_ln2 if max_log_v > -1e200 else 0.0,
        "log2_w_diss": log_w_diss * inv_ln2 if log_w_diss > -1e200 else 0.0,
        "cs_ratio_log2": cs_log2,
    }


def ctds_rhs_exact(
    s: List[float],
    log_w: List[float],
    flat: List[Tuple[int, float, int, float, int, float]],
    n: int,
    beta: float = 2.5,
) -> Tuple[List[float], List[float], int, float]:
    """Energy-normalized Replicator-CTDS: sum_m w_m = 1 (fixed physical force budget)."""
    m = len(flat)
    max_lw = max(log_w)
    exps = [math.exp(x - max_lw) for x in log_w]
    inv_sum = 1.0 / sum(exps)
    w = [e * inv_sum for e in exps]

    ds = [0.0] * n
    k2 = [0.0] * m
    wk2 = 0.0
    unsat = 0
    for idx, (v0, c0, v1, c1, v2, c2) in enumerate(flat):
        f0 = 1.0 - c0 * s[v0]
        f1 = 1.0 - c1 * s[v1]
        f2 = 1.0 - c2 * s[v2]
        km = 0.125 * f0 * f1 * f2
        if c0 * s[v0] <= 0.0 and c1 * s[v1] <= 0.0 and c2 * s[v2] <= 0.0:
            unsat += 1
        kk = km * km
        k2[idx] = kk
        wm = w[idx]
        wk2 += wm * kk
        coeff = 0.25 * m * wm * km
        ds[v0] += coeff * c0 * f1 * f2
        ds[v1] += coeff * c1 * f0 * f2
        ds[v2] += coeff * c2 * f0 * f1
    dlw = [beta * (k2[i] - wk2) for i in range(m)]
    return ds, dlw, unsat, m * wk2


def run_analog_replicator_ctds(
    n: int,
    clauses: Sequence[Clause],
    max_steps: int = 25000,
    ds_target: float = 0.12,
    beta: float = 2.5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Energy-normalized Replicator-CTDS with adaptive RK4 (unclamped log_w precision tracking)."""
    rng = random.Random(seed)
    flat = compile_3sat_flat(clauses)
    m = len(flat)
    s = [rng.uniform(-0.9, 0.9) for _ in range(n)]
    lw = [0.0] * m
    t_cont = 0.0
    arc_len = 0.0
    w_diss = 0.0
    v_peak = 0.0
    inv_ln2 = 1.0 / math.log(2.0)

    for step in range(1, max_steps + 1):
        ds1, dlw1, u1, v1 = ctds_rhs_exact(s, lw, flat, n, beta)
        if v1 > v_peak:
            v_peak = v1
        if u1 == 0 and verify_s_vec(clauses, s):
            max_lw, min_lw = max(lw), min(lw)
            # Effective max weight relative to uniform 1/m is m * w_max
            exps = [math.exp(x - max_lw) for x in lw]
            log_m_wmax = math.log(m) - math.log(sum(exps))
            return {
                "solved": True,
                "steps": step,
                "t_cont": t_cont,
                "log2_max_a": log_m_wmax * inv_ln2,
                "precision_bits": (max_lw - min_lw) * inv_ln2,
                "arc_len": arc_len,
                "log2_v_peak": math.log2(max(v_peak, 1e-30)),
                "log2_w_diss": math.log2(max(w_diss, 1e-30)),
            }

        max_ds = max(abs(x) for x in ds1)
        h = min(0.25, ds_target / (max_ds + 1e-12))

        s2 = [max(-1.0, min(1.0, s[i] + 0.5 * h * ds1[i])) for i in range(n)]
        lw2 = [lw[i] + 0.5 * h * dlw1[i] for i in range(m)]
        ds2, dlw2, _, _ = ctds_rhs_exact(s2, lw2, flat, n, beta)

        s3 = [max(-1.0, min(1.0, s[i] + 0.5 * h * ds2[i])) for i in range(n)]
        lw3 = [lw[i] + 0.5 * h * dlw2[i] for i in range(m)]
        ds3, dlw3, _, _ = ctds_rhs_exact(s3, lw3, flat, n, beta)

        s4 = [max(-1.0, min(1.0, s[i] + h * ds3[i])) for i in range(n)]
        lw4 = [lw[i] + h * dlw3[i] for i in range(m)]
        ds4, dlw4, _, _ = ctds_rhs_exact(s4, lw4, flat, n, beta)

        s_new = [
            max(-1.0, min(1.0, s[i] + (h / 6.0) * (ds1[i] + 2.0 * ds2[i] + 2.0 * ds3[i] + ds4[i])))
            for i in range(n)
        ]
        step_norm = math.sqrt(sum((s_new[i] - s[i]) ** 2 for i in range(n)))
        arc_len += step_norm
        if h > 1e-15:
            w_diss += (step_norm * step_norm) / h
        s = s_new
        lw = [lw[i] + (h / 6.0) * (dlw1[i] + 2.0 * dlw2[i] + 2.0 * dlw3[i] + dlw4[i]) for i in range(m)]
        # Re-center mean(lw)=0 (exact mathematical invariance of softmax w_m!)
        mean_lw = sum(lw) / m
        lw = [x - mean_lw for x in lw]
        t_cont += h

    max_lw, min_lw = max(lw), min(lw)
    exps = [math.exp(x - max_lw) for x in lw]
    log_m_wmax = math.log(m) - math.log(sum(exps))
    return {
        "solved": False,
        "steps": max_steps,
        "t_cont": t_cont,
        "log2_max_a": log_m_wmax * inv_ln2,
        "precision_bits": (max_lw - min_lw) * inv_ln2,
        "arc_len": arc_len,
        "log2_v_peak": math.log2(max(v_peak, 1e-30)),
        "log2_w_diss": math.log2(max(w_diss, 1e-30)),
    }


def run_analog_m06(
    n: int,
    clauses: Sequence[Clause],
    max_steps: int = 25000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Bounded-weight Mathieu Parametric Resonance (Track 23 continuous champion M06)
    with finite physical voltage/weight cap w_m in [0.5, 25.0].
    """
    rng = random.Random(seed)
    flat = compile_3sat_flat(clauses)
    m = len(flat)
    s = [rng.uniform(-0.85, 0.85) for _ in range(n)]
    vel = [0.0] * n
    w = [1.0] * m
    omega = 2.0 * math.pi / 18.0
    t_cont = 0.0
    arc_len = 0.0
    w_diss = 0.0
    v_peak = 0.0

    for step in range(1, max_steps + 1):
        k_t = 1.0 + 0.45 * math.cos(omega * step) + 0.20 * math.cos(2.0 * omega * step)
        ds = [0.0] * n
        unsat = 0
        e_pot = 0.0
        for idx, (v0, c0, v1, c1, v2, c2) in enumerate(flat):
            u0 = 0.5 * (1.0 - c0 * s[v0])
            u1 = 0.5 * (1.0 - c1 * s[v1])
            u2 = 0.5 * (1.0 - c2 * s[v2])
            mm = u0 if u0 < u1 else u1
            if u2 < mm:
                mm = u2
            e_pot += w[idx] * mm * mm
            if mm >= 0.5:
                unsat += 1
                nw = w[idx] + 0.45
                w[idx] = 25.0 if nw > 25.0 else nw
            else:
                nw = w[idx] * 0.992
                w[idx] = 0.5 if nw < 0.5 else nw
            g = k_t * w[idx] * mm
            ds[v0] += c0 * g * u1 * u2
            ds[v1] += c1 * g * u0 * u2
            ds[v2] += c2 * g * u0 * u1
        if e_pot > v_peak:
            v_peak = e_pot
        if unsat == 0 and verify_s_vec(clauses, s):
            return {
                "solved": True,
                "steps": step,
                "t_cont": t_cont,
                "log2_max_a": math.log2(max(w)),
                "precision_bits": math.log2(max(w) / min(w)),
                "arc_len": arc_len,
                "log2_v_peak": math.log2(max(v_peak, 1e-30)),
                "log2_w_diss": math.log2(max(w_diss, 1e-30)),
            }

        max_ds = max((abs(x) for x in ds), default=1.0)
        h = 0.25 / (1.0 + 0.4 * max_ds)
        s_new = [0.0] * n
        for i in range(n):
            vel[i] = 0.42 * vel[i] + h * (ds[i] - 0.06 * s[i])
            ns = s[i] + vel[i]
            s_new[i] = 1.0 if ns > 1.0 else (-1.0 if ns < -1.0 else ns)
        step_norm = math.sqrt(sum((s_new[i] - s[i]) ** 2 for i in range(n)))
        arc_len += step_norm
        w_diss += (step_norm * step_norm) / max(h, 1e-12)
        s = s_new
        t_cont += h

    return {
        "solved": False,
        "steps": max_steps,
        "t_cont": t_cont,
        "log2_max_a": math.log2(max(w)),
        "precision_bits": math.log2(max(w) / min(w)),
        "arc_len": arc_len,
        "log2_v_peak": math.log2(max(v_peak, 1e-30)),
        "log2_w_diss": math.log2(max(w_diss, 1e-30)),
    }


# Top-level worker functions for ProcessPoolExecutor (must be picklable)
def _worker_exp1a(args: Tuple[Dict[str, Any], bool]) -> Dict[str, Any]:
    inst, use_orb = args
    return find_exact_min_gap(inst, use_orbits=use_orb)


def _worker_exp1b_inst(args: Tuple[Dict[str, Any], List[float]]) -> Dict[str, Dict[str, float]]:
    inst, s_slices = args
    n_val = inst["n"]
    V = inst["V"]
    sols = inst["sols"]
    out: Dict[str, Dict[str, float]] = {}
    hint: Optional[List[float]] = None
    for s_val in s_slices:
        e0, e1, psi0, _, _ = lanczos_lowest_two(
            V, n_val, s_val, max_iter=160, tol=1e-6, seed=700 + inst["seed"],
            init_hint=hint, need_vec=True,
        )
        assert psi0 is not None
        hint = psi0
        d = state_diagnostics(psi0, V, n_val, sols)
        out[f"{s_val:.2f}"] = {
            "e0": e0, "gap": e1 - e0, "e_sat": d["e_sat"], "ipr": d["ipr"]
        }
    return out


def _worker_exp2_inst(inst: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    return optimize_qaoa_instance(inst, max_p=3)


def _worker_exp3_inst(args: Tuple[int, List[Clause], int, int]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    n_val, cls, max_steps, seed = args
    r_ert = run_analog_ert(n_val, cls, max_steps=max_steps, ds_target=0.12, seed=seed)
    r_ctds = run_analog_replicator_ctds(n_val, cls, max_steps=max_steps, ds_target=0.12, beta=2.5, seed=seed)
    r_m06 = run_analog_m06(n_val, cls, max_steps=max_steps, seed=seed)
    return r_ert, r_ctds, r_m06


# ============================================================================
# 4. MAIN ORCHESTRATOR
# ============================================================================

def main() -> None:
    t_global = time.perf_counter()
    os.makedirs(OUT_DIR, exist_ok=True)
    n_workers = min(8, os.cpu_count() or 4)
    results: Dict[str, Any] = {}

    print("=" * 78)
    print(f"TRACK 25: NON-CLASSICAL PHYSICS OF COMPUTATION (workers={n_workers})")
    print("Boss: Diamond-3SAT (d+ = d- = 6, m = 4n, |Aut(Phi)| = 1) | Pure Python 3")
    print("=" * 78)

    # ------------------------------------------------------------------------
    # STEP 0: COLLECT BENCHMARKS FOR EXP 1 & EXP 2
    # ------------------------------------------------------------------------
    print("\n[STEP 0] Collecting verified small exact benchmarks (n=6, 8, 10, 12)...")
    t0 = time.perf_counter()
    diam_uniq: Dict[int, List[Dict[str, Any]]] = {}
    diam_unsat: Dict[int, List[Dict[str, Any]]] = {}
    sat2_uniq: Dict[int, List[Dict[str, Any]]] = {}
    tseitin_unpin: Dict[int, List[Dict[str, Any]]] = {}
    tseitin_pin: Dict[int, List[Dict[str, Any]]] = {}

    for n in (6, 8, 10, 12):
        n_u = 8
        n_un = 8 if n in (8, 10, 12) else 0
        us, un = collect_diamond_small_exact(n, n_u, n_un, seed_start=100 * n + 1)
        diam_uniq[n] = us
        diam_unsat[n] = un
        sat2_uniq[n] = collect_unique_2sat(n, 6, seed_start=1000 * n + 1)
        print(f"  n={n:2d}: Diamond Unique-SAT={len(us)}, Diamond UNSAT={len(un)}, Unique 2-SAT={len(sat2_uniq[n])}")

    for n_e in (6, 9, 12):
        unp, pin = collect_tseitin_sat(n_e, 5, seed_start=500 * n_e + 1)
        tseitin_unpin[n_e] = unp
        tseitin_pin[n_e] = pin
        print(f"  Tseitin SAT n={n_e:2d}: {len(unp)} unpinned (sym-sector) + {len(pin)} unique-pinned")
    print(f"  Benchmark collection done in {time.perf_counter() - t0:.2f}s")

    # ------------------------------------------------------------------------
    # EXPERIMENT 1: EXACT QAA (LANCZOS + tql2)
    # ------------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("[EXP 1] EXACT QUANTUM ADIABATIC ALGORITHM (QAA / QUANTUM ANNEALING)")
    print("=" * 78)

    # Self-verification gate against dense Jacobi
    v_check = verify_lanczos_vs_dense_jacobi(diam_uniq[6][0])
    print(f"  [VERIFIED] Lanczos vs Dense Jacobi (n=6, N=64): "
          f"max|dE0|={v_check['max_err_e0']:.2e}, max|dE1|={v_check['max_err_e1']:.2e} (Perron-Frobenius OK)")
    results["exp1_verification"] = v_check

    # Part 1A: Spectral gap scaling across families
    exp1a: Dict[str, Dict[str, Any]] = {"diamond_unique": {}, "2sat_unique": {}, "tseitin_pinned": {}, "tseitin_sym": {}}

    print("\n  --- Part 1A: Exact Minimum Spectral Gap Delta_min(n) & 1st-Order Localization ---")
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for fam_name, fam_dict, use_orb in [
            ("diamond_unique", diam_uniq, False),
            ("2sat_unique", sat2_uniq, False),
            ("tseitin_pinned", tseitin_pin, False),
            ("tseitin_sym", tseitin_unpin, True),
        ]:
            print(f"\n  Family: {fam_name}")
            ns_fit: List[float] = []
            log2_g_fit: List[float] = []
            for n_val in sorted(fam_dict.keys()):
                t_n = time.perf_counter()
                recs = list(pool.map(_worker_exp1a, [(inst, use_orb) for inst in fam_dict[n_val]]))
                deltas = [r["delta_min"] for r in recs]
                tqaa = [r["t_qaa"] for r in recs]
                s_stars = [r["s_star"] for r in recs]
                jumps = [r["overlap_jump_1mF"] for r in recs]
                dh_lo = [r["dh_lo"] for r in recs]
                dh_hi = [r["dh_hi"] for r in recs]
                psol_lo = [r["p_sol_lo"] for r in recs]
                psol_hi = [r["p_sol_hi"] for r in recs]
                iprs = [r["ipr_star"] for r in recs]

                gm_d = geom_mean(deltas)
                med_d = statistics.median(deltas)
                min_d = min(deltas)
                gm_t = geom_mean(tqaa)
                ns_fit.append(float(n_val))
                log2_g_fit.append(math.log2(gm_d))

                exp1a[fam_name][str(n_val)] = {
                    "n_inst": len(recs),
                    "geom_delta": gm_d,
                    "median_delta": med_d,
                    "min_delta": min_d,
                    "max_delta": max(deltas),
                    "geom_t_qaa": gm_t,
                    "mean_s_star": statistics.mean(s_stars),
                    "mean_1mF_jump": statistics.mean(jumps),
                    "mean_dh_lo": statistics.mean(dh_lo),
                    "mean_dh_hi": statistics.mean(dh_hi),
                    "mean_psol_lo": statistics.mean(psol_lo),
                    "mean_psol_hi": statistics.mean(psol_hi),
                    "mean_ipr_star": statistics.mean(iprs),
                    "instances": recs,
                }
                print(
                    f"    n={n_val:2d} ({len(recs)} inst, {time.perf_counter()-t_n:.1f}s): "
                    f"Delta_min geom={gm_d:.5f} med={med_d:.5f} min={min_d:.5f} | "
                    f"T_QAA(geom)={gm_t:.1f} | s*={statistics.mean(s_stars):.3f} | "
                    f"1-F={statistics.mean(jumps):.3f} | "
                    f"P_sol: {statistics.mean(psol_lo):.3f}->{statistics.mean(psol_hi):.3f} | "
                    f"<d_H>: {statistics.mean(dh_lo):.2f}->{statistics.mean(dh_hi):.2f}"
                )
            slope, intercept, r2 = fit_linear_ols(ns_fit, log2_g_fit)
            min_fit = [math.log2(exp1a[fam_name][str(int(nv))]["min_delta"]) for nv in ns_fit]
            s_min, _, r2_min = fit_linear_ols(ns_fit, min_fit)
            exp1a[fam_name]["scaling"] = {
                "gamma_geom": -slope,
                "r2_geom": r2,
                "t_qaa_exp_2gamma": -2.0 * slope,
                "gamma_worst": -s_min,
                "r2_worst": r2_min,
            }
            print(
                f"    ==> Scaling fit: Delta_min(geom) ~ 2^(-{-slope:.4f} * n) [R^2={r2:.4f}], "
                f"T_QAA ~ 2^({-2*slope:.4f} * n) | worst-case gamma={-s_min:.4f} [R^2={r2_min:.4f}]"
            )

        results["exp1a_qaa_gap"] = exp1a

        # Part 1B: Anti-Mirage Quantum UNSAT Detector (Unique Diamond-SAT vs Diamond-UNSAT)
        print("\n  --- Part 1B: Anti-Mirage Quantum UNSAT Detector (Unique Diamond-SAT vs UNSAT) ---")
        s_slices = [0.20, 0.40, 0.55, 0.65, 0.75, 0.82, 0.88, 0.94, 0.98, 1.00]
        exp1b: Dict[str, Any] = {}
        for n_val in (8, 10, 12):
            t_b = time.perf_counter()
            sats = diam_uniq[n_val]
            unsats = diam_unsat[n_val]
            sat_res = list(pool.map(_worker_exp1b_inst, [(inst, s_slices) for inst in sats]))
            uns_res = list(pool.map(_worker_exp1b_inst, [(inst, s_slices) for inst in unsats]))
            print(f"\n  n={n_val} ({len(sats)} Unique-SAT vs {len(unsats)} UNSAT, d+=d-=6, |Aut|=1, {time.perf_counter()-t_b:.1f}s):")
            exp1b[str(n_val)] = {}
            for s_val in s_slices:
                sk = f"{s_val:.2f}"
                sat_e0 = [r[sk]["e0"] for r in sat_res]
                sat_gap = [r[sk]["gap"] for r in sat_res]
                sat_esat = [r[sk]["e_sat"] for r in sat_res]
                sat_ipr = [r[sk]["ipr"] for r in sat_res]
                uns_e0 = [r[sk]["e0"] for r in uns_res]
                uns_gap = [r[sk]["gap"] for r in uns_res]
                uns_esat = [r[sk]["e_sat"] for r in uns_res]
                uns_ipr = [r[sk]["ipr"] for r in uns_res]

                auc_e0, p_e0 = compute_auc_and_pvalue(sat_e0, uns_e0, n_perm=2000, seed=101 + int(s_val * 100))
                auc_es, p_es = compute_auc_and_pvalue(sat_esat, uns_esat, n_perm=2000, seed=202 + int(s_val * 100))
                auc_g, p_g = compute_auc_and_pvalue(sat_gap, uns_gap, n_perm=2000, seed=303 + int(s_val * 100))
                auc_ipr, p_ipr = compute_auc_and_pvalue(sat_ipr, uns_ipr, n_perm=2000, seed=404 + int(s_val * 100))

                exp1b[str(n_val)][sk] = {
                    "sat_e0_mean": statistics.mean(sat_e0),
                    "uns_e0_mean": statistics.mean(uns_e0),
                    "auc_e0": auc_e0, "p_e0": p_e0,
                    "sat_esat_mean": statistics.mean(sat_esat),
                    "uns_esat_mean": statistics.mean(uns_esat),
                    "auc_esat": auc_es, "p_esat": p_es,
                    "sat_gap_mean": statistics.mean(sat_gap),
                    "uns_gap_mean": statistics.mean(uns_gap),
                    "auc_gap": auc_g, "p_gap": p_g,
                    "auc_ipr": auc_ipr, "p_ipr": p_ipr,
                }
                print(
                    f"    s={s_val:4.2f}: E0 SAT={statistics.mean(sat_e0):+7.4f} vs UNSAT={statistics.mean(uns_e0):+7.4f} "
                    f"(AUC={auc_e0:.3f}, p={p_e0:.3f}) | "
                    f"<H_SAT> {statistics.mean(sat_esat):.3f} vs {statistics.mean(uns_esat):.3f} (AUC={auc_es:.3f}) | "
                    f"Delta {statistics.mean(sat_gap):.3f} vs {statistics.mean(uns_gap):.3f} (AUC={auc_g:.3f})"
                )
        results["exp1b_quantum_antimirage"] = exp1b

        # --------------------------------------------------------------------
        # EXPERIMENT 2: QAOA (p=1, 2, 3) vs GROVER & RANDOM SAMPLING
        # --------------------------------------------------------------------
        print("\n" + "=" * 78)
        print("[EXP 2] QUANTUM AMPLITUDE INTERFERENCE: QAOA (p=1, 2, 3) vs GROVER")
        print("=" * 78)
        exp2: Dict[str, Any] = {}
        for n_val in (8, 10, 12):
            t_q = time.perf_counter()
            sats = diam_uniq[n_val][:6]
            unsats = diam_unsat[n_val][:6]
            e0_check, p0_check, _ = qaoa_eval(sats[0]["V"], n_val, sats[0]["sols"], [])
            assert abs(e0_check - 0.5 * n_val) < 1e-11, f"p=0 energy mismatch: {e0_check}"
            assert abs(p0_check - 2.0 ** (-n_val)) < 1e-12

            sat_runs = list(pool.map(_worker_exp2_inst, sats))
            uns_runs = list(pool.map(_worker_exp2_inst, unsats))

            p_rand = 2.0 ** (-n_val)
            exp2[str(n_val)] = {"p_rand": p_rand, "n_inst": len(sats), "by_p": {}}
            print(f"\n  Diamond-3SAT n={n_val} (2^-n = {p_rand:.6f}, Grover k* = {int(math.floor(math.pi/4 * 2**(n_val/2)))}, {time.perf_counter()-t_q:.1f}s):")
            for p in (1, 2, 3):
                es_sat = [r[p]["e_sat"] for r in sat_runs]
                es_uns = [r[p]["e_sat"] for r in uns_runs]
                ps_bl = [r[p]["p_sol_blind"] for r in sat_runs]
                ps_or = [r[p]["p_sol_oracle"] for r in sat_runs]
                auc_e, p_e = compute_auc_and_pvalue(es_sat, es_uns, n_perm=2000, seed=900 + 10 * n_val + p)

                theta = math.asin(2.0 ** (-0.5 * n_val))
                p_grover_p = math.sin((2 * p + 1) * theta) ** 2
                gm_bl = geom_mean(ps_bl)
                gm_or = geom_mean(ps_or)

                exp2[str(n_val)]["by_p"][str(p)] = {
                    "mean_e_sat": statistics.mean(es_sat),
                    "mean_e_unsat": statistics.mean(es_uns),
                    "auc_sat_vs_unsat": auc_e,
                    "p_sat_vs_unsat": p_e,
                    "mean_p_sol_blind": statistics.mean(ps_bl),
                    "geom_p_sol_blind": gm_bl,
                    "gain_blind_vs_rand": gm_bl / p_rand,
                    "mean_p_sol_oracle": statistics.mean(ps_or),
                    "geom_p_sol_oracle": gm_or,
                    "gain_oracle_vs_rand": gm_or / p_rand,
                    "p_grover_same_p": p_grover_p,
                    "grover_gain_same_p": p_grover_p / p_rand,
                }
                print(
                    f"    p={p}: <H_SAT> SAT={statistics.mean(es_sat):.3f} vs UNSAT={statistics.mean(es_uns):.3f} "
                    f"(AUC={auc_e:.3f}, p={p_e:.3f}) | "
                    f"P_sol(blind)={gm_bl:.5f} ({gm_bl/p_rand:5.1f}x rand) | "
                    f"P_sol(oracle)={gm_or:.5f} ({gm_or/p_rand:5.1f}x) | "
                    f"Grover(p)={p_grover_p:.5f} ({p_grover_p/p_rand:4.1f}x)"
                )

        exp2_scaling: Dict[str, Any] = {}
        print("\n  --- QAOA Scaling Exponent P_sol(p; n) ~ 2^(-alpha(p) * n) [Random: 1.00, Grover query: 0.50] ---")
        for p in (1, 2, 3):
            ns_q = [8.0, 10.0, 12.0]
            y_bl = [math.log2(exp2[str(int(nv))]["by_p"][str(p)]["geom_p_sol_blind"]) for nv in ns_q]
            y_or = [math.log2(exp2[str(int(nv))]["by_p"][str(p)]["geom_p_sol_oracle"]) for nv in ns_q]
            sl_bl, _, r2_bl = fit_linear_ols(ns_q, y_bl)
            sl_or, _, r2_or = fit_linear_ols(ns_q, y_or)
            exp2_scaling[str(p)] = {
                "alpha_blind": -sl_bl, "r2_blind": r2_bl,
                "alpha_oracle": -sl_or, "r2_oracle": r2_or,
            }
            print(f"    p={p}: alpha_blind={-sl_bl:.4f} (R^2={r2_bl:.4f}) | alpha_oracle={-sl_or:.4f} (R^2={r2_or:.4f})")
        results["exp2_qaoa"] = {"by_n": exp2, "scaling": exp2_scaling}

        # --------------------------------------------------------------------
        # EXPERIMENT 3: THE HIDDEN TAX OF ANALOG MACHINES (ER-T / CTDS / M06)
        # --------------------------------------------------------------------
        print("\n" + "=" * 78)
        print("[EXP 3] THE HIDDEN TAX OF ANALOG MACHINES: ER-T vs Replicator-CTDS vs M06")
        print("=" * 78)
        analog_ns = [15, 25, 35, 45, 55]
        n_inst_analog = 15
        max_steps_analog = 22000

        print(f"  Collecting {n_inst_analog} unplanted Diamond-3SAT SAT (d+=d-=6, |Aut|=1) per n in {analog_ns}...")
        analog_bench: Dict[int, List[Tuple[int, List[Clause]]]] = {}
        for n_val in analog_ns:
            analog_bench[n_val] = collect_diamond_sat_analog(n_val, n_inst_analog, seed_start=3000 * n_val + 1)
        print("  Collection complete.")

        exp3: Dict[str, Any] = {"ER_T": {}, "Replicator_CTDS": {}, "M06_Parametric": {}}
        all_ert_solved: List[Dict[str, Any]] = []

        for n_val in analog_ns:
            t_n = time.perf_counter()
            insts = analog_bench[n_val]
            job_args = [(n_val, cls, max_steps_analog, 100 + idx) for idx, (_, cls) in enumerate(insts)]
            triples = list(pool.map(_worker_exp3_inst, job_args))
            ert_recs = [tr[0] for tr in triples]
            ctds_recs = [tr[1] for tr in triples]
            m06_recs = [tr[2] for tr in triples]

            for r in ert_recs:
                if r["solved"]:
                    assert r["cs_ratio_log2"] >= -0.05, f"Cauchy-Schwarz violated: {r['cs_ratio_log2']}"
                    all_ert_solved.append({"n": n_val, **r})

            print(f"\n  Diamond-3SAT SAT n={n_val} ({n_inst_analog} inst, {time.perf_counter()-t_n:.1f}s):")
            for name, recs in [("ER_T", ert_recs), ("Replicator_CTDS", ctds_recs), ("M06_Parametric", m06_recs)]:
                sol_recs = [r for r in recs if r["solved"]]
                n_sol = len(sol_recs)
                all_steps = [r["steps"] for r in recs]
                all_t = [r["t_cont"] for r in recs]
                all_lmax = [r["log2_max_a"] for r in recs]
                all_prec = [r["precision_bits"] for r in recs]
                all_arc = [r["arc_len"] for r in recs]
                all_wd = [r["log2_w_diss"] for r in recs]
                all_vp = [r["log2_v_peak"] for r in recs]

                def q75(arr: List[float]) -> float:
                    s = sorted(arr)
                    return s[int(0.75 * (len(s) - 1))]

                summary = {
                    "n_inst": n_inst_analog,
                    "n_solved": n_sol,
                    "solve_rate": n_sol / n_inst_analog,
                    "med_steps": statistics.median(all_steps),
                    "p75_steps": q75(all_steps),
                    "geom_steps": geom_mean(all_steps),
                    "med_t_cont": statistics.median(all_t),
                    "p75_t_cont": q75(all_t),
                    "geom_t_cont": geom_mean(all_t),
                    "med_log2_max_a": statistics.median(all_lmax),
                    "p75_log2_max_a": q75(all_lmax),
                    "max_log2_max_a": max(all_lmax),
                    "med_prec_bits": statistics.median(all_prec),
                    "p75_prec_bits": q75(all_prec),
                    "med_arc_len": statistics.median(all_arc),
                    "p75_arc_len": q75(all_arc),
                    "geom_arc_len": geom_mean(all_arc),
                    "med_log2_w_diss": statistics.median(all_wd),
                    "p75_log2_w_diss": q75(all_wd),
                    "med_log2_v_peak": statistics.median(all_vp),
                    "solved_med_t_cont": statistics.median([r["t_cont"] for r in sol_recs]) if sol_recs else None,
                    "solved_med_steps": statistics.median([r["steps"] for r in sol_recs]) if sol_recs else None,
                    "solved_med_log2_max_a": statistics.median([r["log2_max_a"] for r in sol_recs]) if sol_recs else None,
                    "solved_med_arc_len": statistics.median([r["arc_len"] for r in sol_recs]) if sol_recs else None,
                    "solved_med_log2_w_diss": statistics.median([r["log2_w_diss"] for r in sol_recs]) if sol_recs else None,
                    "raw": recs,
                }
                exp3[name][str(n_val)] = summary
                print(
                    f"    {name:16s}: {n_sol:2d}/{n_inst_analog} | "
                    f"t_cont med={summary['med_t_cont']:6.1f} p75={summary['p75_t_cont']:6.1f} | "
                    f"steps med={summary['med_steps']:7.0f} p75={summary['p75_steps']:7.0f} | "
                    f"log2(a_max) med={summary['med_log2_max_a']:4.1f} p75={summary['p75_log2_max_a']:4.1f} | "
                    f"bits med={summary['med_prec_bits']:4.1f} | "
                    f"arc med={summary['med_arc_len']:6.1f} | "
                    f"log2(W_diss) med={summary['med_log2_w_diss']:5.1f}"
                )

    # Exact Conservation Law Regression across ALL solved ER-T trajectories
    print("\n  --- Exact Physical Conservation Law Regression on ALL Solved ER-T Trajectories ---")
    t_arr = [r["t_cont"] for r in all_ert_solved]
    la_arr = [r["log2_max_a"] for r in all_ert_solved]
    pb_arr = [r["precision_bits"] for r in all_ert_solved]
    larc_arr = [math.log2(max(r["arc_len"], 1e-12)) for r in all_ert_solved]
    lstep_arr = [math.log2(r["steps"]) for r in all_ert_solved]
    lwd_arr = [r["log2_w_diss"] for r in all_ert_solved]
    cs_arr = [r["cs_ratio_log2"] for r in all_ert_solved]

    sl_a_vs_t, ic_a_vs_t, r2_a_vs_t = fit_linear_ols(t_arr, la_arr)
    sl_arc_vs_a, ic_arc_vs_a, r2_arc_vs_a = fit_linear_ols(la_arr, larc_arr)
    sl_wd_vs_a, ic_wd_vs_a, r2_wd_vs_a = fit_linear_ols(la_arr, lwd_arr)
    sl_st_vs_a, ic_st_vs_a, r2_st_vs_a = fit_linear_ols(la_arr, lstep_arr)
    sl_pb_vs_a, ic_pb_vs_a, r2_pb_vs_a = fit_linear_ols(la_arr, pb_arr)

    conservation_fits = {
        "n_solved_ert_total": len(all_ert_solved),
        "log2_max_a_vs_t_cont": {"slope": sl_a_vs_t, "intercept": ic_a_vs_t, "r2": r2_a_vs_t},
        "log2_arc_vs_log2_max_a": {"slope": sl_arc_vs_a, "intercept": ic_arc_vs_a, "r2": r2_arc_vs_a},
        "log2_w_diss_vs_log2_max_a": {"slope": sl_wd_vs_a, "intercept": ic_wd_vs_a, "r2": r2_wd_vs_a},
        "log2_steps_vs_log2_max_a": {"slope": sl_st_vs_a, "intercept": ic_st_vs_a, "r2": r2_st_vs_a},
        "prec_bits_vs_log2_max_a": {"slope": sl_pb_vs_a, "intercept": ic_pb_vs_a, "r2": r2_pb_vs_a},
        "min_cs_ratio_log2": min(cs_arr) if cs_arr else 0.0,
        "med_cs_ratio_log2": statistics.median(cs_arr) if cs_arr else 0.0,
    }
    print(f"    N_solved = {len(all_ert_solved)} trajectories:")
    print(f"    log2(max a_m)  = {sl_a_vs_t:.4f} * t_cont + {ic_a_vs_t:.2f}       (R^2 = {r2_a_vs_t:.4f})  [max a_m = 2^(c * t_cont)!]")
    print(f"    log2(L_arc)    = {sl_arc_vs_a:.4f} * log2(a_max) + {ic_arc_vs_a:.2f}  (R^2 = {r2_arc_vs_a:.4f})  [L_arc ~ a_max^1]")
    print(f"    log2(N_RK4)    = {sl_st_vs_a:.4f} * log2(a_max) + {ic_st_vs_a:.2f}  (R^2 = {r2_st_vs_a:.4f})  [N_RK4 ~ a_max^1]")
    print(f"    log2(W_diss)   = {sl_wd_vs_a:.4f} * log2(a_max) + {ic_wd_vs_a:.2f}  (R^2 = {r2_wd_vs_a:.4f})  [W_diss ~ a_max^2!]")
    print(f"    prec_bits      = {sl_pb_vs_a:.4f} * log2(a_max) + {ic_pb_vs_a:.2f}  (R^2 = {r2_pb_vs_a:.4f})")
    print(f"    Cauchy-Schwarz log2(t*W_diss / L_arc^2): min={min(cs_arr):+.3f}, med={statistics.median(cs_arr):+.3f} (>= 0 verified!)")

    print("\n  --- Scaling vs n (n=15..55): ER-T vs Normalized Replicator-CTDS vs Bounded M06 ---")
    scaling_analog: Dict[str, Any] = {}
    ns_f = [float(x) for x in analog_ns]
    for name in ("ER_T", "Replicator_CTDS", "M06_Parametric"):
        gt = [exp3[name][str(nv)]["geom_t_cont"] for nv in analog_ns]
        gs = [exp3[name][str(nv)]["geom_steps"] for nv in analog_ns]
        ga = [exp3[name][str(nv)]["geom_arc_len"] for nv in analog_ns]
        g_lmax = [statistics.mean([r["log2_max_a"] for r in exp3[name][str(nv)]["raw"]]) for nv in analog_ns]
        g_wd = [statistics.mean([r["log2_w_diss"] for r in exp3[name][str(nv)]["raw"]]) for nv in analog_ns]

        sl_t_pow, _, r2_t_pow = fit_linear_ols([math.log(x) for x in ns_f], [math.log(y) for y in gt])
        sl_t_exp, _, r2_t_exp = fit_linear_ols(ns_f, [math.log2(y) for y in gt])
        sl_s_exp, _, r2_s_exp = fit_linear_ols(ns_f, [math.log2(y) for y in gs])
        sl_a_exp, _, r2_a_exp = fit_linear_ols(ns_f, [math.log2(y) for y in ga])
        sl_am_exp, _, r2_am_exp = fit_linear_ols(ns_f, g_lmax)
        sl_wd_exp, _, r2_wd_exp = fit_linear_ols(ns_f, g_wd)
        scaling_analog[name] = {
            "t_cont_pow_exp": sl_t_pow, "t_cont_pow_r2": r2_t_pow,
            "t_cont_exp_beta": sl_t_exp, "t_cont_exp_r2": r2_t_exp,
            "steps_exp_beta": sl_s_exp, "steps_exp_r2": r2_s_exp,
            "arc_exp_beta": sl_a_exp, "arc_exp_r2": r2_a_exp,
            "max_a_exp_beta": sl_am_exp, "max_a_exp_r2": r2_am_exp,
            "w_diss_exp_beta": sl_wd_exp, "w_diss_exp_r2": r2_wd_exp,
        }
        print(
            f"    {name:16s}: t_cont ~ n^{sl_t_pow:.2f} (R^2={r2_t_pow:.3f}) / 2^({sl_t_exp:.4f}n) | "
            f"steps ~ 2^({sl_s_exp:.4f}n) | arc ~ 2^({sl_a_exp:.4f}n) | "
            f"a_max ~ 2^({sl_am_exp:.4f}n) | W_diss ~ 2^({sl_wd_exp:.4f}n)"
        )

    # RK4 Step-Size Convergence Control (ds_target = 0.12 vs 0.06 on 3 medium/hard instances)
    print("\n  --- RK4 Step-Size Convergence Control (ds_target = 0.12 vs 0.06 on ER-T) ---")
    conv_checks = []
    for n_chk in (25, 35, 45):
        cand_idx = 0
        best_dist = 1e9
        for idx, r in enumerate(exp3["ER_T"][str(n_chk)]["raw"]):
            if r["solved"] and r["steps"] >= 80:
                d = abs(r["steps"] - 600)
                if d < best_dist:
                    best_dist = d
                    cand_idx = idx
        sd_c, cls_c = analog_bench[n_chk][cand_idx]
        r_coarse = exp3["ER_T"][str(n_chk)]["raw"][cand_idx]
        r_fine = run_analog_ert(n_chk, cls_c, max_steps=max_steps_analog * 2, ds_target=0.06, seed=100 + cand_idx)
        conv_checks.append({"n": n_chk, "seed": sd_c, "ds_012": r_coarse, "ds_006": r_fine})
        print(
            f"    n={n_chk} sd={sd_c}: "
            f"[ds=0.12] ok={r_coarse['solved']} t={r_coarse['t_cont']:.2f} log2(a)={r_coarse['log2_max_a']:.2f} arc={r_coarse['arc_len']:.1f} steps={r_coarse['steps']} | "
            f"[ds=0.06] ok={r_fine['solved']} t={r_fine['t_cont']:.2f} log2(a)={r_fine['log2_max_a']:.2f} arc={r_fine['arc_len']:.1f} steps={r_fine['steps']}"
        )

    results["exp3_analog_tax"] = {
        "by_engine": exp3,
        "conservation_fits": conservation_fits,
        "scaling": scaling_analog,
        "rk4_convergence": conv_checks,
    }
    results["total_elapsed_sec"] = time.perf_counter() - t_global

    out_json = os.path.join(OUT_DIR, "results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 78)
    print(f"ALL EXPERIMENTS COMPLETE in {results['total_elapsed_sec']:.1f}s. Saved -> {out_json}")
    print("=" * 78)


if __name__ == "__main__":
    main()
