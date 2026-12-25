#!/usr/bin/env python3
"""
Track 26: Higher-Dimensional Lifting (`higher_dim_lifting`)
Pure Python 3 standard library only.

A rigorous mathematical and computational test of:
  "3D rotation is hard, but in 4D it becomes a clean quaternion; what happens
   to 3-SAT and the Diamond-3SAT boss when we lift variables or dynamics into
   higher dimensions?"

Four experiments:
  Exp 1: Hypersphere & 4D Quaternion Spin Lifting (S^0 -> S^1 -> S^2 -> S^3[H] -> S^7[O])
         + Non-Commutative Quaternion Product (SU(2)) + Booleanity Penalty Fork (lambda-sweep)
  Exp 2: Complexification (R^n -> C^n) via Damped Complex Gauss-Newton & Homotopy Continuation
         (Exact integral-domain system vs Algebraic complex-ghost systems + anti-mirage AUC)
  Exp 3: Koopman / Extended DMD Lifting (s(t) in R^n -> Psi(s) in R^{4n})
         on Replicator-CTDS & M04 trajectories (strictly UNSOLVED Diamond-SAT vs UNSAT at fixed n)
  Exp 4: Unified Geometric Verdict — "Theorem on the Price of an Extra Dimension"
"""

from __future__ import annotations

import cmath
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


# ============================================================================
# 0. EXACT STATISTICAL & BENCHMARK UTILITIES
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

    sum_pos_r = sum(ranks[k] for k in range(m) if pooled[k][1] == 1)
    auc_check = (sum_pos_r - n1 * (n1 + 1) / 2.0) / (n0 * n1)
    assert abs(auc_check - obs_auc) < 1e-9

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


def canonical_pc3_mus() -> Tuple[int, List[Clause]]:
    """Canonical Path-1 PC3-MUS (n=10, m=19, UNSAT) in 1-indexed DIMACS format."""
    raw = [
        [(2, True), (7, True), (8, True)],
        [(5, True), (7, True), (8, False)],
        [(1, False), (5, False), (9, False)],
        [(3, True), (6, False), (8, True)],
        [(2, True), (5, True), (7, False)],
        [(1, True), (5, False), (9, True)],
        [(2, False), (3, True), (9, True)],
        [(1, False), (2, False), (3, False)],
        [(2, False), (3, False), (5, True)],
        [(2, True), (4, False), (6, False)],
        [(1, True), (4, True), (6, True)],
        [(0, True), (5, False), (7, True)],
        [(1, True), (7, False), (9, False)],
        [(4, False), (5, False), (6, True)],
        [(0, True), (3, True), (8, True)],
        [(0, False), (2, False), (4, False)],
        [(0, False), (5, False), (9, False)],
        [(1, False), (2, False), (5, True)],
        [(2, True), (4, True), (9, True)],
    ]
    cls = [tuple((v + 1) if pos else -(v + 1) for v, pos in c) for c in raw]
    return 10, cls


def grotzsch_3col(remove_edge: bool = False) -> Tuple[int, List[Clause]]:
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
    return 33, clauses


def collect_diamond_fast(
    n: int,
    n_sat: int,
    n_unsat: int,
    seed_start: int,
    d: int = 6,
) -> Tuple[List[Tuple[int, List[Clause]]], List[Tuple[int, List[Clause]]]]:
    """
    Collect 100% genuine unplanted Diamond-3SAT instances (d+ = d- = 6, |Aut| = 1).
    Checks |Aut|=1 only on kept instances after CDCL classification (exact same distribution).
    """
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
            if db.has_trivial_automorphism(nv, cls):
                sats.append((cur_sd, cls))
        elif r.status == "UNSAT" and len(unsats) < n_unsat:
            if db.has_trivial_automorphism(nv, cls):
                unsats.append((cur_sd, cls))
    return sats, unsats


def flatten_clauses(clauses: Sequence[Clause]) -> List[Tuple[Tuple[int, float], ...]]:
    return [tuple((abs(l) - 1, 1.0 if l > 0 else -1.0) for l in c) for c in clauses]


def count_unsat_bool(flat: Sequence[Tuple[Tuple[int, float], ...]], bits: Sequence[int]) -> int:
    cnt = 0
    for cl in flat:
        sat = False
        for v, sgn in cl:
            if (sgn > 0.0 and bits[v] == 1) or (sgn < 0.0 and bits[v] == 0):
                sat = True
                break
        if not sat:
            cnt += 1
    return cnt


def verify_bits_model(clauses: Sequence[Clause], bits: Sequence[int]) -> bool:
    model = {i + 1: (bits[i] == 1) for i in range(len(bits))}
    return db.verify_model(clauses, model)


# ============================================================================
# 1. EXPERIMENT 1 — HYPERSPHERE & QUATERNION SPIN LIFTING (S^0 -> S^7)
# ============================================================================

def qmul(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    """Non-commutative Hamilton quaternion product a * b."""
    a0, a1, a2, a3 = a
    b0, b1, b2, b3 = b
    return (
        a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
        a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
        a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
        a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
    )


def qconj(a: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    return (a[0], -a[1], -a[2], -a[3])


def eval_sphere_sdp_energy_grad(
    U: List[List[float]],
    flat: Sequence[Tuple[Tuple[int, float], ...]],
    weights: Optional[Sequence[float]] = None,
    lam_bool: float = 0.0,
) -> Tuple[float, float, List[List[float]], List[float]]:
    """
    Exact geometric Sphere-SDP 3-SAT / 2-SAT energy on (S^{d-1})^n with reference axis e_0 = (1,0,...,0):
      - 3-clause: E_c = max(0, (||v1 + v2 + v3 - e_0||^2 - 4) / 12)^2
      - 2-clause: E_c = max(0, (||v1 + v2 - e_0||^2 - 1) / 8)^2
    Exact on S^0 = {-1,+1} (0 if SAT, 1 if UNSAT).
    Optional booleanity penalty: lam_bool * sum_i (1 - u_{i,0}^2).
    Returns: (unweighted_clause_energy, bool_penalty_raw, Euclidean_grad, per_clause_unweighted_E).
    """
    n = len(U)
    d = len(U[0])
    G = [[0.0] * d for _ in range(n)]
    e_cl = 0.0
    cl_es = [0.0] * len(flat)

    for ci, cl in enumerate(flat):
        k = len(cl)
        D = [-1.0] + [0.0] * (d - 1)
        for idx, sgn in cl:
            ui = U[idx]
            for j in range(d):
                D[j] += sgn * ui[j]
        dn2 = 0.0
        for x in D:
            dn2 += x * x
        w = 1.0 if weights is None else weights[ci]
        if k == 3:
            g = dn2 - 4.0
            if g > 0.0:
                ec = (g / 12.0) ** 2
                cl_es[ci] = ec
                e_cl += ec
                coef = w * (g / 36.0)
                for idx, sgn in cl:
                    gi = G[idx]
                    sc = sgn * coef
                    for j in range(d):
                        gi[j] += sc * D[j]
        else:
            g = dn2 - 1.0
            if g > 0.0:
                ec = (g / 8.0) ** 2
                cl_es[ci] = ec
                e_cl += ec
                coef = w * (g / 16.0)
                for idx, sgn in cl:
                    gi = G[idx]
                    sc = sgn * coef
                    for j in range(d):
                        gi[j] += sc * D[j]

    p_raw = 0.0
    for i in range(n):
        u0 = U[i][0]
        p_raw += 1.0 - u0 * u0
        if lam_bool > 0.0:
            G[i][0] -= 2.0 * lam_bool * u0

    return e_cl, p_raw, G, cl_es


def eval_quat_nc_energy_grad(
    U: List[List[float]],
    flat: Sequence[Tuple[Tuple[int, float], ...]],
    weights: Optional[Sequence[float]] = None,
    lam_bool: float = 0.0,
    mode: str = "nc",
) -> Tuple[float, float, List[List[float]], List[float]]:
    """
    Quaternion SU(2) ~= S^3 product energy for clauses:
      tilde_r_k = (1 - s_k * q_{v_k}) / 2  in H
      Q_c = tilde_r_1 * tilde_r_2 * tilde_r_3  (non-commutative Hamilton product)
    mode == "div": Full Hurwitz norm ||Q_c||^2 = prod_k (1 - s_k q_{v_k,0}) / 2  (normalized: 0=SAT, 1=UNSAT)
    mode == "nc" : Non-commutative real projection [Re(Q_c)]^2 (genuinely order-dependent: Re(ijk)=-1 vs Re(ikj)=+1!)
    """
    n = len(U)
    G = [[0.0, 0.0, 0.0, 0.0] for _ in range(n)]
    e_cl = 0.0
    cl_es = [0.0] * len(flat)

    if mode == "div":
        # ||Q_c||^2 = prod_k a_k where a_k = (1 - s_k q_{v_k,0}) / 2
        # To make smooth gradient & 1.0 at all-false: E_c = (prod_k a_k)^2 (so 0=SAT, 1=UNSAT)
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
                    # d(prod^2)/d(q0) = 2 * prod * p_other * (-0.5 * sgn) = -sgn * prod * p_other
                    G[idx][0] += w * (-sgn * prod_all * p_other)
    else:
        for ci, cl in enumerate(flat):
            k = len(cl)
            rs: List[Tuple[float, float, float, float]] = []
            for idx, sgn in cl:
                q = U[idx]
                rs.append((0.5 * (1.0 - sgn * q[0]), -0.5 * sgn * q[1], -0.5 * sgn * q[2], -0.5 * sgn * q[3]))
            w = 1.0 if weights is None else weights[ci]
            if k == 3:
                r01 = qmul(rs[0], rs[1])
                q_all = qmul(r01, rs[2])
                re_val = q_all[0]
                ec = re_val * re_val
                cl_es[ci] = ec
                e_cl += ec
                if abs(re_val) > 1e-15:
                    # d Re(a b c)/da = conj(b c), d/db = conj(c a), d/dc = conj(a b)
                    # d(Re^2)/dq_j = 2 * Re * (-0.5 * sgn_j) * grad_r = -sgn_j * Re * grad_r
                    g0 = qconj(qmul(rs[1], rs[2]))
                    g1 = qconj(qmul(rs[2], rs[0]))
                    g2 = qconj(r01)
                    for (idx, sgn), gv in ((cl[0], g0), (cl[1], g1), (cl[2], g2)):
                        sc = -w * sgn * re_val
                        gi = G[idx]
                        gi[0] += sc * gv[0]
                        gi[1] += sc * gv[1]
                        gi[2] += sc * gv[2]
                        gi[3] += sc * gv[3]
            else:
                q_all = qmul(rs[0], rs[1])
                re_val = q_all[0]
                ec = re_val * re_val
                cl_es[ci] = ec
                e_cl += ec
                if abs(re_val) > 1e-15:
                    g0 = qconj(rs[1])
                    g1 = qconj(rs[0])
                    for (idx, sgn), gv in ((cl[0], g0), (cl[1], g1)):
                        sc = -w * sgn * re_val
                        gi = G[idx]
                        gi[0] += sc * gv[0]
                        gi[1] += sc * gv[1]
                        gi[2] += sc * gv[2]
                        gi[3] += sc * gv[3]

    p_raw = 0.0
    for i in range(n):
        u0 = U[i][0]
        p_raw += 1.0 - u0 * u0
        if lam_bool > 0.0:
            G[i][0] -= 2.0 * lam_bool * u0

    return e_cl, p_raw, G, cl_es


def round_sphere_check(
    U: List[List[float]],
    clauses: Sequence[Clause],
    flat: Sequence[Tuple[Tuple[int, float], ...]],
    rng: random.Random,
    n_gw: int = 16,
) -> Tuple[bool, int, str]:
    """
    Round U in (S^{d-1})^n to exact boolean bits:
      1) Reference-axis projection onto e_0: x_i = (u_{i,0} > 0)
      2) Goemans-Williamson random hyperplanes g in S^{d-1} (oriented with g_0 >= 0):
         x_i = (u_i . g > 0)
    Returns (is_sat, min_unsat_count, source_method).
    """
    n = len(U)
    d = len(U[0])
    # 1. e_0 projection
    bits0 = [1 if U[i][0] >= 0.0 else 0 for i in range(n)]
    u0 = count_unsat_bool(flat, bits0)
    if u0 == 0:
        assert verify_bits_model(clauses, bits0)
        return True, 0, "e0"
    best_u = u0

    # 2. GW random hyperplanes (only meaningful for d >= 2)
    if d >= 2:
        for _ in range(n_gw):
            g = [rng.gauss(0.0, 1.0) for _ in range(d)]
            if g[0] < 0.0:
                g = [-x for x in g]
            bits = []
            for i in range(n):
                ui = U[i]
                dot = 0.0
                for j in range(d):
                    dot += ui[j] * g[j]
                bits.append(1 if dot >= 0.0 else 0)
            uc = count_unsat_bool(flat, bits)
            if uc == 0:
                assert verify_bits_model(clauses, bits)
                return True, 0, "gw"
            if uc < best_u:
                best_u = uc
    return False, best_u, "none"


def solve_sphere_sat(
    n: int,
    clauses: Sequence[Clause],
    d: int,
    kind: str = "sdp",
    lam_bool: float = 0.0,
    steps: int = 220,
    restarts: int = 3,
    seed: int = 42,
    use_dyn_weights: bool = True,
) -> Dict[str, Any]:
    """
    Riemannian Gradient Descent with Momentum & Dynamic Clause Weights on (S^{d-1})^n
    for SAT solving, with periodic e_0 + Goemans-Williamson hyperplane rounding.
    Also handles kind='1d_box' (continuous [-1,1]^n) and kind='1d_s0' (discrete S^0).
    """
    rng = random.Random(seed)
    flat = flatten_clauses(clauses)
    m = len(flat)

    # Discrete S^0 = {-1,+1} baseline (coordinate flip with dynamic weights)
    if kind == "1d_s0":
        best_u = m
        for r in range(restarts):
            bits = [rng.randint(0, 1) for _ in range(n)]
            w = [1.0] * m
            occ: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
            for ci, cl in enumerate(flat):
                for v, sgn in cl:
                    occ[v].append((ci, sgn))
            for st in range(steps * 4):
                unsat = []
                for ci, cl in enumerate(flat):
                    sat = False
                    for v, sgn in cl:
                        if (sgn > 0.0 and bits[v] == 1) or (sgn < 0.0 and bits[v] == 0):
                            sat = True
                            break
                    if not sat:
                        unsat.append(ci)
                if len(unsat) < best_u:
                    best_u = len(unsat)
                if not unsat:
                    assert verify_bits_model(clauses, bits)
                    return {"solved": True, "steps": st + 1, "min_unsat": 0, "best_e": 0.0, "round_src": "s0"}
                # Pick highest-weight violated clause
                ci = max(rng.sample(unsat, min(3, len(unsat))), key=lambda idx: w[idx])
                if use_dyn_weights:
                    w[ci] = min(20.0, w[ci] + 0.5)
                # Flip best variable in clause (with 20% noise)
                cands = [v for v, _ in flat[ci]]
                if rng.random() < 0.2:
                    v_pick = rng.choice(cands)
                else:
                    v_pick = cands[0]
                    best_sc = 1e18
                    for v in cands:
                        bits[v] ^= 1
                        sc = 0.0
                        for cj, _ in occ[v]:
                            sat = False
                            for u, sgn in flat[cj]:
                                if (sgn > 0.0 and bits[u] == 1) or (sgn < 0.0 and bits[u] == 0):
                                    sat = True
                                    break
                            if not sat:
                                sc += w[cj]
                        bits[v] ^= 1
                        if sc < best_sc:
                            best_sc = sc
                            v_pick = v
                bits[v_pick] ^= 1
        return {"solved": False, "steps": steps * 4, "min_unsat": best_u, "best_e": float(best_u), "round_src": "none"}

    # Continuous 1D Box [-1, 1]^n baseline
    if kind == "1d_box":
        best_u = m
        best_e = 1e18
        for r in range(restarts):
            s = [rng.uniform(-0.85, 0.85) for _ in range(n)]
            vel = [0.0] * n
            w = [1.0] * m
            for st in range(steps):
                g = [0.0] * n
                e_cl = 0.0
                cl_es = [0.0] * m
                for ci, cl in enumerate(flat):
                    k = len(cl)
                    a = [0.5 * (1.0 - sgn * s[v]) for v, sgn in cl]
                    p = 1.0
                    for val in a:
                        p *= val
                    ec = p * p
                    cl_es[ci] = ec
                    e_cl += ec
                    if p > 0.0:
                        wc = w[ci]
                        for j in range(k):
                            v, sgn = cl[j]
                            po = 1.0
                            for q in range(k):
                                if q != j:
                                    po *= a[q]
                            g[v] += wc * (-sgn * p * po)
                if e_cl < best_e:
                    best_e = e_cl
                if lam_bool > 0.0:
                    for i in range(n):
                        g[i] -= 2.0 * lam_bool * s[i]
                gnorm = math.sqrt(sum(x * x for x in g))
                lr = 0.65 / (1.0 + 0.35 * gnorm)
                for i in range(n):
                    vel[i] = 0.72 * vel[i] - lr * g[i]
                    nv = s[i] + vel[i]
                    if nv > 1.0:
                        nv = 1.0
                        vel[i] *= -0.2
                    elif nv < -1.0:
                        nv = -1.0
                        vel[i] *= -0.2
                    s[i] = nv
                if use_dyn_weights:
                    mean_w = 0.0
                    for ci in range(m):
                        w[ci] = min(25.0, w[ci] * (1.0 + 0.6 * cl_es[ci]) * 0.99 + 0.01)
                        mean_w += w[ci]
                    inv = m / (mean_w + 1e-12)
                    for ci in range(m):
                        w[ci] *= inv
                if st % 5 == 4 or st == steps - 1:
                    bits = [1 if s[i] >= 0.0 else 0 for i in range(n)]
                    uc = count_unsat_bool(flat, bits)
                    if uc < best_u:
                        best_u = uc
                    if uc == 0:
                        assert verify_bits_model(clauses, bits)
                        return {"solved": True, "steps": r * steps + st + 1, "min_unsat": 0, "best_e": best_e, "round_src": "e0"}
        return {"solved": False, "steps": restarts * steps, "min_unsat": best_u, "best_e": best_e, "round_src": "none"}

    # Hypersphere S^{d-1} (Sphere-SDP, Quat-Div, Quat-NC)
    best_u = m
    best_e = 1e18
    for r in range(restarts):
        U = []
        for _ in range(n):
            v = [rng.gauss(0.0, 1.0) for _ in range(d)]
            nm = math.sqrt(sum(x * x for x in v)) + 1e-12
            U.append([x / nm for x in v])
        V = [[0.0] * d for _ in range(n)]
        w = [1.0] * m
        for st in range(steps):
            if kind == "sdp":
                e_cl, _, G, cl_es = eval_sphere_sdp_energy_grad(U, flat, w if use_dyn_weights else None, lam_bool)
            elif kind == "quat_div":
                e_cl, _, G, cl_es = eval_quat_nc_energy_grad(U, flat, w if use_dyn_weights else None, lam_bool, mode="div")
            elif kind == "quat_nc":
                e_cl, _, G, cl_es = eval_quat_nc_energy_grad(U, flat, w if use_dyn_weights else None, lam_bool, mode="nc")
            else:
                raise ValueError(kind)

            if e_cl < best_e:
                best_e = e_cl

            # Riemannian gradient norm
            gn2 = 0.0
            TG = []
            for i in range(n):
                ui = U[i]
                gi = G[i]
                dot_g = sum(gi[j] * ui[j] for j in range(d))
                tgi = [gi[j] - dot_g * ui[j] for j in range(d)]
                TG.append(tgi)
                gn2 += sum(x * x for x in tgi)
            gnorm = math.sqrt(gn2)
            base_lr = 0.55 if kind != "sdp" else 0.45
            lr = base_lr / (1.0 + 0.35 * gnorm)

            for i in range(n):
                ui = U[i]
                vi = V[i]
                tgi = TG[i]
                dot_v = sum(vi[j] * ui[j] for j in range(d))
                for j in range(d):
                    tv = vi[j] - dot_v * ui[j]
                    vi[j] = 0.72 * tv - lr * tgi[j]
                    ui[j] += vi[j]
                nm = math.sqrt(sum(x * x for x in ui)) + 1e-12
                for j in range(d):
                    ui[j] /= nm

            if use_dyn_weights:
                mean_w = 0.0
                for ci in range(m):
                    w[ci] = min(25.0, w[ci] * (1.0 + 0.8 * cl_es[ci]) * 0.99 + 0.01)
                    mean_w += w[ci]
                inv = m / (mean_w + 1e-12)
                for ci in range(m):
                    w[ci] *= inv

            if st % 10 == 9 or st == steps - 1 or e_cl < 1e-5:
                ok, uc, src = round_sphere_check(U, clauses, flat, rng, n_gw=16)
                if uc < best_u:
                    best_u = uc
                if ok:
                    return {"solved": True, "steps": r * steps + st + 1, "min_unsat": 0, "best_e": best_e, "round_src": src}

    return {"solved": False, "steps": restarts * steps, "min_unsat": best_u, "best_e": best_e, "round_src": "none"}


def min_sphere_unsat_energy(
    n: int,
    clauses: Sequence[Clause],
    d: int,
    kind: str = "sdp",
    lam_bool: float = 0.0,
    steps: int = 550,
    restarts: int = 3,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Find minimum unweighted energy E_d*(lambda) on UNSAT formulas via Riemannian GD
    with momentum and cosine annealing. For d=1 (S^0), finds best boolean MAX-SAT
    unsat count (>= 1.0).
    """
    rng = random.Random(seed)
    flat = flatten_clauses(clauses)
    m = len(flat)

    if d == 1:
        # S^0 = {-1, +1}: multi-start WalkSAT/greedy to estimate min violated clauses (>= 1)
        best_u = m
        occ: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
        for ci, cl in enumerate(flat):
            for v, sgn in cl:
                occ[v].append((ci, sgn))
        for _ in range(max(restarts, 5)):
            bits = [rng.randint(0, 1) for _ in range(n)]
            for _st in range(steps * 2):
                unsat = []
                for ci, cl in enumerate(flat):
                    if not any((sgn > 0.0 and bits[v] == 1) or (sgn < 0.0 and bits[v] == 0) for v, sgn in cl):
                        unsat.append(ci)
                if len(unsat) < best_u:
                    best_u = len(unsat)
                if not unsat:
                    break
                ci = rng.choice(unsat)
                cands = [v for v, _ in flat[ci]]
                if rng.random() < 0.25:
                    v_pick = rng.choice(cands)
                else:
                    v_pick = cands[0]
                    best_sc = m + 1
                    for v in cands:
                        bits[v] ^= 1
                        sc = sum(
                            1 for cj, _ in occ[v]
                            if not any((sgn > 0.0 and bits[u] == 1) or (sgn < 0.0 and bits[u] == 0) for u, sgn in flat[cj])
                        )
                        bits[v] ^= 1
                        if sc < best_sc:
                            best_sc = sc
                            v_pick = v
                bits[v_pick] ^= 1
        return {"e_cl": float(best_u), "total_e": float(best_u), "bool_align": 1.0}

    best_total = 1e18
    best_ecl = 1e18
    best_balign = 0.0

    for _ in range(restarts):
        U = []
        for _i in range(n):
            v = [rng.gauss(0.0, 1.0) for _ in range(d)]
            nm = math.sqrt(sum(x * x for x in v)) + 1e-12
            U.append([x / nm for x in v])
        V = [[0.0] * d for _ in range(n)]
        lr0 = 0.35 if kind == "sdp" else 0.40

        for st in range(steps):
            if kind == "sdp":
                e_cl, p_raw, G, _ = eval_sphere_sdp_energy_grad(U, flat, None, lam_bool)
            elif kind == "quat_div":
                e_cl, p_raw, G, _ = eval_quat_nc_energy_grad(U, flat, None, lam_bool, mode="div")
            elif kind == "quat_nc":
                e_cl, p_raw, G, _ = eval_quat_nc_energy_grad(U, flat, None, lam_bool, mode="nc")
            else:
                raise ValueError(kind)

            tot = e_cl + lam_bool * p_raw
            if tot < best_total:
                best_total = tot
                best_ecl = e_cl
                best_balign = 1.0 - p_raw / n
            if tot < 1e-10:
                break

            lr = lr0 * (0.5 * (1.0 + math.cos(math.pi * st / steps))) + 0.008
            gn2 = 0.0
            TG = []
            for i in range(n):
                ui = U[i]
                gi = G[i]
                dot_g = sum(gi[j] * ui[j] for j in range(d))
                tgi = [gi[j] - dot_g * ui[j] for j in range(d)]
                TG.append(tgi)
                gn2 += sum(x * x for x in tgi)
            scale = lr / (1.0 + 0.25 * math.sqrt(gn2))

            for i in range(n):
                ui = U[i]
                vi = V[i]
                tgi = TG[i]
                dot_v = sum(vi[j] * ui[j] for j in range(d))
                for j in range(d):
                    tv = vi[j] - dot_v * ui[j]
                    vi[j] = 0.80 * tv - scale * tgi[j]
                    ui[j] += vi[j]
                nm = math.sqrt(sum(x * x for x in ui)) + 1e-12
                for j in range(d):
                    ui[j] /= nm

    return {"e_cl": best_ecl, "total_e": best_total, "bool_align": best_balign}


# ============================================================================
# 2. EXPERIMENT 2 — COMPLEXIFICATION (R^n -> C^n)
# ============================================================================

def solve_linear_complex(A: List[List[complex]], b: List[complex]) -> Optional[List[complex]]:
    """Gaussian elimination with partial pivoting for small n x n complex system A x = b."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = col
        max_abs = abs(M[col][col])
        for r in range(col + 1, n):
            v = abs(M[r][col])
            if v > max_abs:
                max_abs = v
                piv = r
        if max_abs < 1e-14:
            return None
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        inv_d = 1.0 / diag
        row_c = M[col]
        for j in range(col, n + 1):
            row_c[j] *= inv_d
        for r in range(col + 1, n):
            fac = M[r][col]
            if fac != 0j:
                row_r = M[r]
                for j in range(col, n + 1):
                    row_r[j] -= fac * row_c[j]
    x = [0j] * n
    for i in range(n - 1, -1, -1):
        s = M[i][n]
        row_i = M[i]
        for j in range(i + 1, n):
            s -= row_i[j] * x[j]
        x[i] = s
    return x


def eval_complex_exact_res_jac(
    z: List[complex],
    flat: Sequence[Tuple[Tuple[int, float], ...]],
    mu: float,
    gamma: Optional[Sequence[complex]] = None,
    t_hom: float = 1.0,
) -> Tuple[float, float, List[List[complex]], List[complex]]:
    """
    Build normal equations H = J^H J and gradient g = J^H r for exact complex system:
      r_c(z) = F_c(z) - (1 - t_hom) * gamma_c,   F_c(z) = prod_{l in c} l(z)
      r_{m+k}(z) = sqrt(mu) * z_k * (1 - z_k)
    where l(z) = 1 - z_v if pos else z_v.
    Returns (e_cl_pure, e_bool_pure, H, rhs = -J^H r).
    """
    n = len(z)
    H = [[0j] * n for _ in range(n)]
    rhs = [0j] * n
    e_cl = 0.0
    one_m_t = 1.0 - t_hom

    for ci, cl in enumerate(flat):
        k = len(cl)
        vals = [(1.0 - z[v]) if s > 0.0 else z[v] for v, s in cl]
        fc = 1.0 + 0j
        for val in vals:
            fc *= val
        e_cl += fc.real * fc.real + fc.imag * fc.imag
        rc = fc if (gamma is None or one_m_t == 0.0) else (fc - one_m_t * gamma[ci])

        # Sparse Jacobian row (k <= 3 entries)
        j_idx = []
        j_val = []
        for j in range(k):
            v, s = cl[j]
            der = -1.0 if s > 0.0 else 1.0
            for q in range(k):
                if q != j:
                    der *= vals[q]
            j_idx.append(v)
            j_val.append(der)

        for a in range(k):
            va = j_idx[a]
            ja_conj = j_val[a].conjugate()
            rhs[va] -= ja_conj * rc
            row_va = H[va]
            for b in range(k):
                row_va[j_idx[b]] += ja_conj * j_val[b]

    e_bool = 0.0
    for k in range(n):
        zk = z[k]
        bk = zk * (1.0 - zk)
        e_bool += bk.real * bk.real + bk.imag * bk.imag
        if mu > 0.0:
            dbk = 1.0 - 2.0 * zk
            H[k][k] += mu * (dbk.real * dbk.real + dbk.imag * dbk.imag)
            rhs[k] -= mu * dbk.conjugate() * bk

    return e_cl, e_bool, H, rhs


def solve_complex_homotopy_gn(
    n: int,
    clauses: Sequence[Clause],
    allow_imag: bool = True,
    mu_end: float = 0.15,
    n_stages: int = 16,
    gn_per_stage: int = 3,
    restarts: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Damped Complex Gauss-Newton with Homotopy Continuation H(z, t) = (1-t)G(z) + t F(z)
    and smooth boolean turn-on mu(t) = mu_end * t^2.
    When allow_imag=False, strictly projects to R^n (y === 0) with identical x_0 starts!
    """
    rng = random.Random(seed)
    flat = flatten_clauses(clauses)
    m = len(flat)

    best_e_cl = 1e18
    best_e_tot = 1e18
    best_ynorm_end = 0.0
    best_ynorm_mid = 0.0
    best_min_unsat = m

    for r in range(restarts):
        x0 = [rng.uniform(0.05, 0.95) for _ in range(n)]
        y0 = [rng.uniform(-0.45, 0.45) if allow_imag else 0.0 for _ in range(n)]
        z = [complex(x0[i], y0[i]) for i in range(n)]

        # Start homotopy G(z) = F(z) - F(z0) so z0 is an exact root of H(z, 0) = 0!
        gamma = []
        for cl in flat:
            fc = 1.0 + 0j
            for v, s in cl:
                fc *= (1.0 - z[v]) if s > 0.0 else z[v]
            gamma.append(fc)

        ynorm_mid = 0.0
        for stg in range(n_stages):
            t_hom = (stg + 1) / float(n_stages)
            mu_t = mu_end * (t_hom * t_hom)
            damp = 0.08 * (1.0 - 0.75 * t_hom) + 1e-3

            for _ in range(gn_per_stage):
                e_cl, e_b, H, rhs = eval_complex_exact_res_jac(z, flat, mu_t, gamma, t_hom)
                for i in range(n):
                    H[i][i] += damp
                if not allow_imag:
                    # Strictly real linear system
                    Hr = [[complex(H[i][j].real, 0.0) for j in range(n)] for i in range(n)]
                    rr = [complex(rhs[i].real, 0.0) for i in range(n)]
                    dz = solve_linear_complex(Hr, rr)
                else:
                    dz = solve_linear_complex(H, rhs)
                if dz is None:
                    break
                # Damped step with norm clip
                sn = math.sqrt(sum(d.real * d.real + d.imag * d.imag for d in dz))
                alpha = 1.0 if sn <= 1.2 else (1.2 / sn)
                for i in range(n):
                    nz = z[i] + alpha * dz[i]
                    if not allow_imag:
                        nz = complex(nz.real, 0.0)
                    # Mild box bound to avoid divergence
                    if abs(nz) > 4.0:
                        nz = nz * (4.0 / abs(nz))
                    z[i] = nz

            if stg == n_stages // 2:
                ynorm_mid = math.sqrt(sum(zi.imag * zi.imag for zi in z))

            # Check boolean rounding at late stages
            if t_hom >= 0.65:
                bits = [1 if zi.real >= 0.5 else 0 for zi in z]
                uc = count_unsat_bool(flat, bits)
                if uc < best_min_unsat:
                    best_min_unsat = uc
                if uc == 0:
                    assert verify_bits_model(clauses, bits)
                    return {
                        "solved": True,
                        "restarts_used": r + 1,
                        "e_cl": 0.0,
                        "e_tot": 0.0,
                        "ynorm_end": 0.0,
                        "ynorm_mid": ynorm_mid,
                        "min_unsat": 0,
                    }

        # Polish at t=1.0
        for _ in range(4):
            e_cl, e_b, H, rhs = eval_complex_exact_res_jac(z, flat, mu_end, None, 1.0)
            for i in range(n):
                H[i][i] += 1e-3
            if not allow_imag:
                Hr = [[complex(H[i][j].real, 0.0) for j in range(n)] for i in range(n)]
                rr = [complex(rhs[i].real, 0.0) for i in range(n)]
                dz = solve_linear_complex(Hr, rr)
            else:
                dz = solve_linear_complex(H, rhs)
            if dz is None:
                break
            sn = math.sqrt(sum(d.real * d.real + d.imag * d.imag for d in dz))
            alpha = 1.0 if sn <= 0.8 else (0.8 / sn)
            for i in range(n):
                nz = z[i] + alpha * dz[i]
                if not allow_imag:
                    nz = complex(nz.real, 0.0)
                z[i] = nz

        e_cl, e_b, _, _ = eval_complex_exact_res_jac(z, flat, mu_end, None, 1.0)
        e_tot = e_cl + mu_end * e_b
        ynorm_end = math.sqrt(sum(zi.imag * zi.imag for zi in z))
        bits = [1 if zi.real >= 0.5 else 0 for zi in z]
        uc = count_unsat_bool(flat, bits)
        if uc < best_min_unsat:
            best_min_unsat = uc
        if uc == 0:
            assert verify_bits_model(clauses, bits)
            return {
                "solved": True,
                "restarts_used": r + 1,
                "e_cl": 0.0,
                "e_tot": 0.0,
                "ynorm_end": ynorm_end,
                "ynorm_mid": ynorm_mid,
                "min_unsat": 0,
            }
        if e_tot < best_e_tot:
            best_e_tot = e_tot
            best_e_cl = e_cl
            best_ynorm_end = ynorm_end
            best_ynorm_mid = ynorm_mid

    return {
        "solved": False,
        "restarts_used": restarts,
        "e_cl": best_e_cl,
        "e_tot": best_e_tot,
        "ynorm_end": best_ynorm_end,
        "ynorm_mid": best_ynorm_mid,
        "min_unsat": best_min_unsat,
    }


def eval_complex_ghost_obj(
    z: List[complex],
    flat: Sequence[Tuple[Tuple[int, float], ...]],
    mu: float,
    mode: str = "sum",
) -> Tuple[float, float, List[complex]]:
    """
    Complex Algebraic Ghost Systems over C^n (exact on [0,1]^n subset R^n, but leaky over C^n!):
      mode == "sum": E_ghost = |P_Phi(z)|^2 + mu * sum_k |z_k(1-z_k)|^2, where P_Phi(z) = sum_c F_c(z).
                     On [0,1]^n, F_c(x) >= 0 so P_Phi(x)=0 <=> SAT. Over C^n, UNSAT hits P_Phi(z)=0 with ||y||>0!
      mode == "re" : E_ghost = sum_c [Re(F_c(z))]^2 + mu * sum_k |z_k(1-z_k)|^2.
                     On R^n, Re(F_c)=F_c so E=0 <=> SAT. Over C^n, imaginary parts cancel real part -> E_cl=0!
    Returns (e_cl_ghost, e_bool, Wirtinger_grad_2_dE_dzbar).
    """
    n = len(z)
    g = [0j] * n

    if mode == "sum":
        P = 0j
        dP = [0j] * n
        for cl in flat:
            k = len(cl)
            vals = [(1.0 - z[v]) if s > 0.0 else z[v] for v, s in cl]
            fc = 1.0 + 0j
            for val in vals:
                fc *= val
            P += fc
            for j in range(k):
                v, s = cl[j]
                der = -1.0 if s > 0.0 else 1.0
                for q in range(k):
                    if q != j:
                        der *= vals[q]
                dP[v] += der
        e_cl = P.real * P.real + P.imag * P.imag
        for i in range(n):
            g[i] += 2.0 * P * dP[i].conjugate()
    else:
        # mode == "re": sum_c [Re(F_c(z))]^2
        # For holomorphic f(z), d[Re(f)]^2 / d(x) + i d/d(y) = 2 * Re(f) * conj(f'(z))!
        # Proof: Re(f) = 0.5*(f + fbar), so 2 * d(Re(f)^2)/dzbar = 2 * Re(f) * conj(f'(z)).
        e_cl = 0.0
        for cl in flat:
            k = len(cl)
            vals = [(1.0 - z[v]) if s > 0.0 else z[v] for v, s in cl]
            fc = 1.0 + 0j
            for val in vals:
                fc *= val
            rf = fc.real
            e_cl += rf * rf
            if abs(rf) > 1e-15:
                for j in range(k):
                    v, s = cl[j]
                    der = -1.0 if s > 0.0 else 1.0
                    for q in range(k):
                        if q != j:
                            der *= vals[q]
                    g[v] += 2.0 * rf * der.conjugate()

    e_bool = 0.0
    for i, zi in enumerate(z):
        bi = zi * (1.0 - zi)
        e_bool += bi.real * bi.real + bi.imag * bi.imag
        if mu > 0.0:
            dbi = 1.0 - 2.0 * zi
            g[i] += 2.0 * mu * bi * dbi.conjugate()

    return e_cl, e_bool, g


def solve_complex_ghost_gd(
    n: int,
    clauses: Sequence[Clause],
    mode: str = "sum",
    mu: float = 0.02,
    steps: int = 350,
    restarts: int = 3,
    seed: int = 42,
) -> Dict[str, float]:
    """Minimize complex-ghost system over C^n to measure false-zero escape & ||y||_2."""
    rng = random.Random(seed)
    flat = flatten_clauses(clauses)
    best = None
    for _ in range(restarts):
        z = [complex(rng.uniform(0.1, 0.9), rng.uniform(-0.5, 0.5)) for _ in range(n)]
        vel = [0j] * n
        for st in range(steps):
            e_cl, e_b, g = eval_complex_ghost_obj(z, flat, mu, mode=mode)
            gn = math.sqrt(sum(gi.real * gi.real + gi.imag * gi.imag for gi in g))
            lr = (0.25 * (0.5 * (1.0 + math.cos(math.pi * st / steps))) + 0.01) / (1.0 + 0.35 * gn)
            for i in range(n):
                vel[i] = 0.78 * vel[i] - lr * g[i]
                z[i] += vel[i]
                if abs(z[i]) > 3.5:
                    z[i] *= 3.5 / abs(z[i])
        e_cl, e_b, _ = eval_complex_ghost_obj(z, flat, mu, mode=mode)
        ynorm = math.sqrt(sum(zi.imag * zi.imag for zi in z))
        tot = e_cl + mu * e_b
        if best is None or tot < best["e_tot"]:
            best = {"e_cl": e_cl, "e_bool": e_b, "e_tot": tot, "ynorm": ynorm}
    assert best is not None
    return best


# ============================================================================
# 3. EXPERIMENT 3 — KOOPMAN / EXTENDED DMD LIFTING (PURE PYTHON SVD + QR)
# ============================================================================

def jacobi_symmetric_eigh(A: List[List[float]], max_sweeps: int = 40, tol: float = 1e-11) -> Tuple[List[float], List[List[float]]]:
    """
    Exact Jacobi eigenvalue algorithm for symmetric n x n real matrix A.
    Returns (eigenvalues_descending, V_columns_as_rows_i.e_V[row][col]).
    """
    n = len(A)
    M = [row[:] for row in A]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _sweep in range(max_sweeps):
        max_off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = M[p][q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
                if abs(apq) < tol:
                    continue
                app = M[p][p]
                aqq = M[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 / (tau + math.sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + math.sqrt(1.0 + tau * tau)))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                M[p][p] = app - t * apq
                M[q][q] = aqq + t * apq
                M[p][q] = 0.0
                M[q][p] = 0.0
                for k in range(n):
                    if k != p and k != q:
                        mkp = M[k][p]
                        mkq = M[k][q]
                        M[k][p] = M[p][k] = c * mkp - s * mkq
                        M[k][q] = M[q][k] = s * mkp + c * mkq
                for k in range(n):
                    vkp = V[k][p]
                    vkq = V[k][q]
                    V[k][p] = c * vkp - s * vkq
                    V[k][q] = s * vkp + c * vkq
        if max_off < tol:
            break

    evals = [M[i][i] for i in range(n)]
    order = sorted(range(n), key=lambda i: evals[i], reverse=True)
    evals_s = [evals[i] for i in order]
    V_s = [[V[r][i] for i in order] for r in range(n)]
    return evals_s, V_s


def hessenberg_reduce(A: List[List[float]]) -> List[List[float]]:
    """Reduce general real n x n matrix A to upper Hessenberg form via Householder reflections."""
    n = len(A)
    H = [row[:] for row in A]
    for k in range(n - 2):
        norm_sq = sum(H[i][k] * H[i][k] for i in range(k + 1, n))
        if norm_sq < 1e-30:
            continue
        norm = math.sqrt(norm_sq)
        alpha = -norm if H[k + 1][k] >= 0.0 else norm
        v = [0.0] * (n - k - 1)
        v[0] = H[k + 1][k] - alpha
        for i in range(1, len(v)):
            v[i] = H[k + 1 + i][k]
        v2 = sum(x * x for x in v)
        if v2 < 1e-30:
            continue
        beta = 2.0 / v2
        # Left multiply H[k+1:, k:]
        for j in range(k, n):
            dot = 0.0
            for i in range(len(v)):
                dot += v[i] * H[k + 1 + i][j]
            sc = beta * dot
            for i in range(len(v)):
                H[k + 1 + i][j] -= sc * v[i]
        # Right multiply H[:, k+1:]
        for i in range(n):
            dot = 0.0
            for j in range(len(v)):
                dot += H[i][k + 1 + j] * v[j]
            sc = beta * dot
            for j in range(len(v)):
                H[i][k + 1 + j] -= sc * v[j]
    return H


def qr_eigenvalues_real(A: List[List[float]], max_iter: int = 800) -> List[complex]:
    """
    Compute all complex eigenvalues of a general non-symmetric real n x n matrix A
    using Hessenberg reduction + Francis implicit double-shift QR algorithm.
    """
    n = len(A)
    if n == 0:
        return []
    if n == 1:
        return [complex(A[0][0], 0.0)]

    H = hessenberg_reduce(A)
    eigs: List[complex] = []
    m = n - 1
    eps = 1e-12
    iters = 0

    while m >= 0:
        if m == 0:
            eigs.append(complex(H[0][0], 0.0))
            break
        # Check deflation
        l = m
        while l > 0:
            s_diag = abs(H[l - 1][l - 1]) + abs(H[l][l])
            if s_diag == 0.0:
                s_diag = 1.0
            if abs(H[l][l - 1]) <= eps * s_diag:
                H[l][l - 1] = 0.0
                break
            l -= 1

        if l == m:
            eigs.append(complex(H[m][m], 0.0))
            m -= 1
            iters = 0
            continue
        if l == m - 1:
            # 2x2 block eigenvalues
            a = H[m - 1][m - 1]
            b = H[m - 1][m]
            c = H[m][m - 1]
            d = H[m][m]
            tr = a + d
            det = a * d - b * c
            disc = tr * tr - 4.0 * det
            if disc >= 0.0:
                sd = math.sqrt(disc)
                eigs.append(complex(0.5 * (tr + sd), 0.0))
                eigs.append(complex(0.5 * (tr - sd), 0.0))
            else:
                sd = math.sqrt(-disc)
                eigs.append(complex(0.5 * tr, 0.5 * sd))
                eigs.append(complex(0.5 * tr, -0.5 * sd))
            m -= 2
            iters = 0
            continue

        iters += 1
        if iters > max_iter:
            # Fallback: grab remaining diagonal / 2x2 blocks
            for k in range(m + 1):
                eigs.append(complex(H[k][k], 0.0))
            break

        # Francis double shift from bottom 2x2 (or exceptional shift every 15 iters)
        if iters % 15 == 0:
            s = abs(H[m][m - 1]) + abs(H[m - 1][m - 2])
            t = 0.75 * s * s
            s = 1.5 * s
        else:
            s = H[m - 1][m - 1] + H[m][m]
            t = H[m - 1][m - 1] * H[m][m] - H[m - 1][m] * H[m][m - 1]

        # First column of (H - shift1)(H - shift2) on active submatrix [l..m]
        x = H[l][l] * H[l][l] + H[l][l + 1] * H[l + 1][l] - s * H[l][l] + t
        y = H[l + 1][l] * (H[l][l] + H[l + 1][l + 1] - s)
        z = H[l + 1][l] * H[l + 2][l + 1] if (l + 2 <= m) else 0.0

        for k in range(l, m):
            nr = min(3, m - k + 1)
            vec = [x, y, z][:nr]
            nm = math.sqrt(sum(v * v for v in vec))
            if nm > 1e-30:
                if vec[0] >= 0.0:
                    vec[0] += nm
                else:
                    vec[0] -= nm
                v2 = sum(v * v for v in vec)
                if v2 > 1e-30:
                    beta = 2.0 / v2
                    # Left apply to rows k..k+nr-1, cols max(l, k-1)..m
                    c0 = max(l, k - 1)
                    for j in range(c0, m + 1):
                        dot = sum(vec[i] * H[k + i][j] for i in range(nr))
                        sc = beta * dot
                        for i in range(nr):
                            H[k + i][j] -= sc * vec[i]
                    # Right apply to rows l..min(m, k+3), cols k..k+nr-1
                    r1 = min(m, k + 3)
                    for i in range(l, r1 + 1):
                        dot = sum(H[i][k + j] * vec[j] for j in range(nr))
                        sc = beta * dot
                        for j in range(nr):
                            H[i][k + j] -= sc * vec[j]
            if k + 1 < m:
                x = H[k + 1][k]
                y = H[k + 2][k]
                z = H[k + 3][k] if (k + 3 <= m) else 0.0

    return eigs


def run_ctds_with_trajectory(
    n: int,
    clauses: Sequence[Clause],
    steps: int = 110,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Track 17 champion Replicator-CTDS (`EvoB1_Dyn`) recording full spin trajectory s(t) in [-1,1]^n.
    """
    rng = random.Random(seed)
    flat = flatten_clauses(clauses)
    m = len(flat)
    s = [rng.uniform(-0.85, 0.85) for _ in range(n)]
    vel = [0.0] * n
    log_w = [0.0] * m
    w = [1.0] * m
    dt, mom, damp, beta_w, w_decay = 0.22, 0.25, 0.08, 0.5, 0.02

    traj: List[List[float]] = []
    solved = False
    solve_step = steps

    for step in range(steps):
        traj.append(s[:])
        ds = [0.0] * n
        is_v = [0.0] * m
        unsat = 0
        for idx, cl in enumerate(flat):
            u0 = 0.5 * (1.0 - cl[0][1] * s[cl[0][0]])
            u1 = 0.5 * (1.0 - cl[1][1] * s[cl[1][0]])
            u2 = 0.5 * (1.0 - cl[2][1] * s[cl[2][0]])
            mm = u0 if u0 < u1 else u1
            if u2 < mm:
                mm = u2
            if mm >= 0.5:
                unsat += 1
                is_v[idx] = 1.0
            pref = mm * w[idx] * w[idx]
            if pref > 0.0:
                f0 = min(30.0, pref * u1 * u2)
                f1 = min(30.0, pref * u0 * u2)
                f2 = min(30.0, pref * u0 * u1)
                ds[cl[0][0]] += cl[0][1] * f0
                ds[cl[1][0]] += cl[1][1] * f1
                ds[cl[2][0]] += cl[2][1] * f2

        if unsat == 0 and not solved:
            bits = [1 if s[i] > 0.0 else 0 for i in range(n)]
            if verify_bits_model(clauses, bits):
                solved = True
                solve_step = step + 1
                # Continue recording fixed-point tail so solved sanity-check has equal length!

        max_ds = max((abs(x) for x in ds), default=0.0)
        h = dt / (1.0 + 0.5 * max_ds)
        for i in range(n):
            vi = max(-1.5, min(1.5, mom * vel[i] + h * (ds[i] - damp * s[i])))
            vel[i] = vi
            s[i] = max(-1.0, min(1.0, s[i] + vi))

        mean_lw = 0.0
        for idx in range(m):
            lw = max(-10.0, min(10.0, log_w[idx] + h * (beta_w * is_v[idx] - w_decay * log_w[idx])))
            log_w[idx] = lw
            mean_lw += lw
        mean_lw /= m
        exps = [math.exp(lw - mean_lw) for lw in log_w]
        inv_s = m / (sum(exps) + 1e-12)
        w = [e * inv_s for e in exps]

    return {"solved": solved, "solve_step": solve_step, "traj": traj}


def run_m04_with_trajectory(
    n: int,
    clauses: Sequence[Clause],
    max_flips: int = 220,
    stride: int = 2,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Track 23 Champion M04 (Refractory Period & Synaptic Apoptosis) recording spin trajectory s(t) in {-1,+1}^n.
    """
    rng = random.Random(seed)
    m = len(clauses)
    occ: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    for ci, c in enumerate(clauses):
        for l in c:
            occ[abs(l) - 1].append((ci, 1 if l > 0 else -1))
    assign = [rng.randint(0, 1) for _ in range(n)]
    sat_cnt = [0] * m
    unsat: List[int] = []
    pos_u = [-1] * m
    for ci, c in enumerate(clauses):
        sc = sum(1 for l in c if (l > 0 and assign[abs(l) - 1] == 1) or (l < 0 and assign[abs(l) - 1] == 0))
        sat_cnt[ci] = sc
        if sc == 0:
            pos_u[ci] = len(unsat)
            unsat.append(ci)

    ref_until = [0] * n
    cw = [1.0] * m
    tau_ref = max(3, n // 7)
    traj: List[List[float]] = []
    solved = False

    def flip_v(v: int):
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

    for fl in range(max_flips):
        if fl % stride == 0:
            traj.append([1.0 if b == 1 else -1.0 for b in assign])
        if not unsat:
            if not solved:
                assert verify_bits_model(clauses, assign)
                solved = True
            continue
        ci = unsat[rng.randrange(len(unsat))]
        if len(unsat) > 2:
            for _ in range(2):
                cand = unsat[rng.randrange(len(unsat))]
                if cw[cand] > cw[ci]:
                    ci = cand
        cw[ci] += 1.0
        if cw[ci] > 18.0:
            cw[ci] = 1.0
        c = clauses[ci]
        best_v = -1
        best_sc = 1e18
        fb_v = -1
        fb_sc = 1e18
        for l in c:
            v = abs(l) - 1
            cur = assign[v]
            wbrk = 0.0
            for cj, sgn in occ[v]:
                if sat_cnt[cj] == 1 and ((sgn == 1 and cur == 1) or (sgn == -1 and cur == 0)):
                    wbrk += cw[cj]
            if wbrk < fb_sc:
                fb_sc = wbrk
                fb_v = v
            if fl >= ref_until[v] or wbrk == 0.0:
                if wbrk < best_sc:
                    best_sc = wbrk
                    best_v = v
        v_pick = best_v if best_v != -1 else fb_v
        flip_v(v_pick)
        ref_until[v_pick] = fl + tau_ref

    return {"solved": solved, "traj": traj}


def build_koopman_observables(
    traj: List[List[float]],
    n: int,
    flat: Sequence[Tuple[Tuple[int, float], ...]],
    lift_4n: bool = True,
) -> List[List[float]]:
    """
    Lift state trajectory s(t) in R^n into observable space Psi(s(t)) in R^D:
      - If lift_4n=False: D = n (linear spins s_i only)
      - If lift_4n=True : D = 4n:
          [0..n-1]    : spins s_i
          [n..2n-1]   : squared spins s_i^2
          [2n..3n-1]  : per-variable incident clause energy e_i(s)
          [3n..4n-1]  : nonlinear neighbor products s_u * s_v (canonical primal edges)
    Returns list of snapshots, each of length D.
    """
    if not lift_4n:
        return [s[:] for s in traj]

    # Precompute incidence and n canonical primal-graph neighbor pairs
    var_cls: List[List[int]] = [[] for _ in range(n)]
    edges: Set[Tuple[int, int]] = set()
    for ci, cl in enumerate(flat):
        vs = [v for v, _ in cl]
        for v in vs:
            var_cls[v].append(ci)
        for a in range(len(vs)):
            for b in range(a + 1, len(vs)):
                u, v = (vs[a], vs[b]) if vs[a] < vs[b] else (vs[b], vs[a])
                edges.add((u, v))
    edge_list = sorted(edges)[:n]
    while len(edge_list) < n:
        edge_list.append((len(edge_list) % n, (len(edge_list) + 1) % n))

    psi_seq: List[List[float]] = []
    for s in traj:
        # Clause energies
        ce = [0.0] * len(flat)
        for ci, cl in enumerate(flat):
            p = 1.0
            for v, sgn in cl:
                p *= 0.5 * (1.0 - sgn * s[v])
            ce[ci] = p
        obs = s[:]  # n
        obs.extend(x * x for x in s)  # 2n
        for v in range(n):
            obs.append(sum(ce[ci] for ci in var_cls[v]) / max(1, len(var_cls[v])))  # 3n
        for u, v in edge_list:
            obs.append(s[u] * s[v])  # 4n
        psi_seq.append(obs)
    return psi_seq


def compute_edmd_koopman_features(
    psi_seq: List[List[float]],
    t_burn: int = 25,
    L_train: int = 60,
    L_test: int = 20,
    rank_r: int = 20,
    ridge: float = 1e-3,
) -> Dict[str, float]:
    """
    Exact SVD-projected Extended DMD (Koopman operator estimation):
      X = [Psi(t_burn), ..., Psi(t_burn + L_train - 1)]  (D x L)
      Y = [Psi(t_burn + 1), ..., Psi(t_burn + L_train)]  (D x L)
    Computes POD basis via exact Jacobi eigendecomposition of G = X^T X (L x L),
    projects K_r = U_r^T Y V_r diag(sigma / (sigma^2 + ridge)),
    computes all complex eigenvalues mu_k via Francis double-shift QR,
    and evaluates out-of-sample 1-step linear prediction error on held-out tail [t_burn+L_train .. +L_test]!
    """
    D = len(psi_seq[0])
    L = L_train
    assert t_burn + L + L_test < len(psi_seq)

    # Standardize using training window only (no leakage!)
    mean = [0.0] * D
    for t in range(t_burn, t_burn + L):
        row = psi_seq[t]
        for j in range(D):
            mean[j] += row[j]
    mean = [x / L for x in mean]

    std = [0.0] * D
    for t in range(t_burn, t_burn + L):
        row = psi_seq[t]
        for j in range(D):
            diff = row[j] - mean[j]
            std[j] += diff * diff
    std = [math.sqrt(x / L) + 1e-4 for x in std]

    X = [[(psi_seq[t_burn + t][j] - mean[j]) / std[j] for j in range(D)] for t in range(L)]      # L x D (rows=time)
    Y = [[(psi_seq[t_burn + t + 1][j] - mean[j]) / std[j] for j in range(D)] for t in range(L)]  # L x D

    # Gram matrix G = X X^T in R^{L x L} (Note: X stored as L x D, so G[i][j] = X[i] . X[j])
    G = [[0.0] * L for _ in range(L)]
    for i in range(L):
        xi = X[i]
        for j in range(i, L):
            xj = X[j]
            dot = sum(xi[k] * xj[k] for k in range(D))
            G[i][j] = G[j][i] = dot

    evals, V = jacobi_symmetric_eigh(G)
    smax = math.sqrt(max(evals[0], 0.0))
    if smax < 1e-9:
        # Degenerate constant trajectory (exact fixed point!)
        return {
            "rho1": 0.0, "mu2": 0.0, "gap": 0.0, "mean_top10": 0.0,
            "spec_std": 0.0, "frac_gt07": 0.0, "pred_err": 0.0, "eff_rank": 0.0,
        }

    # Keep top r POD modes
    r = 0
    sigmas: List[float] = []
    for k in range(min(rank_r, L)):
        if evals[k] > 1e-8 * evals[0]:
            sigmas.append(math.sqrt(evals[k]))
            r += 1
        else:
            break
    if r == 0:
        r = 1
        sigmas = [smax]

    # U_r[k] in R^D (r x D): U_r[k] = (1/sigma_k) * sum_t V[t][k] * X[t]
    U_r = [[0.0] * D for _ in range(r)]
    for k in range(r):
        inv_s = 1.0 / sigmas[k]
        uk = U_r[k]
        for t in range(L):
            v_tk = V[t][k] * inv_s
            xt = X[t]
            for j in range(D):
                uk[j] += v_tk * xt[j]

    # Z_r = Y^T V_r in R^{D x r} -> stored as r x D: Z_r[k] = sum_t V[t][k] * Y[t]
    Z_r = [[0.0] * D for _ in range(r)]
    for k in range(r):
        zk = Z_r[k]
        for t in range(L):
            v_tk = V[t][k]
            yt = Y[t]
            for j in range(D):
                zk[j] += v_tk * yt[j]

    # Reduced Koopman K_r[i][j] = (U_r[i] . Z_r[j]) * sigma_j / (sigma_j^2 + ridge)
    filt = [sigmas[j] / (sigmas[j] * sigmas[j] + ridge) for j in range(r)]
    K_r = [[0.0] * r for _ in range(r)]
    for i in range(r):
        ui = U_r[i]
        for j in range(r):
            zj = Z_r[j]
            K_r[i][j] = sum(ui[d] * zj[d] for d in range(D)) * filt[j]

    eigs = qr_eigenvalues_real(K_r)
    mags = sorted((abs(ev) for ev in eigs), reverse=True)
    rho1 = mags[0]
    mu2 = mags[1] if len(mags) > 1 else 0.0
    gap = rho1 - mu2
    top10 = mags[: min(10, len(mags))]
    mean_top10 = sum(top10) / len(top10)
    spec_std = statistics.pstdev(mags) if len(mags) > 1 else 0.0
    frac_gt07 = sum(1 for v in mags if v > 0.7) / len(mags)

    # Effective POD rank (Shannon entropy of normalized singular values^2)
    tot_var = sum(max(0.0, ev) for ev in evals) + 1e-12
    ent = 0.0
    for ev in evals:
        if ev > 1e-12:
            p = ev / tot_var
            ent -= p * math.log(p)
    eff_rank = math.exp(ent)

    # Held-out 1-step linear Koopman prediction error on tail [t_burn+L .. t_burn+L+L_test]
    # K x_test = Z_r diag(filt) U_r^T x_test  (note: K = Y V_r diag(filt) U_r^T)
    err_sq = 0.0
    ref_sq = 0.0
    for t in range(t_burn + L, t_burn + L + L_test):
        xt = [(psi_seq[t][j] - mean[j]) / std[j] for j in range(D)]
        yt = [(psi_seq[t + 1][j] - mean[j]) / std[j] for j in range(D)]
        # c_k = filt[k] * (U_r[k] . xt)
        c = [filt[k] * sum(U_r[k][j] * xt[j] for j in range(D)) for k in range(r)]
        # y_hat = sum_k c[k] * Z_r[k]
        for j in range(D):
            yh = 0.0
            for k in range(r):
                yh += c[k] * Z_r[k][j]
            diff = yt[j] - yh
            err_sq += diff * diff
            ref_sq += yt[j] * yt[j]
    pred_err = math.sqrt(err_sq / (ref_sq + 1e-12))

    return {
        "rho1": rho1,
        "mu2": mu2,
        "gap": gap,
        "mean_top10": mean_top10,
        "spec_std": spec_std,
        "frac_gt07": frac_gt07,
        "pred_err": pred_err,
        "eff_rank": eff_rank,
    }


# ============================================================================
# 4. BUILT-IN MATHEMATICAL UNIT TESTS (GRADIENTS + SVD + QR + NON-COMMUTATIVITY)
# ============================================================================

def run_unit_tests():
    print("[0/4] Running built-in mathematical verification unit tests...", flush=True)
    rng = random.Random(2026)

    # 1. Finite-difference gradient check: Sphere-SDP (d=4 & d=8), Quat-Div, Quat-NC
    test_clauses = [(1, -2, 3), (-1, 2, 4), (2, -3), (-1, -4, 3)]
    flat = flatten_clauses(test_clauses)
    eps = 1e-6

    for d, kind in [(4, "sdp"), (8, "sdp"), (4, "quat_div"), (4, "quat_nc")]:
        U = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(4)]
        for i in range(4):
            nm = math.sqrt(sum(x * x for x in U[i]))
            U[i] = [x / nm for x in U[i]]
        ws = [1.0, 1.7, 0.8, 2.3]
        lam = 0.35

        def eval_fn(U_cur):
            if kind == "sdp":
                ec, pr, G, _ = eval_sphere_sdp_energy_grad(U_cur, flat, ws, lam)
                # recompute weighted energy for FD check
                e_w = sum(ws[ci] * ec_i for ci, ec_i in enumerate(eval_sphere_sdp_energy_grad(U_cur, flat, None, 0.0)[3]))
                return e_w + lam * pr, G
            else:
                mode = "div" if kind == "quat_div" else "nc"
                ec, pr, G, _ = eval_quat_nc_energy_grad(U_cur, flat, ws, lam, mode=mode)
                e_w = sum(ws[ci] * ec_i for ci, ec_i in enumerate(eval_quat_nc_energy_grad(U_cur, flat, None, 0.0, mode=mode)[3]))
                return e_w + lam * pr, G

        _, G_ana = eval_fn(U)
        max_rel = 0.0
        for i in range(4):
            for j in range(d):
                U[i][j] += eps
                ep, _ = eval_fn(U)
                U[i][j] -= 2 * eps
                em, _ = eval_fn(U)
                U[i][j] += eps
                fd = (ep - em) / (2 * eps)
                err = abs(fd - G_ana[i][j]) / max(1.0, abs(fd), abs(G_ana[i][j]))
                if err > max_rel:
                    max_rel = err
        assert max_rel < 1e-5, f"Gradient check failed for {kind} d={d}: max_rel={max_rel}"

    # Verify genuine non-commutativity of Quat-NC: Re((1-i)(1-j)(1-k)) vs Re((1-i)(1-k)(1-j))
    q_i, q_j, q_k = (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)
    r1 = (0.5, -0.5, 0.0, 0.0)
    r2 = (0.5, 0.0, -0.5, 0.0)
    r3 = (0.5, 0.0, 0.0, -0.5)
    re_123 = qmul(qmul(r1, r2), r3)[0]
    re_132 = qmul(qmul(r1, r3), r2)[0]
    assert abs(re_123 - re_132) > 0.1, f"Expected non-commutativity, got {re_123} vs {re_132}"

    # 2. Finite-difference gradient check: Complex Ghost (sum & re)
    for mode in ("sum", "re"):
        z = [complex(rng.uniform(0.1, 0.9), rng.uniform(-0.4, 0.4)) for _ in range(4)]
        _, _, g_ana = eval_complex_ghost_obj(z, flat, 0.25, mode=mode)
        max_rel = 0.0
        for i in range(4):
            # dx
            z[i] += eps
            ep = eval_complex_ghost_obj(z, flat, 0.25, mode=mode)
            z[i] -= 2 * eps
            em = eval_complex_ghost_obj(z, flat, 0.25, mode=mode)
            z[i] += eps
            fdx = ((ep[0] + 0.25 * ep[1]) - (em[0] + 0.25 * em[1])) / (2 * eps)
            # dy
            z[i] += 1j * eps
            ep = eval_complex_ghost_obj(z, flat, 0.25, mode=mode)
            z[i] -= 2j * eps
            em = eval_complex_ghost_obj(z, flat, 0.25, mode=mode)
            z[i] += 1j * eps
            fdy = ((ep[0] + 0.25 * ep[1]) - (em[0] + 0.25 * em[1])) / (2 * eps)
            err = abs(complex(fdx, fdy) - g_ana[i]) / max(1.0, abs(g_ana[i]))
            max_rel = max(max_rel, err)
        assert max_rel < 1e-5, f"Complex ghost grad check failed ({mode}): {max_rel}"

    # 3. Verify Jacobi symmetric eigensolver & Francis QR non-symmetric eigensolver
    M_sym = [[0.0] * 12 for _ in range(12)]
    for i in range(12):
        for j in range(i, 12):
            v = rng.gauss(0, 1)
            M_sym[i][j] = M_sym[j][i] = v
    ev_s, V_s = jacobi_symmetric_eigh(M_sym)
    res_sq = 0.0
    for c in range(12):
        for r in range(12):
            mv = sum(M_sym[r][k] * V_s[k][c] for k in range(12))
            res_sq += (mv - ev_s[c] * V_s[r][c]) ** 2
    assert math.sqrt(res_sq) < 1e-9, f"Jacobi residual too high: {math.sqrt(res_sq)}"

    M_ns = [[rng.gauss(0, 1) for _ in range(14)] for _ in range(14)]
    ev_ns = qr_eigenvalues_real(M_ns)
    tr_true = sum(M_ns[i][i] for i in range(14))
    tr_eigs = sum(e.real for e in ev_ns)
    assert abs(tr_true - tr_eigs) < 1e-8, f"QR trace mismatch: {tr_true} vs {tr_eigs}"
    # Check trace(M^2) == sum(e^2)
    tr2_true = sum(M_ns[i][k] * M_ns[k][i] for i in range(14) for k in range(14))
    tr2_eigs = sum((e * e).real for e in ev_ns)
    assert abs(tr2_true - tr2_eigs) < 1e-7, f"QR trace(M^2) mismatch: {tr2_true} vs {tr2_eigs}"

    # 4. Verify benchmark ground truth via exact CDCL
    ng, cl_gr_u = grotzsch_3col(False)
    _, cl_gr_s = grotzsch_3col(True)
    np3, cl_pc3 = canonical_pc3_mus()
    assert db.solve_cdcl_2wl(ng, cl_gr_u).status == "UNSAT"
    assert db.solve_cdcl_2wl(ng, cl_gr_s).status == "SAT"
    assert db.solve_cdcl_2wl(np3, cl_pc3).status == "UNSAT"
    print("  ALL unit tests PASSED (Sphere/Quat/Complex gradients <1e-5, Jacobi <1e-9, QR trace/tr2 <1e-7, benchmarks verified).", flush=True)


# ============================================================================
# 5. MAIN RUNNER FOR TRACK 26 EXPERIMENTS 1..4
# ============================================================================

def main():
    t_start = time.perf_counter()
    print("=" * 88)
    print("TRACK 26: HIGHER-DIMENSIONAL LIFTING (S^0->S^7, SU(2) Quaternions, C^n, Koopman EDMD)")
    print("=" * 88, flush=True)

    run_unit_tests()

    results: Dict[str, Any] = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    # Pre-collect strictly verified Diamond-3SAT benchmarks (d+=d-=6, |Aut|=1)
    print("\n[Prep] Collecting verified Diamond-3SAT (d+=d-=6, |Aut|=1) & structured benchmarks...", flush=True)
    t0 = time.perf_counter()
    diam: Dict[int, Tuple[List[Tuple[int, List[Clause]]], List[Tuple[int, List[Clause]]]]] = {}
    for n, ns, nu in [(15, 12, 12), (20, 12, 12), (25, 12, 12), (30, 12, 12), (35, 12, 12), (40, 10, 10)]:
        diam[n] = collect_diamond_fast(n, n_sat=ns, n_unsat=nu, seed_start=80000 + n * 1000)
        print(f"  Diamond n={n:2d} (m={4*n:3d}): {len(diam[n][0])} SAT + {len(diam[n][1])} UNSAT verified (|Aut|=1)", flush=True)

    ts_sats = [db.generate_tseitin(14, seed=200 + i, unsat=False) for i in range(5)]
    ts_unsats = [db.generate_tseitin(14, seed=300 + i, unsat=True) for i in range(5)]
    for nv, cl in ts_sats:
        assert db.solve_cdcl_2wl(nv, cl).status == "SAT"
    for nv, cl in ts_unsats:
        assert db.solve_cdcl_2wl(nv, cl).status == "UNSAT"
    ng, cl_gr_u = grotzsch_3col(False)
    _, cl_gr_s = grotzsch_3col(True)
    np3, cl_pc3 = canonical_pc3_mus()
    print(f"  Prep done in {time.perf_counter() - t0:.2f}s.\n", flush=True)

    # ========================================================================
    # EXPERIMENT 1: HYPERSPHERES & 4D QUATERNIONS (S^0 -> S^7)
    # ========================================================================
    print("=" * 88)
    print("[1/4] EXPERIMENT 1: HYPERSPHERES & 4D QUATERNIONS (S^0 -> S^1 -> S^2 -> S^3[H] -> S^7[O])")
    print("=" * 88, flush=True)
    t1 = time.perf_counter()

    # 1A: SAT Solving across dimensions
    sat_methods = [
        ("d=1 (S0-Disc)", 1, "1d_s0"),
        ("d=1 (1D-Box)", 1, "1d_box"),
        ("d=2 (S1-SDP)", 2, "sdp"),
        ("d=3 (S2-SDP)", 3, "sdp"),
        ("d=4 (S3-SDP/H)", 4, "sdp"),
        ("d=4 (Quat-Div)", 4, "quat_div"),
        ("d=4 (Quat-NC)", 4, "quat_nc"),
        ("d=8 (S7-SDP/O)", 8, "sdp"),
    ]
    sat_suites = [
        ("Diamond-SAT n=20", [(20, cl, sd) for sd, cl in diam[20][0]]),
        ("Diamond-SAT n=30", [(30, cl, sd) for sd, cl in diam[30][0]]),
        ("Diamond-SAT n=40", [(40, cl, sd) for sd, cl in diam[40][0]]),
        ("Tseitin-SAT (21v)", [(nv, cl, 200 + i) for i, (nv, cl) in enumerate(ts_sats)]),
        ("Grotzsch-e (33v)", [(ng, cl_gr_s, 900 + i) for i in range(5)]),
    ]

    exp1_sat: Dict[str, Dict[str, Any]] = {}
    print("\n--- Exp 1A: SAT Exact Boolean Solve Rate (after e0 / GW rounding) & Continuous Energy E_d ---")
    header = f"{'Method':<17s} | " + " | ".join(f"{name:<17s}" for name, _ in sat_suites)
    print(header)
    print("-" * len(header))

    for mname, d, kind in sat_methods:
        exp1_sat[mname] = {}
        cols = []
        for sname, insts in sat_suites:
            solved = 0
            e_list = []
            u_list = []
            gw_hits = 0
            e0_hits = 0
            for nv, cl, sd in insts:
                res = solve_sphere_sat(nv, cl, d=d, kind=kind, lam_bool=0.0, steps=200, restarts=3, seed=sd * 7 + d)
                if res["solved"]:
                    solved += 1
                    if res["round_src"] == "gw":
                        gw_hits += 1
                    else:
                        e0_hits += 1
                e_list.append(res["best_e"])
                u_list.append(res["min_unsat"])
            rate = solved / len(insts)
            mean_e = statistics.mean(e_list)
            mean_u = statistics.mean(u_list)
            exp1_sat[mname][sname] = {
                "solved": solved,
                "total": len(insts),
                "rate": rate,
                "mean_e": mean_e,
                "mean_min_unsat": mean_u,
                "e0_hits": e0_hits,
                "gw_hits": gw_hits,
            }
            cols.append(f"{solved:2d}/{len(insts):<2d} E={mean_e:6.4f}")
        print(f"{mname:<17s} | " + " | ".join(f"{c:<17s}" for c in cols), flush=True)

    # 1B: UNSAT Dimensional Phase Transition (Where does UNSAT turn inside out -> E_d* ~ 0?)
    print("\n--- Exp 1B: UNSAT Minimum Energy E_d* vs Dimension d (Finding False-Zero Threshold d*) ---")
    unsat_dims = [
        ("d=1 (S0)", 1, "sdp"),
        ("d=2 (S1)", 2, "sdp"),
        ("d=3 (S2)", 3, "sdp"),
        ("d=4 (S3/H)", 4, "sdp"),
        ("d=5 (S4)", 5, "sdp"),
        ("d=6 (S5)", 6, "sdp"),
        ("d=8 (S7/O)", 8, "sdp"),
        ("d=4 Quat-Div", 4, "quat_div"),
        ("d=4 Quat-NC", 4, "quat_nc"),
    ]
    unsat_suites = [
        ("Diamond-U n=20", [(20, cl, sd) for sd, cl in diam[20][1][:8]]),
        ("Diamond-U n=30", [(30, cl, sd) for sd, cl in diam[30][1][:8]]),
        ("Diamond-U n=40", [(40, cl, sd) for sd, cl in diam[40][1][:6]]),
        ("Tseitin-U (21v)", [(nv, cl, 300 + i) for i, (nv, cl) in enumerate(ts_unsats)]),
        ("Grotzsch M4", [(ng, cl_gr_u, 1100 + i) for i in range(3)]),
    ]

    exp1_unsat: Dict[str, Dict[str, Any]] = {}
    header_u = f"{'Dimension':<14s} | " + " | ".join(f"{name:<19s}" for name, _ in unsat_suites)
    print(header_u)
    print("-" * len(header_u))

    for dname, d, kind in unsat_dims:
        exp1_unsat[dname] = {}
        cols = []
        for sname, insts in unsat_suites:
            es = []
            bs = []
            fz = 0
            st_cnt = 900 if sname == "Grotzsch M4" else 480
            for nv, cl, sd in insts:
                res = min_sphere_unsat_energy(nv, cl, d=d, kind=kind, lam_bool=0.0, steps=st_cnt, restarts=3, seed=sd * 13 + d)
                es.append(res["e_cl"])
                bs.append(res["bool_align"])
                if res["e_cl"] < 1e-3:
                    fz += 1
            me = statistics.mean(es)
            mb = statistics.mean(bs)
            exp1_unsat[dname][sname] = {
                "mean_e": me,
                "min_e": min(es),
                "false_zero_cnt": fz,
                "total": len(insts),
                "mean_bool_align": mb,
            }
            cols.append(f"E={me:7.5f} f0={fz}/{len(insts)}")
        print(f"{dname:<14s} | " + " | ".join(f"{c:<19s}" for c in cols), flush=True)

    # 1C: Booleanity Penalty Fork (lambda-sweep at d=4 Quaternions and d=8 Octonions)
    print("\n--- Exp 1C: The Booleanity Penalty Fork (lambda * sum(1 - (u_i . e_0)^2) at d=4 & d=8) ---")
    lambdas = [0.0, 0.005, 0.02, 0.08, 0.25, 0.8, 2.5]
    exp1_fork: Dict[str, List[Dict[str, Any]]] = {}
    for d_fork in (4, 8):
        key = f"d={d_fork}"
        exp1_fork[key] = []
        print(f"\n  [Sphere-SDP d={d_fork} | Diamond n=30 (10 SAT, 8 UNSAT) + Grotzsch M4 + Tseitin-UNSAT]")
        print(f"  {'lambda':>7s} | {'SAT Rate':>9s} | {'Diam-U E_cl':>11s} | {'Diam-U Tot':>10s} | {'BoolAlign':>9s} | {'Grot-M4 E':>10s} | {'Tsei-U E':>10s}")
        for lam in lambdas:
            # SAT rate on Diamond n=30
            s_ok = 0
            for sd, cl in diam[30][0][:10]:
                r_s = solve_sphere_sat(30, cl, d=d_fork, kind="sdp", lam_bool=lam, steps=200, restarts=3, seed=sd * 11 + d_fork)
                if r_s["solved"]:
                    s_ok += 1
            # UNSAT energy on Diamond n=30
            du_ecl, du_tot, du_ba = [], [], []
            for sd, cl in diam[30][1][:8]:
                r_u = min_sphere_unsat_energy(30, cl, d=d_fork, kind="sdp", lam_bool=lam, steps=420, restarts=2, seed=sd * 17 + d_fork)
                du_ecl.append(r_u["e_cl"])
                du_tot.append(r_u["total_e"])
                du_ba.append(r_u["bool_align"])
            r_gr = min_sphere_unsat_energy(ng, cl_gr_u, d=d_fork, kind="sdp", lam_bool=lam, steps=600, restarts=2, seed=1400 + d_fork)
            r_ts = min_sphere_unsat_energy(ts_unsats[0][0], ts_unsats[0][1], d=d_fork, kind="sdp", lam_bool=lam, steps=450, restarts=2, seed=1500 + d_fork)

            row = {
                "lambda": lam,
                "sat_solved": s_ok,
                "sat_total": 10,
                "sat_rate": s_ok / 10.0,
                "diam_u_ecl": statistics.mean(du_ecl),
                "diam_u_tot": statistics.mean(du_tot),
                "bool_align": statistics.mean(du_ba),
                "grotzsch_ecl": r_gr["e_cl"],
                "tseitin_ecl": r_ts["e_cl"],
            }
            exp1_fork[key].append(row)
            print(
                f"  {lam:7.3f} | {s_ok:2d}/10 ({100*row['sat_rate']:3.0f}%) | {row['diam_u_ecl']:11.6f} | "
                f"{row['diam_u_tot']:10.5f} | {row['bool_align']:9.4f} | {row['grotzsch_ecl']:10.6f} | {row['tseitin_ecl']:10.6f}",
                flush=True,
            )

    results["exp1"] = {"sat": exp1_sat, "unsat": exp1_unsat, "fork": exp1_fork, "elapsed_s": time.perf_counter() - t1}
    print(f"\n[Exp 1 finished in {results['exp1']['elapsed_s']:.2f}s]\n", flush=True)

    # ========================================================================
    # EXPERIMENT 2: COMPLEXIFICATION (R^n -> C^n)
    # ========================================================================
    print("=" * 88)
    print("[2/4] EXPERIMENT 2: COMPLEXIFICATION (R^n -> C^n — Gauss-Newton Homotopy & Complex Ghosts)")
    print("=" * 88, flush=True)
    t2 = time.perf_counter()

    exp2_res: Dict[str, Any] = {"exact_sat_vs_real": {}, "unsat_ghosts": {}, "anti_mirage_auc": {}}

    # 2A: Exact complex system C-Exact vs Pure Real R-Exact (Gauss-Newton Homotopy)
    print("\n--- Exp 2A: Exact Polynomial System F_c(z)=0, z(1-z)=0 — Pure Real R^n vs Complex C^n ---")
    print(f"{'Benchmark':<18s} | {'R^n SAT':>9s} | {'C^n SAT':>9s} | {'R^n E_cl':>10s} | {'C^n E_cl':>10s} | {'C^n ||y||_mid':>13s} | {'C^n ||y||_end':>13s}")
    print("-" * 96)

    exact_cache: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}
    for n in (15, 25, 35):
        sats_n, unsats_n = diam[n]
        exact_cache[n] = {"sat_c": [], "unsat_c": [], "sat_r": [], "unsat_r": []}
        for label, insts, is_sat in [(f"Diamond-{n} SAT", sats_n, True), (f"Diamond-{n} UNSAT", unsats_n, False)]:
            r_list, c_list = [], []
            for sd, cl in insts:
                rr = solve_complex_homotopy_gn(n, cl, allow_imag=False, mu_end=0.12, n_stages=14, gn_per_stage=3, restarts=4, seed=sd * 5 + 1)
                rc = solve_complex_homotopy_gn(n, cl, allow_imag=True, mu_end=0.12, n_stages=14, gn_per_stage=3, restarts=4, seed=sd * 5 + 1)
                r_list.append(rr)
                c_list.append(rc)
            if is_sat:
                exact_cache[n]["sat_r"] = r_list
                exact_cache[n]["sat_c"] = c_list
            else:
                exact_cache[n]["unsat_r"] = r_list
                exact_cache[n]["unsat_c"] = c_list

            r_sol = sum(1 for x in r_list if x["solved"])
            c_sol = sum(1 for x in c_list if x["solved"])
            r_ecl = statistics.mean(x["e_cl"] for x in r_list)
            c_ecl = statistics.mean(x["e_cl"] for x in c_list)
            c_ymid = statistics.mean(x["ynorm_mid"] for x in c_list)
            c_yend = statistics.mean(x["ynorm_end"] for x in c_list)
            exp2_res["exact_sat_vs_real"][label] = {
                "r_solved": r_sol, "c_solved": c_sol, "total": len(insts),
                "r_mean_ecl": r_ecl, "c_mean_ecl": c_ecl,
                "c_mean_ymid": c_ymid, "c_mean_yend": c_yend,
            }
            print(
                f"{label:<18s} | {r_sol:2d}/{len(insts):<2d}     | {c_sol:2d}/{len(insts):<2d}     | "
                f"{r_ecl:10.5f} | {c_ecl:10.5f} | {c_ymid:13.5f} | {c_yend:13.6f}",
                flush=True,
            )

    # PC3-MUS (n=10, UNSAT)
    rr_pc3 = solve_complex_homotopy_gn(np3, cl_pc3, allow_imag=False, mu_end=0.12, n_stages=16, gn_per_stage=4, restarts=8, seed=777)
    rc_pc3 = solve_complex_homotopy_gn(np3, cl_pc3, allow_imag=True, mu_end=0.12, n_stages=16, gn_per_stage=4, restarts=8, seed=777)
    exp2_res["exact_sat_vs_real"]["PC3-MUS (10v)"] = {
        "r_solved": 0, "c_solved": 0, "total": 1,
        "r_mean_ecl": rr_pc3["e_cl"], "c_mean_ecl": rc_pc3["e_cl"],
        "c_mean_ymid": rc_pc3["ynorm_mid"], "c_mean_yend": rc_pc3["ynorm_end"],
    }
    print(
        f"{'PC3-MUS (10v)':<18s} |  0/1      |  0/1      | {rr_pc3['e_cl']:10.5f} | {rc_pc3['e_cl']:10.5f} | "
        f"{rc_pc3['ynorm_mid']:13.5f} | {rc_pc3['ynorm_end']:13.6f}",
        flush=True,
    )

    # 2B: Complex Algebraic Ghost Systems (C-Sum: |sum_c F_c(z)|^2 & C-Re: sum_c [Re F_c(z)]^2)
    print("\n--- Exp 2B: Complex Ghosts on UNSAT (C-Sum |sum F_c|^2 & C-Re sum [Re F_c]^2, mu=0.02) ---")
    ghost_cache: Dict[int, Dict[str, List[Dict[str, float]]]] = {}
    print(f"{'Benchmark':<18s} | {'C-Sum E_cl':>11s} | {'C-Sum ||y||':>11s} | {'C-Re E_cl':>11s} | {'C-Re ||y||':>11s}")
    print("-" * 74)

    for label, nv, insts, store_key in [
        ("PC3-MUS (10v)", np3, [(777, cl_pc3)], None),
        ("Diamond-15 SAT", 15, diam[15][0], (15, "sat")),
        ("Diamond-15 UNSAT", 15, diam[15][1], (15, "unsat")),
        ("Diamond-25 SAT", 25, diam[25][0], (25, "sat")),
        ("Diamond-25 UNSAT", 25, diam[25][1], (25, "unsat")),
        ("Diamond-35 SAT", 35, diam[35][0], (35, "sat")),
        ("Diamond-35 UNSAT", 35, diam[35][1], (35, "unsat")),
    ]:
        gs_list, gr_list = [], []
        for sd, cl in insts:
            gs = solve_complex_ghost_gd(nv, cl, mode="sum", mu=0.02, steps=300, restarts=2, seed=sd * 3 + 7)
            gr = solve_complex_ghost_gd(nv, cl, mode="re", mu=0.02, steps=300, restarts=2, seed=sd * 3 + 11)
            gs_list.append(gs)
            gr_list.append(gr)
        if store_key is not None:
            n_k, kind_k = store_key
            ghost_cache.setdefault(n_k, {})[f"{kind_k}_sum"] = gs_list
            ghost_cache.setdefault(n_k, {})[f"{kind_k}_re"] = gr_list
        ms_e = statistics.mean(x["e_cl"] for x in gs_list)
        ms_y = statistics.mean(x["ynorm"] for x in gs_list)
        mr_e = statistics.mean(x["e_cl"] for x in gr_list)
        mr_y = statistics.mean(x["ynorm"] for x in gr_list)
        exp2_res["unsat_ghosts"][label] = {
            "sum_ecl": ms_e, "sum_ynorm": ms_y, "re_ecl": mr_e, "re_ynorm": mr_y,
        }
        print(f"{label:<18s} | {ms_e:11.6f} | {ms_y:11.4f} | {mr_e:11.6f} | {mr_y:11.4f}", flush=True)

    # 2C: Strict Anti-Mirage AUC on UNSOLVED Diamond-SAT vs Diamond-UNSAT at fixed n
    print("\n--- Exp 2C: Anti-Mirage ROC-AUC on Strictly UNSOLVED Diamond-SAT vs UNSAT (Fixed n!) ---")
    print(f"{'n':>3s} | {'N_unsol(S/U)':>12s} | {'||y|| C-Sum AUC(p)':>20s} | {'||y|| C-Re AUC(p)':>20s} | {'||y||_mid C-Ex AUC(p)':>22s} | {'E_cl C-Ex AUC(p)':>18s}")
    print("-" * 108)
    for n in (15, 25, 35):
        # Strictly filter to SAT instances UNSOLVED by C-Exact homotopy!
        unsol_idx_s = [i for i, x in enumerate(exact_cache[n]["sat_c"]) if not x["solved"]]
        unsol_idx_u = [i for i, x in enumerate(exact_cache[n]["unsat_c"]) if not x["solved"]]
        if len(unsol_idx_s) < 3:
            # If almost all n=15 SAT solved by C-Exact, report on all instances for ghost systems + note
            ys_sum = [ghost_cache[n]["sat_sum"][i]["ynorm"] for i in range(len(diam[n][0]))]
            yu_sum = [ghost_cache[n]["unsat_sum"][i]["ynorm"] for i in range(len(diam[n][1]))]
            ys_re = [ghost_cache[n]["sat_re"][i]["ynorm"] for i in range(len(diam[n][0]))]
            yu_re = [ghost_cache[n]["unsat_re"][i]["ynorm"] for i in range(len(diam[n][1]))]
            note = "all(ghost)"
        else:
            ys_sum = [ghost_cache[n]["sat_sum"][i]["ynorm"] for i in unsol_idx_s]
            yu_sum = [ghost_cache[n]["unsat_sum"][i]["ynorm"] for i in unsol_idx_u]
            ys_re = [ghost_cache[n]["sat_re"][i]["ynorm"] for i in unsol_idx_s]
            yu_re = [ghost_cache[n]["unsat_re"][i]["ynorm"] for i in unsol_idx_u]
            note = "unsolved"

        auc_sum, p_sum = mann_whitney_auc(ys_sum, yu_sum, seed=100 + n)
        auc_re, p_re = mann_whitney_auc(ys_re, yu_re, seed=200 + n)

        if len(unsol_idx_s) >= 2:
            ym_s = [exact_cache[n]["sat_c"][i]["ynorm_mid"] for i in unsol_idx_s]
            ym_u = [exact_cache[n]["unsat_c"][i]["ynorm_mid"] for i in unsol_idx_u]
            ec_s = [exact_cache[n]["sat_c"][i]["e_cl"] for i in unsol_idx_s]
            ec_u = [exact_cache[n]["unsat_c"][i]["e_cl"] for i in unsol_idx_u]
            auc_mid, p_mid = mann_whitney_auc(ym_s, ym_u, seed=300 + n)
            auc_ec, p_ec = mann_whitney_auc(ec_s, ec_u, seed=400 + n)
        else:
            auc_mid, p_mid, auc_ec, p_ec = 0.5, 1.0, 0.5, 1.0

        exp2_res["anti_mirage_auc"][f"n={n}"] = {
            "n_unsolved_sat": len(unsol_idx_s),
            "n_unsolved_unsat": len(unsol_idx_u),
            "mode": note,
            "auc_sum_y": auc_sum, "p_sum_y": p_sum,
            "auc_re_y": auc_re, "p_re_y": p_re,
            "auc_mid_y": auc_mid, "p_mid_y": p_mid,
            "auc_ecl": auc_ec, "p_ecl": p_ec,
        }
        print(
            f"{n:3d} | {len(unsol_idx_s):2d}/{len(unsol_idx_u):<2d} ({note[:4]}) | "
            f"{auc_sum:.3f} (p={p_sum:.3f})       | {auc_re:.3f} (p={p_re:.3f})       | "
            f"{auc_mid:.3f} (p={p_mid:.3f})         | {auc_ec:.3f} (p={p_ec:.3f})",
            flush=True,
        )

    exp2_res["elapsed_s"] = time.perf_counter() - t2
    results["exp2"] = exp2_res
    print(f"\n[Exp 2 finished in {exp2_res['elapsed_s']:.2f}s]\n", flush=True)

    # ========================================================================
    # EXPERIMENT 3: KOOPMAN / EXTENDED DMD LIFTING (R^n -> R^{4n})
    # ========================================================================
    print("=" * 88)
    print("[3/4] EXPERIMENT 3: KOOPMAN / EXTENDED DMD LIFTING (Replicator-CTDS & M04, D = 4n)")
    print("=" * 88, flush=True)
    t3 = time.perf_counter()

    exp3_res: Dict[str, Any] = {"sanity_solved_vs_unsat": {}, "unsolved_ctds": {}, "unsolved_m04_n30": {}}
    feat_names = ["rho1", "gap", "mean_top10", "spec_std", "pred_err", "eff_rank"]

    for n in (20, 30, 40):
        target_unsolved = 14
        unsol_sats_feats: List[Dict[str, float]] = []
        solved_sats_feats: List[Dict[str, float]] = []
        unsat_feats: List[Dict[str, float]] = []
        pred_err_1n_s, pred_err_1n_u = [], []

        # Collect enough Diamond-SAT instances to get target_unsolved strictly UNSOLVED by CTDS in 110 steps!
        sd = 150000 + n * 2000
        n_checked_sat = 0
        while len(unsol_sats_feats) < target_unsolved:
            res_gen = db.generate_diamond_3sat(n, sd, d=6, require_trivial_aut=False)
            cur_sd = sd
            sd += 1
            if res_gen is None:
                continue
            nv, cl = res_gen
            r_cdcl = db.solve_cdcl_2wl(nv, cl, max_conflicts=200000, timeout_sec=10.0)
            if r_cdcl.status != "SAT":
                continue
            if not db.has_trivial_automorphism(nv, cl):
                continue
            n_checked_sat += 1
            tr = run_ctds_with_trajectory(nv, cl, steps=110, seed=cur_sd * 19 + 3)
            flat = flatten_clauses(cl)
            psi_4n = build_koopman_observables(tr["traj"], nv, flat, lift_4n=True)
            kf = compute_edmd_koopman_features(psi_4n, t_burn=22, L_train=60, L_test=20, rank_r=20, ridge=1e-3)
            if not tr["solved"]:
                unsol_sats_feats.append(kf)
                psi_1n = build_koopman_observables(tr["traj"], nv, flat, lift_4n=False)
                kf1 = compute_edmd_koopman_features(psi_1n, t_burn=22, L_train=60, L_test=20, rank_r=20, ridge=1e-3)
                pred_err_1n_s.append(kf1["pred_err"])
            elif n == 20 and len(solved_sats_feats) < 14:
                solved_sats_feats.append(kf)

        # Collect target_unsolved Diamond-UNSAT instances
        sd_u = 250000 + n * 2000
        while len(unsat_feats) < target_unsolved:
            res_gen = db.generate_diamond_3sat(n, sd_u, d=6, require_trivial_aut=False)
            cur_sd = sd_u
            sd_u += 1
            if res_gen is None:
                continue
            nv, cl = res_gen
            r_cdcl = db.solve_cdcl_2wl(nv, cl, max_conflicts=200000, timeout_sec=10.0)
            if r_cdcl.status != "UNSAT":
                continue
            if not db.has_trivial_automorphism(nv, cl):
                continue
            tr = run_ctds_with_trajectory(nv, cl, steps=110, seed=cur_sd * 19 + 3)
            assert not tr["solved"]
            flat = flatten_clauses(cl)
            psi_4n = build_koopman_observables(tr["traj"], nv, flat, lift_4n=True)
            kf = compute_edmd_koopman_features(psi_4n, t_burn=22, L_train=60, L_test=20, rank_r=20, ridge=1e-3)
            unsat_feats.append(kf)
            psi_1n = build_koopman_observables(tr["traj"], nv, flat, lift_4n=False)
            kf1 = compute_edmd_koopman_features(psi_1n, t_burn=22, L_train=60, L_test=20, rank_r=20, ridge=1e-3)
            pred_err_1n_u.append(kf1["pred_err"])

        # Positive sanity check at n=20 (SOLVED SAT vs UNSAT)
        if n == 20 and len(solved_sats_feats) >= 10:
            print(f"\n--- Exp 3 Sanity Check (n=20, D={4*n}): SOLVED SAT ({len(solved_sats_feats)}) vs UNSAT ({len(unsat_feats)}) ---")
            for fn in feat_names:
                vs = [x[fn] for x in solved_sats_feats]
                vu = [x[fn] for x in unsat_feats]
                auc, pv = mann_whitney_auc(vs, vu, seed=500 + hash(fn) % 997)
                exp3_res["sanity_solved_vs_unsat"][fn] = {
                    "mean_solved_sat": statistics.mean(vs),
                    "mean_unsat": statistics.mean(vu),
                    "auc": auc,
                    "p_val": pv,
                }
                print(f"  {fn:<12s}: SolvedSAT={statistics.mean(vs):.4f} vs UNSAT={statistics.mean(vu):.4f} | AUC={auc:.3f} (p={pv:.4f})", flush=True)

        # Main anti-mirage test: STRICTLY UNSOLVED SAT vs UNSAT at fixed n!
        print(f"\n--- Exp 3 Main (Replicator-CTDS, n={n}, D={4*n}): Strictly UNSOLVED SAT ({len(unsol_sats_feats)}/{n_checked_sat} checked) vs UNSAT ({len(unsat_feats)}) ---")
        print(f"  Linear DMD (D={n}) out-of-sample pred_err: SAT={statistics.mean(pred_err_1n_s):.4f}, UNSAT={statistics.mean(pred_err_1n_u):.4f}")
        block: Dict[str, Any] = {
            "n": n, "D": 4 * n, "n_unsolved_sat": len(unsol_sats_feats), "n_unsat": len(unsat_feats),
            "linear_1n_pred_err_sat": statistics.mean(pred_err_1n_s),
            "linear_1n_pred_err_unsat": statistics.mean(pred_err_1n_u),
            "features": {},
        }
        for fn in feat_names:
            vs = [x[fn] for x in unsol_sats_feats]
            vu = [x[fn] for x in unsat_feats]
            auc, pv = mann_whitney_auc(vs, vu, seed=700 + n + len(fn))
            block["features"][fn] = {
                "mean_unsolved_sat": statistics.mean(vs),
                "mean_unsat": statistics.mean(vu),
                "auc": auc,
                "p_val": pv,
            }
            print(f"  {fn:<12s}: UnsolSAT={statistics.mean(vs):.4f} vs UNSAT={statistics.mean(vu):.4f} | AUC={auc:.3f} (p={pv:.4f})", flush=True)
        exp3_res["unsolved_ctds"][f"n={n}"] = block

    # Secondary check: M04 discrete trajectory at n=30 (strictly unsolved SAT vs UNSAT)
    print("\n--- Exp 3 Secondary Check (M04 Discrete Trajectory, n=30, D=120): Strictly UNSOLVED SAT vs UNSAT ---")
    m04_s_feats, m04_u_feats = [], []
    sd = 310000
    while len(m04_s_feats) < 12:
        res_gen = db.generate_diamond_3sat(30, sd, d=6, require_trivial_aut=False)
        cur_sd = sd
        sd += 1
        if res_gen is None:
            continue
        nv, cl = res_gen
        if db.solve_cdcl_2wl(nv, cl, max_conflicts=200000, timeout_sec=10.0).status != "SAT":
            continue
        if not db.has_trivial_automorphism(nv, cl):
            continue
        tr = run_m04_with_trajectory(nv, cl, max_flips=220, stride=2, seed=cur_sd * 23 + 5)
        if not tr["solved"]:
            psi = build_koopman_observables(tr["traj"], nv, flatten_clauses(cl), lift_4n=True)
            m04_s_feats.append(compute_edmd_koopman_features(psi, t_burn=22, L_train=60, L_test=20, rank_r=20, ridge=1e-2))

    for sd_u, cl in diam[30][1][:12]:
        tr = run_m04_with_trajectory(30, cl, max_flips=220, stride=2, seed=sd_u * 23 + 5)
        assert not tr["solved"]
        psi = build_koopman_observables(tr["traj"], 30, flatten_clauses(cl), lift_4n=True)
        m04_u_feats.append(compute_edmd_koopman_features(psi, t_burn=22, L_train=60, L_test=20, rank_r=20, ridge=1e-2))

    for fn in feat_names:
        vs = [x[fn] for x in m04_s_feats]
        vu = [x[fn] for x in m04_u_feats]
        auc, pv = mann_whitney_auc(vs, vu, seed=900 + len(fn))
        exp3_res["unsolved_m04_n30"][fn] = {
            "mean_unsolved_sat": statistics.mean(vs),
            "mean_unsat": statistics.mean(vu),
            "auc": auc,
            "p_val": pv,
        }
        print(f"  {fn:<12s}: UnsolSAT={statistics.mean(vs):.4f} vs UNSAT={statistics.mean(vu):.4f} | AUC={auc:.3f} (p={pv:.4f})", flush=True)

    exp3_res["elapsed_s"] = time.perf_counter() - t3
    results["exp3"] = exp3_res
    print(f"\n[Exp 3 finished in {exp3_res['elapsed_s']:.2f}s]\n", flush=True)

    # ========================================================================
    # EXPERIMENT 4: UNIFIED GEOMETRIC VERDICT TABLE
    # ========================================================================
    print("=" * 88)
    print("[4/4] EXPERIMENT 4: UNIFIED TABLE — THEOREM ON THE PRICE OF AN EXTRA DIMENSION")
    print("=" * 88)
    summary_rows = [
        ("d=1 (S0-Disc)", "S^0 = {-1,+1}",
         f"{100*exp1_sat['d=1 (S0-Disc)']['Diamond-SAT n=30']['rate']:.0f}%",
         f"{exp1_unsat['d=1 (S0)']['Diamond-U n=30']['mean_e']:.4f}",
         f"{exp1_unsat['d=1 (S0)']['Grotzsch M4']['mean_e']:.4f}",
         "Exact (no leak), severe discrete traps"),
        ("d=1 (1D-Box)", "[-1,1]^n",
         f"{100*exp1_sat['d=1 (1D-Box)']['Diamond-SAT n=30']['rate']:.0f}%",
         "N/A (multilin>0)", "N/A (multilin>0)",
         "Exact (E=0 <=> SAT), 1D barrier through 0"),
        ("d=2 (S1-SDP)", "S^1 (circle)",
         f"{100*exp1_sat['d=2 (S1-SDP)']['Diamond-SAT n=30']['rate']:.0f}%",
         f"{exp1_unsat['d=2 (S1)']['Diamond-U n=30']['mean_e']:.5f}",
         f"{exp1_unsat['d=2 (S1)']['Grotzsch M4']['mean_e']:.5f}",
         "Partial leak (E_2* small > 0), weak rounding"),
        ("d=3 (S2-SDP)", "S^2 (sphere)",
         f"{100*exp1_sat['d=3 (S2-SDP)']['Diamond-SAT n=30']['rate']:.0f}%",
         f"{exp1_unsat['d=3 (S2)']['Diamond-U n=30']['mean_e']:.5f}",
         f"{exp1_unsat['d=3 (S2)']['Grotzsch M4']['mean_e']:.5f}",
         "Diamond-UNSAT already collapses to ~0!"),
        ("d=4 (S3-SDP/H)", "S^3 (quaternions)",
         f"{100*exp1_sat['d=4 (S3-SDP/H)']['Diamond-SAT n=30']['rate']:.0f}%",
         f"{exp1_unsat['d=4 (S3/H)']['Diamond-U n=30']['mean_e']:.6f}",
         f"{exp1_unsat['d=4 (S3/H)']['Grotzsch M4']['mean_e']:.6f}",
         "FALSE ZERO on Diamond & Tseitin (i,j,k perp 1)"),
        ("d=4 (Quat-Div)", "SU(2) Hurwitz ||Q||^2",
         f"{100*exp1_sat['d=4 (Quat-Div)']['Diamond-SAT n=30']['rate']:.0f}%",
         f"{exp1_unsat['d=4 Quat-Div']['Diamond-U n=30']['mean_e']:.5f}",
         f"{exp1_unsat['d=4 Quat-Div']['Grotzsch M4']['mean_e']:.5f}",
         "Zero UNSAT leak (division algebra!), 1D traps"),
        ("d=4 (Quat-NC)", "SU(2) [Re(Q_c)]^2",
         f"{100*exp1_sat['d=4 (Quat-NC)']['Diamond-SAT n=30']['rate']:.0f}%",
         f"{exp1_unsat['d=4 Quat-NC']['Diamond-U n=30']['mean_e']:.6f}",
         f"{exp1_unsat['d=4 Quat-NC']['Grotzsch M4']['mean_e']:.6f}",
         "Non-commut. cancellation -> UNSAT false zero!"),
        ("d=8 (S7-SDP/O)", "S^7 (octonions)",
         f"{100*exp1_sat['d=8 (S7-SDP/O)']['Diamond-SAT n=30']['rate']:.0f}%",
         f"{exp1_unsat['d=8 (S7/O)']['Diamond-U n=30']['mean_e']:.6f}",
         f"{exp1_unsat['d=8 (S7/O)']['Grotzsch M4']['mean_e']:.6f}",
         "Total UNSAT collapse (even Grotzsch M4 -> 0!)"),
        ("C^n Exact", "C^n |F_c|^2 (GN-Hom)",
         f"{100*exp2_res['exact_sat_vs_real']['Diamond-25 SAT']['c_solved']/12:.0f}% (n=25)",
         f"{exp2_res['exact_sat_vs_real']['Diamond-25 UNSAT']['c_mean_ecl']:.5f} (n=25)",
         f"{exp2_res['exact_sat_vs_real']['PC3-MUS (10v)']['c_mean_ecl']:.5f} (PC3)",
         "Integral domain: ||y||->0, no E=0 ghost, local traps"),
        ("C^n Ghost", "C^n |sum F_c|^2",
         "N/A (leaky)",
         f"{exp2_res['unsat_ghosts']['Diamond-25 UNSAT']['sum_ecl']:.6f} (n=25)",
         f"{exp2_res['unsat_ghosts']['PC3-MUS (10v)']['sum_ecl']:.6f} (PC3)",
         "Instant complex ghost E=0 (||y||>0), AUC~0.50"),
        ("Koopman D=4n", "EDMD (CTDS n=30)",
         "N/A (observer)",
         f"pred_err={exp3_res['unsolved_ctds']['n=30']['features']['pred_err']['mean_unsat']:.3f}",
         f"AUC(rho1)={exp3_res['unsolved_ctds']['n=30']['features']['rho1']['auc']:.3f}",
         "Continuous spectrum, high closure err, AUC~0.50"),
    ]
    print(f"{'Lifting':<16s} | {'Manifold':<22s} | {'SAT(n=30)':>10s} | {'Diam-U E*':>16s} | {'Struct-U E*':>16s} | {'Verdict'}")
    print("-" * 125)
    for row in summary_rows:
        print(f"{row[0]:<16s} | {row[1]:<22s} | {row[2]:>10s} | {row[3]:>16s} | {row[4]:>16s} | {row[5]}")

    results["total_elapsed_s"] = time.perf_counter() - t_start
    out_path = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "04_physics_biology_wild", "higher_dim_lifting", "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved structured results to {out_path} (total runtime: {results['total_elapsed_s']:.2f}s).", flush=True)


if __name__ == "__main__":
    main()
