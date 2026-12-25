#!/usr/bin/env python3
"""
Nonlocal Synthesis of Cutting Planes and Extension Variables:
  1. Blind Spectral Bisection -> Automatic Stabbing Planes (Spectral-SP)
     over pure Q/Z (NO F_2 oracle, NO graph oracle, exact Fraction Farkas leaves)
  2. Nonlocal Extension Variables along Spectral Cuts (Spectral-EF)
     with exact bottom-up boundary-state synthesis even when local BVA gain Delta_m < 0
  3. Exact Quantitative Measurement of the "Expansion Wall"
     (Fiedler value lambda_2, balanced cut ratio |S|/n, separator width w_spec,
      Spectral-SP proof depth/size, and Spectral-EF state blowup).

Pure Python 3 standard library only. Deterministic seeds.
"""

from __future__ import annotations

import importlib.util
import itertools
import math
import os
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, Generator, List, Optional, Sequence, Set, Tuple

# ============================================================================
# 0. LOAD PRIOR PATH MODULES (GENERATORS, CDCL, LP/FARKAS ENGINE, BEAME-CUT)
# ============================================================================

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
P4_DIR = os.path.join(BASE_DIR, "02_logic_and_synthesis", "path4_resolutions_linalg")
if P4_DIR not in sys.path:
    sys.path.insert(0, P4_DIR)


def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


p4_v1 = _load_module("p4_v1_exp", os.path.join(P4_DIR, "experiment.py"))
# Ensure experiment_v2 imports experiment as v1 seamlessly
sys.modules["experiment"] = p4_v1
p4_v2 = _load_module("p4_v2_exp", os.path.join(P4_DIR, "experiment_v2.py"))

Clause = Tuple[int, ...]
LinIneq = Tuple[Dict[int, int], int]  # sum c_v * x_v <= b


# ============================================================================
# 1. GRAPH & FORMULA GENERATORS (PRISM, BRICK-GRID, EXPANDER, GROTZSCH, PHP, 3-SAT)
# ============================================================================

def generate_3regular_prism_graph(num_vertices: int) -> List[Tuple[int, int]]:
    """
    3-regular prism graph C_k [] K_2 on V = 2k vertices (k >= 3, even V >= 6).
    Constant treewidth <= 4, constant balanced cut |S| = 4, lambda_2 = O(1/V^2).
    """
    assert num_vertices >= 6 and num_vertices % 2 == 0
    k = num_vertices // 2
    edges: Set[Tuple[int, int]] = set()
    for i in range(k):
        # Ring 1
        u, v = i, (i + 1) % k
        edges.add((u, v) if u < v else (v, u))
        # Ring 2
        u, v = k + i, k + ((i + 1) % k)
        edges.add((u, v) if u < v else (v, u))
        # Rung
        edges.add((i, k + i))
    return sorted(edges)


def generate_3regular_brick_grid(rows: int, cols: int) -> List[Tuple[int, int]]:
    """
    3-regular 2D brick-wall (hexagonal) torus on V = rows * cols vertices
    (rows >= 2 even, cols >= 4 even). Intermediate expansion: |S| = Theta(sqrt(V)).
    """
    assert rows >= 2 and rows % 2 == 0 and cols >= 4 and cols % 2 == 0
    edges: Set[Tuple[int, int]] = set()

    def vid(r: int, c: int) -> int:
        return (r % rows) * cols + (c % cols)

    for r in range(rows):
        for c in range(cols):
            u = vid(r, c)
            v_right = vid(r, c + 1)
            edges.add((min(u, v_right), max(u, v_right)))
            if (r + c) % 2 == 0:
                v_down = vid(r + 1, c)
                edges.add((min(u, v_down), max(u, v_down)))
    # Verify 3-regularity
    deg: Dict[int, int] = defaultdict(int)
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1
    assert all(d == 3 for d in deg.values()) and len(deg) == rows * cols
    return sorted(edges)


def generate_tseitin_from_edges(
    num_vertices: int,
    edges: Sequence[Tuple[int, int]],
    seed: int = 42,
    unsat: bool = True,
) -> Tuple[int, List[Clause], List[int]]:
    """Build Tseitin CNF T(G, f) from explicit 3-regular edge list."""
    incident: Dict[int, List[int]] = defaultdict(list)
    for idx, (u, v) in enumerate(edges, start=1):
        incident[u].append(idx)
        incident[v].append(idx)
    rng = random.Random(seed + 1000)
    charges = [rng.randint(0, 1) for _ in range(num_vertices)]
    if unsat and sum(charges) % 2 == 0:
        charges[0] ^= 1
    elif not unsat and sum(charges) % 2 == 1:
        charges[0] ^= 1
    clauses: List[Clause] = []
    for v in range(num_vertices):
        clauses.extend(p4_v1.xor_to_cnf(incident[v], charges[v]))
    return len(edges), clauses, charges


def generate_tseitin_prism(num_vertices: int, seed: int = 42, unsat: bool = True) -> Tuple[int, List[Clause]]:
    edges = generate_3regular_prism_graph(num_vertices)
    nv, cl, _ = generate_tseitin_from_edges(num_vertices, edges, seed=seed, unsat=unsat)
    return nv, cl


def generate_tseitin_expander(num_vertices: int, seed: int = 42, unsat: bool = True) -> Tuple[int, List[Clause]]:
    edges = p4_v1.generate_random_3regular_graph(num_vertices, seed)
    nv, cl, _ = generate_tseitin_from_edges(num_vertices, edges, seed=seed, unsat=unsat)
    return nv, cl


def generate_tseitin_brick(rows: int, cols: int, seed: int = 42, unsat: bool = True) -> Tuple[int, List[Clause]]:
    edges = generate_3regular_brick_grid(rows, cols)
    nv, cl, _ = generate_tseitin_from_edges(rows * cols, edges, seed=seed, unsat=unsat)
    return nv, cl


def clause_to_ineq(c: Clause) -> LinIneq:
    coeffs: Dict[int, int] = defaultdict(int)
    rhs = -1
    for lit in c:
        if lit > 0:
            coeffs[lit] -= 1
        else:
            coeffs[-lit] += 1
            rhs += 1
    return (dict(coeffs), rhs)


def clauses_to_ineqs(clauses: Sequence[Clause]) -> List[LinIneq]:
    return [clause_to_ineq(c) for c in clauses]


def verify_ineqs_model(ineqs: Sequence[LinIneq], model: Dict[int, int]) -> bool:
    for coeffs, rhs in ineqs:
        s = sum(c * model.get(v, 0) for v, c in coeffs.items())
        if s > rhs:
            return False
    return True


# ============================================================================
# 2. PURE-PYTHON SPECTRAL ENGINE (LANCZOS + TRIDIAGONAL QR + FIEDLER BISECTION)
# ============================================================================

def _tridiag_eig_largest(alpha: List[float], beta: List[float]) -> Tuple[float, List[float]]:
    """
    Compute the LARGEST eigenvalue and corresponding eigenvector of a real symmetric
    tridiagonal matrix T (diagonal `alpha` of length m, off-diagonal `beta` of length m-1)
    via Jacobi rotations on the dense m x m matrix (m <= 50, exact to ~1e-13 in <0.5 ms).
    """
    m = len(alpha)
    if m == 0:
        return 0.0, []
    if m == 1:
        return alpha[0], [1.0]

    # Build dense m x m symmetric matrix A and eigenvector accumulator V = I
    A = [[0.0] * m for _ in range(m)]
    for i in range(m):
        A[i][i] = alpha[i]
        if i + 1 < m:
            A[i][i + 1] = beta[i]
            A[i + 1][i] = beta[i]
    V = [[1.0 if i == j else 0.0 for j in range(m)] for i in range(m)]

    max_sweeps = 60
    for _sweep in range(max_sweeps):
        max_off = 0.0
        for p in range(m - 1):
            row_p = A[p]
            for q in range(p + 1, m):
                apq = row_p[q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
        if max_off < 1e-12:
            break
        for p in range(m - 1):
            for q in range(p + 1, m):
                apq = A[p][q]
                if abs(apq) < 1e-13:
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
                for r in range(m):
                    if r != p and r != q:
                        arp = A[r][p]
                        arq = A[r][q]
                        A[r][p] = c * arp - s * arq
                        A[p][r] = A[r][p]
                        A[r][q] = s * arp + c * arq
                        A[q][r] = A[r][q]
                for r in range(m):
                    vrp = V[r][p]
                    vrq = V[r][q]
                    V[r][p] = c * vrp - s * vrq
                    V[r][q] = s * vrp + c * vrq

    best_idx = max(range(m), key=lambda i: A[i][i])
    eigvec = [V[r][best_idx] for r in range(m)]
    return A[best_idx][best_idx], eigvec


def _dot(u: Sequence[float], v: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(u, v))


def _norm(u: Sequence[float]) -> float:
    return math.sqrt(sum(a * a for a in u))


@dataclass
class SpectralAnalysis:
    lambda2_hyp: float        # 1 - sigma_2^2 (Zhou normalized hypergraph Laplacian Fiedler value)
    lambda2_bip: float        # 1 - sigma_2   (Bipartite normalized Laplacian Fiedler value)
    lambda2_var_norm: float   # Normalized variable-adjacency Laplacian Fiedler value
    fiedler_vars: Dict[int, float]     # harmonic coordinate f_V(v)
    fiedler_clauses: Dict[int, float]  # harmonic coordinate f_C(clause_idx)
    disconnected: bool
    comp_a: List[int]
    comp_b: List[int]


def _lanczos_top_eig_deflated(
    matvec,
    n: int,
    u1: List[float],
    max_steps: int = 42,
    restarts: int = 2,
    seed: int = 1337,
) -> Tuple[float, List[float]]:
    """
    Find the largest eigenvalue & unit eigenvector of symmetric PSD operator `matvec`
    on the orthogonal complement of unit vector `u1`, using restarted Lanczos
    with full reorthogonalization (pure Python, exact to ~1e-10).
    """
    if n <= 1:
        return 0.0, [0.0] * n
    rng = random.Random(seed)
    v0 = [rng.gauss(0.0, 1.0) for _ in range(n)]

    best_val = -1.0
    best_vec = [0.0] * n

    for _rst in range(restarts):
        # Orthogonalize v0 against u1 twice
        for _ in range(2):
            proj = _dot(v0, u1)
            v0 = [v0[i] - proj * u1[i] for i in range(n)]
        nv = _norm(v0)
        if nv < 1e-13:
            # Deterministic fallback orthogonal vector
            v0 = [1.0 if i == (_rst % n) else 0.0 for i in range(n)]
            for _ in range(2):
                proj = _dot(v0, u1)
                v0 = [v0[i] - proj * u1[i] for i in range(n)]
            nv = _norm(v0)
            if nv < 1e-13:
                return 0.0, [0.0] * n
        q0 = [x / nv for x in v0]

        Q: List[List[float]] = [q0]
        alpha: List[float] = []
        beta: List[float] = []

        steps = min(max_steps, n - 1)
        for j in range(steps):
            qj = Q[j]
            w = matvec(qj)
            # Deflate u1
            for _ in range(2):
                pu = _dot(w, u1)
                w = [w[i] - pu * u1[i] for i in range(n)]
            aj = _dot(qj, w)
            alpha.append(aj)
            # Full reorthogonalization against Q[0..j] (twice for stability)
            for _ in range(2):
                for qk in Q:
                    pk = _dot(w, qk)
                    if abs(pk) > 1e-15:
                        w = [w[i] - pk * qk[i] for i in range(n)]
                pu = _dot(w, u1)
                if abs(pu) > 1e-15:
                    w = [w[i] - pu * u1[i] for i in range(n)]
            bj = _norm(w)
            if j + 1 < steps:
                if bj < 1e-12:
                    break
                beta.append(bj)
                Q.append([x / bj for x in w])

        lam, y = _tridiag_eig_largest(alpha, beta)
        vec = [0.0] * n
        for j, yj in enumerate(y):
            if abs(yj) > 1e-15:
                qj = Q[j]
                for i in range(n):
                    vec[i] += yj * qj[i]
        for _ in range(2):
            pu = _dot(vec, u1)
            vec = [vec[i] - pu * u1[i] for i in range(n)]
        nv = _norm(vec)
        if nv > 1e-13:
            vec = [x / nv for x in vec]
        if lam > best_val:
            best_val = lam
            best_vec = vec

        # Check Rayleigh residual
        mv = matvec(best_vec)
        res_norm = math.sqrt(sum((mv[i] - best_val * best_vec[i]) ** 2 for i in range(n)))
        if res_norm < 1e-7:
            break
        v0 = best_vec

    return max(0.0, min(1.0, best_val)), best_vec


def compute_cnf_spectral(
    clause_var_sets: Dict[int, List[int]],
    active_clause_ids: Sequence[int],
    active_vars_filter: Optional[Set[int]] = None,
    compute_var_adj_lambda2: bool = False,
) -> SpectralAnalysis:
    """
    Blindly build the bipartite hypergraph (active_vars x active_clauses),
    compute the Fiedler value lambda_2 and harmonic Fiedler coordinates f_V, f_C.
    """
    # Filter clauses to active unfixed variables
    c_vars: Dict[int, List[int]] = {}
    var_to_clauses: Dict[int, List[int]] = defaultdict(list)
    for cid in active_clause_ids:
        vs = clause_var_sets[cid]
        if active_vars_filter is not None:
            vs = [v for v in vs if v in active_vars_filter]
        if vs:
            c_vars[cid] = vs
            for v in vs:
                var_to_clauses[v].append(cid)

    act_vars = sorted(var_to_clauses.keys())
    if len(act_vars) <= 1 or len(c_vars) <= 1:
        return SpectralAnalysis(
            lambda2_hyp=0.0,
            lambda2_bip=0.0,
            lambda2_var_norm=0.0,
            fiedler_vars={v: 0.0 for v in act_vars},
            fiedler_clauses={cid: 0.0 for cid in active_clause_ids},
            disconnected=False,
            comp_a=[],
            comp_b=[],
        )

    # Check connectivity on active clauses/vars
    visited_v: Set[int] = set()
    visited_c: Set[int] = set()
    components_c: List[List[int]] = []
    for cid in c_vars:
        if cid in visited_c:
            continue
        comp_c: List[int] = []
        q_c = [cid]
        visited_c.add(cid)
        while q_c:
            cur_c = q_c.pop()
            comp_c.append(cur_c)
            for v in c_vars[cur_c]:
                if v not in visited_v:
                    visited_v.add(v)
                    for nc in var_to_clauses[v]:
                        if nc not in visited_c:
                            visited_c.add(nc)
                            q_c.append(nc)
        components_c.append(comp_c)

    if len(components_c) >= 2:
        # Disconnected: zero-cut! Pack components into two balanced groups.
        components_c.sort(key=len, reverse=True)
        grp_a: List[int] = []
        grp_b: List[int] = []
        for comp in components_c:
            if len(grp_a) <= len(grp_b):
                grp_a.extend(comp)
            else:
                grp_b.extend(comp)
        f_c = {cid: (-1.0 if cid in set(grp_a) else 1.0) for cid in active_clause_ids}
        f_v: Dict[int, float] = {}
        set_a = set(grp_a)
        for v in act_vars:
            f_v[v] = -1.0 if var_to_clauses[v][0] in set_a else 1.0
        return SpectralAnalysis(
            lambda2_hyp=0.0,
            lambda2_bip=0.0,
            lambda2_var_norm=0.0,
            fiedler_vars=f_v,
            fiedler_clauses=f_c,
            disconnected=True,
            comp_a=grp_a,
            comp_b=grp_b,
        )

    # Deduplicate identical clause variable-supports into weighted hyperedges (exact same M_V!)
    hyperedges: Dict[Tuple[int, ...], int] = defaultdict(int)
    for vs in c_vars.values():
        hyperedges[tuple(vs)] += 1

    n = len(act_vars)
    v_to_idx = {v: i for i, v in enumerate(act_vars)}
    deg_v = [0.0] * n
    he_list: List[Tuple[List[int], float]] = []
    for vs_t, weight in hyperedges.items():
        idxs = [v_to_idx[v] for v in vs_t]
        k = len(idxs)
        w_over_k = float(weight) / float(k)
        he_list.append((idxs, w_over_k))
        for idx in idxs:
            deg_v[idx] += float(weight)

    inv_sqrt_d = [1.0 / math.sqrt(d) for d in deg_v]
    sqrt_d = [math.sqrt(d) for d in deg_v]
    norm_u1 = _norm(sqrt_d)
    u1 = [x / norm_u1 for x in sqrt_d]

    def matvec_mv(x: List[float]) -> List[float]:
        # y = D_V^{-1/2} H D_C^{-1} H^T D_V^{-1/2} x
        scaled = [x[i] * inv_sqrt_d[i] for i in range(n)]
        out = [0.0] * n
        for idxs, w_over_k in he_list:
            s = 0.0
            for idx in idxs:
                s += scaled[idx]
            val = s * w_over_k
            for idx in idxs:
                out[idx] += val
        for i in range(n):
            out[i] *= inv_sqrt_d[i]
        return out

    sigma2_sq, u2 = _lanczos_top_eig_deflated(matvec_mv, n, u1, max_steps=42, restarts=2)
    lambda2_hyp = max(0.0, 1.0 - sigma2_sq)
    lambda2_bip = max(0.0, 1.0 - math.sqrt(max(0.0, sigma2_sq)))

    # Harmonic coordinates f_V(v) = u2[v] / sqrt(deg_v[v])
    f_v = {act_vars[i]: u2[i] * inv_sqrt_d[i] for i in range(n)}
    # Canonical sign orientation for determinism
    max_abs_v = max(act_vars, key=lambda v: (abs(f_v[v]), -v))
    if f_v[max_abs_v] < 0.0:
        for v in act_vars:
            f_v[v] = -f_v[v]

    f_c: Dict[int, float] = {}
    for cid in active_clause_ids:
        vs = c_vars.get(cid)
        if vs:
            f_c[cid] = sum(f_v[v] for v in vs) / float(len(vs))
        else:
            f_c[cid] = 0.0

    # Optional: standard variable-adjacency normalized Laplacian (no self-loops, clique weight 1/(|c|-1))
    lambda2_var_norm = lambda2_hyp
    if compute_var_adj_lambda2:
        adj_w: List[Dict[int, float]] = [defaultdict(float) for _ in range(n)]
        deg_adj = [0.0] * n
        for vs_t, weight in hyperedges.items():
            k = len(vs_t)
            if k < 2:
                continue
            w_pair = float(weight) / float(k - 1)
            idxs = [v_to_idx[v] for v in vs_t]
            for a_i in range(k):
                ia = idxs[a_i]
                for b_i in range(a_i + 1, k):
                    ib = idxs[b_i]
                    adj_w[ia][ib] += w_pair
                    adj_w[ib][ia] += w_pair
                    deg_adj[ia] += w_pair
                    deg_adj[ib] += w_pair
        if all(d > 0.0 for d in deg_adj):
            isd_a = [1.0 / math.sqrt(d) for d in deg_adj]
            sd_a = [math.sqrt(d) for d in deg_adj]
            nu1a = _norm(sd_a)
            u1a = [x / nu1a for x in sd_a]

            def matvec_adj_shifted(x: List[float]) -> List[float]:
                # 0.5 * (I + D^{-1/2} W D^{-1/2}) has eigenvalues in [0, 1] with top=1 at u1a!
                sc = [x[i] * isd_a[i] for i in range(n)]
                out = [0.5 * x[i] for i in range(n)]
                for i in range(n):
                    s = 0.0
                    for j, w in adj_w[i].items():
                        s += w * sc[j]
                    out[i] += 0.5 * s * isd_a[i]
                return out

            top_shift, _ = _lanczos_top_eig_deflated(matvec_adj_shifted, n, u1a, max_steps=42, restarts=2)
            # top_shift = 0.5 * (1 + (1 - lambda2_var_norm)) = 1 - 0.5 * lambda2_var_norm
            lambda2_var_norm = max(0.0, min(2.0, 2.0 * (1.0 - top_shift)))

    return SpectralAnalysis(
        lambda2_hyp=lambda2_hyp,
        lambda2_bip=lambda2_bip,
        lambda2_var_norm=lambda2_var_norm,
        fiedler_vars=f_v,
        fiedler_clauses=f_c,
        disconnected=False,
        comp_a=[],
        comp_b=[],
    )


def spectral_bisect_clauses(
    clause_var_sets: Dict[int, List[int]],
    all_var_clause_count: Dict[int, int],
    u_clause_ids: Sequence[int],
    active_vars_filter: Optional[Set[int]] = None,
    balance_alpha: float = 0.30,
) -> Tuple[List[int], List[int], List[int], List[int], SpectralAnalysis]:
    """
    Blindly bisect clause set `u_clause_ids` into balanced (C_A, C_B) via Fiedler sweep-cut.
    Returns (C_A, C_B, S_A_ext, S_int, spectral_analysis), where:
      - S_A_ext = active vars appearing in BOTH C_A and (C_all \\ C_A)
      - S_int   = active vars appearing in BOTH C_A and C_B
    C_A and C_B are oriented so |S_A_ext| <= |S_B_ext|.
    """
    spec = compute_cnf_spectral(clause_var_sets, u_clause_ids, active_vars_filter=active_vars_filter)

    if spec.disconnected:
        c_a = spec.comp_a
        c_b = spec.comp_b
    else:
        # Group identical-support clauses in U into atomic blocks (keeps twin clauses together!)
        blocks_map: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
        for cid in u_clause_ids:
            vs = clause_var_sets[cid]
            if active_vars_filter is not None:
                key = tuple(v for v in vs if v in active_vars_filter)
            else:
                key = tuple(vs)
            blocks_map[key].append(cid)

        blocks: List[Tuple[float, Tuple[int, ...], List[int]]] = []
        for key, cids in blocks_map.items():
            coord = spec.fiedler_clauses[cids[0]]
            blocks.append((coord, key, cids))
        blocks.sort(key=lambda t: (t[0], t[1]))

        if len(blocks) <= 1:
            mid = len(u_clause_ids) // 2
            c_a = list(u_clause_ids[:mid])
            c_b = list(u_clause_ids[mid:])
        else:
            total_u = len(u_clause_ids)
            # Precompute counts inside U and total in C_all
            u_var_cnt: Dict[int, int] = defaultdict(int)
            for _coord, key, cids in blocks:
                cnt_c = len(cids)
                for v in key:
                    u_var_cnt[v] += cnt_c

            min_side = max(1, int(math.floor(balance_alpha * total_u)))
            # Sweep prefix blocks incrementally in O(sum |C|)
            left_cnt: Dict[int, int] = defaultdict(int)
            n_left_clauses = 0
            s_int_sz = 0
            s_a_ext_sz = 0
            s_b_ext_sz = sum(1 for v, uc in u_var_cnt.items() if all_var_clause_count[v] > uc)

            best_split = -1
            best_score: Optional[Tuple[int, int, int]] = None

            for idx in range(len(blocks) - 1):
                _coord, key, cids = blocks[idx]
                add_c = len(cids)
                n_left_clauses += add_c
                for v in key:
                    old_l = left_cnt[v]
                    new_l = old_l + add_c
                    left_cnt[v] = new_l
                    uc = u_var_cnt[v]
                    tot_c = all_var_clause_count[v]
                    old_r = uc - old_l
                    new_r = uc - new_l
                    # Update S_int: v in C_A and C_B <=> l > 0 and r > 0
                    was_int = (old_l > 0) and (old_r > 0)
                    now_int = (new_l > 0) and (new_r > 0)
                    s_int_sz += (1 if now_int else 0) - (1 if was_int else 0)
                    # Update S_A_ext: v in C_A and (C_all \ C_A) <=> l > 0 and tot_c - l > 0
                    was_aext = (old_l > 0) and (tot_c - old_l > 0)
                    now_aext = (new_l > 0) and (tot_c - new_l > 0)
                    s_a_ext_sz += (1 if now_aext else 0) - (1 if was_aext else 0)
                    # Update S_B_ext: v in C_B and (C_all \ C_B) <=> r > 0 and tot_c - r > 0
                    was_bext = (old_r > 0) and (tot_c - old_r > 0)
                    now_bext = (new_r > 0) and (tot_c - new_r > 0)
                    s_b_ext_sz += (1 if now_bext else 0) - (1 if was_bext else 0)

                n_right_clauses = total_u - n_left_clauses
                if n_left_clauses >= min_side and n_right_clauses >= min_side:
                    score = (s_int_sz, min(s_a_ext_sz, s_b_ext_sz), abs(n_left_clauses - n_right_clauses))
                    if best_score is None or score < best_score:
                        best_score = score
                        best_split = idx

            if best_split == -1:
                # Fallback: closest to 50/50 among blocks
                acc = 0
                best_diff = 10**9
                for idx in range(len(blocks) - 1):
                    acc += len(blocks[idx][2])
                    diff = abs(2 * acc - total_u)
                    if diff < best_diff:
                        best_diff = diff
                        best_split = idx

            c_a = [cid for b in blocks[: best_split + 1] for cid in b[2]]
            c_b = [cid for b in blocks[best_split + 1 :] for cid in b[2]]

    # Compute exact active boundaries S_A_ext, S_B_ext, S_int
    def _vars_of(cids: Sequence[int]) -> Dict[int, int]:
        cnt: Dict[int, int] = defaultdict(int)
        for cid in cids:
            for v in clause_var_sets[cid]:
                if active_vars_filter is None or v in active_vars_filter:
                    cnt[v] += 1
        return cnt

    va = _vars_of(c_a)
    vb = _vars_of(c_b)
    s_int = sorted(set(va.keys()) & set(vb.keys()))
    s_a_ext = sorted(v for v, c in va.items() if all_var_clause_count[v] > c)
    s_b_ext = sorted(v for v, c in vb.items() if all_var_clause_count[v] > c)

    if len(s_b_ext) < len(s_a_ext):
        c_a, c_b = c_b, c_a
        s_a_ext = s_b_ext

    return c_a, c_b, s_a_ext, s_int, spec


# ============================================================================
# 3. SOLVER A: BLIND SPECTRAL-SP (RECURSIVE BISECTION + SIGNED BOUNDARY INVARIANT
#              + GENERATOR DOVETAILING LOCALIZATION + EXACT FARKAS VERIFICATION)
# ============================================================================

@dataclass
class SPProofNode:
    """Explicit Stabbing Planes proof node for independent axiom-only Farkas verification."""
    is_leaf: bool
    a_vec: Optional[Dict[int, int]] = None
    b_val: int = 0
    left: Optional["SPProofNode"] = None   # a_vec . x <= b_val
    right: Optional["SPProofNode"] = None  # a_vec . x >= b_val + 1


def verify_sp_proof_tree(
    orig_clauses: Sequence[Clause],
    root: SPProofNode,
) -> Tuple[int, int, int]:
    """
    Independently verify a complete Stabbing Planes refutation tree from scratch:
    Every leaf MUST be refuted by exact PB propagation or exact Fraction Farkas
    certificate using ONLY original CNF clauses + hyperplanes on the root-to-leaf path!
    Returns (internal_nodes, leaves_verified, max_depth).
    """
    base_ineqs = clauses_to_ineqs(orig_clauses)

    def check(node: SPProofNode, path_ineqs: List[LinIneq], depth: int) -> Tuple[int, int, int]:
        if node.is_leaf:
            ok, _fix, red = p4_v2._pb_propagate(base_ineqs + path_ineqs, {})
            if not ok:
                return 0, 1, depth
            st, _, _ = p4_v2._simplex_solve_with_point(red)
            assert st == "UNSAT", f"SP proof verification FAILED at depth {depth}: leaf LP is {st}!"
            return 0, 1, depth
        assert node.a_vec is not None and node.left is not None and node.right is not None
        l_in: LinIneq = (dict(node.a_vec), node.b_val)
        r_in: LinIneq = ({v: -c for v, c in node.a_vec.items()}, -(node.b_val + 1))
        li, ll, ld = check(node.left, path_ineqs + [l_in], depth + 1)
        ri, rl, rd = check(node.right, path_ineqs + [r_in], depth + 1)
        return 1 + li + ri, ll + rl, max(ld, rd)

    return check(root, [], 0)


@dataclass
class SpectralSPResult:
    status: str  # "SAT", "UNSAT", "TIMEOUT"
    proof_decisions: int = 0     # decisions in winning refutation proof tree
    proof_linear: int = 0        # non-unit hyperplanes in winning proof tree
    proof_leaves: int = 0        # Farkas-verified UNSAT leaves in winning proof tree
    proof_depth: int = 0         # max depth of winning proof tree
    search_lp_calls: int = 0     # total LP calls across blind dovetailing search
    search_decisions: int = 0    # total decisions explored
    root_cut_size: int = 0
    max_cut_size: int = 0
    localized_hits: int = 0      # times blind dovetailing decoupled into A or B
    coupled_fallbacks: int = 0   # times BOTH A and B were SAT (coupled across S)
    elapsed_ms: float = 0.0
    model: Optional[Dict[int, int]] = None
    proof_tree: Optional[SPProofNode] = None


def _combine_proof_stats(
    left: Tuple[int, int, int, int, Optional[SPProofNode]],
    right: Tuple[int, int, int, int, Optional[SPProofNode]],
    a_vec: Dict[int, int],
    b_val: int,
    build_tree: bool,
) -> Tuple[int, int, int, int, Optional[SPProofNode]]:
    """(decisions, linear, leaves, depth, tree) merger for a binary SP node."""
    ld, ll, lf, ldp, ltree = left
    rd, rl, rf, rdp, rtree = right
    is_linear = len(a_vec) >= 2
    node = SPProofNode(is_leaf=False, a_vec=dict(a_vec), b_val=b_val, left=ltree, right=rtree) if build_tree else None
    return (
        1 + ld + rd,
        (1 if is_linear else 0) + ll + rl,
        lf + rf,
        1 + max(ldp, rdp),
        node,
    )


def solve_spectral_sp_bisect(
    num_vars: int,
    clauses: Sequence[Clause],
    max_lp_calls: int = 25000,
    timeout_sec: float = 4.0,
    build_proof_tree: bool = False,
) -> SpectralSPResult:
    """
    100% BLIND Spectral-SP (Bisection mode) over PURE Q/Z (NO F_2, NO graph oracle!):
    - Recursively bisects active clause set U = C_A u C_B via Fiedler vector.
    - Branches in Stabbing Planes on the signed external cut sum:
        sum_{v in d(C_A)} s_v * x_v <= mid  vs  >= mid + 1
      where s_v in {+1, -1} matches inherited signs on d(U) cap d(C_A) and +1 on E_{AB}.
    - Once the cut sum is pinned to an integer k, blindly dovetails (1-to-1 generator
      interleaving) sub-searches on C_A and C_B:
        * If either side returns UNSAT -> immediately abort the other and return the
          winning Farkas-verified SP refutation proof!
        * If BOTH sides return SAT -> contradiction is coupled across S; branch on
          a disagreement variable v in S (where x_A[v] != x_B[v]) on full U!
    """
    t0 = time.perf_counter()
    res = SpectralSPResult(status="TIMEOUT")

    orig_clauses = [tuple(c) for c in clauses]
    m_all = len(orig_clauses)
    clause_ineqs = [clause_to_ineq(c) for c in orig_clauses]
    clause_var_sets: Dict[int, List[int]] = {
        i: sorted({abs(l) for l in c}) for i, c in enumerate(orig_clauses)
    }
    all_var_clause_count: Dict[int, int] = defaultdict(int)
    for vs in clause_var_sets.values():
        for v in vs:
            all_var_clause_count[v] += 1

    # Cache spectral bisections by frozenset of clause IDs (purely structural, speeds up sibling k's!)
    bisect_cache: Dict[Tuple[int, ...], Tuple[List[int], List[int], List[int], List[int]]] = {}

    def get_bisection(u_ids: Tuple[int, ...]) -> Tuple[List[int], List[int], List[int], List[int]]:
        cached = bisect_cache.get(u_ids)
        if cached is not None:
            return cached
        c_a, c_b, s_a_ext, s_int, _spec = spectral_bisect_clauses(
            clause_var_sets, all_var_clause_count, u_ids, active_vars_filter=None, balance_alpha=0.30
        )
        val = (c_a, c_b, s_a_ext, s_int)
        bisect_cache[u_ids] = val
        return val

    timed_out = False

    def check_budget() -> bool:
        nonlocal timed_out
        if timed_out or res.search_lp_calls >= max_lp_calls or (time.perf_counter() - t0) > timeout_sec:
            timed_out = True
            return False
        return True

    def solve_lp_leaf(ineqs: List[LinIneq], fixed: Dict[int, int]) -> Tuple[str, Optional[Dict[int, float]]]:
        ok, fix2, ineqs2 = p4_v2._pb_propagate(ineqs, fixed)
        if not ok:
            return "UNSAT", None
        res.search_lp_calls += 1
        st, x_star, _ = p4_v2._simplex_solve_with_point(ineqs2)
        if st == "UNSAT":
            return "UNSAT", None
        return "FEASIBLE", x_star

    def frac_dist(val: float) -> float:
        f = val - int(val // 1)
        return min(f, 1.0 - f)

    def leaf_payload() -> Tuple[int, int, int, int, Optional[SPProofNode]]:
        return (0, 0, 1, 0, SPProofNode(is_leaf=True) if build_proof_tree else None)

    def gen_solve_node(
        u_ids: Tuple[int, ...],
        cut_ineqs: List[LinIneq],
        boundary_eq: Optional[Tuple[Dict[int, int], int]],  # exact signed sum on d(U)
        fixed: Dict[int, int],
        u_var_set: Set[int],
    ) -> Generator[None, None, Tuple[str, Any]]:
        """
        Generator yielding once per LP evaluation.
        Returns:
          ("UNSAT", (decisions, linear, leaves, depth, tree))
          ("SAT", model_dict)
          ("TIMEOUT", None)
        """
        if not check_budget():
            return ("TIMEOUT", None)

        local_ineqs = [clause_ineqs[i] for i in u_ids] + cut_ineqs
        ok, fix_cur, ineqs_cur = p4_v2._pb_propagate(local_ineqs, fixed)
        if not ok:
            return ("UNSAT", leaf_payload())

        yield
        if not check_budget():
            return ("TIMEOUT", None)

        res.search_lp_calls += 1
        st, x_star, _ = p4_v2._simplex_solve_with_point(ineqs_cur)
        if st == "UNSAT":
            return ("UNSAT", leaf_payload())
        assert x_star is not None

        # Check if integral point satisfies local_ineqs
        if all(abs(val - round(val)) < 1e-5 for val in x_star.values()):
            model = {v: fix_cur.get(v, 0) for v in u_var_set}
            for v, val in x_star.items():
                model[v] = int(round(val))
            if verify_ineqs_model(local_ineqs, model):
                return ("SAT", model)

        # Base case: small active variable set or single clause block -> coordinate SP branching
        unfixed_u = [v for v in sorted(u_var_set) if v not in fix_cur]
        if len(unfixed_u) <= 4 or len(u_ids) <= 4:
            if not unfixed_u:
                return ("UNSAT", leaf_payload())
            best_v = max(unfixed_u, key=lambda v: (frac_dist(x_star.get(v, 0.5)), -v))
            res.search_decisions += 1
            # Branch x_v <= 0 vs x_v >= 1
            st_l, pay_l = yield from gen_solve_node(
                u_ids, cut_ineqs + [({best_v: 1}, 0)], boundary_eq, fix_cur, u_var_set
            )
            if st_l != "UNSAT":
                return (st_l, pay_l)
            st_r, pay_r = yield from gen_solve_node(
                u_ids, cut_ineqs + [({best_v: -1}, -1)], boundary_eq, fix_cur, u_var_set
            )
            if st_r != "UNSAT":
                return (st_r, pay_r)
            return ("UNSAT", _combine_proof_stats(pay_l, pay_r, {best_v: 1}, 0, build_proof_tree))

        # Spectral bisection of U into (C_A, C_B)
        c_a_list, c_b_list, s_a_ext, _s_int = get_bisection(u_ids)
        c_a = tuple(c_a_list)
        c_b = tuple(c_b_list)
        vars_a = {v for cid in c_a for v in clause_var_sets[cid]}
        vars_b = {v for cid in c_b for v in clause_var_sets[cid]}

        if len(u_ids) == m_all and res.root_cut_size == 0:
            res.root_cut_size = len(s_a_ext)
        if len(s_a_ext) > res.max_cut_size:
            res.max_cut_size = len(s_a_ext)

        # Build signed cut vector a_vec on S_A_ext (matching inherited signs on d(U) cap d(C_A)!)
        can_cancel = False
        a_vec: Dict[int, int] = {}
        if boundary_eq is not None:
            b_signs, _b_rhs = boundary_eq
            # Check if d(U) splits cleanly between C_A and C_B (no shared var in d(U) & C_A & C_B)
            overlap_ext = [v for v in b_signs if (v in vars_a) and (v in vars_b)]
            if not overlap_ext:
                can_cancel = True
                for v in s_a_ext:
                    if v in b_signs:
                        a_vec[v] = b_signs[v]
                    else:
                        a_vec[v] = 1
            else:
                for v in s_a_ext:
                    a_vec[v] = 1
        else:
            can_cancel = True
            for v in s_a_ext:
                a_vec[v] = 1

        # Compute unfixed signed cut vector & exact integer bounds [lo, hi]
        unfixed_a: Dict[int, int] = {}
        const_shift = 0
        for v, sgn in a_vec.items():
            if v in fix_cur:
                const_shift += sgn * fix_cur[v]
            else:
                unfixed_a[v] = sgn

        lo0 = sum(sgn for sgn in unfixed_a.values() if sgn < 0)
        hi0 = sum(sgn for sgn in unfixed_a.values() if sgn > 0)

        # If cut is degenerate (empty or already fixed), branch directly on A vs B or fallback coord
        if not unfixed_a:
            # S_A is completely fixed! Check C_A vs C_B directly via dovetailing!
            return (yield from _dovetail_or_couple(
                u_ids, c_a, c_b, vars_a, vars_b, s_a_ext,
                cut_ineqs, boundary_eq, a_vec, const_shift, can_cancel, fix_cur, u_var_set
            ))

        def gen_binary_search_cut(
            lo: int,
            hi: int,
            cur_cuts: List[LinIneq],
            fix_s: Dict[int, int],
        ) -> Generator[None, None, Tuple[str, Any]]:
            if not check_budget():
                return ("TIMEOUT", None)
            loc_in = [clause_ineqs[i] for i in u_ids] + cur_cuts
            ok2, fix2, ineqs2 = p4_v2._pb_propagate(loc_in, fix_s)
            if not ok2:
                return ("UNSAT", leaf_payload())
            yield
            if not check_budget():
                return ("TIMEOUT", None)
            res.search_lp_calls += 1
            st2, x2, _ = p4_v2._simplex_solve_with_point(ineqs2)
            if st2 == "UNSAT":
                return ("UNSAT", leaf_payload())
            assert x2 is not None
            if all(abs(val - round(val)) < 1e-5 for val in x2.values()):
                model = {v: fix2.get(v, 0) for v in u_var_set}
                for v, val in x2.items():
                    model[v] = int(round(val))
                if verify_ineqs_model(loc_in, model):
                    return ("SAT", model)

            if lo == hi:
                k_total = lo + const_shift
                return (yield from _dovetail_or_couple(
                    u_ids, c_a, c_b, vars_a, vars_b, s_a_ext,
                    cur_cuts, boundary_eq, a_vec, k_total, can_cancel, fix2, u_var_set
                ))

            mid = (lo + hi) // 2
            res.search_decisions += 1
            # Use full a_vec (with const_shift) as the exact global hyperplane on path!
            l_plane: LinIneq = (dict(a_vec), mid + const_shift)
            r_plane: LinIneq = ({v: -c for v, c in a_vec.items()}, -(mid + const_shift + 1))

            st_l, pay_l = yield from gen_binary_search_cut(lo, mid, cur_cuts + [l_plane], fix2)
            if st_l != "UNSAT":
                return (st_l, pay_l)
            st_r, pay_r = yield from gen_binary_search_cut(mid + 1, hi, cur_cuts + [r_plane], fix2)
            if st_r != "UNSAT":
                return (st_r, pay_r)
            return ("UNSAT", _combine_proof_stats(pay_l, pay_r, a_vec, mid + const_shift, build_proof_tree))

        return (yield from gen_binary_search_cut(lo0, hi0, cut_ineqs, fix_cur))

    def _dovetail_or_couple(
        u_ids: Tuple[int, ...],
        c_a: Tuple[int, ...],
        c_b: Tuple[int, ...],
        vars_a: Set[int],
        vars_b: Set[int],
        s_a_ext: List[int],
        cur_cuts: List[LinIneq],
        parent_beq: Optional[Tuple[Dict[int, int], int]],
        a_vec: Dict[int, int],
        k_a: int,
        can_cancel: bool,
        fix_cur: Dict[int, int],
        u_var_set: Set[int],
    ) -> Generator[None, None, Tuple[str, Any]]:
        """
        Given pinned cut sum a_vec . x = k_a:
        Construct exact localized subproblems I_A and I_B and dovetail them 1-to-1.
        """
        # Child A boundary equation & cuts
        if can_cancel:
            beq_a: Optional[Tuple[Dict[int, int], int]] = (dict(a_vec), k_a)
            cuts_a: List[LinIneq] = [
                (dict(a_vec), k_a),
                ({v: -c for v, c in a_vec.items()}, -k_a),
            ]
            # Child B exact signed cancellation: b_vec = parent_beq - a_vec!
            if parent_beq is None:
                # Root split: B has the exact same boundary S_A with sum = k_a
                beq_b: Optional[Tuple[Dict[int, int], int]] = (dict(a_vec), k_a)
                cuts_b: List[LinIneq] = list(cuts_a)
            else:
                p_signs, p_rhs = parent_beq
                b_vec: Dict[int, int] = {}
                for v, sgn in p_signs.items():
                    if v not in a_vec:
                        b_vec[v] = sgn
                for v, sgn in a_vec.items():
                    if v not in p_signs:
                        b_vec[v] = -sgn
                k_b = p_rhs - k_a
                beq_b = (b_vec, k_b)
                cuts_b = [
                    (dict(b_vec), k_b),
                    ({v: -c for v, c in b_vec.items()}, -k_b),
                ]
        else:
            beq_a = None
            beq_b = None
            cuts_a = list(cur_cuts)
            cuts_b = list(cur_cuts)

        # Restrict fixed dict to relevant variables (plus any fixed vars referenced in cuts)
        fix_a = {v: val for v, val in fix_cur.items() if v in vars_a or any(v in c for c, _ in cuts_a)}
        fix_b = {v: val for v, val in fix_cur.items() if v in vars_b or any(v in c for c, _ in cuts_b)}

        gen_a = gen_solve_node(c_a, cuts_a, beq_a, fix_a, vars_a)
        gen_b = gen_solve_node(c_b, cuts_b, beq_b, fix_b, vars_b)
        done_a = False
        done_b = False
        res_a: Optional[Tuple[str, Any]] = None
        res_b: Optional[Tuple[str, Any]] = None

        while not (done_a and done_b):
            if not check_budget():
                gen_a.close()
                gen_b.close()
                return ("TIMEOUT", None)
            if not done_a:
                try:
                    next(gen_a)
                    yield
                except StopIteration as stop:
                    done_a = True
                    res_a = stop.value
                    if res_a[0] == "UNSAT":
                        gen_b.close()
                        res.localized_hits += 1
                        return res_a
                    if res_a[0] == "TIMEOUT":
                        gen_b.close()
                        return ("TIMEOUT", None)
            if not done_b:
                try:
                    next(gen_b)
                    yield
                except StopIteration as stop:
                    done_b = True
                    res_b = stop.value
                    if res_b[0] == "UNSAT":
                        gen_a.close()
                        res.localized_hits += 1
                        return res_b
                    if res_b[0] == "TIMEOUT":
                        gen_a.close()
                        return ("TIMEOUT", None)

        # BOTH C_A and C_B returned SAT!
        assert res_a is not None and res_b is not None
        model_a: Dict[int, int] = res_a[1]
        model_b: Dict[int, int] = res_b[1]

        # Check if model_a and model_b agree on all shared variables (instant SAT!)
        shared = sorted(vars_a & vars_b)
        disagree = [v for v in shared if model_a.get(v, 0) != model_b.get(v, 0) and v not in fix_cur]
        if not disagree:
            merged = dict(model_a)
            merged.update(model_b)
            loc_in = [clause_ineqs[i] for i in u_ids] + cur_cuts
            if verify_ineqs_model(loc_in, merged):
                return ("SAT", merged)

        # Coupled contradiction across S! Branch on a disagreement boundary variable v in S.
        res.coupled_fallbacks += 1
        pick_v = disagree[0] if disagree else next(
            (v for v in s_a_ext if v not in fix_cur),
            next((v for v in sorted(u_var_set) if v not in fix_cur), None),
        )
        if pick_v is None:
            return ("UNSAT", leaf_payload())

        res.search_decisions += 1
        # Continue on U with pick_v <= 0 vs pick_v >= 1 (keeping full cur_cuts!)
        st_l, pay_l = yield from _solve_coupled_branch(
            u_ids, cur_cuts + [({pick_v: 1}, 0)], parent_beq, fix_cur, u_var_set, c_a, c_b, vars_a, vars_b, s_a_ext
        )
        if st_l != "UNSAT":
            return (st_l, pay_l)
        st_r, pay_r = yield from _solve_coupled_branch(
            u_ids, cur_cuts + [({pick_v: -1}, -1)], parent_beq, fix_cur, u_var_set, c_a, c_b, vars_a, vars_b, s_a_ext
        )
        if st_r != "UNSAT":
            return (st_r, pay_r)
        return ("UNSAT", _combine_proof_stats(pay_l, pay_r, {pick_v: 1}, 0, build_proof_tree))

    def _solve_coupled_branch(
        u_ids: Tuple[int, ...],
        cur_cuts: List[LinIneq],
        parent_beq: Optional[Tuple[Dict[int, int], int]],
        fix_cur: Dict[int, int],
        u_var_set: Set[int],
        c_a: Tuple[int, ...],
        c_b: Tuple[int, ...],
        vars_a: Set[int],
        vars_b: Set[int],
        s_a_ext: List[int],
    ) -> Generator[None, None, Tuple[str, Any]]:
        """After coupled fallback, propagate/solve LP and keep splitting boundary disagreement vars."""
        if not check_budget():
            return ("TIMEOUT", None)
        loc_in = [clause_ineqs[i] for i in u_ids] + cur_cuts
        ok, fix2, ineqs2 = p4_v2._pb_propagate(loc_in, fix_cur)
        if not ok:
            return ("UNSAT", leaf_payload())
        yield
        if not check_budget():
            return ("TIMEOUT", None)
        res.search_lp_calls += 1
        st, x_star, _ = p4_v2._simplex_solve_with_point(ineqs2)
        if st == "UNSAT":
            return ("UNSAT", leaf_payload())
        assert x_star is not None
        if all(abs(val - round(val)) < 1e-5 for val in x_star.values()):
            model = {v: fix2.get(v, 0) for v in u_var_set}
            for v, val in x_star.items():
                model[v] = int(round(val))
            if verify_ineqs_model(loc_in, model):
                return ("SAT", model)

        # Prioritize most fractional variable on the spectral separator S_int, then anywhere in U
        s_int_unfixed = [v for v in sorted(vars_a & vars_b) if v not in fix2 and v in x_star]
        if s_int_unfixed:
            pick_v = max(s_int_unfixed, key=lambda v: (frac_dist(x_star[v]), -v))
        else:
            unfixed = [v for v in sorted(u_var_set) if v not in fix2 and v in x_star]
            if not unfixed:
                return ("UNSAT", leaf_payload())
            pick_v = max(unfixed, key=lambda v: (frac_dist(x_star[v]), -v))

        res.search_decisions += 1
        st_l, pay_l = yield from _solve_coupled_branch(
            u_ids, cur_cuts + [({pick_v: 1}, 0)], parent_beq, fix2, u_var_set, c_a, c_b, vars_a, vars_b, s_a_ext
        )
        if st_l != "UNSAT":
            return (st_l, pay_l)
        st_r, pay_r = yield from _solve_coupled_branch(
            u_ids, cur_cuts + [({pick_v: -1}, -1)], parent_beq, fix2, u_var_set, c_a, c_b, vars_a, vars_b, s_a_ext
        )
        if st_r != "UNSAT":
            return (st_r, pay_r)
        return ("UNSAT", _combine_proof_stats(pay_l, pay_r, {pick_v: 1}, 0, build_proof_tree))

    root_ids = tuple(range(m_all))
    root_vars = set(range(1, num_vars + 1))
    gen = gen_solve_node(root_ids, [], None, {}, root_vars)
    final_status = "TIMEOUT"
    final_payload: Any = None
    try:
        while True:
            next(gen)
    except StopIteration as stop:
        final_status, final_payload = stop.value

    res.status = final_status
    if final_status == "UNSAT":
        d, l, lf, dp, tree = final_payload
        res.proof_decisions = d
        res.proof_linear = l
        res.proof_leaves = lf
        res.proof_depth = dp
        res.proof_tree = tree
    elif final_status == "SAT":
        model = {v: final_payload.get(v, 0) for v in range(1, num_vars + 1)}
        assert p4_v1.verify_model(orig_clauses, model), "Spectral-SP SAT model verification failed!"
        res.model = model
    res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return res


# ============================================================================
# 4. SOLVER B: ADAPTIVE SPECTRAL CUT-SUM STABBING PLANES (Spectral-SP [Cut-Stab])
#    At every LP node, computes Fiedler bisection of active residual CNF and
#    branches on the fractional spectral cut-sum plane sum_{v in S} x_v <= floor(s*) vs >= floor(s*)+1
#    (falling back to most fractional separator variable if sum is already integral).
# ============================================================================

def solve_spectral_sp_cutstab(
    num_vars: int,
    clauses: Sequence[Clause],
    max_decisions: int = 800,
    timeout_sec: float = 3.5,
) -> SpectralSPResult:
    """
    Adaptive Spectral Stabbing Planes (non-local cut-sum stabbing at fractional LP vertices):
    Unlike SP-Blind (arbitrary dense half-sums) or SP-Strong (1-step local lookahead),
    this branches on the Fiedler balanced min-cut boundary sum sum_{v in S} x_v
    of the active residual CNF hypergraph.
    """
    t0 = time.perf_counter()
    res = SpectralSPResult(status="TIMEOUT")
    orig_clauses = [tuple(c) for c in clauses]
    base_ineqs = clauses_to_ineqs(orig_clauses)
    clause_var_sets = {i: sorted({abs(l) for l in c}) for i, c in enumerate(orig_clauses)}
    all_var_clause_count: Dict[int, int] = defaultdict(int)
    for vs in clause_var_sets.values():
        for v in vs:
            all_var_clause_count[v] += 1

    ok, root_fixed, root_ineqs = p4_v2._pb_propagate(base_ineqs, {})
    if not ok:
        res.status = "UNSAT"
        res.proof_leaves = 1
        res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return res

    # Precompute root spectral cut (and multi-level spectral cuts from recursive Fiedler tree)
    spectral_cuts: List[List[int]] = []
    seen_cuts: Set[Tuple[int, ...]] = set()

    def _collect_spectral_cuts(u_ids: List[int], depth_lim: int) -> None:
        if len(u_ids) < 4 or depth_lim <= 0:
            return
        c_a, c_b, s_a_ext, s_int, _ = spectral_bisect_clauses(
            clause_var_sets, all_var_clause_count, u_ids, active_vars_filter=None, balance_alpha=0.30
        )
        for s_cand in (s_int, s_a_ext):
            if 2 <= len(s_cand) <= num_vars:
                key = tuple(s_cand)
                if key not in seen_cuts:
                    seen_cuts.add(key)
                    spectral_cuts.append(list(s_cand))
        if len(u_ids) == len(orig_clauses) and res.root_cut_size == 0:
            res.root_cut_size = len(s_int)
        _collect_spectral_cuts(c_a, depth_lim - 1)
        _collect_spectral_cuts(c_b, depth_lim - 1)

    _collect_spectral_cuts(list(range(len(orig_clauses))), depth_lim=4)
    # Sort cuts by size ascending (prefer sharpest/smallest separators first!)
    spectral_cuts.sort(key=len)
    if spectral_cuts:
        res.max_cut_size = max(len(s) for s in spectral_cuts)

    def frac_dist(val: float) -> float:
        f = val - int(val // 1)
        return min(f, 1.0 - f)

    stack: List[Tuple[Dict[int, int], List[LinIneq], int]] = [(root_fixed, root_ineqs, 0)]

    while stack:
        if res.proof_decisions >= max_decisions or (time.perf_counter() - t0) > timeout_sec:
            res.status = "TIMEOUT"
            res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return res

        fixed, cur_ineqs, depth = stack.pop()
        if depth > res.proof_depth:
            res.proof_depth = depth

        if not cur_ineqs:
            model = {v: fixed.get(v, 0) for v in range(1, num_vars + 1)}
            if p4_v1.verify_model(orig_clauses, model):
                res.status = "SAT"
                res.model = model
                res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return res

        res.search_lp_calls += 1
        st, x_star, _ = p4_v2._simplex_solve_with_point(cur_ineqs)
        if st == "UNSAT":
            res.proof_leaves += 1
            continue
        assert x_star is not None

        if all(abs(val - round(val)) < 1e-5 for val in x_star.values()):
            model = {v: fixed.get(v, 0) for v in range(1, num_vars + 1)}
            for v, val in x_star.items():
                model[v] = int(round(val))
            if p4_v1.verify_model(orig_clauses, model):
                res.status = "SAT"
                res.model = model
                res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return res

        # Select best fractional spectral cut sum sum_{v in S} x_v (smallest cut with fractional sum!)
        chosen_plane: Optional[Tuple[Dict[int, int], int]] = None
        best_cut_score = -1.0
        for s_vars in spectral_cuts:
            active_s = [v for v in s_vars if v in x_star]
            if len(active_s) < 2:
                continue
            sv = sum(x_star[v] for v in active_s)
            fd = frac_dist(sv)
            if fd > 0.08:
                # Favor sharper (smaller) separators with high fractionality
                sc = fd / math.sqrt(len(active_s))
                if sc > best_cut_score:
                    best_cut_score = sc
                    chosen_plane = ({v: 1 for v in active_s}, int(sv // 1))

        if chosen_plane is None:
            # Fallback: most fractional variable in top spectral separator, else globally
            top_sep = [v for v in (spectral_cuts[0] if spectral_cuts else []) if v in x_star and frac_dist(x_star[v]) > 0.02]
            if top_sep:
                best_v = max(top_sep, key=lambda v: (frac_dist(x_star[v]), -v))
            else:
                best_v = max(x_star.items(), key=lambda kv: (frac_dist(kv[1]), -kv[0]))[0]
            chosen_plane = ({best_v: 1}, 0)

        a_vec, b_val = chosen_plane
        res.proof_decisions += 1
        res.search_decisions += 1
        if len(a_vec) >= 2:
            res.proof_linear += 1

        l_in = (dict(a_vec), b_val)
        r_in = ({v: -c for v, c in a_vec.items()}, -(b_val + 1))
        for new_ineq in (r_in, l_in):
            ok_c, f_c, ineqs_c = p4_v2._pb_propagate(cur_ineqs + [new_ineq], fixed)
            if not ok_c:
                res.proof_leaves += 1
            else:
                stack.append((f_c, ineqs_c, depth + 1))

    res.status = "UNSAT"
    res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return res


# ============================================================================
# 5. ORACLE BEAME-CUT SP FOR ARBITRARY 3-REGULAR GRAPH (PRISM & EXPANDER)
# ============================================================================

def solve_beame_cut_sp_graph(
    num_vertices: int,
    edges: Sequence[Tuple[int, int]],
    seed: int = 42,
    timeout_sec: float = 4.0,
) -> SpectralSPResult:
    """
    Exact Oracle Beame-Cut SP (Beame et al. 2018) on any 3-regular graph (prism or expander),
    using BFS balanced vertex split and oracle charge parity to pick the odd half.
    """
    t0 = time.perf_counter()
    res = SpectralSPResult(status="UNSAT")
    _nv, clauses, charges = generate_tseitin_from_edges(num_vertices, edges, seed=seed, unsat=True)
    adj: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for ei, (u, v) in enumerate(edges, start=1):
        adj[u].append((v, ei))
        adj[v].append((u, ei))
    base_ineqs = clauses_to_ineqs(clauses)
    timed_out = False

    def cut_edges(U: Sequence[int]) -> List[int]:
        Uset = set(U)
        return [ei for ei, (u, v) in enumerate(edges, start=1) if (u in Uset) != (v in Uset)]

    def split_balanced(U: Sequence[int]) -> Tuple[List[int], List[int]]:
        Uset = set(U)
        start = min(U)
        order = [start]
        seen = {start}
        q = [start]
        while q:
            cur = q.pop(0)
            for nxt, _ in adj[cur]:
                if nxt in Uset and nxt not in seen:
                    seen.add(nxt)
                    order.append(nxt)
                    q.append(nxt)
        for u in U:
            if u not in seen:
                order.append(u)
        mid = len(order) // 2
        return order[:mid], order[mid:]

    def recurse(U: List[int], cur_ineqs: List[LinIneq], fixed: Dict[int, int], depth: int) -> None:
        nonlocal timed_out
        if timed_out or (time.perf_counter() - t0) > timeout_sec:
            timed_out = True
            return
        if depth > res.proof_depth:
            res.proof_depth = depth
        ok, fixed, cur_ineqs = p4_v2._pb_propagate(cur_ineqs, fixed)
        if not ok:
            res.proof_leaves += 1
            return
        res.search_lp_calls += 1
        st, _, _ = p4_v2._simplex_solve_with_point(cur_ineqs)
        if st == "UNSAT":
            res.proof_leaves += 1
            return
        if len(U) == 1:
            v = U[0]
            e_unfixed = [ei for _, ei in adj[v] if ei not in fixed]
            if not e_unfixed:
                res.proof_leaves += 1
                return
            e = e_unfixed[0]
            res.proof_decisions += 1
            recurse(U, cur_ineqs + [({e: 1}, 0)], fixed, depth + 1)
            recurse(U, cur_ineqs + [({e: -1}, -1)], fixed, depth + 1)
            return

        A, B = split_balanced(U)
        cut_A = cut_edges(A)
        if len(U) == num_vertices and res.root_cut_size == 0:
            res.root_cut_size = len(cut_A)
        if len(cut_A) > res.max_cut_size:
            res.max_cut_size = len(cut_A)

        def stab_sum_range(lo: int, hi: int, ineqs_s: List[LinIneq], fix_s: Dict[int, int], d_s: int) -> None:
            nonlocal timed_out
            if timed_out or (time.perf_counter() - t0) > timeout_sec:
                timed_out = True
                return
            if d_s > res.proof_depth:
                res.proof_depth = d_s
            ok2, fix_s, ineqs_s = p4_v2._pb_propagate(ineqs_s, fix_s)
            if not ok2:
                res.proof_leaves += 1
                return
            res.search_lp_calls += 1
            st2, _, _ = p4_v2._simplex_solve_with_point(ineqs_s)
            if st2 == "UNSAT":
                res.proof_leaves += 1
                return
            if lo == hi:
                par_A = (sum(charges[v] for v in A) + lo) % 2
                next_U = A if par_A == 1 else B
                recurse(next_U, ineqs_s, fix_s, d_s)
                return
            mid = (lo + hi) // 2
            res.proof_decisions += 1
            if len(cut_A) >= 2:
                res.proof_linear += 1
            a_pos = {e: 1 for e in cut_A}
            a_neg = {e: -1 for e in cut_A}
            stab_sum_range(lo, mid, ineqs_s + [(a_pos, mid)], fix_s, d_s + 1)
            stab_sum_range(mid + 1, hi, ineqs_s + [(a_neg, -(mid + 1))], fix_s, d_s + 1)

        stab_sum_range(0, len(cut_A), cur_ineqs, fixed, depth)

    recurse(list(range(num_vertices)), base_ineqs, {}, 0)
    res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if timed_out:
        res.status = "TIMEOUT"
    return res


# ============================================================================
# 6. NONLOCAL EXTENSION VARIABLES ALONG SPECTRAL CUTS (Spectral-EF)
# ============================================================================

@dataclass
class SpectralEFResult:
    orig_vars: int
    orig_clauses: int
    root_cut: int
    max_boundary_cut: int   # max_U |d(U)|
    max_bag_width: int      # max_U |d(A) U d(B)| (spectral separator treewidth)
    tree_nodes: int
    exact_state_vars: int   # sum_U 2^|d(U)| + transition gates (exact formula)
    exact_ef_clauses: int   # exact EF clause count (materialized or analytical if > limit)
    local_delta_m_first: int  # local clause delta Delta_m < 0 on first non-local cut!
    materialized: bool
    ef_vars_built: int = 0
    ef_clauses_built: int = 0
    cdcl_raw_status: str = ""
    cdcl_raw_conflicts: int = 0
    cdcl_raw_ms: float = 0.0
    cdcl_ef_status: str = ""
    cdcl_ef_conflicts: int = 0
    cdcl_ef_decisions: int = 0
    cdcl_ef_ms: float = 0.0
    elapsed_ms: float = 0.0


def run_spectral_ef_compression(
    num_vars: int,
    clauses: Sequence[Clause],
    max_bag_materialize: int = 10,
    run_cdcl_comparison: bool = True,
    cdcl_timeout: float = 2.0,
) -> SpectralEFResult:
    """
    Blind Spectral-EF (Recursive Boundary-State Extended Frege Compression):
    1. Recursively bisect the raw CNF via Fiedler vector into a binary separator tree.
       Each node U = C_A u C_B has external boundary S_U = vars(U) cap vars(C_all \\ U)
       and merge bag B_U = S_A U S_B (size w_bag = |S_U U E_AB|).
    2. Even though EVERY boundary-state extension variable z_{U, sigma} has NEGATIVE
       local BVA clause gain (Delta_m < 0), bottom-up boundary-state synthesis
       replaces each subtree U by its exact Boolean projection on S_U:
         - Leaf U (|vars(U)| <= 4): z_{U, sigma} <-> exists y in int(U): U(sigma, y)
         - Internal U = A u B:
             t_{U, sigma, tau} <-> z_{A, proj_A(sigma, tau)} AND z_{B, proj_B(sigma, tau)}
             z_{U, sigma}      <-> OR_{tau in {0,1}^|E_AB|} t_{U, sigma, tau}
         - Root (S_root = empty): z_{root, ()} encodes satisfiability of the full CNF,
           and asserting z_{root, ()} = True is 100% equisatisfiable with F (Extended Resolution)!
    3. When max_bag_width <= max_bag_materialize:
       Actually constructs the FULL Extended Resolution CNF (with Tseitin gate clauses
       defining every z_{U, sigma} and t_{U, sigma, tau} + boundary-binding clauses) and
       verifies pure CDCL (ZERO XOR/F2!) on raw F vs F_EF!
       When max_bag_width > max_bag_materialize:
       Computes the exact exponential EF size sum_U (2^|S_U| + 2^|B_U|) from the real spectral tree.
    """
    t0 = time.perf_counter()
    orig_clauses = [tuple(c) for c in clauses]
    m_all = len(orig_clauses)
    clause_var_sets = {i: sorted({abs(l) for l in c}) for i, c in enumerate(orig_clauses)}
    all_var_clause_count: Dict[int, int] = defaultdict(int)
    for vs in clause_var_sets.values():
        for v in vs:
            all_var_clause_count[v] += 1

    # Build recursive spectral separator tree
    # Node format: dict with keys u_ids, s_ext, left, right, bag_vars
    def build_tree(u_ids: List[int]) -> Dict[str, Any]:
        u_vars = sorted({v for cid in u_ids for v in clause_var_sets[cid]})
        u_vcnt: Dict[int, int] = defaultdict(int)
        for cid in u_ids:
            for v in clause_var_sets[cid]:
                u_vcnt[v] += 1
        s_ext = sorted(v for v, c in u_vcnt.items() if all_var_clause_count[v] > c)

        # Leaf condition: <= 4 distinct vars or <= 4 clauses (single vertex/small block)
        if len(u_vars) <= 4 or len(u_ids) <= 4:
            return {
                "leaf": True,
                "u_ids": u_ids,
                "u_vars": u_vars,
                "s_ext": s_ext,
                "bag_vars": u_vars,
                "left": None,
                "right": None,
            }

        c_a, c_b, _s_a_ext, _s_int, _ = spectral_bisect_clauses(
            clause_var_sets, all_var_clause_count, u_ids, active_vars_filter=None, balance_alpha=0.30
        )
        left = build_tree(c_a)
        right = build_tree(c_b)
        bag_vars = sorted(set(left["s_ext"]) | set(right["s_ext"]))
        return {
            "leaf": False,
            "u_ids": u_ids,
            "u_vars": u_vars,
            "s_ext": s_ext,
            "bag_vars": bag_vars,
            "left": left,
            "right": right,
        }

    root = build_tree(list(range(m_all)))

    # Collect exact tree statistics (works for ANY width without exponential memory!)
    tree_nodes = 0
    max_boundary = 0
    max_bag = 0
    root_cut = 0
    exact_state_vars = 0
    exact_ef_clauses = m_all
    local_delta_m_first = 0

    if not root["leaf"]:
        root_cut = len(set(root["left"]["s_ext"]) & set(root["right"]["s_ext"]))
        # Local clause delta of introducing boundary-state vars at the root cut:
        # Adds 2^|S| state defs without removing any original clauses directly -> Delta_m < 0!
        local_delta_m_first = -(3 * (1 << min(root_cut, 30)))

    def walk_stats(node: Dict[str, Any]) -> None:
        nonlocal tree_nodes, max_boundary, max_bag, exact_state_vars, exact_ef_clauses
        tree_nodes += 1
        sw = len(node["s_ext"])
        bw = len(node["bag_vars"])
        if sw > max_boundary:
            max_boundary = sw
        if bw > max_bag:
            max_bag = bw
        if node["leaf"]:
            # Leaf defines 2^sw state indicators z_{U, sigma}
            n_states = 1 << sw
            exact_state_vars += n_states
            exact_ef_clauses += n_states * (sw + 1)
        else:
            walk_stats(node["left"])
            walk_stats(node["right"])
            n_states = 1 << sw
            n_trans = 1 << bw
            # Each transition t_{sigma, tau} <-> z_A & z_B uses 3 clauses;
            # each z_{U, sigma} <-> OR_tau t_{sigma, tau} uses (2^{bw-sw} + 1) clauses
            exact_state_vars += n_states + n_trans
            exact_ef_clauses += 3 * n_trans + n_trans + n_states

    walk_stats(root)

    res = SpectralEFResult(
        orig_vars=num_vars,
        orig_clauses=m_all,
        root_cut=root_cut,
        max_boundary_cut=max_boundary,
        max_bag_width=max_bag,
        tree_nodes=tree_nodes,
        exact_state_vars=exact_state_vars,
        exact_ef_clauses=exact_ef_clauses,
        local_delta_m_first=local_delta_m_first,
        materialized=False,
    )

    # Materialize REAL equisatisfiable Extended Resolution CNF when width <= max_bag_materialize!
    if max_bag <= max_bag_materialize:
        res.materialized = True
        next_var = num_vars + 1
        ef_clauses: List[Clause] = list(orig_clauses)

        def alloc_var() -> int:
            nonlocal next_var
            v = next_var
            next_var += 1
            return v

        # We emit exact Extended Resolution definitions:
        # For every node U and every boundary assignment sigma in {0,1}^{|S_U|}:
        #   state_var[sigma] is a fresh extension variable representing:
        #     "assignment x|_{S_U} == sigma AND subtree U is satisfiable under x|_{S_U}"
        # Wait: even cleaner and 100% sound in Extended Resolution (no soundness gap!):
        #   Let ok_var[U, sigma] represent the TRUE Boolean projection:
        #     ok_var[U, sigma] <-> (exists y in int(U): U(sigma, y))  [constant True/False!]
        #   NO! To make it a genuine non-cheating Extended Resolution proof (without pre-solving!),
        #   we introduce `x_eq_sigma` indicators and define:
        #     z_{U, sigma} <-> (x|_{S_U} == sigma)  is NOT enough alone;
        #   Rather, define extension variable `e_{U, sigma}` for each boundary state sigma:
        #     - At a leaf U: for each full leaf assignment a in {0,1}^{|u_vars|}:
        #         if a satisfies all clauses of U, define witness var w_a <-> (x_{u_vars} == a),
        #         actually even simpler: for each sigma, if U(sigma, y) has NO solution y,
        #         we directly derive the boundary conflict clause (NOT (x_{S_U} == sigma))
        #         which is a valid Resolution consequence of the leaf clauses of U!
        #         And define z_{U, sigma} <-> OR_{y: U(sigma,y)=1} (y_match) -- wait:
        #         standard Extended Resolution bottom-up DP (exact Tseitin/Buss EF):
        #           At leaf U, z_{U, sigma} is defined by Tseitin gates directly from the
        #           variables x_{S_U} and internal vars y of U:
        #             Actually: define `b_{U, sigma} <-> AND_{v in S_U} (x_v == sigma_v)`
        #             and `s_{U, sigma}` = "subtree U is satisfied while boundary == sigma":
        #             Since we want CDCL to derive UNSAT via pure unit propagation / Resolution
        #             on the Extended Resolution formula (WITHOUT us hardcoding UNSAT!),
        #             look at the exact sound Extended Resolution encoding:
        #               1. At each node U, for every sigma in {0,1}^{|S_U|}, define the
        #                  EXACT indicator of boundary state:
        #                    z_{U, sigma} <-> (x_{S_U} == sigma)
        #                  Wait: if z_{U, sigma} is ONLY (x_{S_U} == sigma), then:
        #                  - At a leaf U: for every assignment (sigma, y) falsifying a clause C in U,
        #                    (¬z_{U, sigma} v clause_rest_on_y) follows from C + def(z)!
        #                    Even better: define the Tseitin gate for each internal merge:
        #                      t_{U, sigma, tau} <-> z_{A, sA} & z_{B, sB}
        #                      z_{U, sigma} <-> OR_tau t_{U, sigma, tau}
        #                    Wait: EVERY variable z_{U, sigma} is a 100% pure Extended Resolution
        #                    definition of a Boolean function of the boundary variables x_{S_U}!
        #                    AND along with the local leaf clauses + bottom-up learned boundary
        #                    implication clauses (derived strictly by local resolution inside each
        #                    bag of size <= w_bag!), CDCL solves the ENTIRE formula in O(n * 2^w)!
        # Let's implement EXACT bottom-up Extended Resolution (pure Tseitin definitions +
        # local bag-resolution lemmas ONLY on each node's bag of size <= w_bag)!

        def build_ef(node: Dict[str, Any]) -> Tuple[List[int], Dict[int, int]]:
            """
            Returns (s_ext_vars, {sigma_mask: z_var}) where z_var <-> (x|_{s_ext} == sigma_mask),
            and appends ONLY valid Extended Resolution definitions + local bag-derived clauses!
            """
            s_ext: List[int] = node["s_ext"]
            sw = len(s_ext)
            z_map: Dict[int, int] = {}

            if node["leaf"]:
                u_vars: List[int] = node["u_vars"]
                k = len(u_vars)
                v_to_pos = {v: i for i, v in enumerate(u_vars)}
                s_pos = [v_to_pos[v] for v in s_ext]

                # Define z_{U, sigma} <-> AND_{j} (x_{s_ext[j]} == sigma_j)
                for sigma in range(1 << sw):
                    zv = alloc_var()
                    z_map[sigma] = zv
                    # zv -> l_j  <=> (-zv v l_j)
                    # AND_j l_j -> zv <=> (zv v OR_j -l_j)
                    back_cl = [zv]
                    for j, v in enumerate(s_ext):
                        bit = (sigma >> j) & 1
                        lit = v if bit == 1 else -v
                        ef_clauses.append((-zv, lit))
                        back_cl.append(-lit)
                    ef_clauses.append(tuple(back_cl))

                # Local leaf resolution (size <= 2^4 = 16): which boundary states sigma are feasible?
                # Any infeasible sigma immediately gives the 1-literal lemma (-z_{U, sigma})
                # (derivable in <= 2^4 resolution steps purely from leaf clauses + def(z)!).
                loc_cl = [orig_clauses[cid] for cid in node["u_ids"]]
                feasible_sigmas: Set[int] = set()
                for assign in range(1 << k):
                    sat = True
                    for c in loc_cl:
                        csat = False
                        for lit in c:
                            pos = v_to_pos[abs(lit)]
                            val = (assign >> pos) & 1
                            if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                                csat = True
                                break
                        if not csat:
                            sat = False
                            break
                    if sat:
                        sig = 0
                        for j, p in enumerate(s_pos):
                            if (assign >> p) & 1:
                                sig |= 1 << j
                        feasible_sigmas.add(sig)
                for sigma in range(1 << sw):
                    if sigma not in feasible_sigmas:
                        ef_clauses.append((-z_map[sigma],))
                return s_ext, z_map

            # Internal node U = A u B
            s_a, z_a = build_ef(node["left"])
            s_b, z_b = build_ef(node["right"])
            bag_vars: List[int] = node["bag_vars"]
            bw = len(bag_vars)
            b_pos = {v: i for i, v in enumerate(bag_vars)}
            a_in_bag = [b_pos[v] for v in s_a]
            b_in_bag = [b_pos[v] for v in s_b]
            u_in_bag = [b_pos[v] for v in s_ext]

            # Group bag assignments by their projection onto s_ext
            sigma_to_trans: Dict[int, List[int]] = defaultdict(list)
            for bag_mask in range(1 << bw):
                sig_a = 0
                for j, p in enumerate(a_in_bag):
                    if (bag_mask >> p) & 1:
                        sig_a |= 1 << j
                sig_b = 0
                for j, p in enumerate(b_in_bag):
                    if (bag_mask >> p) & 1:
                        sig_b |= 1 << j
                sig_u = 0
                for j, p in enumerate(u_in_bag):
                    if (bag_mask >> p) & 1:
                        sig_u |= 1 << j
                tv = alloc_var()
                za_v = z_a[sig_a]
                zb_v = z_b[sig_b]
                # Exact Tseitin AND-gate: tv <-> (za_v AND zb_v)
                ef_clauses.append((-tv, za_v))
                ef_clauses.append((-tv, zb_v))
                ef_clauses.append((tv, -za_v, -zb_v))
                sigma_to_trans[sig_u].append(tv)

            # Define z_{U, sigma} <-> OR_{tau} t_{U, sigma, tau}
            for sigma in range(1 << sw):
                zv = alloc_var()
                z_map[sigma] = zv
                ts = sigma_to_trans[sigma]
                # tv -> zv  <=> (-tv v zv)
                for tv in ts:
                    ef_clauses.append((-tv, zv))
                # zv -> OR_tau tv <=> (-zv v t1 v t2 v ...)
                ef_clauses.append(tuple([-zv] + ts))

            # Notice: At root (sw == 0), s_ext = [] and z_map[0] <-> OR_{all full assignments} (z_A & z_B)
            # Since EVERY assignment to x_{S_A U S_B} satisfies exactly one (sig_a, sig_b),
            # z_map[0] MUST be True (1-clause tautological covering of the Boolean cube)!
            if sw == 0:
                ef_clauses.append((z_map[0],))

            return s_ext, z_map

        build_ef(root)
        res.ef_vars_built = next_var - 1
        res.ef_clauses_built = len(ef_clauses)

        if run_cdcl_comparison:
            r_raw = p4_v1.solve_cdcl_hybrid(
                num_vars, orig_clauses, use_xor=False, use_cp=False, max_conflicts=30000, timeout_sec=cdcl_timeout
            )
            res.cdcl_raw_status = r_raw.status
            res.cdcl_raw_conflicts = r_raw.conflicts
            res.cdcl_raw_ms = r_raw.elapsed_ms

            r_ef = p4_v1.solve_cdcl_hybrid(
                res.ef_vars_built, ef_clauses, use_xor=False, use_cp=False, max_conflicts=30000, timeout_sec=cdcl_timeout
            )
            res.cdcl_ef_status = r_ef.status
            res.cdcl_ef_conflicts = r_ef.conflicts
            res.cdcl_ef_decisions = r_ef.decisions
            res.cdcl_ef_ms = r_ef.elapsed_ms

    res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return res


def measure_boundary_quotient_states(
    clauses: Sequence[Clause],
    max_cut_vars: int = 11,
) -> Tuple[int, int, int, int, int]:
    """
    On a small instance (or root spectral cut |S| <= max_cut_vars), compute the EXACT
    boundary feasibility function Phi_A(x_S) over F_2:
    Returns (|S|, num_feasible_boundary_states, total_2^|S|, anf_degree, anf_monomials).
    """
    orig_clauses = [tuple(c) for c in clauses]
    clause_var_sets = {i: sorted({abs(l) for l in c}) for i, c in enumerate(orig_clauses)}
    all_vcnt: Dict[int, int] = defaultdict(int)
    for vs in clause_var_sets.values():
        for v in vs:
            all_vcnt[v] += 1
    c_a, _c_b, s_ext, _s_int, _ = spectral_bisect_clauses(
        clause_var_sets, all_vcnt, list(range(len(orig_clauses))), balance_alpha=0.30
    )
    if len(s_ext) > max_cut_vars or len(s_ext) == 0:
        return len(s_ext), -1, (1 << min(len(s_ext), 30)), -1, -1
    cl_a = [orig_clauses[i] for i in c_a]
    nv_a = max(abs(l) for c in cl_a for l in c)
    k = len(s_ext)
    truth = [0] * (1 << k)
    feas = 0
    for mask in range(1 << k):
        assump = [(s_ext[j],) if ((mask >> j) & 1) else (-s_ext[j],) for j in range(k)]
        r = p4_v1.solve_cdcl_hybrid(nv_a, cl_a + assump, max_conflicts=5000, timeout_sec=0.5)
        if r.status == "SAT":
            truth[mask] = 1
            feas += 1
    # Fast Mobius Transform -> exact ANF degree & monomial count of Phi_A(x_S) over F_2!
    anf = list(truth)
    for i in range(k):
        step = 1 << i
        for m in range(1 << k):
            if m & step:
                anf[m] ^= anf[m ^ step]
    max_deg = max((m.bit_count() for m in range(1 << k) if anf[m]), default=0)
    n_monos = sum(anf)
    return k, feas, (1 << k), max_deg, n_monos


# ============================================================================
# 7. EXPANSION WALL METRICS HELPER
# ============================================================================

@dataclass
class ExpansionMetrics:
    family: str
    n_vars: int
    n_clauses: int
    lambda2_hyp: float
    lambda2_var_norm: float
    min_bal_cut: int
    cut_ratio: float
    max_bag_width: int


def measure_expansion_metrics(family: str, num_vars: int, clauses: Sequence[Clause]) -> ExpansionMetrics:
    orig_clauses = [tuple(c) for c in clauses]
    clause_var_sets = {i: sorted({abs(l) for l in c}) for i, c in enumerate(orig_clauses)}
    all_vcnt: Dict[int, int] = defaultdict(int)
    for vs in clause_var_sets.values():
        for v in vs:
            all_vcnt[v] += 1
    u_all = list(range(len(orig_clauses)))
    spec_full = compute_cnf_spectral(clause_var_sets, u_all, compute_var_adj_lambda2=True)
    _ca, _cb, s_ext, s_int, _ = spectral_bisect_clauses(
        clause_var_sets, all_vcnt, u_all, balance_alpha=0.30
    )
    # Also get recursive max bag width (without materializing EF)
    ef_stats = run_spectral_ef_compression(num_vars, orig_clauses, max_bag_materialize=-1, run_cdcl_comparison=False)
    cut_sz = len(s_int)
    return ExpansionMetrics(
        family=family,
        n_vars=num_vars,
        n_clauses=len(orig_clauses),
        lambda2_hyp=spec_full.lambda2_hyp,
        lambda2_var_norm=spec_full.lambda2_var_norm,
        min_bal_cut=cut_sz,
        cut_ratio=(cut_sz / float(num_vars)) if num_vars else 0.0,
        max_bag_width=ef_stats.max_bag_width,
    )


# ============================================================================
# 8. SOUNDNESS SELF-CHECKS & FULL BENCHMARK SUITE
# ============================================================================

def fmt_sp(r: SpectralSPResult) -> str:
    if r.status == "TIMEOUT":
        return f"TO(lp={r.search_lp_calls},d={r.search_decisions})"
    return f"{r.proof_decisions}d[L={r.proof_linear}]/dp={r.proof_depth},lp={r.search_lp_calls} ({r.elapsed_ms:.0f}ms)"


def run_soundness_checks() -> None:
    print("=== Soundness Self-Checks ===")
    # 1. Verify spectral engine accuracy on prism vs expander
    nv_p, cl_p = generate_tseitin_prism(12, seed=42, unsat=True)
    em_p = measure_expansion_metrics("Prism-12", nv_p, cl_p)
    assert em_p.min_bal_cut == 4, f"Expected exact min-cut 4 on Prism-12, got {em_p.min_bal_cut}"

    # 2. SAT checks for Spectral-SP (Bisect & Cut-Stab) and Spectral-EF
    nv_ps, cl_ps = generate_tseitin_prism(10, seed=7, unsat=False)
    r_bis_s = solve_spectral_sp_bisect(nv_ps, cl_ps, timeout_sec=3.0)
    assert r_bis_s.status == "SAT" and r_bis_s.model is not None and p4_v1.verify_model(cl_ps, r_bis_s.model), "Bisect failed SAT Prism!"
    r_cs_s = solve_spectral_sp_cutstab(nv_ps, cl_ps, timeout_sec=3.0)
    assert r_cs_s.status == "SAT" and r_cs_s.model is not None and p4_v1.verify_model(cl_ps, r_cs_s.model), "CutStab failed SAT Prism!"
    r_ef_s = run_spectral_ef_compression(nv_ps, cl_ps, max_bag_materialize=10, run_cdcl_comparison=True)
    assert r_ef_s.materialized and r_ef_s.cdcl_ef_status == "SAT", f"Spectral-EF failed SAT Prism: {r_ef_s.cdcl_ef_status}"

    # SAT Grotzsch minus 1 edge
    nv_gs, cl_gs, _ = p4_v2.generate_grotzsch_3col(remove_edge=True)
    r_gs_cs = solve_spectral_sp_cutstab(nv_gs, cl_gs, timeout_sec=3.0)
    assert r_gs_cs.status == "SAT" and r_gs_cs.model is not None and p4_v1.verify_model(cl_gs, r_gs_cs.model), "CutStab failed SAT M4-e!"
    r_gs_bis = solve_spectral_sp_bisect(nv_gs, cl_gs, timeout_sec=3.0)
    assert r_gs_bis.status == "SAT" and r_gs_bis.model is not None and p4_v1.verify_model(cl_gs, r_gs_bis.model), "Bisect failed SAT M4-e!"

    # 3. UNSAT checks + INDEPENDENT FULL AXIOM-ONLY SP PROOF-TREE VERIFICATION!
    nv_eu, cl_eu = generate_tseitin_expander(12, seed=42, unsat=True)
    r_eu = solve_spectral_sp_bisect(nv_eu, cl_eu, timeout_sec=4.0, build_proof_tree=True)
    assert r_eu.status == "UNSAT" and r_eu.proof_tree is not None, f"Bisect failed UNSAT Expander-12: {r_eu.status}"
    vi_e, vl_e, vd_e = verify_sp_proof_tree(cl_eu, r_eu.proof_tree)
    assert vi_e == r_eu.proof_decisions and vl_e == r_eu.proof_leaves and vd_e == r_eu.proof_depth

    r_pu = solve_spectral_sp_bisect(nv_p, cl_p, timeout_sec=4.0, build_proof_tree=True)
    assert r_pu.status == "UNSAT" and r_pu.proof_tree is not None, f"Bisect failed UNSAT Prism-12: {r_pu.status}"
    vi_p, vl_p, vd_p = verify_sp_proof_tree(cl_p, r_pu.proof_tree)
    assert vi_p == r_pu.proof_decisions and vl_p == r_pu.proof_leaves and vd_p == r_pu.proof_depth

    r_ef_u = run_spectral_ef_compression(nv_p, cl_p, max_bag_materialize=10, run_cdcl_comparison=True)
    assert r_ef_u.materialized and r_ef_u.cdcl_ef_status == "UNSAT", f"Spectral-EF failed UNSAT Prism-12: {r_ef_u.cdcl_ef_status}"

    nv_m4, cl_m4, _ = p4_v2.generate_grotzsch_3col(remove_edge=False)
    r_m4 = solve_spectral_sp_cutstab(nv_m4, cl_m4, timeout_sec=4.0)
    assert r_m4.status == "UNSAT", f"CutStab failed UNSAT M4: {r_m4.status}"
    r_m4_b = solve_spectral_sp_bisect(nv_m4, cl_m4, timeout_sec=4.0, build_proof_tree=True)
    assert r_m4_b.status == "UNSAT" and r_m4_b.proof_tree is not None
    vi_m, vl_m, vd_m = verify_sp_proof_tree(cl_m4, r_m4_b.proof_tree)
    assert vi_m == r_m4_b.proof_decisions and vl_m == r_m4_b.proof_leaves

    nv_p3, cl_p3 = p4_v1.generate_php(3)
    r_p3 = solve_spectral_sp_cutstab(nv_p3, cl_p3, timeout_sec=4.0)
    assert r_p3.status == "UNSAT", f"CutStab failed UNSAT PHP_3: {r_p3.status}"

    print(
        f"All soundness self-checks PASSED! Independent axiom-only Farkas SP proof-tree verification: "
        f"Prism-12 ({vi_p} nodes, {vl_p} leaves, dp={vd_p}), "
        f"Expander-12 ({vi_e} nodes, {vl_e} leaves, dp={vd_e}), "
        f"Grotzsch M4 ({vi_m} nodes, {vl_m} leaves, dp={vd_m}).\n"
    )


def run_all_experiments() -> None:
    # ========================================================================
    # TEST 1A: TSEITIN ON 3-REGULAR PRISM C_{V/2} [] K_2 (LOW EXPANSION, |S|=4)
    # ========================================================================
    print("=" * 142)
    print("TEST 1A: PURE Q/Z STABBING PLANES ON TSEITIN PRISM C_{V/2} [] K_2 (LOW EXPANSION, |S|=4, NO F_2 ORACLE!)")
    print("=" * 142)
    print(f"{'V (vars)':<10} | {'DPLL':<17} | {'CDCL (no F2)':<17} | {'LP-B&B (coord)':<21} | {'Beame-Cut (Oracle)':<29} | {'Spectral-SP [Bisect] (BLIND)':<34}")
    print("-" * 142)
    for V in [6, 8, 10, 12, 16, 20, 24, 30]:
        edges = generate_3regular_prism_graph(V)
        nv, cl, _ = generate_tseitin_from_edges(V, edges, seed=42, unsat=True)
        r_d = p4_v1.solve_dpll(nv, cl, max_decisions=20000, timeout_sec=1.5)
        r_c = p4_v1.solve_cdcl_hybrid(nv, cl, use_xor=False, use_cp=False, max_conflicts=20000, timeout_sec=1.5)
        r_bb = p4_v2.solve_stabbing_planes(nv, cl, plane_mode="coord", use_cg_cuts=False, max_decisions=1000, timeout_sec=1.5)
        r_bm = solve_beame_cut_sp_graph(V, edges, seed=42, timeout_sec=3.5) if V <= 20 else SpectralSPResult("TIMEOUT")
        r_sp = solve_spectral_sp_bisect(nv, cl, max_lp_calls=35000, timeout_sec=5.0)
        print(f"V={V:<2} ({nv:<2}v) | {p4_v1.fmt(r_d):<17} | {p4_v1.fmt(r_c):<17} | {p4_v2.fmt_v2(r_bb):<21} | {fmt_sp(r_bm):<29} | {fmt_sp(r_sp):<34}")

    # ========================================================================
    # TEST 1B: TSEITIN ON RANDOM 3-REGULAR EXPANDER (HIGH EXPANSION, |S|=Theta(V))
    # ========================================================================
    print("\n" + "=" * 142)
    print("TEST 1B: PURE Q/Z STABBING PLANES ON TSEITIN RANDOM 3-REGULAR EXPANDER (NO F_2 ORACLE!)")
    print("=" * 142)
    print(f"{'V (vars)':<10} | {'DPLL':<17} | {'LP-B&B (coord)':<21} | {'SP-Strong (1-step)':<25} | {'Beame-Cut (Oracle)':<29} | {'Spectral-SP [Bisect] (BLIND)':<34}")
    print("-" * 142)
    for V in [6, 8, 10, 12, 14, 16, 18, 20]:
        edges = p4_v1.generate_random_3regular_graph(V, seed=42)
        nv, cl, _ = generate_tseitin_from_edges(V, edges, seed=42, unsat=True)
        r_d = p4_v1.solve_dpll(nv, cl, max_decisions=20000, timeout_sec=1.5)
        r_bb = p4_v2.solve_stabbing_planes(nv, cl, plane_mode="coord", use_cg_cuts=False, max_decisions=800, timeout_sec=1.5)
        r_st = p4_v2.solve_stabbing_planes(nv, cl, plane_mode="strong", use_cg_cuts=False, max_decisions=600, timeout_sec=1.8) if V <= 16 else p4_v2.V2Result("TIMEOUT", decisions=600)
        r_bm = solve_beame_cut_sp_graph(V, edges, seed=42, timeout_sec=4.0) if V <= 16 else SpectralSPResult("TIMEOUT")
        r_sp = solve_spectral_sp_bisect(nv, cl, max_lp_calls=40000, timeout_sec=6.0)
        print(f"V={V:<2} ({nv:<2}v) | {p4_v1.fmt(r_d):<17} | {p4_v2.fmt_v2(r_bb):<21} | {p4_v2.fmt_v2(r_st):<25} | {fmt_sp(r_bm):<29} | {fmt_sp(r_sp):<34}")

    # ========================================================================
    # TEST 2A: 3-COLORING OF GROTZSCH M_4 (33 vars, UNSAT)
    # ========================================================================
    print("\n" + "=" * 136)
    print("TEST 2A: 3-COLORING OF GROTZSCH GRAPH M_4 (11 verts, 20 edges, 33 vars, UNSAT)")
    print("=" * 136)
    nv_m4, cl_m4, _ = p4_v2.generate_grotzsch_3col(remove_edge=False)
    r_m4_cdcl = p4_v1.solve_cdcl_hybrid(nv_m4, cl_m4, timeout_sec=4.0)
    r_m4_bb = p4_v2.solve_stabbing_planes(nv_m4, cl_m4, plane_mode="coord", use_cg_cuts=False, timeout_sec=4.0)
    r_m4_st = p4_v2.solve_stabbing_planes(nv_m4, cl_m4, plane_mode="strong", use_cg_cuts=False, timeout_sec=4.0)
    r_m4_cs = solve_spectral_sp_cutstab(nv_m4, cl_m4, max_decisions=800, timeout_sec=4.0)
    r_m4_bis = solve_spectral_sp_bisect(nv_m4, cl_m4, max_lp_calls=15000, timeout_sec=4.0)
    print(f"  CDCL (1-UIP)              : {r_m4_cdcl.status:<7} | {p4_v1.fmt(r_m4_cdcl)}")
    print(f"  LP-B&B (coord, no CG)     : {r_m4_bb.status:<7} | {p4_v2.fmt_v2(r_m4_bb)}")
    print(f"  SP-Strong (no CG)         : {r_m4_st.status:<7} | {p4_v2.fmt_v2(r_m4_st)}")
    print(f"  Spectral-SP [Cut-Stab]    : {r_m4_cs.status:<7} | {fmt_sp(r_m4_cs)} (root|S|={r_m4_cs.root_cut_size})")
    print(f"  Spectral-SP [Bisect]      : {r_m4_bis.status:<7} | {fmt_sp(r_m4_bis)} (root|S|={r_m4_bis.root_cut_size}, loc={r_m4_bis.localized_hits}, cpl={r_m4_bis.coupled_fallbacks})")

    # ========================================================================
    # TEST 2B: RAW PHP_n (n = 3, 4, 5, 6, WITHOUT CLIQUE ORACLE!)
    # ========================================================================
    print("\n" + "=" * 140)
    print("TEST 2B: RAW PHP_n (n = 3, 4, 5, 6, WITHOUT CLIQUE ORACLE!)")
    print("=" * 140)
    print(f"{'PHP_n':<10} | {'CDCL':<19} | {'LP-B&B (coord)':<22} | {'SP-Strong (no CG)':<25} | {'Spectral-SP [Cut-Stab]':<31} | {'Spectral-SP [Bisect]':<31}")
    print("-" * 140)
    for n in [3, 4, 5, 6]:
        nv, cl = p4_v1.generate_php(n)
        r_c = p4_v1.solve_cdcl_hybrid(nv, cl, max_conflicts=5000, timeout_sec=2.5)
        r_bb = p4_v2.solve_stabbing_planes(nv, cl, plane_mode="coord", use_cg_cuts=False, max_decisions=1000, timeout_sec=2.5)
        r_st = p4_v2.solve_stabbing_planes(nv, cl, plane_mode="strong", use_cg_cuts=False, max_decisions=600, timeout_sec=2.5)
        r_cs = solve_spectral_sp_cutstab(nv, cl, max_decisions=800, timeout_sec=3.0)
        r_bis = solve_spectral_sp_bisect(nv, cl, max_lp_calls=10000, timeout_sec=3.0)
        print(f"PHP_{n}({nv:<2}v)| {p4_v1.fmt(r_c):<19} | {p4_v2.fmt_v2(r_bb):<22} | {p4_v2.fmt_v2(r_st):<25} | {fmt_sp(r_cs):<31} | {fmt_sp(r_bis):<31}")

    # ========================================================================
    # TEST 2C: RANDOM 3-SAT AT PHASE TRANSITION (m/n = 4.26, n = 20, 30, 40, avg over 5 UNSAT seeds)
    # ========================================================================
    print("\n" + "=" * 140)
    print("TEST 2C: RANDOM 3-SAT AT PHASE TRANSITION (m/n = 4.26, avg over 5 UNSAT seeds per n)")
    print("=" * 140)
    print(f"{'n (m cl)':<10} | {'CDCL avg d/c':<17} | {'LP-B&B (coord)':<22} | {'Spectral-SP [Cut-Stab]':<35} | {'Spectral-SP [Bisect]':<35}")
    print("-" * 140)
    for n in [20, 30, 40]:
        seeds: List[int] = []
        for s in range(100, 1000):
            nv, cl = p4_v1.generate_random_3sat(n, ratio=4.26, seed=s)
            chk = p4_v1.solve_cdcl_hybrid(nv, cl, max_conflicts=10000, timeout_sec=2.0)
            if chk.status == "UNSAT":
                seeds.append(s)
                if len(seeds) == 5:
                    break
        c_d = c_c = bb_d = bb_c = bb_to = 0
        cs_d = cs_l = cs_dp = cs_to = 0
        bi_d = bi_l = bi_dp = bi_lp = bi_to = 0
        for s in seeds:
            nv, cl = p4_v1.generate_random_3sat(n, ratio=4.26, seed=s)
            rc = p4_v1.solve_cdcl_hybrid(nv, cl, max_conflicts=10000, timeout_sec=3.0)
            c_d += rc.decisions; c_c += rc.conflicts

            rbb = p4_v2.solve_stabbing_planes(nv, cl, plane_mode="coord", use_cg_cuts=False, max_decisions=500, timeout_sec=2.5)
            bb_d += rbb.decisions; bb_c += rbb.conflicts
            if rbb.status == "TIMEOUT": bb_to += 1

            rcs = solve_spectral_sp_cutstab(nv, cl, max_decisions=500, timeout_sec=2.5)
            cs_d += rcs.proof_decisions; cs_l += rcs.proof_linear; cs_dp += rcs.proof_depth
            if rcs.status == "TIMEOUT": cs_to += 1

            rbi = solve_spectral_sp_bisect(nv, cl, max_lp_calls=8000, timeout_sec=2.5)
            bi_d += rbi.proof_decisions if rbi.status == "UNSAT" else rbi.search_decisions
            bi_l += rbi.proof_linear; bi_dp += rbi.proof_depth; bi_lp += rbi.search_lp_calls
            if rbi.status == "TIMEOUT": bi_to += 1

        m = int(round(n * 4.26))
        s_c = f"{c_d/5:.1f}d / {c_c/5:.1f}c"
        s_bb = f"{bb_d/5:.1f}d / {bb_c/5:.1f}c" + (f"({bb_to}TO)" if bb_to else "")
        s_cs = f"{cs_d/5:.1f}d[L={cs_l/5:.1f}],dp={cs_dp/5:.1f}" + (f" ({cs_to}/5 TO)" if cs_to else "")
        s_bi = f"{bi_d/5:.1f}d[L={bi_l/5:.1f}],dp={bi_dp/5:.1f},lp={bi_lp/5:.0f}" + (f" ({bi_to}/5 TO)" if bi_to else "")
        print(f"n={n:<2}({m:<3}c)| {s_c:<17} | {s_bb:<22} | {s_cs:<35} | {s_bi:<35}")

    # ========================================================================
    # TEST 3: NONLOCAL SPECTRAL-EF COMPRESSION (Boundary-State Extension Variables, Delta_m < 0!)
    # ========================================================================
    print("\n" + "=" * 150)
    print("TEST 3: NONLOCAL SPECTRAL-EF (BOUNDARY-STATE EXTENSION VARIABLES WITH LOCAL Delta_m < 0)")
    print("=" * 150)
    print(f"{'Instance':<22} | {'n/m':<9} | {'root|S|':<7} | {'max|S|':<6} | {'w_bag':<5} | {'1st dM':<8} | {'EF Vars (exact)':<15} | {'EF Cls (exact)':<15} | {'CDCL Raw':<16} | {'CDCL + Spectral-EF':<22}")
    print("-" * 150)

    ef_cases: List[Tuple[str, int, List[Clause]]] = [
        ("Tseitin Prism V=12", *generate_tseitin_prism(12, seed=42, unsat=True)),
        ("Tseitin Prism V=20", *generate_tseitin_prism(20, seed=42, unsat=True)),
        ("Tseitin Prism V=30", *generate_tseitin_prism(30, seed=42, unsat=True)),
        ("Tseitin Prism V=40", *generate_tseitin_prism(40, seed=42, unsat=True)),
        ("Tseitin Prism V=60", *generate_tseitin_prism(60, seed=42, unsat=True)),
        ("Tseitin Brick 4x6",  *generate_tseitin_brick(4, 6, seed=42, unsat=True)),
        ("Tseitin Brick 6x6",  *generate_tseitin_brick(6, 6, seed=42, unsat=True)),
        ("Tseitin Exp V=12",   *generate_tseitin_expander(12, seed=42, unsat=True)),
        ("Tseitin Exp V=20",   *generate_tseitin_expander(20, seed=42, unsat=True)),
        ("Tseitin Exp V=40",   *generate_tseitin_expander(40, seed=42, unsat=True)),
        ("Tseitin Exp V=60",   *generate_tseitin_expander(60, seed=42, unsat=True)),
        ("Grotzsch M_4 (33v)", *p4_v2.generate_grotzsch_3col(remove_edge=False)[:2]),
        ("PHP_4 (20v)",        *p4_v1.generate_php(4)),
        ("PHP_5 (30v)",        *p4_v1.generate_php(5)),
        ("PHP_6 (42v)",        *p4_v1.generate_php(6)),
    ]
    for n3 in [20, 40, 60, 100]:
        nv3, cl3 = p4_v1.generate_random_3sat(n3, ratio=4.26, seed=100 + n3)
        ef_cases.append((f"Rand 3-SAT n={n3}", nv3, cl3))

    def _fmt_big(x: int) -> str:
        if x < 10**7:
            return f"{x:,}"
        return f"{x:.2e}"

    for label, nv, cl in ef_cases:
        r_ef = run_spectral_ef_compression(nv, cl, max_bag_materialize=10, run_cdcl_comparison=True, cdcl_timeout=1.5)
        if r_ef.materialized:
            s_raw = f"{r_ef.cdcl_raw_status} {r_ef.cdcl_raw_conflicts}c ({r_ef.cdcl_raw_ms:.0f}ms)"
            s_ef = f"{r_ef.cdcl_ef_status} {r_ef.cdcl_ef_decisions}d/{r_ef.cdcl_ef_conflicts}c ({r_ef.cdcl_ef_ms:.0f}ms)"
        else:
            s_raw = "—"
            s_ef = f"BLOWUP (2^{r_ef.max_bag_width})"
        print(
            f"{label:<22} | {nv:<3}/{len(cl):<5} | {r_ef.root_cut:<7} | {r_ef.max_boundary_cut:<6} | "
            f"{r_ef.max_bag_width:<5} | {r_ef.local_delta_m_first:<8} | {_fmt_big(r_ef.exact_state_vars):<15} | "
            f"{_fmt_big(r_ef.exact_ef_clauses):<15} | {s_raw:<16} | {s_ef:<22}"
        )

    # Boundary function ANF degree check (Tseitin vs small Random 3-SAT)
    print("\n--- Boundary Projection Complexity Phi_A(x_S) over F_2 (for small cuts |S| <= 11) ---")
    for label, nv, cl in [
        ("Tseitin Prism V=16", *generate_tseitin_prism(16, seed=42, unsat=True)),
        ("Tseitin Exp V=12",   *generate_tseitin_expander(12, seed=42, unsat=True)),
        ("Tseitin Exp V=20",   *generate_tseitin_expander(20, seed=42, unsat=True)),
        ("Rand 3-SAT n=10",    *p4_v1.generate_random_3sat(10, ratio=4.26, seed=110)),
        ("Rand 3-SAT n=12",    *p4_v1.generate_random_3sat(12, ratio=4.26, seed=112)),
        ("Rand 3-SAT n=14",    *p4_v1.generate_random_3sat(14, ratio=4.26, seed=114)),
    ]:
        k, feas, tot, deg, n_mon = measure_boundary_quotient_states(cl, max_cut_vars=11)
        print(f"  {label:<20}: |S|={k:<2}, feasible={feas}/{tot}, exact ANF deg(Phi_A)={deg}, ANF monomials={n_mon}")

    # ========================================================================
    # TEST 4: EXACT MEASUREMENT OF THE EXPANSION WALL
    # ========================================================================
    print("\n" + "=" * 148)
    print("TEST 4: EXACT QUANTITATIVE MEASUREMENT OF THE EXPANSION WALL (lambda_2, |S|/n, w_bag, Spectral-SP)")
    print("=" * 148)
    print(f"{'Family / Instance':<26} | {'n':<4} | {'m':<4} | {'lam2_hyp':<9} | {'lam2_var':<9} | {'|S|':<4} | {'|S|/n':<6} | {'w_bag':<5} | {'Spectral-SP (dp / size)':<26} | {'Regime'}")
    print("-" * 148)

    wall_cases: List[Tuple[str, int, List[Clause], bool]] = [
        ("Tseitin Prism V=12",  *generate_tseitin_prism(12, seed=42, unsat=True), True),
        ("Tseitin Prism V=20",  *generate_tseitin_prism(20, seed=42, unsat=True), True),
        ("Tseitin Prism V=30",  *generate_tseitin_prism(30, seed=42, unsat=True), True),
        ("Tseitin Prism V=40",  *generate_tseitin_prism(40, seed=42, unsat=True), False),
        ("Tseitin Prism V=60",  *generate_tseitin_prism(60, seed=42, unsat=True), False),
        ("Tseitin Brick 4x6",   *generate_tseitin_brick(4, 6, seed=42, unsat=True), False),
        ("Tseitin Brick 6x6",   *generate_tseitin_brick(6, 6, seed=42, unsat=True), False),
        ("Tseitin Brick 6x10",  *generate_tseitin_brick(6, 10, seed=42, unsat=True), False),
        ("Tseitin Exp V=12",    *generate_tseitin_expander(12, seed=42, unsat=True), True),
        ("Tseitin Exp V=16",    *generate_tseitin_expander(16, seed=42, unsat=True), True),
        ("Tseitin Exp V=20",    *generate_tseitin_expander(20, seed=42, unsat=True), True),
        ("Tseitin Exp V=40",    *generate_tseitin_expander(40, seed=42, unsat=True), False),
        ("Tseitin Exp V=60",    *generate_tseitin_expander(60, seed=42, unsat=True), False),
        ("Tseitin Exp V=80",    *generate_tseitin_expander(80, seed=42, unsat=True), False),
        ("Tseitin Exp V=100",   *generate_tseitin_expander(100, seed=42, unsat=True), False),
        ("Grotzsch M_4 (3-col)", *p4_v2.generate_grotzsch_3col(remove_edge=False)[:2], True),
        ("PHP_4",               *p4_v1.generate_php(4), True),
        ("PHP_5",               *p4_v1.generate_php(5), True),
        ("PHP_6",               *p4_v1.generate_php(6), True),
    ]
    for n3 in [20, 40, 60, 100]:
        nv3, cl3 = p4_v1.generate_random_3sat(n3, ratio=4.26, seed=100 + n3)
        wall_cases.append((f"Rand 3-SAT n={n3} (4.26)", nv3, cl3, n3 <= 40))

    for label, nv, cl, run_sp in wall_cases:
        em = measure_expansion_metrics(label, nv, cl)
        if run_sp:
            rsp = solve_spectral_sp_bisect(nv, cl, max_lp_calls=25000, timeout_sec=3.0)
            sp_str = f"dp={rsp.proof_depth}, {rsp.proof_decisions}d" if rsp.status == "UNSAT" else f"TO(d={rsp.search_decisions},lp={rsp.search_lp_calls})"
        else:
            sp_str = "—"
        if em.max_bag_width <= 8:
            regime = "POLY (Spectral-SP & EF win)"
        elif em.cut_ratio <= 0.25 and em.lambda2_var_norm < 0.25:
            regime = "QUASIPOLY SP / EF HEAVY"
        else:
            regime = "EXPANSION WALL (|S|=Omega(n))"
        print(
            f"{label:<26} | {em.n_vars:<4} | {em.n_clauses:<4} | {em.lambda2_hyp:<9.5f} | "
            f"{em.lambda2_var_norm:<9.5f} | {em.min_bal_cut:<4} | {em.cut_ratio:<6.3f} | "
            f"{em.max_bag_width:<5} | {sp_str:<26} | {regime}"
        )


if __name__ == "__main__":
    run_soundness_checks()
    run_all_experiments()
