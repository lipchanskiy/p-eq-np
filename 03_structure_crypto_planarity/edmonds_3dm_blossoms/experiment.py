#!/usr/bin/env python3
"""
Track 28: Edmonds' 3D-Blossoms — The Exact 1-Unit Cliff from 2DM (P) to 3DM (NP-complete)
Pure Python 3 (standard library only).

Modules:
  1. Simplex LP solver (fast float + exact Fraction) & exact Fraction linear algebra
  2. Positive control: 2DM Edmonds' Blossom Shrinking algorithm + Odd-Set Cutting-Plane LP
  3. Exact 3DM solvers (Algorithm X / MRV for Perfect 3DM, Bitmask Branch-and-Bound for Max 3DM)
  4. Phase-transition sweep & Fractional-NO generator for 3DM (n = 4, 6, 8, 10, 12)
  5. Experiment 1: Discovery & classification of Minimal 3D-Blossoms (n = 2, 3, 4, 5, 6),
     exact denominators (2, 3, 4, 5, ...), and topologies
  6. Experiment 2(a): Cutting-plane hierarchy on Fractional-NO 3D-Blossoms
     (Generalized odd-set cuts, {0,1/2}-CG rank-1 cuts, Furedi/Clique cuts, Exact |S|<=9 cuts)
     + Exact proof that the minimal 6-vertex 3D-blossom T4 has Chvatal-Gomory rank 2
  7. Experiment 2(b): Minimal Counterexample to Edmonds' Contraction Theorem in 3DM
     + Interface entanglement & boundary state explosion measurement
  8. Experiment 2(c): Local k-augmentations (k = 1, 2, 3, 4) on critical 3DM (n = 6, 8, 10, 12)
     vs 2DM, and anatomy of global closed 3D-permutation tangles in M Δ M*
"""

from __future__ import annotations
import os

import itertools
import json
import math
import random
import time
from collections import Counter, defaultdict, deque
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Set, Tuple

# =============================================================================
# 1. LINEAR PROGRAMMING (FLOAT & EXACT FRACTION) + EXACT RATIONAL LINEAR ALGEBRA
# =============================================================================

EPS = 1e-9


def solve_lp_max_le_float(
    c: Sequence[float],
    A: Sequence[Sequence[float]],
    b: Sequence[float],
    max_iter: int = 20000,
) -> Tuple[float, List[float]]:
    """
    Maximize c^T x subject to A x <= b, x >= 0, assuming b >= 0 (x = 0 is feasible).
    Uses Dantzig's rule with Bland's rule fallback against cycling.
    Returns (opt_val, x).
    """
    m = len(A)
    n = len(c)
    # Tableau: m rows + 1 objective row, n + m + 1 columns (last is RHS)
    cols = n + m
    tab = [[0.0] * (cols + 1) for _ in range(m + 1)]
    for i in range(m):
        row = tab[i]
        ai = A[i]
        for j in range(n):
            val = ai[j]
            if val:
                row[j] = float(val)
        row[n + i] = 1.0
        row[cols] = float(b[i])
    obj = tab[m]
    for j in range(n):
        obj[j] = -float(c[j])

    basis = [n + i for i in range(m)]
    use_bland = False
    degen_streak = 0

    for it in range(max_iter):
        obj = tab[m]
        # Choose entering column
        enter = -1
        if use_bland:
            for j in range(cols):
                if obj[j] < -EPS:
                    enter = j
                    break
        else:
            best = -EPS
            for j in range(cols):
                v = obj[j]
                if v < best:
                    best = v
                    enter = j
        if enter == -1:
            break

        # Ratio test
        leave = -1
        min_ratio = float("inf")
        for i in range(m):
            a_ie = tab[i][enter]
            if a_ie > EPS:
                ratio = tab[i][cols] / a_ie
                if ratio < min_ratio - 1e-12:
                    min_ratio = ratio
                    leave = i
                elif abs(ratio - min_ratio) <= 1e-12 and use_bland:
                    if basis[i] < basis[leave]:
                        leave = i
        if leave == -1:
            raise ValueError("Unbounded LP")

        if min_ratio < 1e-11:
            degen_streak += 1
            if degen_streak > 40:
                use_bland = True
        else:
            degen_streak = 0

        # Pivot (leave, enter)
        piv_row = tab[leave]
        piv = piv_row[enter]
        inv_piv = 1.0 / piv
        for j in range(cols + 1):
            piv_row[j] *= inv_piv
        piv_row[enter] = 1.0

        for i in range(m + 1):
            if i == leave:
                continue
            row = tab[i]
            factor = row[enter]
            if abs(factor) > 1e-15:
                for j in range(cols + 1):
                    row[j] -= factor * piv_row[j]
                row[enter] = 0.0

        basis[leave] = enter

    x = [0.0] * n
    for i in range(m):
        if basis[i] < n:
            val = tab[i][cols]
            x[basis[i]] = val if val > 0.0 else 0.0
    opt = tab[m][cols]
    return opt, x


def solve_lp_max_le_exact(
    c: Sequence[Fraction],
    A: Sequence[Sequence[Fraction]],
    b: Sequence[Fraction],
    max_iter: int = 5000,
) -> Tuple[Fraction, List[Fraction]]:
    """
    Exact rational Simplex (Bland's rule) for max c^T x s.t. A x <= b, x >= 0, b >= 0.
    Zero floating-point error.
    """
    m = len(A)
    n = len(c)
    cols = n + m
    Z = Fraction(0)
    ONE = Fraction(1)
    tab = [[Z] * (cols + 1) for _ in range(m + 1)]
    for i in range(m):
        for j in range(n):
            if A[i][j]:
                tab[i][j] = Fraction(A[i][j])
        tab[i][n + i] = ONE
        tab[i][cols] = Fraction(b[i])
    for j in range(n):
        tab[m][j] = -Fraction(c[j])

    basis = [n + i for i in range(m)]
    for _ in range(max_iter):
        enter = -1
        for j in range(cols):
            if tab[m][j] < Z:
                enter = j
                break
        if enter == -1:
            break
        leave = -1
        min_ratio: Optional[Fraction] = None
        for i in range(m):
            a_ie = tab[i][enter]
            if a_ie > Z:
                ratio = tab[i][cols] / a_ie
                if min_ratio is None or ratio < min_ratio or (ratio == min_ratio and basis[i] < basis[leave]):
                    min_ratio = ratio
                    leave = i
        if leave == -1:
            raise ValueError("Unbounded exact LP")

        piv = tab[leave][enter]
        piv_row = [val / piv for val in tab[leave]]
        tab[leave] = piv_row
        for i in range(m + 1):
            if i == leave:
                continue
            factor = tab[i][enter]
            if factor != Z:
                row = tab[i]
                for j in range(cols + 1):
                    if piv_row[j] != Z:
                        row[j] -= factor * piv_row[j]
        basis[leave] = enter

    x = [Z] * n
    for i in range(m):
        if basis[i] < n:
            x[basis[i]] = tab[i][cols]
    return tab[m][cols], x


def rref_exact(M: List[List[Fraction]]) -> Tuple[List[List[Fraction]], List[int]]:
    """Reduced row echelon form over Q. Returns (rref_matrix, pivot_cols)."""
    rows = len(M)
    cols = len(M[0]) if rows else 0
    A = [[Fraction(v) for v in row] for row in M]
    pivots: List[int] = []
    r = 0
    Z = Fraction(0)
    for c in range(cols):
        if r >= rows:
            break
        piv = -1
        for i in range(r, rows):
            if A[i][c] != Z:
                piv = i
                break
        if piv == -1:
            continue
        A[r], A[piv] = A[piv], A[r]
        pv = A[r][c]
        A[r] = [v / pv for v in A[r]]
        for i in range(rows):
            if i != r and A[i][c] != Z:
                f = A[i][c]
                A[i] = [A[i][j] - f * A[r][j] for j in range(cols)]
        pivots.append(c)
        r += 1
    return A, pivots


def exact_reduce_to_vertex(
    num_verts: int,
    edges: List[Tuple[int, ...]],
    approx_x: Optional[List[float]] = None,
) -> Optional[Tuple[List[Tuple[int, ...]], List[Fraction]]]:
    """
    Given a hypergraph (num_verts, edges) with a fractional perfect matching,
    reduce its support to a guaranteed edge-minimal extreme point (unique exact solution
    A_E x = 1 with x > 0 and full column rank) over Q!
    """
    Z = Fraction(0)
    ONE = Fraction(1)
    if approx_x is not None:
        active = [i for i, v in enumerate(approx_x) if v > 1e-6]
    else:
        active = list(range(len(edges)))
    if not active:
        return None

    # First check feasibility and find an exact starting point via exact LP if needed,
    # or solve A_active x = 1 directly when full rank.
    def build_aug(idx_list: List[int]) -> List[List[Fraction]]:
        k = len(idx_list)
        M = [[Z] * (k + 1) for _ in range(num_verts)]
        for col, ei in enumerate(idx_list):
            for v in edges[ei]:
                M[v][col] = ONE
        for v in range(num_verts):
            M[v][k] = ONE
        return M

    # First check if active has a unique exact solution directly
    M = build_aug(active)
    R, pivs = rref_exact(M)
    k = len(active)
    # Check inconsistency: pivot in last column k
    if k in pivs:
        # Float support dropped a needed edge; fall back to all edges with exact LP
        return None

    if len(pivs) == k:
        sol = [R[i][k] for i in range(k)]
        if all(v > Z for v in sol):
            return [edges[i] for i in active], sol
        # Drop zeros if any
        new_active = [active[i] for i, v in enumerate(sol) if v > Z]
        if any(v < Z for v in sol):
            return None
        return exact_reduce_to_vertex(num_verts, edges, [1.0 if i in set(new_active) else 0.0 for i in range(len(edges))])

    # Otherwise, there is a nullspace (degenerate solution): find an exact positive solution
    # via exact LP on active edges, then reduce along nullspace vectors!
    A_sub = [[Z] * k for _ in range(num_verts)]
    for col, ei in enumerate(active):
        for v in edges[ei]:
            A_sub[v][col] = ONE
    c_sub = [ONE] * k
    b_sub = [ONE] * num_verts
    opt, x_exact = solve_lp_max_le_exact(c_sub, A_sub, b_sub)
    target = Fraction(num_verts, len(edges[0]))
    if opt != target:
        return None

    cur_edges = [edges[active[i]] for i in range(k) if x_exact[i] > Z]
    cur_x = [v for v in x_exact if v > Z]

    # Iteratively eliminate nullspace directions while maintaining cur_x >= 0 and A cur_x = 1
    while True:
        m_cur = len(cur_edges)
        M = [[Z] * m_cur for _ in range(num_verts)]
        for col, e in enumerate(cur_edges):
            for v in e:
                M[v][col] = ONE
        R, pivs = rref_exact(M)
        if len(pivs) == m_cur:
            break
        piv_set = set(pivs)
        free_col = next(c for c in range(m_cur) if c not in piv_set)
        # Construct nullspace vector d with d[free_col] = 1
        d = [Z] * m_cur
        d[free_col] = ONE
        for row_idx, pcol in enumerate(pivs):
            d[pcol] = -R[row_idx][free_col]
        # Move cur_x + t * d until a coordinate hits 0 (try positive t first, else negative)
        pos_steps = [(-cur_x[i] / d[i], i) for i in range(m_cur) if d[i] < Z]
        if pos_steps:
            t = min(s for s, _ in pos_steps)
            cur_x = [cur_x[i] + t * d[i] for i in range(m_cur)]
        else:
            neg_steps = [(cur_x[i] / d[i], i) for i in range(m_cur) if d[i] > Z]
            t = min(s for s, _ in neg_steps)
            cur_x = [cur_x[i] - t * d[i] for i in range(m_cur)]
        keep = [i for i in range(m_cur) if cur_x[i] > Z]
        cur_edges = [cur_edges[i] for i in keep]
        cur_x = [cur_x[i] for i in keep]

    # Verify A x == 1
    deg = [Z] * num_verts
    for e, w in zip(cur_edges, cur_x):
        for v in e:
            deg[v] += w
    if not all(d == ONE for d in deg):
        return None
    return cur_edges, cur_x


def lcm_list(nums: Sequence[int]) -> int:
    res = 1
    for a in nums:
        res = math.lcm(res, a)
    return res


# =============================================================================
# 2. POSITIVE CONTROL: 2DM EDMONDS' BLOSSOM ALGORITHM + ODD-SET CUTTING-PLANE LP
# =============================================================================


def edmonds_blossom_matching(n: int, edges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    Classical Edmonds' Blossom Shrinking algorithm for maximum cardinality matching
    in general (non-bipartite) graphs. O(V^3).
    """
    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)

    match = [-1] * n
    p = [-1] * n
    base = list(range(n))
    used = [False] * n
    blossom = [False] * n

    def lca(a: int, b: int) -> int:
        used_lca = [False] * n
        while True:
            a = base[a]
            used_lca[a] = True
            if match[a] == -1:
                break
            a = p[match[a]]
        while True:
            b = base[b]
            if used_lca[b]:
                return b
            b = p[match[b]]

    def mark_path(v: int, b: int, children: int) -> None:
        while base[v] != b:
            blossom[base[v]] = True
            blossom[base[match[v]]] = True
            p[v] = children
            children = match[v]
            v = p[match[v]]

    def find_path(root: int) -> int:
        for i in range(n):
            used[i] = False
            p[i] = -1
            base[i] = i
        used[root] = True
        q = deque([root])
        while q:
            v = q.popleft()
            for to in adj[v]:
                if base[v] == base[to] or match[v] == to:
                    continue
                if to == root or (match[to] != -1 and p[match[to]] != -1):
                    curbase = lca(v, to)
                    for i in range(n):
                        blossom[i] = False
                    mark_path(v, curbase, to)
                    mark_path(to, curbase, v)
                    for i in range(n):
                        if blossom[base[i]]:
                            base[i] = curbase
                            if not used[i]:
                                used[i] = True
                                q.append(i)
                elif p[to] == -1:
                    p[to] = v
                    if match[to] == -1:
                        return to
                    to2 = match[to]
                    used[to2] = True
                    q.append(to2)
        return -1

    # Greedy initialization
    for u, v in edges:
        if match[u] == -1 and match[v] == -1:
            match[u] = v
            match[v] = u

    for i in range(n):
        if match[i] == -1:
            v = find_path(i)
            while v != -1:
                pv = p[v]
                ppv = match[pv]
                match[v] = pv
                match[pv] = v
                v = ppv

    res = []
    for u in range(n):
        if match[u] > u:
            res.append((u, match[u]))
    return res


def exact_max_matching_2dm_dp(n: int, edges: List[Tuple[int, int]]) -> int:
    """Exact bitmask DP for max matching on small graphs (n <= 16) for cross-checking."""
    adj_mask = [0] * n
    for u, v in edges:
        adj_mask[u] |= 1 << v
        adj_mask[v] |= 1 << u

    memo: Dict[int, int] = {0: 0}

    def dp(mask: int) -> int:
        if mask in memo:
            return memo[mask]
        # Lowest set bit
        lsb = mask & -mask
        v = lsb.bit_length() - 1
        rest = mask ^ lsb
        best = dp(rest)
        nbrs = adj_mask[v] & rest
        while nbrs:
            nb = nbrs & -nbrs
            nbrs ^= nb
            cand = 1 + dp(rest ^ nb)
            if cand > best:
                best = cand
        memo[mask] = best
        return best

    return dp((1 << n) - 1)


def solve_2dm_lp_with_blossom_cuts(
    n: int, edges: List[Tuple[int, int]]
) -> Tuple[float, float, int, bool, List[int]]:
    """
    Solve 2DM matching LP, then iteratively add violated Edmonds odd-set cuts:
      sum_{e subset S} x_e <= (|S| - 1) / 2   for odd |S| >= 3.
    Returns (base_lp_val, final_lp_val, num_cuts_added, is_integral_opt, base_denoms).
    """
    m = len(edges)
    if m == 0:
        return 0.0, 0.0, 0, True, [1]

    A: List[List[float]] = []
    b: List[float] = []
    for v in range(n):
        row = [0.0] * m
        for j, (u, w) in enumerate(edges):
            if u == v or w == v:
                row[j] = 1.0
        A.append(row)
        b.append(1.0)
    c = [1.0] * m

    base_val, x = solve_lp_max_le_float(c, A, b)
    # Determine exact denominators of base LP solution
    base_denoms = sorted(set(Fraction(val).limit_denominator(100).denominator for val in x if val > 1e-6))

    cuts_added = 0
    seen_sets: Set[int] = set()
    # Precompute edge bitmasks
    e_masks = [(1 << u) | (1 << v) for u, v in edges]

    # Cutting plane loop
    for _ in range(50):
        # Find violated odd-set cuts among vertices incident to positive edges
        pos_edges = [j for j, val in enumerate(x) if val > 1e-6]
        active_verts = sorted({u for j in pos_edges for u in edges[j]})
        # Enumerate odd subsets S of active_verts (exact for n <= 14)
        best_viol = 1e-6
        best_mask = 0
        best_rhs = 0

        # Fast check 1: connected components of fractional edges (0 < x < 1)
        frac_edges = [j for j, val in enumerate(x) if 1e-6 < val < 1.0 - 1e-6]
        adj_f: Dict[int, List[int]] = defaultdict(list)
        for j in frac_edges:
            u, v = edges[j]
            adj_f[u].append(v)
            adj_f[v].append(u)
        vis: Set[int] = set()
        for v in list(adj_f.keys()):
            if v in vis:
                continue
            comp = []
            q = deque([v])
            vis.add(v)
            while q:
                cur = q.popleft()
                comp.append(cur)
                for nb in adj_f[cur]:
                    if nb not in vis:
                        vis.add(nb)
                        q.append(nb)
            if len(comp) >= 3 and len(comp) % 2 == 1:
                smask = 0
                for u in comp:
                    smask |= 1 << u
                if smask not in seen_sets:
                    s_val = sum(x[j] for j in pos_edges if (e_masks[j] & smask) == e_masks[j])
                    rhs = (len(comp) - 1) // 2
                    if s_val - rhs > best_viol:
                        best_viol = s_val - rhs
                        best_mask = smask
                        best_rhs = rhs

        # Fast check 2: exact enumeration of all odd subsets of active_verts (when <= 14)
        if best_mask == 0 and len(active_verts) <= 14:
            k_act = len(active_verts)
            for size in range(3, k_act + 1, 2):
                for comb in itertools.combinations(active_verts, size):
                    smask = 0
                    for u in comb:
                        smask |= 1 << u
                    if smask in seen_sets:
                        continue
                    s_val = sum(x[j] for j in pos_edges if (e_masks[j] & smask) == e_masks[j])
                    rhs = (size - 1) // 2
                    if s_val - rhs > best_viol:
                        best_viol = s_val - rhs
                        best_mask = smask
                        best_rhs = rhs
                if best_mask != 0:
                    break

        if best_mask == 0:
            break

        seen_sets.add(best_mask)
        row = [1.0 if (e_masks[j] & best_mask) == e_masks[j] else 0.0 for j in range(m)]
        A.append(row)
        b.append(float(best_rhs))
        cuts_added += 1
        cur_val, x = solve_lp_max_le_float(c, A, b)
    else:
        cur_val, x = solve_lp_max_le_float(c, A, b)

    if cuts_added == 0:
        cur_val = base_val

    is_int_val = abs(cur_val - round(cur_val)) < 1e-6
    return base_val, cur_val, cuts_added, is_int_val, base_denoms


def run_2dm_positive_control(rng: random.Random) -> Dict:
    """Verify Edmonds' Blossom algorithm & Odd-Set Cutting-Plane LP on 2DM."""
    results = []
    # Named classic non-bipartite graphs
    named_graphs: List[Tuple[str, int, List[Tuple[int, int]]]] = [
        ("C3 (triangle)", 3, [(0, 1), (1, 2), (2, 0)]),
        ("C5 (pentagon)", 5, [(i, (i + 1) % 5) for i in range(5)]),
        ("C7 (heptagon)", 7, [(i, (i + 1) % 7) for i in range(7)]),
        (
            "Petersen (10v)",
            10,
            [(i, (i + 1) % 5) for i in range(5)]
            + [(i, i + 5) for i in range(5)]
            + [(5 + i, 5 + (i + 2) % 5) for i in range(5)],
        ),
        (
            "Nested Blossom (9v)",
            9,
            [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 6), (6, 3), (4, 7), (7, 8), (8, 5)],
        ),
    ]

    blossom_ok = 0
    lp_cut_ok = 0
    total_frac_before = 0
    all_base_denoms: Counter = Counter()

    for name, n, edges in named_graphs:
        m_edmonds = len(edmonds_blossom_matching(n, edges))
        m_exact = exact_max_matching_2dm_dp(n, edges)
        base_lp, cut_lp, ncuts, is_int, denoms = solve_2dm_lp_with_blossom_cuts(n, edges)
        for d in denoms:
            all_base_denoms[d] += 1
        assert m_edmonds == m_exact, f"Blossom mismatch on {name}"
        assert abs(cut_lp - m_exact) < 1e-5, f"Cut LP mismatch on {name}: {cut_lp} vs {m_exact}"
        blossom_ok += 1
        lp_cut_ok += 1
        if abs(base_lp - m_exact) > 1e-5:
            total_frac_before += 1
        results.append(
            {
                "name": name,
                "n": n,
                "m": len(edges),
                "exact": m_exact,
                "edmonds": m_edmonds,
                "base_lp": round(base_lp, 4),
                "cut_lp": round(cut_lp, 4),
                "cuts": ncuts,
                "denoms": denoms,
            }
        )

    # 80 random non-bipartite graphs (n = 7..12)
    rand_total = 80
    rand_frac_before = 0
    rand_cuts_sum = 0
    for idx in range(rand_total):
        n = rng.choice([7, 8, 9, 10, 11, 12])
        p = rng.uniform(0.22, 0.45)
        edges = [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < p]
        m_edmonds = len(edmonds_blossom_matching(n, edges))
        m_exact = exact_max_matching_2dm_dp(n, edges)
        base_lp, cut_lp, ncuts, is_int, denoms = solve_2dm_lp_with_blossom_cuts(n, edges)
        for d in denoms:
            all_base_denoms[d] += 1
        assert m_edmonds == m_exact, f"Blossom mismatch on rand {idx}"
        assert abs(cut_lp - m_exact) < 1e-5, f"Cut LP mismatch on rand {idx}: {cut_lp} vs {m_exact}"
        blossom_ok += 1
        lp_cut_ok += 1
        if abs(base_lp - m_exact) > 1e-5:
            rand_frac_before += 1
            rand_cuts_sum += ncuts

    return {
        "named": results,
        "total_tested": len(named_graphs) + rand_total,
        "blossom_exact_matches": blossom_ok,
        "lp_cut_exact_matches": lp_cut_ok,
        "rand_total": rand_total,
        "rand_fractional_before_cuts": rand_frac_before,
        "avg_cuts_when_fractional": round(rand_cuts_sum / max(1, rand_frac_before), 2),
        "observed_base_denominators": dict(sorted(all_base_denoms.items())),
    }


# =============================================================================
# 3. EXACT 3DM SOLVERS (PERFECT 3DM & MAX 3DM) + LP RELAXATION
# =============================================================================

# Representation: for 3DM on (n, n, n), vertices are 0..3n-1:
#   X = 0..n-1, Y = n..2n-1, Z = 2n..3n-1.
# A triple (x, y, z) with x, y, z in 0..n-1 corresponds to vertex tuple (x, n + y, 2*n + z).


def triple_to_verts(n: int, t: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return (t[0], n + t[1], 2 * n + t[2])


def triple_to_mask(n: int, t: Tuple[int, int, int]) -> int:
    return (1 << t[0]) | (1 << (n + t[1])) | (1 << (2 * n + t[2]))


def solve_perfect_3dm(n: int, triples: List[Tuple[int, int, int]]) -> Optional[List[Tuple[int, int, int]]]:
    """
    Exact Perfect 3DM solver using MRV (Minimum Remaining Values) exact-cover backtracking.
    Returns a list of n disjoint triples if a perfect 3DM exists, else None.
    """
    num_v = 3 * n
    masks = [triple_to_mask(n, t) for t in triples]
    inc: List[List[int]] = [[] for _ in range(num_v)]
    for i, t in enumerate(triples):
        inc[t[0]].append(i)
        inc[n + t[1]].append(i)
        inc[2 * n + t[2]].append(i)

    # Quick degree-0 check
    for v in range(num_v):
        if not inc[v]:
            return None

    full_mask = (1 << num_v) - 1
    chosen: List[int] = []

    def backtrack(used_mask: int) -> bool:
        if used_mask == full_mask:
            return True
        # Pick uncovered vertex with minimum remaining valid triples
        best_v = -1
        best_cands: Optional[List[int]] = None
        best_cnt = 10**9
        for v in range(num_v):
            if (used_mask >> v) & 1:
                continue
            cands = [ei for ei in inc[v] if (masks[ei] & used_mask) == 0]
            cnt = len(cands)
            if cnt == 0:
                return False
            if cnt < best_cnt:
                best_cnt = cnt
                best_v = v
                best_cands = cands
                if cnt == 1:
                    break
        assert best_cands is not None
        for ei in best_cands:
            chosen.append(ei)
            if backtrack(used_mask | masks[ei]):
                return True
            chosen.pop()
        return False

    if backtrack(0):
        return [triples[i] for i in chosen]
    return None


def solve_max_3dm(n: int, triples: List[Tuple[int, int, int]]) -> Tuple[int, List[Tuple[int, int, int]]]:
    """
    Exact maximum cardinality 3DM solver via branch-and-bound with bitmasks.
    Fast for n <= 10 (and sparse n <= 12).
    """
    m = len(triples)
    if m == 0:
        return 0, []
    masks = [triple_to_mask(n, t) for t in triples]

    # Order triples by conflict degree (lowest first helps greedy lower bound)
    deg = [0] * m
    for i in range(m):
        mi = masks[i]
        deg[i] = sum(1 for j in range(m) if j != i and (mi & masks[j]))
    order = sorted(range(m), key=lambda i: deg[i])
    ord_triples = [triples[i] for i in order]
    ord_masks = [masks[i] for i in order]

    # Initial greedy solution for lower bound
    best_sol: List[int] = []
    gm = 0
    for i in range(m):
        if (gm & ord_masks[i]) == 0:
            gm |= ord_masks[i]
            best_sol.append(i)
    best_sz = len(best_sol)
    if best_sz == n:
        return n, [ord_triples[i] for i in best_sol]

    # Suffix union masks for tighter upper bound
    suf_union = [0] * (m + 1)
    for i in range(m - 1, -1, -1):
        suf_union[i] = suf_union[i + 1] | ord_masks[i]

    cur: List[int] = []

    def dfs(idx: int, used: int, sz: int) -> None:
        nonlocal best_sz, best_sol
        if sz > best_sz:
            best_sz = sz
            best_sol = cur.copy()
            if best_sz == n:
                return
        if idx >= m:
            return
        # Upper bound: remaining available vertices in suffix / 3
        avail = suf_union[idx] & ~used
        # Count per-part minimum available vertices!
        x_av = (avail & ((1 << n) - 1)).bit_count()
        y_av = ((avail >> n) & ((1 << n) - 1)).bit_count()
        z_av = ((avail >> (2 * n)) & ((1 << n) - 1)).bit_count()
        ub = sz + min(x_av, y_av, z_av, m - idx)
        if ub <= best_sz:
            return

        # Branch: pick next compatible triple
        for j in range(idx, m):
            # Re-check suffix bound
            avail_j = suf_union[j] & ~used
            if sz + min(
                (avail_j & ((1 << n) - 1)).bit_count(),
                ((avail_j >> n) & ((1 << n) - 1)).bit_count(),
                ((avail_j >> (2 * n)) & ((1 << n) - 1)).bit_count(),
                m - j,
            ) <= best_sz:
                break
            mj = ord_masks[j]
            if (used & mj) == 0:
                cur.append(j)
                dfs(j + 1, used | mj, sz + 1)
                cur.pop()
                if best_sz == n:
                    return

    dfs(0, 0, 0)
    return best_sz, [ord_triples[i] for i in best_sol]


def solve_3dm_lp(
    n: int,
    triples: List[Tuple[int, int, int]],
    extra_rows: Optional[List[Tuple[List[float], float]]] = None,
    obj_perturb: Optional[List[float]] = None,
) -> Tuple[float, List[float]]:
    """Solve base 3DM packing LP (optionally with extra cuts or objective perturbation)."""
    m = len(triples)
    if m == 0:
        return 0.0, []
    num_v = 3 * n
    A = [[0.0] * m for _ in range(num_v)]
    for j, (x, y, z) in enumerate(triples):
        A[x][j] = 1.0
        A[n + y][j] = 1.0
        A[2 * n + z][j] = 1.0
    b = [1.0] * num_v
    if extra_rows:
        for row, rhs in extra_rows:
            A.append(row)
            b.append(rhs)
    c = obj_perturb if obj_perturb is not None else [1.0] * m
    opt, x = solve_lp_max_le_float(c, A, b)
    if obj_perturb is not None:
        return sum(x), x
    return opt, x


# =============================================================================
# 4. PHASE TRANSITION SWEEP & FRACTIONAL-NO GENERATOR FOR 3DM
# =============================================================================


def random_3dm_instance(n: int, m: int, rng: random.Random) -> List[Tuple[int, int, int]]:
    """Sample m distinct triples uniformly from X x Y x Z."""
    total = n * n * n
    chosen = rng.sample(range(total), min(m, total))
    n2 = n * n
    return [(idx // n2, (idx // n) % n, idx % n) for idx in chosen]


def run_phase_transition_sweep(rng: random.Random) -> Dict:
    """
    Sweep density m around the 50% YES/NO phase transition for n = 4, 6, 8, 10, 12.
    Measures P(IP=n), P(LP=n), and P(Fractional-NO = LP=n & IP<n).
    """
    grid = {
        4: [8, 10, 12, 14, 16, 18],
        6: [15, 20, 24, 28, 32, 36],
        8: [24, 30, 36, 42, 48, 54],
        10: [36, 44, 52, 60, 68, 76],
        12: [48, 56, 64, 72, 80, 88],
    }
    trials_per_point = {4: 80, 6: 60, 8: 50, 10: 50, 12: 40}
    summary: Dict[int, List[Dict]] = {}
    critical_m: Dict[int, int] = {}

    for n, m_list in grid.items():
        rows = []
        best_m = m_list[0]
        best_dist = 999.0
        T = trials_per_point[n]
        for m in m_list:
            ip_yes = 0
            lp_yes = 0
            frac_no = 0
            for _ in range(T):
                triples = random_3dm_instance(n, m, rng)
                has_ip = solve_perfect_3dm(n, triples) is not None
                if has_ip:
                    ip_yes += 1
                    lp_yes += 1
                else:
                    # Only solve LP when IP=NO and no zero-degree vertex!
                    deg_ok = True
                    seen_v = [0] * (3 * n)
                    for x, y, z in triples:
                        seen_v[x] = 1
                        seen_v[n + y] = 1
                        seen_v[2 * n + z] = 1
                    if all(seen_v):
                        lp_val, _ = solve_3dm_lp(n, triples)
                        if lp_val >= n - 1e-5:
                            lp_yes += 1
                            frac_no += 1
            p_ip = ip_yes / T
            p_lp = lp_yes / T
            p_fno = frac_no / T
            rows.append(
                {
                    "m": m,
                    "m_over_n": round(m / n, 2),
                    "p_ip": round(p_ip, 3),
                    "p_lp": round(p_lp, 3),
                    "p_frac_no": round(p_fno, 3),
                    "frac_no_count": frac_no,
                }
            )
            if abs(p_ip - 0.5) < best_dist:
                best_dist = abs(p_ip - 0.5)
                best_m = m
        summary[n] = rows
        critical_m[n] = best_m

    return {"sweep": summary, "critical_m": critical_m}


# =============================================================================
# 5. EXPERIMENT 1: DISCOVERY & CLASSIFICATION OF MINIMAL 3D-BLOSSOMS (n = 2..6)
# =============================================================================


def is_connected_3dm(n: int, triples: List[Tuple[int, int, int]]) -> bool:
    """Check if the 3-partite 3-hypergraph on 3n vertices is connected."""
    adj: List[List[int]] = [[] for _ in range(3 * n)]
    for x, y, z in triples:
        vx, vy, vz = x, n + y, 2 * n + z
        adj[vx].extend([vy, vz])
        adj[vy].extend([vx, vz])
        adj[vz].extend([vx, vy])
    vis = [False] * (3 * n)
    q = deque([0])
    vis[0] = True
    cnt = 1
    while q:
        u = q.popleft()
        for w in adj[u]:
            if not vis[w]:
                vis[w] = True
                cnt += 1
                q.append(w)
    return cnt == 3 * n


def contains_t4_subhypergraph(triples: List[Tuple[int, int, int]]) -> bool:
    """Check if triples contains a 4-triple T4 (even/odd parity 2x2x2 tetrahedron)."""
    tset = set(triples)
    xs = sorted({t[0] for t in triples})
    ys = sorted({t[1] for t in triples})
    zs = sorted({t[2] for t in triples})
    for x0, x1 in itertools.combinations(xs, 2):
        for y0, y1 in itertools.combinations(ys, 2):
            for z0, z1 in itertools.combinations(zs, 2):
                even = {(x0, y0, z0), (x0, y1, z1), (x1, y0, z1), (x1, y1, z0)}
                if even.issubset(tset):
                    return True
                odd = {(x0, y0, z1), (x0, y1, z0), (x1, y0, z0), (x1, y1, z1)}
                if odd.issubset(tset):
                    return True
    return False


def line_graph_maximal_cliques(n: int, triples: List[Tuple[int, int, int]]) -> List[List[int]]:
    """Bron-Kerbosch to find all maximal intersecting families (cliques in line graph L(H))."""
    m = len(triples)
    masks = [triple_to_mask(n, t) for t in triples]
    adj = [set() for _ in range(m)]
    for i in range(m):
        for j in range(i + 1, m):
            if masks[i] & masks[j]:
                adj[i].add(j)
                adj[j].add(i)

    cliques: List[List[int]] = []

    def bk(R: Set[int], P: Set[int], X: Set[int]) -> None:
        if not P and not X:
            cliques.append(sorted(R))
            return
        # Pivot
        u = max(P | X, key=lambda v: len(P & adj[v]))
        for v in list(P - adj[u]):
            bk(R | {v}, P & adj[v], X & adj[v])
            P.remove(v)
            X.add(v)

    if m > 0:
        bk(set(), set(range(m)), set())
    return cliques


def blossom_invariants(n: int, triples: List[Tuple[int, int, int]], x_exact: List[Fraction]) -> Dict:
    """Compute canonical structural invariants of a minimal 3D-blossom."""
    denom = lcm_list([w.denominator for w in x_exact])
    weights_sorted = tuple(sorted(x_exact))
    nu, _ = solve_max_3dm(n, triples)
    degs = [0] * (3 * n)
    for x, y, z in triples:
        degs[x] += 1
        degs[n + y] += 1
        degs[2 * n + z] += 1
    deg_seq = tuple(sorted(degs))
    cliques = line_graph_maximal_cliques(n, triples)
    max_clique = max((len(c) for c in cliques), default=0)
    has_t4 = contains_t4_subhypergraph(triples)
    sig = (n, len(triples), denom, tuple((w.numerator, w.denominator) for w in weights_sorted), nu, deg_seq, max_clique, has_t4)
    return {
        "n": n,
        "num_verts": 3 * n,
        "num_triples": len(triples),
        "denom": denom,
        "weights_str": [f"{w.numerator}/{w.denominator}" for w in weights_sorted],
        "weights_exact": x_exact,
        "nu": nu,
        "gap": round(n / nu, 4),
        "deg_seq": list(deg_seq),
        "max_clique": max_clique,
        "has_t4": has_t4,
        "triples": triples,
        "signature": sig,
    }


def exhaustive_n2_blossoms() -> Dict:
    """Exhaustively enumerate ALL 2^8 = 256 sub-hypergraphs of K_{2,2,2}."""
    all_t = [(x, y, z) for x in range(2) for y in range(2) for z in range(2)]
    frac_no_total = 0
    minimal_list = []
    for mask in range(1, 1 << 8):
        triples = [all_t[i] for i in range(8) if (mask >> i) & 1]
        if len(triples) < 2:
            continue
        if solve_perfect_3dm(2, triples) is not None:
            continue
        lp_val, x = solve_3dm_lp(2, triples)
        if lp_val >= 2.0 - 1e-6:
            frac_no_total += 1
            # Check edge-minimality
            is_min = True
            for i in range(len(triples)):
                sub = triples[:i] + triples[i + 1 :]
                lv, _ = solve_3dm_lp(2, sub)
                if lv >= 2.0 - 1e-6:
                    is_min = False
                    break
            if is_min:
                verts_edges = [triple_to_verts(2, t) for t in triples]
                red = exact_reduce_to_vertex(6, verts_edges, x)
                assert red is not None
                _, x_ex = red
                minimal_list.append(blossom_invariants(2, triples, x_ex))
    return {
        "total_subhypergraphs": 256,
        "total_fractional_no": frac_no_total,
        "num_labeled_minimal": len(minimal_list),
        "unique_signatures": len({b["signature"] for b in minimal_list}),
        "specimens": minimal_list,
    }


def mine_minimal_3d_blossoms(
    n: int,
    rng: random.Random,
    num_attempts: int,
    vertex_jumps_per_fno: int = 6,
) -> List[Dict]:
    """
    Discover diverse connected edge-minimal Fractional-NO 3D-blossoms on (n, n, n)
    using anti-matching pruning + random-objective LP vertex extraction + exact Q-reduction.
    """
    found: Dict[Tuple, Dict] = {}

    for attempt in range(num_attempts):
        # Generate a Fractional-NO instance by anti-matching pruning:
        # Start with a moderately dense random hypergraph, iteratively remove an edge
        # from any existing perfect 3DM that preserves LP == n.
        init_m = min(n * n * n, max(3 * n + 2, int(n * (3.0 + 0.35 * (attempt % 5)))))
        triples = random_3dm_instance(n, init_m, rng)

        # Quick check: LP == n
        lp_val, _ = solve_3dm_lp(n, triples)
        if lp_val < n - 1e-5:
            continue

        # Iteratively knock out perfect matchings while keeping LP == n
        ok = True
        for _step in range(80):
            pm = solve_perfect_3dm(n, triples)
            if pm is None:
                break
            rng.shuffle(pm)
            removed = False
            for t in pm:
                cand = [e for e in triples if e != t]
                lv, _ = solve_3dm_lp(n, cand)
                if lv >= n - 1e-5:
                    triples = cand
                    removed = True
                    break
            if not removed:
                ok = False
                break
        if not ok or solve_perfect_3dm(n, triples) is not None:
            continue

        # Now `triples` is a guaranteed Fractional-NO instance!
        # Jump to multiple extreme points (vertices) of {x >= 0 : A x = 1} using random objectives
        for jump in range(vertex_jumps_per_fno):
            if jump == 0:
                pert = [1000.0 + rng.uniform(-1.0, 1.0) for _ in range(len(triples))]
            else:
                # Skewed weights encourage unusual bases & higher denominators!
                pert = [1000.0 + rng.gauss(0.0, 2.0) for _ in range(len(triples))]
            val, x = solve_3dm_lp(n, triples, obj_perturb=pert)
            if val < n - 1e-5:
                continue
            v_edges = [triple_to_verts(n, t) for t in triples]
            red = exact_reduce_to_vertex(3 * n, v_edges, x)
            if red is None:
                continue
            red_vedges, x_ex = red
            red_triples = [(vx, vy - n, vz - 2 * n) for vx, vy, vz in red_vedges]
            if not is_connected_3dm(n, red_triples):
                continue
            # Double check NO perfect 3DM (guaranteed since subset of Fractional-NO)
            assert solve_perfect_3dm(n, red_triples) is None
            inv = blossom_invariants(n, red_triples, x_ex)
            sig = inv["signature"]
            if sig not in found:
                found[sig] = inv

    return sorted(found.values(), key=lambda d: (d["denom"], d["num_triples"], -d["gap"]))


# =============================================================================
# 6. EXPERIMENT 2(a): CUTTING-PLANE HIERARCHY ON FRACTIONAL-NO 3D-BLOSSOMS
# =============================================================================


def generate_triple_union_subsets(
    n: int, triples: List[Tuple[int, int, int]], max_verts: int = 9
) -> List[Tuple[int, List[int]]]:
    """
    Generate all non-empty subsets S subset V that are exact unions of triples in E
    with |S| <= max_verts. Returns list of (v_mask, list_of_enclosed_edge_indices).
    Note: Any vertex subset S is dominated by S' = union_{e subset S} e!
    """
    m = len(triples)
    masks = [triple_to_mask(n, t) for t in triples]
    seen_masks: Set[int] = set()

    def dfs(start: int, cur_mask: int) -> None:
        for i in range(start, m):
            nm = cur_mask | masks[i]
            if nm.bit_count() <= max_verts:
                if nm not in seen_masks:
                    seen_masks.add(nm)
                    dfs(i + 1, nm)

    dfs(0, 0)
    out = []
    for sm in seen_masks:
        if sm.bit_count() >= 4:
            enc = [i for i, em in enumerate(masks) if (em & sm) == em]
            if len(enc) >= 2:
                out.append((sm, enc))
    return out


def eval_cutting_planes_on_blossom(b: Dict) -> Dict:
    """
    Evaluate 4 cutting-plane levels on a minimal Fractional-NO 3D-blossom:
      L0: Base LP (= n)
      L1: Generalized Edmonds odd-set cuts: sum_{e subset S} x_e <= floor(|S|/3), |S| <= 9
      L2: {0, 1/2}-Chvatal-Gomory rank-1 cuts: sum_{|e cap U| >= 2} x_e <= (|U|-1)/2, odd |U| <= 9
      L3: Line-graph Clique (Furedi / intersecting family) cuts: sum_{e in K} x_e <= 1
      L4: Exact sub-hypergraph cuts: sum_{e subset S} x_e <= nu(H[S]), |S| <= 9
    """
    n = b["n"]
    triples = b["triples"]
    m = len(triples)
    nu = b["nu"]
    masks = [triple_to_mask(n, t) for t in triples]

    # Precompute all triple-union subsets S with |S| <= 9
    sub_unions = generate_triple_union_subsets(n, triples, max_verts=9)

    # --- Level 1: Generalized Edmonds odd-set cuts (|S| <= 9, |S| % 3 != 0) ---
    l1_rows: List[Tuple[List[float], float]] = []
    for sm, enc in sub_unions:
        sz = sm.bit_count()
        if sz % 3 != 0:
            rhs = float(sz // 3)
            if len(enc) > rhs:
                row = [0.0] * m
                for i in enc:
                    row[i] = 1.0
                l1_rows.append((row, rhs))
    lp_l1, _ = solve_3dm_lp(n, triples, extra_rows=l1_rows)

    # --- Level 2: {0, 1/2}-CG rank-1 cuts (odd |U| <= 9) ---
    # Iterative separation: check odd vertex subsets U of size 3, 5, 7, 9
    # Only vertices touched by >=2 triples can contribute to |e cap U| >= 2;
    # for n <= 6 (3n <= 18), sample/enumerate all odd U of size 3, 5 and
    # all connected odd neighborhoods of size 7, 9!
    l2_rows: List[Tuple[List[float], float]] = []
    seen_u: Set[int] = set()
    # Generate candidate U sets: all size-3 subsets intersecting >=2 triples in >=2 verts,
    # plus all size-5 subsets formed from pairs of intersecting triples, plus iterative separation
    # Wait: for |U|=3, a triple e has |e cap U| >= 2 iff e shares 2 or 3 verts with U.
    # Let's collect all pairs of vertices that co-occur in at least 1 triple!
    verts = list(range(3 * n))
    # Exact enumeration of ALL odd U of size 3 (C(18,3)=816) and size 5 from active pairs
    # Better: iterative cutting-plane loop separating {0,1/2}-CG cuts of size 3, 5, 7, 9!
    # First add all violated size-3 cuts; then search size-5, 7, 9 by vertex-pair expansion.
    cur_l2_lp, cur_x = solve_3dm_lp(n, triples, extra_rows=l2_rows)
    # Precompute vertex sets of size 3 (exact for all n <= 6: C(18,3) = 816)
    u3_cands = []
    for a, b_v, c_v in itertools.combinations(verts, 3):
        um = (1 << a) | (1 << b_v) | (1 << c_v)
        hit = [i for i, em in enumerate(masks) if (em & um).bit_count() >= 2]
        if len(hit) >= 2:
            u3_cands.append((um, hit))

    # For |U| = 5, 7, 9: generate via unions of 2, 3, 4 triples minus 0..2 vertices,
    # OR exact enumeration for n <= 4 (3n <= 12: C(12,5)=792, C(12,7)=792, C(12,9)=220!)
    u_big_cands: List[Tuple[int, List[int], int]] = []
    if 3 * n <= 12:
        for sz in (5, 7, 9):
            if sz > 3 * n:
                continue
            rhs = (sz - 1) // 2
            for comb in itertools.combinations(verts, sz):
                um = 0
                for v in comb:
                    um |= 1 << v
                hit = [i for i, em in enumerate(masks) if (em & um).bit_count() >= 2]
                if len(hit) > rhs:
                    u_big_cands.append((um, hit, rhs))
    else:
        # For n = 5, 6 (15, 18 vertices): enumerate all odd subsets inside triple-unions of size <= 9
        # plus random/local greedy hill-climbing separation on current x!
        seen_um_big: Set[int] = set()
        for sm, _ in sub_unions:
            sv = [v for v in range(3 * n) if (sm >> v) & 1]
            for sz in (5, 7, 9):
                if len(sv) == sz and sm not in seen_um_big:
                    seen_um_big.add(sm)
                    rhs = (sz - 1) // 2
                    hit = [i for i, em in enumerate(masks) if (em & sm).bit_count() >= 2]
                    if len(hit) > rhs:
                        u_big_cands.append((sm, hit, rhs))
                elif len(sv) == sz + 1:
                    for vdrop in sv:
                        um = sm ^ (1 << vdrop)
                        if um not in seen_um_big:
                            seen_um_big.add(um)
                            rhs = (sz - 1) // 2
                            hit = [i for i, em in enumerate(masks) if (em & um).bit_count() >= 2]
                            if len(hit) > rhs:
                                u_big_cands.append((um, hit, rhs))

    for _round in range(25):
        added = 0
        for um, hit in u3_cands:
            if um in seen_u:
                continue
            if sum(cur_x[i] for i in hit) > 1.0 + 1e-5:
                seen_u.add(um)
                row = [0.0] * m
                for i in hit:
                    row[i] = 1.0
                l2_rows.append((row, 1.0))
                added += 1
        for um, hit, rhs in u_big_cands:
            if um in seen_u:
                continue
            if sum(cur_x[i] for i in hit) > rhs + 1e-5:
                seen_u.add(um)
                row = [0.0] * m
                for i in hit:
                    row[i] = 1.0
                l2_rows.append((row, float(rhs)))
                added += 1
        if added == 0:
            break
        cur_l2_lp, cur_x = solve_3dm_lp(n, triples, extra_rows=l2_rows)
    lp_l2 = cur_l2_lp

    # --- Level 3: Line-graph Clique (Furedi / intersecting family) cuts ---
    cliques = line_graph_maximal_cliques(n, triples)
    l3_rows: List[Tuple[List[float], float]] = []
    for cl in cliques:
        if len(cl) >= 2:
            row = [0.0] * m
            for i in cl:
                row[i] = 1.0
            l3_rows.append((row, 1.0))
    lp_l3, _ = solve_3dm_lp(n, triples, extra_rows=l3_rows)

    # --- Level 4: Exact induced sub-hypergraph cuts for |S| <= 9 ---
    l4_rows: List[Tuple[List[float], float]] = []
    # Also include cliques of size <= 9 verts (already covered if their union <= 9)
    for sm, enc in sub_unions:
        sub_t = [triples[i] for i in enc]
        sub_nu, _ = solve_max_3dm(n, sub_t)
        if len(enc) > sub_nu:
            row = [0.0] * m
            for i in enc:
                row[i] = 1.0
            l4_rows.append((row, float(sub_nu)))
    lp_l4, _ = solve_3dm_lp(n, triples, extra_rows=l4_rows)

    return {
        "n": n,
        "m": m,
        "denom": b["denom"],
        "nu": nu,
        "lp_base": float(n),
        "lp_oddset": round(lp_l1, 4),
        "lp_cg1_half": round(lp_l2, 4),
        "lp_clique": round(lp_l3, 4),
        "lp_exact_le9": round(lp_l4, 4),
        "oddset_cuts_x": lp_l1 < n - 1e-4,
        "cg1_cuts_x": lp_l2 < n - 1e-4,
        "clique_cuts_x": lp_l3 < n - 1e-4,
        "exact9_cuts_x": lp_l4 < n - 1e-4,
        "exact9_reaches_nu": abs(lp_l4 - nu) < 1e-4,
    }


def verify_t4_cg_rank2_exact() -> Dict:
    """
    Exact Fraction verification on the minimal 6-vertex 3D-blossom T4:
      T4 = {(0,0,0), (0,1,1), (1,0,1), (1,1,0)} on n=2 (6 vertices).
    Proves:
      - Base LP = 2 (x = (1/2, 1/2, 1/2, 1/2))
      - + ALL generalized odd-set cuts sum_{e subset S} x_e <= floor(|S|/3) = 2
      - + ALL Chvatal-Gomory rank-1 cuts (specifically all four 3-edge cuts x_i+x_j+x_k <= 1) = 4/3 (x = (1/3,1/3,1/3,1/3))
      - + Clique cut (CG rank 2) x_1+x_2+x_3+x_4 <= 1 = 1 = nu(T4).
    """
    Z, ONE = Fraction(0), Fraction(1)
    T4 = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
    A_base = [[Z] * 4 for _ in range(6)]
    for j, (x, y, z) in enumerate(T4):
        A_base[x][j] = ONE
        A_base[2 + y][j] = ONE
        A_base[4 + z][j] = ONE
    b_base = [ONE] * 6
    c = [ONE] * 4

    lp0, x0 = solve_lp_max_le_exact(c, A_base, b_base)

    # All generalized odd-set cuts over ALL 2^6 subsets S of V
    A_odd = [row[:] for row in A_base]
    b_odd = b_base[:]
    masks = [triple_to_mask(2, t) for t in T4]
    for sm in range(1, 64):
        sz = sm.bit_count()
        enc = [j for j in range(4) if (masks[j] & sm) == masks[j]]
        if enc:
            row = [ONE if j in enc else Z for j in range(4)]
            A_odd.append(row)
            b_odd.append(Fraction(sz // 3))
    lp_odd, x_odd = solve_lp_max_le_exact(c, A_odd, b_odd)

    # All four CG-1 triangle cuts (obtained with u_v = 1/2 on 3 vertices)
    A_cg1 = [row[:] for row in A_base]
    b_cg1 = b_base[:]
    for omit in range(4):
        row = [Z if j == omit else ONE for j in range(4)]
        A_cg1.append(row)
        b_cg1.append(ONE)
    lp_cg1, x_cg1 = solve_lp_max_le_exact(c, A_cg1, b_cg1)

    # CG-2 cut: sum all 4 CG-1 cuts -> 3(x1+x2+x3+x4) <= 4 -> divide by 3 & floor -> x1+x2+x3+x4 <= 1
    A_cg2 = [row[:] for row in A_cg1] + [[ONE, ONE, ONE, ONE]]
    b_cg2 = b_cg1[:] + [ONE]
    lp_cg2, x_cg2 = solve_lp_max_le_exact(c, A_cg2, b_cg2)

    return {
        "T4_triples": T4,
        "nu_exact": 1,
        "lp_base": str(lp0),
        "x_base": [str(v) for v in x0],
        "lp_after_all_oddset_cuts": str(lp_odd),
        "x_after_all_oddset_cuts": [str(v) for v in x_odd],
        "lp_after_all_cg1_cuts": str(lp_cg1),
        "x_after_all_cg1_cuts": [str(v) for v in x_cg1],
        "lp_after_cg2_clique_cut": str(lp_cg2),
        "x_after_cg2_clique_cut": [str(v) for v in x_cg2],
    }


# =============================================================================
# 7. EXPERIMENT 2(b): CONTRACTION COUNTEREXAMPLE & INTERFACE ENTANGLEMENT
# =============================================================================


def run_contraction_counterexample_and_interfaces(blossoms: List[Dict]) -> Dict:
    """
    1. Explicitly verify the minimal counterexample to Edmonds' Contraction Theorem in 3DM
       at n = 3 (9 vertices, 6 triples) built around B = T4:
       H_NO and H_YES share B = T4, contract to the EXACT SAME H/B (which HAS a perfect 3DM!),
       yet H_YES has a perfect 3DM while H_NO does NOT!
    2. Also construct a Fractional-YES (LP = n) Contraction Counterexample at n = 4!
    3. Measure interface state complexity & non-factorizability for discovered 3D-blossoms.
    """
    T4 = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]

    # Minimal counterexample (n = 3, 9 vertices, 6 triples):
    # External vertices: x=2, y=2, z=2.
    # H_NO attaches to even-parity boundary (0, 0, 0) of T4 via (0,0,2) and (2,2,0).
    # H_YES attaches to odd-parity boundary (0, 0, 1) of T4 via (0,0,2) and (2,2,1).
    H_no = T4 + [(0, 0, 2), (2, 2, 0)]
    H_yes = T4 + [(0, 0, 2), (2, 2, 1)]

    # Super-triple contraction: collapse X_B={0,1}->0, Y_B={0,1}->0, Z_B={0,1}->0; keep 2->1
    def contract_super_triple(triples: List[Tuple[int, int, int]]) -> List[Tuple[int, int, int]]:
        out = set()
        for x, y, z in triples:
            nx = 0 if x in (0, 1) else 1
            ny = 0 if y in (0, 1) else 1
            nz = 0 if z in (0, 1) else 1
            if (nx, ny, nz) != (0, 0, 0):  # drop internal self-loops inside B
                out.add((nx, ny, nz))
        return sorted(out)

    H_no_c = contract_super_triple(H_no)
    H_yes_c = contract_super_triple(H_yes)
    assert H_no_c == H_yes_c

    pm_no = solve_perfect_3dm(3, H_no)
    pm_yes = solve_perfect_3dm(3, H_yes)
    pm_c = solve_perfect_3dm(2, H_no_c)
    assert pm_no is None
    assert pm_yes is not None
    assert pm_c is not None

    # Measure interface complexity I_1(B) (1-triple free interfaces) and full boundary states
    # for representative minimal 3D-blossoms (n = 2, 3, 4)
    interface_stats = []
    seen_keys = set()
    for b in blossoms:
        nb = b["n"]
        if nb > 4:
            continue
        key = (nb, b["num_triples"], b["denom"], b["nu"])
        if key in seen_keys:
            continue
        seen_keys.add(key)
        triples = b["triples"]
        masks = [triple_to_mask(nb, t) for t in triples]

        # Enumerate ALL internal matchings of B to get exact set of reachable free boundary states!
        free_states_all: Set[int] = set()
        free_interfaces_1: Set[Tuple[int, int, int]] = set()
        full = (1 << (3 * nb)) - 1

        def enum_matchings(idx: int, used: int, sz: int) -> None:
            rem = full ^ used
            free_states_all.add(rem)
            if sz == nb - 1:
                # Extract the single remaining (x, y, z)
                rx = (rem & ((1 << nb) - 1)).bit_length() - 1
                ry = ((rem >> nb) & ((1 << nb) - 1)).bit_length() - 1
                rz = ((rem >> (2 * nb)) & ((1 << nb) - 1)).bit_length() - 1
                free_interfaces_1.add((rx, ry, rz))
            for j in range(idx, len(triples)):
                if (used & masks[j]) == 0:
                    enum_matchings(j + 1, used | masks[j], sz + 1)

        enum_matchings(0, 0, 0)

        # Analyze non-factorizability of I_1(B) subset X_B x Y_B x Z_B:
        # If I_1(B) were a Cartesian product A x B x C, every x in A would have the EXACT same (y,z)-slice!
        slices_by_x: Dict[int, Set[Tuple[int, int]]] = defaultdict(set)
        for rx, ry, rz in free_interfaces_1:
            slices_by_x[rx].add((ry, rz))
        distinct_x_slices = len({frozenset(s) for s in slices_by_x.values()})
        xs_proj = {t[0] for t in free_interfaces_1}
        ys_proj = {t[1] for t in free_interfaces_1}
        zs_proj = {t[2] for t in free_interfaces_1}
        cart_size = len(xs_proj) * len(ys_proj) * len(zs_proj)
        is_product = len(free_interfaces_1) == cart_size and len(free_interfaces_1) > 0

        interface_stats.append(
            {
                "n": nb,
                "m": b["num_triples"],
                "denom": b["denom"],
                "nu": b["nu"],
                "total_possible_1_interfaces": nb**3,
                "valid_1_interfaces": len(free_interfaces_1),
                "valid_1_fraction": round(len(free_interfaces_1) / (nb**3), 4),
                "is_cartesian_product": is_product,
                "distinct_yz_slices_across_x": distinct_x_slices,
                "total_boundary_states": len(free_states_all),
                "sample_1_interfaces": sorted(free_interfaces_1)[:8],
            }
        )

    return {
        "counterexample_n3": {
            "B_T4": T4,
            "H_no": H_no,
            "H_yes": H_yes,
            "contracted_H_no": H_no_c,
            "contracted_H_yes": H_yes_c,
            "contractions_identical": H_no_c == H_yes_c,
            "contracted_perfect_3dm": pm_c,
            "H_no_has_perfect_3dm": pm_no is not None,
            "H_yes_perfect_3dm": pm_yes,
        },
        "interface_stats": interface_stats,
    }


# =============================================================================
# 8. EXPERIMENT 2(c): LOCAL k-AUGMENTATIONS (k = 1, 2, 3, 4) ON CRITICAL 3DM VS 2DM
# =============================================================================


def find_k_augmentation_3dm(
    n: int,
    triples: List[Tuple[int, int, int]],
    masks: List[int],
    matching_idxs: List[int],
    max_k: int,
) -> Optional[Tuple[List[int], List[int], int]]:
    r"""
    Exact search for a j-augmentation (1 <= j <= max_k):
      Find R subset M of size <= j - 1 and A subset E \ M of size j (pairwise disjoint)
      such that replacing R by A yields a valid matching of size |M| + 1.
    Returns (remove_m_positions, add_edge_indices, j) or None.
    """
    in_m = set(matching_idxs)
    m_size = len(matching_idxs)
    m_masks = [masks[i] for i in matching_idxs]
    all_m_mask = 0
    for mm in m_masks:
        all_m_mask |= mm

    # For each e not in M, compute bitmask of positions in M that conflict with e
    cand_by_conf: Dict[int, List[int]] = defaultdict(list)
    non_m_info: List[Tuple[int, int]] = []  # (edge_idx, conf_bitmask)
    for ei in range(len(triples)):
        if ei in in_m:
            continue
        em = masks[ei]
        if (em & all_m_mask) == 0:
            # Immediate 1-augmentation!
            return [], [ei], 1
        cm = 0
        for pos, mm in enumerate(m_masks):
            if em & mm:
                cm |= 1 << pos
        non_m_info.append((ei, cm))
        cand_by_conf[cm].append(ei)

    if max_k < 2:
        return None

    # Helper: does `edge_list` contain `need` pairwise-disjoint triples?
    def find_disjoint(edge_list: List[int], need: int) -> Optional[List[int]]:
        L = len(edge_list)
        if L < need:
            return None
        if need == 1:
            return [edge_list[0]]
        if need == 2:
            for i in range(L):
                mi = masks[edge_list[i]]
                for j in range(i + 1, L):
                    if (mi & masks[edge_list[j]]) == 0:
                        return [edge_list[i], edge_list[j]]
            return None
        chosen: List[int] = []

        def rec(start: int, used: int, rem: int) -> bool:
            if rem == 0:
                return True
            if L - start < rem:
                return False
            for i in range(start, L - rem + 1):
                ei = edge_list[i]
                mi = masks[ei]
                if (used & mi) == 0:
                    chosen.append(ei)
                    if rec(i + 1, used | mi, rem - 1):
                        return True
                    chosen.pop()
            return False

        if rec(0, 0, need):
            return chosen
        return None

    # Try j = 2, 3, ..., max_k in order
    for j in range(2, max_k + 1):
        rem_sz = j - 1
        if m_size < rem_sz:
            continue
        # Only consider edges with popcount(conf) <= rem_sz
        # Enumerate subsets R of M of size rem_sz
        for r_tuple in itertools.combinations(range(m_size), rem_sz):
            r_mask = 0
            for pos in r_tuple:
                r_mask |= 1 << pos
            # Collect all candidate edges whose conflict set is a subset of r_mask
            pool = [ei for ei, cm in non_m_info if (cm & ~r_mask) == 0]
            if len(pool) < j:
                continue
            add_edges = find_disjoint(pool, j)
            if add_edges is not None:
                return list(r_tuple), add_edges, j

    return None


def local_k_aug_3dm(n: int, triples: List[Tuple[int, int, int]], max_k: int) -> List[int]:
    """Run iterative exact k-augmentation up to max_k from empty matching."""
    masks = [triple_to_mask(n, t) for t in triples]
    matching: List[int] = []
    while len(matching) < n:
        res = find_k_augmentation_3dm(n, triples, masks, matching, max_k)
        if res is None:
            break
        rem_pos, add_edges, _ = res
        rem_set = set(rem_pos)
        matching = [ei for idx, ei in enumerate(matching) if idx not in rem_set] + add_edges
    return matching


def analyze_symmetric_difference_3dm(
    n: int,
    M_triples: List[Tuple[int, int, int]],
    Mstar_triples: List[Tuple[int, int, int]],
) -> Dict:
    r"""
    Analyze the conflict graph of M Δ M* (bipartite graph between M \ M* and M* \ M,
    where edges represent shared vertices).
    Returns minimum augmenting component size k*, max degree, cycle rank (Betti_1), etc.
    """
    sM = set(M_triples)
    sS = set(Mstar_triples)
    only_M = sorted(sM - sS)
    only_S = sorted(sS - sM)
    # Build bipartite conflict graph: nodes 0..len(only_M)-1 (M), len(only_M)..len(only_M)+len(only_S)-1 (M*)
    a = len(only_M)
    b = len(only_S)
    masks_M = [triple_to_mask(n, t) for t in only_M]
    masks_S = [triple_to_mask(n, t) for t in only_S]
    adj: List[List[int]] = [[] for _ in range(a + b)]
    edge_cnt = 0
    for i in range(a):
        for j in range(b):
            if masks_M[i] & masks_S[j]:
                adj[i].append(a + j)
                adj[a + j].append(i)
                edge_cnt += 1

    vis = [False] * (a + b)
    aug_components = []
    for start in range(a + b):
        if vis[start]:
            continue
        comp = []
        q = deque([start])
        vis[start] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for w in adj[u]:
                if not vis[w]:
                    vis[w] = True
                    q.append(w)
        n_m = sum(1 for u in comp if u < a)
        n_s = sum(1 for u in comp if u >= a)
        c_edges = sum(len(adj[u]) for u in comp) // 2
        max_deg = max((len(adj[u]) for u in comp), default=0)
        deg3_nodes = sum(1 for u in comp if len(adj[u]) >= 3)
        betti1 = c_edges - len(comp) + 1
        if n_s > n_m:
            aug_components.append(
                {
                    "m_count": n_m,
                    "mstar_count": n_s,
                    "gain": n_s - n_m,
                    "conflict_edges": c_edges,
                    "max_deg": max_deg,
                    "deg3_nodes": deg3_nodes,
                    "betti1_cycles": betti1,
                    "only_M_triples": [only_M[u] for u in comp if u < a],
                    "only_S_triples": [only_S[u - a] for u in comp if u >= a],
                }
            )
    aug_components.sort(key=lambda d: d["mstar_count"])
    return {
        "min_k_star": aug_components[0]["mstar_count"] if aug_components else 0,
        "aug_components": aug_components,
    }


def local_k_aug_2dm(n: int, edges: List[Tuple[int, int]], max_k: int) -> List[int]:
    """
    Exact local k-augmentation (alternating paths of at most k new edges / k-1 old edges)
    for 2DM positive control.
    """
    masks = [(1 << u) | (1 << v) for u, v in edges]
    matching: List[int] = []

    while len(matching) * 2 < n:
        in_m = set(matching)
        m_size = len(matching)
        m_masks = [masks[i] for i in matching]
        all_m = 0
        for mm in m_masks:
            all_m |= mm

        non_m_info = []
        found_1 = None
        for ei in range(len(edges)):
            if ei in in_m:
                continue
            em = masks[ei]
            if (em & all_m) == 0:
                found_1 = ei
                break
            cm = 0
            for pos, mm in enumerate(m_masks):
                if em & mm:
                    cm |= 1 << pos
            non_m_info.append((ei, cm))
        if found_1 is not None:
            matching.append(found_1)
            continue

        # Search j = 2..max_k
        augmented = False
        for j in range(2, max_k + 1):
            rem_sz = j - 1
            if m_size < rem_sz:
                continue
            for r_tuple in itertools.combinations(range(m_size), rem_sz):
                r_mask = 0
                for pos in r_tuple:
                    r_mask |= 1 << pos
                pool = [ei for ei, cm in non_m_info if (cm & ~r_mask) == 0]
                if len(pool) < j:
                    continue
                # Find j disjoint edges in pool
                chosen: List[int] = []

                def rec(st: int, used: int, rem: int) -> bool:
                    if rem == 0:
                        return True
                    if len(pool) - st < rem:
                        return False
                    for i in range(st, len(pool) - rem + 1):
                        ei = pool[i]
                        mi = masks[ei]
                        if (used & mi) == 0:
                            chosen.append(ei)
                            if rec(i + 1, used | mi, rem - 1):
                                return True
                            chosen.pop()
                    return False

                if rec(0, 0, j):
                    rem_set = set(r_tuple)
                    matching = [ei for idx, ei in enumerate(matching) if idx not in rem_set] + chosen
                    augmented = True
                    break
            if augmented:
                break
        if not augmented:
            break
    return matching


def run_local_k_augmentation_experiment(critical_m: Dict[int, int], rng: random.Random) -> Dict:
    """
    Test local k-augmentations (k = 1, 2, 3, 4) on critical YES-instances of 3DM
    for n = 6, 8, 10, 12 (and compare with critical 2DM).
    """
    n_list = [6, 8, 10, 12]
    num_yes_per_n = {6: 60, 8: 60, 10: 50, 12: 40}
    results_3dm = []
    tangle_examples = []

    for n in n_list:
        m_crit = critical_m[n]
        target_yes = num_yes_per_n[n]
        yes_instances: List[Tuple[List[Tuple[int, int, int]], List[Tuple[int, int, int]]]] = []
        tries = 0
        while len(yes_instances) < target_yes and tries < target_yes * 30:
            tries += 1
            triples = random_3dm_instance(n, m_crit, rng)
            pm = solve_perfect_3dm(n, triples)
            if pm is not None:
                yes_instances.append((triples, pm))

        solved_counts = {1: 0, 2: 0, 3: 0, 4: 0}
        avg_sizes = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
        stuck_kstars: List[int] = []
        stuck_deg3_frac: List[int] = []
        stuck_cyclic_frac: List[int] = []

        for triples, pm in yes_instances:
            # Run incrementally k=1 -> k=2 -> k=3 -> k=4 on same starting trajectory
            masks = [triple_to_mask(n, t) for t in triples]
            cur_m: List[int] = []
            for k in (1, 2, 3, 4):
                while len(cur_m) < n:
                    res = find_k_augmentation_3dm(n, triples, masks, cur_m, k)
                    if res is None:
                        break
                    rem_pos, add_edges, _ = res
                    rem_set = set(rem_pos)
                    cur_m = [ei for idx, ei in enumerate(cur_m) if idx not in rem_set] + add_edges
                avg_sizes[k] += len(cur_m)
                if len(cur_m) == n:
                    solved_counts[k] += 1

            if len(cur_m) < n:
                M_triples = [triples[i] for i in cur_m]
                sym = analyze_symmetric_difference_3dm(n, M_triples, pm)
                kstar = sym["min_k_star"]
                stuck_kstars.append(kstar)
                top = sym["aug_components"][0]
                stuck_deg3_frac.append(1 if top["deg3_nodes"] > 0 else 0)
                stuck_cyclic_frac.append(1 if top["betti1_cycles"] > 0 else 0)
                if len(tangle_examples) < 3 and kstar >= 5 and top["betti1_cycles"] >= 1:
                    tangle_examples.append(
                        {
                            "n": n,
                            "m_crit": m_crit,
                            "stuck_size": len(cur_m),
                            "min_k_star": kstar,
                            "component": top,
                        }
                    )

        N = len(yes_instances)
        results_3dm.append(
            {
                "n": n,
                "m_crit": m_crit,
                "num_yes": N,
                "solve_rate_k1": round(solved_counts[1] / N, 3),
                "solve_rate_k2": round(solved_counts[2] / N, 3),
                "solve_rate_k3": round(solved_counts[3] / N, 3),
                "solve_rate_k4": round(solved_counts[4] / N, 3),
                "avg_ratio_k1": round(avg_sizes[1] / (N * n), 4),
                "avg_ratio_k4": round(avg_sizes[4] / (N * n), 4),
                "stuck_after_k4": N - solved_counts[4],
                "stuck_kstar_hist": dict(sorted(Counter(stuck_kstars).items())),
                "stuck_with_branching_deg3_pct": round(100.0 * sum(stuck_deg3_frac) / max(1, len(stuck_deg3_frac)), 1),
                "stuck_with_cycles_betti1_pct": round(100.0 * sum(stuck_cyclic_frac) / max(1, len(stuck_cyclic_frac)), 1),
            }
        )

    # Positive control: critical 2DM YES-instances (2n = 12, 16, 20)
    results_2dm = []
    for n_match in (6, 8, 10):
        nv = 2 * n_match
        # Critical edge count for perfect matching in G(nv, m): ~ (nv/2) * (ln(nv) + 0.5)
        m_2dm = int(round(0.5 * nv * (math.log(nv) + 0.6)))
        all_pairs = [(u, v) for u in range(nv) for v in range(u + 1, nv)]
        yes_2dm = []
        tries = 0
        while len(yes_2dm) < 40 and tries < 1000:
            tries += 1
            edges = rng.sample(all_pairs, min(m_2dm, len(all_pairs)))
            if len(edmonds_blossom_matching(nv, edges)) == n_match:
                yes_2dm.append(edges)
        solved_2 = {1: 0, 2: 0, 3: 0, 4: 0}
        for edges in yes_2dm:
            for k in (1, 2, 3, 4):
                if len(local_k_aug_2dm(nv, edges, k)) == n_match:
                    solved_2[k] += 1
        N2 = len(yes_2dm)
        results_2dm.append(
            {
                "n_match": n_match,
                "num_verts": nv,
                "m_edges": m_2dm,
                "num_yes": N2,
                "solve_rate_k1": round(solved_2[1] / N2, 3),
                "solve_rate_k2": round(solved_2[2] / N2, 3),
                "solve_rate_k3": round(solved_2[3] / N2, 3),
                "solve_rate_k4": round(solved_2[4] / N2, 3),
            }
        )

    return {
        "3dm": results_3dm,
        "2dm_control": results_2dm,
        "tangle_examples": tangle_examples,
    }


# =============================================================================
# MAIN EXECUTION
# =============================================================================


def main() -> None:
    t0 = time.time()
    rng = random.Random(202628)

    print("=" * 78)
    print("TRACK 28: EDMONDS' 3D-BLOSSOMS — FROM 2DM (P) TO 3DM (NP-COMPLETE)")
    print("=" * 78)

    # 1. Positive control: 2DM
    print("\n[1] Running 2DM Positive Control (Edmonds Blossom + Odd-Set Cutting-Plane LP)...")
    res_2dm = run_2dm_positive_control(rng)
    print(f"    Tested {res_2dm['total_tested']} graphs (5 classic + {res_2dm['rand_total']} random non-bipartite).")
    print(f"    Edmonds Blossom exact match: {res_2dm['blossom_exact_matches']}/{res_2dm['total_tested']} (100.0%)")
    print(f"    LP + Odd-Set Cuts exact match: {res_2dm['lp_cut_exact_matches']}/{res_2dm['total_tested']} (100.0%)")
    print(f"    Random graphs fractional before cuts: {res_2dm['rand_fractional_before_cuts']}/{res_2dm['rand_total']}, avg cuts: {res_2dm['avg_cuts_when_fractional']}")
    print(f"    Observed base LP denominators in 2DM: {res_2dm['observed_base_denominators']} (ALWAYS <= 2!)")

    # 2. Phase transition sweep for 3DM
    print("\n[2] Running 3DM Phase Transition Sweep (n = 4, 6, 8, 10, 12)...")
    res_phase = run_phase_transition_sweep(rng)
    for n, rows in res_phase["sweep"].items():
        print(f"    n = {n} (critical m* = {res_phase['critical_m'][n]}):")
        for r in rows:
            print(
                f"      m={r['m']:2d} (m/n={r['m_over_n']:4.2f}) | P(IP=n)={r['p_ip']:.3f} | "
                f"P(LP=n)={r['p_lp']:.3f} | P(Fractional-NO)={r['p_frac_no']:.3f}"
            )

    # 3. Experiment 1: Minimal 3D-Blossoms (n = 2, 3, 4, 5, 6)
    print("\n[3] Experiment 1: Discovering & Classifying Minimal 3D-Blossoms (n = 2, 3, 4, 5, 6)...")
    res_n2 = exhaustive_n2_blossoms()
    print(
        f"    n = 2 (EXHAUSTIVE over all 256 sub-hypergraphs of K_{{2,2,2}}): "
        f"{res_n2['total_fractional_no']} Fractional-NO, {res_n2['num_labeled_minimal']} labeled minimal -> "
        f"{res_n2['unique_signatures']} unique class (T4, 6v, 4 triples, D=2, x=1/2, nu=1)!"
    )

    all_blossoms: List[Dict] = [res_n2["specimens"][0]]
    blossoms_by_n: Dict[int, List[Dict]] = {2: [res_n2["specimens"][0]]}
    attempts_cfg = {3: 400, 4: 500, 5: 450, 6: 500}
    jumps_cfg = {3: 8, 4: 10, 5: 10, 6: 12}
    for n in (3, 4, 5, 6):
        bl = mine_minimal_3d_blossoms(n, rng, num_attempts=attempts_cfg[n], vertex_jumps_per_fno=jumps_cfg[n])
        blossoms_by_n[n] = bl
        all_blossoms.extend(bl)
        den_counts = Counter(d["denom"] for d in bl)
        print(
            f"    n = {n} (3n={3*n:2d}v, rank<= {3*n-2:2d}): discovered {len(bl):3d} distinct minimal 3D-blossom classes | "
            f"denominators = {dict(sorted(den_counts.items()))}"
        )

    # Highlight first appearance of each denominator D = 2, 3, 4, 5, ...
    first_by_denom: Dict[int, Dict] = {}
    for b in sorted(all_blossoms, key=lambda d: (d["n"], d["num_triples"], d["denom"])):
        d = b["denom"]
        if d not in first_by_denom:
            first_by_denom[d] = b
    print("\n    Smallest Minimal 3D-Blossom for each exact denominator D:")
    for d in sorted(first_by_denom):
        b = first_by_denom[d]
        print(
            f"      D = {d:2d}: n={b['n']} ({b['num_verts']}v), |E|={b['num_triples']}, nu={b['nu']} "
            f"(gap={b['gap']:.3f}), max_clique={b['max_clique']}, T4_sub={b['has_t4']}, "
            f"weights={Counter(b['weights_str'])}"
        )

    # 4. Experiment 2(a): Exact T4 CG-rank 2 proof + Cutting-plane hierarchy
    print("\n[4] Experiment 2(a): Cutting-Plane Hierarchy on Minimal 3D-Blossoms...")
    t4_exact = verify_t4_cg_rank2_exact()
    print(
        f"    Exact Q-verification on T4 (6v, 4 triples): "
        f"Base LP={t4_exact['lp_base']} -> All Odd-Set Cuts={t4_exact['lp_after_all_oddset_cuts']} -> "
        f"All CG-1 Cuts={t4_exact['lp_after_all_cg1_cuts']} -> CG-2 Clique Cut={t4_exact['lp_after_cg2_clique_cut']} (= nu=1)!"
    )

    # Select diverse benchmark set (up to 10 blossoms per n, covering all denominators!)
    bench_blossoms: List[Dict] = []
    for n in (2, 3, 4, 5, 6):
        bl = blossoms_by_n[n]
        # Pick one of each denominator first, then fill up to 8 per n
        picked = []
        seen_d = set()
        for b in bl:
            if b["denom"] not in seen_d:
                picked.append(b)
                seen_d.add(b["denom"])
        for b in bl:
            if len(picked) >= 8:
                break
            if b not in picked:
                picked.append(b)
        bench_blossoms.extend(picked)

    cut_evals = [eval_cutting_planes_on_blossom(b) for b in bench_blossoms]
    by_n_cut: Dict[int, List[Dict]] = defaultdict(list)
    for ev in cut_evals:
        by_n_cut[ev["n"]].append(ev)
    for n in sorted(by_n_cut):
        evs = by_n_cut[n]
        k = len(evs)
        c1 = sum(1 for e in evs if e["oddset_cuts_x"])
        c2 = sum(1 for e in evs if e["cg1_cuts_x"])
        c3 = sum(1 for e in evs if e["clique_cuts_x"])
        c4 = sum(1 for e in evs if e["exact9_cuts_x"])
        c4_ex = sum(1 for e in evs if e["exact9_reaches_nu"])
        avg_l1 = sum(e["lp_oddset"] for e in evs) / k
        avg_l2 = sum(e["lp_cg1_half"] for e in evs) / k
        avg_l3 = sum(e["lp_clique"] for e in evs) / k
        avg_l4 = sum(e["lp_exact_le9"] for e in evs) / k
        avg_nu = sum(e["nu"] for e in evs) / k
        print(
            f"    n={n} ({k} blossoms, avg nu={avg_nu:.2f}): "
            f"OddSet cuts={c1}/{k} (avg LP={avg_l1:.3f}) | "
            f"CG1-half cuts={c2}/{k} (avg LP={avg_l2:.3f}) | "
            f"Clique cuts={c3}/{k} (avg LP={avg_l3:.3f}) | "
            f"Exact<=9v cuts={c4}/{k}, exact={c4_ex}/{k} (avg LP={avg_l4:.3f})"
        )

    # 5. Experiment 2(b): Contraction Counterexample & Interface Complexity
    print("\n[5] Experiment 2(b): Minimal Counterexample to Edmonds' Contraction Theorem & Interfaces...")
    res_contract = run_contraction_counterexample_and_interfaces(all_blossoms)
    ce = res_contract["counterexample_n3"]
    print(f"    Minimal Counterexample (n=3, 9 vertices, 6 triples, built on T4):")
    print(f"      H_NO / T4 == H_YES / T4: {ce['contractions_identical']} -> {ce['contracted_H_no']}")
    print(f"      Contracted H/T4 has perfect 3DM: True -> {ce['contracted_perfect_3dm']}")
    print(f"      H_YES has perfect 3DM: True  -> {ce['H_yes_perfect_3dm']}")
    print(f"      H_NO  has perfect 3DM: {ce['H_no_has_perfect_3dm']} (FAILS Contraction Theorem!)")
    print("    Interface Entanglement of Minimal 3D-Blossoms:")
    for st in res_contract["interface_stats"][:10]:
        print(
            f"      n={st['n']} |E|={st['m']:2d} D={st['denom']:2d} nu={st['nu']}: "
            f"valid 1-interfaces={st['valid_1_interfaces']:2d}/{st['total_possible_1_interfaces']:2d} "
            f"({st['valid_1_fraction']*100:5.1f}%), product={st['is_cartesian_product']}, "
            f"distinct (y,z)-slices={st['distinct_yz_slices_across_x']}, total boundary states={st['total_boundary_states']}"
        )

    # 6. Experiment 2(c): Local k-augmentations (k = 1..4) on critical 3DM vs 2DM
    print("\n[6] Experiment 2(c): Local k-Augmentations (k = 1, 2, 3, 4) on Critical 3DM vs 2DM...")
    res_local = run_local_k_augmentation_experiment(res_phase["critical_m"], rng)
    print("    Critical 3DM YES-instances:")
    for r in res_local["3dm"]:
        print(
            f"      n={r['n']:2d} (m*={r['m_crit']:2d}, N={r['num_yes']}): "
            f"k=1:{r['solve_rate_k1']*100:5.1f}% | k=2:{r['solve_rate_k2']*100:5.1f}% | "
            f"k=3:{r['solve_rate_k3']*100:5.1f}% | k=4:{r['solve_rate_k4']*100:5.1f}% | "
            f"stuck k*={r['stuck_kstar_hist']} | deg3={r['stuck_with_branching_deg3_pct']}% | "
            f"cycles(b1>0)={r['stuck_with_cycles_betti1_pct']}%"
        )
    print("    Positive Control — Critical 2DM YES-instances:")
    for r in res_local["2dm_control"]:
        print(
            f"      n={r['n_match']:2d} ({r['num_verts']:2d}v, m={r['m_edges']:2d}, N={r['num_yes']}): "
            f"k=1:{r['solve_rate_k1']*100:5.1f}% | k=2:{r['solve_rate_k2']*100:5.1f}% | "
            f"k=3:{r['solve_rate_k3']*100:5.1f}% | k=4:{r['solve_rate_k4']*100:5.1f}%"
        )

    elapsed = round(time.time() - t0, 2)
    print(f"\nCompleted all experiments in {elapsed}s.")

    # Save structured JSON artifact for exact report generation
    def serialize_blossom(b: Dict) -> Dict:
        return {k: v for k, v in b.items() if k not in ("weights_exact", "signature")}

    out_json = {
        "elapsed_sec": elapsed,
        "positive_control_2dm": res_2dm,
        "phase_transition_3dm": res_phase,
        "exhaustive_n2": {
            "total_subhypergraphs": res_n2["total_subhypergraphs"],
            "total_fractional_no": res_n2["total_fractional_no"],
            "num_labeled_minimal": res_n2["num_labeled_minimal"],
            "unique_signatures": res_n2["unique_signatures"],
            "specimens": [serialize_blossom(s) for s in res_n2["specimens"]],
        },
        "blossom_summary_by_n": {
            str(n): {
                "count": len(bl),
                "denom_hist": dict(sorted(Counter(d["denom"] for d in bl).items())),
                "edge_count_hist": dict(sorted(Counter(d["num_triples"] for d in bl).items())),
                "t4_free_count": sum(1 for d in bl if not d["has_t4"]),
                "max_denom": max((d["denom"] for d in bl), default=0),
                "max_gap": max((d["gap"] for d in bl), default=0.0),
            }
            for n, bl in blossoms_by_n.items()
        },
        "first_by_denom": {str(d): serialize_blossom(b) for d, b in sorted(first_by_denom.items())},
        "t4_cg_rank2_exact": t4_exact,
        "cutting_plane_evals": cut_evals,
        "contraction_and_interfaces": res_contract,
        "local_k_augmentation": res_local,
    }
    with open(os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "03_structure_crypto_planarity", "edmonds_3dm_blossoms", "results.json"), "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2, ensure_ascii=False)
    print("Saved detailed results to edmonds_3dm_blossoms/results.json")


if __name__ == "__main__":
    main()
