#!/usr/bin/env python3
"""
Track 53 (Chapter 07_next_horizon, Hypothesis G29):
Topological X-Ray of the SAT Energy Landscape — Exact Persistent Homology (H0, H1)
and Exact F2 Betti Numbers (beta_0, beta_1, beta_2) on the Boolean Hypercube {0,1}^n.

Pure Python 3 standard library ONLY (no numpy, scipy, z3, cvxpy).

Experiments:
  0. Verification Suite (100% Automated Ground-Truth & Identity Audits):
     - Exact analytical spaces: Q_4 (contractible), Q_3\\{000,111} (~ S^1),
       Q_4\\{0000,1111} (~ S^2), Two-Well Barrier Model (exact H0 bar (0, h)).
     - Chain complex axiom d1 o d2 = 0 and d2 o d3 = 0 over F2.
     - Sparse-swap vs naive F2 Gaussian elimination rank equivalence.
     - Global invariant verified on EVERY complex computed in the entire script:
         (a) Euler-Poincare identity: chi = |C0|-|C1|+|C2|-|C3| == b0 - b1 + b2 - b3^(3)
         (b) ELZ Persistence Betti-curve consistency with static F2 Gaussian elimination
             for both H0 and H1 at every filtration level t.

  1. Diamond-3SAT (d+ = d- = 6, m = 4n, |Aut| = 1) Fixed-n SAT vs UNSAT & Unique/Multi Split:
     - n = 8 (40 SAT + 40 UNSAT), n = 10 (40 SAT + 40 UNSAT), n = 12 (30 SAT + 30 UNSAT).
     - Exact beta_0(t), beta_1(t), beta_2(t) for t = 0..5 (n=8,10) and t = 0..4 (n=12).
     - Strict fixed-n anti-mirage ROC AUC at levels t = 1, 2, 3, 4 comparing:
         * Raw vertex count |C0(t)| (size baseline)
         * Betti numbers beta_0(t), beta_1(t), beta_2(t), Euler chi(t)
         * Normalized ratios beta_k(t) / |C0(t)|
         * STRICTLY t>=1-blind clamped persistence PD(max(1, V)) (zero leakage from t=0!)
     - 3-way breakdown: Unique-SAT (#SAT=1) vs Multi-SAT (#SAT>=2) vs UNSAT.

  2. Track 29 1-Clause Critical Twins (Phi^-, Phi = Phi^- U {c*}) at n = 8, 10, 12:
     - 20 exact critical twins per n where Phi is Diamond-3SAT UNSAT and Phi^- = Phi\\{c*} is SAT.
     - Controlled against Non-Critical Clause Surgery (UNSAT->UNSAT and SAT->SAT) with the
       exact same m-1 -> m clause-count shift to isolate genuine boundary-crossing shock!

  3. Four Worlds Topological Comparison at Matched n = 8 and n = 10 (+ n = 9, 12 Tseitin):
     - (A) 2-SAT (in P): critical (m = n) and energy-matched (m = 2n, E[V] = n/2), SAT & UNSAT.
     - (B) Tseitin XOR-SAT (in P algebraically): connected graphs at n = 8 (|V|=6, c=3),
           n = 10 (|V|=7, c=4), plus 3-regular n = 9 (|V|=6, c=4) and n = 12 (|V|=8, c=5),
           both SAT and UNSAT — verifying exact theorem beta_0(0)=2^c and
           UNSAT beta_1(1) = (c-1)*2^c + 1! Also Random 3-XOR-SAT control.
     - (C) Diamond-3SAT (NP-complete backbone benchmark): SAT & UNSAT at n = 8, 10, 12.
     - (D) Mini-SPN (8-bit PRESENT S-box 1R/2R/3R key-recovery landscape, SAT & WrongCT UNSAT)
           and Shuffled-Null (uniform random permutation of Diamond-3SAT V(x) — identical |C0(t)|!).

  4. Exact ELZ Persistent Homology Barcodes (H0 & H1 Persistence Diagrams) & Energy Barriers:
     - Full-hypercube (t = 0..m) exact ELZ barcodes at n = 8, 10 across all 4 worlds,
       and up to t = 5 at n = 12 for Diamond-3SAT.
     - Exact barrier lifetimes L0_mean, L0_max, P0, entropy S0, and loop lifetimes L1_mean,
       L1_max, P1, entropy S1, plus exact lifetime histograms.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "02_logic_and_synthesis", "evo_beyond_resolution"))
from diamond_bench import (
    Clause,
    canonicalize_clauses,
    generate_diamond_3sat,
    generate_random_3regular_graph,
    verify_diamond_properties,
)

OUT_DIR = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "07_next_horizon", "persistent_homology_sat")

# Global audit counters
AUDIT_STATS = {
    "euler_checked": 0,
    "euler_passed": 0,
    "elz_betti_checked": 0,
    "elz_betti_passed": 0,
    "elz_full_h0_inf_checked": 0,
    "elz_full_h0_inf_passed": 0,
    "elz_full_h1_inf_checked": 0,
    "elz_full_h1_inf_passed": 0,
    "chain_axiom_checked": 0,
    "chain_axiom_passed": 0,
    "rank_crosscheck_checked": 0,
    "rank_crosscheck_passed": 0,
    "energy_crosscheck_checked": 0,
    "energy_crosscheck_passed": 0,
}


# ============================================================================
# 1. FAST EXACT ENERGY EVALUATION ON HYPERCUBE {0,1}^n
# ============================================================================

def compute_energy_table(n: int, clauses: Sequence[Clause]) -> List[int]:
    """Exact violated-clause count V(x) for every x in {0,1}^n via subcube enumeration."""
    N = 1 << n
    V = [0] * N
    for cl in clauses:
        base = 0
        fixed_set: Set[int] = set()
        for lit in cl:
            v = abs(lit) - 1
            fixed_set.add(v)
            if lit < 0:
                base |= (1 << v)
        free_bits = [1 << i for i in range(n) if i not in fixed_set]
        xs = [base]
        for b in free_bits:
            xs.extend([x | b for x in xs])
        for x in xs:
            V[x] += 1
    return V


def compute_energy_table_naive(n: int, clauses: Sequence[Clause]) -> List[int]:
    """Direct brute-force reference energy table for cross-verification."""
    N = 1 << n
    V = [0] * N
    for x in range(N):
        viol = 0
        for cl in clauses:
            sat = False
            for lit in cl:
                v = abs(lit) - 1
                bit = (x >> v) & 1
                if (lit > 0 and bit == 1) or (lit < 0 and bit == 0):
                    sat = True
                    break
            if not sat:
                viol += 1
        V[x] = viol
    return V


# ============================================================================
# 2. EXACT F2 LINEAR ALGEBRA & CUBICAL HOMOLOGY (beta_0, beta_1, beta_2)
# ============================================================================

def f2_rank_bitmasks(cols: Sequence[int], max_rank: Optional[int] = None) -> int:
    """
    Exact rank over F2 using lowest-set-bit pivot elimination with sparse-pivot swapping.
    Invariant: span(pivots U {c}) is strictly preserved at every step; pivots have
    strictly distinct lowest set bits -> exact linear independence.
    If max_rank (a proven upper bound such as dim ker d_{k-1}) is reached, exits early
    with 100% mathematical exactness.
    """
    pivots: Dict[int, int] = {}
    for c in cols:
        while c:
            lsb = c & -c
            p = pivots.get(lsb)
            if p is None:
                pivots[lsb] = c
                if max_rank is not None and len(pivots) == max_rank:
                    return max_rank
                break
            if c.bit_count() < p.bit_count():
                pivots[lsb] = c
                c = p ^ c
            else:
                c ^= p
    return len(pivots)


def f2_rank_bitmasks_naive(cols: Sequence[int]) -> int:
    """Standard non-swapping F2 Gaussian elimination for independent cross-check."""
    pivots: Dict[int, int] = {}
    for c in cols:
        while c:
            lsb = c & -c
            p = pivots.get(lsb)
            if p is None:
                pivots[lsb] = c
                break
            c ^= p
    return len(pivots)


def compute_cubical_betti(
    n: int,
    V: Sequence[int],
    t: int,
    verify_chain_axiom: bool = False,
    verify_rank_naive: bool = False,
) -> Dict[str, Any]:
    """
    Compute EXACT F2 Betti numbers (beta_0, beta_1, beta_2) and 3-skeleton beta_3^(3)
    of the induced cubical subcomplex K_t = Q_n[{x : V(x) <= t}].
    Verifies Euler-Poincare identity chi(K_t^(3)) = |C0|-|C1|+|C2|-|C3| == b0-b1+b2-b3^(3)
    on EVERY call.
    """
    assert n <= 16
    N = 1 << n
    in_K = [v <= t for v in V]
    verts = [x for x in range(N) if in_K[x]]
    n0 = len(verts)
    if n0 == 0:
        AUDIT_STATS["euler_checked"] += 1
        AUDIT_STATS["euler_passed"] += 1
        return {
            "t": t,
            "cells": (0, 0, 0, 0),
            "betti": (0, 0, 0, 0),
            "ranks": (0, 0, 0),
            "chi": 0,
        }

    # 1-cells (edges) + Union-Find for exact beta_0 and rank(d1)
    v_idx = {x: i for i, x in enumerate(verts)} if verify_chain_axiom else None
    parent = {x: x for x in verts}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    e_idx: Dict[int, int] = {}
    e_cols_d1: List[int] = []
    comp = n0
    eid = 0
    for x in verts:
        for i in range(n):
            bi = 1 << i
            if not (x & bi):
                y = x | bi
                if in_K[y]:
                    e_idx[(x << 4) | i] = eid
                    if verify_chain_axiom:
                        assert v_idx is not None
                        e_cols_d1.append((1 << v_idx[x]) | (1 << v_idx[y]))
                    eid += 1
                    rx, ry = find(x), find(y)
                    if rx != ry:
                        parent[ry] = rx
                        comp -= 1
    n1 = eid
    r1 = n0 - comp
    b0 = comp

    # 2-cells (squares)
    s_idx: Dict[Tuple[int, int, int], int] = {}
    s_cols: List[int] = []
    squares_meta: List[Tuple[int, int, int]] = []
    sid = 0
    for x in verts:
        for i in range(n):
            bi = 1 << i
            if x & bi:
                continue
            xi = x | bi
            if not in_K[xi]:
                continue
            for j in range(i + 1, n):
                bj = 1 << j
                if x & bj:
                    continue
                xj = x | bj
                if not in_K[xj]:
                    continue
                if not in_K[xi | bj]:
                    continue
                key = (x, i, j)
                s_idx[key] = sid
                squares_meta.append(key)
                c = (
                    (1 << e_idx[(x << 4) | i])
                    | (1 << e_idx[(xj << 4) | i])
                    | (1 << e_idx[(x << 4) | j])
                    | (1 << e_idx[(xi << 4) | j])
                )
                s_cols.append(c)
                sid += 1
    n2 = sid

    if verify_chain_axiom:
        AUDIT_STATS["chain_axiom_checked"] += 1
        # Check d1 o d2 == 0 over F2
        for c in s_cols:
            acc = 0
            tmp = c
            while tmp:
                lsb = tmp & -tmp
                idx = lsb.bit_length() - 1
                acc ^= e_cols_d1[idx]
                tmp ^= lsb
            assert acc == 0, "Chain axiom d1 o d2 != 0!"
        # Also verify rank(d1) via F2 Gauss == n0 - comp
        assert f2_rank_bitmasks(e_cols_d1) == r1, "rank(d1) != n0 - comp!"

    r2 = f2_rank_bitmasks(s_cols, max_rank=(n1 - r1))
    if verify_rank_naive:
        AUDIT_STATS["rank_crosscheck_checked"] += 1
        assert f2_rank_bitmasks_naive(s_cols) == r2
        AUDIT_STATS["rank_crosscheck_passed"] += 1
    b1 = (n1 - r1) - r2
    assert b1 >= 0

    # 3-cells (3-cubes): pair opposing squares (x, i, j) and (x | 2^k, i, j)
    q_cols: List[int] = []
    for x, i, j in squares_meta:
        for k in range(j + 1, n):
            bk = 1 << k
            if x & bk:
                continue
            xk = x | bk
            s2 = s_idx.get((xk, i, j))
            if s2 is not None:
                c = (
                    (1 << s_idx[(x, i, j)])
                    | (1 << s2)
                    | (1 << s_idx[(x, i, k)])
                    | (1 << s_idx[(x | (1 << j), i, k)])
                    | (1 << s_idx[(x, j, k)])
                    | (1 << s_idx[(x | (1 << i), j, k)])
                )
                q_cols.append(c)
    n3 = len(q_cols)

    if verify_chain_axiom:
        # Check d2 o d3 == 0 over F2
        for c in q_cols:
            acc = 0
            tmp = c
            while tmp:
                lsb = tmp & -tmp
                idx = lsb.bit_length() - 1
                acc ^= s_cols[idx]
                tmp ^= lsb
            assert acc == 0, "Chain axiom d2 o d3 != 0!"
        AUDIT_STATS["chain_axiom_passed"] += 1

    r3 = f2_rank_bitmasks(q_cols, max_rank=(n2 - r2))
    if verify_rank_naive and q_cols:
        AUDIT_STATS["rank_crosscheck_checked"] += 1
        assert f2_rank_bitmasks_naive(q_cols) == r3
        AUDIT_STATS["rank_crosscheck_passed"] += 1
    b2 = (n2 - r2) - r3
    b3 = n3 - r3
    assert b2 >= 0 and b3 >= 0

    chi_cells = n0 - n1 + n2 - n3
    chi_betti = b0 - b1 + b2 - b3
    AUDIT_STATS["euler_checked"] += 1
    assert chi_cells == chi_betti, f"Euler-Poincare mismatch: {chi_cells} != {chi_betti}"
    AUDIT_STATS["euler_passed"] += 1

    return {
        "t": t,
        "cells": (n0, n1, n2, n3),
        "betti": (b0, b1, b2, b3),
        "ranks": (r1, r2, r3),
        "chi": chi_cells,
    }


# ============================================================================
# 3. EXACT EDELSBRUNNER-LETSCHER-ZOMORODIAN (ELZ 2002) PERSISTENT HOMOLOGY (H0, H1)
# ============================================================================

def compute_elz_persistence_h0_h1(
    n: int,
    V: Sequence[int],
    max_t: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Exact Edelsbrunner-Letscher-Zomorodian (2002) persistent homology over F2
    for H0 (Elder-Rule Union-Find) and H1 (exact high-bit column reduction of d2)
    on the sublevel cubical filtration K_0 <= K_1 <= ... <= K_{max_t}.

    Returns finite bars [(birth, death), ...] with birth < death, infinite bars
    [birth, ...], and exact summary statistics (mean/max lifetime, total persistence,
    persistence entropy).
    """
    assert n <= 16
    N = 1 << n
    full_max = max(V)
    is_full = (max_t is None) or (max_t >= full_max)
    if max_t is None:
        max_t = full_max

    in_K = [v <= max_t for v in V]
    verts = [x for x in range(N) if in_K[x]]

    # 1-cells sorted by filtration value f(e) = max(V(u), V(v))
    edges: List[Tuple[int, int, int]] = []
    for x in verts:
        vx = V[x]
        for i in range(n):
            bi = 1 << i
            if not (x & bi):
                y = x | bi
                if in_K[y]:
                    vy = V[y]
                    edges.append((vx if vx >= vy else vy, x, i))
    edges.sort(key=lambda e: (e[0], e[1], e[2]))

    e_idx: Dict[int, int] = {}
    e_filt: List[int] = []
    for idx, (f, x, i) in enumerate(edges):
        e_idx[(x << 4) | i] = idx
        e_filt.append(f)

    # Exact H0 persistence via Elder Rule
    parent = {x: x for x in verts}
    birth0 = {x: V[x] for x in verts}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    h0_bars: List[Tuple[int, int]] = []
    pos_edges: List[int] = []
    for idx, (f, x, i) in enumerate(edges):
        rx = find(x)
        ry = find(x | (1 << i))
        if rx != ry:
            bx, by = birth0[rx], birth0[ry]
            if bx < by or (bx == by and rx < ry):
                parent[ry] = rx
                if by < f:
                    h0_bars.append((by, f))
            else:
                parent[rx] = ry
                if bx < f:
                    h0_bars.append((bx, f))
        else:
            pos_edges.append(idx)

    # Essential (alive at max_t) H0 bars
    roots = {find(x) for x in verts}
    h0_inf = sorted(birth0[r] for r in roots)

    if is_full:
        AUDIT_STATS["elz_full_h0_inf_checked"] += 1
        assert len(h0_inf) == 1 and h0_inf[0] == min(V), (
            f"Full hypercube must have 1 essential H0 class at min(V), got {h0_inf}"
        )
        AUDIT_STATS["elz_full_h0_inf_passed"] += 1

    # 2-cells sorted by filtration value f(s) = max_{u in s} V(u)
    squares: List[Tuple[int, int]] = []
    for x in verts:
        vx = V[x]
        for i in range(n):
            bi = 1 << i
            if x & bi:
                continue
            xi = x | bi
            if not in_K[xi]:
                continue
            vxi = V[xi]
            m1 = vx if vx >= vxi else vxi
            for j in range(i + 1, n):
                bj = 1 << j
                if x & bj:
                    continue
                xj = x | bj
                if not in_K[xj]:
                    continue
                xij = xi | bj
                if not in_K[xij]:
                    continue
                vxj = V[xj]
                vxij = V[xij]
                f = m1
                if vxj > f:
                    f = vxj
                if vxij > f:
                    f = vxij
                col = (
                    (1 << e_idx[(x << 4) | i])
                    | (1 << e_idx[(xj << 4) | i])
                    | (1 << e_idx[(x << 4) | j])
                    | (1 << e_idx[(xi << 4) | j])
                )
                squares.append((f, col))
    squares.sort(key=lambda s: s[0])

    # Exact ELZ column reduction over F2: low(col) = highest set bit index
    low_to_col: Dict[int, int] = {}
    h1_bars: List[Tuple[int, int]] = []
    killed: Set[int] = set()
    for f, col in squares:
        while col:
            low = col.bit_length() - 1
            prev = low_to_col.get(low)
            if prev is None:
                low_to_col[low] = col
                killed.add(low)
                b = e_filt[low]
                if b < f:
                    h1_bars.append((b, f))
                break
            col ^= prev

    h1_inf = [e_filt[idx] for idx in pos_edges if idx not in killed]

    if is_full:
        AUDIT_STATS["elz_full_h1_inf_checked"] += 1
        assert len(h1_inf) == 0, f"Full hypercube Q_n has H1=0, but found {len(h1_inf)} inf H1 bars!"
        AUDIT_STATS["elz_full_h1_inf_passed"] += 1

    return {
        "max_t": max_t,
        "is_full": is_full,
        "h0_bars": h0_bars,
        "h0_inf": h0_inf,
        "h1_bars": h1_bars,
        "h1_inf": h1_inf,
        "h0_stats": summarize_barcode(h0_bars),
        "h1_stats": summarize_barcode(h1_bars),
    }


def betti_from_elz(elz: Dict[str, Any], t: int) -> Tuple[int, int]:
    """Read exact (beta_0(t), beta_1(t)) directly from ELZ persistence diagram."""
    assert t <= elz["max_t"]
    b0 = sum(1 for b, d in elz["h0_bars"] if b <= t < d) + sum(1 for b in elz["h0_inf"] if b <= t)
    b1 = sum(1 for b, d in elz["h1_bars"] if b <= t < d) + sum(1 for b in elz["h1_inf"] if b <= t)
    return b0, b1


def summarize_barcode(bars: Sequence[Tuple[int, int]]) -> Dict[str, Any]:
    if not bars:
        return {
            "count": 0,
            "mean_life": 0.0,
            "max_life": 0,
            "total_pers": 0,
            "entropy": 0.0,
            "mean_birth": 0.0,
            "mean_death": 0.0,
            "life_hist": {},
        }
    lives = [d - b for b, d in bars]
    total_p = sum(lives)
    ent = 0.0
    if total_p > 0:
        for lv in lives:
            p = lv / total_p
            if p > 0:
                ent -= p * math.log(p)
    hist = dict(sorted(Counter(lives).items()))
    return {
        "count": len(bars),
        "mean_life": total_p / len(bars),
        "max_life": max(lives),
        "total_pers": total_p,
        "entropy": ent,
        "mean_birth": sum(b for b, _ in bars) / len(bars),
        "mean_death": sum(d for _, d in bars) / len(bars),
        "life_hist": hist,
    }


def analyze_landscape(
    n: int,
    V: Sequence[int],
    betti_levels: Sequence[int],
    elz_max_t: Optional[int] = None,
    verify_chain_on_t: Optional[int] = None,
    verify_rank_naive: bool = False,
    compute_blind1: bool = True,
) -> Dict[str, Any]:
    """
    Full exact topological X-ray of energy landscape V on {0,1}^n:
    - Exact (beta_0, beta_1, beta_2, beta_3^(3)) at each t in betti_levels
    - Exact ELZ persistent homology for H0 and H1 up to elz_max_t
    - 100% cross-verification of ELZ Betti curves against static F2 Betti numbers!
    """
    elz = compute_elz_persistence_h0_h1(n, V, max_t=elz_max_t)
    levels: Dict[int, Dict[str, Any]] = {}
    prev_n0: Optional[int] = None
    prev_res: Optional[Dict[str, Any]] = None
    for t in betti_levels:
        cur_n0 = sum(1 for v in V if v <= t)
        if (
            prev_n0 is not None
            and cur_n0 == prev_n0
            and prev_res is not None
            and verify_chain_on_t != t
            and not verify_rank_naive
        ):
            # Identical subcomplex K_t == K_{t-1} (monotone nested set of same cardinality!)
            res = dict(prev_res)
            res["t"] = t
            AUDIT_STATS["euler_checked"] += 1
            AUDIT_STATS["euler_passed"] += 1
        else:
            res = compute_cubical_betti(
                n, V, t,
                verify_chain_axiom=(verify_chain_on_t == t),
                verify_rank_naive=verify_rank_naive and (t <= 3),
            )
        prev_n0 = cur_n0
        prev_res = res
        levels[t] = res
        if t <= elz["max_t"]:
            AUDIT_STATS["elz_betti_checked"] += 1
            eb0, eb1 = betti_from_elz(elz, t)
            sb0, sb1 = res["betti"][0], res["betti"][1]
            assert (eb0, eb1) == (sb0, sb1), (
                f"ELZ vs Static Betti mismatch at t={t}: ELZ=({eb0},{eb1}) vs Static=({sb0},{sb1})"
            )
            AUDIT_STATS["elz_betti_passed"] += 1

    # Also compute STRICTLY t>=1-blind clamped persistence (V_clamped = max(1, V))
    elz_blind1 = None
    if compute_blind1:
        V_clamp1 = [1 if v == 0 else v for v in V]
        elz_blind1 = compute_elz_persistence_h0_h1(n, V_clamp1, max_t=elz_max_t)

    return {
        "n": n,
        "min_V": min(V),
        "max_V": max(V),
        "mean_V": sum(V) / len(V),
        "n_sols": sum(1 for v in V if v == 0),
        "levels": levels,
        "elz": elz,
        "elz_blind1": elz_blind1,
    }


# ============================================================================
# 4. BENCHMARK GENERATORS FOR THE 4 WORLDS
# ============================================================================

def generate_random_2sat(n: int, m: int, seed: int) -> List[Clause]:
    """Generate simple random 2-SAT (no duplicate vars in clause, no duplicate clauses)."""
    rng = random.Random(seed)
    seen: Set[Clause] = set()
    clauses: List[Clause] = []
    while len(clauses) < m:
        u, v = rng.sample(range(1, n + 1), 2)
        lu = u if rng.random() < 0.5 else -u
        lv = v if rng.random() < 0.5 else -v
        c = tuple(sorted((lu, lv), key=lambda x: (abs(x), x)))
        if c not in seen:
            seen.add(c)
            clauses.append(c)
    return sorted(clauses)


def generate_connected_simple_graph(deg_seq: Sequence[int], seed: int) -> List[Tuple[int, int]]:
    """Generate a random simple connected graph with exact degree sequence deg_seq."""
    rng = random.Random(seed)
    nv = len(deg_seq)
    for _ in range(20000):
        stubs: List[int] = []
        for v, d in enumerate(deg_seq):
            stubs.extend([v] * d)
        rng.shuffle(stubs)
        edges: Set[Tuple[int, int]] = set()
        ok = True
        for i in range(0, len(stubs), 2):
            u, w = stubs[i], stubs[i + 1]
            if u == w:
                ok = False
                break
            e = (u, w) if u < w else (w, u)
            if e in edges:
                ok = False
                break
            edges.add(e)
        if not ok:
            continue
        adj: Dict[int, List[int]] = defaultdict(list)
        for u, w in edges:
            adj[u].append(w)
            adj[w].append(u)
        seen = {0}
        stack = [0]
        while stack:
            cur = stack.pop()
            for nxt in adj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        if len(seen) == nv:
            return sorted(edges)
    raise RuntimeError(f"Failed to generate graph for deg_seq={deg_seq}")


def generate_tseitin_exact_n(n_edges: int, seed: int, unsat: bool) -> Tuple[int, int, List[Clause]]:
    """
    Generate Tseitin XOR-SAT CNF on a simple connected graph with exact |E| = n_edges
    and all vertex degrees in {2, 3} (girth >= 3):
      - n = 8:  |V| = 6, deg = [3,3,3,3,2,2], cycle rank c = 3 (2^3 = 8 sols)
      - n = 9:  |V| = 6, deg = [3]*6 (3-regular), cycle rank c = 4 (2^4 = 16 sols)
      - n = 10: |V| = 7, deg = [3,3,3,3,3,3,2], cycle rank c = 4 (2^4 = 16 sols)
      - n = 12: |V| = 8, deg = [3]*8 (3-regular), cycle rank c = 5 (2^5 = 32 sols)
    Returns (n_edges, n_vertices, clauses).
    """
    deg_map = {
        8: [3, 3, 3, 3, 2, 2],
        9: [3, 3, 3, 3, 3, 3],
        10: [3, 3, 3, 3, 3, 3, 2],
        12: [3, 3, 3, 3, 3, 3, 3, 3],
    }
    deg_seq = deg_map[n_edges]
    nv = len(deg_seq)
    if all(d == 3 for d in deg_seq):
        edges = generate_random_3regular_graph(nv, seed)
    else:
        edges = generate_connected_simple_graph(deg_seq, seed)
    assert len(edges) == n_edges

    inc: Dict[int, List[int]] = defaultdict(list)
    for idx, (u, w) in enumerate(edges, start=1):
        inc[u].append(idx)
        inc[w].append(idx)
    rng = random.Random(seed + 10000)
    charges = [rng.randint(0, 1) for _ in range(nv)]
    if unsat and (sum(charges) % 2 == 0):
        charges[0] ^= 1
    elif (not unsat) and (sum(charges) % 2 == 1):
        charges[0] ^= 1

    clauses: List[Clause] = []
    for v in range(nv):
        evars = inc[v]
        rhs = charges[v]
        for bits in itertools.product((0, 1), repeat=len(evars)):
            if (sum(bits) % 2) != rhs:
                cl = tuple(-evars[i] if bits[i] == 1 else evars[i] for i in range(len(evars)))
                clauses.append(cl)
    return n_edges, nv, canonicalize_clauses(clauses)


def generate_random_3xor_cnf(n: int, m_eq: int, seed: int) -> List[Clause]:
    """Generate random 3-XOR-SAT formula with m_eq distinct 3-variable parity equations (4 clauses each)."""
    rng = random.Random(seed)
    seen_triples: Set[Tuple[int, int, int]] = set()
    clauses: List[Clause] = []
    while len(seen_triples) < m_eq:
        vs = tuple(sorted(rng.sample(range(1, n + 1), 3)))
        if vs in seen_triples:
            continue
        seen_triples.add(vs)
        rhs = rng.randint(0, 1)
        for bits in itertools.product((0, 1), repeat=3):
            if (sum(bits) % 2) != rhs:
                cl = tuple(-vs[i] if bits[i] == 1 else vs[i] for i in range(3))
                clauses.append(cl)
    return canonicalize_clauses(clauses)


# Exact PRESENT 4-bit S-box Mini-SPN (from Track 14/15 unified_hybrid_solver)
PRESENT_SBOX = [0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD, 0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2]


class MiniSPN:
    def __init__(self, block_bits: int, rounds: int):
        assert block_bits in (8, 12)
        self.block_bits = block_bits
        self.n_nibbles = block_bits // 4
        self.rounds = rounds
        if block_bits == 8:
            self.perm = [0, 4, 1, 5, 2, 6, 3, 7]
        else:
            self.perm = [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]
        self.round_consts = [((r * 0x5B + 0x13) & ((1 << block_bits) - 1)) for r in range(rounds + 1)]

    def round_key(self, master_key: int, r: int) -> int:
        b = self.block_bits
        shift = (3 * r) % b
        mask = (1 << b) - 1
        rot = ((master_key << shift) | (master_key >> (b - shift))) & mask
        return rot ^ self.round_consts[r]

    def encrypt(self, pt: int, master_key: int) -> int:
        state = pt
        for r in range(self.rounds):
            state ^= self.round_key(master_key, r)
            nxt = 0
            for nib in range(self.n_nibbles):
                x = (state >> (4 * nib)) & 0xF
                nxt |= (PRESENT_SBOX[x] << (4 * nib))
            state = nxt
            if r < self.rounds - 1:
                pstate = 0
                for i in range(self.block_bits):
                    if (state >> i) & 1:
                        pstate |= (1 << self.perm[i])
                state = pstate
        state ^= self.round_key(master_key, self.rounds)
        return state


def generate_spn_energy_landscape(
    block_bits: int,
    rounds: int,
    seed: int,
    n_pairs: int = 1,
    wrong_ct: bool = False,
) -> List[int]:
    """
    Energy landscape on the master-key hypercube {0,1}^block_bits:
      V(k) = sum_{j=1}^{n_pairs} popcount(E_k(P_j) XOR C_j).
    For n_pairs=1: V(k) in {0..block_bits}, exact E[V] = block_bits/2 (matching Diamond-3SAT!).
    For wrong_ct=True (n_pairs=2): picks an impossible (C1, C2) so min_k V(k) >= 1 (UNSAT).
    """
    rng = random.Random(seed)
    cipher = MiniSPN(block_bits, rounds)
    mask = (1 << block_bits) - 1
    N = 1 << block_bits
    secret_key = rng.randint(0, mask)
    pts: List[int] = []
    while len(pts) < n_pairs:
        p = rng.randint(0, mask)
        if p not in pts:
            pts.append(p)
    cts = [cipher.encrypt(p, secret_key) for p in pts]
    if wrong_ct:
        assert n_pairs >= 2
        # Flip 1 bit of C2 until no key satisfies both pairs
        for delta in range(1, mask + 1):
            cts_bad = [cts[0], cts[1] ^ delta] + cts[2:]
            V = [
                sum((cipher.encrypt(pts[j], k) ^ cts_bad[j]).bit_count() for j in range(n_pairs))
                for k in range(N)
            ]
            if min(V) >= 1:
                return V
        raise RuntimeError("Could not find UNSAT WrongCT")
    return [
        sum((cipher.encrypt(pts[j], k) ^ cts[j]).bit_count() for j in range(n_pairs))
        for k in range(N)
    ]


# ============================================================================
# 5. EXACT ROC AUC & STATISTICAL HELPERS
# ============================================================================

def roc_auc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """
    Exact Mann-Whitney ROC AUC = P(pos > neg) + 0.5 * P(pos == neg).
    pos_scores = UNSAT, neg_scores = SAT (so AUC > 0.5 means higher on UNSAT,
    AUC < 0.5 means lower on UNSAT).
    """
    n1 = len(pos_scores)
    n0 = len(neg_scores)
    if n1 == 0 or n0 == 0:
        return 0.5
    wins = 0.0
    for a in pos_scores:
        for b in neg_scores:
            if a > b:
                wins += 1.0
            elif a == b:
                wins += 0.5
    return wins / (n1 * n0)


def auc_zscore(auc: float, n1: int, n0: int) -> float:
    """Normal-approximation Mann-Whitney z-score under H0: AUC = 0.5."""
    if n1 == 0 or n0 == 0:
        return 0.0
    se = math.sqrt((n1 + n0 + 1.0) / (12.0 * n1 * n0))
    return (auc - 0.5) / se if se > 0 else 0.0


def mean_sd(vals: Sequence[float]) -> Tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    if len(vals) < 2:
        return m, 0.0
    v = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)
    return m, math.sqrt(v)


# ============================================================================
# 6. PART 0: AUTOMATED VERIFICATION SUITE
# ============================================================================

def run_verification_suite() -> Dict[str, Any]:
    print("=" * 88)
    print("PART 0: Automated Verification Suite (Analytical Spaces + Algebraic Axioms)")
    print("=" * 88)
    checks: List[Dict[str, Any]] = []

    # 1. Contractible Q_3 (full 3-cube) and Q_4 (3-skeleton = boundary S^3 -> b3^(3)=1)
    V_q3 = [0] * 8
    res_q3 = analyze_landscape(3, V_q3, [0], elz_max_t=0, verify_chain_on_t=0, verify_rank_naive=True)
    assert res_q3["levels"][0]["betti"] == (1, 0, 0, 0)
    V_q4 = [0] * 16
    res_q4 = analyze_landscape(4, V_q4, [0], elz_max_t=0, verify_chain_on_t=0, verify_rank_naive=True)
    assert res_q4["levels"][0]["betti"] == (1, 0, 0, 1)  # b0,b1,b2=(1,0,0) exact; 3-skeleton dQ_4 ~ S^3 has b3^(3)=1
    assert res_q4["elz"]["h0_bars"] == [] and res_q4["elz"]["h0_inf"] == [0]
    assert res_q4["elz"]["h1_bars"] == [] and res_q4["elz"]["h1_inf"] == []
    checks.append({"name": "Q_3 & Q_4 contractible (b0,b1,b2)=(1,0,0)", "betti_q3": res_q3["levels"][0]["betti"], "betti_q4_3skel": res_q4["levels"][0]["betti"], "ok": True})

    # 2. Punctured Q_3 \ {000, 111} ~ S^1
    V_s1 = [1 if x in (0, 7) else 0 for x in range(8)]
    res_s1 = analyze_landscape(3, V_s1, [0, 1], elz_max_t=1, verify_chain_on_t=0, verify_rank_naive=True)
    assert res_s1["levels"][0]["cells"] == (6, 6, 0, 0)
    assert res_s1["levels"][0]["betti"] == (1, 1, 0, 0)
    assert res_s1["levels"][1]["betti"] == (1, 0, 0, 0)
    assert res_s1["elz"]["h1_bars"] == [(0, 1)]
    checks.append({
        "name": "Q_3\\{000,111} ~ S^1",
        "betti_t0": res_s1["levels"][0]["betti"],
        "h1_bars": res_s1["elz"]["h1_bars"],
        "ok": True,
    })

    # 3. Punctured Q_4 \ {0000, 1111} ~ S^2 (exact 2D hollow bubble!)
    V_s2 = [1 if x in (0, 15) else 0 for x in range(16)]
    res_s2 = analyze_landscape(4, V_s2, [0, 1], elz_max_t=1, verify_chain_on_t=0, verify_rank_naive=True)
    assert res_s2["levels"][0]["cells"] == (14, 24, 12, 0)
    assert res_s2["levels"][0]["betti"] == (1, 0, 1, 0)
    assert res_s2["levels"][0]["chi"] == 2
    assert res_s2["levels"][1]["betti"] == (1, 0, 0, 1)  # full Q_4 3-skeleton has b0,b1,b2=(1,0,0), b3^(3)=1
    checks.append({
        "name": "Q_4\\{0000,1111} ~ S^2",
        "cells_t0": res_s2["levels"][0]["cells"],
        "betti_t0": res_s2["levels"][0]["betti"],
        "chi_t0": res_s2["levels"][0]["chi"],
        "ok": True,
    })

    # 4. Two-Well Barrier Model on Q_4: wells at 0000 (V=0) and 1111 (V=0),
    #    neighbors at weight 1/3 have V=1, equator weight 2 has V=3 -> exact H0 bar (0, 3)!
    V_2w = [0 if x in (0, 15) else (1 if x.bit_count() in (1, 3) else 3) for x in range(16)]
    res_2w = analyze_landscape(4, V_2w, [0, 1, 2, 3], elz_max_t=3, verify_chain_on_t=3)
    assert res_2w["levels"][0]["betti"][0] == 2
    assert res_2w["levels"][2]["betti"][0] == 2
    assert res_2w["levels"][3]["betti"][0] == 1
    assert res_2w["elz"]["h0_bars"] == [(0, 3)]
    checks.append({
        "name": "Two-Well Barrier (0,3)",
        "h0_bars": res_2w["elz"]["h0_bars"],
        "ok": True,
    })

    # 5. Fast subcube energy vs naive brute-force + chain axiom on real Diamond-3SAT (n=8, n=10)
    for n_chk in (8, 10):
        got = generate_diamond_3sat(n_chk, 777 + n_chk, d=6, require_trivial_aut=True)
        assert got is not None
        _, cls = got
        V_fast = compute_energy_table(n_chk, cls)
        V_naive = compute_energy_table_naive(n_chk, cls)
        AUDIT_STATS["energy_crosscheck_checked"] += 1
        assert V_fast == V_naive
        AUDIT_STATS["energy_crosscheck_passed"] += 1
        _ = analyze_landscape(n_chk, V_fast, [0, 1, 2, 3], elz_max_t=None, verify_chain_on_t=3, verify_rank_naive=True)
    checks.append({"name": "Diamond-3SAT n=8,10 chain axiom + energy + naive rank", "ok": True})

    for ch in checks:
        print(f"  [PASS] {ch['name']}: {ch}")
    return {"checks": checks}


# ============================================================================
# 7. PART 1: DIAMOND-3SAT SAT vs UNSAT (FIXED n = 8, 10, 12) + UNIQUE/MULTI
# ============================================================================

def extract_level_features(an: Dict[str, Any], t: int) -> Dict[str, float]:
    lv = an["levels"][t]
    n0, n1, n2, n3 = lv["cells"]
    b0, b1, b2, b3 = lv["betti"]
    denom = float(n0) if n0 > 0 else 1.0
    return {
        "n0": float(n0),
        "n1": float(n1),
        "n2": float(n2),
        "n3": float(n3),
        "b0": float(b0),
        "b1": float(b1),
        "b2": float(b2),
        "b3": float(b3),
        "chi": float(lv["chi"]),
        "b0_per_v": b0 / denom if n0 > 0 else 0.0,
        "b1_per_v": b1 / denom if n0 > 0 else 0.0,
        "b2_per_v": b2 / denom if n0 > 0 else 0.0,
        "edge_deg": (2.0 * n1 / denom) if n0 > 0 else 0.0,
    }


def run_experiment_1_diamond_sat_vs_unsat() -> Tuple[Dict[str, Any], Dict[int, List[Dict[str, Any]]]]:
    print("\n" + "=" * 88)
    print("PART 1: Diamond-3SAT (d+=d-=6, |Aut|=1) Fixed-n SAT vs UNSAT (n = 8, 10, 12)")
    print("=" * 88)

    configs = [
        (8, 40, [0, 1, 2, 3, 4, 5], None),
        (10, 40, [0, 1, 2, 3, 4, 5], None),
        (12, 30, [0, 1, 2, 3, 4], 5),
    ]

    summary: Dict[str, Any] = {}
    stored_instances: Dict[int, List[Dict[str, Any]]] = {}

    for n, target_each, betti_levels, elz_max_t in configs:
        t0 = time.perf_counter()
        sat_list: List[Dict[str, Any]] = []
        unsat_list: List[Dict[str, Any]] = []
        sd = 1000 * n + 1
        while len(sat_list) < target_each or len(unsat_list) < target_each:
            got = generate_diamond_3sat(n, sd, d=6, require_trivial_aut=True)
            sd += 1
            if got is None:
                continue
            nv, cls = got
            ok_p, msg = verify_diamond_properties(nv, cls, expected_d=6)
            assert ok_p, msg
            V = compute_energy_table(nv, cls)
            n_sols = sum(1 for v in V if v == 0)
            is_unsat = (n_sols == 0)
            if is_unsat and len(unsat_list) >= target_each:
                continue
            if (not is_unsat) and len(sat_list) >= target_each:
                continue
            an = analyze_landscape(
                nv, V, betti_levels, elz_max_t=elz_max_t,
                verify_chain_on_t=(3 if (len(sat_list) + len(unsat_list) == 0) else None),
            )
            rec = {
                "n": nv,
                "seed": sd - 1,
                "status": "UNSAT" if is_unsat else ("UNIQUE_SAT" if n_sols == 1 else "MULTI_SAT"),
                "is_unsat": is_unsat,
                "n_sols": n_sols,
                "clauses": cls,
                "V": V,
                "an": an,
            }
            if is_unsat:
                unsat_list.append(rec)
            else:
                sat_list.append(rec)

        stored_instances[n] = sat_list + unsat_list
        uniq_list = [r for r in sat_list if r["n_sols"] == 1]
        multi_list = [r for r in sat_list if r["n_sols"] >= 2]

        # Build Betti profile table by status
        profiles: Dict[str, Dict[int, Dict[str, float]]] = {}
        for label, group in [
            ("SAT_ALL", sat_list),
            ("UNIQUE_SAT", uniq_list),
            ("MULTI_SAT", multi_list),
            ("UNSAT", unsat_list),
        ]:
            profiles[label] = {}
            for t in betti_levels:
                feats = [extract_level_features(r["an"], t) for r in group]
                profiles[label][t] = {
                    k: (sum(f[k] for f in feats) / len(feats) if feats else 0.0)
                    for k in ("n0", "n1", "n2", "n3", "b0", "b1", "b2", "chi", "b0_per_v", "b1_per_v", "b2_per_v", "edge_deg")
                }

        # Fixed-n ROC AUC (UNSAT vs SAT) at every level t >= 1
        auc_by_level: Dict[int, Dict[str, Dict[str, float]]] = {}
        for t in betti_levels:
            if t == 0:
                continue
            auc_by_level[t] = {}
            for feat in ("n0", "b0", "b1", "b2", "chi", "b0_per_v", "b1_per_v", "b2_per_v", "edge_deg"):
                pos = [extract_level_features(r["an"], t)[feat] for r in unsat_list]
                neg = [extract_level_features(r["an"], t)[feat] for r in sat_list]
                a = roc_auc(pos, neg)
                z = auc_zscore(a, len(pos), len(neg))
                # Also UNSAT vs Unique-SAT (hardest discrimination!)
                neg_u = [extract_level_features(r["an"], t)[feat] for r in uniq_list]
                au = roc_auc(pos, neg_u)
                auc_by_level[t][feat] = {
                    "auc_unsat_vs_sat": round(a, 4),
                    "z_score": round(z, 2),
                    "auc_unsat_vs_uniq": round(au, 4),
                }

        # Persistence stats (both full and strictly t>=1-blind!)
        pers_summary: Dict[str, Any] = {}
        for mode_key in ("elz", "elz_blind1"):
            pers_summary[mode_key] = {"means": {}, "auc_unsat_vs_sat": {}}
            for label, group in [("SAT_ALL", sat_list), ("UNIQUE_SAT", uniq_list), ("MULTI_SAT", multi_list), ("UNSAT", unsat_list)]:
                pers_summary[mode_key]["means"][label] = {}
                for dim_k in ("h0_stats", "h1_stats"):
                    for stat_k in ("count", "mean_life", "max_life", "total_pers", "entropy", "mean_birth", "mean_death"):
                        vals = [r["an"][mode_key][dim_k][stat_k] for r in group]
                        m_val, sd_val = mean_sd(vals)
                        pers_summary[mode_key]["means"][label][f"{dim_k[:2]}_{stat_k}"] = round(m_val, 4)
            for dim_k in ("h0_stats", "h1_stats"):
                for stat_k in ("count", "mean_life", "max_life", "total_pers", "entropy"):
                    pos = [r["an"][mode_key][dim_k][stat_k] for r in unsat_list]
                    neg = [r["an"][mode_key][dim_k][stat_k] for r in sat_list]
                    a = roc_auc(pos, neg)
                    z = auc_zscore(a, len(pos), len(neg))
                    pers_summary[mode_key]["auc_unsat_vs_sat"][f"{dim_k[:2]}_{stat_k}"] = {
                        "auc": round(a, 4),
                        "z": round(z, 2),
                    }

        dt = time.perf_counter() - t0
        print(
            f"\n[n={n}] Collected {len(sat_list)} SAT (Unique={len(uniq_list)}, Multi={len(multi_list)}) "
            f"+ {len(unsat_list)} UNSAT in {dt:.2f}s"
        )
        print("  t |  SAT: |C0|   b0    b1    b2  | UNSAT: |C0|   b0    b1    b2  | AUC(|C0|) AUC(b0) AUC(b1) AUC(b2)")
        for t in betti_levels:
            ps = profiles["SAT_ALL"][t]
            pu = profiles["UNSAT"][t]
            if t == 0:
                print(
                    f"  {t} | {ps['n0']:6.1f} {ps['b0']:5.2f} {ps['b1']:5.2f} {ps['b2']:5.2f} "
                    f"| {pu['n0']:6.1f} {pu['b0']:5.2f} {pu['b1']:5.2f} {pu['b2']:5.2f} |  (exact solution level)"
                )
            else:
                al = auc_by_level[t]
                print(
                    f"  {t} | {ps['n0']:6.1f} {ps['b0']:5.2f} {ps['b1']:5.2f} {ps['b2']:5.2f} "
                    f"| {pu['n0']:6.1f} {pu['b0']:5.2f} {pu['b1']:5.2f} {pu['b2']:5.2f} "
                    f"|   {al['n0']['auc_unsat_vs_sat']:.3f}    {al['b0']['auc_unsat_vs_sat']:.3f}   "
                    f"{al['b1']['auc_unsat_vs_sat']:.3f}   {al['b2']['auc_unsat_vs_sat']:.3f}"
                )
        bl1 = pers_summary["elz_blind1"]["auc_unsat_vs_sat"]
        print(
            f"  [Blind t>=1 Persistence AUC] H0_cnt={bl1['h0_count']['auc']:.3f} (z={bl1['h0_count']['z']:+.2f}), "
            f"H0_totP={bl1['h0_total_pers']['auc']:.3f}, H1_cnt={bl1['h1_count']['auc']:.3f}, "
            f"H1_totP={bl1['h1_total_pers']['auc']:.3f}"
        )

        summary[str(n)] = {
            "n": n,
            "n_sat": len(sat_list),
            "n_uniq": len(uniq_list),
            "n_multi": len(multi_list),
            "n_unsat": len(unsat_list),
            "elz_max_t": elz_max_t,
            "profiles": {k: {str(t): v for t, v in d.items()} for k, d in profiles.items()},
            "auc_by_level": {str(t): v for t, v in auc_by_level.items()},
            "persistence": pers_summary,
        }

    return summary, stored_instances


# ============================================================================
# 8. PART 2: 1-CLAUSE CRITICAL TWINS (Phi^-, Phi) FROM TRACK 29 + SURGERY CONTROL
# ============================================================================

def run_experiment_2_critical_twins(
    stored_instances: Dict[int, List[Dict[str, Any]]]
) -> Dict[str, Any]:
    print("\n" + "=" * 88)
    print("PART 2: Track 29 1-Clause Critical Twins (Phi^-, Phi) vs Non-Critical Surgery Control")
    print("=" * 88)

    out: Dict[str, Any] = {}
    for n, betti_levels, elz_max_t in [(8, [0, 1, 2, 3, 4], None), (10, [0, 1, 2, 3, 4], None), (12, [0, 1, 2, 3, 4], 5)]:
        t0 = time.perf_counter()
        target_twins = 20
        crit_twins: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        ctrl_u2u: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        ctrl_s2s: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

        # Collect from stored + fresh seeds as needed
        pool_unsat = [r for r in stored_instances[n] if r["is_unsat"]]
        pool_sat = [r for r in stored_instances[n] if not r["is_unsat"]]

        # Add extra UNSAT instances if needed to hit 20 critical twins
        extra_sd = 50000 + 1000 * n
        idx_u = 0
        while len(crit_twins) < target_twins:
            if idx_u < len(pool_unsat):
                rec = pool_unsat[idx_u]
                cls = rec["clauses"]
                V_phi = rec["V"]
                an_phi = rec["an"]
                idx_u += 1
            else:
                got = generate_diamond_3sat(n, extra_sd, d=6, require_trivial_aut=True)
                extra_sd += 1
                if got is None:
                    continue
                _, cls = got
                V_phi = compute_energy_table(n, cls)
                if min(V_phi) == 0:
                    continue
                an_phi = analyze_landscape(n, V_phi, betti_levels, elz_max_t=elz_max_t)

            # Find exact critical clauses c* where V(Phi \ {c*}) has min == 0
            # Fast exact check: c is critical iff there exists x with V_phi[x] == 1 that falsifies c!
            ones = [x for x, v in enumerate(V_phi) if v == 1]
            crit_idx = None
            noncrit_idx = None
            for ci, cl in enumerate(cls):
                # Check if any x in ones falsifies cl
                is_crit = False
                for x in ones:
                    falsified = True
                    for lit in cl:
                        bit = (x >> (abs(lit) - 1)) & 1
                        if (lit > 0 and bit == 1) or (lit < 0 and bit == 0):
                            falsified = False
                            break
                    if falsified:
                        is_crit = True
                        break
                if is_crit and crit_idx is None:
                    crit_idx = ci
                elif (not is_crit) and noncrit_idx is None:
                    noncrit_idx = ci
                if crit_idx is not None and noncrit_idx is not None:
                    break

            if crit_idx is not None:
                phi_m = cls[:crit_idx] + cls[crit_idx + 1 :]
                V_m = compute_energy_table(n, phi_m)
                assert min(V_m) == 0, "Critical twin Phi^- must be SAT!"
                an_m = analyze_landscape(n, V_m, betti_levels, elz_max_t=elz_max_t)
                crit_twins.append((an_m, an_phi))

                # Matched non-critical UNSAT->UNSAT control from the SAME formula!
                if noncrit_idx is not None and len(ctrl_u2u) < target_twins:
                    phi_nc = cls[:noncrit_idx] + cls[noncrit_idx + 1 :]
                    V_nc = compute_energy_table(n, phi_nc)
                    assert min(V_nc) >= 1, "Non-critical control must remain UNSAT!"
                    an_nc = analyze_landscape(n, V_nc, betti_levels, elz_max_t=elz_max_t)
                    ctrl_u2u.append((an_nc, an_phi))

        # Matched SAT->SAT control (remove clause 0 from SAT instances)
        for rec in pool_sat[:target_twins]:
            cls = rec["clauses"]
            phi_m = cls[1:]
            V_m = compute_energy_table(n, phi_m)
            assert min(V_m) == 0
            an_m = analyze_landscape(n, V_m, betti_levels, elz_max_t=elz_max_t)
            ctrl_s2s.append((an_m, rec["an"]))

        # Summarize surgical shocks Delta = Phi - Phi^- across all 3 pair types
        def summarize_pairs(pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]]) -> Dict[str, Any]:
            res_p: Dict[str, Any] = {}
            for t in betti_levels:
                if t == 0:
                    continue
                res_p[str(t)] = {}
                for feat in ("n0", "b0", "b1", "b2", "chi"):
                    v_before = [extract_level_features(a, t)[feat] for a, _ in pairs]
                    v_after = [extract_level_features(b, t)[feat] for _, b in pairs]
                    deltas = [b - a for a, b in zip(v_before, v_after)]
                    m_d, sd_d = mean_sd(deltas)
                    auc_pair = roc_auc(v_after, v_before)
                    # Paired direction rate: fraction of pairs where after > before (ties 0.5)
                    paired_up = sum(1.0 if d > 0 else (0.5 if d == 0 else 0.0) for d in deltas) / len(deltas)
                    res_p[str(t)][feat] = {
                        "mean_before": round(sum(v_before) / len(v_before), 3),
                        "mean_after": round(sum(v_after) / len(v_after), 3),
                        "mean_delta": round(m_d, 3),
                        "sd_delta": round(sd_d, 3),
                        "unpaired_auc": round(auc_pair, 4),
                        "paired_up_frac": round(paired_up, 4),
                    }
            # Blind t>=1 H0/H1 persistence shock
            res_p["blind1_pers"] = {}
            for dim_k in ("h0_stats", "h1_stats"):
                for stat_k in ("count", "total_pers", "max_life"):
                    vb = [a["elz_blind1"][dim_k][stat_k] for a, _ in pairs]
                    va = [b["elz_blind1"][dim_k][stat_k] for _, b in pairs]
                    deltas = [y - x for x, y in zip(vb, va)]
                    res_p["blind1_pers"][f"{dim_k[:2]}_{stat_k}"] = {
                        "mean_delta": round(sum(deltas) / len(deltas), 3),
                        "unpaired_auc": round(roc_auc(va, vb), 4),
                    }
            return res_p

        s_crit = summarize_pairs(crit_twins)
        s_u2u = summarize_pairs(ctrl_u2u)
        s_s2s = summarize_pairs(ctrl_s2s)
        dt = time.perf_counter() - t0

        print(f"\n[n={n}] {len(crit_twins)} Critical Twins (SAT->UNSAT) vs {len(ctrl_u2u)} U->U & {len(ctrl_s2s)} S->S controls ({dt:.2f}s)")
        print("  t | Crit(S->U) d|C0|   db0    db1    db2  AUC(b0/b1/b2) | Ctrl(U->U) d|C0|   db0    db1    db2  | Ctrl(S->S)  db0    db1    db2")
        for t in (1, 2, 3, 4):
            sc = s_crit[str(t)]
            su = s_u2u[str(t)]
            ss = s_s2s[str(t)]
            print(
                f"  {t} |           {sc['n0']['mean_delta']:+6.2f} {sc['b0']['mean_delta']:+6.2f} "
                f"{sc['b1']['mean_delta']:+6.2f} {sc['b2']['mean_delta']:+6.2f} "
                f"({sc['b0']['unpaired_auc']:.2f}/{sc['b1']['unpaired_auc']:.2f}/{sc['b2']['unpaired_auc']:.2f}) "
                f"|           {su['n0']['mean_delta']:+6.2f} {su['b0']['mean_delta']:+6.2f} "
                f"{su['b1']['mean_delta']:+6.2f} {su['b2']['mean_delta']:+6.2f} "
                f"|           {ss['b0']['mean_delta']:+6.2f} {ss['b1']['mean_delta']:+6.2f} {ss['b2']['mean_delta']:+6.2f}"
            )

        out[str(n)] = {
            "n": n,
            "n_crit": len(crit_twins),
            "n_u2u": len(ctrl_u2u),
            "n_s2s": len(ctrl_s2s),
            "crit_sat_to_unsat": s_crit,
            "ctrl_unsat_to_unsat": s_u2u,
            "ctrl_sat_to_sat": s_s2s,
        }
    return out


# ============================================================================
# 9. PART 3 & 4: FOUR WORLDS COMPARISON + EXACT PERSISTENCE BARCODES (n = 8, 10)
# ============================================================================

def summarize_world_group(
    name: str,
    n: int,
    analyses: List[Dict[str, Any]],
    betti_levels: Sequence[int],
) -> Dict[str, Any]:
    prof: Dict[str, Dict[str, float]] = {}
    for t in betti_levels:
        feats = [extract_level_features(a, t) for a in analyses]
        prof[str(t)] = {
            k: round(sum(f[k] for f in feats) / len(feats), 4)
            for k in ("n0", "n1", "n2", "n3", "b0", "b1", "b2", "chi", "b0_per_v", "b1_per_v", "b2_per_v")
        }

    # Aggregate full ELZ barcode stats + pooled lifetime histograms
    h0_hist: Counter[int] = Counter()
    h1_hist: Counter[int] = Counter()
    for a in analyses:
        for lv, cnt in a["elz"]["h0_stats"]["life_hist"].items():
            h0_hist[int(lv)] += cnt
        for lv, cnt in a["elz"]["h1_stats"]["life_hist"].items():
            h1_hist[int(lv)] += cnt

    pers = {}
    for dim_k, pref in (("h0_stats", "h0"), ("h1_stats", "h1")):
        for stat_k in ("count", "mean_life", "max_life", "total_pers", "entropy", "mean_birth", "mean_death"):
            vals = [a["elz"][dim_k][stat_k] for a in analyses]
            m_v, sd_v = mean_sd(vals)
            pers[f"{pref}_{stat_k}"] = round(m_v, 4)
            pers[f"{pref}_{stat_k}_sd"] = round(sd_v, 4)
    pers["h0_life_hist_pooled"] = dict(sorted(h0_hist.items()))
    pers["h1_life_hist_pooled"] = dict(sorted(h1_hist.items()))

    return {
        "name": name,
        "n": n,
        "count": len(analyses),
        "mean_V": round(sum(a["mean_V"] for a in analyses) / len(analyses), 4),
        "mean_n_sols": round(sum(a["n_sols"] for a in analyses) / len(analyses), 4),
        "profiles": prof,
        "persistence": pers,
    }


def run_experiment_3_four_worlds(
    stored_instances: Dict[int, List[Dict[str, Any]]]
) -> Dict[str, Any]:
    print("\n" + "=" * 88)
    print("PART 3 & 4: Four Worlds Topological Atlas & Exact ELZ Persistence Barcodes (n = 8, 10)")
    print("=" * 88)

    worlds_out: Dict[str, Any] = {}

    for n in (8, 10):
        t0 = time.perf_counter()
        betti_levels = [0, 1, 2, 3, 4, 5] if n == 8 else [0, 1, 2, 3, 4]
        k_samples = 15 if n == 8 else 12
        rng_shuf = random.Random(9900 + n)
        res_n: Dict[str, Any] = {}

        # (A1) 2-SAT critical (m = n, SAT)
        sat2_crit: List[Dict[str, Any]] = []
        sd = 20000 + 100 * n
        k_2crit = k_samples if n == 8 else 8
        while len(sat2_crit) < k_2crit:
            cls = generate_random_2sat(n, n, sd)
            sd += 1
            V = compute_energy_table(n, cls)
            if min(V) == 0:
                sat2_crit.append(analyze_landscape(n, V, betti_levels, elz_max_t=None, compute_blind1=False))
        res_n["2SAT_crit_SAT"] = summarize_world_group("2SAT_crit_SAT (m=n)", n, sat2_crit, betti_levels)

        # (A2) 2-SAT energy-matched (m = 2n -> E[V] = n/2 == Diamond-3SAT!): SAT and UNSAT
        sat2_m_sat: List[Dict[str, Any]] = []
        sat2_m_unsat: List[Dict[str, Any]] = []
        sd = 25000 + 100 * n
        while len(sat2_m_sat) < k_samples or len(sat2_m_unsat) < k_samples:
            cls = generate_random_2sat(n, 2 * n, sd)
            sd += 1
            V = compute_energy_table(n, cls)
            if min(V) == 0 and len(sat2_m_sat) < k_samples:
                sat2_m_sat.append(analyze_landscape(n, V, betti_levels, elz_max_t=None, compute_blind1=False))
            elif min(V) >= 1 and len(sat2_m_unsat) < k_samples:
                sat2_m_unsat.append(analyze_landscape(n, V, betti_levels, elz_max_t=None, compute_blind1=False))
        res_n["2SAT_match_SAT"] = summarize_world_group("2SAT_match_SAT (m=2n)", n, sat2_m_sat, betti_levels)
        res_n["2SAT_match_UNSAT"] = summarize_world_group("2SAT_match_UNSAT (m=2n)", n, sat2_m_unsat, betti_levels)

        # (B1) Tseitin XOR-SAT (SAT & UNSAT) on exact n edges!
        ts_sat: List[Dict[str, Any]] = []
        ts_unsat: List[Dict[str, Any]] = []
        nv_expected = 6 if n == 8 else 7
        c_rank = n - nv_expected + 1
        expected_b0_sat = 1 << c_rank
        expected_b1_unsat_t1 = (c_rank - 1) * (1 << c_rank) + 1
        for i in range(k_samples):
            _, nv_t, cls_s = generate_tseitin_exact_n(n, 30000 + 100 * n + i, unsat=False)
            V_s = compute_energy_table(n, cls_s)
            an_s = analyze_landscape(n, V_s, betti_levels, elz_max_t=None, compute_blind1=False)
            assert an_s["levels"][0]["betti"][0] == expected_b0_sat, "Tseitin SAT beta_0(0) theorem violation!"
            assert an_s["levels"][1]["betti"][0] == expected_b0_sat, "Tseitin SAT K1 == K0 violation!"
            ts_sat.append(an_s)

            _, _, cls_u = generate_tseitin_exact_n(n, 30000 + 100 * n + i, unsat=True)
            V_u = compute_energy_table(n, cls_u)
            an_u = analyze_landscape(n, V_u, betti_levels, elz_max_t=None, compute_blind1=False)
            assert an_u["levels"][0]["cells"][0] == 0
            assert an_u["levels"][1]["betti"][0] == 1, "Tseitin UNSAT K1 must be connected!"
            assert an_u["levels"][1]["betti"][1] == expected_b1_unsat_t1, (
                f"Tseitin UNSAT beta_1(1) theorem mismatch: {an_u['levels'][1]['betti'][1]} != {expected_b1_unsat_t1}"
            )
            assert an_u["levels"][1]["cells"][2] == 0, "Tseitin UNSAT K1 must have 0 squares!"
            ts_unsat.append(an_u)
        res_n["Tseitin_SAT"] = summarize_world_group(f"Tseitin_SAT (|V|={nv_expected}, c={c_rank})", n, ts_sat, betti_levels)
        res_n["Tseitin_UNSAT"] = summarize_world_group(f"Tseitin_UNSAT (|V|={nv_expected}, c={c_rank})", n, ts_unsat, betti_levels)

        # (B2) Random 3-XOR-SAT (m_eq = n equations -> E[V] = n/2)
        xor_sat: List[Dict[str, Any]] = []
        xor_unsat: List[Dict[str, Any]] = []
        sd = 35000 + 100 * n
        while len(xor_sat) < k_samples or len(xor_unsat) < k_samples:
            cls = generate_random_3xor_cnf(n, n, sd)
            sd += 1
            V = compute_energy_table(n, cls)
            if min(V) == 0 and len(xor_sat) < k_samples:
                xor_sat.append(analyze_landscape(n, V, betti_levels, elz_max_t=None, compute_blind1=False))
            elif min(V) >= 1 and len(xor_unsat) < k_samples:
                xor_unsat.append(analyze_landscape(n, V, betti_levels, elz_max_t=None, compute_blind1=False))
        res_n["Rand3XOR_SAT"] = summarize_world_group("Rand3XOR_SAT (m_eq=n)", n, xor_sat, betti_levels)
        res_n["Rand3XOR_UNSAT"] = summarize_world_group("Rand3XOR_UNSAT (m_eq=n)", n, xor_unsat, betti_levels)

        # (C) Diamond-3SAT (reuse stored instances from Part 1!)
        d_sat = [r["an"] for r in stored_instances[n] if not r["is_unsat"]][:k_samples]
        d_unsat = [r["an"] for r in stored_instances[n] if r["is_unsat"]][:k_samples]
        res_n["Diamond3SAT_SAT"] = summarize_world_group("Diamond-3SAT SAT", n, d_sat, betti_levels)
        res_n["Diamond3SAT_UNSAT"] = summarize_world_group("Diamond-3SAT UNSAT", n, d_unsat, betti_levels)

        # (D1) Shuffled-Null (exact permutation of Diamond-3SAT V(x) -> IDENTICAL |C0(t)| at every t!)
        shuf_sat: List[Dict[str, Any]] = []
        shuf_unsat: List[Dict[str, Any]] = []
        for r in [x for x in stored_instances[n] if not x["is_unsat"]][:k_samples]:
            V_sh = list(r["V"])
            rng_shuf.shuffle(V_sh)
            shuf_sat.append(analyze_landscape(n, V_sh, betti_levels, elz_max_t=None, compute_blind1=False))
        for r in [x for x in stored_instances[n] if x["is_unsat"]][:k_samples]:
            V_sh = list(r["V"])
            rng_shuf.shuffle(V_sh)
            shuf_unsat.append(analyze_landscape(n, V_sh, betti_levels, elz_max_t=None, compute_blind1=False))
        res_n["ShuffledNull_SAT"] = summarize_world_group("Shuffled-Null (matched SAT hist)", n, shuf_sat, betti_levels)
        res_n["ShuffledNull_UNSAT"] = summarize_world_group("Shuffled-Null (matched UNSAT hist)", n, shuf_unsat, betti_levels)

        # (D2) Mini-SPN (8-bit PRESENT S-box 1R, 2R, 3R SAT 1-pair E[V]=4 + 2-pair SAT vs WrongCT UNSAT)
        if n == 8:
            for rds in (1, 2, 3):
                spn_an = [
                    analyze_landscape(8, generate_spn_energy_landscape(8, rds, 40000 + 100 * rds + i, n_pairs=1), betti_levels, elz_max_t=None, compute_blind1=False)
                    for i in range(k_samples)
                ]
                res_n[f"MiniSPN_8b_{rds}R_1pair"] = summarize_world_group(
                    f"Mini-SPN 8b {rds}R (1-pair, E[V]=4)", 8, spn_an, betti_levels
                )
            # 2-pair SAT vs WrongCT UNSAT (2R)
            spn_2p_sat = [
                analyze_landscape(8, generate_spn_energy_landscape(8, 2, 41000 + i, n_pairs=2, wrong_ct=False), betti_levels, elz_max_t=None, compute_blind1=False)
                for i in range(k_samples)
            ]
            spn_2p_unsat = [
                analyze_landscape(8, generate_spn_energy_landscape(8, 2, 41000 + i, n_pairs=2, wrong_ct=True), betti_levels, elz_max_t=None, compute_blind1=False)
                for i in range(k_samples)
            ]
            res_n["MiniSPN_8b_2R_2pair_SAT"] = summarize_world_group("Mini-SPN 8b 2R 2p SAT", 8, spn_2p_sat, betti_levels)
            res_n["MiniSPN_8b_2R_2pair_UNSAT"] = summarize_world_group("Mini-SPN 8b 2R 2p UNSAT", 8, spn_2p_unsat, betti_levels)

        dt = time.perf_counter() - t0
        print(f"\n[n={n}] Four Worlds Complete ({dt:.2f}s):")
        print("  World                        | E[V] | b0(0)  b0(1)  b1(1)  b0(2)  b1(2)  b2(2)  b1(3)  b2(4) | H0_cnt H0_Lmax H0_totP | H1_cnt H1_Lmax H1_totP")
        for key, w in res_n.items():
            p = w["profiles"]
            ps = w["persistence"]
            print(
                f"  {key:28s} | {w['mean_V']:4.2f} | "
                f"{p['0']['b0']:5.1f}  {p['1']['b0']:5.1f}  {p['1']['b1']:5.1f}  "
                f"{p['2']['b0']:5.1f}  {p['2']['b1']:5.1f}  {p['2']['b2']:5.1f}  {p['3']['b1']:5.1f}  {p['4']['b2']:5.1f} | "
                f"{ps['h0_count']:6.1f}  {ps['h0_max_life']:5.2f}  {ps['h0_total_pers']:6.1f} | "
                f"{ps['h1_count']:6.1f}  {ps['h1_max_life']:5.2f}  {ps['h1_total_pers']:6.1f}"
            )

        worlds_out[str(n)] = res_n

    # Extra Tseitin exact exponential scaling verification at 3-regular n = 9 (|V|=6) and n = 12 (|V|=8)
    tseitin_scaling: Dict[str, Any] = {}
    print("\n[Tseitin Exact Exponential Scaling Verification: n = 8, 9, 10, 12]")
    for n_e, nv_e in [(8, 6), (9, 6), (10, 7), (12, 8)]:
        c_r = n_e - nv_e + 1
        exp_b0 = 1 << c_r
        exp_b1_t1 = (c_r - 1) * (1 << c_r) + 1
        _, _, cls_s = generate_tseitin_exact_n(n_e, 39000 + n_e, unsat=False)
        _, _, cls_u = generate_tseitin_exact_n(n_e, 39000 + n_e, unsat=True)
        V_s = compute_energy_table(n_e, cls_s)
        V_u = compute_energy_table(n_e, cls_u)
        lv_s0 = compute_cubical_betti(n_e, V_s, 0)
        lv_s2 = compute_cubical_betti(n_e, V_s, 2)
        lv_u1 = compute_cubical_betti(n_e, V_u, 1)
        lv_u3 = compute_cubical_betti(n_e, V_u, 3) if n_e <= 10 else None
        assert lv_s0["betti"][0] == exp_b0
        assert lv_u1["betti"][0] == 1 and lv_u1["betti"][1] == exp_b1_t1
        print(
            f"  n={n_e:2d} (|V|={nv_e}, c={c_r}): SAT b0(0)={lv_s0['betti'][0]} (exact 2^{c_r}={exp_b0}), "
            f"SAT b1(2)={lv_s2['betti'][1]}, UNSAT b0(1)={lv_u1['betti'][0]}, "
            f"UNSAT b1(1)={lv_u1['betti'][1]} (exact (c-1)*2^c+1={exp_b1_t1})"
        )
        tseitin_scaling[str(n_e)] = {
            "n_edges": n_e,
            "n_vertices": nv_e,
            "cycle_rank": c_r,
            "sat_b0_t0": lv_s0["betti"][0],
            "sat_b0_t0_theory": exp_b0,
            "sat_b1_t2": lv_s2["betti"][1],
            "sat_b2_t2": lv_s2["betti"][2],
            "unsat_n0_t1": lv_u1["cells"][0],
            "unsat_n1_t1": lv_u1["cells"][1],
            "unsat_b0_t1": lv_u1["betti"][0],
            "unsat_b1_t1": lv_u1["betti"][1],
            "unsat_b1_t1_theory": exp_b1_t1,
            "unsat_b1_t3": lv_u3["betti"][1] if lv_u3 else None,
            "unsat_b2_t3": lv_u3["betti"][2] if lv_u3 else None,
        }
    worlds_out["tseitin_scaling"] = tseitin_scaling

    # Extra Mini-SPN 12-bit 2R (n=12, 5 instances, t=0..4) vs Diamond-3SAT n=12
    spn12 = [
        analyze_landscape(12, generate_spn_energy_landscape(12, 2, 42000 + i, n_pairs=1), [0, 1, 2, 3, 4], elz_max_t=5, compute_blind1=False)
        for i in range(5)
    ]
    worlds_out["MiniSPN_12b_2R_1pair"] = summarize_world_group("Mini-SPN 12b 2R (1-pair, E[V]=6)", 12, spn12, [0, 1, 2, 3, 4])
    p12 = worlds_out["MiniSPN_12b_2R_1pair"]["profiles"]
    print(
        f"\n[n=12] Mini-SPN 12b 2R (1-pair, E[V]=6.0): "
        f"b0(1)={p12['1']['b0']:.1f}/|C0|={p12['1']['n0']:.1f}, "
        f"b0(2)={p12['2']['b0']:.1f}/|C0|={p12['2']['n0']:.1f}, "
        f"b1(3)={p12['3']['b1']:.1f}, b2(4)={p12['4']['b2']:.1f}"
    )

    return worlds_out


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    t_start = time.perf_counter()
    os.makedirs(OUT_DIR, exist_ok=True)

    verif = run_verification_suite()
    exp1, stored = run_experiment_1_diamond_sat_vs_unsat()
    exp2 = run_experiment_2_critical_twins(stored)
    exp3 = run_experiment_3_four_worlds(stored)

    elapsed = time.perf_counter() - t_start

    print("\n" + "=" * 88)
    print("FINAL 100% MATHEMATICAL VERIFICATION AUDIT SUMMARY")
    print("=" * 88)
    for k, v in AUDIT_STATS.items():
        print(f"  {k:30s}: {v}")
    assert AUDIT_STATS["euler_checked"] == AUDIT_STATS["euler_passed"] and AUDIT_STATS["euler_checked"] > 0
    assert AUDIT_STATS["elz_betti_checked"] == AUDIT_STATS["elz_betti_passed"] and AUDIT_STATS["elz_betti_checked"] > 0
    assert AUDIT_STATS["elz_full_h0_inf_checked"] == AUDIT_STATS["elz_full_h0_inf_passed"]
    assert AUDIT_STATS["elz_full_h1_inf_checked"] == AUDIT_STATS["elz_full_h1_inf_passed"]
    assert AUDIT_STATS["chain_axiom_checked"] == AUDIT_STATS["chain_axiom_passed"]
    assert AUDIT_STATS["rank_crosscheck_checked"] == AUDIT_STATS["rank_crosscheck_passed"]
    assert AUDIT_STATS["energy_crosscheck_checked"] == AUDIT_STATS["energy_crosscheck_passed"]
    print(f"\nALL INVARIANTS PASSED 100%! Total runtime: {elapsed:.2f}s")

    results = {
        "meta": {
            "track": 53,
            "hypothesis": "G29",
            "title": "Persistent Homology (H0, H1) and Exact F2 Betti Numbers (b0, b1, b2) on SAT Hypercube Landscapes",
            "elapsed_sec": round(elapsed, 2),
            "audit": AUDIT_STATS,
        },
        "verification": verif,
        "exp1_diamond_sat_vs_unsat": exp1,
        "exp2_critical_twins": exp2,
        "exp3_four_worlds": exp3,
    }
    res_path = os.path.join(OUT_DIR, "results.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved results to {res_path}")


if __name__ == "__main__":
    main()
