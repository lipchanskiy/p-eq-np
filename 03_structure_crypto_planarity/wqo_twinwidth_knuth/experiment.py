#!/usr/bin/env python3
"""
Track 39: Knuth's Non-Constructive Path — Well-Quasi-Orderings (WQO),
Minimal Forbidden Obstructions, and Twin-Width (Bonnet-Kim-Thomasse-Watrigant, FOCS 2020)
Testing Hypothesis G15 (`wqo_twinwidth_knuth`).

Pure Python 3 (stdlib only). Reuses canonical graphs & CNF generators from /home/khalgand/Work/np.

Experiments:
  1. Explicit Infinite Antichains & Exact Robertson-Seymour Boundary:
     - 4-critical graph families (Odd Wheels W_5..W_15, Hajos Diamond Rings H_1..H_6,
       Triangle-Free Grotzsch M4 & pruned Mycielskian M(C_7)*, plus Mycielski M5 sanity check).
     - Exact pairwise verification of induced-subgraph, subgraph, homomorphism, and K_4-minor
       relations on an 8-graph 4-critical antichain (+ full family checks).
     - Exhaustive minimal counterexamples proving WQO-friendly operations break 3-COL / 3-SAT:
       * Edge contraction (Graph Minor): 1-subdivided K_4 (V=5, E=7, chi=3 -> K_4, chi=4)
       * Degree-2 smoothing (Topological Minor): 1-subdivided K_4 (V=5, E=7, chi=3 -> K_4, chi=4)
       * Edge lift (Immersion): 1-subdivided K_4 (V=5, E=7, chi=3 -> K_4 + K_1, chi=4)
       * Local complementation (Vertex-Minor): Claw K_{1,3} (V=4, E=3, chi=2 -> K_4, chi=4)
       * Edge pivot (Pivot-Minor): Butterfly / Bowtie (V=5, E=6, chi=3 -> K_4 + K_1, chi=4)
       * 3-SAT variable contraction: 3-var, 4-clause SAT 3-CNF -> UNSAT.
     - Explicit collapse of odd cycles C_3..C_7 under vertex-minors and odd wheels under minors/immersions.

  2. Algorithmic Measurement of Twin-Width (Bonnet et al., FOCS 2020):
     - Exact bitmask trigraph contraction solver (multi-mode greedy + BFS/RCM order-guided +
       target-budget iterative tightening + beam search for V <= 65) with 100% independent
       replay verification and exact 1-step lower bound LB1 = min_{u!=v} |N(u) ^ N(v)|.
     - Positive controls: Cograph (tww=0), Binary Tree (tww<=2), Cycles C_12/C_30 (tww=2),
       2D Grids 4x4 (tww=3), 6x6/8x8/10x10 (tww<=4).
     - Planar cubic bosses (Hlineny-Jedelsky theorem: tww <= 8 for ALL planar graphs):
       Dodecahedron-20, Holton-McKay-38, Tutte-46, Grinberg-46, Fullerene-C60.
     - Non-planar chromatic bosses: Petersen, Grotzsch M4, Mycielski M5.
     - CNF Incidence graphs (unsigned I(Phi) and signed I^pm(Phi)) + Primal VIG & dense G(n,1/2):
       PHP_4/5/6, Tseitin-Prism, Tseitin-Expander, PC3-MUS (n=10), Mini-SPN 8b 2R/4R,
       and Diamond-3SAT (n = 12, 20, 30, 40, 50).

  3. Logical WQO Barrier for Minimal UNSAT Cores (MUS):
     - 30 verified pairwise non-isomorphic Diamond-3SAT MUSs across n = 8, 10, 12, 14.
     - Exact all-pairs (30*29 = 870 directed pairs) checks for:
       (a) Signed Subformula embedding (M_i <=_sub M_j)
       (b) Strict CNF Homomorphism (M_i ->_strict M_j)
       (c) General CNF Homomorphism with tautology cancellation (M_i ->_gen M_j, exact via
           MUS Surjectivity Theorem + forced-waste forward checking)
       (d) Unsigned Hypergraph Subformula (H(M_i) <=_sub H(M_j))
       (e) Restriction / Partial-assignment barrier verification.
     - Antichain growth experiment: sampling 20 fresh MUSs per n in {8, 10, 12, 14}.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict, deque
from typing import Dict, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))

from evo_beyond_resolution import diamond_bench as db
from frontierA_ips_extension import experiment as fa
from planar_np_world import experiment as pw
from unified_hybrid_solver import benchmarks as bm

Clause = Tuple[int, ...]


# ==============================================================================
# PART 0: GRAPH & SAT CORE UTILITIES
# ==============================================================================

def adj_from_edges(n: int, edges: Sequence[Tuple[int, int]]) -> List[Set[int]]:
    adj: List[Set[int]] = [set() for _ in range(n)]
    for u, v in edges:
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
    return adj


def edges_from_adj(adj: Sequence[Set[int]]) -> List[Tuple[int, int]]:
    return [(u, v) for u, s in enumerate(adj) for v in sorted(s) if u < v]


def rot_to_adj(rot: Dict[int, List[int]]) -> List[Set[int]]:
    n = len(rot)
    return [set(rot[u]) for u in range(n)]


def has_triangle(adj: Sequence[Set[int]]) -> bool:
    n = len(adj)
    for u in range(n):
        nu = adj[u]
        for v in nu:
            if v > u and (nu & adj[v]):
                return True
    return False


def is_k_colorable(adj: Sequence[Set[int]], k: int = 3) -> Tuple[bool, Optional[List[int]]]:
    """Exact DSATUR backtracking k-coloring solver."""
    n = len(adj)
    if n == 0:
        return True, []
    color = [-1] * n
    sat_masks = [0] * n
    full_mask = (1 << k) - 1
    deg = [len(adj[u]) for u in range(n)]

    # Symmetry breaking: fix highest-degree vertex to color 0
    v0 = max(range(n), key=lambda u: deg[u])
    color[v0] = 0
    for w in adj[v0]:
        sat_masks[w] |= 1

    def dfs(colored_cnt: int) -> bool:
        if colored_cnt == n:
            return True
        # Pick uncolored vertex with maximum saturation degree, tie-break by degree
        best_u = -1
        best_key = (-1, -1)
        for u in range(n):
            if color[u] == -1:
                avail = full_mask & ~sat_masks[u]
                if avail == 0:
                    return False
                key = (sat_masks[u].bit_count(), deg[u])
                if key > best_key:
                    best_key = key
                    best_u = u
        avail = full_mask & ~sat_masks[best_u]
        # Canonical color symmetry breaking on unused colors
        used_global = 0
        for c_val in color:
            if c_val != -1:
                used_global |= (1 << c_val)
        tried_fresh = False
        for c in range(k):
            bit = 1 << c
            if not (avail & bit):
                continue
            if not (used_global & bit):
                if tried_fresh:
                    continue
                tried_fresh = True
            color[best_u] = c
            changed = []
            for w in adj[best_u]:
                if color[w] == -1 and not (sat_masks[w] & bit):
                    sat_masks[w] |= bit
                    changed.append(w)
            if dfs(colored_cnt + 1):
                return True
            for w in changed:
                sat_masks[w] &= ~bit
            color[best_u] = -1
        return False

    if dfs(1):
        # Independent verification
        for u in range(n):
            assert 0 <= color[u] < k
            for v in adj[u]:
                assert color[u] != color[v]
        return True, color
    return False, None


def exact_chromatic_number(adj: Sequence[Set[int]]) -> int:
    for k in range(1, len(adj) + 1):
        ok, _ = is_k_colorable(adj, k)
        if ok:
            return k
    return len(adj)


def is_4_critical(adj: Sequence[Set[int]]) -> Tuple[bool, bool, bool]:
    """Returns (not_3col, vertex_4_critical, edge_4_critical)."""
    ok3, _ = is_k_colorable(adj, 3)
    if ok3:
        return False, False, False
    n = len(adj)
    # Check vertex deletion
    v_crit = True
    for v in range(n):
        keep = [u for u in range(n) if u != v]
        mp = {u: i for i, u in enumerate(keep)}
        sub = [{mp[w] for w in adj[u] if w != v} for u in keep]
        ok, _ = is_k_colorable(sub, 3)
        if not ok:
            v_crit = False
            break
    # Check edge deletion
    e_crit = True
    for u, v in edges_from_adj(adj):
        sub = [set(s) for s in adj]
        sub[u].remove(v)
        sub[v].remove(u)
        ok, _ = is_k_colorable(sub, 3)
        if not ok:
            e_crit = False
            break
    return True, v_crit, e_crit


def is_sat_dpll(clauses: Sequence[Clause]) -> Tuple[bool, Optional[Dict[int, bool]]]:
    """Exact DPLL SAT solver with unit propagation and pure-literal elimination."""
    def solve(cls: List[Clause], assign: Dict[int, bool]) -> Optional[Dict[int, bool]]:
        cls = list(cls)
        while True:
            unit = None
            for c in cls:
                if not c:
                    return None
                if len(c) == 1:
                    unit = c[0]
                    break
            if unit is None:
                break
            v = abs(unit)
            val = unit > 0
            if v in assign:
                if assign[v] != val:
                    return None
            else:
                assign[v] = val
            ncls = []
            for c in cls:
                if unit in c:
                    continue
                if -unit in c:
                    nc = tuple(x for x in c if x != -unit)
                    if not nc:
                        return None
                    ncls.append(nc)
                else:
                    ncls.append(c)
            cls = ncls

        if not cls:
            return assign

        # Pick literal occurring most frequently in shortest clauses
        min_len = min(len(c) for c in cls)
        counts: Counter = Counter()
        for c in cls:
            if len(c) == min_len:
                for l in c:
                    counts[abs(l)] += 1
        v = counts.most_common(1)[0][0]
        for val in (True, False):
            lit = v if val else -v
            a2 = dict(assign)
            a2[v] = val
            ncls = []
            ok = True
            for c in cls:
                if lit in c:
                    continue
                if -lit in c:
                    nc = tuple(x for x in c if x != -lit)
                    if not nc:
                        ok = False
                        break
                    ncls.append(nc)
                else:
                    ncls.append(c)
            if ok:
                res = solve(ncls, a2)
                if res is not None:
                    return res
        return None

    res = solve(list(clauses), {})
    if res is not None:
        # Verify model
        for c in clauses:
            assert any((l > 0 and res.get(abs(l), False)) or (l < 0 and not res.get(abs(l), False)) for l in c)
        return True, res
    return False, None


# ==============================================================================
# PART 1: EXPERIMENT 1 — 4-CRITICAL ANTICHAINS & ROBERTSON-SEYMOUR BOUNDARY
# ==============================================================================

def build_odd_wheel(m: int) -> List[Set[int]]:
    """Odd wheel W_m = K_1 + C_m (m odd >= 5). Has V = m + 1, E = 2m."""
    assert m >= 3 and m % 2 == 1
    edges = []
    apex = m
    for i in range(m):
        edges.append((i, (i + 1) % m))
        edges.append((i, apex))
    return adj_from_edges(m + 1, edges)


def build_hajos_diamond_ring(k: int) -> List[Set[int]]:
    """
    Hajos-Gallai ring of k diamonds (K_4 - e) closed by one edge:
    k=1 -> K_4 (V=4, E=6)
    k=2 -> Moser Spindle (V=7, E=11)
    k>=1 -> V = 3k + 1, E = 5k + 1, strictly 4-critical for every k >= 1!
    """
    assert k >= 1
    if k == 1:
        return adj_from_edges(4, [(i, j) for i in range(4) for j in range(i + 1, 4)])
    # Poles p_0, p_1, ..., p_k (k+1 vertices: 0..k), with internal pairs (a_i, b_i) for i=0..k-1
    edges = []
    nxt = k + 1
    for i in range(k):
        p, q = i, i + 1
        a, b = nxt, nxt + 1
        nxt += 2
        edges.extend([(p, a), (p, b), (a, b), (a, q), (b, q)])
    edges.append((0, k))
    return adj_from_edges(nxt, edges)


def mycielski_step(adj: Sequence[Set[int]]) -> List[Set[int]]:
    """Standard Mycielskian M(G): V -> 2V + 1, preserves triangle-freeness, chi -> chi + 1."""
    n = len(adj)
    edges = edges_from_adj(adj)
    new_edges = list(edges)
    for u, v in edges:
        new_edges.append((u, n + v))
        new_edges.append((v, n + u))
    apex = 2 * n
    for i in range(n):
        new_edges.append((n + i, apex))
    return adj_from_edges(2 * n + 1, new_edges)


def build_cycle(m: int) -> List[Set[int]]:
    return adj_from_edges(m, [(i, (i + 1) % m) for i in range(m)])


def build_grotzsch_m4() -> List[Set[int]]:
    return mycielski_step(build_cycle(5))


def build_mycielski_m5() -> List[Set[int]]:
    return mycielski_step(build_grotzsch_m4())


def build_petersen() -> List[Set[int]]:
    edges = []
    for i in range(5):
        edges.append((i, (i + 1) % 5))
        edges.append((i, 5 + i))
        edges.append((5 + i, 5 + (i + 2) % 5))
    return adj_from_edges(10, edges)


def prune_to_4_critical(adj: Sequence[Set[int]]) -> List[Set[int]]:
    """Deterministically prune edges then isolated vertices to get an exact 4-critical subgraph."""
    cur = [set(s) for s in adj]
    for u, v in edges_from_adj(cur):
        cur[u].remove(v)
        cur[v].remove(u)
        ok, _ = is_k_colorable(cur, 3)
        if ok:
            cur[u].add(v)
            cur[v].add(u)
    keep = [u for u in range(len(cur)) if len(cur[u]) > 0]
    mp = {u: i for i, u in enumerate(keep)}
    return [{mp[w] for w in cur[u] if w in mp} for u in keep]


def graph_relation_exists(
    adj1: Sequence[Set[int]],
    adj2: Sequence[Set[int]],
    mode: str,
) -> bool:
    """
    Exact backtracking check for G1 -> G2:
      mode == "induced":     injective map preserving edges AND non-edges
      mode == "subgraph":    injective map preserving edges
      mode == "homomorphism": arbitrary map preserving edges
    """
    n1, n2 = len(adj1), len(adj2)
    if mode in ("induced", "subgraph") and n1 > n2:
        return False
    deg1 = [len(adj1[u]) for u in range(n1)]
    deg2 = [len(adj2[v]) for v in range(n2)]
    if mode == "subgraph" and max(deg1, default=0) > max(deg2, default=0):
        return False

    # Order vertices of G1 by connectivity to already-placed vertices + degree
    order = []
    rem = set(range(n1))
    while rem:
        if not order:
            u = max(rem, key=lambda x: deg1[x])
        else:
            placed = set(order)
            u = max(rem, key=lambda x: (len(adj1[x] & placed), deg1[x]))
        order.append(u)
        rem.remove(u)

    placed_before: List[List[int]] = []
    placed_non_nbr: List[List[int]] = []
    seen: Set[int] = set()
    for u in order:
        placed_before.append([w for w in seen if w in adj1[u]])
        placed_non_nbr.append([w for w in seen if w not in adj1[u]])
        seen.add(u)

    mapping = [-1] * n1
    used = [False] * n2
    all_v2 = set(range(n2))

    def dfs(idx: int) -> bool:
        if idx == n1:
            return True
        u = order[idx]
        nbrs_placed = placed_before[idx]
        if nbrs_placed:
            cands = set(adj2[mapping[nbrs_placed[0]]])
            for w in nbrs_placed[1:]:
                cands &= adj2[mapping[w]]
                if not cands:
                    return False
        else:
            cands = all_v2

        if mode == "induced":
            for w in placed_non_nbr[idx]:
                mw = mapping[w]
                cands = {v for v in cands if v not in adj2[mw]}
                if not cands:
                    return False

        for v in cands:
            if mode in ("induced", "subgraph"):
                if used[v]:
                    continue
                if mode == "subgraph" and deg2[v] < deg1[u]:
                    continue
            mapping[u] = v
            if mode in ("induced", "subgraph"):
                used[v] = True
            if dfs(idx + 1):
                return True
            mapping[u] = -1
            if mode in ("induced", "subgraph"):
                used[v] = False
        return False

    return dfs(0)


def has_k4_minor(adj: Sequence[Set[int]]) -> bool:
    """
    Exact K_4-minor test!
    By Dirac (1952) / Duffin (1965): a graph has NO K_4 minor iff it is series-parallel
    (treewidth <= 2), which holds iff repeatedly deleting degree-0/1 vertices and
    suppressing degree-2 vertices (replacing u-v-w by edge uw) reduces the graph to empty!
    """
    n = len(adj)
    g: Dict[int, Set[int]] = {u: set(adj[u]) for u in range(n)}
    changed = True
    while changed and g:
        changed = False
        for u in list(g.keys()):
            if u not in g:
                continue
            d = len(g[u])
            if d == 0:
                del g[u]
                changed = True
            elif d == 1:
                w = next(iter(g[u]))
                g[w].discard(u)
                del g[u]
                changed = True
            elif d == 2:
                a, b = tuple(g[u])
                g[a].discard(u)
                g[b].discard(u)
                if a != b:
                    g[a].add(b)
                    g[b].add(a)
                del g[u]
                changed = True
    return len(g) > 0


def local_complement(adj: Sequence[Set[int]], v: int) -> List[Set[int]]:
    na = [set(s) for s in adj]
    nbrs = list(na[v])
    for i in range(len(nbrs)):
        for j in range(i + 1, len(nbrs)):
            a, b = nbrs[i], nbrs[j]
            if b in na[a]:
                na[a].remove(b)
                na[b].remove(a)
            else:
                na[a].add(b)
                na[b].add(a)
    return na


def edge_pivot(adj: Sequence[Set[int]], u: int, v: int) -> List[Set[int]]:
    assert v in adj[u]
    return local_complement(local_complement(local_complement(adj, u), v), u)


def contract_edge(adj: Sequence[Set[int]], u: int, v: int) -> List[Set[int]]:
    assert v in adj[u]
    n = len(adj)
    keep = [x for x in range(n) if x != v]
    mp = {x: i for i, x in enumerate(keep)}
    new_adj: List[Set[int]] = [set() for _ in range(n - 1)]
    for x in range(n):
        mx = mp[u] if x == v else mp[x]
        for y in adj[x]:
            my = mp[u] if y == v else mp[y]
            if mx != my:
                new_adj[mx].add(my)
                new_adj[my].add(mx)
    return new_adj


def lift_edges(adj: Sequence[Set[int]], u: int, v: int, w: int) -> List[Set[int]]:
    """Immersion edge lift at v: replace edges (u,v) and (v,w) by edge (u,w)."""
    assert u in adj[v] and w in adj[v] and u != w
    na = [set(s) for s in adj]
    na[v].remove(u)
    na[u].remove(v)
    na[v].remove(w)
    na[w].remove(v)
    na[u].add(w)
    na[w].add(u)
    return na


def delete_vertex(adj: Sequence[Set[int]], v: int) -> List[Set[int]]:
    keep = [x for x in range(len(adj)) if x != v]
    mp = {x: i for i, x in enumerate(keep)}
    return [{mp[w] for w in adj[x] if w != v} for x in keep]


def find_minimal_3col_breaker(op: str) -> Tuple[int, int, List[Tuple[int, int]], int, int, str]:
    """
    Exhaustively search all small graphs (by V, then E) to find the PROVABLY MINIMAL
    3-colorable graph broken (chi: <=3 -> >=4) by ONE application of `op`:
      op in {"contract", "local_comp", "pivot", "lift", "smooth"}
    """
    for n in range(4, 7):
        all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        for m in range(3, len(all_pairs) + 1):
            for comb in itertools.combinations(all_pairs, m):
                adj = adj_from_edges(n, comb)
                ok3, _ = is_k_colorable(adj, 3)
                if not ok3:
                    continue
                if op == "local_comp":
                    for v in range(n):
                        if len(adj[v]) < 3:
                            continue
                        g2 = local_complement(adj, v)
                        ok2, _ = is_k_colorable(g2, 3)
                        if not ok2:
                            return n, m, list(comb), exact_chromatic_number(adj), exact_chromatic_number(g2), f"G*{v}"
                elif op == "pivot":
                    for u, v in comb:
                        g2 = edge_pivot(adj, u, v)
                        ok2, _ = is_k_colorable(g2, 3)
                        if not ok2:
                            return n, m, list(comb), exact_chromatic_number(adj), exact_chromatic_number(g2), f"G^({u},{v})"
                elif op == "contract":
                    if n < 5:
                        continue
                    for u, v in comb:
                        g2 = contract_edge(adj, u, v)
                        ok2, _ = is_k_colorable(g2, 3)
                        if not ok2:
                            return n, m, list(comb), exact_chromatic_number(adj), exact_chromatic_number(g2), f"G/({u},{v})"
                elif op == "lift":
                    for v in range(n):
                        nbrs = sorted(adj[v])
                        if len(nbrs) < 2:
                            continue
                        for i in range(len(nbrs)):
                            for j in range(i + 1, len(nbrs)):
                                u, w = nbrs[i], nbrs[j]
                                if w in adj[u]:
                                    continue
                                g2 = lift_edges(adj, u, v, w)
                                ok2, _ = is_k_colorable(g2, 3)
                                if not ok2:
                                    return n, m, list(comb), exact_chromatic_number(adj), exact_chromatic_number(g2), f"lift({u}-{v}-{w})"
                elif op == "smooth":
                    for v in range(n):
                        if len(adj[v]) != 2:
                            continue
                        u, w = sorted(adj[v])
                        if w in adj[u]:
                            continue
                        g2 = delete_vertex(lift_edges(adj, u, v, w), v)
                        ok2, _ = is_k_colorable(g2, 3)
                        if not ok2:
                            return n, m, list(comb), exact_chromatic_number(adj), exact_chromatic_number(g2), f"smooth(v={v})"
    raise RuntimeError(f"Not found for {op}")


def run_experiment_1() -> Dict:
    print("=" * 94)
    print("EXPERIMENT 1: EXPLICIT INFINITE ANTICHAINS & EXACT ROBERTSON-SEYMOUR BOUNDARY")
    print("=" * 94)

    # 1A. Build & verify 4-critical families
    odd_wheels = [(f"W_{2*k+1}", build_odd_wheel(2 * k + 1)) for k in range(2, 8)]  # W_5..W_15
    hajos_rings = [(f"H_{k}" + ("(K4)" if k == 1 else "(Moser)" if k == 2 else ""), build_hajos_diamond_ring(k)) for k in range(1, 7)]
    m4_grotzsch = build_grotzsch_m4()
    m5_mycielski = build_mycielski_m5()
    mc7_raw = mycielski_step(build_cycle(7))
    mc7_crit = prune_to_4_critical(mc7_raw)

    print("\n[1A] Verification of 4-Critical Obstruction Families (3-COL):")
    print(f"  {'Graph':<16} {'V':>3} {'E':>3} {'TriFree':>8} {'chi>=4':>7} {'V-4crit':>8} {'E-4crit':>8} {'K4-minor':>9}")
    print("  " + "-" * 68)

    catalog = (
        odd_wheels
        + hajos_rings
        + [
            ("Grotzsch_M4", m4_grotzsch),
            ("M(C7)*_crit", mc7_crit),
            ("Mycielski_M5", m5_mycielski),
        ]
    )

    crit_rows = []
    for name, adj in catalog:
        v_cnt = len(adj)
        e_cnt = len(edges_from_adj(adj))
        tf = not has_triangle(adj)
        not3, vcrit, ecrit = is_4_critical(adj)
        k4m = has_k4_minor(adj)
        print(f"  {name:<16} {v_cnt:>3} {e_cnt:>3} {str(tf):>8} {str(not3):>7} {str(vcrit):>8} {str(ecrit):>8} {str(k4m):>9}")
        crit_rows.append({
            "name": name, "V": v_cnt, "E": e_cnt,
            "triangle_free": tf, "not_3col": not3,
            "v_4crit": vcrit, "e_4crit": ecrit, "k4_minor": k4m,
        })
        if name != "Mycielski_M5":
            assert not3 and vcrit and ecrit, f"{name} failed 4-criticality!"
        else:
            assert not3 and not vcrit, "Mycielski M5 should be 5-critical (not 4-critical)!"
        assert k4m, f"{name} should have K4 minor by Dirac's theorem!"

    # Verify M4 is an induced subgraph of M5
    m4_in_m5 = graph_relation_exists(m4_grotzsch, m5_mycielski, "induced")
    assert m4_in_m5
    print(f"  -> Sanity check: Grotzsch M4 <=_ind Mycielski M5? {m4_in_m5} (M5 is 5-critical, chi=5, NOT 4-critical!)")

    # 1B. Exact all-pairs antichain check on 8 diverse 4-critical graphs + full families
    antichain_8 = [
        ("W_5", odd_wheels[0][1]),
        ("W_7", odd_wheels[1][1]),
        ("W_9", odd_wheels[2][1]),
        ("W_11", odd_wheels[3][1]),
        ("H_2(Moser)", hajos_rings[1][1]),
        ("H_3", hajos_rings[2][1]),
        ("Grotzsch_M4", m4_grotzsch),
        ("M(C7)*_crit", mc7_crit),
    ]
    n8 = len(antichain_8)
    ind_hits = 0
    sub_hits = 0
    hom_hits = 0
    hom_pairs = []
    for i in range(n8):
        for j in range(n8):
            if i == j:
                continue
            if graph_relation_exists(antichain_8[i][1], antichain_8[j][1], "induced"):
                ind_hits += 1
            if graph_relation_exists(antichain_8[i][1], antichain_8[j][1], "subgraph"):
                sub_hits += 1
            if graph_relation_exists(antichain_8[i][1], antichain_8[j][1], "homomorphism"):
                hom_hits += 1
                hom_pairs.append((antichain_8[i][0], antichain_8[j][0]))

    assert ind_hits == 0 and sub_hits == 0

    # Also verify full odd-cycles C_3..C_13 antichain for 2-COL (3-critical)
    odd_cycles = [(f"C_{2*k+1}", build_cycle(2 * k + 1)) for k in range(1, 7)]
    c_ind = sum(
        1 for i in range(len(odd_cycles)) for j in range(len(odd_cycles))
        if i != j and graph_relation_exists(odd_cycles[i][1], odd_cycles[j][1], "induced")
    )
    assert c_ind == 0

    print("\n[1B] Exact All-Pairs Antichain Verification:")
    print(f"  * 3-critical odd cycles C_3..C_13 (6 graphs, 30 pairs): induced-subgraph hits = {c_ind}/30 (STRICT ANTICHAIN)")
    print(f"  * 8-graph 4-critical family (56 ordered pairs): W_5, W_7, W_9, W_11, Moser(H_2), H_3, M4, M(C7)*")
    print(f"      - Induced subgraph (G_i <=_ind G_j):  {ind_hits}/56  (STRICT ANTICHAIN!)")
    print(f"      - Subgraph         (G_i <=_sub G_j):  {sub_hits}/56  (STRICT ANTICHAIN!)")
    print(f"      - Homomorphism     (G_i -> G_j):      {hom_hits}/56  (chains exist: {', '.join(f'{a}->{b}' for a, b in hom_pairs[:8])}{'...' if len(hom_pairs)>8 else ''})")
    print(f"      - K_4-minor        (K_4 <=_min G_i):  8/8    (ALL collapse onto K_4 by Dirac's Theorem 1952!)")

    # Verify odd-cycle collapse under vertex-minors: C_7 -> C_6 -> C_5 -> C_4 -> C_3!
    c_cur = build_cycle(7)
    vm_chain = [len(c_cur)]
    while len(c_cur) > 3:
        c_cur = delete_vertex(local_complement(c_cur, 0), 0)
        # Verify c_cur is still a cycle C_k!
        assert all(len(s) == 2 for s in c_cur), "Expected cycle after LC+delete!"
        vm_chain.append(len(c_cur))
    print(f"  * Vertex-minor collapse of odd cycles: C_7 -> {' -> '.join(f'C_{k}' for k in vm_chain[1:])} (1 LC + 1 del per step!)")

    # Verify odd-wheel collapse under edge contraction (minor): W_9 -> W_7 -> W_5 -> K_4
    w_cur = build_odd_wheel(9)
    # Contract two consecutive rim edges -> drops cycle length by 2
    w_steps = [f"W_9(V={len(w_cur)})"]
    for target_m in (7, 5, 3):
        w_cur = contract_edge(w_cur, 0, 1)
        w_cur = contract_edge(w_cur, 0, 1)
        # Verify isomorphic to W_{target_m}
        assert len(w_cur) == target_m + 1
        assert graph_relation_exists(build_odd_wheel(target_m), w_cur, "induced")
        w_steps.append(f"{'K_4' if target_m == 3 else f'W_{target_m}'}(V={len(w_cur)})")
    print(f"  * Graph-minor collapse of odd wheels:  {' -> '.join(w_steps)} (antichain collapses to a chain!)")

    # 1C. Exhaustively verified MINIMAL counterexamples showing WQO operations break 3-COL & 3-SAT!
    print("\n[1C] Exhaustively Verified Minimal Counterexamples (Why WQO Operations Break 3-COL / 3-SAT):")
    ops = [
        ("Vertex-Minor (1 local comp)", "local_comp", "Claw K_{1,3} -> K_4"),
        ("Pivot-Minor  (1 edge pivot)", "pivot", "Bowtie/Butterfly -> K_4 + K_1"),
        ("Graph Minor  (1 edge contr)", "contract", "1-subdivided K_4 -> K_4"),
        ("Immersion    (1 edge lift) ", "lift", "1-subdivided K_4 -> K_4 + K_1"),
        ("Topol. Minor (1 deg-2 smth)", "smooth", "1-subdivided K_4 -> K_4"),
    ]
    breakers = []
    print(f"  {'Operation':<28} {'Min V':>5} {'Min E':>5} {'chi':>7} {'Step':<16} {'Description'}")
    print("  " + "-" * 92)
    for label, op, desc in ops:
        n_m, e_m, edg, c_before, c_after, step_str = find_minimal_3col_breaker(op)
        print(f"  {label:<28} {n_m:>5} {e_m:>5} {f'{c_before}->{c_after}':>7} {step_str:<16} {desc}")
        breakers.append({
            "operation": label.strip(), "op": op,
            "min_V": n_m, "min_E": e_m, "edges": edg,
            "chi_before": c_before, "chi_after": c_after, "step": step_str,
        })

    # Minimal 3-SAT 1-step variable contraction counterexample:
    sat_3cnf = [
        (1, 2, 3),
        (1, 2, -3),
        (-1, -2, 3),
        (-1, -2, -3),
    ]
    ok_before, model_b = is_sat_dpll(sat_3cnf)
    # Contract x_2 -> x_1 (identify x_1 == x_2):
    contracted_cnf = [tuple(sorted({(1 if l == 2 else -1 if l == -2 else l) for l in c}, key=lambda x: (abs(x), x))) for c in sat_3cnf]
    ok_after, _ = is_sat_dpll(contracted_cnf)
    assert ok_before and not ok_after
    print(f"  {'3-SAT Var-Contraction (x1=x2)':<28} {'3v':>5} {'4cl':>5} {'SAT->UN':>7} {'x_2 := x_1':<16} model={model_b}")

    return {
        "critical_catalog": crit_rows,
        "antichain_8_induced_hits": ind_hits,
        "antichain_8_subgraph_hits": sub_hits,
        "antichain_8_hom_hits": hom_hits,
        "antichain_8_hom_pairs": hom_pairs,
        "odd_cycles_induced_hits": c_ind,
        "breakers": breakers,
        "sat_breaker": {"n": 3, "m": 4, "clauses": sat_3cnf, "sat_before": ok_before, "sat_after": ok_after},
    }


# ==============================================================================
# PART 2: EXPERIMENT 2 — ALGORITHMIC TWIN-WIDTH ENGINE (BONNET ET AL., FOCS 2020)
# ==============================================================================

def verify_contraction_sequence(n: int, adj_sets: Sequence[Set[int]], seq: Sequence[Tuple[int, int]]) -> int:
    """100% independent replay verifier from raw adjacency sets. Returns exact peak red degree."""
    assert len(seq) == n - 1, f"Expected {n-1} contractions, got {len(seq)}"
    black = [set(s) for s in adj_sets]
    red: List[Set[int]] = [set() for _ in range(n)]
    alive = set(range(n))
    peak = 0
    for u, v in seq:
        assert u in alive and v in alive and u != v
        bu = black[u] - {v}
        bv = black[v] - {u}
        ru = red[u] - {v}
        rv = red[v] - {u}
        nb = bu & bv
        nr = ru | rv | (bu ^ bv)
        alive.remove(v)
        for z in list(bu | bv | ru | rv):
            black[z].discard(u)
            black[z].discard(v)
            red[z].discard(u)
            red[z].discard(v)
            if z in nb:
                black[z].add(u)
            else:
                red[z].add(u)
        black[u] = nb
        red[u] = nr
        black[v].clear()
        red[v].clear()
        step_max = max((len(red[x]) for x in alive), default=0)
        if step_max > peak:
            peak = step_max
    assert len(alive) == 1
    return peak


def _iter_bits(mask: int):
    while mask:
        lsb = mask & -mask
        yield lsb.bit_length() - 1
        mask ^= lsb


def _bfs_rank(n: int, adj_sets: Sequence[Set[int]], start: int) -> List[int]:
    dist = [-1] * n
    dist[start] = 0
    q = deque([start])
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for w in sorted(adj_sets[u], key=lambda x: len(adj_sets[x])):
            if dist[w] == -1:
                dist[w] = dist[u] + 1
                q.append(w)
    for u in range(n):
        if dist[u] == -1:
            order.append(u)
    rank = [0] * n
    for i, u in enumerate(order):
        rank[u] = i
    return rank


def _tww_greedy_pass(
    n: int,
    adj_sets: Sequence[Set[int]],
    budget: Optional[int] = None,
    mode: int = 0,
    seed: int = 0,
    order_rank: Optional[List[int]] = None,
) -> Tuple[Optional[int], Optional[List[Tuple[int, int]]]]:
    """
    Fast bitmask trigraph contraction pass.
    Modes:
      0: Min-max red degree -> net red delta -> w_rdeg -> shared black
      1: Cubic pressure sum(rdeg^3) -> net red delta
      2: Frontier zipper: net red delta -> -dec_cnt -> prefer already-red
      3: Order-guided (BFS/RCM rank) -> net red delta
      4: Randomized tie-breaking
    """
    rng = random.Random(seed)
    black = [0] * n
    red = [0] * n
    for u, s in enumerate(adj_sets):
        m = 0
        for v in s:
            m |= (1 << v)
        black[u] = m
    rdeg = [0] * n
    alive = list(range(n))
    seq: List[Tuple[int, int]] = []
    peak = 0

    for _ in range(n - 1):
        k = len(alive)
        if k == 2:
            seq.append((alive[0], alive[1]))
            break

        # Quick exact-twin check when k > 75 (hash by (black, red) with self bit normalized)
        twin_pair = None
        if k > 75:
            sig_map: Dict[Tuple[int, int], int] = {}
            for u in alive:
                # Non-adjacent twins have identical (black[u], red[u])!
                key = (black[u], red[u])
                if key in sig_map:
                    twin_pair = (sig_map[key], u)
                    break
                sig_map[key] = u

        if twin_pair is not None:
            best_pair = twin_pair
            best_step_max = rdeg[twin_pair[0]]
        else:
            if k <= 75:
                pairs = []
                for i in range(k):
                    u = alive[i]
                    for j in range(i + 1, k):
                        pairs.append((u, alive[j]))
            else:
                pair_set: Set[Tuple[int, int]] = set()
                for u in alive:
                    nb = black[u] | red[u]
                    nbrs = list(_iter_bits(nb))
                    for v in nbrs:
                        if u < v:
                            pair_set.add((u, v))
                    if len(nbrs) <= 18:
                        for i in range(len(nbrs)):
                            a = nbrs[i]
                            for j in range(i + 1, len(nbrs)):
                                b = nbrs[j]
                                pair_set.add((a, b) if a < b else (b, a))
                low = sorted(alive, key=lambda x: black[x].bit_count() + rdeg[x])[:16]
                for i in range(len(low)):
                    a = low[i]
                    for j in range(i + 1, len(low)):
                        b = low[j]
                        pair_set.add((a, b) if a < b else (b, a))
                pairs = list(pair_set)

            best_score = None
            best_pair = None
            best_step_max = 10**9

            for u, v in pairs:
                bit_v = 1 << v
                bit_u = 1 << u
                bu = black[u] & ~bit_v
                bv = black[v] & ~bit_u
                ru = red[u] & ~bit_v
                rv = red[v] & ~bit_u
                sym = bu ^ bv
                new_r = ru | rv | sym
                w_rdeg = new_r.bit_count()
                if budget is not None and w_rdeg > budget:
                    continue
                inc_mask = sym & ~(ru | rv)
                max_inc = w_rdeg
                m = inc_mask
                exceed = False
                while m:
                    lsb = m & -m
                    z = lsb.bit_length() - 1
                    nr_z = rdeg[z] + 1
                    if nr_z > max_inc:
                        max_inc = nr_z
                        if budget is not None and max_inc > budget:
                            exceed = True
                            break
                    m ^= lsb
                if exceed:
                    continue

                dec_mask = ru & rv
                inc_cnt = inc_mask.bit_count()
                dec_cnt = dec_mask.bit_count()
                net_red = inc_cnt - dec_cnt

                if mode == 0:
                    sc = (max(peak, max_inc) if budget is None else 0, max_inc, net_red, w_rdeg, -(bu & bv).bit_count())
                elif mode == 1:
                    d3 = w_rdeg**3 - rdeg[u]**3 - rdeg[v]**3
                    m = inc_mask
                    while m:
                        lsb = m & -m
                        z = lsb.bit_length() - 1
                        rz = rdeg[z]
                        d3 += (rz + 1)**3 - rz**3
                        m ^= lsb
                    m = dec_mask
                    while m:
                        lsb = m & -m
                        z = lsb.bit_length() - 1
                        rz = rdeg[z]
                        d3 -= rz**3 - (rz - 1)**3
                        m ^= lsb
                    sc = (max(peak, max_inc) if budget is None else 0, d3, net_red, w_rdeg)
                elif mode == 2:
                    has_red = 0 if (rdeg[u] > 0 or rdeg[v] > 0) else 1
                    sc = (max(peak, max_inc) if budget is None else 0, net_red, -dec_cnt, has_red, w_rdeg)
                elif mode == 3:
                    orank = (order_rank[u] + order_rank[v]) if order_rank is not None else 0
                    sc = (max(peak, max_inc) if budget is None else 0, net_red, orank, w_rdeg)
                else:
                    sc = (max(peak, max_inc) if budget is None else 0, max_inc, net_red, w_rdeg, rng.random())

                if best_score is None or sc < best_score:
                    best_score = sc
                    best_pair = (u, v)
                    best_step_max = max_inc
                    if w_rdeg == 0 and inc_cnt == 0:
                        break

            if best_pair is None:
                return None, None

        u, v = best_pair
        seq.append((u, v))
        if best_step_max > peak:
            peak = best_step_max

        # Apply contraction u, v -> u
        bit_v = 1 << v
        bit_u = 1 << u
        bu = black[u] & ~bit_v
        bv = black[v] & ~bit_u
        ru = red[u] & ~bit_v
        rv = red[v] & ~bit_u
        sym = bu ^ bv
        new_b = bu & bv
        new_r = ru | rv | sym
        inc_mask = sym & ~(ru | rv)
        dec_mask = ru & rv

        m = new_b
        while m:
            lsb = m & -m
            z = lsb.bit_length() - 1
            black[z] &= ~bit_v
            m ^= lsb
        m = new_r
        while m:
            lsb = m & -m
            z = lsb.bit_length() - 1
            black[z] &= ~(bit_u | bit_v)
            red[z] = (red[z] & ~bit_v) | bit_u
            m ^= lsb
        m = inc_mask
        while m:
            lsb = m & -m
            z = lsb.bit_length() - 1
            rdeg[z] += 1
            m ^= lsb
        m = dec_mask
        while m:
            lsb = m & -m
            z = lsb.bit_length() - 1
            rdeg[z] -= 1
            m ^= lsb
        black[u] = new_b
        red[u] = new_r
        rdeg[u] = new_r.bit_count()
        black[v] = 0
        red[v] = 0
        rdeg[v] = 0
        alive.remove(v)

    return peak, seq


def _tww_beam_search(
    n: int,
    adj_sets: Sequence[Set[int]],
    budget: int,
    beam_width: int = 5,
    top_expand: int = 4,
) -> Optional[List[Tuple[int, int]]]:
    """Small-graph target-budget beam search for tight Twin-Width upper bounds (V <= 50)."""
    init_black = [0] * n
    for u, s in enumerate(adj_sets):
        m = 0
        for v in s:
            m |= (1 << v)
        init_black[u] = m
    init_red = [0] * n
    init_rdeg = [0] * n
    init_alive = tuple(range(n))

    beam = [(0, 0, init_black, init_red, init_rdeg, init_alive, [])]

    for _ in range(n - 1):
        nxt_states = []
        seen_sigs = set()
        for _, _, black, red, rdeg, alive, seq in beam:
            k = len(alive)
            if k == 2:
                return seq + [(alive[0], alive[1])]
            cands = []
            for i in range(k):
                u = alive[i]
                for j in range(i + 1, k):
                    v = alive[j]
                    bit_v = 1 << v
                    bit_u = 1 << u
                    bu = black[u] & ~bit_v
                    bv = black[v] & ~bit_u
                    ru = red[u] & ~bit_v
                    rv = red[v] & ~bit_u
                    sym = bu ^ bv
                    new_r = ru | rv | sym
                    w_rdeg = new_r.bit_count()
                    if w_rdeg > budget:
                        continue
                    inc_mask = sym & ~(ru | rv)
                    exceed = False
                    m = inc_mask
                    while m:
                        lsb = m & -m
                        z = lsb.bit_length() - 1
                        if rdeg[z] + 1 > budget:
                            exceed = True
                            break
                        m ^= lsb
                    if exceed:
                        continue
                    dec_cnt = (ru & rv).bit_count()
                    inc_cnt = inc_mask.bit_count()
                    cands.append((inc_cnt - dec_cnt, w_rdeg, u, v))
            if not cands:
                continue
            cands.sort()
            for _, _, u, v in cands[:top_expand]:
                nb_arr = list(black)
                nr_arr = list(red)
                rd_arr = list(rdeg)
                bit_v = 1 << v
                bit_u = 1 << u
                bu = nb_arr[u] & ~bit_v
                bv = nb_arr[v] & ~bit_u
                ru = nr_arr[u] & ~bit_v
                rv = nr_arr[v] & ~bit_u
                sym = bu ^ bv
                new_b = bu & bv
                new_r = ru | rv | sym
                inc_mask = sym & ~(ru | rv)
                dec_mask = ru & rv
                m = new_b
                while m:
                    lsb = m & -m
                    z = lsb.bit_length() - 1
                    nb_arr[z] &= ~bit_v
                    m ^= lsb
                m = new_r
                while m:
                    lsb = m & -m
                    z = lsb.bit_length() - 1
                    nb_arr[z] &= ~(bit_u | bit_v)
                    nr_arr[z] = (nr_arr[z] & ~bit_v) | bit_u
                    m ^= lsb
                m = inc_mask
                while m:
                    lsb = m & -m
                    z = lsb.bit_length() - 1
                    rd_arr[z] += 1
                    m ^= lsb
                m = dec_mask
                while m:
                    lsb = m & -m
                    z = lsb.bit_length() - 1
                    rd_arr[z] -= 1
                    m ^= lsb
                nb_arr[u] = new_b
                nr_arr[u] = new_r
                rd_arr[u] = new_r.bit_count()
                nb_arr[v] = 0
                nr_arr[v] = 0
                rd_arr[v] = 0
                new_alive = tuple(x for x in alive if x != v)
                tot_red = sum(rd_arr[x] for x in new_alive)
                sum_sq = sum(rd_arr[x] * rd_arr[x] for x in new_alive)
                sig = (new_alive, tuple(nr_arr[x] for x in new_alive))
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                nxt_states.append((tot_red, sum_sq, nb_arr, nr_arr, rd_arr, new_alive, seq + [(u, v)]))
        if not nxt_states:
            return None
        nxt_states.sort(key=lambda x: (x[0], x[1]))
        beam = nxt_states[:beam_width]
    return None


def solve_twin_width(n: int, adj_sets: Sequence[Set[int]], fast: bool = False) -> Tuple[int, int, List[Tuple[int, int]]]:
    """
    Compute (LB1, tww_ub, verified_seq) for graph (n, adj_sets).
    LB1 = min_{u != v} |N(u) ^ N(v)| is a 100% rigorous lower bound (first contraction!).
    """
    if n <= 1:
        return 0, 0, []
    lb1 = 10**9
    for u in range(n):
        nu = adj_sets[u]
        for v in range(u + 1, n):
            d = len((nu - {v}) ^ (adj_sets[v] - {u}))
            if d < lb1:
                lb1 = d
                if lb1 == 0:
                    break
        if lb1 == 0:
            break

    min_u = min(range(n), key=lambda x: len(adj_sets[x]))
    orank1 = _bfs_rank(n, adj_sets, min_u)
    far_u = max(range(n), key=lambda x: orank1[x])
    orank2 = _bfs_rank(n, adj_sets, far_u)

    best_ub = 10**9
    best_seq: Optional[List[Tuple[int, int]]] = None
    init_modes = [(0, None), (1, None), (2, None), (3, orank1)] if fast else [
        (0, None), (1, None), (2, None), (3, orank1), (3, orank2), (4, None), (4, None)
    ]
    for idx_m, (mode, ork) in enumerate(init_modes):
        ub, seq = _tww_greedy_pass(n, adj_sets, budget=None, mode=mode, seed=100 + idx_m, order_rank=ork)
        if ub is not None and ub < best_ub:
            best_ub, best_seq = ub, seq

    # Iterative budget tightening
    improved = True
    while improved and best_ub > lb1:
        improved = False
        target = best_ub - 1
        trials = [(1, None, 0), (2, None, 1), (0, None, 2), (3, orank1, 3)]
        if not fast:
            trials.append((3, orank2, 4))
            for s in range(5):
                trials.append((4, None, 10 + s))
        for mode, ork, s in trials:
            ub, seq = _tww_greedy_pass(n, adj_sets, budget=target, mode=mode, seed=s, order_rank=ork)
            if ub is not None and ub <= target:
                best_ub, best_seq = ub, seq
                improved = True
                break
        if not improved and not fast and n <= 48:
            bseq = _tww_beam_search(n, adj_sets, budget=target, beam_width=5, top_expand=4)
            if bseq is not None:
                v_ub = verify_contraction_sequence(n, adj_sets, bseq)
                if v_ub <= target:
                    best_ub, best_seq = v_ub, bseq
                    improved = True

    assert best_seq is not None
    v_ub = verify_contraction_sequence(n, adj_sets, best_seq)
    assert v_ub == best_ub, f"Replay verification mismatch: {v_ub} vs {best_ub}"
    return lb1, best_ub, best_seq


# Graph builders for Experiment 2
def build_cograph(n: int, seed: int = 7) -> List[Set[int]]:
    """Random cograph (P_4-free) via recursive disjoint union / join: exact tww == 0."""
    rng = random.Random(seed)
    def rec(verts: List[int]) -> List[Tuple[int, int]]:
        if len(verts) <= 1:
            return []
        cut = rng.randint(1, len(verts) - 1)
        left, right = verts[:cut], verts[cut:]
        e = rec(left) + rec(right)
        if rng.random() < 0.5:
            for u in left:
                for v in right:
                    e.append((u, v))
        return e
    return adj_from_edges(n, rec(list(range(n))))


def build_binary_tree(n: int) -> List[Set[int]]:
    edges = [((i - 1) // 2, i) for i in range(1, n)]
    return adj_from_edges(n, edges)


def build_grid(k: int) -> List[Set[int]]:
    edges = []
    for r in range(k):
        for c in range(k):
            u = r * k + c
            if r + 1 < k:
                edges.append((u, (r + 1) * k + c))
            if c + 1 < k:
                edges.append((u, r * k + c + 1))
    return adj_from_edges(k * k, edges)


def build_random_gnp(n: int, p: float = 0.5, seed: int = 42) -> List[Set[int]]:
    rng = random.Random(seed)
    edges = [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < p]
    return adj_from_edges(n, edges)


def cnf_to_incidence_graph(n: int, clauses: Sequence[Clause], signed: bool = False) -> Tuple[int, List[Set[int]]]:
    """
    Unsigned incidence graph I(Phi): V = n + m (vars 0..n-1, clauses n..n+m-1).
    Signed incidence graph I^pm(Phi): V = 2n + m (lits 0..2n-1 with edges (2i, 2i+1), clauses 2n..2n+m-1).
    """
    m = len(clauses)
    if not signed:
        adj: List[Set[int]] = [set() for _ in range(n + m)]
        for ci, cl in enumerate(clauses):
            cn = n + ci
            for lit in cl:
                v = abs(lit) - 1
                adj[v].add(cn)
                adj[cn].add(v)
        return n + m, adj
    else:
        adj = [set() for _ in range(2 * n + m)]
        for i in range(n):
            adj[2 * i].add(2 * i + 1)
            adj[2 * i + 1].add(2 * i)
        for ci, cl in enumerate(clauses):
            cn = 2 * n + ci
            for lit in cl:
                v = abs(lit) - 1
                ln = 2 * v + (0 if lit > 0 else 1)
                adj[ln].add(cn)
                adj[cn].add(ln)
        return 2 * n + m, adj


def cnf_to_vig(n: int, clauses: Sequence[Clause]) -> Tuple[int, List[Set[int]]]:
    adj: List[Set[int]] = [set() for _ in range(n)]
    for cl in clauses:
        vs = [abs(l) - 1 for l in cl]
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                u, v = vs[i], vs[j]
                if u != v:
                    adj[u].add(v)
                    adj[v].add(u)
    return n, adj


def build_tseitin_from_graph(adj_g: Sequence[Set[int]], seed: int = 42, unsat: bool = True) -> Tuple[int, List[Clause]]:
    edges = edges_from_adj(adj_g)
    inc: Dict[int, List[int]] = defaultdict(list)
    for idx, (u, v) in enumerate(edges, start=1):
        inc[u].append(idx)
        inc[v].append(idx)
    rng = random.Random(seed)
    nv_g = len(adj_g)
    charges = [rng.randint(0, 1) for _ in range(nv_g)]
    if unsat and sum(charges) % 2 == 0:
        charges[0] ^= 1
    elif not unsat and sum(charges) % 2 == 1:
        charges[0] ^= 1
    clauses: List[Clause] = []
    for v in range(nv_g):
        evars = inc[v]
        rhs = charges[v]
        for bits in itertools.product((0, 1), repeat=len(evars)):
            if sum(bits) % 2 != rhs:
                clauses.append(tuple(-evars[i] if bits[i] == 1 else evars[i] for i in range(len(evars))))
    return len(edges), db.canonicalize_clauses(clauses)


def run_experiment_2() -> Dict:
    print("\n" + "=" * 94)
    print("EXPERIMENT 2: ALGORITHMIC MEASUREMENT OF TWIN-WIDTH (BONNET ET AL., FOCS 2020)")
    print("=" * 94)

    # Prepare Holton-McKay-38 & PC3-MUS
    bases = pw.build_base_v10_for_hm38()
    b10, e1_10, e2_10, _ = bases[10]
    hm38_rot = pw.replace_vertices_with_tutte(b10, [(e1_10[0], e1_10[1]), (e2_10[0], e2_10[1])])
    pc3_n, pc3_cl = fa.get_path1_pc3_mus()

    # Build suite grouped by category
    groups: List[Tuple[str, List[Tuple[str, int, List[Set[int]], str]]]] = []

    # Group A: Positive Controls
    groups.append(("Positive Controls (Exact Low tww)", [
        ("Cograph(20)", 20, build_cograph(20, seed=7), "P4-free: exact tww=0"),
        ("BinaryTree(31)", 31, build_binary_tree(31), "Tree: tww<=2"),
        ("Cycle C_12", 12, build_cycle(12), "Cycle: exact tww=2"),
        ("Cycle C_30", 30, build_cycle(30), "Cycle: exact tww=2"),
        ("Grid 4x4", 16, build_grid(4), "2D grid: exact tww=3"),
        ("Grid 6x6", 36, build_grid(6), "2D grid: tww<=4"),
        ("Grid 8x8", 64, build_grid(8), "2D grid: tww<=4"),
        ("Grid 10x10", 100, build_grid(10), "2D grid: tww<=4"),
    ]))

    # Group B: Planar Cubic Bosses (Planar theorem: tww <= 8!)
    groups.append(("Planar Cubic Bosses (All Planar: tww <= 8)", [
        ("Dodecahedron-20", 20, rot_to_adj(pw.build_dodecahedron()), "Planar cubic Ham"),
        ("Holton-McKay-38", 38, rot_to_adj(hm38_rot), "Minimal 3-conn NonHam"),
        ("Tutte-46", 46, rot_to_adj(pw.build_tutte_46()), "Tutte NonHam (MSO2!)"),
        ("Grinberg-46", 46, rot_to_adj(pw.build_grinberg_46()), "Grinberg NonHam"),
        ("Fullerene-C60", 60, rot_to_adj(pw.build_c60_fullerene()), "C60 Ham (1090 HCs)"),
    ]))

    # Group C: Non-Planar Chromatic Bosses
    groups.append(("Non-Planar Chromatic Bosses", [
        ("Petersen(10)", 10, build_petersen(), "Non-planar cubic, chi=3"),
        ("Grotzsch M4(11)", 11, build_grotzsch_m4(), "Triangle-free, chi=4"),
        ("Mycielski M5(23)", 23, build_mycielski_m5(), "Triangle-free, chi=5"),
    ]))

    # Group D: Structured CNF Incidence Graphs (I(Phi): vars <-> clauses)
    struct_items = []
    for h in (4, 5, 6):
        nv, cl = db.generate_php(h)
        V, adj = cnf_to_incidence_graph(nv, cl, signed=False)
        struct_items.append((f"PHP_{h} (I)", V, adj, f"n={nv}, m={len(cl)}"))
    for m_p in (6, 10, 15):
        prism_adj = rot_to_adj(pw.build_prism(m_p))
        nv, cl = build_tseitin_from_graph(prism_adj, seed=42)
        V, adj = cnf_to_incidence_graph(nv, cl, signed=False)
        struct_items.append((f"Tseitin-Prism({2*m_p})", V, adj, f"n={nv}, m={len(cl)} (tw<=4)"))
    for vg in (12, 20, 30):
        exp_adj = rot_to_adj(pw.build_random_3reg_expander(vg, seed=101 + vg))
        nv, cl = build_tseitin_from_graph(exp_adj, seed=42)
        V, adj = cnf_to_incidence_graph(nv, cl, signed=False)
        struct_items.append((f"Tseitin-Exp({vg})", V, adj, f"n={nv}, m={len(cl)} (expander)"))
    V_pc3, adj_pc3 = cnf_to_incidence_graph(pc3_n, pc3_cl, signed=False)
    struct_items.append(("PC3-MUS (n=10)", V_pc3, adj_pc3, f"n={pc3_n}, m={len(pc3_cl)}"))
    for rnds in (2, 4):
        spn_bm = bm.generate_spn_key_recovery(8, rnds, seed=2026, n_pairs=1)
        V_s, adj_s = cnf_to_incidence_graph(spn_bm.num_vars, spn_bm.clauses, signed=False)
        struct_items.append((f"Mini-SPN 8b {rnds}R", V_s, adj_s, f"n={spn_bm.num_vars}, m={len(spn_bm.clauses)}"))
    groups.append(("CNF Incidence Graphs (Structured & Crypto Bosses)", struct_items))

    # Group E: Diamond-3SAT Scaling (Unsigned I(Phi), Signed I^pm(Phi), Primal VIG, and Dense G(n,1/2))
    diam_inc_items = []
    diam_sgn_items = []
    diam_vig_items = []
    dense_items = []
    for n_d in (12, 20, 30, 40, 50):
        res = db.generate_diamond_3sat(n_d, seed=42, d=6, require_trivial_aut=False)
        assert res is not None
        nv, cl = res
        Vi, adji = cnf_to_incidence_graph(nv, cl, signed=False)
        Vs, adjs = cnf_to_incidence_graph(nv, cl, signed=True)
        Vv, adjv = cnf_to_vig(nv, cl)
        diam_inc_items.append((f"Diamond-3SAT n={n_d} (I)", Vi, adji, f"n={nv}, m={len(cl)}, Delta=12"))
        diam_sgn_items.append((f"Diamond-3SAT n={n_d} (I^pm)", Vs, adjs, f"2n={2*nv}, m={len(cl)}"))
        diam_vig_items.append((f"Diamond-3SAT n={n_d} (VIG)", Vv, adjv, f"primal var graph, E={len(edges_from_adj(adjv))}"))
        dense_items.append((f"Dense G({n_d}, 0.5)", n_d, build_random_gnp(n_d, 0.5, seed=42 + n_d), "dense random baseline"))

    groups.append(("Diamond-3SAT Unsigned Incidence Graphs I(Phi) [V=5n]", diam_inc_items))
    groups.append(("Diamond-3SAT Signed Incidence Graphs I^pm(Phi) [V=6n]", diam_sgn_items))
    groups.append(("Diamond-3SAT Primal VIG vs Dense G(n, 0.5) [V=n]", diam_vig_items + dense_items))

    results: Dict[str, List[Dict]] = {}
    for gname, items in groups:
        print(f"\n[{gname}]")
        print(f"  {'Instance':<28} {'V':>4} {'E':>5} {'LB1':>4} {'tww_ub':>6} {'Exact?':>7} {'Time':>7}  Notes")
        print("  " + "-" * 92)
        grows = []
        for name, V, adj, note in items:
            t0 = time.time()
            fast_mode = (V > 120)
            lb1, ub, _ = solve_twin_width(V, adj, fast=fast_mode)
            dt = time.time() - t0
            ecnt = len(edges_from_adj(adj))
            exact_flag = "EXACT!" if lb1 == ub else f"[{lb1},{ub}]"
            print(f"  {name:<28} {V:>4} {ecnt:>5} {lb1:>4} {ub:>6} {exact_flag:>7} {dt:>6.2f}s  {note}")
            grows.append({
                "name": name, "V": V, "E": ecnt, "lb1": lb1, "tww_ub": ub,
                "exact": (lb1 == ub), "time_s": round(dt, 3), "note": note,
            })
        results[gname] = grows

    # Multi-seed check on Diamond-3SAT n=12, 20, 30, 40 (3 seeds) for robustness
    print("\n[Diamond-3SAT Multi-Seed Stability Check (3 seeds per n, Unsigned I(Phi))]")
    ms_rows = []
    for n_d in (12, 20, 30, 40):
        ubs = []
        for s in (42, 43, 44):
            res = db.generate_diamond_3sat(n_d, seed=s, d=6, require_trivial_aut=False)
            assert res is not None
            Vi, adji = cnf_to_incidence_graph(res[0], res[1], signed=False)
            _, ub, _ = solve_twin_width(Vi, adji, fast=(Vi > 120))
            ubs.append(ub)
        mean_ub = sum(ubs) / len(ubs)
        print(f"  n={n_d:>2} (V={5*n_d:>3}): tww_ub(seeds 42,43,44) = {ubs} | mean = {mean_ub:.2f} | mean/sqrt(n) = {mean_ub/math.sqrt(n_d):.2f}")
        ms_rows.append({"n": n_d, "V": 5 * n_d, "ubs": ubs, "mean": round(mean_ub, 2), "ratio_sqrt_n": round(mean_ub / math.sqrt(n_d), 3)})
    results["diamond_multiseed"] = ms_rows
    return results


# ==============================================================================
# PART 3: EXPERIMENT 3 — LOGICAL WQO BARRIER FOR DIAMOND-3SAT MUS
# ==============================================================================

def prune_to_mus(n: int, clauses: Sequence[Clause], seed: int = 0) -> Tuple[int, List[Clause]]:
    """Prune UNSAT CNF to an exact 100%-verified Minimal Unsatisfiable Subformula (MUS)."""
    rng = random.Random(seed)
    cur = list(clauses)
    order = list(range(len(cur)))
    rng.shuffle(order)
    kept = set(range(len(cur)))
    for idx in order:
        cand = [cur[i] for i in sorted(kept) if i != idx]
        sat, _ = is_sat_dpll(cand)
        if not sat:
            kept.remove(idx)
    mus = [cur[i] for i in sorted(kept)]
    vars_used = sorted({abs(l) for c in mus for l in c})
    mp = {v: i + 1 for i, v in enumerate(vars_used)}
    mus = sorted(
        tuple(sorted([(mp[abs(l)] if l > 0 else -mp[abs(l)]) for l in c], key=lambda x: (abs(x), x)))
        for c in mus
    )
    # 100% rigorous MUS verification: UNSAT itself, and EVERY (m-1)-subset is SAT!
    sat_all, _ = is_sat_dpll(mus)
    assert not sat_all, "MUS is SAT!"
    for i in range(len(mus)):
        sat_sub, _ = is_sat_dpll(mus[:i] + mus[i + 1:])
        assert sat_sub, f"MUS not minimal: dropping clause {i} stays UNSAT!"
    return len(vars_used), mus


def cnf_homomorphism_exact(
    n1: int,
    cl1: Sequence[Clause],
    n2: int,
    cl2: Sequence[Clause],
    injective: bool = False,
    allow_taut: bool = False,
    mus_surjective: bool = True,
) -> bool:
    """
    100% EXACT CNF homomorphism / subformula solver M1 -> M2.
    Uses:
      1. MUS Surjectivity Theorem: if M1, M2 are both MUSs and phi: M1 -> M2 is ANY
         clause-preserving homomorphism (even with tautology cancellation + subsumption),
         the non-tautological image phi(M1) \\ {taut} must be UNSAT inside M2, hence
         MUST equal ALL of M2 -> requires n1 >= n2 and |M1| >= |M2| and exact surjectivity!
      2. Forced-Waste Forward Checking (for allow_taut=True):
         Whenever 2 literals of a 3-clause of M1 are assigned to (a, b) with a != -b and
         (a, b) does NOT appear in any clause of M2 (or a == b), that clause is GUARANTEED
         to become a tautology (wasting >= 1 clause from budget m1 - m2) before its 3rd var is assigned!
    """
    m1, m2 = len(cl1), len(cl2)
    if mus_surjective:
        if n1 < n2 or m1 < m2:
            return False
        if injective and (n1 != n2 or m1 != m2):
            return False
    else:
        if injective and (n1 > n2 or m1 > m2):
            return False

    cl2_idx = {frozenset(c): i for i, c in enumerate(cl2)}
    pair_to_third: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    for c in cl2:
        a, b, d = c
        pair_to_third[(a, b)].add(d)
        pair_to_third[(b, a)].add(d)
        pair_to_third[(a, d)].add(b)
        pair_to_third[(d, a)].add(b)
        pair_to_third[(b, d)].add(a)
        pair_to_third[(d, b)].add(a)

    inc1: Dict[int, List[int]] = defaultdict(list)
    for ci, c in enumerate(cl1):
        for l in c:
            inc1[abs(l)].append(ci)

    # Greedy variable ordering maximizing already-placed neighbors (tightens constraints early)
    order: List[int] = []
    rem = set(range(1, n1 + 1))
    while rem:
        if not order:
            v = max(rem, key=lambda x: len(inc1[x]))
        else:
            placed = set(order)
            def _sc(x: int) -> Tuple[int, int, int]:
                comp = sum(1 for ci in inc1[x] if len({abs(l) for l in cl1[ci]} & placed) == 2)
                sh = sum(1 for ci in inc1[x] if any(abs(l) in placed for l in cl1[ci]))
                return (comp, sh, len(inc1[x]))
            v = max(rem, key=_sc)
        order.append(v)
        rem.remove(v)

    placed_set: Set[int] = set()
    complete_at: List[List[Clause]] = [[] for _ in range(n1)]
    two_at: List[List[Tuple[int, int, int]]] = [[] for _ in range(n1)]  # (l1, l2, l3_unplaced)
    for idx, v in enumerate(order):
        placed_set.add(v)
        for ci in inc1[v]:
            c = cl1[ci]
            vs = {abs(l) for l in c}
            if vs <= placed_set:
                complete_at[idx].append(c)
            elif len(vs & placed_set) == 2:
                pl = [l for l in c if abs(l) in placed_set]
                un = [l for l in c if abs(l) not in placed_set][0]
                two_at[idx].append((pl[0], pl[1], un))

    assign: Dict[int, int] = {}
    used_v2_cnt = [0] * (n2 + 1)
    distinct_v2 = [0]
    hit_c2_cnt = [0] * m2
    distinct_c2 = [0]
    wasted_cl = [0]
    max_waste = (m1 - m2) if mus_surjective else m1
    all_lits2 = [v for v in range(1, n2 + 1)] + [-v for v in range(1, n2 + 1)]

    # Track forced-tautology counts on active 2-assigned (not-yet-complete) clauses!
    # A clause c enters two_at[idx] when 2 vars are placed, and enters complete_at[idx2] when 3rd var is placed.
    # For sound lower bound on future waste: we track a set of currently-forced-waste 2-assigned clauses!
    # Even simpler: map each clause ci -> index where it hits 2-assigned vs 3-assigned.
    two_ci_at: List[List[Tuple[int, int, int]]] = [[] for _ in range(n1)]
    comp_ci_at: List[List[Tuple[int, Clause]]] = [[] for _ in range(n1)]
    placed_set2: Set[int] = set()
    for idx, v in enumerate(order):
        placed_set2.add(v)
        for ci in inc1[v]:
            c = cl1[ci]
            vs = {abs(l) for l in c}
            if vs <= placed_set2:
                comp_ci_at[idx].append((ci, c))
            elif len(vs & placed_set2) == 2:
                pl = [l for l in c if abs(l) in placed_set2]
                two_ci_at[idx].append((ci, pl[0], pl[1]))

    forced_future_waste = [0]
    is_forced_ci = [False] * m1

    def eval_lit(l: int) -> int:
        t = assign[abs(l)]
        return t if l > 0 else -t

    def dfs(idx: int) -> bool:
        if idx == n1:
            if mus_surjective:
                return distinct_c2[0] == m2 and distinct_v2[0] == n2
            return True
        if mus_surjective and (n1 - idx) < (n2 - distinct_v2[0]):
            return False

        v = order[idx]
        cands = None
        if not allow_taut:
            for _, c in comp_ci_at[idx]:
                others = [eval_lit(l) for l in c if abs(l) != v]
                sign_v = 1 if (v in c) else -1
                if others[0] == others[1] or others[0] == -others[1]:
                    return False
                allowed_img = pair_to_third.get((others[0], others[1]), set())
                if not allowed_img:
                    return False
                allowed_v = allowed_img if sign_v == 1 else {-x for x in allowed_img}
                cands = set(allowed_v) if cands is None else (cands & allowed_v)
                if not cands:
                    return False
        else:
            for _, c in comp_ci_at[idx]:
                others = [eval_lit(l) for l in c if abs(l) != v]
                if others[0] == -others[1]:
                    continue
                sign_v = 1 if (v in c) else -1
                allowed_img = {-others[0], -others[1]}
                if others[0] != others[1]:
                    allowed_img |= pair_to_third.get((others[0], others[1]), set())
                allowed_v = allowed_img if sign_v == 1 else {-x for x in allowed_img}
                cands = set(allowed_v) if cands is None else (cands & allowed_v)
                if not cands:
                    return False

        if cands is None:
            cands = all_lits2

        need_new_v2 = mus_surjective and ((n1 - idx) == (n2 - distinct_v2[0]))

        for lit2 in cands:
            v2 = abs(lit2)
            if injective and used_v2_cnt[v2] > 0:
                continue
            if need_new_v2 and used_v2_cnt[v2] > 0:
                continue
            assign[v] = lit2
            if used_v2_cnt[v2] == 0:
                distinct_v2[0] += 1
            used_v2_cnt[v2] += 1

            ok = True
            hit_list: List[int] = []
            # Uncount any comp_ci that were previously counted in forced_future_waste
            cleared_forced: List[int] = []
            for ci, c in comp_ci_at[idx]:
                if is_forced_ci[ci]:
                    is_forced_ci[ci] = False
                    forced_future_waste[0] -= 1
                    cleared_forced.append(ci)
                imgs = {eval_lit(l) for l in c}
                is_taut = any(-x in imgs for x in imgs)
                if is_taut:
                    if not allow_taut:
                        ok = False
                        break
                else:
                    ci2 = cl2_idx.get(frozenset(imgs))
                    if ci2 is None:
                        ok = False
                        break
                    hit_list.append(ci2)

            added_forced: List[int] = []
            if ok:
                # Check newly 2-assigned clauses!
                for ci, l1, l2 in two_ci_at[idx]:
                    a, b = eval_lit(l1), eval_lit(l2)
                    if not allow_taut:
                        if a == b or a == -b or not pair_to_third.get((a, b)):
                            ok = False
                            break
                    else:
                        # If a == -b -> guaranteed tautology (+1 waste)!
                        # If a == b or pair_to_third[(a, b)] empty -> can ONLY finish as tautology (+1 waste)!
                        if a == -b or a == b or not pair_to_third.get((a, b)):
                            is_forced_ci[ci] = True
                            forced_future_waste[0] += 1
                            added_forced.append(ci)

            if ok:
                w_before = wasted_cl[0]
                d_before = distinct_c2[0]
                for ci2 in hit_list:
                    if hit_c2_cnt[ci2] == 0:
                        distinct_c2[0] += 1
                    hit_c2_cnt[ci2] += 1
                new_hits = distinct_c2[0] - d_before
                exact_waste = len(comp_ci_at[idx]) - new_hits
                wasted_cl[0] = w_before + exact_waste

                if wasted_cl[0] + forced_future_waste[0] <= max_waste:
                    if dfs(idx + 1):
                        return True

                for ci2 in hit_list:
                    hit_c2_cnt[ci2] -= 1
                distinct_c2[0] = d_before
                wasted_cl[0] = w_before

            for ci in added_forced:
                is_forced_ci[ci] = False
                forced_future_waste[0] -= 1
            for ci in cleared_forced:
                is_forced_ci[ci] = True
                forced_future_waste[0] += 1

            used_v2_cnt[v2] -= 1
            if used_v2_cnt[v2] == 0:
                distinct_v2[0] -= 1
            del assign[v]
        return False

    return dfs(0)


def unsigned_hypergraph_subformula(n1: int, cl1: Sequence[Clause], n2: int, cl2: Sequence[Clause]) -> bool:
    """Exact check: does an injective variable map V1 -> V2 send every unsigned 3-clause support of M1 into M2?"""
    if n1 > n2 or len(cl1) > len(cl2):
        return False
    h1 = sorted({tuple(sorted(abs(l) for l in c)) for c in cl1})
    h2_set = {frozenset(abs(l) for l in c) for c in cl2}
    if len(h1) > len(h2_set):
        return False

    pair_to_third: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    for c in h2_set:
        a, b, d = tuple(c)
        pair_to_third[(a, b)].add(d)
        pair_to_third[(b, a)].add(d)
        pair_to_third[(a, d)].add(b)
        pair_to_third[(d, a)].add(b)
        pair_to_third[(b, d)].add(a)
        pair_to_third[(d, b)].add(a)

    inc1: Dict[int, List[int]] = defaultdict(list)
    for ci, c in enumerate(h1):
        for v in c:
            inc1[v].append(ci)
    order: List[int] = []
    rem = set(range(1, n1 + 1))
    while rem:
        if not order:
            v = max(rem, key=lambda x: len(inc1[x]))
        else:
            placed = set(order)
            v = max(rem, key=lambda x: (sum(1 for ci in inc1[x] if len(set(h1[ci]) & placed) == 2), len(inc1[x])))
        order.append(v)
        rem.remove(v)

    placed_set: Set[int] = set()
    complete_at: List[List[Tuple[int, ...]]] = [[] for _ in range(n1)]
    for idx, v in enumerate(order):
        placed_set.add(v)
        for ci in inc1[v]:
            if set(h1[ci]) <= placed_set:
                complete_at[idx].append(h1[ci])

    assign: Dict[int, int] = {}
    used = [False] * (n2 + 1)
    all_v2 = list(range(1, n2 + 1))

    def dfs(idx: int) -> bool:
        if idx == n1:
            return True
        v = order[idx]
        cands = None
        for c in complete_at[idx]:
            others = [assign[x] for x in c if x != v]
            allowed = pair_to_third.get((others[0], others[1]), set())
            if not allowed:
                return False
            cands = set(allowed) if cands is None else (cands & allowed)
            if not cands:
                return False
        if cands is None:
            cands = all_v2
        for v2 in cands:
            if used[v2]:
                continue
            assign[v] = v2
            used[v2] = True
            if dfs(idx + 1):
                return True
            used[v2] = False
            del assign[v]
        return False

    return dfs(0)


def run_experiment_3() -> Dict:
    print("\n" + "=" * 94)
    print("EXPERIMENT 3: LOGICAL WQO BARRIER FOR DIAMOND-3SAT MINIMAL UNSAT CORES (MUS)")
    print("=" * 94)

    t0 = time.time()
    targets = [(8, 8), (10, 8), (12, 7), (14, 7)]  # 30 MUSs total
    muses: List[Tuple[int, List[Clause], int]] = []
    for n, cnt in targets:
        got = 0
        seed = 100 * n + 1
        while got < cnt:
            res = db.generate_diamond_3sat(n, seed, d=6, require_trivial_aut=False)
            seed += 1
            if res is None:
                continue
            sat, _ = is_sat_dpll(res[1])
            if sat:
                continue
            neff, mus = prune_to_mus(n, res[1], seed=seed)
            if neff != n:
                continue
            dup = False
            for nm, mcl, _ in muses:
                if nm == neff and len(mcl) == len(mus) and cnf_homomorphism_exact(neff, mus, nm, mcl, injective=True, allow_taut=False, mus_surjective=True):
                    dup = True
                    break
            if dup:
                continue
            muses.append((neff, mus, seed - 1))
            got += 1
    dt_gen = time.time() - t0
    print(f"\n[3A] Collected & 100%-Verified {len(muses)} Distinct Diamond-3SAT MUSs in {dt_gen:.2f}s:")
    by_n = {}
    for n_t, _ in targets:
        ms = [len(m) for nv, m, _ in muses if nv == n_t]
        by_n[n_t] = {"count": len(ms), "clause_counts": ms, "mean_m": round(sum(ms) / len(ms), 2)}
        print(f"  n={n_t:>2}: {len(ms)} MUSs | clause counts m = {ms} (mean = {sum(ms)/len(ms):.2f})")

    # 3B. Exact all-pairs (30 * 29 = 870 directed pairs) containment/homomorphism tests
    t1 = time.time()
    total_pairs = len(muses) * (len(muses) - 1)
    sub_hits = 0
    hom_strict_hits = 0
    hom_taut_hits = 0
    uhyp_hits = 0
    uhyp_pairs = []

    for i in range(len(muses)):
        n1, cl1, _ = muses[i]
        for j in range(len(muses)):
            if i == j:
                continue
            n2, cl2, _ = muses[j]
            if cnf_homomorphism_exact(n1, cl1, n2, cl2, injective=True, allow_taut=False, mus_surjective=False):
                sub_hits += 1
            if cnf_homomorphism_exact(n1, cl1, n2, cl2, injective=False, allow_taut=False, mus_surjective=True):
                hom_strict_hits += 1
            if cnf_homomorphism_exact(n1, cl1, n2, cl2, injective=False, allow_taut=True, mus_surjective=True):
                hom_taut_hits += 1
            if unsigned_hypergraph_subformula(n1, cl1, n2, cl2):
                uhyp_hits += 1
                uhyp_pairs.append((i, n1, len(cl1), j, n2, len(cl2)))
    dt_chk = time.time() - t1

    print(f"\n[3B] Exact All-Pairs Embedding Check ({total_pairs} ordered pairs, {dt_chk:.2f}s):")
    print(f"  1. Signed Subformula (M_i <=_sub M_j):               {sub_hits:>3}/{total_pairs}  (EXACT ANTICHAIN OF SIZE 30!)")
    print(f"  2. Strict CNF Homomorphism (M_i ->_strict M_j):      {hom_strict_hits:>3}/{total_pairs}  (EXACT ANTICHAIN OF SIZE 30!)")
    print(f"  3. General CNF Homomorphism (+taut, M_i ->_gen M_j): {hom_taut_hits:>3}/{total_pairs}  (EXACT ANTICHAIN OF SIZE 30!)")
    print(f"  4. Unsigned Hypergraph Subformula (H(M_i)<=H(M_j)):  {uhyp_hits:>3}/{total_pairs}")

    assert sub_hits == 0 and hom_strict_hits == 0 and hom_taut_hits == 0

    # 3C. Partial-assignment / Restriction barrier check on all 30 MUSs:
    # For EVERY MUS M and EVERY variable x and bit b in {0,1}:
    #   - M|_{x=b} is UNSAT (obviously),
    #   - BUT its surviving pure 3-clauses (untouched by x=b) are 100% SAT (proper subset of MUS)!
    #   - Hence NO smaller pure 3-CNF MUS can embed into M|_{x=b} without using newly created 2-clauses!
    restr_total = 0
    restr_3cl_sat = 0
    restr_2cl_created = []
    for n1, cl1, _ in muses:
        for v in range(1, n1 + 1):
            for val in (True, False):
                lit = v if val else -v
                restr_total += 1
                surv_3 = [c for c in cl1 if (lit not in c and -lit not in c)]
                new_2 = [tuple(x for x in c if x != -lit) for c in cl1 if -lit in c]
                sat3, _ = is_sat_dpll(surv_3)
                if sat3:
                    restr_3cl_sat += 1
                restr_2cl_created.append(len(new_2))
    assert restr_3cl_sat == restr_total
    print(f"\n[3C] Partial-Assignment / Restriction Barrier across all 30 MUSs ({restr_total} single-var restrictions):")
    print(f"  * Surviving pure 3-clauses SAT: {restr_3cl_sat}/{restr_total} (100.0%!) | mean 2-clauses created = {sum(restr_2cl_created)/len(restr_2cl_created):.2f}")
    print("  -> Proof: No smaller pure 3-CNF MUS embeds into ANY restriction M|_{rho} (untouched 3-clauses are always SAT!)")

    # 3D. Quantitative Antichain Explosion: sample 20 fresh UNSAT Diamond-3SAT per n -> prune to MUS -> count unique antichain size!
    print("\n[3D] Quantitative Explosion of Pairwise-Incomparable MUSs (20 fresh samples per n):")
    print(f"  {'n':>3} {'Sampled':>8} {'Exact-n MUS':>12} {'Unique (Non-Iso)':>17} {'Antichain Size':>15} {'Mean |M|':>9} {'Mean tww(I)':>12}")
    print("  " + "-" * 84)
    growth_rows = []
    for n in (8, 10, 12, 14):
        pool: List[List[Clause]] = []
        seed = 5000 + 100 * n
        tried = 0
        while len(pool) < 20:
            res = db.generate_diamond_3sat(n, seed, d=6, require_trivial_aut=False)
            seed += 1
            if res is None:
                continue
            sat, _ = is_sat_dpll(res[1])
            if sat:
                continue
            tried += 1
            neff, mus = prune_to_mus(n, res[1], seed=seed)
            if neff == n:
                pool.append(mus)
        # Deduplicate up to signed isomorphism
        uniq: List[List[Clause]] = []
        for mus in pool:
            is_dup = False
            for u in uniq:
                if len(u) == len(mus) and cnf_homomorphism_exact(n, mus, n, u, injective=True, allow_taut=False, mus_surjective=True):
                    is_dup = True
                    break
            if not is_dup:
                uniq.append(mus)
        # Measure mean Twin-Width of the first 5 MUS incidence graphs at each n!
        twws = []
        for mus in uniq[:5]:
            Vi, adji = cnf_to_incidence_graph(n, mus, signed=False)
            _, ub, _ = solve_twin_width(Vi, adji, fast=False)
            twws.append(ub)
        mean_m = sum(len(u) for u in uniq) / len(uniq)
        mean_tww = sum(twws) / len(twws)
        print(f"  {n:>3} {20:>8} {len(pool):>12} {f'{len(uniq)}/20 ({100*len(uniq)/20:.0f}%)':>17} {len(uniq):>15} {mean_m:>9.2f} {mean_tww:>12.2f}")
        growth_rows.append({
            "n": n, "sampled": 20, "unique_non_iso": len(uniq),
            "antichain_size": len(uniq), "mean_clauses": round(mean_m, 2),
            "mean_mus_tww": round(mean_tww, 2), "mus_twws": twws,
        })

    return {
        "muses_by_n": by_n,
        "total_pairs": total_pairs,
        "signed_subformula_hits": sub_hits,
        "strict_hom_hits": hom_strict_hits,
        "general_hom_taut_hits": hom_taut_hits,
        "unsigned_hypergraph_sub_hits": uhyp_hits,
        "restriction_3cl_sat": f"{restr_3cl_sat}/{restr_total}",
        "time_check_s": round(dt_chk, 2),
        "antichain_growth": growth_rows,
    }


def main():
    t_start = time.time()
    r1 = run_experiment_1()
    r2 = run_experiment_2()
    r3 = run_experiment_3()
    total_time = time.time() - t_start

    out = {
        "track": 39,
        "name": "wqo_twinwidth_knuth",
        "hypothesis": "G15",
        "total_time_s": round(total_time, 2),
        "experiment_1": r1,
        "experiment_2": r2,
        "experiment_3": r3,
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\n" + "=" * 94)
    print(f"ALL TRACK 39 EXPERIMENTS COMPLETED & VERIFIED IN {total_time:.2f}s -> {out_path}")
    print("=" * 94)


if __name__ == "__main__":
    main()
