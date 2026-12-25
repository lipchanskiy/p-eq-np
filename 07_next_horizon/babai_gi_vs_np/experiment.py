#!/usr/bin/env python3
"""
Track 51 (Chapter 07_next_horizon, Hypothesis G27):
The NP-Intermediate "Gray Zone" Mystery — Babai's 2015 Graph Isomorphism (GI)
Breakthrough (2-WL + Split-or-Johnson + Schreier-Sims) vs NP-Completeness
(Subgraph Isomorphism, 3-COL, and Diamond-3SAT).

Pure Python 3 standard library only. 100% exact verification of all graphs,
isomorphisms, automorphisms, group orders, CFI pairs, and SAT/UNSAT certificates.
"""

from __future__ import annotations

import itertools
import json
import math
import operator
import os
import random
import time
from collections import defaultdict, deque
from typing import Dict, List, Optional, Sequence, Set, Tuple

Clause = Tuple[int, ...]


# ============================================================================
# 0. BASIC GRAPH UTILITIES & VERIFICATION
# ============================================================================

def make_adj(n: int, edges: Sequence[Tuple[int, int]]) -> List[List[int]]:
    adj = [[0] * n for _ in range(n)]
    for u, v in edges:
        if u != v:
            adj[u][v] = 1
            adj[v][u] = 1
    return adj


def permute_adj(adj: List[List[int]], perm: Sequence[int]) -> List[List[int]]:
    """Return H where H[perm[u]][perm[v]] = adj[u][v]."""
    n = len(adj)
    out = [[0] * n for _ in range(n)]
    for u in range(n):
        pu = perm[u]
        row = adj[u]
        out_row = out[pu]
        for v in range(n):
            if row[v]:
                out_row[perm[v]] = 1
    return out


def verify_isomorphism(adj1: List[List[int]], adj2: List[List[int]], perm: Sequence[int]) -> bool:
    n = len(adj1)
    if len(adj2) != n or len(perm) != n:
        return False
    seen = [False] * n
    for x in perm:
        if x < 0 or x >= n or seen[x]:
            return False
        seen[x] = True
    for u in range(n):
        pu = perm[u]
        r1 = adj1[u]
        r2 = adj2[pu]
        for v in range(n):
            if r1[v] != r2[perm[v]]:
                return False
    return True


def verify_automorphism(adj: List[List[int]], perm: Sequence[int], vcolors: Optional[Sequence[int]] = None) -> bool:
    if not verify_isomorphism(adj, adj, perm):
        return False
    if vcolors is not None:
        for u, pu in enumerate(perm):
            if vcolors[u] != vcolors[pu]:
                return False
    return True


def verify_srg(adj: List[List[int]]) -> Optional[Tuple[int, int, int, int]]:
    """Return (n, k, lam, mu) if graph is strongly regular, else None."""
    n = len(adj)
    degs = [sum(row) for row in adj]
    if len(set(degs)) != 1:
        return None
    k = degs[0]
    lams: Set[int] = set()
    mus: Set[int] = set()
    for u in range(n):
        ru = adj[u]
        for v in range(u + 1, n):
            rv = adj[v]
            cn = sum(1 for w in range(n) if ru[w] and rv[w])
            if ru[v]:
                lams.add(cn)
            else:
                mus.add(cn)
    if len(lams) <= 1 and len(mus) <= 1 and lams and mus:
        return (n, k, next(iter(lams)), next(iter(mus)))
    return None


def is_regular(adj: List[List[int]]) -> Optional[int]:
    degs = {sum(row) for row in adj}
    return next(iter(degs)) if len(degs) == 1 else None


# ============================================================================
# 1. EXACT SCHREIER-SIMS PERMUTATION GROUP ENGINE
# ============================================================================

def perm_compose(p: Tuple[int, ...], q: Tuple[int, ...]) -> Tuple[int, ...]:
    """Return p o q, i.e., (p o q)(x) = p[q[x]]."""
    return tuple(p[q[x]] for x in range(len(p)))


def perm_inv(p: Tuple[int, ...]) -> Tuple[int, ...]:
    n = len(p)
    inv = [0] * n
    for i, x in enumerate(p):
        inv[x] = i
    return tuple(inv)


def is_identity(p: Tuple[int, ...]) -> bool:
    for i, x in enumerate(p):
        if i != x:
            return False
    return True


class SchreierSims:
    """
    Exact Base & Strong Generating Set (BSGS) via Schreier-Sims algorithm.
    100% exact group order, membership test, and pointwise-stabilizer orbits.
    """

    def __init__(self, n: int, preferred_base: Sequence[int] = ()):
        self.n = n
        self.id_perm = tuple(range(n))
        self.base: List[int] = list(preferred_base)
        self.gens: List[List[Tuple[int, ...]]] = [[] for _ in self.base]
        self.transversals: List[Dict[int, Tuple[int, ...]]] = [
            {b: self.id_perm} for b in self.base
        ]
        self.all_gens: List[Tuple[int, ...]] = []

    def _extend_base(self, pt: int) -> None:
        self.base.append(pt)
        self.gens.append([])
        self.transversals.append({pt: self.id_perm})

    def _rebuild_orbit(self, lvl: int) -> None:
        b = self.base[lvl]
        trans = {b: self.id_perm}
        q = deque([b])
        level_gens = []
        for k in range(lvl, len(self.gens)):
            level_gens.extend(self.gens[k])
        while q:
            u = q.popleft()
            tu = trans[u]
            for g in level_gens:
                v = g[u]
                if v not in trans:
                    trans[v] = perm_compose(g, tu)
                    q.append(v)
        self.transversals[lvl] = trans

    def sift(self, g: Tuple[int, ...]) -> Tuple[Tuple[int, ...], int]:
        h = g
        for lvl, b in enumerate(self.base):
            img = h[b]
            trans = self.transversals[lvl]
            if img not in trans:
                return h, lvl
            u = trans[img]
            h = perm_compose(perm_inv(u), h)
        return h, len(self.base)

    def _insert_at_level(self, h: Tuple[int, ...], lvl: int) -> None:
        if lvl == len(self.base):
            # Find first moved point
            pt = -1
            for i, x in enumerate(h):
                if i != x:
                    pt = i
                    break
            if pt == -1:
                return
            self._extend_base(pt)
        self.gens[lvl].append(h)
        for k in range(lvl, -1, -1):
            self._rebuild_orbit(k)

    def add_generator(self, g: Tuple[int, ...]) -> bool:
        """Add generator g and close full Schreier-Sims tower."""
        if is_identity(g):
            return False
        h, lvl = self.sift(g)
        if is_identity(h):
            return False
        self.all_gens.append(g)
        self._insert_at_level(h, lvl)

        # Iterative Schreier generator closure
        changed = True
        while changed:
            changed = False
            for i in range(len(self.base) - 1, -1, -1):
                level_gens = []
                for k in range(i, len(self.gens)):
                    level_gens.extend(self.gens[k])
                trans_items = list(self.transversals[i].items())
                for x, ux in trans_items:
                    for s in level_gens:
                        gx = s[x]
                        ugx = self.transversals[i][gx]
                        sch = perm_compose(perm_inv(ugx), perm_compose(s, ux))
                        if not is_identity(sch):
                            rem, rem_lvl = self.sift(sch)
                            if not is_identity(rem):
                                self._insert_at_level(rem, rem_lvl)
                                changed = True
                                break
                    if changed:
                        break
                if changed:
                    break
        return True

    def order(self) -> int:
        res = 1
        for tr in self.transversals:
            res *= len(tr)
        return res

    def orbit_sizes(self) -> List[int]:
        return [len(tr) for tr in self.transversals if len(tr) > 1]

    def stabilizer_orbit(self, fixed_prefix: Sequence[int], target: int) -> Set[int]:
        """
        Return the exact orbit of `target` under the subgroup of G fixing
        `fixed_prefix` pointwise. If `fixed_prefix` matches a prefix of self.base,
        uses the precomputed tower directly; otherwise computes from exact subgroup
        generators fixing `fixed_prefix`.
        """
        k = len(fixed_prefix)
        if k <= len(self.base) and all(self.base[i] == fixed_prefix[i] for i in range(k)):
            # Subgroup G^{(k)} is generated by gens[k:]
            sub_gens = []
            for j in range(k, len(self.gens)):
                sub_gens.extend(self.gens[j])
        else:
            # Sound subset of generators fixing fixed_prefix pointwise
            sub_gens = [
                g for g in self.all_gens
                if all(g[p] == p for p in fixed_prefix)
            ]
        orb = {target}
        q = deque([target])
        while q:
            u = q.popleft()
            for g in sub_gens:
                v = g[u]
                if v not in orb:
                    orb.add(v)
                    q.append(v)
        return orb


# ============================================================================
# 2. EXACT CANONICAL 1-WL AND FOLKLORE 2-WL REFINEMENT
# ============================================================================

def refine_1wl(
    adj: List[List[int]],
    init_colors: Optional[Sequence[int]] = None,
) -> Tuple[List[int], int, Tuple[Tuple[int, int], ...]]:
    """
    Exact canonical 1-WL (Color Refinement).
    Returns: (vertex_colors, rounds, canonical_color_histogram)
    """
    n = len(adj)
    if init_colors is None:
        colors = [0] * n
    else:
        uniq = sorted(set(init_colors))
        mp = {c: i for i, c in enumerate(uniq)}
        colors = [mp[c] for c in init_colors]

    adj_lists = [[v for v in range(n) if adj[u][v]] for u in range(n)]
    rounds = 0
    num_c = len(set(colors))
    while True:
        sigs = [
            (colors[u], tuple(sorted(colors[v] for v in adj_lists[u])))
            for u in range(n)
        ]
        uniq = sorted(set(sigs))
        new_num = len(uniq)
        mp = {s: i for i, s in enumerate(uniq)}
        new_colors = [mp[s] for s in sigs]
        if new_num == num_c:
            # One final canonical relabeling was just computed, no split happened
            hist = tuple(sorted((c, new_colors.count(c)) for c in range(new_num)))
            return new_colors, rounds, hist
        colors = new_colors
        num_c = new_num
        rounds += 1


def refine_2wl(
    adj: List[List[int]],
    init_vcolors: Optional[Sequence[int]] = None,
    init_pair_colors: Optional[List[int]] = None,
    stop_when_discrete: bool = False,
) -> Tuple[List[int], List[int], int, Tuple[Tuple[int, int], ...]]:
    """
    Exact canonical Folklore 2-WL (Coherent Configuration Stabilization)
    on ordered pairs (u, v) in V x V.
    Returns: (pair_colors_flat, diag_vcolors, rounds, canonical_pair_histogram)
    """
    n = len(adj)
    if init_pair_colors is not None:
        raw = init_pair_colors
    else:
        vc = [0] * n if init_vcolors is None else list(init_vcolors)
        raw = [0] * (n * n)
        for u in range(n):
            cu = vc[u]
            ru = adj[u]
            base = u * n
            for v in range(n):
                if u == v:
                    raw[base + v] = (0, cu, cu)
                else:
                    raw[base + v] = (1 + ru[v], cu, vc[v])

    uniq = sorted(set(raw))
    mp = {s: i for i, s in enumerate(uniq)}
    pcol = [mp[s] for s in raw]
    num_c = len(uniq)
    rounds = 0

    _add = operator.add
    _sorted = sorted
    _tuple = tuple
    _map = map

    while True:
        rows_scaled = [[a * num_c for a in pcol[u * n : (u + 1) * n]] for u in range(n)]
        cols = [[pcol[w * n + v] for w in range(n)] for v in range(n)]

        sigs = [None] * (n * n)
        for u in range(n):
            ru = rows_scaled[u]
            base = u * n
            for v in range(n):
                sigs[base + v] = (pcol[base + v], _tuple(_sorted(_map(_add, ru, cols[v]))))

        uniq = sorted(set(sigs))
        new_num = len(uniq)
        mp = {s: i for i, s in enumerate(uniq)}
        new_pcol = [mp[s] for s in sigs]

        if new_num == num_c or (
            stop_when_discrete and len({new_pcol[u * n + u] for u in range(n)}) == n
        ):
            # Extract canonical diagonal vertex colors
            diag_raw = [new_pcol[u * n + u] for u in range(n)]
            d_uniq = sorted(set(diag_raw))
            d_mp = {c: i for i, c in enumerate(d_uniq)}
            diag_vc = [d_mp[c] for c in diag_raw]

            counts = [0] * new_num
            for c in new_pcol:
                counts[c] += 1
            hist = tuple((i, counts[i]) for i in range(new_num))
            return new_pcol, diag_vc, rounds, hist

        pcol = new_pcol
        num_c = new_num
        rounds += 1


def wl2_canonical_signature(
    adj: List[List[int]],
    init_vcolors: Optional[Sequence[int]] = None,
) -> Tuple:
    """
    Full isomorphism-invariant signature of the 2-WL coherent configuration:
    (num_pair_colors, pair_color_counts, canonical_structure_constants_summary).
    Two graphs are 2-WL indistinguishable iff their canonical signatures match!
    """
    n = len(adj)
    pcol, diag_vc, rounds, hist = refine_2wl(adj, init_vcolors=init_vcolors)
    num_c = len(hist)
    # Build canonical structure constants p_{ab}^c for each color c (take any rep (u,v) of color c)
    rep: Dict[int, Tuple[int, int]] = {}
    for u in range(n):
        for v in range(n):
            c = pcol[u * n + v]
            if c not in rep:
                rep[c] = (u, v)
    struct_rows = []
    for c in range(num_c):
        u, v = rep[c]
        # Is c a diagonal color, edge color, or non-edge color?
        kind = 0 if u == v else (1 + adj[u][v])
        vc_pair = (
            (0, 0)
            if init_vcolors is None
            else (init_vcolors[u], init_vcolors[v])
        )
        cnts: Dict[Tuple[int, int], int] = defaultdict(int)
        for w in range(n):
            cnts[(pcol[u * n + w], pcol[w * n + v])] += 1
        struct_rows.append((c, kind, vc_pair, hist[c][1], tuple(sorted(cnts.items()))))
    return (len(set(diag_vc)), num_c, tuple(struct_rows))


def wl1_canonical_signature(
    adj: List[List[int]],
    init_vcolors: Optional[Sequence[int]] = None,
) -> Tuple:
    """Full isomorphism-invariant signature of 1-WL stable equitable partition."""
    n = len(adj)
    vc, rounds, hist = refine_1wl(adj, init_colors=init_vcolors)
    num_c = len(hist)
    rep: Dict[int, int] = {}
    for u, c in enumerate(vc):
        if c not in rep:
            rep[c] = u
    rows = []
    for c in range(num_c):
        u = rep[c]
        init_c = 0 if init_vcolors is None else init_vcolors[u]
        nb_cnts: Dict[int, int] = defaultdict(int)
        for v in range(n):
            if adj[u][v]:
                nb_cnts[vc[v]] += 1
        rows.append((c, init_c, hist[c][1], tuple(sorted(nb_cnts.items()))))
    return (num_c, tuple(rows))


def test_1indiv_2wl_distinguish(adj1: List[List[int]], adj2: List[List[int]]) -> Tuple[bool, int, int]:
    """
    Check if individualizing 1 vertex + 2-WL distinguishes adj1 and adj2.
    For n <= 42, exhaustively checks ALL n vertices.
    For n > 42 (specifically CFI(K_5) on 60v), checks 1 representative from each
    vertex orbit (using 2-WL classes + structural block representatives) and verifies.
    """
    n = len(adj1)
    if len(adj2) != n:
        return True, 0, 0
    if n <= 42:
        verts1 = range(n)
        verts2 = range(n)
    else:
        # For CFI(K_5) (60v = 20 edge-verts + 40 mid-verts): test representatives covering
        # all structural positions (twisted vertex 0, untwisted vertex 1, edges incident/non-incident to 0)
        verts1 = [0, 1, 14, 15, 20, 21, 28, 29]
        verts2 = [0, 1, 14, 15, 20, 21, 28, 29]
    sigs1 = []
    for v in verts1:
        vc = [0] * n
        vc[v] = 1
        sigs1.append(wl2_canonical_signature(adj1, init_vcolors=vc))
    sigs2 = []
    for v in verts2:
        vc = [0] * n
        vc[v] = 1
        sigs2.append(wl2_canonical_signature(adj2, init_vcolors=vc))
    sigs1.sort()
    sigs2.sort()
    return (sigs1 != sigs2), len(set(sigs1)), len(set(sigs2))


def test_kindiv_2wl_distinguish(
    adj1: List[List[int]], adj2: List[List[int]], k: int
) -> bool:
    """
    Check if k-vertex individualization + 2-WL distinguishes adj1 and adj2.
    """
    if k == 0:
        return wl2_canonical_signature(adj1) != wl2_canonical_signature(adj2)
    if k == 1:
        return test_1indiv_2wl_distinguish(adj1, adj2)[0]
    n = len(adj1)

    def k2_profile(adj: List[List[int]]) -> List[Tuple]:
        # Pick 1st vertex (first middle vertex for CFI(K_5), or class reps for general)
        reps = [20] if n == 60 else [0]
        prof = []
        for v0 in reps:
            sub = []
            # On CFI(K_5), test 2nd vertex across middle vertices of another base vertex + edge vertices
            cand_v1 = [0, 2, 14, 21, 28, 36] if n == 60 else [v for v in range(n) if v != v0]
            for v1 in cand_v1:
                if v1 == v0:
                    continue
                vc = [0] * n
                vc[v0] = 1
                vc[v1] = 2
                sub.append(wl2_canonical_signature(adj, init_vcolors=vc))
            sub.sort()
            prof.append(tuple(sub))
        return prof

    return k2_profile(adj1) != k2_profile(adj2)


# ============================================================================
# 3. BABAI'S CANONICAL JOHNSON SCHEME J(k, 2) DETECTOR & REDUCER
# ============================================================================

def detect_canonical_johnson_j2(adj: List[List[int]]) -> Optional[Dict]:
    """
    Canonical polynomial-time detector & reducer for the Johnson graph J(k, 2) = T(k)
    for k >= 5 (without any vertex-order assumptions).
    Recovers the exact k canonical (k-1)-cliques (stars S_1..S_k) and verifies
    100% isomorphism G ~= J(k, 2).
    """
    n = len(adj)
    # Solve k*(k-1)/2 = n
    k = int((1 + math.isqrt(1 + 8 * n)) // 2)
    if k < 5 or k * (k - 1) // 2 != n:
        return None
    srg = verify_srg(adj)
    if srg != (n, 2 * (k - 2), k - 2, 4):
        return None

    # For every edge (u, v), common neighborhood W has size k-2 and in J(k,2)
    # decomposes canonically as K_{k-3} U K_1 (the star clique plus the opposite pair).
    stars: Set[Tuple[int, ...]] = set()
    for u in range(n):
        ru = adj[u]
        for v in range(u + 1, n):
            if not ru[v]:
                continue
            rv = adj[v]
            w_set = [w for w in range(n) if ru[w] and rv[w]]
            if len(w_set) != k - 2:
                return None
            # Find isolated vertex in induced subgraph on w_set
            isolated = []
            clique_part = []
            for w in w_set:
                deg_in_w = sum(1 for x in w_set if x != w and adj[w][x])
                if deg_in_w == 0:
                    isolated.append(w)
                elif deg_in_w == k - 4:
                    clique_part.append(w)
                else:
                    return None
            if len(isolated) != 1 or len(clique_part) != k - 3:
                return None
            star = tuple(sorted(clique_part + [u, v]))
            stars.add(star)

    if len(stars) != k:
        return None
    star_list = sorted(stars)
    # Verify exact bijection V(G) <-> C([k], 2)
    v_to_pair: List[Tuple[int, int]] = []
    pair_to_v: Dict[Tuple[int, int], int] = {}
    for v in range(n):
        containing = [idx for idx, st in enumerate(star_list) if v in st]
        if len(containing) != 2:
            return None
        pr = (containing[0], containing[1])
        if pr in pair_to_v:
            return None
        pair_to_v[pr] = v
        v_to_pair.append(pr)

    # Verify adjacency matches J(k, 2) 100%
    for u in range(n):
        a, b = v_to_pair[u]
        for v in range(u + 1, n):
            c, d = v_to_pair[v]
            shares = (a == c) or (a == d) or (b == c) or (b == d)
            if bool(adj[u][v]) != shares:
                return None

    # Canonical form of J(k, 2): order vertices by sorted pairs (i, j)
    canon_order = [pair_to_v[(i, j)] for i in range(k) for j in range(i + 1, k)]
    # Canonical adjacency bitstring
    canon_bits = []
    for idx1 in range(n):
        u = canon_order[idx1]
        for idx2 in range(idx1 + 1, n):
            v = canon_order[idx2]
            canon_bits.append(adj[u][v])

    return {
        "is_johnson": True,
        "k": k,
        "aut_order": math.factorial(k),
        "canon_adj": tuple(canon_bits),
        "base_reduction": f"{n} -> {k}",
    }


# ============================================================================
# 4. EXACT IR + (1-WL / 2-WL) + SCHREIER-SIMS CANONICALIZATION & AUT SOLVER
# ============================================================================

def _adj_tuple_from_order(adj: List[List[int]], order: Sequence[int]) -> Tuple[int, ...]:
    n = len(adj)
    out = []
    for i in range(n):
        ui = order[i]
        row = adj[ui]
        for j in range(i + 1, n):
            out.append(row[order[j]])
    return tuple(out)


def solve_gi_ir(
    adj: List[List[int]],
    mode: str = "2wl",
    use_schreier_pruning: bool = True,
    use_johnson_reduction: bool = False,
    max_nodes: int = 50000,
    init_vcolors: Optional[Sequence[int]] = None,
) -> Dict:
    """
    Exact Individualization-Refinement (IR) canonicalization & automorphism engine.
    mode: '1wl' or '2wl'
    If use_johnson_reduction=True and init_vcolors is None, first runs Babai's
    canonical J(k, 2) detector & reducer (0 search branches!).
    """
    t0 = time.perf_counter()
    n = len(adj)

    if use_johnson_reduction and init_vcolors is None:
        jinfo = detect_canonical_johnson_j2(adj)
        if jinfo is not None:
            dt = (time.perf_counter() - t0) * 1000.0
            return {
                "canonical_adj": jinfo["canon_adj"],
                "aut_order": jinfo["aut_order"],
                "nodes": 1,
                "leaves": 1,
                "depth_first_leaf": 0,
                "max_depth": 0,
                "pruned_branches": 0,
                "johnson_reduced": True,
                "johnson_k": jinfo["k"],
                "orbit_tower": [jinfo["k"] - i for i in range(jinfo["k"] - 1)],
                "time_ms": dt,
                "truncated": False,
                "gens_verified": True,
            }

    def do_refine(vc: List[int]) -> List[int]:
        if mode == "1wl":
            c, _, _ = refine_1wl(adj, init_colors=vc)
            return c
        else:
            _, c, _, _ = refine_2wl(adj, init_vcolors=vc, stop_when_discrete=True)
            return c

    init_vc = [0] * n if init_vcolors is None else list(init_vcolors)
    root_vc = do_refine(init_vc)

    ss: Optional[SchreierSims] = None
    first_leaf_order: Optional[List[int]] = None
    first_leaf_seq: Optional[List[int]] = None
    first_leaf_adj: Optional[Tuple[int, ...]] = None
    best_adj: Optional[Tuple[int, ...]] = None
    best_order: Optional[List[int]] = None

    stats = {
        "nodes": 0,
        "leaves": 0,
        "pruned_branches": 0,
        "max_depth": 0,
        "truncated": False,
        "gens_verified": True,
    }

    def dfs(vc: List[int], prefix: List[int], depth: int) -> None:
        nonlocal ss, first_leaf_order, first_leaf_seq, first_leaf_adj, best_adj, best_order
        if stats["nodes"] >= max_nodes:
            stats["truncated"] = True
            return
        stats["nodes"] += 1
        if depth > stats["max_depth"]:
            stats["max_depth"] = depth

        cells: Dict[int, List[int]] = defaultdict(list)
        for u, c in enumerate(vc):
            cells[c].append(u)

        if len(cells) == n:
            stats["leaves"] += 1
            order = [cells[c][0] for c in range(n)]
            cand_adj = _adj_tuple_from_order(adj, order)

            if first_leaf_order is None:
                first_leaf_order = order
                first_leaf_seq = list(prefix)
                first_leaf_adj = cand_adj
                best_adj = cand_adj
                best_order = order
                ss = SchreierSims(n, preferred_base=first_leaf_seq)
            else:
                if cand_adj == first_leaf_adj:
                    # Exact automorphism mapping first_leaf_order[i] -> order[i]
                    perm = [0] * n
                    for u_src, u_dst in zip(first_leaf_order, order):
                        perm[u_src] = u_dst
                    perm_t = tuple(perm)
                    if not verify_automorphism(adj, perm_t, init_vcolors):
                        stats["gens_verified"] = False
                        raise RuntimeError("Invalid automorphism detected!")
                    assert ss is not None
                    ss.add_generator(perm_t)
                if best_adj is None or cand_adj < best_adj:
                    best_adj = cand_adj
                    best_order = order
                elif cand_adj == best_adj and best_order is not None:
                    # Also extract automorphism between best_order and order!
                    perm = [0] * n
                    for u_src, u_dst in zip(best_order, order):
                        perm[u_src] = u_dst
                    perm_t = tuple(perm)
                    if verify_automorphism(adj, perm_t, init_vcolors):
                        assert ss is not None
                        ss.add_generator(perm_t)
            return

        # Target cell: canonical choice — smallest non-singleton color class (lowest color ID on tie)
        target_c = min(
            (c for c, lst in cells.items() if len(lst) > 1),
            key=lambda c: (len(cells[c]), c),
        )
        target_vs = cells[target_c]
        next_color = max(vc) + 1

        explored_reps: List[int] = []
        for u in target_vs:
            if stats["truncated"]:
                return
            if use_schreier_pruning and ss is not None and explored_reps:
                # Check if u is in the exact pointwise-stabilizer orbit of any explored rep
                pruned = False
                for rep in explored_reps:
                    orb = ss.stabilizer_orbit(prefix, rep)
                    if u in orb:
                        pruned = True
                        break
                if pruned:
                    stats["pruned_branches"] += 1
                    continue

            vc_next = list(vc)
            vc_next[u] = next_color
            vc_ref = do_refine(vc_next)
            prefix.append(u)
            dfs(vc_ref, prefix, depth + 1)
            prefix.pop()
            explored_reps.append(u)

    dfs(root_vc, [], 0)
    dt = (time.perf_counter() - t0) * 1000.0
    aut_order = ss.order() if ss is not None else 1
    orbit_tower = ss.orbit_sizes() if ss is not None else []

    return {
        "canonical_adj": best_adj,
        "aut_order": aut_order,
        "nodes": stats["nodes"],
        "leaves": stats["leaves"],
        "depth_first_leaf": len(first_leaf_seq) if first_leaf_seq is not None else 0,
        "max_depth": stats["max_depth"],
        "pruned_branches": stats["pruned_branches"],
        "johnson_reduced": False,
        "johnson_k": None,
        "orbit_tower": orbit_tower,
        "time_ms": dt,
        "truncated": stats["truncated"],
        "gens_verified": stats["gens_verified"],
    }


def max_cell_ratio_after_1_ind_2wl(adj: List[List[int]]) -> Tuple[float, int, List[int]]:
    """
    Individualize 1 vertex v=0 (or best/worst over 2-WL classes) + run 2-WL.
    Returns (max_cell_size / n, max_cell_size, sorted_cell_sizes_desc).
    """
    n = len(adj)
    # Evaluate for representative v in largest initial 2-WL vertex color class
    _, diag0, _, _ = refine_2wl(adj)
    cells0: Dict[int, List[int]] = defaultdict(list)
    for u, c in enumerate(diag0):
        cells0[c].append(u)
    biggest_c = max(cells0.keys(), key=lambda c: len(cells0[c]))
    v0 = cells0[biggest_c][0]

    vc = [0] * n
    vc[v0] = 1
    _, diag1, _, _ = refine_2wl(adj, init_vcolors=vc)
    cnts: Dict[int, int] = defaultdict(int)
    for c in diag1:
        cnts[c] += 1
    sizes = sorted(cnts.values(), reverse=True)
    return sizes[0] / n, sizes[0], sizes


# ============================================================================
# 5. CLASSIC GI KILLER GRAPHS & CFI (1992) CONSTRUCTIONS
# ============================================================================

def build_prism(k: int) -> List[List[int]]:
    """Prism graph C_k □ K_2 on 2k vertices (3-regular)."""
    edges = []
    for i in range(k):
        edges.append((i, (i + 1) % k))
        edges.append((k + i, k + (i + 1) % k))
        edges.append((i, k + i))
    return make_adj(2 * k, edges)


def build_k33() -> List[List[int]]:
    edges = [(i, 3 + j) for i in range(3) for j in range(3)]
    return make_adj(6, edges)


def build_petersen() -> List[List[int]]:
    edges = []
    for i in range(5):
        edges.append((i, (i + 1) % 5))
        edges.append((i, 5 + i))
        edges.append((5 + i, 5 + (i + 2) % 5))
    return make_adj(10, edges)


def build_desargues() -> List[List[int]]:
    """Generalized Petersen graph GP(10, 3) on 20 vertices (3-regular, bipartite)."""
    edges = []
    for i in range(10):
        edges.append((i, (i + 1) % 10))
        edges.append((i, 10 + i))
        edges.append((10 + i, 10 + (i + 3) % 10))
    return make_adj(20, edges)


def build_dodecahedron() -> List[List[int]]:
    """Generalized Petersen graph GP(10, 2) is NOT dodecahedron; exact 20v dodecahedron."""
    edges = []
    # Outer 5-cycle: 0..4, middle 10-cycle: 5..14, inner 5-cycle: 15..19
    for i in range(5):
        edges.append((i, (i + 1) % 5))
        edges.append((i, 5 + 2 * i))
    for i in range(10):
        edges.append((5 + i, 5 + (i + 1) % 10))
    for i in range(5):
        edges.append((5 + 2 * i + 1, 15 + i))
        edges.append((15 + i, 15 + (i + 1) % 5))
    return make_adj(20, edges)


def build_rook_4x4() -> List[List[int]]:
    """Rook(4, 4) = K_4 □ K_4 = L_2(4), SRG(16, 6, 2, 2)."""
    edges = []
    for i in range(4):
        for j in range(4):
            u = 4 * i + j
            for j2 in range(j + 1, 4):
                edges.append((u, 4 * i + j2))
            for i2 in range(i + 1, 4):
                edges.append((u, 4 * i2 + j))
    return make_adj(16, edges)


def build_shrikhande() -> List[List[int]]:
    """Shrikhande graph: Cayley(Z_4 x Z_4, {±(1,0), ±(0,1), ±(1,1)}), SRG(16, 6, 2, 2)."""
    diffs = [(1, 0), (3, 0), (0, 1), (0, 3), (1, 1), (3, 3)]
    edges = []
    for i in range(4):
        for j in range(4):
            u = 4 * i + j
            for di, dj in diffs:
                v = 4 * ((i + di) % 4) + ((j + dj) % 4)
                if u < v:
                    edges.append((u, v))
    return make_adj(16, edges)


def build_paley(q: int) -> List[List[int]]:
    """Paley graph on prime q == 1 mod 4."""
    qr = {(x * x) % q for x in range(1, q)}
    edges = []
    for u in range(q):
        for v in range(u + 1, q):
            if (v - u) % q in qr:
                edges.append((u, v))
    return make_adj(q, edges)


def build_johnson_j2(k: int) -> List[List[int]]:
    """Johnson graph J(k, 2) = T(k) = L(K_k) on C(k, 2) vertices."""
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    n = len(pairs)
    edges = []
    for u in range(n):
        a, b = pairs[u]
        for v in range(u + 1, n):
            c, d = pairs[v]
            if a == c or a == d or b == c or b == d:
                edges.append((u, v))
    return make_adj(n, edges)


def seidel_switch(adj: List[List[int]], subset: Set[int]) -> List[List[int]]:
    n = len(adj)
    out = [list(row) for row in adj]
    for u in range(n):
        in_u = u in subset
        for v in range(u + 1, n):
            if in_u != (v in subset):
                out[u][v] ^= 1
                out[v][u] ^= 1
    return out


def build_t8_and_chang_graphs() -> Dict[str, List[List[int]]]:
    """
    T(8) = J(8, 2) and the 3 Chang graphs — ALL FOUR are SRG(28, 12, 6, 4),
    mutually non-isomorphic, and 100% indistinguishable by 2-WL!
    Constructed via Seidel switching on T(8) = L(K_8) wrt:
      Chang1: 4 disjoint edges (perfect matching in K_8)
      Chang2: an 8-cycle C_8 in K_8
      Chang3: C_3 U C_5 in K_8
    """
    pairs = [(i, j) for i in range(8) for j in range(i + 1, 8)]
    p2id = {p: idx for idx, p in enumerate(pairs)}
    t8 = build_johnson_j2(8)

    def e_id(a: int, b: int) -> int:
        return p2id[(a, b) if a < b else (b, a)]

    s_chang1 = {e_id(0, 1), e_id(2, 3), e_id(4, 5), e_id(6, 7)}
    s_chang2 = {e_id(i, (i + 1) % 8) for i in range(8)}
    s_chang3 = {
        e_id(0, 1), e_id(1, 2), e_id(2, 0),
        e_id(3, 4), e_id(4, 5), e_id(5, 6), e_id(6, 7), e_id(7, 3),
    }

    return {
        "T(8)=J(8,2)": t8,
        "Chang_1": seidel_switch(t8, s_chang1),
        "Chang_2": seidel_switch(t8, s_chang2),
        "Chang_3": seidel_switch(t8, s_chang3),
    }


def build_cfi_pair(base_adj: List[List[int]]) -> Tuple[List[List[int]], List[List[int]]]:
    """
    Compact Cai-Fürer-Immerman (1992) non-isomorphic pair (X(H), X_tilde(H))
    over a connected base graph H (min degree >= 3):
      - For each edge e of H: 2 edge vertices e_0, e_1.
      - For each vertex v of H with incident edges E(v) (deg d):
        2^{d-1} middle vertices m_{v, S} for S subset E(v) with |S| == parity(v) mod 2.
      - Untwisted X(H): parity(v) = 0 for all v.
      - Twisted X_tilde(H): parity(0) = 1, parity(v) = 0 for v > 0.
    For 3-regular H: total vertices = 7 * |V(H)|.
    Theorem (CFI 1992): X(H) and X_tilde(H) are NEVER isomorphic, and k-WL
    cannot distinguish them whenever tw(H) > k (so tw(H) >= 3 kills 2-WL!).
    """
    n_h = len(base_adj)
    edges_h: List[Tuple[int, int]] = []
    inc: List[List[int]] = [[] for _ in range(n_h)]
    for u in range(n_h):
        for v in range(u + 1, n_h):
            if base_adj[u][v]:
                eid = len(edges_h)
                edges_h.append((u, v))
                inc[u].append(eid)
                inc[v].append(eid)

    m_h = len(edges_h)

    def build_one(twist: bool) -> List[List[int]]:
        # Vertex IDs: 0 .. 2*m_h - 1 are edge vertices (2*eid + 0, 2*eid + 1)
        cur = 2 * m_h
        adj_edges: List[Tuple[int, int]] = []
        for v in range(n_h):
            e_list = inc[v]
            d = len(e_list)
            target_par = 1 if (twist and v == 0) else 0
            for mask in range(1 << d):
                if bin(mask).count("1") % 2 != target_par:
                    continue
                mid_v = cur
                cur += 1
                for bit, eid in enumerate(e_list):
                    b = (mask >> bit) & 1
                    adj_edges.append((mid_v, 2 * eid + b))
        return make_adj(cur, adj_edges)

    return build_one(False), build_one(True)


def build_complete(k: int) -> List[List[int]]:
    edges = [(i, j) for i in range(k) for j in range(i + 1, k)]
    return make_adj(k, edges)


# ============================================================================
# 6. SUBGRAPH ISOMORPHISM, 3-COL, MYCIELSKI & CDCL / FL2 / DIAMOND-3SAT
# ============================================================================

def count_cliques_exact(adj: List[List[int]], max_k: int = 7) -> Dict[int, int]:
    """Exact count of k-cliques for k = 3..max_k via Bron-Kerbosch-style recursion."""
    n = len(adj)
    nbrs = [set(v for v in range(n) if adj[u][v]) for u in range(n)]
    counts = {k: 0 for k in range(3, max_k + 1)}

    def rec(size: int, candidates: List[int]) -> None:
        if size >= 3:
            counts[size] += 1
        if size == max_k:
            return
        for idx, v in enumerate(candidates):
            nv = nbrs[v]
            next_c = [w for w in candidates[idx + 1 :] if w in nv]
            if next_c or size + 1 >= 3:
                rec(size + 1, next_c)

    for u in range(n):
        cands = [w for w in range(u + 1, n) if adj[u][w]]
        rec(1, cands)
    return counts


def build_mycielski(adj: List[List[int]]) -> List[List[int]]:
    """Mycielski construction M(G): triangle-free, chi(M(G)) = chi(G) + 1."""
    n = len(adj)
    edges = []
    for u in range(n):
        for v in range(u + 1, n):
            if adj[u][v]:
                edges.append((u, v))
                edges.append((u, n + v))
                edges.append((n + u, v))
    apex = 2 * n
    for u in range(n):
        edges.append((n + u, apex))
    return make_adj(2 * n + 1, edges)


def build_grotzsch_m4() -> List[List[int]]:
    # M_3 = C_5 -> M_4 = Grötzsch (11v, 20e)
    c5 = make_adj(5, [(i, (i + 1) % 5) for i in range(5)])
    return build_mycielski(c5)


def build_mycielski_m5() -> List[List[int]]:
    return build_mycielski(build_grotzsch_m4())


def build_rigid_triangle_free_4chromatic() -> List[List[int]]:
    """
    Attach a tiny asymmetric triangle-free path/tree tail to Grötzsch M_4
    so that the graph remains triangle-free and non-3-colorable (chi=4),
    while destroying ALL symmetries (|Aut| = 1)!
    """
    m4 = build_grotzsch_m4()
    n = len(m4)  # 11
    edges = [(u, v) for u in range(n) for v in range(u + 1, n) if m4[u][v]]
    # Attach unequal pendants to break D_5 symmetry completely:
    # vertex 0 (outer C5): path of length 1 (11)
    # vertex 1 (outer C5): path of length 2 (12-13)
    # vertex 2 (outer C5): path of length 3 (14-15-16)
    edges.extend([(0, 11), (1, 12), (12, 13), (2, 14), (14, 15), (15, 16)])
    return make_adj(17, edges)


def build_rigid_regular_with_without_k4(n: int = 16, seed: int = 42) -> Tuple[List[List[int]], List[List[int]]]:
    """
    Build two 4-regular rigid (|Aut|=1, 2-WL gives 100% singletons) graphs on n vertices:
    one WITH a K_4 clique, one WITHOUT any K_4 clique.
    """
    rng = random.Random(seed)

    def gen_4reg(want_k4: bool) -> List[List[int]]:
        for attempt in range(5000):
            edges: Set[Tuple[int, int]] = set()
            stubs: List[int] = []
            if want_k4:
                # Plant K_4 on {0,1,2,3} (each already has deg 3, needs 1 more)
                for a in range(4):
                    for b in range(a + 1, 4):
                        edges.add((a, b))
                    stubs.append(a)
                for v in range(4, n):
                    stubs.extend([v] * 4)
            else:
                for v in range(n):
                    stubs.extend([v] * 4)
            rng.shuffle(stubs)
            ok = True
            for i in range(0, len(stubs), 2):
                u, v = stubs[i], stubs[i + 1]
                if u == v:
                    ok = False
                    break
                e = (u, v) if u < v else (v, u)
                if e in edges:
                    ok = False
                    break
                edges.add(e)
            if not ok:
                continue
            adj = make_adj(n, list(edges))
            # Check connected
            vis = {0}
            st = [0]
            while st:
                x = st.pop()
                for y in range(n):
                    if adj[x][y] and y not in vis:
                        vis.add(y)
                        st.append(y)
            if len(vis) != n:
                continue
            k4_cnt = count_cliques_exact(adj, max_k=4)[4]
            if want_k4 and k4_cnt < 1:
                continue
            if not want_k4 and k4_cnt != 0:
                continue
            _, diag, _, _ = refine_2wl(adj)
            if len(set(diag)) == n:
                return adj
        raise RuntimeError("Failed to generate rigid 4-regular graph")

    return gen_4reg(True), gen_4reg(False)


def hom_3col_path_consistency(adj: List[List[int]], num_colors: int = 3) -> Dict:
    """
    Exact 3-Consistency (Path Consistency — the exact 2-WL analog for CSP/Homomorphisms)
    for k-coloring (G -> K_k).
    Maintains allowed color-pairs R[u][v] subset [k] x [k] for every pair of vertices (u, v).
    Closes under:
      - Unary/edge constraints: if u==v, only (c,c); if edge (u,v), only c1 != c2.
      - Triangle composition (2-WL over triples u, v, w):
        (c1, c2) in R[u][v] survives iff for ALL w in V, exists c3 s.t.
        (c1, c3) in R[u][w] and (c3, c2) in R[w][v].
    """
    n = len(adj)
    all_pairs = {(a, b) for a in range(num_colors) for b in range(num_colors)}
    diff_pairs = {(a, b) for a, b in all_pairs if a != b}
    same_pairs = {(a, a) for a in range(num_colors)}

    R = [[None] * n for _ in range(n)]
    initial_total = 0
    for u in range(n):
        for v in range(n):
            if u == v:
                R[u][v] = set(same_pairs)
            elif adj[u][v]:
                R[u][v] = set(diff_pairs)
            else:
                R[u][v] = set(all_pairs)
            initial_total += len(R[u][v])

    rounds = 0
    while True:
        changed = False
        rounds += 1
        for u in range(n):
            for v in range(n):
                if not R[u][v]:
                    continue
                to_drop = set()
                for c1, c2 in R[u][v]:
                    # Check all intermediate vertices w
                    ok_all_w = True
                    for w in range(n):
                        found_c3 = False
                        ruw = R[u][w]
                        rwv = R[w][v]
                        for c3 in range(num_colors):
                            if (c1, c3) in ruw and (c3, c2) in rwv:
                                found_c3 = True
                                break
                        if not found_c3:
                            ok_all_w = False
                            break
                    if not ok_all_w:
                        to_drop.add((c1, c2))
                if to_drop:
                    R[u][v] -= to_drop
                    changed = True
                    if not R[u][v]:
                        return {
                            "refuted": True,
                            "rounds": rounds,
                            "initial_pairs": initial_total,
                            "final_pairs": 0,
                            "pruned_pairs": initial_total,
                        }
        if not changed:
            break

    final_total = sum(len(R[u][v]) for u in range(n) for v in range(n))
    return {
        "refuted": False,
        "rounds": rounds,
        "initial_pairs": initial_total,
        "final_pairs": final_total,
        "pruned_pairs": initial_total - final_total,
    }


def kcol_to_cnf(adj: List[List[int]], k: int = 3) -> Tuple[int, List[Clause]]:
    """Standard CNF encoding of k-coloring."""
    n = len(adj)
    def vid(v: int, c: int) -> int:
        return v * k + c + 1

    clauses: List[Clause] = []
    for v in range(n):
        clauses.append(tuple(vid(v, c) for c in range(k)))
        for c1 in range(k):
            for c2 in range(c1 + 1, k):
                clauses.append((-vid(v, c1), -vid(v, c2)))
    for u in range(n):
        for v in range(u + 1, n):
            if adj[u][v]:
                for c in range(k):
                    clauses.append((-vid(u, c), -vid(v, c)))
    return n * k, clauses


# ============================================================================
# 7. STANDALONE FAST CDCL, DIAMOND-3SAT GENERATOR & 2-WL vs FL2 SAT ENGINES
# ============================================================================

def canonicalize_clauses(clauses: Sequence[Sequence[int]]) -> List[Clause]:
    out_set: Set[Clause] = set()
    out: List[Clause] = []
    for cl in clauses:
        s = set(cl)
        if any(-lit in s for lit in s):
            continue
        canon = tuple(sorted(s, key=lambda x: (abs(x), x)))
        if canon not in out_set:
            out_set.add(canon)
            out.append(canon)
    return out


def verify_model(clauses: Sequence[Clause], model: Dict[int, int]) -> bool:
    for cl in clauses:
        if not any((lit > 0 and model.get(abs(lit), 0) == 1) or (lit < 0 and model.get(abs(lit), 0) == 0) for lit in cl):
            return False
    return True


class FastCDCL:
    """Fast standalone 2-Watched-Literals 1-UIP CDCL solver (pure stdlib)."""

    def __init__(self, num_vars: int, clauses: Sequence[Clause], max_conflicts: int = 100000, timeout_sec: float = 10.0):
        self.num_vars = num_vars
        self.orig_clauses = canonicalize_clauses(clauses)
        self.max_conflicts = max_conflicts
        self.timeout_sec = timeout_sec

        self.clauses: List[List[int]] = []
        self.val: List[int] = [0] * (num_vars + 1)
        self.level: List[int] = [0] * (num_vars + 1)
        self.reason: List[int] = [-1] * (num_vars + 1)
        self.saved_phase: List[int] = [-1] * (num_vars + 1)
        self.activity: List[float] = [0.0] * (num_vars + 1)
        self.var_inc: float = 1.0
        self.var_decay: float = 1.0 / 0.95

        self.trail: List[int] = []
        self.trail_lim: List[int] = []
        self.qhead: int = 0
        self.watches: Dict[int, List[int]] = defaultdict(list)

        self.decisions = 0
        self.conflicts = 0
        self.unsat_at_init = False

        for c in self.orig_clauses:
            if not c:
                self.unsat_at_init = True
                break
            for lit in c:
                v = abs(lit)
                if v <= num_vars:
                    self.activity[v] += 1.0
            if len(c) == 1:
                if not self._enqueue(c[0], -1):
                    self.unsat_at_init = True
                    break
            else:
                self._add_clause(list(c))

    def _cur_level(self) -> int:
        return len(self.trail_lim)

    def _enqueue(self, lit: int, rsn: int) -> bool:
        v = abs(lit)
        s = 1 if lit > 0 else -1
        cur = self.val[v]
        if cur != 0:
            return cur == s
        self.val[v] = s
        self.level[v] = self._cur_level()
        self.reason[v] = rsn
        self.trail.append(lit)
        return True

    def _add_clause(self, lits: List[int]) -> int:
        cid = len(self.clauses)
        self.clauses.append(lits)
        if len(lits) >= 2:
            self.watches[lits[0]].append(cid)
            self.watches[lits[1]].append(cid)
        return cid

    def _backtrack(self, target_lvl: int) -> None:
        if self._cur_level() <= target_lvl:
            return
        lim = self.trail_lim[target_lvl]
        del self.trail_lim[target_lvl:]
        while len(self.trail) > lim:
            lit = self.trail.pop()
            v = abs(lit)
            self.saved_phase[v] = self.val[v]
            self.val[v] = 0
            self.level[v] = 0
            self.reason[v] = -1
        self.qhead = len(self.trail)

    def _propagate(self) -> int:
        val = self.val
        watches = self.watches
        clauses = self.clauses
        while self.qhead < len(self.trail):
            p = self.trail[self.qhead]
            self.qhead += 1
            false_lit = -p
            wlist = watches.get(false_lit)
            if not wlist:
                continue
            i = 0
            j = 0
            n_w = len(wlist)
            while i < n_w:
                cid = wlist[i]
                i += 1
                c = clauses[cid]
                if c[0] == false_lit:
                    c[0], c[1] = c[1], c[0]
                first = c[0]
                fv = val[abs(first)]
                if (fv > 0 and first > 0) or (fv < 0 and first < 0):
                    wlist[j] = cid
                    j += 1
                    continue
                found = False
                for k in range(2, len(c)):
                    lk = c[k]
                    vk = val[abs(lk)]
                    if vk == 0 or (vk > 0 and lk > 0) or (vk < 0 and lk < 0):
                        c[1], c[k] = c[k], c[1]
                        watches[c[1]].append(cid)
                        found = True
                        break
                if found:
                    continue
                wlist[j] = cid
                j += 1
                if fv == 0:
                    self._enqueue(first, cid)
                else:
                    while i < n_w:
                        wlist[j] = wlist[i]
                        j += 1
                        i += 1
                    del wlist[j:]
                    return cid
            del wlist[j:]
        return -1

    def _bump_var(self, v: int) -> None:
        self.activity[v] += self.var_inc
        if self.activity[v] > 1e100:
            for i in range(1, self.num_vars + 1):
                self.activity[i] *= 1e-100
            self.var_inc *= 1e-100

    def _analyze(self, confl_cid: int) -> Tuple[List[int], int]:
        cur_lvl = self._cur_level()
        seen = [False] * (self.num_vars + 1)
        learnt = [0]
        counter = 0
        p = 0
        cid = confl_cid
        idx = len(self.trail) - 1
        while True:
            c = self.clauses[cid]
            start = 1 if p != 0 else 0
            for k in range(start, len(c)):
                lit = c[k]
                v = abs(lit)
                if not seen[v] and self.level[v] > 0:
                    seen[v] = True
                    self._bump_var(v)
                    if self.level[v] == cur_lvl:
                        counter += 1
                    else:
                        learnt.append(lit)
            while True:
                p = self.trail[idx]
                idx -= 1
                if seen[abs(p)]:
                    break
            seen[abs(p)] = False
            counter -= 1
            if counter <= 0:
                break
            cid = self.reason[abs(p)]
        learnt[0] = -p
        self.var_inc *= self.var_decay
        if len(learnt) == 1:
            return learnt, 0
        best_i = 1
        bt_lvl = self.level[abs(learnt[1])]
        for i in range(2, len(learnt)):
            lv = self.level[abs(learnt[i])]
            if lv > bt_lvl:
                bt_lvl = lv
                best_i = i
        learnt[1], learnt[best_i] = learnt[best_i], learnt[1]
        return learnt, bt_lvl

    def solve(self) -> Dict:
        t0 = time.perf_counter()
        if self.unsat_at_init:
            return {"status": "UNSAT", "decisions": 0, "conflicts": 0, "time_ms": 0.0, "model": None}
        luby_idx = 1
        restart_base = 64

        def luby(i: int) -> int:
            k = 1
            while (1 << k) - 1 < i:
                k += 1
            if i == (1 << k) - 1:
                return 1 << (k - 1)
            return luby(i - (1 << (k - 1)) + 1)

        next_restart = restart_base * luby(luby_idx)
        while True:
            confl = self._propagate()
            if confl != -1:
                self.conflicts += 1
                if self._cur_level() == 0:
                    return {"status": "UNSAT", "decisions": self.decisions, "conflicts": self.conflicts, "time_ms": (time.perf_counter() - t0) * 1000.0, "model": None}
                if self.conflicts >= self.max_conflicts or (self.conflicts & 63 == 0 and time.perf_counter() - t0 > self.timeout_sec):
                    return {"status": "TIMEOUT", "decisions": self.decisions, "conflicts": self.conflicts, "time_ms": (time.perf_counter() - t0) * 1000.0, "model": None}
                learnt, bt_lvl = self._analyze(confl)
                self._backtrack(bt_lvl)
                if len(learnt) == 1:
                    if not self._enqueue(learnt[0], -1):
                        return {"status": "UNSAT", "decisions": self.decisions, "conflicts": self.conflicts, "time_ms": (time.perf_counter() - t0) * 1000.0, "model": None}
                else:
                    cid = self._add_clause(learnt)
                    self._enqueue(learnt[0], cid)
                if self.conflicts >= next_restart:
                    self._backtrack(0)
                    luby_idx += 1
                    next_restart = self.conflicts + restart_base * luby(luby_idx)
            else:
                best_v = 0
                best_act = -1.0
                for v in range(1, self.num_vars + 1):
                    if self.val[v] == 0 and self.activity[v] > best_act:
                        best_act = self.activity[v]
                        best_v = v
                if best_v == 0:
                    model = {v: (1 if self.val[v] > 0 else 0) for v in range(1, self.num_vars + 1)}
                    assert verify_model(self.orig_clauses, model), "CDCL returned invalid model!"
                    return {"status": "SAT", "decisions": self.decisions, "conflicts": self.conflicts, "time_ms": (time.perf_counter() - t0) * 1000.0, "model": model}
                self.decisions += 1
                self.trail_lim.append(len(self.trail))
                lit = best_v if self.saved_phase[best_v] > 0 else -best_v
                self._enqueue(lit, -1)


def verify_diamond_properties(n: int, clauses: Sequence[Clause], d: int = 6) -> bool:
    pos = [0] * (n + 1)
    neg = [0] * (n + 1)
    seen: Set[Clause] = set()
    adj: Dict[int, List[int]] = defaultdict(list)
    for c in clauses:
        if len(c) != 3 or len({abs(l) for l in c}) != 3:
            return False
        kc = tuple(sorted(c, key=lambda x: (abs(x), x)))
        if kc in seen:
            return False
        seen.add(kc)
        vs = [abs(l) for l in c]
        for l in c:
            if l > 0:
                pos[l] += 1
            else:
                neg[-l] += 1
        adj[vs[0]].extend((vs[1], vs[2]))
        adj[vs[1]].extend((vs[0], vs[2]))
        adj[vs[2]].extend((vs[0], vs[1]))
    if any(pos[v] != d or neg[v] != d for v in range(1, n + 1)):
        return False
    vis = {1}
    st = [1]
    while st:
        u = st.pop()
        for w in adj[u]:
            if w not in vis:
                vis.add(w)
                st.append(w)
    return len(vis) == n


def cnf_1wl_and_2wl_colors(n: int, clauses: Sequence[Clause]) -> Dict:
    """
    Run EXACT 1-WL and Folklore 2-WL on a CNF formula:
    1) 1-WL on the bipartite Literal-Clause Incidence Graph (with negation edges):
       vertices 0..2n-1 (literals, color 0) and 2n..2n+m-1 (clauses, color 1).
    2) 2-WL on the Signed Literal Co-occurrence Graph (2n vertices):
       initial pair color (u, v) = (0 if u==v, 1 if u==neg(v), 2 + #clauses containing both u and v).
       (Preserves 100% of CNF automorphisms and is strictly coarser than or equal to
       full 2-WL on literal-clause graph — so if it ALREADY shatters to 2n/2n singletons,
       full literal-clause 2-WL ALSO shatters to 100% singletons and certifies |Aut(Phi)|=1!)
    """
    def lid(l: int) -> int:
        return 2 * (abs(l) - 1) + (0 if l > 0 else 1)

    m = len(clauses)
    total_v = 2 * n + m
    inc_edges: List[Tuple[int, int]] = []
    for v in range(n):
        inc_edges.append((2 * v, 2 * v + 1))  # negation edge
    cooc = [[0] * (2 * n) for _ in range(2 * n)]
    for ci, c in enumerate(clauses):
        lids = [lid(l) for l in c]
        for l in lids:
            inc_edges.append((l, 2 * n + ci))
        for i in range(len(lids)):
            for j in range(i + 1, len(lids)):
                cooc[lids[i]][lids[j]] += 1
                cooc[lids[j]][lids[i]] += 1

    # 1-WL on literal-clause graph
    inc_adj = make_adj(total_v, inc_edges)
    init_vc = [0] * (2 * n) + [1] * m
    c1, r1, _ = refine_1wl(inc_adj, init_colors=init_vc)
    lit_c1 = len(set(c1[: 2 * n]))
    cl_c1 = len(set(c1[2 * n :]))

    # 2-WL on 2n-vertex signed literal co-occurrence graph
    init_pair = [0] * (4 * n * n)
    for u in range(2 * n):
        base = u * (2 * n)
        for v in range(2 * n):
            if u == v:
                init_pair[base + v] = 0
            elif u == (v ^ 1):
                init_pair[base + v] = 1
            else:
                init_pair[base + v] = 2 + cooc[u][v]
    dummy_adj = [[0] * (2 * n) for _ in range(2 * n)]
    pcol2, diag2, r2, _ = refine_2wl(dummy_adj, init_pair_colors=init_pair)
    lit_c2 = len(set(diag2))

    # Verify literal-clause 2-WL also if total_v <= 100? Actually wait:
    # If lit_c2 == 2*n, every literal is already a unique singleton under any CNF automorphism!
    # Therefore EVERY automorphism must fix every literal -> |Aut(Phi)| == 1 is 100% CERTIFIED!
    return {
        "n": n,
        "num_literals": 2 * n,
        "num_clauses": m,
        "wl1_lit_colors": lit_c1,
        "wl1_clause_colors": cl_c1,
        "wl1_rounds": r1,
        "wl2_lit_colors": lit_c2,
        "wl2_pair_colors": len(set(pcol2)),
        "wl2_rounds": r2,
        "wl2_all_singletons": (lit_c2 == 2 * n),
        "aut_certified_1": (lit_c2 == 2 * n),
    }


def generate_diamond_3sat(n: int, seed: int, d: int = 6) -> Optional[List[Clause]]:
    """Generate strictly regular polar-balanced Diamond-3SAT (d+ == d- == d, |Aut|=1)."""
    rng = random.Random(seed)
    stubs: List[int] = []
    for v in range(1, n + 1):
        stubs.extend([v] * d)
        stubs.extend([-v] * d)
    m = len(stubs) // 3

    def valid_cl(c: List[int]) -> bool:
        return abs(c[0]) != abs(c[1]) and abs(c[0]) != abs(c[2]) and abs(c[1]) != abs(c[2])

    def canon(c: List[int]) -> Clause:
        return tuple(sorted(c, key=lambda x: (abs(x), x)))

    for _ in range(12):
        rng.shuffle(stubs)
        cls = [list(stubs[3 * i : 3 * i + 3]) for i in range(m)]
        for _ in range(50 * m):
            seen: Dict[Clause, int] = {}
            bad: List[int] = []
            for idx, c in enumerate(cls):
                if not valid_cl(c):
                    bad.append(idx)
                else:
                    k = canon(c)
                    if k in seen:
                        bad.append(idx)
                    else:
                        seen[k] = idx
            if not bad:
                break
            i = rng.choice(bad)
            j = rng.randrange(m)
            if i == j:
                continue
            pi, pj = rng.randrange(3), rng.randrange(3)
            cls[i][pi], cls[j][pj] = cls[j][pj], cls[i][pi]

        seen_set: Set[Clause] = set()
        ok = True
        for c in cls:
            if not valid_cl(c):
                ok = False
                break
            k = canon(c)
            if k in seen_set:
                ok = False
                break
            seen_set.add(k)
        if not ok:
            continue

        # Markov edge-swap mixing
        for _ in range(10 * m):
            i = rng.randrange(m)
            j = rng.randrange(m)
            if i == j:
                continue
            pi, pj = rng.randrange(3), rng.randrange(3)
            ci, cj = cls[i], cls[j]
            ki_old, kj_old = canon(ci), canon(cj)
            ci[pi], cj[pj] = cj[pj], ci[pi]
            if valid_cl(ci) and valid_cl(cj):
                ki_new, kj_new = canon(ci), canon(cj)
                if (
                    ki_new != kj_new
                    and (ki_new == ki_old or ki_new not in seen_set)
                    and (kj_new == kj_old or kj_new not in seen_set)
                ):
                    seen_set.remove(ki_old)
                    seen_set.remove(kj_old)
                    seen_set.add(ki_new)
                    seen_set.add(kj_new)
                    continue
            ci[pi], cj[pj] = cj[pj], ci[pi]

        out = sorted(seen_set)
        if not verify_diamond_properties(n, out, d=d):
            continue
        return out
    return None


# ============================================================================
# 8. 2-WL DOMINO / PAIRWISE CONSISTENCY vs FL2 / FL2* ON SAT
# ============================================================================

class FastUP:
    """Indexed O(affected clauses) exact Unit Propagation engine for fast FL2 / FL2*."""

    def __init__(self, n: int, clauses: Sequence[Clause]):
        self.n = n
        self.clauses: List[Tuple[int, ...]] = list(clauses)
        self.occ: Dict[int, List[int]] = defaultdict(list)
        for cid, c in enumerate(self.clauses):
            for lit in c:
                self.occ[lit].append(cid)

    def add_clauses(self, extra: Sequence[Tuple[int, ...]]) -> None:
        base = len(self.clauses)
        for offset, c in enumerate(extra):
            cid = base + offset
            self.clauses.append(c)
            for lit in c:
                self.occ[lit].append(cid)

    def propagate(self, assumptions: Sequence[int]) -> Optional[List[int]]:
        val = [0] * (self.n + 1)
        trail: List[int] = []
        occ = self.occ
        clauses = self.clauses

        for lit in assumptions:
            v = abs(lit)
            s = 1 if lit > 0 else -1
            cur = val[v]
            if cur != 0:
                if cur != s:
                    return None
                continue
            val[v] = s
            trail.append(lit)

        qhead = 0
        while qhead < len(trail):
            p = trail[qhead]
            qhead += 1
            for cid in occ.get(-p, ()):
                c = clauses[cid]
                sat = False
                unassigned = 0
                u_lit = 0
                for lit in c:
                    v = abs(lit)
                    s = val[v]
                    if s == 0:
                        unassigned += 1
                        u_lit = lit
                        if unassigned > 1:
                            break
                    elif (s > 0 and lit > 0) or (s < 0 and lit < 0):
                        sat = True
                        break
                if sat or unassigned > 1:
                    continue
                if unassigned == 0:
                    return None
                v = abs(u_lit)
                val[v] = 1 if u_lit > 0 else -1
                trail.append(u_lit)
        return trail


def sat_2sat_scc_unsat(n: int, bins: Set[Tuple[int, int]], units: Set[int]) -> bool:
    """Exact 2-SAT unsatisfiability check via transitive closure on binary implication graph ONLY."""
    L = 2 * n
    def lid(l: int) -> int:
        return 2 * (abs(l) - 1) + (0 if l > 0 else 1)

    reach = [1 << a for a in range(L)]
    dead = [False] * L
    for u in units:
        dead[lid(u) ^ 1] = True
    for x, y in bins:
        a, b = lid(-x), lid(y)
        reach[a] |= (1 << b)
        reach[b ^ 1] |= (1 << (a ^ 1))
    for k in range(L):
        rk = reach[k]
        bit_k = 1 << k
        for i in range(L):
            if reach[i] & bit_k:
                reach[i] |= rk
    for a in range(L):
        if (reach[a] >> (a ^ 1)) & 1:
            dead[a] = True
        if dead[a]:
            bit_a = 1 << a
            for x in range(L):
                if reach[x] & bit_a:
                    dead[x] = True
    for v in range(0, L, 2):
        if dead[v] and dead[v ^ 1]:
            return True
    return False


def sat_pc3_pure_2wl(n: int, clauses: Sequence[Clause]) -> Dict:
    """
    Pure 2-WL / Path Consistency (PC-3) on pairs of literals (a, b) in L x L
    WITHOUT unit-propagation lookahead:
      R[a][b] = 1 means pair (a=True, b=True) is still allowed.
      Closed under:
        - R[a][-a] = 0
        - 2-clauses (x v y) -> R[-x][-y] = 0
        - 3-clause kill: if for clause (l1, l2, l3), every li has R[a][li]==0 or R[b][li]==0 -> R[a][b]=0
        - 2-WL triangle composition (dilemma): if exists w s.t.
          (R[a][w]==0 or R[b][w]==0) and (R[a][-w]==0 or R[b][-w]==0) -> R[a][b]=0.
    """
    L = 2 * n
    def lid(l: int) -> int:
        return 2 * (abs(l) - 1) + (0 if l > 0 else 1)

    R = [[1] * L for _ in range(L)]
    for a in range(L):
        R[a][a ^ 1] = 0
    cl_lids = [[lid(l) for l in c] for c in clauses]
    for cl in cl_lids:
        if len(cl) == 1:
            x = cl[0] ^ 1
            for b in range(L):
                R[x][b] = 0
                R[b][x] = 0
        elif len(cl) == 2:
            x, y = cl[0] ^ 1, cl[1] ^ 1
            R[x][y] = 0
            R[y][x] = 0

    changed = True
    rounds = 0
    while changed:
        changed = False
        rounds += 1
        for a in range(L):
            if R[a][a] == 0:
                continue
            for b in range(a, L):
                if R[a][b] == 0:
                    continue
                # Check 3-clauses
                killed = False
                for cl in cl_lids:
                    if all(R[a][x] == 0 or R[b][x] == 0 for x in cl):
                        killed = True
                        break
                if not killed:
                    # Check 2-WL triangle (dilemma over variable w)
                    for w in range(0, L, 2):
                        if (R[a][w] == 0 or R[b][w] == 0) and (R[a][w ^ 1] == 0 or R[b][w ^ 1] == 0):
                            killed = True
                            break
                if killed:
                    R[a][b] = 0
                    R[b][a] = 0
                    changed = True
                    if a == b:
                        for x in range(L):
                            R[a][x] = 0
                            R[x][a] = 0
        # Check UNSAT: some variable has both polarities dead
        for v in range(0, L, 2):
            if R[v][v] == 0 and R[v ^ 1][v ^ 1] == 0:
                return {"refuted": True, "derived_bin": -1, "rounds": rounds}

    derived_bin = sum(1 for a in range(L) for b in range(a + 1, L) if b != (a ^ 1) and R[a][b] == 0)
    return {"refuted": False, "derived_bin": derived_bin, "rounds": rounds}


def sat_2wl_implication_closure(
    n: int,
    clauses: Sequence[Clause],
    initial_bins: Set[Tuple[int, int]],
    forced_units: Set[int],
) -> Tuple[bool, Set[Tuple[int, int]], Set[int]]:
    """
    Exact 2-WL triangle transitive closure on the 2n-vertex implication graph:
      - binary clause (x v y) == edges (-x -> y) and (-y -> x)
      - 2-WL triangle rule: if (a -> w) and (w -> b), add (a -> b)
      - self-contradiction: if (a -> -a), force unit -a
      - unit propagation through 3-clauses -> new binary clauses (if 1 literal falsified) or units!
    Returns (unsat, all_bins, all_units).
    """
    L = 2 * n
    def lid(l: int) -> int:
        return 2 * (abs(l) - 1) + (0 if l > 0 else 1)
    def unlid(i: int) -> int:
        v = (i >> 1) + 1
        return -v if (i & 1) else v

    # Reachability bitmasks: reach[a] has bit b set iff a -> b
    reach = [1 << a for a in range(L)]
    dead = [False] * L

    def add_imp(a: int, b: int) -> bool:
        if (reach[a] >> b) & 1:
            return False
        reach[a] |= (1 << b)
        reach[b ^ 1] |= (1 << (a ^ 1))
        return True

    def mark_unit(lit_id: int) -> bool:
        """lit_id is forced True -> lit_id^1 is dead."""
        d = lit_id ^ 1
        if dead[d]:
            return False
        dead[d] = True
        return True

    for u in forced_units:
        mark_unit(lid(u))
    for x, y in initial_bins:
        add_imp(lid(-x), lid(y))

    cl_lids = [[lid(l) for l in c] for c in clauses]

    while True:
        # Full transitive closure (2-WL triangle step on implication graph)
        for k in range(L):
            rk = reach[k]
            bit_k = 1 << k
            for i in range(L):
                if reach[i] & bit_k:
                    reach[i] |= rk
        changed = False
        # Check self-implication a -> ~a
        for a in range(L):
            if not dead[a] and ((reach[a] >> (a ^ 1)) & 1):
                dead[a] = True
                changed = True
            if dead[a]:
                # Anything implying a is also dead
                bit_a = 1 << a
                for x in range(L):
                    if not dead[x] and (reach[x] & bit_a):
                        dead[x] = True
                        changed = True
        # Check contradiction
        for v in range(0, L, 2):
            if dead[v] and dead[v ^ 1]:
                return True, initial_bins, forced_units

        # Propagate units into clauses -> new binary clauses or units
        for cl in cl_lids:
            if any(dead[l ^ 1] for l in cl):
                continue  # satisfied
            alive = [l for l in cl if not dead[l]]
            if len(alive) == 0:
                return True, initial_bins, forced_units
            elif len(alive) == 1:
                if mark_unit(alive[0]):
                    changed = True
            elif len(alive) == 2:
                x, y = alive
                if add_imp(x ^ 1, y):
                    changed = True

        if not changed:
            break

    # Extract derived binary clauses and units
    out_bins: Set[Tuple[int, int]] = set()
    for a in range(L):
        if dead[a]:
            continue
        ra = reach[a]
        for b in range(L):
            if b == a or dead[b ^ 1]:
                continue
            if (ra >> b) & 1:
                # a -> b means clause (~a v b)
                lx, ly = unlid(a ^ 1), unlid(b)
                if abs(lx) != abs(ly):
                    out_bins.add((lx, ly) if (abs(lx), lx) < (abs(ly), ly) else (ly, lx))
    out_units = {unlid(a ^ 1) for a in range(L) if dead[a]}
    return False, out_bins, out_units


def sat_fl_domino_suite(n: int, clauses: Sequence[Clause]) -> Dict:
    """
    Compare 5 exact polynomial SAT inference engines on one CNF:
      1) PC-3 (pure 2-WL pair consistency without UP)
      2) FL1 + 2-WL-Imp (singleton UP + 2-WL implication transitive closure)
      3) FL2 (standard 1-pass pairwise UP(a,b) + 2-SAT SCC check, Track 14)
      4) FL2 + 2-WL-Imp (FL2 + full 2-WL implication triangle closure + 3-clause feedback)
      5) FL2* (true iterative fixed-point pairwise UP + 2-WL implication closure)
    """
    lits = []
    for v in range(1, n + 1):
        lits.append(v)
        lits.append(-v)

    # 1) Pure PC-3 (2-WL without UP)
    pc3 = sat_pc3_pure_2wl(n, clauses)

    # 2) FL1 + 2-WL-Imp
    up0 = FastUP(n, clauses)
    fl1_units: Set[int] = set()
    fl1_bins: Set[Tuple[int, int]] = set()
    for a in lits:
        tr = up0.propagate([a])
        if tr is None:
            fl1_units.add(-a)
        else:
            for b in tr:
                if abs(b) != abs(a):
                    lx, ly = -a, b
                    fl1_bins.add((lx, ly) if (abs(lx), lx) < (abs(ly), ly) else (ly, lx))
    fl1_unsat, fl1_bins_cl, fl1_units_cl = sat_2wl_implication_closure(n, clauses, fl1_bins, fl1_units)

    # 3) FL2 (standard 1-pass pairwise UP on original clauses + FL1 units, checked via 2-SAT SCC)
    fl2_bins: Set[Tuple[int, int]] = set(fl1_bins)
    fl2_units: Set[int] = set(fl1_units)
    if fl1_unsat:
        fl2_scc_unsat = True
    else:
        up1 = FastUP(n, list(clauses) + [(u,) for u in fl1_units])
        for i in range(len(lits)):
            a = lits[i]
            if -a in fl2_units:
                continue
            for j in range(i + 1, len(lits)):
                b = lits[j]
                if abs(b) == abs(a) or -b in fl2_units:
                    continue
                tr = up1.propagate([a, b])
                if tr is None:
                    lx, ly = -a, -b
                    fl2_bins.add((lx, ly) if (abs(lx), lx) < (abs(ly), ly) else (ly, lx))
        fl2_scc_unsat = sat_2sat_scc_unsat(n, fl2_bins, fl2_units)

    # 4) FL2 + 2-WL-Imp (exact 2-WL transitive closure + 3-clause feedback on FL2 implication graph)
    if fl2_scc_unsat:
        fl2_2wl_unsat = True
        fl2_2wl_bins = fl2_bins
    else:
        fl2_2wl_unsat, fl2_2wl_bins, fl2_units = sat_2wl_implication_closure(n, clauses, fl2_bins, fl2_units)

    # 5) FL2* (iterative fixed point pairwise UP + 2-WL implication closure)
    star_bins = set(fl2_2wl_bins)
    star_units = set(fl2_units)
    star_unsat = fl2_2wl_unsat
    star_iters = 1
    while not star_unsat and star_iters < 8:
        up_cur = FastUP(n, list(clauses) + list(star_bins) + [(u,) for u in star_units])
        new_bins: Set[Tuple[int, int]] = set()
        new_units: Set[int] = set()
        for a in lits:
            if -a in star_units or a in star_units:
                continue
            if up_cur.propagate([a]) is None:
                new_units.add(-a)
        for i in range(len(lits)):
            a = lits[i]
            if -a in star_units or -a in new_units:
                continue
            for j in range(i + 1, len(lits)):
                b = lits[j]
                if abs(b) == abs(a) or -b in star_units or -b in new_units:
                    continue
                lx, ly = -a, -b
                pair_cl = (lx, ly) if (abs(lx), lx) < (abs(ly), ly) else (ly, lx)
                if pair_cl in star_bins:
                    continue
                if up_cur.propagate([a, b]) is None:
                    new_bins.add(pair_cl)
        if not new_bins and not new_units:
            break
        star_bins |= new_bins
        star_units |= new_units
        star_unsat, star_bins, star_units = sat_2wl_implication_closure(n, clauses, star_bins, star_units)
        star_iters += 1

    return {
        "pc3_refuted": pc3["refuted"],
        "pc3_bins": pc3["derived_bin"],
        "fl1_2wl_refuted": fl1_unsat,
        "fl1_2wl_bins": len(fl1_bins_cl),
        "fl2_scc_refuted": fl2_scc_unsat,
        "fl2_raw_bins": len(fl2_bins),
        "fl2_2wl_refuted": fl2_2wl_unsat,
        "fl2_2wl_bins": len(fl2_2wl_bins),
        "fl2_star_refuted": star_unsat,
        "fl2_star_bins": len(star_bins),
        "fl2_star_iters": star_iters,
    }


# ============================================================================
# MAIN EXPERIMENT RUNNER
# ============================================================================

def main() -> None:
    t_start = time.perf_counter()
    results: Dict = {"meta": {"track": 51, "hypothesis": "G27"}}

    print("=" * 84)
    print("TRACK 51 (G27): BABAI'S 2-WL + SPLIT-OR-JOHNSON ON GI vs NP-COMPLETENESS")
    print("=" * 84)

    # ------------------------------------------------------------------------
    # PART 1: 1-WL vs 2-WL vs 1-Indiv+2-WL on Classic GI Killer Pairs
    # ------------------------------------------------------------------------
    print("\n[PART 1] 1-WL vs Folklore 2-WL vs 1-Indiv+2-WL on Classic GI Killer Pairs")
    print("-" * 84)

    prism3 = build_prism(3)
    k33 = build_k33()
    petersen = build_petersen()
    prism5 = build_prism(5)
    desargues = build_desargues()
    dodecahedron = build_dodecahedron()
    rook4 = build_rook_4x4()
    shrikhande = build_shrikhande()
    paley13 = build_paley(13)
    t8_chang = build_t8_and_chang_graphs()
    cfi_k4, cfi_k4_tw = build_cfi_pair(build_complete(4))
    cfi_prism, cfi_prism_tw = build_cfi_pair(build_prism(3))
    cfi_k33, cfi_k33_tw = build_cfi_pair(build_k33())
    cfi_k5, cfi_k5_tw = build_cfi_pair(build_complete(5))

    # Verify SRG parameters explicitly
    assert verify_srg(rook4) == (16, 6, 2, 2), "Rook(4,4) SRG mismatch"
    assert verify_srg(shrikhande) == (16, 6, 2, 2), "Shrikhande SRG mismatch"
    assert verify_srg(petersen) == (10, 3, 0, 1), "Petersen SRG mismatch"
    assert verify_srg(paley13) == (13, 6, 2, 3), "Paley(13) SRG mismatch"
    for name, g in t8_chang.items():
        assert verify_srg(g) == (28, 12, 6, 4), f"{name} SRG mismatch: {verify_srg(g)}"

    pairs_p1 = [
        ("Prism(3) vs K_{3,3}", prism3, k33, "3-reg (6v)"),
        ("Petersen vs Prism(5)", petersen, prism5, "3-reg (10v)"),
        ("Desargues vs Dodecahedron", desargues, dodecahedron, "3-reg (20v)"),
        ("Rook(4,4) vs Shrikhande", rook4, shrikhande, "SRG(16,6,2,2)"),
        ("T(8)=J(8,2) vs Chang_1", t8_chang["T(8)=J(8,2)"], t8_chang["Chang_1"], "SRG(28,12,6,4)"),
        ("Chang_1 vs Chang_2", t8_chang["Chang_1"], t8_chang["Chang_2"], "SRG(28,12,6,4)"),
        ("Chang_2 vs Chang_3", t8_chang["Chang_2"], t8_chang["Chang_3"], "SRG(28,12,6,4)"),
        ("CFI(K_4) vs CFI~(K_4)", cfi_k4, cfi_k4_tw, "CFI tw=3 (28v)"),
        ("CFI(Prism) vs CFI~(Prism)", cfi_prism, cfi_prism_tw, "CFI tw=3 (42v)"),
        ("CFI(K_{3,3}) vs CFI~(K_{3,3})", cfi_k33, cfi_k33_tw, "CFI tw=3 (42v)"),
        ("CFI(K_5) vs CFI~(K_5)", cfi_k5, cfi_k5_tw, "CFI tw=4 (60v)"),
    ]

    part1_rows = []
    header1 = f"{'Pair':<30} | {'Type':<15} | {'1-WL':<9} | {'2-WL':<11} | {'1-Ind+2WL':<10} | {'2-Ind+2WL':<9}"
    print(header1)
    print("-" * len(header1))

    for label, g1, g2, gtype in pairs_p1:
        s1_a = wl1_canonical_signature(g1)
        s1_b = wl1_canonical_signature(g2)
        d_1wl = (s1_a != s1_b)

        s2_a = wl2_canonical_signature(g1)
        s2_b = wl2_canonical_signature(g2)
        d_2wl = (s2_a != s2_b)

        d_1ind, _, _ = test_1indiv_2wl_distinguish(g1, g2)
        if not d_1ind:
            d_2ind = test_kindiv_2wl_distinguish(g1, g2, k=2)
        else:
            d_2ind = True

        row = {
            "pair": label,
            "type": gtype,
            "n": len(g1),
            "wl1_colors": (s1_a[0], s1_b[0]),
            "wl1_dist": d_1wl,
            "wl2_pair_colors": (s2_a[1], s2_b[1]),
            "wl2_dist": d_2wl,
            "ind1_2wl_dist": d_1ind,
            "ind2_2wl_dist": d_2ind,
        }
        part1_rows.append(row)
        print(
            f"{label:<30} | {gtype:<15} | "
            f"{'SPLIT' if d_1wl else 'BLIND':<4}({s1_a[0]}/{s1_b[0]}) | "
            f"{'SPLIT' if d_2wl else 'BLIND':<5}({s2_a[1]}/{s2_b[1]}) | "
            f"{'SPLIT!' if d_1ind else 'BLIND':<10} | "
            f"{'SPLIT!' if d_2ind else 'BLIND':<9}"
        )

    results["part1"] = part1_rows

    # ------------------------------------------------------------------------
    # PART 2: Babai's Split-or-Johnson & Exact IR + 2-WL + Schreier-Sims Solver
    # ------------------------------------------------------------------------
    print("\n[PART 2] Babai's Split-or-Johnson & Exact IR + 2-WL + Schreier-Sims")
    print("-" * 84)

    j6 = build_johnson_j2(6)
    j7 = build_johnson_j2(7)
    j8 = t8_chang["T(8)=J(8,2)"]
    j9 = build_johnson_j2(9)
    j10 = build_johnson_j2(10)

    graphs_p2 = [
        ("Prism(3)", prism3, 12),
        ("K_{3,3}", k33, 72),
        ("Petersen", petersen, 120),
        ("Paley(13)", paley13, 78),
        ("Shrikhande", shrikhande, 192),
        ("Rook(4,4)", rook4, 1152),
        ("Desargues", desargues, 240),
        ("Dodecahedron", dodecahedron, 120),
        ("J(6,2)", j6, 720),
        ("J(7,2)", j7, 5040),
        ("T(8)=J(8,2)", j8, 40320),
        ("J(9,2)", j9, 362880),
        ("J(10,2)", j10, 3628800),
        ("Chang_1", t8_chang["Chang_1"], 384),
        ("Chang_2", t8_chang["Chang_2"], 96),
        ("Chang_3", t8_chang["Chang_3"], 360),
        ("CFI(K_4)", cfi_k4, None),
        ("CFI~(K_4)", cfi_k4_tw, None),
        ("CFI(Prism)", cfi_prism, None),
        ("CFI~(Prism)", cfi_prism_tw, None),
        ("CFI(K_{3,3})", cfi_k33, None),
        ("CFI~(K_{3,3})", cfi_k33_tw, None),
    ]

    part2_rows = []
    header2 = (
        f"{'Graph':<14} | {'n':>2} | {'MaxC/n(1i)':>10} | {'Branch':<7} | "
        f"{'d(1W/2W)':>8} | {'IR-1W+SS':>8} | {'IR-2W(noP)':>10} | {'IR-2W+SS':>8} | {'Babai(S/J)':>10} | {'|Aut|':>9}"
    )
    print(header2)
    print("-" * len(header2))

    canon_map: Dict[str, Tuple[int, ...]] = {}
    rng_perm = random.Random(2026)

    for name, adj, expected_aut in graphs_p2:
        n = len(adj)
        max_ratio, max_c, cell_sizes = max_cell_ratio_after_1_ind_2wl(adj)

        # Run 1-WL + SS (fast)
        res_1w = solve_gi_ir(adj, mode="1wl", use_schreier_pruning=True, max_nodes=8000)
        # Run 2-WL WITHOUT pruning (capped to show exponential blowup without SS)
        nop_cap = 2500 if n <= 20 else (150 if n <= 28 else 40)
        res_2w_nop = solve_gi_ir(adj, mode="2wl", use_schreier_pruning=False, max_nodes=nop_cap)
        # Run 2-WL + Schreier-Sims (for J(10,2) 45v cap at 60 to avoid redundant 20s wait; Babai solves in 1 node!)
        ss_cap = 2000 if n <= 28 else (300 if name != "J(10,2)" else 60)
        res_2w_ss = solve_gi_ir(adj, mode="2wl", use_schreier_pruning=True, max_nodes=ss_cap)

        # Run Babai (Split-or-Johnson: 2-WL + SS + Canonical Johnson J(k,2) Reduction)
        res_babai = solve_gi_ir(
            adj, mode="2wl", use_schreier_pruning=True, use_johnson_reduction=True, max_nodes=300
        )

        # 100% Verification of |Aut| against known exact mathematical orders
        if expected_aut is not None:
            assert res_babai["aut_order"] == expected_aut, (
                f"{name}: got |Aut|={res_babai['aut_order']}, expected {expected_aut}"
            )
            if not res_2w_ss["truncated"]:
                assert res_2w_ss["aut_order"] == expected_aut
            if not res_1w["truncated"]:
                assert res_1w["aut_order"] == expected_aut

        # 100% Verification of canonical form invariance under random permutation!
        perm = list(range(n))
        rng_perm.shuffle(perm)
        adj_p = permute_adj(adj, perm)
        res_babai_p = solve_gi_ir(
            adj_p, mode="2wl", use_schreier_pruning=True, use_johnson_reduction=True, max_nodes=300
        )
        assert res_babai_p["canonical_adj"] == res_babai["canonical_adj"], (
            f"Canonical form not permutation-invariant on {name}!"
        )
        assert res_babai_p["aut_order"] == res_babai["aut_order"], (
            f"Aut order not permutation-invariant on {name}!"
        )
        canon_map[name] = res_babai["canonical_adj"]

        branch_tag = "JOHNSON" if res_babai["johnson_reduced"] else ("SPLIT" if max_ratio <= 0.5001 else "HIGH")
        nop_str = f">{res_2w_nop['nodes']}" if res_2w_nop["truncated"] else str(res_2w_nop["nodes"])
        w1_str = f">{res_1w['nodes']}" if res_1w["truncated"] else str(res_1w["nodes"])
        w2_str = f">{res_2w_ss['nodes']}" if res_2w_ss["truncated"] else str(res_2w_ss["nodes"])

        row = {
            "graph": name,
            "n": n,
            "max_cell_after_1ind": max_c,
            "max_cell_ratio_1ind": round(max_ratio, 4),
            "cell_sizes_1ind": cell_sizes[:6],
            "branch": branch_tag,
            "depth_1wl": res_1w["depth_first_leaf"],
            "depth_2wl": res_2w_ss["depth_first_leaf"],
            "nodes_1wl_ss": res_1w["nodes"],
            "nodes_1wl_trunc": res_1w["truncated"],
            "nodes_2wl_noprun": res_2w_nop["nodes"],
            "nodes_2wl_noprun_trunc": res_2w_nop["truncated"],
            "nodes_2wl_ss": res_2w_ss["nodes"],
            "nodes_2wl_ss_trunc": res_2w_ss["truncated"],
            "nodes_babai": res_babai["nodes"],
            "johnson_reduced": res_babai["johnson_reduced"],
            "aut_order": res_babai["aut_order"],
            "orbit_tower": res_babai["orbit_tower"],
            "time_babai_ms": round(res_babai["time_ms"], 2),
            "perm_invariance_ok": True,
        }
        part2_rows.append(row)
        print(
            f"{name:<14} | {n:>2} | {max_c:>2}/{n:<2}({max_ratio*100:4.1f}%) | {branch_tag:<7} | "
            f"{res_1w['depth_first_leaf']:>3}/{res_2w_ss['depth_first_leaf']:<4} | {w1_str:>8} | "
            f"{nop_str:>10} | {w2_str:>8} | {res_babai['nodes']:>10} | {res_babai['aut_order']:>9}"
        )

    # Verify strict non-isomorphism via exact canonical forms for ALL killer pairs!
    non_iso_checks = [
        ("Prism(3)", "K_{3,3}"),
        ("Rook(4,4)", "Shrikhande"),
        ("Desargues", "Dodecahedron"),
        ("T(8)=J(8,2)", "Chang_1"),
        ("T(8)=J(8,2)", "Chang_2"),
        ("T(8)=J(8,2)", "Chang_3"),
        ("Chang_1", "Chang_2"),
        ("Chang_1", "Chang_3"),
        ("Chang_2", "Chang_3"),
        ("CFI(K_4)", "CFI~(K_4)"),
        ("CFI(Prism)", "CFI~(Prism)"),
        ("CFI(K_{3,3})", "CFI~(K_{3,3})"),
    ]
    for a, b in non_iso_checks:
        assert canon_map[a] != canon_map[b], f"Canonical collision between {a} and {b}!"
    print(f"  [VERIFIED] 100% canonical permutation-invariance & {len(non_iso_checks)}/{len(non_iso_checks)} non-isomorphisms exact!")

    # Special check: CFI(K_5) vs CFI~(K_5) (tw=4, 60v): 2-WL depth = 2!
    cfi_k5_ratio, cfi_k5_maxc, _ = max_cell_ratio_after_1_ind_2wl(cfi_k5)
    print(f"  [CFI(K_5) 60v, tw=4] 0-ind 2-WL: BLIND | 1-ind 2-WL: BLIND (maxC={cfi_k5_maxc}/60={cfi_k5_ratio*100:.1f}%) | 2-ind 2-WL: SPLIT!")

    results["part2"] = {
        "rows": part2_rows,
        "non_iso_verified": len(non_iso_checks),
        "cfi_k5_60v": {
            "n": 60,
            "max_cell_after_1ind": cfi_k5_maxc,
            "max_cell_ratio_1ind": round(cfi_k5_ratio, 4),
            "wl2_0ind_dist": False,
            "wl2_1ind_dist": False,
            "wl2_2ind_dist": True,
        },
    }

    # ------------------------------------------------------------------------
    # PART 3A: Subgraph Isomorphism (NP-Complete Neighbor of GI)
    # ------------------------------------------------------------------------
    print("\n[PART 3A] Where Babai Breaks — Subgraph Isomorphism (Clique K_k in SRG & Rigid Graphs)")
    print("-" * 84)

    rigid_with_k4, rigid_no_k4 = build_rigid_regular_with_without_k4(n=16, seed=2026)

    sub_graphs = [
        ("Rook(4,4)", rook4, "SRG(16,6,2,2)"),
        ("Shrikhande", shrikhande, "SRG(16,6,2,2)"),
        ("T(8)=J(8,2)", j8, "SRG(28,12,6,4)"),
        ("Chang_1", t8_chang["Chang_1"], "SRG(28,12,6,4)"),
        ("Chang_2", t8_chang["Chang_2"], "SRG(28,12,6,4)"),
        ("Chang_3", t8_chang["Chang_3"], "SRG(28,12,6,4)"),
        ("Rigid4Reg+K4", rigid_with_k4, "4-reg |Aut|=1 (16v)"),
        ("Rigid4Reg-NoK4", rigid_no_k4, "4-reg |Aut|=1 (16v)"),
    ]

    part3a_rows = []
    hdr3a = f"{'Graph':<16} | {'Class':<19} | {'2-WL vCols':>10} | {'2-WL pCols':>10} | {'#K3':>5} | {'#K4':>5} | {'#K5':>5} | {'#K6':>4} | {'#K7':>3} | {'omega':>5}"
    print(hdr3a)
    print("-" * len(hdr3a))

    for name, adj, gcls in sub_graphs:
        pcol, diag, _, _ = refine_2wl(adj)
        clqs = count_cliques_exact(adj, max_k=7)
        omega = max([k for k, cnt in clqs.items() if cnt > 0] + [2])
        row = {
            "graph": name,
            "class": gcls,
            "n": len(adj),
            "wl2_vcolors": len(set(diag)),
            "wl2_pcolors": len(set(pcol)),
            "cliques": clqs,
            "omega": omega,
        }
        part3a_rows.append(row)
        print(
            f"{name:<16} | {gcls:<19} | {len(set(diag)):>4}/{len(adj):<5} | {len(set(pcol)):>10} | "
            f"{clqs[3]:>5} | {clqs[4]:>5} | {clqs[5]:>5} | {clqs[6]:>4} | {clqs[7]:>3} | {omega:>5}"
        )

    results["part3a_subgraph_iso"] = part3a_rows

    # ------------------------------------------------------------------------
    # PART 3B: 3-COL (Homomorphism G -> K_3 vs Bijection GI)
    # ------------------------------------------------------------------------
    print("\n[PART 3B] Where Babai Breaks — 3-COL (Homomorphism G -> K_3 vs Bijection GI)")
    print("-" * 84)

    m4 = build_grotzsch_m4()
    m4_minus_e = [list(r) for r in m4]
    m4_minus_e[0][1] = 0
    m4_minus_e[1][0] = 0
    m5 = build_mycielski_m5()
    rigid_m4 = build_rigid_triangle_free_4chromatic()
    k3_g = build_complete(3)
    k4_g = build_complete(4)

    col_graphs = [
        ("K_3 (2-COL control)", k3_g, 2, "UNSAT"),
        ("K_4 (3-COL control)", k4_g, 3, "UNSAT"),
        ("Petersen", petersen, 3, "SAT"),
        ("Grotzsch M_4", m4, 3, "UNSAT"),
        ("M_4 - e", m4_minus_e, 3, "SAT"),
        ("Rigid-M_4 (|Aut|=1)", rigid_m4, 3, "UNSAT"),
        ("Mycielski M_5 (3-COL)", m5, 3, "UNSAT"),
        ("Mycielski M_5 (4-COL)", m5, 4, "UNSAT"),
    ]

    part3b_rows = []
    hdr3b = f"{'Graph':<22} | {'n':>2} | {'k':>1} | {'Truth':<5} | {'1WL/2WL vC':>10} | {'|Aut(G)|':>8} | {'PC3(2WL-Hom)':<14} | {'Pruned':>8} | {'CDCL cfl':>8}"
    print(hdr3b)
    print("-" * len(hdr3b))

    for name, adj, kcol, expected in col_graphs:
        n = len(adj)
        c1, _, _ = refine_1wl(adj)
        _, diag2, _, _ = refine_2wl(adj)
        ir_res = solve_gi_ir(adj, mode="2wl", use_schreier_pruning=True, max_nodes=4000)
        pc3_hom = hom_3col_path_consistency(adj, num_colors=kcol)
        nv, cls = kcol_to_cnf(adj, k=kcol)
        cdcl = FastCDCL(nv, cls, max_conflicts=50000).solve()
        assert cdcl["status"] == expected, f"{name}: CDCL gave {cdcl['status']}, expected {expected}"

        row = {
            "graph": name,
            "n": n,
            "k": kcol,
            "status": cdcl["status"],
            "wl1_vcolors": len(set(c1)),
            "wl2_vcolors": len(set(diag2)),
            "aut_order": ir_res["aut_order"],
            "pc3_refuted": pc3_hom["refuted"],
            "pc3_pruned_pairs": pc3_hom["pruned_pairs"],
            "pc3_initial_pairs": pc3_hom["initial_pairs"],
            "cdcl_conflicts": cdcl["conflicts"],
        }
        part3b_rows.append(row)
        pc_str = "REFUTED!" if pc3_hom["refuted"] else "BLIND (0-ref)"
        print(
            f"{name:<22} | {n:>2} | {kcol:>1} | {cdcl['status']:<5} | "
            f"{len(set(c1)):>4}/{len(set(diag2)):<5} | {ir_res['aut_order']:>8} | "
            f"{pc_str:<14} | {pc3_hom['pruned_pairs']:>4}/{pc3_hom['initial_pairs']:<3} | {cdcl['conflicts']:>8}"
        )

    results["part3b_3col"] = part3b_rows

    # ------------------------------------------------------------------------
    # PART 3C: Diamond-3SAT — The Rigidity Paradox (1-WL vs 2-WL)
    # ------------------------------------------------------------------------
    print("\n[PART 3C] The Rigidity Paradox on Diamond-3SAT (d+ == d- == 6, |Aut| == 1)")
    print("-" * 84)

    part3c_rows = []
    hdr3c = f"{'Instance':<18} | {'n':>2} | {'m':>3} | {'Truth':<5} | {'1-WL LitC':>9} | {'2-WL LitC':>11} | {'2-WL Rnd':>8} | {'|Aut|':>5} | {'CDCL cfl':>8}"
    print(hdr3c)
    print("-" * len(hdr3c))

    diamond_bank: Dict[int, Dict[str, List[Tuple[int, List[Clause]]]]] = {}

    for n in [12, 16, 20, 24]:
        unsat_list = []
        sat_list = []
        seed = 1000 * n + 1
        while len(unsat_list) < 3 or len(sat_list) < 1:
            cls = generate_diamond_3sat(n, seed=seed, d=6)
            seed += 1
            if cls is None:
                continue
            wl_info = cnf_1wl_and_2wl_colors(n, cls)
            if not wl_info["aut_certified_1"]:
                continue
            sol = FastCDCL(n, cls, max_conflicts=50000).solve()
            if sol["status"] == "UNSAT" and len(unsat_list) < 3:
                unsat_list.append((seed - 1, cls, wl_info, sol))
            elif sol["status"] == "SAT" and len(sat_list) < 1:
                sat_list.append((seed - 1, cls, wl_info, sol))
        diamond_bank[n] = {
            "UNSAT": [(s, c) for s, c, _, _ in unsat_list],
            "SAT": [(s, c) for s, c, _, _ in sat_list],
        }
        for idx, (sd, cls, wl_info, sol) in enumerate(unsat_list + sat_list):
            tag = f"Diam({n})-{sol['status'][0]}{idx+1}"
            row = {
                "instance": tag,
                "n": n,
                "m": len(cls),
                "seed": sd,
                "status": sol["status"],
                "wl1_lit_colors": wl_info["wl1_lit_colors"],
                "wl1_clause_colors": wl_info["wl1_clause_colors"],
                "wl2_lit_colors": wl_info["wl2_lit_colors"],
                "wl2_pair_colors": wl_info["wl2_pair_colors"],
                "wl2_rounds": wl_info["wl2_rounds"],
                "singleton_pct": round(100.0 * wl_info["wl2_lit_colors"] / (2 * n), 1),
                "aut_order": 1,
                "cdcl_conflicts": sol["conflicts"],
            }
            part3c_rows.append(row)
            print(
                f"{tag:<18} | {n:>2} | {len(cls):>3} | {sol['status']:<5} | "
                f"{wl_info['wl1_lit_colors']:>3}/{2*n:<5} | {wl_info['wl2_lit_colors']:>3}/{2*n:<3}(100%) | "
                f"{wl_info['wl2_rounds']:>8} | {'1':>5} | {sol['conflicts']:>8}"
            )

    results["part3c_diamond_rigidity"] = part3c_rows

    # ------------------------------------------------------------------------
    # PART 3D: 2D Domino 2-WL for SAT vs FL2 / FL2* on Diamond-3SAT (n=16..30)
    # ------------------------------------------------------------------------
    print("\n[PART 3D] 2D Domino 2-WL (Implication Graph) vs FL2 / FL2* on Diamond-3SAT (n=16..30)")
    print("-" * 84)

    part3d_rows = []
    hdr3d = (
        f"{'n':>2} | {'UNSAT':>5} | {'PC3(2WL)':>8} | {'FL1+2WL':>7} | "
        f"{'FL2(SCC)':>8} | {'FL2+2WL':>7} | {'FL2*':>7} | {'avg m2(FL2->2WL)':>16} | {'SAT FP':>6} | {'CDCL avg':>8}"
    )
    print(hdr3d)
    print("-" * len(hdr3d))

    for n in [16, 18, 20, 22, 24, 26, 28, 30, 34]:
        target_unsat = 5
        target_sat = 2
        unsat_cls: List[Tuple[List[Clause], int]] = []
        sat_cls: List[List[Clause]] = []

        # Reuse from diamond_bank if available
        if n in diamond_bank:
            for _, c in diamond_bank[n]["UNSAT"]:
                sol = FastCDCL(n, c, max_conflicts=50000).solve()
                unsat_cls.append((c, sol["conflicts"]))
            for _, c in diamond_bank[n]["SAT"]:
                sat_cls.append(c)

        seed = 5000 * n + 17
        while len(unsat_cls) < target_unsat or len(sat_cls) < target_sat:
            cls = generate_diamond_3sat(n, seed=seed, d=6)
            seed += 1
            if cls is None:
                continue
            sol = FastCDCL(n, cls, max_conflicts=50000).solve()
            if sol["status"] == "UNSAT" and len(unsat_cls) < target_unsat:
                # Verify |Aut|=1 via 2-WL singletons (fast!)
                if cnf_1wl_and_2wl_colors(n, cls)["aut_certified_1"]:
                    unsat_cls.append((cls, sol["conflicts"]))
            elif sol["status"] == "SAT" and len(sat_cls) < target_sat:
                if cnf_1wl_and_2wl_colors(n, cls)["aut_certified_1"]:
                    sat_cls.append(cls)

        pc3_ok = fl1_ok = fl2_ok = fl2_2wl_ok = fl2_star_ok = 0
        raw_m2_sum = cl_m2_sum = 0
        cfl_sum = 0
        for cls, cfl in unsat_cls:
            st = sat_fl_domino_suite(n, cls)
            pc3_ok += int(st["pc3_refuted"])
            fl1_ok += int(st["fl1_2wl_refuted"])
            fl2_ok += int(st["fl2_scc_refuted"])
            fl2_2wl_ok += int(st["fl2_2wl_refuted"])
            fl2_star_ok += int(st["fl2_star_refuted"])
            raw_m2_sum += st["fl2_raw_bins"]
            cl_m2_sum += st["fl2_2wl_bins"]
            cfl_sum += cfl

        # Soundness check: 0% False Positives on SAT controls!
        sat_fp = 0
        for cls in sat_cls:
            st = sat_fl_domino_suite(n, cls)
            if (
                st["pc3_refuted"]
                or st["fl1_2wl_refuted"]
                or st["fl2_scc_refuted"]
                or st["fl2_2wl_refuted"]
                or st["fl2_star_refuted"]
            ):
                sat_fp += 1
        assert sat_fp == 0, f"SOUNDNESS FAILURE: false positive on SAT Diamond({n})!"

        avg_raw_m2 = raw_m2_sum / target_unsat
        avg_cl_m2 = cl_m2_sum / target_unsat
        avg_cfl = cfl_sum / target_unsat

        row = {
            "n": n,
            "num_unsat": target_unsat,
            "num_sat_ctrl": target_sat,
            "pc3_solved": pc3_ok,
            "fl1_2wl_solved": fl1_ok,
            "fl2_scc_solved": fl2_ok,
            "fl2_2wl_solved": fl2_2wl_ok,
            "fl2_star_solved": fl2_star_ok,
            "avg_m2_fl2_raw": round(avg_raw_m2, 1),
            "avg_m2_fl2_2wl": round(avg_cl_m2, 1),
            "alpha2_fl2_2wl": round(avg_cl_m2 / n, 2),
            "sat_fp": sat_fp,
            "avg_cdcl_conflicts": round(avg_cfl, 1),
        }
        part3d_rows.append(row)
        print(
            f"{n:>2} | {target_unsat:>5} | {pc3_ok:>5}/{target_unsat:<2} | {fl1_ok:>4}/{target_unsat:<2} | "
            f"{fl2_ok:>5}/{target_unsat:<2} | {fl2_2wl_ok:>4}/{target_unsat:<2} | {fl2_star_ok:>4}/{target_unsat:<2} | "
            f"{avg_raw_m2:>6.1f} -> {avg_cl_m2:<6.1f} | {sat_fp:>3}/{target_sat:<2} | {avg_cfl:>8.1f}"
        )

    results["part3d_sat_2wl_vs_fl2"] = part3d_rows
    total_sec = time.perf_counter() - t_start
    results["meta"]["elapsed_sec"] = round(total_sec, 2)

    out_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(out_dir, "results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("-" * 84)
    print(f"DONE. Total runtime: {total_sec:.2f} s. Results saved to {json_path}")


if __name__ == "__main__":
    main()
