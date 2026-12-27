#!/usr/bin/env python3
"""
Track 60 (Chapter 09_cross_track_hybrids, Hypothesis G36 — Cocktail 3):
SWAP = I - 2*singlet (Track 55) (x) SDD / d-DNNF (Track 41) (x) Magic-ZH / ZX-Pivot (Track 37)

Exact #SAT pipeline: ZX-Peel -> SDD / SWAP-Cut.
Pure Python 3 standard library only (zero external dependencies).
Portable relative paths only (from os.path.dirname(os.path.abspath(__file__))).

Contents:
  Part 1: Mixed world Clifford + t Magic (Tseitin-Prism & Tseitin-Expander, n=12,15,18,
          t in {0, 2, 4, 8, 12, 16} + scaling check at n=24):
          Compares all engines by peak memory/nodes, operations, sign index kappa, and time:
            (1) Pure SDD / d-DNNF (spectral vtree bottom-up),
            (2) Pure Magic-ZH-Cat (XOR-Contract) & Magic-ZH (2-term),
            (3) Pure SWAP-Singlet (K_4 / K_6),
            (4) Cocktail A: ZX-Peel + SDD,
            (5) Cocktail B: ZX-Peel + SWAP-Cut (K_4 with SDD component caching).
  Part 2: Pure non-Clifford world — Diamond-3SAT (n = 8, 10, 12, 14, 16; SAT & UNSAT),
          PC3-MUS (UNSAT & -1cl SAT), and Grotzsch M4 (3-COL, 33v, UNSAT & -e SAT):
          Direct audit of whether SWAP = I - 2*singlet at the root cut of the spectral
          vtree reduces SDD's assembly peak (single-branch peak rank vs total branch sum
          and sign cancellation index kappa = Z_abs / max(1, |Z|)).
  Part 3: Quantitative transition law "Peak Memory vs Branch Sum vs Sign Problem":
          Clifford-to-Magic replacement sweep (magic density t/n and Clifford rank ratio
          rank(E)/n) + exact OLS scaling exponents on Diamond-3SAT (n=8..16) explaining
          where Cocktail synergy ends and why Boolean zero-pruning beats signed crossing
          compression on pure Diamond-3SAT.

100% exact #SAT verification on EVERY SINGLE INSTANCE:
  - Exact 2^n bitset brute force for all n <= 18.
  - Exact 2^{k_free} affine enumeration for n = 24 Tseitin + Magic.
  - Exact 3^11 coloring enumeration for Grotzsch M4 (n = 33).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
import itertools
import json
import math
import os
import random
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

Clause = Tuple[int, ...]
# Internal forbidden-assignment clause: sorted tuple of (var_0idx, trigger_val in {0, 1})
FClause = Tuple[Tuple[int, int], ...]
# Local affine equation over k vars: (local_var_bitmask, rhs_bit)
AffEq = Tuple[int, int]
# Affine stabilizer term: (coeff in {-1, +1}, tuple of AffEq, codim)
AffTerm = Tuple[int, Tuple[AffEq, ...], int]
# General affine-literal clause over free vars: tuple of (free_var_bitmask, trigger_parity)
AffClause = Tuple[Tuple[int, int], ...]


# ============================================================================
# 0. EXACT GROUND-TRUTH VERIFIERS & BENCHMARK GENERATORS
# ============================================================================

def canonicalize_clauses(clauses: Sequence[Clause]) -> List[Clause]:
    seen: Set[Clause] = set()
    out: List[Clause] = []
    for cl in clauses:
        # Check tautology and deduplicate literals
        lset: Dict[int, int] = {}
        taut = False
        for l in cl:
            v = abs(l)
            if v in lset:
                if lset[v] != l:
                    taut = True
                    break
            else:
                lset[v] = l
        if taut:
            continue
        c = tuple(sorted(lset.values(), key=lambda x: (abs(x), x)))
        if c not in seen:
            seen.add(c)
            out.append(c)
    out.sort()
    return out


def bruteforce_sharp_sat_bitset(n_vars: int, clauses: Sequence[Clause]) -> int:
    """
    100% exact 2^n brute-force #SAT via vectorized 2^n-bit Python integer bitsets.
    Evaluates all 2^18 = 262,144 assignments in < 1 ms in pure Python stdlib.
    """
    assert 0 <= n_vars <= 19
    total_states = 1 << n_vars
    all_ones = (1 << total_states) - 1
    var_pos: List[int] = []
    for v in range(n_vars):
        half = 1 << v
        span = half << 1
        unit = ((1 << half) - 1) << half
        while span < total_states:
            unit |= unit << span
            span <<= 1
        var_pos.append(unit)
    var_neg = [all_ones ^ m for m in var_pos]

    sat = all_ones
    for cl in clauses:
        cm = 0
        for lit in cl:
            v = abs(lit) - 1
            cm |= var_pos[v] if lit > 0 else var_neg[v]
        sat &= cm
        if sat == 0:
            return 0
    return sat.bit_count()


def bruteforce_sharp_sat_loop(n_vars: int, clauses: Sequence[Clause]) -> int:
    """Naive loop brute force (used to cross-verify bitset verifier at startup)."""
    compiled = []
    for cl in clauses:
        pm = 0
        nm = 0
        for lit in cl:
            bit = 1 << (abs(lit) - 1)
            if lit > 0:
                pm |= bit
            else:
                nm |= bit
        compiled.append((pm, nm))
    cnt = 0
    for x in range(1 << n_vars):
        ok = True
        for pm, nm in compiled:
            if (x & pm) == 0 and (x & nm) == nm:
                ok = False
                break
        if ok:
            cnt += 1
    return cnt


def generate_3regular_prism_graph(num_vertices: int) -> List[Tuple[int, int]]:
    assert num_vertices >= 6 and num_vertices % 2 == 0
    k = num_vertices // 2
    edges: Set[Tuple[int, int]] = set()
    for i in range(k):
        u, v = i, (i + 1) % k
        edges.add((min(u, v), max(u, v)))
        u, v = k + i, k + ((i + 1) % k)
        edges.add((min(u, v), max(u, v)))
        edges.add((i, k + i))
    return sorted(edges)


def generate_random_3regular_graph(num_vertices: int, seed: int) -> List[Tuple[int, int]]:
    """Deterministic simple connected 3-regular expander graph via configuration model."""
    assert num_vertices >= 4 and num_vertices % 2 == 0
    rng = random.Random(seed)
    for _ in range(500):
        stubs = [v for v in range(num_vertices) for _ in range(3)]
        rng.shuffle(stubs)
        edges: Set[Tuple[int, int]] = set()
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
        # Ensure connected
        adj: Dict[int, List[int]] = defaultdict(list)
        for u, v in edges:
            adj[u].append(v)
            adj[v].append(u)
        seen = {0}
        stack = [0]
        while stack:
            u = stack.pop()
            for w in adj[u]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        if len(seen) == num_vertices:
            return sorted(edges)
    raise RuntimeError(f"Failed to generate 3-regular graph V={num_vertices}")


def generate_tseitin_from_edges(
    num_vertices: int,
    edges: Sequence[Tuple[int, int]],
    seed: int = 42,
    unsat: bool = False,
) -> Tuple[int, List[Clause], List[Tuple[int, int]]]:
    """Return (n_vars, cnf_clauses, affine_eqs) for Tseitin 3-XOR CNF on 3-regular graph."""
    inc: Dict[int, List[int]] = defaultdict(list)
    for idx, (u, v) in enumerate(edges, start=1):
        inc[u].append(idx)
        inc[v].append(idx)
    rng = random.Random(seed + 1000)
    charges = [rng.randint(0, 1) for _ in range(num_vertices)]
    if unsat and (sum(charges) % 2 == 0):
        charges[0] ^= 1
    elif (not unsat) and (sum(charges) % 2 == 1):
        charges[0] ^= 1

    clauses: List[Clause] = []
    eqs: List[Tuple[int, int]] = []
    for v in range(num_vertices):
        evars = inc[v]
        rhs = charges[v]
        m = 0
        for ev in evars:
            m |= 1 << (ev - 1)
        eqs.append((m, rhs))
        for bits in itertools.product((0, 1), repeat=len(evars)):
            if (sum(bits) % 2) != rhs:
                cl = tuple(-evars[i] if bits[i] == 1 else evars[i] for i in range(len(evars)))
                clauses.append(cl)
    return len(edges), canonicalize_clauses(clauses), eqs


def add_random_magic_clauses(
    n_vars: int, base_clauses: Sequence[Clause], t: int, seed: int
) -> List[Clause]:
    """Generate t distinct non-Clifford 3-clauses on triples not matching any Tseitin XOR block."""
    rng = random.Random(seed)
    existing = {tuple(sorted(c, key=lambda x: (abs(x), x))) for c in base_clauses}
    base_triples = {tuple(sorted(abs(l) for l in c)) for c in base_clauses}
    magic: List[Clause] = []
    while len(magic) < t:
        vs = tuple(sorted(rng.sample(range(1, n_vars + 1), 3)))
        if vs in base_triples:
            continue
        cl = tuple(v if rng.random() < 0.5 else -v for v in vs)
        if cl not in existing:
            existing.add(cl)
            magic.append(cl)
    return magic


def generate_diamond_3sat(n: int, seed: int, d: int = 6) -> List[Clause]:
    """
    Canonical Diamond-3SAT (Track 18/37/41/55): polar-balanced d+ = d- = 6 regular 3-CNF
    with m = 4n clauses, no duplicate variables per clause, no duplicate clauses.
    """
    rng = random.Random(seed)
    stubs: List[int] = []
    for v in range(1, n + 1):
        stubs.extend([v] * d)
        stubs.extend([-v] * d)
    m = len(stubs) // 3
    assert len(stubs) % 3 == 0

    def valid_cl(c: List[int]) -> bool:
        return abs(c[0]) != abs(c[1]) and abs(c[0]) != abs(c[2]) and abs(c[1]) != abs(c[2])

    def canon(c: List[int]) -> Clause:
        return tuple(sorted(c, key=lambda x: (abs(x), x)))

    for _restart in range(60):
        rng.shuffle(stubs)
        cls = [list(stubs[3 * i : 3 * i + 3]) for i in range(m)]
        for _ in range(60 * m):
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
        if ok:
            return canonicalize_clauses([canon(c) for c in cls])
    raise RuntimeError(f"Failed to generate Diamond-3SAT(n={n}, seed={seed})")


def find_diamond_instances(
    n: int, need_sat: int = 2, need_unsat: int = 2
) -> Tuple[List[Tuple[int, List[Clause], int]], List[Tuple[int, List[Clause], int]]]:
    sats: List[Tuple[int, List[Clause], int]] = []
    unsats: List[Tuple[int, List[Clause], int]] = []
    for seed in range(1, 1000):
        cls = generate_diamond_3sat(n, seed)
        cnt = bruteforce_sharp_sat_bitset(n, cls)
        if cnt > 0 and len(sats) < need_sat:
            sats.append((seed, cls, cnt))
        elif cnt == 0 and len(unsats) < need_unsat:
            unsats.append((seed, cls, cnt))
        if len(sats) >= need_sat and len(unsats) >= need_unsat:
            return sats, unsats
    raise RuntimeError(f"Could not find {need_sat} SAT / {need_unsat} UNSAT for Diamond n={n}")


def canonical_pc3_mus() -> Tuple[int, List[Clause]]:
    """Canonical Track 1 PC3-MUS (10 vars, 19 clauses, UNSAT)."""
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
    clauses = [tuple((v + 1) if pos else -(v + 1) for v, pos in cl) for cl in raw]
    return 10, canonicalize_clauses(clauses)


def generate_grotzsch_3col(remove_edge: bool = False) -> Tuple[int, List[Clause], List[Tuple[int, int]]]:
    """3-Coloring of Grotzsch graph M_4 (11 vertices, 20 edges, 33 vars, UNSAT; -1 edge = SAT)."""
    edges: List[Tuple[int, int]] = []
    for i in range(5):
        u, v = i, (i + 1) % 5
        edges.append((u, v) if u < v else (v, u))
    for i in range(5):
        edges.append(((i - 1) % 5, 5 + i))
        edges.append(((i + 1) % 5, 5 + i))
    for i in range(5):
        edges.append((5 + i, 10))
    edges = sorted(set(edges))
    if remove_edge:
        edges = edges[:-1]

    def cv(v: int, r: int) -> int:
        return 3 * v + r + 1

    clauses: List[Clause] = []
    for v in range(11):
        clauses.append((cv(v, 0), cv(v, 1), cv(v, 2)))
        clauses.append((-cv(v, 0), -cv(v, 1)))
        clauses.append((-cv(v, 0), -cv(v, 2)))
        clauses.append((-cv(v, 1), -cv(v, 2)))
    for u, v in edges:
        for r in range(3):
            clauses.append((-cv(u, r), -cv(v, r)))
    return 33, canonicalize_clauses(clauses), edges


def exact_count_grotzsch_3col(edges: Sequence[Tuple[int, int]]) -> int:
    """100% exact 3^11 = 177,147 brute-force 3-coloring verification for Grotzsch M_4."""
    cnt = 0
    for cols in itertools.product((0, 1, 2), repeat=11):
        ok = True
        for u, v in edges:
            if cols[u] == cols[v]:
                ok = False
                break
        if ok:
            cnt += 1
    return cnt


# ============================================================================
# 1. ENGINE 1 (TRACK 41): SPECTRAL VTREE & CANONICAL SDD / d-DNNF COMPILER
# ============================================================================

def build_primal_graph_from_supports(
    vars_list: Sequence[int], supports: Sequence[Sequence[int]]
) -> Dict[int, Dict[int, float]]:
    adj: Dict[int, Dict[int, float]] = {v: defaultdict(float) for v in vars_list}
    for vs_raw in supports:
        vs = sorted(set(vs_raw))
        k = len(vs)
        if k < 2:
            continue
        w = 1.0 / (k - 1)
        for i in range(k):
            u = vs[i]
            for j in range(i + 1, k):
                v = vs[j]
                adj[u][v] += w
                adj[v][u] += w
    return adj


def spectral_bipartition(
    nodes: Sequence[int],
    adj: Dict[int, Dict[int, float]],
    seed: int = 7,
) -> Tuple[List[int], List[int]]:
    """Balanced Fiedler + Kernighan-Lin bipartition (Track 41 spec)."""
    n = len(nodes)
    if n <= 1:
        return list(nodes), []
    if n == 2:
        return [nodes[0]], [nodes[1]]

    node_set = set(nodes)
    visited: Set[int] = set()
    comps: List[List[int]] = []
    for start in nodes:
        if start in visited:
            continue
        comp: List[int] = []
        stack = [start]
        visited.add(start)
        while stack:
            u = stack.pop()
            comp.append(u)
            for nb, w in adj.get(u, {}).items():
                if nb in node_set and w > 0 and nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        comps.append(comp)
    if len(comps) > 1:
        comps.sort(key=len, reverse=True)
        left: List[int] = []
        right: List[int] = []
        for c in comps:
            if len(left) <= len(right):
                left.extend(c)
            else:
                right.extend(c)
        return left, right

    idx_of = {u: i for i, u in enumerate(nodes)}
    deg = [0.0] * n
    nbrs: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    for i, u in enumerate(nodes):
        s = 0.0
        for nb, w in adj.get(u, {}).items():
            j = idx_of.get(nb)
            if j is not None and j != i and w > 0:
                nbrs[i].append((j, w))
                s += w
        deg[i] = s
    shift = max(deg) + 1.0

    rng = random.Random(seed + n * 31)
    vec = [rng.uniform(-1.0, 1.0) for _ in range(n)]
    mean = sum(vec) / n
    vec = [x - mean for x in vec]
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    vec = [x / norm for x in vec]

    for _ in range(80):
        nxt = [0.0] * n
        for i in range(n):
            acc = (shift - deg[i]) * vec[i]
            for j, w in nbrs[i]:
                acc += w * vec[j]
            nxt[i] = acc
        mean = sum(nxt) / n
        nxt = [x - mean for x in nxt]
        norm = math.sqrt(sum(x * x for x in nxt))
        if norm < 1e-12:
            break
        vec = [x / norm for x in nxt]

    order = sorted(range(n), key=lambda i: (vec[i], nodes[i]))
    half = n // 2
    side = [0] * n
    for pos, i in enumerate(order):
        side[i] = 0 if pos < half else 1

    w_map = [dict(nbrs[i]) for i in range(n)]
    for _ in range(15):
        D = [0.0] * n
        for i in range(n):
            si = side[i]
            ext = 0.0
            inn = 0.0
            for j, w in nbrs[i]:
                if side[j] == si:
                    inn += w
                else:
                    ext += w
            D[i] = ext - inn
        left_ids = [i for i in range(n) if side[i] == 0]
        right_ids = [i for i in range(n) if side[i] == 1]
        best_gain = 1e-9
        best_pair = None
        for i in left_ids:
            wi = w_map[i]
            di = D[i]
            for j in right_ids:
                g = di + D[j] - 2.0 * wi.get(j, 0.0)
                if g > best_gain:
                    best_gain = g
                    best_pair = (i, j)
        if best_pair is None:
            break
        i, j = best_pair
        side[i], side[j] = 1, 0

    left = [nodes[i] for i in range(n) if side[i] == 0]
    right = [nodes[i] for i in range(n) if side[i] == 1]
    return left, right


class VtreeNode:
    __slots__ = ("vid", "var", "left", "right", "parent", "size", "depth", "tin", "tout")

    def __init__(
        self,
        var: Optional[int] = None,
        left: Optional["VtreeNode"] = None,
        right: Optional["VtreeNode"] = None,
    ) -> None:
        self.vid: int = -1
        self.var: Optional[int] = var
        self.left: Optional["VtreeNode"] = left
        self.right: Optional["VtreeNode"] = right
        self.parent: Optional["VtreeNode"] = None
        self.size: int = 1 if var is not None else 0
        self.depth: int = 0
        self.tin: int = 0
        self.tout: int = 0
        if left is not None:
            left.parent = self
        if right is not None:
            right.parent = self

    def leaf_order(self) -> List[int]:
        if self.var is not None:
            return [self.var]
        assert self.left is not None and self.right is not None
        return self.left.leaf_order() + self.right.leaf_order()


def build_spectral_vtree(vars_list: Sequence[int], adj: Dict[int, Dict[int, float]]) -> VtreeNode:
    n = len(vars_list)
    assert n >= 1
    if n == 1:
        return VtreeNode(var=vars_list[0])
    if n == 2:
        return VtreeNode(left=VtreeNode(var=vars_list[0]), right=VtreeNode(var=vars_list[1]))
    left_vars, right_vars = spectral_bipartition(vars_list, adj)
    return VtreeNode(
        left=build_spectral_vtree(left_vars, adj),
        right=build_spectral_vtree(right_vars, adj),
    )


class SDDManager:
    """Canonical Compressed & Trimmed Sentential Decision Diagram (Darwiche 2011)."""

    def __init__(self, root: VtreeNode) -> None:
        self.root = root
        self.vnodes: List[VtreeNode] = []
        self.leaf_vid: Dict[int, int] = {}
        self.postorder: List[int] = []
        self._init_vtree(root)
        self.n_vars = root.size

        self.node_kind: List[int] = [0, 0]
        self.node_vtree: List[int] = [-1, -1]
        self.node_lit: List[int] = [0, 0]
        self.node_elems: List[Tuple[Tuple[int, int], ...]] = [(), ()]
        self.neg_cache: List[int] = [1, 0]

        self.unique_decomp: Dict[Tuple[int, Tuple[Tuple[int, int], ...]], int] = {}
        self.and_cache: Dict[Tuple[int, int], int] = {}
        self.or_cache: Dict[Tuple[int, int], int] = {}

        self.pos_lit: Dict[int, int] = {}
        self.neg_lit: Dict[int, int] = {}
        for var, vid in sorted(self.leaf_vid.items()):
            pid = len(self.node_kind)
            self.node_kind.append(1)
            self.node_vtree.append(vid)
            self.node_lit.append(var)
            self.node_elems.append(())
            self.neg_cache.append(pid + 1)

            nid = len(self.node_kind)
            self.node_kind.append(1)
            self.node_vtree.append(vid)
            self.node_lit.append(-var)
            self.node_elems.append(())
            self.neg_cache.append(pid)

            self.pos_lit[var] = pid
            self.neg_lit[var] = nid

        self.apply_calls: int = 0

    def _init_vtree(self, root: VtreeNode) -> None:
        timer = [0]

        def dfs(u: VtreeNode, depth: int) -> None:
            u.vid = len(self.vnodes)
            self.vnodes.append(u)
            u.depth = depth
            u.tin = timer[0]
            timer[0] += 1
            if u.var is not None:
                u.size = 1
                self.leaf_vid[u.var] = u.vid
            else:
                assert u.left is not None and u.right is not None
                dfs(u.left, depth + 1)
                dfs(u.right, depth + 1)
                u.size = u.left.size + u.right.size
            u.tout = timer[0] - 1
            self.postorder.append(u.vid)

        dfs(root, 0)
        m = len(self.vnodes)
        self.tin = [u.tin for u in self.vnodes]
        self.tout = [u.tout for u in self.vnodes]
        self.left_vid = [u.left.vid if u.left is not None else -1 for u in self.vnodes]
        self.right_vid = [u.right.vid if u.right is not None else -1 for u in self.vnodes]
        self.vsize = [u.size for u in self.vnodes]

        self.lca: List[List[int]] = [[0] * m for _ in range(m)]
        for i in range(m):
            for j in range(i, m):
                u = self.vnodes[i]
                v = self.vnodes[j]
                while u.depth > v.depth:
                    u = u.parent  # type: ignore
                while v.depth > u.depth:
                    v = v.parent  # type: ignore
                while u is not v:
                    u = u.parent  # type: ignore
                    v = v.parent  # type: ignore
                self.lca[i][j] = u.vid
                self.lca[j][i] = u.vid

    def lit(self, l: int) -> int:
        return self.pos_lit[l] if l > 0 else self.neg_lit[-l]

    def neg(self, a: int) -> int:
        na = self.neg_cache[a]
        if na != -1:
            return na
        vid = self.node_vtree[a]
        elems = self.node_elems[a]
        new_pairs = [(p, self.neg(s)) for p, s in elems]
        new_pairs.sort()
        new_elems = tuple(new_pairs)
        key = (vid, new_elems)
        nid = self.unique_decomp.get(key)
        if nid is None:
            nid = len(self.node_kind)
            self.node_kind.append(2)
            self.node_vtree.append(vid)
            self.node_lit.append(0)
            self.node_elems.append(new_elems)
            self.neg_cache.append(a)
            self.unique_decomp[key] = nid
        self.neg_cache[a] = nid
        self.neg_cache[nid] = a
        return nid

    def make_decomp(self, vid: int, pairs: List[Tuple[int, int]]) -> int:
        by_sub: Dict[int, List[int]] = {}
        for p, s in pairs:
            if p == 0:
                continue
            lst = by_sub.get(s)
            if lst is None:
                by_sub[s] = [p]
            else:
                lst.append(p)

        compressed: List[Tuple[int, int]] = []
        for s, plist in by_sub.items():
            mp = plist[0]
            for q in plist[1:]:
                mp = self.or_(mp, q)
            compressed.append((mp, s))

        k = len(compressed)
        if k == 1:
            return compressed[0][1]
        if k == 2:
            (p0, s0), (p1, s1) = compressed
            if s0 == 1 and s1 == 0:
                return p0
            if s0 == 0 and s1 == 1:
                return p1

        compressed.sort()
        elems = tuple(compressed)
        key = (vid, elems)
        nid = self.unique_decomp.get(key)
        if nid is None:
            nid = len(self.node_kind)
            self.node_kind.append(2)
            self.node_vtree.append(vid)
            self.node_lit.append(0)
            self.node_elems.append(elems)
            self.neg_cache.append(-1)
            self.unique_decomp[key] = nid
        return nid

    def and_(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        if a == 1:
            return b
        if b == 1:
            return a
        if a == b:
            return a
        if self.neg_cache[a] == b:
            return 0
        if a > b:
            a, b = b, a
        key = (a, b)
        cached = self.and_cache.get(key)
        if cached is not None:
            return cached
        self.apply_calls += 1

        va = self.node_vtree[a]
        vb = self.node_vtree[b]
        if va == vb:
            if self.node_kind[a] == 1:
                res = 0
            else:
                pairs: List[Tuple[int, int]] = []
                for p, s in self.node_elems[a]:
                    for q, r in self.node_elems[b]:
                        pq = self.and_(p, q)
                        if pq != 0:
                            pairs.append((pq, self.and_(s, r)))
                res = self.make_decomp(va, pairs)
        else:
            w = self.lca[va][vb]
            if w == vb or w == va:
                if w == vb:
                    desc, anc, v_desc = a, b, va
                else:
                    desc, anc, v_desc = b, a, vb
                wL = self.left_vid[w]
                if self.tin[wL] <= self.tin[v_desc] <= self.tout[wL]:
                    pairs = [(self.neg(desc), 0)]
                    for q, r in self.node_elems[anc]:
                        pq = self.and_(desc, q)
                        if pq != 0:
                            pairs.append((pq, r))
                    res = self.make_decomp(w, pairs)
                else:
                    pairs = [(q, self.and_(desc, r)) for q, r in self.node_elems[anc]]
                    res = self.make_decomp(w, pairs)
            else:
                wL = self.left_vid[w]
                if self.tin[wL] <= self.tin[va] <= self.tout[wL]:
                    left_n, right_n = a, b
                else:
                    left_n, right_n = b, a
                res = self.make_decomp(w, [(left_n, right_n), (self.neg(left_n), 0)])

        self.and_cache[key] = res
        return res

    def or_(self, a: int, b: int) -> int:
        if a == 1 or b == 1:
            return 1
        if a == 0:
            return b
        if b == 0:
            return a
        if a == b:
            return a
        if self.neg_cache[a] == b:
            return 1
        if a > b:
            a, b = b, a
        key = (a, b)
        cached = self.or_cache.get(key)
        if cached is not None:
            return cached
        self.apply_calls += 1

        va = self.node_vtree[a]
        vb = self.node_vtree[b]
        if va == vb:
            if self.node_kind[a] == 1:
                res = 1
            else:
                pairs: List[Tuple[int, int]] = []
                for p, s in self.node_elems[a]:
                    for q, r in self.node_elems[b]:
                        pq = self.and_(p, q)
                        if pq != 0:
                            pairs.append((pq, self.or_(s, r)))
                res = self.make_decomp(va, pairs)
        else:
            w = self.lca[va][vb]
            if w == vb or w == va:
                if w == vb:
                    desc, anc, v_desc = a, b, va
                else:
                    desc, anc, v_desc = b, a, vb
                wL = self.left_vid[w]
                if self.tin[wL] <= self.tin[v_desc] <= self.tout[wL]:
                    nd = self.neg(desc)
                    pairs = [(desc, 1)]
                    for q, r in self.node_elems[anc]:
                        pq = self.and_(nd, q)
                        if pq != 0:
                            pairs.append((pq, r))
                    res = self.make_decomp(w, pairs)
                else:
                    pairs = [(q, self.or_(desc, r)) for q, r in self.node_elems[anc]]
                    res = self.make_decomp(w, pairs)
            else:
                wL = self.left_vid[w]
                if self.tin[wL] <= self.tin[va] <= self.tout[wL]:
                    left_n, right_n = a, b
                else:
                    left_n, right_n = b, a
                res = self.make_decomp(w, [(left_n, 1), (self.neg(left_n), right_n)])

        self.or_cache[key] = res
        return res

    def xor_(self, a: int, b: int) -> int:
        return self.or_(self.and_(a, self.neg(b)), self.and_(self.neg(a), b))

    def clause_to_sdd(self, cl: Sequence[int]) -> int:
        res = 0
        for l in cl:
            res = self.or_(res, self.lit(l))
        return res

    def reachable_stats(self, roots: Sequence[int]) -> Tuple[int, int, int, int]:
        """Return (decomp_nodes, effective_nodes, total_elements, ddnnf_nodes)."""
        visited_dec: Set[int] = set()
        sub_lits: Set[int] = set()
        stack: List[Tuple[int, bool]] = [(r, False) for r in roots if r > 1]
        elems_cnt = 0
        while stack:
            u, is_prime = stack.pop()
            if u <= 1:
                continue
            k = self.node_kind[u]
            if k == 1:
                if not is_prime:
                    sub_lits.add(u)
            elif k == 2:
                if u in visited_dec:
                    continue
                visited_dec.add(u)
                es = self.node_elems[u]
                elems_cnt += len(es)
                for p, s in es:
                    if p > 1:
                        stack.append((p, True))
                    if s > 1:
                        stack.append((s, False))
        decomp = len(visited_dec)

        live_dec: Set[int] = set()
        live_lits: Set[int] = set()
        lstack: List[Tuple[int, bool]] = [(r, False) for r in roots if r > 1]
        while lstack:
            u, is_prime = lstack.pop()
            if u <= 1:
                continue
            k = self.node_kind[u]
            if k == 1:
                if not is_prime:
                    live_lits.add(u)
            elif k == 2:
                if u in live_dec:
                    continue
                live_dec.add(u)
                for p, s in self.node_elems[u]:
                    if s == 0:
                        continue
                    if p > 1:
                        lstack.append((p, True))
                    if s > 1:
                        lstack.append((s, False))
        ddnnf_nodes = len(live_dec) + len(live_lits)
        return decomp, decomp + len(sub_lits), elems_cnt, ddnnf_nodes

    def model_count(self, root_node: int) -> int:
        if root_node == 0:
            return 0
        if root_node == 1:
            return 1 << self.n_vars
        memo_own: Dict[int, int] = {}

        def mc_own(u: int) -> int:
            if u == 0:
                return 0
            if u == 1:
                return 1
            res = memo_own.get(u)
            if res is not None:
                return res
            k = self.node_kind[u]
            if k == 1:
                memo_own[u] = 1
                return 1
            vid = self.node_vtree[u]
            wL = self.left_vid[vid]
            wR = self.right_vid[vid]
            sL = self.vsize[wL]
            sR = self.vsize[wR]
            total = 0
            for p, s in self.node_elems[u]:
                if s == 0:
                    continue
                cp = (1 << sL) if p == 1 else (mc_own(p) << (sL - self.vsize[self.node_vtree[p]]))
                cs = (1 << sR) if s == 1 else (mc_own(s) << (sR - self.vsize[self.node_vtree[s]]))
                total += cp * cs
            memo_own[u] = total
            return total

        own = mc_own(root_node)
        return own << (self.n_vars - self.vsize[self.node_vtree[root_node]])

    def enumerate_models(self, root_node: int, var_to_bit: Dict[int, int]) -> List[int]:
        """Enumerate all satisfying bitmasks of root_node (fast when #models is small, e.g. 3-COL)."""
        if root_node == 0:
            return []
        all_vars = sorted(self.leaf_vid.keys())
        if root_node == 1:
            out = [0]
            for v in all_vars:
                b = 1 << var_to_bit[v]
                out = out + [m | b for m in out]
            return out

        def vars_in_vtree(vid: int) -> List[int]:
            vn = self.vnodes[vid]
            return vn.leaf_order()

        vtree_vars_cache: Dict[int, List[int]] = {}

        def get_vvars(vid: int) -> List[int]:
            r = vtree_vars_cache.get(vid)
            if r is None:
                r = vars_in_vtree(vid)
                vtree_vars_cache[vid] = r
            return r

        def expand(masks: List[int], missing_vars: Sequence[int]) -> List[int]:
            res = masks
            for v in missing_vars:
                b = 1 << var_to_bit[v]
                res = res + [m | b for m in res]
            return res

        memo: Dict[int, List[int]] = {}

        def enum_own(u: int) -> List[int]:
            if u == 0:
                return []
            if u == 1:
                return [0]
            if u in memo:
                return memo[u]
            k = self.node_kind[u]
            if k == 1:
                lit = self.node_lit[u]
                res = [1 << var_to_bit[lit]] if lit > 0 else [0]
                memo[u] = res
                return res
            vid = self.node_vtree[u]
            wL = self.left_vid[vid]
            wR = self.right_vid[vid]
            vL = set(get_vvars(wL))
            vR = set(get_vvars(wR))
            res: List[int] = []
            for p, s in self.node_elems[u]:
                if s == 0:
                    continue
                if p == 1:
                    pm = expand([0], sorted(vL))
                else:
                    pv = set(get_vvars(self.node_vtree[p]))
                    pm = expand(enum_own(p), sorted(vL - pv))
                if s == 1:
                    sm = expand([0], sorted(vR))
                else:
                    sv = set(get_vvars(self.node_vtree[s]))
                    sm = expand(enum_own(s), sorted(vR - sv))
                for a in pm:
                    for b in sm:
                        res.append(a | b)
            memo[u] = res
            return res

        own_vars = set(get_vvars(self.node_vtree[root_node]))
        base = enum_own(root_node)
        return expand(base, sorted(set(all_vars) - own_vars))


@dataclass
class SDDRunStats:
    sharp_sat: int
    peak_sdd: int
    peak_ddnnf: int
    peak_elems: int
    pre_root_peak_sdd: int
    pre_root_peak_ddnnf: int
    final_sdd: int
    final_ddnnf: int
    ops: int
    time_ms: float
    steps: int
    peak_step: int


def compile_cnf_sdd_spectral(
    n_vars: int, clauses: Sequence[Clause], vtree: Optional[VtreeNode] = None
) -> Tuple[SDDRunStats, VtreeNode]:
    """Bottom-up canonical SDD compilation on spectral vtree (Track 41)."""
    t0 = time.perf_counter()
    vars_list = list(range(1, n_vars + 1))
    if vtree is None:
        supports = [[abs(l) for l in cl] for cl in clauses]
        adj = build_primal_graph_from_supports(vars_list, supports)
        vtree = build_spectral_vtree(vars_list, adj)

    mgr = SDDManager(vtree)
    attached: Dict[int, List[int]] = defaultdict(list)
    for cl in clauses:
        cn = mgr.clause_to_sdd(cl)
        if cn == 0:
            ms = (time.perf_counter() - t0) * 1000.0
            return SDDRunStats(0, 0, 0, 0, 0, 0, 0, 0, mgr.apply_calls, ms, 0, 0), vtree
        if cn == 1:
            continue
        attached[mgr.node_vtree[cn]].append(cn)

    active_roots: Dict[int, int] = {}
    root_vid = mgr.root.vid
    peak_sdd = 0
    peak_ddnnf = 0
    peak_elems = 0
    pre_root_sdd = 0
    pre_root_ddnnf = 0
    step = 0
    peak_step = 0
    unsat_early = False

    def record(vid: int) -> None:
        nonlocal peak_sdd, peak_ddnnf, peak_elems, pre_root_sdd, pre_root_ddnnf, step, peak_step
        step += 1
        _, ft, fe, fdd = mgr.reachable_stats(list(active_roots.values()))
        if ft > peak_sdd:
            peak_sdd = ft
            peak_step = step
        if fdd > peak_ddnnf:
            peak_ddnnf = fdd
        if fe > peak_elems:
            peak_elems = fe
        if vid != root_vid:
            if ft > pre_root_sdd:
                pre_root_sdd = ft
            if fdd > pre_root_ddnnf:
                pre_root_ddnnf = fdd

    for vid in mgr.postorder:
        vn = mgr.vnodes[vid]
        cur = 1
        if vn.var is None:
            ln = active_roots.pop(mgr.left_vid[vid], 1)
            rn = active_roots.pop(mgr.right_vid[vid], 1)
            if ln != 1 and rn != 1:
                cur = mgr.and_(ln, rn)
                active_roots[vid] = cur
                record(vid)
            else:
                cur = ln if rn == 1 else rn
                if cur != 1:
                    active_roots[vid] = cur
        for cn in attached.get(vid, ()):
            cur = mgr.and_(cur, cn)
            active_roots[vid] = cur
            record(vid)
            if cur == 0:
                unsat_early = True
                break
        if unsat_early:
            break

    final_node = 0 if unsat_early else active_roots.get(root_vid, 1)
    _, ft, _, fdd = mgr.reachable_stats([final_node])
    mc = mgr.model_count(final_node)
    ms = (time.perf_counter() - t0) * 1000.0
    return SDDRunStats(
        sharp_sat=mc,
        peak_sdd=peak_sdd,
        peak_ddnnf=peak_ddnnf,
        peak_elems=peak_elems,
        pre_root_peak_sdd=pre_root_sdd,
        pre_root_peak_ddnnf=pre_root_ddnnf,
        final_sdd=ft,
        final_ddnnf=fdd,
        ops=mgr.apply_calls,
        time_ms=ms,
        steps=step,
        peak_step=peak_step,
    ), vtree


# ============================================================================
# 2. ENGINE 2 (TRACK 37): ZX-PEEL (F_2-GAUSS CLIFFORD LAYER) & MAGIC-ZH-CAT
# ============================================================================

class AffineSpace:
    """Strict RREF linear system over F_2 using Python integer bitmasks."""
    __slots__ = ("rows", "piv_mask", "inconsistent", "ops")

    def __init__(self) -> None:
        self.rows: Dict[int, Tuple[int, int]] = {}
        self.piv_mask: int = 0
        self.inconsistent: bool = False
        self.ops: int = 0

    def copy(self) -> "AffineSpace":
        cp = AffineSpace()
        cp.rows = dict(self.rows)
        cp.piv_mask = self.piv_mask
        cp.inconsistent = self.inconsistent
        cp.ops = 0
        return cp

    def add_eq(self, mask: int, rhs: int) -> int:
        if self.inconsistent:
            return -1
        common = mask & self.piv_mask
        while common:
            lb = common & -common
            p = lb.bit_length() - 1
            rmask, rrhs = self.rows[p]
            mask ^= rmask
            rhs ^= rrhs
            common ^= lb
            self.ops += 1
        if mask == 0:
            if rhs:
                self.inconsistent = True
                return -1
            return 0
        lb = mask & -mask
        p = lb.bit_length() - 1
        for q, (qmask, qrhs) in list(self.rows.items()):
            if qmask & lb:
                self.rows[q] = (qmask ^ mask, qrhs ^ rhs)
                self.ops += 1
        self.rows[p] = (mask, rhs)
        self.piv_mask |= lb
        self.ops += 1
        return 1

    def rank(self) -> int:
        return len(self.rows)


def cnf_to_fclauses(clauses: Sequence[Clause]) -> List[FClause]:
    out: Set[FClause] = set()
    for c in clauses:
        d: Dict[int, int] = {}
        taut = False
        for lit in c:
            v = abs(lit) - 1
            trig = 0 if lit > 0 else 1
            if v in d:
                if d[v] != trig:
                    taut = True
                    break
            else:
                d[v] = trig
        if not taut:
            out.add(tuple(sorted(d.items())))
    return sorted(out)


def exact_count_affine_plus_clauses(
    n_vars: int, aff_eqs: Sequence[Tuple[int, int]], extra_clauses: Sequence[Clause]
) -> int:
    """Exact #SAT for (affine F_2 system) AND (extra CNF clauses) via free-space enumeration."""
    E = AffineSpace()
    for m, r in aff_eqs:
        E.add_eq(m, r)
    if E.inconsistent:
        return 0
    free_vars = [v for v in range(n_vars) if not ((E.piv_mask >> v) & 1)]
    piv_list = [(p, m ^ (1 << p), r) for p, (m, r) in E.rows.items()]
    fcls = cnf_to_fclauses(extra_clauses)
    cnt = 0
    k = len(free_vars)
    for mask in range(1 << k):
        x = 0
        for i, fv in enumerate(free_vars):
            if (mask >> i) & 1:
                x |= 1 << fv
        for p, nonpiv_m, r in piv_list:
            bit = (((x & nonpiv_m).bit_count()) & 1) ^ r
            if bit:
                x |= 1 << p
        ok = True
        for fc in fcls:
            if all(((x >> v) & 1) == t for v, t in fc):
                ok = False
                break
        if ok:
            cnt += 1
    return cnt


def clifford_reduce(
    active_vars: Set[int], E: AffineSpace, clauses: List[FClause]
) -> Optional[Tuple[Set[int], AffineSpace, List[FClause], int, int, int]]:
    """
    Sound Clifford + F_2-Gauss fixed-point reduction + ZX_clifford_pivot (Track 37).
    Returns (new_av, new_E, new_clauses, scalar_mult, ops, total_extracted_rank) or None if UNSAT.
    """
    if E.inconsistent:
        return None
    av = set(active_vars)
    cur: List[FClause] = list(clauses)
    scalar = 1
    ops = 0

    while True:
        if E.inconsistent:
            return None
        changed = False
        ops += len(cur) + len(E.rows) + 1

        # Step A: Fixed vars & 2-var equivalences
        fixed_map: Dict[int, int] = {}
        eq2_map: Dict[int, Tuple[int, int]] = {}
        for p, (m, r) in E.rows.items():
            bc = m.bit_count()
            if bc == 1:
                fixed_map[p] = r
            elif bc == 2:
                other = (m ^ (1 << p)).bit_length() - 1
                eq2_map[p] = (other, r)

        if fixed_map or eq2_map:
            new_cur_set: Set[FClause] = set()
            for fc in cur:
                d: Dict[int, int] = {}
                sat = False
                for v, t in fc:
                    if v in fixed_map:
                        if fixed_map[v] != t:
                            sat = True
                            break
                        changed = True
                        continue
                    if v in eq2_map:
                        u, flip = eq2_map[v]
                        t_new = t ^ flip
                        changed = True
                        v_eff = u
                    else:
                        v_eff = v
                        t_new = t
                    if v_eff in d:
                        if d[v_eff] != t_new:
                            sat = True
                            break
                        changed = True
                    else:
                        d[v_eff] = t_new
                if sat:
                    changed = True
                    continue
                if not d:
                    return None
                if len(d) == 1:
                    (v0, t0), = d.items()
                    if E.add_eq(1 << v0, 1 - t0) == -1:
                        return None
                    changed = True
                    continue
                new_cur_set.add(tuple(sorted(d.items())))
            cur = list(new_cur_set)
            if changed:
                continue

        # Step B: Exact F_2-Gauss clause-vs-E consistency & codim-1 absorption
        if E.rows and cur:
            new_cur_set2: Set[FClause] = set()
            for fc in cur:
                red_eqs: List[Tuple[int, int, Tuple[int, int]]] = []
                for v, t in fc:
                    if v in E.rows:
                        rm, rr = E.rows[v]
                        m_free = rm ^ (1 << v)
                        r_free = rr ^ t
                    else:
                        m_free = 1 << v
                        r_free = t
                    red_eqs.append((m_free, r_free, (v, t)))
                basis: List[Tuple[int, int, int]] = []
                kept_lits: List[Tuple[int, int]] = []
                inconsistent_c = False
                for m_f, r_f, orig_lit in red_eqs:
                    m, r = m_f, r_f
                    for pb, bm, br in basis:
                        if m & pb:
                            m ^= bm
                            r ^= br
                    if m == 0:
                        if r == 1:
                            inconsistent_c = True
                            break
                        continue
                    pb = m & -m
                    basis.append((pb, m, r))
                    kept_lits.append(orig_lit)
                if inconsistent_c:
                    changed = True
                    continue
                rk = len(basis)
                if rk == 0:
                    return None
                if rk == 1:
                    _, m_only, r_only = basis[0]
                    if E.add_eq(m_only, 1 ^ r_only) == -1:
                        return None
                    changed = True
                    continue
                if rk < len(fc):
                    changed = True
                    new_cur_set2.add(tuple(sorted(kept_lits)))
                else:
                    new_cur_set2.add(fc)
            cur = list(new_cur_set2)
            if changed:
                continue

        # Step C: ZF_hbox2 & O_ortho on binary clauses
        bin_map: Dict[Tuple[int, int], Set[Tuple[int, int]]] = defaultdict(set)
        for fc in cur:
            if len(fc) == 2:
                (u, tu), (v, tv) = fc
                bin_map[(u, v)].add((tu, tv))
        for (u, v), forb in bin_map.items():
            if len(forb) < 2:
                continue
            if (0, 0) in forb and (0, 1) in forb:
                if E.add_eq(1 << u, 1) == -1:
                    return None
                changed = True
                break
            if (1, 0) in forb and (1, 1) in forb:
                if E.add_eq(1 << u, 0) == -1:
                    return None
                changed = True
                break
            if (0, 0) in forb and (1, 0) in forb:
                if E.add_eq(1 << v, 1) == -1:
                    return None
                changed = True
                break
            if (0, 1) in forb and (1, 1) in forb:
                if E.add_eq(1 << v, 0) == -1:
                    return None
                changed = True
                break
            if (0, 1) in forb and (1, 0) in forb:
                if E.add_eq((1 << u) | (1 << v), 0) == -1:
                    return None
                changed = True
                break
            if (0, 0) in forb and (1, 1) in forb:
                if E.add_eq((1 << u) | (1 << v), 1) == -1:
                    return None
                changed = True
                break
        if changed:
            continue

        # Step D: ZH_extract_XOR3 (4 3-clauses of same parity -> affine 3-XOR)
        tri_by_vars: Dict[Tuple[int, int, int], List[FClause]] = defaultdict(list)
        for fc in cur:
            if len(fc) == 3:
                tri_by_vars[(fc[0][0], fc[1][0], fc[2][0])].append(fc)
        for (u, v, w), boxes in tri_by_vars.items():
            if len(boxes) >= 4:
                p0 = [b for b in boxes if ((b[0][1] ^ b[1][1] ^ b[2][1]) == 0)]
                p1 = [b for b in boxes if ((b[0][1] ^ b[1][1] ^ b[2][1]) == 1)]
                if len(p0) == 4:
                    if E.add_eq((1 << u) | (1 << v) | (1 << w), 1) == -1:
                        return None
                    drop = set(p0)
                    cur = [c for c in cur if c not in drop]
                    changed = True
                    break
                if len(p1) == 4:
                    if E.add_eq((1 << u) | (1 << v) | (1 << w), 0) == -1:
                        return None
                    drop = set(p1)
                    cur = [c for c in cur if c not in drop]
                    changed = True
                    break
        if changed:
            continue

        # Step E: O_ortho on 3-clauses
        ortho_idx: Dict[Tuple[Tuple[int, int], Tuple[int, int], int], List[FClause]] = defaultdict(list)
        for fc in cur:
            if len(fc) == 3:
                ortho_idx[(fc[1], fc[2], fc[0][0])].append(fc)
                ortho_idx[(fc[0], fc[2], fc[1][0])].append(fc)
                ortho_idx[(fc[0], fc[1], fc[2][0])].append(fc)
        for (a, b, _), pair in ortho_idx.items():
            if len(pair) == 2:
                drop = set(pair)
                cur = [c for c in cur if c not in drop]
                cur.append((a, b) if a < b else (b, a))
                changed = True
                break
        if changed:
            continue

        # Step F: Subsumption
        bin_set = {fc for fc in cur if len(fc) == 2}
        if bin_set:
            new_cur = []
            subsumed = False
            for fc in cur:
                if len(fc) == 3:
                    if (fc[0], fc[1]) in bin_set or (fc[0], fc[2]) in bin_set or (fc[1], fc[2]) in bin_set:
                        subsumed = True
                        continue
                new_cur.append(fc)
            if subsumed:
                cur = new_cur
                changed = True
                continue

        if not changed:
            break

    # Step G: ZX_clifford_pivot — marginalize pure-Clifford variables
    extracted_rank = E.rank()
    clause_vars: Set[int] = set()
    for fc in cur:
        for v, _ in fc:
            clause_vars.add(v)
    pure_vars = av - clause_vars
    if pure_vars:
        pure_mask = 0
        for v in pure_vars:
            pure_mask |= 1 << v
        eqs_all = list(E.rows.values())
        pure_pivs: Dict[int, Tuple[int, int]] = {}
        proj_eqs: List[Tuple[int, int]] = []
        for m, r in eqs_all:
            for pp, (pm, pr) in pure_pivs.items():
                if (m >> pp) & 1:
                    m ^= pm
                    r ^= pr
                    ops += 1
            mp = m & pure_mask
            if mp:
                p = (mp & -mp).bit_length() - 1
                pure_pivs[p] = (m, r)
            else:
                if m == 0:
                    if r:
                        return None
                else:
                    proj_eqs.append((m, r))
        r_pure = len(pure_pivs)
        scalar <<= (len(pure_vars) - r_pure)
        E_new = AffineSpace()
        for m, r in proj_eqs:
            if E_new.add_eq(m, r) == -1:
                return None
        E = E_new
        av = clause_vars

    ops += E.ops
    return av, E, cur, scalar, ops, extracted_rank


def split_clifford_components(
    av: Set[int], E: AffineSpace, clauses: List[FClause]
) -> List[Tuple[Set[int], AffineSpace, List[FClause]]]:
    if not av:
        return []
    adj: Dict[int, List[int]] = {v: [] for v in av}
    for fc in clauses:
        vs = [v for v, _ in fc]
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                adj[vs[i]].append(vs[j])
                adj[vs[j]].append(vs[i])
    for m, _ in E.rows.values():
        vs = []
        tmp = m
        while tmp:
            lb = tmp & -tmp
            vs.append(lb.bit_length() - 1)
            tmp ^= lb
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                adj[vs[i]].append(vs[j])
                adj[vs[j]].append(vs[i])
    seen: Set[int] = set()
    comps: List[Set[int]] = []
    for v in av:
        if v not in seen:
            comp = {v}
            stack = [v]
            seen.add(v)
            while stack:
                u = stack.pop()
                for w in adj[u]:
                    if w not in seen:
                        seen.add(w)
                        comp.add(w)
                        stack.append(w)
            comps.append(comp)
    if len(comps) <= 1:
        return [(av, E, clauses)]
    v2c = {}
    for ci, comp in enumerate(comps):
        for v in comp:
            v2c[v] = ci
    comp_cls: List[List[FClause]] = [[] for _ in comps]
    for fc in clauses:
        comp_cls[v2c[fc[0][0]]].append(fc)
    comp_E: List[AffineSpace] = [AffineSpace() for _ in comps]
    for m, r in E.rows.values():
        v0 = (m & -m).bit_length() - 1
        comp_E[v2c[v0]].add_eq(m, r)
    order = sorted(range(len(comps)), key=lambda i: len(comps[i]))
    return [(comps[i], comp_E[i], comp_cls[i]) for i in order]


def _extract_affine_eqs(k: int, truth_mask: int) -> Tuple[AffEq, ...]:
    pts = [x for x in range(1 << k) if (truth_mask >> x) & 1]
    base = pts[0]
    basis: List[int] = []
    for p in pts[1:]:
        v = p ^ base
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
    orth: List[int] = []
    for a in range(1, 1 << k):
        if all(((a & b).bit_count() & 1) == 0 for b in basis):
            v = a
            for ob in orth:
                v = min(v, v ^ ob)
            if v:
                orth.append(v)
    piv_rows: Dict[int, Tuple[int, int]] = {}
    for a in orth:
        rhs = (a & base).bit_count() & 1
        m = a
        for p, (pm, pr) in list(piv_rows.items()):
            if (m >> p) & 1:
                m ^= pm
                rhs ^= pr
        if m == 0:
            continue
        p = (m & -m).bit_length() - 1
        for q, (qm, qr) in list(piv_rows.items()):
            if (qm >> p) & 1:
                piv_rows[q] = (qm ^ m, qr ^ rhs)
        piv_rows[p] = (m, rhs)
    return tuple(sorted(piv_rows.values()))


def branching_root(codims: Sequence[int]) -> float:
    if len(codims) <= 1:
        return 1.0
    if any(d <= 0 for d in codims):
        return float("inf")
    lo, hi = 1.0, float(len(codims))
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if sum(mid ** (-d) for d in codims) > 1.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def generate_all_affine_subspaces(k: int) -> Dict[int, int]:
    subs: Dict[int, int] = {1 << x: 0 for x in range(1 << k)}
    by_dim: Dict[int, List[int]] = {0: [1 << x for x in range(1 << k)]}
    for d in range(1, k + 1):
        cur: Set[int] = set()
        for m in by_dim[d - 1]:
            b = (m & -m).bit_length() - 1
            for y in range(1 << k):
                if not ((m >> y) & 1):
                    shift = b ^ y
                    m2 = 0
                    tmp = m
                    while tmp:
                        lb = tmp & -tmp
                        idx = lb.bit_length() - 1
                        m2 |= 1 << (idx ^ shift)
                        tmp ^= lb
                    comb = m | m2
                    if comb not in subs:
                        subs[comb] = d
                        cur.add(comb)
        by_dim[d] = list(cur)
    return subs


class AffineOracle:
    """Exact affine stabilizer oracle for k=3,4 (Track 37 Magic-ZH-Cat XOR-Contract & Signed)."""

    def __init__(self) -> None:
        self.subs3 = generate_all_affine_subspaces(3)
        self.eqs3: Dict[int, Tuple[AffEq, ...]] = {m: _extract_affine_eqs(3, m) for m in self.subs3}
        self.masks3 = sorted(self.subs3.keys(), key=lambda m: self.subs3[m])
        self.pos3_cache: Dict[int, List[AffTerm]] = {}
        self._precompute_k3()

        self.subs4 = generate_all_affine_subspaces(4)
        self.eqs4: Dict[int, Tuple[AffEq, ...]] = {m: _extract_affine_eqs(4, m) for m in self.subs4}
        self.masks4 = sorted(self.subs4.keys(), key=lambda m: self.subs4[m])
        self.pair4_pos: Dict[int, Tuple[float, int, int]] = {}
        self._precompute_k4_pos()
        self.pos4_cache: Dict[int, List[AffTerm]] = {}

    def _to_terms(self, k: int, raw: Sequence[Tuple[int, int]]) -> List[AffTerm]:
        subs = self.subs3 if k == 3 else self.subs4
        eqs_map = self.eqs3 if k == 3 else self.eqs4
        out = [(coeff, eqs_map[m], k - subs[m]) for coeff, m in raw]
        out.sort(key=lambda t: (-t[2], -t[0]))
        return out

    def _precompute_k3(self) -> None:
        full3 = (1 << 8) - 1
        pair_pos: Dict[int, Tuple[float, int, int]] = {}
        for i, m1 in enumerate(self.masks3):
            c1 = 3 - self.subs3[m1]
            for j in range(i, len(self.masks3)):
                m2 = self.masks3[j]
                if (m1 & m2) == 0:
                    s = m1 | m2
                    br = branching_root((c1, 3 - self.subs3[m2]))
                    if s not in pair_pos or br < pair_pos[s][0]:
                        pair_pos[s] = (br, m1, m2)
        for fm in range(256):
            if fm == 0:
                self.pos3_cache[0] = []
                continue
            if fm in self.subs3:
                self.pos3_cache[fm] = self._to_terms(3, [(1, fm)])
                continue
            if fm in pair_pos:
                _, m1, m2 = pair_pos[fm]
                self.pos3_cache[fm] = self._to_terms(3, [(1, m1), (1, m2)])
            else:
                best_br = float("inf")
                best_tri = None
                for m1 in self.masks3:
                    if m1 == full3 or (fm & m1) != m1:
                        continue
                    rem = fm ^ m1
                    if rem in pair_pos:
                        _, m2, m3 = pair_pos[rem]
                        br = branching_root((3 - self.subs3[m1], 3 - self.subs3[m2], 3 - self.subs3[m3]))
                        if br < best_br:
                            best_br = br
                            best_tri = (m1, m2, m3)
                assert best_tri is not None
                self.pos3_cache[fm] = self._to_terms(3, [(1, m) for m in best_tri])

    def _precompute_k4_pos(self) -> None:
        full4 = (1 << 16) - 1
        for i, m1 in enumerate(self.masks4):
            if m1 == full4:
                continue
            c1 = 4 - self.subs4[m1]
            for j in range(i, len(self.masks4)):
                m2 = self.masks4[j]
                if m2 == full4 or (m1 & m2) != 0:
                    continue
                s = m1 | m2
                br = branching_root((c1, 4 - self.subs4[m2]))
                if s not in self.pair4_pos or br < self.pair4_pos[s][0]:
                    self.pair4_pos[s] = (br, m1, m2)

    def _fast_pos4_sub(self, fm: int) -> Optional[List[int]]:
        if fm == 0:
            return []
        if fm in self.subs4:
            return [fm]
        if fm in self.pair4_pos:
            _, m1, m2 = self.pair4_pos[fm]
            return [m1, m2]
        return None

    def pos_disjoint_decomp(self, k: int, F_mask: int) -> List[AffTerm]:
        if k == 3:
            return self.pos3_cache[F_mask]
        if F_mask in self.pos4_cache:
            return self.pos4_cache[F_mask]
        if F_mask == 0:
            self.pos4_cache[0] = []
            return []
        full4 = (1 << 16) - 1
        if F_mask in self.subs4 and F_mask != full4:
            res = self._to_terms(4, [(1, F_mask)])
            self.pos4_cache[F_mask] = res
            return res
        if F_mask in self.pair4_pos:
            _, m1, m2 = self.pair4_pos[F_mask]
            res = self._to_terms(4, [(1, m1), (1, m2)])
            self.pos4_cache[F_mask] = res
            return res
        best_br = float("inf")
        best_terms: Optional[List[AffTerm]] = None
        for m1 in self.masks4:
            if m1 == full4 or (F_mask & m1) != m1:
                continue
            hit = self.pair4_pos.get(F_mask ^ m1)
            if hit is not None:
                _, m2, m3 = hit
                br = branching_root((4 - self.subs4[m1], 4 - self.subs4[m2], 4 - self.subs4[m3]))
                if br < best_br:
                    best_br = br
                    best_terms = self._to_terms(4, [(1, m1), (1, m2), (1, m3)])
        if best_terms is not None:
            self.pos4_cache[F_mask] = best_terms
            return best_terms
        for sm in (1, 2, 4, 8, 3, 5, 6, 9, 10, 12):
            f0 = 0
            f1 = 0
            for x in range(16):
                if (F_mask >> x) & 1:
                    if ((x & sm).bit_count() & 1) == 0:
                        f0 |= 1 << x
                    else:
                        f1 |= 1 << x
            p0 = self._fast_pos4_sub(f0)
            p1 = self._fast_pos4_sub(f1)
            if p0 is not None and p1 is not None:
                comb = p0 + p1
                br = branching_root([4 - self.subs4[m] for m in comb])
                if br < best_br:
                    best_br = br
                    best_terms = self._to_terms(4, [(1, m) for m in comb])
        if best_terms is None:
            rem = F_mask
            chosen = []
            while rem:
                for m in reversed(self.masks4):
                    if m != full4 and (rem & m) == m:
                        chosen.append(m)
                        rem ^= m
                        break
            best_terms = self._to_terms(4, [(1, m) for m in chosen])
        self.pos4_cache[F_mask] = best_terms
        return best_terms


@dataclass
class MagicZHStats:
    sharp_sat: int
    nodes: int
    leaves: int
    peak_depth: int
    ops: int
    sum_pos: int
    sum_neg: int
    kappa: float
    time_ms: float
    capped: bool = False


def solve_magic_zh_2term(
    n_vars: int, clauses: Sequence[Clause], max_nodes: int = 80000
) -> MagicZHStats:
    """Track 37 baseline Magic-ZH (2-term: f_c = 1 - 1[neg(c)]), exposes sign problem."""
    t0 = time.perf_counter()
    init_fcls = cnf_to_fclauses(clauses)
    nodes = 0
    leaves = 0
    peak_depth = 0
    total_ops = 0
    capped = False

    def rec(av: Set[int], E: AffineSpace, cur: List[FClause], depth: int) -> Tuple[int, int, int]:
        nonlocal nodes, leaves, peak_depth, total_ops, capped
        nodes += 1
        if depth > peak_depth:
            peak_depth = depth
        if nodes > max_nodes:
            capped = True
            return 0, 0, 0
        red = clifford_reduce(av, E, cur)
        if red is None:
            leaves += 1
            return 0, 0, 0
        av, E, cur, mult, ops, _ = red
        total_ops += ops
        if not cur:
            val = mult << (len(av) - E.rank())
            leaves += 1
            return val, val, 0
        comps = split_clifford_components(av, E, cur)
        if len(comps) > 1:
            tv, tp, tn = mult, mult, 0
            for c_av, c_E, c_cls in comps:
                v, p, n_m = rec(c_av, c_E, c_cls, depth + 1)
                if capped:
                    return 0, 0, 0
                tp, tn = tp * p + tn * n_m, tp * n_m + tn * p
                tv *= v
                if tv == 0 and tp == 0 and tn == 0:
                    return 0, 0, 0
            return tv, tp, tn
        vdeg: Dict[int, int] = defaultdict(int)
        for fc in cur:
            for v, _ in fc:
                vdeg[v] += 1
        bi = min(range(len(cur)), key=lambda i: (len(cur[i]), -sum(vdeg[v] for v, _ in cur[i]), cur[i]))
        chosen = cur[bi]
        rest = cur[:bi] + cur[bi + 1 :]
        v1, p1, n1 = rec(av, E.copy(), rest, depth + 1)
        if capped:
            return 0, 0, 0
        E2 = E.copy()
        ok = True
        for v, t in chosen:
            if E2.add_eq(1 << v, t) == -1:
                ok = False
                break
        if not ok:
            leaves += 1
            v2, p2, n2 = 0, 0, 0
        else:
            v2, p2, n2 = rec(av, E2, rest, depth + 1)
            if capped:
                return 0, 0, 0
        return mult * (v1 - v2), mult * (p1 + n2), mult * (n1 + p2)

    ans, sp, sn = rec(set(range(n_vars)), AffineSpace(), init_fcls, 1)
    ms = (time.perf_counter() - t0) * 1000.0
    z_abs = sp + sn
    kappa = z_abs / max(1, abs(ans)) if not capped else float("inf")
    return MagicZHStats(ans, nodes, leaves, peak_depth, total_ops, sp, sn, kappa, ms, capped)


def solve_magic_zh_cat(
    n_vars: int, clauses: Sequence[Clause], oracle: AffineOracle, max_nodes: int = 120000
) -> MagicZHStats:
    """Track 37 strongest engine: Magic-ZH-Cat (XOR-Contract) with zero sign cancellation."""
    t0 = time.perf_counter()
    init_fcls = cnf_to_fclauses(clauses)
    nodes = 0
    leaves = 0
    peak_depth = 0
    total_ops = 0
    capped = False

    def find_best_cluster(cur: List[FClause]) -> Tuple[List[FClause], List[Tuple[int, List[Tuple[int, int]], int]]]:
        v2cls: Dict[int, List[int]] = defaultdict(list)
        for idx, fc in enumerate(cur):
            for v, _ in fc:
                v2cls[v].append(idx)

        cand_clusters: Dict[Tuple[int, ...], List[int]] = {}
        tri_map: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
        for idx, fc in enumerate(cur):
            if len(fc) == 3:
                tri_map[(fc[0][0], fc[1][0], fc[2][0])].append(idx)
        bin_indices = [idx for idx, fc in enumerate(cur) if len(fc) == 2]
        for tri, idxs in tri_map.items():
            ts = set(tri)
            ext = list(idxs)
            for bi in bin_indices:
                if cur[bi][0][0] in ts and cur[bi][1][0] in ts:
                    ext.append(bi)
            if len(ext) >= 2:
                cand_clusters[tri] = ext

        if bin_indices:
            bin_adj: Dict[int, Set[int]] = defaultdict(set)
            for bi in bin_indices:
                u, v = cur[bi][0][0], cur[bi][1][0]
                bin_adj[u].add(v)
                bin_adj[v].add(u)
            for u, nbrs in bin_adj.items():
                nl = sorted(w for w in nbrs if w > u)
                for i in range(len(nl)):
                    v = nl[i]
                    for j in range(i + 1, len(nl)):
                        w = nl[j]
                        if w in bin_adj[v]:
                            tri = (u, v, w)
                            if tri not in cand_clusters:
                                ts = {u, v, w}
                                ext = [
                                    ci for ci in (set(v2cls[u]) | set(v2cls[v]) | set(v2cls[w]))
                                    if all(x in ts for x, _ in cur[ci])
                                ]
                                if len(ext) >= 2:
                                    cand_clusters[tri] = ext

        pair_counts: Dict[Tuple[int, int, int, int], int] = defaultdict(int)
        top_vars = sorted(v2cls.keys(), key=lambda v: -len(v2cls[v]))[:12]
        for v in top_vars:
            inc = v2cls[v]
            lim = min(len(inc), 14)
            for i in range(lim):
                s1 = {x for x, _ in cur[inc[i]]}
                for j in range(i + 1, lim):
                    u_set = s1 | {x for x, _ in cur[inc[j]]}
                    if len(u_set) == 4:
                        pair_counts[tuple(sorted(u_set))] += 1
                    elif len(u_set) == 3:
                        tri = tuple(sorted(u_set))
                        if tri not in cand_clusters:
                            ext = [
                                ci for ci in (set(v2cls[tri[0]]) | set(v2cls[tri[1]]) | set(v2cls[tri[2]]))
                                if all(x in u_set for x, _ in cur[ci])
                            ]
                            if len(ext) >= 2:
                                cand_clusters[tri] = ext
        for v4, _ in sorted(pair_counts.items(), key=lambda kv: -kv[1])[:16]:
            s4 = set(v4)
            cands_ci: Set[int] = set()
            for x in v4:
                cands_ci.update(v2cls[x])
            ext = [ci for ci in cands_ci if all(x in s4 for x, _ in cur[ci])]
            if len(ext) >= 2:
                cand_clusters[v4] = ext

        best_score = float("inf")
        best_res: Optional[Tuple[List[FClause], List[Tuple[int, List[Tuple[int, int]], int]]]] = None
        for v_tup, c_idxs in cand_clusters.items():
            k = len(v_tup)
            v_pos = {v: i for i, v in enumerate(v_tup)}
            cl_list = [cur[ci] for ci in c_idxs]
            F_mask = 0
            for x in range(1 << k):
                ok = True
                for fc in cl_list:
                    if all(((x >> v_pos[v]) & 1) == t for v, t in fc):
                        ok = False
                        break
                if ok:
                    F_mask |= 1 << x
            if F_mask == 0:
                return cl_list, []
            terms = oracle.pos_disjoint_decomp(k, F_mask)
            g_terms: List[Tuple[int, List[Tuple[int, int]], int]] = []
            for coeff, eqs, codim in terms:
                g_eqs: List[Tuple[int, int]] = []
                for lm, rhs in eqs:
                    gm = 0
                    for bit_i in range(k):
                        if (lm >> bit_i) & 1:
                            gm |= 1 << v_tup[bit_i]
                    g_eqs.append((gm, rhs))
                g_terms.append((coeff, g_eqs, codim))
            chi = len(g_terms)
            if chi <= 1:
                return cl_list, g_terms
            br = branching_root([t[2] for t in g_terms])
            sc = br - 0.005 * len(cl_list) - 0.001 * sum(len(v2cls[v]) for v in v_tup)
            if sc < best_score:
                best_score = sc
                best_res = (cl_list, g_terms)

        if best_res is not None:
            return best_res

        vdeg = {v: len(lst) for v, lst in v2cls.items()}
        bi = min(range(len(cur)), key=lambda i: (len(cur[i]), -sum(vdeg[v] for v, _ in cur[i]), cur[i]))
        fc = cur[bi]
        lits_ord = sorted(fc, key=lambda vt: -vdeg[vt[0]])
        g_terms = []
        prefix: List[Tuple[int, int]] = []
        for v, t in lits_ord:
            g_terms.append((+1, prefix + [(1 << v, 1 - t)], len(prefix) + 1))
            prefix = prefix + [(1 << v, t)]
        return [fc], g_terms

    def rec(av: Set[int], E: AffineSpace, cur: List[FClause], depth: int) -> int:
        nonlocal nodes, leaves, peak_depth, total_ops, capped
        nodes += 1
        if depth > peak_depth:
            peak_depth = depth
        if nodes > max_nodes:
            capped = True
            return 0
        red = clifford_reduce(av, E, cur)
        if red is None:
            leaves += 1
            return 0
        av, E, cur, mult, ops, _ = red
        total_ops += ops
        if not cur:
            leaves += 1
            return mult << (len(av) - E.rank())
        comps = split_clifford_components(av, E, cur)
        if len(comps) > 1:
            prod = mult
            for c_av, c_E, c_cls in comps:
                sub = rec(c_av, c_E, c_cls, depth + 1)
                if capped or sub == 0:
                    return 0
                prod *= sub
            return prod

        cl_rem, g_terms = find_best_cluster(cur)
        total_ops += len(cur) * 2
        if not g_terms:
            leaves += 1
            return 0
        rem_set = set(cl_rem)
        rest = [c for c in cur if c not in rem_set]
        tot = 0
        for _, g_eqs, _ in g_terms:
            Ec = E.copy()
            ok = True
            for gm, rhs in g_eqs:
                if Ec.add_eq(gm, rhs) == -1:
                    ok = False
                    break
            if not ok:
                leaves += 1
                continue
            tot += rec(av, Ec, rest, depth + 1)
            if capped:
                return 0
        return mult * tot

    ans = rec(set(range(n_vars)), AffineSpace(), init_fcls, 1)
    ms = (time.perf_counter() - t0) * 1000.0
    return MagicZHStats(ans, nodes, leaves, peak_depth, total_ops, ans, 0, 1.0 if ans > 0 else 0.0, ms, capped)


# ============================================================================
# 3. ENGINE 3 (TRACK 55): EXACT SWAP = I - 2*singlet FACTORS & K_4 / K_6
# ============================================================================

COL_BASIS_1BIT = [
    {(0, 0): 1},
    {(1, 1): 1},
    {(0, 1): 1, (1, 0): 1},
    {(0, 1): 1, (1, 0): -1},
]

ROW_BASIS_1BIT = [
    {(0, 0): 1, (1, 1): 1},
    {(0, 0): 1, (1, 1): -1},
    {(0, 1): 1, (1, 0): 1},
    {(0, 1): 1, (1, 0): -1},
]


def binomial_F(lam: int, k: int) -> int:
    return sum(math.comb(lam, q) * (3 ** q) for q in range(k + 1))


def build_col_factors_Oj(lam: int, j: int) -> Tuple[int, List[Tuple[int, Dict[Tuple[int, int], int]]]]:
    denom = 1 << lam
    terms: List[Tuple[int, Dict[Tuple[int, int], int]]] = []
    for mu in itertools.product((0, 1, 2, 3), repeat=lam):
        r = mu.count(3)
        if r < j:
            continue
        t2 = mu.count(2)
        w = ((-2) ** j) * math.comb(r, j) * (1 << (lam - r - t2))
        vec: Dict[Tuple[int, int], int] = {(0, 0): 1}
        for b_idx in mu:
            bvec = COL_BASIS_1BIT[b_idx]
            nxt: Dict[Tuple[int, int], int] = {}
            for (a0, b0), v0 in vec.items():
                for (a1, b1), v1 in bvec.items():
                    nxt[((a0 << 1) | a1, (b0 << 1) | b1)] = v0 * v1
            vec = nxt
        terms.append((w, vec))
    return denom, terms


def build_row_factors_Oj(lam: int, j: int) -> Tuple[int, List[Tuple[int, Dict[Tuple[int, int], int]]]]:
    denom = 1 << j
    terms: List[Tuple[int, Dict[Tuple[int, int], int]]] = []
    for nu in itertools.product((0, 1, 2, 3), repeat=lam):
        q = sum(1 for x in nu if x != 0)
        if q > j:
            continue
        n3 = nu.count(3)
        sign = -1 if ((n3 + j - q) & 1) else 1
        w = sign * math.comb(lam - q, j - q)
        vec: Dict[Tuple[int, int], int] = {(0, 0): 1}
        for b_idx in nu:
            bvec = ROW_BASIS_1BIT[b_idx]
            nxt: Dict[Tuple[int, int], int] = {}
            for (a0, c0), v0 in vec.items():
                for (a1, c1), v1 in bvec.items():
                    nxt[((a0 << 1) | a1, (c0 << 1) | c1)] = v0 * v1
            vec = nxt
        terms.append((w, vec))
    return denom, terms


class SwapFactorCache:
    """Precomputed exact integer Bell & singlet-triplet factors for lambda = 1..4."""

    def __init__(self, max_lam: int = 4) -> None:
        self.col: Dict[Tuple[int, int], Tuple[int, List[Tuple[int, Dict[Tuple[int, int], int]]]]] = {}
        self.row: Dict[Tuple[int, int], Tuple[int, List[Tuple[int, Dict[Tuple[int, int], int]]]]] = {}
        for lam in range(1, max_lam + 1):
            for j in range(lam + 1):
                self.col[(lam, j)] = build_col_factors_Oj(lam, j)
                self.row[(lam, j)] = build_row_factors_Oj(lam, j)


# ============================================================================
# 4. COCKTAIL STAGE 1: ZX-PEEL FREE-VARIABLE PROJECTION
# ============================================================================

@dataclass
class PeelComponent:
    free_vars: List[int]                 # original 0-indexed free variable ids
    aff_clauses: List[AffClause]         # clauses expressed strictly over 0..k_free-1
    orig_rank_E: int                     # rank of E_core in this component
    orig_core_vars: int                  # |av| in this component


@dataclass
class PeelResult:
    unsat: bool
    scalar: int
    components: List[PeelComponent]
    total_free_vars: int
    total_core_vars: int
    total_rank_E: int
    extracted_rank_E: int
    peeled_pure_vars: int
    remaining_clauses: int
    ops: int
    time_ms: float


def zx_peel_formula(n_vars: int, clauses: Sequence[Clause]) -> PeelResult:
    """
    Stage 1 of Cocktail 3:
    1) Run full Clifford + F_2-Gauss + ZX_clifford_pivot reduction.
    2) Split into connected components.
    3) Inside each component, eliminate ALL pivot variables of E_core, rewriting
       every remaining non-Clifford clause strictly over the k_free = |av| - rank(E)
       free variables!
    """
    t0 = time.perf_counter()
    fcls = cnf_to_fclauses(clauses)
    red = clifford_reduce(set(range(n_vars)), AffineSpace(), fcls)
    if red is None:
        ms = (time.perf_counter() - t0) * 1000.0
        return PeelResult(True, 0, [], 0, 0, 0, n_vars, n_vars, 0, len(fcls), ms)

    av, E, cur, scalar, ops, ext_rank = red
    peeled_pure = n_vars - len(av)
    if not cur:
        k_free = len(av) - E.rank()
        ms = (time.perf_counter() - t0) * 1000.0
        return PeelResult(False, scalar << k_free, [], 0, len(av), E.rank(), ext_rank, peeled_pure, 0, ops, ms)

    comps_raw = split_clifford_components(av, E, cur)
    peel_comps: List[PeelComponent] = []
    tot_free = 0
    tot_core = 0
    tot_rank = 0
    tot_cls = 0

    for c_av, c_E, c_cls in comps_raw:
        if not c_cls:
            scalar <<= (len(c_av) - c_E.rank())
            continue
        free_vars = sorted(v for v in c_av if not ((c_E.piv_mask >> v) & 1))
        f_idx = {v: i for i, v in enumerate(free_vars)}
        # Map every v in c_av -> (free_mask, const_bit)
        var_expr: Dict[int, Tuple[int, int]] = {}
        for v in free_vars:
            var_expr[v] = (1 << f_idx[v], 0)
        for p, (rm, rr) in c_E.rows.items():
            nonpiv = rm ^ (1 << p)
            fm = 0
            tmp = nonpiv
            while tmp:
                lb = tmp & -tmp
                u = lb.bit_length() - 1
                fm |= 1 << f_idx[u]
                tmp ^= lb
            var_expr[p] = (fm, rr)

        # Rewrite each clause as AffClause over free vars (0..k_free-1)
        aff_cls: List[AffClause] = []
        for fc in c_cls:
            lits: List[Tuple[int, int]] = []
            taut = False
            for v, trig in fc:
                fm, cb = var_expr[v]
                # Violated iff (xor(fm) ^ cb) == trig  <=>  xor(fm) == (trig ^ cb)
                t_eff = trig ^ cb
                if fm == 0:
                    if t_eff == 1:
                        # Always satisfied literal!
                        taut = True
                        break
                    # Always false literal -> omit
                    continue
                lits.append((fm, t_eff))
            if taut:
                continue
            if not lits:
                ms = (time.perf_counter() - t0) * 1000.0
                return PeelResult(True, 0, [], 0, 0, 0, ext_rank, n_vars, 0, ops, ms)
            aff_cls.append(tuple(sorted(set(lits))))

        peel_comps.append(PeelComponent(free_vars, aff_cls, c_E.rank(), len(c_av)))
        tot_free += len(free_vars)
        tot_core += len(c_av)
        tot_rank += c_E.rank()
        tot_cls += len(aff_cls)

    ms = (time.perf_counter() - t0) * 1000.0
    return PeelResult(False, scalar, peel_comps, tot_free, tot_core, tot_rank, ext_rank, peeled_pure, tot_cls, ops, ms)


# ============================================================================
# 5. COCKTAIL A: ZX-PEEL + SDD (COMPILES AFFINE-SUBSTITUTED CORE ON k_free)
# ============================================================================

@dataclass
class CocktailSDDStats:
    sharp_sat: int
    k_free: int
    rank_E: int
    peeled_pure: int
    peak_sdd: int
    peak_ddnnf: int
    peak_elems: int
    ops: int
    peel_ms: float
    sdd_ms: float
    total_ms: float


def _compile_aff_component_sdd(comp: PeelComponent) -> Tuple[int, int, int, int, int]:
    """Compile a PeelComponent strictly over its k_free free variables via spectral SDD."""
    k = len(comp.free_vars)
    if k == 0:
        return (0 if comp.aff_clauses else 1), 0, 0, 0, 0
    vars_1idx = list(range(1, k + 1))
    # Build primal interaction graph from supports of each affine clause
    supports: List[List[int]] = []
    for acl in comp.aff_clauses:
        s_mask = 0
        for fm, _ in acl:
            s_mask |= fm
        sup = [i + 1 for i in range(k) if (s_mask >> i) & 1]
        supports.append(sup)
    adj = build_primal_graph_from_supports(vars_1idx, supports)
    vtree = build_spectral_vtree(vars_1idx, adj)
    mgr = SDDManager(vtree)

    # Memoized compilation of affine parity expressions (fm -> SDD node for xor(fm) == 1)
    xor_cache: Dict[int, int] = {}

    def get_xor_sdd(fm: int) -> int:
        hit = xor_cache.get(fm)
        if hit is not None:
            return hit
        if fm == 0:
            return 0
        lb = fm & -fm
        i = lb.bit_length() - 1
        rest = fm ^ lb
        if rest == 0:
            res = mgr.pos_lit[i + 1]
        else:
            res = mgr.xor_(mgr.pos_lit[i + 1], get_xor_sdd(rest))
        xor_cache[fm] = res
        return res

    attached: Dict[int, List[int]] = defaultdict(list)
    for acl in comp.aff_clauses:
        # Satisfied iff NOT all (xor(fm) == t_eff) <=> OR of (xor(fm) == 1 - t_eff)
        cn = 0
        for fm, t_eff in acl:
            x_node = get_xor_sdd(fm)
            lit_ok = mgr.neg(x_node) if t_eff == 1 else x_node
            cn = mgr.or_(cn, lit_ok)
        if cn == 0:
            return 0, 0, 0, 0, mgr.apply_calls
        if cn == 1:
            continue
        attached[mgr.node_vtree[cn]].append(cn)

    active_roots: Dict[int, int] = {}
    peak_sdd = 0
    peak_ddnnf = 0
    peak_elems = 0
    unsat = False

    def rec_stats() -> None:
        nonlocal peak_sdd, peak_ddnnf, peak_elems
        _, ft, fe, fdd = mgr.reachable_stats(list(active_roots.values()))
        if ft > peak_sdd:
            peak_sdd = ft
        if fdd > peak_ddnnf:
            peak_ddnnf = fdd
        if fe > peak_elems:
            peak_elems = fe

    for vid in mgr.postorder:
        vn = mgr.vnodes[vid]
        cur = 1
        if vn.var is None:
            ln = active_roots.pop(mgr.left_vid[vid], 1)
            rn = active_roots.pop(mgr.right_vid[vid], 1)
            if ln != 1 and rn != 1:
                cur = mgr.and_(ln, rn)
                active_roots[vid] = cur
                rec_stats()
            else:
                cur = ln if rn == 1 else rn
                if cur != 1:
                    active_roots[vid] = cur
        for cn in attached.get(vid, ()):
            cur = mgr.and_(cur, cn)
            active_roots[vid] = cur
            rec_stats()
            if cur == 0:
                unsat = True
                break
        if unsat:
            break

    final_node = 0 if unsat else active_roots.get(mgr.root.vid, 1)
    mc = mgr.model_count(final_node)
    return mc, peak_sdd, peak_ddnnf, peak_elems, mgr.apply_calls


def solve_zx_peel_sdd(n_vars: int, clauses: Sequence[Clause]) -> CocktailSDDStats:
    peel = zx_peel_formula(n_vars, clauses)
    t_sdd = time.perf_counter()
    if peel.unsat:
        return CocktailSDDStats(0, 0, n_vars, n_vars, 0, 0, 0, peel.ops, peel.time_ms, 0.0, peel.time_ms)
    if not peel.components:
        return CocktailSDDStats(
            peel.scalar, 0, peel.total_rank_E, peel.peeled_pure_vars,
            0, 0, 0, peel.ops, peel.time_ms, 0.0, peel.time_ms,
        )

    prod = peel.scalar
    peak_sdd = 0
    peak_ddnnf = 0
    peak_elems = 0
    tot_ops = peel.ops
    for comp in peel.components:
        mc, ps, pdd, pe, ops = _compile_aff_component_sdd(comp)
        tot_ops += ops
        peak_sdd = max(peak_sdd, ps)
        peak_ddnnf = max(peak_ddnnf, pdd)
        peak_elems = max(peak_elems, pe)
        prod *= mc
        if prod == 0:
            break

    sdd_ms = (time.perf_counter() - t_sdd) * 1000.0
    return CocktailSDDStats(
        sharp_sat=prod,
        k_free=peel.total_free_vars,
        rank_E=peel.total_rank_E,
        peeled_pure=peel.peeled_pure_vars,
        peak_sdd=peak_sdd,
        peak_ddnnf=peak_ddnnf,
        peak_elems=peak_elems,
        ops=tot_ops,
        peel_ms=peel.time_ms,
        sdd_ms=sdd_ms,
        total_ms=peel.time_ms + sdd_ms,
    )


# ============================================================================
# 6. HYBRID SDD + SWAP-CUT (K_4 & K_6) WITH SDD COMPONENT CACHING
# ============================================================================

@dataclass
class SwapCutStats:
    sharp_sat: int
    grid: str                     # "K4" or "K6" or "TRIVIAL"
    k_eff: int                    # effective variables entering SWAP-Cut
    lam: int                      # crossing wire width
    quad_sizes: Tuple[int, ...]
    naive_swap_rank: int          # 4^lam (K4) or 4^{3*lam} (K6)
    peak_branch_rank: int         # max_j used_rank(O_j)
    sum_branch_rank: int          # sum_j used_rank(O_j)
    peak_sdd_cache: int           # peak SDD nodes in Q2/Q3 component caching
    sdd_cache_hits: int
    sdd_cache_misses: int
    peak_tensor_entries: int      # peak live intermediate tensor entries in any single branch
    total_ops: int                # actual scalar ops across all branches
    z_pos: float
    z_neg: float
    z_abs: float
    kappa: float                  # Z_abs / max(1, |#SAT|)
    cancel_frac: float
    per_j_summary: List[Tuple[int, str, int, str]]  # (j, mode, rank, value_str)
    time_ms: float
    peel_ms: float = 0.0
    direct_verified: bool = True


def _eval_aff_clause(acl: AffClause, x_mask: int) -> bool:
    """Return True if affine clause is satisfied by bitmask x_mask."""
    for fm, t_eff in acl:
        if ((x_mask & fm).bit_count() & 1) != t_eff:
            return True
    return False


def _eval_aff_clauses_all(acls: Sequence[AffClause], x_mask: int) -> int:
    for acl in acls:
        sat = False
        for fm, t_eff in acl:
            if ((x_mask & fm).bit_count() & 1) != t_eff:
                sat = True
                break
        if not sat:
            return 0
    return 1


def _choose_k4_sizes(k: int) -> Tuple[int, int, int, int]:
    """Choose balanced unpadded K_4 sizes (lam, lam, b2, b3) with lam <= 4."""
    assert k >= 4
    if k <= 5:
        lam = 1
    elif k <= 9:
        lam = 2
    elif k <= 14:
        lam = 3
    else:
        lam = 4
    rem = k - 2 * lam
    b2 = rem // 2
    b3 = rem - b2
    return (lam, lam, b2, b3)


def _solve_aff_component_k4_swap_cut(
    k: int,
    aff_clauses: Sequence[AffClause],
    swap_cache: SwapFactorCache,
    custom_quads: Optional[Tuple[List[int], List[int], List[int], List[int]]] = None,
    use_sdd_caching: bool = True,
    verify_direct: bool = True,
    verify_both_merges: bool = False,
) -> SwapCutStats:
    """
    Compile an arbitrary k-variable affine-clause component onto K_4 (2x2 grid,
    1 SWAP crossing of width lambda) using spectral vtree quadrants, optional
    SDD component caching on Q2 & Q3, and adaptive min(row-merge, col-merge)
    with SWAP = I - 2*singlet.
    """
    t0 = time.perf_counter()
    if k == 0:
        ans = 0 if aff_clauses else 1
        return SwapCutStats(ans, "TRIVIAL", 0, 0, (), 0, 0, 0, 0, 0, 0, 0, 1, float(ans), 0.0, float(ans), 1.0 if ans else 0.0, 0.0, [], 0.0)
    if k < 4:
        ans = sum(_eval_aff_clauses_all(aff_clauses, x) for x in range(1 << k))
        ms = (time.perf_counter() - t0) * 1000.0
        return SwapCutStats(ans, "TRIVIAL", k, 0, (k,), 1, 1, 1, 0, 0, 0, 1 << k, 1 << k, float(ans), 0.0, float(ans), 1.0 if ans else 0.0, 0.0, [], ms)

    if custom_quads is not None:
        Q0, Q1, Q2, Q3 = custom_quads
        lam = len(Q0)
        assert len(Q1) == lam
        b2, b3 = len(Q2), len(Q3)
    else:
        lam, _, b2, b3 = _choose_k4_sizes(k)
        vars_1idx = list(range(1, k + 1))
        supports: List[List[int]] = []
        for acl in aff_clauses:
            sm = 0
            for fm, _ in acl:
                sm |= fm
            supports.append([i + 1 for i in range(k) if (sm >> i) & 1])
        adj = build_primal_graph_from_supports(vars_1idx, supports)
        vtree = build_spectral_vtree(vars_1idx, adj)
        leaf_ord_0idx = [v - 1 for v in vtree.leaf_order()]
        Q0 = leaf_ord_0idx[0:lam]
        Q1 = leaf_ord_0idx[lam : 2 * lam]
        Q2 = leaf_ord_0idx[2 * lam : 2 * lam + b2]
        Q3 = leaf_ord_0idx[2 * lam + b2 :]

    # Remap original free vars 0..k-1 into quadrant-local positions for fast bit ops
    mQ0 = sum(1 << v for v in Q0)
    mQ1 = sum(1 << v for v in Q1)
    mQ2 = sum(1 << v for v in Q2)
    mQ3 = sum(1 << v for v in Q3)

    # Pre-split each affine literal mask into (m0, m1, m2, m3) in quadrant-local bits!
    pos0 = {v: i for i, v in enumerate(Q0)}
    pos1 = {v: i for i, v in enumerate(Q1)}
    pos2 = {v: i for i, v in enumerate(Q2)}
    pos3 = {v: i for i, v in enumerate(Q3)}

    def split_mask(fm: int) -> Tuple[int, int, int, int]:
        r0 = r1 = r2 = r3 = 0
        tmp = fm
        while tmp:
            lb = tmp & -tmp
            v = lb.bit_length() - 1
            if v in pos0:
                r0 |= 1 << pos0[v]
            elif v in pos1:
                r1 |= 1 << pos1[v]
            elif v in pos2:
                r2 |= 1 << pos2[v]
            else:
                r3 |= 1 << pos3[v]
            tmp ^= lb
        return r0, r1, r2, r3

    # Route every clause into exactly one bucket:
    #   cl_top: subset of Q0 U Q1
    #   cl_q2:  subset of Q2
    #   cl_n2:  subset of Q0 U Q1 U Q2, touches Q2 and (Q0 U Q1)
    #   cl_q3:  subset of Q3
    #   cl_n3:  touches Q3 and (Q0 U Q1 U Q2)
    cl_top: List[List[Tuple[int, int, int]]] = []          # (m0, m1, t)
    cl_q2: List[List[Tuple[int, int]]] = []                # (m2, t)
    cl_n2: List[List[Tuple[int, int, int, int]]] = []      # (m0, m1, m2, t)
    cl_q3: List[List[Tuple[int, int]]] = []                # (m3, t)
    cl_n3: List[List[Tuple[int, int, int, int, int]]] = [] # (m0, m1, m2, m3, t)

    for acl in aff_clauses:
        sup = 0
        for fm, _ in acl:
            sup |= fm
        has01 = bool(sup & (mQ0 | mQ1))
        has2 = bool(sup & mQ2)
        has3 = bool(sup & mQ3)
        if not has2 and not has3:
            cl_top.append([(split_mask(fm)[0], split_mask(fm)[1], t) for fm, t in acl])
        elif has2 and not has01 and not has3:
            cl_q2.append([(split_mask(fm)[2], t) for fm, t in acl])
        elif has2 and has01 and not has3:
            cl_n2.append([(*split_mask(fm)[:3], t) for fm, t in acl])
        elif has3 and not has01 and not has2:
            cl_q3.append([(split_mask(fm)[3], t) for fm, t in acl])
        else:
            cl_n3.append([(*split_mask(fm), t) for fm, t in acl])

    dim = 1 << lam
    ops = 0

    # 1. Build E_top[x0][x1]
    E_top = [[1] * dim for _ in range(dim)]
    for x0 in range(dim):
        for x1 in range(dim):
            ok = 1
            for cl in cl_top:
                sat = False
                for m0, m1, t in cl:
                    if (((x0 & m0).bit_count() ^ (x1 & m1).bit_count()) & 1) != t:
                        sat = True
                        break
                if not sat:
                    ok = 0
                    break
            E_top[x0][x1] = ok
    ops += dim * dim * max(1, len(cl_top))

    # 2. Extract valid_x2 (pruned by cl_q2 using SDD if b2 > 6 or direct if b2 <= 6)
    peak_sdd_cache = 0
    sdd_hits = 0
    sdd_misses = 0

    if use_sdd_caching and b2 > 6 and cl_q2:
        v2_1idx = list(range(1, b2 + 1))
        sup2 = [[i + 1 for i in range(b2) if ((m2 >> i) & 1)] for cl in cl_q2 for m2, _ in cl]
        adj2 = build_primal_graph_from_supports(v2_1idx, sup2)
        vt2 = build_spectral_vtree(v2_1idx, adj2)
        mgr2 = SDDManager(vt2)
        x2_cache: Dict[int, int] = {}

        def xor2(m: int) -> int:
            h = x2_cache.get(m)
            if h is not None:
                return h
            lb = m & -m
            i = lb.bit_length() - 1
            r = m ^ lb
            res = mgr2.pos_lit[i + 1] if r == 0 else mgr2.xor_(mgr2.pos_lit[i + 1], xor2(r))
            x2_cache[m] = res
            return res

        cur2 = 1
        for cl in cl_q2:
            cn = 0
            for m2, t in cl:
                xn = xor2(m2)
                cn = mgr2.or_(cn, mgr2.neg(xn) if t == 1 else xn)
            cur2 = mgr2.and_(cur2, cn)
            _, ft, _, _ = mgr2.reachable_stats([cur2])
            if ft > peak_sdd_cache:
                peak_sdd_cache = ft
            if cur2 == 0:
                break
        ops += mgr2.apply_calls
        valid_x2 = mgr2.enumerate_models(cur2, {i + 1: i for i in range(b2)})
    else:
        valid_x2 = []
        for x2 in range(1 << b2):
            ok = True
            for cl in cl_q2:
                sat = False
                for m2, t in cl:
                    if ((x2 & m2).bit_count() & 1) != t:
                        sat = True
                        break
                if not sat:
                    ok = False
                    break
            if ok:
                valid_x2.append(x2)
        ops += (1 << b2) * max(1, len(cl_q2))

    n2_eff = len(valid_x2)
    if n2_eff == 0:
        ms = (time.perf_counter() - t0) * 1000.0
        return SwapCutStats(0, "K4", k, lam, (lam, lam, b2, b3), 4 ** lam, 0, 0, peak_sdd_cache, 0, 0, 0, ops, 0.0, 0.0, 0.0, 0.0, 0.0, [], ms)

    # 3. Build W2[x0][c][idx_x2] in {0, 1}
    W2 = [[[0] * n2_eff for _ in range(dim)] for _ in range(dim)]
    for x0 in range(dim):
        for c in range(dim):
            # Pre-filter cl_n2 by (x0, c) once per (x0, c)!
            rem_n2: List[List[Tuple[int, int]]] = []
            always_zero = False
            for cl in cl_n2:
                sat = False
                sub: List[Tuple[int, int]] = []
                for m0, m1, m2, t in cl:
                    p01 = ((x0 & m0).bit_count() ^ (c & m1).bit_count()) & 1
                    if m2 == 0:
                        if p01 != t:
                            sat = True
                            break
                    else:
                        sub.append((m2, t ^ p01))
                if sat:
                    continue
                if not sub:
                    always_zero = True
                    break
                rem_n2.append(sub)
            if always_zero:
                continue
            row_w2 = W2[x0][c]
            if not rem_n2:
                for ix in range(n2_eff):
                    row_w2[ix] = 1
            else:
                for ix, x2 in enumerate(valid_x2):
                    ok = 1
                    for sub in rem_n2:
                        sat = False
                        for m2, te in sub:
                            if ((x2 & m2).bit_count() & 1) != te:
                                sat = True
                                break
                        if not sat:
                            ok = 0
                            break
                    row_w2[ix] = ok
    ops += dim * dim * n2_eff

    # 4. Build W3_sum[x1][d][idx_x2] using SDD Component Caching on Q3 (or direct if b3 <= 4 & not caching)
    W3_sum = [[[0] * n2_eff for _ in range(dim)] for _ in range(dim)]

    if use_sdd_caching and b3 > 0:
        v3_1idx = list(range(1, b3 + 1))
        sup3 = [[i + 1 for i in range(b3) if ((m3 >> i) & 1)] for cl in cl_q3 for m3, _ in cl]
        for cl in cl_n3:
            s3 = [i + 1 for i in range(b3) if any((m3 >> i) & 1 for _, _, _, m3, _ in cl)]
            if len(s3) >= 2:
                sup3.append(s3)
        adj3 = build_primal_graph_from_supports(v3_1idx, sup3)
        vt3 = build_spectral_vtree(v3_1idx, adj3)
        mgr3 = SDDManager(vt3)
        x3_cache: Dict[int, int] = {}

        def xor3(m: int) -> int:
            h = x3_cache.get(m)
            if h is not None:
                return h
            lb = m & -m
            i = lb.bit_length() - 1
            r = m ^ lb
            res = mgr3.pos_lit[i + 1] if r == 0 else mgr3.xor_(mgr3.pos_lit[i + 1], xor3(r))
            x3_cache[m] = res
            return res

        base_q3 = 1
        for cl in cl_q3:
            cn = 0
            for m3, t in cl:
                xn = xor3(m3)
                cn = mgr3.or_(cn, mgr3.neg(xn) if t == 1 else xn)
            base_q3 = mgr3.and_(base_q3, cn)
            _, ft, _, _ = mgr3.reachable_stats([base_q3])
            if ft > peak_sdd_cache:
                peak_sdd_cache = ft
            if base_q3 == 0:
                break

        res_clause_sdd_cache: Dict[Tuple[Tuple[int, int], ...], int] = {}
        count_cache: Dict[Tuple[Tuple[Tuple[int, int], ...], ...], int] = {}

        def get_res_cl_node(cl_key: Tuple[Tuple[int, int], ...]) -> int:
            hit = res_clause_sdd_cache.get(cl_key)
            if hit is not None:
                return hit
            cn = 0
            for m3, te in cl_key:
                xn = xor3(m3)
                cn = mgr3.or_(cn, mgr3.neg(xn) if te == 1 else xn)
            res_clause_sdd_cache[cl_key] = cn
            return cn

        base_count = mgr3.model_count(base_q3)
        if base_q3 != 0:
            for x1 in range(dim):
                for d in range(dim):
                    # Pre-reduce cl_n3 by (d [=Q0], x1 [=Q1]) once!
                    pre_n3: List[List[Tuple[int, int, int]]] = []  # (m2, m3, t_eff)
                    dead_1d = False
                    for cl in cl_n3:
                        sat = False
                        sub: List[Tuple[int, int, int]] = []
                        for m0, m1, m2, m3, t in cl:
                            p01 = ((d & m0).bit_count() ^ (x1 & m1).bit_count()) & 1
                            if m2 == 0 and m3 == 0:
                                if p01 != t:
                                    sat = True
                                    break
                            else:
                                sub.append((m2, m3, t ^ p01))
                        if sat:
                            continue
                        if not sub:
                            dead_1d = True
                            break
                        pre_n3.append(sub)
                    if dead_1d:
                        continue
                    row_w3 = W3_sum[x1][d]
                    if not pre_n3:
                        for ix in range(n2_eff):
                            row_w3[ix] = base_count
                        continue
                    for ix, x2 in enumerate(valid_x2):
                        res_cls: List[Tuple[Tuple[int, int], ...]] = []
                        dead = False
                        for sub in pre_n3:
                            sat = False
                            rc: List[Tuple[int, int]] = []
                            for m2, m3, te in sub:
                                p2 = (x2 & m2).bit_count() & 1
                                if m3 == 0:
                                    if p2 != te:
                                        sat = True
                                        break
                                else:
                                    rc.append((m3, te ^ p2))
                            if sat:
                                continue
                            if not rc:
                                dead = True
                                break
                            res_cls.append(tuple(sorted(set(rc))))
                        if dead:
                            row_w3[ix] = 0
                            continue
                        if not res_cls:
                            row_w3[ix] = base_count
                            continue
                        ckey = tuple(sorted(set(res_cls)))
                        hit = count_cache.get(ckey)
                        if hit is not None:
                            sdd_hits += 1
                            row_w3[ix] = hit
                        else:
                            sdd_misses += 1
                            node = base_q3
                            for rck in ckey:
                                node = mgr3.and_(node, get_res_cl_node(rck))
                                if node == 0:
                                    break
                            if node != 0:
                                _, ft, _, _ = mgr3.reachable_stats([node])
                                if ft > peak_sdd_cache:
                                    peak_sdd_cache = ft
                            cnt = mgr3.model_count(node)
                            count_cache[ckey] = cnt
                            row_w3[ix] = cnt
        ops += mgr3.apply_calls
    else:
        # Pure tensor-network brute evaluation of Q3 (no SDD caching)
        valid_x3 = []
        for x3 in range(1 << b3):
            ok = True
            for cl in cl_q3:
                sat = False
                for m3, t in cl:
                    if ((x3 & m3).bit_count() & 1) != t:
                        sat = True
                        break
                if not sat:
                    ok = False
                    break
            if ok:
                valid_x3.append(x3)
        for x1 in range(dim):
            for d in range(dim):
                pre_n3 = []
                dead_1d = False
                for cl in cl_n3:
                    sat = False
                    sub = []
                    for m0, m1, m2, m3, t in cl:
                        p01 = ((d & m0).bit_count() ^ (x1 & m1).bit_count()) & 1
                        if m2 == 0 and m3 == 0:
                            if p01 != t:
                                sat = True
                                break
                        else:
                            sub.append((m2, m3, t ^ p01))
                    if sat:
                        continue
                    if not sub:
                        dead_1d = True
                        break
                    pre_n3.append(sub)
                if dead_1d:
                    continue
                row_w3 = W3_sum[x1][d]
                for ix, x2 in enumerate(valid_x2):
                    rem3: List[List[Tuple[int, int]]] = []
                    dead = False
                    for sub in pre_n3:
                        sat = False
                        rc = []
                        for m2, m3, te in sub:
                            p2 = (x2 & m2).bit_count() & 1
                            if m3 == 0:
                                if p2 != te:
                                    sat = True
                                    break
                            else:
                                rc.append((m3, te ^ p2))
                        if sat:
                            continue
                        if not rc:
                            dead = True
                            break
                        rem3.append(rc)
                    if dead:
                        continue
                    if not rem3:
                        row_w3[ix] = len(valid_x3)
                        continue
                    acc = 0
                    for x3 in valid_x3:
                        ok = 1
                        for rc in rem3:
                            sat = False
                            for m3, te in rc:
                                if ((x3 & m3).bit_count() & 1) != te:
                                    sat = True
                                    break
                            if not sat:
                                ok = 0
                                break
                        acc += ok
                    row_w3[ix] = acc
                    ops += len(valid_x3)

    # 5. Optional direct SWAP check (exact reference for K4)
    direct_ok = True
    if verify_direct:
        dir_tot = 0
        for x0 in range(dim):
            for x1 in range(dim):
                if E_top[x0][x1] == 0:
                    continue
                w2_r = W2[x0][x1]
                w3_r = W3_sum[x1][x0]
                s = 0
                for ix in range(n2_eff):
                    s += w2_r[ix] * w3_r[ix]
                dir_tot += s

    # 6. Adaptive min(row-merge, col-merge) contraction over j = 0..lam
    def run_col_merge(j: int) -> Tuple[Fraction, int, int]:
        denom, rterms = swap_cache.row[(lam, j)]
        acc_num = 0
        branch_ops = 0
        # Live memory per term: L[dim][n2_eff] + R[dim][n2_eff]
        live_mem = 2 * dim * n2_eff
        for w, vec in rterms:
            by_first: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
            for (p, q), v in vec.items():
                by_first[p].append((q, v))
            L = [[0] * n2_eff for _ in range(dim)]
            for x0, pairs in by_first.items():
                w2_x0 = W2[x0]
                Lx0 = L[x0]
                for c, v in pairs:
                    w2_c = w2_x0[c]
                    for ix in range(n2_eff):
                        val = w2_c[ix]
                        if val:
                            Lx0[ix] += v * val
                    branch_ops += n2_eff
            R = [[0] * n2_eff for _ in range(dim)]
            for x1, pairs in by_first.items():
                w3_x1 = W3_sum[x1]
                Rx1 = R[x1]
                for d, v in pairs:
                    w3_d = w3_x1[d]
                    for ix in range(n2_eff):
                        val = w3_d[ix]
                        if val:
                            Rx1[ix] += v * val
                    branch_ops += n2_eff
            term_sum = 0
            for x0 in range(dim):
                Lx0 = L[x0]
                et_row = E_top[x0]
                for x1 in range(dim):
                    if et_row[x1] == 0:
                        continue
                    Rx1 = R[x1]
                    s = 0
                    for ix in range(n2_eff):
                        a = Lx0[ix]
                        if a:
                            s += a * Rx1[ix]
                    term_sum += s
                    branch_ops += n2_eff
            acc_num += w * term_sum
        return Fraction(acc_num, denom), branch_ops, live_mem

    def run_row_merge(j: int) -> Tuple[Fraction, int, int]:
        denom, cterms = swap_cache.col[(lam, j)]
        acc_num = 0
        branch_ops = 0
        # Live memory per term: top_active slice + bottom slice (at most 2*dim*n2_eff)
        live_mem = len(cterms) * 2 * dim
        for w, vec in cterms:
            items = list(vec.items())
            top_active = [(a, b, v) for (a, b), v in items if E_top[a][b] != 0]
            if not top_active:
                continue
            for x0, x1, v_top in top_active:
                bot = 0
                w2_x0 = W2[x0]
                w3_x1 = W3_sum[x1]
                for (c, d), v_bot in items:
                    w2_c = w2_x0[c]
                    w3_d = w3_x1[d]
                    s = 0
                    for ix in range(n2_eff):
                        a = w2_c[ix]
                        if a:
                            s += a * w3_d[ix]
                    bot += v_bot * s
                    branch_ops += n2_eff
                acc_num += w * v_top * bot
        return Fraction(acc_num, denom), branch_ops, live_mem

    total = Fraction(0)
    z_pos = Fraction(0)
    z_neg = Fraction(0)
    peak_branch_rk = 0
    sum_branch_rk = 0
    peak_tensor_mem = 0
    per_j_summary: List[Tuple[int, str, int, str]] = []

    for j in range(lam + 1):
        rr = binomial_F(lam, j)
        cr = binomial_F(lam, lam - j)
        if rr <= cr:
            mode = "col-merge"
            used_rk = rr
            val, bops, lmem = run_col_merge(j)
            if verify_both_merges:
                val_alt, _, _ = run_row_merge(j)
                assert val == val_alt, f"K4 merge mismatch at j={j}: {val} vs {val_alt}"
        else:
            mode = "row-merge"
            used_rk = cr
            val, bops, lmem = run_row_merge(j)
            if verify_both_merges:
                val_alt, _, _ = run_col_merge(j)
                assert val == val_alt, f"K4 merge mismatch at j={j}: {val} vs {val_alt}"
        ops += bops
        if used_rk > peak_branch_rk:
            peak_branch_rk = used_rk
        sum_branch_rk += used_rk
        # Peak tensor footprint for single branch j: used_rk * (2*dim) vs live_mem
        peak_tensor_mem = max(peak_tensor_mem, lmem, used_rk * n2_eff)
        total += val
        if val > 0:
            z_pos += val
        elif val < 0:
            z_neg += -val
        per_j_summary.append((j, mode, used_rk, str(val)))

    assert total.denominator == 1, f"Non-integer SWAP sum: {total}"
    net_int = total.numerator
    if verify_direct:
        assert net_int == dir_tot, f"K4 SWAP mismatch vs direct: {net_int} != {dir_tot}"

    z_abs = z_pos + z_neg
    kappa = float(z_abs / max(1, abs(net_int)))
    cancel_frac = 0.0 if z_abs == 0 else float(Fraction(z_abs - abs(net_int), z_abs))
    ms = (time.perf_counter() - t0) * 1000.0
    return SwapCutStats(
        sharp_sat=net_int,
        grid="K4",
        k_eff=k,
        lam=lam,
        quad_sizes=(lam, lam, b2, b3),
        naive_swap_rank=4 ** lam,
        peak_branch_rank=peak_branch_rk,
        sum_branch_rank=sum_branch_rk,
        peak_sdd_cache=peak_sdd_cache,
        sdd_cache_hits=sdd_hits,
        sdd_cache_misses=sdd_misses,
        peak_tensor_entries=peak_tensor_mem,
        total_ops=ops,
        z_pos=float(z_pos),
        z_neg=float(z_neg),
        z_abs=float(z_abs),
        kappa=kappa,
        cancel_frac=cancel_frac,
        per_j_summary=per_j_summary,
        time_ms=ms,
        direct_verified=direct_ok,
    )


def solve_raw_k4_swap_cut(
    n_vars: int,
    clauses: Sequence[Clause],
    swap_cache: SwapFactorCache,
    custom_quads: Optional[Tuple[List[int], List[int], List[int], List[int]]] = None,
    use_sdd_caching: bool = True,
    verify_both_merges: bool = False,
) -> SwapCutStats:
    """Run K_4 SWAP-Cut directly on raw CNF (without ZX-Peel)."""
    fcls = cnf_to_fclauses(clauses)
    aff_cls: List[AffClause] = [tuple((1 << v, t) for v, t in fc) for fc in fcls]
    return _solve_aff_component_k4_swap_cut(
        n_vars, aff_cls, swap_cache,
        custom_quads=custom_quads,
        use_sdd_caching=use_sdd_caching,
        verify_direct=True,
        verify_both_merges=verify_both_merges,
    )


def solve_zx_peel_swap_cut(
    n_vars: int, clauses: Sequence[Clause], swap_cache: SwapFactorCache
) -> SwapCutStats:
    """
    Cocktail B: Stage 1 ZX-Peel -> free-variable projection -> Stage 2 K_4 SWAP-Cut
    with SDD component caching on Q2/Q3.
    """
    peel = zx_peel_formula(n_vars, clauses)
    if peel.unsat:
        return SwapCutStats(0, "PEEL-0", 0, 0, (), 0, 0, 0, 0, 0, 0, 0, peel.ops, 0.0, 0.0, 0.0, 0.0, 0.0, [], peel.time_ms, peel.time_ms)
    if not peel.components:
        ans = peel.scalar
        return SwapCutStats(ans, "PEEL-0", 0, 0, (), 0, 0, 0, 0, 0, 0, 0, peel.ops, float(ans), 0.0, float(ans), 1.0, 0.0, [], peel.time_ms, peel.time_ms)

    t_stage2 = time.perf_counter()
    prod = peel.scalar
    tot_ops = peel.ops
    max_lam = 0
    max_naive = 0
    max_peak_rk = 0
    sum_rk = 0
    max_sdd = 0
    hits = 0
    misses = 0
    max_tmem = 0
    tot_zp = float(peel.scalar)
    tot_zn = 0.0
    quad_sizes: Tuple[int, ...] = ()
    grid_tag = "TRIVIAL"
    last_per_j: List[Tuple[int, str, int, str]] = []

    for comp in peel.components:
        st = _solve_aff_component_k4_swap_cut(
            len(comp.free_vars), comp.aff_clauses, swap_cache,
            use_sdd_caching=True, verify_direct=True,
        )
        prod *= st.sharp_sat
        tot_ops += st.total_ops
        max_lam = max(max_lam, st.lam)
        max_naive = max(max_naive, st.naive_swap_rank)
        max_peak_rk = max(max_peak_rk, st.peak_branch_rank)
        sum_rk += st.sum_branch_rank
        max_sdd = max(max_sdd, st.peak_sdd_cache)
        hits += st.sdd_cache_hits
        misses += st.sdd_cache_misses
        max_tmem = max(max_tmem, st.peak_tensor_entries)
        new_zp = tot_zp * st.z_pos + tot_zn * st.z_neg
        new_zn = tot_zp * st.z_neg + tot_zn * st.z_pos
        tot_zp, tot_zn = new_zp, new_zn
        if st.grid == "K4":
            grid_tag = "K4"
            quad_sizes = st.quad_sizes
            last_per_j = st.per_j_summary

    z_abs = tot_zp + tot_zn
    kappa = z_abs / max(1.0, abs(float(prod)))
    cfrac = 0.0 if z_abs == 0.0 else (z_abs - abs(float(prod))) / z_abs
    s2_ms = (time.perf_counter() - t_stage2) * 1000.0
    return SwapCutStats(
        sharp_sat=prod,
        grid=grid_tag,
        k_eff=peel.total_free_vars,
        lam=max_lam,
        quad_sizes=quad_sizes,
        naive_swap_rank=max_naive,
        peak_branch_rank=max_peak_rk,
        sum_branch_rank=sum_rk,
        peak_sdd_cache=max_sdd,
        sdd_cache_hits=hits,
        sdd_cache_misses=misses,
        peak_tensor_entries=max_tmem,
        total_ops=tot_ops,
        z_pos=tot_zp,
        z_neg=tot_zn,
        z_abs=z_abs,
        kappa=kappa,
        cancel_frac=cfrac,
        per_j_summary=last_per_j,
        time_ms=peel.time_ms + s2_ms,
        peel_ms=peel.time_ms,
    )


# ----------------------------------------------------------------------------
# K_6 (2x3 Grid, 3 Disjoint SWAP Crossings) for Pure SWAP-Singlet Comparison
# ----------------------------------------------------------------------------

def solve_raw_k6_swap_cut(
    n_vars: int, clauses: Sequence[Clause], swap_cache: SwapFactorCache,
    sizes: Tuple[int, int, int, int, int, int],
) -> SwapCutStats:
    """Exact K_6 (3 disjoint SWAP crossings, lam = sizes[0]) contraction (Track 55)."""
    t0 = time.perf_counter()
    b0, b1, b2, b3, b4, b5 = sizes
    assert b0 == b1 == b2 and sum(sizes) == n_vars
    lam = b0
    dim = 1 << lam

    # Spectral variable ordering
    vars_1idx = list(range(1, n_vars + 1))
    adj = build_primal_graph_from_supports(vars_1idx, [[abs(l) for l in cl] for cl in clauses])
    vt = build_spectral_vtree(vars_1idx, adj)
    lord = vt.leaf_order()

    vars_blocks: List[List[int]] = []
    cur = 0
    for sz in sizes:
        vars_blocks.append(lord[cur : cur + sz])
        cur += sz
    v2b = {v: bi for bi, bl in enumerate(vars_blocks) for v in bl}

    cl_top: List[Clause] = []
    cl_bot: List[Clause] = []
    cl_n3: List[Clause] = []
    cl_n4: List[Clause] = []
    cl_n5: List[Clause] = []
    for cl in clauses:
        blks = {v2b[abs(l)] for l in cl}
        top_b = blks & {0, 1, 2}
        bot_b = blks & {3, 4, 5}
        if not bot_b:
            cl_top.append(cl)
        elif not top_b:
            cl_bot.append(cl)
        elif len(bot_b) == 1:
            b = next(iter(bot_b))
            (cl_n3 if b == 3 else (cl_n4 if b == 4 else cl_n5)).append(cl)
        else:
            t = next(iter(top_b))
            bs = sorted(bot_b)
            if t + 3 == bs[0]:
                owner = bs[0]
            elif t + 3 == bs[1]:
                owner = bs[1]
            else:
                owner = 3 if bot_b == {3, 5} else (4 if bot_b == {3, 4} else 5)
            (cl_n3 if owner == 3 else (cl_n4 if owner == 4 else cl_n5)).append(cl)

    def eval_cl(cls_list: Sequence[Clause], vm: Dict[int, int]) -> int:
        for cl in cls_list:
            sat = False
            for l in cl:
                bit = vm[abs(l)]
                if (l > 0 and bit == 1) or (l < 0 and bit == 0):
                    sat = True
                    break
            if not sat:
                return 0
        return 1

    def dec(st: int, vl: Sequence[int], vm: Dict[int, int]) -> None:
        for i, v in enumerate(vl):
            vm[v] = (st >> i) & 1

    vm: Dict[int, int] = {}
    valid_top: List[Tuple[int, int, int]] = []
    for x0 in range(dim):
        dec(x0, vars_blocks[0], vm)
        for x1 in range(dim):
            dec(x1, vars_blocks[1], vm)
            for x2 in range(dim):
                dec(x2, vars_blocks[2], vm)
                if eval_cl(cl_top, vm):
                    valid_top.append((x0, x1, x2))

    n3, n4, n5 = 1 << b3, 1 << b4, 1 << b5
    bot_slices = []
    for x3 in range(n3):
        dec(x3, vars_blocks[3], vm)
        for x4 in range(n4):
            dec(x4, vars_blocks[4], vm)
            for x5 in range(n5):
                dec(x5, vars_blocks[5], vm)
                if not eval_cl(cl_bot, vm):
                    continue
                F3 = [[[0] * dim for _ in range(dim)] for _ in range(dim)]
                for x0 in range(dim):
                    dec(x0, vars_blocks[0], vm)
                    for c1 in range(dim):
                        dec(c1, vars_blocks[1], vm)
                        for c3 in range(dim):
                            dec(c3, vars_blocks[2], vm)
                            F3[x0][c1][c3] = eval_cl(cl_n3, vm)
                F4 = [[[0] * dim for _ in range(dim)] for _ in range(dim)]
                for x1 in range(dim):
                    dec(x1, vars_blocks[1], vm)
                    for d1 in range(dim):
                        dec(d1, vars_blocks[0], vm)
                        for c2 in range(dim):
                            dec(c2, vars_blocks[2], vm)
                            F4[x1][d1][c2] = eval_cl(cl_n4, vm)
                F5 = [[[0] * dim for _ in range(dim)] for _ in range(dim)]
                for x2 in range(dim):
                    dec(x2, vars_blocks[2], vm)
                    for d3 in range(dim):
                        dec(d3, vars_blocks[0], vm)
                        for d2 in range(dim):
                            dec(d2, vars_blocks[1], vm)
                            F5[x2][d3][d2] = eval_cl(cl_n5, vm)
                bot_slices.append((F3, F4, F5))

    ops = len(bot_slices) * 3 * (dim ** 3)
    # Direct verify
    dir_tot = 0
    for F3, F4, F5 in bot_slices:
        for x0, x1, x2 in valid_top:
            if F3[x0][x1][x2] and F4[x1][x0][x2] and F5[x2][x0][x1]:
                dir_tot += 1

    total = Fraction(0)
    z_pos = Fraction(0)
    z_neg = Fraction(0)
    peak_rk = 0
    sum_rk = 0
    peak_mem = 0

    for j1, j2, j3 in itertools.product(range(lam + 1), repeat=3):
        rr_p = binomial_F(lam, j1) * binomial_F(lam, j2) * binomial_F(lam, j3)
        cr_p = binomial_F(lam, lam - j1) * binomial_F(lam, lam - j2) * binomial_F(lam, lam - j3)
        if rr_p <= cr_p:
            used_rk = rr_p
            d1, t1 = swap_cache.row[(lam, j1)]
            d2, t2 = swap_cache.row[(lam, j2)]
            d3, t3 = swap_cache.row[(lam, j3)]
            denom = d1 * d2 * d3
            r1, r2, r3 = len(t1), len(t2), len(t3)

            def prep_p(terms):
                out = []
                for w, vec in terms:
                    bp: List[List[Tuple[int, int]]] = [[] for _ in range(dim)]
                    for (p, q), v in vec.items():
                        bp[p].append((q, v))
                    out.append((w, bp))
                return out

            p1, p2, p3 = prep_p(t1), prep_p(t2), prep_p(t3)
            w1s = [x[0] for x in p1]
            w2s = [x[0] for x in p2]
            w3s = [x[0] for x in p3]
            peak_mem = max(peak_mem, dim * (r1 * r3 + r1 * r2 + r2 * r3))
            acc_num = 0
            for F3, F4, F5 in bot_slices:
                C0 = [[[0] * r3 for _ in range(r1)] for _ in range(dim)]
                for x0 in range(dim):
                    f3 = F3[x0]
                    for i1 in range(r1):
                        pairs1 = p1[i1][1][x0]
                        if not pairs1:
                            continue
                        tmp = [0] * dim
                        nz = False
                        for c1, v1 in pairs1:
                            row3 = f3[c1]
                            for c3 in range(dim):
                                if row3[c3]:
                                    tmp[c3] += v1
                                    nz = True
                        if not nz:
                            continue
                        c0r = C0[x0][i1]
                        for i3 in range(r3):
                            s = 0
                            for c3, v3 in p3[i3][1][x0]:
                                s += tmp[c3] * v3
                            c0r[i3] = s
                C1 = [[[0] * r2 for _ in range(r1)] for _ in range(dim)]
                for x1 in range(dim):
                    f4 = F4[x1]
                    for i1 in range(r1):
                        pairs1 = p1[i1][1][x1]
                        if not pairs1:
                            continue
                        tmp = [0] * dim
                        nz = False
                        for d1_, v1 in pairs1:
                            row4 = f4[d1_]
                            for c2 in range(dim):
                                if row4[c2]:
                                    tmp[c2] += v1
                                    nz = True
                        if not nz:
                            continue
                        c1r = C1[x1][i1]
                        for i2 in range(r2):
                            s = 0
                            for c2, v2 in p2[i2][1][x1]:
                                s += tmp[c2] * v2
                            c1r[i2] = s
                C2 = [[[0] * r3 for _ in range(r2)] for _ in range(dim)]
                for x2 in range(dim):
                    f5 = F5[x2]
                    for i3 in range(r3):
                        pairs3 = p3[i3][1][x2]
                        if not pairs3:
                            continue
                        tmp = [0] * dim
                        nz = False
                        for d3_, v3 in pairs3:
                            row5 = f5[d3_]
                            for d2_ in range(dim):
                                if row5[d2_]:
                                    tmp[d2_] += v3
                                    nz = True
                        if not nz:
                            continue
                        for i2 in range(r2):
                            s = 0
                            for d2_, v2 in p2[i2][1][x2]:
                                s += tmp[d2_] * v2
                            C2[x2][i2][i3] = s
                for x0, x1, x2 in valid_top:
                    c0, c1, c2 = C0[x0], C1[x1], C2[x2]
                    for i1 in range(r1):
                        c0i, c1i = c0[i1], c1[i1]
                        s12 = 0
                        for i2 in range(r2):
                            vc1 = c1i[i2]
                            if vc1 == 0:
                                continue
                            c2i = c2[i2]
                            s3 = 0
                            for i3 in range(r3):
                                vc0 = c0i[i3]
                                if vc0 and c2i[i3]:
                                    s3 += w3s[i3] * vc0 * c2i[i3]
                            s12 += w2s[i2] * vc1 * s3
                        acc_num += w1s[i1] * s12
                ops += len(valid_top) * r1 * r2 * r3
            val = Fraction(acc_num, denom)
        else:
            used_rk = cr_p
            d1, t1 = swap_cache.col[(lam, j1)]
            d2, t2 = swap_cache.col[(lam, j2)]
            d3, t3 = swap_cache.col[(lam, j3)]
            denom = d1 * d2 * d3

            def idx_ab(terms):
                mp: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
                for idx, (w, vec) in enumerate(terms):
                    for ab, v in vec.items():
                        mp[ab].append((idx, w * v))
                return mp

            m1, m2, m3 = idx_ab(t1), idx_ab(t2), idx_ab(t3)
            s1 = [[(c, d, v) for (c, d), v in vec.items()] for _, vec in t1]
            s2 = [[(c, d, v) for (c, d), v in vec.items()] for _, vec in t2]
            s3 = [[(c, d, v) for (c, d), v in vec.items()] for _, vec in t3]
            top_entries = []
            for x0, x1, x2 in valid_top:
                l1, l2, l3 = m1.get((x0, x1)), m2.get((x1, x2)), m3.get((x0, x2))
                if not l1 or not l2 or not l3:
                    continue
                for i1, w1 in l1:
                    for i2, w2 in l2:
                        w12 = w1 * w2
                        for i3, w3 in l3:
                            top_entries.append((x0, x1, x2, i1, i2, i3, w12 * w3))
            peak_mem = max(peak_mem, len(top_entries))
            acc_num = 0
            for F3, F4, F5 in bot_slices:
                for x0, x1, x2, i1, i2, i3, w_top in top_entries:
                    f3, f4, f5 = F3[x0], F4[x1], F5[x2]
                    tr = 0
                    for c1, d1_, v1 in s1[i1]:
                        f3c = f3[c1]
                        f4d = f4[d1_]
                        for c2, d2_, v2 in s2[i2]:
                            if not f4d[c2]:
                                continue
                            v12 = v1 * v2
                            for c3, d3_, v3 in s3[i3]:
                                if f3c[c3] and f5[d3_][d2_]:
                                    tr += v12 * v3
                    acc_num += w_top * tr
                ops += len(top_entries) * 8
            val = Fraction(acc_num, denom)

        peak_rk = max(peak_rk, used_rk)
        sum_rk += used_rk
        total += val
        if val > 0:
            z_pos += val
        elif val < 0:
            z_neg += -val

    assert total.denominator == 1 and total.numerator == dir_tot
    net_int = total.numerator
    z_abs = z_pos + z_neg
    kappa = float(z_abs / max(1, abs(net_int)))
    cfrac = 0.0 if z_abs == 0 else float(Fraction(z_abs - abs(net_int), z_abs))
    ms = (time.perf_counter() - t0) * 1000.0
    return SwapCutStats(
        sharp_sat=net_int,
        grid="K6",
        k_eff=n_vars,
        lam=lam,
        quad_sizes=sizes,
        naive_swap_rank=(4 ** lam) ** 3,
        peak_branch_rank=peak_rk,
        sum_branch_rank=sum_rk,
        peak_sdd_cache=0,
        sdd_cache_hits=0,
        sdd_cache_misses=0,
        peak_tensor_entries=peak_mem,
        total_ops=ops,
        z_pos=float(z_pos),
        z_neg=float(z_neg),
        z_abs=float(z_abs),
        kappa=kappa,
        cancel_frac=cfrac,
        per_j_summary=[],
        time_ms=ms,
    )


def fit_log2_slope(xs: Sequence[float], ys: Sequence[float]) -> Tuple[float, float]:
    pts = [(x, math.log2(y)) for x, y in zip(xs, ys) if y > 0]
    if len(pts) < 2:
        return 0.0, 0.0
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
    syy = sum((p[1] - my) ** 2 for p in pts)
    if sxx == 0:
        return 0.0, 0.0
    beta = sxy / sxx
    r2 = (sxy * sxy) / (sxx * syy) if syy > 0 else 1.0
    return beta, r2


# ============================================================================
# PART 1: MIXED WORLD — CLIFFORD + t MAGIC (TSEITIN-PRISM & TSEITIN-EXPANDER)
# ============================================================================

def run_part1(oracle: AffineOracle, swap_cache: SwapFactorCache) -> Dict[str, Any]:
    print("=" * 124)
    print("PART 1: MIXED WORLD CLIFFORD + t MAGIC (Tseitin-Prism & Tseitin-Expander; n=12, 15, 18; t in {0,2,4,8,12,16})")
    print("=" * 124)

    records: List[Dict[str, Any]] = []
    ts = [0, 2, 4, 8, 12, 16]

    for graph_kind in ("Tseitin-Prism", "Tseitin-Expander"):
        for V, seed in [(8, 42), (10, 17), (12, 29)]:
            edges = (
                generate_3regular_prism_graph(V)
                if graph_kind == "Tseitin-Prism"
                else generate_random_3regular_graph(V, seed)
            )
            n_vars, base_cl, base_eqs = generate_tseitin_from_edges(V, edges, seed=seed, unsat=False)
            print(f"\n--- {graph_kind} V={V} (n={n_vars}, Clifford rank={V-1}, base #SAT={1 << (n_vars - V + 1)}) ---")
            print(
                f"{'t':>2} | {'#SAT':>5} | {'Pure SDD (pk/dd/ops/ms)':>25} | "
                f"{'Magic-ZH-Cat (nd/ops/ms)':>25} | {'ZH-2term (nd/kap)':>18} | "
                f"{'Pure SWAP-K4 (rk/ops/kap/ms)':>29} | "
                f"{'ZX+SDD (kf/pk/ops/ms)':>23} | {'ZX+SWAP (kf/rk/kap/ms)':>24}"
            )
            print("-" * 172)

            for t in ts:
                magic_cl = add_random_magic_clauses(n_vars, base_cl, t, seed=seed * 100 + t + 7)
                all_cl = canonicalize_clauses(base_cl + magic_cl)

                # 100% exact 2^n brute-force verification!
                gt = bruteforce_sharp_sat_bitset(n_vars, all_cl)
                gt_aff = exact_count_affine_plus_clauses(n_vars, base_eqs, magic_cl)
                assert gt == gt_aff, f"GT mismatch: {gt} != {gt_aff}"

                # (1) Pure SDD / d-DNNF
                r_sdd, _ = compile_cnf_sdd_spectral(n_vars, all_cl)
                assert r_sdd.sharp_sat == gt, f"Pure SDD mismatch on {graph_kind} n={n_vars} t={t}"

                # (2a) Pure Magic-ZH-Cat (XOR-Contract)
                r_cat = solve_magic_zh_cat(n_vars, all_cl, oracle, max_nodes=80000)
                assert (not r_cat.capped) and r_cat.sharp_sat == gt, f"Magic-ZH-Cat mismatch"

                # (2b) Pure Magic-ZH (2-term) — shows sign cancellation explosion at large t!
                r_zh2 = solve_magic_zh_2term(n_vars, all_cl, max_nodes=12000)
                if not r_zh2.capped:
                    assert r_zh2.sharp_sat == gt

                # (3) Pure SWAP-Singlet on K_4 (no SDD caching, pure Track 55 tensor contraction)
                r_swap = solve_raw_k4_swap_cut(n_vars, all_cl, swap_cache, use_sdd_caching=False)
                assert r_swap.sharp_sat == gt, f"Pure SWAP-K4 mismatch"

                # Also run K_6 at n=12 (lam=2) for representative comparison
                r_swap_k6 = None
                if n_vars == 12 and t in (0, 8, 16):
                    r_swap_k6 = solve_raw_k6_swap_cut(n_vars, all_cl, swap_cache, (2, 2, 2, 2, 2, 2))
                    assert r_swap_k6.sharp_sat == gt

                # (4a) Cocktail A: ZX-Peel + SDD
                r_zx_sdd = solve_zx_peel_sdd(n_vars, all_cl)
                assert r_zx_sdd.sharp_sat == gt, f"ZX-Peel+SDD mismatch"

                # (4b) Cocktail B: ZX-Peel + SWAP-Cut (with SDD caching)
                r_zx_swap = solve_zx_peel_swap_cut(n_vars, all_cl, swap_cache)
                assert r_zx_swap.sharp_sat == gt, f"ZX-Peel+SWAP mismatch"

                zh2_str = f"{r_zh2.nodes}/{r_zh2.kappa:.0f}x" if not r_zh2.capped else f">{r_zh2.nodes}*"
                print(
                    f"{t:>2} | {gt:>5} | "
                    f"{r_sdd.peak_sdd:>4}/{r_sdd.peak_ddnnf:>4}/{r_sdd.ops:>6}/{r_sdd.time_ms:>5.1f} | "
                    f"{r_cat.nodes:>5}/{r_cat.ops:>8}/{r_cat.time_ms:>6.1f} | "
                    f"{zh2_str:>18} | "
                    f"{r_swap.peak_branch_rank:>2}({r_swap.sum_branch_rank:>2})/{r_swap.total_ops:>7}/{r_swap.kappa:>5.1f}x/{r_swap.time_ms:>5.1f} | "
                    f"k={r_zx_sdd.k_free:>1}/{r_zx_sdd.peak_sdd:>3}/{r_zx_sdd.ops:>4}/{r_zx_sdd.total_ms:>4.1f} | "
                    f"k={r_zx_swap.k_eff:>1}/{r_zx_swap.sum_branch_rank:>2}/{r_zx_swap.kappa:>4.1f}x/{r_zx_swap.time_ms:>4.1f}"
                )

                rec = {
                    "graph": graph_kind, "V": V, "n": n_vars, "t": t, "t_over_n": round(t / n_vars, 3),
                    "exact_sat": gt,
                    "pure_sdd": r_sdd.__dict__,
                    "magic_zh_cat": r_cat.__dict__,
                    "magic_zh_2term": r_zh2.__dict__,
                    "pure_swap_k4": {k_: v_ for k_, v_ in r_swap.__dict__.items() if k_ != "per_j_summary"},
                    "pure_swap_k6": ({k_: v_ for k_, v_ in r_swap_k6.__dict__.items() if k_ != "per_j_summary"} if r_swap_k6 else None),
                    "zx_peel_sdd": r_zx_sdd.__dict__,
                    "zx_peel_swap": {k_: v_ for k_, v_ in r_zx_swap.__dict__.items() if k_ != "per_j_summary"},
                }
                records.append(rec)

    # Extra high-n scaling point: Tseitin-Expander V=16 (n=24, k_free=9) + t in {0, 4, 8, 12, 16}
    # Verified by exact 2^9 affine enumeration!
    print("\n--- Scaling Check: Tseitin-Expander V=16 (n=24, Clifford rank=15, k_free<=9, exact 2^9 affine GT) ---")
    edges24 = generate_random_3regular_graph(16, seed=7)
    n24, base24, eqs24 = generate_tseitin_from_edges(16, edges24, seed=7, unsat=False)
    scaling24: List[Dict[str, Any]] = []
    print(
        f"{'t':>2} | {'#SAT':>5} | {'Pure SDD (pk/dd/ops/ms)':>25} | "
        f"{'Magic-ZH-Cat (nd/ops/ms)':>25} | {'ZX+SDD (kf/pk/ops/ms)':>23} | {'ZX+SWAP (kf/rk/kap/ms)':>24}"
    )
    print("-" * 120)
    for t in (0, 4, 8, 12, 16):
        mcl = add_random_magic_clauses(n24, base24, t, seed=700 + t + 1)
        all_cl = canonicalize_clauses(base24 + mcl)
        gt = exact_count_affine_plus_clauses(n24, eqs24, mcl)
        r_sdd, _ = compile_cnf_sdd_spectral(n24, all_cl)
        assert r_sdd.sharp_sat == gt
        r_cat = solve_magic_zh_cat(n24, all_cl, oracle, max_nodes=80000)
        assert (not r_cat.capped) and r_cat.sharp_sat == gt
        r_zx_sdd = solve_zx_peel_sdd(n24, all_cl)
        assert r_zx_sdd.sharp_sat == gt
        r_zx_swap = solve_zx_peel_swap_cut(n24, all_cl, swap_cache)
        assert r_zx_swap.sharp_sat == gt
        print(
            f"{t:>2} | {gt:>5} | "
            f"{r_sdd.peak_sdd:>4}/{r_sdd.peak_ddnnf:>4}/{r_sdd.ops:>6}/{r_sdd.time_ms:>5.1f} | "
            f"{r_cat.nodes:>5}/{r_cat.ops:>8}/{r_cat.time_ms:>6.1f} | "
            f"k={r_zx_sdd.k_free:>1}/{r_zx_sdd.peak_sdd:>3}/{r_zx_sdd.ops:>4}/{r_zx_sdd.total_ms:>4.1f} | "
            f"k={r_zx_swap.k_eff:>1}/{r_zx_swap.sum_branch_rank:>2}/{r_zx_swap.kappa:>4.1f}x/{r_zx_swap.time_ms:>4.1f}"
        )
        scaling24.append({
            "n": n24, "t": t, "exact_sat": gt,
            "pure_sdd": r_sdd.__dict__,
            "magic_zh_cat": r_cat.__dict__,
            "zx_peel_sdd": r_zx_sdd.__dict__,
            "zx_peel_swap": {k_: v_ for k_, v_ in r_zx_swap.__dict__.items() if k_ != "per_j_summary"},
        })

    # UNSAT Tseitin-Expander V=12 (n=18) + t=8, 16 Magic: instant 0-node Clifford collapse!
    print("\n--- UNSAT Tseitin-Expander V=12 (n=18) + t Magic (instant Clifford collapse check) ---")
    edges18u = generate_random_3regular_graph(12, seed=29)
    n18u, base18u, _ = generate_tseitin_from_edges(12, edges18u, seed=29, unsat=True)
    unsat_checks = []
    for t in (8, 16):
        mcl = add_random_magic_clauses(n18u, base18u, t, seed=2999 + t)
        all_cl = canonicalize_clauses(base18u + mcl)
        gt = bruteforce_sharp_sat_bitset(n18u, all_cl)
        assert gt == 0
        r_sdd, _ = compile_cnf_sdd_spectral(n18u, all_cl)
        r_cat = solve_magic_zh_cat(n18u, all_cl, oracle)
        r_swap = solve_raw_k4_swap_cut(n18u, all_cl, swap_cache, use_sdd_caching=False)
        r_zx_sdd = solve_zx_peel_sdd(n18u, all_cl)
        r_zx_swap = solve_zx_peel_swap_cut(n18u, all_cl, swap_cache)
        assert r_sdd.sharp_sat == 0 == r_cat.sharp_sat == r_swap.sharp_sat == r_zx_sdd.sharp_sat == r_zx_swap.sharp_sat
        print(
            f"  UNSAT Tseitin-Exp(18)+t={t:<2}: Pure SDD pk={r_sdd.peak_sdd} ({r_sdd.time_ms:.1f}ms) | "
            f"Pure SWAP ops={r_swap.total_ops} kap={r_swap.kappa:.1f}x ({r_swap.time_ms:.1f}ms) | "
            f"ZX+SDD/SWAP pk=0 ({r_zx_sdd.total_ms:.2f}ms) [INSTANT COLLAPSE]"
        )
        unsat_checks.append({
            "n": n18u, "t": t, "exact_sat": 0,
            "pure_sdd_peak": r_sdd.peak_sdd, "pure_sdd_ops": r_sdd.ops, "pure_sdd_ms": round(r_sdd.time_ms, 2),
            "pure_swap_ops": r_swap.total_ops, "pure_swap_kappa": round(r_swap.kappa, 2), "pure_swap_ms": round(r_swap.time_ms, 2),
            "zx_sdd_ms": round(r_zx_sdd.total_ms, 2), "zx_swap_ms": round(r_zx_swap.time_ms, 2),
        })

    return {"mixed_runs": records, "scaling_n24": scaling24, "unsat_checks": unsat_checks}


# ============================================================================
# PART 2: PURE NON-CLIFFORD WORLD — DIAMOND-3SAT (n=8..16), PC3-MUS, GROTZSCH
# ============================================================================

def run_part2(oracle: AffineOracle, swap_cache: SwapFactorCache) -> Dict[str, Any]:
    print("\n" + "=" * 124)
    print("PART 2: PURE NON-CLIFFORD WORLD — Diamond-3SAT (n=8,10,12,14,16; SAT & UNSAT) + PC3-MUS + Grotzsch M4")
    print("=" * 124)

    diamond_records: List[Dict[str, Any]] = []
    print(
        f"{'Instance':<22} | {'#SAT':>4} | {'SDD pre->pk/dd (ops/ms)':>25} | "
        f"{'SWAP-K4 lam (pk/sum/4^l)':>25} | {'K4 tmem/ops/ms':>19} | {'K4 kappa':>9} | "
        f"{'K6 sum/kap':>14} | {'CatX (nd/ms)':>13}"
    )
    print("-" * 150)

    for n in (8, 10, 12, 14, 16):
        need = 3
        sats, unsats = find_diamond_instances(n, need_sat=need, need_unsat=need)
        for status, lst in (("SAT", sats), ("UNSAT", unsats)):
            for idx, (seed, cls, gt) in enumerate(lst):
                name = f"Diam n={n:<2} {status:<5} s={seed}"
                # Check whether ZX-Peel extracts any accidental Clifford/ortho equations
                peel = zx_peel_formula(n, cls)

                # (1) Pure SDD / d-DNNF
                r_sdd, vtree = compile_cnf_sdd_spectral(n, cls)
                assert r_sdd.sharp_sat == gt

                # (2) Root-cut K_4 SWAP-Cut with SDD component caching (on SAME spectral vtree order!)
                lam, _, b2, b3 = _choose_k4_sizes(n)
                lord = [v - 1 for v in vtree.leaf_order()]
                quads = (lord[0:lam], lord[lam : 2 * lam], lord[2 * lam : 2 * lam + b2], lord[2 * lam + b2 :])
                r_k4 = solve_raw_k4_swap_cut(
                    n, cls, swap_cache, custom_quads=quads,
                    use_sdd_caching=True, verify_both_merges=(n <= 12 and idx == 0),
                )
                assert r_k4.sharp_sat == gt

                # (3) K_6 (3 crossings) for n = 8, 10, 12 (first instance of each status)
                r_k6 = None
                if idx == 0 and n in (8, 10, 12):
                    k6_sz = (1, 1, 1, 2, 2, 1) if n == 8 else ((2, 2, 2, 2, 1, 1) if n == 10 else (2, 2, 2, 2, 2, 2))
                    r_k6 = solve_raw_k6_swap_cut(n, cls, swap_cache, k6_sz)
                    assert r_k6.sharp_sat == gt

                # (4) Magic-ZH-Cat (XOR-Contract)
                r_cat = solve_magic_zh_cat(n, cls, oracle)
                assert (not r_cat.capped) and r_cat.sharp_sat == gt

                k6_str = f"{r_k6.sum_branch_rank}/{r_k6.kappa:.1f}x" if r_k6 else "—"
                print(
                    f"{name:<22} | {gt:>4} | "
                    f"{r_sdd.pre_root_peak_sdd:>3}->{r_sdd.peak_sdd:>3}/{r_sdd.peak_ddnnf:>3} ({r_sdd.ops:>5}/{r_sdd.time_ms:>4.1f}) | "
                    f"l={r_k4.lam} ({r_k4.peak_branch_rank:>2}/{r_k4.sum_branch_rank:>2}/{r_k4.naive_swap_rank:>3})        | "
                    f"{r_k4.peak_tensor_entries:>5}/{r_k4.total_ops:>7}/{r_k4.time_ms:>4.1f} | "
                    f"{r_k4.kappa:>8.1f}x | {k6_str:>14} | {r_cat.nodes:>4}/{r_cat.time_ms:>6.1f}"
                )
                diamond_records.append({
                    "name": name, "n": n, "status": status, "seed": seed, "exact_sat": gt,
                    "peel_rank_E": peel.extracted_rank_E,
                    "sdd": r_sdd.__dict__,
                    "swap_k4": {k_: v_ for k_, v_ in r_k4.__dict__.items() if k_ != "per_j_summary"},
                    "swap_k4_per_j": r_k4.per_j_summary,
                    "swap_k6": ({k_: v_ for k_, v_ in r_k6.__dict__.items() if k_ != "per_j_summary"} if r_k6 else None),
                    "magic_zh_cat": r_cat.__dict__,
                })

    # Structured non-Clifford benchmarks: PC3-MUS & Grotzsch M4
    print("\n--- Structured Non-Clifford Benchmarks: PC3-MUS (10v) & Grotzsch M4 (33v) ---")
    structured_records: List[Dict[str, Any]] = []

    n_pc3, cl_pc3_u = canonical_pc3_mus()
    cl_pc3_s = cl_pc3_u[:-1]
    n_g, cl_g_u, edges_g_u = generate_grotzsch_3col(remove_edge=False)
    _, cl_g_s, edges_g_s = generate_grotzsch_3col(remove_edge=True)

    # Exact brute force for all 4 structured benchmarks (2^10 for PC3-MUS, 3^11=177,147 for Grotzsch!)
    gt_pc3_u = bruteforce_sharp_sat_bitset(n_pc3, cl_pc3_u)
    gt_pc3_s = bruteforce_sharp_sat_bitset(n_pc3, cl_pc3_s)
    gt_g_u = exact_count_grotzsch_3col(edges_g_u)
    gt_g_s = exact_count_grotzsch_3col(edges_g_s)
    assert gt_pc3_u == 0 and gt_pc3_s > 0 and gt_g_u == 0 and gt_g_s == 30

    # Custom vertex-aligned spectral quads for Grotzsch (11 vertices x 3 color vars = 33 vars):
    # Q0 = v0 (3 vars, lam=3), Q1 = v1 (3 vars, lam=3), Q2 = v2..v5 (12 vars), Q3 = v6..v10 (15 vars)
    grotzsch_quads = (
        [0, 1, 2],
        [3, 4, 5],
        list(range(6, 18)),
        list(range(18, 33)),
    )

    for bname, nv, cls, gt, cquads, do_k6 in [
        ("PC3-MUS (10v UNSAT)", n_pc3, cl_pc3_u, gt_pc3_u, None, True),
        ("PC3-MUS-1cl (10v SAT)", n_pc3, cl_pc3_s, gt_pc3_s, None, True),
        ("Grotzsch M4 (33v UNSAT)", n_g, cl_g_u, gt_g_u, grotzsch_quads, False),
        ("Grotzsch-e (33v SAT)", n_g, cl_g_s, gt_g_s, grotzsch_quads, False),
    ]:
        peel = zx_peel_formula(nv, cls)
        r_sdd, vtree = compile_cnf_sdd_spectral(nv, cls)
        assert r_sdd.sharp_sat == gt

        if cquads is None:
            lam, _, b2, b3 = _choose_k4_sizes(nv)
            lord = [v - 1 for v in vtree.leaf_order()]
            cquads = (lord[0:lam], lord[lam : 2 * lam], lord[2 * lam : 2 * lam + b2], lord[2 * lam + b2 :])

        r_k4 = solve_raw_k4_swap_cut(nv, cls, swap_cache, custom_quads=cquads, use_sdd_caching=True, verify_both_merges=(nv <= 12))
        assert r_k4.sharp_sat == gt

        r_k6 = None
        if do_k6:
            r_k6 = solve_raw_k6_swap_cut(nv, cls, swap_cache, (2, 2, 2, 2, 1, 1))
            assert r_k6.sharp_sat == gt

        r_cat = solve_magic_zh_cat(nv, cls, oracle)
        assert (not r_cat.capped) and r_cat.sharp_sat == gt

        k6_str = f"{r_k6.sum_branch_rank}/{r_k6.kappa:.1f}x" if r_k6 else "—"
        print(
            f"{bname:<22} | {gt:>4} | "
            f"{r_sdd.pre_root_peak_sdd:>3}->{r_sdd.peak_sdd:>3}/{r_sdd.peak_ddnnf:>3} ({r_sdd.ops:>5}/{r_sdd.time_ms:>4.1f}) | "
            f"l={r_k4.lam} ({r_k4.peak_branch_rank:>2}/{r_k4.sum_branch_rank:>2}/{r_k4.naive_swap_rank:>3})        | "
            f"{r_k4.peak_tensor_entries:>5}/{r_k4.total_ops:>7}/{r_k4.time_ms:>4.1f} | "
            f"{r_k4.kappa:>8.1f}x | {k6_str:>14} | {r_cat.nodes:>4}/{r_cat.time_ms:>6.1f}"
        )
        structured_records.append({
            "name": bname, "n": nv, "m": len(cls), "exact_sat": gt,
            "peel_rank_E": peel.extracted_rank_E,
            "sdd": r_sdd.__dict__,
            "swap_k4": {k_: v_ for k_, v_ in r_k4.__dict__.items() if k_ != "per_j_summary"},
            "swap_k4_per_j": r_k4.per_j_summary,
            "swap_k6": ({k_: v_ for k_, v_ in r_k6.__dict__.items() if k_ != "per_j_summary"} if r_k6 else None),
            "magic_zh_cat": r_cat.__dict__,
        })

    # Print SDD component caching & per-j ghost cancellation profile for signature instances
    print("\n--- Signature Per-j Ghost Cancellation & SDD Caching Profiles (K_4 SWAP-Cut) ---")
    sig_items = [r for r in diamond_records if r["n"] == 16 and r["status"] == "UNSAT"][:1] + structured_records
    for r in sig_items:
        sk = r["swap_k4"]
        tot_lookups = sk["sdd_cache_hits"] + sk["sdd_cache_misses"]
        hit_pct = (100.0 * sk["sdd_cache_hits"] / tot_lookups) if tot_lookups > 0 else 0.0
        pj = ", ".join(f"O_{j}({m[0]}:rk={rk})={val}" for j, m, rk, val in r["swap_k4_per_j"])
        print(
            f"  {r['name']:<24}: SDD_cache_pk={sk['peak_sdd_cache']:>2} "
            f"(hits={sk['sdd_cache_hits']}/{tot_lookups}, {hit_pct:5.1f}%) | "
            f"kap={sk['kappa']:>5.1f}x | {pj} => {r['exact_sat']}"
        )

    return {"diamond": diamond_records, "structured": structured_records}


# ============================================================================
# PART 3: EXACT TRANSITION LAW — MAGIC DENSITY t/n & SCALING EXPONENTS
# ============================================================================

def run_part3(
    oracle: AffineOracle, swap_cache: SwapFactorCache, part2_data: Dict[str, Any]
) -> Dict[str, Any]:
    print("\n" + "=" * 124)
    print("PART 3: EXACT TRANSITION LAW — CLIFFORD-TO-MAGIC PHASE TRANSITION & DIAMOND-3SAT SCALING EXPONENTS")
    print("=" * 124)

    # 3A: Replacement Sweep at n=15 (V=10) and n=18 (V=12): Tseitin-Expander -> pure Magic 3-CNF
    sweep_records: List[Dict[str, Any]] = []
    for n_sw, V_sw, seed_sw, schedule in [
        (15, 10, 101, [(0, 0), (0, 8), (2, 0), (4, 0), (6, 0), (8, 0), (10, 0), (10, 20)]),
        (18, 12, 203, [(0, 0), (0, 12), (2, 0), (4, 0), (6, 0), (8, 0), (10, 0), (12, 0), (12, 24)]),
    ]:
        edges_sw = generate_random_3regular_graph(V_sw, seed=seed_sw)
        inc: Dict[int, List[int]] = defaultdict(list)
        for idx, (u, v) in enumerate(edges_sw, start=1):
            inc[u].append(idx)
            inc[v].append(idx)
        rng_ch = random.Random(seed_sw + 1000)
        charges = [rng_ch.randint(0, 1) for _ in range(V_sw)]
        if sum(charges) % 2 == 1:
            charges[0] ^= 1

        xor_blocks: List[List[Clause]] = []
        for v in range(V_sw):
            evars = inc[v]
            rhs = charges[v]
            blk = []
            for bits in itertools.product((0, 1), repeat=3):
                if (sum(bits) % 2) != rhs:
                    blk.append(tuple(-evars[i] if bits[i] == 1 else evars[i] for i in range(3)))
            xor_blocks.append(blk)

        print(f"\n--- 3A: Clifford-to-Magic Replacement Phase Transition (n={n_sw}, V={V_sw}, Expander -> Pure Magic) ---")
        print(
            f"{'DropXOR':>7} | {'t_mag':>5} | {'t/n':>5} | {'rk(E)/n':>7} | {'k_free':>6} | {'#SAT':>5} | "
            f"{'PureSDD pk/ops':>15} | {'CatX nd/ops':>14} | {'ZX+SDD pk/ops':>15} | "
            f"{'ZX+SWAP rk/ops/kap':>22} | {'Winner (ops)'}"
        )
        print("-" * 145)

        for drop_r, extra_m in schedule:
            kept_cl = [cl for bi in range(drop_r, V_sw) for cl in xor_blocks[bi]]
            t_mag = 4 * drop_r + extra_m
            magic_cl = add_random_magic_clauses(n_sw, kept_cl, t_mag, seed=5000 + n_sw * 13 + drop_r * 37 + extra_m)
            all_cl = canonicalize_clauses(kept_cl + magic_cl)
            gt = bruteforce_sharp_sat_bitset(n_sw, all_cl)

            peel = zx_peel_formula(n_sw, all_cl)
            r_sdd, _ = compile_cnf_sdd_spectral(n_sw, all_cl)
            r_cat = solve_magic_zh_cat(n_sw, all_cl, oracle)
            r_zx_sdd = solve_zx_peel_sdd(n_sw, all_cl)
            r_zx_swap = solve_zx_peel_swap_cut(n_sw, all_cl, swap_cache)

            assert r_sdd.sharp_sat == gt == r_cat.sharp_sat == r_zx_sdd.sharp_sat == r_zx_swap.sharp_sat

            ops_map = {
                "Pure-SDD": r_sdd.ops,
                "Magic-ZH-Cat": r_cat.ops,
                "ZX+SDD": r_zx_sdd.ops,
                "ZX+SWAP": r_zx_swap.total_ops,
            }
            winner = min(ops_map, key=lambda k_: ops_map[k_])
            rk_ratio = peel.extracted_rank_E / n_sw

            print(
                f"{drop_r:>3}/{V_sw:<3} | {t_mag:>5} | {t_mag/n_sw:>5.2f} | {rk_ratio:>7.2f} | {peel.total_free_vars:>6} | {gt:>5} | "
                f"{r_sdd.peak_sdd:>4}/{r_sdd.ops:>10} | {r_cat.nodes:>4}/{r_cat.ops:>9} | "
                f"{r_zx_sdd.peak_sdd:>4}/{r_zx_sdd.ops:>10} | "
                f"{r_zx_swap.sum_branch_rank:>2}/{r_zx_swap.total_ops:>8}/{r_zx_swap.kappa:>6.1f}x | {winner}"
            )
            sweep_records.append({
                "n": n_sw, "V": V_sw,
                "drop_xor": drop_r, "kept_xor": V_sw - drop_r, "t_magic": t_mag,
                "t_over_n": round(t_mag / n_sw, 3),
                "extracted_rank_E": peel.extracted_rank_E, "rank_E_over_n": round(rk_ratio, 3),
                "k_free": peel.total_free_vars, "exact_sat": gt,
                "pure_sdd_peak": r_sdd.peak_sdd, "pure_sdd_ops": r_sdd.ops, "pure_sdd_ms": round(r_sdd.time_ms, 2),
                "catx_nodes": r_cat.nodes, "catx_ops": r_cat.ops, "catx_ms": round(r_cat.time_ms, 2),
                "zx_sdd_peak": r_zx_sdd.peak_sdd, "zx_sdd_ops": r_zx_sdd.ops, "zx_sdd_ms": round(r_zx_sdd.total_ms, 2),
                "zx_swap_peak_rk": r_zx_swap.peak_branch_rank, "zx_swap_sum_rk": r_zx_swap.sum_branch_rank,
                "zx_swap_ops": r_zx_swap.total_ops, "zx_swap_kappa": round(r_zx_swap.kappa, 2),
                "zx_swap_ms": round(r_zx_swap.time_ms, 2),
                "winner_ops": winner,
            })

    # 3B: Exact OLS Scaling Law on Diamond-3SAT (n = 8, 10, 12, 14, 16)
    print("\n--- 3B: Exact Scaling Exponents on Pure Diamond-3SAT (n = 8..16, mean across SAT+UNSAT) ---")
    by_n: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for rec in part2_data["diamond"]:
        by_n[rec["n"]].append(rec)

    ns = sorted(by_n.keys())
    sdd_pks, dd_pks, sdd_ops = [], [], []
    k4_pk_rks, k4_sum_rks, k4_tmems, k4_ops, k4_kappas = [], [], [], [], []
    catx_nds, catx_ops = [], []

    print(
        f"{'n':>2} | {'SDD pk':>7} {'dDNNF pk':>8} {'SDD ops':>8} | "
        f"{'K4 pk_rk':>8} {'K4 sum_rk':>9} {'K4 tmem':>8} {'K4 ops':>9} {'K4 kappa':>9} | "
        f"{'CatX nd':>7} {'CatX ops':>9}"
    )
    print("-" * 112)
    per_n_means = []
    for n in ns:
        lst = by_n[n]
        m_sdd_pk = statistics.mean(r["sdd"]["peak_sdd"] for r in lst)
        m_dd_pk = statistics.mean(r["sdd"]["peak_ddnnf"] for r in lst)
        m_sdd_op = statistics.mean(r["sdd"]["ops"] for r in lst)
        m_k4_pr = statistics.mean(r["swap_k4"]["peak_branch_rank"] for r in lst)
        m_k4_sr = statistics.mean(r["swap_k4"]["sum_branch_rank"] for r in lst)
        m_k4_tm = statistics.mean(r["swap_k4"]["peak_tensor_entries"] for r in lst)
        m_k4_op = statistics.mean(r["swap_k4"]["total_ops"] for r in lst)
        m_k4_kp = statistics.mean(r["swap_k4"]["kappa"] for r in lst)
        m_cat_n = statistics.mean(r["magic_zh_cat"]["nodes"] for r in lst)
        m_cat_o = statistics.mean(r["magic_zh_cat"]["ops"] for r in lst)

        sdd_pks.append(m_sdd_pk); dd_pks.append(m_dd_pk); sdd_ops.append(m_sdd_op)
        k4_pk_rks.append(m_k4_pr); k4_sum_rks.append(m_k4_sr); k4_tmems.append(m_k4_tm)
        k4_ops.append(m_k4_op); k4_kappas.append(m_k4_kp)
        catx_nds.append(m_cat_n); catx_ops.append(m_cat_o)

        print(
            f"{n:>2} | {m_sdd_pk:>7.1f} {m_dd_pk:>8.1f} {m_sdd_op:>8.0f} | "
            f"{m_k4_pr:>8.1f} {m_k4_sr:>9.1f} {m_k4_tm:>8.0f} {m_k4_op:>9.0f} {m_k4_kp:>8.1f}x | "
            f"{m_cat_n:>7.1f} {m_cat_o:>9.0f}"
        )
        per_n_means.append({
            "n": n, "sdd_peak": round(m_sdd_pk, 2), "ddnnf_peak": round(m_dd_pk, 2), "sdd_ops": round(m_sdd_op, 1),
            "k4_peak_rank": round(m_k4_pr, 2), "k4_sum_rank": round(m_k4_sr, 2),
            "k4_peak_tmem": round(m_k4_tm, 1), "k4_ops": round(m_k4_op, 1), "k4_kappa": round(m_k4_kp, 2),
            "catx_nodes": round(m_cat_n, 2), "catx_ops": round(m_cat_o, 1),
        })

    exponents = {}
    for label, vals in [
        ("SDD peak nodes", sdd_pks),
        ("d-DNNF peak nodes", dd_pks),
        ("SDD ops", sdd_ops),
        ("SWAP-K4 peak single-branch rank", k4_pk_rks),
        ("SWAP-K4 sum of branch ranks", k4_sum_rks),
        ("SWAP-K4 peak tensor memory", k4_tmems),
        ("SWAP-K4 total ops", k4_ops),
        ("Magic-ZH-Cat(XOR) nodes", catx_nds),
        ("Magic-ZH-Cat(XOR) ops", catx_ops),
    ]:
        beta, r2 = fit_log2_slope(ns, vals)
        exponents[label] = {"beta": round(beta, 4), "base": round(2 ** beta, 4), "r2": round(r2, 4)}
        print(f"  {label:<34}: ~ 2^({beta:.4f} * n)  [base = {2**beta:.4f}^n, R^2 = {r2:.4f}]")

    return {"replacement_sweep": sweep_records, "diamond_means": per_n_means, "exponents": exponents}


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main() -> None:
    t_start = time.perf_counter()

    # Startup self-check: bitset brute force == loop brute force on PC3-MUS & Diamond n=8
    n_p, cl_p = canonical_pc3_mus()
    assert bruteforce_sharp_sat_bitset(n_p, cl_p) == bruteforce_sharp_sat_loop(n_p, cl_p) == 0
    assert bruteforce_sharp_sat_bitset(n_p, cl_p[:-1]) == bruteforce_sharp_sat_loop(n_p, cl_p[:-1])
    cl_d8 = generate_diamond_3sat(8, seed=1)
    assert bruteforce_sharp_sat_bitset(8, cl_d8) == bruteforce_sharp_sat_loop(8, cl_d8)

    oracle = AffineOracle()
    swap_cache = SwapFactorCache(max_lam=4)

    p1 = run_part1(oracle, swap_cache)
    p2 = run_part2(oracle, swap_cache)
    p3 = run_part3(oracle, swap_cache, p2)

    elapsed = time.perf_counter() - t_start
    total_verified = (
        len(p1["mixed_runs"]) + len(p1["scaling_n24"]) + len(p1["unsat_checks"])
        + len(p2["diamond"]) + len(p2["structured"])
        + len(p3["replacement_sweep"])
    )
    print("\n" + "=" * 124)
    print(f"ALL {total_verified}/{total_verified} INSTANCES 100% EXACTLY VERIFIED (#SAT MATCH TO THE LAST UNIT) IN {elapsed:.2f}s")
    print("=" * 124)

    out_path = os.path.join(BASE_DIR, "results.json")
    payload = {
        "track": 60,
        "hypothesis": "G36",
        "title": "Cocktail 3: SWAP = I - 2*singlet (T55) (x) SDD/d-DNNF (T41) (x) Magic-ZH/ZX-Pivot (T37)",
        "elapsed_sec": round(elapsed, 2),
        "total_verified_instances": total_verified,
        "part1": p1,
        "part2": p2,
        "part3": p3,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved raw results to: {out_path}")


if __name__ == "__main__":
    main()
