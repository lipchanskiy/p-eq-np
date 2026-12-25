#!/usr/bin/env python3
"""
Track 41: Reverse Component-Wise Assembly of Results (Hypothesis G17)
  Part 1: Canonical Knowledge Compilation — SDD (Darwiche 2011) / d-DNNF vs Linear ROBDD
  Part 2: Walsh-Hadamard Spectral Decomposition / Goldreich-Levin & Matsui Linear Bias
  Part 3: Progressive Easy-to-Hard Component-Wise Input Recovery from Output

Pure Python 3 standard library only. 100% exact verification on all benchmarks:
  - #SAT(SDD-spectral) == #SAT(SDD-linear) == #SAT(ROBDD) == #SAT(bruteforce) for n <= 14
  - Exact model verification for every SAT instance and CDCL cross-check for n = 16
  - Exact Parseval identity assertion (|sum f_hat(S)^2 - 1| < 1e-11) on every FWHT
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
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# Reuse workspace generators
WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(WORKSPACE_ROOT, "02_logic_and_synthesis", "evo_beyond_resolution"))
sys.path.insert(0, os.path.join(WORKSPACE_ROOT, "03_structure_crypto_planarity", "unified_hybrid_solver"))

import diamond_bench as db
import benchmarks as uhs_bench

Clause = Tuple[int, ...]


# ============================================================================
# 0. BENCHMARK GENERATORS (Tseitin-Prism, Tseitin-Expander, PHP, PC3-MUS, etc.)
# ============================================================================

def xor_to_cnf(vars_list: Sequence[int], rhs: int) -> List[Clause]:
    k = len(vars_list)
    clauses: List[Clause] = []
    for bits in itertools.product((0, 1), repeat=k):
        if sum(bits) % 2 != (rhs % 2):
            cl = tuple(-vars_list[i] if bits[i] == 1 else vars_list[i] for i in range(k))
            clauses.append(cl)
    return clauses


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


def generate_tseitin_from_edges(
    num_vertices: int,
    edges: Sequence[Tuple[int, int]],
    seed: int = 42,
    unsat: bool = True,
) -> Tuple[int, List[Clause]]:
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
        clauses.extend(xor_to_cnf(incident[v], charges[v]))
    return len(edges), db.canonicalize_clauses(clauses)


def generate_tseitin_prism(num_vertices: int, seed: int = 42, unsat: bool = True) -> Tuple[int, List[Clause]]:
    edges = generate_3regular_prism_graph(num_vertices)
    return generate_tseitin_from_edges(num_vertices, edges, seed=seed, unsat=unsat)


def generate_tseitin_expander(num_vertices: int, seed: int = 42, unsat: bool = True) -> Tuple[int, List[Clause]]:
    edges = db.generate_random_3regular_graph(num_vertices, seed)
    return generate_tseitin_from_edges(num_vertices, edges, seed=seed, unsat=unsat)


def canonical_pc3_mus() -> Tuple[int, List[Clause]]:
    """Canonical Track 1 PC3-MUS (10 vars, 19 clauses, UNSAT, 1-indexed)."""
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
    clauses: List[Clause] = []
    for cl in raw:
        clauses.append(tuple((v + 1) if pos else -(v + 1) for v, pos in cl))
    return 10, db.canonicalize_clauses(clauses)


def bruteforce_count_cnf(n_vars: int, clauses: Sequence[Clause]) -> int:
    """Exact #SAT by brute force for n <= 16."""
    assert n_vars <= 18
    # Pre-encode clauses as (pos_mask, neg_mask)
    masks = []
    for cl in clauses:
        pm = 0
        nm = 0
        for lit in cl:
            bit = 1 << (abs(lit) - 1)
            if lit > 0:
                pm |= bit
            else:
                nm |= bit
        masks.append((pm, nm))
    cnt = 0
    for x in range(1 << n_vars):
        ok = True
        for pm, nm in masks:
            if ((x & pm) == 0) and (((~x) & nm) == 0):
                ok = False
                break
        if ok:
            cnt += 1
    return cnt


# ============================================================================
# 1. PRIMAL GRAPH & SPECTRAL + KERNIGHAN-LIN VTREE / ORDERING BUILDER
# ============================================================================

def build_primal_graph(n_vars: int, clauses: Sequence[Clause]) -> Dict[int, Dict[int, float]]:
    adj: Dict[int, Dict[int, float]] = {v: defaultdict(float) for v in range(1, n_vars + 1)}
    for cl in clauses:
        vs = sorted({abs(l) for l in cl})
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
    """
    Balanced bipartition of `nodes` minimizing weighted cut via:
      1) Connected component splitting (if disconnected);
      2) Fiedler eigenvector (deflated power iteration on (d_max+1)*I - L);
      3) Kernighan-Lin 1-swap local refinement.
    """
    n = len(nodes)
    if n <= 1:
        return list(nodes), []
    if n == 2:
        return [nodes[0]], [nodes[1]]

    node_set = set(nodes)
    # 1. Connected components check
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

    # 2. Fiedler vector via deflated power iteration on M = (d_max + 1)*I - L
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

    # 3. Kernighan-Lin 1-swap local refinement (preserves exact balance)
    for _ in range(15):
        # Compute D[i] = external_cost - internal_cost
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
        # Weight lookup
        w_map = [dict(nbrs[i]) for i in range(n)]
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


# ============================================================================
# 2. VTREE & CANONICAL SDD ENGINE (DARWICHE 2011)
# ============================================================================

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


def build_right_linear_vtree(var_order: Sequence[int]) -> VtreeNode:
    assert len(var_order) >= 1
    if len(var_order) == 1:
        return VtreeNode(var=var_order[0])
    cur = VtreeNode(var=var_order[-1])
    for v in reversed(var_order[:-1]):
        cur = VtreeNode(left=VtreeNode(var=v), right=cur)
    return cur


def build_balanced_vtree(var_order: Sequence[int]) -> VtreeNode:
    n = len(var_order)
    assert n >= 1
    if n == 1:
        return VtreeNode(var=var_order[0])
    mid = n // 2
    return VtreeNode(
        left=build_balanced_vtree(var_order[:mid]),
        right=build_balanced_vtree(var_order[mid:]),
    )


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
    """
    Canonical Compressed & Trimmed Sentential Decision Diagram (Darwiche 2011).
    - Node 0: FALSE, Node 1: TRUE.
    - Literals: pre-allocated per variable (leaf vtree nodes).
    - Decomposition nodes: unique-tabled (vid, sorted_tuple_of_(prime, sub)),
      compressed (distinct subs) and trimmed.
    - O(|SDD|) exact #SAT model counting and O(n) SAT model extraction.
    """

    def __init__(self, root: VtreeNode) -> None:
        self.root = root
        self.vnodes: List[VtreeNode] = []
        self.leaf_vid: Dict[int, int] = {}
        self.postorder: List[int] = []
        self._init_vtree(root)
        self.n_vars = root.size

        # Node storage
        # kind: 0 = CONST, 1 = LIT, 2 = DECOMP
        self.node_kind: List[int] = [0, 0]
        self.node_vtree: List[int] = [-1, -1]
        self.node_lit: List[int] = [0, 0]
        self.node_elems: List[Tuple[Tuple[int, int], ...]] = [(), ()]
        self.neg_cache: List[int] = [1, 0]

        self.unique_decomp: Dict[Tuple[int, Tuple[Tuple[int, int], ...]], int] = {}
        self.and_cache: Dict[Tuple[int, int], int] = {}
        self.or_cache: Dict[Tuple[int, int], int] = {}

        # Pre-allocate literals for every variable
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

        # Precompute O(1) LCA table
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

    def is_sub(self, u_vid: int, w_vid: int) -> bool:
        return self.tin[w_vid] <= self.tin[u_vid] and self.tout[u_vid] <= self.tout[w_vid]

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
        # Step 1: Compress (merge primes sharing the same sub)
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
            if len(plist) == 1:
                mp = plist[0]
            else:
                mp = plist[0]
                for q in plist[1:]:
                    mp = self.or_(mp, q)
            compressed.append((mp, s))

        # Step 2: Trim
        k = len(compressed)
        if k == 1:
            # Prime must be TRUE (partition of TRUE)
            return compressed[0][1]
        if k == 2:
            (p0, s0), (p1, s1) = compressed
            if s0 == 1 and s1 == 0:
                return p0
            if s0 == 0 and s1 == 1:
                return p1

        # Step 3: Canonicalize & Unique Table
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
                # Distinct literals of same variable => contradiction
                res = 0
            else:
                pairs: List[Tuple[int, int]] = []
                ea = self.node_elems[a]
                eb = self.node_elems[b]
                for p, s in ea:
                    for q, r in eb:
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
                ea = self.node_elems[a]
                eb = self.node_elems[b]
                for p, s in ea:
                    for q, r in eb:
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
        for lit in cl:
            res = self.or_(res, self.lit(lit))
        return res

    def reachable_stats(self, roots: Sequence[int]) -> Tuple[int, int, int, int]:
        """
        Return (decomp_nodes, effective_nodes, total_elements, ddnnf_nodes) reachable from roots.
        - decomp_nodes: number of reachable Decomp decision nodes (full partition SDD).
        - effective_nodes: decomp_nodes + distinct literal nodes appearing as roots or subs
          (excludes leaf-label primes of leaf-left decomp nodes). By Darwiche (2011),
          on a right-linear vtree, effective_nodes == ROBDD_nodes EXACTLY!
        - total_elements: Darwiche's canonical SDD size = sum of |elements| over Decomp nodes.
        - ddnnf_nodes: live d-DNNF projection (reachable Decomp + non-prime Lit nodes following
          ONLY non-FALSE branches s != 0 — still supports exact O(|d-DNNF|) #SAT & SAT!).
        """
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

        # Live d-DNNF projection (skip dead (p, FALSE) branches)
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
        """Exact #SAT in O(|SDD|) time via memoized bottom-up evaluation."""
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
                if p == 1:
                    cp = 1 << sL
                else:
                    cp = mc_own(p) << (sL - self.vsize[self.node_vtree[p]])
                if s == 1:
                    cs = 1 << sR
                else:
                    cs = mc_own(s) << (sR - self.vsize[self.node_vtree[s]])
                total += cp * cs
            memo_own[u] = total
            return total

        own = mc_own(root_node)
        return own << (self.n_vars - self.vsize[self.node_vtree[root_node]])

    def extract_model(self, root_node: int) -> Optional[Dict[int, bool]]:
        """Extract one satisfying assignment in O(n) time (verified exact)."""
        if root_node == 0:
            return None
        model: Dict[int, bool] = {v: False for v in self.leaf_vid}

        def assign(u: int) -> None:
            if u <= 1:
                return
            k = self.node_kind[u]
            if k == 1:
                lit = self.node_lit[u]
                model[abs(lit)] = (lit > 0)
                return
            for p, s in self.node_elems[u]:
                if s != 0:
                    assign(p)
                    assign(s)
                    return
            raise RuntimeError("Non-FALSE SDD node has all FALSE subs!")

        assign(root_node)
        return model

    def forced_variables(self, root_node: int) -> Dict[int, int]:
        """Return dict {var: 0|1} of all variables uniquely forced by root_node."""
        if root_node == 0:
            return {}
        forced: Dict[int, int] = {}
        for var in sorted(self.leaf_vid):
            if self.and_(root_node, self.neg_lit[var]) == 0:
                forced[var] = 1
            elif self.and_(root_node, self.pos_lit[var]) == 0:
                forced[var] = 0
        return forced


# ============================================================================
# 3. CLASSIC REDUCED ORDERED BDD (ROBDD) ENGINE (INDEPENDENT CROSS-CHECK)
# ============================================================================

class ROBDDManager:
    """
    Independent textbook ROBDD engine for 100% cross-verification against SDD
    and direct ROBDD vs SDD comparison.
    Node 0 = FALSE, Node 1 = TRUE, Node >= 2 = (level, lo, hi).
    """

    def __init__(self, var_order: Sequence[int]) -> None:
        self.var_order = list(var_order)
        self.n_vars = len(var_order)
        self.level_of = {v: i for i, v in enumerate(var_order)}
        self.nodes: List[Tuple[int, int, int]] = [(-1, 0, 0), (-1, 1, 1)]
        self.unique: Dict[Tuple[int, int, int], int] = {}
        self.apply_cache: Dict[Tuple[int, int, int], int] = {}

    def mk(self, lvl: int, lo: int, hi: int) -> int:
        if lo == hi:
            return lo
        key = (lvl, lo, hi)
        nid = self.unique.get(key)
        if nid is None:
            nid = len(self.nodes)
            self.nodes.append(key)
            self.unique[key] = nid
        return nid

    def lit(self, l: int) -> int:
        lvl = self.level_of[abs(l)]
        return self.mk(lvl, 0, 1) if l > 0 else self.mk(lvl, 1, 0)

    def neg(self, u: int) -> int:
        if u == 0:
            return 1
        if u == 1:
            return 0
        key = (2, u, 0)
        res = self.apply_cache.get(key)
        if res is not None:
            return res
        lvl, lo, hi = self.nodes[u]
        res = self.mk(lvl, self.neg(lo), self.neg(hi))
        self.apply_cache[key] = res
        return res

    def apply(self, op: int, a: int, b: int) -> int:
        # op: 0 = AND, 1 = OR, 3 = XOR
        if op == 0:
            if a == 0 or b == 0:
                return 0
            if a == 1:
                return b
            if b == 1:
                return a
            if a == b:
                return a
        elif op == 1:
            if a == 1 or b == 1:
                return 1
            if a == 0:
                return b
            if b == 0:
                return a
            if a == b:
                return a
        else:
            if a == 0:
                return b
            if b == 0:
                return a
            if a == 1:
                return self.neg(b)
            if b == 1:
                return self.neg(a)
            if a == b:
                return 0

        if a > b:
            a, b = b, a
        key = (op, a, b)
        res = self.apply_cache.get(key)
        if res is not None:
            return res

        la, alo, ahi = self.nodes[a]
        lb, blo, bhi = self.nodes[b]
        if la == lb:
            res = self.mk(la, self.apply(op, alo, blo), self.apply(op, ahi, bhi))
        elif la < lb:
            res = self.mk(la, self.apply(op, alo, b), self.apply(op, ahi, b))
        else:
            res = self.mk(lb, self.apply(op, a, blo), self.apply(op, a, bhi))
        self.apply_cache[key] = res
        return res

    def and_(self, a: int, b: int) -> int:
        return self.apply(0, a, b)

    def or_(self, a: int, b: int) -> int:
        return self.apply(1, a, b)

    def xor_(self, a: int, b: int) -> int:
        return self.apply(3, a, b)

    def clause_to_bdd(self, cl: Sequence[int]) -> int:
        res = 0
        for l in cl:
            res = self.or_(res, self.lit(l))
        return res

    def reachable_nodes(self, roots: Sequence[int]) -> int:
        visited: Set[int] = set()
        stack = [r for r in roots if r > 1]
        while stack:
            u = stack.pop()
            if u in visited or u <= 1:
                continue
            visited.add(u)
            _, lo, hi = self.nodes[u]
            if lo > 1 and lo not in visited:
                stack.append(lo)
            if hi > 1 and hi not in visited:
                stack.append(hi)
        return len(visited)

    def model_count(self, root: int) -> int:
        if root == 0:
            return 0
        if root == 1:
            return 1 << self.n_vars
        memo: Dict[int, int] = {}

        def mc(u: int) -> int:
            if u == 0:
                return 0
            if u == 1:
                return 1
            r = memo.get(u)
            if r is not None:
                return r
            lvl, lo, hi = self.nodes[u]
            lo_lvl = self.n_vars if lo <= 1 else self.nodes[lo][0]
            hi_lvl = self.n_vars if hi <= 1 else self.nodes[hi][0]
            c = (mc(lo) << (lo_lvl - lvl - 1)) + (mc(hi) << (hi_lvl - lvl - 1))
            memo[u] = c
            return c

        top_lvl = self.nodes[root][0]
        return mc(root) << top_lvl


# ============================================================================
# 4. BOTTOM-UP COMPONENT ASSEMBLY (CNF & OUTPUT-BIT CIRCUITS)
# ============================================================================

@dataclass
class AssemblyStats:
    method: str
    peak_nodes: int          # peak effective SDD nodes in active forest
    peak_single_nodes: int   # peak effective SDD nodes in single combined diagram
    peak_decomp: int         # peak decomp nodes in active forest
    peak_elems: int          # peak SDD elements (or 2*ROBDD nodes)
    peak_ddnnf: int          # peak live d-DNNF nodes (skipping s==0 dead branches)
    final_nodes: int         # final effective nodes
    final_decomp: int        # final decomp nodes
    final_elems: int         # final SDD elements
    final_ddnnf: int         # final live d-DNNF nodes
    model_count: int
    total_allocated: int
    elapsed_ms: float
    steps: int
    peak_step: int
    trace: List[Dict[str, int]] = field(default_factory=list)


def compile_cnf_sdd_bottom_up(
    n_vars: int,
    clauses: Sequence[Clause],
    vtree: VtreeNode,
    method_name: str,
    record_trace: bool = False,
) -> Tuple[AssemblyStats, SDDManager, int]:
    """
    True bottom-up component assembly guided by the vtree:
      1) Compile each clause independently into a tiny SDD component.
      2) Attach each clause SDD to its lowest covering vtree node `vtree(alpha)`.
      3) Traverse vtree post-order: combine left-subtree SDD and right-subtree SDD
         (O(1) disjoint join!), then conjoin cross-cut clauses attached at that node.
      4) Track exact live forest size, single-diagram size, and remaining #SAT at every step.
    """
    t0 = time.perf_counter()
    mgr = SDDManager(vtree)
    attached: Dict[int, List[int]] = defaultdict(list)
    for cl in clauses:
        c_node = mgr.clause_to_sdd(cl)
        if c_node == 0:
            ms = (time.perf_counter() - t0) * 1000.0
            return AssemblyStats(method_name, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, len(mgr.node_kind), ms, 0, 0), mgr, 0
        if c_node == 1:
            continue
        attached[mgr.node_vtree[c_node]].append(c_node)

    active_roots: Dict[int, int] = {}
    peak_nodes = 0
    peak_single = 0
    peak_decomp = 0
    peak_elems = 0
    peak_ddnnf = 0
    step = 0
    peak_step = 0
    trace: List[Dict[str, int]] = []
    unsat_early = False

    def record(cur_node: int, vid: int, kind_tag: int) -> None:
        nonlocal peak_nodes, peak_single, peak_decomp, peak_elems, peak_ddnnf, step, peak_step
        step += 1
        sd, st, se, sdd = mgr.reachable_stats([cur_node])
        fd, ft, fe, fdd = mgr.reachable_stats(list(active_roots.values()))
        if ft > peak_nodes:
            peak_nodes = ft
            peak_step = step
        if st > peak_single:
            peak_single = st
        if fd > peak_decomp:
            peak_decomp = fd
        if fe > peak_elems:
            peak_elems = fe
        if fdd > peak_ddnnf:
            peak_ddnnf = fdd
        if record_trace:
            trace.append({
                "step": step,
                "vid": vid,
                "single_nodes": st,
                "single_elems": se,
                "forest_nodes": ft,
                "forest_elems": fe,
                "forest_ddnnf": fdd,
                "models_cur": mgr.model_count(cur_node),
                "is_join": kind_tag,
            })

    for vid in mgr.postorder:
        vn = mgr.vnodes[vid]
        cur = 1
        if vn.var is None:
            lvid = mgr.left_vid[vid]
            rvid = mgr.right_vid[vid]
            ln = active_roots.pop(lvid, 1)
            rn = active_roots.pop(rvid, 1)
            if ln != 1 and rn != 1:
                cur = mgr.and_(ln, rn)
                active_roots[vid] = cur
                record(cur, vid, 1)
            else:
                cur = ln if rn == 1 else rn
                if cur != 1:
                    active_roots[vid] = cur

        cls_here = attached.get(vid, [])
        if cls_here:
            # Sort local clauses by smallest vtree span / node id for locality
            for cn in cls_here:
                cur = mgr.and_(cur, cn)
                active_roots[vid] = cur
                record(cur, vid, 0)
                if cur == 0:
                    unsat_early = True
                    break
        if unsat_early:
            break

    final_node = 0 if unsat_early else active_roots.get(mgr.root.vid, 1)
    fd, ft, fe, fdd = mgr.reachable_stats([final_node])
    mc = mgr.model_count(final_node)
    ms = (time.perf_counter() - t0) * 1000.0
    stats = AssemblyStats(
        method=method_name,
        peak_nodes=peak_nodes,
        peak_single_nodes=peak_single,
        peak_decomp=peak_decomp,
        peak_elems=peak_elems,
        peak_ddnnf=peak_ddnnf,
        final_nodes=ft,
        final_decomp=fd,
        final_elems=fe,
        final_ddnnf=fdd,
        model_count=mc,
        total_allocated=len(mgr.node_kind),
        elapsed_ms=ms,
        steps=step,
        peak_step=peak_step,
        trace=trace,
    )
    return stats, mgr, final_node


def compile_cnf_robdd_bottom_up(
    n_vars: int,
    clauses: Sequence[Clause],
    var_order: Sequence[int],
    method_name: str,
) -> Tuple[AssemblyStats, ROBDDManager, int]:
    """
    Bucket-ordered bottom-up ROBDD compilation (exact mirror of right-linear SDD
    bottom-up assembly: clauses attach to their topmost variable in var_order
    and are conjoined from bottom of var_order upward).
    """
    t0 = time.perf_counter()
    mgr = ROBDDManager(var_order)
    buckets: Dict[int, List[int]] = defaultdict(list)
    for cl in clauses:
        bn = mgr.clause_to_bdd(cl)
        if bn == 0:
            ms = (time.perf_counter() - t0) * 1000.0
            return AssemblyStats(method_name, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, len(mgr.nodes), ms, 0, 0), mgr, 0
        if bn == 1:
            continue
        top_lvl = mgr.nodes[bn][0]
        buckets[top_lvl].append(bn)

    cur = 1
    peak_nodes = 0
    step = 0
    peak_step = 0
    for lvl in range(n_vars - 1, -1, -1):
        for bn in buckets.get(lvl, []):
            cur = mgr.and_(cur, bn)
            step += 1
            sz = mgr.reachable_nodes([cur])
            if sz > peak_nodes:
                peak_nodes = sz
                peak_step = step
            if cur == 0:
                break
        if cur == 0:
            break

    final_nodes = mgr.reachable_nodes([cur])
    mc = mgr.model_count(cur)
    ms = (time.perf_counter() - t0) * 1000.0
    stats = AssemblyStats(
        method=method_name,
        peak_nodes=peak_nodes,
        peak_single_nodes=peak_nodes,
        peak_decomp=peak_nodes,
        peak_elems=2 * peak_nodes,
        peak_ddnnf=peak_nodes,
        final_nodes=final_nodes,
        final_decomp=final_nodes,
        final_elems=2 * final_nodes,
        final_ddnnf=final_nodes,
        model_count=mc,
        total_allocated=len(mgr.nodes),
        elapsed_ms=ms,
        steps=step,
        peak_step=peak_step,
    )
    return stats, mgr, cur


# ============================================================================
# 5. CIRCUIT COMPILATION TO SDD/ROBDD (MINI-SPN & BINARY MULTIPLIER)
# ============================================================================

def _sbox_nibble_sdd(mgr, in_bits: Sequence[int], sbox: Sequence[int]) -> List[int]:
    """Compile 4-bit S-box output bits as exact SDD/ROBDD nodes over input bits."""
    # Precompute all 16 minterms of in_bits
    in_neg = [mgr.neg(b) for b in in_bits]
    minterms: List[int] = []
    for x in range(16):
        m = 1
        for i in range(4):
            m = mgr.and_(m, in_bits[i] if ((x >> i) & 1) else in_neg[i])
        minterms.append(m)
    out_bits = [0, 0, 0, 0]
    for x in range(16):
        y = sbox[x]
        for j in range(4):
            if (y >> j) & 1:
                out_bits[j] = mgr.or_(out_bits[j], minterms[x])
    return out_bits


def compile_minispn_output_bits(
    mgr,
    rounds: int,
    block_bits: int = 8,
    fixed_key: int = 0xA5,
    mode: str = "plaintext",  # "plaintext" (x -> E_K(x)) or "key" (k -> E_k(P))
    fixed_pt: int = 0x3C,
) -> Tuple[List[int], Callable[[int], int]]:
    """
    Compile each ciphertext output bit F_j(x) directly as an SDD or ROBDD over
    the `block_bits` input variables (1..block_bits), with ZERO auxiliary vars!
    Also returns the exact Python evaluator func(x) -> y for 100% truth-table checks.
    """
    cipher = uhs_bench.MiniSPN(block_bits, rounds)
    var_nodes = [mgr.lit(i + 1) for i in range(block_bits)]

    def add_key_layer(st: List[int], r: int) -> List[int]:
        rc = cipher.round_consts[r]
        shift = (3 * r) % block_bits
        out: List[int] = []
        if mode == "plaintext":
            rk = cipher.round_key(fixed_key, r)
            for i in range(block_bits):
                out.append(mgr.neg(st[i]) if ((rk >> i) & 1) else st[i])
        else:
            # key is unknown (var_nodes), plaintext is fixed
            for i in range(block_bits):
                kv = var_nodes[(i - shift) % block_bits]
                z = mgr.xor_(st[i], kv)
                if (rc >> i) & 1:
                    z = mgr.neg(z)
                out.append(z)
        return out

    if mode == "plaintext":
        state = list(var_nodes)
        eval_fn = lambda x: cipher.encrypt(x, fixed_key)
    else:
        state = [1 if ((fixed_pt >> i) & 1) else 0 for i in range(block_bits)]
        eval_fn = lambda k: cipher.encrypt(fixed_pt, k)

    for r in range(rounds):
        state = add_key_layer(state, r)
        nxt = [0] * block_bits
        for nib in range(cipher.n_nibbles):
            out_nib = _sbox_nibble_sdd(mgr, state[4 * nib : 4 * nib + 4], uhs_bench.PRESENT_SBOX)
            nxt[4 * nib : 4 * nib + 4] = out_nib
        state = nxt
        if r < rounds - 1:
            pstate = [0] * block_bits
            for i in range(block_bits):
                pstate[cipher.perm[i]] = state[i]
            state = pstate
    state = add_key_layer(state, rounds)
    return state, eval_fn


def compile_multiplier_output_bits(
    mgr,
    w: int,
) -> Tuple[List[int], Callable[[int], int]]:
    """
    Compile each output bit M_j(p, q) (j = 0..2w-1) of a w x w binary multiplier
    as an exact SDD or ROBDD over variables:
      p_0..p_{w-1} -> vars 1..w
      q_0..q_{w-1} -> vars w+1..2w
    """
    p = [mgr.lit(i + 1) for i in range(w)]
    q = [mgr.lit(w + j + 1) for j in range(w)]
    out_bits = 2 * w
    cols: List[List[int]] = [[] for _ in range(out_bits + 2)]
    for i in range(w):
        for j in range(w):
            cols[i + j].append(mgr.and_(p[i], q[j]))

    prod: List[int] = []
    for k in range(out_bits):
        while len(cols[k]) >= 3:
            a = cols[k].pop(0)
            b = cols[k].pop(0)
            c = cols[k].pop(0)
            s = mgr.xor_(mgr.xor_(a, b), c)
            carry = mgr.or_(mgr.or_(mgr.and_(a, b), mgr.and_(a, c)), mgr.and_(b, c))
            cols[k].append(s)
            cols[k + 1].append(carry)
        if len(cols[k]) == 2:
            a = cols[k].pop(0)
            b = cols[k].pop(0)
            s = mgr.xor_(a, b)
            carry = mgr.and_(a, b)
            cols[k].append(s)
            cols[k + 1].append(carry)
        prod.append(cols[k][0])

    mask_w = (1 << w) - 1
    eval_fn = lambda x: (x & mask_w) * ((x >> w) & mask_w)
    return prod, eval_fn


def assemble_output_bits(
    mgr,
    bit_nodes: Sequence[int],
    target_val: int,
    bit_order: Sequence[int],
    is_sdd: bool,
    extra_constraint: int = 1,
) -> Tuple[int, int, int, List[Dict[str, int]]]:
    """
    Assemble constraints [F_j(x) == target_bit_j] one by one in `bit_order`.
    Returns (final_node, peak_nodes, peak_elems, trace).
    """
    cur = extra_constraint
    peak_nodes = 0
    peak_elems = 0
    trace: List[Dict[str, int]] = []
    for step, j in enumerate(bit_order, start=1):
        tbit = (target_val >> j) & 1
        cond = bit_nodes[j] if tbit == 1 else mgr.neg(bit_nodes[j])
        cur = mgr.and_(cur, cond)
        if is_sdd:
            sd, st, se, sdd_n = mgr.reachable_stats([cur])
            forced = len(mgr.forced_variables(cur)) if cur != 0 else 0
        else:
            st = mgr.reachable_nodes([cur])
            se = 2 * st
            sdd_n = st
            forced = -1
        mc = mgr.model_count(cur)
        if st > peak_nodes:
            peak_nodes = st
        if se > peak_elems:
            peak_elems = se
        trace.append({
            "step": step,
            "bit": j,
            "bit_val": tbit,
            "nodes": st,
            "elems": se,
            "ddnnf": sdd_n,
            "models": mc,
            "forced_vars": forced,
        })
    return cur, peak_nodes, peak_elems, trace


# ============================================================================
# 6. WALSH-HADAMARD TRANSFORM (FWHT) & GOLDREICH-LEVIN HEAVY COEFFICIENTS
# ============================================================================

def fwht_inplace(a: List[float]) -> None:
    """Exact in-place Fast Walsh-Hadamard Transform in O(n * 2^n)."""
    n = len(a)
    h = 1
    while h < n:
        step = h << 1
        for i in range(0, n, step):
            for j in range(i, i + h):
                u = a[j]
                v = a[j + h]
                a[j] = u + v
                a[j + h] = u - v
        h = step


def walsh_spectrum_pm1(truth_bits: Sequence[int]) -> List[float]:
    """
    Compute exact normalized Walsh-Hadamard spectrum f_hat(S) for
    f(x) = (-1)^{truth_bits[x]} in {+1, -1}.
    Asserts Parseval identity sum_S f_hat(S)^2 == 1.0.
    """
    N = len(truth_bits)
    assert N > 0 and (N & (N - 1)) == 0
    a = [1.0 if b == 0 else -1.0 for b in truth_bits]
    fwht_inplace(a)
    inv_N = 1.0 / N
    spec = [v * inv_N for v in a]
    parseval = sum(v * v for v in spec)
    assert abs(parseval - 1.0) < 1e-10, f"Parseval violation: {parseval}"
    return spec


def walsh_spectrum_real_normalized(values: Sequence[float], zero_mean: bool = False) -> Tuple[List[float], float]:
    """
    Compute exact Walsh-Hadamard spectrum of a real-valued function g: {0,1}^n -> R.
    If zero_mean=True, subtract mean before normalizing by L2 norm so sum_{S!=0} g_hat(S)^2 == 1.
    Returns (normalized_spec, raw_l2_norm).
    """
    N = len(values)
    assert N > 0 and (N & (N - 1)) == 0
    a = [float(v) for v in values]
    if zero_mean:
        mu = sum(a) / N
        a = [v - mu for v in a]
    l2 = math.sqrt(sum(v * v for v in a) / N)
    if l2 < 1e-15:
        return [0.0] * N, 0.0
    a = [v / l2 for v in a]
    fwht_inplace(a)
    inv_N = 1.0 / N
    spec = [v * inv_N for v in a]
    parseval = sum(v * v for v in spec)
    assert abs(parseval - 1.0) < 1e-10, f"Parseval violation on real fn: {parseval}"
    return spec, l2


@dataclass
class SpectralProfile:
    n_bits: int
    w0: float
    w1: float
    w2: float
    w3: float
    w_ge4: float
    max_d1: float
    max_d2: float
    max_d12: float
    max_nonconst: float
    max_all: float
    h_spec: float
    heavy_025: int
    heavy_015: int
    heavy_010: int
    top_freqs: List[Tuple[int, float]]  # (mask, coeff)


def analyze_spectrum(spec: Sequence[float], top_k: int = 5) -> SpectralProfile:
    N = len(spec)
    n_bits = N.bit_length() - 1
    w0 = w1 = w2 = w3 = w_ge4 = 0.0
    max_d1 = max_d2 = max_nonconst = max_all = 0.0
    h_spec = 0.0
    h025 = h015 = h010 = 0
    for s, c in enumerate(spec):
        ac = abs(c)
        c2 = c * c
        if ac > max_all:
            max_all = ac
        if c2 > 1e-30:
            h_spec -= c2 * math.log2(c2)
        d = s.bit_count()
        if d == 0:
            w0 += c2
        else:
            if ac > max_nonconst:
                max_nonconst = ac
            if ac >= 0.25 - 1e-12:
                h025 += 1
            if ac >= 0.15 - 1e-12:
                h015 += 1
            if ac >= 0.10 - 1e-12:
                h010 += 1
            if d == 1:
                w1 += c2
                if ac > max_d1:
                    max_d1 = ac
            elif d == 2:
                w2 += c2
                if ac > max_d2:
                    max_d2 = ac
            elif d == 3:
                w3 += c2
            else:
                w_ge4 += c2
    nonconst_sorted = sorted(((s, spec[s]) for s in range(1, N)), key=lambda t: abs(t[1]), reverse=True)
    return SpectralProfile(
        n_bits=n_bits,
        w0=w0,
        w1=w1,
        w2=w2,
        w3=w3,
        w_ge4=w_ge4,
        max_d1=max_d1,
        max_d2=max_d2,
        max_d12=max(max_d1, max_d2),
        max_nonconst=max_nonconst,
        max_all=max_all,
        h_spec=h_spec,
        heavy_025=h025,
        heavy_015=h015,
        heavy_010=h010,
        top_freqs=nonconst_sorted[:top_k],
    )


def goldreich_levin_bucket_search(
    truth_bits: Sequence[int],
    tau: float,
) -> Tuple[List[Tuple[int, float]], int]:
    """
    Exact deterministic Goldreich-Levin prefix-bucket heavy-coefficient finder!
    At depth k, splits remaining frequency suffix into prefix buckets B(prefix)
    whose exact energy is E_{y_suf}[ (E_{x_pre}[ f(x_pre, y_suf) (-1)^{<pre, x_pre>} ])^2 ].
    Prunes any bucket with energy < tau^2.
    Returns (list of (mask, coeff) with |coeff| >= tau, total_buckets_visited).
    """
    N = len(truth_bits)
    n = N.bit_length() - 1
    f_vals = [1.0 if b == 0 else -1.0 for b in truth_bits]
    tau2 = tau * tau - 1e-12

    # Maintain exact partial averages indexed by suffix bits (size 2^{n-k})
    # For prefix p of length k (bits 0..k-1):
    #   avg_p[suf] = (1/2^k) sum_{pre in {0,1}^k} f(pre | (suf << k)) * (-1)^{<p, pre>}
    # Bucket energy = (1/2^{n-k}) sum_{suf} avg_p[suf]^2 == sum_{T} f_hat(p | (T << k))^2 !
    buckets_visited = 0
    results: List[Tuple[int, float]] = []

    def dfs(k: int, pref: int, avgs: List[float]) -> None:
        nonlocal buckets_visited
        buckets_visited += 1
        m = len(avgs)
        energy = sum(v * v for v in avgs) / m
        if energy < tau2:
            return
        if k == n:
            c = avgs[0]
            if abs(c) >= tau - 1e-12:
                results.append((pref, c))
            return
        # Split on bit k (lowest bit of remaining suffix index)
        half = m >> 1
        avg0 = [0.5 * (avgs[2 * i] + avgs[2 * i + 1]) for i in range(half)]
        avg1 = [0.5 * (avgs[2 * i] - avgs[2 * i + 1]) for i in range(half)]
        dfs(k + 1, pref, avg0)
        dfs(k + 1, pref | (1 << k), avg1)

    dfs(0, 0, f_vals)
    results.sort(key=lambda t: abs(t[1]), reverse=True)
    return results, buckets_visited


def compute_cipher_max_lat(n_bits: int, eval_fn: Callable[[int], int]) -> Tuple[float, Tuple[int, int]]:
    """
    Compute exact maximum non-trivial Linear Approximation Table correlation
    max_{a != 0, b != 0} |hat{<b, F(x)>}(a)| over all 2^n - 1 output masks b.
    """
    N = 1 << n_bits
    ys = [eval_fn(x) for x in range(N)]
    best_corr = 0.0
    best_ab = (0, 0)
    for b in range(1, N):
        bits = [((ys[x] & b).bit_count() & 1) for x in range(N)]
        spec = walsh_spectrum_pm1(bits)
        for a in range(1, N):
            ac = abs(spec[a])
            if ac > best_corr:
                best_corr = ac
                best_ab = (a, b)
    return best_corr, best_ab


# ============================================================================
# 7. PART 1 EXPERIMENTS: CANONICAL SDD VS ROBDD
# ============================================================================

def run_part1_structured() -> List[Dict]:
    print("\n" + "=" * 95)
    print("PART 1A: CANONICAL SDD (SPECTRAL VTREE) vs LINEAR ROBDD ON CLASSIC & STRUCTURED FORMULAS")
    print("=" * 95)

    n_pc3, cl_pc3 = canonical_pc3_mus()
    cases = [
        ("PC3-MUS (10v,19cl,UNSAT)", n_pc3, cl_pc3, True),
        ("PC3-MUS - 1cl (10v,SAT)", n_pc3, cl_pc3[:-1], True),
        ("PHP_3 (12v,22cl,UNSAT)", *db.generate_php(3), True),
        ("Tseitin-Prism V=8 (12v,SAT)", *generate_tseitin_prism(8, seed=42, unsat=False), True),
        ("Tseitin-Prism V=8 (12v,UNSAT)", *generate_tseitin_prism(8, seed=42, unsat=True), True),
        ("Tseitin-Prism V=12 (18v,UNSAT)", *generate_tseitin_prism(12, seed=42, unsat=True), False),
        ("Tseitin-Prism V=16 (24v,UNSAT)", *generate_tseitin_prism(16, seed=42, unsat=True), False),
        ("Tseitin-Prism V=20 (30v,UNSAT)", *generate_tseitin_prism(20, seed=42, unsat=True), False),
        ("Tseitin-Expander V=8 (12v,SAT)", *generate_tseitin_expander(8, seed=42, unsat=False), True),
        ("Tseitin-Expander V=8 (12v,UNSAT)", *generate_tseitin_expander(8, seed=42, unsat=True), True),
        ("Tseitin-Expander V=10 (15v,UNSAT)", *generate_tseitin_expander(10, seed=42, unsat=True), True),
        ("Tseitin-Expander V=12 (18v,UNSAT)", *generate_tseitin_expander(12, seed=42, unsat=True), False),
        ("Tseitin-Expander V=14 (21v,UNSAT)", *generate_tseitin_expander(14, seed=42, unsat=True), False),
    ]

    header = (
        f"{'Benchmark':<34} | {'#SAT':>5} | "
        f"{'SDD-Sp':>6} {'(el)':>6} {'dDNNF':>6} | {'SDD-Ln':>6} | {'BDD-Sp':>6} | {'BDD-Nt':>6} | "
        f"{'dD/BDD':>6} | {'ms':>6}"
    )
    print(header)
    print("-" * len(header))

    results = []
    for name, nv, clauses, do_bf in cases:
        adj = build_primal_graph(nv, clauses)
        vars_all = list(range(1, nv + 1))
        vt_spec = build_spectral_vtree(vars_all, adj)
        spec_order = vt_spec.leaf_order()
        vt_lin_spec = build_right_linear_vtree(spec_order)

        st_sdd, mgr_sdd, root_sdd = compile_cnf_sdd_bottom_up(nv, clauses, vt_spec, "SDD-Spectral")
        st_lin, mgr_lin, root_lin = compile_cnf_sdd_bottom_up(nv, clauses, vt_lin_spec, "SDD-Linear")
        st_bdd_sp, _, _ = compile_cnf_robdd_bottom_up(nv, clauses, spec_order, "ROBDD-Spectral")
        st_bdd_nt, _, _ = compile_cnf_robdd_bottom_up(nv, clauses, vars_all, "ROBDD-Natural")

        # 100% EXACT VERIFICATION
        assert st_sdd.model_count == st_lin.model_count == st_bdd_sp.model_count == st_bdd_nt.model_count, (
            f"Model count mismatch on {name}: "
            f"{st_sdd.model_count} vs {st_lin.model_count} vs {st_bdd_sp.model_count} vs {st_bdd_nt.model_count}"
        )
        # Darwiche isomorphism check: SDD on right-linear vtree == ROBDD final nodes!
        assert st_lin.final_nodes == st_bdd_sp.final_nodes, (
            f"Right-linear SDD != ROBDD final nodes on {name}: {st_lin.final_nodes} vs {st_bdd_sp.final_nodes}"
        )
        if do_bf and nv <= 15:
            bf_cnt = bruteforce_count_cnf(nv, clauses)
            assert st_sdd.model_count == bf_cnt, f"Bruteforce mismatch on {name}: {st_sdd.model_count} != {bf_cnt}"
        if st_sdd.model_count > 0:
            mod = mgr_sdd.extract_model(root_sdd)
            assert mod is not None and db.verify_model(clauses, mod), f"Invalid SDD SAT model on {name}"

        ratio_sp = st_sdd.peak_nodes / max(1, st_bdd_sp.peak_nodes)
        ratio_dd = st_sdd.peak_ddnnf / max(1, st_bdd_sp.peak_nodes)
        ratio_nt = st_sdd.peak_nodes / max(1, st_bdd_nt.peak_nodes)
        print(
            f"{name:<34} | {st_sdd.model_count:>5} | "
            f"{st_sdd.peak_nodes:>6} {st_sdd.peak_elems:>6} {st_sdd.peak_ddnnf:>6} | {st_lin.peak_nodes:>6} | "
            f"{st_bdd_sp.peak_nodes:>6} | {st_bdd_nt.peak_nodes:>6} | "
            f"{ratio_dd:>5.2f}x | {st_sdd.elapsed_ms:>6.1f}"
        )
        results.append({
            "name": name,
            "n_vars": nv,
            "n_clauses": len(clauses),
            "model_count": st_sdd.model_count,
            "sdd_spec_peak_nodes": st_sdd.peak_nodes,
            "sdd_spec_peak_elems": st_sdd.peak_elems,
            "sdd_spec_peak_ddnnf": st_sdd.peak_ddnnf,
            "sdd_spec_final_nodes": st_sdd.final_nodes,
            "sdd_spec_final_ddnnf": st_sdd.final_ddnnf,
            "sdd_lin_peak_nodes": st_lin.peak_nodes,
            "robdd_spec_peak_nodes": st_bdd_sp.peak_nodes,
            "robdd_nat_peak_nodes": st_bdd_nt.peak_nodes,
            "ratio_vs_bdd_spec": ratio_sp,
            "ratio_ddnnf_vs_bdd_spec": ratio_dd,
            "ratio_vs_bdd_nat": ratio_nt,
            "sdd_ms": st_sdd.elapsed_ms,
        })
    return results


def run_part1_circuits() -> Dict:
    print("\n" + "=" * 95)
    print("PART 1B: CIRCUIT OUTPUT-BIT ASSEMBLY — MINI-SPN 8b (1R..4R) & BINARY MULTIPLIER (6b, 8b, 10b)")
    print("=" * 95)

    spn_results = []
    # Mini-SPN 8b: balanced vtree splits nibble 0 {1..4} | nibble 1 {5..8}!
    vt_spn_bal = build_balanced_vtree(list(range(1, 9)))
    vt_spn_lin = build_right_linear_vtree(list(range(1, 9)))
    secret_pt = 0x6D
    fixed_key = 0xA5

    print("\n[Mini-SPN 8b] Assembly by ciphertext output bits y_0..y_7 (balanced nibble vtree vs linear ROBDD):")
    print(f"{'Cipher':<20} | {'MaxBit(SDD)':>11} {'MaxBit(BDD)':>11} | {'Peak(SDD)':>9} {'Peak(el)':>8} | {'Peak(BDD)':>9} | {'SDD/BDD':>7} | {'#SAT':>4}")
    print("-" * 95)
    for rounds in [1, 2, 3, 4]:
        cipher = uhs_bench.MiniSPN(8, rounds)
        target_ct = cipher.encrypt(secret_pt, fixed_key)

        mgr_s = SDDManager(vt_spn_bal)
        bits_s, eval_fn = compile_minispn_output_bits(mgr_s, rounds, 8, fixed_key=fixed_key, mode="plaintext")
        bit_sizes_s = [mgr_s.reachable_stats([b])[1] for b in bits_s]
        root_s, peak_s, peak_el_s, trace_s = assemble_output_bits(mgr_s, bits_s, target_ct, list(range(8)), is_sdd=True)

        mgr_b = ROBDDManager(list(range(1, 9)))
        bits_b, _ = compile_minispn_output_bits(mgr_b, rounds, 8, fixed_key=fixed_key, mode="plaintext")
        bit_sizes_b = [mgr_b.reachable_nodes([b]) for b in bits_b]
        root_b, peak_b, peak_el_b, trace_b = assemble_output_bits(mgr_b, bits_b, target_ct, list(range(8)), is_sdd=False)

        # Verify exact model recovery
        mc_s = mgr_s.model_count(root_s)
        mc_b = mgr_b.model_count(root_b)
        assert mc_s == mc_b == 1, f"Mini-SPN {rounds}R bijection broken: {mc_s}, {mc_b}"
        mod = mgr_s.extract_model(root_s)
        assert mod is not None
        rec_x = sum((1 << i) for i in range(8) if mod[i + 1])
        assert rec_x == secret_pt and eval_fn(rec_x) == target_ct

        ratio = peak_s / max(1, peak_b)
        print(
            f"{f'Mini-SPN 8b {rounds}R':<20} | {max(bit_sizes_s):>11} {max(bit_sizes_b):>11} | "
            f"{peak_s:>9} {peak_el_s:>8} | {peak_b:>9} | {ratio:>6.2f}x | {mc_s:>4}"
        )
        spn_results.append({
            "rounds": rounds,
            "bit_sizes_sdd": bit_sizes_s,
            "bit_sizes_bdd": bit_sizes_b,
            "peak_sdd": peak_s,
            "peak_sdd_elems": peak_el_s,
            "peak_bdd": peak_b,
            "ratio": ratio,
            "trace_sdd": trace_s,
        })

    # Binary Multipliers: 3x3 (6b), 4x4 (8b), 5x5 (10b)
    print("\n[Binary Multiplier] Assembly by product bits M_0..M_{2w-1} (balanced interleaved vtree vs ROBDD):")
    print(f"{'Instance':<26} | {'MaxBit(SDD)':>11} {'MaxBit(BDD)':>11} | {'Peak(SDD)':>9} {'Peak(el)':>8} | {'Peak(BDD)':>9} | {'SDD/BDD':>7} | {'#SAT':>4}")
    print("-" * 98)
    mult_results = []
    mult_cases = [
        ("Mult 3x3 (6b) M=35=5*7", 3, 35, 2),
        ("Mult 3x3 (6b) M=37 prime", 3, 37, 0),
        ("Mult 4x4 (8b) M=143=11*13", 4, 143, 2),
        ("Mult 4x4 (8b) M=149 prime", 4, 149, 0),
        ("Mult 5x5 (10b) M=437=19*23", 5, 437, 2),
        ("Mult 5x5 (10b) M=439 prime", 5, 439, 0),
        ("Mult 6x6 (12b) M=3127=53*59", 6, 3127, 2),
        ("Mult 6x6 (12b) M=3137 prime", 6, 3137, 0),
    ]
    for label, w, M, expected_cnt in mult_cases:
        # Interleaved variable order [p0, q0, p1, q1, ...] is known optimal for binary arithmetic
        interleaved = []
        for i in range(w):
            interleaved.append(i + 1)
            interleaved.append(w + i + 1)
        vt_bal = build_balanced_vtree(interleaved)

        mgr_s = SDDManager(vt_bal)
        bits_s, eval_fn = compile_multiplier_output_bits(mgr_s, w)
        bit_sizes_s = [mgr_s.reachable_stats([b])[1] for b in bits_s]
        # Non-trivial factors constraint p >= 2 and q >= 2
        nt_p_s = 0
        nt_q_s = 0
        for i in range(1, w):
            nt_p_s = mgr_s.or_(nt_p_s, mgr_s.lit(i + 1))
            nt_q_s = mgr_s.or_(nt_q_s, mgr_s.lit(w + i + 1))
        extra_s = mgr_s.and_(nt_p_s, nt_q_s)
        root_s, peak_s, peak_el_s, trace_s = assemble_output_bits(
            mgr_s, bits_s, M, list(range(2 * w)), is_sdd=True, extra_constraint=extra_s
        )

        mgr_b = ROBDDManager(interleaved)
        bits_b, _ = compile_multiplier_output_bits(mgr_b, w)
        bit_sizes_b = [mgr_b.reachable_nodes([b]) for b in bits_b]
        nt_p_b = 0
        nt_q_b = 0
        for i in range(1, w):
            nt_p_b = mgr_b.or_(nt_p_b, mgr_b.lit(i + 1))
            nt_q_b = mgr_b.or_(nt_q_b, mgr_b.lit(w + i + 1))
        extra_b = mgr_b.and_(nt_p_b, nt_q_b)
        root_b, peak_b, peak_el_b, trace_b = assemble_output_bits(
            mgr_b, bits_b, M, list(range(2 * w)), is_sdd=False, extra_constraint=extra_b
        )

        # Bruteforce exact count verification
        bf = 0
        for p in range(2, 1 << w):
            for q in range(2, 1 << w):
                if p * q == M:
                    bf += 1
        mc_s = mgr_s.model_count(root_s)
        mc_b = mgr_b.model_count(root_b)
        assert mc_s == mc_b == bf == expected_cnt, f"Mult mismatch {label}: {mc_s}, {mc_b}, {bf}"
        if mc_s > 0:
            mod = mgr_s.extract_model(root_s)
            assert mod is not None
            pv = sum((1 << i) for i in range(w) if mod[i + 1])
            qv = sum((1 << j) for j in range(w) if mod[w + j + 1])
            assert pv >= 2 and qv >= 2 and pv * qv == M

        ratio = peak_s / max(1, peak_b)
        print(
            f"{label:<26} | {max(bit_sizes_s):>11} {max(bit_sizes_b):>11} | "
            f"{peak_s:>9} {peak_el_s:>8} | {peak_b:>9} | {ratio:>6.2f}x | {mc_s:>4}"
        )
        mult_results.append({
            "label": label,
            "w": w,
            "M": M,
            "expected_cnt": expected_cnt,
            "bit_sizes_sdd": bit_sizes_s,
            "bit_sizes_bdd": bit_sizes_b,
            "peak_sdd": peak_s,
            "peak_sdd_elems": peak_el_s,
            "peak_bdd": peak_b,
            "ratio": ratio,
            "trace_sdd": trace_s,
        })

    return {"spn": spn_results, "mult": mult_results}


def run_part1_diamond_scaling() -> Dict:
    print("\n" + "=" * 95)
    print("PART 1C: DIAMOND-3SAT (n=8,10,12,14,16,18, SAT & UNSAT) — SDD/d-DNNF vs ROBDD SCALING")
    print("=" * 95)

    ns = [8, 10, 12, 14, 16, 18]
    per_n_sat = []
    per_n_unsat = []
    live_trace_unsat = None
    live_trace_sat = None

    print(
        f"{'n':>2} {'Type':<5} {'#':>2} | {'SDD-Sp':>8} {'(el)':>8} {'d-DNNF':>8} | "
        f"{'BDD-Sp':>8} | {'BDD-Nt':>8} | {'dD/BDD':>6} | {'Peak%':>6} | {'ms':>7}"
    )
    print("-" * 98)

    for n in ns:
        k_each = 5 if n <= 14 else (4 if n == 16 else 3)
        sats, unsats = db.collect_diamond_instances(n, n_sat=k_each, n_unsat=k_each, seed_start=41000 + n * 100, d=6)

        for tag, inst_list, store in [("SAT", sats, per_n_sat), ("UNSAT", unsats, per_n_unsat)]:
            sdd_peaks, sdd_elems, ddnnf_peaks, bdd_sp_peaks, bdd_nt_peaks, peak_fracs, ms_list = [], [], [], [], [], [], []
            for idx, (sd, cls) in enumerate(inst_list):
                adj = build_primal_graph(n, cls)
                vars_all = list(range(1, n + 1))
                vt_spec = build_spectral_vtree(vars_all, adj)
                spec_order = vt_spec.leaf_order()

                want_trace = (n == 14 and idx == 0)
                st_sdd, mgr_sdd, root_sdd = compile_cnf_sdd_bottom_up(
                    n, cls, vt_spec, "SDD-Spectral", record_trace=want_trace
                )
                st_bdd_sp, _, _ = compile_cnf_robdd_bottom_up(n, cls, spec_order, "ROBDD-Spectral")
                st_bdd_nt, _, _ = compile_cnf_robdd_bottom_up(n, cls, vars_all, "ROBDD-Natural")

                assert st_sdd.model_count == st_bdd_sp.model_count == st_bdd_nt.model_count, (
                    f"Diamond n={n} seed={sd} count mismatch!"
                )
                if n <= 14:
                    bf = bruteforce_count_cnf(n, cls)
                    assert st_sdd.model_count == bf, f"Bruteforce mismatch Diamond n={n} seed={sd}"
                if tag == "SAT":
                    assert st_sdd.model_count >= 1
                    mod = mgr_sdd.extract_model(root_sdd)
                    assert mod is not None and db.verify_model(cls, mod)
                else:
                    assert st_sdd.model_count == 0

                sdd_peaks.append(st_sdd.peak_nodes)
                sdd_elems.append(st_sdd.peak_elems)
                ddnnf_peaks.append(st_sdd.peak_ddnnf)
                bdd_sp_peaks.append(st_bdd_sp.peak_nodes)
                bdd_nt_peaks.append(st_bdd_nt.peak_nodes)
                peak_fracs.append(100.0 * st_sdd.peak_step / max(1, st_sdd.steps))
                ms_list.append(st_sdd.elapsed_ms)

                if want_trace:
                    info = {
                        "n": n,
                        "seed": sd,
                        "m": len(cls),
                        "model_count": st_sdd.model_count,
                        "peak_nodes": st_sdd.peak_nodes,
                        "peak_elems": st_sdd.peak_elems,
                        "peak_ddnnf": st_sdd.peak_ddnnf,
                        "peak_step": st_sdd.peak_step,
                        "total_steps": st_sdd.steps,
                        "trace": st_sdd.trace,
                    }
                    if tag == "UNSAT":
                        live_trace_unsat = info
                    else:
                        live_trace_sat = info

            m_sdd = statistics.mean(sdd_peaks)
            m_el = statistics.mean(sdd_elems)
            m_dd = statistics.mean(ddnnf_peaks)
            m_bsp = statistics.mean(bdd_sp_peaks)
            m_bnt = statistics.mean(bdd_nt_peaks)
            m_pf = statistics.mean(peak_fracs)
            m_ms = statistics.mean(ms_list)
            ratio_dd = m_dd / max(1.0, m_bsp)
            print(
                f"{n:>2} {tag:<5} {len(inst_list):>2} | {m_sdd:>8.1f} {m_el:>8.1f} {m_dd:>8.1f} | "
                f"{m_bsp:>8.1f} | {m_bnt:>8.1f} | {ratio_dd:>5.2f}x | {m_pf:>5.1f}% | {m_ms:>7.1f}"
            )
            store.append({
                "n": n,
                "k": len(inst_list),
                "mean_sdd_peak": m_sdd,
                "mean_sdd_elems": m_el,
                "mean_ddnnf_peak": m_dd,
                "mean_bdd_spec_peak": m_bsp,
                "mean_bdd_nat_peak": m_bnt,
                "ratio_sdd_bdd": m_sdd / max(1.0, m_bsp),
                "ratio_ddnnf_bdd": ratio_dd,
                "mean_peak_step_pct": m_pf,
                "mean_ms": m_ms,
            })

    # Also find a Unique-SAT Diamond-3SAT instance at n=14 for dramatic live trace!
    unique_sat_trace = None
    for sd in range(45000, 45500):
        res = db.generate_diamond_3sat(14, sd, d=6, require_trivial_aut=True)
        if res is None:
            continue
        nv, cls = res
        bf = bruteforce_count_cnf(nv, cls)
        if bf == 1:
            adj = build_primal_graph(nv, cls)
            vt_spec = build_spectral_vtree(list(range(1, nv + 1)), adj)
            st_sdd, _, _ = compile_cnf_sdd_bottom_up(nv, cls, vt_spec, "SDD-Spectral", record_trace=True)
            assert st_sdd.model_count == 1
            unique_sat_trace = {
                "n": 14,
                "seed": sd,
                "m": len(cls),
                "model_count": 1,
                "peak_nodes": st_sdd.peak_nodes,
                "peak_elems": st_sdd.peak_elems,
                "peak_ddnnf": st_sdd.peak_ddnnf,
                "peak_step": st_sdd.peak_step,
                "total_steps": st_sdd.steps,
                "final_nodes": st_sdd.final_nodes,
                "final_ddnnf": st_sdd.final_ddnnf,
                "trace": st_sdd.trace,
            }
            break

    fit_sdd_unsat = db.fit_beta_scaling(ns, [r["mean_sdd_peak"] for r in per_n_unsat])
    fit_dd_unsat = db.fit_beta_scaling(ns, [r["mean_ddnnf_peak"] for r in per_n_unsat])
    fit_sdd_el_unsat = db.fit_beta_scaling(ns, [r["mean_sdd_elems"] for r in per_n_unsat])
    fit_bdd_sp_unsat = db.fit_beta_scaling(ns, [r["mean_bdd_spec_peak"] for r in per_n_unsat])
    fit_bdd_nt_unsat = db.fit_beta_scaling(ns, [r["mean_bdd_nat_peak"] for r in per_n_unsat])

    fit_sdd_sat = db.fit_beta_scaling(ns, [r["mean_sdd_peak"] for r in per_n_sat])
    fit_dd_sat = db.fit_beta_scaling(ns, [r["mean_ddnnf_peak"] for r in per_n_sat])
    fit_bdd_sp_sat = db.fit_beta_scaling(ns, [r["mean_bdd_spec_peak"] for r in per_n_sat])

    print("\nExponential Scaling Fits peak(n) ~ C * 2^(beta * n) on Diamond-3SAT (n=8..18):")
    print(f"  UNSAT SDD-Spectral (nodes):  beta = {fit_sdd_unsat['beta']:.4f} ± {fit_sdd_unsat['se_beta']:.4f} (R2={fit_sdd_unsat['r2']:.4f})")
    print(f"  UNSAT d-DNNF proj (nodes):   beta = {fit_dd_unsat['beta']:.4f} ± {fit_dd_unsat['se_beta']:.4f} (R2={fit_dd_unsat['r2']:.4f})")
    print(f"  UNSAT SDD-Spectral (elems):  beta = {fit_sdd_el_unsat['beta']:.4f} ± {fit_sdd_el_unsat['se_beta']:.4f} (R2={fit_sdd_el_unsat['r2']:.4f})")
    print(f"  UNSAT ROBDD-Spectral:        beta = {fit_bdd_sp_unsat['beta']:.4f} ± {fit_bdd_sp_unsat['se_beta']:.4f} (R2={fit_bdd_sp_unsat['r2']:.4f})")
    print(f"  UNSAT ROBDD-Natural:         beta = {fit_bdd_nt_unsat['beta']:.4f} ± {fit_bdd_nt_unsat['se_beta']:.4f} (R2={fit_bdd_nt_unsat['r2']:.4f})")
    print(f"  SAT   SDD-Spectral (nodes):  beta = {fit_sdd_sat['beta']:.4f} ± {fit_sdd_sat['se_beta']:.4f} (R2={fit_sdd_sat['r2']:.4f})")
    print(f"  SAT   d-DNNF proj (nodes):   beta = {fit_dd_sat['beta']:.4f} ± {fit_dd_sat['se_beta']:.4f} (R2={fit_dd_sat['r2']:.4f})")
    print(f"  SAT   ROBDD-Spectral:        beta = {fit_bdd_sp_sat['beta']:.4f} ± {fit_bdd_sp_sat['se_beta']:.4f} (R2={fit_bdd_sp_sat['r2']:.4f})")

    if live_trace_unsat is not None:
        print(f"\nLive Assembly Peak Trace — Diamond-3SAT n=14 UNSAT (seed={live_trace_unsat['seed']}, m={live_trace_unsat['m']}):")
        tr = live_trace_unsat["trace"]
        idxs = sorted(set([0, len(tr)//4, len(tr)//2, int(len(tr)*0.7), live_trace_unsat["peak_step"]-1, max(0, len(tr)-3), len(tr)-1]))
        for i in idxs:
            if 0 <= i < len(tr):
                e = tr[i]
                print(f"  step {e['step']:2d}/{len(tr):2d}: SDD={e['forest_nodes']:4d}, dDNNF={e['forest_ddnnf']:4d}, elems={e['forest_elems']:5d}, #SAT_cur={e['models_cur']:5d}")

    if unique_sat_trace is not None:
        print(f"\nLive Assembly Peak Trace — Diamond-3SAT n=14 UNIQUE-SAT (#SAT=1, seed={unique_sat_trace['seed']}):")
        tr = unique_sat_trace["trace"]
        idxs = sorted(set([0, len(tr)//4, len(tr)//2, int(len(tr)*0.7), unique_sat_trace["peak_step"]-1, max(0, len(tr)-3), len(tr)-1]))
        for i in idxs:
            if 0 <= i < len(tr):
                e = tr[i]
                print(f"  step {e['step']:2d}/{len(tr):2d}: SDD={e['forest_nodes']:4d}, dDNNF={e['forest_ddnnf']:4d}, elems={e['forest_elems']:5d}, #SAT_cur={e['models_cur']:5d}")

    return {
        "sat": per_n_sat,
        "unsat": per_n_unsat,
        "fits": {
            "unsat_sdd_nodes": fit_sdd_unsat,
            "unsat_ddnnf_nodes": fit_dd_unsat,
            "unsat_sdd_elems": fit_sdd_el_unsat,
            "unsat_bdd_spec": fit_bdd_sp_unsat,
            "unsat_bdd_nat": fit_bdd_nt_unsat,
            "sat_sdd_nodes": fit_sdd_sat,
            "sat_ddnnf_nodes": fit_dd_sat,
            "sat_bdd_spec": fit_bdd_sp_sat,
        },
        "live_trace_unsat": live_trace_unsat,
        "live_trace_sat": live_trace_sat,
        "unique_sat_trace": unique_sat_trace,
    }


# ============================================================================
# 8. PART 2 EXPERIMENTS: WALSH-HADAMARD SPECTRUM & GOLDREICH-LEVIN
# ============================================================================

def run_part2_spectra() -> Dict:
    print("\n" + "=" * 95)
    print("PART 2A: WALSH-HADAMARD SPECTRUM & AVALANCHE — MINI-SPN 8b (1R -> 2R -> 3R -> 4R)")
    print("=" * 95)
    print(f"(Bent white-noise floor for n=8: 2^(-n/2) = {2**(-4):.4f}, max H_spec = 8.000 bits)")

    keys = [0xA5, 0x3C, 0x7E, 0xD1]
    spn_spec_summary = []
    print(
        f"{'Rounds':<8} | {'W1(lin)':>7} {'W2(qdr)':>7} {'W3(cub)':>7} {'W>=4':>7} | "
        f"{'max|f^|1':>8} {'max|f^|2':>8} {'max|f^|':>8} | {'LAT_max':>7} | {'H_spec':>6} | {'GL>=.15':>7}"
    )
    print("-" * 104)

    for rounds in [1, 2, 3, 4]:
        cipher = uhs_bench.MiniSPN(8, rounds)
        profs: List[SpectralProfile] = []
        lat_vals = []
        for k in keys:
            ys = [cipher.encrypt(x, k) for x in range(256)]
            for bit in range(8):
                tb = [((ys[x] >> bit) & 1) for x in range(256)]
                spec = walsh_spectrum_pm1(tb)
                prof = analyze_spectrum(spec)
                profs.append(prof)
            if k == keys[0]:
                lat_c, _ = compute_cipher_max_lat(8, lambda x, kk=k, c=cipher: c.encrypt(x, kk))
                lat_vals.append(lat_c)

        # Verify Goldreich-Levin exact agreement with FWHT on bit 0 of key 0
        ys0 = [cipher.encrypt(x, keys[0]) for x in range(256)]
        tb0 = [(ys0[x] & 1) for x in range(256)]
        spec0 = walsh_spectrum_pm1(tb0)
        gl_res, gl_buckets = goldreich_levin_bucket_search(tb0, tau=0.15)
        fwht_heavy = [(s, spec0[s]) for s in range(256) if abs(spec0[s]) >= 0.15 - 1e-12]
        assert len(gl_res) == len(fwht_heavy), f"GL != FWHT on SPN {rounds}R!"

        row = {
            "rounds": rounds,
            "w1": statistics.mean(p.w1 for p in profs),
            "w2": statistics.mean(p.w2 for p in profs),
            "w3": statistics.mean(p.w3 for p in profs),
            "w_ge4": statistics.mean(p.w_ge4 for p in profs),
            "max_d1": max(p.max_d1 for p in profs),
            "max_d2": max(p.max_d2 for p in profs),
            "max_nonconst": max(p.max_nonconst for p in profs),
            "mean_max_nonconst": statistics.mean(p.max_nonconst for p in profs),
            "lat_max": lat_vals[0],
            "h_spec": statistics.mean(p.h_spec for p in profs),
            "gl_heavy_015": statistics.mean(p.heavy_015 for p in profs),
            "gl_buckets_bit0": gl_buckets,
        }
        spn_spec_summary.append(row)
        print(
            f"{f'{rounds}R':<8} | {row['w1']:>7.4f} {row['w2']:>7.4f} {row['w3']:>7.4f} {row['w_ge4']:>7.4f} | "
            f"{row['max_d1']:>8.4f} {row['max_d2']:>8.4f} {row['max_nonconst']:>8.4f} | "
            f"{row['lat_max']:>7.4f} | {row['h_spec']:>6.3f} | {row['gl_heavy_015']:>7.2f}"
        )

    # Random 8-bit balanced Boolean function reference (averaged over 64 trials)
    rng_ref = random.Random(2026)
    rand_profs = []
    for _ in range(64):
        arr = [0] * 128 + [1] * 128
        rng_ref.shuffle(arr)
        rand_profs.append(analyze_spectrum(walsh_spectrum_pm1(arr)))
    rand8_ref = {
        "w1": statistics.mean(p.w1 for p in rand_profs),
        "w2": statistics.mean(p.w2 for p in rand_profs),
        "w3": statistics.mean(p.w3 for p in rand_profs),
        "w_ge4": statistics.mean(p.w_ge4 for p in rand_profs),
        "max_d1": statistics.mean(p.max_d1 for p in rand_profs),
        "max_d2": statistics.mean(p.max_d2 for p in rand_profs),
        "max_nonconst": statistics.mean(p.max_nonconst for p in rand_profs),
        "h_spec": statistics.mean(p.h_spec for p in rand_profs),
    }
    print(
        f"{'Rand-8b':<8} | {rand8_ref['w1']:>7.4f} {rand8_ref['w2']:>7.4f} {rand8_ref['w3']:>7.4f} {rand8_ref['w_ge4']:>7.4f} | "
        f"{rand8_ref['max_d1']:>8.4f} {rand8_ref['max_d2']:>8.4f} {rand8_ref['max_nonconst']:>8.4f} | "
        f"{'—':>7} | {rand8_ref['h_spec']:>6.3f} | {'—':>7}"
    )

    # PART 2B: Binary Multiplier Spectra (4x4 = 8b, 5x5 = 10b, 6x6 = 12b)
    print("\n" + "=" * 95)
    print("PART 2B: WALSH-HADAMARD SPECTRUM OF BINARY MULTIPLIER (4x4 = 8b, 5x5 = 10b, 6x6 = 12b)")
    print("=" * 95)
    mult_spec_results: Dict[str, List[Dict]] = {}
    for w in [4, 5, 6]:
        n_in = 2 * w
        N = 1 << n_in
        mask_w = (1 << w) - 1
        prods = [(x & mask_w) * ((x >> w) & mask_w) for x in range(N)]
        print(f"\n[Multiplier {w}x{w} = {n_in} input bits, {2*w} output bits] (Bent floor 2^(-n/2) = {2**(-w):.4f}):")
        print(
            f"{'Bit':<5} | {'W0':>6} {'W1':>6} {'W2':>6} {'W3':>6} {'W>=4':>6} | "
            f"{'max|f^|1':>8} {'max|f^|2':>8} {'max|f^|':>8} | {'H_spec':>6} | {'GL>=.15':>7}"
        )
        print("-" * 92)
        rows = []
        for j in range(2 * w):
            tb = [((prods[x] >> j) & 1) for x in range(N)]
            spec = walsh_spectrum_pm1(tb)
            p = analyze_spectrum(spec)
            rows.append({
                "bit": j,
                "w0": p.w0,
                "w1": p.w1,
                "w2": p.w2,
                "w3": p.w3,
                "w_ge4": p.w_ge4,
                "max_d1": p.max_d1,
                "max_d2": p.max_d2,
                "max_nonconst": p.max_nonconst,
                "h_spec": p.h_spec,
                "heavy_015": p.heavy_015,
            })
            print(
                f"M_{j:<3} | {p.w0:>6.3f} {p.w1:>6.3f} {p.w2:>6.3f} {p.w3:>6.3f} {p.w_ge4:>6.3f} | "
                f"{p.max_d1:>8.4f} {p.max_d2:>8.4f} {p.max_nonconst:>8.4f} | {p.h_spec:>6.3f} | {p.heavy_015:>7}"
            )
        mult_spec_results[f"{w}x{w}"] = rows

    # PART 2C: Diamond-3SAT Spectra (n=8, 10, 12, SAT & UNSAT)
    print("\n" + "=" * 95)
    print("PART 2C: WALSH-HADAMARD SPECTRUM OF DIAMOND-3SAT (n=8, 10, 12 — INDICATOR, ENERGY V(x), GIBBS)")
    print("=" * 95)
    diamond_spec_results = []
    print(
        f"{'Instance':<24} {'Fn':<14} | {'W1':>6} {'W2':>6} {'W3':>6} {'W>=4':>6} | "
        f"{'max|f^|1':>8} {'max|f^|2':>8} {'max|f^|':>8} | {'H_spec':>6}"
    )
    print("-" * 104)

    for n in [8, 10, 12]:
        # Find 1 Unique-SAT (or minimal #SAT) and 1 UNSAT
        sat_choice = None
        unsat_choice = None
        best_sat_cnt = 1 << 30
        for sd in range(42000 + n * 100, 42000 + n * 100 + 200):
            res = db.generate_diamond_3sat(n, sd, d=6, require_trivial_aut=True)
            if res is None:
                continue
            _, cls = res
            cnt = bruteforce_count_cnf(n, cls)
            if cnt == 0 and unsat_choice is None:
                unsat_choice = (sd, cls, 0)
            elif cnt >= 1 and cnt < best_sat_cnt:
                best_sat_cnt = cnt
                sat_choice = (sd, cls, cnt)
            if unsat_choice is not None and best_sat_cnt == 1:
                break

        for tag, choice in [("SAT", sat_choice), ("UNSAT", unsat_choice)]:
            assert choice is not None
            sd, cls, cnt = choice
            N = 1 << n
            # Compute violation count V(x) for every x in 0..2^n-1
            masks = []
            for cl in cls:
                pm = nm = 0
                for lit in cl:
                    bit = 1 << (abs(lit) - 1)
                    if lit > 0:
                        pm |= bit
                    else:
                        nm |= bit
                masks.append((pm, nm))
            V = [0] * N
            for x in range(N):
                viol = 0
                for pm, nm in masks:
                    if ((x & pm) == 0) and (((~x) & nm) == 0):
                        viol += 1
                V[x] = viol
            I_sol = [1.0 if v == 0 else 0.0 for v in V]
            assert int(sum(I_sol)) == cnt

            # 1. Normalized solution indicator (unit L2, non-zero only for SAT)
            spec_I, l2_I = walsh_spectrum_real_normalized(I_sol, zero_mean=False)
            p_I = analyze_spectrum(spec_I) if l2_I > 0 else None
            # Also raw +/-1 indicator g(x) = (-1)^{I(x)}: max_{S!=0} |g_hat(S)| = 2*cnt/2^n
            pm1_I = [1 if v == 0 else 0 for v in V]
            spec_pm1 = walsh_spectrum_pm1(pm1_I)
            p_pm1 = analyze_spectrum(spec_pm1)

            # 2. Violation energy V(x) (zero-mean unit-variance)
            spec_V, _ = walsh_spectrum_real_normalized(V, zero_mean=True)
            p_V = analyze_spectrum(spec_V)
            # MATHEMATICAL IDENTITY CHECK: polar balance d+=d-=6 => W1(V) == 0 AND 3-CNF => W>=4(V) == 0!
            assert p_V.w1 < 1e-12, f"Polar balance W1!=0: {p_V.w1}"
            assert p_V.w_ge4 < 1e-12, f"3-CNF W>=4!=0: {p_V.w_ge4}"

            # 3. Boltzmann Gibbs weight exp(-beta * V(x)) at beta = 2.0 (low-temp zoom toward ground state!)
            gibbs = [math.exp(-2.0 * v) for v in V]
            spec_G, _ = walsh_spectrum_real_normalized(gibbs, zero_mean=True)
            p_G = analyze_spectrum(spec_G)

            lbl = f"Diam n={n} {tag}(#{cnt})"
            if p_I is not None:
                print(
                    f"{lbl:<24} {'I_sol(L2)':<14} | {p_I.w1:>6.4f} {p_I.w2:>6.4f} {p_I.w3:>6.4f} {p_I.w_ge4:>6.4f} | "
                    f"{p_I.max_d1:>8.4f} {p_I.max_d2:>8.4f} {p_I.max_nonconst:>8.4f} | {p_I.h_spec:>6.3f}"
                )
            else:
                print(
                    f"{lbl:<24} {'I_sol(L2)':<14} | {'0.0000':>6} {'0.0000':>6} {'0.0000':>6} {'0.0000':>6} | "
                    f"{'0.0000':>8} {'0.0000':>8} {'0.0000':>8} | {'0.000':>6}"
                )
            print(
                f"{'':<24} {'I_sol(+-1)':<14} | {p_pm1.w1:>6.4f} {p_pm1.w2:>6.4f} {p_pm1.w3:>6.4f} {p_pm1.w_ge4:>6.4f} | "
                f"{p_pm1.max_d1:>8.4f} {p_pm1.max_d2:>8.4f} {p_pm1.max_nonconst:>8.4f} | {p_pm1.h_spec:>6.3f}"
            )
            print(
                f"{'':<24} {'V(x) energy':<14} | {p_V.w1:>6.4f} {p_V.w2:>6.4f} {p_V.w3:>6.4f} {p_V.w_ge4:>6.4f} | "
                f"{p_V.max_d1:>8.4f} {p_V.max_d2:>8.4f} {p_V.max_nonconst:>8.4f} | {p_V.h_spec:>6.3f}"
            )
            print(
                f"{'':<24} {'exp(-2*V(x))':<14} | {p_G.w1:>6.4f} {p_G.w2:>6.4f} {p_G.w3:>6.4f} {p_G.w_ge4:>6.4f} | "
                f"{p_G.max_d1:>8.4f} {p_G.max_d2:>8.4f} {p_G.max_nonconst:>8.4f} | {p_G.h_spec:>6.3f}"
            )
            diamond_spec_results.append({
                "n": n,
                "tag": tag,
                "seed": sd,
                "sol_count": cnt,
                "I_L2": None if p_I is None else p_I.__dict__,
                "I_pm1": {k: v for k, v in p_pm1.__dict__.items() if k != "top_freqs"},
                "V_energy": {k: v for k, v in p_V.__dict__.items() if k != "top_freqs"},
                "Gibbs_b2": {k: v for k, v in p_G.__dict__.items() if k != "top_freqs"},
            })

    return {
        "spn": spn_spec_summary,
        "rand8_ref": rand8_ref,
        "mult": mult_spec_results,
        "diamond": diamond_spec_results,
    }


# ============================================================================
# 9. PART 3 EXPERIMENTS: COMPONENT-WISE INPUT RECOVERY FROM OUTPUT
# ============================================================================

def gl_single_component_recovery_accuracy(
    n_in: int,
    n_out: int,
    eval_fn: Callable[[int], int],
    test_inputs: Sequence[int],
    tau: float = 0.15,
) -> Dict:
    """
    Pure single-component Goldreich-Levin / Matsui frequency inversion:
    1. For each output bit j independently, extract heavy degree-1 (single-bit)
       AND arbitrary-parity heavy Fourier coefficients |f_hat_j(S)| >= tau via GL.
    2. Use degree-1 heavy correlations to vote on each input bit x_i independently
       (weighted majority vote by signed Fourier coefficient f_hat_j({i})).
    3. Also try exact MAP scoring using ALL extracted heavy parities |f_hat_j(S)| >= tau
       across all output bits j (independent component sum: score(x) = sum_{j, S} f_hat_j(S) (-1)^{y_j + <S,x>}).
    Measures exact bit accuracy and exact full-input recovery rate!
    """
    N = 1 << n_in
    ys = [eval_fn(x) for x in range(N)]
    d1_weights: List[List[Tuple[int, float]]] = [[] for _ in range(n_in)]
    all_heavy: List[Tuple[int, int, float]] = []  # (out_bit, mask, coeff)
    total_buckets = 0

    for j in range(n_out):
        tb = [((ys[x] >> j) & 1) for x in range(N)]
        gl_res, bkts = goldreich_levin_bucket_search(tb, tau=tau)
        total_buckets += bkts
        for mask, c in gl_res:
            if mask == 0:
                continue
            all_heavy.append((j, mask, c))
            if mask.bit_count() == 1:
                i = mask.bit_length() - 1
                d1_weights[i].append((j, c))

    d1_bits_covered = sum(1 for i in range(n_in) if len(d1_weights[i]) > 0)
    d1_bit_acc_list = []
    map_bit_acc_list = []
    map_exact_hits = 0

    for x_true in test_inputs:
        y_obs = eval_fn(x_true)
        # Method A: Degree-1 linear independent bit vote
        correct_d1 = 0
        for i in range(n_in):
            score = 0.0
            for j, c in d1_weights[i]:
                y_sign = 1.0 if ((y_obs >> j) & 1) == 0 else -1.0
                # f_j(x) ~ c * (-1)^{x_i} => (-1)^{x_i} ~ sign(c * y_sign)
                score += c * y_sign
            if abs(score) < 1e-12:
                pred = 0  # uninformed tie -> 50% baseline
            else:
                pred = 0 if score > 0 else 1
            if pred == ((x_true >> i) & 1):
                correct_d1 += 1
        d1_bit_acc_list.append(correct_d1 / n_in)

        # Method B: Independent-component GL heavy-parity score over candidates
        if all_heavy:
            best_x = 0
            best_sc = -1e18
            # Precompute y_sign per j
            y_signs = [1.0 if ((y_obs >> j) & 1) == 0 else -1.0 for j in range(n_out)]
            for cand in range(N):
                sc = 0.0
                for j, mask, c in all_heavy:
                    par = 1.0 if ((cand & mask).bit_count() & 1) == 0 else -1.0
                    sc += c * y_signs[j] * par
                if sc > best_sc:
                    best_sc = sc
                    best_x = cand
            diff = (best_x ^ x_true).bit_count()
            map_bit_acc_list.append((n_in - diff) / n_in)
            if best_x == x_true:
                map_exact_hits += 1
        else:
            map_bit_acc_list.append(0.5)

    return {
        "tau": tau,
        "total_heavy_coeffs": len(all_heavy),
        "d1_bits_covered": d1_bits_covered,
        "d1_bit_acc": statistics.mean(d1_bit_acc_list),
        "gl_map_bit_acc": statistics.mean(map_bit_acc_list),
        "gl_map_exact_rate": map_exact_hits / len(test_inputs),
        "avg_gl_buckets_per_bit": total_buckets / n_out,
    }


def run_part3_recovery() -> Dict:
    print("\n" + "=" * 95)
    print("PART 3A: COMPONENT-WISE INPUT RECOVERY — MINI-SPN 8b (1R, 2R, 3R, 4R)")
    print("=" * 95)

    rng = random.Random(4141)
    test_xs = rng.sample(range(256), 32)
    fixed_key = 0xA5
    vt_spn_bal = build_balanced_vtree(list(range(1, 9)))

    spn_recovery = []
    print(
        f"{'Cipher':<14} | {'GL#(.15)':>8} {'D1_cov':>6} {'D1_acc':>7} {'GL_MAP':>7} {'Exact%':>7} | "
        f"{'SDD Peak':>8} | {'Forced bits after 1..8 output bits (easy->hard)':<40}"
    )
    print("-" * 116)

    for rounds in [1, 2, 3, 4]:
        cipher = uhs_bench.MiniSPN(8, rounds)
        eval_fn = lambda x, c=cipher: c.encrypt(x, fixed_key)
        gl_stats = gl_single_component_recovery_accuracy(8, 8, eval_fn, test_xs, tau=0.15)

        # Rank output bits by spectral entropy (easiest/lowest-frequency first)
        ys = [eval_fn(x) for x in range(256)]
        bit_h = []
        for j in range(8):
            tb = [((ys[x] >> j) & 1) for x in range(256)]
            p = analyze_spectrum(walsh_spectrum_pm1(tb))
            bit_h.append((p.h_spec, -p.max_nonconst, j))
        bit_h.sort()
        easy_order = [j for _, _, j in bit_h]

        # Progressive SDD assembly trace on secret_pt = 0x6D
        secret_pt = 0x6D
        target_ct = eval_fn(secret_pt)
        mgr = SDDManager(vt_spn_bal)
        bits_s, _ = compile_minispn_output_bits(mgr, rounds, 8, fixed_key=fixed_key, mode="plaintext")
        _, peak_s, _, trace = assemble_output_bits(mgr, bits_s, target_ct, easy_order, is_sdd=True)

        forced_seq = [e["forced_vars"] for e in trace]
        nodes_seq = [e["nodes"] for e in trace]
        print(
            f"{f'SPN-8b {rounds}R':<14} | {gl_stats['total_heavy_coeffs']:>8} {gl_stats['d1_bits_covered']:>4}/8 "
            f"{100*gl_stats['d1_bit_acc']:>6.1f}% {100*gl_stats['gl_map_bit_acc']:>6.1f}% {100*gl_stats['gl_map_exact_rate']:>6.1f}% | "
            f"{peak_s:>8} | forced={forced_seq}  nodes={nodes_seq}"
        )
        spn_recovery.append({
            "rounds": rounds,
            "gl_stats": gl_stats,
            "easy_order": easy_order,
            "peak_sdd": peak_s,
            "trace": trace,
        })

    # PART 3B: Binary Multiplier (4x4=8b, 5x5=10b, 6x6=12b) — Comparing Assembly Orders!
    print("\n" + "=" * 95)
    print("PART 3B: COMPONENT-WISE RECOVERY ON BINARY MULTIPLIER (8b M=143, 10b M=437, 12b M=3127)")
    print("=" * 95)

    mult_recovery = []
    for w, M, p_true, q_true in [(4, 143, 11, 13), (5, 437, 19, 23), (6, 3127, 53, 59)]:
        n_in = 2 * w
        n_out = 2 * w
        mask_w = (1 << w) - 1
        eval_fn = lambda x, mw=mask_w, ww=w: (x & mw) * ((x >> ww) & mw)

        # Spectral ranking of product bits M_0 .. M_{2w-1}
        N = 1 << n_in
        prods = [eval_fn(x) for x in range(N)]
        bit_h = []
        for j in range(n_out):
            tb = [((prods[x] >> j) & 1) for x in range(N)]
            p = analyze_spectrum(walsh_spectrum_pm1(tb))
            bit_h.append((p.h_spec, -p.max_nonconst, j))
        bit_h.sort()
        spectral_easy = [j for _, _, j in bit_h]
        spectral_hard = list(reversed(spectral_easy))
        lsb_order = list(range(n_out))
        msb_order = list(reversed(lsb_order))

        # Test GL single-component recovery on 32 random (p, q) inputs
        rng_m = random.Random(5000 + w)
        test_m = [rng_m.randint(2, (1 << w) - 1) | (rng_m.randint(2, (1 << w) - 1) << w) for _ in range(32)]
        gl_m = gl_single_component_recovery_accuracy(n_in, n_out, eval_fn, test_m, tau=0.15)

        interleaved = []
        for i in range(w):
            interleaved.append(i + 1)
            interleaved.append(w + i + 1)
        vt_bal = build_balanced_vtree(interleaved)

        print(f"\n[Multiplier {w}x{w} ({n_in}b): M={M} = {p_true} * {q_true}]")
        print(
            f"  Pure GL single-bit frequency recovery (tau=0.15): "
            f"heavy_coeffs={gl_m['total_heavy_coeffs']}, D1_covered={gl_m['d1_bits_covered']}/{n_in}, "
            f"D1_bit_acc={100*gl_m['d1_bit_acc']:.1f}%, GL_MAP_bit_acc={100*gl_m['gl_map_bit_acc']:.1f}%"
        )
        print(f"  Spectral easy-to-hard bit order: {['M_' + str(j) for j in spectral_easy]}")

        order_results = {}
        for oname, order in [
            ("Spectral Easy->Hard", spectral_easy),
            ("LSB->MSB (M0..)", lsb_order),
            ("MSB->LSB (M_top..)", msb_order),
            ("Hard->Easy (worst)", spectral_hard),
        ]:
            mgr = SDDManager(vt_bal)
            bits_s, _ = compile_multiplier_output_bits(mgr, w)
            nt_p = 0
            nt_q = 0
            for i in range(1, w):
                nt_p = mgr.or_(nt_p, mgr.lit(i + 1))
                nt_q = mgr.or_(nt_q, mgr.lit(w + i + 1))
            extra = mgr.and_(nt_p, nt_q)
            root_s, peak_s, peak_el_s, trace = assemble_output_bits(
                mgr, bits_s, M, order, is_sdd=True, extra_constraint=extra
            )
            assert mgr.model_count(root_s) == 2
            order_results[oname] = {"order": order, "peak_nodes": peak_s, "peak_elems": peak_el_s, "trace": trace}
            print(f"  Order {oname:<20}: peak_SDD_nodes={peak_s:4d} (elems={peak_el_s:4d})")

        # Print detailed step-by-step table for Spectral Easy->Hard
        print(f"\n  Detailed Easy-to-Hard Assembly Trace (M={M} = {p_true}*{q_true}, {n_in} input bits):")
        print(f"  {'Step':>4} {'Bit':<5} {'Val':>3} {'H_spec':>6} | {'Forced':>6} {'#Cand':>6} {'log2(#)':>7} | {'SDD_nodes':>9} {'SDD_elems':>9}")
        print("  " + "-" * 72)
        h_map = {j: h for h, _, j in bit_h}
        for e in order_results["Spectral Easy->Hard"]["trace"]:
            j = e["bit"]
            l2 = math.log2(e["models"]) if e["models"] > 0 else 0.0
            print(
                f"  {e['step']:>4} {f'M_{j}':<5} {e['bit_val']:>3} {h_map[j]:>6.3f} | "
                f"{e['forced_vars']:>4}/{n_in:<1} {e['models']:>6} {l2:>7.2f} | "
                f"{e['nodes']:>9} {e['elems']:>9}"
            )

        mult_recovery.append({
            "w": w,
            "M": M,
            "factors": [p_true, q_true],
            "gl_stats": gl_m,
            "bit_entropies": {j: h for h, _, j in bit_h},
            "orders": order_results,
        })

    return {"spn": spn_recovery, "mult": mult_recovery}


# ============================================================================
# MAIN RUNNER
# ============================================================================

def main() -> None:
    t_start = time.perf_counter()
    print("=" * 95)
    print("TRACK 41: REVERSE COMPONENT ASSEMBLY — CANONICAL SDD/d-DNNF + WALSH-HADAMARD / GOLDREICH-LEVIN")
    print("=" * 95)

    p1_struct = run_part1_structured()
    p1_circ = run_part1_circuits()
    p1_diam = run_part1_diamond_scaling()
    p2_spec = run_part2_spectra()
    p3_rec = run_part3_recovery()

    total_sec = time.perf_counter() - t_start
    print("\n" + "=" * 95)
    print(f"ALL TRACK 41 EXPERIMENTS & 100% VERIFICATIONS PASSED in {total_sec:.2f} s!")
    print("=" * 95)

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    payload = {
        "total_sec": total_sec,
        "part1_structured": p1_struct,
        "part1_circuits": p1_circ,
        "part1_diamond": p1_diam,
        "part2_spectra": p2_spec,
        "part3_recovery": p3_rec,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved JSON results to {out_path}")


if __name__ == "__main__":
    main()
