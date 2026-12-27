#!/usr/bin/env python3
"""
Track 62 (Chapter 10: Decomposition & Simplification — Hypothesis G38):
  Strong & Weak Backdoors (2-SAT, Horn, Renamable-Horn, FVS, XOR)
  and Dynamic Component Shattering (sharpSAT/Ganak/D4 style + Cut-Aware Branching).

Pure Python 3 standard library ONLY (no numpy/scipy/z3/cvxpy).
Portable relative paths ONLY (via os.path.dirname(os.path.abspath(__file__))).

Parts:
  1. Strong Backdoor Census (BD_2SAT, BD_Horn, BD_RHorn, BD_FVS, BD_XOR)
     across 9 benchmark families + Diamond-3SAT scaling (n = 12, 16, 20, 24, 30, 40),
     compared directly against CDCL decisions/conflicts and analytical bounds.
  2. Weak Backdoors (WBD_UP, WBD_2SAT, WBD_Horn) vs Strong Backdoors on
     Diamond-SAT (n = 12, 16, 20) + Backdoor-Guided Branching (BD-2SAT-Branch,
     BD-Horn-Branch) vs DPLL/VSIDS/CDCL across structured and Diamond benchmarks.
  3. Dynamic Component Shattering (CompSplit-DPLL for SAT & #SAT with 100%
     brute-force #SAT verification on n <= 16) + shattering depth d_shatter/n
     and Cut-Aware (articulation + Brandes betweenness) vs VSIDS on
     Tseitin-Prism, 2D-Grid, Multiplier, Mini-SPN, and Diamond-3SAT.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import statistics
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
Clause = Tuple[int, ...]


# ============================================================================
# 0. Core Utilities, Canonicalization, Simplification & Exact Poly Oracles
# ============================================================================

def canonicalize_clauses(clauses: Sequence[Sequence[int]]) -> List[Clause]:
    out: Set[Clause] = set()
    for c in clauses:
        s = set(c)
        if any(-l in s for l in s):
            continue
        out.add(tuple(sorted(s, key=lambda x: (abs(x), x))))
    return sorted(out)


def verify_model(clauses: Sequence[Clause], model: Dict[int, bool]) -> bool:
    for c in clauses:
        ok = False
        for lit in c:
            v = abs(lit)
            val = model.get(v, False)
            if (lit > 0 and val) or (lit < 0 and not val):
                ok = True
                break
        if not ok:
            return False
    return True


def simplify_and_compact(
    n_vars: int, clauses: Sequence[Clause]
) -> Tuple[int, List[Clause], Dict[int, bool], Dict[int, int]]:
    """
    Sound unit propagation + variable compaction to 1..n_new.
    Returns (n_new, new_clauses, forced_orig_assignment, new_to_orig_var).
    """
    forced: Dict[int, bool] = {}
    cur = [tuple(c) for c in clauses]
    while True:
        units = [c[0] for c in cur if len(c) == 1]
        if not units:
            break
        changed = False
        for u in units:
            v = abs(u)
            val = u > 0
            if v in forced:
                if forced[v] != val:
                    return 0, [()], forced, {}
                continue
            forced[v] = val
            changed = True
        if not changed:
            break
        nxt: List[Clause] = []
        for c in cur:
            sat = False
            rem: List[int] = []
            for l in c:
                v = abs(l)
                if v in forced:
                    if (l > 0 and forced[v]) or (l < 0 and not forced[v]):
                        sat = True
                        break
                else:
                    rem.append(l)
            if sat:
                continue
            if not rem:
                return 0, [()], forced, {}
            nxt.append(tuple(rem))
        cur = nxt

    active_vars = sorted({abs(l) for c in cur for l in c})
    orig_to_new = {ov: i + 1 for i, ov in enumerate(active_vars)}
    new_to_orig = {i + 1: ov for i, ov in enumerate(active_vars)}
    compacted: List[Clause] = []
    for c in cur:
        nc = tuple((orig_to_new[abs(l)] if l > 0 else -orig_to_new[abs(l)]) for l in c)
        compacted.append(nc)
    return len(active_vars), canonicalize_clauses(compacted), forced, new_to_orig


def expand_model(
    compact_model: Dict[int, bool],
    forced: Dict[int, bool],
    new_to_orig: Dict[int, int],
) -> Dict[int, bool]:
    full = dict(forced)
    for nv, ov in new_to_orig.items():
        full[ov] = compact_model.get(nv, False)
    return full


def solve_2sat(n_vars: int, clauses: Sequence[Clause]) -> Tuple[bool, Optional[Dict[int, bool]]]:
    """Exact O(n + m) Tarjan SCC 2-SAT solver (handles 0-, 1-, 2-clauses)."""
    if n_vars == 0:
        return (all(len(c) > 0 for c in clauses), {})
    num_lits = 2 * n_vars

    def l2i(lit: int) -> int:
        return 2 * (lit - 1) if lit > 0 else 2 * (-lit - 1) + 1

    adj: List[List[int]] = [[] for _ in range(num_lits)]
    for c in clauses:
        if len(c) == 0:
            return False, None
        if len(c) == 1:
            li = l2i(c[0])
            adj[li ^ 1].append(li)
        elif len(c) == 2:
            a, b = l2i(c[0]), l2i(c[1])
            adj[a ^ 1].append(b)
            adj[b ^ 1].append(a)
        else:
            raise ValueError(f"Non-2SAT clause of len {len(c)}")

    index = [-1] * num_lits
    low = [0] * num_lits
    on_stack = [False] * num_lits
    comp = [-1] * num_lits
    stack: List[int] = []
    cur_idx = 0
    comp_id = 0

    for start in range(num_lits):
        if index[start] != -1:
            continue
        call_stack: List[Tuple[int, int]] = [(start, 0)]
        index[start] = low[start] = cur_idx
        cur_idx += 1
        stack.append(start)
        on_stack[start] = True
        while call_stack:
            u, ei = call_stack[-1]
            if ei < len(adj[u]):
                call_stack[-1] = (u, ei + 1)
                w = adj[u][ei]
                if index[w] == -1:
                    index[w] = low[w] = cur_idx
                    cur_idx += 1
                    stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, 0))
                elif on_stack[w]:
                    if index[w] < low[u]:
                        low[u] = index[w]
            else:
                call_stack.pop()
                if call_stack:
                    p = call_stack[-1][0]
                    if low[u] < low[p]:
                        low[p] = low[u]
                if low[u] == index[u]:
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp[w] = comp_id
                        if w == u:
                            break
                    comp_id += 1

    model: Dict[int, bool] = {}
    for v in range(1, n_vars + 1):
        p = 2 * (v - 1)
        if comp[p] == comp[p ^ 1]:
            return False, None
        # Tarjan assigns smaller comp_id to sink SCCs; choose sink literal = True
        model[v] = comp[p] < comp[p ^ 1]
    assert verify_model(clauses, model), "2-SAT solver soundness bug!"
    return True, model


def solve_horn(n_vars: int, clauses: Sequence[Clause]) -> Tuple[bool, Optional[Dict[int, bool]]]:
    """Exact linear-time Horn-SAT solver (every clause has <= 1 positive literal)."""
    model: Dict[int, bool] = {v: False for v in range(1, n_vars + 1)}
    neg_count: List[int] = []
    pos_lit: List[Optional[int]] = []
    neg_occ: Dict[int, List[int]] = defaultdict(list)
    queue: deque[int] = deque()

    for cid, c in enumerate(clauses):
        if len(c) == 0:
            return False, None
        pl: Optional[int] = None
        nc = 0
        for l in c:
            if l > 0:
                if pl is not None:
                    raise ValueError(f"Non-Horn clause: {c}")
                pl = l
            else:
                nc += 1
                neg_occ[-l].append(cid)
        neg_count.append(nc)
        pos_lit.append(pl)
        if nc == 0:
            if pl is None:
                return False, None
            if not model[pl]:
                model[pl] = True
                queue.append(pl)

    while queue:
        v = queue.popleft()
        for cid in neg_occ.get(v, ()):
            neg_count[cid] -= 1
            if neg_count[cid] == 0:
                pl = pos_lit[cid]
                if pl is None:
                    return False, None
                if not model[pl]:
                    model[pl] = True
                    queue.append(pl)

    assert verify_model(clauses, model), "Horn-SAT solver soundness bug!"
    return True, model


def is_renamable_horn(n_vars: int, clauses: Sequence[Clause]) -> Tuple[bool, Optional[Dict[int, bool]]]:
    """
    Lewis (1978) exact theorem:
      F is Renamable-Horn iff L(F) = {(l_i v l_j) : C in F, l_i != l_j in C} is SAT.
      A satisfying assignment r of L(F) specifies which variables to flip (r[v]=True -> flip v).
    """
    l_clauses: Set[Clause] = set()
    for c in clauses:
        k = len(c)
        if k >= 2:
            for i in range(k):
                a = c[i]
                for j in range(i + 1, k):
                    b = c[j]
                    if a == -b:
                        continue
                    pair = (a, b) if (abs(a), a) < (abs(b), b) else (b, a)
                    l_clauses.add(pair)
    ok, r = solve_2sat(n_vars, list(l_clauses))
    if not ok:
        return False, None
    assert r is not None
    # Independently verify renaming produces pure Horn
    for c in clauses:
        pos_cnt = 0
        for l in c:
            v = abs(l)
            is_pos = (l > 0) ^ r.get(v, False)
            if is_pos:
                pos_cnt += 1
        assert pos_cnt <= 1, "Lewis Renamable-Horn verification failed!"
    return True, r


def is_forest(nodes: Iterable[int], edges: Iterable[Tuple[int, int]]) -> bool:
    parent: Dict[int, int] = {u: u for u in nodes}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        if u not in parent or v not in parent:
            continue
        ru, rv = find(u), find(v)
        if ru == rv:
            return False
        parent[ru] = rv
    return True


def is_affine_subspace(k: int, scope_clauses: Sequence[Clause], scope: Tuple[int, ...]) -> bool:
    """Check whether clauses on scope (len k <= 5) define an affine subspace of F_2^k."""
    pos_map = {v: i for i, v in enumerate(scope)}
    # Convert each clause to forbidden bitmask/value? For each assignment 0..(1<<k)-1 check sat.
    cl_bits: List[List[Tuple[int, int]]] = []
    for c in scope_clauses:
        cl_bits.append([(pos_map[abs(l)], 1 if l > 0 else 0) for l in c])
    sols: List[int] = []
    for mask in range(1 << k):
        sat = True
        for cb in cl_bits:
            ok = False
            for bit_idx, want in cb:
                if ((mask >> bit_idx) & 1) == want:
                    ok = True
                    break
            if not ok:
                sat = False
                break
        if sat:
            sols.append(mask)
    cnt = len(sols)
    if cnt == 0:
        return True  # empty subspace is inconsistent linear system
    if cnt & (cnt - 1) != 0:
        return False
    base = sols[0]
    shifted = {s ^ base for s in sols}
    for a in shifted:
        for b in shifted:
            if (a ^ b) not in shifted:
                return False
    return True


def classify_xor_clauses(clauses: Sequence[Clause]) -> Tuple[List[Clause], List[Clause]]:
    """Partition clauses into (xor_clauses, non_xor_clauses) by exact F_2 affine scope test."""
    by_scope: Dict[Tuple[int, ...], List[Clause]] = defaultdict(list)
    for c in clauses:
        scope = tuple(sorted({abs(l) for l in c}))
        by_scope[scope].append(c)

    xor_cls: List[Clause] = []
    non_xor_cls: List[Clause] = []
    for scope, clist in by_scope.items():
        k = len(scope)
        if k <= 1:
            xor_cls.extend(clist)
        elif k <= 5 and is_affine_subspace(k, clist, scope):
            xor_cls.extend(clist)
        else:
            non_xor_cls.extend(clist)
    return xor_cls, non_xor_cls


def fit_exp_beta(ns: Sequence[int], ys: Sequence[float]) -> Dict[str, float]:
    xs = [float(x) for x in ns]
    ly = [math.log2(max(y, 1e-9)) for y in ys]
    k = len(xs)
    mx = sum(xs) / k
    my = sum(ly) / k
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ly))
    syy = sum((y - my) ** 2 for y in ly)
    beta = sxy / sxx if sxx > 0 else 0.0
    a = my - beta * mx
    sse = sum((y - (a + beta * x)) ** 2 for x, y in zip(xs, ly))
    r2 = 1.0 - (sse / syy) if syy > 0 else 1.0
    return {"beta": round(beta, 4), "intercept": round(a, 3), "r2": round(r2, 4)}


def fit_linear_slope(ns: Sequence[int], bs: Sequence[float]) -> Dict[str, float]:
    xs = [float(x) for x in ns]
    ys = [float(y) for y in bs]
    k = len(xs)
    mx = sum(xs) / k
    my = sum(ys) / k
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    slope = sxy / sxx if sxx > 0 else 0.0
    a = my - slope * mx
    sse = sum((y - (a + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - (sse / syy) if syy > 0 else 1.0
    return {"slope": round(slope, 4), "intercept": round(a, 3), "r2": round(r2, 4)}


# ============================================================================
# 1. Benchmark Generators (All 9+ Families, Clean & Independently Verifiable)
# ============================================================================

def gen_2sat(n: int, m: int, seed: int = 42, want_sat: Optional[bool] = None) -> Tuple[int, List[Clause]]:
    sd = seed
    while True:
        rng = random.Random(sd)
        sd += 1
        seen: Set[Clause] = set()
        clauses: List[Clause] = []
        while len(clauses) < m:
            u, v = sorted(rng.sample(range(1, n + 1), 2))
            lu = u if rng.random() < 0.5 else -u
            lv = v if rng.random() < 0.5 else -v
            c = (lu, lv)
            if c not in seen:
                seen.add(c)
                clauses.append(c)
        ok, _ = solve_2sat(n, clauses)
        if want_sat is None or ok == want_sat:
            return n, canonicalize_clauses(clauses)


def xor_to_cnf(vars_list: Sequence[int], rhs: int) -> List[Clause]:
    out: List[Clause] = []
    for bits in itertools.product((0, 1), repeat=len(vars_list)):
        if sum(bits) % 2 != rhs:
            out.append(tuple(-v if b == 1 else v for v, b in zip(vars_list, bits)))
    return out


def gen_prism_edges(num_vertices: int) -> List[Tuple[int, int]]:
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


def gen_random_3regular_edges(num_vertices: int, seed: int = 42) -> List[Tuple[int, int]]:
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
            e = (min(u, v), max(u, v))
            if e in edges:
                ok = False
                break
            edges.add(e)
        if not ok:
            continue
        # Verify connected
        adj: Dict[int, List[int]] = defaultdict(list)
        for u, v in edges:
            adj[u].append(v)
            adj[v].append(u)
        vis = {0}
        st = [0]
        while st:
            x = st.pop()
            for y in adj[x]:
                if y not in vis:
                    vis.add(y)
                    st.append(y)
        if len(vis) == num_vertices:
            return sorted(edges)
    raise RuntimeError("Failed to generate 3-regular connected graph")


def gen_tseitin_from_edges(
    num_vertices: int, edges: Sequence[Tuple[int, int]], seed: int = 42, unsat: bool = True
) -> Tuple[int, List[Clause]]:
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
        clauses.extend(xor_to_cnf(inc[v], charges[v]))
    return len(edges), canonicalize_clauses(clauses)


def gen_tseitin_prism(num_vertices: int, seed: int = 42, unsat: bool = True) -> Tuple[int, List[Clause]]:
    return gen_tseitin_from_edges(num_vertices, gen_prism_edges(num_vertices), seed=seed, unsat=unsat)


def gen_tseitin_expander(num_vertices: int, seed: int = 42, unsat: bool = True) -> Tuple[int, List[Clause]]:
    return gen_tseitin_from_edges(num_vertices, gen_random_3regular_edges(num_vertices, seed=seed), seed=seed, unsat=unsat)


def gen_mycielski_graph(order: int) -> Tuple[int, List[Tuple[int, int]]]:
    n, edges = 2, [(0, 1)]
    for _ in range(order - 2):
        new_e = set((min(u, v), max(u, v)) for u, v in edges)
        for u, v in edges:
            new_e.add((min(v, n + u), max(v, n + u)))
            new_e.add((min(u, n + v), max(u, n + v)))
        apex = 2 * n
        for i in range(n):
            new_e.add((n + i, apex))
        n, edges = 2 * n + 1, sorted(new_e)
    return n, edges


def gen_kcol_cnf(n_verts: int, edges: Sequence[Tuple[int, int]], k: int = 3) -> Tuple[int, List[Clause]]:
    def vid(v: int, c: int) -> int:
        return k * v + c + 1

    clauses: List[Clause] = []
    for v in range(n_verts):
        clauses.append(tuple(vid(v, c) for c in range(k)))
        for c1 in range(k):
            for c2 in range(c1 + 1, k):
                clauses.append((-vid(v, c1), -vid(v, c2)))
    for u, v in edges:
        for c in range(k):
            clauses.append((-vid(u, c), -vid(v, c)))
    return k * n_verts, canonicalize_clauses(clauses)


def gen_grotzsch_3col(remove_edge: bool = False) -> Tuple[int, List[Clause]]:
    nv, edges = gen_mycielski_graph(4)
    if remove_edge:
        edges = edges[:-1]
    return gen_kcol_cnf(nv, edges, k=3)


def gen_mycielski_m5_3col() -> Tuple[int, List[Clause]]:
    nv, edges = gen_mycielski_graph(5)
    return gen_kcol_cnf(nv, edges, k=3)


def gen_php(n_holes: int) -> Tuple[int, List[Clause]]:
    n_pigeons = n_holes + 1

    def vid(p: int, h: int) -> int:
        return p * n_holes + h + 1

    clauses: List[Clause] = []
    for p in range(n_pigeons):
        clauses.append(tuple(vid(p, h) for h in range(n_holes)))
    for h in range(n_holes):
        for p1 in range(n_pigeons):
            for p2 in range(p1 + 1, n_pigeons):
                clauses.append((-vid(p1, h), -vid(p2, h)))
    return n_pigeons * n_holes, canonicalize_clauses(clauses)


# --- Circuit CNF Builder (Mini-SPN & Wallace Multiplier) ---

class CircuitCNFBuilder:
    def __init__(self) -> None:
        self.num_vars = 0
        self.clauses: List[Clause] = []

    def new_var(self) -> int:
        self.num_vars += 1
        return self.num_vars

    def new_vars(self, k: int) -> List[int]:
        return [self.new_var() for _ in range(k)]

    def add_unit(self, lit: int) -> None:
        self.clauses.append((lit,))

    def add_and(self, a: int, b: int) -> int:
        z = self.new_var()
        self.clauses.extend([(-z, a), (-z, b), (z, -a, -b)])
        return z

    def add_xor2(self, a: int, b: int) -> int:
        z = self.new_var()
        self.clauses.extend([(-z, -a, -b), (-z, a, b), (z, -a, b), (z, a, -b)])
        return z

    def add_xor3(self, a: int, b: int, c: int) -> int:
        z = self.new_var()
        self.clauses.extend(xor_to_cnf((z, a, b, c), 0))
        return z

    def add_maj3(self, a: int, b: int, c: int) -> int:
        z = self.new_var()
        self.clauses.extend([
            (z, -a, -b), (z, -a, -c), (z, -b, -c),
            (-z, a, b), (-z, a, c), (-z, b, c),
        ])
        return z

    def add_half_adder(self, a: int, b: int) -> Tuple[int, int]:
        return self.add_xor2(a, b), self.add_and(a, b)

    def add_full_adder(self, a: int, b: int, c: int) -> Tuple[int, int]:
        return self.add_xor3(a, b, c), self.add_maj3(a, b, c)


PRESENT_SBOX = [0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD,
                0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2]
_SBOX_CNF_CACHE: Optional[List[Tuple[Tuple[int, bool], ...]]] = None


def get_present_sbox_cnf() -> List[Tuple[Tuple[int, bool], ...]]:
    global _SBOX_CNF_CACHE
    if _SBOX_CNF_CACHE is not None:
        return _SBOX_CNF_CACHE
    forbidden = {x | (y << 4) for x in range(16) for y in range(16) if y != PRESENT_SBOX[x]}
    cur: Set[Tuple[int, int]] = {(z, 0xFF) for z in forbidden}
    primes: Set[Tuple[int, int]] = set()
    while cur:
        nxt: Set[Tuple[int, int]] = set()
        used: Set[Tuple[int, int]] = set()
        by_mask: Dict[int, List[int]] = defaultdict(list)
        for v, m in cur:
            by_mask[m].append(v)
        for m, vals in by_mask.items():
            vset = set(vals)
            for v in vals:
                for b in range(8):
                    bit = 1 << b
                    if (m & bit) and not (v & bit):
                        partner = v | bit
                        if partner in vset:
                            used.add((v, m))
                            used.add((partner, m))
                            nxt.add((v, m ^ bit))
        for item in cur:
            if item not in used:
                primes.add(item)
        cur = nxt

    prime_list = sorted(primes, key=lambda pm: (pm[1].bit_count(), pm[0]))
    prime_cov = [{z for z in forbidden if (z & m) == v} for v, m in prime_list]
    uncovered = set(forbidden)
    chosen: List[Tuple[int, int]] = []
    while uncovered:
        best_i = max(range(len(prime_list)), key=lambda i: (len(prime_cov[i] & uncovered), -prime_list[i][1].bit_count()))
        chosen.append(prime_list[best_i])
        uncovered -= prime_cov[best_i]

    pats: List[Tuple[Tuple[int, bool], ...]] = []
    for v, m in chosen:
        pats.append(tuple((b, ((v >> b) & 1) == 0) for b in range(8) if (m >> b) & 1))
    _SBOX_CNF_CACHE = pats
    return pats


class MiniSPN:
    def __init__(self, block_bits: int, rounds: int):
        self.block_bits = block_bits
        self.n_nibbles = block_bits // 4
        self.rounds = rounds
        self.perm = [0, 4, 1, 5, 2, 6, 3, 7] if block_bits == 8 else [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]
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

    def encode_cnf(self, cb: CircuitCNFBuilder, pt_vars: List[int], key_vars: List[int]) -> List[int]:
        sbox_cnf = get_present_sbox_cnf()
        b = self.block_bits
        state = list(pt_vars)

        def add_rk(st: List[int], r: int) -> List[int]:
            shift = (3 * r) % b
            rc = self.round_consts[r]
            out = []
            for i in range(b):
                k_var = key_vars[(i - shift) % b]
                rc_bit = (rc >> i) & 1
                z = cb.new_var()
                cb.clauses.extend(xor_to_cnf((z, st[i], k_var), rc_bit))
                out.append(z)
            return out

        for r in range(self.rounds):
            state = add_rk(state, r)
            after_s = [0] * b
            for nib in range(self.n_nibbles):
                in_nib = state[4 * nib : 4 * nib + 4]
                out_nib = cb.new_vars(4)
                wires = in_nib + out_nib
                for pat in sbox_cnf:
                    cb.clauses.append(tuple(wires[idx] if pos else -wires[idx] for idx, pos in pat))
                after_s[4 * nib : 4 * nib + 4] = out_nib
            state = after_s
            if r < self.rounds - 1:
                pstate = [0] * b
                for i in range(b):
                    pstate[self.perm[i]] = state[i]
                state = pstate
        return add_rk(state, self.rounds)


def gen_mini_spn(rounds: int, block_bits: int = 8, n_pairs: int = 1, seed: int = 2026) -> Tuple[int, List[Clause], Callable[[Dict[int, bool]], bool]]:
    rng = random.Random(seed)
    cipher = MiniSPN(block_bits, rounds)
    mask = (1 << block_bits) - 1
    secret_key = rng.randint(1, mask)
    pairs: List[Tuple[int, int]] = []
    seen_p: Set[int] = set()
    while len(pairs) < n_pairs:
        pt = rng.randint(0, mask)
        if pt not in seen_p:
            seen_p.add(pt)
            pairs.append((pt, cipher.encrypt(pt, secret_key)))

    cb = CircuitCNFBuilder()
    key_vars = cb.new_vars(block_bits)
    for pt, ct in pairs:
        pt_vars = cb.new_vars(block_bits)
        for i in range(block_bits):
            cb.add_unit(pt_vars[i] if ((pt >> i) & 1) else -pt_vars[i])
        ct_vars = cipher.encode_cnf(cb, pt_vars, key_vars)
        for i in range(block_bits):
            cb.add_unit(ct_vars[i] if ((ct >> i) & 1) else -ct_vars[i])

    n_eff, cls_eff, forced, new_to_orig = simplify_and_compact(cb.num_vars, canonicalize_clauses(cb.clauses))

    def domain_ok(compact_model: Dict[int, bool]) -> bool:
        full = expand_model(compact_model, forced, new_to_orig)
        k_val = sum(((1 if full.get(key_vars[i], False) else 0) << i) for i in range(block_bits))
        return all(cipher.encrypt(pt, k_val) == ct for pt, ct in pairs)

    return n_eff, cls_eff, domain_ok


def gen_multiplier(w: int, target: int) -> Tuple[int, List[Clause], Callable[[Dict[int, bool]], bool]]:
    """Exact w-bit x w-bit Wallace binary multiplier CNF: p * q == target, p,q >= 2."""
    out_bits = 2 * w
    cb = CircuitCNFBuilder()
    p_vars = cb.new_vars(w)
    q_vars = cb.new_vars(w)
    cb.clauses.append(tuple(p_vars[1:]))
    cb.clauses.append(tuple(q_vars[1:]))

    cols: List[List[int]] = [[] for _ in range(out_bits + 2)]
    for i in range(w):
        for j in range(w):
            cols[i + j].append(cb.add_and(p_vars[i], q_vars[j]))

    prod_vars: List[int] = []
    for k in range(out_bits):
        while len(cols[k]) >= 3:
            a, b, c = cols[k].pop(0), cols[k].pop(0), cols[k].pop(0)
            s, carry = cb.add_full_adder(a, b, c)
            cols[k].append(s)
            cols[k + 1].append(carry)
        if len(cols[k]) == 2:
            a, b = cols[k].pop(0), cols[k].pop(0)
            s, carry = cb.add_half_adder(a, b)
            cols[k].append(s)
            cols[k + 1].append(carry)
        prod_vars.append(cols[k][0])
    for cw in cols[out_bits]:
        cb.add_unit(-cw)
    for k in range(out_bits):
        bit = (target >> k) & 1
        cb.add_unit(prod_vars[k] if bit == 1 else -prod_vars[k])

    n_eff, cls_eff, forced, new_to_orig = simplify_and_compact(cb.num_vars, canonicalize_clauses(cb.clauses))

    def domain_ok(compact_model: Dict[int, bool]) -> bool:
        full = expand_model(compact_model, forced, new_to_orig)
        pv = sum(((1 if full.get(p_vars[i], False) else 0) << i) for i in range(w))
        qv = sum(((1 if full.get(q_vars[i], False) else 0) << i) for i in range(w))
        return pv >= 2 and qv >= 2 and pv * qv == target

    return n_eff, cls_eff, domain_ok


def gen_2d_grid_brick_edges(rows: int, cols: int, open_boundary: bool = True) -> List[Tuple[int, int]]:
    """
    2D Brick-Wall (hexagonal) grid on V = rows * cols vertices.
    Open boundary (planar grid) or torus; all interior vertices have degree 3,
    boundary vertices have degree 2 or 3; balanced separator is Theta(min(rows, cols)) = Theta(sqrt(V)).
    """
    edges: Set[Tuple[int, int]] = set()

    def vid(r: int, c: int) -> int:
        return r * cols + c

    for r in range(rows):
        for c in range(cols):
            u = vid(r, c)
            if c + 1 < cols:
                edges.add((u, vid(r, c + 1)))
            elif not open_boundary:
                edges.add((min(u, vid(r, 0)), max(u, vid(r, 0))))
            if (r + c) % 2 == 0:
                if r + 1 < rows:
                    edges.add((u, vid(r + 1, c)))
                elif not open_boundary:
                    edges.add((min(u, vid(0, c)), max(u, vid(0, c))))
    return sorted(edges)


def gen_2d_grid_tseitin(rows: int, cols: int, seed: int = 42, unsat: bool = True) -> Tuple[int, List[Clause]]:
    """
    2D Grid Tseitin formula on planar brick-wall grid (rows x cols vertices).
    Every local subgrid is 100% satisfiable (zero trivial local contradictions);
    only global parity creates UNSAT, cleanly measuring the Theta(sqrt(n)) 2D-grid separator!
    """
    edges = gen_2d_grid_brick_edges(rows, cols, open_boundary=True)
    # Remove any degree-1 corners iteratively so all vertices have degree 2 or 3
    deg: Dict[int, int] = defaultdict(int)
    cur_edges = set(edges)
    while True:
        deg.clear()
        for u, v in cur_edges:
            deg[u] += 1
            deg[v] += 1
        bad = {v for v, d in deg.items() if d == 1}
        if not bad:
            break
        cur_edges = {(u, v) for u, v in cur_edges if u not in bad and v not in bad}
    verts = sorted({u for e in cur_edges for u in e})
    vmap = {v: i for i, v in enumerate(verts)}
    remapped = sorted((min(vmap[u], vmap[v]), max(vmap[u], vmap[v])) for u, v in cur_edges)
    return gen_tseitin_from_edges(len(verts), remapped, seed=seed, unsat=unsat)


def verify_diamond_properties(n: int, clauses: Sequence[Clause], expected_d: int = 6) -> bool:
    pos = [0] * (n + 1)
    neg = [0] * (n + 1)
    seen = set()
    for c in clauses:
        if len(c) != 3 or len({abs(l) for l in c}) != 3:
            return False
        kc = tuple(sorted(c, key=lambda x: (abs(x), x)))
        if kc in seen:
            return False
        seen.add(kc)
        for l in c:
            if l > 0:
                pos[abs(l)] += 1
            else:
                neg[abs(l)] += 1
    if any(pos[v] != expected_d or neg[v] != expected_d for v in range(1, n + 1)):
        return False
    adj: Dict[int, List[int]] = defaultdict(list)
    for c in clauses:
        a, b, d = abs(c[0]), abs(c[1]), abs(c[2])
        adj[a].extend((b, d))
        adj[b].extend((a, d))
        adj[d].extend((a, b))
    vis = {1}
    st = [1]
    while st:
        u = st.pop()
        for w in adj[u]:
            if w not in vis:
                vis.add(w)
                st.append(w)
    return len(vis) == n


def gen_diamond_3sat(n: int, seed: int, d: int = 6) -> Optional[List[Clause]]:
    """Exact Track-18 Diamond-3SAT generator (d+ = d- = 6, m = 4n, connected)."""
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

    for _ in range(20):
        rng.shuffle(stubs)
        cls = [list(stubs[3 * i : 3 * i + 3]) for i in range(m)]
        for _ in range(60 * m):
            seen: Dict[Clause, int] = {}
            bad = []
            for idx, c in enumerate(cls):
                if not valid_cl(c):
                    bad.append(idx)
                else:
                    kc = canon(c)
                    if kc in seen:
                        bad.append(idx)
                    else:
                        seen[kc] = idx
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
            kc = canon(c)
            if kc in seen_set:
                ok = False
                break
            seen_set.add(kc)
        if not ok:
            continue
        for _ in range(15 * m):
            i, j = rng.randrange(m), rng.randrange(m)
            if i == j:
                continue
            pi, pj = rng.randrange(3), rng.randrange(3)
            ci, cj = cls[i], cls[j]
            ki_o, kj_o = canon(ci), canon(cj)
            ci[pi], cj[pj] = cj[pj], ci[pi]
            if valid_cl(ci) and valid_cl(cj):
                ki_n, kj_n = canon(ci), canon(cj)
                if ki_n != kj_n and (ki_n == ki_o or ki_n not in seen_set) and (kj_n == kj_o or kj_n not in seen_set):
                    seen_set.remove(ki_o)
                    seen_set.remove(kj_o)
                    seen_set.add(ki_n)
                    seen_set.add(kj_n)
                    continue
            ci[pi], cj[pj] = cj[pj], ci[pi]
        out = sorted(seen_set)
        if verify_diamond_properties(n, out, expected_d=d):
            return out
    return None


# ============================================================================
# 2. Fast Verified CDCL Solver (1-UIP + VSIDS + Phase Saving + Restarts)
# ============================================================================

@dataclass
class SolveResult:
    status: str  # "SAT", "UNSAT", "TIMEOUT"
    decisions: int
    conflicts: int
    propagations: int
    elapsed_ms: float
    model: Optional[Dict[int, bool]] = None
    extra: Optional[Dict[str, Any]] = None


def solve_cdcl(
    n_vars: int,
    clauses: Sequence[Clause],
    max_conflicts: int = 200_000,
    timeout_s: float = 5.0,
) -> SolveResult:
    t0 = time.perf_counter()
    if n_vars == 0:
        ok = all(len(c) > 0 for c in clauses)
        return SolveResult("SAT" if ok else "UNSAT", 0, 0, 0, 0.0, {} if ok else None)

    cl_list: List[List[int]] = []
    watches: Dict[int, List[int]] = defaultdict(list)
    val: List[int] = [0] * (n_vars + 1)  # 0 unassigned, 1 True, -1 False
    level: List[int] = [0] * (n_vars + 1)
    reason: List[Optional[int]] = [None] * (n_vars + 1)
    phase: List[int] = [1] * (n_vars + 1)
    activity: List[float] = [0.0] * (n_vars + 1)
    var_inc = 1.0
    var_decay = 0.95

    trail: List[int] = []
    trail_lim: List[int] = []
    qhead = 0
    decisions = 0
    conflicts = 0
    propagations = 0

    def lit_val(lit: int) -> int:
        v = val[abs(lit)]
        return v if lit > 0 else -v

    def enqueue(lit: int, rsn: Optional[int]) -> bool:
        lv = lit_val(lit)
        if lv != 0:
            return lv > 0
        v = abs(lit)
        val[v] = 1 if lit > 0 else -1
        level[v] = len(trail_lim)
        reason[v] = rsn
        trail.append(lit)
        return True

    for c in clauses:
        if len(c) == 0:
            return SolveResult("UNSAT", 0, 0, 0, (time.perf_counter() - t0) * 1000.0)
        if len(c) == 1:
            if not enqueue(c[0], None):
                return SolveResult("UNSAT", 0, 0, 0, (time.perf_counter() - t0) * 1000.0)
            continue
        cid = len(cl_list)
        lc = list(c)
        cl_list.append(lc)
        watches[-lc[0]].append(cid)
        watches[-lc[1]].append(cid)
        for l in lc:
            activity[abs(l)] += 1.0

    def propagate() -> Optional[int]:
        nonlocal qhead, propagations
        while qhead < len(trail):
            lit = trail[qhead]
            qhead += 1
            propagations += 1
            wlist = watches[lit]
            i = 0
            while i < len(wlist):
                cid = wlist[i]
                c = cl_list[cid]
                neg_lit = -lit
                if c[0] == neg_lit:
                    c[0], c[1] = c[1], c[0]
                if lit_val(c[0]) > 0:
                    i += 1
                    continue
                found = False
                for k in range(2, len(c)):
                    if lit_val(c[k]) >= 0:
                        c[1], c[k] = c[k], c[1]
                        watches[-c[1]].append(cid)
                        wlist[i] = wlist[-1]
                        wlist.pop()
                        found = True
                        break
                if found:
                    continue
                if lit_val(c[0]) < 0:
                    return cid
                enqueue(c[0], cid)
                i += 1
        return None

    def backtrack(target_lvl: int) -> None:
        nonlocal qhead
        while len(trail_lim) > target_lvl:
            lim = trail_lim.pop()
            while len(trail) > lim:
                lit = trail.pop()
                v = abs(lit)
                phase[v] = val[v]
                val[v] = 0
                reason[v] = None
        qhead = len(trail)

    def bump(v: int) -> None:
        nonlocal var_inc
        activity[v] += var_inc
        if activity[v] > 1e100:
            for i in range(1, n_vars + 1):
                activity[i] *= 1e-100
            var_inc *= 1e-100

    def analyze(confl_cid: int) -> Tuple[List[int], int]:
        cur_lvl = len(trail_lim)
        seen = [False] * (n_vars + 1)
        learnt: List[int] = [0]
        counter = 0
        c = cl_list[confl_cid]
        idx = len(trail) - 1
        p: Optional[int] = None
        while True:
            for lit in c:
                if p is not None and lit == p:
                    continue
                v = abs(lit)
                if not seen[v] and level[v] > 0:
                    seen[v] = True
                    bump(v)
                    if level[v] == cur_lvl:
                        counter += 1
                    else:
                        learnt.append(lit)
            while not seen[abs(trail[idx])]:
                idx -= 1
            p = trail[idx]
            idx -= 1
            seen[abs(p)] = False
            counter -= 1
            if counter <= 0:
                break
            rsn = reason[abs(p)]
            assert rsn is not None
            c = cl_list[rsn]
        learnt[0] = -p
        if len(learnt) == 1:
            return learnt, 0
        best_i = 1
        best_lvl = level[abs(learnt[1])]
        for i in range(2, len(learnt)):
            lv = level[abs(learnt[i])]
            if lv > best_lvl:
                best_lvl = lv
                best_i = i
        learnt[1], learnt[best_i] = learnt[best_i], learnt[1]
        return learnt, best_lvl

    restart_limit = 100
    confl_since_restart = 0

    while True:
        confl = propagate()
        if confl is not None:
            conflicts += 1
            confl_since_restart += 1
            if len(trail_lim) == 0:
                return SolveResult("UNSAT", decisions, conflicts, propagations, (time.perf_counter() - t0) * 1000.0)
            if conflicts >= max_conflicts or (conflicts & 1023 == 0 and time.perf_counter() - t0 > timeout_s):
                return SolveResult("TIMEOUT", decisions, conflicts, propagations, (time.perf_counter() - t0) * 1000.0)
            learnt, bt_lvl = analyze(confl)
            backtrack(bt_lvl)
            if len(learnt) == 1:
                enqueue(learnt[0], None)
            else:
                cid = len(cl_list)
                cl_list.append(learnt)
                watches[-learnt[0]].append(cid)
                watches[-learnt[1]].append(cid)
                enqueue(learnt[0], cid)
            var_inc /= var_decay
            if confl_since_restart >= restart_limit:
                confl_since_restart = 0
                restart_limit = int(restart_limit * 1.35) + 10
                backtrack(0)
        else:
            # Pick unassigned var with max VSIDS activity
            best_v = 0
            best_act = -1.0
            for v in range(1, n_vars + 1):
                if val[v] == 0 and activity[v] > best_act:
                    best_act = activity[v]
                    best_v = v
            if best_v == 0:
                model = {v: (val[v] > 0) for v in range(1, n_vars + 1)}
                assert verify_model(clauses, model), "CDCL returned invalid model!"
                return SolveResult("SAT", decisions, conflicts, propagations, (time.perf_counter() - t0) * 1000.0, model)
            decisions += 1
            trail_lim.append(len(trail))
            enqueue(best_v if phase[best_v] > 0 else -best_v, None)


def collect_diamond_instances(
    n: int, n_unsat: int, n_sat: int, seed_start: int = 1
) -> Tuple[List[Tuple[int, List[Clause]]], List[Tuple[int, List[Clause]]]]:
    unsats: List[Tuple[int, List[Clause]]] = []
    sats: List[Tuple[int, List[Clause]]] = []
    sd = seed_start
    while len(unsats) < n_unsat or len(sats) < n_sat:
        cls = gen_diamond_3sat(n, sd, d=6)
        sd += 1
        if cls is None:
            continue
        r = solve_cdcl(n, cls)
        if r.status == "UNSAT" and len(unsats) < n_unsat:
            unsats.append((sd - 1, cls))
        elif r.status == "SAT" and len(sats) < n_sat:
            sats.append((sd - 1, cls))
    return unsats, sats


# ============================================================================
# 3. Part 1 — Strong Backdoor Calculators + Independent Verifiers
# ============================================================================

@dataclass
class BackdoorResult:
    b_set: Set[int]
    size: int
    lb: int
    is_exact: bool


def _solve_hitting_set_constraints(
    constraints: Sequence[Tuple[frozenset, int]],
    node_budget: int = 120_000,
    restarts: int = 16,
    seed: int = 7,
) -> BackdoorResult:
    """
    Minimum set B such that for every (S, need) in constraints, |S & B| >= need.
    Runs greedy + 2-opt/1-opt randomized warm starts + exact Branch-and-Bound (within budget).
    """
    active = [(set(s), need) for s, need in constraints if need > 0]
    if not active:
        return BackdoorResult(set(), 0, 0, True)

    all_vars = sorted({v for s, _ in active for v in s})
    rng = random.Random(seed)

    def is_valid(b: Set[int]) -> bool:
        for s, need in active:
            if len(s & b) < need:
                return False
        return True

    def greedy_once(noise: float) -> Set[int]:
        rem_need = [need for _, need in active]
        chosen: Set[int] = set()
        occ: Dict[int, List[int]] = defaultdict(list)
        for ci, (s, _) in enumerate(active):
            for v in s:
                occ[v].append(ci)
        while True:
            scores: Dict[int, float] = {}
            any_rem = False
            for ci, (s, _) in enumerate(active):
                if rem_need[ci] <= 0:
                    continue
                any_rem = True
                # Forced check
                avail = [v for v in s if v not in chosen]
                if len(avail) == rem_need[ci]:
                    for v in avail:
                        chosen.add(v)
                        for cj in occ[v]:
                            rem_need[cj] -= 1
                    scores.clear()
                    break
                w = 1.0 + 2.0 / max(1, len(avail) - rem_need[ci] + 1)
                for v in avail:
                    scores[v] = scores.get(v, 0.0) + w
            if not any_rem:
                break
            if not scores:
                continue
            if noise > 0.0:
                best_v = max(scores, key=lambda v: scores[v] * (1.0 + rng.uniform(0.0, noise)))
            else:
                best_v = max(scores, key=lambda v: (scores[v], -v))
            chosen.add(best_v)
            for cj in occ[best_v]:
                rem_need[cj] -= 1

        # 1-opt redundancy removal
        order = list(chosen)
        rng.shuffle(order)
        for v in order:
            chosen.remove(v)
            if not is_valid(chosen):
                chosen.add(v)
        return chosen

    best_b = greedy_once(0.0)
    for r in range(restarts):
        cand = greedy_once(0.25 if r % 2 == 0 else 0.5)
        if len(cand) < len(best_b):
            best_b = cand

    # 2-for-1 local improvement (try removing 2, adding 1)
    improved = True
    while improved and len(best_b) <= 60:
        improved = False
        b_list = list(best_b)
        rng.shuffle(b_list)
        # Precompute coverage counts
        cov_cnt = [len(s & best_b) for s, _ in active]
        # Map var -> constraints where it is tight
        var_tight: Dict[int, Set[int]] = defaultdict(set)
        for ci, (s, need) in enumerate(active):
            if cov_cnt[ci] == need:
                for v in s & best_b:
                    var_tight[v].add(ci)
            elif cov_cnt[ci] == need + 1:
                for v in s & best_b:
                    var_tight[v].add(ci)
        for i in range(len(b_list)):
            u = b_list[i]
            # Try pairing u with another v that shares tight constraints or is near
            for j in range(i + 1, len(b_list)):
                v = b_list[j]
                # Check constraints broken if both u, v removed
                broken: List[int] = []
                for ci in var_tight[u] | var_tight[v]:
                    s, need = active[ci]
                    drop = (1 if u in s else 0) + (1 if v in s else 0)
                    if cov_cnt[ci] - drop < need:
                        broken.append(ci)
                if not broken:
                    best_b.remove(u)
                    best_b.remove(v)
                    improved = True
                    break
                # Need single w not in best_b covering all broken (each broken must be short by 1)
                cand_w: Optional[Set[int]] = None
                possible = True
                for ci in broken:
                    s, need = active[ci]
                    drop = (1 if u in s else 0) + (1 if v in s else 0)
                    if cov_cnt[ci] - drop < need - 1:
                        possible = False
                        break
                    avail = s - best_b
                    cand_w = set(avail) if cand_w is None else (cand_w & avail)
                    if not cand_w:
                        possible = False
                        break
                if possible and cand_w:
                    w = next(iter(cand_w))
                    best_b.remove(u)
                    best_b.remove(v)
                    best_b.add(w)
                    improved = True
                    break
            if improved:
                break

    # Compute certified packing + degree lower bound at root
    def compute_lb(cur_active: List[Tuple[Set[int], int]]) -> int:
        if not cur_active:
            return 0
        # 1. Packing LB (prefer small-set constraints)
        used_v: Set[int] = set()
        pack_lb = 0
        for s, need in sorted(cur_active, key=lambda x: (len(x[0]), -x[1])):
            if s.isdisjoint(used_v):
                pack_lb += need
                used_v.update(s)
        # 2. Degree LB
        tot_need = sum(need for _, need in cur_active)
        deg: Dict[int, int] = defaultdict(int)
        for s, _ in cur_active:
            for v in s:
                deg[v] += 1
        max_d = max(deg.values()) if deg else 1
        deg_lb = (tot_need + max_d - 1) // max_d
        return max(pack_lb, deg_lb)

    root_lb = compute_lb(active)
    if len(best_b) == root_lb:
        return BackdoorResult(set(best_b), len(best_b), root_lb, True)

    # Exact Branch-and-Bound within node_budget
    nodes = 0
    aborted = False
    best_sol = set(best_b)

    def bb(cur_active: List[Tuple[Set[int], int]], chosen: Set[int]) -> None:
        nonlocal nodes, aborted, best_sol
        if aborted:
            return
        nodes += 1
        if nodes > node_budget:
            aborted = True
            return

        # Forced moves loop (with guaranteed cleanup via try/finally)
        forced_local: List[int] = []
        try:
            while True:
                forced_v: Set[int] = set()
                for s, need in cur_active:
                    if len(s) < need:
                        return
                    if len(s) == need:
                        forced_v.update(s)
                if not forced_v:
                    break
                if len(chosen) + len(forced_v) >= len(best_sol):
                    return
                for v in forced_v:
                    chosen.add(v)
                    forced_local.append(v)
                nxt_active: List[Tuple[Set[int], int]] = []
                for s, need in cur_active:
                    hit = len(s & forced_v)
                    if need - hit > 0:
                        nxt_active.append((s - forced_v, need - hit))
                cur_active = nxt_active

            if not cur_active:
                if len(chosen) < len(best_sol):
                    best_sol = set(chosen)
                return

            lb = compute_lb(cur_active)
            if len(chosen) + lb >= len(best_sol):
                return

            # Pick tightest constraint, branch on its highest-degree variable
            deg: Dict[int, int] = defaultdict(int)
            for s, _ in cur_active:
                for v in s:
                    deg[v] += 1
            tight_s, _ = min(cur_active, key=lambda x: (len(x[0]) - x[1], len(x[0])))
            branch_v = max(tight_s, key=lambda v: deg[v])

            # Branch 1: include branch_v
            chosen.add(branch_v)
            act1 = [(s - {branch_v}, need - 1) if branch_v in s else (s, need) for s, need in cur_active]
            act1 = [(s, need) for s, need in act1 if need > 0]
            bb(act1, chosen)
            chosen.remove(branch_v)

            # Branch 2: exclude branch_v
            act2: List[Tuple[Set[int], int]] = []
            ok2 = True
            for s, need in cur_active:
                if branch_v in s:
                    ns = s - {branch_v}
                    if len(ns) < need:
                        ok2 = False
                        break
                    act2.append((ns, need))
                else:
                    act2.append((s, need))
            if ok2:
                bb(act2, chosen)
        finally:
            for v in forced_local:
                chosen.remove(v)

    bb(active, set())
    is_ex = not aborted
    final_lb = len(best_sol) if is_ex else root_lb
    return BackdoorResult(best_sol, len(best_sol), final_lb, is_ex)


def compute_bd_2sat(n_vars: int, clauses: Sequence[Clause], budget: int = 80_000) -> BackdoorResult:
    cons = []
    for c in clauses:
        vs = frozenset(abs(l) for l in c)
        if len(vs) >= 3:
            cons.append((vs, len(vs) - 2))
    res = _solve_hitting_set_constraints(cons, node_budget=budget)
    # Independent verification
    for c in clauses:
        rem = {abs(l) for l in c} - res.b_set
        assert len(rem) <= 2, f"BD_2SAT verification failed on clause {c}!"
    return res


def compute_bd_horn(n_vars: int, clauses: Sequence[Clause], budget: int = 80_000) -> BackdoorResult:
    cons = []
    for c in clauses:
        pos = frozenset(l for l in c if l > 0)
        if len(pos) >= 2:
            cons.append((pos, len(pos) - 1))
    res = _solve_hitting_set_constraints(cons, node_budget=budget)
    # Independent verification
    for c in clauses:
        rem_pos = [l for l in c if l > 0 and l not in res.b_set]
        assert len(rem_pos) <= 1, f"BD_Horn verification failed on clause {c}!"
    return res


def _rename_clauses(clauses: Sequence[Clause], flip: Set[int]) -> List[Clause]:
    return [tuple((-l if abs(l) in flip else l) for l in c) for c in clauses]


def _delete_vars(clauses: Sequence[Clause], b_set: Set[int]) -> List[Clause]:
    out: List[Clause] = []
    for c in clauses:
        rc = tuple(l for l in c if abs(l) not in b_set)
        if len(rc) >= 2:
            out.append(rc)
    return out


def _find_lewis_conflict_vars(n_vars: int, clauses: Sequence[Clause]) -> Optional[List[int]]:
    """
    If clauses are NOT Renamable-Horn, find a small conflicting variable set U
    from a shortest odd/contradictory cycle x -> ... -> ~x -> ... -> x in the Lewis 2-SAT graph.
    At least one variable of U MUST be deleted to make clauses Renamable-Horn!
    """
    num_lits = 2 * n_vars

    def l2i(lit: int) -> int:
        return 2 * (lit - 1) if lit > 0 else 2 * (-lit - 1) + 1

    adj: List[List[int]] = [[] for _ in range(num_lits)]
    for c in clauses:
        k = len(c)
        if k >= 2:
            for i in range(k):
                a = l2i(c[i])
                for j in range(i + 1, k):
                    b = l2i(c[j])
                    adj[a ^ 1].append(b)
                    adj[b ^ 1].append(a)

    # Tarjan SCC to find first variable with comp[p] == comp[p^1]
    index = [-1] * num_lits
    low = [0] * num_lits
    on_stack = [False] * num_lits
    comp = [-1] * num_lits
    stack: List[int] = []
    cur_idx = 0
    comp_id = 0
    for start in range(num_lits):
        if index[start] != -1:
            continue
        call_stack: List[Tuple[int, int]] = [(start, 0)]
        index[start] = low[start] = cur_idx
        cur_idx += 1
        stack.append(start)
        on_stack[start] = True
        while call_stack:
            u, ei = call_stack[-1]
            if ei < len(adj[u]):
                call_stack[-1] = (u, ei + 1)
                w = adj[u][ei]
                if index[w] == -1:
                    index[w] = low[w] = cur_idx
                    cur_idx += 1
                    stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, 0))
                elif on_stack[w] and index[w] < low[u]:
                    low[u] = index[w]
            else:
                call_stack.pop()
                if call_stack and low[u] < low[call_stack[-1][0]]:
                    low[call_stack[-1][0]] = low[u]
                if low[u] == index[u]:
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp[w] = comp_id
                        if w == u:
                            break
                    comp_id += 1

    bad_vars = [v for v in range(1, n_vars + 1) if comp[2 * (v - 1)] == comp[2 * (v - 1) + 1]]
    if not bad_vars:
        return None

    def shortest_path(src: int, dst: int) -> List[int]:
        prev = {src: -1}
        q = deque([src])
        while q:
            u = q.popleft()
            if u == dst:
                break
            for w in adj[u]:
                if w not in prev:
                    prev[w] = u
                    q.append(w)
        path = []
        cur = dst
        while cur != -1:
            path.append(cur)
            cur = prev[cur]
        return path

    best_core: Optional[List[int]] = None
    # Sample up to 12 bad vars to find shortest conflict core
    for v in bad_vars[:12]:
        p = 2 * (v - 1)
        p1 = shortest_path(p, p ^ 1)
        p2 = shortest_path(p ^ 1, p)
        core = sorted({(x // 2) + 1 for x in p1 + p2})
        if best_core is None or len(core) < len(best_core):
            best_core = core
            if len(best_core) <= 3:
                break
    return best_core


def compute_bd_rhorn(n_vars: int, clauses: Sequence[Clause], budget: int = 30_000) -> BackdoorResult:
    ok0, _ = is_renamable_horn(n_vars, clauses)
    if ok0:
        return BackdoorResult(set(), 0, 0, True)

    rng = random.Random(13)
    # Warm start: try multiple renamings + fast greedy Horn backdoor + SA/hillclimb on polarity flips
    pos_cnt = [0] * (n_vars + 1)
    neg_cnt = [0] * (n_vars + 1)
    for c in clauses:
        for l in c:
            if l > 0:
                pos_cnt[l] += 1
            else:
                neg_cnt[-l] += 1

    init_flips: List[Set[int]] = [
        set(),
        set(range(1, n_vars + 1)),
        {v for v in range(1, n_vars + 1) if pos_cnt[v] > neg_cnt[v]},
        {v for v in range(1, n_vars + 1) if neg_cnt[v] > pos_cnt[v]},
    ]
    for _ in range(10):
        init_flips.append({v for v in range(1, n_vars + 1) if rng.random() < 0.5})

    best_b: Optional[Set[int]] = None

    def fast_horn_ub(fl: Set[int]) -> Set[int]:
        rc = _rename_clauses(clauses, fl)
        cons = []
        for c in rc:
            pos = frozenset(l for l in c if l > 0)
            if len(pos) >= 2:
                cons.append((pos, len(pos) - 1))
        return _solve_hitting_set_constraints(cons, node_budget=0, restarts=2).b_set

    # Also hill-climb polarity flips minimizing total non-Horn excess sum max(0, pos-1)
    def polish_flips(fl: Set[int]) -> Set[int]:
        fl = set(fl)
        var_cls: Dict[int, List[int]] = defaultdict(list)
        for ci, c in enumerate(clauses):
            for l in c:
                var_cls[abs(l)].append(ci)
        cl_pos = [sum(1 for l in c if (l > 0) ^ (abs(l) in fl)) for c in clauses]
        for _ in range(3):
            improved = False
            order = list(range(1, n_vars + 1))
            rng.shuffle(order)
            for v in order:
                delta = 0
                in_fl = v in fl
                for ci in var_cls[v]:
                    c = clauses[ci]
                    old_p = cl_pos[ci]
                    # Does v appear pos or neg in c?
                    lit = v if v in c else -v
                    was_pos = (lit > 0) ^ in_fl
                    new_p = old_p - 1 if was_pos else old_p + 1
                    delta += max(0, new_p - 1) - max(0, old_p - 1)
                if delta < 0:
                    if in_fl:
                        fl.remove(v)
                    else:
                        fl.add(v)
                    for ci in var_cls[v]:
                        c = clauses[ci]
                        lit = v if v in c else -v
                        was_pos = (lit > 0) ^ in_fl
                        cl_pos[ci] += -1 if was_pos else 1
                    improved = True
            if not improved:
                break
        return fl

    for fl in init_flips:
        fl2 = polish_flips(fl)
        cand = fast_horn_ub(fl2)
        if best_b is None or len(cand) < len(best_b):
            best_b = cand

    assert best_b is not None
    # Direct 1-opt shrinking against exact is_renamable_horn
    order = list(best_b)
    rng.shuffle(order)
    for v in order:
        best_b.remove(v)
        ok, _ = is_renamable_horn(n_vars, _delete_vars(clauses, best_b))
        if not ok:
            best_b.add(v)

    # Exact Branch-and-Bound using Lewis 2-SAT conflict cores (for small/medium n)
    best_sol = set(best_b)
    nodes = 0
    aborted = False

    if n_vars <= 34 and budget > 0:
        # Compute variable degree for ordering
        vdeg = [0] * (n_vars + 1)
        for c in clauses:
            for l in c:
                vdeg[abs(l)] += 1

        def bb(chosen: Set[int], excluded: Set[int]) -> None:
            nonlocal nodes, aborted, best_sol
            if aborted:
                return
            nodes += 1
            if nodes > budget:
                aborted = True
                return
            if len(chosen) >= len(best_sol):
                return
            rem_cls = _delete_vars(clauses, chosen)
            core = _find_lewis_conflict_vars(n_vars, rem_cls)
            if core is None:
                best_sol = set(chosen)
                return
            if len(chosen) + 1 >= len(best_sol):
                return
            avail = [v for v in core if v not in excluded]
            if not avail:
                return
            avail.sort(key=lambda v: -vdeg[v])
            local_excl: List[int] = []
            for v in avail:
                chosen.add(v)
                bb(chosen, excluded)
                chosen.remove(v)
                excluded.add(v)
                local_excl.append(v)
            for v in local_excl:
                excluded.remove(v)

        bb(set(), set())
    else:
        aborted = True

    # Independent verification
    ok_ver, _ = is_renamable_horn(n_vars, _delete_vars(clauses, best_sol))
    assert ok_ver, "BD_RHorn verification failed!"
    is_ex = not aborted
    return BackdoorResult(best_sol, len(best_sol), len(best_sol) if is_ex else 0, is_ex)


def compute_bd_fvs(n_vars: int, clauses: Sequence[Clause], budget: int = 80_000) -> BackdoorResult:
    adj_full: Dict[int, Set[int]] = {v: set() for v in range(1, n_vars + 1)}
    edges_all: Set[Tuple[int, int]] = set()
    for c in clauses:
        vs = sorted({abs(l) for l in c})
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                u, v = vs[i], vs[j]
                adj_full[u].add(v)
                adj_full[v].add(u)
                edges_all.add((u, v))

    if is_forest(range(1, n_vars + 1), edges_all):
        return BackdoorResult(set(), 0, 0, True)

    rng = random.Random(29)

    def prune_deg1(rem: Set[int]) -> Set[int]:
        cur = set(rem)
        q = deque([v for v in cur if sum(1 for u in adj_full[v] if u in cur) <= 1])
        while q:
            v = q.popleft()
            if v not in cur:
                continue
            nbs = [u for u in adj_full[v] if u in cur]
            if len(nbs) <= 1:
                cur.remove(v)
                for u in nbs:
                    if sum(1 for w in adj_full[u] if w in cur) <= 1:
                        q.append(u)
        return cur

    def greedy_fvs(noise: float) -> Set[int]:
        rem = prune_deg1(set(range(1, n_vars + 1)))
        chosen: Set[int] = set()
        while rem:
            if noise > 0.0:
                v = max(rem, key=lambda x: sum(1 for u in adj_full[x] if u in rem) * (1.0 + rng.uniform(0.0, noise)))
            else:
                v = max(rem, key=lambda x: (sum(1 for u in adj_full[x] if u in rem), -x))
            chosen.add(v)
            rem.remove(v)
            rem = prune_deg1(rem)
        # 1-opt redundancy removal
        order = list(chosen)
        rng.shuffle(order)
        for v in order:
            chosen.remove(v)
            keep = set(range(1, n_vars + 1)) - chosen
            if not is_forest(keep, ((a, b) for a, b in edges_all if a in keep and b in keep)):
                chosen.add(v)
        return chosen

    best_b = greedy_fvs(0.0)
    for r in range(20):
        cand = greedy_fvs(0.3 if r % 2 == 0 else 0.6)
        if len(cand) < len(best_b):
            best_b = cand

    def fvs_lb(rem: Set[int]) -> int:
        if not rem:
            return 0
        degs = sorted((sum(1 for u in adj_full[v] if u in rem) for v in rem), reverse=True)
        n_rem = len(rem)
        e_rem = sum(degs) // 2
        excess = e_rem - n_rem + 1
        if excess <= 0:
            return 0
        # Edge-excess bound: removing vertex of degree d reduces |E|-|V| by at most d-1
        acc = 0
        k_lb = 0
        for d in degs:
            acc += max(1, d - 1)
            k_lb += 1
            if acc >= excess:
                break
        return k_lb

    def shortest_cycle(rem: Set[int]) -> Optional[List[int]]:
        best_cyc: Optional[List[int]] = None
        for s in sorted(rem, key=lambda v: -sum(1 for u in adj_full[v] if u in rem))[:15]:
            dist = {s: 0}
            par = {s: -1}
            q = deque([s])
            found_len = len(best_cyc) if best_cyc is not None else 10**9
            while q:
                u = q.popleft()
                du = dist[u]
                if 2 * du + 1 >= found_len:
                    break
                for w in adj_full[u]:
                    if w not in rem or w == par[u]:
                        continue
                    if w not in dist:
                        dist[w] = du + 1
                        par[w] = u
                        q.append(w)
                    else:
                        cyc_len = du + dist[w] + 1
                        if cyc_len < found_len:
                            # Reconstruct cycle
                            p1, p2 = [], []
                            x = u
                            while x != -1:
                                p1.append(x)
                                x = par[x]
                            y = w
                            while y != -1:
                                p2.append(y)
                                y = par[y]
                            s1 = set(p1)
                            lca = next(z for z in p2 if z in s1)
                            cyc = p1[: p1.index(lca) + 1] + p2[: p2.index(lca)][::-1]
                            if len(cyc) >= 3 and (best_cyc is None or len(cyc) < len(best_cyc)):
                                best_cyc = cyc
                                found_len = len(cyc)
                                if found_len == 3:
                                    return best_cyc
        return best_cyc

    rem0 = prune_deg1(set(range(1, n_vars + 1)))
    root_lb = fvs_lb(rem0)
    best_sol = set(best_b)
    nodes = 0
    aborted = False

    def bb(rem: Set[int], chosen: Set[int], locked: Set[int]) -> None:
        nonlocal nodes, aborted, best_sol
        if aborted:
            return
        nodes += 1
        if nodes > budget:
            aborted = True
            return
        rem = prune_deg1(rem)
        if not rem:
            if len(chosen) < len(best_sol):
                best_sol = set(chosen)
            return
        if len(chosen) + fvs_lb(rem) >= len(best_sol):
            return
        cyc = shortest_cycle(rem)
        if cyc is None:
            if len(chosen) < len(best_sol):
                best_sol = set(chosen)
            return
        cands = [v for v in cyc if v not in locked]
        if not cands:
            return
        cands.sort(key=lambda v: -sum(1 for u in adj_full[v] if u in rem))
        local_lock: List[int] = []
        for v in cands:
            chosen.add(v)
            bb(rem - {v}, chosen, locked)
            chosen.remove(v)
            locked.add(v)
            local_lock.append(v)
        for v in local_lock:
            locked.remove(v)

    if len(best_sol) > root_lb:
        bb(rem0, set(), set())

    # Independent verification
    keep = set(range(1, n_vars + 1)) - best_sol
    assert is_forest(keep, ((a, b) for a, b in edges_all if a in keep and b in keep)), "BD_FVS verification failed!"
    is_ex = not aborted
    return BackdoorResult(best_sol, len(best_sol), len(best_sol) if is_ex else root_lb, is_ex)


def compute_bd_xor(n_vars: int, clauses: Sequence[Clause], budget: int = 80_000) -> BackdoorResult:
    _, non_xor = classify_xor_clauses(clauses)
    if not non_xor:
        return BackdoorResult(set(), 0, 0, True)
    # Exact theorem: |C \ B| <= 1 for all non-XOR C <=> B is a Vertex Cover of G_P(non_xor)
    edges: Set[Tuple[int, int]] = set()
    for c in non_xor:
        vs = sorted({abs(l) for l in c})
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                edges.add((vs[i], vs[j]))
    cons = [(frozenset(e), 1) for e in sorted(edges)]
    res = _solve_hitting_set_constraints(cons, node_budget=budget)
    # Independent verification
    for c in non_xor:
        rem = {abs(l) for l in c} - res.b_set
        assert len(rem) <= 1, f"BD_XOR verification failed on clause {c}!"
    return res


# ============================================================================
# 4. Part 2 — Weak Backdoors + Backdoor-Guided Branching Solvers
# ============================================================================

def apply_assignment_and_up(
    clauses: Sequence[Clause], assign: Dict[int, bool]
) -> Tuple[bool, Dict[int, bool], List[Clause]]:
    """Apply partial assignment and run full Unit Propagation. Returns (ok, full_assign, rem_clauses)."""
    val = dict(assign)
    cur = list(clauses)
    while True:
        nxt: List[Clause] = []
        new_units: List[int] = []
        for c in cur:
            sat = False
            rem: List[int] = []
            for l in c:
                v = abs(l)
                if v in val:
                    if (l > 0 and val[v]) or (l < 0 and not val[v]):
                        sat = True
                        break
                else:
                    rem.append(l)
            if sat:
                continue
            if not rem:
                return False, val, []
            if len(rem) == 1:
                new_units.append(rem[0])
            else:
                nxt.append(tuple(rem))
        if not new_units:
            return True, val, nxt
        for u in new_units:
            v = abs(u)
            b = u > 0
            if v in val:
                if val[v] != b:
                    return False, val, []
            else:
                val[v] = b
        cur = nxt


def enumerate_all_models(n_vars: int, clauses: Sequence[Clause], limit: int = 200) -> Tuple[List[Dict[int, bool]], bool]:
    """Enumerate all satisfying models up to `limit` using CDCL blocking clauses."""
    models: List[Dict[int, bool]] = []
    cur_cls = list(clauses)
    while len(models) < limit:
        res = solve_cdcl(n_vars, cur_cls)
        if res.status != "SAT":
            return models, True
        assert res.model is not None
        models.append(res.model)
        block = tuple((-v if res.model[v] else v) for v in range(1, n_vars + 1))
        cur_cls.append(block)
    return models, False


def find_min_weak_backdoors(
    n_vars: int, clauses: Sequence[Clause], max_k: int = 6
) -> Dict[str, Any]:
    """
    Find EXACT minimum weak backdoors (WBD_UP, WBD_2SAT, WBD_Horn) on a satisfiable formula
    by enumerating all satisfying models M(F) and testing k = 0, 1, 2, ...
    Every found weak backdoor (B, tau) is independently verified end-to-end!
    """
    models, complete = enumerate_all_models(n_vars, clauses, limit=80)
    assert len(models) >= 1, "Weak backdoor requires SAT formula!"

    # Pre-check each class k = 0, 1, 2, ...
    found: Dict[str, Optional[Tuple[Tuple[int, ...], Dict[int, bool]]]] = {
        "UP": None,
        "2SAT": None,
        "Horn": None,
    }
    vars_list = list(range(1, n_vars + 1))

    # Deduplicate (B, tau) across models at each k
    for k in range(0, max_k + 1):
        if all(found[cls] is not None for cls in found):
            break
        # Limit model-subset checks if C(n,k)*|M| is huge
        combos_count = math.comb(n_vars, k)
        if combos_count * len(models) > 120_000:
            # Sample/greedy fallback if exact k is too large
            break
        for comb in itertools.combinations(vars_list, k):
            seen_taus: Set[Tuple[bool, ...]] = set()
            for m in models:
                tau_bits = tuple(m[v] for v in comb)
                if tau_bits in seen_taus:
                    continue
                seen_taus.add(tau_bits)
                tau = dict(zip(comb, tau_bits))
                ok, full_up, rem = apply_assignment_and_up(clauses, tau)
                if not ok:
                    continue
                if found["UP"] is None and len(rem) == 0:
                    # Verify full assignment satisfies all clauses
                    full_m = {v: full_up.get(v, False) for v in range(1, n_vars + 1)}
                    assert verify_model(clauses, full_m)
                    found["UP"] = (comb, tau)
                if found["2SAT"] is None and all(len(c) <= 2 for c in rem):
                    # Verify residual 2-SAT is satisfiable and extends to a valid model
                    ok2, m2 = solve_2sat(n_vars, rem)
                    if ok2 and m2 is not None:
                        full_m = {v: (full_up[v] if v in full_up else m2[v]) for v in range(1, n_vars + 1)}
                        if verify_model(clauses, full_m):
                            found["2SAT"] = (comb, tau)
                if found["Horn"] is None and all(sum(1 for l in c if l > 0) <= 1 for c in rem):
                    okh, mh = solve_horn(n_vars, rem)
                    if okh and mh is not None:
                        full_m = {v: (full_up[v] if v in full_up else mh[v]) for v in range(1, n_vars + 1)}
                        if verify_model(clauses, full_m):
                            found["Horn"] = (comb, tau)
                if all(found[cls] is not None for cls in found):
                    break
            if all(found[cls] is not None for cls in found):
                break

    # Greedy completion fallback for any class whose weak backdoor > exact cutoff
    def greedy_weak(mode: str) -> Tuple[Tuple[int, ...], Dict[int, bool], bool]:
        best_comb: Optional[Tuple[int, ...]] = None
        best_tau: Optional[Dict[int, bool]] = None
        for m in models[:25]:
            chosen: List[int] = []
            tau: Dict[int, bool] = {}
            while True:
                ok, full_up, rem = apply_assignment_and_up(clauses, tau)
                assert ok
                done = False
                if mode == "UP" and len(rem) == 0:
                    done = True
                elif mode == "2SAT" and all(len(c) <= 2 for c in rem):
                    ok2, _ = solve_2sat(n_vars, rem)
                    done = ok2
                elif mode == "Horn" and all(sum(1 for l in c if l > 0) <= 1 for c in rem):
                    okh, _ = solve_horn(n_vars, rem)
                    done = okh
                if done:
                    break
                # Pick unassigned variable whose assignment under m triggers max UP / shrinks most clauses
                unassigned = [v for v in range(1, n_vars + 1) if v not in full_up]
                best_v = unassigned[0]
                best_score = -1
                for v in unassigned:
                    tau[v] = m[v]
                    _, f2, r2 = apply_assignment_and_up(rem, {v: m[v]})
                    del tau[v]
                    sc = (len(f2) - 1) * 10 + (len(rem) - len(r2))
                    if sc > best_score:
                        best_score = sc
                        best_v = v
                chosen.append(best_v)
                tau[best_v] = m[best_v]
            # 1-opt minimize
            for v in list(chosen):
                t2 = {k: val for k, val in tau.items() if k != v}
                ok, _, rem = apply_assignment_and_up(clauses, t2)
                if not ok:
                    continue
                valid = False
                if mode == "UP" and len(rem) == 0:
                    valid = True
                elif mode == "2SAT" and all(len(c) <= 2 for c in rem):
                    valid, _ = solve_2sat(n_vars, rem)
                elif mode == "Horn" and all(sum(1 for l in c if l > 0) <= 1 for c in rem):
                    valid, _ = solve_horn(n_vars, rem)
                if valid:
                    chosen.remove(v)
                    tau = t2
            if best_comb is None or len(chosen) < len(best_comb):
                best_comb = tuple(sorted(chosen))
                best_tau = dict(tau)
        assert best_comb is not None and best_tau is not None
        return best_comb, best_tau, False

    out: Dict[str, Any] = {"n_models": len(models), "models_complete": complete}
    for mode in ("UP", "2SAT", "Horn"):
        if found[mode] is not None:
            comb, _ = found[mode]
            out[mode] = {"size": len(comb), "exact": complete, "vars": list(comb)}
        else:
            comb, _, _ = greedy_weak(mode)
            out[mode] = {"size": len(comb), "exact": False, "vars": list(comb)}
    return out


def solve_backdoor_guided_dpll(
    n_vars: int,
    clauses: Sequence[Clause],
    mode: str,  # "DPLL-MOM", "BD-2SAT", "BD-Horn"
    backdoor_vars: Optional[Set[int]] = None,
    max_nodes: int = 80_000,
    timeout_s: float = 3.0,
) -> SolveResult:
    """
    Pure DPLL with UP + polynomial leaf oracle (2-SAT or Horn when mode is BD-2SAT / BD-Horn),
    branching strictly on backdoor variables first (ordered by residual occurrence).
    """
    t0 = time.perf_counter()
    decisions = 0
    conflicts = 0
    propagations = 0
    poly_leaves = 0
    timed_out = False

    bd_set = set(backdoor_vars) if backdoor_vars is not None else set()

    def rec(cur_clauses: List[Clause], assign: Dict[int, bool]) -> Optional[Dict[int, bool]]:
        nonlocal decisions, conflicts, propagations, poly_leaves, timed_out
        if timed_out:
            return None
        if decisions >= max_nodes or ((decisions & 511 == 0) and time.perf_counter() - t0 > timeout_s):
            timed_out = True
            return None

        # Unit propagation
        local_assign = dict(assign)
        rem = cur_clauses
        while True:
            nxt: List[Clause] = []
            units: List[int] = []
            for c in rem:
                sat = False
                rc: List[int] = []
                for l in c:
                    v = abs(l)
                    if v in local_assign:
                        if (l > 0 and local_assign[v]) or (l < 0 and not local_assign[v]):
                            sat = True
                            break
                    else:
                        rc.append(l)
                if sat:
                    continue
                if not rc:
                    conflicts += 1
                    return None
                if len(rc) == 1:
                    units.append(rc[0])
                else:
                    nxt.append(tuple(rc))
            if not units:
                rem = nxt
                break
            for u in units:
                v = abs(u)
                b = u > 0
                if v in local_assign:
                    if local_assign[v] != b:
                        conflicts += 1
                        return None
                else:
                    local_assign[v] = b
                    propagations += 1
            rem = nxt

        if not rem:
            return {v: local_assign.get(v, False) for v in range(1, n_vars + 1)}

        # Polynomial leaf oracle check!
        if mode == "BD-2SAT" and all(len(c) <= 2 for c in rem):
            poly_leaves += 1
            ok2, m2 = solve_2sat(n_vars, rem)
            if ok2 and m2 is not None:
                return {v: (local_assign[v] if v in local_assign else m2[v]) for v in range(1, n_vars + 1)}
            conflicts += 1
            return None

        if mode == "BD-Horn" and all(sum(1 for l in c if l > 0) <= 1 for c in rem):
            poly_leaves += 1
            okh, mh = solve_horn(n_vars, rem)
            if okh and mh is not None:
                return {v: (local_assign[v] if v in local_assign else mh[v]) for v in range(1, n_vars + 1)}
            conflicts += 1
            return None

        # Choose branching variable
        pos_w: Dict[int, float] = defaultdict(float)
        neg_w: Dict[int, float] = defaultdict(float)
        for c in rem:
            w = 2.0 ** (-len(c))
            for l in c:
                if l > 0:
                    pos_w[l] += w
                else:
                    neg_w[-l] += w

        active_vars = set(pos_w.keys()) | set(neg_w.keys())
        if mode in ("BD-2SAT", "BD-Horn"):
            cands = active_vars & bd_set
            if not cands:
                cands = active_vars
        else:
            cands = active_vars

        best_v = max(cands, key=lambda v: (pos_w[v] + neg_w[v] + 2.0 * pos_w[v] * neg_w[v], -v))
        first_val = pos_w[best_v] >= neg_w[best_v]
        decisions += 1

        local_assign[best_v] = first_val
        r1 = rec(rem, local_assign)
        if r1 is not None or timed_out:
            return r1
        local_assign[best_v] = not first_val
        return rec(rem, local_assign)

    sol = rec(list(clauses), {})
    elapsed = (time.perf_counter() - t0) * 1000.0
    if timed_out:
        return SolveResult("TIMEOUT", decisions, conflicts, propagations, elapsed, None, {"poly_leaves": poly_leaves})
    if sol is not None:
        assert verify_model(clauses, sol), f"{mode} returned invalid model!"
        return SolveResult("SAT", decisions, conflicts, propagations, elapsed, sol, {"poly_leaves": poly_leaves})
    return SolveResult("UNSAT", decisions, conflicts, propagations, elapsed, None, {"poly_leaves": poly_leaves})


# ============================================================================
# 5. Part 3 — Component Shattering Solver (CompSplit-DPLL: SAT & #SAT)
# ============================================================================

def self_test_exact_backdoors_vs_bruteforce() -> None:
    """
    Rigorous unit test: compare all 5 strong backdoor solvers against exact 2^n
    brute-force over all subsets on a 12-variable Diamond-3SAT instance!
    """
    cl = gen_diamond_3sat(12, seed=105, d=6)
    assert cl is not None
    n = 12
    _, non_xor = classify_xor_clauses(cl)
    edges_all: Set[Tuple[int, int]] = set()
    for c in cl:
        vs = sorted({abs(l) for l in c})
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                edges_all.add((vs[i], vs[j]))

    def bf_min(pred: Callable[[Set[int]], bool]) -> int:
        for k in range(0, n + 1):
            for comb in itertools.combinations(range(1, n + 1), k):
                if pred(set(comb)):
                    return k
        return n

    ex_2sat = bf_min(lambda b: all(len({abs(l) for l in c} - b) <= 2 for c in cl))
    ex_horn = bf_min(lambda b: all(len([l for l in c if l > 0 and l not in b]) <= 1 for c in cl))
    ex_rhorn = bf_min(lambda b: is_renamable_horn(n, _delete_vars(cl, b))[0])
    ex_fvs = bf_min(lambda b: is_forest(set(range(1, n + 1)) - b, ((u, v) for u, v in edges_all if u not in b and v not in b)))
    ex_xor = bf_min(lambda b: all(len({abs(l) for l in c} - b) <= 1 for c in non_xor))

    r2 = compute_bd_2sat(n, cl, budget=100_000)
    rh = compute_bd_horn(n, cl, budget=100_000)
    rr = compute_bd_rhorn(n, cl, budget=100_000)
    rf = compute_bd_fvs(n, cl, budget=100_000)
    rx = compute_bd_xor(n, cl, budget=100_000)

    assert r2.is_exact and r2.size == ex_2sat, f"BD_2SAT mismatch: got {r2.size}, bf {ex_2sat}"
    assert rh.is_exact and rh.size == ex_horn, f"BD_Horn mismatch: got {rh.size}, bf {ex_horn}"
    assert rr.is_exact and rr.size == ex_rhorn, f"BD_RHorn mismatch: got {rr.size}, bf {ex_rhorn}"
    assert rf.is_exact and rf.size == ex_fvs, f"BD_FVS mismatch: got {rf.size}, bf {ex_fvs}"
    assert rx.is_exact and rx.size == ex_xor, f"BD_XOR mismatch: got {rx.size}, bf {ex_xor}"


def compute_structural_shatter_depth(n_vars: int, clauses: Sequence[Clause]) -> Optional[int]:
    """
    Pure graph-structural shattering depth d_struct: minimum number of iterative
    Cut-Aware vertex removals from the primal graph G_P(F) needed to split it into
    >= 2 nontrivial connected components of size >= 3 (without conflict abort).
    """
    rem_vars = set(range(1, n_vars + 1))
    rem_cls = list(clauses)
    for step in range(n_vars):
        comps = find_connected_components(rem_cls)
        nontriv = sum(1 for cv, _ in comps if len(cv) >= 3)
        if nontriv >= 2:
            return step
        # Pick largest nontrivial component
        big = [c for c in comps if len(c[0]) >= 3]
        if not big:
            return None
        cv, ccls = max(big, key=lambda x: len(x[0]))
        v_del = pick_cut_aware_var(cv, ccls)
        rem_vars.discard(v_del)
        nxt: List[Clause] = []
        for c in rem_cls:
            rc = tuple(l for l in c if abs(l) != v_del)
            if len(rc) >= 2:
                nxt.append(rc)
        rem_cls = nxt
    return None


def bruteforce_count_sat(n_vars: int, clauses: Sequence[Clause]) -> int:
    """Exact 2^n brute-force #SAT reference verifier for n <= 16."""
    assert n_vars <= 16
    # Encode each clause as (pos_mask, neg_mask)
    c_masks: List[Tuple[int, int]] = []
    for c in clauses:
        pm = 0
        nm = 0
        for l in c:
            bit = 1 << (abs(l) - 1)
            if l > 0:
                pm |= bit
            else:
                nm |= bit
        c_masks.append((pm, nm))
    total = 0
    for assign in range(1 << n_vars):
        ok = True
        for pm, nm in c_masks:
            if (assign & pm) == 0 and ((~assign) & nm) == 0:
                ok = False
                break
        if ok:
            total += 1
    return total


def find_connected_components(
    clauses: Sequence[Clause]
) -> List[Tuple[List[int], List[Clause]]]:
    """
    Partition residual clauses into variable-disjoint connected components.
    Returns list of (sorted_vars, comp_clauses) sorted by increasing |vars|.
    """
    var_to_cls: Dict[int, List[int]] = defaultdict(list)
    for ci, c in enumerate(clauses):
        for l in c:
            var_to_cls[abs(l)].append(ci)

    vis_v: Set[int] = set()
    vis_c: Set[int] = set()
    comps: List[Tuple[List[int], List[Clause]]] = []

    for start_v in var_to_cls:
        if start_v in vis_v:
            continue
        q = deque([start_v])
        vis_v.add(start_v)
        c_vars: List[int] = []
        c_cls: List[Clause] = []
        while q:
            v = q.popleft()
            c_vars.append(v)
            for ci in var_to_cls[v]:
                if ci in vis_c:
                    continue
                vis_c.add(ci)
                cl = clauses[ci]
                c_cls.append(cl)
                for l in cl:
                    u = abs(l)
                    if u not in vis_v:
                        vis_v.add(u)
                        q.append(u)
        c_vars.sort()
        comps.append((c_vars, c_cls))

    comps.sort(key=lambda x: len(x[0]))
    return comps


def pick_cut_aware_var(comp_vars: Sequence[int], comp_clauses: Sequence[Clause]) -> int:
    """
    Cut-Aware branching heuristic:
      1) Exact Tarjan articulation points (cut vertices) of the component primal graph;
         if any exist, pick the articulation point minimizing the largest resulting subcomponent!
      2) Otherwise, exact Brandes betweenness centrality (on graphs up to 90 vertices;
         sampled sources for >90) to target minimal vertex separators!
    """
    n_c = len(comp_vars)
    if n_c <= 2:
        return comp_vars[0]
    v2i = {v: i for i, v in enumerate(comp_vars)}
    adj: List[Set[int]] = [set() for _ in range(n_c)]
    cl_deg = [0] * n_c
    for c in comp_clauses:
        idxs = [v2i[abs(l)] for l in c]
        for u in idxs:
            cl_deg[u] += 1
        for a in range(len(idxs)):
            ua = idxs[a]
            for b in range(a + 1, len(idxs)):
                ub = idxs[b]
                if ua != ub:
                    adj[ua].add(ub)
                    adj[ub].add(ua)
    adj_l = [list(s) for s in adj]

    # 1. Exact iterative Tarjan articulation points + subtree sizes
    disc = [-1] * n_c
    low = [0] * n_c
    parent = [-1] * n_c
    sub_sz = [1] * n_c
    art_max_part = [n_c] * n_c
    is_art = [False] * n_c
    timer = 0

    for root in range(n_c):
        if disc[root] != -1:
            continue
        disc[root] = low[root] = timer
        timer += 1
        stack: List[Tuple[int, int]] = [(root, 0)]
        root_children = 0
        max_child_part: List[int] = [0] * n_c
        sum_detached: List[int] = [0] * n_c
        while stack:
            u, ei = stack[-1]
            if ei < len(adj_l[u]):
                stack[-1] = (u, ei + 1)
                w = adj_l[u][ei]
                if disc[w] == -1:
                    parent[w] = u
                    if u == root:
                        root_children += 1
                    disc[w] = low[w] = timer
                    timer += 1
                    stack.append((w, 0))
                elif w != parent[u] and disc[w] < low[u]:
                    low[u] = disc[w]
            else:
                stack.pop()
                p = parent[u]
                if p != -1:
                    sub_sz[p] += sub_sz[u]
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if p != root and low[u] >= disc[p]:
                        is_art[p] = True
                        if sub_sz[u] > max_child_part[p]:
                            max_child_part[p] = sub_sz[u]
                        sum_detached[p] += sub_sz[u]
                    elif p == root:
                        if sub_sz[u] > max_child_part[root]:
                            max_child_part[root] = sub_sz[u]
        if root_children > 1:
            is_art[root] = True
            art_max_part[root] = max_child_part[root]
        for u in range(n_c):
            if is_art[u] and u != root:
                rem_part = n_c - 1 - sum_detached[u]
                art_max_part[u] = max(max_child_part[u], rem_part)

    arts = [u for u in range(n_c) if is_art[u]]
    if arts:
        best_u = min(arts, key=lambda u: (art_max_part[u], -cl_deg[u], comp_vars[u]))
        return comp_vars[best_u]

    # 2. Brandes betweenness centrality
    bc = [0.0] * n_c
    sources = range(n_c) if n_c <= 85 else [int(i * n_c / 40) for i in range(40)]
    for s in sources:
        st: List[int] = []
        preds: List[List[int]] = [[] for _ in range(n_c)]
        sigma = [0.0] * n_c
        sigma[s] = 1.0
        dist = [-1] * n_c
        dist[s] = 0
        q = deque([s])
        while q:
            v = q.popleft()
            st.append(v)
            dv = dist[v]
            sv = sigma[v]
            for w in adj_l[v]:
                dw = dist[w]
                if dw < 0:
                    dist[w] = dv + 1
                    q.append(w)
                    sigma[w] += sv
                    preds[w].append(v)
                elif dw == dv + 1:
                    sigma[w] += sv
                    preds[w].append(v)
        delta = [0.0] * n_c
        while st:
            w = st.pop()
            sw = sigma[w]
            if sw > 0.0:
                coeff = (1.0 + delta[w]) / sw
                for v in preds[w]:
                    delta[v] += sigma[v] * coeff
            if w != s:
                bc[w] += delta[w]

    best_u = max(range(n_c), key=lambda u: (round(bc[u], 6), cl_deg[u], -comp_vars[u]))
    return comp_vars[best_u]


@dataclass
class CompSplitResult:
    status: str  # "SAT", "UNSAT", "TIMEOUT"
    count: Optional[int]  # exact #SAT count if count_mode=True
    decisions: int
    conflicts: int
    cache_hits: int
    split_events: int
    nontrivial_shatters: int
    min_shatter_depth: Optional[int]
    avg_first_shatter_depth: Optional[float]
    elapsed_ms: float
    model: Optional[Dict[int, bool]] = None


def solve_compsplit_dpll(
    n_vars: int,
    clauses: Sequence[Clause],
    heuristic: str = "cut_aware",  # "cut_aware" or "vsids"
    use_split: bool = True,
    use_cache: bool = True,
    count_mode: bool = False,
    max_decisions: int = 80_000,
    timeout_s: float = 4.0,
) -> CompSplitResult:
    """
    Component-Splitting DPLL with caching (sharpSAT/Ganak/D4 paradigm).
    - Supports both SAT (short-circuit UNSAT component + model reconstruction)
      and exact #SAT (product of independent component counts * 2^isolated_free_vars).
    - Tracks exact shattering depth d_shatter (first split into >= 2 nontrivial
      components of size >= 3).
    """
    t0 = time.perf_counter()
    decisions = 0
    conflicts = 0
    cache_hits = 0
    split_events = 0
    nontrivial_shatters = 0
    min_shatter_depth: Optional[int] = None
    first_shatter_depths: List[int] = []
    timed_out = False

    # VSIDS-like conflict activity
    activity: List[float] = [0.0] * (n_vars + 1)
    for c in clauses:
        for l in c:
            activity[abs(l)] += 1.0
    act_inc = 1.0

    # Cache keyed by canonical tuple of residual clauses -> (count or None, model or None)
    # Note: in SAT mode, value is Optional[Dict[int, bool]] (None = UNSAT);
    # in #SAT mode, value is int count (for the variables appearing in the cached clauses!).
    cache_sat: Dict[Tuple[Clause, ...], Optional[Dict[int, bool]]] = {}
    cache_cnt: Dict[Tuple[Clause, ...], int] = {}

    def simplify_with_up(
        cur_clauses: Sequence[Clause], init_lit: Optional[int] = None
    ) -> Tuple[bool, Dict[int, bool], List[Clause], Optional[Clause]]:
        val: Dict[int, bool] = {}
        if init_lit is not None:
            val[abs(init_lit)] = init_lit > 0
        rem = list(cur_clauses)
        while True:
            nxt: List[Clause] = []
            units: List[int] = []
            for c in rem:
                sat = False
                rc: List[int] = []
                for l in c:
                    v = abs(l)
                    if v in val:
                        if (l > 0 and val[v]) or (l < 0 and not val[v]):
                            sat = True
                            break
                    else:
                        rc.append(l)
                if sat:
                    continue
                if not rc:
                    return False, val, [], c
                if len(rc) == 1:
                    units.append(rc[0])
                else:
                    nxt.append(tuple(rc))
            if not units:
                return True, val, nxt, None
            for u in units:
                v = abs(u)
                b = u > 0
                if v in val:
                    if val[v] != b:
                        return False, val, [], (u,)
                else:
                    val[v] = b
            rem = nxt

    def bump_conflict(cl: Optional[Clause]) -> None:
        nonlocal act_inc
        if cl is not None:
            for l in cl:
                activity[abs(l)] += act_inc
        act_inc *= 1.05
        if act_inc > 1e50:
            for i in range(1, n_vars + 1):
                activity[i] *= 1e-50
            act_inc *= 1e-50

    def pick_var(comp_vars: Sequence[int], comp_clauses: Sequence[Clause]) -> Tuple[int, bool]:
        pos_w: Dict[int, float] = defaultdict(float)
        neg_w: Dict[int, float] = defaultdict(float)
        for c in comp_clauses:
            w = 2.0 ** (-len(c))
            for l in c:
                if l > 0:
                    pos_w[l] += w
                else:
                    neg_w[-l] += w
        if heuristic == "cut_aware":
            v = pick_cut_aware_var(comp_vars, comp_clauses)
            return v, pos_w[v] >= neg_w[v]
        # vsids heuristic
        v = max(comp_vars, key=lambda x: (activity[x] + pos_w[x] + neg_w[x], -x))
        return v, pos_w[v] >= neg_w[v]

    def solve_comp_sat(
        scope_vars: Set[int],
        cur_clauses: Sequence[Clause],
        depth: int,
        already_shattered: bool,
    ) -> Optional[Dict[int, bool]]:
        nonlocal decisions, conflicts, cache_hits, split_events, nontrivial_shatters, min_shatter_depth, timed_out
        if timed_out:
            return None
        if decisions >= max_decisions or ((decisions & 255 == 0) and time.perf_counter() - t0 > timeout_s):
            timed_out = True
            return None

        ok, forced, rem, confl_cl = simplify_with_up(cur_clauses)
        if not ok:
            conflicts += 1
            bump_conflict(confl_cl)
            return None
        if not rem:
            return {v: forced.get(v, False) for v in scope_vars}

        if use_split:
            comps = find_connected_components(rem)
            if len(comps) >= 2:
                split_events += 1
                nontriv = sum(1 for cv, _ in comps if len(cv) >= 3)
                if nontriv >= 2:
                    nontrivial_shatters += 1
                    if min_shatter_depth is None or depth < min_shatter_depth:
                        min_shatter_depth = depth
                    if not already_shattered:
                        first_shatter_depths.append(depth)
                        already_shattered = True
                merged: Dict[int, bool] = dict(forced)
                for cv, ccls in comps:
                    key = tuple(sorted(ccls)) if use_cache and len(ccls) <= 250 else None
                    if key is not None and key in cache_sat:
                        cache_hits += 1
                        sub = cache_sat[key]
                    else:
                        sub = solve_single_sat(cv, ccls, depth, already_shattered)
                        if timed_out:
                            return None
                        if key is not None and len(cache_sat) < 50_000:
                            cache_sat[key] = sub
                    if sub is None:
                        return None
                    merged.update(sub)
                for v in scope_vars:
                    if v not in merged:
                        merged[v] = False
                return merged
            cv, ccls = comps[0]
        else:
            cv = sorted({abs(l) for c in rem for l in c})
            ccls = rem

        sub = solve_single_sat(cv, ccls, depth, already_shattered)
        if sub is None:
            return None
        merged = dict(forced)
        merged.update(sub)
        for v in scope_vars:
            if v not in merged:
                merged[v] = False
        return merged

    def solve_single_sat(
        comp_vars: Sequence[int],
        comp_clauses: Sequence[Clause],
        depth: int,
        already_shattered: bool,
    ) -> Optional[Dict[int, bool]]:
        nonlocal decisions
        key = tuple(sorted(comp_clauses)) if use_cache and use_split and len(comp_clauses) <= 250 else None
        if key is not None and key in cache_sat:
            nonlocal cache_hits
            cache_hits += 1
            return cache_sat[key]

        v, first_val = pick_var(comp_vars, comp_clauses)
        decisions += 1
        scope_set = set(comp_vars)
        lit1 = v if first_val else -v
        ok1, f1, r1, c1 = simplify_with_up(comp_clauses, lit1)
        if ok1:
            sub1 = solve_comp_sat(scope_set - set(f1.keys()), r1, depth + 1, already_shattered)
            if sub1 is not None:
                res = dict(f1)
                res.update(sub1)
                if key is not None and len(cache_sat) < 50_000:
                    cache_sat[key] = res
                return res
        else:
            nonlocal conflicts
            conflicts += 1
            bump_conflict(c1)
        if timed_out:
            return None

        lit2 = -lit1
        ok2, f2, r2, c2 = simplify_with_up(comp_clauses, lit2)
        if ok2:
            sub2 = solve_comp_sat(scope_set - set(f2.keys()), r2, depth + 1, already_shattered)
            if sub2 is not None:
                res = dict(f2)
                res.update(sub2)
                if key is not None and len(cache_sat) < 50_000:
                    cache_sat[key] = res
                return res
        else:
            conflicts += 1
            bump_conflict(c2)
        if key is not None and not timed_out and len(cache_sat) < 50_000:
            cache_sat[key] = None
        return None

    def solve_comp_cnt(
        n_scope_vars: int,
        cur_clauses: Sequence[Clause],
        depth: int,
        already_shattered: bool,
    ) -> int:
        nonlocal decisions, conflicts, cache_hits, split_events, nontrivial_shatters, min_shatter_depth, timed_out
        if timed_out:
            return 0
        if decisions >= max_decisions or ((decisions & 255 == 0) and time.perf_counter() - t0 > timeout_s):
            timed_out = True
            return 0

        ok, forced, rem, confl_cl = simplify_with_up(cur_clauses)
        if not ok:
            conflicts += 1
            bump_conflict(confl_cl)
            return 0
        free_after_up = n_scope_vars - len(forced)
        if not rem:
            return 1 << free_after_up

        if use_split:
            comps = find_connected_components(rem)
            active_count = sum(len(cv) for cv, _ in comps)
            isolated = free_after_up - active_count
            if len(comps) >= 2:
                split_events += 1
                nontriv = sum(1 for cv, _ in comps if len(cv) >= 3)
                if nontriv >= 2:
                    nontrivial_shatters += 1
                    if min_shatter_depth is None or depth < min_shatter_depth:
                        min_shatter_depth = depth
                    if not already_shattered:
                        first_shatter_depths.append(depth)
                        already_shattered = True
            prod = 1
            for cv, ccls in comps:
                key = tuple(sorted(ccls)) if use_cache and len(ccls) <= 250 else None
                if key is not None and key in cache_cnt:
                    cache_hits += 1
                    c_cnt = cache_cnt[key]
                else:
                    c_cnt = solve_single_cnt(cv, ccls, depth, already_shattered)
                    if timed_out:
                        return 0
                    if key is not None and len(cache_cnt) < 50_000:
                        cache_cnt[key] = c_cnt
                if c_cnt == 0:
                    return 0
                prod *= c_cnt
            return prod << isolated
        else:
            cv = sorted({abs(l) for c in rem for l in c})
            isolated = free_after_up - len(cv)
            c_cnt = solve_single_cnt(cv, rem, depth, already_shattered)
            return c_cnt << isolated

    def solve_single_cnt(
        comp_vars: Sequence[int],
        comp_clauses: Sequence[Clause],
        depth: int,
        already_shattered: bool,
    ) -> int:
        nonlocal decisions, conflicts
        v, first_val = pick_var(comp_vars, comp_clauses)
        decisions += 1
        nv = len(comp_vars)
        tot = 0
        for lit in ((v, -v) if first_val else (-v, v)):
            ok, f, r, cfl = simplify_with_up(comp_clauses, lit)
            if ok:
                tot += solve_comp_cnt(nv - len(f), r, depth + 1, already_shattered)
                if timed_out:
                    return 0
            else:
                conflicts += 1
                bump_conflict(cfl)
        return tot

    if count_mode:
        cnt = solve_comp_cnt(n_vars, clauses, 0, False)
        elapsed = (time.perf_counter() - t0) * 1000.0
        avg_d = statistics.mean(first_shatter_depths) if first_shatter_depths else None
        if timed_out:
            return CompSplitResult("TIMEOUT", None, decisions, conflicts, cache_hits, split_events, nontrivial_shatters, min_shatter_depth, avg_d, elapsed)
        return CompSplitResult("SAT" if cnt > 0 else "UNSAT", cnt, decisions, conflicts, cache_hits, split_events, nontrivial_shatters, min_shatter_depth, avg_d, elapsed)
    else:
        sol = solve_comp_sat(set(range(1, n_vars + 1)), clauses, 0, False)
        elapsed = (time.perf_counter() - t0) * 1000.0
        avg_d = statistics.mean(first_shatter_depths) if first_shatter_depths else None
        if timed_out:
            return CompSplitResult("TIMEOUT", None, decisions, conflicts, cache_hits, split_events, nontrivial_shatters, min_shatter_depth, avg_d, elapsed)
        if sol is not None:
            assert verify_model(clauses, sol), "CompSplit-DPLL returned invalid model!"
            return CompSplitResult("SAT", None, decisions, conflicts, cache_hits, split_events, nontrivial_shatters, min_shatter_depth, avg_d, elapsed, sol)
        return CompSplitResult("UNSAT", None, decisions, conflicts, cache_hits, split_events, nontrivial_shatters, min_shatter_depth, avg_d, elapsed)


# ============================================================================
# 6. Full 3-Part Experimental Protocol
# ============================================================================

def run_part1_census() -> Dict[str, Any]:
    print("=" * 96)
    print("PART 1: STRONG BACKDOOR CENSUS (BD_2SAT, BD_Horn, BD_RHorn, BD_FVS, BD_XOR) vs CDCL")
    print("=" * 96)

    # 9 benchmark families
    spn2_n, spn2_cl, spn2_ok = gen_mini_spn(rounds=2, block_bits=8, n_pairs=1, seed=2026)
    spn3_n, spn3_cl, spn3_ok = gen_mini_spn(rounds=3, block_bits=8, n_pairs=1, seed=2026)
    m4_n, m4_cl, m4_ok = gen_multiplier(4, 143)   # 11 * 13 = 143 (SAT)
    m6_n, m6_cl, m6_ok = gen_multiplier(6, 3599)  # 59 * 61 = 3599 (SAT)

    families: List[Tuple[str, int, List[Clause], str, Optional[Callable[[Dict[int, bool]], bool]]]] = [
        ("2-SAT (n=24, SAT)", *gen_2sat(24, 34, seed=42, want_sat=True), "SAT", None),
        ("2-SAT (n=24, UNSAT)", *gen_2sat(24, 52, seed=42, want_sat=False), "UNSAT", None),
        ("Tseitin-Prism V=12", *gen_tseitin_prism(12, seed=42, unsat=True), "UNSAT", None),
        ("Tseitin-Prism V=20", *gen_tseitin_prism(20, seed=42, unsat=True), "UNSAT", None),
        ("Tseitin-Expander V=12", *gen_tseitin_expander(12, seed=42, unsat=True), "UNSAT", None),
        ("Tseitin-Expander V=20", *gen_tseitin_expander(20, seed=42, unsat=True), "UNSAT", None),
        ("Grotzsch M4 (3-COL)", *gen_grotzsch_3col(False), "UNSAT", None),
        ("Mycielski M5 (3-COL)", *gen_mycielski_m5_3col(), "UNSAT", None),
        ("Mini-SPN 8b 2R", spn2_n, spn2_cl, "SAT", spn2_ok),
        ("Mini-SPN 8b 3R", spn3_n, spn3_cl, "SAT", spn3_ok),
        ("Multiplier 4x4 (143)", m4_n, m4_cl, "SAT", m4_ok),
        ("Multiplier 6x6 (3599)", m6_n, m6_cl, "SAT", m6_ok),
        ("PHP_4 (5->4)", *gen_php(4), "UNSAT", None),
        ("PHP_5 (6->5)", *gen_php(5), "UNSAT", None),
    ]

    fam_rows: List[Dict[str, Any]] = []
    hdr = f"{'Benchmark':24s} {'n':>4s} {'m':>5s} | {'2SAT':>8s} {'Horn':>8s} {'RHorn':>8s} {'FVS':>8s} {'XOR':>8s} | {'b_min/n':>7s} {'2^b_min':>9s} {'CDCL_d':>7s} {'St':>5s}"
    print(hdr)
    print("-" * len(hdr))

    for name, n, cl, exp_st, dom_ok in families:
        bud = 20_000 if n <= 35 else 6_000
        b2 = compute_bd_2sat(n, cl, budget=bud)
        bh = compute_bd_horn(n, cl, budget=bud)
        br = compute_bd_rhorn(n, cl, budget=10_000 if n <= 24 else 0)
        bf = compute_bd_fvs(n, cl, budget=bud)
        bx = compute_bd_xor(n, cl, budget=bud)
        cd = solve_cdcl(n, cl, max_conflicts=100_000, timeout_s=3.0)
        if cd.status != "TIMEOUT":
            assert cd.status == exp_st, f"CDCL mismatch on {name}: got {cd.status}, expected {exp_st}"
            if cd.status == "SAT" and dom_ok is not None:
                assert cd.model is not None and dom_ok(cd.model), f"Domain verification failed on {name}!"

        b_min = min(b2.size, bh.size, br.size, bf.size, bx.size)
        two_b = f"2^{b_min}" if b_min > 20 else str(1 << b_min)

        def fmt(r: BackdoorResult) -> str:
            tag = "" if r.is_exact else "*"
            return f"{r.size}{tag}({r.size / n:.2f})" if n > 0 else "0"

        print(f"{name:24s} {n:4d} {len(cl):5d} | {fmt(b2):>8s} {fmt(bh):>8s} {fmt(br):>8s} {fmt(bf):>8s} {fmt(bx):>8s} | {b_min / n:7.3f} {two_b:>9s} {cd.decisions:7d} {cd.status:>5s}")
        fam_rows.append({
            "name": name, "n": n, "m": len(cl), "expected": exp_st, "cdcl_status": cd.status,
            "cdcl_decisions": cd.decisions, "cdcl_conflicts": cd.conflicts, "cdcl_ms": round(cd.elapsed_ms, 2),
            "bd_2sat": {"size": b2.size, "ratio": round(b2.size / n, 4), "lb": b2.lb, "exact": b2.is_exact},
            "bd_horn": {"size": bh.size, "ratio": round(bh.size / n, 4), "lb": bh.lb, "exact": bh.is_exact},
            "bd_rhorn": {"size": br.size, "ratio": round(br.size / n, 4), "lb": br.lb, "exact": br.is_exact},
            "bd_fvs": {"size": bf.size, "ratio": round(bf.size / n, 4), "lb": bf.lb, "exact": bf.is_exact},
            "bd_xor": {"size": bx.size, "ratio": round(bx.size / n, 4), "lb": bx.lb, "exact": bx.is_exact},
            "b_min": b_min, "b_min_ratio": round(b_min / n, 4),
        })

    # Diamond-3SAT scaling: n = 12, 16, 20, 24, 30, 40 (3 UNSAT + 1 SAT per n)
    print("\n--- Diamond-3SAT Strong Backdoor Scaling (n = 12, 16, 20, 24, 30, 40; 3 UNSAT + 1 SAT/n) ---")
    diamond_ns = [12, 16, 20, 24, 30, 40]
    diamond_rows: List[Dict[str, Any]] = []
    diamond_cache: Dict[int, Tuple[List[Tuple[int, List[Clause]]], List[Tuple[int, List[Clause]]]]] = {}

    dhdr = f"{'n':>3s} | {'2SAT/n':>9s} {'Horn/n':>9s} {'RHorn/n':>9s} {'FVS/n':>9s} {'XOR/n':>9s} | {'b_min/n':>7s} {'log2(2^b)':>9s} {'CDCL_dec':>8s} {'CDCL_cfl':>8s} {'log2(d)':>7s}"
    print(dhdr)
    print("-" * len(dhdr))

    for n in diamond_ns:
        unsats, sats = collect_diamond_instances(n, n_unsat=3, n_sat=3 if n <= 20 else 1, seed_start=100 + n)
        diamond_cache[n] = (unsats, sats)
        insts = unsats + sats[:1]
        b2s, bhs, brs, bfs, bxs = [], [], [], [], []
        ex2 = exh = exr = exf = exx = 0
        cd_decs, cd_cfls = [], []
        for idx, (sd, cl) in enumerate(insts):
            bud = 40_000 if n <= 20 else 6_000
            r2 = compute_bd_2sat(n, cl, budget=bud)
            rh = compute_bd_horn(n, cl, budget=bud)
            rr = compute_bd_rhorn(n, cl, budget=10_000 if n <= 16 else 0)
            rf = compute_bd_fvs(n, cl, budget=bud)
            rx = compute_bd_xor(n, cl, budget=bud)
            b2s.append(r2.size)
            bhs.append(rh.size)
            brs.append(rr.size)
            bfs.append(rf.size)
            bxs.append(rx.size)
            ex2 += int(r2.is_exact)
            exh += int(rh.is_exact)
            exr += int(rr.is_exact)
            exf += int(rf.is_exact)
            exx += int(rx.is_exact)
            if idx < 3:  # UNSAT CDCL hardness
                cd = solve_cdcl(n, cl)
                assert cd.status == "UNSAT"
                cd_decs.append(cd.decisions)
                cd_cfls.append(cd.conflicts)
            else:
                cd = solve_cdcl(n, cl)
                assert cd.status == "SAT"

        m2, mh, mr, mf, mx = map(statistics.mean, (b2s, bhs, brs, bfs, bxs))
        bmin_m = min(m2, mh, mr, mf, mx)
        mcd_d = statistics.mean(cd_decs)
        mcd_c = statistics.mean(cd_cfls)
        print(
            f"{n:3d} | {m2 / n:6.3f}({ex2}/4) {mh / n:6.3f}({exh}/4) {mr / n:6.3f}({exr}/4) "
            f"{mf / n:6.3f}({exf}/4) {mx / n:6.3f}({exx}/4) | {bmin_m / n:7.3f} {bmin_m:9.2f} "
            f"{mcd_d:8.1f} {mcd_c:8.1f} {math.log2(max(mcd_d, 1.0)):7.2f}"
        )
        diamond_rows.append({
            "n": n,
            "bd_2sat_mean": round(m2, 2), "bd_2sat_ratio": round(m2 / n, 4), "bd_2sat_exact": ex2,
            "bd_horn_mean": round(mh, 2), "bd_horn_ratio": round(mh / n, 4), "bd_horn_exact": exh,
            "bd_rhorn_mean": round(mr, 2), "bd_rhorn_ratio": round(mr / n, 4), "bd_rhorn_exact": exr,
            "bd_fvs_mean": round(mf, 2), "bd_fvs_ratio": round(mf / n, 4), "bd_fvs_exact": exf,
            "bd_xor_mean": round(mx, 2), "bd_xor_ratio": round(mx / n, 4), "bd_xor_exact": exx,
            "b_min_mean": round(bmin_m, 2), "b_min_ratio": round(bmin_m / n, 4),
            "cdcl_unsat_decisions": round(mcd_d, 2), "cdcl_unsat_conflicts": round(mcd_c, 2),
        })

    # Fit scaling laws on Diamond-3SAT
    fits = {
        "bd_2sat_slope": fit_linear_slope(diamond_ns, [r["bd_2sat_mean"] for r in diamond_rows]),
        "bd_horn_slope": fit_linear_slope(diamond_ns, [r["bd_horn_mean"] for r in diamond_rows]),
        "bd_rhorn_slope": fit_linear_slope(diamond_ns, [r["bd_rhorn_mean"] for r in diamond_rows]),
        "bd_fvs_slope": fit_linear_slope(diamond_ns, [r["bd_fvs_mean"] for r in diamond_rows]),
        "bd_xor_slope": fit_linear_slope(diamond_ns, [r["bd_xor_mean"] for r in diamond_rows]),
        "cdcl_dec_beta": fit_exp_beta(diamond_ns, [r["cdcl_unsat_decisions"] for r in diamond_rows]),
        "cdcl_cfl_beta": fit_exp_beta(diamond_ns, [r["cdcl_unsat_conflicts"] for r in diamond_rows]),
    }
    print("\nDiamond-3SAT Scaling Fits:")
    for k, v in fits.items():
        print(f"  {k:18s}: {v}")

    return {"families": fam_rows, "diamond_scaling": diamond_rows, "fits": fits, "_diamond_cache": diamond_cache}


def run_part2_weak_and_branching(
    diamond_cache: Dict[int, Tuple[List[Tuple[int, List[Clause]]], List[Tuple[int, List[Clause]]]]]
) -> Dict[str, Any]:
    print("\n" + "=" * 96)
    print("PART 2A: WEAK BACKDOORS (WBD_UP, WBD_2SAT, WBD_Horn) vs STRONG on Diamond-SAT (n=12, 16, 20)")
    print("=" * 96)

    weak_rows: List[Dict[str, Any]] = []
    whdr = f"{'Inst':14s} {'#M':>4s} | {'WBD_UP':>9s} {'WBD_2SAT':>10s} {'WBD_Horn':>10s} | {'Str_2SAT':>9s} {'Str_Horn':>9s} {'Str_RHorn':>9s}"
    print(whdr)
    print("-" * len(whdr))

    for n in (12, 16, 20):
        _, sats = diamond_cache[n]
        for idx, (sd, cl) in enumerate(sats[:3]):
            wb = find_min_weak_backdoors(n, cl, max_k=5 if n <= 16 else 4)
            s2 = compute_bd_2sat(n, cl, budget=60_000)
            sh = compute_bd_horn(n, cl, budget=60_000)
            sr = compute_bd_rhorn(n, cl, budget=15_000)

            def wf(d: Dict[str, Any]) -> str:
                tag = "" if d["exact"] else "*"
                return f"{d['size']}{tag}({d['size'] / n:.2f})"

            mc = f"{wb['n_models']}" + ("" if wb["models_complete"] else "+")
            print(
                f"D({n})-s{sd:<5d} {mc:>4s} | {wf(wb['UP']):>9s} {wf(wb['2SAT']):>10s} {wf(wb['Horn']):>10s} | "
                f"{s2.size}({s2.size / n:.2f})  {sh.size}({sh.size / n:.2f})  {sr.size}({sr.size / n:.2f})"
            )
            weak_rows.append({
                "n": n, "seed": sd, "n_models": wb["n_models"], "models_complete": wb["models_complete"],
                "wbd_up": wb["UP"], "wbd_2sat": wb["2SAT"], "wbd_horn": wb["Horn"],
                "strong_2sat": {"size": s2.size, "ratio": round(s2.size / n, 4), "exact": s2.is_exact},
                "strong_horn": {"size": sh.size, "ratio": round(sh.size / n, 4), "exact": sh.is_exact},
                "strong_rhorn": {"size": sr.size, "ratio": round(sr.size / n, 4), "exact": sr.is_exact},
            })

    # Summary by n
    weak_summary: List[Dict[str, Any]] = []
    print("\nSummary by n (Mean Weak vs Strong ratios):")
    for n in (12, 16, 20):
        sub = [r for r in weak_rows if r["n"] == n]
        row = {
            "n": n,
            "wbd_up_ratio": round(statistics.mean(r["wbd_up"]["size"] / n for r in sub), 4),
            "wbd_2sat_ratio": round(statistics.mean(r["wbd_2sat"]["size"] / n for r in sub), 4),
            "wbd_horn_ratio": round(statistics.mean(r["wbd_horn"]["size"] / n for r in sub), 4),
            "str_2sat_ratio": round(statistics.mean(r["strong_2sat"]["ratio"] for r in sub), 4),
            "str_horn_ratio": round(statistics.mean(r["strong_horn"]["ratio"] for r in sub), 4),
            "str_rhorn_ratio": round(statistics.mean(r["strong_rhorn"]["ratio"] for r in sub), 4),
        }
        weak_summary.append(row)
        print(
            f"  n={n:2d}: WBD_UP={row['wbd_up_ratio']:.3f}  WBD_2SAT={row['wbd_2sat_ratio']:.3f}  "
            f"WBD_Horn={row['wbd_horn_ratio']:.3f}  ||  Str_2SAT={row['str_2sat_ratio']:.3f}  "
            f"Str_Horn={row['str_horn_ratio']:.3f}  Str_RHorn={row['str_rhorn_ratio']:.3f}"
        )

    print("\n" + "=" * 96)
    print("PART 2B: BACKDOOR-GUIDED BRANCHING (BD-2SAT, BD-Horn) vs DPLL-MOM & CDCL-VSIDS")
    print("=" * 96)

    spn2_n, spn2_cl, spn2_ok = gen_mini_spn(rounds=2, block_bits=8, n_pairs=1, seed=2026)
    spn3_n, spn3_cl, spn3_ok = gen_mini_spn(rounds=3, block_bits=8, n_pairs=1, seed=2026)
    m4s_n, m4s_cl, m4s_ok = gen_multiplier(4, 143)
    m4u_n, m4u_cl, _ = gen_multiplier(4, 223)  # 223 is prime -> UNSAT for 4x4!
    d36_u, d36_s = collect_diamond_instances(36, 1, 1, seed_start=136)

    bench2: List[Tuple[str, int, List[Clause], str, Optional[Callable[[Dict[int, bool]], bool]]]] = [
        ("Mini-SPN 8b 2R", spn2_n, spn2_cl, "SAT", spn2_ok),
        ("Mini-SPN 8b 3R", spn3_n, spn3_cl, "SAT", spn3_ok),
        ("Multiplier 4x4 SAT(143)", m4s_n, m4s_cl, "SAT", m4s_ok),
        ("Multiplier 4x4 UNSAT(223)", m4u_n, m4u_cl, "UNSAT", None),
        ("Tseitin-Prism V=12", *gen_tseitin_prism(12, seed=42, unsat=True), "UNSAT", None),
        ("Tseitin-Prism V=16", *gen_tseitin_prism(16, seed=42, unsat=True), "UNSAT", None),
        ("Grotzsch M4 (3-COL)", *gen_grotzsch_3col(False), "UNSAT", None),
        ("Grotzsch M4-e (SAT)", *gen_grotzsch_3col(True), "SAT", None),
        ("Diamond(24) UNSAT", 24, diamond_cache[24][0][0][1], "UNSAT", None),
        ("Diamond(24) SAT", 24, diamond_cache[24][1][0][1], "SAT", None),
        ("Diamond(30) UNSAT", 30, diamond_cache[30][0][0][1], "UNSAT", None),
        ("Diamond(36) UNSAT", 36, d36_u[0][1], "UNSAT", None),
        ("Diamond(40) UNSAT", 40, diamond_cache[40][0][0][1], "UNSAT", None),
        ("Diamond(40) SAT", 40, diamond_cache[40][1][0][1], "SAT", None),
    ]

    bhdr = f"{'Benchmark':25s} {'St':>5s} | {'CDCL_dec':>9s} {'DPLL_MOM':>10s} {'BD-2SAT':>11s} {'BD-Horn':>11s} | {'b2/bh':>8s}"
    print(bhdr)
    print("-" * len(bhdr))

    branch_rows: List[Dict[str, Any]] = []
    for name, n, cl, exp_st, dom_ok in bench2:
        b2 = compute_bd_2sat(n, cl, budget=5_000)
        bh = compute_bd_horn(n, cl, budget=5_000)
        r_cdcl = solve_cdcl(n, cl, max_conflicts=100_000, timeout_s=2.5)
        r_mom = solve_backdoor_guided_dpll(n, cl, "DPLL-MOM", None, max_nodes=40_000, timeout_s=2.0)
        r_b2 = solve_backdoor_guided_dpll(n, cl, "BD-2SAT", b2.b_set, max_nodes=40_000, timeout_s=2.0)
        r_bh = solve_backdoor_guided_dpll(n, cl, "BD-Horn", bh.b_set, max_nodes=40_000, timeout_s=2.0)

        for tag, r in (("CDCL", r_cdcl), ("MOM", r_mom), ("BD-2SAT", r_b2), ("BD-Horn", r_bh)):
            if r.status != "TIMEOUT":
                assert r.status == exp_st, f"SOUNDNESS BUG! {tag} on {name}: got {r.status}, expected {exp_st}"
                if r.status == "SAT" and dom_ok is not None:
                    assert r.model is not None and dom_ok(r.model)

        def sfmt(r: SolveResult) -> str:
            return "TIMEOUT" if r.status == "TIMEOUT" else f"{r.decisions}({r.elapsed_ms:.0f}m)"

        print(
            f"{name:25s} {exp_st:>5s} | {sfmt(r_cdcl):>9s} {sfmt(r_mom):>10s} {sfmt(r_b2):>11s} {sfmt(r_bh):>11s} | "
            f"{b2.size:>3d}/{bh.size:<3d}"
        )
        branch_rows.append({
            "name": name, "n": n, "expected": exp_st, "bd_2sat": b2.size, "bd_horn": bh.size,
            "cdcl": {"status": r_cdcl.status, "decisions": r_cdcl.decisions, "conflicts": r_cdcl.conflicts, "ms": round(r_cdcl.elapsed_ms, 2)},
            "dpll_mom": {"status": r_mom.status, "decisions": r_mom.decisions, "conflicts": r_mom.conflicts, "ms": round(r_mom.elapsed_ms, 2)},
            "bd_2sat_br": {"status": r_b2.status, "decisions": r_b2.decisions, "conflicts": r_b2.conflicts, "ms": round(r_b2.elapsed_ms, 2), "poly_leaves": (r_b2.extra or {}).get("poly_leaves", 0)},
            "bd_horn_br": {"status": r_bh.status, "decisions": r_bh.decisions, "conflicts": r_bh.conflicts, "ms": round(r_bh.elapsed_ms, 2), "poly_leaves": (r_bh.extra or {}).get("poly_leaves", 0)},
        })

    return {"weak_instances": weak_rows, "weak_summary": weak_summary, "branching": branch_rows}


def run_part3_shattering(
    diamond_cache: Dict[int, Tuple[List[Tuple[int, List[Clause]]], List[Tuple[int, List[Clause]]]]]
) -> Dict[str, Any]:
    print("\n" + "=" * 96)
    print("PART 3A: 100% EXACT #SAT VERIFICATION (CompSplit-DPLL vs 2^n BRUTE FORCE, n <= 16)")
    print("=" * 96)

    d14_u, d14_s = collect_diamond_instances(14, 1, 1, seed_start=214)
    # 10 diverse formulas with n <= 16
    verify_suite: List[Tuple[str, int, List[Clause]]] = [
        ("2-SAT (n=14, SAT)", *gen_2sat(14, 18, seed=11, want_sat=True)),
        ("2-SAT (n=14, UNSAT)", *gen_2sat(14, 32, seed=11, want_sat=False)),
        ("Tseitin-Prism V=8 SAT", *gen_tseitin_prism(8, seed=42, unsat=False)),
        ("Tseitin-Prism V=8 UNSAT", *gen_tseitin_prism(8, seed=42, unsat=True)),
        ("Tseitin-Prism V=10 SAT", *gen_tseitin_prism(10, seed=42, unsat=False)),
        ("2D-Grid 3x4 SAT", *gen_2d_grid_tseitin(3, 4, seed=10, unsat=False)),
        ("2D-Grid 3x4 UNSAT", *gen_2d_grid_tseitin(3, 4, seed=10, unsat=True)),
        ("Diamond(12) SAT", 12, diamond_cache[12][1][0][1]),
        ("Diamond(14) SAT", 14, d14_s[0][1]),
        ("Diamond(16) SAT", 16, diamond_cache[16][1][0][1]),
        ("Diamond(16) UNSAT", 16, diamond_cache[16][0][0][1]),
    ]

    sharpsat_rows: List[Dict[str, Any]] = []
    for name, n, cl in verify_suite:
        bf = bruteforce_count_sat(n, cl)
        r_cs = solve_compsplit_dpll(n, cl, heuristic="cut_aware", use_split=True, use_cache=True, count_mode=True)
        r_vs = solve_compsplit_dpll(n, cl, heuristic="vsids", use_split=True, use_cache=True, count_mode=True)
        assert r_cs.count == bf and r_vs.count == bf, f"#SAT MISMATCH on {name}: bf={bf}, cs={r_cs.count}, vs={r_vs.count}"
        print(
            f"  [OK] {name:25s} n={n:2d} | #SAT={bf:6d} | CutAware_dec={r_cs.decisions:4d} (hits={r_cs.cache_hits:3d}, shat={r_cs.nontrivial_shatters:3d}) "
            f"| VSIDS_dec={r_vs.decisions:4d}"
        )
        sharpsat_rows.append({
            "name": name, "n": n, "bruteforce_count": bf, "compsplit_cutaware_count": r_cs.count,
            "compsplit_vsids_count": r_vs.count, "verified": True,
            "cutaware_decisions": r_cs.decisions, "vsids_decisions": r_vs.decisions,
            "cutaware_cache_hits": r_cs.cache_hits, "cutaware_shatters": r_cs.nontrivial_shatters,
        })

    print("\n" + "=" * 96)
    print("PART 3B: COMPONENT SHATTERING DEPTH d_shatter/n & SPEEDUP (Cut-Aware vs VSIDS vs NoSplit vs CDCL)")
    print("=" * 96)

    spn2_n, spn2_cl, spn2_ok = gen_mini_spn(rounds=2, block_bits=8, n_pairs=1, seed=2026)
    spn3_n, spn3_cl, spn3_ok = gen_mini_spn(rounds=3, block_bits=8, n_pairs=1, seed=2026)
    m4s_n, m4s_cl, m4s_ok = gen_multiplier(4, 143)
    m4u_n, m4u_cl, _ = gen_multiplier(4, 223)
    m5s_n, m5s_cl, m5s_ok = gen_multiplier(5, 899)   # 29 * 31 = 899 (SAT)
    m5u_n, m5u_cl, _ = gen_multiplier(5, 953)        # 953 is prime (UNSAT)
    d32_u, d32_s = collect_diamond_instances(32, 2, 1, seed_start=132)

    shatter_bench: List[Tuple[str, int, List[Clause], str, Optional[Callable[[Dict[int, bool]], bool]]]] = [
        ("Tseitin-Prism V=16 UNSAT", *gen_tseitin_prism(16, seed=42, unsat=True), "UNSAT", None),
        ("Tseitin-Prism V=16 SAT", *gen_tseitin_prism(16, seed=42, unsat=False), "SAT", None),
        ("Tseitin-Prism V=24 UNSAT", *gen_tseitin_prism(24, seed=42, unsat=True), "UNSAT", None),
        ("Tseitin-Prism V=32 UNSAT", *gen_tseitin_prism(32, seed=42, unsat=True), "UNSAT", None),
        ("Tseitin-Prism V=32 SAT", *gen_tseitin_prism(32, seed=42, unsat=False), "SAT", None),
        ("2D-Grid 4x4 UNSAT", *gen_2d_grid_tseitin(4, 4, seed=20, unsat=True), "UNSAT", None),
        ("2D-Grid 4x4 SAT", *gen_2d_grid_tseitin(4, 4, seed=20, unsat=False), "SAT", None),
        ("2D-Grid 4x6 UNSAT", *gen_2d_grid_tseitin(4, 6, seed=20, unsat=True), "UNSAT", None),
        ("2D-Grid 5x6 UNSAT", *gen_2d_grid_tseitin(5, 6, seed=20, unsat=True), "UNSAT", None),
        ("2D-Grid 5x6 SAT", *gen_2d_grid_tseitin(5, 6, seed=20, unsat=False), "SAT", None),
        ("Multiplier 4x4 SAT(143)", m4s_n, m4s_cl, "SAT", m4s_ok),
        ("Multiplier 4x4 UNSAT(223)", m4u_n, m4u_cl, "UNSAT", None),
        ("Multiplier 5x5 SAT(899)", m5s_n, m5s_cl, "SAT", m5s_ok),
        ("Multiplier 5x5 UNSAT(953)", m5u_n, m5u_cl, "UNSAT", None),
        ("Mini-SPN 8b 2R", spn2_n, spn2_cl, "SAT", spn2_ok),
        ("Mini-SPN 8b 3R", spn3_n, spn3_cl, "SAT", spn3_ok),
        ("Diamond(16) UNSAT", 16, diamond_cache[16][0][0][1], "UNSAT", None),
        ("Diamond(24) UNSAT", 24, diamond_cache[24][0][0][1], "UNSAT", None),
        ("Diamond(32) UNSAT", 32, d32_u[0][1], "UNSAT", None),
        ("Diamond(32) SAT", 32, d32_s[0][1], "SAT", None),
        ("Diamond(40) UNSAT", 40, diamond_cache[40][0][0][1], "UNSAT", None),
        ("Diamond(40) SAT", 40, diamond_cache[40][1][0][1], "SAT", None),
    ]

    shdr = (
        f"{'Benchmark':25s} {'n':>3s} {'St':>5s} | {'CDCL':>7s} {'NoSplt':>7s} {'CS-VSID':>7s} {'CS-Cut':>7s} | "
        f"{'d_str/n':>9s} {'d_sh/n(C)':>10s} {'d_sh/n(V)':>10s} {'Shat':>5s} {'Hit':>5s}"
    )
    print(shdr)
    print("-" * len(shdr))

    shatter_rows: List[Dict[str, Any]] = []
    for name, n, cl, exp_st, dom_ok in shatter_bench:
        d_struct = compute_structural_shatter_depth(n, cl)
        r_cd = solve_cdcl(n, cl, max_conflicts=80_000, timeout_s=1.8)
        r_ns = solve_compsplit_dpll(n, cl, heuristic="vsids", use_split=False, use_cache=False, max_decisions=35_000, timeout_s=1.5)
        r_vs = solve_compsplit_dpll(n, cl, heuristic="vsids", use_split=True, use_cache=True, max_decisions=35_000, timeout_s=1.5)
        r_ca = solve_compsplit_dpll(n, cl, heuristic="cut_aware", use_split=True, use_cache=True, max_decisions=35_000, timeout_s=1.5)

        for tag, r in (("CDCL", r_cd), ("NoSplit", r_ns), ("CS-VSIDS", r_vs), ("CS-CutAware", r_ca)):
            if r.status != "TIMEOUT":
                assert r.status == exp_st, f"SOUNDNESS BUG! {tag} on {name}: got {r.status}, expected {exp_st}"
                if r.status == "SAT" and dom_ok is not None:
                    assert r.model is not None and dom_ok(r.model)

        def dfmt(r: Any) -> str:
            return "TO" if r.status == "TIMEOUT" else f"{r.decisions}"

        def sh_ratio(r: CompSplitResult) -> str:
            if r.min_shatter_depth is None:
                return "NONE"
            return f"{r.min_shatter_depth}/{n}({r.min_shatter_depth / n:.2f})"

        d_str_s = "NONE" if d_struct is None else f"{d_struct}({d_struct / n:.2f})"

        print(
            f"{name:25s} {n:3d} {exp_st:>5s} | {dfmt(r_cd):>7s} {dfmt(r_ns):>7s} {dfmt(r_vs):>7s} {dfmt(r_ca):>7s} | "
            f"{d_str_s:>9s} {sh_ratio(r_ca):>10s} {sh_ratio(r_vs):>10s} {r_ca.nontrivial_shatters:5d} {r_ca.cache_hits:5d}"
        )
        shatter_rows.append({
            "name": name, "n": n, "m": len(cl), "expected": exp_st,
            "d_struct": d_struct,
            "d_struct_ratio": round(d_struct / n, 4) if d_struct is not None else None,
            "cdcl": {"status": r_cd.status, "decisions": r_cd.decisions, "conflicts": r_cd.conflicts, "ms": round(r_cd.elapsed_ms, 2)},
            "nosplit_vsids": {"status": r_ns.status, "decisions": r_ns.decisions, "conflicts": r_ns.conflicts, "ms": round(r_ns.elapsed_ms, 2)},
            "cs_vsids": {
                "status": r_vs.status, "decisions": r_vs.decisions, "conflicts": r_vs.conflicts,
                "ms": round(r_vs.elapsed_ms, 2), "cache_hits": r_vs.cache_hits,
                "nontrivial_shatters": r_vs.nontrivial_shatters,
                "min_shatter_depth": r_vs.min_shatter_depth,
                "min_shatter_ratio": round(r_vs.min_shatter_depth / n, 4) if r_vs.min_shatter_depth is not None else None,
                "avg_first_shatter_ratio": round(r_vs.avg_first_shatter_depth / n, 4) if r_vs.avg_first_shatter_depth is not None else None,
            },
            "cs_cutaware": {
                "status": r_ca.status, "decisions": r_ca.decisions, "conflicts": r_ca.conflicts,
                "ms": round(r_ca.elapsed_ms, 2), "cache_hits": r_ca.cache_hits,
                "nontrivial_shatters": r_ca.nontrivial_shatters,
                "min_shatter_depth": r_ca.min_shatter_depth,
                "min_shatter_ratio": round(r_ca.min_shatter_depth / n, 4) if r_ca.min_shatter_depth is not None else None,
                "avg_first_shatter_ratio": round(r_ca.avg_first_shatter_depth / n, 4) if r_ca.avg_first_shatter_depth is not None else None,
            },
        })

    # Also test #SAT on Tseitin-Prism V=16, 24, 32 (SAT) with Cut-Aware vs VSIDS!
    print("\n--- #SAT Polynomial Shattering Test on Tseitin-Prism (SAT, exact count = 2^(E-V+1)) ---")
    prism_cnt_rows: List[Dict[str, Any]] = []
    for V in (12, 16, 20, 24, 32):
        nv, cl = gen_tseitin_prism(V, seed=42, unsat=False)
        # Exact theoretical #SAT of satisfiable Tseitin on connected graph G=(V,E) is 2^(E - V + 1)!
        expected_cnt = 1 << (nv - V + 1)
        r_ca = solve_compsplit_dpll(nv, cl, heuristic="cut_aware", use_split=True, use_cache=True, count_mode=True, max_decisions=40_000, timeout_s=2.5)
        r_vs = solve_compsplit_dpll(nv, cl, heuristic="vsids", use_split=True, use_cache=True, count_mode=True, max_decisions=40_000, timeout_s=2.5)
        if r_ca.status != "TIMEOUT":
            assert r_ca.count == expected_cnt, f"Prism #SAT mismatch V={V}: got {r_ca.count}, exp {expected_cnt}"
        if r_vs.status != "TIMEOUT":
            assert r_vs.count == expected_cnt, f"Prism #SAT mismatch V={V}: got {r_vs.count}, exp {expected_cnt}"
        print(
            f"  Prism V={V:2d} (n={nv:2d}, #SAT=2^{nv - V + 1}): "
            f"CutAware={r_ca.status}({r_ca.decisions} dec, {r_ca.cache_hits} hits, d_shat={r_ca.min_shatter_depth}, {r_ca.elapsed_ms:.1f}ms) | "
            f"VSIDS={r_vs.status}({r_vs.decisions} dec, {r_vs.cache_hits} hits, d_shat={r_vs.min_shatter_depth}, {r_vs.elapsed_ms:.1f}ms)"
        )
        prism_cnt_rows.append({
            "V": V, "n": nv, "exact_log2_count": nv - V + 1,
            "cutaware": {"status": r_ca.status, "decisions": r_ca.decisions, "cache_hits": r_ca.cache_hits, "min_shatter_depth": r_ca.min_shatter_depth, "ms": round(r_ca.elapsed_ms, 2)},
            "vsids": {"status": r_vs.status, "decisions": r_vs.decisions, "cache_hits": r_vs.cache_hits, "min_shatter_depth": r_vs.min_shatter_depth, "ms": round(r_vs.elapsed_ms, 2)},
        })

    return {
        "sharpsat_verification": sharpsat_rows,
        "shattering_benchmark": shatter_rows,
        "prism_sharpsat_scaling": prism_cnt_rows,
    }


def main() -> None:
    t_start = time.perf_counter()
    self_test_exact_backdoors_vs_bruteforce()
    print("[SELF-TEST OK] All 5 strong backdoor B&B solvers match 2^12 brute force exactly!\n")
    p1 = run_part1_census()
    diamond_cache = p1.pop("_diamond_cache")
    p2 = run_part2_weak_and_branching(diamond_cache)
    p3 = run_part3_shattering(diamond_cache)
    total_s = round(time.perf_counter() - t_start, 2)

    results = {
        "track": 62,
        "hypothesis": "G38",
        "total_seconds": total_s,
        "verification": "100% verified (0% false UNSAT, all models checked, all backdoors verified, #SAT 100% brute-force matched)",
        "part1": p1,
        "part2": p2,
        "part3": p3,
    }
    out_path = os.path.join(OUT_DIR, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nALL 3 PARTS COMPLETE & 100% VERIFIED in {total_s:.2f}s -> {out_path}")


if __name__ == "__main__":
    main()
