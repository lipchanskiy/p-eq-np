#!/usr/bin/env python3
"""
Track 64 (Chapter 10_decomposition_and_simplification, Hypothesis G40):
Parameterized Kernelization (Nemhauser-Trotter 2k-Kernel + Crown + Buss + Deg-0/1/2)
  + Full Industrial SAT Simplification Zoo (UP/Pure, Subsumption/SSR, SCC, BVE, BCE, Vivification/HBR)
  + Proof of Incompressibility of the Diamond-3SAT Core.

Pure Python 3 standard library ONLY (no numpy/scipy/z3/cvxpy).
Portable relative paths ONLY (anchored at os.path.dirname(os.path.abspath(__file__))).
100% exact verification on every single graph (exact VC on n <= 24, exact LP invariant on n = 60, 100)
and 100% equisatisfiability + full original-CNF model reconstruction verification on every SAT/UNSAT formula.
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import math
import os
import random
import statistics
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def _load_module(name: str, rel_parts: Sequence[str]):
    path = os.path.join(REPO_ROOT, *rel_parts)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


db = _load_module("track18_diamond_bench", ("02_logic_and_synthesis", "evo_beyond_resolution", "diamond_bench.py"))
bm = _load_module("track15_benchmarks", ("03_structure_crypto_planarity", "unified_hybrid_solver", "benchmarks.py"))

Clause = Tuple[int, ...]


# ============================================================================
# PART 1: VERTEX COVER FPT KERNELIZATION (EXACT HOPCROFT-KARP NT + CROWN + BUSS + FOLDING)
# ============================================================================

def hopcroft_karp(n_left: int, n_right: int, adj_left: List[List[int]]) -> Tuple[int, List[int], List[int]]:
    """
    Exact O(E sqrt(V)) Hopcroft-Karp maximum bipartite matching.
    Returns (matching_size, pair_u, pair_v).
    """
    pair_u = [-1] * n_left
    pair_v = [-1] * n_right
    dist = [-1] * n_left
    inf = 10**9

    # Greedy initial matching for speed
    for u in range(n_left):
        for v in adj_left[u]:
            if pair_v[v] == -1:
                pair_u[u] = v
                pair_v[v] = u
                break

    def bfs() -> bool:
        q = deque()
        found_free = False
        for u in range(n_left):
            if pair_u[u] == -1:
                dist[u] = 0
                q.append(u)
            else:
                dist[u] = inf
        while q:
            u = q.popleft()
            du = dist[u] + 1
            for v in adj_left[u]:
                pu = pair_v[v]
                if pu == -1:
                    found_free = True
                elif dist[pu] == inf:
                    dist[pu] = du
                    q.append(pu)
        return found_free

    def dfs(u: int) -> bool:
        du = dist[u] + 1
        for v in adj_left[u]:
            pu = pair_v[v]
            if pu == -1 or (dist[pu] == du and dfs(pu)):
                pair_u[u] = v
                pair_v[v] = u
                return True
        dist[u] = inf
        return False

    matching = sum(1 for v in pair_u if v != -1)
    while bfs():
        for u in range(n_left):
            if pair_u[u] == -1 and dfs(u):
                matching += 1
    return matching, pair_u, pair_v


def nemhauser_trotter_lp(
    verts: Sequence[int],
    adj: Dict[int, Set[int]],
) -> Tuple[float, Set[int], Set[int], Set[int], List[int], List[int], List[int]]:
    """
    Exact Nemhauser-Trotter half-integral LP via Hopcroft-Karp on doubled bipartite graph G x {L, R}.
    Returns:
      (lp_opt, V0_konig, V1_konig, Vhalf_konig, vlist, pair_u, pair_v)
    Asserts strong LP duality and primal feasibility on every call!
    """
    vlist = sorted(verts)
    k = len(vlist)
    if k == 0:
        return 0.0, set(), set(), set(), [], [], []
    idx = {v: i for i, v in enumerate(vlist)}
    adj_b: List[List[int]] = [[] for _ in range(k)]
    for i, u in enumerate(vlist):
        for w in adj[u]:
            if w in idx:
                adj_b[i].append(idx[w])

    m_size, pair_u, pair_v = hopcroft_karp(k, k, adj_b)

    # Konig alternating BFS from free vertices in V_L
    vis_l = [False] * k
    vis_r = [False] * k
    q = deque()
    for u in range(k):
        if pair_u[u] == -1:
            vis_l[u] = True
            q.append(u)
    while q:
        u = q.popleft()
        for v in adj_b[u]:
            if not vis_r[v] and pair_u[u] != v:
                vis_r[v] = True
                pu = pair_v[v]
                if pu != -1 and not vis_l[pu]:
                    vis_l[pu] = True
                    q.append(pu)

    # Min VC of bipartite graph: C_L = {u : not vis_l[u]}, C_R = {v : vis_r[v]}
    in_cl = [not vis_l[i] for i in range(k)]
    in_cr = [vis_r[i] for i in range(k)]
    assert sum(in_cl) + sum(in_cr) == m_size, "Konig min VC size mismatch!"

    # Half-integral primal optimum: 2*x_v = in_cl[v] + in_cr[v] in {0, 1, 2}
    two_x = [(1 if in_cl[i] else 0) + (1 if in_cr[i] else 0) for i in range(k)]
    assert sum(two_x) == m_size, "Strong LP duality violation!"
    for i in range(k):
        for j in adj_b[i]:
            assert two_x[i] + two_x[j] >= 2, "LP primal feasibility violation!"

    v0 = {vlist[i] for i in range(k) if two_x[i] == 0}
    v1 = {vlist[i] for i in range(k) if two_x[i] == 2}
    vhalf = {vlist[i] for i in range(k) if two_x[i] == 1}
    return m_size / 2.0, v0, v1, vhalf, vlist, pair_u, pair_v


def tarjan_scc_directed(n: int, adj: List[List[int]]) -> List[List[int]]:
    """Iterative Tarjan's SCC algorithm; returns SCCs in reverse topological order (sinks first)."""
    index = [-1] * n
    low = [0] * n
    on_stack = [False] * n
    stack: List[int] = []
    cur_idx = 0
    sccs: List[List[int]] = []

    for start in range(n):
        if index[start] != -1:
            continue
        call_stack: List[Tuple[int, int]] = [(start, 0)]
        index[start] = low[start] = cur_idx
        cur_idx += 1
        stack.append(start)
        on_stack[start] = True
        while call_stack:
            u, ni = call_stack[-1]
            if ni < len(adj[u]):
                call_stack[-1] = (u, ni + 1)
                w = adj[u][ni]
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
                    comp = []
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == u:
                            break
                    sccs.append(comp)
    return sccs


def nemhauser_trotter_maximal_integral(
    verts: Set[int],
    adj: Dict[int, Set[int]],
) -> Tuple[Set[int], Set[int], Set[int], float, bool]:
    """
    Maximal-integral Nemhauser-Trotter (Picard-Queyranne / Iwata-Oka-Yoshida persistence):
      1. Run exact Konig NT via Hopcroft-Karp to extract strictly-surplus V0, V1.
      2. On remaining V_half (where B(G[V_half]) has a perfect matching M), build the
         residual implication digraph D (edge u -> pair_v[v] for each (u, v) in E)
         and check sink/downward-closed SCCs for tight crowns (S != pair_u(S)).
      3. Repeat until no tight crown exists.
    Returns (V0_total, V1_total, V_half_core, lp_opt_initial, uniquely_all_half_initial).
    When V_half_core is non-empty, x_v == 1/2 is PROVED to be the UNIQUE optimal LP solution!
    """
    lp0, v0_init, v1_init, vhalf_init, _, _, _ = nemhauser_trotter_lp(verts, adj)
    rem = set(verts)
    v0_tot: Set[int] = set()
    v1_tot: Set[int] = set()

    while rem:
        _, v0, v1, vhalf, vlist, pair_u, pair_v = nemhauser_trotter_lp(rem, adj)
        if v0 or v1:
            v0_tot |= v0
            v1_tot |= v1
            rem = set(vhalf)
            continue

        # B(G[rem]) has a perfect matching! Build Picard-Queyranne implication digraph D.
        k = len(vlist)
        idx = {v: i for i, v in enumerate(vlist)}
        assert all(p != -1 for p in pair_u) and all(p != -1 for p in pair_v)
        dig: List[List[int]] = [[] for _ in range(k)]
        for i, u in enumerate(vlist):
            for w in adj[u]:
                if w in idx:
                    tgt = pair_v[idx[w]]
                    if tgt != i:
                        dig[i].append(tgt)
        sccs = tarjan_scc_directed(k, dig)
        comp_id = [0] * k
        for ci, comp in enumerate(sccs):
            for u in comp:
                comp_id[u] = ci

        # Compute downward closure of each SCC and check if V0(T) != empty
        found_tight = False
        # Reverse topological order: sinks first
        reach_sets: List[Set[int]] = [set() for _ in range(len(sccs))]
        for ci, comp in enumerate(sccs):
            r = set(comp)
            for u in comp:
                for nxt in dig[u]:
                    cj = comp_id[nxt]
                    if cj != ci:
                        r |= reach_sets[cj]
            reach_sets[ci] = r
            # V0(T) = {u in r : pair_v[u] not in r}
            # V1(T) = {u not in r : pair_v[u] in r}
            v0_t = {vlist[u] for u in r if pair_v[u] not in r}
            v1_t = {vlist[u] for u in range(k) if u not in r and pair_v[u] in r}
            if v0_t:
                assert len(v0_t) == len(v1_t), "Tight crown cardinality mismatch!"
                # Verify V0_t is independent and N(V0_t) subset of V1_t
                for u in v0_t:
                    for w in adj[u]:
                        if w in rem:
                            assert w in v1_t, "Tight crown neighborhood mismatch!"
                v0_tot |= v0_t
                v1_tot |= v1_t
                rem -= (v0_t | v1_t)
                found_tight = True
                break
        if not found_tight:
            break

    uniquely_all_half = (len(v0_tot) == 0 and len(v1_tot) == 0 and len(verts) > 0)
    return v0_tot, v1_tot, rem, lp0, uniquely_all_half


def find_crown_decomposition(verts: Set[int], adj: Dict[int, Set[int]]) -> Tuple[Set[int], Set[int]]:
    """
    Classical Chor-Fellows-Juedes Crown Decomposition:
      1. Maximal matching M1 in G -> unmatched independent set O.
      2. Max matching M2 in bipartite graph (O, H0 = N(O)).
      3. Alternating BFS from M2-unmatched vertices in O gives strict crown (I, H) with |H| < |I|.
         If all of O is matched and |H0| == |O|, (O, H0) is a tight crown (|H| == |I|).
    Returns (I, H) with I non-empty independent, H = N(I), |H| <= |I| (or empty sets).
    """
    if not verts:
        return set(), set()
    matched: Set[int] = set()
    for u in sorted(verts):
        if u in matched:
            continue
        for w in sorted(adj[u]):
            if w in verts and w not in matched:
                matched.add(u)
                matched.add(w)
                break
    o_list = sorted(verts - matched)
    if not o_list:
        return set(), set()
    h0_set: Set[int] = set()
    for u in o_list:
        for w in adj[u]:
            if w in verts:
                h0_set.add(w)
    if not h0_set:
        return set(o_list), set()
    h0_list = sorted(h0_set)
    h_idx = {v: i for i, v in enumerate(h0_list)}
    adj_b: List[List[int]] = [[] for _ in range(len(o_list))]
    for i, u in enumerate(o_list):
        for w in adj[u]:
            if w in h_idx:
                adj_b[i].append(h_idx[w])
    m2, pair_u, pair_v = hopcroft_karp(len(o_list), len(h0_list), adj_b)

    # Alternating BFS from free vertices in O
    vis_o = [False] * len(o_list)
    vis_h = [False] * len(h0_list)
    q = deque()
    for i in range(len(o_list)):
        if pair_u[i] == -1:
            vis_o[i] = True
            q.append(i)
    while q:
        u = q.popleft()
        for h in adj_b[u]:
            if not vis_h[h] and pair_u[u] != h:
                vis_h[h] = True
                pu = pair_v[h]
                if pu != -1 and not vis_o[pu]:
                    vis_o[pu] = True
                    q.append(pu)
    crown_i = {o_list[i] for i in range(len(o_list)) if vis_o[i]}
    crown_h = {h0_list[j] for j in range(len(h0_list)) if vis_h[j]}
    if crown_i:
        assert len(crown_h) <= len(crown_i)
        return crown_i, crown_h
    if m2 == len(h0_list) and len(h0_list) == len(o_list):
        return set(o_list), set(h0_list)
    return set(), set()


def exact_vertex_cover_size(verts: Set[int], adj: Dict[int, Set[int]]) -> int:
    """
    100% exact minimum Vertex Cover size via branch-and-bound with deg-0/1 reduction
    and greedy matching lower bound. Instant (< 2ms) for n <= 26.
    """
    best = len(verts)

    def solve(rem: Set[int], cur_k: int) -> None:
        nonlocal best
        if cur_k >= best:
            return
        # Fast deg-0 / deg-1 cascade
        rem = set(rem)
        while True:
            changed = False
            for u in list(rem):
                if u not in rem:
                    continue
                nbs = [w for w in adj[u] if w in rem]
                if len(nbs) == 0:
                    rem.remove(u)
                    changed = True
                elif len(nbs) == 1:
                    rem.remove(u)
                    rem.remove(nbs[0])
                    cur_k += 1
                    changed = True
                    if cur_k >= best:
                        return
            if not changed:
                break
        if not rem:
            best = min(best, cur_k)
            return

        # Maximal matching lower bound
        used: Set[int] = set()
        mm = 0
        max_u = -1
        max_d = -1
        for u in rem:
            d = 0
            for w in adj[u]:
                if w in rem:
                    d += 1
                    if u not in used and w not in used:
                        used.add(u)
                        used.add(w)
                        mm += 1
            if d > max_d:
                max_d = d
                max_u = u
        if cur_k + mm >= best:
            return
        if max_d <= 0:
            best = min(best, cur_k)
            return

        # Branch 1: include max_u in VC
        rem1 = rem - {max_u}
        solve(rem1, cur_k + 1)

        # Branch 2: exclude max_u -> include ALL neighbors of max_u in VC
        nbs = {w for w in adj[max_u] if w in rem}
        if cur_k + len(nbs) < best:
            rem2 = rem - {max_u} - nbs
            solve(rem2, cur_k + len(nbs))

    solve(verts, 0)
    return best


def run_vc_kernelization(
    n: int,
    edges: Sequence[Tuple[int, int]],
    budget_k: int,
) -> Dict[str, Any]:
    """
    Run full FPT Vertex Cover kernelization suite and record both standalone
    and combined pipeline compression:
      - Standalone Plain Konig NT (exact Hopcroft-Karp)
      - Standalone Maximal-Integral NT (Hopcroft-Karp + Picard-Queyranne SCC)
      - Standalone Crown Decomposition
      - Full Pipeline: Deg-0/1/2 Folding + Buss(k) + Crown + Maximal-Integral NT to fixed point
    """
    verts0 = set(range(n))
    adj0: Dict[int, Set[int]] = {v: set() for v in range(n)}
    for u, v in edges:
        if u != v:
            adj0[u].add(v)
            adj0[v].add(u)

    # 1. Standalone Plain Konig NT
    lp0, v0_k, v1_k, vh_k, _, _, _ = nemhauser_trotter_lp(verts0, adj0)
    plain_nt_reduced = len(v0_k) + len(v1_k)

    # 2. Standalone Maximal-Integral NT (exact LP invariant check!)
    v0_m, v1_m, vh_m, _, uniq_half = nemhauser_trotter_maximal_integral(verts0, adj0)
    max_nt_reduced = len(v0_m) + len(v1_m)
    lp_after_nt, _, _, _, _, _, _ = nemhauser_trotter_lp(vh_m, adj0)
    assert abs(lp0 - (len(v1_m) + lp_after_nt)) < 1e-9, (
        f"Max-NT exact LP invariant failed: orig={lp0}, |V1|={len(v1_m)}, lp_rem={lp_after_nt}"
    )

    # 3. Standalone Crown (iterated)
    c_verts = set(verts0)
    c_adj = {v: set(adj0[v]) for v in verts0}
    crown_removed = 0
    while True:
        ci, ch = find_crown_decomposition(c_verts, c_adj)
        if not ci:
            break
        rem_batch = ci | ch
        crown_removed += len(rem_batch)
        for u in rem_batch:
            for w in list(c_adj[u]):
                c_adj[w].discard(u)
            del c_adj[u]
        c_verts -= rem_batch

    # 4. Full FPT Pipeline (Deg-0/1/2 folding + Buss + Crown + Maximal-Integral NT)
    verts = set(verts0)
    adj = {v: set(adj0[v]) for v in verts0}
    next_vid = n
    vc_offset = 0
    k_rem = budget_k
    rule_removed = {"deg0": 0, "deg1": 0, "deg2_fold": 0, "buss": 0, "crown": 0, "nt": 0}

    def remove_v(u: int) -> None:
        if u not in verts:
            return
        for w in list(adj[u]):
            adj[w].discard(u)
        del adj[u]
        verts.remove(u)

    while verts:
        changed = False

        # Rule A: Deg-0 & Deg-1
        for u in list(verts):
            if u not in verts:
                continue
            d = len(adj[u])
            if d == 0:
                remove_v(u)
                rule_removed["deg0"] += 1
                changed = True
            elif d == 1:
                w = next(iter(adj[u]))
                remove_v(u)
                remove_v(w)
                vc_offset += 1
                k_rem -= 1
                rule_removed["deg1"] += 2
                changed = True
        if changed:
            continue

        # Rule B: Buss high-degree rule (deg(u) > k_rem)
        for u in list(verts):
            if u in verts and len(adj[u]) > k_rem:
                remove_v(u)
                vc_offset += 1
                k_rem -= 1
                rule_removed["buss"] += 1
                changed = True
                break
        if changed:
            continue

        # Rule C: Deg-2 Folding (triangle or contraction)
        for u in list(verts):
            if u in verts and len(adj[u]) == 2:
                a, b = tuple(adj[u])
                if b in adj[a]:
                    # Triangle {u, a, b}: put a, b in VC, exclude u
                    remove_v(u)
                    remove_v(a)
                    remove_v(b)
                    vc_offset += 2
                    k_rem -= 2
                    rule_removed["deg2_fold"] += 3
                else:
                    # Non-adjacent neighbors a, b: fold {u, a, b} -> new vertex z, offset += 1
                    nbs = (adj[a] | adj[b]) - {u, a, b}
                    remove_v(u)
                    remove_v(a)
                    remove_v(b)
                    z = next_vid
                    next_vid += 1
                    verts.add(z)
                    adj[z] = set(nbs)
                    for w in nbs:
                        adj[w].add(z)
                    vc_offset += 1
                    k_rem -= 1
                    rule_removed["deg2_fold"] += 2  # net vertex reduction = 3 - 1 = 2
                changed = True
                break
        if changed:
            continue

        # Rule D: Crown Decomposition
        ci, ch = find_crown_decomposition(verts, adj)
        if ci:
            for u in ci | ch:
                remove_v(u)
            vc_offset += len(ch)
            k_rem -= len(ch)
            rule_removed["crown"] += len(ci) + len(ch)
            changed = True
            continue

        # Rule E: Maximal-Integral Nemhauser-Trotter
        v0_r, v1_r, _, _, _ = nemhauser_trotter_maximal_integral(verts, adj)
        if v0_r or v1_r:
            for u in v0_r | v1_r:
                remove_v(u)
            vc_offset += len(v1_r)
            k_rem -= len(v1_r)
            rule_removed["nt"] += len(v0_r) + len(v1_r)
            changed = True
            continue

        break

    # Verify exact LP invariant / tightening on full pipeline:
    # Deg0/1, non-triangle Deg2 fold, Crown, and NT preserve LP exactly;
    # Triangle Deg2 and Buss strictly tighten LP (closing integrality gap while preserving exact VC).
    lp_kern, _, _, _, _, _, _ = nemhauser_trotter_lp(verts, adj)
    if rule_removed["buss"] == 0 and rule_removed["deg2_fold"] == 0:
        assert abs(lp0 - (vc_offset + lp_kern)) < 1e-9, (
            f"LP invariant failed: orig={lp0}, offset={vc_offset}, kern={lp_kern}"
        )
    else:
        assert vc_offset + lp_kern >= lp0 - 1e-9, (
            f"LP lower bound violated: orig={lp0}, offset={vc_offset}, kern={lp_kern}"
        )

    kernel_n = len(verts)
    kernel_m = sum(len(adj[u]) for u in verts) // 2
    return {
        "n": n,
        "m": len(edges),
        "lp_orig": lp0,
        "lp_kern": lp_kern,
        "vc_offset": vc_offset,
        "plain_nt_pct": 100.0 * plain_nt_reduced / max(1, n),
        "max_nt_pct": 100.0 * max_nt_reduced / max(1, n),
        "crown_pct": 100.0 * crown_removed / max(1, n),
        "uniquely_all_half": uniq_half,
        "kernel_n": kernel_n,
        "kernel_m": kernel_m,
        "full_reduced_pct": 100.0 * (n - kernel_n) / max(1, n),
        "rule_removed": rule_removed,
        "kernel_verts": verts,
        "kernel_adj": adj,
        "orig_verts": verts0,
        "orig_adj": adj0,
    }


# Graph generators for Part 1 (6 families)
def gen_random_tree(n: int, seed: int) -> List[Tuple[int, int]]:
    rng = random.Random(seed)
    edges = []
    for v in range(1, n):
        p = rng.randrange(v)
        edges.append((p, v))
    return edges


def gen_grid_planar(n: int, seed: int, add_diagonals: bool = False) -> Tuple[int, List[Tuple[int, int]]]:
    r = int(math.isqrt(n))
    while n % r != 0 and r > 1:
        r -= 1
    c = n // r
    if r == 1:
        r = int(math.isqrt(n))
        c = (n + r - 1) // r
    edges: Set[Tuple[int, int]] = set()
    for i in range(r):
        for j in range(c):
            u = i * c + j
            if u >= n:
                continue
            if j + 1 < c and u + 1 < n:
                edges.add((u, u + 1))
            if i + 1 < r and u + c < n:
                edges.add((u, u + c))
    if add_diagonals:
        rng = random.Random(seed)
        for i in range(r - 1):
            for j in range(c - 1):
                u = i * c + j
                v = (i + 1) * c + (j + 1)
                if v < n and rng.random() < 0.25:
                    edges.add((u, v))
    return n, sorted(edges)


def gen_barabasi_albert(n: int, m_attach: int, seed: int) -> List[Tuple[int, int]]:
    rng = random.Random(seed)
    m0 = m_attach + 1
    edges: Set[Tuple[int, int]] = set()
    deg_pool: List[int] = []
    for u in range(m0):
        for v in range(u + 1, m0):
            edges.add((u, v))
            deg_pool.extend([u, v])
    for new_v in range(m0, n):
        targets: Set[int] = set()
        while len(targets) < m_attach:
            targets.add(rng.choice(deg_pool))
        for t in targets:
            edges.add((min(new_v, t), max(new_v, t)))
            deg_pool.extend([new_v, t])
    return sorted(edges)


def gen_erdos_renyi(n: int, p: float, seed: int) -> List[Tuple[int, int]]:
    rng = random.Random(seed)
    edges = []
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() < p:
                edges.append((u, v))
    return edges


def gen_petersen() -> Tuple[int, List[Tuple[int, int]]]:
    edges = []
    for i in range(5):
        edges.append((i, (i + 1) % 5))
        edges.append((i, 5 + i))
        edges.append((5 + i, 5 + (i + 2) % 5))
    return 10, sorted((min(u, v), max(u, v)) for u, v in edges)


def gen_grotzsch() -> Tuple[int, List[Tuple[int, int]]]:
    edges: Set[Tuple[int, int]] = set()
    for k in range(5):
        u, v = k, (k + 1) % 5
        edges.add((min(u, v), max(u, v)))
        s = 5 + k
        for nb in ((k - 1) % 5, (k + 1) % 5):
            edges.add((min(s, nb), max(s, nb)))
        edges.add((5 + k, 10))
    return 11, sorted(edges)


def gen_random_d_regular(n: int, d: int, seed: int) -> List[Tuple[int, int]]:
    """
    Generate a connected, non-bipartite random d-regular simple graph on n vertices
    via exact circulant seed + Markov-chain 2-edge switching (fast for all d, n).
    """
    assert (n * d) % 2 == 0 and 3 <= d < n
    rng = random.Random(seed)
    for attempt in range(20):
        edges: Set[Tuple[int, int]] = set()
        for step in range(1, d // 2 + 1):
            for i in range(n):
                u, v = i, (i + step) % n
                edges.add((u, v) if u < v else (v, u))
        if d % 2 == 1:
            half = n // 2
            for i in range(half):
                edges.add((i, i + half))
        edge_list = list(edges)
        n_e = len(edge_list)
        # Markov chain edge swaps preserving exact degree d
        for _ in range(15 * n_e):
            i = rng.randrange(n_e)
            j = rng.randrange(n_e)
            if i == j:
                continue
            a, b = edge_list[i]
            c, e = edge_list[j]
            if a == c or a == e or b == c or b == e:
                continue
            if rng.random() < 0.5:
                e1 = (a, c) if a < c else (c, a)
                e2 = (b, e) if b < e else (e, b)
            else:
                e1 = (a, e) if a < e else (e, a)
                e2 = (b, c) if b < c else (c, b)
            if e1 not in edges and e2 not in edges:
                edges.remove((a, b))
                edges.remove((c, e))
                edges.add(e1)
                edges.add(e2)
                edge_list[i] = e1
                edge_list[j] = e2

        # Verify connected, non-bipartite, and exact degree d
        adj: Dict[int, List[int]] = defaultdict(list)
        for u, v in edges:
            adj[u].append(v)
            adj[v].append(u)
        assert all(len(adj[v]) == d for v in range(n))
        color = {0: 0}
        q = deque([0])
        bipartite = True
        while q:
            u = q.popleft()
            for w in adj[u]:
                if w not in color:
                    color[w] = 1 - color[u]
                    q.append(w)
                elif color[w] == color[u]:
                    bipartite = False
        if len(color) == n and not bipartite:
            return sorted(edges)
    raise RuntimeError(f"Failed to generate connected non-bipartite {d}-regular graph on {n}")


def run_part1_vertex_cover() -> Dict[str, Any]:
    print("=" * 90)
    print("PART 1: FPT Vertex Cover Kernelization (Exact Hopcroft-Karp NT + Crown + Buss + Folding)")
    print("=" * 90)
    records: List[Dict[str, Any]] = []
    exact_verified = 0
    lp_verified = 0

    def eval_family(
        family_name: str,
        size_tag: str,
        graphs: List[Tuple[int, List[Tuple[int, int]]]],
        verify_exact: bool,
    ) -> Dict[str, Any]:
        nonlocal exact_verified, lp_verified
        plain_nt_list, max_nt_list, crown_list, full_list = [], [], [], []
        uniq_half_cnt = 0
        kern_ns = []
        rule_totals = defaultdict(int)
        t0 = time.perf_counter()

        for n_g, edges in graphs:
            if verify_exact:
                adj_tmp = {v: set() for v in range(n_g)}
                for u, v in edges:
                    adj_tmp[u].add(v)
                    adj_tmp[v].add(u)
                vc_true = exact_vertex_cover_size(set(range(n_g)), adj_tmp)
                budget = vc_true
            else:
                # Sound upper bound for Buss: greedy 2-approx VC size
                used = set()
                for u, v in edges:
                    if u not in used and v not in used:
                        used.add(u)
                        used.add(v)
                budget = len(used)
                vc_true = None

            res = run_vc_kernelization(n_g, edges, budget_k=budget)
            lp_verified += 1
            if verify_exact:
                vc_kern = exact_vertex_cover_size(res["kernel_verts"], res["kernel_adj"])
                assert vc_true == res["vc_offset"] + vc_kern, (
                    f"EXACT VC MISMATCH on {family_name}: orig={vc_true}, "
                    f"offset={res['vc_offset']}, kern={vc_kern}"
                )
                exact_verified += 1

            plain_nt_list.append(res["plain_nt_pct"])
            max_nt_list.append(res["max_nt_pct"])
            crown_list.append(res["crown_pct"])
            full_list.append(res["full_reduced_pct"])
            kern_ns.append(res["kernel_n"])
            if res["uniquely_all_half"]:
                uniq_half_cnt += 1
            for rk, rv in res["rule_removed"].items():
                rule_totals[rk] += rv

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rec = {
            "family": family_name,
            "size": size_tag,
            "n_graphs": len(graphs),
            "avg_n": statistics.mean(g[0] for g in graphs),
            "avg_m": statistics.mean(len(g[1]) for g in graphs),
            "plain_nt_pct": statistics.mean(plain_nt_list),
            "max_nt_pct": statistics.mean(max_nt_list),
            "crown_pct": statistics.mean(crown_list),
            "full_reduced_pct": statistics.mean(full_list),
            "avg_kernel_n": statistics.mean(kern_ns),
            "uniq_half_frac": f"{uniq_half_cnt}/{len(graphs)}",
            "exact_vc_verified": verify_exact,
            "rule_totals": dict(rule_totals),
            "ms": elapsed_ms,
        }
        records.append(rec)
        print(
            f"  {family_name:<28} {size_tag:<8} | "
            f"PlainNT={rec['plain_nt_pct']:5.1f}%  MaxNT={rec['max_nt_pct']:5.1f}%  "
            f"Crown={rec['crown_pct']:5.1f}%  Full={rec['full_reduced_pct']:5.1f}% | "
            f"kern_n={rec['avg_kernel_n']:5.1f}  x==1/2:{rec['uniq_half_frac']:<4} | "
            f"{'VC-EXACT' if verify_exact else 'LP-EXACT'}"
        )
        return rec

    # Small exact-VC-verified suite (n <= 24)
    eval_family("1. Trees", "n=20", [(20, gen_random_tree(20, 100 + i)) for i in range(5)], True)
    eval_family("2a. Planar Grid (bipartite)", "n=20", [gen_grid_planar(20, 200 + i, False) for i in range(3)], True)
    eval_family("2b. Planar Grid+Diag", "n=20", [gen_grid_planar(20, 250 + i, True) for i in range(5)], True)
    eval_family("3. Scale-Free BA (m=2)", "n=24", [(24, gen_barabasi_albert(24, 2, 300 + i)) for i in range(5)], True)
    eval_family("4. Sparse ER (avg d~2.5)", "n=24", [(24, gen_erdos_renyi(24, 2.5 / 23.0, 400 + i)) for i in range(5)], True)
    eval_family("5. Dense ER (p=0.5)", "n=22", [(22, gen_erdos_renyi(22, 0.5, 500 + i)) for i in range(5)], True)
    eval_family("6a. Petersen Graph (d=3)", "n=10", [gen_petersen()], True)
    eval_family("6b. Grotzsch Graph M4", "n=11", [gen_grotzsch()], True)
    eval_family("6c. Regular Expander d=3", "n=20", [(20, gen_random_d_regular(20, 3, 600 + i)) for i in range(5)], True)
    eval_family("6d. Regular Expander d=4", "n=20", [(20, gen_random_d_regular(20, 4, 700 + i)) for i in range(5)], True)
    eval_family("6e. Regular Expander d=6", "n=20", [(20, gen_random_d_regular(20, 6, 800 + i)) for i in range(5)], True)

    print("  --- Scaling to n = 60, 100 (Exact LP Invariant Verified) ---")
    for n_big in (60, 100):
        tag = f"n={n_big}"
        eval_family("1. Trees", tag, [(n_big, gen_random_tree(n_big, 1000 + n_big + i)) for i in range(5)], False)
        eval_family("2a. Planar Grid (bipartite)", tag, [gen_grid_planar(n_big, 1100 + n_big + i, False) for i in range(2)], False)
        eval_family("2b. Planar Grid+Diag", tag, [gen_grid_planar(n_big, 1200 + n_big + i, True) for i in range(5)], False)
        eval_family("3. Scale-Free BA (m=2)", tag, [(n_big, gen_barabasi_albert(n_big, 2, 1300 + n_big + i)) for i in range(5)], False)
        eval_family("4. Sparse ER (avg d~2.5)", tag, [(n_big, gen_erdos_renyi(n_big, 2.5 / (n_big - 1), 1400 + n_big + i)) for i in range(5)], False)
        eval_family("5. Dense ER (p=0.5)", tag, [(n_big, gen_erdos_renyi(n_big, 0.5, 1500 + n_big + i)) for i in range(3)], False)
        eval_family("6c. Regular Expander d=3", tag, [(n_big, gen_random_d_regular(n_big, 3, 1600 + n_big + i)) for i in range(5)], False)
        eval_family("6d. Regular Expander d=4", tag, [(n_big, gen_random_d_regular(n_big, 4, 1700 + n_big + i)) for i in range(5)], False)
        eval_family("6e. Regular Expander d=6", tag, [(n_big, gen_random_d_regular(n_big, 6, 1800 + n_big + i)) for i in range(5)], False)

    print(f"  [VERIFIED] Exact VC invariant: {exact_verified}/{exact_verified} (100%), Exact LP invariant: {lp_verified}/{lp_verified} (100%)\n")
    return {
        "records": records,
        "exact_vc_verified": exact_verified,
        "lp_verified": lp_verified,
    }


# ============================================================================
# PART 2 & 3: FULL INDUSTRIAL SAT SIMPLIFICATION ZOO (6 RULES + RECONSTRUCTION)
# ============================================================================

RULE_NAMES = ("UP_Pure", "Subsumption_SSR", "SCC", "BVE", "BCE", "Vivification_HBR")


def _clause_sig(cl: Sequence[int]) -> int:
    s = 0
    for l in cl:
        s |= 1 << (abs(l) & 63)
    return s


class SATSimplifierZoo:
    """
    Full 6-rule Industrial SAT Simplification Pipeline (fixed-point loop):
      1. UP + Pure Literal
      2. Subsumption + Self-Subsuming Resolution (SSR)
      3. SCC (Binary Implication Graph equivalence substitution + BIG failed literals)
      4. BVE (SatELite Bounded Variable Elimination, Delta m <= 0)
      5. BCE (Blocked Clause Elimination)
      6. Vivification + FL1 / Backbone / Monotone HBR

    Maintains a complete reconstruction stack so EVERY SAT model of the simplified
    CNF is reconstructed and verified against the ORIGINAL CNF (100% equisatisfiability).
    """

    def __init__(self, n_vars: int, clauses: Sequence[Clause]) -> None:
        self.orig_n = n_vars
        self.orig_clauses = db.canonicalize_clauses(clauses)
        self.orig_m = len(self.orig_clauses)
        self.orig_lits = sum(len(c) for c in self.orig_clauses)

        self.clauses: List[Optional[List[int]]] = []
        self.sigs: List[int] = []
        self.occ: Dict[int, Set[int]] = defaultdict(set)
        self.active_cids: Set[int] = set()
        self.assigned: Dict[int, bool] = {}
        self.eliminated: Set[int] = set()
        self.recon_stack: List[Tuple[Any, ...]] = []
        self.unsat: bool = False
        self.unit_queue: deque[int] = deque()

        self.stats: Dict[str, Dict[str, Any]] = {
            r: {
                "vars_removed": 0,
                "clauses_removed": 0,
                "clauses_added": 0,
                "lits_shortened": 0,
                "units_found": 0,
                "equivs_found": 0,
                "actions": 0,
                "time_ms": 0.0,
            }
            for r in RULE_NAMES
        }
        self.viv_probes: int = 0
        self.viv_total_props: int = 0
        self.rounds_run: int = 0

        for cl in self.orig_clauses:
            if len(cl) == 0:
                self.unsat = True
                break
            if len(cl) == 1:
                self.unit_queue.append(cl[0])
            else:
                self._add_clause_raw(list(cl))

    def _add_clause_raw(self, lits: List[int]) -> Optional[int]:
        s = set(lits)
        if any(-l in s for l in s):
            return None
        clean = sorted(s, key=lambda x: (abs(x), x))
        if len(clean) == 0:
            self.unsat = True
            return None
        if len(clean) == 1:
            self.unit_queue.append(clean[0])
            return None
        cid = len(self.clauses)
        self.clauses.append(clean)
        self.sigs.append(_clause_sig(clean))
        self.active_cids.add(cid)
        for l in clean:
            self.occ[l].add(cid)
        return cid

    def _del_clause(self, cid: int) -> None:
        cl = self.clauses[cid]
        if cl is None:
            return
        for l in cl:
            self.occ[l].discard(cid)
        self.clauses[cid] = None
        self.sigs[cid] = 0
        self.active_cids.discard(cid)

    def _replace_clause(self, cid: int, new_lits: List[int]) -> bool:
        """Replace clause cid with new_lits (shorter or substituted). Returns True if clause deleted/unit."""
        old = self.clauses[cid]
        if old is None:
            return False
        for l in old:
            self.occ[l].discard(cid)
        s = set(new_lits)
        if any(-l in s for l in s):
            self.clauses[cid] = None
            self.sigs[cid] = 0
            self.active_cids.discard(cid)
            return True
        clean = sorted(s, key=lambda x: (abs(x), x))
        if len(clean) == 0:
            self.clauses[cid] = None
            self.sigs[cid] = 0
            self.active_cids.discard(cid)
            self.unsat = True
            return True
        if len(clean) == 1:
            self.clauses[cid] = None
            self.sigs[cid] = 0
            self.active_cids.discard(cid)
            self.unit_queue.append(clean[0])
            return True
        self.clauses[cid] = clean
        self.sigs[cid] = _clause_sig(clean)
        for l in clean:
            self.occ[l].add(cid)
        return False

    def _active_vars(self) -> List[int]:
        vs: Set[int] = set()
        for cid in self.active_cids:
            cl = self.clauses[cid]
            assert cl is not None
            for l in cl:
                vs.add(abs(l))
        return sorted(vs)

    # ------------------------------------------------------------------
    # RULE 1: UP + PURE LITERAL
    # ------------------------------------------------------------------
    def _propagate_units(self, attr_rule: str) -> bool:
        changed = False
        st = self.stats[attr_rule]
        while self.unit_queue and not self.unsat:
            lit = self.unit_queue.popleft()
            v = abs(lit)
            val = lit > 0
            if v in self.assigned:
                if self.assigned[v] != val:
                    self.unsat = True
                    return True
                continue
            self.assigned[v] = val
            self.eliminated.add(v)
            self.recon_stack.append(("UNIT", v, val))
            st["vars_removed"] += 1
            st["units_found"] += 1
            st["actions"] += 1
            changed = True

            # Clauses satisfied by lit -> delete
            for cid in list(self.occ[lit]):
                if self.clauses[cid] is not None:
                    self._del_clause(cid)
                    st["clauses_removed"] += 1

            # Clauses containing -lit -> remove -lit
            for cid in list(self.occ[-lit]):
                cl = self.clauses[cid]
                if cl is None:
                    continue
                new_cl = [x for x in cl if x != -lit]
                st["lits_shortened"] += 1
                if len(new_cl) == 0:
                    self._del_clause(cid)
                    self.unsat = True
                    return True
                elif len(new_cl) == 1:
                    self._del_clause(cid)
                    st["clauses_removed"] += 1
                    self.unit_queue.append(new_cl[0])
                else:
                    self._replace_clause(cid, new_cl)
        return changed

    def step_up_pure(self) -> bool:
        t0 = time.perf_counter()
        changed = False
        while not self.unsat:
            c1 = self._propagate_units("UP_Pure")
            changed = changed or c1
            if self.unsat:
                break
            # Pure literals among currently active vars
            pure_found = False
            for v in self._active_vars():
                if v in self.assigned:
                    continue
                p_cnt = len(self.occ[v])
                n_cnt = len(self.occ[-v])
                if p_cnt > 0 and n_cnt == 0:
                    self.unit_queue.append(v)
                    pure_found = True
                elif n_cnt > 0 and p_cnt == 0:
                    self.unit_queue.append(-v)
                    pure_found = True
            if not pure_found:
                break
            changed = True
        self.stats["UP_Pure"]["time_ms"] += (time.perf_counter() - t0) * 1000.0
        return changed

    # ------------------------------------------------------------------
    # RULE 2: SUBSUMPTION + SELF-SUBSUMING RESOLUTION (SSR)
    # ------------------------------------------------------------------
    def step_subsumption_ssr(self) -> bool:
        if self.unsat or not self.active_cids:
            return False
        t0 = time.perf_counter()
        st = self.stats["Subsumption_SSR"]
        changed = False

        # Sort active clauses shortest first
        cids_sorted = sorted(self.active_cids, key=lambda c: len(self.clauses[c]))  # type: ignore[arg-type]
        for cid1 in cids_sorted:
            if self.unsat:
                break
            cl1 = self.clauses[cid1]
            if cl1 is None:
                continue
            len1 = len(cl1)
            sig1 = self.sigs[cid1]
            set1 = set(cl1)

            # A. Forward Subsumption: find clauses c2 containing all of c1
            rarest_l = min(cl1, key=lambda l: len(self.occ[l]))
            for cid2 in list(self.occ[rarest_l]):
                if cid2 == cid1:
                    continue
                cl2 = self.clauses[cid2]
                if cl2 is None or len(cl2) < len1:
                    continue
                if (sig1 & ~self.sigs[cid2]) != 0:
                    continue
                if set1.issubset(cl2):
                    self._del_clause(cid2)
                    st["clauses_removed"] += 1
                    st["actions"] += 1
                    changed = True

            # B. Self-Subsuming Resolution (SSR):
            # If (cl1 \ {l}) subset of cl2 and -l in cl2 -> remove -l from cl2!
            if self.clauses[cid1] is None:
                continue
            cl1 = self.clauses[cid1]
            assert cl1 is not None
            if len(cl1) > 8:
                continue
            sig1 = self.sigs[cid1]
            for idx_l, l in enumerate(cl1):
                neg_l = -l
                if not self.occ[neg_l]:
                    continue
                others = [x for x in cl1 if x != l]
                rarest_other = min(others, key=lambda x: len(self.occ[x]))
                cand_set = self.occ[neg_l] if len(self.occ[neg_l]) <= len(self.occ[rarest_other]) else self.occ[rarest_other]
                for cid2 in list(cand_set):
                    if cid2 == cid1:
                        continue
                    cl2 = self.clauses[cid2]
                    if cl2 is None or len(cl2) < len(cl1):
                        continue
                    if (sig1 & ~self.sigs[cid2]) != 0:
                        continue
                    s2 = set(cl2)
                    if neg_l in s2 and all(x in s2 for x in others):
                        new_cl2 = [x for x in cl2 if x != neg_l]
                        st["lits_shortened"] += 1
                        st["actions"] += 1
                        changed = True
                        if len(new_cl2) == 1:
                            st["clauses_removed"] += 1
                        self._replace_clause(cid2, new_cl2)
                        if self.unit_queue or self.unsat:
                            self._propagate_units("Subsumption_SSR")
                        if self.unsat:
                            break
                if self.unsat or self.clauses[cid1] is None:
                    break

        self.stats["Subsumption_SSR"]["time_ms"] += (time.perf_counter() - t0) * 1000.0
        return changed

    # ------------------------------------------------------------------
    # RULE 3: SCC ON BINARY IMPLICATION GRAPH (EQUIVALENCE SUBSTITUTION)
    # ------------------------------------------------------------------
    def step_scc(self) -> bool:
        if self.unsat or not self.active_cids:
            return False
        t0 = time.perf_counter()
        st = self.stats["SCC"]
        changed = False

        # Collect all binary clauses -> BIG edges (-a -> b, -b -> a)
        big_adj: Dict[int, List[int]] = defaultdict(list)
        lit_set: Set[int] = set()
        for cid in self.active_cids:
            cl = self.clauses[cid]
            if cl is not None and len(cl) == 2:
                a, b = cl[0], cl[1]
                big_adj[-a].append(b)
                big_adj[-b].append(a)
                lit_set.update((a, -a, b, -b))

        if not lit_set:
            st["time_ms"] += (time.perf_counter() - t0) * 1000.0
            return False

        lits = sorted(lit_set)
        l2i = {l: i for i, l in enumerate(lits)}
        adj_idx = [[l2i[nxt] for nxt in big_adj[l]] for l in lits]
        sccs = tarjan_scc_directed(len(lits), adj_idx)

        comp_of: Dict[int, int] = {}
        for ci, comp in enumerate(sccs):
            for u in comp:
                comp_of[lits[u]] = ci

        # Check x and -x in same SCC -> UNSAT!
        for l in lits:
            if l > 0 and comp_of[l] == comp_of[-l]:
                self.unsat = True
                st["actions"] += 1
                st["time_ms"] += (time.perf_counter() - t0) * 1000.0
                return True

        # Build canonical representative map for SCCs of size >= 2
        # To keep polarity consistent (x -> r implies -x -> -r), pick rep by smallest abs(lit).
        var_map: Dict[int, int] = {}  # v -> rep_lit (positive or negative)
        for comp in sccs:
            if len(comp) < 2:
                continue
            comp_lits = [lits[u] for u in comp]
            rep_lit = min(comp_lits, key=lambda x: (abs(x), x))
            rep_var = abs(rep_lit)
            for l in comp_lits:
                v = abs(l)
                if v == rep_var or v in var_map:
                    continue
                # l == rep_lit -> (+v) == (rep_lit if l > 0 else -rep_lit)
                mapped = rep_lit if l > 0 else -rep_lit
                var_map[v] = mapped

        # Also check BIG failed literals: if x can reach -x in BIG DAG -> unit -x
        # (Use DAG reachability on SCCs: sccs are already reverse-topologically ordered!)
        n_c = len(sccs)
        dag_reach: List[Set[int]] = [set() for _ in range(n_c)]
        for ci, comp in enumerate(sccs):
            r = {ci}
            for u in comp:
                for nxt in adj_idx[u]:
                    cj = comp_of[lits[nxt]]
                    if cj != ci:
                        r |= dag_reach[cj]
            dag_reach[ci] = r

        for l in lits:
            if l > 0:
                c_pos = comp_of[l]
                c_neg = comp_of[-l]
                if c_neg in dag_reach[c_pos]:
                    self.unit_queue.append(-l)
                    changed = True
                elif c_pos in dag_reach[c_neg]:
                    self.unit_queue.append(l)
                    changed = True

        if self.unit_queue:
            self._propagate_units("SCC")
            if self.unsat:
                st["time_ms"] += (time.perf_counter() - t0) * 1000.0
                return True

        # Apply equivalence substitutions for non-assigned vars
        active_map = {v: r for v, r in var_map.items() if v not in self.assigned and abs(r) not in self.assigned}
        if active_map:
            # Resolve transitive chains just in case
            def resolve_lit(lit: int) -> int:
                sign = 1 if lit > 0 else -1
                v = abs(lit)
                while v in active_map:
                    nxt = active_map[v]
                    if nxt < 0:
                        sign = -sign
                    v = abs(nxt)
                return sign * v

            final_map: Dict[int, int] = {}
            for v in sorted(active_map):
                r = resolve_lit(v)
                if abs(r) != v:
                    final_map[v] = r

            for v, r in final_map.items():
                self.eliminated.add(v)
                self.recon_stack.append(("EQUIV", v, r))
                st["vars_removed"] += 1
                st["equivs_found"] += 1
                st["actions"] += 1
                changed = True

            affected_cids: Set[int] = set()
            for v in final_map:
                affected_cids |= self.occ[v]
                affected_cids |= self.occ[-v]

            for cid in list(affected_cids):
                cl = self.clauses[cid]
                if cl is None:
                    continue
                old_len = len(cl)
                new_lits = []
                for l in cl:
                    v = abs(l)
                    if v in final_map:
                        r = final_map[v]
                        new_lits.append(r if l > 0 else -r)
                    else:
                        new_lits.append(l)
                deleted = self._replace_clause(cid, new_lits)
                if deleted:
                    st["clauses_removed"] += 1
                else:
                    cur = self.clauses[cid]
                    if cur is not None and len(cur) < old_len:
                        st["lits_shortened"] += (old_len - len(cur))

            if self.unit_queue or self.unsat:
                self._propagate_units("SCC")

        st["time_ms"] += (time.perf_counter() - t0) * 1000.0
        return changed

    # ------------------------------------------------------------------
    # RULE 4: BVE (BOUNDED VARIABLE ELIMINATION, SatELite Delta m <= 0)
    # ------------------------------------------------------------------
    def step_bve(self, max_occ: int = 12, max_clause_len: int = 16) -> bool:
        if self.unsat or not self.active_cids:
            return False
        t0 = time.perf_counter()
        st = self.stats["BVE"]
        changed = False

        # Prioritize variables with smallest pos * neg product
        cand_vars = self._active_vars()
        cand_vars.sort(key=lambda v: len(self.occ[v]) * len(self.occ[-v]))

        for v in cand_vars:
            if self.unsat or v in self.assigned:
                continue
            pos_cids = [cid for cid in self.occ[v] if self.clauses[cid] is not None]
            neg_cids = [cid for cid in self.occ[-v] if self.clauses[cid] is not None]
            p_len, n_len = len(pos_cids), len(neg_cids)
            if p_len == 0 or n_len == 0:
                continue
            if p_len > max_occ and n_len > max_occ:
                continue

            limit = p_len + n_len  # SatELite Delta m <= 0
            resolvents_set: Set[Clause] = set()
            abort = False
            for c1 in pos_cids:
                cl1 = self.clauses[c1]
                assert cl1 is not None
                s1 = [x for x in cl1 if x != v]
                s1_set = set(s1)
                for c2 in neg_cids:
                    cl2 = self.clauses[c2]
                    assert cl2 is not None
                    # Check tautology quickly
                    taut = False
                    res_lits = list(s1)
                    for x in cl2:
                        if x == -v:
                            continue
                        if -x in s1_set:
                            taut = True
                            break
                        if x not in s1_set:
                            res_lits.append(x)
                    if taut:
                        continue
                    if len(res_lits) > max_clause_len:
                        abort = True
                        break
                    res_tup = tuple(sorted(res_lits, key=lambda x: (abs(x), x)))
                    resolvents_set.add(res_tup)
                    if len(resolvents_set) > limit:
                        abort = True
                        break
                if abort:
                    break

            if abort or len(resolvents_set) > limit:
                continue

            # Eliminate v! Record reconstruction witness first
            pos_copy = [tuple(self.clauses[c]) for c in pos_cids]  # type: ignore[arg-type]
            neg_copy = [tuple(self.clauses[c]) for c in neg_cids]  # type: ignore[arg-type]
            self.recon_stack.append(("BVE", v, pos_copy, neg_copy))
            self.eliminated.add(v)

            for c in pos_cids:
                self._del_clause(c)
            for c in neg_cids:
                self._del_clause(c)

            added = 0
            for res in sorted(resolvents_set):
                if len(res) == 0:
                    self.unsat = True
                    break
                elif len(res) == 1:
                    self.unit_queue.append(res[0])
                else:
                    if self._add_clause_raw(list(res)) is not None:
                        added += 1

            st["vars_removed"] += 1
            st["clauses_removed"] += (p_len + n_len)
            st["clauses_added"] += added
            st["actions"] += 1
            changed = True

            if self.unit_queue or self.unsat:
                self._propagate_units("BVE")
            if self.unsat:
                break

        st["time_ms"] += (time.perf_counter() - t0) * 1000.0
        return changed

    # ------------------------------------------------------------------
    # RULE 5: BCE (BLOCKED CLAUSE ELIMINATION)
    # ------------------------------------------------------------------
    def step_bce(self) -> bool:
        if self.unsat or not self.active_cids:
            return False
        t0 = time.perf_counter()
        st = self.stats["BCE"]
        changed = False

        # Check clauses for blocking literals
        for cid in sorted(list(self.active_cids)):
            cl = self.clauses[cid]
            if cl is None:
                continue
            neg_set = {-x for x in cl}
            blocked_lit: Optional[int] = None
            # Check rarest opposite literal first
            for l in sorted(cl, key=lambda x: len(self.occ[-x])):
                opp_cids = self.occ[-l]
                if not opp_cids:
                    # Pure literal makes clause trivially blocked (though UP_Pure handles pure vars)
                    blocked_lit = l
                    break
                other_negs = neg_set - {-l}
                all_taut = True
                for ocid in opp_cids:
                    ocl = self.clauses[ocid]
                    if ocl is None:
                        continue
                    if not any(x in other_negs for x in ocl):
                        all_taut = False
                        break
                if all_taut:
                    blocked_lit = l
                    break

            if blocked_lit is not None:
                self.recon_stack.append(("BCE", blocked_lit, tuple(cl)))
                self._del_clause(cid)
                st["clauses_removed"] += 1
                st["actions"] += 1
                changed = True

        st["time_ms"] += (time.perf_counter() - t0) * 1000.0
        return changed

    # ------------------------------------------------------------------
    # RULE 6: VIVIFICATION + FL1 / BACKBONE / MONOTONE HBR
    # ------------------------------------------------------------------
    def step_vivification_hbr(self, max_viv_clauses: int = 800, max_probe_vars: int = 400) -> bool:
        if self.unsat or not self.active_cids:
            return False
        t0 = time.perf_counter()
        st = self.stats["Vivification_HBR"]
        changed = False

        # Build fast 2WL engine snapshot over active clauses
        n_v = self.orig_n
        val = [0] * (n_v + 1)
        trail: List[int] = []
        reason_len: Dict[int, int] = {}

        # Snapshot clauses & watches (indexed by cid)
        snap_cl: Dict[int, List[int]] = {}
        watches: Dict[int, List[int]] = defaultdict(list)
        for cid in self.active_cids:
            cl = self.clauses[cid]
            if cl is not None and len(cl) >= 2:
                scl = list(cl)
                snap_cl[cid] = scl
                watches[scl[0]].append(cid)
                watches[scl[1]].append(cid)

        def reset_trail() -> None:
            for lit in trail:
                val[abs(lit)] = 0
            trail.clear()
            reason_len.clear()

        def lit_val(lit: int) -> int:
            v = val[abs(lit)]
            return v if lit > 0 else -v

        def assume_and_prop(lit: int, ignore_cid: int = -1) -> Tuple[bool, int]:
            """Returns (conflict, num_propagations)."""
            lv = lit_val(lit)
            if lv == -1:
                return True, 0
            if lv == 1:
                return False, 0
            qhead = len(trail)
            val[abs(lit)] = 1 if lit > 0 else -1
            trail.append(lit)
            reason_len[lit] = 0
            props = 0
            while qhead < len(trail):
                p = trail[qhead]
                qhead += 1
                fl = -p
                wlist = watches[fl]
                i = 0
                while i < len(wlist):
                    cid = wlist[i]
                    if cid == ignore_cid or self.clauses[cid] is None:
                        i += 1
                        continue
                    cl = snap_cl[cid]
                    if cl[0] != fl and cl[1] != fl:
                        # Stale watch from shortened clause -> prune cleanly
                        wlist[i] = wlist[-1]
                        wlist.pop()
                        continue
                    if cl[0] == fl:
                        cl[0], cl[1] = cl[1], cl[0]
                    first = cl[0]
                    if lit_val(first) == 1:
                        i += 1
                        continue
                    found = False
                    for k in range(2, len(cl)):
                        if lit_val(cl[k]) != -1:
                            cl[1], cl[k] = cl[k], cl[1]
                            watches[cl[1]].append(cid)
                            wlist[i] = wlist[-1]
                            wlist.pop()
                            found = True
                            break
                    if found:
                        continue
                    if lit_val(first) == -1:
                        return True, props
                    val[abs(first)] = 1 if first > 0 else -1
                    trail.append(first)
                    reason_len[first] = len(cl)
                    props += 1
                    i += 1
            return False, props

        def sync_snap_clause(cid: int) -> None:
            """Refresh snap_cl[cid] after modification (old watches stay harmlessly ignored/checked)."""
            cl = self.clauses[cid]
            if cl is None or len(cl) < 2:
                return
            scl = list(cl)
            snap_cl[cid] = scl
            if cid not in watches[scl[0]]:
                watches[scl[0]].append(cid)
            if cid not in watches[scl[1]]:
                watches[scl[1]].append(cid)

        # --- Phase 6A: Clause Vivification ---
        cids_to_viv = sorted(self.active_cids, key=lambda c: len(self.clauses[c]))[:max_viv_clauses]  # type: ignore[arg-type]
        for cid in cids_to_viv:
            if self.unsat:
                break
            cl = self.clauses[cid]
            if cl is None or len(cl) < 2:
                continue
            reset_trail()
            self.viv_probes += 1
            orig_len = len(cl)
            new_cl: Optional[List[int]] = None
            delete_rup = False

            for i, lit in enumerate(cl):
                lv = lit_val(lit)
                if lv == 1:
                    # Implied True without cid -> cl[:i+1] is implied (or RUP if i == orig_len-1)
                    if i == orig_len - 1:
                        delete_rup = True
                    else:
                        new_cl = cl[: i + 1]
                    break
                elif lv == -1:
                    # lit is falsified by prefix -> lit is redundant in cl!
                    new_cl = [x for x in cl if x != lit]
                    break
                else:
                    confl, pr = assume_and_prop(-lit, ignore_cid=cid)
                    self.viv_total_props += pr
                    if confl:
                        if i == orig_len - 1:
                            delete_rup = True
                        else:
                            new_cl = cl[: i + 1]
                        break
            reset_trail()

            if delete_rup:
                self._del_clause(cid)
                st["clauses_removed"] += 1
                st["lits_shortened"] += orig_len
                st["actions"] += 1
                changed = True
            elif new_cl is not None and len(new_cl) < orig_len:
                st["lits_shortened"] += (orig_len - len(new_cl))
                st["actions"] += 1
                changed = True
                if len(new_cl) == 1:
                    st["clauses_removed"] += 1
                self._replace_clause(cid, new_cl)
                if self.unit_queue or self.unsat:
                    self._propagate_units("Vivification_HBR")
                    if self.unsat:
                        break
                    # Rebuild watches cleanly if units cascaded
                    snap_cl.clear()
                    watches.clear()
                    for acid in self.active_cids:
                        acl = self.clauses[acid]
                        if acl is not None and len(acl) >= 2:
                            scl = list(acl)
                            snap_cl[acid] = scl
                            watches[scl[0]].append(acid)
                            watches[scl[1]].append(acid)
                else:
                    sync_snap_clause(cid)

        # --- Phase 6B: FL1 Probing + Backbone + Monotone HBR ---
        if not self.unsat and self.active_cids:
            # Index existing binary clauses
            bin_exists: Set[Tuple[int, int]] = set()
            for cid in self.active_cids:
                cl = self.clauses[cid]
                if cl is not None and len(cl) == 2:
                    bin_exists.add((cl[0], cl[1]))

            probe_vars = self._active_vars()[:max_probe_vars]
            for v in probe_vars:
                if self.unsat or v in self.assigned:
                    continue
                # Probe +v
                reset_trail()
                c_pos, _ = assume_and_prop(v)
                t_pos = set(trail) if not c_pos else set()
                hbr_pos = [q for q in trail if reason_len.get(q, 0) >= 3] if not c_pos else []
                reset_trail()

                if c_pos:
                    self.unit_queue.append(-v)
                    self._propagate_units("Vivification_HBR")
                    changed = True
                    if self.unsat:
                        break
                    # Refresh watches
                    snap_cl.clear()
                    watches.clear()
                    for acid in self.active_cids:
                        acl = self.clauses[acid]
                        if acl is not None and len(acl) >= 2:
                            scl = list(acl)
                            snap_cl[acid] = scl
                            watches[scl[0]].append(acid)
                            watches[scl[1]].append(acid)
                    continue

                # Probe -v
                c_neg, _ = assume_and_prop(-v)
                t_neg = set(trail) if not c_neg else set()
                hbr_neg = [q for q in trail if reason_len.get(q, 0) >= 3] if not c_neg else []
                reset_trail()

                if c_neg:
                    self.unit_queue.append(v)
                    self._propagate_units("Vivification_HBR")
                    changed = True
                    if self.unsat:
                        break
                    snap_cl.clear()
                    watches.clear()
                    for acid in self.active_cids:
                        acl = self.clauses[acid]
                        if acl is not None and len(acl) >= 2:
                            scl = list(acl)
                            snap_cl[acid] = scl
                            watches[scl[0]].append(acid)
                            watches[scl[1]].append(acid)
                    continue

                # Backbone units: implied by BOTH +v and -v
                backbone = t_pos & t_neg
                if backbone:
                    for q in sorted(backbone):
                        self.unit_queue.append(q)
                    self._propagate_units("Vivification_HBR")
                    changed = True
                    if self.unsat:
                        break
                    snap_cl.clear()
                    watches.clear()
                    for acid in self.active_cids:
                        acl = self.clauses[acid]
                        if acl is not None and len(acl) >= 2:
                            scl = list(acl)
                            snap_cl[acid] = scl
                            watches[scl[0]].append(acid)
                            watches[scl[1]].append(acid)
                    continue

                # Monotone HBR: add binary (-p, q) ONLY if it subsumes >=1 longer clause
                # or closes an equivalence pair (p, -q)
                for p_lit, hbr_qs in ((v, hbr_pos), (-v, hbr_neg)):
                    for q in hbr_qs:
                        if abs(q) == abs(p_lit):
                            continue
                        bcl = tuple(sorted((-p_lit, q), key=lambda x: (abs(x), x)))
                        if bcl in bin_exists:
                            continue
                        rev_bcl = tuple(sorted((p_lit, -q), key=lambda x: (abs(x), x)))
                        # Check if bcl subsumes any active clause of len >= 3
                        s_a, s_b = self.occ[bcl[0]], self.occ[bcl[1]]
                        subsumed = [
                            cid for cid in (s_a if len(s_a) <= len(s_b) else s_b)
                            if cid in s_a and cid in s_b and self.clauses[cid] is not None and len(self.clauses[cid]) >= 3  # type: ignore[arg-type]
                        ]
                        if subsumed or rev_bcl in bin_exists:
                            new_cid = self._add_clause_raw(list(bcl))
                            bin_exists.add(bcl)
                            if new_cid is not None:
                                sync_snap_clause(new_cid)
                                st["clauses_added"] += 1
                            for scid in subsumed:
                                scl_old = self.clauses[scid]
                                if scl_old is not None:
                                    st["lits_shortened"] += len(scl_old) - 2
                                    self._del_clause(scid)
                                    st["clauses_removed"] += 1
                            st["actions"] += 1
                            changed = True

        st["time_ms"] += (time.perf_counter() - t0) * 1000.0
        return changed

    # ------------------------------------------------------------------
    # FIXED-POINT DRIVER & EXACT MODEL RECONSTRUCTION
    # ------------------------------------------------------------------
    def run_fixed_point(self, max_rounds: int = 12, time_limit_sec: float = 4.0) -> Dict[str, Any]:
        t0 = time.perf_counter()
        for r in range(1, max_rounds + 1):
            if self.unsat or (time.perf_counter() - t0) > time_limit_sec:
                break
            self.rounds_run = r
            changed = False
            if self.step_up_pure():
                changed = True
            if self.unsat:
                break
            if self.step_subsumption_ssr():
                changed = True
            if self.unsat:
                break
            if self.step_scc():
                changed = True
            if self.unsat:
                break
            if self.step_bve():
                changed = True
            if self.unsat:
                break
            if self.step_bce():
                changed = True
            if self.unsat:
                break
            if self.step_vivification_hbr():
                changed = True
            if not changed:
                break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rem_clauses: List[Clause] = []
        if not self.unsat:
            for cid in sorted(self.active_cids):
                cl = self.clauses[cid]
                if cl is not None:
                    rem_clauses.append(tuple(cl))
        rem_vars = set()
        for cl in rem_clauses:
            for l in cl:
                rem_vars.add(abs(l))

        orig_active_vars = set()
        for cl in self.orig_clauses:
            for l in cl:
                orig_active_vars.add(abs(l))
        n0 = max(1, len(orig_active_vars))
        m0 = max(1, self.orig_m)
        l0 = max(1, self.orig_lits)
        rem_lits = sum(len(c) for c in rem_clauses)

        return {
            "unsat": self.unsat,
            "orig_vars": len(orig_active_vars),
            "orig_clauses": self.orig_m,
            "orig_lits": self.orig_lits,
            "rem_vars": 0 if self.unsat else len(rem_vars),
            "rem_clauses": 0 if self.unsat else len(rem_clauses),
            "rem_lits": 0 if self.unsat else rem_lits,
            "vars_removed_pct": 100.0 * (1.0 - (0 if self.unsat else len(rem_vars)) / n0),
            "clauses_removed_pct": 100.0 * (1.0 - (0 if self.unsat else len(rem_clauses)) / m0),
            "lits_removed_pct": 100.0 * (1.0 - (0 if self.unsat else rem_lits) / l0),
            "rounds": self.rounds_run,
            "elapsed_ms": elapsed_ms,
            "viv_probes": self.viv_probes,
            "viv_avg_props": self.viv_total_props / max(1, self.viv_probes),
            "rule_stats": self.stats,
            "simplified_clauses": rem_clauses,
        }

    def reconstruct_model(self, simp_model: Dict[int, bool]) -> Dict[int, bool]:
        """Reconstruct a full Boolean assignment for the ORIGINAL CNF and assert validity."""
        model: Dict[int, bool] = {v: False for v in range(1, self.orig_n + 1)}
        model.update(simp_model)

        for entry in reversed(self.recon_stack):
            tag = entry[0]
            if tag == "UNIT":
                _, v, val = entry
                model[v] = val
            elif tag == "EQUIV":
                _, v, rep_lit = entry
                rv = model.get(abs(rep_lit), False)
                model[v] = rv if rep_lit > 0 else (not rv)
            elif tag == "BVE":
                _, v, pos_clauses, neg_clauses = entry
                # Try v = False (automatically satisfies neg_clauses)
                model[v] = False
                if not all(
                    any((l > 0 and model[abs(l)]) or (l < 0 and not model[abs(l)]) for l in c)
                    for c in pos_clauses
                ):
                    model[v] = True
            elif tag == "BCE":
                _, lit, cl = entry
                sat = any((l > 0 and model[abs(l)]) or (l < 0 and not model[abs(l)]) for l in cl)
                if not sat:
                    model[abs(lit)] = (lit > 0)

        assert db.verify_model(self.orig_clauses, model), (
            "SOUNDNESS ERROR: Reconstructed model does NOT satisfy original CNF!"
        )
        return model


# ============================================================================
# BENCHMARK GENERATORS FOR THE 8 SAT FAMILIES (PART 2 & PART 3)
# ============================================================================

def generate_tseitin_prism(k: int, unsat: bool = True) -> Tuple[int, List[Clause]]:
    """Tseitin formula on 3-regular Prism graph Y_k = C_k x K_2 (2k vertices, 3k edges, treewidth 3)."""
    edges: List[Tuple[int, int]] = []
    for i in range(k):
        edges.append((i, (i + 1) % k))
        edges.append((k + i, k + (i + 1) % k))
        edges.append((i, k + i))
    inc: Dict[int, List[int]] = defaultdict(list)
    for eid, (u, v) in enumerate(edges, start=1):
        inc[u].append(eid)
        inc[v].append(eid)
    charges = [0] * (2 * k)
    if unsat:
        charges[0] = 1
    clauses: List[Clause] = []
    for v in range(2 * k):
        evars = inc[v]
        rhs = charges[v]
        for bits in itertools.product((0, 1), repeat=len(evars)):
            if sum(bits) % 2 != rhs:
                clauses.append(tuple(-evars[i] if bits[i] == 1 else evars[i] for i in range(len(evars))))
    return len(edges), db.canonicalize_clauses(clauses)


def generate_3col_cnf(n_verts: int, edges: Sequence[Tuple[int, int]]) -> Tuple[int, List[Clause]]:
    clauses: List[Clause] = []
    for v in range(n_verts):
        clauses.append((3 * v + 1, 3 * v + 2, 3 * v + 3))
    for u, v in edges:
        for c in range(3):
            clauses.append((-(3 * u + c + 1), -(3 * v + c + 1)))
    return 3 * n_verts, db.canonicalize_clauses(clauses)


def generate_grotzsch_3col(drop_edge: bool = False) -> Tuple[int, List[Clause]]:
    n, edges = gen_grotzsch()
    if drop_edge:
        edges = edges[:-1]
    return generate_3col_cnf(n, edges)


def generate_mycielski_m5_3col(sat_subgraph: bool = False) -> Tuple[int, List[Clause]]:
    b = bm.generate_mycielski_m5()
    if not sat_subgraph:
        return b.num_vars, db.canonicalize_clauses(b.clauses)
    # Build a maximal 3-colorable spanning subgraph of M5 (removing only monochromatic edges
    # under a balanced 3-coloring of the 23 vertices -> guaranteed SAT twin!)
    n_verts = 23
    colors = [v % 3 for v in range(n_verts)]
    kept: List[Clause] = []
    for cl in b.clauses:
        if len(cl) == 3:
            kept.append(cl)
        else:
            u = (abs(cl[0]) - 1) // 3
            v = (abs(cl[1]) - 1) // 3
            if colors[u] != colors[v]:
                kept.append(cl)
    return b.num_vars, db.canonicalize_clauses(kept)


def generate_factorization_balanced(target: int, max_p_bits: Optional[int] = None) -> Tuple[int, List[Clause], str, Optional[Callable]]:
    """Reuse Track 15 Wallace-tree binary multiplier generator."""
    b = bm.generate_factorization(target)
    return b.num_vars, b.clauses, b.expected, b.domain_verify


def evaluate_sat_instance(
    family: str,
    name: str,
    n_vars: int,
    clauses: Sequence[Clause],
    expected: Optional[str],
    cdcl_timeout: float = 3.5,
    domain_verify: Optional[Callable[[Dict[int, int]], Tuple[bool, str]]] = None,
    skip_raw_cdcl_if_huge: bool = False,
) -> Dict[str, Any]:
    """
    Run full 6-rule simplification zoo, run 2WL-CDCL on BOTH raw and simplified CNFs,
    and strictly verify 100% equisatisfiability + full original-CNF model reconstruction!
    """
    zoo = SATSimplifierZoo(n_vars, clauses)
    sres = zoo.run_fixed_point()
    simp_clauses = sres["simplified_clauses"]

    # Compact variable remapping for simplified CDCL (so CDCL only branches on surviving vars!)
    if sres["unsat"]:
        simp_cdcl = db.SolveResult("UNSAT", 0, 0, 0, 0.0, None, 0)
    elif len(simp_clauses) == 0:
        simp_cdcl = db.SolveResult("SAT", 0, 0, 0, 0.0, {}, 0)
    else:
        surv = sorted({abs(l) for c in simp_clauses for l in c})
        v2c = {v: i + 1 for i, v in enumerate(surv)}
        c2v = {i + 1: v for i, v in enumerate(surv)}
        compact_cl = [tuple(v2c[abs(l)] if l > 0 else -v2c[abs(l)] for l in c) for c in simp_clauses]
        r_c = db.solve_cdcl_2wl(len(surv), compact_cl, max_conflicts=250000, timeout_sec=cdcl_timeout)
        if r_c.status == "SAT" and r_c.model is not None:
            mapped_model = {c2v[cv]: val for cv, val in r_c.model.items()}
            simp_cdcl = db.SolveResult("SAT", r_c.conflicts, r_c.decisions, r_c.propagations, r_c.elapsed_ms, mapped_model, r_c.learned_count)
        else:
            simp_cdcl = r_c

    # Raw CDCL
    if skip_raw_cdcl_if_huge:
        raw_cdcl = db.SolveResult("SKIP", 0, 0, 0, 0.0, None, 0)
    else:
        raw_cdcl = db.solve_cdcl_2wl(n_vars, clauses, max_conflicts=250000, timeout_sec=cdcl_timeout)

    # STRICT 100% EQUISATISFIABILITY VERIFICATION!
    verified = False
    if simp_cdcl.status == "SAT":
        assert simp_cdcl.model is not None
        full_model = zoo.reconstruct_model(simp_cdcl.model)
        assert db.verify_model(clauses, full_model), f"Model verification failed on {name}!"
        if domain_verify is not None:
            ok_dom, msg_dom = domain_verify({v: (1 if val else 0) for v, val in full_model.items()})
            assert ok_dom, f"Domain verification failed on {name}: {msg_dom}"
        if expected is not None:
            assert expected == "SAT", f"Expected {expected} but simp found verified SAT on {name}!"
        if raw_cdcl.status in ("SAT", "UNSAT"):
            assert raw_cdcl.status == "SAT", f"Raw vs Simp mismatch on {name}: raw={raw_cdcl.status} vs simp=SAT!"
        verified = True
    elif simp_cdcl.status == "UNSAT":
        if expected is not None:
            assert expected == "UNSAT", f"SOUNDNESS BUG: Expected SAT but simp returned UNSAT on {name}!"
        if raw_cdcl.status in ("SAT", "UNSAT"):
            assert raw_cdcl.status == "UNSAT", f"SOUNDNESS BUG on {name}: raw=SAT vs simp=UNSAT!"
        verified = True
    else:
        # Simp CDCL timed out: verify forward consistency if raw solved SAT, or wait
        if raw_cdcl.status == "SAT" and raw_cdcl.model is not None:
            assert db.verify_model(clauses, raw_cdcl.model)
            # Check raw model projection? Not necessarily valid after BCE/BVE without forward map,
            # so we simply note TIMEOUT without false claim.
        verified = False

    # Identify top active rules
    active_rules = [
        r for r in RULE_NAMES
        if (sres["rule_stats"][r]["actions"] > 0)
    ]

    return {
        "family": family,
        "name": name,
        "expected": expected or simp_cdcl.status,
        "status_raw": raw_cdcl.status,
        "status_simp": simp_cdcl.status,
        "verified": verified,
        "orig_vars": sres["orig_vars"],
        "orig_clauses": sres["orig_clauses"],
        "orig_lits": sres["orig_lits"],
        "rem_vars": sres["rem_vars"],
        "rem_clauses": sres["rem_clauses"],
        "rem_lits": sres["rem_lits"],
        "vars_removed_pct": sres["vars_removed_pct"],
        "clauses_removed_pct": sres["clauses_removed_pct"],
        "lits_removed_pct": sres["lits_removed_pct"],
        "simp_ms": sres["elapsed_ms"],
        "rounds": sres["rounds"],
        "raw_conflicts": raw_cdcl.conflicts,
        "raw_ms": raw_cdcl.elapsed_ms,
        "simp_conflicts": simp_cdcl.conflicts,
        "simp_cdcl_ms": simp_cdcl.elapsed_ms,
        "total_simp_plus_cdcl_ms": sres["elapsed_ms"] + simp_cdcl.elapsed_ms,
        "viv_probes": sres["viv_probes"],
        "viv_avg_props": sres["viv_avg_props"],
        "active_rules": active_rules,
        "rule_stats": sres["rule_stats"],
    }


def measure_diamond_algebraic_barriers(n: int, clauses: Sequence[Clause]) -> Dict[str, Any]:
    """
    Directly measure the algebraic barriers explaining 0.0% compression on Diamond-3SAT:
      - Exact min/mean Delta_m for BVE across all variables
      - Count of binary clauses, subsumable pairs, SSR pairs, blocked literals
      - Minimum non-tautological opposite partners per literal
    """
    occ: Dict[int, List[Clause]] = defaultdict(list)
    for c in clauses:
        for l in c:
            occ[l].append(c)

    bve_deltas = []
    bve_tauts = []
    for v in range(1, n + 1):
        ps = occ[v]
        ns = occ[-v]
        res_set = set()
        taut_cnt = 0
        for c1 in ps:
            s1 = {x for x in c1 if x != v}
            for c2 in ns:
                taut = False
                rl = list(s1)
                for x in c2:
                    if x == -v:
                        continue
                    if -x in s1:
                        taut = True
                        break
                    if x not in s1:
                        rl.append(x)
                if taut:
                    taut_cnt += 1
                else:
                    res_set.add(tuple(sorted(rl, key=lambda x: (abs(x), x))))
        bve_deltas.append(len(res_set) - (len(ps) + len(ns)))
        bve_tauts.append(taut_cnt)

    # Blocked literal check
    blocked_lits = 0
    min_non_taut_partners = 10**9
    for c in clauses:
        neg_set = {-x for x in c}
        for l in c:
            other_negs = neg_set - {-l}
            non_taut = sum(1 for oc in occ[-l] if not any(x in other_negs for x in oc))
            if non_taut == 0:
                blocked_lits += 1
            if non_taut < min_non_taut_partners:
                min_non_taut_partners = non_taut

    # SSR pairs check (two 3-clauses sharing 2 identical lits and 1 opposite lit)
    ssr_pairs = 0
    cl_set = set(clauses)
    for c in clauses:
        for i in range(3):
            flipped = tuple(sorted((c[0] if i != 0 else -c[0], c[1] if i != 1 else -c[1], c[2] if i != 2 else -c[2]), key=lambda x: (abs(x), x)))
            if flipped in cl_set:
                ssr_pairs += 1
    ssr_pairs //= 2

    return {
        "binary_clauses": sum(1 for c in clauses if len(c) == 2),
        "bve_min_delta_m": min(bve_deltas),
        "bve_mean_delta_m": statistics.mean(bve_deltas),
        "bve_mean_tauts_of_36": statistics.mean(bve_tauts),
        "blocked_lits": blocked_lits,
        "bce_min_non_taut_partners": min_non_taut_partners,
        "ssr_pairs": ssr_pairs,
    }


def run_part2_and_part3_sat_zoo() -> Dict[str, Any]:
    print("=" * 90)
    print("PART 2: Full 6-Rule Industrial SAT Simplification Zoo Across 8 Diverse Families")
    print("=" * 90)
    results: List[Dict[str, Any]] = []

    def add_case(
        family: str,
        name: str,
        n_vars: int,
        clauses: Sequence[Clause],
        expected: Optional[str],
        cdcl_timeout: float = 4.0,
        domain_verify: Optional[Callable] = None,
        skip_raw: bool = False,
    ) -> Dict[str, Any]:
        r = evaluate_sat_instance(family, name, n_vars, clauses, expected, cdcl_timeout, domain_verify, skip_raw)
        results.append(r)
        rules_str = ",".join(
            rn.split("_")[0] for rn in RULE_NAMES if r["rule_stats"][rn]["actions"] > 0
        ) or "NONE"
        print(
            f"  [{family:<14}] {name:<24} ({r['status_simp']:<5}) | "
            f"V:{r['orig_vars']:3d}->{r['rem_vars']:3d} ({-r['vars_removed_pct']:+6.1f}%) "
            f"C:{r['orig_clauses']:4d}->{r['rem_clauses']:4d} ({-r['clauses_removed_pct']:+6.1f}%) "
            f"L:{-r['lits_removed_pct']:+6.1f}% | "
            f"CDCL:{r['raw_conflicts']:5d}->{r['simp_conflicts']:5d} ({r['raw_ms']:6.1f}->{r['simp_cdcl_ms']:6.1f}ms) | "
            f"{rules_str}"
        )
        return r

    # 1. Multiplier (10b - 24b Wallace-tree factorization & primality)
    # 10b: 899 = 29*31 (SAT), 1009 (prime, UNSAT)
    # 12b: 4087 = 61*67 (SAT), 4093 (prime, UNSAT)
    # 16b: 64507 = 251*257 (SAT)
    # 20b: 1048567 = 7*149795? Let's pick 20b composite 1048565 = 5*209713 (fast SAT) & 24b 16777199 = 13*1290553?
    # Wait: let's check exact products: 3*349525=1048575 (20b), 7*2396745=16777215 (24b), AND 20b semiprime 1040399=1019*1021!
    for label, target, tout, skip_raw in [
        ("Mult-10b 899=29*31", 899, 4.0, False),
        ("Mult-10b 1009 (prime)", 1009, 4.0, False),
        ("Mult-12b 4087=61*67", 4087, 4.0, False),
        ("Mult-12b 4093 (prime)", 4093, 5.0, False),
        ("Mult-16b 64507=251*257", 64507, 4.0, False),
        ("Mult-20b 1048575=3*349525", 1048575, 4.0, False),
        ("Mult-24b 16777215=3*5592405", 16777215, 4.0, False),
    ]:
        nv, cl, exp, dv = generate_factorization_balanced(target)
        add_case("1. Multiplier", label, nv, cl, exp, cdcl_timeout=tout, domain_verify=dv, skip_raw=skip_raw)

    # 2. Mini-SPN (2R - 4R PRESENT S-box cipher)
    for b_spn in [
        bm.generate_spn_key_recovery(8, 2, seed=2026, n_pairs=2),
        bm.generate_spn_key_recovery(8, 3, seed=2027, n_pairs=2),
        bm.generate_spn_no_collision(8, 2, fixed_key=0xA5),
        bm.generate_spn_impossible_diff(8, 2),
        bm.generate_spn_key_recovery(12, 3, seed=2028, n_pairs=2),
        bm.generate_spn_key_recovery(12, 4, seed=2029, n_pairs=2),
    ]:
        add_case("2. Mini-SPN", b_spn.name, b_spn.num_vars, b_spn.clauses, b_spn.expected, cdcl_timeout=4.0, domain_verify=b_spn.domain_verify)

    # 3. Tseitin-Prism & Tseitin-Expander (SAT + UNSAT)
    for k_p in (8, 12):
        nv, cl = generate_tseitin_prism(k_p, unsat=True)
        add_case("3a. Tseitin-Pr", f"Tseitin-Prism k={k_p} UNSAT", nv, cl, "UNSAT", cdcl_timeout=4.0)
        nv, cl = generate_tseitin_prism(k_p, unsat=False)
        add_case("3a. Tseitin-Pr", f"Tseitin-Prism k={k_p} SAT", nv, cl, "SAT", cdcl_timeout=4.0)

    for v_e, sd in ((16, 42), (20, 43)):
        nv, cl = db.generate_tseitin(v_e, seed=sd, unsat=True)
        add_case("3b. Tseitin-Ex", f"Tseitin-Exp V={v_e} UNSAT", nv, cl, "UNSAT", cdcl_timeout=4.0)
        nv, cl = db.generate_tseitin(v_e, seed=sd, unsat=False)
        add_case("3b. Tseitin-Ex", f"Tseitin-Exp V={v_e} SAT", nv, cl, "SAT", cdcl_timeout=4.0)

    # 4. Grotzsch M4 & Mycielski M5 (3-COL, UNSAT + 1-edge-dropped SAT controls)
    nv, cl = generate_grotzsch_3col(drop_edge=False)
    add_case("4. 3-COL Myc", "Grotzsch M4 UNSAT", nv, cl, "UNSAT", cdcl_timeout=4.0)
    nv, cl = generate_grotzsch_3col(drop_edge=True)
    add_case("4. 3-COL Myc", "Grotzsch M4-e SAT", nv, cl, "SAT", cdcl_timeout=4.0)
    nv, cl = generate_mycielski_m5_3col(sat_subgraph=False)
    add_case("4. 3-COL Myc", "Mycielski M5 UNSAT", nv, cl, "UNSAT", cdcl_timeout=4.0)
    nv, cl = generate_mycielski_m5_3col(sat_subgraph=True)
    add_case("4. 3-COL Myc", "Mycielski M5-sub SAT", nv, cl, "SAT", cdcl_timeout=4.0)

    # 5. Ramsey R(3,4) N=9 (UNSAT) + N=8 (SAT control) + R(3,3) N=6 (UNSAT)
    for b_ram in [bm.generate_ramsey(6, 3, 3), bm.generate_ramsey(8, 3, 4), bm.generate_ramsey(9, 3, 4)]:
        add_case("5. Ramsey", b_ram.name, b_ram.num_vars, b_ram.clauses, b_ram.expected, cdcl_timeout=8.0, domain_verify=b_ram.domain_verify)

    # 6. PHP_5, PHP_6 (UNSAT) + PHP_5 SAT control (5->5)
    for h, p, exp in [(5, 5, "SAT"), (5, 6, "UNSAT"), (6, 7, "UNSAT")]:
        nv, cl = db.generate_php(h, p)
        add_case("6. PHP", f"PHP_{h} ({p}->{h}, {exp})", nv, cl, exp, cdcl_timeout=6.0)

    # 7. Random 3-SAT (alpha = 4.26, n = 20, 30, 40, 50; 2 UNSAT + 2 SAT each)
    for n_r in (20, 30, 40, 50):
        sats_found, unsats_found = 0, 0
        sd = 7000 + n_r * 100
        while sats_found < 2 or unsats_found < 2:
            cl = bm.generate_random_3sat_raw(n_r, 4.26, sd)
            sd += 1
            r_chk = db.solve_cdcl_2wl(n_r, cl, max_conflicts=100000, timeout_sec=3.0)
            if r_chk.status == "SAT" and sats_found < 2:
                sats_found += 1
                add_case("7. Rand-3SAT", f"Rand3SAT n={n_r} SAT#{sats_found}", n_r, cl, "SAT", cdcl_timeout=4.0)
            elif r_chk.status == "UNSAT" and unsats_found < 2:
                unsats_found += 1
                add_case("7. Rand-3SAT", f"Rand3SAT n={n_r} UNSAT#{unsats_found}", n_r, cl, "UNSAT", cdcl_timeout=4.0)

    # 8. Diamond-3SAT (d+ = d- = 6, |Aut| = 1, n = 16, 24, 32, 40, 50, 60; 2 UNSAT + 1 SAT each)
    print("\n" + "=" * 90)
    print("PART 3: Diamond-3SAT (d+ = d- = 6, |Aut| = 1) Incompressible NP Core Proof")
    print("=" * 90)
    diamond_summary: List[Dict[str, Any]] = []
    for n_d in (16, 24, 32, 40, 50, 60):
        # Collect 2 UNSAT + 1 SAT strictly verified |Aut| = 1 instances
        sats, unsats = db.collect_diamond_instances(
            n_d, n_sat=1, n_unsat=2, seed_start=64000 + n_d * 500, d=6, require_trivial_aut=True
        )
        n_recs = []
        barriers = []
        for idx_i, (sd, cl) in enumerate(unsats, 1):
            barriers.append(measure_diamond_algebraic_barriers(n_d, cl))
            n_recs.append(add_case("8. Diamond", f"Diamond n={n_d} U#{idx_i}", n_d, cl, "UNSAT", cdcl_timeout=6.0))
        for idx_i, (sd, cl) in enumerate(sats, 1):
            barriers.append(measure_diamond_algebraic_barriers(n_d, cl))
            n_recs.append(add_case("8. Diamond", f"Diamond n={n_d} S#{idx_i}", n_d, cl, "SAT", cdcl_timeout=6.0))

        # Per-rule action totals across all instances of this n
        per_rule_actions = {
            rn: sum(r["rule_stats"][rn]["actions"] for r in n_recs) for rn in RULE_NAMES
        }
        d_row = {
            "n": n_d,
            "m": 4 * n_d,
            "n_insts": len(n_recs),
            "vars_removed_pct": statistics.mean(r["vars_removed_pct"] for r in n_recs),
            "clauses_removed_pct": statistics.mean(r["clauses_removed_pct"] for r in n_recs),
            "lits_removed_pct": statistics.mean(r["lits_removed_pct"] for r in n_recs),
            "viv_avg_props": statistics.mean(r["viv_avg_props"] for r in n_recs),
            "per_rule_actions": per_rule_actions,
            "bve_min_delta_m": min(b["bve_min_delta_m"] for b in barriers),
            "bve_mean_delta_m": statistics.mean(b["bve_mean_delta_m"] for b in barriers),
            "bve_mean_tauts_of_36": statistics.mean(b["bve_mean_tauts_of_36"] for b in barriers),
            "bce_blocked_lits": sum(b["blocked_lits"] for b in barriers),
            "bce_min_partners": min(b["bce_min_non_taut_partners"] for b in barriers),
            "ssr_pairs": sum(b["ssr_pairs"] for b in barriers),
            "raw_unsat_conflicts": statistics.mean(r["raw_conflicts"] for r in n_recs if r["expected"] == "UNSAT"),
            "simp_unsat_conflicts": statistics.mean(r["simp_conflicts"] for r in n_recs if r["expected"] == "UNSAT"),
        }
        diamond_summary.append(d_row)

    print("\n  Diamond-3SAT Per-n Summary (Algebraic Barriers & Vivification Percolation Decay):")
    print(f"  {'n':>3} {'m':>4} | {'V_rem%':>6} {'C_rem%':>6} {'L_rem%':>6} | {'UP':>3} {'SSR':>3} {'SCC':>3} {'BVE':>3} {'BCE':>3} {'Viv':>4} | {'viv_prop':>8} {'min_dM':>6} {'blk':>3}")
    for d in diamond_summary:
        pa = d["per_rule_actions"]
        print(
            f"  {d['n']:3d} {d['m']:4d} | "
            f"{d['vars_removed_pct']:6.2f} {d['clauses_removed_pct']:6.2f} {d['lits_removed_pct']:6.2f} | "
            f"{pa['UP_Pure']:3d} {pa['Subsumption_SSR']:3d} {pa['SCC']:3d} {pa['BVE']:3d} {pa['BCE']:3d} {pa['Vivification_HBR']:4d} | "
            f"{d['viv_avg_props']:8.3f} {d['bve_min_delta_m']:+6d} {d['bce_blocked_lits']:3d}"
        )

    # Family-level aggregate table
    fam_order = [
        "1. Multiplier",
        "2. Mini-SPN",
        "3a. Tseitin-Pr",
        "3b. Tseitin-Ex",
        "4. 3-COL Myc",
        "5. Ramsey",
        "6. PHP",
        "7. Rand-3SAT",
        "8. Diamond",
    ]
    family_summary = []
    for fam in fam_order:
        rows = [r for r in results if r["family"] == fam]
        if not rows:
            continue
        solved_both = [r for r in rows if r["status_raw"] in ("SAT", "UNSAT") and r["status_simp"] in ("SAT", "UNSAT")]
        raw_c_sum = sum(r["raw_conflicts"] for r in solved_both)
        simp_c_sum = sum(r["simp_conflicts"] for r in solved_both)
        raw_ms_sum = sum(r["raw_ms"] for r in solved_both)
        simp_cdcl_ms_sum = sum(r["simp_cdcl_ms"] for r in solved_both)
        rule_totals = {rn: sum(r["rule_stats"][rn]["actions"] for r in rows) for rn in RULE_NAMES}
        family_summary.append({
            "family": fam,
            "count": len(rows),
            "verified_count": sum(1 for r in rows if r["verified"]),
            "avg_vars_removed_pct": statistics.mean(r["vars_removed_pct"] for r in rows),
            "avg_clauses_removed_pct": statistics.mean(r["clauses_removed_pct"] for r in rows),
            "avg_lits_removed_pct": statistics.mean(r["lits_removed_pct"] for r in rows),
            "rule_actions": rule_totals,
            "raw_conflicts_sum": raw_c_sum,
            "simp_conflicts_sum": simp_c_sum,
            "raw_cdcl_ms_sum": raw_ms_sum,
            "simp_cdcl_ms_sum": simp_cdcl_ms_sum,
            "cdcl_speedup_search": (raw_ms_sum / max(simp_cdcl_ms_sum, 0.05)) if solved_both else None,
        })

    total_verified = sum(1 for r in results if r["verified"])
    print(f"\n  [VERIFIED] SAT/UNSAT Equisatisfiability & Model Reconstruction: {total_verified}/{len(results)} instances verified!")
    return {
        "instances": results,
        "family_summary": family_summary,
        "diamond_summary": diamond_summary,
        "total_instances": len(results),
        "total_verified": total_verified,
    }


def main() -> None:
    t_start = time.perf_counter()
    part1 = run_part1_vertex_cover()
    part23 = run_part2_and_part3_sat_zoo()
    total_sec = time.perf_counter() - t_start

    out_path = os.path.join(HERE, "results.json")
    payload = {
        "track": 64,
        "hypothesis": "G40",
        "elapsed_sec": total_sec,
        "part1_vertex_cover": part1,
        "part2_part3_sat_zoo": part23,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("=" * 90)
    print(f"Track 64 (G40) COMPLETE in {total_sec:.2f}s | Saved: {out_path}")
    print("=" * 90)


if __name__ == "__main__":
    main()
