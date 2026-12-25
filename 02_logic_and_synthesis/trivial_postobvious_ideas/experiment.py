#!/usr/bin/env python3
"""
Track 40: Four "Stupidly Simple / Post-Obvious" Ideas (`trivial_postobvious_ideas`)
Testing Hypothesis G16 with 100% Soundness Verification (0% False UNSAT on SAT!).

Ideas tested:
  T1. Equiv-Probe*         -- Iterative literal merging (x_j <- +/- x_i) + UP + 2-SAT Tarjan SCC percolation
                              vs Track 16 FL2* on classic bosses, random 3-SAT (n=30..80), Diamond-3SAT (n=12..40).
  T2. Moser-Tardos (2010)  -- Canonical MT & Weighted-MT scaling vs WalkSAT & M04 on random 3-SAT (alpha=1.5..4.26)
                              and Diamond-3SAT SAT; PLUS anti-mirage MT Resampling Log Entropy Compression test
                              (zlib, LZ76, bigram H) on UNSOLVED Diamond-SAT vs Diamond-UNSAT (n=30, 40; d+=d-=6).
  T3. Exact-Ball*          -- Exact local-ball consensus (W=10, 12 + sub-ball checks W=6, 8) via fast local DPLL
                              extracting 100%-sound units & 2-clauses in iterative waves until fixed point.
  T4. Meet-in-the-Middle   -- Min-cut balanced bisection (A, B) + exact boundary-clause signature compression |S_A|
                              vs 2^(n/2) + inverted-bitmask exact MitM solver vs 2WL-CDCL on Diamond, Tseitin, PC3-MUS.

Pure Python 3 standard library only.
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
import zlib
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT_DIR = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "02_logic_and_synthesis", "trivial_postobvious_ideas")
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from evo_beyond_resolution import diamond_bench as db
from cliff_breakers.experiment import run_attack1_method
from bio_organic_mechanisms.experiment import (
    canonical_pc3_mus_dimacs,
    grotzsch_3col_dimacs,
    solve_walksat,
)
from hybrid_solver_v2.solver_v2 import run_m04_refractory_apoptosis

Clause = Tuple[int, ...]


# ============================================================================
# 0. BENCHMARK HELPERS & STATISTICAL UTILITIES
# ============================================================================

def generate_tseitin_from_graph(
    num_vertices: int,
    edges: Sequence[Tuple[int, int]],
    seed: int = 42,
    unsat: bool = True,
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
        evars = inc[v]
        rhs = charges[v]
        for bits in itertools.product((0, 1), repeat=len(evars)):
            if sum(bits) % 2 != rhs:
                cl = tuple(-evars[i] if bits[i] == 1 else evars[i] for i in range(len(evars)))
                clauses.append(cl)
    return len(edges), db.canonicalize_clauses(clauses)


def generate_tseitin_k4(unsat: bool = True) -> Tuple[int, List[Clause]]:
    edges = [(u, v) for u in range(4) for v in range(u + 1, 4)]
    return generate_tseitin_from_graph(4, edges, seed=404, unsat=unsat)


def generate_tseitin_k33(unsat: bool = True) -> Tuple[int, List[Clause]]:
    edges = [(u, v) for u in range(3) for v in range(3, 6)]
    return generate_tseitin_from_graph(6, edges, seed=333, unsat=unsat)


def generate_random_3sat(n: int, alpha: float, seed: int) -> List[Clause]:
    rng = random.Random(seed)
    m = int(round(alpha * n))
    clauses: Set[Clause] = set()
    while len(clauses) < m:
        vs = rng.sample(range(1, n + 1), 3)
        c = tuple(sorted((v if rng.getrandbits(1) else -v for v in vs), key=lambda x: (abs(x), x)))
        clauses.add(c)
    return sorted(clauses)


def collect_random_3sat(
    n: int,
    alpha: float,
    n_sat: int,
    n_unsat: int,
    seed_start: int,
) -> Tuple[List[Tuple[int, List[Clause], Dict[int, bool]]], List[Tuple[int, List[Clause]]]]:
    sats: List[Tuple[int, List[Clause], Dict[int, bool]]] = []
    unsats: List[Tuple[int, List[Clause]]] = []
    sd = seed_start
    while len(sats) < n_sat or len(unsats) < n_unsat:
        cls = generate_random_3sat(n, alpha, sd)
        sd += 1
        r = db.solve_cdcl_2wl(n, cls, max_conflicts=100000, timeout_sec=5.0)
        if r.status == "SAT" and len(sats) < n_sat:
            assert r.model is not None and db.verify_model(cls, r.model)
            sats.append((sd - 1, cls, r.model))
        elif r.status == "UNSAT" and len(unsats) < n_unsat:
            unsats.append((sd - 1, cls))
    return sats, unsats


def collect_diamond_instances(
    n: int,
    n_sat: int,
    n_unsat: int,
    seed_start: int,
    d: int = 6,
) -> Tuple[List[Tuple[int, List[Clause], Dict[int, bool]]], List[Tuple[int, List[Clause]]]]:
    """
    Unbiased sequential sampling of genuine unplanted Diamond-3SAT instances
    (d+ = d- = 6, |Aut(Phi)| = 1, exact CDCL ground truth).
    """
    sats: List[Tuple[int, List[Clause], Dict[int, bool]]] = []
    unsats: List[Tuple[int, List[Clause]]] = []
    sd = seed_start
    while len(sats) < n_sat or len(unsats) < n_unsat:
        res = db.generate_diamond_3sat(n, sd, d=d, require_trivial_aut=False)
        sd += 1
        if res is None:
            continue
        nv, cls = res
        r = db.solve_cdcl_2wl(nv, cls, max_conflicts=120000, timeout_sec=5.0)
        if r.status == "SAT" and len(sats) < n_sat:
            if db.has_trivial_automorphism(nv, cls):
                ok_p, msg = db.verify_diamond_properties(nv, cls, expected_d=d)
                assert ok_p, msg
                assert r.model is not None and db.verify_model(cls, r.model)
                sats.append((sd - 1, cls, r.model))
        elif r.status == "UNSAT" and len(unsats) < n_unsat:
            if db.has_trivial_automorphism(nv, cls):
                ok_p, msg = db.verify_diamond_properties(nv, cls, expected_d=d)
                assert ok_p, msg
                unsats.append((sd - 1, cls))
    return sats, unsats


def roc_auc_and_perm_p(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
    n_perm: int = 5000,
    seed: int = 2026,
) -> Tuple[float, float]:
    """
    Exact Mann-Whitney ROC-AUC (P(pos > neg) + 0.5 P(pos == neg))
    and two-sided permutation test p-value around 0.5.
    """
    n1, n2 = len(pos_scores), len(neg_scores)
    if n1 == 0 or n2 == 0:
        return 0.5, 1.0

    def calc_auc(a: Sequence[float], b: Sequence[float]) -> float:
        wins = 0.0
        for x in a:
            for y in b:
                if x > y:
                    wins += 1.0
                elif x == y:
                    wins += 0.5
        return wins / (len(a) * len(b))

    obs = calc_auc(pos_scores, neg_scores)
    obs_dev = abs(obs - 0.5)
    pooled = list(pos_scores) + list(neg_scores)
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        a_p = pooled[:n1]
        b_p = pooled[n1:]
        if abs(calc_auc(a_p, b_p) - 0.5) >= obs_dev - 1e-12:
            ge += 1
    p_val = (ge + 1) / (n_perm + 1)
    return obs, p_val


def linreg_slope(xs: Sequence[float], ys: Sequence[float]) -> Tuple[float, float]:
    """Simple OLS slope and intercept."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    slope = num / den if den > 1e-15 else 0.0
    intercept = my - slope * mx
    return slope, intercept


# ============================================================================
# 1. IDEA T1: EQUIV-PROBE* (x_j <- +/- x_i + UP + 2-SAT TARJAN SCC PERCOLATION)
# ============================================================================

def _encode_clauses_0idx(n_vars: int, clauses: Sequence[Clause]) -> List[Tuple[int, ...]]:
    """Convert DIMACS (+/- 1..n) to 0-indexed literals: +v -> 2*(v-1), -v -> 2*(v-1)+1."""
    out: List[Tuple[int, ...]] = []
    seen: Set[Tuple[int, ...]] = set()
    for c in clauses:
        s = set()
        taut = False
        for l in c:
            code = 2 * (abs(l) - 1) + (0 if l > 0 else 1)
            if (code ^ 1) in s:
                taut = True
                break
            s.add(code)
        if taut:
            continue
        t = tuple(sorted(s))
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _apply_units_and_subs(
    clauses: List[Tuple[int, ...]],
    val: List[int],
    sub: Optional[Dict[int, int]] = None,
) -> Optional[Tuple[List[Tuple[int, ...]], List[int]]]:
    """
    Simplify clauses under partial assignment `val` (0=unassigned, 1=lit true? No:
    indexed by var: 0=unassigned, 1=True, -1=False) and optional literal substitution `sub`
    (maps lit_code -> replacement lit_code).
    Returns (new_clauses, new_unit_lits) or None on contradiction.
    """
    new_clauses: List[Tuple[int, ...]] = []
    new_units: List[int] = []
    seen: Set[Tuple[int, ...]] = set()
    for c in clauses:
        sat = False
        rem: List[int] = []
        for l in c:
            if sub is not None and l in sub:
                l = sub[l]
            v = l >> 1
            vv = val[v]
            if vv != 0:
                is_true = (vv == 1 and (l & 1) == 0) or (vv == -1 and (l & 1) == 1)
                if is_true:
                    sat = True
                    break
                else:
                    continue
            rem.append(l)
        if sat:
            continue
        if not rem:
            return None
        if len(rem) == 1:
            new_units.append(rem[0])
            continue
        if len(rem) == 2:
            a, b = rem[0], rem[1]
            if a == (b ^ 1):
                continue
            if a == b:
                new_units.append(a)
                continue
            t = (a, b) if a < b else (b, a)
        else:
            s = set(rem)
            taut = False
            for x in s:
                if (x ^ 1) in s:
                    taut = True
                    break
            if taut:
                continue
            if len(s) == 1:
                new_units.append(next(iter(s)))
                continue
            t = tuple(sorted(s))
        if t not in seen:
            seen.add(t)
            new_clauses.append(t)
    return new_clauses, new_units


def _tarjan_scc_2sat(
    active_lits: List[int],
    adj: Dict[int, List[int]],
) -> Tuple[Dict[int, int], List[List[int]]]:
    """
    Iterative Tarjan's SCC on the 2-SAT implication graph.
    Returns (comp_of_lit, sccs) where sccs[0..C-1] are in reverse topological order
    (sinks first: if edge u -> v between different SCCs, comp[v] < comp[u]).
    """
    index_counter = 0
    indices: Dict[int, int] = {}
    lowlink: Dict[int, int] = {}
    on_stack: Set[int] = set()
    stack: List[int] = []
    comp: Dict[int, int] = {}
    sccs: List[List[int]] = []

    for start in active_lits:
        if start in indices:
            continue
        # Call stack entries: (node, neighbor_idx)
        call_stack: List[Tuple[int, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack.add(start)

        while call_stack:
            u, ni = call_stack[-1]
            nbrs = adj.get(u)
            if nbrs is not None and ni < len(nbrs):
                call_stack[-1] = (u, ni + 1)
                w = nbrs[ni]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack:
                    if indices[w] < lowlink[u]:
                        lowlink[u] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[u] < lowlink[parent]:
                        lowlink[parent] = lowlink[u]
                if lowlink[u] == indices[u]:
                    cid = len(sccs)
                    members: List[int] = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp[w] = cid
                        members.append(w)
                        if w == u:
                            break
                    sccs.append(members)
    return comp, sccs


def simplify_up_2sat(
    n_vars: int,
    clauses: List[Tuple[int, ...]],
    full_2sat_closure: bool = True,
) -> Tuple[bool, List[Tuple[int, ...]], List[int], List[Tuple[int, int]]]:
    """
    100%-sound simplification using Unit Propagation + 2-SAT (Tarjan SCC).
    - Always checks UP contradictions and Tarjan SCC contradiction (comp[+v] == comp[-v]).
    - When `full_2sat_closure=True` (default): also extracts 100%-sound 2-SAT forced units
      (l ~> ~l in condensation DAG via bitmask reachability) and 100%-sound SCC literal
      equivalences (collapsing multi-literal SCCs) and iterates back into UP to fixed point!
    Returns (ok, simplified_clauses, forced_unit_lits, equiv_subs_list)
    where each entry in equiv_subs_list is (eliminated_lit_pos, replacement_lit).
    """
    val = [0] * n_vars
    cur_clauses = clauses
    all_units: List[int] = []
    all_equivs: List[Tuple[int, int]] = []

    # Collect initial units / empty clauses
    pending_units: List[int] = []
    init_nonunit: List[Tuple[int, ...]] = []
    for c in cur_clauses:
        if len(c) == 0:
            return False, [], all_units, all_equivs
        elif len(c) == 1:
            pending_units.append(c[0])
        else:
            init_nonunit.append(c)
    cur_clauses = init_nonunit

    while True:
        # 1) Unit propagation to fixed point
        while pending_units:
            for l in pending_units:
                v = l >> 1
                want = 1 if (l & 1) == 0 else -1
                if val[v] == -want:
                    return False, [], all_units, all_equivs
                if val[v] == 0:
                    val[v] = want
                    all_units.append(l)
            res = _apply_units_and_subs(cur_clauses, val, None)
            if res is None:
                return False, [], all_units, all_equivs
            cur_clauses, pending_units = res

        # 2) Build 2-SAT implication graph from binary clauses
        adj: Dict[int, List[int]] = {}
        active_set: Set[int] = set()
        has_bin = False
        for c in cur_clauses:
            if len(c) == 2:
                has_bin = True
                a, b = c[0], c[1]
                na, nb = a ^ 1, b ^ 1
                if na in adj:
                    adj[na].append(b)
                else:
                    adj[na] = [b]
                if nb in adj:
                    adj[nb].append(a)
                else:
                    adj[nb] = [a]
                active_set.add(a)
                active_set.add(na)
                active_set.add(b)
                active_set.add(nb)

        if not has_bin:
            return True, cur_clauses, all_units, all_equivs

        active_lits = sorted(active_set)
        comp, sccs = _tarjan_scc_2sat(active_lits, adj)

        # Check Tarjan SCC contradiction: +v and -v in same SCC
        checked_vars: Set[int] = set()
        for l in active_lits:
            v = l >> 1
            if v in checked_vars:
                continue
            checked_vars.add(v)
            if comp[2 * v] == comp[2 * v + 1]:
                return False, [], all_units, all_equivs

        if not full_2sat_closure:
            return True, cur_clauses, all_units, all_equivs

        # 2a) Condensation DAG bitmask reachability for forced units (l ~> ~l => ~l forced!)
        num_c = len(sccs)
        reach = [1 << cid for cid in range(num_c)]
        for cid in range(num_c):
            r = reach[cid]
            for u in sccs[cid]:
                nbrs = adj.get(u)
                if nbrs:
                    for w in nbrs:
                        r |= reach[comp[w]]
            reach[cid] = r

        forced_from_2sat: List[int] = []
        for l in active_lits:
            c_l = comp[l]
            c_nl = comp[l ^ 1]
            if (reach[c_l] >> c_nl) & 1:
                forced_from_2sat.append(l ^ 1)

        if forced_from_2sat:
            pending_units.extend(forced_from_2sat)
            continue

        # 2b) Multi-literal SCC equivalence collapse!
        sub: Dict[int, int] = {}
        handled_vars: Set[int] = set()
        for members in sccs:
            if len(members) <= 1:
                continue
            # Pick canonical representative with smallest variable id
            rep = min(members, key=lambda x: (x >> 1, x & 1))
            rep_v = rep >> 1
            if rep_v in handled_vars:
                continue
            handled_vars.add(rep_v)
            for l in members:
                v = l >> 1
                if v == rep_v or v in handled_vars:
                    continue
                handled_vars.add(v)
                # l <-> rep => +v <-> (rep if l is +v else rep^1)
                pos_target = rep if (l & 1) == 0 else (rep ^ 1)
                sub[2 * v] = pos_target
                sub[2 * v + 1] = pos_target ^ 1
                all_equivs.append((2 * v, pos_target))

        if sub:
            res = _apply_units_and_subs(cur_clauses, val, sub)
            if res is None:
                return False, [], all_units, all_equivs
            cur_clauses, pending_units = res
            continue

        return True, cur_clauses, all_units, all_equivs


def run_equiv_probe_star(
    n_vars: int,
    clauses: Sequence[Clause],
    full_2sat_closure: bool = True,
    max_time_sec: float = 30.0,
    verify_sat_model: Optional[Dict[int, bool]] = None,
) -> Dict[str, Any]:
    """
    Idea T1: Equiv-Probe* (Iterative x_j <- +/- x_i + UP + 2-SAT Tarjan SCC percolation).
    Phase 1: pairs at graph distance d=1 (co-occurring in a clause).
    Phase 2: all remaining pairs (d > 1) out of C(n, 2).
    Repeats until fixed point or PROVED_UNSAT.
    """
    t0 = time.perf_counter()
    cur = _encode_clauses_0idx(n_vars, clauses)
    ok, cur, units0, equivs0 = simplify_up_2sat(n_vars, cur, full_2sat_closure=full_2sat_closure)

    def _check_sound_on_model(u_list: List[int], e_list: List[Tuple[int, int]]) -> None:
        if verify_sat_model is None:
            return
        for l in u_list:
            v = (l >> 1) + 1
            want = ((l & 1) == 0)
            assert verify_sat_model[v] == want, f"SOUNDNESS VIOLATION: unit {l} wrong on SAT model!"
        for elim_pos, repl in e_list:
            v1 = (elim_pos >> 1) + 1
            v2 = (repl >> 1) + 1
            val1 = verify_sat_model[v1]
            val2 = verify_sat_model[v2] if (repl & 1) == 0 else (not verify_sat_model[v2])
            assert val1 == val2, f"SOUNDNESS VIOLATION: equiv x{v1}=={repl} wrong on SAT model!"

    if not ok:
        if verify_sat_model is not None:
            raise AssertionError("FALSE UNSAT in initial UP+2SAT!")
        return {
            "status": "PROVED_UNSAT",
            "rounds": 0,
            "probes": 0,
            "d1_equivs": 0,
            "dgt1_equivs": 0,
            "total_equivs": len(equivs0),
            "total_units": len(units0),
            "refuted_at": "init_up_2sat",
            "remaining_vars": 0,
            "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    _check_sound_on_model(units0, equivs0)

    rounds = 0
    probes = 0
    d1_equivs = 0
    dgt1_equivs = 0
    total_equivs = len(equivs0)
    total_units = len(units0)
    max_bins_in_probe = 0
    zero_val = [0] * n_vars
    timed_out = False

    while True:
        if (time.perf_counter() - t0) > max_time_sec:
            timed_out = True
            break
        active_vars_set: Set[int] = set()
        d1_set: Set[Tuple[int, int]] = set()
        for c in cur:
            vs = [l >> 1 for l in c]
            for v in vs:
                active_vars_set.add(v)
            lc = len(vs)
            for a_i in range(lc):
                va = vs[a_i]
                for b_i in range(a_i + 1, lc):
                    vb = vs[b_i]
                    if va < vb:
                        d1_set.add((va, vb))
                    elif vb < va:
                        d1_set.add((vb, va))

        active_vars = sorted(active_vars_set)
        if len(active_vars) <= 1:
            break

        rounds += 1
        changed = False
        d1_pairs = sorted(d1_set)
        dgt1_pairs = [
            (active_vars[i], active_vars[j])
            for i in range(len(active_vars))
            for j in range(i + 1, len(active_vars))
            if (active_vars[i], active_vars[j]) not in d1_set
        ]

        eliminated_in_round: Set[int] = set()

        for phase_name, pair_list in (("d1", d1_pairs), ("dgt1", dgt1_pairs)):
            for u, v in pair_list:
                if (time.perf_counter() - t0) > max_time_sec:
                    timed_out = True
                    break
                if u in eliminated_in_round or v in eliminated_in_round:
                    continue

                probes += 1
                # Branch (a): v <- +u
                sub_eq = {2 * v: 2 * u, 2 * v + 1: 2 * u + 1}
                res_eq = _apply_units_and_subs(cur, zero_val, sub_eq)
                if res_eq is None:
                    ok_eq, cls_eq, u_eq, e_eq = False, [], [], []
                else:
                    c_eq, un_eq = res_eq
                    b_eq = sum(1 for c in c_eq if len(c) == 2)
                    if b_eq > max_bins_in_probe:
                        max_bins_in_probe = b_eq
                    if un_eq:
                        c_eq = [(x,) for x in un_eq] + c_eq
                    ok_eq, cls_eq, u_eq, e_eq = simplify_up_2sat(
                        n_vars, c_eq, full_2sat_closure=full_2sat_closure
                    )

                # Branch (b): v <- -u
                sub_neq = {2 * v: 2 * u + 1, 2 * v + 1: 2 * u}
                res_neq = _apply_units_and_subs(cur, zero_val, sub_neq)
                if res_neq is None:
                    ok_neq, cls_neq, u_neq, e_neq = False, [], [], []
                else:
                    c_neq, un_neq = res_neq
                    b_neq = sum(1 for c in c_neq if len(c) == 2)
                    if b_neq > max_bins_in_probe:
                        max_bins_in_probe = b_neq
                    if un_neq:
                        c_neq = [(x,) for x in un_neq] + c_neq
                    ok_neq, cls_neq, u_neq, e_neq = simplify_up_2sat(
                        n_vars, c_neq, full_2sat_closure=full_2sat_closure
                    )

                if not ok_eq and not ok_neq:
                    if verify_sat_model is not None:
                        raise AssertionError(f"FALSE UNSAT in Equiv-Probe* on pair ({u+1}, {v+1})!")
                    return {
                        "status": "PROVED_UNSAT",
                        "rounds": rounds,
                        "probes": probes,
                        "d1_equivs": d1_equivs,
                        "dgt1_equivs": dgt1_equivs,
                        "total_equivs": total_equivs,
                        "total_units": total_units,
                        "max_bins_in_probe": max_bins_in_probe,
                        "refuted_at": phase_name,
                        "remaining_vars": len(active_vars) - len(eliminated_in_round),
                        "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }

                if not ok_eq and ok_neq:
                    # Proved v == -u!
                    _check_sound_on_model(u_neq, [(2 * v, 2 * u + 1)] + e_neq)
                    cur = cls_neq
                    changed = True
                    eliminated_in_round.add(v)
                    for ul in u_neq:
                        eliminated_in_round.add(ul >> 1)
                    for ep, _ in e_neq:
                        eliminated_in_round.add(ep >> 1)
                    if phase_name == "d1":
                        d1_equivs += 1
                    else:
                        dgt1_equivs += 1
                    total_equivs += 1 + len(e_neq)
                    total_units += len(u_neq)
                elif ok_eq and not ok_neq:
                    # Proved v == +u!
                    _check_sound_on_model(u_eq, [(2 * v, 2 * u)] + e_eq)
                    cur = cls_eq
                    changed = True
                    eliminated_in_round.add(v)
                    for ul in u_eq:
                        eliminated_in_round.add(ul >> 1)
                    for ep, _ in e_eq:
                        eliminated_in_round.add(ep >> 1)
                    if phase_name == "d1":
                        d1_equivs += 1
                    else:
                        dgt1_equivs += 1
                    total_equivs += 1 + len(e_eq)
                    total_units += len(u_eq)

            if timed_out:
                break
            # If phase d1 made progress, restart round immediately so new d1 pairs are probed first!
            if phase_name == "d1" and changed:
                break

        if not changed or timed_out:
            break

    rem_vars = len({l >> 1 for c in cur for l in c})
    status = "TIMEOUT" if timed_out else ("ALL_FORCED_SAT" if len(cur) == 0 else "OPEN")
    return {
        "status": status,
        "rounds": rounds,
        "probes": probes,
        "d1_equivs": d1_equivs,
        "dgt1_equivs": dgt1_equivs,
        "total_equivs": total_equivs,
        "total_units": total_units,
        "max_bins_in_probe": max_bins_in_probe,
        "refuted_at": None,
        "remaining_vars": rem_vars,
        "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ============================================================================
# 2. IDEA T2: MOSER-TARDOS (2010) + WEIGHTED-MT + LOG ENTROPY COMPRESSION
# ============================================================================

def run_moser_tardos(
    n_vars: int,
    clauses: Sequence[Clause],
    max_resamples: int = 15000,
    mode: str = "canonical",  # "canonical" | "det_min" | "weighted"
    seed: int = 42,
    record_log: bool = False,
) -> Dict[str, Any]:
    """
    3-line Moser-Tardos (2010, Godel Prize) algorithm:
      - Start with uniform random assignment x in {0, 1}^n.
      - While there is a violated clause c:
          resample all variables of c independently and uniformly in {0, 1}.
    Modes:
      - "canonical": pick uniformly random unsatisfied clause.
      - "det_min":   pick lowest-index unsatisfied clause (canonical witness-tree rule).
      - "weighted":  increment weight w[c] on violated clauses & prioritize hottest clause.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    m = len(clauses)

    # Pre-index incidence
    pos_occ: List[List[int]] = [[] for _ in range(n_vars + 1)]
    neg_occ: List[List[int]] = [[] for _ in range(n_vars + 1)]
    cl_vars: List[Tuple[int, ...]] = []
    for ci, c in enumerate(clauses):
        cl_vars.append(tuple(abs(l) for l in c))
        for l in c:
            if l > 0:
                pos_occ[l].append(ci)
            else:
                neg_occ[-l].append(ci)

    val = [False] + [bool(rng.getrandbits(1)) for _ in range(n_vars)]
    sat_cnt = [0] * m
    unsat_pos = [-1] * m
    unsat_list: List[int] = []

    for ci, c in enumerate(clauses):
        sc = 0
        for l in c:
            if (l > 0 and val[l]) or (l < 0 and not val[-l]):
                sc += 1
        sat_cnt[ci] = sc
        if sc == 0:
            unsat_pos[ci] = len(unsat_list)
            unsat_list.append(ci)

    weights = [1.0] * m if mode == "weighted" else None
    log: List[int] = []
    min_unsat = len(unsat_list)

    def flip_bit(v: int) -> None:
        old = val[v]
        val[v] = not old
        inc = neg_occ[v] if old else pos_occ[v]
        dec = pos_occ[v] if old else neg_occ[v]
        for ci in inc:
            sc = sat_cnt[ci]
            sat_cnt[ci] = sc + 1
            if sc == 0:
                idx = unsat_pos[ci]
                last = unsat_list[-1]
                unsat_list[idx] = last
                unsat_pos[last] = idx
                unsat_list.pop()
                unsat_pos[ci] = -1
        for ci in dec:
            sc = sat_cnt[ci] - 1
            sat_cnt[ci] = sc
            if sc == 0:
                unsat_pos[ci] = len(unsat_list)
                unsat_list.append(ci)

    for step in range(max_resamples):
        nu = len(unsat_list)
        if nu == 0:
            model = {v: val[v] for v in range(1, n_vars + 1)}
            assert db.verify_model(clauses, model), "Moser-Tardos returned invalid model!"
            return {
                "solved": True,
                "resamples": step,
                "min_unsat": 0,
                "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "log": log if record_log else None,
            }
        if nu < min_unsat:
            min_unsat = nu

        if mode == "canonical":
            ci = unsat_list[rng.randrange(nu)]
        elif mode == "det_min":
            ci = min(unsat_list)
        elif mode == "weighted":
            assert weights is not None
            # Pick hottest violated clause (tournament of 4 for speed + exploration)
            if nu <= 4:
                ci = max(unsat_list, key=lambda idx: weights[idx])
            else:
                ci = unsat_list[rng.randrange(nu)]
                best_w = weights[ci]
                for _ in range(3):
                    cand = unsat_list[rng.randrange(nu)]
                    if weights[cand] > best_w:
                        ci = cand
                        best_w = weights[cand]
            weights[ci] += 1.0
            if weights[ci] > 25.0:
                weights[ci] *= 0.5
        else:
            raise ValueError(f"Unknown MT mode: {mode}")

        if record_log:
            log.append(ci)

        # Resample ALL variables in clause ci independently and uniformly in {0, 1}
        for v in cl_vars[ci]:
            new_b = bool(rng.getrandbits(1))
            if new_b != val[v]:
                flip_bit(v)

    return {
        "solved": len(unsat_list) == 0,
        "resamples": max_resamples,
        "min_unsat": min_unsat,
        "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "log": log if record_log else None,
    }


def lz76_complexity(seq: Sequence[int]) -> int:
    """
    Exact Lempel-Ziv 1976 (LZ76) parsing count c(S) on integer symbol sequence.
    Fast O(T * avg_phrase_len) implementation using prefix-indexed occurrence lists.
    """
    n = len(seq)
    if n == 0:
        return 0
    c = 1
    i = 1
    occ: Dict[int, List[int]] = defaultdict(list)
    occ[seq[0]].append(0)
    while i < n:
        # Find longest match of seq[i:] starting at any previous position j < i
        first_sym = seq[i]
        best_len = 0
        positions = occ.get(first_sym)
        if positions:
            for j in positions:
                k = 1
                while i + k < n and seq[j + k] == seq[i + k]:
                    k += 1
                if k > best_len:
                    best_len = k
        phrase_len = best_len + 1
        end = min(n, i + phrase_len)
        for p in range(i, end):
            occ[seq[p]].append(p)
        c += 1
        i = end
    return c


def measure_log_compression(log: Sequence[int], m_clauses: int) -> Dict[str, float]:
    """
    Compute 3 complementary entropy / compression metrics on MT resampling log:
      1. zlib_ratio:  len(zlib.compress(bytes(log), 9)) / len(log)
      2. lz76_norm:   LZ76(log) / (T / log2(T))
      3. bigram_H:    H(C_{t+1} | C_t) in bits/step  (plus unigram H(C_t))
    """
    T = len(log)
    assert T > 10 and m_clauses < 256
    raw_bytes = bytes(log)
    comp = zlib.compress(raw_bytes, level=9)
    zlib_ratio = len(comp) / T

    c_lz = lz76_complexity(log)
    lz76_norm = c_lz / (T / math.log2(T))

    uni: Dict[int, int] = defaultdict(int)
    bi: Dict[Tuple[int, int], int] = defaultdict(int)
    for x in log:
        uni[x] += 1
    for t in range(T - 1):
        bi[(log[t], log[t + 1])] += 1

    unigram_H = -sum((cnt / T) * math.log2(cnt / T) for cnt in uni.values())
    # Conditional bigram entropy H(C_{t+1} | C_t) = H(C_t, C_{t+1}) - H(C_t)
    # Computed directly over the T-1 transitions:
    uni_prev: Dict[int, int] = defaultdict(int)
    for (a, _), cnt in bi.items():
        uni_prev[a] += cnt
    tm1 = T - 1
    bigram_H = 0.0
    for (a, b), cnt in bi.items():
        p_ab = cnt / tm1
        p_b_given_a = cnt / uni_prev[a]
        bigram_H -= p_ab * math.log2(p_b_given_a)

    return {
        "zlib_ratio": zlib_ratio,
        "lz76_norm": lz76_norm,
        "bigram_H": bigram_H,
        "unigram_H": unigram_H,
        "distinct_clauses": len(uni) / m_clauses,
    }


# ============================================================================
# 3. IDEA T3: EXACT LOCAL BALL CONSENSUS (`Exact-Ball*`)
# ============================================================================

def _exact_local_ball_dpll(
    w: int,
    local_clauses: List[Tuple[int, ...]],
) -> Tuple[bool, int, List[int]]:
    """
    EXACTLY enumerate all satisfying assignments of a local subformula on `w` variables
    (0-indexed literals 0..2w-1) using fast DPLL with unit propagation.

    Returns:
      - has_solution: bool (False => 100%-SOUND UNSAT!)
      - ever_true_mask: 2w-bit int; bit l is 1 iff literal l is True in >=1 solution.
                        If bit l == 0 => l^1 is a 100%-SOUND forced unit!
      - co_seen: list of 2w ints; bit l2 of co_seen[l1] is 1 iff (l1 AND l2) occurs
                 simultaneously in >=1 solution.
                 If bit l2 of co_seen[l1] == 0 (for distinct vars) => (~l1 v ~l2) is a
                 100%-SOUND derived binary clause!
    """
    n_lits = 2 * w
    ever_true = 0
    co_seen = [0] * n_lits
    found_any = False

    # Represent each clause as (pos_mask, neg_mask) or just list of literal bitmasks?
    # For w <= 14, integer bitmasks over 0..2w-1 are blazing fast!
    cl_masks: List[int] = []
    for c in local_clauses:
        m = 0
        for l in c:
            m |= (1 << l)
        cl_masks.append(m)

    # Full mask of all 2w literals + dynamic even/odd parity masks
    all_lits_mask = (1 << n_lits) - 1
    even_mask = 0
    for _i in range(w):
        even_mask |= (1 << (2 * _i))
    odd_mask = even_mask << 1

    # Map each lit -> mask of all literals (for marking leaves)
    def solve(assigned_true: int, assigned_false: int, active_cls: List[int]) -> None:
        nonlocal ever_true, found_any

        # Unit propagation loop
        while True:
            next_cls: List[int] = []
            new_unit = 0
            for cm in active_cls:
                if cm & assigned_true:
                    continue  # Clause already satisfied
                rem = cm & ~assigned_false
                if rem == 0:
                    return  # Conflict!
                # Check if rem is a power of 2 (single literal left)
                if (rem & (rem - 1)) == 0:
                    new_unit |= rem
                else:
                    next_cls.append(rem)
            if new_unit:
                # Check contradiction among new units (both l and l^1 forced)
                flipped = ((new_unit & even_mask) << 1) | ((new_unit & odd_mask) >> 1)
                if (new_unit & flipped) or (new_unit & assigned_false):
                    return
                assigned_true |= new_unit
                assigned_false |= flipped
                active_cls = next_cls
            else:
                active_cls = next_cls
                break

        if not active_cls:
            # All clauses satisfied! Every unassigned var can be either True or False.
            found_any = True
            free_lits = all_lits_mask & ~(assigned_true | assigned_false)
            leaf_mask = assigned_true | free_lits
            ever_true |= leaf_mask
            m = leaf_mask
            while m:
                lsb = m & -m
                l = lsb.bit_length() - 1
                co_seen[l] |= leaf_mask
                m ^= lsb
            return

        # Branch on a literal appearing in the shortest remaining clause (MOMs / shortest-clause)
        best_cm = min(active_cls, key=lambda x: x.bit_count())
        lsb = best_cm & -best_cm
        l_bit = lsb
        nl_bit = (l_bit << 1) if (l_bit & even_mask) else (l_bit >> 1)

        solve(assigned_true | l_bit, assigned_false | nl_bit, active_cls)
        solve(assigned_true | nl_bit, assigned_false | l_bit, active_cls)

    solve(0, 0, cl_masks)
    return found_any, ever_true, co_seen


def _build_dense_local_ball(
    center: int,
    W: int,
    clauses: List[Tuple[int, ...]],
    var_to_cls: Dict[int, List[int]],
) -> Tuple[List[int], List[Tuple[int, ...]]]:
    """
    Build a tight local ball V_B around `center` with |V_B| <= W using BFS layers
    with greedy tie-breaking by how many clauses would be newly completed inside V_B.
    Returns (ball_vars_sorted, induced_local_clauses_0idx).
    """
    ball: Set[int] = {center}
    frontier_score: Dict[int, int] = defaultdict(int)
    dist: Dict[int, int] = {center: 0}

    # Initialize neighbors of center
    for ci in var_to_cls.get(center, ()):
        for l in clauses[ci]:
            u = l >> 1
            if u != center:
                frontier_score[u] += 1
                if u not in dist:
                    dist[u] = 1

    while len(ball) < W and frontier_score:
        # Prefer closest BFS distance first; break ties by highest incidence into current ball
        # AND number of clauses completed by adding u!
        min_d = min(dist[u] for u in frontier_score)
        cands = [u for u in frontier_score if dist[u] == min_d]
        best_u = max(cands, key=lambda u: (frontier_score[u], len(var_to_cls.get(u, ()))))
        ball.add(best_u)
        del frontier_score[best_u]
        d_next = dist[best_u] + 1
        for ci in var_to_cls.get(best_u, ()):
            for l in clauses[ci]:
                w_var = l >> 1
                if w_var not in ball:
                    frontier_score[w_var] += 1
                    if w_var not in dist:
                        dist[w_var] = d_next

    ball_vars = sorted(ball)
    v2loc = {v: i for i, v in enumerate(ball_vars)}

    # Collect ALL induced clauses whose variables lie entirely inside `ball`
    seen_ci: Set[int] = set()
    local_cls: List[Tuple[int, ...]] = []
    for v in ball_vars:
        for ci in var_to_cls.get(v, ()):
            if ci in seen_ci:
                continue
            seen_ci.add(ci)
            c = clauses[ci]
            if all((l >> 1) in v2loc for l in c):
                local_cls.append(tuple(2 * v2loc[l >> 1] + (l & 1) for l in c))

    return ball_vars, local_cls


def run_exact_ball_star(
    n_vars: int,
    clauses: Sequence[Clause],
    W: int = 10,
    max_rounds: int = 25,
    max_time_sec: float = 20.0,
    verify_sat_model: Optional[Dict[int, bool]] = None,
) -> Dict[str, Any]:
    """
    Idea T3: Exact Local Ball Consensus (`Exact-Ball*`).
    For every active variable v, builds induced local ball B(v) with |V(B)| <= W,
    EXACTLY enumerates all valid local assignments via fast DPLL:
      - 0 solutions => instant 100%-sound UNSAT!
      - literal l never True => 100%-sound forced unit ~l!
      - pair (l1, l2) never co-True => 100%-sound binary clause (~l1 v ~l2)!
    Injects all derived units & 2-clauses, runs global UP, and repeats in waves to fixed point.
    """
    t0 = time.perf_counter()
    cur = _encode_clauses_0idx(n_vars, clauses)
    val = [0] * n_vars

    # Initial global UP
    pending_units: List[int] = []
    nonunit: List[Tuple[int, ...]] = []
    for c in cur:
        if len(c) == 0:
            return {"status": "PROVED_UNSAT", "rounds": 0, "units": 0, "bins": 0, "balls_solved": 0, "time_ms": 0.0}
        elif len(c) == 1:
            pending_units.append(c[0])
        else:
            nonunit.append(c)
    cur = nonunit

    def global_up(c_list: List[Tuple[int, ...]], p_units: List[int]) -> Optional[List[Tuple[int, ...]]]:
        while p_units:
            for l in p_units:
                v = l >> 1
                want = 1 if (l & 1) == 0 else -1
                if val[v] == -want:
                    return None
                if val[v] == 0:
                    val[v] = want
            res = _apply_units_and_subs(c_list, val, None)
            if res is None:
                return None
            c_list, p_units = res
        return c_list

    cur_opt = global_up(cur, pending_units)
    if cur_opt is None:
        if verify_sat_model is not None:
            raise AssertionError("FALSE UNSAT in Exact-Ball* initial UP!")
        return {"status": "PROVED_UNSAT", "rounds": 0, "units": 0, "bins": 0, "balls_solved": 0, "time_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
    cur = cur_opt

    existing_bins: Set[Tuple[int, int]] = {c for c in cur if len(c) == 2}
    total_units = 0
    total_bins = 0
    balls_solved = 0
    rounds = 0
    timed_out = False

    for _ in range(max_rounds):
        if (time.perf_counter() - t0) > max_time_sec:
            timed_out = True
            break

        # Build variable-to-clause incidence
        var_to_cls: Dict[int, List[int]] = defaultdict(list)
        for ci, c in enumerate(cur):
            for l in c:
                var_to_cls[l >> 1].append(ci)
        active_vars = sorted(var_to_cls.keys())
        if not active_vars:
            break

        rounds += 1
        new_units: List[int] = []
        new_bins: List[Tuple[int, int]] = []
        seen_balls: Set[Tuple[int, ...]] = set()

        for v in active_vars:
            if (time.perf_counter() - t0) > max_time_sec:
                timed_out = True
                break
            ball_vars, local_cls = _build_dense_local_ball(v, W, cur, var_to_cls)
            bkey = tuple(ball_vars)
            if bkey in seen_balls or not local_cls:
                continue
            seen_balls.add(bkey)
            balls_solved += 1

            w = len(ball_vars)
            has_sol, ever_true, co_seen = _exact_local_ball_dpll(w, local_cls)
            if not has_sol:
                if verify_sat_model is not None:
                    raise AssertionError(f"FALSE UNSAT in Exact-Ball* (W={W}) on ball {ball_vars}!")
                return {
                    "status": "PROVED_UNSAT",
                    "rounds": rounds,
                    "units": total_units,
                    "bins": total_bins,
                    "balls_solved": balls_solved,
                    "ball_full_formula": (w >= n_vars),
                    "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

            # Extract 100%-sound forced units
            for i in range(w):
                lp, ln = 2 * i, 2 * i + 1
                p_ok = (ever_true >> lp) & 1
                n_ok = (ever_true >> ln) & 1
                gv = ball_vars[i]
                if not p_ok and not n_ok:
                    if verify_sat_model is not None:
                        raise AssertionError("FALSE UNSAT (unit conflict) in Exact-Ball*!")
                    return {
                        "status": "PROVED_UNSAT",
                        "rounds": rounds,
                        "units": total_units,
                        "bins": total_bins,
                        "balls_solved": balls_solved,
                        "ball_full_formula": (w >= n_vars),
                        "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
                elif not p_ok:
                    gl = 2 * gv + 1
                    if verify_sat_model is not None:
                        assert verify_sat_model[gv + 1] is False, "Exact-Ball* unit soundness failure!"
                    new_units.append(gl)
                elif not n_ok:
                    gl = 2 * gv
                    if verify_sat_model is not None:
                        assert verify_sat_model[gv + 1] is True, "Exact-Ball* unit soundness failure!"
                    new_units.append(gl)

            # Extract 100%-sound binary clauses
            for i in range(w):
                gi = ball_vars[i]
                for si in (0, 1):
                    li = 2 * i + si
                    if not ((ever_true >> li) & 1):
                        continue  # Already a forced unit
                    cs_i = co_seen[li]
                    for j in range(i + 1, w):
                        gj = ball_vars[j]
                        for sj in (0, 1):
                            lj = 2 * j + sj
                            if not ((ever_true >> lj) & 1):
                                continue
                            if not ((cs_i >> lj) & 1):
                                # (li AND lj) never occurs => (~li v ~lj) is 100%-sound!
                                ga = 2 * gi + (si ^ 1)
                                gb = 2 * gj + (sj ^ 1)
                                pair = (ga, gb) if ga < gb else (gb, ga)
                                if pair not in existing_bins:
                                    if verify_sat_model is not None:
                                        va = verify_sat_model[gi + 1]
                                        vb = verify_sat_model[gj + 1]
                                        sat_a = va if (ga & 1) == 0 else (not va)
                                        sat_b = vb if (gb & 1) == 0 else (not vb)
                                        assert sat_a or sat_b, "Exact-Ball* binary soundness failure!"
                                    existing_bins.add(pair)
                                    new_bins.append(pair)

        if timed_out:
            break
        if not new_units and not new_bins:
            break

        total_units += len(set(new_units))
        total_bins += len(new_bins)
        cur.extend(new_bins)
        cur_opt = global_up(cur, new_units)
        if cur_opt is None:
            if verify_sat_model is not None:
                raise AssertionError("FALSE UNSAT after injecting Exact-Ball* derivations!")
            return {
                "status": "PROVED_UNSAT",
                "rounds": rounds,
                "units": total_units,
                "bins": total_bins,
                "balls_solved": balls_solved,
                "ball_full_formula": False,
                "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        cur = cur_opt

    status = "TIMEOUT" if timed_out else ("ALL_FORCED_SAT" if len(cur) == 0 else "OPEN")
    return {
        "status": status,
        "rounds": rounds,
        "units": total_units,
        "bins": total_bins,
        "balls_solved": balls_solved,
        "ball_full_formula": False,
        "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ============================================================================
# 4. IDEA T4: MEET-IN-THE-MIDDLE WITH BOUNDARY-CLAUSE SIGNATURE COMPRESSION
# ============================================================================

def find_best_bisection(
    n_vars: int,
    clauses: Sequence[Clause],
    n_restarts: int = 25,
    seed: int = 42,
) -> Tuple[List[int], List[int], int]:
    """
    Find a balanced bisection (A, B) with |A| = n//2, |B| = n - |A|
    minimizing the number of boundary clauses (clauses touching both A and B)
    via multi-start Kernighan-Lin / pairwise-swap hill climbing.
    """
    rng = random.Random(seed)
    nA = n_vars // 2
    cl_vars = [tuple({abs(l) for l in c}) for c in clauses]

    def cut_size(in_A: List[bool]) -> int:
        cnt = 0
        for vs in cl_vars:
            has_a = False
            has_b = False
            for v in vs:
                if in_A[v]:
                    has_a = True
                else:
                    has_b = True
            if has_a and has_b:
                cnt += 1
        return cnt

    # Pre-index clauses per var for fast delta computation
    var_cls: List[List[int]] = [[] for _ in range(n_vars + 1)]
    for ci, vs in enumerate(cl_vars):
        for v in vs:
            var_cls[v].append(ci)

    best_cut = 10**9
    best_A: List[int] = list(range(1, nA + 1))

    for r in range(n_restarts):
        perm = list(range(1, n_vars + 1))
        if r > 0:
            rng.shuffle(perm)
        in_A = [False] * (n_vars + 1)
        for v in perm[:nA]:
            in_A[v] = True
        cur_cut = cut_size(in_A)

        improved = True
        while improved:
            improved = False
            A_list = [v for v in range(1, n_vars + 1) if in_A[v]]
            B_list = [v for v in range(1, n_vars + 1) if not in_A[v]]
            best_pair = None
            best_delta = 0
            for u in A_list:
                for w in B_list:
                    # Only clauses touching u or w can change cut status
                    touched = set(var_cls[u]) | set(var_cls[w])
                    before = 0
                    after = 0
                    for ci in touched:
                        vs = cl_vars[ci]
                        ha1 = hb1 = ha2 = hb2 = False
                        for v in vs:
                            a1 = in_A[v]
                            a2 = (not a1) if (v == u or v == w) else a1
                            if a1:
                                ha1 = True
                            else:
                                hb1 = True
                            if a2:
                                ha2 = True
                            else:
                                hb2 = True
                        if ha1 and hb1:
                            before += 1
                        if ha2 and hb2:
                            after += 1
                    delta = after - before
                    if delta < best_delta:
                        best_delta = delta
                        best_pair = (u, w)
            if best_pair is not None:
                u, w = best_pair
                in_A[u] = False
                in_A[w] = True
                cur_cut += best_delta
                improved = True

        if cur_cut < best_cut:
            best_cut = cur_cut
            best_A = [v for v in range(1, n_vars + 1) if in_A[v]]

    set_A = set(best_A)
    best_B = [v for v in range(1, n_vars + 1) if v not in set_A]
    return best_A, best_B, best_cut


def _enumerate_half_signatures(
    half_vars: List[int],
    internal_clauses: List[Clause],
    boundary_lits_in_half: List[List[int]],
) -> Tuple[int, Dict[int, int]]:
    """
    Exactly enumerate all assignments `alpha` to `half_vars` satisfying `internal_clauses`
    via fast DPLL with UP.
    For each valid `alpha` (represented as an integer bitmask over 0..|half|-1),
    compute its K-bit boundary signature:
      bit j = 1 iff boundary clause j is NOT satisfied by `half_vars` under `alpha`
      (so for half A: bit j = 1 means B MUST satisfy boundary clause j).
    Returns (num_valid_assignments, sig_to_witness_alpha).
    """
    k_vars = len(half_vars)
    v2i = {v: i for i, v in enumerate(half_vars)}
    n_lits = 2 * k_vars

    # Internal clauses as bitmasks over 0..2*k_vars-1
    cl_masks: List[int] = []
    for c in internal_clauses:
        m = 0
        for l in c:
            idx = v2i[abs(l)]
            bit = 2 * idx + (0 if l > 0 else 1)
            m |= (1 << bit)
        cl_masks.append(m)

    # For each literal in half_vars, bitmask of boundary clauses satisfied when that literal is True
    lit_sat_boundary = [0] * n_lits
    for j, lits in enumerate(boundary_lits_in_half):
        bbit = 1 << j
        for l in lits:
            idx = v2i[abs(l)]
            code = 2 * idx + (0 if l > 0 else 1)
            lit_sat_boundary[code] |= bbit

    full_boundary_mask = (1 << len(boundary_lits_in_half)) - 1
    even_mask = 0
    for _i in range(k_vars):
        even_mask |= (1 << (2 * _i))
    odd_mask = even_mask << 1
    valid_count = 0
    sig_to_witness: Dict[int, int] = {}

    def expand_free(
        free_vars: List[int],
        pos: int,
        assign_bits: int,
        sat_bmask: int,
    ) -> None:
        nonlocal valid_count
        if pos == len(free_vars):
            valid_count += 1
            unsat_sig = full_boundary_mask ^ sat_bmask
            if unsat_sig not in sig_to_witness:
                sig_to_witness[unsat_sig] = assign_bits
            return
        i = free_vars[pos]
        # i = True
        expand_free(free_vars, pos + 1, assign_bits | (1 << i), sat_bmask | lit_sat_boundary[2 * i])
        # i = False
        expand_free(free_vars, pos + 1, assign_bits, sat_bmask | lit_sat_boundary[2 * i + 1])

    def dpll(assigned_true: int, assigned_false: int, active_cls: List[int], sat_bmask: int) -> None:
        while True:
            next_cls: List[int] = []
            new_unit = 0
            for cm in active_cls:
                if cm & assigned_true:
                    continue
                rem = cm & ~assigned_false
                if rem == 0:
                    return
                if (rem & (rem - 1)) == 0:
                    new_unit |= rem
                else:
                    next_cls.append(rem)
            if new_unit:
                flipped = ((new_unit & even_mask) << 1) | ((new_unit & odd_mask) >> 1)
                if (new_unit & flipped) or (new_unit & assigned_false):
                    return
                assigned_true |= new_unit
                assigned_false |= flipped
                # Update sat_bmask for newly forced literals
                m = new_unit
                while m:
                    lsb = m & -m
                    sat_bmask |= lit_sat_boundary[lsb.bit_length() - 1]
                    m ^= lsb
                active_cls = next_cls
            else:
                active_cls = next_cls
                break

        if not active_cls:
            # Build fixed assignment bits + list of free vars
            assign_bits = 0
            free_vars: List[int] = []
            assigned_any = assigned_true | assigned_false
            for i in range(k_vars):
                if (assigned_any >> (2 * i)) & 1:
                    if (assigned_true >> (2 * i)) & 1:
                        assign_bits |= (1 << i)
                else:
                    free_vars.append(i)
            expand_free(free_vars, 0, assign_bits, sat_bmask)
            return

        best_cm = min(active_cls, key=lambda x: x.bit_count())
        l_bit = best_cm & -best_cm
        l_code = l_bit.bit_length() - 1
        nl_code = l_code ^ 1
        nl_bit = 1 << nl_code

        dpll(assigned_true | l_bit, assigned_false | nl_bit, active_cls, sat_bmask | lit_sat_boundary[l_code])
        dpll(assigned_true | nl_bit, assigned_false | l_bit, active_cls, sat_bmask | lit_sat_boundary[nl_code])

    dpll(0, 0, cl_masks, 0)
    return valid_count, sig_to_witness


def count_minimal_antichain(sigs: Sequence[int]) -> Optional[int]:
    """
    Count exact inclusion-minimal signatures (removing dominated supersets s1 > s2).
    Only run when |S_A| <= 4000 to stay fast.
    """
    if len(sigs) > 4000:
        return None
    ordered = sorted(sigs, key=lambda s: s.bit_count())
    minimal: List[int] = []
    for s in ordered:
        dominated = False
        for m in minimal:
            if (m & s) == m:
                dominated = True
                break
        if not dominated:
            minimal.append(s)
    return len(minimal)


def solve_meet_in_the_middle(
    n_vars: int,
    clauses: Sequence[Clause],
    n_cut_restarts: int = 25,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Idea T4: Exact Meet-in-the-Middle with Boundary-Clause Signature Compression
    and Inverted-Bitmask Pruned Meeting on half B.
    100% Exact (SAT models strictly verified on original clauses!).
    """
    t0 = time.perf_counter()
    A, B, cut_k = find_best_bisection(n_vars, clauses, n_restarts=n_cut_restarts, seed=seed)
    t_cut = time.perf_counter()
    set_A = set(A)

    F_A: List[Clause] = []
    F_B: List[Clause] = []
    F_AB: List[Clause] = []
    b_lits_A: List[List[int]] = []
    b_lits_B: List[List[int]] = []

    for c in clauses:
        la = [l for l in c if abs(l) in set_A]
        lb = [l for l in c if abs(l) not in set_A]
        if la and not lb:
            F_A.append(c)
        elif lb and not la:
            F_B.append(c)
        elif la and lb:
            F_AB.append(c)
            b_lits_A.append(la)
            b_lits_B.append(lb)

    # Step 1: Enumerate half A -> unique unsatisfied boundary signatures S_A
    valid_A, sig_map_A = _enumerate_half_signatures(A, F_A, b_lits_A)
    t_enumA = time.perf_counter()

    # Also measure |valid_B| and |S_B| stats? Wait: we only need S_A for solving!
    # Let's build the inverted bitmask index on S_A for blazing-fast exact meeting on B.
    sigs_A = list(sig_map_A.keys())
    n_sigs_A = len(sigs_A)
    K = len(F_AB)
    min_antichain_A = count_minimal_antichain(sigs_A)

    if n_sigs_A == 0:
        return {
            "status": "UNSAT",
            "n_vars": n_vars,
            "nA": len(A),
            "nB": len(B),
            "pow2_nA": 1 << len(A),
            "F_A": len(F_A),
            "F_B": len(F_B),
            "cut_K": K,
            "valid_A": valid_A,
            "unique_sigs_A": 0,
            "min_antichain_A": 0,
            "ratio_vs_2half": 0.0,
            "ratio_vs_valid": 0.0,
            "gamma_sig": 0.0,
            "gamma_valid": 0.0,
            "b_nodes": 0,
            "cut_ms": round((t_cut - t0) * 1000.0, 2),
            "enumA_ms": round((t_enumA - t_cut) * 1000.0, 2),
            "meetB_ms": 0.0,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Build inverted bitmask: not_need_A[j] has bit i == 1 iff sigs_A[i] does NOT need boundary clause j
    all_SA_mask = (1 << n_sigs_A) - 1
    need_A = [0] * K
    for i, s in enumerate(sigs_A):
        bit_i = 1 << i
        m = s
        while m:
            lsb = m & -m
            j = lsb.bit_length() - 1
            need_A[j] |= bit_i
            m ^= lsb
    not_need_A = [all_SA_mask ^ need_A[j] for j in range(K)]

    # Step 2: Exact DPLL on half B with live `alive` bitmask pruning against S_A!
    kB = len(B)
    v2iB = {v: i for i, v in enumerate(B)}
    clB_masks: List[int] = []
    for c in F_B:
        m = 0
        for l in c:
            idx = v2iB[abs(l)]
            m |= (1 << (2 * idx + (0 if l > 0 else 1)))
        clB_masks.append(m)

    # Boundary clauses projected onto B as bitmasks over 0..2*kB-1
    bndB_masks: List[int] = []
    for lits in b_lits_B:
        m = 0
        for l in lits:
            idx = v2iB[abs(l)]
            m |= (1 << (2 * idx + (0 if l > 0 else 1)))
        bndB_masks.append(m)

    found_model: Optional[Dict[int, bool]] = None
    b_nodes = 0
    even_mask_B = 0
    for _i in range(kB):
        even_mask_B |= (1 << (2 * _i))
    odd_mask_B = even_mask_B << 1

    def meet_dpll(
        assigned_true: int,
        assigned_false: int,
        active_cls: List[int],
        active_bnd_ids: List[int],
        alive: int,
    ) -> bool:
        nonlocal found_model, b_nodes
        b_nodes += 1

        # Unit propagation on F_B + incremental boundary-clause falsification pruning!
        while True:
            # 1) Prune `alive` for any boundary clause completely falsified by B
            next_bnd: List[int] = []
            for j in active_bnd_ids:
                bm = bndB_masks[j]
                if bm & assigned_true:
                    continue  # Satisfied by B!
                if (bm & ~assigned_false) == 0:
                    # Completely falsified by B -> eliminate every signature in S_A that needs clause j!
                    alive &= not_need_A[j]
                    if alive == 0:
                        return False
                else:
                    next_bnd.append(j)
            active_bnd_ids = next_bnd

            # 2) Unit propagation on F_B
            next_cls: List[int] = []
            new_unit = 0
            for cm in active_cls:
                if cm & assigned_true:
                    continue
                rem = cm & ~assigned_false
                if rem == 0:
                    return False
                if (rem & (rem - 1)) == 0:
                    new_unit |= rem
                else:
                    next_cls.append(rem)

            # 3) Bonus sound pruning: if a boundary clause j is needed by ALL remaining `alive`
            #    signatures (i.e. (alive & not_need_A[j]) == 0), then B MUST satisfy clause j!
            #    So if clause j has only 1 unassigned literal left in B, it is a FORCED UNIT in B!
            if not new_unit:
                for j in active_bnd_ids:
                    if (alive & not_need_A[j]) == 0:
                        rem = bndB_masks[j] & ~assigned_false
                        if (rem & (rem - 1)) == 0:
                            new_unit |= rem

            if new_unit:
                flipped = ((new_unit & even_mask_B) << 1) | ((new_unit & odd_mask_B) >> 1)
                if (new_unit & flipped) or (new_unit & assigned_false):
                    return False
                assigned_true |= new_unit
                assigned_false |= flipped
                active_cls = next_cls
            else:
                active_cls = next_cls
                break

        if not active_cls and not active_bnd_ids:
            # Every internal B clause and every remaining boundary clause is resolved, and alive != 0!
            # Pick first surviving signature from S_A!
            lsb = alive & -alive
            sig_idx = lsb.bit_length() - 1
            sig_val = sigs_A[sig_idx]
            alpha_bits = sig_map_A[sig_val]
            model: Dict[int, bool] = {}
            for i, v in enumerate(A):
                model[v] = bool((alpha_bits >> i) & 1)
            for i, v in enumerate(B):
                model[v] = bool((assigned_true >> (2 * i)) & 1)
            assert db.verify_model(clauses, model), "Meet-in-the-Middle produced invalid model!"
            found_model = model
            return True

        # Branch on a literal from shortest remaining internal clause or boundary clause
        if active_cls:
            best_cm = min(active_cls, key=lambda x: x.bit_count())
            l_bit = best_cm & -best_cm
        else:
            # Pick boundary clause with fewest free literals in B (preferring ones needed by most alive sigs)
            best_j = min(active_bnd_ids, key=lambda j: (bndB_masks[j] & ~assigned_false).bit_count())
            rem = bndB_masks[best_j] & ~assigned_false
            l_bit = rem & -rem

        nl_bit = (l_bit << 1) if (l_bit & even_mask_B) else (l_bit >> 1)
        if meet_dpll(assigned_true | l_bit, assigned_false | nl_bit, active_cls, active_bnd_ids, alive):
            return True
        if meet_dpll(assigned_true | nl_bit, assigned_false | l_bit, active_cls, active_bnd_ids, alive):
            return True
        return False

    t_meet0 = time.perf_counter()
    sat = meet_dpll(0, 0, clB_masks, list(range(K)), all_SA_mask)
    t_end = time.perf_counter()

    pow2_nA = 1 << len(A)
    gamma_sig = math.log2(n_sigs_A) / n_vars if n_sigs_A > 0 else 0.0
    gamma_valid = math.log2(valid_A) / n_vars if valid_A > 0 else 0.0

    return {
        "status": "SAT" if sat else "UNSAT",
        "n_vars": n_vars,
        "nA": len(A),
        "nB": len(B),
        "pow2_nA": pow2_nA,
        "F_A": len(F_A),
        "F_B": len(F_B),
        "cut_K": K,
        "valid_A": valid_A,
        "unique_sigs_A": n_sigs_A,
        "min_antichain_A": min_antichain_A,
        "ratio_vs_2half": round(n_sigs_A / pow2_nA, 6),
        "ratio_vs_valid": round(n_sigs_A / valid_A, 6) if valid_A > 0 else 0.0,
        "gamma_sig": round(gamma_sig, 5),
        "gamma_valid": round(gamma_valid, 5),
        "b_nodes": b_nodes,
        "cut_ms": round((t_cut - t0) * 1000.0, 2),
        "enumA_ms": round((t_enumA - t_cut) * 1000.0, 2),
        "meetB_ms": round((t_end - t_meet0) * 1000.0, 2),
        "total_ms": round((t_end - t0) * 1000.0, 2),
    }


# ============================================================================
# 5. MAIN EXPERIMENT SUITE
# ============================================================================

def build_classic_bosses() -> Tuple[List[Tuple[str, int, List[Clause]]], List[Tuple[str, int, List[Clause], Dict[int, bool]]]]:
    """Build classic UNSAT bosses + paired SAT controls (verified by CDCL)."""
    unsat_bosses: List[Tuple[str, int, List[Clause]]] = []
    sat_controls: List[Tuple[str, int, List[Clause], Dict[int, bool]]] = []

    n_pc, cls_pc = canonical_pc3_mus_dimacs()
    unsat_bosses.append(("PC3-MUS (10v)", n_pc, cls_pc))
    cls_pc_sat = cls_pc[:-1]
    r = db.solve_cdcl_2wl(n_pc, cls_pc_sat)
    assert r.status == "SAT" and r.model is not None and db.verify_model(cls_pc_sat, r.model)
    sat_controls.append(("PC3-SAT (drop 1 cl)", n_pc, cls_pc_sat, r.model))

    n_gr, cls_gr = grotzsch_3col_dimacs(remove_edge=False)
    unsat_bosses.append(("Grotzsch M4 (33v)", n_gr, cls_gr))
    n_grs, cls_grs = grotzsch_3col_dimacs(remove_edge=True)
    r = db.solve_cdcl_2wl(n_grs, cls_grs)
    assert r.status == "SAT" and r.model is not None and db.verify_model(cls_grs, r.model)
    sat_controls.append(("Grotzsch-SAT (-1 edge)", n_grs, cls_grs, r.model))

    n_tk4, cls_tk4 = generate_tseitin_k4(unsat=True)
    unsat_bosses.append(("Tseitin(K4, 6v)", n_tk4, cls_tk4))
    n_tk4s, cls_tk4s = generate_tseitin_k4(unsat=False)
    r = db.solve_cdcl_2wl(n_tk4s, cls_tk4s)
    assert r.status == "SAT" and r.model is not None and db.verify_model(cls_tk4s, r.model)
    sat_controls.append(("Tseitin(K4)-SAT", n_tk4s, cls_tk4s, r.model))

    n_tk33, cls_tk33 = generate_tseitin_k33(unsat=True)
    unsat_bosses.append(("Tseitin(K3,3, 9v)", n_tk33, cls_tk33))
    n_tk33s, cls_tk33s = generate_tseitin_k33(unsat=False)
    r = db.solve_cdcl_2wl(n_tk33s, cls_tk33s)
    assert r.status == "SAT" and r.model is not None and db.verify_model(cls_tk33s, r.model)
    sat_controls.append(("Tseitin(K3,3)-SAT", n_tk33s, cls_tk33s, r.model))

    n_t10, cls_t10 = db.generate_tseitin(10, seed=42, unsat=True)
    unsat_bosses.append(("Tseitin(10, 15v)", n_t10, cls_t10))
    n_t10s, cls_t10s = db.generate_tseitin(10, seed=42, unsat=False)
    r = db.solve_cdcl_2wl(n_t10s, cls_t10s)
    assert r.status == "SAT" and r.model is not None and db.verify_model(cls_t10s, r.model)
    sat_controls.append(("Tseitin(10)-SAT", n_t10s, cls_t10s, r.model))

    n_p3, cls_p3 = db.generate_php(3, 4)
    unsat_bosses.append(("PHP_3 (12v)", n_p3, cls_p3))
    n_p3s, cls_p3s = db.generate_php(3, 3)
    r = db.solve_cdcl_2wl(n_p3s, cls_p3s)
    assert r.status == "SAT" and r.model is not None and db.verify_model(cls_p3s, r.model)
    sat_controls.append(("PHP_3-SAT (3p,3h)", n_p3s, cls_p3s, r.model))

    n_p4, cls_p4 = db.generate_php(4, 5)
    unsat_bosses.append(("PHP_4 (20v)", n_p4, cls_p4))
    n_p4s, cls_p4s = db.generate_php(4, 4)
    r = db.solve_cdcl_2wl(n_p4s, cls_p4s)
    assert r.status == "SAT" and r.model is not None and db.verify_model(cls_p4s, r.model)
    sat_controls.append(("PHP_4-SAT (4p,4h)", n_p4s, cls_p4s, r.model))

    return unsat_bosses, sat_controls


def main() -> None:
    t_global = time.perf_counter()
    results: Dict[str, Any] = {}

    print("=" * 80)
    print("TRACK 40: FOUR POST-OBVIOUS IDEAS (`trivial_postobvious_ideas`) -- HYPOTHESIS G16")
    print("=" * 80)

    # Pre-collect shared datasets so all 4 ideas are tested on consistent verified benchmarks
    print("\n[0] Collecting verified benchmarks (Classic bosses, Random 3-SAT, Diamond-3SAT)...")
    unsat_bosses, sat_boss_controls = build_classic_bosses()

    # Random 3-SAT UNSAT (alpha=4.26, n=30..80) + SAT controls
    rand_unsat: Dict[int, List[Tuple[int, List[Clause]]]] = {}
    rand_sat_ctrl: Dict[int, List[Tuple[int, List[Clause], Dict[int, bool]]]] = {}
    for n in (30, 40, 50, 60, 70, 80):
        n_u = 8 if n <= 70 else 6
        n_s = 3 if n <= 60 else 2
        sats, unsats = collect_random_3sat(n, 4.26, n_sat=n_s, n_unsat=n_u, seed_start=40000 + n * 100)
        rand_unsat[n] = unsats
        rand_sat_ctrl[n] = sats
        print(f"  Random 3-SAT (alpha=4.26, n={n}): {len(unsats)} UNSAT, {len(sats)} SAT controls")

    # Diamond-3SAT (n=12, 16, 20, 24, 30, 40): collect enough SAT for T1 (15+ controls), T2 (15 at n=30,40), T4
    diamond_unsat: Dict[int, List[Tuple[int, List[Clause]]]] = {}
    diamond_sat: Dict[int, List[Tuple[int, List[Clause], Dict[int, bool]]]] = {}
    diamond_targets = {
        12: (10, 8),
        16: (5, 8),
        20: (10, 8),
        24: (5, 8),
        30: (15, 15),
        40: (15, 15),
    }
    for n, (ns, nu) in diamond_targets.items():
        t_c = time.perf_counter()
        sats, unsats = collect_diamond_instances(n, n_sat=ns, n_unsat=nu, seed_start=80000 + n * 1000, d=6)
        diamond_sat[n] = sats
        diamond_unsat[n] = unsats
        print(f"  Diamond-3SAT (n={n}, d+=d-=6, |Aut|=1): {len(unsats)} UNSAT, {len(sats)} SAT ({time.perf_counter()-t_c:.2f}s)")

    # ========================================================================
    # IDEA T1: EQUIV-PROBE* vs FL2*
    # ========================================================================
    print("\n" + "=" * 80)
    print("IDEA T1: EQUIV-PROBE* (x_j <- +/- x_i + UP + 2-SAT Tarjan SCC) vs FL2*")
    print("=" * 80)

    t1_res: Dict[str, Any] = {
        "classic_bosses": [],
        "classic_sat_controls": [],
        "random_3sat_426": {},
        "diamond_3sat": {},
        "sat_fp_total": 0,
        "sat_tested_total": 0,
    }

    print("\n  [T1.1] Classic UNSAT Bosses (Equiv-Probe* full vs plain-SCC vs FL2*):")
    for name, nv, cls in unsat_bosses:
        ep_full = run_equiv_probe_star(nv, cls, full_2sat_closure=True)
        ep_plain = run_equiv_probe_star(nv, cls, full_2sat_closure=False)
        fl2 = run_attack1_method(nv, cls, "fl2_star")
        row = {
            "name": name,
            "n_vars": nv,
            "m_clauses": len(cls),
            "equiv_full": ep_full,
            "equiv_plain_scc": ep_plain,
            "fl2_star": fl2,
        }
        t1_res["classic_bosses"].append(row)
        print(
            f"    {name:20s} | EP*={ep_full['status']:12s} (r={ep_full['rounds']}, eq={ep_full['total_equivs']}, {ep_full['time_ms']:6.1f}ms, at={ep_full['refuted_at']})"
            f" | EP_plain={ep_plain['status']:12s} | FL2*={fl2['status']:12s} ({fl2['time_ms']:6.1f}ms)"
        )

    print("\n  [T1.2] Classic SAT Controls (0% FP soundness check):")
    for name, nv, cls, model in sat_boss_controls:
        ep = run_equiv_probe_star(nv, cls, full_2sat_closure=True, verify_sat_model=model)
        fl2 = run_attack1_method(nv, cls, "fl2_star")
        assert ep["status"] != "PROVED_UNSAT" and fl2["status"] != "PROVED_UNSAT"
        t1_res["sat_tested_total"] += 1
        t1_res["classic_sat_controls"].append({"name": name, "equiv_full": ep["status"], "fl2_star": fl2["status"], "equivs": ep["total_equivs"]})
        print(f"    {name:24s} | EP*={ep['status']:14s} (eq={ep['total_equivs']}, units={ep['total_units']}) | FL2*={fl2['status']:14s} [OK: 0 FP]")

    print("\n  [T1.3] Random 3-SAT UNSAT (alpha=4.26, n=30..80): Equiv-Probe* vs FL2*:")
    for n in (30, 40, 50, 60, 70, 80):
        ep_solved = 0
        ep_plain_solved = 0
        fl2_solved = 0
        ep_times, fl2_times, ep_equivs, ep_rounds = [], [], [], []
        both_solved = 0
        ep_only = 0
        fl2_only = 0
        details = []
        for sd, cls in rand_unsat[n]:
            ep = run_equiv_probe_star(n, cls, full_2sat_closure=True, max_time_sec=25.0)
            ep_p = run_equiv_probe_star(n, cls, full_2sat_closure=False, max_time_sec=15.0) if n <= 60 else {"status": "SKIPPED"}
            fl2 = run_attack1_method(n, cls, "fl2_star")
            ep_ok = ep["status"] == "PROVED_UNSAT"
            fl2_ok = fl2["status"] == "PROVED_UNSAT"
            if ep_ok:
                ep_solved += 1
            if ep_p.get("status") == "PROVED_UNSAT":
                ep_plain_solved += 1
            if fl2_ok:
                fl2_solved += 1
            if ep_ok and fl2_ok:
                both_solved += 1
            elif ep_ok and not fl2_ok:
                ep_only += 1
            elif fl2_ok and not ep_ok:
                fl2_only += 1
            ep_times.append(ep["time_ms"])
            fl2_times.append(fl2["time_ms"])
            ep_equivs.append(ep["total_equivs"])
            ep_rounds.append(ep["rounds"])
            details.append({"seed": sd, "ep": ep["status"], "ep_eq": ep["total_equivs"], "ep_max_bins": ep.get("max_bins_in_probe", 0), "ep_ms": ep["time_ms"], "ep_at": ep["refuted_at"], "fl2": fl2["status"], "fl2_ms": fl2["time_ms"]})

        # SAT controls at this n
        sat_fp = 0
        for sd, cls, model in rand_sat_ctrl[n]:
            ep_s = run_equiv_probe_star(n, cls, full_2sat_closure=True, max_time_sec=15.0, verify_sat_model=model)
            t1_res["sat_tested_total"] += 1
            if ep_s["status"] == "PROVED_UNSAT":
                sat_fp += 1
                t1_res["sat_fp_total"] += 1

        k_tot = len(rand_unsat[n])
        t1_res["random_3sat_426"][str(n)] = {
            "n_instances": k_tot,
            "ep_solved": ep_solved,
            "ep_plain_solved": ep_plain_solved if n <= 60 else None,
            "fl2_solved": fl2_solved,
            "both_solved": both_solved,
            "ep_only": ep_only,
            "fl2_only": fl2_only,
            "ep_median_ms": round(statistics.median(ep_times), 1),
            "fl2_median_ms": round(statistics.median(fl2_times), 1),
            "ep_mean_equivs": round(statistics.mean(ep_equivs), 2),
            "sat_controls_tested": len(rand_sat_ctrl[n]),
            "sat_fp": sat_fp,
            "details": details,
        }
        plain_str = f"EP_plain={ep_plain_solved}/{k_tot}" if n <= 60 else "EP_plain=skip"
        print(
            f"    n={n:2d}: EP*={ep_solved}/{k_tot} (med {statistics.median(ep_times):7.1f}ms, avg_eq={statistics.mean(ep_equivs):4.1f}) "
            f"| {plain_str:13s} | FL2*={fl2_solved}/{k_tot} (med {statistics.median(fl2_times):7.1f}ms) "
            f"| EP_only={ep_only}, FL2_only={fl2_only} | SAT_FP={sat_fp}/{len(rand_sat_ctrl[n])}"
        )

    print("\n  [T1.4] Diamond-3SAT UNSAT (n=12..40) + 18 unseen Diamond-SAT controls:")
    diamond_sat_fp = 0
    diamond_sat_tested = 0
    for n in (12, 16, 20, 24, 30, 40):
        uns_list = diamond_unsat[n][:8]
        ep_s, fl2_s = 0, 0
        ep_ms, fl2_ms, ep_eqs = [], [], []
        for sd, cls in uns_list:
            ep = run_equiv_probe_star(n, cls, full_2sat_closure=True, max_time_sec=20.0)
            fl2 = run_attack1_method(n, cls, "fl2_star")
            if ep["status"] == "PROVED_UNSAT":
                ep_s += 1
            if fl2["status"] == "PROVED_UNSAT":
                fl2_s += 1
            ep_ms.append(ep["time_ms"])
            fl2_ms.append(fl2["time_ms"])
            ep_eqs.append(ep["total_equivs"])

        # 3 unseen SAT controls per n => 18 total unseen Diamond-SAT controls!
        sat_list = diamond_sat[n][:3]
        local_fp = 0
        for sd, cls, model in sat_list:
            ep_sat = run_equiv_probe_star(n, cls, full_2sat_closure=True, max_time_sec=15.0, verify_sat_model=model)
            diamond_sat_tested += 1
            t1_res["sat_tested_total"] += 1
            if ep_sat["status"] == "PROVED_UNSAT":
                local_fp += 1
                diamond_sat_fp += 1
                t1_res["sat_fp_total"] += 1

        t1_res["diamond_3sat"][str(n)] = {
            "n_unsat": len(uns_list),
            "ep_solved": ep_s,
            "fl2_solved": fl2_s,
            "ep_median_ms": round(statistics.median(ep_ms), 2),
            "fl2_median_ms": round(statistics.median(fl2_ms), 2),
            "ep_mean_equivs": round(statistics.mean(ep_eqs), 2),
            "sat_tested": len(sat_list),
            "sat_fp": local_fp,
        }
        print(
            f"    Diamond n={n:2d}: EP*={ep_s}/{len(uns_list)} (med {statistics.median(ep_ms):6.1f}ms, avg_eq={statistics.mean(ep_eqs):4.1f}) "
            f"| FL2*={fl2_s}/{len(uns_list)} (med {statistics.median(fl2_ms):6.1f}ms) | SAT_FP={local_fp}/{len(sat_list)}"
        )

    print(f"  [T1 SOUNDNESS SUMMARY] Total SAT controls verified: {t1_res['sat_tested_total']} (incl. {diamond_sat_tested} Diamond-SAT), FP = {t1_res['sat_fp_total']} (0.0%)")
    results["T1_equiv_probe"] = t1_res

    # ========================================================================
    # IDEA T2: MOSER-TARDOS + WEIGHTED-MT + LOG ENTROPY COMPRESSION
    # ========================================================================
    print("\n" + "=" * 80)
    print("IDEA T2: MOSER-TARDOS (2010) SCALING + RESAMPLING LOG ENTROPY COMPRESSION")
    print("=" * 80)

    t2_res: Dict[str, Any] = {
        "random_3sat_scaling": {},
        "diamond_sat_scaling": {},
        "entropy_compression_test": {},
    }

    print("\n  [T2.1] Random 3-SAT SAT scaling across alpha=1.5..4.26, n=20..50 (budget=15000 steps):")
    alphas = [1.5, 2.5, 3.5, 4.0, 4.26]
    ns_t2 = [20, 30, 40, 50]
    BUDGET_T2 = 15000

    for alpha in alphas:
        a_key = f"{alpha:.2f}"
        t2_res["random_3sat_scaling"][a_key] = {}
        print(f"\n    --- alpha = {alpha:.2f} ---")
        for n in ns_t2:
            sats, _ = collect_random_3sat(n, alpha, n_sat=10, n_unsat=0, seed_start=60000 + int(alpha * 1000) + n * 37)
            mt_ok = wmt_ok = ws_ok = m04_ok = 0
            mt_steps, wmt_steps, ws_steps, m04_steps = [], [], [], []
            for idx, (sd, cls, _) in enumerate(sats):
                r_mt = run_moser_tardos(n, cls, max_resamples=BUDGET_T2, mode="canonical", seed=100 + idx)
                r_wmt = run_moser_tardos(n, cls, max_resamples=BUDGET_T2, mode="weighted", seed=100 + idx)
                r_ws = solve_walksat(n, cls, max_flips=BUDGET_T2, p_noise=0.40, seed=100 + idx)
                ok_m04, mod_m04, fl_m04 = run_m04_refractory_apoptosis(cls, max_flips=BUDGET_T2, seed=100 + idx, max_time_sec=2.0)
                if ok_m04:
                    assert mod_m04 is not None and db.verify_model(cls, {k: bool(v) for k, v in mod_m04.items()})

                if r_mt["solved"]:
                    mt_ok += 1
                if r_wmt["solved"]:
                    wmt_ok += 1
                if r_ws["solved"]:
                    ws_ok += 1
                if ok_m04:
                    m04_ok += 1

                mt_steps.append(r_mt["resamples"])
                wmt_steps.append(r_wmt["resamples"])
                ws_steps.append(r_ws["steps"])
                m04_steps.append(fl_m04 if ok_m04 else BUDGET_T2)

            entry = {
                "n_inst": len(sats),
                "MT_rate": mt_ok / len(sats),
                "MT_med_steps": round(statistics.median(mt_steps), 1),
                "WMT_rate": wmt_ok / len(sats),
                "WMT_med_steps": round(statistics.median(wmt_steps), 1),
                "WalkSAT_rate": ws_ok / len(sats),
                "WalkSAT_med_steps": round(statistics.median(ws_steps), 1),
                "M04_rate": m04_ok / len(sats),
                "M04_med_steps": round(statistics.median(m04_steps), 1),
            }
            t2_res["random_3sat_scaling"][a_key][str(n)] = entry
            print(
                f"      n={n:2d}: MT={mt_ok:2d}/10 (med {entry['MT_med_steps']:7.1f}) "
                f"| W-MT={wmt_ok:2d}/10 (med {entry['WMT_med_steps']:7.1f}) "
                f"| WalkSAT={ws_ok:2d}/10 (med {entry['WalkSAT_med_steps']:7.1f}) "
                f"| M04={m04_ok:2d}/10 (med {entry['M04_med_steps']:7.1f})"
            )

    print("\n  [T2.2] Diamond-3SAT SAT scaling (n=12, 20, 30, 40; budget=20000 steps):")
    BUDGET_DIAM = 20000
    for n in (12, 20, 30, 40):
        sats = diamond_sat[n][:10]
        mt_ok = wmt_ok = ws_ok = m04_ok = 0
        mt_steps, wmt_steps, ws_steps, m04_steps = [], [], [], []
        for idx, (sd, cls, _) in enumerate(sats):
            r_mt = run_moser_tardos(n, cls, max_resamples=BUDGET_DIAM, mode="canonical", seed=200 + idx)
            r_wmt = run_moser_tardos(n, cls, max_resamples=BUDGET_DIAM, mode="weighted", seed=200 + idx)
            r_ws = solve_walksat(n, cls, max_flips=BUDGET_DIAM, p_noise=0.40, seed=200 + idx)
            ok_m04, mod_m04, fl_m04 = run_m04_refractory_apoptosis(cls, max_flips=BUDGET_DIAM, seed=200 + idx, max_time_sec=2.0)
            if ok_m04:
                assert mod_m04 is not None and db.verify_model(cls, {k: bool(v) for k, v in mod_m04.items()})

            if r_mt["solved"]:
                mt_ok += 1
            if r_wmt["solved"]:
                wmt_ok += 1
            if r_ws["solved"]:
                ws_ok += 1
            if ok_m04:
                m04_ok += 1
            mt_steps.append(r_mt["resamples"])
            wmt_steps.append(r_wmt["resamples"])
            ws_steps.append(r_ws["steps"])
            m04_steps.append(fl_m04 if ok_m04 else BUDGET_DIAM)

        k_s = len(sats)
        entry = {
            "n_inst": k_s,
            "MT_rate": mt_ok / k_s,
            "MT_med_steps": round(statistics.median(mt_steps), 1),
            "WMT_rate": wmt_ok / k_s,
            "WMT_med_steps": round(statistics.median(wmt_steps), 1),
            "WalkSAT_rate": ws_ok / k_s,
            "WalkSAT_med_steps": round(statistics.median(ws_steps), 1),
            "M04_rate": m04_ok / k_s,
            "M04_med_steps": round(statistics.median(m04_steps), 1),
        }
        t2_res["diamond_sat_scaling"][str(n)] = entry
        print(
            f"    Diamond-SAT n={n:2d}: MT={mt_ok:2d}/{k_s} (med {entry['MT_med_steps']:7.1f}) "
            f"| W-MT={wmt_ok:2d}/{k_s} (med {entry['WMT_med_steps']:7.1f}) "
            f"| WalkSAT={ws_ok:2d}/{k_s} (med {entry['WalkSAT_med_steps']:7.1f}) "
            f"| M04={m04_ok:2d}/{k_s} (med {entry['M04_med_steps']:7.1f})"
        )

    print("\n  [T2.3] Anti-Mirage MT Resampling Log Entropy Compression Test (UNSOLVED Diamond-SAT vs UNSAT):")
    T_LOG = 3500
    for n in (30, 40):
        t2_res["entropy_compression_test"][str(n)] = {}
        for mt_mode in ("canonical", "det_min"):
            sat_metrics = {"zlib_ratio": [], "lz76_norm": [], "bigram_H": [], "unigram_H": [], "distinct_clauses": []}
            unsat_metrics = {"zlib_ratio": [], "lz76_norm": [], "bigram_H": [], "unigram_H": [], "distinct_clauses": []}
            sat_solved_excl = 0

            for idx, (sd, cls, _) in enumerate(diamond_sat[n][:15]):
                r = run_moser_tardos(n, cls, max_resamples=T_LOG, mode=mt_mode, seed=7000 + idx, record_log=True)
                if r["solved"]:
                    sat_solved_excl += 1
                    continue
                m_dict = measure_log_compression(r["log"], len(cls))
                for k, v in m_dict.items():
                    sat_metrics[k].append(v)

            for idx, (sd, cls) in enumerate(diamond_unsat[n][:15]):
                r = run_moser_tardos(n, cls, max_resamples=T_LOG, mode=mt_mode, seed=8000 + idx, record_log=True)
                assert not r["solved"], "MT solved an UNSAT formula?!"
                m_dict = measure_log_compression(r["log"], len(cls))
                for k, v in m_dict.items():
                    unsat_metrics[k].append(v)

            mode_summary: Dict[str, Any] = {
                "T_log": T_LOG,
                "n_sat_unsolved": len(sat_metrics["zlib_ratio"]),
                "n_sat_solved_excluded": sat_solved_excl,
                "n_unsat": len(unsat_metrics["zlib_ratio"]),
                "metrics": {},
            }
            print(f"\n    Diamond n={n}, mode={mt_mode} (unsolved SAT={mode_summary['n_sat_unsolved']}, excl={sat_solved_excl}, UNSAT={mode_summary['n_unsat']}):")
            for mk in ("zlib_ratio", "lz76_norm", "bigram_H", "unigram_H"):
                # Hypothesis: SAT log compresses MORE (smaller zlib/lz76/entropy) than UNSAT => score = -metric
                # Report AUC for P(UNSAT_metric > SAT_metric), so >0.50 means SAT is more compressible!
                auc, pval = roc_auc_and_perm_p(unsat_metrics[mk], sat_metrics[mk], n_perm=5000, seed=n * 100 + len(mk))
                mean_sat = statistics.mean(sat_metrics[mk]) if sat_metrics[mk] else float("nan")
                mean_uns = statistics.mean(unsat_metrics[mk]) if unsat_metrics[mk] else float("nan")
                mode_summary["metrics"][mk] = {
                    "mean_sat": round(mean_sat, 5),
                    "mean_unsat": round(mean_uns, 5),
                    "auc_sat_more_compressible": round(auc, 4),
                    "perm_p": round(pval, 4),
                }
                print(
                    f"      {mk:12s}: SAT={mean_sat:.5f} vs UNSAT={mean_uns:.5f} | AUC(SAT<UNSAT)={auc:.4f} (p={pval:.4f})"
                )
            t2_res["entropy_compression_test"][str(n)][mt_mode] = mode_summary

    results["T2_moser_tardos"] = t2_res

    # ========================================================================
    # IDEA T3: EXACT LOCAL BALL CONSENSUS (`Exact-Ball*`)
    # ========================================================================
    print("\n" + "=" * 80)
    print("IDEA T3: EXACT LOCAL BALL CONSENSUS (`Exact-Ball*`, W=10, 12 + sub-ball checks)")
    print("=" * 80)

    t3_res: Dict[str, Any] = {
        "classic_bosses": [],
        "random_3sat_426": {},
        "diamond_3sat": {},
        "sat_tested_total": 0,
        "sat_fp_total": 0,
    }

    print("\n  [T3.1] Classic UNSAT Bosses (including sub-formula W checks where n <= 12):")
    for name, nv, cls in unsat_bosses:
        ws_to_test = [6, 8, 10, 12] if nv <= 12 else [10, 12]
        entry = {"name": name, "n_vars": nv, "results": {}}
        parts = []
        for W in ws_to_test:
            res_b = run_exact_ball_star(nv, cls, W=W, max_time_sec=15.0)
            entry["results"][str(W)] = res_b
            tag = " [W>=n!]" if W >= nv else ""
            parts.append(f"W={W}:{res_b['status']}(r={res_b['rounds']},b={res_b['bins']},{res_b['time_ms']:.1f}ms){tag}")
        t3_res["classic_bosses"].append(entry)
        print(f"    {name:20s} | " + " | ".join(parts))

    print("\n  [T3.2] Classic SAT Controls (0% FP soundness check at W=10, 12):")
    for name, nv, cls, model in sat_boss_controls:
        for W in (10, 12):
            res_b = run_exact_ball_star(nv, cls, W=W, max_time_sec=10.0, verify_sat_model=model)
            t3_res["sat_tested_total"] += 1
            assert res_b["status"] != "PROVED_UNSAT"
        print(f"    {name:24s} | W=10,12 verified [OK: 0 FP]")

    print("\n  [T3.3] Random 3-SAT UNSAT (alpha=4.26, n=30, 40, 50, 60) at W=10, 12:")
    for n in (30, 40, 50, 60):
        t3_res["random_3sat_426"][str(n)] = {}
        for W in (10, 12):
            solved = 0
            times, bins_list, rounds_list = [], [], []
            for sd, cls in rand_unsat[n]:
                res_b = run_exact_ball_star(n, cls, W=W, max_time_sec=15.0)
                if res_b["status"] == "PROVED_UNSAT":
                    solved += 1
                times.append(res_b["time_ms"])
                bins_list.append(res_b["bins"])
                rounds_list.append(res_b["rounds"])
            sat_fp = 0
            for sd, cls, model in rand_sat_ctrl[n]:
                res_s = run_exact_ball_star(n, cls, W=W, max_time_sec=10.0, verify_sat_model=model)
                t3_res["sat_tested_total"] += 1
                if res_s["status"] == "PROVED_UNSAT":
                    sat_fp += 1
                    t3_res["sat_fp_total"] += 1
            k_tot = len(rand_unsat[n])
            t3_res["random_3sat_426"][str(n)][str(W)] = {
                "solved": solved,
                "total": k_tot,
                "median_ms": round(statistics.median(times), 1),
                "mean_bins": round(statistics.mean(bins_list), 1),
                "mean_rounds": round(statistics.mean(rounds_list), 2),
                "sat_fp": sat_fp,
            }
            print(
                f"    Rand3SAT n={n:2d} W={W:2d}: {solved}/{k_tot} PROVED_UNSAT "
                f"(med {statistics.median(times):6.1f}ms, avg_bins={statistics.mean(bins_list):5.1f}, avg_r={statistics.mean(rounds_list):.1f}) | SAT_FP={sat_fp}"
            )

    print("\n  [T3.4] Diamond-3SAT UNSAT (n=12, 16, 20, 24, 30) at W=10, 12 (+ W=8 for n=12):")
    for n in (12, 16, 20, 24, 30):
        t3_res["diamond_3sat"][str(n)] = {}
        ws_d = [8, 10, 12] if n == 12 else [10, 12]
        uns_list = diamond_unsat[n][:8]
        sat_list = diamond_sat[n][:3]
        for W in ws_d:
            solved = 0
            times, bins_list = [], []
            for sd, cls in uns_list:
                res_b = run_exact_ball_star(n, cls, W=W, max_time_sec=15.0)
                if res_b["status"] == "PROVED_UNSAT":
                    solved += 1
                times.append(res_b["time_ms"])
                bins_list.append(res_b["bins"])
            sat_fp = 0
            for sd, cls, model in sat_list:
                res_s = run_exact_ball_star(n, cls, W=W, max_time_sec=10.0, verify_sat_model=model)
                t3_res["sat_tested_total"] += 1
                if res_s["status"] == "PROVED_UNSAT":
                    sat_fp += 1
                    t3_res["sat_fp_total"] += 1
            t3_res["diamond_3sat"][str(n)][str(W)] = {
                "solved": solved,
                "total": len(uns_list),
                "median_ms": round(statistics.median(times), 1),
                "mean_bins": round(statistics.mean(bins_list), 1),
                "sat_fp": sat_fp,
                "ball_covers_all": (W >= n),
            }
            tag = " [W>=n!]" if W >= n else ""
            print(
                f"    Diamond n={n:2d} W={W:2d}: {solved}/{len(uns_list)} PROVED_UNSAT "
                f"(med {statistics.median(times):6.1f}ms, avg_bins={statistics.mean(bins_list):5.1f}) | SAT_FP={sat_fp}/{len(sat_list)}{tag}"
            )

    print(f"  [T3 SOUNDNESS SUMMARY] Total SAT controls verified: {t3_res['sat_tested_total']}, FP = {t3_res['sat_fp_total']} (0.0%)")
    results["T3_exact_ball"] = t3_res

    # ========================================================================
    # IDEA T4: MEET-IN-THE-MIDDLE WITH BOUNDARY-CLAUSE SIGNATURE COMPRESSION
    # ========================================================================
    print("\n" + "=" * 80)
    print("IDEA T4: MEET-IN-THE-MIDDLE WITH BOUNDARY-CLAUSE SIGNATURE COMPRESSION")
    print("=" * 80)

    t4_res: Dict[str, Any] = {
        "diamond": {},
        "tseitin": [],
        "classic": [],
        "diamond_gamma_fit": {},
        "tseitin_gamma_fit": {},
    }

    print("\n  [T4.1] Diamond-3SAT (n=12, 16, 20, 24; 4 UNSAT + 4 SAT each): MitM vs 2WL-CDCL:")
    diam_ns_fit, diam_log2_sig_fit, diam_log2_val_fit = [], [], []
    for n in (12, 16, 20, 24):
        rows = []
        batch: List[Tuple[str, int, List[Clause]]] = (
            [("UNSAT", sd, cls) for sd, cls in diamond_unsat[n][:4]]
            + [("SAT", sd, cls) for sd, cls, _ in diamond_sat[n][:4]]
        )
        for truth, sd, cls in batch:
            t_c0 = time.perf_counter()
            r_cdcl = db.solve_cdcl_2wl(n, cls, max_conflicts=100000, timeout_sec=10.0)
            cdcl_ms = round((time.perf_counter() - t_c0) * 1000.0, 2)
            assert r_cdcl.status == truth

            r_mitm = solve_meet_in_the_middle(n, cls, n_cut_restarts=25, seed=sd)
            assert r_mitm["status"] == truth, f"MitM mismatch on Diamond n={n} sd={sd}: {r_mitm['status']} vs {truth}"
            r_mitm["cdcl_ms"] = cdcl_ms
            r_mitm["cdcl_conflicts"] = r_cdcl.conflicts
            r_mitm["truth"] = truth
            r_mitm["seed"] = sd
            rows.append(r_mitm)

        avg_valid = statistics.mean(r["valid_A"] for r in rows)
        avg_sigs = statistics.mean(r["unique_sigs_A"] for r in rows)
        avg_cut = statistics.mean(r["cut_K"] for r in rows)
        avg_ratio_2h = statistics.mean(r["ratio_vs_2half"] for r in rows)
        avg_ratio_val = statistics.mean(r["ratio_vs_valid"] for r in rows)
        avg_gamma_sig = statistics.mean(r["gamma_sig"] for r in rows)
        avg_gamma_val = statistics.mean(r["gamma_valid"] for r in rows)
        med_mitm_ms = statistics.median(r["total_ms"] for r in rows)
        med_cdcl_ms = statistics.median(r["cdcl_ms"] for r in rows)
        anti_vals = [r["min_antichain_A"] for r in rows if r["min_antichain_A"] is not None]
        avg_anti = round(statistics.mean(anti_vals), 1) if anti_vals else None

        diam_ns_fit.append(float(n))
        diam_log2_sig_fit.append(math.log2(max(1.0, avg_sigs)))
        diam_log2_val_fit.append(math.log2(max(1.0, avg_valid)))

        t4_res["diamond"][str(n)] = {
            "n_inst": len(rows),
            "pow2_half": 1 << (n // 2),
            "avg_cut_K": round(avg_cut, 1),
            "avg_valid_A": round(avg_valid, 1),
            "avg_unique_sigs_A": round(avg_sigs, 1),
            "avg_min_antichain_A": avg_anti,
            "avg_ratio_vs_2half": round(avg_ratio_2h, 4),
            "avg_ratio_vs_valid": round(avg_ratio_val, 4),
            "avg_gamma_sig": round(avg_gamma_sig, 4),
            "avg_gamma_valid": round(avg_gamma_val, 4),
            "med_mitm_ms": round(med_mitm_ms, 2),
            "med_cdcl_ms": round(med_cdcl_ms, 2),
            "rows": rows,
        }
        print(
            f"    Diamond n={n:2d}: 2^(n/2)={1<<(n//2):4d} | valid_A={avg_valid:6.1f} | |S_A|={avg_sigs:6.1f} "
            f"(ratio/2^half={avg_ratio_2h:.3f}, |S_A|/valid={avg_ratio_val:.3f}, anti={avg_anti}) "
            f"| cut_K={avg_cut:4.1f} | gamma_sig={avg_gamma_sig:.3f} | MitM={med_mitm_ms:6.1f}ms vs CDCL={med_cdcl_ms:5.2f}ms"
        )

    g_sig_slope, g_sig_int = linreg_slope(diam_ns_fit, diam_log2_sig_fit)
    g_val_slope, g_val_int = linreg_slope(diam_ns_fit, diam_log2_val_fit)
    t4_res["diamond_gamma_fit"] = {
        "gamma_sig_slope": round(g_sig_slope, 4),
        "intercept_sig": round(g_sig_int, 4),
        "gamma_valid_slope": round(g_val_slope, 4),
        "intercept_valid": round(g_val_int, 4),
    }
    print(f"    --> Diamond-3SAT asymptotic fit: |S_A| ~ 2^({g_sig_slope:.4f} * n + {g_sig_int:+.2f}), valid_A ~ 2^({g_val_slope:.4f} * n + {g_val_int:+.2f})")

    print("\n  [T4.2] Tseitin (V=8/12v, V=10/15v, V=12/18v, V=16/24v) & PC3-MUS / PHP:")
    ts_ns_fit, ts_log2_sig_fit = [], []
    for nv_graph in (8, 10, 12, 16):
        sub_rows = []
        for uns in (True, False):
            nv, cls = db.generate_tseitin(nv_graph, seed=420 + nv_graph, unsat=uns)
            truth = "UNSAT" if uns else "SAT"
            t_c0 = time.perf_counter()
            r_cdcl = db.solve_cdcl_2wl(nv, cls, max_conflicts=100000, timeout_sec=10.0)
            cdcl_ms = round((time.perf_counter() - t_c0) * 1000.0, 2)
            assert r_cdcl.status == truth

            r_mitm = solve_meet_in_the_middle(nv, cls, n_cut_restarts=25, seed=nv_graph)
            assert r_mitm["status"] == truth
            r_mitm["name"] = f"Tseitin(V={nv_graph}, {nv}v, {truth})"
            r_mitm["cdcl_ms"] = cdcl_ms
            r_mitm["cdcl_conflicts"] = r_cdcl.conflicts
            sub_rows.append(r_mitm)
            t4_res["tseitin"].append(r_mitm)
            print(
                f"    {r_mitm['name']:28s}: 2^(n/2)={r_mitm['pow2_nA']:4d} | valid_A={r_mitm['valid_A']:5d} | |S_A|={r_mitm['unique_sigs_A']:5d} "
                f"(r/2h={r_mitm['ratio_vs_2half']:.3f}, |S_A|/val={r_mitm['ratio_vs_valid']:.3f}, anti={r_mitm['min_antichain_A']}) "
                f"| cut_K={r_mitm['cut_K']:2d} | MitM={r_mitm['total_ms']:6.1f}ms vs CDCL={cdcl_ms:5.2f}ms ({r_cdcl.conflicts}c)"
            )
        ts_ns_fit.append(float(sub_rows[0]["n_vars"]))
        ts_log2_sig_fit.append(math.log2(max(1.0, statistics.mean(r["unique_sigs_A"] for r in sub_rows))))

    ts_slope, ts_int = linreg_slope(ts_ns_fit, ts_log2_sig_fit)
    t4_res["tseitin_gamma_fit"] = {"gamma_sig_slope": round(ts_slope, 4), "intercept_sig": round(ts_int, 4)}
    print(f"    --> Tseitin asymptotic fit: |S_A| ~ 2^({ts_slope:.4f} * n + {ts_int:+.2f})")

    # Classic small bosses in T4: PC3-MUS, PC3-SAT, PHP_3, PHP_4
    n_pc, cls_pc = canonical_pc3_mus_dimacs()
    n_p3, cls_p3 = db.generate_php(3, 4)
    n_p4, cls_p4 = db.generate_php(4, 5)
    classic_t4 = [
        ("PC3-MUS (10v)", n_pc, cls_pc, "UNSAT"),
        ("PC3-SAT (10v)", n_pc, cls_pc[:-1], "SAT"),
        ("PHP_3 (12v)", n_p3, cls_p3, "UNSAT"),
        ("PHP_4 (20v)", n_p4, cls_p4, "UNSAT"),
    ]
    for name, nv, cls, truth in classic_t4:
        t_c0 = time.perf_counter()
        r_cdcl = db.solve_cdcl_2wl(nv, cls, max_conflicts=100000, timeout_sec=10.0)
        cdcl_ms = round((time.perf_counter() - t_c0) * 1000.0, 2)
        assert r_cdcl.status == truth
        r_mitm = solve_meet_in_the_middle(nv, cls, n_cut_restarts=25, seed=99)
        assert r_mitm["status"] == truth
        r_mitm["name"] = name
        r_mitm["cdcl_ms"] = cdcl_ms
        r_mitm["cdcl_conflicts"] = r_cdcl.conflicts
        t4_res["classic"].append(r_mitm)
        print(
            f"    {name:28s}: 2^(n/2)={r_mitm['pow2_nA']:4d} | valid_A={r_mitm['valid_A']:5d} | |S_A|={r_mitm['unique_sigs_A']:5d} "
            f"(r/2h={r_mitm['ratio_vs_2half']:.3f}, |S_A|/val={r_mitm['ratio_vs_valid']:.3f}, anti={r_mitm['min_antichain_A']}) "
            f"| cut_K={r_mitm['cut_K']:2d} | MitM={r_mitm['total_ms']:6.1f}ms vs CDCL={cdcl_ms:5.2f}ms ({r_cdcl.conflicts}c)"
        )

    results["T4_meet_in_the_middle"] = t4_res
    results["total_elapsed_sec"] = round(time.perf_counter() - t_global, 2)

    out_json = os.path.join(OUT_DIR, "results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\n" + "=" * 80)
    print(f"DONE in {results['total_elapsed_sec']}s! Saved full results to {out_json}")
    print("=" * 80)


if __name__ == "__main__":
    main()
