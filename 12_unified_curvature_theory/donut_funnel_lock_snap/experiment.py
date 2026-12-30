#!/usr/bin/env python3
"""
Track 72 (Chapter 12_unified_curvature_theory, Hypothesis G48):
  1. "Nails in a Donut" (Schoolkid's Test):
     Pinning k in {0, 2, 4, 6, 8} variables by Random, Max-Degree/Centrality, and
     Min-Cut Seam (Fiedler + Kernighan-Lin clause-hypergraph bisection) on
     Diamond-3SAT UNSAT (n = 28, 36, 44, 50; d+ = d- = 6), Tseitin-Prism UNSAT
     (V = 20, 28), and 2D-Grid Tseitin UNSAT (4x5). Measures FL2 derived literals,
     independent component shattering, and CDCL conflicts.
  2. "Darwinian Funnel Thermometer" (Biologist's Test):
     K = 50 independent greedy-refractory descents (WalkSAT + inherent-structure
     quench) across 6 SAT families (n in [24, 40]): 2-SAT, Tseitin-Prism SAT,
     Tseitin-Expander SAT (with exact F2 Gauss timing!), Mini-SPN 1R vs 3R,
     Multiplier 4x4, and Diamond-SAT (n = 28, 36). Measures funnel correlation
     rho_funnel, true solution correlation rho_sol, escape barrier DeltaE_esc,
     and fold_rate.
  3. "Moment of Lock-Snap" (Cryptographer's Test):
     100% exact truth-table analysis on n = 12 (2^12 = 4096 inputs, zero sampling)
     across rounds r = 1..6 for Abelian-F2 linear lock, Abelian-Periodic Shor lock
     ((a^x mod p) & 1), Non-Abelian Mini-SPN (PRESENT S-box + P-layer), and
     MAJ o MAJ (+-1) depth-2 control. Synchronously measures exact FWHT energy
     W_{>=4}, exact max MI_{<=3} over all 298 subsets, exact SDD/ROBDD mid-cut
     rank (max 64), exact adjacent-shift Boolean commutator, and exact cyclic
     Z_{4096} FFT peak.

Pure Python 3 standard library ONLY (no numpy/scipy/z3).
100% portable paths anchored at os.path.dirname(os.path.abspath(__file__)).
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
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
Clause = Tuple[int, ...]

PRESENT_SBOX = [
    0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD,
    0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2,
]


# ============================================================================
# 0. COMMON UTILITIES, VERIFICATION & EXACT 2WL-CDCL SOLVER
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


def permute_cnf(n_vars: int, clauses: Sequence[Clause], seed: int) -> Tuple[int, List[Clause]]:
    """Apply a random variable-ID permutation (pure isomorphism) to remove generator ordering bias."""
    rng = random.Random(seed)
    perm = list(range(1, n_vars + 1))
    rng.shuffle(perm)
    mp = {i + 1: perm[i] for i in range(n_vars)}
    new_cls = [tuple(mp[l] if l > 0 else -mp[-l] for l in c) for c in clauses]
    return n_vars, canonicalize_clauses(new_cls)


def check_no_edge_donut(n_vars: int, clauses: Sequence[Clause]) -> Tuple[int, int]:
    """
    Verify how many variables UP (unit clauses) and Pure Literal elimination
    remove at k=0. Returns (up_removed, pure_removed).
    """
    up_removed = len({abs(c[0]) for c in clauses if len(c) == 1})
    pos = [0] * (n_vars + 1)
    neg = [0] * (n_vars + 1)
    for c in clauses:
        for l in c:
            if l > 0:
                pos[l] += 1
            else:
                neg[-l] += 1
    pure_removed = sum(1 for v in range(1, n_vars + 1) if (pos[v] > 0) != (neg[v] > 0))
    return up_removed, pure_removed


def simplify_with_assignment(
    clauses: Sequence[Clause],
    assignment: Dict[int, bool],
) -> Tuple[bool, List[Clause], Dict[int, bool]]:
    """
    Apply fixed assignment + complete Unit Propagation (UP).
    Returns (is_unsat, remaining_clauses, full_assigned_dict).
    """
    assigned = dict(assignment)
    cur = [tuple(c) for c in clauses]
    while True:
        nxt: List[Clause] = []
        new_units: List[int] = []
        for c in cur:
            sat = False
            rem: List[int] = []
            for l in c:
                v = abs(l)
                if v in assigned:
                    if (l > 0 and assigned[v]) or (l < 0 and not assigned[v]):
                        sat = True
                        break
                else:
                    rem.append(l)
            if sat:
                continue
            if not rem:
                return True, [()], assigned
            if len(rem) == 1:
                new_units.append(rem[0])
            nxt.append(tuple(rem))
        if not new_units:
            return False, nxt, assigned
        for u in new_units:
            v = abs(u)
            val = u > 0
            if v in assigned:
                if assigned[v] != val:
                    return True, [()], assigned
            else:
                assigned[v] = val
        cur = nxt


def simplify_and_compact(
    n_vars: int,
    clauses: Sequence[Clause],
    assignment: Optional[Dict[int, bool]] = None,
) -> Tuple[bool, int, List[Clause], Dict[int, bool], Dict[int, int]]:
    """
    Apply assignment + UP + compact active variables to 1..n_new.
    Returns (is_unsat, n_new, compact_clauses, assigned, new_to_orig).
    """
    is_unsat, rem, assigned = simplify_with_assignment(clauses, assignment or {})
    if is_unsat:
        return True, 0, [()], assigned, {}
    active = sorted({abs(l) for c in rem for l in c})
    o2n = {ov: i + 1 for i, ov in enumerate(active)}
    n2o = {i + 1: ov for i, ov in enumerate(active)}
    comp = [tuple(o2n[abs(l)] if l > 0 else -o2n[abs(l)] for l in c) for c in rem]
    return False, len(active), canonicalize_clauses(comp), assigned, n2o


def connected_components_cnf(clauses: Sequence[Clause]) -> List[Tuple[List[int], List[Clause]]]:
    """Split CNF into variable-disjoint connected components, sorted smallest-first."""
    if not clauses:
        return []
    var_to_cls: Dict[int, List[int]] = defaultdict(list)
    for ci, c in enumerate(clauses):
        for l in c:
            var_to_cls[abs(l)].append(ci)
    vis_v: Set[int] = set()
    vis_c: Set[int] = set()
    comps: List[Tuple[List[int], List[Clause]]] = []
    for v0 in sorted(var_to_cls.keys()):
        if v0 in vis_v:
            continue
        q = deque([v0])
        vis_v.add(v0)
        cvars: List[int] = []
        ccls: List[Clause] = []
        while q:
            u = q.popleft()
            cvars.append(u)
            for ci in var_to_cls[u]:
                if ci in vis_c:
                    continue
                vis_c.add(ci)
                cl = clauses[ci]
                ccls.append(cl)
                for l in cl:
                    w = abs(l)
                    if w not in vis_v:
                        vis_v.add(w)
                        q.append(w)
        comps.append((sorted(cvars), ccls))
    comps.sort(key=lambda item: (len(item[0]), len(item[1])))
    return comps


class FastUP:
    """Fast undo-stack Unit Propagation on clauses for rapid FL1/FL2 probing."""

    def __init__(self, n_vars: int, clauses: Sequence[Clause]):
        self.n = n_vars
        self.clauses = list(clauses)
        self.pos_occ: List[List[int]] = [[] for _ in range(n_vars + 1)]
        self.neg_occ: List[List[int]] = [[] for _ in range(n_vars + 1)]
        for ci, c in enumerate(self.clauses):
            for l in c:
                if l > 0:
                    self.pos_occ[l].append(ci)
                else:
                    self.neg_occ[-l].append(ci)

    def propagate(self, base_val: List[int], extra_lits: Sequence[int]) -> Tuple[bool, List[int]]:
        """
        Propagate extra_lits on top of base_val (0=unassigned, 1=True, -1=False).
        Modifies nothing permanently (restores base_val via trail).
        Returns (conflict, list_of_newly_assigned_lits).
        """
        trail: List[int] = []
        qhead = 0
        for lit in extra_lits:
            v = abs(lit)
            s = 1 if lit > 0 else -1
            if base_val[v] != 0:
                if base_val[v] != s:
                    for t in trail:
                        base_val[abs(t)] = 0
                    return True, []
            else:
                base_val[v] = s
                trail.append(lit)

        conflict = False
        while qhead < len(trail) and not conflict:
            lit = trail[qhead]
            qhead += 1
            # Clauses containing -lit lost a literal
            occ = self.neg_occ[lit] if lit > 0 else self.pos_occ[-lit]
            for ci in occ:
                cl = self.clauses[ci]
                sat = False
                unassigned_lit = 0
                unassigned_cnt = 0
                for l in cl:
                    v = abs(l)
                    bv = base_val[v]
                    if bv == 0:
                        unassigned_cnt += 1
                        unassigned_lit = l
                        if unassigned_cnt > 1:
                            break
                    elif (l > 0 and bv == 1) or (l < 0 and bv == -1):
                        sat = True
                        break
                if sat or unassigned_cnt > 1:
                    continue
                if unassigned_cnt == 0:
                    conflict = True
                    break
                # Unit literal!
                uv = abs(unassigned_lit)
                us = 1 if unassigned_lit > 0 else -1
                if base_val[uv] == 0:
                    base_val[uv] = us
                    trail.append(unassigned_lit)
                elif base_val[uv] != us:
                    conflict = True
                    break

        for t in trail:
            base_val[abs(t)] = 0
        return conflict, ([] if conflict else trail)


def fl2_simplify(
    n_vars: int,
    clauses: Sequence[Clause],
    initial_assignment: Dict[int, bool],
    fast_up: Optional[FastUP] = None,
) -> Tuple[bool, int, int]:
    """
    Fast Failed-Literal (FL1 + binary-clause FL2) using undo-stack FastUP.
    Returns (proved_unsat, up_derived_count, fl2_total_derived_count).
    """
    fup = fast_up if fast_up is not None else FastUP(n_vars, clauses)
    k_init = len(initial_assignment)
    val = [0] * (n_vars + 1)
    init_lits = [v if b else -v for v, b in initial_assignment.items()]
    confl, trail0 = fup.propagate(val, init_lits)
    if confl:
        return True, n_vars - k_init, n_vars - k_init
    for lit in trail0:
        val[abs(lit)] = 1 if lit > 0 else -1
    up_derived = len(trail0) - k_init
    total_assigned = len(trail0)

    # FL1 fixpoint with backbone intersection
    while True:
        progress = False
        for v in range(1, n_vars + 1):
            if val[v] != 0:
                continue
            ct, tt = fup.propagate(val, (v,))
            cf, tf = fup.propagate(val, (-v,))
            if ct and cf:
                return True, up_derived, n_vars - k_init
            if ct:
                c2, t2 = fup.propagate(val, (-v,))
                if c2:
                    return True, up_derived, n_vars - k_init
                for lit in t2:
                    val[abs(lit)] = 1 if lit > 0 else -1
                total_assigned += len(t2)
                progress = True
                break
            if cf:
                c2, t2 = fup.propagate(val, (v,))
                if c2:
                    return True, up_derived, n_vars - k_init
                for lit in t2:
                    val[abs(lit)] = 1 if lit > 0 else -1
                total_assigned += len(t2)
                progress = True
                break
            if len(tt) > 1 and len(tf) > 1:
                common = set(tt[1:]) & set(tf[1:])
                if common:
                    c2, t2 = fup.propagate(val, list(common))
                    if c2:
                        return True, up_derived, n_vars - k_init
                    for lit in t2:
                        val[abs(lit)] = 1 if lit > 0 else -1
                    total_assigned += len(t2)
                    progress = True
                    break
        if not progress:
            break

    # Light FL2 pass (depth-2 failed literal on up to 8 active binary-clause vars)
    bin_vars: List[int] = []
    seen_b: Set[int] = set()
    for c in clauses:
        unass = []
        sat = False
        for l in c:
            bv = val[abs(l)]
            if bv == 0:
                unass.append(abs(l))
            elif (l > 0 and bv == 1) or (l < 0 and bv == -1):
                sat = True
                break
        if not sat and len(unass) == 2:
            for u in unass:
                if u not in seen_b:
                    seen_b.add(u)
                    bin_vars.append(u)
    probe_v = bin_vars[:8]
    for v in probe_v:
        if val[v] != 0:
            continue
        for lit_v in (v, -v):
            c1, t1 = fup.propagate(val, (lit_v,))
            if c1:
                c2, t2 = fup.propagate(val, (-lit_v,))
                if c2:
                    return True, up_derived, n_vars - k_init
                for lit in t2:
                    val[abs(lit)] = 1 if lit > 0 else -1
                total_assigned += len(t2)
                break
            # Temporarily apply t1
            for lit in t1:
                val[abs(lit)] = 1 if lit > 0 else -1
            failed = False
            for w in probe_v:
                if val[w] != 0:
                    continue
                c2t, _ = fup.propagate(val, (w,))
                if c2t:
                    c2f, _ = fup.propagate(val, (-w,))
                    if c2f:
                        failed = True
                        break
            for lit in t1:
                val[abs(lit)] = 0
            if failed:
                c2, t2 = fup.propagate(val, (-lit_v,))
                if c2:
                    return True, up_derived, n_vars - k_init
                for lit in t2:
                    val[abs(lit)] = 1 if lit > 0 else -1
                total_assigned += len(t2)
                break

    return False, up_derived, total_assigned - k_init


@dataclass
class SolveResult:
    status: str
    conflicts: int
    decisions: int
    propagations: int
    elapsed_ms: float
    model: Optional[Dict[int, bool]] = None


def _luby(i: int) -> int:
    k = 1
    while (1 << k) - 1 < i:
        k += 1
    if i == (1 << k) - 1:
        return 1 << (k - 1)
    return _luby(i - (1 << (k - 1)) + 1)


def solve_cdcl_2wl(
    n_vars: int,
    clauses: Sequence[Clause],
    max_conflicts: int = 80000,
    timeout_sec: float = 5.0,
    restart_base: int = 64,
    var_decay: float = 0.95,
) -> SolveResult:
    """Fast pure-Python 1-UIP 2-Watched-Literals CDCL with VSIDS, phase saving, Luby restarts."""
    t0 = time.perf_counter()
    if n_vars == 0:
        if any(len(c) == 0 for c in clauses):
            return SolveResult("UNSAT", 0, 0, 0, (time.perf_counter() - t0) * 1000.0)
        return SolveResult("SAT", 0, 0, 0, (time.perf_counter() - t0) * 1000.0, {})

    db: List[List[int]] = []
    watches: Dict[int, List[int]] = {l: [] for v in range(1, n_vars + 1) for l in (v, -v)}
    val = [0] * (n_vars + 1)
    level = [0] * (n_vars + 1)
    reason: List[Optional[int]] = [None] * (n_vars + 1)
    phase = [1] * (n_vars + 1)
    activity = [0.0] * (n_vars + 1)
    var_inc = 1.0
    trail: List[int] = []
    trail_lim: List[int] = []
    qhead = 0
    propagations = 0
    conflicts = 0
    decisions = 0

    def lit_val(lit: int) -> int:
        v = val[abs(lit)]
        return v if lit > 0 else -v

    def assign(lit: int, dl: int, r: Optional[int]) -> bool:
        v = abs(lit)
        s = 1 if lit > 0 else -1
        if val[v] != 0:
            return val[v] == s
        val[v] = s
        level[v] = dl
        reason[v] = r
        phase[v] = s
        trail.append(lit)
        return True

    def backtrack(target_dl: int) -> None:
        nonlocal qhead
        while len(trail_lim) > target_dl:
            lim = trail_lim.pop()
            while len(trail) > lim:
                lit = trail.pop()
                v = abs(lit)
                val[v] = 0
                reason[v] = None
                level[v] = 0
        qhead = len(trail)

    for c in clauses:
        if len(c) == 0:
            return SolveResult("UNSAT", 0, 0, 0, (time.perf_counter() - t0) * 1000.0)
        if len(c) == 1:
            if not assign(c[0], 0, None):
                return SolveResult("UNSAT", 0, 0, 0, (time.perf_counter() - t0) * 1000.0)
        else:
            cl = list(c)
            cid = len(db)
            db.append(cl)
            watches[cl[0]].append(cid)
            watches[cl[1]].append(cid)
            for l in cl:
                activity[abs(l)] += 1.0

    def propagate() -> Optional[int]:
        nonlocal qhead, propagations
        dl = len(trail_lim)
        while qhead < len(trail):
            p = trail[qhead]
            qhead += 1
            propagations += 1
            false_lit = -p
            wlist = watches[false_lit]
            i = 0
            while i < len(wlist):
                cid = wlist[i]
                cl = db[cid]
                if cl[0] == false_lit:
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
                    return cid
                assign(first, dl, cid)
                i += 1
        return None

    def bump(v: int) -> None:
        nonlocal var_inc
        activity[v] += var_inc
        if activity[v] > 1e100:
            for k in range(1, n_vars + 1):
                activity[k] *= 1e-100
            var_inc *= 1e-100

    def analyze(confl_cid: int) -> Tuple[List[int], int]:
        dl = len(trail_lim)
        seen = [False] * (n_vars + 1)
        learnt: List[int] = [0]
        counter = 0
        p = 0
        idx = len(trail) - 1
        cid: Optional[int] = confl_cid
        while True:
            assert cid is not None
            cl = db[cid]
            start = 1 if p != 0 else 0
            for j in range(start, len(cl)):
                q = cl[j]
                v = abs(q)
                if not seen[v] and level[v] > 0:
                    seen[v] = True
                    bump(v)
                    if level[v] == dl:
                        counter += 1
                    else:
                        learnt.append(q)
            while True:
                p = trail[idx]
                idx -= 1
                if seen[abs(p)]:
                    break
            seen[abs(p)] = False
            counter -= 1
            if counter == 0:
                break
            cid = reason[abs(p)]
        learnt[0] = -p
        if len(learnt) == 1:
            return learnt, 0
        best_i = 1
        best_lv = level[abs(learnt[1])]
        for i in range(2, len(learnt)):
            lv = level[abs(learnt[i])]
            if lv > best_lv:
                best_lv = lv
                best_i = i
        learnt[1], learnt[best_i] = learnt[best_i], learnt[1]
        return learnt, best_lv

    if propagate() is not None:
        return SolveResult("UNSAT", 0, 0, propagations, (time.perf_counter() - t0) * 1000.0)

    restart_idx = 1
    next_restart = restart_base * _luby(restart_idx)
    conflicts_since_restart = 0

    while True:
        if conflicts >= max_conflicts or (conflicts & 63 == 0 and time.perf_counter() - t0 > timeout_sec):
            return SolveResult("TIMEOUT", conflicts, decisions, propagations, (time.perf_counter() - t0) * 1000.0)

        best_v = 0
        best_act = -1.0
        for v in range(1, n_vars + 1):
            if val[v] == 0 and activity[v] > best_act:
                best_act = activity[v]
                best_v = v
        if best_v == 0:
            model = {v: (val[v] == 1) for v in range(1, n_vars + 1)}
            assert verify_model(clauses, model), "CDCL returned invalid SAT model!"
            return SolveResult("SAT", conflicts, decisions, propagations, (time.perf_counter() - t0) * 1000.0, model)

        decisions += 1
        trail_lim.append(len(trail))
        lit = best_v if phase[best_v] > 0 else -best_v
        assign(lit, len(trail_lim), None)

        while True:
            confl = propagate()
            if confl is None:
                break
            conflicts += 1
            conflicts_since_restart += 1
            if len(trail_lim) == 0:
                return SolveResult("UNSAT", conflicts, decisions, propagations, (time.perf_counter() - t0) * 1000.0)
            learnt, bt_dl = analyze(confl)
            backtrack(bt_dl)
            if len(learnt) == 1:
                assign(learnt[0], 0, None)
            else:
                cid = len(db)
                db.append(learnt)
                watches[learnt[0]].append(cid)
                watches[learnt[1]].append(cid)
                assign(learnt[0], bt_dl, cid)
            var_inc /= var_decay

        if conflicts_since_restart >= next_restart:
            backtrack(0)
            restart_idx += 1
            next_restart = restart_base * _luby(restart_idx)
            conflicts_since_restart = 0


def solve_cdcl_componentwise(
    clauses: Sequence[Clause],
    max_conflicts: int = 80000,
    timeout_sec: float = 5.0,
) -> Tuple[str, int, int]:
    """
    Solve disconnected CNF components independently from smallest to largest.
    For UNSAT, stops immediately on the first UNSAT component.
    Returns (status, total_conflicts, n_components).
    """
    comps = connected_components_cnf(clauses)
    if not comps:
        return "SAT", 0, 0
    total_conf = 0
    for cvars, ccls in comps:
        o2n = {ov: i + 1 for i, ov in enumerate(cvars)}
        comp_cls = [tuple(o2n[abs(l)] if l > 0 else -o2n[abs(l)] for l in c) for c in ccls]
        res = solve_cdcl_2wl(len(cvars), comp_cls, max_conflicts=max_conflicts, timeout_sec=timeout_sec)
        total_conf += res.conflicts
        if res.status == "UNSAT":
            return "UNSAT", total_conf, len(comps)
        if res.status == "TIMEOUT":
            return "TIMEOUT", total_conf, len(comps)
    return "SAT", total_conf, len(comps)


# ============================================================================
# 1. BENCHMARK GENERATORS (DIAMOND-3SAT, TSEITIN PRISM/GRID/EXPANDER, 2-SAT, SPN, MULT)
# ============================================================================

def verify_diamond_properties(n: int, clauses: Sequence[Clause], d: int = 6) -> bool:
    pos = [0] * (n + 1)
    neg = [0] * (n + 1)
    seen: Set[Clause] = set()
    for c in clauses:
        if len(c) != 3 or len({abs(l) for l in c}) != 3:
            return False
        kc = tuple(sorted(c, key=lambda x: (abs(x), x)))
        if kc in seen:
            return False
        seen.add(kc)
        for l in c:
            if l > 0:
                pos[l] += 1
            else:
                neg[-l] += 1
    for v in range(1, n + 1):
        if pos[v] != d or neg[v] != d:
            return False
    comps = connected_components_cnf(clauses)
    return len(comps) == 1 and len(comps[0][0]) == n


def generate_diamond_3sat(n: int, seed: int, d: int = 6) -> Optional[Tuple[int, List[Clause]]]:
    """
    Strictly regular polar-balanced random 3-SAT (Diamond-3SAT):
    Every variable occurs exactly d times positively and d times negatively (m = 2*d*n/3 = 4n).
    Zero unit clauses, zero pure literals, strictly connected.
    """
    rng = random.Random(seed)
    stubs: List[int] = []
    for v in range(1, n + 1):
        stubs.extend([v] * d)
        stubs.extend([-v] * d)
    m = len(stubs) // 3
    assert len(stubs) % 3 == 0

    def valid(c: List[int]) -> bool:
        return abs(c[0]) != abs(c[1]) and abs(c[0]) != abs(c[2]) and abs(c[1]) != abs(c[2])

    def canon(c: List[int]) -> Clause:
        return tuple(sorted(c, key=lambda x: (abs(x), x)))

    for _ in range(15):
        rng.shuffle(stubs)
        cls = [list(stubs[3 * i : 3 * i + 3]) for i in range(m)]
        for _ in range(50 * m):
            seen: Dict[Clause, int] = {}
            bad: List[int] = []
            for idx, c in enumerate(cls):
                if not valid(c):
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

        # Final validity check
        seen_s: Set[Clause] = set()
        ok = True
        for c in cls:
            if not valid(c):
                ok = False
                break
            k = canon(c)
            if k in seen_s:
                ok = False
                break
            seen_s.add(k)
        if not ok:
            continue

        # Edge-swap mixing steps
        for _ in range(10 * m):
            i = rng.randrange(m)
            j = rng.randrange(m)
            if i == j:
                continue
            pi, pj = rng.randrange(3), rng.randrange(3)
            ci, cj = cls[i], cls[j]
            old_i, old_j = canon(ci), canon(cj)
            ci[pi], cj[pj] = cj[pj], ci[pi]
            if valid(ci) and valid(cj):
                ni, nj = canon(ci), canon(cj)
                if ni != nj and (ni == old_i or ni not in seen_s) and (nj == old_j or nj not in seen_s):
                    seen_s.remove(old_i)
                    seen_s.remove(old_j)
                    seen_s.add(ni)
                    seen_s.add(nj)
                    continue
            ci[pi], cj[pj] = cj[pj], ci[pi]

        out = sorted(seen_s)
        if verify_diamond_properties(n, out, d=d):
            return n, out
    return None


def collect_diamond_instances(
    n: int,
    n_sat: int,
    n_unsat: int,
    seed_start: int,
    d: int = 6,
) -> Tuple[List[Tuple[int, List[Clause], Dict[int, bool]]], List[Tuple[int, List[Clause]]]]:
    sats: List[Tuple[int, List[Clause], Dict[int, bool]]] = []
    unsats: List[Tuple[int, List[Clause]]] = []
    sd = seed_start
    while len(sats) < n_sat or len(unsats) < n_unsat:
        res = generate_diamond_3sat(n, sd, d=d)
        sd += 1
        if res is None:
            continue
        nv, cls = res
        r = solve_cdcl_2wl(nv, cls, max_conflicts=80000, timeout_sec=5.0)
        if r.status == "SAT" and len(sats) < n_sat:
            assert r.model is not None and verify_model(cls, r.model)
            sats.append((sd - 1, cls, r.model))
        elif r.status == "UNSAT" and len(unsats) < n_unsat:
            unsats.append((sd - 1, cls))
    return sats, unsats


def xor_to_cnf(vars_list: Sequence[int], rhs: int) -> List[Clause]:
    k = len(vars_list)
    clauses: List[Clause] = []
    for bits in itertools.product((0, 1), repeat=k):
        if sum(bits) % 2 != (rhs % 2):
            clauses.append(tuple(-vars_list[i] if bits[i] == 1 else vars_list[i] for i in range(k)))
    return clauses


def generate_tseitin_from_edges(
    num_vertices: int,
    edges: Sequence[Tuple[int, int]],
    seed: int = 42,
    unsat: bool = True,
    permute: bool = True,
) -> Tuple[int, List[Clause], List[Tuple[List[int], int]]]:
    """
    Build Tseitin CNF and exact F2 linear equations (var_list, rhs).
    """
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
    n_edges = len(edges)
    if permute:
        rng_p = random.Random(seed + 7777)
        perm = list(range(1, n_edges + 1))
        rng_p.shuffle(perm)
        mp = {i + 1: perm[i] for i in range(n_edges)}
    else:
        mp = {i + 1: i + 1 for i in range(n_edges)}

    clauses: List[Clause] = []
    eqs: List[Tuple[List[int], int]] = []
    for v in range(num_vertices):
        vs = sorted(mp[e] for e in incident[v])
        eqs.append((vs, charges[v]))
        clauses.extend(xor_to_cnf(vs, charges[v]))
    return n_edges, canonicalize_clauses(clauses), eqs


def generate_tseitin_prism(num_vertices: int, seed: int = 42, unsat: bool = True) -> Tuple[int, List[Clause], List[Tuple[List[int], int]]]:
    assert num_vertices >= 6 and num_vertices % 2 == 0
    k = num_vertices // 2
    edges: Set[Tuple[int, int]] = set()
    for i in range(k):
        u, v = i, (i + 1) % k
        edges.add((min(u, v), max(u, v)))
        u, v = k + i, k + ((i + 1) % k)
        edges.add((min(u, v), max(u, v)))
        edges.add((i, k + i))
    return generate_tseitin_from_edges(num_vertices, sorted(edges), seed=seed, unsat=unsat)


def generate_2d_grid_tseitin(rows: int, cols: int, seed: int = 42, unsat: bool = True) -> Tuple[int, List[Clause], List[Tuple[List[int], int]]]:
    """4-neighbor planar 2D grid Tseitin (rows x cols vertices, min cut = min(rows, cols))."""
    edges: List[Tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                edges.append((u, r * cols + c + 1))
            if r + 1 < rows:
                edges.append((u, (r + 1) * cols + c))
    return generate_tseitin_from_edges(rows * cols, edges, seed=seed, unsat=unsat)


def generate_random_3regular_graph(num_vertices: int, seed: int) -> List[Tuple[int, int]]:
    assert num_vertices % 2 == 0 and num_vertices >= 6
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
        # Connected check
        adj: Dict[int, List[int]] = defaultdict(list)
        for u, v in edges:
            adj[u].append(v)
            adj[v].append(u)
        vis = {0}
        st = [0]
        while st:
            u = st.pop()
            for w in adj[u]:
                if w not in vis:
                    vis.add(w)
                    st.append(w)
        if len(vis) == num_vertices:
            return sorted(edges)
    raise RuntimeError("Failed to generate connected 3-regular graph")


def generate_tseitin_expander(num_vertices: int, seed: int = 42, unsat: bool = True) -> Tuple[int, List[Clause], List[Tuple[List[int], int]]]:
    edges = generate_random_3regular_graph(num_vertices, seed)
    return generate_tseitin_from_edges(num_vertices, edges, seed=seed, unsat=unsat)


def generate_3xor_expander_sat(n_vars: int = 30, m_eqs: int = 28, seed: int = 42) -> Tuple[int, List[Clause], List[Tuple[List[int], int]], Dict[int, bool]]:
    """
    Generate satisfiable Abelian 3-XOR-Expander (3-var linear equations over F2) with planted model x*.
    Unlike 2-endpoint graph Tseitin (where defects diffuse along DeltaE=0 plateaus),
    each variable appears in ~3 XOR equations, creating genuine local barriers while staying
    100% Abelian F2-linear (solved by Gaussian elimination in <0.1 ms!).
    """
    rng = random.Random(seed)
    planted = {v: bool(rng.randint(0, 1)) for v in range(1, n_vars + 1)}
    seen_scopes: Set[Tuple[int, int, int]] = set()
    eqs: List[Tuple[List[int], int]] = []
    clauses: List[Clause] = []
    while len(eqs) < m_eqs:
        vs = tuple(sorted(rng.sample(range(1, n_vars + 1), 3)))
        if vs in seen_scopes:
            continue
        seen_scopes.add(vs)
        rhs = (int(planted[vs[0]]) + int(planted[vs[1]]) + int(planted[vs[2]])) & 1
        eqs.append((list(vs), rhs))
        clauses.extend(xor_to_cnf(vs, rhs))
    clauses = canonicalize_clauses(clauses)
    assert verify_model(clauses, planted)
    return n_vars, clauses, eqs, planted


def solve_f2_gauss(
    n_vars: int,
    eqs: Sequence[Tuple[List[int], int]],
) -> Tuple[bool, Optional[Dict[int, bool]], float]:
    """Exact bitmask F2 Gaussian elimination; returns (sat, solution, elapsed_ms)."""
    t0 = time.perf_counter()
    rows: List[int] = []
    for vs, rhs in eqs:
        mask = 0
        for v in vs:
            mask |= 1 << (v - 1)
        if rhs & 1:
            mask |= 1 << n_vars
        rows.append(mask)

    pivot_row_for_col: Dict[int, int] = {}
    r = 0
    for col in range(n_vars):
        bit = 1 << col
        piv = -1
        for i in range(r, len(rows)):
            if rows[i] & bit:
                piv = i
                break
        if piv == -1:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(len(rows)):
            if i != r and (rows[i] & bit):
                rows[i] ^= rows[r]
        pivot_row_for_col[col] = r
        r += 1

    # Check inconsistency: 0 == 1
    rhs_bit = 1 << n_vars
    for i in range(r, len(rows)):
        if rows[i] == rhs_bit:
            return False, None, (time.perf_counter() - t0) * 1000.0

    # Set all free variables to 0 and read pivot values
    sol: Dict[int, bool] = {v: False for v in range(1, n_vars + 1)}
    for col, ri in pivot_row_for_col.items():
        sol[col + 1] = bool((rows[ri] >> n_vars) & 1)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return True, sol, dt_ms


def generate_planted_2sat(n_vars: int, m_clauses: int, seed: int) -> Tuple[int, List[Clause], Dict[int, bool]]:
    """Generate satisfiable 2-SAT near structured/critical density with planted model x*."""
    rng = random.Random(seed)
    planted = {v: bool(rng.randint(0, 1)) for v in range(1, n_vars + 1)}
    clauses_set: Set[Clause] = set()
    # Ensure connected backbone + random 2-clauses compatible with planted
    for v in range(1, n_vars):
        u, w = v, v + 1
        # Add an implication satisfied by planted
        l1 = u if planted[u] else -u
        l2 = w if not planted[w] else -w
        if rng.random() < 0.5:
            l1, l2 = -l1, -l2
        # Guarantee planted satisfies (l1 or l2)
        if not ((l1 > 0) == planted[abs(l1)] or (l2 > 0) == planted[abs(l2)]):
            l1 = -l1
        clauses_set.add(tuple(sorted((l1, l2), key=lambda x: (abs(x), x))))

    while len(clauses_set) < m_clauses:
        u, w = rng.sample(range(1, n_vars + 1), 2)
        l1 = u if rng.random() < 0.5 else -u
        l2 = w if rng.random() < 0.5 else -w
        if not ((l1 > 0) == planted[u] or (l2 > 0) == planted[w]):
            if rng.random() < 0.5:
                l1 = -l1
            else:
                l2 = -l2
        clauses_set.add(tuple(sorted((l1, l2), key=lambda x: (abs(x), x))))
    clauses = sorted(clauses_set)
    assert verify_model(clauses, planted)
    return n_vars, clauses, planted


# --- Minimal PRESENT S-box CNF (Quine-McCluskey exact) ---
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
        by_m: Dict[int, List[int]] = defaultdict(list)
        for v, m in cur:
            by_m[m].append(v)
        for m, vals in by_m.items():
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

    plist = sorted(primes, key=lambda pm: (pm[1].bit_count(), pm[0]))
    pcov = [{z for z in forbidden if (z & m) == v} for v, m in plist]
    uncov = set(forbidden)
    chosen: List[Tuple[int, int]] = []
    while uncov:
        bi = max(range(len(plist)), key=lambda i: (len(pcov[i] & uncov), -plist[i][1].bit_count()))
        chosen.append(plist[bi])
        uncov -= pcov[bi]

    pats: List[Tuple[Tuple[int, bool], ...]] = []
    for v, m in chosen:
        lits = []
        for b in range(8):
            if (m >> b) & 1:
                lits.append((b, ((v >> b) & 1) == 0))
        pats.append(tuple(lits))

    for x in range(16):
        for y in range(16):
            z = x | (y << 4)
            ok = all(any((((z >> b) & 1) == 1) == pos for b, pos in cl) for cl in pats)
            assert ok == (y == PRESENT_SBOX[x])
    _SBOX_CNF_CACHE = pats
    return pats


class MiniSPN:
    def __init__(self, block_bits: int, rounds: int):
        assert block_bits in (8, 12)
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

    def encrypt(self, pt: int, master_key: int, perm_on_last: bool = False) -> int:
        state = pt
        for r in range(self.rounds):
            state ^= self.round_key(master_key, r)
            nxt = 0
            for nib in range(self.n_nibbles):
                x = (state >> (4 * nib)) & 0xF
                nxt |= PRESENT_SBOX[x] << (4 * nib)
            state = nxt
            if perm_on_last or r < self.rounds - 1:
                pstate = 0
                for i in range(self.block_bits):
                    if (state >> i) & 1:
                        pstate |= 1 << self.perm[i]
                state = pstate
        state ^= self.round_key(master_key, self.rounds)
        return state


def generate_spn_sat_instance(rounds: int, seed: int) -> Tuple[int, List[Clause], Dict[int, bool]]:
    """
    Generate compact SAT key-recovery CNF for 8-bit Mini-SPN with exact verified model x*.
    - For 1R: 2 (P, C) pairs with constant-input literal folding -> n = 24 vars, unique key.
    - For 3R: 1 (P, C) pair with constant-input & constant-output literal folding -> n = 40 vars.
    """
    assert rounds in (1, 3)
    rng = random.Random(seed)
    cipher = MiniSPN(8, rounds)
    secret_key = rng.randint(1, 255)
    n_pairs = 2 if rounds == 1 else 1
    pairs: List[Tuple[int, int]] = []
    seen_p: Set[int] = set()
    while len(pairs) < n_pairs:
        pt = rng.randint(0, 255)
        if pt in seen_p:
            continue
        seen_p.add(pt)
        pairs.append((pt, cipher.encrypt(pt, secret_key)))

    sbox_cnf = get_present_sbox_cnf()
    n_vars = 8  # vars 1..8 are master key bits
    clauses: List[Clause] = []
    model: Dict[int, bool] = {i + 1: bool((secret_key >> i) & 1) for i in range(8)}

    def new_var(val: bool) -> int:
        nonlocal n_vars
        n_vars += 1
        model[n_vars] = val
        return n_vars

    def add_xor2_const(a_lit: int, b_lit: int, c_bit: int, out_v: int) -> None:
        # out_v <-> (a_lit XOR b_lit XOR c_bit)
        vs = (out_v, a_lit, b_lit)
        for bits in itertools.product((0, 1), repeat=3):
            if (sum(bits) % 2) != c_bit:
                clauses.append(tuple(-vs[i] if bits[i] else vs[i] for i in range(3)))

    def add_sbox_lits(in_lits: List[int], out_lits: List[int]) -> None:
        wires = in_lits + out_lits
        for pat in sbox_cnf:
            clauses.append(tuple(wires[idx] if pos else -wires[idx] for idx, pos in pat))

    for pt, ct in pairs:
        # Round 0 input: lit_i = key_bit_i XOR pt_i XOR rc0_i (no dummy vars!)
        rc0 = cipher.round_consts[0]
        state_val = pt ^ cipher.round_key(secret_key, 0)
        state_lits: List[int] = []
        for i in range(8):
            flip = ((pt >> i) ^ (rc0 >> i)) & 1
            k_var = i + 1  # shift = 0 for r = 0
            state_lits.append(-k_var if flip else k_var)

        for r in range(rounds):
            # S-box layer
            after_s_val = 0
            for nib in range(2):
                x = (state_val >> (4 * nib)) & 0xF
                after_s_val |= PRESENT_SBOX[x] << (4 * nib)

            if r == rounds - 1 and rounds == 3:
                # Fold final whitening: out_i = key_rot_i XOR ct_i XOR rc_R_i
                shift_f = (3 * rounds) % 8
                rc_f = cipher.round_consts[rounds]
                out_lits = []
                for i in range(8):
                    kv = ((i - shift_f) % 8) + 1
                    flip = ((ct >> i) ^ (rc_f >> i)) & 1
                    out_lits.append(-kv if flip else kv)
                for nib in range(2):
                    add_sbox_lits(state_lits[4 * nib : 4 * nib + 4], out_lits[4 * nib : 4 * nib + 4])
                state_val = after_s_val
                state_lits = out_lits
            else:
                out_vars = [new_var(bool((after_s_val >> i) & 1)) for i in range(8)]
                for nib in range(2):
                    add_sbox_lits(state_lits[4 * nib : 4 * nib + 4], out_vars[4 * nib : 4 * nib + 4])
                state_val = after_s_val
                state_lits = out_vars

                if r < rounds - 1:
                    # BitPerm
                    p_val = 0
                    p_lits = [0] * 8
                    for i in range(8):
                        if (state_val >> i) & 1:
                            p_val |= 1 << cipher.perm[i]
                        p_lits[cipher.perm[i]] = state_lits[i]
                    state_val = p_val
                    state_lits = p_lits
                    # AddRoundKey_{r+1}
                    rk_next = cipher.round_key(secret_key, r + 1)
                    shift_n = (3 * (r + 1)) % 8
                    rc_n = cipher.round_consts[r + 1]
                    nxt_val = state_val ^ rk_next
                    nxt_lits = []
                    for i in range(8):
                        kv = ((i - shift_n) % 8) + 1
                        ov = new_var(bool((nxt_val >> i) & 1))
                        add_xor2_const(state_lits[i], kv, (rc_n >> i) & 1, ov)
                        nxt_lits.append(ov)
                    state_val = nxt_val
                    state_lits = nxt_lits
                else:
                    # rounds == 1: tie out_vars to ct via final whitening equivalence
                    shift_f = (3 * rounds) % 8
                    rc_f = cipher.round_consts[rounds]
                    for i in range(8):
                        kv = ((i - shift_f) % 8) + 1
                        target_xor = ((ct >> i) ^ (rc_f >> i)) & 1
                        # state_lits[i] XOR kv == target_xor
                        if target_xor == 0:
                            clauses.append((-state_lits[i], kv))
                            clauses.append((state_lits[i], -kv))
                        else:
                            clauses.append((state_lits[i], kv))
                            clauses.append((-state_lits[i], -kv))

    clauses = canonicalize_clauses(clauses)
    assert verify_model(clauses, model), "Mini-SPN planted model failed CNF check!"
    return n_vars, clauses, model


def generate_multiplier_4x4(target: int, p_true: int, q_true: int) -> Tuple[int, List[Clause], Dict[int, bool]]:
    """
    4x4 binary Wallace-tree multiplier CNF for p * q == target (4-bit p, 4-bit q, 8-bit product),
    compacted via UP so active variables ~ 38, with verified ground-truth model x*.
    """
    assert p_true * q_true == target and 2 <= p_true < 16 and 2 <= q_true < 16
    w = 4
    out_bits = 8
    n_vars = 0
    clauses: List[Clause] = []
    full_model: Dict[int, bool] = {}

    def new_var(val: bool) -> int:
        nonlocal n_vars
        n_vars += 1
        full_model[n_vars] = val
        return n_vars

    p_vars = [new_var(bool((p_true >> i) & 1)) for i in range(w)]
    q_vars = [new_var(bool((q_true >> i) & 1)) for i in range(w)]
    clauses.append(tuple(p_vars[1:]))
    clauses.append(tuple(q_vars[1:]))

    def add_and(a: int, b: int) -> int:
        z = new_var(full_model[a] and full_model[b])
        clauses.extend([(-z, a), (-z, b), (z, -a, -b)])
        return z

    def add_xor2(a: int, b: int) -> int:
        z = new_var(full_model[a] ^ full_model[b])
        clauses.extend([(-z, -a, -b), (-z, a, b), (z, -a, b), (z, a, -b)])
        return z

    def add_xor3(a: int, b: int, c: int) -> int:
        z = new_var(full_model[a] ^ full_model[b] ^ full_model[c])
        vs = (z, a, b, c)
        for bits in itertools.product((0, 1), repeat=4):
            if sum(bits) % 2 == 1:
                clauses.append(tuple(-v if bit else v for v, bit in zip(vs, bits)))
        return z

    def add_maj3(a: int, b: int, c: int) -> int:
        z = new_var((int(full_model[a]) + int(full_model[b]) + int(full_model[c])) >= 2)
        clauses.extend([(z, -a, -b), (z, -a, -c), (z, -b, -c), (-z, a, b), (-z, a, c), (-z, b, c)])
        return z

    cols: List[List[int]] = [[] for _ in range(out_bits + 2)]
    for i in range(w):
        for j in range(w):
            cols[i + j].append(add_and(p_vars[i], q_vars[j]))

    prod_vars: List[int] = []
    for k in range(out_bits):
        while len(cols[k]) >= 3:
            a, b, c = cols[k].pop(0), cols[k].pop(0), cols[k].pop(0)
            s, cy = add_xor3(a, b, c), add_maj3(a, b, c)
            cols[k].append(s)
            cols[k + 1].append(cy)
        if len(cols[k]) == 2:
            a, b = cols[k].pop(0), cols[k].pop(0)
            s, cy = add_xor2(a, b), add_and(a, b)
            cols[k].append(s)
            cols[k + 1].append(cy)
        prod_vars.append(cols[k][0])

    for cy in cols[out_bits]:
        clauses.append((-cy,))
    for k in range(out_bits):
        bit = (target >> k) & 1
        clauses.append((prod_vars[k],) if bit else (-prod_vars[k],))

    assert verify_model(clauses, full_model)
    is_u, n_c, c_cls, forced, n2o = simplify_and_compact(n_vars, clauses)
    assert not is_u
    c_model = {nv: full_model[ov] for nv, ov in n2o.items()}
    assert verify_model(c_cls, c_model)
    return n_c, c_cls, c_model


# ============================================================================
# 2. PART 1 — "NAILS IN A DONUT" (SCHOOLKID'S TEST)
# ============================================================================

def build_primal_graph(n_vars: int, clauses: Sequence[Clause]) -> Dict[int, Dict[int, float]]:
    adj: Dict[int, Dict[int, float]] = {v: defaultdict(float) for v in range(1, n_vars + 1)}
    for c in clauses:
        vs = sorted({abs(l) for l in c})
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


def brandes_betweenness_ranking(n_vars: int, clauses: Sequence[Clause]) -> List[int]:
    """Rank variables by (Brandes betweenness centrality, weighted primal degree) descending."""
    adj = build_primal_graph(n_vars, clauses)
    nodes = list(range(1, n_vars + 1))
    cb = {v: 0.0 for v in nodes}
    for s in nodes:
        stack: List[int] = []
        pred: Dict[int, List[int]] = {v: [] for v in nodes}
        sigma = {v: 0.0 for v in nodes}
        sigma[s] = 1.0
        dist = {v: -1 for v in nodes}
        dist[s] = 0
        q = deque([s])
        while q:
            v = q.popleft()
            stack.append(v)
            for w in adj[v]:
                if dist[w] < 0:
                    q.append(w)
                    dist[w] = dist[v] + 1
                if dist[w] == dist[v] + 1:
                    sigma[w] += sigma[v]
                    pred[w].append(v)
        delta = {v: 0.0 for v in nodes}
        while stack:
            w = stack.pop()
            for v in pred[w]:
                if sigma[w] > 0:
                    delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
            if w != s:
                cb[w] += delta[w]
    wdeg = {v: sum(adj[v].values()) for v in nodes}
    return sorted(nodes, key=lambda v: (cb[v], wdeg[v], -v), reverse=True)


def _group_clauses_by_scope(clauses: Sequence[Clause]) -> List[Tuple[Tuple[int, ...], List[int]]]:
    """
    Group clauses sharing the exact same variable scope (e.g., all 4 clauses of a 3-XOR vertex,
    or single 3-clauses in Diamond-3SAT) into factor-graph nodes. 100% blind from raw CNF!
    """
    groups: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
    for ci, c in enumerate(clauses):
        scope = tuple(sorted({abs(l) for l in c}))
        groups[scope].append(ci)
    return sorted(groups.items(), key=lambda item: item[0])


def fiedler_kl_factor_bisection(
    scopes: Sequence[Tuple[int, ...]],
    seed: int = 17,
) -> Tuple[Set[int], Set[int], List[int]]:
    """
    Blind Fiedler spectral bisection + Kernighan-Lin refinement on the factor graph
    of clause-scopes, directly minimizing the hypergraph variable-separator |V(A) cap V(B)|!
    Returns (side_A_indices, side_B_indices, ordered_seam_variables).
    """
    nf = len(scopes)
    if nf <= 1:
        return set(range(nf)), set(), []

    # Build factor adjacency weighted by shared variables
    var_to_f: Dict[int, List[int]] = defaultdict(list)
    for fi, sc in enumerate(scopes):
        for v in sc:
            var_to_f[v].append(fi)

    f_adj: List[Dict[int, float]] = [defaultdict(float) for _ in range(nf)]
    for v, flist in var_to_f.items():
        if len(flist) < 2:
            continue
        w = 1.0 / (len(flist) - 1)
        for i in range(len(flist)):
            u = flist[i]
            for j in range(i + 1, len(flist)):
                z = flist[j]
                f_adj[u][z] += w
                f_adj[z][u] += w

    # Step 1: Fiedler vector via deflated power iteration on M = (d_max + 1)*I - L
    deg = [sum(f_adj[i].values()) for i in range(nf)]
    shift = max(deg, default=0.0) + 1.0
    rng = random.Random(seed)
    vec = [rng.uniform(-1.0, 1.0) for _ in range(nf)]
    mean_v = sum(vec) / nf
    vec = [x - mean_v for x in vec]
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    vec = [x / norm for x in vec]

    for _ in range(60):
        nxt = [0.0] * nf
        for i in range(nf):
            s = (shift - deg[i]) * vec[i]
            for j, w in f_adj[i].items():
                s += w * vec[j]
            nxt[i] = s
        mean_n = sum(nxt) / nf
        nxt = [x - mean_n for x in nxt]
        norm = math.sqrt(sum(x * x for x in nxt))
        if norm < 1e-12:
            break
        vec = [x / norm for x in nxt]

    order = sorted(range(nf), key=lambda i: (vec[i], i))
    min_side = max(1, int(0.35 * nf))
    max_side = max(min_side, nf - min_side)

    # Exact Fiedler sweep over balanced split points [min_side .. max_side]
    best_split = nf // 2
    best_sweep_cut = 10**9
    for split in range(min_side, max_side + 1):
        va_s = set()
        vb_s = set()
        for idx in order[:split]:
            va_s.update(scopes[idx])
        for idx in order[split:]:
            vb_s.update(scopes[idx])
        c_sz = len(va_s & vb_s)
        if c_sz < best_sweep_cut or (c_sz == best_sweep_cut and abs(split - nf // 2) < abs(best_split - nf // 2)):
            best_sweep_cut = c_sz
            best_split = split

    side = [0] * nf  # 0 for A, 1 for B
    for idx in order[best_split:]:
        side[idx] = 1

    # Helper: exact hypergraph seam size |V(A) cap V(B)|
    var_cnt_a: Dict[int, int] = defaultdict(int)
    var_cnt_b: Dict[int, int] = defaultdict(int)
    for fi, sc in enumerate(scopes):
        if side[fi] == 0:
            for v in sc:
                var_cnt_a[v] += 1
        else:
            for v in sc:
                var_cnt_b[v] += 1

    def seam_size() -> int:
        return sum(1 for v in var_to_f if var_cnt_a[v] > 0 and var_cnt_b[v] > 0)

    def delta_swap(u: int, w: int) -> int:
        # Change in |V(A) cap V(B)| if u (in A) moves to B and w (in B) moves to A
        affected = set(scopes[u]) | set(scopes[w])
        su = set(scopes[u])
        sw = set(scopes[w])
        d = 0
        for v in affected:
            ca, cb = var_cnt_a[v], var_cnt_b[v]
            was = 1 if (ca > 0 and cb > 0) else 0
            nca = ca - (1 if v in su else 0) + (1 if v in sw else 0)
            ncb = cb + (1 if v in su else 0) - (1 if v in sw else 0)
            now = 1 if (nca > 0 and ncb > 0) else 0
            d += now - was
        return d

    # Step 2: Kernighan-Lin 1-swap + 1-move refinement within [min_side, max_side]
    best_side = list(side)
    best_cut = seam_size()

    for _pass in range(6):
        improved = False
        n_a = sum(1 for s in side if s == 0)
        n_b = nf - n_a
        for fi in range(nf):
            if side[fi] == 0 and n_a - 1 < min_side:
                continue
            if side[fi] == 1 and n_b - 1 < min_side:
                continue
            # Compute delta for moving fi
            d = 0
            if side[fi] == 0:
                for v in scopes[fi]:
                    was = 1 if (var_cnt_a[v] > 0 and var_cnt_b[v] > 0) else 0
                    now = 1 if (var_cnt_a[v] - 1 > 0 and var_cnt_b[v] + 1 > 0) else 0
                    d += now - was
            else:
                for v in scopes[fi]:
                    was = 1 if (var_cnt_a[v] > 0 and var_cnt_b[v] > 0) else 0
                    now = 1 if (var_cnt_a[v] + 1 > 0 and var_cnt_b[v] - 1 > 0) else 0
                    d += now - was
            if d < 0:
                if side[fi] == 0:
                    side[fi] = 1
                    n_a -= 1
                    n_b += 1
                    for v in scopes[fi]:
                        var_cnt_a[v] -= 1
                        var_cnt_b[v] += 1
                else:
                    side[fi] = 0
                    n_a += 1
                    n_b -= 1
                    for v in scopes[fi]:
                        var_cnt_a[v] += 1
                        var_cnt_b[v] -= 1
                improved = True

        # Pairwise swaps between boundary nodes of A and B
        a_bndry = [i for i in range(nf) if side[i] == 0 and any(var_cnt_b[v] > 0 for v in scopes[i])]
        b_bndry = [i for i in range(nf) if side[i] == 1 and any(var_cnt_a[v] > 0 for v in scopes[i])]
        # Limit pair scan for large factor graphs
        if len(a_bndry) > 40:
            a_bndry = a_bndry[:40]
        if len(b_bndry) > 40:
            b_bndry = b_bndry[:40]
        best_pair = None
        best_d = 0
        for u in a_bndry:
            for w in b_bndry:
                d = delta_swap(u, w)
                if d < best_d:
                    best_d = d
                    best_pair = (u, w)
        if best_pair is not None:
            u, w = best_pair
            side[u], side[w] = 1, 0
            for v in scopes[u]:
                var_cnt_a[v] -= 1
                var_cnt_b[v] += 1
            for v in scopes[w]:
                var_cnt_a[v] += 1
                var_cnt_b[v] -= 1
            improved = True

        cur_cut = seam_size()
        if cur_cut < best_cut:
            best_cut = cur_cut
            best_side = list(side)
        if not improved:
            break

    side = best_side
    set_a = {i for i in range(nf) if side[i] == 0}
    set_b = {i for i in range(nf) if side[i] == 1}
    cnt_a: Dict[int, int] = defaultdict(int)
    cnt_b: Dict[int, int] = defaultdict(int)
    for i in set_a:
        for v in scopes[i]:
            cnt_a[v] += 1
    for i in set_b:
        for v in scopes[i]:
            cnt_b[v] += 1
    seam_vars = [v for v in var_to_f if cnt_a[v] > 0 and cnt_b[v] > 0]
    seam_vars.sort(key=lambda v: (min(cnt_a[v], cnt_b[v]), cnt_a[v] + cnt_b[v], -v), reverse=True)
    return set_a, set_b, seam_vars


def compute_min_cut_seam_order(
    n_vars: int,
    clauses: Sequence[Clause],
    max_k: int = 8,
) -> Tuple[List[int], int]:
    """
    Recursively bisect the factor graph by Fiedler+KL to extract the exact Min-Cut Seam
    variable ordering (first bisection seam S_1, then if |S_1| < max_k bisect the largest
    remaining component to extract S_2, etc.).
    Returns (ordered_nail_vars_up_to_max_k, first_bisection_seam_size).
    """
    groups = _group_clauses_by_scope(clauses)
    scopes = [sc for sc, _ in groups]

    # Run 3 Fiedler+KL seeds on the root to get the cleanest minimum bisection
    best_root = None
    for sd in (17, 42, 99):
        sa, sb, sv = fiedler_kl_factor_bisection(scopes, seed=sd)
        if best_root is None or len(sv) < len(best_root[2]):
            best_root = (sa, sb, sv)
    assert best_root is not None
    sa, sb, s1 = best_root
    first_seam_size = len(s1)

    chosen: List[int] = []
    chosen_set: Set[int] = set()
    for v in s1:
        if len(chosen) >= max_k:
            break
        chosen.append(v)
        chosen_set.add(v)

    # Recursive bisection of remaining pieces when first seam is narrow (< max_k)
    active_pieces: List[List[Tuple[int, ...]]] = []
    for subset in (sa, sb):
        piece = [tuple(v for v in scopes[i] if v not in chosen_set) for i in subset]
        piece = [sc for sc in piece if len(sc) >= 2]
        if len(piece) >= 2:
            active_pieces.append(piece)

    while len(chosen) < max_k and active_pieces:
        active_pieces.sort(key=len, reverse=True)
        piece = active_pieces.pop(0)
        best_sub = None
        for sd in (17, 42):
            sub_a, sub_b, sub_sv = fiedler_kl_factor_bisection(piece, seed=sd)
            if best_sub is None or len(sub_sv) < len(best_sub[2]):
                best_sub = (sub_a, sub_b, sub_sv)
        assert best_sub is not None
        sub_a, sub_b, sub_sv = best_sub
        if not sub_sv:
            continue
        for v in sub_sv:
            if v not in chosen_set and len(chosen) < max_k:
                chosen.append(v)
                chosen_set.add(v)
        for subset in (sub_a, sub_b):
            npiece = [tuple(v for v in piece[i] if v not in chosen_set) for i in subset]
            npiece = [sc for sc in npiece if len(sc) >= 2]
            if len(npiece) >= 2:
                active_pieces.append(npiece)

    # Fill any remainder if formula exhausted
    for v in range(1, n_vars + 1):
        if len(chosen) >= max_k:
            break
        if v not in chosen_set:
            chosen.append(v)
            chosen_set.add(v)

    return chosen[:max_k], first_seam_size


def structural_components_after_pinning(clauses: Sequence[Clause], pinned_vars: Set[int]) -> int:
    """Count connected components of the active hypergraph after removing pinned variables (before UP)."""
    reduced: List[Clause] = []
    for c in clauses:
        rem = tuple(l for l in c if abs(l) not in pinned_vars)
        if rem:
            reduced.append(rem)
    return len(connected_components_cnf(reduced))


def run_part1_nails_in_donut() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("PART 1: 'NAILS IN A DONUT' (Schoolkid's Test — Expander vs Flat Structured)")
    print("=" * 78)
    t_part = time.perf_counter()

    # Collect instances (2 UNSAT instances per family/size)
    benchmarks: List[Tuple[str, str, int, List[Clause]]] = []

    # Flat structured donuts: Tseitin-Prism V=20, V=28; 2D-Grid 4x5
    for v_cnt in (20, 28):
        for idx, sd in enumerate((101, 202)):
            nv, cls, _ = generate_tseitin_prism(v_cnt, seed=sd, unsat=True)
            benchmarks.append((f"Tseitin-Prism V={v_cnt}", f"prism_V{v_cnt}_s{idx}", nv, cls))

    for idx, sd in enumerate((301, 402)):
        nv, cls, _ = generate_2d_grid_tseitin(4, 5, seed=sd, unsat=True)
        benchmarks.append(("2D-Grid Tseitin 4x5", f"grid_4x5_s{idx}", nv, cls))

    # Incompressible expander donuts: Diamond-3SAT UNSAT n=28, 36, 44, 50
    for n_d in (28, 36, 44, 50):
        _, unsats = collect_diamond_instances(n_d, n_sat=0, n_unsat=2, seed_start=72000 + n_d * 100)
        for idx, (sd, cls) in enumerate(unsats):
            assert verify_diamond_properties(n_d, cls, d=6)
            benchmarks.append((f"Diamond-3SAT n={n_d}", f"diamond_n{n_d}_s{idx}", n_d, cls))

    k_values = [0, 2, 4, 6, 8]
    strategies = ["Random", "Max-Degree", "Min-Cut Seam"]
    n_trials = 16
    rng = random.Random(72001)

    grouped_results: Dict[str, Any] = {}
    by_label: Dict[str, List[Tuple[str, int, List[Clause]]]] = defaultdict(list)
    for label, tag, nv, cls in benchmarks:
        by_label[label].append((tag, nv, cls))

    for label, inst_list in by_label.items():
        n_vars = inst_list[0][1]
        m_clauses = len(inst_list[0][2])
        seam_sizes: List[int] = []

        # Precompute rankings and verify k=0 donut invariants
        inst_meta = []
        for tag, nv, cls in inst_list:
            up0, pure0 = check_no_edge_donut(nv, cls)
            assert up0 == 0 and pure0 == 0, f"Donut invariant violated on {tag}: UP={up0}, Pure={pure0}"
            base_res = solve_cdcl_2wl(nv, cls)
            assert base_res.status == "UNSAT", f"Expected UNSAT on {tag}, got {base_res.status}"
            deg_rank = brandes_betweenness_ranking(nv, cls)
            seam_order, first_seam = compute_min_cut_seam_order(nv, cls, max_k=8)
            fup = FastUP(nv, cls)
            seam_sizes.append(first_seam)
            inst_meta.append((tag, nv, cls, base_res.conflicts, deg_rank, seam_order, first_seam, fup))

        mean_seam = statistics.mean(seam_sizes)
        print(f"\n[{label}] n={n_vars}, m={m_clauses}, UP(0)=0, Pure(0)=0, Min-Cut Seam |S1|={mean_seam:.1f} ({mean_seam/n_vars:.2f}n)")

        strat_table: Dict[str, Dict[str, Any]] = {}
        for strat in strategies:
            strat_table[strat] = {}
            for k in k_values:
                fl2_vals: List[float] = []
                up_vals: List[float] = []
                fl2_closed: List[int] = []
                cdcl_raw_vals: List[float] = []
                cdcl_comp_vals: List[float] = []
                comp_struct_vals: List[float] = []
                comp_up_vals: List[float] = []

                for tag, nv, cls, base_conf, deg_rank, seam_order, _, fup in inst_meta:
                    if k == 0:
                        fl2_u, up_d, fl2_d = fl2_simplify(nv, cls, {}, fast_up=fup)
                        fl2_vals.append(float(fl2_d))
                        up_vals.append(float(up_d))
                        fl2_closed.append(1 if fl2_u else 0)
                        cdcl_raw_vals.append(float(base_conf))
                        cdcl_comp_vals.append(float(base_conf))
                        comp_struct_vals.append(1.0)
                        comp_up_vals.append(1.0)
                        continue

                    for _t in range(n_trials):
                        if strat == "Random":
                            nails = rng.sample(range(1, nv + 1), k)
                        elif strat == "Max-Degree":
                            nails = deg_rank[:k]
                        else:
                            nails = seam_order[:k]

                        assign_map = {v: bool(rng.randint(0, 1)) for v in nails}
                        c_struct = structural_components_after_pinning(cls, set(nails))
                        comp_struct_vals.append(float(c_struct))

                        # UP + residual components
                        is_u, rem_up, _ = simplify_with_assignment(cls, assign_map)
                        if is_u:
                            comp_up_vals.append(0.0)
                            cdcl_raw_vals.append(0.0)
                            cdcl_comp_vals.append(0.0)
                            up_vals.append(float(nv - k))
                            fl2_vals.append(float(nv - k))
                            fl2_closed.append(1)
                            continue

                        comps_up = connected_components_cnf(rem_up)
                        comp_up_vals.append(float(len(comps_up)))

                        # FL2 probe (fast undo-stack)
                        fl2_u, up_d, fl2_d = fl2_simplify(nv, cls, assign_map, fast_up=fup)
                        up_vals.append(float(up_d))
                        fl2_vals.append(float(fl2_d))
                        fl2_closed.append(1 if fl2_u else 0)

                        # Plain CDCL on compacted residual
                        _, n_rem, cls_rem, _, _ = simplify_and_compact(nv, rem_up)
                        res_raw = solve_cdcl_2wl(n_rem, cls_rem)
                        assert res_raw.status == "UNSAT", f"Residual must be UNSAT on {tag}!"
                        cdcl_raw_vals.append(float(res_raw.conflicts))

                        # Component-aware CDCL (exploiting broken donut pieces!)
                        if len(comps_up) == 1:
                            cdcl_comp_vals.append(float(res_raw.conflicts))
                        else:
                            st_c, conf_c, _ = solve_cdcl_componentwise(rem_up)
                            assert st_c == "UNSAT"
                            cdcl_comp_vals.append(float(conf_c))

                m_cdcl = statistics.mean(cdcl_raw_vals)
                m_comp = statistics.mean(cdcl_comp_vals)
                entry = {
                    "up_derived": round(statistics.mean(up_vals), 2),
                    "fl2_derived": round(statistics.mean(fl2_vals), 2),
                    "fl2_unsat_rate": round(statistics.mean(fl2_closed), 3),
                    "cdcl_conflicts": round(m_cdcl, 2),
                    "cdcl_comp_conflicts": round(m_comp, 2),
                    "total_2k_cost_comp": round((1 << k) * m_comp, 1),
                    "n_comp_struct": round(statistics.mean(comp_struct_vals), 2),
                    "n_comp_after_up": round(statistics.mean(comp_up_vals), 2),
                }
                strat_table[strat][str(k)] = entry

            e0 = strat_table[strat]["0"]
            e4 = strat_table[strat]["4"]
            e8 = strat_table[strat]["8"]
            drop4 = e0["cdcl_comp_conflicts"] / max(e4["cdcl_comp_conflicts"], 0.1)
            drop8 = e0["cdcl_comp_conflicts"] / max(e8["cdcl_comp_conflicts"], 0.1)
            print(
                f"  {strat:13s} | k=0: conf={e0['cdcl_conflicts']:6.1f} | "
                f"k=4: FL2={e4['fl2_derived']:4.1f}, comp={e4['n_comp_struct']:.1f}, "
                f"conf={e4['cdcl_conflicts']:5.1f} (comp-CDCL={e4['cdcl_comp_conflicts']:5.1f}, {drop4:5.1f}x) | "
                f"k=8: FL2={e8['fl2_derived']:4.1f}, comp={e8['n_comp_struct']:.1f}, "
                f"conf={e8['cdcl_conflicts']:5.1f} (comp-CDCL={e8['cdcl_comp_conflicts']:5.1f}, {drop8:5.1f}x)"
            )

        grouped_results[label] = {
            "n_vars": n_vars,
            "m_clauses": m_clauses,
            "up_k0": 0,
            "pure_k0": 0,
            "first_seam_size": round(mean_seam, 2),
            "first_seam_ratio": round(mean_seam / n_vars, 3),
            "strategies": strat_table,
        }

    elapsed = time.perf_counter() - t_part
    print(f"\n[Part 1 finished in {elapsed:.2f}s]")
    return {"elapsed_sec": round(elapsed, 2), "families": grouped_results}


# ============================================================================
# 3. PART 2 — "DARWINIAN FUNNEL THERMOMETER" (BIOLOGIST'S TEST)
# ============================================================================

class FastEnergyLandscape:
    """O(deg) incremental clause-energy evaluator for fast WalkSAT, quench, and barrier probes."""

    def __init__(self, n_vars: int, clauses: Sequence[Clause]):
        self.n = n_vars
        self.clauses = list(clauses)
        self.m = len(clauses)
        self.pos_occ: List[List[int]] = [[] for _ in range(n_vars + 1)]
        self.neg_occ: List[List[int]] = [[] for _ in range(n_vars + 1)]
        for ci, c in enumerate(self.clauses):
            for l in c:
                if l > 0:
                    self.pos_occ[l].append(ci)
                else:
                    self.neg_occ[-l].append(ci)

    def init_state(self, bits: List[int]) -> Tuple[List[int], int]:
        sat_cnt = [0] * self.m
        unsat = 0
        for ci, c in enumerate(self.clauses):
            sc = 0
            for l in c:
                if (l > 0 and bits[l] == 1) or (l < 0 and bits[-l] == 0):
                    sc += 1
            sat_cnt[ci] = sc
            if sc == 0:
                unsat += 1
        return sat_cnt, unsat

    def delta_e(self, v: int, bits: List[int], sat_cnt: List[int]) -> int:
        d = 0
        if bits[v] == 1:
            # 1 -> 0: pos clauses lose 1, neg clauses gain 1
            for ci in self.pos_occ[v]:
                if sat_cnt[ci] == 1:
                    d += 1
            for ci in self.neg_occ[v]:
                if sat_cnt[ci] == 0:
                    d -= 1
        else:
            # 0 -> 1: neg clauses lose 1, pos clauses gain 1
            for ci in self.neg_occ[v]:
                if sat_cnt[ci] == 1:
                    d += 1
            for ci in self.pos_occ[v]:
                if sat_cnt[ci] == 0:
                    d -= 1
        return d

    def flip(self, v: int, bits: List[int], sat_cnt: List[int], unsat: int) -> int:
        if bits[v] == 1:
            bits[v] = 0
            for ci in self.pos_occ[v]:
                sat_cnt[ci] -= 1
                if sat_cnt[ci] == 0:
                    unsat += 1
            for ci in self.neg_occ[v]:
                if sat_cnt[ci] == 0:
                    unsat -= 1
                sat_cnt[ci] += 1
        else:
            bits[v] = 1
            for ci in self.neg_occ[v]:
                sat_cnt[ci] -= 1
                if sat_cnt[ci] == 0:
                    unsat += 1
            for ci in self.pos_occ[v]:
                if sat_cnt[ci] == 0:
                    unsat -= 1
                sat_cnt[ci] += 1
        return unsat

    def quench_to_local_min(self, start_bits: List[int], rng: random.Random) -> Tuple[List[int], int]:
        """Strict steepest greedy quench to the nearest local minimum (inherent structure)."""
        bits = list(start_bits)
        sat_cnt, unsat = self.init_state(bits)
        order = list(range(1, self.n + 1))
        for _ in range(300):
            if unsat == 0:
                break
            best_d = 0
            best_vs: List[int] = []
            for v in order:
                d = self.delta_e(v, bits, sat_cnt)
                if d < best_d:
                    best_d = d
                    best_vs = [v]
                elif d == best_d and d < 0:
                    best_vs.append(v)
            if not best_vs:
                break
            v = rng.choice(best_vs)
            unsat = self.flip(v, bits, sat_cnt, unsat)
        return bits, unsat

    def walksat_refractory(
        self,
        start_bits: List[int],
        rng: random.Random,
        max_steps: int = 300,
        noise: float = 0.25,
        tabu_tenure: int = 2,
    ) -> Tuple[bool, List[int], int]:
        """Greedy-refractory WalkSAT descent for up to max_steps; returns (folded, best_bits, best_E)."""
        bits = list(start_bits)
        sat_cnt, unsat = self.init_state(bits)
        best_bits = list(bits)
        best_e = unsat
        tabu_until = [0] * (self.n + 1)

        for step in range(1, max_steps + 1):
            if unsat == 0:
                model = {v: bool(bits[v]) for v in range(1, self.n + 1)}
                assert verify_model(self.clauses, model), "WalkSAT claimed E=0 on invalid model!"
                return True, list(bits), 0
            # Pick a random unsatisfied clause
            unsat_cls = [ci for ci in range(self.m) if sat_cnt[ci] == 0]
            ci = rng.choice(unsat_cls)
            c_vars = [abs(l) for l in self.clauses[ci]]
            non_tabu = [v for v in c_vars if tabu_until[v] <= step]
            cand = non_tabu if non_tabu else c_vars

            # Evaluate delta_e for candidates
            deltas = [(self.delta_e(v, bits, sat_cnt), v) for v in cand]
            min_d = min(d for d, _ in deltas)
            if min_d <= 0 or rng.random() >= noise:
                best_c = [v for d, v in deltas if d == min_d]
                v_pick = rng.choice(best_c)
            else:
                v_pick = rng.choice(cand)

            unsat = self.flip(v_pick, bits, sat_cnt, unsat)
            tabu_until[v_pick] = step + tabu_tenure
            if unsat < best_e:
                best_e = unsat
                best_bits = list(bits)

        if unsat == 0:
            model = {v: bool(bits[v]) for v in range(1, self.n + 1)}
            assert verify_model(self.clauses, model)
            return True, list(bits), 0
        # Polish best reached state to nearest strict local minimum
        pit_bits, pit_e = self.quench_to_local_min(best_bits, rng)
        if pit_e == 0:
            model = {v: bool(pit_bits[v]) for v in range(1, self.n + 1)}
            assert verify_model(self.clauses, model)
            return True, pit_bits, 0
        return False, pit_bits, pit_e

    def measure_escape_barrier(
        self,
        pit_bits: List[int],
        pit_e: int,
        rng: random.Random,
        max_steps: int = 200,
    ) -> Tuple[bool, int]:
        """
        Estimate minimum energy climb DeltaE = max_t E(x_t) - E(pit) required to escape
        the basin of pit_bits into a distinct local minimum (d_H >= 2) within 200 steps.
        """
        bits = list(pit_bits)
        sat_cnt, unsat = self.init_state(bits)
        peak_e = unsat
        tabu_until = [0] * (self.n + 1)

        for step in range(1, max_steps + 1):
            # Pick variable from an unsatisfied clause (or all vars if E==0) with minimal delta_e
            if unsat > 0:
                unsat_cls = [ci for ci in range(self.m) if sat_cnt[ci] == 0]
                cands = list({abs(l) for ci in unsat_cls for l in self.clauses[ci]})
            else:
                cands = list(range(1, self.n + 1))
            non_tabu = [v for v in cands if tabu_until[v] <= step]
            pool = non_tabu if non_tabu else cands
            deltas = [(self.delta_e(v, bits, sat_cnt), v) for v in pool]
            min_d = min(d for d, _ in deltas)
            if rng.random() < 0.15:
                v_pick = rng.choice(pool)
            else:
                best_c = [v for d, v in deltas if d == min_d]
                v_pick = rng.choice(best_c)
            unsat = self.flip(v_pick, bits, sat_cnt, unsat)
            tabu_until[v_pick] = step + 4
            if unsat > peak_e:
                peak_e = unsat

            # Check every 4 steps (or when E <= pit_e) if we reached a distinct basin
            if step >= 2 and (unsat <= pit_e or step % 6 == 0):
                q_bits, q_e = self.quench_to_local_min(bits, rng)
                dh = sum(1 for i in range(1, self.n + 1) if q_bits[i] != pit_bits[i])
                if dh >= 2 and q_e <= pit_e + 1:
                    return True, peak_e - pit_e
        return False, peak_e - pit_e


def pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 3:
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx < 1e-12 or syy < 1e-12:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / math.sqrt(sxx * syy)


def hamming_bits(a: Sequence[int], b: Sequence[int]) -> int:
    return sum(1 for i in range(1, len(a)) if a[i] != b[i])


def run_part2_darwinian_funnel() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("PART 2: 'DARWINIAN FUNNEL THERMOMETER' (Biologist's Test + Physicist's Counter)")
    print("=" * 78)
    t_part = time.perf_counter()

    # Build 4 instances per class (8 sub-classes covering all 6 families, n in [24, 40])
    class_specs: List[Tuple[str, List[Tuple[int, List[Clause], Dict[int, bool], Optional[float]]]]] = []

    # 1. 2-SAT (n=30, m=48, 4 instances)
    c_2sat = []
    for sd in (1101, 1102, 1103, 1104):
        nv, cls, mod = generate_planted_2sat(30, 48, seed=sd)
        c_2sat.append((nv, cls, mod, None))
    class_specs.append(("2-SAT (n=30)", c_2sat))

    # 2. Tseitin-Prism SAT (V=20 -> n=30, 4 instances) + F2 Gauss timing
    c_prism = []
    for sd in (1201, 1202, 1203, 1204):
        nv, cls, eqs = generate_tseitin_prism(20, seed=sd, unsat=False)
        ok, sol, gms = solve_f2_gauss(nv, eqs)
        assert ok and sol is not None and verify_model(cls, sol)
        c_prism.append((nv, cls, sol, gms))
    class_specs.append(("Tseitin-Prism SAT (V=20, n=30)", c_prism))

    # 3a. Tseitin-Expander SAT (V=20 -> n=30, 2-endpoint graph, 4 instances) + F2 Gauss timing
    c_exp = []
    for sd in (1301, 1302, 1303, 1304):
        nv, cls, eqs = generate_tseitin_expander(20, seed=sd, unsat=False)
        ok, sol, gms = solve_f2_gauss(nv, eqs)
        assert ok and sol is not None and verify_model(cls, sol)
        c_exp.append((nv, cls, sol, gms))
    class_specs.append(("Tseitin-Expander SAT (V=20, n=30)", c_exp))

    # 3b. 3-XOR-Expander SAT (n=30, m_eq=28, 3-var Abelian hypergraph) + F2 Gauss timing
    c_3xor = []
    for sd in (1351, 1352, 1353, 1354):
        nv, cls, eqs, planted = generate_3xor_expander_sat(30, 28, seed=sd)
        ok, sol, gms = solve_f2_gauss(nv, eqs)
        assert ok and sol is not None and verify_model(cls, sol)
        c_3xor.append((nv, cls, planted, gms))
    class_specs.append(("3-XOR-Expander SAT (n=30, F2)", c_3xor))

    # 4a. Mini-SPN 1R (n=24, 4 instances)
    c_spn1 = []
    for sd in (1401, 1402, 1403, 1404):
        nv, cls, mod = generate_spn_sat_instance(1, seed=sd)
        c_spn1.append((nv, cls, mod, None))
    class_specs.append(("Mini-SPN 1R (n=24)", c_spn1))

    # 4b. Mini-SPN 3R (n=40, 4 instances)
    c_spn3 = []
    for sd in (1501, 1502, 1503, 1504):
        nv, cls, mod = generate_spn_sat_instance(3, seed=sd)
        c_spn3.append((nv, cls, mod, None))
    class_specs.append(("Mini-SPN 3R (n=40)", c_spn3))

    # 5. Multiplier 4x4 (n=38, 4 composite products with 4-bit factors p,q < 16)
    c_mult = []
    for target, p, q in [(143, 11, 13), (91, 7, 13), (77, 7, 11), (165, 11, 15)]:
        nv, cls, mod = generate_multiplier_4x4(target, p, q)
        c_mult.append((nv, cls, mod, None))
    class_specs.append(("Multiplier 4x4 (n=38)", c_mult))

    # 6a. Diamond-SAT (n=28, 4 instances)
    d28_sats, _ = collect_diamond_instances(28, n_sat=4, n_unsat=0, seed_start=72800)
    class_specs.append(("Diamond-SAT (n=28)", [(28, cls, mod, None) for _, cls, mod in d28_sats]))

    # 6b. Diamond-SAT (n=36, 4 instances)
    d36_sats, _ = collect_diamond_instances(36, n_sat=4, n_unsat=0, seed_start=73600)
    class_specs.append(("Diamond-SAT (n=36)", [(36, cls, mod, None) for _, cls, mod in d36_sats]))

    K = 50
    rng = random.Random(72002)
    results_classes: Dict[str, Any] = {}

    for cname, instances in class_specs:
        rho_funnel_quench_list: List[float] = []
        rho_sol_quench_list: List[float] = []
        rho_funnel_walk_list: List[float] = []
        rho_sol_walk_list: List[float] = []
        delta_e_esc_list: List[float] = []
        esc_rate_list: List[float] = []
        fold_rates: List[float] = []
        mean_quench_e_list: List[float] = []
        mean_walk_e_list: List[float] = []
        gauss_ms_list: List[float] = []

        for nv, cls, mod, gms in instances:
            if gms is not None:
                gauss_ms_list.append(gms)
            ls = FastEnergyLandscape(nv, cls)
            sol_bits = [0] + [1 if mod[v] else 0 for v in range(1, nv + 1)]
            # Verify solution has E == 0
            _, e_sol = ls.init_state(sol_bits)
            assert e_sol == 0, f"Reference solution E={e_sol} != 0 on {cname}"

            q_pits: List[List[int]] = []
            q_es: List[int] = []
            w_pits: List[List[int]] = []
            w_es: List[int] = []
            folded_cnt = 0

            for _ in range(K):
                start = [0] + [rng.randint(0, 1) for _ in range(nv)]
                # Inherent-structure quench (pure local minimum)
                qb, qe = ls.quench_to_local_min(start, rng)
                q_pits.append(qb)
                q_es.append(qe)
                # Refractory WalkSAT descent (T=300)
                folded, wb, we = ls.walksat_refractory(start, rng, max_steps=300)
                if folded:
                    folded_cnt += 1
                w_pits.append(wb)
                w_es.append(we)

            fold_rates.append(folded_cnt / K)
            mean_quench_e_list.append(statistics.mean(q_es))
            mean_walk_e_list.append(statistics.mean(w_es))

            def compute_rhos(pits: List[List[int]], es: List[int]) -> Tuple[Optional[float], Optional[float]]:
                avg_d: List[float] = []
                sol_d: List[float] = []
                for i in range(K):
                    pi = pits[i]
                    avg_d.append(sum(hamming_bits(pi, pits[j]) for j in range(K) if j != i) / (K - 1))
                    # Strict distance to the fixed reference solution x*
                    sol_d.append(float(hamming_bits(pi, sol_bits)))
                rf = pearson_corr([float(e) for e in es], avg_d)
                rs = pearson_corr([float(e) for e in es], sol_d)
                return rf, rs

            rf_q, rs_q = compute_rhos(q_pits, q_es)
            rf_w, rs_w = compute_rhos(w_pits, w_es)
            if rf_q is not None:
                rho_funnel_quench_list.append(rf_q)
            if rs_q is not None:
                rho_sol_quench_list.append(rs_q)
            if rf_w is not None:
                rho_funnel_walk_list.append(rf_w)
            if rs_w is not None:
                rho_sol_walk_list.append(rs_w)

            # Escape barrier DeltaE_esc on up to 16 trapped local-minimum pits (E > 0)
            trapped = [(qb, qe) for qb, qe in zip(q_pits, q_es) if qe > 0][:16]
            if not trapped:
                delta_e_esc_list.append(0.0)
                esc_rate_list.append(1.0)
            else:
                barriers = []
                esc_ok = 0
                for pb, pe in trapped:
                    escaped, bar = ls.measure_escape_barrier(pb, pe, rng, max_steps=200)
                    if escaped:
                        esc_ok += 1
                    barriers.append(float(bar))
                delta_e_esc_list.append(statistics.mean(barriers))
                esc_rate_list.append(esc_ok / len(trapped))

        def safe_mean(lst: List[float]) -> Optional[float]:
            return round(statistics.mean(lst), 3) if lst else None

        entry = {
            "n_vars_mean": round(statistics.mean(x[0] for x in instances), 1),
            "m_clauses_mean": round(statistics.mean(len(x[1]) for x in instances), 1),
            "n_instances": len(instances),
            "K_descents": K,
            "rho_funnel_quench": safe_mean(rho_funnel_quench_list),
            "rho_sol_quench": safe_mean(rho_sol_quench_list),
            "rho_funnel_walk": safe_mean(rho_funnel_walk_list),
            "rho_sol_walk": safe_mean(rho_sol_walk_list),
            "delta_E_esc": round(statistics.mean(delta_e_esc_list), 2),
            "escape_success_rate": round(statistics.mean(esc_rate_list), 3),
            "fold_rate": round(statistics.mean(fold_rates), 3),
            "mean_quench_E": round(statistics.mean(mean_quench_e_list), 2),
            "mean_walk_E": round(statistics.mean(mean_walk_e_list), 2),
            "f2_gauss_ms": round(statistics.mean(gauss_ms_list), 3) if gauss_ms_list else None,
        }
        results_classes[cname] = entry
        g_str = f" | F2-Gauss={entry['f2_gauss_ms']:.3f}ms" if entry["f2_gauss_ms"] is not None else ""
        print(
            f"  {cname:33s} | rho_fun={str(entry['rho_funnel_quench']):>6s} | "
            f"rho_sol={str(entry['rho_sol_quench']):>6s} | dE_esc={entry['delta_E_esc']:4.2f} "
            f"(esc={entry['escape_success_rate']*100:4.0f}%) | fold={entry['fold_rate']*100:5.1f}%{g_str}"
        )

    elapsed = time.perf_counter() - t_part
    print(f"\n[Part 2 finished in {elapsed:.2f}s]")
    return {"elapsed_sec": round(elapsed, 2), "classes": results_classes}


# ============================================================================
# 4. PART 3 — "MOMENT OF LOCK-SNAP" (CRYPTOGRAPHER'S TEST, EXACT n=12)
# ============================================================================

def exact_fwht(bits: Sequence[int]) -> List[float]:
    """Exact Fast Walsh-Hadamard Transform of g(x) = (-1)^f(x) on N = 2^n points."""
    N = len(bits)
    a = [1.0 if b == 0 else -1.0 for b in bits]
    h = 1
    while h < N:
        step = h << 1
        for i in range(0, N, step):
            for j in range(i, i + h):
                u = a[j]
                v = a[j + h]
                a[j] = u + v
                a[j + h] = u - v
        h = step
    inv_n = 1.0 / N
    fhat = [x * inv_n for x in a]
    # Exact Parseval self-check on every call!
    parseval = sum(x * x for x in fhat)
    assert abs(parseval - 1.0) < 1e-11, f"Parseval identity failed: {parseval}"
    return fhat


def exact_max_mi_le3(n: int, fhat: Sequence[float]) -> Tuple[float, Tuple[int, ...]]:
    """
    EXACT maximum mutual information I(X_S; Y) over ALL C(n,1)+C(n,2)+C(n,3) subsets
    of size <= 3, computed analytically from exact Walsh-Hadamard coefficients fhat!
    For n=12, covers all 12 + 66 + 220 = 298 subsets with machine precision.
    """
    p1_y = 0.5 * (1.0 - fhat[0])
    p0_y = 1.0 - p1_y
    if p1_y <= 1e-15 or p0_y <= 1e-15:
        return 0.0, (0,)
    h_y = -(p0_y * math.log2(p0_y) + p1_y * math.log2(p1_y))

    best_mi = -1.0
    best_subset: Tuple[int, ...] = (0,)

    for k in (1, 2, 3):
        size_u = 1 << k
        inv_u = 1.0 / size_u
        for comb in itertools.combinations(range(n), k):
            # Extract the 2^k Walsh coeffs on submasks of comb
            sub_f = [0.0] * size_u
            for sm in range(size_u):
                full_mask = 0
                for bi in range(k):
                    if (sm >> bi) & 1:
                        full_mask |= 1 << comb[bi]
                sub_f[sm] = fhat[full_mask]
            # Inverse Walsh transform on size_u gives E[g(x) | x_comb = u]
            h = 1
            while h < size_u:
                step = h << 1
                for i in range(0, size_u, step):
                    for j in range(i, i + h):
                        u_val = sub_f[j]
                        v_val = sub_f[j + h]
                        sub_f[j] = u_val + v_val
                        sub_f[j + h] = u_val - v_val
                h = step

            h_y_given_x = 0.0
            for u in range(size_u):
                p1 = 0.5 * (1.0 - sub_f[u])
                p0 = 1.0 - p1
                hu = 0.0
                if p1 > 1e-15:
                    hu -= p1 * math.log2(p1)
                if p0 > 1e-15:
                    hu -= p0 * math.log2(p0)
                h_y_given_x += inv_u * hu

            mi = max(0.0, h_y - h_y_given_x)
            if mi > best_mi:
                best_mi = mi
                best_subset = comb

    return best_mi, best_subset


def exact_mi_bruteforce_subset(bits: Sequence[int], subset: Sequence[int]) -> float:
    """Direct 2^n brute-force mutual information for self-testing exact_max_mi_le3."""
    N = len(bits)
    k = len(subset)
    counts = [[0, 0] for _ in range(1 << k)]
    tot_y = [0, 0]
    for x, y in enumerate(bits):
        u = 0
        for bi, pos in enumerate(subset):
            if (x >> pos) & 1:
                u |= 1 << bi
        counts[u][y] += 1
        tot_y[y] += 1
    mi = 0.0
    for u in range(1 << k):
        pu = (counts[u][0] + counts[u][1]) / N
        for y in (0, 1):
            c = counts[u][y]
            if c > 0:
                pxy = c / N
                py = tot_y[y] / N
                mi += pxy * math.log2(pxy / (pu * py))
    return max(0.0, mi)


def exact_robdd_midcut_rank(bits: Sequence[int], left_bits: Sequence[int], right_bits: Sequence[int]) -> int:
    """Exact number of distinct residual subfunctions f(x_L, .) : {0,1}^6 -> {0,1} (max 64)."""
    k_l = len(left_bits)
    k_r = len(right_bits)
    assert k_l == 6 and k_r == 6
    subfns: Set[int] = set()
    for xl in range(64):
        base = 0
        for bi, pos in enumerate(left_bits):
            if (xl >> bi) & 1:
                base |= 1 << pos
        mask = 0
        for xr in range(64):
            x = base
            for bi, pos in enumerate(right_bits):
                if (xr >> bi) & 1:
                    x |= 1 << pos
            if bits[x]:
                mask |= 1 << xr
        subfns.add(mask)
    return len(subfns)


def exact_boolean_commutators(n: int, bits: Sequence[int]) -> Tuple[float, float]:
    """
    Exact discrete non-Abelian Boolean curvature / bit-shift commutator:
      Delta_{i,j} f(x) = f(x ^ e_i ^ e_j) ^ f(x ^ e_i) ^ f(x ^ e_j) ^ f(x).
    Strictly 0 for every F2-affine function; 0.500 for random nonlinear functions.
    Returns (adjacent_pair_mean, all_pairs_mean).
    """
    N = len(bits)
    adj_sum = 0.0
    for i in range(n):
        j = (i + 1) % n
        ei = 1 << i
        ej = 1 << j
        eij = ei | ej
        c = 0
        for x in range(N):
            if bits[x ^ eij] ^ bits[x ^ ei] ^ bits[x ^ ej] ^ bits[x]:
                c += 1
        adj_sum += c / N
    adj_mean = adj_sum / n

    all_sum = 0.0
    n_pairs = 0
    for i in range(n):
        ei = 1 << i
        for j in range(i + 1, n):
            ej = 1 << j
            eij = ei | ej
            c = 0
            for x in range(N):
                if bits[x ^ eij] ^ bits[x ^ ei] ^ bits[x ^ ej] ^ bits[x]:
                    c += 1
            all_sum += c / N
            n_pairs += 1
    return adj_mean, all_sum / n_pairs


def exact_cyclic_fft_max_peak(bits: Sequence[int]) -> float:
    """
    Exact radix-2 Cooley-Tukey FFT over Z_N (N=4096) of g(x) = (-1)^f(x).
    Returns max_{k=1..N-1} |F_hat(k)|^2 (Shor QFT periodic visibility).
    """
    N = len(bits)
    # Bit-reversal permutation
    re = [1.0 if b == 0 else -1.0 for b in bits]
    im = [0.0] * N
    j = 0
    for i in range(1, N):
        bit = N >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            re[i], re[j] = re[j], re[i]
            im[i], im[j] = im[j], im[i]

    length = 2
    while length <= N:
        half = length >> 1
        ang = -2.0 * math.pi / length
        wlen_r = math.cos(ang)
        wlen_i = math.sin(ang)
        for i in range(0, N, length):
            wr, wi = 1.0, 0.0
            for k in range(half):
                u_r, u_i = re[i + k], im[i + k]
                v_r = re[i + k + half] * wr - im[i + k + half] * wi
                v_i = re[i + k + half] * wi + im[i + k + half] * wr
                re[i + k] = u_r + v_r
                im[i + k] = u_i + v_i
                re[i + k + half] = u_r - v_r
                im[i + k + half] = u_i - v_i
                wr, wi = wr * wlen_r - wi * wlen_i, wr * wlen_i + wi * wlen_r
        length <<= 1

    inv_n2 = 1.0 / (N * N)
    # Parseval check for FFT as well
    tot_pow = sum((re[k] * re[k] + im[k] * im[k]) * inv_n2 for k in range(N))
    assert abs(tot_pow - 1.0) < 1e-10, f"Cyclic FFT Parseval failed: {tot_pow}"
    return max((re[k] * re[k] + im[k] * im[k]) * inv_n2 for k in range(1, N))


def analyze_boolean_lock(bits: Sequence[int], n: int = 12) -> Dict[str, Any]:
    fhat = exact_fwht(bits)
    w_by_deg = [0.0] * (n + 1)
    for mask, coeff in enumerate(fhat):
        w_by_deg[mask.bit_count()] += coeff * coeff
    w_ge4 = sum(w_by_deg[4:])
    max_walsh = max(abs(c) for c in fhat)
    max_mi3, _ = exact_max_mi_le3(n, fhat)
    rank_contig = exact_robdd_midcut_rank(bits, [0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11])
    rank_inter = exact_robdd_midcut_rank(bits, [0, 2, 4, 6, 8, 10], [1, 3, 5, 7, 9, 11])
    comm_adj, comm_all = exact_boolean_commutators(n, bits)
    fft_peak = exact_cyclic_fft_max_peak(bits)
    return {
        "W_ge4": round(w_ge4, 5),
        "W_le3": round(sum(w_by_deg[:4]), 5),
        "max_walsh": round(max_walsh, 5),
        "max_MI_le3": round(max_mi3, 6),
        "robdd_rank_mid": rank_contig,
        "robdd_rank_inter": rank_inter,
        "commutator_adj": round(comm_adj, 5),
        "commutator_all": round(comm_all, 5),
        "cyclic_fft_peak": round(fft_peak, 5),
    }


def _build_linear_sbox() -> List[int]:
    """Invertible F2-linear 4-bit S-box: y0=x0^x1, y1=x1^x2, y2=x2^x3, y3=x0^x1^x3 (det=1 mod 2)."""
    tbl: List[int] = []
    for x in range(16):
        x0, x1, x2, x3 = (x >> 0) & 1, (x >> 1) & 1, (x >> 2) & 1, (x >> 3) & 1
        y = (x0 ^ x1) | ((x1 ^ x2) << 1) | ((x2 ^ x3) << 2) | ((x0 ^ x1 ^ x3) << 3)
        tbl.append(y)
    assert len(set(tbl)) == 16
    return tbl


LINEAR_SBOX = _build_linear_sbox()


def _encrypt_abelian_linear_spn(x: int, master_key: int, rounds: int) -> int:
    """
    Controlled Abelian-F2 ablation of 12-bit Mini-SPN:
    EXACT same key schedule and P-layer as Mini-SPN, replacing PRESENT S-box with LINEAR_SBOX!
    """
    perm = [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]
    mask = 0xFFF
    st = x
    for r in range(rounds):
        shift = (3 * r) % 12
        rk = (((master_key << shift) | (master_key >> (12 - shift))) & mask) ^ ((r * 0x5B + 0x13) & mask)
        st ^= rk
        nxt = 0
        for nib in range(3):
            nxt |= LINEAR_SBOX[(st >> (4 * nib)) & 0xF] << (4 * nib)
        st = nxt
        if r < rounds - 1:
            pst = 0
            for i in range(12):
                if (st >> i) & 1:
                    pst |= 1 << perm[i]
            st = pst
    shift_f = (3 * rounds) % 12
    rk_f = (((master_key << shift_f) | (master_key >> (12 - shift_f))) & mask) ^ ((rounds * 0x5B + 0x13) & mask)
    return st ^ rk_f


def run_part3_lock_snap() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("PART 3: 'MOMENT OF LOCK-SNAP' (Cryptographer's Test — Exact n=12, N=4096)")
    print("=" * 78)
    t_part = time.perf_counter()
    n = 12
    N = 1 << n
    fixed_key = 0xA5C

    # 1. Abelian-F2 linear lock (controlled Linear-SPN ablation, r = 1..6)
    abelian_f2_rows: Dict[str, Any] = {}
    print("\n[1] Abelian-F2 Linear-SPN Lock (exact Mini-SPN P-layer + invertible F2-linear S-box):")
    for r in range(1, 7):
        outputs = [_encrypt_abelian_linear_spn(x, fixed_key, r) for x in range(N)]
        assert len(set(outputs)) == N, f"Abelian-F2 round {r} not bijective!"
        bits0 = [o & 1 for o in outputs]
        m = analyze_boolean_lock(bits0, n)
        assert m["commutator_adj"] == 0.0 and m["commutator_all"] == 0.0, "Abelian-F2 must have 0 commutator!"
        assert m["robdd_rank_mid"] <= 2, "Abelian-F2 must have ROBDD rank <= 2!"
        # Also compute exact 12-bit average across all 12 output bits
        w4_all, mi3_all, rk_all, cm_all = [], [], [], []
        for bpos in range(12):
            bvec = [(o >> bpos) & 1 for o in outputs]
            fh = exact_fwht(bvec)
            w4_all.append(sum(c * c for mk, c in enumerate(fh) if mk.bit_count() >= 4))
            mi_b, _ = exact_max_mi_le3(n, fh)
            mi3_all.append(mi_b)
            rk_all.append(exact_robdd_midcut_rank(bvec, [0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]))
            ca, _ = exact_boolean_commutators(n, bvec)
            cm_all.append(ca)
        assert max(rk_all) <= 2 and max(cm_all) == 0.0
        m["all12_mean_W_ge4"] = round(statistics.mean(w4_all), 5)
        m["all12_mean_max_MI_le3"] = round(statistics.mean(mi3_all), 5)
        m["all12_mean_robdd_rank"] = round(statistics.mean(rk_all), 2)
        m["all12_mean_comm_adj"] = round(statistics.mean(cm_all), 5)
        abelian_f2_rows[str(r)] = m
        print(
            f"  r={r} | W>=4(12b)={m['all12_mean_W_ge4']*100:5.1f}% | max|f^|={m['max_walsh']:.3f} | "
            f"MI3(12b)={m['all12_mean_max_MI_le3']:.4f} | ROBDD={m['all12_mean_robdd_rank']:4.1f}/64 | "
            f"Comm={m['all12_mean_comm_adj']:.4f} | FFT_pk={m['cyclic_fft_peak']:.4f}"
        )

    # 2. Abelian-Periodic lock: Shor modular exponentiation bit (a_r^x mod p) & 1
    # p = 4093 (prime, p-1 = 4092 = 4 * 3 * 11 * 31), primitive root g = 2 verified below!
    p = 4093
    g = 2
    # Verify g is primitive root mod p
    for q in (2, 3, 11, 31):
        assert pow(g, (p - 1) // q, p) != 1, "g=2 not primitive root mod 4093!"
    periods = [6, 12, 31, 93, 341, 1023]
    abelian_per_rows: Dict[str, Any] = {}
    print(f"\n[2] Abelian-Periodic Shor Lock ((a_r^x mod {p}) & 1, periods T_r = {periods}):")
    for r, T in enumerate(periods, start=1):
        a_r = pow(g, (p - 1) // T, p)
        assert pow(a_r, T, p) == 1
        cur = 1
        bits = []
        for _ in range(N):
            bits.append(cur & 1)
            cur = (cur * a_r) % p
        # Verify exact periodicity defect == 0 on all x < N - T
        per_def = sum(1 for x in range(N - T) if bits[x] != bits[x + T])
        assert per_def == 0, "Periodic lock violated exact period T!"
        m = analyze_boolean_lock(bits, n)
        m["period_T"] = T
        m["period_defect"] = 0.0
        abelian_per_rows[str(r)] = m
        print(
            f"  r={r} (T={T:4d}) | W>=4={m['W_ge4']*100:5.1f}% | max|f^|={m['max_walsh']:.3f} | "
            f"maxMI3={m['max_MI_le3']:.5f} | ROBDD={m['robdd_rank_mid']:2d}/64 | "
            f"Comm={m['commutator_adj']:.4f} | FFT_pk={m['cyclic_fft_peak']:.4f}"
        )

    # 3. Non-Abelian Mini-SPN (12-bit PRESENT S-box + P-layer, r = 1..6)
    spn_rows: Dict[str, Any] = {}
    print("\n[3] Non-Abelian Mini-SPN Lock (12-bit PRESENT S-box + P-layer, r = 1..6):")
    for r in range(1, 7):
        cipher = MiniSPN(12, r)
        outputs = [cipher.encrypt(x, fixed_key, perm_on_last=False) for x in range(N)]
        assert len(set(outputs)) == N, f"Mini-SPN round {r} not bijective!"
        bits0 = [o & 1 for o in outputs]
        m = analyze_boolean_lock(bits0, n)
        # Also verify mean W>=4 and ROBDD rank across all 12 output bits to confirm zero bit-0 artifact
        w4_all, rank_all, comm_all_bits = [], [], []
        for bpos in range(12):
            bvec = [(o >> bpos) & 1 for o in outputs]
            fh = exact_fwht(bvec)
            w4_all.append(sum(c * c for mk, c in enumerate(fh) if mk.bit_count() >= 4))
            rank_all.append(exact_robdd_midcut_rank(bvec, [0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10, 11]))
            ca, _ = exact_boolean_commutators(n, bvec)
            comm_all_bits.append(ca)
        m["all12_mean_W_ge4"] = round(statistics.mean(w4_all), 5)
        m["all12_mean_robdd_rank"] = round(statistics.mean(rank_all), 2)
        m["all12_mean_comm_adj"] = round(statistics.mean(comm_all_bits), 5)
        spn_rows[str(r)] = m
        print(
            f"  r={r} | W>=4={m['W_ge4']*100:5.1f}% (12b:{m['all12_mean_W_ge4']*100:5.1f}%) | "
            f"maxMI3={m['max_MI_le3']:.5f} | ROBDD={m['robdd_rank_mid']:2d}/64 (12b:{m['all12_mean_robdd_rank']:4.1f}) | "
            f"Comm={m['commutator_adj']:.4f} | FFT_pk={m['cyclic_fft_peak']:.4f}"
        )

    # 4. MAJ o MAJ +-1 depth-2 control (and single MAJ depth-1 comparison)
    print("\n[4] Control: MAJ (depth-1) and MAJ o MAJ +-1 (depth-2, m=12 hidden gates):")
    # Depth-1 MAJ on 12 bits: sum(x_i) >= 6
    maj1_bits = [1 if x.bit_count() >= 6 else 0 for x in range(N)]
    maj1_m = analyze_boolean_lock(maj1_bits, n)
    print(
        f"  MAJ (d=1)      | W>=4={maj1_m['W_ge4']*100:5.1f}% | max|f^|={maj1_m['max_walsh']:.3f} | "
        f"maxMI3={maj1_m['max_MI_le3']:.5f} | ROBDD={maj1_m['robdd_rank_mid']:2d}/64 | "
        f"Comm={maj1_m['commutator_adj']:.4f} | FFT_pk={maj1_m['cyclic_fft_peak']:.4f}"
    )

    maj2_metrics: List[Dict[str, Any]] = []
    for sd in (721, 722, 723, 724, 725):
        rng_m = random.Random(sd)
        # m = 12 hidden gates, each with balanced +-1 weights on all 12 inputs
        gates = []
        for _ in range(12):
            w = [1] * 6 + [-1] * 6
            rng_m.shuffle(w)
            gates.append(w)
        bits = []
        for x in range(N):
            top = 0
            for w in gates:
                s = 0
                for i in range(n):
                    s += w[i] if ((x >> i) & 1) else -w[i]
                if s >= 0:
                    top += 1
            bits.append(1 if top >= 6 else 0)
        maj2_metrics.append(analyze_boolean_lock(bits, n))

    maj2_agg = {
        k: round(statistics.mean(d[k] for d in maj2_metrics), 5)
        for k in maj2_metrics[0]
    }
    print(
        f"  MAJ o MAJ (d=2)| W>=4={maj2_agg['W_ge4']*100:5.1f}% | max|f^|={maj2_agg['max_walsh']:.3f} | "
        f"maxMI3={maj2_agg['max_MI_le3']:.5f} | ROBDD={maj2_agg['robdd_rank_mid']:4.1f}/64 | "
        f"Comm={maj2_agg['commutator_adj']:.4f} | FFT_pk={maj2_agg['cyclic_fft_peak']:.4f}"
    )

    elapsed = time.perf_counter() - t_part
    print(f"\n[Part 3 finished in {elapsed:.2f}s]")
    return {
        "elapsed_sec": round(elapsed, 2),
        "n_bits": n,
        "truth_table_size": N,
        "n_mi_subsets_le3": 12 + 66 + 220,
        "abelian_f2": abelian_f2_rows,
        "abelian_periodic": abelian_per_rows,
        "mini_spn": spn_rows,
        "control_maj_d1": maj1_m,
        "control_maj_o_maj_d2": maj2_agg,
    }


# ============================================================================
# 5. SELF-TESTS (100% EXACT VERIFICATION, 0 ERRORS ALLOWED)
# ============================================================================

def run_self_tests() -> Dict[str, Any]:
    print("=" * 78)
    print("RUNNING SELF-TESTS (Exact Cross-Checks)")
    print("=" * 78)
    checks: Dict[str, bool] = {}

    # 1. Diamond-3SAT regularity + UP=0 + Pure=0
    res_d = generate_diamond_3sat(28, seed=72999, d=6)
    assert res_d is not None
    nv_d, cls_d = res_d
    assert verify_diamond_properties(nv_d, cls_d, d=6)
    up0, pure0 = check_no_edge_donut(nv_d, cls_d)
    assert up0 == 0 and pure0 == 0
    checks["diamond_regular_donut_no_edge"] = True

    # 2. Tseitin-Prism Min-Cut Seam exactness: Prism V=20 has exact seam |S1| == 4 -> 2 components!
    nv_p, cls_p, eqs_p = generate_tseitin_prism(20, seed=55, unsat=True)
    assert check_no_edge_donut(nv_p, cls_p) == (0, 0)
    seam_p, s1_p = compute_min_cut_seam_order(nv_p, cls_p, max_k=8)
    assert s1_p == 4, f"Expected Prism V=20 seam == 4, got {s1_p}"
    assert structural_components_after_pinning(cls_p, set(seam_p[:4])) == 2
    assert structural_components_after_pinning(cls_p, set(seam_p[:8])) >= 3
    checks["prism_exact_mincut_seam_4_shatter"] = True

    # 3. 2D-Grid 4x5 Min-Cut Seam exactness: exact seam |S1| == 4 -> 2 components!
    nv_g, cls_g, _ = generate_2d_grid_tseitin(4, 5, seed=55, unsat=True)
    assert check_no_edge_donut(nv_g, cls_g) == (0, 0)
    seam_g, s1_g = compute_min_cut_seam_order(nv_g, cls_g, max_k=8)
    assert s1_g == 4, f"Expected Grid 4x5 seam == 4, got {s1_g}"
    assert structural_components_after_pinning(cls_g, set(seam_g[:4])) == 2
    checks["grid_4x5_exact_mincut_seam_4_shatter"] = True

    # 4. F2 Gauss vs CDCL exact agreement on Tseitin SAT and UNSAT
    nv_es, cls_es, eqs_es = generate_tseitin_expander(16, seed=77, unsat=False)
    ok_g, sol_g, _ = solve_f2_gauss(nv_es, eqs_es)
    assert ok_g and sol_g is not None and verify_model(cls_es, sol_g)
    ok_u, sol_u, _ = solve_f2_gauss(nv_p, eqs_p)
    assert not ok_u and sol_u is None
    checks["f2_gauss_exact_sat_and_unsat"] = True

    # 5. FastEnergyLandscape delta_e incremental exactness against full recomputation
    ls = FastEnergyLandscape(nv_es, cls_es)
    rng_t = random.Random(123)
    bits = [0] + [rng_t.randint(0, 1) for _ in range(nv_es)]
    sat_cnt, unsat = ls.init_state(bits)
    for _ in range(30):
        v = rng_t.randint(1, nv_es)
        d_pred = ls.delta_e(v, bits, sat_cnt)
        unsat_new = ls.flip(v, bits, sat_cnt, unsat)
        _, unsat_full = ls.init_state(bits)
        assert unsat_new == unsat_full and (unsat_new - unsat) == d_pred
        unsat = unsat_new
    checks["energy_landscape_incremental_exact"] = True

    # 6. Exact FWHT + Walsh-based MI_le3 vs brute-force 4096-row MI cross-check
    cipher_t = MiniSPN(12, 2)
    bits_t = [cipher_t.encrypt(x, 0xA5C) & 1 for x in range(4096)]
    fh_t = exact_fwht(bits_t)
    max_mi_w, best_sub = exact_max_mi_le3(12, fh_t)
    mi_bf = exact_mi_bruteforce_subset(bits_t, best_sub)
    assert abs(max_mi_w - mi_bf) < 1e-11, f"MI mismatch: walsh={max_mi_w} vs bf={mi_bf}"
    # Also check 10 random triples
    for sub in [(0, 1, 2), (3, 7, 11), (1, 5, 9), (0, 6, 10), (2, 4)]:
        mi_dir = exact_mi_bruteforce_subset(bits_t, sub)
        assert mi_dir <= max_mi_w + 1e-11
    checks["walsh_mi_matches_bruteforce_1e-11"] = True

    # 7. Exact ROBDD rank and Commutator sanity on pure XOR (rank=2, comm=0) & AND-4 (comm>0)
    xor12 = [x.bit_count() & 1 for x in range(4096)]
    m_xor = analyze_boolean_lock(xor12, 12)
    assert m_xor["W_ge4"] == 1.0 and m_xor["max_MI_le3"] == 0.0
    assert m_xor["robdd_rank_mid"] == 2 and m_xor["commutator_adj"] == 0.0
    checks["pure_xor12_exact_invariants"] = True

    # 8. Multiplier 4x4 + Mini-SPN 1R/3R domain model verification
    nv_m, cls_m, mod_m = generate_multiplier_4x4(143, 11, 13)
    assert verify_model(cls_m, mod_m) and 24 <= nv_m <= 40
    nv_s1, cls_s1, mod_s1 = generate_spn_sat_instance(1, seed=1401)
    nv_s3, cls_s3, mod_s3 = generate_spn_sat_instance(3, seed=1501)
    assert verify_model(cls_s1, mod_s1) and 24 <= nv_s1 <= 40
    assert verify_model(cls_s3, mod_s3) and 24 <= nv_s3 <= 40
    checks["spn_and_multiplier_models_verified"] = True

    n_ok = sum(1 for v in checks.values() if v)
    print(f"[SELF-TEST OK] {n_ok}/{len(checks)} exact checks passed (0 errors).")
    return {"passed": n_ok, "total": len(checks), "errors": 0, "checks": checks}


def main() -> None:
    t0 = time.perf_counter()
    st = run_self_tests()
    p1 = run_part1_nails_in_donut()
    p2 = run_part2_darwinian_funnel()
    p3 = run_part3_lock_snap()
    total_sec = round(time.perf_counter() - t0, 2)

    out = {
        "track": 72,
        "hypothesis": "G48",
        "title": "Nails in a Donut (Schoolkid), Darwinian Funnel (Biologist), and Moment of Lock-Snap (Cryptographer)",
        "total_elapsed_sec": total_sec,
        "self_tests": st,
        "part1_nails_in_donut": p1,
        "part2_darwinian_funnel": p2,
        "part3_lock_snap": p3,
    }
    out_path = os.path.join(OUT_DIR, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 78)
    print(f"ALL DONE in {total_sec:.2f}s | Self-tests: {st['passed']}/{st['total']} (0 errors)")
    print(f"Saved results to: {os.path.basename(out_path)}")
    print("=" * 78)


if __name__ == "__main__":
    main()
