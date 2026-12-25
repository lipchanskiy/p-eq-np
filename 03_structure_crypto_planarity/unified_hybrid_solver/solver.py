#!/usr/bin/env python3
"""
Track 15: Unified Super-Hybrid Portfolio SAT Solver (`unified_hybrid_solver`)
=============================================================================
Pure Python 3 standard library only. 100% sound (every SAT model is verified on
the original unmodified clauses; every UNSAT proof is produced by a strictly
sound refutation engine).

Architecture:
  - Baseline: Pure 2-Watched-Literal CDCL (1-UIP, VSIDS, phase saving, Luby restarts)
  - HybridSolver Pipeline:
      Module 0a : School Preprocessor (UP + PLE + Subsumption + Self-Subsumption
                  + BCE + BVE with exact model-reconstruction stack) + FL1
      Module 1a : F_2 Gaussian Elimination (exact parity extraction & RREF)
      Module 1b : Cutting Planes / Farkas (Chvatal-Gomory Clique + C_5 cuts +
                  Phase-I Simplex with exact Fraction Farkas certificate)
      Module 1c : Sparse-ANF (Fast Mobius Transform + dynamic-column sparse F_2
                  Gauss) + Bidirectional BVA+Gate folding -> F_2 check
      Module 0b : FL2 (Depth-2 Domino Forbidden-Pairs method, O(n^2 m))
      Module 2  : Topological Telescope (MWU Hot-Core -> Blind Fibered Sheaf H^2:
                  sound ALO-Domain Fiber + Complete-Cover CNF Fiber)
      Module 3  : Physical SAT Strike (1-RSB Survey-Inspired Decimation SID +
                  WalkSAT + Replicator-CTDS fast burst)
      Module 4  : Intelligent 2WL-CDCL with MWU-VSIDS hot-core priorities +
                  integrated provenance-tracking F_2-Gauss propagator
"""

from __future__ import annotations

import math
import random
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

Clause = Tuple[int, ...]


# ============================================================================
# 0. SOUNDNESS VERIFIER & UTILITIES
# ============================================================================

def verify_model(clauses: Sequence[Clause], model: Dict[int, int]) -> bool:
    """Strictly verify that `model` satisfies every single clause."""
    for cl in clauses:
        ok = False
        for lit in cl:
            v = abs(lit)
            val = model.get(v, 0)
            if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                ok = True
                break
        if not ok:
            return False
    return True


def canonicalize_clauses(clauses: Sequence[Clause]) -> List[Clause]:
    out: List[Clause] = []
    seen: Set[Clause] = set()
    for cl in clauses:
        s = set(cl)
        if any(-l in s for l in s):
            continue
        c = tuple(sorted(s, key=lambda x: (abs(x), x)))
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def luby(i: int) -> int:
    """Standard Luby restart sequence (1-indexed): 1, 1, 2, 1, 1, 2, 4, 1, ..."""
    k = 1
    while (1 << k) - 1 < i:
        k += 1
    if i == (1 << k) - 1:
        return 1 << (k - 1)
    return luby(i - (1 << (k - 1)) + 1)


@dataclass
class SolverResult:
    status: str  # "SAT", "UNSAT", "TIMEOUT"
    solved_by: str = ""
    decisions: int = 0
    conflicts: int = 0
    propagations: int = 0
    elapsed_ms: float = 0.0
    model: Optional[Dict[int, int]] = None
    notes: str = ""
    stage_trace: List[Tuple[str, float, str]] = field(default_factory=list)


# ============================================================================
# 1. MODULE 0a: SCHOOL PREPROCESSOR (UP + PLE + SUB + SELFSUB + BCE + BVE)
#    WITH 100% SOUND MODEL RECONSTRUCTION STACK
# ============================================================================

class ReconstructionStack:
    """Exact model reconstruction stack for UP, PLE, BCE, and BVE."""

    def __init__(self) -> None:
        self.ops: List[Tuple] = []

    def push_unit(self, lit: int) -> None:
        self.ops.append(("UNIT", lit))

    def push_pure(self, lit: int) -> None:
        self.ops.append(("PURE", lit))

    def push_blocked(self, lit: int, clause: Clause) -> None:
        self.ops.append(("BLOCKED", lit, clause))

    def push_bve(self, var: int, pos_clauses: List[Clause], neg_clauses: List[Clause]) -> None:
        self.ops.append(("BVE", var, pos_clauses, neg_clauses))

    def reconstruct(self, num_vars: int, model: Dict[int, int]) -> Dict[int, int]:
        out = {v: model.get(v, 0) for v in range(1, num_vars + 1)}
        for op in reversed(self.ops):
            kind = op[0]
            if kind in ("UNIT", "PURE"):
                lit = op[1]
                out[abs(lit)] = 1 if lit > 0 else 0
            elif kind == "BLOCKED":
                lit, cl = op[1], op[2]
                # Check if cl is already satisfied; if not, flip abs(lit) to make lit True
                sat = any(
                    (l > 0 and out[abs(l)] == 1) or (l < 0 and out[abs(l)] == 0)
                    for l in cl
                )
                if not sat:
                    out[abs(lit)] = 1 if lit > 0 else 0
            elif kind == "BVE":
                v, pos_cls, neg_cls = op[1], op[2], op[3]
                # Try v = 1: all pos_cls are automatically satisfied; check neg_cls
                out[v] = 1
                ok_one = all(
                    any((l > 0 and out[abs(l)] == 1) or (l < 0 and out[abs(l)] == 0) for l in cl)
                    for cl in neg_cls
                )
                if not ok_one:
                    out[v] = 0
        return out


def school_preprocess(
    num_vars: int,
    clauses: Sequence[Clause],
    enable_bce_bve: bool = True,
    max_time_sec: float = 0.25,
) -> Tuple[str, List[Clause], ReconstructionStack, Dict[str, int]]:
    """
    Sound school-level preprocessor (Track 14):
      UP + PLE + Subsumption + Self-Subsumption + BCE + BVE (delta_m <= 0).
    Returns (status in {"OPEN","SAT","UNSAT"}, simplified_clauses, recon_stack, stats).
    """
    t0 = time.perf_counter()
    f: List[FrozenSet[int]] = []
    seen_init: Set[FrozenSet[int]] = set()
    for cl in clauses:
        s = frozenset(cl)
        if any(-l in s for l in s):
            continue
        if s not in seen_init:
            seen_init.add(s)
            f.append(s)

    recon = ReconstructionStack()
    stats: Dict[str, int] = defaultdict(int)

    while True:
        if any(len(cl) == 0 for cl in f):
            return "UNSAT", [()], recon, dict(stats)
        if not f:
            return "SAT", [], recon, dict(stats)

        # 1. Fast Unit Propagation (batch all units in one pass!)
        units = [next(iter(cl)) for cl in f if len(cl) == 1]
        if units:
            u_assign: Dict[int, int] = {}
            for u in units:
                v = abs(u)
                want = 1 if u > 0 else 0
                if v in u_assign and u_assign[v] != want:
                    return "UNSAT", [()], recon, dict(stats)
                if v not in u_assign:
                    u_assign[v] = want
                    recon.push_unit(u)
                    stats["UP"] += 1
            new_f: List[FrozenSet[int]] = []
            seen_f: Set[FrozenSet[int]] = set()
            for cl in f:
                sat = False
                rem = []
                for l in cl:
                    v = abs(l)
                    if v in u_assign:
                        if (l > 0 and u_assign[v] == 1) or (l < 0 and u_assign[v] == 0):
                            sat = True
                            break
                    else:
                        rem.append(l)
                if sat:
                    continue
                if not rem:
                    return "UNSAT", [()], recon, dict(stats)
                fs = frozenset(rem)
                if fs not in seen_f:
                    seen_f.add(fs)
                    new_f.append(fs)
            f = new_f
            continue

        # 2. Pure Literal Elimination
        lits_present = {l for cl in f for l in cl}
        pure = [l for l in lits_present if -l not in lits_present]
        if pure:
            p_set = set(pure)
            for l in pure:
                recon.push_pure(l)
            stats["PLE"] += len(pure)
            f = [cl for cl in f if not (cl & p_set)]
            continue

        if (time.perf_counter() - t0) > max_time_sec or not enable_bce_bve or len(f) > 900:
            break

        # 3. Subsumption (fast via literal occurrence index)
        occ: Dict[int, List[int]] = defaultdict(list)
        f.sort(key=len)
        for idx, cl in enumerate(f):
            for l in cl:
                occ[l].append(idx)

        removed: Set[int] = set()
        for i, ci in enumerate(f):
            if i in removed or len(ci) > 6:
                continue
            # Pick rarest literal in ci
            rarest = min(ci, key=lambda l: len(occ[l]))
            for j in occ[rarest]:
                if j > i and j not in removed and ci.issubset(f[j]):
                    removed.add(j)
        if removed:
            stats["Sub"] += len(removed)
            f = [cl for idx, cl in enumerate(f) if idx not in removed]
            continue

        # 4. Self-Subsumption (fast via rarest literal)
        ss_done = False
        for i, ci in enumerate(f):
            if len(ci) > 5:
                continue
            for l in ci:
                rest = ci - {l}
                neg_l = -l
                if not rest:
                    continue
                cand_list = occ[neg_l]
                for j in cand_list:
                    if j != i and rest.issubset(f[j]):
                        f[j] = f[j] - {neg_l}
                        stats["SelfSub"] += 1
                        ss_done = True
                        break
                if ss_done:
                    break
            if ss_done:
                break
        if ss_done:
            f = list(dict.fromkeys(f))
            continue

        if (time.perf_counter() - t0) > max_time_sec:
            break

        # 5. Blocked Clause Elimination (BCE)
        bce_idx = None
        bce_lit = 0
        for idx, cl in enumerate(f):
            if len(cl) > 6:
                continue
            for l in cl:
                opp = occ[-l]
                if len(opp) > 16:
                    continue
                c_rest = cl - {l}
                blocked = True
                for j in opp:
                    if j == idx:
                        continue
                    d_rest = f[j] - {-l}
                    if not any(-x in d_rest for x in c_rest):
                        blocked = False
                        break
                if blocked:
                    bce_idx = idx
                    bce_lit = l
                    break
            if bce_idx is not None:
                break
        if bce_idx is not None:
            recon.push_blocked(bce_lit, tuple(sorted(f[bce_idx], key=lambda x: (abs(x), x))))
            f.pop(bce_idx)
            stats["BCE"] += 1
            continue

        # 6. Bounded Variable Elimination (BVE, delta_m <= 0, max resolvent len <= 6)
        vars_present = sorted({abs(l) for cl in f for l in cl})
        bve_done = False
        for v in vars_present:
            pos_idx = occ[v]
            neg_idx = occ[-v]
            if not pos_idx or not neg_idx:
                continue
            if len(pos_idx) * len(neg_idx) > 25:
                continue
            limit = len(pos_idx) + len(neg_idx)
            resolvents: List[FrozenSet[int]] = []
            too_big = False
            for i in pos_idx:
                ci = f[i] - {v}
                for j in neg_idx:
                    cj = f[j] - {-v}
                    if any(-x in cj for x in ci):
                        continue
                    res = ci | cj
                    if len(res) > 6:
                        too_big = True
                        break
                    resolvents.append(res)
                    if len(resolvents) > limit:
                        too_big = True
                        break
                if too_big:
                    break
            if not too_big:
                pos_cls = [tuple(sorted(f[i], key=lambda x: (abs(x), x))) for i in pos_idx]
                neg_cls = [tuple(sorted(f[j], key=lambda x: (abs(x), x))) for j in neg_idx]
                recon.push_bve(v, pos_cls, neg_cls)
                drop = set(pos_idx) | set(neg_idx)
                f = [cl for idx, cl in enumerate(f) if idx not in drop] + resolvents
                f = list(dict.fromkeys(f))
                stats["BVE"] += 1
                bve_done = True
                break
        if bve_done:
            continue
        break

    out_clauses = [tuple(sorted(cl, key=lambda x: (abs(x), x))) for cl in f]
    return "OPEN", out_clauses, recon, dict(stats)


# ============================================================================
# 2. MODULE 0b: DOMINO PROOF-BY-CONTRADICTION (FL1 & FL2 FORBIDDEN PAIRS)
# ============================================================================

class FastDominoEngine:
    """Fast adjacency-indexed Unit Propagation engine for FL1 & FL2 (Track 14)."""

    def __init__(self, clauses: Sequence[Clause]):
        self.clauses: List[Clause] = []
        self.occ: Dict[int, List[int]] = defaultdict(list)
        self.binary_set: Set[Tuple[int, int]] = set()
        self.active_vars: Set[int] = set()
        for cl in clauses:
            c_int = tuple(sorted(set(cl), key=abs))
            if any(-l in c_int for l in c_int):
                continue
            self.add_clause(c_int)

    def add_clause(self, c_int: Clause) -> bool:
        if len(c_int) == 2:
            key = (min(c_int), max(c_int))
            if key in self.binary_set:
                return False
            self.binary_set.add(key)
        idx = len(self.clauses)
        self.clauses.append(c_int)
        for l in c_int:
            self.occ[l].append(idx)
            self.active_vars.add(abs(l))
        return True

    def propagate(
        self, base_assign: Dict[int, bool], extra_lits: Sequence[int]
    ) -> Tuple[bool, Dict[int, bool]]:
        assign = dict(base_assign)
        q: deque[int] = deque()
        for l in extra_lits:
            v = abs(l)
            val = l > 0
            if v in assign:
                if assign[v] != val:
                    return False, assign
            else:
                assign[v] = val
                q.append(l)

        if not q:
            for cl in self.clauses:
                if len(cl) == 0:
                    return False, assign
                if len(cl) == 1:
                    l = cl[0]
                    v = abs(l)
                    val = l > 0
                    if v in assign:
                        if assign[v] != val:
                            return False, assign
                    else:
                        assign[v] = val
                        q.append(l)

        while q:
            lit = q.popleft()
            for cid in self.occ.get(-lit, ()):
                cl = self.clauses[cid]
                sat = False
                un_lit = 0
                un_cnt = 0
                for l in cl:
                    v = abs(l)
                    if v in assign:
                        if assign[v] == (l > 0):
                            sat = True
                            break
                    else:
                        un_lit = l
                        un_cnt += 1
                        if un_cnt > 1:
                            break
                if sat:
                    continue
                if un_cnt == 0:
                    return False, assign
                if un_cnt == 1:
                    v = abs(un_lit)
                    val = un_lit > 0
                    if v in assign:
                        if assign[v] != val:
                            return False, assign
                    else:
                        assign[v] = val
                        q.append(un_lit)
        return True, assign


def run_fl1(
    clauses: Sequence[Clause],
    max_time_sec: float = 0.25,
) -> Tuple[str, Dict[int, bool]]:
    """Depth-1 Failed Literal Probing."""
    t0 = time.perf_counter()
    eng = FastDominoEngine(clauses)
    ok, forced = eng.propagate({}, [])
    if not ok:
        return "UNSAT", forced

    vars_sorted = sorted(eng.active_vars)
    while True:
        if (time.perf_counter() - t0) > max_time_sec:
            break
        changed = False
        for v in vars_sorted:
            if v in forced:
                continue
            ok_t, _ = eng.propagate(forced, [v])
            ok_f, _ = eng.propagate(forced, [-v])
            if not ok_t and not ok_f:
                return "UNSAT", forced
            if not ok_t:
                ok, forced = eng.propagate(forced, [-v])
                if not ok:
                    return "UNSAT", forced
                changed = True
            elif not ok_f:
                ok, forced = eng.propagate(forced, [v])
                if not ok:
                    return "UNSAT", forced
                changed = True
        if not changed:
            break

    if len(forced) == len(eng.active_vars):
        return "ALL_FORCED_SAT", forced
    return "OPEN", forced


def run_fl2(
    clauses: Sequence[Clause],
    max_rounds: int = 8,
    max_time_sec: float = 0.55,
) -> Tuple[str, Dict[int, bool], int]:
    """
    Depth-2 Failed Literal / Forbidden-Pairs Method (Track 14).
    Strictly sound: returns ("UNSAT" | "ALL_FORCED_SAT" | "OPEN", forced_dict, learned_pairs).
    """
    t0 = time.perf_counter()
    eng = FastDominoEngine(clauses)
    ok, forced = eng.propagate({}, [])
    if not ok:
        return "UNSAT", forced, 0

    vars_sorted = sorted(eng.active_vars)
    learned_pairs = 0

    for _rnd in range(max_rounds):
        if (time.perf_counter() - t0) > max_time_sec:
            break
        # Phase 1: FL1 to fixed point
        fl1_changed = True
        while fl1_changed:
            fl1_changed = False
            for v in vars_sorted:
                if v in forced:
                    continue
                ok_t, _ = eng.propagate(forced, [v])
                ok_f, _ = eng.propagate(forced, [-v])
                if not ok_t and not ok_f:
                    return "UNSAT", forced, learned_pairs
                if not ok_t:
                    ok, forced = eng.propagate(forced, [-v])
                    if not ok:
                        return "UNSAT", forced, learned_pairs
                    fl1_changed = True
                elif not ok_f:
                    ok, forced = eng.propagate(forced, [v])
                    if not ok:
                        return "UNSAT", forced, learned_pairs
                    fl1_changed = True
            if (time.perf_counter() - t0) > max_time_sec:
                return "OPEN", forced, learned_pairs

        free_vars = [v for v in vars_sorted if v not in forced]
        if not free_vars:
            return "ALL_FORCED_SAT", forced, learned_pairs

        # Phase 2: Probe pairs (l1, l2)
        new_pairs = 0
        for idx1, v1 in enumerate(free_vars):
            if v1 in forced:
                continue
            if (time.perf_counter() - t0) > max_time_sec:
                return "OPEN", forced, learned_pairs
            for s1 in (1, -1):
                l1 = s1 * v1
                ok1, st1 = eng.propagate(forced, [l1])
                if not ok1:
                    ok, forced = eng.propagate(forced, [-l1])
                    if not ok:
                        return "UNSAT", forced, learned_pairs
                    new_pairs += 1
                    continue

                for idx2 in range(idx1 + 1, len(free_vars)):
                    v2 = free_vars[idx2]
                    if v2 in forced:
                        continue
                    for s2 in (1, -1):
                        l2 = s2 * v2
                        pair_cl = (min(-l1, -l2), max(-l1, -l2))
                        if pair_cl in eng.binary_set:
                            continue
                        if v2 in st1:
                            if st1[v2] != (l2 > 0):
                                if eng.add_clause(pair_cl):
                                    learned_pairs += 1
                                    new_pairs += 1
                            continue
                        ok2, _ = eng.propagate(st1, [l2])
                        if not ok2:
                            if eng.add_clause(pair_cl):
                                learned_pairs += 1
                                new_pairs += 1
        if new_pairs == 0:
            break

    free_vars = [v for v in vars_sorted if v not in forced]
    if not free_vars:
        return "ALL_FORCED_SAT", forced, learned_pairs
    return "OPEN", forced, learned_pairs


# ============================================================================
# 3. MODULE 1: ALGEBRAIC CORE (F_2-GAUSS, CUTTING PLANES/FARKAS,
#    SPARSE-ANF, BIDIRECTIONAL BVA+GATE)
# ============================================================================

def extract_xors_from_clauses(
    clauses: Sequence[Clause],
    assign: Optional[Dict[int, int]] = None,
    max_arity: int = 4,
) -> List[Tuple[Tuple[int, ...], int, Tuple[int, ...]]]:
    """Extract pure XOR equations (vars, rhs, reason_true_lits) from raw CNF."""
    buckets: Dict[Tuple[int, ...], Dict[int, Set[int]]] = defaultdict(dict)
    for c in clauses:
        active_lits: List[int] = []
        falsified_by: Set[int] = set()
        sat = False
        for lit in c:
            v = abs(lit)
            if assign is not None and v in assign:
                val = assign[v]
                if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                    sat = True
                    break
                falsified_by.add(-lit)
            else:
                active_lits.append(lit)
        if sat:
            continue
        k = len(active_lits)
        if not (2 <= k <= max_arity):
            continue
        seen_vars: Dict[int, int] = {}
        taut = False
        for lit in active_lits:
            v = abs(lit)
            s = 1 if lit > 0 else 0
            if v in seen_vars:
                if seen_vars[v] != s:
                    taut = True
                    break
            else:
                seen_vars[v] = s
        if taut or not (2 <= len(seen_vars) <= max_arity):
            continue
        vs = tuple(sorted(seen_vars.keys()))
        pat = 0
        for idx, v in enumerate(vs):
            if seen_vars[v] == 0:
                pat |= 1 << idx
        if pat not in buckets[vs] or len(falsified_by) < len(buckets[vs][pat]):
            buckets[vs][pat] = falsified_by

    xors: List[Tuple[Tuple[int, ...], int, Tuple[int, ...]]] = []
    for vs, pats in buckets.items():
        k = len(vs)
        needed = 1 << (k - 1)
        if len(pats) < needed:
            continue
        even_pats = [p for p in pats if p.bit_count() % 2 == 0]
        odd_pats = [p for p in pats if p.bit_count() % 2 == 1]
        if len(even_pats) == needed:
            reasons: Set[int] = set()
            for p in even_pats:
                reasons.update(pats[p])
            xors.append((vs, 1, tuple(sorted(reasons))))
        if len(odd_pats) == needed:
            reasons = set()
            for p in odd_pats:
                reasons.update(pats[p])
            xors.append((vs, 0, tuple(sorted(reasons))))
    return xors


def f2_gauss_check(
    xors: Sequence[Tuple[Tuple[int, ...], int, Tuple[int, ...]]],
    assign: Dict[int, int],
) -> Tuple[str, List[Tuple[int, int, Tuple[int, ...]]], Tuple[int, ...]]:
    """Exact Gaussian elimination over F_2 with bitmask provenance tracking."""
    if not xors:
        return "OK", [], ()

    pivots: Dict[int, Tuple[int, int, int]] = {}
    eq_lits: List[Set[int]] = []

    for idx, (vs, rhs, base_reasons) in enumerate(xors):
        mask = 0
        r = rhs & 1
        used_lits: Set[int] = set(base_reasons)
        for v in vs:
            if v in assign:
                val = assign[v]
                r ^= val
                used_lits.add(v if val == 1 else -v)
            else:
                mask ^= 1 << (v - 1)
        eq_lits.append(used_lits)
        src_mask = 1 << idx

        while mask:
            hb = mask.bit_length() - 1
            if hb in pivots:
                pm, pr, ps = pivots[hb]
                mask ^= pm
                r ^= pr
                src_mask ^= ps
            else:
                pivots[hb] = (mask, r, src_mask)
                break
        else:
            if r == 1:
                conflict_lits: Set[int] = set()
                sm = src_mask
                while sm:
                    lsb = sm & -sm
                    e_i = lsb.bit_length() - 1
                    conflict_lits.update(eq_lits[e_i])
                    sm ^= lsb
                return "CONFLICT", [], tuple(sorted(conflict_lits))

    rref: Dict[int, Tuple[int, int, int]] = {}
    for hb in sorted(pivots.keys()):
        mask, r, src_mask = pivots[hb]
        rem = mask ^ (1 << hb)
        while rem:
            lsb = rem & -rem
            b = lsb.bit_length() - 1
            rem ^= lsb
            if b in rref:
                pm, pr, ps = rref[b]
                mask ^= pm
                r ^= pr
                src_mask ^= ps
        rref[hb] = (mask, r, src_mask)

    implied: List[Tuple[int, int, Tuple[int, ...]]] = []
    for hb, (mask, r, src_mask) in rref.items():
        if mask == (1 << hb):
            v = hb + 1
            if v not in assign:
                reason_lits: Set[int] = set()
                sm = src_mask
                while sm:
                    lsb = sm & -sm
                    e_i = lsb.bit_length() - 1
                    reason_lits.update(eq_lits[e_i])
                    sm ^= lsb
                implied.append((v, r, tuple(sorted(reason_lits))))
    return "OK", implied, ()


# --- Module 1b: Cutting Planes / Exact Rational Farkas ---

def _extract_clique_cg_cuts(
    clauses: Sequence[Clause],
) -> Tuple[List[List[int]], Set[Tuple[int, int]], int]:
    adj: Dict[int, Set[int]] = defaultdict(set)
    for c in clauses:
        if len(c) != 2:
            continue
        a, b = -c[0], -c[1]
        if a != b:
            adj[a].add(b)
            adj[b].add(a)
    if not adj:
        return [], set(), 0

    cliques: List[List[int]] = []
    covered_pairs: Set[Tuple[int, int]] = set()
    cg_steps = 0
    nodes = sorted(adj.keys(), key=lambda u: (-len(adj[u]), u))
    seen_cliques: Set[Tuple[int, ...]] = set()

    for start in nodes:
        uncovered = [
            v for v in adj[start]
            if ((start, v) if start < v else (v, start)) not in covered_pairs
        ]
        if len(uncovered) < 2:
            continue
        clique = [start]
        cands = set(adj[start])
        while cands:
            best = max(cands, key=lambda u: (len(adj[u] & cands), -u))
            clique.append(best)
            cands &= adj[best]
        if len(clique) >= 3:
            key = tuple(sorted(clique))
            if key not in seen_cliques:
                seen_cliques.add(key)
                cliques.append(list(key))
                cg_steps += len(key) - 2
                for i in range(len(key)):
                    for j in range(i + 1, len(key)):
                        u, v = key[i], key[j]
                        covered_pairs.add((u, v) if u < v else (v, u))
    return cliques, covered_pairs, cg_steps


def _extract_odd_cycle_5_cuts(clauses: Sequence[Clause]) -> List[Tuple[Dict[int, int], int]]:
    adj: Dict[int, Set[int]] = defaultdict(set)
    for c in clauses:
        if len(c) == 2:
            a, b = -c[0], -c[1]
            if a != b:
                adj[a].add(b)
                adj[b].add(a)
    if not adj or len(adj) > 120:
        return []
    seen_cycles: Set[Tuple[int, ...]] = set()
    cuts: List[Tuple[Dict[int, int], int]] = []
    nodes = sorted(adj.keys())
    for v0 in nodes:
        n0 = adj[v0]
        for v1 in n0:
            if v1 <= v0:
                continue
            n1 = adj[v1]
            for v2 in n1:
                if v2 <= v0 or v2 in n0:
                    continue
                n2 = adj[v2]
                for v3 in n2:
                    if v3 <= v0 or v3 == v1 or v3 in n0 or v3 in n1:
                        continue
                    for v4 in (adj[v3] & n0):
                        if v4 > v1 and v4 not in (v0, v1, v2, v3) and v4 not in n1 and v4 not in n2:
                            key = tuple(sorted((v0, v1, v2, v3, v4)))
                            if key not in seen_cycles:
                                seen_cycles.add(key)
                                coeffs: Dict[int, int] = defaultdict(int)
                                rhs = 2
                                for lit in key:
                                    if lit > 0:
                                        coeffs[lit] += 1
                                    else:
                                        coeffs[-lit] -= 1
                                        rhs -= 1
                                cuts.append((dict(coeffs), rhs))
                                if len(cuts) >= 30:
                                    return cuts
    return cuts


def _simplex_farkas_check(
    ineqs: List[Tuple[Dict[int, int], int]],
) -> Tuple[bool, Optional[List[Fraction]]]:
    """Phase-I Simplex with exact Fraction Farkas dual verification."""
    used_vars = sorted({v for coeffs, _ in ineqs for v in coeffs})
    if not used_vars:
        return True, None
    var_to_col = {v: idx for idx, v in enumerate(used_vars)}
    n = len(used_vars)

    bounded_by_amo: Set[int] = set()
    for coeffs, b in ineqs:
        if b == 1 and all(c >= 1 for c in coeffs.values()):
            bounded_by_amo.update(coeffs.keys())

    all_rows: List[Tuple[Dict[int, int], int]] = list(ineqs)
    for v in used_vars:
        if v not in bounded_by_amo:
            all_rows.append(({v: 1}, 1))
    m = len(all_rows)

    art_rows = [i for i, (_, b) in enumerate(all_rows) if b < 0]
    if not art_rows:
        return True, None

    k = len(art_rows)
    total_cols = n + m + k
    T = [[0.0] * (total_cols + 1) for _ in range(m + 1)]
    basis = [0] * m
    art_idx_map = {row_i: idx for idx, row_i in enumerate(art_rows)}

    for i, (coeffs, b) in enumerate(all_rows):
        if b >= 0:
            for v, c in coeffs.items():
                T[i][var_to_col[v]] = float(c)
            T[i][n + i] = 1.0
            T[i][total_cols] = float(b)
            basis[i] = n + i
        else:
            for v, c in coeffs.items():
                T[i][var_to_col[v]] = float(-c)
            T[i][n + i] = -1.0
            a_col = n + m + art_idx_map[i]
            T[i][a_col] = 1.0
            T[i][total_cols] = float(-b)
            basis[i] = a_col

    for r_idx in range(k):
        T[m][n + m + r_idx] = 1.0
    for row_i in art_rows:
        row = T[row_i]
        obj = T[m]
        for j in range(total_cols + 1):
            if row[j] != 0.0:
                obj[j] -= row[j]

    eps = 1e-9
    max_iters = min(3000, 15 * (m + n))
    for _it in range(max_iters):
        obj = T[m]
        enter = -1
        best_rc = -eps
        for j in range(total_cols):
            if obj[j] < best_rc:
                best_rc = obj[j]
                enter = j
        if enter == -1:
            break

        leave = -1
        min_ratio = float("inf")
        for i in range(m):
            a_ie = T[i][enter]
            if a_ie > eps:
                ratio = T[i][total_cols] / a_ie
                if ratio < min_ratio - 1e-12 or (
                    abs(ratio - min_ratio) <= 1e-12 and basis[i] < basis[leave]
                ):
                    min_ratio = ratio
                    leave = i
        if leave == -1:
            return True, None

        piv = T[leave][enter]
        prow = T[leave]
        inv_piv = 1.0 / piv
        nz_cols: List[int] = []
        for j in range(total_cols + 1):
            vj = prow[j]
            if vj != 0.0:
                nvj = vj * inv_piv
                prow[j] = nvj
                if abs(nvj) > 1e-15:
                    nz_cols.append(j)
        for i in range(m + 1):
            if i == leave:
                continue
            factor = T[i][enter]
            if abs(factor) > 1e-15:
                row = T[i]
                for j in nz_cols:
                    row[j] -= factor * prow[j]
        basis[leave] = enter

    w_opt = -T[m][total_cols]
    if w_opt <= 1e-6:
        return True, None

    raw_weights = [max(0.0, T[m][n + i]) for i in range(m)]
    for denom_lim in (10000, 1000000):
        frac_weights = [
            Fraction(w).limit_denominator(denom_lim) if w > 1e-11 else Fraction(0)
            for w in raw_weights
        ]
        col_sums = [Fraction(0)] * n
        rhs_sum = Fraction(0)
        for w, (coeffs, b) in zip(frac_weights, all_rows):
            if w == 0:
                continue
            rhs_sum += w * b
            for v, c in coeffs.items():
                col_sums[var_to_col[v]] += w * c
        if rhs_sum < 0 and all(s >= 0 for s in col_sums):
            return False, frac_weights

    return True, None


def cutting_planes_farkas_refute(clauses: Sequence[Clause]) -> Tuple[bool, int]:
    """
    Sound Cutting Planes / Farkas refuter (Track 4/5):
    Derives Chvatal-Gomory clique cuts + induced C_5 cuts, then checks LP feasibility
    with exact rational Fraction Farkas dual verification!
    """
    if len(clauses) > 650:
        return False, 0
    active_vars = {abs(l) for c in clauses for l in c}
    if len(active_vars) > 160:
        return False, 0

    cliques, covered_pairs, cg_steps = _extract_clique_cg_cuts(clauses)
    c5_cuts = _extract_odd_cycle_5_cuts(clauses) if len(cliques) > 0 else []

    # Only worth running LP if there are clique cuts or small clause count with negative clauses
    if not cliques and len(clauses) > 120:
        return False, 0

    ineqs: List[Tuple[Dict[int, int], int]] = []
    for clq in cliques:
        coeffs: Dict[int, int] = defaultdict(int)
        rhs = 1
        for lit in clq:
            if lit > 0:
                coeffs[lit] += 1
            else:
                coeffs[-lit] -= 1
                rhs -= 1
        ineqs.append((dict(coeffs), rhs))
    ineqs.extend(c5_cuts)
    cg_steps += len(c5_cuts)

    for c in clauses:
        if len(c) == 0:
            return True, cg_steps
        if len(c) == 2:
            a, b = -c[0], -c[1]
            if ((a, b) if a < b else (b, a)) in covered_pairs:
                continue
        coeffs = defaultdict(int)
        rhs = -1
        for lit in c:
            if lit > 0:
                coeffs[lit] -= 1
            else:
                coeffs[-lit] += 1
                rhs += 1
        ineqs.append((dict(coeffs), rhs))

    if len(ineqs) > 350:
        return False, cg_steps

    feasible, cert = _simplex_farkas_check(ineqs)
    return (not feasible and cert is not None), cg_steps


# --- Module 1c: Sparse-ANF (Fast Mobius + Dynamic-Column Sparse F_2 Gauss) & BVA+Gate ---

def _fast_mobius_anf(
    cluster_vars: Tuple[int, ...],
    local_clauses: List[Clause],
) -> Tuple[List[Tuple[int, ...]], List[Tuple[Tuple[int, ...], int]]]:
    k = len(cluster_vars)
    v_to_idx = {v: i for i, v in enumerate(cluster_vars)}

    c_masks: List[Tuple[int, int]] = []
    for c in local_clauses:
        pm = 0
        nm = 0
        for lit in c:
            idx = v_to_idx[abs(lit)]
            if lit > 0:
                pm |= 1 << idx
            else:
                nm |= 1 << idx
        c_masks.append((pm, nm))

    size = 1 << k
    U = [0] * size
    sat_assigns: List[int] = []
    for a in range(size):
        unsat = False
        for pm, nm in c_masks:
            if ((a & pm) == 0) and ((~a & nm) == 0):
                unsat = True
                break
        if unsat:
            U[a] = 1
        else:
            sat_assigns.append(a)

    if not sat_assigns:
        return [()], []

    anf = list(U)
    for i in range(k):
        step = 1 << i
        for mask in range(size):
            if mask & step:
                anf[mask] ^= anf[mask ^ step]

    anf_monos: List[Tuple[int, ...]] = []
    for mask in range(size):
        if anf[mask]:
            anf_monos.append(tuple(cluster_vars[i] for i in range(k) if (mask >> i) & 1))

    # Extract pure linear F_2 vanishing equations on sat_assigns
    lin_pivs: Dict[int, int] = {}
    for a in sat_assigns:
        row = 1 | (a << 1)
        while row:
            hb = row.bit_length() - 1
            if hb in lin_pivs:
                row ^= lin_pivs[hb]
            else:
                lin_pivs[hb] = row
                break
    rref: Dict[int, int] = {}
    for hb in sorted(lin_pivs.keys()):
        row = lin_pivs[hb]
        rem = row ^ (1 << hb)
        while rem:
            lsb = rem & -rem
            b = lsb.bit_length() - 1
            rem ^= lsb
            if b in rref:
                row ^= rref[b]
        rref[hb] = row
    piv_cols = set(rref.keys())
    lin_eqs: List[Tuple[Tuple[int, ...], int]] = []
    for fc in range(k + 1):
        if fc in piv_cols:
            continue
        vec = 1 << fc
        for hb, prow in rref.items():
            if (prow >> fc) & 1:
                vec |= 1 << hb
        rhs = vec & 1
        vs = tuple(cluster_vars[i] for i in range(k) if (vec >> (i + 1)) & 1)
        if vs:
            lin_eqs.append((vs, rhs))
    return anf_monos, lin_eqs


def run_sparse_anf_refute(
    clauses: Sequence[Clause],
    max_cluster_size: int = 10,
    max_anf_terms: int = 48,
    max_time_sec: float = 0.45,
) -> Tuple[str, List[int], str]:
    """
    Sparse Factorized Algebra (Track 5): Fast Mobius ANF + dynamic-column sparse F_2 Gauss.
    Returns ("UNSAT" | "OPEN", implied_unit_lits, info_str).
    """
    t0 = time.perf_counter()
    if len(clauses) > 1000:
        return "OPEN", [], "skipped(large)"

    clause_varsets = [frozenset(abs(l) for l in c) for c in clauses]
    var_to_clauses: Dict[int, List[int]] = defaultdict(list)
    for idx, vs in enumerate(clause_varsets):
        for v in vs:
            var_to_clauses[v].append(idx)

    candidate_clusters: Set[frozenset] = set()
    for vs in clause_varsets:
        if 3 <= len(vs) <= max_cluster_size:
            candidate_clusters.add(vs)

    # Exact (l-1)-literal skeleton merging (discovers AND_d / OR_d / S-box blocks blindly!)
    lit_skeletons: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
    for idx, c in enumerate(clauses):
        if 3 <= len(c) <= max_cluster_size - 1:
            sc = tuple(sorted(c))
            for omit in range(len(sc)):
                skel = sc[:omit] + sc[omit + 1 :]
                lit_skeletons[skel].append(idx)

    for _skel, idxs in lit_skeletons.items():
        if len(idxs) >= 2:
            merged: Set[int] = set()
            for ci in idxs[:16]:
                merged.update(clause_varsets[ci])
                if len(merged) > max_cluster_size:
                    break
            if 3 <= len(merged) <= max_cluster_size:
                candidate_clusters.add(frozenset(merged))

    sorted_clusters = sorted(candidate_clusters, key=len, reverse=True)
    maximal_clusters: List[frozenset] = []
    for cl in sorted_clusters:
        if any(cl <= big for big in maximal_clusters):
            continue
        maximal_clusters.append(cl)
        if len(maximal_clusters) >= 260:
            break

    sparse_eqs: List[Tuple[Tuple[int, ...], ...]] = []
    seen_eqs: Set[Tuple[Tuple[int, ...], ...]] = set()
    max_deg = 0

    for cl in maximal_clusters:
        if (time.perf_counter() - t0) > max_time_sec:
            break
        cand_idxs: Set[int] = set()
        for v in cl:
            cand_idxs.update(var_to_clauses[v])
        loc_clauses = [clauses[ci] for ci in cand_idxs if clause_varsets[ci] <= cl]
        if len(loc_clauses) < 2:
            continue
        anf_monos, lin_eqs = _fast_mobius_anf(tuple(sorted(cl)), loc_clauses)
        if anf_monos == [()]:
            return "UNSAT", [], "local_unsat"
        if 1 <= len(anf_monos) <= max_anf_terms:
            eq_key = tuple(sorted(anf_monos))
            if eq_key not in seen_eqs:
                seen_eqs.add(eq_key)
                sparse_eqs.append(eq_key)
                for m in eq_key:
                    if len(m) > max_deg:
                        max_deg = len(m)
        for vs, rhs in lin_eqs:
            eq_m = [() for _ in range(rhs)] + [(v,) for v in vs]
            eq_key = tuple(sorted(eq_m))
            if eq_key not in seen_eqs:
                seen_eqs.add(eq_key)
                sparse_eqs.append(eq_key)
                if max_deg < 1:
                    max_deg = 1

    if not sparse_eqs:
        return "OPEN", [], "0eq"

    all_monos: Set[Tuple[int, ...]] = {()}
    for eq in sparse_eqs:
        all_monos.update(eq)
    mono_list = sorted(all_monos, key=lambda m: (len(m), m))
    mono_to_bit = {m: i for i, m in enumerate(mono_list)}

    pivots: Dict[int, int] = {}
    for eq in sparse_eqs:
        row = 0
        for m in eq:
            row ^= 1 << mono_to_bit[m]
        while row:
            hb = row.bit_length() - 1
            if hb in pivots:
                row ^= pivots[hb]
            else:
                pivots[hb] = row
                break
        if 0 in pivots and pivots[0] == 1:
            return "UNSAT", [], f"anf({len(sparse_eqs)}eq,{len(mono_list)}cols,d<={max_deg})"

    rref: Dict[int, int] = {}
    for hb in sorted(pivots.keys()):
        row = pivots[hb]
        rem = row ^ (1 << hb)
        while rem:
            lsb = rem & -rem
            b = lsb.bit_length() - 1
            rem ^= lsb
            if b in rref:
                row ^= rref[b]
        rref[hb] = row

    if 0 in rref and rref[0] == 1:
        return "UNSAT", [], f"anf({len(sparse_eqs)}eq,{len(mono_list)}cols,d<={max_deg})"

    implied_units: List[int] = []
    for hb, row in rref.items():
        m = mono_list[hb]
        if len(m) == 1:
            if row == (1 << hb):
                implied_units.append(-m[0])
            elif row == ((1 << hb) | 1):
                implied_units.append(m[0])
    return "OPEN", implied_units, f"anf({len(sparse_eqs)}eq,{len(mono_list)}cols,u={len(implied_units)})"


def run_bva_gate_f2_refute(
    num_vars: int,
    clauses: Sequence[Clause],
    max_ext: int = 35,
    max_time_sec: float = 0.25,
) -> Tuple[str, int, str]:
    """
    Bidirectional BVA+Gate Folding (Track 6) -> F_2 Gaussian check.
    100% equisatisfiable Extended Resolution steps; if F_2 refutes the folded CNF,
    the original CNF is provably UNSAT!
    """
    t0 = time.perf_counter()
    if len(clauses) > 700 or len(clauses) < 12:
        return "OPEN", 0, "skipped"

    cur_clauses = canonicalize_clauses(clauses)
    cur_v = num_vars
    ext_added = 0

    for _step in range(max_ext):
        if (time.perf_counter() - t0) > max_time_sec:
            break
        lit_to_res: Dict[int, Set[Clause]] = defaultdict(set)
        res_to_lits: Dict[Clause, Set[int]] = defaultdict(set)
        occ: Dict[int, Set[int]] = defaultdict(set)
        for ci, cl in enumerate(cur_clauses):
            for idx, lit in enumerate(cl):
                occ[lit].add(ci)
                res = cl[:idx] + cl[idx + 1 :]
                lit_to_res[lit].add(res)
                res_to_lits[res].add(lit)

        active_res = {r for r, ls in res_to_lits.items() if len(ls) >= 2}
        if not active_res:
            break

        seeds = sorted(
            ((len(rset & active_res), lit) for lit, rset in lit_to_res.items() if len(rset & active_res) >= 2),
            reverse=True,
        )
        best_cand = None
        visited: Set[FrozenSet[int]] = set()
        for _act, seed_lit in seeds[:40]:
            m_lit = [seed_lit]
            m_lit_set = {seed_lit}
            m_cls = lit_to_res[seed_lit] & active_res
            while True:
                counts: Dict[int, int] = defaultdict(int)
                for res in m_cls:
                    for lit2 in res_to_lits[res]:
                        if lit2 not in m_lit_set and -lit2 not in m_lit_set:
                            counts[lit2] += 1
                if not counts:
                    break
                best_l2, best_q2 = None, 0
                for lit2, q2 in counts.items():
                    if q2 >= 2 and q2 > best_q2:
                        best_q2 = q2
                        best_l2 = lit2
                if best_l2 is None:
                    break
                p_old, q_old = len(m_lit), len(m_cls)
                if p_old >= 2 and ((p_old) * best_q2 - (p_old + 2)) < ((p_old - 1) * q_old - (p_old + 1)):
                    break
                m_lit.append(best_l2)
                m_lit_set.add(best_l2)
                m_cls = m_cls & lit_to_res[best_l2]

                key = frozenset(m_lit)
                if key in visited:
                    continue
                visited.add(key)
                p, q_plus = len(m_lit), len(m_cls)
                comp_sets = [occ.get(-l, set()) for l in m_lit]
                comp_idx = set.intersection(*comp_sets) if comp_sets else set()
                q_minus = len(comp_idx)
                dm_net = (p - 1) * q_plus - (p + 1)
                dl_net = (p - 1) * sum(len(d) + 1 for d in m_cls) + (p - 1) * q_minus - (3 * p + 1)
                if dm_net > 0 or (dm_net == 0 and dl_net > 0):
                    score = (dm_net + (q_minus > 0) * p, dl_net, p)
                    if best_cand is None or score > best_cand[0]:
                        best_cand = (score, list(m_lit), set(m_cls), set(comp_idx))

        if best_cand is None:
            break
        _, m_lit, m_cls, comp_idx = best_cand
        cur_v += 1
        z = cur_v
        ext_added += 1

        to_remove = {
            tuple(sorted(res + (lit,), key=lambda x: (abs(x), x)))
            for lit in m_lit for res in m_cls
        }
        neg_block = {-l for l in m_lit}
        new_db: List[Clause] = []
        for ci, cl in enumerate(cur_clauses):
            if cl in to_remove:
                continue
            if ci in comp_idx:
                rem = tuple(l for l in cl if l not in neg_block)
                new_db.append(tuple(sorted(rem + (z,), key=lambda x: (abs(x), x))))
            else:
                new_db.append(cl)
        for lit in m_lit:
            new_db.append(tuple(sorted((lit, z), key=lambda x: (abs(x), x))))
        new_db.append(tuple(sorted(tuple(-l for l in m_lit) + (-z,), key=lambda x: (abs(x), x))))
        for res in m_cls:
            new_db.append(tuple(sorted(res + (-z,), key=lambda x: (abs(x), x))))
        cur_clauses = canonicalize_clauses(new_db)

    if ext_added > 0:
        xors = extract_xors_from_clauses(cur_clauses, None, max_arity=4)
        if xors:
            st, _, _ = f2_gauss_check(xors, {})
            if st == "CONFLICT":
                return "UNSAT", ext_added, f"bva_ext={ext_added},xors={len(xors)}"
    return "OPEN", ext_added, f"bva_ext={ext_added}"


# ============================================================================
# 4. MODULE 2: TOPOLOGICAL TELESCOPE (MWU HOT-CORE -> FIBERED SHEAF H^2)
# ============================================================================

def _clauses_to_0idx(clauses: Sequence[Clause]) -> Tuple[List[int], List[List[Tuple[int, bool]]]]:
    """Compact reindexing of active variables 1..n -> 0..k-1 for MWU/CTDS/Sheaf."""
    orig_vars = sorted({abs(l) for cl in clauses for l in cl})
    v_map = {v: i for i, v in enumerate(orig_vars)}
    out: List[List[Tuple[int, bool]]] = [
        [(v_map[abs(l)], l > 0) for l in cl] for cl in clauses
    ]
    return orig_vars, out


def run_mwu_hot_core(
    clauses: Sequence[Clause],
    rounds: int = 240,
    eta: float = 0.30,
    local_steps: int = 14,
    max_time_sec: float = 0.30,
    seed: int = 42,
) -> Tuple[bool, Optional[Dict[int, int]], List[float]]:
    """
    Adversarial MWU Game (Track 13):
      - Simultaneously tries to find a SAT model (returns solved=True + verified model if found!)
      - Produces clause hot-core distribution q_bar (used by Sheaf Hot-Core & MWU-VSIDS!).
    """
    t0 = time.perf_counter()
    orig_vars, cl0 = _clauses_to_0idx(clauses)
    n_v = len(orig_vars)
    m_cnt = len(cl0)
    if m_cnt == 0:
        return True, {}, []

    rng = random.Random(seed)
    var_clauses: List[List[Tuple[int, bool]]] = [[] for _ in range(n_v)]
    for ci, cl in enumerate(cl0):
        for v, pos in cl:
            var_clauses[v].append((ci, pos))

    log_q = [0.0] * m_cnt
    q_sum_avg = [0.0] * m_cnt

    def init_x():
        xx = [rng.randint(0, 1) for _ in range(n_v)]
        sc = [sum(1 for v, pos in cl if (xx[v] == 1) == pos) for cl in cl0]
        unsat_l = [ci for ci in range(m_cnt) if sc[ci] == 0]
        unsat_p = [-1] * m_cnt
        for idx, ci in enumerate(unsat_l):
            unsat_p[ci] = idx
        return xx, sc, unsat_l, unsat_p

    x, sat_count, unsat_list, unsat_pos = init_x()

    def flip_var(v: int) -> None:
        nv = 1 - x[v]
        x[v] = nv
        for ci, pos in var_clauses[v]:
            if (nv == 1) == pos:
                if sat_count[ci] == 0:
                    p = unsat_pos[ci]
                    last = unsat_list.pop()
                    if p < len(unsat_list):
                        unsat_list[p] = last
                        unsat_pos[last] = p
                    unsat_pos[ci] = -1
                sat_count[ci] += 1
            else:
                sat_count[ci] -= 1
                if sat_count[ci] == 0:
                    unsat_pos[ci] = len(unsat_list)
                    unsat_list.append(ci)

    def delta_loss(v: int, q: List[float]) -> float:
        nv = 1 - x[v]
        dl = 0.0
        for ci, pos in var_clauses[v]:
            sc = sat_count[ci]
            if (nv == 1) == pos:
                if sc == 0:
                    dl -= q[ci]
            else:
                if sc == 1:
                    dl += q[ci]
        return dl

    done_rounds = 0
    for t in range(rounds):
        if (time.perf_counter() - t0) > max_time_sec:
            break
        max_lq = max(log_q)
        exps = [math.exp(lw - max_lq) for lw in log_q]
        inv_s = 1.0 / sum(exps)
        q = [e * inv_s for e in exps]

        if t > 0 and t % 80 == 0:
            x, sat_count, unsat_list, unsat_pos = init_x()

        for _ in range(local_steps):
            if not unsat_list:
                model = {orig_vars[i]: x[i] for i in range(n_v)}
                if verify_model(clauses, model):
                    return True, model, q
            if rng.random() < 0.70 and len(unsat_list) <= 32:
                target_ci = max(unsat_list, key=lambda ci: q[ci])
            else:
                target_ci = unsat_list[rng.randrange(len(unsat_list))]
            cand_vars = [v for v, _ in cl0[target_ci]]
            best_v = cand_vars[0]
            best_d = delta_loss(best_v, q)
            for v in cand_vars[1:]:
                d = delta_loss(v, q)
                if d < best_d:
                    best_d = d
                    best_v = v
            if best_d > 0.0 and rng.random() < 0.40:
                best_v = cand_vars[rng.randrange(len(cand_vars))]
            flip_var(best_v)

        if not unsat_list:
            model = {orig_vars[i]: x[i] for i in range(n_v)}
            if verify_model(clauses, model):
                return True, model, q

        done_rounds += 1
        for ci in range(m_cnt):
            q_sum_avg[ci] += q[ci]
        for ci in unsat_list:
            log_q[ci] += eta
        mean_lq = sum(log_q) / m_cnt
        log_q = [max(-12.0, min(12.0, lw - mean_lq)) for lw in log_q]

    if done_rounds == 0:
        return False, None, [1.0 / m_cnt] * m_cnt
    q_bar = [val / done_rounds for val in q_sum_avg]
    return False, None, q_bar


def _detect_sound_alo_domain_subformula(cl0: Sequence[List[Tuple[int, bool]]]):
    """Blind 100%-sound ALO + negative-binary finite-domain extractor (Track 13)."""
    bin_neg_deg: Dict[int, int] = defaultdict(int)
    bin_neg_clauses: List[Tuple[int, int]] = []
    for cl in cl0:
        if len(cl) == 2 and (not cl[0][1]) and (not cl[1][1]) and cl[0][0] != cl[1][0]:
            u, v = cl[0][0], cl[1][0]
            bin_neg_deg[u] += 1
            bin_neg_deg[v] += 1
            bin_neg_clauses.append((u, v))
    if len(bin_neg_clauses) < 6:
        return None

    cand_alo = []
    for cl in cl0:
        if len(cl) in (3, 4) and all(pos for _, pos in cl):
            vs = [v for v, _ in cl]
            score = sum(bin_neg_deg[v] for v in vs)
            if score >= len(vs):
                cand_alo.append((score, vs))
    cand_alo.sort(key=lambda x: x[0], reverse=True)

    var_to_group: Dict[int, Tuple[int, int]] = {}
    group_sizes: List[int] = []
    for _sc, vs in cand_alo:
        if all(v not in var_to_group for v in vs):
            gid = len(group_sizes)
            group_sizes.append(len(vs))
            for idx_val, v in enumerate(vs):
                var_to_group[v] = (gid, idx_val)

    n_groups = len(group_sizes)
    if n_groups < 4:
        return None

    group_adj: List[Set[int]] = [set() for _ in range(n_groups)]
    forbidden: Dict[Tuple[int, int], Set[Tuple[int, int]]] = defaultdict(set)
    used_bin = 0
    for u, v in bin_neg_clauses:
        if u in var_to_group and v in var_to_group:
            g0, d0 = var_to_group[u]
            g1, d1 = var_to_group[v]
            if g0 != g1:
                if g0 > g1:
                    g0, g1, d0, d1 = g1, g0, d1, d0
                group_adj[g0].add(g1)
                group_adj[g1].add(g0)
                forbidden[(g0, g1)].add((d0, d1))
                used_bin += 1
    if used_bin < n_groups:
        return None

    patches_vars: List[List[int]] = []
    stalks: List[List[Tuple[int, ...]]] = []
    for g in range(n_groups):
        if not group_adj[g]:
            continue
        nbrs = sorted(group_adj[g], key=lambda nb: len(group_adj[nb]), reverse=True)
        p_vars = [g]
        tot = group_sizes[g]
        for nb in nbrs:
            if tot * group_sizes[nb] <= 750 and len(p_vars) < 6:
                p_vars.append(nb)
                tot *= group_sizes[nb]
        p_vars.sort()
        k = len(p_vars)
        local_forb = []
        for i in range(k):
            for j in range(i + 1, k):
                pair = (p_vars[i], p_vars[j])
                if pair in forbidden:
                    local_forb.append((i, j, forbidden[pair]))
        valid: List[Tuple[int, ...]] = []
        dims = [group_sizes[gv] for gv in p_vars]
        cur = [0] * k

        def dfs(pos: int):
            if pos == k:
                valid.append(tuple(cur))
                return
            for val_d in range(dims[pos]):
                cur[pos] = val_d
                ok = True
                for i, j, fset in local_forb:
                    if j == pos and (cur[i], cur[j]) in fset:
                        ok = False
                        break
                if ok:
                    dfs(pos + 1)

        dfs(0)
        patches_vars.append(p_vars)
        stalks.append(valid)

    covered_edges = set()
    for pv in patches_vars:
        ps = set(pv)
        for pair in forbidden:
            if pair[0] in ps and pair[1] in ps:
                covered_edges.add(pair)
    for (g0, g1), fset in forbidden.items():
        if (g0, g1) not in covered_edges:
            valid_e = [
                (d0, d1) for d0 in range(group_sizes[g0]) for d1 in range(group_sizes[g1])
                if (d0, d1) not in fset
            ]
            patches_vars.append([g0, g1])
            stalks.append(valid_e)
    return patches_vars, stalks


def _build_star_patches_cnf(cl0: Sequence[List[Tuple[int, bool]]], max_patch_vars: int = 6):
    active_vars = sorted({v for cl in cl0 for v, _ in cl})
    var_to_clauses: Dict[int, List[int]] = {v: [] for v in active_vars}
    for idx, cl in enumerate(cl0):
        for v, _ in cl:
            var_to_clauses[v].append(idx)

    patches_vars: List[List[int]] = []
    stalks: List[List[int]] = []
    seen_sets: Set[Tuple[int, ...]] = set()
    for v in active_vars:
        p_vars = {v}
        for ci in sorted(var_to_clauses[v], key=lambda c: len(cl0[c])):
            c_vs = {u for u, _ in cl0[ci]}
            if len(p_vars | c_vs) <= max_patch_vars:
                p_vars |= c_vs
        p_tuple = tuple(sorted(p_vars))
        if p_tuple in seen_sets:
            continue
        seen_sets.add(p_tuple)
        p_set = set(p_tuple)
        local_cls = [cl for cl in cl0 if all(u in p_set for u, _ in cl)]
        v_pos = {u: i for i, u in enumerate(p_tuple)}
        valid = [
            mask for mask in range(1 << len(p_tuple))
            if all(any((((mask >> v_pos[u]) & 1) == 1) == pos for u, pos in cl) for cl in local_cls)
        ]
        patches_vars.append(list(p_tuple))
        stalks.append(valid)

    # Complete cover
    patch_sets = [set(pv) for pv in patches_vars]
    for cl in cl0:
        c_vs = {u for u, _ in cl}
        if len(c_vs) > 8 or any(c_vs <= ps for ps in patch_sets):
            continue
        p_tuple = tuple(sorted(c_vs))
        if p_tuple not in seen_sets:
            seen_sets.add(p_tuple)
            p_set = set(p_tuple)
            local_cls = [c for c in cl0 if all(u in p_set for u, _ in c)]
            v_pos = {u: i for i, u in enumerate(p_tuple)}
            valid = [
                mask for mask in range(1 << len(p_tuple))
                if all(any((((mask >> v_pos[u]) & 1) == 1) == pos for u, pos in c) for c in local_cls)
            ]
            patches_vars.append(list(p_tuple))
            stalks.append(valid)
            patch_sets.append(p_set)
    return patches_vars, stalks


def _run_sheaf_holonomy(
    patches_vars: List[List[int]],
    stalks: List[List],
    is_tuple_state: bool = False,
    max_cycles: int = 100,
    max_cycle_len: int = 7,
    fiber_hubs: int = 2,
    deadline: float = 0.0,
) -> Tuple[bool, str]:
    """Sound Sheaf Obstruction Engine: AC -> 1-Cycle Holonomy -> H^2 Hub Fiber."""
    P = len(patches_vars)
    if P == 0:
        return False, "empty"
    if any(len(st) == 0 for st in stalks):
        return True, "AC"

    pos_maps = [{v: i for i, v in enumerate(pv)} for pv in patches_vars]
    adj = [[] for _ in range(P)]
    adj_lookup = [{} for _ in range(P)]
    for i in range(P):
        si = set(patches_vars[i])
        for j in range(i + 1, P):
            shared = sorted(si & set(patches_vars[j]))
            if shared:
                pi = [pos_maps[i][v] for v in shared]
                pj = [pos_maps[j][v] for v in shared]
                adj[i].append((j, pi, pj))
                adj[j].append((i, pj, pi))
                adj_lookup[i][j] = (pi, pj)
                adj_lookup[j][i] = (pj, pi)

    def restrict(state, idxs):
        if is_tuple_state:
            return tuple(state[k] for k in idxs)
        res = 0
        for b, k in enumerate(idxs):
            if (state >> k) & 1:
                res |= 1 << b
        return res

    cycles = []
    seen_cycles = set()
    roots = list(range(0, P, max(1, P // 12)))
    for root in roots:
        parent = {root: None}
        depth = {root: 0}
        bfs = deque([root])
        while bfs and len(cycles) < max_cycles:
            u = bfs.popleft()
            if depth[u] * 2 + 1 > max_cycle_len:
                continue
            for v, _, _ in adj[u]:
                if v not in parent:
                    parent[v] = u
                    depth[v] = depth[u] + 1
                    bfs.append(v)
                elif v != parent[u] and u < v:
                    path_u, cur = [], u
                    while cur is not None:
                        path_u.append(cur)
                        cur = parent[cur]
                    set_u = {node: idx for idx, node in enumerate(path_u)}
                    path_v, cur = [], v
                    while cur not in set_u:
                        path_v.append(cur)
                        cur = parent[cur]
                    cyc = path_u[: set_u[cur] + 1] + list(reversed(path_v))
                    if 3 <= len(cyc) <= max_cycle_len:
                        m1 = min(range(len(cyc)), key=lambda idx: cyc[idx])
                        rot1 = tuple(cyc[m1:] + cyc[:m1])
                        rev = list(reversed(cyc))
                        m2 = min(range(len(rev)), key=lambda idx: rev[idx])
                        rot2 = tuple(rev[m2:] + rev[:m2])
                        key = min(rot1, rot2)
                        if key not in seen_cycles:
                            seen_cycles.add(key)
                            cycles.append(list(key))

    def prune_state(active, run_cycles=True) -> Tuple[bool, bool]:
        def run_ac() -> bool:
            q = deque(range(P))
            in_q = [True] * P
            while q:
                u = q.popleft()
                in_q[u] = False
                if not active[u]:
                    return False
                for v, pu, pv in adj[u]:
                    proj_u = {restrict(st, pu) for st in active[u]}
                    new_v = [st for st in active[v] if restrict(st, pv) in proj_u]
                    if len(new_v) < len(active[v]):
                        active[v] = new_v
                        if not new_v:
                            return False
                        if not in_q[v]:
                            q.append(v)
                            in_q[v] = True
            return True

        if not run_ac():
            return False, True
        if not run_cycles:
            return True, False

        def transport_cycle(cyc):
            start = cyc[0]
            k0 = len(active[start])
            reach = [1 << a for a in range(k0)]
            L = len(cyc)
            for step in range(L):
                u = cyc[step]
                v = cyc[(step + 1) % L]
                pu, pv = adj_lookup[u][v]
                proj_v_map = {}
                for b, st_v in enumerate(active[v]):
                    key = restrict(st_v, pv)
                    proj_v_map[key] = proj_v_map.get(key, 0) | (1 << b)
                u_to_v = [proj_v_map.get(restrict(st_u, pu), 0) for st_u in active[u]]
                new_reach = [0] * k0
                for a in range(k0):
                    rmask = reach[a]
                    out = 0
                    while rmask:
                        lsb = rmask & -rmask
                        out |= u_to_v[lsb.bit_length() - 1]
                        rmask ^= lsb
                    new_reach[a] = out
                reach = new_reach
            return [a for a in range(k0) if (reach[a] >> a) & 1]

        changed = True
        iters = 0
        while changed and iters < 5:
            if deadline and time.perf_counter() > deadline:
                return True, False
            changed = False
            iters += 1
            for cyc in cycles:
                u0 = cyc[0]
                if not active[u0]:
                    return False, False
                surv = transport_cycle(cyc)
                if len(surv) < len(active[u0]):
                    active[u0] = [active[u0][i] for i in surv]
                    changed = True
                    if not active[u0] or not run_ac():
                        return False, False
        return True, False

    active = [list(st) for st in stalks]
    alive, by_ac = prune_state(active, run_cycles=True)
    if not alive:
        return True, ("AC" if by_ac else "1-Cycle")

    ranked_hubs = sorted(range(P), key=lambda i: (len(adj[i]), -len(active[i])), reverse=True)
    for hub in ranked_hubs[:fiber_hubs]:
        if len(active[hub]) > 140:
            continue
        surviving = []
        for s_sec in active[hub]:
            if deadline and time.perf_counter() > deadline:
                return False, "timeout"
            sub_active = [list(st) for st in active]
            sub_active[hub] = [s_sec]
            sub_alive, _ = prune_state(sub_active, run_cycles=True)
            if sub_alive:
                surviving.append(s_sec)
        active[hub] = surviving
        if not surviving:
            return True, "Fiber(H2)"
        alive2, _ = prune_state(active, run_cycles=True)
        if not alive2:
            return True, "Fiber(H2)"
    return False, "alive"


def run_hot_core_sheaf(
    clauses: Sequence[Clause],
    weights: Sequence[float],
    up_ple_clauses: Optional[Sequence[Clause]] = None,
    max_time_sec: float = 0.45,
) -> Tuple[bool, str]:
    """
    2-Stage Topological Telescope (Track 13):
      1. Blind Sound ALO-Domain Fiber(H2) on structure-preserving (pre-BVE) clauses
         (runs tightest full-constraint tau=1.0 first for clean CSPs like Mycielski M5,
          falling back to hot-core ladder on large decoy-contaminated instances).
      2. MWU Hot-Core Complete-Cover CNF Fiber(H2) for compact non-ALO formulas (e.g. Ramsey).
    """
    t0 = time.perf_counter()

    # 1. Sound ALO-Domain Fiber(H2) on pre-BVE clauses (0ms overhead if no ALO structure!)
    alo_src = up_ple_clauses if up_ple_clauses is not None else clauses
    _, cl0_alo = _clauses_to_0idx(alo_src)
    dom_full = _detect_sound_alo_domain_subformula(cl0_alo)
    if dom_full is not None:
        pv_d, st_d = dom_full
        alo_deadline = time.perf_counter() + 2.8
        if len(pv_d) <= 28:
            ref, mode = _run_sheaf_holonomy(
                pv_d, st_d, is_tuple_state=True, max_cycles=60,
                max_cycle_len=6, fiber_hubs=2, deadline=alo_deadline,
            )
            if ref:
                return True, f"ALO-Domain-{mode}(P={len(pv_d)})"
        else:
            # Large noisy CSP: extract MWU hot-core on alo_src
            _, _, q_alo = run_mwu_hot_core(alo_src, rounds=260, max_time_sec=0.30, seed=42)
            ranked_a = sorted(range(len(cl0_alo)), key=lambda i: q_alo[i], reverse=True)
            tot_a = sum(q_alo) + 1e-15
            for tau in (0.85, 0.94):
                if time.perf_counter() > alo_deadline:
                    break
                acc, k = 0.0, 0
                while k < len(cl0_alo) and acc < tau * tot_a:
                    acc += q_alo[ranked_a[k]]
                    k += 1
                dom_sub = _detect_sound_alo_domain_subformula([cl0_alo[i] for i in ranked_a[:k]])
                if dom_sub is not None and len(dom_sub[0]) <= 28:
                    ref, mode = _run_sheaf_holonomy(
                        dom_sub[0], dom_sub[1], is_tuple_state=True, max_cycles=60,
                        max_cycle_len=6, fiber_hubs=2, deadline=alo_deadline,
                    )
                    if ref:
                        return True, f"ALO-HotCore-{mode}(k={k})"

    # 2. Complete-Cover CNF Fiber(H2) on MWU Hot-Core (for compact non-ALO formulas)
    deadline = t0 + max_time_sec
    _, cl0 = _clauses_to_0idx(clauses)
    m_cnt = len(cl0)
    if m_cnt == 0:
        return False, "empty"

    ranked = sorted(range(m_cnt), key=lambda i: weights[i], reverse=True)
    tot_w = sum(weights) + 1e-15
    tried_sizes: Set[int] = set()
    for tau in (0.85, 0.94, 1.00):
        if time.perf_counter() > deadline:
            break
        acc = 0.0
        k = 0
        while k < m_cnt and acc < tau * tot_w:
            acc += weights[ranked[k]]
            k += 1
        k = max(k, min(m_cnt, 12))
        if k in tried_sizes or k > 100:
            continue
        tried_sizes.add(k)
        core_cl = [cl0[i] for i in ranked[:k]]
        pv, st = _build_star_patches_cnf(core_cl, max_patch_vars=6)
        if len(pv) <= 45:
            ref, mode = _run_sheaf_holonomy(
                pv, st, is_tuple_state=False, max_cycles=70,
                max_cycle_len=6, fiber_hubs=2, deadline=deadline,
            )
            if ref:
                return True, f"CNF-{mode}(k={k})"
    return False, "alive"


# ============================================================================
# 5. MODULE 3: PHYSICAL SAT STRIKE (SID 1-RSB + WALKSAT + REPLICATOR-CTDS)
# ============================================================================

class FactorGraph:
    __slots__ = ("n_vars", "n_clauses", "n_edges", "orig_vars", "cl_edges",
                 "pos_edges", "neg_edges", "e_var", "e_cl", "e_sign", "has_empty")

    def __init__(self, clauses: Sequence[Clause]):
        self.has_empty = False
        var_set: Set[int] = set()
        clean: List[List[Tuple[int, int]]] = []
        for cl in clauses:
            if not cl:
                self.has_empty = True
                continue
            s_lits = set(cl)
            if any(-l in s_lits for l in s_lits):
                continue
            row = []
            for lit in sorted(s_lits, key=abs):
                v = abs(lit)
                var_set.add(v)
                row.append((v, 1 if lit > 0 else -1))
            clean.append(row)

        self.orig_vars = sorted(var_set)
        v_to_idx = {v: i for i, v in enumerate(self.orig_vars)}
        self.n_vars = len(self.orig_vars)
        self.n_clauses = len(clean)
        self.cl_edges: List[List[int]] = []
        self.pos_edges: List[List[int]] = [[] for _ in range(self.n_vars)]
        self.neg_edges: List[List[int]] = [[] for _ in range(self.n_vars)]
        self.e_var: List[int] = []
        self.e_cl: List[int] = []
        self.e_sign: List[int] = []
        eid = 0
        for a, row in enumerate(clean):
            cedges = []
            for vo, sgn in row:
                vi = v_to_idx[vo]
                cedges.append(eid)
                self.e_var.append(vi)
                self.e_cl.append(a)
                self.e_sign.append(sgn)
                if sgn == 1:
                    self.pos_edges[vi].append(eid)
                else:
                    self.neg_edges[vi].append(eid)
                eid += 1
            self.cl_edges.append(cedges)
        self.n_edges = eid


def _run_sp_step(
    fg: FactorGraph,
    max_iters: int = 160,
    tol: float = 1e-3,
    trivial_thresh: float = 1e-2,
    warm_eta: Optional[Dict[Tuple[int, int], float]] = None,
    clause_ids: Optional[Sequence[int]] = None,
    seed: int = 42,
    deadline: float = 0.0,
):
    if fg.has_empty:
        return False, True, False, [], None
    if fg.n_clauses == 0:
        return True, False, True, [(0.0, 0.0, 1.0)] * fg.n_vars, {}

    rng = random.Random(seed)
    if warm_eta is not None and clause_ids is not None:
        eta = [warm_eta.get((clause_ids[fg.e_cl[e]], fg.orig_vars[fg.e_var[e]]), rng.random())
               for e in range(fg.n_edges)]
    else:
        eta = [rng.random() for _ in range(fg.n_edges)]

    cl_edges = fg.cl_edges
    pos_edges = fg.pos_edges
    neg_edges = fg.neg_edges
    e_var = fg.e_var
    e_sign = fg.e_sign
    order = list(range(fg.n_clauses))
    converged = False
    contradiction = False

    for _it in range(max_iters):
        if deadline and time.perf_counter() > deadline:
            return False, False, False, [], None
        rng.shuffle(order)
        max_diff = 0.0
        for a in order:
            cedges = cl_edges[a]
            k = len(cedges)
            if k == 1:
                e0 = cedges[0]
                d = abs(1.0 - eta[e0])
                if d > max_diff:
                    max_diff = d
                eta[e0] = 1.0
                continue
            qs = [0.0] * k
            for idx in range(k):
                e = cedges[idx]
                v = e_var[e]
                s = e_sign[e]
                same_l = pos_edges[v] if s == 1 else neg_edges[v]
                opp_l = neg_edges[v] if s == 1 else pos_edges[v]
                ps = 1.0
                for ep in same_l:
                    if ep != e:
                        ps *= 1.0 - eta[ep]
                pu = 1.0
                for ep in opp_l:
                    if ep != e:
                        pu *= 1.0 - eta[ep]
                denom = ps + pu - ps * pu
                if denom <= 1e-15:
                    contradiction = True
                    qs[idx] = 0.5
                else:
                    qs[idx] = ((1.0 - pu) * ps) / denom
            for idx in range(k):
                prod = 1.0
                for jdx in range(k):
                    if jdx != idx:
                        prod *= qs[jdx]
                e = cedges[idx]
                d = abs(prod - eta[e])
                if d > max_diff:
                    max_diff = d
                eta[e] = prod
        if contradiction:
            break
        if max_diff < tol:
            converged = True
            break

    biases: List[Tuple[float, float, float]] = []
    for v in range(fg.n_vars):
        pp = 1.0
        for ep in pos_edges[v]:
            pp *= 1.0 - eta[ep]
        pm = 1.0
        for ep in neg_edges[v]:
            pm *= 1.0 - eta[ep]
        pi_p = (1.0 - pp) * pm
        pi_m = (1.0 - pm) * pp
        pi_0 = pp * pm
        zv = pi_p + pi_m + pi_0
        if zv <= 1e-15:
            contradiction = True
            biases.append((0.0, 0.0, 1.0))
        else:
            biases.append((pi_p / zv, pi_m / zv, pi_0 / zv))

    max_eta = max(eta) if fg.n_edges > 0 else 0.0
    trivial = converged and (not contradiction) and (max_eta < trivial_thresh)
    out_map = None
    if clause_ids is not None and converged and not contradiction:
        out_map = {
            (clause_ids[fg.e_cl[e]], fg.orig_vars[fg.e_var[e]]): eta[e]
            for e in range(fg.n_edges)
        }
    return (converged and not contradiction), contradiction, trivial, biases, out_map


def run_walksat(
    clauses: Sequence[Clause],
    max_flips: int = 25000,
    noise: float = 0.50,
    seed: int = 777,
    deadline: float = 0.0,
) -> Optional[Dict[int, int]]:
    if not clauses:
        return {}
    if any(len(c) == 0 for c in clauses):
        return None
    rng = random.Random(seed)
    vars_list = sorted({abs(l) for cl in clauses for l in cl})
    v_to_idx = {v: i for i, v in enumerate(vars_list)}
    nv = len(vars_list)
    m = len(clauses)
    cl_lits: List[List[Tuple[int, int]]] = []
    pos_occ: List[List[int]] = [[] for _ in range(nv)]
    neg_occ: List[List[int]] = [[] for _ in range(nv)]
    for ci, cl in enumerate(clauses):
        row = []
        for lit in cl:
            vi = v_to_idx[abs(lit)]
            want = 1 if lit > 0 else 0
            row.append((vi, want))
            (pos_occ[vi] if want == 1 else neg_occ[vi]).append(ci)
        cl_lits.append(row)

    assign = [rng.randint(0, 1) for _ in range(nv)]
    sat_count = [0] * m
    unsat_list: List[int] = []
    unsat_pos = [-1] * m
    for ci, row in enumerate(cl_lits):
        cnt = sum(1 for vi, want in row if assign[vi] == want)
        sat_count[ci] = cnt
        if cnt == 0:
            unsat_pos[ci] = len(unsat_list)
            unsat_list.append(ci)

    for flip in range(max_flips):
        if not unsat_list:
            sol = {vars_list[i]: assign[i] for i in range(nv)}
            return sol if verify_model(clauses, sol) else None
        if (flip & 1023) == 0 and deadline and time.perf_counter() > deadline:
            return None
        ci = unsat_list[rng.randrange(len(unsat_list))]
        row = cl_lits[ci]
        best_vi = row[0][0]
        best_brk = 10**9
        freebies: List[int] = []
        for vi, _ in row:
            cur = assign[vi]
            losing = pos_occ[vi] if cur == 1 else neg_occ[vi]
            brk = sum(1 for cj in losing if sat_count[cj] == 1)
            if brk == 0:
                freebies.append(vi)
            if brk < best_brk:
                best_brk = brk
                best_vi = vi
        if freebies:
            chosen = freebies[rng.randrange(len(freebies))]
        elif rng.random() < noise:
            chosen = row[rng.randrange(len(row))][0]
        else:
            chosen = best_vi
        old_val = assign[chosen]
        assign[chosen] = 1 - old_val
        losing = pos_occ[chosen] if old_val == 1 else neg_occ[chosen]
        gaining = neg_occ[chosen] if old_val == 1 else pos_occ[chosen]
        for cj in losing:
            sat_count[cj] -= 1
            if sat_count[cj] == 0:
                unsat_pos[cj] = len(unsat_list)
                unsat_list.append(cj)
        for cj in gaining:
            if sat_count[cj] == 0:
                p = unsat_pos[cj]
                last = unsat_list.pop()
                if p < len(unsat_list):
                    unsat_list[p] = last
                    unsat_pos[last] = p
                unsat_pos[cj] = -1
            sat_count[cj] += 1
    return None


def _up_indexed(
    indexed: Sequence[Tuple[int, Clause]], assigned: Dict[int, int]
) -> Tuple[bool, List[Tuple[int, Clause]], Dict[int, int]]:
    ass = dict(assigned)
    cur = list(indexed)
    while True:
        nxt: List[Tuple[int, Clause]] = []
        units: List[int] = []
        for cid, cl in cur:
            sat = False
            rem: List[int] = []
            for lit in cl:
                v = abs(lit)
                if v in ass:
                    if (lit > 0 and ass[v] == 1) or (lit < 0 and ass[v] == 0):
                        sat = True
                        break
                else:
                    rem.append(lit)
            if sat:
                continue
            if not rem:
                return False, [], ass
            if len(rem) == 1:
                units.append(rem[0])
            else:
                nxt.append((cid, tuple(rem)))
        if not units:
            return True, nxt, ass
        for lit in units:
            v = abs(lit)
            val = 1 if lit > 0 else 0
            if v in ass and ass[v] != val:
                return False, [], ass
            ass[v] = val
        cur = nxt


def run_sid_1rsb(
    clauses: Sequence[Clause],
    max_time_sec: float = 2.0,
    seed: int = 42,
) -> Tuple[Optional[Dict[int, int]], str]:
    """Warm-started 1-RSB Survey-Inspired Decimation (Track 9)."""
    t0 = time.perf_counter()
    deadline = t0 + max_time_sec
    indexed = list(enumerate(clauses))
    ok, residual, assigned = _up_indexed(indexed, {})
    if not ok:
        return None, "up_conflict"

    sp_calls = 0
    decimated = 0
    warm_eta = None

    while time.perf_counter() < deadline:
        if not residual:
            if verify_model(clauses, assigned):
                return assigned, f"dec={decimated},sp={sp_calls}"
            return None, "verify_fail"

        cids = [cid for cid, _ in residual]
        res_cl = [cl for _, cl in residual]
        fg = FactorGraph(res_cl)
        sp_calls += 1
        mi = 280 if sp_calls == 1 else 160
        conv, contra, trivial, biases, out_map = _run_sp_step(
            fg, max_iters=mi, tol=1e-3, trivial_thresh=1e-2,
            warm_eta=warm_eta, clause_ids=cids, seed=seed + sp_calls * 17,
            deadline=deadline,
        )
        if not conv or contra:
            if decimated >= 15 and time.perf_counter() < deadline:
                ws_sol = run_walksat(res_cl, max_flips=45000, seed=seed + 999, deadline=deadline)
                if ws_sol is not None:
                    sol = dict(ws_sol)
                    sol.update(assigned)
                    if verify_model(clauses, sol):
                        return sol, f"dec={decimated},sp={sp_calls}+WalkSAT"
            return None, f"nonconv(sp={sp_calls})"

        warm_eta = out_map
        if trivial:
            ws_sol = run_walksat(res_cl, max_flips=70000, seed=seed + 999, deadline=deadline)
            if ws_sol is not None:
                sol = dict(ws_sol)
                sol.update(assigned)
                if verify_model(clauses, sol):
                    return sol, f"dec={decimated},sp={sp_calls}+WalkSAT"
            return None, f"walksat_fail(dec={decimated})"

        ranked = sorted(
            ((abs(wp - wm), i, 1 if wp >= wm else 0) for i, (wp, wm, _w0) in enumerate(biases)),
            reverse=True,
        )
        batch = 1 if fg.n_vars <= 200 else max(1, int(round(0.015 * fg.n_vars)))
        new_ass = dict(assigned)
        for _pol, vi, val in ranked[:batch]:
            new_ass[fg.orig_vars[vi]] = val
            decimated += 1
        ok, residual, assigned = _up_indexed(residual, new_ass)
        if not ok:
            return None, f"dec_conflict(dec={decimated})"

    return None, f"timeout(sp={sp_calls})"


def run_replicator_ctds_sat(
    clauses: Sequence[Clause],
    restarts: int = 3,
    steps: int = 120,
    max_time_sec: float = 0.30,
    seed: int = 42,
) -> Tuple[Optional[Dict[int, int]], str]:
    """Fast Replicator-CTDS SAT burst (Track 12/13)."""
    t0 = time.perf_counter()
    orig_vars, cl0 = _clauses_to_0idx(clauses)
    n_v = len(orig_vars)
    m_cnt = len(cl0)
    if m_cnt == 0:
        return {}, "empty"
    if n_v > 180 or m_cnt > 800:
        return None, "skipped(large)"

    compiled = [
        (tuple((v, 1.0 if pos else -1.0) for v, pos in cl), 0.5 ** len(cl))
        for cl in cl0
    ]
    rng = random.Random(seed)
    beta = 2.5
    dt = 0.14

    def rhs(s: List[float], log_w: List[float]):
        max_lw = max(log_w)
        exps = [math.exp(lw - max_lw) for lw in log_w]
        inv_s = 1.0 / sum(exps)
        w = [e * inv_s for e in exps]
        ds = [0.0] * n_v
        k2_l = [0.0] * m_cnt
        wk2 = 0.0
        unsat = 0
        for idx, (lits, scale) in enumerate(compiled):
            k_len = len(lits)
            factors = [1.0 - c * s[v] for v, c in lits]
            prod = scale
            all_bad = True
            for i_l, (v, c) in enumerate(lits):
                prod *= factors[i_l]
                if c * s[v] > 0.0:
                    all_bad = False
            if all_bad:
                unsat += 1
            k2 = prod * prod
            k2_l[idx] = k2
            wm = w[idx]
            wk2 += wm * k2
            coeff = 2.0 * m_cnt * wm * prod
            for i_l, (v, c) in enumerate(lits):
                po = scale
                for j_l in range(k_len):
                    if j_l != i_l:
                        po *= factors[j_l]
                ds[v] += coeff * c * po
        dlw = [beta * (k2_l[i] - wk2) for i in range(m_cnt)]
        return ds, dlw, unsat

    for r in range(restarts):
        s = [rng.uniform(-0.9, 0.9) for _ in range(n_v)]
        log_w = [0.0] * m_cnt
        for st in range(steps):
            if (st & 7) == 0 and (time.perf_counter() - t0) > max_time_sec:
                return None, f"timeout(r={r})"
            ds1, dlw1, unsat = rhs(s, log_w)
            if unsat == 0:
                model = {orig_vars[i]: (1 if s[i] > 0.0 else 0) for i in range(n_v)}
                if verify_model(clauses, model):
                    return model, f"r={r+1},step={st}"
            max_ds = max(abs(x) for x in ds1) if ds1 else 0.0
            h = dt if max_ds * dt <= 0.35 else 0.35 / (max_ds + 1e-12)
            s_m = [max(-1.0, min(1.0, s[i] + 0.5 * h * ds1[i])) for i in range(n_v)]
            lw_m = [log_w[i] + 0.5 * h * dlw1[i] for i in range(m_cnt)]
            ds2, dlw2, _ = rhs(s_m, lw_m)
            s = [max(-1.0, min(1.0, s[i] + h * ds2[i])) for i in range(n_v)]
            log_w = [log_w[i] + h * dlw2[i] for i in range(m_cnt)]
            mlw = sum(log_w) / m_cnt
            log_w = [max(-14.0, min(14.0, x - mlw)) for x in log_w]
    return None, "no_sat"


# ============================================================================
# 6. MODULE 4 & BASELINE: 2-WATCHED-LITERAL CDCL (1-UIP, VSIDS, LUBY RESTARTS)
#    WITH OPTIONAL MWU-VSIDS + INTEGRATED PROVENANCE F_2-GAUSS
# ============================================================================

def solve_cdcl_2wl(
    num_vars: int,
    clauses: Sequence[Clause],
    init_activity: Optional[Dict[int, float]] = None,
    use_f2_gauss: bool = False,
    max_conflicts: int = 200000,
    timeout_sec: float = 15.0,
) -> SolverResult:
    """
    Fast, 100%-sound 2-Watched-Literal CDCL (1-UIP, VSIDS, phase saving, Luby restarts).
    Used BOTH as Pure Baseline CDCL (`init_activity=None, use_f2_gauss=False`)
    and as Module 4 (`MWU-VSIDS` + integrated provenance-tracking `F_2-Gauss`).
    """
    t0 = time.perf_counter()
    res = SolverResult(status="TIMEOUT", solved_by="Pure-CDCL")

    clause_db: List[List[int]] = []
    unit_queue: List[int] = []
    for cl in clauses:
        seen_l: Dict[int, bool] = {}
        taut = False
        for lit in cl:
            v = abs(lit)
            pos = lit > 0
            if v in seen_l:
                if seen_l[v] != pos:
                    taut = True
                    break
            else:
                seen_l[v] = pos
        if taut:
            continue
        lits = [v if pos else -v for v, pos in seen_l.items()]
        if not lits:
            res.status = "UNSAT"
            res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return res
        if len(lits) == 1:
            unit_queue.append(lits[0])
        else:
            clause_db.append(lits)

    # Optional F_2-Gauss root XOR extraction
    root_xors: List[Tuple[Tuple[int, ...], int, Tuple[int, ...]]] = []
    xor_vars: Set[int] = set()
    if use_f2_gauss:
        root_xors = extract_xors_from_clauses(clauses, None, max_arity=4)
        if len(root_xors) >= 2:
            for vs, _, _ in root_xors:
                xor_vars.update(vs)
            if len(xor_vars) > 260:
                root_xors = []
                xor_vars.clear()
        else:
            root_xors = []

    val = [-1] * (num_vars + 1)
    level = [0] * (num_vars + 1)
    reason = [-1] * (num_vars + 1)
    saved_phase = [0] * (num_vars + 1)

    trail: List[int] = []
    trail_lim: List[int] = []
    qhead = 0

    watches: Dict[int, List[int]] = {l: [] for v in range(1, num_vars + 1) for l in (v, -v)}
    for ci, c in enumerate(clause_db):
        watches[c[0]].append(ci)
        watches[c[1]].append(ci)

    activity = [0.0] * (num_vars + 1)
    if init_activity is not None:
        for v, sc in init_activity.items():
            if 1 <= v <= num_vars:
                activity[v] = float(sc)
    else:
        for c in clause_db:
            for lit in c:
                activity[abs(lit)] += 1.0
        for lit in unit_queue:
            activity[abs(lit)] += 1.0
    var_inc = 1.0
    var_decay = 1.0 / 0.95

    def lit_val(lit: int) -> int:
        v = val[abs(lit)]
        if v == -1:
            return -1
        return v if lit > 0 else (1 - v)

    def cur_level() -> int:
        return len(trail_lim)

    def enqueue(lit: int, rsn: int) -> bool:
        v = abs(lit)
        want = 1 if lit > 0 else 0
        if val[v] != -1:
            return val[v] == want
        val[v] = want
        level[v] = cur_level()
        reason[v] = rsn
        trail.append(lit)
        return True

    def backtrack(target_lv: int) -> None:
        nonlocal qhead
        while cur_level() > target_lv:
            lim = trail_lim.pop()
            while len(trail) > lim:
                lit = trail.pop()
                v = abs(lit)
                saved_phase[v] = val[v]
                val[v] = -1
                reason[v] = -1
        qhead = len(trail)

    def propagate_bcp() -> Optional[List[int]]:
        nonlocal qhead
        while qhead < len(trail):
            p = trail[qhead]
            qhead += 1
            false_lit = -p
            wlist = watches[false_lit]
            i = 0
            while i < len(wlist):
                ci = wlist[i]
                c = clause_db[ci]
                if c[0] == false_lit:
                    c[0], c[1] = c[1], c[0]
                first = c[0]
                fv = lit_val(first)
                if fv == 1:
                    i += 1
                    continue
                found = False
                for k in range(2, len(c)):
                    if lit_val(c[k]) != 0:
                        c[1], c[k] = c[k], c[1]
                        watches[c[1]].append(ci)
                        wlist[i] = wlist[-1]
                        wlist.pop()
                        found = True
                        break
                if found:
                    continue
                if fv == 0:
                    return c
                enqueue(first, ci)
                res.propagations += 1
                i += 1
        return None

    xor_props = 0
    xor_confls = 0

    def propagate_all() -> Optional[List[int]]:
        nonlocal xor_props, xor_confls
        while True:
            confl = propagate_bcp()
            if confl is not None:
                return confl
            if not root_xors:
                return None
            # Run F_2-Gauss over assigned XOR variables
            assign = {v: val[v] for v in xor_vars if val[v] != -1}
            if not assign and cur_level() > 0:
                return None
            st, implied, confl_true_lits = f2_gauss_check(root_xors, assign)
            if st == "CONFLICT":
                xor_confls += 1
                c_confl = [-l for l in confl_true_lits]
                if not c_confl:
                    return []
                max_lv = max(level[abs(l)] for l in c_confl)
                if max_lv == 0:
                    return []
                if max_lv < cur_level():
                    backtrack(max_lv)
                return c_confl
            if not implied:
                return None
            added_any = False
            for v, r_val, reason_true_lits in implied:
                if val[v] != -1:
                    continue
                lit_v = v if r_val == 1 else -v
                rc = [lit_v] + [-l for l in reason_true_lits]
                if len(rc) == 1:
                    backtrack(0)
                    if not enqueue(lit_v, -1):
                        return []
                    xor_props += 1
                    added_any = True
                    break
                # Swap highest-level falsified literal to rc[1]
                best_i = 1
                best_lv = level[abs(rc[1])]
                for k in range(2, len(rc)):
                    lv = level[abs(rc[k])]
                    if lv > best_lv:
                        best_lv = lv
                        best_i = k
                rc[1], rc[best_i] = rc[best_i], rc[1]
                if best_lv == 0:
                    backtrack(0)
                    if not enqueue(lit_v, -1):
                        return []
                    xor_props += 1
                    added_any = True
                    break
                ci_new = len(clause_db)
                clause_db.append(rc)
                watches[rc[0]].append(ci_new)
                watches[rc[1]].append(ci_new)
                enqueue(lit_v, ci_new)
                res.propagations += 1
                xor_props += 1
                added_any = True
            if not added_any:
                return None

    def analyze(confl_clause: List[int]) -> Tuple[List[int], int]:
        nonlocal var_inc
        dl = cur_level()
        learnt: List[int] = [0]
        seen = [False] * (num_vars + 1)
        counter = 0
        p = 0
        idx = len(trail) - 1
        c = confl_clause

        while True:
            start_i = 0 if p == 0 else 1
            for j in range(start_i, len(c)):
                lit = c[j]
                v = abs(lit)
                if not seen[v] and level[v] > 0:
                    seen[v] = True
                    activity[v] += var_inc
                    if level[v] == dl:
                        counter += 1
                    else:
                        learnt.append(lit)
            while not seen[abs(trail[idx])]:
                idx -= 1
            p = trail[idx]
            idx -= 1
            v = abs(p)
            seen[v] = False
            counter -= 1
            if counter == 0:
                learnt[0] = -p
                break
            c = clause_db[reason[v]]

        var_inc *= var_decay
        if var_inc > 1e100:
            for k in range(1, num_vars + 1):
                activity[k] *= 1e-100
            var_inc *= 1e-100

        if len(learnt) == 1:
            return learnt, 0
        best_i = 1
        bt_lv = level[abs(learnt[1])]
        for k in range(2, len(learnt)):
            lv = level[abs(learnt[k])]
            if lv > bt_lv:
                bt_lv = lv
                best_i = k
        learnt[1], learnt[best_i] = learnt[best_i], learnt[1]
        return learnt, bt_lv

    for u in unit_queue:
        if not enqueue(u, -1):
            res.status = "UNSAT"
            res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return res

    restart_idx = 1
    restart_base = 100
    next_restart = restart_base * luby(restart_idx)

    while True:
        if res.conflicts >= max_conflicts or (time.perf_counter() - t0) > timeout_sec:
            res.status = "TIMEOUT"
            res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return res

        confl = propagate_all()
        if confl is not None:
            res.conflicts += 1
            if cur_level() == 0 or len(confl) == 0:
                res.status = "UNSAT"
                res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if xor_confls or xor_props:
                    res.notes = f"xor_p={xor_props},xor_c={xor_confls}"
                return res
            learnt, bt_lv = analyze(confl)
            backtrack(bt_lv)
            if len(learnt) == 1:
                if not enqueue(learnt[0], -1):
                    res.status = "UNSAT"
                    res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return res
            else:
                ci_new = len(clause_db)
                clause_db.append(learnt)
                watches[learnt[0]].append(ci_new)
                watches[learnt[1]].append(ci_new)
                enqueue(learnt[0], ci_new)

            if res.conflicts >= next_restart:
                backtrack(0)
                restart_idx += 1
                next_restart = res.conflicts + restart_base * luby(restart_idx)
        else:
            best_v = 0
            best_a = -1.0
            for v in range(1, num_vars + 1):
                if val[v] == -1 and activity[v] > best_a:
                    best_a = activity[v]
                    best_v = v
            if best_v == 0:
                model = {v: val[v] for v in range(1, num_vars + 1)}
                assert verify_model(clauses, model), "CDCL SOUNDNESS BUG!"
                res.status = "SAT"
                res.model = model
                res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if xor_confls or xor_props:
                    res.notes = f"xor_p={xor_props},xor_c={xor_confls}"
                return res
            res.decisions += 1
            trail_lim.append(len(trail))
            dec_lit = best_v if saved_phase[best_v] == 1 else -best_v
            enqueue(dec_lit, -1)


# ============================================================================
# 7. UNIFIED SUPER-HYBRID SOLVER PIPELINE (MODULES 0 -> 1 -> 2 -> 3 -> 4)
# ============================================================================

class HybridSolver:
    """
    Track 15 Unified Super-Hybrid Portfolio Solver.
    Orchestrates Modules 0, 1, 2, 3, 4 with 100% soundness verification and full
    per-stage logging of which module solved each problem.
    """

    def __init__(self, timeout_sec: float = 15.0, seed: int = 42):
        self.timeout_sec = timeout_sec
        self.seed = seed

    def _finish_sat(
        self,
        num_vars: int,
        orig_clauses: Sequence[Clause],
        recon: ReconstructionStack,
        partial_model: Dict[int, int],
        solved_by: str,
        t0: float,
        trace: List[Tuple[str, float, str]],
        decisions: int = 0,
        conflicts: int = 0,
        propagations: int = 0,
        notes: str = "",
    ) -> SolverResult:
        full_model = recon.reconstruct(num_vars, partial_model)
        assert verify_model(orig_clauses, full_model), (
            f"SOUNDNESS VIOLATION in {solved_by}! Reconstructed model failed original CNF!"
        )
        return SolverResult(
            status="SAT",
            solved_by=solved_by,
            decisions=decisions,
            conflicts=conflicts,
            propagations=propagations,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            model=full_model,
            notes=notes,
            stage_trace=trace,
        )

    def _finish_unsat(
        self,
        solved_by: str,
        t0: float,
        trace: List[Tuple[str, float, str]],
        decisions: int = 0,
        conflicts: int = 0,
        propagations: int = 0,
        notes: str = "",
    ) -> SolverResult:
        return SolverResult(
            status="UNSAT",
            solved_by=solved_by,
            decisions=decisions,
            conflicts=conflicts,
            propagations=propagations,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            model=None,
            notes=notes,
            stage_trace=trace,
        )

    def solve(self, num_vars: int, orig_clauses: Sequence[Clause]) -> SolverResult:
        t0 = time.perf_counter()
        trace: List[Tuple[str, float, str]] = []
        clauses = canonicalize_clauses(orig_clauses)

        # ====================================================================
        # MODULE 0a: SCHOOL PREPROCESSOR (UP + PLE + SUB + SELFSUB + BCE + BVE)
        # ====================================================================
        ts = time.perf_counter()
        # First pass: strictly structure-preserving UP + PLE (saved for ALO-Domain Sheaf!)
        st_up, up_ple_clauses, recon, up_stats = school_preprocess(
            num_vars, clauses, enable_bce_bve=False, max_time_sec=0.10
        )
        if st_up == "UNSAT":
            dt = (time.perf_counter() - ts) * 1000.0
            trace.append(("M0a:SchoolPreproc", dt, f"UNSAT (UP/PLE)"))
            return self._finish_unsat("M0:SchoolPreproc", t0, trace, notes="UP/PLE")
        if st_up == "SAT":
            dt = (time.perf_counter() - ts) * 1000.0
            trace.append(("M0a:SchoolPreproc", dt, f"SAT (UP/PLE)"))
            return self._finish_sat(num_vars, orig_clauses, recon, {}, "M0:SchoolPreproc", t0, trace, notes="UP/PLE")

        # Second pass: full school simplification (Sub + SelfSub + BCE + BVE)
        st0, clauses, recon_bve, bve_stats = school_preprocess(
            num_vars, up_ple_clauses, enable_bce_bve=True, max_time_sec=0.15
        )
        recon.ops.extend(recon_bve.ops)
        pre_stats = dict(up_stats)
        for k, v in bve_stats.items():
            pre_stats[k] = pre_stats.get(k, 0) + v
        dt = (time.perf_counter() - ts) * 1000.0
        st_info = ",".join(f"{k}:{v}" for k, v in sorted(pre_stats.items())) or "none"
        trace.append(("M0a:SchoolPreproc", dt, f"{st0} m={len(clauses)} ({st_info})"))
        if st0 == "UNSAT":
            return self._finish_unsat("M0:SchoolPreproc", t0, trace, notes=st_info)
        if st0 == "SAT":
            return self._finish_sat(num_vars, orig_clauses, recon, {}, "M0:SchoolPreproc", t0, trace, notes=st_info)

        # Quick FL1 (O(nm) single-literal domino probing) -> shrinks circuit/crypto CNFs!
        active_vars = sorted({abs(l) for c in clauses for l in c})
        if len(active_vars) <= 220:
            ts = time.perf_counter()
            fl1_st, forced1 = run_fl1(clauses, max_time_sec=0.20)
            dt = (time.perf_counter() - ts) * 1000.0
            trace.append(("M0a:FL1", dt, f"{fl1_st} forced={len(forced1)}"))
            if fl1_st == "UNSAT":
                return self._finish_unsat("M0:FL1", t0, trace, notes=f"forced={len(forced1)}")
            if fl1_st == "ALL_FORCED_SAT":
                m1 = {v: (1 if b else 0) for v, b in forced1.items()}
                return self._finish_sat(num_vars, orig_clauses, recon, m1, "M0:FL1", t0, trace)
            if forced1:
                unit_cls = [(v if b else -v,) for v, b in forced1.items()]
                st0b, clauses, recon2, _ = school_preprocess(
                    num_vars, list(clauses) + unit_cls, enable_bce_bve=False, max_time_sec=0.10
                )
                recon.ops.extend(recon2.ops)
                if st0b == "UNSAT":
                    return self._finish_unsat("M0:FL1+UP", t0, trace)
                if st0b == "SAT":
                    return self._finish_sat(num_vars, orig_clauses, recon, {}, "M0:FL1+UP", t0, trace)
                active_vars = sorted({abs(l) for c in clauses for l in c})

        # ====================================================================
        # MODULE 1: ALGEBRAIC CORE (F_2-Gauss, CP/Farkas, Sparse-ANF, BVA+Gate)
        # ====================================================================
        # 1a. F_2-Gauss
        ts = time.perf_counter()
        xors = extract_xors_from_clauses(clauses, None, max_arity=4)
        f2_st, f2_imp, _ = f2_gauss_check(xors, {}) if xors else ("OK", [], ())
        dt = (time.perf_counter() - ts) * 1000.0
        trace.append(("M1a:F2-Gauss", dt, f"xors={len(xors)},st={f2_st},imp={len(f2_imp)}"))
        if f2_st == "CONFLICT":
            return self._finish_unsat("M1a:F2-Gauss", t0, trace, notes=f"xors={len(xors)}")
        if f2_imp:
            unit_cls = [(v if val == 1 else -v,) for v, val, _ in f2_imp]
            st_u, clauses, recon_u, _ = school_preprocess(
                num_vars, list(clauses) + unit_cls, enable_bce_bve=False, max_time_sec=0.10
            )
            recon.ops.extend(recon_u.ops)
            if st_u == "UNSAT":
                return self._finish_unsat("M1a:F2-Gauss+UP", t0, trace, notes=f"imp={len(f2_imp)}")
            if st_u == "SAT":
                return self._finish_sat(num_vars, orig_clauses, recon, {}, "M1a:F2-Gauss+UP", t0, trace)
            active_vars = sorted({abs(l) for c in clauses for l in c})

        # 1b. Cutting Planes / Exact Fraction Farkas
        ts = time.perf_counter()
        cp_ref, cg_cuts = cutting_planes_farkas_refute(clauses)
        dt = (time.perf_counter() - ts) * 1000.0
        trace.append(("M1b:CP-Farkas", dt, f"ref={cp_ref},cg={cg_cuts}"))
        if cp_ref:
            return self._finish_unsat("M1b:CP-Farkas", t0, trace, notes=f"cg_cuts={cg_cuts}")

        # 1c. Sparse-ANF + BVA+Gate
        ts = time.perf_counter()
        anf_st, anf_units, anf_info = run_sparse_anf_refute(clauses, max_time_sec=0.40)
        dt = (time.perf_counter() - ts) * 1000.0
        trace.append(("M1c:Sparse-ANF", dt, f"{anf_st} {anf_info}"))
        if anf_st == "UNSAT":
            return self._finish_unsat("M1c:Sparse-ANF", t0, trace, notes=anf_info)
        if anf_units:
            st_a, clauses, recon_a, _ = school_preprocess(
                num_vars, list(clauses) + [(u,) for u in anf_units], enable_bce_bve=False, max_time_sec=0.10
            )
            recon.ops.extend(recon_a.ops)
            if st_a == "UNSAT":
                return self._finish_unsat("M1c:Sparse-ANF+UP", t0, trace, notes=anf_info)
            if st_a == "SAT":
                return self._finish_sat(num_vars, orig_clauses, recon, {}, "M1c:Sparse-ANF+UP", t0, trace)
            active_vars = sorted({abs(l) for c in clauses for l in c})

        if len(clauses) <= 650:
            ts = time.perf_counter()
            bva_st, bva_ext, bva_info = run_bva_gate_f2_refute(num_vars, clauses, max_ext=30, max_time_sec=0.20)
            dt = (time.perf_counter() - ts) * 1000.0
            trace.append(("M1c:BVA+Gate+F2", dt, f"{bva_st} {bva_info}"))
            if bva_st == "UNSAT":
                return self._finish_unsat("M1c:BVA+Gate+F2", t0, trace, notes=bva_info)

        # ====================================================================
        # MODULE 0b: FL2 (DEPTH-2 FORBIDDEN PAIRS, O(n^2 m))
        # ====================================================================
        if len(active_vars) <= 90:
            ts = time.perf_counter()
            fl2_st, forced2, pairs2 = run_fl2(clauses, max_rounds=8, max_time_sec=0.55)
            dt = (time.perf_counter() - ts) * 1000.0
            trace.append(("M0b:FL2", dt, f"{fl2_st} pairs={pairs2},forced={len(forced2)}"))
            if fl2_st == "UNSAT":
                return self._finish_unsat("M0:FL2", t0, trace, notes=f"pairs={pairs2}")
            if fl2_st == "ALL_FORCED_SAT":
                m2 = {v: (1 if b else 0) for v, b in forced2.items()}
                return self._finish_sat(num_vars, orig_clauses, recon, m2, "M0:FL2", t0, trace, notes=f"pairs={pairs2}")
            if forced2:
                unit_cls = [(v if b else -v,) for v, b in forced2.items()]
                st_f2, clauses, recon_f2, _ = school_preprocess(
                    num_vars, list(clauses) + unit_cls, enable_bce_bve=False, max_time_sec=0.10
                )
                recon.ops.extend(recon_f2.ops)
                if st_f2 == "UNSAT":
                    return self._finish_unsat("M0:FL2+UP", t0, trace)
                if st_f2 == "SAT":
                    return self._finish_sat(num_vars, orig_clauses, recon, {}, "M0:FL2+UP", t0, trace)
                active_vars = sorted({abs(l) for c in clauses for l in c})

        # ====================================================================
        # MODULE 2: TOPOLOGICAL TELESCOPE (MWU HOT-CORE -> FIBERED SHEAF H^2)
        # ====================================================================
        ts = time.perf_counter()
        mwu_sat, mwu_model, q_bar = run_mwu_hot_core(
            clauses, rounds=220, max_time_sec=0.25, seed=self.seed
        )
        dt = (time.perf_counter() - ts) * 1000.0
        trace.append(("M2:MWU-HotCore", dt, f"sat={mwu_sat}"))
        if mwu_sat and mwu_model is not None:
            return self._finish_sat(num_vars, orig_clauses, recon, mwu_model, "M2:MWU-HotCore", t0, trace)

        # Build MWU-VSIDS activity scores for Module 4 (always useful!)
        mwu_activity: Dict[int, float] = defaultdict(float)
        for ci, cl in enumerate(clauses):
            w = q_bar[ci] if ci < len(q_bar) else 1.0
            for lit in cl:
                mwu_activity[abs(lit)] += w
        if mwu_activity:
            mean_a = sum(mwu_activity.values()) / len(mwu_activity)
            scale = 40.0 / (mean_a + 1e-15)
            mwu_activity = {v: sc * scale for v, sc in mwu_activity.items()}

        # Blind Fibered Sheaf H^2 on MWU Hot-Core (passes pre-BVE clauses for ALO-Domain!)
        ts = time.perf_counter()
        sheaf_ref, sheaf_mode = run_hot_core_sheaf(
            clauses, q_bar, up_ple_clauses=up_ple_clauses, max_time_sec=0.45
        )
        dt = (time.perf_counter() - ts) * 1000.0
        trace.append(("M2:FiberedSheaf(H2)", dt, f"ref={sheaf_ref} ({sheaf_mode})"))
        if sheaf_ref:
            return self._finish_unsat("M2:HotCore-Sheaf(H2)", t0, trace, notes=sheaf_mode)

        # ====================================================================
        # MODULE 3: PHYSICAL SAT STRIKE (SID 1-RSB + REPLICATOR-CTDS)
        # ====================================================================
        # 3a. SID (1-RSB Survey Propagation + WalkSAT) — shines on large/hard SAT!
        if len(active_vars) >= 25:
            ts = time.perf_counter()
            # Only give extended SP budget to genuinely 3-SAT-like sparse formulas (no huge circuit)
            avg_cl_len = sum(len(c) for c in clauses) / max(1, len(clauses))
            sid_budget = 4.5 if (len(active_vars) >= 150 and 2.8 <= avg_cl_len <= 3.2) else 0.30
            sid_sol, sid_info = run_sid_1rsb(clauses, max_time_sec=sid_budget, seed=self.seed)
            dt = (time.perf_counter() - ts) * 1000.0
            trace.append(("M3a:SID-1RSB", dt, f"sat={sid_sol is not None} ({sid_info})"))
            if sid_sol is not None:
                return self._finish_sat(
                    num_vars, orig_clauses, recon, sid_sol, "M3a:SID(1-RSB)", t0, trace, notes=sid_info
                )

        # 3b. Replicator-CTDS fast burst (compact formulas only)
        if len(active_vars) <= 80 and len(clauses) <= 400:
            ts = time.perf_counter()
            ctds_sol, ctds_info = run_replicator_ctds_sat(
                clauses, restarts=3, steps=90, max_time_sec=0.10, seed=self.seed
            )
            dt = (time.perf_counter() - ts) * 1000.0
            trace.append(("M3b:Replicator-CTDS", dt, f"sat={ctds_sol is not None} ({ctds_info})"))
            if ctds_sol is not None:
                return self._finish_sat(
                    num_vars, orig_clauses, recon, ctds_sol, "M3b:Replicator-CTDS", t0, trace, notes=ctds_info
                )

        # ====================================================================
        # MODULE 4: INTELLIGENT 2WL-CDCL (MWU-VSIDS + INTEGRATED F_2-GAUSS)
        # ====================================================================
        rem_time = max(0.5, self.timeout_sec - (time.perf_counter() - t0))
        ts = time.perf_counter()
        cdcl_res = solve_cdcl_2wl(
            num_vars,
            clauses,
            init_activity=mwu_activity if mwu_activity else None,
            use_f2_gauss=True,
            max_conflicts=250000,
            timeout_sec=rem_time,
        )
        dt = (time.perf_counter() - ts) * 1000.0
        trace.append(("M4:CDCL+MWU+F2", dt, f"{cdcl_res.status} d={cdcl_res.decisions},c={cdcl_res.conflicts}"))

        if cdcl_res.status == "SAT" and cdcl_res.model is not None:
            return self._finish_sat(
                num_vars, orig_clauses, recon, cdcl_res.model,
                "M4:CDCL+MWU+F2", t0, trace,
                decisions=cdcl_res.decisions,
                conflicts=cdcl_res.conflicts,
                propagations=cdcl_res.propagations,
                notes=cdcl_res.notes,
            )
        if cdcl_res.status == "UNSAT":
            return self._finish_unsat(
                "M4:CDCL+MWU+F2", t0, trace,
                decisions=cdcl_res.decisions,
                conflicts=cdcl_res.conflicts,
                propagations=cdcl_res.propagations,
                notes=cdcl_res.notes,
            )
        return SolverResult(
            status="TIMEOUT",
            solved_by="TIMEOUT",
            decisions=cdcl_res.decisions,
            conflicts=cdcl_res.conflicts,
            propagations=cdcl_res.propagations,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            model=None,
            notes="timeout",
            stage_trace=trace,
        )
