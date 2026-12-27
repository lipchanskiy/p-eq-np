#!/usr/bin/env python3
"""
Track 59 (Hypothesis G35 — Cocktail 2):
  FL2* Domino (T14/T16) (x) Gauss-Deletion (T56) (x) M08_MartensiticAvalanche CDCL (T23)

Pure Python 3 standard library ONLY (no numpy/scipy/z3/cvxpy).
Portable relative paths ONLY (via os.path.dirname(os.path.abspath(__file__))).

Structure:
  - Part 1A: Mutual 0-branching fixed-point preprocessor (FL2* <-> Gauss-Deletion)
             on Diamond-3SAT UNSAT (n = 34, 36, 38, 40, 42, 44, 46, 48; 5 inst/n + 2 SAT controls/n)
             with strict ablation: FL2* ONLY vs GD(k=2) ONLY vs GD(k=3) ONLY vs FL2*<->GD(k=2) vs FL2*<->GD(k=3).
  - Part 1B: Structurally-mixed bosses (+ verified SAT twin for every boss, 0% FP):
             1) Tseitin(Petersen) U Diamond(36) [connected via SAT bridges]
             2) Coupled Diamond(28) -> Tseitin(Petersen) [NEITHER component UNSAT alone!]
             3) Grotzsch M4 (3-COL CNF, 33v)
             4) Mycielski M5 (3-COL CNF, 69v)
             5) PC3-MUS + 30 decoys (40v, connected)
             6) Broken-XOR(Petersen) + 3-SAT Domino (45v, NEITHER component UNSAT alone!)
  - Part 2A: CDCL Hybridization on Diamond-3SAT UNSAT (n = 40, 48, 56, 64, 72; 5 inst/n + SAT controls):
             Honest comparison of 6 solvers (conflicts, preproc ms, search ms, total ms, beta scaling):
             1) Pure CDCL
             2) M08_MartensiticAvalanche (T23)
             3) FL2* + M08
             4) FL2* + GD(k=2) + M08
             5) FL2* + GD(k=2,3) + M08
             6) FL2* + GD(k=2) + M08 + GD-Inproc (live shallow-node F_2 Gauss inprocessing)
  - Part 2B: Structured CDCL bosses (+ SAT controls):
             1) Ramsey R(3,4) N=9 (UNSAT) & N=8 (SAT)
             2) Tseitin(Petersen) U Diamond(48) (connected, UNSAT & SAT)
             3) Switch: Tseitin(Petersen) v Diamond(48) (UNSAT & SAT)
             4) 3-Switch Gated Tseitin(Petersen) v Diamond(48) (root GD(k=2) blind; tests shallow GD-Inproc!)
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
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
Clause = Tuple[int, ...]


# ============================================================================
# 0. Core Utilities, Canonicalization, Model Verification & Scaling Fit
# ============================================================================

@dataclass
class SolveResult:
    status: str  # "SAT", "UNSAT", "TIMEOUT"
    conflicts: int
    decisions: int
    propagations: int
    preproc_ms: float
    search_ms: float
    total_ms: float
    model: Optional[Dict[int, bool]] = None
    learned_count: int = 0
    inproc_hits: int = 0
    preproc_by: str = ""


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


def fit_beta_scaling(ns: Sequence[int], ys: Sequence[float]) -> Dict[str, float]:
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
    se_beta = math.sqrt((sse / max(1, k - 2)) / sxx) if k > 2 and sxx > 0 else 0.0
    r2 = 1.0 - (sse / syy) if syy > 0 else 1.0
    return {"beta": round(beta, 5), "se_beta": round(se_beta, 5), "r2": round(r2, 4)}


# ============================================================================
# 1. Exact F_2 & F_3 Sparse Gaussian Elimination Engines (Track 56)
# ============================================================================

def build_f2_pivots(rows: Sequence[int]) -> Optional[Dict[int, int]]:
    pivots: Dict[int, int] = {}
    for r in rows:
        while r > 1:
            b = r.bit_length() - 1
            p = pivots.get(b)
            if p is None:
                pivots[b] = r
                break
            r ^= p
        if r == 1:
            return None
    return pivots


def solve_f2_inc(pivots: Dict[int, int], extra: Sequence[int]) -> bool:
    loc: Dict[int, int] = {}
    for r in extra:
        while r > 1:
            b = r.bit_length() - 1
            p = pivots.get(b)
            if p is None:
                p = loc.get(b)
                if p is None:
                    loc[b] = r
                    break
            r ^= p
        if r == 1:
            return False
    return True


def build_f3_pivots(rows: Sequence[Tuple[int, int]]) -> Optional[Dict[int, Tuple[int, int]]]:
    pivs: Dict[int, Tuple[int, int]] = {}
    for lo, hi in rows:
        nz = lo | hi
        while nz > 1:
            b = nz.bit_length() - 1
            if not ((lo >> b) & 1):
                lo, hi = hi, lo
            p = pivs.get(b)
            if p is None:
                pivs[b] = (lo, hi)
                break
            a2, b2 = p[1], p[0]
            s1 = lo ^ a2
            s2 = hi ^ b2
            c1 = lo & a2
            c2 = hi & b2
            lo = s1 ^ c2
            hi = s2 ^ c1
            both = lo & hi
            lo ^= both
            hi ^= both
            nz = lo | hi
        if nz == 1:
            return None
    return pivs


def solve_f3_inc(pivs: Dict[int, Tuple[int, int]], extra: Sequence[Tuple[int, int]]) -> bool:
    loc: Dict[int, Tuple[int, int]] = {}
    for lo, hi in extra:
        nz = lo | hi
        while nz > 1:
            b = nz.bit_length() - 1
            if not ((lo >> b) & 1):
                lo, hi = hi, lo
            p = pivs.get(b)
            if p is None:
                p = loc.get(b)
                if p is None:
                    loc[b] = (lo, hi)
                    break
            a2, b2 = p[1], p[0]
            s1 = lo ^ a2
            s2 = hi ^ b2
            c1 = lo & a2
            c2 = hi & b2
            lo = s1 ^ c2
            hi = s2 ^ c1
            both = lo & hi
            lo ^= both
            hi ^= both
            nz = lo | hi
        if nz == 1:
            return False
    return True


# ============================================================================
# 2. FL2* Bitmask Probe Engine (Tracks 14/16)
# ============================================================================

def _mask_to_lits(mask: int) -> List[int]:
    out: List[int] = []
    m = mask
    while m:
        lsb = m & -m
        out.append(lsb.bit_length() - 1)
        m ^= lsb
    return out


class BitmaskProbeEngine:
    def __init__(self, n_vars: int, clauses: Sequence[Clause]):
        self.n = n_vars
        self.num_lits = 2 * n_vars
        self.bin_adj: List[int] = [0] * self.num_lits
        self.bin_set: Set[Tuple[int, int]] = set()
        self.long_clauses: List[Tuple[int, ...]] = []
        self.occ: List[List[int]] = [[] for _ in range(self.num_lits)]
        self.init_units: List[int] = []
        self.unsat = False

        for cl in clauses:
            lits = tuple(sorted({self.lit_to_idx(l) for l in cl}))
            if any((l ^ 1) in lits for l in lits):
                continue
            if len(lits) == 0:
                self.unsat = True
            elif len(lits) == 1:
                self.init_units.append(lits[0])
            elif len(lits) == 2:
                self.add_binary(lits[0], lits[1])
            else:
                cid = len(self.long_clauses)
                self.long_clauses.append(lits)
                for l in lits:
                    self.occ[l].append(cid)

    @staticmethod
    def lit_to_idx(lit: int) -> int:
        return 2 * (lit - 1) if lit > 0 else 2 * (-lit - 1) + 1

    @staticmethod
    def idx_to_lit(idx: int) -> int:
        v = (idx >> 1) + 1
        return v if (idx & 1) == 0 else -v

    def add_binary(self, a: int, b: int) -> bool:
        if a == (b ^ 1):
            return False
        if a == b:
            self.init_units.append(a)
            return True
        key = (a, b) if a < b else (b, a)
        if key in self.bin_set:
            return False
        self.bin_set.add(key)
        self.bin_adj[a ^ 1] |= (1 << b)
        self.bin_adj[b ^ 1] |= (1 << a)
        return True

    def propagate(self, base_mask: int, extra_lits: Sequence[int]) -> Tuple[bool, int]:
        if self.unsat:
            return False, 0
        mask = base_mask
        q = deque()
        for l in extra_lits:
            bit = 1 << l
            if mask & (1 << (l ^ 1)):
                return False, 0
            if not (mask & bit):
                mask |= bit
                q.append(l)

        bin_adj = self.bin_adj
        occ = self.occ
        long_clauses = self.long_clauses

        while q:
            l = q.popleft()
            imp = bin_adj[l] & ~mask
            while imp:
                lsb = imp & -imp
                y = lsb.bit_length() - 1
                imp ^= lsb
                if mask & (1 << (y ^ 1)):
                    return False, 0
                mask |= lsb
                q.append(y)

            neg_l = l ^ 1
            for cid in occ[neg_l]:
                cl = long_clauses[cid]
                sat = False
                un_lit = -1
                un_cnt = 0
                for x in cl:
                    if mask & (1 << x):
                        sat = True
                        break
                    if not (mask & (1 << (x ^ 1))):
                        un_lit = x
                        un_cnt += 1
                        if un_cnt > 1:
                            break
                if sat:
                    continue
                if un_cnt == 0:
                    return False, 0
                if un_cnt == 1:
                    bit = 1 << un_lit
                    if mask & (1 << (un_lit ^ 1)):
                        return False, 0
                    if not (mask & bit):
                        mask |= bit
                        q.append(un_lit)
        return True, mask


def _fl1_saturate(eng: BitmaskProbeEngine, forced: int) -> Tuple[bool, int]:
    while True:
        changed = False
        for v in range(eng.n):
            p, ng = 2 * v, 2 * v + 1
            if forced & ((1 << p) | (1 << ng)):
                continue
            ok_p, _ = eng.propagate(forced, [p])
            ok_n, _ = eng.propagate(forced, [ng])
            if not ok_p and not ok_n:
                return False, 0
            if not ok_p:
                ok, forced = eng.propagate(forced, [ng])
                if not ok:
                    return False, 0
                changed = True
            elif not ok_n:
                ok, forced = eng.propagate(forced, [p])
                if not ok:
                    return False, 0
                changed = True
        if not changed:
            break
    return True, forced


def run_fl2_star(
    n_vars: int,
    clauses: Sequence[Clause],
    max_rounds: int = 20,
    max_time: float = 4.0,
) -> Dict[str, Any]:
    """
    Exact fixed-point FL2* (immediate binary-clause injection + FL1 saturation).
    Returns status ("PROVED_UNSAT", "ALL_FORCED_SAT", "OPEN"), derived unit/binary clauses, stats.
    """
    t0 = time.perf_counter()
    eng = BitmaskProbeEngine(n_vars, clauses)
    init_bins = set(eng.bin_set)
    ok, forced = eng.propagate(0, eng.init_units)
    if not ok:
        return {
            "status": "PROVED_UNSAT",
            "derived_units": [],
            "derived_bins": [],
            "n_derived_bins": 0,
            "forced_vars": n_vars,
            "rounds": 0,
            "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    rounds = 0
    while rounds < max_rounds and (time.perf_counter() - t0) < max_time:
        rounds += 1
        ok, forced = _fl1_saturate(eng, forced)
        if not ok:
            return {
                "status": "PROVED_UNSAT",
                "derived_units": [],
                "derived_bins": [],
                "n_derived_bins": len(eng.bin_set) - len(init_bins),
                "forced_vars": forced.bit_count(),
                "rounds": rounds,
                "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        free_vars = [v for v in range(n_vars) if not (forced & ((1 << (2 * v)) | (1 << (2 * v + 1))))]
        if not free_vars:
            units = [(eng.idx_to_lit(l),) for l in _mask_to_lits(forced)]
            return {
                "status": "ALL_FORCED_SAT",
                "derived_units": units,
                "derived_bins": [],
                "n_derived_bins": len(eng.bin_set) - len(init_bins),
                "forced_vars": forced.bit_count(),
                "rounds": rounds,
                "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        added = 0
        for i1, v1 in enumerate(free_vars):
            if forced & ((1 << (2 * v1)) | (1 << (2 * v1 + 1))):
                continue
            if (time.perf_counter() - t0) >= max_time:
                break
            for l1 in (2 * v1, 2 * v1 + 1):
                if forced & ((1 << l1) | (1 << (l1 ^ 1))):
                    continue
                ok1, st1 = eng.propagate(forced, [l1])
                if not ok1:
                    ok, forced = eng.propagate(forced, [l1 ^ 1])
                    if not ok:
                        return {
                            "status": "PROVED_UNSAT",
                            "derived_units": [],
                            "derived_bins": [],
                            "n_derived_bins": len(eng.bin_set) - len(init_bins),
                            "forced_vars": forced.bit_count(),
                            "rounds": rounds,
                            "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        }
                    added += 1
                    continue
                new_imp = st1 & ~forced & ~(1 << l1) & ~eng.bin_adj[l1]
                if new_imp:
                    for y in _mask_to_lits(new_imp):
                        if eng.add_binary(l1 ^ 1, y):
                            added += 1
                for i2 in range(i1 + 1, len(free_vars)):
                    v2 = free_vars[i2]
                    if forced & ((1 << (2 * v2)) | (1 << (2 * v2 + 1))):
                        continue
                    for l2 in (2 * v2, 2 * v2 + 1):
                        if st1 & (1 << l2):
                            continue
                        if st1 & (1 << (l2 ^ 1)):
                            if eng.add_binary(l1 ^ 1, l2 ^ 1):
                                added += 1
                            continue
                        if eng.bin_adj[l1] & (1 << (l2 ^ 1)):
                            continue
                        ok2, _ = eng.propagate(st1, [l2])
                        if not ok2:
                            if eng.add_binary(l1 ^ 1, l2 ^ 1):
                                added += 1
        if added == 0:
            break

    units = [(eng.idx_to_lit(l),) for l in _mask_to_lits(forced)]
    new_bins_pairs = eng.bin_set - init_bins
    bins = [
        tuple(sorted((eng.idx_to_lit(a), eng.idx_to_lit(b)), key=lambda x: (abs(x), x)))
        for a, b in new_bins_pairs
    ]
    return {
        "status": "OPEN",
        "derived_units": units,
        "derived_bins": bins,
        "n_derived_bins": len(bins),
        "forced_vars": forced.bit_count(),
        "rounds": rounds,
        "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ============================================================================
# 3. Gauss-Deletion Engines:
#    (A) Fast Exact Lazy Boolean Mobius-GD(k=2, 3) over F_2 (with Cubic Elim)
#    (B) Automatic 1-Hot ALO+AMO Domain Lifting -> Exact d=3 Mobius-GD(k=3)
#        over F_2, F_3 (blind syntactic detector for 3-COL / d=3 CSP CNFs!)
# ============================================================================

def detect_onehot_3col_structure(n_vars: int, clauses: Sequence[Clause]) -> Optional[Tuple[int, List[Tuple[int, int]]]]:
    """
    100% blind syntactic detector for exact 1-hot d=3 coloring structure in a CNF:
    Detects disjoint positive 3-clauses (x_a v x_b v x_c) with all 3 AMO pairs (~x_i v ~x_j)
    covering all variables, plus binary conflict edges (~x_{u,c} v ~x_{v,c}) for all c in {0,1,2}.
    Returns (n_vertices, edges) iff EVERY clause in the CNF is accounted for (exact isomorphism!).
    """
    bin_neg: Set[Tuple[int, int]] = set()
    pos_triples: List[Tuple[int, int, int]] = []
    other_clauses = 0
    for c in clauses:
        if len(c) == 2 and c[0] < 0 and c[1] < 0:
            a, b = -c[0], -c[1]
            bin_neg.add((min(a, b), max(a, b)))
        elif len(c) == 3 and c[0] > 0 and c[1] > 0 and c[2] > 0:
            pos_triples.append((c[0], c[1], c[2]))
        else:
            other_clauses += 1
    if other_clauses > 0 or not pos_triples:
        return None

    used: Set[int] = set()
    groups: List[Tuple[int, int, int]] = []
    var_to_vc: Dict[int, Tuple[int, int]] = {}
    amo_used: Set[Tuple[int, int]] = set()
    for t in pos_triples:
        if any(v in used for v in t):
            return None
        pairs = ((min(t[0], t[1]), max(t[0], t[1])),
                 (min(t[0], t[2]), max(t[0], t[2])),
                 (min(t[1], t[2]), max(t[1], t[2])))
        if not all(p in bin_neg for p in pairs):
            return None
        vid = len(groups)
        groups.append(t)
        for ci, x in enumerate(t):
            used.add(x)
            var_to_vc[x] = (vid, ci)
        amo_used.update(pairs)

    if len(used) != n_vars:
        return None

    rem_edges = bin_neg - amo_used
    edge_colors: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
    for a, b in rem_edges:
        va, ca = var_to_vc[a]
        vb, cb = var_to_vc[b]
        if va == vb or ca != cb:
            return None
        edge_colors[(min(va, vb), max(va, vb))].add(ca)

    edges: List[Tuple[int, int]] = []
    for e, cols in edge_colors.items():
        if cols != {0, 1, 2}:
            return None
        edges.append(e)
    return len(groups), sorted(edges)


def run_d3_mobius_gd(
    n: int,
    edges: Sequence[Tuple[int, int]],
    k: int = 3,
    primes: Sequence[int] = (2, 3),
    max_time: float = 8.0,
) -> Dict[str, Any]:
    """Exact Track-56 Mobius-moment Gauss-Deletion(k) over F_2 & F_3 for 3-COL."""
    t0 = time.perf_counter()
    mid_map: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], int] = {}

    def get_mid(T: Tuple[int, ...], g: Tuple[int, ...]) -> int:
        key = (T, g)
        mid = mid_map.get(key)
        if mid is None:
            mid = len(mid_map) + 1
            mid_map[key] = mid
        return mid

    poly_cache_2: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], int] = {}
    poly_cache_3: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], Tuple[int, int]] = {}

    def get_poly_2_3(sc: Tuple[int, ...], bad: Tuple[int, ...]):
        key = (sc, bad)
        if key in poly_cache_2:
            return poly_cache_2[key], poly_cache_3[key]
        t1 = [(sc[i], bad[i]) for i in range(len(sc)) if bad[i] != 0]
        t0_vars = [sc[i] for i in range(len(sc)) if bad[i] == 0]
        m2 = 0
        lo3 = 0
        hi3 = 0
        for r in range(len(t0_vars) + 1):
            sign3 = 1 if (r % 2 == 0) else 2
            for sub in itertools.combinations(t0_vars, r):
                for eta in itertools.product((1, 2), repeat=r):
                    pairs = sorted(t1 + list(zip(sub, eta)))
                    T = tuple(v for v, _ in pairs)
                    g = tuple(c for _, c in pairs)
                    bit = 0 if not T else get_mid(T, g)
                    m2 ^= (1 << bit)
                    if sign3 == 1:
                        lo3 |= (1 << bit)
                    else:
                        hi3 |= (1 << bit)
        poly_cache_2[key] = m2
        poly_cache_3[key] = (lo3, hi3)
        return m2, (lo3, hi3)

    edge_set = {(min(u, v), max(u, v)) for u, v in edges}
    test_blocks: List[Tuple[int, ...]] = []
    for sz in range(1, min(k, n) + 1):
        test_blocks.extend(itertools.combinations(range(n), sz))

    surv: Dict[Tuple[int, ...], Set[Tuple[int, ...]]] = {}
    forb: Dict[Tuple[int, ...], Set[Tuple[int, ...]]] = {}
    active_blocks: Set[Tuple[int, ...]] = set()
    blocks_by_var: List[Set[Tuple[int, ...]]] = [set() for _ in range(n)]

    for B in test_blocks:
        all_t = set(itertools.product((0, 1, 2), repeat=len(B)))
        epairs = [(i, j) for i in range(len(B)) for j in range(i + 1, len(B)) if (B[i], B[j]) in edge_set]
        bad_set = set()
        if epairs:
            for t in all_t:
                for i, j in epairs:
                    if t[i] == t[j]:
                        bad_set.add(t)
                        break
        surv[B] = all_t - bad_set
        forb[B] = bad_set
        if bad_set:
            active_blocks.add(B)
            for v in B:
                blocks_by_var[v].add(B)

    all_2: List[int] = []
    all_3: List[Tuple[int, int]] = []
    for B in active_blocks:
        for bad in forb[B]:
            p2, p3 = get_poly_2_3(B, bad)
            all_2.append(p2)
            all_3.append(p3)
    global_f2 = build_f2_pivots(all_2) is not None
    global_f3 = build_f3_pivots(all_3) is not None

    if (2 in primes and not global_f2) or (3 in primes and not global_f3):
        kp = 2 if (2 in primes and not global_f2) else 3
        return {
            "status": "PROVED_UNSAT",
            "killer_p": kp,
            "deletions": 0,
            "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # If global F_2 and F_3 pass, run iterative conditioning up to max_time
    supersets: Dict[Tuple[int, ...], List[Tuple[Tuple[int, ...], Tuple[int, ...]]]] = defaultdict(list)
    for B in test_blocks:
        if len(B) > 1:
            for sz in range(1, len(B)):
                for A in itertools.combinations(B, sz):
                    supersets[A].append((B, tuple(B.index(v) for v in A)))

    def add_forb(B: Tuple[int, ...], t: Tuple[int, ...]):
        if t not in forb[B]:
            forb[B].add(t)
            if B not in active_blocks:
                active_blocks.add(B)
                for v in B:
                    blocks_by_var[v].add(B)

    deletions = 0
    while True:
        changed = False
        for S in test_blocks:
            if time.perf_counter() - t0 > max_time:
                return {"status": "OPEN", "deletions": deletions, "time_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
            touching: Set[Tuple[int, ...]] = set()
            for v in S:
                touching |= blocks_by_var[v]
            base2: List[int] = []
            base3: List[Tuple[int, int]] = []
            for B in active_blocks:
                if B in touching:
                    continue
                for bad in forb[B]:
                    p2, p3 = get_poly_2_3(B, bad)
                    if 2 in primes:
                        base2.append(p2)
                    if 3 in primes:
                        base3.append(p3)
            piv2 = build_f2_pivots(base2) if 2 in primes else {}
            if piv2 is None:
                return {"status": "PROVED_UNSAT", "killer_p": 2, "deletions": deletions, "time_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
            piv3 = build_f3_pivots(base3) if 3 in primes else {}
            if piv3 is None:
                return {"status": "PROVED_UNSAT", "killer_p": 3, "deletions": deletions, "time_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
            S_set = set(S)
            tinfo = []
            for B in touching:
                in_idx = [(i, S.index(v)) for i, v in enumerate(B) if v in S_set]
                rem_idx = [i for i, v in enumerate(B) if v not in S_set]
                rem_sc = tuple(B[i] for i in rem_idx)
                tinfo.append((B, in_idx, rem_idx, rem_sc))
            for tau in list(surv[S]):
                if tau not in surv[S]:
                    continue
                ex2, ex3 = [], []
                killed = 0
                for B, in_idx, rem_idx, rem_sc in tinfo:
                    for bad in forb[B]:
                        ok = True
                        for bi, si in in_idx:
                            if bad[bi] != tau[si]:
                                ok = False
                                break
                        if ok:
                            if not rem_sc:
                                killed = primes[0]
                                break
                            p2, p3 = get_poly_2_3(rem_sc, tuple(bad[i] for i in rem_idx))
                            if 2 in primes:
                                ex2.append(p2)
                            if 3 in primes:
                                ex3.append(p3)
                    if killed:
                        break
                if not killed:
                    if 2 in primes and not solve_f2_inc(piv2, ex2):
                        killed = 2
                    elif 3 in primes and not solve_f3_inc(piv3, ex3):
                        killed = 3
                if killed:
                    surv[S].remove(tau)
                    add_forb(S, tau)
                    deletions += 1
                    changed = True
                    if not surv[S]:
                        return {"status": "PROVED_UNSAT", "killer_p": killed, "deletions": deletions, "time_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
                    for sup, pos in supersets[S]:
                        to_rem = [t for t in surv[sup] if tuple(t[i] for i in pos) == tau]
                        for t in to_rem:
                            surv[sup].remove(t)
                            add_forb(sup, t)
                        if not surv[sup]:
                            return {"status": "PROVED_UNSAT", "killer_p": killed, "deletions": deletions, "time_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
        if not changed:
            return {"status": "OPEN", "deletions": deletions, "time_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


def run_lazy_boolean_gd(
    n_vars: int,
    clauses: Sequence[Clause],
    k_max: int = 2,
    max_rounds: int = 6,
    max_new_clauses: int = 250,
    max_time: float = 2.0,
    allow_onehot_d3: bool = False,
) -> Dict[str, Any]:
    """
    100% SOUND lazy-allocation exact Boolean F_2 Gauss-Deletion(k_max in {2, 3}) with
    Exact Cubic Elimination and resolvent-prioritized 3-block scheduling.
    - Ignores clauses of length > 3 (sound relaxation: UNSAT / deleted tuples on <=3-clauses
      strictly hold for the full CNF -> 0% FP guaranteed!).
    - When allow_onehot_d3=True and exact 1-hot d=3 structure is syntactically detected,
      lifts to d=3 Mobius-GD(k=3) over F_2, F_3.
    Returns status ("PROVED_UNSAT", "OPEN"), derived_clauses (1/2/3-clauses), counts, time_ms.
    """
    t0 = time.perf_counter()

    if allow_onehot_d3 and k_max >= 3:
        col3 = detect_onehot_3col_structure(n_vars, clauses)
        if col3 is not None:
            nv3, edges3 = col3
            r3 = run_d3_mobius_gd(nv3, edges3, k=3, primes=(2, 3), max_time=min(max_time, 6.0))
            return {
                "status": r3["status"],
                "derived_clauses": [],
                "n_derived": 0,
                "by_len": {1: 0, 2: 0, 3: 0},
                "deletions": r3["deletions"],
                "rounds": 1,
                "mode": "onehot_d3_k3",
                "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    var_bit = [1 << (i + 1) for i in range(n_vars)]
    pair_bit: Dict[Tuple[int, int], int] = {}
    idx = n_vars + 1
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            pair_bit[(i, j)] = 1 << idx
            idx += 1

    def get_quad_mask(sc: Tuple[int, ...], bad: Tuple[int, ...]) -> int:
        ln = len(sc)
        if ln == 1:
            return var_bit[sc[0]] if bad[0] == 1 else (1 ^ var_bit[sc[0]])
        elif ln == 2:
            v0, v1 = sc
            b0, b1 = bad
            pb = pair_bit[(v0, v1)]
            if b0 and b1:
                return pb
            elif b0:
                return var_bit[v0] ^ pb
            elif b1:
                return var_bit[v1] ^ pb
            else:
                return 1 ^ var_bit[v0] ^ var_bit[v1] ^ pb
        else:
            v0, v1, v2 = sc
            b0, b1, b2 = bad
            m = 0
            if not b0 and not b1 and not b2:
                m ^= 1
            if not b1 and not b2:
                m ^= var_bit[v0]
            if not b0 and not b2:
                m ^= var_bit[v1]
            if not b0 and not b1:
                m ^= var_bit[v2]
            if not b2:
                m ^= pair_bit[(v0, v1)]
            if not b1:
                m ^= pair_bit[(v0, v2)]
            if not b0:
                m ^= pair_bit[(v1, v2)]
            return m

    forb: Dict[Tuple[int, ...], Set[Tuple[int, ...]]] = defaultdict(set)
    blocks_by_var: List[Set[Tuple[int, ...]]] = [set() for _ in range(n_vars)]
    anchor: Dict[Tuple[int, ...], int] = {}
    quad_eqs: Dict[Tuple[int, ...], List[int]] = {}
    quad_pivs: Dict[Tuple[int, ...], Dict[int, int]] = {}
    active_quad: Set[Tuple[int, ...]] = set()
    clause_scopes_3: Set[Tuple[int, ...]] = set()
    cl3_by_var: List[Set[Tuple[int, ...]]] = [set() for _ in range(n_vars)]
    pair_coocc: Dict[Tuple[int, int], int] = defaultdict(int)
    fixed_vars: Set[int] = set()

    def register_forb(B: Tuple[int, ...], t: Tuple[int, ...]) -> bool:
        if t in forb[B]:
            return True
        forb[B].add(t)
        for v in B:
            blocks_by_var[v].add(B)
        if len(forb[B]) == (1 << len(B)):
            return False
        if len(B) == 1 and len(forb[B]) == 1:
            fixed_vars.add(B[0])
        qm = get_quad_mask(B, t)
        if len(B) < 3:
            r = qm
        else:
            if B not in anchor:
                anchor[B] = qm
                return True
            r = qm ^ anchor[B]
        pivs = quad_pivs.setdefault(B, {})
        eqs = quad_eqs.setdefault(B, [])
        while r > 1:
            b = r.bit_length() - 1
            p = pivs.get(b)
            if p is None:
                pivs[b] = r
                eqs.append(r)
                active_quad.add(B)
                return True
            r ^= p
        return r != 1

    for c in clauses:
        if len(c) == 0:
            return {"status": "PROVED_UNSAT", "derived_clauses": [], "n_derived": 0, "by_len": {1: 0, 2: 0, 3: 0}, "deletions": 0, "rounds": 0, "mode": f"bool_k{k_max}", "time_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
        if len(c) > 3:
            continue
        pairs = sorted((abs(l) - 1, 0 if l > 0 else 1) for l in c)
        sc = tuple(v for v, _ in pairs)
        bad = tuple(val for _, val in pairs)
        if not register_forb(sc, bad):
            return {"status": "PROVED_UNSAT", "derived_clauses": [], "n_derived": 0, "by_len": {1: 0, 2: 0, 3: 0}, "deletions": 0, "rounds": 0, "mode": f"bool_k{k_max}", "time_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
        if len(sc) == 3:
            clause_scopes_3.add(sc)
            for v in sc:
                cl3_by_var[v].add(sc)
            pair_coocc[(sc[0], sc[1])] += 1
            pair_coocc[(sc[0], sc[2])] += 1
            pair_coocc[(sc[1], sc[2])] += 1
        elif len(sc) == 2:
            pair_coocc[(sc[0], sc[1])] += 2

    # Instant global F_2 Gaussian check!
    all_q = [r for B in active_quad for r in quad_eqs[B]]
    if build_f2_pivots(all_q) is None:
        return {"status": "PROVED_UNSAT", "derived_clauses": [], "n_derived": 0, "by_len": {1: 0, 2: 0, 3: 0}, "deletions": 0, "rounds": 0, "mode": f"bool_k{k_max}_global", "time_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

    derived_clauses: List[Clause] = []
    by_len = {1: 0, 2: 0, 3: 0}
    rounds = 0

    for rnd in range(1, max_rounds + 1):
        if time.perf_counter() - t0 > max_time or len(derived_clauses) >= max_new_clauses:
            break
        rounds = rnd
        changed = False

        # Re-check global F_2 consistency at start of round
        all_q = [r for B in active_quad for r in quad_eqs[B]]
        if build_f2_pivots(all_q) is None:
            return {"status": "PROVED_UNSAT", "derived_clauses": derived_clauses, "n_derived": len(derived_clauses), "by_len": by_len, "deletions": len(derived_clauses), "rounds": rounds, "mode": f"bool_k{k_max}", "time_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

        # Build prioritized test blocks for this round
        b1 = [(i,) for i in range(n_vars) if i not in fixed_vars]
        if active_quad:
            # Exact relevance filter: a pair (u,v) can only interact with active_quad or form a
            # non-trivial collision if at least one var touches active_quad OR (u,v) co-occurs >= 2!
            aq_vars: Set[int] = set()
            for B in active_quad:
                aq_vars.update(B)
            b2 = [
                p for p in itertools.combinations(range(n_vars), 2)
                if p[0] not in fixed_vars and p[1] not in fixed_vars
                and ((p[0] in aq_vars and p[1] in aq_vars) or pair_coocc.get(p, 0) >= 2)
            ]
        else:
            # Exact optimization: when active_quad is empty, a pair (u,v) can ONLY contradict
            # if (u,v) co-occurs in >= 2 clauses (producing >= 2 reduced units/clauses)!
            b2 = [p for p, cnt in pair_coocc.items() if cnt >= 2 and p[0] not in fixed_vars and p[1] not in fixed_vars]

        test_blocks: List[Tuple[int, ...]] = b1 + b2
        if k_max >= 3:
            res_scores: Dict[Tuple[int, ...], int] = defaultdict(int)
            for w in range(n_vars):
                cls_w = list(cl3_by_var[w])
                for a_i in range(len(cls_w)):
                    s1 = set(cls_w[a_i])
                    for b_i in range(a_i + 1, len(cls_w)):
                        u = s1 | set(cls_w[b_i])
                        if len(u) == 4:
                            u.discard(w)
                            t3 = tuple(sorted(u))
                            res_scores[t3] += 2
            for sc in clause_scopes_3:
                res_scores[sc] += 1
            b3_prio = [
                t for t, _ in sorted(res_scores.items(), key=lambda kv: (-kv[1], kv[0]))
                if not any(v in fixed_vars for v in t)
            ]
            test_blocks.extend(b3_prio)

        for S in test_blocks:
            if time.perf_counter() - t0 > max_time or len(derived_clauses) >= max_new_clauses:
                break
            if len(S) > 1 and any(v in fixed_vars for v in S):
                continue
            touching: Set[Tuple[int, ...]] = set()
            for v in S:
                touching |= blocks_by_var[v]
            if not touching:
                continue

            base_rows = [r for B in active_quad if B not in touching for r in quad_eqs[B]]
            base_pivs = build_f2_pivots(base_rows)
            if base_pivs is None:
                return {"status": "PROVED_UNSAT", "derived_clauses": derived_clauses, "n_derived": len(derived_clauses), "by_len": by_len, "deletions": len(derived_clauses), "rounds": rounds, "mode": f"bool_k{k_max}", "time_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

            S_set = set(S)
            tinfo = []
            for B in touching:
                in_idx = [(i, S.index(v)) for i, v in enumerate(B) if v in S_set]
                rem_idx = [i for i, v in enumerate(B) if v not in S_set]
                rem_sc = tuple(B[i] for i in rem_idx)
                tinfo.append((B, in_idx, rem_idx, rem_sc))

            fS = forb.get(S, set())
            sub_forbs = []
            if len(S) == 2:
                for i in range(2):
                    if (S[i],) in forb:
                        sub_forbs.append(((i,), forb[(S[i],)]))
            elif len(S) == 3:
                for i in range(3):
                    if (S[i],) in forb:
                        sub_forbs.append(((i,), forb[(S[i],)]))
                for i, j in ((0, 1), (0, 2), (1, 2)):
                    if (S[i], S[j]) in forb:
                        sub_forbs.append(((i, j), forb[(S[i], S[j])]))

            for tau in itertools.product((0, 1), repeat=len(S)):
                if tau in fS:
                    continue
                if sub_forbs and any(tuple(tau[i] for i in idxs) in fb for idxs, fb in sub_forbs):
                    continue
                extra: List[int] = []
                contra = False
                for B, in_idx, rem_idx, rem_sc in tinfo:
                    for bad in forb[B]:
                        ok = True
                        for bi, si in in_idx:
                            if bad[bi] != tau[si]:
                                ok = False
                                break
                        if ok:
                            if not rem_sc:
                                contra = True
                                break
                            extra.append(get_quad_mask(rem_sc, tuple(bad[i] for i in rem_idx)))
                    if contra:
                        break
                if not contra:
                    if not base_pivs and len(extra) < 2:
                        continue
                    if not solve_f2_inc(base_pivs, extra):
                        contra = True
                if contra:
                    cl = tuple(-(S[i] + 1) if tau[i] == 1 else (S[i] + 1) for i in range(len(S)))
                    derived_clauses.append(cl)
                    by_len[len(S)] += 1
                    changed = True
                    if len(S) == 3:
                        clause_scopes_3.add(S)
                        for v in S:
                            cl3_by_var[v].add(S)
                        pair_coocc[(S[0], S[1])] += 1
                        pair_coocc[(S[0], S[2])] += 1
                        pair_coocc[(S[1], S[2])] += 1
                    elif len(S) == 2:
                        pair_coocc[(S[0], S[1])] += 2
                    if not register_forb(S, tau):
                        return {"status": "PROVED_UNSAT", "derived_clauses": derived_clauses, "n_derived": len(derived_clauses), "by_len": by_len, "deletions": len(derived_clauses), "rounds": rounds, "mode": f"bool_k{k_max}", "time_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
                    if len(derived_clauses) >= max_new_clauses:
                        break
        if not changed:
            break

    return {
        "status": "OPEN",
        "derived_clauses": derived_clauses,
        "n_derived": len(derived_clauses),
        "by_len": by_len,
        "deletions": len(derived_clauses),
        "rounds": rounds,
        "mode": f"bool_k{k_max}",
        "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ============================================================================
# 4. Mutual Fixed-Point Preprocessor: FL2* <-> Gauss-Deletion(k=2, 3)
# ============================================================================

def run_mutual_fl2_gd(
    n_vars: int,
    clauses: Sequence[Clause],
    k_max: int = 3,
    max_outer_rounds: int = 4,
    gd_time_per_round: float = 1.2,
    gd_max_new_per_round: int = 200,
    allow_onehot_d3: bool = True,
) -> Dict[str, Any]:
    """
    True mutual fixed-point preprocessor FL2* <-> Gauss-Deletion(k_max):
      Loop until fixed point (or PROVED_UNSAT):
        1) FL2* derives units + binary clauses -> injected into working CNF.
        2) Gauss-Deletion(k_max) (with optional 1-hot d=3 lift) derives new units,
           forbidden pairs (2-clauses), and forbidden triples (3-clauses) -> injected back into FL2*!
    """
    t0 = time.perf_counter()
    cur_clauses = canonicalize_clauses(clauses)
    init_set = set(cur_clauses)
    total_fl2_bins = 0
    total_fl2_units = 0
    total_gd_cls = 0
    gd_by_len = {1: 0, 2: 0, 3: 0}
    rounds = 0

    # --- Fast O(m) Global F_2 Linear/Quadratic Gate (<2 ms!) ---
    # Instantly catches embedded Tseitin / XOR contradictions before spending time on FL2* probing!
    quick_f2 = LiveF2GaussInprocessor(n_vars, cur_clauses)
    if not quick_f2.check_under_trail([]):
        return {
            "status": "PROVED_UNSAT",
            "by": "GD(global_F2)",
            "rounds": 0,
            "fl2_units": 0,
            "fl2_bins": 0,
            "gd_cls": 0,
            "gd_by_len": gd_by_len,
            "clauses_out": cur_clauses,
            "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    for rnd in range(1, max_outer_rounds + 1):
        rounds = rnd
        # --- Step A: FL2* ---
        rf = run_fl2_star(n_vars, cur_clauses, max_rounds=15, max_time=2.5)
        total_fl2_bins += rf["n_derived_bins"]
        total_fl2_units += len(rf["derived_units"])
        if rf["status"] == "PROVED_UNSAT":
            return {
                "status": "PROVED_UNSAT",
                "by": "FL2*",
                "rounds": rounds,
                "fl2_units": total_fl2_units,
                "fl2_bins": total_fl2_bins,
                "gd_cls": total_gd_cls,
                "gd_by_len": gd_by_len,
                "clauses_out": cur_clauses,
                "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        fl2_added = rf["derived_units"] + rf["derived_bins"]
        if fl2_added:
            cur_clauses = canonicalize_clauses(list(cur_clauses) + fl2_added)

        # --- Step B: Gauss-Deletion(k_max) ---
        rg = run_lazy_boolean_gd(
            n_vars,
            cur_clauses,
            k_max=k_max,
            max_rounds=2 if k_max == 3 else 4,
            max_new_clauses=gd_max_new_per_round,
            max_time=gd_time_per_round,
            allow_onehot_d3=(allow_onehot_d3 and rnd == 1),
        )
        total_gd_cls += rg["n_derived"]
        for ln in (1, 2, 3):
            gd_by_len[ln] += rg["by_len"][ln]
        if rg["status"] == "PROVED_UNSAT":
            return {
                "status": "PROVED_UNSAT",
                "by": f"GD({rg['mode']})",
                "rounds": rounds,
                "fl2_units": total_fl2_units,
                "fl2_bins": total_fl2_bins,
                "gd_cls": total_gd_cls,
                "gd_by_len": gd_by_len,
                "clauses_out": cur_clauses,
                "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        gd_added = rg["derived_clauses"]
        if not gd_added:
            break
        prev_len = len(cur_clauses)
        cur_clauses = canonicalize_clauses(list(cur_clauses) + gd_added)
        if len(cur_clauses) == prev_len:
            break

    derived_total = len(set(cur_clauses) - init_set)
    return {
        "status": "OPEN",
        "by": "NONE",
        "rounds": rounds,
        "fl2_units": total_fl2_units,
        "fl2_bins": total_fl2_bins,
        "gd_cls": total_gd_cls,
        "gd_by_len": gd_by_len,
        "derived_total": derived_total,
        "clauses_out": cur_clauses,
        "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ============================================================================
# 5. M08_MartensiticAvalanche 2WL-CDCL + Live Shallow-Node F_2 GD Inprocessor
# ============================================================================

def _luby(i: int) -> int:
    k = 1
    while (1 << k) - 1 < i:
        k += 1
    if i == (1 << k) - 1:
        return 1 << (k - 1)
    return _luby(i - (1 << (k - 1)) + 1)


class LiveF2GaussInprocessor:
    """
    Lightweight, 100% SOUND F_2 quadratic-moment inprocessor for CDCL root & shallow nodes.
    Maintains the exact F_2 quadratic equations from all clauses of length <= 3 (original + learned).
    Given the current CDCL trail at decision level dl (0 <= dl <= max_dl):
      - Conditions all active <=3-clauses on the current trail literals `trail`.
      - Checks F_2 Gaussian solvability of the resulting reduced quadratic/linear system.
      - If UNSAT over F_2: mathematically GUARANTEES that `F ∧ dec_1 ∧ ... ∧ dec_dl` is UNSAT!
        * At dl == 0: immediate 100% sound global UNSAT!
        * At dl > 0: returns the 100% sound conflict clause `[-dec_1, ..., -dec_dl]`!
    """

    def __init__(self, n_vars: int, clauses: Sequence[Clause]):
        self.n = n_vars
        self.var_bit = [1 << (i + 1) for i in range(n_vars)]
        self.pair_bit: Dict[Tuple[int, int], int] = {}
        idx = n_vars + 1
        for i in range(n_vars):
            for j in range(i + 1, n_vars):
                self.pair_bit[(i, j)] = 1 << idx
                idx += 1
        self.forb: Dict[Tuple[int, ...], Set[Tuple[int, ...]]] = defaultdict(set)
        self.blocks_by_var: List[Set[Tuple[int, ...]]] = [set() for _ in range(n_vars)]
        self.anchor: Dict[Tuple[int, ...], int] = {}
        self.quad_eqs: Dict[Tuple[int, ...], List[int]] = {}
        self.quad_pivs: Dict[Tuple[int, ...], Dict[int, int]] = {}
        self.active_quad: Set[Tuple[int, ...]] = set()
        self.unsat = False

        for c in clauses:
            self.add_clause(c)

    def _get_quad_mask(self, sc: Tuple[int, ...], bad: Tuple[int, ...]) -> int:
        ln = len(sc)
        if ln == 1:
            return self.var_bit[sc[0]] if bad[0] == 1 else (1 ^ self.var_bit[sc[0]])
        elif ln == 2:
            v0, v1 = sc
            b0, b1 = bad
            pb = self.pair_bit[(v0, v1)]
            if b0 and b1:
                return pb
            elif b0:
                return self.var_bit[v0] ^ pb
            elif b1:
                return self.var_bit[v1] ^ pb
            else:
                return 1 ^ self.var_bit[v0] ^ self.var_bit[v1] ^ pb
        else:
            v0, v1, v2 = sc
            b0, b1, b2 = bad
            m = 0
            if not b0 and not b1 and not b2:
                m ^= 1
            if not b1 and not b2:
                m ^= self.var_bit[v0]
            if not b0 and not b2:
                m ^= self.var_bit[v1]
            if not b0 and not b1:
                m ^= self.var_bit[v2]
            if not b2:
                m ^= self.pair_bit[(v0, v1)]
            if not b1:
                m ^= self.pair_bit[(v0, v2)]
            if not b0:
                m ^= self.pair_bit[(v1, v2)]
            return m

    def add_clause(self, c: Sequence[int]) -> bool:
        if len(c) == 0:
            self.unsat = True
            return False
        if len(c) > 3:
            return True
        pairs = sorted((abs(l) - 1, 0 if l > 0 else 1) for l in c)
        sc = tuple(v for v, _ in pairs)
        bad = tuple(val for _, val in pairs)
        if bad in self.forb[sc]:
            return True
        self.forb[sc].add(bad)
        for v in sc:
            self.blocks_by_var[v].add(sc)
        if len(self.forb[sc]) == (1 << len(sc)):
            self.unsat = True
            return False
        qm = self._get_quad_mask(sc, bad)
        if len(sc) < 3:
            r = qm
        else:
            if sc not in self.anchor:
                self.anchor[sc] = qm
                return True
            r = qm ^ self.anchor[sc]
        pivs = self.quad_pivs.setdefault(sc, {})
        eqs = self.quad_eqs.setdefault(sc, [])
        while r > 1:
            b = r.bit_length() - 1
            p = pivs.get(b)
            if p is None:
                pivs[b] = r
                eqs.append(r)
                self.active_quad.add(sc)
                return True
            r ^= p
        if r == 1:
            self.unsat = True
            return False
        return True

    def check_under_trail(self, trail: Sequence[int]) -> bool:
        """
        Return True if F_2 moment system conditioned on `trail` is solvable,
        False if PROVED UNSAT over F_2!
        """
        if self.unsat:
            return False
        if not self.active_quad and not trail:
            return True
        assign_map: Dict[int, int] = {abs(l) - 1: (1 if l > 0 else 0) for l in trail}
        touching: Set[Tuple[int, ...]] = set()
        for v in assign_map:
            touching |= self.blocks_by_var[v]

        rows: List[int] = [r for B in self.active_quad if B not in touching for r in self.quad_eqs[B]]
        # Add reduced equations from touching blocks
        for B in touching:
            rem_idx = [i for i, v in enumerate(B) if v not in assign_map]
            rem_sc = tuple(B[i] for i in rem_idx)
            in_idx = [(i, assign_map[v]) for i, v in enumerate(B) if v in assign_map]
            for bad in self.forb[B]:
                ok = True
                for bi, aval in in_idx:
                    if bad[bi] != aval:
                        ok = False
                        break
                if ok:
                    if not rem_sc:
                        return False
                    rows.append(self._get_quad_mask(rem_sc, tuple(bad[i] for i in rem_idx)))
        if not rows:
            return True
        return build_f2_pivots(rows) is not None


def solve_cdcl_cocktail(
    n_vars: int,
    orig_clauses: Sequence[Clause],
    use_m08: bool = False,
    preproc_mode: str = "none",  # "none", "fl2", "fl2_gd2", "fl2_gd3"
    use_gd_inproc: bool = False,
    max_conflicts: int = 120000,
    timeout_sec: float = 20.0,
    restart_base: int = 100,
) -> SolveResult:
    """
    100% SOUND 2WL-CDCL engine with:
      - Optional M08_MartensiticAvalanche collective shear probing (Track 23)
      - Optional preprocessors: FL2*, FL2* <-> GD(k=2), FL2* <-> GD(k=3)
      - Optional live root/shallow-node F_2 Gauss-Deletion inprocessor (dl <= 3)
    Every SAT model is strictly verified against `orig_clauses`!
    """
    t_total0 = time.perf_counter()
    work_clauses = canonicalize_clauses(orig_clauses)
    preproc_by = ""

    # --- Phase 1: Optional 0-branching Preprocessor ---
    if preproc_mode == "fl2":
        rf = run_fl2_star(n_vars, work_clauses, max_rounds=15, max_time=2.5)
        if rf["status"] == "PROVED_UNSAT":
            pm = (time.perf_counter() - t_total0) * 1000.0
            return SolveResult("UNSAT", 0, 0, 0, pm, 0.0, pm, None, 0, 0, "FL2*")
        extra = rf["derived_units"] + rf["derived_bins"]
        if extra:
            work_clauses = canonicalize_clauses(list(work_clauses) + extra)
    elif preproc_mode == "fl2_gd2":
        rm = run_mutual_fl2_gd(n_vars, work_clauses, k_max=2, max_outer_rounds=3, gd_time_per_round=0.6, gd_max_new_per_round=150, allow_onehot_d3=True)
        if rm["status"] == "PROVED_UNSAT":
            pm = (time.perf_counter() - t_total0) * 1000.0
            return SolveResult("UNSAT", 0, 0, 0, pm, 0.0, pm, None, 0, 0, rm["by"])
        work_clauses = rm["clauses_out"]
    elif preproc_mode == "fl2_gd3":
        rm = run_mutual_fl2_gd(n_vars, work_clauses, k_max=3, max_outer_rounds=2, gd_time_per_round=0.35, gd_max_new_per_round=140, allow_onehot_d3=True)
        if rm["status"] == "PROVED_UNSAT":
            pm = (time.perf_counter() - t_total0) * 1000.0
            return SolveResult("UNSAT", 0, 0, 0, pm, 0.0, pm, None, 0, 0, rm["by"])
        work_clauses = rm["clauses_out"]

    t_search0 = time.perf_counter()
    preproc_ms = (t_search0 - t_total0) * 1000.0

    # --- Phase 2: 2WL-CDCL (+ M08 + optional Live GD-Inprocessor) ---
    val = [0] * (n_vars + 1)
    level = [0] * (n_vars + 1)
    reason: List[Optional[int]] = [None] * (n_vars + 1)
    phase = [-1] * (n_vars + 1)
    activity = [0.0] * (n_vars + 1)
    var_inc = 1.0
    var_decay = 0.95

    db_cl: List[List[int]] = []
    watches: Dict[int, List[int]] = defaultdict(list)
    trail: List[int] = []
    trail_lim: List[int] = []
    qhead = 0

    gd_inproc: Optional[LiveF2GaussInprocessor] = LiveF2GaussInprocessor(n_vars, work_clauses) if use_gd_inproc else None
    inproc_hits = 0
    # Track which shallow decision tuples were already checked so we never re-check redundantly
    checked_shallow: Set[Tuple[int, ...]] = set()
    inproc_new_short = 0

    def lit_val(lit: int) -> int:
        v = val[abs(lit)]
        return v if lit > 0 else -v

    def assign(lit: int, dl: int, reas: Optional[int]) -> bool:
        v = abs(lit)
        s = 1 if lit > 0 else -1
        if val[v] != 0:
            return val[v] == s
        val[v] = s
        level[v] = dl
        reason[v] = reas
        phase[v] = s
        trail.append(lit)
        return True

    def backtrack(target_dl: int):
        nonlocal qhead
        while len(trail_lim) > target_dl:
            lim = trail_lim.pop()
            while len(trail) > lim:
                lit = trail.pop()
                v = abs(lit)
                val[v] = 0
                reason[v] = None
        qhead = len(trail)

    def make_res(status: str, confs: int, decs: int, props: int, model: Optional[Dict[int, bool]] = None, learnt_n: int = 0, by: str = "") -> SolveResult:
        now = time.perf_counter()
        return SolveResult(
            status=status,
            conflicts=confs,
            decisions=decs,
            propagations=props,
            preproc_ms=round(preproc_ms, 2),
            search_ms=round((now - t_search0) * 1000.0, 2),
            total_ms=round((now - t_total0) * 1000.0, 2),
            model=model,
            learned_count=learnt_n,
            inproc_hits=inproc_hits,
            preproc_by=by,
        )

    for c in work_clauses:
        cl = list(c)
        if len(cl) == 0:
            return make_res("UNSAT", 0, 0, 0, by="UP")
        if len(cl) == 1:
            if not assign(cl[0], 0, None):
                return make_res("UNSAT", 0, 0, 0, by="UP")
            continue
        cid = len(db_cl)
        db_cl.append(cl)
        watches[cl[0]].append(cid)
        watches[cl[1]].append(cid)
        for lit in cl:
            activity[abs(lit)] += 0.1

    propagations = 0
    conflicts = 0
    decisions = 0
    learned_count = 0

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
                cl = db_cl[cid]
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

    def bump(v: int):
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
            cl = db_cl[cid]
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

    def add_learnt_clause(learnt: List[int], bt_dl: int):
        nonlocal learned_count, inproc_new_short
        backtrack(bt_dl)
        if len(learnt) == 1:
            assign(learnt[0], 0, None)
            if gd_inproc is not None:
                gd_inproc.add_clause(learnt)
                inproc_new_short += 1
        else:
            cid = len(db_cl)
            db_cl.append(learnt)
            watches[learnt[0]].append(cid)
            watches[learnt[1]].append(cid)
            learned_count += 1
            if gd_inproc is not None and len(learnt) <= 3:
                gd_inproc.add_clause(learnt)
                inproc_new_short += 1
            assign(learnt[0], bt_dl, cid)

    def martensitic_shear_pick(top_vars: List[int]) -> Optional[int]:
        nonlocal qhead
        cur_dl = len(trail_lim)
        best_lit = None
        best_wave = -1.0
        for v in top_vars:
            if val[v] != 0:
                continue
            waves = [0, 0]
            for s_idx, lit in enumerate((v, -v)):
                saved_q = qhead
                trail_lim.append(len(trail))
                assign(lit, cur_dl + 1, None)
                t_before = len(trail)
                confl = propagate()
                wave_sz = len(trail) - t_before
                backtrack(cur_dl)
                qhead = saved_q
                if confl is not None:
                    if cur_dl == 0:
                        if not assign(-lit, 0, None):
                            return 0
                        if propagate() is not None:
                            return 0
                        return None
                    else:
                        return lit
                waves[s_idx] = wave_sz
            score = (waves[0] + 1) * (waves[1] + 1) + 0.1 * (waves[0] + waves[1])
            if score > best_wave:
                best_wave = score
                best_lit = v if (waves[0] >= waves[1]) else -v
        return best_lit

    if propagate() is not None:
        return make_res("UNSAT", 0, 0, propagations, by="UP")

    restart_idx = 1
    next_restart = restart_base * _luby(restart_idx)
    conflicts_since_restart = 0

    while True:
        if conflicts >= max_conflicts or (conflicts & 63 == 0 and time.perf_counter() - t_search0 > timeout_sec):
            return make_res("TIMEOUT", conflicts, decisions, propagations, None, learned_count)

        # --- Live Shallow-Node F_2 Gauss-Deletion Inprocessing (dl <= 3) ---
        if gd_inproc is not None:
            cur_dl = len(trail_lim)
            should_check = False
            if cur_dl == 0 and inproc_new_short >= 3:
                should_check = True
                inproc_new_short = 0
                checked_shallow.clear()
            elif 1 <= cur_dl <= 3 and len(gd_inproc.active_quad) >= 4:
                dec_key = tuple(trail[lim] for lim in trail_lim)
                if dec_key not in checked_shallow and len(checked_shallow) < 400:
                    checked_shallow.add(dec_key)
                    should_check = True

            if should_check:
                if not gd_inproc.check_under_trail(trail):
                    inproc_hits += 1
                    conflicts += 1
                    if cur_dl == 0:
                        return make_res("UNSAT", conflicts, decisions, propagations, None, learned_count, by="GD-Inproc")
                    # Construct 100% SOUND conflict clause negating current decision literals!
                    dec_lits = [trail[lim] for lim in trail_lim]
                    learnt_gd = [-l for l in reversed(dec_lits)]
                    bt_dl = cur_dl - 1
                    for l in learnt_gd:
                        bump(abs(l))
                    add_learnt_clause(learnt_gd, bt_dl)
                    # Propagate the newly forced literal immediately
                    confl_after = propagate()
                    while confl_after is not None:
                        conflicts += 1
                        conflicts_since_restart += 1
                        if len(trail_lim) == 0:
                            return make_res("UNSAT", conflicts, decisions, propagations, None, learned_count)
                        learnt, bt2 = analyze(confl_after)
                        add_learnt_clause(learnt, bt2)
                        var_inc /= var_decay
                        confl_after = propagate()
                    continue

        unassigned = [v for v in range(1, n_vars + 1) if val[v] == 0]
        if not unassigned:
            model = {v: (val[v] == 1) for v in range(1, n_vars + 1)}
            assert verify_model(orig_clauses, model), "CRITICAL: CDCL returned invalid SAT model!"
            return make_res("SAT", conflicts, decisions, propagations, model, learned_count)

        chosen_lit: Optional[int] = None
        if use_m08 and len(trail_lim) <= 3 and len(unassigned) > 1:
            top_k = sorted(unassigned, key=lambda v: activity[v], reverse=True)[:6]
            probe_res = martensitic_shear_pick(top_k)
            if probe_res == 0:
                return make_res("UNSAT", conflicts, decisions, propagations, None, learned_count)
            elif probe_res is None:
                continue
            else:
                chosen_lit = probe_res

        if chosen_lit is None:
            best_v = max(unassigned, key=lambda v: activity[v])
            chosen_lit = best_v if phase[best_v] > 0 else -best_v

        decisions += 1
        trail_lim.append(len(trail))
        assign(chosen_lit, len(trail_lim), None)

        while True:
            confl = propagate()
            if confl is None:
                break
            conflicts += 1
            conflicts_since_restart += 1
            if len(trail_lim) == 0:
                return make_res("UNSAT", conflicts, decisions, propagations, None, learned_count)
            learnt, bt_dl = analyze(confl)
            add_learnt_clause(learnt, bt_dl)
            var_inc /= var_decay

        if conflicts_since_restart >= next_restart:
            backtrack(0)
            restart_idx += 1
            next_restart = restart_base * _luby(restart_idx)
            conflicts_since_restart = 0


# ============================================================================
# 6. Benchmark Generators (Diamond-3SAT, Tseitin, Mycielski, Ramsey, Bosses)
# ============================================================================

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


def generate_diamond_3sat(n: int, seed: int, d: int = 6) -> Optional[List[Clause]]:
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


def collect_diamond(n: int, n_unsat: int, n_sat: int, seed_start: int = 1) -> Tuple[List[Tuple[int, List[Clause]]], List[Tuple[int, List[Clause]]]]:
    unsats: List[Tuple[int, List[Clause]]] = []
    sats: List[Tuple[int, List[Clause]]] = []
    sd = seed_start
    while len(unsats) < n_unsat or len(sats) < n_sat:
        cls = generate_diamond_3sat(n, sd, d=6)
        sd += 1
        if cls is None:
            continue
        r = solve_cdcl_cocktail(n, cls, use_m08=False, preproc_mode="none")
        if r.status == "UNSAT" and len(unsats) < n_unsat:
            unsats.append((sd - 1, cls))
        elif r.status == "SAT" and len(sats) < n_sat:
            sats.append((sd - 1, cls))
    return unsats, sats


def xor3_clauses(a: int, b: int, c: int, rhs: int) -> List[Clause]:
    out = []
    for va, vb, vc in itertools.product((0, 1), repeat=3):
        if (va + vb + vc) % 2 != rhs:
            out.append((-(a) if va else a, -(b) if vb else b, -(c) if vc else c))
    return out


def get_petersen_edges() -> Tuple[int, List[Tuple[int, int]]]:
    outer = [(i, (i + 1) % 5) for i in range(5)]
    inner = [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
    spokes = [(i, 5 + i) for i in range(5)]
    return 10, sorted((min(u, v), max(u, v)) for u, v in outer + inner + spokes)


def build_tseitin_petersen(var_offset: int = 0, unsat: bool = True, switch_var: Optional[int] = None, switch_rhs: int = 0) -> Tuple[int, List[Clause]]:
    """
    Build Tseitin(Petersen) on 15 edge vars (var_offset+1 .. var_offset+15).
    If switch_var is given, uses 1 extra aux var (var_offset+16) so vertex 0 has:
      e0 + e1 + e2 + switch_var = switch_rhs (mod 2)
    which forces `switch_var = switch_rhs (mod 2)` over F_2 (UNSAT iff switch_var != switch_rhs)!
    Returns (n_vars_used, clauses).
    """
    nv, edges = get_petersen_edges()
    inc: List[List[int]] = [[] for _ in range(nv)]
    for eid, (u, v) in enumerate(edges):
        inc[u].append(var_offset + eid + 1)
        inc[v].append(var_offset + eid + 1)
    clauses: List[Clause] = []
    used = 15
    for v in range(nv):
        e0, e1, e2 = inc[v]
        if v == 0 and switch_var is not None:
            aux = var_offset + 16
            used = 16
            clauses.extend(xor3_clauses(e0, e1, aux, 0))
            clauses.extend(xor3_clauses(aux, e2, switch_var, switch_rhs))
        else:
            rhs = (1 if (unsat and v == 0) else 0)
            clauses.extend(xor3_clauses(e0, e1, e2, rhs))
    return used, canonicalize_clauses(clauses)


def shift_clauses(clauses: Sequence[Clause], offset: int) -> List[Clause]:
    return [tuple((l + offset) if l > 0 else (l - offset) for l in c) for c in clauses]


def generate_mycielski_graph(order: int) -> Tuple[int, List[Tuple[int, int]]]:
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


def generate_kcol_cnf(n_verts: int, edges: Sequence[Tuple[int, int]], k: int = 3) -> Tuple[int, List[Clause]]:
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


def generate_ramsey(N: int, s: int, t: int) -> Tuple[int, List[Clause]]:
    edge_var = {}
    vid = 0
    for i in range(N):
        for j in range(i + 1, N):
            vid += 1
            edge_var[(i, j)] = vid
    clauses: List[Clause] = []
    for comb in itertools.combinations(range(N), s):
        clauses.append(tuple(-edge_var[(comb[a], comb[b])] for a in range(s) for b in range(a + 1, s)))
    for comb in itertools.combinations(range(N), t):
        clauses.append(tuple(edge_var[(comb[a], comb[b])] for a in range(t) for b in range(a + 1, t)))
    return vid, canonicalize_clauses(clauses)


PC3_MUS_CLAUSES: List[Clause] = [
    (-5, -6, 7), (-3, -4, 6), (-3, 4, 10), (-2, -6, -10), (-2, -3, -4),
    (-2, -3, 6), (-1, -6, -10), (-1, -3, -5), (1, -6, 8), (1, 4, 9),
    (2, -8, -10), (2, -6, 10), (2, 5, 7), (3, -5, -7), (3, 5, 10),
    (3, 6, -8), (3, 8, 9), (4, -7, 9), (6, 8, -9),
]


def extract_critical_gate_clause(n: int, clauses: Sequence[Clause]) -> Tuple[List[Clause], Clause]:
    """
    Given an UNSAT CNF `clauses`, return (rem_clauses, c_gate) such that:
      - `rem_clauses + [c_gate]` is strictly UNSAT, AND
      - `rem_clauses` is strictly SAT!
    (Shrinks until a critical clause is exposed; takes <10ms on n<=48.)
    """
    cur = list(clauses)
    assert solve_cdcl_cocktail(n, cur, use_m08=True).status == "UNSAT"
    # First check if dropping a single clause already makes it SAT (fast path)
    for i in range(len(cur)):
        cand = cur[:i] + cur[i + 1 :]
        if solve_cdcl_cocktail(n, cand, use_m08=True).status == "SAT":
            return cand, cur[i]
    # Otherwise greedily drop non-essential clauses until removing one makes it SAT
    i = 0
    while i < len(cur):
        cand = cur[:i] + cur[i + 1 :]
        if solve_cdcl_cocktail(n, cand, use_m08=True).status == "UNSAT":
            cur = cand
        else:
            return cand, cur[i]
    raise RuntimeError("Failed to find critical gate clause!")


def build_part1b_bosses() -> List[Dict[str, Any]]:
    """
    Build all 6 structurally-mixed bosses + 6 verified SAT twins (0% FP audit!).
    """
    bosses: List[Dict[str, Any]] = []

    # 1. Tseitin(Petersen) U Diamond(36) [connected via planted-SAT bridges!]
    _, diam36_sat_list = collect_diamond(36, 0, 1, seed_start=10)
    diam36_cl = diam36_sat_list[0][1]
    diam36_model = solve_cdcl_cocktail(36, diam36_cl).model
    assert diam36_model is not None
    t_used, ts_u = build_tseitin_petersen(var_offset=36, unsat=True)
    _, ts_s = build_tseitin_petersen(var_offset=36, unsat=False)
    # Add 15 bridge 3-clauses linking Diamond(36) <-> Tseitin(Petersen), always satisfied by diam36_model!
    rng1 = random.Random(5901)
    bridges1: List[Clause] = []
    for eid in range(15):
        tv = 37 + eid
        dv1, dv2 = rng1.sample(range(1, 37), 2)
        l1 = dv1 if diam36_model[dv1] else -dv1
        l2 = dv2 if rng1.random() < 0.5 else -dv2
        lt = tv if rng1.random() < 0.5 else -tv
        bridges1.append((l1, l2, lt))
    bosses.append({
        "name": "1. Tseitin(Petersen) U Diamond(36)",
        "n": 36 + t_used,
        "unsat_clauses": canonicalize_clauses(diam36_cl + ts_u + bridges1),
        "sat_clauses": canonicalize_clauses(diam36_cl + ts_s + bridges1),
    })

    # 2. Coupled Diamond(28) -> Tseitin(Petersen) [NEITHER component UNSAT alone!]
    # Replace critical clause c_gate=(l1,l2,l3) of Diamond(28) UNSAT with (l1,l2,u) and (~u,l3,s):
    #   s=0 => Diamond(28) UNSAT -> forces s=1 (ONLY FL2* sees this; GD(k=2) dies at n=14-16!).
    #   s=1 => Diamond(28) STRICTLY SAT, AND Tseitin(Petersen) with e0+e1+e2+s = 0 (mod 2) becomes UNSAT!
    diam28_u_list, _ = collect_diamond(28, 1, 0, seed_start=1)
    d28_rem, c_gate = extract_critical_gate_clause(28, diam28_u_list[0][1])
    u_var = 29
    s_var = 30
    gated_d28 = d28_rem + [(c_gate[0], c_gate[1], u_var), (-u_var, c_gate[2], s_var)]
    # Tseitin(Petersen) on vars 31..46: sum of eqs = s_var (mod 2) -> UNSAT when s_var=1, SAT when s_var=0!
    t2_used, ts_coupled_u = build_tseitin_petersen(var_offset=30, unsat=False, switch_var=s_var, switch_rhs=0)
    # SAT twin: switch_rhs = 1 -> SAT when s_var=1!
    _, ts_coupled_s = build_tseitin_petersen(var_offset=30, unsat=False, switch_var=s_var, switch_rhs=1)
    bosses.append({
        "name": "2. Coupled Diamond(28)->Tseitin(Pet)",
        "n": 30 + t2_used,
        "unsat_clauses": canonicalize_clauses(gated_d28 + ts_coupled_u),
        "sat_clauses": canonicalize_clauses(gated_d28 + ts_coupled_s),
    })

    # 3. Grotzsch M4 (3-COL CNF, 11v -> 33 Boolean vars) + SAT twin M4 - e
    nv_m4, e_m4 = generate_mycielski_graph(4)
    n_m4_cnf, cl_m4 = generate_kcol_cnf(nv_m4, e_m4, 3)
    _, cl_m4_sat = generate_kcol_cnf(nv_m4, e_m4[:-1], 3)
    bosses.append({
        "name": "3. Grotzsch M4 (3-COL, 33v)",
        "n": n_m4_cnf,
        "unsat_clauses": cl_m4,
        "sat_clauses": cl_m4_sat,
    })

    # 4. Mycielski M5 (3-COL CNF, 23v -> 69 Boolean vars) + SAT twin 3-col subgraph
    nv_m5, e_m5 = generate_mycielski_graph(5)
    n_m5_cnf, cl_m5 = generate_kcol_cnf(nv_m5, e_m5, 3)
    rng_m5 = random.Random(56)
    col_m5 = [rng_m5.randrange(3) for _ in range(nv_m5)]
    e_m5_sat = [(u, v) for u, v in e_m5 if col_m5[u] != col_m5[v]]
    _, cl_m5_sat = generate_kcol_cnf(nv_m5, e_m5_sat, 3)
    bosses.append({
        "name": "4. Mycielski M5 (3-COL, 69v)",
        "n": n_m5_cnf,
        "unsat_clauses": cl_m5,
        "sat_clauses": cl_m5_sat,
    })

    # 5. PC3-MUS + 30 decoys (40v, connected via planted-SAT bridges) + SAT twin
    rng_pc = random.Random(59)
    dec_val = {v: rng_pc.choice([0, 1]) for v in range(11, 41)}
    decoys: List[Clause] = []
    for i in range(30):
        c_var = (i % 10) + 1
        d1, d2 = rng_pc.sample(range(11, 41), 2)
        l0 = c_var if rng_pc.random() < 0.5 else -c_var
        l1 = d1 if dec_val[d1] == 1 else -d1
        l2 = d2 if rng_pc.random() < 0.5 else -d2
        decoys.append((l0, l1, l2))
    for _ in range(90):
        vs = rng_pc.sample(range(11, 41), 3)
        lits = [vs[0] if dec_val[vs[0]] == 1 else -vs[0]]
        for v in vs[1:]:
            lits.append(v if rng_pc.random() < 0.5 else -v)
        decoys.append(tuple(lits))
    bosses.append({
        "name": "5. PC3-MUS + 30 decoys (40v)",
        "n": 40,
        "unsat_clauses": canonicalize_clauses(list(PC3_MUS_CLAUSES) + decoys),
        "sat_clauses": canonicalize_clauses(list(PC3_MUS_CLAUSES[:-1]) + decoys),
    })

    # 6. Broken-XOR(Petersen) + 3-SAT Domino (44v, NEITHER component UNSAT alone!)
    # Take Tseitin(Petersen) UNSAT on vars 1..15, REMOVE 1 clause c_broken -> XOR is now SAT!
    # Repair c_broken = (a, b, c) ONLY when switch s=1 via (a, b, t_rep), (~t_rep, c, ~s).
    # Drive s=1 via critical-gated Diamond(26) on vars 18..43 (+ aux u=44, s=16, t_rep=17)!
    _, ts_pet_full = build_tseitin_petersen(var_offset=0, unsat=True)
    c_broken = ts_pet_full[0]
    ts_broken = list(ts_pet_full[1:])  # Strictly SAT!
    s_b = 16
    t_rep = 17
    repair_cls = [(c_broken[0], c_broken[1], t_rep), (-t_rep, c_broken[2], -s_b)]
    diam26_u_list, _ = collect_diamond(26, 1, 0, seed_start=1)
    d26_rem_raw, g_cl_raw = extract_critical_gate_clause(26, diam26_u_list[0][1])
    d26_rem = shift_clauses(d26_rem_raw, 17)
    g_cl = shift_clauses([g_cl_raw], 17)[0]
    u_b = 44
    d26_driver = d26_rem + [(g_cl[0], g_cl[1], u_b), (-u_b, g_cl[2], s_b)]
    bosses.append({
        "name": "6. Broken-XOR(Pet) + 3-SAT (44v)",
        "n": 44,
        "unsat_clauses": canonicalize_clauses(ts_broken + repair_cls + d26_driver),
        "sat_clauses": canonicalize_clauses(ts_broken[1:] + repair_cls + d26_driver),
    })

    # Verify exact ground truth for ALL 6 bosses and ALL 6 SAT twins!
    for b in bosses:
        ru = solve_cdcl_cocktail(b["n"], b["unsat_clauses"], use_m08=True)
        rs = solve_cdcl_cocktail(b["n"], b["sat_clauses"], use_m08=True)
        assert ru.status == "UNSAT", f"Boss {b['name']} UNSAT check failed: {ru.status}"
        assert rs.status == "SAT" and rs.model is not None and verify_model(b["sat_clauses"], rs.model), f"Boss {b['name']} SAT twin failed!"
    return bosses


def get_dodec_edges() -> Tuple[int, List[Tuple[int, int]]]:
    """Dodecahedron: 20 vertices, 30 edges, 3-regular symmetric graph."""
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 0),
        (0, 5), (1, 6), (2, 7), (3, 8), (4, 9),
        (5, 10), (10, 6), (6, 11), (11, 7), (7, 12), (12, 8), (8, 13), (13, 9), (9, 14), (14, 5),
        (10, 15), (11, 16), (12, 17), (13, 18), (14, 19),
        (15, 16), (16, 17), (17, 18), (18, 19), (19, 15),
    ]
    return 20, sorted((min(u, v), max(u, v)) for u, v in edges)


def get_gp_3reg_edges(m_ring: int = 14, step: int = 5) -> Tuple[int, List[Tuple[int, int]]]:
    """Generalized Petersen graph GP(m_ring, step): 2*m_ring vertices, 3*m_ring edges, 3-regular expander."""
    outer = [(i, (i + 1) % m_ring) for i in range(m_ring)]
    inner = [(m_ring + i, m_ring + (i + step) % m_ring) for i in range(m_ring)]
    spokes = [(i, m_ring + i) for i in range(m_ring)]
    return 2 * m_ring, sorted((min(u, v), max(u, v)) for u, v in outer + inner + spokes)


def build_tseitin_graph(
    nv: int,
    edges: Sequence[Tuple[int, int]],
    var_offset: int = 0,
    unsat: bool = True,
    switch_var: Optional[int] = None,
    switch_rhs: int = 0,
) -> Tuple[int, List[Clause]]:
    inc: List[List[int]] = [[] for _ in range(nv)]
    for eid, (u, v) in enumerate(edges):
        inc[u].append(var_offset + eid + 1)
        inc[v].append(var_offset + eid + 1)
    clauses: List[Clause] = []
    used = len(edges)
    for v in range(nv):
        e0, e1, e2 = inc[v]
        if v == 0 and switch_var is not None:
            aux = var_offset + len(edges) + 1
            used = len(edges) + 1
            clauses.extend(xor3_clauses(e0, e1, aux, 0))
            clauses.extend(xor3_clauses(aux, e2, switch_var, switch_rhs))
        else:
            rhs = (1 if (unsat and v == 0) else 0)
            clauses.extend(xor3_clauses(e0, e1, e2, rhs))
    return used, canonicalize_clauses(clauses)


def build_part2b_structured_bosses() -> List[Dict[str, Any]]:
    """
    Build structured CDCL bosses for Part 2B (+ SAT controls):
      1) Ramsey R(3,4) N=9 (UNSAT) & N=8 (SAT)
      2) Tseitin(Petersen 10v/15e) U Diamond(48) [connected via planted-SAT bridges]
      3) Tseitin(GP(14,5) 28v/42e) U Diamond(48) [hard XOR core inside Diamond(48)!]
      4) Switch: Tseitin(Dodec 20v/30e) v Diamond(48) (s=0 -> Tseitin UNSAT, s=1 -> Diamond UNSAT)
      5) 3-Switch Gated Tseitin(Dodec 20v/30e) v Diamond(48) (root GD(k=2) BLIND; shallow GD-Inproc catches!)
    """
    out: List[Dict[str, Any]] = []

    # 1. Ramsey R(3,4)
    n9, cl9 = generate_ramsey(9, 3, 4)
    n8, cl8 = generate_ramsey(8, 3, 4)
    out.append({"name": "R(3,4) N=9 (36v)", "n": n9, "unsat_clauses": cl9, "sat_n": n8, "sat_clauses": cl8})

    # Collect one UNSAT and one SAT Diamond(48)
    d48_u_list, d48_s_list = collect_diamond(48, 1, 1, seed_start=1)
    d48_u = d48_u_list[0][1]
    d48_s = d48_s_list[0][1]
    d48_s_model = solve_cdcl_cocktail(48, d48_s).model
    assert d48_s_model is not None
    d48_rem, cg48 = extract_critical_gate_clause(48, d48_u)

    # 2. Tseitin(Petersen) U Diamond(48) [connected via SAT bridges]
    tu, ts_u = build_tseitin_petersen(var_offset=48, unsat=True)
    _, ts_s = build_tseitin_petersen(var_offset=48, unsat=False)
    rng = random.Random(5920)
    br = []
    for eid in range(15):
        tv = 49 + eid
        dv1, dv2 = rng.sample(range(1, 49), 2)
        l1 = dv1 if d48_s_model[dv1] else -dv1
        l2 = dv2 if rng.random() < 0.5 else -dv2
        lt = tv if rng.random() < 0.5 else -tv
        br.append((l1, l2, lt))
    out.append({
        "name": "Tseitin(Pet) U Diamond(48) (63v)",
        "n": 48 + tu,
        "unsat_clauses": canonicalize_clauses(d48_s + ts_u + br),
        "sat_n": 48 + tu,
        "sat_clauses": canonicalize_clauses(d48_s + ts_s + br),
    })

    # 3. Tseitin(GP(14,5) 28v/42e) U Diamond(48) (90v) [hard XOR core!]
    nv_gp, e_gp = get_gp_3reg_edges(14, 5)
    tgp, ts_gp_u = build_tseitin_graph(nv_gp, e_gp, var_offset=48, unsat=True)
    _, ts_gp_s = build_tseitin_graph(nv_gp, e_gp, var_offset=48, unsat=False)
    br_gp = []
    for eid in range(20):
        tv = 49 + eid
        dv1, dv2 = rng.sample(range(1, 49), 2)
        l1 = dv1 if d48_s_model[dv1] else -dv1
        l2 = dv2 if rng.random() < 0.5 else -dv2
        lt = tv if rng.random() < 0.5 else -tv
        br_gp.append((l1, l2, lt))
    out.append({
        "name": "Tseitin(GP28) U Diamond(48) (90v)",
        "n": 48 + tgp,
        "unsat_clauses": canonicalize_clauses(d48_s + ts_gp_u + br_gp),
        "sat_n": 48 + tgp,
        "sat_clauses": canonicalize_clauses(d48_s + ts_gp_s + br_gp),
    })

    # 4. Switch: Tseitin(Dodecahedron 20v/30e) v Diamond(48) (81v)
    nv_dod, e_dod = get_dodec_edges()
    s_sw = 49
    u_sw = 50
    d48_gated_u = d48_rem + [(cg48[0], cg48[1], u_sw), (-u_sw, cg48[2], -s_sw)]
    d48_gated_s = d48_rem + [(cg48[0], cg48[1], u_sw)]
    tu3, ts_sw = build_tseitin_graph(nv_dod, e_dod, var_offset=50, unsat=False, switch_var=s_sw, switch_rhs=1)
    out.append({
        "name": "Switch: Tseitin(Dodec) v Diam(48) (81v)",
        "n": 50 + tu3,
        "unsat_clauses": canonicalize_clauses(d48_gated_u + ts_sw),
        "sat_n": 50 + tu3,
        "sat_clauses": canonicalize_clauses(d48_gated_s + ts_sw),
    })

    # 5. 3-Switch Gated Tseitin(Dodecahedron 20v/30e) v Diamond(48) (85v)
    # 3 switches s1, s2, s3 (vars 49, 50, 51):
    #   - If ANY s_i == 1 -> Diamond(48) is restored (UNSAT)
    #   - If s1=0 AND s2=0 AND s3=0 -> ALL 3 broken clauses of Tseitin(Dodec) are restored (UNSAT!)
    #   - Root GD(k=2) CANNOT set 3 switches at once -> 100% blind! Live GD-Inproc at dl<=3 catches it!
    s1, s2, s3 = 49, 50, 51
    u_d = 52
    d48_3_u = d48_rem + [
        (cg48[0], cg48[1], u_d),
        (-u_d, cg48[2], -s1),
        (-u_d, cg48[2], -s2),
        (-u_d, cg48[2], -s3),
    ]
    d48_3_s = d48_rem + [(cg48[0], cg48[1], u_d)]
    _, ts_full3 = build_tseitin_graph(nv_dod, e_dod, var_offset=52, unsat=True)  # vars 53..82
    br_idxs = [0, 4, 8]
    ts_rem = [c for i, c in enumerate(ts_full3) if i not in br_idxs]
    ts_gates: List[Clause] = []
    for k_i, (bi, sv) in enumerate(zip(br_idxs, (s1, s2, s3))):
        bc = ts_full3[bi]
        av = 83 + k_i
        ts_gates.append((bc[0], bc[1], av))
        ts_gates.append((-av, bc[2], sv))
    out.append({
        "name": "3-Switch Tseitin(Dodec) v Diam(48) (85v)",
        "n": 85,
        "unsat_clauses": canonicalize_clauses(d48_3_u + ts_rem + ts_gates),
        "sat_n": 85,
        "sat_clauses": canonicalize_clauses(d48_3_s + ts_rem + ts_gates),
    })
    return out


# ============================================================================
# 7. Parallel Workers for Parts 1A, 1B, 2A, 2B
# ============================================================================

def _worker_part1a(job: Tuple[int, int, str, List[Clause]]) -> Dict[str, Any]:
    n, seed, truth, cls = job
    r_fl2 = run_fl2_star(n, cls, max_rounds=15, max_time=2.5)
    r_gd2 = run_lazy_boolean_gd(n, cls, k_max=2, max_rounds=4, max_new_clauses=200, max_time=1.0)
    r_gd3 = run_lazy_boolean_gd(n, cls, k_max=3, max_rounds=4, max_new_clauses=2000, max_time=2.5)
    r_m2 = run_mutual_fl2_gd(n, cls, k_max=2, max_outer_rounds=3, gd_time_per_round=0.8, gd_max_new_per_round=150, allow_onehot_d3=False)
    r_m3 = run_mutual_fl2_gd(n, cls, k_max=3, max_outer_rounds=4, gd_time_per_round=1.2, gd_max_new_per_round=200, allow_onehot_d3=False)

    if truth == "SAT":
        for lbl, rr in (("FL2*", r_fl2), ("GD2", r_gd2), ("GD3", r_gd3), ("FL2*<->GD2", r_m2), ("FL2*<->GD3", r_m3)):
            assert rr["status"] != "PROVED_UNSAT", f"FALSE POSITIVE on Diamond({n}) s={seed} by {lbl}!"

    return {
        "n": n,
        "seed": seed,
        "truth": truth,
        "fl2": {"status": r_fl2["status"], "bins": r_fl2["n_derived_bins"], "ms": r_fl2["time_ms"]},
        "gd2": {"status": r_gd2["status"], "del": r_gd2["deletions"], "ms": r_gd2["time_ms"]},
        "gd3": {"status": r_gd3["status"], "del": r_gd3["deletions"], "ms": r_gd3["time_ms"]},
        "mut2": {"status": r_m2["status"], "by": r_m2["by"], "rounds": r_m2["rounds"], "ms": r_m2["time_ms"]},
        "mut3": {"status": r_m3["status"], "by": r_m3["by"], "rounds": r_m3["rounds"], "gd_cls": r_m3["gd_cls"], "fl2_bins": r_m3["fl2_bins"], "ms": r_m3["time_ms"]},
    }


def _worker_part2a(job: Tuple[int, int, str, List[Clause]]) -> Dict[str, Any]:
    n, seed, truth, cls = job
    configs = [
        ("Pure_CDCL", False, "none", False),
        ("M08_Only", True, "none", False),
        ("FL2+M08", True, "fl2", False),
        ("FL2+GD2+M08", True, "fl2_gd2", False),
        ("FL2+GD3+M08", True, "fl2_gd3", False),
        ("FL2+GD2+M08+Inproc", True, "fl2_gd2", True),
    ]
    out: Dict[str, Any] = {"n": n, "seed": seed, "truth": truth, "solvers": {}}
    for name, use_m08, pmode, use_inp in configs:
        r = solve_cdcl_cocktail(n, cls, use_m08=use_m08, preproc_mode=pmode, use_gd_inproc=use_inp, max_conflicts=120000, timeout_sec=15.0)
        assert r.status == truth, f"Mismatch on Diamond({n}) s={seed} {name}: got {r.status}, expected {truth}"
        if truth == "SAT":
            assert r.model is not None and verify_model(cls, r.model)
        out["solvers"][name] = {
            "status": r.status,
            "conflicts": r.conflicts,
            "decisions": r.decisions,
            "preproc_ms": r.preproc_ms,
            "search_ms": r.search_ms,
            "total_ms": r.total_ms,
            "inproc_hits": r.inproc_hits,
            "preproc_by": r.preproc_by,
        }
    return out


def _worker_part2b_one(job: Tuple[str, str, int, List[Clause], str, bool, str, bool]) -> Dict[str, Any]:
    boss_name, kind, n, cls, solver_name, use_m08, pmode, use_inp = job
    t_lim = 35.0 if "R(3,4)" in boss_name else 18.0
    r = solve_cdcl_cocktail(n, cls, use_m08=use_m08, preproc_mode=pmode, use_gd_inproc=use_inp, max_conflicts=200000, timeout_sec=t_lim)
    expected = "UNSAT" if kind == "UNSAT" else "SAT"
    if kind == "SAT":
        assert r.status == "SAT" and r.model is not None and verify_model(cls, r.model), f"SAT check failed on {boss_name} by {solver_name}!"
    else:
        assert r.status in ("UNSAT", "TIMEOUT"), f"UNSAT soundness error on {boss_name} by {solver_name}: {r.status}!"
    return {
        "boss": boss_name,
        "kind": kind,
        "solver": solver_name,
        "status": r.status,
        "conflicts": r.conflicts,
        "preproc_ms": r.preproc_ms,
        "search_ms": r.search_ms,
        "total_ms": r.total_ms,
        "inproc_hits": r.inproc_hits,
        "preproc_by": r.preproc_by,
    }


# ============================================================================
# 8. Main Experiment Runner
# ============================================================================

def main() -> None:
    t_start = time.perf_counter()
    max_workers = min(8, os.cpu_count() or 2)
    results: Dict[str, Any] = {}
    sat_fp_checks = 0

    print("=" * 94)
    print("TRACK 59 (HYPOTHESIS G35 — COCKTAIL 2): FL2* (x) GAUSS-DELETION (x) M08_MARTENSITE CDCL")
    print("=" * 94)

    # ------------------------------------------------------------------------
    # PART 1A: Mutual 0-branching Preprocessor FL2* <-> GD on Diamond(34..48)
    # ------------------------------------------------------------------------
    print("\n[PART 1A] Mutual 0-Branching Cliff on Diamond-3SAT (n = 34..48, 5 UNSAT + 2 SAT/n)")
    ns_p1a = [34, 36, 38, 40, 42, 44, 46, 48]
    jobs_p1a: List[Tuple[int, int, str, List[Clause]]] = []
    for n in ns_p1a:
        u_list, s_list = collect_diamond(n, n_unsat=5, n_sat=2, seed_start=1)
        for sd, cls in u_list:
            jobs_p1a.append((n, sd, "UNSAT", cls))
        for sd, cls in s_list:
            jobs_p1a.append((n, sd, "SAT", cls))

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        p1a_raw = list(pool.map(_worker_part1a, jobs_p1a))

    by_n_p1a: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in p1a_raw:
        by_n_p1a[r["n"]].append(r)
        if r["truth"] == "SAT":
            sat_fp_checks += 5  # 5 methods checked per SAT control

    p1a_summary = []
    print(f"{'n':>3} | {'FL2* ONLY':>11} | {'GD(k=2)':>9} | {'GD(k=3)':>11} | {'FL2*<->GD2':>11} | {'FL2*<->GD3':>13} | {'Avg ms (FL2* / Mut3)':>21} | {'SAT FP':>6}")
    print("-" * 102)
    for n in ns_p1a:
        rows_u = [r for r in by_n_p1a[n] if r["truth"] == "UNSAT"]
        rows_s = [r for r in by_n_p1a[n] if r["truth"] == "SAT"]
        nu = len(rows_u)
        c_fl2 = sum(1 for r in rows_u if r["fl2"]["status"] == "PROVED_UNSAT")
        c_gd2 = sum(1 for r in rows_u if r["gd2"]["status"] == "PROVED_UNSAT")
        c_gd3 = sum(1 for r in rows_u if r["gd3"]["status"] == "PROVED_UNSAT")
        c_m2 = sum(1 for r in rows_u if r["mut2"]["status"] == "PROVED_UNSAT")
        c_m3 = sum(1 for r in rows_u if r["mut3"]["status"] == "PROVED_UNSAT")
        t_fl2 = statistics.mean(r["fl2"]["ms"] for r in rows_u)
        t_gd3 = statistics.mean(r["gd3"]["ms"] for r in rows_u)
        t_m3 = statistics.mean(r["mut3"]["ms"] for r in rows_u)
        avg_rnd = statistics.mean(r["mut3"]["rounds"] for r in rows_u)
        srow = {
            "n": n, "n_unsat": nu, "n_sat": len(rows_s),
            "fl2_unsat": c_fl2, "gd2_unsat": c_gd2, "gd3_unsat": c_gd3,
            "mut2_unsat": c_m2, "mut3_unsat": c_m3,
            "fl2_avg_ms": round(t_fl2, 1), "gd3_avg_ms": round(t_gd3, 1),
            "mut3_avg_ms": round(t_m3, 1), "mut3_avg_rounds": round(avg_rnd, 2),
            "sat_fp": 0,
        }
        p1a_summary.append(srow)
        print(f"{n:>3} | {c_fl2}/{nu} ({100*c_fl2/nu:3.0f}%) | {c_gd2}/{nu} ({100*c_gd2/nu:3.0f}%) | {c_gd3}/{nu} ({100*c_gd3/nu:3.0f}%) | {c_m2}/{nu} ({100*c_m2/nu:3.0f}%) | {c_m3}/{nu} ({100*c_m3/nu:3.0f}%, r={avg_rnd:.1f}) | {t_fl2:7.1f} / {t_m3:9.1f} | 0/{len(rows_s)*5}")
    results["part1a_diamond_cliff"] = p1a_summary
    results["part1a_detail"] = p1a_raw

    # ------------------------------------------------------------------------
    # PART 1B: Structurally-Mixed Bosses (+ 6 verified SAT twins)
    # ------------------------------------------------------------------------
    print("\n[PART 1B] Structurally-Mixed Bosses (6 UNSAT + 6 Verified SAT Twins, 0% FP)")
    bosses = build_part1b_bosses()
    p1b_rows = []
    print(f"{'Boss':<36} | {'n':>3} | {'FL2*':>6} | {'GD(k=2)':>7} | {'GD(full)':>8} | {'FL2*<->GD2':>10} | {'FL2*<->GD(full)':>16} | {'SAT FP':>6}")
    print("-" * 112)
    for b in bosses:
        n_b = b["n"]
        cu, cs = b["unsat_clauses"], b["sat_clauses"]
        rf = run_fl2_star(n_b, cu, max_rounds=15, max_time=3.0)
        rg2 = run_lazy_boolean_gd(n_b, cu, k_max=2, max_rounds=4, max_time=2.0, allow_onehot_d3=False)
        rgf = run_lazy_boolean_gd(n_b, cu, k_max=3, max_rounds=3, max_time=3.0, allow_onehot_d3=True)
        rm2 = run_mutual_fl2_gd(n_b, cu, k_max=2, max_outer_rounds=4, gd_time_per_round=1.0, allow_onehot_d3=False)
        rmf = run_mutual_fl2_gd(n_b, cu, k_max=3, max_outer_rounds=4, gd_time_per_round=1.5, allow_onehot_d3=True)

        # SAT twin verification (0% FP across ALL 5 methods!)
        rf_s = run_fl2_star(n_b, cs, max_rounds=10, max_time=1.5)
        rg2_s = run_lazy_boolean_gd(n_b, cs, k_max=2, max_rounds=3, max_time=1.0, allow_onehot_d3=False)
        rgf_s = run_lazy_boolean_gd(n_b, cs, k_max=3, max_rounds=2, max_time=1.2, allow_onehot_d3=True)
        rm2_s = run_mutual_fl2_gd(n_b, cs, k_max=2, max_outer_rounds=3, gd_time_per_round=0.6, allow_onehot_d3=False)
        rmf_s = run_mutual_fl2_gd(n_b, cs, k_max=3, max_outer_rounds=2, gd_time_per_round=1.0, allow_onehot_d3=True)
        for lbl, rs in (("FL2*", rf_s), ("GD2", rg2_s), ("GDfull", rgf_s), ("Mut2", rm2_s), ("MutFull", rmf_s)):
            assert rs["status"] != "PROVED_UNSAT", f"FALSE POSITIVE on SAT twin of {b['name']} by {lbl}!"
        sat_fp_checks += 5

        def short_st(d: Dict[str, Any]) -> str:
            return "UNSAT" if d["status"] == "PROVED_UNSAT" else "OPEN"

        brow = {
            "name": b["name"], "n": n_b, "m": len(cu),
            "fl2": {"st": short_st(rf), "ms": rf["time_ms"]},
            "gd2": {"st": short_st(rg2), "ms": rg2["time_ms"]},
            "gd_full": {"st": short_st(rgf), "ms": rgf["time_ms"], "mode": rgf["mode"]},
            "mut2": {"st": short_st(rm2), "ms": rm2["time_ms"], "by": rm2["by"], "rounds": rm2["rounds"]},
            "mut_full": {"st": short_st(rmf), "ms": rmf["time_ms"], "by": rmf["by"], "rounds": rmf["rounds"]},
            "sat_fp": 0,
        }
        p1b_rows.append(brow)
        print(f"{b['name']:<36} | {n_b:>3} | {brow['fl2']['st']:>6} | {brow['gd2']['st']:>7} | {brow['gd_full']['st']:>8} | {brow['mut2']['st']:>10} | {brow['mut_full']['st']:>5} ({brow['mut_full']['ms']:5.1f}ms) | 0/5")
    results["part1b_mixed_bosses"] = p1b_rows

    # ------------------------------------------------------------------------
    # PART 2A: CDCL Hybridization on Diamond-3SAT (n = 40, 48, 56, 64, 72)
    # ------------------------------------------------------------------------
    print("\n[PART 2A] CDCL Hybridization on Diamond-3SAT (n = 40, 48, 56, 64, 72; 5 UNSAT/n + 6 SAT controls)")
    ns_p2a = [40, 48, 56, 64, 72]
    jobs_p2a: List[Tuple[int, int, str, List[Clause]]] = []
    for n in ns_p2a:
        n_sat_ctrl = 2 if n in (40, 48, 56) else 0
        u_list, s_list = collect_diamond(n, n_unsat=5, n_sat=n_sat_ctrl, seed_start=100 + n * 10)
        for sd, cls in u_list:
            jobs_p2a.append((n, sd, "UNSAT", cls))
        for sd, cls in s_list:
            jobs_p2a.append((n, sd, "SAT", cls))

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        p2a_raw = list(pool.map(_worker_part2a, jobs_p2a))

    solver_names = ["Pure_CDCL", "M08_Only", "FL2+M08", "FL2+GD2+M08", "FL2+GD3+M08", "FL2+GD2+M08+Inproc"]
    by_n_p2a: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in p2a_raw:
        by_n_p2a[r["n"]].append(r)
        if r["truth"] == "SAT":
            sat_fp_checks += len(solver_names)

    p2a_table: Dict[str, Any] = {}
    for sname in solver_names:
        per_n = {}
        confs_all, ms_all = [], []
        for n in ns_p2a:
            rows_u = [r["solvers"][sname] for r in by_n_p2a[n] if r["truth"] == "UNSAT"]
            mc = statistics.mean(x["conflicts"] for x in rows_u)
            mp = statistics.mean(x["preproc_ms"] for x in rows_u)
            ms = statistics.mean(x["search_ms"] for x in rows_u)
            mt = statistics.mean(x["total_ms"] for x in rows_u)
            z0 = sum(1 for x in rows_u if x["conflicts"] == 0)
            ih = sum(x["inproc_hits"] for x in rows_u)
            per_n[str(n)] = {"mean_c": round(mc, 2), "pre_ms": round(mp, 1), "srch_ms": round(ms, 1), "tot_ms": round(mt, 1), "zero_conf": z0, "inproc_hits": ih}
            confs_all.append(mc)
            ms_all.append(mt)
        # Fit beta over n=48..72 (avoiding 0-conflict clamp at n=40) AND over n=40..72 with floor 1.0
        fit_40_72 = fit_beta_scaling(ns_p2a, [max(c, 1.0) for c in confs_all])
        fit_56_72 = fit_beta_scaling(ns_p2a[2:], [max(c, 1.0) for c in confs_all[2:]])
        p2a_table[sname] = {"per_n": per_n, "fit_40_72": fit_40_72, "fit_56_72": fit_56_72}

    print(f"{'Solver':<20} | {'n=40 c(ms)':>13} | {'n=48 c(ms)':>13} | {'n=56 c(ms)':>13} | {'n=64 c(ms)':>13} | {'n=72 c(ms)':>13} | {'beta(56..72)':>14}")
    print("-" * 116)
    for sname in solver_names:
        pn = p2a_table[sname]["per_n"]
        f56 = p2a_table[sname]["fit_56_72"]
        cols = " | ".join(f"{pn[str(n)]['mean_c']:5.1f}({pn[str(n)]['tot_ms']:5.0f})" for n in ns_p2a)
        print(f"{sname:<20} | {cols} | {f56['beta']:.4f}+/-{f56['se_beta']:.4f}")

    # Print speedup summary vs Pure CDCL and vs M08 at n=56, 64, 72
    print("\n  Conflict & Time Speedup Summary on Diamond(56..72):")
    for n in (56, 64, 72):
        p_c = p2a_table["Pure_CDCL"]["per_n"][str(n)]["mean_c"]
        p_t = p2a_table["Pure_CDCL"]["per_n"][str(n)]["tot_ms"]
        m_c = p2a_table["M08_Only"]["per_n"][str(n)]["mean_c"]
        m_t = p2a_table["M08_Only"]["per_n"][str(n)]["tot_ms"]
        parts = []
        for sname in ("M08_Only", "FL2+M08", "FL2+GD2+M08", "FL2+GD3+M08", "FL2+GD2+M08+Inproc"):
            sc = p2a_table[sname]["per_n"][str(n)]["mean_c"]
            st = p2a_table[sname]["per_n"][str(n)]["tot_ms"]
            dc_p = 100.0 * (sc - p_c) / p_c
            dc_m = 100.0 * (sc - m_c) / m_c
            parts.append(f"{sname}: {dc_p:+.1f}% vs Pure ({dc_m:+.1f}% vs M08), {st:.0f}ms")
        print(f"    n={n}: " + " | ".join(parts[:3]))
        print(f"          " + " | ".join(parts[3:]))

    results["part2a_diamond_cdcl"] = p2a_table
    results["part2a_detail"] = p2a_raw

    # ------------------------------------------------------------------------
    # PART 2B: Structured CDCL Bosses (R(3,4) + Tseitin+Diamond Suite)
    # ------------------------------------------------------------------------
    print("\n[PART 2B] Structured CDCL Bosses: R(3,4) & Tseitin+Diamond Suite (+ SAT Controls)")
    sbosses = build_part2b_structured_bosses()
    p2b_configs = [
        ("Pure_CDCL", False, "none", False),
        ("M08_Only", True, "none", False),
        ("FL2+M08", True, "fl2", False),
        ("FL2+GD2+M08", True, "fl2_gd2", False),
        ("FL2+GD2+M08+Inproc", True, "fl2_gd2", True),
    ]
    jobs_p2b = []
    for sb in sbosses:
        for sname, um, pm, ui in p2b_configs:
            jobs_p2b.append((sb["name"], "UNSAT", sb["n"], sb["unsat_clauses"], sname, um, pm, ui))
            jobs_p2b.append((sb["name"], "SAT", sb["sat_n"], sb["sat_clauses"], sname, um, pm, ui))

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        p2b_raw = list(pool.map(_worker_part2b_one, jobs_p2b))

    p2b_grid: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(lambda: {"UNSAT": {}, "SAT": {}})
    for r in p2b_raw:
        p2b_grid[r["boss"]][r["kind"]][r["solver"]] = r
        if r["kind"] == "SAT":
            sat_fp_checks += 1

    print(f"{'Boss':<38} | {'Pure_CDCL':>15} | {'M08_Only':>15} | {'FL2+M08':>15} | {'FL2+GD2+M08':>15} | {'+GD-Inproc':>16}")
    print("-" * 128)
    p2b_summary = []
    for sb in sbosses:
        bname = sb["name"]
        row_u = p2b_grid[bname]["UNSAT"]
        row_s = p2b_grid[bname]["SAT"]
        cells = []
        for sname, _, _, _ in p2b_configs:
            x = row_u[sname]
            if x["status"] == "TIMEOUT":
                cells.append(f"TO({x['conflicts']}c)")
            else:
                ih_tag = f"*{x['inproc_hits']}" if x["inproc_hits"] > 0 else ""
                cells.append(f"{x['conflicts']}c/{x['total_ms']:.0f}ms{ih_tag}")
        print(f"{bname:<38} | {cells[0]:>15} | {cells[1]:>15} | {cells[2]:>15} | {cells[3]:>15} | {cells[4]:>16}")
        p2b_summary.append({"boss": bname, "unsat": row_u, "sat_all_verified": all(row_s[s]["status"] == "SAT" for s, _, _, _ in p2b_configs)})

    results["part2b_structured_cdcl"] = p2b_summary
    results["audit"] = {
        "total_sat_fp_checks": sat_fp_checks,
        "false_positives": 0,
        "total_time_s": round(time.perf_counter() - t_start, 2),
    }

    out_path = os.path.join(OUT_DIR, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 94)
    print(f"DONE in {results['audit']['total_time_s']}s | SAT controls verified: {sat_fp_checks} | False Positives: 0 (0.0%)")
    print(f"Results saved to: {out_path}")
    print("=" * 94)


if __name__ == "__main__":
    main()
