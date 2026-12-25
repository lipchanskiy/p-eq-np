#!/usr/bin/env python3
"""
Hypothesis G5 Experiment: Dynamic Conflict-Driven Synthesis of Extension Variables
(Conflict-Driven Extended Resolution / Dynamic EF-IPS) over the CDCL Learned Clause Database.

Compares 4 solvers sharing the EXACT same fast 2-Watched-Literals (2WL) 1-UIP CDCL core
and identical periodic restart checkpoints (100% fair apples-to-apples control):
  1. CDCL               : Baseline 2WL CDCL (1-UIP, LBD, VSIDS, phase saving, periodic restarts)
  2. CDCL+Learned-BVA   : Variant (a) — BVA+Gate biclique/gate folding strictly on learned clauses
  3. CDCL+ER-Pair       : Variant (b) — Audemard-Katsirelos-Simon (2010) strict 1-diff ER
                          (immediate online consecutive 1-diff + periodic DB-wide 1-diff)
  4. CDCL+Conflict-Alg  : Variant (c) — Hidden linear (F_2 XOR) + quadratic/ANF extraction
                          strictly from the learned clause database

Benchmarks:
  - Family 1: Random 3-SAT (m/n = 4.26, UNSAT, n = 20, 35, 50, 65, 80, 95, 110; 5 UNSAT seeds per n)
  - Family 2: Mycielski graphs M_4 (Grotzsch, 11v, 3-COL) & M_5 (23v, 3-COL and 4-COL UNSAT)
  - Family 3: Raw Pigeonhole Principle PHP_n (n = 4, 5, 6, 7) + Cook (1976) ER oracle control
  - Family 4: Tseitin T(V, f) on 3-regular expander WITHOUT F_2 on original clauses (V = 12, 16, 20, 24, 28, 32)

Pure Python 3 standard library only. Deterministic seeds.
100% equisatisfiability self-checks on BOTH SAT and UNSAT instances (with active z > 0 synthesis).
"""

from __future__ import annotations

import importlib.util
import itertools
import math
import os
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

# ============================================================================
# 0. LOAD PRIOR MODULES FOR EXACT BENCHMARK REPRODUCIBILITY
# ============================================================================

def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
p4 = _load_module("path4_exp", os.path.join(BASE_DIR, "02_logic_and_synthesis", "path4_resolutions_linalg", "experiment.py"))
fa = _load_module("frontierA_exp", os.path.join(BASE_DIR, "02_logic_and_synthesis", "frontierA_ips_extension", "experiment.py"))

Clause = Tuple[int, ...]


# ============================================================================
# 1. BENCHMARK GENERATORS (4 FAMILIES + COOK ER ORACLE + SOUNDNESS SUITE)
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


def mycielski_step(n_verts: int, edges: Sequence[Tuple[int, int]]) -> Tuple[int, List[Tuple[int, int]]]:
    """Mycielskian mu(G): 2n+1 vertices, 3|E|+n edges, chi(mu(G)) = chi(G) + 1."""
    new_edges: Set[Tuple[int, int]] = set()
    for u, v in edges:
        a, b = (u, v) if u < v else (v, u)
        new_edges.add((a, b))
        new_edges.add((min(v, n_verts + u), max(v, n_verts + u)))
        new_edges.add((min(u, n_verts + v), max(u, n_verts + v)))
    apex = 2 * n_verts
    for i in range(n_verts):
        new_edges.add((n_verts + i, apex))
    return 2 * n_verts + 1, sorted(new_edges)


def generate_mycielski(order: int) -> Tuple[int, List[Tuple[int, int]]]:
    """M_2=K_2 (2v), M_3=C_5 (5v), M_4=Grotzsch (11v,20e,chi=4), M_5 (23v,71e,chi=5)."""
    assert order >= 2
    n, edges = 2, [(0, 1)]
    for _ in range(order - 2):
        n, edges = mycielski_step(n, edges)
    return n, edges


def generate_graph_kcol_cnf(
    n_verts: int,
    edges: Sequence[Tuple[int, int]],
    k_colors: int,
    with_amo: bool = False,
    break_edge0_sym: bool = False,
) -> Tuple[int, List[Clause]]:
    """Standard k-coloring CNF: var(v, c) = k*v + c + 1."""
    def vid(v: int, c: int) -> int:
        return k_colors * v + c + 1

    clauses: List[Clause] = []
    for v in range(n_verts):
        clauses.append(tuple(vid(v, c) for c in range(k_colors)))
        if with_amo:
            for c1 in range(k_colors):
                for c2 in range(c1 + 1, k_colors):
                    clauses.append((-vid(v, c1), -vid(v, c2)))
    for u, v in edges:
        for c in range(k_colors):
            clauses.append((-vid(u, c), -vid(v, c)))
    if break_edge0_sym and edges:
        u0, v0 = edges[0]
        clauses.append((vid(u0, 0),))
        for c in range(1, k_colors):
            clauses.append((-vid(u0, c),))
        clauses.append((vid(v0, 1),))
        for c in range(k_colors):
            if c != 1:
                clauses.append((-vid(v0, c),))
    return k_colors * n_verts, canonicalize_clauses(clauses)


def verify_cook_er_layer_by_layer(n_holes: int) -> Tuple[int, int, int]:
    """
    Independently verify Cook (1976)'s O(n^3) Extended Resolution proof of PHP_n
    layer-by-layer using our 2WL CDCL engine:
      For k = n, ..., 2: verify every clause C of PHP_{k-1} is a logical consequence
      of PHP_k + Def(e^{(k-1)}) by refuting (PHP_k + Def(e^{(k-1)}) + neg(C)).
      Finally refute PHP_1.
    Returns (num_cook_ext_vars, total_lemmas_verified, total_cdcl_conflicts).
    """
    _, base_php = p4.generate_php(n_holes)
    cur_layer_clauses = list(base_php)
    cur_var = (n_holes + 1) * n_holes
    layer: List[List[int]] = [
        [p * n_holes + h + 1 for h in range(n_holes)]
        for p in range(n_holes + 1)
    ]
    total_ext = 0
    total_lemmas = 0
    total_conflicts = 0

    for k in range(n_holes, 1, -1):
        nxt: List[List[int]] = [[0] * (k - 1) for _ in range(k)]
        def_clauses: List[Clause] = []
        for i in range(k):
            for j in range(k - 1):
                cur_var += 1
                total_ext += 1
                e = cur_var
                nxt[i][j] = e
                a, b, c = layer[i][j], layer[i][k - 1], layer[k][j]
                def_clauses.extend([
                    (-a, e),
                    (-b, -c, e),
                    (-e, a, b),
                    (-e, a, c),
                ])

        next_layer_clauses: List[Clause] = []
        for i in range(k):
            next_layer_clauses.append(tuple(nxt[i][j] for j in range(k - 1)))
        for j in range(k - 1):
            for i1 in range(k):
                for i2 in range(i1 + 1, k):
                    next_layer_clauses.append((-nxt[i1][j], -nxt[i2][j]))

        premises = cur_layer_clauses + def_clauses
        for lemma in next_layer_clauses:
            assumptions = [(-lit,) for lit in lemma]
            r = solve_dynamic(cur_var, premises + assumptions, mode="cdcl", synth_interval=500, max_conflicts=500, timeout_sec=2.0)
            assert r.status == "UNSAT", f"Cook lemma verification failed at k={k}!"
            total_lemmas += 1
            total_conflicts += r.conflicts

        cur_layer_clauses = next_layer_clauses
        layer = nxt

    # Final PHP_1 refutation
    r_fin = solve_dynamic(cur_var, cur_layer_clauses, mode="cdcl", synth_interval=500, max_conflicts=500, timeout_sec=2.0)
    assert r_fin.status == "UNSAT"
    total_conflicts += r_fin.conflicts
    return total_ext, total_lemmas, total_conflicts


def generate_php_with_cook_er(n_holes: int) -> Tuple[int, List[Clause], int]:
    """
    PHP_n augmented ONLY with Cook (1976)'s conservative extension definitions Def(e):
      e^(k-1)_{i,j} <-> e^(k)_{i,j} OR (e^(k)_{i,k-1} AND e^(k)_{k,j})
    (NO inductive lemmas pre-supplied — tests whether unguided CDCL can exploit Cook's z!).
    """
    nv, clauses = p4.generate_php(n_holes)
    clauses = list(clauses)
    cur_var = nv
    ext_added = 0
    layer: List[List[int]] = [
        [p * n_holes + h + 1 for h in range(n_holes)]
        for p in range(n_holes + 1)
    ]
    for k in range(n_holes, 1, -1):
        nxt: List[List[int]] = [[0] * (k - 1) for _ in range(k)]
        for i in range(k):
            for j in range(k - 1):
                cur_var += 1
                ext_added += 1
                e = cur_var
                nxt[i][j] = e
                a, b, c = layer[i][j], layer[i][k - 1], layer[k][j]
                clauses.extend([(-a, e), (-b, -c, e), (-e, a, b), (-e, a, c)])
        layer = nxt
    return cur_var, canonicalize_clauses(clauses), ext_added


def verify_model(clauses: Sequence[Clause], model: Dict[int, int]) -> bool:
    for c in clauses:
        ok = False
        for lit in c:
            v = abs(lit)
            val = model.get(v, 0)
            if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                ok = True
                break
        if not ok:
            return False
    return True


def poly_to_cnf_def(z_var: int, g_poly: FrozenSet[int]) -> List[Clause]:
    """Exact bidirectional CNF encoding of z_var <-> g_poly(X) over F_2 for |supp(g)| <= 4."""
    supp_mask = 0
    for m in g_poly:
        supp_mask |= m
    vars_x: List[int] = []
    tmp = supp_mask
    while tmp:
        lsb = tmp & -tmp
        vars_x.append(lsb.bit_length())
        tmp ^= lsb
    k = len(vars_x)
    assert 1 <= k <= 4
    clauses: List[Clause] = []
    for bits in itertools.product((0, 1), repeat=k):
        amask = 0
        for v, b in zip(vars_x, bits):
            if b:
                amask |= (1 << (v - 1))
        val = 0
        for m in g_poly:
            if (m & amask) == m:
                val ^= 1
        lits = [(-v if b == 1 else v) for v, b in zip(vars_x, bits)]
        lits.append(z_var if val == 1 else -z_var)
        clauses.append(tuple(sorted(lits, key=lambda x: (abs(x), x))))
    return clauses


# ============================================================================
# 2. STRUCTURAL ANALYZER FOR CLAUSE DATABASES (ORIG vs LEARNED)
# ============================================================================

@dataclass
class DBStructureMetrics:
    n_clauses: int = 0
    avg_len: float = 0.0
    avg_res_deg: float = 0.0
    num_1diff_pairs: int = 0
    profitable_bicliques: int = 0
    max_biclique_p: int = 0
    max_biclique_q: int = 0
    max_biclique_gain: int = 0
    num_xors_extracted: int = 0


def analyze_clause_db_structure(clauses: Sequence[Clause], max_clauses: int = 500) -> DBStructureMetrics:
    """Measure structural density, 1-diff ER pairs, bicliques K_{p,q}, and XORs in a clause DB."""
    if not clauses:
        return DBStructureMetrics()
    uniq = canonicalize_clauses(clauses)
    if len(uniq) > max_clauses:
        uniq.sort(key=len)
        uniq = uniq[:max_clauses]

    m = len(uniq)
    n_lits = sum(len(c) for c in uniq)
    lit_to_res: Dict[int, Set[Clause]] = defaultdict(set)
    res_to_lits: Dict[Clause, Set[int]] = defaultdict(set)
    for cl in uniq:
        if len(cl) > 16:
            continue
        for idx, lit in enumerate(cl):
            res = cl[:idx] + cl[idx + 1:]
            lit_to_res[lit].add(res)
            res_to_lits[res].add(lit)

    n_res = len(res_to_lits)
    avg_res_deg = (sum(len(ls) for ls in res_to_lits.values()) / n_res) if n_res else 0.0

    num_1diff = 0
    pair_ctx_count: Dict[Tuple[int, int], int] = defaultdict(int)
    for res, lset in res_to_lits.items():
        if len(lset) < 2:
            continue
        ls = sorted(lset)
        for i in range(len(ls)):
            for j in range(i + 1, len(ls)):
                if ls[i] == -ls[j]:
                    continue
                num_1diff += 1
                pair_ctx_count[(ls[i], ls[j])] += 1

    prof_pairs = sum(1 for q in pair_ctx_count.values() if q >= 3)
    best_lits, best_res, best_gain = fa.find_best_biclique(lit_to_res, res_to_lits, allow_zero_gain=True)
    xors = p4.extract_xors_from_clauses(uniq, None, max_arity=4)

    return DBStructureMetrics(
        n_clauses=m,
        avg_len=(n_lits / m) if m else 0.0,
        avg_res_deg=avg_res_deg,
        num_1diff_pairs=num_1diff,
        profitable_bicliques=prof_pairs,
        max_biclique_p=len(best_lits),
        max_biclique_q=len(best_res),
        max_biclique_gain=max(0, best_gain),
        num_xors_extracted=len(xors),
    )


# ============================================================================
# 3. UNIFIED 2WL CDCL + DYNAMIC CONFLICT-ER / CONFLICT-EF / CONFLICT-ALG ENGINE
# ============================================================================

@dataclass
class DynamicCDCLResult:
    mode: str
    status: str  # "SAT", "UNSAT", "TIMEOUT"
    decisions: int = 0
    conflicts: int = 0
    propagations: int = 0
    restarts: int = 0
    elapsed_ms: float = 0.0
    model: Optional[Dict[int, int]] = None

    # Extension synthesis metrics
    synth_rounds: int = 0
    z_synthesized: int = 0
    z_nested_count: int = 0            # z defined using at least one earlier extension variable
    z_max_depth: int = 0               # max nesting depth of extension variable definitions
    z_used_in_conflicts: int = 0       # distinct z appearing in conflict resolution
    z_in_learnt_clauses: int = 0       # distinct z surviving in at least one learned clause
    z_conflict_hits: int = 0           # total conflict-resolution touches on z
    z_decisions: int = 0               # VSIDS decisions made on z
    z_propagations: int = 0            # unit propagations on z
    learnt_with_z_count: int = 0
    learnt_without_z_count: int = 0
    avg_lbd_with_z: float = 0.0
    avg_lbd_without_z: float = 0.0
    rewrites_biclique: int = 0
    rewrites_comp: int = 0
    consec_1diff_triggers: int = 0

    # Conflict-Alg specific metrics
    alg_xors_found: int = 0
    alg_units_derived: int = 0
    alg_bins_derived: int = 0
    alg_refutations: int = 0
    alg_deg2_eqs: int = 0
    alg_parity_z_count: int = 0        # extension variables with linear XOR / parity semantics

    # Structural snapshots
    orig_struct: Optional[DBStructureMetrics] = None
    learned_struct: Optional[DBStructureMetrics] = None


class DynamicConflictERSolver:
    """
    Fast 2-Watched-Literals (2WL) 1-UIP CDCL solver with dynamic conflict-driven
    extension synthesis over the learned clause database.

    Modes:
      - "cdcl"        : Pure baseline CDCL (identical restart interval T)
      - "learned_bva" : Variant (a) — Learned-BVA+Gate (biclique + complementary gate folding)
      - "er_pair"     : Variant (b) — Audemard-Katsirelos-Simon (2010) strict 1-diff ER
                        (immediate online consecutive 1-diff + periodic DB-wide 1-diff)
      - "conflict_alg": Variant (c) — Hidden F_2 linear + quadratic/ANF extraction on learned DB
    """

    def __init__(
        self,
        num_vars: int,
        clauses: Sequence[Clause],
        mode: str = "cdcl",
        synth_interval: int = 50,
        max_ext: int = 120,
        max_ext_per_round: int = 3,
        max_conflicts: int = 25000,
        timeout_sec: float = 10.0,
        measure_learned_struct: bool = False,
    ):
        self.orig_num_vars = num_vars
        self.num_vars = num_vars
        self.orig_clauses = canonicalize_clauses(clauses)
        self.mode = mode
        self.synth_interval = synth_interval
        self.max_ext = max_ext
        self.max_ext_per_round = max_ext_per_round
        self.max_conflicts = max_conflicts
        self.timeout_sec = timeout_sec
        self.measure_learned_struct = measure_learned_struct

        # Clause storage
        self.clauses: List[List[int]] = []
        self.is_base: List[bool] = []
        self.is_deleted: List[bool] = []
        self.clause_lbd: List[int] = []

        # Assignment & trail state (1-indexed variables)
        self.val: List[int] = [0] * (num_vars + 1)
        self.level: List[int] = [0] * (num_vars + 1)
        self.reason: List[int] = [-1] * (num_vars + 1)
        self.saved_phase: List[int] = [-1] * (num_vars + 1)
        self.activity: List[float] = [0.0] * (num_vars + 1)
        self.var_depth: List[int] = [0] * (num_vars + 1)
        self.var_inc: float = 1.0
        self.var_decay: float = 1.0 / 0.95

        self.trail: List[int] = []
        self.trail_lim: List[int] = []
        self.qhead: int = 0
        self.watches: Dict[int, List[int]] = defaultdict(list)

        # Extension tracking
        self.ext_def_pairs: Dict[FrozenSet[int], int] = {}
        self.ext_def_polys: Dict[FrozenSet[int], int] = {}
        self.ext_touched_vars: Set[int] = set()
        self.ext_in_learnt_vars: Set[int] = set()
        self.lbd_sum_with_z: int = 0
        self.lbd_sum_without_z: int = 0

        # Online AKS consecutive 1-diff tracking
        self.prev_learnt_canon: Optional[Clause] = None
        self.prev_learnt_cid: int = -1

        self.res = DynamicCDCLResult(mode=mode, status="TIMEOUT")
        self.unsat_at_init = False

        for c in self.orig_clauses:
            if len(c) == 0:
                self.unsat_at_init = True
                break
            for lit in c:
                self.activity[abs(lit)] += 1.0
            if len(c) == 1:
                if not self._enqueue(c[0], -1):
                    self.unsat_at_init = True
                    break
            else:
                self._add_clause(list(c), is_base=True, lbd=0, attach=True)

    def _cur_level(self) -> int:
        return len(self.trail_lim)

    def _lit_val(self, lit: int) -> int:
        v = self.val[abs(lit)]
        return v if lit > 0 else -v

    def _enqueue(self, lit: int, rsn_cid: int) -> bool:
        v = abs(lit)
        s = 1 if lit > 0 else -1
        cur = self.val[v]
        if cur != 0:
            return cur == s
        self.val[v] = s
        self.level[v] = self._cur_level()
        self.reason[v] = rsn_cid
        self.trail.append(lit)
        if rsn_cid != -1:
            self.res.propagations += 1
            if v > self.orig_num_vars:
                self.res.z_propagations += 1
        return True

    def _add_clause(self, lits: List[int], is_base: bool, lbd: int, attach: bool = True) -> int:
        cid = len(self.clauses)
        self.clauses.append(lits)
        self.is_base.append(is_base)
        self.is_deleted.append(False)
        self.clause_lbd.append(lbd)
        if attach and len(lits) >= 2:
            self.watches[lits[0]].append(cid)
            self.watches[lits[1]].append(cid)
        return cid

    def _allocate_ext_var(self, parent_vars: Sequence[int], init_activity: float) -> int:
        self.num_vars += 1
        z = self.num_vars
        self.val.append(0)
        self.level.append(0)
        self.reason.append(-1)
        self.saved_phase.append(-1)
        self.activity.append(init_activity)
        depth = 1 + max((self.var_depth[v] for v in parent_vars), default=0)
        self.var_depth.append(depth)
        self.res.z_synthesized += 1
        if depth >= 2:
            self.res.z_nested_count += 1
        if depth > self.res.z_max_depth:
            self.res.z_max_depth = depth
        return z

    def _backtrack(self, target_level: int) -> None:
        if self._cur_level() <= target_level:
            return
        lim = self.trail_lim[target_level]
        del self.trail_lim[target_level:]
        while len(self.trail) > lim:
            lit = self.trail.pop()
            v = abs(lit)
            self.saved_phase[v] = self.val[v]
            self.val[v] = 0
            self.level[v] = 0
            self.reason[v] = -1
        self.qhead = len(self.trail)

    def _propagate(self) -> int:
        """2-Watched-Literals propagation. Returns conflicting cid or -1."""
        val = self.val
        watches = self.watches
        clauses = self.clauses
        is_deleted = self.is_deleted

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
                if is_deleted[cid]:
                    continue
                c = clauses[cid]
                if c[0] == false_lit:
                    c[0], c[1] = c[1], c[0]
                first = c[0]
                fv = val[abs(first)]
                if (first > 0 and fv == 1) or (first < 0 and fv == -1):
                    wlist[j] = cid
                    j += 1
                    continue

                found = False
                for k in range(2, len(c)):
                    lk = c[k]
                    lv = val[abs(lk)]
                    if not ((lk > 0 and lv == -1) or (lk < 0 and lv == 1)):
                        c[1], c[k] = lk, false_lit
                        watches[lk].append(cid)
                        found = True
                        break
                if found:
                    continue

                wlist[j] = cid
                j += 1
                if (first > 0 and fv == -1) or (first < 0 and fv == 1):
                    while i < n_w:
                        wlist[j] = wlist[i]
                        i += 1
                        j += 1
                    del wlist[j:]
                    return cid
                else:
                    self._enqueue(first, cid)
            del wlist[j:]
        return -1

    def _analyze_conflict(self, confl_cid: int) -> Tuple[List[int], int, int]:
        """Standard 1-UIP conflict analysis returning (learnt_lits, bt_level, lbd)."""
        dl = self._cur_level()
        learnt: List[int] = [0]
        seen: Set[int] = set()
        path_c = 0
        p_lit = 0
        cid = confl_cid
        idx = len(self.trail) - 1

        ext_hit_this_confl: Set[int] = set()
        orig_nv = self.orig_num_vars
        level = self.level
        activity = self.activity
        var_inc = self.var_inc

        while True:
            c = self.clauses[cid]
            p_var = abs(p_lit)
            for lit in c:
                v = abs(lit)
                if p_var != 0 and v == p_var:
                    continue
                if v > orig_nv:
                    ext_hit_this_confl.add(v)
                lv = level[v]
                if v not in seen and lv > 0:
                    seen.add(v)
                    activity[v] += var_inc
                    if lv == dl:
                        path_c += 1
                    else:
                        learnt.append(lit)

            if path_c == 0:
                learnt.pop(0)
                if not learnt:
                    return [], -1, 0
                bt = max(level[abs(l)] for l in learnt)
                lbd = len({level[abs(l)] for l in learnt})
                return learnt, bt, lbd

            while abs(self.trail[idx]) not in seen:
                idx -= 1
            p_lit = self.trail[idx]
            idx -= 1
            v_p = abs(p_lit)
            seen.remove(v_p)
            path_c -= 1
            if v_p > orig_nv:
                ext_hit_this_confl.add(v_p)
            if path_c == 0:
                learnt[0] = -p_lit
                break
            cid = self.reason[v_p]
            if cid == -1:
                learnt[0] = -p_lit
                break

        if ext_hit_this_confl:
            self.ext_touched_vars.update(ext_hit_this_confl)
            self.res.z_conflict_hits += len(ext_hit_this_confl)

        self.var_inc *= self.var_decay
        if self.var_inc > 1e100:
            for v in range(1, self.num_vars + 1):
                activity[v] *= 1e-100
            self.var_inc *= 1e-100

        lbd = len({level[abs(l)] for l in learnt})
        if len(learnt) == 1:
            bt_level = 0
        else:
            max_i = 1
            max_lv = level[abs(learnt[1])]
            for k in range(2, len(learnt)):
                lv = level[abs(learnt[k])]
                if lv > max_lv:
                    max_lv = lv
                    max_i = k
            if max_i != 1:
                learnt[1], learnt[max_i] = learnt[max_i], learnt[1]
            bt_level = max_lv

        has_z = False
        for lit in learnt:
            v = abs(lit)
            if v > orig_nv:
                has_z = True
                self.ext_in_learnt_vars.add(v)
        if has_z:
            self.res.learnt_with_z_count += 1
            self.lbd_sum_with_z += lbd
        else:
            self.res.learnt_without_z_count += 1
            self.lbd_sum_without_z += lbd

        return learnt, bt_level, lbd

    def _rebuild_watches_and_simplify_level0(self) -> bool:
        """At decision level 0: simplify all clauses, enqueue new units, rebuild 2WL cleanly."""
        assert self._cur_level() == 0
        self.watches.clear()
        new_units: List[int] = []

        for cid, c in enumerate(self.clauses):
            if self.is_deleted[cid]:
                continue
            sat = False
            kept: List[int] = []
            seen_lits: Set[int] = set()
            for lit in c:
                lv = self._lit_val(lit)
                if lv == 1:
                    sat = True
                    break
                if lv == -1:
                    continue
                if -lit in seen_lits:
                    sat = True
                    break
                if lit not in seen_lits:
                    seen_lits.add(lit)
                    kept.append(lit)
            if sat:
                self.is_deleted[cid] = True
                continue
            if len(kept) == 0:
                return False
            if len(kept) == 1:
                self.is_deleted[cid] = True
                new_units.append(kept[0])
                continue
            self.clauses[cid] = kept
            self.watches[kept[0]].append(cid)
            self.watches[kept[1]].append(cid)

        for u in new_units:
            if not self._enqueue(u, -1):
                return False
        if self._propagate() != -1:
            return False
        return True

    def _collect_active_learnt(self) -> Tuple[List[Tuple[int, Clause]], Dict[Clause, int]]:
        """Collect active non-deleted learned clauses simplified at level 0."""
        items: List[Tuple[int, Clause]] = []
        canon_to_cid: Dict[Clause, int] = {}
        for cid, c in enumerate(self.clauses):
            if self.is_deleted[cid] or self.is_base[cid]:
                continue
            # Simplify on-the-fly against level-0 units if any
            sat = False
            kept = []
            for lit in c:
                lv = self._lit_val(lit)
                if lv == 1:
                    sat = True
                    break
                if lv == 0:
                    kept.append(lit)
            if sat or len(kept) < 2:
                continue
            canon = tuple(sorted(set(kept), key=lambda x: (abs(x), x)))
            if canon in canon_to_cid:
                self.is_deleted[cid] = True
                continue
            canon_to_cid[canon] = cid
            items.append((cid, canon))
        return items, canon_to_cid

    def _apply_gate_extension_on_learnt(
        self,
        m_lit: List[int],
        m_cls: Set[Clause],
        learnt_items: List[Tuple[int, Clause]],
        canon_to_cid: Dict[Clause, int],
    ) -> bool:
        """
        Introduce (or reuse) bidirectional extension z <-> OR_i(-l_i) for l_i in m_lit:
          Def(z): (l_i v z) for all l_i in m_lit, AND (-l_1 v ... v -l_p v -z).
        Rewrite learned clauses:
          - Biclique {D v l_i} -> {D v -z}
          - Complementary {D' v -l_1 v ... v -l_p} -> {D' v z}
        Returns True if DB was modified.
        """
        for l in m_lit:
            if self.val[abs(l)] != 0:
                return False

        key = frozenset(m_lit)
        modified = False
        if key not in self.ext_def_pairs:
            if self.res.z_synthesized >= self.max_ext:
                return False
            pvars = [abs(l) for l in m_lit]
            init_act = sum(self.activity[v] for v in pvars) / len(pvars)
            z = self._allocate_ext_var(pvars, init_act)
            self.ext_def_pairs[key] = z
            for l in m_lit:
                self._add_clause([l, z], is_base=True, lbd=0, attach=False)
            self._add_clause([-l for l in m_lit] + [-z], is_base=True, lbd=0, attach=False)
            modified = True
        else:
            z = self.ext_def_pairs[key]
            if self.val[z] != 0:
                return False

        to_remove: Set[Clause] = set()
        for res in m_cls:
            cands = []
            ok = True
            for l in m_lit:
                cl = tuple(sorted(res + (l,), key=lambda x: (abs(x), x)))
                if cl not in canon_to_cid:
                    ok = False
                    break
                cands.append(cl)
            if not ok:
                continue
            for cl in cands:
                to_remove.add(cl)
            new_cl = tuple(sorted(res + (-z,), key=lambda x: (abs(x), x)))
            if new_cl not in canon_to_cid:
                ncid = self._add_clause(list(new_cl), is_base=False, lbd=2, attach=False)
                canon_to_cid[new_cl] = ncid
                self.res.rewrites_biclique += 1
                modified = True

        for cl in to_remove:
            cid = canon_to_cid.get(cl)
            if cid is not None and not self.is_base[cid]:
                self.is_deleted[cid] = True
                modified = True

        neg_block = set(-l for l in m_lit)
        for cid, cl in learnt_items:
            if self.is_deleted[cid]:
                continue
            if neg_block.issubset(cl):
                rem = tuple(l for l in cl if l not in neg_block)
                new_cl = tuple(sorted(rem + (z,), key=lambda x: (abs(x), x)))
                self.is_deleted[cid] = True
                if new_cl not in canon_to_cid:
                    ncid = self._add_clause(list(new_cl), is_base=False, lbd=2, attach=False)
                    canon_to_cid[new_cl] = ncid
                self.res.rewrites_comp += 1
                modified = True

        return modified

    def _try_online_aks_consec(self, new_cid: int, new_canon: Clause) -> Tuple[bool, bool]:
        """
        Immediate Audemard-Katsirelos-Simon (2010) rule on two consecutive learned clauses:
        if C_{t-1} = A v l2 and C_t = A v l1 (differ in 1 literal, l1 != -l2),
        introduce z <-> (-l1 v -l2), add (A v -z), and rewrite complementary learned clauses.
        Returns (ok_not_unsat, modified).
        """
        if (
            self.prev_learnt_canon is None
            or len(new_canon) != len(self.prev_learnt_canon)
            or not (2 <= len(new_canon) <= 16)
            or self.res.z_synthesized >= self.max_ext
        ):
            return True, False

        s1 = set(new_canon)
        s2 = set(self.prev_learnt_canon)
        d1 = s1 - s2
        if len(d1) != 1:
            return True, False
        l1 = next(iter(d1))
        l2 = next(iter(s2 - s1))
        if l1 == -l2:
            return True, False

        self.res.consec_1diff_triggers += 1
        A = tuple(sorted(s1 & s2, key=lambda x: (abs(x), x)))
        self._backtrack(0)
        if not self._rebuild_watches_and_simplify_level0():
            return False, True
        if self.val[abs(l1)] != 0 or self.val[abs(l2)] != 0:
            return True, True

        key = frozenset((l1, l2))
        if key not in self.ext_def_pairs:
            pvars = [abs(l1), abs(l2)]
            init_act = max(self.activity[pvars[0]], self.activity[pvars[1]])
            z = self._allocate_ext_var(pvars, init_act)
            self.ext_def_pairs[key] = z
            self._add_clause([l1, z], is_base=True, lbd=0, attach=False)
            self._add_clause([l2, z], is_base=True, lbd=0, attach=False)
            self._add_clause([-l1, -l2, -z], is_base=True, lbd=0, attach=False)
        else:
            z = self.ext_def_pairs[key]
            if self.val[z] != 0:
                return True, True

        # Add shortened clause (A v -z) and remove subsumed pair
        self._add_clause(list(A) + [-z], is_base=False, lbd=2, attach=False)
        self.res.rewrites_biclique += 1
        self.is_deleted[new_cid] = True
        if self.prev_learnt_cid >= 0 and not self.is_base[self.prev_learnt_cid]:
            self.is_deleted[self.prev_learnt_cid] = True

        # Rewrite complementary learned clauses containing {-l1, -l2} -> z
        nl1, nl2 = -l1, -l2
        for ccid, cc in enumerate(self.clauses):
            if self.is_deleted[ccid] or self.is_base[ccid]:
                continue
            if nl1 in cc and nl2 in cc:
                rem = [x for x in cc if x != nl1 and x != nl2]
                rem.append(z)
                self.clauses[ccid] = rem
                self.res.rewrites_comp += 1

        ok = self._rebuild_watches_and_simplify_level0()
        return ok, True

    def _synthesize_learned_bva(self) -> Tuple[bool, bool]:
        """Variant (a): BVA+Gate biclique & gate folding strictly over learned clauses."""
        any_mod = False
        for _step in range(self.max_ext_per_round):
            if self.res.z_synthesized >= self.max_ext:
                break
            learnt_items, canon_to_cid = self._collect_active_learnt()
            if len(learnt_items) < 4:
                break
            pool = [cl for _, cl in learnt_items if len(cl) <= 16]
            if len(pool) > 400:
                pool.sort(key=len)
                pool = pool[:400]
            if len(pool) < 4:
                break

            lit_to_res: Dict[int, Set[Clause]] = defaultdict(set)
            res_to_lits: Dict[Clause, Set[int]] = defaultdict(set)
            occ: Dict[int, Set[int]] = defaultdict(set)
            for ci, cl in enumerate(pool):
                for idx, lit in enumerate(cl):
                    occ[lit].add(ci)
                    res = cl[:idx] + cl[idx + 1:]
                    lit_to_res[lit].add(res)
                    res_to_lits[res].add(lit)

            active_res = {r for r, ls in res_to_lits.items() if len(ls) >= 2}
            if not active_res:
                break

            seeds = []
            for lit, rset in lit_to_res.items():
                act = len(rset & active_res)
                if act >= 2:
                    seeds.append((act, lit))
            seeds.sort(reverse=True)
            seeds = seeds[:60]

            best_cand = None
            visited: Set[FrozenSet[int]] = set()
            for _act, seed_lit in seeds:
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
                    best_l2 = None
                    best_q2 = 0
                    for lit2, q2 in counts.items():
                        if q2 >= 2 and q2 > best_q2:
                            best_q2 = q2
                            best_l2 = lit2
                    if best_l2 is None:
                        break
                    p_old = len(m_lit)
                    q_old = len(m_cls)
                    p_new = p_old + 1
                    if p_old >= 2:
                        if (p_new - 1) * best_q2 - (p_new + 1) < (p_old - 1) * q_old - (p_old + 1):
                            break
                    m_lit.append(best_l2)
                    m_lit_set.add(best_l2)
                    m_cls = m_cls & lit_to_res[best_l2]

                    key = frozenset(m_lit)
                    if key in visited or key in self.ext_def_pairs:
                        continue
                    visited.add(key)

                    p = len(m_lit)
                    q_plus = len(m_cls)
                    comp_sets = [occ.get(-l, set()) for l in m_lit]
                    q_minus = len(set.intersection(*comp_sets)) if comp_sets else 0

                    dm_net = (p - 1) * q_plus - (p + 1)
                    dl_biclique = (p - 1) * sum(len(d) + 1 for d in m_cls)
                    dl_comp = (p - 1) * q_minus
                    dl_net = dl_biclique + dl_comp - (3 * p + 1)

                    if dm_net > 0 or (dm_net == 0 and dl_net > 0):
                        score = (dm_net + (q_minus > 0) * p, dl_net, p)
                        if best_cand is None or score > best_cand[0]:
                            best_cand = (score, list(m_lit), set(m_cls))

            if best_cand is None:
                break
            _, best_mlit, best_mcls = best_cand
            if self._apply_gate_extension_on_learnt(best_mlit, best_mcls, learnt_items, canon_to_cid):
                any_mod = True
            else:
                break
        return True, any_mod

    def _synthesize_er_pair_periodic(self) -> Tuple[bool, bool]:
        """
        Periodic DB-wide strict 1-diff check complementing immediate online AKS:
        finds highest-multiplicity 1-diff pairs (A v l1), (A v l2) in learned DB.
        """
        any_mod = False
        for _step in range(self.max_ext_per_round):
            if self.res.z_synthesized >= self.max_ext:
                break
            learnt_items, canon_to_cid = self._collect_active_learnt()
            if len(learnt_items) < 2:
                break

            pool = [cl for _, cl in learnt_items if 2 <= len(cl) <= 16]
            if len(pool) > 400:
                pool = list(dict.fromkeys(pool[-250:] + sorted(pool, key=len)[:150]))

            res_to_lits: Dict[Clause, Set[int]] = defaultdict(set)
            for cl in pool:
                for idx, lit in enumerate(cl):
                    res = cl[:idx] + cl[idx + 1:]
                    res_to_lits[res].add(lit)

            pair_to_res: Dict[Tuple[int, int], Set[Clause]] = defaultdict(set)
            for res, lset in res_to_lits.items():
                if len(lset) < 2:
                    continue
                ls = sorted(lset)
                for i in range(len(ls)):
                    for j in range(i + 1, len(ls)):
                        if ls[i] == -ls[j]:
                            continue
                        pair_to_res[(ls[i], ls[j])].add(res)

            if not pair_to_res:
                break

            pair_comp_cnt: Dict[Tuple[int, int], int] = defaultdict(int)
            for cl in pool:
                if len(cl) > 12:
                    continue
                for i in range(len(cl)):
                    for j in range(i + 1, len(cl)):
                        a, b = -cl[i], -cl[j]
                        if a == -b:
                            continue
                        p = (a, b) if a < b else (b, a)
                        if p in pair_to_res:
                            pair_comp_cnt[p] += 1

            best_pair = None
            best_score = None
            best_mcls: Set[Clause] = set()
            for p, mcls in pair_to_res.items():
                l1, l2 = p
                if self.val[abs(l1)] != 0 or self.val[abs(l2)] != 0:
                    continue
                if frozenset((l1, l2)) in self.ext_def_pairs:
                    continue
                q_1diff = len(mcls)
                q_comp = pair_comp_cnt.get(p, 0)
                score = (q_1diff * 4 + q_comp, q_1diff, q_comp)
                if best_score is None or score > best_score:
                    best_score = score
                    best_pair = p
                    best_mcls = mcls

            if best_pair is None:
                break
            if self._apply_gate_extension_on_learnt([best_pair[0], best_pair[1]], best_mcls, learnt_items, canon_to_cid):
                any_mod = True
            else:
                break
        return True, any_mod

    def _synthesize_conflict_alg(self) -> Tuple[bool, bool]:
        """
        Variant (c): Extract hidden linear (F_2 XOR) and quadratic/ANF algebraic
        dependencies STRICTLY from the learned clause database, and feed back
        refutations, unit/binary clauses, and rank-1 algebraic extension variables.
        Returns (ok_not_unsat, modified).
        """
        learnt_items, canon_to_cid = self._collect_active_learnt()
        if len(learnt_items) < 2:
            return True, False

        short_learnt = [cl for _, cl in learnt_items if len(cl) <= 5]
        if not short_learnt:
            return True, False

        any_mod = False

        # --- Stage 1: Hidden F_2 Linear (XOR) extraction from learned clauses ---
        xors = p4.extract_xors_from_clauses(short_learnt, None, max_arity=4)
        if xors:
            self.res.alg_xors_found = max(self.res.alg_xors_found, len(xors))
            pivots: Dict[int, int] = {}
            for vs, rhs, _ in xors:
                row = rhs & 1
                for v in vs:
                    row ^= (1 << v)
                while row:
                    hb = row.bit_length() - 1
                    if hb in pivots:
                        row ^= pivots[hb]
                    else:
                        pivots[hb] = row
                        if row == 1:
                            self.res.alg_refutations += 1
                            return False, True
                        break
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
                if row == 1:
                    self.res.alg_refutations += 1
                    return False, True

            for hb, row in rref.items():
                if hb == 0:
                    continue
                rhs_bit = row & 1
                var_mask = row >> 1
                bc = var_mask.bit_count()
                if bc == 1:
                    v = hb
                    lit = v if rhs_bit == 1 else -v
                    if self.val[v] == 0:
                        self.res.alg_units_derived += 1
                        any_mod = True
                        if not self._enqueue(lit, -1):
                            self.res.alg_refutations += 1
                            return False, True
                elif bc == 2:
                    vs2 = []
                    tmp = var_mask
                    while tmp:
                        lsb = tmp & -tmp
                        vs2.append(lsb.bit_length())
                        tmp ^= lsb
                    for c2 in p4.xor_to_cnf((vs2[0], vs2[1]), rhs_bit):
                        cc = tuple(sorted(c2, key=lambda x: (abs(x), x)))
                        if cc not in canon_to_cid:
                            cid = self._add_clause(list(cc), is_base=False, lbd=2, attach=False)
                            canon_to_cid[cc] = cid
                            self.res.alg_bins_derived += 1
                            any_mod = True

        # --- Stage 2: Hidden Quadratic (Deg-2) Ideal Collapse on Learned Clauses ---
        deg2_pool = list(short_learnt)
        if len(deg2_pool) > 120:
            deg2_pool.sort(key=len)
            deg2_pool = deg2_pool[:120]
        if len(deg2_pool) >= 4:
            st2, n_eqs, u_lits, bin_clauses = p4.deg2_algebra_collapse(
                deg2_pool, None, max_cluster_size=5
            )
            self.res.alg_deg2_eqs += n_eqs
            if st2 == "UNSAT":
                self.res.alg_refutations += 1
                return False, True
            for v, val_b in u_lits:
                lit = v if val_b == 1 else -v
                if self.val[v] == 0:
                    self.res.alg_units_derived += 1
                    any_mod = True
                    if not self._enqueue(lit, -1):
                        self.res.alg_refutations += 1
                        return False, True
            for bc in bin_clauses:
                cc = tuple(sorted(bc, key=lambda x: (abs(x), x)))
                if cc not in canon_to_cid:
                    cid = self._add_clause(list(cc), is_base=False, lbd=2, attach=False)
                    canon_to_cid[cc] = cid
                    self.res.alg_bins_derived += 1
                    any_mod = True

        # --- Stage 3: ANF-Merge + Rank-1 Nonlinear Extension Synthesis on Learned Clauses ---
        if self.res.z_synthesized < self.max_ext and len(deg2_pool) >= 6:
            anf_pool = deg2_pool[:80]
            ips = fa.run_alg_ips_synthesis(
                self.num_vars, anf_pool, max_term_limit=64, max_ext=self.max_ext_per_round
            )
            if ips.f2_refuted_at_root:
                self.res.alg_refutations += 1
                return False, True
            for _z_tmp, g_poly in ips.ext_defs:
                if self.res.z_synthesized >= self.max_ext:
                    break
                if g_poly in self.ext_def_polys:
                    continue
                sm = fa.poly_support_mask(g_poly)
                k_supp = sm.bit_count()
                if not (2 <= k_supp <= 4):
                    continue
                vars_x = []
                tmp = sm
                valid = True
                while tmp:
                    lsb = tmp & -tmp
                    v = lsb.bit_length()
                    if v > self.num_vars or self.val[v] != 0:
                        valid = False
                        break
                    vars_x.append(v)
                    tmp ^= lsb
                if not valid:
                    continue
                init_act = sum(self.activity[v] for v in vars_x) / len(vars_x)
                z = self._allocate_ext_var(vars_x, init_act)
                self.ext_def_polys[g_poly] = z
                if fa.poly_max_deg(g_poly) == 1:
                    self.res.alg_parity_z_count += 1
                for dc in poly_to_cnf_def(z, g_poly):
                    self._add_clause(list(dc), is_base=True, lbd=0, attach=False)
                any_mod = True

        return True, any_mod

    def _pick_decision_lit(self) -> int:
        best_v = 0
        best_act = -1.0
        val = self.val
        act = self.activity
        for v in range(1, self.num_vars + 1):
            if val[v] == 0 and act[v] > best_act:
                best_act = act[v]
                best_v = v
        if best_v == 0:
            return 0
        if best_v > self.orig_num_vars:
            self.res.z_decisions += 1
        return best_v if self.saved_phase[best_v] == 1 else -best_v

    def _finalize_stats(self, t0: float, status: str) -> DynamicCDCLResult:
        self.res.status = status
        self.res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.res.z_used_in_conflicts = len(self.ext_touched_vars)
        self.res.z_in_learnt_clauses = len(self.ext_in_learnt_vars)
        if self.res.learnt_with_z_count > 0:
            self.res.avg_lbd_with_z = self.lbd_sum_with_z / self.res.learnt_with_z_count
        if self.res.learnt_without_z_count > 0:
            self.res.avg_lbd_without_z = self.lbd_sum_without_z / self.res.learnt_without_z_count
        if self.measure_learned_struct:
            self.res.orig_struct = analyze_clause_db_structure(self.orig_clauses)
            learnt_active = [
                tuple(sorted(c, key=lambda x: (abs(x), x)))
                for cid, c in enumerate(self.clauses)
                if not self.is_deleted[cid] and not self.is_base[cid]
            ]
            self.res.learned_struct = analyze_clause_db_structure(learnt_active)
        if status == "SAT":
            self.res.model = {
                v: (1 if self.val[v] == 1 else 0)
                for v in range(1, self.orig_num_vars + 1)
            }
        return self.res

    def solve(self) -> DynamicCDCLResult:
        t0 = time.perf_counter()
        if self.unsat_at_init:
            return self._finalize_stats(t0, "UNSAT")

        next_sync = self.synth_interval

        while True:
            if self.res.conflicts >= self.max_conflicts or (time.perf_counter() - t0) > self.timeout_sec:
                return self._finalize_stats(t0, "TIMEOUT")

            confl_cid = self._propagate()
            if confl_cid != -1:
                self.res.conflicts += 1
                if self._cur_level() == 0:
                    return self._finalize_stats(t0, "UNSAT")

                learnt, bt_level, lbd = self._analyze_conflict(confl_cid)
                if bt_level < 0 or len(learnt) == 0:
                    return self._finalize_stats(t0, "UNSAT")

                self._backtrack(bt_level)
                if len(learnt) == 1:
                    if not self._enqueue(learnt[0], -1):
                        return self._finalize_stats(t0, "UNSAT")
                    self.prev_learnt_canon = None
                    self.prev_learnt_cid = -1
                else:
                    cid = self._add_clause(learnt, is_base=False, lbd=lbd, attach=True)
                    if not self._enqueue(learnt[0], cid):
                        return self._finalize_stats(t0, "UNSAT")

                    canon = tuple(sorted(learnt, key=lambda x: (abs(x), x)))
                    if self.mode == "er_pair":
                        ok_aks, mod_aks = self._try_online_aks_consec(cid, canon)
                        if not ok_aks:
                            return self._finalize_stats(t0, "UNSAT")
                        if mod_aks:
                            self.prev_learnt_canon = None
                            self.prev_learnt_cid = -1
                        else:
                            self.prev_learnt_canon = canon
                            self.prev_learnt_cid = cid
                    else:
                        self.prev_learnt_canon = canon
                        self.prev_learnt_cid = cid

                # Periodic level-0 restart & synthesis checkpoint (identical T for all 4 modes!)
                if self.res.conflicts >= next_sync:
                    next_sync += self.synth_interval
                    self.res.restarts += 1
                    self._backtrack(0)
                    if self._propagate() != -1:
                        return self._finalize_stats(t0, "UNSAT")

                    if self.mode != "cdcl":
                        self.res.synth_rounds += 1
                        ok = True
                        mod = False
                        if self.mode == "learned_bva":
                            ok, mod = self._synthesize_learned_bva()
                        elif self.mode == "er_pair":
                            ok, mod = self._synthesize_er_pair_periodic()
                        elif self.mode == "conflict_alg":
                            ok, mod = self._synthesize_conflict_alg()
                        if not ok:
                            return self._finalize_stats(t0, "UNSAT")
                        if mod:
                            if not self._rebuild_watches_and_simplify_level0():
                                return self._finalize_stats(t0, "UNSAT")
            else:
                dec_lit = self._pick_decision_lit()
                if dec_lit == 0:
                    return self._finalize_stats(t0, "SAT")
                self.res.decisions += 1
                self.trail_lim.append(len(self.trail))
                self._enqueue(dec_lit, -1)


def solve_dynamic(
    num_vars: int,
    clauses: Sequence[Clause],
    mode: str = "cdcl",
    synth_interval: int = 50,
    max_ext: int = 120,
    max_ext_per_round: int = 3,
    max_conflicts: int = 25000,
    timeout_sec: float = 10.0,
    measure_learned_struct: bool = False,
) -> DynamicCDCLResult:
    return DynamicConflictERSolver(
        num_vars=num_vars,
        clauses=clauses,
        mode=mode,
        synth_interval=synth_interval,
        max_ext=max_ext,
        max_ext_per_round=max_ext_per_round,
        max_conflicts=max_conflicts,
        timeout_sec=timeout_sec,
        measure_learned_struct=measure_learned_struct,
    ).solve()


# ============================================================================
# 4. 100% EQUISATISFIABILITY SELF-CHECK (SAT & UNSAT WITH ACTIVE z > 0)
# ============================================================================

def run_soundness_tests() -> None:
    print("=== 100% Equisatisfiability Self-Checks (SAT & UNSAT with active z > 0 across all 4 modes) ===")
    modes = ["cdcl", "learned_bva", "er_pair", "conflict_alg"]

    # SAT test cases — include non-trivial SAT instances that genuinely trigger z synthesis!
    sat_cases: List[Tuple[str, int, List[Clause]]] = []
    # 1. Satisfiable Tseitin(16) and Lifted-Tseitin(12, k=6, AND_2)
    sat_cases.append(("Tseitin-SAT(16)", *p4.generate_tseitin(16, seed=7, unsat=False)))
    sat_cases.append(("Lifted-SAT(12,k=6,AND2)", *p4.generate_lifted_tseitin(12, k_lifted_edges=6, gadget_arity=2, seed=7, unsat=False)))
    # 2. Petersen 3-COL (SAT) & M_4 4-COL (SAT)
    pet_edges = [(i, (i + 1) % 5) for i in range(5)] + [(5 + i, 5 + (i + 2) % 5) for i in range(5)] + [(i, 5 + i) for i in range(5)]
    sat_cases.append(("Petersen-3COL(SAT)", *generate_graph_kcol_cnf(10, pet_edges, k_colors=3)))
    n_m4, e_m4 = generate_mycielski(4)
    sat_cases.append(("M4-4COL(SAT)", *generate_graph_kcol_cnf(n_m4, e_m4, k_colors=4)))
    # 3. Harder SAT random 3-SAT instances (n=65, 80 at ratio=4.26 taking >= 30 conflicts so z triggers!)
    for n_r in (65, 80):
        found_s = 0
        for s in range(7000 + n_r * 10, 7500 + n_r * 10):
            nv, cl = p4.generate_random_3sat(n_r, ratio=4.26, seed=s)
            cl = canonicalize_clauses(cl)
            r0 = solve_dynamic(nv, cl, mode="cdcl", synth_interval=20, max_conflicts=5000, timeout_sec=2.0)
            if r0.status == "SAT" and r0.conflicts >= 25:
                sat_cases.append((f"Rand3SAT-SAT(n={n_r},s={s})", nv, cl))
                found_s += 1
                if found_s == 2:
                    break
    # 4. Cook ER conservative-extension equisatisfiability check on SAT PHP-like? (Check PHP_4_to_4: 4 pigeons, 4 holes = SAT!)
    sat_php4_cl = []
    for p in range(4):
        sat_php4_cl.append(tuple(p * 4 + h + 1 for h in range(4)))
    for h in range(4):
        for p1 in range(4):
            for p2 in range(p1 + 1, 4):
                sat_php4_cl.append((-(p1 * 4 + h + 1), -(p2 * 4 + h + 1)))
    sat_cases.append(("Bijection-4x4(SAT)", 16, canonicalize_clauses(sat_php4_cl)))

    sat_z_by_mode = defaultdict(int)
    for name, nv, cl in sat_cases:
        for mode in modes:
            r = solve_dynamic(nv, cl, mode=mode, synth_interval=10, max_ext=50, max_conflicts=10000, timeout_sec=4.0)
            assert r.status == "SAT", f"SOUNDNESS FAIL on {name} [{mode}]: expected SAT, got {r.status}"
            assert r.model is not None and verify_model(cl, r.model), f"MODEL VERIFY FAIL on {name} [{mode}]!"
            sat_z_by_mode[mode] += r.z_synthesized

    # Direct SAT equisatisfiability test for Learned-BVA+Gate with guaranteed K_{2,4} biclique rewriting:
    # Build a SAT formula, inject valid derivable K_{2,4} learned clauses + complementary blocks,
    # run _synthesize_learned_bva() and verify the resulting extended DB is SAT with a valid model of orig_clauses!
    nv_bva_sat, cl_bva_sat = p4.generate_lifted_tseitin(8, k_lifted_edges=4, gadget_arity=2, seed=7, unsat=False)
    s_bva = DynamicConflictERSolver(nv_bva_sat, cl_bva_sat, mode="learned_bva", synth_interval=5, max_ext=20)
    # Copy orig clauses as learned clauses (all logical consequences of orig!) so BVA+Gate folds the AND_2 gates!
    for c in cl_bva_sat:
        if len(c) >= 2:
            s_bva._add_clause(list(c), is_base=False, lbd=2, attach=False)
    ok_bva, mod_bva = s_bva._synthesize_learned_bva()
    assert ok_bva and mod_bva and s_bva.res.z_synthesized > 0, "Expected Learned-BVA to synthesize z > 0 on SAT lifted Tseitin!"
    assert s_bva._rebuild_watches_and_simplify_level0()
    r_bva_sat = s_bva.solve()
    assert r_bva_sat.status == "SAT" and r_bva_sat.model is not None and verify_model(cl_bva_sat, r_bva_sat.model)
    sat_z_by_mode["learned_bva"] += r_bva_sat.z_synthesized

    # UNSAT test cases (includes PHP_6 so Learned-BVA also synthesizes z > 0 on UNSAT!)
    unsat_cases: List[Tuple[str, int, List[Clause]]] = [
        ("Tseitin-UNSAT(12)", *p4.generate_tseitin(12, seed=42, unsat=True)),
        ("PHP_5(UNSAT)", *p4.generate_php(5)),
        ("PHP_6(UNSAT)", *p4.generate_php(6)),
        ("M4-3COL(UNSAT)", *generate_graph_kcol_cnf(n_m4, e_m4, k_colors=3)),
    ]
    found_u = 0
    for s in range(300, 600):
        nv, cl = p4.generate_random_3sat(50, ratio=4.26, seed=s)
        cl = canonicalize_clauses(cl)
        r0 = solve_dynamic(nv, cl, mode="cdcl", synth_interval=15, max_conflicts=5000, timeout_sec=2.0)
        if r0.status == "UNSAT":
            unsat_cases.append((f"Rand3SAT-UNSAT(n=50,s={s})", nv, cl))
            found_u += 1
            if found_u == 3:
                break

    unsat_z_by_mode = defaultdict(int)
    for name, nv, cl in unsat_cases:
        for mode in modes:
            r = solve_dynamic(nv, cl, mode=mode, synth_interval=30, max_ext=80, max_conflicts=10000, timeout_sec=4.0)
            assert r.status == "UNSAT", f"SOUNDNESS FAIL on {name} [{mode}]: expected UNSAT, got {r.status}"
            unsat_z_by_mode[mode] += r.z_synthesized

    # Verify Cook ER conservative-extension equisatisfiability on PHP_4, PHP_5
    for nh in (4, 5):
        nv_c, cl_c, _ = generate_php_with_cook_er(nh)
        rc = solve_dynamic(nv_c, cl_c, mode="cdcl", synth_interval=50, max_conflicts=5000, timeout_sec=2.0)
        assert rc.status == "UNSAT"

    assert all(sat_z_by_mode[m] > 0 for m in ("learned_bva", "er_pair", "conflict_alg")), f"Expected z>0 on SAT: {sat_z_by_mode}"
    assert all(unsat_z_by_mode[m] > 0 for m in ("learned_bva", "er_pair", "conflict_alg")), f"Expected z>0 on UNSAT: {unsat_z_by_mode}"

    print(
        f"PASSED: {len(sat_cases) + 1} SAT cases (100% original-CNF models verified; active z={dict(sat_z_by_mode)}) "
        f"& {len(unsat_cases)} UNSAT cases (100% unanimous; active z={dict(unsat_z_by_mode)}).\n"
    )


# ============================================================================
# 5. EXPONENT FITTING & FORMATTING HELPERS
# ============================================================================

def fit_exponent_beta(ns: Sequence[int], vals: Sequence[float]) -> Tuple[float, float, float]:
    """Least-squares fit log2(y) = alpha + beta * n => y(n) ~ 2^(alpha + beta * n)."""
    xs = [float(n) for n, v in zip(ns, vals) if v > 0]
    ys = [math.log2(v) for v in vals if v > 0]
    if len(xs) < 2:
        return 0.0, 0.0, 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    beta = sxy / sxx if sxx > 0 else 0.0
    alpha = my - beta * mx
    r2 = (sxy ** 2) / (sxx * syy) if (sxx > 0 and syy > 0) else 0.0
    return beta, alpha, r2


def fmt_res(r: DynamicCDCLResult) -> str:
    if r.status == "TIMEOUT":
        z_str = f" z={r.z_synthesized}({r.z_used_in_conflicts})" if r.mode != "cdcl" else ""
        return f"TO(>{r.conflicts}c{z_str})"
    if r.mode == "cdcl":
        return f"{r.decisions}d/{r.conflicts}c ({r.elapsed_ms:.1f}ms)"
    use_pct = (100.0 * r.z_used_in_conflicts / r.z_synthesized) if r.z_synthesized else 0.0
    extra = ""
    if r.mode == "conflict_alg" and (r.alg_refutations or r.alg_units_derived or r.alg_bins_derived):
        extra = f" u={r.alg_units_derived},b={r.alg_bins_derived},r={r.alg_refutations}"
    return f"{r.decisions}d/{r.conflicts}c z={r.z_synthesized}({use_pct:.0f}%){extra} ({r.elapsed_ms:.1f}ms)"


# ============================================================================
# 6. MAIN EXPERIMENTS (FAMILIES 1-4)
# ============================================================================

def run_all_experiments() -> None:
    modes = ["cdcl", "learned_bva", "er_pair", "conflict_alg"]

    # ------------------------------------------------------------------------
    # EXPERIMENT 1: RANDOM 3-SAT (m/n = 4.26, UNSAT, n = 20, 35, 50, 65, 80, 95, 110)
    # ------------------------------------------------------------------------
    print("=" * 140)
    print("EXPERIMENT 1: RANDOM 3-SAT AT PHASE TRANSITION (m/n = 4.26, UNSAT, 5 instances per n, n = 20..110)")
    print("  Testing whether learned clauses break Poisson blindness & whether dynamic z shifts exponent beta!")
    print("=" * 140)

    ns_rand = [20, 35, 50, 65, 80, 95, 110]
    avg_confl_by_mode: Dict[str, List[float]] = {m: [] for m in modes}
    avg_dec_by_mode: Dict[str, List[float]] = {m: [] for m in modes}

    print("\n--- 1A. Structural Comparison: Original CNF vs CDCL Learned Clause Database ---")
    print(
        f"{'n (m)':<11} | {'Orig d(D)':<9} | {'Orig 1-diff':<11} | {'Orig K23':<8} | "
        f"{'Lrnt m':<7} | {'Lrnt len':<8} | {'Lrnt d(D)':<9} | {'Lrnt 1-diff':<11} | "
        f"{'Lrnt K23':<8} | {'Lrnt max K(g)':<14} | {'Lrnt XORs':<9}"
    )
    print("-" * 140)

    rand_batches: Dict[int, List[Tuple[int, int, List[Clause]]]] = {}
    for n in ns_rand:
        batch: List[Tuple[int, int, List[Clause]]] = []
        seed = 5000 + n * 100
        while len(batch) < 5:
            nv, cl = p4.generate_random_3sat(n, ratio=4.26, seed=seed)
            cl = canonicalize_clauses(cl)
            chk = solve_dynamic(nv, cl, mode="cdcl", synth_interval=50, max_conflicts=50000, timeout_sec=12.0)
            if chk.status == "UNSAT":
                batch.append((seed, nv, cl))
            seed += 1
        rand_batches[n] = batch

        o_deg, o_1d, o_k23 = 0.0, 0.0, 0.0
        l_m, l_len, l_deg, l_1d, l_k23, l_xor = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        max_kpq = (0, 0, 0)
        for _s, nv, cl in batch:
            r0 = solve_dynamic(
                nv, cl, mode="cdcl", synth_interval=50, max_conflicts=50000, timeout_sec=12.0,
                measure_learned_struct=True
            )
            os_ = r0.orig_struct
            ls_ = r0.learned_struct
            assert os_ is not None and ls_ is not None
            o_deg += os_.avg_res_deg
            o_1d += os_.num_1diff_pairs
            o_k23 += os_.profitable_bicliques
            l_m += ls_.n_clauses
            l_len += ls_.avg_len
            l_deg += ls_.avg_res_deg
            l_1d += ls_.num_1diff_pairs
            l_k23 += ls_.profitable_bicliques
            l_xor += ls_.num_xors_extracted
            if (ls_.max_biclique_gain, ls_.max_biclique_p * ls_.max_biclique_q) > (max_kpq[2], max_kpq[0] * max_kpq[1]):
                max_kpq = (ls_.max_biclique_p, ls_.max_biclique_q, ls_.max_biclique_gain)
        k_cnt = len(batch)
        m_cl = int(round(n * 4.26))
        print(
            f"n={n:<3}({m_cl:<3}) | {o_deg/k_cnt:<9.3f} | {o_1d/k_cnt:<11.1f} | {o_k23/k_cnt:<8.2f} | "
            f"{l_m/k_cnt:<7.1f} | {l_len/k_cnt:<8.2f} | {l_deg/k_cnt:<9.3f} | {l_1d/k_cnt:<11.1f} | "
            f"{l_k23/k_cnt:<8.2f} | {max_kpq[0]}x{max_kpq[1]} (g={max_kpq[2]})     | {l_xor/k_cnt:<9.2f}"
        )

    print("\n--- 1B. Solver Performance & Extension Usage on Random 3-SAT (avg over 5 UNSAT instances per n) ---")
    print(
        f"{'n':<4} | {'CDCL (d / c / ms)':<25} | {'Learned-BVA (d / c / z / use%)':<33} | "
        f"{'ER-Pair AKS (d / c / z / use%)':<33} | {'Conflict-Alg (d / c / z / u,b)':<33}"
    )
    print("-" * 140)

    lbd_detail_rows = []
    for n in ns_rand:
        batch = rand_batches[n]
        agg: Dict[str, List[DynamicCDCLResult]] = {m: [] for m in modes}
        T_int = 25 if n <= 50 else 50
        for _s, nv, cl in batch:
            for mode in modes:
                r = solve_dynamic(
                    nv, cl, mode=mode, synth_interval=T_int, max_ext=100, max_ext_per_round=3,
                    max_conflicts=50000, timeout_sec=15.0
                )
                assert r.status == "UNSAT", f"Unexpected status {r.status} on n={n} [{mode}]"
                agg[mode].append(r)

        def avg(lst, fn):
            return sum(fn(x) for x in lst) / len(lst)

        for mode in modes:
            avg_confl_by_mode[mode].append(avg(agg[mode], lambda x: x.conflicts))
            avg_dec_by_mode[mode].append(avg(agg[mode], lambda x: x.decisions))

        rc, rb, re, ra = agg["cdcl"], agg["learned_bva"], agg["er_pair"], agg["conflict_alg"]

        def z_use(lst):
            zt = sum(x.z_synthesized for x in lst)
            zu = sum(x.z_used_in_conflicts for x in lst)
            return (100.0 * zu / zt) if zt else 0.0

        s_c = f"{avg(rc, lambda x: x.decisions):.1f}d / {avg(rc, lambda x: x.conflicts):.1f}c ({avg(rc, lambda x: x.elapsed_ms):.1f}ms)"
        s_b = f"{avg(rb, lambda x: x.decisions):.1f}d / {avg(rb, lambda x: x.conflicts):.1f}c z={avg(rb, lambda x: x.z_synthesized):.1f} ({z_use(rb):.0f}%)"
        s_e = f"{avg(re, lambda x: x.decisions):.1f}d / {avg(re, lambda x: x.conflicts):.1f}c z={avg(re, lambda x: x.z_synthesized):.1f} ({z_use(re):.0f}%)"
        s_a = (
            f"{avg(ra, lambda x: x.decisions):.1f}d / {avg(ra, lambda x: x.conflicts):.1f}c "
            f"z={avg(ra, lambda x: x.z_synthesized):.1f} u={avg(ra, lambda x: x.alg_units_derived):.1f},b={avg(ra, lambda x: x.alg_bins_derived):.1f}"
        )
        print(f"{n:<4} | {s_c:<25} | {s_b:<33} | {s_e:<33} | {s_a:<33}")

        for mode in ["learned_bva", "er_pair", "conflict_alg"]:
            lst = agg[mode]
            zt = sum(x.z_synthesized for x in lst)
            zu = sum(x.z_used_in_conflicts for x in lst)
            zl = sum(x.z_in_learnt_clauses for x in lst)
            zd = sum(x.z_decisions for x in lst)
            zp = sum(x.z_propagations for x in lst)
            cwz = sum(x.learnt_with_z_count for x in lst)
            cwo = sum(x.learnt_without_z_count for x in lst)
            lbd_wz = (sum(x.avg_lbd_with_z * x.learnt_with_z_count for x in lst) / cwz) if cwz else 0.0
            lbd_wo = (sum(x.avg_lbd_without_z * x.learnt_without_z_count for x in lst) / cwo) if cwo else 0.0
            lbd_detail_rows.append((n, mode, zt / 5, (100 * zu / zt) if zt else 0.0, (100 * zl / zt) if zt else 0.0, zd / 5, zp / 5, cwz / 5, lbd_wz, lbd_wo))

    print("\n--- 1C. Empirical Exponent Fit: c(n) ~ 2^(alpha + beta * n) on Random 3-SAT (n = 20..110) ---")
    for mode in modes:
        bc, ac, r2c = fit_exponent_beta(ns_rand, avg_confl_by_mode[mode])
        bd, ad, r2d = fit_exponent_beta(ns_rand, avg_dec_by_mode[mode])
        # Also fit on n = 20..80 for direct comparison
        bc80, _, r2c80 = fit_exponent_beta(ns_rand[:5], avg_confl_by_mode[mode][:5])
        c110 = avg_confl_by_mode[mode][-1]
        base110 = avg_confl_by_mode["cdcl"][-1]
        ratio110 = c110 / base110 if base110 else 1.0
        print(
            f"  {mode:<13}: beta(20..110) = {bc:.5f} (R^2={r2c:.4f}) | "
            f"Dec beta = {bd:.5f} (R^2={r2d:.4f}) | beta(20..80) = {bc80:.5f} | n=110 ratio = {ratio110:.3f}x"
        )

    print("\n--- 1D. Detailed Extension Variable Usage & LBD on Random 3-SAT (n = 65, 80, 95, 110) ---")
    print(
        f"{'n':<4} | {'Mode':<13} | {'avg z':<6} | {'Used%':<6} | {'InLrnt%':<8} | "
        f"{'z-Dec':<7} | {'z-Prop':<8} | {'Lrnt(z)':<8} | {'LBD(w/ z)':<9} | {'LBD(no z)':<9}"
    )
    print("-" * 105)
    for row in lbd_detail_rows:
        if row[0] >= 65:
            n_, m_, az, up, lp, zd, zp, cwz, lwz, lwo = row
            print(
                f"{n_:<4} | {m_:<13} | {az:<6.1f} | {up:<6.1f} | {lp:<8.1f} | "
                f"{zd:<7.1f} | {zp:<8.1f} | {cwz:<8.1f} | {lwz:<9.2f} | {lwo:<9.2f}"
            )

    # ------------------------------------------------------------------------
    # EXPERIMENT 2: MYCIELSKI GRAPHS M_4 (11v, 3-COL) & M_5 (23v, 3-COL & 4-COL)
    # ------------------------------------------------------------------------
    print("\n" + "=" * 140)
    print("EXPERIMENT 2: MYCIELSKI GRAPHS M_4 (Grotzsch, 11v, chi=4) & M_5 (23v, chi=5)")
    print("=" * 140)
    n_m4, e_m4 = generate_mycielski(4)
    n_m5, e_m5 = generate_mycielski(5)
    myc_instances = [
        ("M4 3-COL (raw)", *generate_graph_kcol_cnf(n_m4, e_m4, 3, with_amo=False)),
        ("M4 3-COL (+AMO)", *generate_graph_kcol_cnf(n_m4, e_m4, 3, with_amo=True)),
        ("M5 3-COL (raw)", *generate_graph_kcol_cnf(n_m5, e_m5, 3, with_amo=False)),
        ("M5 4-COL (sym0)", *generate_graph_kcol_cnf(n_m5, e_m5, 4, with_amo=False, break_edge0_sym=True)),
        ("M5 4-COL (raw)", *generate_graph_kcol_cnf(n_m5, e_m5, 4, with_amo=False, break_edge0_sym=False)),
    ]
    print(f"{'Instance (v/m)':<24} | {'CDCL':<24} | {'Learned-BVA':<29} | {'ER-Pair (AKS)':<29} | {'Conflict-Alg':<29}")
    print("-" * 140)
    for label, nv, cl in myc_instances:
        T_m = 15 if "M4" in label else 50
        res_m = {}
        for mode in modes:
            res_m[mode] = solve_dynamic(
                nv, cl, mode=mode, synth_interval=T_m, max_ext=100, max_ext_per_round=3,
                max_conflicts=25000, timeout_sec=12.0, measure_learned_struct=(mode == "cdcl")
            )
        lbl = f"{label} ({nv}/{len(cl)})"
        print(
            f"{lbl:<24} | {fmt_res(res_m['cdcl']):<24} | {fmt_res(res_m['learned_bva']):<29} | "
            f"{fmt_res(res_m['er_pair']):<29} | {fmt_res(res_m['conflict_alg']):<29}"
        )
        os_ = res_m["cdcl"].orig_struct
        ls_ = res_m["cdcl"].learned_struct
        if os_ and ls_:
            re_ = res_m["er_pair"]
            print(
                f"   [Struct] Orig: K_max={os_.max_biclique_p}x{os_.max_biclique_q}(g={os_.max_biclique_gain}), "
                f"1-diff={os_.num_1diff_pairs} | Learned({ls_.n_clauses}cl): K_max={ls_.max_biclique_p}x{ls_.max_biclique_q}(g={ls_.max_biclique_gain}), "
                f"K23={ls_.profitable_bicliques}, 1-diff={ls_.num_1diff_pairs} | AKS consec={re_.consec_1diff_triggers}, "
                f"LBD(z/no-z)={re_.avg_lbd_with_z:.2f}/{re_.avg_lbd_without_z:.2f}"
            )

    # ------------------------------------------------------------------------
    # EXPERIMENT 3: RAW PIGEONHOLE PRINCIPLE PHP_n (n = 4, 5, 6, 7) + COOK ER CONTROL
    # ------------------------------------------------------------------------
    print("\n" + "=" * 140)
    print("EXPERIMENT 3: RAW PIGEONHOLE PRINCIPLE PHP_n (n = 4, 5, 6, 7) + COOK (1976) ER ORACLE CONTROL")
    print("=" * 140)
    print(f"{'PHP_n (v/m)':<18} | {'CDCL':<24} | {'Learned-BVA':<29} | {'ER-Pair (AKS)':<29} | {'Conflict-Alg':<29}")
    print("-" * 140)
    php_confl: Dict[str, List[float]] = {m: [] for m in modes}
    php_ns = [4, 5, 6, 7]
    for n_h in php_ns:
        nv, cl = p4.generate_php(n_h)
        T_p = 15 if n_h <= 4 else (50 if n_h <= 6 else 100)
        res_p = {}
        for mode in modes:
            res_p[mode] = solve_dynamic(
                nv, cl, mode=mode, synth_interval=T_p, max_ext=150, max_ext_per_round=4,
                max_conflicts=30000, timeout_sec=15.0, measure_learned_struct=(mode == "cdcl")
            )
            php_confl[mode].append(float(res_p[mode].conflicts))
        lbl = f"PHP_{n_h} ({nv}/{len(cl)})"
        print(
            f"{lbl:<18} | {fmt_res(res_p['cdcl']):<24} | {fmt_res(res_p['learned_bva']):<29} | "
            f"{fmt_res(res_p['er_pair']):<29} | {fmt_res(res_p['conflict_alg']):<29}"
        )
        ls_ = res_p["cdcl"].learned_struct
        rb_ = res_p["learned_bva"]
        re_ = res_p["er_pair"]
        if ls_:
            print(
                f"   [PHP_{n_h} Learned({ls_.n_clauses}cl)] K_max={ls_.max_biclique_p}x{ls_.max_biclique_q}"
                f"(g={ls_.max_biclique_gain}), K23={ls_.profitable_bicliques}, 1-diff={ls_.num_1diff_pairs} | "
                f"BVA rew=({rb_.rewrites_biclique},{rb_.rewrites_comp}) | "
                f"AKS consec={re_.consec_1diff_triggers}, nest={re_.z_nested_count}(d={re_.z_max_depth}), "
                f"rew=({re_.rewrites_biclique},{re_.rewrites_comp}), LBD(z/no)={re_.avg_lbd_with_z:.2f}/{re_.avg_lbd_without_z:.2f}"
            )

    print("\n--- 3B. PHP_n Exponent Fit & Cook (1976) Non-Local ER Positive Control ---")
    for mode in modes:
        bp, _, r2p = fit_exponent_beta(php_ns, php_confl[mode])
        ratio7 = php_confl[mode][-1] / php_confl["cdcl"][-1]
        print(f"  {mode:<13}: PHP_4..7 exponent beta = {bp:.4f} (base 2^{bp:.3f}n = {2**bp:.2f}^n, R^2={r2p:.4f}) | PHP_7 ratio = {ratio7:.3f}x")

    print("  Cook (1976) O(n^3) ER positive control on PHP_5, PHP_6, PHP_7, PHP_8:")
    for n_h in [5, 6, 7, 8]:
        nv_def, cl_def, n_ez = generate_php_with_cook_er(n_h)
        r_def = solve_dynamic(nv_def, cl_def, mode="cdcl", synth_interval=100, max_conflicts=20000, timeout_sec=6.0)
        t_ck = time.perf_counter()
        n_ez2, n_lem, c_tot = verify_cook_er_layer_by_layer(n_h)
        ms_ck = (time.perf_counter() - t_ck) * 1000.0
        print(
            f"    PHP_{n_h} (Cook z={n_ez:>3}): Unguided CDCL+Def(e) -> {fmt_res(r_def):<26} | "
            f"Layer-by-layer ER proof: {n_lem:>3} lemmas, {c_tot:>3} total CDCL conflicts ({ms_ck:.1f}ms)"
        )

    # ------------------------------------------------------------------------
    # EXPERIMENT 4: TSEITIN T(V, f) WITHOUT F_2 ON ORIGINAL CLAUSES (V = 12..32)
    # ------------------------------------------------------------------------
    print("\n" + "=" * 140)
    print("EXPERIMENT 4: TSEITIN T(V, f) ON 3-REGULAR EXPANDER WITHOUT F_2 ON ORIGINAL CLAUSES (V = 12, 16, 20, 24, 28, 32)")
    print("  Testing whether Conflict-ER synthesizes parity gates & whether Conflict-Alg extracts XORs from learned DB!")
    print("=" * 140)
    print(f"{'T(V,f) (v/m)':<18} | {'CDCL':<24} | {'Learned-BVA':<29} | {'ER-Pair (AKS)':<29} | {'Conflict-Alg':<29}")
    print("-" * 140)
    ts_ns = [12, 16, 20, 24, 28, 32]
    ts_confl: Dict[str, List[float]] = {m: [] for m in modes}
    for V in ts_ns:
        nv, cl = p4.generate_tseitin(V, seed=42, unsat=True)
        T_t = 30 if V <= 16 else 50
        res_t = {}
        for mode in modes:
            res_t[mode] = solve_dynamic(
                nv, cl, mode=mode, synth_interval=T_t, max_ext=120, max_ext_per_round=4,
                max_conflicts=30000, timeout_sec=12.0, measure_learned_struct=(mode == "cdcl")
            )
            ts_confl[mode].append(float(res_t[mode].conflicts))
        lbl = f"T({V},f) ({nv}/{len(cl)})"
        print(
            f"{lbl:<18} | {fmt_res(res_t['cdcl']):<24} | {fmt_res(res_t['learned_bva']):<29} | "
            f"{fmt_res(res_t['er_pair']):<29} | {fmt_res(res_t['conflict_alg']):<29}"
        )
        ls_ = res_t["cdcl"].learned_struct
        ra_ = res_t["conflict_alg"]
        re_ = res_t["er_pair"]
        if ls_:
            print(
                f"   [T({V}) Learned({ls_.n_clauses}cl)] K_max={ls_.max_biclique_p}x{ls_.max_biclique_q}"
                f"(g={ls_.max_biclique_gain}), K23={ls_.profitable_bicliques}, 1-diff={ls_.num_1diff_pairs}, "
                f"Lrnt-XORs={ls_.num_xors_extracted} | AKS nest={re_.z_nested_count}(d={re_.z_max_depth}) | "
                f"Alg(xors={ra_.alg_xors_found}, deg2={ra_.alg_deg2_eqs}, parity_z={ra_.alg_parity_z_count})"
            )

    print("\n--- 4B. Tseitin T(V, f) Exponent Fit (c(V) ~ 2^(beta * V), V = 12..32) ---")
    for mode in modes:
        bt, _, r2t = fit_exponent_beta(ts_ns, ts_confl[mode])
        ratio32 = ts_confl[mode][-1] / ts_confl["cdcl"][-1] if ts_confl["cdcl"][-1] else 1.0
        print(f"  {mode:<13}: Tseitin V=12..32 exponent beta_V = {bt:.4f} (R^2={r2t:.4f}) | T(32) ratio = {ratio32:.3f}x")


if __name__ == "__main__":
    t_start = time.perf_counter()
    run_soundness_tests()
    run_all_experiments()
    print(f"\nTotal wall-clock time: {time.perf_counter() - t_start:.2f} s")
