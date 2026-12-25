#!/usr/bin/env python3
"""
Track 29 — «Хирургия последней клаузы» (`last_clause_surgery`)
Bottom-up surgical anatomy of Diamond-3SAT (d+ = d- = 6, m = 4n, |Aut| = 1)
at the exact moment the last solution dies: twin pairs (Phi^-, Phi = Phi^- U {c*}).

Four Surgical Experiments:
  1. Surgery 1: Exact #SAT(Phi^-), solution clusters (d_H <= 2, d_H <= 1),
                and exact frozen backbone |B(Phi^-)| / n (Intact Twins & MUS Twins).
  2. Surgery 2: Backbone-Proof Anatomy — resolution proof DAG depth, used axiom core,
                per-literal freeze proof cost Phi^- |- ~l_i vs Phi |- bot,
                full backbone proof spectrum across all b in B(Phi^-),
                and sequential chain-peeling reduction.
  3. Surgery 3: Post-Mortem Dynamics & Spectral Shockwave on 1-clause twins (Phi^-, Phi)
                at n = 20, 30, 40: BFS distance d = 0..4 shockwave decay across
                M04_Refractory, Metropolis Gibbs MCMC, VIG/Signed-VIG spectra,
                Unit-Propagation cascades, and CDCL literal/clause probes.
  4. Surgery 4: Backbone-Peeling Refuter (100% sound) — M04 empirical backbone mining
                + reverse peeling (Stateless, Incremental-Assumption, Backbone-Guided CDCL)
                vs Baseline 2WL-CDCL on Diamond-3SAT (n = 30, 40, 50) + SAT soundness audit.

Pure Python 3 standard library only.
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "02_logic_and_synthesis", "evo_beyond_resolution"))
from diamond_bench import (
    Clause,
    SolveResult,
    fit_beta_scaling,
    generate_diamond_3sat,
    solve_cdcl_2wl,
    verify_diamond_properties,
    verify_model,
)

OUT_DIR = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "03_structure_crypto_planarity", "last_clause_surgery")


def _luby(i: int) -> int:
    k = 1
    while (1 << k) - 1 < i:
        k += 1
    if i == (1 << k) - 1:
        return 1 << (k - 1)
    return _luby(i - (1 << (k - 1)) + 1)


# ============================================================================
# CORE 1: INSTRUMENTED PROOF-TRACING 2WL-CDCL (EXACT RESOLUTION PROOF DAG)
# ============================================================================

@dataclass
class ProofSolveResult:
    status: str  # "SAT", "UNSAT", "TIMEOUT"
    conflicts: int = 0
    decisions: int = 0
    propagations: int = 0
    elapsed_ms: float = 0.0
    model: Optional[Dict[int, bool]] = None
    learned_count: int = 0
    proof_core_axioms: Set[int] = field(default_factory=set)
    proof_steps: int = 0
    proof_depth: int = 0


def solve_cdcl_proof(
    n_vars: int,
    clauses: Sequence[Clause],
    max_conflicts: int = 200000,
    timeout_sec: float = 20.0,
    restart_base: int = 100,
    init_activity: Optional[Dict[int, float]] = None,
    init_phase: Optional[Dict[int, int]] = None,
) -> ProofSolveResult:
    """
    100% sound 2WL-CDCL instrumented with exact Resolution Proof DAG tracking:
    - Records antecedents for every derived/learned clause and level-0 unit.
    - On UNSAT, extracts the pruned proof DAG to obtain:
        * proof_core_axioms: subset of original clause indices (0..len(clauses)-1) used
        * proof_steps: number of derived resolution nodes in the pruned proof
        * proof_depth: longest axiom-to-empty-clause path in the pruned DAG
    """
    t0 = time.perf_counter()
    val = [0] * (n_vars + 1)
    level = [0] * (n_vars + 1)
    reason: List[Optional[int]] = [None] * (n_vars + 1)
    phase = [-1] * (n_vars + 1)
    if init_phase:
        for v, p in init_phase.items():
            if 1 <= v <= n_vars:
                phase[v] = 1 if p > 0 else -1
    activity = [0.0] * (n_vars + 1)
    var_inc = 1.0
    var_decay = 0.95

    db: List[List[int]] = []
    watches: Dict[int, List[int]] = defaultdict(list)

    # Proof DAG tracking:
    # Node IDs: 0..len(clauses)-1 are original axioms (orig_idx = node_id)
    # Derived nodes get IDs >= num_orig, with parents[node_id] = list of parent node IDs.
    num_orig = len(clauses)
    parents: Dict[int, List[int]] = {}
    clause_node: List[int] = []  # db[cid] -> proof node id
    unit_node: Dict[int, int] = {}  # var v assigned at dl=0 -> proof node id proving its literal
    next_node_id = num_orig

    trail: List[int] = []
    trail_lim: List[int] = []
    qhead = 0

    def lit_val(lit: int) -> int:
        v = val[abs(lit)]
        return v if lit > 0 else -v

    def make_node(ants: Iterable[int]) -> int:
        nonlocal next_node_id
        nid = next_node_id
        next_node_id += 1
        # Deduplicate while preserving order
        seen_a: Set[int] = set()
        plist: List[int] = []
        for a in ants:
            if a not in seen_a:
                seen_a.add(a)
                plist.append(a)
        parents[nid] = plist
        return nid

    def extract_dag(root_node: int) -> Tuple[Set[int], int, int]:
        # Compute reachable nodes, original axioms, derived count, and DAG depth
        visited: Set[int] = set()
        order: List[int] = []
        stack = [(root_node, False)]
        while stack:
            u, done = stack.pop()
            if done:
                order.append(u)
                continue
            if u in visited:
                continue
            visited.add(u)
            stack.append((u, True))
            if u >= num_orig:
                for p in parents.get(u, ()):
                    if p not in visited:
                        stack.append((p, False))
        depth: Dict[int, int] = {}
        axioms: Set[int] = set()
        derived = 0
        for u in order:
            if u < num_orig:
                depth[u] = 0
                axioms.add(u)
            else:
                derived += 1
                ps = parents.get(u, ())
                depth[u] = (1 + max((depth[p] for p in ps), default=0)) if ps else 1
        return axioms, derived, depth.get(root_node, 0)

    def assign(lit: int, dl: int, reas: Optional[int], unode: Optional[int] = None) -> bool:
        v = abs(lit)
        s = 1 if lit > 0 else -1
        if val[v] != 0:
            return val[v] == s
        val[v] = s
        level[v] = dl
        reason[v] = reas
        phase[v] = s
        trail.append(lit)
        if dl == 0:
            if unode is not None:
                unit_node[v] = unode
            elif reas is not None:
                # Derived by UP at dl=0 from db[reas] and level-0 units of its other literals
                ants = [clause_node[reas]]
                for q in db[reas]:
                    qv = abs(q)
                    if qv != v and qv in unit_node:
                        ants.append(unit_node[qv])
                unit_node[v] = make_node(ants)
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

    # Load clauses
    for orig_idx, c in enumerate(clauses):
        cl = list(c)
        if len(cl) == 0:
            return ProofSolveResult(
                "UNSAT", 0, 0, 0, (time.perf_counter() - t0) * 1000.0,
                proof_core_axioms={orig_idx}, proof_steps=0, proof_depth=0,
            )
        if len(cl) == 1:
            lit = cl[0]
            v = abs(lit)
            if val[v] != 0:
                s = 1 if lit > 0 else -1
                if val[v] != s:
                    bot = make_node([orig_idx, unit_node[v]])
                    ax, st, dp = extract_dag(bot)
                    return ProofSolveResult(
                        "UNSAT", 0, 0, 0, (time.perf_counter() - t0) * 1000.0,
                        proof_core_axioms=ax, proof_steps=st, proof_depth=dp,
                    )
            else:
                assign(lit, 0, None, unode=orig_idx)
            continue
        cid = len(db)
        db.append(cl)
        clause_node.append(orig_idx)
        watches[cl[0]].append(cid)
        watches[cl[1]].append(cid)
        for lit in cl:
            activity[abs(lit)] += 0.1

    if init_activity:
        for v, a in init_activity.items():
            if 1 <= v <= n_vars:
                activity[v] += a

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

    def bump(v: int):
        nonlocal var_inc
        activity[v] += var_inc
        if activity[v] > 1e100:
            for k in range(1, n_vars + 1):
                activity[k] *= 1e-100
            var_inc *= 1e-100

    def analyze(confl_cid: int) -> Tuple[List[int], int, int]:
        dl = len(trail_lim)
        seen = [False] * (n_vars + 1)
        learnt: List[int] = [0]
        ants: List[int] = []
        counter = 0
        p = 0
        idx = len(trail) - 1
        cid: Optional[int] = confl_cid
        while True:
            assert cid is not None
            ants.append(clause_node[cid])
            cl = db[cid]
            start = 1 if p != 0 else 0
            for j in range(start, len(cl)):
                q = cl[j]
                v = abs(q)
                if not seen[v]:
                    if level[v] == 0:
                        if v in unit_node:
                            ants.append(unit_node[v])
                    else:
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
        nid = make_node(ants)
        if len(learnt) == 1:
            return learnt, 0, nid
        best_i = 1
        best_lv = level[abs(learnt[1])]
        for i in range(2, len(learnt)):
            lv = level[abs(learnt[i])]
            if lv > best_lv:
                best_lv = lv
                best_i = i
        learnt[1], learnt[best_i] = learnt[best_i], learnt[1]
        return learnt, best_lv, nid

    def build_dl0_conflict_node(confl_cid: int) -> int:
        ants = [clause_node[confl_cid]]
        for q in db[confl_cid]:
            qv = abs(q)
            if qv in unit_node:
                ants.append(unit_node[qv])
        return make_node(ants)

    confl0 = propagate()
    if confl0 is not None:
        bot = build_dl0_conflict_node(confl0)
        ax, st, dp = extract_dag(bot)
        return ProofSolveResult(
            "UNSAT", 0, 0, propagations, (time.perf_counter() - t0) * 1000.0,
            proof_core_axioms=ax, proof_steps=st, proof_depth=dp,
        )

    restart_idx = 1
    next_restart = restart_base * _luby(restart_idx)
    conflicts_since_restart = 0

    while True:
        if conflicts >= max_conflicts or (conflicts & 63 == 0 and time.perf_counter() - t0 > timeout_sec):
            return ProofSolveResult(
                "TIMEOUT", conflicts, decisions, propagations,
                (time.perf_counter() - t0) * 1000.0, None, learned_count,
            )

        best_v = 0
        best_act = -1.0
        for v in range(1, n_vars + 1):
            if val[v] == 0 and activity[v] > best_act:
                best_act = activity[v]
                best_v = v
        if best_v == 0:
            model = {v: (val[v] == 1) for v in range(1, n_vars + 1)}
            assert verify_model(clauses, model), "CDCL-Proof returned invalid SAT model!"
            return ProofSolveResult(
                "SAT", conflicts, decisions, propagations,
                (time.perf_counter() - t0) * 1000.0, model, learned_count,
            )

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
                bot = build_dl0_conflict_node(confl)
                ax, st, dp = extract_dag(bot)
                return ProofSolveResult(
                    "UNSAT", conflicts, decisions, propagations,
                    (time.perf_counter() - t0) * 1000.0, None, learned_count,
                    proof_core_axioms=ax, proof_steps=st, proof_depth=dp,
                )
            learnt, bt_dl, nid = analyze(confl)
            backtrack(bt_dl)
            if len(learnt) == 1:
                assign(learnt[0], 0, None, unode=nid)
            else:
                cid = len(db)
                db.append(learnt)
                clause_node.append(nid)
                watches[learnt[0]].append(cid)
                watches[learnt[1]].append(cid)
                learned_count += 1
                assign(learnt[0], bt_dl, cid)
            var_inc /= var_decay

        if conflicts_since_restart >= next_restart:
            backtrack(0)
            restart_idx += 1
            next_restart = restart_base * _luby(restart_idx)
            conflicts_since_restart = 0


# ============================================================================
# CORE 2: INCREMENTAL ASSUMPTION-BASED 2WL-CDCL (100% SOUND FOR SURGERY 4)
# ============================================================================

class IncrementalCDCL:
    """
    MiniSat-style incremental 2WL-CDCL supporting single-literal assumption probes:
    - Every learned clause is derived strictly from permanent clauses (never treating
      the assumption decision as an axiom), guaranteeing 100% soundness.
    - When `probe_assumption(lit, conflict_budget)` derives UNSAT under `lit`, it
      permanently asserts `(-lit)` at decision level 0 (or marks the whole formula UNSAT).
    """

    def __init__(self, n_vars: int, clauses: Sequence[Clause]):
        self.n_vars = n_vars
        self.orig_clauses = list(clauses)
        self.val = [0] * (n_vars + 1)
        self.level = [0] * (n_vars + 1)
        self.reason: List[Optional[int]] = [None] * (n_vars + 1)
        self.phase = [-1] * (n_vars + 1)
        self.activity = [0.0] * (n_vars + 1)
        self.var_inc = 1.0
        self.var_decay = 0.95
        self.db: List[List[int]] = []
        self.watches: Dict[int, List[int]] = defaultdict(list)
        self.trail: List[int] = []
        self.trail_lim: List[int] = []
        self.qhead = 0
        self.unsat = False
        self.total_conflicts = 0
        self.total_decisions = 0
        self.total_propagations = 0

        for c in clauses:
            cl = list(c)
            if len(cl) == 0:
                self.unsat = True
                return
            if len(cl) == 1:
                if not self._assign(cl[0], 0, None):
                    self.unsat = True
                    return
                continue
            cid = len(self.db)
            self.db.append(cl)
            self.watches[cl[0]].append(cid)
            self.watches[cl[1]].append(cid)
            for lit in cl:
                self.activity[abs(lit)] += 0.1

        if self._propagate() is not None:
            self.unsat = True

    def _lit_val(self, lit: int) -> int:
        v = self.val[abs(lit)]
        return v if lit > 0 else -v

    def _assign(self, lit: int, dl: int, reas: Optional[int]) -> bool:
        v = abs(lit)
        s = 1 if lit > 0 else -1
        if self.val[v] != 0:
            return self.val[v] == s
        self.val[v] = s
        self.level[v] = dl
        self.reason[v] = reas
        self.phase[v] = s
        self.trail.append(lit)
        return True

    def _backtrack(self, target_dl: int):
        while len(self.trail_lim) > target_dl:
            lim = self.trail_lim.pop()
            while len(self.trail) > lim:
                lit = self.trail.pop()
                v = abs(lit)
                self.val[v] = 0
                self.reason[v] = None
        self.qhead = len(self.trail)

    def _propagate(self) -> Optional[int]:
        dl = len(self.trail_lim)
        while self.qhead < len(self.trail):
            p = self.trail[self.qhead]
            self.qhead += 1
            self.total_propagations += 1
            false_lit = -p
            wlist = self.watches[false_lit]
            i = 0
            while i < len(wlist):
                cid = wlist[i]
                cl = self.db[cid]
                if cl[0] == false_lit:
                    cl[0], cl[1] = cl[1], cl[0]
                first = cl[0]
                if self._lit_val(first) == 1:
                    i += 1
                    continue
                found = False
                for k in range(2, len(cl)):
                    if self._lit_val(cl[k]) != -1:
                        cl[1], cl[k] = cl[k], cl[1]
                        self.watches[cl[1]].append(cid)
                        wlist[i] = wlist[-1]
                        wlist.pop()
                        found = True
                        break
                if found:
                    continue
                if self._lit_val(first) == -1:
                    return cid
                self._assign(first, dl, cid)
                i += 1
        return None

    def _bump(self, v: int):
        self.activity[v] += self.var_inc
        if self.activity[v] > 1e100:
            for k in range(1, self.n_vars + 1):
                self.activity[k] *= 1e-100
            self.var_inc *= 1e-100

    def _analyze(self, confl_cid: int) -> Tuple[List[int], int]:
        dl = len(self.trail_lim)
        seen = [False] * (self.n_vars + 1)
        learnt: List[int] = [0]
        counter = 0
        p = 0
        idx = len(self.trail) - 1
        cid: Optional[int] = confl_cid
        while True:
            assert cid is not None
            cl = self.db[cid]
            start = 1 if p != 0 else 0
            for j in range(start, len(cl)):
                q = cl[j]
                v = abs(q)
                if not seen[v] and self.level[v] > 0:
                    seen[v] = True
                    self._bump(v)
                    if self.level[v] == dl:
                        counter += 1
                    else:
                        learnt.append(q)
            while True:
                p = self.trail[idx]
                idx -= 1
                if seen[abs(p)]:
                    break
            seen[abs(p)] = False
            counter -= 1
            if counter == 0:
                break
            cid = self.reason[abs(p)]
        learnt[0] = -p
        if len(learnt) == 1:
            return learnt, 0
        best_i = 1
        best_lv = self.level[abs(learnt[1])]
        for i in range(2, len(learnt)):
            lv = self.level[abs(learnt[i])]
            if lv > best_lv:
                best_lv = lv
                best_i = i
        learnt[1], learnt[best_i] = learnt[best_i], learnt[1]
        return learnt, best_lv

    def probe_assumption(
        self, assump_lit: int, conflict_budget: int
    ) -> Tuple[str, Optional[Dict[int, bool]]]:
        """
        Test whether `Phi U {assump_lit}` is UNSAT within `conflict_budget` conflicts.
        Returns:
          - ("GLOBAL_UNSAT", None) if Phi itself became UNSAT at dl=0
          - ("PEELED", None) if `assump_lit` was refuted -> `(-assump_lit)` permanently learned at dl=0!
          - ("ALREADY_FIXED", None) if `assump_lit` was already falsified at dl=0
          - ("SAT", model) if a verified SAT model of Phi was found!
          - ("BUDGET", None) if conflict_budget was reached (all learned clauses preserved safely)
        """
        if self.unsat:
            return "GLOBAL_UNSAT", None
        self._backtrack(0)
        lv = self._lit_val(assump_lit)
        if lv == -1:
            return "ALREADY_FIXED", None
        if lv == 1:
            # Already implied true at dl=0; cannot refute it
            return "BUDGET", None

        # Decide assump_lit at decision level 1
        self.trail_lim.append(len(self.trail))
        self._assign(assump_lit, 1, None)
        probe_confl = 0

        while True:
            confl = self._propagate()
            if confl is None:
                # If we backtracked to dl=0 (meaning -assump_lit was learned at dl=0!), done!
                if len(self.trail_lim) == 0:
                    if self._lit_val(assump_lit) == -1:
                        return "PEELED", None
                    # Re-assert assumption if we restarted/backtracked without refuting it
                    self.trail_lim.append(len(self.trail))
                    self._assign(assump_lit, 1, None)
                    continue

                # Check if all variables assigned -> verified SAT model!
                best_v = 0
                best_act = -1.0
                for v in range(1, self.n_vars + 1):
                    if self.val[v] == 0 and self.activity[v] > best_act:
                        best_act = self.activity[v]
                        best_v = v
                if best_v == 0:
                    model = {v: (self.val[v] == 1) for v in range(1, self.n_vars + 1)}
                    assert verify_model(self.orig_clauses, model), "IncrementalCDCL SAT model invalid!"
                    self._backtrack(0)
                    return "SAT", model

                if probe_confl >= conflict_budget:
                    self._backtrack(0)
                    return "BUDGET", None

                self.total_decisions += 1
                self.trail_lim.append(len(self.trail))
                lit = best_v if self.phase[best_v] > 0 else -best_v
                self._assign(lit, len(self.trail_lim), None)
                continue

            # Conflict!
            self.total_conflicts += 1
            probe_confl += 1
            if len(self.trail_lim) == 0:
                self.unsat = True
                return "GLOBAL_UNSAT", None

            learnt, bt_dl = self._analyze(confl)
            self._backtrack(bt_dl)
            if len(learnt) == 1:
                if not self._assign(learnt[0], 0, None):
                    self.unsat = True
                    return "GLOBAL_UNSAT", None
                # Propagate at dl=0 immediately!
                if self._propagate() is not None:
                    self.unsat = True
                    return "GLOBAL_UNSAT", None
                if self._lit_val(assump_lit) == -1:
                    return "PEELED", None
            else:
                cid = len(self.db)
                self.db.append(learnt)
                self.watches[learnt[0]].append(cid)
                self.watches[learnt[1]].append(cid)
                self._assign(learnt[0], bt_dl, cid)
            self.var_inc /= self.var_decay

    def solve_remaining(
        self, max_conflicts: int = 200000, timeout_sec: float = 20.0, restart_base: int = 100
    ) -> Tuple[str, Optional[Dict[int, bool]]]:
        t0 = time.perf_counter()
        if self.unsat:
            return "UNSAT", None
        self._backtrack(0)
        if self._propagate() is not None:
            self.unsat = True
            return "UNSAT", None

        restart_idx = 1
        next_restart = restart_base * _luby(restart_idx)
        since_restart = 0

        while True:
            if self.total_conflicts >= max_conflicts or (
                self.total_conflicts & 63 == 0 and time.perf_counter() - t0 > timeout_sec
            ):
                return "TIMEOUT", None

            best_v = 0
            best_act = -1.0
            for v in range(1, self.n_vars + 1):
                if self.val[v] == 0 and self.activity[v] > best_act:
                    best_act = self.activity[v]
                    best_v = v
            if best_v == 0:
                model = {v: (self.val[v] == 1) for v in range(1, self.n_vars + 1)}
                assert verify_model(self.orig_clauses, model), "IncrementalCDCL final SAT invalid!"
                return "SAT", model

            self.total_decisions += 1
            self.trail_lim.append(len(self.trail))
            lit = best_v if self.phase[best_v] > 0 else -best_v
            self._assign(lit, len(self.trail_lim), None)

            while True:
                confl = self._propagate()
                if confl is None:
                    break
                self.total_conflicts += 1
                since_restart += 1
                if len(self.trail_lim) == 0:
                    self.unsat = True
                    return "UNSAT", None
                learnt, bt_dl = self._analyze(confl)
                self._backtrack(bt_dl)
                if len(learnt) == 1:
                    if not self._assign(learnt[0], 0, None):
                        self.unsat = True
                        return "UNSAT", None
                else:
                    cid = len(self.db)
                    self.db.append(learnt)
                    self.watches[learnt[0]].append(cid)
                    self.watches[learnt[1]].append(cid)
                    self._assign(learnt[0], bt_dl, cid)
                self.var_inc /= self.var_decay

            if since_restart >= next_restart:
                self._backtrack(0)
                restart_idx += 1
                next_restart = restart_base * _luby(restart_idx)
                since_restart = 0


# ============================================================================
# CORE 3: EXACT #SAT COUNTER (DPLL + CONNECTED COMPONENTS + MEMOIZATION)
# ============================================================================

def count_sat_dpll_cached(n_vars: int, clauses: Sequence[Clause]) -> int:
    """
    Exact #SAT counter via DPLL with Unit Propagation, Connected-Component
    Decomposition, and Component Memoization.
    """
    memo: Dict[Tuple[int, Tuple[Tuple[int, ...], ...]], int] = {}

    def simplify_and_up(cls: List[Tuple[int, ...]], forced: Dict[int, bool]) -> Optional[List[Tuple[int, ...]]]:
        cur = list(cls)
        assign = dict(forced)
        while True:
            new_cls: List[Tuple[int, ...]] = []
            new_units: Dict[int, bool] = {}
            for c in cur:
                sat = False
                rem = []
                for lit in c:
                    v = abs(lit)
                    if v in assign:
                        if (lit > 0 and assign[v]) or (lit < 0 and not assign[v]):
                            sat = True
                            break
                    else:
                        rem.append(lit)
                if sat:
                    continue
                if not rem:
                    return None
                if len(rem) == 1:
                    u = rem[0]
                    uv = abs(u)
                    ub = u > 0
                    if uv in assign:
                        if assign[uv] != ub:
                            return None
                    elif uv in new_units:
                        if new_units[uv] != ub:
                            return None
                    else:
                        new_units[uv] = ub
                else:
                    new_cls.append(tuple(rem))
            if not new_units:
                return new_cls
            assign.update(new_units)
            cur = new_cls

    def solve_comp(active_vars: Set[int], cls: List[Tuple[int, ...]]) -> int:
        if not cls:
            return 1 << len(active_vars)
        # Connected components on remaining clauses
        adj: Dict[int, List[int]] = defaultdict(list)
        v_in_cls: Set[int] = set()
        for ci, c in enumerate(cls):
            vs = [abs(l) for l in c]
            for v in vs:
                v_in_cls.add(v)
                adj[v].append(ci)
        free_vars = len(active_vars) - len(v_in_cls)
        mult = 1 << free_vars if free_vars > 0 else 1

        # Partition clauses into connected components
        visited_v: Set[int] = set()
        total = mult
        for start_v in v_in_cls:
            if start_v in visited_v:
                continue
            comp_v: Set[int] = {start_v}
            comp_ci: Set[int] = set()
            q = deque([start_v])
            visited_v.add(start_v)
            while q:
                u = q.popleft()
                for ci in adj[u]:
                    if ci not in comp_ci:
                        comp_ci.add(ci)
                        for lit in cls[ci]:
                            w = abs(lit)
                            if w not in visited_v:
                                visited_v.add(w)
                                comp_v.add(w)
                                q.append(w)
            comp_cls = sorted(set(cls[ci] for ci in comp_ci))
            key = (len(comp_v), tuple(comp_cls))
            if key in memo:
                cnt = memo[key]
            else:
                cnt = branch_comp(comp_v, comp_cls)
                memo[key] = cnt
            if cnt == 0:
                return 0
            total *= cnt
        return total

    def branch_comp(comp_v: Set[int], comp_cls: List[Tuple[int, ...]]) -> int:
        # Pick variable with max weighted occurrence (favoring 2-clauses)
        score: Dict[int, float] = defaultdict(float)
        for c in comp_cls:
            w = 4.0 if len(c) == 2 else 1.0
            for lit in c:
                score[abs(lit)] += w
        v = max(comp_v, key=lambda x: score[x])
        rem_v = comp_v - {v}
        ans = 0
        for val_b in (True, False):
            # Track assigned vars during UP
            sub_cls = list(comp_cls)
            assign = {v: val_b}
            ok = True
            while True:
                next_cls: List[Tuple[int, ...]] = []
                new_u: Dict[int, bool] = {}
                for c in sub_cls:
                    sat = False
                    rem = []
                    for lit in c:
                        av = abs(lit)
                        if av in assign:
                            if (lit > 0 and assign[av]) or (lit < 0 and not assign[av]):
                                sat = True
                                break
                        else:
                            rem.append(lit)
                    if sat:
                        continue
                    if not rem:
                        ok = False
                        break
                    if len(rem) == 1:
                        u = rem[0]
                        uv, ub = abs(u), u > 0
                        if uv in assign:
                            if assign[uv] != ub:
                                ok = False
                                break
                        elif uv in new_u:
                            if new_u[uv] != ub:
                                ok = False
                                break
                        else:
                            new_u[uv] = ub
                    else:
                        next_cls.append(tuple(rem))
                if not ok:
                    break
                if not new_u:
                    sub_cls = next_cls
                    break
                assign.update(new_u)
                sub_cls = next_cls
            if ok:
                rem_after = comp_v - set(assign.keys())
                ans += solve_comp(rem_after, sub_cls)
        return ans

    # Initial UP
    init_assign: Dict[int, bool] = {}
    init_cls = list(clauses)
    while True:
        nxt = []
        new_u: Dict[int, bool] = {}
        for c in init_cls:
            sat = False
            rem = []
            for lit in c:
                v = abs(lit)
                if v in init_assign:
                    if (lit > 0 and init_assign[v]) or (lit < 0 and not init_assign[v]):
                        sat = True
                        break
                else:
                    rem.append(lit)
            if sat:
                continue
            if not rem:
                return 0
            if len(rem) == 1:
                u = rem[0]
                uv, ub = abs(u), u > 0
                if uv in init_assign:
                    if init_assign[uv] != ub:
                        return 0
                elif uv in new_u:
                    if new_u[uv] != ub:
                        return 0
                else:
                    new_u[uv] = ub
            else:
                nxt.append(tuple(rem))
        if not new_u:
            init_cls = nxt
            break
        init_assign.update(new_u)
        init_cls = nxt

    rem_vars = set(range(1, n_vars + 1)) - set(init_assign.keys())
    return solve_comp(rem_vars, init_cls)


# ============================================================================
# CORE 4: SOLUTIONS, CLUSTERS, EXACT BACKBONE, CRITICAL CLAUSES, MUS
# ============================================================================

def enumerate_solutions_cdcl(
    n_vars: int, clauses: Sequence[Clause], cap: int = 1000
) -> Tuple[List[Tuple[int, ...]], bool]:
    """Enumerate SAT solutions via CDCL + blocking clauses. Returns (sols, is_exact)."""
    cls = list(clauses)
    sols: List[Tuple[int, ...]] = []
    while len(sols) < cap:
        r = solve_cdcl_2wl(n_vars, cls)
        if r.status != "SAT":
            return sols, True
        assert r.model is not None
        m = r.model
        sol = tuple(1 if m[v] else 0 for v in range(1, n_vars + 1))
        sols.append(sol)
        block = tuple(-v if m[v] else v for v in range(1, n_vars + 1))
        cls.append(block)
    # Check if there is at least one more
    r = solve_cdcl_2wl(n_vars, cls)
    return sols, (r.status != "SAT")


def solution_clusters_and_diameter(
    sols: Sequence[Tuple[int, ...]], max_dh: int = 2
) -> Tuple[int, int, int]:
    """Return (clusters_dh_le_2, clusters_dh_le_1, max_pairwise_dh)."""
    k = len(sols)
    if k == 0:
        return 0, 0, 0
    if k == 1:
        return 1, 1, 0

    def count_components(thresh: int) -> int:
        parent = list(range(k))
        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for i in range(k):
            si = sols[i]
            for j in range(i + 1, k):
                sj = sols[j]
                dh = 0
                for a, b in zip(si, sj):
                    if a != b:
                        dh += 1
                        if dh > thresh:
                            break
                if dh <= thresh:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[ri] = rj
        return len({find(i) for i in range(k)})

    max_dh_seen = 0
    for i in range(k):
        si = sols[i]
        for j in range(i + 1, k):
            sj = sols[j]
            dh = sum(1 for a, b in zip(si, sj) if a != b)
            if dh > max_dh_seen:
                max_dh_seen = dh

    return count_components(max_dh), count_components(1), max_dh_seen


def exact_backbone(
    n_vars: int, clauses: Sequence[Clause], sols: Optional[Sequence[Tuple[int, ...]]] = None, is_exact_sols: bool = False
) -> Dict[int, int]:
    """Compute the 100% exact backbone {var: 0|1} of a SAT formula."""
    if sols and is_exact_sols:
        bb: Dict[int, int] = {}
        for v in range(1, n_vars + 1):
            idx = v - 1
            val0 = sols[0][idx]
            if all(s[idx] == val0 for s in sols):
                bb[v] = val0
        return bb

    if sols:
        cand = {}
        for v in range(1, n_vars + 1):
            idx = v - 1
            val0 = sols[0][idx]
            if all(s[idx] == val0 for s in sols):
                cand[v] = val0
    else:
        r = solve_cdcl_2wl(n_vars, clauses)
        assert r.status == "SAT" and r.model is not None
        cand = {v: (1 if r.model[v] else 0) for v in range(1, n_vars + 1)}

    bb = {}
    base = list(clauses)
    for v in range(1, n_vars + 1):
        if v not in cand:
            continue
        val = cand[v]
        neg_lit = -v if val == 1 else v
        r = solve_cdcl_2wl(n_vars, base + [(neg_lit,)])
        if r.status == "UNSAT":
            bb[v] = val
        elif r.status == "SAT":
            assert r.model is not None
            for u in list(cand.keys()):
                if (1 if r.model[u] else 0) != cand[u]:
                    del cand[u]
    return bb


def find_critical_clauses(n_vars: int, clauses: Sequence[Clause]) -> List[int]:
    """
    Find ALL critical clause indices (removing c makes formula SAT) exactly.
    Uses proof-core pruning first (100% exact: non-core clauses cannot be critical!).
    """
    pr = solve_cdcl_proof(n_vars, clauses)
    if pr.status != "UNSAT":
        return []
    crits: List[int] = []
    for idx in sorted(pr.proof_core_axioms):
        sub = list(clauses[:idx]) + list(clauses[idx + 1 :])
        if solve_cdcl_2wl(n_vars, sub).status == "SAT":
            crits.append(idx)
    return crits


def extract_mus(n_vars: int, clauses: Sequence[Clause], rng_seed: int = 0) -> List[Clause]:
    """Extract an exact Minimally Unsatisfiable Subset (MUS), starting from proof core."""
    pr = solve_cdcl_proof(n_vars, clauses)
    assert pr.status == "UNSAT"
    cur = [clauses[i] for i in sorted(pr.proof_core_axioms)]
    if rng_seed:
        rng = random.Random(rng_seed)
        rng.shuffle(cur)
    i = 0
    while i < len(cur):
        sub = cur[:i] + cur[i + 1 :]
        if solve_cdcl_2wl(n_vars, sub).status == "UNSAT":
            cur = sub
        else:
            i += 1
    return cur


# ============================================================================
# CORE 5: M04_REFRACTORY (SAT FINDER & LANDSCAPE PROBE) + METROPOLIS MCMC
# ============================================================================

def run_m04_sat(
    clauses: Sequence[Clause],
    max_flips: int = 2500,
    seed: int = 42,
    max_time_sec: float = 0.05,
    track_stats: bool = False,
) -> Tuple[bool, Optional[Dict[int, bool]], int, Dict[str, Any]]:
    """
    Track 23 M04_RefractoryApoptosis.
    If track_stats=True, also returns best_unsat_indices (clauses violated at min energy)
    and per-clause violation counts.
    """
    t0 = time.perf_counter()
    m = len(clauses)
    if m == 0:
        return True, {}, 0, {}
    active_vars = sorted({abs(l) for c in clauses for l in c})
    n = len(active_vars)
    v2i = {v: i for i, v in enumerate(active_vars)}
    rng = random.Random(seed)

    occ: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    cl_loc: List[List[Tuple[int, int]]] = []
    for ci, c in enumerate(clauses):
        loc = []
        for l in c:
            vi = v2i[abs(l)]
            sgn = 1 if l > 0 else -1
            loc.append((vi, sgn))
            occ[vi].append((ci, sgn))
        cl_loc.append(loc)

    assign = [rng.randint(0, 1) for _ in range(n)]
    sat_cnt = [0] * m
    unsat: List[int] = []
    pos_u = [-1] * m
    for ci, loc in enumerate(cl_loc):
        sc = 0
        for vi, sgn in loc:
            if (sgn == 1 and assign[vi] == 1) or (sgn == -1 and assign[vi] == 0):
                sc += 1
        sat_cnt[ci] = sc
        if sc == 0:
            pos_u[ci] = len(unsat)
            unsat.append(ci)

    ref_until = [0] * n
    cw = [1.0] * m
    tau_ref = max(3, n // 7)

    best_e = len(unsat)
    best_unsat = list(unsat)
    cl_viol = [0] * m if track_stats else []

    def flip_v(vi: int):
        ov = assign[vi]
        assign[vi] = 1 - ov
        for ci, sgn in occ[vi]:
            was = (sgn == 1 and ov == 1) or (sgn == -1 and ov == 0)
            if was:
                sat_cnt[ci] -= 1
                if sat_cnt[ci] == 0:
                    pos_u[ci] = len(unsat)
                    unsat.append(ci)
            else:
                if sat_cnt[ci] == 0:
                    p = pos_u[ci]
                    last = unsat.pop()
                    if p < len(unsat):
                        unsat[p] = last
                        pos_u[last] = p
                    pos_u[ci] = -1
                sat_cnt[ci] += 1

    for fl in range(max_flips):
        nu = len(unsat)
        if nu == 0:
            model = {active_vars[i]: bool(assign[i]) for i in range(n)}
            return True, model, fl, {"best_e": 0, "best_unsat": [], "cl_viol": cl_viol}
        if nu < best_e:
            best_e = nu
            best_unsat = list(unsat)
        if (fl & 255) == 255 and (time.perf_counter() - t0) > max_time_sec:
            break

        ci = unsat[rng.randrange(nu)]
        if nu > 2:
            for _ in range(2):
                cand = unsat[rng.randrange(nu)]
                if cw[cand] > cw[ci]:
                    ci = cand
        if track_stats:
            cl_viol[ci] += 1
        cw[ci] += 1.0
        if cw[ci] > 18.0:
            cw[ci] = 1.0

        loc = cl_loc[ci]
        best_v = -1
        best_sc = 1e18
        fallback_v = -1
        fallback_sc = 1e18
        for vi, _ in loc:
            cur = assign[vi]
            wbrk = 0.0
            for cj, sgn in occ[vi]:
                if sat_cnt[cj] == 1 and ((sgn == 1 and cur == 1) or (sgn == -1 and cur == 0)):
                    wbrk += cw[cj]
            if wbrk < fallback_sc:
                fallback_sc = wbrk
                fallback_v = vi
            if fl >= ref_until[vi] and wbrk < best_sc:
                best_sc = wbrk
                best_v = vi

        if best_v == -1:
            chosen = fallback_v
        elif best_sc == 0.0:
            chosen = best_v
        elif rng.random() < 0.25:
            non_ref = [vi for vi, _ in loc if fl >= ref_until[vi]]
            chosen = non_ref[rng.randrange(len(non_ref))] if non_ref else fallback_v
        else:
            chosen = best_v

        flip_v(chosen)
        ref_until[chosen] = fl + tau_ref

    return False, None, max_flips, {"best_e": best_e, "best_unsat": best_unsat, "cl_viol": cl_viol}


def run_gibbs_mcmc_probe(
    n_vars: int,
    clauses: Sequence[Clause],
    beta_temp: float = 3.0,
    n_chains: int = 8,
    burnin_sweeps: int = 120,
    sample_sweeps: int = 350,
    seed: int = 123,
) -> Dict[str, Any]:
    """
    Exact Metropolis/Glauber MCMC sampling of P(x) ~ exp(-beta_temp * E(x)).
    Never terminates on E=0, giving an apples-to-apples stationary thermodynamic
    comparison between 1-clause twins (Phi^-, Phi).
    """
    m = len(clauses)
    occ: List[List[Tuple[int, int]]] = [[] for _ in range(n_vars)]
    cl_loc: List[List[Tuple[int, int]]] = []
    for ci, c in enumerate(clauses):
        loc = []
        for l in c:
            vi = abs(l) - 1
            sgn = 1 if l > 0 else -1
            loc.append((vi, sgn))
            occ[vi].append((ci, sgn))
        cl_loc.append(loc)

    var_ones = [0] * n_vars
    cl_unsat_cnt = [0] * m
    total_e = 0
    e_min = m
    total_samples = 0
    flips_per_var = [0] * n_vars

    exp_cache = [math.exp(-beta_temp * d) for d in range(1, 32)]

    for ch in range(n_chains):
        rng = random.Random(seed + ch * 9973)
        assign = [rng.randint(0, 1) for _ in range(n_vars)]
        sat_cnt = [0] * m
        cur_e = 0
        for ci, loc in enumerate(cl_loc):
            sc = 0
            for vi, sgn in loc:
                if (sgn == 1 and assign[vi] == 1) or (sgn == -1 and assign[vi] == 0):
                    sc += 1
            sat_cnt[ci] = sc
            if sc == 0:
                cur_e += 1

        total_sweeps = burnin_sweeps + sample_sweeps
        for sw in range(total_sweeps):
            for _ in range(n_vars):
                vi = rng.randrange(n_vars)
                cur = assign[vi]
                dE = 0
                for ci, sgn in occ[vi]:
                    was = (sgn == 1 and cur == 1) or (sgn == -1 and cur == 0)
                    if was:
                        if sat_cnt[ci] == 1:
                            dE += 1
                    else:
                        if sat_cnt[ci] == 0:
                            dE -= 1
                accept = dE <= 0 or rng.random() < (exp_cache[dE - 1] if dE <= 31 else math.exp(-beta_temp * dE))
                if accept:
                    assign[vi] = 1 - cur
                    cur_e += dE
                    if sw >= burnin_sweeps:
                        flips_per_var[vi] += 1
                    for ci, sgn in occ[vi]:
                        was = (sgn == 1 and cur == 1) or (sgn == -1 and cur == 0)
                        if was:
                            sat_cnt[ci] -= 1
                        else:
                            sat_cnt[ci] += 1
            if sw >= burnin_sweeps:
                total_samples += 1
                total_e += cur_e
                if cur_e < e_min:
                    e_min = cur_e
                for vi in range(n_vars):
                    var_ones[vi] += assign[vi]
                for ci in range(m):
                    if sat_cnt[ci] == 0:
                        cl_unsat_cnt[ci] += 1

    marg = [var_ones[v] / total_samples for v in range(n_vars)]
    ent = []
    for p in marg:
        if p <= 1e-12 or p >= 1.0 - 1e-12:
            ent.append(0.0)
        else:
            ent.append(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)))
    cl_viol = [cl_unsat_cnt[ci] / total_samples for ci in range(m)]
    flip_rate = [flips_per_var[v] / total_samples for v in range(n_vars)]
    return {
        "mean_e": total_e / total_samples,
        "e_min": e_min,
        "marg": marg,
        "ent": ent,
        "mean_ent": sum(ent) / n_vars,
        "cl_viol": cl_viol,
        "flip_rate": flip_rate,
    }


def run_coupled_m04_divergence(
    n_vars: int, phi_m: Sequence[Clause], c_star: Clause, n_runs: int = 12, max_flips: int = 600, seed: int = 777
) -> Dict[str, Any]:
    """
    Run M04_Refractory with IDENTICAL initial state and RNG stream on Phi^- vs Phi = Phi^- U {c*}
    to measure exact shockwave divergence time, Hamming separation, and SAT-hit rate.
    """
    phi_p = list(phi_m) + [c_star]

    def init_state(cls: Sequence[Clause], init_assign: List[int]):
        m = len(cls)
        occ: List[List[Tuple[int, int]]] = [[] for _ in range(n_vars)]
        cl_loc: List[List[Tuple[int, int]]] = []
        for ci, c in enumerate(cls):
            loc = []
            for l in c:
                vi = abs(l) - 1
                sgn = 1 if l > 0 else -1
                loc.append((vi, sgn))
                occ[vi].append((ci, sgn))
            cl_loc.append(loc)
        assign = list(init_assign)
        sat_cnt = [0] * m
        unsat: List[int] = []
        pos_u = [-1] * m
        for ci, loc in enumerate(cl_loc):
            sc = sum(1 for vi, sgn in loc if (sgn == 1 and assign[vi] == 1) or (sgn == -1 and assign[vi] == 0))
            sat_cnt[ci] = sc
            if sc == 0:
                pos_u[ci] = len(unsat)
                unsat.append(ci)
        return occ, cl_loc, assign, sat_cnt, unsat, pos_u, [0] * n_vars, [1.0] * m

    def step_m04(state, fl: int, tau_ref: int, rng: random.Random):
        occ, cl_loc, assign, sat_cnt, unsat, pos_u, ref_until, cw = state
        nu = len(unsat)
        if nu == 0:
            return False, -1
        ci = unsat[rng.randrange(nu)]
        if nu > 2:
            for _ in range(2):
                cand = unsat[rng.randrange(nu)]
                if cw[cand] > cw[ci]:
                    ci = cand
        cw[ci] += 1.0
        if cw[ci] > 18.0:
            cw[ci] = 1.0
        loc = cl_loc[ci]
        best_v, best_sc = -1, 1e18
        fb_v, fb_sc = -1, 1e18
        for vi, _ in loc:
            cur = assign[vi]
            wbrk = 0.0
            for cj, sgn in occ[vi]:
                if sat_cnt[cj] == 1 and ((sgn == 1 and cur == 1) or (sgn == -1 and cur == 0)):
                    wbrk += cw[cj]
            if wbrk < fb_sc:
                fb_sc, fb_v = wbrk, vi
            if fl >= ref_until[vi] and wbrk < best_sc:
                best_sc, best_v = wbrk, vi
        if best_v == -1:
            chosen = fb_v
        elif best_sc == 0.0:
            chosen = best_v
        elif rng.random() < 0.25:
            non_ref = [vi for vi, _ in loc if fl >= ref_until[vi]]
            chosen = non_ref[rng.randrange(len(non_ref))] if non_ref else fb_v
        else:
            chosen = best_v
        ov = assign[chosen]
        assign[chosen] = 1 - ov
        for cj, sgn in occ[chosen]:
            was = (sgn == 1 and ov == 1) or (sgn == -1 and ov == 0)
            if was:
                sat_cnt[cj] -= 1
                if sat_cnt[cj] == 0:
                    pos_u[cj] = len(unsat)
                    unsat.append(cj)
            else:
                if sat_cnt[cj] == 0:
                    p = pos_u[cj]
                    last = unsat.pop()
                    if p < len(unsat):
                        unsat[p] = last
                        pos_u[last] = p
                    pos_u[cj] = -1
                sat_cnt[cj] += 1
        ref_until[chosen] = fl + tau_ref
        return True, chosen

    tau_ref = max(3, n_vars // 7)
    div_times = []
    sat_hits_m = 0
    dh_at = {10: [], 50: [], 200: [], 500: []}
    emin_m, emin_p = [], []
    # Also measure per-clause violation counts on Phi^- vs Phi (shared clauses 0..m-1)
    m_shared = len(phi_m)
    viol_m = [0] * m_shared
    viol_p = [0] * m_shared
    cstar_viol = 0
    total_steps_m = 0
    total_steps_p = 0

    for r in range(n_runs):
        rng_init = random.Random(seed + r * 313)
        init_a = [rng_init.randint(0, 1) for _ in range(n_vars)]
        st_m = init_state(phi_m, init_a)
        st_p = init_state(phi_p, init_a)
        rng_m = random.Random(seed + r * 991 + 17)
        rng_p = random.Random(seed + r * 991 + 17)

        first_div = max_flips
        hit_m = False
        best_em = len(st_m[4])
        best_ep = len(st_p[4])
        for fl in range(max_flips):
            if len(st_m[4]) == 0 and not hit_m:
                hit_m = True
                sat_hits_m += 1
            if len(st_m[4]) < best_em:
                best_em = len(st_m[4])
            if len(st_p[4]) < best_ep:
                best_ep = len(st_p[4])

            if not hit_m:
                total_steps_m += 1
                for ci in st_m[4]:
                    viol_m[ci] += 1
                step_m04(st_m, fl, tau_ref, rng_m)
            total_steps_p += 1
            for ci in st_p[4]:
                if ci < m_shared:
                    viol_p[ci] += 1
                else:
                    cstar_viol += 1
            step_m04(st_p, fl, tau_ref, rng_p)

            dh = sum(1 for a, b in zip(st_m[2], st_p[2]) if a != b)
            if dh > 0 and first_div == max_flips:
                first_div = fl + 1
            if (fl + 1) in dh_at:
                dh_at[fl + 1].append(dh / n_vars)

        div_times.append(first_div)
        emin_m.append(best_em)
        emin_p.append(best_ep)

    return {
        "sat_hit_rate_phi_m": sat_hits_m / n_runs,
        "mean_first_div_flip": statistics.mean(div_times),
        "mean_emin_m": statistics.mean(emin_m),
        "mean_emin_p": statistics.mean(emin_p),
        "mean_dh_frac": {k: statistics.mean(v) for k, v in dh_at.items()},
        "viol_rate_m": [x / max(1, total_steps_m) for x in viol_m],
        "viol_rate_p": [x / max(1, total_steps_p) for x in viol_p],
        "cstar_viol_rate": cstar_viol / max(1, total_steps_p),
    }


# ============================================================================
# CORE 6: PURE-PYTHON JACOBI SYMMETRIC EIGENSOLVER + GRAPH DISTANCES + UP
# ============================================================================

def jacobi_eigen(mat: List[List[float]], max_sweeps: int = 80, tol: float = 1e-10) -> Tuple[List[float], List[List[float]]]:
    """Symmetric matrix eigenvalues & eigenvectors (sorted descending by eigenvalue)."""
    n = len(mat)
    a = [list(row) for row in mat]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
                if abs(apq) < tol:
                    continue
                diff = a[q][q] - a[p][p]
                if abs(apq) < abs(diff) * 1e-30:
                    t = apq / diff
                else:
                    phi = diff / (2.0 * apq)
                    t = 1.0 / (abs(phi) + math.sqrt(phi * phi + 1.0))
                    if phi < 0.0:
                        t = -t
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                tau = s / (1.0 + c)
                a[p][p] -= t * apq
                a[q][q] += t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for r in range(n):
                    if r != p and r != q:
                        arp = a[r][p]
                        arq = a[r][q]
                        a[r][p] = a[p][r] = arp - s * (arq + tau * arp)
                        a[r][q] = a[q][r] = arq + s * (arp - tau * arq)
                    vrp = v[r][p]
                    vrq = v[r][q]
                    v[r][p] = vrp - s * (vrq + tau * vrp)
                    v[r][q] = vrq + s * (vrp - tau * vrq)
        if max_off < tol:
            break
    evals = [a[i][i] for i in range(n)]
    order = sorted(range(n), key=lambda i: evals[i], reverse=True)
    evals_s = [evals[i] for i in order]
    evecs_s = [[v[r][i] for r in range(n)] for i in order]
    return evals_s, evecs_s


def bfs_var_distances(n_vars: int, clauses: Sequence[Clause], seed_vars: Iterable[int]) -> Dict[int, int]:
    adj: Dict[int, Set[int]] = defaultdict(set)
    for c in clauses:
        vs = [abs(l) for l in c]
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                adj[vs[i]].add(vs[j])
                adj[vs[j]].add(vs[i])
    dist: Dict[int, int] = {}
    q: deque[int] = deque()
    for v in seed_vars:
        if v not in dist:
            dist[v] = 0
            q.append(v)
    while q:
        u = q.popleft()
        for w in adj[u]:
            if w not in dist:
                dist[w] = dist[u] + 1
                q.append(w)
    for v in range(1, n_vars + 1):
        if v not in dist:
            dist[v] = 99
    return dist


def up_cascade_size(n_vars: int, clauses: Sequence[Clause], init_lits: Sequence[int]) -> Tuple[int, bool]:
    """Run pure unit propagation from init_lits; return (num_assigned, conflict_bool)."""
    val = [0] * (n_vars + 1)
    q: deque[int] = deque()
    for lit in init_lits:
        v = abs(lit)
        s = 1 if lit > 0 else -1
        if val[v] != 0:
            if val[v] != s:
                return len(q), True
        else:
            val[v] = s
            q.append(lit)
    # Build literal->clauses index
    occ: Dict[int, List[int]] = defaultdict(list)
    for ci, c in enumerate(clauses):
        for l in c:
            occ[l].append(ci)
    assigned = len(q)
    while q:
        p = q.popleft()
        for ci in occ[-p]:
            c = clauses[ci]
            sat = False
            unass = 0
            last_u = 0
            for l in c:
                lv = val[abs(l)]
                if (l > 0 and lv == 1) or (l < 0 and lv == -1):
                    sat = True
                    break
                if lv == 0:
                    unass += 1
                    last_u = l
            if sat:
                continue
            if unass == 0:
                return assigned, True
            if unass == 1:
                v = abs(last_u)
                s = 1 if last_u > 0 else -1
                if val[v] == 0:
                    val[v] = s
                    assigned += 1
                    q.append(last_u)
                elif val[v] != s:
                    return assigned, True
    return assigned, False


# ============================================================================
# COLLECT TWIN INSTANCES (CRITICAL DIAMOND-UNSAT)
# ============================================================================

def collect_critical_diamond_twins(
    n: int, target_count: int, seed_start: int
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Generate Diamond-3SAT (d+=d-=6, |Aut|=1) instances, keep UNSAT instances
    that have >= 1 exact critical clause c* (Phi \\ {c*} is SAT), and record census stats.
    """
    twins: List[Dict[str, Any]] = []
    sat_seen = 0
    unsat_seen = 0
    unsat_with_crit = 0
    crit_counts_all: List[int] = []
    sd = seed_start
    while len(twins) < target_count:
        res = generate_diamond_3sat(n, sd, d=6, require_trivial_aut=True)
        sd += 1
        if res is None:
            continue
        nv, cls = res
        r = solve_cdcl_2wl(nv, cls)
        if r.status == "SAT":
            sat_seen += 1
            continue
        if r.status != "UNSAT":
            continue
        unsat_seen += 1
        crits = find_critical_clauses(nv, cls)
        crit_counts_all.append(len(crits))
        if crits:
            unsat_with_crit += 1
            # Choose first critical clause deterministically (or random with seed)
            c_idx = crits[0]
            c_star = cls[c_idx]
            phi_m = cls[:c_idx] + cls[c_idx + 1 :]
            twins.append({
                "n": nv,
                "seed": sd - 1,
                "clauses": cls,
                "c_idx": c_idx,
                "c_star": c_star,
                "phi_m": phi_m,
                "all_crits": crits,
            })
    census = {
        "n": n,
        "m": 4 * n,
        "sat_seen": sat_seen,
        "unsat_seen": unsat_seen,
        "unsat_with_crit": unsat_with_crit,
        "frac_unsat_with_crit": unsat_with_crit / max(1, unsat_seen),
        "mean_crit_all_unsat": statistics.mean(crit_counts_all) if crit_counts_all else 0.0,
        "mean_crit_given_pos": statistics.mean([c for c in crit_counts_all if c > 0]) if unsat_with_crit else 0.0,
        "max_crit": max(crit_counts_all) if crit_counts_all else 0,
    }
    return twins, census


# ============================================================================
# SURGERY 1: #SAT(Phi^-), CLUSTERS (d_H <= 2), EXACT BACKBONE |B(Phi^-)| / n
# ============================================================================

def run_surgery_1(twins_by_n: Dict[int, List[Dict[str, Any]]], census_by_n: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    print("\n" + "=" * 88)
    print("SURGERY 1: Exact #SAT(Phi^-), Solution Clusters (d_H<=2), and Frozen Backbone |B|/n")
    print("=" * 88)
    results_intact: Dict[int, Any] = {}
    results_mus: Dict[int, Any] = {}

    for n in [12, 16, 20, 24, 30, 40]:
        twins = twins_by_n[n]
        sharp_sats: List[int] = []
        exact_flags: List[bool] = []
        clusters2: List[int] = []
        clusters1: List[int] = []
        diameters: List[int] = []
        bb_fracs: List[float] = []
        extra_bb_fracs: List[float] = []
        free_counts: List[int] = []
        per_inst = []

        for tw in twins:
            phi_m = tw["phi_m"]
            c_star = tw["c_star"]
            cap = 2000 if n <= 24 else 1000
            sols, is_exact = enumerate_solutions_cdcl(n, phi_m, cap=cap)
            if n <= 24:
                dpll_cnt = count_sat_dpll_cached(n, phi_m)
                if is_exact:
                    assert dpll_cnt == len(sols), f"Mismatch DPLL {dpll_cnt} vs CDCL {len(sols)}!"
                num_sols = dpll_cnt
                is_exact_cnt = True
            else:
                num_sols = len(sols)
                is_exact_cnt = is_exact

            cl2, cl1, diam = solution_clusters_and_diameter(sols, max_dh=2)
            bb = exact_backbone(n, phi_m, sols=sols, is_exact_sols=is_exact)
            # Sanity verify: all 3 literals of c_star MUST be frozen to falsify c_star!
            for lit in c_star:
                v = abs(lit)
                expected_val = 0 if lit > 0 else 1
                assert v in bb and bb[v] == expected_val, f"c* var {lit} not frozen in backbone!"

            tw["bb"] = bb
            tw["num_sols"] = num_sols
            tw["sols_exact"] = is_exact_cnt

            bb_f = len(bb) / n
            extra_f = (len(bb) - 3) / (n - 3)
            sharp_sats.append(num_sols)
            exact_flags.append(is_exact_cnt)
            clusters2.append(cl2)
            clusters1.append(cl1)
            diameters.append(diam)
            bb_fracs.append(bb_f)
            extra_bb_fracs.append(extra_f)
            free_counts.append(n - len(bb))
            per_inst.append({
                "seed": tw["seed"],
                "num_crits": len(tw["all_crits"]),
                "sharp_sat": num_sols,
                "exact": is_exact_cnt,
                "clusters_dh2": cl2,
                "clusters_dh1": cl1,
                "diameter": diam,
                "bb_size": len(bb),
                "bb_frac": bb_f,
                "extra_bb_frac": extra_f,
            })

        # Also check MUS twins on first 5 instances for n <= 30 (and 3 for n=40)
        mus_k = 5 if n <= 30 else 3
        mus_sizes, mus_sharps, mus_cl2, mus_bb_f, mus_extra_f = [], [], [], [], []
        for idx_i, tw in enumerate(twins[:mus_k]):
            mus = extract_mus(n, tw["clauses"], rng_seed=100 + idx_i)
            tw["mus"] = mus
            mus_sizes.append(len(mus))
            # Sample 5 clauses from MUS (or all if small)
            rng_m = random.Random(500 + n * 10 + idx_i)
            sample_idxs = rng_m.sample(range(len(mus)), min(5, len(mus)))
            for ci in sample_idxs:
                mus_m = mus[:ci] + mus[ci + 1 :]
                mus_cap = 200 if n <= 20 else 30
                sols_m, is_ex_m = enumerate_solutions_cdcl(n, mus_m, cap=mus_cap)
                if n <= 20:
                    cnt_m = count_sat_dpll_cached(n, mus_m)
                else:
                    cnt_m = len(sols_m)
                c2_m, _, _ = solution_clusters_and_diameter(sols_m, max_dh=2)
                bb_m = exact_backbone(n, mus_m, sols=sols_m, is_exact_sols=is_ex_m)
                mus_sharps.append(cnt_m)
                mus_cl2.append(c2_m)
                mus_bb_f.append(len(bb_m) / n)
                mus_extra_f.append((len(bb_m) - 3) / (n - 3))

        s_res = {
            "n": n,
            "count": len(twins),
            "census": census_by_n[n],
            "exact_count_rate": sum(exact_flags) / len(exact_flags),
            "sharp_sat_mean": statistics.mean(sharp_sats),
            "sharp_sat_median": statistics.median(sharp_sats),
            "sharp_sat_min": min(sharp_sats),
            "sharp_sat_max": max(sharp_sats),
            "frac_unique_sol": sum(1 for x in sharp_sats if x == 1) / len(sharp_sats),
            "clusters_dh2_mean": statistics.mean(clusters2),
            "clusters_dh2_median": statistics.median(clusters2),
            "clusters_dh2_max": max(clusters2),
            "frac_single_cluster": sum(1 for x in clusters2 if x == 1) / len(clusters2),
            "clusters_dh1_mean": statistics.mean(clusters1),
            "diameter_mean": statistics.mean(diameters),
            "bb_frac_mean": statistics.mean(bb_fracs),
            "bb_frac_median": statistics.median(bb_fracs),
            "bb_frac_min": min(bb_fracs),
            "bb_frac_max": max(bb_fracs),
            "extra_bb_frac_mean": statistics.mean(extra_bb_fracs),
            "free_vars_mean": statistics.mean(free_counts),
            "per_inst": per_inst,
        }
        m_res = {
            "n": n,
            "mus_size_mean": statistics.mean(mus_sizes),
            "mus_ratio_mean": statistics.mean(mus_sizes) / (4 * n),
            "mus_sharp_median": statistics.median(mus_sharps),
            "mus_sharp_mean": statistics.mean(mus_sharps),
            "mus_cl2_mean": statistics.mean(mus_cl2),
            "mus_bb_frac_mean": statistics.mean(mus_bb_f),
            "mus_extra_bb_frac_mean": statistics.mean(mus_extra_f),
        }
        results_intact[n] = s_res
        results_mus[n] = m_res

        cinfo = census_by_n[n]
        print(
            f"  n={n:2d} (m={4*n:3d}): crit_inst={cinfo['frac_unsat_with_crit']*100:5.1f}% "
            f"(avg {cinfo['mean_crit_given_pos']:.1f} crits) | "
            f"#SAT med={s_res['sharp_sat_median']:4.1f} (mean={s_res['sharp_sat_mean']:5.1f}, "
            f"1-sol={s_res['frac_unique_sol']*100:4.0f}%) | "
            f"cl(d<=2)={s_res['clusters_dh2_mean']:.2f} (1-cl={s_res['frac_single_cluster']*100:4.0f}%) | "
            f"|B|/n={s_res['bb_frac_mean']*100:5.1f}% (extra={s_res['extra_bb_frac_mean']*100:5.1f}%) | "
            f"MUS={m_res['mus_ratio_mean']*100:4.1f}%m -> |B_MUS|/n={m_res['mus_bb_frac_mean']*100:5.1f}%"
        )

    return {"intact": results_intact, "mus": results_mus}


# ============================================================================
# SURGERY 2: BACKBONE-PROOF ANATOMY
# ============================================================================

def run_surgery_2(twins_by_n: Dict[int, List[Dict[str, Any]]]) -> Dict[str, Any]:
    print("\n" + "=" * 88)
    print("SURGERY 2: Backbone-Proof Anatomy (Individual Literal Proofs vs Full Refutation)")
    print("=" * 88)
    intact_res: Dict[int, Any] = {}
    mus_res: Dict[int, Any] = {}

    for n in [12, 16, 20, 24, 30, 40]:
        twins = twins_by_n[n]
        full_confs, full_depths, full_cores, full_steps = [], [], [], []
        cstar_min_r, cstar_med_r, cstar_max_r, cstar_sum_r = [], [], [], []
        cstar_depth_min_r, cstar_core_min_r = [], []
        cstar_mus_min_r: List[float] = []
        # Chain peeling on c*: c1 + c2|(~l1) + c3|(~l1,~l2)
        chain_r_c2_drop, chain_r_c3_drop, chain_total_r = [], [], []
        # Full backbone proof spectrum across ALL b in B(Phi^-)
        all_bb_ratios: List[float] = []
        all_bb_confs: List[int] = []
        all_bb_zero = 0
        all_bb_le2 = 0
        all_bb_le10pct = 0
        all_bb_ge30pct = 0
        all_bb_total = 0
        easiest_bb_ratios: List[float] = []
        easiest_bb_confs: List[int] = []
        after_peel1_ratios: List[float] = []
        # Proof cost by distance to c*
        bb_ratio_by_dist: Dict[int, List[float]] = defaultdict(list)

        for tw in twins:
            cls = tw["clauses"]
            phi_m = tw["phi_m"]
            c_star = tw["c_star"]
            bb: Dict[int, int] = tw["bb"]

            pr_full = solve_cdcl_proof(n, cls)
            assert pr_full.status == "UNSAT"
            cf = max(1, pr_full.conflicts)
            df = max(1, pr_full.proof_depth)
            core_f = max(1, len(pr_full.proof_core_axioms))
            full_confs.append(pr_full.conflicts)
            full_depths.append(pr_full.proof_depth)
            full_cores.append(len(pr_full.proof_core_axioms))
            full_steps.append(pr_full.proof_steps)

            # 1) Three literals of c*
            lit_prs = []
            for lit in c_star:
                pr_l = solve_cdcl_proof(n, list(phi_m) + [(lit,)])
                assert pr_l.status == "UNSAT"
                lit_prs.append((lit, pr_l))
            lit_prs.sort(key=lambda x: x[1].conflicts)
            cs = [x[1].conflicts for x in lit_prs]
            ds = [x[1].proof_depth for x in lit_prs]
            cores = [len(x[1].proof_core_axioms - {len(phi_m)}) for x in lit_prs]

            cstar_min_r.append(cs[0] / cf)
            cstar_med_r.append(cs[1] / cf)
            cstar_max_r.append(cs[2] / cf)
            cstar_sum_r.append(sum(cs) / cf)
            cstar_depth_min_r.append(min(ds) / df)
            cstar_core_min_r.append(min(cores) / core_f)

            # Exact minimal subformula size for easiest literal of c* at n <= 24
            if n <= 24:
                easiest_lit = lit_prs[0][0]
                pr_e = lit_prs[0][1]
                # Start from proof core clauses of phi_m
                sub_axioms = [phi_m[i] for i in sorted(pr_e.proof_core_axioms) if i < len(phi_m)]
                # Deletion-based exact MUS for Phi^- U {l_1} keeping l_1 mandatory
                i = 0
                while i < len(sub_axioms):
                    cand = sub_axioms[:i] + sub_axioms[i + 1 :]
                    if solve_cdcl_2wl(n, cand + [(easiest_lit,)]).status == "UNSAT":
                        sub_axioms = cand
                    else:
                        i += 1
                mus_full = tw.get("mus") or extract_mus(n, cls)
                cstar_mus_min_r.append(len(sub_axioms) / max(1, len(mus_full)))

            # 2) Sequential chain peeling on c*: prove ~l1, then ~l2 given ~l1, then ~l3 given ~l1,~l2
            l1, l2, l3 = lit_prs[0][0], lit_prs[1][0], lit_prs[2][0]
            pr_2_after_1 = solve_cdcl_proof(n, list(phi_m) + [(-l1,), (l2,)])
            pr_3_after_12 = solve_cdcl_proof(n, list(phi_m) + [(-l1,), (-l2,), (l3,)])
            assert pr_2_after_1.status == "UNSAT" and pr_3_after_12.status == "UNSAT"
            chain_r_c2_drop.append(pr_2_after_1.conflicts / max(1, cs[1]))
            chain_r_c3_drop.append(pr_3_after_12.conflicts / max(1, cs[2]))
            chain_total_r.append((cs[0] + pr_2_after_1.conflicts + pr_3_after_12.conflicts) / cf)

            # 3) Full Backbone Proof Spectrum across ALL b in B(Phi^-)
            dists = bfs_var_distances(n, phi_m, [abs(l) for l in c_star])
            best_b_lit = 0
            best_b_conf = 10**9
            for v, bval in bb.items():
                neg_b = -v if bval == 1 else v
                pos_b = v if bval == 1 else -v
                pr_b = solve_cdcl_proof(n, list(phi_m) + [(neg_b,)])
                assert pr_b.status == "UNSAT"
                cb = pr_b.conflicts
                rb = cb / cf
                all_bb_confs.append(cb)
                all_bb_ratios.append(rb)
                all_bb_total += 1
                if cb == 0:
                    all_bb_zero += 1
                if cb <= 2:
                    all_bb_le2 += 1
                if rb <= 0.10:
                    all_bb_le10pct += 1
                if rb >= 0.30:
                    all_bb_ge30pct += 1
                d_bin = min(3, dists[v])
                bb_ratio_by_dist[d_bin].append(rb)
                if cb < best_b_conf:
                    best_b_conf = cb
                    best_b_lit = pos_b

            easiest_bb_confs.append(best_b_conf)
            easiest_bb_ratios.append(best_b_conf / cf)
            # After peeling the globally easiest backbone literal, how much easier is Phi?
            pr_after1 = solve_cdcl_proof(n, list(cls) + [(best_b_lit,)])
            assert pr_after1.status == "UNSAT"
            after_peel1_ratios.append(pr_after1.conflicts / cf)

        # 4) MUS clause sweep: test critical clauses inside MUS(Phi) for n=16, 20, 24, 30
        mus_sweep_summary = None
        if n in (16, 20, 24, 30):
            m_min_rs, m_sum_rs, m_core_rs, m_depth_rs = [], [], [], []
            m_clauses_tested = 0
            for tw in twins[:3]:
                mus = tw["mus"]
                pr_m_full = solve_cdcl_proof(n, mus)
                assert pr_m_full.status == "UNSAT"
                mcf = max(1, pr_m_full.conflicts)
                mdf = max(1, pr_m_full.proof_depth)
                # Test ALL clauses of MUS for n<=20, or 25 sampled clauses for n=24,30
                idxs = list(range(len(mus))) if n <= 20 else random.Random(42 + n).sample(range(len(mus)), min(25, len(mus)))
                for ci in idxs:
                    c_i = mus[ci]
                    mus_minus = mus[:ci] + mus[ci + 1 :]
                    lprs = [solve_cdcl_proof(n, mus_minus + [(lit,)]) for lit in c_i]
                    lcs = [x.conflicts for x in lprs]
                    lds = [x.proof_depth for x in lprs]
                    lcores = [len(x.proof_core_axioms - {len(mus_minus)}) for x in lprs]
                    m_min_rs.append(min(lcs) / mcf)
                    m_sum_rs.append(sum(lcs) / mcf)
                    m_depth_rs.append(min(lds) / mdf)
                    m_core_rs.append(min(lcores) / max(1, len(mus_minus)))
                    m_clauses_tested += 1
            mus_sweep_summary = {
                "clauses_tested": m_clauses_tested,
                "min_lit_conf_ratio_mean": statistics.mean(m_min_rs),
                "min_lit_conf_ratio_min": min(m_min_rs),
                "sum_lit_conf_ratio_mean": statistics.mean(m_sum_rs),
                "min_lit_depth_ratio_mean": statistics.mean(m_depth_rs),
                "min_lit_core_frac_mean": statistics.mean(m_core_rs),
            }
            mus_res[n] = mus_sweep_summary

        res_n = {
            "n": n,
            "full_conf_mean": statistics.mean(full_confs),
            "full_depth_mean": statistics.mean(full_depths),
            "full_core_mean": statistics.mean(full_cores),
            "full_core_frac": statistics.mean(full_cores) / (4 * n),
            "cstar_min_ratio_mean": statistics.mean(cstar_min_r),
            "cstar_med_ratio_mean": statistics.mean(cstar_med_r),
            "cstar_max_ratio_mean": statistics.mean(cstar_max_r),
            "cstar_sum_ratio_mean": statistics.mean(cstar_sum_r),
            "cstar_depth_min_ratio": statistics.mean(cstar_depth_min_r),
            "cstar_core_min_ratio": statistics.mean(cstar_core_min_r),
            "cstar_exact_mus_ratio": statistics.mean(cstar_mus_min_r) if cstar_mus_min_r else None,
            "chain_c2_after_1_ratio": statistics.mean(chain_r_c2_drop),
            "chain_c3_after_12_ratio": statistics.mean(chain_r_c3_drop),
            "chain_total_vs_full": statistics.mean(chain_total_r),
            "all_bb_total": all_bb_total,
            "all_bb_ratio_mean": statistics.mean(all_bb_ratios),
            "all_bb_ratio_median": statistics.median(all_bb_ratios),
            "all_bb_frac_zero": all_bb_zero / max(1, all_bb_total),
            "all_bb_frac_le2": all_bb_le2 / max(1, all_bb_total),
            "all_bb_frac_le10pct": all_bb_le10pct / max(1, all_bb_total),
            "all_bb_frac_ge30pct": all_bb_ge30pct / max(1, all_bb_total),
            "easiest_bb_conf_mean": statistics.mean(easiest_bb_confs),
            "easiest_bb_ratio_mean": statistics.mean(easiest_bb_ratios),
            "after_peel1_ratio_mean": statistics.mean(after_peel1_ratios),
            "bb_ratio_by_dist": {d: statistics.mean(v) for d, v in sorted(bb_ratio_by_dist.items())},
        }
        intact_res[n] = res_n

        print(
            f"  n={n:2d}: full={res_n['full_conf_mean']:5.1f}c (dp={res_n['full_depth_mean']:4.1f}, core={res_n['full_core_frac']*100:4.1f}%) | "
            f"c* min/med/max={res_n['cstar_min_ratio_mean']*100:4.1f}/{res_n['cstar_med_ratio_mean']*100:4.1f}/{res_n['cstar_max_ratio_mean']*100:4.1f}% | "
            f"chain={res_n['chain_total_vs_full']*100:5.1f}% | "
            f"ALL-BB: 0c={res_n['all_bb_frac_zero']*100:4.1f}%, <=10%={res_n['all_bb_frac_le10pct']*100:4.1f}%, "
            f">=30%={res_n['all_bb_frac_ge30pct']*100:4.1f}%, easiest={res_n['easiest_bb_ratio_mean']*100:4.1f}%"
        )

    # Fit beta scaling across n = 12..40 for Surgery 2: full vs easiest-backbone vs c*-min
    ns_s2 = [12, 16, 20, 24, 30, 40]
    s2_scaling = {
        "full_conf": fit_beta_scaling(ns_s2, [intact_res[n]["full_conf_mean"] for n in ns_s2]),
        "cstar_min_conf": fit_beta_scaling(
            ns_s2, [intact_res[n]["full_conf_mean"] * intact_res[n]["cstar_min_ratio_mean"] for n in ns_s2]
        ),
        "easiest_bb_conf": fit_beta_scaling(ns_s2, [intact_res[n]["easiest_bb_conf_mean"] for n in ns_s2]),
        "all_bb_mean_conf": fit_beta_scaling(
            ns_s2, [intact_res[n]["full_conf_mean"] * intact_res[n]["all_bb_ratio_mean"] for n in ns_s2]
        ),
    }
    print("  Surgery 2 Scaling (n=12..40):")
    for k, fit in s2_scaling.items():
        print(f"    {k:18s}: beta = {fit['beta']:.5f} +- {fit['se_beta']:.5f} (R2={fit['r2']:.4f})")

    return {"intact": intact_res, "mus_sweep": mus_res, "scaling": s2_scaling}


# ============================================================================
# SURGERY 3: POST-MORTEM DYNAMICS & SPECTRAL SHOCKWAVE ON 1-CLAUSE TWINS
# ============================================================================

def build_vig_and_signed(n_vars: int, clauses: Sequence[Clause]) -> Tuple[List[List[float]], List[List[float]]]:
    A = [[0.0] * n_vars for _ in range(n_vars)]
    S = [[0.0] * n_vars for _ in range(n_vars)]
    for c in clauses:
        for i in range(len(c)):
            vi = abs(c[i]) - 1
            si = 1.0 if c[i] > 0 else -1.0
            for j in range(i + 1, len(c)):
                vj = abs(c[j]) - 1
                sj = 1.0 if c[j] > 0 else -1.0
                A[vi][vj] += 1.0
                A[vj][vi] += 1.0
                S[vi][vj] += si * sj
                S[vj][vi] += si * sj
    return A, S


def run_surgery_3(twins_by_n: Dict[int, List[Dict[str, Any]]]) -> Dict[str, Any]:
    print("\n" + "=" * 88)
    print("SURGERY 3: Post-Mortem Dynamics & Spectral Shockwave on 1-Clause Twins (Phi^-, Phi)")
    print("=" * 88)
    out: Dict[int, Any] = {}

    for n in [20, 30, 40]:
        twins = twins_by_n[n][: (8 if n <= 30 else 6)]
        # Accumulators by BFS distance d in {0, 1, 2, 3}
        dist_var_counts: Dict[int, int] = defaultdict(int)
        dist_cl_counts: Dict[int, int] = defaultdict(int)

        mcmc_dmarg_by_d: Dict[int, List[float]] = defaultdict(list)
        mcmc_dent_by_d: Dict[int, List[float]] = defaultdict(list)
        mcmc_dflip_by_d: Dict[int, List[float]] = defaultdict(list)
        mcmc_dviol_by_d: Dict[int, List[float]] = defaultdict(list)
        m04_dviol_by_d: Dict[int, List[float]] = defaultdict(list)
        up_d_by_d: Dict[int, List[float]] = defaultdict(list)
        spec_du1_by_d: Dict[int, List[float]] = defaultdict(list)
        cdcl_unsat_shift_by_d: Dict[int, List[float]] = defaultdict(list)
        cdcl_tot_shift_by_d: Dict[int, List[float]] = defaultdict(list)
        cl_falsify_sat_m_by_d: Dict[int, List[float]] = defaultdict(list)
        cl_falsify_dconf_by_d: Dict[int, List[float]] = defaultdict(list)
        res_dist_counts: Dict[int, int] = defaultdict(int)
        res_mcmc_dviol: Dict[int, List[float]] = defaultdict(list)
        res_m04_dviol: Dict[int, List[float]] = defaultdict(list)
        res_cl_falsify_dconf: Dict[int, List[float]] = defaultdict(list)

        global_stats: List[Dict[str, Any]] = []

        for idx_t, tw in enumerate(twins):
            phi_m = tw["phi_m"]
            c_star = tw["c_star"]
            phi_p = list(phi_m) + [c_star]
            bb: Dict[int, int] = tw["bb"]

            v_dist = bfs_var_distances(n, phi_m, [abs(l) for l in c_star])
            # Distance of a clause c in phi_m = min distance of its variables to c*
            c_dist = [min(v_dist[abs(l)] for l in c) for c in phi_m]
            for v in range(1, n + 1):
                dist_var_counts[min(3, v_dist[v])] += 1
            for d in c_dist:
                dist_cl_counts[min(3, d)] += 1

            # 1) Coupled M04_Refractory trajectories
            m04_c = run_coupled_m04_divergence(n, phi_m, c_star, n_runs=12, max_flips=600, seed=700 + n * 10 + idx_t)
            for ci in range(len(phi_m)):
                db = min(3, c_dist[ci])
                m04_dviol_by_d[db].append(m04_c["viol_rate_p"][ci] - m04_c["viol_rate_m"][ci])

            # 2) Gibbs/Metropolis MCMC stationary probe (beta=3.0)
            gm = run_gibbs_mcmc_probe(n, phi_m, beta_temp=3.0, n_chains=6, burnin_sweeps=80, sample_sweeps=220, seed=1000 + idx_t)
            gp = run_gibbs_mcmc_probe(n, phi_p, beta_temp=3.0, n_chains=6, burnin_sweeps=80, sample_sweeps=220, seed=1000 + idx_t)
            for v in range(1, n + 1):
                db = min(3, v_dist[v])
                vi = v - 1
                mcmc_dmarg_by_d[db].append(abs(gp["marg"][vi] - gm["marg"][vi]))
                mcmc_dent_by_d[db].append(gp["ent"][vi] - gm["ent"][vi])
                mcmc_dflip_by_d[db].append(gp["flip_rate"][vi] - gm["flip_rate"][vi])
            for ci in range(len(phi_m)):
                db = min(3, c_dist[ci])
                mcmc_dviol_by_d[db].append(gp["cl_viol"][ci] - gm["cl_viol"][ci])

            # 3) VIG & Signed-VIG Spectral Perturbation
            Am, Sm = build_vig_and_signed(n, phi_m)
            Ap, Sp = build_vig_and_signed(n, phi_p)
            ev_Am, vec_Am = jacobi_eigen(Am)
            ev_Ap, vec_Ap = jacobi_eigen(Ap)
            ev_Sm, _ = jacobi_eigen(Sm)
            ev_Sp, _ = jacobi_eigen(Sp)
            # Align top eigenvector sign
            dot = sum(a * b for a, b in zip(vec_Am[0], vec_Ap[0]))
            sgn = 1.0 if dot >= 0 else -1.0
            for v in range(1, n + 1):
                db = min(3, v_dist[v])
                spec_du1_by_d[db].append(abs(sgn * vec_Ap[0][v - 1] - vec_Am[0][v - 1]))

            # 4) Unit Propagation Cascade sensitivity
            up_diffs = []
            for v in range(1, n + 1):
                u_m_pos, _ = up_cascade_size(n, phi_m, [v])
                u_m_neg, _ = up_cascade_size(n, phi_m, [-v])
                u_p_pos, _ = up_cascade_size(n, phi_p, [v])
                u_p_neg, _ = up_cascade_size(n, phi_p, [-v])
                du = (u_p_pos - u_m_pos) + (u_p_neg - u_m_neg)
                up_diffs.append(du)
                up_d_by_d[min(3, v_dist[v])].append(du)

            # 5) CDCL Single-Literal Probe Shockwave
            for v in range(1, n + 1):
                db = min(3, v_dist[v])
                rm_p = solve_cdcl_2wl(n, list(phi_m) + [(v,)])
                rm_n = solve_cdcl_2wl(n, list(phi_m) + [(-v,)])
                rp_p = solve_cdcl_2wl(n, list(phi_p) + [(v,)])
                rp_n = solve_cdcl_2wl(n, list(phi_p) + [(-v,)])
                tot_shift = (rp_p.conflicts + rp_n.conflicts) - (rm_p.conflicts + rm_n.conflicts)
                cdcl_tot_shift_by_d[db].append(tot_shift)
                if v in bb:
                    # Compare the branch that was ALREADY UNSAT in Phi^-
                    if bb[v] == 1:
                        cdcl_unsat_shift_by_d[db].append(rp_n.conflicts - rm_n.conflicts)
                    else:
                        cdcl_unsat_shift_by_d[db].append(rp_p.conflicts - rm_p.conflicts)

            # 6) Clause-Falsification Probe on sampled clauses of Phi^- (up to 40 clauses)
            # Test Phi^- \ {c_i} U {~c_i} vs Phi \ {c_i} U {~c_i} (genuine resolution/conflict shift!)
            rng_c = random.Random(300 + idx_t)
            c_sample = rng_c.sample(range(len(phi_m)), min(40, len(phi_m)))
            for ci in c_sample:
                db = min(3, c_dist[ci])
                f_units = [(-l,) for l in phi_m[ci]]
                base_m = phi_m[:ci] + phi_m[ci + 1 :]
                base_p = base_m + [c_star]
                rm_c = solve_cdcl_2wl(n, base_m + f_units)
                rp_c = solve_cdcl_2wl(n, base_p + f_units)
                cl_falsify_sat_m_by_d[db].append(1.0 if rm_c.status == "SAT" else 0.0)
                cl_falsify_dconf_by_d[db].append(rp_c.conflicts - rm_c.conflicts)

            # Also compute Resolution-Graph Distance (clause c1 ~ c2 iff they resolve on a variable)
            # to get finer spatial resolution d_res = 0, 1, 2, 3!
            res_dist = [99] * len(phi_m)
            lit_to_cls: Dict[int, List[int]] = defaultdict(list)
            for ci, c in enumerate(phi_m):
                for l in c:
                    lit_to_cls[l].append(ci)
            rq: deque[int] = deque()
            for l in c_star:
                for ci in lit_to_cls[-l]:
                    if res_dist[ci] == 99:
                        res_dist[ci] = 1
                        rq.append(ci)
            while rq:
                u = rq.popleft()
                du = res_dist[u]
                for l in phi_m[u]:
                    for w in lit_to_cls[-l]:
                        if res_dist[w] == 99:
                            res_dist[w] = du + 1
                            rq.append(w)
            for ci in range(len(phi_m)):
                rd = min(3, res_dist[ci])
                res_dist_counts[rd] += 1
                res_mcmc_dviol[rd].append(gp["cl_viol"][ci] - gm["cl_viol"][ci])
                res_m04_dviol[rd].append(m04_c["viol_rate_p"][ci] - m04_c["viol_rate_m"][ci])
            for ci in c_sample:
                rd = min(3, res_dist[ci])
                f_units = [(-l,) for l in phi_m[ci]]
                base_m = phi_m[:ci] + phi_m[ci + 1 :]
                base_p = base_m + [c_star]
                rm_c = solve_cdcl_2wl(n, base_m + f_units)
                rp_c = solve_cdcl_2wl(n, base_p + f_units)
                res_cl_falsify_dconf[rd].append(rp_c.conflicts - rm_c.conflicts)

            global_stats.append({
                "m04_sat_hit_m": m04_c["sat_hit_rate_phi_m"],
                "m04_first_div": m04_c["mean_first_div_flip"],
                "m04_dh_50": m04_c["mean_dh_frac"][50],
                "m04_dh_200": m04_c["mean_dh_frac"][200],
                "m04_cstar_viol": m04_c["cstar_viol_rate"],
                "mcmc_e_m": gm["mean_e"],
                "mcmc_e_p": gp["mean_e"],
                "mcmc_de": gp["mean_e"] - gm["mean_e"],
                "mcmc_ent_m": gm["mean_ent"],
                "mcmc_ent_p": gp["mean_ent"],
                "mcmc_dent": gp["mean_ent"] - gm["mean_ent"],
                "vig_dlam1": ev_Ap[0] - ev_Am[0],
                "vig_dgap": (ev_Ap[0] - ev_Ap[1]) - (ev_Am[0] - ev_Am[1]),
                "svig_dlam1": ev_Sp[0] - ev_Sm[0],
                "up_total_diff": sum(up_diffs),
            })

        def agg_d(dct: Dict[int, List[float]]) -> Dict[int, float]:
            return {d: statistics.mean(dct[d]) if dct[d] else 0.0 for d in range(4)}

        summary_n = {
            "n": n,
            "m": 4 * n,
            "num_twins": len(twins),
            "var_dist_frac": {d: dist_var_counts[d] / (n * len(twins)) for d in range(4)},
            "global": {k: statistics.mean(g[k] for g in global_stats) for k in global_stats[0]},
            "shockwave_by_d": {
                "mcmc_abs_dmarg": agg_d(mcmc_dmarg_by_d),
                "mcmc_dent": agg_d(mcmc_dent_by_d),
                "mcmc_dflip": agg_d(mcmc_dflip_by_d),
                "mcmc_dviol": agg_d(mcmc_dviol_by_d),
                "m04_dviol": agg_d(m04_dviol_by_d),
                "up_diff": agg_d(up_d_by_d),
                "spec_du1": agg_d(spec_du1_by_d),
                "cdcl_tot_dconf": agg_d(cdcl_tot_shift_by_d),
                "cdcl_unsat_dconf": agg_d(cdcl_unsat_shift_by_d),
                "cl_falsify_sat_m": agg_d(cl_falsify_sat_m_by_d),
                "cl_falsify_dconf": agg_d(cl_falsify_dconf_by_d),
            },
            "res_dist_frac": {d: res_dist_counts[d] / ((4 * n - 1) * len(twins)) for d in (1, 2, 3)},
            "shockwave_by_res_d": {
                "mcmc_dviol": {d: statistics.mean(res_mcmc_dviol[d]) if res_mcmc_dviol[d] else 0.0 for d in (1, 2, 3)},
                "m04_dviol": {d: statistics.mean(res_m04_dviol[d]) if res_m04_dviol[d] else 0.0 for d in (1, 2, 3)},
                "cl_falsify_dconf": {d: statistics.mean(res_cl_falsify_dconf[d]) if res_cl_falsify_dconf[d] else 0.0 for d in (1, 2, 3)},
            },
        }
        out[n] = summary_n
        g = summary_n["global"]
        sw = summary_n["shockwave_by_d"]
        swr = summary_n["shockwave_by_res_d"]
        print(
            f"  n={n:2d}: M04_hit(Phi-)={g['m04_sat_hit_m']*100:4.0f}%, div@{g['m04_first_div']:4.1f}fl, dH@200={g['m04_dh_200']:.3f} | "
            f"Gibbs dE={g['mcmc_de']:+.3f}, dH={g['mcmc_dent']:+.4f} | "
            f"VIG dLam1={g['vig_dlam1']:+.4f}, UP_tot={g['up_total_diff']:+.2f}"
        )
        print(
            f"        VIG-d=0,1,2 | |d<x>|={[round(sw['mcmc_abs_dmarg'][d],4) for d in range(3)]} | "
            f"dU1={[round(sw['spec_du1'][d],4) for d in range(3)]} | "
            f"dCDCL_tot={[round(sw['cdcl_tot_dconf'][d],1) for d in range(3)]} | "
            f"dClFals={[round(sw['cl_falsify_dconf'][d],2) for d in range(3)]}"
        )
        print(
            f"        RES-d=1,2,3 (frac={[round(summary_n['res_dist_frac'][d],2) for d in (1,2,3)]}) | "
            f"Gibbs_dViol={[round(swr['mcmc_dviol'][d],5) for d in (1,2,3)]} | "
            f"dClFals={[round(swr['cl_falsify_dconf'][d],2) for d in (1,2,3)]}"
        )

    return out


# ============================================================================
# SURGERY 4: BACKBONE-PEELING REFUTER (100% SOUND) ON n = 30, 40, 50
# ============================================================================

def mine_empirical_backbone_m04(
    n_vars: int,
    clauses: Sequence[Clause],
    n_samples: int = 5,
    m04_flips: int = 1800,
    seed: int = 42,
) -> Tuple[Optional[Dict[int, bool]], List[int], List[int], float]:
    """
    Phase 0 + Phase 1:
      - Phase 0: Run M04_Refractory directly on Phi. If SAT -> return verified model immediately!
      - Phase 1: Delete 1 top-violated clause (or minimal best-state unsat set S if 1-clause is still UNSAT)
                 so M04 finds SAT solutions of Phi^- = Phi \\ S; intersect solutions to mine empirical backbone B_hat!
    Returns: (sat_model_if_found, empirical_backbone_lits, deleted_clause_indices, elapsed_ms)
    """
    t0 = time.perf_counter()
    # Phase 0: direct SAT check
    ok0, mod0, _, st0 = run_m04_sat(clauses, max_flips=m04_flips, seed=seed, max_time_sec=0.015, track_stats=True)
    if ok0 and mod0 is not None and verify_model(clauses, mod0):
        return mod0, [], [], (time.perf_counter() - t0) * 1000.0

    # Rank clauses by violation frequency during Phase 0
    cl_viol = st0.get("cl_viol", [])
    best_unsat = st0.get("best_unsat", [])
    top_clauses = sorted(range(len(clauses)), key=lambda ci: cl_viol[ci] if ci < len(cl_viol) else 0, reverse=True)

    # Try deleting 1 clause first (top 6 candidates + best_unsat[0])
    del_candidates: List[List[int]] = []
    if best_unsat:
        del_candidates.append([best_unsat[0]])
    for ci in top_clauses[:5]:
        if [ci] not in del_candidates:
            del_candidates.append([ci])
    # Fallback: delete the entire best_unsat set (typically 2-3 clauses when crit_count == 0!)
    if len(best_unsat) >= 2:
        del_candidates.append(list(best_unsat))

    chosen_del: List[int] = []
    sols: List[Dict[int, bool]] = []
    for cand_del in del_candidates:
        del_set = set(cand_del)
        sub = [c for i, c in enumerate(clauses) if i not in del_set]
        ok, mod, _, _ = run_m04_sat(sub, max_flips=m04_flips, seed=seed + 101 + cand_del[0], max_time_sec=0.012)
        if ok and mod is not None:
            # Double-check whether this model miraculously satisfies original Phi too!
            if verify_model(clauses, mod):
                return mod, [], [], (time.perf_counter() - t0) * 1000.0
            chosen_del = cand_del
            sols.append(mod)
            # Sample additional solutions of Phi \ S
            for k in range(1, n_samples):
                okk, modk, _, _ = run_m04_sat(sub, max_flips=m04_flips, seed=seed + 300 + k * 79, max_time_sec=0.008)
                if okk and modk is not None:
                    if verify_model(clauses, modk):
                        return modk, [], [], (time.perf_counter() - t0) * 1000.0
                    sols.append(modk)
            break

    # If still no solution found (e.g. n=50 overconstrained), greedily delete 2..10 top-violated clauses
    if not sols:
        for k_del in (2, 4, 7, 11):
            cand_del = top_clauses[:k_del]
            del_set = set(cand_del)
            sub = [c for i, c in enumerate(clauses) if i not in del_set]
            ok, mod, _, _ = run_m04_sat(sub, max_flips=max(3500, m04_flips), seed=seed + 777 + k_del, max_time_sec=0.025)
            if ok and mod is not None:
                if verify_model(clauses, mod):
                    return mod, [], [], (time.perf_counter() - t0) * 1000.0
                chosen_del = cand_del
                sols.append(mod)
                for k in range(1, n_samples):
                    okk, modk, _, _ = run_m04_sat(sub, max_flips=max(3500, m04_flips), seed=seed + 900 + k * 53, max_time_sec=0.015)
                    if okk and modk is not None:
                        if verify_model(clauses, modk):
                            return modk, [], [], (time.perf_counter() - t0) * 1000.0
                        sols.append(modk)
                break

    if not sols:
        return None, [], chosen_del, (time.perf_counter() - t0) * 1000.0

    # Intersect found solutions -> empirical backbone literals
    bb_lits: List[int] = []
    for v in range(1, n_vars + 1):
        v0 = sols[0].get(v, False)
        if all(s.get(v, False) == v0 for s in sols[1:]):
            bb_lits.append(v if v0 else -v)

    return None, bb_lits, chosen_del, (time.perf_counter() - t0) * 1000.0


def order_backbone_candidates(
    n_vars: int, clauses: Sequence[Clause], bb_lits: Sequence[int], deleted_idxs: Sequence[int]
) -> List[int]:
    """Order empirical backbone literals easiest-first: highest UP cascade of ~b, then closest to deleted clauses."""
    seed_vars = {abs(l) for ci in deleted_idxs for l in clauses[ci]} if deleted_idxs else set()
    dists = bfs_var_distances(n_vars, clauses, seed_vars) if seed_vars else {v: 1 for v in range(1, n_vars + 1)}
    scored = []
    for b in bb_lits:
        up_sz, up_confl = up_cascade_size(n_vars, clauses, [-b])
        # Higher UP conflict / cascade first, then closer to deleted clause
        scored.append((1 if up_confl else 0, up_sz, -dists.get(abs(b), 9), b))
    scored.sort(reverse=True)
    return [x[3] for x in scored]


def solve_bp_stateless(
    n_vars: int, clauses: Sequence[Clause], seed: int = 42
) -> Dict[str, Any]:
    """
    Variant 1 (BP-Stateless): M04 backbone mining + progressive stateless peeling
    (testing Phi_cur U {~b} with budgets B in [0, 2, 6, 14]), then 2WL-CDCL on simplified Phi_cur.
    100% SOUND: every peeled unit (b) is proved by UNSAT(Phi_cur U {~b}).
    """
    t0 = time.perf_counter()
    sat_mod, bb_lits, del_idxs, m04_ms = mine_empirical_backbone_m04(n_vars, clauses, seed=seed)
    if sat_mod is not None:
        assert verify_model(clauses, sat_mod)
        return {
            "status": "SAT", "model": sat_mod, "total_conflicts": 0, "probe_conflicts": 0,
            "final_conflicts": 0, "peeled": 0, "bb_mined": 0, "del_k": 0,
            "m04_ms": m04_ms, "total_ms": (time.perf_counter() - t0) * 1000.0,
        }

    ordered = order_backbone_candidates(n_vars, clauses, bb_lits, del_idxs)
    cur_clauses = list(clauses)
    peeled = 0
    probe_confl = 0
    peeled_vars: Set[int] = set()

    # Progressive peeling waves (keep probe budget tightly controlled so overhead stays honest)
    for budget in (0, 2, 6):
        wave_limit = min(len(ordered), 20 if budget == 0 else (12 if budget == 2 else 8))
        for b in ordered[:wave_limit]:
            if abs(b) in peeled_vars:
                continue
            r = solve_cdcl_2wl(n_vars, cur_clauses + [(-b,)], max_conflicts=budget + 1)
            probe_confl += r.conflicts
            if r.status == "SAT":
                assert r.model is not None and verify_model(clauses, r.model)
                return {
                    "status": "SAT", "model": r.model, "total_conflicts": probe_confl,
                    "probe_conflicts": probe_confl, "final_conflicts": 0, "peeled": peeled,
                    "bb_mined": len(bb_lits), "del_k": len(del_idxs),
                    "m04_ms": m04_ms, "total_ms": (time.perf_counter() - t0) * 1000.0,
                }
            if r.status == "UNSAT":
                # 100% SOUND: Phi_cur |- b
                cur_clauses.append((b,))
                peeled += 1
                peeled_vars.add(abs(b))
                # Quick UP check if cur_clauses is already trivially UNSAT!
                _, up_c = up_cascade_size(n_vars, cur_clauses, [])
                if up_c:
                    return {
                        "status": "UNSAT", "model": None, "total_conflicts": probe_confl,
                        "probe_conflicts": probe_confl, "final_conflicts": 0, "peeled": peeled,
                        "bb_mined": len(bb_lits), "del_k": len(del_idxs),
                        "m04_ms": m04_ms, "total_ms": (time.perf_counter() - t0) * 1000.0,
                    }

    rf = solve_cdcl_2wl(n_vars, cur_clauses)
    if rf.status == "SAT":
        assert rf.model is not None and verify_model(clauses, rf.model)
    return {
        "status": rf.status, "model": rf.model,
        "total_conflicts": probe_confl + rf.conflicts,
        "probe_conflicts": probe_confl, "final_conflicts": rf.conflicts,
        "peeled": peeled, "bb_mined": len(bb_lits), "del_k": len(del_idxs),
        "m04_ms": m04_ms, "total_ms": (time.perf_counter() - t0) * 1000.0,
    }


def solve_bp_incremental(
    n_vars: int, clauses: Sequence[Clause], seed: int = 42
) -> Dict[str, Any]:
    """
    Variant 2 (BP-Incremental): M04 backbone mining + Incremental Assumption CDCL
    (all learned clauses from every probe are retained safely!).
    100% SOUND.
    """
    t0 = time.perf_counter()
    sat_mod, bb_lits, del_idxs, m04_ms = mine_empirical_backbone_m04(n_vars, clauses, seed=seed)
    if sat_mod is not None:
        assert verify_model(clauses, sat_mod)
        return {
            "status": "SAT", "model": sat_mod, "total_conflicts": 0, "probe_conflicts": 0,
            "final_conflicts": 0, "peeled": 0, "bb_mined": 0, "del_k": 0,
            "m04_ms": m04_ms, "total_ms": (time.perf_counter() - t0) * 1000.0,
        }

    ordered = order_backbone_candidates(n_vars, clauses, bb_lits, del_idxs)
    solver = IncrementalCDCL(n_vars, clauses)
    peeled = 0
    for budget, limit in ((1, 18), (4, 12), (10, 8)):
        if solver.unsat:
            break
        for b in ordered[:limit]:
            st, mod = solver.probe_assumption(-b, conflict_budget=budget)
            if st == "SAT":
                assert mod is not None and verify_model(clauses, mod)
                return {
                    "status": "SAT", "model": mod, "total_conflicts": solver.total_conflicts,
                    "probe_conflicts": solver.total_conflicts, "final_conflicts": 0,
                    "peeled": peeled, "bb_mined": len(bb_lits), "del_k": len(del_idxs),
                    "m04_ms": m04_ms, "total_ms": (time.perf_counter() - t0) * 1000.0,
                }
            if st == "PEELED":
                peeled += 1
            elif st == "GLOBAL_UNSAT":
                peeled += 1
                break

    probe_confl = solver.total_conflicts
    st_f, mod_f = solver.solve_remaining()
    if st_f == "SAT":
        assert mod_f is not None and verify_model(clauses, mod_f)
    return {
        "status": st_f, "model": mod_f,
        "total_conflicts": solver.total_conflicts,
        "probe_conflicts": probe_confl,
        "final_conflicts": solver.total_conflicts - probe_confl,
        "peeled": peeled, "bb_mined": len(bb_lits), "del_k": len(del_idxs),
        "m04_ms": m04_ms, "total_ms": (time.perf_counter() - t0) * 1000.0,
    }


def solve_bp_guided_cdcl(
    n_vars: int, clauses: Sequence[Clause], opposite_phase: bool = True, seed: int = 42
) -> Dict[str, Any]:
    """
    Variant 3 (BP-Guided-CDCL): Zero probe overhead!
    Uses M04-mined empirical backbone + deleted-clause neighborhood to initialize
    VSIDS activities and phase saving (opposite_phase=True tests ~b first to trigger
    immediate refutation of backbone literals; opposite_phase=False tests +b first).
    100% SOUND (standard CDCL with informed initialization).
    """
    t0 = time.perf_counter()
    sat_mod, bb_lits, del_idxs, m04_ms = mine_empirical_backbone_m04(n_vars, clauses, seed=seed)
    if sat_mod is not None:
        assert verify_model(clauses, sat_mod)
        return {
            "status": "SAT", "model": sat_mod, "total_conflicts": 0,
            "bb_mined": 0, "del_k": 0, "m04_ms": m04_ms,
            "total_ms": (time.perf_counter() - t0) * 1000.0,
        }

    init_act: Dict[int, float] = {}
    init_ph: Dict[int, int] = {}
    seed_vars = {abs(l) for ci in del_idxs for l in clauses[ci]} if del_idxs else set()
    dists = bfs_var_distances(n_vars, clauses, seed_vars) if seed_vars else {v: 2 for v in range(1, n_vars + 1)}
    for b in bb_lits:
        v = abs(b)
        b_sgn = 1 if b > 0 else -1
        init_ph[v] = -b_sgn if opposite_phase else b_sgn
        d = dists.get(v, 3)
        init_act[v] = 2.0 / (1.0 + d)
    for v in seed_vars:
        init_act[v] = init_act.get(v, 0.0) + 3.0

    r = solve_cdcl_proof(n_vars, clauses, init_activity=init_act, init_phase=init_ph)
    if r.status == "SAT":
        assert r.model is not None and verify_model(clauses, r.model)
    return {
        "status": r.status, "model": r.model, "total_conflicts": r.conflicts,
        "bb_mined": len(bb_lits), "del_k": len(del_idxs),
        "m04_ms": m04_ms, "total_ms": (time.perf_counter() - t0) * 1000.0,
    }


def run_surgery_4(twins_by_n: Dict[int, List[Dict[str, Any]]]) -> Dict[str, Any]:
    print("\n" + "=" * 88)
    print("SURGERY 4: Backbone-Peeling Refuter (100% Sound) on Diamond-3SAT n = 30, 40, 50")
    print("=" * 88)

    def eval_suite(label: str, suite: Sequence[Tuple[int, int, List[Clause], str]]) -> Dict[str, Any]:
        stats: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for n, sd, cls, expected in suite:
            r_base = solve_cdcl_2wl(n, cls)
            assert r_base.status == expected, f"Baseline mismatch on seed={sd}"
            stats["baseline"].append({"conflicts": r_base.conflicts, "ms": r_base.elapsed_ms, "status": r_base.status})

            r_st = solve_bp_stateless(n, cls, seed=sd)
            assert r_st["status"] == expected, f"SOUNDNESS VIOLATION BP-Stateless seed={sd}!"
            stats["bp_stateless"].append(r_st)

            r_inc = solve_bp_incremental(n, cls, seed=sd)
            assert r_inc["status"] == expected, f"SOUNDNESS VIOLATION BP-Incremental seed={sd}!"
            stats["bp_incremental"].append(r_inc)

            r_g_opp = solve_bp_guided_cdcl(n, cls, opposite_phase=True, seed=sd)
            assert r_g_opp["status"] == expected, f"SOUNDNESS VIOLATION BP-Guided-Opp seed={sd}!"
            stats["bp_guided_opp"].append(r_g_opp)

            r_g_pos = solve_bp_guided_cdcl(n, cls, opposite_phase=False, seed=sd)
            assert r_g_pos["status"] == expected, f"SOUNDNESS VIOLATION BP-Guided-Pos seed={sd}!"
            stats["bp_guided_pos"].append(r_g_pos)

        out_s: Dict[str, Any] = {"label": label, "count": len(suite)}
        base_c = statistics.mean(x["conflicts"] for x in stats["baseline"])
        base_ms = statistics.mean(x["ms"] for x in stats["baseline"])
        out_s["baseline"] = {"mean_conf": base_c, "mean_ms": base_ms}
        for name in ("bp_stateless", "bp_incremental", "bp_guided_opp", "bp_guided_pos"):
            arr = stats[name]
            mc = statistics.mean(x["total_conflicts"] for x in arr)
            mm = statistics.mean(x["total_ms"] for x in arr)
            entry = {
                "mean_conf": mc,
                "conf_delta_pct": ((mc - base_c) / max(1e-9, base_c)) * 100.0,
                "mean_ms": mm,
                "mean_m04_ms": statistics.mean(x["m04_ms"] for x in arr),
                "mean_bb_mined": statistics.mean(x["bb_mined"] for x in arr),
                "mean_del_k": statistics.mean(x["del_k"] for x in arr),
            }
            if "peeled" in arr[0]:
                entry["mean_peeled"] = statistics.mean(x["peeled"] for x in arr)
                entry["mean_probe_conf"] = statistics.mean(x["probe_conflicts"] for x in arr)
                entry["mean_final_conf"] = statistics.mean(x["final_conflicts"] for x in arr)
            out_s[name] = entry

        print(
            f"  [{label:20s} k={len(suite):2d}] "
            f"Base={base_c:6.1f}c ({base_ms:5.1f}ms) | "
            f"BP-Stateless={out_s['bp_stateless']['mean_conf']:6.1f}c ({out_s['bp_stateless']['conf_delta_pct']:+5.1f}%, peel={out_s['bp_stateless']['mean_peeled']:.1f}) | "
            f"BP-Inc={out_s['bp_incremental']['mean_conf']:6.1f}c ({out_s['bp_incremental']['conf_delta_pct']:+5.1f}%, peel={out_s['bp_incremental']['mean_peeled']:.1f}) | "
            f"BP-G-Opp={out_s['bp_guided_opp']['mean_conf']:6.1f}c ({out_s['bp_guided_opp']['conf_delta_pct']:+5.1f}%) | "
            f"BP-G-Pos={out_s['bp_guided_pos']['mean_conf']:6.1f}c ({out_s['bp_guided_pos']['conf_delta_pct']:+5.1f}%)"
        )
        return out_s

    results: Dict[str, Any] = {"critical_unsat": {}, "general_unsat": {}, "sat_soundness": {}, "scaling": {}}

    # A) Critical Diamond-UNSAT (n=30, 40) — guaranteed 1-clause deletion is SAT!
    # Plus Oracle-Backbone Upper Bound: skips M04 and feeds exact true backbone B(Phi^-)!
    oracle_res: Dict[int, Any] = {}
    for n in (30, 40):
        suite = [(n, tw["seed"], tw["clauses"], "UNSAT") for tw in twins_by_n[n]]
        results["critical_unsat"][n] = eval_suite(f"Crit-UNSAT n={n}", suite)
        # Oracle-Peeling (exact B(Phi^-), exact easiest-first order from Phi^- probes, zero mining noise)
        o_inc_confs, o_inc_peels, o_gopp_confs, o_gpos_confs = [], [], [], []
        for tw in twins_by_n[n]:
            cls = tw["clauses"]
            bb = tw["bb"]
            bb_lits = [v if val == 1 else -v for v, val in bb.items()]
            ordered = order_backbone_candidates(n, cls, bb_lits, [tw["c_idx"]])
            sol_i = IncrementalCDCL(n, cls)
            peeled = 0
            for budget, limit in ((2, 16), (6, 12), (14, 8)):
                if sol_i.unsat:
                    break
                for b in ordered[:limit]:
                    st, _ = sol_i.probe_assumption(-b, conflict_budget=budget)
                    if st in ("PEELED", "GLOBAL_UNSAT"):
                        peeled += 1
                    if st == "GLOBAL_UNSAT":
                        break
            stf, _ = sol_i.solve_remaining()
            assert stf == "UNSAT"
            o_inc_confs.append(sol_i.total_conflicts)
            o_inc_peels.append(peeled)
            # Oracle Guided CDCL (exact backbone + exact c* vars boosted)
            seed_vars = {abs(l) for l in tw["c_star"]}
            dists = bfs_var_distances(n, cls, seed_vars)
            for opp, bucket in ((True, o_gopp_confs), (False, o_gpos_confs)):
                init_act = {v: (2.0 / (1.0 + dists[v])) + (3.0 if v in seed_vars else 0.0) for v in range(1, n + 1)}
                init_ph = {abs(b): (-1 if (b > 0) == opp else 1) for b in bb_lits}
                r_o = solve_cdcl_proof(n, cls, init_activity=init_act, init_phase=init_ph)
                assert r_o.status == "UNSAT"
                bucket.append(r_o.conflicts)
        base_c = results["critical_unsat"][n]["baseline"]["mean_conf"]
        oracle_res[n] = {
            "base_conf": base_c,
            "oracle_inc_conf": statistics.mean(o_inc_confs),
            "oracle_inc_delta_pct": ((statistics.mean(o_inc_confs) - base_c) / base_c) * 100.0,
            "oracle_inc_peeled": statistics.mean(o_inc_peels),
            "oracle_guided_opp_conf": statistics.mean(o_gopp_confs),
            "oracle_guided_opp_delta_pct": ((statistics.mean(o_gopp_confs) - base_c) / base_c) * 100.0,
            "oracle_guided_pos_conf": statistics.mean(o_gpos_confs),
            "oracle_guided_pos_delta_pct": ((statistics.mean(o_gpos_confs) - base_c) / base_c) * 100.0,
        }
        or_n = oracle_res[n]
        print(
            f"  [Oracle-BB  n={n}      k={len(suite):2d}] Base={base_c:6.1f}c | "
            f"Oracle-Inc={or_n['oracle_inc_conf']:6.1f}c ({or_n['oracle_inc_delta_pct']:+5.1f}%, peel={or_n['oracle_inc_peeled']:.1f}) | "
            f"Oracle-G-Opp={or_n['oracle_guided_opp_conf']:6.1f}c ({or_n['oracle_guided_opp_delta_pct']:+5.1f}%) | "
            f"Oracle-G-Pos={or_n['oracle_guided_pos_conf']:6.1f}c ({or_n['oracle_guided_pos_delta_pct']:+5.1f}%)"
        )
    results["oracle_backbone"] = oracle_res

    # B) General unfiltered Diamond-UNSAT (n=30, 40, 50) + Soundness audit on Diamond-SAT
    ns_gen = [30, 40, 50]
    for n in ns_gen:
        target_u = 10 if n <= 40 else 8
        target_s = 3 if n <= 40 else 2
        unsats: List[Tuple[int, int, List[Clause], str]] = []
        sats: List[Tuple[int, int, List[Clause], str]] = []
        sd = 200000 + n * 2000
        # For n=50, SAT at d=6 is rare, so collect UNSATs and also search a few SATs (or bounded)
        attempts = 0
        while (len(unsats) < target_u or (len(sats) < target_s and attempts < 80)):
            res = generate_diamond_3sat(n, sd, d=6, require_trivial_aut=True)
            sd += 1
            attempts += 1
            if res is None:
                continue
            nv, cls = res
            r = solve_cdcl_2wl(nv, cls)
            if r.status == "UNSAT" and len(unsats) < target_u:
                unsats.append((nv, sd - 1, cls, "UNSAT"))
            elif r.status == "SAT" and len(sats) < target_s:
                sats.append((nv, sd - 1, cls, "SAT"))
        # If no natural SAT at d=6 for n=50, construct verified 1-clause-deleted SATs from critical/MUS-1
        if len(sats) < target_s:
            for nv, sdu, cls, _ in unsats:
                if len(sats) >= target_s:
                    break
                # Remove 2 clauses until SAT for soundness check
                sub = list(cls)
                for _ in range(15):
                    sub = sub[:-1]
                    if solve_cdcl_2wl(nv, sub).status == "SAT":
                        sats.append((nv, sdu + 50000, sub, "SAT"))
                        break

        results["general_unsat"][n] = eval_suite(f"Gen-UNSAT  n={n}", unsats)
        results["sat_soundness"][n] = eval_suite(f"SAT-Audit  n={n}", sats)

    # Fit beta scaling across n = 30, 40, 50 on General UNSAT
    for name in ("baseline", "bp_stateless", "bp_incremental", "bp_guided_opp", "bp_guided_pos"):
        ys = [results["general_unsat"][n][name]["mean_conf"] for n in ns_gen]
        fit = fit_beta_scaling(ns_gen, ys)
        results["scaling"][name] = fit
        print(f"  Scaling n=30..50 [{name:15s}]: beta = {fit['beta']:.5f} +- {fit['se_beta']:.5f} (R2={fit['r2']:.4f})")

    return results


# ============================================================================
# MAIN ORCHESTRATION
# ============================================================================

def main():
    t_start = time.perf_counter()
    print("=" * 88)
    print("TRACK 29: LAST-CLAUSE SURGERY ON DIAMOND-3SAT (d+=d-=6, m=4n, |Aut|=1)")
    print("=" * 88)

    # Collect critical twin datasets for n = 12, 16, 20, 24, 30, 40
    twins_by_n: Dict[int, List[Dict[str, Any]]] = {}
    census_by_n: Dict[int, Dict[str, Any]] = {}
    targets = {12: 10, 16: 10, 20: 10, 24: 10, 30: 10, 40: 8}
    for n, k in targets.items():
        t0 = time.perf_counter()
        twins, census = collect_critical_diamond_twins(n, target_count=k, seed_start=90000 + n * 1000)
        twins_by_n[n] = twins
        census_by_n[n] = census
        print(
            f"  Collected {len(twins):2d} critical twins at n={n:2d} "
            f"(UNSAT scanned={census['unsat_seen']:2d}, SAT={census['sat_seen']:2d}, "
            f"crit_frac={census['frac_unsat_with_crit']*100:5.1f}%) in {time.perf_counter()-t0:.2f}s"
        )

    s1 = run_surgery_1(twins_by_n, census_by_n)
    s2 = run_surgery_2(twins_by_n)
    s3 = run_surgery_3(twins_by_n)
    s4 = run_surgery_4(twins_by_n)

    total_sec = time.perf_counter() - t_start
    print("\n" + "=" * 88)
    print(f"ALL 4 SURGERIES COMPLETED IN {total_sec:.2f}s (100% SOUNDNESS VERIFIED)")
    print("=" * 88)

    payload = {
        "total_sec": total_sec,
        "surgery1": s1,
        "surgery2": s2,
        "surgery3": s3,
        "surgery4": s4,
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
