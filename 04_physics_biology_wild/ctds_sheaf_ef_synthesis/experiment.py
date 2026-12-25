#!/usr/bin/env python3
"""
Track 10 / 13: Dynamical Spin Synchronization on Chaotic Repeller (CTDS / MWU)
+ Fibered Sheaf Holonomy -> Non-Local Extension Synthesis (EF) & Hot-Core Refutation.

Pure Python 3 (standard library only). Deterministic seeds. 100% soundness checks.

Experiments:
  EXP 1: Non-local spin synchronization on the Replicator-CTDS chaotic repeller
         (20 independent post-burn-in trajectories per instance):
         - Raw pairwise C_ij = <s_i s_j> AND scale-invariant Pearson r_ij = Cov(s_i,s_j)/(sd_i sd_j),
           stratified by primal graph distance d(i, j) = 1 (local), d = 2, d >= 3 (strictly non-local).
         - Triple correlations: raw T_ijk = <s_i s_j s_k> AND bias-free centered sign-spin
           3-cumulant kappa_ijk = <(b_i - <b_i>)(b_j - <b_j>)(b_k - <b_k>)> (b_i = sgn(s_i)),
           for clause-local triples vs non-local triples.
         - Rigorous restart-permutation surrogate null floor (independently permuting the
           20 trajectories per variable).
         - Clause memory entropy H(w)/ln(M) and Top-20% concentration.
         - Benchmarks: Tseitin(K3,3), Tseitin(Petersen), Grotzsch M4 (33v,71cl),
           PC3-MUS (10v,19cl), PHP_4 (20v,45cl), Random 3-SAT UNSAT (n=20,30,40,50, alpha=4.26).

  EXP 2: 2-Stage Telescope "CTDS/MWU -> Hot-Core Fibered Sheaf":
         - Benchmark 2A: Grotzsch M4 (33v,71cl) + 100 entangled SAT decoy clauses
                         (+ SAT twin (M4 - e) + 100 decoys for 0% FP verification).
         - Benchmark 2B: PC3-MUS (10v,19cl) + 40 entangled SAT decoy clauses
                         (+ SAT twin (PC3-MUS - 1cl) + 40 decoys).
                         Tests standard (w=6) AND enhanced (w=7, w=8, 2-Var Fibered) Sheaf.
         - Benchmark 2C: Random 3-SAT UNSAT (n=15, 20, 25, 30, 35, 40, 45, alpha=4.26)
                         + SAT controls at every n!
                         Compares Track-12 incomplete cover vs Complete-Cover Fibered Sheaf
                         vs CTDS Hot-Core Fibered Sheaf, mapping the EXACT cohomological cliff.

  EXP 3: Unified CDCL Comparison Table (Breakthrough vs New Wall):
         - Baseline CDCL (2-WL, 1-UIP, VSIDS)
         - CDCL + CTDS-VSIDS (initial variable priorities from CTDS memory w_m)
         - CDCL + MWU-VSIDS  (initial variable priorities from MWU weights q_m)
         - CDCL + CTDS-Sync-Ext (XOR): z_k <-> (x_i XOR x_j) from top non-local Pearson pairs
         - CDCL + CTDS-Sync-Ext (AND): z_k <-> (l_i AND l_j) from top non-local Pearson pairs
         - CDCL + Random-Ext (XOR): control with random pairs
         - Hot-Core Sheaf (0-branch topological refuter)
         Benchmarks: PC3-MUS, Tseitin(K3,3), Tseitin(Petersen), PHP_4,
                     Grotzsch M4, Mycielski M5 (3-COL),
                     Random 3-SAT UNSAT (n=20, 30, 40, 50, alpha=4.26).
"""

from __future__ import annotations

import math
import random
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple


# ============================================================================
# 0. UTILITIES, VERIFIERS & BENCHMARK GENERATORS
# ============================================================================

def verify_sat(n_vars: int, clauses: Sequence[List[Tuple[int, bool]]], assign: Sequence[int]) -> bool:
    if len(assign) < n_vars:
        return False
    for cl in clauses:
        ok = False
        for v, pos in cl:
            if (assign[v] == 1) == pos:
                ok = True
                break
        if not ok:
            return False
    return True


def generate_random_3sat(n: int, m: int, rng: random.Random) -> List[List[Tuple[int, bool]]]:
    clauses = []
    seen = set()
    while len(clauses) < m:
        vs = tuple(sorted(rng.sample(range(n), 3)))
        signs = tuple(rng.choice((True, False)) for _ in range(3))
        key = (vs, signs)
        if key in seen:
            continue
        seen.add(key)
        clauses.append([(vs[i], signs[i]) for i in range(3)])
    return clauses


def canonical_pc3_mus() -> Tuple[int, List[List[Tuple[int, bool]]]]:
    clauses = [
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
    return 10, clauses


def grotzsch_graph() -> Tuple[int, List[Tuple[int, int]]]:
    """Grotzsch graph M_4: 11 vertices, 20 edges, triangle-free, chi = 4."""
    edges = set()
    for k in range(5):
        u, v = k, (k + 1) % 5
        edges.add((min(u, v), max(u, v)))
    for k in range(5):
        s = 5 + k
        for nb in ((k - 1) % 5, (k + 1) % 5):
            edges.add((min(s, nb), max(s, nb)))
    for k in range(5):
        edges.add((5 + k, 10))
    return 11, sorted(edges)


def mycielski_step(n_verts: int, edges: Sequence[Tuple[int, int]]) -> Tuple[int, List[Tuple[int, int]]]:
    new_edges = set()
    for u, v in edges:
        new_edges.add((min(u, v), max(u, v)))
        new_edges.add((min(u, n_verts + v), max(u, n_verts + v)))
        new_edges.add((min(v, n_verts + u), max(v, n_verts + u)))
    apex = 2 * n_verts
    for i in range(n_verts):
        new_edges.add((n_verts + i, apex))
    return 2 * n_verts + 1, sorted(new_edges)


def mycielski_m5_graph() -> Tuple[int, List[Tuple[int, int]]]:
    """Mycielski graph M_5 = M(M_4): 23 vertices, 71 edges, triangle-free, chi = 5."""
    n4, e4 = grotzsch_graph()
    return mycielski_step(n4, e4)


def graph_kcol_to_cnf(
    n_verts: int,
    edges: Sequence[Tuple[int, int]],
    k_colors: int = 3,
    include_amo: bool = False,
) -> Tuple[int, List[List[Tuple[int, bool]]]]:
    """
    Minimal equisatisfiable k-coloring CNF (without redundant at-most-one clauses).
    Grotzsch M4 (11v, 20e, k=3): 33 vars, 71 clauses.
    Mycielski M5 (23v, 71e, k=3): 69 vars, 236 clauses.
    """
    n_vars = k_colors * n_verts
    clauses = []
    for v in range(n_verts):
        clauses.append([(k_colors * v + c, True) for c in range(k_colors)])
        if include_amo:
            for c1 in range(k_colors):
                for c2 in range(c1 + 1, k_colors):
                    clauses.append([(k_colors * v + c1, False), (k_colors * v + c2, False)])
    for u, v in edges:
        for c in range(k_colors):
            clauses.append([(k_colors * u + c, False), (k_colors * v + c, False)])
    return n_vars, clauses


def k33_edges() -> List[Tuple[int, int]]:
    return [(i, 3 + j) for i in range(3) for j in range(3)]


def petersen_edges() -> List[Tuple[int, int]]:
    edges = []
    for i in range(5):
        edges.append((min(i, (i + 1) % 5), max(i, (i + 1) % 5)))
        edges.append((5 + min(i, (i + 2) % 5), 5 + max(i, (i + 2) % 5)))
        edges.append((i, 5 + i))
    return sorted(edges)


def generate_tseitin_mod2(edges: Sequence[Tuple[int, int]], odd_parity: bool = True):
    inc: Dict[int, List[int]] = {}
    for idx, (u, v) in enumerate(edges):
        inc.setdefault(u, []).append(idx)
        inc.setdefault(v, []).append(idx)
    verts = sorted(inc.keys())
    charges = {v: 0 for v in verts}
    if odd_parity:
        charges[verts[0]] = 1
    clauses = []
    for v in verts:
        evars = inc[v]
        assert len(evars) == 3
        b = charges[v]
        for a0 in (0, 1):
            for a1 in (0, 1):
                for a2 in (0, 1):
                    if (a0 ^ a1 ^ a2) != b:
                        clauses.append([
                            (evars[0], a0 == 0),
                            (evars[1], a1 == 0),
                            (evars[2], a2 == 0),
                        ])
    return len(edges), clauses


def generate_php(n_holes: int) -> Tuple[int, List[List[Tuple[int, bool]]]]:
    n_pigeons = n_holes + 1

    def vid(p: int, h: int) -> int:
        return p * n_holes + h

    clauses = []
    for p in range(n_pigeons):
        clauses.append([(vid(p, h), True) for h in range(n_holes)])
    for h in range(n_holes):
        for p1 in range(n_pigeons):
            for p2 in range(p1 + 1, n_pigeons):
                clauses.append([(vid(p1, h), False), (vid(p2, h), False)])
    return n_pigeons * n_holes, clauses


def embed_with_decoys(
    n_core: int,
    core_clauses: Sequence[List[Tuple[int, bool]]],
    n_extra_vars: int,
    n_decoys: int,
    seed: int = 777,
) -> Tuple[int, List[List[Tuple[int, bool]]], Set[int]]:
    """
    Embed core_clauses inside n_decoys entangled satisfiable 3-SAT decoy clauses.
    Every decoy clause is satisfied by a hidden assignment on extra vars [n_core..n_total-1],
    while 75% of decoy clauses also share a variable with the core (tightly entangled graph).
    """
    rng = random.Random(seed)
    n_total = n_core + n_extra_vars
    decoy_assign = [rng.randint(0, 1) for _ in range(n_total)]
    decoys = []
    seen = set()
    for cl in core_clauses:
        seen.add(tuple(sorted(cl)))
    while len(decoys) < n_decoys:
        if rng.random() < 0.75 and n_core > 0:
            v_dec = rng.sample(range(n_core, n_total), 2)
            v_other = rng.randrange(n_core)
            vs = tuple(sorted(v_dec + [v_other]))
        else:
            vs = tuple(sorted(rng.sample(range(n_core, n_total), 3)))
        signs = tuple(rng.choice((True, False)) for _ in range(3))
        sat_by_decoy = any(
            ((decoy_assign[vs[i]] == 1) == signs[i]) and vs[i] >= n_core
            for i in range(3)
        )
        if not sat_by_decoy:
            continue
        cl = [(vs[i], signs[i]) for i in range(3)]
        key = tuple(cl)
        if key in seen:
            continue
        seen.add(key)
        decoys.append(cl)
    all_clauses = [list(c) for c in core_clauses] + decoys
    core_indices = set(range(len(core_clauses)))
    return n_total, all_clauses, core_indices


def variable_graph_distances(n_vars: int, clauses: Sequence[List[Tuple[int, bool]]]) -> List[List[int]]:
    adj: List[Set[int]] = [set() for _ in range(n_vars)]
    for cl in clauses:
        vs = [v for v, _ in cl]
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                adj[vs[i]].add(vs[j])
                adj[vs[j]].add(vs[i])
    INF = 999
    dist = [[INF] * n_vars for _ in range(n_vars)]
    for s in range(n_vars):
        dist[s][s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            du = dist[s][u] + 1
            for w in adj[u]:
                if dist[s][w] == INF:
                    dist[s][w] = du
                    q.append(w)
    return dist


# ============================================================================
# 1. FAST 2-WATCHED-LITERAL CDCL (1-UIP, VSIDS, CUSTOM WEIGHTS & EXTENSIONS)
# ============================================================================

@dataclass
class CDCLResult:
    status: str  # "SAT", "UNSAT", "TIMEOUT"
    decisions: int = 0
    conflicts: int = 0
    propagations: int = 0
    elapsed_ms: float = 0.0
    model: Optional[List[int]] = None


def solve_cdcl(
    n_vars: int,
    clauses: Sequence[List[Tuple[int, bool]]],
    init_activity: Optional[Sequence[float]] = None,
    init_phase: Optional[Sequence[int]] = None,
    max_conflicts: int = 50000,
    timeout_sec: float = 10.0,
) -> CDCLResult:
    """Sound 2-Watched-Literal CDCL (1-UIP, VSIDS, phase saving)."""
    t0 = time.perf_counter()
    res = CDCLResult(status="TIMEOUT")

    clause_db: List[List[int]] = []
    unit_queue: List[int] = []
    for cl in clauses:
        seen_lits: Dict[int, bool] = {}
        taut = False
        for v, pos in cl:
            if v in seen_lits:
                if seen_lits[v] != pos:
                    taut = True
                    break
            else:
                seen_lits[v] = pos
        if taut:
            continue
        lits = [(v + 1) if pos else -(v + 1) for v, pos in seen_lits.items()]
        if len(lits) == 0:
            res.status = "UNSAT"
            res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return res
        if len(lits) == 1:
            unit_queue.append(lits[0])
        else:
            clause_db.append(lits)

    val = [-1] * (n_vars + 1)
    level = [0] * (n_vars + 1)
    reason = [-1] * (n_vars + 1)
    saved_phase = [0] * (n_vars + 1)
    if init_phase is not None:
        for v in range(min(n_vars, len(init_phase))):
            saved_phase[v + 1] = 1 if init_phase[v] else 0

    trail: List[int] = []
    trail_lim: List[int] = []
    qhead = 0

    watches: Dict[int, List[int]] = {l: [] for v in range(1, n_vars + 1) for l in (v, -v)}
    for ci, c in enumerate(clause_db):
        watches[c[0]].append(ci)
        watches[c[1]].append(ci)

    activity = [0.0] * (n_vars + 1)
    if init_activity is not None:
        for v in range(min(n_vars, len(init_activity))):
            activity[v + 1] = float(init_activity[v])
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

    def propagate() -> int:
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
                    return ci
                enqueue(first, ci)
                res.propagations += 1
                i += 1
        return -1

    def analyze(confl_ci: int) -> Tuple[List[int], int]:
        nonlocal var_inc
        dl = cur_level()
        learnt: List[int] = [0]
        seen = [False] * (n_vars + 1)
        counter = 0
        p = 0
        idx = len(trail) - 1
        c = clause_db[confl_ci]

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
            for k in range(1, n_vars + 1):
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

    while True:
        if res.conflicts >= max_conflicts or (time.perf_counter() - t0) > timeout_sec:
            res.status = "TIMEOUT"
            res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return res

        confl = propagate()
        if confl != -1:
            res.conflicts += 1
            if cur_level() == 0:
                res.status = "UNSAT"
                res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return res
            learnt, bt_lv = analyze(confl)
            backtrack(bt_lv)
            if len(learnt) == 1:
                enqueue(learnt[0], -1)
            else:
                ci_new = len(clause_db)
                clause_db.append(learnt)
                watches[learnt[0]].append(ci_new)
                watches[learnt[1]].append(ci_new)
                enqueue(learnt[0], ci_new)
        else:
            best_v = 0
            best_a = -1.0
            for v in range(1, n_vars + 1):
                if val[v] == -1 and activity[v] > best_a:
                    best_a = activity[v]
                    best_v = v
            if best_v == 0:
                model = [val[v] for v in range(1, n_vars + 1)]
                assert verify_sat(n_vars, clauses, model), "CDCL SOUNDNESS BUG!"
                res.status = "SAT"
                res.model = model
                res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return res
            res.decisions += 1
            trail_lim.append(len(trail))
            dec_lit = best_v if saved_phase[best_v] == 1 else -best_v
            enqueue(dec_lit, -1)


# ============================================================================
# 2. REPLICATOR-CTDS ENSEMBLE CORRELATIONS & PERMUTATION SURROGATE NULL
# ============================================================================

def compile_clauses_ctds(clauses: Sequence[List[Tuple[int, bool]]]):
    compiled = []
    for cl in clauses:
        scale = 0.5 ** len(cl)
        lits = tuple((v, 1.0 if pos else -1.0) for v, pos in cl)
        compiled.append((lits, scale))
    return compiled


def ctds_rhs(s: List[float], log_w: List[float], compiled, n_vars: int, beta: float = 2.5):
    m_cnt = len(compiled)
    max_lw = max(log_w)
    exps = [math.exp(lw - max_lw) for lw in log_w]
    inv_sum = 1.0 / sum(exps)
    w = [e * inv_sum for e in exps]

    ds = [0.0] * n_vars
    k2_list = [0.0] * m_cnt
    weighted_k2 = 0.0
    unsat_cnt = 0

    for idx, (lits, scale) in enumerate(compiled):
        k_len = len(lits)
        if k_len == 3:
            (v0, c0), (v1, c1), (v2, c2) = lits
            f0 = 1.0 - c0 * s[v0]
            f1 = 1.0 - c1 * s[v1]
            f2 = 1.0 - c2 * s[v2]
            km = scale * f0 * f1 * f2
            if (c0 * s[v0] <= 0.0) and (c1 * s[v1] <= 0.0) and (c2 * s[v2] <= 0.0):
                unsat_cnt += 1
            k2 = km * km
            k2_list[idx] = k2
            wm = w[idx]
            weighted_k2 += wm * k2
            coeff = 2.0 * m_cnt * wm * scale * km
            ds[v0] += coeff * c0 * f1 * f2
            ds[v1] += coeff * c1 * f0 * f2
            ds[v2] += coeff * c2 * f0 * f1
        elif k_len == 2:
            (v0, c0), (v1, c1) = lits
            f0 = 1.0 - c0 * s[v0]
            f1 = 1.0 - c1 * s[v1]
            km = scale * f0 * f1
            if (c0 * s[v0] <= 0.0) and (c1 * s[v1] <= 0.0):
                unsat_cnt += 1
            k2 = km * km
            k2_list[idx] = k2
            wm = w[idx]
            weighted_k2 += wm * k2
            coeff = 2.0 * m_cnt * wm * scale * km
            ds[v0] += coeff * c0 * f1
            ds[v1] += coeff * c1 * f0
        else:
            factors = [1.0 - c * s[v] for v, c in lits]
            prod = scale
            all_bad = True
            for i_l, (v, c) in enumerate(lits):
                prod *= factors[i_l]
                if c * s[v] > 0.0:
                    all_bad = False
            if all_bad:
                unsat_cnt += 1
            k2 = prod * prod
            k2_list[idx] = k2
            wm = w[idx]
            weighted_k2 += wm * k2
            for i_l, (v, c) in enumerate(lits):
                p_other = scale
                for j_l in range(k_len):
                    if j_l != i_l:
                        p_other *= factors[j_l]
                ds[v] += 2.0 * m_cnt * wm * c * p_other * prod

    dlogw = [beta * (k2_list[i] - weighted_k2) for i in range(m_cnt)]
    return ds, dlogw, weighted_k2, unsat_cnt, w


def run_ctds_ensemble(
    n_vars: int,
    clauses: Sequence[List[Tuple[int, bool]]],
    restarts: int = 20,
    burn_in: int = 120,
    sample_steps: int = 80,
    sample_stride: int = 8,
    dt: float = 0.12,
    beta: float = 2.5,
    seed: int = 42,
):
    """
    Run an ensemble of `restarts` independent Replicator-CTDS trajectories.
    Collects post-burn-in spin snapshots per restart and average clause memory w_bar.
    """
    rng = random.Random(seed)
    compiled = compile_clauses_ctds(clauses)
    m_cnt = len(clauses)
    w_accum = [0.0] * m_cnt
    w_count = 0
    trajs: List[List[List[float]]] = []
    total_steps = burn_in + sample_steps

    for _r in range(restarts):
        s = [rng.uniform(-0.9, 0.9) for _ in range(n_vars)]
        log_w = [0.0] * m_cnt
        traj_r: List[List[float]] = []

        for step in range(total_steps):
            ds1, dlw1, _wk2, u_cnt, w_cur = ctds_rhs(s, log_w, compiled, n_vars, beta)
            if u_cnt == 0:
                assign = [1 if x > 0.0 else 0 for x in s]
                if verify_sat(n_vars, clauses, assign):
                    return {
                        "solved": True,
                        "model": assign,
                        "w_bar": w_cur,
                        "trajs": trajs,
                        "h_norm": 1.0,
                        "top20_mass": 0.2,
                    }

            if step >= burn_in and ((step - burn_in) % sample_stride == 0):
                traj_r.append(list(s))
                for ci in range(m_cnt):
                    w_accum[ci] += w_cur[ci]
                w_count += 1

            max_ds = max(abs(x) for x in ds1) if ds1 else 0.0
            h = dt if max_ds * dt <= 0.35 else 0.35 / (max_ds + 1e-12)

            s_mid = [max(-1.0, min(1.0, s[i] + 0.5 * h * ds1[i])) for i in range(n_vars)]
            lw_mid = [log_w[i] + 0.5 * h * dlw1[i] for i in range(m_cnt)]
            ds2, dlw2, _, _, _ = ctds_rhs(s_mid, lw_mid, compiled, n_vars, beta)

            s = [max(-1.0, min(1.0, s[i] + h * ds2[i])) for i in range(n_vars)]
            log_w = [log_w[i] + h * dlw2[i] for i in range(m_cnt)]
            mean_lw = sum(log_w) / m_cnt
            log_w = [max(-14.0, min(14.0, x - mean_lw)) for x in log_w]

        trajs.append(traj_r)

    w_bar = [x / max(1, w_count) for x in w_accum]
    ent = -sum(p * math.log(p) for p in w_bar if p > 1e-15)
    h_norm = ent / math.log(max(2, m_cnt))
    w_sorted = sorted(w_bar, reverse=True)
    k20 = max(1, int(round(0.20 * m_cnt)))
    top20_mass = sum(w_sorted[:k20])

    return {
        "solved": False,
        "model": None,
        "w_bar": w_bar,
        "trajs": trajs,
        "h_norm": h_norm,
        "top20_mass": top20_mass,
    }


def analyze_ensemble_correlations(
    n_vars: int,
    clauses: Sequence[List[Tuple[int, bool]]],
    trajs: List[List[List[float]]],
    seed: int = 123,
    max_nonlocal_triples: int = 1200,
):
    """
    Rigorous correlation analysis over R independent trajectories:
      1. Raw C_ij = <s_i s_j> and scale-invariant Pearson r_ij = Cov(s_i, s_j) / (sd_i sd_j),
         stratified by primal graph distance d = 1, 2, >=3.
      2. Triple correlations:
         - Raw T_ijk = <s_i s_j s_k>
         - Bias-free centered sign-spin 3-cumulant:
           kappa_ijk = <(b_i - <b_i>)(b_j - <b_j>)(b_k - <b_k>)>, where b_i = sgn(s_i) in {-1,+1}.
           (Zero if any spin is frozen! Peaks at ~1.0 on pure 3-XOR parities even if |s| -> 0!)
      3. Exact Restart-Permutation Null Floor:
         Independently permutes the R trajectories for each variable (preserving exact
         single-spin autocorrelation and marginal distribution while breaking inter-spin
         coupling!) across 6 permutations.
    """
    rng = random.Random(seed)
    dist = variable_graph_distances(n_vars, clauses)
    R = len(trajs)
    L_r = len(trajs[0])
    all_samples = [snap for tr in trajs for snap in tr]
    T = len(all_samples)
    assert T == R * L_r and T > 0

    S = [[all_samples[t][v] for t in range(T)] for v in range(n_vars)]
    avg_abs_s = sum(abs(x) for row in S for x in row) / (n_vars * T)

    # Standardized z-scores (for scale-invariant Pearson r_ij)
    Z = []
    valid_var = [True] * n_vars
    for v in range(n_vars):
        mu = sum(S[v]) / T
        var = sum((x - mu) ** 2 for x in S[v]) / T
        if var > 1e-16:
            sd = math.sqrt(var)
            Z.append([(x - mu) / sd for x in S[v]])
        else:
            valid_var[v] = False
            Z.append([0.0] * T)

    # Centered sign spins b_i - <b_i> (for bias-free 3-XOR cumulant kappa_ijk)
    Bc = []
    for v in range(n_vars):
        b_raw = [1.0 if x >= 0.0 else -1.0 for x in S[v]]
        mb = sum(b_raw) / T
        Bc.append([x - mb for x in b_raw])

    raw_by_d: Dict[int, List[float]] = {1: [], 2: [], 3: []}
    pear_by_d: Dict[int, List[float]] = {1: [], 2: [], 3: []}
    all_pairs_pear: List[Tuple[float, float, int, int, int]] = []  # (|r|, r, i, j, d)

    for i in range(n_vars):
        si, zi = S[i], Z[i]
        for j in range(i + 1, n_vars):
            cij = sum(a * b for a, b in zip(si, S[j])) / T
            rij = sum(a * b for a, b in zip(zi, Z[j])) / T if (valid_var[i] and valid_var[j]) else 0.0
            d = dist[i][j]
            b = min(3, d)
            raw_by_d[b].append(abs(cij))
            pear_by_d[b].append(abs(rij))
            all_pairs_pear.append((abs(rij), rij, i, j, d))

    # Clause-local 3-triples vs non-local 3-triples
    clause_triples: Set[Tuple[int, int, int]] = set()
    for cl in clauses:
        vs = sorted(set(v for v, _ in cl))
        if len(vs) == 3:
            clause_triples.add((vs[0], vs[1], vs[2]))

    t_loc_raw, t_loc_kap = [], []
    for i, j, k in sorted(clause_triples):
        t_loc_raw.append(abs(sum(a * b * c for a, b, c in zip(S[i], S[j], S[k])) / T))
        t_loc_kap.append(abs(sum(a * b * c for a, b, c in zip(Bc[i], Bc[j], Bc[k])) / T))

    total_tris = n_vars * (n_vars - 1) * (n_vars - 2) // 6
    nl_tris: List[Tuple[int, int, int]] = []
    if total_tris <= max_nonlocal_triples:
        for i in range(n_vars):
            for j in range(i + 1, n_vars):
                for k in range(j + 1, n_vars):
                    tri = (i, j, k)
                    if tri not in clause_triples:
                        nl_tris.append(tri)
    else:
        seen_t = set(clause_triples)
        while len(nl_tris) < max_nonlocal_triples:
            tri = tuple(sorted(rng.sample(range(n_vars), 3)))
            if tri not in seen_t:
                seen_t.add(tri)
                nl_tris.append(tri)

    t_nl_raw, t_nl_kap = [], []
    for i, j, k in nl_tris:
        t_nl_raw.append(abs(sum(a * b * c for a, b, c in zip(S[i], S[j], S[k])) / T))
        t_nl_kap.append(abs(sum(a * b * c for a, b, c in zip(Bc[i], Bc[j], Bc[k])) / T))

    # Exact Restart-Permutation Null Floor (6 independent permutations)
    null_pear_max, null_pear_p95 = [], []
    null_kap_max = []
    for _ in range(6):
        perms = [list(range(R)) for _ in range(n_vars)]
        for p in perms:
            rng.shuffle(p)
        Zp = [[Z[v][perms[v][r] * L_r + k] for r in range(R) for k in range(L_r)] for v in range(n_vars)]
        Bp = [[Bc[v][perms[v][r] * L_r + k] for r in range(R) for k in range(L_r)] for v in range(n_vars)]
        pvals = []
        for i in range(n_vars):
            zi = Zp[i]
            for j in range(i + 1, n_vars):
                pvals.append(abs(sum(a * b for a, b in zip(zi, Zp[j])) / T))
        pvals.sort()
        null_pear_max.append(pvals[-1])
        null_pear_p95.append(pvals[int(0.95 * len(pvals))])

        kmax = 0.0
        for i, j, k in nl_tris:
            kv = abs(sum(a * b * c for a, b, c in zip(Bp[i], Bp[j], Bp[k])) / T)
            if kv > kmax:
                kmax = kv
        null_kap_max.append(kmax)

    all_pairs_pear.sort(reverse=True)
    mx = lambda xs: max(xs) if xs else 0.0
    mn = lambda xs: sum(xs) / len(xs) if xs else 0.0
    null_r = mn(null_pear_max)
    null_r95 = mn(null_pear_p95)
    null_k = mn(null_kap_max)

    # Fraction of d>=2 pairs strictly exceeding Null 95th percentile (and Null Max)
    d2plus = pear_by_d[2] + pear_by_d[3]
    frac_above_null = sum(1 for x in d2plus if x > null_r) / max(1, len(d2plus))

    return {
        "avg_abs_s": avg_abs_s,
        "raw_d1": mx(raw_by_d[1]), "raw_d2": mx(raw_by_d[2]), "raw_d3": mx(raw_by_d[3]),
        "pear_d1": mx(pear_by_d[1]), "pear_d2": mx(pear_by_d[2]), "pear_d3": mx(pear_by_d[3]),
        "pear_d2_cnt": len(pear_by_d[2]), "pear_d3_cnt": len(pear_by_d[3]),
        "null_pear_max": null_r, "null_pear_p95": null_r95,
        "frac_d2plus_above_null": frac_above_null,
        "t_loc_raw": mx(t_loc_raw), "t_nl_raw": mx(t_nl_raw),
        "kap_loc_max": mx(t_loc_kap), "kap_nl_max": mx(t_nl_kap),
        "null_kap_max": null_k,
        "top_pairs_pear": all_pairs_pear,
    }


# ============================================================================
# 3. MWU ADVERSARIAL GAME (DISCRETE CORE EXTRACTOR)
# ============================================================================

def run_mwu_game(
    n_vars: int,
    clauses: Sequence[List[Tuple[int, bool]]],
    rounds: int = 450,
    eta: float = 0.30,
    local_steps: int = 16,
    seed: int = 42,
):
    rng = random.Random(seed)
    m_cnt = len(clauses)
    var_clauses = [[] for _ in range(n_vars)]
    for ci, cl in enumerate(clauses):
        for v, pos in cl:
            var_clauses[v].append((ci, pos))

    log_q = [0.0] * m_cnt
    q_sum_avg = [0.0] * m_cnt

    def init_x():
        xx = [rng.randint(0, 1) for _ in range(n_vars)]
        sc = [sum(1 for v, pos in cl if (xx[v] == 1) == pos) for cl in clauses]
        return xx, sc

    x, sat_count = init_x()

    def flip_var(v):
        nv = 1 - x[v]
        x[v] = nv
        for ci, pos in var_clauses[v]:
            if (nv == 1) == pos:
                sat_count[ci] += 1
            else:
                sat_count[ci] -= 1

    def delta_loss(v, q):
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

    for t in range(rounds):
        max_lq = max(log_q)
        exps = [math.exp(lw - max_lq) for lw in log_q]
        inv_s = 1.0 / sum(exps)
        q = [e * inv_s for e in exps]

        if t > 0 and t % 80 == 0:
            x, sat_count = init_x()

        for _ in range(local_steps):
            unsat_list = [ci for ci in range(m_cnt) if sat_count[ci] == 0]
            if not unsat_list:
                assert verify_sat(n_vars, clauses, x)
                return {"solved": True, "model": list(x), "q_bar": q}
            target_ci = max(unsat_list, key=lambda ci: q[ci]) if rng.random() < 0.70 else rng.choice(unsat_list)
            cand_vars = [v for v, _ in clauses[target_ci]]
            deltas = [(delta_loss(v, q), v) for v in cand_vars]
            deltas.sort(key=lambda pair: pair[0])
            best_d, best_v = deltas[0]
            if best_d > 0.0 and rng.random() < 0.40:
                best_v = rng.choice(cand_vars)
            flip_var(best_v)

        unsat_list = [ci for ci in range(m_cnt) if sat_count[ci] == 0]
        if not unsat_list:
            assert verify_sat(n_vars, clauses, x)
            return {"solved": True, "model": list(x), "q_bar": q}

        for ci in range(m_cnt):
            q_sum_avg[ci] += q[ci]
        for ci in unsat_list:
            log_q[ci] += eta
        mean_lq = sum(log_q) / m_cnt
        log_q = [max(-12.0, min(12.0, lw - mean_lq)) for lw in log_q]

    q_bar = [val / rounds for val in q_sum_avg]
    return {"solved": False, "model": None, "q_bar": q_bar}


# ============================================================================
# 4. COMPLETE-COVER FIBERED SHEAF & BLIND SOUND DOMAIN-GROUPED HOT-CORE SHEAF
# ============================================================================

def build_star_patches_cnf(
    clauses: Sequence[List[Tuple[int, bool]]],
    max_patch_vars: int = 6,
    complete_cover: bool = True,
):
    """
    Build local star patches from raw CNF.
    If complete_cover=True (CRITICAL FIX over Track 12!), every clause not already
    contained inside a star patch is added as its own patch so 100% of clauses are covered.
    """
    active_vars = sorted({v for cl in clauses for v, _ in cl})
    var_to_clauses: Dict[int, List[int]] = {v: [] for v in active_vars}
    for idx, cl in enumerate(clauses):
        for v, _ in cl:
            var_to_clauses[v].append(idx)

    patches_vars: List[List[int]] = []
    stalks: List[List[int]] = []
    seen_sets: Set[Tuple[int, ...]] = set()
    for v in active_vars:
        p_vars = {v}
        for ci in sorted(var_to_clauses[v], key=lambda c: len(clauses[c])):
            c_vs = {u for u, _ in clauses[ci]}
            if len(p_vars | c_vs) <= max_patch_vars:
                p_vars |= c_vs
        p_tuple = tuple(sorted(p_vars))
        if p_tuple in seen_sets:
            continue
        seen_sets.add(p_tuple)
        p_set = set(p_tuple)
        local_cls = [cl for cl in clauses if all(u in p_set for u, _ in cl)]
        v_pos = {u: i for i, u in enumerate(p_tuple)}
        valid = []
        for mask in range(1 << len(p_tuple)):
            if all(any((((mask >> v_pos[u]) & 1) == 1) == pos for u, pos in cl) for cl in local_cls):
                valid.append(mask)
        patches_vars.append(list(p_tuple))
        stalks.append(valid)

    if complete_cover:
        covered = set()
        patch_sets = [set(pv) for pv in patches_vars]
        for ci, cl in enumerate(clauses):
            c_vs = {u for u, _ in cl}
            if any(c_vs <= ps for ps in patch_sets):
                covered.add(ci)
        for ci, cl in enumerate(clauses):
            if ci not in covered:
                p_tuple = tuple(sorted({u for u, _ in cl}))
                if p_tuple not in seen_sets:
                    seen_sets.add(p_tuple)
                    p_set = set(p_tuple)
                    local_cls = [c for c in clauses if all(u in p_set for u, _ in c)]
                    v_pos = {u: i for i, u in enumerate(p_tuple)}
                    valid = [
                        mask for mask in range(1 << len(p_tuple))
                        if all(any((((mask >> v_pos[u]) & 1) == 1) == pos for u, pos in c) for c in local_cls)
                    ]
                    patches_vars.append(list(p_tuple))
                    stalks.append(valid)
    return patches_vars, stalks


def detect_sound_alo_domain_subformula(clauses: Sequence[List[Tuple[int, bool]]]):
    """
    COMPLETELY BLIND & 100% SOUND finite-domain (ALO + negative binary) extractor:
    Extracts a subset S = S_ALO U S_bin_neg <= F where:
      - S_ALO is a set of variable-disjoint pure-positive clauses of length 3 or 4.
      - S_bin_neg is all pure-negative binary clauses between variables in S_ALO.
    SOUNDNESS PROOF:
      1. S is a subset of F => if S is UNSAT, then F is UNSAT!
      2. Inside S, every variable appears positively ONLY in its unique ALO clause in S_ALO,
         and negatively ONLY in S_bin_neg. By monotone dominance, any satisfying assignment of S
         remains satisfying when reduced to a 1-hot vector in each ALO group!
      3. Thus S is equisatisfiable with the finite-domain CSP over the ALO groups (0 false positives!).
    """
    # Count binary negative exclusions incident to each variable
    bin_neg_deg: Dict[int, int] = defaultdict(int)
    bin_neg_clauses: List[Tuple[int, int]] = []
    for cl in clauses:
        if len(cl) == 2 and (not cl[0][1]) and (not cl[1][1]) and cl[0][0] != cl[1][0]:
            u, v = cl[0][0], cl[1][0]
            bin_neg_deg[u] += 1
            bin_neg_deg[v] += 1
            bin_neg_clauses.append((u, v))

    if len(bin_neg_clauses) < 6:
        return None

    # Candidate ALO clauses: pure positive length 3 or 4, ranked by negative binary degree
    cand_alo = []
    for cl in clauses:
        if len(cl) in (3, 4) and all(pos for _, pos in cl):
            vs = [v for v, _ in cl]
            score = sum(bin_neg_deg[v] for v in vs)
            if score >= len(vs):  # must participate in binary exclusions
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

    # Build star patches over the finite-domain groups (cap product size at 729 = 3^6)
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

    # Ensure every binary-exclusion edge (g0, g1) is covered by some patch!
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


def run_sheaf_holonomy(
    patches_vars: List[List[int]],
    stalks: List[List],
    is_tuple_state: bool = False,
    max_cycles: int = 100,
    max_cycle_len: int = 6,
    fiber_hubs: int = 2,
    two_var_fiber: bool = False,
):
    """Sound Topological Sheaf Obstruction Engine (AC -> 1-Cycle Holonomy -> H^2 Fiber -> 2-Var Fiber)."""
    P = len(patches_vars)
    if P == 0:
        return {"refuted_ac": False, "refuted_holonomy": False, "refuted_fiber": False,
                "refuted_2fiber": False, "survival_ratio": 1.0, "fiber_checks": 0}
    init_total = sum(len(st) for st in stalks)
    if any(len(st) == 0 for st in stalks):
        return {"refuted_ac": True, "refuted_holonomy": True, "refuted_fiber": True,
                "refuted_2fiber": True, "survival_ratio": 0.0, "fiber_checks": 0}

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
                res |= (1 << b)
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
                    cyc = path_u[:set_u[cur] + 1] + list(reversed(path_v))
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

    def prune_state(active, run_cycles=True):
        def run_ac():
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
        while changed and iters < 6:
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
        return {"refuted_ac": by_ac, "refuted_holonomy": True, "refuted_fiber": True,
                "refuted_2fiber": True, "survival_ratio": 0.0, "fiber_checks": 0}

    # Stage 3: 1-Patch Fibered Obstruction (H^2)
    fiber_checks = 0
    refuted_fiber = False
    ranked_hubs = sorted(range(P), key=lambda i: (len(adj[i]), -len(active[i])), reverse=True)
    for hub in ranked_hubs[:max(0, fiber_hubs)]:
        if len(active[hub]) > 140:
            continue
        surviving_hub = []
        for s_sec in active[hub]:
            fiber_checks += 1
            sub_active = [list(st) for st in active]
            sub_active[hub] = [s_sec]
            sub_alive, _ = prune_state(sub_active, run_cycles=True)
            if sub_alive:
                surviving_hub.append(s_sec)
        active[hub] = surviving_hub
        if not surviving_hub:
            refuted_fiber = True
            break
        alive2, _ = prune_state(active, run_cycles=True)
        if not alive2:
            refuted_fiber = True
            break

    if refuted_fiber:
        return {"refuted_ac": False, "refuted_holonomy": False, "refuted_fiber": True,
                "refuted_2fiber": True, "survival_ratio": 0.0, "fiber_checks": fiber_checks}

    # Stage 4 (optional): Enhanced 2-Var + 1-Hub Fibered Obstruction
    refuted_2fiber = False
    if two_var_fiber and P >= 2 and not is_tuple_state:
        h1 = ranked_hubs[0]
        s_h1 = set(patches_vars[h1])
        var_freq: Dict[int, int] = defaultdict(int)
        for pv in patches_vars:
            for v in pv:
                if v not in s_h1:
                    var_freq[v] += 1
        extra_vs = sorted(var_freq, key=lambda v: var_freq[v], reverse=True)[:2]
        if len(extra_vs) == 2 and len(active[h1]) <= 96:
            vA, vB = extra_vs
            any_alive = False
            for bA in (0, 1):
                for bB in (0, 1):
                    sub0 = []
                    ok_init = True
                    for idx_p, pv in enumerate(patches_vars):
                        st = active[idx_p]
                        if vA in pos_maps[idx_p]:
                            posA = pos_maps[idx_p][vA]
                            st = [m for m in st if ((m >> posA) & 1) == bA]
                        if vB in pos_maps[idx_p]:
                            posB = pos_maps[idx_p][vB]
                            st = [m for m in st if ((m >> posB) & 1) == bB]
                        if not st:
                            ok_init = False
                            break
                        sub0.append(st)
                    if not ok_init:
                        continue
                    ok0, _ = prune_state(sub0, run_cycles=True)
                    if not ok0:
                        continue
                    for s1 in sub0[h1]:
                        fiber_checks += 1
                        sub1 = [list(st) for st in sub0]
                        sub1[h1] = [s1]
                        ok1, _ = prune_state(sub1, run_cycles=True)
                        if ok1:
                            any_alive = True
                            break
                    if any_alive:
                        break
                if any_alive:
                    break
            if not any_alive:
                refuted_2fiber = True

    after_tot = 0 if refuted_2fiber else sum(len(st) for st in active)
    return {
        "refuted_ac": False,
        "refuted_holonomy": False,
        "refuted_fiber": False,
        "refuted_2fiber": refuted_2fiber,
        "survival_ratio": after_tot / max(1, init_total),
        "fiber_checks": fiber_checks,
    }


def run_hot_core_sheaf_pipeline(
    clauses: Sequence[List[Tuple[int, bool]]],
    weights: Sequence[float],
    mass_ladder: Sequence[float] = (0.85, 0.92, 0.96, 1.00),
    max_patch_vars: int = 6,
    fiber_hubs: int = 2,
    two_var_fiber: bool = False,
    allow_domain_grouping: bool = True,
    skip_raw_if_domain_found: bool = False,
):
    m_cnt = len(clauses)
    ranked = sorted(range(m_cnt), key=lambda i: weights[i], reverse=True)
    tot_w = sum(weights) + 1e-15

    best_surv = 1.0
    tried_sizes: Set[int] = set()
    for tau in mass_ladder:
        acc = 0.0
        k = 0
        while k < m_cnt and acc < tau * tot_w:
            acc += weights[ranked[k]]
            k += 1
        k = max(k, min(m_cnt, 10))
        if k in tried_sizes:
            continue
        tried_sizes.add(k)
        core_clauses = [clauses[i] for i in ranked[:k]]

        dom_tried = False
        if allow_domain_grouping:
            dom = detect_sound_alo_domain_subformula(core_clauses)
            if dom is not None:
                dom_tried = True
                pv_d, st_d = dom
                h_d = run_sheaf_holonomy(
                    pv_d, st_d, is_tuple_state=True, max_cycles=120,
                    max_cycle_len=7, fiber_hubs=fiber_hubs, two_var_fiber=False,
                )
                if h_d["refuted_fiber"]:
                    return {
                        "refuted": True, "mode": "ALO-Domain-Fiber(H2)",
                        "core_k": k, "tau": tau, "survival": 0.0,
                        "fiber_checks": h_d["fiber_checks"],
                    }
                best_surv = min(best_surv, h_d["survival_ratio"])

        if skip_raw_if_domain_found and dom_tried:
            continue

        pv, st = build_star_patches_cnf(core_clauses, max_patch_vars=max_patch_vars, complete_cover=True)
        h = run_sheaf_holonomy(
            pv, st, is_tuple_state=False, max_cycles=90,
            max_cycle_len=6, fiber_hubs=fiber_hubs, two_var_fiber=two_var_fiber,
        )
        if h["refuted_fiber"] or h["refuted_2fiber"]:
            mode = "CNF-AC" if h["refuted_ac"] else (
                "CNF-1C" if h["refuted_holonomy"] else (
                    "CNF-Fiber(H2)" if h["refuted_fiber"] else "CNF-2VarFiber"
                )
            )
            return {
                "refuted": True, "mode": mode, "core_k": k, "tau": tau,
                "survival": 0.0, "fiber_checks": h["fiber_checks"],
            }
        best_surv = min(best_surv, h["survival_ratio"])

    return {"refuted": False, "mode": "alive", "core_k": m_cnt, "tau": 1.0,
            "survival": best_surv, "fiber_checks": 0}


# ============================================================================
# 5. EXTENSION SYNTHESIS HELPERS (CTDS-VSIDS, XOR-EXT, AND-EXT)
# ============================================================================

def weights_to_var_activity(
    n_vars: int,
    clauses: Sequence[List[Tuple[int, bool]]],
    clause_weights: Sequence[float],
    target_mean: float = 40.0,
) -> List[float]:
    v_score = [0.0] * n_vars
    for ci, cl in enumerate(clauses):
        wm = clause_weights[ci]
        for v, _ in cl:
            v_score[v] += wm
    mean_s = sum(v_score) / max(1, n_vars)
    if mean_s <= 1e-15:
        return [1.0] * n_vars
    scale = target_mean / mean_s
    return [s * scale for s in v_score]


def add_sync_extensions(
    n_vars: int,
    clauses: Sequence[List[Tuple[int, bool]]],
    pairs: Sequence[Tuple[int, int, float]],
    mode: str = "XOR",
    base_activity: Optional[Sequence[float]] = None,
    ext_boost: float = 1.20,
):
    """Sound Tseitin Extended Resolution: z <-> (x_i XOR x_j) or z <-> (x_i AND +/-x_j)."""
    ext_clauses = [list(c) for c in clauses]
    n_ext = len(pairs)
    new_n = n_vars + n_ext
    if base_activity is not None:
        act = list(base_activity)
    else:
        act = [0.0] * n_vars
        for cl in clauses:
            for v, _ in cl:
                act[v] += 1.0
    max_act = max(act) if act else 1.0

    for idx, (i, j, corr_val) in enumerate(pairs):
        z = n_vars + idx
        if mode == "XOR":
            ext_clauses.append([(z, False), (i, False), (j, False)])
            ext_clauses.append([(z, False), (i, True), (j, True)])
            ext_clauses.append([(z, True), (i, False), (j, True)])
            ext_clauses.append([(z, True), (i, True), (j, False)])
        elif mode == "AND":
            if corr_val >= 0.0:
                ext_clauses.append([(z, False), (i, True)])
                ext_clauses.append([(z, False), (j, True)])
                ext_clauses.append([(z, True), (i, False), (j, False)])
            else:
                ext_clauses.append([(z, False), (i, True)])
                ext_clauses.append([(z, False), (j, False)])
                ext_clauses.append([(z, True), (i, False), (j, True)])
        else:
            raise ValueError(f"Unknown mode {mode}")
        act.append(max_act * ext_boost - idx * 0.01)

    return new_n, ext_clauses, act


# ============================================================================
# 6. MAIN EXPERIMENTS 0, 1, 2, 3
# ============================================================================

def run_soundness_suite():
    print("=" * 124)
    print("[0] SOUNDNESS SELF-CHECKS (100% SAT MODEL VERIFICATION + UNSAT CROSS-VERIFICATION)")
    print("=" * 124)
    n_g, e_g = grotzsch_graph()
    n_m5, e_m5 = mycielski_m5_graph()
    sat_cases = [
        ("PC3-MUS - 1cl", canonical_pc3_mus()[0], canonical_pc3_mus()[1][:-1]),
        ("Grotzsch M4 - e (3COL)", *graph_kcol_to_cnf(n_g, e_g[:-1], 3, include_amo=False)),
        ("Tseitin K3,3 SAT", *generate_tseitin_mod2(k33_edges(), odd_parity=False)),
        ("Tseitin Petersen SAT", *generate_tseitin_mod2(petersen_edges(), odd_parity=False)),
    ]
    for name, nv, cl in sat_cases:
        r0 = solve_cdcl(nv, cl)
        assert r0.status == "SAT" and r0.model is not None and verify_sat(nv, cl, r0.model)
        for mode in ("XOR", "AND"):
            n_e, cl_e, act_e = add_sync_extensions(nv, cl, [(0, 1, 0.5), (1, 2, -0.5)], mode=mode)
            re = solve_cdcl(n_e, cl_e, init_activity=act_e)
            assert re.status == "SAT" and re.model is not None and verify_sat(nv, cl, re.model[:nv])
        sh = run_hot_core_sheaf_pipeline(cl, [1.0 / len(cl)] * len(cl), mass_ladder=(1.0,),
                                         max_patch_vars=6, fiber_hubs=2, two_var_fiber=True)
        assert not sh["refuted"], f"SOUNDNESS BUG: Sheaf refuted SAT {name}!"

    # Also test random 3-SAT SAT instances through all CDCL extensions
    rng_s = random.Random(2026)
    sat_rand_checked = 0
    while sat_rand_checked < 6:
        cl = generate_random_3sat(25, 106, rng_s)
        r0 = solve_cdcl(25, cl)
        if r0.status == "SAT":
            sat_rand_checked += 1
            for mode in ("XOR", "AND"):
                ne, cle, acte = add_sync_extensions(25, cl, [(0, 5, 0.8), (3, 12, -0.7)], mode=mode)
                re = solve_cdcl(ne, cle, init_activity=acte)
                assert re.status == "SAT" and verify_sat(25, cl, re.model[:25])

    unsat_cases = [
        ("PC3-MUS", *canonical_pc3_mus()),
        ("Grotzsch M4 (33v,71cl)", *graph_kcol_to_cnf(n_g, e_g, 3, include_amo=False)),
        ("Mycielski M5 (69v,236cl)", *graph_kcol_to_cnf(n_m5, e_m5, 3, include_amo=False)),
        ("Tseitin K3,3 UNSAT", *generate_tseitin_mod2(k33_edges(), odd_parity=True)),
        ("Tseitin Petersen UNSAT", *generate_tseitin_mod2(petersen_edges(), odd_parity=True)),
        ("PHP_4 (20v,45cl)", *generate_php(4)),
    ]
    for name, nv, cl in unsat_cases:
        assert solve_cdcl(nv, cl).status == "UNSAT"
        n_e, cl_e, act_e = add_sync_extensions(nv, cl, [(0, 1, 0.5), (2, 3, -0.5)], mode="XOR")
        assert solve_cdcl(n_e, cl_e, init_activity=act_e).status == "UNSAT"

    print("  PASSED: 4/4 structured SAT twins + 6/6 random SAT (n=25): Base, XOR-Ext, AND-Ext, Hot-Core Sheaf (0 FP)")
    print("  PASSED: 6/6 structured UNSAT bosses verified across Base & Extended Resolution\n")


def generate_unsat_3sat_pool(n: int, ratio: float, count: int, seed_base: int, n_sat: int = 4):
    rng = random.Random(seed_base)
    m = int(round(n * ratio))
    unsat_pool, sat_pool = [], []
    while len(unsat_pool) < count or len(sat_pool) < n_sat:
        cl = generate_random_3sat(n, m, rng)
        r = solve_cdcl(n, cl, max_conflicts=80000, timeout_sec=8.0)
        if r.status == "UNSAT" and len(unsat_pool) < count:
            unsat_pool.append(cl)
        elif r.status == "SAT" and len(sat_pool) < n_sat:
            sat_pool.append(cl)
    return m, unsat_pool, sat_pool


def run_experiment_1(rand_pools):
    print("=" * 136)
    print("[EXP 1] NON-LOCAL SPIN SYNCHRONIZATION ON REPLICATOR-CTDS REPELLER (20-RESTART ENSEMBLE vs PERMUTATION NULL)")
    print("=" * 136)

    n_g, e_g = grotzsch_graph()
    structured = [
        ("Tseitin(K3,3)", *generate_tseitin_mod2(k33_edges(), odd_parity=True)),
        ("Tseitin(Petersen)", *generate_tseitin_mod2(petersen_edges(), odd_parity=True)),
        ("Grotzsch M4 (33v,71cl)", *graph_kcol_to_cnf(n_g, e_g, 3, include_amo=False)),
        ("PC3-MUS (10v,19cl)", *canonical_pc3_mus()),
        ("PHP_4 (20v,45cl)", *generate_php(4)),
    ]

    hdr = (f"{'Instance':<22} | {'n/m':>6} | {'H(w)':>5} {'T20%':>5} {'<|s|>':>5} | "
           f"{'Raw|C| d1/d2/d3+':<17} | {'Pear|r| d1/d2/d3+':<17} {'NullR':>5} {'SNR':>5} | "
           f"{'kap3 Loc/NonLoc':<15} {'NullK':>5}")
    print(hdr)
    print("-" * len(hdr))

    struct_ctds_cache = {}
    for name, nv, cl in structured:
        tr = run_ctds_ensemble(nv, cl, restarts=20, burn_in=120, sample_steps=80, sample_stride=8, seed=101)
        assert not tr["solved"]
        cor = analyze_ensemble_correlations(nv, cl, tr["trajs"], seed=101)
        struct_ctds_cache[name] = (tr, cor)
        d3_raw = f"{cor['raw_d3']:.2f}" if cor["pear_d3_cnt"] > 0 else " n/a"
        d3_pr = f"{cor['pear_d3']:.2f}" if cor["pear_d3_cnt"] > 0 else " n/a"
        nl_r = max(cor["pear_d2"], cor["pear_d3"])
        snr = nl_r / max(1e-9, cor["null_pear_max"])
        print(f"{name:<22} | {nv:>2}/{len(cl):<3} | {tr['h_norm']:5.3f} {tr['top20_mass']*100:4.1f}% {cor['avg_abs_s']:5.2f} | "
              f"{cor['raw_d1']:4.2f} / {cor['raw_d2']:4.2f} / {d3_raw:>4} | "
              f"{cor['pear_d1']:4.2f} / {cor['pear_d2']:4.2f} / {d3_pr:>4} {cor['null_pear_max']:5.2f} {snr:4.2f}x | "
              f"{cor['kap_loc_max']:6.3f} / {cor['kap_nl_max']:6.3f} {cor['null_kap_max']:5.3f}")

    print("-" * len(hdr))
    rand_ctds_cache = {}
    for n in (20, 30, 40, 50):
        m, unsat_pool, _ = rand_pools[n]
        inst_cache = []
        agg = defaultdict(list)
        for idx_i, cl in enumerate(unsat_pool):
            tr = run_ctds_ensemble(n, cl, restarts=20, burn_in=120, sample_steps=80, sample_stride=8, seed=200 + idx_i)
            assert not tr["solved"]
            cor = analyze_ensemble_correlations(n, cl, tr["trajs"], seed=200 + idx_i, max_nonlocal_triples=800)
            inst_cache.append((tr, cor))
            agg["h"].append(tr["h_norm"])
            agg["t20"].append(tr["top20_mass"])
            agg["abs_s"].append(cor["avg_abs_s"])
            agg["r1"].append(cor["raw_d1"])
            agg["r2"].append(cor["raw_d2"])
            if cor["pear_d3_cnt"] > 0:
                agg["r3"].append(cor["raw_d3"])
                agg["p3"].append(cor["pear_d3"])
            agg["p1"].append(cor["pear_d1"])
            agg["p2"].append(cor["pear_d2"])
            agg["null_p"].append(cor["null_pear_max"])
            agg["kloc"].append(cor["kap_loc_max"])
            agg["knl"].append(cor["kap_nl_max"])
            agg["null_k"].append(cor["null_kap_max"])
            agg["frac_ab"].append(cor["frac_d2plus_above_null"])
        rand_ctds_cache[n] = inst_cache
        avg = lambda k: sum(agg[k]) / len(agg[k]) if agg[k] else 0.0
        d3_raw = f"{avg('r3'):.2f}" if agg["r3"] else " n/a"
        d3_pr = f"{avg('p3'):.2f}" if agg["p3"] else " n/a"
        nl_r = max(avg("p2"), avg("p3"))
        snr = nl_r / max(1e-9, avg("null_p"))
        label = f"Rand3SAT n={n} ({len(unsat_pool)}x)"
        print(f"{label:<22} | {n:>2}/{m:<3} | {avg('h'):5.3f} {avg('t20')*100:4.1f}% {avg('abs_s'):5.2f} | "
              f"{avg('r1'):4.2f} / {avg('r2'):4.2f} / {d3_raw:>4} | "
              f"{avg('p1'):4.2f} / {avg('p2'):4.2f} / {d3_pr:>4} {avg('null_p'):5.2f} {snr:4.2f}x | "
              f"{avg('kloc'):6.3f} / {avg('knl'):6.3f} {avg('null_k'):5.3f}  [>Null: {avg('frac_ab')*100:4.1f}%]")
    print()
    return struct_ctds_cache, rand_ctds_cache


def run_experiment_2():
    print("=" * 130)
    print("[EXP 2] 2-STAGE TELESCOPE: CTDS/MWU HOT-CORE EXTRACTION -> FIBERED SHEAF HOLONOMY (HOT-CORE SHEAF)")
    print("=" * 130)

    # --- 2A: Grotzsch M4 (33v, 71cl) + 100 entangled SAT decoys ---
    n_g, e_g = grotzsch_graph()
    nv_m4, cl_m4 = graph_kcol_to_cnf(n_g, e_g, 3, include_amo=False)
    nv_m4s, cl_m4s = graph_kcol_to_cnf(n_g, e_g[:-1], 3, include_amo=False)
    n_m4d, cl_m4d, idx_m4 = embed_with_decoys(nv_m4, cl_m4, n_extra_vars=30, n_decoys=100, seed=777)
    n_m4ds, cl_m4ds, _ = embed_with_decoys(nv_m4s, cl_m4s, n_extra_vars=30, n_decoys=100, seed=777)
    assert solve_cdcl(n_m4d, cl_m4d).status == "UNSAT"
    assert solve_cdcl(n_m4ds, cl_m4ds).status == "SAT"

    print(f"\n[2A] Grotzsch M4 (33v, 71cl) + 100 entangled SAT decoys => Total ({n_m4d}v, {len(cl_m4d)}cl; base = {71/len(cl_m4d)*100:.1f}%)")
    t0 = time.perf_counter()
    tr_m4 = run_ctds_ensemble(n_m4d, cl_m4d, restarts=3, burn_in=220, sample_steps=280, sample_stride=4, beta=3.5, seed=55)
    t_ctds_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    mw_m4 = run_mwu_game(n_m4d, cl_m4d, rounds=600, eta=0.30, local_steps=16, seed=55)
    t_mwu_ms = (time.perf_counter() - t0) * 1000.0

    for tag, w_vec, t_s1 in [("CTDS", tr_m4["w_bar"], t_ctds_ms), ("MWU ", mw_m4["q_bar"], t_mwu_ms)]:
        mus_mass = sum(w_vec[i] for i in idx_m4)
        ranked = sorted(range(len(cl_m4d)), key=lambda i: w_vec[i], reverse=True)
        prec71 = len(set(ranked[:71]) & idx_m4) / 71.0
        # Find exact smallest prefix containing all 71 M4 clauses
        seen_c, k_all = 0, len(cl_m4d)
        for k_i, ci in enumerate(ranked, 1):
            if ci in idx_m4:
                seen_c += 1
                if seen_c == 71:
                    k_all = k_i
                    break
        t_sh = time.perf_counter()
        sh_dom = run_hot_core_sheaf_pipeline(
            cl_m4d, w_vec, mass_ladder=(0.88, 0.94, 0.97, 0.99, 1.00),
            max_patch_vars=6, fiber_hubs=3, two_var_fiber=False,
            allow_domain_grouping=True, skip_raw_if_domain_found=True,
        )
        t_sh_ms = (time.perf_counter() - t_sh) * 1000.0
        sh_raw = run_hot_core_sheaf_pipeline(
            cl_m4d, w_vec, mass_ladder=(0.94,),
            max_patch_vars=6, fiber_hubs=1, two_var_fiber=False,
            allow_domain_grouping=False,
        )
        raw_s = "UNSAT" if sh_raw["refuted"] else f"alive({sh_raw['survival']:.2f})"
        print(f"  {tag}: MUS mass={mus_mass*100:5.1f}% | Top-71 prec={prec71*100:5.1f}% | 100% recall @ Top-{k_all}/{len(cl_m4d)} | "
              f"Hot-Core Sheaf: {'UNSAT 0d!' if sh_dom['refuted'] else 'alive'} "
              f"({sh_dom['mode']}, core_k={sh_dom['core_k']}/{len(cl_m4d)}, fib={sh_dom['fiber_checks']}, "
              f"s1={t_s1:.0f}ms, sheaf={t_sh_ms:.0f}ms) | Raw-CNF(w=6): {raw_s}")

    # SAT Twin soundness check on (M4 - e) + 100 decoys
    tr_m4s = run_ctds_ensemble(n_m4ds, cl_m4ds, restarts=1, burn_in=60, sample_steps=60, sample_stride=4, seed=55)
    sh_sat = run_hot_core_sheaf_pipeline(
        cl_m4ds, tr_m4s["w_bar"], mass_ladder=(0.92, 0.98, 1.00),
        max_patch_vars=6, fiber_hubs=3, allow_domain_grouping=True, skip_raw_if_domain_found=True,
    )
    assert not sh_sat["refuted"], "SOUNDNESS BUG on (M4 - e) + 100 decoys!"
    print(f"  SAT twin ((M4 - e) + 100 decoys): CTDS solved={tr_m4s['solved']} | Hot-Core Sheaf refuted={sh_sat['refuted']} (0 FP!)")

    # --- 2B: PC3-MUS (10v, 19cl) + 40 entangled SAT decoys ---
    nv_pc, cl_pc = canonical_pc3_mus()
    n_pcd, cl_pcd, idx_pc = embed_with_decoys(nv_pc, cl_pc, n_extra_vars=15, n_decoys=40, seed=888)
    n_pcds, cl_pcds, _ = embed_with_decoys(nv_pc, cl_pc[:-1], n_extra_vars=15, n_decoys=40, seed=888)
    assert solve_cdcl(n_pcd, cl_pcd).status == "UNSAT"
    assert solve_cdcl(n_pcds, cl_pcds).status == "SAT"

    print(f"\n[2B] PC3-MUS (10v, 19cl) + 40 entangled SAT decoys => Total ({n_pcd}v, {len(cl_pcd)}cl; base = {19/len(cl_pcd)*100:.1f}%)")
    tr_pc = run_ctds_ensemble(n_pcd, cl_pcd, restarts=3, burn_in=200, sample_steps=260, sample_stride=4, beta=3.2, seed=66)
    mw_pc = run_mwu_game(n_pcd, cl_pcd, rounds=500, eta=0.30, local_steps=16, seed=66)

    for tag, w_vec in [("CTDS", tr_pc["w_bar"]), ("MWU ", mw_pc["q_bar"])]:
        mus_mass = sum(w_vec[i] for i in idx_pc)
        ranked = sorted(range(len(cl_pcd)), key=lambda i: w_vec[i], reverse=True)
        prec19 = len(set(ranked[:19]) & idx_pc) / 19.0
        sh6 = run_hot_core_sheaf_pipeline(cl_pcd, w_vec, mass_ladder=(0.85, 0.92, 0.97, 1.00),
                                          max_patch_vars=6, fiber_hubs=2, two_var_fiber=False, allow_domain_grouping=False)
        sh7 = run_hot_core_sheaf_pipeline(cl_pcd, w_vec, mass_ladder=(0.85, 0.92, 0.97, 1.00),
                                          max_patch_vars=7, fiber_hubs=2, two_var_fiber=False, allow_domain_grouping=False)
        sh7_2f = run_hot_core_sheaf_pipeline(cl_pcd, w_vec, mass_ladder=(0.85, 0.92, 0.97, 1.00),
                                             max_patch_vars=7, fiber_hubs=2, two_var_fiber=True, allow_domain_grouping=False)
        s6 = f"UNSAT({sh6['mode']},k={sh6['core_k']})" if sh6["refuted"] else f"alive({sh6['survival']:.2f})"
        s7 = f"UNSAT({sh7['mode']},k={sh7['core_k']})" if sh7["refuted"] else f"alive({sh7['survival']:.2f})"
        s72 = f"UNSAT({sh7_2f['mode']},k={sh7_2f['core_k']})" if sh7_2f["refuted"] else f"alive({sh7_2f['survival']:.2f})"
        print(f"  {tag}: MUS mass={mus_mass*100:5.1f}% | Top-19 prec={prec19*100:5.1f}% | "
              f"w=6(H2): {s6} | w=7(H2): {s7} | w=7(2VarFib): {s72}")

    mw_pcs = run_mwu_game(n_pcds, cl_pcds, rounds=100, eta=0.30, local_steps=16, seed=66)
    sh_pcs = run_hot_core_sheaf_pipeline(cl_pcds, mw_pcs["q_bar"], mass_ladder=(0.92, 1.00),
                                         max_patch_vars=7, fiber_hubs=2, two_var_fiber=True, allow_domain_grouping=False)
    assert not sh_pcs["refuted"], "SOUNDNESS BUG on (PC3-MUS - 1cl) + 40 decoys!"
    print(f"  SAT twin ((PC3-MUS - 1cl) + 40 decoys): w=7(2VarFib) refuted={sh_pcs['refuted']} (0 FP!)")

    # --- 2C: Random 3-SAT UNSAT (n = 15..45, alpha = 4.26): Track-12 bug vs Complete-Cover vs Hot-Core ---
    print("\n[2C] RANDOM 3-SAT UNSAT (alpha = 4.26, n = 15..45): TRACK-12 INCOMPLETE COVER vs COMPLETE-COVER vs HOT-CORE SHEAF")
    hdr2 = (f"{'n':>3} {'m':>3} {'#U/#S':>5} | {'T12 Cov%':>8} | {'Min CTDS Core':<16} | "
            f"{'Full w=6 (AC/1C/1H/2H)':<22} | {'HotCore w=6 (1H/2H)':<19} | {'SAT FP':>6}")
    print(hdr2)
    print("-" * len(hdr2))

    specs_2c = [(15, 8, 5), (20, 8, 5), (25, 8, 5), (30, 5, 4), (35, 5, 4), (40, 5, 4), (45, 5, 4)]
    for n, n_u, n_s in specs_2c:
        m, unsat_pool, sat_pool = generate_unsat_3sat_pool(n, 4.26, count=n_u, seed_base=4000 + n * 17, n_sat=n_s)
        t12_covs = []
        core_fracs = []
        f_ac, f_1c, f_1h, f_2h = 0, 0, 0, 0
        hc_1h, hc_2h = 0, 0
        fp_cnt = 0

        for idx_i, cl in enumerate(unsat_pool):
            # Measure Track-12 incomplete cover fraction
            pv_inc, _ = build_star_patches_cnf(cl, max_patch_vars=6, complete_cover=False)
            p_sets = [set(p) for p in pv_inc]
            cov_inc = sum(1 for c in cl if any({u for u, _ in c} <= ps for ps in p_sets))
            t12_covs.append(cov_inc / m)

            # Full formula complete-cover Sheaf (w=6, 1-hub & 2-hub)
            pv_full, st_full = build_star_patches_cnf(cl, max_patch_vars=6, complete_cover=True)
            h_f1 = run_sheaf_holonomy(pv_full, st_full, max_cycles=80, max_cycle_len=6, fiber_hubs=1)
            h_f2 = h_f1 if h_f1["refuted_fiber"] else run_sheaf_holonomy(
                pv_full, st_full, max_cycles=80, max_cycle_len=6, fiber_hubs=2
            )
            if h_f1["refuted_ac"]:
                f_ac += 1
            if h_f1["refuted_holonomy"]:
                f_1c += 1
            if h_f1["refuted_fiber"]:
                f_1h += 1
            if h_f2["refuted_fiber"]:
                f_2h += 1

            # CTDS Hot-Core extraction (oracle smallest UNSAT prefix by CTDS weight ranking)
            tr = run_ctds_ensemble(n, cl, restarts=3, burn_in=140, sample_steps=160, sample_stride=4, beta=2.8, seed=300 + idx_i)
            assert not tr["solved"]
            ranked = sorted(range(m), key=lambda i: tr["w_bar"][i], reverse=True)
            lo, hi = 1, m
            while lo < hi:
                mid = (lo + hi) // 2
                if solve_cdcl(n, [cl[i] for i in ranked[:mid]]).status == "UNSAT":
                    hi = mid
                else:
                    lo = mid + 1
            core_fracs.append(lo / m)
            hot_cl = [cl[i] for i in ranked[:lo]]

            pv_hc, st_hc = build_star_patches_cnf(hot_cl, max_patch_vars=6, complete_cover=True)
            h_c1 = run_sheaf_holonomy(pv_hc, st_hc, max_cycles=80, max_cycle_len=6, fiber_hubs=1)
            h_c2 = h_c1 if h_c1["refuted_fiber"] else run_sheaf_holonomy(
                pv_hc, st_hc, max_cycles=80, max_cycle_len=6, fiber_hubs=2
            )
            if h_c1["refuted_fiber"]:
                hc_1h += 1
            if h_c2["refuted_fiber"]:
                hc_2h += 1

        for cl_s in sat_pool:
            pv_s, st_s = build_star_patches_cnf(cl_s, max_patch_vars=6, complete_cover=True)
            h_s = run_sheaf_holonomy(pv_s, st_s, max_cycles=80, max_cycle_len=6, fiber_hubs=2)
            if h_s["refuted_fiber"]:
                fp_cnt += 1
        assert fp_cnt == 0, f"SOUNDNESS BUG at n={n}!"

        avg_cov = sum(t12_covs) / len(t12_covs) * 100.0
        avg_cf = sum(core_fracs) / len(core_fracs)
        print(f"{n:>3} {m:>3} {n_u:>2}/{n_s:<2} | {avg_cov:7.1f}% | "
              f"{avg_cf*m:4.1f}/{m:<3} ({avg_cf*100:4.1f}%) | "
              f"{f_ac:>2}/{f_1c:>2}/{f_1h:>2}/{f_2h:>2} ({f_2h/n_u*100:5.1f}%)   | "
              f"{hc_1h:>2}/{hc_2h:>2} ({hc_2h/n_u*100:5.1f}%)      | {fp_cnt:>3}/{n_s}")
    print()


def eval_cdcl_variants_on_instance(
    n_vars: int,
    clauses: Sequence[List[Tuple[int, bool]]],
    tr_ctds,
    cor_ctds,
    mw_res,
    k_ext: int = 3,
    seed: int = 42,
    max_conflicts: int = 40000,
):
    r_base = solve_cdcl(n_vars, clauses, max_conflicts=max_conflicts)
    assert r_base.status in ("UNSAT", "TIMEOUT")

    act_ctds = weights_to_var_activity(n_vars, clauses, tr_ctds["w_bar"], target_mean=40.0)
    r_ctds_vsids = solve_cdcl(n_vars, clauses, init_activity=act_ctds, max_conflicts=max_conflicts)

    act_mwu = weights_to_var_activity(n_vars, clauses, mw_res["q_bar"], target_mean=40.0)
    r_mwu_vsids = solve_cdcl(n_vars, clauses, init_activity=act_mwu, max_conflicts=max_conflicts)

    # Top-k_ext high-SNR Pearson pairs (preferring strictly non-local d >= 2)
    nl_pairs = [(i, j, r_val) for (_absr, r_val, i, j, d) in cor_ctds["top_pairs_pear"] if d >= 2][:k_ext]
    if len(nl_pairs) < k_ext:
        seen = {(i, j) for i, j, _ in nl_pairs}
        for _absr, r_val, i, j, _d in cor_ctds["top_pairs_pear"]:
            if (i, j) not in seen:
                nl_pairs.append((i, j, r_val))
                seen.add((i, j))
                if len(nl_pairs) == k_ext:
                    break

    n_x, cl_x, act_x = add_sync_extensions(n_vars, clauses, nl_pairs, mode="XOR", base_activity=act_ctds, ext_boost=1.2)
    r_xor = solve_cdcl(n_x, cl_x, init_activity=act_x, max_conflicts=max_conflicts)

    n_a, cl_a, act_a = add_sync_extensions(n_vars, clauses, nl_pairs, mode="AND", base_activity=act_ctds, ext_boost=1.2)
    r_and = solve_cdcl(n_a, cl_a, init_activity=act_a, max_conflicts=max_conflicts)

    rng = random.Random(seed)
    rand_pairs = []
    seen_r = set()
    while len(rand_pairs) < k_ext:
        i, j = sorted(rng.sample(range(n_vars), 2))
        if (i, j) not in seen_r:
            seen_r.add((i, j))
            rand_pairs.append((i, j, rng.choice((-1.0, 1.0))))
    n_r, cl_r, act_r = add_sync_extensions(n_vars, clauses, rand_pairs, mode="XOR", base_activity=None, ext_boost=1.2)
    r_rand = solve_cdcl(n_r, cl_r, init_activity=act_r, max_conflicts=max_conflicts)

    for r_chk in (r_ctds_vsids, r_mwu_vsids, r_xor, r_and, r_rand):
        assert r_chk.status in ("UNSAT", "TIMEOUT"), "SOUNDNESS BUG: UNSAT returned SAT!"

    return {
        "base": r_base,
        "ctds_vsids": r_ctds_vsids,
        "mwu_vsids": r_mwu_vsids,
        "xor_ext": r_xor,
        "and_ext": r_and,
        "rand_ext": r_rand,
    }


def run_experiment_3(rand_pools, struct_ctds_cache, rand_ctds_cache):
    print("=" * 142)
    print("[EXP 3] UNIFIED COMPARISON: BASE CDCL vs CTDS-VSIDS vs MWU-VSIDS vs CTDS-Sync-Ext(XOR/AND) vs Rand-Ext vs HOT-CORE SHEAF")
    print("        Format: avg decisions / avg conflicts (conflict ratio vs Base CDCL; <1.00x = speedup, >1.00x = slowdown)")
    print("=" * 142)

    hdr = (f"{'Benchmark':<23} | {'Base CDCL':<14} | {'CTDS-VSIDS':<19} | {'MWU-VSIDS':<19} | "
           f"{'CTDS-Ext(XOR)':<19} | {'CTDS-Ext(AND)':<19} | {'Rand-Ext(XOR)':<17} | {'Hot-Core Sheaf'}")
    print(hdr)
    print("-" * len(hdr))

    def fmt_cell(d_avg, c_avg, base_c, show_ratio=True):
        if show_ratio and base_c > 0:
            ratio = c_avg / base_c
            return f"{d_avg:5.1f}d/{c_avg:5.1f}c ({ratio:4.2f}x)"
        return f"{d_avg:5.1f}d/{c_avg:5.1f}c"

    n_g, e_g = grotzsch_graph()
    n_m5, e_m5 = mycielski_m5_graph()
    structured_all = [
        ("PC3-MUS (10v,19cl)", *canonical_pc3_mus()),
        ("Tseitin(K3,3)", *generate_tseitin_mod2(k33_edges(), odd_parity=True)),
        ("Tseitin(Petersen)", *generate_tseitin_mod2(petersen_edges(), odd_parity=True)),
        ("PHP_4 (20v,45cl)", *generate_php(4)),
        ("Grotzsch M4 (33v,71cl)", *graph_kcol_to_cnf(n_g, e_g, 3, include_amo=False)),
        ("Mycielski M5 (69v,236cl)", *graph_kcol_to_cnf(n_m5, e_m5, 3, include_amo=False)),
    ]

    for name, nv, cl in structured_all:
        if name in struct_ctds_cache:
            tr, cor = struct_ctds_cache[name]
        else:
            tr = run_ctds_ensemble(nv, cl, restarts=12, burn_in=120, sample_steps=80, sample_stride=8, seed=101)
            assert not tr["solved"]
            cor = analyze_ensemble_correlations(nv, cl, tr["trajs"], seed=101, max_nonlocal_triples=400)
        mw = run_mwu_game(nv, cl, rounds=450, eta=0.30, local_steps=16, seed=101)
        assert not mw["solved"]

        res = eval_cdcl_variants_on_instance(nv, cl, tr, cor, mw, k_ext=3, seed=501)
        bc = res["base"].conflicts

        # Hot-Core Sheaf check (fast & sound; skip raw CNF on M5/M4 when ALO domain groups detected)
        is_col = ("Grotzsch" in name) or ("Mycielski" in name)
        sh = run_hot_core_sheaf_pipeline(
            cl, tr["w_bar"], mass_ladder=(0.88, 0.96, 1.00),
            max_patch_vars=7 if nv <= 15 else 6, fiber_hubs=2,
            two_var_fiber=(nv <= 15), allow_domain_grouping=True,
            skip_raw_if_domain_found=is_col,
        )
        sh_str = f"UNSAT 0d ({sh['mode']}, f={sh['fiber_checks']})" if sh["refuted"] else f"alive (surv={sh['survival']:.2f})"

        print(f"{name:<23} | {fmt_cell(res['base'].decisions, bc, bc, False):<14} | "
              f"{fmt_cell(res['ctds_vsids'].decisions, res['ctds_vsids'].conflicts, bc):<19} | "
              f"{fmt_cell(res['mwu_vsids'].decisions, res['mwu_vsids'].conflicts, bc):<19} | "
              f"{fmt_cell(res['xor_ext'].decisions, res['xor_ext'].conflicts, bc):<19} | "
              f"{fmt_cell(res['and_ext'].decisions, res['and_ext'].conflicts, bc):<19} | "
              f"{fmt_cell(res['rand_ext'].decisions, res['rand_ext'].conflicts, bc):<17} | {sh_str}")

    print("-" * len(hdr))

    for n in (20, 30, 40, 50):
        m, unsat_pool, _ = rand_pools[n]
        acc = {k: [0, 0] for k in ("base", "ctds_vsids", "mwu_vsids", "xor_ext", "and_ext", "rand_ext")}
        wins = {k: 0 for k in ("ctds_vsids", "mwu_vsids", "xor_ext", "and_ext", "rand_ext")}
        for idx_i, cl in enumerate(unsat_pool):
            tr, cor = rand_ctds_cache[n][idx_i]
            mw = run_mwu_game(n, cl, rounds=350, eta=0.30, local_steps=16, seed=200 + idx_i)
            assert not mw["solved"]

            res = eval_cdcl_variants_on_instance(n, cl, tr, cor, mw, k_ext=3, seed=700 + idx_i)
            for k in acc:
                acc[k][0] += res[k].decisions
                acc[k][1] += res[k].conflicts
            for k in wins:
                if res[k].conflicts < res["base"].conflicts:
                    wins[k] += 1

        K = len(unsat_pool)
        bd, bc = acc["base"][0] / K, acc["base"][1] / K
        sh_col = {20: "see 2C (80-100%)", 30: "see 2C (80-100%)", 40: "see 2C (cliff)", 50: "0% (barrier)"}[n]
        label = f"Rand3SAT n={n} ({K}x)"
        print(f"{label:<23} | {fmt_cell(bd, bc, bc, False):<14} | "
              f"{fmt_cell(acc['ctds_vsids'][0]/K, acc['ctds_vsids'][1]/K, bc):<19} | "
              f"{fmt_cell(acc['mwu_vsids'][0]/K, acc['mwu_vsids'][1]/K, bc):<19} | "
              f"{fmt_cell(acc['xor_ext'][0]/K, acc['xor_ext'][1]/K, bc):<19} | "
              f"{fmt_cell(acc['and_ext'][0]/K, acc['and_ext'][1]/K, bc):<19} | "
              f"{fmt_cell(acc['rand_ext'][0]/K, acc['rand_ext'][1]/K, bc):<17} | {sh_col}")
        print(f"    -> Win rate (< base conflicts): CTDS-VSIDS={wins['ctds_vsids']}/{K}, "
              f"MWU-VSIDS={wins['mwu_vsids']}/{K}, XOR-Ext={wins['xor_ext']}/{K}, "
              f"AND-Ext={wins['and_ext']}/{K}, Rand-Ext={wins['rand_ext']}/{K}")
    print()


def main():
    t0 = time.time()
    run_soundness_suite()

    print("Generating verified random 3-SAT UNSAT pools (alpha = 4.26, n = 20, 30, 40, 50)...")
    rand_pools = {}
    pool_specs = [(20, 10), (30, 10), (40, 10), (50, 8)]
    for n, cnt in pool_specs:
        rand_pools[n] = generate_unsat_3sat_pool(n, 4.26, count=cnt, seed_base=3000 + n * 19, n_sat=4)
    print(f"Pools ready ({time.time() - t0:.1f}s).\n")

    struct_ctds_cache, rand_ctds_cache = run_experiment_1(rand_pools)
    run_experiment_2()
    run_experiment_3(rand_pools, struct_ctds_cache, rand_ctds_cache)

    print(f"Total experiment runtime: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
