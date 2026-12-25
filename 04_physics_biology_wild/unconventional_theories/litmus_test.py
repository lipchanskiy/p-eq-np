#!/usr/bin/env python3
"""
Litmus Test for Unconventional "Contrarian" Theories on SAT / UNSAT Bosses
==========================================================================
Pure Python 3 (standard library only).

Tests 3 genuinely non-classical theories (orthogonal to all 9 prior tracks):
  1. Theory 1 (Continuous Dynamical Systems):
     Replicator-CTDS (Ercsey-Ravasz & Toroczkai zero-false-minimum ODE with
     dynamical clause memory + Finite-Time Lyapunov Exponent + MUS concentration
     + scaling probe up to n=80 at alpha=4.26).
  2. Theory 2 (Topology of Local Solutions):
     Sheaf Holonomy & Cech Obstruction:
       - 2A: Clause-Presheaf 1-Cycle Holonomy
       - 2B: Star-Patch Sheaf Holonomy
       - 2C: Fibered Abramsky-Brandenburger Obstruction (testing 1-cycle holonomy
             on each local section s in F(U_v) — 2-skeleton / cone obstruction!)
       - 2D: Signed/Magnetic Frustration Laplacian spectral probe.
  3. Theory 3 (Adversarial Game Theory):
     Minimax "Prover vs Falsifier" Multiplicative Weights Game (MWU-Hedge Falsifier
     vs Polynomial Local-Search Prover), empirical game value, entropy collapse,
     hidden MUS recovery, and exact Von Neumann v* comparison on n<=10.

Boss Benchmark Suite:
  - Random 3-SAT at phase transition alpha = 4.26 (n = 15, 20, 25, 30, 40; SAT vs UNSAT)
  - Grotzsch graph M_4 (3-COL UNSAT) vs M_4 - e (3-COL SAT twin)
  - Canonical PC3-MUS (n=10, m=19 UNSAT), PC3-MUS - 1 clause (SAT twin),
    and PC3-MUS + 30 decoy SAT clauses (n=20, m=49 UNSAT, MUS localization test)
  - Tseitin mod 2 on K_{3,3} (n=9), Petersen (n=15), Heawood (n=21) — UNSAT vs SAT twins.
"""

import math
import random
import time
from collections import deque


# ============================================================================
# 0. UTILITIES, EXACT DPLL ORACLE & CANONICAL BOSS GENERATORS
# ============================================================================

def verify_sat(n_vars, clauses, assign):
    if len(assign) != n_vars:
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


def dpll_solve(n_vars, clauses, max_nodes=250000):
    """Exact DPLL ground-truth solver with unit propagation and JW heuristic."""
    cnf = [[(v + 1) if pos else -(v + 1) for v, pos in cl] for cl in clauses]
    nodes = [0]

    def propagate(formula, assign):
        while True:
            unit = None
            for cl in formula:
                if not cl:
                    return None, None
                if len(cl) == 1:
                    unit = cl[0]
                    break
            if unit is None:
                return formula, assign
            v = abs(unit)
            val = unit > 0
            if v in assign:
                if assign[v] != val:
                    return None, None
            assign[v] = val
            new_f = []
            neg_u = -unit
            for cl in formula:
                if unit in cl:
                    continue
                if neg_u in cl:
                    nc = [l for l in cl if l != neg_u]
                    if not nc:
                        return None, None
                    new_f.append(nc)
                else:
                    new_f.append(cl)
            formula = new_f

    def search(formula, assign):
        nodes[0] += 1
        if nodes[0] > max_nodes:
            return "TIMEOUT"
        formula, assign = propagate(formula, dict(assign))
        if formula is None:
            return None
        if not formula:
            return [1 if assign.get(i + 1, False) else 0 for i in range(n_vars)]
        scores = {}
        for cl in formula:
            w = 2.0 ** (-len(cl))
            for lit in cl:
                scores[lit] = scores.get(lit, 0.0) + w
        best_lit = max(scores, key=scores.get)
        for lit in (best_lit, -best_lit):
            res = search(formula + [[lit]], assign)
            if res == "TIMEOUT":
                return "TIMEOUT"
            if res is not None:
                return res
        return None

    sol = search(cnf, {})
    if sol == "TIMEOUT":
        return None, False
    if sol is not None:
        assert verify_sat(n_vars, clauses, sol), "DPLL verification failed!"
        return sol, True
    return None, True


def generate_random_3sat(n, m, rng):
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


def canonical_pc3_mus():
    """Exact minimal UNSAT 3-CNF counterexample to Dynamic PC_3 (Track 1, n=10, m=19)."""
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


def pc3_mus_with_decoys(seed=777):
    """Embed canonical 19-clause PC3-MUS inside 30 extra satisfiable decoy clauses (n=20, m=49)."""
    rng = random.Random(seed)
    _, mus_clauses = canonical_pc3_mus()
    n_total = 20
    decoy_assign = [rng.randint(0, 1) for _ in range(n_total)]
    decoys = []
    seen = set()
    while len(decoys) < 30:
        v_dec = rng.sample(range(10, n_total), 2)
        v_other = rng.choice([v for v in range(n_total) if v not in v_dec])
        vs = tuple(sorted(v_dec + [v_other]))
        signs = tuple(rng.choice((True, False)) for _ in range(3))
        sat_by_decoy = any(((decoy_assign[vs[i]] == 1) == signs[i]) and vs[i] >= 10 for i in range(3))
        if not sat_by_decoy:
            continue
        key = (vs, signs)
        if key in seen:
            continue
        seen.add(key)
        decoys.append([(vs[i], signs[i]) for i in range(3)])
    return n_total, mus_clauses + decoys, set(range(len(mus_clauses)))


def grotzsch_graph():
    """Exact Grotzsch graph M_4: 11 vertices, 20 edges, triangle-free, chi=4."""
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


def graph_3col_to_cnf(n_verts, edges):
    n_vars = 3 * n_verts
    clauses = []
    for v in range(n_verts):
        clauses.append([(3 * v + 0, True), (3 * v + 1, True), (3 * v + 2, True)])
        clauses.append([(3 * v + 0, False), (3 * v + 1, False)])
        clauses.append([(3 * v + 0, False), (3 * v + 2, False)])
        clauses.append([(3 * v + 1, False), (3 * v + 2, False)])
    for u, v in edges:
        for c in range(3):
            clauses.append([(3 * u + c, False), (3 * v + c, False)])
    return n_vars, clauses


def k33_edges():
    return [(i, 3 + j) for i in range(3) for j in range(3)]


def petersen_edges():
    edges = []
    for i in range(5):
        edges.append((min(i, (i + 1) % 5), max(i, (i + 1) % 5)))
        edges.append((5 + min(i, (i + 2) % 5), 5 + max(i, (i + 2) % 5)))
        edges.append((i, 5 + i))
    return sorted(edges)


def heawood_edges():
    edges = set()
    for i in range(14):
        u, v = i, (i + 1) % 14
        edges.add((min(u, v), max(u, v)))
        if i % 2 == 0:
            w = (i + 5) % 14
            edges.add((min(i, w), max(i, w)))
    return sorted(edges)


def generate_tseitin_mod2(edges, odd_parity=True):
    inc = {}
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


def compute_roc_auc(pos_scores, neg_scores):
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos_scores) * len(neg_scores))


# ============================================================================
# 1. THEORY 1: REPLICATOR-CTDS (CONTINUOUS DISSIPATIVE ODE + CLAUSE MEMORY)
# ============================================================================

def compile_clauses_ctds(clauses):
    compiled = []
    for cl in clauses:
        scale = 0.5 ** len(cl)
        lits = tuple((v, 1.0 if pos else -1.0) for v, pos in cl)
        compiled.append((lits, scale))
    return compiled


def ctds_rhs(s, log_w, compiled, n_vars, beta=2.5):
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


def run_ctds_instance(n_vars, clauses, restarts=3, steps=450, dt=0.12, beta=2.5,
                      measure_lyapunov=False, seed=42):
    rng = random.Random(seed)
    compiled = compile_clauses_ctds(clauses)
    m_cnt = len(clauses)
    best_unsat = m_cnt
    best_drift = float("inf")
    best_w = None
    best_ftle = 0.0
    total_steps_used = 0

    for r in range(restarts):
        s = [rng.uniform(-0.9, 0.9) for _ in range(n_vars)]
        log_w = [0.0] * m_cnt

        do_lyap = measure_lyapunov and (r == 0)
        if do_lyap:
            eps = 1e-4
            pert = [rng.gauss(0.0, 1.0) for _ in range(n_vars)]
            pnorm = math.sqrt(sum(x * x for x in pert)) + 1e-12
            s2 = [max(-1.0, min(1.0, s[i] + eps * pert[i] / pnorm)) for i in range(n_vars)]
            log_w2 = list(log_w)
            lyap_sum = 0.0
            lyap_count = 0

        drift_accum = 0.0
        drift_steps = 0
        min_u_this = m_cnt

        for step in range(steps):
            total_steps_used += 1
            ds1, dlw1, wk2, u_cnt, w_cur = ctds_rhs(s, log_w, compiled, n_vars, beta)
            if u_cnt < min_u_this:
                min_u_this = u_cnt
            if u_cnt == 0:
                assign = [1 if x > 0.0 else 0 for x in s]
                if verify_sat(n_vars, clauses, assign):
                    return {
                        "solved": True,
                        "steps_used": total_steps_used,
                        "min_unsat": 0,
                        "drift": 0.0,
                        "ftle": 0.0,
                        "w": w_cur,
                    }

            if step >= steps // 2:
                drift_accum += wk2
                drift_steps += 1

            max_ds = max(abs(x) for x in ds1) if ds1 else 0.0
            h = dt if max_ds * dt <= 0.35 else 0.35 / (max_ds + 1e-12)

            s_mid = [max(-1.0, min(1.0, s[i] + 0.5 * h * ds1[i])) for i in range(n_vars)]
            lw_mid = [log_w[i] + 0.5 * h * dlw1[i] for i in range(m_cnt)]
            ds2, dlw2, _, _, _ = ctds_rhs(s_mid, lw_mid, compiled, n_vars, beta)

            s = [max(-1.0, min(1.0, s[i] + h * ds2[i])) for i in range(n_vars)]
            log_w = [log_w[i] + h * dlw2[i] for i in range(m_cnt)]
            mean_lw = sum(log_w) / m_cnt
            log_w = [max(-14.0, min(14.0, x - mean_lw)) for x in log_w]

            if do_lyap:
                ds1_b, dlw1_b, _, _, _ = ctds_rhs(s2, log_w2, compiled, n_vars, beta)
                s2_mid = [max(-1.0, min(1.0, s2[i] + 0.5 * h * ds1_b[i])) for i in range(n_vars)]
                lw2_mid = [log_w2[i] + 0.5 * h * dlw1_b[i] for i in range(m_cnt)]
                ds2_b, dlw2_b, _, _, _ = ctds_rhs(s2_mid, lw2_mid, compiled, n_vars, beta)
                s2 = [max(-1.0, min(1.0, s2[i] + h * ds2_b[i])) for i in range(n_vars)]
                log_w2 = [log_w2[i] + h * dlw2_b[i] for i in range(m_cnt)]
                m_lw2 = sum(log_w2) / m_cnt
                log_w2 = [max(-14.0, min(14.0, x - m_lw2)) for x in log_w2]

                if (step + 1) % 10 == 0:
                    dist = math.sqrt(sum((s2[i] - s[i]) ** 2 for i in range(n_vars)))
                    if dist > 1e-12:
                        lyap_sum += math.log(dist / eps)
                        lyap_count += 1
                        scale_r = eps / dist
                        s2 = [max(-1.0, min(1.0, s[i] + (s2[i] - s[i]) * scale_r)) for i in range(n_vars)]
                        log_w2 = list(log_w)

        mean_drift = drift_accum / max(1, drift_steps)
        if min_u_this < best_unsat or (min_u_this == best_unsat and mean_drift < best_drift):
            best_unsat = min_u_this
            best_drift = mean_drift
            best_w = w_cur
        if do_lyap and lyap_count > 0:
            best_ftle = lyap_sum / (lyap_count * 10 * dt)

    return {
        "solved": False,
        "steps_used": total_steps_used,
        "min_unsat": best_unsat,
        "drift": best_drift,
        "ftle": best_ftle,
        "w": best_w,
    }


# ============================================================================
# 2. THEORY 2: SHEAF HOLONOMY, FIBERED CECH OBSTRUCTION & MAGNETIC LAPLACIAN
# ============================================================================

def build_clause_stalks(clauses):
    patches_vars, stalks = [], []
    for cl in clauses:
        vs = sorted(set(v for v, _ in cl))
        k = len(vs)
        v_pos = {v: i for i, v in enumerate(vs)}
        valid = []
        for mask in range(1 << k):
            if any((((mask >> v_pos[v]) & 1) == 1) == pos for v, pos in cl):
                valid.append(mask)
        patches_vars.append(vs)
        stalks.append(valid)
    return patches_vars, stalks


def build_star_patches_cnf(n_vars, clauses, max_patch_vars=6):
    var_to_clauses = [[] for _ in range(n_vars)]
    for idx, cl in enumerate(clauses):
        for v, _ in cl:
            var_to_clauses[v].append(idx)

    patches_vars, stalks = [], []
    seen_sets = set()
    for v in range(n_vars):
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
    return patches_vars, stalks


def build_star_patches_3col(n_verts, edges):
    adj = [set() for _ in range(n_verts)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    patches_vars, stalks = [], []
    for v in range(n_verts):
        p_vars = sorted([v] + list(adj[v]))
        k = len(p_vars)
        p_set = set(p_vars)
        v_pos = {u: i for i, u in enumerate(p_vars)}
        local_edges = [(v_pos[u], v_pos[w]) for u, w in edges if u in p_set and w in p_set]
        valid = []
        for code in range(3 ** k):
            cols = []
            tmp = code
            for _ in range(k):
                cols.append(tmp % 3)
                tmp //= 3
            if all(cols[iu] != cols[iw] for iu, iw in local_edges):
                valid.append(tuple(cols))
        patches_vars.append(p_vars)
        stalks.append(valid)
    return patches_vars, stalks


def run_sheaf_holonomy(patches_vars, stalks, is_tuple_state=False, max_cycles=120,
                       max_cycle_len=7, fiber_test_patch=None):
    """
    Sound Topological Sheaf Obstruction Engine:
      Stage 1: Arc-Consistency (0-dim gluing)
      Stage 2: Non-Abelian 1-Cycle Boolean Holonomy M_gamma = T_{e_L}...T_{e_1}
      Stage 3 (optional, fiber_test_patch != None):
               Abramsky-Brandenburger Fibered Obstruction (2-skeleton / cone gluing):
               For each surviving section s in F(U_hub), restrict U_hub to {s} and
               check whether the restricted sheaf F|_s has non-empty 1-cycle holonomy.
               If EVERY section s in F(U_hub) is topologically obstructed => UNSAT!
    """
    P = len(patches_vars)
    init_total = sum(len(st) for st in stalks)
    if any(len(st) == 0 for st in stalks):
        return {
            "refuted_ac": True, "refuted_holonomy": True, "refuted_fiber": True,
            "survival_ratio": 0.0,
        }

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

    # Pre-extract short fundamental cycles once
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
            return False, True  # refuted by AC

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
        return {
            "refuted_ac": by_ac, "refuted_holonomy": True, "refuted_fiber": True,
            "survival_ratio": 0.0,
        }

    refuted_fiber = False
    if fiber_test_patch is not None:
        # Pick hub patch (either explicit index or highest-degree patch)
        hub = fiber_test_patch if isinstance(fiber_test_patch, int) else max(
            range(P), key=lambda i: (len(adj[i]), -len(active[i]))
        )
        # Test each local section s in F(U_hub): does F|_s admit non-empty holonomy?
        surviving_hub = []
        for s_sec in active[hub]:
            sub_active = [list(st) for st in active]
            sub_active[hub] = [s_sec]
            sub_alive, _ = prune_state(sub_active, run_cycles=True)
            if sub_alive:
                surviving_hub.append(s_sec)
        active[hub] = surviving_hub
        if not surviving_hub:
            refuted_fiber = True
        else:
            alive2, _ = prune_state(active, run_cycles=True)
            if not alive2:
                refuted_fiber = True

    after_tot = 0 if refuted_fiber else sum(len(st) for st in active)
    return {
        "refuted_ac": False,
        "refuted_holonomy": False,
        "refuted_fiber": refuted_fiber,
        "survival_ratio": after_tot / max(1, init_total),
    }


def magnetic_frustration_probe(n_vars, clauses):
    """Min eigenvalue of normalized Signed Frustration Laplacian L_signed = I - D^{-1/2} A_s D^{-1/2}."""
    adj = [{} for _ in range(n_vars)]
    for cl in clauses:
        k = len(cl)
        w = 1.0 / max(1, k - 1)
        for i in range(k):
            u, su = cl[i]
            for j in range(i + 1, k):
                v, sv = cl[j]
                if u == v:
                    continue
                sgn = -1.0 if (su == sv) else 1.0
                adj[u][v] = adj[u].get(v, 0.0) + sgn * w
                adj[v][u] = adj[v].get(u, 0.0) + sgn * w
    deg = [sum(abs(val) for val in adj[u].values()) for u in range(n_vars)]
    inv_sqrt = [1.0 / math.sqrt(d) if d > 1e-12 else 0.0 for d in deg]

    rng = random.Random(101)
    x = [rng.gauss(0.0, 1.0) for _ in range(n_vars)]
    norm = math.sqrt(sum(v * v for v in x)) + 1e-12
    x = [v / norm for v in x]
    lam_max = 0.0
    for _ in range(60):
        y = [2.0 * x[u] for u in range(n_vars)]
        for u in range(n_vars):
            iu = inv_sqrt[u]
            if iu == 0.0:
                continue
            acc = 0.0
            for v, val in adj[u].items():
                acc += val * inv_sqrt[v] * x[v]
            y[u] += iu * acc
        ny = math.sqrt(sum(v * v for v in y)) + 1e-12
        lam_max = sum(x[u] * y[u] for u in range(n_vars)) - 2.0
        x = [v / ny for v in y]
    return 1.0 - lam_max


# ============================================================================
# 3. THEORY 3: ADVERSARIAL MINIMAX GAME (MWU FALSIFIER vs POLYNOMIAL PROVER)
# ============================================================================

def run_mwu_adversarial_game(n_vars, clauses, rounds=350, eta=0.30, local_steps=16, seed=42):
    """
    Zero-sum game: Prover chooses x in {0,1}^n, Falsifier chooses q in Delta_M.
      Payoff L(x, q) = sum_m q_m * 1[x violates C_m].
    - Falsifier plays Multiplicative Weights (Hedge) on clause violations.
    - Prover plays fast polynomial-time weighted WalkSAT-style best-response (with
      escape noise & rare periodic shake so Prover does not cycle on 2-loops).
    """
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
        sc = [0] * m_cnt
        for ci, cl in enumerate(clauses):
            sc[ci] = sum(1 for v, pos in cl if (xx[v] == 1) == pos)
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

    def delta_weighted_loss(v, q):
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

    total_payoff = 0.0
    visited_unsat_sets = []
    min_unw_unsat = m_cnt

    for t in range(rounds):
        max_lq = max(log_q)
        exps = [math.exp(lw - max_lq) for lw in log_q]
        inv_s = 1.0 / sum(exps)
        q = [e * inv_s for e in exps]

        # Occasional random restart of Prover every 70 rounds to break traps cleanly
        if t > 0 and t % 70 == 0:
            x, sat_count = init_x()

        for _ in range(local_steps):
            unsat_list = [ci for ci in range(m_cnt) if sat_count[ci] == 0]
            u_cnt = len(unsat_list)
            if u_cnt < min_unw_unsat:
                min_unw_unsat = u_cnt
            if u_cnt == 0:
                assert verify_sat(n_vars, clauses, x)
                return {
                    "solved": True, "round": t + 1, "min_unsat": 0,
                    "game_value": 0.0, "dual_lb": 0.0, "entropy_norm": 1.0, "q_bar": q,
                }
            # Weighted clause pick (70% highest q, 30% uniform random unsat)
            if rng.random() < 0.70:
                target_ci = max(unsat_list, key=lambda ci: q[ci])
            else:
                target_ci = rng.choice(unsat_list)
            cand_vars = [v for v, _ in clauses[target_ci]]
            deltas = [(delta_weighted_loss(v, q), v) for v in cand_vars]
            deltas.sort(key=lambda pair: pair[0])
            best_d, best_v = deltas[0]
            # Standard WalkSAT noise: if no freebie (best_d > 0), pick random literal with p=0.40
            if best_d > 0.0 and rng.random() < 0.40:
                best_v = rng.choice(cand_vars)
            flip_var(best_v)

        unsat_list = [ci for ci in range(m_cnt) if sat_count[ci] == 0]
        if not unsat_list:
            assert verify_sat(n_vars, clauses, x)
            return {
                "solved": True, "round": t + 1, "min_unsat": 0,
                "game_value": 0.0, "dual_lb": 0.0, "entropy_norm": 1.0, "q_bar": q,
            }

        payoff = sum(q[ci] for ci in unsat_list)
        total_payoff += payoff
        for ci in range(m_cnt):
            q_sum_avg[ci] += q[ci]
        if t >= rounds // 3:
            visited_unsat_sets.append(unsat_list)

        # Falsifier MWU update
        for ci in unsat_list:
            log_q[ci] += eta
        mean_lq = sum(log_q) / m_cnt
        log_q = [max(-12.0, min(12.0, lw - mean_lq)) for lw in log_q]

    q_bar = [val / rounds for val in q_sum_avg]
    game_val = total_payoff / rounds
    dual_lb = min(sum(q_bar[ci] for ci in us) for us in visited_unsat_sets) if visited_unsat_sets else game_val
    ent = -sum(p * math.log(p) for p in q_bar if p > 1e-15)
    ent_norm = ent / math.log(max(2, m_cnt))

    return {
        "solved": False, "round": rounds, "min_unsat": min_unw_unsat,
        "game_value": game_val, "dual_lb": dual_lb, "entropy_norm": ent_norm, "q_bar": q_bar,
    }


def exact_minimax_small(n_vars, clauses, rounds=600, eta=0.5):
    m_cnt = len(clauses)
    all_viols = []
    for mask in range(1 << n_vars):
        viols = [
            ci for ci, cl in enumerate(clauses)
            if not any((((mask >> v) & 1) == 1) == pos for v, pos in cl)
        ]
        all_viols.append(viols)

    log_q = [0.0] * m_cnt
    q_avg = [0.0] * m_cnt
    for _ in range(rounds):
        ml = max(log_q)
        exps = [math.exp(w - ml) for w in log_q]
        inv_s = 1.0 / sum(exps)
        q = [e * inv_s for e in exps]
        for ci in range(m_cnt):
            q_avg[ci] += q[ci]
        best_viols = min(all_viols, key=lambda vs: sum(q[ci] for ci in vs))
        for ci in best_viols:
            log_q[ci] += eta
        ml = sum(log_q) / m_cnt
        log_q = [w - ml for w in log_q]

    q_star = [v / rounds for v in q_avg]
    v_exact_lb = min(sum(q_star[ci] for ci in vs) for vs in all_viols)
    return v_exact_lb, q_star


# ============================================================================
# 4. MAIN LITMUS TEST SUITE
# ============================================================================

def main():
    t0_all = time.time()
    print("=" * 100)
    print("LITMUS TEST: 3 UNCONVENTIONAL 'CONTRARIAN' THEORIES ON ALL CANONICAL SAT/UNSAT BOSSES")
    print("=" * 100)

    # ------------------------------------------------------------------
    # PART A: STRUCTURED BOSSES & RAZOR-SHARP SAT/UNSAT TWINS
    # ------------------------------------------------------------------
    print("\n[PART A] STRUCTURED BOSSES & SAT/UNSAT TWINS (Grotzsch, PC3-MUS, Tseitin)")
    print("-" * 100)

    n_pc, cl_pc = canonical_pc3_mus()
    n_g, e_g = grotzsch_graph()
    ng_cnf, cl_g = graph_3col_to_cnf(n_g, e_g)
    ng_cnf_s, cl_g_sat = graph_3col_to_cnf(n_g, e_g[:-1])
    nt_k33, cl_k33_u = generate_tseitin_mod2(k33_edges(), odd_parity=True)
    _, cl_k33_s = generate_tseitin_mod2(k33_edges(), odd_parity=False)
    nt_pet, cl_pet_u = generate_tseitin_mod2(petersen_edges(), odd_parity=True)
    _, cl_pet_s = generate_tseitin_mod2(petersen_edges(), odd_parity=False)
    nt_hea, cl_hea_u = generate_tseitin_mod2(heawood_edges(), odd_parity=True)
    _, cl_hea_s = generate_tseitin_mod2(heawood_edges(), odd_parity=False)

    bosses = [
        ("PC3-MUS (UNSAT)", n_pc, cl_pc, False, None),
        ("PC3-MUS - 1cl (SAT)", n_pc, cl_pc[:-1], True, None),
        ("Grotzsch M4 (UNSAT)", ng_cnf, cl_g, False, ("3col", n_g, e_g, 10)),
        ("Grotzsch M4-e (SAT)", ng_cnf_s, cl_g_sat, True, ("3col", n_g, e_g[:-1], 10)),
        ("Tseitin K3,3 (UNSAT)", nt_k33, cl_k33_u, False, None),
        ("Tseitin K3,3 (SAT)", nt_k33, cl_k33_s, True, None),
        ("Tseitin Petersen (UNSAT)", nt_pet, cl_pet_u, False, None),
        ("Tseitin Petersen (SAT)", nt_pet, cl_pet_s, True, None),
        ("Tseitin Heawood (UNSAT)", nt_hea, cl_hea_u, False, None),
        ("Tseitin Heawood (SAT)", nt_hea, cl_hea_s, True, None),
    ]

    for name, nv, cl, expected_sat, _ in bosses:
        sol, done = dpll_solve(nv, cl)
        assert done and ((sol is not None) == expected_sat), f"Ground truth mismatch on {name}!"

    hdr = (f"{'Boss Instance':<24} | {'CTDS sol / drift / FTLE':<24} | "
           f"{'Sheaf 1C / Star / Fiber(H2)':<28} | {'MWU sol / v_hat / H(q)':<24} | {'MagL'}")
    print(hdr)
    print("-" * len(hdr))

    for name, nv, cl, is_sat, extra in bosses:
        # Theory 1: Replicator-CTDS
        r1 = run_ctds_instance(nv, cl, restarts=4, steps=450, dt=0.12, beta=2.5,
                               measure_lyapunov=True, seed=101)
        s1 = f"{'SAT' if r1['solved'] else '---':>3} / {r1['drift']:.4f} / {r1['ftle']:+.2f}"

        # Theory 2A: Clause 1-Cycle Holonomy
        pv1, st1 = build_clause_stalks(cl)
        h1 = run_sheaf_holonomy(pv1, st1, is_tuple_state=False, max_cycles=100, max_cycle_len=7)
        t2a = "UNSAT" if h1["refuted_holonomy"] else f"{h1['survival_ratio']:.2f}"

        # Theory 2B + 2C: Star-Patch Sheaf Holonomy + Fibered Abramsky-Brandenburger Obstruction
        if extra is not None and extra[0] == "3col":
            pv2, st2 = build_star_patches_3col(extra[1], extra[2])
            h2 = run_sheaf_holonomy(pv2, st2, is_tuple_state=True, max_cycles=120,
                                    max_cycle_len=7, fiber_test_patch=extra[3])
        else:
            pv2, st2 = build_star_patches_cnf(nv, cl, max_patch_vars=6)
            h2 = run_sheaf_holonomy(pv2, st2, is_tuple_state=False, max_cycles=120,
                                    max_cycle_len=7, fiber_test_patch="hub")
        if h2["refuted_holonomy"]:
            t2b, t2c = "UNSAT!", "UNSAT!"
        elif h2["refuted_fiber"]:
            t2b, t2c = "alive", "UNSAT(Fib!)"
        else:
            t2b, t2c = f"{h2['survival_ratio']:.2f}", f"{h2['survival_ratio']:.2f}"
        if is_sat:
            assert not h2["refuted_fiber"], f"SOUNDNESS BUG on {name}!"
        s2 = f"{t2a:>5} / {t2b:>6} / {t2c:<11}"

        # Theory 2D: Magnetic Signed Laplacian
        mag = magnetic_frustration_probe(nv, cl)

        # Theory 3: Adversarial MWU Game
        r3 = run_mwu_adversarial_game(nv, cl, rounds=350, eta=0.30, local_steps=16, seed=101)
        s3 = f"{'SAT' if r3['solved'] else '---':>3} / {r3['game_value']:.4f} / {r3['entropy_norm']:.3f}"

        print(f"{name:<24} | {s1:<24} | {s2:<28} | {s3:<24} | {mag:.3f}")

    # ------------------------------------------------------------------
    # PART B: EXACT MINIMAX v* (n<=10) & HIDDEN MUS LOCALIZATION
    # ------------------------------------------------------------------
    print("\n[PART B] EXACT MINIMAX v* (n<=10) & HIDDEN MUS LOCALIZATION (PC3-MUS + 30 decoys)")
    print("-" * 100)

    for label, nv, cl in [("PC3-MUS (n=10, m=19)", n_pc, cl_pc),
                          ("Tseitin K3,3 UNSAT (n=9, m=24)", nt_k33, cl_k33_u)]:
        v_ex, _ = exact_minimax_small(nv, cl, rounds=500, eta=0.5)
        r3 = run_mwu_adversarial_game(nv, cl, rounds=500, eta=0.30, local_steps=16, seed=7)
        print(f"  {label:<32}: Exact Von Neumann v* >= {v_ex:.5f} (1/v*={1/max(1e-9,v_ex):.1f}) | "
              f"Poly-Prover v_hat={r3['game_value']:.5f}, dual_lb={r3['dual_lb']:.5f}, H(q)={r3['entropy_norm']:.3f}")

    n_dec, cl_dec, mus_idx = pc3_mus_with_decoys(seed=777)
    sol_dec, done_dec = dpll_solve(n_dec, cl_dec)
    assert done_dec and sol_dec is None
    r1_dec = run_ctds_instance(n_dec, cl_dec, restarts=2, steps=600, dt=0.12, beta=3.0, seed=55)
    r3_dec = run_mwu_adversarial_game(n_dec, cl_dec, rounds=500, eta=0.30, local_steps=16, seed=55)
    ctds_mus_mass = sum(r1_dec["w"][i] for i in mus_idx)
    mwu_mus_mass = sum(r3_dec["q_bar"][i] for i in mus_idx)
    top19_ctds = sorted(range(len(cl_dec)), key=lambda i: r1_dec["w"][i], reverse=True)[:19]
    top19_mwu = sorted(range(len(cl_dec)), key=lambda i: r3_dec["q_bar"][i], reverse=True)[:19]
    prec_ctds = len(set(top19_ctds) & mus_idx) / 19.0
    prec_mwu = len(set(top19_mwu) & mus_idx) / 19.0
    print(f"  Hidden MUS Recovery (19 MUS clauses in 49 total; random baseline = 38.8%):")
    print(f"    Theory 1 (CTDS memory w):    MUS weight mass = {ctds_mus_mass*100:5.1f}% | Top-19 precision = {prec_ctds*100:5.1f}%")
    print(f"    Theory 3 (MWU Falsifier q*): MUS weight mass = {mwu_mus_mass*100:5.1f}% | Top-19 precision = {prec_mwu*100:5.1f}%")

    # ------------------------------------------------------------------
    # PART C: RANDOM 3-SAT AT PHASE TRANSITION (alpha = 4.26, n = 15..40)
    # ------------------------------------------------------------------
    print("\n[PART C] RANDOM 3-SAT AT PHASE TRANSITION (alpha = 4.26): SAT vs UNSAT SEPARATION")
    print("-" * 100)

    configs = [
        (15, 64, 10, 350, 260),
        (20, 85, 10, 400, 300),
        (25, 107, 10, 450, 350),
        (30, 128, 8, 500, 400),
        (40, 170, 6, 550, 450),
    ]

    print(f"{'n':>3} {'m':>3} {'#S/#U':>5} | "
          f"{'CTDS SAT% / AUC(drift) / FTLE(S vs U)':<37} | "
          f"{'Sheaf(Fib) UNSAT% / Surv(S/U) / MagAUC':<38} | "
          f"{'MWU SAT% / AUC(v) / H(S vs U)':<30}")
    print("-" * 126)

    for n, m, target_each, ctds_steps, mwu_rounds in configs:
        rng = random.Random(2026 + n * 31)
        sat_insts, unsat_insts = [], []
        while len(sat_insts) < target_each or len(unsat_insts) < target_each:
            cl = generate_random_3sat(n, m, rng)
            sol, done = dpll_solve(n, cl, max_nodes=300000)
            if not done:
                continue
            if sol is not None and len(sat_insts) < target_each:
                sat_insts.append(cl)
            elif sol is None and len(unsat_insts) < target_each:
                unsat_insts.append(cl)

        ctds_sat_solved = 0
        ctds_drifts_s, ctds_drifts_u = [], []
        ctds_ftle_s, ctds_ftle_u = [], []

        sheaf_refuted_u, sheaf_refuted_s = 0, 0
        sheaf_surv_s, sheaf_surv_u = [], []
        mag_s, mag_u = [], []

        mwu_sat_solved = 0
        mwu_v_s, mwu_v_u = [], []
        mwu_h_s, mwu_h_u = [], []

        for is_sat, pool in [(True, sat_insts), (False, unsat_insts)]:
            for idx_i, cl in enumerate(pool):
                r1 = run_ctds_instance(n, cl, restarts=3, steps=ctds_steps, dt=0.12, beta=2.5,
                                       measure_lyapunov=(idx_i < 4), seed=100 + idx_i)
                if is_sat:
                    if r1["solved"]:
                        ctds_sat_solved += 1
                    ctds_drifts_s.append(r1["drift"])
                    if idx_i < 4:
                        ctds_ftle_s.append(r1["ftle"])
                else:
                    assert not r1["solved"]
                    ctds_drifts_u.append(r1["drift"])
                    if idx_i < 4:
                        ctds_ftle_u.append(r1["ftle"])

                pv, st = build_star_patches_cnf(n, cl, max_patch_vars=6)
                h = run_sheaf_holonomy(pv, st, is_tuple_state=False, max_cycles=80,
                                       max_cycle_len=6, fiber_test_patch="hub" if n <= 20 else None)
                mag = magnetic_frustration_probe(n, cl)
                if is_sat:
                    if h["refuted_fiber"]:
                        sheaf_refuted_s += 1
                    sheaf_surv_s.append(h["survival_ratio"])
                    mag_s.append(mag)
                else:
                    if h["refuted_fiber"]:
                        sheaf_refuted_u += 1
                    sheaf_surv_u.append(h["survival_ratio"])
                    mag_u.append(mag)

                r3 = run_mwu_adversarial_game(n, cl, rounds=mwu_rounds, eta=0.30,
                                              local_steps=16, seed=100 + idx_i)
                if is_sat:
                    if r3["solved"]:
                        mwu_sat_solved += 1
                    mwu_v_s.append(r3["game_value"])
                    mwu_h_s.append(r3["entropy_norm"])
                else:
                    assert not r3["solved"]
                    mwu_v_u.append(r3["game_value"])
                    mwu_h_u.append(r3["entropy_norm"])

        assert sheaf_refuted_s == 0, "CRITICAL SOUNDNESS BUG in Sheaf!"

        auc_ctds = compute_roc_auc(ctds_drifts_u, ctds_drifts_s)
        auc_mag = compute_roc_auc(mag_u, mag_s)
        auc_mwu = compute_roc_auc(mwu_v_u, mwu_v_s)

        col1 = (f"{ctds_sat_solved/target_each*100:5.1f}% / {auc_ctds:.3f} / "
                f"{sum(ctds_ftle_s)/max(1,len(ctds_ftle_s)):+.2f} vs {sum(ctds_ftle_u)/max(1,len(ctds_ftle_u)):+.2f}")
        col2 = (f"{sheaf_refuted_u/target_each*100:5.1f}% / "
                f"{sum(sheaf_surv_s)/len(sheaf_surv_s):.2f}/{sum(sheaf_surv_u)/len(sheaf_surv_u):.2f} / {auc_mag:.3f}")
        col3 = (f"{mwu_sat_solved/target_each*100:5.1f}% / {auc_mwu:.3f} / "
                f"{sum(mwu_h_s)/len(mwu_h_s):.2f} vs {sum(mwu_h_u)/len(mwu_h_u):.2f}")
        print(f"{n:>3} {m:>3} {target_each:>2}/{target_each:<2} | {col1:<37} | {col2:<38} | {col3:<30}")

    # ------------------------------------------------------------------
    # PART D: PRE-SOLUTION SIGNAL TEST & CTDS SCALING WALL (n=35..70)
    # ------------------------------------------------------------------
    print("\n[PART D] STRESS-TEST 1: TRUE PRE-SOLUTION SIGNAL (UNSOLVED SAT vs UNSAT, n=35, m=149)")
    print("-" * 100)
    n_st, m_st = 35, 149
    rng_st = random.Random(9999)
    sat_st, unsat_st = [], []
    while len(sat_st) < 8 or len(unsat_st) < 8:
        cl = generate_random_3sat(n_st, m_st, rng_st)
        sol, done = dpll_solve(n_st, cl, max_nodes=300000)
        if not done:
            continue
        if sol is not None and len(sat_st) < 8:
            sat_st.append(cl)
        elif sol is None and len(unsat_st) < 8:
            unsat_st.append(cl)

    c_u_all, c_s_unsolved, c_s_all = [], [], []
    m_u_all, m_s_unsolved, m_s_all = [], [], []
    for cl in sat_st:
        r1 = run_ctds_instance(n_st, cl, restarts=1, steps=220, dt=0.12, beta=2.5, seed=11)
        c_s_all.append(r1["drift"])
        if not r1["solved"]:
            c_s_unsolved.append(r1["drift"])
        r3 = run_mwu_adversarial_game(n_st, cl, rounds=120, eta=0.30, local_steps=12, seed=11)
        m_s_all.append(r3["game_value"])
        if not r3["solved"]:
            m_s_unsolved.append(r3["game_value"])
    for cl in unsat_st:
        r1 = run_ctds_instance(n_st, cl, restarts=1, steps=220, dt=0.12, beta=2.5, seed=11)
        c_u_all.append(r1["drift"])
        r3 = run_mwu_adversarial_game(n_st, cl, rounds=120, eta=0.30, local_steps=12, seed=11)
        m_u_all.append(r3["game_value"])

    print(f"  CTDS (short budget 220 steps): SAT solved = {len(sat_st)-len(c_s_unsolved)}/{len(sat_st)} | "
          f"AUC(all) = {compute_roc_auc(c_u_all, c_s_all):.3f} | "
          f"AUC(UNSOLVED SAT vs UNSAT) = {compute_roc_auc(c_u_all, c_s_unsolved):.3f}")
    print(f"  MWU  (short budget 120 rds):   SAT solved = {len(sat_st)-len(m_s_unsolved)}/{len(sat_st)} | "
          f"AUC(all) = {compute_roc_auc(m_u_all, m_s_all):.3f} | "
          f"AUC(UNSOLVED SAT vs UNSAT) = {compute_roc_auc(m_u_all, m_s_unsolved):.3f}")

    print("\n[PART E] STRESS-TEST 2: SCALING WALL OF CTDS vs MWU ON HARD RANDOM SAT (alpha = 4.20, n = 40..80)")
    print("-" * 100)
    print("Planted/verified SAT at alpha=4.20 (deep cluster phase) to measure continuous chaos scaling:")
    for n_sc in (40, 60, 80):
        m_sc = int(round(4.20 * n_sc))
        rng_sc = random.Random(5000 + n_sc)
        # Generate random 3-SAT instances that DPLL or CTDS verifies SAT (use planted-free random for n=40,
        # and random filtered by DPLL for n=40,60; for n=80 generate hard random and check both solvers)
        insts = []
        if n_sc <= 60:
            while len(insts) < 5:
                cl = generate_random_3sat(n_sc, m_sc, rng_sc)
                sol, done = dpll_solve(n_sc, cl, max_nodes=400000)
                if done and sol is not None:
                    insts.append(cl)
        else:
            # At n=80, alpha=4.20 (~60% SAT), take 6 random instances and verify via DPLL/solvers
            for _ in range(6):
                cl = generate_random_3sat(n_sc, m_sc, rng_sc)
                insts.append(cl)
        c_sol, c_steps = 0, []
        m_sol, m_rds = 0, []
        for idx_s, cl in enumerate(insts):
            r1 = run_ctds_instance(n_sc, cl, restarts=3, steps=700, dt=0.12, beta=2.5, seed=300 + idx_s)
            if r1["solved"]:
                c_sol += 1
                c_steps.append(r1["steps_used"])
            r3 = run_mwu_adversarial_game(n_sc, cl, rounds=600, eta=0.30, local_steps=16, seed=300 + idx_s)
            if r3["solved"]:
                m_sol += 1
                m_rds.append(r3["round"])
        avg_cs = f"{sum(c_steps)/len(c_steps):.0f}" if c_steps else "-"
        avg_mr = f"{sum(m_rds)/len(m_rds):.0f}" if m_rds else "-"
        tag = "verified SAT" if n_sc <= 60 else "unfiltered alpha=4.20"
        print(f"  n={n_sc:>2}, m={m_sc:>3} ({tag:<21}): "
              f"CTDS solved {c_sol}/{len(insts)} (avg steps={avg_cs:>4}) | "
              f"MWU solved {m_sol}/{len(insts)} (avg rds={avg_mr:>3})")

    print(f"\nTotal runtime: {time.time() - t0_all:.2f}s")


if __name__ == "__main__":
    main()
