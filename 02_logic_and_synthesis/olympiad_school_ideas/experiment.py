#!/usr/bin/env python3
"""
Olympiad & School-Math Ideas for 3-SAT / 3-Coloring (P vs NP)
=============================================================
Pure Python 3 standard library only. Deterministic seeds.

Strictly elementary / school-olympiad mathematics (no matrices, tensors, SDP,
sheaves, cohomology, ODEs, or spin glasses):

  Idea O1: Double Counting / Erdős Probabilistic Method
           (school probabilities p_1..p_n in [0,1], linear-in-each-p_i
            expectation E(p), Dirichlet principle E(p) < 1 -> guaranteed SAT,
            greedy conditional expectations, soft descent, and clause-weight
            reinforcement "copying hard clauses").
  Idea O2: Inclusion-Exclusion (PIE), Bonferroni Inequalities (levels 1-3),
           and Exact Disjoint Cube Subtraction (DSOP) on the Boolean hypercube.
  Idea O3: Olympiad Recoloring (Kempe chains + degree <= 2 peeling on 3-COL)
           and School Clause Elimination Rules (UP, Pure Literal, Subsumption,
           Self-Subsumption, Blocked Clause Elimination, Bounded Var Elim).
  Idea O4: School Divisibility / Modular Arithmetic (Fermat's Little Theorem
           1 - V(x)^(p-1) mod p, Chinese Remainder Theorem collisions, and
           monomial explosion of prod (1 - B_c(x)) mod p).
  Idea O5: Original Olympiad Idea — "Proof by Contradiction Domino Probing"
           (Depth-1 Failed Literal Probing & Depth-2 Forbidden-Pairs Method:
            strictly polynomial O(n^2 m) inference of impossible pairs).
"""

import json
import math
import os
import random
import time
from collections import defaultdict, deque
from fractions import Fraction


# ============================================================================
# 0. UTILITIES, EXACT DPLL ORACLE & CANONICAL BOSS BENCHMARKS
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


def count_unsat_clauses(clauses, assign):
    bad = 0
    for cl in clauses:
        ok = False
        for v, pos in cl:
            if (assign[v] == 1) == pos:
                ok = True
                break
        if not ok:
            bad += 1
    return bad


def dpll_solve(n_vars, clauses, max_nodes=300000):
    """Exact DPLL solver with unit propagation & Jeroslow-Wang heuristic."""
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
        assert verify_sat(n_vars, clauses, sol)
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


def generate_planted_3sat(n, m, rng):
    """Random 3-SAT conditioned on satisfying a hidden planted assignment."""
    sol = [rng.randint(0, 1) for _ in range(n)]
    clauses = []
    seen = set()
    while len(clauses) < m:
        vs = tuple(sorted(rng.sample(range(n), 3)))
        signs = tuple(rng.choice((True, False)) for _ in range(3))
        if not any((sol[vs[i]] == 1) == signs[i] for i in range(3)):
            continue
        key = (vs, signs)
        if key in seen:
            continue
        seen.add(key)
        clauses.append([(vs[i], signs[i]) for i in range(3)])
    return clauses, sol


def canonical_pc3_mus():
    """Exact minimal UNSAT 3-CNF counterexample to Dynamic PC_3 (n=10, m=19)."""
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
    return n_total, mus_clauses + decoys


def k4_graph():
    return 4, [(i, j) for i in range(4) for j in range(i + 1, 4)]


def petersen_graph():
    edges = []
    for i in range(5):
        edges.append((min(i, (i + 1) % 5), max(i, (i + 1) % 5)))
        edges.append((5 + min(i, (i + 2) % 5), 5 + max(i, (i + 2) % 5)))
        edges.append((i, 5 + i))
    return 10, sorted(edges)


def grotzsch_graph():
    """Grötzsch graph M_4: 11 vertices, 20 edges, triangle-free, chi=4."""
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


def mycielski_step(n_v, edges):
    """Apply Mycielski construction M(G): 2*n + 1 vertices, chi increases by 1."""
    new_edges = set(edges)
    for u, v in edges:
        new_edges.add((u, n_v + v))
        new_edges.add((v, n_v + u))
    apex = 2 * n_v
    for i in range(n_v):
        new_edges.add((n_v + i, apex))
    return 2 * n_v + 1, sorted((min(u, v), max(u, v)) for u, v in new_edges)


def mycielski_m5_graph():
    n4, e4 = grotzsch_graph()
    return mycielski_step(n4, e4)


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


def generate_php(pigeons, holes):
    """Pigeonhole Principle: pigeons -> holes. UNSAT iff pigeons > holes."""
    n_vars = pigeons * holes
    clauses = []
    # Every pigeon must be in at least one hole
    for i in range(pigeons):
        clauses.append([(i * holes + j, True) for j in range(holes)])
    # No two pigeons in the same hole
    for j in range(holes):
        for i1 in range(pigeons):
            for i2 in range(i1 + 1, pigeons):
                clauses.append([(i1 * holes + j, False), (i2 * holes + j, False)])
    return n_vars, clauses


# ============================================================================
# IDEA O1: ERDŐS PROBABILISTIC METHOD & CONDITIONAL EXPECTATIONS
# ============================================================================

def erdos_expected_violations(clauses, probs, weights=None):
    """E(p) = sum_c w_c * prod_{l in c} Pr(l=0). Pure school polynomial."""
    total = 0.0
    if weights is None:
        for cl in clauses:
            prod = 1.0
            for v, pos in cl:
                prod *= (1.0 - probs[v]) if pos else probs[v]
            total += prod
    else:
        for cl, w in zip(clauses, weights):
            prod = 1.0
            for v, pos in cl:
                prod *= (1.0 - probs[v]) if pos else probs[v]
            total += w * prod
    return total


def erdos_slopes(n_vars, clauses, probs, weights=None):
    """
    Since E(p) is linear in each p_i separately: E(p) = A_i + B_i * p_i,
    compute the exact slope B_i = E(p_i=1) - E(p_i=0) without calculus!
    """
    slopes = [0.0] * n_vars
    for idx, cl in enumerate(clauses):
        w = 1.0 if weights is None else weights[idx]
        k = len(cl)
        qs = [(1.0 - probs[v]) if pos else probs[v] for v, pos in cl]
        for j in range(k):
            v, pos = cl[j]
            other = w
            for t in range(k):
                if t != j:
                    other *= qs[t]
            # if pos: q_j = 1 - p_v -> coefficient of p_v is -other
            # if not pos: q_j = p_v -> coefficient of p_v is +other
            slopes[v] += (-other) if pos else other
    return slopes


def erdos_derandomize(n_vars, clauses, init_probs, weights=None, dynamic_order=True):
    """
    Method of Conditional Expectations:
    Fix variables one by one to 0 or 1, always choosing the side with smaller E(p).
    Returns (assign, final_unsat, dirichlet_cert_step) where dirichlet_cert_step is
    the number of fixed variables when unweighted E(p) first dropped strictly < 1
    while some variables were still fractional (or None).
    """
    probs = list(init_probs)
    fixed = [False] * n_vars
    dirichlet_step = None

    # Check if already certified at start (with all/some vars still in (0,1))
    if any(0.0 < probs[i] < 1.0 for i in range(n_vars)):
        if erdos_expected_violations(clauses, probs) < 1.0 - 1e-12:
            dirichlet_step = 0

    for step in range(n_vars):
        slopes = erdos_slopes(n_vars, clauses, probs, weights)
        if dynamic_order:
            best_v = max((i for i in range(n_vars) if not fixed[i]), key=lambda i: abs(slopes[i]))
        else:
            best_v = next(i for i in range(n_vars) if not fixed[i])

        # E(p_v = 1) - E(p_v = 0) = slopes[best_v]
        probs[best_v] = 1.0 if slopes[best_v] < 0.0 else 0.0
        fixed[best_v] = True

        if dirichlet_step is None and step < n_vars - 1:
            if any(not fixed[i] and 0.0 < probs[i] < 1.0 for i in range(n_vars)):
                if erdos_expected_violations(clauses, probs) < 1.0 - 1e-12:
                    dirichlet_step = step + 1

    assign = [1 if probs[i] >= 0.5 else 0 for i in range(n_vars)]
    unsat = count_unsat_clauses(clauses, assign)
    return assign, unsat, dirichlet_step


def erdos_soft_descent(n_vars, clauses, weights=None, rounds=45, step_frac=0.35, init_probs=None):
    """
    Move p_i in [0,1] gently toward the better endpoint (0 or 1) using only the
    sign of the linear coefficient B_i. As soon as E(p) < 1 (Dirichlet!),
    exact derandomization is mathematically guaranteed to return a SAT solution!
    """
    probs = [0.5] * n_vars if init_probs is None else list(init_probs)
    certified_before_derand = False
    for r in range(rounds):
        # Update each variable by moving step_frac toward the lower-expectation endpoint
        # Compute variable-wise incident clauses for speed
        slopes = erdos_slopes(n_vars, clauses, probs, weights)
        max_move = 0.0
        for i in range(n_vars):
            if slopes[i] < -1e-12:
                target = 1.0
            elif slopes[i] > 1e-12:
                target = 0.0
            else:
                continue
            new_p = probs[i] + step_frac * (target - probs[i])
            max_move = max(max_move, abs(new_p - probs[i]))
            probs[i] = new_p
        e_unw = erdos_expected_violations(clauses, probs)
        if e_unw < 1.0 - 1e-9:
            certified_before_derand = True
            break
        if max_move < 1e-6:
            break

    assign, unsat, d_step = erdos_derandomize(n_vars, clauses, probs, weights, dynamic_order=True)
    return assign, unsat, certified_before_derand, probs


def erdos_weighted_reinforce(n_vars, clauses, max_rounds=40, soft_rounds=25):
    """
    Weighted Erdős Method ("Re-writing stubborn clauses"):
    Start with w_c = 1. Run soft Erdős + derandomization. If any clauses remain
    violated, increment their integer multiplicity w_c += 1 (literally copying
    those clauses into the formula!) and repeat with a warm pull toward 0.5.
    """
    weights = [1] * len(clauses)
    probs = [0.5] * n_vars
    best_unsat = len(clauses)
    best_assign = [0] * n_vars
    for rnd in range(max_rounds):
        assign, unsat, cert, end_probs = erdos_soft_descent(
            n_vars, clauses, weights=weights, rounds=soft_rounds, step_frac=0.35, init_probs=probs
        )
        if unsat < best_unsat:
            best_unsat = unsat
            best_assign = assign
        if unsat == 0:
            return assign, 0, rnd + 1
        # Reinforce violated clauses (pure integer addition!)
        for idx, cl in enumerate(clauses):
            if not any((assign[v] == 1) == pos for v, pos in cl):
                weights[idx] += 1
        # Pull probabilities halfway back to 0.5 so stuck variables can flip
        probs = [0.5 * p + 0.25 for p in end_probs]
    return best_assign, best_unsat, max_rounds


def run_idea_o1():
    print("\n" + "=" * 78)
    print("IDEA O1: ERDŐS PROBABILISTIC METHOD & CONDITIONAL EXPECTATIONS")
    print("=" * 78)

    results = {"random_3sat": [], "boss_sat_twins": [], "minimal_counterexample": None}
    alphas = [3.0, 3.5, 4.0, 4.20, 4.26]
    ns = [20, 30, 40, 60]
    n_trials = 20

    print(f"{'n':>3} {'alpha':>5} {'m':>4} | {'1A-Fix':>7} {'1A-Dyn':>7} {'1B-Soft':>7} {'1B-Dir<1':>8} {'1C-Wgt':>7} | {'avg_rnd':>7}")
    print("-" * 78)

    for n in ns:
        for alpha in alphas:
            m = int(round(alpha * n))
            rng = random.Random(10000 + n * 100 + int(alpha * 100))
            instances = []
            if n <= 40:
                # Sample until we get n_trials genuinely SAT random 3-SAT instances
                attempts = 0
                while len(instances) < n_trials and attempts < 400:
                    attempts += 1
                    cl = generate_random_3sat(n, m, rng)
                    sol, ok = dpll_solve(n, cl, max_nodes=80000)
                    if ok and sol is not None:
                        instances.append(cl)
            else:
                # For n=60, use planted-SAT instances so ground truth is 100% SAT
                for _ in range(n_trials):
                    cl, _ = generate_planted_3sat(n, m, rng)
                    instances.append(cl)

            c_1a_fix = 0
            c_1a_dyn = 0
            c_1b_soft = 0
            c_1b_cert = 0
            c_1c_wgt = 0
            wgt_rounds = []

            for cl in instances:
                _, u1, _ = erdos_derandomize(n, cl, [0.5] * n, dynamic_order=False)
                if u1 == 0:
                    c_1a_fix += 1
                _, u2, _ = erdos_derandomize(n, cl, [0.5] * n, dynamic_order=True)
                if u2 == 0:
                    c_1a_dyn += 1
                _, u3, cert, _ = erdos_soft_descent(n, cl, rounds=45, step_frac=0.35)
                if u3 == 0:
                    c_1b_soft += 1
                if cert:
                    c_1b_cert += 1
                _, u4, rnds = erdos_weighted_reinforce(n, cl, max_rounds=40, soft_rounds=25)
                if u4 == 0:
                    c_1c_wgt += 1
                    wgt_rounds.append(rnds)

            tot = len(instances)
            avg_r = sum(wgt_rounds) / len(wgt_rounds) if wgt_rounds else 0.0
            tag = " (planted)" if n == 60 else ""
            print(
                f"{n:>3} {alpha:>5.2f} {m:>4} | "
                f"{c_1a_fix:>2}/{tot:<2}   "
                f"{c_1a_dyn:>2}/{tot:<2}   "
                f"{c_1b_soft:>2}/{tot:<2}   "
                f"{c_1b_cert:>2}/{tot:<2}    "
                f"{c_1c_wgt:>2}/{tot:<2}   | {avg_r:>6.1f}{tag}"
            )
            results["random_3sat"].append({
                "n": n, "alpha": alpha, "m": m, "planted": (n == 60), "trials": tot,
                "1A_fix": c_1a_fix, "1A_dyn": c_1a_dyn, "1B_soft": c_1b_soft,
                "1B_dirichlet_cert": c_1b_cert, "1C_weighted": c_1c_wgt,
                "1C_avg_rounds": round(avg_r, 2),
            })

    # Test on SAT twins of structured bosses
    print("\nStructured SAT twins (Idea O1):")
    _, pc3_cl = canonical_pc3_mus()
    g_n, g_e = grotzsch_graph()
    gm_n, gm_cl = graph_3col_to_cnf(g_n, [e for e in g_e if e != (5, 10)])
    ts_k33_n, ts_k33_cl = generate_tseitin_mod2(k33_edges(), odd_parity=False)
    ts_pet_n, ts_pet_cl = generate_tseitin_mod2(petersen_graph()[1], odd_parity=False)
    php4_sat_n, php4_sat_cl = generate_php(4, 4)

    sat_bosses = [
        ("PC3-MUS - 1 clause", 10, pc3_cl[:-1]),
        ("Grötzsch - e (3-COL)", gm_n, gm_cl),
        ("Tseitin K3,3 (SAT)", ts_k33_n, ts_k33_cl),
        ("Tseitin Petersen (SAT)", ts_pet_n, ts_pet_cl),
        ("PHP 4->4 (SAT)", php4_sat_n, php4_sat_cl),
    ]
    for name, nv, cl in sat_bosses:
        _, u1, _ = erdos_derandomize(nv, cl, [0.5] * nv, dynamic_order=True)
        _, u2, cert, _ = erdos_soft_descent(nv, cl, rounds=60, step_frac=0.35)
        _, u3, rnds = erdos_weighted_reinforce(nv, cl, max_rounds=80, soft_rounds=25)
        print(f"  {name:<24} (n={nv:>2}, m={len(cl):>3}): 1A_unsat={u1}, 1B_unsat={u2} (cert={cert}), 1C_unsat={u3} (rnd={rnds})")
        results["boss_sat_twins"].append({
            "name": name, "n": nv, "m": len(cl),
            "1A_dyn_unsat": u1, "1B_soft_unsat": u2, "1B_cert": cert,
            "1C_wgt_unsat": u3, "1C_rounds": rnds,
        })

    # Find a tiny minimal counterexample (n=4) where 1A and 1B both fail on a SAT 3-CNF!
    rng_ce = random.Random(42)
    min_ce = None
    for n_ce in (4, 5):
        for m_ce in range(8, 22):
            for _ in range(300):
                cl = generate_random_3sat(n_ce, m_ce, rng_ce)
                sol, ok = dpll_solve(n_ce, cl)
                if not (ok and sol is not None):
                    continue
                _, u1, _ = erdos_derandomize(n_ce, cl, [0.5] * n_ce, dynamic_order=False)
                _, u2, _ = erdos_derandomize(n_ce, cl, [0.5] * n_ce, dynamic_order=True)
                _, u3, _, _ = erdos_soft_descent(n_ce, cl, rounds=60, step_frac=0.35)
                if u1 > 0 and u2 > 0 and u3 > 0:
                    _, u4, rnds = erdos_weighted_reinforce(n_ce, cl, max_rounds=40, soft_rounds=25)
                    min_ce = {
                        "n": n_ce, "m": m_ce, "clauses": cl, "solution": sol,
                        "E_half": round(erdos_expected_violations(cl, [0.5] * n_ce), 4),
                        "1A_fix_unsat": u1, "1A_dyn_unsat": u2,
                        "1B_soft_unsat": u3, "1C_wgt_unsat": u4, "1C_rounds": rnds,
                    }
                    break
            if min_ce:
                break
        if min_ce:
            break

    if min_ce:
        print(f"\nMinimal SAT counterexample to 1A & 1B: n={min_ce['n']}, m={min_ce['m']}, E(1/2)={min_ce['E_half']}, "
              f"1A_fix={min_ce['1A_fix_unsat']}, 1A_dyn={min_ce['1A_dyn_unsat']}, 1B={min_ce['1B_soft_unsat']}, "
              f"1C={min_ce['1C_wgt_unsat']} (rnd={min_ce['1C_rounds']})")
    results["minimal_counterexample"] = min_ce
    return results


# ============================================================================
# IDEA O2: INCLUSION-EXCLUSION (BONFERRONI) & DISJOINT CUBE SUBTRACTION (DSOP)
# ============================================================================

def clause_to_forbidden_cube(cl):
    """
    A clause forbids the assignments where EVERY literal is FALSE.
    Encode cube as (mask, val): fixed vars mask, required values val.
    """
    mask = 0
    val = 0
    for v, pos in cl:
        bit = 1 << v
        if mask & bit:
            # Duplicate or tautology
            req = 0 if pos else bit
            if (val & bit) != req:
                return None  # tautology forbids nothing
        mask |= bit
        if not pos:
            val |= bit  # negative literal (~x_v) is falsified when x_v = 1
    return (mask, val)


def cube_intersect(c1, c2):
    m1, v1 = c1
    m2, v2 = c2
    if ((m1 & m2) & (v1 ^ v2)) != 0:
        return None
    return (m1 | m2, v1 | v2)


def cube_measure_float(cube):
    return 2.0 ** (-cube[0].bit_count())


def bonferroni_levels(clauses, compute_s3=True):
    """Exact S1, S2, S3 (as fractions of 2^n) for forbidden cubes."""
    cubes = []
    for cl in clauses:
        c = clause_to_forbidden_cube(cl)
        if c is not None:
            cubes.append(c)
    m = len(cubes)
    s1 = sum(cube_measure_float(c) for c in cubes)

    s2 = 0.0
    pairs = []
    for i in range(m):
        ci = cubes[i]
        for j in range(i + 1, m):
            cij = cube_intersect(ci, cubes[j])
            if cij is not None:
                s2 += cube_measure_float(cij)
                if compute_s3:
                    pairs.append((j, cij))

    s3 = None
    if compute_s3 and m <= 120:
        s3 = 0.0
        for j, cij in pairs:
            for k in range(j + 1, m):
                cijk = cube_intersect(cij, cubes[k])
                if cijk is not None:
                    s3 += cube_measure_float(cijk)

    return {
        "m": m,
        "S1": s1,
        "S2": s2,
        "S3": s3,
        "low2": s1 - s2,
        "up3": (s1 - s2 + s3) if s3 is not None else None,
    }


def subtract_cube(b_cube, a_cube):
    r"""
    Exact school subtraction B \ A as a list of pairwise disjoint cubes.
    """
    mb, vb = b_cube
    ma, va = a_cube
    # Conflict => disjoint => B \ A = B
    if ((ma & mb) & (va ^ vb)) != 0:
        return [b_cube]
    diff = ma & ~mb
    if diff == 0:
        # B is completely inside A => empty
        return []
    pieces = []
    cur_m = mb
    cur_v = vb
    while diff:
        bit = diff & -diff
        diff ^= bit
        # Piece disagreeing with A on `bit`
        a_bit_val = va & bit
        pieces.append((cur_m | bit, cur_v | (bit ^ a_bit_val)))
        # Agree with A on `bit` for remaining pieces
        cur_m |= bit
        cur_v |= a_bit_val
    return pieces


def dsop_disjoint_cubes(n_vars, clauses, max_cubes=25000, greedy_order=False):
    """
    Maintain an exact partition of the forbidden region union_{i<=t} B_i
    into pairwise disjoint cubes. Exact integer volume scaled by 2^n.
    """
    raw_cubes = []
    for cl in clauses:
        c = clause_to_forbidden_cube(cl)
        if c is not None:
            raw_cubes.append(c)

    if greedy_order:
        # Order clauses: shortest first, then maximizing shared variables with already placed
        ordered = []
        remaining = list(raw_cubes)
        seen_mask = 0
        while remaining:
            if not ordered:
                best_i = min(range(len(remaining)), key=lambda i: remaining[i][0].bit_count())
            else:
                best_i = max(
                    range(len(remaining)),
                    key=lambda i: (
                        (remaining[i][0] & seen_mask).bit_count(),
                        -remaining[i][0].bit_count(),
                    ),
                )
            chosen = remaining.pop(best_i)
            ordered.append(chosen)
            seen_mask |= chosen[0]
        raw_cubes = ordered

    total_space = 1 << n_vars
    covered_vol = 0
    disjoint = []
    trace = []
    exploded_at = None

    for step, c in enumerate(raw_cubes, start=1):
        pending = [c]
        for d in disjoint:
            if not pending:
                break
            dm, dv = d
            next_pending = []
            for p in pending:
                pm, pv = p
                if ((dm & pm) & (dv ^ pv)) != 0:
                    next_pending.append(p)
                else:
                    next_pending.extend(subtract_cube(p, d))
            pending = next_pending
            if len(disjoint) + len(pending) > max_cubes:
                exploded_at = step
                break

        if exploded_at is not None:
            trace.append((step, len(disjoint) + len(pending), covered_vol / total_space))
            break

        for p in pending:
            disjoint.append(p)
            covered_vol += 1 << (n_vars - p[0].bit_count())

        trace.append((step, len(disjoint), covered_vol / total_space))
        if covered_vol == total_space:
            return {
                "status": "PROVED_UNSAT",
                "steps_used": step,
                "m": len(raw_cubes),
                "final_cubes": len(disjoint),
                "coverage": 1.0,
                "exploded_at": None,
                "trace": trace,
            }

    if exploded_at is not None:
        return {
            "status": "EXPLODED",
            "steps_used": exploded_at,
            "m": len(raw_cubes),
            "final_cubes": max_cubes,
            "coverage": covered_vol / total_space,
            "exploded_at": exploded_at,
            "trace": trace,
        }

    return {
        "status": "PROVED_SAT",
        "steps_used": len(raw_cubes),
        "m": len(raw_cubes),
        "final_cubes": len(disjoint),
        "coverage": covered_vol / total_space,
        "exact_sat_count": total_space - covered_vol,
        "exploded_at": None,
        "trace": trace,
    }


def run_idea_o2():
    print("\n" + "=" * 78)
    print("IDEA O2: INCLUSION-EXCLUSION (BONFERRONI) & DISJOINT CUBES (DSOP)")
    print("=" * 78)

    results = {"bonferroni": [], "dsop": []}

    _, pc3_cl = canonical_pc3_mus()
    g_n, g_e = grotzsch_graph()
    g_cnf_n, g_cnf_cl = graph_3col_to_cnf(g_n, g_e)
    ts_k33_n, ts_k33_cl = generate_tseitin_mod2(k33_edges(), odd_parity=True)
    ts_pet_n, ts_pet_cl = generate_tseitin_mod2(petersen_graph()[1], odd_parity=True)
    ts_hea_n, ts_hea_cl = generate_tseitin_mod2(heawood_edges(), odd_parity=True)
    php3_n, php3_cl = generate_php(4, 3)
    php4_n, php4_cl = generate_php(5, 4)
    php5_n, php5_cl = generate_php(6, 5)

    rng = random.Random(2026)
    r12_cl = generate_random_3sat(12, 51, rng)
    r15_cl = generate_random_3sat(15, 64, rng)
    r18_cl = generate_random_3sat(18, 77, rng)
    r20_cl = generate_random_3sat(20, 85, rng)
    r24_cl = generate_random_3sat(24, 102, rng)
    r25_cl = generate_random_3sat(25, 106, rng)
    r28_cl = generate_random_3sat(28, 119, rng)
    r15_low = generate_random_3sat(15, 15, rng)  # alpha=1.0
    r15_med = generate_random_3sat(15, 30, rng)  # alpha=2.0

    # Part 2A: Bonferroni
    print("\n[2A] Bonferroni Inequalities (fractions of 2^n):")
    print(f"{'Instance':<24} {'n':>3} {'m':>4} | {'S1':>8} {'S1-S2':>10} {'S1-S2+S3':>12} | {'Verdict'}")
    print("-" * 78)
    bonf_cases = [
        ("Random 3-SAT a=1.0", 15, r15_low),
        ("Random 3-SAT a=2.0", 15, r15_med),
        ("PC3-MUS (UNSAT)", 10, pc3_cl),
        ("PC3-MUS - 1 (SAT)", 10, pc3_cl[:-1]),
        ("Tseitin K3,3 (UNSAT)", ts_k33_n, ts_k33_cl),
        ("Tseitin Petersen (UNSAT)", ts_pet_n, ts_pet_cl),
        ("PHP_3 (4->3, UNSAT)", php3_n, php3_cl),
        ("PHP_4 (5->4, UNSAT)", php4_n, php4_cl),
        ("Grötzsch M4 (3-COL)", g_cnf_n, g_cnf_cl),
        ("Random 3-SAT n=15 a=4.26", 15, r15_cl),
        ("Random 3-SAT n=20 a=4.26", 20, r20_cl),
        ("Random 3-SAT n=25 a=4.26", 25, r25_cl),
    ]
    for name, nv, cl in bonf_cases:
        b = bonferroni_levels(cl, compute_s3=(len(cl) <= 115))
        if b["S1"] < 1.0:
            verd = "CERT_SAT (S1<1)"
        elif b["up3"] is not None and b["up3"] < 1.0:
            verd = "CERT_SAT (S1-S2+S3<1)"
        else:
            verd = "USELESS (oscillates)"
        up3_str = f"{b['up3']:>12.2f}" if b["up3"] is not None else f"{'N/A':>12}"
        print(f"{name:<24} {nv:>3} {b['m']:>4} | {b['S1']:>8.3f} {b['low2']:>10.2f} {up3_str} | {verd}")
        results["bonferroni"].append({"name": name, "n": nv, **b, "verdict": verd})

    # Part 2B: Disjoint Cube Subtraction (DSOP)
    print("\n[2B] Exact Disjoint Cube Subtraction (DSOP, limit = 25,000 cubes):")
    print(f"{'Instance':<24} {'n':>3} {'m':>4} {'Ord':<5} | {'Status':<12} {'Step':>7} {'Cubes':>7} {'Cov% / #SAT'}")
    print("-" * 78)
    dsop_cases = [
        ("PC3-MUS (UNSAT)", 10, pc3_cl),
        ("PC3-MUS - 1 (SAT)", 10, pc3_cl[:-1]),
        ("Tseitin K3,3 (UNSAT)", ts_k33_n, ts_k33_cl),
        ("Tseitin Petersen (UNSAT)", ts_pet_n, ts_pet_cl),
        ("Tseitin Heawood (UNSAT)", ts_hea_n, ts_hea_cl),
        ("PHP_3 (4->3, UNSAT)", php3_n, php3_cl),
        ("PHP_4 (5->4, UNSAT)", php4_n, php4_cl),
        ("PHP_5 (6->5, UNSAT)", php5_n, php5_cl),
        ("Grötzsch M4 (3-COL)", g_cnf_n, g_cnf_cl),
        ("Random 3-SAT n=12", 12, r12_cl),
        ("Random 3-SAT n=15", 15, r15_cl),
        ("Random 3-SAT n=18", 18, r18_cl),
        ("Random 3-SAT n=20", 20, r20_cl),
        ("Random 3-SAT n=24", 24, r24_cl),
        ("Random 3-SAT n=28", 28, r28_cl),
    ]
    for name, nv, cl in dsop_cases:
        for greedy in (False, True):
            res = dsop_disjoint_cubes(nv, cl, max_cubes=25000, greedy_order=greedy)
            ord_lbl = "Grdy" if greedy else "Orig"
            step_str = f"{res['steps_used']}/{res['m']}"
            if res["status"] == "PROVED_SAT":
                cov_str = f"{100.0*res['coverage']:.4f}% (#SAT={res['exact_sat_count']})"
            else:
                cov_str = f"{100.0*res['coverage']:.4f}%"
            print(
                f"{name:<24} {nv:>3} {len(cl):>4} {ord_lbl:<5} | "
                f"{res['status']:<12} {step_str:>7} {res['final_cubes']:>7} {cov_str}"
            )
            results["dsop"].append({
                "name": name, "n": nv, "m": len(cl), "order": ord_lbl,
                "status": res["status"], "steps_used": res["steps_used"],
                "final_cubes": res["final_cubes"], "coverage": round(res["coverage"], 8),
                "exact_sat_count": res.get("exact_sat_count"),
                "exploded_at": res["exploded_at"],
                "trace_sample": res["trace"][::max(1, len(res["trace"]) // 8)],
            })
    return results


# ============================================================================
# IDEA O3: KEMPE CHAINS (3-COLORING) & SCHOOL SIMPLIFICATION RULES (3-SAT)
# ============================================================================

def verify_3coloring(n_v, edges, colors):
    if len(colors) != n_v or any(c not in (0, 1, 2) for c in colors):
        return False
    return all(colors[u] != colors[v] for u, v in edges)


def kempe_peel_and_color(n_v, edges, allow_multi_walk=True, max_walk_steps=4000, seed=42):
    """
    School Olympiad 3-coloring:
      1. Peel vertices of degree <= 2 (always re-colorable at the end).
      2. Greedy DSATUR ordering on the 3-core with 1-step Kempe chain swaps.
      3. Optional multi-step Kempe conflict-pushing walk.
    """
    adj = [set() for _ in range(n_v)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)

    # Step 1: Peel degree <= 2
    active = set(range(n_v))
    peeled = []
    changed = True
    while changed:
        changed = False
        for v in sorted(active):
            deg = sum(1 for nb in adj[v] if nb in active)
            if deg <= 2:
                active.remove(v)
                peeled.append(v)
                changed = True
    core_size = len(active)

    # Helper: Kempe component of start vertex `u` using colors {c1, c2}
    def kempe_component(u, c1, c2, col_map):
        comp = {u}
        q = deque([u])
        while q:
            x = q.popleft()
            target = c2 if col_map[x] == c1 else c1
            for nb in adj[x]:
                if nb in col_map and col_map[nb] == target and nb not in comp:
                    comp.add(nb)
                    q.append(nb)
        return comp

    # Step 2: DSATUR + 1-step Kempe on the 3-core
    col_map = {}
    kempe_swaps_1step = 0
    stuck_vertices = []
    uncolored = set(active)

    while uncolored:
        # Pick vertex with max distinct neighbor colors, tie-break by degree in core
        v = max(
            uncolored,
            key=lambda x: (
                len({col_map[nb] for nb in adj[x] if nb in col_map}),
                sum(1 for nb in adj[x] if nb in active),
                -x,
            ),
        )
        uncolored.remove(v)
        used = {col_map[nb] for nb in adj[v] if nb in col_map}
        free = [c for c in (0, 1, 2) if c not in used]
        if free:
            col_map[v] = free[0]
            continue

        # All 3 colors used! Try 1-step Kempe chain swap to free a color for v.
        freed = False
        for c1 in (0, 1, 2):
            for c2 in (0, 1, 2):
                if c1 == c2:
                    continue
                # Find all c1-neighbors of v; swap their (c1, c2)-components simultaneously
                # This frees c1 iff NONE of these components contains a c2-neighbor of v!
                c1_nbs = [nb for nb in adj[v] if nb in col_map and col_map[nb] == c1]
                c2_nbs = {nb for nb in adj[v] if nb in col_map and col_map[nb] == c2}
                union_comp = set()
                blocked = False
                for u in c1_nbs:
                    if u in union_comp:
                        continue
                    comp = kempe_component(u, c1, c2, col_map)
                    if comp & c2_nbs:
                        blocked = True
                        break
                    union_comp |= comp
                if not blocked:
                    for x in union_comp:
                        col_map[x] = c2 if col_map[x] == c1 else c1
                    col_map[v] = c1
                    kempe_swaps_1step += 1
                    freed = True
                    break
            if freed:
                break

        if not freed:
            stuck_vertices.append(v)
            col_map[v] = 0  # temporarily place with conflict

    # Count conflicts on core after 1-step Kempe
    core_edges = [(u, v) for u, v in edges if u in active and v in active]
    def count_conf(cm):
        return sum(1 for u, v in core_edges if cm[u] == cm[v])

    conf_after_1step = count_conf(col_map)
    solved_1step = (conf_after_1step == 0)

    # Step 3: Multi-step Kempe conflict-pushing walk (if needed)
    walk_steps = 0
    solved_walk = solved_1step
    min_conf_walk = conf_after_1step
    if not solved_1step and allow_multi_walk and core_size > 0:
        rng = random.Random(seed)
        cm = dict(col_map)
        for step in range(1, max_walk_steps + 1):
            bad_edges = [(u, v) for u, v in core_edges if cm[u] == cm[v]]
            if not bad_edges:
                col_map = cm
                solved_walk = True
                walk_steps = step - 1
                min_conf_walk = 0
                break
            if len(bad_edges) < min_conf_walk:
                min_conf_walk = len(bad_edges)
            u, v = rng.choice(bad_edges)
            w = u if rng.random() < 0.5 else v
            old_c = cm[w]
            other_cs = [c for c in (0, 1, 2) if c != old_c]
            # Try changing w to the color with fewest immediate conflicts, or Kempe-push a neighbor
            best_c = min(other_cs, key=lambda c: sum(1 for nb in adj[w] if nb in active and cm[nb] == c))
            if rng.random() < 0.35:
                # Kempe chain recolor on a random (c1, c2) component starting at w
                new_c = rng.choice(other_cs)
                # Temporarily exclude one conflicting neighbor to break cycles
                comp = {w}
                q = deque([w])
                while q:
                    x = q.popleft()
                    nxt = new_c if cm[x] == old_c else old_c
                    for nb in adj[x]:
                        if nb in active and cm[nb] == nxt and nb not in comp:
                            comp.add(nb)
                            q.append(nb)
                for x in comp:
                    cm[x] = new_c if cm[x] == old_c else old_c
            else:
                cm[w] = best_c
            walk_steps = step

    # Rebuild peeled vertices in reverse order (always valid!)
    if solved_walk:
        for v in reversed(peeled):
            used = {col_map[nb] for nb in adj[v] if nb in col_map}
            col_map[v] = next(c for c in (0, 1, 2) if c not in used)
        full_colors = [col_map[i] for i in range(n_v)]
        assert verify_3coloring(n_v, edges, full_colors)

    return {
        "n_v": n_v,
        "n_e": len(edges),
        "peeled": len(peeled),
        "core_size": core_size,
        "kempe_1step_swaps": kempe_swaps_1step,
        "stuck_1step": len(stuck_vertices),
        "conf_1step": conf_after_1step,
        "solved_1step": solved_1step,
        "solved_walk": solved_walk,
        "walk_steps": walk_steps,
        "min_conf_walk": min_conf_walk,
    }


def school_simplify_cnf(n_vars, clauses, enable_bve=True):
    """
    Pure school-level CNF simplification rules iterated to fixed point:
      1. Unit Propagation (UP)
      2. Pure Literal Elimination (PLE)
      3. Subsumption: A subset B => delete B
      4. Self-Subsumption: (A u {l}) & (A u {-l} u B) => delete -l from second
      5. Blocked Clause Elimination (BCE)
      6. Bounded Variable Elimination (BVE, non-increasing clause count delta_m <= 0)
    """
    # Represent clauses as list of frozensets of signed ints (+(v+1) or -(v+1))
    f = []
    for cl in clauses:
        s = frozenset((v + 1) if pos else -(v + 1) for v, pos in cl)
        if any(-l in s for l in s):
            continue
        f.append(s)
    f = list(dict.fromkeys(f))

    stats = defaultdict(int)
    init_m = len(f)
    init_vars = len({abs(l) for cl in f for l in cl})

    def is_taut(cl_set):
        return any(-l in cl_set for l in cl_set)

    while True:
        changed = False

        # 0. Empty clause check
        if any(len(cl) == 0 for cl in f):
            return {
                "status": "UNSAT",
                "init_n": init_vars, "init_m": init_m,
                "final_n": 0, "final_m": 1,
                "stats": dict(stats),
            }
        if not f:
            return {
                "status": "SAT",
                "init_n": init_vars, "init_m": init_m,
                "final_n": 0, "final_m": 0,
                "stats": dict(stats),
            }

        # 1. Unit Propagation
        units = [next(iter(cl)) for cl in f if len(cl) == 1]
        if units:
            u = units[0]
            stats["UP"] += 1
            new_f = []
            for cl in f:
                if u in cl:
                    continue
                if -u in cl:
                    new_f.append(cl - {-u})
                else:
                    new_f.append(cl)
            f = list(dict.fromkeys(new_f))
            changed = True
            continue

        # 2. Pure Literal Elimination
        lits = {l for cl in f for l in cl}
        pure = [l for l in lits if -l not in lits]
        if pure:
            p_set = set(pure)
            stats["PLE"] += len(pure)
            f = [cl for cl in f if not (cl & p_set)]
            changed = True
            continue

        # 3. Subsumption
        f.sort(key=len)
        removed = set()
        for i in range(len(f)):
            if i in removed:
                continue
            ci = f[i]
            for j in range(i + 1, len(f)):
                if j in removed:
                    continue
                if ci.issubset(f[j]):
                    removed.add(j)
        if removed:
            stats["Subsumption"] += len(removed)
            f = [cl for idx, cl in enumerate(f) if idx not in removed]
            changed = True
            continue

        # 4. Self-Subsumption: ci = A u {l}, cj = A u {-l} u B
        self_sub_done = False
        for i in range(len(f)):
            ci = f[i]
            for l in ci:
                rest = ci - {l}
                neg_l = -l
                for j in range(len(f)):
                    if i == j:
                        continue
                    cj = f[j]
                    if neg_l in cj and rest.issubset(cj):
                        f[j] = cj - {neg_l}
                        stats["SelfSub"] += 1
                        self_sub_done = True
                        break
                if self_sub_done:
                    break
            if self_sub_done:
                break
        if self_sub_done:
            f = list(dict.fromkeys(f))
            changed = True
            continue

        # 5. Blocked Clause Elimination (BCE)
        occ = defaultdict(list)
        for idx, cl in enumerate(f):
            for l in cl:
                occ[l].append(idx)
        bce_idx = None
        for idx, cl in enumerate(f):
            for l in cl:
                # Check if for all D containing -l, (cl \ {l}) u (D \ {-l}) is tautological
                c_rest = cl - {l}
                blocked = True
                for j in occ[-l]:
                    if j == idx:
                        continue
                    d_rest = f[j] - {-l}
                    if not any(-x in d_rest for x in c_rest):
                        blocked = False
                        break
                if blocked:
                    bce_idx = idx
                    break
            if bce_idx is not None:
                break
        if bce_idx is not None:
            stats["BCE"] += 1
            f.pop(bce_idx)
            changed = True
            continue

        # 6. Bounded Variable Elimination (BVE, delta_m <= 0)
        if enable_bve:
            vars_present = sorted({abs(l) for cl in f for l in cl})
            bve_done = False
            for v in vars_present:
                pos_idx = occ[v]
                neg_idx = occ[-v]
                if not pos_idx or not neg_idx:
                    continue
                if len(pos_idx) * len(neg_idx) > 40:
                    continue
                resolvents = []
                too_many = False
                limit = len(pos_idx) + len(neg_idx)
                for i in pos_idx:
                    ci = f[i] - {v}
                    for j in neg_idx:
                        cj = f[j] - {-v}
                        if any(-x in cj for x in ci):
                            continue
                        res = ci | cj
                        resolvents.append(res)
                        if len(resolvents) > limit:
                            too_many = True
                            break
                    if too_many:
                        break
                if not too_many:
                    drop = set(pos_idx) | set(neg_idx)
                    f = [cl for idx, cl in enumerate(f) if idx not in drop] + resolvents
                    f = list(dict.fromkeys(f))
                    stats["BVE"] += 1
                    bve_done = True
                    break
            if bve_done:
                changed = True
                continue

        if not changed:
            break

    final_vars = len({abs(l) for cl in f for l in cl})
    return {
        "status": "STUCK",
        "init_n": init_vars, "init_m": init_m,
        "final_n": final_vars, "final_m": len(f),
        "stats": dict(stats),
    }


def run_idea_o3():
    print("\n" + "=" * 78)
    print("IDEA O3: KEMPE CHAINS (3-COL) & SCHOOL SIMPLIFICATION RULES (3-SAT)")
    print("=" * 78)

    results = {"kempe_graphs": [], "kempe_random": [], "sat_simplify": []}

    # Part 3A: Kempe chains on graphs
    g_n, g_e = grotzsch_graph()
    gm_e = [e for e in g_e if e != (5, 10)]
    # Also build a minimal 3-colorable graph where deterministic 1-step Kempe fails?
    # Let's test structured graphs + random 3-colorable graphs at threshold d ~ 4.5
    graphs = [
        ("K4 (chi=4, UNSAT)", *k4_graph()),
        ("Petersen (chi=3, SAT)", *petersen_graph()),
        ("Grötzsch M4 (chi=4, UNSAT)", g_n, g_e),
        ("Grötzsch - e (chi=3, SAT)", g_n, gm_e),
        ("Mycielski M5 (chi=5, UNSAT)", *mycielski_m5_graph()),
    ]
    print("\n[3A] Olympiad Kempe Chains + Degree<=2 Peeling on 3-Coloring:")
    print(f"{'Graph':<28} {'V':>3} {'E':>3} {'Core':>4} | {'1st-Swp':>7} {'1st-Cnf':>7} {'Walk':>10}")
    print("-" * 78)
    for name, nv, ed in graphs:
        r = kempe_peel_and_color(nv, ed, allow_multi_walk=True, max_walk_steps=4000, seed=42)
        w_str = f"SOLVED({r['walk_steps']})" if r["solved_walk"] else f"STUCK(c={r['min_conf_walk']})"
        print(
            f"{name:<28} {nv:>3} {len(ed):>3} {r['core_size']:>4} | "
            f"{r['kempe_1step_swaps']:>7} {r['conf_1step']:>7} {w_str:>14}"
        )
        results["kempe_graphs"].append({"name": name, **r})

    # Random planted 3-colorable graphs near threshold (d = 4.0, 4.5, 5.0)
    print("\nRandom planted 3-colorable graphs (n=30, 20 instances each):")
    for avg_deg in (3.5, 4.5, 5.5):
        rng = random.Random(3000 + int(avg_deg * 10))
        s_1step = 0
        s_walk = 0
        core_sum = 0
        trap_example = None
        for idx in range(20):
            nv = 30
            true_c = [rng.randint(0, 2) for _ in range(nv)]
            possible = [(u, v) for u in range(nv) for v in range(u + 1, nv) if true_c[u] != true_c[v]]
            ne = min(len(possible), int(round(nv * avg_deg / 2.0)))
            ed = sorted(rng.sample(possible, ne))
            r = kempe_peel_and_color(nv, ed, allow_multi_walk=True, max_walk_steps=5000, seed=idx + 1)
            core_sum += r["core_size"]
            if r["solved_1step"]:
                s_1step += 1
            if r["solved_walk"]:
                s_walk += 1
            if not r["solved_1step"] and trap_example is None:
                trap_example = {"idx": idx, "n_v": nv, "n_e": ne, "conf_1step": r["conf_1step"], "solved_walk": r["solved_walk"]}
        print(f"  avg_deg={avg_deg:.1f}: avg_core={core_sum/20:.1f}/30, 1-step Kempe={s_1step}/20, multi-Kempe walk={s_walk}/20")
        results["kempe_random"].append({
            "n_v": 30, "avg_deg": avg_deg, "avg_core": round(core_sum / 20, 2),
            "solved_1step": s_1step, "solved_walk": s_walk, "trap_example": trap_example,
        })

    # Find smallest planted 3-colorable Kempe 1-step trap!
    rng_trap = random.Random(999)
    min_kempe_trap = None
    for nv in range(6, 15):
        for ne in range(nv + 4, nv * 3):
            for _ in range(200):
                true_c = [rng_trap.randint(0, 2) for _ in range(nv)]
                possible = [(u, v) for u in range(nv) for v in range(u + 1, nv) if true_c[u] != true_c[v]]
                if ne > len(possible):
                    continue
                ed = sorted(rng_trap.sample(possible, ne))
                r = kempe_peel_and_color(nv, ed, allow_multi_walk=True, max_walk_steps=1000, seed=7)
                if not r["solved_1step"] and r["core_size"] == nv:
                    min_kempe_trap = {"n_v": nv, "n_e": ne, "edges": ed, "true_colors": true_c, **r}
                    break
            if min_kempe_trap:
                break
        if min_kempe_trap:
            break
    if min_kempe_trap:
        print(f"  Smallest 3-colorable 1-step Kempe trap: V={min_kempe_trap['n_v']}, E={min_kempe_trap['n_e']}, "
              f"1-step conf={min_kempe_trap['conf_1step']}, walk solved={min_kempe_trap['solved_walk']} ({min_kempe_trap['walk_steps']} steps)")
    results["min_kempe_trap"] = min_kempe_trap

    # Part 3B: School simplification rules on 3-SAT
    print("\n[3B] School Clause Elimination Rules: Pure (UP+PLE+Sub+SelfSub+BCE) vs +BVE:")
    print(f"{'Instance':<24} {'Init':>8} | {'Pure (no BVE)':>14} | {'+BVE':>14} | {'Rules (+BVE)'}")
    print("-" * 78)

    _, pc3_cl = canonical_pc3_mus()
    dec_n, dec_cl = pc3_mus_with_decoys()
    g_cnf_n, g_cnf_cl = graph_3col_to_cnf(g_n, g_e)
    gm_cnf_n, gm_cnf_cl = graph_3col_to_cnf(g_n, gm_e)
    ts_k33_n, ts_k33_cl = generate_tseitin_mod2(k33_edges(), odd_parity=True)
    ts_pet_n, ts_pet_cl = generate_tseitin_mod2(petersen_graph()[1], odd_parity=True)
    ts_hea_n, ts_hea_cl = generate_tseitin_mod2(heawood_edges(), odd_parity=True)
    php3_n, php3_cl = generate_php(4, 3)
    php4_n, php4_cl = generate_php(5, 4)
    php5_n, php5_cl = generate_php(6, 5)

    rng_s = random.Random(3333)
    sat_cases = [
        ("PC3-MUS (UNSAT)", 10, pc3_cl),
        ("PC3-MUS - 1 (SAT)", 10, pc3_cl[:-1]),
        ("PC3-MUS + 30 decoys", dec_n, dec_cl),
        ("Tseitin K3,3 (UNSAT)", ts_k33_n, ts_k33_cl),
        ("Tseitin Petersen", ts_pet_n, ts_pet_cl),
        ("Tseitin Heawood", ts_hea_n, ts_hea_cl),
        ("Grötzsch M4 (3-COL)", g_cnf_n, g_cnf_cl),
        ("Grötzsch - e (3-COL)", gm_cnf_n, gm_cnf_cl),
        ("PHP_3 (4->3, UNSAT)", php3_n, php3_cl),
        ("PHP_4 (5->4, UNSAT)", php4_n, php4_cl),
        ("PHP_5 (6->5, UNSAT)", php5_n, php5_cl),
        ("Random n=30 a=2.5", 30, generate_random_3sat(30, 75, rng_s)),
        ("Random n=30 a=3.5", 30, generate_random_3sat(30, 105, rng_s)),
        ("Random n=30 a=4.26", 30, generate_random_3sat(30, 128, rng_s)),
        ("Random n=40 a=4.26", 40, generate_random_3sat(40, 170, rng_s)),
    ]
    for name, nv, cl in sat_cases:
        res_pure = school_simplify_cnf(nv, cl, enable_bve=False)
        res_bve = school_simplify_cnf(nv, cl, enable_bve=True)
        init_s = f"({res_bve['init_n']},{res_bve['init_m']})"
        pure_s = res_pure["status"] if res_pure["status"] != "STUCK" else f"({res_pure['final_n']},{res_pure['final_m']})"
        bve_s = res_bve["status"] if res_bve["status"] != "STUCK" else f"({res_bve['final_n']},{res_bve['final_m']})"
        st_str = ", ".join(f"{k}:{v}" for k, v in sorted(res_bve["stats"].items())) or "NONE (0%)"
        print(f"{name:<24} {init_s:>8} | {pure_s:>14} | {bve_s:>14} | {st_str}")
        results["sat_simplify"].append({"name": name, "pure": res_pure, "with_bve": res_bve})

    return results


# ============================================================================
# IDEA O4: SCHOOL DIVISIBILITY, FERMAT'S LITTLE THEOREM & CRT
# ============================================================================

def exact_truth_table_stats(n_vars, clauses, primes):
    """Exact #SAT and naive Fermat sum sum_x (1 - V(x)^(p-1)) mod p for n <= 16."""
    m = len(clauses)
    # Precompile clauses to bitmasks: forbidden cube (mask, val)
    cubes = [clause_to_forbidden_cube(cl) for cl in clauses]
    sat_count = 0
    fermat_counts = {p: 0 for p in primes}
    # Count how many assignments have V(x) == 0 mod p (including V(x)=0!)
    zero_mod_p = {p: 0 for p in primes}

    for x in range(1 << n_vars):
        v_x = 0
        for mask, val in cubes:
            if (x & mask) == val:
                v_x += 1
        if v_x == 0:
            sat_count += 1
        for p in primes:
            if v_x % p == 0:
                zero_mod_p[p] += 1
                # 1 - 0^(p-1) = 1 mod p; for v_x != 0 mod p, 1 - v_x^(p-1) = 0 mod p!
                fermat_counts[p] = (fermat_counts[p] + 1) % p

    return {
        "n": n_vars,
        "m": m,
        "exact_sat": sat_count,
        "exact_mod": {p: sat_count % p for p in primes},
        "fermat_mod": fermat_counts,
        "false_positives_mod_p": {p: zero_mod_p[p] - sat_count for p in primes},
    }


def poly_product_mod_p(n_vars, clauses, p, max_terms=60000):
    """
    Expand P(x) = prod_{c=1}^t (1 - B_c(x)) mod p as a multilinear polynomial
    (using x_i^2 = x_i on {0,1}^n). Track exact number of nonzero monomials!
    """
    # Represent polynomial as dict: mask -> coeff in 1..p-1
    poly = {0: 1}
    trace = []
    exploded_at = None

    for step, cl in enumerate(clauses, start=1):
        # First expand B_c(x) = prod_{(v, pos) in cl} (1 - x_v if pos else x_v) mod p
        b_poly = {0: 1}
        for v, pos in cl:
            bit = 1 << v
            nxt = defaultdict(int)
            if pos:
                # multiply by (1 - x_v)
                for msk, c in b_poly.items():
                    nxt[msk] = (nxt[msk] + c) % p
                    nxt[msk | bit] = (nxt[msk | bit] - c) % p
            else:
                # multiply by x_v
                for msk, c in b_poly.items():
                    nxt[msk | bit] = (nxt[msk | bit] + c) % p
            b_poly = {m: c for m, c in nxt.items() if c != 0}

        # Multiply poly by (1 - B_c(x)) = poly - poly * B_c(x)
        new_poly = defaultdict(int, poly)
        for m1, c1 in poly.items():
            for m2, c2 in b_poly.items():
                m_union = m1 | m2
                new_poly[m_union] = (new_poly[m_union] - c1 * c2) % p
            if len(new_poly) > max_terms:
                exploded_at = step
                break
        if exploded_at is not None:
            trace.append((step, len(new_poly)))
            break

        poly = {m: c for m, c in new_poly.items() if c != 0}
        trace.append((step, len(poly)))

    # If finished, compute sum_{x in {0,1}^n} P(x) mod p using sum_x x^S = 2^(n-|S|)
    sat_mod_p = None
    if exploded_at is None:
        total = 0
        for msk, c in poly.items():
            total = (total + c * pow(2, n_vars - msk.bit_count(), p)) % p
        sat_mod_p = total

    peak_terms = max((cnt for _, cnt in trace), default=1)
    return {
        "p": p,
        "status": "EXPLODED" if exploded_at else "DONE",
        "exploded_at": exploded_at,
        "peak_terms": peak_terms,
        "final_terms": len(poly) if exploded_at is None else max_terms,
        "sat_mod_p": sat_mod_p,
    }


def poly_power_V_mod_p(clauses, p, max_terms=60000):
    """Expand V(x)^(p-1) mod p where V(x) = sum_c B_c(x), tracking monomial count."""
    v_poly = defaultdict(int)
    for cl in clauses:
        b_poly = {0: 1}
        for v, pos in cl:
            bit = 1 << v
            nxt = defaultdict(int)
            if pos:
                for msk, c in b_poly.items():
                    nxt[msk] = (nxt[msk] + c) % p
                    nxt[msk | bit] = (nxt[msk | bit] - c) % p
            else:
                for msk, c in b_poly.items():
                    nxt[msk | bit] = (nxt[msk | bit] + c) % p
            b_poly = {m: c for m, c in nxt.items() if c != 0}
        for msk, c in b_poly.items():
            v_poly[msk] = (v_poly[msk] + c) % p
    v_poly = {m: c for m, c in v_poly.items() if c != 0}

    cur = {0: 1}
    sizes = [len(v_poly)]
    for deg in range(1, p):
        nxt = defaultdict(int)
        exploded = False
        for m1, c1 in cur.items():
            for m2, c2 in v_poly.items():
                mu = m1 | m2
                nxt[mu] = (nxt[mu] + c1 * c2) % p
            if len(nxt) > max_terms:
                exploded = True
                break
        if exploded:
            sizes.append(f">{max_terms}")
            break
        cur = {m: c for m, c in nxt.items() if c != 0}
        sizes.append(len(cur))
    return sizes


def run_idea_o4():
    print("\n" + "=" * 78)
    print("IDEA O4: SCHOOL DIVISIBILITY, FERMAT'S LITTLE THEOREM & CRT")
    print("=" * 78)

    results = {"fermat_and_crt": [], "poly_explosion": [], "fermat_poly_explosion": []}
    primes = [2, 3, 5, 7, 11, 13, 19, 23]

    _, pc3_cl = canonical_pc3_mus()
    ts_k33_u_n, ts_k33_u = generate_tseitin_mod2(k33_edges(), odd_parity=True)
    ts_k33_s_n, ts_k33_s = generate_tseitin_mod2(k33_edges(), odd_parity=False)
    ts_pet_s_n, ts_pet_s = generate_tseitin_mod2(petersen_graph()[1], odd_parity=False)
    php3_n, php3_cl = generate_php(4, 3)
    php3_s_n, php3_s_cl = generate_php(3, 3)

    rng = random.Random(4040)
    r12_sat = None
    r12_unsat = None
    while r12_sat is None or r12_unsat is None:
        cl = generate_random_3sat(12, 51, rng)
        sol, ok = dpll_solve(12, cl)
        if ok and sol is not None and r12_sat is None:
            r12_sat = cl
        elif ok and sol is None and r12_unsat is None:
            r12_unsat = cl

    print("\n[4A] Exact #SAT vs True (#SAT mod p) vs Naive Fermat Sum sum(1 - V(x)^(p-1)) mod p:")
    print(f"{'Instance':<22} {'n':>2} {'m':>2} {'#SAT':>6} | {'True mod (2,3,5,7,11)':<22} | {'Fermat mod (2,3,5,7,11,23)'}")
    print("-" * 78)

    tt_cases = [
        ("PC3-MUS (UNSAT)", 10, pc3_cl),
        ("PC3-MUS - 1 (SAT)", 10, pc3_cl[:-1]),
        ("Tseitin K3,3 UNSAT", ts_k33_u_n, ts_k33_u),
        ("Tseitin K3,3 SAT", ts_k33_s_n, ts_k33_s),
        ("Tseitin Pet SAT", ts_pet_s_n, ts_pet_s),
        ("PHP_3 (4->3 UNSAT)", php3_n, php3_cl),
        ("PHP 3->3 (SAT)", php3_s_n, php3_s_cl),
        ("Rand n=12 SAT", 12, r12_sat),
        ("Rand n=12 UNSAT", 12, r12_unsat),
    ]
    for name, nv, cl in tt_cases:
        st = exact_truth_table_stats(nv, cl, primes)
        tm = tuple(st["exact_mod"][p] for p in (2, 3, 5, 7, 11))
        fm = tuple(st["fermat_mod"][p] for p in (2, 3, 5, 7, 11, 23))
        print(f"{name:<22} {nv:>2} {len(cl):>2} {st['exact_sat']:>6} | {str(tm):<22} | {str(fm)}")
        results["fermat_and_crt"].append({"name": name, **st})

    # Part 4B: Exact polynomial expansion prod (1 - B_c(x)) mod p
    print("\n[4B] Monomial Explosion in prod_{c=1}^m (1 - B_c(x)) mod p (limit = 60,000 terms):")
    print(f"{'Instance':<22} {'n':>2} {'m':>2} {'p':>2} | {'Status':<8} {'PeakTerms':>10} {'Final':>8} {'ExplStep':>8} {'#SAT%p':>6}")
    print("-" * 78)
    r14_cl = generate_random_3sat(14, 60, rng)
    r16_cl = generate_random_3sat(16, 68, rng)
    r18_cl = generate_random_3sat(18, 77, rng)
    r20_cl = generate_random_3sat(20, 85, rng)
    php4_n, php4_cl = generate_php(5, 4)
    poly_cases = [
        ("PC3-MUS", 10, pc3_cl),
        ("PC3-MUS - 1", 10, pc3_cl[:-1]),
        ("Tseitin K3,3 UNSAT", ts_k33_u_n, ts_k33_u),
        ("PHP_3 (4->3 UNSAT)", php3_n, php3_cl),
        ("PHP_4 (5->4 UNSAT)", php4_n, php4_cl),
        ("Rand n=12 UNSAT", 12, r12_unsat),
        ("Rand n=14 a=4.26", 14, r14_cl),
        ("Rand n=16 a=4.26", 16, r16_cl),
        ("Rand n=18 a=4.26", 18, r18_cl),
        ("Rand n=20 a=4.26", 20, r20_cl),
    ]
    for name, nv, cl in poly_cases:
        for p in (2, 3, 5):
            if nv >= 16 and p > 2:
                continue
            r = poly_product_mod_p(nv, cl, p, max_terms=60000)
            exp_s = str(r["exploded_at"]) if r["exploded_at"] else "-"
            mod_s = str(r["sat_mod_p"]) if r["sat_mod_p"] is not None else "-"
            print(f"{name:<22} {nv:>2} {len(cl):>2} {p:>2} | {r['status']:<8} {r['peak_terms']:>10} {r['final_terms']:>8} {exp_s:>8} {mod_s:>6}")
            results["poly_explosion"].append({"name": name, "n": nv, "m": len(cl), **r})

    # Part 4C: Fermat polynomial V(x)^(p-1) explosion
    print("\n[4C] Monomial growth of V(x)^1, V(x)^2, ..., V(x)^(p-1) mod p:")
    for name, cl, p in [("PC3-MUS (n=10, m=19)", pc3_cl, 7), ("Rand 3-SAT (n=16, m=68)", r16_cl, 5)]:
        sizes = poly_power_V_mod_p(cl, p, max_terms=60000)
        print(f"  {name}, p={p}: deg 1..{len(sizes)-1} term counts = {sizes[1:]}")
        results["fermat_poly_explosion"].append({"name": name, "p": p, "sizes": sizes})

    return results


# ============================================================================
# IDEA O5 (ORIGINAL): PROOF-BY-CONTRADICTION DOMINO PROBING
# (Depth-1 Failed Literal Probing + Depth-2 Forbidden-Pairs Method)
# ============================================================================

def domino_propagate(n_vars, clauses_int, forced_lits):
    """
    Pure school 'Domino chain' (Unit Propagation) starting from forced_lits.
    clauses_int: list of lists of signed ints in +/-(1..n_vars).
    Returns (ok, assign_dict) where ok=False means contradiction!
    """
    assign = {}
    q = deque()
    for l in forced_lits:
        v = abs(l)
        val = l > 0
        if v in assign:
            if assign[v] != val:
                return False, assign
        else:
            assign[v] = val
            q.append(l)

    # Fast watched/clause scan (clauses are small & n <= 70, direct adjacency list is blazing fast)
    # To avoid rebuilding adjacency per call, caller passes prebuilt watch/occ if needed.
    # Here we use a lightweight direct loop for general calls.
    while q:
        q.popleft()
        for cl in clauses_int:
            sat = False
            unassigned_lit = 0
            unassigned_cnt = 0
            for l in cl:
                v = abs(l)
                if v in assign:
                    if assign[v] == (l > 0):
                        sat = True
                        break
                else:
                    unassigned_lit = l
                    unassigned_cnt += 1
                    if unassigned_cnt > 1:
                        break
            if sat:
                continue
            if unassigned_cnt == 0:
                return False, assign
            if unassigned_cnt == 1:
                v = abs(unassigned_lit)
                val = unassigned_lit > 0
                if v in assign:
                    if assign[v] != val:
                        return False, assign
                else:
                    assign[v] = val
                    q.append(unassigned_lit)
    return True, assign


class FastDominoEngine:
    """Fast adjacency-indexed Unit Propagation engine for FL1 & FL2."""

    def __init__(self, n_vars, clauses):
        self.n = n_vars
        self.clauses = []
        self.occ = defaultdict(list)  # lit -> list of clause indices
        self.binary_set = set()
        for cl in clauses:
            c_int = tuple(sorted({(v + 1) if pos else -(v + 1) for v, pos in cl}, key=abs))
            if any(-l in c_int for l in c_int):
                continue
            self.add_clause(c_int)

    def add_clause(self, c_int):
        if len(c_int) == 2:
            key = (min(c_int), max(c_int))
            if key in self.binary_set:
                return False
            self.binary_set.add(key)
        idx = len(self.clauses)
        self.clauses.append(c_int)
        for l in c_int:
            self.occ[l].append(idx)
        return True

    def propagate(self, base_assign, extra_lits):
        assign = dict(base_assign)
        q = deque()
        # Check initial empty/unit clauses only if needed
        for l in extra_lits:
            v = abs(l)
            val = l > 0
            if v in assign:
                if assign[v] != val:
                    return False, assign
            else:
                assign[v] = val
                q.append(l)

        # If base_assign is empty and extra_lits is empty, seed with existing unit clauses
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
            # Only clauses containing -lit could have become unit or falsified!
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


def run_fl1(n_vars, clauses):
    """Depth-1 Proof by Contradiction (Failed Literal Probing)."""
    eng = FastDominoEngine(n_vars, clauses)
    ok, forced = eng.propagate({}, [])
    if not ok:
        return {"status": "PROVED_UNSAT", "forced_vars": n_vars, "rounds": 0}

    rounds = 0
    while True:
        rounds += 1
        changed = False
        for v in range(1, n_vars + 1):
            if v in forced:
                continue
            ok_t, _ = eng.propagate(forced, [v])
            ok_f, _ = eng.propagate(forced, [-v])
            if not ok_t and not ok_f:
                return {"status": "PROVED_UNSAT", "forced_vars": len(forced), "rounds": rounds}
            if not ok_t:
                ok, forced = eng.propagate(forced, [-v])
                if not ok:
                    return {"status": "PROVED_UNSAT", "forced_vars": len(forced), "rounds": rounds}
                changed = True
            elif not ok_f:
                ok, forced = eng.propagate(forced, [v])
                if not ok:
                    return {"status": "PROVED_UNSAT", "forced_vars": len(forced), "rounds": rounds}
                changed = True
        if not changed:
            break

    return {"status": "OPEN", "forced_vars": len(forced), "rounds": rounds}


def run_fl2(n_vars, clauses, max_rounds=15):
    """
    Depth-2 Proof by Contradiction ("Method of Forbidden Pairs"):
    Repeatedly:
      1. Run FL1 (single assumptions x_i=1 or x_i=0 -> contradiction).
      2. For every pair of unassigned literals (l1, l2), assume l1=1 AND l2=1;
         if Domino chain hits contradiction, learn the 2-clause (-l1 v -l2)!
    Strictly polynomial: at most O(n^2) binary clauses can ever be learned.
    """
    eng = FastDominoEngine(n_vars, clauses)
    ok, forced = eng.propagate({}, [])
    if not ok:
        return {"status": "PROVED_UNSAT", "forced_vars": n_vars, "learned_pairs": 0, "rounds": 0}

    learned_pairs = 0
    for rnd in range(1, max_rounds + 1):
        # Phase 1: FL1 to fixed point
        fl1_changed = True
        while fl1_changed:
            fl1_changed = False
            for v in range(1, n_vars + 1):
                if v in forced:
                    continue
                ok_t, _ = eng.propagate(forced, [v])
                ok_f, _ = eng.propagate(forced, [-v])
                if not ok_t and not ok_f:
                    return {
                        "status": "PROVED_UNSAT",
                        "forced_vars": len(forced),
                        "learned_pairs": learned_pairs,
                        "rounds": rnd,
                    }
                if not ok_t:
                    ok, forced = eng.propagate(forced, [-v])
                    if not ok:
                        return {
                            "status": "PROVED_UNSAT",
                            "forced_vars": len(forced),
                            "learned_pairs": learned_pairs,
                            "rounds": rnd,
                        }
                    fl1_changed = True
                elif not ok_f:
                    ok, forced = eng.propagate(forced, [v])
                    if not ok:
                        return {
                            "status": "PROVED_UNSAT",
                            "forced_vars": len(forced),
                            "learned_pairs": learned_pairs,
                            "rounds": rnd,
                        }
                    fl1_changed = True

        # Phase 2: Probe pairs (l1, l2)
        free_vars = [v for v in range(1, n_vars + 1) if v not in forced]
        if not free_vars:
            return {
                "status": "ALL_FORCED_SAT",
                "forced_vars": len(forced),
                "learned_pairs": learned_pairs,
                "rounds": rnd,
            }

        new_pairs_this_round = 0
        # Optimization: cache single-literal propagations!
        # Assuming l1 first gives state S(l1); then adding l2 propagates from S(l1)!
        for idx1, v1 in enumerate(free_vars):
            if v1 in forced:
                continue
            for s1 in (1, -1):
                l1 = s1 * v1
                ok1, st1 = eng.propagate(forced, [l1])
                if not ok1:
                    ok, forced = eng.propagate(forced, [-l1])
                    if not ok:
                        return {
                            "status": "PROVED_UNSAT",
                            "forced_vars": len(forced),
                            "learned_pairs": learned_pairs,
                            "rounds": rnd,
                        }
                    new_pairs_this_round += 1
                    continue

                for idx2 in range(idx1 + 1, len(free_vars)):
                    v2 = free_vars[idx2]
                    if v2 in forced:
                        continue
                    for s2 in (1, -1):
                        l2 = s2 * v2
                        # Skip if already known forbidden or implied
                        pair_cl = (min(-l1, -l2), max(-l1, -l2))
                        if pair_cl in eng.binary_set:
                            continue
                        if v2 in st1:
                            if st1[v2] != (l2 > 0):
                                # Already implied -l2 from l1, add explicit binary clause
                                if eng.add_clause(pair_cl):
                                    learned_pairs += 1
                                    new_pairs_this_round += 1
                            continue
                        ok2, _ = eng.propagate(st1, [l2])
                        if not ok2:
                            if eng.add_clause(pair_cl):
                                learned_pairs += 1
                                new_pairs_this_round += 1

        if new_pairs_this_round == 0:
            break

    return {
        "status": "OPEN",
        "forced_vars": len(forced),
        "learned_pairs": learned_pairs,
        "rounds": rnd,
    }


def fl1_backtrack_free_sat_solver(n_vars, clauses):
    """
    Use FL1 as a backtrack-free SAT solver:
    At each step, run FL1 to fix forced variables; if open, pick variable
    whose single-assumption triggers the largest domino cascade (without contradiction).
    """
    eng = FastDominoEngine(n_vars, clauses)
    ok, assign = eng.propagate({}, [])
    if not ok:
        return None
    while len(assign) < n_vars:
        # Run FL1
        changed = True
        while changed:
            changed = False
            for v in range(1, n_vars + 1):
                if v in assign:
                    continue
                ok_t, _ = eng.propagate(assign, [v])
                ok_f, _ = eng.propagate(assign, [-v])
                if not ok_t and not ok_f:
                    return None
                if not ok_t:
                    ok, assign = eng.propagate(assign, [-v])
                    if not ok:
                        return None
                    changed = True
                elif not ok_f:
                    ok, assign = eng.propagate(assign, [v])
                    if not ok:
                        return None
                    changed = True
        if len(assign) == n_vars:
            break
        # Pick unassigned variable maximizing min(cascade_t, cascade_f) — safest lookahead!
        best_choice = None
        best_score = (-1, -1)
        for v in range(1, n_vars + 1):
            if v in assign:
                continue
            ok_t, st_t = eng.propagate(assign, [v])
            ok_f, st_f = eng.propagate(assign, [-v])
            ct = len(st_t) - len(assign)
            cf = len(st_f) - len(assign)
            # Pick branch with larger cascade on the variable with largest product/min
            sc = (min(ct, cf), max(ct, cf))
            if sc > best_score:
                best_score = sc
                best_choice = v if ct >= cf else -v
        ok, assign = eng.propagate(assign, [best_choice])
        if not ok:
            return None
    sol = [1 if assign[i + 1] else 0 for i in range(n_vars)]
    return sol if verify_sat(n_vars, clauses, sol) else None


def run_idea_o5():
    print("\n" + "=" * 78)
    print("IDEA O5 (ORIGINAL): DOMINO PROOF-BY-CONTRADICTION (FL1 & FL2 FORBIDDEN PAIRS)")
    print("=" * 78)

    results = {"bosses": [], "random_unsat": [], "random_sat_bf": []}

    _, pc3_cl = canonical_pc3_mus()
    dec_n, dec_cl = pc3_mus_with_decoys()
    k4_n, k4_cl = graph_3col_to_cnf(*k4_graph())
    g_n, g_e = grotzsch_graph()
    g_cnf_n, g_cnf_cl = graph_3col_to_cnf(g_n, g_e)
    m5_n, m5_e = mycielski_m5_graph()
    m5_cnf_n, m5_cnf_cl = graph_3col_to_cnf(m5_n, m5_e)
    ts_k33_n, ts_k33_cl = generate_tseitin_mod2(k33_edges(), odd_parity=True)
    ts_pet_n, ts_pet_cl = generate_tseitin_mod2(petersen_graph()[1], odd_parity=True)
    ts_hea_n, ts_hea_cl = generate_tseitin_mod2(heawood_edges(), odd_parity=True)
    php3_n, php3_cl = generate_php(4, 3)
    php4_n, php4_cl = generate_php(5, 4)
    php5_n, php5_cl = generate_php(6, 5)

    bosses = [
        ("K4 3-COL (UNSAT)", k4_n, k4_cl),
        ("PC3-MUS (UNSAT)", 10, pc3_cl),
        ("PC3-MUS + 30 decoys", dec_n, dec_cl),
        ("Grötzsch M4 3-COL", g_cnf_n, g_cnf_cl),
        ("Mycielski M5 3-COL", m5_cnf_n, m5_cnf_cl),
        ("Tseitin K3,3 (UNSAT)", ts_k33_n, ts_k33_cl),
        ("Tseitin Petersen (UNSAT)", ts_pet_n, ts_pet_cl),
        ("Tseitin Heawood (UNSAT)", ts_hea_n, ts_hea_cl),
        ("PHP_3 (4->3, UNSAT)", php3_n, php3_cl),
        ("PHP_4 (5->4, UNSAT)", php4_n, php4_cl),
        ("PHP_5 (6->5, UNSAT)", php5_n, php5_cl),
    ]

    print(f"{'Boss Instance':<26} {'n':>3} {'m':>4} | {'FL1':<13} | {'FL2':<13} {'Pairs':>6} {'Rnd':>3} {'Time':>7}")
    print("-" * 78)
    for name, nv, cl in bosses:
        r1 = run_fl1(nv, cl)
        t0 = time.perf_counter()
        r2 = run_fl2(nv, cl, max_rounds=10)
        dt = time.perf_counter() - t0
        print(
            f"{name:<26} {nv:>3} {len(cl):>4} | "
            f"{r1['status']:<13} | "
            f"{r2['status']:<13} {r2['learned_pairs']:>6} {r2['rounds']:>3} {dt:>6.2f}s"
        )
        results["bosses"].append({
            "name": name, "n": nv, "m": len(cl),
            "FL1": r1, "FL2": r2, "time_s": round(dt, 3),
        })

    # Random 3-SAT at phase transition alpha = 4.26: UNSAT proof rate + backtrack-free SAT rate
    print("\nRandom 3-SAT at phase transition alpha = 4.26 (UNSAT proof rate & SAT soundness):")
    print(f"{'n':>3} {'m':>4} | {'UNSAT: FL1':>10} {'UNSAT: FL2':>10} {'AvgPairs':>9} | {'SAT FP':>6} | {'SAT: FL1-BF':>15}")
    print("-" * 78)
    for n in (15, 20, 25, 30, 40, 50, 60, 70):
        m = int(round(4.26 * n))
        rng = random.Random(5000 + n)
        unsat_list = []
        sat_list = []
        attempts = 0
        target_u = 15 if n <= 30 else (10 if n <= 50 else 8)
        target_s = 15 if n <= 30 else (8 if n <= 50 else 5)
        max_att = 400 if n <= 50 else 150
        while (len(unsat_list) < target_u or len(sat_list) < target_s) and attempts < max_att:
            attempts += 1
            cl = generate_random_3sat(n, m, rng)
            sol, ok = dpll_solve(n, cl, max_nodes=120000)
            if not ok:
                continue
            if sol is None and len(unsat_list) < target_u:
                unsat_list.append(cl)
            elif sol is not None and len(sat_list) < target_s:
                sat_list.append(cl)

        u_fl1 = 0
        u_fl2 = 0
        pairs_sum = 0
        for cl in unsat_list:
            if run_fl1(n, cl)["status"] == "PROVED_UNSAT":
                u_fl1 += 1
            r2 = run_fl2(n, cl, max_rounds=8)
            if r2["status"] == "PROVED_UNSAT":
                u_fl2 += 1
            pairs_sum += r2["learned_pairs"]

        s_bf = 0
        s_fp = 0
        for cl in sat_list:
            if run_fl2(n, cl, max_rounds=5)["status"] == "PROVED_UNSAT":
                s_fp += 1
            if fl1_backtrack_free_sat_solver(n, cl) is not None:
                s_bf += 1
        assert s_fp == 0, f"Soundness violation on SAT at n={n}!"

        nu = len(unsat_list)
        ns_cnt = len(sat_list)
        avg_p = pairs_sum / nu if nu else 0.0
        print(
            f"{n:>3} {m:>4} | {u_fl1:>3}/{nu:<3}    {u_fl2:>3}/{nu:<3}    {avg_p:>8.1f} | "
            f"{s_fp:>2}/{ns_cnt:<2}  | {s_bf:>2}/{ns_cnt:<2} ({100.0*s_bf/max(1,ns_cnt):>5.1f}%)"
        )
        results["random_unsat"].append({
            "n": n, "m": m, "trials": nu, "FL1_proved": u_fl1,
            "FL2_proved": u_fl2, "avg_pairs": round(avg_p, 1),
        })
        results["random_sat_bf"].append({
            "n": n, "m": m, "trials": ns_cnt, "FL2_false_positives": s_fp,
            "FL1_bf_solved": s_bf,
        })

    return results


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    t_start = time.perf_counter()
    all_results = {}
    all_results["O1"] = run_idea_o1()
    all_results["O2"] = run_idea_o2()
    all_results["O3"] = run_idea_o3()
    all_results["O4"] = run_idea_o4()
    all_results["O5"] = run_idea_o5()
    total_time = time.perf_counter() - t_start
    all_results["total_time_s"] = round(total_time, 2)

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(all_results, fh, indent=2, ensure_ascii=False)
    print(f"\nAll 5 Olympiad experiments finished cleanly in {total_time:.2f}s.")
    print(f"Saved full numeric data to {out_path}")


if __name__ == "__main__":
    main()
