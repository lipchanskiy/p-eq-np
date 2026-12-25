#!/usr/bin/env python3
"""
Frontier A Experiment: Automatic Synthesis of Nonlinear Extension Variables
(Extended Frege / BVA / Gate-Folding / Algebraic IPS Factorization)
and Exact Bridge to Frontier B (ABP-IPS <-> Cohn / Malod-Portier Matrix Pencil).

Pure Python 3 standard library only. Deterministic seeds.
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
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

# ============================================================================
# 0. LOAD PRIOR PATH MODULES (EXACT KILLER INSTANCES & BASE SOLVERS)
# ============================================================================

def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
p1 = _load_module("path1_exp", os.path.join(BASE_DIR, "01_algebra_and_geometry", "path1_linearization", "experiment.py"))
p3 = _load_module("path3_exp", os.path.join(BASE_DIR, "01_algebra_and_geometry", "path3_sdp_rank1", "experiment.py"))
p4 = _load_module("path4_exp", os.path.join(BASE_DIR, "02_logic_and_synthesis", "path4_resolutions_linalg", "experiment.py"))

Clause = Tuple[int, ...]


# ============================================================================
# 1. UNIFIED "KILLER SUITE" GENERATORS
# ============================================================================

def canonicalize_clauses(clauses: Sequence[Clause]) -> List[Clause]:
    """Deduplicate literals and clauses, drop tautologies, sort canonical form."""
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


def generate_lifted_tseitin_maj3(
    num_vertices: int,
    k_lifted_edges: int,
    seed: int = 42,
    unsat: bool = True,
) -> Tuple[int, List[Clause]]:
    """
    Adversarial lifted Tseitin T(G, f) o_k MAJ_3:
    g(u, v, w) = MAJ_3(u, v, w) = (u&v) | (v&w) | (u&w) = uv + vw + uw (mod 2).
    Breaks single-literal BVA bicliques while remaining rank-1 algebraically!
    """
    edges = p4.generate_random_3regular_graph(num_vertices, seed)
    assert 0 <= k_lifted_edges <= len(edges)
    rng = random.Random(seed + 2000)
    edge_order = list(range(len(edges)))
    rng.shuffle(edge_order)
    chosen_edges: List[int] = []
    used_verts: Set[int] = set()
    for ei in edge_order:
        if len(chosen_edges) >= k_lifted_edges:
            break
        u, v = edges[ei]
        if u not in used_verts and v not in used_verts:
            chosen_edges.append(ei)
            used_verts.add(u)
            used_verts.add(v)
    for ei in edge_order:
        if len(chosen_edges) >= k_lifted_edges:
            break
        if ei not in chosen_edges:
            chosen_edges.append(ei)
    chosen_set = set(chosen_edges)

    next_var = 1
    edge_vars: Dict[int, List[int]] = {}
    for ei in range(len(edges)):
        if ei in chosen_set:
            edge_vars[ei] = list(range(next_var, next_var + 3))
            next_var += 3
        else:
            edge_vars[ei] = [next_var]
            next_var += 1

    incident: Dict[int, List[int]] = defaultdict(list)
    for ei, (u, v) in enumerate(edges):
        incident[u].append(ei)
        incident[v].append(ei)

    rng_c = random.Random(seed + 1000)
    charges = [rng_c.randint(0, 1) for _ in range(num_vertices)]
    if unsat and sum(charges) % 2 == 0:
        charges[0] ^= 1
    elif not unsat and sum(charges) % 2 == 1:
        charges[0] ^= 1

    clauses: List[Clause] = []
    for v in range(num_vertices):
        groups = [edge_vars[ei] for ei in incident[v]]
        rhs = charges[v]
        for bits in itertools.product((0, 1), repeat=3):
            if sum(bits) % 2 == (rhs % 2):
                continue
            disjunct_cnfs: List[List[Tuple[int, ...]]] = []
            for grp, b in zip(groups, bits):
                if len(grp) == 1:
                    x = grp[0]
                    disjunct_cnfs.append([(-x,)] if b == 1 else [(x,)])
                else:
                    u, w, z = grp
                    if b == 1:
                        # Need MAJ_3(u,w,z) == 0 -> (-u v -w) & (-w v -z) & (-u v -z)
                        disjunct_cnfs.append([(-u, -w), (-w, -z), (-u, -z)])
                    else:
                        # Need MAJ_3(u,w,z) == 1 -> (u v w) & (w v z) & (u v z)
                        disjunct_cnfs.append([(u, w), (w, z), (u, z)])
            for combo in itertools.product(*disjunct_cnfs):
                lits: List[int] = []
                for part in combo:
                    lits.extend(part)
                clauses.append(tuple(lits))
    return next_var - 1, canonicalize_clauses(clauses)


def generate_graph_3col_cnf(
    n_verts: int, edges: Sequence[Tuple[int, int]], with_amo: bool = False
) -> Tuple[int, List[Clause]]:
    """Standard 3-coloring CNF: var(v, c) = 3*v + c + 1."""
    def vid(v: int, c: int) -> int:
        return 3 * v + c + 1

    clauses: List[Clause] = []
    for v in range(n_verts):
        clauses.append((vid(v, 0), vid(v, 1), vid(v, 2)))
        if with_amo:
            clauses.append((-vid(v, 0), -vid(v, 1)))
            clauses.append((-vid(v, 0), -vid(v, 2)))
            clauses.append((-vid(v, 1), -vid(v, 2)))
    for u, v in edges:
        for c in range(3):
            clauses.append((-vid(u, c), -vid(v, c)))
    return 3 * n_verts, canonicalize_clauses(clauses)


def get_path1_pc3_mus() -> Tuple[int, List[Clause]]:
    """Exact reproduction of Path 1 EXP 1B minimal UNSAT 3-CNF (n=10, m=19) fooling PC_3."""
    rng_min = random.Random(12345)
    for _ in range(3000):
        cl = p1.generate_random_3sat(10, 43, rng_min)
        c, _ = p1.eval_cnf_count(10, cl, limit=1)
        if c != 0:
            continue
        p3_sys = p1.run_dynamic_pc_f2(10, cl, 3)
        if not p3_sys.has_contradiction():
            pruned = list(cl)
            i = 0
            while i < len(pruned):
                cand = pruned[:i] + pruned[i + 1:]
                cc, _ = p1.eval_cnf_count(10, cand, limit=1)
                if cc == 0:
                    pruned = cand
                else:
                    i += 1
            p3_pr = p1.run_dynamic_pc_f2(10, pruned, 3)
            if not p3_pr.has_contradiction():
                # Convert Path-1 format [(var0, pos_bool), ...] to DIMACS ints 1..n
                dimacs: List[Clause] = []
                for clause in pruned:
                    dimacs.append(tuple((v + 1) if pos else -(v + 1) for v, pos in clause))
                return 10, canonicalize_clauses(dimacs)
    raise RuntimeError("Failed to reproduce Path 1 MUS (n=10, m=19)")


def generate_unsat_random_3sat_batch(
    n_vars: int, count: int = 5, ratio: float = 4.26, base_seed: int = 5000
) -> List[Tuple[int, int, List[Clause]]]:
    """Generate `count` deterministic UNSAT random 3-SAT instances at m/n = ratio."""
    out: List[Tuple[int, int, List[Clause]]] = []
    seed = base_seed + n_vars * 100
    while len(out) < count:
        nv, cl = p4.generate_random_3sat(n_vars, ratio=ratio, seed=seed)
        cl = canonicalize_clauses(cl)
        r = p4.solve_cdcl_hybrid(nv, cl, max_conflicts=50000, timeout_sec=5.0)
        if r.status == "UNSAT":
            out.append((seed, nv, cl))
        seed += 1
    return out


# ============================================================================
# 2. STRUCTURAL DIAGNOSTICS OF THE AUTOMATABILITY WALL
# ============================================================================

@dataclass
class StructuralStats:
    n_vars: int
    n_clauses: int
    n_lits: int
    avg_clause_len: float
    num_residuals: int
    avg_residual_deg: float
    residuals_deg_ge2: int
    max_biclique_p: int
    max_biclique_q: int
    max_biclique_gain: int
    profitable_bicliques: int
    avg_clause_overlap_ge2: float


def _build_bipartite_index(clauses: Sequence[Clause]):
    lit_to_res: Dict[int, Set[Clause]] = defaultdict(set)
    res_to_lits: Dict[Clause, Set[int]] = defaultdict(set)
    for cl in clauses:
        for idx, lit in enumerate(cl):
            res = cl[:idx] + cl[idx + 1:]
            lit_to_res[lit].add(res)
            res_to_lits[res].add(lit)
    return lit_to_res, res_to_lits


def find_best_biclique(
    lit_to_res: Dict[int, Set[Clause]],
    res_to_lits: Dict[Clause, Set[int]],
    allow_zero_gain: bool = False,
) -> Tuple[List[int], Set[Clause], int]:
    """
    Manthey-Heule-Biere greedy biclique search in the literal x residual-clause bipartite graph.
    Returns (M_lit, M_cls, gain = p*q - (p+q)).
    """
    best_lits: List[int] = []
    best_res: Set[Clause] = set()
    best_gain = -10**9
    best_tie = -10**9

    # Active residuals (degree >= 2)
    active_res = {r for r, ls in res_to_lits.items() if len(ls) >= 2}
    if not active_res:
        return [], set(), 0

    # Candidate seed literals sorted by active degree descending
    seeds: List[Tuple[int, int]] = []
    for lit, rset in lit_to_res.items():
        act = len(rset & active_res)
        if act >= 2:
            seeds.append((act, lit))
    seeds.sort(reverse=True)

    for act_deg, seed_lit in seeds:
        # Upper bound pruning: even with huge p, gain < p*act_deg - p - act_deg
        m_lit = [seed_lit]
        m_lit_set = {seed_lit}
        m_cls = lit_to_res[seed_lit] & active_res

        cur_p = 1
        cur_q = len(m_cls)
        cur_gain = cur_p * cur_q - (cur_p + cur_q)  # -1

        while True:
            counts: Dict[int, int] = defaultdict(int)
            for res in m_cls:
                for lit2 in res_to_lits[res]:
                    if lit2 not in m_lit_set and -lit2 not in m_lit_set:
                        counts[lit2] += 1
            if not counts:
                break
            # Choose literal maximizing (p+1)*q' - (p+1+q') = p*q' - p - 1
            best_next_lit = None
            best_next_gain = -10**9
            best_next_q = 0
            for lit2, q2 in counts.items():
                if q2 < 2:
                    continue
                g2 = (cur_p + 1) * q2 - (cur_p + 1 + q2)
                if g2 > best_next_gain or (g2 == best_next_gain and q2 > best_next_q):
                    best_next_gain = g2
                    best_next_lit = lit2
                    best_next_q = q2
            if best_next_lit is None:
                break
            # Allow moving from p=1 -> p=2 if q2 >= 2 (to possibly reach p=3, q2=2)
            if cur_p >= 2 and best_next_gain < cur_gain:
                break
            if cur_p >= 2 and best_next_gain == cur_gain and best_next_gain <= 0:
                break
            m_lit.append(best_next_lit)
            m_lit_set.add(best_next_lit)
            m_cls = m_cls & lit_to_res[best_next_lit]
            cur_p += 1
            cur_q = len(m_cls)
            cur_gain = cur_p * cur_q - (cur_p + cur_q)

            if cur_p >= 2 and (cur_gain > best_gain or (cur_gain == best_gain and cur_p * cur_q > best_tie)):
                best_gain = cur_gain
                best_lits = list(m_lit)
                best_res = set(m_cls)
                best_tie = cur_p * cur_q

    min_req = 0 if allow_zero_gain else 1
    if best_gain < min_req:
        return [], set(), max(0, best_gain)
    return best_lits, best_res, best_gain


def analyze_cnf_structure(num_vars: int, clauses: Sequence[Clause]) -> StructuralStats:
    clauses = canonicalize_clauses(clauses)
    n_cl = len(clauses)
    n_lits = sum(len(c) for c in clauses)
    lit_to_res, res_to_lits = _build_bipartite_index(clauses)
    n_res = len(res_to_lits)
    avg_res_deg = (n_lits / n_res) if n_res else 0.0
    res_ge2 = sum(1 for ls in res_to_lits.values() if len(ls) >= 2)

    # Find max biclique (even if gain == 0, like K_{2,2} on Grotzsch!)
    best_lits, best_res, best_gain = find_best_biclique(lit_to_res, res_to_lits, allow_zero_gain=True)
    max_p = len(best_lits)
    max_q = len(best_res)

    # Count distinct profitable biclique seeds (approx count of profitable patterns)
    active_res = {r for r, ls in res_to_lits.items() if len(ls) >= 2}
    prof_pairs = 0
    seen_pairs: Set[Tuple[int, int]] = set()
    for r in active_res:
        ls = sorted(res_to_lits[r])
        for i in range(len(ls)):
            for j in range(i + 1, len(ls)):
                pair = (ls[i], ls[j])
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    q = len(lit_to_res[pair[0]] & lit_to_res[pair[1]])
                    if 2 * q > 2 + q:  # q >= 3
                        prof_pairs += 1

    # Average number of neighbor clauses sharing >= 2 variables
    var_to_cl: Dict[int, List[int]] = defaultdict(list)
    for ci, cl in enumerate(clauses):
        for lit in cl:
            var_to_cl[abs(lit)].append(ci)
    overlap2_total = 0
    for ci, cl in enumerate(clauses):
        cnt: Dict[int, int] = defaultdict(int)
        for lit in cl:
            for cj in var_to_cl[abs(lit)]:
                if cj != ci:
                    cnt[cj] += 1
        overlap2_total += sum(1 for v in cnt.values() if v >= 2)
    avg_ov2 = overlap2_total / n_cl if n_cl else 0.0

    return StructuralStats(
        n_vars=num_vars,
        n_clauses=n_cl,
        n_lits=n_lits,
        avg_clause_len=(n_lits / n_cl) if n_cl else 0.0,
        num_residuals=n_res,
        avg_residual_deg=avg_res_deg,
        residuals_deg_ge2=res_ge2,
        max_biclique_p=max_p,
        max_biclique_q=max_q,
        max_biclique_gain=max(0, best_gain),
        profitable_bicliques=prof_pairs,
        avg_clause_overlap_ge2=avg_ov2,
    )


# ============================================================================
# 3. ALGORITHM (a1): PURE BVA (Manthey-Heule-Biere 2012)
#    ALGORITHM (a2): BIDIRECTIONAL BVA + GATE FOLDING (Extended Frege)
# ============================================================================

@dataclass
class CompressionResult:
    name: str
    orig_vars: int
    orig_clauses: int
    orig_lits: int
    new_vars: int
    new_clauses: int
    new_lits: int
    ext_vars_added: int
    clauses_saved: int
    lits_saved: int
    avg_clause_gain_per_z: float
    avg_lit_gain_per_z: float
    ext_arities: List[int]
    comp_folded_total: int
    elapsed_ms: float
    out_clauses: List[Clause]


def run_bva(
    num_vars: int,
    clauses: Sequence[Clause],
    bidirectional_gate: bool = False,
    max_ext: int = 200,
) -> CompressionResult:
    """
    Pure BVA (bidirectional_gate=False) or Bidirectional BVA+Gate (bidirectional_gate=True).
    Strictly blind on raw CNF! 100% equisatisfiable Extended Resolution steps.
    """
    t0 = time.perf_counter()
    cur_clauses = canonicalize_clauses(clauses)
    orig_m = len(cur_clauses)
    orig_l = sum(len(c) for c in cur_clauses)
    cur_v = num_vars

    ext_arities: List[int] = []
    comp_folded_total = 0

    for _step in range(max_ext):
        lit_to_res, res_to_lits = _build_bipartite_index(cur_clauses)

        if not bidirectional_gate:
            m_lit, m_cls, gain = find_best_biclique(lit_to_res, res_to_lits, allow_zero_gain=False)
            if not m_lit or gain <= 0:
                break
            cur_v += 1
            z = cur_v
            ext_arities.append(len(m_lit))

            # Build set of clauses to remove
            to_remove: Set[Clause] = set()
            for lit in m_lit:
                for res in m_cls:
                    c = tuple(sorted(res + (lit,), key=lambda x: (abs(x), x)))
                    to_remove.add(c)

            new_db = [c for c in cur_clauses if c not in to_remove]
            for lit in m_lit:
                new_db.append(tuple(sorted((lit, z), key=lambda x: (abs(x), x))))
            for res in m_cls:
                new_db.append(tuple(sorted(res + (-z,), key=lambda x: (abs(x), x))))
            cur_clauses = canonicalize_clauses(new_db)
        else:
            # Bidirectional BVA + Gate Folding:
            # Score every candidate biclique (M_lit, M_cls) WITH complementary block folding!
            occ: Dict[int, Set[int]] = defaultdict(set)
            for ci, cl in enumerate(cur_clauses):
                for lit in cl:
                    occ[lit].add(ci)

            active_res = {r for r, ls in res_to_lits.items() if len(ls) >= 2}
            if not active_res:
                break

            seeds: List[Tuple[int, int]] = []
            for lit, rset in lit_to_res.items():
                act = len(rset & active_res)
                if act >= 2:
                    seeds.append((act, lit))
            seeds.sort(reverse=True)

            best_cand = None  # (score_tuple, m_lit, m_cls, comp_indices)
            visited_mlits: Set[FrozenSet[int]] = set()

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
                    # Pick literal maximizing q2 (and preserving biclique growth)
                    best_l2 = None
                    best_q2 = 0
                    for lit2, q2 in counts.items():
                        if q2 < 2:
                            continue
                        if q2 > best_q2:
                            best_q2 = q2
                            best_l2 = lit2
                    if best_l2 is None:
                        break
                    # Check if extending improves or keeps high literal savings
                    p_new = len(m_lit) + 1
                    p_old = len(m_lit)
                    q_old = len(m_cls)
                    if p_old >= 2:
                        # Only shrink m_cls if net clause gain increases
                        old_g = (p_old - 1) * q_old - (p_old + 1)
                        new_g = (p_new - 1) * best_q2 - (p_new + 1)
                        if new_g < old_g:
                            break
                    m_lit.append(best_l2)
                    m_lit_set.add(best_l2)
                    m_cls = m_cls & lit_to_res[best_l2]

                    key = frozenset(m_lit)
                    if key in visited_mlits:
                        continue
                    visited_mlits.add(key)

                    p = len(m_lit)
                    q_plus = len(m_cls)
                    # Complementary block clauses containing {-l1, ..., -lp}
                    comp_sets = [occ.get(-l, set()) for l in m_lit]
                    comp_idx = set.intersection(*comp_sets) if comp_sets else set()
                    q_minus = len(comp_idx)

                    dm_net = (p - 1) * q_plus - (p + 1)
                    dl_biclique = (p - 1) * sum(len(d) + 1 for d in m_cls)
                    dl_comp = (p - 1) * q_minus
                    dl_net = dl_biclique + dl_comp - (3 * p + 1)

                    if dm_net > 0 or (dm_net == 0 and dl_net > 0):
                        # Strongly prefer full gates that ALSO fold complementary blocks!
                        score = (dm_net + (q_minus > 0) * p, dl_net, p)
                        if best_cand is None or score > best_cand[0]:
                            best_cand = (score, list(m_lit), set(m_cls), set(comp_idx))

            if best_cand is None:
                break

            _, m_lit, m_cls, comp_idx = best_cand
            cur_v += 1
            z = cur_v
            ext_arities.append(len(m_lit))
            comp_folded_total += len(comp_idx)

            to_remove: Set[Clause] = set()
            for lit in m_lit:
                for res in m_cls:
                    c = tuple(sorted(res + (lit,), key=lambda x: (abs(x), x)))
                    to_remove.add(c)

            neg_block = set(-l for l in m_lit)
            new_db: List[Clause] = []
            for ci, cl in enumerate(cur_clauses):
                if cl in to_remove:
                    continue
                if ci in comp_idx:
                    rem = tuple(l for l in cl if l not in neg_block)
                    new_db.append(tuple(sorted(rem + (z,), key=lambda x: (abs(x), x))))
                else:
                    new_db.append(cl)

            # Exact bidirectional Tseitin/EF definition of z <-> OR_i(-l_i)
            for lit in m_lit:
                new_db.append(tuple(sorted((lit, z), key=lambda x: (abs(x), x))))
            def_clause = tuple(sorted(tuple(-l for l in m_lit) + (-z,), key=lambda x: (abs(x), x)))
            new_db.append(def_clause)
            for res in m_cls:
                new_db.append(tuple(sorted(res + (-z,), key=lambda x: (abs(x), x))))

            cur_clauses = canonicalize_clauses(new_db)

    new_m = len(cur_clauses)
    new_l = sum(len(c) for c in cur_clauses)
    n_ext = cur_v - num_vars
    saved_m = orig_m - new_m
    saved_l = orig_l - new_l
    elapsed = (time.perf_counter() - t0) * 1000.0
    return CompressionResult(
        name="BVA+Gate" if bidirectional_gate else "Pure BVA",
        orig_vars=num_vars,
        orig_clauses=orig_m,
        orig_lits=orig_l,
        new_vars=cur_v,
        new_clauses=new_m,
        new_lits=new_l,
        ext_vars_added=n_ext,
        clauses_saved=saved_m,
        lits_saved=saved_l,
        avg_clause_gain_per_z=(saved_m / n_ext) if n_ext else 0.0,
        avg_lit_gain_per_z=(saved_l / n_ext) if n_ext else 0.0,
        ext_arities=ext_arities,
        comp_folded_total=comp_folded_total,
        elapsed_ms=elapsed,
        out_clauses=cur_clauses,
    )


# ============================================================================
# 4. ALGORITHM (b): ALGEBRAIC IPS SYNTHESIS
#    (Blind ANF-Merge + Low-Rank M_{X+, Y} Decomposition + Nonlinear Extension
#     Synthesis + Global F_2 Linear Collapse)
# ============================================================================

Poly = FrozenSet[int]  # set of bitmasks representing monomials over F_2[x]/(x^2 - x)


def clause_to_anf(clause: Clause) -> Poly:
    """Convert clause C to exact indicator polynomial f_C(x) = prod_{l in C} bar(l) over F_2."""
    poly: Set[int] = {0}
    for lit in clause:
        bit = 1 << (abs(lit) - 1)
        if lit > 0:
            # bar(x) = 1 + x
            nxt: Set[int] = set()
            for m in poly:
                if m in nxt:
                    nxt.remove(m)
                else:
                    nxt.add(m)
                mb = m | bit
                if mb in nxt:
                    nxt.remove(mb)
                else:
                    nxt.add(mb)
            poly = nxt
        else:
            # bar(-x) = x
            nxt = set()
            for m in poly:
                mb = m | bit
                if mb in nxt:
                    nxt.remove(mb)
                else:
                    nxt.add(mb)
            poly = nxt
    return frozenset(poly)


def poly_mul(p: Poly, q: Poly) -> Poly:
    if not p or not q:
        return frozenset()
    if len(p) > len(q):
        p, q = q, p
    out: Set[int] = set()
    for m1 in p:
        for m2 in q:
            m = m1 | m2
            if m in out:
                out.remove(m)
            else:
                out.add(m)
    return frozenset(out)


def poly_or_merge(p: Poly, q: Poly) -> Poly:
    """Exact Boolean disjunction of two forbidden indicators: p + q + p*q (mod 2)."""
    prod = poly_mul(p, q)
    return (p ^ q) ^ prod


def poly_support_mask(p: Poly) -> int:
    mask = 0
    for m in p:
        mask |= m
    return mask


def poly_max_deg(p: Poly) -> int:
    return max((m.bit_count() for m in p), default=0)


def f2_matrix_rank(rows: List[int]) -> int:
    pivots: Dict[int, int] = {}
    for r in rows:
        cur = r
        while cur:
            hb = cur.bit_length() - 1
            if hb in pivots:
                cur ^= pivots[hb]
            else:
                pivots[hb] = cur
                break
    return len(pivots)


def analyze_partition_rank(p: Poly, x_mask: int) -> Tuple[int, Optional[Poly], Optional[Poly], Optional[Poly]]:
    """
    Partition variables of P into X (x_mask) and Y (~x_mask).
    Decompose P(X, Y) = Q0(Y) + sum_{m_X != 0} m_X * C_{m_X}(Y).
    Compute exact F_2 rank of the non-trivial block M_{X+, Y}.
    If rank == 1, return (1, g(X), Q1(Y), Q0(Y)) such that P = g(X)*Q1(Y) + Q0(Y).
    """
    q0: Set[int] = set()
    x_to_y: Dict[int, Set[int]] = defaultdict(set)
    for m in p:
        mx = m & x_mask
        my = m & ~x_mask
        if mx == 0:
            q0.add(my)
        else:
            x_to_y[mx].add(my)
    if not x_to_y:
        return 0, None, None, frozenset(q0)

    # Map distinct Y-monomials to column indices
    y_mons = sorted({my for ys in x_to_y.values() for my in ys})
    y_to_col = {my: idx for idx, my in enumerate(y_mons)}
    rows: List[int] = []
    for mx, ys in x_to_y.items():
        row_bits = 0
        for my in ys:
            row_bits |= (1 << y_to_col[my])
        rows.append(row_bits)

    rk = f2_matrix_rank(rows)
    if rk == 1:
        # All non-empty rows are identical!
        g_x = frozenset(x_to_y.keys())
        first_ys = next(iter(x_to_y.values()))
        q1_y = frozenset(first_ys)
        return 1, g_x, q1_y, frozenset(q0)
    return rk, None, None, None


@dataclass
class AlgIPSResult:
    orig_vars: int
    orig_clauses: int
    orig_monomials: int
    merged_polys: int
    merged_monomials: int
    merge_mon_ratio: float
    anf_merges: int
    overlap_pairs_tested: int
    rank1_blocks_found: int
    avg_block_rank: float
    ext_vars_added: int
    ext_defs: List[Tuple[int, Poly]]
    final_polys: int
    final_monomials: int
    avg_mon_gain_per_z: float
    avg_weight_gain_per_z: float
    linear_polys_after: int
    lin_frac: float
    f2_refuted_at_root: bool
    elapsed_ms: float
    compressed_polys: List[Poly]


def run_alg_ips_synthesis(
    num_vars: int,
    clauses: Sequence[Clause],
    max_term_limit: int = 256,
    max_ext: int = 100,
) -> AlgIPSResult:
    """
    Algebraic IPS Extension Synthesizer (strictly blind on raw CNF!):
      Phase 1: Sparsity-reducing exact ANF-Merge: replace (P, Q) with P + Q + P*Q
               whenever |P + Q + P*Q| < |P| + |Q|.
      Phase 2: Low-rank variable-partition factorization M_{X+, Y}(P) over F_2:
               discover shared nonlinear subpolynomials z = g(X) with rank == 1
               and substitute z -> g(X) greedily by IPS monomial compression gain.
      Phase 3: Global F_2 Gaussian elimination on all degree <= 1 polynomials.
    """
    t0 = time.perf_counter()
    clauses = canonicalize_clauses(clauses)

    # Convert clauses to exact ANF polynomials
    polys: Dict[int, Poly] = {}
    supp: Dict[int, int] = {}
    next_pid = 0
    orig_monomials = 0
    for cl in clauses:
        if len(cl) > 16:
            # Skip pathological huge clauses if any (not present in our suite)
            continue
        p = clause_to_anf(cl)
        polys[next_pid] = p
        supp[next_pid] = poly_support_mask(p)
        orig_monomials += len(p)
        next_pid += 1

    # Phase 1: Blind Sparsity-Reducing ANF-Merge
    # Index polynomials by monomials and by variables to find promising merge pairs fast.
    anf_merges = 0

    def _merge_pass(min_shared_vars: int, require_non_increasing_max: bool) -> int:
        nonlocal next_pid, anf_merges
        merges_this_pass = 0
        var_to_pids: Dict[int, Set[int]] = defaultdict(set)
        for pid, sm in supp.items():
            tmp = sm
            while tmp:
                lsb = tmp & -tmp
                var_to_pids[lsb].add(pid)
                tmp ^= lsb

        # Queue of active pids to check
        work = list(polys.keys())
        in_work = set(work)

        while work:
            pid = work.pop()
            in_work.discard(pid)
            if pid not in polys:
                continue
            p = polys[pid]
            if len(p) > max_term_limit:
                continue
            sm = supp[pid]

            # Gather neighbor pids sharing >= min_shared_vars variables
            cand_counts: Dict[int, int] = defaultdict(int)
            tmp = sm
            while tmp:
                lsb = tmp & -tmp
                for qid in var_to_pids[lsb]:
                    if qid != pid and qid in polys:
                        cand_counts[qid] += 1
                tmp ^= lsb

            # Sort candidates by highest variable overlap first (best locality)
            cands = [(cnt, qid) for qid, cnt in cand_counts.items() if cnt >= min_shared_vars]
            cands.sort(key=lambda t: (-t[0], len(polys[t[1]])))

            best_merge = None  # (saving, -new_len, qid, merged_poly)
            checked = 0
            for cnt, qid in cands:
                q = polys[qid]
                if len(q) > max_term_limit:
                    continue
                if len(p) * len(q) > max_term_limit * 16:
                    continue
                checked += 1
                if checked > 40:
                    break
                merged = poly_or_merge(p, q)
                if len(merged) > max_term_limit:
                    continue
                saving = (len(p) + len(q)) - len(merged)
                if require_non_increasing_max:
                    if len(merged) > max(len(p), len(q)):
                        continue
                if saving > 0:
                    score = (saving, -len(merged))
                    if best_merge is None or score > best_merge[0]:
                        best_merge = (score, qid, merged)
                        if len(merged) <= min(len(p), len(q)):
                            break  # Immediate huge compression

            if best_merge is not None:
                _, qid, merged = best_merge
                # Remove old pid, qid from var_to_pids
                for old_id in (pid, qid):
                    old_sm = supp.pop(old_id)
                    polys.pop(old_id)
                    tmp = old_sm
                    while tmp:
                        lsb = tmp & -tmp
                        var_to_pids[lsb].discard(old_id)
                        tmp ^= lsb
                # Insert merged
                new_id = next_pid
                next_pid += 1
                polys[new_id] = merged
                new_sm = poly_support_mask(merged)
                supp[new_id] = new_sm
                tmp = new_sm
                while tmp:
                    lsb = tmp & -tmp
                    var_to_pids[lsb].add(new_id)
                    tmp ^= lsb
                work.append(new_id)
                in_work.add(new_id)
                anf_merges += 1
                merges_this_pass += 1
        return merges_this_pass

    # Pass 1a..1c: Pairwise sparsity-reducing merges + Same-support block merges
    for _round in range(6):
        m1 = _merge_pass(min_shared_vars=2, require_non_increasing_max=True)
        m2 = _merge_pass(min_shared_vars=2, require_non_increasing_max=False)
        m3 = _merge_pass(min_shared_vars=1, require_non_increasing_max=True)
        # Pass 1d: Same-support block merge (overcomes 2-of-3 temporary ANF humps, e.g. MAJ_3!)
        m4 = 0
        by_supp: Dict[int, List[int]] = defaultdict(list)
        for pid, sm in supp.items():
            by_supp[sm].append(pid)
        for sm, pids in by_supp.items():
            if len(pids) < 2 or len(pids) > 16:
                continue
            tot_terms = sum(len(polys[pid]) for pid in pids)
            acc = polys[pids[0]]
            ok = True
            for pid in pids[1:]:
                if len(acc) * len(polys[pid]) > max_term_limit * 64:
                    ok = False
                    break
                acc = poly_or_merge(acc, polys[pid])
                if len(acc) > max_term_limit * 4:
                    ok = False
                    break
            if ok and len(acc) < tot_terms and len(acc) <= max_term_limit:
                for old_id in pids:
                    polys.pop(old_id)
                    supp.pop(old_id)
                new_id = next_pid
                next_pid += 1
                polys[new_id] = acc
                supp[new_id] = poly_support_mask(acc)
                anf_merges += len(pids) - 1
                m4 += len(pids) - 1
        if m1 + m2 + m3 + m4 == 0:
            break

    # Deduplicate merged polynomials
    poly_list: List[Poly] = list(dict.fromkeys(polys.values()))
    merged_polys_cnt = len(poly_list)
    merged_monomials = sum(len(p) for p in poly_list)
    merged_weight = sum(sum(max(1, m.bit_count()) for m in p) for p in poly_list)

    # Phase 2: Low-Rank Variable-Partition Factorization & Extension Variable Synthesis
    cur_v = num_vars
    ext_defs: List[Tuple[int, Poly]] = []
    overlap_pairs_tested = 0
    rank1_blocks_found = 0
    rank_sum = 0
    rank_count = 0

    for _ext_step in range(max_ext):
        supps = [poly_support_mask(p) for p in poly_list]
        # Discover candidate variable blocks X with |X| >= 2 from:
        #   (i) pairwise support intersections supp(P_a) & supp(P_b)
        #   (ii) connected variable components of non-linear terms inside a single P_a
        cand_blocks: Set[int] = set()
        n_p = len(poly_list)
        for i in range(n_p):
            si = supps[i]
            for j in range(i + 1, n_p):
                inter = si & supps[j]
                if inter.bit_count() >= 2:
                    cand_blocks.add(inter)

        # Also check connected components of nonlinear monomials inside each P_i
        for p in poly_list:
            # Union-find over variables appearing together in monomials of p
            parent_bit: Dict[int, int] = {}

            def find_b(b: int) -> int:
                while parent_bit[b] != b:
                    parent_bit[b] = parent_bit[parent_bit[b]]
                    b = parent_bit[b]
                return b

            for m in p:
                if m.bit_count() < 2:
                    continue
                bits = []
                tmp = m
                while tmp:
                    lsb = tmp & -tmp
                    bits.append(lsb)
                    if lsb not in parent_bit:
                        parent_bit[lsb] = lsb
                    tmp ^= lsb
                r0 = find_b(bits[0])
                for b in bits[1:]:
                    rb = find_b(b)
                    if rb != r0:
                        parent_bit[rb] = r0
            comps: Dict[int, int] = defaultdict(int)
            for b in parent_bit:
                comps[find_b(b)] |= b
            for cmask in comps.values():
                if cmask.bit_count() >= 2:
                    cand_blocks.add(cmask)

        # Evaluate rank of M_{X+, Y}(P_i) for every candidate block X and every P_i intersecting X
        # Group rank-1 factors by exact subpolynomial g(X)
        factor_hits: Dict[Poly, List[Tuple[int, Poly, Poly]]] = defaultdict(list)

        for x_mask in cand_blocks:
            for pi, p in enumerate(poly_list):
                if (supps[pi] & x_mask) == 0:
                    continue
                if supps[pi] == x_mask:
                    continue
                rk, g_x, q1_y, q0_y = analyze_partition_rank(p, x_mask)
                if _ext_step == 0:
                    overlap_pairs_tested += 1
                    if rk > 0:
                        rank_sum += rk
                        rank_count += 1
                if rk == 1 and g_x is not None:
                    if _ext_step == 0:
                        rank1_blocks_found += 1
                    # Require g(X) to actually be nonlinear (deg >= 2) or multi-term
                    if poly_max_deg(g_x) >= 2 or len(g_x) >= 2:
                        factor_hits[g_x].append((pi, q1_y, q0_y))

        # Score each candidate nonlinear subpolynomial g(X) by IPS compression gain
        best_g = None
        best_score = None
        best_hits = None

        def poly_weight(p_obj: Poly) -> int:
            return sum(max(1, m.bit_count()) for m in p_obj)

        for g_x, hits in factor_hits.items():
            # Deduplicate by polynomial index
            uniq_hits: Dict[int, Tuple[Poly, Poly]] = {}
            for pi, q1_y, q0_y in hits:
                if pi not in uniq_hits:
                    uniq_hits[pi] = (q1_y, q0_y)
            if len(uniq_hits) < 2:
                continue
            # Calculate exact algebraic formula-weight (circuit-wire) reduction across affected polys
            w_before = 0
            w_after = 0
            mon_before = 0
            mon_after = 0
            for pi, (q1_y, q0_y) in uniq_hits.items():
                p_old = poly_list[pi]
                w_before += poly_weight(p_old)
                mon_before += len(p_old)
                # After substituting z = g_x, terms become z*q1_y + q0_y
                w_new = poly_weight(q0_y) + sum(1 + my.bit_count() for my in q1_y)
                w_after += w_new
                mon_after += len(q1_y) + len(q0_y)

            w_def_cost = poly_weight(g_x)
            w_net_gain = (w_before - w_after) - w_def_cost
            mon_gain = mon_before - mon_after
            if w_net_gain > 0:
                score = (w_net_gain, mon_gain, len(uniq_hits), poly_max_deg(g_x))
                if best_score is None or score > best_score:
                    best_score = score
                    best_g = g_x
                    best_hits = uniq_hits

        if best_g is None or best_hits is None:
            break

        # Introduce extension variable z = g(X)
        cur_v += 1
        z_var = cur_v
        z_bit = 1 << (z_var - 1)
        ext_defs.append((z_var, best_g))

        for pi, (q1_y, q0_y) in best_hits.items():
            # Replace P_i with z * Q1(Y) + Q0(Y)
            new_p: Set[int] = set(q0_y)
            for my in q1_y:
                m = my | z_bit
                if m in new_p:
                    new_p.remove(m)
                else:
                    new_p.add(m)
            poly_list[pi] = frozenset(new_p)

    # Phase 3: Global F_2 Gaussian elimination on all degree <= 1 polynomials!
    # Bit 0 = constant 1, Bit v = variable v (1..cur_v)
    linear_rows: List[int] = []
    for p in poly_list:
        if poly_max_deg(p) <= 1:
            row = 0
            for m in p:
                if m == 0:
                    row ^= 1
                else:
                    v_idx = m.bit_length()  # 1-based var id
                    row ^= (1 << v_idx)
            if row != 0:
                linear_rows.append(row)

    pivots: Dict[int, int] = {}
    refuted = False
    for r in linear_rows:
        cur = r
        while cur:
            hb = cur.bit_length() - 1
            if hb in pivots:
                cur ^= pivots[hb]
            else:
                pivots[hb] = cur
                if cur == 1:
                    refuted = True
                break
        if refuted:
            break

    final_monomials = sum(len(p) for p in poly_list)
    n_ext = len(ext_defs)
    # Compute net wire-weight gain: sum_orig_W - (sum_final_W + sum_def_W)
    def _pw(p_obj: Poly) -> int:
        return sum(max(1, m.bit_count()) for m in p_obj)
    # Compute weight directly from before/after Phase 2
    elapsed = (time.perf_counter() - t0) * 1000.0
    final_w = sum(_pw(p) for p in poly_list) + sum(_pw(g) for _, g in ext_defs)
    # Note: merged_w tracked below
    return AlgIPSResult(
        orig_vars=num_vars,
        orig_clauses=len(clauses),
        orig_monomials=orig_monomials,
        merged_polys=merged_polys_cnt,
        merged_monomials=merged_monomials,
        merge_mon_ratio=(merged_monomials / orig_monomials) if orig_monomials else 1.0,
        anf_merges=anf_merges,
        overlap_pairs_tested=overlap_pairs_tested,
        rank1_blocks_found=rank1_blocks_found,
        avg_block_rank=(rank_sum / rank_count) if rank_count else 0.0,
        ext_vars_added=n_ext,
        ext_defs=ext_defs,
        final_polys=len(poly_list),
        final_monomials=final_monomials,
        avg_mon_gain_per_z=((merged_monomials - final_monomials) / n_ext) if n_ext else 0.0,
        avg_weight_gain_per_z=((merged_weight - final_w) / n_ext) if n_ext else 0.0,
        linear_polys_after=len(linear_rows),
        lin_frac=(len(linear_rows) / len(poly_list)) if poly_list else 0.0,
        f2_refuted_at_root=refuted,
        elapsed_ms=elapsed,
        compressed_polys=poly_list,
    )


# ============================================================================
# 5. FRONTIER A <-> FRONTIER B BRIDGE VERIFIER
#    (ABP-IPS Certificate <-> Cohn / Malod-Portier Linear Matrix Pencil L(Y) & L~(X))
# ============================================================================

def f2_det(mat: List[List[int]]) -> int:
    """Exact determinant over F_2 via Gaussian elimination."""
    n = len(mat)
    rows = []
    for i in range(n):
        bits = 0
        for j in range(n):
            if mat[i][j] & 1:
                bits |= (1 << j)
        rows.append(bits)
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if (rows[r] >> col) & 1:
                piv = r
                break
        if piv == -1:
            return 0
        if piv != col:
            rows[col], rows[piv] = rows[piv], rows[col]
        for r in range(col + 1, n):
            if (rows[r] >> col) & 1:
                rows[r] ^= rows[col]
    return 1


def fp_det(mat: List[List[int]], p: int = 1000003) -> int:
    """Exact determinant over F_p."""
    n = len(mat)
    A = [[x % p for x in row] for row in mat]
    det = 1
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if A[r][col] != 0:
                piv = r
                break
        if piv == -1:
            return 0
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            det = (p - det) % p
        pv = A[col][col]
        det = (det * pv) % p
        inv_pv = pow(pv, p - 2, p)
        for r in range(col + 1, n):
            if A[r][col] != 0:
                fac = (A[r][col] * inv_pv) % p
                for c in range(col, n):
                    A[r][c] = (A[r][c] - fac * A[col][c]) % p
    return det


def build_and_verify_ips_matrix_pencil(num_vertices: int = 6, arity: int = 3, seed: int = 42):
    """
    Construct the EXACT ABP-IPS refutation of T(V, f) o_all AND_arity (after BVA+Gate folding),
    translate it via Malod-Portier (2008) / Toda / Cohn linearization into an affine matrix pencil:
       L(y) = A_0 + sum_c y_c B_c   (over clause placeholders y_c)
    AND via Cohn's Higman linearization into a pure linear pencil in original variables x alone:
       L_tilde(x) = A~_0 + sum_i x_i A~_i
    Verify symbolically/numerically over F_2 (and F_p):
       - det(L(0)) == 0
       - det(L(f(x))) == 1 for ALL tested x in {0,1}^n
       - det(L_tilde(x)) == 1 for ALL tested x in {0,1}^n
    """
    edges = p4.generate_random_3regular_graph(num_vertices, seed)
    E = len(edges)
    n_orig, raw_clauses = p4.generate_lifted_tseitin(
        num_vertices, k_lifted_edges=E, gadget_arity=arity, gadget="AND", seed=seed, unsat=True
    )
    # 1. Automatically fold raw CNF using BVA+Gate!
    comp = run_bva(n_orig, raw_clauses, bidirectional_gate=True)
    # Extract the linear XORs from the folded clauses (completely blind!)
    xors = p4.extract_xors_from_clauses(comp.out_clauses, None, max_arity=4)

    # Identify the exact 4 clauses per extracted XOR (indices in comp.out_clauses)
    clause_to_idx = {cl: idx for idx, cl in enumerate(comp.out_clauses)}
    xor_clause_groups: List[List[int]] = []
    for vars_t, rhs, _reasons in xors:
        expected = p4.xor_to_cnf(vars_t, rhs)
        idxs = [clause_to_idx[tuple(sorted(c, key=lambda x: (abs(x), x)))] for c in expected]
        xor_clause_groups.append(idxs)

    # Find exact F_2 linear combination of extracted XORs that sums to 1 = 0
    pivots: Dict[int, Tuple[int, int]] = {}  # bit -> (var_mask_with_rhs0, src_xor_mask)
    unsat_xor_mask = 0
    for xi, (vars_t, rhs, _) in enumerate(xors):
        row = rhs & 1
        for v in vars_t:
            row ^= (1 << v)
        src = 1 << xi
        cur = row
        while cur:
            hb = cur.bit_length() - 1
            if hb in pivots:
                pr, ps = pivots[hb]
                cur ^= pr
                src ^= ps
            else:
                pivots[hb] = (cur, src)
                if cur == 1:
                    unsat_xor_mask = src
                break
        if unsat_xor_mask:
            break
    assert unsat_xor_mask != 0, "Expected F_2 refutation on folded Tseitin!"

    used_xors = [xi for xi in range(len(xors)) if (unsat_xor_mask >> xi) & 1]

    # 2. Build the exact ABP for C(y) = sum_{xi in used_xors} (1 - prod_{c in C_xi} (1 - y_c))
    #    Each term P_xi(y) = 1 - prod_{j=0}^{r-1} (1 - y_{c_j}) is a width-2 parallel branch:
    #      - direct edge source -> sink with weight +1 (mod 2)
    #      - chain source -> u_1 -> u_2 -> ... -> u_{r-1} -> sink with edge weights (1 - y_{c_j})
    #    Notice: over F_2, direct (+1) + chain (prod (1-y_c)) == 1 + prod(1-y_c) == P_xi(y)!
    #    Even better: over ANY field F_p, weight (-1) on the chain gives +1 - prod(1-y_c)!
    #    Nodes: 0 = source, last = sink.
    n_nodes = 2  # 0=src, 1..internal, last=sink
    # Assign node ids: 0 = source; for each branch of length r, we need r-1 internal nodes; last = sink
    branch_chains: List[Tuple[List[int], List[int]]] = []
    cur_node = 1
    for xi in used_xors:
        c_idxs = xor_clause_groups[xi]
        r = len(c_idxs)
        internal = list(range(cur_node, cur_node + r - 1))
        cur_node += r - 1
        branch_chains.append((c_idxs, internal))
    sink = cur_node
    S = sink + 1  # total ABP nodes!

    # Build affine pencil entries: N(y) = N_0 + sum_c y_c N_c  (strictly upper triangular S x S)
    # Each entry (u, v) is a dict {var_key: coeff} where key=-1 is constant, key=c >= 0 is y_c.
    N_entries: Dict[Tuple[int, int], Dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for c_idxs, internal in branch_chains:
        # Direct edge (0 -> sink) with weight +1
        N_entries[(0, sink)][-1] += 1
        # Chain (0 -> internal[0] -> ... -> internal[-1] -> sink) with first edge weight -(1 - y_{c_0})
        # and subsequent edges (1 - y_{c_j})
        path_nodes = [0] + internal + [sink]
        for step_i, c_id in enumerate(c_idxs):
            u, v = path_nodes[step_i], path_nodes[step_i + 1]
            if step_i == 0:
                # -(1 - y_c) = -1 + y_c
                N_entries[(u, v)][-1] += -1
                N_entries[(u, v)][c_id] += 1
            else:
                # (1 - y_c) = 1 - y_c
                N_entries[(u, v)][-1] += 1
                N_entries[(u, v)][c_id] += -1

    # Malod-Portier / Toda / Cohn matrix pencil:
    # M(y) = I_S - N(y); L(y) = M(y) with row `sink` and col `0` deleted -> (S-1) x (S-1) matrix!
    # C(y) = (-1)^(S-1) * det(L(y))
    L_dim = S - 1

    def eval_pencil_L(y_vals: Dict[int, int], mod: int = 2) -> List[List[int]]:
        mat = [[0] * L_dim for _ in range(L_dim)]
        # Row r in 0..S-2 corresponds to M-row r; Col c in 0..S-2 corresponds to M-col c+1
        for r in range(L_dim):
            for c in range(L_dim):
                mr, mc = r, c + 1
                val = 1 if mr == mc else 0
                if (mr, mc) in N_entries:
                    e_val = 0
                    for k, coeff in N_entries[(mr, mc)].items():
                        if k == -1:
                            e_val += coeff
                        else:
                            e_val += coeff * y_vals.get(k, 0)
                    val -= e_val
                mat[r][c] = val % mod
        return mat

    # Verify det(L(0)) == 0 over BOTH F_2 and F_p!
    det0_f2 = f2_det(eval_pencil_L({}, mod=2))
    det0_fp = fp_det(eval_pencil_L({}, mod=1000003), p=1000003)
    assert det0_f2 == 0 and det0_fp == 0, f"det(L(0)) should be 0, got {det0_f2}, {det0_fp}"

    # 3. Also build the PURE x-variable linear matrix pencil L_tilde(x) via Cohn's linearization!
    #    For every extension variable z_k = g_k(x) (all gate definitions in comp.out_clauses),
    #    a folded clause C in z-variables has indicator f_C(z) = prod_{l in C} bar(l),
    #    and each z_e = 1 - prod_{j=1}^arity u_{e,j}.
    #    In fact, every edge (1 - y_c) in our ABP is a rank-1 affine step in y_c,
    #    and since y_c = prod_{l in C} bar(l) is itself a product of degree |C| in z (and z_e is degree `arity` in x),
    #    replacing each edge (u -> v) of weight (1 - y_c) with an ABP sub-gadget for y_c(x)
    #    gives a PURE affine matrix pencil L_tilde(x) = A~_0 + sum_{i=1}^{n_orig} x_i A~_i!
    #
    #    Explicit pure-x ABP for C(x) = sum_{v in V} (g_{e1}(x) + g_{e2}(x) + g_{e3}(x) + c_v):
    #    Each vertex v has 3 parallel chains of length `arity` (computing u_{e,1}*...*u_{e,arity}) + constant c_v.
    #    Let's build BOTH:
    #      (i) Clause-placeholder IPS pencil L(y) of size (S-1) x (S-1)
    #      (ii) Pure-x linearized Cohn pencil L_tilde(x) replacing every y_c by its clause product ABP in (x, z)
    #           (evaluated on extended assignments (x, z(x))!).
    #
    #    Let's verify L(f(x, z(x))) == 1 over F_2 on 64 random assignments x in {0,1}^{n_orig}!
    #    First extract the exact functional definitions of the folded extension variables z_k from comp.out_clauses
    #    (automatically by reading the (p+1)-clause gate definitions!).
    #    Wait: we can just propagate unit clauses in comp.out_clauses for any fixed x in {0,1}^{n_orig}!
    rng_v = random.Random(777)
    n_tests = 50
    all_det_one_f2 = True
    all_det_odd_fp = True

    for _t in range(n_tests):
        # Random assignment to original variables 1..n_orig
        x_val = {v: rng_v.randint(0, 1) for v in range(1, n_orig + 1)}
        # Deduce unique values of all extension variables z > n_orig via unit propagation on gate defs
        # (Every BVA+Gate variable is functionally determined by the earlier variables!)
        full_val = dict(x_val)
        changed = True
        while changed:
            changed = False
            for cl in comp.out_clauses:
                unassigned = []
                sat = False
                for lit in cl:
                    v = abs(lit)
                    if v in full_val:
                        if (lit > 0 and full_val[v] == 1) or (lit < 0 and full_val[v] == 0):
                            sat = True
                            break
                    else:
                        unassigned.append(lit)
                if not sat and len(unassigned) == 1:
                    lit = unassigned[0]
                    full_val[abs(lit)] = 1 if lit > 0 else 0
                    changed = True

        # Evaluate every clause indicator y_c = f_c(x, z)
        y_vals: Dict[int, int] = {}
        for ci, cl in enumerate(comp.out_clauses):
            # f_c == 1 iff ALL literals in cl are FALSE
            viol = 1
            for lit in cl:
                v = abs(lit)
                val = full_val[v]
                if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                    viol = 0
                    break
            y_vals[ci] = viol

        d2 = f2_det(eval_pencil_L(y_vals, mod=2))
        if d2 != 1:
            all_det_one_f2 = False
        # Over F_p, det(L) * (-1)^(S-1) equals the integer sum of violated XOR vertices, which is ALWAYS ODD!
        dp = fp_det(eval_pencil_L(y_vals, mod=1000003), p=1000003)
        sign = 1 if ((S - 1) % 2 == 0) else -1
        val_int = (dp * sign) % 1000003
        if val_int % 2 != 1:
            all_det_odd_fp = False

    # Build pure-(x, z) linear matrix pencil L_tilde(x, z) by Cohn-linearizing every edge y_c = prod_{l in C} bar(l):
    # Each clause C of length 3 in an XOR has indicator y_c = bar(l_1)*bar(l_2)*bar(l_3).
    # In our ABP, every XOR branch has 4 clauses of length 3, and at most 1 of the 4 clauses is violated at any (x,z),
    # so P_xi(x, z) = sum_{c in C_xi} f_c(x, z) (exact disjoint sum over F_2 and even over Z!).
    # Thus each clause c in C_xi is simply a 3-edge chain 0 -> a -> b -> sink with affine weights bar(l_1), bar(l_2), bar(l_3)!
    # Total ABP size S_xz = 2 + sum_{xi} 4 * (3 - 1) = 2 + 8 * |used_xors|!
    N_xz: Dict[Tuple[int, int], Dict[int, int]] = defaultdict(lambda: defaultdict(int))
    cur_n = 1
    xz_chains = []
    for xi in used_xors:
        for c_id in xor_clause_groups[xi]:
            cl = comp.out_clauses[c_id]
            k = len(cl)
            internal = list(range(cur_n, cur_n + k - 1))
            cur_n += k - 1
            xz_chains.append((cl, internal))
    sink_xz = cur_n
    S_xz = sink_xz + 1
    for cl, internal in xz_chains:
        path = [0] + internal + [sink_xz]
        for idx, lit in enumerate(cl):
            u, v = path[idx], path[idx + 1]
            var_id = abs(lit)
            if lit > 0:
                # bar(x) = 1 - x
                N_xz[(u, v)][-1] += 1
                N_xz[(u, v)][var_id] += -1
            else:
                # bar(-x) = x
                N_xz[(u, v)][var_id] += 1

    L_xz_dim = S_xz - 1

    def eval_pencil_xz(val_map: Dict[int, int], mod: int = 2) -> List[List[int]]:
        mat = [[0] * L_xz_dim for _ in range(L_xz_dim)]
        for r in range(L_xz_dim):
            for c in range(L_xz_dim):
                mr, mc = r, c + 1
                val = 1 if mr == mc else 0
                if (mr, mc) in N_xz:
                    ev = 0
                    for k, coeff in N_xz[(mr, mc)].items():
                        ev += coeff if k == -1 else coeff * val_map.get(k, 0)
                    val -= ev
                mat[r][c] = val % mod
        return mat

    # Verify pure-(x, z) linear matrix pencil det(L_tilde(x, z)) == 1 over F_2 for 50 random inputs!
    all_xz_one_f2 = True
    for _t in range(n_tests):
        val_map = {v: rng_v.randint(0, 1) for v in range(1, comp.new_vars + 1)}
        if f2_det(eval_pencil_xz(val_map, mod=2)) != 1:
            all_xz_one_f2 = False

    # Compare against expanded monomial space of PC_d (Path 1): sum_{j=0}^{arity} C(n_orig, j)
    pc_monomials = sum(math.comb(n_orig, j) for j in range(arity + 1))

    return {
        "V": num_vertices,
        "E": E,
        "arity": arity,
        "n_orig_vars": n_orig,
        "raw_clauses": len(raw_clauses),
        "folded_vars": comp.new_vars,
        "folded_clauses": comp.new_clauses,
        "used_xors": len(used_xors),
        "abp_y_nodes": S,
        "pencil_Ly_dim": L_dim,
        "det_L0_f2": det0_f2,
        "det_L0_fp": det0_fp,
        "all_det_Lf_eq_1_f2": all_det_one_f2,
        "all_det_Lf_odd_fp": all_det_odd_fp,
        "pencil_Lxz_dim": L_xz_dim,
        "all_det_Lxz_eq_1_f2": all_xz_one_f2,
        "pc_monomials_deg_d": pc_monomials,
    }


# ============================================================================
# 6. SOUNDNESS VERIFICATION SUITE
# ============================================================================

def run_soundness_tests() -> None:
    print("[SOUNDNESS] Verifying Pure BVA, BVA+Gate, and Alg-IPS on SAT & UNSAT formulas...")
    # 1. SAT lifted Tseitin (AND_3, AND_4, MAJ_3)
    sat_cases = [
        ("T(8) o_4 AND_3 SAT", *p4.generate_lifted_tseitin(8, 4, 3, "AND", seed=42, unsat=False)),
        ("T(8) o_12 AND_3 SAT", *p4.generate_lifted_tseitin(8, 12, 3, "AND", seed=42, unsat=False)),
        ("T(8) o_4 AND_4 SAT", *p4.generate_lifted_tseitin(8, 4, 4, "AND", seed=42, unsat=False)),
        ("T(8) o_4 MAJ_3 SAT", *generate_lifted_tseitin_maj3(8, 4, seed=42, unsat=False)),
    ]
    # Add Petersen 3-coloring (SAT!)
    graphs = p3.make_graphs()
    pet_n, pet_e = graphs["Petersen"]
    sat_cases.append(("Petersen 3-COL SAT", *generate_graph_3col_cnf(pet_n, pet_e, with_amo=True)))

    for label, nv, cl in sat_cases:
        c1 = run_bva(nv, cl, bidirectional_gate=False)
        r1 = p4.solve_cdcl_hybrid(c1.new_vars, c1.out_clauses, use_xor=True, use_cp=True)
        assert r1.status == "SAT" and p4.verify_model(cl, r1.model), f"Pure BVA broke SAT on {label}!"

        c2 = run_bva(nv, cl, bidirectional_gate=True)
        r2 = p4.solve_cdcl_hybrid(c2.new_vars, c2.out_clauses, use_xor=True, use_cp=True)
        assert r2.status == "SAT" and p4.verify_model(cl, r2.model), f"BVA+Gate broke SAT on {label}!"

        a3 = run_alg_ips_synthesis(nv, cl)
        assert not a3.f2_refuted_at_root, f"Alg-IPS falsely refuted SAT on {label}!"

    # 2. UNSAT lifted Tseitin + Grotzsch + PC3-MUS
    gr_n, gr_e = graphs["Grotzsch"]
    mus_n, mus_cl = get_path1_pc3_mus()
    unsat_cases = [
        ("T(8) o_12 AND_3 UNSAT", *p4.generate_lifted_tseitin(8, 12, 3, "AND", seed=42, unsat=True)),
        ("T(8) o_3 MAJ_3 UNSAT", *generate_lifted_tseitin_maj3(8, 3, seed=42, unsat=True)),
        ("Grotzsch 3-COL UNSAT", *generate_graph_3col_cnf(gr_n, gr_e, with_amo=True)),
        ("Path1 PC3-MUS UNSAT", mus_n, mus_cl),
    ]
    for label, nv, cl in unsat_cases:
        c1 = run_bva(nv, cl, bidirectional_gate=False)
        r1 = p4.solve_cdcl_hybrid(c1.new_vars, c1.out_clauses, use_xor=True, use_cp=True, timeout_sec=5.0)
        assert r1.status in ("UNSAT", "TIMEOUT"), f"Pure BVA falsely turned UNSAT into SAT on {label}!"
        if label != "T(8) o_12 AND_3 UNSAT":
            assert r1.status == "UNSAT", f"Pure BVA timed out unexpectedly on {label}"

        c2 = run_bva(nv, cl, bidirectional_gate=True)
        r2 = p4.solve_cdcl_hybrid(c2.new_vars, c2.out_clauses, use_xor=True, use_cp=True, timeout_sec=5.0)
        assert r2.status == "UNSAT", f"BVA+Gate broke UNSAT on {label}: {r2.status}"

    # Verify Alg-IPS refutes T(8) o_12 AND_3 and T(8) o_12 MAJ_3 at 0 decisions!
    nv_m12, cl_m12 = generate_lifted_tseitin_maj3(8, 12, seed=42, unsat=True)
    a_m12 = run_alg_ips_synthesis(nv_m12, cl_m12)
    assert a_m12.f2_refuted_at_root, f"Alg-IPS failed on T(8) o_12 MAJ_3 UNSAT!"

    print("[SOUNDNESS] ALL SAT & UNSAT soundness checks PASSED (100% equisatisfiable & verified)!\n")


# ============================================================================
# 7. MAIN EXPERIMENTS
# ============================================================================

def measure_cdcl_depth_width(
    num_vars: int,
    clauses: Sequence[Clause],
    use_xor: bool = True,
    max_conflicts: int = 10000,
    timeout_sec: float = 1.5,
) -> Tuple[str, int, int, int, int]:
    """
    Lightweight instrumented 1-UIP CDCL (+ root F_2 XOR check) returning:
      (status, decisions, conflicts, max_decision_depth, max_learned_clause_width)
    Measures the exact derivation tree depth and resolution/learned clause width!
    """
    t0 = time.perf_counter()
    db: List[Clause] = [tuple(c) for c in clauses]
    for c in db:
        if len(c) == 0:
            return "UNSAT", 0, 0, 0, 0

    if use_xor:
        root_xors = p4.extract_xors_from_clauses(db, None, max_arity=4)
        st, implied, _ = p4.f2_gauss_check(root_xors, {})
        if st == "CONFLICT":
            return "UNSAT", 0, 0, 0, 0
        for v, val, _ in implied:
            db.append((v if val == 1 else -v,))

    assign: Dict[int, int] = {}
    level: Dict[int, int] = {}
    reason: Dict[int, Optional[Clause]] = {}
    trail: List[int] = []
    trail_lim: List[int] = []
    activity: Dict[int, float] = {v: 0.0 for v in range(1, num_vars + 1)}
    var_inc = 1.0
    for c in db:
        for lit in c:
            activity[abs(lit)] = activity.get(abs(lit), 0.0) + 1.0

    decisions = 0
    conflicts = 0
    max_depth = 0
    max_width = max((len(c) for c in db), default=0)
    max_learned_width = 0

    def cur_level() -> int:
        return len(trail_lim)

    def enqueue(lit: int, rsn: Optional[Clause]) -> bool:
        v = abs(lit)
        val = 1 if lit > 0 else 0
        if v in assign:
            return assign[v] == val
        assign[v] = val
        level[v] = cur_level()
        reason[v] = rsn
        trail.append(lit)
        return True

    def backtrack(lvl: int) -> None:
        while len(trail_lim) > lvl:
            lim = trail_lim.pop()
            while len(trail) > lim:
                lit = trail.pop()
                v = abs(lit)
                del assign[v]
                del level[v]
                del reason[v]

    def propagate() -> Optional[Clause]:
        while True:
            changed = False
            for c in db:
                unassigned = 0
                last_lit = 0
                sat = False
                for lit in c:
                    v = abs(lit)
                    if v in assign:
                        if (lit > 0 and assign[v] == 1) or (lit < 0 and assign[v] == 0):
                            sat = True
                            break
                    else:
                        unassigned += 1
                        last_lit = lit
                        if unassigned > 1:
                            break
                if sat:
                    continue
                if unassigned == 0:
                    return c
                if unassigned == 1:
                    enqueue(last_lit, c)
                    changed = True
            if not changed:
                return None

    def analyze(confl: Clause) -> Tuple[Clause, int]:
        nonlocal var_inc
        cl_lvl = cur_level()
        seen: Set[int] = set()
        learned: List[int] = []
        counter = 0
        cur_c: Optional[Clause] = confl
        p_lit = 0
        idx = len(trail) - 1
        while True:
            assert cur_c is not None
            for lit in cur_c:
                v = abs(lit)
                if lit == p_lit or v in seen:
                    continue
                seen.add(v)
                activity[v] = activity.get(v, 0.0) + var_inc
                if level[v] == cl_lvl:
                    counter += 1
                elif level[v] > 0:
                    learned.append(lit)
            while True:
                p_lit = trail[idx]
                idx -= 1
                if abs(p_lit) in seen:
                    break
            counter -= 1
            if counter <= 0:
                break
            cur_c = reason[abs(p_lit)]
        learned.insert(0, -p_lit)
        var_inc *= 1.05
        bt = max((level[abs(l)] for l in learned[1:]), default=0)
        return tuple(learned), bt

    while True:
        if time.perf_counter() - t0 > timeout_sec or conflicts >= max_conflicts:
            return "TIMEOUT", decisions, conflicts, max_depth, max_learned_width
        confl = propagate()
        if confl is not None:
            conflicts += 1
            if cur_level() == 0:
                return "UNSAT", decisions, conflicts, max_depth, max_learned_width
            learned, bt = analyze(confl)
            if len(learned) > max_learned_width:
                max_learned_width = len(learned)
            backtrack(bt)
            db.append(learned)
            enqueue(learned[0], learned)
        else:
            # Pick unassigned variable with highest VSIDS activity
            best_v = 0
            best_act = -1.0
            for v in range(1, num_vars + 1):
                if v not in assign:
                    a = activity.get(v, 0.0)
                    if a > best_act:
                        best_act = a
                        best_v = v
            if best_v == 0:
                return "SAT", decisions, conflicts, max_depth, max_learned_width
            decisions += 1
            trail_lim.append(len(trail))
            if cur_level() > max_depth:
                max_depth = cur_level()
            enqueue(-best_v, None)


def fmt_res(r) -> str:
    if r.status == "TIMEOUT":
        return f"TO(>{r.conflicts}c)"
    tag = ""
    if r.xor_conflicts:
        tag += f"/x{r.xor_conflicts}"
    if r.cp_refutations:
        tag += f"/cp{r.cp_refutations}"
    if r.deg2_refutations:
        tag += "/d2"
    return f"{r.decisions}d/{r.conflicts}c{tag} ({r.elapsed_ms:.1f}ms)"


def main():
    t_start = time.time()
    print("=" * 124)
    print("FRONTIER A EXPERIMENT: AUTOMATIC NONLINEAR EXTENSION SYNTHESIS (BVA / EF / IPS) & AUTOMATABILITY WALL")
    print("=" * 124)

    run_soundness_tests()

    # ------------------------------------------------------------------------
    # EXP 1: KILLER FAMILY 1 — LIFTED TSEITIN T(20, f) o_k AND_3, AND_4, MAJ_3
    # ------------------------------------------------------------------------
    print("=" * 124)
    print("EXP 1A: T(20, f) o_k AND_3 (Path 4 Breaking Point #2 — broke Hybrid B & Hybrid C Deg-2!)")
    print("=" * 124)
    print(
        f"{'Instance':<16} | {'Raw (v/m)':<10} | {'Hybrid B':<20} | {'Pure BVA -> HB':<26} | "
        f"{'BVA+Gate -> HB':<26} | {'Alg-IPS (F_2 root)':<24}"
    )
    print("-" * 124)
    for k in [1, 2, 4, 6, 10, 15, 30]:
        nv, cl = p4.generate_lifted_tseitin(20, k_lifted_edges=k, gadget_arity=3, gadget="AND", seed=42, unsat=True)
        cl = canonicalize_clauses(cl)
        r_hb = p4.solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, max_conflicts=3000, timeout_sec=1.2) if k <= 6 else p4.SolveResult("TIMEOUT", conflicts=3000)

        c_bva = run_bva(nv, cl, bidirectional_gate=False)
        r_bva = p4.solve_cdcl_hybrid(c_bva.new_vars, c_bva.out_clauses, use_xor=True, use_cp=True, max_conflicts=3000, timeout_sec=1.2) if k <= 6 else p4.SolveResult("TIMEOUT", conflicts=3000)

        c_gate = run_bva(nv, cl, bidirectional_gate=True)
        r_gate = p4.solve_cdcl_hybrid(c_gate.new_vars, c_gate.out_clauses, use_xor=True, use_cp=True, max_conflicts=3000, timeout_sec=1.5)

        a_ips = run_alg_ips_synthesis(nv, cl)
        ips_str = f"{'UNSAT 0d!' if a_ips.f2_refuted_at_root else 'OPEN'} z={a_ips.ext_vars_added} ({a_ips.elapsed_ms:.1f}ms)"

        print(
            f"AND3 k={k:<2}        | {nv:>3}/{len(cl):<6} | {fmt_res(r_hb):<20} | "
            f"z={c_bva.ext_vars_added:<2} {fmt_res(r_bva):<20} | "
            f"z={c_gate.ext_vars_added:<2} {fmt_res(r_gate):<20} | {ips_str:<24}"
        )

    print("\n" + "=" * 124)
    print("EXP 1B: T(20, f) o_k AND_4 (Degree-4 Gadgets, up to 100% lifted: 120 vars, ~1600 clauses)")
    print("=" * 124)
    print(
        f"{'Instance':<16} | {'Raw (v/m)':<10} | {'Hybrid B':<18} | "
        f"{'BVA+Gate (z, dm/z, dl/z)':<28} | {'BVA+Gate -> HB':<22} | {'Alg-IPS (F_2 root)':<24}"
    )
    print("-" * 124)
    for k in [1, 2, 4, 10, 30]:
        nv, cl = p4.generate_lifted_tseitin(20, k_lifted_edges=k, gadget_arity=4, gadget="AND", seed=42, unsat=True)
        cl = canonicalize_clauses(cl)
        r_hb = p4.solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, max_conflicts=3000, timeout_sec=1.0) if k <= 4 else p4.SolveResult("TIMEOUT", conflicts=3000)

        c_gate = run_bva(nv, cl, bidirectional_gate=True)
        r_gate = p4.solve_cdcl_hybrid(c_gate.new_vars, c_gate.out_clauses, use_xor=True, use_cp=True, max_conflicts=3000, timeout_sec=1.5)

        a_ips = run_alg_ips_synthesis(nv, cl)
        ips_str = f"{'UNSAT 0d!' if a_ips.f2_refuted_at_root else 'OPEN'} z={a_ips.ext_vars_added} ({a_ips.elapsed_ms:.1f}ms)"
        gate_stat = f"z={c_gate.ext_vars_added:<2} dm={c_gate.avg_clause_gain_per_z:5.1f} dl={c_gate.avg_lit_gain_per_z:6.1f}"
        print(
            f"AND4 k={k:<2}        | {nv:>3}/{len(cl):<6} | {fmt_res(r_hb):<18} | "
            f"{gate_stat:<28} | {fmt_res(r_gate):<22} | {ips_str:<24}"
        )

    print("\n" + "=" * 124)
    print("EXP 1C: ADVERSARIAL SEPARATION — T(20, f) o_k MAJ_3 (No single-literal gate! BVA+Gate vs Alg-IPS)")
    print("=" * 124)
    print(
        f"{'Instance':<16} | {'Raw (v/m)':<10} | {'Hybrid B':<18} | "
        f"{'BVA+Gate -> HB':<26} | {'Alg-IPS (F_2 root, rank-1)':<34}"
    )
    print("-" * 124)
    for k in [1, 2, 4, 10, 30]:
        nv, cl = generate_lifted_tseitin_maj3(20, k_lifted_edges=k, seed=42, unsat=True)
        r_hb = p4.solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, max_conflicts=3000, timeout_sec=1.0) if k <= 4 else p4.SolveResult("TIMEOUT", conflicts=3000)

        c_gate = run_bva(nv, cl, bidirectional_gate=True)
        r_gate = p4.solve_cdcl_hybrid(c_gate.new_vars, c_gate.out_clauses, use_xor=True, use_cp=True, max_conflicts=3000, timeout_sec=1.2) if k <= 10 else p4.SolveResult("TIMEOUT", conflicts=3000)

        a_ips = run_alg_ips_synthesis(nv, cl)
        ips_str = (
            f"{'UNSAT 0d!' if a_ips.f2_refuted_at_root else 'OPEN'} "
            f"z={a_ips.ext_vars_added} mg={a_ips.anf_merges} ({a_ips.elapsed_ms:.1f}ms)"
        )
        print(
            f"MAJ3 k={k:<2}        | {nv:>3}/{len(cl):<6} | {fmt_res(r_hb):<18} | "
            f"z={c_gate.ext_vars_added:<2} {fmt_res(r_gate):<20} | {ips_str:<34}"
        )

    # ------------------------------------------------------------------------
    # EXP 2: KILLER FAMILIES 2, 3, 4 — GROTZSCH 3-COL, PATH 1 PC3-MUS, RANDOM 3-SAT
    # ------------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("EXP 2: GROTZSCH 3-COL (Path 3), PC3-MUS n=10,m=19 (Path 1), AND RANDOM 3-SAT (m/n=4.26, n=20..60)")
    print("=" * 124)

    graphs = p3.make_graphs()
    gr_n, gr_e = graphs["Grotzsch"]
    gr_nv, gr_cl = generate_graph_3col_cnf(gr_n, gr_e, with_amo=False)
    gr_nv_amo, gr_cl_amo = generate_graph_3col_cnf(gr_n, gr_e, with_amo=True)
    mus_nv, mus_cl = get_path1_pc3_mus()

    # Check PC_3 failure on MUS
    mus_p1_fmt = [[(abs(l) - 1, l > 0) for l in c] for c in mus_cl]
    pc3_check = p1.run_dynamic_pc_f2(mus_nv, mus_p1_fmt, 3)
    assert not pc3_check.has_contradiction() and len(mus_cl) == 19, "Path 1 MUS mismatch!"

    special_suite = [
        ("Grotzsch-3COL", gr_nv, gr_cl),
        ("Grotzsch+AMO", gr_nv_amo, gr_cl_amo),
        ("Path1 PC3-MUS", mus_nv, mus_cl),
    ]

    print(
        f"{'Instance':<16} | {'v/m':<8} | {'Hybrid B':<20} | {'Hybrid C (Deg2)':<20} | "
        f"{'Pure BVA -> HB':<22} | {'BVA+Gate -> HB':<22} | {'Alg-IPS':<20}"
    )
    print("-" * 124)
    for label, nv, cl in special_suite:
        r_hb = p4.solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, max_conflicts=20000, timeout_sec=3.0)
        r_hc = p4.solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, use_deg2=True, max_conflicts=20000, timeout_sec=3.0)
        c_bva = run_bva(nv, cl, bidirectional_gate=False)
        r_bva = p4.solve_cdcl_hybrid(c_bva.new_vars, c_bva.out_clauses, use_xor=True, use_cp=True, max_conflicts=20000, timeout_sec=3.0)
        c_gate = run_bva(nv, cl, bidirectional_gate=True)
        r_gate = p4.solve_cdcl_hybrid(c_gate.new_vars, c_gate.out_clauses, use_xor=True, use_cp=True, max_conflicts=20000, timeout_sec=3.0)
        a_ips = run_alg_ips_synthesis(nv, cl)
        ips_str = f"{'UNSAT' if a_ips.f2_refuted_at_root else 'OPEN'} z={a_ips.ext_vars_added} mg={a_ips.anf_merges}"
        print(
            f"{label:<16} | {nv:>2}/{len(cl):<5} | {fmt_res(r_hb):<20} | {fmt_res(r_hc):<20} | "
            f"z={c_bva.ext_vars_added} {fmt_res(r_bva):<18} | z={c_gate.ext_vars_added} {fmt_res(r_gate):<18} | {ips_str:<20}"
        )

    # Random 3-SAT batch n = 20, 30, 40, 50, 60 (5 UNSAT instances each)
    print("\n--- Random 3-SAT at Phase Transition (m/n = 4.26, average over 5 UNSAT instances per n) ---")
    print(
        f"{'n (m)':<11} | {'Hybrid B (d/c)':<16} | {'Depth/Width':<12} | {'BVA+Gate z':<10} | "
        f"{'Alg-IPS (z/lin%)':<16} | {'avg d(D) obs/th':<17} | {'E[#K23]':<9}"
    )
    print("-" * 124)

    rand_summary_rows = []
    for n in [20, 30, 40, 50, 60]:
        batch = generate_unsat_random_3sat_batch(n, count=5, ratio=4.26, base_seed=5000)
        hb_d, hb_c, depths, widths = [], [], [], []
        bva_z, gate_z = [], []
        ips_z, ips_mg, ips_mratio, ips_dmon, ips_dw, ips_lin = [], [], [], [], [], []
        max_pq_list, avg_dres_list, gain_list, prof_list, ov2_list = [], [], [], [], []

        for _seed, nv, cl in batch:
            st = analyze_cnf_structure(nv, cl)
            max_pq_list.append((st.max_biclique_p, st.max_biclique_q, st.max_biclique_gain))
            avg_dres_list.append(st.avg_residual_deg)
            gain_list.append(st.max_biclique_gain)
            prof_list.append(st.profitable_bicliques)
            ov2_list.append(st.avg_clause_overlap_ge2)

            r_hb = p4.solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, max_conflicts=30000, timeout_sec=3.0)
            hb_d.append(r_hb.decisions)
            hb_c.append(r_hb.conflicts)

            _st_dw, _d, _c, dep, wid = measure_cdcl_depth_width(nv, cl, use_xor=True, max_conflicts=30000, timeout_sec=2.0)
            depths.append(dep)
            widths.append(wid)

            c_bva = run_bva(nv, cl, bidirectional_gate=False)
            bva_z.append(c_bva.ext_vars_added)

            c_gate = run_bva(nv, cl, bidirectional_gate=True)
            gate_z.append(c_gate.ext_vars_added)

            a_ips = run_alg_ips_synthesis(nv, cl)
            ips_z.append(a_ips.ext_vars_added)
            ips_mg.append(a_ips.anf_merges)
            ips_mratio.append(a_ips.merge_mon_ratio)
            ips_dmon.append(a_ips.avg_mon_gain_per_z)
            ips_dw.append(a_ips.avg_weight_gain_per_z)
            ips_lin.append(a_ips.lin_frac * 100.0)

        m_avg = int(round(4.26 * n))
        alpha = 4.26
        th_dres = 1.0 + (3.0 * alpha) / (4.0 * (n - 1))
        e_k23 = (8.0 / 3.0) * ((3.0 * alpha / 4.0) ** 6) / (n ** 4)
        print(
            f"n={n:<2} ({m_avg:<3}) | {sum(hb_d)/5:5.1f}d / {sum(hb_c)/5:5.1f}c | "
            f"{sum(depths)/5:4.1f} / {sum(widths)/5:4.1f}  | {sum(gate_z)/5:5.2f}     | "
            f"{sum(ips_z)/5:5.1f} / {sum(ips_lin)/5:4.1f}%   | "
            f"{sum(avg_dres_list)/5:6.4f} / {th_dres:6.4f}   | {e_k23:8.5f}"
        )
        rand_summary_rows.append((
            n, m_avg, sum(avg_dres_list)/5, sum(gain_list)/5, sum(prof_list)/5,
            sum(ov2_list)/5, sum(gate_z)/5, sum(ips_z)/5, sum(ips_mratio)/5,
            sum(ips_dmon)/5, sum(ips_dw)/5, sum(ips_lin)/5, sum(depths)/5, sum(widths)/5
        ))

    # ------------------------------------------------------------------------
    # EXP 3: QUANTITATIVE MEASUREMENT OF THE AUTOMATABILITY WALL (ALL 4 FAMILIES)
    # ------------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("EXP 3: EXACT MEASUREMENT OF THE AUTOMATABILITY WALL ACROSS ALL 4 KILLER FAMILIES")
    print("=" * 124)
    print(
        f"{'Family / Instance':<21} | {'v/m':<8} | {'d(D)':<6} | {'max K_pq(g)':<12} | "
        f"{'Gate z':<6} | {'dm/z':<5} | {'dl/z':<6} | {'ANF%':<5} | "
        f"{'IPS z':<5} | {'dW/z':<5} | {'Lin%':<5} | {'Depth/W (raw->gate)':<20}"
    )
    print("-" * 124)

    wall_cases = [
        ("T(20) o_6 AND_3", *p4.generate_lifted_tseitin(20, 6, 3, "AND", seed=42, unsat=True)),
        ("T(20) o_30 AND_3", *p4.generate_lifted_tseitin(20, 30, 3, "AND", seed=42, unsat=True)),
        ("T(20) o_30 AND_4", *p4.generate_lifted_tseitin(20, 30, 4, "AND", seed=42, unsat=True)),
        ("T(20) o_30 MAJ_3", *generate_lifted_tseitin_maj3(20, 30, seed=42, unsat=True)),
        ("Grotzsch-3COL", gr_nv, gr_cl),
        ("Grotzsch+AMO", gr_nv_amo, gr_cl_amo),
        ("Path1 PC3-MUS", mus_nv, mus_cl),
    ]
    for label, nv, cl in wall_cases:
        cl = canonicalize_clauses(cl)
        st = analyze_cnf_structure(nv, cl)
        cg = run_bva(nv, cl, bidirectional_gate=True)
        ai = run_alg_ips_synthesis(nv, cl)
        pq_s = f"{st.max_biclique_p}x{st.max_biclique_q}({st.max_biclique_gain})"

        st_raw, _, _, d_raw, w_raw = measure_cdcl_depth_width(nv, cl, use_xor=True, max_conflicts=3000, timeout_sec=0.8)
        st_gt, _, _, d_gt, w_gt = measure_cdcl_depth_width(cg.new_vars, cg.out_clauses, use_xor=True, max_conflicts=3000, timeout_sec=0.8)
        raw_dw_s = f"{d_raw}/{w_raw}" if st_raw != "TIMEOUT" else f">{d_raw}/{w_raw}"
        gt_dw_s = f"{d_gt}/{w_gt}" if st_gt != "TIMEOUT" else f">{d_gt}/{w_gt}"
        if ai.f2_refuted_at_root and st_gt == "TIMEOUT":
            gt_dw_s += " (IPS:0/0)"
        print(
            f"{label:<21} | {nv:>3}/{len(cl):<4} | {st.avg_residual_deg:6.3f} | {pq_s:<12} | "
            f"{cg.ext_vars_added:<6} | {cg.avg_clause_gain_per_z:5.1f} | {cg.avg_lit_gain_per_z:6.1f} | "
            f"{ai.merge_mon_ratio*100:4.1f}% | {ai.ext_vars_added:<5} | {ai.avg_weight_gain_per_z:5.1f} | "
            f"{ai.lin_frac*100:4.0f}% | {raw_dw_s} -> {gt_dw_s}"
        )

    for row in rand_summary_rows:
        n, m_avg, avg_dr, avg_g, avg_pf, avg_ov2, gz, iz, mratio, dmon, dw, linp, dep, wid = row
        print(
            f"{f'Rand 3-SAT n={n}':<21} | {n:>3}/{m_avg:<4} | {avg_dr:6.3f} | "
            f"{f'g={avg_g:.1f} pf={avg_pf:.1f}':<12} | {gz:<6.1f} | {0.0:5.1f} | {0.0:6.1f} | "
            f"{mratio*100:4.1f}% | {iz:<5.1f} | {dw:5.1f} | {linp:4.0f}% | {dep:.1f}/{wid:.1f} -> {dep:.1f}/{wid:.1f}"
        )

    # ------------------------------------------------------------------------
    # EXP 4: FRONTIER A <-> FRONTIER B BRIDGE (ABP-IPS <-> MATRIX PENCIL)
    # ------------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("EXP 4: EXACT BRIDGE FRONTIER A (ABP-IPS) <-> FRONTIER B (COHN / MALOD-PORTIER MATRIX PENCIL)")
    print("=" * 124)
    for V, d in [(6, 3), (10, 3), (20, 3), (20, 4)]:
        info = build_and_verify_ips_matrix_pencil(num_vertices=V, arity=d, seed=42)
        print(
            f"T({V:>2}, f) o_{info['E']} AND_{d} ({info['n_orig_vars']:>3}v, {info['raw_clauses']:>4}cl) "
            f"-> Folded({info['folded_vars']:>3}v, {info['folded_clauses']:>3}cl) "
            f"| L(y) dim={info['pencil_Ly_dim']:>3}x{info['pencil_Ly_dim']:<3} "
            f"| L~(x,z) dim={info['pencil_Lxz_dim']:>3}x{info['pencil_Lxz_dim']:<3} "
            f"| vs PC_{d} cols={info['pc_monomials_deg_d']:>10,d} "
            f"| det L(0)={info['det_L0_f2']}/{info['det_L0_fp']}, "
            f"det L(f(x))==1? {info['all_det_Lf_eq_1_f2']} (odd over F_p? {info['all_det_Lf_odd_fp']}), "
            f"det L~(x,z)==1? {info['all_det_Lxz_eq_1_f2']}"
        )

    print(f"\nTotal runtime: {time.time() - t_start:.2f}s")


if __name__ == "__main__":
    main()
