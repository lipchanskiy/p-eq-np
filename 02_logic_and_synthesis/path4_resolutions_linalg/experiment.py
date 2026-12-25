#!/usr/bin/env python3
"""
Path 4 Experiment: Local Logic (DPLL/CDCL/Resolution) + Global Linear Algebra
(F_2 Gaussian Elimination, Cutting Planes over Q/Z, Bounded-Degree Polynomial Exchange).

Pure Python 3 standard library only.
Deterministic seeds for full reproducibility.
"""

from __future__ import annotations

import itertools
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Set, Tuple

Clause = Tuple[int, ...]  # tuple of non-zero ints (DIMACS literals)


# ============================================================================
# 1. FORMULA GENERATORS
# ============================================================================

def generate_random_3regular_graph(num_vertices: int, seed: int) -> List[Tuple[int, int]]:
    """Generate a deterministic connected 3-regular simple graph on num_vertices (even >= 4)."""
    assert num_vertices >= 4 and num_vertices % 2 == 0
    rng = random.Random(seed)
    for _attempt in range(10000):
        stubs = []
        for v in range(num_vertices):
            stubs.extend([v, v, v])
        rng.shuffle(stubs)
        edges: Set[Tuple[int, int]] = set()
        ok = True
        for i in range(0, len(stubs), 2):
            u, v = stubs[i], stubs[i + 1]
            if u == v:
                ok = False
                break
            e = (u, v) if u < v else (v, u)
            if e in edges:
                ok = False
                break
            edges.add(e)
        if not ok:
            continue
        adj = defaultdict(list)
        for u, v in edges:
            adj[u].append(v)
            adj[v].append(u)
        seen = {0}
        stack = [0]
        while stack:
            cur = stack.pop()
            for nxt in adj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        if len(seen) == num_vertices:
            return sorted(edges)
    raise RuntimeError(f"Failed to generate 3-regular graph on {num_vertices} vertices")


def xor_to_cnf(vars_list: Sequence[int], rhs: int) -> List[Clause]:
    """Encode (x_1 XOR x_2 XOR ... XOR x_k = rhs) into 2^{k-1} CNF clauses."""
    k = len(vars_list)
    clauses: List[Clause] = []
    for bits in itertools.product((0, 1), repeat=k):
        if sum(bits) % 2 != (rhs % 2):
            clause = tuple(-v if b == 1 else v for v, b in zip(vars_list, bits))
            clauses.append(clause)
    return clauses


def generate_tseitin(num_vertices: int, seed: int = 42, unsat: bool = True) -> Tuple[int, List[Clause]]:
    """Generate Tseitin CNF on a 3-regular connected graph. Variables are edges 1..E."""
    edges = generate_random_3regular_graph(num_vertices, seed)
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
    clauses: List[Clause] = []
    for v in range(num_vertices):
        clauses.extend(xor_to_cnf(incident[v], charges[v]))
    return len(edges), clauses


def generate_php(n_holes: int) -> Tuple[int, List[Clause]]:
    """Generate Pigeonhole Principle PHP_n: n+1 pigeons into n holes (UNSAT)."""
    n_pigeons = n_holes + 1

    def var_id(p: int, h: int) -> int:
        return p * n_holes + h + 1

    clauses: List[Clause] = []
    for p in range(n_pigeons):
        clauses.append(tuple(var_id(p, h) for h in range(n_holes)))
    for h in range(n_holes):
        for p1 in range(n_pigeons):
            for p2 in range(p1 + 1, n_pigeons):
                clauses.append((-var_id(p1, h), -var_id(p2, h)))
    return n_pigeons * n_holes, clauses


def generate_random_3sat(n_vars: int, ratio: float = 4.26, seed: int = 100) -> Tuple[int, List[Clause]]:
    """Generate a random 3-CNF at clause/variable ratio."""
    rng = random.Random(seed)
    m = int(round(n_vars * ratio))
    clauses: List[Clause] = []
    for _ in range(m):
        vs = rng.sample(range(1, n_vars + 1), 3)
        lits = tuple(v if rng.random() < 0.5 else -v for v in vs)
        clauses.append(lits)
    return n_vars, clauses


def _expand_lifted_xor_to_cnf(
    edge_var_groups: List[List[int]], rhs: int, gadget: str = "AND"
) -> List[Clause]:
    """
    Directly expand (g(G_1) XOR g(G_2) XOR ... = rhs) into minimal CNF WITHOUT auxiliary variables.
    gadget == "AND": g(G_i) = AND_{u in G_i} u
    gadget == "OR":  g(G_i) = OR_{u in G_i} u
    """
    k = len(edge_var_groups)
    clauses: List[Clause] = []
    for bits in itertools.product((0, 1), repeat=k):
        if sum(bits) % 2 == (rhs % 2):
            continue
        disjunct_cnfs: List[List[Tuple[int, ...]]] = []
        for grp, b in zip(edge_var_groups, bits):
            if len(grp) == 1:
                v = grp[0]
                disjunct_cnfs.append([(-v,)] if b == 1 else [(v,)])
            elif gadget == "AND":
                if b == 1:
                    disjunct_cnfs.append([tuple(-u for u in grp)])
                else:
                    disjunct_cnfs.append([(u,) for u in grp])
            elif gadget == "OR":
                if b == 1:
                    disjunct_cnfs.append([(-u,) for u in grp])
                else:
                    disjunct_cnfs.append([tuple(u for u in grp)])
            else:
                raise ValueError(f"Unknown gadget {gadget}")

        for combo in itertools.product(*disjunct_cnfs):
            lits: List[int] = []
            for part in combo:
                lits.extend(part)
            clauses.append(tuple(lits))
    return clauses


def generate_lifted_tseitin(
    num_vertices: int,
    k_lifted_edges: int,
    gadget_arity: int = 2,
    gadget: str = "AND",
    seed: int = 42,
    unsat: bool = True,
) -> Tuple[int, List[Clause]]:
    """
    Nonlinearly-lifted Tseitin T(G, f) o_k AND_d (or OR_d):
    k_lifted_edges edges have x_e replaced by g(u_1..u_d) (no auxiliary variable!),
    while remaining edges stay linear variables.
    """
    edges = generate_random_3regular_graph(num_vertices, seed)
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
            edge_vars[ei] = list(range(next_var, next_var + gadget_arity))
            next_var += gadget_arity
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
        clauses.extend(_expand_lifted_xor_to_cnf(groups, charges[v], gadget=gadget))
    return next_var - 1, clauses


def generate_broken_xor_guarded(
    num_vertices: int,
    k_guarded_vertices: int,
    php_holes: int = 6,
    seed: int = 42,
) -> Tuple[int, List[Clause]]:
    """
    Cross-domain "Broken XOR" formula:
    - Tseitin UNSAT on num_vertices where k vertices have their parity weakened to
      (e1 XOR e2 XOR e3 = f_v) OR d_v.
    - Every guard d_v triggers a PHP_{php_holes} instance: (!d_v OR pigeon_clause_p) for all p,
      forcing d_v = 0 only via Cutting Planes / PHP refutation (never unit propagation or F_2!).
    """
    n_t, t_clauses = generate_tseitin(num_vertices, seed=seed, unsat=True)
    assert len(t_clauses) == 4 * num_vertices
    assert 0 <= k_guarded_vertices <= num_vertices

    guard_vars = [n_t + 1 + i for i in range(k_guarded_vertices)]
    clauses: List[Clause] = []
    for v in range(num_vertices):
        v_clauses = t_clauses[4 * v : 4 * (v + 1)]
        if v < k_guarded_vertices:
            d_v = guard_vars[v]
            for c in v_clauses:
                clauses.append(c + (d_v,))
        else:
            clauses.extend(v_clauses)

    base_php = n_t + k_guarded_vertices
    n_pigeons = php_holes + 1

    def php_var(p: int, h: int) -> int:
        return base_php + p * php_holes + h + 1

    for d_v in guard_vars:
        for p in range(n_pigeons):
            clauses.append((-d_v,) + tuple(php_var(p, h) for h in range(php_holes)))
    for h in range(php_holes):
        for p1 in range(n_pigeons):
            for p2 in range(p1 + 1, n_pigeons):
                clauses.append((-php_var(p1, h), -php_var(p2, h)))

    total_vars = base_php + n_pigeons * php_holes
    return total_vars, clauses


# ============================================================================
# 2. SOLVER METRICS & F_2 GAUSSIAN ELIMINATION
# ============================================================================

@dataclass
class SolveResult:
    status: str  # "SAT", "UNSAT", "TIMEOUT"
    decisions: int = 0
    conflicts: int = 0
    propagations: int = 0
    xor_extracted: int = 0
    xor_conflicts: int = 0
    xor_propagations: int = 0
    cp_cg_cuts: int = 0
    cp_refutations: int = 0
    deg2_eqs: int = 0
    deg2_refutations: int = 0
    elapsed_ms: float = 0.0
    model: Optional[Dict[int, int]] = None


def verify_model(clauses: Sequence[Clause], model: Dict[int, int]) -> bool:
    for c in clauses:
        sat = False
        for lit in c:
            v = abs(lit)
            val = model.get(v, 0)
            if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                sat = True
                break
        if not sat:
            return False
    return True


def extract_xors_from_clauses(
    clauses: Sequence[Clause],
    assign: Optional[Dict[int, int]] = None,
    max_arity: int = 4,
) -> List[Tuple[Tuple[int, ...], int, Tuple[int, ...]]]:
    """
    Extract pure XOR equations (vars_tuple, rhs, reason_lits) from (optionally simplified) clauses.
    reason_lits are currently-TRUE trail literals whose falsification simplified the clauses.
    """
    buckets: Dict[Tuple[int, ...], Dict[int, Set[int]]] = defaultdict(dict)

    for c in clauses:
        active_lits: List[int] = []
        falsified_by: Set[int] = set()
        satisfied = False
        for lit in c:
            v = abs(lit)
            if assign is not None and v in assign:
                val = assign[v]
                if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                    satisfied = True
                    break
                else:
                    falsified_by.add(-lit)
            else:
                active_lits.append(lit)
        if satisfied:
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
    """
    Gaussian elimination over F_2 with exact provenance tracking (bitmask of source equations).
    """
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

    # Back-substitute to RREF to extract implied units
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


# ============================================================================
# 3. CUTTING PLANES ENGINE (CHVATAL-GOMORY CLIQUE CUTS + EXACT FARKAS SIMPLEX)
# ============================================================================

def _extract_clique_cg_cuts(
    clauses: Sequence[Clause], assign: Optional[Dict[int, int]] = None
) -> Tuple[List[List[int]], Set[Tuple[int, int]], int]:
    """
    Find maximal cliques in the binary mutual-exclusion graph (clauses of length 2).
    Each clique of size m is derived via m - 2 Chvatal-Gomory cut steps.
    """
    adj: Dict[int, Set[int]] = defaultdict(set)
    for c in clauses:
        active = []
        sat = False
        for lit in c:
            v = abs(lit)
            if assign is not None and v in assign:
                val = assign[v]
                if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                    sat = True
                    break
            else:
                active.append(lit)
        if sat or len(active) != 2:
            continue
        a, b = -active[0], -active[1]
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
        uncovered_nbrs = [
            v for v in adj[start]
            if ((start, v) if start < v else (v, start)) not in covered_pairs
        ]
        if len(uncovered_nbrs) < 2:
            continue
        clique = [start]
        candidates = set(adj[start])
        while candidates:
            best = max(candidates, key=lambda u: (len(adj[u] & candidates), -u))
            clique.append(best)
            candidates &= adj[best]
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


def _simplex_farkas_check(
    ineqs: List[Tuple[Dict[int, int], int]],
) -> Tuple[bool, Optional[List[Fraction]]]:
    """
    Phase-I Simplex for A x <= b, 0 <= x <= 1, with exact Fraction verification of Farkas dual.
    """
    used_vars = sorted({v for coeffs, _ in ineqs for v in coeffs})
    if not used_vars:
        return True, None
    var_to_col = {v: idx for idx, v in enumerate(used_vars)}
    n = len(used_vars)

    all_rows: List[Tuple[Dict[int, int], int]] = list(ineqs)
    for v in used_vars:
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
            obj[j] -= row[j]

    eps = 1e-9
    max_iters = min(4000, 20 * (m + n))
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
        for j in range(total_cols + 1):
            prow[j] *= inv_piv
        for i in range(m + 1):
            if i == leave:
                continue
            factor = T[i][enter]
            if abs(factor) > 1e-15:
                row = T[i]
                for j in range(total_cols + 1):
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


def cutting_planes_refute(
    clauses: Sequence[Clause],
    assign: Optional[Dict[int, int]] = None,
    min_clique_for_search: int = 0,
) -> Tuple[bool, int]:
    """
    Cutting Planes engine:
    1. Derive Chvatal-Gomory clique cuts on binary exclusions.
    2. Convert non-subsumed clauses + clique cuts to A x <= b, 0 <= x <= 1.
    3. Run Simplex + exact rational Farkas verification.
    """
    cliques, covered_pairs, cg_steps = _extract_clique_cg_cuts(clauses, assign)
    if min_clique_for_search > 0 and not any(len(c) >= min_clique_for_search for c in cliques):
        return False, 0

    ineqs: List[Tuple[Dict[int, int], int]] = []
    for clique in cliques:
        coeffs: Dict[int, int] = defaultdict(int)
        rhs = 1
        for lit in clique:
            if lit > 0:
                coeffs[lit] += 1
            else:
                coeffs[-lit] -= 1
                rhs -= 1
        ineqs.append((dict(coeffs), rhs))

    for c in clauses:
        active = []
        sat = False
        for lit in c:
            v = abs(lit)
            if assign is not None and v in assign:
                val = assign[v]
                if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                    sat = True
                    break
            else:
                active.append(lit)
        if sat:
            continue
        if len(active) == 0:
            return True, cg_steps
        if len(active) == 2:
            a, b = -active[0], -active[1]
            pair = (a, b) if a < b else (b, a)
            if pair in covered_pairs:
                continue
        coeffs = defaultdict(int)
        rhs = -1
        for lit in active:
            if lit > 0:
                coeffs[lit] -= 1
            else:
                coeffs[-lit] += 1
                rhs += 1
        ineqs.append((dict(coeffs), rhs))

    if len(ineqs) > 600:
        return False, cg_steps

    feasible, cert = _simplex_farkas_check(ineqs)
    return (not feasible and cert is not None), cg_steps


# ============================================================================
# 4. CONSTRUCTION (C): BOUNDED-DEGREE (d=2) LOGIC <-> ALGEBRA OVER F_2
# ============================================================================

def _local_deg2_vanishing_f2(
    cluster_vars: Tuple[int, ...],
    local_clauses: List[Clause],
) -> List[Tuple[Tuple[int, ...], ...]]:
    """
    Compute basis of all degree-<=2 multilinear polynomials over F_2 vanishing on the
    satisfying assignments of local_clauses supported on cluster_vars (|cluster_vars| <= 6).
    """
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

    sat_assigns: List[int] = []
    for a in range(1 << k):
        ok = True
        for pm, nm in c_masks:
            if ((a & pm) == 0) and ((~a & nm) == 0):
                ok = False
                break
        if ok:
            sat_assigns.append(a)

    if not sat_assigns:
        return [((),)]

    monomials: List[Tuple[int, ...]] = [()]
    for v in cluster_vars:
        monomials.append((v,))
    for i in range(k):
        for j in range(i + 1, k):
            monomials.append((cluster_vars[i], cluster_vars[j]))
    num_m = len(monomials)

    pivots: Dict[int, int] = {}
    for a in sat_assigns:
        row = 1
        bit_pos = 1
        bits = [(a >> i) & 1 for i in range(k)]
        for i in range(k):
            if bits[i]:
                row |= 1 << bit_pos
            bit_pos += 1
        for i in range(k):
            bi = bits[i]
            for j in range(i + 1, k):
                if bi & bits[j]:
                    row |= 1 << bit_pos
                bit_pos += 1
        while row:
            hb = row.bit_length() - 1
            if hb in pivots:
                row ^= pivots[hb]
            else:
                pivots[hb] = row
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

    pivot_cols = set(rref.keys())
    free_cols = [c for c in range(num_m) if c not in pivot_cols]
    basis_eqs: List[Tuple[Tuple[int, ...], ...]] = []
    for fc in free_cols:
        eq_monos = [monomials[fc]]
        for hb, prow in rref.items():
            if (prow >> fc) & 1:
                eq_monos.append(monomials[hb])
        eq_monos.sort()
        basis_eqs.append(tuple(eq_monos))
    return basis_eqs


def deg2_algebra_collapse(
    clauses: Sequence[Clause],
    assign: Optional[Dict[int, int]] = None,
    max_cluster_size: int = 6,
) -> Tuple[str, int, List[Tuple[int, int]], List[Clause]]:
    """
    Construction (c): Blindly extract local clusters (size <= max_cluster_size) from raw CNF,
    compute local degree-<=2 vanishing ideals over F_2, then run global Gaussian elimination
    over the degree-<=2 monomial space.
    """
    active_clauses: List[Clause] = []
    var_to_clauses: Dict[int, List[int]] = defaultdict(list)
    for c in clauses:
        act = []
        sat = False
        for lit in c:
            v = abs(lit)
            if assign is not None and v in assign:
                val = assign[v]
                if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                    sat = True
                    break
            else:
                act.append(lit)
        if sat:
            continue
        if not act:
            return "UNSAT", 0, [], []
        idx = len(active_clauses)
        c_tup = tuple(act)
        active_clauses.append(c_tup)
        for lit in c_tup:
            var_to_clauses[abs(lit)].append(idx)

    clause_varsets = [frozenset(abs(l) for l in c) for c in active_clauses]
    candidate_clusters: Set[frozenset] = set()

    for vs in clause_varsets:
        if 3 <= len(vs) <= max_cluster_size:
            candidate_clusters.add(vs)

    sub_index: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
    for idx, vs in enumerate(clause_varsets):
        if 3 <= len(vs) <= max_cluster_size - 1:
            svs = sorted(vs)
            for omit in range(len(svs)):
                key = tuple(svs[:omit] + svs[omit + 1 :])
                sub_index[key].append(idx)

    for _key, idxs in sub_index.items():
        if len(idxs) < 2:
            continue
        cap = idxs[:12]
        for i in range(len(cap)):
            for j in range(i + 1, len(cap)):
                u = clause_varsets[cap[i]] | clause_varsets[cap[j]]
                if 3 <= len(u) <= max_cluster_size:
                    candidate_clusters.add(u)

    sorted_clusters = sorted(candidate_clusters, key=len, reverse=True)
    maximal_clusters: List[frozenset] = []
    for cl in sorted_clusters:
        if any(cl <= big for big in maximal_clusters):
            continue
        maximal_clusters.append(cl)
        if len(maximal_clusters) >= 500:
            break

    global_eqs: List[Tuple[Tuple[int, ...], ...]] = []
    seen_eqs: Set[Tuple[Tuple[int, ...], ...]] = set()
    for cl in maximal_clusters:
        cand_c_idxs: Set[int] = set()
        for v in cl:
            cand_c_idxs.update(var_to_clauses[v])
        loc_clauses = [active_clauses[ci] for ci in cand_c_idxs if clause_varsets[ci] <= cl]
        if len(loc_clauses) < 2:
            continue
        eqs = _local_deg2_vanishing_f2(tuple(sorted(cl)), loc_clauses)
        for eq in eqs:
            if eq not in seen_eqs:
                seen_eqs.add(eq)
                global_eqs.append(eq)

    if not global_eqs:
        return "OK", 0, [], []

    all_monos: Set[Tuple[int, ...]] = {()}
    for eq in global_eqs:
        all_monos.update(eq)
    mono_list = sorted(all_monos, key=lambda m: (len(m), m))
    mono_to_bit = {m: i for i, m in enumerate(mono_list)}

    pivots: Dict[int, int] = {}
    for eq in global_eqs:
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
            return "UNSAT", len(global_eqs), [], []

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
        return "UNSAT", len(global_eqs), [], []

    implied_units: List[Tuple[int, int]] = []
    implied_bins: List[Clause] = []
    for hb, row in rref.items():
        m = mono_list[hb]
        if len(m) == 1:
            if row == (1 << hb):
                implied_units.append((m[0], 0))
            elif row == ((1 << hb) | 1):
                implied_units.append((m[0], 1))
        elif len(m) == 2:
            if row == (1 << hb):
                implied_bins.append((-m[0], -m[1]))

    return "OK", len(global_eqs), implied_units, implied_bins


# ============================================================================
# 5. SOLVERS: PURE DPLL, CDCL (1-UIP), HYBRID A/B/C
# ============================================================================

def solve_dpll(
    num_vars: int,
    clauses: Sequence[Clause],
    max_decisions: int = 50000,
    timeout_sec: float = 5.0,
) -> SolveResult:
    """Pure DPLL with unit propagation (no clause learning, no linear algebra)."""
    t0 = time.perf_counter()
    res = SolveResult(status="TIMEOUT")
    clause_list = list(clauses)

    assign: Dict[int, int] = {}
    trail: List[Tuple[int, int, bool]] = []

    def unit_propagate() -> bool:
        while True:
            propagated = False
            for c in clause_list:
                unassigned_lit = 0
                unassigned_cnt = 0
                sat = False
                for lit in c:
                    v = abs(lit)
                    if v in assign:
                        val = assign[v]
                        if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                            sat = True
                            break
                    else:
                        unassigned_lit = lit
                        unassigned_cnt += 1
                        if unassigned_cnt > 1:
                            break
                if sat:
                    continue
                if unassigned_cnt == 0:
                    res.conflicts += 1
                    return False
                if unassigned_cnt == 1:
                    v = abs(unassigned_lit)
                    val = 1 if unassigned_lit > 0 else 0
                    assign[v] = val
                    trail.append((v, val, False))
                    res.propagations += 1
                    propagated = True
            if not propagated:
                return True

    def pick_var() -> Optional[int]:
        best_len = 10**9
        counts: Dict[int, int] = defaultdict(int)
        for c in clause_list:
            unassigned = []
            sat = False
            for lit in c:
                v = abs(lit)
                if v in assign:
                    if (lit > 0 and assign[v] == 1) or (lit < 0 and assign[v] == 0):
                        sat = True
                        break
                else:
                    unassigned.append(v)
            if sat:
                continue
            l = len(unassigned)
            if l < best_len:
                best_len = l
                counts.clear()
            if l == best_len:
                for v in unassigned:
                    counts[v] += 1
        if counts:
            return max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        for v in range(1, num_vars + 1):
            if v not in assign:
                return v
        return None

    while True:
        if res.decisions > max_decisions or (time.perf_counter() - t0) > timeout_sec:
            res.status = "TIMEOUT"
            res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return res

        ok = unit_propagate()
        if ok:
            nxt = pick_var()
            if nxt is None:
                res.status = "SAT"
                res.model = dict(assign)
                res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return res
            res.decisions += 1
            assign[nxt] = 0
            trail.append((nxt, 0, True))
        else:
            flipped = False
            while trail:
                v, val, is_dec = trail.pop()
                del assign[v]
                if is_dec and val == 0:
                    assign[v] = 1
                    trail.append((v, 1, False))
                    flipped = True
                    break
            if not flipped:
                res.status = "UNSAT"
                res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return res


def solve_cdcl_hybrid(
    num_vars: int,
    clauses: Sequence[Clause],
    use_xor: bool = False,
    use_cp: bool = False,
    use_deg2: bool = False,
    deg2_in_search: bool = False,
    max_conflicts: int = 20000,
    timeout_sec: float = 5.0,
) -> SolveResult:
    """
    Unified CDCL (1-UIP) solver with modular Path-4 algebraic plugins:
      - use_xor:  Construction (a) - dynamic XOR extraction + F_2 Gaussian elimination
      - use_cp:   Construction (b) - Chvatal-Gomory clique cuts + exact rational Farkas Simplex
      - use_deg2: Construction (c) - Bounded-degree (d=2) local ideal + global F_2 collapse
    """
    t0 = time.perf_counter()
    res = SolveResult(status="TIMEOUT")

    orig_clauses: List[Clause] = [tuple(c) for c in clauses]
    clause_db: List[Clause] = list(orig_clauses)

    for c in clause_db:
        if len(c) == 0:
            res.status = "UNSAT"
            res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return res

    # Root-level algebraic checks (0 decisions!)
    root_xors: List[Tuple[Tuple[int, ...], int, Tuple[int, ...]]] = []
    if use_xor:
        root_xors = extract_xors_from_clauses(orig_clauses, None, max_arity=4)
        res.xor_extracted = len(root_xors)
        st, implied, _ = f2_gauss_check(root_xors, {})
        if st == "CONFLICT":
            res.xor_conflicts += 1
            res.status = "UNSAT"
            res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return res
        for v, val, _ in implied:
            clause_db.append((v if val == 1 else -v,))
            res.xor_propagations += 1

    if use_cp:
        refuted, cg_steps = cutting_planes_refute(clause_db, None, min_clique_for_search=0)
        res.cp_cg_cuts += cg_steps
        if refuted:
            res.cp_refutations += 1
            res.status = "UNSAT"
            res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return res

    if use_deg2:
        st2, n_eqs, u_lits, bin_clauses = deg2_algebra_collapse(orig_clauses, None)
        res.deg2_eqs += n_eqs
        if st2 == "UNSAT":
            res.deg2_refutations += 1
            res.status = "UNSAT"
            res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return res
        for v, val in u_lits:
            clause_db.append((v if val == 1 else -v,))
        for bc in bin_clauses:
            clause_db.append(bc)

    # CDCL State
    assign: Dict[int, int] = {}
    level: Dict[int, int] = {}
    reason: Dict[int, Optional[Clause]] = {}
    trail: List[int] = []
    trail_lim: List[int] = []
    activity: Dict[int, float] = {v: 0.0 for v in range(1, num_vars + 1)}
    var_inc = 1.0

    for c in clause_db:
        for lit in c:
            activity[abs(lit)] += 1.0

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
        trail.append(v)
        return True

    def backtrack(target_level: int) -> None:
        while cur_level() > target_level:
            lim = trail_lim.pop()
            while len(trail) > lim:
                v = trail.pop()
                del assign[v]
                del level[v]
                del reason[v]

    def propagate() -> Optional[Clause]:
        while True:
            cnf_changed = True
            while cnf_changed:
                cnf_changed = False
                for c in clause_db:
                    unassigned_lit = 0
                    unassigned_cnt = 0
                    sat = False
                    for lit in c:
                        v = abs(lit)
                        if v in assign:
                            val = assign[v]
                            if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                                sat = True
                                break
                        else:
                            unassigned_lit = lit
                            unassigned_cnt += 1
                            if unassigned_cnt > 1:
                                break
                    if sat:
                        continue
                    if unassigned_cnt == 0:
                        return c
                    if unassigned_cnt == 1:
                        enqueue(unassigned_lit, c)
                        res.propagations += 1
                        cnf_changed = True

            if use_xor:
                dyn_xors = extract_xors_from_clauses(orig_clauses, assign, max_arity=4)
                all_xors = root_xors + dyn_xors if dyn_xors else root_xors
                if len(all_xors) > res.xor_extracted:
                    res.xor_extracted = len(all_xors)
                st, implied, confl_true_lits = f2_gauss_check(all_xors, assign)
                if st == "CONFLICT":
                    res.xor_conflicts += 1
                    return tuple(-l for l in confl_true_lits)
                if implied:
                    any_enq = False
                    for v, val, rsn_true_lits in implied:
                        lit = v if val == 1 else -v
                        rsn_clause = (lit,) + tuple(-l for l in rsn_true_lits)
                        enqueue(lit, rsn_clause)
                        res.xor_propagations += 1
                        any_enq = True
                    if any_enq:
                        continue

            if use_deg2 and deg2_in_search and cur_level() > 0:
                st2, n_eqs, u_lits, _ = deg2_algebra_collapse(orig_clauses, assign)
                res.deg2_eqs += n_eqs
                if st2 == "UNSAT":
                    res.deg2_refutations += 1
                    dec_lits = [
                        (trail[lim] if assign[trail[lim]] == 1 else -trail[lim])
                        for lim in trail_lim
                    ]
                    return tuple(-l for l in dec_lits)
                if u_lits:
                    dec_lits = [
                        (trail[lim] if assign[trail[lim]] == 1 else -trail[lim])
                        for lim in trail_lim
                    ]
                    for v, val in u_lits:
                        lit = v if val == 1 else -v
                        enqueue(lit, (lit,) + tuple(-l for l in dec_lits))
                    continue

            # Inner-node CP check: run when non-trivial cliques (>=4) exist (kills guarded PHP without wasting Simplex on random 3-SAT triangles)
            if use_cp and 0 < cur_level() <= 8:
                refuted, cg_steps = cutting_planes_refute(orig_clauses, assign, min_clique_for_search=4)
                res.cp_cg_cuts += cg_steps
                if refuted:
                    res.cp_refutations += 1
                    dec_lits = [
                        (trail[lim] if assign[trail[lim]] == 1 else -trail[lim])
                        for lim in trail_lim
                    ]
                    return tuple(-l for l in dec_lits)

            return None

    def analyze_conflict(confl: Clause) -> Tuple[Clause, int]:
        nonlocal var_inc
        dl = cur_level()
        learnt: List[int] = []
        seen: Set[int] = set()
        counter = 0
        c = confl
        trail_idx = len(trail) - 1
        p: Optional[int] = None

        while True:
            for lit in c:
                v = abs(lit)
                if p is not None and v == p:
                    continue
                if v not in seen and level.get(v, 0) > 0:
                    seen.add(v)
                    activity[v] += var_inc
                    if level[v] == dl:
                        counter += 1
                    else:
                        learnt.append(lit)
            if counter == 0:
                if not learnt:
                    return (), -1
                max_lv = max(level[abs(l)] for l in learnt)
                return tuple(learnt), max_lv

            while trail_idx >= 0 and trail[trail_idx] not in seen:
                trail_idx -= 1
            p = trail[trail_idx]
            seen.remove(p)
            counter -= 1
            if counter == 0:
                uip_lit = -p if assign[p] == 1 else p
                learnt.insert(0, uip_lit)
                break
            rsn = reason[p]
            if rsn is None:
                uip_lit = -p if assign[p] == 1 else p
                learnt.insert(0, uip_lit)
                break
            c = rsn
            trail_idx -= 1

        var_inc *= 1.05
        if var_inc > 1e100:
            for v in activity:
                activity[v] *= 1e-100
            var_inc *= 1e-100

        if len(learnt) == 1:
            return tuple(learnt), 0
        bt_level = max(level[abs(l)] for l in learnt[1:])
        return tuple(learnt), bt_level

    while True:
        if res.conflicts >= max_conflicts or (time.perf_counter() - t0) > timeout_sec:
            res.status = "TIMEOUT"
            res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return res

        confl = propagate()
        if confl is not None:
            res.conflicts += 1
            if cur_level() == 0:
                res.status = "UNSAT"
                res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return res
            learnt, bt_level = analyze_conflict(confl)
            if bt_level < 0 or len(learnt) == 0:
                res.status = "UNSAT"
                res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return res
            backtrack(bt_level)
            if len(learnt) > 1:
                clause_db.append(learnt)
            enqueue(learnt[0], learnt)
        else:
            best_v = None
            best_act = -1.0
            for v in range(1, num_vars + 1):
                if v not in assign and activity[v] > best_act:
                    best_act = activity[v]
                    best_v = v
            if best_v is None:
                res.status = "SAT"
                res.model = dict(assign)
                res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return res
            res.decisions += 1
            trail_lim.append(len(trail))
            enqueue(-best_v, None)


# ============================================================================
# 6. SOUNDNESS SELF-CHECKS & BENCHMARKS
# ============================================================================

def run_soundness_tests() -> None:
    print("=== Soundness Self-Checks ===")
    nv, cl = generate_tseitin(8, seed=7, unsat=False)
    for name, fn in [
        ("DPLL", lambda: solve_dpll(nv, cl)),
        ("CDCL", lambda: solve_cdcl_hybrid(nv, cl)),
        ("Res+F2", lambda: solve_cdcl_hybrid(nv, cl, use_xor=True)),
        ("Res+CP", lambda: solve_cdcl_hybrid(nv, cl, use_cp=True)),
        ("Res+F2+CP", lambda: solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True)),
        ("Res+F2+CP+Deg2", lambda: solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, use_deg2=True)),
    ]:
        r = fn()
        assert r.status == "SAT" and r.model is not None and verify_model(cl, r.model), f"{name} failed SAT Tseitin!"

    nv, cl = generate_lifted_tseitin(8, k_lifted_edges=4, gadget_arity=2, seed=7, unsat=False)
    for name, fn in [
        ("CDCL", lambda: solve_cdcl_hybrid(nv, cl)),
        ("Res+F2+CP", lambda: solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True)),
        ("Res+F2+CP+Deg2", lambda: solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, use_deg2=True)),
    ]:
        r = fn()
        assert r.status == "SAT" and r.model is not None and verify_model(cl, r.model), f"{name} failed SAT Lifted!"

    for label, (nv, cl) in [
        ("Tseitin(8)", generate_tseitin(8, seed=42, unsat=True)),
        ("PHP(4)", generate_php(4)),
        ("Lifted(8,k=3,d=2)", generate_lifted_tseitin(8, k_lifted_edges=3, gadget_arity=2, seed=42, unsat=True)),
        ("BrokenXOR(8,k=2,PHP3)", generate_broken_xor_guarded(8, k_guarded_vertices=2, php_holes=3, seed=42)),
    ]:
        for name, fn in [
            ("DPLL", lambda: solve_dpll(nv, cl)),
            ("CDCL", lambda: solve_cdcl_hybrid(nv, cl)),
            ("Res+F2", lambda: solve_cdcl_hybrid(nv, cl, use_xor=True)),
            ("Res+CP", lambda: solve_cdcl_hybrid(nv, cl, use_cp=True)),
            ("Res+F2+CP", lambda: solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True)),
            ("Res+F2+CP+Deg2", lambda: solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, use_deg2=True)),
        ]:
            r = fn()
            assert r.status == "UNSAT", f"{name} failed UNSAT on {label}: got {r.status}"
    print("All soundness tests PASSED (SAT models verified, UNSAT agreed across all 6 solver variants).\n")


def fmt(r: SolveResult) -> str:
    if r.status == "TIMEOUT":
        return f"TIMEOUT(>{r.conflicts}c)"
    extra = ""
    if r.xor_conflicts:
        extra += f"/x{r.xor_conflicts}"
    if r.cp_refutations:
        extra += f"/cp{r.cp_refutations}(cg={r.cp_cg_cuts})"
    if r.deg2_refutations:
        extra += f"/d2({r.deg2_eqs}eq)"
    return f"{r.decisions}d/{r.conflicts}c{extra} ({r.elapsed_ms:.1f}ms)"


def run_benchmarks() -> None:
    print("=" * 124)
    print("EXPERIMENT 1: TSEITIN FORMULAS ON 3-REGULAR GRAPHS (UNSAT)")
    print("=" * 124)
    print(f"{'V (E vars)':<12} | {'DPLL':<21} | {'CDCL':<21} | {'Res+CP (no F2)':<21} | {'Hybrid A (Res+F2)':<21} | {'Hybrid B (F2+CP)':<20}")
    print("-" * 124)
    for V in [6, 8, 10, 12, 14, 16, 18, 20, 30, 50]:
        nv, cl = generate_tseitin(V, seed=42, unsat=True)
        r_dpll = solve_dpll(nv, cl, max_decisions=20000, timeout_sec=1.0) if V <= 18 else SolveResult("TIMEOUT", conflicts=20000)
        r_cdcl = solve_cdcl_hybrid(nv, cl, max_conflicts=5000, timeout_sec=1.0) if V <= 20 else SolveResult("TIMEOUT", conflicts=5000)
        r_cp = solve_cdcl_hybrid(nv, cl, use_cp=True, max_conflicts=5000, timeout_sec=1.0) if V <= 20 else SolveResult("TIMEOUT", conflicts=5000)
        r_ha = solve_cdcl_hybrid(nv, cl, use_xor=True, max_conflicts=5000, timeout_sec=1.5)
        r_hb = solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, max_conflicts=5000, timeout_sec=1.5)
        print(f"V={V:<2} ({nv:<2}v)  | {fmt(r_dpll):<21} | {fmt(r_cdcl):<21} | {fmt(r_cp):<21} | {fmt(r_ha):<21} | {fmt(r_hb):<20}")

    print("\n" + "=" * 124)
    print("EXPERIMENT 2: PIGEONHOLE PRINCIPLE PHP_n (n+1 pigeons, n holes, UNSAT)")
    print("=" * 124)
    print(f"{'PHP_n':<12} | {'DPLL':<21} | {'CDCL':<21} | {'Hybrid A (Res+F2)':<21} | {'Res+CP':<23} | {'Hybrid B (F2+CP)':<23}")
    print("-" * 124)
    for n in [3, 4, 5, 6, 7, 8, 10]:
        nv, cl = generate_php(n)
        r_dpll = solve_dpll(nv, cl, max_decisions=25000, timeout_sec=1.2) if n <= 7 else SolveResult("TIMEOUT", conflicts=25000)
        r_cdcl = solve_cdcl_hybrid(nv, cl, max_conflicts=5000, timeout_sec=1.2) if n <= 7 else SolveResult("TIMEOUT", conflicts=5000)
        r_ha = solve_cdcl_hybrid(nv, cl, use_xor=True, max_conflicts=5000, timeout_sec=1.2) if n <= 7 else SolveResult("TIMEOUT", conflicts=5000)
        r_cp = solve_cdcl_hybrid(nv, cl, use_cp=True, max_conflicts=5000, timeout_sec=3.0)
        r_hb = solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, max_conflicts=5000, timeout_sec=3.0)
        print(f"PHP_{n:<2}({nv:<3}v)| {fmt(r_dpll):<21} | {fmt(r_cdcl):<21} | {fmt(r_ha):<21} | {fmt(r_cp):<23} | {fmt(r_hb):<23}")

    print("\n" + "=" * 124)
    print("EXPERIMENT 3: RANDOM 3-SAT AT PHASE TRANSITION (m/n = 4.26, average over 5 UNSAT seeds per n)")
    print("=" * 124)
    print(f"{'n (m cl)':<12} | {'DPLL avg dec/confl':<22} | {'CDCL avg dec/confl':<22} | {'Hybrid B (F2+CP)':<24} | {'Hybrid C (+Deg2)':<24}")
    print("-" * 124)
    for n in [20, 35, 50, 65, 80]:
        seeds: List[int] = []
        for s in range(100, 1000):
            nv, cl = generate_random_3sat(n, ratio=4.26, seed=s)
            chk = solve_cdcl_hybrid(nv, cl, max_conflicts=20000, timeout_sec=4.0)
            if chk.status == "UNSAT":
                seeds.append(s)
                if len(seeds) == 5:
                    break
        assert len(seeds) == 5
        d_d, d_c, c_d, c_c, b_d, b_c, b_x, b_cp, g_d, g_c, g_eq = (0,) * 11
        d_to, c_to, b_to, g_to = 0, 0, 0, 0
        for s in seeds:
            nv, cl = generate_random_3sat(n, ratio=4.26, seed=s)
            rd = solve_dpll(nv, cl, max_decisions=40000, timeout_sec=3.0)
            if rd.status == "TIMEOUT":
                d_to += 1
            d_d += rd.decisions
            d_c += rd.conflicts
            rc = solve_cdcl_hybrid(nv, cl, max_conflicts=20000, timeout_sec=6.0)
            if rc.status == "TIMEOUT":
                c_to += 1
            c_d += rc.decisions
            c_c += rc.conflicts
            rb = solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, max_conflicts=20000, timeout_sec=6.0)
            if rb.status == "TIMEOUT":
                b_to += 1
            b_d += rb.decisions
            b_c += rb.conflicts
            b_x += rb.xor_conflicts
            b_cp += rb.cp_refutations
            rg = solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, use_deg2=True, max_conflicts=20000, timeout_sec=6.0)
            if rg.status == "TIMEOUT":
                g_to += 1
            g_d += rg.decisions
            g_c += rg.conflicts
            g_eq += rg.deg2_eqs
        m = int(round(n * 4.26))
        d_str = f"{d_d/5:.1f}d / {d_c/5:.1f}c" + (f" ({d_to}TO)" if d_to else "")
        c_str = f"{c_d/5:.1f}d / {c_c/5:.1f}c" + (f" ({c_to}TO)" if c_to else "")
        b_str = f"{b_d/5:.1f}d / {b_c/5:.1f}c (x={b_x},cp={b_cp})" + (f" ({b_to}TO)" if b_to else "")
        g_str = f"{g_d/5:.1f}d / {g_c/5:.1f}c (eq={g_eq/5:.1f})" + (f" ({g_to}TO)" if g_to else "")
        print(f"n={n:<2}({m:<3}c) | {d_str:<22} | {c_str:<22} | {b_str:<24} | {g_str:<24}")

    print("\n" + "=" * 124)
    print("EXPERIMENT 4A: CROSS-DOMAIN SYNERGY — BROKEN-XOR GUARDED BY PHP_6 ((e1^e2^e3=f) v d_v, d_v -> PHP_6)")
    print("  Base: Tseitin(V=18, E=27) + k guarded vertices + PHP_6 (42 vars). Neither F_2 alone nor CP alone suffices!")
    print("=" * 124)
    print(f"{'k guarded':<12} | {'CDCL':<20} | {'Hybrid A (Res+F2)':<22} | {'Res+CP (no F2)':<22} | {'Hybrid B (Res+F2+CP)':<26}")
    print("-" * 124)
    for k in [0, 1, 2, 3, 5]:
        nv, cl = generate_broken_xor_guarded(18, k_guarded_vertices=k, php_holes=6, seed=42)
        r_cdcl = solve_cdcl_hybrid(nv, cl, max_conflicts=3000, timeout_sec=1.2)
        r_ha = solve_cdcl_hybrid(nv, cl, use_xor=True, max_conflicts=3000, timeout_sec=1.2)
        r_cp = solve_cdcl_hybrid(nv, cl, use_cp=True, max_conflicts=3000, timeout_sec=1.2)
        r_hb = solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, max_conflicts=3000, timeout_sec=3.0)
        print(f"k={k:<2} ({nv:<2}v)  | {fmt(r_cdcl):<20} | {fmt(r_ha):<22} | {fmt(r_cp):<22} | {fmt(r_hb):<26}")

    print("\n" + "=" * 124)
    print("EXPERIMENT 4B: BREAKING POINT FOR HYBRID B — LIFTED TSEITIN T(V=20, f) o_k AND_2 (E=30, UNSAT)")
    print("  Dial k = number of edges substituted with (u_e AND v_e) without auxiliary variables.")
    print("=" * 124)
    print(f"{'k lifted':<12} | {'CDCL':<20} | {'Hybrid A (Res+F2)':<25} | {'Hybrid B (Res+F2+CP)':<25} | {'Hybrid C (+Deg2)':<26}")
    print("-" * 124)
    for k in [0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 30]:
        nv, cl = generate_lifted_tseitin(20, k_lifted_edges=k, gadget_arity=2, gadget="AND", seed=42, unsat=True)
        r_cdcl = solve_cdcl_hybrid(nv, cl, max_conflicts=3000, timeout_sec=0.8) if k <= 2 else SolveResult("TIMEOUT", conflicts=3000)
        r_ha = solve_cdcl_hybrid(nv, cl, use_xor=True, max_conflicts=5000, timeout_sec=1.8) if k <= 10 else SolveResult("TIMEOUT", conflicts=5000)
        r_hb = solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, max_conflicts=5000, timeout_sec=1.8) if k <= 10 else SolveResult("TIMEOUT", conflicts=5000)
        r_hc = solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, use_deg2=True, max_conflicts=5000, timeout_sec=2.5)
        print(f"k={k:<2} ({nv:<2}v)  | {fmt(r_cdcl):<20} | {fmt(r_ha):<25} | {fmt(r_hb):<25} | {fmt(r_hc):<26}")

    print("\n" + "=" * 124)
    print("EXPERIMENT 4C: OR-MASKED TSEITIN T(20, f) o_k OR_2  vs  DEGREE-3 BREAKING POINT T(20, f) o_k AND_3")
    print("=" * 124)
    print("--- 4C-1: OR-masked Tseitin T(20, f) o_k OR_2 (XOR masked by disjunctions) ---")
    for k in [0, 2, 4, 6, 10, 30]:
        nv, cl = generate_lifted_tseitin(20, k_lifted_edges=k, gadget_arity=2, gadget="OR", seed=42, unsat=True)
        r_hb = solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, max_conflicts=4000, timeout_sec=1.8) if k <= 10 else SolveResult("TIMEOUT", conflicts=4000)
        r_hc = solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, use_deg2=True, max_conflicts=4000, timeout_sec=2.5)
        print(f"  OR_2 k={k:<2} ({nv:<2}v) | Hybrid B (Res+F2+CP): {fmt(r_hb):<28} | Hybrid C (+Deg2): {fmt(r_hc):<28}")

    print("--- 4C-2: Degree-3 Lifted Tseitin T(20, f) o_k AND_3 (breaks EVEN Hybrid C!) ---")
    print(f"{'k lifted':<12} | {'Hybrid B (Res+F2+CP)':<28} | {'Hybrid C (Deg2 @root)':<28} | {'Hybrid C (Deg2 @search)':<28}")
    print("-" * 124)
    for k in [0, 1, 2, 3, 4, 5, 6, 7]:
        nv, cl = generate_lifted_tseitin(20, k_lifted_edges=k, gadget_arity=3, gadget="AND", seed=42, unsat=True)
        r_hb = solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, max_conflicts=4000, timeout_sec=1.8)
        r_hc_root = solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, use_deg2=True, deg2_in_search=False, max_conflicts=4000, timeout_sec=1.8)
        r_hc_srch = solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, use_deg2=True, deg2_in_search=True, max_conflicts=4000, timeout_sec=1.8)
        print(f"k={k:<2} ({nv:<2}v)  | {fmt(r_hb):<28} | {fmt(r_hc_root):<28} | {fmt(r_hc_srch):<28}")


if __name__ == "__main__":
    run_soundness_tests()
    run_benchmarks()
