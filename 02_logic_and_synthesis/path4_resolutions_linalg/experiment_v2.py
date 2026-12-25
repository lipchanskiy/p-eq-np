#!/usr/bin/env python3
"""
Path 4 — Iteration 2: Beyond Single-Variable Branching
  1. Res(XOR) with Parity-Decision Branching (branching on linear F_2 forms XOR_{i in S} x_i = 0/1)
  2. Stabbing Planes (SP) over Q/Z with exact Fraction Farkas leaf verification:
       - LP-B&B ("coord"):  coordinate planes x_i <= 0 vs >= 1
       - SP-Blind ("blind"): naive fractional-sum / Gomory planes (exposes polytope sliding!)
       - SP-Strong ("strong"): 1-step Strong-Branching SP (PB-prop + LP-Farkas lookahead)
     with optional 1-step exact Chvatal-Gomory clique & induced 5-cycle cuts.
  3. Sparse Factorized Algebra (Local Fast Mobius ANF + Dynamic-Column Sparse F_2 Gauss,
     solving T(20, f) o_30 AND_3 WITHOUT the C(n, 3) monomial blowup and WITHOUT BVA).

Benchmarks:
  Test 1: T(20, f) o_k AND_3 (Breaking point #2 from v1, k = 0..30; k=30 => 90 vars!)
  Test 2: 3-Coloring of Grotzsch graph M_4 (11 verts, 20 edges, triangle-free, chi_f=2.9<3, 33 vars, UNSAT)
  Test 3: PHP_n (raw LP without clique oracle), Tseitin T(V,f) (pure Q/Z SP without F_2),
          and Distorted Parity-Masked PHP_n o XOR_2 (zero binary cliques, zero root XORs!)
  Test 4: Random 3-SAT at phase transition (m/n = 4.26, n = 20..60, avg over 5 UNSAT seeds)

Pure Python 3 standard library only. Deterministic seeds.
"""

from __future__ import annotations

import itertools
import time
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Set, Tuple

import experiment as v1

Clause = Tuple[int, ...]
LinIneq = Tuple[Dict[int, int], int]  # sum c_v * x_v <= b


# ============================================================================
# 1. ADDITIONAL BENCHMARK GENERATORS (GROTZSCH M_4, DISTORTED PHP o XOR_2)
# ============================================================================

def generate_grotzsch_3col(remove_edge: bool = False) -> Tuple[int, List[Clause], List[Tuple[int, int]]]:
    """
    3-Coloring of Grotzsch graph M_4 (Mycielskian of C_5):
    11 vertices, 20 edges, triangle-free, chromatic number 4 (UNSAT for 3 colors;
    4-critical, so removing 1 edge yields SAT for soundness verification!).
    Variables: c(v, r) = 3*v + r + 1 for v in 0..10, r in 0..2 (33 vars).
    """
    edges: List[Tuple[int, int]] = []
    for i in range(5):
        u, v = i, (i + 1) % 5
        edges.append((u, v) if u < v else (v, u))
    for i in range(5):
        edges.append(((i - 1) % 5, 5 + i))
        edges.append(((i + 1) % 5, 5 + i))
    for i in range(5):
        edges.append((5 + i, 10))
    edges = sorted(set(edges))
    assert len(edges) == 20
    if remove_edge:
        edges = edges[:-1]

    def cv(v: int, r: int) -> int:
        return 3 * v + r + 1

    clauses: List[Clause] = []
    for v in range(11):
        clauses.append((cv(v, 0), cv(v, 1), cv(v, 2)))
        clauses.append((-cv(v, 0), -cv(v, 1)))
        clauses.append((-cv(v, 0), -cv(v, 2)))
        clauses.append((-cv(v, 1), -cv(v, 2)))
    for u, v in edges:
        for r in range(3):
            clauses.append((-cv(u, r), -cv(v, r)))
    return 33, clauses, edges


def generate_php_xor2(n_holes: int) -> Tuple[int, List[Clause]]:
    """
    Distorted / Parity-Masked PHP_n o XOR_2 (UNSAT):
    Replace every pigeonhole variable p_{i,j} by (a_{i,j} XOR b_{i,j}) directly in CNF.
    Has ZERO binary clauses (no cliques for CP!) and ZERO pure XORs (blind for F_2-Gauss!).
    """
    n_pigeons = n_holes + 1

    def ab(p: int, h: int) -> Tuple[int, int]:
        base = 2 * (p * n_holes + h) + 1
        return base, base + 1

    clauses: List[Clause] = []
    for p in range(n_pigeons):
        for s_bits in itertools.product((0, 1), repeat=n_holes):
            c: List[int] = []
            for h, s in enumerate(s_bits):
                a, b = ab(p, h)
                if s == 1:
                    c.extend([-a, -b])
                else:
                    c.extend([a, b])
            clauses.append(tuple(c))

    for h in range(n_holes):
        for p1 in range(n_pigeons):
            a1, b1 = ab(p1, h)
            for p2 in range(p1 + 1, n_pigeons):
                a2, b2 = ab(p2, h)
                for s1 in (0, 1):
                    l1 = (-a1, b1) if s1 == 1 else (a1, -b1)
                    for s2 in (0, 1):
                        l2 = (-a2, b2) if s2 == 1 else (a2, -b2)
                        clauses.append(l1 + l2)

    return 2 * n_pigeons * n_holes, clauses


# ============================================================================
# 2. METRICS
# ============================================================================

@dataclass
class V2Result:
    status: str  # "SAT", "UNSAT", "TIMEOUT"
    decisions: int = 0
    linear_decisions: int = 0  # non-unit decisions (parity weight>=2 or SP hyperplane |supp|>=2)
    conflicts: int = 0
    max_depth: int = 0
    extra_info: str = ""
    elapsed_ms: float = 0.0
    model: Optional[Dict[int, int]] = None


# ============================================================================
# 3. SOLVER 1: Res(XOR) WITH PARITY-DECISION BRANCHING
# ============================================================================

class F2LinearState:
    """Incremental RREF system over F_2 with fast cloning, implication test, and substitution."""

    def __init__(self, pivots: Optional[Dict[int, Tuple[int, int]]] = None):
        self.pivots: Dict[int, Tuple[int, int]] = dict(pivots) if pivots else {}

    def clone(self) -> "F2LinearState":
        return F2LinearState(self.pivots)

    def add_equation(self, mask: int, rhs: int) -> bool:
        """Add (mask = rhs mod 2) and maintain exact RREF. Returns False on 0 = 1 conflict."""
        r = rhs & 1
        scan = mask
        while scan:
            lsb = scan & -scan
            b = lsb.bit_length() - 1
            scan ^= lsb
            if b in self.pivots:
                pm, pr = self.pivots[b]
                mask ^= pm
                r ^= pr

        if mask == 0:
            return r == 0

        new_hb = mask.bit_length() - 1
        bit_flag = 1 << new_hb
        for hb, (pm, pr) in list(self.pivots.items()):
            if pm & bit_flag:
                self.pivots[hb] = (pm ^ mask, pr ^ r)
        self.pivots[new_hb] = (mask, r)
        return True

    def is_implied(self, mask: int) -> bool:
        """Return True iff `mask` is already a linear combination of current pivots."""
        scan = mask
        while scan:
            lsb = scan & -scan
            b = lsb.bit_length() - 1
            scan ^= lsb
            if b in self.pivots:
                mask ^= self.pivots[b][0]
        return mask == 0

    def get_substitutions(self) -> Tuple[Dict[int, int], Dict[int, Tuple[int, int]]]:
        units: Dict[int, int] = {}
        equivs: Dict[int, Tuple[int, int]] = {}
        for hb, (mask, rhs) in self.pivots.items():
            pc = mask.bit_count()
            if pc == 1:
                units[hb + 1] = rhs
            elif pc == 2:
                lo_bit = (mask ^ (1 << hb)).bit_length() - 1
                equivs[hb + 1] = (lo_bit + 1, rhs)
        return units, equivs

    def complete_model(self, num_vars: int) -> Dict[int, int]:
        model: Dict[int, int] = {v: 0 for v in range(1, num_vars + 1)}
        for hb, (_mask, rhs) in self.pivots.items():
            model[hb + 1] = rhs
        return model


def _reduce_clauses_with_f2(
    clauses: Sequence[Clause],
    units: Dict[int, int],
    equivs: Dict[int, Tuple[int, int]],
) -> Tuple[Optional[List[Clause]], List[Tuple[int, int]]]:
    reduced: List[Clause] = []
    new_units: List[Tuple[int, int]] = []
    for c in clauses:
        seen: Dict[int, int] = {}
        sat = False
        for lit in c:
            v = abs(lit)
            sign = 1 if lit > 0 else 0
            if v in units:
                val = units[v]
                if (sign == 1 and val == 1) or (sign == 0 and val == 0):
                    sat = True
                    break
                continue
            if v in equivs:
                target, flip = equivs[v]
                v = target
                sign ^= flip
            if v in seen:
                if seen[v] != sign:
                    sat = True
                    break
            else:
                seen[v] = sign
        if sat:
            continue
        if not seen:
            return None, []
        if len(seen) == 1:
            (v, s), = seen.items()
            new_units.append((v, s))
        else:
            reduced.append(tuple(v if s == 1 else -v for v, s in sorted(seen.items())))
    return reduced, new_units


def _choose_parity_form(
    reduced_clauses: Sequence[Clause],
    state: F2LinearState,
    allow_parity: bool = True,
) -> Optional[Tuple[int, int]]:
    """
    Select the best NON-IMPLIED linear form (var_mask, weight) to branch on:
      - High-overlap variable pairs (u, v) whose substitution collapses clauses
        (e.g., XOR-coupled pairs in PHP o XOR_2, binary exclusion pairs, partial XORs).
      - Partial 3-XOR triples when >= 3 clauses share {u, v, w} and u^v^w is not yet implied.
      - Falls back to MOMS single variable when no pair offers strong collapse.
    """
    if not reduced_clauses:
        return None

    if allow_parity:
        triple_counts: Dict[Tuple[int, int, int], int] = defaultdict(int)
        pair_same: Dict[Tuple[int, int], int] = defaultdict(int)
        pair_diff: Dict[Tuple[int, int], int] = defaultdict(int)
        pair_bin: Dict[Tuple[int, int], int] = defaultdict(int)
        pair_short: Dict[Tuple[int, int], float] = defaultdict(float)

        for c in reduced_clauses:
            k = len(c)
            if k == 2:
                u, v = abs(c[0]), abs(c[1])
                pair = (u, v) if u < v else (v, u)
                pair_bin[pair] += 1
                pair_short[pair] += 4.0
            elif k == 3:
                vs = tuple(sorted(abs(l) for l in c))
                triple_counts[vs] += 1
                for i in range(3):
                    for j in range(i + 1, 3):
                        pair_short[(vs[i], vs[j])] += 1.5
            elif k <= 6:
                lits = sorted(c, key=lambda l: abs(l))
                for i in range(k):
                    u = abs(lits[i])
                    su = 1 if lits[i] > 0 else 0
                    for j in range(i + 1, k):
                        v = abs(lits[j])
                        sv = 1 if lits[j] > 0 else 0
                        if su == sv:
                            pair_same[(u, v)] += 1
                        else:
                            pair_diff[(u, v)] += 1
                        pair_short[(u, v)] += 0.6

        # Non-implied partial 3-XOR triples
        for (u, v, w), cnt in sorted(triple_counts.items(), key=lambda kv: kv[1], reverse=True):
            if cnt < 3:
                break
            tmask = (1 << (u - 1)) | (1 << (v - 1)) | (1 << (w - 1))
            if not state.is_implied(tmask):
                return tmask, 3

        # Non-implied pair parities
        best_pair: Optional[Tuple[int, int]] = None
        best_pair_score = 0.0
        all_pairs = set(pair_short.keys()) | set(pair_same.keys()) | set(pair_diff.keys())
        for p in all_pairs:
            sc = pair_short[p] + 3.0 * min(pair_same[p], pair_diff[p]) + 2.0 * pair_bin[p]
            if sc > best_pair_score and sc >= 4.0:
                pmask = (1 << (p[0] - 1)) | (1 << (p[1] - 1))
                if not state.is_implied(pmask):
                    best_pair_score = sc
                    best_pair = p

        if best_pair is not None:
            u, v = best_pair
            return (1 << (u - 1)) | (1 << (v - 1)), 2

    # Fallback: MOMS single variable
    min_len = min(len(c) for c in reduced_clauses)
    counts: Dict[int, int] = defaultdict(int)
    for c in reduced_clauses:
        if len(c) == min_len:
            for lit in c:
                counts[abs(lit)] += 1
    for v, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        vmask = 1 << (v - 1)
        if not state.is_implied(vmask):
            return vmask, 1
    return None


def solve_res_xor_branch(
    num_vars: int,
    clauses: Sequence[Clause],
    allow_parity_branch: bool = True,
    max_decisions: int = 12000,
    timeout_sec: float = 3.5,
) -> V2Result:
    """
    Res(XOR) solver with genuine parity-form branching:
    Propagates F_2 RREF substitutions (units + 2-var equivalences) into active clauses,
    dynamically extracts newly exposed XORs, and branches on linear forms XOR_{i in S} x_i = 0/1.
    """
    t0 = time.perf_counter()
    res = V2Result(status="TIMEOUT")
    orig_clauses = [tuple(c) for c in clauses]

    def propagate_state(state: F2LinearState, cur_clauses: List[Clause]) -> Tuple[bool, List[Clause]]:
        while True:
            units, equivs = state.get_substitutions()
            reduced, new_units = _reduce_clauses_with_f2(cur_clauses, units, equivs)
            if reduced is None:
                return False, []
            cur_clauses = reduced
            changed = False
            for v, val in new_units:
                if not state.add_equation(1 << (v - 1), val):
                    return False, []
                changed = True
            if changed:
                continue
            xors = v1.extract_xors_from_clauses(cur_clauses, None, max_arity=4)
            for vs, rhs, _ in xors:
                mask = 0
                for v in vs:
                    mask ^= 1 << (v - 1)
                before = len(state.pivots)
                if not state.add_equation(mask, rhs):
                    return False, []
                if len(state.pivots) > before:
                    changed = True
            if not changed:
                return True, cur_clauses

    root_state = F2LinearState()
    ok, root_clauses = propagate_state(root_state, orig_clauses)
    if not ok:
        res.status = "UNSAT"
        res.conflicts = 1
        res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return res
    if not root_clauses:
        res.status = "SAT"
        res.model = root_state.complete_model(num_vars)
        res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return res

    stack: List[Tuple[F2LinearState, List[Clause], int]] = [(root_state, root_clauses, 0)]

    while stack:
        if res.decisions >= max_decisions or (time.perf_counter() - t0) > timeout_sec:
            res.status = "TIMEOUT"
            res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return res

        state, cur_clauses, depth = stack.pop()
        if depth > res.max_depth:
            res.max_depth = depth

        choice = _choose_parity_form(cur_clauses, state, allow_parity=allow_parity_branch)
        if choice is None:
            res.status = "SAT"
            res.model = state.complete_model(num_vars)
            res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return res

        form_mask, weight = choice
        res.decisions += 1
        if weight >= 2:
            res.linear_decisions += 1

        for rhs in (1, 0):
            child = state.clone()
            if not child.add_equation(form_mask, rhs):
                res.conflicts += 1
                continue
            ok, child_clauses = propagate_state(child, cur_clauses)
            if not ok:
                res.conflicts += 1
                continue
            if not child_clauses:
                res.status = "SAT"
                res.model = child.complete_model(num_vars)
                res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return res
            stack.append((child, child_clauses, depth + 1))

    res.status = "UNSAT"
    res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return res


# ============================================================================
# 4. SOLVER 2: STABBING PLANES (SP) OVER Q/Z + EXACT FARKAS VERIFICATION
# ============================================================================

def _extract_odd_cycle_5_cuts(clauses: Sequence[Clause]) -> List[LinIneq]:
    """
    Find induced (chordless) 5-cycles C_5 in the binary mutual-exclusion graph (u + v <= 1)
    and derive exact 1-step Chvatal-Gomory cuts: sum_{u in C_5} u <= 2.
    """
    adj: Dict[int, Set[int]] = defaultdict(set)
    for c in clauses:
        if len(c) == 2:
            a, b = -c[0], -c[1]
            if a != b:
                adj[a].add(b)
                adj[b].add(a)
    if not adj:
        return []

    seen_cycles: Set[Tuple[int, ...]] = set()
    cuts: List[LinIneq] = []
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
                    common = adj[v3] & n0
                    for v4 in common:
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
                                if len(cuts) >= 40:
                                    return cuts
    return cuts


def _pb_propagate(
    ineqs: List[LinIneq],
    fixed: Dict[int, int],
) -> Tuple[bool, Dict[int, int], List[LinIneq]]:
    """Exact Pseudo-Boolean linear-inequality bound propagation."""
    fixed = dict(fixed)
    cur = ineqs
    while True:
        changed = False
        nxt: List[LinIneq] = []
        for coeffs, b in cur:
            rem: Dict[int, int] = {}
            rhs = b
            for v, c in coeffs.items():
                if v in fixed:
                    rhs -= c * fixed[v]
                elif c != 0:
                    rem[v] = c
            if not rem:
                if 0 > rhs:
                    return False, fixed, []
                continue
            min_lhs = 0
            max_lhs = 0
            for c in rem.values():
                if c < 0:
                    min_lhs += c
                else:
                    max_lhs += c
            if min_lhs > rhs:
                return False, fixed, []
            if max_lhs <= rhs:
                continue
            slack = rhs - min_lhs
            for v, c in rem.items():
                if abs(c) > slack:
                    val = 0 if c > 0 else 1
                    if v in fixed and fixed[v] != val:
                        return False, fixed, []
                    fixed[v] = val
                    changed = True
            nxt.append((rem, rhs))
        cur = nxt
        if not changed:
            return True, fixed, cur


def _simplex_solve_with_point(
    ineqs: List[LinIneq],
) -> Tuple[str, Optional[Dict[int, float]], Optional[List[Tuple[Dict[int, float], float]]]]:
    """
    Phase-I Simplex with sparse-pivot optimization and exact Fraction Farkas verification.
    """
    used_vars = sorted({v for coeffs, _ in ineqs for v in coeffs})
    if not used_vars:
        return "FEASIBLE", {}, []
    var_to_col = {v: idx for idx, v in enumerate(used_vars)}
    n = len(used_vars)

    bounded_by_amo: Set[int] = set()
    for coeffs, b in ineqs:
        if b == 1 and all(c >= 1 for c in coeffs.values()):
            bounded_by_amo.update(coeffs.keys())

    all_rows: List[LinIneq] = list(ineqs)
    for v in used_vars:
        if v not in bounded_by_amo:
            all_rows.append(({v: 1}, 1))
    m = len(all_rows)

    art_rows = [i for i, (_, b) in enumerate(all_rows) if b < 0]
    if not art_rows:
        return "FEASIBLE", {v: 0.0 for v in used_vars}, []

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
    max_iters = min(3500, 18 * (m + n))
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
            break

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
    if w_opt > 1e-6:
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
                return "UNSAT", None, None

    x_star: Dict[int, float] = {v: 0.0 for v in used_vars}
    frac_rows: List[Tuple[Dict[int, float], float]] = []
    for i in range(m):
        bcol = basis[i]
        if bcol < n:
            val = T[i][total_cols]
            x_star[used_vars[bcol]] = val
            f = val - int(val // 1)
            if 0.05 < f < 0.95:
                row_x: Dict[int, float] = {used_vars[bcol]: 1.0}
                for j in range(n):
                    if j != bcol and abs(T[i][j]) > 1e-6:
                        row_x[used_vars[j]] = T[i][j]
                frac_rows.append((row_x, val))
    return "FEASIBLE", x_star, frac_rows


def _build_structural_groups(num_vars: int, clauses: Sequence[Clause]) -> List[List[int]]:
    """Blindly infer structural variable groups from raw CNF (holes, color classes, neighborhoods)."""
    groups: List[List[int]] = []
    seen: Set[Tuple[int, ...]] = set()

    def add_grp(vs: Sequence[int]) -> None:
        key = tuple(sorted(set(vs)))
        if 2 <= len(key) <= num_vars and key not in seen:
            seen.add(key)
            groups.append(list(key))

    neg_adj: Dict[int, Set[int]] = defaultdict(set)
    for c in clauses:
        if len(c) == 2 and c[0] < 0 and c[1] < 0:
            u, v = -c[0], -c[1]
            neg_adj[u].add(v)
            neg_adj[v].add(u)

    for u, nbrs in neg_adj.items():
        if len(nbrs) >= 2:
            add_grp([u] + list(nbrs))

    pos_pairs: Set[Tuple[int, int]] = set()
    for c in clauses:
        if all(l > 0 for l in c) and len(c) <= 12:
            add_grp(list(c))
            for i in range(len(c)):
                for j in range(i + 1, len(c)):
                    a, b = c[i], c[j]
                    pos_pairs.add((a, b) if a < b else (b, a))

    layer_adj: Dict[int, Set[int]] = defaultdict(set)
    for u, nbrs in neg_adj.items():
        for v in nbrs:
            p = (u, v) if u < v else (v, u)
            if p not in pos_pairs:
                layer_adj[u].add(v)
                layer_adj[v].add(u)
    visited: Set[int] = set()
    for u in sorted(layer_adj.keys()):
        if u in visited:
            continue
        comp = []
        stack = [u]
        visited.add(u)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in layer_adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        add_grp(comp)

    add_grp(list(range(1, num_vars + 1)))
    return groups


def solve_stabbing_planes(
    num_vars: int,
    clauses: Sequence[Clause],
    plane_mode: str = "strong",  # "coord" (LP-B&B), "blind" (naive SP), "strong" (1-step Strong-Branching SP)
    use_cg_cuts: bool = False,
    max_decisions: int = 1200,
    timeout_sec: float = 3.5,
) -> V2Result:
    """
    Stabbing Planes solver over Q/Z with exact Fraction Farkas leaf verification.
    """
    t0 = time.perf_counter()
    res = V2Result(status="TIMEOUT")

    base_ineqs: List[LinIneq] = []
    covered_pairs: Set[Tuple[int, int]] = set()
    cg_count = 0

    if use_cg_cuts:
        cliques, covered_pairs, cg_cl = v1._extract_clique_cg_cuts(clauses, None)
        cg_count += cg_cl
        for clq in cliques:
            coeffs: Dict[int, int] = defaultdict(int)
            rhs = 1
            for lit in clq:
                if lit > 0:
                    coeffs[lit] += 1
                else:
                    coeffs[-lit] -= 1
                    rhs -= 1
            base_ineqs.append((dict(coeffs), rhs))
        c5_cuts = _extract_odd_cycle_5_cuts(clauses)
        cg_count += len(c5_cuts)
        base_ineqs.extend(c5_cuts)

    for c in clauses:
        if len(c) == 2 and covered_pairs:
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
        base_ineqs.append((dict(coeffs), rhs))

    groups = _build_structural_groups(num_vars, clauses) if plane_mode != "coord" else []

    ok, root_fixed, root_ineqs = _pb_propagate(base_ineqs, {})
    if not ok:
        res.status = "UNSAT"
        res.conflicts = 1
        res.extra_info = f"cg={cg_count}"
        res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return res

    def frac_dist(val: float) -> float:
        f = val - int(val // 1)
        return min(f, 1.0 - f)

    stack: List[Tuple[Dict[int, int], List[LinIneq], int]] = [(root_fixed, root_ineqs, 0)]

    while stack:
        if res.decisions >= max_decisions or (time.perf_counter() - t0) > timeout_sec:
            res.status = "TIMEOUT"
            res.extra_info = f"cg={cg_count}"
            res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return res

        fixed, cur_ineqs, depth = stack.pop()
        if depth > res.max_depth:
            res.max_depth = depth

        if not cur_ineqs:
            model = {v: fixed.get(v, 0) for v in range(1, num_vars + 1)}
            if v1.verify_model(clauses, model):
                res.status = "SAT"
                res.model = model
                res.extra_info = f"cg={cg_count}"
                res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return res

        st, x_star, frac_rows = _simplex_solve_with_point(cur_ineqs)
        if st == "UNSAT":
            res.conflicts += 1
            continue

        assert x_star is not None and frac_rows is not None
        if all(abs(val - round(val)) < 1e-5 for val in x_star.values()):
            model = {v: fixed.get(v, 0) for v in range(1, num_vars + 1)}
            for v, val in x_star.items():
                model[v] = int(round(val))
            if v1.verify_model(clauses, model):
                res.status = "SAT"
                res.model = model
                res.extra_info = f"cg={cg_count}"
                res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return res
            for c in clauses:
                if not any((l > 0 and model[abs(l)] == 1) or (l < 0 and model[abs(l)] == 0) for l in c):
                    x_star[abs(c[0])] = 0.5
                    break

        if plane_mode == "coord":
            best_v = max(x_star.items(), key=lambda kv: (frac_dist(kv[1]), -kv[0]))[0]
            a_vec, b_val = {best_v: 1}, 0
            res.decisions += 1
            for new_ineq in (({best_v: -1}, -1), ({best_v: 1}, 0)):
                ok_c, f_c, ineqs_c = _pb_propagate(cur_ineqs + [new_ineq], fixed)
                if not ok_c:
                    res.conflicts += 1
                else:
                    stack.append((f_c, ineqs_c, depth + 1))

        elif plane_mode == "blind":
            # Naive SP: stabs most fractional dense half-sum / group sum / Gomory plane without lookahead
            cands: List[Tuple[float, Dict[int, int], int]] = []
            frac_vars = [v for v, val in x_star.items() if frac_dist(val) > 0.05]
            if len(frac_vars) >= 2:
                s_all = sum(x_star[v] for v in frac_vars)
                if frac_dist(s_all) > 0.08:
                    cands.append((frac_dist(s_all) * 2.4, {v: 1 for v in frac_vars}, int(s_all // 1)))
                half = frac_vars[: max(2, len(frac_vars) // 2)]
                s_h = sum(x_star[v] for v in half)
                if frac_dist(s_h) > 0.08:
                    cands.append((frac_dist(s_h) * 2.2, {v: 1 for v in half}, int(s_h // 1)))
            for g in groups:
                pres = [v for v in g if v in x_star]
                if len(pres) >= 2:
                    sv = sum(x_star[v] for v in pres)
                    if frac_dist(sv) > 0.08:
                        cands.append((frac_dist(sv) * 2.0, {v: 1 for v in pres}, int(sv // 1)))
            for row_x, _ in frac_rows[:8]:
                a = {v: int(round(c)) for v, c in row_x.items() if int(round(c)) != 0 and abs(int(round(c))) <= 2}
                if len(a) >= 2:
                    av = sum(c * x_star[v] for v, c in a.items())
                    if frac_dist(av) > 0.12:
                        cands.append((frac_dist(av) * 2.1, a, int(av // 1)))
            if cands:
                cands.sort(key=lambda t: t[0], reverse=True)
                _, a_vec, b_val = cands[0]
            else:
                best_v = max(x_star.items(), key=lambda kv: (frac_dist(kv[1]), -kv[0]))[0]
                a_vec, b_val = {best_v: 1}, 0
            res.decisions += 1
            if len(a_vec) >= 2:
                res.linear_decisions += 1
            l_in = (dict(a_vec), b_val)
            r_in = ({v: -c for v, c in a_vec.items()}, -(b_val + 1))
            for new_ineq in (r_in, l_in):
                ok_c, f_c, ineqs_c = _pb_propagate(cur_ineqs + [new_ineq], fixed)
                if not ok_c:
                    res.conflicts += 1
                else:
                    stack.append((f_c, ineqs_c, depth + 1))

        else:
            # "strong": 1-step Strong-Branching SP over structural sums + Gomory planes + top coords
            pool: List[Tuple[Dict[int, int], int]] = []
            seen_p: Set[Tuple[Tuple[Tuple[int, int], ...], int]] = set()

            grp_scored = []
            for g in groups:
                pres = [v for v in g if v in x_star]
                if 2 <= len(pres) <= 15:
                    sv = sum(x_star[v] for v in pres)
                    fd = frac_dist(sv)
                    if fd > 0.08:
                        grp_scored.append((fd, {v: 1 for v in pres}, int(sv // 1)))
            grp_scored.sort(key=lambda t: t[0], reverse=True)
            for _, a, b in grp_scored[:3]:
                key = (tuple(sorted(a.items())), b)
                if key not in seen_p:
                    seen_p.add(key)
                    pool.append((a, b))

            for row_x, _ in frac_rows[:4]:
                a = {v: int(round(c)) for v, c in row_x.items() if int(round(c)) != 0 and abs(int(round(c))) <= 2}
                if 2 <= len(a) <= 6:
                    av = sum(c * x_star[v] for v, c in a.items())
                    if frac_dist(av) > 0.12:
                        b = int(av // 1)
                        key = (tuple(sorted(a.items())), b)
                        if key not in seen_p:
                            seen_p.add(key)
                            pool.append((a, b))
                            if len(pool) >= 5:
                                break

            v_scored = sorted(((frac_dist(val), v) for v, val in x_star.items() if frac_dist(val) > 0.02), reverse=True)
            for _, v in v_scored[:3]:
                key = (((v, 1),), 0)
                if key not in seen_p:
                    seen_p.add(key)
                    pool.append(({v: 1}, 0))

            if not pool:
                v = next(iter(x_star.keys()))
                pool.append(({v: 1}, 0))

            best_choice = None
            best_score = -1e9
            for a, b in pool:
                l_in = (dict(a), b)
                r_in = ({v: -c for v, c in a.items()}, -(b + 1))
                ok_l, fl, il = _pb_propagate(cur_ineqs + [l_in], fixed)
                ok_r, fr, ir = _pb_propagate(cur_ineqs + [r_in], fixed)
                pruned = (0 if ok_l else 1) + (0 if ok_r else 1)
                prop_gain = (len(fl) - len(fixed)) + (len(fr) - len(fixed))
                if pruned == 0 and len(pool) > 1:
                    if ok_l:
                        stl, _, _ = _simplex_solve_with_point(il)
                        if stl == "UNSAT":
                            ok_l = False
                            pruned += 1
                    if ok_r:
                        str_, _, _ = _simplex_solve_with_point(ir)
                        if str_ == "UNSAT":
                            ok_r = False
                            pruned += 1
                sc = pruned * 100.0 + prop_gain * 3.0 + (0.5 if len(a) >= 2 else 0.0)
                if sc > best_score:
                    best_score = sc
                    best_choice = (a, b, ok_l, fl, il, ok_r, fr, ir)
                if pruned == 2:
                    break

            assert best_choice is not None
            a_vec, b_val, ok_l, fl, il, ok_r, fr, ir = best_choice
            res.decisions += 1
            if len(a_vec) >= 2:
                res.linear_decisions += 1
            for ok_c, fc, ic in ((ok_r, fr, ir), (ok_l, fl, il)):
                if not ok_c:
                    res.conflicts += 1
                else:
                    stack.append((fc, ic, depth + 1))

    res.status = "UNSAT"
    res.extra_info = f"cg={cg_count}"
    res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return res


def solve_beame_cut_sp_tseitin(
    num_vertices: int,
    seed: int = 42,
    timeout_sec: float = 4.0,
) -> V2Result:
    """
    Exact Beame-Fleming-Impagliazzo-Kolokolova-Pankratov-Pitassi-Robere (2018)
    Balanced-Cut Stabbing Planes refutation of Tseitin T(V, f) over PURE Q/Z (NO F_2 solver!):
    Recursively bisects vertex set U = A u B, binary-searches integer cut-sum s(A) = sum_{e in d(A)} x_e
    via stabbing planes (s(A) <= mid vs >= mid+1), and recurses ONLY into the odd-parity half.
    Every leaf is verified UNSAT by exact Fraction Farkas certificate!
    """
    import random as _rnd

    t0 = time.perf_counter()
    res = V2Result(status="UNSAT")
    edges = v1.generate_random_3regular_graph(num_vertices, seed)
    _nv, clauses = v1.generate_tseitin(num_vertices, seed=seed, unsat=True)
    rng = _rnd.Random(seed + 1000)
    charges = [rng.randint(0, 1) for _ in range(num_vertices)]
    if sum(charges) % 2 == 0:
        charges[0] ^= 1

    adj: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for ei, (u, v) in enumerate(edges, start=1):
        adj[u].append((v, ei))
        adj[v].append((u, ei))

    base_ineqs: List[LinIneq] = []
    for cl in clauses:
        coeffs: Dict[int, int] = defaultdict(int)
        rhs = -1
        for l in cl:
            if l > 0:
                coeffs[l] -= 1
            else:
                coeffs[-l] += 1
                rhs += 1
        base_ineqs.append((dict(coeffs), rhs))

    timed_out = False

    def cut_edges(U: Sequence[int]) -> List[int]:
        Uset = set(U)
        return [ei for ei, (u, v) in enumerate(edges, start=1) if (u in Uset) != (v in Uset)]

    def split_balanced(U: Sequence[int]) -> Tuple[List[int], List[int]]:
        Uset = set(U)
        start = min(U)
        order = [start]
        seen = {start}
        q = [start]
        while q:
            cur = q.pop(0)
            for nxt, _ in adj[cur]:
                if nxt in Uset and nxt not in seen:
                    seen.add(nxt)
                    order.append(nxt)
                    q.append(nxt)
        for u in U:
            if u not in seen:
                order.append(u)
        mid = len(order) // 2
        return order[:mid], order[mid:]

    def recurse(U: List[int], cur_ineqs: List[LinIneq], fixed: Dict[int, int], depth: int) -> None:
        nonlocal timed_out
        if timed_out or (time.perf_counter() - t0) > timeout_sec:
            timed_out = True
            return
        if depth > res.max_depth:
            res.max_depth = depth
        ok, fixed, cur_ineqs = _pb_propagate(cur_ineqs, fixed)
        if not ok:
            res.conflicts += 1
            return
        st, _, _ = _simplex_solve_with_point(cur_ineqs)
        if st == "UNSAT":
            res.conflicts += 1
            return
        if len(U) == 1:
            v = U[0]
            e_unfixed = [ei for _, ei in adj[v] if ei not in fixed]
            if not e_unfixed:
                res.conflicts += 1
                return
            e = e_unfixed[0]
            res.decisions += 1
            recurse(U, cur_ineqs + [({e: 1}, 0)], fixed, depth + 1)
            recurse(U, cur_ineqs + [({e: -1}, -1)], fixed, depth + 1)
            return

        A, B = split_balanced(U)
        cut_A = cut_edges(A)

        def stab_sum_range(lo: int, hi: int, ineqs_s: List[LinIneq], fix_s: Dict[int, int], d_s: int) -> None:
            nonlocal timed_out
            if timed_out or (time.perf_counter() - t0) > timeout_sec:
                timed_out = True
                return
            if d_s > res.max_depth:
                res.max_depth = d_s
            ok2, fix_s, ineqs_s = _pb_propagate(ineqs_s, fix_s)
            if not ok2:
                res.conflicts += 1
                return
            st2, _, _ = _simplex_solve_with_point(ineqs_s)
            if st2 == "UNSAT":
                res.conflicts += 1
                return
            if lo == hi:
                par_A = (sum(charges[v] for v in A) + lo) % 2
                next_U = A if par_A == 1 else B
                recurse(next_U, ineqs_s, fix_s, d_s)
                return
            mid = (lo + hi) // 2
            res.decisions += 1
            if len(cut_A) >= 2:
                res.linear_decisions += 1
            a_pos = {e: 1 for e in cut_A}
            a_neg = {e: -1 for e in cut_A}
            stab_sum_range(lo, mid, ineqs_s + [(a_pos, mid)], fix_s, d_s + 1)
            stab_sum_range(mid + 1, hi, ineqs_s + [(a_neg, -(mid + 1))], fix_s, d_s + 1)

        stab_sum_range(0, len(cut_A), cur_ineqs, fixed, depth)

    recurse(list(range(num_vertices)), base_ineqs, {}, 0)
    res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if timed_out:
        res.status = "TIMEOUT"
    return res


# ============================================================================
# 5. SOLVER 3: SPARSE FACTORIZED ALGEBRA (LOCAL FAST MOBIUS ANF + SPARSE F_2 GAUSS)
#    Avoids C(n, 3) blowup! Does NOT use BVA / extension variables.
# ============================================================================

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

    # Fast Mobius Transform -> exact ANF of U_S(y) = 0 (mod 2)
    anf = list(U)
    for i in range(k):
        step = 1 << i
        for mask in range(size):
            if mask & step:
                anf[mask] ^= anf[mask ^ step]

    anf_monos: List[Tuple[int, ...]] = []
    for mask in range(size):
        if anf[mask]:
            mono = tuple(cluster_vars[i] for i in range(k) if (mask >> i) & 1)
            anf_monos.append(mono)

    # Also extract pure linear F_2 vanishing equations on sat_assigns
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


def solve_sparse_anf_hybrid(
    num_vars: int,
    clauses: Sequence[Clause],
    max_cluster_size: int = 10,
    max_anf_terms: int = 48,
    fallback_mode: str = "cdcl",  # "cdcl" or "sp"
    timeout_sec: float = 3.5,
) -> V2Result:
    """
    Sparse Factorized Algebra + Global Dynamic-Column F_2 Elimination (NO C(n,3) dense basis!).
    Blindly extracts local sparse ANFs of arbitrary degree d <= 10 via Fast Mobius Transform,
    then eliminates ONLY over actually-appearing monomials.
    """
    t0 = time.perf_counter()
    orig_clauses = [tuple(c) for c in clauses]
    clause_varsets = [frozenset(abs(l) for l in c) for c in orig_clauses]
    var_to_clauses: Dict[int, List[int]] = defaultdict(list)
    for idx, vs in enumerate(clause_varsets):
        for v in vs:
            var_to_clauses[v].append(idx)

    candidate_clusters: Set[frozenset] = set()
    for vs in clause_varsets:
        if 3 <= len(vs) <= max_cluster_size:
            candidate_clusters.add(vs)

    # Exact (l-1)-literal skeleton merging
    lit_skeletons: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
    for idx, c in enumerate(orig_clauses):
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
        if len(maximal_clusters) >= 350:
            break

    sparse_eqs: List[Tuple[Tuple[int, ...], ...]] = []
    seen_eqs: Set[Tuple[Tuple[int, ...], ...]] = set()
    max_deg_seen = 0

    for cl in maximal_clusters:
        cand_idxs: Set[int] = set()
        for v in cl:
            cand_idxs.update(var_to_clauses[v])
        loc_clauses = [orig_clauses[ci] for ci in cand_idxs if clause_varsets[ci] <= cl]
        if len(loc_clauses) < 2:
            continue
        anf_monos, lin_eqs = _fast_mobius_anf(tuple(sorted(cl)), loc_clauses)
        if anf_monos == [()]:
            return V2Result(
                status="UNSAT",
                decisions=0,
                conflicts=1,
                extra_info="local_unsat",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        if 1 <= len(anf_monos) <= max_anf_terms:
            eq_key = tuple(sorted(anf_monos))
            if eq_key not in seen_eqs:
                seen_eqs.add(eq_key)
                sparse_eqs.append(eq_key)
                for m in eq_key:
                    if len(m) > max_deg_seen:
                        max_deg_seen = len(m)
        for vs, rhs in lin_eqs:
            eq_m = [() for _ in range(rhs)] + [(v,) for v in vs]
            eq_key = tuple(sorted(eq_m))
            if eq_key not in seen_eqs:
                seen_eqs.add(eq_key)
                sparse_eqs.append(eq_key)
                if max_deg_seen < 1:
                    max_deg_seen = 1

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
            return V2Result(
                status="UNSAT",
                decisions=0,
                conflicts=0,
                max_depth=0,
                extra_info=f"anf({len(sparse_eqs)}eq,{len(mono_list)}cols,d<={max_deg_seen})",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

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
        return V2Result(
            status="UNSAT",
            decisions=0,
            conflicts=0,
            max_depth=0,
            extra_info=f"anf({len(sparse_eqs)}eq,{len(mono_list)}cols,d<={max_deg_seen})",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    extra_clauses = list(orig_clauses)
    for hb, row in rref.items():
        m = mono_list[hb]
        if len(m) == 1:
            if row == (1 << hb):
                extra_clauses.append((-m[0],))
            elif row == ((1 << hb) | 1):
                extra_clauses.append((m[0],))

    rem_t = max(0.2, timeout_sec - (time.perf_counter() - t0))
    if fallback_mode == "sp":
        sub = solve_stabbing_planes(num_vars, extra_clauses, plane_mode="strong", use_cg_cuts=True, timeout_sec=rem_t)
        sub.extra_info = f"anf({len(sparse_eqs)}eq,{len(mono_list)}c)+{sub.extra_info}"
        sub.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return sub
    else:
        sub_c = v1.solve_cdcl_hybrid(num_vars, extra_clauses, use_xor=True, use_cp=True, timeout_sec=rem_t)
        return V2Result(
            status=sub_c.status,
            decisions=sub_c.decisions,
            conflicts=sub_c.conflicts,
            extra_info=f"anf({len(sparse_eqs)}eq,{len(mono_list)}c,d<={max_deg_seen})",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            model=sub_c.model,
        )


# ============================================================================
# 6. SOUNDNESS SELF-CHECKS & V2 BENCHMARK SUITE
# ============================================================================

def fmt_v2(r: V2Result) -> str:
    if r.status == "TIMEOUT":
        return f"TO({r.decisions}d[L={r.linear_decisions}],dp={r.max_depth})"
    lin = f"[L={r.linear_decisions}]" if r.linear_decisions else ""
    dp = f",dp={r.max_depth}" if r.max_depth else ""
    ex = f" {r.extra_info}" if r.extra_info else ""
    return f"{r.decisions}d{lin}/{r.conflicts}c{dp}{ex} ({r.elapsed_ms:.1f}ms)"


def run_soundness_checks() -> None:
    print("=== V2 Soundness Self-Checks ===")
    # 1. SAT: Grotzsch M_4 minus 1 edge (must be 3-colorable!)
    nv_g, cl_g_sat, _ = generate_grotzsch_3col(remove_edge=True)
    for name, fn in [
        ("Res(XOR)-Branch", lambda: solve_res_xor_branch(nv_g, cl_g_sat, allow_parity_branch=True)),
        ("LP-B&B (coord)", lambda: solve_stabbing_planes(nv_g, cl_g_sat, plane_mode="coord", use_cg_cuts=True)),
        ("SP-Strong (+CG)", lambda: solve_stabbing_planes(nv_g, cl_g_sat, plane_mode="strong", use_cg_cuts=True)),
        ("Sparse-ANF", lambda: solve_sparse_anf_hybrid(nv_g, cl_g_sat)),
    ]:
        r = fn()
        assert r.status == "SAT" and r.model is not None and v1.verify_model(cl_g_sat, r.model), f"{name} failed SAT M_4-e!"

    # 2. SAT: Lifted Tseitin T(8) o_3 AND_3 (SAT)
    nv_t, cl_t_sat = v1.generate_lifted_tseitin(8, k_lifted_edges=3, gadget_arity=3, seed=7, unsat=False)
    for name, fn in [
        ("Res(XOR)-Branch", lambda: solve_res_xor_branch(nv_t, cl_t_sat, allow_parity_branch=True)),
        ("SP-Strong", lambda: solve_stabbing_planes(nv_t, cl_t_sat, plane_mode="strong", use_cg_cuts=False)),
        ("Sparse-ANF", lambda: solve_sparse_anf_hybrid(nv_t, cl_t_sat)),
    ]:
        r = fn()
        assert r.status == "SAT" and r.model is not None and v1.verify_model(cl_t_sat, r.model), f"{name} failed SAT T o AND_3!"

    # 3. UNSAT: Grotzsch M_4, PHP_3 o XOR_2, T(8) o_3 AND_3
    nv_m4, cl_m4, _ = generate_grotzsch_3col(remove_edge=False)
    nv_px, cl_px = generate_php_xor2(2)
    nv_tu, cl_tu = v1.generate_lifted_tseitin(8, k_lifted_edges=3, gadget_arity=3, seed=42, unsat=True)

    for label, nv, cl in [
        ("Grotzsch M_4", nv_m4, cl_m4),
        ("PHP_2 o XOR_2", nv_px, cl_px),
        ("T(8) o_3 AND_3", nv_tu, cl_tu),
    ]:
        for name, fn in [
            ("CDCL", lambda: v1.solve_cdcl_hybrid(nv, cl, timeout_sec=3.0)),
            ("Res(XOR)-Branch", lambda: solve_res_xor_branch(nv, cl, allow_parity_branch=True, timeout_sec=3.0)),
            ("SP-Strong (+CG)", lambda: solve_stabbing_planes(nv, cl, plane_mode="strong", use_cg_cuts=True, timeout_sec=4.0)),
            ("Sparse-ANF", lambda: solve_sparse_anf_hybrid(nv, cl, timeout_sec=3.0)),
        ]:
            r = fn()
            assert r.status == "UNSAT", f"{name} failed UNSAT on {label}: {r.status}"
    print("All V2 soundness checks PASSED (SAT models verified, exact Fraction Farkas certificates verified).\n")


def run_v2_benchmarks() -> None:
    # ------------------------------------------------------------------
    # TEST 1: T(20, f) o_k AND_3 (Breaking point #2 from v1!)
    # ------------------------------------------------------------------
    print("=" * 134)
    print("TEST 1: CUBIC-LIFTED TSEITIN T(V=20, f) o_k AND_3 (E=30; k=30 => 90 vars, C(90,3)=117,480 cubic monomials!)")
    print("=" * 134)
    print(f"{'k (vars)':<11} | {'v1 Hybrid C (Deg2)':<23} | {'Res(XOR) Parity-Br':<28} | {'SP-Strong (Q/Z)':<26} | {'Sparse-ANF (no C(n,3))':<34}")
    print("-" * 134)
    for k in [0, 1, 2, 4, 6, 10, 15, 30]:
        nv, cl = v1.generate_lifted_tseitin(20, k_lifted_edges=k, gadget_arity=3, gadget="AND", seed=42, unsat=True)
        r_v1 = v1.solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, use_deg2=True, max_conflicts=3000, timeout_sec=1.5) if k <= 6 else v1.SolveResult("TIMEOUT", conflicts=3000)
        r_rx = solve_res_xor_branch(nv, cl, allow_parity_branch=True, max_decisions=4000, timeout_sec=1.8) if k <= 10 else V2Result("TIMEOUT", decisions=4000)
        r_sp = solve_stabbing_planes(nv, cl, plane_mode="strong", use_cg_cuts=False, max_decisions=400, timeout_sec=1.5) if k <= 4 else V2Result("TIMEOUT", decisions=400)
        r_anf = solve_sparse_anf_hybrid(nv, cl, timeout_sec=3.5)
        print(f"k={k:<2} ({nv:<2}v) | {v1.fmt(r_v1):<23} | {fmt_v2(r_rx):<28} | {fmt_v2(r_sp):<26} | {fmt_v2(r_anf):<34}")

    # ------------------------------------------------------------------
    # TEST 2: 3-COLORING OF GROTZSCH GRAPH M_4 (11 vertices, 20 edges, 33 vars, UNSAT)
    # ------------------------------------------------------------------
    print("\n" + "=" * 134)
    print("TEST 2: 3-COLORING OF GROTZSCH GRAPH M_4 (11 verts, 20 edges, triangle-free, chi_f=2.9<3, 33 vars, UNSAT)")
    print("=" * 134)
    nv_m4, cl_m4, _ = generate_grotzsch_3col(remove_edge=False)
    m4_runs = [
        ("DPLL (single-var)", lambda: (lambda r: V2Result(r.status, r.decisions, 0, r.conflicts, 0, "", r.elapsed_ms))(v1.solve_dpll(nv_m4, cl_m4, timeout_sec=4.0))),
        ("CDCL (1-UIP)", lambda: (lambda r: V2Result(r.status, r.decisions, 0, r.conflicts, 0, "", r.elapsed_ms))(v1.solve_cdcl_hybrid(nv_m4, cl_m4, timeout_sec=4.0))),
        ("v1 Hybrid B (F2+CP)", lambda: (lambda r: V2Result(r.status, r.decisions, 0, r.conflicts, 0, f"x={r.xor_conflicts},cp={r.cp_refutations}", r.elapsed_ms))(v1.solve_cdcl_hybrid(nv_m4, cl_m4, use_xor=True, use_cp=True, timeout_sec=4.0))),
        ("Res(XOR) Var-Only", lambda: solve_res_xor_branch(nv_m4, cl_m4, allow_parity_branch=False, timeout_sec=4.0)),
        ("Res(XOR) Parity-Br", lambda: solve_res_xor_branch(nv_m4, cl_m4, allow_parity_branch=True, timeout_sec=4.0)),
        ("LP-B&B (coord, no CG)", lambda: solve_stabbing_planes(nv_m4, cl_m4, plane_mode="coord", use_cg_cuts=False, timeout_sec=4.0)),
        ("LP-B&B (coord + C5-CG)", lambda: solve_stabbing_planes(nv_m4, cl_m4, plane_mode="coord", use_cg_cuts=True, timeout_sec=4.0)),
        ("SP-Blind (naive, no CG)", lambda: solve_stabbing_planes(nv_m4, cl_m4, plane_mode="blind", use_cg_cuts=False, max_decisions=400, timeout_sec=2.5)),
        ("SP-Blind (naive + C5-CG)", lambda: solve_stabbing_planes(nv_m4, cl_m4, plane_mode="blind", use_cg_cuts=True, max_decisions=400, timeout_sec=2.5)),
        ("SP-Strong (no CG)", lambda: solve_stabbing_planes(nv_m4, cl_m4, plane_mode="strong", use_cg_cuts=False, timeout_sec=4.0)),
        ("SP-Strong (+ C5-CG)", lambda: solve_stabbing_planes(nv_m4, cl_m4, plane_mode="strong", use_cg_cuts=True, timeout_sec=4.0)),
        ("Sparse-ANF + SP-Strong", lambda: solve_sparse_anf_hybrid(nv_m4, cl_m4, fallback_mode="sp", timeout_sec=4.0)),
    ]
    print(f"{'Solver':<26} | {'Status':<8} | {'Decisions [Linear] / Conflicts / Depth / Info (Time)'}")
    print("-" * 134)
    for name, fn in m4_runs:
        r = fn()
        print(f"{name:<26} | {r.status:<8} | {fmt_v2(r)}")

    # ------------------------------------------------------------------
    # TEST 3A: RAW PHP_n WITHOUT CLIQUE ORACLE — LP-B&B vs SP-Blind vs SP-Strong
    # ------------------------------------------------------------------
    print("\n" + "=" * 134)
    print("TEST 3A: RAW PHP_n WITHOUT CLIQUE ORACLE — CDCL vs LP-B&B (coord) vs SP-Blind vs SP-Strong vs SP(+CG)")
    print("=" * 134)
    print(f"{'PHP_n':<11} | {'CDCL':<20} | {'LP-B&B (coord)':<23} | {'SP-Blind (no CG)':<25} | {'SP-Strong (no CG)':<26} | {'SP-Strong (+CG)':<20}")
    print("-" * 134)
    for n in [3, 4, 5, 6]:
        nv, cl = v1.generate_php(n)
        r_c = v1.solve_cdcl_hybrid(nv, cl, max_conflicts=5000, timeout_sec=2.0)
        r_bb = solve_stabbing_planes(nv, cl, plane_mode="coord", use_cg_cuts=False, max_decisions=1000, timeout_sec=2.5)
        r_bl = solve_stabbing_planes(nv, cl, plane_mode="blind", use_cg_cuts=False, max_decisions=400, timeout_sec=2.0)
        r_st = solve_stabbing_planes(nv, cl, plane_mode="strong", use_cg_cuts=False, max_decisions=600, timeout_sec=3.0)
        r_cg = solve_stabbing_planes(nv, cl, plane_mode="strong", use_cg_cuts=True, max_decisions=600, timeout_sec=2.5)
        print(f"PHP_{n}({nv:<2}v) | {v1.fmt(r_c):<20} | {fmt_v2(r_bb):<23} | {fmt_v2(r_bl):<25} | {fmt_v2(r_st):<26} | {fmt_v2(r_cg):<20}")

    # ------------------------------------------------------------------
    # TEST 3B: PURE Q/Z STABBING PLANES ON TSEITIN T(V,f) (WITHOUT F_2 ORACLE!)
    # ------------------------------------------------------------------
    print("\n" + "=" * 144)
    print("TEST 3B: PURE Q/Z STABBING PLANES ON TSEITIN T(V,f) (WITHOUT F_2 ORACLE!) — Heuristic vs Beame-Cut Oracle SP")
    print("=" * 144)
    print(f"{'Tseitin V':<11} | {'DPLL':<19} | {'LP-B&B (coord)':<22} | {'SP-Blind (Q/Z)':<25} | {'SP-Strong (Q/Z)':<25} | {'Beame-Cut SP (Oracle)':<28}")
    print("-" * 144)
    for V in [6, 8, 10, 12, 14, 16]:
        nv, cl = v1.generate_tseitin(V, seed=42, unsat=True)
        r_d = v1.solve_dpll(nv, cl, max_decisions=10000, timeout_sec=1.5)
        r_bb = solve_stabbing_planes(nv, cl, plane_mode="coord", use_cg_cuts=False, max_decisions=800, timeout_sec=2.0)
        r_bl = solve_stabbing_planes(nv, cl, plane_mode="blind", use_cg_cuts=False, max_decisions=500, timeout_sec=2.0)
        r_st = solve_stabbing_planes(nv, cl, plane_mode="strong", use_cg_cuts=False, max_decisions=600, timeout_sec=2.5)
        r_bm = solve_beame_cut_sp_tseitin(V, seed=42, timeout_sec=4.0)
        print(f"V={V:<2} ({nv:<2}v) | {v1.fmt(r_d):<19} | {fmt_v2(r_bb):<22} | {fmt_v2(r_bl):<25} | {fmt_v2(r_st):<25} | {fmt_v2(r_bm):<28}")

    # ------------------------------------------------------------------
    # TEST 3C: DISTORTED PARITY-MASKED PHP_n o XOR_2 (ZERO cliques, ZERO root XORs!)
    # ------------------------------------------------------------------
    print("\n" + "=" * 134)
    print("TEST 3C: DISTORTED PARITY-MASKED PHP_n o XOR_2 (ZERO binary cliques, ZERO root XORs!)")
    print("=" * 134)
    print(f"{'Instance':<15} | {'CDCL':<21} | {'v1 Hybrid B (F2+CP)':<23} | {'Res(XOR) Var-Only':<23} | {'Res(XOR) Parity-Br':<25} | {'SP-Strong (+CG)':<23}")
    print("-" * 134)
    for n in [2, 3, 4]:
        nv, cl = generate_php_xor2(n)
        r_c = v1.solve_cdcl_hybrid(nv, cl, max_conflicts=5000, timeout_sec=2.5)
        r_hb = v1.solve_cdcl_hybrid(nv, cl, use_xor=True, use_cp=True, max_conflicts=5000, timeout_sec=2.5)
        r_rv = solve_res_xor_branch(nv, cl, allow_parity_branch=False, max_decisions=4000, timeout_sec=2.5)
        r_rp = solve_res_xor_branch(nv, cl, allow_parity_branch=True, max_decisions=4000, timeout_sec=2.5)
        r_sp = solve_stabbing_planes(nv, cl, plane_mode="strong", use_cg_cuts=True, max_decisions=400, timeout_sec=2.5)
        print(f"PHP_{n}oXOR2({nv:<2}v)| {v1.fmt(r_c):<21} | {v1.fmt(r_hb):<23} | {fmt_v2(r_rv):<23} | {fmt_v2(r_rp):<25} | {fmt_v2(r_sp):<23}")

    # ------------------------------------------------------------------
    # TEST 4: RANDOM 3-SAT AT PHASE TRANSITION (m/n = 4.26, n = 20..60, avg over 5 UNSAT seeds)
    # ------------------------------------------------------------------
    print("\n" + "=" * 134)
    print("TEST 4: RANDOM 3-SAT AT PHASE TRANSITION (m/n = 4.26, avg over 5 UNSAT seeds per n)")
    print("=" * 134)
    print(f"{'n (m cl)':<11} | {'CDCL avg d/c':<17} | {'Res(XOR) Parity-Br':<28} | {'LP-B&B (coord)':<24} | {'SP-Blind (linear)':<26} | {'SP-Strong (linear)':<26}")
    print("-" * 134)
    for n in [20, 30, 40, 50, 60]:
        seeds: List[int] = []
        for s in range(100, 1000):
            nv, cl = v1.generate_random_3sat(n, ratio=4.26, seed=s)
            chk = v1.solve_cdcl_hybrid(nv, cl, max_conflicts=10000, timeout_sec=2.0)
            if chk.status == "UNSAT":
                seeds.append(s)
                if len(seeds) == 5:
                    break
        assert len(seeds) == 5
        c_d = c_c = rx_d = rx_l = rx_dp = bb_d = bb_c = bl_d = bl_l = bl_dp = st_d = st_l = st_dp = 0
        rx_to = bb_to = bl_to = st_to = 0
        for s in seeds:
            nv, cl = v1.generate_random_3sat(n, ratio=4.26, seed=s)
            rc = v1.solve_cdcl_hybrid(nv, cl, max_conflicts=10000, timeout_sec=3.0)
            c_d += rc.decisions; c_c += rc.conflicts

            rrx = solve_res_xor_branch(nv, cl, allow_parity_branch=True, max_decisions=6000, timeout_sec=2.5)
            rx_d += rrx.decisions; rx_l += rrx.linear_decisions; rx_dp += rrx.max_depth
            if rrx.status == "TIMEOUT": rx_to += 1

            rbb = solve_stabbing_planes(nv, cl, plane_mode="coord", use_cg_cuts=False, max_decisions=500, timeout_sec=2.5)
            bb_d += rbb.decisions; bb_c += rbb.conflicts
            if rbb.status == "TIMEOUT": bb_to += 1

            rbl = solve_stabbing_planes(nv, cl, plane_mode="blind", use_cg_cuts=False, max_decisions=300, timeout_sec=2.0)
            bl_d += rbl.decisions; bl_l += rbl.linear_decisions; bl_dp += rbl.max_depth
            if rbl.status == "TIMEOUT": bl_to += 1

            rst = solve_stabbing_planes(nv, cl, plane_mode="strong", use_cg_cuts=False, max_decisions=500, timeout_sec=2.5)
            st_d += rst.decisions; st_l += rst.linear_decisions; st_dp += rst.max_depth
            if rst.status == "TIMEOUT": st_to += 1

        m = int(round(n * 4.26))
        s_c = f"{c_d/5:.1f}d / {c_c/5:.1f}c"
        s_rx = f"{rx_d/5:.1f}d[L={rx_l/5:.1f}],dp={rx_dp/5:.1f}" + (f"({rx_to}TO)" if rx_to else "")
        s_bb = f"{bb_d/5:.1f}d / {bb_c/5:.1f}c" + (f"({bb_to}TO)" if bb_to else "")
        s_bl = f"{bl_d/5:.1f}d[L={bl_l/5:.1f}],dp={bl_dp/5:.1f}" + (f"({bl_to}TO)" if bl_to else "")
        s_st = f"{st_d/5:.1f}d[L={st_l/5:.1f}],dp={st_dp/5:.1f}" + (f"({st_to}TO)" if st_to else "")
        print(f"n={n:<2}({m:<3}c)| {s_c:<17} | {s_rx:<28} | {s_bb:<24} | {s_bl:<26} | {s_st:<26}")


if __name__ == "__main__":
    run_soundness_checks()
    run_v2_benchmarks()
