#!/usr/bin/env python3
"""
Path 1 Experiment: Linearization of 3-SAT & Reduction to Gaussian Elimination.

Pure Python 3 (standard library only).
Constructions tested:
  1. Standard Boolean Macaulay / XL (Static M_d) vs Dynamic Polynomial Calculus (PC_d) over F_2.
  2. Strong Quadratization to degree 2 via auxiliary pair-variables z_{ij} = x_i x_j over F_2
     (both Sparse clause-pair and All-Pairs + triple-associativity, Static & Dynamic d=2).
  3. Field/Characteristic lifting (F_2 vs F_3 vs Q / F_p) and Fourier {-1,+1} basis invariance.

Benchmarks:
  - Minimal counterexample to Static M_3 over EVERY field (n=4, m=9) + explicit universal ghost.
  - Minimal random UNSAT 3-CNF counterexample to Dynamic PC_3 (n=10, pruned to MUS).
  - Critical random 3-SAT (m/n ~ 4.26): UNSAT (n=6..16) and Unique-SAT (n=6..12).
  - Structured UNSAT 3-CNFs: Tseitin mod-2 (K_4, K_{3,3}, Q_3, Heawood n=21),
    Mod-3 Tseitin (K_{3,3}), and Pigeonhole Principle (PHP_2^3, PHP_3^4 3-CNF).
"""

from collections import deque
from fractions import Fraction
from itertools import combinations
import random
import time


# =============================================================================
# 1. Exact SAT Solver (Backtracking with Clause Pruning)
# =============================================================================

def eval_cnf_count(n, clauses, limit=2):
    """Return (count_capped_at_limit, first_solution_or_None) for CNF on vars 0..n-1.
    Clause format: list of (var_idx, is_positive_bool).
    """
    # Build incidence list for fast unit propagation / conflict check
    var_clauses = [[] for _ in range(n)]
    for ci, cl in enumerate(clauses):
        for v, _ in cl:
            var_clauses[v].append(ci)

    count = 0
    first_sol = None
    assign = [None] * n

    def backtrack(assigned_cnt):
        nonlocal count, first_sol
        if count >= limit:
            return
        # Find unit clause or unassigned variable
        unit_var = None
        unit_val = None
        for cl in clauses:
            sat = False
            unassigned = []
            for v, pos in cl:
                val = assign[v]
                if val is None:
                    unassigned.append((v, pos))
                elif (val == 1 and pos) or (val == 0 and not pos):
                    sat = True
                    break
            if sat:
                continue
            if not unassigned:
                return  # conflict
            if len(unassigned) == 1 and unit_var is None:
                unit_var, pos = unassigned[0]
                unit_val = 1 if pos else 0

        if assigned_cnt == n:
            count += 1
            if first_sol is None:
                first_sol = tuple(assign)
            return

        if unit_var is not None:
            assign[unit_var] = unit_val
            backtrack(assigned_cnt + 1)
            assign[unit_var] = None
            return

        # Pick first unassigned variable
        var = assign.index(None)
        for val in (0, 1):
            assign[var] = val
            backtrack(assigned_cnt + 1)
            if count >= limit:
                assign[var] = None
                return
        assign[var] = None

    backtrack(0)
    return count, first_sol


# =============================================================================
# 2. Monomial Indexing & Bitmask Polynomial Arithmetic over F_2
# =============================================================================

class MonomialBasis:
    """Graded multilinear monomial basis up to degree d on n variables.
    Index 0 = constant 1; indices 1..n = x_0..x_{n-1}; then deg 2, deg 3, ...
    Higher degree -> higher index, so Gaussian elimination reducing from
    the highest index automatically eliminates high-degree terms first.
    """
    def __init__(self, n, d):
        self.n = n
        self.d = d
        self.monoms = []          # list of var-bitmasks
        self.mask_to_idx = {}     # var-bitmask -> index
        self.deg_end = {}         # degree k -> first index of degree k+1
        idx = 0
        for k in range(d + 1):
            for comb in combinations(range(n), k):
                m = 0
                for v in comb:
                    m |= (1 << v)
                self.monoms.append(m)
                self.mask_to_idx[m] = idx
                idx += 1
            self.deg_end[k] = idx
        self.size = idx
        self._mul_var = None

    def ensure_mul_table(self):
        if self._mul_var is not None:
            return
        limit = self.deg_end[self.d - 1] if self.d >= 1 else 0
        mul_var = [[0] * limit for _ in range(self.n)]
        m2i = self.mask_to_idx
        monoms = self.monoms
        for v in range(self.n):
            vbit = 1 << v
            row = mul_var[v]
            for i in range(limit):
                row[i] = m2i[monoms[i] | vbit]
        self._mul_var = mul_var

    def poly_from_clause_f2(self, clause):
        """Encode clause (l_1 v ... v l_k) as prod(1 - l_i) = 0 in F_2[x]/(x^2-x)."""
        terms = {0: 1}
        for v, pos in clause:
            vbit = 1 << v
            new_terms = {}
            if pos:
                for m, c in terms.items():
                    new_terms[m] = new_terms.get(m, 0) ^ c
                    m2 = m | vbit
                    new_terms[m2] = new_terms.get(m2, 0) ^ c
            else:
                for m, c in terms.items():
                    m2 = m | vbit
                    new_terms[m2] = new_terms.get(m2, 0) ^ c
            terms = {m: c for m, c in new_terms.items() if c}
        poly = 0
        m2i = self.mask_to_idx
        for m in terms:
            poly |= (1 << m2i[m])
        return poly

    def mul_poly_by_monom_f2(self, poly_bits, var_mask):
        res = 0
        m2i = self.mask_to_idx
        monoms = self.monoms
        p = poly_bits
        while p:
            lsb = p & -p
            idx = lsb.bit_length() - 1
            p ^= lsb
            res ^= (1 << m2i[monoms[idx] | var_mask])
        return res

    def mul_lowdeg_by_var_f2(self, poly_bits, v):
        mul_v = self._mul_var[v]
        res = 0
        p = poly_bits
        while p:
            lsb = p & -p
            idx = lsb.bit_length() - 1
            p ^= lsb
            res ^= (1 << mul_v[idx])
        return res


class F2LinearSystem:
    """Online graded Gaussian elimination over F_2 using Python int bitmasks."""
    def __init__(self, basis):
        self.basis = basis
        self.pivots = {}  # highest_bit_idx -> row_bitmask

    def add_row(self, row):
        pivots = self.pivots
        while row:
            msb = row.bit_length() - 1
            piv = pivots.get(msb)
            if piv is None:
                pivots[msb] = row
                return msb
            row ^= piv
        return -1

    def has_contradiction(self):
        return 0 in self.pivots

    def rank(self):
        return len(self.pivots)

    def rref(self):
        rref = dict(self.pivots)
        keys = sorted(rref.keys())
        for i, k in enumerate(keys):
            row = rref[k]
            for j in range(i):
                kj = keys[j]
                if (row >> kj) & 1:
                    row ^= rref[kj]
            rref[k] = row
        return rref

    def fixed_variables(self):
        """Return dict {var_idx: 0 or 1} for variables x_i fixed to a constant."""
        if self.has_contradiction():
            return {}
        rref = self.rref()
        fixed = {}
        for v in range(self.basis.n):
            idx = 1 + v
            row = rref.get(idx)
            if row is not None:
                rem = row ^ (1 << idx)
                if rem == 0:
                    fixed[v] = 0
                elif rem == 1:
                    fixed[v] = 1
        return fixed

    def find_ghost_solution(self):
        """If 1 != 0, return a vector v in {0,1}^N with v[0]=1 satisfying all rows."""
        if self.has_contradiction():
            return None
        rref = self.rref()
        N = self.basis.size
        v = [0] * N
        v[0] = 1
        for piv in sorted(rref.keys()):
            row = rref[piv]
            rem = row ^ (1 << piv)
            val = 0
            while rem:
                lsb = rem & -rem
                j = lsb.bit_length() - 1
                rem ^= lsb
                val ^= v[j]
            v[piv] = val
        return v

    def measure_multiplicative_leakage(self, v):
        """Count degree-2 leaks (v_{ij} != v_i v_j) and degree-3 leaks (v_{ijk} != v_i v_j v_k)."""
        if v is None:
            return None, None
        n = self.basis.n
        m2i = self.basis.mask_to_idx
        leaks2 = []
        leaks3 = []
        xv = [v[m2i[1 << i]] for i in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                xij = v[m2i[(1 << i) | (1 << j)]]
                if xij != (xv[i] & xv[j]):
                    leaks2.append((i, j, xv[i], xv[j], xij))
        if self.basis.d >= 3:
            for i in range(n):
                for j in range(i + 1, n):
                    for k in range(j + 1, n):
                        xijk = v[m2i[(1 << i) | (1 << j) | (1 << k)]]
                        if xijk != (xv[i] & xv[j] & xv[k]):
                            leaks3.append((i, j, k, xv[i], xv[j], xv[k], xijk))
        return leaks2, leaks3


def run_macaulay_f2(n, clauses, d):
    """Static Macaulay / XL of degree d over F_2."""
    basis = MonomialBasis(n, d)
    sys = F2LinearSystem(basis)
    for cl in clauses:
        k = len(cl)
        if k > d:
            continue
        base_poly = basis.poly_from_clause_f2(cl)
        cl_vars = {v for v, _ in cl}
        other_vars = [v for v in range(n) if v not in cl_vars]
        for r in range(d - k + 1):
            for comb in combinations(other_vars, r):
                mm = 0
                for v in comb:
                    mm |= (1 << v)
                row = basis.mul_poly_by_monom_f2(base_poly, mm)
                sys.add_row(row)
    return sys


def run_dynamic_pc_f2(n, clauses, d):
    """Exact Dynamic Polynomial Calculus closure of degree d over F_2."""
    basis = MonomialBasis(n, d)
    basis.ensure_mul_table()
    sys = F2LinearSystem(basis)
    low_limit = basis.deg_end[d - 1] if d >= 1 else 0
    queue = deque()

    for cl in clauses:
        if len(cl) > d:
            continue
        row = basis.poly_from_clause_f2(cl)
        msb = sys.add_row(row)
        if msb >= 0 and msb < low_limit:
            queue.append(sys.pivots[msb])

    while queue and not sys.has_contradiction():
        p = queue.popleft()
        for v in range(n):
            prod = basis.mul_lowdeg_by_var_f2(p, v)
            msb = sys.add_row(prod)
            if msb >= 0 and msb < low_limit:
                queue.append(sys.pivots[msb])
                if msb == 0:
                    break
    return sys


# =============================================================================
# 3. Sparse Gaussian Elimination over F_p (F_3, large prime ~ Q) & Exact Q
# =============================================================================

def poly_from_clause_modp(basis, clause, p, fourier=False):
    if not fourier:
        terms = {0: 1}
        for v, pos in clause:
            vbit = 1 << v
            new_terms = {}
            if pos:
                for m, c in terms.items():
                    new_terms[m] = (new_terms.get(m, 0) + c) % p
                    m2 = m | vbit
                    new_terms[m2] = (new_terms.get(m2, 0) - c) % p
            else:
                for m, c in terms.items():
                    m2 = m | vbit
                    new_terms[m2] = (new_terms.get(m2, 0) + c) % p
            terms = {m: c for m, c in new_terms.items() if c}
    else:
        terms = {0: 1}
        for v, pos in clause:
            vbit = 1 << v
            sgn = 1 if pos else (p - 1)
            new_terms = {}
            for m, c in terms.items():
                new_terms[m] = (new_terms.get(m, 0) + c) % p
                m2 = m ^ vbit
                new_terms[m2] = (new_terms.get(m2, 0) + c * sgn) % p
            terms = {m: c for m, c in new_terms.items() if c}

    m2i = basis.mask_to_idx
    return {m2i[m]: c for m, c in terms.items() if c}


class FpLinearSystem:
    """Online graded sparse Gaussian elimination over F_p."""
    def __init__(self, basis, p):
        self.basis = basis
        self.p = p
        self.pivots = {}

    def add_row(self, row):
        p = self.p
        pivots = self.pivots
        row = {k: v % p for k, v in row.items() if v % p != 0}
        while row:
            msb = max(row.keys())
            piv = pivots.get(msb)
            if piv is None:
                inv = pow(row[msb], p - 2, p)
                if inv != 1:
                    row = {k: (v * inv) % p for k, v in row.items()}
                pivots[msb] = row
                return msb
            factor = row[msb]
            for k, pv in piv.items():
                nv = (row.get(k, 0) - factor * pv) % p
                if nv:
                    row[k] = nv
                elif k in row:
                    del row[k]
        return -1

    def has_contradiction(self):
        return 0 in self.pivots

    def rank(self):
        return len(self.pivots)


def mul_sparse_modp(basis, poly, var_mask, p, fourier=False):
    m2i = basis.mask_to_idx
    monoms = basis.monoms
    res = {}
    for idx, c in poly.items():
        m = monoms[idx]
        m2 = (m ^ var_mask) if fourier else (m | var_mask)
        i2 = m2i[m2]
        nv = (res.get(i2, 0) + c) % p
        if nv:
            res[i2] = nv
        elif i2 in res:
            del res[i2]
    return res


def run_macaulay_modp(n, clauses, d, p, fourier=False):
    basis = MonomialBasis(n, d)
    sys = FpLinearSystem(basis, p)
    for cl in clauses:
        k = len(cl)
        if k > d:
            continue
        base_poly = poly_from_clause_modp(basis, cl, p, fourier=fourier)
        if not fourier:
            cl_vars = {v for v, _ in cl}
            other_vars = [v for v in range(n) if v not in cl_vars]
            for r in range(d - k + 1):
                for comb in combinations(other_vars, r):
                    mm = 0
                    for v in comb:
                        mm |= (1 << v)
                    row = mul_sparse_modp(basis, base_poly, mm, p, fourier=False)
                    sys.add_row(row)
        else:
            for r in range(d - k + 1):
                for comb in combinations(range(n), r):
                    mm = 0
                    for v in comb:
                        mm |= (1 << v)
                    row = mul_sparse_modp(basis, base_poly, mm, p, fourier=True)
                    sys.add_row(row)
    return sys


def run_dynamic_pc_modp(n, clauses, d, p, fourier=False):
    basis = MonomialBasis(n, d)
    sys = FpLinearSystem(basis, p)
    low_limit = basis.deg_end[d - 1] if d >= 1 else 0
    queue = deque()

    for cl in clauses:
        if len(cl) > d:
            continue
        row = poly_from_clause_modp(basis, cl, p, fourier=fourier)
        msb = sys.add_row(row)
        if msb >= 0 and msb < low_limit:
            queue.append(sys.pivots[msb])

    while queue and not sys.has_contradiction():
        poly = queue.popleft()
        for v in range(n):
            prod = mul_sparse_modp(basis, poly, 1 << v, p, fourier=fourier)
            msb = sys.add_row(prod)
            if msb >= 0 and msb < low_limit:
                queue.append(sys.pivots[msb])
                if msb == 0:
                    break
    return sys


def verify_macaulay_exact_Q(n, clauses, d):
    """Exact Gaussian elimination over Q (fractions.Fraction)."""
    basis = MonomialBasis(n, d)
    pivots = {}

    def add_row(row):
        row = {k: v for k, v in row.items() if v != 0}
        while row:
            msb = max(row.keys())
            piv = pivots.get(msb)
            if piv is None:
                lead = row[msb]
                row = {k: v / lead for k, v in row.items()}
                pivots[msb] = row
                return msb
            factor = row[msb]
            for k, pv in piv.items():
                nv = row.get(k, Fraction(0)) - factor * pv
                if nv != 0:
                    row[k] = nv
                elif k in row:
                    del row[k]
        return -1

    for cl in clauses:
        k = len(cl)
        if k > d:
            continue
        terms = {0: Fraction(1)}
        for v, pos in cl:
            vbit = 1 << v
            nt = {}
            if pos:
                for m, c in terms.items():
                    nt[m] = nt.get(m, Fraction(0)) + c
                    nt[m | vbit] = nt.get(m | vbit, Fraction(0)) - c
            else:
                for m, c in terms.items():
                    nt[m | vbit] = nt.get(m | vbit, Fraction(0)) + c
            terms = {m: c for m, c in nt.items() if c != 0}
        cl_vars = {v for v, _ in cl}
        other_vars = [v for v in range(n) if v not in cl_vars]
        for r in range(d - k + 1):
            for comb in combinations(other_vars, r):
                mm = 0
                for v in comb:
                    mm |= (1 << v)
                row = {}
                for m, c in terms.items():
                    idx = basis.mask_to_idx[m | mm]
                    row[idx] = row.get(idx, Fraction(0)) + c
                add_row(row)
    return (0 in pivots), len(pivots), basis.size


# =============================================================================
# 4. Construction 2: Strong Quadratization to Degree 2 over F_2
# =============================================================================

def run_strong_quadratization_f2(n, clauses, dynamic=False, all_pairs=False):
    """Reduce 3-SAT to degree-2 system over F_2 via z_{ij} = x_i x_j and its full
    degree-2 Boolean ideal: z + x_u x_v = 0, z x_u + z = 0, z x_v + z = 0.
    If all_pairs=True, also add all triple-associativity equations z_{ij} x_k = z_{ik} x_j.
    """
    pair_to_z = {}
    if all_pairs:
        for i in range(n):
            for j in range(i + 1, n):
                pair_to_z[(i, j)] = n + len(pair_to_z)
    else:
        pair_counts = {}
        for cl in clauses:
            if len(cl) == 3:
                vs = sorted(v for v, _ in cl)
                for p in ((vs[0], vs[1]), (vs[0], vs[2]), (vs[1], vs[2])):
                    pair_counts[p] = pair_counts.get(p, 0) + 1
        for cl in clauses:
            if len(cl) == 3:
                vs = sorted(v for v, _ in cl)
                cands = [(vs[0], vs[1]), (vs[0], vs[2]), (vs[1], vs[2])]
                chosen = next((c for c in cands if c in pair_to_z), None)
                if chosen is None:
                    chosen = max(cands, key=lambda c: pair_counts[c])
                    pair_to_z[chosen] = n + len(pair_to_z)

    num_z = len(pair_to_z)
    N_vars = n + num_z
    basis = MonomialBasis(N_vars, 2)
    m2i = basis.mask_to_idx

    def term_bit(*vars_list):
        mask = 0
        for v in vars_list:
            mask |= (1 << v)
        return 1 << m2i[mask]

    eqs = []
    for (u, v), z in pair_to_z.items():
        eqs.append(term_bit(z) ^ term_bit(u, v))
        eqs.append(term_bit(z, u) ^ term_bit(z))
        eqs.append(term_bit(z, v) ^ term_bit(z))

    if all_pairs:
        for i in range(n):
            for j in range(i + 1, n):
                for k in range(j + 1, n):
                    zij = pair_to_z[(i, j)]
                    zik = pair_to_z[(i, k)]
                    zjk = pair_to_z[(j, k)]
                    eqs.append(term_bit(zij, k) ^ term_bit(zik, j))
                    eqs.append(term_bit(zij, k) ^ term_bit(zjk, i))

    for cl in clauses:
        if len(cl) <= 2:
            eqs.append(basis.poly_from_clause_f2(cl))
        elif len(cl) == 3:
            cl_sorted = sorted(cl, key=lambda t: t[0])
            (v0, p0), (v1, p1), (v2, p2) = cl_sorted
            pair_options = [
                ((v0, v1), p0, p1, v2, p2),
                ((v0, v2), p0, p2, v1, p1),
                ((v1, v2), p1, p2, v0, p0),
            ]
            used = pair_options if all_pairs else [opt for opt in pair_options if opt[0] in pair_to_z][:1]
            for (u, v), pu, pv, w, pw in used:
                z = pair_to_z[(u, v)]
                if pu and pv:
                    lin_terms = [0, 1 << u, 1 << v, 1 << z]
                elif pu and not pv:
                    lin_terms = [1 << v, 1 << z]
                elif not pu and pv:
                    lin_terms = [1 << u, 1 << z]
                else:
                    lin_terms = [1 << z]
                poly = 0
                wbit = 1 << w
                for tm in lin_terms:
                    if pw:
                        poly ^= (1 << m2i[tm])
                        poly ^= (1 << m2i[tm | wbit])
                    else:
                        poly ^= (1 << m2i[tm | wbit])
                eqs.append(poly)

    sys = F2LinearSystem(basis)
    if not dynamic:
        for e in eqs:
            sys.add_row(e)
    else:
        basis.ensure_mul_table()
        low_limit = basis.deg_end[1]
        queue = deque()
        for e in eqs:
            msb = sys.add_row(e)
            if msb >= 0 and msb < low_limit:
                queue.append(sys.pivots[msb])
        while queue and not sys.has_contradiction():
            p = queue.popleft()
            for v in range(N_vars):
                prod = basis.mul_lowdeg_by_var_f2(p, v)
                msb = sys.add_row(prod)
                if msb >= 0 and msb < low_limit:
                    queue.append(sys.pivots[msb])
                    if msb == 0:
                        break
    return sys, num_z


# =============================================================================
# 5. Benchmark Generators
# =============================================================================

def minimal_counterexample_n4_m9():
    """Minimal UNSAT 3-CNF on n=4 vars, m=9 clauses fooling Static Macaulay M_3
    over EVERY field (F_2, F_3, Q).

    Component K = {0000, 0001, 0011} (in (x1,x2,x3,x4) order) is covered by 2 edges;
    the remaining 13 vertices of Q_4 are covered by 7 edges disjoint from K.
    Universal ghost functional over ANY ring R:
      phi(f) = f(0,0,0,0) - f(0,0,0,1) + f(0,0,1,1)
    satisfies phi(f_C) = 0 for all 9 clauses and phi(1) = 1,
    while leaking on (x3, x4): phi(x3)=1, phi(x4)=0, yet phi(x3*x4)=1 != 1*0.
    """
    def edge_to_clause(a, b):
        diff = a ^ b
        assert diff and (diff & (diff - 1)) == 0
        cl = []
        for i in range(4):
            if (diff >> i) & 1:
                continue
            bit_i = (a >> i) & 1
            cl.append((i, bit_i == 0))
        return cl

    # bit i = x_{i+1}: 0b1000 means (x1=0, x2=0, x3=0, x4=1)
    edges_K = [
        (0b0000, 0b1000),  # forbids (0,0,0,0) and (0,0,0,1)
        (0b1000, 0b1100),  # forbids (0,0,0,1) and (0,0,1,1)
    ]
    edges_rest = [
        (0b0001, 0b0011),
        (0b0010, 0b0110),
        (0b0100, 0b0101),
        (0b0111, 0b1111),
        (0b1001, 0b1011),
        (0b1010, 0b1110),
        (0b1101, 0b1111),
    ]
    all_edges = edges_K + edges_rest
    assert {v for e in all_edges for v in e} == set(range(16))
    return 4, [edge_to_clause(a, b) for a, b in all_edges]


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


def generate_tseitin_mod2_3cnf(graph_edges, charges):
    n = len(graph_edges)
    inc = {}
    for idx, (u, v) in enumerate(graph_edges):
        inc.setdefault(u, []).append(idx)
        inc.setdefault(v, []).append(idx)
    clauses = []
    for v, evars in sorted(inc.items()):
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
    return n, clauses


def generate_tseitin_mod3_k33_3cnf():
    n = 9
    constraints = [([3*i, 3*i+1, 3*i+2], 0) for i in range(3)]
    constraints += [([j, 3+j, 6+j], 1 if j == 2 else 0) for j in range(3)]
    clauses = []
    for evars, target in constraints:
        for a0 in (0, 1):
            for a1 in (0, 1):
                for a2 in (0, 1):
                    if (a0 + a1 + a2) % 3 != target:
                        clauses.append([
                            (evars[0], a0 == 0),
                            (evars[1], a1 == 0),
                            (evars[2], a2 == 0),
                        ])
    return n, clauses


def generate_php(pigeons, holes):
    n = pigeons * holes
    def var(i, j):
        return i * holes + j
    clauses = []
    for i in range(pigeons):
        clauses.append([(var(i, j), True) for j in range(holes)])
    for j in range(holes):
        for i1 in range(pigeons):
            for i2 in range(i1 + 1, pigeons):
                clauses.append([(var(i1, j), False), (var(i2, j), False)])
    return n, clauses


# =============================================================================
# 6. Main Experimental Suite
# =============================================================================

def main():
    t0 = time.time()
    P_BIG = 1000003

    print("=" * 88)
    print("PATH 1 EXPERIMENT: LINEARIZATION OF 3-SAT & REDUCTION TO GAUSSIAN ELIMINATION")
    print("=" * 88)

    # -------------------------------------------------------------------------
    # EXP 1: Minimal Counterexample (n=4, m=9) + Explicit Universal Ghost
    # -------------------------------------------------------------------------
    print("\n[EXP 1] MINIMAL COUNTEREXAMPLE TO STATIC LINEARIZATION M_3 (n=4, m=9)")
    print("-" * 88)
    n4, cl4 = minimal_counterexample_n4_m9()
    cnt4, _ = eval_cnf_count(n4, cl4, limit=1)
    assert cnt4 == 0

    m3_f2 = run_macaulay_f2(n4, cl4, 3)
    m4_f2 = run_macaulay_f2(n4, cl4, 4)
    pc3_f2 = run_dynamic_pc_f2(n4, cl4, 3)
    m3_f3 = run_macaulay_modp(n4, cl4, 3, 3)
    m3_q_u, m3_q_r, m3_q_c = verify_macaulay_exact_Q(n4, cl4, 3)
    m4_q_u, m4_q_r, m4_q_c = verify_macaulay_exact_Q(n4, cl4, 4)
    q2_s, q2_nz = run_strong_quadratization_f2(n4, cl4, dynamic=False)
    q2_d, _ = run_strong_quadratization_f2(n4, cl4, dynamic=True)

    print(f"Formula: n={n4}, m={len(cl4)}, UNSAT (proven minimal: n=3 always refuted at d=3; m=8 on n=4 is a matching, also refuted at d=3)")
    for idx, cl in enumerate(cl4, 1):
        s = " v ".join((f"x{v+1}" if pos else f"~x{v+1}") for v, pos in cl)
        print(f"  C{idx}: ({s})")

    print(f"Static M_3 (F_2):    1=0? {m3_f2.has_contradiction()} | rank={m3_f2.rank()}/{m3_f2.basis.size} (nullity={m3_f2.basis.size - m3_f2.rank()})")
    print(f"Static M_3 (F_3):    1=0? {m3_f3.has_contradiction()} | rank={m3_f3.rank()}/{m3_f3.basis.size}")
    print(f"Static M_3 (exact Q):1=0? {m3_q_u} | rank={m3_q_r}/{m3_q_c}")
    print(f"Dynamic PC_3 (F_2):  1=0? {pc3_f2.has_contradiction()} | rank={pc3_f2.rank()}/{pc3_f2.basis.size}")
    print(f"Static M_4 (F_2 / Q):1=0? {m4_f2.has_contradiction()} / {m4_q_u} | rank={m4_f2.rank()}/{m4_f2.basis.size}")
    print(f"Strong Quad d=2 (z={q2_nz}): Static 1=0? {q2_s.has_contradiction()} (rank {q2_s.rank()}/{q2_s.basis.size}) | Dynamic 1=0? {q2_d.has_contradiction()}")

    # Verify explicit universal ghost phi(f) = f(0,0,0,0) - f(0,0,0,1) + f(0,0,1,1) over Z
    pts = [(0, 0, 0, 0, +1), (0, 0, 0, 1, -1), (0, 0, 1, 1, +1)]
    def eval_phi_clause(cl):
        total = 0
        for x1, x2, x3, x4, w in pts:
            xs = (x1, x2, x3, x4)
            prod = 1
            for v, pos in cl:
                prod *= (1 - xs[v]) if pos else xs[v]
            total += w * prod
        return total

    assert all(eval_phi_clause(cl) == 0 for cl in cl4)
    phi_vals = {}
    for name, fn in [
        ("1", lambda x: 1),
        ("x1", lambda x: x[0]), ("x2", lambda x: x[1]),
        ("x3", lambda x: x[2]), ("x4", lambda x: x[3]),
        ("x3*x4", lambda x: x[2] * x[3]),
    ]:
        phi_vals[name] = sum(w * fn((x1, x2, x3, x4)) for x1, x2, x3, x4, w in pts)
    print(f"Explicit universal ghost phi(f) = f(0000) - f(0001) + f(0011) (valid over F_2, F_3, Q, Z):")
    print(f"  phi(f_C) = 0 for all 9 clauses; phi(1) = {phi_vals['1']}")
    print(f"  phi(x1,x2,x3,x4) = ({phi_vals['x1']}, {phi_vals['x2']}, {phi_vals['x3']}, {phi_vals['x4']}), "
          f"YET phi(x3*x4) = {phi_vals['x3*x4']} != phi(x3)*phi(x4) = {phi_vals['x3']}*{phi_vals['x4']} = {phi_vals['x3']*phi_vals['x4']}!")

    # -------------------------------------------------------------------------
    # EXP 1B: Minimal Random UNSAT 3-CNF Fooling Dynamic PC_3 (n=10, MUS)
    # -------------------------------------------------------------------------
    print("\n[EXP 1B] MINIMAL RANDOM UNSAT 3-CNF FOOLING DYNAMIC PC_3 OVER F_2, F_3, Q")
    print("-" * 88)
    rng_min = random.Random(12345)
    mus_pc3 = None
    for _ in range(3000):
        cl = generate_random_3sat(10, 43, rng_min)
        c, _ = eval_cnf_count(10, cl, limit=1)
        if c != 0:
            continue
        p3 = run_dynamic_pc_f2(10, cl, 3)
        if not p3.has_contradiction():
            # Prune to Minimal Unsatisfiable Subformula (MUS)
            pruned = list(cl)
            i = 0
            while i < len(pruned):
                cand = pruned[:i] + pruned[i+1:]
                cc, _ = eval_cnf_count(10, cand, limit=1)
                if cc == 0:
                    pruned = cand
                else:
                    i += 1
            p3_pr = run_dynamic_pc_f2(10, pruned, 3)
            if not p3_pr.has_contradiction():
                mus_pc3 = (10, pruned, p3_pr)
                break
    assert mus_pc3 is not None
    n_m, cl_m, pc3_m = mus_pc3
    pc3_m_f3 = run_dynamic_pc_modp(n_m, cl_m, 3, 3)
    pc3_m_q = run_dynamic_pc_modp(n_m, cl_m, 3, P_BIG)
    pc4_m = run_dynamic_pc_f2(n_m, cl_m, 4)
    m4_m = run_macaulay_f2(n_m, cl_m, 4)
    m5_m = run_macaulay_f2(n_m, cl_m, 5)
    gh_m = pc3_m.find_ghost_solution()
    lk2_m, lk3_m = pc3_m.measure_multiplicative_leakage(gh_m)
    tot2 = n_m * (n_m - 1) // 2
    tot3 = n_m * (n_m - 1) * (n_m - 2) // 6
    print(f"Found MUS UNSAT 3-CNF at n={n_m}, m={len(cl_m)}:")
    print(f"  Dynamic PC_3 (F_2): 1=0? {pc3_m.has_contradiction()} | rank={pc3_m.rank()}/{pc3_m.basis.size} | "
          f"ghost leaks: deg2={len(lk2_m)}/{tot2}, deg3={len(lk3_m)}/{tot3}")
    print(f"  Dynamic PC_3 (F_3): 1=0? {pc3_m_f3.has_contradiction()} | rank={pc3_m_f3.rank()}/{pc3_m_f3.basis.size}")
    print(f"  Dynamic PC_3 (Q):   1=0? {pc3_m_q.has_contradiction()} | rank={pc3_m_q.rank()}/{pc3_m_q.basis.size}")
    print(f"  Static M_4   (F_2): 1=0? {m4_m.has_contradiction()} | rank={m4_m.rank()}/{m4_m.basis.size}")
    print(f"  Static M_5   (F_2): 1=0? {m5_m.has_contradiction()} | rank={m5_m.rank()}/{m5_m.basis.size}")
    print(f"  Dynamic PC_4 (F_2): 1=0? {pc4_m.has_contradiction()} | rank={pc4_m.rank()}/{pc4_m.basis.size}")

    # -------------------------------------------------------------------------
    # EXP 2: Random 3-SAT at Critical Point (m/n ~ 4.26): UNSAT Scaling n=6..16
    # -------------------------------------------------------------------------
    print("\n[EXP 2] RANDOM 3-SAT AT CRITICAL RATIO (m/n ~ 4.26): UNSAT REFUTATION RATE")
    print("-" * 88)
    rng = random.Random(42)
    ns_unsat = [6, 8, 10, 12, 14, 16]
    num_per_n = 10

    header = (f"{'n':>2} {'m':>3} | {'Q2_s':>5} {'Q2_d':>5} | "
              f"{'M3':>5} {'M4':>5} {'M5':>5} | "
              f"{'PC3':>5} {'PC4':>5} | "
              f"{'r3/N3':>6} {'r4/N4':>6} {'lk2':>5} {'lk3':>5}")
    print(header)
    print("-" * len(header))

    unsat_bank = {}
    sat_bank = {}

    for n in ns_unsat:
        m = round(4.26 * n)
        unsat_list = []
        uniq_sat_list = []
        want_sat = 5 if n <= 12 else 0
        attempts = 0
        while (len(unsat_list) < num_per_n or len(uniq_sat_list) < want_sat) and attempts < 8000:
            attempts += 1
            cl = generate_random_3sat(n, m, rng)
            cnt, sol = eval_cnf_count(n, cl, limit=2)
            if cnt == 0 and len(unsat_list) < num_per_n:
                unsat_list.append(cl)
            elif cnt == 1 and len(uniq_sat_list) < want_sat:
                uniq_sat_list.append((cl, sol))
        unsat_bank[n] = unsat_list
        if want_sat:
            sat_bank[n] = uniq_sat_list

        q2s_ok = q2d_ok = 0
        m3_ok = m4_ok = m5_ok = 0
        pc3_ok = pc4_ok = 0
        r3_ratios, r4_ratios, lk2_counts, lk3_counts = [], [], [], []

        for cl in unsat_list:
            if n <= 12:
                q2s, _ = run_strong_quadratization_f2(n, cl, dynamic=False)
                q2d, _ = run_strong_quadratization_f2(n, cl, dynamic=True)
                if q2s.has_contradiction(): q2s_ok += 1
                if q2d.has_contradiction(): q2d_ok += 1

            s3 = run_macaulay_f2(n, cl, 3)
            r3_ratios.append(s3.rank() / s3.basis.size)
            if s3.has_contradiction():
                m3_ok += 1
                lk2_counts.append(0)
                lk3_counts.append(0)
            else:
                gh = s3.find_ghost_solution()
                lk2, lk3 = s3.measure_multiplicative_leakage(gh)
                lk2_counts.append(len(lk2))
                lk3_counts.append(len(lk3))

            s4 = run_macaulay_f2(n, cl, 4)
            r4_ratios.append(s4.rank() / s4.basis.size)
            if s4.has_contradiction():
                m4_ok += 1

            if n <= 12:
                if s4.has_contradiction():
                    m5_ok += 1
                else:
                    s5 = run_macaulay_f2(n, cl, 5)
                    if s5.has_contradiction():
                        m5_ok += 1

            p3 = run_dynamic_pc_f2(n, cl, 3)
            if p3.has_contradiction():
                pc3_ok += 1
                pc4_ok += 1
            else:
                p4 = run_dynamic_pc_f2(n, cl, 4)
                if p4.has_contradiction():
                    pc4_ok += 1

        k = len(unsat_list)
        q2s_str = f"{q2s_ok:>2}/{k:<2}" if n <= 12 else "  -  "
        q2d_str = f"{q2d_ok:>2}/{k:<2}" if n <= 12 else "  -  "
        m5_str = f"{m5_ok:>2}/{k:<2}" if n <= 12 else "  -  "
        print(f"{n:>2} {m:>3} | {q2s_str} {q2d_str} | "
              f"{m3_ok:>2}/{k:<2} {m4_ok:>2}/{k:<2} {m5_str} | "
              f"{pc3_ok:>2}/{k:<2} {pc4_ok:>2}/{k:<2} | "
              f"{sum(r3_ratios)/k:>6.3f} {sum(r4_ratios)/k:>6.3f} "
              f"{sum(lk2_counts)/k:>5.1f} {sum(lk3_counts)/k:>5.1f}")

    # -------------------------------------------------------------------------
    # EXP 3: Unique-SAT Variable Fixing & Nullity Analysis
    # -------------------------------------------------------------------------
    print("\n[EXP 3] UNIQUE-SAT INSTANCES (m/n ~ 4.26): VARIABLE FIXING & NULLITY")
    print("-" * 88)
    print(f"{'n':>2} {'m':>3} | {'M3 fix':>8} {'M4 fix':>8} {'M5 fix':>8} | "
          f"{'PC3 fix':>8} {'PC4 fix':>8} | {'null(M3)':>8} {'null(M4)':>8} {'null(M5)':>8}")
    print("-" * 88)
    for n in [6, 8, 10, 12]:
        m = round(4.26 * n)
        sats = sat_bank[n]
        k = len(sats)
        f_m3 = f_m4 = f_m5 = f_pc3 = f_pc4 = 0
        nu3 = nu4 = nu5 = 0
        for cl, sol in sats:
            s3 = run_macaulay_f2(n, cl, 3)
            s4 = run_macaulay_f2(n, cl, 4)
            s5 = run_macaulay_f2(n, cl, 5)
            p3 = run_dynamic_pc_f2(n, cl, 3)
            p4 = run_dynamic_pc_f2(n, cl, 4)

            fx3, fx4, fx5 = s3.fixed_variables(), s4.fixed_variables(), s5.fixed_variables()
            fpx3, fpx4 = p3.fixed_variables(), p4.fixed_variables()
            for fx in (fx3, fx4, fx5, fpx3, fpx4):
                for v, val in fx.items():
                    assert sol[v] == val

            f_m3 += len(fx3)
            f_m4 += len(fx4)
            f_m5 += len(fx5)
            f_pc3 += len(fpx3)
            f_pc4 += len(fpx4)
            nu3 += (s3.basis.size - s3.rank())
            nu4 += (s4.basis.size - s4.rank())
            nu5 += (s5.basis.size - s5.rank())

        print(f"{n:>2} {m:>3} | {f_m3/k:>5.1f}/{n:<2} {f_m4/k:>5.1f}/{n:<2} {f_m5/k:>5.1f}/{n:<2} | "
              f"{f_pc3/k:>5.1f}/{n:<2} {f_pc4/k:>5.1f}/{n:<2} | "
              f"{nu3/k:>8.1f} {nu4/k:>8.1f} {nu5/k:>8.1f}")

    # -------------------------------------------------------------------------
    # EXP 4: Structured Benchmarks — Field Separation & Universal Barriers
    # -------------------------------------------------------------------------
    print("\n[EXP 4] STRUCTURED UNSAT 3-CNFs: F_2 vs F_3 vs Q (+ Fourier Basis Invariance)")
    print("-" * 98)

    k4_edges = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
    ts_k4 = generate_tseitin_mod2_3cnf(k4_edges, {0:1, 1:0, 2:0, 3:0})

    k33_edges = [(i, 3+j) for i in range(3) for j in range(3)]
    ts_k33 = generate_tseitin_mod2_3cnf(k33_edges, {0:1, 1:0, 2:0, 3:0, 4:0, 5:0})

    heawood_edges = [(i, 7 + (i + k) % 7) for i in range(7) for k in (0, 1, 3)]
    ts_heawood = generate_tseitin_mod2_3cnf(heawood_edges, {v: (1 if v == 0 else 0) for v in range(14)})

    ts_mod3_k33 = generate_tseitin_mod3_k33_3cnf()
    php23 = generate_php(3, 2)
    php34 = generate_php(4, 3)

    structured = [
        ("Tseitin2(K4)",      ts_k4,       [3, 4],    True),
        ("Tseitin2(K3,3)",    ts_k33,      [3, 4, 5], True),
        ("Tseitin2(Heawood)", ts_heawood,  [3],       False),  # n=21 (skip brute-force SAT check)
        ("Tseitin3(K3,3)",    ts_mod3_k33, [3, 4],    True),
        ("PHP_2^3",           php23,       [2, 3],    True),
        ("PHP_3^4 (3CNF)",    php34,       [3, 4],    True),
    ]

    print(f"{'Instance':<18} {'n':>2} {'m':>2} {'d':>2} {'N_cols':>6} | "
          f"{'M_d(F2)':>9} {'PC_d(F2)':>9} | {'M_d(F3)':>9} {'PC_d(F3)':>9} | "
          f"{'M_d(Q)':>9} {'PC_d(Q)':>9} {'Four(Q)':>9}")
    print("-" * 108)

    for name, (n_s, cl_s), degs, check_sat in structured:
        if check_sat:
            c_chk, _ = eval_cnf_count(n_s, cl_s, limit=1)
            assert c_chk == 0
        for d in degs:
            mf2 = run_macaulay_f2(n_s, cl_s, d)
            pf2 = run_dynamic_pc_f2(n_s, cl_s, d)
            mf3 = run_macaulay_modp(n_s, cl_s, d, 3)
            pf3 = run_dynamic_pc_modp(n_s, cl_s, d, 3)
            mq  = run_macaulay_modp(n_s, cl_s, d, P_BIG)
            pq  = run_dynamic_pc_modp(n_s, cl_s, d, P_BIG)
            if n_s <= 12 and d <= 3:
                mfour = run_macaulay_modp(n_s, cl_s, d, P_BIG, fourier=True)
                four_str = f"{'YES' if mfour.has_contradiction() else 'no'}:{mfour.rank()}"
                assert mfour.rank() == mq.rank() and mfour.has_contradiction() == mq.has_contradiction()
            else:
                four_str = "(skip)"

            def fmt(sys_obj):
                tag = "YES" if sys_obj.has_contradiction() else "no"
                return f"{tag}:{sys_obj.rank()}"

            print(f"{name:<18} {n_s:>2} {len(cl_s):>2} {d:>2} {mf2.basis.size:>6} | "
                  f"{fmt(mf2):>9} {fmt(pf2):>9} | {fmt(mf3):>9} {fmt(pf3):>9} | "
                  f"{fmt(mq):>9} {fmt(pq):>9} {four_str:>9}")

    # -------------------------------------------------------------------------
    # EXP 5: Random 3-SAT UNSAT Field Comparison (F_2 vs F_3 vs Q)
    # -------------------------------------------------------------------------
    print("\n[EXP 5] RANDOM 3-SAT UNSAT: FIELD COMPARISON (F_2 vs F_3 vs Q)")
    print("-" * 88)
    for n in (8, 10, 12):
        lst = unsat_bank[n]
        k = len(lst)
        degs = (3, 4) if n <= 10 else (3,)
        for d in degs:
            c_m_f2 = sum(1 for cl in lst if run_macaulay_f2(n, cl, d).has_contradiction())
            c_m_f3 = sum(1 for cl in lst if run_macaulay_modp(n, cl, d, 3).has_contradiction())
            c_m_q  = sum(1 for cl in lst if run_macaulay_modp(n, cl, d, P_BIG).has_contradiction())
            c_p_f2 = sum(1 for cl in lst if run_dynamic_pc_f2(n, cl, d).has_contradiction())
            c_p_f3 = sum(1 for cl in lst if run_dynamic_pc_modp(n, cl, d, 3).has_contradiction())
            c_p_q  = sum(1 for cl in lst if run_dynamic_pc_modp(n, cl, d, P_BIG).has_contradiction())
            print(f"n={n:>2}, d={d} | Static M_d: F_2={c_m_f2}/{k}, F_3={c_m_f3}/{k}, Q={c_m_q}/{k} "
                  f"| Dynamic PC_d: F_2={c_p_f2}/{k}, F_3={c_p_f3}/{k}, Q={c_p_q}/{k}")

    # -------------------------------------------------------------------------
    # EXP 6: Strong Quadratization vs All-Pairs Quadratization
    # -------------------------------------------------------------------------
    print("\n[EXP 6] QUADRATIZATION (DEGREE 2 IN (x,z)) vs STANDARD MACAULAY M_3 / M_4")
    print("-" * 88)
    for n in (6, 8, 10):
        cl0 = unsat_bank[n][0]
        q_sp_s, nz_sp = run_strong_quadratization_f2(n, cl0, dynamic=False, all_pairs=False)
        q_sp_d, _     = run_strong_quadratization_f2(n, cl0, dynamic=True,  all_pairs=False)
        q_ap_s, nz_ap = run_strong_quadratization_f2(n, cl0, dynamic=False, all_pairs=True)
        q_ap_d = run_strong_quadratization_f2(n, cl0, dynamic=True, all_pairs=True)[0] if n <= 6 else None
        m3 = run_macaulay_f2(n, cl0, 3)
        m4 = run_macaulay_f2(n, cl0, 4)
        print(f"n={n} (critical UNSAT #0, m={len(cl0)}):")
        print(f"  Sparse Quad d=2    (z={nz_sp:>2}, cols={q_sp_s.basis.size:>4}): "
              f"Static 1=0? {str(q_sp_s.has_contradiction()):<5} (rank {q_sp_s.rank():>4}) | "
              f"Dynamic 1=0? {str(q_sp_d.has_contradiction()):<5} (rank {q_sp_d.rank():>4})")
        ap_d_str = f"Dynamic 1=0? {q_ap_d.has_contradiction()} (rank {q_ap_d.rank()})" if q_ap_d else "(Dynamic skipped: cols=O(n^4))"
        print(f"  All-Pairs Quad d=2 (z={nz_ap:>2}, cols={q_ap_s.basis.size:>4}): "
              f"Static 1=0? {str(q_ap_s.has_contradiction()):<5} (rank {q_ap_s.rank():>4}) | {ap_d_str}")
        print(f"  Standard M_3       (       cols={m3.basis.size:>4}): 1=0? {str(m3.has_contradiction()):<5} (rank {m3.rank():>4})")
        print(f"  Standard M_4       (       cols={m4.basis.size:>4}): 1=0? {str(m4.has_contradiction()):<5} (rank {m4.rank():>4})")

    print(f"\nCompleted in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
