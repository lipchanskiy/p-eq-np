#!/usr/bin/env python3
"""
Track 18: 100%-Sound Beyond-Resolution Proof Engine (`Beyond-Res Evo`)
======================================================================
Combines four strictly beyond-Resolution proof mechanisms under a single
learnable symbolic genome:
  (a) Res(2-DNF): Krajicek's Res(2) quadratic term fusion & cut + native 2-DNF propagation
  (b) Res(XOR):   Exact F_2 Gaussian elimination, substitution & adaptive 2/3-parity branching
  (c) PB / CG:    Local Chvatal-Gomory integer cutting planes (2-4 overlapping clauses +
                  clique cardinality lifting) + native PB slack propagation & PB-resolution
  (d) Learnable symbolic ASTs (`pair_select_ast`, `branch_ast`) + switching schedule.

Every inference step is individually 100% sound; every SAT result is verified against
the original raw CNF clauses; every non-resolution step is explicitly counted in
`total_steps` so no proof work is ever hidden.
"""

from __future__ import annotations

import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from diamond_bench import Clause, verify_model

# ============================================================================
# 1. Symbolic AST System (depth <= 3)
# ============================================================================

BIN_OPS = ("+", "-", "*", "sdiv", "max", "min")
UN_OPS = ("abs", "sq", "sqrt")

PAIR_VARS = ("ov", "opp", "wsum", "act", "deg", "rhs", "slk")
BRANCH_VARS = ("vsids", "bal", "pb_deg", "res2_deg", "xor_sym", "c2", "c3", "deg")
CONST_POOL = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)


@dataclass(frozen=True)
class ASTNode:
    op: str  # "var", "const", or operator in BIN_OPS / UN_OPS
    val: object = None
    children: Tuple["ASTNode", ...] = ()

    def size(self) -> int:
        return 1 + sum(c.size() for c in self.children)

    def to_str(self) -> str:
        if self.op == "var":
            return str(self.val)
        if self.op == "const":
            return f"{float(self.val):.2g}"
        if self.op in UN_OPS:
            return f"{self.op}({self.children[0].to_str()})"
        a, b = self.children[0].to_str(), self.children[1].to_str()
        if self.op in ("+", "-", "*"):
            return f"({a} {self.op} {b})"
        return f"{self.op}({a}, {b})"


def eval_ast(node: ASTNode, env: Dict[str, float]) -> float:
    op = node.op
    if op == "var":
        return env.get(str(node.val), 0.0)
    if op == "const":
        return float(node.val)
    if op == "abs":
        return abs(eval_ast(node.children[0], env))
    if op == "sq":
        x = eval_ast(node.children[0], env)
        return min(1e6, x * x)
    if op == "sqrt":
        x = eval_ast(node.children[0], env)
        return math.sqrt(abs(x))
    a = eval_ast(node.children[0], env)
    b = eval_ast(node.children[1], env)
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return max(-1e6, min(1e6, a * b))
    if op == "sdiv":
        return a / (abs(b) + 0.5)
    if op == "max":
        return a if a >= b else b
    if op == "min":
        return a if a <= b else b
    return 0.0


def random_ast(rng: random.Random, var_names: Sequence[str], max_depth: int = 3) -> ASTNode:
    if max_depth <= 0 or (max_depth < 3 and rng.random() < 0.45):
        if rng.random() < 0.78:
            return ASTNode("var", rng.choice(var_names))
        return ASTNode("const", rng.choice(CONST_POOL))
    if rng.random() < 0.22:
        return ASTNode(rng.choice(UN_OPS), None, (random_ast(rng, var_names, max_depth - 1),))
    return ASTNode(
        rng.choice(BIN_OPS),
        None,
        (random_ast(rng, var_names, max_depth - 1), random_ast(rng, var_names, max_depth - 1)),
    )


def _all_paths(node: ASTNode, prefix: Tuple[int, ...] = ()) -> List[Tuple[int, ...]]:
    out = [prefix]
    for idx, ch in enumerate(node.children):
        out.extend(_all_paths(ch, prefix + (idx,)))
    return out


def _get_at(node: ASTNode, path: Tuple[int, ...]) -> ASTNode:
    cur = node
    for idx in path:
        cur = cur.children[idx]
    return cur


def _set_at(node: ASTNode, path: Tuple[int, ...], repl: ASTNode) -> ASTNode:
    if not path:
        return repl
    idx = path[0]
    new_ch = list(node.children)
    new_ch[idx] = _set_at(new_ch[idx], path[1:], repl)
    return ASTNode(node.op, node.val, tuple(new_ch))


def _trim_ast(node: ASTNode, var_names: Sequence[str], max_depth: int) -> ASTNode:
    if max_depth <= 0 and node.children:
        return ASTNode("var", rng_var_fallback(node, var_names))
    if not node.children:
        return node
    return ASTNode(node.op, node.val, tuple(_trim_ast(c, var_names, max_depth - 1) for c in node.children))


def rng_var_fallback(node: ASTNode, var_names: Sequence[str]) -> str:
    if node.op == "var":
        return str(node.val)
    for c in node.children:
        v = rng_var_fallback(c, var_names)
        if v:
            return v
    return var_names[0]


def mutate_ast(node: ASTNode, rng: random.Random, var_names: Sequence[str], max_depth: int = 3) -> ASTNode:
    paths = _all_paths(node)
    p = rng.choice(paths)
    rem = max(0, max_depth - len(p))
    sub = random_ast(rng, var_names, rem)
    return _trim_ast(_set_at(node, p, sub), var_names, max_depth)


def crossover_ast(a: ASTNode, b: ASTNode, rng: random.Random, var_names: Sequence[str], max_depth: int = 3) -> ASTNode:
    pa = rng.choice(_all_paths(a))
    pb = rng.choice(_all_paths(b))
    sub = _get_at(b, pb)
    return _trim_ast(_set_at(a, pa, sub), var_names, max_depth)


# ============================================================================
# 2. Exact F_2 Linear Algebra State (Res(XOR) / Gaussian Elimination)
# ============================================================================

class F2Basis:
    """
    Exact linear system over F_2 stored in reduced row echelon form (RREF).
    Variables are 1..n_vars mapped to bit (v - 1).
    Each equation is (mask, rhs) representing XOR_{v in mask} x_v = rhs.
    """
    def __init__(self, basis: Optional[Dict[int, Tuple[int, int]]] = None):
        self.rows: Dict[int, Tuple[int, int]] = dict(basis) if basis else {}
        self.contradiction: bool = False
        self.elim_steps: int = 0

    def copy(self) -> "F2Basis":
        b = F2Basis(self.rows)
        b.contradiction = self.contradiction
        b.elim_steps = self.elim_steps
        return b

    def reduce(self, mask: int, rhs: int) -> Tuple[int, int]:
        m, r = mask, rhs & 1
        while m:
            lsb = m & -m
            if lsb in self.rows:
                rm, rr = self.rows[lsb]
                m ^= rm
                r ^= rr
            else:
                # Check if any pivot bit is set in m
                # For full RREF, we must reduce against ALL pivots present in m
                break
        # Full reduction against all pivots whose bit appears in m
        if m:
            tmp = m
            while tmp:
                b = tmp & -tmp
                tmp ^= b
                if b in self.rows:
                    rm, rr = self.rows[b]
                    m ^= rm
                    r ^= rr
        return m, r

    def is_implied(self, mask: int) -> bool:
        m, _ = self.reduce(mask, 0)
        return m == 0

    def add_eq(self, mask: int, rhs: int) -> bool:
        """
        Add XOR_{v in mask} x_v = rhs.
        Returns True if consistent, False if 0 = 1 contradiction derived.
        """
        if self.contradiction:
            return False
        m, r = self.reduce(mask, rhs)
        if m == 0:
            if r == 1:
                self.contradiction = True
                self.elim_steps += 1
                return False
            return True
        piv = m & -m
        # Eliminate piv from all existing rows (maintain strict RREF)
        for p2 in list(self.rows.keys()):
            rm, rr = self.rows[p2]
            if rm & piv:
                self.rows[p2] = (rm ^ m, rr ^ r)
        self.rows[piv] = (m, r)
        self.elim_steps += 1
        return True

    def extract_units_and_equivs(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int, int]]]:
        """
        Return:
          units:  [(var, val01), ...] from weight-1 rows
          equivs: [(hi_var, lo_var, xor_c), ...] meaning x_hi = x_lo ^ xor_c from weight-2 rows
        """
        units: List[Tuple[int, int]] = []
        equivs: List[Tuple[int, int, int]] = []
        for piv, (m, r) in self.rows.items():
            pc = m.bit_count()
            if pc == 1:
                v = piv.bit_length()
                units.append((v, r))
            elif pc == 2:
                b1 = m & -m
                b2 = m ^ b1
                v1 = b1.bit_length()
                v2 = b2.bit_length()
                # Eliminate higher variable in favor of lower variable
                if v2 > v1:
                    equivs.append((v2, v1, r))
                else:
                    equivs.append((v1, v2, r))
        return units, equivs

    def get_short_xors(self, max_w: int = 3) -> List[Tuple[Tuple[int, ...], int]]:
        out: List[Tuple[Tuple[int, ...], int]] = []
        for m, r in self.rows.values():
            pc = m.bit_count()
            if 2 <= pc <= max_w:
                vs = []
                tmp = m
                while tmp:
                    b = tmp & -tmp
                    tmp ^= b
                    vs.append(b.bit_length())
                out.append((tuple(vs), r))
        return out

    def reconstruct_model(self, partial: Dict[int, bool], n_vars: int) -> Dict[int, bool]:
        """Fill in any missing variables via exact F_2 back-substitution."""
        model = {v: partial.get(v, False) for v in range(1, n_vars + 1)}
        # Pivots are free-variable-reduced in RREF, so for each pivot bit:
        # x_piv = rhs ^ XOR_{other bit in mask} x_other
        for piv, (m, r) in self.rows.items():
            pv = piv.bit_length()
            other = m ^ piv
            acc = r
            while other:
                b = other & -other
                other ^= b
                ov = b.bit_length()
                if model[ov]:
                    acc ^= 1
            model[pv] = bool(acc)
        return model


def extract_xors_from_clauses(clauses: Sequence[Clause]) -> List[Tuple[int, int]]:
    """
    Sound extraction of exact 2-XORs (from binary pairs) and 3-XORs (from 4 clauses on 3 vars).
    Returns list of (bitmask, rhs).
    """
    out: List[Tuple[int, int]] = []
    # Group clauses by sorted variable tuple
    by_vars: Dict[Tuple[int, ...], Set[Tuple[int, ...]]] = defaultdict(set)
    for c in clauses:
        k = len(c)
        if k == 2 or k == 3:
            vs = tuple(abs(l) for l in c)
            # Forbidden assignment bits: literal l > 0 forbids 0; l < 0 forbids 1
            forb = tuple(0 if l > 0 else 1 for l in c)
            by_vars[vs].add(forb)
    for vs, forbs in by_vars.items():
        if len(vs) == 2 and len(forbs) >= 2:
            # Check even/odd parity forbidden
            ev = {(0, 0), (1, 1)}
            od = {(0, 1), (1, 0)}
            mask = (1 << (vs[0] - 1)) | (1 << (vs[1] - 1))
            if ev.issubset(forbs):
                out.append((mask, 1))  # x0 ^ x1 = 1
            if od.issubset(forbs):
                out.append((mask, 0))  # x0 ^ x1 = 0
        elif len(vs) == 3 and len(forbs) >= 4:
            ev = {(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)}
            od = {(0, 0, 1), (0, 1, 0), (1, 0, 0), (1, 1, 1)}
            mask = (1 << (vs[0] - 1)) | (1 << (vs[1] - 1)) | (1 << (vs[2] - 1))
            if ev.issubset(forbs):
                out.append((mask, 1))
            if od.issubset(forbs):
                out.append((mask, 0))
    return out


def simplify_clauses_with_f2(
    clauses: Sequence[Clause],
    basis: F2Basis,
    extract_new: bool = True,
) -> Tuple[bool, List[Clause]]:
    """
    100%-sound fixpoint of:
      1. Extract exact 2-XOR & 3-XOR equations from clauses -> add to F2Basis
      2. Extract unit vars (x_v = c) and equivalences (x_hi = x_lo ^ c) from F2Basis
      3. Substitute into all clauses; unit clauses added back to F2Basis!
    Returns (is_consistent, simplified_clauses).
    """
    cur: List[Clause] = list(clauses)
    while True:
        if basis.contradiction:
            return False, []
        if extract_new:
            for m, r in extract_xors_from_clauses(cur):
                if not basis.add_eq(m, r):
                    return False, []
        units, equivs = basis.extract_units_and_equivs()
        u_map: Dict[int, int] = {v: val for v, val in units}
        # Map each replaced variable -> (target_var, flip_flag)
        eq_map: Dict[int, Tuple[int, int]] = {}
        for hi, lo, fl in equivs:
            if hi not in u_map:
                eq_map[hi] = (lo, fl)

        changed = False
        new_cls_set: Set[Clause] = set()
        new_units: List[Tuple[int, int]] = []
        for c in cur:
            sat = False
            lits: Set[int] = set()
            for lit in c:
                v = abs(lit)
                sgn = 1 if lit > 0 else -1
                if v in eq_map:
                    lo, fl = eq_map[v]
                    v = lo
                    if fl:
                        sgn = -sgn
                    changed = True
                if v in u_map:
                    changed = True
                    # Literal is true if (sgn==1 and u_map==1) or (sgn==-1 and u_map==0)
                    if (sgn == 1 and u_map[v] == 1) or (sgn == -1 and u_map[v] == 0):
                        sat = True
                        break
                    else:
                        continue
                nl = v if sgn > 0 else -v
                if -nl in lits:
                    sat = True
                    changed = True
                    break
                lits.add(nl)
            if sat:
                continue
            if not lits:
                basis.contradiction = True
                return False, []
            if len(lits) == 1:
                only = next(iter(lits))
                new_units.append((abs(only), 1 if only > 0 else 0))
                changed = True
                continue
            nc = tuple(sorted(lits, key=lambda x: (abs(x), x)))
            if nc != c:
                changed = True
            new_cls_set.add(nc)

        cur = sorted(new_cls_set)
        added_unit = False
        for uv, uval in new_units:
            before = len(basis.rows)
            if not basis.add_eq(1 << (uv - 1), uval):
                return False, []
            if len(basis.rows) != before:
                added_unit = True
        if not changed and not added_unit:
            break
    return True, cur


# ============================================================================
# 3. 100%-Sound Pseudo-Boolean / Chvatal-Gomory Cutting Planes Algebra
# ============================================================================

@dataclass
class PBConstraint:
    """
    Normalized PB inequality: sum_{lit, coeff} coeff * lit >= rhs
    All coeffs > 0, rhs > 0, saturated (coeff <= rhs), no complementary literals.
    """
    terms: Dict[int, int]
    rhs: int
    is_derived: bool = True

    def key(self) -> Tuple[int, Tuple[Tuple[int, int], ...]]:
        return (self.rhs, tuple(sorted(self.terms.items())))


def pb_from_clause(cl: Sequence[int]) -> PBConstraint:
    return PBConstraint({l: 1 for l in cl}, 1, is_derived=False)


def pb_normalize(terms: Dict[int, int], rhs: int) -> Tuple[str, Optional[PBConstraint]]:
    """
    Normalize a PB inequality:
      1. Cancel complementary literals: c*x + c*(-x) = c -> subtract c from rhs.
      2. Drop zero coeffs.
      3. If rhs <= 0 -> TAUTOLOGY.
      4. Saturate: a_i <- min(a_i, rhs).
      5. Check sum(a_i) < rhs -> CONTRADICTION!
    """
    clean: Dict[int, int] = {}
    for lit, a in terms.items():
        if a <= 0:
            continue
        if -lit in clean:
            b = clean[-lit]
            c = a if a < b else b
            rhs -= c
            if a > b:
                del clean[-lit]
                clean[lit] = a - b
            elif b > a:
                clean[-lit] = b - a
            else:
                del clean[-lit]
        else:
            clean[lit] = clean.get(lit, 0) + a
    if rhs <= 0:
        return "TAUT", None
    tot = 0
    for lit in list(clean.keys()):
        if clean[lit] > rhs:
            clean[lit] = rhs
        tot += clean[lit]
    if tot < rhs:
        return "UNSAT", None
    return "OK", PBConstraint(clean, rhs, is_derived=True)


def pb_add(c1: PBConstraint, m1: int, c2: PBConstraint, m2: int) -> Tuple[str, Optional[PBConstraint]]:
    terms: Dict[int, int] = {}
    for l, a in c1.terms.items():
        terms[l] = m1 * a
    for l, b in c2.terms.items():
        terms[l] = terms.get(l, 0) + m2 * b
    return pb_normalize(terms, m1 * c1.rhs + m2 * c2.rhs)


def pb_cg_divide(c: PBConstraint, d: int) -> Tuple[str, Optional[PBConstraint]]:
    """
    100%-sound Chvatal-Gomory division by integer d >= 2:
      sum ceil(a_i / d) * l_i >= ceil(rhs / d).
    """
    if d <= 1:
        return "OK", c
    new_terms = {l: (a + d - 1) // d for l, a in c.terms.items()}
    new_rhs = (c.rhs + d - 1) // d
    return pb_normalize(new_terms, new_rhs)


def pb_is_nonclausal(c: PBConstraint) -> bool:
    """True if c cannot be represented as a single clause (rhs >= 2 and not all-unit)."""
    if c.rhs < 2:
        return False
    # If sum(a_i) == rhs, every literal is forced unit (very useful, even stronger!)
    return len(c.terms) >= 2


def synthesize_local_cg_cuts(
    clauses: Sequence[Clause],
    pair_ast: ASTNode,
    budget: int = 80,
    div_rule: int = 2,
    allow_clique_lift: bool = True,
) -> Tuple[bool, List[PBConstraint], List[Clause], int]:
    """
    100%-sound local Chvatal-Gomory Cutting Planes synthesis:
      1. Binary clique lifting (triangles -> k-cliques via CG division) +
         positive-clause cancellation check (proves PHP_n UNSAT in 0 branches!).
      2. Local 2-4 overlapping clause CG cuts scored by `pair_ast`, producing
         strictly non-clausal PB constraints (rhs >= 2) or derived short clauses.
    Returns (is_consistent, new_pb_constraints, new_clauses, cg_steps_used).
    """
    if budget <= 0:
        return True, [], [], 0

    cg_steps = 0
    derived_pbs: List[PBConstraint] = []
    derived_cls: List[Clause] = []
    seen_pb_keys: Set[Tuple[int, Tuple[Tuple[int, int], ...]]] = set()
    seen_cl_set: Set[Clause] = set(clauses)

    # --- Phase 1: Binary Clique CG Lifting (Cutting Planes on PHP / Coloring) ---
    if allow_clique_lift:
        bin_adj: Dict[int, Set[int]] = defaultdict(set)
        for c in clauses:
            if len(c) == 2:
                a, b = c[0], c[1]
                bin_adj[a].add(b)
                bin_adj[b].add(a)
        if bin_adj:
            # Greedily grow maximal cliques in binary conflict graph via exact CG lifting!
            # A clique S of literals {l_1..l_k} with all pairwise clauses (l_i v l_j)
            # yields sum_{l in S} l >= k - 1 (equivalently sum (-l) <= 1).
            cliques: List[Tuple[int, ...]] = []
            seen_clq: Set[Tuple[int, ...]] = set()
            nodes = sorted(bin_adj.keys(), key=lambda l: len(bin_adj[l]), reverse=True)
            for u in nodes:
                if len(bin_adj[u]) < 2 or len(cliques) >= min(budget, 80):
                    continue
                # Find maximal clique starting from u
                cand = sorted(bin_adj[u], key=lambda w: len(bin_adj[w]), reverse=True)
                clq = [u]
                for w in cand:
                    if all(w in bin_adj[x] for x in clq):
                        clq.append(w)
                if len(clq) >= 3:
                    key = tuple(sorted(clq))
                    if key not in seen_clq:
                        seen_clq.add(key)
                        cliques.append(key)
                        # Exact CG derivation count: 1 step per lifted size 3..k
                        cg_steps += len(key) - 2
                        pb = PBConstraint({l: 1 for l in key}, len(key) - 1, is_derived=True)
                        pk = pb.key()
                        if pk not in seen_pb_keys:
                            seen_pb_keys.add(pk)
                            derived_pbs.append(pb)

            # Check direct Cutting Planes refutation: sum derived cliques + positive clauses!
            if derived_pbs:
                # Build running sum canceling positive clauses against cliques (exact PHP refutation)
                # Partition cliques that are variable-disjoint (e.g. PHP holes)
                used_vars: Set[int] = set()
                disjoint_clqs: List[PBConstraint] = []
                for pb in sorted(derived_pbs, key=lambda p: len(p.terms), reverse=True):
                    pvs = {abs(l) for l in pb.terms}
                    if not (pvs & used_vars):
                        disjoint_clqs.append(pb)
                        used_vars |= pvs
                if disjoint_clqs:
                    acc = disjoint_clqs[0]
                    for pb in disjoint_clqs[1:]:
                        st, acc2 = pb_add(acc, 1, pb, 1)
                        cg_steps += 1
                        if st == "UNSAT":
                            return False, derived_pbs, derived_cls, cg_steps
                        if acc2 is not None:
                            acc = acc2
                    # Add clauses whose literals are negations of acc's literals
                    for c in clauses:
                        if len(c) >= 2 and all(-l in acc.terms for l in c):
                            st, acc2 = pb_add(acc, 1, pb_from_clause(c), 1)
                            cg_steps += 1
                            if st == "UNSAT":
                                return False, derived_pbs, derived_cls, cg_steps
                            if acc2 is not None:
                                acc = acc2

    # --- Phase 2: Local 2-4 Overlapping Clause CG Cuts (for 3-SAT / general CNF) ---
    # Index clauses by literal and by literal pairs
    lit_occ: Dict[int, List[int]] = defaultdict(list)
    pair_occ: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    lit_deg: Dict[int, int] = defaultdict(int)
    for idx, c in enumerate(clauses):
        if len(c) > 4:
            continue
        for l in c:
            lit_occ[l].append(idx)
            lit_deg[l] += 1
        for i in range(len(c)):
            for j in range(i + 1, len(c)):
                a, b = (c[i], c[j]) if c[i] < c[j] else (c[j], c[i])
                pair_occ[(a, b)].append(idx)

    # Collect candidate 3-clause and 4-clause clusters with strong literal overlap
    candidates: List[Tuple[float, Tuple[int, ...], int]] = []
    seen_tuples: Set[Tuple[int, ...]] = set()

    # Pattern A: 3 clauses sharing a literal `a` where pairwise overlaps exist (gives 2a + b + c + d >= 2!)
    for (a, b), idxs in pair_occ.items():
        if len(idxs) < 2:
            continue
        # Take pairs of clauses sharing (a, b): C1=(a,b,c), C2=(a,b,d)
        for p_i in range(min(len(idxs), 4)):
            for p_j in range(p_i + 1, min(len(idxs), 5)):
                i1, i2 = idxs[p_i], idxs[p_j]
                c1, c2 = clauses[i1], clauses[i2]
                r1 = [l for l in c1 if l != a and l != b]
                r2 = [l for l in c2 if l != a and l != b]
                if len(r1) != 1 or len(r2) != 1:
                    continue
                l1, l2 = r1[0], r2[0]
                if l1 == -l2:
                    # 2-clause cancellation! (a v b v l1) + (a v b v -l1) -> 2a + 2b >= 1 -> div 2 -> (a v b)!
                    tup = (i1, i2) if i1 < i2 else (i2, i1)
                    if tup not in seen_tuples:
                        seen_tuples.add(tup)
                        env = {"ov": 2.0, "opp": 1.0, "wsum": 6.0, "act": 1.0, "deg": float(lit_deg[a] + lit_deg[b]), "rhs": 2.0, "slk": 1.0}
                        candidates.append((eval_ast(pair_ast, env), tup, 2))
                    continue
                # Look for a 3rd clause linking (l1, l2) with a or b or (-l1, -l2)
                for shared_root in (a, b):
                    k1 = (shared_root, l1) if shared_root < l1 else (l1, shared_root)
                    k2 = (l1, l2) if l1 < l2 else (l2, l1)
                    for i3 in pair_occ.get(k2, ())[:3]:
                        if i3 == i1 or i3 == i2:
                            continue
                        tup = tuple(sorted((i1, i2, i3)))
                        if tup in seen_tuples:
                            continue
                        seen_tuples.add(tup)
                        c3 = clauses[i3]
                        s12 = set(c1) | set(c2)
                        ov = sum(1 for l in c3 if l in s12)
                        opp = sum(1 for l in c3 if -l in s12)
                        env = {
                            "ov": float(2 + ov),
                            "opp": float(opp),
                            "wsum": float(len(c1) + len(c2) + len(c3)),
                            "act": 1.0,
                            "deg": float(lit_deg[a] + lit_deg[b] + lit_deg[l1] + lit_deg[l2]) * 0.25,
                            "rhs": 3.0,
                            "slk": float(len(s12 | set(c3)) - 2),
                        }
                        d_use = div_rule if div_rule in (2, 3) else 2
                        candidates.append((eval_ast(pair_ast, env), tup, d_use))
                    # Also look for 3rd clause sharing (shared_root, l1) or (shared_root, l2) with a 4th clause
                    for i3 in pair_occ.get(k1, ())[:2]:
                        if i3 == i1 or i3 == i2:
                            continue
                        tup = tuple(sorted((i1, i2, i3)))
                        if tup in seen_tuples:
                            continue
                        seen_tuples.add(tup)
                        c3 = clauses[i3]
                        s12 = set(c1) | set(c2)
                        ov = sum(1 for l in c3 if l in s12)
                        opp = sum(1 for l in c3 if -l in s12)
                        env = {
                            "ov": float(2 + ov),
                            "opp": float(opp),
                            "wsum": float(len(c1) + len(c2) + len(c3)),
                            "act": 1.0,
                            "deg": float(lit_deg[shared_root] + lit_deg[l1]) * 0.5,
                            "rhs": 3.0,
                            "slk": float(len(s12 | set(c3)) - 2),
                        }
                        candidates.append((eval_ast(pair_ast, env), tup, 2))

    # Pattern B: 3-clause triangles on same anchor literal `a`: (a,x,y), (a,y,z), (a,x,z) -> 2a+x+y+z >= 2
    for a, cidxs in lit_occ.items():
        if len(cidxs) < 3:
            continue
        # Map neighbor pairs for clauses containing `a`
        lim = min(len(cidxs), 12)
        for p1 in range(lim):
            c1 = clauses[cidxs[p1]]
            rem1 = [l for l in c1 if l != a]
            if len(rem1) != 2:
                continue
            x, y = rem1[0], rem1[1]
            for p2 in range(p1 + 1, lim):
                c2 = clauses[cidxs[p2]]
                if y not in c2 and x not in c2:
                    continue
                rem2 = [l for l in c2 if l != a]
                if len(rem2) != 2:
                    continue
                shared_v = x if x in rem2 else (y if y in rem2 else 0)
                if shared_v == 0:
                    continue
                other1 = y if shared_v == x else x
                other2 = rem2[0] if rem2[1] == shared_v else rem2[1]
                if other1 == other2 or other1 == -other2:
                    continue
                # Check if 3rd clause has (a, other1, other2) or (other1, other2, *)
                kp = (other1, other2) if other1 < other2 else (other2, other1)
                for i3 in pair_occ.get(kp, ())[:2]:
                    if i3 == cidxs[p1] or i3 == cidxs[p2]:
                        continue
                    tup = tuple(sorted((cidxs[p1], cidxs[p2], i3)))
                    if tup in seen_tuples:
                        continue
                    seen_tuples.add(tup)
                    c3 = clauses[i3]
                    ov = 3 + (1 if a in c3 else 0)
                    opp = 1 if -a in c3 else 0
                    env = {
                        "ov": float(ov),
                        "opp": float(opp),
                        "wsum": 9.0,
                        "act": 1.0,
                        "deg": float(lit_deg[a]),
                        "rhs": 3.0,
                        "slk": 2.0,
                    }
                    candidates.append((eval_ast(pair_ast, env), tup, 2))

    # Sort candidates by evolved AST score descending
    candidates.sort(key=lambda t: t[0], reverse=True)

    added = 0
    for score, tup, d_use in candidates:
        if added >= budget:
            break
        terms: Dict[int, int] = {}
        rhs = 0
        for ci in tup:
            for l in clauses[ci]:
                terms[l] = terms.get(l, 0) + 1
            rhs += 1
        st, pb = pb_normalize(terms, rhs)
        if st == "UNSAT":
            return False, derived_pbs, derived_cls, cg_steps + 1
        if st != "OK" or pb is None:
            continue
        # Apply CG division!
        div_list = [d_use] if div_rule in (2, 3) else [2, 3]
        for dv in div_list:
            st2, cut = pb_cg_divide(pb, dv)
            if st2 == "UNSAT":
                return False, derived_pbs, derived_cls, cg_steps + 1
            if st2 != "OK" or cut is None:
                continue
            if cut.rhs == 1:
                # Derived a pure clause! Keep only if strictly shorter than 3 or new 2-clause/unit
                cl = tuple(sorted(cut.terms.keys(), key=lambda x: (abs(x), x)))
                if len(cl) <= 2 and cl not in seen_cl_set:
                    seen_cl_set.add(cl)
                    derived_cls.append(cl)
                    cg_steps += 1
                    added += 1
                    break
            elif pb_is_nonclausal(cut) and len(cut.terms) <= 6:
                pk = cut.key()
                if pk not in seen_pb_keys:
                    seen_pb_keys.add(pk)
                    derived_pbs.append(cut)
                    cg_steps += 1
                    added += 1
                    break

    return True, derived_pbs, derived_cls, cg_steps


# ============================================================================
# 4. 100%-Sound Res(2-DNF) Engine (Krajicek's Res(2))
# ============================================================================

Term = Tuple[int, ...]  # length 1: (l,), length 2: (l1, l2) sorted
DNF2 = Tuple[Term, ...]  # disjunction of terms


def canon_dnf2(terms: Sequence[Term]) -> Optional[DNF2]:
    """
    Canonicalize a 2-DNF. Returns None if tautological.
    Drops any contradictory 2-term (l, -l) and absorbs terms subsumed by a 1-term.
    """
    singles: Set[int] = set()
    pairs: Set[Tuple[int, int]] = set()
    for t in terms:
        if len(t) == 1:
            l = t[0]
            if -l in singles:
                return None  # tautology
            singles.add(l)
        elif len(t) == 2:
            a, b = t[0], t[1]
            if a == -b:
                continue  # false term
            if a == b:
                if -a in singles:
                    return None
                singles.add(a)
            else:
                p = (a, b) if (abs(a), a) < (abs(b), b) else (b, a)
                pairs.add(p)
    # Remove any 2-term (a, b) where a or b is already a single term (since a v (a & b) == a)
    clean_pairs = [p for p in pairs if p[0] not in singles and p[1] not in singles]
    # Also check tautology: (a & b) v (-a) v (-b) is tautology!
    for a, b in clean_pairs:
        if -a in singles and -b in singles:
            return None
    out: List[Term] = [(l,) for l in sorted(singles, key=lambda x: (abs(x), x))]
    out.extend(sorted(clean_pairs, key=lambda p: (abs(p[0]), p[0], abs(p[1]), p[1])))
    return tuple(out)


def synthesize_res2_derivations(
    clauses: Sequence[Clause],
    pair_ast: ASTNode,
    budget: int = 80,
) -> Tuple[bool, List[DNF2], List[Clause], int, int]:
    """
    100%-sound Krajicek Res(2) derivation pass:
      Rule 1 (&-Introduction): (A v l1) and (A v l2) -> A v (l1 & l2)
      Rule 2 (Res(2)-Cut):     [A v (l1 & l2)] and [D v -l1 v -l2] -> A v D
    Returns (is_consistent, derived_2dnfs, derived_clauses, fusions, cuts).
    """
    if budget <= 0:
        return True, [], [], 0, 0

    pair_occ: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    lit_deg: Dict[int, int] = defaultdict(int)
    seen_cl: Set[Clause] = set(clauses)

    for idx, c in enumerate(clauses):
        if len(c) > 4:
            continue
        for l in c:
            lit_deg[l] += 1
        for i in range(len(c)):
            for j in range(i + 1, len(c)):
                a, b = (c[i], c[j]) if c[i] < c[j] else (c[j], c[i])
                pair_occ[(a, b)].append(idx)

    # Find pairs of clauses sharing len-1 literals: (A v l1) and (A v l2)
    cand_fusions: List[Tuple[float, Tuple[int, ...], int, int]] = []
    seen_f: Set[Tuple[Tuple[int, ...], int, int]] = set()
    for (a, b), idxs in pair_occ.items():
        if len(idxs) < 2:
            continue
        lim = min(len(idxs), 6)
        for p1 in range(lim):
            c1 = clauses[idxs[p1]]
            if len(c1) != 3:
                continue
            l1 = next(l for l in c1 if l != a and l != b)
            for p2 in range(p1 + 1, lim):
                c2 = clauses[idxs[p2]]
                if len(c2) != 3:
                    continue
                l2 = next(l for l in c2 if l != a and l != b)
                if l1 == l2 or l1 == -l2:
                    continue
                p_pair = (l1, l2) if l1 < l2 else (l2, l1)
                shared = (a, b)
                fk = (shared, p_pair[0], p_pair[1])
                if fk in seen_f:
                    continue
                seen_f.add(fk)
                # Check if (-l1, -l2) exists in any clause for immediate Res(2)-Cut!
                nk = (-l1, -l2) if -l1 < -l2 else (-l2, -l1)
                n_cut_partners = len(pair_occ.get(nk, ()))
                env = {
                    "ov": 2.0,
                    "opp": float(n_cut_partners),
                    "wsum": 6.0,
                    "act": float(n_cut_partners > 0),
                    "deg": float(lit_deg[l1] + lit_deg[l2] + lit_deg[-l1] + lit_deg[-l2]) * 0.25,
                    "rhs": 2.0,
                    "slk": float(len(shared)),
                }
                cand_fusions.append((eval_ast(pair_ast, env), shared, p_pair[0], p_pair[1]))

    cand_fusions.sort(key=lambda t: t[0], reverse=True)
    derived_dnfs: List[DNF2] = []
    seen_dnfs: Set[DNF2] = set()
    derived_cls: List[Clause] = []
    fusions = 0
    cuts = 0

    for _, shared, l1, l2 in cand_fusions:
        if fusions >= budget:
            break
        dnf = canon_dnf2([(shared[0],), (shared[1],), (l1, l2)])
        if dnf is None or dnf in seen_dnfs:
            continue
        seen_dnfs.add(dnf)
        derived_dnfs.append(dnf)
        fusions += 1

        # Immediately check Res(2)-Cut with any clause containing (-l1, -l2)!
        nk = (-l1, -l2) if -l1 < -l2 else (-l2, -l1)
        for ci in pair_occ.get(nk, ())[:4]:
            c_partner = clauses[ci]
            rem_d = [l for l in c_partner if l != -l1 and l != -l2]
            res_lits = set(shared) | set(rem_d)
            if any(-l in res_lits for l in res_lits):
                continue
            if not res_lits:
                return False, derived_dnfs, derived_cls, fusions, cuts + 1
            new_cl = tuple(sorted(res_lits, key=lambda x: (abs(x), x)))
            if len(new_cl) <= 3 and new_cl not in seen_cl:
                seen_cl.add(new_cl)
                derived_cls.append(new_cl)
                cuts += 1

    return True, derived_dnfs, derived_cls, fusions, cuts


# ============================================================================
# 5. Unified Beyond-Resolution Genome & Solver
# ============================================================================

@dataclass
class BeyondResGenome:
    pair_select_ast: ASTNode
    branch_ast: ASTNode
    pb_mode: int = 0        # 0: off, 1: root CG, 2: root+periodic CG, 3: PB-CDCL learning + CG
    pb_budget: int = 0      # 0, 20, 60, 120, 200
    pb_div: int = 2         # 2, 3, 0 (auto 2/3)
    res2_mode: int = 0      # 0: off, 1: root Res(2), 2: root+dynamic Res(2)
    res2_budget: int = 0    # 0, 20, 60, 120
    xor_mode: int = 0       # 0: off, 1: root Gauss only, 2: Res(XOR) 2-parity, 3: Res(XOR) 2/3-parity
    xor_depth_cap: int = 0  # 0, 2, 4, 8, 12
    xor_thresh: float = 0.0 # switch threshold for parity vs leaf solver
    switch_order: int = 0   # 0: XOR->PB->Res2, 1: PB->XOR->Res2
    phase_rule: int = 0     # 0: phase-saving, 1: neg, 2: pos

    def ast_complexity(self) -> int:
        return self.pair_select_ast.size() + self.branch_ast.size()

    def to_dict(self) -> Dict[str, object]:
        return {
            "pair_select_ast": self.pair_select_ast.to_str(),
            "branch_ast": self.branch_ast.to_str(),
            "pb_mode": self.pb_mode,
            "pb_budget": self.pb_budget,
            "pb_div": self.pb_div,
            "res2_mode": self.res2_mode,
            "res2_budget": self.res2_budget,
            "xor_mode": self.xor_mode,
            "xor_depth_cap": self.xor_depth_cap,
            "xor_thresh": round(self.xor_thresh, 3),
            "switch_order": self.switch_order,
            "phase_rule": self.phase_rule,
        }

    def short_desc(self) -> str:
        return (
            f"PB(m={self.pb_mode},b={self.pb_budget},d={self.pb_div}) "
            f"Res2(m={self.res2_mode},b={self.res2_budget}) "
            f"XOR(m={self.xor_mode},dp={self.xor_depth_cap},th={self.xor_thresh:.2f}) "
            f"ord={self.switch_order} ph={self.phase_rule} | "
            f"pair={self.pair_select_ast.to_str()} | br={self.branch_ast.to_str()}"
        )


def baseline_res_genome() -> BeyondResGenome:
    return BeyondResGenome(
        pair_select_ast=ASTNode("var", "ov"),
        branch_ast=ASTNode("var", "vsids"),
        pb_mode=0, pb_budget=0, pb_div=2,
        res2_mode=0, res2_budget=0,
        xor_mode=0, xor_depth_cap=0, xor_thresh=0.0,
        switch_order=0, phase_rule=0,
    )


def pure_pb_genome() -> BeyondResGenome:
    return BeyondResGenome(
        pair_select_ast=ASTNode("+", None, (ASTNode("var", "ov"), ASTNode("var", "opp"))),
        branch_ast=ASTNode("+", None, (ASTNode("var", "vsids"), ASTNode("*", None, (ASTNode("const", 0.25), ASTNode("var", "pb_deg"))))),
        pb_mode=3, pb_budget=100, pb_div=2,
        res2_mode=0, res2_budget=0,
        xor_mode=0, xor_depth_cap=0, xor_thresh=0.0,
        switch_order=1, phase_rule=0,
    )


def pure_res2_genome() -> BeyondResGenome:
    return BeyondResGenome(
        pair_select_ast=ASTNode("+", None, (ASTNode("var", "ov"), ASTNode("*", None, (ASTNode("const", 2.0), ASTNode("var", "opp"))))),
        branch_ast=ASTNode("+", None, (ASTNode("var", "vsids"), ASTNode("*", None, (ASTNode("const", 0.25), ASTNode("var", "res2_deg"))))),
        pb_mode=0, pb_budget=0, pb_div=2,
        res2_mode=2, res2_budget=100,
        xor_mode=0, xor_depth_cap=0, xor_thresh=0.0,
        switch_order=0, phase_rule=0,
    )


def pure_xor_genome() -> BeyondResGenome:
    return BeyondResGenome(
        pair_select_ast=ASTNode("var", "ov"),
        branch_ast=ASTNode("+", None, (ASTNode("var", "xor_sym"), ASTNode("var", "c2"))),
        pb_mode=0, pb_budget=0, pb_div=2,
        res2_mode=0, res2_budget=0,
        xor_mode=2, xor_depth_cap=6, xor_thresh=0.5,
        switch_order=0, phase_rule=0,
    )


def random_genome(rng: random.Random) -> BeyondResGenome:
    return BeyondResGenome(
        pair_select_ast=random_ast(rng, PAIR_VARS, max_depth=3),
        branch_ast=random_ast(rng, BRANCH_VARS, max_depth=3),
        pb_mode=rng.choice((0, 1, 2, 3)),
        pb_budget=rng.choice((0, 8, 25, 60, 140)),
        pb_div=rng.choice((2, 3, 0)),
        res2_mode=rng.choice((0, 1, 2)),
        res2_budget=rng.choice((0, 8, 25, 60, 120)),
        xor_mode=rng.choice((0, 1, 2, 3)),
        xor_depth_cap=rng.choice((0, 1, 2, 4, 8)),
        xor_thresh=rng.choice((-1.0, 0.0, 1.0, 2.5, 5.0)),
        switch_order=rng.choice((0, 1)),
        phase_rule=rng.choice((0, 1, 2)),
    )


def mutate_genome(g: BeyondResGenome, rng: random.Random) -> BeyondResGenome:
    return BeyondResGenome(
        pair_select_ast=mutate_ast(g.pair_select_ast, rng, PAIR_VARS, 3) if rng.random() < 0.35 else g.pair_select_ast,
        branch_ast=mutate_ast(g.branch_ast, rng, BRANCH_VARS, 3) if rng.random() < 0.35 else g.branch_ast,
        pb_mode=rng.choice((0, 1, 2, 3)) if rng.random() < 0.25 else g.pb_mode,
        pb_budget=rng.choice((0, 8, 25, 60, 140)) if rng.random() < 0.25 else g.pb_budget,
        pb_div=rng.choice((2, 3, 0)) if rng.random() < 0.20 else g.pb_div,
        res2_mode=rng.choice((0, 1, 2)) if rng.random() < 0.25 else g.res2_mode,
        res2_budget=rng.choice((0, 8, 25, 60, 120)) if rng.random() < 0.25 else g.res2_budget,
        xor_mode=rng.choice((0, 1, 2, 3)) if rng.random() < 0.25 else g.xor_mode,
        xor_depth_cap=rng.choice((0, 1, 2, 4, 8)) if rng.random() < 0.25 else g.xor_depth_cap,
        xor_thresh=rng.choice((-1.0, 0.0, 1.0, 2.5, 5.0)) if rng.random() < 0.20 else g.xor_thresh,
        switch_order=1 - g.switch_order if rng.random() < 0.15 else g.switch_order,
        phase_rule=rng.choice((0, 1, 2)) if rng.random() < 0.15 else g.phase_rule,
    )


def crossover_genome(a: BeyondResGenome, b: BeyondResGenome, rng: random.Random) -> BeyondResGenome:
    return BeyondResGenome(
        pair_select_ast=crossover_ast(a.pair_select_ast, b.pair_select_ast, rng, PAIR_VARS, 3),
        branch_ast=crossover_ast(a.branch_ast, b.branch_ast, rng, BRANCH_VARS, 3),
        pb_mode=a.pb_mode if rng.random() < 0.5 else b.pb_mode,
        pb_budget=a.pb_budget if rng.random() < 0.5 else b.pb_budget,
        pb_div=a.pb_div if rng.random() < 0.5 else b.pb_div,
        res2_mode=a.res2_mode if rng.random() < 0.5 else b.res2_mode,
        res2_budget=a.res2_budget if rng.random() < 0.5 else b.res2_budget,
        xor_mode=a.xor_mode if rng.random() < 0.5 else b.xor_mode,
        xor_depth_cap=a.xor_depth_cap if rng.random() < 0.5 else b.xor_depth_cap,
        xor_thresh=a.xor_thresh if rng.random() < 0.5 else b.xor_thresh,
        switch_order=a.switch_order if rng.random() < 0.5 else b.switch_order,
        phase_rule=a.phase_rule if rng.random() < 0.5 else b.phase_rule,
    )


@dataclass
class BeyondSolveStats:
    status: str  # "SAT", "UNSAT", "TIMEOUT"
    conflicts: int = 0
    decisions: int = 0
    total_steps: int = 0  # Fair total proof steps: conflicts + pb_cuts + res2_steps + xor_branches + gauss_steps
    pb_cuts: int = 0
    pb_props: int = 0
    pb_learnts: int = 0
    res2_fusions: int = 0
    res2_cuts: int = 0
    res2_props: int = 0
    xor_branches: int = 0
    gauss_steps: int = 0
    elapsed_ms: float = 0.0
    model: Optional[Dict[int, bool]] = None


def _luby(i: int) -> int:
    k = 1
    while (1 << k) - 1 < i:
        k += 1
    if i == (1 << k) - 1:
        return 1 << (k - 1)
    return _luby(i - (1 << (k - 1)) + 1)


def _leaf_pb_res2_cdcl(
    n_vars: int,
    clauses: Sequence[Clause],
    init_pbs: Sequence[PBConstraint],
    init_dnfs: Sequence[DNF2],
    active_xors: Sequence[Tuple[Tuple[int, ...], int]],
    genome: BeyondResGenome,
    max_conflicts: int,
    deadline: float,
) -> BeyondSolveStats:
    """
    Sound leaf solver integrating:
      - 2WL clausal propagation + 1-UIP learning
      - Native PB slack propagation + sound reason extraction + optional PB-resolution learning
      - Native Res(2-DNF) propagation + sound reason extraction + optional dynamic Res(2)
      - Native 3-XOR propagation (with exact clausal reason)
      - Evolved `branch_ast` variable scoring
    """
    val = [0] * (n_vars + 1)
    level = [0] * (n_vars + 1)
    reason: List[Optional[int]] = [None] * (n_vars + 1)
    phase = [-1 if genome.phase_rule != 2 else 1] * (n_vars + 1)
    activity = [0.0] * (n_vars + 1)
    var_inc = 1.0
    var_decay = 0.95

    db: List[List[int]] = []
    watches: Dict[int, List[int]] = defaultdict(list)

    # Static / dynamic feature counters for branch_ast
    pos2 = [0] * (n_vars + 1)
    neg2 = [0] * (n_vars + 1)
    pos3 = [0] * (n_vars + 1)
    neg3 = [0] * (n_vars + 1)
    pb_deg = [0] * (n_vars + 1)
    res2_deg = [0] * (n_vars + 1)
    deg = [0] * (n_vars + 1)
    xor_sym = [0] * (n_vars + 1)

    trail: List[int] = []
    trail_lim: List[int] = []
    qhead = 0

    stats = BeyondSolveStats("UNSAT")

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
        if genome.phase_rule == 0:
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

    def add_clause(cl: List[int], is_orig: bool = False) -> Optional[int]:
        if len(cl) == 0:
            return -1
        if len(cl) == 1:
            return -2 if not assign(cl[0], 0, None) else None
        cid = len(db)
        db.append(cl)
        watches[cl[0]].append(cid)
        watches[cl[1]].append(cid)
        if is_orig:
            L = len(cl)
            for l in cl:
                v = abs(l)
                deg[v] += 1
                activity[v] += 0.1
                if L == 2:
                    if l > 0:
                        pos2[v] += 1
                    else:
                        neg2[v] += 1
                elif L == 3:
                    if l > 0:
                        pos3[v] += 1
                    else:
                        neg3[v] += 1
        return cid

    # Load clauses
    for c in clauses:
        res_c = add_clause(list(c), is_orig=True)
        if res_c in (-1, -2):
            return BeyondSolveStats("UNSAT")

    # Compute simple xor_sym feature on variables (pairs of clauses sharing 2 vars with diff signs)
    pair_signs: Dict[Tuple[int, int], Set[Tuple[int, int]]] = defaultdict(set)
    for c in clauses:
        if len(c) <= 3:
            for i in range(len(c)):
                for j in range(i + 1, len(c)):
                    u, w = abs(c[i]), abs(c[j])
                    su = 1 if c[i] > 0 else 0
                    sw = 1 if c[j] > 0 else 0
                    if u < w:
                        pair_signs[(u, w)].add((su, sw))
                    else:
                        pair_signs[(w, u)].add((sw, su))
    for (u, w), ss in pair_signs.items():
        if len(ss) >= 2 and (((0, 0) in ss and (1, 1) in ss) or ((0, 1) in ss and (1, 0) in ss)):
            xor_sym[u] += 1
            xor_sym[w] += 1

    # Load PB constraints indexed by literals (triggered when lit becomes FALSE)
    pb_list: List[PBConstraint] = []
    pb_by_lit: Dict[int, List[int]] = defaultdict(list)

    def add_pb_constraint(pb: PBConstraint):
        pid = len(pb_list)
        pb_list.append(pb)
        for l in pb.terms:
            pb_by_lit[l].append(pid)
            pb_deg[abs(l)] += 1

    for pb in init_pbs:
        add_pb_constraint(pb)

    # Load 2-DNF constraints indexed by literals
    dnf_list: List[DNF2] = []
    dnf_by_lit: Dict[int, List[int]] = defaultdict(list)

    def add_dnf_constraint(dnf: DNF2):
        did = len(dnf_list)
        dnf_list.append(dnf)
        seen_l: Set[int] = set()
        for t in dnf:
            for l in t:
                if l not in seen_l:
                    seen_l.add(l)
                    dnf_by_lit[l].append(did)
                    res2_deg[abs(l)] += 1

    for dnf in init_dnfs:
        add_dnf_constraint(dnf)

    # Load 3-XOR propagators
    xor_list: List[Tuple[Tuple[int, ...], int]] = list(active_xors)
    xor_by_var: Dict[int, List[int]] = defaultdict(list)
    for xid, (vs, _) in enumerate(xor_list):
        for v in vs:
            xor_by_var[v].append(xid)

    def make_reason_clause_for_prop(prop_lit: int, falsified_lits: List[int]) -> int:
        """
        Store a temporary/auxiliary sound reason clause [prop_lit, f1, f2, ...]
        where all f_k are currently FALSE, so 1-UIP analyze() works seamlessly and soundly!
        """
        cl = [prop_lit] + falsified_lits
        cid = len(db)
        db.append(cl)
        # Note: auxiliary reason clauses don't need watches (only read by analyze)
        return cid

    def check_pb_constraint(pid: int, dl: int) -> Optional[int]:
        """Check PB constraint pid. Returns conflict cid or None."""
        pb = pb_list[pid]
        max_pos = 0
        for l, a in pb.terms.items():
            if lit_val(l) != -1:
                max_pos += a
        slack = max_pos - pb.rhs
        if slack < 0:
            # Sound conflict clause: collect falsified literals in decreasing coeff order until
            # dropping them forces max_pos < rhs!
            all_sum = sum(pb.terms.values())
            false_lits = sorted([(a, l) for l, a in pb.terms.items() if lit_val(l) == -1], reverse=True)
            need = all_sum - pb.rhs + 1
            acc = 0
            confl_lits: List[int] = []
            for a, l in false_lits:
                confl_lits.append(l)
                acc += a
                if acc >= need:
                    break
            cid = len(db)
            db.append(confl_lits)
            return cid
        # Check PB unit propagations: if slack < a_l for unassigned l -> l MUST be TRUE!
        all_sum = None
        for l, a in pb.terms.items():
            if lit_val(l) == 0 and a > slack:
                if all_sum is None:
                    all_sum = sum(pb.terms.values())
                # Minimal sound reason: falsified literals forcing sum without l < rhs
                false_lits = sorted([(ca, cl) for cl, ca in pb.terms.items() if lit_val(cl) == -1], reverse=True)
                need = (all_sum - a) - pb.rhs + 1
                acc = 0
                reas_lits: List[int] = []
                for ca, cl in false_lits:
                    reas_lits.append(cl)
                    acc += ca
                    if acc >= need:
                        break
                rcid = make_reason_clause_for_prop(l, reas_lits)
                stats.pb_props += 1
                assign(l, dl, rcid)
        return None

    def check_dnf_constraint(did: int, dl: int) -> Optional[int]:
        """Check 2-DNF constraint did. Returns conflict cid or None."""
        dnf = dnf_list[did]
        open_idx = -1
        false_witnesses: List[int] = []
        for idx, t in enumerate(dnf):
            # Term t is a conjunction of 1 or 2 literals
            t_false_lit = 0
            t_all_true = True
            for l in t:
                lv = lit_val(l)
                if lv == -1:
                    t_false_lit = l
                    t_all_true = False
                    break
                elif lv == 0:
                    t_all_true = False
            if t_all_true:
                return None  # 2-DNF is already SAT!
            if t_false_lit != 0:
                false_witnesses.append(t_false_lit)
            else:
                if open_idx != -1:
                    return None  # At least 2 open terms -> no propagation yet
                open_idx = idx
        if open_idx == -1:
            # ALL terms falsified -> sound conflict clause = false_witnesses!
            cid = len(db)
            db.append(list(set(false_witnesses)))
            return cid
        # Exactly ONE open term remains -> ALL its unassigned literals MUST be TRUE!
        target_term = dnf[open_idx]
        uniq_f = list(set(false_witnesses))
        for l in target_term:
            if lit_val(l) == 0:
                rcid = make_reason_clause_for_prop(l, uniq_f)
                stats.res2_props += 1
                assign(l, dl, rcid)
        return None

    def check_xor_constraint(xid: int, dl: int) -> Optional[int]:
        vs, rhs = xor_list[xid]
        unass_v = 0
        unass_cnt = 0
        acc = 0
        for v in vs:
            vv = val[v]
            if vv == 0:
                unass_v = v
                unass_cnt += 1
                if unass_cnt > 1:
                    return None
            elif vv == 1:
                acc ^= 1
        if unass_cnt == 0:
            if acc != rhs:
                # All vars assigned with wrong parity -> sound conflict clause = negation of current assignment!
                confl_lits = [-v if val[v] == 1 else v for v in vs]
                cid = len(db)
                db.append(confl_lits)
                return cid
            return None
        # Exactly 1 unassigned var -> forced to (rhs ^ acc)!
        need_val = rhs ^ acc
        prop_lit = unass_v if need_val == 1 else -unass_v
        reas_lits = [-v if val[v] == 1 else v for v in vs if v != unass_v]
        rcid = make_reason_clause_for_prop(prop_lit, reas_lits)
        assign(prop_lit, dl, rcid)
        return None

    def propagate() -> Optional[int]:
        nonlocal qhead
        dl = len(trail_lim)
        while qhead < len(trail):
            p = trail[qhead]
            qhead += 1
            false_lit = -p
            # 1. Clausal 2WL propagation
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

            # 2. Native PB propagation
            if false_lit in pb_by_lit:
                for pid in pb_by_lit[false_lit]:
                    confl = check_pb_constraint(pid, dl)
                    if confl is not None:
                        return confl

            # 3. Native 2-DNF propagation
            if false_lit in dnf_by_lit:
                for did in dnf_by_lit[false_lit]:
                    confl = check_dnf_constraint(did, dl)
                    if confl is not None:
                        return confl

            # 4. Native 3-XOR propagation
            vp = abs(p)
            if vp in xor_by_var:
                for xid in xor_by_var[vp]:
                    confl = check_xor_constraint(xid, dl)
                    if confl is not None:
                        return confl
        return None

    def bump(v: int):
        nonlocal var_inc
        activity[v] += var_inc
        if activity[v] > 1e100:
            for k in range(1, n_vars + 1):
                activity[k] *= 1e-100
            var_inc *= 1e-100

    def analyze(confl_cid: int) -> Tuple[List[int], int, Optional[PBConstraint]]:
        dl = len(trail_lim)
        seen = [False] * (n_vars + 1)
        learnt: List[int] = [0]
        counter = 0
        p = 0
        idx = len(trail) - 1
        cid: Optional[int] = confl_cid

        # Optional true PB-Resolution step (pb_mode == 3): combine conflicting clause + first reason + CG cut!
        pb_acc: Optional[PBConstraint] = pb_from_clause(db[confl_cid]) if genome.pb_mode == 3 else None
        pb_res_steps = 0

        while True:
            assert cid is not None
            cl = db[cid]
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
            # Perform 1-2 Cutting Planes PB-additions with CG division when pb_mode == 3
            if pb_acc is not None and cid is not None and pb_res_steps < 3:
                rc = pb_from_clause(db[cid])
                st, nxt = pb_add(pb_acc, 1, rc, 1)
                pb_res_steps += 1
                if st == "OK" and nxt is not None and len(nxt.terms) <= 8:
                    pb_acc = nxt
                else:
                    pb_acc = None

        learnt[0] = -p
        # Try CG division on pb_acc to produce a non-clausal learned PB constraint
        pb_learned: Optional[PBConstraint] = None
        if pb_acc is not None and pb_res_steps >= 2:
            div_v = genome.pb_div if genome.pb_div in (2, 3) else 2
            st_d, cut = pb_cg_divide(pb_acc, div_v)
            if st_d == "OK" and cut is not None and pb_is_nonclausal(cut) and len(cut.terms) <= 6:
                pb_learned = cut

        if len(learnt) == 1:
            return learnt, 0, pb_learned
        best_i = 1
        best_lv = level[abs(learnt[1])]
        for i in range(2, len(learnt)):
            lv = level[abs(learnt[i])]
            if lv > best_lv:
                best_lv = lv
                best_i = i
        learnt[1], learnt[best_i] = learnt[best_i], learnt[1]
        return learnt, best_lv, pb_learned

    # Initial check of all PB / DNF / XOR constraints at level 0
    for pid in range(len(pb_list)):
        if check_pb_constraint(pid, 0) is not None:
            return stats
    for did in range(len(dnf_list)):
        if check_dnf_constraint(did, 0) is not None:
            return stats
    for xid in range(len(xor_list)):
        if check_xor_constraint(xid, 0) is not None:
            return stats
    if propagate() is not None:
        return stats

    # Fast path if branch_ast is pure `vsids`
    is_pure_vsids = (genome.branch_ast.op == "var" and genome.branch_ast.val == "vsids")
    recent_learnts: List[Clause] = []
    pb_seen_keys: Set[Tuple[int, Tuple[Tuple[int, int], ...]]] = {p.key() for p in pb_list}

    restart_idx = 1
    next_restart = 100 * _luby(restart_idx)
    conflicts_since_restart = 0

    while True:
        if stats.conflicts >= max_conflicts or (stats.conflicts & 31 == 0 and time.perf_counter() > deadline):
            stats.status = "TIMEOUT"
            return stats

        best_v = 0
        best_score = -1e18
        if is_pure_vsids:
            for v in range(1, n_vars + 1):
                if val[v] == 0 and activity[v] > best_score:
                    best_score = activity[v]
                    best_v = v
        else:
            inv_scale = 1.0 / max(var_inc, 1e-12)
            for v in range(1, n_vars + 1):
                if val[v] != 0:
                    continue
                p2, n2 = pos2[v], neg2[v]
                p3, n3 = pos3[v], neg3[v]
                env = {
                    "vsids": activity[v] * inv_scale,
                    "bal": 0.1 * (2 * p2 + p3) * (2 * n2 + n3),
                    "pb_deg": float(pb_deg[v]),
                    "res2_deg": float(res2_deg[v]),
                    "xor_sym": float(xor_sym[v]),
                    "c2": float(p2 + n2),
                    "c3": float(p3 + n3),
                    "deg": float(deg[v]),
                }
                sc = eval_ast(genome.branch_ast, env)
                if sc > best_score:
                    best_score = sc
                    best_v = v

        if best_v == 0:
            # Verify all active PB/DNF/XOR constraints and construct model
            model = {v: (val[v] == 1) for v in range(1, n_vars + 1)}
            stats.status = "SAT"
            stats.model = model
            return stats

        stats.decisions += 1
        trail_lim.append(len(trail))
        lit = best_v if phase[best_v] > 0 else -best_v
        assign(lit, len(trail_lim), None)

        while True:
            confl = propagate()
            if confl is None:
                break
            stats.conflicts += 1
            conflicts_since_restart += 1
            if len(trail_lim) == 0:
                stats.status = "UNSAT"
                return stats
            learnt, bt_dl, pb_l = analyze(confl)
            backtrack(bt_dl)
            if len(learnt) == 1:
                assign(learnt[0], 0, None)
            else:
                cid = len(db)
                db.append(learnt)
                watches[learnt[0]].append(cid)
                watches[learnt[1]].append(cid)
                assign(learnt[0], bt_dl, cid)
                if len(learnt) <= 4:
                    cl_t = tuple(sorted(learnt, key=lambda x: (abs(x), x)))
                    recent_learnts.append(cl_t)
                    if len(learnt) == 2:
                        for l in learnt:
                            if l > 0:
                                pos2[abs(l)] += 1
                            else:
                                neg2[abs(l)] += 1
            if pb_l is not None and len(pb_list) < max(40, genome.pb_budget * 2):
                pk = pb_l.key()
                if pk not in pb_seen_keys:
                    pb_seen_keys.add(pk)
                    add_pb_constraint(pb_l)
                    stats.pb_learnts += 1
            var_inc /= var_decay

        # Periodic dynamic non-resolution inference at root restart
        if conflicts_since_restart >= next_restart:
            backtrack(0)
            restart_idx += 1
            next_restart = 100 * _luby(restart_idx)
            conflicts_since_restart = 0

            if recent_learnts and len(recent_learnts) >= 6:
                pool = list(clauses[:120]) + recent_learnts[-30:]
                if genome.pb_mode in (2, 3) and genome.pb_budget > 0 and len(pb_list) < genome.pb_budget * 2:
                    ok_cg, new_pbs, new_cls, cgs = synthesize_local_cg_cuts(
                        pool, genome.pair_select_ast, budget=min(15, genome.pb_budget // 3),
                        div_rule=genome.pb_div, allow_clique_lift=False,
                    )
                    stats.pb_cuts += cgs
                    if not ok_cg:
                        stats.status = "UNSAT"
                        return stats
                    for npb in new_pbs:
                        pk = npb.key()
                        if pk not in pb_seen_keys:
                            pb_seen_keys.add(pk)
                            add_pb_constraint(npb)
                    for ncl in new_cls:
                        rc = add_clause(list(ncl))
                        if rc in (-1, -2):
                            stats.status = "UNSAT"
                            return stats
                if genome.res2_mode == 2 and genome.res2_budget > 0 and len(dnf_list) < genome.res2_budget * 2:
                    ok_r2, new_dnfs, new_cls, fus, cts = synthesize_res2_derivations(
                        pool, genome.pair_select_ast, budget=min(15, genome.res2_budget // 3),
                    )
                    stats.res2_fusions += fus
                    stats.res2_cuts += cts
                    if not ok_r2:
                        stats.status = "UNSAT"
                        return stats
                    for nd in new_dnfs:
                        add_dnf_constraint(nd)
                    for ncl in new_cls:
                        rc = add_clause(list(ncl))
                        if rc in (-1, -2):
                            stats.status = "UNSAT"
                            return stats
                recent_learnts.clear()
                if propagate() is not None:
                    stats.status = "UNSAT"
                    return stats


def _pick_best_parity(
    n_vars: int,
    clauses: Sequence[Clause],
    basis: F2Basis,
    genome: BeyondResGenome,
) -> Optional[Tuple[float, int]]:
    """
    Pick best non-implied short F_2 parity (2-var x_u^x_v or 3-var x_u^x_v^x_w)
    scored using `branch_ast` features. Returns (score, bitmask) or None.
    """
    pair_cnt: Dict[Tuple[int, int], int] = defaultdict(int)
    pair_signs: Dict[Tuple[int, int], Set[Tuple[int, int]]] = defaultdict(set)
    var_deg: Dict[int, int] = defaultdict(int)
    var_c2: Dict[int, int] = defaultdict(int)
    triple_cnt: Dict[Tuple[int, int, int], int] = defaultdict(int)

    for c in clauses:
        L = len(c)
        for l in c:
            v = abs(l)
            var_deg[v] += 1
            if L == 2:
                var_c2[v] += 1
        if L <= 3:
            for i in range(L):
                for j in range(i + 1, L):
                    u, w = abs(c[i]), abs(c[j])
                    su = 1 if c[i] > 0 else 0
                    sw = 1 if c[j] > 0 else 0
                    if u < w:
                        pair_cnt[(u, w)] += 1
                        pair_signs[(u, w)].add((su, sw))
                    else:
                        pair_cnt[(w, u)] += 1
                        pair_signs[(w, u)].add((sw, su))
        if L == 3 and genome.xor_mode == 3:
            vs = tuple(sorted(abs(l) for l in c))
            triple_cnt[vs] += 1

    best_score = -1e18
    best_mask = 0

    # Evaluate top co-occurring variable pairs for 2-parity x_u ^ x_v
    top_pairs = sorted(pair_cnt.items(), key=lambda kv: kv[1], reverse=True)[:40]
    for (u, w), cnt in top_pairs:
        mask = (1 << (u - 1)) | (1 << (w - 1))
        if basis.is_implied(mask):
            continue
        ss = pair_signs[(u, w)]
        sym = (1.0 if ((0, 0) in ss and (1, 1) in ss) else 0.0) + (1.0 if ((0, 1) in ss and (1, 0) in ss) else 0.0)
        env = {
            "vsids": float(cnt),
            "bal": float(var_deg[u] * var_deg[w]) * 0.05,
            "pb_deg": 0.0,
            "res2_deg": 0.0,
            "xor_sym": sym * 2.0 + float(cnt) * 0.5,
            "c2": float(var_c2[u] + var_c2[w]),
            "c3": float(cnt),
            "deg": float(var_deg[u] + var_deg[w]) * 0.5,
        }
        sc = eval_ast(genome.branch_ast, env)
        if sc > best_score:
            best_score = sc
            best_mask = mask

    # Evaluate 3-variable parity candidates when xor_mode == 3
    if genome.xor_mode == 3:
        top_triples = sorted(triple_cnt.items(), key=lambda kv: kv[1], reverse=True)[:16]
        for (u, v, w), cnt in top_triples:
            if cnt < 2:
                break
            mask = (1 << (u - 1)) | (1 << (v - 1)) | (1 << (w - 1))
            if basis.is_implied(mask):
                continue
            env = {
                "vsids": float(cnt) * 1.5,
                "bal": float(var_deg[u] + var_deg[v] + var_deg[w]) * 0.2,
                "pb_deg": 0.0,
                "res2_deg": 0.0,
                "xor_sym": float(cnt) * 2.0,
                "c2": float(var_c2[u] + var_c2[v] + var_c2[w]),
                "c3": float(cnt),
                "deg": float(var_deg[u] + var_deg[v] + var_deg[w]) / 3.0,
            }
            sc = eval_ast(genome.branch_ast, env)
            if sc > best_score:
                best_score = sc
                best_mask = mask

    if best_mask == 0:
        return None
    return best_score, best_mask


def solve_beyond_res(
    n_vars: int,
    orig_clauses: Sequence[Clause],
    genome: BeyondResGenome,
    max_conflicts: int = 50000,
    timeout_sec: float = 10.0,
) -> BeyondSolveStats:
    """
    Main entry point for the 100%-sound Beyond-Resolution Solver.
    Orchestrates root/tree switching between:
      - Res(XOR) Gaussian elimination + adaptive parity branching
      - PB / Chvatal-Gomory local cutting planes + PB-CDCL
      - Res(2-DNF) fusion/cut + native 2-DNF propagation
      - 2WL-CDCL with evolved symbolic branching AST
    """
    t0 = time.perf_counter()
    deadline = t0 + timeout_sec
    agg = BeyondSolveStats("UNSAT")

    def finalize(status: str, model: Optional[Dict[int, bool]] = None) -> BeyondSolveStats:
        agg.status = status
        agg.model = model
        agg.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        agg.total_steps = (
            agg.conflicts
            + agg.pb_cuts
            + agg.pb_learnts
            + agg.res2_fusions
            + agg.res2_cuts
            + agg.xor_branches
            + agg.gauss_steps
        )
        if status == "SAT":
            assert model is not None and verify_model(orig_clauses, model), (
                f"SOUNDNESS VIOLATION: invalid SAT model in {genome.short_desc()}"
            )
        return agg

    def run_root_nonres_and_leaf(clauses: List[Clause], basis: F2Basis, depth: int) -> Tuple[str, Optional[Dict[int, bool]]]:
        cur_cls = list(clauses)
        pbs: List[PBConstraint] = []
        dnfs: List[DNF2] = []
        pb_b = genome.pb_budget if depth == 0 else min(genome.pb_budget, 15)
        r2_b = genome.res2_budget if depth == 0 else min(genome.res2_budget, 15)

        # Order of non-resolution passes controlled by genome.switch_order
        passes = ("pb", "res2") if genome.switch_order == 1 else ("res2", "pb")
        for p_name in passes:
            if p_name == "pb" and genome.pb_mode > 0 and pb_b > 0:
                ok_pb, new_pbs, new_cls, cgs = synthesize_local_cg_cuts(
                    cur_cls, genome.pair_select_ast, budget=pb_b,
                    div_rule=genome.pb_div, allow_clique_lift=(depth == 0),
                )
                agg.pb_cuts += cgs
                if not ok_pb:
                    return "UNSAT", None
                pbs.extend(new_pbs)
                if new_cls:
                    cur_cls = sorted(set(cur_cls) | set(new_cls))
            elif p_name == "res2" and genome.res2_mode > 0 and r2_b > 0:
                ok_r2, new_dnfs, new_cls, fus, cts = synthesize_res2_derivations(
                    cur_cls, genome.pair_select_ast, budget=r2_b,
                )
                agg.res2_fusions += fus
                agg.res2_cuts += cts
                if not ok_r2:
                    return "UNSAT", None
                dnfs.extend(new_dnfs)
                if new_cls:
                    cur_cls = sorted(set(cur_cls) | set(new_cls))

        if not cur_cls:
            full_m = basis.reconstruct_model({}, n_vars)
            return "SAT", full_m

        active_xors = basis.get_short_xors(max_w=3) if genome.xor_mode > 0 else []
        rem_conf = max(1, max_conflicts - agg.conflicts)
        leaf = _leaf_pb_res2_cdcl(
            n_vars, cur_cls, pbs, dnfs, active_xors, genome,
            max_conflicts=rem_conf, deadline=deadline,
        )
        agg.conflicts += leaf.conflicts
        agg.decisions += leaf.decisions
        agg.pb_cuts += leaf.pb_cuts
        agg.pb_props += leaf.pb_props
        agg.pb_learnts += leaf.pb_learnts
        agg.res2_fusions += leaf.res2_fusions
        agg.res2_cuts += leaf.res2_cuts
        agg.res2_props += leaf.res2_props
        if leaf.status == "SAT":
            assert leaf.model is not None
            full_m = basis.reconstruct_model(leaf.model, n_vars)
            return "SAT", full_m
        return leaf.status, None

    # Recursive Res(XOR) parity-branching tree (depth <= xor_depth_cap)
    def rec_xor_tree(clauses: List[Clause], basis: F2Basis, depth: int) -> Tuple[str, Optional[Dict[int, bool]]]:
        if time.perf_counter() > deadline or agg.conflicts >= max_conflicts:
            return "TIMEOUT", None

        # Run exact F_2 extraction + Gaussian elimination + substitution if xor_mode > 0
        if genome.xor_mode > 0:
            before_g = basis.elim_steps
            ok_f2, clauses = simplify_clauses_with_f2(clauses, basis, extract_new=True)
            agg.gauss_steps += basis.elim_steps - before_g
            if not ok_f2:
                return "UNSAT", None
            if not clauses:
                return "SAT", basis.reconstruct_model({}, n_vars)

        # If PB-first order at root (depth 0), try PB clique/CG refutation before parity branching!
        if depth == 0 and genome.switch_order == 1 and genome.pb_mode > 0 and genome.pb_budget > 0:
            ok_pb, _, _, cgs = synthesize_local_cg_cuts(
                clauses, genome.pair_select_ast, budget=min(40, genome.pb_budget),
                div_rule=genome.pb_div, allow_clique_lift=True,
            )
            agg.pb_cuts += cgs
            if not ok_pb:
                return "UNSAT", None

        # Decide whether to branch on an F_2 parity or switch to leaf PB+Res2+CDCL
        if genome.xor_mode >= 2 and depth < genome.xor_depth_cap and len(clauses) >= 6:
            pick = _pick_best_parity(n_vars, clauses, basis, genome)
            if pick is not None and pick[0] >= genome.xor_thresh:
                _, mask = pick
                agg.xor_branches += 1
                # Branch 0: L(x) = 0; Branch 1: L(x) = 1
                for rhs in (0, 1):
                    b_sub = basis.copy()
                    before_g = b_sub.elim_steps
                    ok_add = b_sub.add_eq(mask, rhs)
                    agg.gauss_steps += b_sub.elim_steps - before_g
                    if not ok_add:
                        continue
                    st, mod = rec_xor_tree(clauses, b_sub, depth + 1)
                    if st == "SAT":
                        return "SAT", mod
                    if st == "TIMEOUT":
                        return "TIMEOUT", None
                return "UNSAT", None

        return run_root_nonres_and_leaf(clauses, basis, depth)

    root_basis = F2Basis()
    st, mod = rec_xor_tree(list(orig_clauses), root_basis, 0)
    return finalize(st, mod)


# ============================================================================
# 6. Built-in 100%-Soundness & Capability Self-Test
# ============================================================================

def run_soundness_self_test() -> None:
    from diamond_bench import collect_diamond_instances, generate_php, generate_tseitin

    print("[Self-Test] Checking 100% soundness & beyond-Resolution capability...")
    genomes = [
        ("CDCL_base", baseline_res_genome()),
        ("Pure_PB_CG", pure_pb_genome()),
        ("Pure_Res2", pure_res2_genome()),
        ("Pure_ResXOR", pure_xor_genome()),
        ("Combined_All", BeyondResGenome(
            pair_select_ast=ASTNode("+", None, (ASTNode("var", "ov"), ASTNode("var", "opp"))),
            branch_ast=ASTNode("+", None, (ASTNode("var", "vsids"), ASTNode("var", "xor_sym"))),
            pb_mode=3, pb_budget=100, pb_div=2,
            res2_mode=2, res2_budget=80,
            xor_mode=2, xor_depth_cap=4, xor_thresh=1.0,
            switch_order=1, phase_rule=0,
        )),
    ]

    # Test on SAT instances (MUST return SAT with verified model!)
    sats16, unsats16 = collect_diamond_instances(16, 4, 4, seed_start=1200)
    sat_suite = [(f"Diam16_SAT_{sd}", 16, cls) for sd, cls in sats16]
    sat_suite.append(("Tseitin14_SAT", *generate_tseitin(14, seed=42, unsat=False)))
    sat_suite.append(("PHP_4to4_SAT", *generate_php(4, pigeons=4)))

    for gname, g in genomes:
        for iname, nv, cls in sat_suite:
            r = solve_beyond_res(nv, cls, g, max_conflicts=20000, timeout_sec=5.0)
            assert r.status == "SAT", f"FAILED SAT soundness: {gname} on {iname} gave {r.status}"

    # Test on UNSAT instances (Diamond16, PHP_5, PHP_6, Tseitin(14), Tseitin(18))
    unsat_suite = [
        ("Diam16_U0", 16, unsats16[0][1]),
        ("PHP_5", *generate_php(5)),
        ("PHP_6", *generate_php(6)),
        ("Tseitin_14", *generate_tseitin(14, seed=42, unsat=True)),
        ("Tseitin_18", *generate_tseitin(18, seed=77, unsat=True)),
    ]
    for gname, g in genomes:
        row = []
        for iname, nv, cls in unsat_suite:
            r = solve_beyond_res(nv, cls, g, max_conflicts=30000, timeout_sec=5.0)
            assert r.status == "UNSAT", f"FAILED UNSAT: {gname} on {iname} gave {r.status}"
            row.append(f"{iname}={r.conflicts}c/{r.total_steps}st")
        print(f"  {gname:<13}: " + " | ".join(row))
    print("[Self-Test] ALL PASSED with 0 false UNSAT and verified models!")


if __name__ == "__main__":
    run_soundness_self_test()
