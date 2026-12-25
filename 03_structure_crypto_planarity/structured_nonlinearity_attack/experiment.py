#!/usr/bin/env python3
"""
Track 19 — Structured Nonlinearity Attack (`structured_nonlinearity_attack`)
============================================================================
Pure Python 3 (standard library only). 100% blind from raw CNF, 100% sound & verified.

Two non-resolution algebraic attacks on the two hardest applied NP "tough nuts"
from Track 15:

  Attack A — Blind XSL / Implicit Quadratic S-box Invariants (Courtois–Pieprzyk 2002)
             on Mini-SPN (PRESENT 4-bit S-box, 8b/12b, 1R–4R KeyRec, NoColl, ImpDiff):
      1. Blindly decompose raw CNF into linear F_2 XOR layers + dense <=8-var S-box blocks.
      2. Compute exact basis of implicit degree<=2 equations via F_2 nullspace of
         the evaluation matrix (exact 21 equations per 4-bit PRESENT S-box).
      3. Run iterative Blind Deg-2 Gauss fixpoint (linear substitution <-> Deg-2 RREF
         + extra-clause refutation + factored 2-clause extraction).
      4. Run Blind XL Degree-3 (Macaulay matrix) and measure exact rank deficiency
         (Cid–Leurent XSL barrier!).
      5. Run Blind-XSL (Deg-2) <-> 2WL-CDCL hybrid: export derived linear & 2-clauses +
         quadratic-degree VSIDS + online provenance-tracked Deg-2 quadratic propagator!

  Attack B — Blind Arithmetic Super-Gate Folding (Kaufmann–Biere / IPS Telescoping)
             + Bit-by-Bit Hensel Lifting on Wallace-Tree Binary Multiplier CNFs
             (Factorization & Primality up to 20–24 bits):
      1. Blindly detect AND2, XOR2, MAJ3, XOR3 gates from raw unmodified CNF and pair
         Full-Adders (a + b + c - s - 2*cout = 0) and Half-Adders (a + b - s - 2*cout = 0).
      2. Propagate relative bit-shifts across the adder DAG, bipartite-decompose
         partial products into P and Q, and symbolically verify 100% telescoping of
         all internal wires into exact integer equation P * Q = M!
      3. Solve via bit-by-bit Hensel lifting P * Q == M (mod 2^k) with exact forward
         gate reconstruction & full CNF verification, AND compare against
         AdderFold <-> CDCL hybrid, Pure 2WL-CDCL, and HybridSolver v1!
      4. Measure exact 2^{n/2} Hensel branching wall (the true RSA barrier!).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Reuse exact Track 15 benchmarks, verifiers, Pure 2WL-CDCL, and HybridSolver v1
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRACK15_DIR = os.path.join(ROOT_DIR, "03_structure_crypto_planarity", "unified_hybrid_solver")
sys.path.insert(0, TRACK15_DIR)

import benchmarks as B
import solver as S

Clause = Tuple[int, ...]


# ============================================================================
# SHARED RESULT STRUCTURE & STRICT VERIFICATION
# ============================================================================

@dataclass
class AttackResult:
    status: str  # "SAT", "UNSAT", "TIMEOUT", "OPEN"
    method: str = ""
    decisions: int = 0
    conflicts: int = 0
    propagations: int = 0
    elapsed_ms: float = 0.0
    model: Optional[Dict[int, int]] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""


def strict_verify(bm: B.Benchmark, res: AttackResult, label: str) -> str:
    """100% strict verification of SAT model (raw CNF + domain) and UNSAT expectation."""
    if res.status in ("TIMEOUT", "OPEN"):
        return res.status
    assert res.status == bm.expected, (
        f"SOUNDNESS BUG in {label} on {bm.name}: expected={bm.expected}, got={res.status}"
    )
    if res.status == "SAT":
        assert res.model is not None, f"{label} returned SAT with model=None on {bm.name}"
        assert B.verify_cnf(bm.clauses, res.model), (
            f"CNF VERIFY FAILED for {label} on {bm.name}!"
        )
        if bm.domain_verify is not None:
            ok, msg = bm.domain_verify(res.model)
            assert ok, f"DOMAIN VERIFY FAILED for {label} on {bm.name}: {msg}"
            return msg
        return "SAT-CNF-OK"
    return "UNSAT-SOUND"


# ============================================================================
# ATTACK A: BLIND XSL / IMPLICIT QUADRATIC S-BOX INVARIANTS + DEG-2 <-> CDCL
# ============================================================================

def blind_decompose_cnf_for_xsl(
    num_vars: int, clauses: Sequence[Clause]
) -> Tuple[str, Dict[int, int], List[Tuple[Tuple[int, ...], int]], List[Tuple[List[int], List[Clause]]], List[Clause]]:
    """
    100% blind structural decomposition of raw CNF:
      1. Pure Unit Propagation -> fixed variable map.
      2. Exact F_2 XOR equation extraction (arity 2..4).
      3. Connected components (and dense <=8-var clustering if needed) of non-XOR clauses.
    Returns (status, fixed_map, xor_eqs, blocks, extra_clauses).
    """
    fixed: Dict[int, int] = {}
    cur: List[Clause] = [tuple(c) for c in clauses]

    while True:
        units = [c[0] for c in cur if len(c) == 1]
        if not units:
            break
        for u in units:
            v = abs(u)
            val = 1 if u > 0 else 0
            if v in fixed and fixed[v] != val:
                return "UNSAT", fixed, [], [], []
            fixed[v] = val
        nxt: List[Clause] = []
        for c in cur:
            sat = False
            rem: List[int] = []
            for l in c:
                v = abs(l)
                if v in fixed:
                    if (l > 0 and fixed[v] == 1) or (l < 0 and fixed[v] == 0):
                        sat = True
                        break
                else:
                    rem.append(l)
            if not sat:
                if not rem:
                    return "UNSAT", fixed, [], [], []
                nxt.append(tuple(rem))
        cur = nxt

    if not cur:
        return "SAT", fixed, [], [], []

    # Detect exact XOR equations of arity 2..4
    by_vars: Dict[Tuple[int, ...], List[Tuple[int, Clause]]] = defaultdict(list)
    for idx, c in enumerate(cur):
        if 2 <= len(c) <= 4:
            vs = tuple(sorted(abs(l) for l in c))
            if len(set(vs)) == len(c):
                by_vars[vs].append((idx, c))

    xor_eqs: List[Tuple[Tuple[int, ...], int]] = []
    xor_clause_idxs: Set[int] = set()
    for vs, items in by_vars.items():
        k = len(vs)
        if len(items) == (1 << (k - 1)):
            parities: Set[int] = set()
            seen_signs: Set[Tuple[int, ...]] = set()
            for _, c in items:
                s = tuple(1 if l < 0 else 0 for l in sorted(c, key=lambda x: abs(x)))
                seen_signs.add(s)
                parities.add(sum(s) % 2)
            if len(seen_signs) == (1 << (k - 1)) and len(parities) == 1:
                p = next(iter(parities))
                xor_eqs.append((vs, 1 - p))
                for idx, _ in items:
                    xor_clause_idxs.add(idx)

    # Partition remaining non-XOR clauses into dense blocks (<=8 vars)
    non_xor = [(idx, c) for idx, c in enumerate(cur) if idx not in xor_clause_idxs]
    small_non_xor = [(idx, c) for idx, c in non_xor if len(c) <= 6]
    extra_clauses = [c for _, c in non_xor if len(c) > 6]

    adj: Dict[int, Set[int]] = defaultdict(set)
    for _, c in small_non_xor:
        vs = [abs(l) for l in c]
        for v in vs:
            adj[v].update(vs)

    seen_v: Set[int] = set()
    blocks: List[Tuple[List[int], List[Clause]]] = []
    for v in sorted(adj.keys()):
        if v in seen_v:
            continue
        comp: Set[int] = set()
        stack = [v]
        while stack:
            u = stack.pop()
            if u in comp:
                continue
            comp.add(u)
            for nb in adj[u]:
                if nb not in comp:
                    stack.append(nb)
        seen_v |= comp
        b_cls = [c for _, c in small_non_xor if all(abs(l) in comp for l in c)]
        if len(comp) <= 8:
            blocks.append((sorted(comp), b_cls))
        else:
            # General dense <=8-var greedy clustering fallback for non-disconnected circuits
            coocc: Dict[Tuple[int, int], int] = defaultdict(int)
            for c in b_cls:
                vs = sorted(abs(l) for l in c)
                for i in range(len(vs)):
                    for j in range(i + 1, len(vs)):
                        coocc[(vs[i], vs[j])] += 1
            remaining = set(comp)
            while remaining:
                seed_v = max(
                    remaining,
                    key=lambda x: sum(
                        coocc[(min(x, y), max(x, y))] for y in remaining if y != x
                    ),
                )
                cluster = {seed_v}
                while len(cluster) < 8:
                    cands = [y for y in remaining if y not in cluster]
                    if not cands:
                        break
                    best_y = max(
                        cands,
                        key=lambda y: sum(coocc[(min(y, x), max(y, x))] for x in cluster),
                    )
                    score = sum(coocc[(min(best_y, x), max(best_y, x))] for x in cluster)
                    if score == 0:
                        break
                    cluster.add(best_y)
                c_cls = [c for c in b_cls if all(abs(l) in cluster for l in c)]
                if c_cls:
                    blocks.append((sorted(cluster), c_cls))
                remaining -= cluster
            # Any cross-cluster clauses stay as extra_clauses
            covered_cls = {c for _, c_cls in blocks for c in c_cls}
            for c in b_cls:
                if c not in covered_cls:
                    extra_clauses.append(c)

    return "OPEN", fixed, xor_eqs, blocks, extra_clauses


def compute_block_quadratic_nullspace(
    vs: Sequence[int], b_cls: Sequence[Clause]
) -> Tuple[int, List[Set[Tuple[int, ...]]]]:
    """
    Compute the exact F_2 right nullspace of the degree<=2 monomial evaluation matrix
    over all valid truth-table points of block `vs` satisfying `b_cls`.
    Returns (num_valid_points, list_of_quadratic_polynomials).
    Each polynomial is a set of sorted global variable tuples (len in {0, 1, 2}).
    """
    k = len(vs)
    v2i = {v: i for i, v in enumerate(vs)}
    pts: List[int] = []
    for z in range(1 << k):
        ok = True
        for cl in b_cls:
            sat = False
            for l in cl:
                bit = (z >> v2i[abs(l)]) & 1
                if (l > 0 and bit == 1) or (l < 0 and bit == 0):
                    sat = True
                    break
            if not sat:
                ok = False
                break
        if ok:
            pts.append(z)

    if not pts:
        return 0, []

    monos: List[Tuple[int, ...]] = (
        [()]
        + [(i,) for i in range(k)]
        + [(i, j) for i in range(k) for j in range(i + 1, k)]
    )

    # Proper full RREF over F_2
    pivots: Dict[int, int] = {}
    for z in pts:
        r = 0
        for col, m in enumerate(monos):
            val = 1
            for b in m:
                val &= (z >> b) & 1
            if val:
                r |= (1 << col)
        for pc, prow in list(pivots.items()):
            if (r >> pc) & 1:
                r ^= prow
        if r == 0:
            continue
        c = (r & -r).bit_length() - 1
        for pc in list(pivots.keys()):
            if (pivots[pc] >> c) & 1:
                pivots[pc] ^= r
        pivots[c] = r

    free_cols = [c for c in range(len(monos)) if c not in pivots]
    eqs: List[Set[Tuple[int, ...]]] = []
    for fc in free_cols:
        vec = 1 << fc
        for pc, prow in pivots.items():
            if (prow >> fc) & 1:
                vec |= (1 << pc)
        poly: Set[Tuple[int, ...]] = set()
        tmp = vec
        while tmp:
            b = (tmp & -tmp).bit_length() - 1
            tmp ^= (1 << b)
            poly.add(tuple(sorted(vs[idx] for idx in monos[b])))
        eqs.append(poly)

    # Soundness check: every equation must vanish on ALL valid points
    for z in pts:
        for poly in eqs:
            acc = 0
            for m in poly:
                val = 1
                for gv in m:
                    val &= (z >> v2i[gv]) & 1
                acc ^= val
            assert acc == 0, "Block quadratic nullspace soundness bug!"

    return len(pts), eqs


def _lin_rref_and_expr(
    all_v: Sequence[int],
    v2idx: Dict[int, int],
    lin_eqs: Sequence[Tuple[Tuple[int, ...], int]],
) -> Tuple[str, List[int], Dict[int, Tuple[int, List[int]]], Dict[int, int]]:
    """
    Compute full F_2 RREF of `lin_eqs` using blind Markowitz minimum-degree pivoting
    (eliminate low-occurrence variables first so high-centrality hub variables form the
    free basis and substituted quadratic expressions stay maximally sparse!).
    Expresses every variable in `all_v` as (const_bit, list_of_free_var_indices).
    Returns (status in {"OK","UNSAT"}, free_vars, expr, lin_piv).
    """
    occ: Dict[int, int] = defaultdict(int)
    for vs, _ in lin_eqs:
        for v in vs:
            occ[v] += 1
    order = sorted(all_v, key=lambda v: (occ[v], v))
    o2i = {v: i for i, v in enumerate(order)}

    lin_piv: Dict[int, int] = {}
    for vs, rhs in lin_eqs:
        row = rhs & 1
        for v in vs:
            row ^= (1 << (o2i[v] + 1))
        for pc, prow in list(lin_piv.items()):
            if (row >> pc) & 1:
                row ^= prow
        if row == 1:
            return "UNSAT", [], {}, lin_piv
        if row == 0:
            continue
        c = ((row >> 1) & -(row >> 1)).bit_length()  # lowest XOR-occurrence variable!
        for pc in list(lin_piv.keys()):
            if (lin_piv[pc] >> c) & 1:
                lin_piv[pc] ^= row
        lin_piv[c] = row

    free_vars = [order[i] for i in range(len(order)) if (i + 1) not in lin_piv]
    fv2i = {v: i for i, v in enumerate(free_vars)}
    expr: Dict[int, Tuple[int, List[int]]] = {}
    for v in all_v:
        col = o2i[v] + 1
        if col in lin_piv:
            prow = lin_piv[col] ^ (1 << col)
            c0 = prow & 1
            fvs: List[int] = []
            tmp = prow >> 1
            while tmp:
                b = (tmp & -tmp).bit_length() - 1
                tmp ^= (1 << b)
                fvs.append(fv2i[order[b]])
            expr[v] = (c0, fvs)
        else:
            expr[v] = (0, [fv2i[v]])
    return "OK", free_vars, expr, lin_piv


def _substitute_quads(
    raw_quads: Sequence[Set[Tuple[int, ...]]],
    expr: Dict[int, Tuple[int, List[int]]],
) -> List[Set[Tuple[int, ...]]]:
    """Substitute affine linear expressions `expr` into all quadratic polynomials."""
    out: List[Set[Tuple[int, ...]]] = []
    for poly in raw_quads:
        sp: Set[Tuple[int, ...]] = set()
        for m in poly:
            lm = len(m)
            if lm == 0:
                sp ^= {()}
            elif lm == 1:
                c0, fvs = expr[m[0]]
                if c0:
                    sp ^= {()}
                for fi in fvs:
                    sp ^= {(fi,)}
            else:
                c1, f1 = expr[m[0]]
                c2, f2 = expr[m[1]]
                if c1 and c2:
                    sp ^= {()}
                if c1:
                    for fi in f2:
                        sp ^= {(fi,)}
                if c2:
                    for fi in f1:
                        sp ^= {(fi,)}
                for a in f1:
                    for b in f2:
                        if a == b:
                            sp ^= {(a,)}
                        elif a < b:
                            sp ^= {(a, b)}
                        else:
                            sp ^= {(b, a)}
        if sp:
            out.append(sp)
    return out


def _eval_extra_clauses_under_expr(
    extra_clauses: Sequence[Clause],
    fixed: Dict[int, int],
    expr: Dict[int, Tuple[int, List[int]]],
) -> str:
    """Check if any extra clause is completely falsified by constant linear expressions."""
    for cl in extra_clauses:
        all_false = True
        for l in cl:
            v = abs(l)
            val: Optional[int] = None
            if v in fixed:
                val = fixed[v]
            elif v in expr and len(expr[v][1]) == 0:
                val = expr[v][0]
            if val is None:
                all_false = False
                break
            if (l > 0 and val == 1) or (l < 0 and val == 0):
                all_false = False
                break
        if all_false:
            return "UNSAT"
    return "OPEN"


def _extract_2var_quad_consequences(
    prow: int,
    all_monos: Sequence[Tuple[int, ...]],
    free_vars: Sequence[int],
) -> Tuple[str, List[Tuple[Tuple[int, ...], int]], List[Clause]]:
    """
    If a degree-2 row involves ONLY variables {a, b}, inspect all 4 truth values
    to extract exact sound consequences: UNSAT, forced units, linear eq, or 2-clause!
    """
    monos_in: List[Tuple[int, ...]] = []
    vs_set: Set[int] = set()
    tmp = prow
    while tmp:
        b = (tmp & -tmp).bit_length() - 1
        tmp ^= (1 << b)
        m = all_monos[b]
        monos_in.append(m)
        vs_set.update(m)
    if len(vs_set) != 2:
        return "NONE", [], []
    a, b_idx = sorted(vs_set)
    va, vb = free_vars[a], free_vars[b_idx]
    valid: List[Tuple[int, int]] = []
    for xa in (0, 1):
        for xb in (0, 1):
            acc = 0
            for m in monos_in:
                if len(m) == 0:
                    acc ^= 1
                elif len(m) == 1:
                    acc ^= (xa if m[0] == a else xb)
                else:
                    acc ^= (xa & xb)
            if acc == 0:
                valid.append((xa, xb))
    if len(valid) == 0:
        return "UNSAT", [], []
    if len(valid) == 1:
        xa, xb = valid[0]
        return "LIN", [((va,), xa), ((vb,), xb)], []
    if len(valid) == 2:
        (x0, y0), (x1, y1) = valid
        if x0 == x1:
            return "LIN", [((va,), x0)], []
        if y0 == y1:
            return "LIN", [((vb,), y0)], []
        return "LIN", [((min(va, vb), max(va, vb)), x0 ^ y0)], []
    if len(valid) == 3:
        forb = (set([(0, 0), (0, 1), (1, 0), (1, 1)]) - set(valid)).pop()
        la = -va if forb[0] == 1 else va
        lb = -vb if forb[1] == 1 else vb
        cl = tuple(sorted((la, lb), key=lambda x: (abs(x), x)))
        return "2CL", [], [cl]
    return "NONE", [], []


def _reconstruct_xsl_model(
    num_vars: int,
    orig_clauses: Sequence[Clause],
    fixed: Dict[int, int],
    expr: Dict[int, Tuple[int, List[int]]],
    free_vars: Sequence[int],
    free_assign: Dict[int, int],
) -> Optional[Dict[int, int]]:
    model = {v: 0 for v in range(1, num_vars + 1)}
    for v, val in fixed.items():
        model[v] = val
    for v, (c0, fvs) in expr.items():
        val = c0
        for fi in fvs:
            val ^= free_assign.get(fi, 0)
        model[v] = val
    if B.verify_cnf(orig_clauses, model):
        return model
    return None


def run_blind_xsl_core(
    num_vars: int,
    orig_clauses: Sequence[Clause],
    enable_xl_d3: bool = True,
    d3_max_free: int = 34,
    d3_timeout_sec: float = 4.0,
) -> Tuple[AttackResult, Dict[str, Any]]:
    """
    Run pure 0-branching Blind XSL (Iterative Deg-2 Gauss + optional XL Degree-3).
    Returns (AttackResult, state_dict_for_cdcl_hybrid).
    """
    t0 = time.perf_counter()
    st, fixed, xors, blocks, extra = blind_decompose_cnf_for_xsl(num_vars, orig_clauses)
    if st == "UNSAT":
        return AttackResult(
            status="UNSAT", method="Blind-XSL(UP)", elapsed_ms=(time.perf_counter() - t0) * 1000.0
        ), {}
    if st == "SAT":
        m = {v: fixed.get(v, 0) for v in range(1, num_vars + 1)}
        return AttackResult(
            status="SAT", method="Blind-XSL(UP)", model=m, elapsed_ms=(time.perf_counter() - t0) * 1000.0
        ), {}

    # Compute exact quadratic nullspace for every blindly extracted S-box block
    raw_quads: List[Set[Tuple[int, ...]]] = []
    block_sizes: List[int] = []
    eqs_per_block: List[int] = []
    for vs, b_cls in blocks:
        n_pts, q_eqs = compute_block_quadratic_nullspace(vs, b_cls)
        if n_pts == 0:
            return AttackResult(
                status="UNSAT",
                method="Blind-XSL(BlockUNSAT)",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            ), {}
        block_sizes.append(len(vs))
        eqs_per_block.append(len(q_eqs))
        raw_quads.extend(q_eqs)

    all_v = sorted(
        {v for vs, _ in xors for v in vs}
        | {v for vs, _ in blocks for v in vs}
    )
    v2idx = {v: i for i, v in enumerate(all_v)}
    lin_eqs: List[Tuple[Tuple[int, ...], int]] = list(xors)
    derived_2clauses: Set[Clause] = set()
    derived_lin_total = 0

    def deg2_fixpoint_loop() -> Tuple[
        str, List[int], Dict[int, Tuple[int, List[int]]], List[Set[Tuple[int, ...]]], List[Dict[str, Any]]
    ]:
        nonlocal derived_lin_total
        trace: List[Dict[str, Any]] = []
        free_vars: List[int] = []
        expr: Dict[int, Tuple[int, List[int]]] = {}
        basis_polys: List[Set[Tuple[int, ...]]] = []

        for it in range(16):
            lst, free_vars, expr, _ = _lin_rref_and_expr(all_v, v2idx, lin_eqs)
            if lst == "UNSAT":
                trace.append({"iter": it, "event": "LINEAR_UNSAT"})
                return "UNSAT", free_vars, expr, [], trace
            if _eval_extra_clauses_under_expr(extra, fixed, expr) == "UNSAT":
                trace.append({"iter": it, "free": len(free_vars), "event": "EXTRA_CLAUSE_UNSAT"})
                return "UNSAT", free_vars, expr, [], trace
            if not free_vars:
                trace.append({"iter": it, "free": 0, "event": "FULL_SOLVED"})
                return "SOLVED", free_vars, expr, [], trace

            qpolys = _substitute_quads(raw_quads, expr)
            all_monos = sorted({m for p in qpolys for m in p}, key=lambda m: (len(m), m))
            m2col = {m: i for i, m in enumerate(all_monos)}
            has_const = bool(all_monos and all_monos[0] == ())
            piv: Dict[int, int] = {}
            for p in qpolys:
                r = 0
                for m in p:
                    r |= (1 << m2col[m])
                while r:
                    hi = r.bit_length() - 1
                    if hi in piv:
                        r ^= piv[hi]
                    else:
                        piv[hi] = r
                        break
            if has_const and 0 in piv and piv[0] == 1:
                trace.append({
                    "iter": it, "free": len(free_vars), "eqs": len(qpolys),
                    "monos": len(all_monos), "rank": len(piv), "event": "DEG2_UNSAT"
                })
                return "UNSAT", free_vars, expr, [], trace

            # Complete back-substitution on RREF pivots for clean factored 2-clause harvest
            for hi in sorted(piv.keys()):
                prow = piv[hi]
                for other_hi in list(piv.keys()):
                    if other_hi > hi and ((piv[other_hi] >> hi) & 1):
                        piv[other_hi] ^= prow

            new_lins: List[Tuple[Tuple[int, ...], int]] = []
            for hi, prow in piv.items():
                m_hi = all_monos[hi]
                if len(m_hi) == 1:
                    rhs = (prow & 1) if has_const else 0
                    vs_l: List[int] = []
                    tmp = prow
                    while tmp:
                        b = (tmp & -tmp).bit_length() - 1
                        tmp ^= (1 << b)
                        mm = all_monos[b]
                        if len(mm) == 1:
                            vs_l.append(free_vars[mm[0]])
                    new_lins.append((tuple(sorted(vs_l)), rhs))
                elif len(m_hi) == 2:
                    kind, nl, n2c = _extract_2var_quad_consequences(prow, all_monos, free_vars)
                    if kind == "UNSAT":
                        trace.append({"iter": it, "free": len(free_vars), "event": "QUAD2_UNSAT"})
                        return "UNSAT", free_vars, expr, [], trace
                    elif kind == "LIN":
                        new_lins.extend(nl)
                    elif kind == "2CL":
                        derived_2clauses.update(n2c)

            trace.append({
                "iter": it,
                "free": len(free_vars),
                "eqs": len(qpolys),
                "monos": len(all_monos),
                "rank": len(piv),
                "new_lin": len(new_lins),
            })

            if not new_lins:
                basis_polys = []
                for hi, prow in piv.items():
                    sp: Set[Tuple[int, ...]] = set()
                    tmp = prow
                    while tmp:
                        b = (tmp & -tmp).bit_length() - 1
                        tmp ^= (1 << b)
                        sp.add(all_monos[b])
                    basis_polys.append(sp)
                break
            derived_lin_total += len(new_lins)
            lin_eqs.extend(new_lins)

        return "OPEN", free_vars, expr, basis_polys, trace

    d2_status, free_vars, expr, basis_polys, d2_trace = deg2_fixpoint_loop()
    metrics: Dict[str, Any] = {
        "n_blocks": len(blocks),
        "block_sizes": sorted(set(block_sizes)),
        "eqs_per_block": sorted(set(eqs_per_block)),
        "init_xors": len(xors),
        "init_free": d2_trace[0]["free"] if d2_trace and "free" in d2_trace[0] else len(free_vars),
        "deg2_final_free": len(free_vars),
        "deg2_derived_lin": derived_lin_total,
        "deg2_derived_2cl": len(derived_2clauses),
        "deg2_iters": len(d2_trace),
        "deg2_trace": d2_trace,
        "xl_d3": None,
    }

    if d2_status == "UNSAT":
        return AttackResult(
            status="UNSAT",
            method="Blind-XSL(Deg-2)",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            metrics=metrics,
            notes=f"0-branch Deg-2 refutation ({d2_trace[-1].get('event')})",
        ), {}

    if d2_status == "SOLVED":
        model = _reconstruct_xsl_model(num_vars, orig_clauses, fixed, expr, free_vars, {})
        if model is not None:
            return AttackResult(
                status="SAT",
                method="Blind-XSL(Deg-2)",
                model=model,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                metrics=metrics,
                notes=f"0-branch Deg-2 exact solve ({len(d2_trace)} iters)",
            ), {}
        return AttackResult(
            status="UNSAT",
            method="Blind-XSL(Deg-2)",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            metrics=metrics,
            notes="0-branch unique linear solution falsifies CNF",
        ), {}

    # Optional Stage A3: Blind XL Degree-3 (Macaulay matrix)
    if enable_xl_d3 and len(free_vars) <= d3_max_free:
        t_d3 = time.perf_counter()
        xl3: List[Set[Tuple[int, ...]]] = list(basis_polys)
        for p in basis_polys:
            for v in range(len(free_vars)):
                np: Set[Tuple[int, ...]] = set()
                for m in p:
                    np ^= {tuple(sorted(set(m) | {v}))}
                if np:
                    xl3.append(np)
        monos3 = sorted({m for p in xl3 for m in p}, key=lambda m: (len(m), m))
        m2c3 = {m: i for i, m in enumerate(monos3)}
        has_c3 = bool(monos3 and monos3[0] == ())
        piv3: Dict[int, int] = {}
        d3_to = False
        for idx_p, p in enumerate(xl3):
            if idx_p % 400 == 0 and (time.perf_counter() - t_d3) > d3_timeout_sec:
                d3_to = True
                break
            r = 0
            for m in p:
                r |= (1 << m2c3[m])
            while r:
                hi = r.bit_length() - 1
                if hi in piv3:
                    r ^= piv3[hi]
                else:
                    piv3[hi] = r
                    break
        d3_unsat = (not d3_to) and has_c3 and (0 in piv3) and (piv3[0] == 1)
        new_lins_d3: List[Tuple[Tuple[int, ...], int]] = []
        if not d3_to and not d3_unsat:
            for hi, prow in piv3.items():
                if len(monos3[hi]) == 1:
                    rhs = (prow & 1) if has_c3 else 0
                    vs_l = []
                    tmp = prow
                    while tmp:
                        b = (tmp & -tmp).bit_length() - 1
                        tmp ^= (1 << b)
                        if len(monos3[b]) == 1:
                            vs_l.append(free_vars[monos3[b][0]])
                    new_lins_d3.append((tuple(sorted(vs_l)), rhs))
        dt_d3 = (time.perf_counter() - t_d3) * 1000.0
        metrics["xl_d3"] = {
            "free": len(free_vars),
            "eqs": len(xl3),
            "monos": len(monos3),
            "rank": len(piv3),
            "rank_def_vs_monos": len(monos3) - len(piv3),
            "redundant_eqs": len(xl3) - len(piv3),
            "new_lin": len(new_lins_d3),
            "unsat": d3_unsat,
            "timeout": d3_to,
            "ms": round(dt_d3, 1),
        }
        if d3_unsat:
            return AttackResult(
                status="UNSAT",
                method="Blind-XSL(XL-D3)",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                metrics=metrics,
                notes=f"0-branch XL D=3 refutation ({len(xl3)}x{len(monos3)}, rk={len(piv3)})",
            ), {}
        if new_lins_d3:
            lin_eqs.extend(new_lins_d3)
            derived_lin_total += len(new_lins_d3)
            d2_status2, free_vars2, expr2, basis_polys2, d2_trace2 = deg2_fixpoint_loop()
            metrics["deg2_final_free"] = len(free_vars2)
            metrics["deg2_derived_lin"] = derived_lin_total
            if d2_status2 == "UNSAT":
                return AttackResult(
                    status="UNSAT",
                    method="Blind-XSL(XL-D3)",
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    metrics=metrics,
                    notes=f"0-branch XL D=3 -> Deg-2 UNSAT",
                ), {}
            if d2_status2 == "SOLVED":
                model = _reconstruct_xsl_model(num_vars, orig_clauses, fixed, expr2, free_vars2, {})
                if model is not None:
                    return AttackResult(
                        status="SAT",
                        method="Blind-XSL(XL-D3)",
                        model=model,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        metrics=metrics,
                        notes=f"0-branch XL D=3 exact solve ({len(xl3)}x{len(monos3)}, rk={len(piv3)}, +{len(new_lins_d3)}lin)",
                    ), {}
                return AttackResult(
                    status="UNSAT",
                    method="Blind-XSL(XL-D3)",
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    metrics=metrics,
                ), {}
            free_vars, expr, basis_polys = free_vars2, expr2, basis_polys2

    state = {
        "fixed": fixed,
        "all_v": all_v,
        "v2idx": v2idx,
        "lin_eqs": lin_eqs,
        "free_vars": free_vars,
        "expr": expr,
        "basis_polys": basis_polys,
        "derived_2clauses": sorted(derived_2clauses),
        "metrics": metrics,
        "elapsed_pre_ms": (time.perf_counter() - t0) * 1000.0,
    }
    return AttackResult(
        status="OPEN",
        method="Blind-XSL(OPEN)",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        metrics=metrics,
        notes=f"Cid-Leurent barrier: free={len(free_vars)}, basis_q={len(basis_polys)}",
    ), state


def _online_deg2_check(
    free_vars: Sequence[int],
    basis_polys: Sequence[Tuple[Tuple[Tuple[int, ...], ...], Tuple[int, ...]]],
    assign_free: Dict[int, Tuple[int, int]],
    bit_to_lit: Sequence[int],
    max_inner_passes: int = 3,
) -> Tuple[str, List[Tuple[int, int, Tuple[int, ...]]], Tuple[int, ...]]:
    """
    100% sound provenance-tracked online Deg-2 quadratic propagator!
    `basis_polys`: pre-compiled list of (monomials_tuple, vars_tuple) per polynomial.
    `assign_free`: {fi: (bit_val, prov_mask)} for assigned free variables.
    Returns (status in {"OK", "CONFLICT"}, implied_units, conflict_true_lits).
    """
    known: Dict[int, Tuple[int, int]] = dict(assign_free)
    new_implied: List[Tuple[int, int, Tuple[int, ...]]] = []
    implied_set: Set[int] = set()

    def mask_to_lits(pmask: int) -> Tuple[int, ...]:
        out: List[int] = []
        t = pmask
        while t:
            b = (t & -t).bit_length() - 1
            t ^= (1 << b)
            out.append(bit_to_lit[b])
        return tuple(out)

    for _pass in range(max_inner_passes):
        spec_polys: List[Tuple[Set[Tuple[int, ...]], int]] = []
        used_monos: Set[Tuple[int, ...]] = set()
        pass_units: Dict[int, Tuple[int, int]] = {}

        for monos, pvars in basis_polys:
            prov = 0
            any_known = False
            for fi in pvars:
                if fi in known:
                    prov |= known[fi][1]
                    any_known = True
            if not any_known:
                # Unchanged polynomial (prov == 0)
                sp = set(monos)
                spec_polys.append((sp, 0))
                used_monos.update(sp)
                continue

            sp = set()
            for m in monos:
                lm = len(m)
                if lm == 0:
                    sp ^= {()}
                elif lm == 1:
                    fi = m[0]
                    if fi in known:
                        if known[fi][0] == 1:
                            sp ^= {()}
                    else:
                        sp ^= {m}
                else:
                    a, b = m[0], m[1]
                    ka = known.get(a)
                    kb = known.get(b)
                    if ka is not None and kb is not None:
                        if ka[0] == 1 and kb[0] == 1:
                            sp ^= {()}
                    elif ka is not None:
                        if ka[0] == 1:
                            sp ^= {(b,)}
                    elif kb is not None:
                        if kb[0] == 1:
                            sp ^= {(a,)}
                    else:
                        sp ^= {m}

            if not sp:
                continue
            if sp == {()}:
                return "CONFLICT", [], mask_to_lits(prov)
            # Check immediate unit polynomial: {(u,)} or {(), (u,)}
            if len(sp) <= 2 and all(len(mm) <= 1 for mm in sp):
                u_monos = [mm for mm in sp if len(mm) == 1]
                if len(u_monos) == 1:
                    u = u_monos[0][0]
                    val_u = 1 if () in sp else 0
                    if u in known:
                        if known[u][0] != val_u:
                            return "CONFLICT", [], mask_to_lits(prov | known[u][1])
                    elif u in pass_units:
                        if pass_units[u][0] != val_u:
                            return "CONFLICT", [], mask_to_lits(prov | pass_units[u][1])
                    else:
                        pass_units[u] = (val_u, prov)
                    continue
            spec_polys.append((sp, prov))
            used_monos.update(sp)

        if pass_units:
            for u, (vu, pm) in pass_units.items():
                known[u] = (vu, pm)
                if u not in implied_set:
                    implied_set.add(u)
                    new_implied.append((free_vars[u], vu, mask_to_lits(pm)))
            continue

        if not spec_polys:
            break

        # Graded RREF (deg-2 eliminated first, then deg-1) with provenance tracking!
        all_monos = sorted(used_monos, key=lambda m: (len(m), m))
        m2col = {m: i for i, m in enumerate(all_monos)}
        has_c = bool(all_monos and all_monos[0] == ())
        piv: Dict[int, Tuple[int, int]] = {}  # hi -> (row_bits, prov_mask)

        for sp, prov in spec_polys:
            r = 0
            for m in sp:
                r |= (1 << m2col[m])
            pr = prov
            while r:
                hi = r.bit_length() - 1
                if hi in piv:
                    prow, pprov = piv[hi]
                    r ^= prow
                    pr |= pprov
                else:
                    piv[hi] = (r, pr)
                    break
            if has_c and 0 in piv and piv[0][0] == 1:
                return "CONFLICT", [], mask_to_lits(piv[0][1])

        # Back-substitute ONLY deg-1 pivots (super fast!) to extract all implied units!
        lin_pivs = sorted(hi for hi in piv if len(all_monos[hi]) == 1)
        for hi in lin_pivs:
            prow, pprov = piv[hi]
            for other_hi in lin_pivs:
                if other_hi > hi and ((piv[other_hi][0] >> hi) & 1):
                    orow, oprov = piv[other_hi]
                    piv[other_hi] = (orow ^ prow, oprov | pprov)

        found_any = False
        for hi in lin_pivs:
            prow, pprov = piv[hi]
            # Check if pure unit: only bit hi (and optionally bit 0) set!
            mask_no_const = prow & (~1 if has_c else ~0)
            if mask_no_const == (1 << hi):
                u = all_monos[hi][0]
                vu = (prow & 1) if has_c else 0
                if u in known:
                    if known[u][0] != vu:
                        return "CONFLICT", [], mask_to_lits(pprov | known[u][1])
                else:
                    known[u] = (vu, pprov)
                    found_any = True
                    if u not in implied_set:
                        implied_set.add(u)
                        new_implied.append((free_vars[u], vu, mask_to_lits(pprov)))

        if not found_any:
            break

    return "OK", new_implied, ()


def solve_blind_xsl_hybrid(
    num_vars: int,
    orig_clauses: Sequence[Clause],
    enable_xl_d3: bool = False,
    enable_online_deg2: bool = True,
    timeout_sec: float = 12.0,
) -> AttackResult:
    """
    Full Attack A: Blind-XSL (Iterative Deg-2 + optional XL-D3) <-> 2WL-CDCL Hybrid.
    100% blind from raw CNF, 100% sound (provenance-tracked F_2-Gauss + Online Deg-2).
    """
    t0 = time.perf_counter()
    pre_res, state = run_blind_xsl_core(
        num_vars, orig_clauses, enable_xl_d3=enable_xl_d3, d3_max_free=34, d3_timeout_sec=3.0
    )
    if pre_res.status in ("SAT", "UNSAT"):
        return pre_res

    free_vars: List[int] = state["free_vars"]
    lin_eqs: List[Tuple[Tuple[int, ...], int]] = state["lin_eqs"]
    basis_polys: List[Set[Tuple[int, ...]]] = state["basis_polys"]
    derived_2clauses: List[Clause] = state["derived_2clauses"]
    metrics: Dict[str, Any] = dict(state["metrics"])

    # Export derived level-0 linear & 2-clauses into CDCL!
    extra_clauses: List[Clause] = list(derived_2clauses)
    for vs, rhs in lin_eqs:
        if len(vs) == 1:
            extra_clauses.append((vs[0] if rhs == 1 else -vs[0],))
        elif len(vs) == 2:
            a, b = vs
            if rhs == 0:  # a == b
                extra_clauses.append((-a, b))
                extra_clauses.append((a, -b))
            else:         # a != b
                extra_clauses.append((a, b))
                extra_clauses.append((-a, -b))

    all_clauses = B.canonicalize_clauses(list(orig_clauses) + extra_clauses)

    # Blind quadratic-degree activity initialization (hub/key variables float to top!)
    deg: Dict[int, int] = defaultdict(int)
    compiled_polys: List[Tuple[Tuple[Tuple[int, ...], ...], Tuple[int, ...]]] = []
    for p in basis_polys:
        pvars = sorted({fi for m in p for fi in m})
        for m in p:
            for fi in m:
                deg[fi] += 1
        compiled_polys.append((tuple(p), tuple(pvars)))

    max_deg = max(deg.values()) if deg else 1
    init_act: Dict[int, float] = {}
    for fi, v in enumerate(free_vars):
        # Gentle tie-breaking bias so hub basis vars lead early without starving VSIDS!
        init_act[v] = 2.0 + 4.0 * (deg.get(fi, 0) / max_deg)

    # Custom 2WL-CDCL with integrated F_2-Gauss (using ALL derived lin_eqs!) + Online Deg-2!
    rem_timeout = max(0.5, timeout_sec - (time.perf_counter() - t0))
    res = _cdcl_with_deg2_and_f2(
        num_vars=num_vars,
        clauses=all_clauses,
        orig_clauses=orig_clauses,
        root_xors=lin_eqs,
        free_vars=free_vars,
        compiled_polys=compiled_polys if enable_online_deg2 else [],
        init_activity=init_act,
        timeout_sec=rem_timeout,
    )
    res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
    res.method = "Blind-XSL↔CDCL" if enable_online_deg2 else "Blind-XSL(Export)+CDCL"
    res.metrics = metrics
    return res


def _cdcl_with_deg2_and_f2(
    num_vars: int,
    clauses: Sequence[Clause],
    orig_clauses: Sequence[Clause],
    root_xors: Sequence[Tuple[Tuple[int, ...], int]],
    free_vars: Sequence[int],
    compiled_polys: Sequence[Tuple[Tuple[Tuple[int, ...], ...], Tuple[int, ...]]],
    init_activity: Optional[Dict[int, float]] = None,
    max_conflicts: int = 250000,
    timeout_sec: float = 12.0,
) -> AttackResult:
    """2WL-CDCL with 1-UIP, VSIDS, Luby restarts, F_2-Gauss, and Online Deg-2 Propagator."""
    t0 = time.perf_counter()
    res = AttackResult(status="TIMEOUT")

    clause_db: List[List[int]] = []
    watches: Dict[int, List[int]] = defaultdict(list)
    unit_queue: List[int] = []
    for cl in clauses:
        if len(cl) == 0:
            res.status = "UNSAT"
            res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return res
        if len(cl) == 1:
            unit_queue.append(cl[0])
        else:
            ci = len(clause_db)
            c_list = list(cl)
            clause_db.append(c_list)
            watches[c_list[0]].append(ci)
            watches[c_list[1]].append(ci)

    val = [-1] * (num_vars + 1)
    level = [0] * (num_vars + 1)
    reason = [-1] * (num_vars + 1)
    saved_phase = [0] * (num_vars + 1)
    trail: List[int] = []
    trail_lim: List[int] = []
    qhead = 0

    activity = [1.0] * (num_vars + 1)
    for cl in clause_db:
        for l in cl:
            activity[abs(l)] += 0.25
    if init_activity:
        for v, sc in init_activity.items():
            if 1 <= v <= num_vars:
                activity[v] += sc
    var_inc = 1.0
    var_decay = 1.0 / 0.95

    # Compact XOR equations for F_2-Gauss (deduped; 3-tuples (vs, rhs, base_reasons))
    xor_list = [
        (vs, rhs, ())
        for vs, rhs in sorted({(tuple(sorted(vs)), rhs & 1) for vs, rhs in root_xors if vs})
    ]
    xor_vars = {v for vs, _, _ in xor_list for v in vs}

    def cur_level() -> int:
        return len(trail_lim)

    def lit_val(lit: int) -> int:
        v = val[abs(lit)]
        if v == -1:
            return -1
        return v if lit > 0 else (1 - v)

    def enqueue(lit: int, r_ci: int) -> bool:
        v = abs(lit)
        want = 1 if lit > 0 else 0
        if val[v] != -1:
            return val[v] == want
        val[v] = want
        saved_phase[v] = want
        level[v] = cur_level()
        reason[v] = r_ci
        trail.append(lit)
        return True

    def backtrack(bt_lv: int) -> None:
        nonlocal qhead
        while len(trail_lim) > bt_lv:
            lim = trail_lim.pop()
            while len(trail) > lim:
                lit = trail.pop()
                v = abs(lit)
                val[v] = -1
                reason[v] = -1
                level[v] = 0
        qhead = len(trail)

    def propagate_bcp() -> Optional[List[int]]:
        nonlocal qhead
        while qhead < len(trail):
            lit = trail[qhead]
            qhead += 1
            false_lit = -lit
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
                    return c
                enqueue(first, ci)
                res.propagations += 1
                i += 1
        return None

    def _add_theory_implied(
        implied: List[Tuple[int, int, Tuple[int, ...]]]
    ) -> Tuple[bool, Optional[List[int]]]:
        """Inject sound theory-implied units with exact reason clauses. Returns (added_any, conflict)."""
        added_any = False
        for v, r_val, reason_true_lits in implied:
            if val[v] != -1:
                if val[v] != r_val:
                    # Direct conflict!
                    c_confl = [-(v if val[v] == 1 else -v)] + [-l for l in reason_true_lits]
                    max_lv = max((level[abs(l)] for l in c_confl), default=0)
                    if max_lv == 0:
                        return False, []
                    if max_lv < cur_level():
                        backtrack(max_lv)
                    return False, c_confl
                continue
            lit_v = v if r_val == 1 else -v
            rc = [lit_v] + [-l for l in reason_true_lits]
            if len(rc) == 1:
                backtrack(0)
                if not enqueue(lit_v, -1):
                    return False, []
                res.propagations += 1
                return True, None
            best_i = 1
            best_lv = level[abs(rc[1])]
            for k in range(2, len(rc)):
                lv = level[abs(rc[k])]
                if lv > best_lv:
                    best_lv = lv
                    best_i = k
            rc[1], rc[best_i] = rc[best_i], rc[1]
            if best_lv == 0:
                backtrack(0)
                if not enqueue(lit_v, -1):
                    return False, []
                res.propagations += 1
                return True, None
            ci_new = len(clause_db)
            clause_db.append(rc)
            watches[rc[0]].append(ci_new)
            watches[rc[1]].append(ci_new)
            enqueue(lit_v, ci_new)
            res.propagations += 1
            added_any = True
        return added_any, None

    deg2_props = 0
    deg2_confls = 0
    deg2_calls = 0
    last_deg2_sig: Optional[Tuple[Tuple[int, int], ...]] = None

    def propagate_all() -> Optional[List[int]]:
        nonlocal deg2_props, deg2_confls, deg2_calls, last_deg2_sig
        while True:
            confl = propagate_bcp()
            if confl is not None:
                return confl

            # 1. F_2-Gauss propagator
            if xor_list:
                assign = {v: val[v] for v in xor_vars if val[v] != -1}
                if assign or cur_level() == 0:
                    st_x, imp_x, confl_lits_x = S.f2_gauss_check(xor_list, assign)
                    if st_x == "CONFLICT":
                        c_confl = [-l for l in confl_lits_x]
                        if not c_confl:
                            return []
                        max_lv = max(level[abs(l)] for l in c_confl)
                        if max_lv == 0:
                            return []
                        if max_lv < cur_level():
                            backtrack(max_lv)
                        return c_confl
                    if imp_x:
                        added, c_err = _add_theory_implied(imp_x)
                        if c_err is not None:
                            return c_err
                        if added:
                            continue

            # 2. Online Deg-2 Quadratic Propagator!
            if compiled_polys and cur_level() > 0:
                assigned_pairs = [
                    (fi, val[v]) for fi, v in enumerate(free_vars) if val[v] != -1
                ]
                if 1 <= len(assigned_pairs) < len(free_vars):
                    sig = tuple(assigned_pairs)
                    if sig != last_deg2_sig:
                        last_deg2_sig = sig
                        deg2_calls += 1
                        bit_to_lit: List[int] = []
                        assign_free: Dict[int, Tuple[int, int]] = {}
                        for b_idx, (fi, bv) in enumerate(assigned_pairs):
                            gv = free_vars[fi]
                            bit_to_lit.append(gv if bv == 1 else -gv)
                            assign_free[fi] = (bv, 1 << b_idx)
                        st_q, imp_q, confl_lits_q = _online_deg2_check(
                            free_vars, compiled_polys, assign_free, bit_to_lit, max_inner_passes=3
                        )
                        if st_q == "CONFLICT":
                            deg2_confls += 1
                            c_confl = [-l for l in confl_lits_q]
                            if not c_confl:
                                return []
                            max_lv = max(level[abs(l)] for l in c_confl)
                            if max_lv == 0:
                                return []
                            if max_lv < cur_level():
                                backtrack(max_lv)
                            return c_confl
                        if imp_q:
                            deg2_props += len(imp_q)
                            added, c_err = _add_theory_implied(imp_q)
                            if c_err is not None:
                                return c_err
                            if added:
                                continue
            return None

    def analyze(confl_clause: List[int]) -> Tuple[List[int], int]:
        nonlocal var_inc
        dl = cur_level()
        learnt: List[int] = [0]
        seen = [False] * (num_vars + 1)
        counter = 0
        p = 0
        idx = len(trail) - 1
        c = confl_clause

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
            for k in range(1, num_vars + 1):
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

    restart_idx = 1
    restart_base = 100
    next_restart = restart_base * S.luby(restart_idx)

    while True:
        if res.conflicts >= max_conflicts or (time.perf_counter() - t0) > timeout_sec:
            res.status = "TIMEOUT"
            res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            res.notes = f"d2_calls={deg2_calls},d2_p={deg2_props},d2_c={deg2_confls}"
            return res

        confl = propagate_all()
        if confl is not None:
            res.conflicts += 1
            if cur_level() == 0 or len(confl) == 0:
                res.status = "UNSAT"
                res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                res.notes = f"d2_calls={deg2_calls},d2_p={deg2_props},d2_c={deg2_confls}"
                return res
            learnt, bt_lv = analyze(confl)
            backtrack(bt_lv)
            last_deg2_sig = None
            if len(learnt) == 1:
                if not enqueue(learnt[0], -1):
                    res.status = "UNSAT"
                    res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return res
            else:
                ci_new = len(clause_db)
                clause_db.append(learnt)
                watches[learnt[0]].append(ci_new)
                watches[learnt[1]].append(ci_new)
                enqueue(learnt[0], ci_new)

            if res.conflicts >= next_restart:
                backtrack(0)
                last_deg2_sig = None
                restart_idx += 1
                next_restart = res.conflicts + restart_base * S.luby(restart_idx)
        else:
            best_v = 0
            best_a = -1.0
            for v in range(1, num_vars + 1):
                if val[v] == -1 and activity[v] > best_a:
                    best_a = activity[v]
                    best_v = v
            if best_v == 0:
                model = {v: val[v] for v in range(1, num_vars + 1)}
                assert B.verify_cnf(orig_clauses, model), "CDCL+Deg2 SOUNDNESS BUG!"
                res.status = "SAT"
                res.model = model
                res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                res.notes = f"d2_calls={deg2_calls},d2_p={deg2_props},d2_c={deg2_confls}"
                return res
            res.decisions += 1
            trail_lim.append(len(trail))
            dec_lit = best_v if saved_phase[best_v] == 1 else -best_v
            enqueue(dec_lit, -1)


# ============================================================================
# ATTACK B: BLIND ARITHMETIC SUPER-GATE FOLDING + HENSEL LIFTING (WALLACE TREE)
# ============================================================================

@dataclass
class FoldedMultiplier:
    p_vars: List[int]           # LSB -> MSB
    q_vars: List[int]           # LSB -> MSB
    target: int                 # exact integer M
    units: Dict[int, int]
    full_adders: List[Tuple[int, int, int, int, int]]  # (a, b, c, s, cout)
    half_adders: List[Tuple[int, int, int, int]]       # (a, b, s, cout)
    pp_gates: List[Tuple[int, int, int]]               # (z, a, b)
    leftover_clauses: List[Clause]
    fold_ms: float
    topo_gates: List[Tuple[str, Tuple[int, ...]]]      # for forward reconstruction


def blind_fold_wallace_multiplier(
    num_vars: int, clauses: Sequence[Clause]
) -> Optional[FoldedMultiplier]:
    """
    100% blind reverse engineering & algebraic telescoping of a binary Wallace-tree
    multiplier CNF (Kaufmann–Biere / IPS arithmetic super-gate folding).
    Returns a verified `FoldedMultiplier` iff ALL internal adder/PP wires cancel
    symbolically with zero remainder into exact integer identity P * Q = M!
    """
    t0 = time.perf_counter()
    units: Dict[int, int] = {}
    used_clauses: Set[Clause] = set()
    for c in clauses:
        if len(c) == 1:
            l = c[0]
            v = abs(l)
            val = 1 if l > 0 else 0
            if v in units and units[v] != val:
                return None
            units[v] = val
            used_clauses.add(c)

    # 1. Detect AND2 gates: z = a & b  <=>  (-z, a), (-z, b), (z, -a, -b)
    bin_cls = {c for c in clauses if len(c) == 2}
    and2_gates: List[Tuple[int, int, int, Tuple[Clause, ...]]] = []
    and2_by_inputs: Dict[Tuple[int, int], Tuple[int, Tuple[Clause, ...]]] = {}
    for c in clauses:
        if len(c) == 3:
            pos = [l for l in c if l > 0]
            neg = [-l for l in c if l < 0]
            if len(pos) == 1 and len(neg) == 2:
                z = pos[0]
                a, b = sorted(neg)
                c1 = tuple(sorted((-z, a), key=lambda x: (abs(x), x)))
                c2 = tuple(sorted((-z, b), key=lambda x: (abs(x), x)))
                if c1 in bin_cls and c2 in bin_cls:
                    cls3 = (c, c1, c2)
                    and2_gates.append((z, a, b, cls3))
                    and2_by_inputs[(a, b)] = (z, cls3)

    if not and2_gates:
        return None

    # 2. Detect XOR2 gates (arity 3, 4 clauses with odd negation count -> z^a^b = 0)
    by3: Dict[Tuple[int, ...], List[Clause]] = defaultdict(list)
    for c in clauses:
        if len(c) == 3:
            vs = tuple(sorted(abs(l) for l in c))
            if len(set(vs)) == 3:
                by3[vs].append(c)
    xor2_by_vars: Dict[Tuple[int, ...], Tuple[Clause, ...]] = {}
    for vs, cs in by3.items():
        if len(cs) == 4:
            pars = {sum(1 for l in c if l < 0) % 2 for c in cs}
            if len(pars) == 1 and next(iter(pars)) == 1:
                xor2_by_vars[vs] = tuple(cs)

    # 3. Detect MAJ3 gates: z = MAJ(a, b, c) (6 ternary clauses)
    maj_pos: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    maj_neg: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for c in clauses:
        if len(c) == 3:
            pos = [l for l in c if l > 0]
            neg = [-l for l in c if l < 0]
            if len(pos) == 1 and len(neg) == 2:
                maj_pos[pos[0]].append(tuple(sorted(neg)))
            elif len(neg) == 1 and len(pos) == 2:
                maj_neg[neg[0]].append(tuple(sorted(pos)))

    maj3_gates: Dict[Tuple[int, int, int], Tuple[int, Tuple[Clause, ...]]] = {}
    for z, pairs_p in maj_pos.items():
        if len(pairs_p) < 3:
            continue
        common = set(pairs_p) & set(maj_neg.get(z, []))
        if len(common) < 3:
            continue
        adj_m: Dict[int, Set[int]] = defaultdict(set)
        for u, v in common:
            adj_m[u].add(v)
            adj_m[v].add(u)
        nodes = sorted(adj_m.keys())
        for i in range(len(nodes)):
            a = nodes[i]
            for j in range(i + 1, len(nodes)):
                b = nodes[j]
                if b not in adj_m[a]:
                    continue
                for k in range(j + 1, len(nodes)):
                    c = nodes[k]
                    if c in adj_m[a] and c in adj_m[b]:
                        cls6 = tuple(
                            tuple(sorted(cl, key=lambda x: (abs(x), x)))
                            for cl in [
                                (z, -a, -b), (z, -a, -c), (z, -b, -c),
                                (-z, a, b), (-z, a, c), (-z, b, c),
                            ]
                        )
                        maj3_gates[(a, b, c)] = (z, cls6)

    # 4. Detect XOR3 gates (arity 4, 8 clauses with odd negation count -> z^a^b^c = 0)
    by4: Dict[Tuple[int, ...], List[Clause]] = defaultdict(list)
    for c in clauses:
        if len(c) == 4:
            vs = tuple(sorted(abs(l) for l in c))
            if len(set(vs)) == 4:
                by4[vs].append(c)
    xor3_by_vars: Dict[Tuple[int, ...], Tuple[Clause, ...]] = {}
    for vs, cs in by4.items():
        if len(cs) == 8:
            pars = {sum(1 for l in c if l < 0) % 2 for c in cs}
            if len(pars) == 1 and next(iter(pars)) == 1:
                xor3_by_vars[vs] = tuple(cs)

    # 5. Pair Full-Adders (MAJ3 + XOR3 sharing exact 3 inputs)
    full_adders: List[Tuple[int, int, int, int, int]] = []
    # Index xor3 by 3-subsets for O(1) lookup!
    xor3_by_sub3: Dict[Tuple[int, int, int], List[Tuple[int, Tuple[Clause, ...]]]] = defaultdict(list)
    for vs4, cls8 in xor3_by_vars.items():
        for drop_i in range(4):
            sub3 = tuple(vs4[j] for j in range(4) if j != drop_i)
            xor3_by_sub3[sub3].append((vs4[drop_i], cls8))

    for inp3, (cout, cls6) in maj3_gates.items():
        for s_cand, cls8 in xor3_by_sub3.get(inp3, []):
            if s_cand != cout:
                full_adders.append((inp3[0], inp3[1], inp3[2], s_cand, cout))
                used_clauses.update(cls6)
                used_clauses.update(cls8)
                break

    # 6. Pair Half-Adders (AND2 + XOR2 sharing exact 2 inputs)
    half_adders: List[Tuple[int, int, int, int]] = []
    ha_and_outputs: Set[int] = set()
    xor2_by_sub2: Dict[Tuple[int, int], List[Tuple[int, Tuple[Clause, ...]]]] = defaultdict(list)
    for vs3, cls4 in xor2_by_vars.items():
        for drop_i in range(3):
            sub2 = tuple(vs3[j] for j in range(3) if j != drop_i)
            xor2_by_sub2[sub2].append((vs3[drop_i], cls4))

    for (a, b), (cout, cls3) in and2_by_inputs.items():
        for s_cand, cls4 in xor2_by_sub2.get((a, b), []):
            if s_cand != cout:
                half_adders.append((a, b, s_cand, cout))
                ha_and_outputs.add(cout)
                used_clauses.update(cls3)
                used_clauses.update(cls4)
                break

    if not full_adders and not half_adders:
        return None

    # Remaining AND2 gates are partial products!
    pp_gates: List[Tuple[int, int, int]] = []
    for z, a, b, cls3 in and2_gates:
        if z not in ha_and_outputs:
            pp_gates.append((z, a, b))
            used_clauses.update(cls3)

    if not pp_gates:
        return None

    # 7. Propagate relative bit-shift weights across the adder DAG
    adj_w: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for a, b, c, s, cout in full_adders:
        for u in (a, b, c):
            adj_w[s].append((u, 0))
            adj_w[u].append((s, 0))
        adj_w[s].append((cout, 1))
        adj_w[cout].append((s, -1))
    for a, b, s, cout in half_adders:
        for u in (a, b):
            adj_w[s].append((u, 0))
            adj_w[u].append((s, 0))
        adj_w[s].append((cout, 1))
        adj_w[cout].append((s, -1))

    shift: Dict[int, int] = {}
    start_w = next(iter(adj_w.keys()))
    shift[start_w] = 0
    q_bfs = deque([start_w])
    while q_bfs:
        u = q_bfs.popleft()
        for v, d in adj_w[u]:
            if v not in shift:
                shift[v] = shift[u] + d
                q_bfs.append(v)
            elif shift[v] != shift[u] + d:
                return None

    # 8. Bipartite decomposition of partial products into two factor bit-vectors
    pp_adj: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for z, a, b in pp_gates:
        pp_adj[a].append((b, z))
        pp_adj[b].append((a, z))
    color: Dict[int, int] = {}
    root_x = pp_gates[0][1]
    color[root_x] = 0
    q_bfs = deque([root_x])
    while q_bfs:
        u = q_bfs.popleft()
        for v, _ in pp_adj[u]:
            if v not in color:
                color[v] = 1 - color[u]
                q_bfs.append(v)
            elif color[v] != 1 - color[u]:
                return None

    if len(color) != len(pp_adj):
        return None
    side0 = [v for v, c in color.items() if c == 0]
    side1 = [v for v, c in color.items() if c == 1]

    # Solve shift_p[u] + shift_q[v] = shift[z] across partial products in adder graph
    s_var: Dict[int, int] = {side0[0]: 0}
    q_bfs = deque([side0[0]])
    while q_bfs:
        u = q_bfs.popleft()
        for v, z in pp_adj[u]:
            if z in shift and v not in s_var:
                s_var[v] = shift[z] - s_var[u]
                q_bfs.append(v)
    if len(s_var) != len(color):
        return None

    min0 = min(s_var[u] for u in side0)
    min1 = min(s_var[v] for v in side1)
    p_shift = {u: s_var[u] - min0 for u in side0}
    q_shift = {v: s_var[v] - min1 for v in side1}
    if len(p_shift) > len(q_shift):
        p_shift, q_shift = q_shift, p_shift

    w_p, w_q = len(p_shift), len(q_shift)
    if set(p_shift.values()) != set(range(w_p)) or set(q_shift.values()) != set(range(w_q)):
        return None

    # Verify complete rectangular partial-product grid {0..w_p-1} x {0..w_q-1}
    offset: Optional[int] = None
    seen_pairs: Set[Tuple[int, int]] = set()
    for z, a, b in pp_gates:
        if a in p_shift and b in q_shift:
            i, j = p_shift[a], q_shift[b]
        elif b in p_shift and a in q_shift:
            i, j = p_shift[b], q_shift[a]
        else:
            return None
        if (i, j) in seen_pairs:
            return None
        seen_pairs.add((i, j))
        if z in shift:
            off = (i + j) - shift[z]
            if offset is None:
                offset = off
            elif offset != off:
                return None

    if len(seen_pairs) != w_p * w_q or offset is None:
        return None

    for w in list(shift.keys()):
        shift[w] += offset
    for z, a, b in pp_gates:
        i = p_shift[a] if a in p_shift else p_shift[b]
        j = q_shift[b] if b in q_shift else q_shift[a]
        shift[z] = i + j

    # 9. STRICT SYMBOLIC TELESCOPING VERIFICATION!
    # Sum over all adders: 2^shift[s] * (s + 2*cout - inputs) + sum_{PP} 2^shift[z] * z
    # MUST cancel EVERY internal wire and leave ONLY clamped unit wires summing to M!
    wire_coeff: Dict[int, int] = defaultdict(int)
    for a, b, c, s, cout in full_adders:
        w = 1 << shift[s]
        wire_coeff[s] += w
        wire_coeff[cout] += 2 * w
        wire_coeff[a] -= w
        wire_coeff[b] -= w
        wire_coeff[c] -= w
    for a, b, s, cout in half_adders:
        w = 1 << shift[s]
        wire_coeff[s] += w
        wire_coeff[cout] += 2 * w
        wire_coeff[a] -= w
        wire_coeff[b] -= w
    for z, a, b in pp_gates:
        wire_coeff[z] += (1 << shift[z])

    target_val = 0
    for w, coef in wire_coeff.items():
        if coef == 0:
            continue
        if w not in units:
            return None  # Uncancelled internal wire -> NOT a closed multiplier identity!
        target_val += coef * units[w]

    p_vars = [v for v, _ in sorted(p_shift.items(), key=lambda x: x[1])]
    q_vars = [v for v, _ in sorted(q_shift.items(), key=lambda x: x[1])]
    leftover = [c for c in clauses if c not in used_clauses]

    # Build topological order of gates for O(N) exact model reconstruction!
    known_w = set(p_vars) | set(q_vars)
    topo_gates: List[Tuple[str, Tuple[int, ...]]] = []
    for z, a, b in pp_gates:
        topo_gates.append(("PP", (z, a, b)))
        known_w.add(z)
    rem_fa = list(full_adders)
    rem_ha = list(half_adders)
    while rem_fa or rem_ha:
        progressed = False
        nxt_fa = []
        for g in rem_fa:
            a, b, c, s, cout = g
            if a in known_w and b in known_w and c in known_w:
                topo_gates.append(("FA", g))
                known_w.add(s)
                known_w.add(cout)
                progressed = True
            else:
                nxt_fa.append(g)
        rem_fa = nxt_fa
        nxt_ha = []
        for g in rem_ha:
            a, b, s, cout = g
            if a in known_w and b in known_w:
                topo_gates.append(("HA", g))
                known_w.add(s)
                known_w.add(cout)
                progressed = True
            else:
                nxt_ha.append(g)
        rem_ha = nxt_ha
        if not progressed:
            return None

    return FoldedMultiplier(
        p_vars=p_vars,
        q_vars=q_vars,
        target=target_val,
        units=units,
        full_adders=full_adders,
        half_adders=half_adders,
        pp_gates=pp_gates,
        leftover_clauses=leftover,
        fold_ms=(time.perf_counter() - t0) * 1000.0,
        topo_gates=topo_gates,
    )


def _reconstruct_multiplier_model(
    num_vars: int, fm: FoldedMultiplier, p_val: int, q_val: int
) -> Dict[int, int]:
    """Forward-evaluate all PP, HA, FA gates in topological order to get full CNF model."""
    model = {v: 0 for v in range(1, num_vars + 1)}
    for i, pv in enumerate(fm.p_vars):
        model[pv] = (p_val >> i) & 1
    for j, qv in enumerate(fm.q_vars):
        model[qv] = (q_val >> j) & 1
    for kind, g in fm.topo_gates:
        if kind == "PP":
            z, a, b = g
            model[z] = model[a] & model[b]
        elif kind == "HA":
            a, b, s, cout = g
            tot = model[a] + model[b]
            model[s] = tot & 1
            model[cout] = tot >> 1
        elif kind == "FA":
            a, b, c, s, cout = g
            tot = model[a] + model[b] + model[c]
            model[s] = tot & 1
            model[cout] = tot >> 1
    return model


def solve_blind_adderfold_hensel(
    num_vars: int,
    orig_clauses: Sequence[Clause],
    timeout_sec: float = 12.0,
) -> AttackResult:
    """
    Attack B1: Blind Wallace-Tree Super-Gate Folding -> Exact Bit-by-Bit Hensel Lifting
    P * Q == M (mod 2^k) with integer range pruning and full CNF reconstruction/verification.
    """
    t0 = time.perf_counter()
    fm = blind_fold_wallace_multiplier(num_vars, orig_clauses)
    if fm is None:
        return AttackResult(
            status="OPEN", method="Blind-AdderFold(NoMatch)", elapsed_ms=(time.perf_counter() - t0) * 1000.0
        )

    w_p = len(fm.p_vars)
    w_q = len(fm.q_vars)
    M = fm.target
    pq_set = set(fm.p_vars) | set(fm.q_vars)
    # Pre-split leftover clauses into P/Q-only clauses (fast check) vs general clauses
    pq_leftover = [c for c in fm.leftover_clauses if all(abs(l) in pq_set for l in c)]
    p_bit_idx = {v: i for i, v in enumerate(fm.p_vars)}
    q_bit_idx = {v: j for j, v in enumerate(fm.q_vars)}

    def check_pq_clauses(pv: int, qv: int) -> bool:
        for cl in pq_leftover:
            sat = False
            for l in cl:
                v = abs(l)
                b = ((pv >> p_bit_idx[v]) & 1) if v in p_bit_idx else ((qv >> q_bit_idx[v]) & 1)
                if (l > 0 and b == 1) or (l < 0 and b == 0):
                    sat = True
                    break
            if not sat:
                return False
        return True

    decisions = 0
    conflicts = 0
    leaves = 0
    timed_out = False
    found_model: Optional[Dict[int, int]] = None

    # Iterative stack-based Bit-by-Bit Hensel Lifting (mod 2^k, k = 0 .. w_p)
    # State: (k, p_low, q_low)
    full_p_mask = (1 << w_p) - 1
    full_q_mask = (1 << w_q) - 1
    stack: List[Tuple[int, int, int]] = [(0, 0, 0)]

    while stack:
        if (leaves & 1023) == 0 and (time.perf_counter() - t0) > timeout_sec:
            timed_out = True
            break
        k, p_low, q_low = stack.pop()

        # Exact integer bound pruning
        p_max = p_low | (full_p_mask ^ ((1 << k) - 1))
        q_max = q_low | (full_q_mask ^ ((1 << k) - 1))
        if p_low * q_low > M or p_max * q_max < M:
            conflicts += 1
            continue

        if k == w_p:
            leaves += 1
            P = p_low
            if P == 0:
                if M == 0:
                    for Q in range(1 << w_q):
                        if check_pq_clauses(0, Q):
                            cand = _reconstruct_multiplier_model(num_vars, fm, 0, Q)
                            if B.verify_cnf(orig_clauses, cand):
                                found_model = cand
                                break
                    if found_model is not None:
                        break
                conflicts += 1
                continue
            if M % P != 0:
                conflicts += 1
                continue
            Q = M // P
            if Q > full_q_mask or (Q & full_p_mask) != q_low:
                conflicts += 1
                continue
            if not check_pq_clauses(P, Q):
                conflicts += 1
                continue
            cand = _reconstruct_multiplier_model(num_vars, fm, P, Q)
            if B.verify_cnf(orig_clauses, cand):
                found_model = cand
                break
            conflicts += 1
            continue

        # Lift from mod 2^k to mod 2^{k+1}: try (a, b) in {0,1}^2
        mod_mask = (1 << (k + 1)) - 1
        target_lo = M & mod_mask
        bit_k = 1 << k
        children: List[Tuple[int, int]] = []
        # Deterministic bit-lifting order
        for a in (0, 1):
            np = p_low | (bit_k if a else 0)
            for b in (0, 1):
                nq = q_low | (bit_k if b else 0)
                if ((np * nq) & mod_mask) == target_lo:
                    children.append((np, nq))
        if not children:
            conflicts += 1
            continue
        if len(children) >= 2:
            decisions += 1
        # Push reversed so (a=0) explored first
        for np, nq in reversed(children):
            stack.append((k + 1, np, nq))

    dt = (time.perf_counter() - t0) * 1000.0
    metrics = {
        "target_M": M,
        "w_p": w_p,
        "w_q": w_q,
        "n_FA": len(fm.full_adders),
        "n_HA": len(fm.half_adders),
        "n_PP": len(fm.pp_gates),
        "folded_wires": num_vars - w_p - w_q,
        "fold_ms": round(fm.fold_ms, 2),
        "hensel_leaves": leaves,
        "max_hensel_leaves": 1 << (w_p - 1) if (M & 1) else (1 << w_p),
    }

    if timed_out:
        return AttackResult(
            status="TIMEOUT",
            method="Blind-AdderFold+Hensel",
            decisions=decisions,
            conflicts=conflicts,
            elapsed_ms=dt,
            metrics=metrics,
        )
    if found_model is not None:
        return AttackResult(
            status="SAT",
            method="Blind-AdderFold+Hensel",
            decisions=decisions,
            conflicts=conflicts,
            elapsed_ms=dt,
            model=found_model,
            metrics=metrics,
            notes=f"folded {len(fm.full_adders)}FA+{len(fm.half_adders)}HA+{len(fm.pp_gates)}PP -> P*Q={M} ({fm.fold_ms:.1f}ms), leaves={leaves}",
        )
    return AttackResult(
        status="UNSAT",
        method="Blind-AdderFold+Hensel",
        decisions=decisions,
        conflicts=conflicts,
        elapsed_ms=dt,
        metrics=metrics,
        notes=f"folded {len(fm.full_adders)}FA+{len(fm.half_adders)}HA+{len(fm.pp_gates)}PP -> P*Q={M} ({fm.fold_ms:.1f}ms), proved UNSAT in {leaves} leaves",
    )


def solve_adderfold_cdcl_hybrid(
    num_vars: int,
    orig_clauses: Sequence[Clause],
    timeout_sec: float = 12.0,
) -> AttackResult:
    """
    Attack B2: Blind-AdderFold <-> 2WL-CDCL Hybrid!
    Keeps the full raw CNF inside 2WL-CDCL, while using the blindly folded
    P * Q = M identity as an exact provenance-tracked Hensel theory propagator
    + LSB-first P/Q branching priority!
    """
    t0 = time.perf_counter()
    fm = blind_fold_wallace_multiplier(num_vars, orig_clauses)
    if fm is None:
        return AttackResult(
            status="OPEN", method="AdderFold↔CDCL(NoMatch)", elapsed_ms=(time.perf_counter() - t0) * 1000.0
        )

    w_p, w_q, M = len(fm.p_vars), len(fm.q_vars), fm.target
    full_p_mask = (1 << w_p) - 1
    full_q_mask = (1 << w_q) - 1

    # Prioritize LSB->MSB bits of P and Q so Hensel lifting cascades bit-by-bit!
    clause_db: List[List[int]] = []
    watches: Dict[int, List[int]] = defaultdict(list)
    unit_queue: List[int] = []
    for cl in orig_clauses:
        if len(cl) == 0:
            return AttackResult(status="UNSAT", method="AdderFold↔CDCL", elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        if len(cl) == 1:
            unit_queue.append(cl[0])
        else:
            ci = len(clause_db)
            c_list = list(cl)
            clause_db.append(c_list)
            watches[c_list[0]].append(ci)
            watches[c_list[1]].append(ci)

    val = [-1] * (num_vars + 1)
    level = [0] * (num_vars + 1)
    reason = [-1] * (num_vars + 1)
    saved_phase = [0] * (num_vars + 1)
    trail: List[int] = []
    trail_lim: List[int] = []
    qhead = 0

    activity = [1.0] * (num_vars + 1)
    # Give P bits strong LSB-first priority (MSB of P gets lower score than LSB of P)
    for i, pv in enumerate(fm.p_vars):
        activity[pv] = 1000.0 - 20.0 * i
    for j, qv in enumerate(fm.q_vars):
        activity[qv] = 500.0 - 10.0 * j

    var_inc = 1.0
    var_decay = 1.0 / 0.95
    res = AttackResult(status="TIMEOUT", method="AdderFold↔CDCL")

    def cur_level() -> int:
        return len(trail_lim)

    def lit_val(lit: int) -> int:
        v = val[abs(lit)]
        if v == -1:
            return -1
        return v if lit > 0 else (1 - v)

    def enqueue(lit: int, r_ci: int) -> bool:
        v = abs(lit)
        want = 1 if lit > 0 else 0
        if val[v] != -1:
            return val[v] == want
        val[v] = want
        saved_phase[v] = want
        level[v] = cur_level()
        reason[v] = r_ci
        trail.append(lit)
        return True

    def backtrack(bt_lv: int) -> None:
        nonlocal qhead
        while len(trail_lim) > bt_lv:
            lim = trail_lim.pop()
            while len(trail) > lim:
                lit = trail.pop()
                v = abs(lit)
                val[v] = -1
                reason[v] = -1
                level[v] = 0
        qhead = len(trail)

    def propagate_bcp() -> Optional[List[int]]:
        nonlocal qhead
        while qhead < len(trail):
            lit = trail[qhead]
            qhead += 1
            false_lit = -lit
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
                    return c
                enqueue(first, ci)
                res.propagations += 1
                i += 1
        return None

    hensel_props = 0
    hensel_confls = 0

    def hensel_theory_propagate() -> Optional[List[int]]:
        """
        Exact sound Hensel modular + divisibility propagator for P * Q = M:
        1. Find maximal contiguous prefix k where p_0..p_{k-1} and q_0..q_{k-1} are assigned.
        2. Check p_low * q_low == M (mod 2^k) -> conflict if violated.
        3. At bit k: if p_k is assigned (or q_k is assigned), check valid values of the partner bit
           modulo 2^{k+1} -> propagate or conflict!
        4. If ALL w_p bits of P are assigned: check P | M and Q = M // P < 2^{w_q} ->
           conflict immediately if P does not divide M, else propagate ALL bits of Q!
        """
        nonlocal hensel_props, hensel_confls

        def _make_confl(true_lits: List[int]) -> List[int]:
            nonlocal hensel_confls
            hensel_confls += 1
            c_confl = [-l for l in true_lits]
            if not c_confl:
                return []
            max_lv = max(level[abs(l)] for l in c_confl)
            if max_lv == 0:
                return []
            if max_lv < cur_level():
                backtrack(max_lv)
            return c_confl

        def _emit_unit(v: int, want: int, true_lits: List[int]) -> Optional[List[int]]:
            nonlocal hensel_props
            lit_v = v if want == 1 else -v
            if val[v] != -1:
                if val[v] != want:
                    return _make_confl(true_lits + [v if val[v] == 1 else -v])
                return None
            rc = [lit_v] + [-l for l in true_lits]
            if len(rc) == 1:
                backtrack(0)
                if not enqueue(lit_v, -1):
                    return []
                hensel_props += 1
                res.propagations += 1
                return None
            best_i = 1
            best_lv = level[abs(rc[1])]
            for idx_k in range(2, len(rc)):
                lv = level[abs(rc[idx_k])]
                if lv > best_lv:
                    best_lv = lv
                    best_i = idx_k
            rc[1], rc[best_i] = rc[best_i], rc[1]
            if best_lv == 0:
                backtrack(0)
                if not enqueue(lit_v, -1):
                    return []
                hensel_props += 1
                res.propagations += 1
                return None
            ci_new = len(clause_db)
            clause_db.append(rc)
            watches[rc[0]].append(ci_new)
            watches[rc[1]].append(ci_new)
            enqueue(lit_v, ci_new)
            hensel_props += 1
            res.propagations += 1
            return None

        # Check full-P divisibility first!
        if all(val[pv] != -1 for pv in fm.p_vars):
            P = sum((val[pv] << i) for i, pv in enumerate(fm.p_vars))
            p_lits = [pv if val[pv] == 1 else -pv for pv in fm.p_vars]
            if P == 0:
                if M != 0:
                    return _make_confl(p_lits)
            else:
                if (M % P) != 0 or (M // P) > full_q_mask:
                    return _make_confl(p_lits)
                Q = M // P
                for j, qv in enumerate(fm.q_vars):
                    want_q = (Q >> j) & 1
                    err = _emit_unit(qv, want_q, p_lits)
                    if err is not None:
                        return err

        # Contiguous LSB prefix Hensel check/propagation!
        p_low = 0
        q_low = 0
        prefix_lits: List[int] = []
        k = 0
        while k < w_p:
            pv = fm.p_vars[k]
            qv = fm.q_vars[k]
            vp = val[pv]
            vq = val[qv]
            if vp != -1 and vq != -1:
                p_low |= (vp << k)
                q_low |= (vq << k)
                prefix_lits.append(pv if vp == 1 else -pv)
                prefix_lits.append(qv if vq == 1 else -qv)
                mod_mask = (1 << (k + 1)) - 1
                if ((p_low * q_low) & mod_mask) != (M & mod_mask):
                    return _make_confl(prefix_lits)
                k += 1
            else:
                # Try to propagate partner bit at position k!
                mod_mask = (1 << (k + 1)) - 1
                t_lo = M & mod_mask
                bit_k = 1 << k
                if vp != -1 and vq == -1:
                    np = p_low | (bit_k if vp else 0)
                    lits_r = prefix_lits + [pv if vp == 1 else -pv]
                    ok0 = ((np * q_low) & mod_mask) == t_lo
                    ok1 = ((np * (q_low | bit_k)) & mod_mask) == t_lo
                    if not ok0 and not ok1:
                        return _make_confl(lits_r)
                    if ok0 != ok1:
                        err = _emit_unit(qv, 0 if ok0 else 1, lits_r)
                        if err is not None:
                            return err
                elif vq != -1 and vp == -1:
                    nq = q_low | (bit_k if vq else 0)
                    lits_r = prefix_lits + [qv if vq == 1 else -qv]
                    ok0 = ((p_low * nq) & mod_mask) == t_lo
                    ok1 = (((p_low | bit_k) * nq) & mod_mask) == t_lo
                    if not ok0 and not ok1:
                        return _make_confl(lits_r)
                    if ok0 != ok1:
                        err = _emit_unit(pv, 0 if ok0 else 1, lits_r)
                        if err is not None:
                            return err
                break
        return None

    def propagate_all() -> Optional[List[int]]:
        while True:
            confl = propagate_bcp()
            if confl is not None:
                return confl
            prev_len = len(trail)
            confl_h = hensel_theory_propagate()
            if confl_h is not None:
                return confl_h
            if len(trail) == prev_len:
                return None

    def analyze(confl_clause: List[int]) -> Tuple[List[int], int]:
        nonlocal var_inc
        dl = cur_level()
        learnt: List[int] = [0]
        seen = [False] * (num_vars + 1)
        counter = 0
        p = 0
        idx = len(trail) - 1
        c = confl_clause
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
            for idx_k in range(1, num_vars + 1):
                activity[idx_k] *= 1e-100
            var_inc *= 1e-100
        if len(learnt) == 1:
            return learnt, 0
        best_i = 1
        bt_lv = level[abs(learnt[1])]
        for idx_k in range(2, len(learnt)):
            lv = level[abs(learnt[idx_k])]
            if lv > bt_lv:
                bt_lv = lv
                best_i = idx_k
        learnt[1], learnt[best_i] = learnt[best_i], learnt[1]
        return learnt, bt_lv

    for u in unit_queue:
        if not enqueue(u, -1):
            res.status = "UNSAT"
            res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return res

    restart_idx = 1
    restart_base = 100
    next_restart = restart_base * S.luby(restart_idx)

    while True:
        if res.conflicts >= 250000 or (time.perf_counter() - t0) > timeout_sec:
            res.status = "TIMEOUT"
            res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            res.notes = f"h_p={hensel_props},h_c={hensel_confls}"
            return res

        confl = propagate_all()
        if confl is not None:
            res.conflicts += 1
            if cur_level() == 0 or len(confl) == 0:
                res.status = "UNSAT"
                res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                res.notes = f"h_p={hensel_props},h_c={hensel_confls}"
                return res
            learnt, bt_lv = analyze(confl)
            backtrack(bt_lv)
            if len(learnt) == 1:
                if not enqueue(learnt[0], -1):
                    res.status = "UNSAT"
                    res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return res
            else:
                ci_new = len(clause_db)
                clause_db.append(learnt)
                watches[learnt[0]].append(ci_new)
                watches[learnt[1]].append(ci_new)
                enqueue(learnt[0], ci_new)
            if res.conflicts >= next_restart:
                backtrack(0)
                restart_idx += 1
                next_restart = res.conflicts + restart_base * S.luby(restart_idx)
        else:
            best_v = 0
            best_a = -1.0
            for v in range(1, num_vars + 1):
                if val[v] == -1 and activity[v] > best_a:
                    best_a = activity[v]
                    best_v = v
            if best_v == 0:
                model = {v: val[v] for v in range(1, num_vars + 1)}
                assert B.verify_cnf(orig_clauses, model), "AdderFold-CDCL SOUNDNESS BUG!"
                res.status = "SAT"
                res.model = model
                res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                res.notes = f"h_p={hensel_props},h_c={hensel_confls}"
                return res
            res.decisions += 1
            trail_lim.append(len(trail))
            dec_lit = best_v if saved_phase[best_v] == 1 else -best_v
            enqueue(dec_lit, -1)


# ============================================================================
# FULL EXPERIMENT RUNNER
# ============================================================================

def fmt_cell(status: str, d: int, c: int, ms: float) -> str:
    if status == "TIMEOUT":
        return f"TO({d}d/{c}c)"
    if status == "OPEN":
        return f"OPEN({ms:.0f}ms)"
    return f"{d}d/{c}c ({ms:.1f}ms)"


def run_all_experiments(timeout_sec: float = 10.0) -> Dict[str, Any]:
    hybrid_v1 = S.HybridSolver(timeout_sec=timeout_sec, seed=42)

    # ========================================================================
    # SUITE A: MINI-SPN CRYPTANALYSIS (BLIND XSL)
    # ========================================================================
    spn_benchmarks = [
        B.generate_spn_key_recovery(8, 1, seed=2025, n_pairs=2),
        B.generate_spn_key_recovery(8, 2, seed=2026, n_pairs=2),   # Track 15 exact
        B.generate_spn_key_recovery(8, 3, seed=2027, n_pairs=2),   # Track 15 exact
        B.generate_spn_key_recovery(8, 4, seed=2030, n_pairs=2),
        B.generate_spn_key_recovery(12, 2, seed=2031, n_pairs=2),
        B.generate_spn_key_recovery(12, 3, seed=2028, n_pairs=2),  # Track 15 exact
        B.generate_spn_key_recovery(12, 4, seed=2029, n_pairs=2),  # Track 15 exact
        B.generate_spn_no_collision(8, 2, fixed_key=0xA5),         # Track 15 exact
        B.generate_spn_impossible_diff(8, 2),                      # Track 15 exact
    ]

    print("=" * 158)
    print("ATTACK A: BLIND XSL (IMPLICIT QUADRATIC S-BOX INVARIANTS) ON MINI-SPN (PRESENT 4-BIT S-BOX)")
    print("=" * 158)
    print(
        f"{'Benchmark':<19} {'n':>3} {'m':>4} {'Exp':<5} | "
        f"{'Pure CDCL':<22} | {'Hybrid v1 (T15)':<22} | "
        f"{'Blind-XSL (0-br)':<24} | {'Blind-XSL<->CDCL':<22} | {'Verify'}"
    )
    print("-" * 158)

    spn_records: List[Dict[str, Any]] = []
    for bm in spn_benchmarks:
        # 1. Pure 2WL-CDCL
        r_pure = S.solve_cdcl_2wl(
            bm.num_vars, bm.clauses, init_activity=None, use_f2_gauss=False,
            max_conflicts=250000, timeout_sec=timeout_sec,
        )
        strict_verify(bm, AttackResult(r_pure.status, "PureCDCL", r_pure.decisions, r_pure.conflicts, r_pure.propagations, r_pure.elapsed_ms, r_pure.model), "PureCDCL")

        # 2. Track 15 HybridSolver v1
        r_hyb = hybrid_v1.solve(bm.num_vars, bm.clauses)
        strict_verify(bm, AttackResult(r_hyb.status, "HybridV1", r_hyb.decisions, r_hyb.conflicts, r_hyb.propagations, r_hyb.elapsed_ms, r_hyb.model), "HybridV1")

        # 3. Pure 0-branching Blind XSL (Deg-2 + XL D=3 probe up to free<=45 for barrier measurement!)
        r_xsl_pure, _ = run_blind_xsl_core(
            bm.num_vars, bm.clauses, enable_xl_d3=True, d3_max_free=45, d3_timeout_sec=3.5
        )
        if r_xsl_pure.status in ("SAT", "UNSAT"):
            strict_verify(bm, r_xsl_pure, "Blind-XSL-Pure")

        # 4. Blind-XSL (Deg-2) <-> CDCL Hybrid (Online Deg-2 propagator!)
        r_xsl_hyb = solve_blind_xsl_hybrid(
            bm.num_vars, bm.clauses, enable_xl_d3=False, enable_online_deg2=True, timeout_sec=timeout_sec
        )
        ver_msg = strict_verify(bm, r_xsl_hyb, "Blind-XSL-CDCL")

        # Also check Blind-XSL(Export)+CDCL (no online Deg-2, just level-0 export + F2-Gauss) for ablation!
        r_xsl_exp = solve_blind_xsl_hybrid(
            bm.num_vars, bm.clauses, enable_xl_d3=False, enable_online_deg2=False, timeout_sec=timeout_sec
        )
        strict_verify(bm, r_xsl_exp, "Blind-XSL-Export")

        pure_s = fmt_cell(r_pure.status, r_pure.decisions, r_pure.conflicts, r_pure.elapsed_ms)
        hyb_s = fmt_cell(r_hyb.status, r_hyb.decisions, r_hyb.conflicts, r_hyb.elapsed_ms)
        if r_xsl_pure.status in ("SAT", "UNSAT"):
            tag = r_xsl_pure.method.split("(", 1)[1].rstrip(")") if "(" in r_xsl_pure.method else r_xsl_pure.method
            xsl_p_s = f"{tag} 0d/0c ({r_xsl_pure.elapsed_ms:.1f}ms)"
        else:
            d3 = r_xsl_pure.metrics.get("xl_d3")
            if d3:
                xsl_p_s = f"WALL D3(rk={d3['rank']}/{d3['monos']})"
            else:
                xsl_p_s = f"WALL D2(free={r_xsl_pure.metrics['deg2_final_free']})"
        xsl_h_s = fmt_cell(r_xsl_hyb.status, r_xsl_hyb.decisions, r_xsl_hyb.conflicts, r_xsl_hyb.elapsed_ms)

        short_v = ver_msg if len(ver_msg) <= 34 else (ver_msg[:31] + "...")
        print(
            f"{bm.name:<19} {bm.num_vars:>3} {len(bm.clauses):>4} {bm.expected:<5} | "
            f"{pure_s:<22} | {hyb_s:<22} | {xsl_p_s:<24} | {xsl_h_s:<22} | {short_v}"
        )

        spn_records.append({
            "name": bm.name,
            "num_vars": bm.num_vars,
            "num_clauses": len(bm.clauses),
            "expected": bm.expected,
            "pure_cdcl": {
                "status": r_pure.status, "decisions": r_pure.decisions,
                "conflicts": r_pure.conflicts, "elapsed_ms": round(r_pure.elapsed_ms, 2),
            },
            "hybrid_v1": {
                "status": r_hyb.status, "solved_by": r_hyb.solved_by,
                "decisions": r_hyb.decisions, "conflicts": r_hyb.conflicts,
                "elapsed_ms": round(r_hyb.elapsed_ms, 2),
            },
            "blind_xsl_pure": {
                "status": r_xsl_pure.status, "method": r_xsl_pure.method,
                "elapsed_ms": round(r_xsl_pure.elapsed_ms, 2),
                "metrics": r_xsl_pure.metrics, "notes": r_xsl_pure.notes,
            },
            "blind_xsl_export_cdcl": {
                "status": r_xsl_exp.status, "method": r_xsl_exp.method,
                "decisions": r_xsl_exp.decisions, "conflicts": r_xsl_exp.conflicts,
                "elapsed_ms": round(r_xsl_exp.elapsed_ms, 2),
            },
            "blind_xsl_hybrid": {
                "status": r_xsl_hyb.status, "method": r_xsl_hyb.method,
                "decisions": r_xsl_hyb.decisions, "conflicts": r_xsl_hyb.conflicts,
                "elapsed_ms": round(r_xsl_hyb.elapsed_ms, 2), "notes": r_xsl_hyb.notes,
            },
            "verify": ver_msg,
        })

    # ========================================================================
    # SUITE B: WALLACE BINARY MULTIPLIER (FACTORIZATION & PRIMALITY)
    # ========================================================================
    mult_targets = [
        # Track 15 composites
        143,      # 11 * 13 (8b)
        221,      # 13 * 17 (8b)
        899,      # 29 * 31 (10b)
        64507,    # 251 * 257 (16b)
        256027,   # 503 * 509 (18b)
        # New 20-bit & 24-bit semiprimes
        1038361,  # 1019 * 1019 (20b)
        1040399,  # 1019 * 1021 (20b)
        16777207, # 4093 * 4099 (24b)
        # Track 15 primes
        101,      # 7b prime
        257,      # 9b prime
        65521,    # 16b prime
        # New 20-bit & 24-bit primes
        1046527,  # 20b prime (note: 1021*1025=1046525; 1046527 is prime!)
        1048573,  # 20b prime
        16777213, # 24b prime
    ]
    mult_benchmarks = [B.generate_factorization(m) for m in mult_targets]

    print()
    print("=" * 164)
    print("ATTACK B: BLIND ARITHMETIC SUPER-GATE FOLDING (WALLACE TREE -> P*Q=M) + HENSEL LIFTING")
    print("=" * 164)
    print(
        f"{'Benchmark':<22} {'n':>4} {'m':>5} {'Exp':<5} | "
        f"{'Pure CDCL':<22} | {'Hybrid v1 (T15)':<22} | "
        f"{'AdderFold+Hensel':<24} | {'AdderFold<->CDCL':<22} | {'Verify'}"
    )
    print("-" * 164)

    mult_records: List[Dict[str, Any]] = []
    for bm in mult_benchmarks:
        # 1. Pure 2WL-CDCL
        r_pure = S.solve_cdcl_2wl(
            bm.num_vars, bm.clauses, init_activity=None, use_f2_gauss=False,
            max_conflicts=250000, timeout_sec=timeout_sec,
        )
        strict_verify(bm, AttackResult(r_pure.status, "PureCDCL", r_pure.decisions, r_pure.conflicts, r_pure.propagations, r_pure.elapsed_ms, r_pure.model), "PureCDCL")

        # 2. HybridSolver v1 (Track 15)
        r_hyb = hybrid_v1.solve(bm.num_vars, bm.clauses)
        strict_verify(bm, AttackResult(r_hyb.status, "HybridV1", r_hyb.decisions, r_hyb.conflicts, r_hyb.propagations, r_hyb.elapsed_ms, r_hyb.model), "HybridV1")

        # 3. Blind-AdderFold + Hensel
        r_af = solve_blind_adderfold_hensel(bm.num_vars, bm.clauses, timeout_sec=timeout_sec)
        ver_msg = strict_verify(bm, r_af, "Blind-AdderFold+Hensel")

        # 4. Blind-AdderFold <-> CDCL Hybrid
        r_af_cdcl = solve_adderfold_cdcl_hybrid(bm.num_vars, bm.clauses, timeout_sec=timeout_sec)
        strict_verify(bm, r_af_cdcl, "AdderFold-CDCL")

        pure_s = fmt_cell(r_pure.status, r_pure.decisions, r_pure.conflicts, r_pure.elapsed_ms)
        hyb_s = fmt_cell(r_hyb.status, r_hyb.decisions, r_hyb.conflicts, r_hyb.elapsed_ms)
        af_s = f"{r_af.metrics.get('hensel_leaves',0)}lv/{r_af.decisions}d ({r_af.elapsed_ms:.1f}ms)"
        af_c_s = fmt_cell(r_af_cdcl.status, r_af_cdcl.decisions, r_af_cdcl.conflicts, r_af_cdcl.elapsed_ms)

        short_v = ver_msg if len(ver_msg) <= 32 else (ver_msg[:29] + "...")
        print(
            f"{bm.name:<22} {bm.num_vars:>4} {len(bm.clauses):>5} {bm.expected:<5} | "
            f"{pure_s:<22} | {hyb_s:<22} | {af_s:<24} | {af_c_s:<22} | {short_v}"
        )

        mult_records.append({
            "name": bm.name,
            "num_vars": bm.num_vars,
            "num_clauses": len(bm.clauses),
            "expected": bm.expected,
            "pure_cdcl": {
                "status": r_pure.status, "decisions": r_pure.decisions,
                "conflicts": r_pure.conflicts, "elapsed_ms": round(r_pure.elapsed_ms, 2),
            },
            "hybrid_v1": {
                "status": r_hyb.status, "solved_by": r_hyb.solved_by,
                "decisions": r_hyb.decisions, "conflicts": r_hyb.conflicts,
                "elapsed_ms": round(r_hyb.elapsed_ms, 2),
            },
            "adderfold_hensel": {
                "status": r_af.status, "decisions": r_af.decisions,
                "conflicts": r_af.conflicts, "elapsed_ms": round(r_af.elapsed_ms, 2),
                "metrics": r_af.metrics, "notes": r_af.notes,
            },
            "adderfold_cdcl": {
                "status": r_af_cdcl.status, "decisions": r_af_cdcl.decisions,
                "conflicts": r_af_cdcl.conflicts, "elapsed_ms": round(r_af_cdcl.elapsed_ms, 2),
                "notes": r_af_cdcl.notes,
            },
            "verify": ver_msg,
        })

    # ========================================================================
    # SCALING PROBE: TRUE RSA / HENSEL 2^{n/2} BARRIER ON PRIMES (12b -> 32b)
    # ========================================================================
    print()
    print("=" * 110)
    print("RSA / HENSEL WALL PROBE: PROVING PRIMALITY FROM RAW WALLACE CNF (12b -> 32b)")
    print("=" * 110)
    print(f"{'Bits':>4} {'Prime M':>12} {'n_vars':>6} {'m_cls':>6} {'w_p':>3} | {'Fold ms':>8} | {'Hensel leaves':>13} {'2^(w_p-1)':>10} | {'Total ms':>9}")
    print("-" * 110)
    prime_scaling = [
        4093,        # 12b
        65521,       # 16b
        1048573,     # 20b
        16777213,    # 24b
        268435399,   # 28b
        4294967291,  # 32b (largest 32-bit prime!)
    ]
    scaling_records: List[Dict[str, Any]] = []
    for p_val in prime_scaling:
        bm_p = B.generate_factorization(p_val)
        r_p = solve_blind_adderfold_hensel(bm_p.num_vars, bm_p.clauses, timeout_sec=15.0)
        strict_verify(bm_p, r_p, f"ScalingPrime-{p_val}")
        mm = r_p.metrics
        print(
            f"{p_val.bit_length():>4} {p_val:>12} {bm_p.num_vars:>6} {len(bm_p.clauses):>6} {mm['w_p']:>3} | "
            f"{mm['fold_ms']:>7.1f}ms | {mm['hensel_leaves']:>13} {mm['max_hensel_leaves']:>10} | {r_p.elapsed_ms:>8.1f}ms"
        )
        scaling_records.append({
            "bits": p_val.bit_length(),
            "prime": p_val,
            "num_vars": bm_p.num_vars,
            "num_clauses": len(bm_p.clauses),
            "w_p": mm["w_p"],
            "n_FA": mm["n_FA"],
            "n_HA": mm["n_HA"],
            "n_PP": mm["n_PP"],
            "fold_ms": mm["fold_ms"],
            "hensel_leaves": mm["hensel_leaves"],
            "expected_2_wp_minus_1": mm["max_hensel_leaves"],
            "total_ms": round(r_p.elapsed_ms, 2),
        })

    out = {
        "attack_a_spn": spn_records,
        "attack_b_multiplier": mult_records,
        "rsa_hensel_scaling": scaling_records,
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(f"\nSaved full experimental results to {out_path}")
    return out


if __name__ == "__main__":
    run_all_experiments(timeout_sec=10.0)
