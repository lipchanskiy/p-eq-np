#!/usr/bin/env python3
"""
Track 42 (Hypothesis G18): Exact Ceiling, Mechanism, and Targeted Upgrades of
Veronese-2 + Hyperbolic Pair-Slack Cuts (`Veronese-2 + Hyp(e2)`) on Diamond-3SAT.

Pure Python 3 standard library only (no numpy/scipy/z3/cvxpy).
100% exact Fraction verification for every LP-UNSAT (Farkas) and SLAB-UNSAT
certificate, plus 0% FP verification & exact Boolean-model inequality audit on
every SAT control.

Four Research Pillars:
  PART 1 — Exact Ceiling Sweep n* of Complete Veronese-2 + Hyp(e2) (exact cutting-plane
           separation over ALL C(m,2) clause pairs s_a s_b >= 0, no pair cap!) across
           Diamond-3SAT(n = 10, 12, 14, 16, 18, 20, 22, 24, 26; plus optional --deep
           for n = 28, 30), with SAT twins & algebraic Boolean-model audit.
  PART 2 — Exact Algebraic & Geometric Mechanism of Hyp(e2):
           (2A) Pair-overlap geometry scaling (q-p >= 2, q-p == 1, disjoint) for n=8..30
           (2B) 10-way Component Ablation on Diamond(12) & Diamond(14)
           (2C) Exact Farkas Dual Mass X-Ray by constraint class.
  PART 3 — Targeted Upgrades (A) & (B) near/at the Ceiling:
           (3A) Veronese-2 + Hyp(e2) + PSD (SoS-2: M_1(u) >= 0 via pure-Python Jacobi
                eigensolver + exact integer square cuts (v_0 + v^T x)^2 >= 0)
           (3B) ClauseCubic (+4n clause triples, exact cubic clause eq bar(l1)bar(l2)bar(l3)=0)
                vs Sparse Hyp(e3) (cubic s_a s_b s_c >= 0 on negative-ghost clusters).
  PART 4 — Upgrade (C): Hyp(e2)-Guided Branch-and-Cut & Stabbing Planes vs Pure 2WL-CDCL
           and DPLL+UP across Diamond(18..34), with exact exponent beta regression.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Set, Tuple

WORKSPACE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(WORKSPACE, "02_logic_and_synthesis", "evo_beyond_resolution"))
import diamond_bench as db

Clause = Tuple[int, ...]
LinIneq = Tuple[Dict[int, int], int]


# ============================================================================
# CORE SOLVER: SPARSE-LU + ETA-FILE REVISED DUAL SIMPLEX + EXACT FRACTION VERIFIER
# ============================================================================

class FastSparseDualLP:
    """
    Warm-startable Revised-Simplex Dual LP for P = {u in [0,1]^N : a_i^T u <= b_i}:
      min b^T y  s.t.  A^T y = -c,  y >= 0.
    Uses:
      - Markowitz-lite sparse LU refactorization of basis B
      - Product Form of the Inverse (Eta-File) between refactorizations
      - Normalized cyclic block pricing + Harris two-pass ratio test
      - Incremental primal-cut (= dual-column) addition preserving dual feasibility
      - 100% independent EXACT Fraction verifier for Farkas rays and lower bounds
        against the UNPERTURBED exact integer constraints and objective.
    """

    def __init__(self, n_vars: int, ineqs: Sequence[LinIneq] = ()):
        self.n = n_vars
        self.cols: List[Tuple[List[Tuple[int, int]], int]] = []
        self.col_tags: List[str] = []
        self.col_inv_norms: List[float] = []
        self.col_sigs: Set[Tuple[Tuple[Tuple[int, int], ...], int]] = set()
        for i in range(n_vars):
            self.cols.append(([(i, 1)], 1))
            self.col_tags.append("box_hi")
            self.col_inv_norms.append(1.0)
        for i in range(n_vars):
            self.cols.append(([(i, -1)], 0))
            self.col_tags.append("box_lo")
            self.col_inv_norms.append(1.0)
        self.trivial_unsat = False
        for coeffs, rhs in ineqs:
            self.add_ineq(coeffs, rhs, "init")

    def add_ineq(self, coeffs: Dict[int, int], rhs: int, tag: str = "cut") -> bool:
        items = tuple((v - 1, c) for v, c in sorted(coeffs.items()) if c != 0)
        if not items:
            if rhs < 0:
                self.trivial_unsat = True
            return False
        sig = (items, rhs)
        if sig in self.col_sigs:
            return False
        self.col_sigs.add(sig)
        self.cols.append((list(items), rhs))
        self.col_tags.append(tag)
        self.col_inv_norms.append(1.0 / math.sqrt(sum(v * v for _, v in items)))
        return True

    def audit_on_point(self, point_01: Sequence[int]) -> Tuple[int, int]:
        """Exact integer check that EVERY constraint in self.cols holds on a lifted {0,1}^N point."""
        checked = 0
        violated = 0
        for items, rhs in self.cols:
            lhs = 0
            for r, v in items:
                lhs += v * point_01[r]
            checked += 1
            if lhs > rhs:
                violated += 1
        return checked, violated

    def _factorize_basis(self, basis: List[int]):
        n = self.n
        cols = self.cols
        rows: List[Dict[int, float]] = [{} for _ in range(n)]
        col_sets: List[Set[int]] = [set() for _ in range(n)]
        for j in range(n):
            for r, val in cols[basis[j]][0]:
                fv = float(val)
                rows[r][j] = fv
                col_sets[j].add(r)

        piv_rows: List[int] = [0] * n
        piv_cols: List[int] = [0] * n
        L_factors: List[Tuple[int, List[Tuple[int, float]]]] = []
        U_rows: List[Tuple[int, float, List[Tuple[int, float]]]] = []
        active_rows = set(range(n))
        active_cols = set(range(n))

        for step in range(n):
            pr = -1
            pc = -1
            for c in active_cols:
                if len(col_sets[c]) == 1:
                    r0 = next(iter(col_sets[c]))
                    if abs(rows[r0].get(c, 0.0)) > 1e-11:
                        pr, pc = r0, c
                        break
            if pr == -1:
                for r in active_rows:
                    if len(rows[r]) == 1:
                        c0, v0 = next(iter(rows[r].items()))
                        if abs(v0) > 1e-11:
                            pr, pc = r, c0
                            break
            if pr == -1:
                best_score = 10**9
                best_c = -1
                for c in active_cols:
                    cn = len(col_sets[c])
                    if cn == 0:
                        return None
                    if cn < best_score:
                        best_score = cn
                        best_c = c
                        if cn <= 2:
                            break
                pc = best_c
                max_v = 0.0
                for r in col_sets[pc]:
                    av = abs(rows[r][pc])
                    if av > max_v:
                        max_v = av
                if max_v < 1e-11:
                    return None
                thresh = 0.1 * max_v
                best_rn = 10**9
                for r in col_sets[pc]:
                    if abs(rows[r][pc]) >= thresh:
                        rn = len(rows[r])
                        if rn < best_rn:
                            best_rn = rn
                            pr = r

            piv_val = rows[pr][pc]
            if abs(piv_val) < 1e-11:
                return None

            piv_rows[step] = pr
            piv_cols[step] = pc
            active_rows.remove(pr)
            active_cols.remove(pc)

            row_pr = rows[pr]
            u_rest = [(c, v) for c, v in row_pr.items() if c != pc]
            U_rows.append((pc, piv_val, u_rest))
            for c in row_pr:
                col_sets[c].discard(pr)

            elim_rows = list(col_sets[pc])
            col_sets[pc].clear()
            l_ops: List[Tuple[int, float]] = []
            inv_p = 1.0 / piv_val
            for r in elim_rows:
                rr = rows[r]
                val_rc = rr.pop(pc)
                mult = val_rc * inv_p
                if abs(mult) <= 1e-15:
                    continue
                l_ops.append((r, mult))
                for c, uv in u_rest:
                    nv = rr.get(c, 0.0) - mult * uv
                    if abs(nv) <= 1e-15:
                        if c in rr:
                            del rr[c]
                            col_sets[c].discard(r)
                    else:
                        if c not in rr:
                            col_sets[c].add(r)
                        rr[c] = nv
            L_factors.append((pr, l_ops))

        return (piv_rows, piv_cols, L_factors, U_rows)

    def _ftran(self, lu, etas, a_items: Sequence[Tuple[int, float]]) -> List[float]:
        n = self.n
        piv_rows, _, L_factors, U_rows = lu
        w = [0.0] * n
        for r, v in a_items:
            w[r] = float(v)
        for pr, l_ops in L_factors:
            wp = w[pr]
            if wp != 0.0 and l_ops:
                for r, mult in l_ops:
                    w[r] -= mult * wp
        x = [0.0] * n
        for step in range(n - 1, -1, -1):
            pr = piv_rows[step]
            pc, piv_val, u_rest = U_rows[step]
            s = w[pr]
            for c, uv in u_rest:
                xc = x[c]
                if xc != 0.0:
                    s -= uv * xc
            x[pc] = s / piv_val if abs(s) > 1e-15 else 0.0
        for leave, inv_piv, d_nz in etas:
            xl = x[leave]
            if xl != 0.0:
                sc = xl * inv_piv
                x[leave] = sc
                for i, di in d_nz:
                    x[i] -= di * sc
        return x

    def _btran_vec(self, lu, etas, rhs_b: List[float]) -> List[float]:
        n = self.n
        piv_rows, _, L_factors, U_rows = lu
        r = list(rhs_b)
        for leave, inv_piv, d_nz in reversed(etas):
            s = r[leave]
            for i, di in d_nz:
                ri = r[i]
                if ri != 0.0:
                    s -= ri * di
            r[leave] = s * inv_piv if abs(s) > 1e-15 else 0.0
        w = [0.0] * n
        for step in range(n):
            pr = piv_rows[step]
            pc, piv_val, u_rest = U_rows[step]
            rp = r[pc]
            if abs(rp) > 1e-15:
                z = rp / piv_val
                w[pr] = z
                for c, uv in u_rest:
                    r[c] -= z * uv
        for pr, l_ops in reversed(L_factors):
            if l_ops:
                s = w[pr]
                for rr, mult in l_ops:
                    wr = w[rr]
                    if wr != 0.0:
                        s -= mult * wr
                w[pr] = s
        return w

    def _compute_u(self, basis: List[int], lu, etas) -> List[float]:
        cB = [float(self.cols[cid][1]) for cid in basis]
        return self._btran_vec(lu, etas, cB)

    def _compute_yB(self, rhs: List[float], lu, etas) -> List[float]:
        a_items = [(i, rhs[i]) for i in range(self.n) if rhs[i] != 0.0]
        y = self._ftran(lu, etas, a_items)
        return [v if v > 0.0 else 0.0 for v in y]

    def init_state(self, c: Sequence[int], pert: float = 1e-6) -> dict:
        n = self.n
        rng = random.Random(12345)
        rhs = [-float(ci) + (pert * rng.uniform(0.5, 1.5) if ci == 0 else 0.0) for ci in c]
        basis = [0] * n
        yB = [0.0] * n
        for i in range(n):
            if rhs[i] > 0.0:
                basis[i] = i
                yB[i] = rhs[i]
            else:
                basis[i] = n + i
                yB[i] = -rhs[i]
        lu = self._factorize_basis(basis)
        etas: List[Tuple[int, float, List[Tuple[int, float]]]] = []
        u = self._compute_u(basis, lu, etas)
        return {
            "c": list(c),
            "rhs": rhs,
            "basis": basis,
            "yB": yB,
            "lu": lu,
            "etas": etas,
            "u": u,
            "price_ptr": 0,
            "iters": 0,
        }

    def solve_from_state(
        self, state: dict, max_iters: int = 15000, max_etas: int = 75
    ) -> Tuple[str, float, List[float], Dict[int, float]]:
        if self.trivial_unsat:
            return "UNSAT", 0.0, [], {}
        n = self.n
        cols = self.cols
        m_cols = len(cols)
        invn = self.col_inv_norms
        c = state["c"]
        rhs = state["rhs"]
        basis = state["basis"]
        yB = state["yB"]
        lu = state["lu"]
        etas = state["etas"]
        u = state["u"]
        price_ptr = state["price_ptr"]

        eps = 1e-8
        degen = 0
        bland = False
        block = min(m_cols, max(200, m_cols // 5))

        for it in range(1, max_iters + 1):
            enter = -1
            best_score = -eps
            if not bland:
                scanned = 0
                ptr = price_ptr % m_cols
                while scanned < m_cols:
                    end = min(m_cols, ptr + block)
                    for k in range(ptr, end):
                        items, bk = cols[k]
                        dot = 0.0
                        for r, v in items:
                            dot += v * u[r]
                        rc = bk - dot
                        if rc < -eps:
                            sc = rc * invn[k]
                            if sc < best_score:
                                best_score = sc
                                enter = k
                    scanned += end - ptr
                    ptr = end if end < m_cols else 0
                    if enter != -1:
                        price_ptr = ptr
                        break
            else:
                for k in range(m_cols):
                    items, bk = cols[k]
                    dot = 0.0
                    for r, v in items:
                        dot += v * u[r]
                    if bk - dot < -eps:
                        enter = k
                        break

            if enter == -1:
                lu_new = self._factorize_basis(basis)
                if lu_new is not None:
                    lu = lu_new
                    etas = []
                    u = self._compute_u(basis, lu, etas)
                    yB = self._compute_yB(rhs, lu, etas)
                    state["lu"] = lu
                    state["etas"] = etas
                    state["u"] = u
                    state["yB"] = yB
                    viol = -1
                    best_v = -1e-7
                    for k in range(m_cols):
                        items, bk = cols[k]
                        dot = 0.0
                        for r, v in items:
                            dot += v * u[r]
                        rc = bk - dot
                        if rc < best_v:
                            best_v = rc
                            viol = k
                    if viol != -1:
                        enter = viol
                if enter == -1:
                    state["price_ptr"] = price_ptr
                    state["iters"] += it
                    y_map = {basis[i]: yB[i] for i in range(n) if yB[i] > 1e-11}
                    return "OPT", sum(c[j] * u[j] for j in range(n)), u, y_map

            a_items = cols[enter][0]
            d = self._ftran(lu, etas, a_items)

            leave = -1
            min_ratio = float("inf")
            for i in range(n):
                di = d[i]
                if di > 1e-8:
                    ratio = (yB[i] + 1e-9) / di
                    if ratio < min_ratio:
                        min_ratio = ratio
            if min_ratio < float("inf"):
                best_d = 0.0
                for i in range(n):
                    di = d[i]
                    if di > 1e-8 and yB[i] / di <= min_ratio + 1e-12:
                        if di > best_d:
                            best_d = di
                            leave = i
                if leave != -1:
                    min_ratio = max(0.0, yB[leave] / d[leave])

            if leave == -1:
                lu_new = self._factorize_basis(basis)
                if lu_new is not None:
                    lu = lu_new
                    etas = []
                    state["lu"] = lu
                    state["etas"] = etas
                    d = self._ftran(lu, etas, a_items)
                    if all(di <= 1e-8 for di in d):
                        ray = {enter: 1.0}
                        for i in range(n):
                            if -d[i] > 1e-11:
                                ray[basis[i]] = ray.get(basis[i], 0.0) + (-d[i])
                        state["iters"] += it
                        return "UNSAT", 0.0, [], ray
                    else:
                        u = self._compute_u(basis, lu, etas)
                        yB = self._compute_yB(rhs, lu, etas)
                        state["u"] = u
                        state["yB"] = yB
                        continue
                ray = {enter: 1.0}
                for i in range(n):
                    if -d[i] > 1e-11:
                        ray[basis[i]] = ray.get(basis[i], 0.0) + (-d[i])
                state["iters"] += it
                return "UNSAT", 0.0, [], ray

            if min_ratio < 1e-11:
                degen += 1
                if degen > 250:
                    bland = True
            else:
                degen = 0
                bland = False

            piv = d[leave]
            inv_piv = 1.0 / piv
            e_l = [0.0] * n
            e_l[leave] = 1.0
            row_l = self._btran_vec(lu, etas, e_l)
            bk_enter = float(cols[enter][1])
            dot_e = 0.0
            for r, v in a_items:
                dot_e += v * u[r]
            scale_u = (bk_enter - dot_e) * inv_piv
            for j in range(n):
                rj = row_l[j]
                if rj != 0.0:
                    u[j] += scale_u * rj

            basis[leave] = enter
            yB[leave] = min_ratio
            d_nz: List[Tuple[int, float]] = []
            for i in range(n):
                if i != leave:
                    di = d[i]
                    if abs(di) > 1e-14:
                        d_nz.append((i, di))
                        v = yB[i] - min_ratio * di
                        yB[i] = v if v > 0.0 else 0.0
            etas.append((leave, inv_piv, d_nz))

            if len(etas) >= max_etas:
                lu_new = self._factorize_basis(basis)
                if lu_new is not None:
                    lu = lu_new
                    etas = []
                    u = self._compute_u(basis, lu, etas)
                    yB = self._compute_yB(rhs, lu, etas)
                    state["lu"] = lu
                    state["etas"] = etas
                    state["u"] = u
                    state["yB"] = yB

        state["lu"] = lu
        state["etas"] = etas
        state["u"] = u
        state["yB"] = yB
        state["price_ptr"] = price_ptr
        state["iters"] += max_iters
        return "ITER_LIMIT", 0.0, u, {}

    def verify_farkas_ray(
        self, ray_y: Dict[int, float]
    ) -> Optional[Tuple[Fraction, Dict[int, Fraction]]]:
        """Exact Fraction verification of Farkas infeasibility on UNPERTURBED {u in [0,1]^N : A u <= b}."""
        n = self.n
        for dlim in (100, 1000, 10000, 100000, 10000000):
            y_frac: Dict[int, Fraction] = {}
            r = [Fraction(0)] * n
            beta = Fraction(0)
            for cid, w in ray_y.items():
                if w <= 1e-11:
                    continue
                wf = Fraction(w).limit_denominator(dlim)
                if wf <= 0:
                    continue
                y_frac[cid] = wf
                items, b = self.cols[cid]
                beta += wf * b
                for row, coeff in items:
                    r[row] += wf * coeff
            slack = sum(rj for rj in r if rj < 0)
            margin = beta - slack
            if margin < 0:
                return margin, y_frac
        return None

    def verify_lower_bound(
        self,
        c: Sequence[int],
        y_map: Dict[int, float],
        target_strict_gt: Optional[int] = None,
    ) -> Fraction:
        """Exact Fraction verification of c^T u >= L_cert on UNPERTURBED LP."""
        best_L: Optional[Fraction] = None
        for dlim in (100, 1000, 10000, 100000, 10000000):
            r = [Fraction(ci) for ci in c]
            beta = Fraction(0)
            for cid, w in y_map.items():
                if w <= 1e-11:
                    continue
                wf = Fraction(w).limit_denominator(dlim)
                if wf <= 0:
                    continue
                items, b = self.cols[cid]
                beta += wf * b
                for row, coeff in items:
                    r[row] += wf * coeff
            slack = sum(rj for rj in r if rj < 0)
            L_cert = -beta + slack
            if target_strict_gt is not None and L_cert > target_strict_gt:
                return L_cert
            if best_L is None or L_cert > best_L:
                best_L = L_cert
        assert best_L is not None
        return best_L


# ============================================================================
# VERONESE-2 + COMPLETE HYP(e2) EXACT SEPARATION ORACLE
# ============================================================================

class Veronese2HypOracle:
    """
    Exact cutting-plane oracle for complete Veronese-2 + Hyp(e2):
      - Variables: x_1..x_n, y_{ij} = x_i x_j (N = n + C(n,2))
      - Core: linear clauses, 3 quadratic implications bar(l_a)bar(l_b) <= l_c,
        self-integrality s_c(s_c-1) >= 0, Padberg clause triangles,
        pre-seeded single- & double-resolvent pair slacks s_a s_b >= 0 (q - p >= 1)
      - Exact O(m*n + m^2) separation over ALL C(n,2) McCormick inequalities and
        ALL C(m,2) pair-slack cuts s_a s_b >= 0 (no pair truncation!).
    """

    def __init__(self, n_vars: int, clauses: Sequence[Clause]):
        self.n = n_vars
        self.clauses = list(clauses)
        self.m = len(clauses)
        self.pair_var: Dict[Tuple[int, int], int] = {}
        nxt = n_vars + 1
        for i in range(1, n_vars + 1):
            for j in range(i + 1, n_vars + 1):
                self.pair_var[(i, j)] = nxt
                nxt += 1
        self.N = nxt - 1

        self.s_forms: List[Tuple[int, List[Tuple[int, int]]]] = []
        self.y_forms: List[Tuple[int, List[Tuple[int, int]]]] = []
        self.cl_triples: List[Tuple[int, int, int]] = []
        seen_t: Set[Tuple[int, int, int]] = set()
        for cl in clauses:
            const = -1
            d: Dict[int, int] = defaultdict(int)
            for lit in cl:
                if lit > 0:
                    d[lit - 1] += 1
                else:
                    const += 1
                    d[-lit - 1] -= 1
            items = sorted((v, c) for v, c in d.items() if c != 0)
            self.s_forms.append((const, items))
            yc = (len(cl) - 1) - const
            self.y_forms.append((yc, [(v, -c) for v, c in items]))
            if len(cl) == 3:
                t = tuple(sorted(abs(l) for l in cl))
                if t not in seen_t:
                    seen_t.add(t)
                    self.cl_triples.append(t)

    def prod_ge0(
        self, c1: int, it1: List[Tuple[int, int]], c2: int, it2: List[Tuple[int, int]]
    ) -> LinIneq:
        const = c1 * c2
        out: Dict[int, int] = defaultdict(int)
        for v, a in it1:
            if c2 * a:
                out[v + 1] += c2 * a
        for v, b in it2:
            if c1 * b:
                out[v + 1] += c1 * b
        pv = self.pair_var
        for v1, a in it1:
            for v2, b in it2:
                if v1 == v2:
                    out[v1 + 1] += a * b
                else:
                    i, j = (v1 + 1, v2 + 1) if v1 < v2 else (v2 + 1, v1 + 1)
                    out[pv[(i, j)]] += a * b
        return ({k: -v for k, v in out.items() if v != 0}, const)

    def lift_boolean_model(self, model: Dict[int, bool]) -> List[int]:
        u = [0] * self.N
        for i in range(1, self.n + 1):
            u[i - 1] = 1 if model[i] else 0
        for (i, j), y in self.pair_var.items():
            u[y - 1] = 1 if (model[i] and model[j]) else 0
        return u

    def build_initial_lp(self, preseed_q1: bool = True) -> FastSparseDualLP:
        lp = FastSparseDualLP(self.N)
        pv = self.pair_var
        for idx, cl in enumerate(self.clauses):
            cs, its = self.s_forms[idx]
            lp.add_ineq({v + 1: -c for v, c in its}, cs, "lin_cl")
            c_in, r_in = self.prod_ge0(cs, its, cs - 1, its)
            lp.add_ineq(c_in, r_in, "self_s")
            if len(cl) == 3:
                for ic in range(3):
                    lc = cl[ic]
                    la, lb = [cl[k] for k in range(3) if k != ic]
                    ca, va, aa = (1, la, -1) if la > 0 else (0, -la, 1)
                    cb, vb, ab = (1, lb, -1) if lb > 0 else (0, -lb, 1)
                    cc, vc, ac = (0, lc, 1) if lc > 0 else (1, -lc, -1)
                    d: Dict[int, int] = defaultdict(int)
                    if ca * ab:
                        d[vb] += ca * ab
                    if cb * aa:
                        d[va] += cb * aa
                    key = (va, vb) if va < vb else (vb, va)
                    d[pv[key]] += aa * ab
                    d[vc] -= ac
                    lp.add_ineq(dict(d), cc - ca * cb, "quad_impl")
            elif len(cl) == 2:
                l1, l2 = cl
                c1, v1, a1 = (1, l1, -1) if l1 > 0 else (0, -l1, 1)
                c2, v2, a2 = (1, l2, -1) if l2 > 0 else (0, -l2, 1)
                dq: Dict[int, int] = defaultdict(int)
                if c1 * a2:
                    dq[v2] += c1 * a2
                if c2 * a1:
                    dq[v1] += c2 * a1
                key = (v1, v2) if v1 < v2 else (v2, v1)
                dq[pv[key]] += a1 * a2
                lp.add_ineq(dict(dq), -c1 * c2, "bin_eq")

        for i, j, k in self.cl_triples:
            yij, yik, yjk = pv[(i, j)], pv[(i, k)], pv[(j, k)]
            lp.add_ineq({i: 1, j: 1, k: 1, yij: -1, yik: -1, yjk: -1}, 1, "tri")
            lp.add_ineq({yij: 1, yik: 1, yjk: -1, i: -1}, 0, "tri")
            lp.add_ineq({yij: 1, yjk: 1, yik: -1, j: -1}, 0, "tri")
            lp.add_ineq({yik: 1, yjk: 1, yij: -1, k: -1}, 0, "tri")

        cl_lits = [set(cl) for cl in self.clauses]
        for a in range(self.m):
            for b in range(a + 1, self.m):
                p = len(cl_lits[a] & cl_lits[b])
                q = sum(1 for l in cl_lits[a] if -l in cl_lits[b])
                if q - p >= 2:
                    co, rh = self.prod_ge0(
                        self.s_forms[a][0], self.s_forms[a][1],
                        self.s_forms[b][0], self.s_forms[b][1],
                    )
                    lp.add_ineq(co, rh, "ss_q2")
                elif preseed_q1 and (q - p == 1 or (q >= 1 and (len(self.clauses[a]) == 2 or len(self.clauses[b]) == 2))):
                    co, rh = self.prod_ge0(
                        self.s_forms[a][0], self.s_forms[a][1],
                        self.s_forms[b][0], self.s_forms[b][1],
                    )
                    lp.add_ineq(co, rh, "ss_q1")
        return lp

    def separate(
        self, u: List[float], lp: FastSparseDualLP, max_add: int = 300, tol: float = 1e-5
    ) -> int:
        n = self.n
        pv = self.pair_var
        viols: List[Tuple[float, LinIneq, str]] = []

        for (i, j), y in pv.items():
            xi, xj, yv = u[i - 1], u[j - 1], u[y - 1]
            if yv - xi > tol:
                viols.append((yv - xi, ({y: 1, i: -1}, 0), "mcc"))
            if yv - xj > tol:
                viols.append((yv - xj, ({y: 1, j: -1}, 0), "mcc"))
            if xi + xj - yv - 1.0 > tol:
                viols.append((xi + xj - yv - 1.0, ({i: 1, j: 1, y: -1}, 1), "mcc"))

        M = [[0.0] * (n + 1) for _ in range(n + 1)]
        M[0][0] = 1.0
        for i in range(n):
            xi = u[i]
            M[0][i + 1] = xi
            M[i + 1][0] = xi
            M[i + 1][i + 1] = xi
        for (i, j), y in pv.items():
            yv = u[y - 1]
            M[i][j] = yv
            M[j][i] = yv

        m = self.m
        s_forms = self.s_forms
        Ws: List[List[float]] = []
        row0 = M[0]
        for a in range(m):
            ca, ita = s_forms[a]
            if len(ita) == 3:
                v0, a0 = ita[0]
                v1, a1 = ita[1]
                v2, a2 = ita[2]
                r0, r1, r2 = M[v0 + 1], M[v1 + 1], M[v2 + 1]
                Ws.append([ca * row0[k] + a0 * r0[k] + a1 * r1[k] + a2 * r2[k] for k in range(n + 1)])
            else:
                wa = [ca * row0[k] for k in range(n + 1)]
                for va, aa in ita:
                    ra = M[va + 1]
                    for k in range(n + 1):
                        wa[k] += aa * ra[k]
                Ws.append(wa)

        for a in range(m):
            wa = Ws[a]
            for b in range(a + 1, m):
                cb, itb = s_forms[b]
                val = cb * wa[0]
                for vb, ab in itb:
                    val += ab * wa[vb + 1]
                if val < -tol:
                    viols.append((-val, self.prod_ge0(s_forms[a][0], s_forms[a][1], cb, itb), "ss_sep"))

        if not viols:
            return 0
        viols.sort(key=lambda t: t[0], reverse=True)
        added = 0
        for _, (co, rh), tag in viols:
            if lp.add_ineq(co, rh, tag):
                added += 1
                if added >= max_add:
                    break
        return added


# ============================================================================
# PURE-PYTHON JACOBI EIGENSOLVER FOR UPGRADE (A): PSD / SoS-2 CUTS
# ============================================================================

def build_moment_matrix(n: int, pair_var: Dict[Tuple[int, int], int], u: List[float]) -> List[List[float]]:
    M = [[0.0] * (n + 1) for _ in range(n + 1)]
    M[0][0] = 1.0
    for i in range(n):
        xi = u[i]
        M[0][i + 1] = xi
        M[i + 1][0] = xi
        M[i + 1][i + 1] = xi
    for (i, j), y in pair_var.items():
        yv = u[y - 1]
        M[i][j] = yv
        M[j][i] = yv
    return M


def jacobi_eig_min(A_in: List[List[float]], max_sweeps: int = 30) -> Tuple[float, List[Tuple[float, List[float]]]]:
    d = len(A_in)
    A = [list(row) for row in A_in]
    V = [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]
    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(d):
            for q in range(p + 1, d):
                apq = A[p][q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
                if abs(apq) < 1e-11:
                    continue
                app = A[p][p]
                aqq = A[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 / (tau + math.sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + math.sqrt(1.0 + tau * tau)))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                A[p][p] = app - t * apq
                A[q][q] = aqq + t * apq
                A[p][q] = 0.0
                A[q][p] = 0.0
                for r in range(d):
                    if r != p and r != q:
                        arp, arq = A[r][p], A[r][q]
                        A[r][p] = A[p][r] = c * arp - s * arq
                        A[r][q] = A[q][r] = s * arp + c * arq
                for r in range(d):
                    vrp, vrq = V[r][p], V[r][q]
                    V[r][p] = c * vrp - s * vrq
                    V[r][q] = s * vrp + c * vrq
        if max_off < 1e-9:
            break
    pairs = sorted(((A[k][k], [V[r][k] for r in range(d)]) for k in range(d)), key=lambda t: t[0])
    negs = [(lam, vec) for lam, vec in pairs if lam < -1e-5]
    return pairs[0][0], negs


def square_vec_to_ineq(n: int, pair_var: Dict[Tuple[int, int], int], v_int: List[int]) -> LinIneq:
    """Exact integer linear inequality for (v_0 + sum v_i x_i)^2 >= 0 on {0,1}^n."""
    v0 = v_int[0]
    coeffs: Dict[int, int] = {}
    for i in range(1, n + 1):
        vi = v_int[i]
        ci = 2 * v0 * vi + vi * vi
        if ci != 0:
            coeffs[i] = -ci
    for i in range(1, n + 1):
        vi = v_int[i]
        if vi == 0:
            continue
        for j in range(i + 1, n + 1):
            vj = v_int[j]
            if vj != 0:
                coeffs[pair_var[(i, j)]] = -2 * vi * vj
    return coeffs, v0 * v0


# ============================================================================
# WORKER FUNCTIONS FOR PARALLEL EXECUTION (100% DETERMINISTIC)
# ============================================================================

def _worker_ceiling_dir(job: tuple) -> dict:
    """Solve min x_1 (sign=+1) or max x_1 (sign=-1) of Complete Veronese-2 + Hyp(e2)."""
    _, key, n, seed, exp, sign, model = job
    _, cl = db.generate_diamond_3sat(n, seed=seed)
    t0 = time.perf_counter()
    orc = Veronese2HypOracle(n, cl)
    lp = orc.build_initial_lp(preseed_q1=True)

    c = [0] * orc.N
    c[0] = sign
    st = lp.init_state(c, pert=1e-6)
    s = "OPT"
    v = 0.0
    u: List[float] = []
    y: Dict[int, float] = {}
    for _ in range(25):
        s, v, u, y = lp.solve_from_state(st, max_iters=16000)
        if s != "OPT":
            break
        if orc.separate(u, lp, max_add=350) == 0:
            break

    audit_info = None
    if exp == "SAT" and model is not None:
        u_bool = orc.lift_boolean_model(model)
        chk, vio = lp.audit_on_point(u_bool)
        assert vio == 0, f"SOUNDNESS AUDIT FAILED on SAT Diamond({n})(s={seed}): {vio}/{chk} violated!"
        audit_info = (chk, vio)

    dt = time.perf_counter() - t0
    if s == "UNSAT":
        cert = lp.verify_farkas_ray(y)
        assert cert is not None, f"Farkas verify failed on Diamond({n})(s={seed})"
        assert exp == "UNSAT", f"FALSE POSITIVE LP-UNSAT on SAT Diamond({n})(s={seed})!"
        return {
            "kind": "ceiling", "key": key, "n": n, "seed": seed, "exp": exp, "sign": sign,
            "status": "LP-UNSAT", "val_flt": 0.0, "val_ex": 0.0,
            "margin": float(cert[0]), "nnz": len(cert[1]),
            "N": orc.N, "cols": len(lp.cols), "iters": st["iters"], "dt": round(dt, 2),
            "audit": audit_info,
        }

    L_ex = lp.verify_lower_bound(c, y, target_strict_gt=None)
    val_ex = float(L_ex) if sign == 1 else float(-L_ex)
    val_flt = v if sign == 1 else -v
    return {
        "kind": "ceiling", "key": key, "n": n, "seed": seed, "exp": exp, "sign": sign,
        "status": s, "val_flt": round(val_flt, 6), "val_ex": round(val_ex, 6),
        "N": orc.N, "cols": len(lp.cols), "iters": st["iters"], "dt": round(dt, 2),
        "audit": audit_info,
    }


def _worker_psd(job: tuple) -> dict:
    """Upgrade (A): Veronese-2 + Hyp(e2) + PSD (SoS-2: M_1(u) >= 0) on min x_1."""
    _, label, n, seed, exp, model = job
    _, cl = db.generate_diamond_3sat(n, seed=seed)
    t0 = time.perf_counter()
    orc = Veronese2HypOracle(n, cl)
    lp = orc.build_initial_lp(preseed_q1=True)
    c = [0] * orc.N
    c[0] = 1
    st = lp.init_state(c, pert=1e-6)
    s, v, u, y = "OPT", 0.0, [], {}
    for _ in range(25):
        s, v, u, y = lp.solve_from_state(st, max_iters=15000)
        if s != "OPT":
            break
        if orc.separate(u, lp, max_add=300) == 0:
            break
    v_before = v
    L_before = float(lp.verify_lower_bound(c, y, target_strict_gt=None)) if s == "OPT" else 0.0
    M0 = build_moment_matrix(n, orc.pair_var, u)
    lmin0, negs0 = jacobi_eig_min(M0)

    psd_cuts = 0
    last_good = (s, v, u, y)
    for _ in range(18):
        M = build_moment_matrix(n, orc.pair_var, u)
        _, negs = jacobi_eig_min(M)
        added_p = 0
        for _, vec in negs[:5]:
            mx = max(abs(x) for x in vec)
            if mx < 1e-12:
                continue
            for scale in (20, 50, 100):
                vi = [int(round(x / mx * scale)) for x in vec]
                val = 0.0
                for a in range(n + 1):
                    if vi[a] == 0:
                        continue
                    row = M[a]
                    s_row = 0.0
                    for b in range(n + 1):
                        if vi[b] != 0:
                            s_row += row[b] * vi[b]
                    val += vi[a] * s_row
                if val < -1e-4:
                    co, rh = square_vec_to_ineq(n, orc.pair_var, vi)
                    if lp.add_ineq(co, rh, "psd"):
                        psd_cuts += 1
                        added_p += 1
                    break
        added_h = orc.separate(u, lp, max_add=200)
        if added_p == 0 and added_h == 0:
            break
        s, v, u, y = lp.solve_from_state(st, max_iters=15000)
        if s == "OPT":
            last_good = (s, v, u, y)
        elif s == "UNSAT":
            last_good = (s, v, u, y)
            break
        else:
            break

    if exp == "SAT" and model is not None:
        chk, vio = lp.audit_on_point(orc.lift_boolean_model(model))
        assert vio == 0, f"PSD SOUNDNESS FAIL on SAT {label}: {vio}/{chk}"

    s_f, v_f, u_f, y_f = last_good
    dt = time.perf_counter() - t0
    if s_f == "UNSAT":
        cert = lp.verify_farkas_ray(y_f)
        assert cert is not None and exp == "UNSAT"
        return {
            "kind": "psd", "label": label, "n": n, "seed": seed, "exp": exp,
            "before_flt": round(v_before, 4), "before_ex": round(L_before, 4),
            "lmin_before": round(lmin0, 4), "n_neg_before": len(negs0),
            "status_after": "LP-UNSAT", "after_flt": 0.0, "after_ex": 0.0,
            "delta": 1.0, "lmin_after": 0.0, "psd_cuts": psd_cuts, "dt": round(dt, 2),
        }
    L_after = float(lp.verify_lower_bound(c, y_f, target_strict_gt=None))
    lmin_end, _ = jacobi_eig_min(build_moment_matrix(n, orc.pair_var, u_f))
    return {
        "kind": "psd", "label": label, "n": n, "seed": seed, "exp": exp,
        "before_flt": round(v_before, 4), "before_ex": round(L_before, 4),
        "lmin_before": round(lmin0, 4), "n_neg_before": len(negs0),
        "status_after": "OPT", "after_flt": round(v_f, 4), "after_ex": round(L_after, 4),
        "delta": round(v_f - v_before, 4), "lmin_after": round(lmin_end, 4),
        "psd_cuts": psd_cuts, "dt": round(dt, 2),
    }


def _worker_cubic(job: tuple) -> dict:
    """Upgrade (B): ClauseCubic (+4n cubic vars) vs + Sparse Hyp(e3) (s_a s_b s_c >= 0)."""
    _, label, mode_tag, n, seed, exp, model, max_extra_triples, max_e3_cuts = job
    _, cl = db.generate_diamond_3sat(n, seed=seed)
    t0 = time.perf_counter()
    m = len(cl)
    cl_lits = [set(c) for c in cl]
    cl_vars = [set(abs(l) for l in c) for c in cl]

    z_set: Set[Tuple[int, int, int]] = {tuple(sorted(abs(l) for l in c)) for c in cl}
    base_z = len(z_set)
    chosen_clusters: List[Tuple[int, int, int]] = []

    if max_e3_cuts > 0:
        pq = [[(0, 0)] * m for _ in range(m)]
        for a in range(m):
            for b in range(a + 1, m):
                p = len(cl_lits[a] & cl_lits[b])
                q = sum(1 for l in cl_lits[a] if -l in cl_lits[b])
                pq[a][b] = pq[b][a] = (p, q)
        opp_adj = [[b for b in range(m) if b != a and pq[a][b][1] > pq[a][b][0]] for a in range(m)]
        cand_clusters = []
        seen_cl3: Set[Tuple[int, int, int]] = set()
        for b in range(m):
            nbrs = opp_adj[b]
            for i1 in range(len(nbrs)):
                a = nbrs[i1]
                for i2 in range(i1 + 1, len(nbrs)):
                    c_idx = nbrs[i2]
                    key = tuple(sorted((a, b, c_idx)))
                    if key in seen_cl3:
                        continue
                    seen_cl3.add(key)
                    p1, q1 = pq[key[0]][key[1]]
                    p2, q2 = pq[key[0]][key[2]]
                    p3, q3 = pq[key[1]][key[2]]
                    ghost = 1 + (p1 - q1) + (p2 - q2) + (p3 - q3)
                    if ghost >= 0:
                        continue
                    if len(cl_vars[key[0]] | cl_vars[key[1]] | cl_vars[key[2]]) > 5:
                        continue
                    tris: Set[Tuple[int, int, int]] = set()
                    for v1 in cl_vars[key[0]]:
                        for v2 in cl_vars[key[1]]:
                            for v3 in cl_vars[key[2]]:
                                if v1 != v2 and v1 != v3 and v2 != v3:
                                    tris.add(tuple(sorted((v1, v2, v3))))
                    cand_clusters.append((ghost, len(tris), key, tris))
        cand_clusters.sort(key=lambda t: (t[0], t[1]))
        for _, _, key, tris in cand_clusters:
            needed = tris - z_set
            if len(z_set) - base_z + len(needed) <= max_extra_triples:
                z_set |= needed
                chosen_clusters.append(key)
                if len(chosen_clusters) >= max_e3_cuts:
                    break

    orc2 = Veronese2HypOracle(n, cl)
    pair_var = orc2.pair_var
    tri_list = sorted(z_set)
    tri_var = {t: orc2.N + 1 + idx for idx, t in enumerate(tri_list)}
    N_tot = orc2.N + len(tri_list)

    lp = FastSparseDualLP(N_tot)
    lp_init = orc2.build_initial_lp(preseed_q1=True)
    for idx in range(2 * orc2.N, len(lp_init.cols)):
        items, rhs = lp_init.cols[idx]
        lp.add_ineq({r + 1: v for r, v in items}, rhs, lp_init.col_tags[idx])

    def cubic_atom(i: int, j: int, k: int, a: int, b: int, cb: int):
        f1 = (0, 1) if a == 1 else (1, -1)
        f2 = (0, 1) if b == 1 else (1, -1)
        f3 = (0, 1) if cb == 1 else (1, -1)
        const = f1[0] * f2[0] * f3[0]
        d: Dict[int, int] = defaultdict(int)
        d[i] += f1[1] * f2[0] * f3[0]
        d[j] += f1[0] * f2[1] * f3[0]
        d[k] += f1[0] * f2[0] * f3[1]
        d[pair_var[(i, j)]] += f1[1] * f2[1] * f3[0]
        d[pair_var[(i, k)]] += f1[1] * f2[0] * f3[1]
        d[pair_var[(j, k)]] += f1[0] * f2[1] * f3[1]
        d[tri_var[(i, j, k)]] += f1[1] * f2[1] * f3[1]
        return const, {kv: vv for kv, vv in d.items() if vv != 0}

    for (i, j, k) in tri_list:
        for a in (0, 1):
            for b in (0, 1):
                for cb in (0, 1):
                    const, d = cubic_atom(i, j, k, a, b, cb)
                    lp.add_ineq({kv: -vv for kv, vv in d.items()}, const, "sa3_atom")

    for c_cl in cl:
        sl = sorted(c_cl, key=lambda l: abs(l))
        const, d = cubic_atom(
            abs(sl[0]), abs(sl[1]), abs(sl[2]),
            0 if sl[0] > 0 else 1, 0 if sl[1] > 0 else 1, 0 if sl[2] > 0 else 1,
        )
        lp.add_ineq(d, -const, "cubic_cl")

    def slack_poly(c_cl: Clause) -> Dict[Tuple[int, ...], int]:
        p: Dict[Tuple[int, ...], int] = defaultdict(int)
        p[()] = -1
        for lit in c_cl:
            if lit > 0:
                p[(lit,)] += 1
            else:
                p[()] += 1
                p[(-lit,)] -= 1
        return {k: v for k, v in p.items() if v != 0}

    def mul_poly(p1: Dict[Tuple[int, ...], int], p2: Dict[Tuple[int, ...], int]) -> Dict[Tuple[int, ...], int]:
        out: Dict[Tuple[int, ...], int] = defaultdict(int)
        for m1, c1 in p1.items():
            for m2, c2 in p2.items():
                out[tuple(sorted(set(m1) | set(m2)))] += c1 * c2
        return {k: v for k, v in out.items() if v != 0}

    added_e3 = 0
    if chosen_clusters:
        spolys = [slack_poly(c_cl) for c_cl in cl]
        for a, b, c_idx in chosen_clusters:
            p3 = mul_poly(mul_poly(spolys[a], spolys[b]), spolys[c_idx])
            const = p3.get((), 0)
            coeffs: Dict[int, int] = {}
            ok = True
            for mon, cv in p3.items():
                if len(mon) == 0:
                    continue
                elif len(mon) == 1:
                    coeffs[mon[0]] = -cv
                elif len(mon) == 2:
                    coeffs[pair_var[(mon[0], mon[1])]] = -cv
                elif len(mon) == 3:
                    if mon not in tri_var:
                        ok = False
                        break
                    coeffs[tri_var[mon]] = -cv
                else:
                    ok = False
                    break
            if ok and lp.add_ineq(coeffs, const, "hyp_e3"):
                added_e3 += 1

    c_lo = [0] * N_tot
    c_lo[0] = 1
    st = lp.init_state(c_lo, pert=1e-6)
    s, v, u, y = "OPT", 0.0, [], {}
    for _ in range(25):
        s, v, u, y = lp.solve_from_state(st, max_iters=16000)
        if s != "OPT":
            break
        if orc2.separate(u[: orc2.N], lp, max_add=300) == 0:
            break

    if exp == "SAT" and model is not None:
        u_bool = orc2.lift_boolean_model(model) + [
            1 if (model[i] and model[j] and model[k]) else 0 for (i, j, k) in tri_list
        ]
        chk, vio = lp.audit_on_point(u_bool)
        assert vio == 0, f"CUBIC SOUNDNESS FAIL on SAT {label}: {vio}/{chk}"

    dt = time.perf_counter() - t0
    if s == "UNSAT":
        cert = lp.verify_farkas_ray(y)
        assert cert is not None and exp == "UNSAT"
        return {
            "kind": "cubic", "label": label, "mode": mode_tag, "n": n, "seed": seed, "exp": exp,
            "N": N_tot, "z_vars": len(tri_list), "e3_cuts": added_e3, "cols": len(lp.cols),
            "status": "LP-UNSAT", "min_x1_flt": 0.0, "min_x1_ex": 0.0,
            "margin": round(float(cert[0]), 3), "dt": round(dt, 2),
        }
    L_ex = float(lp.verify_lower_bound(c_lo, y, target_strict_gt=None))
    return {
        "kind": "cubic", "label": label, "mode": mode_tag, "n": n, "seed": seed, "exp": exp,
        "N": N_tot, "z_vars": len(tri_list), "e3_cuts": added_e3, "cols": len(lp.cols),
        "status": s, "min_x1_flt": round(v, 4), "min_x1_ex": round(L_ex, 4),
        "margin": None, "dt": round(dt, 2),
    }


def _worker_ablation(job: tuple) -> dict:
    """Part 2: Pair-overlap geometry scaling + 10-way Component Ablation + Farkas Dual Mass X-Ray."""
    # 2A: Pair-overlap geometry scaling across n = 8..30
    geom_rows = []
    for n in (8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30):
        q2_s = q1_s = disj_s = ov2_s = 0.0
        got = 0
        for s in range(1, 200):
            cand = db.generate_diamond_3sat(n, seed=s)
            if cand is None:
                continue
            _, cl = cand
            m = len(cl)
            lits = [set(c) for c in cl]
            for a in range(m):
                for b in range(a + 1, m):
                    p = len(lits[a] & lits[b])
                    q = sum(1 for l in lits[a] if -l in lits[b])
                    if q - p >= 2:
                        q2_s += 1
                    elif q - p == 1:
                        q1_s += 1
                    if p + q == 0:
                        disj_s += 1
                    if p + q >= 2:
                        ov2_s += 1
            got += 1
            if got == 5:
                break
        m = 4 * n
        geom_rows.append({
            "n": n, "m": m, "pairs": m * (m - 1) // 2,
            "q2": round(q2_s / got, 1), "q2_per_n": round((q2_s / got) / n, 3),
            "q1": round(q1_s / got, 1), "q1_per_n": round((q1_s / got) / n, 2),
            "disj": round(disj_s / got, 1), "ov2": round(ov2_s / got, 1),
        })

    # 2B & 2C: Component ablation + Farkas Dual Mass X-Ray on Diamond(12)-U1(s=2) & Diamond(14)-U1(s=1)
    ablation_out = {}
    modes = [
        ("V2 + Tri (Track 36)", set()),
        ("V2 + Tri + self s(s-1)", {"self_s"}),
        ("V2 + Tri + y_a*y_b ONLY", {"yy"}),
        ("V2 + Tri + s_a*y_b ONLY", {"sy"}),
        ("V2 + Tri + s_a*s_b (q-p>=2)", {"ss_q2"}),
        ("V2 + Tri + s_a*s_b (q-p=1)", {"ss_q1"}),
        ("V2 + Tri + s_a*s_b (q-p>=1)", {"ss_q2", "ss_q1"}),
        ("V2 + Tri + s_a*s_b (overlap)", {"ss_ov"}),
        ("V2 + Tri + s_a*s_b (ALL)", {"ss_all"}),
        ("V2 + Tri + ALL(ss+sy+yy+self)", {"ss_all", "sy", "yy", "self_s", "self_sy"}),
    ]
    for name, n, seed in [("Diamond(12)-U1(s=2)", 12, 2), ("Diamond(14)-U1(s=1)", 14, 1)]:
        _, cl = db.generate_diamond_3sat(n, seed=seed)
        m = len(cl)
        lits = [set(c) for c in cl]
        pq = [[(0, 0)] * m for _ in range(m)]
        for a in range(m):
            for b in range(a + 1, m):
                pq[a][b] = (len(lits[a] & lits[b]), sum(1 for l in lits[a] if -l in lits[b]))
        rows = []
        xray = {}
        for mlabel, flags in modes:
            t0 = time.perf_counter()
            orc = Veronese2HypOracle(n, cl)
            lp = FastSparseDualLP(orc.N)
            pv = orc.pair_var
            for idx, c_cl in enumerate(cl):
                cs, its = orc.s_forms[idx]
                lp.add_ineq({v + 1: -cc for v, cc in its}, cs, "lin_cl")
                if "self_s" in flags:
                    co, rh = orc.prod_ge0(cs, its, cs - 1, its)
                    lp.add_ineq(co, rh, "self_s")
                if "self_sy" in flags:
                    cy, ity = orc.y_forms[idx]
                    co, rh = orc.prod_ge0(cs, its, cy, ity)
                    lp.add_ineq(co, rh, "self_sy")
                for ic in range(3):
                    lc = c_cl[ic]
                    la, lb = [c_cl[k] for k in range(3) if k != ic]
                    ca, va, aa = (1, la, -1) if la > 0 else (0, -la, 1)
                    cb, vb, ab = (1, lb, -1) if lb > 0 else (0, -lb, 1)
                    cc, vc, ac = (0, lc, 1) if lc > 0 else (1, -lc, -1)
                    d: Dict[int, int] = defaultdict(int)
                    if ca * ab: d[vb] += ca * ab
                    if cb * aa: d[va] += cb * aa
                    key = (va, vb) if va < vb else (vb, va)
                    d[pv[key]] += aa * ab
                    d[vc] -= ac
                    lp.add_ineq(dict(d), cc - ca * cb, "quad_impl")
            for i, j, k in orc.cl_triples:
                yij, yik, yjk = pv[(i, j)], pv[(i, k)], pv[(j, k)]
                lp.add_ineq({i: 1, j: 1, k: 1, yij: -1, yik: -1, yjk: -1}, 1, "tri")
                lp.add_ineq({yij: 1, yik: 1, yjk: -1, i: -1}, 0, "tri")
                lp.add_ineq({yij: 1, yjk: 1, yik: -1, j: -1}, 0, "tri")
                lp.add_ineq({yik: 1, yjk: 1, yij: -1, k: -1}, 0, "tri")
            for (i, j), y in pv.items():
                lp.add_ineq({y: 1, i: -1}, 0, "mcc")
                lp.add_ineq({y: 1, j: -1}, 0, "mcc")
                lp.add_ineq({i: 1, j: 1, y: -1}, 1, "mcc")
            for a in range(m):
                for b in range(a + 1, m):
                    p, q = pq[a][b]
                    add_ss = (
                        ("ss_all" in flags)
                        or ("ss_ov" in flags and (p + q >= 1))
                        or ("ss_q2" in flags and (q - p >= 2))
                        or ("ss_q1" in flags and (q - p == 1))
                    )
                    if add_ss:
                        tag = "ss_q2" if (q - p >= 2) else ("ss_q1" if (q - p == 1) else ("ss_same" if (p + q >= 1) else "ss_disj"))
                        co, rh = orc.prod_ge0(orc.s_forms[a][0], orc.s_forms[a][1], orc.s_forms[b][0], orc.s_forms[b][1])
                        lp.add_ineq(co, rh, tag)
                    if "yy" in flags:
                        co, rh = orc.prod_ge0(orc.y_forms[a][0], orc.y_forms[a][1], orc.y_forms[b][0], orc.y_forms[b][1])
                        lp.add_ineq(co, rh, "yy")
                    if "sy" in flags:
                        co, rh = orc.prod_ge0(orc.s_forms[a][0], orc.s_forms[a][1], orc.y_forms[b][0], orc.y_forms[b][1])
                        lp.add_ineq(co, rh, "sy")
                        co, rh = orc.prod_ge0(orc.s_forms[b][0], orc.s_forms[b][1], orc.y_forms[a][0], orc.y_forms[a][1])
                        lp.add_ineq(co, rh, "sy")

            c_lo = [0] * orc.N; c_lo[0] = 1
            st1 = lp.init_state(c_lo, pert=1e-6)
            s1, v1, _, y1 = lp.solve_from_state(st1, max_iters=10000)
            if s1 == "UNSAT":
                cert = lp.verify_farkas_ray(y1)
                assert cert is not None
                if mlabel == "V2 + Tri + s_a*s_b (ALL)":
                    mass: Dict[str, float] = defaultdict(float)
                    cnt_t: Dict[str, int] = defaultdict(int)
                    tot_m = 0.0
                    for cid, wf in cert[1].items():
                        tg = lp.col_tags[cid]
                        fv = float(wf)
                        mass[tg] += fv
                        cnt_t[tg] += 1
                        tot_m += fv
                    xray = {k: {"pct": round(100.0 * v / tot_m, 1), "count": cnt_t[k]} for k, v in sorted(mass.items(), key=lambda kv: -kv[1])}
                rows.append({"mode": mlabel, "status": "LP-UNSAT", "w": 0.0, "lo": 0.0, "hi": 0.0, "cols": len(lp.cols), "ms": round((time.perf_counter() - t0) * 1000, 1)})
                continue
            c_hi = [0] * orc.N; c_hi[0] = -1
            st2 = lp.init_state(c_hi, pert=1e-6)
            s2, v2, _, y2 = lp.solve_from_state(st2, max_iters=10000)
            if s2 == "UNSAT":
                cert = lp.verify_farkas_ray(y2)
                assert cert is not None
                rows.append({"mode": mlabel, "status": "LP-UNSAT", "w": 0.0, "lo": 0.0, "hi": 0.0, "cols": len(lp.cols), "ms": round((time.perf_counter() - t0) * 1000, 1)})
                continue
            hi = -v2
            st_out = "FEASIBLE"
            lo_r, hi_r = v1, hi
            if s1 == "OPT" and s2 == "OPT" and math.ceil(v1 - 1e-7) > math.floor(hi + 1e-7):
                L_ex = lp.verify_lower_bound(c_lo, y1, target_strict_gt=None)
                U_ex = -lp.verify_lower_bound(c_hi, y2, target_strict_gt=None)
                if -((-L_ex.numerator) // L_ex.denominator) > U_ex.numerator // U_ex.denominator:
                    st_out = "SLAB-UNSAT"
                    lo_r, hi_r = float(L_ex), float(U_ex)
            rows.append({"mode": mlabel, "status": st_out, "w": round(max(0.0, hi_r - lo_r), 4), "lo": round(lo_r, 4), "hi": round(hi_r, 4), "cols": len(lp.cols), "ms": round((time.perf_counter() - t0) * 1000, 1)})
        ablation_out[name] = {"rows": rows, "farkas_xray": xray}

    return {"kind": "ablation", "geom_scaling": geom_rows, "ablation": ablation_out}


# ============================================================================
# PART 4 WORKER: UPGRADE (C) — HYP(e2)-GUIDED BRANCH-AND-CUT & STABBING PLANES
# ============================================================================

def _unit_propagate(clauses: Sequence[Clause], assign: Dict[int, bool]) -> Tuple[Optional[List[Clause]], Dict[int, bool]]:
    cur_assign = dict(assign)
    cur_cls = list(clauses)
    while True:
        new_cls: List[Clause] = []
        unit_lit: Optional[int] = None
        for cl in cur_cls:
            sat = False
            rem: List[int] = []
            for lit in cl:
                v = abs(lit)
                if v in cur_assign:
                    val = cur_assign[v]
                    if (lit > 0 and val) or (lit < 0 and not val):
                        sat = True
                        break
                else:
                    rem.append(lit)
            if sat:
                continue
            if not rem:
                return None, cur_assign
            if len(rem) == 1:
                unit_lit = rem[0]
                cur_assign[abs(unit_lit)] = (unit_lit > 0)
                break
            new_cls.append(tuple(rem))
        if unit_lit is None:
            return new_cls, cur_assign
        cur_cls = cur_cls


def _simplify_and_relabel(clauses: Sequence[Clause]) -> Tuple[int, List[Clause], List[int]]:
    vset = sorted({abs(l) for cl in clauses for l in cl})
    vmap = {v: i + 1 for i, v in enumerate(vset)}
    out: List[Clause] = []
    seen: Set[Clause] = set()
    for cl in clauses:
        nc = tuple(sorted((vmap[abs(l)] if l > 0 else -vmap[abs(l)] for l in cl), key=lambda x: (abs(x), x)))
        if nc not in seen:
            seen.add(nc)
            out.append(nc)
    return len(vset), out, vset


def _hyp_e2_residual_unsat(k: int, rel_cl: Sequence[Clause]) -> Tuple[bool, Optional[List[float]]]:
    orc = Veronese2HypOracle(k, rel_cl)
    lp = orc.build_initial_lp(preseed_q1=True)
    c = [0] * orc.N
    c[0] = 1
    st = lp.init_state(c, pert=1e-6)
    u: List[float] = []
    for _ in range(8):
        s, _, u, y = lp.solve_from_state(st, max_iters=6000)
        if s == "UNSAT":
            cert = lp.verify_farkas_ray(y)
            if cert is not None:
                return True, None
            return False, None
        if s != "OPT":
            return False, u
        if orc.separate(u, lp, max_add=200) == 0:
            break
    return False, u


def _solve_bac(n_vars: int, clauses: Sequence[Clause], mode: str, lp_trigger_n: int = 18, min_depth: int = 2) -> dict:
    t0 = time.perf_counter()
    stats = {"nodes": 0, "lp_calls": 0, "lp_prunes": 0}

    def pick_var(res_cl: List[Clause], u_vec: Optional[List[float]], orig_vars: List[int]) -> int:
        score: Dict[int, float] = defaultdict(float)
        for cl in res_cl:
            w = 4.0 if len(cl) == 2 else 1.0
            for lit in cl:
                score[abs(lit)] += w
        if u_vec is not None:
            for idx, v in enumerate(orig_vars):
                frac = min(u_vec[idx], 1.0 - u_vec[idx])
                score[v] *= (1.0 + 0.5 * frac)
        return max(score.items(), key=lambda kv: kv[1])[0]

    def pick_stab_pair(res_cl: List[Clause]) -> Optional[Tuple[int, int]]:
        lit_cnt: Dict[int, int] = defaultdict(int)
        for cl in res_cl:
            w = 3 if len(cl) == 2 else 1
            for l in cl:
                lit_cnt[l] += w
        ps: Dict[Tuple[int, int], float] = defaultdict(float)
        for cl in res_cl:
            if len(cl) == 3:
                for a in range(3):
                    for b in range(a + 1, 3):
                        l1, l2 = cl[a], cl[b]
                        key = (l1, l2) if abs(l1) < abs(l2) else (l2, l1)
                        ps[key] += 2.0 + 0.1 * (lit_cnt[l1] + lit_cnt[l2])
        return max(ps.items(), key=lambda kv: kv[1])[0] if ps else None

    def rec(cur_clauses: List[Clause], assign: Dict[int, bool], depth: int) -> bool:
        stats["nodes"] += 1
        res_cl, new_assign = _unit_propagate(cur_clauses, assign)
        if res_cl is None:
            return False
        if not res_cl:
            model = {v: new_assign.get(v, False) for v in range(1, n_vars + 1)}
            assert db.verify_model(clauses, model)
            return True
        k, rel_cl, orig_vars = _simplify_and_relabel(res_cl)
        u_vec = None
        if mode in ("hyp_bac", "hyp_stab") and depth >= min_depth and 6 <= k <= lp_trigger_n:
            stats["lp_calls"] += 1
            pruned, u_vec = _hyp_e2_residual_unsat(k, rel_cl)
            if pruned:
                stats["lp_prunes"] += 1
                return False
        if mode == "hyp_stab" and depth < 4:
            pair = pick_stab_pair(res_cl)
            if pair is not None:
                l1, l2 = pair
                a_left = dict(new_assign)
                a_left[abs(l1)] = (l1 < 0)
                a_left[abs(l2)] = (l2 < 0)
                if rec(res_cl, a_left, depth + 1):
                    return True
                if rec(list(res_cl) + [(l1, l2)], new_assign, depth + 1):
                    return True
                return False
        v = pick_var(res_cl, u_vec, orig_vars)
        if rec(res_cl, {**new_assign, v: True}, depth + 1):
            return True
        if rec(res_cl, {**new_assign, v: False}, depth + 1):
            return True
        return False

    sat = rec(list(clauses), {}, 0)
    return {
        "status": "SAT" if sat else "UNSAT",
        "nodes": stats["nodes"],
        "lp_calls": stats["lp_calls"],
        "lp_prunes": stats["lp_prunes"],
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def _fit_exp(ns: List[int], ys: List[float]) -> float:
    xs = [float(n) for n in ns]
    lys = [math.log2(max(1.0, y)) for y in ys]
    mx = sum(xs) / len(xs)
    my = sum(lys) / len(lys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, lys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0 else 0.0


def _worker_bac_suite(job: tuple) -> dict:
    ns = [20, 22, 24, 26, 28, 30, 32, 34]
    rows = []
    c_m, d_m, b_m, s_m = [], [], [], []
    sat_checked = 0
    for n in ns:
        us, ss = [], []
        for s in range(1, 700):
            cand = db.generate_diamond_3sat(n, seed=s)
            if cand is None:
                continue
            _, cl = cand
            sr = db.solve_cdcl_2wl(n, cl)
            if sr.status == "UNSAT" and len(us) < 4:
                us.append((s, cl, sr))
            elif sr.status == "SAT" and len(ss) < 1:
                ss.append((s, cl))
            if len(us) == 4 and (len(ss) == 1 or n >= 28):
                break
        cl_, dl_, bl_, sl_ = [], [], [], []
        bp = bc = sp = sc = 0
        for s, cl, sr in us:
            cl_.append(sr.conflicts)
            rd = _solve_bac(n, cl, "dpll")
            assert rd["status"] == "UNSAT"
            dl_.append(rd["nodes"])
            rb = _solve_bac(n, cl, "hyp_bac", lp_trigger_n=18, min_depth=2)
            assert rb["status"] == "UNSAT"
            bl_.append(rb["nodes"]); bp += rb["lp_prunes"]; bc += rb["lp_calls"]
            rs = _solve_bac(n, cl, "hyp_stab", lp_trigger_n=18, min_depth=2)
            assert rs["status"] == "UNSAT"
            sl_.append(rs["nodes"]); sp += rs["lp_prunes"]; sc += rs["lp_calls"]
        sat_ok = False
        if ss:
            r_sat = _solve_bac(n, ss[0][1], "hyp_stab", lp_trigger_n=18, min_depth=2)
            assert r_sat["status"] == "SAT", f"FP on SAT Diamond({n})!"
            sat_ok = True
            sat_checked += 1
        mc = sum(cl_) / len(cl_); md = sum(dl_) / len(dl_)
        mb = sum(bl_) / len(bl_); ms_ = sum(sl_) / len(sl_)
        c_m.append(mc); d_m.append(md); b_m.append(mb); s_m.append(ms_)
        rows.append({
            "n": n, "k_unsat": len(us),
            "cdcl_conf": round(mc, 1), "dpll_nodes": round(md, 1),
            "bac_nodes": round(mb, 1), "bac_prunes": bp, "bac_lp_calls": bc,
            "stab_nodes": round(ms_, 1), "stab_prunes": sp, "stab_lp_calls": sc,
            "ratio_dpll_bac": round(md / mb, 2),
            "sat_verified": sat_ok,
        })
    return {
        "kind": "bac_suite",
        "rows": rows,
        "sat_checked": sat_checked,
        "exponents": {
            "cdcl_conflicts": round(_fit_exp(ns, c_m), 4),
            "dpll_nodes": round(_fit_exp(ns, d_m), 4),
            "hyp_bac_t18": round(_fit_exp(ns, b_m), 4),
            "hyp_stab_t18": round(_fit_exp(ns, s_m), 4),
        },
    }


def _dispatch(job: tuple) -> dict:
    kind = job[0]
    if kind == "ceiling":
        return _worker_ceiling_dir(job)
    if kind == "psd":
        return _worker_psd(job)
    if kind == "cubic":
        return _worker_cubic(job)
    if kind == "ablation":
        return _worker_ablation(job)
    if kind == "bac_suite":
        return _worker_bac_suite(job)
    raise ValueError(f"Unknown job kind: {kind}")


# ============================================================================
# MAIN ORCHESTRATOR (LPT-SCHEDULED PARALLEL EXECUTION)
# ============================================================================

def collect_instances(ns: Sequence[int], deep: bool = False) -> Dict[int, Tuple[List[Tuple[int, List[Clause]]], List[Tuple[int, List[Clause], Dict[int, bool]]]]]:
    out = {}
    for n in ns:
        n_u = 1 if (n == 26 and not deep) or n == 30 else 2
        n_s = 1 if n <= 24 else 0
        us, ss = [], []
        for s in range(1, 700):
            cand = db.generate_diamond_3sat(n, seed=s)
            if cand is None:
                continue
            _, cl = cand
            sr = db.solve_cdcl_2wl(n, cl)
            if sr.status == "UNSAT" and len(us) < n_u:
                us.append((s, cl))
            elif sr.status == "SAT" and len(ss) < n_s:
                assert sr.model is not None
                ss.append((s, cl, sr.model))
            if len(us) == n_u and len(ss) == n_s:
                break
        out[n] = (us, ss)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 42 (G18): Veronese-2 + Hyp(e2) Ceiling, Mechanism & Upgrades")
    parser.add_argument("--deep", action="store_true", help="Also include Diamond(28) & Diamond(30) deep ceiling (~5-6 min)")
    parser.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 4))
    args = parser.parse_args()

    t_start = time.perf_counter()
    ns_sweep = [10, 12, 14, 16, 18, 20, 22, 24, 26] + ([28, 30] if args.deep else [])
    insts = collect_instances(ns_sweep, deep=args.deep)

    # Build unified job list ordered Longest-Processing-Time (LPT) first for minimal wall-clock!
    jobs: List[Tuple[int, tuple]] = []

    # Part 1: Ceiling sweep (min & max x1 for every UNSAT + SAT twin)
    ceiling_order: List[Tuple[str, int, int, str]] = []
    for n in ns_sweep:
        us, ss = insts[n]
        for idx, (s, _) in enumerate(us):
            key = f"Diamond({n})-U{idx+1}(s={s})"
            ceiling_order.append((key, n, s, "UNSAT"))
            prio = n * n * (2 if n >= 24 else 1)
            jobs.append((prio, ("ceiling", key, n, s, "UNSAT", 1, None)))
            jobs.append((prio, ("ceiling", key, n, s, "UNSAT", -1, None)))
        for idx, (s, _, model) in enumerate(ss):
            key = f"Diamond({n})-S{idx+1}(s={s})"
            ceiling_order.append((key, n, s, "SAT"))
            prio = n * n
            jobs.append((prio, ("ceiling", key, n, s, "SAT", 1, model)))
            jobs.append((prio, ("ceiling", key, n, s, "SAT", -1, model)))

    # Part 2: Mechanism Ablation + Farkas Dual Mass X-Ray + Pair-Overlap Scaling
    jobs.append((400, ("ablation",)))

    # Part 3A: PSD (SoS-2) on Diamond(16-U2, 18-U1, 20-U1, 18-S1)
    d16_u2_s = insts[16][0][1][0]
    d18_u1_s = insts[18][0][0][0]
    d18_s1_s, _, d18_s1_m = insts[18][1][0]
    d20_u1_s = insts[20][0][0][0]
    d20_s1_s, _, d20_s1_m = insts[20][1][0]
    jobs.append((350, ("psd", f"Diamond(20)-U1(s={d20_u1_s})", 20, d20_u1_s, "UNSAT", None)))
    jobs.append((220, ("psd", f"Diamond(18)-U1(s={d18_u1_s})", 18, d18_u1_s, "UNSAT", None)))
    jobs.append((120, ("psd", f"Diamond(16)-U2(s={d16_u2_s})", 16, d16_u2_s, "UNSAT", None)))
    jobs.append((80, ("psd", f"Diamond(18)-S1(s={d18_s1_s})", 18, d18_s1_s, "SAT", d18_s1_m)))

    # Part 3B: ClauseCubic vs Sparse Hyp(e3) on Diamond(16-U2, 18-U1, 20-U1, 20-S1)
    jobs.append((380, ("cubic", f"Diamond(20)-U1(s={d20_u1_s})", "ClauseCubic+Hyp(e3)", 20, d20_u1_s, "UNSAT", None, 60, 150)))
    jobs.append((340, ("cubic", f"Diamond(20)-U1(s={d20_u1_s})", "ClauseCubic ONLY", 20, d20_u1_s, "UNSAT", None, 0, 0)))
    jobs.append((320, ("cubic", f"Diamond(20)-S1(s={d20_s1_s})", "ClauseCubic+Hyp(e3)", 20, d20_s1_s, "SAT", d20_s1_m, 60, 150)))
    jobs.append((210, ("cubic", f"Diamond(18)-U1(s={d18_u1_s})", "ClauseCubic+Hyp(e3)", 18, d18_u1_s, "UNSAT", None, 60, 150)))
    jobs.append((190, ("cubic", f"Diamond(18)-U1(s={d18_u1_s})", "ClauseCubic ONLY", 18, d18_u1_s, "UNSAT", None, 0, 0)))
    jobs.append((110, ("cubic", f"Diamond(16)-U2(s={d16_u2_s})", "ClauseCubic+Hyp(e3)", 16, d16_u2_s, "UNSAT", None, 60, 150)))
    jobs.append((100, ("cubic", f"Diamond(16)-U2(s={d16_u2_s})", "ClauseCubic ONLY", 16, d16_u2_s, "UNSAT", None, 0, 0)))

    # Part 4: Upgrade (C) — Hyp(e2)-Guided Branch-and-Cut & Stabbing Planes vs Pure 2WL-CDCL
    jobs.append((550, ("bac_suite",)))

    # Sort descending by estimated runtime (LPT scheduling)
    jobs.sort(key=lambda t: t[0], reverse=True)
    ordered_payloads = [j[1] for j in jobs]

    print("=" * 114)
    print(f"TRACK 42 (HYPOTHESIS G18): VERONESE-2 + HYP(e2) CEILING, MECHANISM & UPGRADES  [workers={args.workers}, deep={args.deep}]")
    print("=" * 114, flush=True)

    ceiling_dirs: Dict[Tuple[str, int], dict] = {}
    psd_res: List[dict] = []
    cubic_res: List[dict] = []
    ablation_res: dict = {}
    bac_res: dict = {}

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_dispatch, ordered_payloads):
            kind = res["kind"]
            if kind == "ceiling":
                ceiling_dirs[(res["key"], res["sign"])] = res
            elif kind == "psd":
                psd_res.append(res)
            elif kind == "cubic":
                cubic_res.append(res)
            elif kind == "ablation":
                ablation_res = res
            elif kind == "bac_suite":
                bac_res = res

    # ---- PRINT PART 1: EXACT CEILING SWEEP ----
    print("\n" + "=" * 114)
    print("PART 1: EXACT CEILING SWEEP OF COMPLETE Veronese-2 + Hyp(e2) ON Diamond-3SAT (ALL C(m,2) PAIRS, EXACT FRACTION)")
    print("=" * 114)
    print(f"{'Instance':<24} | {'Exp':<5} | {'N':>3} | {'Status':<10} | {'Exact Slab [L, U]':<19} | {'w_ex':>6} | {'1-w':>6} | {'Cols':>4} | {'Audit / Cert'}")
    print("-" * 114)
    ceiling_summary = []
    sat_fp = 0
    sat_audits = 0
    for key, n, s, exp in ceiling_order:
        r_lo = ceiling_dirs[(key, 1)]
        r_hi = ceiling_dirs[(key, -1)]
        N = r_lo["N"]
        cols = max(r_lo["cols"], r_hi["cols"])
        if r_lo["status"] == "LP-UNSAT" or r_hi["status"] == "LP-UNSAT":
            r_u = r_lo if r_lo["status"] == "LP-UNSAT" else r_hi
            assert exp == "UNSAT"
            st = "LP-UNSAT"
            slab_s = "EMPTY"
            w_ex = 0.0
            extra = f"Farkas(m={r_u['margin']:.2f}, nnz={r_u['nnz']})"
            L_ex, U_ex = 0.0, 0.0
        else:
            L_ex, U_ex = r_lo["val_ex"], r_hi["val_ex"]
            w_ex = max(0.0, U_ex - L_ex)
            slab_s = f"[{L_ex:.4f}, {U_ex:.4f}]"
            if L_ex > 0.0 and U_ex < 1.0:
                if exp == "SAT":
                    sat_fp += 1
                    raise AssertionError(f"FALSE POSITIVE SLAB on SAT {key}!")
                st = "SLAB-UNSAT"
                extra = f"Exact Slab x1 (flt [{r_lo['val_flt']:.4f},{r_hi['val_flt']:.4f}])"
            else:
                st = "FEASIBLE"
                if exp == "SAT":
                    chk, vio = r_lo["audit"]
                    assert vio == 0
                    sat_audits += 1
                    extra = f"0% FP (Model audit: 0/{chk} viol)"
                else:
                    extra = f"CEILING REACHED (flt [{r_lo['val_flt']:.4f},{r_hi['val_flt']:.4f}])"
        print(f"{key:<24} | {exp:<5} | {N:>3} | {st:<10} | {slab_s:<19} | {w_ex:>6.4f} | {1.0-w_ex:>6.4f} | {cols:>4} | {extra}")
        ceiling_summary.append({
            "instance": key, "n": n, "seed": s, "expected": exp, "N": N,
            "status": st, "L_ex": round(L_ex, 5), "U_ex": round(U_ex, 5),
            "w_ex": round(w_ex, 5), "gap_1_minus_w": round(1.0 - w_ex, 5),
            "cols": cols, "detail": extra,
        })

    # ---- PRINT PART 2: MECHANISM ABLATION & FARKAS X-RAY ----
    print("\n" + "=" * 114)
    print("PART 2: ALGEBRAIC & GEOMETRIC MECHANISM OF Hyp(e2) (PAIR-OVERLAP SCALING, 10-WAY ABLATION & FARKAS X-RAY)")
    print("=" * 114)
    print("2A. Pair-Overlap Scaling (avg over 5 Diamond-3SAT seeds per n):")
    print(f"  {'n':>3} | {'m':>3} | {'C(m,2)':>6} | {'q-p>=2':>6} | {'(q-p>=2)/n':>10} | {'q-p=1':>6} | {'(q-p=1)/n':>9} | {'disjoint':>8}")
    print("  " + "-" * 70)
    for row in ablation_res["geom_scaling"]:
        print(f"  {row['n']:>3} | {row['m']:>3} | {row['pairs']:>6} | {row['q2']:>6.1f} | {row['q2_per_n']:>10.3f} | {row['q1']:>6.1f} | {row['q1_per_n']:>9.2f} | {row['disj']:>8.1f}")

    for inst_name, adata in ablation_res["ablation"].items():
        print(f"\n2B. Component Ablation on {inst_name}:")
        print(f"  {'Mode':<32} | {'Status':<10} | {'w(x1)':>7} | {'Interval x1':<18} | {'Cols':>5} | {'ms':>6}")
        print("  " + "-" * 90)
        for r in adata["rows"]:
            intv = "EMPTY" if r["status"] == "LP-UNSAT" else f"[{r['lo']:.4f}, {r['hi']:.4f}]"
            print(f"  {r['mode']:<32} | {r['status']:<10} | {r['w']:>7.4f} | {intv:<18} | {r['cols']:>5} | {r['ms']:>6.1f}")
        print("  2C. Farkas Dual Mass X-Ray (V2+Tri+s_a*s_b ALL):",
              ", ".join(f"{k}: {v['pct']}% ({v['count']})" for k, v in adata["farkas_xray"].items()))

    # ---- PRINT PART 3A: PSD (SoS-2) ----
    print("\n" + "=" * 114)
    print("PART 3A: UPGRADE (A) — Veronese-2 + Hyp(e2) + PSD (SoS-2: M_1(u) >= 0, EXACT INTEGER SQUARE CUTS)")
    print("=" * 114)
    print(f"{'Instance':<24} | {'Exp':<5} | {'min_x1 bef':>10} | {'lmin bef':>8} | {'min_x1 aft':>10} | {'Delta':>7} | {'lmin aft':>8} | {'+PSD':>5} | {'sec':>5}")
    print("-" * 102)
    psd_res.sort(key=lambda r: (r["n"], r["exp"] != "UNSAT"))
    for r in psd_res:
        print(f"{r['label']:<24} | {r['exp']:<5} | {r['before_flt']:>10.4f} | {r['lmin_before']:>8.4f} | {r['after_flt']:>10.4f} | {r['delta']:>+7.4f} | {r['lmin_after']:>8.4f} | {r['psd_cuts']:>5} | {r['dt']:>5.1f}")

    # ---- PRINT PART 3B: CLAUSE-CUBIC VS SPARSE HYP(e3) ----
    print("\n" + "=" * 114)
    print("PART 3B: UPGRADE (B) — ClauseCubic (+4n VARS) VS SPARSE Hyp(e3) (s_a s_b s_c >= 0)")
    print("=" * 114)
    print(f"{'Instance':<24} | {'Mode':<20} | {'Exp':<5} | {'N (+z)':<11} | {'+e3':>4} | {'Status':<8} | {'min_x1':>7} | {'ex':>7} | {'sec':>5}")
    print("-" * 110)
    cubic_res.sort(key=lambda r: (r["n"], r["exp"] != "UNSAT", r["e3_cuts"]))
    for r in cubic_res:
        print(f"{r['label']:<24} | {r['mode']:<20} | {r['exp']:<5} | {r['N']:>3} (+{r['z_vars']:<3}) | {r['e3_cuts']:>4} | {r['status']:<8} | {r['min_x1_flt']:>7.4f} | {r['min_x1_ex']:>7.4f} | {r['dt']:>5.1f}")

    # ---- PRINT PART 4: BRANCH-AND-CUT & STABBING PLANES VS CDCL ----
    print("\n" + "=" * 114)
    print("PART 4: UPGRADE (C) — Hyp(e2)-GUIDED BRANCH-AND-CUT & STABBING PLANES VS PURE 2WL-CDCL / DPLL (Diamond 20..34)")
    print("=" * 114)
    print(f"{'n':>2} | {'k_U':>3} | {'CDCL conf':>9} | {'DPLL nod':>8} | {'Hyp-BaC nod (pr/lp)':<20} | {'Hyp-Stab nod (pr/lp)':<21} | {'DPLL/BaC':>8} | {'SAT'}")
    print("-" * 102)
    for r in bac_res["rows"]:
        sat_s = "0% FP" if r["sat_verified"] else "-"
        print(
            f"{r['n']:>2} | {r['k_unsat']:>3} | {r['cdcl_conf']:>9.1f} | {r['dpll_nodes']:>8.1f} | "
            f"{r['bac_nodes']:>6.1f} ({r['bac_prunes']:>2}/{r['bac_lp_calls']:<2})        | "
            f"{r['stab_nodes']:>6.1f} ({r['stab_prunes']:>2}/{r['stab_lp_calls']:<2})         | "
            f"{r['ratio_dpll_bac']:>7.2f}x | {sat_s}"
        )
    exps = bac_res["exponents"]
    print(f"\nFitted log2 scaling exponents beta (cost ~ 2^(beta*n)) over n=20..34:")
    print(f"  CDCL conflicts:       beta = {exps['cdcl_conflicts']:.4f}")
    print(f"  DPLL+UP nodes:        beta = {exps['dpll_nodes']:.4f}")
    print(f"  Hyp(e2)-BaC (T=18):   beta = {exps['hyp_bac_t18']:.4f}")
    print(f"  Hyp(e2)-Stab (T=18):  beta = {exps['hyp_stab_t18']:.4f}")

    total_s = time.perf_counter() - t_start
    out_data = {
        "total_wall_s": round(total_s, 2),
        "workers": args.workers,
        "deep_mode": args.deep,
        "sat_false_positives": sat_fp,
        "sat_model_audits_passed": sat_audits,
        "part1_ceiling_sweep": ceiling_summary,
        "part2_mechanism": ablation_res,
        "part3a_psd_sos2": psd_res,
        "part3b_cubic_hyp_e3": cubic_res,
        "part4_branch_and_cut": bac_res,
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)
    print(f"\n[ALL VERIFICATIONS PASS: 0% FP ({sat_audits} SAT model audits + {bac_res['sat_checked']} BaC SAT checks), total wall time = {total_s:.2f}s]")
    print(f"[Saved full results to {out_path}]")


if __name__ == "__main__":
    main()
