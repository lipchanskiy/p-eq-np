#!/usr/bin/env python3
"""
Fast surgical scaling test of Cure 3A (Degree-2 Veronese Lift + Padberg Triangles + Flatness):
  1. Checks coordinate projections x_i in (0, 1) FIRST (super fast — 2n LP solves!).
  2. If no coordinate slab found, runs spin + LLL flatness (up to N <= 55).
  Tests:
    - 5 Diamond(8) UNSAT + 5 Diamond(8) SAT (0% FP check)
    - PC3-MUS (n=10, m=19, N=55)
    - 5 Diamond(10) UNSAT + 2 Diamond(10) SAT (N=55)
    - 3 Diamond(12) UNSAT (N=78)
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

WORKSPACE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(WORKSPACE, "02_logic_and_synthesis", "evo_beyond_resolution"))
sys.path.insert(0, os.path.join(WORKSPACE, "05_autopsy_and_metabarriers", "failure_autopsy_and_cures"))

import diamond_bench as db
import cures_litmus as clm

t20_exp = clm.t20_exp


def test_veronese_fast(
    name: str,
    n_vars: int,
    clauses: Sequence[Tuple[int, ...]],
    expected: str,
    run_lll: bool = True,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    N, ineqs, pair_var = clm.build_veronese_polytope(n_vars, clauses, add_triangles=True)
    lp = t20_exp.PolytopeLP(N, ineqs)
    if not lp.feasible:
        return {
            "name": name, "expected": expected, "n": n_vars, "N": N, "m_ineq": len(ineqs),
            "lp": "LP-UNSAT", "x_min_w": 0.0, "w_min": 0.0, "interval": "EMPTY",
            "cert": "Farkas-Empty-LP", "cert_poly": "EMPTY",
            "time_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def check_dir(c: Tuple[int, ...]):
        lo, _, y_lo = lp.minimize(c)
        hi_neg, _, y_hi = lp.minimize([-x for x in c])
        hi = -hi_neg
        w = hi - lo
        cert = "NONE"
        if math.ceil(lo - 1e-7) > math.floor(hi + 1e-7):
            c_lo = lp._verify_dual_lower_bound(c, y_lo)
            c_hi = lp._verify_dual_lower_bound([-x for x in c], y_hi)
            if c_lo is not None and c_hi is not None:
                L_ex = c_lo[0]
                U_ex = -c_hi[0]
                ceil_L = -((-L_ex.numerator) // L_ex.denominator)
                floor_U = U_ex.numerator // U_ex.denominator
                if ceil_L > floor_U:
                    cert = f"Slab[{L_ex},{U_ex}]"
                    lo, hi, w = float(L_ex), float(U_ex), float(U_ex - L_ex)
        return lo, hi, w, cert

    best_w = float("inf")
    best_intv = (0.0, 1.0)
    x_min_w = float("inf")
    cert_found = "NONE"
    cert_poly = ""

    # Stage 1: Coordinate projections x_1 .. x_n (ONLY 2n LP solves!)
    for i in range(n_vars):
        e = [0] * N
        e[i] = 1
        lo, hi, w, cert = check_dir(tuple(e))
        if w < x_min_w:
            x_min_w = w
        if w < best_w:
            best_w = w
            best_intv = (lo, hi)
        if cert != "NONE":
            cert_found = cert
            cert_poly = f"+1*x{i+1}"
            break

    # Stage 2: If no x_i slab, test y_{ij} & LLL directions (if run_lll and N <= 55)
    if cert_found == "NONE" and run_lll and N <= 55:
        cands: List[Tuple[int, ...]] = []
        # Test a few y_ij and spin s_ij
        for (i, j), y in list(pair_var.items())[: min(len(pair_var), 20)]:
            e = [0] * N
            e[y - 1] = 1
            cands.append(tuple(e))
            s = [0] * N
            s[i - 1] = 1
            s[j - 1] = 1
            s[y - 1] = -2
            cands.append(tuple(s))
        # Inverse Constraint Gram LLL (fast, no extra LP vertex sampling!)
        ATA = [[0.0] * N for _ in range(N)]
        for coeffs, _ in ineqs:
            items = [(v - 1, c) for v, c in coeffs.items()]
            for i, ci in items:
                for j, cj in items:
                    ATA[i][j] += float(ci * cj)
        for i in range(N):
            ATA[i][i] += 0.25
        ATA_inv = t20_exp.invert_spd(ATA)
        R = t20_exp.cholesky_upper(ATA_inv)
        B = [[int(round(2000 * R[r][c])) for r in range(N)] for c in range(N)]
        for i in range(N):
            if t20_exp.norm2_int(B[i]) == 0:
                B[i][i] = 1
        _, U_red, _ = t20_exp.lll_float_guided(B, 0.99)
        seen: Set[Tuple[int, ...]] = set(cands)
        for row in U_red[: min(15, N)]:
            g = 0
            for v in row:
                g = math.gcd(g, abs(v))
            if g > 0:
                prim = tuple(v // g for v in row)
                if prim not in seen:
                    seen.add(prim)
                    cands.append(prim)
        for c in cands:
            lo, hi, w, cert = check_dir(c)
            if w < best_w:
                best_w = w
                best_intv = (lo, hi)
            if cert != "NONE":
                cert_found = cert
                nnz = sum(1 for v in c if v != 0)
                cert_poly = f"LLL_quad(nnz={nnz})"
                break

    if expected == "SAT":
        assert cert_found == "NONE", f"FALSE POSITIVE ON SAT {name}: {cert_found}"

    elapsed = (time.perf_counter() - t0) * 1000.0
    return {
        "name": name, "expected": expected, "n": n_vars, "N": N, "m_ineq": len(ineqs),
        "lp": "FEASIBLE", "x_min_w": round(x_min_w, 4), "w_min": round(best_w, 4),
        "interval": f"[{best_intv[0]:.3f},{best_intv[1]:.3f}]",
        "cert": cert_found, "cert_poly": cert_poly, "time_ms": round(elapsed, 1),
    }


def main() -> None:
    print("=" * 112)
    print("FAST SCALING TEST OF CURE 3A: Degree-2 Veronese + Padberg Triangles (Coordinate Projection + LLL)")
    print("=" * 112)
    cases: List[Tuple[str, int, List[Tuple[int, ...]], str, bool]] = []

    # 5 Diamond(8) UNSAT + 5 SAT
    u8, s8 = [], []
    for seed in range(1, 400):
        cand = db.generate_diamond_3sat(8, seed=seed)
        if cand is None:
            continue
        _, cl = cand
        sr = db.solve_cdcl_2wl(8, cl)
        if sr.status == "UNSAT" and len(u8) < 5:
            u8.append((f"Diamond(8)-U{len(u8)+1}(s={seed})", 8, cl, "UNSAT", True))
        elif sr.status == "SAT" and len(s8) < 5:
            s8.append((f"Diamond(8)-S{len(s8)+1}(s={seed})", 8, cl, "SAT", False))
        if len(u8) == 5 and len(s8) == 5:
            break
    cases.extend(u8)
    cases.extend(s8)

    # PC3-MUS (10, 19)
    n_pc3, cl_pc3 = t20_exp.get_path1_pc3_mus()
    cases.append(("PC3-MUS(10,19)", n_pc3, cl_pc3, "UNSAT", True))

    # 5 Diamond(10) UNSAT + 2 SAT
    u10, s10 = [], []
    for seed in range(1, 400):
        cand = db.generate_diamond_3sat(10, seed=seed)
        if cand is None:
            continue
        _, cl = cand
        sr = db.solve_cdcl_2wl(10, cl)
        if sr.status == "UNSAT" and len(u10) < 5:
            u10.append((f"Diamond(10)-U{len(u10)+1}(s={seed})", 10, cl, "UNSAT", True))
        elif sr.status == "SAT" and len(s10) < 2:
            s10.append((f"Diamond(10)-S{len(s10)+1}(s={seed})", 10, cl, "SAT", False))
        if len(u10) == 5 and len(s10) == 2:
            break
    cases.extend(u10)
    cases.extend(s10)

    # 3 Diamond(12) UNSAT (coord projections only, N=78)
    u12 = []
    for seed in range(1, 400):
        cand = db.generate_diamond_3sat(12, seed=seed)
        if cand is None:
            continue
        _, cl = cand
        sr = db.solve_cdcl_2wl(12, cl)
        if sr.status == "UNSAT" and len(u12) < 3:
            u12.append((f"Diamond(12)-U{len(u12)+1}(s={seed})", 12, cl, "UNSAT", False))
        if len(u12) == 3:
            break
    cases.extend(u12)

    print(f"{'Instance':<24} | {'n/N':<6} | {'x_min_w':>7} | {'w_min':>6} | {'[L, U]':<15} | {'Cert':<18} | {'Dir':<14} | {'ms':>7}")
    print("-" * 112)
    out = []
    for name, nv, cl, exp_st, do_lll in cases:
        res = test_veronese_fast(name, nv, cl, exp_st, run_lll=do_lll)
        print(
            f"{res['name']:<24} | {res['n']:>2}/{res['N']:<3} | {res['x_min_w']:>7.4f} | {res['w_min']:>6.4f} | "
            f"{res['interval']:<15} | {res['cert']:<18} | {res['cert_poly']:<14} | {res['time_ms']:>7.1f}"
        )
        out.append(res)

    with open(os.path.join(WORKSPACE, "05_autopsy_and_metabarriers", "failure_autopsy_and_cures", "veronese_scaling.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
