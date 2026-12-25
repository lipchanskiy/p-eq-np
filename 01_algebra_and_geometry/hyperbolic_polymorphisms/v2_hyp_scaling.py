#!/usr/bin/env python3
"""
Focused scaling check of our surprise Track 38 discovery:
  Veronese-2 + Hyperbolic e_2(s_S)/y_S Moment Cuts (N = n + C(n,2))
across Diamond(10) (5U+2S), Diamond(12) (3U+1S), Diamond(14) (2U+1S),
plus exact Newton-Maclaurin table with exact constant c2 = 3(m-1)/(2(m-2))!
"""

from __future__ import annotations

import json
import os
import sys
import time

WORKSPACE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(WORKSPACE, "02_logic_and_synthesis", "evo_beyond_resolution"))
sys.path.insert(0, os.path.join(WORKSPACE, "01_algebra_and_geometry", "hyperbolic_polymorphisms"))

import diamond_bench as db
import experiment as t38

def main() -> None:
    t0 = time.perf_counter()
    print("=" * 114)
    print("SCALING CHECK: Veronese-2 + Hyperbolic e_2(s_S)/y_S Moment Cuts on Diamond(10, 12, 14) + Exact NM R2")
    print("=" * 114)

    # 1. Recompute exact Newton-Maclaurin stats with c2 = 3(m-1)/(2(m-2)) and update results.json
    res_path = os.path.join(WORKSPACE, "01_algebra_and_geometry", "hyperbolic_polymorphisms", "results.json")
    with open(res_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for row in data["part1a_hyperbolic"]["slack_nm_analysis"]:
        for key in ("s_stats", "y_stats"):
            st = row[key]
            m = st["m"]
            e1, e2, e3 = st["e1"], st["e2"], st["e3"]
            c2 = (3.0 * (m - 1)) / max(1, 2 * (m - 2))
            st["R2_NM"] = round((e2 * e2) / (c2 * e1 * e3), 6) if abs(e1 * e3) > 1e-12 else float("inf")
        print(f"  NM-fixed {row['label']:<30}: R1={row['s_stats']['R1_NM']:.5f}, R2={row['s_stats']['R2_NM']:.5f}")

    # 2. Scale Veronese-2 + Hyp(e2) across Diamond(10) 5U+2S, Diamond(12) 3U+1S, Diamond(14) 2U+1S
    print("\n" + f"{'Instance':<24} | {'N/m_in':<10} | {'Status':<10} | {'x_min_w':>7} | {'Cert / Interval':<38} | {'ms':>7}")
    print("-" * 110)

    v2h_scale = []
    for nd, n_u, n_s in [(10, 5, 2), (12, 3, 1), (14, 2, 1)]:
        us, ss = [], []
        for s in range(1, 300):
            cand = db.generate_diamond_3sat(nd, seed=s)
            if cand is None:
                continue
            _, cl = cand
            sr = db.solve_cdcl_2wl(nd, cl)
            if sr.status == "UNSAT" and len(us) < n_u:
                us.append((f"Diamond({nd})-U{len(us)+1}(s={s})", cl, "UNSAT"))
            elif sr.status == "SAT" and len(ss) < n_s:
                ss.append((f"Diamond({nd})-S{len(ss)+1}(s={s})", cl, "SAT"))
            if len(us) == n_u and len(ss) == n_s:
                break
        for name, cl, exp_st in us + ss:
            N, ineqs, _ = t38.build_veronese2_with_hyperbolic_e2(
                nd, cl, add_triangles=True, add_hyperbolic_slacks=True, max_slack_pairs=900
            )
            mc = 4 if (nd >= 12 and exp_st == "SAT") else None
            res = t38.solve_polytope_slab(name, nd, N, ineqs, exp_st, max_coord_checks=mc, max_iters=8000)
            res["mode"] = "Veronese-2+Hyp(e2)"
            v2h_scale.append(res)
            ci = res["cert"] if res["cert"] != "NONE" else res["interval"]
            print(
                f"{name:<24} | {res['N']:>3}/{res['m_ineq']:<6} | "
                f"{res['status']:<10} | {res['x_min_w']:>7.4f} | {ci:<38} | {res['time_ms']:>7.1f}"
            )

    data["part1a_hyperbolic"]["v2_hyp_scaling"] = v2h_scale
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"\n[Updated {res_path} in {time.perf_counter() - t0:.2f}s]")


if __name__ == "__main__":
    main()
