#!/usr/bin/env python3
"""
Track 18 — Targeted Asymptotic Follow-Up & High-Precision Verification
======================================================================
1. Experiment 1 Asymptotic Scaling (n = 36, 44, 52, 60, 68; 10 unseen Diamond-3SAT UNSAT/size):
   - Separates O(1) root-cut additive offset from true asymptotic exponent beta_Beyond vs beta_Res!
   - Measures exact decay of local PB/CG cuts, PB-props, Res(2) fusions/cuts/props as n grows,
     verifying the analytical O(1/n) local-overlap decay law on Diamond-3SAT!
2. Experiment 2 High-Precision IPS Scaling (n = 8, 10, 12, 14; 8 UNSAT/size, parallelized):
   - Eliminates small-sample noise at n=14 (k=4 -> k=8) to pin down exact beta_ODT vs beta_Pencil!
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import statistics
import time
from typing import Any, Dict, List, Tuple

from diamond_bench import Clause, collect_diamond_instances, fit_beta_scaling
from beyond_res_solver import (
    ASTNode,
    BeyondResGenome,
    baseline_res_genome,
    pure_pb_genome,
    pure_res2_genome,
    pure_xor_genome,
    solve_beyond_res,
)
import ips_pencil_exp2 as exp2

OUT_DIR = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "02_logic_and_synthesis", "evo_beyond_resolution")


def _eval_exp1_task(args):
    sname, genome, n, sd, cls = args
    r = solve_beyond_res(n, cls, genome, max_conflicts=150000, timeout_sec=15.0)
    assert r.status == "UNSAT", f"Expected UNSAT for {sname} n={n} sd={sd}, got {r.status}"
    return (
        sname, n, sd,
        r.conflicts, r.total_steps, r.elapsed_ms,
        r.pb_cuts, r.pb_props, r.pb_learnts,
        r.res2_fusions, r.res2_cuts, r.res2_props,
        r.xor_branches, r.gauss_steps,
    )


def _eval_exp2_task(args):
    n, idx, sd, cls = args
    return exp2.analyze_instance(f"Diam{n}_U{sd}", n, cls, seed=900 + idx * 17, run_odt=True)


def main():
    t0 = time.perf_counter()
    print("=" * 90)
    print("TRACK 18 — ASYMPTOTIC FOLLOW-UP (EXP 1: n=36..68 | EXP 2: k=8/size n=8..14)")
    print("=" * 90)

    # ------------------------------------------------------------------------
    # Part 1: Experiment 1 Asymptotic Scaling (n = 36, 44, 52, 60, 68)
    # ------------------------------------------------------------------------
    ns_asymp = [36, 44, 52, 60, 68]
    k_per_n = 10
    print(f"\n[Part 1] Collecting {k_per_n} unseen Diamond-3SAT UNSAT per n in {ns_asymp}...")
    asymp_sets: Dict[int, List[Tuple[int, List[Clause]]]] = {}
    for n in ns_asymp:
        _, unsats = collect_diamond_instances(n, n_sat=0, n_unsat=k_per_n, seed_start=65000 + n * 700)
        asymp_sets[n] = unsats

    # Exact winners from Exp 1 + clean pure operator baselines + shallow Res(XOR) dp=2
    evo_diam_st = BeyondResGenome(
        pair_select_ast=ASTNode("var", "opp"),
        branch_ast=ASTNode("var", "vsids"),
        pb_mode=0, pb_budget=0, pb_div=2,
        res2_mode=1, res2_budget=0,
        xor_mode=0, xor_depth_cap=1, xor_thresh=1.0,
        switch_order=1, phase_rule=1,
    )
    evo_diam_cf = BeyondResGenome(
        pair_select_ast=ASTNode("var", "act"),
        branch_ast=ASTNode("var", "vsids"),
        pb_mode=0, pb_budget=60, pb_div=2,
        res2_mode=2, res2_budget=8,
        xor_mode=0, xor_depth_cap=0, xor_thresh=0.0,
        switch_order=0, phase_rule=0,
    )
    shallow_xor = BeyondResGenome(
        pair_select_ast=ASTNode("var", "ov"),
        branch_ast=ASTNode("+", None, (ASTNode("var", "xor_sym"), ASTNode("var", "c2"))),
        pb_mode=0, pb_budget=0, pb_div=2,
        res2_mode=0, res2_budget=0,
        xor_mode=2, xor_depth_cap=2, xor_thresh=0.5,
        switch_order=0, phase_rule=0,
    )
    solvers = [
        ("CDCL_base", baseline_res_genome()),
        ("Pure_PB_CG", pure_pb_genome()),
        ("Pure_Res2", pure_res2_genome()),
        ("ResXOR_dp2", shallow_xor),
        ("Evo_DiamSt", evo_diam_st),
        ("Evo_DiamCf", evo_diam_cf),
    ]

    tasks = []
    for sname, sg in solvers:
        for n in ns_asymp:
            for sd, cls in asymp_sets[n]:
                tasks.append((sname, sg, n, sd, cls))

    with mp.Pool(processes=8) as pool:
        rows = pool.map(_eval_exp1_task, tasks)

    # Aggregate Part 1
    by_sn: Dict[str, Dict[int, List[tuple]]] = {sn: {n: [] for n in ns_asymp} for sn, _ in solvers}
    for row in rows:
        by_sn[row[0]][row[1]].append(row)

    asymp_summary: Dict[str, Any] = {}
    asymp_fits: Dict[str, Any] = {}
    hdr = f"{'Solver':<12} | " + " | ".join(f"n={n:>2} st(cf)" for n in ns_asymp) + " | beta_st(36..68)     beta_cf(36..68)"
    print("\n" + hdr)
    print("-" * len(hdr))
    for sname, _ in solvers:
        asymp_summary[sname] = {}
        mst_list, mcf_list = [], []
        col_strs = []
        for n in ns_asymp:
            rs = by_sn[sname][n]
            mc = statistics.mean(r[3] for r in rs)
            mst = statistics.mean(r[4] for r in rs)
            mm = statistics.mean(r[5] for r in rs)
            m_pbc = statistics.mean(r[6] for r in rs)
            m_pbp = statistics.mean(r[7] for r in rs)
            m_pbl = statistics.mean(r[8] for r in rs)
            m_r2f = statistics.mean(r[9] for r in rs)
            m_r2c = statistics.mean(r[10] for r in rs)
            m_r2p = statistics.mean(r[11] for r in rs)
            m_xb = statistics.mean(r[12] for r in rs)
            asymp_summary[sname][n] = {
                "mean_conf": mc, "mean_steps": mst, "mean_ms": mm,
                "pb_cuts": m_pbc, "pb_props": m_pbp, "pb_learnts": m_pbl,
                "res2_fusions": m_r2f, "res2_cuts": m_r2c, "res2_props": m_r2p,
                "xor_br": m_xb,
            }
            mst_list.append(mst)
            mcf_list.append(mc)
            col_strs.append(f"{mst:>5.0f}({mc:>5.0f})")
        fst = fit_beta_scaling(ns_asymp, mst_list)
        fcf = fit_beta_scaling(ns_asymp, mcf_list)
        asymp_fits[sname] = {"steps_36_68": fst, "conf_36_68": fcf}
        print(
            f"{sname:<12} | " + " | ".join(col_strs) +
            f" | {fst['beta']:.5f}±{fst['se_beta']:.5f}  {fcf['beta']:.5f}±{fcf['se_beta']:.5f}"
        )

    print("\n[Operator Decay Diagnostics on Diamond-3SAT (n = 36 -> 68)]:")
    for sname in ("Pure_PB_CG", "Pure_Res2", "Evo_DiamCf"):
        parts = []
        for n in ns_asymp:
            d = asymp_summary[sname][n]
            if sname == "Pure_PB_CG":
                parts.append(f"n={n}: cuts={d['pb_cuts']:.1f}, pbL={d['pb_learnts']:.1f}, props={d['pb_props']:.1f}")
            else:
                parts.append(f"n={n}: fus={d['res2_fusions']:.1f}, cuts={d['res2_cuts']:.1f}, props={d['res2_props']:.1f}")
        print(f"  {sname:<11}: " + " | ".join(parts))

    # ------------------------------------------------------------------------
    # Part 2: Experiment 2 High-Precision IPS Scaling (n = 8, 10, 12, 14; k = 8/size)
    # ------------------------------------------------------------------------
    ns_ips = [8, 10, 12, 14]
    k_ips = 8
    print(f"\n[Part 2] High-Precision IPS Pencil Scaling (n={ns_ips}, k={k_ips} Diamond-3SAT UNSAT/size)...")
    ips_tasks = []
    for n in ns_ips:
        _, unsats = collect_diamond_instances(n, n_sat=0, n_unsat=k_ips, seed_start=82000 + n * 300)
        for idx, (sd, cls) in enumerate(unsats):
            ips_tasks.append((n, idx, sd, cls))

    with mp.Pool(processes=8) as pool:
        ips_recs = pool.map(_eval_exp2_task, ips_tasks)

    ips_by_n: Dict[int, List[Dict[str, Any]]] = {n: [] for n in ns_ips}
    for r in ips_recs:
        ips_by_n[int(r["n"])].append(r)

    ips_summary: Dict[int, Dict[str, Any]] = {}
    for n in ns_ips:
        recs = ips_by_n[n]
        def mv(k: str) -> float:
            vs = [float(r[k]) for r in recs if isinstance(r[k], (int, float)) and r[k] >= 0]
            return statistics.mean(vs) if vs else -1.0
        s = {
            "n": n, "m": 4 * n, "count": len(recs),
            "odt_leaves": mv("odt_leaves"),
            "cdcl_conf": mv("cdcl_conf"),
            "pc_d": mv("pc_d"),
            "pc_active_mon": mv("pc_active_mon"),
            "ns_d": mv("ns_d"),
            "ns_g_monomials": mv("ns_g_monomials"),
            "ips_mon_pencil_dim": mv("ips_mon_pencil_dim"),
            "ips_odt_pencil_dim": mv("ips_odt_pencil_dim"),
            "ips_ns_factored_pencil_dim": mv("ips_ns_factored_pencil_dim"),
            "ips_evo_pencil_dim": mv("ips_evo_pencil_dim"),
            "ips_evo_pure_x_dim": mv("ips_evo_pure_x_dim"),
            "ips_evo_tree_ops": mv("ips_evo_tree_ops"),
            "ips_evo_active_clauses": mv("ips_evo_active_clauses"),
            "all_det_verified": all(bool(r["det_verified"]) for r in recs),
        }
        ips_summary[n] = s
        print(
            f"  n={n:2d} (k={len(recs)}): ODT={s['odt_leaves']:>5.2f} | CDCL={s['cdcl_conf']:>4.2f}c | "
            f"PC_d={s['pc_d']:.2f} (mon={s['pc_active_mon']:>6.1f}) | NS_d={s['ns_d']:.2f} (gMon={s['ns_g_monomials']:>6.1f}) | "
            f"Pencil L(x,y): Mon={s['ips_mon_pencil_dim']:>6.1f} | ODT={s['ips_odt_pencil_dim']:>5.1f} | "
            f"NSFac={s['ips_ns_factored_pencil_dim']:>5.1f} | Evo={s['ips_evo_pencil_dim']:>5.1f} "
            f"(pureX={s['ips_evo_pure_x_dim']:>5.1f}, det={s['all_det_verified']})"
        )

    ips_fits: Dict[str, Dict[str, float]] = {}
    print("\n--- High-Precision IPS Exponential Fits (n = 8, 10, 12, 14; k=8/size) ---")
    for label, key in [
        ("ODT_leaves", "odt_leaves"),
        ("CDCL_conf", "cdcl_conf"),
        ("PC_active_mon", "pc_active_mon"),
        ("NS_g_monomials", "ns_g_monomials"),
        ("IPS_Mon_Pencil", "ips_mon_pencil_dim"),
        ("IPS_ODT_Pencil", "ips_odt_pencil_dim"),
        ("IPS_NSFac_Pencil", "ips_ns_factored_pencil_dim"),
        ("IPS_Evo_Pencil", "ips_evo_pencil_dim"),
        ("IPS_Evo_TreeOps", "ips_evo_tree_ops"),
        ("IPS_Evo_PureX", "ips_evo_pure_x_dim"),
    ]:
        ys = [ips_summary[n][key] for n in ns_ips]
        ft = fit_beta_scaling(ns_ips, ys)
        ips_fits[label] = ft
        print(
            f"  {label:<18}: beta = {ft['beta']:.5f} ± {ft['se_beta']:.5f} "
            f"(R2={ft['r2']:.4f}, 2^(2*beta)={2**(2*ft['beta']):.3f}x per +2 vars)"
        )

    out = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "asymp_ns": ns_asymp,
        "asymp_summary": asymp_summary,
        "asymp_fits": asymp_fits,
        "ips_summary_k8": ips_summary,
        "ips_fits_k8": ips_fits,
        "ips_records_k8": ips_by_n,
    }
    out_path = os.path.join(OUT_DIR, "followup_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved followup_results.json in {out['elapsed_sec']} s.")


if __name__ == "__main__":
    main()
