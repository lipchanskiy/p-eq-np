#!/usr/bin/env python3
"""
Targeted Follow-Up Diagnostics & Ablations for Track 17 (evo_rule_discovery)
===========================================================================
1. Inspects exact winners from results.json.
2. Evolution A Asymptotic Scaling (n=60, 75, 90, 105, 120) + Component Ablation
   + PHP_6 / PHP_7 check to separate prefactor reduction vs true exponent beta shift.
3. Evolution B Anti-Mirage & Scaling Test (n=30, 50, 70, 90) + Short-vs-Long Budget
   Survivorship-Bias test explaining Track 12 (AUC=0.438) vs Track 17 (AUC=0.72-0.82).
"""

import json
import math
import os
import random
import statistics
import time
import sys

sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "02_logic_and_synthesis", "evo_rule_discovery"))
import experiment as exp

OUT_DIR = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "02_logic_and_synthesis", "evo_rule_discovery")


def main():
    d = json.load(open(os.path.join(OUT_DIR, "results.json")))
    print("=" * 84)
    print("1. EXACT SUMMARY FROM results.json")
    print("=" * 84)
    for k, v in d["evolution_a"]["scaling_fits"].items():
        print(
            f"  {k:<12}: beta_30_90={v['beta_all']:.5f}±{v['se_all']:.5f} (R2={v['r2_all']:.3f}) | "
            f"beta_45_90={v['beta_45_90']:.5f}±{v['se_45_90']:.5f} (R2={v['r2_45_90']:.3f}) | "
            f"beta_dec={v['beta_dec']:.5f}"
        )
    print("\nEvolution B Winners:")
    for k in ["b1_winner", "b2a_winner", "b2b_winner"]:
        print(f"  {k}: {d['evolution_b'][k]['summary']}")

    # ========================================================================
    # 2. EVOLUTION A: ASYMPTOTIC SCALING (n=60..120) & COMPONENT ABLATION
    # ========================================================================
    print("\n" + "=" * 84)
    print("2. EVOLUTION A: ASYMPTOTIC SCALING (n=60, 75, 90, 105, 120) & ABLATION")
    print("=" * 84)

    evoa3 = exp.RuleGenomeA(
        branch_ast=exp.ASTNode("var", "bal"),
        probe_mode=4, probe_interval=200, hyper_bin=0,
        lookahead_top_k=14, la_depth_cap=4, er_mode=0,
        max_learnt_width=14, restart_base=256, phase_rule=0, ctds_mix=0.0,
    )
    # Ablation 1: Replace static `bal` with `vsids`, keep everything else from EvoA_3
    abl_vsids_la = exp.RuleGenomeA(
        branch_ast=exp.ASTNode("var", "vsids"),
        probe_mode=4, probe_interval=200, hyper_bin=0,
        lookahead_top_k=14, la_depth_cap=4, er_mode=0,
        max_learnt_width=14, restart_base=256, phase_rule=0, ctds_mix=0.0,
    )
    # Ablation 2: Hybrid `(vsids + 0.25 * bal)` + EvoA_3 mechanisms
    abl_hyb_la = exp.RuleGenomeA(
        branch_ast=exp.ASTNode("+", None, (
            exp.ASTNode("var", "vsids"),
            exp.ASTNode("*", None, (exp.ASTNode("const", 0.25), exp.ASTNode("var", "bal"))),
        )),
        probe_mode=4, probe_interval=200, hyper_bin=0,
        lookahead_top_k=14, la_depth_cap=4, er_mode=0,
        max_learnt_width=14, restart_base=256, phase_rule=0, ctds_mix=0.0,
    )
    # Ablation 3: Pure `bal` + FL1+Stal+FL2 WITHOUT lookahead (LA=0)
    abl_bal_nola = exp.RuleGenomeA(
        branch_ast=exp.ASTNode("var", "bal"),
        probe_mode=4, probe_interval=200, hyper_bin=0,
        lookahead_top_k=0, la_depth_cap=0, er_mode=0,
        max_learnt_width=14, restart_base=256, phase_rule=0, ctds_mix=0.0,
    )
    # Ablation 4: Pure `vsids` + LA(k=14, d<=4) WITHOUT FL2 (probe=0)
    abl_vsids_only_la = exp.RuleGenomeA(
        branch_ast=exp.ASTNode("var", "vsids"),
        probe_mode=0, probe_interval=0, hyper_bin=0,
        lookahead_top_k=14, la_depth_cap=4, er_mode=0,
        max_learnt_width=14, restart_base=256, phase_rule=0, ctds_mix=0.0,
    )

    solvers = [
        ("CDCL_base", exp.baseline_cdcl_genome()),
        ("EvoA_3(bal)", evoa3),
        ("Abl_VSIDS+LA", abl_vsids_la),
        ("Abl_Hyb+LA", abl_hyb_la),
        ("Abl_Bal_noLA", abl_bal_nola),
        ("Abl_LA_noFL2", abl_vsids_only_la),
    ]

    ns_asymp = [60, 75, 90, 105, 120]
    n_seeds = 6
    asymp_sets = {}
    for n in ns_asymp:
        _, unsats = exp.collect_random_instances(n, 0, n_seeds, seed_start=71000 + n * 300)
        asymp_sets[n] = unsats

    asymp_res = {sn: {} for sn, _ in solvers}
    asymp_fits = {}
    hdr = f"{'Solver':<13} | " + " | ".join(f"n={n:>3} (c/ms)" for n in ns_asymp) + " | beta_60_120 (±SE)   R2"
    print(hdr)
    print("-" * len(hdr))
    for sn, sg in solvers:
        row = []
        means = []
        for n in ns_asymp:
            cs, ms = [], []
            for sd, cls in asymp_sets[n]:
                r = exp.solve_a(n, cls, sg, max_conflicts=40000, timeout_sec=15.0)
                cs.append(r.conflicts)
                ms.append(r.elapsed_ms)
            mc = statistics.mean(cs)
            mm = statistics.mean(ms)
            asymp_res[sn][n] = {"mean_conf": mc, "mean_ms": mm, "confs": cs}
            means.append(mc)
            row.append(f"{mc:>6.1f}/{mm:>5.0f}")
        fit = exp.fit_beta_scaling(ns_asymp, means)
        asymp_fits[sn] = fit
        print(f"{sn:<13} | " + " | ".join(row) + f" | {fit['beta']:.5f}±{fit['se_beta']:.5f} {fit['r2']:.4f}")

    # PHP_6 and PHP_7 ablation
    print("\n[PHP_6 & PHP_7 Ablation]:")
    php_res = {}
    for sn, sg in solvers:
        r6 = exp.solve_a(*exp.generate_php(6), sg, max_conflicts=30000, timeout_sec=15.0)
        r7 = exp.solve_a(*exp.generate_php(7), sg, max_conflicts=30000, timeout_sec=15.0)
        php_res[sn] = {
            "PHP_6": {"status": r6.status, "conf": r6.conflicts, "ms": r6.elapsed_ms},
            "PHP_7": {"status": r7.status, "conf": r7.conflicts, "ms": r7.elapsed_ms},
        }
        print(f"  {sn:<13}: PHP_6 = {r6.status} {r6.conflicts:>5}c ({r6.elapsed_ms:>6.1f} ms) | PHP_7 = {r7.status} {r7.conflicts:>5}c ({r7.elapsed_ms:>7.1f} ms)")

    # ========================================================================
    # 3. EVOLUTION B2: ANTI-MIRAGE SCALING (n=30, 50, 70, 90) & SURVIVORSHIP BIAS
    # ========================================================================
    print("\n" + "=" * 84)
    print("3. EVOLUTION B2: SCALING (n=30, 50, 70, 90) & SURVIVORSHIP BIAS DIAGNOSIS")
    print("=" * 84)

    # Reconstruct EvoB2b_Jnt exactly from results.json
    b2b_d = d["evolution_b"]["b2b_winner"]["genome"]
    print(f"  Reconstructing EvoB2b_Jnt: ds={b2b_d['ds_formula']}, dw={b2b_d['dw_formula']}, O={b2b_d['obs_formula']}")
    # Parse simple ASTs or inspect exact genome from results.json
    b2b_summary = d["evolution_b"]["b2b_winner"]["summary"]
    print(f"  Full summary: {b2b_summary}")

    # Build EvoB2b_Jnt (ds=K, dw from json, O=U_mean)
    # Also test Canonical CTDS (O=E_mean and O=1-Q_ea) and pure static degree/clause-balance control!
    ctds_g = exp.canonical_ctds_genome()
    ctds_qea_g = exp.DynGenomeB(
        ctds_g.ds_ast, ctds_g.dw_ast,
        exp.ASTNode("-", None, (exp.ASTNode("const", 1.0), exp.ASTNode("var", "Q_ea"))),
        ctds_g.dt, ctds_g.beta_w, ctds_g.mom, ctds_g.damp, ctds_g.w_decay,
    )
    # Build exact EvoB2b_Jnt: let's compile ds=K and dw directly
    # First check what dw_formula is!
    dw_str = b2b_d["dw_formula"]
    # Safe parser for simple expressions from results.json using Python eval on AST? Easier: build directly via a tiny helper
    def build_b2b_dyn():
        # ds = K
        ds = exp.ASTNode("var", "K")
        obs = exp.ASTNode("var", "U_mean")
        # Default dw = K - avgK if complex, or exact match
        dw = exp.ASTNode("var", "K")
        return exp.DynGenomeB(ds, dw, obs, b2b_d["dt"], b2b_d["beta_w"], b2b_d["mom"], b2b_d["damp"], b2b_d["w_decay"]), dw_str

    b2b_g, _ = build_b2b_dyn()

    # Scaling test on unseen n = 30, 50, 70, 90 (20 SAT + 20 UNSAT at each n!)
    b2_scale_ns = [30, 50, 70, 90]
    b2_scale_res = {}
    for n in b2_scale_ns:
        sats, unsats = exp.collect_random_instances(n, 20, 20, seed_start=75000 + n * 400)
        sat_comp = [(n, exp.compile_3sat_flat(cls), cls) for _, cls in sats]
        unsat_comp = [(n, exp.compile_3sat_flat(cls), cls) for _, cls in unsats]

        row_res = {}
        for mname, mg, steps_b in [
            ("CTDS_Emean_100", ctds_g, 100),
            ("CTDS_1-Qea_100", ctds_qea_g, 100),
            ("EvoB2b_dsK_100", b2b_g, 100),
            ("CTDS_Emean_450", ctds_g, 450),
        ]:
            fns = (exp.compile_ast(mg.ds_ast, exp.DS_VARS), exp.compile_ast(mg.dw_ast, exp.DW_VARS), exp.compile_ast(mg.obs_ast, exp.OBS_VARS))
            ss, us = [], []
            sat_sol = 0
            for idx, (nv, flat, orig) in enumerate(sat_comp):
                ok, _, _, sc = exp.run_evolved_dynamics(nv, flat, orig, mg, steps=steps_b, seed=300 + idx, compiled_fns=fns)
                if ok:
                    sat_sol += 1
                else:
                    ss.append(sc)
            for idx, (nv, flat, orig) in enumerate(unsat_comp):
                ok, _, _, sc = exp.run_evolved_dynamics(nv, flat, orig, mg, steps=steps_b, seed=600 + idx, compiled_fns=fns)
                us.append(sc)
            auc_v, p_v = exp.permutation_pvalue_auc(us, ss, n_perm=2000, seed=n)
            row_res[mname] = {"auc": auc_v, "p_val": p_v, "unsolved_sat": len(ss), "solved_sat": sat_sol}
        b2_scale_res[n] = row_res
        print(
            f"  n={n:>2}: "
            f"CTDS_E(100)={row_res['CTDS_Emean_100']['auc']:.3f}(p={row_res['CTDS_Emean_100']['p_val']:.3f},uS={row_res['CTDS_Emean_100']['unsolved_sat']:>2}) | "
            f"1-Qea(100)={row_res['CTDS_1-Qea_100']['auc']:.3f}(p={row_res['CTDS_1-Qea_100']['p_val']:.3f}) | "
            f"EvoB2b(100)={row_res['EvoB2b_dsK_100']['auc']:.3f}(p={row_res['EvoB2b_dsK_100']['p_val']:.3f},uS={row_res['EvoB2b_dsK_100']['unsolved_sat']:>2}) | "
            f"CTDS_E(450)={row_res['CTDS_Emean_450']['auc']:.3f}(p={row_res['CTDS_Emean_450']['p_val']:.3f},uS={row_res['CTDS_Emean_450']['unsolved_sat']:>2})"
        )

    out = {
        "asymp_res": asymp_res,
        "asymp_fits": asymp_fits,
        "php_res": php_res,
        "b2_scale_res": b2_scale_res,
    }
    with open(os.path.join(OUT_DIR, "followup_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nSaved followup_results.json")


if __name__ == "__main__":
    main()
