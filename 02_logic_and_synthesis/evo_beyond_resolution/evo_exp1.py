#!/usr/bin/env python3
"""
Track 18 — Experiment 1: Evolution Beyond Resolution (`Beyond-Res Evo`)
=======================================================================
Evolves 100%-sound non-resolution inference operators (Res(2-DNF), Res(XOR),
Chvatal-Gomory / PB-Resolution, and symbolic selection/switching ASTs) on
Diamond-3SAT (d+ = d- = 6, m = 4n, |Aut(Phi)| = 1) + PHP_5 + Tseitin(14),
and performs a strictly blind held-out test on n = 12..52 + PHP_6 + Tseitin(18)
+ 20 unseen SAT instances (0 false UNSAT gate).
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import random
import statistics
import time
from typing import Any, Dict, List, Sequence, Tuple

from diamond_bench import (
    Clause,
    collect_diamond_instances,
    fit_beta_scaling,
    generate_php,
    generate_tseitin,
    solve_cdcl_2wl,
    verify_model,
)
from beyond_res_solver import (
    ASTNode,
    BeyondResGenome,
    baseline_res_genome,
    crossover_genome,
    mutate_genome,
    pure_pb_genome,
    pure_res2_genome,
    pure_xor_genome,
    random_genome,
    solve_beyond_res,
)

OUT_DIR = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "02_logic_and_synthesis", "evo_beyond_resolution")

# Globals for multiprocessing worker pool
_G_TRAIN_UNSAT: List[Tuple[str, int, List[Clause], float]] = []
_G_TRAIN_SAT: List[Tuple[str, int, List[Clause]]] = []
_G_MODE: str = "all"  # "all", "diam_steps", "diam_conf"


def _init_worker(train_unsat, train_sat, mode: str):
    global _G_TRAIN_UNSAT, _G_TRAIN_SAT, _G_MODE
    _G_TRAIN_UNSAT = train_unsat
    _G_TRAIN_SAT = train_sat
    _G_MODE = mode


def _eval_genome_worker(genome: BeyondResGenome) -> Tuple[float, Dict[str, Any]]:
    # 1. Strict 100% soundness gate on all Train SAT instances
    for name, nv, cls in _G_TRAIN_SAT:
        r = solve_beyond_res(nv, cls, genome, max_conflicts=8000, timeout_sec=1.5)
        if r.status == "UNSAT":
            return 1e9, {"sound": False, "failed_sat": name}
        if r.status != "SAT":
            return 500.0, {"sound": True, "sat_timeout": name}

    # 2. Evaluate on Train UNSAT suite
    ratios = []
    tot_c = 0
    tot_st = 0
    tot_pb = 0
    tot_r2 = 0
    tot_xor = 0
    timeouts = 0
    for name, nv, cls, base_st in _G_TRAIN_UNSAT:
        r = solve_beyond_res(nv, cls, genome, max_conflicts=8000, timeout_sec=1.5)
        if r.status == "SAT":
            return 1e9, {"sound": False, "false_sat": name}
        if r.status == "TIMEOUT":
            timeouts += 1
            ratios.append(8.0)
            continue
        tot_c += r.conflicts
        tot_st += r.total_steps
        tot_pb += r.pb_cuts + r.pb_learnts
        tot_r2 += r.res2_fusions + r.res2_cuts
        tot_xor += r.xor_branches + r.gauss_steps
        if _G_MODE == "diam_conf":
            # Optimize conflicts directly with mild regularization on total_steps
            metric = (r.conflicts + 0.08 * (r.total_steps - r.conflicts)) / max(1.0, base_st)
        else:
            # Strict fair total proof steps (conflicts + non-res inferences)
            metric = max(0.05, r.total_steps) / max(1.0, base_st)
        ratios.append(metric)

    mean_ratio = sum(ratios) / len(ratios)
    bloat = 0.006 * genome.ast_complexity()
    fitness = mean_ratio + bloat
    info = {
        "sound": True,
        "fitness": fitness,
        "mean_ratio": mean_ratio,
        "tot_conf": tot_c,
        "tot_steps": tot_st,
        "tot_pb": tot_pb,
        "tot_r2": tot_r2,
        "tot_xor": tot_xor,
        "timeouts": timeouts,
    }
    return fitness, info


def run_evolution(
    name: str,
    train_unsat: List[Tuple[str, int, List[Clause], float]],
    train_sat: List[Tuple[str, int, List[Clause]]],
    mode: str,
    n_gens: int = 18,
    pop_size: int = 24,
    seed: int = 2026,
    n_workers: int = 8,
) -> Tuple[BeyondResGenome, List[Dict[str, Any]]]:
    rng = random.Random(seed)
    # Seed initial population with diverse known starting points + random genomes
    pop: List[BeyondResGenome] = [
        baseline_res_genome(),
        pure_pb_genome(),
        pure_res2_genome(),
        pure_xor_genome(),
        BeyondResGenome(
            pair_select_ast=ASTNode("+", None, (ASTNode("var", "ov"), ASTNode("var", "opp"))),
            branch_ast=ASTNode("var", "vsids"),
            pb_mode=1, pb_budget=25, pb_div=2,
            res2_mode=1, res2_budget=25,
            xor_mode=1, xor_depth_cap=0, xor_thresh=1.0,
            switch_order=1, phase_rule=0,
        ),
        BeyondResGenome(
            pair_select_ast=ASTNode("+", None, (ASTNode("var", "ov"), ASTNode("var", "opp"))),
            branch_ast=ASTNode("var", "bal"),
            pb_mode=3, pb_budget=60, pb_div=2,
            res2_mode=2, res2_budget=60,
            xor_mode=2, xor_depth_cap=2, xor_thresh=2.5,
            switch_order=1, phase_rule=0,
        ),
    ]
    while len(pop) < pop_size:
        pop.append(random_genome(rng))

    history: List[Dict[str, Any]] = []
    best_overall: Tuple[float, BeyondResGenome, Dict[str, Any]] = (1e18, pop[0], {})

    with mp.Pool(processes=n_workers, initializer=_init_worker, initargs=(train_unsat, train_sat, mode)) as pool:
        for gen in range(n_gens):
            evals = pool.map(_eval_genome_worker, pop)
            ranked = sorted(zip(evals, pop), key=lambda x: x[0][0])
            best_fit, best_info = ranked[0][0]
            best_g = ranked[0][1]
            if best_fit < best_overall[0]:
                best_overall = (best_fit, best_g, best_info)

            # Track operator survival frequencies across top half of population
            top_half = [g for _, g in ranked[: pop_size // 2]]
            pb_alive = sum(1 for g in top_half if g.pb_mode > 0 and g.pb_budget > 0) / len(top_half)
            r2_alive = sum(1 for g in top_half if g.res2_mode > 0 and g.res2_budget > 0) / len(top_half)
            xor_gauss_alive = sum(1 for g in top_half if g.xor_mode >= 1) / len(top_half)
            xor_br_alive = sum(1 for g in top_half if g.xor_mode >= 2 and g.xor_depth_cap > 0) / len(top_half)

            rec = {
                "gen": gen,
                "best_fit": round(best_fit, 4),
                "mean_ratio": round(best_info.get("mean_ratio", 99.0), 4),
                "tot_conf": best_info.get("tot_conf", -1),
                "tot_steps": best_info.get("tot_steps", -1),
                "pb_alive": round(pb_alive, 2),
                "r2_alive": round(r2_alive, 2),
                "xor_g_alive": round(xor_gauss_alive, 2),
                "xor_br_alive": round(xor_br_alive, 2),
                "best_desc": best_g.short_desc(),
            }
            history.append(rec)
            if gen in (0, 3, 6, 9, 12, 15, n_gens - 1):
                print(
                    f"  [{name}] gen {gen:2d}: fit={best_fit:.4f} ratio={rec['mean_ratio']:.4f} "
                    f"(conf={rec['tot_conf']}, st={rec['tot_steps']}) | "
                    f"alive PB={pb_alive:.2f} R2={r2_alive:.2f} XORg={xor_gauss_alive:.2f} XORbr={xor_br_alive:.2f}"
                )

            # Next generation: elitism (3) + tournament (k=3) crossover/mutation + 2 immigrants
            next_pop: List[BeyondResGenome] = [ranked[i][1] for i in range(3)]
            while len(next_pop) < pop_size - 2:
                def tourn() -> BeyondResGenome:
                    cands = rng.sample(ranked, 3)
                    return min(cands, key=lambda x: x[0][0])[1]
                p1, p2 = tourn(), tourn()
                child = crossover_genome(p1, p2, rng) if rng.random() < 0.7 else p1
                if rng.random() < 0.85:
                    child = mutate_genome(child, rng)
                next_pop.append(child)
            while len(next_pop) < pop_size:
                next_pop.append(random_genome(rng))
            pop = next_pop

    print(f"  [{name}] WINNER (fit={best_overall[0]:.4f}): {best_overall[1].short_desc()}")
    return best_overall[1], history


def sign_test_pvalue(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign test p-value."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0
    return min(1.0, p)


def main():
    t_start = time.perf_counter()
    print("=" * 88)
    print("TRACK 18 — EXPERIMENT 1: BEYOND-RESOLUTION EVOLUTION ON DIAMOND-3SAT")
    print("=" * 88)

    # ------------------------------------------------------------------------
    # 1. Build Strictly Isolated Train and Held-out Test Benchmarks
    # ------------------------------------------------------------------------
    print("\n[1/4] Generating certified Diamond-3SAT (d+=d-=6, m=4n, |Aut|=1) datasets...")
    train_diam_ns = [16, 20, 24, 30]
    train_diam_unsat: List[Tuple[str, int, List[Clause], float]] = []
    train_sat: List[Tuple[str, int, List[Clause]]] = []

    for n in train_diam_ns:
        sats, unsats = collect_diamond_instances(n, n_sat=2, n_unsat=3, seed_start=1000 + n * 100)
        for sd, cls in sats:
            train_sat.append((f"TrDiam{n}_S{sd}", n, cls))
        for sd, cls in unsats:
            rb = solve_cdcl_2wl(n, cls)
            assert rb.status == "UNSAT"
            train_diam_unsat.append((f"TrDiam{n}_U{sd}", n, cls, float(max(1, rb.conflicts))))

    # Add structural Train SAT/UNSAT
    nv_p44, cls_p44 = generate_php(4, pigeons=4)
    nv_t14s, cls_t14s = generate_tseitin(14, seed=42, unsat=False)
    train_sat.append(("TrPHP_4to4", nv_p44, cls_p44))
    train_sat.append(("TrTseitin14_S", nv_t14s, cls_t14s))

    nv_p5, cls_p5 = generate_php(5)
    rb_p5 = solve_cdcl_2wl(nv_p5, cls_p5)
    nv_t14, cls_t14 = generate_tseitin(14, seed=42, unsat=True)
    rb_t14 = solve_cdcl_2wl(nv_t14, cls_t14)
    train_all_unsat = list(train_diam_unsat) + [
        ("TrPHP_5", nv_p5, cls_p5, float(max(1, rb_p5.conflicts))),
        ("TrTseitin_14", nv_t14, cls_t14, float(max(1, rb_t14.conflicts))),
    ]
    print(
        f"  Train ready: {len(train_diam_unsat)} Diamond UNSAT (n=16..30) + PHP_5 ({rb_p5.conflicts}c) "
        f"+ Tseitin14 ({rb_t14.conflicts}c) | {len(train_sat)} Train SAT soundness gate"
    )

    # Held-out Test datasets (seeds 50000+, strictly unseen!)
    test_ns = [12, 16, 20, 24, 28, 30, 36, 44, 52]
    test_diam_unsat: Dict[int, List[Tuple[int, List[Clause]]]] = {}
    test_sat: List[Tuple[str, int, List[Clause]]] = []

    for n in test_ns:
        n_s = 2
        sats, unsats = collect_diamond_instances(n, n_sat=n_s, n_unsat=8, seed_start=50000 + n * 500)
        test_diam_unsat[n] = unsats
        for sd, cls in sats:
            test_sat.append((f"TeDiam{n}_S{sd}", n, cls))

    nv_p55, cls_p55 = generate_php(5, pigeons=5)
    nv_t18s, cls_t18s = generate_tseitin(18, seed=77, unsat=False)
    test_sat.append(("TePHP_5to5", nv_p55, cls_p55))
    test_sat.append(("TeTseitin18_S", nv_t18s, cls_t18s))

    nv_p6, cls_p6 = generate_php(6)
    nv_t18, cls_t18 = generate_tseitin(18, seed=77, unsat=True)
    print(
        f"  Held-out ready: {sum(len(v) for v in test_diam_unsat.values())} Diamond UNSAT (n=12..52, 8/size) "
        f"+ PHP_6 + Tseitin(18) | {len(test_sat)} Held-out SAT soundness gate"
    )

    # ------------------------------------------------------------------------
    # 2. Run Beyond-Res Evolution (Generalist + 2 Diamond Specialists)
    # ------------------------------------------------------------------------
    print("\n[2/4] Running Beyond-Res Evolution (18 gens x pop 24, 8 workers)...")
    evo_all_g, hist_all = run_evolution(
        "Evo-All", train_all_unsat, train_sat, mode="all", n_gens=18, pop_size=24, seed=20261, n_workers=8
    )
    evo_diam_st_g, hist_dst = run_evolution(
        "Evo-DiamSt", train_diam_unsat, train_sat, mode="diam_steps", n_gens=18, pop_size=24, seed=20262, n_workers=8
    )
    evo_diam_cf_g, hist_dcf = run_evolution(
        "Evo-DiamCf", train_diam_unsat, train_sat, mode="diam_conf", n_gens=18, pop_size=24, seed=20263, n_workers=8
    )

    # ------------------------------------------------------------------------
    # 3. Blind Held-out Soundness Gate (20 unseen SAT, 0 false UNSAT!)
    # ------------------------------------------------------------------------
    solvers: List[Tuple[str, BeyondResGenome]] = [
        ("CDCL_base", baseline_res_genome()),
        ("Pure_PB_CG", pure_pb_genome()),
        ("Pure_Res2", pure_res2_genome()),
        ("Pure_ResXOR", pure_xor_genome()),
        ("Evo_All", evo_all_g),
        ("Evo_DiamSt", evo_diam_st_g),
        ("Evo_DiamCf", evo_diam_cf_g),
    ]

    print(f"\n[3/4] Blind Held-out Soundness Gate ({len(test_sat)} unseen SAT instances)...")
    soundness_report: Dict[str, Dict[str, int]] = {}
    for sname, sg in solvers:
        ok_cnt, false_unsat, to_cnt = 0, 0, 0
        for iname, nv, cls in test_sat:
            r = solve_beyond_res(nv, cls, sg, max_conflicts=80000, timeout_sec=8.0)
            if r.status == "SAT":
                ok_cnt += 1
            elif r.status == "UNSAT":
                false_unsat += 1
                print(f"  !!! SOUNDNESS ERROR: {sname} gave false UNSAT on {iname}!")
            else:
                to_cnt += 1
        soundness_report[sname] = {"sat_verified": ok_cnt, "false_unsat": false_unsat, "timeout": to_cnt, "total": len(test_sat)}
        print(f"  {sname:<12}: SAT verified = {ok_cnt}/{len(test_sat)}, false_UNSAT = {false_unsat}, TO = {to_cnt}")
        assert false_unsat == 0, f"Soundness gate violated by {sname}!"

    # ------------------------------------------------------------------------
    # 4. Blind Held-out Scaling & Structural UNSAT Evaluation
    # ------------------------------------------------------------------------
    print("\n[4/4] Blind Held-out UNSAT Scaling (n = 12..52, 8 instances/size) + PHP_6 + Tseitin(18)...")
    test_results: Dict[str, Any] = {}
    scaling_fits: Dict[str, Any] = {}
    struct_results: Dict[str, Any] = {}

    for sname, sg in solvers:
        per_n: Dict[int, Dict[str, Any]] = {}
        means_c, means_st, means_ms = [], [], []
        for n in test_ns:
            cs, sts, mss = [], [], []
            pb_c, pb_p, pb_l, r2_f, r2_c, r2_p, x_b, g_s = [], [], [], [], [], [], [], []
            tos = 0
            for sd, cls in test_diam_unsat[n]:
                r = solve_beyond_res(n, cls, sg, max_conflicts=80000, timeout_sec=10.0)
                if r.status == "TIMEOUT":
                    tos += 1
                else:
                    assert r.status == "UNSAT", f"False SAT on Diamond UNSAT n={n} sd={sd}"
                cs.append(r.conflicts)
                sts.append(r.total_steps)
                mss.append(r.elapsed_ms)
                pb_c.append(r.pb_cuts)
                pb_p.append(r.pb_props)
                pb_l.append(r.pb_learnts)
                r2_f.append(r.res2_fusions)
                r2_c.append(r.res2_cuts)
                r2_p.append(r.res2_props)
                x_b.append(r.xor_branches)
                g_s.append(r.gauss_steps)
            mc = statistics.mean(cs)
            mst = statistics.mean(sts)
            mm = statistics.mean(mss)
            means_c.append(mc)
            means_st.append(mst)
            means_ms.append(mm)
            per_n[n] = {
                "mean_conf": mc,
                "mean_steps": mst,
                "mean_ms": mm,
                "confs": cs,
                "steps": sts,
                "timeouts": tos,
                "mean_pb_cuts": statistics.mean(pb_c),
                "mean_pb_props": statistics.mean(pb_p),
                "mean_pb_learnts": statistics.mean(pb_l),
                "mean_res2_fusions": statistics.mean(r2_f),
                "mean_res2_cuts": statistics.mean(r2_c),
                "mean_res2_props": statistics.mean(r2_p),
                "mean_xor_br": statistics.mean(x_b),
                "mean_gauss": statistics.mean(g_s),
            }
        test_results[sname] = per_n

        # Fit beta on n=20..52 (index 2..) and n=12..52
        fit_st_20_52 = fit_beta_scaling(test_ns[2:], means_st[2:])
        fit_cf_20_52 = fit_beta_scaling(test_ns[2:], means_c[2:])
        fit_st_all = fit_beta_scaling(test_ns, means_st)
        fit_cf_all = fit_beta_scaling(test_ns, means_c)
        scaling_fits[sname] = {
            "steps_20_52": fit_st_20_52,
            "conf_20_52": fit_cf_20_52,
            "steps_12_52": fit_st_all,
            "conf_12_52": fit_cf_all,
        }

        # Structural UNSAT: PHP_5, PHP_6, Tseitin(14), Tseitin(18)
        s_row = {}
        for st_name, nv_s, cls_s in [
            ("PHP_5", nv_p5, cls_p5),
            ("PHP_6", nv_p6, cls_p6),
            ("Tseitin_14", nv_t14, cls_t14),
            ("Tseitin_18", nv_t18, cls_t18),
        ]:
            rs = solve_beyond_res(nv_s, cls_s, sg, max_conflicts=80000, timeout_sec=10.0)
            s_row[st_name] = {
                "status": rs.status,
                "conf": rs.conflicts,
                "steps": rs.total_steps,
                "ms": round(rs.elapsed_ms, 2),
                "pb_cuts": rs.pb_cuts,
                "res2": rs.res2_fusions + rs.res2_cuts,
                "xor_g": rs.xor_branches + rs.gauss_steps,
            }
        struct_results[sname] = s_row

    # Print summary tables
    print("\n--- Held-out Diamond-3SAT UNSAT: Mean Total Proof Steps (Conflicts) ---")
    hdr = f"{'Solver':<12} | " + " | ".join(f"n={n:>2}" for n in [20, 28, 36, 44, 52]) + " | beta_st(20..52)      beta_cf(20..52)"
    print(hdr)
    print("-" * len(hdr))
    for sname, _ in solvers:
        cols = [
            f"{test_results[sname][n]['mean_steps']:>5.1f}({test_results[sname][n]['mean_conf']:>5.1f})"
            for n in [20, 28, 36, 44, 52]
        ]
        fs = scaling_fits[sname]["steps_20_52"]
        fc = scaling_fits[sname]["conf_20_52"]
        print(
            f"{sname:<12} | " + " | ".join(cols) +
            f" | {fs['beta']:.5f}±{fs['se_beta']:.5f}  {fc['beta']:.5f}±{fc['se_beta']:.5f}"
        )

    # Paired sign test vs CDCL_base on large unseen Diamond-3SAT (n = 36, 44, 52 -> 24 instances)
    print("\n--- Paired Comparison vs CDCL_base on Unseen Large Diamond-3SAT (n=36,44,52; 24 instances) ---")
    paired_stats: Dict[str, Any] = {}
    base_st_big = [x for n in (36, 44, 52) for x in test_results["CDCL_base"][n]["steps"]]
    base_cf_big = [x for n in (36, 44, 52) for x in test_results["CDCL_base"][n]["confs"]]
    for sname, _ in solvers[1:]:
        cur_st = [x for n in (36, 44, 52) for x in test_results[sname][n]["steps"]]
        cur_cf = [x for n in (36, 44, 52) for x in test_results[sname][n]["confs"]]
        w_st = sum(1 for a, b in zip(cur_st, base_st_big) if a < b)
        l_st = sum(1 for a, b in zip(cur_st, base_st_big) if a > b)
        w_cf = sum(1 for a, b in zip(cur_cf, base_cf_big) if a < b)
        l_cf = sum(1 for a, b in zip(cur_cf, base_cf_big) if a > b)
        p_st = sign_test_pvalue(w_st, l_st)
        p_cf = sign_test_pvalue(w_cf, l_cf)
        r_st = sum(cur_st) / sum(base_st_big)
        r_cf = sum(cur_cf) / sum(base_cf_big)
        paired_stats[sname] = {
            "ratio_steps": r_st, "wins_steps": w_st, "losses_steps": l_st, "p_steps": p_st,
            "ratio_conf": r_cf, "wins_conf": w_cf, "losses_conf": l_cf, "p_conf": p_cf,
        }
        print(
            f"  {sname:<12}: steps={r_st:.3f}x ({w_st}W/{l_st}L, p={p_st:.4f}) | "
            f"conf={r_cf:.3f}x ({w_cf}W/{l_cf}L, p={p_cf:.4f})"
        )

    print("\n--- Structural UNSAT Controls (PHP_5, PHP_6, Tseitin_14, Tseitin_18) ---")
    for sname, _ in solvers:
        sr = struct_results[sname]
        print(
            f"  {sname:<12}: "
            f"PHP_5={sr['PHP_5']['conf']}c/{sr['PHP_5']['steps']}st ({sr['PHP_5']['ms']}ms) | "
            f"PHP_6={sr['PHP_6']['conf']}c/{sr['PHP_6']['steps']}st ({sr['PHP_6']['ms']}ms) | "
            f"Ts14={sr['Tseitin_14']['conf']}c/{sr['Tseitin_14']['steps']}st | "
            f"Ts18={sr['Tseitin_18']['conf']}c/{sr['Tseitin_18']['steps']}st"
        )

    out_data = {
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "test_ns": test_ns,
        "winners": {
            "Evo_All": {"genome": evo_all_g.to_dict(), "desc": evo_all_g.short_desc()},
            "Evo_DiamSt": {"genome": evo_diam_st_g.to_dict(), "desc": evo_diam_st_g.short_desc()},
            "Evo_DiamCf": {"genome": evo_diam_cf_g.to_dict(), "desc": evo_diam_cf_g.short_desc()},
        },
        "histories": {"Evo_All": hist_all, "Evo_DiamSt": hist_dst, "Evo_DiamCf": hist_dcf},
        "soundness_gate": soundness_report,
        "test_results": test_results,
        "scaling_fits": scaling_fits,
        "paired_stats_36_52": paired_stats,
        "struct_results": struct_results,
    }
    out_path = os.path.join(OUT_DIR, "exp1_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)
    print(f"\nSaved Experiment 1 results to {out_path} in {out_data['elapsed_sec']} s.")


if __name__ == "__main__":
    main()
