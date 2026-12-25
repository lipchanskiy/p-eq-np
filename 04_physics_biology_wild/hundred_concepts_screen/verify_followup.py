#!/usr/bin/env python3
"""
Track 23 Follow-up Verification (`verify_followup.py`):
  1. League 3 Simpson's Paradox Check: exact fixed-n ROC-AUC at n=35 and n=45 separately
     (removing differential SAT-solve-rate confounding across n!).
  2. Step 3A Extended Scaling Check: n=40, 52, 64, 72 on unseen Diamond-3SAT UNSAT
     for CDCL_Baseline, M08, M12, M07, Mix_AB, Mix_AC, Mix_ABC.
  3. Step 3B Tight-Budget SAT Synergy Stress Test (steps=150 / flips=1500) on 40 unseen
     Diamond-3SAT SAT (n=35, 45) comparing WalkSAT, EvoB1_Dyn, Top-4 concepts & cocktails.
  4. Structured Bonus (PHP_6 & PHP_7): testing M05_FabryPerotPhase + M11_RedQueenCoev + M04!
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Tuple

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, OUT_DIR)
import experiment as E
import diamond_bench as db


def _worker_l3_fixed_n(args):
    concept, n_val, sats, unsats = args
    u_sat, u_unsat = [], []
    solved = 0
    for idx, (sd, cls) in enumerate(sats):
        flat = E.compile_3sat_flat(cls)
        ok, _, _, obs = E.run_concept_sat(concept, n_val, flat, cls, steps=100, seed=5000 + n_val * 10 + idx)
        if ok:
            solved += 1
        else:
            u_sat.append(obs)
    for idx, (sd, cls) in enumerate(unsats):
        flat = E.compile_3sat_flat(cls)
        ok, _, _, obs = E.run_concept_sat(concept, n_val, flat, cls, steps=100, seed=7000 + n_val * 10 + idx)
        assert not ok
        u_unsat.append(obs)
    auc, pval = E.permutation_pvalue_auc(u_unsat, u_sat, n_perm=2000, seed=9100 + n_val)
    return concept, n_val, {"solved": solved, "uS": len(u_sat), "U": len(u_unsat), "auc": auc, "p": pval}


def _worker_cdcl_n72(args):
    label, mods, insts = args
    cs, mss = [], []
    for sd, cls in insts:
        r = E.solve_cdcl_modulated(72, cls, mods, max_conflicts=200000, timeout_sec=30.0)
        assert r.status == "UNSAT"
        cs.append(r.conflicts)
        mss.append(r.elapsed_ms)
    return label, {"mean_c": statistics.mean(cs), "mean_ms": statistics.mean(mss), "confs": cs}


def _worker_sat_tight(args):
    label, combo, insts = args
    solved_35 = solved_45 = 0
    ms_sum = 0.0
    for idx, (n, sd, cls) in enumerate(insts):
        flat = E.compile_3sat_flat(cls)
        if label == "WalkSAT":
            ok, _, ms, _ = E.run_walksat_baseline(n, cls, max_flips=1500, seed=8000 + idx)
        elif label == "EvoB1_Dyn":
            ok, _, ms, _ = E.run_evob1_dyn_baseline(n, flat, cls, steps=150, seed=8000 + idx)
        elif len(combo) == 1:
            ok, _, ms, _ = E.run_concept_sat(combo[0], n, flat, cls, steps=150, seed=8000 + idx)
        else:
            ok, _, ms = E.run_sat_cocktail(combo, n, flat, cls, steps=150, seed=8000 + idx)
        if ok:
            if n == 35:
                solved_35 += 1
            else:
                solved_45 += 1
        ms_sum += ms
    return label, {"n35": solved_35, "n45": solved_45, "tot": solved_35 + solved_45, "avg_ms": ms_sum / len(insts)}


def _worker_php(args):
    label, mods, php6, php7 = args
    r6 = E.solve_cdcl_modulated(php6[0], php6[1], mods, max_conflicts=100000, timeout_sec=20.0)
    assert r6.status == "UNSAT"
    r7 = E.solve_cdcl_modulated(php7[0], php7[1], mods, max_conflicts=100000, timeout_sec=20.0)
    assert r7.status == "UNSAT"
    return label, {"php6_c": r6.conflicts, "php6_ms": r6.elapsed_ms, "php7_c": r7.conflicts, "php7_ms": r7.elapsed_ms}


def main():
    t0 = time.perf_counter()
    with open(os.path.join(OUT_DIR, "results.json"), "r", encoding="utf-8") as f:
        prev = json.load(f)

    n_workers = min(8, os.cpu_count() or 4)
    with mp.Pool(processes=n_workers) as pool:
        # 1. Fixed-n League 3 Simpson's Paradox check
        print("=" * 90, flush=True)
        print("[1/4] LEAGUE 3 FIXED-n SIMPSON'S PARADOX CHECK (n=35 and n=45 SEPARATELY!)", flush=True)
        print("=" * 90, flush=True)
        s35, u35 = E.collect_diamond_parallel(pool, 35, 25, 25, 310000 + 35 * 1000)
        s45, u45 = E.collect_diamond_parallel(pool, 45, 25, 25, 310000 + 45 * 1000)
        jobs_l3 = []
        for cid in E.CONCEPT_IDS:
            jobs_l3.append((cid, 35, s35, u35))
            jobs_l3.append((cid, 45, s45, u45))
        l3_raw = pool.map(_worker_l3_fixed_n, jobs_l3)
        l3_fixed: Dict[str, Dict[int, Any]] = {cid: {} for cid in E.CONCEPT_IDS}
        for cid, nv, info in l3_raw:
            l3_fixed[cid][nv] = info

        print(f"{'Concept':<26} | {'Pooled AUC':>10} | {'n=35 AUC (uS, p)':>22} | {'n=45 AUC (uS, p)':>22}", flush=True)
        print("-" * 88, flush=True)
        for cid in E.CONCEPT_IDS:
            p_auc = prev["league3"][cid]["auc"]
            d35 = l3_fixed[cid][35]
            d45 = l3_fixed[cid][45]
            print(f"{cid:<26} | {p_auc:>10.4f} | {d35['auc']:.4f} (uS={d35['uS']:>2}, p={d35['p']:.3f}) | "
                  f"{d45['auc']:.4f} (uS={d45['uS']:>2}, p={d45['p']:.3f})", flush=True)

        # 2. Step 3A extended scaling at n=72 (8 unseen Diamond-3SAT UNSAT instances)
        print("\n" + "=" * 90, flush=True)
        print("[2/4] STEP 3A EXTENDED SCALING: n=40, 52, 64, 72 (8 unseen Diamond-3SAT UNSAT at n=72)", flush=True)
        print("=" * 90, flush=True)
        _, u72 = E.collect_diamond_parallel(pool, 72, 0, 8, 510000 + 72 * 1000)
        A, B_c, C = prev["meta"]["top3_cdcl"]
        cdcl_cfgs = [
            ("CDCL_Baseline", set()),
            (f"Single_A ({A})", {A}),
            (f"Single_B ({B_c})", {B_c}),
            (f"Single_C ({C})", {C}),
            (f"Mix_AB ({A[:3]}+{B_c[:3]})", {A, B_c}),
            (f"Mix_AC ({A[:3]}+{C[:3]})", {A, C}),
            (f"Mix_BC ({B_c[:3]}+{C[:3]})", {B_c, C}),
            (f"Mix_ABC ({A[:3]}+{B_c[:3]}+{C[:3]})", {A, B_c, C}),
        ]
        n72_res = dict(pool.map(_worker_cdcl_n72, [(lbl, mset, u72) for lbl, mset in cdcl_cfgs]))
        print(f"{'Configuration':<34} | {'n=40':>6} | {'n=52':>6} | {'n=64':>6} | {'n=72':>6} | {'beta(40..72) +/- SE':>21} | {'n=72 ms':>8}", flush=True)
        print("-" * 105, flush=True)
        ext_scaling = {}
        for lbl, _ in cdcl_cfgs:
            p_rec = prev["step3_cdcl"][lbl]["per_n"]
            c40, c52, c64 = p_rec["40"]["mean_c"], p_rec["52"]["mean_c"], p_rec["64"]["mean_c"]
            c72 = n72_res[lbl]["mean_c"]
            m72 = n72_res[lbl]["mean_ms"]
            fit4 = db.fit_beta_scaling([40, 52, 64, 72], [c40, c52, c64, c72])
            ext_scaling[lbl] = {"c40": c40, "c52": c52, "c64": c64, "c72": c72, "m72": m72, "fit4": fit4}
            print(f"{lbl:<34} | {c40:>6.1f} | {c52:>6.1f} | {c64:>6.1f} | {c72:>6.1f} | "
                  f"{fit4['beta']:.4f} +/- {fit4['se_beta']:.4f} (R2={fit4['r2']:.3f}) | {m72:>7.1f}", flush=True)

        # 3. Tight-budget SAT synergy stress test (steps=150 / flips=1500) on 40 unseen Diamond-3SAT SAT
        print("\n" + "=" * 90, flush=True)
        print("[3/4] STEP 3B TIGHT-BUDGET SAT SYNERGY TEST (steps=150 / flips=1500, 40 unseen Diamond-SAT)", flush=True)
        print("=" * 90, flush=True)
        ts35, _ = E.collect_diamond_parallel(pool, 35, 20, 0, 610000)
        ts45, _ = E.collect_diamond_parallel(pool, 45, 20, 0, 620000)
        tight_insts = [(35, sd, c) for sd, c in ts35] + [(45, sd, c) for sd, c in ts45]
        sat_cfgs = [
            ("WalkSAT", ("WalkSAT",)),
            ("EvoB1_Dyn", ("EvoB1_Dyn",)),
            ("M04_RefractoryApoptosis", ("M04_RefractoryApoptosis",)),
            ("M06_ParametricResonance", ("M06_ParametricResonance",)),
            ("M15_CuckooConflict", ("M15_CuckooConflict",)),
            ("M11_RedQueenCoev", ("M11_RedQueenCoev",)),
            ("Mix_M04+M06", ("M04_RefractoryApoptosis", "M06_ParametricResonance")),
            ("Mix_M04+M15", ("M04_RefractoryApoptosis", "M15_CuckooConflict")),
            ("Mix_M06+M15", ("M06_ParametricResonance", "M15_CuckooConflict")),
            ("Mix_M04+M06+M15", ("M04_RefractoryApoptosis", "M06_ParametricResonance", "M15_CuckooConflict")),
            ("Mix_M04+EvoB1", ("M04_RefractoryApoptosis", "EvoB1_Dyn")),
            ("Mix_M06+EvoB1", ("M06_ParametricResonance", "EvoB1_Dyn")),
            ("Mix_M15+EvoB1", ("M15_CuckooConflict", "EvoB1_Dyn")),
        ]
        tight_res = dict(pool.map(_worker_sat_tight, [(lbl, cmb, tight_insts) for lbl, cmb in sat_cfgs]))
        print(f"{'Configuration':<28} | {'n=35 (20)':>9} | {'n=45 (20)':>9} | {'Total (40)':>12} | {'Avg ms':>8}", flush=True)
        print("-" * 76, flush=True)
        for lbl, _ in sat_cfgs:
            r = tight_res[lbl]
            print(f"{lbl:<28} | {r['n35']:>2}/20     | {r['n45']:>2}/20     | {r['tot']:>2}/40 ({100*r['tot']/40:>5.1f}%) | {r['avg_ms']:>7.2f}", flush=True)

        # 4. Structured Bonus: PHP_6 & PHP_7 mixing of M05_FabryPerotPhase + M11_RedQueenCoev + M04
        print("\n" + "=" * 90, flush=True)
        print("[4/4] STRUCTURED BONUS: PHP_6 & PHP_7 (M05_FabryPerotPhase + M11_RedQueenCoev + M04)", flush=True)
        print("=" * 90, flush=True)
        php6 = db.generate_php(6)
        php7 = db.generate_php(7)
        php_cfgs = [
            ("CDCL_Baseline", set()),
            ("M05_FabryPerotPhase", {"M05_FabryPerotPhase"}),
            ("M11_RedQueenCoev", {"M11_RedQueenCoev"}),
            ("M04_RefractoryApoptosis", {"M04_RefractoryApoptosis"}),
            ("Mix_M05+M11", {"M05_FabryPerotPhase", "M11_RedQueenCoev"}),
            ("Mix_M05+M04", {"M05_FabryPerotPhase", "M04_RefractoryApoptosis"}),
            ("Mix_M05+M11+M04", {"M05_FabryPerotPhase", "M11_RedQueenCoev", "M04_RefractoryApoptosis"}),
        ]
        php_res = dict(pool.map(_worker_php, [(lbl, mset, php6, php7) for lbl, mset in php_cfgs]))
        print(f"{'Configuration':<28} | {'PHP_6 c / ms':>16} | {'PHP_7 c / ms':>18}", flush=True)
        print("-" * 70, flush=True)
        for lbl, _ in php_cfgs:
            r = php_res[lbl]
            print(f"{lbl:<28} | {r['php6_c']:>5d} / {r['php6_ms']:>6.1f}ms | {r['php7_c']:>6d} / {r['php7_ms']:>7.1f}ms", flush=True)

    payload = {
        "elapsed_sec": time.perf_counter() - t0,
        "l3_fixed_n": {cid: {str(k): v for k, v in d.items()} for cid, d in l3_fixed.items()},
        "ext_scaling_n72": ext_scaling,
        "tight_sat_synergy": tight_res,
        "php_bonus": php_res,
    }
    with open(os.path.join(OUT_DIR, "followup_results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nFollow-up verification finished in {time.perf_counter()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
