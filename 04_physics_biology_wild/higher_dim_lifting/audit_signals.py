#!/usr/bin/env python3
"""
Track 26 Strict Out-of-Sample Anti-Mirage Audit (`audit_signals.py`):
Tests the 3 borderline p<0.05 candidates from experiment.py on FRESH independent seeds (N=24 vs 24):
  1. Exp 2C `C-Re ||y||_2` on Diamond n=35 (strictly excluding instances solved by C-Re itself!)
  2. Exp 3 `CTDS eff_rank` on Diamond n=40 (N=24 strictly unsolved SAT vs 24 UNSAT)
  3. Exp 3 `M04 mean_top10 & pred_err` on Diamond n=30 & n=40 (N=24 strictly unsolved SAT vs 24 UNSAT)
"""
from __future__ import annotations
import os

import json
import math
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "04_physics_biology_wild", "higher_dim_lifting"))
sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "02_logic_and_synthesis", "evo_beyond_resolution"))
import diamond_bench as db
import experiment as exp


def solve_complex_ghost_gd_checked(n, clauses, mode="re", mu=0.02, steps=300, restarts=2, seed=42):
    rng = random.Random(seed)
    flat = exp.flatten_clauses(clauses)
    best = None
    any_solved = False
    for _ in range(restarts):
        z = [complex(rng.uniform(0.1, 0.9), rng.uniform(-0.5, 0.5)) for _ in range(n)]
        vel = [0j] * n
        for st in range(steps):
            e_cl, e_b, g = exp.eval_complex_ghost_obj(z, flat, mu, mode=mode)
            gn = math.sqrt(sum(gi.real * gi.real + gi.imag * gi.imag for gi in g))
            lr = (0.25 * (0.5 * (1.0 + math.cos(math.pi * st / steps))) + 0.01) / (1.0 + 0.35 * gn)
            for i in range(n):
                vel[i] = 0.78 * vel[i] - lr * g[i]
                z[i] += vel[i]
                if abs(z[i]) > 3.5:
                    z[i] *= 3.5 / abs(z[i])
        bits = [1 if zi.real >= 0.5 else 0 for zi in z]
        uc = exp.count_unsat_bool(flat, bits)
        if uc == 0:
            any_solved = True
        e_cl, e_b, _ = exp.eval_complex_ghost_obj(z, flat, mu, mode=mode)
        ynorm = math.sqrt(sum(zi.imag * zi.imag for zi in z))
        tot = e_cl + mu * e_b
        if best is None or tot < best["e_tot"]:
            best = {"e_cl": e_cl, "e_bool": e_b, "e_tot": tot, "ynorm": ynorm, "unsat_bool": uc}
    best["any_solved"] = any_solved
    return best


def main():
    t0 = time.perf_counter()
    out = {}
    print("=" * 84)
    print("TRACK 26 STRICT OUT-OF-SAMPLE ANTI-MIRAGE AUDIT (FRESH SEEDS, N=24 vs 24)")
    print("=" * 84, flush=True)

    # 1. Audit C-Re ||y||_2 on fresh Diamond n=35
    print("\n[Audit 1] C-Re ||y||_2 on fresh Diamond n=35 (24 SAT + 24 UNSAT)...", flush=True)
    s35, u35 = exp.collect_diamond_fast(35, n_sat=24, n_unsat=24, seed_start=510000)
    cre_s = [solve_complex_ghost_gd_checked(35, cl, mode="re", mu=0.02, steps=300, restarts=2, seed=sd * 3 + 11) for sd, cl in s35]
    cre_u = [solve_complex_ghost_gd_checked(35, cl, mode="re", mu=0.02, steps=300, restarts=2, seed=sd * 3 + 11) for sd, cl in u35]

    solved_by_cre = sum(1 for x in cre_s if x["any_solved"] or x["unsat_bool"] == 0)
    all_ys = [x["ynorm"] for x in cre_s]
    all_yu = [x["ynorm"] for x in cre_u]
    auc_all, p_all = exp.mann_whitney_auc(all_ys, all_yu, seed=111)

    unsol_ys = [x["ynorm"] for x in cre_s if not x["any_solved"] and x["unsat_bool"] > 0]
    auc_unsol, p_unsol = exp.mann_whitney_auc(unsol_ys, all_yu, seed=222)
    unsol_ecl_s = [x["e_cl"] for x in cre_s if not x["any_solved"] and x["unsat_bool"] > 0]
    all_ecl_u = [x["e_cl"] for x in cre_u]
    auc_ecl, p_ecl = exp.mann_whitney_auc(unsol_ecl_s, all_ecl_u, seed=333)

    print(f"  SAT solved by C-Re itself: {solved_by_cre}/24 (mean ||y|| solved={statistics.mean([x['ynorm'] for x in cre_s if x['any_solved'] or x['unsat_bool']==0]) if solved_by_cre else 0.0:.4f})")
    print(f"  ALL (24 vs 24): ||y|| SAT={statistics.mean(all_ys):.4f} vs UNSAT={statistics.mean(all_yu):.4f} | AUC={auc_all:.3f} (p={p_all:.4f})")
    print(f"  STRICTLY UNSOLVED by C-Re ({len(unsol_ys)} vs 24): ||y|| SAT={statistics.mean(unsol_ys):.4f} vs UNSAT={statistics.mean(all_yu):.4f} | AUC={auc_unsol:.3f} (p={p_unsol:.4f})")
    print(f"  STRICTLY UNSOLVED by C-Re ({len(unsol_ys)} vs 24): E_cl  SAT={statistics.mean(unsol_ecl_s):.5f} vs UNSAT={statistics.mean(all_ecl_u):.5f} | AUC={auc_ecl:.3f} (p={p_ecl:.4f})", flush=True)
    out["audit_cre_n35"] = {
        "solved_by_cre": solved_by_cre, "n_unsolved_sat": len(unsol_ys),
        "auc_all_y": auc_all, "p_all_y": p_all,
        "auc_unsol_y": auc_unsol, "p_unsol_y": p_unsol,
        "auc_unsol_ecl": auc_ecl, "p_unsol_ecl": p_ecl,
    }

    # 2. Audit CTDS Koopman eff_rank & spectrum on fresh Diamond n=40 (N=22 vs 22 strictly unsolved)
    print("\n[Audit 2] CTDS Koopman (D=160) on fresh Diamond n=40 (22 strictly unsolved SAT vs 22 UNSAT)...", flush=True)
    ctds_s, ctds_u = [], []
    sd = 620000
    while len(ctds_s) < 22:
        res = db.generate_diamond_3sat(40, sd, d=6, require_trivial_aut=False)
        cur = sd
        sd += 1
        if res is None:
            continue
        nv, cl = res
        if db.solve_cdcl_2wl(nv, cl, max_conflicts=200000, timeout_sec=10.0).status != "SAT":
            continue
        if not db.has_trivial_automorphism(nv, cl):
            continue
        tr = exp.run_ctds_with_trajectory(nv, cl, steps=110, seed=cur * 19 + 3)
        if not tr["solved"]:
            psi = exp.build_koopman_observables(tr["traj"], nv, exp.flatten_clauses(cl), lift_4n=True)
            ctds_s.append(exp.compute_edmd_koopman_features(psi, t_burn=22, L_train=60, L_test=20, rank_r=20, ridge=1e-3))

    sd = 720000
    while len(ctds_u) < 22:
        res = db.generate_diamond_3sat(40, sd, d=6, require_trivial_aut=False)
        cur = sd
        sd += 1
        if res is None:
            continue
        nv, cl = res
        if db.solve_cdcl_2wl(nv, cl, max_conflicts=200000, timeout_sec=10.0).status != "UNSAT":
            continue
        if not db.has_trivial_automorphism(nv, cl):
            continue
        tr = exp.run_ctds_with_trajectory(nv, cl, steps=110, seed=cur * 19 + 3)
        assert not tr["solved"]
        psi = exp.build_koopman_observables(tr["traj"], nv, exp.flatten_clauses(cl), lift_4n=True)
        ctds_u.append(exp.compute_edmd_koopman_features(psi, t_burn=22, L_train=60, L_test=20, rank_r=20, ridge=1e-3))

    out["audit_ctds_n40"] = {}
    for fn in ["rho1", "gap", "mean_top10", "spec_std", "pred_err", "eff_rank"]:
        vs = [x[fn] for x in ctds_s]
        vu = [x[fn] for x in ctds_u]
        auc, pv = exp.mann_whitney_auc(vs, vu, seed=400 + len(fn))
        out["audit_ctds_n40"][fn] = {"sat": statistics.mean(vs), "unsat": statistics.mean(vu), "auc": auc, "p": pv}
        print(f"  CTDS n=40 {fn:<11s}: UnsolSAT={statistics.mean(vs):.4f} vs UNSAT={statistics.mean(vu):.4f} | AUC={auc:.3f} (p={pv:.4f})", flush=True)

    # 3. Audit M04 Koopman on fresh Diamond n=30 (24 strictly unsolved SAT vs 24 UNSAT)
    print("\n[Audit 3] M04 Koopman (D=120) on fresh Diamond n=30 (24 strictly unsolved SAT vs 24 UNSAT)...", flush=True)
    m04_s, m04_u = [], []
    sd = 810000
    while len(m04_s) < 24:
        res = db.generate_diamond_3sat(30, sd, d=6, require_trivial_aut=False)
        cur = sd
        sd += 1
        if res is None:
            continue
        nv, cl = res
        if db.solve_cdcl_2wl(nv, cl, max_conflicts=200000, timeout_sec=10.0).status != "SAT":
            continue
        if not db.has_trivial_automorphism(nv, cl):
            continue
        tr = exp.run_m04_with_trajectory(nv, cl, max_flips=220, stride=2, seed=cur * 23 + 5)
        if not tr["solved"]:
            psi = exp.build_koopman_observables(tr["traj"], nv, exp.flatten_clauses(cl), lift_4n=True)
            m04_s.append(exp.compute_edmd_koopman_features(psi, t_burn=22, L_train=60, L_test=20, rank_r=20, ridge=1e-2))

    sd = 910000
    while len(m04_u) < 24:
        res = db.generate_diamond_3sat(30, sd, d=6, require_trivial_aut=False)
        cur = sd
        sd += 1
        if res is None:
            continue
        nv, cl = res
        if db.solve_cdcl_2wl(nv, cl, max_conflicts=200000, timeout_sec=10.0).status != "UNSAT":
            continue
        if not db.has_trivial_automorphism(nv, cl):
            continue
        tr = exp.run_m04_with_trajectory(nv, cl, max_flips=220, stride=2, seed=cur * 23 + 5)
        assert not tr["solved"]
        psi = exp.build_koopman_observables(tr["traj"], nv, exp.flatten_clauses(cl), lift_4n=True)
        m04_u.append(exp.compute_edmd_koopman_features(psi, t_burn=22, L_train=60, L_test=20, rank_r=20, ridge=1e-2))

    out["audit_m04_n30"] = {}
    for fn in ["rho1", "gap", "mean_top10", "spec_std", "pred_err", "eff_rank"]:
        vs = [x[fn] for x in m04_s]
        vu = [x[fn] for x in m04_u]
        auc, pv = exp.mann_whitney_auc(vs, vu, seed=500 + len(fn))
        out["audit_m04_n30"][fn] = {"sat": statistics.mean(vs), "unsat": statistics.mean(vu), "auc": auc, "p": pv}
        print(f"  M04  n=30 {fn:<11s}: UnsolSAT={statistics.mean(vs):.4f} vs UNSAT={statistics.mean(vu):.4f} | AUC={auc:.3f} (p={pv:.4f})", flush=True)

    out["elapsed_s"] = time.perf_counter() - t0
    with open(os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "04_physics_biology_wild", "higher_dim_lifting", "audit_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nAudit complete in {out['elapsed_s']:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
