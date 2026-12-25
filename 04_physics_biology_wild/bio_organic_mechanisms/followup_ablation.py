#!/usr/bin/env python3
"""
Track 22 Follow-up Ablations & Confounder Controls (`followup_ablation.py`)
===========================================================================
Rigorously audits every apparent positive or negative result from experiment.py:
  1. B3 Allosteric-Houdayer vs 4-Replica Parallel WalkSAT (NO SWAP) across 5 seeds x 30
     hard unplanted Diamond-SAT (n=40, 50, 60 -> 150 trials/solver), exact McNemar test!
  2. B5 STDP-CDCL Confounder Audit: STDP_Act vs Rand_Act vs Rand_Phase vs Rand_Act+Phase
     vs CDCL_base on 20 UNSAT at n=60 and 12 UNSAT at n=68 + scaling beta fit (n=30..68)!
  3. B2 Physarum MUS Sink-Geometry Ablation: why uniform decoy-variable sinks blurred
     PC3-MUS (AUC 0.818 vs 0.9995 raw viol) vs closed-loop frustrated-variable Physarum!
  4. B1 Kuramoto multi-schedule check & B3/B1 anti-mirage replication on fresh seeds!
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple

sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "02_logic_and_synthesis", "evo_beyond_resolution"))
sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "04_physics_biology_wild", "bio_organic_mechanisms"))
import diamond_bench as db
import experiment as exp

Clause = Tuple[int, ...]


def mcnemar_pvalue(b: int, c: int) -> float:
    """Exact two-sided binomial (McNemar) p-value for discordant pairs (b wins, c losses)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum C(n, i) * 0.5^n for i=0..k
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def run_walksat_multi_noswap(
    n_vars: int,
    clauses: Sequence[Clause],
    total_flips: int = 2500,
    n_replicas: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    EXACT ablation control for B3_Allosteric:
    Identical R=4 replicas, identical graded noises [0.24, 0.34, 0.44, 0.54],
    identical total flip budget (2500 flips total), ZERO Houdayer cluster exchanges!
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    m = len(clauses)
    pos_occ, neg_occ = exp._build_incidence(n_vars, clauses)
    noises = [0.24, 0.34, 0.44, 0.54][:n_replicas]
    per_rep = total_flips // n_replicas

    best_u = m
    flips_used = 0
    for r_idx in range(n_replicas):
        r_seed = rng.randint(0, 10**9)
        ws = exp.solve_walksat(n_vars, clauses, max_flips=per_rep, p_noise=noises[r_idx], seed=r_seed)
        flips_used += ws["steps"]
        if ws["min_unsat"] < best_u:
            best_u = ws["min_unsat"]
        if ws["solved"]:
            assert ws["model"] is not None and db.verify_model(clauses, ws["model"])
            return {"solved": True, "steps": flips_used, "min_unsat": 0,
                    "elapsed_ms": (time.perf_counter() - t0) * 1000.0, "model": ws["model"]}
    return {"solved": False, "steps": flips_used, "min_unsat": best_u,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0, "model": None}


def run_physarum_local_sink(
    n_vars: int,
    clauses: Sequence[Clause],
    adapt_steps: int = 60,
    burst_flips: int = 30,
    mu: float = 1.55,
    gamma: float = 0.30,
    dt: float = 0.25,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Closed-loop Physarum-Flow ablation:
    Instead of forcing equal metabolic sinks on ALL variables (which forces Kirchhoff
    flow to spill out through decoy clauses to reach decoy variables!), sinks on
    variables are proportional to local metabolic activity (incident frustrated inflow
    from adjacent clauses + tiny baseline), keeping the vascular loop closed inside
    active frustrated regions!
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    m = len(clauses)
    N = n_vars + m
    pos_occ, neg_occ = exp._build_incidence(n_vars, clauses)

    edges: List[Tuple[int, int, int]] = []
    adj: List[List[Tuple[int, int]]] = [[] for _ in range(N)]
    for ci, c in enumerate(clauses):
        cn = n_vars + ci
        for lit in c:
            vi = abs(lit) - 1
            eid = len(edges)
            edges.append((vi, cn, ci))
            adj[vi].append((cn, eid))
            adj[cn].append((vi, eid))
    E = len(edges)
    D = [1.0] * E

    val = [False] + [bool(rng.randint(0, 1)) for _ in range(n_vars)]
    sat_cnt = [0] * m
    unsat_pos = [-1] * m
    unsat_list: List[int] = []
    for ci, c in enumerate(clauses):
        cnt = sum(1 for l in c if (l > 0 and val[l]) or (l < 0 and not val[-l]))
        sat_cnt[ci] = cnt
        if cnt == 0:
            unsat_pos[ci] = len(unsat_list)
            unsat_list.append(ci)

    def flip(v: int):
        old = val[v]
        val[v] = not old
        inc_l = neg_occ[v] if old else pos_occ[v]
        dec_l = pos_occ[v] if old else neg_occ[v]
        for ci in inc_l:
            sc = sat_cnt[ci]
            sat_cnt[ci] = sc + 1
            if sc == 0:
                idx = unsat_pos[ci]
                last = unsat_list[-1]
                unsat_list[idx] = last
                unsat_pos[last] = idx
                unsat_list.pop()
                unsat_pos[ci] = -1
        for ci in dec_l:
            sc = sat_cnt[ci] - 1
            sat_cnt[ci] = sc
            if sc == 0:
                unsat_pos[ci] = len(unsat_list)
                unsat_list.append(ci)

    p = [0.0] * N
    total_viol = [0] * m
    var_activity = [1e-4] * n_vars

    def solve_pcg(b: List[float], max_iter: int = 35):
        diag = [max(1e-12, sum(D[eid] for _, eid in adj[u])) for u in range(N)]
        inv_diag = [1.0 / d for d in diag]
        p[0] = 0.0
        def mv(x):
            y = [0.0] * N
            for u in range(1, N):
                xu = x[u]
                y[u] = sum(D[eid] * (xu - x[w]) for w, eid in adj[u])
            return y
        Ax = mv(p)
        r = [0.0] + [b[u] - Ax[u] for u in range(1, N)]
        z = [0.0] + [r[u] * inv_diag[u] for u in range(1, N)]
        dv = list(z)
        rz = sum(r[u] * z[u] for u in range(1, N))
        if rz < 1e-12:
            return
        for _ in range(max_iter):
            Ad = mv(dv)
            dAd = sum(dv[u] * Ad[u] for u in range(1, N))
            if dAd < 1e-14:
                break
            alpha = rz / dAd
            for u in range(1, N):
                p[u] += alpha * dv[u]
                r[u] -= alpha * Ad[u]
            if sum(r[u] * r[u] for u in range(1, N)) < 1e-10:
                break
            rz_new = 0.0
            for u in range(1, N):
                z[u] = r[u] * inv_diag[u]
                rz_new += r[u] * z[u]
            beta = rz_new / (rz + 1e-18)
            for u in range(1, N):
                dv[u] = z[u] + beta * dv[u]
            rz = rz_new

    for _ in range(adapt_steps):
        cl_src = [0.0] * m
        for _ in range(burst_flips):
            if not unsat_list:
                break
            for ci in unsat_list:
                cl_src[ci] += 1.0
                total_viol[ci] += 1
                for lit in clauses[ci]:
                    var_activity[abs(lit) - 1] += 1.0
            ci = unsat_list[rng.randrange(len(unsat_list))]
            cl = clauses[ci]
            best_v = 0
            best_brk = 10**9
            zeros = []
            for lit in cl:
                v = abs(lit)
                dec_l = pos_occ[v] if val[v] else neg_occ[v]
                brk = sum(1 for c2 in dec_l if sat_cnt[c2] == 1)
                if brk == 0: zeros.append(v)
                if brk < best_brk: best_brk = brk; best_v = v
            chosen = zeros[rng.randrange(len(zeros))] if zeros else (abs(cl[rng.randrange(len(cl))]) if rng.random() < 0.35 else best_v)
            flip(chosen)
        if not unsat_list:
            break
        tot_src = sum(cl_src) + m * 1e-4
        tot_va = sum(var_activity)
        b = [0.0] * N
        for ci in range(m):
            b[n_vars + ci] = (cl_src[ci] + 1e-4) / tot_src
        for vi in range(n_vars):
            b[vi] = -var_activity[vi] / tot_va
        solve_pcg(b)
        qs = [abs(D[eid] * (p[vi] - p[cn])) for eid, (vi, cn, _) in enumerate(edges)]
        q_mean = sum(qs) / max(1, E) + 1e-12
        for eid in range(E):
            q_norm = qs[eid] / q_mean
            D[eid] = min(50.0, max(1e-6, D[eid] + dt * ((q_norm ** mu) - gamma * D[eid])))
        for vi in range(n_vars):
            var_activity[vi] = 0.85 * var_activity[vi] + 1e-4

    cl_cond = [0.0] * m
    for eid, (_, _, ci) in enumerate(edges):
        cl_cond[ci] += D[eid]
    return {"cl_cond": cl_cond, "cl_viol": total_viol, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}


def main():
    out_dir = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "04_physics_biology_wild", "bio_organic_mechanisms")
    with open(os.path.join(out_dir, "bench_cache.json"), "r") as f:
        cache = json.load(f)
    diam_sat = {int(k): [(sd, [tuple(c) for c in cls]) for sd, cls in v] for k, v in cache["diam_sat"].items()}
    diam_unsat = {int(k): [(sd, [tuple(c) for c in cls]) for sd, cls in v] for k, v in cache["diam_unsat"].items()}

    follow: Dict[str, Any] = {}

    # ========================================================================
    # ABLATION 1: B3 Allosteric-Houdayer vs 4-Replica WalkSAT (NO SWAP)
    # ========================================================================
    print("=" * 88)
    print("[ABLATION 1] B3 Allosteric-Houdayer vs 4-Replica Parallel WalkSAT (NO SWAP)")
    print("  30 hard unplanted Diamond-SAT (n=40:12, n=50:10, n=60:8) x 5 seeds = 150 trials!")
    print("=" * 88)

    ab1_solvers = [
        ("WalkSAT_1x2500", lambda n, c, sd: exp.solve_walksat(n, c, max_flips=2500, p_noise=0.40, seed=sd)),
        ("WalkSAT_4x625_NoSwap", lambda n, c, sd: run_walksat_multi_noswap(n, c, total_flips=2500, n_replicas=4, seed=sd)),
        ("B3_Allosteric_R4_Swap", lambda n, c, sd: exp.run_allosteric_houdayer(n, c, total_flips=2500, n_replicas=4, seed=sd)),
        ("B3_Allosteric_R2_Swap", lambda n, c, sd: exp.run_allosteric_houdayer(n, c, total_flips=2500, n_replicas=2, seed=sd)),
    ]

    outcomes: Dict[str, List[int]] = {name: [] for name, _ in ab1_solvers}
    per_n: Dict[str, Dict[str, Any]] = {name: {} for name, _ in ab1_solvers}
    for n, cnt in ((40, 12), (50, 10), (60, 8)):
        insts = diam_sat[n][:cnt]
        print(f"\n  n={n} ({cnt} instances x 5 seeds = {cnt*5} trials):")
        for name, fn in ab1_solvers:
            s_cnt = 0
            ms_l = []
            for idx, (sd, cls) in enumerate(insts):
                for rep in range(5):
                    r = fn(n, cls, 10000 + n * 100 + idx * 10 + rep)
                    ok = 1 if r["solved"] else 0
                    if ok:
                        assert db.verify_model(cls, r["model"])
                    s_cnt += ok
                    outcomes[name].append(ok)
                    ms_l.append(r["elapsed_ms"])
            per_n[name][str(n)] = {"solved": s_cnt, "total": cnt * 5, "rate": s_cnt / (cnt * 5), "mean_ms": statistics.mean(ms_l)}
            print(f"    {name:22s}: {s_cnt:3d}/{cnt*5:3d} ({100*s_cnt/(cnt*5):5.1f}%) | mean_ms={statistics.mean(ms_l):5.1f}")

    print("\n  --- ABLATION 1 POOLED (150 trials on hard Diamond-SAT n=40,50,60) ---")
    for name, _ in ab1_solvers:
        tot = sum(outcomes[name])
        print(f"    {name:22s}: {tot:3d}/150 ({100*tot/150:5.1f}%)")

    # Exact McNemar pairwise tests
    def compare_pair(a_name: str, b_name: str):
        a_only = sum(1 for x, y in zip(outcomes[a_name], outcomes[b_name]) if x == 1 and y == 0)
        b_only = sum(1 for x, y in zip(outcomes[a_name], outcomes[b_name]) if x == 0 and y == 1)
        p = mcnemar_pvalue(a_only, b_only)
        print(f"    McNemar {a_name} vs {b_name}: +{a_only} / -{b_only} discordant -> p = {p:.5f}")
        return {"a_only": a_only, "b_only": b_only, "p_mcnemar": p}

    mc_swap_vs_noswap = compare_pair("B3_Allosteric_R4_Swap", "WalkSAT_4x625_NoSwap")
    mc_swap_vs_1x = compare_pair("B3_Allosteric_R4_Swap", "WalkSAT_1x2500")
    mc_noswap_vs_1x = compare_pair("WalkSAT_4x625_NoSwap", "WalkSAT_1x2500")

    follow["ablation1_allosteric"] = {
        "per_n": per_n,
        "pooled": {k: sum(v) for k, v in outcomes.items()},
        "mcnemar_swap_vs_noswap": mc_swap_vs_noswap,
        "mcnemar_swap_vs_1x": mc_swap_vs_1x,
        "mcnemar_noswap_vs_1x": mc_noswap_vs_1x,
    }

    # ========================================================================
    # ABLATION 2: B5 STDP-CDCL CONFOUNDER AUDIT (vs Random Activity/Phase) + n=68
    # ========================================================================
    print("\n" + "=" * 88)
    print("[ABLATION 2] B5 STDP-CDCL CONFOUNDER AUDIT (STDP vs Random VSIDS Tie-Break / Phase)")
    print("  Testing on 20 UNSAT at n=60 and 12 UNSAT at n=68 + scaling beta fit (n=30,45,60,68)!")
    print("=" * 88)

    # Collect 10 additional UNSAT at n=60 (total 20) and 12 UNSAT at n=68
    _, extra_u60 = exp.collect_diamond_fast(60, n_sat=0, n_unsat=10, seed_start=265000, d=6)
    u60_all = diam_unsat[60][:10] + extra_u60
    _, u68_all = exp.collect_diamond_fast(68, n_sat=0, n_unsat=12, seed_start=268000, d=6)
    print(f"  Prepared {len(u60_all)} UNSAT at n=60 and {len(u68_all)} UNSAT at n=68 (all d+=d-=6, |Aut|=1).")

    ab2_variants = [
        "CDCL_base",
        "CDCL+Rand_Act",
        "CDCL+Rand_Phase",
        "CDCL+Rand_Act+Phase",
        "CDCL+B5_STDP_Act_Only",
        "CDCL+B5_STDP_Act+Phase",
        "CDCL+B5_STDP_UP2",
    ]

    def run_ab2(vname: str, nv: int, cls: Sequence[Clause], sd: int) -> Dict[str, Any]:
        rng = random.Random(sd)
        if vname == "CDCL_base":
            return exp.solve_cdcl_bio(nv, cls)
        elif vname == "CDCL+Rand_Act":
            act = [0.0] + [rng.random() for _ in range(nv)]
            return exp.solve_cdcl_bio(nv, cls, init_activity=act)
        elif vname == "CDCL+Rand_Phase":
            ph = [0] + [1 if rng.random() < 0.5 else -1 for _ in range(nv)]
            return exp.solve_cdcl_bio(nv, cls, init_phase=ph)
        elif vname == "CDCL+Rand_Act+Phase":
            act = [0.0] + [rng.random() for _ in range(nv)]
            ph = [0] + [1 if rng.random() < 0.5 else -1 for _ in range(nv)]
            return exp.solve_cdcl_bio(nv, cls, init_activity=act, init_phase=ph)
        elif vname == "CDCL+B5_STDP_Act_Only":
            rs = exp.run_stdp_miner(nv, cls, max_flips=400, top_k_synapses=4 * nv, seed=sd)
            return exp.solve_cdcl_bio(nv, cls, init_activity=rs["var_act"])
        elif vname == "CDCL+B5_STDP_Act+Phase":
            rs = exp.run_stdp_miner(nv, cls, max_flips=400, top_k_synapses=4 * nv, seed=sd)
            return exp.solve_cdcl_bio(nv, cls, init_activity=rs["var_act"], init_phase=rs["var_phase"])
        elif vname == "CDCL+B5_STDP_UP2":
            rs = exp.run_stdp_miner(nv, cls, max_flips=400, top_k_synapses=4 * nv, seed=sd)
            return exp.solve_cdcl_bio(nv, cls, init_activity=rs["var_act"], init_phase=rs["var_phase"],
                                      candidate_implications=rs["top_pairs"])
        raise ValueError(vname)

    ab2_res: Dict[str, Dict[str, Any]] = {v: {} for v in ab2_variants}
    for n, insts in ((30, diam_unsat[30][:12]), (45, diam_unsat[45][:12]), (60, u60_all), (68, u68_all)):
        print(f"\n  Diamond-3SAT UNSAT n={n} ({len(insts)} instances):")
        base_cs = []
        rand_ap_cs = []
        for vname in ab2_variants:
            cs, ms_l = [], []
            for idx, (sd, cls) in enumerate(insts):
                r = run_ab2(vname, n, cls, 8000 + n * 50 + idx)
                assert r["status"] == "UNSAT"
                cs.append(r["conflicts"])
                ms_l.append(r["elapsed_ms"])
            if vname == "CDCL_base":
                base_cs = list(cs)
            if vname == "CDCL+Rand_Act+Phase":
                rand_ap_cs = list(cs)
            mc = statistics.mean(cs)
            bc = statistics.mean(base_cs)
            w_b = sum(1 for a, b in zip(cs, base_cs) if a < b)
            l_b = sum(1 for a, b in zip(cs, base_cs) if a > b)
            extra = ""
            if rand_ap_cs and vname.startswith("CDCL+B5"):
                w_r = sum(1 for a, b in zip(cs, rand_ap_cs) if a < b)
                l_r = sum(1 for a, b in zip(cs, rand_ap_cs) if a > b)
                p_r = mcnemar_pvalue(w_r, l_r)
                extra = f" | vs Rand_AP: {mc/statistics.mean(rand_ap_cs):.3f}x ({w_r}W/{l_r}L, p={p_r:.3f})"
            ab2_res[vname][str(n)] = {
                "mean_conflicts": mc,
                "ratio_vs_base": mc / bc,
                "wins_vs_base": w_b,
                "losses_vs_base": l_b,
                "mean_ms": statistics.mean(ms_l),
            }
            print(f"    {vname:24s}: conf={mc:7.2f} ({mc/bc:5.3f}x, {w_b:2d}W/{l_b:2d}L){extra}")

    print("\n  --- ASYMPTOTIC SCALING beta (n=30, 45, 60, 68) ---")
    ns_fit = [30, 45, 60, 68]
    for vname in ab2_variants:
        ys = [ab2_res[vname][str(n)]["mean_conflicts"] for n in ns_fit]
        fit = db.fit_beta_scaling(ns_fit, ys)
        ab2_res[vname]["beta_fit"] = fit
        print(f"    {vname:24s}: beta = {fit['beta']:.5f} +/- {fit['se_beta']:.5f} (R2={fit['r2']:.4f})")
    follow["ablation2_stdp_confounder"] = ab2_res

    # ========================================================================
    # ABLATION 3: B2 PHYSARUM CLOSED-LOOP LOCAL SINK ON HIDDEN MUS
    # ========================================================================
    print("\n" + "=" * 88)
    print("[ABLATION 3] B2 PHYSARUM CLOSED-LOOP LOCAL-SINK MUS RECOVERY")
    print("=" * 88)
    ab3_res: Dict[str, Any] = {}
    for mname, insts in [
        ("PC3-MUS(19)+30dec", [exp.pc3_mus_with_decoys_dimacs(30, seed=700 + i) for i in range(5)]),
        ("Grotzsch(104)+100dec", [exp.grotzsch_with_decoys_dimacs(100, seed=800 + i) for i in range(3)]),
    ]:
        aucs, precs, cons = [], [], []
        for idx, (nv, cls, mus_set) in enumerate(insts):
            rp = run_physarum_local_sink(nv, cls, seed=900 + idx)
            sc = rp["cl_cond"]
            k = len(mus_set)
            m_tot = len(sc)
            mus_v = [sc[i] for i in range(m_tot) if i in mus_set]
            dec_v = [sc[i] for i in range(m_tot) if i not in mus_set]
            auc, _ = exp.compute_auc_and_pvalue(dec_v, mus_v, n_perm=500)
            ranked = sorted(range(m_tot), key=lambda i: sc[i], reverse=True)
            prec = len(set(ranked[:k]) & mus_set) / float(k)
            con = (statistics.mean(mus_v) + 1e-9) / (statistics.mean(dec_v) + 1e-9)
            aucs.append(auc); precs.append(prec); cons.append(con)
        ab3_res[mname] = {"auc": statistics.mean(aucs), "prec_at_k": statistics.mean(precs), "contrast": statistics.mean(cons)}
        print(f"  {mname:22s}: Closed-Loop Physarum AUC={statistics.mean(aucs):.4f} | P@K={100*statistics.mean(precs):5.1f}% | Contrast={statistics.mean(cons):7.2f}x")
    follow["ablation3_physarum_local_sink"] = ab3_res

    # ========================================================================
    # ABLATION 4: ANTI-MIRAGE REPLICATION FOR B3 min_unsat & B1 winding (FRESH SEEDS)
    # ========================================================================
    print("\n" + "=" * 88)
    print("[ABLATION 4] ANTI-MIRAGE REPLICATION (Fresh Seeds on 40 SAT vs 40 UNSAT, n=30,40)")
    print("=" * 88)
    anti_insts = []
    for n in (30, 40):
        for sd, cls in diam_sat[n][:20]:
            anti_insts.append((0, n, sd, cls))
        for sd, cls in diam_unsat[n][:20]:
            anti_insts.append((1, n, sd, cls))

    b3_u_sat, b3_u_unsat = [], []
    b1_w_sat, b1_w_unsat = [], []
    for idx, (lbl, nv, sd, cls) in enumerate(anti_insts):
        rseed = 99000 + idx * 29
        ra = exp.run_allosteric_houdayer(nv, cls, total_flips=400, n_replicas=4, seed=rseed)
        if lbl == 0 and not ra["solved"]:
            b3_u_sat.append(float(ra["min_unsat"]))
        elif lbl == 1:
            b3_u_unsat.append(float(ra["min_unsat"]))
        rk = exp.run_kuramoto_3sat(nv, cls, steps=140, seed=rseed, stop_on_sat=True)
        if lbl == 0 and not rk["solved"]:
            b1_w_sat.append(rk["winding"])
        elif lbl == 1:
            b1_w_unsat.append(rk["winding"])

    a3, p3 = exp.compute_auc_and_pvalue(b3_u_sat, b3_u_unsat)
    a1, p1 = exp.compute_auc_and_pvalue(b1_w_sat, b1_w_unsat)
    print(f"  B3_Allosteric min_unsat (uSAT={len(b3_u_sat)}/40): AUC = {a3:.4f} (p = {p3:.4f})")
    print(f"  B1_Kuramoto   winding   (uSAT={len(b1_w_sat)}/40): AUC = {a1:.4f} (p = {p1:.4f})")
    follow["ablation4_anti_mirage_rep"] = {
        "B3_min_unsat": {"uSAT": len(b3_u_sat), "auc": a3, "p": p3},
        "B1_winding": {"uSAT": len(b1_w_sat), "auc": a1, "p": p1},
    }

    with open(os.path.join(out_dir, "followup_results.json"), "w") as f:
        json.dump(follow, f, indent=2)
    print("\n[DONE] Saved followup_results.json.")


if __name__ == "__main__":
    main()
