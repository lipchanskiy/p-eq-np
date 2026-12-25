#!/usr/bin/env python3
"""
Track 23: Broad Cross-Scientific Screening ("100 Concepts from 10 Adjacent Sciences")
and Blind Mixing Tournament (`hundred_concepts_screen`) against the Diamond Boss
(`Diamond-3SAT`, d+ = d- = 6, m = 4n, |Aut(Phi)| = 1).

Pure Python 3 standard library only. 100% strict SAT model verification & soundness checks.

Structure:
  - 15 orthogonal mechanisms (1-2 from each of the 10 sciences in catalog_100.md)
  - League 1 (SAT-proboy): Diamond-3SAT SAT (n=25, 35, 45; 30 instances) vs WalkSAT & EvoB1_Dyn
  - League 2 (100% sound UNSAT CDCL acceleration): Diamond-3SAT UNSAT (n=30, 44, 56; 24 instances)
    + PHP_6 + Mini-SPN 8b 4R (KeyRec SAT & WrongCT UNSAT) + 9 unseen SAT soundness controls
  - League 3 (Unsolved Diamond-SAT vs Diamond-UNSAT detector, strictly zero polar mirage):
    50 SAT + 50 UNSAT (n=35, 45), exact ROC-AUC + 2000-permutation p-values + Bonferroni check
  - Step 3 ("Cocktail of Champions"): Pairwise & triple mixes of Top-3 winners from League 2
    and Top-3 winners from League 1 on UNSEEN Diamond-3SAT (n=40, 52, 64), testing synergy
    and scaling exponent beta +/- SE.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import random
import statistics
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT_DIR, "02_logic_and_synthesis", "evo_beyond_resolution"))
sys.path.insert(0, os.path.join(ROOT_DIR, "03_structure_crypto_planarity", "unified_hybrid_solver"))

import diamond_bench as db
import benchmarks as B

Clause = Tuple[int, ...]

CONCEPTS: List[Tuple[str, str, str]] = [
    ("M01_EpigeneticMethyl", "1. Mol. Biology", "Epigenetic Methylation / Chromatin Silencing"),
    ("M02_HillCooperativity", "2. Biochemistry", "Allosteric Hill Cooperativity (n_H=3)"),
    ("M03_LateralInhibition", "3. Neuroscience", "Mexican-Hat Lateral Inhibition"),
    ("M04_RefractoryApoptosis", "3. Neuroscience", "Refractory Period & Synaptic Apoptosis"),
    ("M05_FabryPerotPhase", "4. Optics", "Fabry-Perot Complex Phase Interferometry"),
    ("M06_ParametricResonance", "5. Acoustics", "Mathieu Parametric Resonance"),
    ("M07_CahnHilliard", "6. Materials", "Cahn-Hilliard Spinodal Phase Separation"),
    ("M08_MartensiticAvalanche", "6. Materials", "Martensitic Collective Shear Avalanche"),
    ("M09_CaputoFractional", "7. Hydro/Thermo", "Caputo Fractional Power-Law Memory"),
    ("M10_QuorumSensing", "8. Ecology", "Bacterial Quorum-Sensing Autoinducer"),
    ("M11_RedQueenCoev", "8. Ecology", "Red Queen Host-Parasite Co-evolution"),
    ("M12_WalrasTatonnement", "9. Econ/Control", "Walrasian Tatonnement Market Clearing"),
    ("M13_KalmanConflict", "9. Econ/Control", "Kalman Filter Conflict Trajectory"),
    ("M14_TurboInterleave", "10. Info Theory", "Iterative Turbo Extrinsic Interleaving"),
    ("M15_CuckooConflict", "10. Info Theory", "Cuckoo Hashing Hot-Conflict Eviction"),
]
CONCEPT_IDS = [c[0] for c in CONCEPTS]


# ============================================================================
# 0. HELPERS: FLAT 3-SAT, ADJACENCY, VERIFICATION, AUC, PERMUTATION TEST
# ============================================================================

def compile_3sat_flat(clauses: Sequence[Clause]) -> List[Tuple[int, float, int, float, int, float]]:
    out = []
    for c in clauses:
        assert len(c) == 3
        out.append((
            abs(c[0]) - 1, 1.0 if c[0] > 0 else -1.0,
            abs(c[1]) - 1, 1.0 if c[1] > 0 else -1.0,
            abs(c[2]) - 1, 1.0 if c[2] > 0 else -1.0,
        ))
    return out


def build_var_adj(n: int, clauses: Sequence[Clause]) -> Tuple[List[List[int]], List[List[Tuple[int, int]]]]:
    """Return (var_neighbors, var_occ[(clause_idx, sign_int)])."""
    nbrs_set: List[Set[int]] = [set() for _ in range(n)]
    occ: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    for ci, c in enumerate(clauses):
        vs = [abs(l) - 1 for l in c]
        for l in c:
            v = abs(l) - 1
            occ[v].append((ci, 1 if l > 0 else -1))
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                nbrs_set[vs[i]].add(vs[j])
                nbrs_set[vs[j]].add(vs[i])
    return [sorted(s) for s in nbrs_set], occ


def verify_bool_list(clauses: Sequence[Clause], assign0: Sequence[int]) -> bool:
    """Verify 0-indexed assignment (val in {0, 1} or {-1, +1})."""
    for c in clauses:
        ok = False
        for lit in c:
            v = abs(lit) - 1
            val = assign0[v] > 0
            if (lit > 0 and val) or (lit < 0 and not val):
                ok = True
                break
        if not ok:
            return False
    return True


def compute_roc_auc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """ROC-AUC for pos (UNSAT) > neg (SAT) with exact tie handling."""
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for q in neg_scores:
            if p > q:
                wins += 1.0
            elif p == q:
                wins += 0.5
    return wins / total


def permutation_pvalue_auc(
    pos_scores: Sequence[float], neg_scores: Sequence[float], n_perm: int = 2000, seed: int = 42
) -> Tuple[float, float]:
    """Return (raw_auc, two_sided_permutation_p_value) for |AUC - 0.5|."""
    auc = compute_roc_auc(pos_scores, neg_scores)
    if not pos_scores or not neg_scores:
        return 0.5, 1.0
    obs_dev = abs(auc - 0.5)
    combined = list(pos_scores) + list(neg_scores)
    n_pos = len(pos_scores)
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(combined)
        p_auc = compute_roc_auc(combined[:n_pos], combined[n_pos:])
        if abs(p_auc - 0.5) >= obs_dev - 1e-12:
            ge += 1
    return auc, (ge + 1) / (n_perm + 1)


def generate_spn_8b_4r_unsat(seed: int = 2030) -> Tuple[int, List[Clause]]:
    """
    Create a genuine UNSAT 8-bit 4-round Mini-SPN key-refutation instance:
    take 2 valid (pt, ct) pairs from seed=2030, and flip 1 bit of ct_1 (verified
    exhaustively over all 256 keys that NO key satisfies both pairs!).
    """
    rng = random.Random(seed)
    cipher = B.MiniSPN(8, 4)
    secret_key = rng.randint(1, 255)
    pairs = []
    seen = set()
    while len(pairs) < 2:
        pt = rng.randint(0, 255)
        if pt in seen:
            continue
        seen.add(pt)
        pairs.append((pt, cipher.encrypt(pt, secret_key)))
    # Perturb pair 1 ciphertext so 0 keys match both pairs
    pt0, ct0 = pairs[0]
    pt1, ct1 = pairs[1]
    bad_ct1 = None
    for bit in range(8):
        cand = ct1 ^ (1 << bit)
        if not any(cipher.encrypt(pt0, k) == ct0 and cipher.encrypt(pt1, k) == cand for k in range(256)):
            bad_ct1 = cand
            break
    assert bad_ct1 is not None
    cb = B.CircuitCNFBuilder()
    key_vars = cb.new_vars(8)
    for pt, ct in [(pt0, ct0), (pt1, bad_ct1)]:
        pt_vars = cb.new_vars(8)
        for i in range(8):
            cb.add_unit(pt_vars[i] if ((pt >> i) & 1) else -pt_vars[i])
        ct_vars = cipher.encode_encryption_cnf(cb, pt_vars, key_vars)
        for i in range(8):
            cb.add_unit(ct_vars[i] if ((ct >> i) & 1) else -ct_vars[i])
    return cb.num_vars, db.canonicalize_clauses(cb.clauses)


# ============================================================================
# 1. LEAGUE 1 & LEAGUE 3: SAT SOLVER OPERATORS (2 BASELINES + 15 CONCEPTS)
#    Every operator returns (solved: bool, steps_used: int, elapsed_ms: float, observable: float)
#    and STRICTLY verifies every SAT solution on raw clauses!
# ============================================================================

def _count_unsat_and_breaks(
    clauses: Sequence[Clause], assign: List[int], occ: List[List[Tuple[int, int]]]
) -> Tuple[List[int], List[int]]:
    """Return (sat_cnt[m], unsat_list)."""
    sat_cnt = [0] * len(clauses)
    unsat = []
    for ci, c in enumerate(clauses):
        cnt = 0
        for l in c:
            v = abs(l) - 1
            if (l > 0 and assign[v] == 1) or (l < 0 and assign[v] == 0):
                cnt += 1
        sat_cnt[ci] = cnt
        if cnt == 0:
            unsat.append(ci)
    return sat_cnt, unsat


def run_walksat_baseline(
    n: int, clauses: Sequence[Clause], max_flips: int = 3000, seed: int = 42, p_noise: float = 0.40
) -> Tuple[bool, int, float, float]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    _, occ = build_var_adj(n, clauses)
    assign = [rng.randint(0, 1) for _ in range(n)]
    sat_cnt, unsat = _count_unsat_and_breaks(clauses, assign, occ)
    pos_in_unsat = [-1] * len(clauses)
    for idx, ci in enumerate(unsat):
        pos_in_unsat[ci] = idx

    def flip_var(v: int):
        old_val = assign[v]
        new_val = 1 - old_val
        assign[v] = new_val
        for ci, sgn in occ[v]:
            was_sat = (sgn == 1 and old_val == 1) or (sgn == -1 and old_val == 0)
            if was_sat:
                sat_cnt[ci] -= 1
                if sat_cnt[ci] == 0:
                    pos_in_unsat[ci] = len(unsat)
                    unsat.append(ci)
            else:
                if sat_cnt[ci] == 0:
                    p = pos_in_unsat[ci]
                    last = unsat.pop()
                    if p < len(unsat):
                        unsat[p] = last
                        pos_in_unsat[last] = p
                    pos_in_unsat[ci] = -1
                sat_cnt[ci] += 1

    u_sum = 0.0
    half = max_flips // 2
    for step in range(max_flips):
        if not unsat:
            assert verify_bool_list(clauses, assign)
            return True, step, (time.perf_counter() - t0) * 1000.0, 0.0
        if step >= half:
            u_sum += len(unsat) / len(clauses)
        ci = unsat[rng.randrange(len(unsat))]
        c = clauses[ci]
        best_v = -1
        best_brk = 10**9
        zero_vs = []
        for l in c:
            v = abs(l) - 1
            cur = assign[v]
            brk = 0
            for cj, sgn in occ[v]:
                if sat_cnt[cj] == 1 and ((sgn == 1 and cur == 1) or (sgn == -1 and cur == 0)):
                    brk += 1
            if brk == 0:
                zero_vs.append(v)
            if brk < best_brk:
                best_brk = brk
                best_v = v
        if zero_vs:
            v_pick = zero_vs[rng.randrange(len(zero_vs))]
        elif rng.random() < p_noise:
            v_pick = abs(c[rng.randrange(len(c))]) - 1
        else:
            v_pick = best_v
        flip_var(v_pick)

    if not unsat:
        assert verify_bool_list(clauses, assign)
        return True, max_flips, (time.perf_counter() - t0) * 1000.0, 0.0
    return False, max_flips, (time.perf_counter() - t0) * 1000.0, u_sum / max(1, max_flips - half)


def run_evob1_dyn_baseline(
    n: int, flat: Sequence[Tuple[int, float, int, float, int, float]], clauses: Sequence[Clause],
    steps: int = 300, seed: int = 42
) -> Tuple[bool, int, float, float]:
    """Exact Track 17 EvoB1_Dyn winner: F = M * w^2 * P, dw = 0.5*I - 0.02*lw, mom=0.25, damp=0.08, dt=0.22."""
    t0 = time.perf_counter()
    m = len(flat)
    rng = random.Random(seed)
    s = [rng.uniform(-0.85, 0.85) for _ in range(n)]
    vel = [0.0] * n
    lw = [0.0] * m
    w = [1.0] * m
    half = steps // 2
    u_sum = 0.0

    for step in range(steps):
        ds = [0.0] * n
        is_v = [0.0] * m
        unsat_cnt = 0
        for idx, (v0, c0, v1, c1, v2, c2) in enumerate(flat):
            u0 = 0.5 * (1.0 - c0 * s[v0])
            u1 = 0.5 * (1.0 - c1 * s[v1])
            u2 = 0.5 * (1.0 - c2 * s[v2])
            mm = u0 if u0 < u1 else u1
            if u2 < mm:
                mm = u2
            if mm >= 0.5:
                is_v[idx] = 1.0
                unsat_cnt += 1
            wm2 = w[idx] * w[idx]
            mw2 = mm * wm2
            f0 = mw2 * u1 * u2
            f1 = mw2 * u0 * u2
            f2 = mw2 * u0 * u1
            if f0 > 30.0: f0 = 30.0
            if f1 > 30.0: f1 = 30.0
            if f2 > 30.0: f2 = 30.0
            ds[v0] += c0 * f0
            ds[v1] += c1 * f1
            ds[v2] += c2 * f2

        if unsat_cnt == 0:
            assign = [1 if x > 0.0 else 0 for x in s]
            if verify_bool_list(clauses, assign):
                return True, step + 1, (time.perf_counter() - t0) * 1000.0, 0.0

        if step >= half:
            u_sum += unsat_cnt / m
        max_ds = max((abs(x) for x in ds), default=0.0)
        h = 0.22 / (1.0 + 0.5 * max_ds)
        for i in range(n):
            vi = 0.25 * vel[i] + h * (ds[i] - 0.08 * s[i])
            if vi > 1.5: vi = 1.5
            elif vi < -1.5: vi = -1.5
            vel[i] = vi
            ns = s[i] + vi
            if ns > 1.0: ns = 1.0
            elif ns < -1.0: ns = -1.0
            s[i] = ns

        mean_lw = 0.0
        for idx in range(m):
            nlw = lw[idx] + h * (0.5 * is_v[idx] - 0.02 * lw[idx])
            if nlw > 10.0: nlw = 10.0
            elif nlw < -10.0: nlw = -10.0
            lw[idx] = nlw
            mean_lw += nlw
        mean_lw /= m
        exps = [math.exp(x - mean_lw) for x in lw]
        inv_s = m / (sum(exps) + 1e-12)
        w = [e * inv_s for e in exps]

    return False, steps, (time.perf_counter() - t0) * 1000.0, u_sum / max(1, steps - half)


def run_concept_sat(
    concept: str,
    n: int,
    flat: Sequence[Tuple[int, float, int, float, int, float]],
    clauses: Sequence[Clause],
    steps: int = 300,
    seed: int = 42,
) -> Tuple[bool, int, float, float]:
    """
    Execute one of the 15 cross-scientific concepts on a 3-SAT instance.
    Returns (solved, steps_used, elapsed_ms, concept_native_observable).
    Continuous concepts run for `steps` sweeps; discrete flip concepts run for `steps*10` flips.
    """
    t0 = time.perf_counter()
    m = len(flat)
    rng = random.Random(seed)
    half = steps // 2

    # ---- M01: Epigenetic Methylation / Chromatin Silencing ----
    if concept == "M01_EpigeneticMethyl":
        s = [rng.uniform(-0.85, 0.85) for _ in range(n)]
        meth = [0.0] * n  # methylation tag in [0, 1]
        w = [1.0] * m
        obs_acc = 0.0
        for step in range(steps):
            ds = [0.0] * n
            hit = [False] * n
            unsat_cnt = 0
            for idx, (v0, c0, v1, c1, v2, c2) in enumerate(flat):
                u0 = 0.5 * (1.0 - c0 * s[v0])
                u1 = 0.5 * (1.0 - c1 * s[v1])
                u2 = 0.5 * (1.0 - c2 * s[v2])
                mm = min(u0, u1, u2)
                if mm >= 0.5:
                    unsat_cnt += 1
                    hit[v0] = hit[v1] = hit[v2] = True
                    w[idx] = min(25.0, w[idx] + 0.35)
                else:
                    w[idx] = max(0.5, w[idx] * 0.992)
                wm = w[idx] * (0.3 + mm)
                ds[v0] += c0 * wm * u1 * u2
                ds[v1] += c1 * wm * u0 * u2
                ds[v2] += c2 * wm * u0 * u1
            if unsat_cnt == 0:
                if verify_bool_list(clauses, [1 if x > 0 else 0 for x in s]):
                    return True, step + 1, (time.perf_counter() - t0) * 1000.0, 0.0
            # Global epigenetic reprogramming pulse every 75 steps
            reprog = (step > 0 and step % 75 == 0)
            max_ds = max((abs(x) for x in ds), default=1.0)
            h = 0.28 / (1.0 + 0.4 * max_ds)
            for i in range(n):
                if reprog:
                    meth[i] *= 0.25
                elif hit[i]:
                    meth[i] = max(0.0, meth[i] - 0.35)
                else:
                    meth[i] = min(1.0, meth[i] + 0.08)
                mob = math.exp(-2.8 * meth[i])  # chromatin silencing factor
                ns = s[i] + h * mob * ds[i]
                s[i] = 1.0 if ns > 1.0 else (-1.0 if ns < -1.0 else ns)
            if step >= half:
                obs_acc += sum(meth) / n
        return False, steps, (time.perf_counter() - t0) * 1000.0, 1.0 - obs_acc / max(1, steps - half)

    # ---- M02: Allosteric Hill Cooperativity (n_H = 3) ----
    if concept == "M02_HillCooperativity":
        s = [rng.uniform(-0.85, 0.85) for _ in range(n)]
        w = [1.0] * m
        kd3 = 0.35 ** 3
        obs_acc = 0.0
        for step in range(steps):
            ds = [0.0] * n
            unsat_cnt = 0
            h_sum = 0.0
            for idx, (v0, c0, v1, c1, v2, c2) in enumerate(flat):
                u0 = 0.5 * (1.0 - c0 * s[v0])
                u1 = 0.5 * (1.0 - c1 * s[v1])
                u2 = 0.5 * (1.0 - c2 * s[v2])
                mm = min(u0, u1, u2)
                if mm >= 0.5:
                    unsat_cnt += 1
                    w[idx] = min(30.0, w[idx] * 1.08 + 0.15)
                else:
                    w[idx] = max(0.5, w[idx] * 0.995)
                # Hill ultrasensitive response H(mm) = mm^3 / (Kd^3 + mm^3)
                mm3 = mm * mm * mm
                hill = mm3 / (kd3 + mm3)
                h_sum += hill
                g = w[idx] * hill
                ds[v0] += c0 * g * (u1 * u2 + 0.15 * u0)
                ds[v1] += c1 * g * (u0 * u2 + 0.15 * u1)
                ds[v2] += c2 * g * (u0 * u1 + 0.15 * u2)
            if unsat_cnt == 0:
                if verify_bool_list(clauses, [1 if x > 0 else 0 for x in s]):
                    return True, step + 1, (time.perf_counter() - t0) * 1000.0, 0.0
            max_ds = max((abs(x) for x in ds), default=1.0)
            step_h = 0.25 / (1.0 + 0.4 * max_ds)
            for i in range(n):
                ns = s[i] + step_h * ds[i]
                s[i] = 1.0 if ns > 1.0 else (-1.0 if ns < -1.0 else ns)
            if step >= half:
                obs_acc += h_sum / m
        return False, steps, (time.perf_counter() - t0) * 1000.0, obs_acc / max(1, steps - half)

    # ---- M03: Mexican-Hat Lateral Inhibition ----
    if concept == "M03_LateralInhibition":
        nbrs, _ = build_var_adj(n, clauses)
        s = [rng.uniform(-0.85, 0.85) for _ in range(n)]
        w = [1.0] * m
        obs_acc = 0.0
        for step in range(steps):
            raw_f = [0.0] * n
            unsat_cnt = 0
            for idx, (v0, c0, v1, c1, v2, c2) in enumerate(flat):
                u0 = 0.5 * (1.0 - c0 * s[v0])
                u1 = 0.5 * (1.0 - c1 * s[v1])
                u2 = 0.5 * (1.0 - c2 * s[v2])
                mm = min(u0, u1, u2)
                if mm >= 0.5:
                    unsat_cnt += 1
                    w[idx] = min(25.0, w[idx] + 0.4)
                else:
                    w[idx] = max(0.5, w[idx] * 0.993)
                wm = w[idx] * (mm + 0.05)
                raw_f[v0] += c0 * wm * u1 * u2
                raw_f[v1] += c1 * wm * u0 * u2
                raw_f[v2] += c2 * wm * u0 * u1
            if unsat_cnt == 0:
                if verify_bool_list(clauses, [1 if x > 0 else 0 for x in s]):
                    return True, step + 1, (time.perf_counter() - t0) * 1000.0, 0.0
            # Lateral inhibition: subtract attenuated neighbor magnitude competition
            ds = [0.0] * n
            inhib_tension = 0.0
            for i in range(n):
                nb = nbrs[i]
                nb_avg_abs = (sum(abs(raw_f[j]) for j in nb) / len(nb)) if nb else 0.0
                # Winner-take-all sharpening: suppress drive if neighbors dominate
                scale = 1.0 / (1.0 + 0.45 * (nb_avg_abs / (abs(raw_f[i]) + 0.1)))
                ds[i] = raw_f[i] * scale
                inhib_tension += abs(raw_f[i] - ds[i])
            max_ds = max((abs(x) for x in ds), default=1.0)
            h = 0.28 / (1.0 + 0.35 * max_ds)
            for i in range(n):
                ns = s[i] + h * ds[i]
                s[i] = 1.0 if ns > 1.0 else (-1.0 if ns < -1.0 else ns)
            if step >= half:
                obs_acc += inhib_tension / n
        return False, steps, (time.perf_counter() - t0) * 1000.0, obs_acc / max(1, steps - half)

    # ---- M04: Refractory Period & Synaptic Apoptosis ----
    if concept == "M04_RefractoryApoptosis":
        max_flips = steps * 10
        _, occ = build_var_adj(n, clauses)
        assign = [rng.randint(0, 1) for _ in range(n)]
        sat_cnt, unsat = _count_unsat_and_breaks(clauses, assign, occ)
        pos_u = [-1] * m
        for i, ci in enumerate(unsat):
            pos_u[ci] = i
        ref_until = [0] * n  # neuronal refractory timer
        cw = [1.0] * m       # synaptic clause weights
        tau_ref = max(3, n // 7)
        apop_cnt = 0
        obs_acc = 0.0
        half_f = max_flips // 2

        def flip_v(v: int):
            ov = assign[v]
            assign[v] = 1 - ov
            for ci, sgn in occ[v]:
                was = (sgn == 1 and ov == 1) or (sgn == -1 and ov == 0)
                if was:
                    sat_cnt[ci] -= 1
                    if sat_cnt[ci] == 0:
                        pos_u[ci] = len(unsat)
                        unsat.append(ci)
                else:
                    if sat_cnt[ci] == 0:
                        p = pos_u[ci]
                        last = unsat.pop()
                        if p < len(unsat):
                            unsat[p] = last
                            pos_u[last] = p
                        pos_u[ci] = -1
                    sat_cnt[ci] += 1

        for fl in range(max_flips):
            if not unsat:
                assert verify_bool_list(clauses, assign)
                return True, fl, (time.perf_counter() - t0) * 1000.0, 0.0
            if fl >= half_f:
                obs_acc += len(unsat) / m
            # Pick highest-weight unsatisfied clause (sampled over 3)
            ci = unsat[rng.randrange(len(unsat))]
            if len(unsat) > 2:
                for _ in range(2):
                    cand = unsat[rng.randrange(len(unsat))]
                    if cw[cand] > cw[ci]:
                        ci = cand
            cw[ci] += 1.0
            # Synaptic apoptosis: reset toxic hyper-weighted clauses
            if cw[ci] > 18.0:
                cw[ci] = 1.0
                apop_cnt += 1
            c = clauses[ci]
            best_v = -1
            best_sc = 1e18
            fallback_v = -1
            fallback_sc = 1e18
            for l in c:
                v = abs(l) - 1
                cur = assign[v]
                wbrk = 0.0
                for cj, sgn in occ[v]:
                    if sat_cnt[cj] == 1 and ((sgn == 1 and cur == 1) or (sgn == -1 and cur == 0)):
                        wbrk += cw[cj]
                if wbrk < fallback_sc:
                    fallback_sc = wbrk
                    fallback_v = v
                # Respect refractory period unless aspiration (wbrk == 0)
                if fl >= ref_until[v] or wbrk == 0.0:
                    if wbrk < best_sc:
                        best_sc = wbrk
                        best_v = v
            v_pick = best_v if best_v != -1 else fallback_v
            if rng.random() < 0.08:
                v_pick = abs(c[rng.randrange(3)]) - 1
            flip_v(v_pick)
            ref_until[v_pick] = fl + tau_ref
        return False, max_flips, (time.perf_counter() - t0) * 1000.0, (obs_acc / max(1, max_flips - half_f)) + 0.01 * apop_cnt

    # ---- M05: Fabry-Perot Complex Phase Interferometry ----
    if concept == "M05_FabryPerotPhase":
        theta = [rng.uniform(0.0, 2.0 * math.pi) for _ in range(n)]
        # Complex resonant field per variable
        re_e = [math.cos(t) for t in theta]
        im_e = [math.sin(t) for t in theta]
        w = [1.0] * m
        obs_acc = 0.0
        for step in range(steps):
            s = [math.cos(t) for t in theta]
            dth = [0.0] * n
            unsat_cnt = 0
            for idx, (v0, c0, v1, c1, v2, c2) in enumerate(flat):
                u0 = 0.5 * (1.0 - c0 * s[v0])
                u1 = 0.5 * (1.0 - c1 * s[v1])
                u2 = 0.5 * (1.0 - c2 * s[v2])
                mm = min(u0, u1, u2)
                if mm >= 0.5:
                    unsat_cnt += 1
                    w[idx] = min(20.0, w[idx] + 0.35)
                else:
                    w[idx] = max(0.5, w[idx] * 0.992)
                # Phase shift toward target phase (0 for +1, pi for -1)
                wm = w[idx] * (0.2 + mm)
                for vj, cj, prod in ((v0, c0, u1 * u2), (v1, c1, u0 * u2), (v2, c2, u0 * u1)):
                    target = 0.0 if cj > 0 else math.pi
                    dth[vj] += wm * prod * math.sin(target - theta[vj])
            if unsat_cnt == 0:
                if verify_bool_list(clauses, [1 if math.cos(t) > 0 else 0 for t in theta]):
                    return True, step + 1, (time.perf_counter() - t0) * 1000.0, 0.0
            max_d = max((abs(x) for x in dth), default=1.0)
            h = 0.45 / (1.0 + 0.3 * max_d)
            coh = 0.0
            for i in range(n):
                theta[i] = (theta[i] + h * dth[i]) % (2.0 * math.pi)
                # Fabry-Perot round-trip interference r = 0.78
                re_e[i] = 0.78 * re_e[i] + 0.22 * math.cos(theta[i])
                im_e[i] = 0.78 * im_e[i] + 0.22 * math.sin(theta[i])
                coh += math.hypot(re_e[i], im_e[i])
            if step >= half:
                obs_acc += 1.0 - (coh / n)
        return False, steps, (time.perf_counter() - t0) * 1000.0, obs_acc / max(1, steps - half)

    # ---- M06: Mathieu Parametric Resonance ----
    if concept == "M06_ParametricResonance":
        s = [rng.uniform(-0.85, 0.85) for _ in range(n)]
        vel = [0.0] * n
        w = [1.0] * m
        omega = 2.0 * math.pi / 18.0
        obs_acc = 0.0
        for step in range(steps):
            # Parametric pumping k(t) = 1 + 0.45*cos(w*t) + 0.20*cos(2*w*t)
            k_t = 1.0 + 0.45 * math.cos(omega * step) + 0.20 * math.cos(2.0 * omega * step)
            ds = [0.0] * n
            unsat_cnt = 0
            e_tot = 0.0
            for idx, (v0, c0, v1, c1, v2, c2) in enumerate(flat):
                u0 = 0.5 * (1.0 - c0 * s[v0])
                u1 = 0.5 * (1.0 - c1 * s[v1])
                u2 = 0.5 * (1.0 - c2 * s[v2])
                mm = min(u0, u1, u2)
                e_tot += mm
                if mm >= 0.5:
                    unsat_cnt += 1
                    w[idx] = min(25.0, w[idx] + 0.45)
                else:
                    w[idx] = max(0.5, w[idx] * 0.992)
                g = k_t * w[idx] * mm
                ds[v0] += c0 * g * u1 * u2
                ds[v1] += c1 * g * u0 * u2
                ds[v2] += c2 * g * u0 * u1
            if unsat_cnt == 0:
                if verify_bool_list(clauses, [1 if x > 0 else 0 for x in s]):
                    return True, step + 1, (time.perf_counter() - t0) * 1000.0, 0.0
            max_ds = max((abs(x) for x in ds), default=1.0)
            h = 0.25 / (1.0 + 0.4 * max_ds)
            for i in range(n):
                vel[i] = 0.42 * vel[i] + h * (ds[i] - 0.06 * s[i])
                ns = s[i] + vel[i]
                s[i] = 1.0 if ns > 1.0 else (-1.0 if ns < -1.0 else ns)
            if step >= half:
                obs_acc += e_tot / m
        return False, steps, (time.perf_counter() - t0) * 1000.0, obs_acc / max(1, steps - half)

    # ---- M07: Cahn-Hilliard Spinodal Phase Separation ----
    if concept == "M07_CahnHilliard":
        nbrs, _ = build_var_adj(n, clauses)
        s = [rng.uniform(-0.85, 0.85) for _ in range(n)]
        w = [1.0] * m
        obs_acc = 0.0
        for step in range(steps):
            grad_e = [0.0] * n
            unsat_cnt = 0
            for idx, (v0, c0, v1, c1, v2, c2) in enumerate(flat):
                u0 = 0.5 * (1.0 - c0 * s[v0])
                u1 = 0.5 * (1.0 - c1 * s[v1])
                u2 = 0.5 * (1.0 - c2 * s[v2])
                mm = min(u0, u1, u2)
                if mm >= 0.5:
                    unsat_cnt += 1
                    w[idx] = min(25.0, w[idx] + 0.4)
                else:
                    w[idx] = max(0.5, w[idx] * 0.992)
                g = w[idx] * (0.2 + mm)
                grad_e[v0] += c0 * g * u1 * u2
                grad_e[v1] += c1 * g * u0 * u2
                grad_e[v2] += c2 * g * u0 * u1
            if unsat_cnt == 0:
                if verify_bool_list(clauses, [1 if x > 0 else 0 for x in s]):
                    return True, step + 1, (time.perf_counter() - t0) * 1000.0, 0.0
            # Chemical potential mu = s^3 - s - eps * L s - grad_e
            lap_s = [0.0] * n
            for i in range(n):
                nb = nbrs[i]
                if nb:
                    lap_s[i] = (sum(s[j] for j in nb) / len(nb)) - s[i]
            mu = [0.18 * (s[i] ** 3 - s[i]) - 0.10 * lap_s[i] - grad_e[i] for i in range(n)]
            # Fourth-order spinodal flux blended with Allen-Cahn relaxation
            ds = [0.0] * n
            wall_e = 0.0
            for i in range(n):
                nb = nbrs[i]
                lap_mu = ((sum(mu[j] for j in nb) / len(nb)) - mu[i]) if nb else 0.0
                ds[i] = -0.80 * mu[i] + 0.25 * lap_mu
                wall_e += lap_s[i] * lap_s[i]
            max_ds = max((abs(x) for x in ds), default=1.0)
            h = 0.26 / (1.0 + 0.4 * max_ds)
            for i in range(n):
                ns = s[i] + h * ds[i]
                s[i] = 1.0 if ns > 1.0 else (-1.0 if ns < -1.0 else ns)
            if step >= half:
                obs_acc += wall_e / n
        return False, steps, (time.perf_counter() - t0) * 1000.0, obs_acc / max(1, steps - half)

    # ---- M08: Martensitic Collective Shear Avalanche ----
    if concept == "M08_MartensiticAvalanche":
        max_flips = steps * 10
        _, occ = build_var_adj(n, clauses)
        assign = [rng.randint(0, 1) for _ in range(n)]
        sat_cnt, unsat = _count_unsat_and_breaks(clauses, assign, occ)
        pos_u = [-1] * m
        for i, ci in enumerate(unsat):
            pos_u[ci] = i
        flips_used = 0
        aval_sum = 0.0
        aval_cnt = 0

        def flip_v(v: int):
            ov = assign[v]
            assign[v] = 1 - ov
            for ci, sgn in occ[v]:
                was = (sgn == 1 and ov == 1) or (sgn == -1 and ov == 0)
                if was:
                    sat_cnt[ci] -= 1
                    if sat_cnt[ci] == 0:
                        pos_u[ci] = len(unsat)
                        unsat.append(ci)
                else:
                    if sat_cnt[ci] == 0:
                        p = pos_u[ci]
                        last = unsat.pop()
                        if p < len(unsat):
                            unsat[p] = last
                            pos_u[last] = p
                        pos_u[ci] = -1
                    sat_cnt[ci] += 1

        while flips_used < max_flips:
            if not unsat:
                assert verify_bool_list(clauses, assign)
                return True, flips_used, (time.perf_counter() - t0) * 1000.0, 0.0
            # Trigger a diffusionless martensitic shear chain up to length 4
            e0 = len(unsat)
            ci = unsat[rng.randrange(len(unsat))]
            c = clauses[ci]
            # Seed variable with minimum break
            v0 = min((abs(l) - 1 for l in c), key=lambda v: sum(
                1 for cj, sg in occ[v] if sat_cnt[cj] == 1 and ((sg == 1 and assign[v] == 1) or (sg == -1 and assign[v] == 0))
            ))
            if rng.random() < 0.25:
                v0 = abs(c[rng.randrange(3)]) - 1
            chain = [v0]
            in_chain = {v0}
            flip_v(v0)
            flips_used += 1
            best_len = 1
            best_e = len(unsat)
            # Propagate shear along newly strained clauses up to 3 more variables
            for _ in range(3):
                if not unsat or flips_used >= max_flips:
                    break
                # Pick a newly broken clause touching the last flipped variable
                last_v = chain[-1]
                broken_nb = [cj for cj, _ in occ[last_v] if sat_cnt[cj] == 0]
                if not broken_nb:
                    break
                cj = broken_nb[rng.randrange(len(broken_nb))]
                cands = [abs(l) - 1 for l in clauses[cj] if (abs(l) - 1) not in in_chain]
                if not cands:
                    break
                vn = min(cands, key=lambda v: sum(
                    1 for ck, sg in occ[v] if sat_cnt[ck] == 1 and ((sg == 1 and assign[v] == 1) or (sg == -1 and assign[v] == 0))
                ))
                flip_v(vn)
                flips_used += 1
                chain.append(vn)
                in_chain.add(vn)
                if len(unsat) <= best_e:
                    best_e = len(unsat)
                    best_len = len(chain)
            # Keep prefix of shear achieving best energy (or accept whole step with small prob)
            if best_e > e0 and rng.random() > 0.28:
                keep = 1  # keep seed move to avoid freeze
            else:
                keep = best_len
            while len(chain) > keep:
                flip_v(chain.pop())
            if flips_used >= max_flips // 2:
                aval_sum += len(unsat) / m
                aval_cnt += 1
        return False, flips_used, (time.perf_counter() - t0) * 1000.0, aval_sum / max(1, aval_cnt)

    # ---- M09: Caputo Fractional Power-Law Memory (alpha = 0.65) ----
    if concept == "M09_CaputoFractional":
        alpha = 0.65
        H = 20
        # Grunwald-Letnikov / Caputo power-law kernel weights
        gl_w = [((k + 1) ** (1.0 - alpha) - k ** (1.0 - alpha)) for k in range(H)]
        gl_norm = sum(gl_w)
        gl_w = [x / gl_norm for x in gl_w]
        s = [rng.uniform(-0.85, 0.85) for _ in range(n)]
        hist_f: deque = deque(maxlen=H)
        w = [1.0] * m
        obs_acc = 0.0
        for step in range(steps):
            f_now = [0.0] * n
            unsat_cnt = 0
            for idx, (v0, c0, v1, c1, v2, c2) in enumerate(flat):
                u0 = 0.5 * (1.0 - c0 * s[v0])
                u1 = 0.5 * (1.0 - c1 * s[v1])
                u2 = 0.5 * (1.0 - c2 * s[v2])
                mm = min(u0, u1, u2)
                if mm >= 0.5:
                    unsat_cnt += 1
                    w[idx] = min(25.0, w[idx] + 0.4)
                else:
                    w[idx] = max(0.5, w[idx] * 0.992)
                g = w[idx] * mm
                f_now[v0] += c0 * g * u1 * u2
                f_now[v1] += c1 * g * u0 * u2
                f_now[v2] += c2 * g * u0 * u1
            if unsat_cnt == 0:
                if verify_bool_list(clauses, [1 if x > 0 else 0 for x in s]):
                    return True, step + 1, (time.perf_counter() - t0) * 1000.0, 0.0
            hist_f.appendleft(f_now)
            # Fractional integral convolution over power-law history
            ds = [0.0] * n
            hlen = len(hist_f)
            for k in range(hlen):
                wk = gl_w[k]
                fk = hist_f[k]
                for i in range(n):
                    ds[i] += wk * fk[i]
            max_ds = max((abs(x) for x in ds), default=1.0)
            h = 0.30 / (1.0 + 0.4 * max_ds)
            drift = 0.0
            for i in range(n):
                ns = s[i] + h * ds[i]
                ns = 1.0 if ns > 1.0 else (-1.0 if ns < -1.0 else ns)
                drift += abs(ns - s[i])
                s[i] = ns
            if step >= half:
                obs_acc += drift / n
        return False, steps, (time.perf_counter() - t0) * 1000.0, obs_acc / max(1, steps - half)

    # ---- M10: Bacterial Quorum Sensing ----
    if concept == "M10_QuorumSensing":
        nbrs, _ = build_var_adj(n, clauses)
        s = [rng.uniform(-0.85, 0.85) for _ in range(n)]
        q_sig = [0.0] * n  # local autoinducer concentration
        w = [1.0] * m
        obs_acc = 0.0
        for step in range(steps):
            ds = [0.0] * n
            unsat_cnt = 0
            emit = [0.0] * n
            for idx, (v0, c0, v1, c1, v2, c2) in enumerate(flat):
                u0 = 0.5 * (1.0 - c0 * s[v0])
                u1 = 0.5 * (1.0 - c1 * s[v1])
                u2 = 0.5 * (1.0 - c2 * s[v2])
                mm = min(u0, u1, u2)
                if mm >= 0.5:
                    unsat_cnt += 1
                    w[idx] = min(25.0, w[idx] + 0.4)
                    emit[v0] += 1.0
                    emit[v1] += 1.0
                    emit[v2] += 1.0
                else:
                    w[idx] = max(0.5, w[idx] * 0.992)
                g = w[idx] * (0.15 + mm)
                ds[v0] += c0 * g * u1 * u2
                ds[v1] += c1 * g * u0 * u2
                ds[v2] += c2 * g * u0 * u1
            if unsat_cnt == 0:
                if verify_bool_list(clauses, [1 if x > 0 else 0 for x in s]):
                    return True, step + 1, (time.perf_counter() - t0) * 1000.0, 0.0
            # Diffuse autoinducer across neighborhood
            q_new = [0.0] * n
            for i in range(n):
                nb = nbrs[i]
                nb_q = (sum(q_sig[j] for j in nb) / len(nb)) if nb else 0.0
                q_new[i] = 0.65 * q_sig[i] + 0.25 * nb_q + 0.35 * emit[i]
            q_sig = q_new
            q_thresh = statistics.median(q_sig)
            max_ds = max((abs(x) for x in ds), default=1.0)
            h = 0.28 / (1.0 + 0.35 * max_ds)
            for i in range(n):
                # Biofilm high-gain switch above quorum threshold; gentle drift below
                gain = 1.65 if q_sig[i] >= q_thresh else 0.30
                ns = s[i] + h * gain * ds[i]
                s[i] = 1.0 if ns > 1.0 else (-1.0 if ns < -1.0 else ns)
            if step >= half:
                obs_acc += sum(q_sig) / n
        return False, steps, (time.perf_counter() - t0) * 1000.0, obs_acc / max(1, steps - half)

    # ---- M11: Red Queen Host-Parasite Co-evolution ----
    if concept == "M11_RedQueenCoev":
        _, occ = build_var_adj(n, clauses)
        n_hosts = 5
        hosts = [[rng.randint(0, 1) for _ in range(n)] for _ in range(n_hosts)]
        para_w = [1.0] * m  # parasite virulence per clause
        flips_per_round = max(4, (steps * 10) // (60 * n_hosts))
        rounds = (steps * 10) // (flips_per_round * n_hosts)
        obs_acc = 0.0
        total_flips = 0
        for rd in range(rounds):
            clause_fail = [0] * m
            for h_idx in range(n_hosts):
                assign = hosts[h_idx]
                sat_cnt, unsat = _count_unsat_and_breaks(clauses, assign, occ)
                for _ in range(flips_per_round):
                    if not unsat:
                        assert verify_bool_list(clauses, assign)
                        return True, total_flips, (time.perf_counter() - t0) * 1000.0, 0.0
                    total_flips += 1
                    # Pick virulent unsatisfied clause
                    ci = max(rng.sample(unsat, min(3, len(unsat))), key=lambda c_i: para_w[c_i])
                    c = clauses[ci]
                    if rng.random() < 0.28:
                        vp = abs(c[rng.randrange(3)]) - 1
                    else:
                        vp = min((abs(l) - 1 for l in c), key=lambda v: sum(
                            para_w[cj] for cj, sg in occ[v]
                            if sat_cnt[cj] == 1 and ((sg == 1 and assign[v] == 1) or (sg == -1 and assign[v] == 0))
                        ))
                    ov = assign[vp]
                    assign[vp] = 1 - ov
                    for cj, sg in occ[vp]:
                        was = (sg == 1 and ov == 1) or (sg == -1 and ov == 0)
                        if was:
                            sat_cnt[cj] -= 1
                            if sat_cnt[cj] == 0:
                                unsat.append(cj)
                        else:
                            if sat_cnt[cj] == 0:
                                unsat.remove(cj)
                            sat_cnt[cj] += 1
                if not unsat:
                    assert verify_bool_list(clauses, assign)
                    return True, total_flips, (time.perf_counter() - t0) * 1000.0, 0.0
                for ci in unsat:
                    clause_fail[ci] += 1
            # Parasite evolution: amplify clauses defeating multiple hosts
            s_w = 0.0
            for ci in range(m):
                para_w[ci] = para_w[ci] * 0.90 + 0.6 * clause_fail[ci]
                s_w += para_w[ci]
            inv_sw = m / (s_w + 1e-12)
            para_w = [x * inv_sw for x in para_w]
            # Host selection: replace worst host with mutated best host
            host_scores = [sum(1 for ci, c in enumerate(clauses) if not any(
                (l > 0 and h[abs(l) - 1] == 1) or (l < 0 and h[abs(l) - 1] == 0) for l in c
            )) for h in hosts]
            best_i = min(range(n_hosts), key=lambda i: host_scores[i])
            worst_i = max(range(n_hosts), key=lambda i: host_scores[i])
            if best_i != worst_i:
                child = list(hosts[best_i])
                for _ in range(max(1, n // 15)):
                    idx_m = rng.randrange(n)
                    child[idx_m] ^= 1
                hosts[worst_i] = child
            if rd >= rounds // 2:
                # Parasite entropy observable
                ent = -sum((x / m) * math.log(max(x / m, 1e-12)) for x in para_w)
                obs_acc += ent
        return False, total_flips, (time.perf_counter() - t0) * 1000.0, obs_acc / max(1, rounds - rounds // 2)

    # ---- M12: Walrasian Tatonnement Market Clearing ----
    if concept == "M12_WalrasTatonnement":
        # Prices p_pos[v], p_neg[v] >= 0 for truth supply of literals
        p_pos = [rng.uniform(0.4, 0.6) for _ in range(n)]
        p_neg = [rng.uniform(0.4, 0.6) for _ in range(n)]
        obs_acc = 0.0
        for step in range(steps):
            assign = [1 if p_pos[v] >= p_neg[v] else 0 for v in range(n)]
            ex_pos = [0.0] * n
            ex_neg = [0.0] * n
            unsat_cnt = 0
            for idx, (v0, c0, v1, c1, v2, c2) in enumerate(flat):
                sat0 = (c0 > 0 and assign[v0] == 1) or (c0 < 0 and assign[v0] == 0)
                sat1 = (c1 > 0 and assign[v1] == 1) or (c1 < 0 and assign[v1] == 0)
                sat2 = (c2 > 0 and assign[v2] == 1) or (c2 < 0 and assign[v2] == 0)
                sc = (1 if sat0 else 0) + (1 if sat1 else 0) + (1 if sat2 else 0)
                if sc == 0:
                    unsat_cnt += 1
                    # Excess demand distributed inversely to opposing literal's price
                    lits = ((v0, c0), (v1, c1), (v2, c2))
                    wts = []
                    for vj, cj in lits:
                        opp_p = p_neg[vj] if cj > 0 else p_pos[vj]
                        wts.append(1.0 / (0.25 + opp_p))
                    sw = sum(wts)
                    for (vj, cj), wt in zip(lits, wts):
                        if cj > 0:
                            ex_pos[vj] += 1.5 * wt / sw
                        else:
                            ex_neg[vj] += 1.5 * wt / sw
                elif sc >= 2:
                    # Excess supply lowers price of abundant satisfied literals slightly
                    for vj, cj, sj in ((v0, c0, sat0), (v1, c1, sat1), (v2, c2, sat2)):
                        if sj:
                            if cj > 0:
                                ex_pos[vj] -= 0.04
                            else:
                                ex_neg[vj] -= 0.04
            if unsat_cnt == 0:
                assert verify_bool_list(clauses, assign)
                return True, step + 1, (time.perf_counter() - t0) * 1000.0, 0.0
            # Walrasian price update with small noise to break tie equilibrium
            eta = 0.22
            for v in range(n):
                p_pos[v] = max(0.05, 0.96 * p_pos[v] + eta * ex_pos[v] + rng.uniform(-0.015, 0.015))
                p_neg[v] = max(0.05, 0.96 * p_neg[v] + eta * ex_neg[v] + rng.uniform(-0.015, 0.015))
                tot = p_pos[v] + p_neg[v]
                p_pos[v] /= tot
                p_neg[v] /= tot
            if step >= half:
                obs_acc += unsat_cnt / m
        return False, steps, (time.perf_counter() - t0) * 1000.0, obs_acc / max(1, steps - half)

    # ---- M13: Kalman Filter State & Velocity Estimator ----
    if concept == "M13_KalmanConflict":
        x_hat = [rng.uniform(-0.85, 0.85) for _ in range(n)]
        v_hat = [0.0] * n
        p00 = [0.5] * n
        p01 = [0.0] * n
        p11 = [0.2] * n
        w = [1.0] * m
        q_proc = 0.04
        r_meas = 0.25
        obs_acc = 0.0
        for step in range(steps):
            ds = [0.0] * n
            unsat_cnt = 0
            for idx, (v0, c0, v1, c1, v2, c2) in enumerate(flat):
                u0 = 0.5 * (1.0 - c0 * x_hat[v0])
                u1 = 0.5 * (1.0 - c1 * x_hat[v1])
                u2 = 0.5 * (1.0 - c2 * x_hat[v2])
                mm = min(u0, u1, u2)
                if mm >= 0.5:
                    unsat_cnt += 1
                    w[idx] = min(25.0, w[idx] + 0.4)
                else:
                    w[idx] = max(0.5, w[idx] * 0.992)
                g = w[idx] * mm
                ds[v0] += c0 * g * u1 * u2
                ds[v1] += c1 * g * u0 * u2
                ds[v2] += c2 * g * u0 * u1
            if unsat_cnt == 0:
                if verify_bool_list(clauses, [1 if x > 0 else 0 for x in x_hat]):
                    return True, step + 1, (time.perf_counter() - t0) * 1000.0, 0.0
            max_ds = max((abs(x) for x in ds), default=1.0)
            h = 0.30 / (1.0 + 0.4 * max_ds)
            innov_sq = 0.0
            for i in range(n):
                # Predict step (dt=1)
                xp = x_hat[i] + 0.35 * v_hat[i]
                vp = 0.70 * v_hat[i]
                np00 = p00[i] + 0.7 * p01[i] + 0.1225 * p11[i] + q_proc
                np01 = 0.7 * p01[i] + 0.245 * p11[i]
                np11 = 0.49 * p11[i] + q_proc
                # Measurement = noisy gradient target z = clip(x_hat + h*ds)
                z = x_hat[i] + h * ds[i]
                if z > 1.0: z = 1.0
                elif z < -1.0: z = -1.0
                innov = z - xp
                innov_sq += innov * innov
                S = np00 + r_meas
                k0 = np00 / S
                k1 = np01 / S
                nx = xp + k0 * innov
                nv = vp + k1 * innov
                x_hat[i] = 1.0 if nx > 1.0 else (-1.0 if nx < -1.0 else nx)
                v_hat[i] = 1.0 if nv > 1.0 else (-1.0 if nv < -1.0 else nv)
                p00[i] = (1.0 - k0) * np00
                p01[i] = (1.0 - k0) * np01
                p11[i] = np11 - k1 * np01
            if step >= half:
                obs_acc += innov_sq / n
        return False, steps, (time.perf_counter() - t0) * 1000.0, obs_acc / max(1, steps - half)

    # ---- M14: Iterative Turbo Extrinsic LLR Interleaving ----
    if concept == "M14_TurboInterleave":
        # Partition clauses into two interleaved sub-codes A and B
        perm = list(range(m))
        rng.shuffle(perm)
        code_a = [flat[i] for i in perm[: m // 2]]
        code_b = [flat[i] for i in perm[m // 2 :]]
        l_ext_a = [rng.uniform(-0.4, 0.4) for _ in range(n)]
        l_ext_b = [rng.uniform(-0.4, 0.4) for _ in range(n)]
        w_a = [1.0] * len(code_a)
        w_b = [1.0] * len(code_b)
        obs_acc = 0.0

        def decode_half(sub_code, sub_w, prior_llr):
            post = [0.0] * n
            for idx, (v0, c0, v1, c1, v2, c2) in enumerate(sub_code):
                # Probability literal is false under prior_llr
                p0 = 1.0 / (1.0 + math.exp(max(-12.0, min(12.0, c0 * prior_llr[v0]))))
                p1 = 1.0 / (1.0 + math.exp(max(-12.0, min(12.0, c1 * prior_llr[v1]))))
                p2 = 1.0 / (1.0 + math.exp(max(-12.0, min(12.0, c2 * prior_llr[v2]))))
                viol = p0 * p1 * p2
                if viol > 0.125:
                    sub_w[idx] = min(15.0, sub_w[idx] + 0.15)
                else:
                    sub_w[idx] = max(0.5, sub_w[idx] * 0.992)
                # Extrinsic LLR message from clause to each variable (excluding self-p)
                post[v0] += c0 * sub_w[idx] * p1 * p2
                post[v1] += c1 * sub_w[idx] * p0 * p2
                post[v2] += c2 * sub_w[idx] * p0 * p1
            return post

        for step in range(steps):
            # Half-iteration A -> extrinsic to B
            raw_a = decode_half(code_a, w_a, l_ext_b)
            for i in range(n):
                l_ext_a[i] = max(-6.0, min(6.0, 0.55 * l_ext_a[i] + 0.45 * raw_a[i] + rng.uniform(-0.08, 0.08)))
            # Half-iteration B -> extrinsic to A
            raw_b = decode_half(code_b, w_b, l_ext_a)
            for i in range(n):
                l_ext_b[i] = max(-6.0, min(6.0, 0.55 * l_ext_b[i] + 0.45 * raw_b[i] + rng.uniform(-0.08, 0.08)))
            comb = [l_ext_a[i] + l_ext_b[i] for i in range(n)]
            assign = [1 if x > 0.0 else 0 for x in comb]
            if verify_bool_list(clauses, assign):
                return True, step + 1, (time.perf_counter() - t0) * 1000.0, 0.0
            if step >= half:
                # Extrinsic discrepancy between the two interleaved turbo decoders
                disc = sum(abs(l_ext_a[i] - l_ext_b[i]) for i in range(n)) / n
                obs_acc += disc
        return False, steps, (time.perf_counter() - t0) * 1000.0, obs_acc / max(1, steps - half)

    # ---- M15: Cuckoo Hashing Hot-Conflict Eviction ----
    if concept == "M15_CuckooConflict":
        max_flips = steps * 10
        _, occ = build_var_adj(n, clauses)
        assign = [rng.randint(0, 1) for _ in range(n)]
        sat_cnt, unsat = _count_unsat_and_breaks(clauses, assign, occ)
        pos_u = [-1] * m
        for i, ci in enumerate(unsat):
            pos_u[ci] = i
        # Two cuckoo tables holding hot conflict clauses
        B_sz = max(8, n // 2)
        T1 = [-1] * B_sz
        T2 = [-1] * B_sz
        hot_set: Set[int] = set()
        evictions = 0
        obs_acc = 0.0
        half_f = max_flips // 2

        def cuckoo_insert(ci: int):
            nonlocal evictions
            if ci in hot_set:
                return
            cur = ci
            for kick in range(6):
                c = clauses[cur]
                h1 = (abs(c[0]) * 131 + abs(c[1]) * 17) % B_sz
                if T1[h1] == -1:
                    T1[h1] = cur
                    hot_set.add(cur)
                    return
                # Evict from T1 to T2
                old = T1[h1]
                T1[h1] = cur
                hot_set.add(cur)
                evictions += 1
                cur = old
                c2 = clauses[cur]
                h2 = (abs(c2[1]) * 257 + abs(c2[2]) * 31) % B_sz
                if T2[h2] == -1:
                    T2[h2] = cur
                    return
                old2 = T2[h2]
                T2[h2] = cur
                evictions += 1
                cur = old2
            # Drop last evicted clause from hot set
            hot_set.discard(cur)

        def flip_v(v: int):
            ov = assign[v]
            assign[v] = 1 - ov
            for ci, sgn in occ[v]:
                was = (sgn == 1 and ov == 1) or (sgn == -1 and ov == 0)
                if was:
                    sat_cnt[ci] -= 1
                    if sat_cnt[ci] == 0:
                        pos_u[ci] = len(unsat)
                        unsat.append(ci)
                else:
                    if sat_cnt[ci] == 0:
                        p = pos_u[ci]
                        last = unsat.pop()
                        if p < len(unsat):
                            unsat[p] = last
                            pos_u[last] = p
                        pos_u[ci] = -1
                    sat_cnt[ci] += 1

        for fl in range(max_flips):
            if not unsat:
                assert verify_bool_list(clauses, assign)
                return True, fl, (time.perf_counter() - t0) * 1000.0, 0.0
            ci = unsat[rng.randrange(len(unsat))]
            cuckoo_insert(ci)
            c = clauses[ci]
            if rng.random() < 0.22:
                v_pick = abs(c[rng.randrange(3)]) - 1
            else:
                # Minimize weighted breaks where clauses inside the Cuckoo hot nests cost 3.5x
                v_pick = min((abs(l) - 1 for l in c), key=lambda v: sum(
                    (3.5 if cj in hot_set else 1.0) for cj, sg in occ[v]
                    if sat_cnt[cj] == 1 and ((sg == 1 and assign[v] == 1) or (sg == -1 and assign[v] == 0))
                ))
            flip_v(v_pick)
            if fl >= half_f:
                obs_acc += len(unsat) / m
        return False, max_flips, (time.perf_counter() - t0) * 1000.0, (obs_acc / max(1, max_flips - half_f)) + 0.0001 * evictions

    raise ValueError(f"Unknown concept: {concept}")


# ============================================================================
# 2. LEAGUE 2 & STEP 3: 100% SOUND MODULATED 2WL-CDCL ENGINE
#    Supports any single mechanism M01..M15 OR any pairwise/triple cocktail!
# ============================================================================

def _luby(i: int) -> int:
    k = 1
    while (1 << k) - 1 < i:
        k += 1
    if i == (1 << k) - 1:
        return 1 << (k - 1)
    return _luby(i - (1 << (k - 1)) + 1)


def solve_cdcl_modulated(
    n_vars: int,
    clauses: Sequence[Clause],
    mods: Set[str],
    max_conflicts: int = 120000,
    timeout_sec: float = 20.0,
    restart_base: int = 100,
) -> db.SolveResult:
    """
    100% SOUND 2WL-CDCL engine with composable cross-scientific modulators (`mods`).
    - When `mods == set()`, reproduces exact baseline `diamond_bench.solve_cdcl_2wl`.
    - Never removes original clauses, never removes active reason clauses, never adds
      unsound clauses. Every SAT model is strictly verified before returning.
    """
    t0 = time.perf_counter()
    use_m01 = "M01_EpigeneticMethyl" in mods
    use_m02 = "M02_HillCooperativity" in mods
    use_m03 = "M03_LateralInhibition" in mods
    use_m04 = "M04_RefractoryApoptosis" in mods
    use_m05 = "M05_FabryPerotPhase" in mods
    use_m06 = "M06_ParametricResonance" in mods
    use_m07 = "M07_CahnHilliard" in mods
    use_m08 = "M08_MartensiticAvalanche" in mods
    use_m09 = "M09_CaputoFractional" in mods
    use_m10 = "M10_QuorumSensing" in mods
    use_m11 = "M11_RedQueenCoev" in mods
    use_m12 = "M12_WalrasTatonnement" in mods
    use_m13 = "M13_KalmanConflict" in mods
    use_m14 = "M14_TurboInterleave" in mods
    use_m15 = "M15_CuckooConflict" in mods

    val = [0] * (n_vars + 1)
    level = [0] * (n_vars + 1)
    reason: List[Optional[int]] = [None] * (n_vars + 1)
    phase = [-1] * (n_vars + 1)
    activity = [0.0] * (n_vars + 1)
    var_inc = 1.0
    var_decay = 0.95

    db_cl: List[List[int]] = []
    cl_alive: List[bool] = []
    cl_is_learnt: List[bool] = []
    cl_lbd: List[int] = []
    cl_virulence: List[float] = []
    cl_last_used: List[int] = []
    watches: Dict[int, List[int]] = defaultdict(list)

    trail: List[int] = []
    trail_lim: List[int] = []
    qhead = 0

    # --- Per-mechanism state ---
    # M01: Epigenetic methylation
    meth = [0.0] * (n_vars + 1)
    # M02: Hill cooperativity short-clause participation
    short_deg = [0.0] * (n_vars + 1)
    # M04: Refractory timer per variable
    ref_until = [0] * (n_vars + 1)
    # M05: Fabry-Perot complex phasor per variable
    ph_re = [-0.5] * (n_vars + 1)
    ph_im = [0.0] * (n_vars + 1)
    # M07: Cahn-Hilliard variable graph & smoothed activity
    ch_nbrs: List[Set[int]] = [set() for _ in range(n_vars + 1)]
    ch_smooth = [0.0] * (n_vars + 1)
    # M09: Caputo 4-scale Prony exponential memory bank
    cap_a = [[0.0] * (n_vars + 1) for _ in range(4)]
    cap_dec = (0.72, 0.90, 0.97, 0.994)
    cap_inc = [1.0, 1.0, 1.0, 1.0]
    cap_w = (0.38, 0.28, 0.20, 0.14)
    # M10: Quorum sensing LBD EMAs
    lbd_fast = 3.0
    lbd_slow = 3.0
    lbd_act = [0.0] * (n_vars + 1)
    # M11: Red Queen per-var host defense priority
    rq_boost = [0.0] * (n_vars + 1)
    rq_flip_toggle = False
    # M12: Walras literal shadow prices
    p_pos = [0.5] * (n_vars + 1)
    p_neg = [0.5] * (n_vars + 1)
    # M13: Kalman state (act, vel) per variable + global LBD Kalman
    kf_x = [0.0] * (n_vars + 1)
    kf_v = [0.0] * (n_vars + 1)
    kf_lbd_x = 3.0
    kf_lbd_p = 1.0
    # M14: Turbo dual-bank activities
    tb_a = [0.1] * (n_vars + 1)
    tb_b = [0.1] * (n_vars + 1)
    tb_inc_a = 1.0
    tb_inc_b = 1.0
    # M15: Cuckoo learned-clause eviction tables
    cuck_sz = max(64, n_vars * 4)
    cuck_t1 = [-1] * cuck_sz
    cuck_t2 = [-1] * cuck_sz

    def lit_val(lit: int) -> int:
        v = val[abs(lit)]
        return v if lit > 0 else -v

    def assign(lit: int, dl: int, reas: Optional[int]) -> bool:
        v = abs(lit)
        s = 1 if lit > 0 else -1
        if val[v] != 0:
            return val[v] == s
        val[v] = s
        level[v] = dl
        reason[v] = reas
        phase[v] = s
        trail.append(lit)
        return True

    def backtrack(target_dl: int):
        nonlocal qhead
        while len(trail_lim) > target_dl:
            lim = trail_lim.pop()
            while len(trail) > lim:
                lit = trail.pop()
                v = abs(lit)
                val[v] = 0
                reason[v] = None
        qhead = len(trail)

    # Load original clauses
    for c in clauses:
        cl = list(c)
        if len(cl) == 0:
            return db.SolveResult("UNSAT", 0, 0, 0, (time.perf_counter() - t0) * 1000.0)
        if len(cl) == 1:
            if not assign(cl[0], 0, None):
                return db.SolveResult("UNSAT", 0, 0, 0, (time.perf_counter() - t0) * 1000.0)
            continue
        cid = len(db_cl)
        db_cl.append(cl)
        cl_alive.append(True)
        cl_is_learnt.append(False)
        cl_lbd.append(0)
        cl_virulence.append(1.0)
        cl_last_used.append(0)
        watches[cl[0]].append(cid)
        watches[cl[1]].append(cid)
        for lit in cl:
            v = abs(lit)
            activity[v] += 0.1
            if use_m02 and len(cl) <= 3:
                short_deg[v] += (2.0 if len(cl) == 2 else 1.0)
            if use_m12:
                if lit > 0:
                    p_pos[v] += 0.05
                else:
                    p_neg[v] += 0.05
        if use_m07 and len(cl) <= 4:
            vs = [abs(l) for l in cl]
            for i in range(len(vs)):
                for j in range(i + 1, len(vs)):
                    ch_nbrs[vs[i]].add(vs[j])
                    ch_nbrs[vs[j]].add(vs[i])

    n_orig_db = len(db_cl)
    propagations = 0
    conflicts = 0
    decisions = 0
    learned_count = 0

    def propagate() -> Optional[int]:
        nonlocal qhead, propagations
        dl = len(trail_lim)
        while qhead < len(trail):
            p = trail[qhead]
            qhead += 1
            propagations += 1
            false_lit = -p
            wlist = watches[false_lit]
            i = 0
            while i < len(wlist):
                cid = wlist[i]
                if not cl_alive[cid]:
                    wlist[i] = wlist[-1]
                    wlist.pop()
                    continue
                cl = db_cl[cid]
                if cl[0] == false_lit:
                    cl[0], cl[1] = cl[1], cl[0]
                first = cl[0]
                if lit_val(first) == 1:
                    i += 1
                    continue
                found = False
                for k in range(2, len(cl)):
                    if lit_val(cl[k]) != -1:
                        cl[1], cl[k] = cl[k], cl[1]
                        watches[cl[1]].append(cid)
                        wlist[i] = wlist[-1]
                        wlist.pop()
                        found = True
                        break
                if found:
                    continue
                if lit_val(first) == -1:
                    return cid
                assign(first, dl, cid)
                i += 1
        return None

    def bump(v: int, bank_parity: int = 0):
        nonlocal var_inc, tb_inc_a, tb_inc_b
        activity[v] += var_inc
        if activity[v] > 1e100:
            for k in range(1, n_vars + 1):
                activity[k] *= 1e-100
            var_inc *= 1e-100
        if use_m09:
            for b in range(4):
                cap_a[b][v] += cap_inc[b]
                if cap_a[b][v] > 1e100:
                    for k in range(1, n_vars + 1):
                        cap_a[b][k] *= 1e-100
                    cap_inc[b] *= 1e-100
        if use_m14:
            if bank_parity == 0:
                tb_a[v] += tb_inc_a
                if tb_a[v] > 1e100:
                    for k in range(1, n_vars + 1):
                        tb_a[k] *= 1e-100
                    tb_inc_a *= 1e-100
            else:
                tb_b[v] += tb_inc_b
                if tb_b[v] > 1e100:
                    for k in range(1, n_vars + 1):
                        tb_b[k] *= 1e-100
                    tb_inc_b *= 1e-100

    def is_reason_clause(cid: int) -> bool:
        cl = db_cl[cid]
        for l in cl[:2]:
            if reason[abs(l)] == cid:
                return True
        return False

    def try_delete_learnt(cid: int) -> bool:
        if cid < n_orig_db or not cl_alive[cid] or not cl_is_learnt[cid]:
            return False
        if cl_lbd[cid] <= 2 or len(db_cl[cid]) <= 2:
            return False
        if is_reason_clause(cid):
            return False
        cl_alive[cid] = False
        return True

    def cuckoo_insert_learnt(cid: int):
        cl = db_cl[cid]
        cur = cid
        for _ in range(5):
            c = db_cl[cur]
            h1 = (abs(c[0]) * 131 + abs(c[1]) * 17) % cuck_sz
            if cuck_t1[h1] == -1 or not cl_alive[cuck_t1[h1]]:
                cuck_t1[h1] = cur
                return
            old = cuck_t1[h1]
            cuck_t1[h1] = cur
            cur = old
            c2 = db_cl[cur]
            h2 = (abs(c2[0]) * 257 + abs(c2[1]) * 31) % cuck_sz
            if cuck_t2[h2] == -1 or not cl_alive[cuck_t2[h2]]:
                cuck_t2[h2] = cur
                return
            old2 = cuck_t2[h2]
            cuck_t2[h2] = cur
            cur = old2
        # Final evictee gets safely pruned if non-glue & non-reason
        if cl_lbd[cur] > 3:
            try_delete_learnt(cur)

    def analyze(confl_cid: int) -> Tuple[List[int], int, int, List[int]]:
        dl = len(trail_lim)
        seen = [False] * (n_vars + 1)
        involved: List[int] = []
        learnt: List[int] = [0]
        counter = 0
        p = 0
        idx = len(trail) - 1
        cid: Optional[int] = confl_cid
        bank_p = conflicts & 1
        while True:
            assert cid is not None
            cl = db_cl[cid]
            cl_last_used[cid] = conflicts
            if use_m11:
                cl_virulence[cid] += 1.0
            start = 1 if p != 0 else 0
            for j in range(start, len(cl)):
                q = cl[j]
                v = abs(q)
                if not seen[v] and level[v] > 0:
                    seen[v] = True
                    involved.append(v)
                    bump(v, bank_p)
                    if use_m12:
                        # Literal q was falsified -> opposing literal (-q) is in excess demand
                        if q > 0:
                            p_pos[v] += 0.25
                        else:
                            p_neg[v] += 0.25
                    if level[v] == dl:
                        counter += 1
                    else:
                        learnt.append(q)
            while True:
                p = trail[idx]
                idx -= 1
                if seen[abs(p)]:
                    break
            seen[abs(p)] = False
            counter -= 1
            if counter == 0:
                break
            cid = reason[abs(p)]
        learnt[0] = -p
        # Compute LBD (number of distinct decision levels)
        lbd_set = {level[abs(l)] for l in learnt if level[abs(l)] > 0}
        lbd = max(1, len(lbd_set))
        if len(learnt) == 1:
            return learnt, 0, 1, involved
        best_i = 1
        best_lv = level[abs(learnt[1])]
        for i in range(2, len(learnt)):
            lv = level[abs(learnt[i])]
            if lv > best_lv:
                best_lv = lv
                best_i = i
        learnt[1], learnt[best_i] = learnt[best_i], learnt[1]
        return learnt, best_lv, lbd, involved

    def martensitic_shear_pick(top_vars: List[int]) -> Optional[int]:
        """
        100% SOUND M08 Martensitic Collective Shear Probe at low decision depth (dl <= 3).
        Probes top strained variables:
          - At dl == 0: if assigning `lit` hits conflict, soundly learns `-lit` at level 0!
          - At dl > 0: if assigning `lit` hits conflict, immediately returns `lit` to force
            normal 1-UIP conflict analysis (100% sound conflict-forcing!).
          - Otherwise returns the literal maximizing collective shear propagation wave!
        """
        nonlocal qhead
        cur_dl = len(trail_lim)
        best_lit = None
        best_wave = -1.0
        for v in top_vars:
            if val[v] != 0:
                continue
            waves = [0, 0]
            for s_idx, lit in enumerate((v, -v)):
                saved_q = qhead
                trail_lim.append(len(trail))
                assign(lit, cur_dl + 1, None)
                t_before = len(trail)
                confl = propagate()
                wave_sz = len(trail) - t_before
                backtrack(cur_dl)
                qhead = saved_q
                if confl is not None:
                    if cur_dl == 0:
                        # Sound level-0 failed literal!
                        if not assign(-lit, 0, None):
                            return 0  # Signals immediate UNSAT at level 0!
                        if propagate() is not None:
                            return 0
                        return None  # Re-evaluate after level-0 propagation
                    else:
                        # Sound conflict-forcing at dl > 0!
                        return lit
                waves[s_idx] = wave_sz
            score = (waves[0] + 1) * (waves[1] + 1) + 0.1 * (waves[0] + waves[1])
            if score > best_wave:
                best_wave = score
                best_lit = v if (waves[0] >= waves[1]) else -v
        return best_lit

    if propagate() is not None:
        return db.SolveResult("UNSAT", 0, 0, propagations, (time.perf_counter() - t0) * 1000.0)

    restart_idx = 1
    next_restart = restart_base * _luby(restart_idx)
    conflicts_since_restart = 0

    while True:
        if conflicts >= max_conflicts or (conflicts & 63 == 0 and time.perf_counter() - t0 > timeout_sec):
            return db.SolveResult("TIMEOUT", conflicts, decisions, propagations, (time.perf_counter() - t0) * 1000.0, None, learned_count)

        # Compute composite decision scores for unassigned variables
        unassigned = [v for v in range(1, n_vars + 1) if val[v] == 0]
        if not unassigned:
            model = {v: (val[v] == 1) for v in range(1, n_vars + 1)}
            assert db.verify_model(clauses, model), "CDCL returned invalid SAT model!"
            return db.SolveResult("SAT", conflicts, decisions, propagations, (time.perf_counter() - t0) * 1000.0, model, learned_count)

        # Normalize base activity scale for nonlinear operators
        max_act = max(activity[v] for v in unassigned)
        inv_act = 1.0 / (max_act + 1e-12)
        if use_m09:
            max_cap = [max(cap_a[b][v] for v in unassigned) + 1e-12 for b in range(4)]
        if use_m14:
            max_ta = max(tb_a[v] for v in unassigned) + 1e-12
            max_tb = max(tb_b[v] for v in unassigned) + 1e-12
        biofilm_mode = use_m10 and (lbd_fast > 1.15 * lbd_slow)

        def score_var(v: int) -> float:
            sc = activity[v] * inv_act
            if use_m09:
                # Caputo multi-scale power-law memory score
                sc = sum(cap_w[b] * (cap_a[b][v] / max_cap[b]) for b in range(4))
            if use_m14:
                # Turbo extrinsic geometric product of dual interleaved banks
                na = tb_a[v] / max_ta
                nb = tb_b[v] / max_tb
                sc = 0.5 * sc + 0.5 * math.sqrt((na + 0.02) * (nb + 0.02))
            if use_m01:
                sc *= math.exp(-1.2 * meth[v])
            if use_m02:
                # Hill cooperativity n_H=3 with short-clause binding
                h_act = (sc ** 3) / (0.125 + sc ** 3)
                sc = 0.65 * h_act + 0.35 * sc + 0.03 * min(10.0, short_deg[v])
            if use_m05:
                coh = math.hypot(ph_re[v], ph_im[v])
                sc *= (0.85 + 0.30 * coh)
            if use_m07:
                sc = 0.72 * sc + 0.28 * ch_smooth[v]
            if use_m10 and biofilm_mode:
                sc += 0.35 * (lbd_act[v] / (max_act + 1e-12))
            if use_m11:
                sc += 0.25 * rq_boost[v]
            if use_m12:
                sc = 0.70 * sc + 0.30 * (p_pos[v] + p_neg[v]) / (1.0 + p_pos[v] + p_neg[v])
            if use_m13:
                sc = 0.65 * sc + 0.35 * max(0.0, kf_x[v] + 0.5 * kf_v[v])
            if use_m04 and conflicts < ref_until[v]:
                sc *= 0.35  # refractory attenuation
            return sc

        chosen_lit: Optional[int] = None
        if use_m08 and len(trail_lim) <= 3 and len(unassigned) > 1:
            top_k = sorted(unassigned, key=score_var, reverse=True)[:6]
            probe_res = martensitic_shear_pick(top_k)
            if probe_res == 0:
                return db.SolveResult("UNSAT", conflicts, decisions, propagations, (time.perf_counter() - t0) * 1000.0, None, learned_count)
            elif probe_res is None:
                # Level-0 unit was derived; loop to re-check unassigned
                continue
            else:
                chosen_lit = probe_res

        if chosen_lit is None:
            best_v = max(unassigned, key=score_var)
            # Determine polarity (phase)
            pol = phase[best_v]
            if use_m05 and abs(ph_re[best_v]) > 0.12:
                pol = 1 if ph_re[best_v] > 0 else -1
            if use_m12 and abs(p_pos[best_v] - p_neg[best_v]) > 0.05:
                pol = 1 if p_pos[best_v] > p_neg[best_v] else -1
            if use_m11 and rq_flip_toggle:
                pol = -pol
            chosen_lit = best_v if pol > 0 else -best_v

        decisions += 1
        if use_m04:
            ref_until[abs(chosen_lit)] = conflicts + 4
        trail_lim.append(len(trail))
        assign(chosen_lit, len(trail_lim), None)

        while True:
            confl = propagate()
            if confl is None:
                break
            conflicts += 1
            conflicts_since_restart += 1
            if len(trail_lim) == 0:
                return db.SolveResult("UNSAT", conflicts, decisions, propagations, (time.perf_counter() - t0) * 1000.0, None, learned_count)
            learnt, bt_dl, lbd, involved = analyze(confl)

            # --- Post-conflict modulator updates ---
            if use_m01:
                inv_set = set(involved)
                for v in range(1, n_vars + 1):
                    if v in inv_set:
                        meth[v] = max(0.0, meth[v] - 0.45)
                    elif val[v] != 0 and level[v] <= 2:
                        meth[v] = min(1.0, meth[v] + 0.04)
            if use_m03:
                # Lateral inhibition: dampen non-UIP literals in conflict clause slightly
                uip_v = abs(learnt[0])
                for l in learnt[1:]:
                    v = abs(l)
                    if v != uip_v:
                        activity[v] = max(0.0, activity[v] - 0.18 * var_inc)
            if use_m05:
                # Rotate Fabry-Perot phasor toward learned literal polarity
                w_lbd = 1.0 / max(1, lbd)
                for l in learnt:
                    v = abs(l)
                    s_l = 1.0 if l > 0 else -1.0
                    ph_re[v] = 0.85 * ph_re[v] + 0.15 * w_lbd * s_l
                    ph_im[v] = 0.85 * ph_im[v] + 0.15 * w_lbd * (1.0 - abs(ph_re[v]))
            if use_m10:
                lbd_fast = 0.82 * lbd_fast + 0.18 * lbd
                lbd_slow = 0.992 * lbd_slow + 0.008 * lbd
                w_q = var_inc / max(1.0, float(lbd))
                for v in involved:
                    lbd_act[v] += w_q
            if use_m11:
                if conflicts % 20 == 0:
                    for v in range(1, n_vars + 1):
                        rq_boost[v] *= 0.85
                v_boost = min(2.0, cl_virulence[confl] * 0.15)
                for v in involved:
                    rq_boost[v] += v_boost
            if use_m12 and conflicts % 15 == 0:
                for v in range(1, n_vars + 1):
                    p_pos[v] *= 0.92
                    p_neg[v] *= 0.92
            if use_m13:
                # 2-state Kalman update for involved variables + global LBD filter
                inv_set = set(involved)
                for v in inv_set:
                    xp = kf_x[v] + 0.4 * kf_v[v]
                    innov = 1.0 - xp
                    kf_x[v] = xp + 0.35 * innov
                    kf_v[v] = 0.75 * kf_v[v] + 0.18 * innov
                if conflicts % 10 == 0:
                    for v in range(1, n_vars + 1):
                        if v not in inv_set:
                            kf_x[v] *= 0.88
                            kf_v[v] *= 0.80
                # Global LBD Kalman filter
                pred_p = kf_lbd_p + 0.15
                kg = pred_p / (pred_p + 1.5)
                kf_lbd_x = kf_lbd_x + kg * (lbd - kf_lbd_x)
                kf_lbd_p = (1.0 - kg) * pred_p

            backtrack(bt_dl)
            if len(learnt) == 1:
                assign(learnt[0], 0, None)
            else:
                cid = len(db_cl)
                db_cl.append(learnt)
                cl_alive.append(True)
                cl_is_learnt.append(True)
                cl_lbd.append(lbd)
                cl_virulence.append(1.0)
                cl_last_used.append(conflicts)
                watches[learnt[0]].append(cid)
                watches[learnt[1]].append(cid)
                learned_count += 1
                if use_m02 and len(learnt) <= 3:
                    for l in learnt:
                        short_deg[abs(l)] += (1.5 if len(learnt) == 2 else 0.7)
                if use_m07 and len(learnt) <= 4:
                    vs = [abs(l) for l in learnt]
                    for i in range(len(vs)):
                        for j in range(i + 1, len(vs)):
                            ch_nbrs[vs[i]].add(vs[j])
                            ch_nbrs[vs[j]].add(vs[i])
                if use_m15:
                    cuckoo_insert_learnt(cid)
                assign(learnt[0], bt_dl, cid)

            # Decay updates
            eff_decay = var_decay
            if use_m06:
                # Mathieu parametric harmonic modulation of VSIDS decay
                eff_decay = 0.92 + 0.055 * math.cos(2.0 * math.pi * conflicts / 64.0)
            var_inc /= eff_decay
            if use_m09:
                for b in range(4):
                    cap_inc[b] /= cap_dec[b]
            if use_m14:
                if (conflicts & 1) == 0:
                    tb_inc_a /= 0.94
                else:
                    tb_inc_b /= 0.94

            # Periodic Cahn-Hilliard Laplacian spinodal smoothing of activity
            if use_m07 and conflicts % 30 == 0:
                m_a = max(activity[1:]) + 1e-12
                norm_a = [activity[v] / m_a for v in range(n_vars + 1)]
                for v in range(1, n_vars + 1):
                    nb = ch_nbrs[v]
                    nb_mean = (sum(norm_a[u] for u in nb) / len(nb)) if nb else norm_a[v]
                    # Double-well + Laplacian diffusion
                    lap = nb_mean - norm_a[v]
                    ch_smooth[v] = max(0.0, norm_a[v] + 0.30 * lap + 0.15 * norm_a[v] * (1.0 - norm_a[v]))

            # Periodic Synaptic Apoptosis learned-clause pruning (M04)
            if use_m04 and conflicts % 200 == 0:
                for cid_i in range(n_orig_db, len(db_cl)):
                    if cl_alive[cid_i] and cl_lbd[cid_i] > 5 and (conflicts - cl_last_used[cid_i]) > 180:
                        try_delete_learnt(cid_i)

        # Restart decision
        do_restart = False
        if use_m10:
            # Quorum-sensing LBD-EMA restart (Glucose-style)
            if conflicts_since_restart >= 35 and lbd_fast > 1.25 * lbd_slow:
                do_restart = True
        elif use_m13:
            # Kalman predictive restart when conflict LBD innovation surges
            if conflicts_since_restart >= 40 and (lbd_fast > kf_lbd_x + 1.2 or conflicts_since_restart >= next_restart):
                do_restart = True
        else:
            thresh = next_restart
            if use_m06:
                thresh = max(25, int(next_restart * (1.0 + 0.35 * math.sin(2.0 * math.pi * restart_idx / 7.0))))
            if conflicts_since_restart >= thresh:
                do_restart = True

        if do_restart:
            backtrack(0)
            restart_idx += 1
            next_restart = restart_base * _luby(restart_idx)
            conflicts_since_restart = 0
            if use_m01:
                for v in range(1, n_vars + 1):
                    meth[v] *= 0.35
            if use_m11:
                rq_flip_toggle = (restart_idx % 3 == 0)


# ============================================================================
# 3. STEP 3 SAT COCKTAIL MIXER (MIXING TOP-3 SAT CONCEPTS + EvoB1_Dyn)
# ============================================================================

def run_sat_cocktail(
    combo: Tuple[str, ...],
    n: int,
    flat: Sequence[Tuple[int, float, int, float, int, float]],
    clauses: Sequence[Clause],
    steps: int = 300,
    seed: int = 42,
) -> Tuple[bool, int, float]:
    """
    True mechanistic mixer for Step 3 SAT Cocktail:
    Combines continuous force operators OR discrete flip operators seamlessly!
    Supports mixing any subset of {M01..M15, EvoB1_Dyn} with exact matched compute budget.
    """
    t0 = time.perf_counter()
    cset = set(combo)
    discrete_ids = {"M04_RefractoryApoptosis", "M08_MartensiticAvalanche", "M11_RedQueenCoev", "M15_CuckooConflict"}
    n_disc = sum(1 for x in cset if x in discrete_ids)
    n_cont = len(cset) - n_disc

    # Case A: Pure discrete cocktail (all components discrete)
    if n_cont == 0:
        max_flips = steps * 10
        m = len(clauses)
        rng = random.Random(seed)
        _, occ = build_var_adj(n, clauses)
        assign = [rng.randint(0, 1) for _ in range(n)]
        sat_cnt, unsat = _count_unsat_and_breaks(clauses, assign, occ)
        pos_u = [-1] * m
        for i, ci in enumerate(unsat):
            pos_u[ci] = i
        use_ref = "M04_RefractoryApoptosis" in cset
        use_mar = "M08_MartensiticAvalanche" in cset
        use_rq = "M11_RedQueenCoev" in cset
        use_cuck = "M15_CuckooConflict" in cset

        ref_until = [0] * n
        tau_ref = max(3, n // 7)
        cw = [1.0] * m
        B_sz = max(8, n // 2)
        T1, T2 = [-1] * B_sz, [-1] * B_sz
        hot_set: Set[int] = set()

        def cuck_ins(ci: int):
            if ci in hot_set:
                return
            cur = ci
            for _ in range(5):
                c = clauses[cur]
                h1 = (abs(c[0]) * 131 + abs(c[1]) * 17) % B_sz
                if T1[h1] == -1:
                    T1[h1] = cur
                    hot_set.add(cur)
                    return
                old, T1[h1] = T1[h1], cur
                hot_set.add(cur)
                cur = old
                c2 = clauses[cur]
                h2 = (abs(c2[1]) * 257 + abs(c2[2]) * 31) % B_sz
                if T2[h2] == -1:
                    T2[h2] = cur
                    return
                old2, T2[h2] = T2[h2], cur
                cur = old2
            hot_set.discard(cur)

        def flip_v(v: int):
            ov = assign[v]
            assign[v] = 1 - ov
            for ci, sgn in occ[v]:
                was = (sgn == 1 and ov == 1) or (sgn == -1 and ov == 0)
                if was:
                    sat_cnt[ci] -= 1
                    if sat_cnt[ci] == 0:
                        pos_u[ci] = len(unsat)
                        unsat.append(ci)
                else:
                    if sat_cnt[ci] == 0:
                        p = pos_u[ci]
                        last = unsat.pop()
                        if p < len(unsat):
                            unsat[p] = last
                            pos_u[last] = p
                        pos_u[ci] = -1
                    sat_cnt[ci] += 1

        def var_wbreak(v: int) -> float:
            cur = assign[v]
            wb = 0.0
            for cj, sg in occ[v]:
                if sat_cnt[cj] == 1 and ((sg == 1 and cur == 1) or (sg == -1 and cur == 0)):
                    w_mult = cw[cj] if (use_ref or use_rq) else 1.0
                    if use_cuck and cj in hot_set:
                        w_mult *= 2.5
                    wb += w_mult
            return wb

        fl = 0
        while fl < max_flips:
            if not unsat:
                assert verify_bool_list(clauses, assign)
                return True, fl, (time.perf_counter() - t0) * 1000.0
            ci = unsat[rng.randrange(len(unsat))]
            if (use_ref or use_rq) and len(unsat) > 2:
                for _ in range(2):
                    cand = unsat[rng.randrange(len(unsat))]
                    if cw[cand] > cw[ci]:
                        ci = cand
            if use_ref or use_rq:
                cw[ci] += 1.0
                if use_ref and cw[ci] > 18.0:
                    cw[ci] = 1.0
            if use_cuck:
                cuck_ins(ci)
            c = clauses[ci]
            cands = [abs(l) - 1 for l in c]
            if use_ref:
                elig = [v for v in cands if fl >= ref_until[v] or var_wbreak(v) == 0.0]
                v_pick = min(elig, key=var_wbreak) if elig else min(cands, key=var_wbreak)
            else:
                v_pick = min(cands, key=var_wbreak)
            if rng.random() < 0.09:
                v_pick = cands[rng.randrange(3)]
            e0 = len(unsat)
            flip_v(v_pick)
            fl += 1
            if use_ref:
                ref_until[v_pick] = fl + tau_ref
            # Martensitic shear extension if active
            if use_mar and unsat and fl < max_flips:
                chain = [v_pick]
                in_c = {v_pick}
                best_len = 1
                best_e = len(unsat)
                for _ in range(2):
                    if not unsat or fl >= max_flips:
                        break
                    brk_nb = [cj for cj, _ in occ[chain[-1]] if sat_cnt[cj] == 0]
                    if not brk_nb:
                        break
                    cj = brk_nb[rng.randrange(len(brk_nb))]
                    nxt_c = [abs(l) - 1 for l in clauses[cj] if (abs(l) - 1) not in in_c]
                    if use_ref:
                        nxt_e = [v for v in nxt_c if fl >= ref_until[v]]
                        if nxt_e:
                            nxt_c = nxt_e
                    if not nxt_c:
                        break
                    vn = min(nxt_c, key=var_wbreak)
                    flip_v(vn)
                    fl += 1
                    chain.append(vn)
                    in_c.add(vn)
                    if use_ref:
                        ref_until[vn] = fl + tau_ref
                    if len(unsat) <= best_e:
                        best_e = len(unsat)
                        best_len = len(chain)
                keep = best_len if best_e <= e0 else 1
                while len(chain) > keep:
                    flip_v(chain.pop())
        return False, fl, (time.perf_counter() - t0) * 1000.0

    # Case B: Hybrid (continuous + optional discrete warm-refinement) or pure continuous cocktail
    # Allocate continuous sweeps + discrete polish if mixed
    m = len(flat)
    rng = random.Random(seed)
    cont_steps = steps if n_disc == 0 else int(steps * 0.65)
    disc_flips = 0 if n_disc == 0 else int(steps * 10 * 0.35)

    nbrs, occ = build_var_adj(n, clauses)
    s = [rng.uniform(-0.85, 0.85) for _ in range(n)]
    vel = [0.0] * n
    lw = [0.0] * m
    w = [1.0] * m
    meth = [0.0] * n
    hist_f: deque = deque(maxlen=16)
    gl_w = [((k + 1) ** 0.35 - k ** 0.35) for k in range(16)]
    gl_w = [x / sum(gl_w) for x in gl_w]
    q_sig = [0.0] * n
    kf_x = list(s)
    kf_v = [0.0] * n

    for step in range(cont_steps):
        ds = [0.0] * n
        hit = [False] * n
        is_v = [0.0] * m
        emit = [0.0] * n
        unsat_cnt = 0
        k_param = (1.0 + 0.35 * math.cos(2.0 * math.pi * step / 18.0)) if "M06_ParametricResonance" in cset else 1.0
        for idx, (v0, c0, v1, c1, v2, c2) in enumerate(flat):
            u0 = 0.5 * (1.0 - c0 * s[v0])
            u1 = 0.5 * (1.0 - c1 * s[v1])
            u2 = 0.5 * (1.0 - c2 * s[v2])
            mm = min(u0, u1, u2)
            if mm >= 0.5:
                is_v[idx] = 1.0
                unsat_cnt += 1
                hit[v0] = hit[v1] = hit[v2] = True
                emit[v0] += 1.0
                emit[v1] += 1.0
                emit[v2] += 1.0
            base_g = mm
            if "M02_HillCooperativity" in cset:
                mm3 = mm * mm * mm
                base_g = 0.5 * mm + 0.5 * (mm3 / (0.35 ** 3 + mm3))
            wm_pow = (w[idx] * w[idx]) if "EvoB1_Dyn" in cset else w[idx]
            g = k_param * base_g * wm_pow
            f0 = min(30.0, g * u1 * u2)
            f1 = min(30.0, g * u0 * u2)
            f2 = min(30.0, g * u0 * u1)
            ds[v0] += c0 * f0
            ds[v1] += c1 * f1
            ds[v2] += c2 * f2

        if unsat_cnt == 0:
            if verify_bool_list(clauses, [1 if x > 0 else 0 for x in s]):
                return True, step + 1, (time.perf_counter() - t0) * 1000.0

        if "M03_LateralInhibition" in cset:
            ds_new = [0.0] * n
            for i in range(n):
                nb = nbrs[i]
                nb_a = (sum(abs(ds[j]) for j in nb) / len(nb)) if nb else 0.0
                ds_new[i] = ds[i] / (1.0 + 0.35 * (nb_a / (abs(ds[i]) + 0.1)))
            ds = ds_new

        if "M09_CaputoFractional" in cset:
            hist_f.appendleft(list(ds))
            ds_f = [0.0] * n
            for k in range(len(hist_f)):
                wk = gl_w[k]
                fk = hist_f[k]
                for i in range(n):
                    ds_f[i] += wk * fk[i]
            ds = ds_f

        if "M10_QuorumSensing" in cset:
            q_sig = [0.65 * q_sig[i] + 0.25 * (sum(q_sig[j] for j in nbrs[i]) / max(1, len(nbrs[i]))) + 0.35 * emit[i] for i in range(n)]
            q_med = statistics.median(q_sig)
            for i in range(n):
                ds[i] *= (1.45 if q_sig[i] >= q_med else 0.45)

        if "M07_CahnHilliard" in cset:
            for i in range(n):
                nb = nbrs[i]
                lap = (sum(s[j] for j in nb) / len(nb) - s[i]) if nb else 0.0
                ds[i] += 0.12 * (s[i] - s[i] ** 3) + 0.08 * lap

        max_ds = max((abs(x) for x in ds), default=1.0)
        h = 0.24 / (1.0 + 0.45 * max_ds)
        reprog = (step > 0 and step % 75 == 0)
        for i in range(n):
            mob = 1.0
            if "M01_EpigeneticMethyl" in cset:
                if reprog:
                    meth[i] *= 0.25
                elif hit[i]:
                    meth[i] = max(0.0, meth[i] - 0.35)
                else:
                    meth[i] = min(1.0, meth[i] + 0.08)
                mob = math.exp(-2.2 * meth[i])
            if "M13_KalmanConflict" in cset:
                xp = kf_x[i] + 0.35 * kf_v[i]
                z = max(-1.0, min(1.0, s[i] + h * mob * ds[i]))
                innov = z - xp
                kf_x[i] = max(-1.0, min(1.0, xp + 0.55 * innov))
                kf_v[i] = max(-1.0, min(1.0, 0.70 * kf_v[i] + 0.20 * innov))
                s[i] = kf_x[i]
            else:
                mom = 0.30 if ("EvoB1_Dyn" in cset or "M06_ParametricResonance" in cset) else 0.20
                vel[i] = max(-1.5, min(1.5, mom * vel[i] + h * mob * (ds[i] - 0.06 * s[i])))
                s[i] = max(-1.0, min(1.0, s[i] + vel[i]))

        mean_lw = 0.0
        for idx in range(m):
            nlw = max(-10.0, min(10.0, lw[idx] + h * (0.5 * is_v[idx] - 0.02 * lw[idx])))
            lw[idx] = nlw
            mean_lw += nlw
        mean_lw /= m
        exps = [math.exp(x - mean_lw) for x in lw]
        inv_s = m / (sum(exps) + 1e-12)
        w = [e * inv_s for e in exps]

    # Optional discrete warm-start polish (starting from continuous spin state!)
    if disc_flips > 0:
        assign = [1 if x > 0.0 else 0 for x in s]
        sat_cnt, unsat = _count_unsat_and_breaks(clauses, assign, occ)
        pos_u = [-1] * m
        for i, ci in enumerate(unsat):
            pos_u[ci] = i
        use_ref = "M04_RefractoryApoptosis" in cset
        use_cuck = "M15_CuckooConflict" in cset
        ref_until = [0] * n
        tau_ref = max(3, n // 7)
        cw = [w[ci] for ci in range(m)]
        hot_set: Set[int] = set()
        for fl in range(disc_flips):
            if not unsat:
                assert verify_bool_list(clauses, assign)
                return True, cont_steps + fl, (time.perf_counter() - t0) * 1000.0
            ci = unsat[rng.randrange(len(unsat))]
            if use_cuck:
                hot_set.add(ci)
                if len(hot_set) > max(8, n // 2):
                    hot_set.pop()
            cw[ci] = 1.0 if (use_ref and cw[ci] > 18.0) else (cw[ci] + 0.8)
            c = clauses[ci]
            cands = [abs(l) - 1 for l in c]
            def wb(v: int) -> float:
                cur = assign[v]
                return sum((cw[cj] * (2.5 if (use_cuck and cj in hot_set) else 1.0))
                           for cj, sg in occ[v] if sat_cnt[cj] == 1 and ((sg == 1 and cur == 1) or (sg == -1 and cur == 0)))
            elig = [v for v in cands if (not use_ref) or fl >= ref_until[v] or wb(v) == 0.0]
            vp = min(elig, key=wb) if elig else min(cands, key=wb)
            if rng.random() < 0.08:
                vp = cands[rng.randrange(3)]
            ov = assign[vp]
            assign[vp] = 1 - ov
            for cj, sg in occ[vp]:
                was = (sg == 1 and ov == 1) or (sg == -1 and ov == 0)
                if was:
                    sat_cnt[cj] -= 1
                    if sat_cnt[cj] == 0:
                        pos_u[cj] = len(unsat)
                        unsat.append(cj)
                else:
                    if sat_cnt[cj] == 0:
                        p = pos_u[cj]
                        last = unsat.pop()
                        if p < len(unsat):
                            unsat[p] = last
                            pos_u[last] = p
                        pos_u[cj] = -1
                    sat_cnt[cj] += 1
            if use_ref:
                ref_until[vp] = fl + tau_ref
        if not unsat:
            assert verify_bool_list(clauses, assign)
            return True, cont_steps + disc_flips, (time.perf_counter() - t0) * 1000.0

    return False, cont_steps + disc_flips, (time.perf_counter() - t0) * 1000.0


# ============================================================================
# 4. MULTIPROCESSING WORKERS
# ============================================================================

def _worker_league1(args):
    method, instances = args
    per_n = defaultdict(lambda: [0, 0, 0.0])  # solved, total, ms_sum
    for idx, (n, sd, cls) in enumerate(instances):
        flat = compile_3sat_flat(cls)
        if method == "WalkSAT":
            ok, _, ms, _ = run_walksat_baseline(n, cls, max_flips=3000, seed=1000 + idx)
        elif method == "EvoB1_Dyn":
            ok, _, ms, _ = run_evob1_dyn_baseline(n, flat, cls, steps=300, seed=1000 + idx)
        else:
            ok, _, ms, _ = run_concept_sat(method, n, flat, cls, steps=300, seed=1000 + idx)
        per_n[n][0] += 1 if ok else 0
        per_n[n][1] += 1
        per_n[n][2] += ms
    return method, dict(per_n)


def _worker_league2(args):
    label, mods, diamond_unsats, sat_controls, php6, spn_sat_pair, spn_unsat = args
    # 1. Strict soundness check on unseen SAT controls + SPN 8b 4R KeyRec
    sat_ok = 0
    for n, sd, cls in sat_controls:
        r = solve_cdcl_modulated(n, cls, mods, max_conflicts=120000, timeout_sec=15.0)
        assert r.status == "SAT" and r.model is not None and db.verify_model(cls, r.model), (
            f"SOUNDNESS BUG in {label} on Diamond SAT n={n} sd={sd}: {r.status}"
        )
        sat_ok += 1

    # Mini-SPN 8b 4R KeyRec (SAT)
    r_spn_sat = solve_cdcl_modulated(spn_sat_pair[0], spn_sat_pair[1], mods, max_conflicts=120000, timeout_sec=15.0)
    assert r_spn_sat.status == "SAT" and r_spn_sat.model is not None, f"SOUNDNESS BUG in {label} on SPN SAT"
    m_int = {k: (1 if v else 0) for k, v in r_spn_sat.model.items()}
    assert B.verify_cnf(spn_sat_pair[1], m_int)

    # Mini-SPN 8b 4R WrongCT (UNSAT)
    r_spn_unsat = solve_cdcl_modulated(spn_unsat[0], spn_unsat[1], mods, max_conflicts=120000, timeout_sec=15.0)
    assert r_spn_unsat.status == "UNSAT", f"Expected UNSAT on SPN WrongCT for {label}, got {r_spn_unsat.status}"

    # PHP_6 (UNSAT)
    r_php6 = solve_cdcl_modulated(php6[0], php6[1], mods, max_conflicts=120000, timeout_sec=15.0)
    assert r_php6.status == "UNSAT", f"Expected UNSAT on PHP_6 for {label}, got {r_php6.status}"

    # Diamond-3SAT UNSAT (n=30, 44, 56)
    per_n: Dict[int, Dict[str, Any]] = {}
    for n, insts in diamond_unsats.items():
        cs, mss = [], []
        for sd, cls in insts:
            r = solve_cdcl_modulated(n, cls, mods, max_conflicts=120000, timeout_sec=15.0)
            assert r.status == "UNSAT", f"Expected UNSAT on Diamond n={n} sd={sd} for {label}, got {r.status}"
            cs.append(r.conflicts)
            mss.append(r.elapsed_ms)
        per_n[n] = {
            "mean_c": statistics.mean(cs),
            "med_c": statistics.median(cs),
            "mean_ms": statistics.mean(mss),
            "confs": cs,
        }

    return label, {
        "sat_controls_ok": sat_ok,
        "diamond": per_n,
        "php6": {"c": r_php6.conflicts, "ms": r_php6.elapsed_ms},
        "spn_sat": {"c": r_spn_sat.conflicts, "ms": r_spn_sat.elapsed_ms},
        "spn_sat_model": m_int,
        "spn_unsat": {"c": r_spn_unsat.conflicts, "ms": r_spn_unsat.elapsed_ms},
    }


def _worker_league3(args):
    concept, sat_insts, unsat_insts = args
    sat_unsolved_scores = []
    unsat_scores = []
    sat_solved = 0
    for idx, (n, sd, cls) in enumerate(sat_insts):
        flat = compile_3sat_flat(cls)
        ok, _, _, obs = run_concept_sat(concept, n, flat, cls, steps=100, seed=5000 + idx)
        if ok:
            sat_solved += 1
        else:
            sat_unsolved_scores.append(obs)
    for idx, (n, sd, cls) in enumerate(unsat_insts):
        flat = compile_3sat_flat(cls)
        ok, _, _, obs = run_concept_sat(concept, n, flat, cls, steps=100, seed=7000 + idx)
        assert not ok, f"IMPOSSIBLE: {concept} claimed SAT on Diamond UNSAT n={n} sd={sd}!"
        unsat_scores.append(obs)
    auc, pval = permutation_pvalue_auc(unsat_scores, sat_unsolved_scores, n_perm=2000, seed=9001)
    return concept, {
        "sat_solved": sat_solved,
        "n_unsolved_sat": len(sat_unsolved_scores),
        "n_unsat": len(unsat_scores),
        "auc": auc,
        "abs_auc": max(auc, 1.0 - auc),
        "p_val": pval,
    }


def _worker_step3_cdcl(args):
    label, mods, diamond_unsats, sat_controls = args
    for n, sd, cls in sat_controls:
        r = solve_cdcl_modulated(n, cls, mods, max_conflicts=150000, timeout_sec=20.0)
        assert r.status == "SAT" and r.model is not None and db.verify_model(cls, r.model), (
            f"SOUNDNESS BUG in Step3 {label} on n={n} sd={sd}"
        )
    per_n: Dict[int, Dict[str, Any]] = {}
    ns_sorted = sorted(diamond_unsats.keys())
    means = []
    for n in ns_sorted:
        cs, mss = [], []
        for sd, cls in diamond_unsats[n]:
            r = solve_cdcl_modulated(n, cls, mods, max_conflicts=150000, timeout_sec=20.0)
            assert r.status == "UNSAT", f"Expected UNSAT in Step3 {label} on n={n} sd={sd}, got {r.status}"
            cs.append(r.conflicts)
            mss.append(r.elapsed_ms)
        mc = statistics.mean(cs)
        means.append(mc)
        per_n[n] = {"mean_c": mc, "mean_ms": statistics.mean(mss), "confs": cs}
    fit = db.fit_beta_scaling(ns_sorted, means)
    return label, {"per_n": per_n, "fit": fit, "sat_ok": len(sat_controls)}


def _worker_step3_sat(args):
    label, combo, sat_insts = args
    per_n = defaultdict(lambda: [0, 0, 0.0])
    for idx, (n, sd, cls) in enumerate(sat_insts):
        flat = compile_3sat_flat(cls)
        if label == "WalkSAT":
            ok, _, ms, _ = run_walksat_baseline(n, cls, max_flips=3000, seed=3000 + idx)
        elif label == "EvoB1_Dyn":
            ok, _, ms, _ = run_evob1_dyn_baseline(n, flat, cls, steps=300, seed=3000 + idx)
        elif len(combo) == 1:
            ok, _, ms, _ = run_concept_sat(combo[0], n, flat, cls, steps=300, seed=3000 + idx)
        else:
            ok, _, ms = run_sat_cocktail(combo, n, flat, cls, steps=300, seed=3000 + idx)
        per_n[n][0] += 1 if ok else 0
        per_n[n][1] += 1
        per_n[n][2] += ms
    return label, dict(per_n)


def _worker_gen_diamond(args):
    n, sd, d = args
    res = db.generate_diamond_3sat(n, sd, d=d, require_trivial_aut=True)
    if res is None:
        return sd, "NONE", None
    nv, cls = res
    r = db.solve_cdcl_2wl(nv, cls, max_conflicts=200000, timeout_sec=10.0)
    return sd, r.status, cls


def collect_diamond_parallel(
    pool,
    n: int,
    n_sat: int,
    n_unsat: int,
    seed_start: int,
    d: int = 6,
) -> Tuple[List[Tuple[int, List[Clause]]], List[Tuple[int, List[Clause]]]]:
    sats: List[Tuple[int, List[Clause]]] = []
    unsats: List[Tuple[int, List[Clause]]] = []
    sd = seed_start
    batch_sz = 32 if n_sat > 0 else max(16, n_unsat * 2)
    while len(sats) < n_sat or len(unsats) < n_unsat:
        jobs = [(n, sd + i, d) for i in range(batch_sz)]
        sd += batch_sz
        for seed_i, st, cls in pool.map(_worker_gen_diamond, jobs):
            if st == "SAT" and len(sats) < n_sat:
                sats.append((seed_i, cls))
            elif st == "UNSAT" and len(unsats) < n_unsat:
                unsats.append((seed_i, cls))
    return sats, unsats


# ============================================================================
# 5. MAIN EXPERIMENT PIPELINE
# ============================================================================

def main():
    t_start = time.perf_counter()
    n_workers = min(8, os.cpu_count() or 4)
    print("=" * 92, flush=True)
    print("TRACK 23: 100 CROSS-SCIENTIFIC CONCEPTS SCREENING & BLIND MIXING TOURNAMENT", flush=True)
    print(f"Target: Diamond-3SAT (d+ = d- = 6, m = 4n, |Aut(Phi)| = 1) | Workers: {n_workers}", flush=True)
    print("=" * 92, flush=True)

    # ------------------------------------------------------------------------
    # BUILD ALL DISJOINT BENCHMARKS IN PARALLEL (VERIFIED d+=d-=6 AND |Aut|=1)
    # ------------------------------------------------------------------------
    print("\n[0/4] Generating strictly verified disjoint Diamond-3SAT + PHP_6 + Mini-SPN 8b 4R benchmarks...", flush=True)
    t0 = time.perf_counter()

    with mp.Pool(processes=n_workers) as pool:
        # League 1: 30 Diamond-3SAT SAT (n=25, 35, 45; 10 each)
        l1_instances: List[Tuple[int, int, List[Clause]]] = []
        for n in (25, 35, 45):
            sats, _ = collect_diamond_parallel(pool, n, n_sat=10, n_unsat=0, seed_start=110000 + n * 1000)
            for sd, cls in sats:
                l1_instances.append((n, sd, cls))
        print(f"  L1 SAT ready ({len(l1_instances)} inst, {time.perf_counter()-t0:.1f}s)", flush=True)

        # League 2: Diamond-3SAT UNSAT (n=30, 44, 56; 8 each) + 9 unseen SAT controls (n=30,36,44) + PHP_6 + Mini-SPN 8b 4R
        l2_diamond_unsats: Dict[int, List[Tuple[int, List[Clause]]]] = {}
        l2_sat_controls: List[Tuple[int, int, List[Clause]]] = []
        for n in (30, 44, 56):
            _, unsats = collect_diamond_parallel(pool, n, n_sat=0, n_unsat=8, seed_start=210000 + n * 1000)
            l2_diamond_unsats[n] = unsats
        for n in (30, 36, 44):
            sats, _ = collect_diamond_parallel(pool, n, n_sat=3, n_unsat=0, seed_start=260000 + n * 1000)
            for sd, cls in sats:
                l2_sat_controls.append((n, sd, cls))
        php6 = db.generate_php(6)
        spn_sat = B.generate_spn_key_recovery(8, 4, seed=2030, n_pairs=2)
        spn_unsat = generate_spn_8b_4r_unsat(seed=2030)
        print(f"  L2 UNSAT+controls ready ({time.perf_counter()-t0:.1f}s)", flush=True)

        # League 3: 50 SAT + 50 UNSAT Diamond-3SAT (n=35, 45; 25 each)
        l3_sats: List[Tuple[int, int, List[Clause]]] = []
        l3_unsats: List[Tuple[int, int, List[Clause]]] = []
        for n in (35, 45):
            sats, unsats = collect_diamond_parallel(pool, n, n_sat=25, n_unsat=25, seed_start=310000 + n * 1000)
            for sd, cls in sats:
                l3_sats.append((n, sd, cls))
            for sd, cls in unsats:
                l3_unsats.append((n, sd, cls))
        print(f"  L3 SAT+UNSAT ready ({len(l3_sats)}S+{len(l3_unsats)}U, {time.perf_counter()-t0:.1f}s)", flush=True)

        # Step 3A: Unseen Diamond-3SAT UNSAT control test (n=40, 52, 64; 10 UNSAT each) + 6 unseen SAT controls
        s3_diamond_unsats: Dict[int, List[Tuple[int, List[Clause]]]] = {}
        for n in (40, 52, 64):
            _, unsats = collect_diamond_parallel(pool, n, n_sat=0, n_unsat=10, seed_start=410000 + n * 1000)
            s3_diamond_unsats[n] = unsats
        # Step 3B: Unseen Diamond-3SAT SAT control test (n=30, 40, 46; 10 SAT each = 30 SAT; also 6 used as soundness controls)
        s3_sat_all: List[Tuple[int, int, List[Clause]]] = []
        s3_sat_controls: List[Tuple[int, int, List[Clause]]] = []
        for n in (30, 40, 46):
            sats, _ = collect_diamond_parallel(pool, n, n_sat=10, n_unsat=0, seed_start=460000 + n * 1000)
            for i, (sd, cls) in enumerate(sats):
                s3_sat_all.append((n, sd, cls))
                if i < 2:
                    s3_sat_controls.append((n, sd, cls))

        print(f"  All benchmarks generated & verified in {time.perf_counter() - t0:.1f}s "
              f"(L1={len(l1_instances)} SAT, L2={sum(len(v) for v in l2_diamond_unsats.values())} UNSAT + PHP6 + SPN, "
              f"L3={len(l3_sats)}S+{len(l3_unsats)}U, S3={sum(len(v) for v in s3_diamond_unsats.values())}U+{len(s3_sat_all)}S).", flush=True)
        # --------------------------------------------------------------------
        # LEAGUE 1: SAT-PROBOY ON DIAMOND-3SAT SAT (n=25, 35, 45; 30 inst)
        # --------------------------------------------------------------------
        print("\n" + "=" * 92)
        print("[1/4] LEAGUE 1 — SAT-PROBOY ON DIAMOND-3SAT SAT (n=25, 35, 45; 30 instances)")
        print("=" * 92)
        l1_methods = ["WalkSAT", "EvoB1_Dyn"] + CONCEPT_IDS
        l1_raw = pool.map(_worker_league1, [(m, l1_instances) for m in l1_methods])
        l1_res: Dict[str, Any] = {}
        for mname, per_n in l1_raw:
            tot_s = sum(v[0] for v in per_n.values())
            tot_n = sum(v[1] for v in per_n.values())
            tot_ms = sum(v[2] for v in per_n.values()) / max(1, tot_n)
            l1_res[mname] = {"per_n": {str(k): v for k, v in per_n.items()}, "solved": tot_s, "total": tot_n, "rate": tot_s / tot_n, "avg_ms": tot_ms}

        print(f"{'Method':<26} | {'n=25':>6} | {'n=35':>6} | {'n=45':>6} | {'Total (30)':>12} | {'Avg ms':>8}")
        print("-" * 80)
        for mname in l1_methods:
            r = l1_res[mname]
            p25, p35, p45 = r["per_n"]["25"], r["per_n"]["35"], r["per_n"]["45"]
            print(f"{mname:<26} | {p25[0]:>2}/{p25[1]:<2}  | {p35[0]:>2}/{p35[1]:<2}  | {p45[0]:>2}/{p45[1]:<2}  | "
                  f"{r['solved']:>2}/{r['total']} ({100*r['rate']:>5.1f}%) | {r['avg_ms']:>7.2f}")

        top3_sat = sorted(CONCEPT_IDS, key=lambda c: (l1_res[c]["solved"], -l1_res[c]["avg_ms"]), reverse=True)[:3]
        print(f"  --> Top-3 SAT concepts: {top3_sat}")

        # --------------------------------------------------------------------
        # LEAGUE 2: 100% SOUND UNSAT-ACCELERATION IN 2WL-CDCL
        # --------------------------------------------------------------------
        print("\n" + "=" * 92)
        print("[2/4] LEAGUE 2 — 100% SOUND 2WL-CDCL ACCELERATION (Diamond UNSAT n=30,44,56 + PHP_6 + Mini-SPN 8b 4R)")
        print("=" * 92)
        spn_sat_pair = (spn_sat.num_vars, spn_sat.clauses)
        l2_jobs = [("CDCL_Baseline", set(), l2_diamond_unsats, l2_sat_controls, php6, spn_sat_pair, spn_unsat)]
        for cid in CONCEPT_IDS:
            l2_jobs.append((cid, {cid}, l2_diamond_unsats, l2_sat_controls, php6, spn_sat_pair, spn_unsat))
        l2_raw = pool.map(_worker_league2, l2_jobs)
        l2_res = dict(l2_raw)
        for lbl, rec in l2_res.items():
            if spn_sat.domain_verify is not None:
                ok_d, msg_d = spn_sat.domain_verify(rec.pop("spn_sat_model"))
                assert ok_d, f"SPN domain verify failed for {lbl}: {msg_d}"
            else:
                rec.pop("spn_sat_model", None)
        base_l2 = l2_res["CDCL_Baseline"]
        base_d_sum = sum(base_l2["diamond"][n]["mean_c"] for n in (30, 44, 56))

        print(f"{'Method':<26} | {'n=30 c':>7} | {'n=44 c':>7} | {'n=56 c':>7} | {'vs Base':>8} | {'PHP_6 c':>7} | {'SPN-S c':>7} | {'SPN-U c':>7} | {'SAT ok':>6}")
        print("-" * 106)
        for mname in ["CDCL_Baseline"] + CONCEPT_IDS:
            r = l2_res[mname]
            c30 = r["diamond"][30]["mean_c"]
            c44 = r["diamond"][44]["mean_c"]
            c56 = r["diamond"][56]["mean_c"]
            ratio = (c30 + c44 + c56) / base_d_sum
            r["diamond_ratio"] = ratio
            print(f"{mname:<26} | {c30:>7.1f} | {c44:>7.1f} | {c56:>7.1f} | {ratio:>7.3f}x | "
                  f"{r['php6']['c']:>7d} | {r['spn_sat']['c']:>7d} | {r['spn_unsat']['c']:>7d} | {r['sat_controls_ok']:>2}/9")

        top3_cdcl = sorted(CONCEPT_IDS, key=lambda c: l2_res[c]["diamond_ratio"])[:3]
        print(f"  --> Top-3 CDCL UNSAT concepts (on Diamond-3SAT): {top3_cdcl}")

        # --------------------------------------------------------------------
        # LEAGUE 3: UNSOLVED DIAMOND-SAT vs DIAMOND-UNSAT DETECTOR (ZERO POLAR MIRAGE)
        # --------------------------------------------------------------------
        print("\n" + "=" * 92)
        print("[3/4] LEAGUE 3 — UNSOLVED DIAMOND-SAT vs UNSAT DETECTOR (50 SAT + 50 UNSAT, n=35,45, d+=d-=6)")
        print("=" * 92)
        l3_raw = pool.map(_worker_league3, [(cid, l3_sats, l3_unsats) for cid in CONCEPT_IDS])
        l3_res = dict(l3_raw)

        print(f"{'Concept':<26} | {'SAT solv':>8} | {'uSAT':>5} | {'UNSAT':>5} | {'Raw AUC':>8} | {'|AUC|':>7} | {'p-val (2-s)':>11} | {'Bonf <0.01?':>11}")
        print("-" * 98)
        bonf_alpha = 0.01 / len(CONCEPT_IDS)
        any_sig = False
        for cid in CONCEPT_IDS:
            r = l3_res[cid]
            sig_nom = r["p_val"] < 0.01
            sig_bonf = r["p_val"] < bonf_alpha
            if sig_bonf:
                any_sig = True
            tag = "YES (Bonf)" if sig_bonf else ("nom p<0.01" if sig_nom else "NO")
            print(f"{cid:<26} | {r['sat_solved']:>3}/50   | {r['n_unsolved_sat']:>5d} | {r['n_unsat']:>5d} | "
                  f"{r['auc']:>8.4f} | {r['abs_auc']:>7.4f} | {r['p_val']:>11.4f} | {tag:>11}")

        # --------------------------------------------------------------------
        # STEP 3: "COCKTAIL OF CHAMPIONS" — PAIRWISE & TRIPLE MIXING ON UNSEEN n=40, 52, 64
        # --------------------------------------------------------------------
        print("\n" + "=" * 92)
        print("[4/4] STEP 3 — COCKTAIL OF CHAMPIONS ON UNSEEN DIAMOND-3SAT (n=40, 52, 64)")
        print("=" * 92)

        # 3A: UNSAT CDCL Cocktails (Baseline + 3 singles + 3 pairs + 1 triple)
        A, B_c, C = top3_cdcl
        cdcl_configs = [
            ("CDCL_Baseline", set()),
            (f"Single_A ({A})", {A}),
            (f"Single_B ({B_c})", {B_c}),
            (f"Single_C ({C})", {C}),
            (f"Mix_AB ({A[:3]}+{B_c[:3]})", {A, B_c}),
            (f"Mix_AC ({A[:3]}+{C[:3]})", {A, C}),
            (f"Mix_BC ({B_c[:3]}+{C[:3]})", {B_c, C}),
            (f"Mix_ABC ({A[:3]}+{B_c[:3]}+{C[:3]})", {A, B_c, C}),
        ]
        s3_cdcl_raw = pool.map(
            _worker_step3_cdcl,
            [(lbl, mset, s3_diamond_unsats, s3_sat_controls) for lbl, mset in cdcl_configs],
        )
        s3_cdcl_res = dict(s3_cdcl_raw)
        b3_sum = sum(s3_cdcl_res["CDCL_Baseline"]["per_n"][n]["mean_c"] for n in (40, 52, 64))

        print("\n--- Step 3A: 100% Sound UNSAT CDCL Cocktails (unseen Diamond-3SAT n=40, 52, 64; 10 inst each) ---")
        print(f"{'Configuration':<34} | {'n=40 c':>7} | {'n=52 c':>7} | {'n=64 c':>7} | {'vs Base':>8} | {'beta +/- SE':>17} | {'R2':>6} | {'n=64 ms':>8}")
        print("-" * 112)
        for lbl, _ in cdcl_configs:
            r = s3_cdcl_res[lbl]
            c40 = r["per_n"][40]["mean_c"]
            c52 = r["per_n"][52]["mean_c"]
            c64 = r["per_n"][64]["mean_c"]
            m64 = r["per_n"][64]["mean_ms"]
            rat = (c40 + c52 + c64) / b3_sum
            f = r["fit"]
            r["ratio_vs_base"] = rat
            print(f"{lbl:<34} | {c40:>7.1f} | {c52:>7.1f} | {c64:>7.1f} | {rat:>7.3f}x | "
                  f"{f['beta']:.4f} +/- {f['se_beta']:.4f} | {f['r2']:.4f} | {m64:>8.1f}")

        # 3B: SAT-Proboy Cocktails (WalkSAT + EvoB1_Dyn + Top-3 singles + pairs + triple + Top1+EvoB1)
        S1, S2, S3 = top3_sat
        sat_configs = [
            ("WalkSAT", ("WalkSAT",)),
            ("EvoB1_Dyn", ("EvoB1_Dyn",)),
            (f"Single_S1 ({S1})", (S1,)),
            (f"Single_S2 ({S2})", (S2,)),
            (f"Single_S3 ({S3})", (S3,)),
            (f"Mix_S1+S2 ({S1[:3]}+{S2[:3]})", (S1, S2)),
            (f"Mix_S1+S3 ({S1[:3]}+{S3[:3]})", (S1, S3)),
            (f"Mix_S2+S3 ({S2[:3]}+{S3[:3]})", (S2, S3)),
            (f"Mix_S1+S2+S3", (S1, S2, S3)),
            (f"Mix_S1+EvoB1 ({S1[:3]}+Evo)", (S1, "EvoB1_Dyn")),
            (f"Mix_S1+S2+EvoB1", (S1, S2, "EvoB1_Dyn")),
        ]
        s3_sat_raw = pool.map(_worker_step3_sat, [(lbl, cmb, s3_sat_all) for lbl, cmb in sat_configs])
        s3_sat_res = {}
        print("\n--- Step 3B: SAT-Proboy Cocktails (unseen Diamond-3SAT SAT n=30, 40, 46; 10 inst each = 30 inst) ---", flush=True)
        print(f"{'Configuration':<34} | {'n=30':>6} | {'n=40':>6} | {'n=46':>6} | {'Total (30)':>12} | {'Avg ms':>8}", flush=True)
        print("-" * 86, flush=True)
        for lbl, per_n in s3_sat_raw:
            tot_s = sum(v[0] for v in per_n.values())
            tot_n = sum(v[1] for v in per_n.values())
            avg_ms = sum(v[2] for v in per_n.values()) / max(1, tot_n)
            s3_sat_res[lbl] = {"per_n": {str(k): v for k, v in per_n.items()}, "solved": tot_s, "total": tot_n, "rate": tot_s / tot_n, "avg_ms": avg_ms}
            p30, p40, p46 = per_n[30], per_n[40], per_n[46]
            print(f"{lbl:<34} | {p30[0]:>2}/{p30[1]:<2}  | {p40[0]:>2}/{p40[1]:<2}  | {p46[0]:>2}/{p46[1]:<2}  | "
                  f"{tot_s:>2}/{tot_n} ({100*tot_s/tot_n:>5.1f}%) | {avg_ms:>7.2f}", flush=True)

    elapsed_total = time.perf_counter() - t_start
    print(f"\nDone in {elapsed_total:.1f}s. Saving full JSON results...")

    out_payload = {
        "meta": {
            "elapsed_sec": elapsed_total,
            "n_workers": n_workers,
            "concepts": CONCEPTS,
            "top3_sat": top3_sat,
            "top3_cdcl": top3_cdcl,
            "league3_any_bonferroni_sig": any_sig,
        },
        "league1": l1_res,
        "league2": {k: {
            "sat_controls_ok": v["sat_controls_ok"],
            "diamond": {str(n): d for n, d in v["diamond"].items()},
            "diamond_ratio": v["diamond_ratio"],
            "php6": v["php6"],
            "spn_sat": v["spn_sat"],
            "spn_unsat": v["spn_unsat"],
        } for k, v in l2_res.items()},
        "league3": l3_res,
        "step3_cdcl": {k: {
            "per_n": {str(n): d for n, d in v["per_n"].items()},
            "fit": v["fit"],
            "ratio_vs_base": v["ratio_vs_base"],
            "sat_ok": v["sat_ok"],
        } for k, v in s3_cdcl_res.items()},
        "step3_sat": s3_sat_res,
    }
    out_path = os.path.join(OUT_DIR, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
