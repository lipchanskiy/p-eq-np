#!/usr/bin/env python3
"""
Track 34 — Robust Sunflowers ALWZ (Alweiss-Lovett-Wu-Zhang 2019, `alwz_robust_sunflowers`)
==========================================================================================
Searching for kappa-spread robust sunflowers in real CDCL learned clause databases —
precisely where rigid K_{2,3} bicliques from Track 10 vanished (0.00)!

Experiments:
  1. Hunt for Robust Sunflowers in live CDCL learned clause DBs across 4 families:
     - Diamond-3SAT UNSAT (n = 36, 48, 60, 72; d+ = d- = 6, m = 4n, |Aut| = 1)
     - Random 3-SAT UNSAT (m/n = 4.26; n = 50, 70, 90)
     - PHP_6, PHP_7
     - Tseitin(18) (UNSAT on random 3-regular graphs)
     + Live SAT control (Diamond-3SAT SAT n = 48)
     Measures: K_{2,3} bicliques vs ALWZ robust sunflowers (kappa >= 2, 3, 4; r >= 4..16;
     disjoint vs overlapping), and Kernel Soundness Rate (UP, CDCL B <= 2, 5, 10) vs random controls.
  2. 100%-Sound `CDCL + ALWZ-Sunflower` solver in 3 integration modes + ablations:
     - Pure CDCL (2WL, 1-UIP, VSIDS, phase saving, Luby-32)
     - ALWZ-Probe (sound kernel strengthening K via UP / mini-CDCL B <= 4 + petal subsumption)
     - ALWZ-Branch (kernel-driven variable priority & falsification phase bias)
     - M08 (M08_MartensiticAvalanche from Track 23)
     - ALWZ-Branch+M08 (pure branching synergy)
     - ALWZ+M08 (full ALWZ-Probe + ALWZ-Branch + M08)
     Mandatory 100% soundness test: 0% false UNSAT on 15 unseen Diamond-3SAT SAT instances.
  3. Blind asymptotic test on Diamond-3SAT UNSAT (n = 36, 48, 60, 72) and PHP_6, PHP_7:
     Honest comparison of search conflicts, total conflicts (including probe conflicts),
     wall-clock ms, derived short kernels K, subsumed clauses, and exponent beta.

Pure Python 3 standard library only. Deterministic seeds.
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
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "02_logic_and_synthesis", "evo_beyond_resolution"))
import diamond_bench as db

Clause = Tuple[int, ...]
OUT_DIR = os.path.dirname(os.path.abspath(__file__))


# ============================================================================
# 1. RANDOM 3-SAT & INSTANCE COLLECTION HELPERS
# ============================================================================

def generate_random_3sat(n: int, m: int, seed: int) -> List[Clause]:
    rng = random.Random(seed)
    clauses: Set[Clause] = set()
    while len(clauses) < m:
        vs = rng.sample(range(1, n + 1), 3)
        cl = tuple(sorted((v if rng.random() < 0.5 else -v for v in vs), key=lambda x: (abs(x), x)))
        clauses.add(cl)
    return sorted(clauses)


def _gen_diamond_one(args):
    n, sd = args
    res = db.generate_diamond_3sat(n, sd, d=6, require_trivial_aut=True)
    if res is None:
        return None
    nv, cls = res
    r = db.solve_cdcl_2wl(nv, cls, max_conflicts=200000, timeout_sec=15.0)
    if r.status not in ("SAT", "UNSAT"):
        return None
    return sd, r.status, cls


def collect_diamond_parallel(
    pool: mp.Pool,
    n: int,
    n_sat: int,
    n_unsat: int,
    seed_start: int,
) -> Tuple[List[Tuple[int, List[Clause]]], List[Tuple[int, List[Clause]]]]:
    sats: List[Tuple[int, List[Clause]]] = []
    unsats: List[Tuple[int, List[Clause]]] = []
    sd = seed_start
    batch_sz = 16
    while len(sats) < n_sat or len(unsats) < n_unsat:
        tasks = [(n, sd + i) for i in range(batch_sz)]
        sd += batch_sz
        for item in pool.map(_gen_diamond_one, tasks):
            if item is None:
                continue
            seed_i, st, cls = item
            if st == "SAT" and len(sats) < n_sat:
                sats.append((seed_i, cls))
            elif st == "UNSAT" and len(unsats) < n_unsat:
                unsats.append((seed_i, cls))
    return sats, unsats


def _gen_r3sat_one(args):
    n, m, sd = args
    cls = generate_random_3sat(n, m, sd)
    r = db.solve_cdcl_2wl(n, cls, max_conflicts=200000, timeout_sec=15.0)
    if r.status != "UNSAT":
        return None
    return sd, cls


def collect_r3sat_unsat_parallel(
    pool: mp.Pool,
    n: int,
    n_unsat: int,
    seed_start: int,
    ratio: float = 4.26,
) -> List[Tuple[int, List[Clause]]]:
    m = int(round(n * ratio))
    unsats: List[Tuple[int, List[Clause]]] = []
    sd = seed_start
    batch_sz = 16
    while len(unsats) < n_unsat:
        tasks = [(n, m, sd + i) for i in range(batch_sz)]
        sd += batch_sz
        for item in pool.map(_gen_r3sat_one, tasks):
            if item is not None and len(unsats) < n_unsat:
                unsats.append(item)
    return unsats


# ============================================================================
# 2. RIGID K_{2,3} BICLIQUE DETECTOR (TRACK 10 EXACT) & ALWZ ROBUST SUNFLOWER DETECTOR
# ============================================================================

def count_k23_bicliques(clauses: Sequence[Clause], max_clauses: int = 1000) -> Dict[str, Any]:
    """Exact Track 10 K_{2,3} profitable biclique and 1-diff pair metrics."""
    uniq = db.canonicalize_clauses(clauses)
    if len(uniq) > max_clauses:
        uniq.sort(key=len)
        uniq = uniq[:max_clauses]
    m = len(uniq)
    if m == 0:
        return {"n_clauses": 0, "avg_len": 0.0, "num_1diff": 0, "k23_bicliques": 0}
    avg_len = sum(len(c) for c in uniq) / m
    res_to_lits: Dict[Clause, Set[int]] = defaultdict(set)
    for cl in uniq:
        if len(cl) > 16:
            continue
        for idx, lit in enumerate(cl):
            res = cl[:idx] + cl[idx + 1:]
            res_to_lits[res].add(lit)
    num_1diff = 0
    pair_ctx_count: Dict[Tuple[int, int], int] = defaultdict(int)
    for res, lset in res_to_lits.items():
        if len(lset) < 2:
            continue
        ls = sorted(lset)
        ln = len(ls)
        for i in range(ln):
            li = ls[i]
            for j in range(i + 1, ln):
                lj = ls[j]
                if li == -lj:
                    continue
                num_1diff += 1
                pair_ctx_count[(li, lj)] += 1
    k23 = sum(1 for q in pair_ctx_count.values() if q >= 3)
    return {"n_clauses": m, "avg_len": avg_len, "num_1diff": num_1diff, "k23_bicliques": k23}


@dataclass
class RobustSunflower:
    kernel: Clause
    r: int                     # |F_K| = number of petals
    kappa: float               # exact max kappa for |S| in {1, 2}
    delta1: int                # max single-literal degree in petals
    delta2: int                # max pair-literal degree in petals
    avg_petal_w: float         # average petal width |C \ K|
    kraft_weight: float        # sum_{P in P_K} 2^{-|P|}
    is_disjoint: bool          # True iff delta1 == 1 (classical Erdos-Rado sunflower)
    clause_ids: Tuple[int, ...] = ()


def find_robust_sunflowers(
    clauses: Sequence[Sequence[int]],
    min_r: int = 4,
    kappa: float = 2.0,
    max_k: int = 3,
    max_clauses: int = 600,
    exclude_subsumed_by: Optional[Sequence[Sequence[int]]] = None,
    orig_cids: Optional[Sequence[int]] = None,
) -> List[RobustSunflower]:
    r"""
    EXACT detector of kappa-spread ALWZ robust sunflowers over candidate kernels K
    of size |K| in 1..max_k (default 1, 2, 3), accelerated with exact Python int bitsets.

    A family of petals P_K = {C \ K : C in F_K} of size r = |P_K| is kappa-spread
    (for all non-empty S with |S| in {1, 2}) iff:
        deg_{P_K}(S) <= r / kappa^{|S|}
    i.e. kappa_max = min(r / Delta_1, sqrt(r / Delta_2)) >= kappa.
    (If all petals have |P| == 1, Delta_2 = 0 so the |S|=2 constraint is vacuous and kappa_max = r / Delta_1.)
    """
    if not clauses:
        return []

    # Deduplicate while preserving optional external clause IDs
    seen_cl: Set[Clause] = set()
    items: List[Tuple[Clause, int]] = []
    for idx, c in enumerate(clauses):
        s = set(c)
        if not s or any(-l in s for l in s):
            continue
        kc = tuple(sorted(s, key=lambda x: (abs(x), x)))
        if kc not in seen_cl:
            seen_cl.add(kc)
            cid = orig_cids[idx] if orig_cids is not None else idx
            items.append((kc, cid))

    if len(items) > max_clauses:
        # Keep shortest + most recent clauses (balanced view of live learned DB)
        half = max_clauses // 2
        recent = items[-half:]
        recent_set = {x[0] for x in recent}
        rest = [x for x in items[:-half] if x[0] not in recent_set]
        rest.sort(key=lambda x: len(x[0]))
        items = rest[: max_clauses - len(recent)] + recent

    n_cl = len(items)
    if n_cl < min_r:
        return []

    cl_list = [x[0] for x in items]
    cid_list = [x[1] for x in items]
    cl_sets = [set(c) for c in cl_list]

    # Build fast lookup of small clauses (len <= max_k) that would already subsume a kernel K
    subsumers_1: Set[int] = set()
    subsumers_2: Set[Tuple[int, int]] = set()
    subsumers_3: Set[Tuple[int, int, int]] = set()

    def _register_subsumer(cl_seq: Sequence[int]):
        ln = len(cl_seq)
        if ln == 1:
            subsumers_1.add(cl_seq[0])
        elif ln == 2:
            a, b = cl_seq[0], cl_seq[1]
            if (abs(a), a) > (abs(b), b):
                a, b = b, a
            subsumers_2.add((a, b))
        elif ln == 3:
            t = tuple(sorted(cl_seq, key=lambda x: (abs(x), x)))
            subsumers_3.add((t[0], t[1], t[2]))

    for c in cl_list:
        if len(c) <= max_k:
            _register_subsumer(c)
    if exclude_subsumed_by is not None:
        for c in exclude_subsumed_by:
            if 1 <= len(c) <= max_k:
                _register_subsumer(c)

    def is_already_subsumed(k_tup: Clause) -> bool:
        for l in k_tup:
            if l in subsumers_1:
                return True
        ln = len(k_tup)
        if ln >= 2:
            if ln == 2:
                return (k_tup[0], k_tup[1]) in subsumers_2
            a, b, c = k_tup[0], k_tup[1], k_tup[2]
            if (a, b) in subsumers_2 or (a, c) in subsumers_2 or (b, c) in subsumers_2:
                return True
            if (a, b, c) in subsumers_3:
                return True
        return False

    # Step 1: Inverted index + Python int bitsets for exact O(1) intersection/popcount
    lit_to_idxs: Dict[int, List[int]] = defaultdict(list)
    lit_mask: Dict[int, int] = defaultdict(int)
    for i, c in enumerate(cl_list):
        bit = 1 << i
        for l in c:
            lit_to_idxs[l].append(i)
            lit_mask[l] |= bit

    freq_lits_list: List[int] = sorted(
        (l for l, idxs in lit_to_idxs.items() if len(idxs) >= min_r),
        key=lambda x: (abs(x), x),
    )
    freq_lits: Set[int] = set(freq_lits_list)
    if not freq_lits:
        return []

    # Literals sorted by descending frequency for ultra-fast exact Delta_1 rejection
    top_check_lits: List[Tuple[int, int]] = sorted(
        ((l, lit_mask[l]) for l in freq_lits_list),
        key=lambda x: len(lit_to_idxs[x[0]]),
        reverse=True,
    )

    def passes_fast_delta1(mk: int, r: int, k_set: Set[int]) -> bool:
        """100% exact necessary condition: no literal in freq_lits \\ K may exceed r / kappa."""
        lim = int(r / kappa + 1e-9)
        for xl, xm in top_check_lits:
            if xl in k_set:
                continue
            if len(lit_to_idxs[xl]) <= lim:
                break
            if (mk & xm).bit_count() > lim:
                return False
        return True

    def mask_to_idxs(mk: int) -> List[int]:
        out: List[int] = []
        m = mk
        while m:
            lsb = m & -m
            out.append(lsb.bit_length() - 1)
            m ^= lsb
        return out

    candidates: List[Tuple[Clause, int, int]] = []  # (kernel, clause_mask, r)
    for l in freq_lits_list:
        k1 = (l,)
        mk = lit_mask[l]
        r = mk.bit_count()
        if not is_already_subsumed(k1) and passes_fast_delta1(mk, r, {l}):
            candidates.append((k1, mk, r))

    # Step 2: Exact Apriori mining for size-2 frequent kernels using bitsets
    if max_k >= 2:
        n_fl = len(freq_lits_list)
        freq_pairs: List[Tuple[int, int, int, int]] = []  # (i_a, i_b, mask_ab, r_ab)
        for i_a in range(n_fl):
            la = freq_lits_list[i_a]
            ma = lit_mask[la]
            for i_b in range(i_a + 1, n_fl):
                lb = freq_lits_list[i_b]
                if la == -lb:
                    continue
                mab = ma & lit_mask[lb]
                rab = mab.bit_count()
                if rab >= min_r:
                    freq_pairs.append((i_a, i_b, mab, rab))
                    p = (la, lb)
                    if not is_already_subsumed(p) and passes_fast_delta1(mab, rab, {la, lb}):
                        candidates.append((p, mab, rab))

        # Step 3: Exact Apriori mining for size-3 frequent kernels using bitsets
        if max_k >= 3 and freq_pairs:
            # Build adjacency of frequent pairs for O(1) triangle pruning
            pair_next: Dict[int, List[int]] = defaultdict(list)
            for i_a, i_b, _, _ in freq_pairs:
                pair_next[i_a].append(i_b)
            pair_sets: Dict[int, Set[int]] = {k: set(v) for k, v in pair_next.items()}
            for i_a, i_b, mab, _ in freq_pairs:
                la = freq_lits_list[i_a]
                lb = freq_lits_list[i_b]
                cand_cs = pair_next.get(i_b)
                if not cand_cs:
                    continue
                sa = pair_sets.get(i_a)
                if not sa:
                    continue
                for i_c in cand_cs:
                    if i_c not in sa:
                        continue
                    lc = freq_lits_list[i_c]
                    mabc = mab & lit_mask[lc]
                    rabc = mabc.bit_count()
                    if rabc >= min_r:
                        k3 = (la, lb, lc)
                        if not is_already_subsumed(k3) and passes_fast_delta1(mabc, rabc, {la, lb, lc}):
                            candidates.append((k3, mabc, rabc))

    # Step 4: Exact kappa_max evaluation on each surviving candidate kernel K
    results: List[RobustSunflower] = []
    for k_tup, mk, r_exp in candidates:
        idxs = mask_to_idxs(mk)
        k_set = set(k_tup)
        petals: List[List[int]] = []
        valid_cids: List[int] = []
        has_empty = False
        for i in idxs:
            p = [l for l in cl_list[i] if l not in k_set]
            if not p:
                has_empty = True
                break
            petals.append(p)
            valid_cids.append(cid_list[i])
        if has_empty:
            continue
        r = len(petals)
        if r < min_r:
            continue

        # Exact Delta_1
        c1: Dict[int, int] = defaultdict(int)
        max_p_len = 0
        sum_p_len = 0
        kraft = 0.0
        for p in petals:
            lp = len(p)
            sum_p_len += lp
            if lp > max_p_len:
                max_p_len = lp
            kraft += 2.0 ** (-lp) if lp <= 30 else 0.0
            for l in p:
                c1[l] += 1
        if not c1:
            continue
        delta1 = max(c1.values())
        kappa1 = r / delta1
        if kappa1 < kappa - 1e-12:
            continue

        # Exact Delta_2 using the exact c1 >= 2 optimization!
        if max_p_len <= 1:
            delta2 = 0
            kappa2 = float("inf")
        else:
            delta2 = 1
            rep_lits = {l for l, cnt in c1.items() if cnt >= 2}
            if len(rep_lits) >= 2:
                c2: Dict[Tuple[int, int], int] = defaultdict(int)
                for p in petals:
                    rp = [l for l in p if l in rep_lits]
                    lrp = len(rp)
                    if lrp < 2:
                        continue
                    for a_i in range(lrp):
                        la = rp[a_i]
                        for b_i in range(a_i + 1, lrp):
                            pair = (la, rp[b_i])
                            nv = c2[pair] + 1
                            c2[pair] = nv
                            if nv > delta2:
                                delta2 = nv
            kappa2 = math.sqrt(r / delta2)

        k_max = kappa1 if kappa1 < kappa2 else kappa2
        if k_max >= kappa - 1e-12:
            results.append(
                RobustSunflower(
                    kernel=k_tup,
                    r=r,
                    kappa=k_max,
                    delta1=delta1,
                    delta2=delta2,
                    avg_petal_w=sum_p_len / r,
                    kraft_weight=kraft,
                    is_disjoint=(delta1 == 1),
                    clause_ids=tuple(valid_cids),
                )
            )

    results.sort(key=lambda s: (s.kappa, s.kraft_weight, s.r, -len(s.kernel)), reverse=True)
    return results


# ============================================================================
# 3. UNIFIED 100%-SOUND 2WL-CDCL ENGINE WITH ALWZ & M08 INTEGRATION
# ============================================================================

def _luby(i: int) -> int:
    k = 1
    while (1 << k) - 1 < i:
        k += 1
    if i == (1 << k) - 1:
        return 1 << (k - 1)
    return _luby(i - (1 << (k - 1)) + 1)


@dataclass
class ALWZSolveResult:
    status: str  # "SAT", "UNSAT", "TIMEOUT"
    conflicts: int = 0            # main search conflicts
    probe_conflicts: int = 0      # conflicts inside ALWZ-Probe mini-CDCL
    total_conflicts: int = 0      # conflicts + probe_conflicts (honest total!)
    decisions: int = 0
    propagations: int = 0
    elapsed_ms: float = 0.0
    model: Optional[Dict[int, bool]] = None
    learned_count: int = 0
    # ALWZ diagnostics
    alwz_rounds: int = 0
    sunflowers_detected: int = 0
    probe_attempts: int = 0
    kernels_derived: int = 0
    kernels_up: int = 0
    kernels_cdcl: int = 0
    kernels_by_size: Dict[int, int] = field(default_factory=lambda: {1: 0, 2: 0, 3: 0})
    clauses_subsumed: int = 0
    # Optional learned DB snapshots (for Experiment 1)
    learned_history: Optional[List[Clause]] = None


def solve_cdcl_alwz(
    n_vars: int,
    clauses: Sequence[Clause],
    mode: str = "pure",
    max_conflicts: int = 120000,
    timeout_sec: float = 25.0,
    restart_base: int = 32,
    probe_budget: int = 4,
    alwz_min_r: int = 4,
    alwz_kappa: float = 2.0,
    max_probes_per_round: int = 6,
    record_learned: bool = False,
) -> ALWZSolveResult:
    """
    100% SOUND 2WL-CDCL solver supporting:
      - "pure"            : Baseline 2WL-CDCL (1-UIP, VSIDS, phase saving, Luby restarts)
      - "alwz_probe"      : Sound ALWZ kernel derivation (UP / mini-CDCL B <= 4) + petal subsumption
      - "alwz_branch"     : ALWZ kernel-guided VSIDS/branching & falsification phase bias
      - "m08"             : Track 23 champion M08_MartensiticAvalanche
      - "alwz_branch_m08" : M08 + ALWZ-Branch (zero probe conflicts)
      - "alwz_m08"        : Full ALWZ-Probe + ALWZ-Branch + M08
    """
    t0 = time.perf_counter()
    use_probe = mode in ("alwz_probe", "alwz_probe_up", "alwz_m08")
    use_branch = mode in ("alwz_branch", "alwz_branch_m08", "alwz_m08")
    use_m08 = mode in ("m08", "alwz_branch_m08", "alwz_m08")
    eff_probe_budget = 0 if mode == "alwz_probe_up" else probe_budget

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
    cl_is_kernel: List[bool] = []
    watches: Dict[int, List[int]] = defaultdict(list)

    trail: List[int] = []
    trail_lim: List[int] = []
    qhead = 0

    # ALWZ state
    alwz_bonus = [0.0] * (n_vars + 1)
    alwz_pol = [0.0] * (n_vars + 1)
    probed_r: Dict[Clause, int] = {}
    learned_history: Optional[List[Clause]] = [] if record_learned else None

    def lit_val(lit: int) -> int:
        v = val[abs(lit)]
        return v if lit > 0 else -v

    def assign(lit: int, dl: int, reas: Optional[int], save_phase: bool = True) -> bool:
        v = abs(lit)
        s = 1 if lit > 0 else -1
        if val[v] != 0:
            return val[v] == s
        val[v] = s
        level[v] = dl
        reason[v] = reas
        if save_phase:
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
            return ALWZSolveResult("UNSAT", elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        if len(cl) == 1:
            if not assign(cl[0], 0, None):
                return ALWZSolveResult("UNSAT", elapsed_ms=(time.perf_counter() - t0) * 1000.0)
            continue
        cid = len(db_cl)
        db_cl.append(cl)
        cl_alive.append(True)
        cl_is_learnt.append(False)
        cl_is_kernel.append(False)
        watches[cl[0]].append(cid)
        watches[cl[1]].append(cid)
        for lit in cl:
            activity[abs(lit)] += 0.1

    n_orig_db = len(db_cl)
    propagations = 0
    conflicts = 0
    probe_conflicts = 0
    decisions = 0
    learned_count = 0

    alwz_rounds = 0
    sunflowers_detected = 0
    probe_attempts = 0
    kernels_derived = 0
    kernels_up = 0
    kernels_cdcl = 0
    kernels_by_size = {1: 0, 2: 0, 3: 0}
    clauses_subsumed = 0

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

    def bump(v: int):
        nonlocal var_inc
        activity[v] += var_inc
        if activity[v] > 1e100:
            for k in range(1, n_vars + 1):
                activity[k] *= 1e-100
            var_inc *= 1e-100

    def analyze(confl_cid: int, bump_vars: bool = True) -> Tuple[List[int], int]:
        dl = len(trail_lim)
        seen = [False] * (n_vars + 1)
        learnt: List[int] = [0]
        counter = 0
        p = 0
        idx = len(trail) - 1
        cid: Optional[int] = confl_cid
        while True:
            assert cid is not None
            cl = db_cl[cid]
            start = 1 if p != 0 else 0
            for j in range(start, len(cl)):
                q = cl[j]
                v = abs(q)
                if not seen[v] and level[v] > 0:
                    seen[v] = True
                    if bump_vars:
                        bump(v)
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
        if len(learnt) == 1:
            return learnt, 0
        best_i = 1
        best_lv = level[abs(learnt[1])]
        for i in range(2, len(learnt)):
            lv = level[abs(learnt[i])]
            if lv > best_lv:
                best_lv = lv
                best_i = i
        learnt[1], learnt[best_i] = learnt[best_i], learnt[1]
        return learnt, best_lv

    def probe_kernel_sound(kernel: Clause, budget: int) -> Tuple[str, Optional[Clause], int]:
        """
        100% SOUND bounded refutation of Phi U L U {~kernel} at decision level 0.
        Uses exact MiniSat assumption levels + clean rollback of temporary clauses.
        Returns (outcome, proved_clause_or_None, conflicts_used):
          - "PROVED_UP"   : refuted by pure UP (0 conflicts) -> proved_clause = eff_K
          - "PROVED_CDCL" : refuted within <= budget conflicts -> proved_clause = eff_K
          - "UNIT"        : derived globally sound level-0 unit -> proved_clause = (u,)
          - "SATISFIED"   : kernel already satisfied at level 0
          - "UNKNOWN"     : not refuted within budget
        """
        assert len(trail_lim) == 0
        eff_k: List[int] = []
        for l in kernel:
            lv = lit_val(l)
            if lv == 1:
                return "SATISFIED", None, 0
            if lv == 0:
                eff_k.append(l)
        if not eff_k:
            return "PROVED_UP", (), 0

        eff_tup = tuple(eff_k)
        assumps = [-l for l in eff_k]
        saved_db_len = len(db_cl)
        saved_trail_len = len(trail)
        saved_phase = phase[:]

        def rollback():
            backtrack(0)
            assert len(trail) == saved_trail_len and len(trail_lim) == 0
            for cid in range(saved_db_len, len(db_cl)):
                c = db_cl[cid]
                for wl_lit in (c[0], c[1]):
                    wl = watches[wl_lit]
                    try:
                        idx_w = wl.index(cid)
                        wl[idx_w] = wl[-1]
                        wl.pop()
                    except ValueError:
                        pass
            del db_cl[saved_db_len:]
            del cl_alive[saved_db_len:]
            del cl_is_learnt[saved_db_len:]
            del cl_is_kernel[saved_db_len:]
            phase[:] = saved_phase

        def push_remaining_assumptions() -> bool:
            """Push unassigned assumption literals; return True if refuted!"""
            for alit in assumps:
                lv = lit_val(alit)
                if lv == -1:
                    return True
                if lv == 1:
                    continue
                trail_lim.append(len(trail))
                assign(alit, len(trail_lim), None, save_phase=False)
                if propagate() is not None:
                    return True
            return False

        # Step 1: Pure UP check (0 conflicts)
        if push_remaining_assumptions():
            rollback()
            return "PROVED_UP", eff_tup, 0

        if budget <= 0:
            rollback()
            return "UNKNOWN", None, 0

        # Step 2: Bounded mini-CDCL search above pure assumption levels 1..assump_dl
        assump_dl = len(trail_lim)
        p_confs = 0

        while p_confs < budget:
            # Pick unassigned variable with highest VSIDS activity
            best_v = 0
            best_act = -1.0
            for v in range(1, n_vars + 1):
                if val[v] == 0 and activity[v] > best_act:
                    best_act = activity[v]
                    best_v = v
            if best_v == 0:
                # Full satisfying assignment under ~eff_k -> definitely not entailed!
                rollback()
                return "UNKNOWN", None, p_confs

            trail_lim.append(len(trail))
            dlit = best_v if phase[best_v] > 0 else -best_v
            assign(dlit, len(trail_lim), None, save_phase=False)

            while True:
                confl = propagate()
                if confl is None:
                    break
                p_confs += 1
                if len(trail_lim) <= assump_dl:
                    rollback()
                    return "PROVED_CDCL", eff_tup, p_confs
                learnt, bt_dl = analyze(confl, bump_vars=False)
                if len(learnt) == 1 or bt_dl == 0:
                    u = learnt[0]
                    rollback()
                    return "UNIT", (u,), p_confs
                if bt_dl <= assump_dl:
                    backtrack(bt_dl)
                    cid = len(db_cl)
                    db_cl.append(learnt)
                    cl_alive.append(True)
                    cl_is_learnt.append(True)
                    cl_is_kernel.append(False)
                    watches[learnt[0]].append(cid)
                    watches[learnt[1]].append(cid)
                    assign(learnt[0], bt_dl, cid, save_phase=False)
                    if propagate() is not None:
                        rollback()
                        return "PROVED_CDCL", eff_tup, p_confs
                    if push_remaining_assumptions():
                        rollback()
                        return "PROVED_CDCL", eff_tup, p_confs
                    assump_dl = len(trail_lim)
                    break
                else:
                    backtrack(bt_dl)
                    cid = len(db_cl)
                    db_cl.append(learnt)
                    cl_alive.append(True)
                    cl_is_learnt.append(True)
                    cl_is_kernel.append(False)
                    watches[learnt[0]].append(cid)
                    watches[learnt[1]].append(cid)
                    assign(learnt[0], bt_dl, cid, save_phase=False)
                    if p_confs >= budget:
                        rollback()
                        return "UNKNOWN", None, p_confs

        rollback()
        return "UNKNOWN", None, p_confs

    def run_alwz_round() -> bool:
        """
        Executed strictly at decision level 0 (at restarts).
        Returns True if immediate UNSAT is derived at level 0!
        """
        nonlocal alwz_rounds, sunflowers_detected, probe_attempts, probe_conflicts
        nonlocal kernels_derived, kernels_up, kernels_cdcl, clauses_subsumed, learned_count
        assert len(trail_lim) == 0

        # Gather active learned clauses (filtered against level-0 units)
        active_learnt: List[Clause] = []
        active_cids: List[int] = []
        for cid in range(n_orig_db, len(db_cl)):
            if not cl_alive[cid]:
                continue
            cl = db_cl[cid]
            sat = False
            red: List[int] = []
            for l in cl:
                lv = lit_val(l)
                if lv == 1:
                    sat = True
                    break
                elif lv == 0:
                    red.append(l)
            if sat:
                continue
            if not red:
                return True
            active_learnt.append(tuple(red))
            active_cids.append(cid)

        if len(active_learnt) < max(12, alwz_min_r * 3):
            return False

        alwz_rounds += 1
        orig_small = [c for c in db_cl[:n_orig_db] if len(c) <= 3]
        sfs = find_robust_sunflowers(
            active_learnt,
            min_r=alwz_min_r,
            kappa=alwz_kappa,
            max_k=3,
            max_clauses=450,
            exclude_subsumed_by=orig_small,
            orig_cids=active_cids,
        )
        sunflowers_detected += len(sfs)
        if not sfs:
            if use_branch:
                for v in range(1, n_vars + 1):
                    alwz_bonus[v] *= 0.6
                    alwz_pol[v] *= 0.6
            return False

        # (b) ALWZ-Branch: boost kernel variables and falsification polarity
        if use_branch:
            raw_b = [0.0] * (n_vars + 1)
            raw_p = [0.0] * (n_vars + 1)
            for sf in sfs[:25]:
                w_sf = (sf.kappa ** 1.5) * (1.0 + sf.kraft_weight) / len(sf.kernel)
                for l in sf.kernel:
                    v = abs(l)
                    raw_b[v] += w_sf
                    raw_p[v] += (-w_sf if l > 0 else w_sf)
            mx_b = max(raw_b) + 1e-12
            for v in range(1, n_vars + 1):
                alwz_bonus[v] = 0.45 * alwz_bonus[v] + 0.55 * (raw_b[v] / mx_b)
                alwz_pol[v] = 0.45 * alwz_pol[v] + 0.55 * (raw_p[v] / mx_b)
            # Small direct VSIDS bump on top sunflower kernel right after restart
            top_sf = sfs[0]
            if top_sf.kappa >= 2.2:
                for l in top_sf.kernel:
                    activity[abs(l)] += 1.5 * var_inc

        # (a) ALWZ-Probe: test top kernels with UP / mini-CDCL (budget <= 4)
        if use_probe:
            # Rank probe candidates: favor high Kraft weight (short petals!), high kappa, short |K|
            probe_cands = sorted(
                sfs,
                key=lambda s: (s.kraft_weight * s.kappa / len(s.kernel), s.kappa, s.r),
                reverse=True,
            )
            probed_this_round = 0
            for sf in probe_cands:
                if probed_this_round >= max_probes_per_round:
                    break
                k_tup = sf.kernel
                prev_r = probed_r.get(k_tup, 0)
                if prev_r > 0 and sf.r < int(prev_r * 1.5) + 2:
                    continue
                probed_r[k_tup] = sf.r
                probed_this_round += 1
                probe_attempts += 1

                outcome, proved, p_c = probe_kernel_sound(k_tup, eff_probe_budget)
                probe_conflicts += p_c

                if outcome in ("PROVED_UP", "PROVED_CDCL", "UNIT") and proved is not None:
                    # Clean proved clause against current level-0 units
                    eff_p: List[int] = []
                    already_sat = False
                    for l in proved:
                        lv = lit_val(l)
                        if lv == 1:
                            already_sat = True
                            break
                        elif lv == 0:
                            eff_p.append(l)
                    if already_sat:
                        continue
                    kernels_derived += 1
                    if outcome == "PROVED_UP":
                        kernels_up += 1
                    else:
                        kernels_cdcl += 1
                    klen = min(3, max(1, len(eff_p))) if eff_p else 1
                    kernels_by_size[klen] = kernels_by_size.get(klen, 0) + 1

                    if len(eff_p) == 0:
                        return True
                    elif len(eff_p) == 1:
                        if not assign(eff_p[0], 0, None):
                            return True
                        if propagate() is not None:
                            return True
                    else:
                        # Soundly add short kernel clause K!
                        cid = len(db_cl)
                        db_cl.append(eff_p)
                        cl_alive.append(True)
                        cl_is_learnt.append(True)
                        cl_is_kernel.append(True)
                        watches[eff_p[0]].append(cid)
                        watches[eff_p[1]].append(cid)
                        learned_count += 1
                        if record_learned and learned_history is not None:
                            learned_history.append(tuple(sorted(eff_p, key=lambda x: (abs(x), x))))

                        # Forward-subsume all non-original learned petals containing eff_p!
                        eff_set = set(eff_p)
                        for pcid in sf.clause_ids:
                            if pcid >= n_orig_db and cl_alive[pcid] and not cl_is_kernel[pcid]:
                                pcl = db_cl[pcid]
                                # Safe at dl == 0: ensure not a level-0 reason
                                if reason[abs(pcl[0])] == pcid or reason[abs(pcl[1])] == pcid:
                                    continue
                                if eff_set.issubset(pcl):
                                    cl_alive[pcid] = False
                                    clauses_subsumed += 1
        return False

    def martensitic_shear_pick(top_vars: List[int]) -> Optional[int]:
        """Exact 100%-sound M08_MartensiticAvalanche from Track 23."""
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
                        if not assign(-lit, 0, None):
                            return 0
                        if propagate() is not None:
                            return 0
                        return None
                    else:
                        return lit
                waves[s_idx] = wave_sz
            score = (waves[0] + 1) * (waves[1] + 1) + 0.1 * (waves[0] + waves[1])
            if score > best_wave:
                best_wave = score
                best_lit = v if (waves[0] >= waves[1]) else -v
        return best_lit

    if propagate() is not None:
        return ALWZSolveResult(
            "UNSAT", 0, 0, 0, 0, propagations, (time.perf_counter() - t0) * 1000.0,
            learned_history=learned_history,
        )

    restart_idx = 1
    next_restart = restart_base * _luby(restart_idx)
    conflicts_since_restart = 0

    while True:
        total_c = conflicts + probe_conflicts
        if total_c >= max_conflicts or (conflicts & 63 == 0 and time.perf_counter() - t0 > timeout_sec):
            return ALWZSolveResult(
                "TIMEOUT", conflicts, probe_conflicts, total_c, decisions, propagations,
                (time.perf_counter() - t0) * 1000.0, None, learned_count,
                alwz_rounds, sunflowers_detected, probe_attempts, kernels_derived,
                kernels_up, kernels_cdcl, kernels_by_size, clauses_subsumed, learned_history,
            )

        unassigned = [v for v in range(1, n_vars + 1) if val[v] == 0]
        if not unassigned:
            model = {v: (val[v] == 1) for v in range(1, n_vars + 1)}
            assert db.verify_model(clauses, model), f"Solver ({mode}) returned invalid SAT model!"
            return ALWZSolveResult(
                "SAT", conflicts, probe_conflicts, total_c, decisions, propagations,
                (time.perf_counter() - t0) * 1000.0, model, learned_count,
                alwz_rounds, sunflowers_detected, probe_attempts, kernels_derived,
                kernels_up, kernels_cdcl, kernels_by_size, clauses_subsumed, learned_history,
            )

        max_act = max(activity[v] for v in unassigned)
        inv_act = 1.0 / (max_act + 1e-12)

        def score_var(v: int) -> float:
            sc = activity[v] * inv_act
            if use_branch:
                sc += 0.45 * alwz_bonus[v]
            return sc

        chosen_lit: Optional[int] = None
        if use_m08 and len(trail_lim) <= 3 and len(unassigned) > 1:
            top_k = sorted(unassigned, key=score_var, reverse=True)[:6]
            probe_res = martensitic_shear_pick(top_k)
            if probe_res == 0:
                return ALWZSolveResult(
                    "UNSAT", conflicts, probe_conflicts, conflicts + probe_conflicts, decisions,
                    propagations, (time.perf_counter() - t0) * 1000.0, None, learned_count,
                    alwz_rounds, sunflowers_detected, probe_attempts, kernels_derived,
                    kernels_up, kernels_cdcl, kernels_by_size, clauses_subsumed, learned_history,
                )
            elif probe_res is None:
                continue
            else:
                chosen_lit = probe_res

        if chosen_lit is None:
            best_v = max(unassigned, key=score_var)
            pol = phase[best_v]
            if use_branch and alwz_bonus[best_v] > 0.25 and abs(alwz_pol[best_v]) > 0.05:
                pol = 1 if alwz_pol[best_v] > 0 else -1
            chosen_lit = best_v if pol > 0 else -best_v

        decisions += 1
        trail_lim.append(len(trail))
        assign(chosen_lit, len(trail_lim), None)

        while True:
            confl = propagate()
            if confl is None:
                break
            conflicts += 1
            conflicts_since_restart += 1
            if len(trail_lim) == 0:
                return ALWZSolveResult(
                    "UNSAT", conflicts, probe_conflicts, conflicts + probe_conflicts, decisions,
                    propagations, (time.perf_counter() - t0) * 1000.0, None, learned_count,
                    alwz_rounds, sunflowers_detected, probe_attempts, kernels_derived,
                    kernels_up, kernels_cdcl, kernels_by_size, clauses_subsumed, learned_history,
                )
            learnt, bt_dl = analyze(confl, bump_vars=True)
            backtrack(bt_dl)
            if len(learnt) == 1:
                assign(learnt[0], 0, None)
                if record_learned and learned_history is not None:
                    learned_history.append((learnt[0],))
            else:
                cid = len(db_cl)
                db_cl.append(learnt)
                cl_alive.append(True)
                cl_is_learnt.append(True)
                cl_is_kernel.append(False)
                watches[learnt[0]].append(cid)
                watches[learnt[1]].append(cid)
                learned_count += 1
                if record_learned and learned_history is not None:
                    learned_history.append(tuple(sorted(learnt, key=lambda x: (abs(x), x))))
                assign(learnt[0], bt_dl, cid)
            var_inc /= var_decay

        if conflicts_since_restart >= next_restart:
            backtrack(0)
            restart_idx += 1
            next_restart = restart_base * _luby(restart_idx)
            conflicts_since_restart = 0
            if use_probe or use_branch:
                if run_alwz_round():
                    return ALWZSolveResult(
                        "UNSAT", conflicts, probe_conflicts, conflicts + probe_conflicts, decisions,
                        propagations, (time.perf_counter() - t0) * 1000.0, None, learned_count,
                        alwz_rounds, sunflowers_detected, probe_attempts, kernels_derived,
                        kernels_up, kernels_cdcl, kernels_by_size, clauses_subsumed, learned_history,
                    )


# ============================================================================
# 4. BOUNDED REFUTATION ORACLE FOR EXPERIMENT 1 (KERNEL SOUNDNESS RATE)
# ============================================================================

def test_bounded_refutation(
    n_vars: int,
    base_clauses: Sequence[Clause],
    kernel: Clause,
    budgets: Tuple[int, ...] = (0, 2, 5, 10),
) -> Dict[int, bool]:
    """
    100%-sound test of whether `base_clauses U {~l : l in kernel}` is refuted by:
      - budget 0  : pure Unit Propagation (UP / RUP)
      - budget B  : bounded 2WL-CDCL with <= B conflicts
    """
    aug = list(base_clauses) + [(-l,) for l in kernel]
    max_b = max(budgets)
    # Quick exact UP + bounded CDCL run up to max_b conflicts
    r = db.solve_cdcl_2wl(n_vars, aug, max_conflicts=max_b, timeout_sec=2.0, restart_base=100)
    out: Dict[int, bool] = {}
    for b in budgets:
        out[b] = (r.status == "UNSAT" and r.conflicts <= b)
    return out


def _worker_exp1_instance(args) -> Dict[str, Any]:
    fam_name, n_vars, inst_id, orig_clauses, expected_status = args
    # Harvest live learned clauses from baseline Pure CDCL
    res = solve_cdcl_alwz(n_vars, orig_clauses, mode="pure", restart_base=32, record_learned=True)
    assert res.status == expected_status, f"Expected {expected_status}, got {res.status} on {fam_name}"
    hist = res.learned_history or []

    # Take a genuinely mid-proof live snapshot at 70% of learned clauses (before final UNSAT collapse)
    # Also compute full DB stats for completeness
    snap_end = max(1, int(len(hist) * 0.70))
    snap_clauses = hist[:snap_end]

    # Measure Track 10 K_{2,3} bicliques on live snapshot & full DB
    k23_snap = count_k23_bicliques(snap_clauses, max_clauses=1000)
    k23_full = count_k23_bicliques(hist, max_clauses=1000)

    # Measure ALWZ robust sunflowers on live snapshot (kappa >= 2.0, r >= 4)
    sfs_snap = find_robust_sunflowers(
        snap_clauses,
        min_r=4,
        kappa=2.0,
        max_k=3,
        max_clauses=800,
        exclude_subsumed_by=orig_clauses,
    )
    sfs_full = find_robust_sunflowers(
        hist,
        min_r=4,
        kappa=2.0,
        max_k=3,
        max_clauses=800,
        exclude_subsumed_by=orig_clauses,
    )

    # Also compute true max_kappa (even if < 2.0) for diagnostic completeness (e.g. PHP_6/7)
    true_max_kappa = max((s.kappa for s in sfs_snap), default=0.0)
    if true_max_kappa == 0.0 and len(snap_clauses) >= 4:
        sfs_low = find_robust_sunflowers(
            snap_clauses,
            min_r=4,
            kappa=1.0,
            max_k=2,
            max_clauses=500,
            exclude_subsumed_by=orig_clauses,
        )
        true_max_kappa = max((s.kappa for s in sfs_low), default=0.0)
    def summarize_sfs(sfs: List[RobustSunflower], override_max_k: Optional[float] = None) -> Dict[str, Any]:
        c_k2 = len(sfs)
        c_k2_r10 = sum(1 for s in sfs if s.r >= 10)
        c_k3 = sum(1 for s in sfs if s.kappa >= 3.0 - 1e-12)
        c_k4 = sum(1 for s in sfs if s.kappa >= 4.0 - 1e-12)
        c_disj = sum(1 for s in sfs if s.is_disjoint)
        c_ovlp = sum(1 for s in sfs if not s.is_disjoint)
        by_k = {1: 0, 2: 0, 3: 0}
        for s in sfs:
            by_k[len(s.kernel)] += 1
        max_kap = max((s.kappa for s in sfs), default=0.0)
        if override_max_k is not None and override_max_k > max_kap:
            max_kap = override_max_k
        max_r = max((s.r for s in sfs), default=0)
        avg_pw = statistics.mean([s.avg_petal_w for s in sfs]) if sfs else 0.0
        avg_kw = statistics.mean([s.kraft_weight for s in sfs]) if sfs else 0.0
        return {
            "k2_r4": c_k2,
            "k2_r10": c_k2_r10,
            "k3": c_k3,
            "k4": c_k4,
            "disjoint": c_disj,
            "overlapping": c_ovlp,
            "by_k": by_k,
            "max_kappa": max_kap,
            "max_r": max_r,
            "avg_petal_w": avg_pw,
            "avg_kraft_w": avg_kw,
        }

    # Kernel Soundness Rate (Bounded Refutation Rate) on top 25 detected kernels in live snapshot
    # Tested against: (1) Phi_orig U L_snap, (2) Phi_orig alone, (3) Random control K_rand of same |K|
    budgets = (0, 2, 5, 10)
    combined_db = list(orig_clauses) + list(snap_clauses)
    top_sfs = sfs_snap[:25]

    ksr_comb = {b: 0 for b in budgets}
    ksr_orig = {b: 0 for b in budgets}
    ksr_rand = {b: 0 for b in budgets}
    ksr_by_kappa = {
        "k2_3": {"n": 0, 0: 0, 2: 0, 5: 0, 10: 0},
        "k3_4": {"n": 0, 0: 0, 2: 0, 5: 0, 10: 0},
        "k4p": {"n": 0, 0: 0, 2: 0, 5: 0, 10: 0},
    }
    ksr_by_size = {
        1: {"n": 0, 0: 0, 2: 0, 5: 0, 10: 0},
        2: {"n": 0, 0: 0, 2: 0, 5: 0, 10: 0},
        3: {"n": 0, 0: 0, 2: 0, 5: 0, 10: 0},
    }

    # Active literal pool for fair random control K_rand
    active_lits = sorted({l for c in snap_clauses for l in c})
    rng = random.Random(90001 + hash((fam_name, inst_id)) % 100000)

    n_tested = len(top_sfs)
    for sf in top_sfs:
        r_comb = test_bounded_refutation(n_vars, combined_db, sf.kernel, budgets)
        r_orig = test_bounded_refutation(n_vars, orig_clauses, sf.kernel, budgets)
        tier = "k4p" if sf.kappa >= 4.0 - 1e-12 else ("k3_4" if sf.kappa >= 3.0 - 1e-12 else "k2_3")
        kl = len(sf.kernel)
        ksr_by_kappa[tier]["n"] += 1
        ksr_by_size[kl]["n"] += 1
        for b in budgets:
            if r_comb[b]:
                ksr_comb[b] += 1
                ksr_by_kappa[tier][b] += 1
                ksr_by_size[kl][b] += 1
            if r_orig[b]:
                ksr_orig[b] += 1

        # Sample random control kernel of exact same size kl with distinct vars from active_lits
        if len(active_lits) >= kl:
            for _ in range(20):
                rk = tuple(sorted(rng.sample(active_lits, kl), key=lambda x: (abs(x), x)))
                if len({abs(l) for l in rk}) == kl:
                    break
            r_rnd = test_bounded_refutation(n_vars, combined_db, rk, budgets)
            for b in budgets:
                if r_rnd[b]:
                    ksr_rand[b] += 1

    return {
        "family": fam_name,
        "n_vars": n_vars,
        "inst_id": inst_id,
        "status": expected_status,
        "total_confs": res.conflicts,
        "n_learnt_snap": len(snap_clauses),
        "n_learnt_full": len(hist),
        "k23_snap": k23_snap,
        "k23_full": k23_full,
        "sf_snap": summarize_sfs(sfs_snap, override_max_k=true_max_kappa),
        "sf_full": summarize_sfs(sfs_full),
        "n_tested": n_tested,
        "ksr_comb": ksr_comb,
        "ksr_orig": ksr_orig,
        "ksr_rand": ksr_rand,
        "ksr_by_kappa": ksr_by_kappa,
        "ksr_by_size": ksr_by_size,
    }


def _worker_solve(args) -> Dict[str, Any]:
    tag, n_vars, inst_id, clauses, mode, expected_status, max_confs, timeout_s = args
    r = solve_cdcl_alwz(
        n_vars,
        clauses,
        mode=mode,
        max_conflicts=max_confs,
        timeout_sec=timeout_s,
        restart_base=32,
        probe_budget=4,
        alwz_min_r=4,
        alwz_kappa=2.0,
        max_probes_per_round=6,
    )
    # 100% Soundness Assertions!
    if expected_status == "SAT":
        assert r.status != "UNSAT", f"SOUNDNESS VIOLATION! {mode} returned false UNSAT on {tag} #{inst_id}!"
        if r.status == "SAT":
            assert r.model is not None and db.verify_model(clauses, r.model), f"Invalid SAT model by {mode}!"
    elif expected_status == "UNSAT":
        assert r.status != "SAT", f"SOUNDNESS VIOLATION! {mode} returned false SAT on {tag} #{inst_id}!"

    return {
        "tag": tag,
        "n_vars": n_vars,
        "inst_id": inst_id,
        "mode": mode,
        "status": r.status,
        "conflicts": r.conflicts,
        "probe_conflicts": r.probe_conflicts,
        "total_conflicts": r.total_conflicts,
        "decisions": r.decisions,
        "propagations": r.propagations,
        "elapsed_ms": r.elapsed_ms,
        "alwz_rounds": r.alwz_rounds,
        "sunflowers_detected": r.sunflowers_detected,
        "probe_attempts": r.probe_attempts,
        "kernels_derived": r.kernels_derived,
        "kernels_up": r.kernels_up,
        "kernels_cdcl": r.kernels_cdcl,
        "kernels_by_size": r.kernels_by_size,
        "clauses_subsumed": r.clauses_subsumed,
    }


# ============================================================================
# 5. MAIN EXPERIMENT RUNNER
# ============================================================================

def main():
    t_start = time.perf_counter()
    n_workers = min(8, os.cpu_count() or 4)
    print("=" * 95, flush=True)
    print(f"TRACK 34: ALWZ ROBUST SUNFLOWERS IN CDCL (workers={n_workers})", flush=True)
    print("=" * 95, flush=True)

    with mp.Pool(processes=n_workers) as pool:
        # --------------------------------------------------------------------
        # STEP 0: COLLECT UNSEEN BENCHMARK INSTANCES
        # --------------------------------------------------------------------
        print("\n[Step 0] Collecting unseen benchmark families...", flush=True)
        t0 = time.perf_counter()

        diamond_ns = [36, 48, 60, 72]
        diamond_unsat: Dict[int, List[Tuple[int, List[Clause]]]] = {}
        for n in diamond_ns:
            _, u = collect_diamond_parallel(pool, n, n_sat=0, n_unsat=8, seed_start=810000 + n * 1000)
            diamond_unsat[n] = u
            print(f"  Diamond-3SAT UNSAT n={n}: 8 instances collected", flush=True)

        # 15 unseen Diamond-3SAT SAT instances for mandatory 0% false-UNSAT soundness test
        sat36, _ = collect_diamond_parallel(pool, 36, n_sat=5, n_unsat=0, seed_start=850000)
        sat48, _ = collect_diamond_parallel(pool, 48, n_sat=5, n_unsat=0, seed_start=860000)
        sat54, _ = collect_diamond_parallel(pool, 54, n_sat=5, n_unsat=0, seed_start=870000)
        diamond_sat_15: List[Tuple[int, int, List[Clause]]] = (
            [(36, sd, c) for sd, c in sat36]
            + [(48, sd, c) for sd, c in sat48]
            + [(54, sd, c) for sd, c in sat54]
        )
        print(f"  Diamond-3SAT SAT (soundness test): {len(diamond_sat_15)} unseen instances (n=36,48,54)", flush=True)

        # Random 3-SAT UNSAT (m/n = 4.26)
        r3_ns = [50, 70, 90]
        r3_unsat: Dict[int, List[Tuple[int, List[Clause]]]] = {}
        for n in r3_ns:
            r3_unsat[n] = collect_r3sat_unsat_parallel(pool, n, n_unsat=6, seed_start=910000 + n * 1000)
            print(f"  Random 3-SAT UNSAT n={n} (m/n=4.26): 6 instances collected", flush=True)

        php6 = db.generate_php(6)
        php7 = db.generate_php(7)
        tseitin18 = [(sd, db.generate_tseitin(18, seed=sd, unsat=True)) for sd in range(42, 47)]
        print(f"  Structured: PHP_6 (n={php6[0]}), PHP_7 (n={php7[0]}), 5x Tseitin(18) (n={tseitin18[0][1][0]})", flush=True)
        print(f"  Collection finished in {time.perf_counter() - t0:.1f}s.", flush=True)

        # --------------------------------------------------------------------
        # EXPERIMENT 1: HUNT FOR ROBUST SUNFLOWERS IN LIVE LEARNED CLAUSE DBs
        # --------------------------------------------------------------------
        print("\n" + "=" * 95, flush=True)
        print("[Experiment 1] Hunting K_{2,3} vs ALWZ Robust Sunflowers in Live CDCL Learned DBs (70% snap)", flush=True)
        print("=" * 95, flush=True)
        t1 = time.perf_counter()

        exp1_jobs = []
        for n in diamond_ns:
            for sd, cls in diamond_unsat[n]:
                exp1_jobs.append((f"Diamond-UNSAT({n})", n, sd, cls, "UNSAT"))
        for n in r3_ns:
            for sd, cls in r3_unsat[n]:
                exp1_jobs.append((f"Rand3SAT({n})", n, sd, cls, "UNSAT"))
        exp1_jobs.append(("PHP_6", php6[0], 6, php6[1], "UNSAT"))
        exp1_jobs.append(("PHP_7", php7[0], 7, php7[1], "UNSAT"))
        for sd, (nv, cls) in tseitin18:
            exp1_jobs.append(("Tseitin(18)", nv, sd, cls, "UNSAT"))
        # Live SAT control (Diamond-SAT n=48, 5 instances)
        for sd, cls in sat48:
            exp1_jobs.append(("Diamond-SAT(48)", 48, sd, cls, "SAT"))

        exp1_raw = pool.map(_worker_exp1_instance, exp1_jobs)

        # Aggregate Experiment 1 by family
        fam_order = (
            [f"Diamond-UNSAT({n})" for n in diamond_ns]
            + [f"Rand3SAT({n})" for n in r3_ns]
            + ["PHP_6", "PHP_7", "Tseitin(18)", "Diamond-SAT(48)"]
        )
        exp1_by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in exp1_raw:
            exp1_by_fam[row["family"]].append(row)

        print(
            f"{'Family':<18} | {'|L|':>5} {'w_avg':>5} | {'K23':>5} | "
            f"{'k>=2':>6} {'r>=10':>5} {'k>=3':>5} {'k>=4':>5} {'ovlp%':>5} {'kmax':>5} | "
            f"{'KSR(UP/2/5/10)%':>21} | {'Rand(UP/2/5/10)%':>19}",
            flush=True,
        )
        print("-" * 116, flush=True)

        exp1_summary: Dict[str, Any] = {}
        global_by_kappa = {t: {"n": 0, 0: 0, 2: 0, 5: 0, 10: 0} for t in ("k2_3", "k3_4", "k4p")}
        global_by_size = {k: {"n": 0, 0: 0, 2: 0, 5: 0, 10: 0} for k in (1, 2, 3)}

        for fam in fam_order:
            rows = exp1_by_fam[fam]
            m_l = statistics.mean(r["n_learnt_snap"] for r in rows)
            m_w = statistics.mean(r["k23_snap"]["avg_len"] for r in rows)
            m_k23 = statistics.mean(r["k23_snap"]["k23_bicliques"] for r in rows)
            m_k23_full = statistics.mean(r["k23_full"]["k23_bicliques"] for r in rows)
            m_k2 = statistics.mean(r["sf_snap"]["k2_r4"] for r in rows)
            m_r10 = statistics.mean(r["sf_snap"]["k2_r10"] for r in rows)
            m_k3 = statistics.mean(r["sf_snap"]["k3"] for r in rows)
            m_k4 = statistics.mean(r["sf_snap"]["k4"] for r in rows)
            tot_sf = sum(r["sf_snap"]["k2_r4"] for r in rows)
            tot_ovlp = sum(r["sf_snap"]["overlapping"] for r in rows)
            ovlp_pct = (100.0 * tot_ovlp / tot_sf) if tot_sf > 0 else 0.0
            m_kmax = statistics.mean(r["sf_snap"]["max_kappa"] for r in rows)
            m_k2_full = statistics.mean(r["sf_full"]["k2_r4"] for r in rows)
            m_k3_full = statistics.mean(r["sf_full"]["k3"] for r in rows)
            m_k4_full = statistics.mean(r["sf_full"]["k4"] for r in rows)

            nt = sum(r["n_tested"] for r in rows)
            comb_pct = {b: (100.0 * sum(r["ksr_comb"][b] for r in rows) / nt if nt else 0.0) for b in (0, 2, 5, 10)}
            orig_pct = {b: (100.0 * sum(r["ksr_orig"][b] for r in rows) / nt if nt else 0.0) for b in (0, 2, 5, 10)}
            rand_pct = {b: (100.0 * sum(r["ksr_rand"][b] for r in rows) / nt if nt else 0.0) for b in (0, 2, 5, 10)}

            if fam != "Diamond-SAT(48)":
                for r in rows:
                    for t in ("k2_3", "k3_4", "k4p"):
                        global_by_kappa[t]["n"] += r["ksr_by_kappa"][t]["n"]
                        for b in (0, 2, 5, 10):
                            global_by_kappa[t][b] += r["ksr_by_kappa"][t][b]
                    for k in (1, 2, 3):
                        global_by_size[k]["n"] += r["ksr_by_size"][k]["n"]
                        for b in (0, 2, 5, 10):
                            global_by_size[k][b] += r["ksr_by_size"][k][b]

            exp1_summary[fam] = {
                "n_inst": len(rows),
                "mean_learnt_snap": m_l,
                "mean_learnt_full": statistics.mean(r["n_learnt_full"] for r in rows),
                "avg_len_snap": m_w,
                "k23_snap": m_k23,
                "k23_full": m_k23_full,
                "sf_k2_r4_snap": m_k2,
                "sf_k2_r10_snap": m_r10,
                "sf_k3_snap": m_k3,
                "sf_k4_snap": m_k4,
                "sf_k2_r4_full": m_k2_full,
                "sf_k3_full": m_k3_full,
                "sf_k4_full": m_k4_full,
                "ovlp_pct": ovlp_pct,
                "mean_max_kappa": m_kmax,
                "mean_avg_petal_w": statistics.mean(r["sf_snap"]["avg_petal_w"] for r in rows),
                "mean_kraft_w": statistics.mean(r["sf_snap"]["avg_kraft_w"] for r in rows),
                "n_tested": nt,
                "ksr_comb_pct": comb_pct,
                "ksr_orig_pct": orig_pct,
                "ksr_rand_pct": rand_pct,
            }
            print(
                f"{fam:<18} | {m_l:>5.0f} {m_w:>5.2f} | {m_k23:>5.2f} | "
                f"{m_k2:>6.1f} {m_r10:>5.1f} {m_k3:>5.1f} {m_k4:>5.1f} {ovlp_pct:>4.0f}% {m_kmax:>5.2f} | "
                f"{comb_pct[0]:>4.1f}/{comb_pct[2]:>4.1f}/{comb_pct[5]:>4.1f}/{comb_pct[10]:>4.1f} | "
                f"{rand_pct[0]:>4.1f}/{rand_pct[2]:>4.1f}/{rand_pct[5]:>4.1f}/{rand_pct[10]:>4.1f}",
                flush=True,
            )

        print("\n  [Stratified Kernel Soundness Rate across UNSAT families (Phi_orig U L_snap)]:", flush=True)
        for lbl, d in [
            ("kappa in [2,3)", global_by_kappa["k2_3"]),
            ("kappa in [3,4)", global_by_kappa["k3_4"]),
            ("kappa >= 4.0", global_by_kappa["k4p"]),
            ("|K| = 1", global_by_size[1]),
            ("|K| = 2", global_by_size[2]),
            ("|K| = 3", global_by_size[3]),
        ]:
            nn = d["n"]
            if nn > 0:
                print(
                    f"    {lbl:<16} (N={nn:>4}): UP={100*d[0]/nn:5.1f}%, B<=2={100*d[2]/nn:5.1f}%, "
                    f"B<=5={100*d[5]/nn:5.1f}%, B<=10={100*d[10]/nn:5.1f}%",
                    flush=True,
                )
        print(f"  Experiment 1 finished in {time.perf_counter() - t1:.1f}s.", flush=True)

        # --------------------------------------------------------------------
        # EXPERIMENT 2: MANDATORY 100% SOUNDNESS CHECK ON 15 UNSEEN DIAMOND-SAT
        # --------------------------------------------------------------------
        modes = ["pure", "alwz_probe_up", "alwz_probe", "alwz_branch", "m08", "alwz_branch_m08", "alwz_m08"]
        mode_labels = {
            "pure": "Pure CDCL",
            "alwz_probe_up": "ALWZ-Probe(UP)",
            "alwz_probe": "ALWZ-Probe(B=4)",
            "alwz_branch": "ALWZ-Branch",
            "m08": "M08",
            "alwz_branch_m08": "ALWZ-Branch+M08",
            "alwz_m08": "ALWZ+M08",
        }
        print("\n" + "=" * 95, flush=True)
        print("[Experiment 2] Mandatory 100% Soundness Check on 15 Unseen Diamond-3SAT SAT Instances", flush=True)
        print("=" * 95, flush=True)
        t2 = time.perf_counter()

        sat_jobs = [
            (f"Diamond-SAT({n})", n, sd, cls, mode, "SAT", 100000, 20.0)
            for (n, sd, cls) in diamond_sat_15
            for mode in modes
        ]
        sat_raw = pool.map(_worker_solve, sat_jobs)
        sat_summary: Dict[str, Any] = {}
        for mode in modes:
            rows = [r for r in sat_raw if r["mode"] == mode]
            n_sat_ok = sum(1 for r in rows if r["status"] == "SAT")
            n_false_unsat = sum(1 for r in rows if r["status"] == "UNSAT")
            mean_tc = statistics.mean(r["total_conflicts"] for r in rows)
            mean_ms = statistics.mean(r["elapsed_ms"] for r in rows)
            tot_kd = sum(r["kernels_derived"] for r in rows)
            sat_summary[mode] = {
                "sat_verified": n_sat_ok,
                "false_unsat": n_false_unsat,
                "total": len(rows),
                "mean_total_conflicts": mean_tc,
                "mean_ms": mean_ms,
                "kernels_derived": tot_kd,
            }
            print(
                f"  {mode_labels[mode]:<18} | SAT verified: {n_sat_ok:2d}/15 | False UNSAT: {n_false_unsat}/15 (0.0%) | "
                f"mean_tot_c={mean_tc:6.1f} | mean_ms={mean_ms:6.2f} | derived_K={tot_kd}",
                flush=True,
            )
        print(f"  Soundness check finished in {time.perf_counter() - t2:.1f}s.", flush=True)

        # --------------------------------------------------------------------
        # EXPERIMENT 3: BLIND ASYMPTOTIC TEST ON DIAMOND-3SAT UNSAT & PHP_6, 7
        # --------------------------------------------------------------------
        print("\n" + "=" * 95, flush=True)
        print("[Experiment 3] Blind Asymptotic Test: Diamond-3SAT UNSAT (n=36,48,60,72) & PHP_6, PHP_7", flush=True)
        print("=" * 95, flush=True)
        t3 = time.perf_counter()

        exp3_jobs = []
        for n in diamond_ns:
            for sd, cls in diamond_unsat[n]:
                for mode in modes:
                    exp3_jobs.append((f"Diamond({n})", n, sd, cls, mode, "UNSAT", 150000, 30.0))
        for mode in modes:
            exp3_jobs.append(("PHP_6", php6[0], 6, php6[1], mode, "UNSAT", 150000, 30.0))
            exp3_jobs.append(("PHP_7", php7[0], 7, php7[1], mode, "UNSAT", 150000, 45.0))

        exp3_raw = pool.map(_worker_solve, exp3_jobs)

        print(
            f"\n{'Solver':<18} | {'n=36 (tot/srch)':>15} | {'n=48 (tot/srch)':>15} | "
            f"{'n=60 (tot/srch)':>15} | {'n=72 (tot/srch)':>15} | {'beta_tot +/- SE':>18} | {'n=72 ms':>8} | {'K_der(sub)':>10}",
            flush=True,
        )
        print("-" * 132, flush=True)

        exp3_diamond: Dict[str, Any] = {}
        for mode in modes:
            per_n: Dict[int, Dict[str, Any]] = {}
            means_tot: List[float] = []
            means_srch: List[float] = []
            for n in diamond_ns:
                rows = [r for r in exp3_raw if r["mode"] == mode and r["tag"] == f"Diamond({n})"]
                assert all(r["status"] == "UNSAT" for r in rows), f"Timeout on Diamond({n}) for {mode}"
                mt = statistics.mean(r["total_conflicts"] for r in rows)
                ms_c = statistics.mean(r["conflicts"] for r in rows)
                mp_c = statistics.mean(r["probe_conflicts"] for r in rows)
                mms = statistics.mean(r["elapsed_ms"] for r in rows)
                mkd = statistics.mean(r["kernels_derived"] for r in rows)
                msub = statistics.mean(r["clauses_subsumed"] for r in rows)
                mk_up = statistics.mean(r["kernels_up"] for r in rows)
                mk_cd = statistics.mean(r["kernels_cdcl"] for r in rows)
                means_tot.append(mt)
                means_srch.append(ms_c)
                per_n[n] = {
                    "mean_total_c": mt,
                    "mean_search_c": ms_c,
                    "mean_probe_c": mp_c,
                    "mean_ms": mms,
                    "mean_kernels_derived": mkd,
                    "mean_kernels_up": mk_up,
                    "mean_kernels_cdcl": mk_cd,
                    "mean_subsumed": msub,
                    "per_inst_tot": [r["total_conflicts"] for r in rows],
                }
            fit_tot = db.fit_beta_scaling(diamond_ns, means_tot)
            fit_srch = db.fit_beta_scaling(diamond_ns, means_srch)
            exp3_diamond[mode] = {"per_n": {str(k): v for k, v in per_n.items()}, "fit_tot": fit_tot, "fit_srch": fit_srch}

            p36, p48, p60, p72 = per_n[36], per_n[48], per_n[60], per_n[72]
            print(
                f"{mode_labels[mode]:<18} | "
                f"{p36['mean_total_c']:>6.1f}/{p36['mean_search_c']:<6.1f}  | "
                f"{p48['mean_total_c']:>6.1f}/{p48['mean_search_c']:<6.1f}  | "
                f"{p60['mean_total_c']:>6.1f}/{p60['mean_search_c']:<6.1f}  | "
                f"{p72['mean_total_c']:>6.1f}/{p72['mean_search_c']:<6.1f}  | "
                f"{fit_tot['beta']:.4f} +/- {fit_tot['se_beta']:.4f} | "
                f"{p72['mean_ms']:>7.1f} | "
                f"{p72['mean_kernels_derived']:>4.1f}({p72['mean_subsumed']:>4.1f})",
                flush=True,
            )

        # PHP_6 and PHP_7 table
        print(
            f"\n{'Solver':<18} | {'PHP_6 tot/srch (ms)':>22} {'K_der(sub)':>11} | "
            f"{'PHP_7 tot/srch (ms)':>24} {'K_der(sub)':>11}",
            flush=True,
        )
        print("-" * 96, flush=True)
        exp3_php: Dict[str, Any] = {}
        for mode in modes:
            r6 = [r for r in exp3_raw if r["mode"] == mode and r["tag"] == "PHP_6"][0]
            r7 = [r for r in exp3_raw if r["mode"] == mode and r["tag"] == "PHP_7"][0]
            assert r6["status"] == "UNSAT", f"PHP_6 did not finish for {mode}: {r6['status']}"
            assert r7["status"] == "UNSAT", f"PHP_7 did not finish for {mode}: {r7['status']}"
            exp3_php[mode] = {"PHP_6": r6, "PHP_7": r7}
            print(
                f"{mode_labels[mode]:<18} | "
                f"{r6['total_conflicts']:>5d}/{r6['conflicts']:<5d} ({r6['elapsed_ms']:>6.1f}ms) "
                f"{r6['kernels_derived']:>4d}({r6['clauses_subsumed']:>4d}) | "
                f"{r7['total_conflicts']:>6d}/{r7['conflicts']:<6d} ({r7['elapsed_ms']:>7.1f}ms) "
                f"{r7['kernels_derived']:>4d}({r7['clauses_subsumed']:>4d})",
                flush=True,
            )
        print(f"  Experiment 3 finished in {time.perf_counter() - t3:.1f}s.", flush=True)

    # Save full JSON results
    payload = {
        "elapsed_sec": time.perf_counter() - t_start,
        "exp1_summary": exp1_summary,
        "exp1_global_by_kappa": {k: {str(bk): bv for bk, bv in v.items()} for k, v in global_by_kappa.items()},
        "exp1_global_by_size": {str(k): {str(bk): bv for bk, bv in v.items()} for k, v in global_by_size.items()},
        "exp1_raw": exp1_raw,
        "exp2_soundness_sat15": sat_summary,
        "exp3_diamond": exp3_diamond,
        "exp3_php": exp3_php,
    }
    res_path = os.path.join(OUT_DIR, "results.json")
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nAll results saved to {res_path}. Total elapsed: {time.perf_counter() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
