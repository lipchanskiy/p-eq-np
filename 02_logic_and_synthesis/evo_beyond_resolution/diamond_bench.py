#!/usr/bin/env python3
"""
Track 18: Diamond-3SAT Benchmark, Exact |Aut(Phi)|=1 Verifier, and 2WL-CDCL Baseline.
Pure Python 3 standard library only.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

Clause = Tuple[int, ...]


def canonicalize_clauses(clauses: Sequence[Sequence[int]]) -> List[Clause]:
    out: Set[Clause] = set()
    for c in clauses:
        s = set(c)
        if any(-l in s for l in s):
            continue
        out.add(tuple(sorted(s, key=lambda x: (abs(x), x))))
    return sorted(out)


def verify_model(clauses: Sequence[Clause], model: Dict[int, bool]) -> bool:
    for c in clauses:
        ok = False
        for lit in c:
            v = abs(lit)
            val = model.get(v, False)
            if (lit > 0 and val) or (lit < 0 and not val):
                ok = True
                break
        if not ok:
            return False
    return True


def verify_diamond_properties(n: int, clauses: Sequence[Clause], expected_d: Optional[int] = 6) -> Tuple[bool, str]:
    pos = [0] * (n + 1)
    neg = [0] * (n + 1)
    seen = set()
    for c in clauses:
        if len(c) != 3:
            return False, f"non-3-clause: {c}"
        vs = {abs(l) for l in c}
        if len(vs) != 3:
            return False, f"duplicate var in clause: {c}"
        kc = tuple(sorted(c, key=lambda x: (abs(x), x)))
        if kc in seen:
            return False, f"duplicate clause: {kc}"
        seen.add(kc)
        for l in c:
            v = abs(l)
            if v < 1 or v > n:
                return False, f"var out of range: {l}"
            if l > 0:
                pos[v] += 1
            else:
                neg[v] += 1
    for v in range(1, n + 1):
        if pos[v] != neg[v]:
            return False, f"polarity imbalance at v={v}: +{pos[v]} vs -{neg[v]}"
        if expected_d is not None and pos[v] != expected_d:
            return False, f"degree mismatch at v={v}: d={pos[v]} != {expected_d}"
    # Check connectedness of variable-clause hypergraph
    adj: Dict[int, List[int]] = defaultdict(list)
    for c in clauses:
        v0, v1, v2 = abs(c[0]), abs(c[1]), abs(c[2])
        adj[v0].extend((v1, v2))
        adj[v1].extend((v0, v2))
        adj[v2].extend((v0, v1))
    visited = {1}
    stack = [1]
    while stack:
        u = stack.pop()
        for w in adj[u]:
            if w not in visited:
                visited.add(w)
                stack.append(w)
    if len(visited) != n:
        return False, f"disconnected: {len(visited)}/{n}"
    return True, "ok"


def has_trivial_automorphism(n: int, clauses: Sequence[Clause]) -> bool:
    """
    EXACT verification that |Aut(Phi)| = 1 (no non-trivial variable permutation +
    polarity flip preserving the clause set), using joint individualization-refinement.
    """
    def lid(l: int) -> int:
        return 2 * (abs(l) - 1) + (0 if l > 0 else 1)

    cl_lits = [tuple(sorted(lid(l) for l in c)) for c in clauses]
    cl_set = set(cl_lits)
    inc: List[List[int]] = [[] for _ in range(2 * n)]
    for ci, c in enumerate(cl_lits):
        for l in c:
            inc[l].append(ci)

    def joint_refine(la: List[int], ca: List[int], lb: List[int], cb: List[int]):
        while True:
            sigs_a = [(ca[ci], tuple(sorted(la[l] for l in c))) for ci, c in enumerate(cl_lits)]
            sigs_b = [(cb[ci], tuple(sorted(lb[l] for l in c))) for ci, c in enumerate(cl_lits)]
            if sorted(sigs_a) != sorted(sigs_b):
                return None
            uniq_c = sorted(set(sigs_a))
            cmap = {s: i for i, s in enumerate(uniq_c)}
            nca = [cmap[s] for s in sigs_a]
            ncb = [cmap[s] for s in sigs_b]

            lsigs_a = [(la[l], la[l ^ 1], tuple(sorted(nca[ci] for ci in inc[l]))) for l in range(2 * n)]
            lsigs_b = [(lb[l], lb[l ^ 1], tuple(sorted(ncb[ci] for ci in inc[l]))) for l in range(2 * n)]
            if sorted(lsigs_a) != sorted(lsigs_b):
                return None
            uniq_l = sorted(set(lsigs_a))
            lmap = {s: i for i, s in enumerate(uniq_l)}
            nla = [lmap[s] for s in lsigs_a]
            nlb = [lmap[s] for s in lsigs_b]
            if len(uniq_l) == len(set(la)) and len(uniq_c) == len(set(ca)):
                return nla, nca, nlb, ncb
            la, ca, lb, cb = nla, nca, nlb, ncb

    def find_nontrivial(la: List[int], ca: List[int], lb: List[int], cb: List[int]) -> bool:
        res = joint_refine(la, ca, lb, cb)
        if res is None:
            return False
        la, ca, lb, cb = res
        cells_a: Dict[int, List[int]] = defaultdict(list)
        cells_b: Dict[int, List[int]] = defaultdict(list)
        for l in range(2 * n):
            cells_a[la[l]].append(l)
            cells_b[lb[l]].append(l)
        if len(cells_a) == 2 * n:
            perm = [0] * (2 * n)
            is_id = True
            for col, lst in cells_a.items():
                u = lst[0]
                v = cells_b[col][0]
                perm[u] = v
                if u != v:
                    is_id = False
            if is_id:
                return False
            for l in range(2 * n):
                if perm[l ^ 1] != (perm[l] ^ 1):
                    return False
            for c in cl_lits:
                nc = tuple(sorted(perm[l] for l in c))
                if nc not in cl_set:
                    return False
            return True
        target_col = min((col for col, lst in cells_a.items() if len(lst) > 1), key=lambda c: len(cells_a[c]))
        u = cells_a[target_col][0]
        next_col = max(la) + 1
        for v in cells_b[target_col]:
            la2, lb2 = list(la), list(lb)
            la2[u] = next_col
            lb2[v] = next_col
            if find_nontrivial(la2, ca, lb2, cb):
                return True
        return False

    init_l = [0] * (2 * n)
    init_c = [0] * len(cl_lits)
    return not find_nontrivial(init_l, init_c, init_l, init_c)


def generate_diamond_3sat(
    n: int,
    seed: int,
    d: int = 6,
    require_trivial_aut: bool = True,
) -> Optional[Tuple[int, List[Clause]]]:
    """
    Generate strictly regular polar-balanced random 3-SAT (`Diamond-3SAT`):
    - Every variable v in 1..n occurs exactly d times positively and d times negatively (d+ = d- = d = 6 -> m = 4n).
    - No duplicate variables in a clause, no duplicate clauses, connected.
    - Exact |Aut(Phi)| = 1 verified.
    Uses swap-repair + Markov chain edge swaps preserving exact (d+, d-).
    """
    rng = random.Random(seed)
    stubs: List[int] = []
    for v in range(1, n + 1):
        stubs.extend([v] * d)
        stubs.extend([-v] * d)
    m = len(stubs) // 3
    if len(stubs) % 3 != 0:
        raise ValueError(f"2*d*n must be divisible by 3, got d={d}, n={n}")

    def valid_cl(c: List[int]) -> bool:
        return abs(c[0]) != abs(c[1]) and abs(c[0]) != abs(c[2]) and abs(c[1]) != abs(c[2])

    def canon(c: List[int]) -> Clause:
        return tuple(sorted(c, key=lambda x: (abs(x), x)))

    for restart in range(20):
        rng.shuffle(stubs)
        cls = [list(stubs[3 * i : 3 * i + 3]) for i in range(m)]
        for _ in range(60 * m):
            seen: Dict[Clause, int] = {}
            bad: List[int] = []
            for idx, c in enumerate(cls):
                if not valid_cl(c):
                    bad.append(idx)
                else:
                    k = canon(c)
                    if k in seen:
                        bad.append(idx)
                    else:
                        seen[k] = idx
            if not bad:
                break
            i = rng.choice(bad)
            j = rng.randrange(m)
            if i == j:
                continue
            pi, pj = rng.randrange(3), rng.randrange(3)
            cls[i][pi], cls[j][pj] = cls[j][pj], cls[i][pi]

        seen_set: Set[Clause] = set()
        ok = True
        for c in cls:
            if not valid_cl(c):
                ok = False
                break
            k = canon(c)
            if k in seen_set:
                ok = False
                break
            seen_set.add(k)
        if not ok:
            continue

        # Edge-swap Markov chain for uniform mixing
        for _ in range(15 * m):
            i = rng.randrange(m)
            j = rng.randrange(m)
            if i == j:
                continue
            pi, pj = rng.randrange(3), rng.randrange(3)
            ci, cj = cls[i], cls[j]
            ki_old, kj_old = canon(ci), canon(cj)
            ci[pi], cj[pj] = cj[pj], ci[pi]
            if valid_cl(ci) and valid_cl(cj):
                ki_new, kj_new = canon(ci), canon(cj)
                if (
                    ki_new != kj_new
                    and (ki_new == ki_old or ki_new not in seen_set)
                    and (kj_new == kj_old or kj_new not in seen_set)
                ):
                    seen_set.remove(ki_old)
                    seen_set.remove(kj_old)
                    seen_set.add(ki_new)
                    seen_set.add(kj_new)
                    continue
            ci[pi], cj[pj] = cj[pj], ci[pi]

        out = sorted(seen_set)
        ok_prop, _ = verify_diamond_properties(n, out, expected_d=d)
        if not ok_prop:
            continue
        if require_trivial_aut and not has_trivial_automorphism(n, out):
            continue
        return n, out
    return None


def generate_php(holes: int, pigeons: Optional[int] = None) -> Tuple[int, List[Clause]]:
    if pigeons is None:
        pigeons = holes + 1
    def vid(p: int, h: int) -> int:
        return p * holes + h + 1
    clauses: List[Clause] = []
    for p in range(pigeons):
        clauses.append(tuple(vid(p, h) for h in range(holes)))
    for h in range(holes):
        for p1 in range(pigeons):
            for p2 in range(p1 + 1, pigeons):
                clauses.append((-vid(p1, h), -vid(p2, h)))
    return pigeons * holes, canonicalize_clauses(clauses)


def generate_random_3regular_graph(num_vertices: int, seed: int) -> List[Tuple[int, int]]:
    assert num_vertices >= 4 and num_vertices % 2 == 0
    rng = random.Random(seed)
    for _ in range(10000):
        stubs = []
        for v in range(num_vertices):
            stubs.extend([v, v, v])
        rng.shuffle(stubs)
        edges: Set[Tuple[int, int]] = set()
        ok = True
        for i in range(0, len(stubs), 2):
            u, v = stubs[i], stubs[i + 1]
            if u == v:
                ok = False
                break
            e = (u, v) if u < v else (v, u)
            if e in edges:
                ok = False
                break
            edges.add(e)
        if not ok:
            continue
        adj = defaultdict(list)
        for u, v in edges:
            adj[u].append(v)
            adj[v].append(u)
        seen = {0}
        stack = [0]
        while stack:
            cur = stack.pop()
            for nxt in adj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        if len(seen) == num_vertices:
            return sorted(edges)
    raise RuntimeError(f"Failed to generate 3-regular graph on {num_vertices}")


def generate_tseitin(num_vertices: int, seed: int = 42, unsat: bool = True) -> Tuple[int, List[Clause]]:
    edges = generate_random_3regular_graph(num_vertices, seed)
    inc: Dict[int, List[int]] = defaultdict(list)
    for idx, (u, v) in enumerate(edges, start=1):
        inc[u].append(idx)
        inc[v].append(idx)
    rng = random.Random(seed + 1000)
    charges = [rng.randint(0, 1) for _ in range(num_vertices)]
    if unsat and sum(charges) % 2 == 0:
        charges[0] ^= 1
    elif not unsat and sum(charges) % 2 == 1:
        charges[0] ^= 1
    clauses: List[Clause] = []
    for v in range(num_vertices):
        evars = inc[v]
        rhs = charges[v]
        for bits in itertools.product((0, 1), repeat=len(evars)):
            if sum(bits) % 2 != rhs:
                cl = tuple(-evars[i] if bits[i] == 1 else evars[i] for i in range(len(evars)))
                clauses.append(cl)
    return len(edges), canonicalize_clauses(clauses)


@dataclass
class SolveResult:
    status: str  # "SAT", "UNSAT", "TIMEOUT"
    conflicts: int = 0
    decisions: int = 0
    propagations: int = 0
    elapsed_ms: float = 0.0
    model: Optional[Dict[int, bool]] = None
    learned_count: int = 0


def _luby(i: int) -> int:
    k = 1
    while (1 << k) - 1 < i:
        k += 1
    if i == (1 << k) - 1:
        return 1 << (k - 1)
    return _luby(i - (1 << (k - 1)) + 1)


def solve_cdcl_2wl(
    n_vars: int,
    clauses: Sequence[Clause],
    max_conflicts: int = 100000,
    timeout_sec: float = 15.0,
    restart_base: int = 100,
) -> SolveResult:
    """
    Clean, fast, 100% sound 2-Watched-Literal CDCL (Resolution baseline):
    - 1-UIP conflict analysis with clause learning
    - VSIDS variable activity with exponential decay
    - Phase saving + Luby restarts
    - Verified SAT model before returning SAT
    """
    t0 = time.perf_counter()
    # Assignment: 0 = unassigned, 1 = True, -1 = False
    val = [0] * (n_vars + 1)
    level = [0] * (n_vars + 1)
    reason: List[Optional[int]] = [None] * (n_vars + 1)
    phase = [-1] * (n_vars + 1)
    activity = [0.0] * (n_vars + 1)
    var_inc = 1.0
    var_decay = 0.95

    db: List[List[int]] = []
    watches: Dict[int, List[int]] = defaultdict(list)

    trail: List[int] = []
    trail_lim: List[int] = []
    qhead = 0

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

    # Load clauses
    for c in clauses:
        cl = list(c)
        if len(cl) == 0:
            return SolveResult("UNSAT", 0, 0, 0, (time.perf_counter() - t0) * 1000.0)
        if len(cl) == 1:
            if not assign(cl[0], 0, None):
                return SolveResult("UNSAT", 0, 0, 0, (time.perf_counter() - t0) * 1000.0)
            continue
        cid = len(db)
        db.append(cl)
        watches[cl[0]].append(cid)
        watches[cl[1]].append(cid)
        for lit in cl:
            activity[abs(lit)] += 0.1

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
                cl = db[cid]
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

    def analyze(confl_cid: int) -> Tuple[List[int], int]:
        dl = len(trail_lim)
        seen = [False] * (n_vars + 1)
        learnt: List[int] = [0]
        counter = 0
        p = 0
        idx = len(trail) - 1
        cid: Optional[int] = confl_cid
        while True:
            assert cid is not None
            cl = db[cid]
            start = 1 if p != 0 else 0
            for j in range(start, len(cl)):
                q = cl[j]
                v = abs(q)
                if not seen[v] and level[v] > 0:
                    seen[v] = True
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
        # Find second highest decision level for watch[1]
        best_i = 1
        best_lv = level[abs(learnt[1])]
        for i in range(2, len(learnt)):
            lv = level[abs(learnt[i])]
            if lv > best_lv:
                best_lv = lv
                best_i = i
        learnt[1], learnt[best_i] = learnt[best_i], learnt[1]
        return learnt, best_lv

    if propagate() is not None:
        return SolveResult("UNSAT", 0, 0, propagations, (time.perf_counter() - t0) * 1000.0)

    restart_idx = 1
    next_restart = restart_base * _luby(restart_idx)
    conflicts_since_restart = 0

    while True:
        if conflicts >= max_conflicts or (conflicts & 63 == 0 and time.perf_counter() - t0 > timeout_sec):
            return SolveResult("TIMEOUT", conflicts, decisions, propagations, (time.perf_counter() - t0) * 1000.0, None, learned_count)

        # Pick unassigned variable with highest VSIDS activity
        best_v = 0
        best_act = -1.0
        for v in range(1, n_vars + 1):
            if val[v] == 0 and activity[v] > best_act:
                best_act = activity[v]
                best_v = v
        if best_v == 0:
            model = {v: (val[v] == 1) for v in range(1, n_vars + 1)}
            assert verify_model(clauses, model), "CDCL returned invalid SAT model!"
            return SolveResult("SAT", conflicts, decisions, propagations, (time.perf_counter() - t0) * 1000.0, model, learned_count)

        decisions += 1
        trail_lim.append(len(trail))
        lit = best_v if phase[best_v] > 0 else -best_v
        assign(lit, len(trail_lim), None)

        while True:
            confl = propagate()
            if confl is None:
                break
            conflicts += 1
            conflicts_since_restart += 1
            if len(trail_lim) == 0:
                return SolveResult("UNSAT", conflicts, decisions, propagations, (time.perf_counter() - t0) * 1000.0, None, learned_count)
            learnt, bt_dl = analyze(confl)
            backtrack(bt_dl)
            if len(learnt) == 1:
                assign(learnt[0], 0, None)
            else:
                cid = len(db)
                db.append(learnt)
                watches[learnt[0]].append(cid)
                watches[learnt[1]].append(cid)
                learned_count += 1
                assign(learnt[0], bt_dl, cid)
            var_inc /= var_decay

        if conflicts_since_restart >= next_restart:
            backtrack(0)
            restart_idx += 1
            next_restart = restart_base * _luby(restart_idx)
            conflicts_since_restart = 0


def fit_beta_scaling(ns: Sequence[int], ys: Sequence[float]) -> Dict[str, float]:
    """Fit log2(y) = a + beta * n via OLS, returning beta, se_beta, r2, C=2^a."""
    xs = [float(x) for x in ns]
    ly = [math.log2(max(y, 1e-9)) for y in ys]
    k = len(xs)
    mx = sum(xs) / k
    my = sum(ly) / k
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ly))
    syy = sum((y - my) ** 2 for y in ly)
    beta = sxy / sxx if sxx > 0 else 0.0
    a = my - beta * mx
    sse = sum((y - (a + beta * x)) ** 2 for x, y in zip(xs, ly))
    se_beta = math.sqrt((sse / max(1, k - 2)) / sxx) if k > 2 and sxx > 0 else 0.0
    r2 = 1.0 - (sse / syy) if syy > 0 else 1.0
    return {"beta": beta, "se_beta": se_beta, "r2": r2, "intercept": a, "prefactor": 2.0 ** a}


def collect_diamond_instances(
    n: int,
    n_sat: int,
    n_unsat: int,
    seed_start: int,
    d: int = 6,
    require_trivial_aut: bool = True,
) -> Tuple[List[Tuple[int, List[Clause]]], List[Tuple[int, List[Clause]]]]:
    sats: List[Tuple[int, List[Clause]]] = []
    unsats: List[Tuple[int, List[Clause]]] = []
    sd = seed_start
    while len(sats) < n_sat or len(unsats) < n_unsat:
        res = generate_diamond_3sat(n, sd, d=d, require_trivial_aut=require_trivial_aut)
        sd += 1
        if res is None:
            continue
        nv, cls = res
        r = solve_cdcl_2wl(nv, cls, max_conflicts=200000, timeout_sec=10.0)
        if r.status == "SAT" and len(sats) < n_sat:
            sats.append((sd - 1, cls))
        elif r.status == "UNSAT" and len(unsats) < n_unsat:
            unsats.append((sd - 1, cls))
    return sats, unsats


if __name__ == "__main__":
    print("=" * 80)
    print("Diamond-3SAT (d+ = d- = 6, m = 4n, |Aut|=1) Baseline 2WL-CDCL Calibration")
    print("=" * 80)
    ns_all = [12, 16, 20, 24, 28, 30, 36, 44, 52]
    means_c, means_d, means_ms = [], [], []
    for n in ns_all:
        sats, unsats = collect_diamond_instances(n, n_sat=1, n_unsat=8, seed_start=50000 + n * 500)
        cs, ds, mss = [], [], []
        for sd, cls in unsats:
            r = solve_cdcl_2wl(n, cls)
            assert r.status == "UNSAT"
            cs.append(r.conflicts)
            ds.append(r.decisions)
            mss.append(r.elapsed_ms)
        for sd, cls in sats:
            r = solve_cdcl_2wl(n, cls)
            assert r.status == "SAT" and r.model is not None and verify_model(cls, r.model)
        mc, md, mm = statistics.mean(cs), statistics.mean(ds), statistics.mean(mss)
        means_c.append(mc)
        means_d.append(md)
        means_ms.append(mm)
        print(f"  n={n:2d} (m={4*n:3d}): UNSAT mean_conf={mc:7.2f}, mean_dec={md:7.2f}, mean_ms={mm:6.2f} | SAT verified: {len(sats)}")

    fit_all = fit_beta_scaling(ns_all, means_c)
    fit_20_52 = fit_beta_scaling(ns_all[2:], means_c[2:])
    print(f"\nBaseline 2WL-CDCL scaling (conflicts):")
    print(f"  n=12..52: beta_Res = {fit_all['beta']:.5f} ± {fit_all['se_beta']:.5f} (R2={fit_all['r2']:.4f})")
    print(f"  n=20..52: beta_Res = {fit_20_52['beta']:.5f} ± {fit_20_52['se_beta']:.5f} (R2={fit_20_52['r2']:.4f})")
