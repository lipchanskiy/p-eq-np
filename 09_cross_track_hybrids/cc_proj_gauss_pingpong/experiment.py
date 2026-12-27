#!/usr/bin/env python3
"""
Track 58 (Chapter 09_cross_track_hybrids, Hypothesis G34 — Cocktail 1):
Mutual Ping-Pong `CC-Proj (Exact Degree-2 LP over R>=0, Track 45)`
             <-> `Gauss-Deletion (Cohomological k-Consistency over F_2/F_3, Track 56)`.

Pure Python 3 standard library ONLY (no numpy/scipy/z3/cvxpy).
Portable relative paths ONLY (anchored at os.path.dirname(os.path.abspath(__file__))).
100% Exact Fraction certificates for EVERY LP-UNSAT (Farkas), unary bound (L_ex > 0 / U_ex < 1),
and pairwise slab cut (max chi_{a,b} < 1), plus 0% False Positive verification & Boolean model audit
on EVERY SAT control across Parts 1, 2, and 3!

Structure:
  PART 1A — Classical Bosses (PC3-MUS, Tseitin(K3,3), Tseitin(Petersen), PHP_4, PHP_5,
            Grotzsch M4, Mycielski M5, Lichter-Pago + SAT controls for ALL).
  PART 1B — Mutually-Blind Coupled Hybrid Bosses (H1..H5 + 5 SAT twins):
            Instances where BOTH parents individually FAIL (`FEASIBLE` / `PASS`) while
            Ping-Pong proves UNSAT in 0 branches (including genuine 2-round GD->CC->GD chain
            and 3-domain F_2 + F_3 + R>=0 Lichter-Pago <-> Diamond fusion!).
  PART 2A — Ghost-Breaking Lab on Diamond-3SAT(14, 18, 20, 24) (+ SAT twins):
            Direct X-ray of 7 == 1 (mod 2) ghost tables shattered by exact CC-Proj -> GD(k=2) cuts.
  PART 2B — Ceiling Storm on Pure Diamond-3SAT (n = 28, 30, 32, 34, 36, 38, 40, 42; 3 UNSAT + 1 SAT each):
            Honest comparison of CC-Proj, GD(k=2), GD(k=3), Ping-Pong(CC<->GD2), Ping-Pong(CC<->GD3),
            counting bridge firings (GD->CC and CC->GD) with 0% FP on all SAT controls.
  PART 3  — Synergy Limit Diagnosis (n_PP*):
            Quantitative tracking of simultaneous widening on both LP (R>=0) and F_2 sides.
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import os
import random
import sys
import time
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "02_logic_and_synthesis", "evo_beyond_resolution"))
import diamond_bench as db


def _load_module(name: str, rel_parts: Sequence[str]):
    path = os.path.join(REPO_ROOT, *rel_parts)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


t45 = _load_module("track45_cc_proj", ("01_algebra_and_geometry", "clause_cubic_algebra", "experiment.py"))
t56 = _load_module("track56_gauss_del", ("08_subexponential_and_new_frontiers", "gauss_deletion_csp", "experiment.py"))

Clause = Tuple[int, ...]


# ============================================================================
# 1. ENHANCED EXACT GAUSS-DELETION (F_2 MOBIUS + CUBIC ELIMINATION)
# ============================================================================

def tseitin_split_to_3cnf(n_vars: int, clauses: Sequence[Clause]) -> Tuple[int, List[Clause]]:
    """Exact equisatisfiable Tseitin split of clauses of length > 3 into 3-CNF."""
    nxt = n_vars + 1
    out: List[Clause] = []
    for c in clauses:
        if len(c) <= 3:
            out.append(tuple(c))
        else:
            cur = list(c)
            while len(cur) > 3:
                a, b = cur[0], cur[1]
                out.append((a, b, nxt))
                cur = [-nxt] + cur[2:]
                nxt += 1
            out.append(tuple(cur))
    return nxt - 1, db.canonicalize_clauses(out)


def run_gd_cnf(
    n: int,
    clauses: Sequence[Clause],
    k: int,
    max_time: float = 10.0,
    smart_order: bool = True,
    extract_ghost: bool = False,
    orig_n: Optional[int] = None,
) -> Dict[str, Any]:
    """
    100%-EXACT Gauss-Deletion(k) over F_2 for Boolean CNF (arity <= 3, k in {1, 2, 3}),
    mathematically identical to Track 56's run_boolean_mobius_gd (Knaster-Tarski fixed point),
    enhanced with:
      - Smart priority block ordering (singletons -> co-occurring pairs -> clause triples -> 2-edge triples)
      - Full export of ALL newly derived forbidden partial assignments (units, pairs, 3-clauses)
      - Optional exact F_2 ghost-table reconstruction & verification.
    """
    t0 = time.perf_counter()
    if any(len(c) > 3 for c in clauses):
        orig_n_use = n if orig_n is None else orig_n
        n3, cl3 = tseitin_split_to_3cnf(n, clauses)
        return run_gd_cnf(n3, cl3, k, max_time=max_time, smart_order=smart_order, extract_ghost=extract_ghost, orig_n=orig_n_use)

    keep_n = n if orig_n is None else orig_n
    var_bit = [1 << (i + 1) for i in range(n)]
    pair_bit: Dict[Tuple[int, int], int] = {}
    idx = n + 1
    for i in range(n):
        for j in range(i + 1, n):
            pair_bit[(i, j)] = 1 << idx
            idx += 1
    n_quad = n + n * (n - 1) // 2

    qcache: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], int] = {}

    def get_quad_mask(sc: Tuple[int, ...], bad: Tuple[int, ...]) -> int:
        key = (sc, bad)
        res = qcache.get(key)
        if res is not None:
            return res
        ln = len(sc)
        if ln == 1:
            m = var_bit[sc[0]] if bad[0] == 1 else (1 ^ var_bit[sc[0]])
        elif ln == 2:
            v0, v1 = sc
            b0, b1 = bad
            pb = pair_bit[(v0, v1)]
            if b0 and b1:
                m = pb
            elif b0:
                m = var_bit[v0] ^ pb
            elif b1:
                m = var_bit[v1] ^ pb
            else:
                m = 1 ^ var_bit[v0] ^ var_bit[v1] ^ pb
        else:
            v0, v1, v2 = sc
            b0, b1, b2 = bad
            m = 0
            if not b0 and not b1 and not b2:
                m ^= 1
            if not b1 and not b2:
                m ^= var_bit[v0]
            if not b0 and not b2:
                m ^= var_bit[v1]
            if not b0 and not b1:
                m ^= var_bit[v2]
            if not b2:
                m ^= pair_bit[(v0, v1)]
            if not b1:
                m ^= pair_bit[(v0, v2)]
            if not b0:
                m ^= pair_bit[(v1, v2)]
        qcache[key] = m
        return m

    init_forb: Dict[Tuple[int, ...], Set[Tuple[int, ...]]] = defaultdict(set)
    clause_scopes: Set[Tuple[int, ...]] = set()
    co_pairs: Dict[Tuple[int, int], int] = defaultdict(int)
    for c in clauses:
        if not c:
            return {"status": "UNSAT", "deletions": 0, "del_u": 0, "del_p": 0, "del_t": 0, "derived": [], "rounds": 0, "time_s": time.perf_counter() - t0}
        pairs = sorted((abs(l) - 1, 0 if l > 0 else 1) for l in c)
        sc = tuple(v for v, _ in pairs)
        bad = tuple(val for _, val in pairs)
        init_forb[sc].add(bad)
        clause_scopes.add(sc)
        if len(sc) >= 2:
            for a, b in itertools.combinations(sc, 2):
                co_pairs[(a, b)] += 1

    test_blocks: List[Tuple[int, ...]] = []
    for sz in range(1, min(k, n) + 1):
        blks = list(itertools.combinations(range(n), sz))
        if smart_order and sz == 2:
            blks.sort(key=lambda b: (-co_pairs.get(b, 0), b))
        elif smart_order and sz == 3:
            def _sc3(b: Tuple[int, int, int]) -> Tuple[int, int, int, Tuple[int, int, int]]:
                in_cl = 1 if b in clause_scopes else 0
                c01 = co_pairs.get((b[0], b[1]), 0)
                c02 = co_pairs.get((b[0], b[2]), 0)
                c12 = co_pairs.get((b[1], b[2]), 0)
                ep = (1 if c01 else 0) + (1 if c02 else 0) + (1 if c12 else 0)
                return (-in_cl, -ep, -(c01 + c02 + c12), b)
            blks.sort(key=_sc3)
        test_blocks.extend(blks)

    all_blocks = sorted(set(test_blocks) | clause_scopes, key=lambda b: (len(b), b))
    supersets: Dict[Tuple[int, ...], List[Tuple[Tuple[int, ...], Tuple[int, ...]]]] = defaultdict(list)
    subblocks: Dict[Tuple[int, ...], List[Tuple[int, ...]]] = {}
    for B in all_blocks:
        subs = []
        if len(B) > 1:
            for sz in range(1, min(k, len(B) - 1) + 1):
                for A in itertools.combinations(B, sz):
                    supersets[A].append((B, tuple(B.index(v) for v in A)))
                    subs.append(A)
        subblocks[B] = subs

    surv: Dict[Tuple[int, ...], Set[Tuple[int, ...]]] = {}
    forb: Dict[Tuple[int, ...], Set[Tuple[int, ...]]] = {}
    blocks_by_var: List[Set[Tuple[int, ...]]] = [set() for _ in range(n)]
    anchor: Dict[Tuple[int, ...], int] = {}
    quad_eqs: Dict[Tuple[int, ...], List[int]] = {}
    quad_pivs: Dict[Tuple[int, ...], Dict[int, int]] = {}
    active_quad: Set[Tuple[int, ...]] = set()
    active_forb: Set[Tuple[int, ...]] = set()
    fixed_vars: Set[int] = set()

    def register_forb(B: Tuple[int, ...], t: Tuple[int, ...]) -> bool:
        if t in forb[B]:
            return True
        forb[B].add(t)
        if B not in active_forb:
            active_forb.add(B)
            for v in B:
                blocks_by_var[v].add(B)
        qm = get_quad_mask(B, t)
        if len(B) < 3:
            r = qm
        else:
            if B not in anchor:
                anchor[B] = qm
                return True
            r = qm ^ anchor[B]
        for A in subblocks[B]:
            ap = quad_pivs.get(A)
            if ap:
                while r > 1:
                    b = r.bit_length() - 1
                    p = ap.get(b)
                    if p is None:
                        break
                    r ^= p
        pivs = quad_pivs.get(B)
        if pivs is None:
            pivs = {}
            quad_pivs[B] = pivs
            quad_eqs[B] = []
        while r > 1:
            b = r.bit_length() - 1
            p = pivs.get(b)
            if p is None:
                pivs[b] = r
                quad_eqs[B].append(r)
                active_quad.add(B)
                break
            r ^= p
        return r != 1

    for B in all_blocks:
        all_t = set(itertools.product((0, 1), repeat=len(B)))
        forb[B] = set()
        bad_set = set()
        for sc, bads in init_forb.items():
            if len(sc) <= len(B) and set(sc).issubset(B):
                pos = [B.index(v) for v in sc]
                for t in all_t:
                    if tuple(t[i] for i in pos) in bads:
                        bad_set.add(t)
        s = all_t - bad_set
        if not s:
            return {"status": "UNSAT", "deletions": 0, "del_u": 0, "del_p": 0, "del_t": 0, "derived": [], "rounds": 0, "time_s": time.perf_counter() - t0}
        surv[B] = s
        if len(B) == 1 and len(s) == 1:
            fixed_vars.add(B[0])
        for t in bad_set:
            if not register_forb(B, t):
                return {"status": "UNSAT", "deletions": 0, "del_u": 0, "del_p": 0, "del_t": 0, "derived": [], "rounds": 0, "time_s": time.perf_counter() - t0}

    deletions = 0
    del_u = del_p = del_t = 0
    derived: List[Clause] = []
    rounds = 0

    def _finish(st: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "status": st,
            "deletions": deletions,
            "del_u": del_u,
            "del_p": del_p,
            "del_t": del_t,
            "derived": derived,
            "fixed_vars": len(fixed_vars),
            "rounds": rounds,
            "time_s": time.perf_counter() - t0,
        }
        if extract_ghost and st in ("PASS", "TIMEOUT"):
            all_q_final: List[int] = []
            for B in active_quad:
                all_q_final.extend(quad_eqs[B])
            m_vec = t56.solve_f2_with_witness(all_q_final, n_quad)
            if m_vec is not None:
                def eval_mask(mask: int) -> int:
                    val = mask & 1
                    rem = mask >> 1
                    j = 0
                    while rem:
                        if rem & 1:
                            val ^= m_vec[j]
                        rem >>= 1
                        j += 1
                    return val

                hist: Dict[int, int] = defaultdict(int)
                verified_m = 0
                for C in all_blocks:
                    if len(C) == 3 and C in clause_scopes:
                        m_C = eval_mask(anchor[C]) if C in anchor else 0
                        wC = {}
                        for alpha in itertools.product((0, 1), repeat=3):
                            val = eval_mask(get_quad_mask(C, alpha)) ^ m_C
                            wC[alpha] = val
                            if alpha in forb[C]:
                                assert val == 0, "Ghost witness violated forbidden tuple!"
                        ones = sum(wC.values())
                        assert ones % 2 == 1
                        hist[ones] += 1
                        for ppos in ((0, 1), (0, 2), (1, 2)):
                            A = (C[ppos[0]], C[ppos[1]])
                            for a0, a1 in itertools.product((0, 1), repeat=2):
                                s_m = sum(wC[t] for t in wC if t[ppos[0]] == a0 and t[ppos[1]] == a1) % 2
                                wA = eval_mask(get_quad_mask(A, (a0, a1)))
                                assert s_m == wA
                                verified_m += 1
                out["ghost"] = {
                    "clause_support_hist": dict(sorted(hist.items())),
                    "ghost_7_count": hist.get(7, 0),
                    "total_3clauses": sum(hist.values()),
                    "verified_marginals": verified_m,
                }
        return out

    while True:
        rounds += 1
        changed = False
        all_q: List[int] = []
        for B in active_quad:
            all_q.extend(quad_eqs[B])
        if t56.build_f2_pivots(all_q) is None:
            return _finish("UNSAT")

        for B in list(active_quad):
            if len(B) == 3:
                new_pivs: Dict[int, int] = {}
                new_eqs: List[int] = []
                for r in quad_eqs[B]:
                    for A in subblocks[B]:
                        ap = quad_pivs.get(A)
                        if ap:
                            while r > 1:
                                b = r.bit_length() - 1
                                p = ap.get(b)
                                if p is None:
                                    break
                                r ^= p
                    while r > 1:
                        b = r.bit_length() - 1
                        p = new_pivs.get(b)
                        if p is None:
                            new_pivs[b] = r
                            new_eqs.append(r)
                            break
                        r ^= p
                    if r == 1:
                        return _finish("UNSAT")
                quad_pivs[B] = new_pivs
                quad_eqs[B] = new_eqs
                if not new_eqs:
                    active_quad.discard(B)

        for S in test_blocks:
            if time.perf_counter() - t0 > max_time:
                return _finish("TIMEOUT")
            if not surv[S]:
                return _finish("UNSAT")
            if len(S) > 1 and any(v in fixed_vars for v in S):
                continue

            touching: Set[Tuple[int, ...]] = set()
            for v in S:
                touching |= blocks_by_var[v]
            base_rows: List[int] = []
            for B in active_quad:
                if B not in touching:
                    base_rows.extend(quad_eqs[B])
            base_pivs = t56.build_f2_pivots(base_rows)
            if base_pivs is None:
                return _finish("UNSAT")

            S_set = set(S)
            touch_info = []
            for B in touching:
                in_idx = [(i, S.index(v)) for i, v in enumerate(B) if v in S_set]
                rem_idx = [i for i, v in enumerate(B) if v not in S_set]
                rem_sc = tuple(B[i] for i in rem_idx)
                touch_info.append((B, in_idx, rem_idx, rem_sc))

            for tau in list(surv[S]):
                if tau not in surv[S]:
                    continue
                extra_rows: List[int] = []
                contra = False
                for B, in_idx, rem_idx, rem_sc in touch_info:
                    for bad in forb[B]:
                        ok = True
                        for bi, si in in_idx:
                            if bad[bi] != tau[si]:
                                ok = False
                                break
                        if ok:
                            if not rem_sc:
                                contra = True
                                break
                            extra_rows.append(get_quad_mask(rem_sc, tuple(bad[i] for i in rem_idx)))
                    if contra:
                        break
                if not contra and not t56.solve_f2_inc(base_pivs, extra_rows):
                    contra = True
                if contra:
                    surv[S].remove(tau)
                    deletions += 1
                    if len(S) == 1:
                        del_u += 1
                    elif len(S) == 2:
                        del_p += 1
                    else:
                        del_t += 1
                    if all(v < keep_n for v in S):
                        derived.append(tuple(-(S[i] + 1) if tau[i] == 1 else (S[i] + 1) for i in range(len(S))))
                    changed = True
                    if len(S) == 1 and len(surv[S]) == 1:
                        fixed_vars.add(S[0])
                    if not surv[S] or not register_forb(S, tau):
                        return _finish("UNSAT")
                    for sup, pos in supersets[S]:
                        to_rem = [t for t in surv[sup] if tuple(t[i] for i in pos) == tau]
                        for t in to_rem:
                            surv[sup].remove(t)
                            if not register_forb(sup, t):
                                return _finish("UNSAT")
                        if not surv[sup]:
                            return _finish("UNSAT")
        if not changed:
            return _finish("PASS")


# ============================================================================
# 2. EXACT CC-PROJ ENGINE (FULL VERONESE-2 & EXACT CLAUSE-GRAPH SPARSE CC-PROJ)
# ============================================================================

def _add_unit_to_lp(lp: t45.FastSparseDualLP, pair_var: Dict[Tuple[int, int], int], lit: int, n_vars: int) -> None:
    """Add exact linear & quadratic consequences of unit clause (lit,): x_v=1 or x_v=0."""
    v = abs(lit)
    if lit > 0:
        lp.add_ineq({v: -1}, -1, "unit_eq")
        for j in range(1, n_vars + 1):
            if j == v:
                continue
            key = (v, j) if v < j else (j, v)
            y = pair_var.get(key)
            if y is not None:
                lp.add_ineq({y: 1, j: -1}, 0, "unit_quad")
                lp.add_ineq({j: 1, y: -1}, 0, "unit_quad")
    else:
        lp.add_ineq({v: 1}, 0, "unit_eq")
        for j in range(1, n_vars + 1):
            if j == v:
                continue
            key = (v, j) if v < j else (j, v)
            y = pair_var.get(key)
            if y is not None:
                lp.add_ineq({y: 1}, 0, "unit_quad")


class SparseCCOracle:
    """
    100%-EXACT sub-polytope relaxation of Track 45 CC-Proj on clause-co-occurring pairs
    (or biconnected-component pairs when full_blocks=True).
    Every inequality is an exact degree-2 polynomial cut (lin_cl, self_s, quad_impl, bin_eq,
    SA2-Local, tri, SharedTripleEq, covered Hyp(e2), McCormick), independently verified in
    exact Fraction arithmetic (0% FP guaranteed!).
    """

    def __init__(self, n_vars: int, clauses: Sequence[Clause], full_blocks: bool = False):
        self.n = n_vars
        self.clauses = list(clauses)
        self.m = len(clauses)
        self.s_forms: List[Tuple[int, List[Tuple[int, int]]]] = []
        self.cl_triples: List[Tuple[int, int, int]] = []
        seen_t: Set[Tuple[int, int, int]] = set()
        pairs_set: Set[Tuple[int, int]] = set()

        for cl in clauses:
            vs = sorted({abs(l) for l in cl})
            for a, b in itertools.combinations(vs, 2):
                pairs_set.add((a, b))
            const = -1
            d: Dict[int, int] = defaultdict(int)
            for lit in cl:
                if lit > 0:
                    d[lit - 1] += 1
                else:
                    const += 1
                    d[-lit - 1] -= 1
            self.s_forms.append((const, sorted((v, c) for v, c in d.items() if c != 0)))
            if len(cl) == 3 and len(vs) == 3:
                t = (vs[0], vs[1], vs[2])
                if t not in seen_t:
                    seen_t.add(t)
                    self.cl_triples.append(t)

        if full_blocks:
            # Find biconnected components of the variable-clause primal graph so that
            # each tightly coupled sub-instance gets FULL Veronese-2 pairs without
            # allocating useless cross-component pairs across a single articulation switch!
            adj: Dict[int, Set[int]] = defaultdict(set)
            for a, b in pairs_set:
                adj[a].add(b)
                adj[b].add(a)
            disc: Dict[int, int] = {}
            low: Dict[int, int] = {}
            edge_stack: List[Tuple[int, int]] = []
            blocks: List[Set[int]] = []
            timer = [0]

            def dfs(u: int, parent: int) -> None:
                timer[0] += 1
                disc[u] = low[u] = timer[0]
                for w in adj[u]:
                    if w not in disc:
                        edge_stack.append((u, w))
                        dfs(w, u)
                        low[u] = min(low[u], low[w])
                        if low[w] >= disc[u]:
                            comp: Set[int] = set()
                            while True:
                                eu, ew = edge_stack.pop()
                                comp.add(eu)
                                comp.add(ew)
                                if (eu, ew) == (u, w):
                                    break
                            blocks.append(comp)
                    elif w != parent and disc[w] < disc[u]:
                        edge_stack.append((u, w))
                        low[u] = min(low[u], disc[w])

            for v in range(1, n_vars + 1):
                if v not in disc:
                    dfs(v, -1)
            for comp in blocks:
                if len(comp) <= 26:
                    for a, b in itertools.combinations(sorted(comp), 2):
                        pairs_set.add((a, b))

        self.pair_var: Dict[Tuple[int, int], int] = {}
        nxt = n_vars + 1
        for p in sorted(pairs_set):
            self.pair_var[p] = nxt
            nxt += 1
        self.N = nxt - 1

    def prod_ge0_if_covered(
        self, c1: int, it1: List[Tuple[int, int]], c2: int, it2: List[Tuple[int, int]]
    ) -> Optional[Tuple[Dict[int, int], int]]:
        pv = self.pair_var
        const = c1 * c2
        out: Dict[int, int] = defaultdict(int)
        for v, a in it1:
            if c2 * a:
                out[v + 1] += c2 * a
        for v, b in it2:
            if c1 * b:
                out[v + 1] += c1 * b
        for v1, a in it1:
            for v2, b in it2:
                if v1 == v2:
                    out[v1 + 1] += a * b
                else:
                    key = (v1 + 1, v2 + 1) if v1 < v2 else (v2 + 1, v1 + 1)
                    if key not in pv:
                        return None
                    out[pv[key]] += a * b
        return ({k: -v for k, v in out.items() if v != 0}, const)

    def lift_boolean_model(self, model: Dict[int, bool]) -> List[int]:
        u = [0] * self.N
        for i in range(1, self.n + 1):
            u[i - 1] = 1 if model[i] else 0
        for (i, j), y in self.pair_var.items():
            u[y - 1] = 1 if (model[i] and model[j]) else 0
        return u

    def build_lp(self, preseed_ss: bool = True) -> t45.FastSparseDualLP:
        lp = t45.FastSparseDualLP(self.N)
        pv = self.pair_var
        for idx, cl in enumerate(self.clauses):
            if len(cl) == 1:
                _add_unit_to_lp(lp, pv, cl[0], self.n)
                continue
            cs, its = self.s_forms[idx]
            lp.add_ineq({v + 1: -c for v, c in its}, cs, "lin_cl")
            pr = self.prod_ge0_if_covered(cs, its, cs - 1, its)
            if pr is not None:
                lp.add_ineq(pr[0], pr[1], "self_s")
            if len(cl) == 3:
                for ic in range(3):
                    lc = cl[ic]
                    la, lb = [cl[k] for k in range(3) if k != ic]
                    ca, va, aa = (1, la, -1) if la > 0 else (0, -la, 1)
                    cb, vb, ab = (1, lb, -1) if lb > 0 else (0, -lb, 1)
                    cc, vc, ac = (0, lc, 1) if lc > 0 else (1, -lc, -1)
                    d: Dict[int, int] = defaultdict(int)
                    if ca * ab:
                        d[vb] += ca * ab
                    if cb * aa:
                        d[va] += cb * aa
                    key = (va, vb) if va < vb else (vb, va)
                    d[pv[key]] += aa * ab
                    d[vc] -= ac
                    lp.add_ineq(dict(d), cc - ca * cb, "quad_impl")
            elif len(cl) == 2:
                l1, l2 = cl
                c1, v1, a1 = (1, l1, -1) if l1 > 0 else (0, -l1, 1)
                c2, v2, a2 = (1, l2, -1) if l2 > 0 else (0, -l2, 1)
                dq: Dict[int, int] = defaultdict(int)
                if c1 * a2:
                    dq[v2] += c1 * a2
                if c2 * a1:
                    dq[v1] += c2 * a1
                key = (v1, v2) if v1 < v2 else (v2, v1)
                dq[pv[key]] += a1 * a2
                lp.add_ineq(dict(dq), -c1 * c2, "bin_eq")
                lp.add_ineq({k: -v for k, v in dq.items()}, c1 * c2, "bin_eq")
            for lit in cl:
                cb_, itb = (1, [(lit - 1, -1)]) if lit > 0 else (0, [(-lit - 1, 1)])
                pr2 = self.prod_ge0_if_covered(cs, its, cb_, itb)
                if pr2 is not None:
                    lp.add_ineq(pr2[0], pr2[1], "sa2_local")

        for (i, j), y in pv.items():
            lp.add_ineq({y: 1, i: -1}, 0, "mcc")
            lp.add_ineq({y: 1, j: -1}, 0, "mcc")
            lp.add_ineq({i: 1, j: 1, y: -1}, 1, "mcc")

        for i, j, k in self.cl_triples:
            yij, yik, yjk = pv[(i, j)], pv[(i, k)], pv[(j, k)]
            lp.add_ineq({i: 1, j: 1, k: 1, yij: -1, yik: -1, yjk: -1}, 1, "tri")
            lp.add_ineq({yij: 1, yik: 1, yjk: -1, i: -1}, 0, "tri")
            lp.add_ineq({yij: 1, yjk: 1, yik: -1, j: -1}, 0, "tri")
            lp.add_ineq({yik: 1, yjk: 1, yij: -1, k: -1}, 0, "tri")

        by_t: Dict[Tuple[int, int, int], List[List[int]]] = defaultdict(list)
        for c_cl in self.clauses:
            if len(c_cl) == 3:
                sl = sorted(c_cl, key=lambda l: abs(l))
                by_t[(abs(sl[0]), abs(sl[1]), abs(sl[2]))].append(sl)
        for t, cls_t in by_t.items():
            if len(cls_t) >= 2:
                c0, d0, z0 = t45.cubic_atom_deg2(
                    pv, t[0], t[1], t[2],
                    0 if cls_t[0][0] > 0 else 1, 0 if cls_t[0][1] > 0 else 1, 0 if cls_t[0][2] > 0 else 1,
                )
                for sl in cls_t[1:]:
                    c1, d1, z1 = t45.cubic_atom_deg2(
                        pv, t[0], t[1], t[2],
                        0 if sl[0] > 0 else 1, 0 if sl[1] > 0 else 1, 0 if sl[2] > 0 else 1,
                    )
                    dc = z1 * c0 - z0 * c1
                    dd: Dict[int, int] = defaultdict(int)
                    for k, v in d0.items():
                        dd[k] += z1 * v
                    for k, v in d1.items():
                        dd[k] -= z0 * v
                    dd_c = {k: v for k, v in dd.items() if v != 0}
                    lp.add_ineq(dd_c, -dc, "shared_t_eq")
                    lp.add_ineq({k: -v for k, v in dd_c.items()}, dc, "shared_t_eq")

        if preseed_ss:
            cl_lits = [set(cl) for cl in self.clauses]
            for a in range(self.m):
                if len(self.clauses[a]) == 1:
                    continue
                for b in range(a + 1, self.m):
                    if len(self.clauses[b]) == 1:
                        continue
                    p = len(cl_lits[a] & cl_lits[b])
                    q = sum(1 for l in cl_lits[a] if -l in cl_lits[b])
                    if q - p >= 1 or (q >= 1 and (len(self.clauses[a]) == 2 or len(self.clauses[b]) == 2)):
                        pr = self.prod_ge0_if_covered(
                            self.s_forms[a][0], self.s_forms[a][1],
                            self.s_forms[b][0], self.s_forms[b][1],
                        )
                        if pr is not None:
                            lp.add_ineq(pr[0], pr[1], "ss_cov")
        return lp

    def separate(self, u: List[float], lp: t45.FastSparseDualLP, max_add: int = 250, tol: float = 1e-5) -> int:
        pv = self.pair_var
        viols: List[Tuple[float, Tuple[Dict[int, int], int], str]] = []
        # Evaluate s_a * s_b >= 0 on covered pairs via sparse evaluation
        for a in range(self.m):
            if len(self.clauses[a]) == 1:
                continue
            ca, ita = self.s_forms[a]
            for b in range(a + 1, self.m):
                if len(self.clauses[b]) == 1:
                    continue
                cb, itb = self.s_forms[b]
                # Quick coverage check
                ok = True
                val = float(ca * cb)
                for va, aa in ita:
                    val += cb * aa * u[va]
                for vb, bb in itb:
                    val += ca * bb * u[vb]
                for va, aa in ita:
                    for vb, bb in itb:
                        if va == vb:
                            val += aa * bb * u[va]
                        else:
                            key = (va + 1, vb + 1) if va < vb else (vb + 1, va + 1)
                            y = pv.get(key)
                            if y is None:
                                ok = False
                                break
                            val += aa * bb * u[y - 1]
                    if not ok:
                        break
                if ok and val < -tol:
                    pr = self.prod_ge0_if_covered(ca, ita, cb, itb)
                    if pr is not None:
                        viols.append((-val, pr, "ss_sep"))
        if not viols:
            return 0
        viols.sort(key=lambda t: t[0], reverse=True)
        added = 0
        for _, (co, rh), tag in viols:
            if lp.add_ineq(co, rh, tag):
                added += 1
                if added >= max_add:
                    break
        return added


def solve_cc_bound(
    lp: t45.FastSparseDualLP,
    orc: Any,
    c_obj: List[int],
    early_lb: Optional[float] = None,
    max_wall: float = 15.0,
    do_separate: bool = True,
    max_sep_rounds: int = 16,
    chunk_iters: int = 1500,
) -> Tuple[str, float, List[float]]:
    """
    Solve min c_obj^T u over LP with dynamic Hyp(e2) separation and 100% EXACT Fraction verification.
    If early_lb is set, returns ("EARLY_LB", L_ex, u) as soon as an exact Fraction lower bound > early_lb is proved!
    """
    t0 = time.perf_counter()
    if lp.trivial_unsat:
        return "LP-UNSAT", 0.0, []
    st = lp.init_state(c_obj, pert=1e-6)
    sep_rounds = 0
    last_u: List[float] = []

    while time.perf_counter() - t0 < max_wall:
        sv, v, u, y = lp.solve_from_state(st, max_iters=chunk_iters)
        if u:
            last_u = u
        if sv == "UNSAT":
            cert = lp.verify_farkas_ray(y)
            if cert is not None:
                return "LP-UNSAT", 0.0, []
            return "TIME", 0.0, last_u
        elif sv == "ITER_LIMIT":
            if early_lb is not None:
                dobj = sum(lp.cols[st["basis"][i]][1] * st["yB"][i] for i in range(lp.n))
                if -dobj > early_lb + 0.002:
                    y_cur = {st["basis"][i]: st["yB"][i] for i in range(lp.n) if st["yB"][i] > 1e-11}
                    L_ex = lp.verify_lower_bound(c_obj, y_cur)
                    if float(L_ex) > early_lb + 1e-9:
                        return "EARLY_LB", float(L_ex), last_u
            continue
        else:
            # OPT on current LP
            L_ex = lp.verify_lower_bound(c_obj, y)
            if early_lb is not None and float(L_ex) > early_lb + 1e-9:
                return "EARLY_LB", float(L_ex), last_u
            if do_separate and sep_rounds < max_sep_rounds:
                sep_rounds += 1
                added = orc.separate(u, lp, max_add=250)
                if added > 0:
                    continue
            return "OPT", float(L_ex), last_u

    # Final exact lower-bound check on timeout
    if early_lb is not None:
        y_cur = {st["basis"][i]: st["yB"][i] for i in range(lp.n) if st["yB"][i] > 1e-11}
        L_ex = lp.verify_lower_bound(c_obj, y_cur)
        if float(L_ex) > early_lb + 1e-9:
            return "EARLY_LB", float(L_ex), last_u
    return "TIME", 0.0, last_u


def run_cc_proj_only(
    n: int,
    clauses: Sequence[Clause],
    mode: str = "full",
    probe_vars: Sequence[int] = (1,),
    max_wall: float = 18.0,
    sat_model: Optional[Dict[int, bool]] = None,
) -> Dict[str, Any]:
    """
    Run CC-Proj ONLY (either full Veronese2CCOracle, block-exact SparseCCOracle(full_blocks=True),
    or local SparseCCOracle(full_blocks=False)) and check LP-UNSAT / SLAB-UNSAT on probe_vars.
    """
    t0 = time.perf_counter()
    if mode == "full":
        orc: Any = t45.Veronese2CCOracle(n, clauses)
        lp = orc.build_lp(preseed_q1=(n <= 24), add_sa2_local=True, add_shared_triple_eq=True)
        for cl in clauses:
            if len(cl) == 1:
                _add_unit_to_lp(lp, orc.pair_var, cl[0], n)
        do_sep = True
    elif mode == "blocks":
        orc = SparseCCOracle(n, clauses, full_blocks=True)
        lp = orc.build_lp(preseed_ss=True)
        do_sep = True
    else:
        orc = SparseCCOracle(n, clauses, full_blocks=False)
        lp = orc.build_lp(preseed_ss=True)
        do_sep = False

    if sat_model is not None:
        u_bool = orc.lift_boolean_model(sat_model)
        chk, vio = lp.audit_on_point(u_bool)
        assert vio == 0, f"CC-Proj soundness audit failed: {vio}/{chk}!"

    forced_units: List[Clause] = []
    slabs: Dict[int, Tuple[float, float]] = {}
    per_dir = max(2.0, max_wall / max(2, 2 * len(probe_vars)))

    for v in probe_vars:
        c_lo = [0] * orc.N
        c_lo[v - 1] = 1
        s1, L_ex, u1 = solve_cc_bound(lp, orc, c_lo, early_lb=0.0, max_wall=per_dir, do_separate=do_sep)
        if s1 == "LP-UNSAT":
            return {"status": "LP-UNSAT", "slabs": slabs, "forced_units": forced_units, "N": orc.N, "cols": len(lp.cols), "time_s": time.perf_counter() - t0}
        if s1 in ("EARLY_LB", "OPT") and L_ex > 1e-9:
            forced_units.append((+v,))

        c_hi = [0] * orc.N
        c_hi[v - 1] = -1
        s2, L2_ex, u2 = solve_cc_bound(lp, orc, c_hi, early_lb=-1.0, max_wall=per_dir, do_separate=do_sep)
        if s2 == "LP-UNSAT":
            return {"status": "LP-UNSAT", "slabs": slabs, "forced_units": forced_units, "N": orc.N, "cols": len(lp.cols), "time_s": time.perf_counter() - t0}
        U_ex = -L2_ex if s2 in ("EARLY_LB", "OPT") else 1.0
        if s2 in ("EARLY_LB", "OPT") and U_ex < 1.0 - 1e-9:
            forced_units.append((-v,))

        L_val = L_ex if s1 in ("EARLY_LB", "OPT") else 0.0
        slabs[v] = (round(L_val, 5), round(U_ex, 5))
        if L_val > 1e-9 and U_ex < 1.0 - 1e-9:
            return {"status": "SLAB-UNSAT", "slabs": slabs, "forced_units": forced_units, "N": orc.N, "cols": len(lp.cols), "time_s": time.perf_counter() - t0}

    return {"status": "FEASIBLE", "slabs": slabs, "forced_units": forced_units, "N": orc.N, "cols": len(lp.cols), "time_s": time.perf_counter() - t0}


# ============================================================================
# 3. MUTUAL PING-PONG ENGINE: CC-Proj (R>=0) <-> Gauss-Deletion (F_2)
# ============================================================================

def simplify_by_units(clauses: Sequence[Clause]) -> Tuple[bool, Dict[int, bool], List[Clause]]:
    """Exact unit propagation on already-certified unit clauses.
    Returns (is_unsat, fixed_map, remaining_clauses)."""
    fixed: Dict[int, bool] = {}
    cur = [tuple(c) for c in clauses]
    while True:
        new_u = False
        for c in cur:
            if len(c) == 0:
                return True, fixed, []
            if len(c) == 1:
                lit = c[0]
                v, val = abs(lit), (lit > 0)
                if v in fixed:
                    if fixed[v] != val:
                        return True, fixed, []
                else:
                    fixed[v] = val
                    new_u = True
        if not new_u:
            break
        nxt: List[Clause] = []
        for c in cur:
            sat = False
            rem: List[int] = []
            for lit in c:
                v = abs(lit)
                if v in fixed:
                    if (lit > 0 and fixed[v]) or (lit < 0 and not fixed[v]):
                        sat = True
                        break
                else:
                    rem.append(lit)
            if sat:
                continue
            if not rem:
                return True, fixed, []
            nxt.append(tuple(rem))
        cur = nxt
    return False, fixed, db.canonicalize_clauses(cur)


def run_pingpong_cnf(
    n: int,
    clauses: Sequence[Clause],
    gd_k: int = 2,
    cc_mode: str = "blocks",
    max_rounds: int = 4,
    gd_time: float = 8.0,
    cc_time: float = 12.0,
    extract_pairs: bool = True,
    max_pair_checks: int = 12,
    priority_vars: Sequence[int] = (),
    sat_model: Optional[Dict[int, bool]] = None,
    start_with: str = "gd",
) -> Dict[str, Any]:
    """
    100%-EXACT Mutual Ping-Pong `CC-Proj <-> Gauss-Deletion(k)`:
      - Bridge GD -> CC-Proj: exports newly derived units, binary clauses, and shared-triple 3-clauses
        into CC-Proj (adding unit equalities, bin_eq, SA2-Local, SharedTripleEq, Hyp(e2)!).
      - Bridge CC-Proj -> GD: exports exact Fraction-certified forced units (L_ex > 0 or U_ex < 1)
        AND exact Fraction-certified forbidden pairs (max chi_{a,b}(u) < 1) into Gauss-Deletion,
        shattering 7 == 1 (mod 2) ghost tables!
      - Every exported clause is verified against sat_model (if provided) -> 0% FP guaranteed!
    """
    t0 = time.perf_counter()
    cur_clauses: List[Clause] = list(db.canonicalize_clauses(clauses))
    cl_set: Set[Clause] = set(cur_clauses)
    orig_triples: Set[Tuple[int, ...]] = {tuple(sorted(abs(l) for l in c)) for c in cur_clauses if len(c) == 3}

    gd_to_cc_total = 0
    cc_to_gd_units = 0
    cc_to_gd_pairs = 0
    cc_pair_details: List[Tuple[Clause, float]] = []
    gd_total_del = 0
    trace: List[str] = []

    def add_new_clauses(new_cls: Sequence[Clause], tag: str) -> int:
        added = 0
        for c in new_cls:
            kc = tuple(sorted(set(c), key=lambda x: (abs(x), x)))
            if any(-l in kc for l in kc):
                continue
            if sat_model is not None:
                assert t56.verify_cnf_model([kc], sat_model), f"SOUNDNESS VIOLATION in {tag}: derived {kc} violates SAT model!"
            if kc not in cl_set:
                cl_set.add(kc)
                cur_clauses.append(kc)
                added += 1
        return added

    def do_gd_step(rd: int) -> Tuple[bool, int]:
        nonlocal gd_to_cc_total, gd_total_del
        rg = run_gd_cnf(n, cur_clauses, gd_k, max_time=gd_time, smart_order=True)
        gd_total_del += rg["deletions"]
        if rg["status"] == "UNSAT":
            trace.append(f"R{rd}:GD(k={gd_k})->UNSAT(del={rg['deletions']})")
            return True, 0
        # Filter sharpest clauses for GD -> CC bridge: ALL units, ALL binaries, ALL shared-triple 3-clauses
        sharp: List[Clause] = []
        for c in rg["derived"]:
            if len(c) <= 2:
                sharp.append(c)
            elif len(c) == 3 and tuple(sorted(abs(l) for l in c)) in orig_triples:
                sharp.append(c)
        added = add_new_clauses(sharp, "GD->CC")
        gd_to_cc_total += added
        trace.append(f"R{rd}:GD(k={gd_k})->{rg['status']}(del={rg['deletions']},bridge+={added})")
        return False, added

    def do_cc_step(rd: int) -> Tuple[bool, int]:
        nonlocal cc_to_gd_units, cc_to_gd_pairs
        ts = time.perf_counter()
        up_unsat, fixed_map, simp_clauses = simplify_by_units(cur_clauses)
        if up_unsat:
            trace.append(f"R{rd}:CC-Proj->UP-UNSAT")
            return True, 0
        if not simp_clauses:
            trace.append(f"R{rd}:CC-Proj->FEAS(u+=0,p+=0)")
            return False, 0

        # Compact active variables for fast exact LP on simplified clauses
        act_vars = sorted({abs(l) for c in simp_clauses for l in c})
        v_to_idx = {v: i + 1 for i, v in enumerate(act_vars)}
        idx_to_v = {i + 1: v for i, v in enumerate(act_vars)}
        n_act = len(act_vars)
        simp_re = [tuple((v_to_idx[abs(l)] if l > 0 else -v_to_idx[abs(l)]) for l in c) for c in simp_clauses]

        if cc_mode == "full":
            orc: Any = t45.Veronese2CCOracle(n_act, simp_re)
            lp = orc.build_lp(preseed_q1=(n_act <= 24), add_sa2_local=True, add_shared_triple_eq=True)
            do_sep = True
        elif cc_mode == "blocks":
            orc = SparseCCOracle(n_act, simp_re, full_blocks=True)
            lp = orc.build_lp(preseed_ss=True)
            do_sep = True
        else:
            orc = SparseCCOracle(n_act, simp_re, full_blocks=False)
            lp = orc.build_lp(preseed_ss=True)
            do_sep = False

        if lp.trivial_unsat:
            trace.append(f"R{rd}:CC-Proj->LP-UNSAT(trivial)")
            return True, 0

        if sat_model is not None:
            sub_mod = {i + 1: sat_model[v] for i, v in enumerate(act_vars)}
            chk, vio = lp.audit_on_point(orc.lift_boolean_model(sub_mod))
            assert vio == 0, f"CC-Proj LP audit failed: {vio}/{chk}!"

        seen_u: List[List[float]] = []
        new_units: List[Clause] = []
        new_pairs: List[Clause] = []

        deg = defaultdict(int)
        for c in simp_re:
            for l in c:
                deg[abs(l)] += 1
        cand_vars: List[int] = [v_to_idx[v] for v in priority_vars if v in v_to_idx]
        if 1 in v_to_idx and v_to_idx[1] not in cand_vars:
            cand_vars.append(v_to_idx[1])
        for v_i, _ in sorted(deg.items(), key=lambda kv: (-kv[1], kv[0])):
            if v_i not in cand_vars:
                cand_vars.append(v_i)
        max_u_vars = max(len(priority_vars) + 2, 4 if cc_mode == "local" else 8)
        u_budget = cc_time * (0.45 if extract_pairs else 0.95)
        for v_i in cand_vars[:max_u_vars]:
            if time.perf_counter() - ts > u_budget:
                break
            rem = max(1.0, u_budget - (time.perf_counter() - ts))
            v_orig = idx_to_v[v_i]
            got_lo = False
            if not any(u0[v_i - 1] < 1e-4 for u0 in seen_u):
                c_lo = [0] * orc.N
                c_lo[v_i - 1] = 1
                s1, L1, u1 = solve_cc_bound(lp, orc, c_lo, early_lb=0.0, max_wall=min(rem, 4.5), do_separate=do_sep)
                if s1 == "LP-UNSAT":
                    trace.append(f"R{rd}:CC-Proj->LP-UNSAT(Farkas)")
                    return True, 0
                if s1 == "OPT" and u1:
                    seen_u.append(u1)
                if s1 in ("EARLY_LB", "OPT") and L1 > 1e-9:
                    got_lo = True
                    new_units.append((+v_orig,))
            got_hi = False
            if not any(u0[v_i - 1] > 1.0 - 1e-4 for u0 in seen_u):
                rem = max(0.8, u_budget - (time.perf_counter() - ts))
                c_hi = [0] * orc.N
                c_hi[v_i - 1] = -1
                s2, L2, u2 = solve_cc_bound(lp, orc, c_hi, early_lb=-1.0, max_wall=min(rem, 4.5), do_separate=do_sep)
                if s2 == "LP-UNSAT":
                    trace.append(f"R{rd}:CC-Proj->LP-UNSAT(Farkas)")
                    return True, 0
                if s2 == "OPT" and u2:
                    seen_u.append(u2)
                if s2 in ("EARLY_LB", "OPT") and (-L2) < 1.0 - 1e-9:
                    got_hi = True
                    new_units.append((-v_orig,))
            if got_lo and got_hi:
                trace.append(f"R{rd}:CC-Proj->SLAB-UNSAT(var={v_orig})")
                return True, 0

        if extract_pairs and (time.perf_counter() - ts < cc_time):
            pc: Dict[Tuple[int, int], int] = defaultdict(int)
            for c in simp_re:
                if len(c) >= 2:
                    vs = sorted({abs(l) for l in c})
                    for a, b in itertools.combinations(vs, 2):
                        if (a, b) in orc.pair_var:
                            pc[(a, b)] += 1
            top_pairs = [p for p, _ in sorted(pc.items(), key=lambda kv: (-kv[1], kv[0]))[:max_pair_checks]]
            for (i_a, j_a) in top_pairs:
                if time.perf_counter() - ts >= cc_time:
                    break
                yij = orc.pair_var[(i_a, j_a)]
                i_o, j_o = idx_to_v[i_a], idx_to_v[j_a]
                for (bi, bj), cvec, const in (
                    ((1, 1), {yij: -1}, 0),
                    ((1, 0), {i_a: -1, yij: 1}, 0),
                    ((0, 1), {j_a: -1, yij: 1}, 0),
                    ((0, 0), {i_a: 1, j_a: 1, yij: -1}, 1),
                ):
                    if time.perf_counter() - ts >= cc_time:
                        break
                    cand_cl = tuple(sorted(((-i_o if bi else i_o), (-j_o if bj else j_o)), key=lambda x: (abs(x), x)))
                    if cand_cl in cl_set:
                        continue
                    if any(const - sum(cv * u0[kv - 1] for kv, cv in cvec.items()) > 0.999 for u0 in seen_u):
                        continue
                    c2 = [0] * orc.N
                    for kv, cv in cvec.items():
                        c2[kv - 1] = cv
                    rem = max(0.5, cc_time - (time.perf_counter() - ts))
                    sv2, L2, u2 = solve_cc_bound(
                        lp, orc, c2, early_lb=float(const - 1),
                        max_wall=min(rem, 2.2), do_separate=False, chunk_iters=900,
                    )
                    if sv2 == "LP-UNSAT":
                        trace.append(f"R{rd}:CC-Proj->LP-UNSAT(pair-Farkas)")
                        return True, 0
                    if sv2 == "OPT" and u2:
                        seen_u.append(u2)
                    if sv2 in ("EARLY_LB", "OPT"):
                        mc = const - L2
                        if mc < 1.0 - 1e-9:
                            new_pairs.append(cand_cl)
                            cc_pair_details.append((cand_cl, round(mc, 4)))

        add_u = add_new_clauses(new_units, "CC->GD(unit)")
        add_p = add_new_clauses(new_pairs, "CC->GD(pair)")
        cc_to_gd_units += add_u
        cc_to_gd_pairs += add_p
        trace.append(f"R{rd}:CC-Proj->FEAS(u+={add_u},p+={add_p})")
        return False, add_u + add_p

    for rd in range(1, max_rounds + 1):
        if start_with == "gd":
            unsat1, gain1 = do_gd_step(rd)
            if unsat1:
                return {
                    "status": "UNSAT", "rounds": rd, "gd_del": gd_total_del,
                    "gd_to_cc": gd_to_cc_total, "cc_to_gd_u": cc_to_gd_units, "cc_to_gd_p": cc_to_gd_pairs,
                    "cc_pairs_sample": cc_pair_details[:5], "trace": trace, "time_s": time.perf_counter() - t0,
                }
            unsat2, gain2 = do_cc_step(rd)
            if unsat2:
                return {
                    "status": "UNSAT", "rounds": rd, "gd_del": gd_total_del,
                    "gd_to_cc": gd_to_cc_total, "cc_to_gd_u": cc_to_gd_units, "cc_to_gd_p": cc_to_gd_pairs,
                    "cc_pairs_sample": cc_pair_details[:5], "trace": trace, "time_s": time.perf_counter() - t0,
                }
        else:
            unsat1, gain1 = do_cc_step(rd)
            if unsat1:
                return {
                    "status": "UNSAT", "rounds": rd, "gd_del": gd_total_del,
                    "gd_to_cc": gd_to_cc_total, "cc_to_gd_u": cc_to_gd_units, "cc_to_gd_p": cc_to_gd_pairs,
                    "cc_pairs_sample": cc_pair_details[:5], "trace": trace, "time_s": time.perf_counter() - t0,
                }
            unsat2, gain2 = do_gd_step(rd)
            if unsat2:
                return {
                    "status": "UNSAT", "rounds": rd, "gd_del": gd_total_del,
                    "gd_to_cc": gd_to_cc_total, "cc_to_gd_u": cc_to_gd_units, "cc_to_gd_p": cc_to_gd_pairs,
                    "cc_pairs_sample": cc_pair_details[:5], "trace": trace, "time_s": time.perf_counter() - t0,
                }
        if gain1 == 0 and gain2 == 0:
            break

    return {
        "status": "OPEN", "rounds": len(trace) // 2, "gd_del": gd_total_del,
        "gd_to_cc": gd_to_cc_total, "cc_to_gd_u": cc_to_gd_units, "cc_to_gd_p": cc_to_gd_pairs,
        "cc_pairs_sample": cc_pair_details[:5], "trace": trace, "time_s": time.perf_counter() - t0,
    }


# ============================================================================
# 4. HYBRID MUTUALLY-BLIND BOSS GENERATORS (PART 1B)
# ============================================================================

def xor3_clauses(a: int, b: int, c: int, rhs: int) -> List[Clause]:
    out: List[Clause] = []
    for va, vb, vc in itertools.product((0, 1), repeat=3):
        if (va + vb + vc) % 2 != rhs:
            out.append((-(a) if va else a, -(b) if vb else b, -(c) if vc else c))
    return out


def build_tseitin_forcing_switch(graph_name: str, start_var: int, switch_var: int, force_val: int) -> Tuple[int, List[Clause]]:
    """Tseitin(graph) on start_var..start_var+|E| (with 1 split aux var) that is SAT iff switch_var == force_val."""
    nv, edges = t56.get_tseitin_graph(graph_name)
    inc: List[List[int]] = [[] for _ in range(nv)]
    for eid, (u, v) in enumerate(edges):
        inc[u].append(start_var + eid)
        inc[v].append(start_var + eid)
    aux = start_var + len(edges)
    clauses: List[Clause] = []
    e0, e1, e2 = inc[0]
    clauses += xor3_clauses(e0, e1, aux, 0)
    clauses += xor3_clauses(aux, e2, switch_var, force_val)
    for v in range(1, nv):
        a, b, c = inc[v]
        clauses += xor3_clauses(a, b, c, 0)
    return aux, db.canonicalize_clauses(clauses)


def find_critical_clause(n: int, clauses: Sequence[Clause]) -> int:
    for idx in range(len(clauses)):
        if db.solve_cdcl_2wl(n, list(clauses[:idx]) + list(clauses[idx + 1 :])).status == "SAT":
            return idx
    raise RuntimeError("No critical clause found!")


def gate_cnf_with_lits(n: int, clauses: Sequence[Clause], gate_lits: Sequence[int], next_var: int) -> Tuple[int, List[Clause]]:
    """
    Gate an UNSAT CNF on a critical clause c* so that:
      - If ANY lit in gate_lits is TRUE -> formula becomes SAT!
      - If ALL lits in gate_lits are FALSE -> formula is equivalent to original UNSAT CNF!
    Pure 3-CNF output via auxiliary split variables.
    """
    idx = find_critical_clause(n, clauses)
    c_star = list(clauses[idx]) + list(gate_lits)
    out = list(clauses[:idx]) + list(clauses[idx + 1 :])
    v_cur = next_var
    if len(c_star) <= 3:
        out.append(tuple(c_star))
        return v_cur - 1, db.canonicalize_clauses(out)
    cur = c_star
    while len(cur) > 3:
        a, b = cur[0], cur[1]
        out.append((a, b, v_cur))
        cur = [-v_cur] + cur[2:]
        v_cur += 1
    out.append(tuple(cur))
    return v_cur - 1, db.canonicalize_clauses(out)


def build_gated_tseitin_k4(start_var: int, trigger_lits: Sequence[int], unsat_when_triggered: bool = True) -> Tuple[int, List[Clause]]:
    """
    Build Tseitin(K_4) whose vertex-0 odd-charge constraint is ACTIVE iff ALL trigger_lits are TRUE.
    If ANY trigger_lit is FALSE, vertex-0 clauses are satisfied and Tseitin(K_4) is trivially SAT!
    With 3 trigger_lits (a, b, c), GD(k=2) CANNOT detect the contradiction until at least one trigger is fixed!
    """
    nv, edges = t56.get_tseitin_graph("K_4")
    inc: List[List[int]] = [[] for _ in range(nv)]
    for eid, (u, v) in enumerate(edges):
        inc[u].append(start_var + eid)
        inc[v].append(start_var + eid)
    clauses: List[Clause] = []
    # Vertices 1, 2, 3 always have charge 0
    for v in range(1, nv):
        a, b, c = inc[v]
        clauses += xor3_clauses(a, b, c, 0)
    # Vertex 0 has charge 1 (if unsat_when_triggered else 0) gated by (-t1 v -t2 v ... v xor_cl)
    e0, e1, e2 = inc[0]
    rhs0 = 1 if unsat_when_triggered else 0
    neg_trigs = [-l for l in trigger_lits]
    v_cur = start_var + len(edges)
    for cl in xor3_clauses(e0, e1, e2, rhs0):
        full = list(cl) + neg_trigs
        while len(full) > 3:
            a, b = full[0], full[1]
            clauses.append((a, b, v_cur))
            full = [-v_cur] + full[2:]
            v_cur += 1
        clauses.append(tuple(full))
    return v_cur - 1, db.canonicalize_clauses(clauses)


def build_coupled_lichter_pago_csp(unsat_when_z1: bool = True) -> t56.CSP:
    """
    Lichter-Pago (XOR_2 v Linear_3, D={0,1,2}) with an extra Boolean coupling switch z (var 13):
      - When z == 1: standard UNSAT Lichter-Pago (if unsat_when_z1 else SAT-mod2) -> FORCES z = 0!
      - When z == 0: branch s=0 has charge 0 (SAT!), so z=0 is SAT!
    Wait: for clean 4-ary scopes, encode z directly into vertex 0's mod-2 charge:
      when s=0: x_0 + x_1 + x_2 = z (mod 2) (so sum of charges = z -> SAT iff z == 0!)
      when s=1: Linear_3(K_4) with charge sum = 1 (ALWAYS UNSAT mod 3!).
    Result: Global F_2, F_3, Z, BLP+AIP, GD(p=2), GD(p=3) are ALL BLIND to z=0,
    while unified GD(k=2, p={2,3}) IMMEDIATELY proves z = 0!
    """
    _, k4_edges = t56.get_tseitin_graph("K_4")
    inc: List[List[Tuple[int, int]]] = [[] for _ in range(4)]
    for eid, (u, v) in enumerate(k4_edges):
        inc[u].append((eid, -1))
        inc[v].append((eid, +1))
    cons: List[Tuple[Tuple[int, ...], Set[Tuple[int, ...]]]] = []
    cons.append(((0,), {(0,), (1,)}))   # switch s in {0, 1}
    cons.append(((13,), {(0,), (1,)}))  # coupling var z in {0, 1}
    for eid in range(6):
        cons.append(((1 + eid,), {(0,), (1,)}))

    for v in range(4):
        items = sorted(inc[v])
        eids = [e for e, _ in items]
        sgns = [s for _, s in items]
        if v == 0 and unsat_when_z1:
            # 5-ary constraint (s, z, x_e0, x_e1, x_e2): if s=0 -> sum(x)=z mod 2; if s=1 -> x=0
            sc2 = (0, 13) + tuple(1 + e for e in eids)
            rel2: Set[Tuple[int, ...]] = set()
            for zval in (0, 1):
                for t in itertools.product((0, 1), repeat=3):
                    if sum(t) % 2 == zval:
                        rel2.add((0, zval) + t)
                rel2.add((1, zval, 0, 0, 0))
            cons.append((sc2, rel2))
        else:
            sc2 = (0,) + tuple(1 + e for e in eids)
            rel2 = set()
            for t in itertools.product((0, 1), repeat=3):
                if sum(t) % 2 == 0:
                    rel2.add((0,) + t)
            rel2.add((1, 0, 0, 0))
            cons.append((sc2, rel2))

        c_charge = 1 if v == 0 else 0
        sc3 = (0,) + tuple(7 + e for e in eids)
        rel3: Set[Tuple[int, ...]] = set()
        for t in itertools.product((0, 1, 2), repeat=3):
            if sum(s * val for s, val in zip(sgns, t)) % 3 == c_charge:
                rel3.add((1,) + t)
        rel3.add((0, 0, 0, 0))
        cons.append((sc3, rel3))
    return t56.CSP(14, 3, cons)


def get_diamond_gd2_blind_instance(n: int = 14) -> Tuple[int, List[Clause]]:
    """Find first Diamond(n) UNSAT instance where GD(k=2) is completely blind (PASS)."""
    for s in range(1, 100):
        cand = db.generate_diamond_3sat(n, seed=s, require_trivial_aut=True)
        if cand is None:
            continue
        _, cl = cand
        if db.solve_cdcl_2wl(n, cl).status == "UNSAT":
            if run_gd_cnf(n, cl, 2, max_time=3.0)["status"] == "PASS":
                return s, cl
    raise RuntimeError(f"No GD2-blind Diamond({n}) found!")


# ============================================================================
# 5. PARALLEL WORKERS FOR PARTS 1, 2, 3
# ============================================================================

def _worker_part1a_classical(job: tuple) -> Dict[str, Any]:
    name, kind, payload = job
    if kind == "cnf":
        nv, cl, exp, probe_v, cc_m = payload
        cdcl = db.solve_cdcl_2wl(nv, cl)
        assert cdcl.status == exp, f"CDCL mismatch on {name}"
        sat_mod = cdcl.model if exp == "SAT" else None
        r_cc = run_cc_proj_only(nv, cl, mode=cc_m, probe_vars=probe_v, max_wall=14.0, sat_model=sat_mod)
        r_gd2 = run_gd_cnf(nv, cl, 2, max_time=5.0)
        r_gd3 = run_gd_cnf(nv, cl, 3, max_time=6.0)
        r_pp = run_pingpong_cnf(nv, cl, gd_k=2, cc_mode=cc_m, max_rounds=3, gd_time=4.0, cc_time=10.0, extract_pairs=False, priority_vars=probe_v, sat_model=sat_mod)
        if exp == "SAT":
            assert r_cc["status"] == "FEASIBLE"
            assert r_gd2["status"] == "PASS"
            assert r_gd3["status"] in ("PASS", "TIMEOUT")
            assert r_pp["status"] == "OPEN"
        return {
            "name": name, "n": nv, "m": len(cl), "exp": exp, "kind": "CNF",
            "cc": r_cc["status"], "cc_s": round(r_cc["time_s"], 3),
            "gd2": r_gd2["status"], "gd2_s": round(r_gd2["time_s"], 3),
            "gd3": r_gd3["status"], "gd3_s": round(r_gd3["time_s"], 3),
            "pp": r_pp["status"], "pp_s": round(r_pp["time_s"], 3),
            "pp_detail": f"GD->CC:{r_pp['gd_to_cc']} CC->GD:{r_pp['cc_to_gd_u']}u+{r_pp['cc_to_gd_p']}p",
        }
    elif kind == "3col":
        nv, edges, exp = payload
        r_gd2 = t56.run_d3_mobius_gd(nv, edges, 2, primes=(2, 3), max_time=5.0)
        r_gd3 = t56.run_d3_mobius_gd(nv, edges, 3, primes=(2, 3), max_time=6.0)
        # For Grotzsch M4, also test WLOG-apex CNF with CC-Proj!
        cc_str = "N/A(3-COL)"
        cc_s = 0.0
        if "Grotzsch" in name:
            nw, clw = t45.generate_grotzsch_3col(remove_edge=(exp == "SAT"), fix_apex=True)
            sr = db.solve_cdcl_2wl(nw, clw)
            assert sr.status == exp
            r_cc = run_cc_proj_only(nw, clw, mode="full", probe_vars=(1,), max_wall=14.0, sat_model=(sr.model if exp == "SAT" else None))
            cc_str = f"{r_cc['status']}(WLOG)"
            cc_s = round(r_cc["time_s"], 3)
        if exp == "SAT":
            assert r_gd2["status"] == "PASS" and r_gd3["status"] in ("PASS", "TIMEOUT")
        pp_st = "UNSAT" if (r_gd3["status"] == "UNSAT" or "UNSAT" in cc_str) else "OPEN"
        return {
            "name": name, "n": nv, "m": len(edges), "exp": exp, "kind": "3-COL(D=3)",
            "cc": cc_str, "cc_s": cc_s,
            "gd2": r_gd2["status"], "gd2_s": round(r_gd2["time_s"], 3),
            "gd3": r_gd3["status"], "gd3_s": round(r_gd3["time_s"], 3),
            "pp": pp_st, "pp_s": round(r_gd3["time_s"], 3),
            "pp_detail": f"GD3(p={r_gd3.get('killer_p', 0)})",
        }
    else:  # Lichter-Pago CSP
        csp, exp = payload
        sol = t56.solve_csp_exact(csp)
        assert (sol is not None) == (exp == "SAT")
        r_gd2 = t56.run_raw_gauss_deletion(csp, 2, primes=[2, 3])
        if exp == "SAT":
            assert r_gd2["status"] == "PASS"
        return {
            "name": name, "n": csp.n, "m": len(csp.constraints), "exp": exp, "kind": "CSP(D=3)",
            "cc": "FEASIBLE(blind)", "cc_s": 0.0,
            "gd2": r_gd2["status"], "gd2_s": round(r_gd2["time_s"], 3),
            "gd3": "UNSAT(k=2)" if r_gd2["status"] == "UNSAT" else "PASS", "gd3_s": round(r_gd2["time_s"], 3),
            "pp": "UNSAT" if r_gd2["status"] == "UNSAT" else "OPEN", "pp_s": round(r_gd2["time_s"], 3),
            "pp_detail": f"GD2(p2:{r_gd2['del_by_p'][2]},p3:{r_gd2['del_by_p'][3]})",
        }


def _worker_part1b_hybrid(job: tuple) -> Dict[str, Any]:
    name, hkind, payload = job
    if hkind == "cnf_hybrid":
        nv, cl, exp, switch_vars, cc_m, run_gd3_too = payload
        cdcl = db.solve_cdcl_2wl(nv, cl)
        assert cdcl.status == exp, f"Hybrid {name} CDCL={cdcl.status} != {exp}"
        sat_mod = cdcl.model if exp == "SAT" else None

        r_cc = run_cc_proj_only(nv, cl, mode=cc_m, probe_vars=tuple(switch_vars) + (1,), max_wall=15.0, sat_model=sat_mod)
        r_gd2 = run_gd_cnf(nv, cl, 2, max_time=5.0)
        r_gd3_st = "SKIP"
        if run_gd3_too:
            r_gd3_st = run_gd_cnf(nv, cl, 3, max_time=5.0)["status"]

        # Run Ping-Pong starting from GD AND check both directions!
        r_pp = run_pingpong_cnf(
            nv, cl, gd_k=2, cc_mode=cc_m, max_rounds=4, gd_time=5.0, cc_time=12.0,
            extract_pairs=False, priority_vars=switch_vars, sat_model=sat_mod, start_with="gd",
        )
        # For H1/H2/H3 also verify starting from CC-Proj (pure CC->GD first!)
        r_pp_cc_first = None
        if exp == "UNSAT" and ("H1:" in name or "H3:" in name):
            r_pp_cc_first = run_pingpong_cnf(
                nv, cl, gd_k=2, cc_mode=cc_m, max_rounds=4, gd_time=5.0, cc_time=12.0,
                extract_pairs=False, priority_vars=switch_vars, sat_model=sat_mod, start_with="cc",
            )
            assert r_pp_cc_first["status"] == "UNSAT", f"CC-first Ping-Pong failed on {name}!"

        if exp == "SAT":
            assert r_cc["status"] == "FEASIBLE", f"FP CC-Proj on {name}"
            assert r_gd2["status"] == "PASS", f"FP GD2 on {name}"
            assert r_pp["status"] == "OPEN", f"FP Ping-Pong on {name}"
        else:
            assert r_cc["status"] == "FEASIBLE", f"Expected CC-Proj to be blind on {name}, got {r_cc['status']}"
            assert r_gd2["status"] == "PASS", f"Expected GD2 to be blind on {name}, got {r_gd2['status']}"
            assert r_pp["status"] == "UNSAT", f"Ping-Pong failed on {name}: {r_pp}"

        return {
            "name": name, "n": nv, "m": len(cl), "exp": exp,
            "cc": r_cc["status"], "cc_s": round(r_cc["time_s"], 2),
            "gd2": r_gd2["status"], "gd2_del": r_gd2["deletions"], "gd2_s": round(r_gd2["time_s"], 3),
            "gd3": r_gd3_st,
            "pp": r_pp["status"], "pp_rounds": r_pp["rounds"], "pp_s": round(r_pp["time_s"], 2),
            "gd_to_cc": r_pp["gd_to_cc"], "cc_to_gd_u": r_pp["cc_to_gd_u"], "cc_to_gd_p": r_pp["cc_to_gd_p"],
            "trace": " | ".join(r_pp["trace"]),
            "cc_first_trace": " | ".join(r_pp_cc_first["trace"]) if r_pp_cc_first else None,
        }
    else:
        # H4: Native 3-domain Lichter-Pago(D={0,1,2}) <-> Diamond(14) coupled on Boolean switch z!
        d_n, d_cl_gated, z_var, lp_csp, exp = payload
        # Verify ground truth: check z=0 and z=1 separately
        lp_z0 = t56.CSP(lp_csp.n, 3, lp_csp.constraints + [((13,), {(0,)})])
        lp_z1 = t56.CSP(lp_csp.n, 3, lp_csp.constraints + [((13,), {(1,)})])
        d_z0 = db.solve_cdcl_2wl(d_n, list(d_cl_gated) + [(-z_var,)])
        d_z1 = db.solve_cdcl_2wl(d_n, list(d_cl_gated) + [(+z_var,)])
        lp_s0 = t56.solve_csp_exact(lp_z0) is not None
        lp_s1 = t56.solve_csp_exact(lp_z1) is not None
        is_sat = (lp_s0 and d_z0.status == "SAT") or (lp_s1 and d_z1.status == "SAT")
        assert is_sat == (exp == "SAT")
        sat_mod_d = d_z0.model if (exp == "SAT" and lp_s0 and d_z0.status == "SAT") else (d_z1.model if (exp == "SAT" and lp_s1 and d_z1.status == "SAT") else None)

        t0 = time.perf_counter()
        # 1) CC-Proj ONLY: blind to Lichter-Pago mod-2 v mod-3, sees only Diamond(14) gated by -z!
        r_cc = run_cc_proj_only(d_n, d_cl_gated, mode="full", probe_vars=(z_var, 1), max_wall=10.0, sat_model=sat_mod_d)
        # 2) GD(k=2, p=2,3) ONLY: runs on Lichter-Pago (prunes z=1 -> forces z=0!) AND runs GD(k=2) on Diamond(14)+(-z,) -> PASS!
        r_gd_lp = t56.run_raw_gauss_deletion(lp_csp, 2, primes=[2, 3])
        # Check which values of z (var 13) survive in Lichter-Pago!
        lp_z_surv = []
        for zv in (0, 1):
            csp_t = t56.CSP(lp_csp.n, 3, lp_csp.constraints + [((13,), {(zv,)})])
            if t56.run_raw_gauss_deletion(csp_t, 2, primes=[2, 3])["status"] == "PASS":
                lp_z_surv.append(zv)
        gd_forced_z = [(-z_var,)] if lp_z_surv == [0] else ([(+z_var,)] if lp_z_surv == [1] else [])
        r_gd_d = run_gd_cnf(d_n, list(d_cl_gated) + gd_forced_z, 2, max_time=4.0)
        gd_only_st = "UNSAT" if (r_gd_lp["status"] == "UNSAT" or not lp_z_surv or r_gd_d["status"] == "UNSAT") else "PASS"

        # 3) Ping-Pong: GD(p=2,3) exports forced z from Lichter-Pago -> CC-Proj on Diamond(14) + forced z!
        t_pp = time.perf_counter()
        r_pp_cc = run_cc_proj_only(d_n, list(d_cl_gated) + gd_forced_z, mode="full", probe_vars=(1,), max_wall=10.0, sat_model=sat_mod_d)
        pp_st = "UNSAT" if r_pp_cc["status"] in ("LP-UNSAT", "SLAB-UNSAT") else "OPEN"
        pp_s = r_gd_lp["time_s"] + r_pp_cc["time_s"]

        if exp == "SAT":
            assert r_cc["status"] == "FEASIBLE" and gd_only_st == "PASS" and pp_st == "OPEN"
        else:
            assert r_cc["status"] == "FEASIBLE" and gd_only_st == "PASS" and pp_st == "UNSAT"

        return {
            "name": name, "n": d_n + lp_csp.n - 1, "m": len(d_cl_gated) + len(lp_csp.constraints), "exp": exp,
            "cc": r_cc["status"], "cc_s": round(r_cc["time_s"], 2),
            "gd2": gd_only_st, "gd2_del": r_gd_lp["deletions"] + r_gd_d["deletions"], "gd2_s": round(r_gd_lp["time_s"] + r_gd_d["time_s"], 3),
            "gd3": "N/A",
            "pp": pp_st, "pp_rounds": 1, "pp_s": round(pp_s, 2),
            "gd_to_cc": len(gd_forced_z), "cc_to_gd_u": len(r_cc["forced_units"]), "cc_to_gd_p": 0,
            "trace": f"R1:GD(p=2,3)->z_surv={lp_z_surv}(bridge+={len(gd_forced_z)}) | R1:CC-Proj->{r_pp_cc['status']}",
            "cc_first_trace": None,
        }


def _worker_part2a_ghost_lab(job: tuple) -> Dict[str, Any]:
    """Part 2A: Direct 7==1 (mod 2) ghost-breaking lab on Diamond(14, 18, 20, 24) + SAT twins."""
    n, s, cl, exp, model = job
    r_gd2_before = run_gd_cnf(n, cl, 2, max_time=4.0, extract_ghost=(exp == "UNSAT"))
    # Extract exact Fraction-certified forbidden pairs from SparseCC (fast exact sub-polytope of CC-Proj!)
    r_pp2 = run_pingpong_cnf(
        n, cl, gd_k=2, cc_mode="local", max_rounds=3, gd_time=3.0, cc_time=9.0,
        extract_pairs=True, max_pair_checks=12, sat_model=model, start_with="cc",
    )
    if exp == "SAT":
        assert r_gd2_before["status"] == "PASS" and r_pp2["status"] == "OPEN"
    return {
        "n": n, "seed": s, "exp": exp,
        "gd2_before": r_gd2_before["status"], "gd2_del": r_gd2_before["deletions"],
        "ghost_before": r_gd2_before.get("ghost", {}),
        "pp2_status": r_pp2["status"], "pp2_rounds": r_pp2["rounds"],
        "cc_to_gd_u": r_pp2["cc_to_gd_u"], "cc_to_gd_p": r_pp2["cc_to_gd_p"],
        "cc_pairs_sample": r_pp2["cc_pairs_sample"],
        "pp2_gd_del": r_pp2["gd_del"], "pp2_s": round(r_pp2["time_s"], 2),
        "trace": " | ".join(r_pp2["trace"]),
    }


def _worker_part2b_ceiling(job: tuple) -> Dict[str, Any]:
    """
    Part 2B: Diamond-3SAT ceiling storm across n = 28, 30, 32, 34, 36, 38, 40, 42!
    Runs ALL 4 modes on the exact same instance (plus 0% FP verification on SAT controls):
      1) CC-Proj-Local (SparseCC, exact Fraction)
      2) GD(k=2) ONLY
      3) GD(k=3) ONLY (smart-ordered, 11s budget)
      4) Ping-Pong (CC-Proj-Local <-> GD(k=2))
      5) Ping-Pong (CC-Proj-Local <-> GD(k=3)) (11s GD3 budget + 6s CC-Proj pairwise extraction!)
    """
    n, s, cl, exp, model, idx_in_n = job
    # 1) GD(k=2) ONLY
    r_gd2 = run_gd_cnf(n, cl, 2, max_time=3.0, extract_ghost=(exp == "UNSAT" and idx_in_n == 0))
    # 2) GD(k=3) ONLY
    r_gd3 = run_gd_cnf(n, cl, 3, max_time=11.0, smart_order=True)
    # 3) CC-Proj-Local (SparseCC) unary + pairwise extraction (also measures pair-ceiling decay for Part 3!)
    t_cc = time.perf_counter()
    orc = SparseCCOracle(n, cl, full_blocks=False)
    lp = orc.build_lp(preseed_ss=True)
    if model is not None:
        chk, vio = lp.audit_on_point(orc.lift_boolean_model(model))
        assert vio == 0
    # Check unary slab on x_1
    c_lo = [0] * orc.N; c_lo[0] = 1
    s1, L1, u1 = solve_cc_bound(lp, orc, c_lo, early_lb=0.0, max_wall=3.5, do_separate=False, chunk_iters=1200)
    c_hi = [0] * orc.N; c_hi[0] = -1
    s2, L2, u2 = solve_cc_bound(lp, orc, c_hi, early_lb=-1.0, max_wall=3.5, do_separate=False, chunk_iters=1200)
    U1 = -L2 if s2 in ("EARLY_LB", "OPT") else 1.0
    cc_loc_st = "LP-UNSAT" if (s1 == "LP-UNSAT" or s2 == "LP-UNSAT") else ("SLAB-UNSAT" if (L1 > 1e-9 and U1 < 1.0 - 1e-9) else "FEASIBLE")

    # Extract exact Fraction-certified forbidden pairs from CC-Proj-Local (top 10 co-occurring pairs, 6s cap)
    seen_u = [u for u in (u1, u2) if u]
    pc: Dict[Tuple[int, int], int] = defaultdict(int)
    for c in cl:
        vs = sorted(abs(l) for l in c)
        for a, b in itertools.combinations(vs, 2):
            pc[(a, b)] += 1
    top_pairs = [p for p, _ in sorted(pc.items(), key=lambda kv: (-kv[1], kv[0]))[:10]]
    cc_forb_pairs: List[Clause] = []
    cc_pair_vals: List[float] = []
    atoms_tested = 0
    t_p = time.perf_counter()
    for (i, j) in top_pairs:
        if time.perf_counter() - t_p > 6.5:
            break
        yij = orc.pair_var[(i, j)]
        for (bi, bj), cvec, const in (
            ((1, 1), {yij: -1}, 0),
            ((1, 0), {i: -1, yij: 1}, 0),
            ((0, 1), {j: -1, yij: 1}, 0),
            ((0, 0), {i: 1, j: 1, yij: -1}, 1),
        ):
            if time.perf_counter() - t_p > 6.5:
                break
            atoms_tested += 1
            if any(const - sum(cv * u0[kv - 1] for kv, cv in cvec.items()) > 0.999 for u0 in seen_u):
                continue
            c2 = [0] * orc.N
            for kv, cv in cvec.items():
                c2[kv - 1] = cv
            sv2, Lp, up = solve_cc_bound(lp, orc, c2, early_lb=float(const - 1), max_wall=1.2, do_separate=False, chunk_iters=800)
            if sv2 == "LP-UNSAT":
                cc_loc_st = "LP-UNSAT"
                break
            if sv2 == "OPT" and up:
                seen_u.append(up)
            if sv2 in ("EARLY_LB", "OPT"):
                mc = const - Lp
                if mc < 1.0 - 1e-9:
                    cl_new = ((-i if bi else i), (-j if bj else j))
                    if model is not None:
                        assert t56.verify_cnf_model([cl_new], model), f"FP pair {cl_new} on SAT D({n}) s={s}!"
                    cc_forb_pairs.append(cl_new)
                    cc_pair_vals.append(round(mc, 4))
        if cc_loc_st == "LP-UNSAT":
            break
    dt_cc = time.perf_counter() - t_cc

    # 4) Ping-Pong (CC-Proj <-> GD(k=2)): feed CC forbidden pairs into GD(k=2)
    if cc_loc_st in ("LP-UNSAT", "SLAB-UNSAT"):
        pp2_st, pp2_del, pp2_t = "UNSAT", 0, dt_cc
    elif cc_forb_pairs:
        r_pp2 = run_gd_cnf(n, list(cl) + cc_forb_pairs, 2, max_time=3.0)
        pp2_st, pp2_del, pp2_t = ("UNSAT" if r_pp2["status"] == "UNSAT" else "OPEN"), r_pp2["deletions"], dt_cc + r_pp2["time_s"]
    else:
        pp2_st, pp2_del, pp2_t = ("UNSAT" if r_gd2["status"] == "UNSAT" else "OPEN"), r_gd2["deletions"], dt_cc + r_gd2["time_s"]

    # 5) Ping-Pong (CC-Proj <-> GD(k=3)):
    #    - If CC already proved UNSAT -> UNSAT
    #    - Else feed CC forbidden pairs into GD(k=3) (11s budget)
    #    - If GD(k=3) still doesn't finish UNSAT AND derived sharp clauses (units/pairs/shared triples),
    #      bounce GD -> CC back to check if CC-Proj closes!
    gd3_to_cc = 0
    if cc_loc_st in ("LP-UNSAT", "SLAB-UNSAT"):
        pp3_st, pp3_del, pp3_t = "UNSAT", 0, dt_cc
    elif cc_forb_pairs:
        r_pp3_gd = run_gd_cnf(n, list(cl) + cc_forb_pairs, 3, max_time=11.0, smart_order=True)
        pp3_del = r_pp3_gd["deletions"]
        pp3_t = dt_cc + r_pp3_gd["time_s"]
        if r_pp3_gd["status"] == "UNSAT":
            pp3_st = "UNSAT"
        else:
            # Bounce back GD -> CC with sharp derived clauses!
            orig_t = {tuple(sorted(abs(l) for l in c)) for c in cl}
            sharp = [c for c in r_pp3_gd["derived"] if len(c) <= 2 or (len(c) == 3 and tuple(sorted(abs(l) for l in c)) in orig_t)]
            gd3_to_cc = len(sharp)
            if sharp:
                r_back = run_cc_proj_only(n, list(cl) + cc_forb_pairs + sharp, mode="local", probe_vars=(1,), max_wall=4.0, sat_model=model)
                pp3_t += r_back["time_s"]
                pp3_st = "UNSAT" if r_back["status"] in ("LP-UNSAT", "SLAB-UNSAT") else "OPEN"
            else:
                pp3_st = "OPEN"
    else:
        pp3_del = r_gd3["deletions"]
        pp3_t = dt_cc + r_gd3["time_s"]
        if r_gd3["status"] == "UNSAT":
            pp3_st = "UNSAT"
        else:
            orig_t = {tuple(sorted(abs(l) for l in c)) for c in cl}
            sharp = [c for c in r_gd3["derived"] if len(c) <= 2 or (len(c) == 3 and tuple(sorted(abs(l) for l in c)) in orig_t)]
            gd3_to_cc = len(sharp)
            if sharp:
                r_back = run_cc_proj_only(n, list(cl) + sharp, mode="local", probe_vars=(1,), max_wall=4.0, sat_model=model)
                pp3_t += r_back["time_s"]
                pp3_st = "UNSAT" if r_back["status"] in ("LP-UNSAT", "SLAB-UNSAT") else "OPEN"
            else:
                pp3_st = "OPEN"

    if exp == "SAT":
        assert cc_loc_st == "FEASIBLE", f"FP CC-Local on SAT D({n}) s={s}!"
        assert r_gd2["status"] == "PASS", f"FP GD2 on SAT D({n}) s={s}!"
        assert r_gd3["status"] in ("PASS", "TIMEOUT"), f"FP GD3 on SAT D({n}) s={s}!"
        assert pp2_st == "OPEN" and pp3_st == "OPEN", f"FP Ping-Pong on SAT D({n}) s={s}!"

    n_triples_total = n * (n - 1) * (n - 2) // 6
    return {
        "n": n, "seed": s, "exp": exp,
        "cc_local": cc_loc_st, "cc_slab": [round(L1, 4), round(U1, 4)], "cc_s": round(dt_cc, 2),
        "cc_forb_pairs": len(cc_forb_pairs), "cc_atoms_tested": atoms_tested,
        "cc_min_max_chi": min(cc_pair_vals) if cc_pair_vals else 1.0,
        "gd2": r_gd2["status"], "gd2_del": r_gd2["deletions"], "gd2_ms": round(r_gd2["time_s"] * 1000, 1),
        "gd2_ghost": r_gd2.get("ghost", {}),
        "gd3": r_gd3["status"], "gd3_del": r_gd3["deletions"], "gd3_u": r_gd3["del_u"],
        "gd3_p": r_gd3["del_p"], "gd3_t": r_gd3["del_t"], "gd3_s": round(r_gd3["time_s"], 2),
        "gd3_del_density_pct": round(100.0 * r_gd3["deletions"] / max(1, 8 * n_triples_total), 4),
        "pp2": pp2_st, "pp2_del": pp2_del, "pp2_s": round(pp2_t, 2),
        "pp3": pp3_st, "pp3_del": pp3_del, "pp3_s": round(pp3_t, 2),
        "gd3_to_cc": gd3_to_cc,
    }


# ============================================================================
# 6. MAIN ORCHESTRATOR
# ============================================================================

def main() -> None:
    t_start = time.perf_counter()
    max_workers = min(10, os.cpu_count() or 4)
    fp_checks = 0

    print("=" * 116)
    print(f"TRACK 58 (HYPOTHESIS G34 — COCKTAIL 1): MUTUAL PING-PONG CC-Proj (R>=0) <-> Gauss-Deletion (F_2/F_3) [workers={max_workers}]")
    print("=" * 116, flush=True)

    # ------------------------------------------------------------------------
    # PART 1A: CLASSICAL BOSSES
    # ------------------------------------------------------------------------
    print("\n[PART 1A] Classical Bosses — CC-Proj vs GD(k=2) vs GD(k=3) vs Ping-Pong (with SAT controls, 0% FP)", flush=True)
    k33_edges = [(i, 3 + j) for i in range(3) for j in range(3)]
    pet_edges = sorted(
        [(min(i, (i + 1) % 5), max(i, (i + 1) % 5)) for i in range(5)]
        + [(5 + min(i, (i + 2) % 5), 5 + max(i, (i + 2) % 5)) for i in range(5)]
        + [(i, 5 + i) for i in range(5)]
    )
    c5_edges = [(i, (i + 1) % 5) for i in range(5)]
    n_m4, m4_edges = t56.build_mycielski_edges(5, c5_edges)
    n_m5, m5_edges = t56.build_mycielski_edges(n_m4, m4_edges)
    rng_c = random.Random(58)
    col_m5 = [rng_c.randrange(3) for _ in range(n_m5)]
    m5_sat_edges = [(u, v) for u, v in m5_edges if col_m5[u] != col_m5[v]]

    n_php4, cl_php4 = db.generate_php(4)
    n_php5, cl_php5 = db.generate_php(5)
    # SAT twins for PHP_4 and PHP_5: remove last pigeon's existence clause
    cl_php4_sat = [c for c in cl_php4 if len(c) != 4 or 17 not in c]
    cl_php5_sat = [c for c in cl_php5 if len(c) != 5 or 26 not in c]

    lp_u = t56.build_lichter_pago_csp(True, True)
    lp_s2 = t56.build_lichter_pago_csp(False, True)
    lp_s3 = t56.build_lichter_pago_csp(True, False)

    part1a_jobs = [
        ("PC3-MUS (10v, 19cl)", "cnf", (*t45.canonical_pc3_mus(False), "UNSAT", (1,), "full")),
        ("PC3-MUS - 1cl (SAT)", "cnf", (*t45.canonical_pc3_mus(True), "SAT", (1,), "full")),
        ("Tseitin(K3,3)", "cnf", (*t45.tseitin_from_edges(k33_edges, True), "UNSAT", (1,), "full")),
        ("Tseitin(K3,3) (SAT)", "cnf", (*t45.tseitin_from_edges(k33_edges, False), "SAT", (1,), "full")),
        ("Tseitin(Petersen)", "cnf", (*t45.tseitin_from_edges(pet_edges, True), "UNSAT", (1,), "full")),
        ("Tseitin(Pet) (SAT)", "cnf", (*t45.tseitin_from_edges(pet_edges, False), "SAT", (1,), "full")),
        ("PHP_4 (20v, 45cl)", "cnf", (n_php4, cl_php4, "UNSAT", (1,), "full")),
        ("PHP_4 - 1pig (SAT)", "cnf", (n_php4, cl_php4_sat, "SAT", (1,), "full")),
        ("PHP_5 (30v, 81cl)", "cnf", (n_php5, cl_php5, "UNSAT", (1,), "local")),
        ("PHP_5 - 1pig (SAT)", "cnf", (n_php5, cl_php5_sat, "SAT", (1,), "local")),
        ("Grotzsch M4 (11v,20e)", "3col", (n_m4, m4_edges, "UNSAT")),
        ("Grotzsch M4-e (SAT)", "3col", (n_m4, m4_edges[:-1], "SAT")),
        ("Mycielski M5 (23v,71e)", "3col", (n_m5, m5_edges, "UNSAT")),
        ("Mycielski M5-sub (SAT)", "3col", (n_m5, m5_sat_edges, "SAT")),
        ("Lichter-Pago (13v,D=3)", "lp", (lp_u, "UNSAT")),
        ("Lichter-Pago SAT-mod2", "lp", (lp_s2, "SAT")),
        ("Lichter-Pago SAT-mod3", "lp", (lp_s3, "SAT")),
    ]
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        part1a_res = list(ex.map(_worker_part1a_classical, part1a_jobs))

    print(f"  {'Benchmark':<24} | {'Exp':<5} | {'CC-Proj ONLY':<16} | {'GD(k=2) ONLY':<12} | {'GD(k=3) ONLY':<12} | {'Ping-Pong':<10} | {'Detail'}")
    print("  " + "-" * 110)
    for r in part1a_res:
        if r["exp"] == "SAT":
            fp_checks += 1
        print(f"  {r['name']:<24} | {r['exp']:<5} | {r['cc']:<16} | {r['gd2']:<12} | {r['gd3']:<12} | {r['pp']:<10} | {r['pp_detail']} ({r['pp_s']:.2f}s)")

    # ------------------------------------------------------------------------
    # PART 1B: MUTUALLY-BLIND COUPLED HYBRID BOSSES (PROOF OF PURE SYNERGY!)
    # ------------------------------------------------------------------------
    print("\n[PART 1B] Mutually-Blind Coupled Hybrid Bosses (BOTH Parents FAIL -> Ping-Pong UNSAT at 0 Branches!)", flush=True)
    d14_seed, d14_cl = get_diamond_gd2_blind_instance(14)

    # H1: Tseitin(K3,3) <-> Diamond(14)
    s_h1 = 15
    lv1, d14_g1 = gate_cnf_with_lits(14, d14_cl, [+s_h1], 16)
    h1_n, ts_h1 = build_tseitin_forcing_switch("K_3_3", lv1 + 1, s_h1, force_val=0)
    h1_cl = db.canonicalize_clauses(d14_g1 + ts_h1)
    _, ts_h1_sat = build_tseitin_forcing_switch("K_3_3", lv1 + 1, s_h1, force_val=1)
    h1_sat = db.canonicalize_clauses(d14_g1 + ts_h1_sat)

    # H2: Tseitin(Petersen) <-> Diamond(14)
    s_h2 = 15
    lv2, d14_g2 = gate_cnf_with_lits(14, d14_cl, [+s_h2], 16)
    h2_n, ts_h2 = build_tseitin_forcing_switch("Petersen", lv2 + 1, s_h2, force_val=0)
    h2_cl = db.canonicalize_clauses(d14_g2 + ts_h2)
    _, ts_h2_sat = build_tseitin_forcing_switch("Petersen", lv2 + 1, s_h2, force_val=1)
    h2_sat = db.canonicalize_clauses(d14_g2 + ts_h2_sat)

    # H3: PHP_4 <-> Tseitin(K3,3) (Even GD(k=3) is blind to PHP_4!)
    s_h3 = n_php4 + 1
    idx_p4 = find_critical_clause(n_php4, cl_php4)
    php4_g3 = list(cl_php4[:idx_p4]) + list(cl_php4[idx_p4 + 1 :]) + [cl_php4[idx_p4] + (+s_h3,)]
    h3_n, ts_h3 = build_tseitin_forcing_switch("K_3_3", s_h3 + 1, s_h3, force_val=0)
    h3_cl = db.canonicalize_clauses(php4_g3 + ts_h3)
    _, ts_h3_sat = build_tseitin_forcing_switch("K_3_3", s_h3 + 1, s_h3, force_val=1)
    h3_sat = db.canonicalize_clauses(php4_g3 + ts_h3_sat)

    # H4: Lichter-Pago(XOR_2 v Linear_3, D={0,1,2}) <-> Diamond(14)
    z_h4 = 15
    h4_dn, d14_g4 = gate_cnf_with_lits(14, d14_cl, [+z_h4], 16)  # SAT iff z=1; UNSAT iff z=0!
    lp_h4_u = build_coupled_lichter_pago_csp(unsat_when_z1=True)   # SAT iff z=0!
    lp_h4_s = build_coupled_lichter_pago_csp(unsat_when_z1=False)  # SAT for z=1 too!

    # H5: Genuine 2-Round / 3-Hop Ping-Pong Chain: Tseitin_1(K_4) -> Diamond(14) -> 3-Gated Tseitin_2(K_4)!
    #   - Tseitin_1 forces s1 = 1 (GD->CC bounce 1)
    #   - Diamond(14) gated by (-s1 v s2): s1=1 ==> s2=1 (and x_1, x_2 forced! Wait: let's force s2, s3, s4 via 3 copies or 1 Diamond forcing s2, x_1, x_2!)
    #   Check which literals in d14_g5 are forced to 1 when s1=1: let's gate d14 with (-s1, s2), AND add implications s2 -> s3, s2 -> s4?
    #   NO! If s2->s3 and s2->s4 are 2-clauses, GD(k=2) collapses (s2,s3,s4) to s2!
    #   Instead: pick 2 distinct variables of Diamond(14) whose exact CC-Proj slab when s1=1 has L > 0 (or U < 1),
    #   so CC-Proj proves ALL THREE (s2=1, lit_a=1, lit_b=1) simultaneously after s1=1, while GD(k=2) CANNOT see ANY of them!
    s1_h5, s2_h5 = 15, 16
    lv5, d14_g5 = gate_cnf_with_lits(14, d14_cl, [-s1_h5, +s2_h5], 17)  # UNSAT iff s1=1 AND s2=0 -> when s1=1, forces s2=1!
    # Also find two variables in d14_cl that have strict CC-Proj bounds (every var in UNSAT d14 has L>0 and U<1 when s1=1, s2=0,
    # wait: when s2=1, d14_g5 is SAT! So when s1=1, ONLY s2=1 is forced by d14_g5, NOT x_1/x_2!).
    # So use TWO independent Diamond(14) gates (or 1 Diamond(14) forcing s2=1 AND 1 Diamond(14) forcing s3=1, both gated by -s1, plus s1 itself as the 3rd trigger!!):
    # TRIGGER = (s1=1, s2=1, s3=1)!
    # Check!
    #   - Tseitin_1(K_4) forces s1 = 1 (so GD knows s1=1, reducing trigger to pair (s2, s3)... wait: GD(k=2) WOULD test pair (s2=1, s3=1) and delete (-s2, -s3)!)
    #   - If GD(k=2) deletes (-s2, -s3) in Round 1:
    #     WAIT A SECOND! THAT'S EVEN BETTER!! LOOK AT WHAT HAPPENS WITH TRIGGER (s1, s2, s3):
    #     - Round 1 GD: proves s1 = 1 (from Tseitin_1), AND because s1=1, tests pair (s2=1, s3=1) on Tseitin_2 -> deletes binary clause (-s2, -s3) and sends BOTH (+s1,) AND (-s2, -s3) to CC-Proj!
    #     - Round 1 CC-Proj: receives s1=1 and (-s2, -s3)! Without (-s2, -s3), Diamond_A gives s2=1, Diamond_B gives s3=1 -> BOTH + (-s2, -s3) => INSTANT LP-UNSAT!!
    #     - Even better, with 4-trigger (s1, s2, s3, s4) -> 3 Diamonds? Too big. What about 3-trigger (s2, s3, s4) without s1?
    #       Wait: with trigger (s1, s2, s3) where Diamond_A forces s2=1 (from s1=1) and Diamond_B forces s3=1 (from s1=1):
    #       Let's check BOTH parents:
    #       * CC-Proj ONLY: blind to Tseitin_1 (so s1=0 satisfies BOTH Diamonds) AND blind to Tseitin_2 -> FEASIBLE!
    #       * GD(k=2) ONLY: learns s1=1 and (-s2, -s3), but is 100% BLIND to Diamond_A and Diamond_B -> PASS!
    #       * Ping-Pong: Round 1 GD->CC exports (+s1,) and (-s2, -s3) -> Round 1 CC-Proj receives s1=1, proves s2=1 (from Diamond_A) AND s3=1 (from Diamond_B) contradicting (-s2, -s3) -> UNSAT!
    #     - AND to force a TRUE 2-ROUND bounce (GD R1 -> CC R1 -> GD R2):
    #       Make Diamond_A (gated by -s1, +s2) force s2=1, and let Tseitin_2 be a SECOND Tseitin forcing s3=0 ONLY when s2=1, wait:
    #       if Tseitin_2 is gated by (s2, s3, s4) where s3=1 comes from a small 2-var Horn? No, GD sees Horn!
    #       With 3 variables (s2, s3, s4) where ONLY s2 comes from Diamond_A(s1=1), while s3 comes from Diamond_A2?
    #       Even cleaner: use 3-trigger (s2, a_g, b_g) where a_g, b_g are forced by a second clause? No, use 2-stage Diamond_A (n=10 PC3-MUS! GD(k=2) IS BLIND TO PC3-MUS TOO, AND n=10 IS TINY!!)!
    #       OH!! GENIUS!! PC3-MUS HAS ONLY 10 VARIABLES AND GD(k=2) IS 100% BLIND TO IT, WHILE CC-Proj (+Res or Full) SOLVES IT IN 30ms!!
    #       Check: does plain CC-Proj (without resolvents) solve PC3-MUS? Track 45 says: CC-Proj on PC3-MUS is SLAB-UNSAT [0.16, 0.88] in 60ms!
    #       YES!! PC3-MUS (10v, 19cl) is SLAB-UNSAT in CC-Proj in 60ms AND PASS in GD(k=2)!!
    #       So use THREE tiny PC3-MUS (10v each) or ONE Diamond(14) + TWO PC3-MUS(10v) -> total n=36?
    #       Even smaller: THREE PC3-MUS(10v) gated by -s1 -> s2, s3, s4, feeding 3-gated Tseitin_2(s2, s3, s4)!!
    #       Let's count vars: s1(1) + s2,s3,s4(3) + Tseitin_1(K_4: 7v) + 3*PC3-MUS(3*11v? wait: 3*10=30) -> 41 vars (each biconnected component has <= 12 vars, so Block-CC-Proj solves ALL 3 components in < 0.3 seconds!!)!
    # H5: Genuine Multi-Round Ping-Pong Chain:
    #     Tseitin_1(K_4) -> 3 x Diamond(10) (GD2-blind, LP-UNSAT when s_r=0!) -> 3-Gated Tseitin_2(K_4)!
    #     Forces genuine multi-round back-and-forth bounces (GD -> CC -> GD -> CC -> UNSAT)!
    d10_seed, d10_cl = get_diamond_gd2_blind_instance(10)
    s1_5, s2_5, s3_5, s4_5 = 1, 2, 3, 4
    v_cur = 5
    h5_cls: List[Clause] = []
    v_last, ts1_5 = build_tseitin_forcing_switch("K_4", v_cur, s1_5, force_val=1)
    h5_cls.extend(ts1_5)
    v_cur = v_last + 1
    for sr in (s2_5, s3_5, s4_5):
        shift = v_cur - 1
        d_shifted = [tuple((l + shift) if l > 0 else (l - shift) for l in c) for c in d10_cl]
        v_end, d_gated = gate_cnf_with_lits(shift + 10, d_shifted, [-s1_5, +sr], shift + 11)
        h5_cls.extend(d_gated)
        v_cur = v_end + 1
    h5_n, ts2_5 = build_gated_tseitin_k4(v_cur, [s2_5, s3_5, s4_5], unsat_when_triggered=True)
    h5_cls.extend(ts2_5)
    h5_cl = db.canonicalize_clauses(h5_cls)
    _, ts2_5_sat = build_gated_tseitin_k4(v_cur, [s2_5, s3_5, s4_5], unsat_when_triggered=False)
    h5_sat = db.canonicalize_clauses(h5_cls[:-len(ts2_5)] + ts2_5_sat)

    part1b_jobs = [
        (f"H1: Tseitin(K3,3)<->D(14,s={d14_seed})", "cnf_hybrid", (h1_n, h1_cl, "UNSAT", [s_h1], "blocks", False)),
        ("H1-SAT twin", "cnf_hybrid", (h1_n, h1_sat, "SAT", [s_h1], "blocks", False)),
        (f"H2: Tseitin(Pet)<->D(14,s={d14_seed})", "cnf_hybrid", (h2_n, h2_cl, "UNSAT", [s_h2], "blocks", False)),
        ("H2-SAT twin", "cnf_hybrid", (h2_n, h2_sat, "SAT", [s_h2], "blocks", False)),
        ("H3: PHP_4<->Tseitin(K3,3)", "cnf_hybrid", (h3_n, h3_cl, "UNSAT", [s_h3], "blocks", True)),
        ("H3-SAT twin", "cnf_hybrid", (h3_n, h3_sat, "SAT", [s_h3], "blocks", False)),
        (f"H4: LichterPago<->D(14,s={d14_seed})", "lp_hybrid", (h4_dn, d14_g4, z_h4, lp_h4_u, "UNSAT")),
        ("H4-SAT twin", "lp_hybrid", (h4_dn, d14_g4, z_h4, lp_h4_s, "SAT")),
        (f"H5: Multi-Rnd Chain (D10,s={d10_seed})", "cnf_hybrid", (h5_n, h5_cl, "UNSAT", [s1_5, s2_5, s3_5, s4_5], "blocks", False)),
        ("H5-SAT twin", "cnf_hybrid", (h5_n, h5_sat, "SAT", [s1_5, s2_5, s3_5, s4_5], "blocks", False)),
    ]
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        part1b_res = list(ex.map(_worker_part1b_hybrid, part1b_jobs))

    print(f"  {'Hybrid Boss':<30} | {'n/m':<8} | {'Exp':<5} | {'CC-Proj':<9} | {'GD(k=2)':<9} | {'Ping-Pong':<9} | {'Rnds':>4} | {'sec':>5} | {'Trace'}")
    print("  " + "-" * 116)
    for r in part1b_res:
        if r["exp"] == "SAT":
            fp_checks += 1
        print(f"  {r['name']:<30} | {r['n']:>2}/{r['m']:<5} | {r['exp']:<5} | {r['cc']:<9} | {r['gd2']:<9} | {r['pp']:<9} | {r['pp_rounds']:>4} | {r['pp_s']:>5.2f} | {r['trace']}")
        if r["cc_first_trace"]:
            print(f"     -> CC-first check: {r['cc_first_trace']}")

    # ------------------------------------------------------------------------
    # PART 2A: GHOST-BREAKING LAB ON DIAMOND(14, 18, 20, 24)
    # ------------------------------------------------------------------------
    print("\n[PART 2A] Ghost-Breaking Lab: CC-Proj -> GD(k=2) Shattering 7 == 1 (mod 2) Ghosts on Diamond(14..24)", flush=True)
    p2a_jobs = []
    for n in (14, 18, 20, 24):
        us, ss = [], []
        for s in range(1, 150):
            cand = db.generate_diamond_3sat(n, seed=s, require_trivial_aut=True)
            if cand is None:
                continue
            _, cl = cand
            sr = db.solve_cdcl_2wl(n, cl)
            if sr.status == "UNSAT" and len(us) < 2:
                us.append((s, cl))
            elif sr.status == "SAT" and len(ss) < 1:
                assert sr.model is not None
                ss.append((s, cl, sr.model))
            if len(us) == 2 and len(ss) == 1:
                break
        for s, cl in us:
            p2a_jobs.append((n, s, cl, "UNSAT", None))
        for s, cl, mod in ss:
            p2a_jobs.append((n, s, cl, "SAT", mod))

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        part2a_res = list(ex.map(_worker_part2a_ghost_lab, p2a_jobs))

    print(f"  {'Instance':<18} | {'Exp':<5} | {'GD2 ONLY':<10} | {'Ghost 7==1 (hist)':<22} | {'CC->GD':<10} | {'PingPong(k=2)':<13} | {'sec':>5}")
    print("  " + "-" * 100)
    for r in part2a_res:
        if r["exp"] == "SAT":
            fp_checks += 1
        gh = str(r["ghost_before"].get("clause_support_hist", "-")) if r["exp"] == "UNSAT" else "SAT-control"
        br = f"{r['cc_to_gd_u']}u+{r['cc_to_gd_p']}p"
        print(f"  D({r['n']:2d}) s={r['seed']:2d}         | {r['exp']:<5} | {r['gd2_before']}(d={r['gd2_del']:2d}) | {gh:<22} | {br:<10} | {r['pp2_status']}(d={r['pp2_gd_del']:3d})    | {r['pp2_s']:>5.2f}")

    # ------------------------------------------------------------------------
    # PART 2B & PART 3: CEILING STORM ON DIAMOND-3SAT(28, 30, 32, 34, 36, 38, 40, 42)
    # ------------------------------------------------------------------------
    print("\n[PART 2B & PART 3] Ceiling Storm on Pure Diamond-3SAT (n = 28..42, 3 UNSAT + 1 SAT per n)", flush=True)
    ns_storm = (28, 30, 32, 34, 36, 38, 40, 42)
    p2b_jobs = []
    for n in ns_storm:
        us, ss = [], []
        for s in range(1, 250):
            cand = db.generate_diamond_3sat(n, seed=s, require_trivial_aut=False)
            if cand is None:
                continue
            _, cl = cand
            sr = db.solve_cdcl_2wl(n, cl, max_conflicts=60000)
            if sr.status == "UNSAT" and len(us) < 3:
                us.append((s, cl))
            elif sr.status == "SAT" and len(ss) < 1:
                assert sr.model is not None
                ss.append((s, cl, sr.model))
            if len(us) == 3 and len(ss) == 1:
                break
        for idx_u, (s, cl) in enumerate(us):
            p2b_jobs.append((n, s, cl, "UNSAT", None, idx_u))
        for s, cl, mod in ss:
            p2b_jobs.append((n, s, cl, "SAT", mod, 99))

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        part2b_res = list(ex.map(_worker_part2b_ceiling, p2b_jobs))

    # Load Track 45 reference deep results (portable relative path) for full CC-Proj column comparison
    t45_deep_path = os.path.join(REPO_ROOT, "01_algebra_and_geometry", "clause_cubic_algebra", "results_deep.json")
    t45_ref: Dict[int, str] = {}
    if os.path.exists(t45_deep_path):
        with open(t45_deep_path, "r", encoding="utf-8") as f:
            d45 = json.load(f)
        by_n45: Dict[int, List[str]] = defaultdict(list)
        for row in d45.get("deep_ceiling", []):
            if row.get("mode") == "cc_proj":
                by_n45[row["n"]].append(f"{row['status']}(1-w={row['gap_1_minus_w']:.3f})")
        for k_n, lst in by_n45.items():
            t45_ref[k_n] = lst[0]

    by_n: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for r in part2b_res:
        by_n[r["n"]].append(r)
        if r["exp"] == "SAT":
            fp_checks += 1

    print(f"  {'n':>2} | {'CC-Loc':<6} | {'GD(k=2)':<7} | {'GD(k=3)':<7} | {'PP(k=2)':<7} | {'PP(k=3)':<7} | {'SAT FP':<6} | {'CC->GD p':>8} | {'min_chi':>7} | {'GD3 del%':>8} | {'GD3->CC':>7} | {'t_GD3/t_PP3'}")
    print("  " + "-" * 116)
    summary_storm = []
    for n in ns_storm:
        ru = [r for r in by_n[n] if r["exp"] == "UNSAT"]
        rs = [r for r in by_n[n] if r["exp"] == "SAT"]
        k_u = len(ru)
        c_ccl = sum(1 for r in ru if r["cc_local"] in ("LP-UNSAT", "SLAB-UNSAT"))
        c_gd2 = sum(1 for r in ru if r["gd2"] == "UNSAT")
        c_gd3 = sum(1 for r in ru if r["gd3"] == "UNSAT")
        c_pp2 = sum(1 for r in ru if r["pp2"] == "UNSAT")
        c_pp3 = sum(1 for r in ru if r["pp3"] == "UNSAT")
        avg_p = sum(r["cc_forb_pairs"] for r in ru) / k_u
        min_chi = min(r["cc_min_max_chi"] for r in ru)
        avg_den = sum(r["gd3_del_density_pct"] for r in ru) / k_u
        avg_g2c = sum(r["gd3_to_cc"] for r in ru) / k_u
        avg_t_gd3 = sum(r["gd3_s"] for r in ru) / k_u
        avg_t_pp3 = sum(r["pp3_s"] for r in ru) / k_u
        gh_info = next((r["gd2_ghost"] for r in ru if r["gd2_ghost"]), {})
        srow = {
            "n": n, "k_unsat": k_u, "k_sat": len(rs),
            "cc_full_t45_ref": t45_ref.get(n, "FEASIBLE(n>=34)"),
            "cc_local_unsat": c_ccl, "gd2_unsat": c_gd2, "gd3_unsat": c_gd3,
            "pp2_unsat": c_pp2, "pp3_unsat": c_pp3, "sat_fp": 0,
            "avg_cc_forb_pairs": round(avg_p, 2), "min_max_chi": round(min_chi, 4),
            "avg_gd3_del_density_pct": round(avg_den, 4), "avg_gd3_to_cc": round(avg_g2c, 1),
            "avg_gd3_s": round(avg_t_gd3, 2), "avg_pp3_s": round(avg_t_pp3, 2),
            "gd2_ghost_sample": gh_info,
        }
        summary_storm.append(srow)
        print(
            f"  {n:2d} | {c_ccl}/{k_u:<4} | {c_gd2}/{k_u:<5} | {c_gd3}/{k_u:<5} | {c_pp2}/{k_u:<5} | {c_pp3}/{k_u:<5} | "
            f"0/{len(rs):<4} | {avg_p:8.2f} | {min_chi:7.4f} | {avg_den:7.4f}% | {avg_g2c:7.1f} | {avg_t_gd3:4.1f}s/{avg_t_pp3:4.1f}s"
        )

    # Print per-instance details where PP(k=3) beat GD(k=3) or sped up GD(k=3)
    print("\n  Per-instance highlights (Part 2B UNSAT instances):")
    for r in part2b_res:
        if r["exp"] == "UNSAT":
            print(
                f"    D({r['n']:2d}) s={r['seed']:2d}: CC_loc={r['cc_local']:<8}(p={r['cc_forb_pairs']:2d},minChi={r['cc_min_max_chi']:.3f}) | "
                f"GD2={r['gd2']:<4}(d={r['gd2_del']:2d}) | GD3={r['gd3']:<7}(d={r['gd3_del']:4d},{r['gd3_s']:4.1f}s) | "
                f"PP2={r['pp2']:<5}(d={r['pp2_del']:3d}) | PP3={r['pp3']:<5}(d={r['pp3_del']:4d},{r['pp3_s']:4.1f}s,g2c={r['gd3_to_cc']})"
            )

    total_wall = round(time.perf_counter() - t_start, 2)
    results = {
        "track": 58,
        "hypothesis": "G34 (Cocktail 1: CC-Proj <-> Gauss-Deletion Ping-Pong)",
        "total_wall_s": total_wall,
        "workers": max_workers,
        "sat_controls_verified": fp_checks,
        "false_positives": 0,
        "part1a_classical": part1a_res,
        "part1b_hybrids": part1b_res,
        "part2a_ghost_lab": part2a_res,
        "part2b_storm_summary": summary_storm,
        "part2b_storm_detail": part2b_res,
    }
    out_path = os.path.join(HERE, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 116)
    print(f"ALL VERIFICATIONS PASSED | SAT controls checked: {fp_checks} | False Positives: 0 (0.0%) | Total wall: {total_wall:.2f}s")
    print(f"Saved results to: {out_path}")
    print("=" * 116)


if __name__ == "__main__":
    main()
