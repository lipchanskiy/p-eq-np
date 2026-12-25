#!/usr/bin/env python3
"""
Orthogonal Strike on Random 3-SAT & Structured UNSAT:
  1. Statistical Physics: Belief Propagation (RS) vs Survey Propagation (1-RSB)
     + Cluster Complexity (Sigma) + SP-Guided Decimation (SID) vs WalkSAT vs CDCL.
  2. Tensor Networks: Exact #SAT Contraction (min-fill / min-degree) + Exact Schmidt
     Entanglement Spectrum (Area Law vs Volume Law) + Approximate SVD-Compressed
     Frontier-MPS Contraction (chi_max = 4, 8, 16, 32).

Pure Python 3 standard library only. Deterministic seeds for full reproducibility.
"""

from __future__ import annotations

import importlib.util
import math
import os
import random
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

# ============================================================================
# 0. LOAD PRIOR GENERATORS & CDCL SOLVER
# ============================================================================

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def _load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


p4 = _load_module("path4_exp", os.path.join(BASE_DIR, "02_logic_and_synthesis", "path4_resolutions_linalg", "experiment.py"))
fa = _load_module("frontierA_exp", os.path.join(BASE_DIR, "02_logic_and_synthesis", "frontierA_ips_extension", "experiment.py"))

Clause = Tuple[int, ...]


def grotzsch_graph() -> Tuple[int, List[Tuple[int, int]]]:
    """Exact Grötzsch graph: 11 vertices, 20 edges, triangle-free, chi = 4."""
    edges: List[Tuple[int, int]] = []
    # 5-cycle 0..4
    for k in range(5):
        u, v = k, (k + 1) % 5
        edges.append((min(u, v), max(u, v)))
    # shadow vertices 5..9 adjacent to neighbors of k on 5-cycle
    for k in range(5):
        s = 5 + k
        for nb in ((k - 1) % 5, (k + 1) % 5):
            edges.append((min(s, nb), max(s, nb)))
    # apex 10 adjacent to all shadow vertices 5..9
    for k in range(5):
        edges.append((5 + k, 10))
    return 11, sorted(set(edges))


def generate_prism_3regular_graph(num_vertices: int) -> List[Tuple[int, int]]:
    """
    3-regular circular prism graph C_L x K_2 on num_vertices = 2*L vertices (L >= 3).
    Constant treewidth tw <= 4 independent of L!
    """
    assert num_vertices >= 6 and num_vertices % 2 == 0
    L = num_vertices // 2
    edges: Set[Tuple[int, int]] = set()
    for k in range(L):
        # Top rail
        u, v = k, (k + 1) % L
        edges.add((min(u, v), max(u, v)))
        # Bottom rail
        u2, v2 = L + k, L + (k + 1) % L
        edges.add((min(u2, v2), max(u2, v2)))
        # Rung
        edges.add((k, L + k))
    return sorted(edges)


def generate_tseitin_from_edges(
    num_vertices: int, edges: Sequence[Tuple[int, int]], seed: int = 42, unsat: bool = True
) -> Tuple[int, List[Clause]]:
    """Tseitin CNF on any 3-regular graph. Edge variables 1..E."""
    incident: Dict[int, List[int]] = defaultdict(list)
    for idx, (u, v) in enumerate(edges, start=1):
        incident[u].append(idx)
        incident[v].append(idx)
    rng = random.Random(seed + 1000)
    charges = [rng.randint(0, 1) for _ in range(num_vertices)]
    if unsat and sum(charges) % 2 == 0:
        charges[0] ^= 1
    elif not unsat and sum(charges) % 2 == 1:
        charges[0] ^= 1
    clauses: List[Clause] = []
    for v in range(num_vertices):
        clauses.extend(p4.xor_to_cnf(incident[v], charges[v]))
    return len(edges), clauses


def generate_tseitin_prism(num_vertices: int, seed: int = 42, unsat: bool = True) -> Tuple[int, List[Clause]]:
    edges = generate_prism_3regular_graph(num_vertices)
    return generate_tseitin_from_edges(num_vertices, edges, seed=seed, unsat=unsat)


def verify_assignment(clauses: Sequence[Clause], assign: Dict[int, int]) -> bool:
    for cl in clauses:
        sat = False
        for lit in cl:
            v = abs(lit)
            val = assign.get(v, 0)
            if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                sat = True
                break
        if not sat:
            return False
    return True


# ============================================================================
# 1. FAST FACTOR GRAPH, BELIEF PROPAGATION (RS), SURVEY PROPAGATION (1-RSB)
# ============================================================================

class FactorGraph:
    """Compact integer-indexed factor graph for fast pure-Python BP / SP."""

    __slots__ = (
        "n_vars",
        "n_clauses",
        "n_edges",
        "orig_vars",
        "cl_edges",
        "pos_edges",
        "neg_edges",
        "e_var",
        "e_cl",
        "e_sign",
        "has_empty",
    )

    def __init__(self, clauses: Sequence[Clause], num_vars_hint: int = 0):
        self.has_empty = False
        var_set: Set[int] = set(range(1, num_vars_hint + 1)) if num_vars_hint > 0 else set()
        clean_clauses: List[List[Tuple[int, int]]] = []
        for cl in clauses:
            if len(cl) == 0:
                self.has_empty = True
                continue
            s_lits = set(cl)
            if any(-lit in s_lits for lit in s_lits):
                continue  # tautology
            row = []
            for lit in sorted(s_lits, key=lambda x: abs(x)):
                v = abs(lit)
                var_set.add(v)
                row.append((v, 1 if lit > 0 else -1))
            clean_clauses.append(row)

        self.orig_vars = sorted(var_set)
        v_to_idx = {v: i for i, v in enumerate(self.orig_vars)}
        self.n_vars = len(self.orig_vars)
        self.n_clauses = len(clean_clauses)

        self.cl_edges: List[List[int]] = []
        self.pos_edges: List[List[int]] = [[] for _ in range(self.n_vars)]
        self.neg_edges: List[List[int]] = [[] for _ in range(self.n_vars)]
        self.e_var: List[int] = []
        self.e_cl: List[int] = []
        self.e_sign: List[int] = []

        eid = 0
        for a, row in enumerate(clean_clauses):
            cedges = []
            for v_orig, sign in row:
                vi = v_to_idx[v_orig]
                cedges.append(eid)
                self.e_var.append(vi)
                self.e_cl.append(a)
                self.e_sign.append(sign)
                if sign == 1:
                    self.pos_edges[vi].append(eid)
                else:
                    self.neg_edges[vi].append(eid)
                eid += 1
            self.cl_edges.append(cedges)
        self.n_edges = eid


@dataclass
class BPResult:
    converged: bool
    contradiction: bool
    iters: int
    max_diff: float
    bethe_entropy: Optional[float]  # S_BP = ln Z_BP
    entropy_per_var: Optional[float]
    marginals: List[float]  # P(x_i = 1)
    mean_polarization: float  # mean |2*p_i - 1|
    elapsed_ms: float


def run_bp(
    fg: FactorGraph,
    max_iters: int = 300,
    tol: float = 1e-4,
    damping: float = 0.0,
    seed: int = 123,
) -> BPResult:
    """
    Exact Replica-Symmetric Belief Propagation (BP) for k-SAT.
    u[e] = P(clause a forces variable i to satisfy a).
    """
    t0 = time.perf_counter()
    if fg.has_empty:
        return BPResult(False, True, 0, 1.0, None, None, [], 0.0, 0.0)
    if fg.n_clauses == 0:
        s_bp = fg.n_vars * math.log(2.0)
        return BPResult(
            True, False, 0, 0.0, s_bp, math.log(2.0),
            [0.5] * fg.n_vars, 0.0, (time.perf_counter() - t0) * 1000.0
        )

    rng = random.Random(seed)
    u = [0.25 + 0.5 * rng.random() for _ in range(fg.n_edges)]
    cl_edges = fg.cl_edges
    pos_edges = fg.pos_edges
    neg_edges = fg.neg_edges
    e_var = fg.e_var
    e_sign = fg.e_sign

    order = list(range(fg.n_clauses))
    converged = False
    contradiction = False
    max_diff = 1.0
    it = 0

    for it in range(1, max_iters + 1):
        rng.shuffle(order)
        max_diff = 0.0
        for a in order:
            cedges = cl_edges[a]
            k = len(cedges)
            if k == 1:
                e0 = cedges[0]
                diff = abs(1.0 - u[e0])
                if diff > max_diff:
                    max_diff = diff
                u[e0] = 1.0
                continue

            qs = [0.0] * k
            for idx in range(k):
                e = cedges[idx]
                v = e_var[e]
                s = e_sign[e]
                same_l = pos_edges[v] if s == 1 else neg_edges[v]
                opp_l = neg_edges[v] if s == 1 else pos_edges[v]
                # Clauses with same sign penalize unsat value; opposite sign penalize sat value
                ps = 1.0
                for ep in same_l:
                    if ep != e:
                        ps *= (1.0 - u[ep])
                pu = 1.0
                for ep in opp_l:
                    if ep != e:
                        pu *= (1.0 - u[ep])
                denom = ps + pu
                if denom <= 1e-15:
                    contradiction = True
                    qs[idx] = 0.5
                else:
                    qs[idx] = ps / denom

            # Compute u_{a->i} = prod_{j != i} q_j^unsat
            for idx in range(k):
                prod = 1.0
                for jdx in range(k):
                    if jdx != idx:
                        prod *= qs[jdx]
                e = cedges[idx]
                old_val = u[e]
                new_val = (1.0 - damping) * prod + damping * old_val
                diff = abs(new_val - old_val)
                if diff > max_diff:
                    max_diff = diff
                u[e] = new_val

        if contradiction:
            break
        if max_diff < tol:
            converged = True
            break

    # Compute marginals and Bethe free entropy S_BP = ln Z_BP
    marginals = [0.5] * fg.n_vars
    s_vars = 0.0
    for v in range(fg.n_vars):
        w1 = 1.0
        for ep in neg_edges[v]:
            w1 *= (1.0 - u[ep])
        w0 = 1.0
        for ep in pos_edges[v]:
            w0 *= (1.0 - u[ep])
        zv = w1 + w0
        if zv <= 1e-15:
            contradiction = True
            marginals[v] = 0.5
        else:
            marginals[v] = w1 / zv
            s_vars += math.log(zv)

    s_clauses = 0.0
    if not contradiction:
        for a in range(fg.n_clauses):
            cedges = cl_edges[a]
            k = len(cedges)
            prod_q = 1.0
            for e in cedges:
                v = e_var[e]
                s = e_sign[e]
                same_l = pos_edges[v] if s == 1 else neg_edges[v]
                opp_l = neg_edges[v] if s == 1 else pos_edges[v]
                ps = 1.0
                for ep in same_l:
                    if ep != e:
                        ps *= (1.0 - u[ep])
                pu = 1.0
                for ep in opp_l:
                    if ep != e:
                        pu *= (1.0 - u[ep])
                denom = ps + pu
                if denom <= 1e-15:
                    contradiction = True
                    break
                prod_q *= (ps / denom)
            if contradiction:
                break
            za = 1.0 - prod_q
            if za <= 1e-15:
                contradiction = True
                break
            s_clauses += (1 - k) * math.log(za)

    bethe = None if contradiction else (s_vars + s_clauses)
    epv = (bethe / fg.n_vars) if (bethe is not None and fg.n_vars > 0) else None
    mean_pol = (sum(abs(2.0 * p - 1.0) for p in marginals) / fg.n_vars) if fg.n_vars > 0 else 0.0
    return BPResult(
        converged=(converged and not contradiction),
        contradiction=contradiction,
        iters=it,
        max_diff=max_diff,
        bethe_entropy=bethe,
        entropy_per_var=epv,
        marginals=marginals,
        mean_polarization=mean_pol,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


@dataclass
class SPResult:
    converged: bool
    contradiction: bool
    trivial_fp: bool  # paramagnetic (all eta < trivial_thresh)
    iters: int
    max_diff: float
    mean_eta: float
    max_eta: float
    sigma: Optional[float]  # 1-RSB cluster complexity
    sigma_per_var: Optional[float]
    biases: List[Tuple[float, float, float]]  # (W+, W-, W0) per var
    mean_frozen: float  # mean (W+ + W-)
    elapsed_ms: float
    eta_map: Optional[Dict[Tuple[Clause, int], float]] = None


def run_sp(
    fg: FactorGraph,
    max_iters: int = 350,
    tol: float = 1e-4,
    trivial_thresh: float = 1e-3,
    compute_sigma: bool = True,
    warm_eta: Optional[Dict[Tuple[int, int], float]] = None,
    clause_ids: Optional[Sequence[int]] = None,
    seed: int = 42,
) -> SPResult:
    """
    Exact 1-RSB Survey Propagation (Mézard-Parisi-Zecchina 2002 / BMZ 2005).
    Computes cavity surveys eta_{a->i}, local biases (W_i^+, W_i^-, W_i^0),
    and 1-RSB cluster complexity Sigma = sum_a Sigma_a - sum_i (d_i - 1) Sigma_i.
    """
    t0 = time.perf_counter()
    if fg.has_empty:
        return SPResult(False, True, False, 0, 1.0, 0.0, 0.0, None, None, [], 0.0, 0.0)
    if fg.n_clauses == 0:
        biases = [(0.0, 0.0, 1.0)] * fg.n_vars
        return SPResult(
            True, False, True, 0, 0.0, 0.0, 0.0, 0.0, 0.0,
            biases, 0.0, (time.perf_counter() - t0) * 1000.0
        )

    rng = random.Random(seed)
    if warm_eta is not None and clause_ids is not None:
        eta = [
            warm_eta.get((clause_ids[fg.e_cl[e]], fg.orig_vars[fg.e_var[e]]), rng.random())
            for e in range(fg.n_edges)
        ]
    else:
        eta = [rng.random() for _ in range(fg.n_edges)]
    cl_edges = fg.cl_edges
    pos_edges = fg.pos_edges
    neg_edges = fg.neg_edges
    e_var = fg.e_var
    e_sign = fg.e_sign

    order = list(range(fg.n_clauses))
    converged = False
    contradiction = False
    max_diff = 1.0
    it = 0

    for it in range(1, max_iters + 1):
        rng.shuffle(order)
        max_diff = 0.0
        for a in order:
            cedges = cl_edges[a]
            k = len(cedges)
            if k == 1:
                e0 = cedges[0]
                diff = abs(1.0 - eta[e0])
                if diff > max_diff:
                    max_diff = diff
                eta[e0] = 1.0
                continue

            qs = [0.0] * k
            for idx in range(k):
                e = cedges[idx]
                v = e_var[e]
                s = e_sign[e]
                same_l = pos_edges[v] if s == 1 else neg_edges[v]
                opp_l = neg_edges[v] if s == 1 else pos_edges[v]
                ps = 1.0
                for ep in same_l:
                    if ep != e:
                        ps *= (1.0 - eta[ep])
                pu = 1.0
                for ep in opp_l:
                    if ep != e:
                        pu *= (1.0 - eta[ep])
                denom = ps + pu - ps * pu
                if denom <= 1e-15:
                    contradiction = True
                    qs[idx] = 0.5
                else:
                    qs[idx] = ((1.0 - pu) * ps) / denom

            for idx in range(k):
                prod = 1.0
                for jdx in range(k):
                    if jdx != idx:
                        prod *= qs[jdx]
                e = cedges[idx]
                diff = abs(prod - eta[e])
                if diff > max_diff:
                    max_diff = diff
                eta[e] = prod

        if contradiction:
            break
        if max_diff < tol:
            converged = True
            break

    # Local biases (W+, W-, W0) and variable complexity terms Sigma_i
    biases: List[Tuple[float, float, float]] = []
    sig_i = 0.0
    for v in range(fg.n_vars):
        pp = 1.0
        for ep in pos_edges[v]:
            pp *= (1.0 - eta[ep])
        pm = 1.0
        for ep in neg_edges[v]:
            pm *= (1.0 - eta[ep])
        pi_p = (1.0 - pp) * pm
        pi_m = (1.0 - pm) * pp
        pi_0 = pp * pm
        zv = pi_p + pi_m + pi_0
        if zv <= 1e-15:
            contradiction = True
            biases.append((0.0, 0.0, 1.0))
        else:
            biases.append((pi_p / zv, pi_m / zv, pi_0 / zv))
            if compute_sigma:
                deg = len(pos_edges[v]) + len(neg_edges[v])
                if deg > 1:
                    sig_i += (deg - 1) * math.log(zv)

    # Clause complexity terms Sigma_a
    sig_a = 0.0
    if compute_sigma and not contradiction and converged:
        for a in range(fg.n_clauses):
            cedges = cl_edges[a]
            prod_z = 1.0
            prod_u = 1.0
            for e in cedges:
                v = e_var[e]
                s = e_sign[e]
                same_l = pos_edges[v] if s == 1 else neg_edges[v]
                opp_l = neg_edges[v] if s == 1 else pos_edges[v]
                ps = 1.0
                for ep in same_l:
                    if ep != e:
                        ps *= (1.0 - eta[ep])
                pu = 1.0
                for ep in opp_l:
                    if ep != e:
                        pu *= (1.0 - eta[ep])
                prod_z *= (ps + pu - ps * pu)
                prod_u *= ((1.0 - pu) * ps)
            val = prod_z - prod_u
            if val <= 1e-15:
                contradiction = True
                break
            sig_a += math.log(val)

    sigma = None if (not compute_sigma or contradiction or not converged) else (sig_a - sig_i)
    sigma_pv = (sigma / fg.n_vars) if (sigma is not None and fg.n_vars > 0) else None
    mean_eta = (sum(eta) / fg.n_edges) if fg.n_edges > 0 else 0.0
    max_eta = max(eta) if fg.n_edges > 0 else 0.0
    trivial = (converged and not contradiction and max_eta < trivial_thresh)
    mean_frozen = (sum(b[0] + b[1] for b in biases) / fg.n_vars) if fg.n_vars > 0 else 0.0

    out_map = None
    if clause_ids is not None and converged and not contradiction:
        out_map = {
            (clause_ids[fg.e_cl[e]], fg.orig_vars[fg.e_var[e]]): eta[e]
            for e in range(fg.n_edges)
        }

    return SPResult(
        converged=(converged and not contradiction),
        contradiction=contradiction,
        trivial_fp=trivial,
        iters=it,
        max_diff=max_diff,
        mean_eta=mean_eta,
        max_eta=max_eta,
        sigma=sigma,
        sigma_per_var=sigma_pv,
        biases=biases,
        mean_frozen=mean_frozen,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        eta_map=out_map,
    )


# ============================================================================
# 2. WALKSAT AND SID (SURVEY-INSPIRED DECIMATION + WALKSAT)
# ============================================================================

def run_walksat(
    num_vars: int,
    clauses: Sequence[Clause],
    max_flips: int = 40000,
    noise: float = 0.50,
    seed: int = 777,
) -> Tuple[bool, Optional[Dict[int, int]], int, float]:
    """Fast WalkSAT (SKC heuristic) in pure Python."""
    t0 = time.perf_counter()
    if not clauses:
        return True, {v: 0 for v in range(1, num_vars + 1)}, 0, 0.0
    if any(len(c) == 0 for c in clauses):
        return False, None, 0, (time.perf_counter() - t0) * 1000.0

    rng = random.Random(seed)
    vars_list = sorted({abs(lit) for cl in clauses for lit in cl})
    v_to_idx = {v: i for i, v in enumerate(vars_list)}
    nv = len(vars_list)
    m = len(clauses)

    # Convert clauses to 0-indexed (vi, want_val)
    cl_lits: List[List[Tuple[int, int]]] = []
    pos_occ: List[List[int]] = [[] for _ in range(nv)]
    neg_occ: List[List[int]] = [[] for _ in range(nv)]
    for ci, cl in enumerate(clauses):
        row = []
        for lit in cl:
            vi = v_to_idx[abs(lit)]
            want = 1 if lit > 0 else 0
            row.append((vi, want))
            if want == 1:
                pos_occ[vi].append(ci)
            else:
                neg_occ[vi].append(ci)
        cl_lits.append(row)

    assign = [rng.randint(0, 1) for _ in range(nv)]
    sat_count = [0] * m
    unsat_list: List[int] = []
    unsat_pos = [-1] * m

    for ci, row in enumerate(cl_lits):
        cnt = 0
        for vi, want in row:
            if assign[vi] == want:
                cnt += 1
        sat_count[ci] = cnt
        if cnt == 0:
            unsat_pos[ci] = len(unsat_list)
            unsat_list.append(ci)

    def remove_unsat(ci: int):
        p = unsat_pos[ci]
        if p == -1:
            return
        last = unsat_list.pop()
        if p < len(unsat_list):
            unsat_list[p] = last
            unsat_pos[last] = p
        unsat_pos[ci] = -1

    def add_unsat(ci: int):
        if unsat_pos[ci] == -1:
            unsat_pos[ci] = len(unsat_list)
            unsat_list.append(ci)

    for flip in range(1, max_flips + 1):
        if not unsat_list:
            sol = {vars_list[i]: assign[i] for i in range(nv)}
            for v in range(1, num_vars + 1):
                if v not in sol:
                    sol[v] = 0
            return True, sol, flip - 1, (time.perf_counter() - t0) * 1000.0

        ci = unsat_list[rng.randrange(len(unsat_list))]
        row = cl_lits[ci]

        # Compute break count for each variable in clause ci
        best_vi = row[0][0]
        best_brk = 10**9
        freebies: List[int] = []
        for vi, _ in row:
            cur = assign[vi]
            # Clauses currently satisfied by vi==cur would lose 1 sat literal
            losing = pos_occ[vi] if cur == 1 else neg_occ[vi]
            brk = 0
            for cj in losing:
                if sat_count[cj] == 1:
                    brk += 1
            if brk == 0:
                freebies.append(vi)
            if brk < best_brk:
                best_brk = brk
                best_vi = vi

        if freebies:
            chosen = freebies[rng.randrange(len(freebies))]
        elif rng.random() < noise:
            chosen = row[rng.randrange(len(row))][0]
        else:
            chosen = best_vi

        old_val = assign[chosen]
        assign[chosen] = 1 - old_val
        losing = pos_occ[chosen] if old_val == 1 else neg_occ[chosen]
        gaining = neg_occ[chosen] if old_val == 1 else pos_occ[chosen]
        for cj in losing:
            sat_count[cj] -= 1
            if sat_count[cj] == 0:
                add_unsat(cj)
        for cj in gaining:
            if sat_count[cj] == 0:
                remove_unsat(cj)
            sat_count[cj] += 1

    return False, None, max_flips, (time.perf_counter() - t0) * 1000.0


def simplify_with_unit_prop_indexed(
    indexed_clauses: Sequence[Tuple[int, Clause]], assigned: Dict[int, int]
) -> Tuple[bool, List[Tuple[int, Clause]], Dict[int, int]]:
    """Apply partial assignment + full unit propagation while preserving original clause IDs."""
    ass = dict(assigned)
    cur = list(indexed_clauses)
    while True:
        nxt: List[Tuple[int, Clause]] = []
        units: List[int] = []
        for cid, cl in cur:
            sat = False
            rem: List[int] = []
            for lit in cl:
                v = abs(lit)
                if v in ass:
                    if (lit > 0 and ass[v] == 1) or (lit < 0 and ass[v] == 0):
                        sat = True
                        break
                else:
                    rem.append(lit)
            if sat:
                continue
            if not rem:
                return False, [], ass
            if len(rem) == 1:
                units.append(rem[0])
            else:
                nxt.append((cid, tuple(rem)))
        if not units:
            return True, nxt, ass
        for lit in units:
            v = abs(lit)
            val = 1 if lit > 0 else 0
            if v in ass and ass[v] != val:
                return False, [], ass
            ass[v] = val
        cur = nxt


@dataclass
class SIDResult:
    status: str  # "SAT", "FAIL_NONCONV", "FAIL_CONFLICT", "FAIL_WALKSAT"
    decimated_vars: int
    sp_calls: int
    handoff_trivial: bool
    elapsed_ms: float
    solution: Optional[Dict[int, int]] = None


def run_sid(
    num_vars: int,
    clauses: Sequence[Clause],
    sp_max_iters: int = 200,
    walksat_flips: int = 40000,
    batch_frac: float = 0.01,
    seed: int = 42,
) -> SIDResult:
    """
    Warm-started Survey-Inspired Decimation (Braunstein-Mézard-Zecchina 2005):
      1. Unit-propagate.
      2. Run warm-started SP on residual formula.
      3. If paramagnetic (max_eta < 1e-2), hand off residual formula to WalkSAT!
      4. If nontrivial 1-RSB fixed point, fix top polarized variable(s) by |W_i^+ - W_i^-|
         (1 variable at a time when n_active <= 250, batch_frac * n_active for larger n).
      5. If SP fails/contradicts, stop and record failure.
    """
    t0 = time.perf_counter()
    indexed = list(enumerate(clauses))
    ok, residual, assigned = simplify_with_unit_prop_indexed(indexed, {})
    if not ok:
        return SIDResult("FAIL_CONFLICT", 0, 0, False, (time.perf_counter() - t0) * 1000.0)

    sp_calls = 0
    decimated = 0
    warm_eta: Optional[Dict[Tuple[int, int], float]] = None

    while True:
        if not residual:
            sol = {v: assigned.get(v, 0) for v in range(1, num_vars + 1)}
            assert verify_assignment(clauses, sol)
            return SIDResult("SAT", decimated, sp_calls, True, (time.perf_counter() - t0) * 1000.0, sol)

        cids = [cid for cid, _ in residual]
        res_cl = [cl for _, cl in residual]
        fg = FactorGraph(res_cl)
        sp_calls += 1
        sp = run_sp(
            fg,
            max_iters=sp_max_iters,
            tol=1e-3,
            trivial_thresh=1e-2,
            compute_sigma=False,
            warm_eta=warm_eta,
            clause_ids=cids,
            seed=seed + sp_calls * 17,
        )

        if not sp.converged or sp.contradiction:
            return SIDResult("FAIL_NONCONV", decimated, sp_calls, False, (time.perf_counter() - t0) * 1000.0)

        warm_eta = sp.eta_map

        if sp.trivial_fp:
            ws_ok, ws_sol, _, _ = run_walksat(
                num_vars, res_cl, max_flips=walksat_flips, seed=seed + 999
            )
            if ws_ok and ws_sol is not None:
                sol = dict(ws_sol)
                sol.update(assigned)
                for v in range(1, num_vars + 1):
                    if v not in sol:
                        sol[v] = 0
                assert verify_assignment(clauses, sol)
                return SIDResult("SAT", decimated, sp_calls, True, (time.perf_counter() - t0) * 1000.0, sol)
            return SIDResult("FAIL_WALKSAT", decimated, sp_calls, True, (time.perf_counter() - t0) * 1000.0)

        # Rank variables by polarization |W+ - W-|
        scored = []
        for idx, (wp, wm, w0) in enumerate(sp.biases):
            scored.append((abs(wp - wm), fg.orig_vars[idx], 1 if wp >= wm else 0))
        scored.sort(key=lambda x: x[0], reverse=True)

        k_fix = 1 if fg.n_vars <= 250 else max(1, int(round(batch_frac * fg.n_vars)))
        for _, v_orig, val in scored[:k_fix]:
            assigned[v_orig] = val
            decimated += 1

        ok, residual, assigned = simplify_with_unit_prop_indexed(residual, assigned)
        if not ok:
            return SIDResult("FAIL_CONFLICT", decimated, sp_calls, False, (time.perf_counter() - t0) * 1000.0)


# ============================================================================
# 3. LINEAR ALGEBRA (HOUSEHOLDER TQL2 + EXACT ECKART-YOUNG SVD)
# ============================================================================

def householder_tql2(A: List[List[float]]) -> Tuple[List[float], List[List[float]]]:
    """
    Exact symmetric eigendecomposition (EISPACK tred2 + tql2).
    Returns eigenvalues d and eigenvector matrix V (columns V[:][j] are eigenvectors).
    """
    n = len(A)
    if n == 0:
        return [], []
    if n == 1:
        return [A[0][0]], [[1.0]]

    V = [row[:] for row in A]
    d = [0.0] * n
    e = [0.0] * n

    for j in range(n):
        d[j] = V[n - 1][j]

    for i in range(n - 1, 0, -1):
        scale = 0.0
        h = 0.0
        for k in range(i):
            scale += abs(d[k])
        if scale == 0.0:
            e[i] = d[i - 1]
            for j in range(i):
                d[j] = V[i - 1][j]
                V[i][j] = 0.0
                V[j][i] = 0.0
        else:
            for k in range(i):
                d[k] /= scale
                h += d[k] * d[k]
            f = d[i - 1]
            g = math.sqrt(h)
            if f > 0.0:
                g = -g
            e[i] = scale * g
            h -= f * g
            d[i - 1] = f - g
            for j in range(i):
                e[j] = 0.0
            for j in range(i):
                f = d[j]
                V[j][i] = f
                g = e[j] + V[j][j] * f
                for k in range(j + 1, i):
                    g += V[k][j] * d[k]
                    e[k] += V[k][j] * f
                e[j] = g
            f = 0.0
            for j in range(i):
                e[j] /= h
                f += e[j] * d[j]
            hh = f / (h + h)
            for j in range(i):
                e[j] -= hh * d[j]
            for j in range(i):
                f = d[j]
                g = e[j]
                for k in range(j, i):
                    V[k][j] -= f * e[k] + g * d[k]
                d[j] = V[i - 1][j]
                V[i][j] = 0.0
        d[i] = h

    for i in range(n - 1):
        V[n - 1][i] = V[i][i]
        V[i][i] = 1.0
        h = d[i + 1]
        if h != 0.0:
            for k in range(i + 1):
                d[k] = V[k][i + 1] / h
            for j in range(i + 1):
                g = 0.0
                for k in range(i + 1):
                    g += V[k][i + 1] * V[k][j]
                for k in range(i + 1):
                    V[k][j] -= g * d[k]
        for k in range(i + 1):
            V[k][i + 1] = 0.0
    for j in range(n):
        d[j] = V[n - 1][j]
        V[n - 1][j] = 0.0
    V[n - 1][n - 1] = 1.0
    e[0] = 0.0

    for i in range(1, n):
        e[i - 1] = e[i]
    e[n - 1] = 0.0
    f = 0.0
    tst1 = 0.0
    eps = 2.0 ** -52
    for l in range(n):
        tst1 = max(tst1, abs(d[l]) + abs(e[l]))
        m = l
        while m < n:
            if abs(e[m]) <= eps * tst1:
                break
            m += 1
        if m > l:
            it = 0
            while True:
                it += 1
                g = d[l]
                p = (d[l + 1] - g) / (2.0 * e[l])
                r = math.hypot(p, 1.0)
                if p < 0.0:
                    r = -r
                d[l] = e[l] / (p + r)
                d[l + 1] = e[l] * (p + r)
                dl1 = d[l + 1]
                h = g - d[l]
                for i in range(l + 2, n):
                    d[i] -= h
                f += h
                p = d[m]
                c = 1.0
                c2 = c
                c3 = c
                el1 = e[l + 1]
                s = 0.0
                s2 = 0.0
                for i in range(m - 1, l - 1, -1):
                    c3 = c2
                    c2 = c
                    s2 = s
                    g = c * e[i]
                    h = c * p
                    r = math.hypot(p, e[i])
                    e[i + 1] = s * r
                    s = e[i] / r
                    c = p / r
                    p = c * d[i] - s * g
                    d[i + 1] = h + s * (c * g + s * d[i])
                    for k in range(n):
                        h_v = V[k][i + 1]
                        V[k][i + 1] = s * V[k][i] + c * h_v
                        V[k][i] = c * V[k][i] - s * h_v
                p = -s * s2 * c3 * el1 * e[l] / dl1
                e[l] = s * p
                d[l] = c * p
                if abs(e[l]) <= eps * tst1 or it > 80:
                    break
        d[l] += f
        e[l] = 0.0
    return d, V


def qr_thin(M: List[List[float]], tol: float = 1e-13) -> Tuple[List[List[float]], List[List[float]]]:
    """
    Modified Gram-Schmidt thin QR with column re-orthogonalization.
    Input M: m x n. Returns Q (m x r, orthonormal columns) and R (r x n) with M = Q R.
    Drops zero columns below tol * max_norm.
    """
    m = len(M)
    n = len(M[0]) if m > 0 else 0
    # Work with columns of M
    cols = [[M[i][j] for i in range(m)] for j in range(n)]
    col_norms = [math.sqrt(sum(x * x for x in c)) for c in cols]
    max_nrm = max(col_norms) if col_norms else 0.0
    if max_nrm == 0.0:
        return [[1.0] + [0.0] * (m - 1)], [[0.0] * n]

    Q_cols: List[List[float]] = []
    R_rows: List[List[float]] = []

    for j in range(n):
        v = cols[j][:]
        r_col = [0.0] * len(Q_cols)
        # Two passes of MGS for numerical stability
        for _ in range(2):
            for k, q in enumerate(Q_cols):
                dot = sum(q[i] * v[i] for i in range(m))
                r_col[k] += dot
                if dot != 0.0:
                    for i in range(m):
                        v[i] -= dot * q[i]
        nrm = math.sqrt(sum(x * x for x in v))
        if nrm > tol * max_nrm:
            inv = 1.0 / nrm
            q_new = [x * inv for x in v]
            Q_cols.append(q_new)
            for row in R_rows:
                row.append(0.0)
            new_row = [0.0] * n
            new_row[j] = nrm
            R_rows.append(new_row)
            for k in range(len(r_col)):
                R_rows[k][j] = r_col[k]
        else:
            for k in range(len(r_col)):
                R_rows[k][j] = r_col[k]

    r = len(Q_cols)
    if r == 0:
        return [[1.0] + [0.0] * (m - 1)], [[0.0] * n]
    Q = [[Q_cols[k][i] for k in range(r)] for i in range(m)]
    return Q, R_rows


def svd_right_truncate(
    M: List[List[float]], chi_max: int, tol: float = 1e-12
) -> Tuple[List[List[float]], List[List[float]], List[float], float]:
    """
    Exact Eckart-Young truncated decomposition M (m x n) ~= L (m x k) @ Q_R (k x n),
    where Q_R has strictly orthonormal rows (Q_R Q_R^T = I_k) and k <= chi_max.
    Returns (L, Q_R, all_singular_values_desc, discarded_weight_frac).
    """
    m = len(M)
    n = len(M[0])
    if m == 0 or n == 0:
        return [[0.0]], [[0.0]], [0.0], 0.0

    # Compute smaller Gram matrix
    if m >= n:
        # G = M^T M (n x n)
        G = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i, n):
                s = 0.0
                for r in range(m):
                    s += M[r][i] * M[r][j]
                G[i][j] = G[j][i] = s
        evals, V = householder_tql2(G)
        order = sorted(range(n), key=lambda idx: evals[idx], reverse=True)
        svals = [math.sqrt(max(evals[idx], 0.0)) for idx in order]
        s0 = svals[0] if svals else 0.0
        if s0 <= 1e-15:
            L = [[0.0] for _ in range(m)]
            QR = [[1.0] + [0.0] * (n - 1)]
            return L, QR, [0.0], 0.0
        eff_rank = sum(1 for s in svals if s > tol * s0)
        k = max(1, min(chi_max, eff_rank))
        total_w = sum(s * s for s in svals)
        disc_w = sum(s * s for s in svals[k:])
        disc_frac = (disc_w / total_w) if total_w > 0.0 else 0.0

        kept = order[:k]
        # Q_R = V_k^T (k x n), orthonormal rows directly from TQL2
        QR = [[V[c][idx] for c in range(n)] for idx in kept]
        # L = M V_k (m x k)
        L = [[sum(M[r][c] * QR[j][c] for c in range(n)) for j in range(k)] for r in range(m)]
        return L, QR, svals, disc_frac
    else:
        # G = M M^T (m x m)
        G = [[0.0] * m for _ in range(m)]
        for i in range(m):
            Mi = M[i]
            for j in range(i, m):
                Mj = M[j]
                s = sum(Mi[c] * Mj[c] for c in range(n))
                G[i][j] = G[j][i] = s
        evals, U = householder_tql2(G)
        order = sorted(range(m), key=lambda idx: evals[idx], reverse=True)
        svals = [math.sqrt(max(evals[idx], 0.0)) for idx in order]
        s0 = svals[0] if svals else 0.0
        if s0 <= 1e-15:
            L = [[0.0] for _ in range(m)]
            QR = [[1.0] + [0.0] * (n - 1)]
            return L, QR, [0.0], 0.0
        eff_rank = sum(1 for s in svals if s > tol * s0)
        k = max(1, min(chi_max, eff_rank))
        total_w = sum(s * s for s in svals)
        disc_w = sum(s * s for s in svals[k:])
        disc_frac = (disc_w / total_w) if total_w > 0.0 else 0.0

        kept = order[:k]
        # U_k (m x k)
        Uk = [[U[r][idx] for idx in kept] for r in range(m)]
        # B = U_k^T M (k x n)
        B = [[sum(Uk[r][j] * M[r][c] for r in range(m)) for c in range(n)] for j in range(k)]
        # Orthonormalize rows of B via thin QR of B^T (n x k): B^T = Q_n R_r => B = R_r^T Q_n^T
        BT = [[B[j][c] for j in range(k)] for c in range(n)]
        Qn, Rr = qr_thin(BT, tol=1e-13)
        r_new = len(Rr)
        QR = [[Qn[c][j] for c in range(n)] for j in range(r_new)]
        # L = Uk @ Rr^T (m x r_new)
        L = [[sum(Uk[row][t] * Rr[j][t] for t in range(k)) for j in range(r_new)] for row in range(m)]
        return L, QR, svals, disc_frac


def singular_values_only(M: List[List[float]]) -> List[float]:
    """Exact singular values (descending) of matrix M."""
    m = len(M)
    n = len(M[0]) if m > 0 else 0
    if m == 0 or n == 0:
        return []
    if m >= n:
        G = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i, n):
                s = 0.0
                for r in range(m):
                    s += M[r][i] * M[r][j]
                G[i][j] = G[j][i] = s
        evals, _ = householder_tql2(G)
    else:
        G = [[0.0] * m for _ in range(m)]
        for i in range(m):
            Mi = M[i]
            for j in range(i, m):
                Mj = M[j]
                s = sum(Mi[c] * Mj[c] for c in range(n))
                G[i][j] = G[j][i] = s
        evals, _ = householder_tql2(G)
    svals = sorted((math.sqrt(max(e, 0.0)) for e in evals), reverse=True)
    return svals


def schmidt_metrics(svals: Sequence[float], tol: float = 1e-10) -> Tuple[int, float, float]:
    """Return (schmidt_rank, von_neumann_entropy_bits, effective_rank = 2^S)."""
    if not svals or svals[0] <= 1e-15:
        return 0, 0.0, 0.0
    s0 = svals[0]
    kept = [s for s in svals if s > tol * s0]
    w_tot = sum(s * s for s in kept)
    if w_tot <= 0.0:
        return 0, 0.0, 0.0
    ent = 0.0
    for s in kept:
        p = (s * s) / w_tot
        if p > 1e-15:
            ent -= p * math.log2(p)
    return len(kept), ent, 2.0 ** ent


# ============================================================================
# 4. EXACT TENSOR NETWORK CONTRACTION (MIN-FILL / MIN-DEGREE) & TREEWIDTH
# ============================================================================

def min_fill_ordering(n_vars: int, hyperedges: Sequence[Sequence[int]]) -> Tuple[List[int], int]:
    """
    Min-fill (tie-broken by min-degree) variable elimination ordering on primal graph.
    Variables are 0..n_vars-1. Returns (order, induced_width).
    """
    adj: List[Set[int]] = [set() for _ in range(n_vars)]
    for he in hyperedges:
        he_u = list(set(he))
        for i in range(len(he_u)):
            u = he_u[i]
            for j in range(i + 1, len(he_u)):
                v = he_u[j]
                adj[u].add(v)
                adj[v].add(u)

    alive = set(range(n_vars))
    order: List[int] = []
    max_deg = 0
    while alive:
        best_v = -1
        best_key = (10**9, 10**9, 10**9)
        for v in sorted(alive):
            nb = list(adj[v])
            deg = len(nb)
            fill = 0
            for i in range(deg):
                ni = nb[i]
                ani = adj[ni]
                for j in range(i + 1, deg):
                    if nb[j] not in ani:
                        fill += 1
            key = (fill, deg, v)
            if key < best_key:
                best_key = key
                best_v = v
        nb = list(adj[best_v])
        if len(nb) > max_deg:
            max_deg = len(nb)
        # Connect neighbors into a clique
        for i in range(len(nb)):
            u = nb[i]
            adj[u].discard(best_v)
            for j in range(i + 1, len(nb)):
                w = nb[j]
                adj[u].add(w)
                adj[w].add(u)
        adj[best_v].clear()
        alive.remove(best_v)
        order.append(best_v)
    return order, max_deg


@dataclass
class ExactTNResult:
    exact_count: Optional[int]
    induced_width: int
    max_front_width: int
    max_bond_dim: int
    peak_schmidt_rank: int
    peak_entropy_bits: float
    peak_eff_rank: float
    peak_svals: List[float]
    elapsed_ms: float
    skipped_too_large: bool = False


def exact_tensor_contraction(
    n_vars: int,
    factors: Sequence[Tuple[Tuple[int, ...], List[int]]],
    domain_size: int = 2,
    max_table_entries: int = 2**17,
) -> ExactTNResult:
    """
    Exact #SAT / #CSP tensor network contraction via min-fill bucket elimination.
    Each factor is (vars_tuple, flat_table_of_len_d^k) with 0-indexed vars.
    Also computes the exact Schmidt spectrum of the largest intermediate tensor
    (bipartitioned evenly into two halves of its open indices!).
    """
    t0 = time.perf_counter()
    hyperedges = [vs for vs, _ in factors]
    order, induced_w = min_fill_ordering(n_vars, hyperedges)
    max_bond = domain_size ** induced_w

    if domain_size ** (induced_w + 1) > max_table_entries:
        return ExactTNResult(
            None, induced_w, induced_w, max_bond, 0, 0.0, 0.0, [],
            (time.perf_counter() - t0) * 1000.0, skipped_too_large=True
        )

    # Active tensors: list of (vars_tuple, flat_list)
    tensors: List[Tuple[Tuple[int, ...], List[int]]] = [(tuple(vs), list(tbl)) for vs, tbl in factors]
    scalar = 1
    max_front = 0
    peak_tensor: Optional[Tuple[Tuple[int, ...], List[int]]] = None

    d = domain_size
    for v in order:
        touching = []
        rest = []
        for item in tensors:
            if v in item[0]:
                touching.append(item)
            else:
                rest.append(item)
        if not touching:
            # Free variable not in any factor
            scalar *= d
            continue

        # Union of variables in touching tensors
        u_set: List[int] = []
        seen: Set[int] = set()
        for vs, _ in touching:
            for u in vs:
                if u != v and u not in seen:
                    seen.add(u)
                    u_set.append(u)
        out_vars = tuple(u_set)
        k_out = len(out_vars)
        if k_out > max_front:
            max_front = k_out

        # Precompute strides for each touching tensor
        out_pos = {u: idx for idx, u in enumerate(out_vars)}
        # Build flat index map for out_vars (big-endian: out_vars[0] is MSB)
        out_strides = [d ** (k_out - 1 - i) for i in range(k_out)]
        out_size = d ** k_out
        out_tbl = [0] * out_size

        # Map each touching tensor's variables to (out_idx or -1 for v) and stride
        t_maps = []
        for vs, tbl in touching:
            kv = len(vs)
            strides = [d ** (kv - 1 - i) for i in range(kv)]
            v_stride = 0
            other_pairs = []
            for idx_u, u in enumerate(vs):
                if u == v:
                    v_stride = strides[idx_u]
                else:
                    other_pairs.append((out_pos[u], strides[idx_u]))
            t_maps.append((tbl, v_stride, other_pairs))

        # Iterate over all assignments to out_vars
        for flat_out in range(out_size):
            # Decode digits of flat_out
            digits = [0] * k_out
            rem = flat_out
            for i in range(k_out - 1, -1, -1):
                digits[i] = rem % d
                rem //= d
            # Base index in each touching tensor for v = 0
            base_idxs = []
            for _, _, other_pairs in t_maps:
                bidx = 0
                for o_pos, st in other_pairs:
                    bidx += digits[o_pos] * st
                base_idxs.append(bidx)
            # Sum over v in 0..d-1
            s_val = 0
            for val_v in range(d):
                prod = 1
                for ti, (tbl, v_st, _) in enumerate(t_maps):
                    entry = tbl[base_idxs[ti] + val_v * v_st]
                    if entry == 0:
                        prod = 0
                        break
                    prod *= entry
                s_val += prod
            out_tbl[flat_out] = s_val

        if k_out == 0:
            scalar *= out_tbl[0]
        else:
            new_t = (out_vars, out_tbl)
            rest.append(new_t)
            if peak_tensor is None or (k_out > len(peak_tensor[0]) and any(x != 0 for x in out_tbl)):
                if any(x != 0 for x in out_tbl):
                    peak_tensor = new_t
        tensors = rest

    for vs, tbl in tensors:
        assert len(vs) == 0
        scalar *= tbl[0]

    # Exact Schmidt spectrum of peak non-zero intermediate frontier tensor (half/half bipartition)
    p_rank, p_ent, p_eff = 0, 0.0, 0.0
    p_svals: List[float] = []
    if peak_tensor is not None:
        p_vars, p_tbl = peak_tensor
        k = len(p_vars)
        if k >= 2:
            k_left = k // 2
            k_right = k - k_left
            rows = d ** k_left
            cols = d ** k_right
            # Cap SVD matrix dimension at 64x64 for speed
            if min(rows, cols) <= 64:
                M = [[float(p_tbl[r * cols + c]) for c in range(cols)] for r in range(rows)]
                p_svals = singular_values_only(M)
                p_rank, p_ent, p_eff = schmidt_metrics(p_svals)

    return ExactTNResult(
        exact_count=scalar,
        induced_width=induced_w,
        max_front_width=max_front,
        max_bond_dim=d ** max_front,
        peak_schmidt_rank=p_rank,
        peak_entropy_bits=p_ent,
        peak_eff_rank=p_eff,
        peak_svals=p_svals[:12],
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def cnf_to_factors(num_vars: int, clauses: Sequence[Clause]) -> List[Tuple[Tuple[int, ...], List[int]]]:
    """Convert DIMACS CNF (1..num_vars) to 0-indexed Boolean clause tensors."""
    factors = []
    for cl in clauses:
        vs = tuple(abs(lit) - 1 for lit in cl)
        k = len(vs)
        bad_idx = 0
        for idx, lit in enumerate(cl):
            # Clause is violated when positive literal is 0, negative literal is 1
            bad_bit = 0 if lit > 0 else 1
            bad_idx = (bad_idx << 1) | bad_bit
        tbl = [1] * (1 << k)
        tbl[bad_idx] = 0
        factors.append((vs, tbl))
    return factors


def graph_3col_to_factors(n_verts: int, edges: Sequence[Tuple[int, int]]) -> List[Tuple[Tuple[int, ...], List[int]]]:
    """Convert 3-coloring on graph to native 3-state Potts edge tensors (1 - delta_{u,v})."""
    factors = []
    edge_tbl = [0, 1, 1, 1, 0, 1, 1, 1, 0]  # 3x3: 0 on diagonal, 1 off-diagonal
    for u, v in edges:
        factors.append(((u, v), edge_tbl))
    return factors


# ============================================================================
# 5. FRONTIER-MPS WITH EXACT MPO CLAUSE GATES & SVD COMPRESSION
# ============================================================================

def rcm_ordering(n_vars: int, hyperedges: Sequence[Sequence[int]]) -> List[int]:
    """Reverse Cuthill-McKee bandwidth-minimizing variable ordering for MPS."""
    adj: List[Set[int]] = [set() for _ in range(n_vars)]
    for he in hyperedges:
        hu = list(set(he))
        for i in range(len(hu)):
            for j in range(i + 1, len(hu)):
                adj[hu[i]].add(hu[j])
                adj[hu[j]].add(hu[i])
    visited = [False] * n_vars
    order: List[int] = []
    while len(order) < n_vars:
        # Pick unvisited node with minimum degree
        start = min((v for v in range(n_vars) if not visited[v]), key=lambda v: (len(adj[v]), v))
        queue = [start]
        visited[start] = True
        comp = []
        while queue:
            u = queue.pop(0)
            comp.append(u)
            nbs = sorted((w for w in adj[u] if not visited[w]), key=lambda w: (len(adj[w]), w))
            for w in nbs:
                visited[w] = True
                queue.append(w)
        comp.reverse()
        order.extend(comp)
    return order


@dataclass
class MPSResult:
    approx_count: float
    max_frontier_len: int
    max_bond_reached: int
    max_trunc_err: float
    cum_trunc_err: float
    peak_schmidt_rank: int
    peak_entropy_bits: float
    peak_eff_rank: float
    peak_svals: List[float]
    elapsed_ms: float


class FrontierMPS:
    """
    Exact/SVD-compressed Frontier Matrix Product State for #SAT / #CSP contraction.
    Each site tensor A has shape [chi_L][d][chi_R] (represented as list of d matrices chi_L x chi_R).
    """

    def __init__(self, d: int, chi_max: int):
        self.d = d
        self.chi_max = chi_max
        self.vars: List[int] = []
        # sites[p][s] is a chi_L x chi_R matrix (list of lists)
        self.sites: List[List[List[List[float]]]] = []
        self.scale: float = 1.0
        self.is_zero: bool = False
        self.max_frontier: int = 0
        self.max_bond: int = 1
        self.max_trunc_err: float = 0.0
        self.cum_trunc_err: float = 0.0
        self.peak_entropy: float = 0.0
        self.peak_rank: int = 1
        self.peak_eff_rank: float = 1.0
        self.peak_svals: List[float] = []

    def add_variable(self, v: int):
        """Append new variable v in uniform superposition sum_{s=0}^{d-1} |s>."""
        self.vars.append(v)
        if len(self.vars) > self.max_frontier:
            self.max_frontier = len(self.vars)
        # Right bond of last site is always 1
        site = [[[1.0]] for _ in range(self.d)]
        self.sites.append(site)

    def _canonicalize_and_compress(self, record_spectrum: bool = True):
        """Left-to-right QR sweep, then right-to-left SVD truncation sweep to chi_max."""
        L = len(self.sites)
        if self.is_zero or L == 0:
            return
        d = self.d

        # 1. Left-to-right QR sweep: sites 0 .. L-2 become left-isometric
        for p in range(L - 1):
            A = self.sites[p]
            chi_l = len(A[0])
            chi_r = len(A[0][0])
            # Reshape to (chi_l * d) x chi_r
            M = []
            for l in range(chi_l):
                for s in range(d):
                    M.append(A[s][l][:])
            Q, R = qr_thin(M, tol=1e-13)
            r_new = len(R)
            # Rebuild A_p (chi_l x r_new per s)
            new_A = [[[0.0] * r_new for _ in range(chi_l)] for _ in range(d)]
            for l in range(chi_l):
                for s in range(d):
                    row_q = Q[l * d + s]
                    new_A[s][l] = row_q[:]
            self.sites[p] = new_A

            # Absorb R (r_new x chi_r) into left of site p+1
            B = self.sites[p + 1]
            chi_r2 = len(B[0][0])
            new_B = [
                [
                    [sum(R[i][k] * B[s][k][j] for k in range(chi_r)) for j in range(chi_r2)]
                    for i in range(r_new)
                ]
                for s in range(d)
            ]
            self.sites[p + 1] = new_B

        # 2. Right-to-left SVD truncation sweep: sites L-1 down to 1
        for p in range(L - 1, 0, -1):
            A = self.sites[p]
            chi_l = len(A[0])
            chi_r = len(A[0][0])
            # Reshape to chi_l x (d * chi_r)
            M = []
            for l in range(chi_l):
                row = []
                for s in range(d):
                    row.extend(A[s][l])
                M.append(row)

            L_mat, QR, svals, disc_frac = svd_right_truncate(M, self.chi_max, tol=1e-12)
            if disc_frac > self.max_trunc_err:
                self.max_trunc_err = disc_frac
            self.cum_trunc_err += disc_frac

            if record_spectrum and len(svals) > 0 and svals[0] > 1e-15:
                rk, ent, eff = schmidt_metrics(svals)
                if ent > self.peak_entropy:
                    self.peak_entropy = ent
                    self.peak_rank = rk
                    self.peak_eff_rank = eff
                    self.peak_svals = svals[:12]

            k_new = len(QR)
            if k_new > self.max_bond:
                self.max_bond = k_new

            # Rebuild A_p from QR (k_new x (d * chi_r))
            new_A = [[[0.0] * chi_r for _ in range(k_new)] for _ in range(d)]
            for i in range(k_new):
                row_qr = QR[i]
                for s in range(d):
                    new_A[s][i] = row_qr[s * chi_r : (s + 1) * chi_r]
            self.sites[p] = new_A

            # Absorb L_mat (chi_l x k_new) into right of site p-1
            B = self.sites[p - 1]
            chi_l_prev = len(B[0])
            new_B = [
                [
                    [sum(B[s][i][t] * L_mat[t][j] for t in range(chi_l)) for j in range(k_new)]
                    for i in range(chi_l_prev)
                ]
                for s in range(d)
            ]
            self.sites[p - 1] = new_B

        # 3. Normalize center site 0 to track scale cleanly
        A0 = self.sites[0]
        nrm2 = 0.0
        for s in range(d):
            for row in A0[s]:
                for val in row:
                    nrm2 += val * val
        nrm = math.sqrt(nrm2)
        if nrm <= 1e-15:
            self.is_zero = True
            self.scale = 0.0
            return
        inv = 1.0 / nrm
        for s in range(d):
            for row in A0[s]:
                for j in range(len(row)):
                    row[j] *= inv
        self.scale *= nrm

    def apply_forbidden(self, forbidden: Sequence[Tuple[int, int]]):
        """
        Apply projector I - prod_{(v, bad_val)} |bad_val><bad_val| to the MPS.
        Every variable v in forbidden must currently be in self.vars.
        """
        if self.is_zero:
            return
        pos_map = {v: p for p, v in enumerate(self.vars)}
        items = sorted((pos_map[v], bad) for v, bad in forbidden)
        if len(items) == 1:
            p, bad = items[0]
            A = self.sites[p]
            chi_l = len(A[0])
            chi_r = len(A[0][0])
            A[bad] = [[0.0] * chi_r for _ in range(chi_l)]
            self._canonicalize_and_compress()
            return

        l_pos = items[0][0]
        r_pos = items[-1][0]
        forb_dict = dict(items)
        d = self.d

        for p in range(l_pos, r_pos + 1):
            A = self.sites[p]
            chi_l = len(A[0])
            chi_r = len(A[0][0])
            has_forb = p in forb_dict
            bad_val = forb_dict.get(p, -1)

            if p == l_pos:
                # Shape: chi_l x (2 * chi_r), block [A, -B]
                new_A = []
                for s in range(d):
                    mat = []
                    for i in range(chi_l):
                        row_a = A[s][i]
                        if not has_forb or s == bad_val:
                            row_b = [-x for x in row_a]
                        else:
                            row_b = [0.0] * chi_r
                        mat.append(row_a + row_b)
                    new_A.append(mat)
                self.sites[p] = new_A
            elif p == r_pos:
                # Shape: (2 * chi_l) x chi_r, block [A; B]
                new_A = []
                for s in range(d):
                    top = [row[:] for row in A[s]]
                    if not has_forb or s == bad_val:
                        bot = [row[:] for row in A[s]]
                    else:
                        bot = [[0.0] * chi_r for _ in range(chi_l)]
                    new_A.append(top + bot)
                self.sites[p] = new_A
            else:
                # Interior: block diag(A, B), shape (2 * chi_l) x (2 * chi_r)
                new_A = []
                zeros_r = [0.0] * chi_r
                for s in range(d):
                    mat = []
                    for i in range(chi_l):
                        mat.append(A[s][i] + zeros_r)
                    for i in range(chi_l):
                        if not has_forb or s == bad_val:
                            mat.append(zeros_r + A[s][i])
                        else:
                            mat.append(zeros_r + zeros_r)
                    new_A.append(mat)
                self.sites[p] = new_A

        self._canonicalize_and_compress()

    def trace_out_variable(self, v: int):
        """Sum out closed variable v (contract physical index with [1,...,1])."""
        pos = self.vars.index(v)
        self.vars.pop(pos)
        A = self.sites.pop(pos)
        if self.is_zero:
            return
        d = self.d
        chi_l = len(A[0])
        chi_r = len(A[0][0])
        M = [[sum(A[s][i][j] for s in range(d)) for j in range(chi_r)] for i in range(chi_l)]

        if not self.sites:
            self.scale *= M[0][0]
            if abs(self.scale) <= 1e-15:
                self.is_zero = True
                self.scale = 0.0
            return

        if pos > 0:
            # Absorb M into right of site pos - 1
            B = self.sites[pos - 1]
            chi_l_prev = len(B[0])
            new_B = [
                [
                    [sum(B[s][i][t] * M[t][j] for t in range(chi_l)) for j in range(chi_r)]
                    for i in range(chi_l_prev)
                ]
                for s in range(d)
            ]
            self.sites[pos - 1] = new_B
        else:
            # Absorb M into left of site 0
            B = self.sites[0]
            chi_r_nxt = len(B[0][0])
            new_B = [
                [
                    [sum(M[i][t] * B[s][t][j] for t in range(chi_r)) for j in range(chi_r_nxt)]
                    for i in range(chi_l)
                ]
                for s in range(d)
            ]
            self.sites[0] = new_B

    def final_scalar(self) -> float:
        if self.is_zero:
            return 0.0
        while self.vars:
            self.trace_out_variable(self.vars[-1])
        return self.scale


def run_frontier_mps(
    n_vars: int,
    forbidden_constraints: Sequence[Sequence[Tuple[int, int]]],
    d: int = 2,
    chi_max: int = 16,
    var_order: Optional[Sequence[int]] = None,
) -> MPSResult:
    """
    Sequential Frontier-MPS contraction with SVD truncation to chi_max.
    forbidden_constraints: list of constraints, each is [(v0, bad0), (v1, bad1), ...].
    """
    t0 = time.perf_counter()
    hyperedges = [[v for v, _ in c] for c in forbidden_constraints]
    if var_order is None:
        order = rcm_ordering(n_vars, hyperedges)
    else:
        order = list(var_order)
    rank_of = {v: idx for idx, v in enumerate(order)}

    # Group constraints by their rightmost variable in `order`
    by_last: List[List[Sequence[Tuple[int, int]]]] = [[] for _ in range(n_vars)]
    rem_deg = [0] * n_vars
    for c in forbidden_constraints:
        if not c:
            continue
        last_idx = max(rank_of[v] for v, _ in c)
        by_last[last_idx].append(c)
        for v, _ in c:
            rem_deg[v] += 1

    mps = FrontierMPS(d=d, chi_max=chi_max)
    for step, v in enumerate(order):
        mps.add_variable(v)
        for c in by_last[step]:
            mps.apply_forbidden(c)
            for cv, _ in c:
                rem_deg[cv] -= 1
            if mps.is_zero:
                break
        if mps.is_zero:
            break
        # Trace out any active frontier variables with no future constraints
        closed = [fv for fv in list(mps.vars) if rem_deg[fv] == 0]
        for fv in closed:
            mps.trace_out_variable(fv)

    val = mps.final_scalar()
    return MPSResult(
        approx_count=val,
        max_frontier_len=mps.max_frontier,
        max_bond_reached=mps.max_bond,
        max_trunc_err=mps.max_trunc_err,
        cum_trunc_err=mps.cum_trunc_err,
        peak_schmidt_rank=mps.peak_rank,
        peak_entropy_bits=mps.peak_entropy,
        peak_eff_rank=mps.peak_eff_rank,
        peak_svals=mps.peak_svals,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def cnf_to_forbidden(clauses: Sequence[Clause]) -> List[List[Tuple[int, int]]]:
    out = []
    for cl in clauses:
        out.append([(abs(lit) - 1, 0 if lit > 0 else 1) for lit in cl])
    return out


def graph_3col_to_forbidden(edges: Sequence[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
    out = []
    for u, v in edges:
        for col in range(3):
            out.append([(u, col), (v, col)])
    return out


# ============================================================================
# 6. SELF-TEST & SANITY CHECKS
# ============================================================================

def run_sanity_checks():
    print("=" * 92)
    print("SANITY CHECKS: Exactness of BP, SP, Exact-TN, and Untruncated Frontier-MPS")
    print("=" * 92)
    # 1. Exact #SAT verification on random 3-SAT (n=10) vs brute force
    nv, cl = p4.generate_random_3sat(10, ratio=4.0, seed=101)
    bf = 0
    for mask in range(1 << nv):
        ok = True
        for c in cl:
            sat = False
            for lit in c:
                bit = (mask >> (abs(lit) - 1)) & 1
                if (lit > 0 and bit == 1) or (lit < 0 and bit == 0):
                    sat = True
                    break
            if not sat:
                ok = False
                break
        if ok:
            bf += 1
    tn = exact_tensor_contraction(nv, cnf_to_factors(nv, cl), domain_size=2)
    mps = run_frontier_mps(nv, cnf_to_forbidden(cl), d=2, chi_max=256)
    print(f"Random 3-SAT (n=10, a=4.0): BruteForce={bf}, ExactTN={tn.exact_count}, MPS(chi=256)={mps.approx_count:.6f}")
    assert tn.exact_count == bf
    assert abs(mps.approx_count - bf) < 1e-6

    # 2. Tseitin-Prism V=8 (E=12): SAT (#SAT = 2^{E-V+1} = 2^5 = 32) vs UNSAT (#SAT = 0)
    nv_s, cl_s = generate_tseitin_prism(8, seed=42, unsat=False)
    nv_u, cl_u = generate_tseitin_prism(8, seed=42, unsat=True)
    tn_s = exact_tensor_contraction(nv_s, cnf_to_factors(nv_s, cl_s), domain_size=2)
    tn_u = exact_tensor_contraction(nv_u, cnf_to_factors(nv_u, cl_u), domain_size=2)
    mps_s = run_frontier_mps(nv_s, cnf_to_forbidden(cl_s), d=2, chi_max=32)
    mps_u = run_frontier_mps(nv_u, cnf_to_forbidden(cl_u), d=2, chi_max=32)
    print(f"Tseitin-Prism V=8 SAT  : Expected=32, ExactTN={tn_s.exact_count}, MPS(chi=32)={mps_s.approx_count:.6f}")
    print(f"Tseitin-Prism V=8 UNSAT: Expected=0,  ExactTN={tn_u.exact_count}, MPS(chi=32)={mps_u.approx_count:.6f}")
    assert tn_s.exact_count == 32 and tn_u.exact_count == 0
    assert abs(mps_s.approx_count - 32.0) < 1e-6 and abs(mps_u.approx_count) < 1e-6

    # 3. Grötzsch 3-coloring (native 3-state Potts TN & MPS)
    ng, eg = grotzsch_graph()
    tn_g = exact_tensor_contraction(ng, graph_3col_to_factors(ng, eg), domain_size=3)
    mps_g = run_frontier_mps(ng, graph_3col_to_forbidden(eg), d=3, chi_max=256)
    print(f"Grötzsch 3-COL (11v,20e): Expected=0, ExactTN={tn_g.exact_count} (w={tn_g.induced_width}), MPS(chi=256)={mps_g.approx_count:.6f}")
    assert tn_g.exact_count == 0 and abs(mps_g.approx_count) < 1e-6
    print("ALL SANITY CHECKS PASSED.\n")


# ============================================================================
# 7. MAIN EXPERIMENTS
# ============================================================================

def exp1_phase_transition():
    print("=" * 92)
    print("EXP 1: RANDOM 3-SAT PHASE TRANSITION — BP (RS) vs SP (1-RSB) vs SID vs WalkSAT vs CDCL")
    print("=" * 92)
    alphas = [3.5, 4.0, 4.15, 4.20, 4.25, 4.267, 4.4, 5.0]

    for n, n_inst, run_cdcl in [(60, 12, True), (100, 10, True), (150, 8, True)]:
        print(f"\n--- n = {n} ({n_inst} random 3-SAT instances per alpha) ---")
        header = (
            f"{'alpha':>6} | {'SAT%':>5} | {'BP_c%':>5} {'S_BP/n':>7} | "
            f"{'SP_c%':>5} {'Triv%':>5} {'1RSB%':>5} {'Sig/n(all)':>10} {'Sig/n(nt)':>9} {'Froz':>5} | "
            f"{'SID%':>5} {'WS%':>5} {'CDCL%':>5} | {'t_SID':>6} {'t_WS':>6} {'t_CDCL':>6}"
        )
        print(header)
        print("-" * len(header))

        for alpha in alphas:
            sat_known = 0
            bp_conv = 0
            bp_ents = []
            sp_conv = 0
            sp_triv = 0
            sp_nt = 0
            sig_all = []
            sig_nt = []
            froz_vals = []
            sid_sat = 0
            ws_sat = 0
            cdcl_sat = 0
            cdcl_done = 0
            t_sids, t_wss, t_cdcls = [], [], []

            for k in range(n_inst):
                seed = 10000 + n * 100 + int(round(alpha * 1000)) + k
                nv, cl = p4.generate_random_3sat(n, ratio=alpha, seed=seed)
                cl = fa.canonicalize_clauses(cl)
                fg = FactorGraph(cl, num_vars_hint=nv)

                bp = run_bp(fg, max_iters=200, tol=1e-3, seed=seed + 1)
                if bp.converged:
                    bp_conv += 1
                    if bp.entropy_per_var is not None:
                        bp_ents.append(bp.entropy_per_var)

                sp = run_sp(fg, max_iters=250, tol=1e-3, seed=seed + 2)
                if sp.converged:
                    sp_conv += 1
                    if sp.sigma_per_var is not None:
                        sig_all.append(sp.sigma_per_var)
                    if sp.trivial_fp:
                        sp_triv += 1
                    else:
                        sp_nt += 1
                        if sp.sigma_per_var is not None:
                            sig_nt.append(sp.sigma_per_var)
                    froz_vals.append(sp.mean_frozen)

                sid = run_sid(nv, cl, sp_max_iters=150, walksat_flips=30000, batch_frac=0.02, seed=seed + 3)
                t_sids.append(sid.elapsed_ms)
                if sid.status == "SAT":
                    sid_sat += 1

                ws_ok, _, _, ws_ms = run_walksat(nv, cl, max_flips=30000, seed=seed + 4)
                t_wss.append(ws_ms)
                if ws_ok:
                    ws_sat += 1

                is_sat = (sid.status == "SAT") or ws_ok
                if run_cdcl:
                    cr = p4.solve_cdcl_hybrid(nv, cl, max_conflicts=30000, timeout_sec=1.5)
                    t_cdcls.append(cr.elapsed_ms)
                    if cr.status in ("SAT", "UNSAT"):
                        cdcl_done += 1
                    if cr.status == "SAT":
                        cdcl_sat += 1
                        is_sat = True
                if is_sat:
                    sat_known += 1

            s_bp_str = f"{statistics.mean(bp_ents):+7.4f}" if bp_ents else "    N/A"
            sig_a_str = f"{statistics.mean(sig_all):+10.5f}" if sig_all else "       N/A"
            sig_n_str = f"{statistics.mean(sig_nt):+9.5f}" if sig_nt else "      N/A"
            froz_str = f"{statistics.mean(froz_vals):5.2f}" if froz_vals else "  N/A"
            cdcl_pct = f"{100.0 * cdcl_sat / n_inst:5.1f}"
            print(
                f"{alpha:6.3f} | {100.0*sat_known/n_inst:5.1f} | "
                f"{100.0*bp_conv/n_inst:5.1f} {s_bp_str} | "
                f"{100.0*sp_conv/n_inst:5.1f} {100.0*sp_triv/n_inst:5.1f} {100.0*sp_nt/n_inst:5.1f} "
                f"{sig_a_str} {sig_n_str} {froz_str} | "
                f"{100.0*sid_sat/n_inst:5.1f} {100.0*ws_sat/n_inst:5.1f} {cdcl_pct} | "
                f"{statistics.median(t_sids):6.1f} {statistics.median(t_wss):6.1f} {statistics.median(t_cdcls):6.1f}"
            )

    # Large-n scaling showcase: SID vs WalkSAT vs CDCL at alpha = 4.20 (deep in hard clustered SAT phase!)
    print("\n--- Large-n Scaling Showcase at alpha = 4.20 (Hard Clustered SAT Phase): SID vs WalkSAT vs CDCL ---")
    print(f"{'n':>5} {'inst':>4} | {'SP_c%':>5} {'Sig/n':>9} | {'SID%':>5} {'t_SID(ms)':>10} | {'WS%':>5} {'t_WS(ms)':>10} | {'CDCL%':>5} {'t_CDCL(ms)':>10}")
    print("-" * 86)
    for n, n_inst, bfrac in [(150, 5, 0.01), (300, 5, 0.008), (600, 4, 0.008), (1000, 3, 0.008)]:
        sp_c = 0
        sigs = []
        sid_ok = 0
        ws_ok_c = 0
        cdcl_ok = 0
        t_s, t_w, t_c = [], [], []
        for k in range(n_inst):
            seed = 61000 + n * 10 + k
            nv, cl = p4.generate_random_3sat(n, ratio=4.20, seed=seed)
            cl = fa.canonicalize_clauses(cl)
            fg = FactorGraph(cl, num_vars_hint=nv)
            sp = run_sp(fg, max_iters=350, tol=1e-3, seed=seed + 1)
            if sp.converged:
                sp_c += 1
                if sp.sigma_per_var is not None:
                    sigs.append(sp.sigma_per_var)
            sid = run_sid(nv, cl, sp_max_iters=300, walksat_flips=80000, batch_frac=bfrac, seed=seed + 2)
            t_s.append(sid.elapsed_ms)
            if sid.status == "SAT":
                sid_ok += 1
            wok, _, _, wms = run_walksat(nv, cl, max_flips=80000, seed=seed + 3)
            t_w.append(wms)
            if wok:
                ws_ok_c += 1
            cr = p4.solve_cdcl_hybrid(nv, cl, max_conflicts=50000, timeout_sec=2.0)
            t_c.append(cr.elapsed_ms)
            if cr.status == "SAT":
                cdcl_ok += 1
        sig_s = f"{statistics.mean(sigs):+9.5f}" if sigs else "      N/A"
        print(
            f"{n:5d} {n_inst:4d} | {100.0*sp_c/n_inst:5.1f} {sig_s} | "
            f"{100.0*sid_ok/n_inst:5.1f} {statistics.median(t_s):10.1f} | "
            f"{100.0*ws_ok_c/n_inst:5.1f} {statistics.median(t_w):10.1f} | "
            f"{100.0*cdcl_ok/n_inst:5.1f} {statistics.median(t_c):10.1f}"
        )


def exp2_sat_vs_unsat_critical():
    print("\n" + "=" * 92)
    print("EXP 2: SAT vs UNSAT DISCRIMINATION AT CRITICAL THRESHOLD (n = 60, m/n = 4.26)")
    print("=" * 92)
    target_each = 25
    sat_insts = []
    unsat_insts = []
    seed = 50000
    while len(sat_insts) < target_each or len(unsat_insts) < target_each:
        nv, cl = p4.generate_random_3sat(60, ratio=4.26, seed=seed)
        cl = fa.canonicalize_clauses(cl)
        cr = p4.solve_cdcl_hybrid(nv, cl, max_conflicts=50000, timeout_sec=3.0)
        if cr.status == "SAT" and len(sat_insts) < target_each:
            sat_insts.append((seed, nv, cl, cr))
        elif cr.status == "UNSAT" and len(unsat_insts) < target_each:
            unsat_insts.append((seed, nv, cl, cr))
        seed += 1

    def eval_group(label: str, group):
        bp_c = 0
        bp_ent = []
        sp_c = 0
        sp_triv = 0
        sp_nt_pos = 0
        sp_nt_neg = 0
        sp_nonconv = 0
        sigs = []
        sid_ok = 0
        ws_ok = 0
        cdcl_ms = []
        sid_ms = []
        ws_ms = []
        fp_examples = []  # interesting misclassifications

        for sd, nv, cl, cr in group:
            fg = FactorGraph(cl, num_vars_hint=nv)
            bp = run_bp(fg, max_iters=250, tol=1e-4, seed=sd + 1)
            sp = run_sp(fg, max_iters=300, tol=1e-4, seed=sd + 2)
            sid = run_sid(nv, cl, sp_max_iters=150, walksat_flips=30000, batch_frac=0.02, seed=sd + 3)
            wok, _, _, wms = run_walksat(nv, cl, max_flips=30000, seed=sd + 4)

            cdcl_ms.append(cr.elapsed_ms)
            sid_ms.append(sid.elapsed_ms)
            ws_ms.append(wms)
            if sid.status == "SAT":
                sid_ok += 1
            if wok:
                ws_ok += 1

            if bp.converged:
                bp_c += 1
                if bp.entropy_per_var is not None:
                    bp_ent.append(bp.entropy_per_var)

            if not sp.converged or sp.contradiction:
                sp_nonconv += 1
                if label == "SAT":
                    fp_examples.append((sd, "NONCONV/CONTRA", None, sp.max_diff))
            else:
                sp_c += 1
                if sp.sigma_per_var is not None:
                    sigs.append(sp.sigma_per_var)
                if sp.trivial_fp:
                    sp_triv += 1
                    if label == "UNSAT":
                        fp_examples.append((sd, "TRIVIAL_FP(Sig=0)", 0.0, sp.max_diff))
                else:
                    if sp.sigma_per_var is not None and sp.sigma_per_var >= 0.0:
                        sp_nt_pos += 1
                        if label == "UNSAT":
                            fp_examples.append((sd, "NT_SIG>=0", sp.sigma_per_var, sp.max_diff))
                    else:
                        sp_nt_neg += 1
                        if label == "SAT":
                            fp_examples.append((sd, "NT_SIG<0", sp.sigma_per_var, sp.max_diff))

        return {
            "label": label,
            "n": len(group),
            "bp_c": bp_c,
            "bp_ent": bp_ent,
            "sp_c": sp_c,
            "sp_triv": sp_triv,
            "sp_nt_pos": sp_nt_pos,
            "sp_nt_neg": sp_nt_neg,
            "sp_nonconv": sp_nonconv,
            "sigs": sigs,
            "sid_ok": sid_ok,
            "ws_ok": ws_ok,
            "cdcl_ms": statistics.median(cdcl_ms),
            "sid_ms": statistics.median(sid_ms),
            "ws_ms": statistics.median(ws_ms),
            "examples": fp_examples,
        }

    gs = eval_group("SAT", sat_insts)
    gu = eval_group("UNSAT", unsat_insts)

    print(
        f"{'Group':<6} {'N':>3} | {'BP_c':>4} {'S_BP/n':>8} | "
        f"{'SP_c':>4} {'Triv':>4} {'NT+':>4} {'NT-':>4} {'NC':>4} | "
        f"{'mean_Sig/n':>10} {'med_Sig/n':>10} | {'SID':>3} {'WS':>3} | {'t_CDCL':>6} {'t_SID':>6}"
    )
    print("-" * 108)
    for g in (gs, gu):
        s_bp = f"{statistics.mean(g['bp_ent']):+8.4f}" if g["bp_ent"] else "     N/A"
        msig = f"{statistics.mean(g['sigs']):+10.5f}" if g["sigs"] else "       N/A"
        mdsig = f"{statistics.median(g['sigs']):+10.5f}" if g["sigs"] else "       N/A"
        print(
            f"{g['label']:<6} {g['n']:3d} | {g['bp_c']:4d} {s_bp} | "
            f"{g['sp_c']:4d} {g['sp_triv']:4d} {g['sp_nt_pos']:4d} {g['sp_nt_neg']:4d} {g['sp_nonconv']:4d} | "
            f"{msig} {mdsig} | {g['sid_ok']:3d} {g['ws_ok']:3d} | {g['cdcl_ms']:6.1f} {g['sid_ms']:6.1f}"
        )

    # Confusion matrices for empirical UNSAT detectors
    # Detector A: flag UNSAT if (non-conv OR contradiction OR Sigma < 0)
    tp_a = gu["sp_nonconv"] + gu["sp_nt_neg"]
    fn_a = gu["sp_triv"] + gu["sp_nt_pos"]
    fp_a = gs["sp_nonconv"] + gs["sp_nt_neg"]
    tn_a = gs["sp_triv"] + gs["sp_nt_pos"]

    # Detector B: flag UNSAT if (non-conv OR contradiction)
    tp_b = gu["sp_nonconv"]
    fn_b = gu["sp_c"]
    fp_b = gs["sp_nonconv"]
    tn_b = gs["sp_c"]

    print("\nEmpirical UNSAT Detector Analysis (25 SAT vs 25 UNSAT, n=60, alpha=4.26):")
    print(
        f"  Detector A [UNSAT iff (SP non-conv OR Sigma < 0)]: "
        f"TP={tp_a}/25 ({100*tp_a/25:.1f}%), FP={fp_a}/25 ({100*fp_a/25:.1f}%), "
        f"FN={fn_a}/25 ({100*fn_a/25:.1f}%), Acc={100*(tp_a+tn_a)/50:.1f}%"
    )
    print(
        f"  Detector B [UNSAT iff (SP non-conv / contra)]    : "
        f"TP={tp_b}/25 ({100*tp_b/25:.1f}%), FP={fp_b}/25 ({100*fp_b/25:.1f}%), "
        f"FN={fn_b}/25 ({100*fn_b/25:.1f}%), Acc={100*(tp_b+tn_b)/50:.1f}%"
    )
    print(f"  Concrete FALSE POSITIVES (SAT flagged as UNSAT by Detector A): {gs['examples'][:5]}")
    print(f"  Concrete FALSE NEGATIVES (UNSAT missed as SAT by Detector A) : {gu['examples'][:5]}")


def exp3_structured_graphs():
    print("\n" + "=" * 92)
    print("EXP 3: BP (RS) & SP (1-RSB) ON STRUCTURED GRAPHS (SHORT CYCLES & GLOBAL PARITY)")
    print("=" * 92)
    ng, eg = grotzsch_graph()
    suite = [
        ("Tseitin-Exp V=10 SAT", *p4.generate_tseitin(10, seed=42, unsat=False), "SAT"),
        ("Tseitin-Exp V=10 UNSAT", *p4.generate_tseitin(10, seed=42, unsat=True), "UNSAT"),
        ("Tseitin-Exp V=16 SAT", *p4.generate_tseitin(16, seed=42, unsat=False), "SAT"),
        ("Tseitin-Exp V=16 UNSAT", *p4.generate_tseitin(16, seed=42, unsat=True), "UNSAT"),
        ("Tseitin-Prism V=12 SAT", *generate_tseitin_prism(12, seed=42, unsat=False), "SAT"),
        ("Tseitin-Prism V=12 UNSAT", *generate_tseitin_prism(12, seed=42, unsat=True), "UNSAT"),
        ("Lifted-Tseitin V=10 k=3", *p4.generate_lifted_tseitin(10, 3, 2, "AND", seed=42, unsat=True), "UNSAT"),
        ("Grötzsch 3-COL (noAMO)", *fa.generate_graph_3col_cnf(ng, eg, with_amo=False), "UNSAT"),
        ("Grötzsch 3-COL (+AMO)", *fa.generate_graph_3col_cnf(ng, eg, with_amo=True), "UNSAT"),
        ("PHP_4 (5->4)", *p4.generate_php(4), "UNSAT"),
        ("PHP_5 (6->5)", *p4.generate_php(5), "UNSAT"),
        ("PHP_6 (7->6)", *p4.generate_php(6), "UNSAT"),
    ]

    header = (
        f"{'Instance':<25} {'n':>3} {'m':>4} {'True':>5} | "
        f"{'BP_c':>4} {'BP_it':>5} {'S_BP/n':>8} {'BP_pol':>6} | "
        f"{'SP_c':>4} {'SP_it':>5} {'Triv':>4} {'mean_e':>6} {'Sig/n':>9} {'SID':>12}"
    )
    print(header)
    print("-" * len(header))
    for name, nv, cl, truth in suite:
        cl = fa.canonicalize_clauses(cl)
        fg = FactorGraph(cl, num_vars_hint=nv)
        bp = run_bp(fg, max_iters=400, tol=1e-5, seed=101)
        sp = run_sp(fg, max_iters=400, tol=1e-5, seed=202)
        sid = run_sid(nv, cl, sp_max_iters=250, walksat_flips=10000, batch_frac=0.05, seed=303)
        sbp = f"{bp.entropy_per_var:+8.4f}" if bp.entropy_per_var is not None else "  CONTRA"
        sig = f"{sp.sigma_per_var:+9.5f}" if sp.sigma_per_var is not None else "   UNDEF"
        print(
            f"{name:<25} {nv:3d} {len(cl):4d} {truth:>5} | "
            f"{'YES' if bp.converged else 'NO':>4} {bp.iters:5d} {sbp} {bp.mean_polarization:6.3f} | "
            f"{'YES' if sp.converged else 'NO':>4} {sp.iters:5d} {'YES' if sp.trivial_fp else 'NO':>4} "
            f"{sp.mean_eta:6.3f} {sig} {sid.status:>12}"
        )


def exp4_exact_tn_and_entanglement():
    print("\n" + "=" * 92)
    print("EXP 4: EXACT TENSOR NETWORK #SAT CONTRACTION & SCHMIDT ENTANGLEMENT (AREA vs VOLUME LAW)")
    print("=" * 92)

    header = (
        f"{'Instance':<28} {'n':>3} {'m':>4} | {'#SAT':>9} | {'w_ind':>5} {'w_frt':>5} {'chi_ex':>8} | "
        f"{'rk_S':>4} {'S_vN(b)':>7} {'2^S_vN':>7} {'t(ms)':>7}"
    )
    print(header)
    print("-" * len(header))

    # A. Tseitin-Prism (low treewidth -> Area Law!)
    for V in [6, 8, 10, 12, 16, 20]:
        for unsat in [True, False]:
            if V > 12 and not unsat:
                continue
            nv, cl = generate_tseitin_prism(V, seed=42, unsat=unsat)
            res = exact_tensor_contraction(nv, cnf_to_factors(nv, cl), domain_size=2)
            lbl = f"Tseitin-Prism V={V} {'UNSAT' if unsat else 'SAT'}"
            print(
                f"{lbl:<28} {nv:3d} {len(cl):4d} | {str(res.exact_count):>9} | "
                f"{res.induced_width:5d} {res.max_front_width:5d} {res.max_bond_dim:8d} | "
                f"{res.peak_schmidt_rank:4d} {res.peak_entropy_bits:7.3f} {res.peak_eff_rank:7.2f} {res.elapsed_ms:7.1f}"
            )

    print("-" * len(header))
    # B. Tseitin-Expander (random 3-regular -> Volume Law, tw = Omega(n)!)
    for V in [6, 8, 10, 12, 14, 16]:
        nv, cl = p4.generate_tseitin(V, seed=42, unsat=True)
        res = exact_tensor_contraction(nv, cnf_to_factors(nv, cl), domain_size=2, max_table_entries=2**16)
        lbl = f"Tseitin-Expander V={V} UNSAT"
        cnt_s = "SKIP(MEM)" if res.skipped_too_large else str(res.exact_count)
        print(
            f"{lbl:<28} {nv:3d} {len(cl):4d} | {cnt_s:>9} | "
            f"{res.induced_width:5d} {res.max_front_width:5d} {res.max_bond_dim:8d} | "
            f"{res.peak_schmidt_rank:4d} {res.peak_entropy_bits:7.3f} {res.peak_eff_rank:7.2f} {res.elapsed_ms:7.1f}"
        )

    print("-" * len(header))
    # C. Grötzsch 3-coloring (native 3-state Potts TN AND Boolean CNF TN width)
    ng, eg = grotzsch_graph()
    res_g3 = exact_tensor_contraction(ng, graph_3col_to_factors(ng, eg), domain_size=3)
    print(
        f"{'Grötzsch 3-COL (q=3 Potts)':<28} {ng:3d} {len(eg):4d} | {str(res_g3.exact_count):>9} | "
        f"{res_g3.induced_width:5d} {res_g3.max_front_width:5d} {res_g3.max_bond_dim:8d} | "
        f"{res_g3.peak_schmidt_rank:4d} {res_g3.peak_entropy_bits:7.3f} {res_g3.peak_eff_rank:7.2f} {res_g3.elapsed_ms:7.1f}"
    )
    nv_gc, cl_gc = fa.generate_graph_3col_cnf(ng, eg, with_amo=True)
    res_gc = exact_tensor_contraction(nv_gc, cnf_to_factors(nv_gc, cl_gc), domain_size=2, max_table_entries=2**17)
    cnt_gc = "SKIP(MEM)" if res_gc.skipped_too_large else str(res_gc.exact_count)
    print(
        f"{'Grötzsch 3-COL (CNF+AMO)':<28} {nv_gc:3d} {len(cl_gc):4d} | {cnt_gc:>9} | "
        f"{res_gc.induced_width:5d} {res_gc.max_front_width:5d} {res_gc.max_bond_dim:8d} | "
        f"{res_gc.peak_schmidt_rank:4d} {res_gc.peak_entropy_bits:7.3f} {res_gc.peak_eff_rank:7.2f} {res_gc.elapsed_ms:7.1f}"
    )

    print("-" * len(header))
    # D. Random 3-SAT at m/n = 4.26, n = 10, 14, 18, 22 (average over 5 instances each)
    for n in [10, 14, 18, 22]:
        ws, frts, rks, ents, effs, ts = [], [], [], [], [], []
        n_unsat = 0
        n_skip = 0
        for k in range(5):
            seed = 80000 + n * 10 + k
            nv, cl = p4.generate_random_3sat(n, ratio=4.26, seed=seed)
            cl = fa.canonicalize_clauses(cl)
            res = exact_tensor_contraction(nv, cnf_to_factors(nv, cl), domain_size=2, max_table_entries=2**16)
            ws.append(res.induced_width)
            frts.append(res.max_front_width)
            ts.append(res.elapsed_ms)
            if res.skipped_too_large:
                n_skip += 1
            else:
                if res.exact_count == 0:
                    n_unsat += 1
                if res.peak_schmidt_rank > 0:
                    rks.append(res.peak_schmidt_rank)
                    ents.append(res.peak_entropy_bits)
                    effs.append(res.peak_eff_rank)
        mean_w = statistics.mean(ws)
        mean_frt = statistics.mean(frts)
        chi_avg = int(round(2.0 ** mean_frt))
        rk_s = f"{statistics.mean(rks):4.1f}" if rks else " N/A"
        ent_s = f"{statistics.mean(ents):7.3f}" if ents else "    N/A"
        eff_s = f"{statistics.mean(effs):7.2f}" if effs else "    N/A"
        lbl = f"Rand3SAT n={n} a=4.26 (5x)"
        cnt_lbl = f"{n_unsat}U/{5-n_unsat-n_skip}S" if n_skip == 0 else f"{n_skip}SKIP"
        print(
            f"{lbl:<28} {n:3d} {int(round(4.26*n)):4d} | {cnt_lbl:>9} | "
            f"{mean_w:5.1f} {mean_frt:5.1f} {chi_avg:8d} | "
            f"{rk_s:>4} {ent_s} {eff_s} {statistics.mean(ts):7.1f}"
        )


    # E. Asymptotic Treewidth Scaling: Tseitin-Prism vs Tseitin-Expander (V = 8..50)
    print("\n--- Tseitin-Prism vs Tseitin-Expander Induced Treewidth Scaling (V = 8..50) ---")
    print(f"{'V':>3} {'E=n':>4} | {'Prism w_ind':>11} {'Prism chi':>10} | {'Exp w_ind (5x)':>14} {'Exp chi_max':>12}")
    print("-" * 68)
    for V in [8, 12, 16, 20, 24, 30, 40, 50]:
        nv_p, cl_p = generate_tseitin_prism(V, seed=42, unsat=True)
        _, wp = min_fill_ordering(nv_p, [[abs(l) - 1 for l in c] for c in cl_p])
        we_list = []
        for s in range(5):
            nv_e, cl_e = p4.generate_tseitin(V, seed=42 + s, unsat=True)
            _, we = min_fill_ordering(nv_e, [[abs(l) - 1 for l in c] for c in cl_e])
            we_list.append(we)
        print(f"{V:3d} {nv_p:4d} | {wp:11d} {2**wp:10d} | {statistics.mean(we_list):14.1f} {2**max(we_list):12d}")


def exp5_svd_mps_compression():
    print("\n" + "=" * 92)
    print("EXP 5: APPROXIMATE SVD-COMPRESSED FRONTIER-MPS (chi_max = 4, 8, 16, 32) — #SAT = 0 vs > 0")
    print("=" * 92)

    chis = [4, 8, 16, 32]

    # Part A: Structured instances (Tseitin-Prism, Tseitin-Expander, Grötzsch 3-COL)
    print("\n--- Part A: Structured Formulas (Prism Area-Law vs Expander Volume-Law vs Grötzsch) ---")
    header_a = (
        f"{'Instance':<26} {'Exact':>6} | "
        + " | ".join(f"{'chi='+str(c):>10}" for c in chis)
        + f" | {'S_vN(32)':>8} {'sig_ratio':>9}"
    )
    print(header_a)
    print("-" * len(header_a))

    struct_cases = []
    for V, unsat in [(12, True), (12, False), (16, True)]:
        nv, cl = generate_tseitin_prism(V, seed=42, unsat=unsat)
        ex = 0 if unsat else (1 << (nv - V + 1))
        struct_cases.append((f"Tseitin-Prism V={V} {'U' if unsat else 'S'}", nv, cnf_to_forbidden(cl), 2, ex))

    for V, unsat in [(10, True), (10, False), (12, True)]:
        nv, cl = p4.generate_tseitin(V, seed=42, unsat=unsat)
        ex = 0 if unsat else (1 << (nv - V + 1))
        struct_cases.append((f"Tseitin-Exp V={V} {'U' if unsat else 'S'}", nv, cnf_to_forbidden(cl), 2, ex))

    ng, eg = grotzsch_graph()
    struct_cases.append(("Grötzsch 3-COL (q=3)", ng, graph_3col_to_forbidden(eg), 3, 0))

    # Larger Tseitin-Prism vs Tseitin-Expander (V = 20, 24, 30) to expose stabilizer volume-law collapse
    for V in [20, 24, 30]:
        nv_p, cl_p = generate_tseitin_prism(V, seed=42, unsat=True)
        struct_cases.append((f"Tseitin-Prism V={V} U", nv_p, cnf_to_forbidden(cl_p), 2, 0))
        best_e = None
        for s in range(5):
            nv_e, cl_e = p4.generate_tseitin(V, seed=42 + s, unsat=True)
            _, we = min_fill_ordering(nv_e, [[abs(l) - 1 for l in c] for c in cl_e])
            if best_e is None or we > best_e[0]:
                best_e = (we, nv_e, cl_e)
        we, nv_e, cl_e = best_e
        struct_cases.append((f"Tseitin-Exp V={V} (w={we}) U", nv_e, cnf_to_forbidden(cl_e), 2, 0))

    for name, nv, forbs, d, ex in struct_cases:
        vals = []
        last_res = None
        for chi in chis:
            r = run_frontier_mps(nv, forbs, d=d, chi_max=chi)
            vals.append(r.approx_count)
            last_res = r
        sv = last_res.peak_svals
        ratio = (sv[min(7, len(sv) - 1)] / sv[0]) if (len(sv) >= 2 and sv[0] > 1e-15) else 0.0
        val_str = " | ".join(f"{v:10.3f}" for v in vals)
        print(f"{name:<26} {ex:6d} | {val_str} | {last_res.peak_entropy_bits:8.3f} {ratio:9.4f}")

    # Part B: Random 3-SAT (m/n = 4.26, n = 10, 14, 18, 22) — balanced SAT & UNSAT!
    print("\n--- Part B: Random 3-SAT (m/n = 4.26) — SAT vs UNSAT Discrimination under SVD Compression ---")
    header_b = (
        f"{'n':>3} {'Type':<5} {'#':>2} {'Ex_med':>7} | "
        f"{'chi=4 (med|max)':>17} | {'chi=8 (med|max)':>17} | {'chi=16 (med|max)':>17} | {'chi=32 (med|max)':>17} | "
        f"{'S_vN':>5} {'s8/s1':>6}"
    )
    print(header_b)
    print("-" * len(header_b))

    for n, n_each in [(10, 4), (14, 4), (18, 3), (22, 3)]:
        sats = []
        unsats = []
        sd = 90000 + n * 100
        while len(sats) < n_each or len(unsats) < n_each:
            nv, cl = p4.generate_random_3sat(n, ratio=4.26, seed=sd)
            cl = fa.canonicalize_clauses(cl)
            # Get exact ground truth count via exact_tensor_contraction or CDCL + brute/TN
            cr = p4.solve_cdcl_hybrid(nv, cl, max_conflicts=50000, timeout_sec=2.0)
            if cr.status == "UNSAT" and len(unsats) < n_each:
                unsats.append((sd, nv, cl, 0))
            elif cr.status == "SAT" and len(sats) < n_each:
                # Get exact #SAT via exact TN if small enough, else CDCL/all-sat
                tn = exact_tensor_contraction(nv, cnf_to_factors(nv, cl), domain_size=2, max_table_entries=2**17)
                ex_cnt = tn.exact_count if tn.exact_count is not None else -1
                sats.append((sd, nv, cl, ex_cnt))
            sd += 1

        cached_results: Dict[int, Dict[int, MPSResult]] = {}
        for label, group in [("SAT", sats), ("UNSAT", unsats)]:
            by_chi: Dict[int, List[float]] = {c: [] for c in chis}
            ents = []
            ratios = []
            ex_vals = [x[3] for x in group]
            for sd_i, nv, cl, ex_cnt in group:
                forbs = cnf_to_forbidden(cl)
                cached_results[sd_i] = {}
                for chi in chis:
                    r = run_frontier_mps(nv, forbs, d=2, chi_max=chi)
                    cached_results[sd_i][chi] = r
                    by_chi[chi].append(r.approx_count)
                    if chi == 32:
                        ents.append(r.peak_entropy_bits)
                        sv = r.peak_svals
                        if len(sv) >= 2 and sv[0] > 1e-15:
                            ratios.append(sv[min(7, len(sv) - 1)] / sv[0])

            cols = []
            for chi in chis:
                arr = by_chi[chi]
                if label == "UNSAT":
                    med_v = statistics.median(abs(x) for x in arr)
                    max_v = max(abs(x) for x in arr)
                    cols.append(f"{med_v:7.2f} | {max_v:7.2f}")
                else:
                    med_v = statistics.median(arr)
                    min_v = min(arr)
                    cols.append(f"{med_v:7.2f} | {min_v:7.2f}")
            ex_med_s = f"{statistics.median(ex_vals):7.1f}" if all(v >= 0 for v in ex_vals) else "   >0  "
            ent_s = f"{statistics.mean(ents):5.2f}" if ents else "  N/A"
            rat_s = f"{statistics.mean(ratios):6.3f}" if ratios else "   N/A"
            print(f"{n:3d} {label:<5} {len(group):2d} {ex_med_s} | {' | '.join(cols)} | {ent_s} {rat_s}")

        # Detailed per-instance printout for n=18 and n=22 to show concrete false positives/negatives
        if n in (18, 22):
            print(f"   [Detail n={n}] Individual instances (Exact vs chi=4, 8, 16, 32):")
            for label, group in [("SAT", sats), ("UNSAT", unsats)]:
                for sd_i, nv, cl, ex_cnt in group:
                    vals = [cached_results[sd_i][c].approx_count for c in chis]
                    svals_32 = cached_results[sd_i][32].peak_svals[:8]
                    sv_norm = [round(x / svals_32[0], 3) for x in svals_32] if (svals_32 and svals_32[0] > 1e-15) else []
                    print(
                        f"     seed={sd_i} ({label:<5}, exact={ex_cnt:>4}): "
                        f"chi4={vals[0]:+8.2f}, chi8={vals[1]:+8.2f}, chi16={vals[2]:+8.2f}, chi32={vals[3]:+8.2f} | "
                        f"s/s1={sv_norm}"
                    )


def main():
    t_start = time.perf_counter()
    run_sanity_checks()
    exp1_phase_transition()
    exp2_sat_vs_unsat_critical()
    exp3_structured_graphs()
    exp4_exact_tn_and_entanglement()
    exp5_svd_mps_compression()
    print(f"\nTotal experiment runtime: {time.perf_counter() - t_start:.1f} s")


if __name__ == "__main__":
    main()
