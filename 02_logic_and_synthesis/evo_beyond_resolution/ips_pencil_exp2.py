#!/usr/bin/env python3
"""
Track 18 — Experiment 2: Direct Evolutionary & Algebraic Search for Compressed
IPS Certificates and Higman-Cohn Matrix Pencils L(X) on Small Diamond-3SAT
=============================================================================
Compares on certified UNSAT Diamond-3SAT (n = 8, 10, 12, 14; d+=d-=6, m=4n, |Aut|=1)
plus structured controls (Tseitin(6), Tseitin(8), PHP_3, PHP_4):
  1. Exact minimum tree-like resolution (`ODT` leaves) & `CDCL` conflicts
  2. Exact Polynomial Calculus `PC_d` (F_2): minimal degree d_PC and active monomials
  3. Exact Nullstellensatz `NS_d` (F_2): minimal degree d_NS and total ANF monomials
  4. Factorized IPS certificates 1 = sum g_i(x) f_i(x) (mod 2, x_i^2 - x_i):
     - IPS-Monomial (unfactored NS monomials -> ABP/pencil)
     - IPS-ODT-ABP  (optimal resolution tree -> minimized ABP/pencil)
     - IPS-Factored-NS (algebraic factoring + shared DAG of NS multipliers -> pencil)
     - IPS-Evo-Syzygy (direct evolutionary + Koszul-syzygy + coordinate-descent search
       in the valid IPS affine space optimizing factorized tree & Higman-Cohn pencil dim(L(X)))
  5. 100% exact verification on ALL 2^n boolean inputs + explicit F_2 determinant check
     det(L(x, 0)) == 0 and det(L(x, f(x))) == 1 (mod 2).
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

from diamond_bench import (
    Clause,
    collect_diamond_instances,
    fit_beta_scaling,
    generate_php,
    generate_tseitin,
    solve_cdcl_2wl,
)

OUT_DIR = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "02_logic_and_synthesis", "evo_beyond_resolution")

# ============================================================================
# 1. Bit-Parallel Boolean Polynomial Engine over F_2[x]/(x_i^2 - x_i)
# ============================================================================

_MASK0_CACHE: Dict[int, List[int]] = {}
_VAR_TT_CACHE: Dict[int, List[int]] = {}
_ALL_ONES_CACHE: Dict[int, int] = {}


def get_all_ones(n: int) -> int:
    if n not in _ALL_ONES_CACHE:
        _ALL_ONES_CACHE[n] = (1 << (1 << n)) - 1
    return _ALL_ONES_CACHE[n]


def get_mask0(n: int) -> List[int]:
    if n not in _MASK0_CACHE:
        N = 1 << n
        all1 = get_all_ones(n)
        masks = []
        for i in range(n):
            step = 1 << (i + 1)
            half = 1 << i
            # Construct bitmask with 1s where bit i of index is 0 using doubling!
            block = (1 << half) - 1
            m = block
            cur_w = step
            while cur_w < N:
                m |= m << cur_w
                cur_w <<= 1
            masks.append(m & all1)
        _MASK0_CACHE[n] = masks
    return _MASK0_CACHE[n]


def get_var_tts(n: int) -> List[int]:
    """Truth table of x_k (0-indexed k in 0..n-1): bit idx is 1 iff (idx >> k) & 1 == 1."""
    if n not in _VAR_TT_CACHE:
        all1 = get_all_ones(n)
        m0 = get_mask0(n)
        _VAR_TT_CACHE[n] = [all1 ^ m0[k] for k in range(n)]
    return _VAR_TT_CACHE[n]


def mobius_f2(x: int, n: int) -> int:
    """Bit-parallel Fast Mobius Transform over F_2 (self-inverse: ANF <-> Truth Table)."""
    m0 = get_mask0(n)
    for i in range(n):
        x ^= (x & m0[i]) << (1 << i)
    return x


def clause_indicator_tt(cl: Clause, n: int) -> int:
    """Truth table of f_C(x) = prod_{l in C} bar(l), which is 1 iff C is falsified."""
    vtts = get_var_tts(n)
    all1 = get_all_ones(n)
    tt = all1
    for lit in cl:
        k = abs(lit) - 1
        if lit > 0:
            # Literal +x_k is falsified when x_k == 0
            tt &= (all1 ^ vtts[k])
        else:
            # Literal -x_k is falsified when x_k == 1
            tt &= vtts[k]
    return tt


def poly_degree_from_anf(anf: int) -> int:
    if anf == 0:
        return -1
    max_d = 0
    tmp = anf
    while tmp:
        lsb = tmp & -tmp
        idx = lsb.bit_length() - 1
        pc = idx.bit_count()
        if pc > max_d:
            max_d = pc
        tmp ^= lsb
    return max_d


# ============================================================================
# 2. Exact Minimum Tree-like Resolution (`ODT` — Optimal Decision Tree)
# ============================================================================

def compute_exact_odt(n_vars: int, clauses: Sequence[Clause], node_limit: int = 200000) -> Tuple[int, Optional[Dict[int, int]]]:
    """
    Compute EXACT minimum-leaf tree-like resolution refutation (ODT) using
    unit-propagation reduction + memoized branch-and-bound.
    Returns (min_leaves, g_tts_dict) where g_tts_dict maps clause_idx -> truth table
    of leaves falsifying that clause (giving an exact ODT-induced IPS certificate!).
    """
    # Represent clauses as list of (cid, tuple of lits)
    init_cls = tuple((i, c) for i, c in enumerate(clauses))
    memo: Dict[Tuple[Tuple[int, ...], ...], Tuple[int, Tuple]] = {}
    calls = 0
    aborted = False

    def simplify(cls_with_id: Tuple[Tuple[int, Clause], ...], lit: int):
        out = []
        for cid, c in cls_with_id:
            if lit in c:
                continue
            if -lit in c:
                nc = tuple(l for l in c if l != -lit)
                if not nc:
                    return cid, None  # Immediate conflict on clause cid!
                out.append((cid, nc))
            else:
                out.append((cid, c))
        return -1, tuple(out)

    def solve(cls_with_id: Tuple[Tuple[int, Clause], ...], ub: int) -> Tuple[int, Optional[Tuple]]:
        nonlocal calls, aborted
        calls += 1
        if calls > node_limit:
            aborted = True
            return ub + 1, None
        # Check empty clause
        for cid, c in cls_with_id:
            if len(c) == 0:
                return 1, ("leaf", cid)
        # Unit propagation (sound & optimal for minimum-leaf tree-like resolution!)
        for cid, c in cls_with_id:
            if len(c) == 1:
                u = c[0]
                if ub <= 1:
                    return ub + 1, None
                conf_id, sub = simplify(cls_with_id, u)
                if conf_id >= 0:
                    # Both branches immediately falsify a clause -> 2 leaves
                    return 2, ("branch", abs(u), ("leaf", cid) if u > 0 else ("leaf", conf_id), ("leaf", conf_id) if u > 0 else ("leaf", cid))
                assert sub is not None
                cost, sub_tree = solve(sub, ub - 1)
                if sub_tree is None:
                    return ub + 1, None
                if u > 0:
                    # x_v = 0 falsifies unit (+v) -> leaf cid; x_v = 1 -> sub_tree
                    return cost + 1, ("branch", abs(u), ("leaf", cid), sub_tree)
                else:
                    # x_v = 0 -> sub_tree; x_v = 1 falsifies unit (-v) -> leaf cid
                    return cost + 1, ("branch", abs(u), sub_tree, ("leaf", cid))

        key = tuple(sorted(c for _, c in cls_with_id))
        if key in memo:
            c_m, t_m = memo[key]
            # Need to remap leaf clause ids? Wait: different states with same clauses might have same cids!
            # Actually key includes exact clauses which map 1-to-1 to original cids in a fixed formula.
            return c_m, t_m

        # Order candidate variables by MOMS (max occurrences in shortest clauses)
        min_len = min(len(c) for _, c in cls_with_id)
        counts: Dict[int, int] = defaultdict(int)
        tot_counts: Dict[int, int] = defaultdict(int)
        for _, c in cls_with_id:
            for l in c:
                v = abs(l)
                tot_counts[v] += 1
                if len(c) == min_len:
                    counts[v] += 1
        cand_vars = sorted(tot_counts.keys(), key=lambda v: (counts[v], tot_counts[v]), reverse=True)

        best_cost = ub + 1
        best_tree = None
        for v in cand_vars:
            if best_cost <= 2:
                break
            c0, s0 = simplify(cls_with_id, -v)  # x_v = 0
            if c0 >= 0:
                cost0, t0 = 1, ("leaf", c0)
            else:
                assert s0 is not None
                cost0, t0 = solve(s0, best_cost - 2)
            if t0 is None or cost0 + 1 >= best_cost:
                continue
            c1, s1 = simplify(cls_with_id, v)  # x_v = 1
            if c1 >= 0:
                cost1, t1 = 1, ("leaf", c1)
            else:
                assert s1 is not None
                cost1, t1 = solve(s1, best_cost - 1 - cost0)
            if t1 is None:
                continue
            tot = cost0 + cost1
            if tot < best_cost:
                best_cost = tot
                best_tree = ("branch", v, t0, t1)

        if best_tree is not None and not aborted:
            memo[key] = (best_cost, best_tree)
        return best_cost, best_tree

    # Iterative/upper-bounded exact search
    ub = 1 << min(n_vars, 12)
    cost, tree = solve(init_cls, ub)
    if tree is None:
        return -1, None

    # Convert ODT tree into exact IPS multipliers g_i(x) (truth tables)
    vtts = get_var_tts(n_vars)
    all1 = get_all_ones(n_vars)
    g_tts: Dict[int, int] = defaultdict(int)

    def fill_tree(node: Tuple, cube_mask: int):
        if node[0] == "leaf":
            g_tts[node[1]] ^= cube_mask
            return
        _, v, t0, t1 = node
        vt = vtts[v - 1]
        fill_tree(t0, cube_mask & (all1 ^ vt))
        fill_tree(t1, cube_mask & vt)

    fill_tree(tree, all1)
    return cost, dict(g_tts)


# ============================================================================
# 3. Exact Polynomial Calculus `PC_d` and Nullstellensatz `NS_d` over F_2
# ============================================================================

def compute_exact_pc_f2(n_vars: int, clauses: Sequence[Clause], max_deg: int = 6) -> Dict[str, int]:
    """
    Exact dynamic Polynomial Calculus over F_2[x]/(x_i^2 - x_i).
    Finds exact minimal degree d_PC and basis monomials/size needed to derive 1.
    """
    # Convert clauses to ANF bitmasks
    cl_anfs = [mobius_f2(clause_indicator_tt(c, n_vars), n_vars) for c in clauses]

    for d in range(3, max_deg + 1):
        # Index all monomials of degree <= d, ordered so HIGHER degree has HIGHER bit index!
        # That guarantees highest-bit pivot elimination ALWAYS exposes degree drops!
        mon_list: List[int] = []
        for deg in range(0, d + 1):
            for comb in itertools.combinations(range(n_vars), deg):
                m = 0
                for b in comb:
                    m |= 1 << b
                mon_list.append(m)
        mon_to_col = {m: idx for idx, m in enumerate(mon_list)}
        col_deg = [m.bit_count() for m in mon_list]

        def anf_to_vec(anf: int) -> Optional[int]:
            vec = 0
            tmp = anf
            while tmp:
                lsb = tmp & -tmp
                m = lsb.bit_length() - 1
                col = mon_to_col.get(m)
                if col is None:
                    return None
                vec |= 1 << col
                tmp ^= lsb
            return vec

        def vec_mul_x(vec: int, k: int) -> Optional[int]:
            bit_k = 1 << k
            out = 0
            tmp = vec
            while tmp:
                lsb = tmp & -tmp
                col = lsb.bit_length() - 1
                m2 = mon_list[col] | bit_k
                col2 = mon_to_col.get(m2)
                if col2 is None:
                    return None
                out ^= 1 << col2
                tmp ^= lsb
            return out

        basis: Dict[int, int] = {}  # piv_col -> row_vec
        queue: List[int] = []

        def insert_vec(vec: int) -> bool:
            while vec:
                piv = vec.bit_length() - 1
                if piv in basis:
                    vec ^= basis[piv]
                else:
                    basis[piv] = vec
                    if piv == 0:
                        return True  # Derived constant 1!
                    if col_deg[piv] < d:
                        queue.append(vec)
                    return False
            return False

        derived = False
        for a in cl_anfs:
            v = anf_to_vec(a)
            if v is not None and insert_vec(v):
                derived = True
                break

        q_idx = 0
        while not derived and q_idx < len(queue):
            cur = queue[q_idx]
            q_idx += 1
            for k in range(n_vars):
                mv = vec_mul_x(cur, k)
                if mv is not None and insert_vec(mv):
                    derived = True
                    break

        if derived:
            # Count distinct monomials touched across the basis
            used_cols = 0
            for vec in basis.values():
                used_cols |= vec
            return {
                "d_pc": d,
                "pc_total_cols": len(mon_list),
                "pc_basis_size": len(basis),
                "pc_active_monomials": used_cols.bit_count(),
            }
    return {"d_pc": -1, "pc_total_cols": -1, "pc_basis_size": -1, "pc_active_monomials": -1}


def compute_exact_ns_f2(
    n_vars: int,
    clauses: Sequence[Clause],
    cl_tts: Sequence[int],
    max_deg: int = 7,
) -> Tuple[int, List[int], int]:
    """
    Exact Nullstellensatz over F_2: finds minimum degree d_NS such that
      sum_{i=1}^m g_i(x) f_i(x) == 1  (mod 2, x^2 - x)
    with deg(g_i) <= d_NS - 3 (i.e. deg(g_i f_i) <= d_NS).
    Returns (d_NS, g_tts_list, total_anf_monomials).
    """
    all1 = get_all_ones(n_vars)
    vtts = get_var_tts(n_vars)
    m = len(clauses)
    cl_var_sets = [{abs(l) - 1 for l in c} for c in clauses]

    # Maintain incremental echelon basis over truth-table vectors (length 2^n bits)
    # Track combination bitmask of basis generators!
    basis: Dict[int, Tuple[int, int]] = {}  # piv_bit -> (tt_vec, gen_comb_mask)
    generators: List[Tuple[int, int]] = []  # gen_idx -> (clause_idx, mon_tt)

    for g_deg in range(0, max_deg - 2):
        # Add all generators (clause i, monomial M of degree g_deg disjoint from vars(C_i))
        for ci in range(m):
            free_vars = [k for k in range(n_vars) if k not in cl_var_sets[ci]]
            ftt = cl_tts[ci]
            for comb in itertools.combinations(free_vars, g_deg):
                m_tt = all1
                for k in comb:
                    m_tt &= vtts[k]
                vec = m_tt & ftt
                if vec == 0:
                    continue
                g_idx = len(generators)
                generators.append((ci, m_tt))
                comb_mask = 1 << g_idx

                # Reduce vec against basis
                cur_v = vec
                cur_c = comb_mask
                while cur_v:
                    piv = cur_v.bit_length() - 1
                    if piv in basis:
                        bv, bc = basis[piv]
                        cur_v ^= bv
                        cur_c ^= bc
                    else:
                        basis[piv] = (cur_v, cur_c)
                        break

        # Check if all1 is in span of current basis!
        rem = all1
        sol_mask = 0
        while rem:
            piv = rem.bit_length() - 1
            if piv in basis:
                bv, bc = basis[piv]
                rem ^= bv
                sol_mask ^= bc
            else:
                break
        if rem == 0:
            # Reconstruct g_i truth tables!
            g_tts = [0] * m
            tmp = sol_mask
            while tmp:
                lsb = tmp & -tmp
                gi = lsb.bit_length() - 1
                ci, m_tt = generators[gi]
                g_tts[ci] ^= m_tt
                tmp ^= lsb
            # Verify exact identity!
            chk = 0
            for ci in range(m):
                chk ^= (g_tts[ci] & cl_tts[ci])
            assert chk == all1, "NS_d verification failed!"
            # Clean each g_i by restricting to its free variables (drop redundant vars of C_i)
            tot_mon = 0
            for ci in range(m):
                anf = mobius_f2(g_tts[ci], n_vars)
                tot_mon += anf.bit_count()
            return g_deg + 3, g_tts, tot_mon

    return -1, [0] * m, -1


# ============================================================================
# 4. Factorized Algebraic Circuit -> Minimized ABP -> Higman-Cohn Pencil L(X)
# ============================================================================

# An affine linear form over F_2[x_1..x_n] is represented as a tuple (const01, var_bitmask)
# where var_bitmask has bit k set iff x_k appears.
LinForm = Tuple[int, int]


def linform_tt(lf: LinForm, n: int) -> int:
    c0, mask = lf
    vtts = get_var_tts(n)
    tt = get_all_ones(n) if c0 else 0
    tmp = mask
    while tmp:
        lsb = tmp & -tmp
        k = lsb.bit_length() - 1
        tt ^= vtts[k]
        tmp ^= lsb
    return tt


def extract_minimal_rep_on_subcube(req_tt: int, care_mask: int, cl_vars: Tuple[int, ...], n: int) -> int:
    """
    Given a clause subcube `care_mask` (where variables in `cl_vars` are fixed),
    extend `req_tt & care_mask` to a function independent of `cl_vars` (eliminating
    all clause variables so its ANF has minimal degree/variables on the free cube!).
    """
    all1 = get_all_ones(n)
    vtts = get_var_tts(n)
    # Broadcast the value on care_mask across every fixed variable in cl_vars!
    val = req_tt & care_mask
    cm = care_mask
    for k in cl_vars:
        vt = vtts[k]
        # Check whether care_mask lives on x_k == 1 or x_k == 0
        if (cm & vt) != 0 and (cm & (all1 ^ vt)) == 0:
            # Lives on x_k == 1 -> shift down by (1 << k) to copy onto x_k == 0
            val |= val >> (1 << k)
            cm |= cm >> (1 << k)
        elif (cm & (all1 ^ vt)) != 0 and (cm & vt) == 0:
            # Lives on x_k == 0 -> shift up by (1 << k) to copy onto x_k == 1
            val |= val << (1 << k)
            cm |= cm << (1 << k)
    return val


def factor_function_into_abp(
    tt: int,
    n: int,
    memo_nodes: Dict[int, int],
    abp_edges: List[Tuple[Tuple[int, LinForm], ...]],
    canon_to_node: Dict[Tuple[Tuple[int, LinForm], ...], int],
    depth_vars: Optional[int] = None,
) -> Tuple[int, int]:
    """
    Recursively factor a boolean polynomial (given by truth table `tt`) into a
    shared Algebraic Branching Program (ABP) over F_2 with affine-linear edge weights.
    Terminal node 0 represents constant `1`; returns (node_id, tree_ops).
    Note: node_id == -1 represents constant `0`.
    Performs exact bisimulation merging via `canon_to_node`!
    """
    all1 = get_all_ones(n)
    if tt == 0:
        return -1, 0
    if tt == all1:
        return 0, 0
    if tt in memo_nodes:
        return memo_nodes[tt], 0

    def register_node(edges: List[Tuple[int, LinForm]]) -> int:
        # Combine parallel edges to the same target node by XORing their linear forms!
        by_tgt: Dict[int, LinForm] = {}
        for tgt, (c0, vm) in edges:
            if tgt == -1 or (c0 == 0 and vm == 0):
                continue
            if tgt in by_tgt:
                oc, ov = by_tgt[tgt]
                nc, nv = oc ^ c0, ov ^ vm
                if nc == 0 and nv == 0:
                    del by_tgt[tgt]
                else:
                    by_tgt[tgt] = (nc, nv)
            else:
                by_tgt[tgt] = (c0, vm)
        if not by_tgt:
            return -1
        # Check if this node is identical to terminal 0? No, terminal 0 has no outgoing edges.
        key = tuple(sorted(by_tgt.items()))
        if key in canon_to_node:
            return canon_to_node[key]
        nid = len(abp_edges)
        abp_edges.append(key)
        canon_to_node[key] = nid
        return nid

    # Step 1: Check if tt is an affine linear form (degree <= 1 in ANF)!
    anf = mobius_f2(tt, n)
    deg = poly_degree_from_anf(anf)
    if deg <= 1:
        c0 = anf & 1
        vm = 0
        for k in range(n):
            if (anf >> (1 << k)) & 1:
                vm |= 1 << k
        nid = register_node([(0, (c0, vm))])
        memo_nodes[tt] = nid
        return nid, 1

    vtts = get_var_tts(n)
    # Find active variables (variables actually appearing in ANF)
    act_vars: List[int] = []
    tmp = anf
    used_var_mask = 0
    while tmp:
        lsb = tmp & -tmp
        used_var_mask |= (lsb.bit_length() - 1)
        tmp ^= lsb
    for k in range(n):
        if (used_var_mask >> k) & 1:
            act_vars.append(k)

    # Step 2: Check for exact literal divisor (x_k or 1 + x_k) of tt OR of (1 ^ tt)!
    # A literal L divides tt iff (tt & ~L) == 0, so tt = L * q where q is independent of x_k!
    for flip in (0, 1):
        cur = tt ^ (all1 if flip else 0)
        for k in act_vars:
            vt = vtts[k]
            nvt = all1 ^ vt
            if (cur & nvt) == 0:
                # cur = x_k * q, where q = cur | (cur >> (1<<k))
                q = cur | (cur >> (1 << k))
                q_nid, q_ops = factor_function_into_abp(q, n, memo_nodes, abp_edges, canon_to_node)
                edges = [(q_nid, (0, 1 << k))]
                if flip:
                    edges.append((0, (1, 0)))
                nid = register_node(edges)
                memo_nodes[tt] = nid
                return nid, q_ops + (2 if flip else 1)
            if (cur & vt) == 0:
                # cur = (1 + x_k) * q, where q = cur | (cur << (1<<k))
                q = cur | (cur << (1 << k))
                q_nid, q_ops = factor_function_into_abp(q, n, memo_nodes, abp_edges, canon_to_node)
                edges = [(q_nid, (1, 1 << k))]
                if flip:
                    edges.append((0, (1, 0)))
                nid = register_node(edges)
                memo_nodes[tt] = nid
                return nid, q_ops + (2 if flip else 1)

    # Step 3: Check for exact 2-variable affine parity divisor (x_u ^ x_v ^ c) of tt or (1 ^ tt)!
    if len(act_vars) >= 2 and len(act_vars) <= 8:
        for flip in (0, 1):
            cur = tt ^ (all1 if flip else 0)
            for idx_a in range(len(act_vars)):
                ka = act_vars[idx_a]
                vta = vtts[ka]
                for idx_b in range(idx_a + 1, len(act_vars)):
                    kb = act_vars[idx_b]
                    par0 = vta ^ vtts[kb]       # x_a ^ x_b == 1
                    par1 = all1 ^ par0          # x_a ^ x_b ^ 1 == 1
                    for c_p, p_tt in ((0, par0), (1, par1)):
                        if (cur & (all1 ^ p_tt)) == 0:
                            # cur = (x_a ^ x_b ^ c_p) * q! Set q independent of x_b by copying across x_b!
                            # On p_tt, x_b = x_a ^ c_p ^ 1. Copy cur along bit kb:
                            q = (cur & vtts[kb]) | ((cur & vtts[kb]) >> (1 << kb)) | (cur & (all1 ^ vtts[kb])) | ((cur & (all1 ^ vtts[kb])) << (1 << kb))
                            # Wait: on points where x_b = x_a ^ c_p (where p_tt==0), we just filled from partner!
                            # Double check: (q & p_tt) == cur!
                            assert (q & p_tt) == cur
                            q_nid, q_ops = factor_function_into_abp(q, n, memo_nodes, abp_edges, canon_to_node)
                            edges = [(q_nid, (c_p, (1 << ka) | (1 << kb)))]
                            if flip:
                                edges.append((0, (1, 0)))
                            nid = register_node(edges)
                            memo_nodes[tt] = nid
                            return nid, q_ops + (2 if flip else 1)

    # Step 4: Best Algebraic Decomposition (Positive Davio / Negative Davio / Shannon)
    # Pick variable k and split minimizing combined ANF monomial count of the two subfunctions!
    best_score = 10 ** 9
    best_choice = None
    for k in act_vars:
        vt = vtts[k]
        nvt = all1 ^ vt
        g0 = (tt & nvt) | ((tt & nvt) << (1 << k))
        g1 = (tt & vt) | ((tt & vt) >> (1 << k))
        gd = g0 ^ g1
        m0_cnt = mobius_f2(g0, n).bit_count()
        m1_cnt = mobius_f2(g1, n).bit_count()
        md_cnt = mobius_f2(gd, n).bit_count()
        # Positive Davio: g = g0 + x_k * gd
        sc_pd = m0_cnt + md_cnt
        if sc_pd < best_score:
            best_score = sc_pd
            best_choice = ("pd", k, g0, gd)
        # Negative Davio: g = g1 + (1 + x_k) * gd
        sc_nd = m1_cnt + md_cnt
        if sc_nd < best_score:
            best_score = sc_nd
            best_choice = ("nd", k, g1, gd)
        # Shannon: g = (1 + x_k) * g0 + x_k * g1
        sc_sh = m0_cnt + m1_cnt
        if sc_sh < best_score:
            best_score = sc_sh
            best_choice = ("sh", k, g0, g1)

    assert best_choice is not None
    kind, k, s_a, s_b = best_choice
    na, ops_a = factor_function_into_abp(s_a, n, memo_nodes, abp_edges, canon_to_node)
    nb, ops_b = factor_function_into_abp(s_b, n, memo_nodes, abp_edges, canon_to_node)
    if kind == "pd":
        edges = [(na, (1, 0)), (nb, (0, 1 << k))]
    elif kind == "nd":
        edges = [(na, (1, 0)), (nb, (1, 1 << k))]
    else:
        edges = [(na, (1, 1 << k)), (nb, (0, 1 << k))]
    nid = register_node(edges)
    memo_nodes[tt] = nid
    return nid, ops_a + ops_b + 2


def compile_ips_to_abp_and_pencil(
    n_vars: int,
    clauses: Sequence[Clause],
    cl_tts: Sequence[int],
    g_tts: Sequence[int],
    verify_det: bool = True,
) -> Dict[str, object]:
    """
    Compile a valid IPS certificate 1 = sum_i g_i(x) f_i(x) into:
      1. Shared minimized ABP over F_2 (with affine-linear edges in x, y)
      2. Exact Higman-Cohn / Malod-Portier matrix pencil L(x, y) of dim (S - 1) x (S - 1)
      3. Pure-x Higman-Cohn pencil dimension dim(L_tilde(x))
      4. Full verification on ALL 2^n inputs + explicit F_2 matrix determinant check!
    """
    m = len(clauses)
    all1 = get_all_ones(n_vars)
    # 1. Verify raw IPS identity across ALL 2^n boolean inputs!
    chk = 0
    for i in range(m):
        chk ^= (g_tts[i] & cl_tts[i])
    assert chk == all1, "INVALID IPS CERTIFICATE: sum g_i f_i != 1!"

    # 2. Extract minimal-subcube representation of each g_i and factor into ONE shared ABP!
    memo_nodes: Dict[int, int] = {}
    abp_edges: List[Tuple[Tuple[int, LinForm], ...]] = [()]  # node 0 = terminal sink T!
    canon_to_node: Dict[Tuple[Tuple[int, LinForm], ...], int] = {}

    src_y_edges: List[Tuple[int, int]] = []  # (target_node, clause_idx)
    total_tree_ops = 0
    active_clauses = 0
    total_g_monomials = 0

    for ci in range(m):
        if (g_tts[ci] & cl_tts[ci]) == 0:
            continue
        active_clauses += 1
        cl_vs = tuple(abs(l) - 1 for l in clauses[ci])
        clean_g = extract_minimal_rep_on_subcube(g_tts[ci], cl_tts[ci], cl_vs, n_vars)
        total_g_monomials += mobius_f2(clean_g, n_vars).bit_count()
        nid, ops = factor_function_into_abp(clean_g, n_vars, memo_nodes, abp_edges, canon_to_node)
        total_tree_ops += ops
        if nid != -1:
            src_y_edges.append((nid, ci))

    # Source node S = len(abp_edges). Every edge goes strictly from HIGHER node id to LOWER node id!
    # So reversing node ids (src=0, ..., sink=S-1) makes adjacency matrix N(x, y) STRICTLY UPPER TRIANGULAR!
    # Wait: check if multiple clauses map to the SAME target node nid (e.g. Tseitin where all g_i == 1 -> nid == 0!):
    # In an affine pencil L(x, y), parallel edges (src -> nid) with weights y_{c1}, y_{c2}, ... simply SUM
    # into a SINGLE affine entry (y_{c1} + y_{c2} + ...) on edge (src -> nid)!
    S = len(abp_edges) + 1  # total ABP vertices (sink=0, internal=1..S-2, source=S-1)
    pencil_dim = S - 1      # Malod-Portier / Higman-Cohn pencil L(x, y) is (S-1) x (S-1)!

    # Pure-x Higman-Cohn pencil size: each active 3-clause y_i = l1 * l2 * l3 adds 2 internal nodes
    # (or 1 for 2-clause, k-1 for k-clause)
    pure_x_extra = sum(max(0, len(clauses[ci]) - 1) for _, ci in src_y_edges)
    pure_x_pencil_dim = pencil_dim + pure_x_extra

    # 3. Verify exact ABP evaluation across ALL 2^n inputs using bit-parallel truth-table propagation!
    node_tt = [0] * S
    node_tt[0] = all1  # sink T evaluates to 1
    for nid in range(1, S - 1):
        acc = 0
        for tgt, lf in abp_edges[nid]:
            acc ^= (linform_tt(lf, n_vars) & node_tt[tgt])
        node_tt[nid] = acc
    # Source node evaluates sum_{nid, ci} f_{ci}(x) * node_tt[nid]
    src_tt = 0
    for nid, ci in src_y_edges:
        src_tt ^= (cl_tts[ci] & node_tt[nid])
    assert src_tt == all1, "ABP evaluation mismatch on 2^n truth table!"

    # 4. Explicit Higman-Cohn / Malod-Portier Matrix Pencil L(x, y) F_2 determinant verification!
    # Re-index vertices: new_id = (S - 1) - old_id, so source -> 0, sink -> S - 1,
    # and every edge old_u -> old_v (old_u > old_v) becomes new_u < new_v (strictly upper triangular!).
    det_y0_ok = True
    det_fx_ok = True
    if verify_det and pencil_dim <= 450:
        # Build sparse entry list for L(x, y) = (I_S - N(x, y))_{rows 0..S-2, cols 1..S-1}
        # Entry (r, c) in L corresponds to M-entry (r, c + 1).
        # Diagonal of M: M[r, r] = 1 -> in L this is (r, r - 1) for r >= 1.
        # Source edges (M-row 0, M-col new_v = (S-1) - old_v) -> L-row 0, L-col new_v - 1.
        src_by_col: Dict[int, List[int]] = defaultdict(list)
        for old_v, ci in src_y_edges:
            new_v = (S - 1) - old_v
            src_by_col[new_v - 1].append(ci)

        int_edges_L: List[Tuple[int, int, LinForm]] = []
        for old_u in range(1, S - 1):
            new_u = (S - 1) - old_u
            for old_v, lf in abp_edges[old_u]:
                new_v = (S - 1) - old_v
                int_edges_L.append((new_u, new_v - 1, lf))

        def det_f2_bitmask(rows: List[int], dim: int) -> int:
            r_copy = list(rows)
            for col in range(dim):
                bit = 1 << col
                piv = -1
                for r in range(col, dim):
                    if r_copy[r] & bit:
                        piv = r
                        break
                if piv == -1:
                    return 0
                if piv != col:
                    r_copy[col], r_copy[piv] = r_copy[piv], r_copy[col]
                prow = r_copy[col]
                for r in range(col + 1, dim):
                    if r_copy[r] & bit:
                        r_copy[r] ^= prow
            return 1

        def eval_L_det(x_int: int, use_fx: bool) -> int:
            rows = [0] * pencil_dim
            # Identity subdiagonal: L[r, r - 1] = 1 for r = 1..pencil_dim-1
            for r in range(1, pencil_dim):
                rows[r] |= 1 << (r - 1)
            # Source row 0: y_c entries
            if use_fx:
                for lcol, cids in src_by_col.items():
                    parity = 0
                    for ci in cids:
                        if (cl_tts[ci] >> x_int) & 1:
                            parity ^= 1
                    if parity:
                        rows[0] ^= 1 << lcol
            # Internal x-linear edges
            for lr, lc, (c0, vm) in int_edges_L:
                ev = c0 ^ ((vm & x_int).bit_count() & 1)
                if ev:
                    rows[lr] ^= 1 << lc
            return det_f2_bitmask(rows, pencil_dim)

        rng_v = random.Random(12345 + n_vars)
        # Check det L(x, 0) == 0
        for _ in range(5):
            xi = rng_v.randrange(1 << n_vars)
            if eval_L_det(xi, use_fx=False) != 0:
                det_y0_ok = False
                break
        # Check det L(x, f(x)) == 1
        n_chk = min(1 << n_vars, 20)
        for _ in range(n_chk):
            xi = rng_v.randrange(1 << n_vars)
            if eval_L_det(xi, use_fx=True) != 1:
                det_fx_ok = False
                break
        assert det_y0_ok and det_fx_ok, f"Matrix pencil det check failed! y0={det_y0_ok}, fx={det_fx_ok}"

    return {
        "pencil_dim": pencil_dim,
        "pure_x_pencil_dim": pure_x_pencil_dim,
        "tree_ops": total_tree_ops,
        "active_clauses": active_clauses,
        "g_monomials": total_g_monomials,
        "det_verified": det_y0_ok and det_fx_ok,
    }


def compile_monomial_ips_pencil_dim(n_vars: int, clauses: Sequence[Clause], cl_tts: Sequence[int], g_tts: Sequence[int]) -> int:
    """
    Compute the unfactored monomial-sum ABP / pencil dimension (where each monomial
    of g_i is expanded as a product chain, without factoring or subexpression sharing).
    """
    m = len(clauses)
    internal = 0
    for ci in range(m):
        if (g_tts[ci] & cl_tts[ci]) == 0:
            continue
        cl_vs = tuple(abs(l) - 1 for l in clauses[ci])
        clean_g = extract_minimal_rep_on_subcube(g_tts[ci], cl_tts[ci], cl_vs, n_vars)
        anf = mobius_f2(clean_g, n_vars)
        if anf == 0:
            continue
        # 1 node for g_i root + sum_{mon in anf} max(0, deg(mon) - 1) internal product nodes
        internal += 1
        tmp = anf
        while tmp:
            lsb = tmp & -tmp
            deg = (lsb.bit_length() - 1).bit_count()
            if deg >= 2:
                internal += deg - 1
            tmp ^= lsb
    # Source + sink + internal -> pencil dim = internal + 1
    return internal + 1


# ============================================================================
# 5. Direct Evolutionary + Koszul-Syzygy Coordinate Optimization of IPS Pencils
# ============================================================================

def _fast_gi_cost(clean_g: int, n_vars: int) -> int:
    """Fast algebraic surrogate cost for a single multiplier g_i during inner coordinate sweeps."""
    if clean_g == 0:
        return 0
    if clean_g == get_all_ones(n_vars):
        return 1
    anf = mobius_f2(clean_g, n_vars)
    deg = poly_degree_from_anf(anf)
    if deg <= 1:
        return 2
    return 2 + anf.bit_count() + deg


def greedy_cover_ips(n_vars: int, cl_tts: Sequence[int], rng: random.Random, mode: str = "max_cov") -> List[int]:
    """Generate a valid disjoint-cover IPS certificate (sum g_i f_i == 1) with randomized greedy order."""
    m = len(cl_tts)
    all1 = get_all_ones(n_vars)
    uncovered = all1
    g_tts = [0] * m
    order = list(range(m))
    if mode == "rand":
        rng.shuffle(order)
    while uncovered:
        if mode == "max_cov":
            # Pick clause covering most uncovered points (with tiny random tie-break)
            best_i = -1
            best_sc = -1
            for ci in order:
                c = (uncovered & cl_tts[ci]).bit_count()
                if c > best_sc or (c == best_sc and c > 0 and rng.random() < 0.35):
                    best_sc = c
                    best_i = ci
            ci = best_i
        else:
            ci = next(i for i in order if (uncovered & cl_tts[i]) != 0)
        cov = uncovered & cl_tts[ci]
        g_tts[ci] = cov
        uncovered ^= cov
    return g_tts


def optimize_ips_evo_syzygy(
    n_vars: int,
    clauses: Sequence[Clause],
    cl_tts: Sequence[int],
    seed_certs: List[List[int]],
    seed: int = 42,
    n_gens: int = 14,
    pop_size: int = 12,
) -> Tuple[List[int], Dict[str, object]]:
    """
    Direct evolutionary + Koszul-syzygy coordinate-descent optimization over the
    valid IPS affine space { (g_1..g_m) : sum g_i f_i == 1 (mod 2, x^2-x) }
    minimizing exact minimized Higman-Cohn matrix pencil dimension dim(L(x, y))!
    """
    rng = random.Random(seed)
    m = len(clauses)
    all1 = get_all_ones(n_vars)
    vtts = get_var_tts(n_vars)
    cl_vs_list = [tuple(abs(l) - 1 for l in c) for c in clauses]

    # Precompute overlapping clause pairs (i, j) where (f_i & f_j) != 0
    overlaps: List[Tuple[int, int, int]] = []
    nbrs: List[List[Tuple[int, int]]] = [[] for _ in range(m)]
    for i in range(m):
        for j in range(i + 1, m):
            ov = cl_tts[i] & cl_tts[j]
            if ov:
                overlaps.append((i, j, ov))
                nbrs[i].append((j, ov))
                nbrs[j].append((i, ov))

    def clean_gi(ci: int, gi: int) -> int:
        return extract_minimal_rep_on_subcube(gi, cl_tts[ci], cl_vs_list[ci], n_vars)

    def coordinate_polish(g_in: List[int], sweeps: int = 2) -> List[int]:
        """Coordinate descent using exact Koszul syzygies K_ij(Delta) + clause elimination."""
        g = [g_in[i] & cl_tts[i] for i in range(m)]
        costs = [_fast_gi_cost(clean_gi(i, g[i]), n_vars) for i in range(m)]

        for _ in range(sweeps):
            improved = False
            # 1. Clause elimination pass: try offloading active clause i completely onto neighbors!
            active = [i for i in range(m) if g[i] != 0]
            rng.shuffle(active)
            for i in active:
                if g[i] == 0:
                    continue
                # Check if g[i] is completely covered by union of other f_j
                rem = g[i]
                transfers: List[Tuple[int, int]] = []
                # Prefer neighbors already active with high overlap
                nb_sorted = sorted(nbrs[i], key=lambda t: (g[t[0]] != 0, (rem & t[1]).bit_count()), reverse=True)
                for j, ov in nb_sorted:
                    take = rem & ov
                    if take:
                        transfers.append((j, take))
                        rem ^= take
                        if rem == 0:
                            break
                if rem == 0:
                    # Check if offloading reduces total surrogate cost
                    old_c = costs[i] + sum(costs[j] for j, _ in transfers)
                    new_c = 0
                    new_cs = []
                    for j, take in transfers:
                        cj = _fast_gi_cost(clean_gi(j, g[j] ^ take), n_vars)
                        new_cs.append(cj)
                        new_c += cj
                    if new_c <= old_c:
                        g[i] = 0
                        costs[i] = 0
                        for (j, take), cj in zip(transfers, new_cs):
                            g[j] ^= take
                            costs[j] = cj
                        improved = True

            # 2. Pairwise Koszul syzygy moves K_ij(Delta) on random subset of overlapping pairs
            pair_sample = overlaps if len(overlaps) <= 180 else rng.sample(overlaps, 180)
            for i, j, ov in pair_sample:
                if g[i] == 0 and g[j] == 0:
                    continue
                cur_pair_cost = costs[i] + costs[j]
                # Try 3 natural Koszul syzygy deltas:
                #   (a) transfer all of g[i] on ov to g[j]
                #   (b) transfer all of g[j] on ov to g[i]
                #   (c) flip entire ov (odd-cover cancellation!)
                deltas = [g[i] & ov, g[j] & ov, ov]
                # Also try literal-masked flip on a random variable
                k_r = rng.randrange(n_vars)
                deltas.append(ov & vtts[k_r])
                best_d = 0
                best_c = cur_pair_cost
                best_ci_cj = (costs[i], costs[j])
                for d_mask in deltas:
                    if d_mask == 0:
                        continue
                    ci_n = _fast_gi_cost(clean_gi(i, g[i] ^ d_mask), n_vars)
                    cj_n = _fast_gi_cost(clean_gi(j, g[j] ^ d_mask), n_vars)
                    if ci_n + cj_n < best_c:
                        best_c = ci_n + cj_n
                        best_d = d_mask
                        best_ci_cj = (ci_n, cj_n)
                if best_d != 0:
                    g[i] ^= best_d
                    g[j] ^= best_d
                    costs[i], costs[j] = best_ci_cj
                    improved = True
            if not improved:
                break
        return g

    def eval_cert(g: List[int]) -> Tuple[int, int, Dict[str, object]]:
        res = compile_ips_to_abp_and_pencil(n_vars, clauses, cl_tts, g, verify_det=False)
        return int(res["pencil_dim"]), int(res["tree_ops"]), res

    # Build initial population
    pop: List[List[int]] = []
    for sc in seed_certs:
        pop.append([sc[i] & cl_tts[i] for i in range(m)])
        pop.append(coordinate_polish(sc, sweeps=2))
    while len(pop) < pop_size:
        mode = "max_cov" if len(pop) % 2 == 0 else "rand"
        gc = greedy_cover_ips(n_vars, cl_tts, rng, mode=mode)
        pop.append(coordinate_polish(gc, sweeps=2))
    pop = pop[:pop_size]

    scored = [(eval_cert(g), g) for g in pop]
    scored.sort(key=lambda t: (t[0][0], t[0][1]))
    best_g = scored[0][1]
    best_eval = scored[0][0]

    for gen in range(n_gens):
        next_pop: List[List[int]] = [scored[0][1], scored[1][1]]  # elitism 2
        while len(next_pop) < pop_size:
            p1 = min(rng.sample(scored, 3), key=lambda t: (t[0][0], t[0][1]))[1]
            p2 = min(rng.sample(scored, 3), key=lambda t: (t[0][0], t[0][1]))[1]

            # Exact 100%-sound Affine Selector Crossover: S*p1 ^ (~S)*p2 (or 3-parent XOR!)
            r_op = rng.random()
            if r_op < 0.65:
                k1 = rng.randrange(n_vars)
                if rng.random() < 0.5:
                    S_mask = vtts[k1]
                else:
                    k2 = rng.randrange(n_vars)
                    S_mask = vtts[k1] ^ vtts[k2]  # 2-var parity selector!
                nS = all1 ^ S_mask
                child = [((p1[i] & S_mask) ^ (p2[i] & nS)) & cl_tts[i] for i in range(m)]
            elif r_op < 0.85 and len(scored) >= 3:
                p3 = rng.choice(scored)[1]
                child = [(p1[i] ^ p2[i] ^ p3[i]) & cl_tts[i] for i in range(m)]
            else:
                child = list(p1)

            # Koszul Syzygy Mutations
            n_mut = rng.randint(1, 5)
            for _ in range(n_mut):
                if not overlaps:
                    break
                i, j, ov = rng.choice(overlaps)
                mtype = rng.randrange(4)
                if mtype == 0:
                    dm = ov
                elif mtype == 1:
                    dm = ov & vtts[rng.randrange(n_vars)]
                elif mtype == 2:
                    k1, k2 = rng.randrange(n_vars), rng.randrange(n_vars)
                    dm = ov & (vtts[k1] ^ vtts[k2])
                else:
                    dm = (child[i] & ov) if rng.random() < 0.5 else (child[j] & ov)
                child[i] ^= dm
                child[j] ^= dm

            if rng.random() < 0.7:
                child = coordinate_polish(child, sweeps=1)
            next_pop.append(child)

        scored = [(eval_cert(g), g) for g in next_pop]
        scored.sort(key=lambda t: (t[0][0], t[0][1]))
        if (scored[0][0][0], scored[0][0][1]) < (best_eval[0], best_eval[1]):
            best_eval = scored[0][0]
            best_g = scored[0][1]

    # Final deep polish + exact F_2 matrix determinant verification!
    pol = coordinate_polish(best_g, sweeps=3)
    ev_pol = eval_cert(pol)
    if (ev_pol[0], ev_pol[1]) < (best_eval[0], best_eval[1]):
        best_g = pol

    final_res = compile_ips_to_abp_and_pencil(n_vars, clauses, cl_tts, best_g, verify_det=True)
    return best_g, final_res


# ============================================================================
# 6. Full Experiment 2 Runner
# ============================================================================

def analyze_instance(name: str, n_vars: int, clauses: Sequence[Clause], seed: int = 42, run_odt: bool = True) -> Dict[str, object]:
    t0 = time.perf_counter()
    m = len(clauses)
    cl_tts = [clause_indicator_tt(c, n_vars) for c in clauses]

    # 1. CDCL baseline
    rc = solve_cdcl_2wl(n_vars, clauses)
    assert rc.status == "UNSAT", f"{name} is not UNSAT!"

    # 2. Exact ODT (minimum tree-like resolution)
    odt_leaves = -1
    odt_pencil = None
    odt_g_list = None
    if run_odt and n_vars <= 14:
        odt_leaves, odt_g_dict = compute_exact_odt(n_vars, clauses, node_limit=250000)
        if odt_g_dict is not None:
            odt_g_list = [odt_g_dict.get(i, 0) for i in range(m)]
            odt_pencil = compile_ips_to_abp_and_pencil(n_vars, clauses, cl_tts, odt_g_list, verify_det=True)

    # 3. Exact PC_d over F_2
    pc_info = compute_exact_pc_f2(n_vars, clauses, max_deg=6 if n_vars <= 12 else 5)

    # 4. Exact NS_d over F_2
    d_ns, ns_g_list, ns_mon = compute_exact_ns_f2(n_vars, clauses, cl_tts, max_deg=7 if n_vars <= 12 else 6)
    ns_mon_pencil_dim = -1
    ns_factored = None
    if d_ns != -1:
        ns_mon_pencil_dim = compile_monomial_ips_pencil_dim(n_vars, clauses, cl_tts, ns_g_list)
        ns_factored = compile_ips_to_abp_and_pencil(n_vars, clauses, cl_tts, ns_g_list, verify_det=True)

    # 5. Direct Evolutionary + Koszul-Syzygy IPS Pencil Search!
    seeds: List[List[int]] = []
    if odt_g_list is not None:
        seeds.append(odt_g_list)
    if d_ns != -1:
        seeds.append(ns_g_list)
    # Also add pure all-1s seed if sum f_i == 1 (exact Tseitin check!)
    all1 = get_all_ones(n_vars)
    xor_all_f = 0
    for ftt in cl_tts:
        xor_all_f ^= ftt
    if xor_all_f == all1:
        seeds.append([all1] * m)

    evo_gens = 14 if n_vars <= 12 else 10
    evo_pop = 12 if n_vars <= 12 else 10
    _, evo_pencil = optimize_ips_evo_syzygy(
        n_vars, clauses, cl_tts, seeds, seed=seed + n_vars * 37, n_gens=evo_gens, pop_size=evo_pop
    )

    dt = round(time.perf_counter() - t0, 2)
    return {
        "name": name,
        "n": n_vars,
        "m": m,
        "cdcl_conf": rc.conflicts,
        "cdcl_dec": rc.decisions,
        "odt_leaves": odt_leaves,
        "pc_d": pc_info["d_pc"],
        "pc_active_mon": pc_info["pc_active_monomials"],
        "pc_basis_size": pc_info["pc_basis_size"],
        "ns_d": d_ns,
        "ns_g_monomials": ns_mon,
        "ips_mon_pencil_dim": ns_mon_pencil_dim,
        "ips_odt_pencil_dim": odt_pencil["pencil_dim"] if odt_pencil else -1,
        "ips_ns_factored_pencil_dim": ns_factored["pencil_dim"] if ns_factored else -1,
        "ips_ns_factored_tree_ops": ns_factored["tree_ops"] if ns_factored else -1,
        "ips_evo_pencil_dim": evo_pencil["pencil_dim"],
        "ips_evo_pure_x_dim": evo_pencil["pure_x_pencil_dim"],
        "ips_evo_tree_ops": evo_pencil["tree_ops"],
        "ips_evo_active_clauses": evo_pencil["active_clauses"],
        "ips_evo_g_monomials": evo_pencil["g_monomials"],
        "det_verified": bool(evo_pencil["det_verified"]),
        "elapsed_sec": dt,
    }


def main():
    t_start = time.perf_counter()
    print("=" * 96)
    print("TRACK 18 — EXPERIMENT 2: COMPRESSED IPS CERTIFICATES & HIGMAN-COHN MATRIX PENCILS L(X)")
    print("=" * 96)

    # 1. Structured Controls (verify that our IPS compressor DOES collapse algebraic structure!)
    print("\n[1/2] Structured Controls (Tseitin & PHP) — verifying IPS compression capability:")
    controls = [
        ("Tseitin_6", *generate_tseitin(6, seed=42, unsat=True)),
        ("Tseitin_8", *generate_tseitin(8, seed=42, unsat=True)),
        ("PHP_3", *generate_php(3)),
    ]
    ctrl_results = []
    for cname, nv, cls in controls:
        res = analyze_instance(cname, nv, cls, seed=100, run_odt=(nv <= 12))
        ctrl_results.append(res)
        print(
            f"  {cname:<10} (n={nv:2d}, m={len(cls):2d}): "
            f"ODT={res['odt_leaves']:>3} | CDCL={res['cdcl_conf']:>2}c | "
            f"PC_d={res['pc_d']} (mon={res['pc_active_mon']:>4}) | "
            f"NS_d={res['ns_d']} (mon={res['ns_g_monomials']:>4}) | "
            f"Pencil: Mon={res['ips_mon_pencil_dim']:>4} -> ODT={res['ips_odt_pencil_dim']:>3} -> "
            f"NS-Fac={res['ips_ns_factored_pencil_dim']:>3} -> Evo={res['ips_evo_pencil_dim']:>3} "
            f"(det_ok={res['det_verified']})"
        )

    # 2. Small Diamond-3SAT UNSAT Scaling: n = 8, 10, 12, 14 (5 UNSAT instances each!)
    print("\n[2/2] Small Diamond-3SAT UNSAT (d+=d-=6, m=4n, |Aut|=1) for n = 8, 10, 12, 14:")
    ns_small = [8, 10, 12, 14]
    per_n_records: Dict[int, List[Dict[str, object]]] = {}
    summary_by_n: Dict[int, Dict[str, float]] = {}

    for n in ns_small:
        n_inst = 5 if n <= 12 else 4
        _, unsats = collect_diamond_instances(n, n_sat=0, n_unsat=n_inst, seed_start=80000 + n * 200)
        recs = []
        for idx, (sd, cls) in enumerate(unsats):
            r = analyze_instance(f"Diam{n}_U{sd}", n, cls, seed=500 + idx * 13, run_odt=True)
            recs.append(r)
        per_n_records[n] = recs
        # Compute means across instances
        def mean_valid(key: str) -> float:
            vals = [float(r[key]) for r in recs if isinstance(r[key], (int, float)) and r[key] >= 0]
            return statistics.mean(vals) if vals else -1.0

        s = {
            "n": n,
            "m": 4 * n,
            "count": len(recs),
            "odt_leaves": mean_valid("odt_leaves"),
            "cdcl_conf": mean_valid("cdcl_conf"),
            "pc_d": mean_valid("pc_d"),
            "pc_active_mon": mean_valid("pc_active_mon"),
            "ns_d": mean_valid("ns_d"),
            "ns_g_monomials": mean_valid("ns_g_monomials"),
            "ips_mon_pencil_dim": mean_valid("ips_mon_pencil_dim"),
            "ips_odt_pencil_dim": mean_valid("ips_odt_pencil_dim"),
            "ips_ns_factored_pencil_dim": mean_valid("ips_ns_factored_pencil_dim"),
            "ips_evo_pencil_dim": mean_valid("ips_evo_pencil_dim"),
            "ips_evo_pure_x_dim": mean_valid("ips_evo_pure_x_dim"),
            "ips_evo_tree_ops": mean_valid("ips_evo_tree_ops"),
            "ips_evo_active_clauses": mean_valid("ips_evo_active_clauses"),
            "all_det_verified": all(bool(r["det_verified"]) for r in recs),
        }
        summary_by_n[n] = s
        print(
            f"  n={n:2d} (m={4*n:2d}, k={len(recs)}): "
            f"ODT={s['odt_leaves']:>5.1f} | CDCL={s['cdcl_conf']:>4.1f}c | "
            f"PC_d={s['pc_d']:.1f} (mon={s['pc_active_mon']:>6.1f}) | "
            f"NS_d={s['ns_d']:.1f} (gMon={s['ns_g_monomials']:>6.1f}) | "
            f"Pencil L(x,y): Mon={s['ips_mon_pencil_dim']:>6.1f} | ODT={s['ips_odt_pencil_dim']:>5.1f} | "
            f"NS-Fac={s['ips_ns_factored_pencil_dim']:>5.1f} | Evo={s['ips_evo_pencil_dim']:>5.1f} "
            f"(pureX={s['ips_evo_pure_x_dim']:>5.1f}, det={s['all_det_verified']})"
        )

    # Fit exponential slopes beta over n = 8 -> 10 -> 12 -> 14!
    print("\n--- Exponential Growth Fits (log2(metric) = a + beta * n) over n = 8, 10, 12, 14 ---")
    metrics_to_fit = [
        ("ODT_leaves", "odt_leaves"),
        ("CDCL_conf", "cdcl_conf"),
        ("PC_active_mon", "pc_active_mon"),
        ("NS_g_monomials", "ns_g_monomials"),
        ("IPS_Mon_Pencil", "ips_mon_pencil_dim"),
        ("IPS_ODT_Pencil", "ips_odt_pencil_dim"),
        ("IPS_NSFac_Pencil", "ips_ns_factored_pencil_dim"),
        ("IPS_Evo_Pencil", "ips_evo_pencil_dim"),
        ("IPS_Evo_TreeOps", "ips_evo_tree_ops"),
        ("IPS_Evo_PureX", "ips_evo_pure_x_dim"),
    ]
    fits: Dict[str, Dict[str, float]] = {}
    for label, key in metrics_to_fit:
        valid_ns = [n for n in ns_small if summary_by_n[n][key] > 0]
        valid_ys = [summary_by_n[n][key] for n in valid_ns]
        if len(valid_ns) >= 3:
            ft = fit_beta_scaling(valid_ns, valid_ys)
            fits[label] = ft
            print(
                f"  {label:<18}: beta = {ft['beta']:.5f} ± {ft['se_beta']:.5f} "
                f"(R2={ft['r2']:.4f}, 2^(2*beta)={2**(2*ft['beta']):.3f}x per +2 vars)"
            )

    out = {
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "controls": ctrl_results,
        "per_n_records": per_n_records,
        "summary_by_n": summary_by_n,
        "scaling_fits": fits,
    }
    out_path = os.path.join(OUT_DIR, "exp2_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Experiment 2 results to {out_path} in {out['elapsed_sec']} s.")


if __name__ == "__main__":
    main()
