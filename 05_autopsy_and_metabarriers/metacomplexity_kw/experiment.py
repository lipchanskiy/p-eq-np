#!/usr/bin/env python3
"""
Track 10: Metacomplexity (K^t / MCSP) & Karchmer-Wigderson Games
=================================================================
Pure Python 3 (standard library only). Every witness function, BDD,
decision tree, affine/halfspace partition, and KW rectangle protocol
is 100% independently verified on all 2^n inputs.

Experiments:
  EXP 1: Metacomplexity & Compression of Clause-Search Search(Phi)
         and Solution Indicators across Tseitin, PHP, PC3-MUS (n=10),
         Random 3-SAT (UNSAT & SAT, n=6..12).
         Metrics: Shannon entropy H(w), exact Decision Tree (d_DT, L_DT),
         exact Ordered DT (best var order), sifting-optimized ROBDD/MTBDD,
         LZ76 complexity (raw & normalized against random shuffle control),
         zlib compressed bits (raw & structural ratio vs shuffle),
         ANF degree & sparsity.

  EXP 2A: Propositional Search Game Search(Phi) under 5 Rectangle Classes:
         (1) Axis-aligned Boolean Subcubes (Tree-like Resolution)
         (2) Monotone-cut Combinatorial Rectangles (Monotone KW on X x Y)
         (3) Halfspaces / Thresholds (Monotone & Signed Stabbing Planes)
         (4) Affine F_2-Subspaces (Parity Decision Tree / Tree-Res(XOR))
         (5) Arbitrary Non-Monotone Combinatorial Rectangles (KW on X x Y)
         + Exact Essential-Clause Lower Bound & Fooling Set Lower Bound
         + Non-monotonicity index mu(h) & ANF degree of optimal KW cuts.

  EXP 2B: Direct Monotone vs Non-Monotone Karchmer-Wigderson Game
         KW^+(f) vs KW(f) on canonical monotone functions:
         MAJ_5, Triangle(K_4), Perfect-Matching(K_{3,3}), 3-Clique(K_5).
         Exact positive vs negative rectangle areas, cover numbers,
         protocol depths & leaves, and negative-polarity leaf usage.
"""

from collections import Counter, defaultdict
from itertools import combinations
import json
import math
import os
import random
import time
import zlib


# =============================================================================
# 1. Benchmark Formula Generators & Track 1 PC3-MUS Reproduction
# =============================================================================

def eval_clause(clause, x_int):
    """Return True if clause is satisfied by assignment x_int (bit v = x_v)."""
    for v, pos in clause:
        bit = (x_int >> v) & 1
        if (bit == 1 and pos) or (bit == 0 and not pos):
            return True
    return False


def build_formula_tables(n, clauses):
    """Exhaustive bitmask tables on {0,1}^n (n <= 12).
    Returns:
      F_masks: list of m ints, bit x of F_masks[j] is 1 iff C_j(x) == 0.
      V_masks: list of 2^n ints, bit j of V_masks[x] is 1 iff C_j(x) == 0.
      sat_mask: int, bit x is 1 iff Phi(x) == 1.
      unique_masks: list of m ints, bit x of unique_masks[j] is 1 iff V(x) == {j}.
    """
    N = 1 << n
    m = len(clauses)
    full = (1 << N) - 1

    # Precompute var bitmasks on 2^n assignments
    var_pos = [0] * n
    for v in range(n):
        # bit x is 1 iff (x >> v) & 1 == 1
        # Construct efficiently via block doubling
        step = 1 << v
        block = ((1 << step) - 1) << step
        mask = 0
        pos = 0
        while pos < N:
            mask |= block << pos
            pos += step << 1
        var_pos[v] = mask
    var_neg = [full ^ vp for vp in var_pos]

    F_masks = []
    for cl in clauses:
        # C_j(x) == 0 iff every literal is falsified
        fm = full
        for v, pos in cl:
            fm &= var_neg[v] if pos else var_pos[v]
        F_masks.append(fm)

    # V_masks[x]: bitmask of violated clauses at x
    V_masks = [0] * N
    for j, fm in enumerate(F_masks):
        jbit = 1 << j
        tmp = fm
        while tmp:
            lsb = tmp & -tmp
            x = lsb.bit_length() - 1
            V_masks[x] |= jbit
            tmp ^= lsb

    sat_mask = 0
    unique_masks = [0] * m
    for x in range(N):
        vm = V_masks[x]
        if vm == 0:
            sat_mask |= (1 << x)
        elif (vm & (vm - 1)) == 0:
            j = vm.bit_length() - 1
            unique_masks[j] |= (1 << x)

    return F_masks, V_masks, sat_mask, unique_masks, var_pos


def generate_random_3sat(n, m, rng):
    clauses = []
    seen = set()
    while len(clauses) < m:
        vs = tuple(sorted(rng.sample(range(n), 3)))
        signs = tuple(rng.choice((True, False)) for _ in range(3))
        key = (vs, signs)
        if key in seen:
            continue
        seen.add(key)
        clauses.append([(vs[i], signs[i]) for i in range(3)])
    return clauses


def generate_tseitin_general(graph_edges, charges):
    """Tseitin mod-2 CNF on any graph (vertex degrees 2..4)."""
    n = len(graph_edges)
    inc = defaultdict(list)
    for idx, (u, v) in enumerate(graph_edges):
        inc[u].append(idx)
        inc[v].append(idx)
    clauses = []
    for v, evars in sorted(inc.items()):
        d = len(evars)
        b = charges[v]
        for mask in range(1 << d):
            par = mask.bit_count() & 1
            if par != b:
                cl = []
                for i in range(d):
                    bit = (mask >> i) & 1
                    cl.append((evars[i], bit == 0))
                clauses.append(cl)
    return n, clauses


def generate_tseitin_k4():
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    charges = {0: 1, 1: 0, 2: 0, 3: 0}
    return generate_tseitin_general(edges, charges)


def generate_tseitin_w4():
    """Wheel W_4: 5 vertices (hub deg 4, 4 rim deg 3), n=8 edges."""
    edges = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
    charges = {0: 1, 1: 0, 2: 0, 3: 0, 4: 0}
    return generate_tseitin_general(edges, charges)


def generate_tseitin_prism3():
    """Triangular prism (planar 3-regular, 6 vertices, n=9 edges)."""
    edges = [
        (0, 1), (1, 2), (2, 0),
        (3, 4), (4, 5), (5, 3),
        (0, 3), (1, 4), (2, 5),
    ]
    charges = {0: 1, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    return generate_tseitin_general(edges, charges)


def generate_tseitin_k33():
    """K_{3,3} (non-planar 3-regular, 6 vertices, n=9 edges)."""
    edges = [(u, 3 + v) for u in range(3) for v in range(3)]
    charges = {0: 1, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    return generate_tseitin_general(edges, charges)


def generate_tseitin_q3():
    """3-cube Q_3 (3-regular, 8 vertices, n=12 edges)."""
    edges = []
    for u in range(8):
        for bit in (1, 2, 4):
            v = u ^ bit
            if u < v:
                edges.append((u, v))
    charges = {v: (1 if v == 0 else 0) for v in range(8)}
    return generate_tseitin_general(edges, charges)


def generate_php(pigeons, holes):
    n = pigeons * holes
    clauses = []
    for i in range(pigeons):
        clauses.append([(i * holes + j, True) for j in range(holes)])
    for j in range(holes):
        for i1 in range(pigeons):
            for i2 in range(i1 + 1, pigeons):
                clauses.append([(i1 * holes + j, False), (i2 * holes + j, False)])
    return n, clauses


def _run_dynamic_pc3_f2(n, clauses):
    """Minimal exact Dynamic PC_3 over F_2 (reproducing Track 1 EXP 1B)."""
    monoms = []
    m2i = {}
    deg_end = {}
    idx = 0
    for k in range(4):
        for comb in combinations(range(n), k):
            m = 0
            for v in comb:
                m |= (1 << v)
            monoms.append(m)
            m2i[m] = idx
            idx += 1
        deg_end[k] = idx
    lim = deg_end[2]
    mul_var = [[m2i[monoms[i] | (1 << v)] for i in range(lim)] for v in range(n)]

    pivots = {}
    queue = []

    def add_poly(p):
        while p:
            hi = p.bit_length() - 1
            if hi in pivots:
                p ^= pivots[hi]
            else:
                pivots[hi] = p
                if hi < lim:
                    queue.append(p)
                return True
        return False

    for cl in clauses:
        terms = {0: 1}
        for v, pos in cl:
            vb = 1 << v
            nt = {}
            if pos:
                for m, c in terms.items():
                    nt[m] = nt.get(m, 0) ^ c
                    nt[m | vb] = nt.get(m | vb, 0) ^ c
            else:
                for m, c in terms.items():
                    nt[m | vb] = nt.get(m | vb, 0) ^ c
            terms = {m: c for m, c in nt.items() if c}
        p = 0
        for m in terms:
            p |= (1 << m2i[m])
        add_poly(p)

    qi = 0
    while qi < len(queue):
        p = queue[qi]
        qi += 1
        if 0 in pivots:
            return True
        for v in range(n):
            mv = mul_var[v]
            prod = 0
            tmp = p
            while tmp:
                lsb = tmp & -tmp
                i = lsb.bit_length() - 1
                prod ^= (1 << mv[i])
                tmp ^= lsb
            add_poly(prod)
            if 0 in pivots:
                return True
    return 0 in pivots


def generate_pc3_mus_n10():
    """Exact reproduction of Track 1 PC3-MUS (n=10, m=19) counterexample."""
    rng = random.Random(12345)
    for _ in range(3000):
        cl = generate_random_3sat(10, 43, rng)
        _, _, sat_mask, _, _ = build_formula_tables(10, cl)
        if sat_mask != 0:
            continue
        if not _run_dynamic_pc3_f2(10, cl):
            pruned = list(cl)
            i = 0
            while i < len(pruned):
                cand = pruned[:i] + pruned[i + 1:]
                _, _, sm, _, _ = build_formula_tables(10, cand)
                if sm == 0:
                    pruned = cand
                else:
                    i += 1
            assert not _run_dynamic_pc3_f2(10, pruned)
            # Verify MUS
            for i in range(len(pruned)):
                _, _, sm, _, _ = build_formula_tables(10, pruned[:i] + pruned[i + 1:])
                assert sm != 0
            return 10, pruned
    raise RuntimeError("Failed to reproduce PC3-MUS (n=10)")


def prune_to_mus(n, clauses):
    pruned = list(clauses)
    i = 0
    while i < len(pruned):
        cand = pruned[:i] + pruned[i + 1:]
        _, _, sm, _, _ = build_formula_tables(n, cand)
        if sm == 0:
            pruned = cand
        else:
            i += 1
    return pruned


# =============================================================================
# 2. Metacomplexity Surrogates: Entropy, LZ76, zlib, ANF, ROBDD/MTBDD, DT
# =============================================================================

def shannon_entropy(seq):
    N = len(seq)
    cnt = Counter(seq)
    h = 0.0
    for c in cnt.values():
        p = c / N
        h -= p * math.log2(p)
    return h


def lz76_complexity(seq):
    """Exact Lempel-Ziv 1976 phrase count c_LZ on sequence of ints (0..255)."""
    # Encode as bytes/string for fast C-level find()
    s = bytes(seq)
    n = len(s)
    if n == 0:
        return 0
    c = 1
    i = 1
    while i < n:
        # Find longest substring starting at i that occurs in s[0 : i + L - 1]
        # Equivalently: find smallest L >= 1 such that s[i : i+L] is NOT in s[0 : i+L-1]
        # Binary search or linear growth (phrases are short: O(log n))
        L = 1
        while i + L <= n and s.find(s[i:i + L], 0, i + L - 1) != -1:
            L += 1
        c += 1
        i += L
    return c


def zlib_compressed_bits(seq):
    """Compressed bits via zlib level 9 (minus 6-byte fixed header/adler32 overhead)."""
    raw = bytes(seq)
    comp = zlib.compress(raw, 9)
    # Subtract 6 bytes (2-byte zlib header + 4-byte adler32) to measure payload bits cleanly
    return max(1, len(comp) - 6) * 8


def anf_degree_and_sparsity(n, bool_table):
    """Exact F_2 Mobius transform (ANF) of boolean function on 2^n inputs."""
    a = list(bool_table)
    N = 1 << n
    for bit in range(n):
        step = 1 << bit
        for i in range(0, N, step << 1):
            for j in range(step):
                a[i + j + step] ^= a[i + j]
    max_deg = -1
    nz = 0
    for mask, coeff in enumerate(a):
        if coeff:
            nz += 1
            d = mask.bit_count()
            if d > max_deg:
                max_deg = d
    return max_deg, nz


def permute_table(n, table, order):
    """Reorder truth table of length 2^n so level k (top=0) is variable order[k].
    Index idx in output has bit (n-1-k) = value of variable order[k].
    """
    N = 1 << n
    # Map output index -> original x
    # Build via Gray-like / DP doubling: orig_x[idx]
    orig = [0] * N
    for k, v in enumerate(order):
        vbit = 1 << v
        out_bit = 1 << (n - 1 - k)
        for base in range(0, N, out_bit << 1):
            for j in range(out_bit):
                orig[base + out_bit + j] = orig[base + j] | vbit
    return [table[orig[i]] for i in range(N)]


def mtbdd_size_for_order(n, table, order):
    """Exact canonical MTBDD / ROBDD internal node count for given variable order."""
    arr = permute_table(n, table, order)
    # Use negative ints for terminal values so they never collide with internal node IDs >= 0
    cur = [-v - 1 for v in arr]
    next_id = 0
    internal_nodes = 0
    for _ in range(n):
        unique = {}
        nxt = []
        for i in range(0, len(cur), 2):
            lo, hi = cur[i], cur[i + 1]
            if lo == hi:
                nxt.append(lo)
            else:
                key = (lo, hi)
                nid = unique.get(key)
                if nid is None:
                    nid = next_id
                    next_id += 1
                    unique[key] = nid
                    internal_nodes += 1
                nxt.append(nid)
        cur = nxt
    return internal_nodes


def optimize_mtbdd(n, table, n_restarts=15, rng=None):
    """Find near-minimum canonical MTBDD internal node count via restarts + sifting."""
    if rng is None:
        rng = random.Random(7)
    best_order = list(range(n))
    best_sz = mtbdd_size_for_order(n, table, best_order)

    candidates = [list(range(n)), list(reversed(range(n)))]
    for _ in range(n_restarts):
        perm = list(range(n))
        rng.shuffle(perm)
        candidates.append(perm)

    for perm in candidates:
        sz = mtbdd_size_for_order(n, table, perm)
        if sz < best_sz:
            best_sz = sz
            best_order = list(perm)

    # Local adjacent-swap sifting on best_order
    improved = True
    passes = 0
    while improved and passes < 4:
        improved = False
        passes += 1
        for i in range(n - 1):
            best_order[i], best_order[i + 1] = best_order[i + 1], best_order[i]
            sz = mtbdd_size_for_order(n, table, best_order)
            if sz < best_sz:
                best_sz = sz
                improved = True
            else:
                best_order[i], best_order[i + 1] = best_order[i + 1], best_order[i]
    return best_sz, best_order


def exact_ordered_dt_for_order(n, V_masks, order):
    """Exact minimum Ordered Decision Tree (depth, leaves) AND induced witness
    function w_ord(x) for fixed variable ordering `order`.
    Uses bottom-up intersection M(S) = M(S_0) & M(S_1):
    a subcube S is a leaf iff M(S) != 0 and its parent has M(parent) == 0.
    """
    arr = permute_table(n, V_masks, order)
    # Build levels bottom-up: levels[k] has length 2^k, k=n is leaves, k=0 is root
    levels = [None] * (n + 1)
    levels[n] = arr
    for k in range(n - 1, -1, -1):
        prev = levels[k + 1]
        cur = [prev[2 * i] & prev[2 * i + 1] for i in range(1 << k)]
        levels[k] = cur

    # Top-down traversal to extract minimal ordered tree & reuse clause indices
    # to also help MTBDD sharing
    leaf_count = 0
    max_depth = 0
    # Compute witness on permuted indices
    w_perm = [0] * (1 << n)
    used_clauses = set()

    def fill(k, idx):
        nonlocal leaf_count, max_depth
        mask = levels[k][idx]
        if mask != 0:
            leaf_count += 1
            if k > max_depth:
                max_depth = k
            # Prefer already-used clause index to reduce distinct alphabet / boost DAG sharing
            chosen = None
            tmp = mask
            while tmp:
                lsb = tmp & -tmp
                j = lsb.bit_length() - 1
                if j in used_clauses:
                    chosen = j
                    break
                if chosen is None:
                    chosen = j
                tmp ^= lsb
            used_clauses.add(chosen)
            span = 1 << (n - k)
            start = idx * span
            for p in range(start, start + span):
                w_perm[p] = chosen
            return
        fill(k + 1, 2 * idx)
        fill(k + 1, 2 * idx + 1)

    fill(0, 0)

    # Un-permute w_perm back to original x indexing
    N = 1 << n
    orig = [0] * N
    for k, v in enumerate(order):
        vbit = 1 << v
        out_bit = 1 << (n - 1 - k)
        for base in range(0, N, out_bit << 1):
            for j in range(out_bit):
                orig[base + out_bit + j] = orig[base + j] | vbit
    w_orig = [0] * N
    for idx in range(N):
        w_orig[orig[idx]] = w_perm[idx]

    return max_depth, leaf_count, w_orig


def optimize_ordered_dt(n, V_masks, n_restarts=25, rng=None):
    """Find best variable ordering minimizing Ordered DT leaves (then depth)."""
    if rng is None:
        rng = random.Random(13)
    best_order = list(range(n))
    bd, bl, bw = exact_ordered_dt_for_order(n, V_masks, best_order)

    candidates = [list(reversed(range(n)))]
    for _ in range(n_restarts):
        p = list(range(n))
        rng.shuffle(p)
        candidates.append(p)

    for p in candidates:
        d, l, w = exact_ordered_dt_for_order(n, V_masks, p)
        if (l, d) < (bl, bd):
            bd, bl, bw, best_order = d, l, w, list(p)

    # Sifting
    improved = True
    passes = 0
    while improved and passes < 4:
        improved = False
        passes += 1
        for i in range(n - 1):
            best_order[i], best_order[i + 1] = best_order[i + 1], best_order[i]
            d, l, w = exact_ordered_dt_for_order(n, V_masks, best_order)
            if (l, d) < (bl, bd):
                bd, bl, bw = d, l, w
                improved = True
            else:
                best_order[i], best_order[i + 1] = best_order[i + 1], best_order[i]
    return bd, bl, bw, best_order


def verify_witness(n, V_masks, w):
    """100% exhaustive check that C_{w(x)}(x) == 0 for every x in {0,1}^n."""
    assert len(w) == (1 << n)
    for x, j in enumerate(w):
        if not ((V_masks[x] >> j) & 1):
            raise AssertionError(f"Invalid witness at x={x}: clause {j} is NOT violated!")


# =============================================================================
# 3. Exact / Optimal Decision Tree (Axis-Aligned Subcubes = Tree-like Res)
# =============================================================================

def solve_subcube_dt(n, clauses, F_masks, var_pos, exact_budget=220000):
    """Find minimum-depth (and leaf-optimized) Boolean Subcube Decision Tree
    for Search(Phi).
    Returns: (depth, leaves, witness_table, is_exact_depth)
    """
    m = len(clauses)
    cl_pos = [0] * m
    cl_neg = [0] * m
    for j, cl in enumerate(clauses):
        rp = 0
        rn = 0
        for v, pos in cl:
            if pos:
                rn |= (1 << v)  # positive literal falsified when x_v = 0
            else:
                rp |= (1 << v)  # negative literal falsified when x_v = 1
        cl_pos[j] = rp
        cl_neg[j] = rn

    def find_falsified(pm, nm):
        for j in range(m):
            if (cl_pos[j] & pm) == cl_pos[j] and (cl_neg[j] & nm) == cl_neg[j]:
                return j
        return -1

    # Fast heuristic upper bound first (unit-first + max-clause-shortening)
    def greedy_tree(pm, nm):
        fj = find_falsified(pm, nm)
        if fj != -1:
            return (0, 1, ("leaf", fj))
        assigned = pm | nm
        # Check for unit clauses (falsifying one literal immediately finishes one branch)
        unit_vars = set()
        var_score = [0] * n
        for j in range(m):
            # Ignore already satisfied clauses
            if (cl_pos[j] & nm) or (cl_neg[j] & pm):
                continue
            rem_p = cl_pos[j] & ~pm
            rem_n = cl_neg[j] & ~nm
            rem = rem_p | rem_n
            rc = rem.bit_count()
            if rc == 1:
                unit_vars.add(rem.bit_length() - 1)
            weight = 16 if rc == 1 else (4 if rc == 2 else 1)
            tmp = rem
            while tmp:
                lsb = tmp & -tmp
                var_score[lsb.bit_length() - 1] += weight
                tmp ^= lsb

        if unit_vars:
            best_v = max(unit_vars, key=lambda v: var_score[v])
        else:
            best_v = max((v for v in range(n) if not ((assigned >> v) & 1)),
                         key=lambda v: var_score[v])
        d0, l0, t0 = greedy_tree(pm, nm | (1 << best_v))
        d1, l1, t1 = greedy_tree(pm | (1 << best_v), nm)
        return (1 + max(d0, d1), l0 + l1, ("node", best_v, t0, t1))

    ub_d, ub_l, best_tree = greedy_tree(0, 0)

    # Exact iterative-deepening check for minimum depth with memoization
    # Memo stores: state -> (proven_min_depth_lb, exact_flag, opt_tree_if_exact)
    # Simpler: memo_fail[(pm, nm)] = max d proven impossible; memo_ok[(pm, nm)] = (d, l, tree)
    memo_fail = {}
    memo_ok = {}
    nodes_visited = 0
    budget_hit = False

    def can_solve(pm, nm, d):
        nonlocal nodes_visited, budget_hit
        fj = find_falsified(pm, nm)
        if fj != -1:
            return (0, 1, ("leaf", fj))
        if d == 0:
            return None
        state = (pm, nm)
        ok = memo_ok.get(state)
        if ok is not None and ok[0] <= d:
            return ok
        if memo_fail.get(state, -1) >= d:
            return None

        nodes_visited += 1
        if nodes_visited > exact_budget:
            budget_hit = True
            return None

        assigned = pm | nm
        # Score candidate variables (unit clauses first, then shortest active clauses)
        scores = []
        var_sc = [0] * n
        unit_set = 0
        for j in range(m):
            if (cl_pos[j] & nm) or (cl_neg[j] & pm):
                continue
            rem = (cl_pos[j] & ~pm) | (cl_neg[j] & ~nm)
            rc = rem.bit_count()
            if rc == 1:
                unit_set |= rem
                w = 20
            elif rc == 2:
                w = 5
            else:
                w = 1
            tmp = rem
            while tmp:
                lsb = tmp & -tmp
                var_sc[lsb.bit_length() - 1] += w
                tmp ^= lsb

        for v in range(n):
            if not ((assigned >> v) & 1):
                if var_sc[v] > 0:
                    scores.append((1 if ((unit_set >> v) & 1) else 0, var_sc[v], v))
        scores.sort(reverse=True)

        # At d == 1, check fast if any variable makes both sides falsified
        if d == 1:
            for _, _, v in scores:
                vb = 1 << v
                j0 = find_falsified(pm, nm | vb)
                if j0 != -1:
                    j1 = find_falsified(pm | vb, nm)
                    if j1 != -1:
                        res = (1, 2, ("node", v, ("leaf", j0), ("leaf", j1)))
                        memo_ok[state] = res
                        return res
            memo_fail[state] = 1
            return None

        best_here = None
        for _, _, v in scores:
            vb = 1 << v
            r0 = can_solve(pm, nm | vb, d - 1)
            if budget_hit:
                return None
            if r0 is None:
                continue
            r1 = can_solve(pm | vb, nm, d - 1)
            if budget_hit:
                return None
            if r1 is None:
                continue
            cand = (1 + max(r0[0], r1[0]), r0[1] + r1[1], ("node", v, r0[2], r1[2]))
            if best_here is None or (cand[0], cand[1]) < (best_here[0], best_here[1]):
                best_here = cand
                # If we already achieved smaller depth or very small leaves, keep checking top few
                if best_here[1] <= d + 2:
                    break

        if best_here is not None:
            memo_ok[state] = best_here
            return best_here
        memo_fail[state] = max(memo_fail.get(state, -1), d)
        return None

    exact_depth = True
    final_d, final_l, final_tree = ub_d, ub_l, best_tree
    # Test decreasing depths from ub_d - 1 down to 1, or increasing from 1..ub_d-1
    # Increasing from 1 finds optimal depth immediately!
    for target_d in range(1, ub_d + 1):
        budget_hit = False
        nodes_visited = 0
        res = can_solve(0, 0, target_d)
        if budget_hit:
            exact_depth = False
            break
        if res is not None:
            final_d, final_l, final_tree = res
            break

    # Extract & verify witness table on all 2^n inputs
    N = 1 << n
    w_dt = [0] * N

    def eval_tree(node, x):
        while node[0] != "leaf":
            _, v, t0, t1 = node
            node = t1 if ((x >> v) & 1) else t0
        return node[1]

    for x in range(N):
        w_dt[x] = eval_tree(final_tree, x)

    return final_d, final_l, w_dt, exact_depth


# =============================================================================
# 4. General Blind Partition Engine (Affine F_2, Halfspaces, Monotone/NonMon KW)
# =============================================================================

def essential_seeded_cover_score(U, F_masks, unique_masks):
    """100% blind universal lower/upper cover estimate for subset U of {0,1}^n.
    Returns (cover_size, essential_count, is_monochromatic).
    """
    if U == 0:
        return (0, 0, True)
    # Fast monochromatic check
    for fm in F_masks:
        if (U & fm) == U:
            return (1, 1, True)

    # Step 1: Collect essential (forced) clauses hitting unique-violation points in U
    covered = 0
    ess = 0
    for j, um in enumerate(unique_masks):
        if U & um:
            ess += 1
            covered |= (U & F_masks[j])
    rem = U ^ covered
    if rem == 0:
        return (ess, ess, False)

    # Step 2: Greedy set cover on remaining uncovered points
    cnt = ess
    while rem:
        best_cov = 0
        for fm in F_masks:
            c = (rem & fm).bit_count()
            if c > best_cov:
                best_cov = c
                best_fm = fm
        if best_cov == 0:
            raise AssertionError("Uncoverable point in UNSAT formula!")
        rem &= ~best_fm
        cnt += 1
        if cnt > len(F_masks):
            break
    return (cnt, ess, False)


def verify_partition_tree(n, F_masks, tree, full_mask):
    """Independently verify that every leaf of a partition tree is monochromatic
    and the leaves form an exact disjoint partition of {0,1}^n.
    Returns (depth, leaves, witness_table).
    """
    N = 1 << n
    seen = 0
    w = [-1] * N
    leaves = 0
    max_d = 0

    def walk(node, U, d):
        nonlocal seen, leaves, max_d
        kind = node[0]
        if kind == "leaf":
            j = node[1]
            assert U != 0, "Empty leaf!"
            assert (U & F_masks[j]) == U, f"Leaf not monochromatic for clause {j}!"
            assert (seen & U) == 0, "Overlapping leaves!"
            seen |= U
            leaves += 1
            if d > max_d:
                max_d = d
            tmp = U
            while tmp:
                lsb = tmp & -tmp
                w[lsb.bit_length() - 1] = j
                tmp ^= lsb
            return
        _, cut_mask, t0, t1 = node
        U0 = U & ~cut_mask
        U1 = U & cut_mask
        assert U0 != 0 and U1 != 0, "Degenerate cut!"
        walk(t0, U0, d + 1)
        walk(t1, U1, d + 1)

    walk(tree, full_mask, 0)
    assert seen == full_mask, "Partition does not cover full {0,1}^n!"
    return max_d, leaves, w


def build_blind_partition_tree(n, F_masks, unique_masks, candidate_cuts, beam_width=2, max_depth_cap=16):
    """Build a verified binary partition tree using cuts from `candidate_cuts`
    (list of (label, cut_mask_on_2n)).
    Uses exact depth-0 and depth-1 checks + essential-seeded cover heuristic
    with shallow lookahead/beam at top levels.
    """
    N = 1 << n
    full = (1 << N) - 1
    m = len(F_masks)

    def find_mono_clause(U):
        for j, fm in enumerate(F_masks):
            if (U & fm) == U:
                return j
        return -1

    def solve(U, depth_so_far, allow_beam):
        j = find_mono_clause(U)
        if j != -1:
            return (0, 1, ("leaf", j))
        if depth_so_far >= max_depth_cap:
            # Fallback: split on any separating variable bit
            for _, cm in candidate_cuts:
                u0 = U & ~cm
                u1 = U & cm
                if u0 and u1:
                    r0 = solve(u0, depth_so_far + 1, False)
                    r1 = solve(u1, depth_so_far + 1, False)
                    return (1 + max(r0[0], r1[0]), r0[1] + r1[1], ("node", cm, r0[2], r1[2]))
            raise RuntimeError("No valid cut found!")

        # Collect distinct non-trivial splits on U
        seen_splits = set()
        scored = []
        u_cnt = U.bit_count()

        for lbl, cm in candidate_cuts:
            u1 = U & cm
            if u1 == 0 or u1 == U:
                continue
            u0 = U ^ u1
            key = (u0, u1) if u0 < u1 else (u1, u0)
            if key in seen_splits:
                continue
            seen_splits.add(key)

            # Fast depth-1 exact check!
            j0 = find_mono_clause(u0)
            j1 = find_mono_clause(u1)
            if j0 != -1 and j1 != -1:
                return (1, 2, ("node", cm, ("leaf", j0), ("leaf", j1)))

            c0, e0, m0 = (1, 1, True) if j0 != -1 else essential_seeded_cover_score(u0, F_masks, unique_masks)
            c1, e1, m1 = (1, 1, True) if j1 != -1 else essential_seeded_cover_score(u1, F_masks, unique_masks)

            # Primary score: minimize max(c0, c1), then c0 + c1, then max(e0, e1), then balance
            bal = abs(u0.bit_count() - u1.bit_count()) / u_cnt
            score = (max(c0, c1), c0 + c1, max(e0, e1), e0 + e1, bal)
            scored.append((score, cm, u0, u1, j0, j1))

        scored.sort(key=lambda t: t[0])
        k_try = min(beam_width if allow_beam else 1, len(scored))
        best = None
        for idx in range(k_try):
            _, cm, u0, u1, j0, j1 = scored[idx]
            r0 = (0, 1, ("leaf", j0)) if j0 != -1 else solve(u0, depth_so_far + 1, allow_beam and depth_so_far < 2)
            r1 = (0, 1, ("leaf", j1)) if j1 != -1 else solve(u1, depth_so_far + 1, allow_beam and depth_so_far < 2)
            cand = (1 + max(r0[0], r1[0]), r0[1] + r1[1], ("node", cm, r0[2], r1[2]))
            if best is None or (cand[0], cand[1]) < (best[0], best[1]):
                best = cand
        return best

    d, l, tree = solve(full, 0, beam_width > 1)
    vd, vl, w = verify_partition_tree(n, F_masks, tree, full)
    assert vd == d and vl == l
    return d, l, w, tree


def build_all_parity_cuts(n, var_pos):
    """Precompute ALL 2^n - 1 non-zero F_2 linear parity masks in O(2^n) bit-ops."""
    P = [0] * (1 << n)
    for v in range(n):
        P[1 << v] = var_pos[v]
    for a in range(1, 1 << n):
        lsb = a & -a
        if a != lsb:
            P[a] = P[a ^ lsb] ^ P[lsb]
    return [(f"par:{a}", P[a]) for a in range(1, 1 << n)]


def build_halfspace_cuts(n, clauses, var_pos, signed=False):
    """Build blind halfspace cuts sum(w_i x_i) >= t.
    If signed=False: monotone weights w_i in {0, 1} (all subsets of size <= 4,
                     all complements of size <= 4, plus clause variable supports).
    If signed=True:  monotone halfspaces + signed clause vectors + pairwise
                     sums/differences + small signed supports.
    """
    N = 1 << n
    full = (1 << N) - 1
    seen_masks = set()
    cuts = []

    def add_weight_vec(w_vec, tag):
        # Compute score(x) = sum w_i x_i for all x in 0..N-1 in O(N) DP
        vals = [0] * N
        for v, wi in enumerate(w_vec):
            if wi == 0:
                continue
            step = 1 << v
            for base in range(0, N, step << 1):
                for j in range(step):
                    vals[base + step + j] += wi
        distinct = sorted(set(vals))
        for t in distinct[1:]:
            mask = 0
            for x, val in enumerate(vals):
                if val >= t:
                    mask |= (1 << x)
            if mask == 0 or mask == full:
                continue
            canon = mask if mask < (full ^ mask) else (full ^ mask)
            if canon not in seen_masks:
                seen_masks.add(canon)
                cuts.append((f"{tag}>={t}", mask))

    # 1. Monotone subsets of size 1..4 (and complements of size 1..3 for n>=7)
    max_k = min(4, n)
    subset_set = set()
    for k in range(1, max_k + 1):
        for comb in combinations(range(n), k):
            subset_set.add(comb)
    if n >= 7:
        for k in range(1, min(3, n - max_k) + 1):
            for comb in combinations(range(n), k):
                comp = tuple(v for v in range(n) if v not in comb)
                subset_set.add(comp)
    subset_set.add(tuple(range(n)))
    # Also add clause variable supports
    for cl in clauses:
        subset_set.add(tuple(sorted(v for v, _ in cl)))

    for comb in sorted(subset_set):
        w = [0] * n
        for v in comb:
            w[v] = 1
        add_weight_vec(w, f"mon:{comb}")

    if signed:
        # Clause literal vectors + pairwise combinations
        cl_vecs = []
        for cl in clauses:
            w = [0] * n
            for v, pos in cl:
                w[v] = 1 if pos else -1
            cl_vecs.append(tuple(w))
            add_weight_vec(w, "cl")
        # Signed vectors of support size 2 (all) and 3 (from clauses or n <= 9)
        for v1, v2 in combinations(range(n), 2):
            w = [0] * n
            w[v1] = 1
            w[v2] = -1
            add_weight_vec(w, f"s2:{v1}-{v2}")
        if n <= 9:
            for v1, v2, v3 in combinations(range(n), 3):
                for s2, s3 in ((1, -1), (-1, 1), (-1, -1)):
                    w = [0] * n
                    w[v1], w[v2], w[v3] = 1, s2, s3
                    add_weight_vec(w, "s3")
        # Pairwise sums of clause vectors sharing a variable
        seen_vec = set(cl_vecs)
        for i in range(len(cl_vecs)):
            wi = cl_vecs[i]
            for j in range(i + 1, min(len(cl_vecs), i + 10)):
                wj = cl_vecs[j]
                if any(wi[v] != 0 and wj[v] != 0 for v in range(n)):
                    ws = tuple(wi[v] + wj[v] for v in range(n))
                    if ws not in seen_vec and any(ws):
                        seen_vec.add(ws)
                        add_weight_vec(ws, "cl2")
    return cuts


# =============================================================================
# 5. Combinatorial Rectangle KW Engine (Monotone vs Non-Monotone on X x Y)
# =============================================================================

def choose_balanced_bipartition(n, clauses):
    """Choose a balanced bipartition X, Y (|X|=floor(n/2), |Y|=ceil(n/2))
    minimizing crossing clauses (greedy Kernighan-Lin / min-cut).
    """
    nA = n // 2
    # Start with [0..nA-1] vs [nA..n-1] and run KL swaps
    best_X = set(range(nA))

    def cut_cost(Xset):
        c = 0
        for cl in clauses:
            hasA = any(v in Xset for v, _ in cl)
            hasB = any(v not in Xset for v, _ in cl)
            if hasA and hasB:
                c += 1
        return c

    best_cost = cut_cost(best_X)
    rng = random.Random(99)
    for trial in range(25):
        if trial == 0:
            X = set(range(nA))
        else:
            perm = list(range(n))
            rng.shuffle(perm)
            X = set(perm[:nA])
        cost = cut_cost(X)
        improved = True
        while improved:
            improved = False
            Y = [v for v in range(n) if v not in X]
            for u in list(X):
                for v in Y:
                    X.remove(u)
                    X.add(v)
                    nc = cut_cost(X)
                    if nc < cost:
                        cost = nc
                        improved = True
                        break
                    else:
                        X.remove(v)
                        X.add(u)
                if improved:
                    break
        if cost < best_cost:
            best_cost = cost
            best_X = set(X)

    X_vars = sorted(best_X)
    Y_vars = [v for v in range(n) if v not in best_X]
    return X_vars, Y_vars, best_cost


def is_monotone_boolean_fn(k, mask):
    """Exact check: is bitmask `mask` over {0,1}^k a monotone Boolean function?
    (i.e. for all u and bit i with u_i=0, f(u) <= f(u | 2^i)).
    """
    K = 1 << k
    for u in range(K):
        if (mask >> u) & 1:
            for bit in range(k):
                if not ((u >> bit) & 1):
                    if not ((mask >> (u | (1 << bit))) & 1):
                        return False
    return True


def non_monotonicity_index(k, mask):
    """Fraction of directed upward hypercube edges (u -> u | 2^i) where
    f(u) = 1 and f(u | 2^i) = 0, normalized by total active edges
    where f(u) != f(u | 2^i) (so pure monotone = 0.0, pure parity = 0.50).
    Returns (mu_flip_fraction, mu_global_fraction).
    """
    K = 1 << k
    total_edges = k * (K >> 1)
    violations = 0
    changes = 0
    for u in range(K):
        fu = (mask >> u) & 1
        for bit in range(k):
            if not ((u >> bit) & 1):
                fv = (mask >> (u | (1 << bit))) & 1
                if fu != fv:
                    changes += 1
                    if fu == 1 and fv == 0:
                        violations += 1
    if changes == 0:
        return 0.0, 0.0
    return violations / changes, violations / total_edges


def upper_closure_mask(k, seed_mask):
    """Smallest monotone function >= seed_mask on {0,1}^k."""
    m = seed_mask
    K = 1 << k
    for bit in range(k):
        step = 1 << bit
        for u in range(K):
            if (m >> u) & 1 and not ((u >> bit) & 1):
                m |= (1 << (u | step))
    return m


def generate_monotone_functions(k, active_proj_masks):
    """Generate monotone Boolean functions on {0,1}^k.
    For k <= 4: ALL monotone functions (exact Dedekind set: 18 for k=3, 166 for k=4).
    For k = 5, 6: all monotone thresholds (sum_{i in S} x_i >= t for all S),
                  all single/pair-term monotone DNFs/CNFs, and upper closures of
                  clause projections & their unions/intersections.
    Every returned mask is verified 100% monotone!
    """
    K = 1 << k
    full = (1 << K) - 1
    mons = set()

    if k <= 4:
        # Generate all monotone functions via BFS over antichains / upper closures
        # Elements of {0,1}^k ordered by popcount; build up-sets recursively
        # For k=4, 168 functions is instantaneous via recursion on bit k-1
        def all_mon(dim):
            if dim == 0:
                return [0, 1]
            sub = all_mon(dim - 1)
            shift = 1 << (dim - 1)
            res = []
            # f = (f0, f1) is monotone iff f0, f1 monotone and f0 <= f1 (i.e. (f0 & ~f1) == 0)
            for f0 in sub:
                for f1 in sub:
                    if (f0 & ~f1) == 0:
                        res.append(f0 | (f1 << shift))
            return res
        for fm in all_mon(k):
            if fm != 0 and fm != full:
                mons.add(fm)
    else:
        # 1. All monotone thresholds sum_{i in S} x_i >= t for all S != empty
        for s_mask in range(1, 1 << k):
            w_bits = [i for i in range(k) if (s_mask >> i) & 1]
            vals = [((u & s_mask).bit_count()) for u in range(K)]
            for t in range(1, len(w_bits) + 1):
                fm = 0
                for u, val in enumerate(vals):
                    if val >= t:
                        fm |= (1 << u)
                if fm != 0 and fm != full:
                    mons.add(fm)
        # 2. All upper closures of singletons and pairs of low-weight points
        for u in range(1, K):
            if u.bit_count() <= 3:
                fm = upper_closure_mask(k, 1 << u)
                if fm != 0 and fm != full:
                    mons.add(fm)
        # 3. Upper closures of clause projections and their complements/unions
        for pm in active_proj_masks:
            if pm != 0 and pm != full:
                for base in (pm, full ^ pm):
                    fm = upper_closure_mask(k, base)
                    if fm != 0 and fm != full:
                        mons.add(fm)
        # Pairwise unions/intersections of a subset of monotone functions
        base_list = list(mons)[:60]
        for i in range(len(base_list)):
            for j in range(i + 1, min(len(base_list), i + 12)):
                for fm in (base_list[i] | base_list[j], base_list[i] & base_list[j]):
                    if fm != 0 and fm != full:
                        mons.add(fm)

    # Verify 100% monotonicity!
    for fm in mons:
        assert is_monotone_boolean_fn(k, fm), "Non-monotone function leaked!"
    return sorted(mons)


def solve_kw_rectangle_game(n, clauses, X_vars, Y_vars, monotone_only=False):
    """Solve Propositional Search Game Search(Phi) via combinatorial rectangles
    R = A x B over bipartition (X_vars, Y_vars).
    If monotone_only=True: Alice/Bob 1-bit messages MUST be monotone Boolean functions.
    If monotone_only=False: Alice/Bob may use ARBITRARY non-monotone Boolean functions.

    Returns dict with:
      depth, leaves, cut_stats (mean mu, max mu, mean ANF deg), fooling_lb, essential_lb,
      and full 100% verification on all 2^n inputs!
    """
    nA, nB = len(X_vars), len(Y_vars)
    NA, NB = 1 << nA, 1 << nB
    fullA, fullB = (1 << NA) - 1, (1 << NB) - 1
    m = len(clauses)

    posX = {v: i for i, v in enumerate(X_vars)}
    posY = {v: i for i, v in enumerate(Y_vars)}

    # Each clause C_j defines rectangle A_j x B_j where C_j is falsified!
    A_cl = []
    B_cl = []
    for cl in clauses:
        am = fullA
        bm = fullB
        for v, pos in cl:
            if v in posX:
                bit = posX[v]
                vm = 0
                for a in range(NA):
                    if ((a >> bit) & 1) == (0 if pos else 1):
                        vm |= (1 << a)
                am &= vm
            else:
                bit = posY[v]
                vm = 0
                for b in range(NB):
                    if ((b >> bit) & 1) == (0 if pos else 1):
                        vm |= (1 << b)
                bm &= vm
        A_cl.append(am)
        B_cl.append(bm)

    # Precompute unique-violation matrix U_uniq[j] = list of (a, b) with V(a,b) == {j}
    # Represented as row-masks per clause: uniq_row_B[j][a] = mask of b where V(a,b)=={j}
    # Actually even faster: represent rectangle A x B cells via per-row bitmask of B!
    # Wait: NA <= 64, NB <= 64!
    # For each (a, b), compute V_grid[a][b] = clause bitmask
    V_grid = [[0] * NB for _ in range(NA)]
    uniq_cells_by_cl = [[] for _ in range(m)]
    for j in range(m):
        jbit = 1 << j
        am, bm = A_cl[j], B_cl[j]
        ta = am
        while ta:
            la = ta & -ta
            a = la.bit_length() - 1
            tb = bm
            while tb:
                lb = tb & -tb
                b = lb.bit_length() - 1
                V_grid[a][b] |= jbit
                tb ^= lb
            ta ^= la

    # Verify UNSAT on entire grid!
    for a in range(NA):
        for b in range(NB):
            vm = V_grid[a][b]
            assert vm != 0, "Formula is SAT!"
            if (vm & (vm - 1)) == 0:
                j = vm.bit_length() - 1
                uniq_cells_by_cl[j].append((a, b))

    # Build fast unique-cell lookup: for each clause j, store list of (a_bit, b_bit)
    # Better: for each clause j, store mask of rows A having unique cells, and for each a, mask of b
    uniq_A_mask = [0] * m
    uniq_B_by_a = [dict() for _ in range(m)]
    for j in range(m):
        for a, b in uniq_cells_by_cl[j]:
            uniq_A_mask[j] |= (1 << a)
            uniq_B_by_a[j][a] = uniq_B_by_a[j].get(a, 0) | (1 << b)

    essential_root = sum(1 for j in range(m) if uniq_A_mask[j] != 0)

    # Greedy Fooling Set lower bound on A x B (clique in rectangle-incompatibility graph)
    # Two points (a,b) and (a',b') are incompatible iff NO clause covers all 4 corners:
    # V(a,b) & V(a,b') & V(a',b) & V(a',b') == 0!
    # Prioritize points with smallest |V(a,b)| (hardest to pair!)
    pts = [(V_grid[a][b].bit_count(), a, b) for a in range(NA) for b in range(NB)]
    pts.sort()
    # Pick greedy maximal clique (fooling set) across 5 randomized tie-breaks
    best_fool = 0
    rng_f = random.Random(42)
    sample_pts = pts[:min(len(pts), 400)]
    for trial in range(5):
        order = list(sample_pts)
        if trial > 0:
            # Shuffle within same |V| buckets
            rng_f.shuffle(order)
            order.sort(key=lambda t: t[0])
        clique = []
        for _, a, b in order:
            vab = V_grid[a][b]
            ok = True
            for a2, b2 in clique:
                if (vab & V_grid[a][b2] & V_grid[a2][b] & V_grid[a2][b2]) != 0:
                    ok = False
                    break
            if ok:
                clique.append((a, b))
        if len(clique) > best_fool:
            best_fool = len(clique)

    # Precompute candidate cut pools for Alice (on NA) and Bob (on NB)
    monA = generate_monotone_functions(nA, A_cl)
    monB = generate_monotone_functions(nB, B_cl)

    if monotone_only:
        poolA = [("monA", fm) for fm in monA]
        poolB = [("monB", fm) for fm in monB]
    else:
        seenA = set(monA)
        poolA = [("monA", fm) for fm in monA]
        # Add ALL 2^nA - 1 parities on X
        for coeff in range(1, 1 << nA):
            fm = 0
            for a in range(NA):
                if (a & coeff).bit_count() & 1:
                    fm |= (1 << a)
            if fm != 0 and fm != fullA and fm not in seenA and (fullA ^ fm) not in seenA:
                seenA.add(fm)
                poolA.append(("parA", fm))
        # Add clause projections A_j and pairwise unions
        for j in range(m):
            fm = A_cl[j]
            if fm != 0 and fm != fullA and fm not in seenA and (fullA ^ fm) not in seenA:
                seenA.add(fm)
                poolA.append(("clA", fm))

        seenB = set(monB)
        poolB = [("monB", fm) for fm in monB]
        for coeff in range(1, 1 << nB):
            fm = 0
            for b in range(NB):
                if (b & coeff).bit_count() & 1:
                    fm |= (1 << b)
            if fm != 0 and fm != fullB and fm not in seenB and (fullB ^ fm) not in seenB:
                seenB.add(fm)
                poolB.append(("parB", fm))
        for j in range(m):
            fm = B_cl[j]
            if fm != 0 and fm != fullB and fm not in seenB and (fullB ^ fm) not in seenB:
                seenB.add(fm)
                poolB.append(("clB", fm))

    def find_mono_rect(A, B):
        for j in range(m):
            if (A & A_cl[j]) == A and (B & B_cl[j]) == B:
                return j
        return -1

    def rect_cover_score(A, B):
        """Essential-seeded rectangle cover score on A x B."""
        j_mono = find_mono_rect(A, B)
        if j_mono != -1:
            return (1, 1, True)
        # Essential clauses on A x B
        ess_cls = []
        for j in range(m):
            am = A & uniq_A_mask[j]
            if am:
                # Check if any a in am has uniq_B_by_a[j][a] & B != 0
                found = False
                ta = am
                while ta:
                    la = ta & -ta
                    a = la.bit_length() - 1
                    if uniq_B_by_a[j][a] & B:
                        found = True
                        break
                    ta ^= la
                if found:
                    ess_cls.append(j)

        # Track uncovered cells per active row a: rem[a] = mask of uncovered b in B
        rows = []
        ta = A
        while ta:
            la = ta & -ta
            rows.append(la.bit_length() - 1)
            ta ^= la

        rem = [B] * len(rows)
        for j in ess_cls:
            aj = A_cl[j]
            nbj = ~B_cl[j]
            for idx, a in enumerate(rows):
                if (aj >> a) & 1:
                    rem[idx] &= nbj

        uncov = sum(r.bit_count() for r in rem)
        cnt = len(ess_cls)
        if uncov == 0:
            return (cnt, len(ess_cls), False)

        # Greedy cover remaining cells
        # Only consider clauses intersecting both A and B
        act_cls = [j for j in range(m) if (A & A_cl[j]) and (B & B_cl[j])]
        while uncov > 0:
            best_gain = 0
            best_j = -1
            for j in act_cls:
                aj = A_cl[j]
                bj = B_cl[j]
                g = 0
                for idx, a in enumerate(rows):
                    if rem[idx] and ((aj >> a) & 1):
                        g += (rem[idx] & bj).bit_count()
                if g > best_gain:
                    best_gain = g
                    best_j = j
            if best_gain == 0:
                raise AssertionError("Uncoverable cell in A x B!")
            aj = A_cl[best_j]
            nbj = ~B_cl[best_j]
            for idx, a in enumerate(rows):
                if rem[idx] and ((aj >> a) & 1):
                    rem[idx] &= nbj
            uncov -= best_gain
            cnt += 1
        return (cnt, len(ess_cls), False)

    def make_nonmon_dynamic_cuts(A, B):
        """Generate dynamic arbitrary non-monotone cuts tailored to current rectangle A x B:
        (1) Exact depth-1 check (can Alice or Bob finish in 1 bit?)
        (2) Profile-similarity bisection + 1-row Kernighan-Lin refinement on A and B.
        """
        dynA = []
        dynB = []
        # Check Alice 1-bit exact finish: B <= B_j for a subset J_B; can 2 clauses cover A?
        JB = [j for j in range(m) if (B & B_cl[j]) == B and (A & A_cl[j])]
        for i in range(len(JB)):
            aj1 = A & A_cl[JB[i]]
            if aj1 == A:
                return ("mono", JB[i]), [], []
            for k in range(i + 1, len(JB)):
                if (aj1 | (A & A_cl[JB[k]])) == A:
                    return ("alice1", aj1, JB[i], JB[k]), [], []
        JA = [j for j in range(m) if (A & A_cl[j]) == A and (B & B_cl[j])]
        for i in range(len(JA)):
            bj1 = B & B_cl[JA[i]]
            if bj1 == B:
                return ("mono", JA[i]), [], []
            for k in range(i + 1, len(JA)):
                if (bj1 | (B & B_cl[JA[k]])) == B:
                    return ("bob1", bj1, JA[i], JA[k]), [], []

        # Dynamic profile-clustering cuts on A (arbitrary non-monotone!)
        # For each active row a in A, compute its essential-clause profile on B
        act_rows = []
        ta = A
        while ta:
            la = ta & -ta
            act_rows.append(la.bit_length() - 1)
            ta ^= la

        if len(act_rows) >= 2:
            # Group rows by which active clauses cover the most of B on that row
            # Seed 2-means / farthest-first on row clause-profiles
            row_prof = {}
            for a in act_rows:
                pm = 0
                for j in range(m):
                    if ((A_cl[j] >> a) & 1) and (B & B_cl[j]):
                        pm |= (1 << j)
                row_prof[a] = pm
            # Pick 2 rows with minimum profile overlap (maximum XOR distance)
            a0 = act_rows[0]
            a1 = max(act_rows, key=lambda a: (row_prof[a] ^ row_prof[a0]).bit_count())
            a0 = max(act_rows, key=lambda a: (row_prof[a] ^ row_prof[a1]).bit_count())
            if row_prof[a0] != row_prof[a1]:
                mask0 = 0
                for a in act_rows:
                    d0 = (row_prof[a] ^ row_prof[a0]).bit_count()
                    d1 = (row_prof[a] ^ row_prof[a1]).bit_count()
                    if d0 <= d1:
                        mask0 |= (1 << a)
                if mask0 != 0 and mask0 != A:
                    dynA.append(("profA", mask0))

            # Also: for each clause j covering >= 20% of A, put rows covered by j on one side
            for j in range(m):
                if (B & B_cl[j]):
                    m0 = A & A_cl[j]
                    if m0 != 0 and m0 != A:
                        dynA.append(("peelA", m0))

        act_cols = []
        tb = B
        while tb:
            lb = tb & -tb
            act_cols.append(lb.bit_length() - 1)
            tb ^= lb

        if len(act_cols) >= 2:
            col_prof = {}
            for b in act_cols:
                pm = 0
                for j in range(m):
                    if ((B_cl[j] >> b) & 1) and (A & A_cl[j]):
                        pm |= (1 << j)
                col_prof[b] = pm
            b0 = act_cols[0]
            b1 = max(act_cols, key=lambda b: (col_prof[b] ^ col_prof[b0]).bit_count())
            b0 = max(act_cols, key=lambda b: (col_prof[b] ^ col_prof[b1]).bit_count())
            if col_prof[b0] != col_prof[b1]:
                mask0 = 0
                for b in act_cols:
                    d0 = (col_prof[b] ^ col_prof[b0]).bit_count()
                    d1 = (col_prof[b] ^ col_prof[b1]).bit_count()
                    if d0 <= d1:
                        mask0 |= (1 << b)
                if mask0 != 0 and mask0 != B:
                    dynB.append(("profB", mask0))
            for j in range(m):
                if (A & A_cl[j]):
                    m0 = B & B_cl[j]
                    if m0 != 0 and m0 != B:
                        dynB.append(("peelB", m0))

        return None, dynA, dynB

    def solve_rect(A, B, depth_so_far, allow_beam):
        jm = find_mono_rect(A, B)
        if jm != -1:
            return (0, 1, ("leaf", jm))

        dynA, dynB = [], []
        if not monotone_only:
            shortcut, dynA, dynB = make_nonmon_dynamic_cuts(A, B)
            if shortcut is not None:
                if shortcut[0] == "mono":
                    return (0, 1, ("leaf", shortcut[1]))
                elif shortcut[0] == "alice1":
                    _, a_cut, j0, j1 = shortcut
                    return (1, 2, ("A", a_cut, "dyn1A", ("leaf", j1), ("leaf", j0)))
                elif shortcut[0] == "bob1":
                    _, b_cut, j0, j1 = shortcut
                    return (1, 2, ("B", b_cut, "dyn1B", ("leaf", j1), ("leaf", j0)))

        scored = []
        seen_A_splits = set()
        for tag, fm in poolA + dynA:
            a1 = A & fm
            if a1 == 0 or a1 == A:
                continue
            a0 = A ^ a1
            key = (a0, a1) if a0 < a1 else (a1, a0)
            if key in seen_A_splits:
                continue
            seen_A_splits.add(key)
            j0 = find_mono_rect(a0, B)
            j1 = find_mono_rect(a1, B)
            if j0 != -1 and j1 != -1:
                return (1, 2, ("A", fm, tag, ("leaf", j0), ("leaf", j1)))
            c0, e0, _ = (1, 1, True) if j0 != -1 else rect_cover_score(a0, B)
            c1, e1, _ = (1, 1, True) if j1 != -1 else rect_cover_score(a1, B)
            bal = abs(a0.bit_count() - a1.bit_count()) / A.bit_count()
            # Penalize caterpillar splits that fail to reduce max(c0, c1)
            est_d = 1.0 + math.log2(max(1, max(c0, c1)))
            scored.append(((round(est_d, 6), max(e0, e1), round(bal, 3), c0 + c1), "A", fm, tag, a0, a1, j0, j1))

        seen_B_splits = set()
        for tag, fm in poolB + dynB:
            b1 = B & fm
            if b1 == 0 or b1 == B:
                continue
            b0 = B ^ b1
            key = (b0, b1) if b0 < b1 else (b1, b0)
            if key in seen_B_splits:
                continue
            seen_B_splits.add(key)
            j0 = find_mono_rect(A, b0)
            j1 = find_mono_rect(A, b1)
            if j0 != -1 and j1 != -1:
                return (1, 2, ("B", fm, tag, ("leaf", j0), ("leaf", j1)))
            c0, e0, _ = (1, 1, True) if j0 != -1 else rect_cover_score(A, b0)
            c1, e1, _ = (1, 1, True) if j1 != -1 else rect_cover_score(A, b1)
            bal = abs(b0.bit_count() - b1.bit_count()) / B.bit_count()
            est_d = 1.0 + math.log2(max(1, max(c0, c1)))
            scored.append(((round(est_d, 6), max(e0, e1), round(bal, 3), c0 + c1), "B", fm, tag, b0, b1, j0, j1))

        scored.sort(key=lambda t: t[0])

        # 2-bit Alice+Bob parity round lookahead for non-monotone KW!
        # A 1-bit Alice half-parity + 1-bit Bob half-parity evaluates a global XOR cut in 2 bits!
        two_bit_cand = None
        if not monotone_only and depth_so_far <= 4 and A.bit_count() >= 2 and B.bit_count() >= 2:
            cur_c, cur_e, _ = rect_cover_score(A, B)
            best_1_max_c = int(round(2 ** (scored[0][0][0] - 1.0))) if scored else cur_c
            # If no 1-bit cut dropped cover by >= 30%, check 2-bit parity rounds (parA, parB)!
            if best_1_max_c > 0.72 * cur_c and cur_c >= 4:
                par_listA = [fm for tg, fm in poolA if tg == "parA" and (A & fm) and (A & fm) != A]
                par_listB = [fm for tg, fm in poolB if tg == "parB" and (B & fm) and (B & fm) != B]
                # Deduplicate distinct splits on A and B
                uA = []
                sA = set()
                for fm in par_listA:
                    a1 = A & fm
                    a0 = A ^ a1
                    k = (a0, a1) if a0 < a1 else (a1, a0)
                    if k not in sA:
                        sA.add(k)
                        uA.append((fm, a0, a1))
                uB = []
                sB = set()
                for fm in par_listB:
                    b1 = B & fm
                    b0 = B ^ b1
                    k = (b0, b1) if b0 < b1 else (b1, b0)
                    if k not in sB:
                        sB.add(k)
                        uB.append((fm, b0, b1))
                # Fast filter via essential-clause drop on the 4 children (parA, parB)
                # Cap search to at most 31x31 pairs (fast: ~2ms)
                best_2sc = None
                for fmA, a0, a1 in uA[:31]:
                    for fmB, b0, b1 in uB[:31]:
                        c00, e00, _ = rect_cover_score(a0, b0)
                        if c00 > 0.65 * cur_c:
                            continue
                        c01, e01, _ = rect_cover_score(a0, b1)
                        if c01 > 0.65 * cur_c:
                            continue
                        c10, e10, _ = rect_cover_score(a1, b0)
                        if c10 > 0.65 * cur_c:
                            continue
                        c11, e11, _ = rect_cover_score(a1, b1)
                        if c11 > 0.65 * cur_c:
                            continue
                        mc = max(c00, c01, c10, c11)
                        me = max(e00, e01, e10, e11)
                        sc2 = (round(2.0 + math.log2(max(1, mc)), 6), me, c00 + c01 + c10 + c11)
                        if best_2sc is None or sc2 < best_2sc[0]:
                            best_2sc = (sc2, fmA, fmB, a0, a1, b0, b1)
                if best_2sc is not None:
                    sc2, fmA, fmB, a0, a1, b0, b1 = best_2sc
                    # Compare 2-bit round vs best 1-bit cut (prefer 2-bit if max_c drops sharply!)
                    if sc2[0] <= scored[0][0][0] + 0.15:
                        two_bit_cand = (fmA, fmB, a0, a1, b0, b1)

        # For non-monotone mode, also try 1-pass Kernighan-Lin refinement on the best Alice/Bob cut
        if not monotone_only and scored and depth_so_far <= 2 and two_bit_cand is None:
            top = scored[0]
            side = top[1]
            if side == "A" and A.bit_count() <= 32:
                best_sc = top[0]
                a0, a1 = top[4], top[5]
                act_rows = [r for r in range(NA) if (A >> r) & 1]
                for r in act_rows:
                    rb = 1 << r
                    na0, na1 = (a0 ^ rb, a1 | rb) if (a0 & rb) else (a0 | rb, a1 ^ rb)
                    if na0 == 0 or na1 == 0:
                        continue
                    c0, e0, _ = rect_cover_score(na0, B)
                    c1, e1, _ = rect_cover_score(na1, B)
                    bal = abs(na0.bit_count() - na1.bit_count()) / A.bit_count()
                    est_d = 1.0 + math.log2(max(1, max(c0, c1)))
                    sc = (round(est_d, 6), max(e0, e1), round(bal, 3), c0 + c1)
                    if sc < best_sc:
                        best_sc = sc
                        a0, a1 = na0, na1
                if best_sc < top[0]:
                    j0 = find_mono_rect(a0, B)
                    j1 = find_mono_rect(a1, B)
                    scored.insert(0, (best_sc, "A", a1, "klA", a0, a1, j0, j1))

        k_try = min(2 if allow_beam else 1, len(scored))
        best = None
        if two_bit_cand is not None:
            fmA, fmB, a0, a1, b0, b1 = two_bit_cand
            r00 = solve_rect(a0, b0, depth_so_far + 2, False)
            r01 = solve_rect(a0, b1, depth_so_far + 2, False)
            r10 = solve_rect(a1, b0, depth_so_far + 2, False)
            r11 = solve_rect(a1, b1, depth_so_far + 2, False)
            sub0 = (1 + max(r00[0], r01[0]), r00[1] + r01[1], ("B", fmB, "par2B", r00[2], r01[2]))
            sub1 = (1 + max(r10[0], r11[0]), r10[1] + r11[1], ("B", fmB, "par2B", r10[2], r11[2]))
            best = (1 + max(sub0[0], sub1[0]), sub0[1] + sub1[1], ("A", fmA, "par2A", sub0[2], sub1[2]))

        for idx in range(k_try):
            _, side, fm, tag, s0, s1, j0, j1 = scored[idx]
            if side == "A":
                r0 = (0, 1, ("leaf", j0)) if j0 != -1 else solve_rect(s0, B, depth_so_far + 1, allow_beam and depth_so_far < 1)
                r1 = (0, 1, ("leaf", j1)) if j1 != -1 else solve_rect(s1, B, depth_so_far + 1, allow_beam and depth_so_far < 1)
                cand = (1 + max(r0[0], r1[0]), r0[1] + r1[1], ("A", fm, tag, r0[2], r1[2]))
            else:
                r0 = (0, 1, ("leaf", j0)) if j0 != -1 else solve_rect(A, s0, depth_so_far + 1, allow_beam and depth_so_far < 1)
                r1 = (0, 1, ("leaf", j1)) if j1 != -1 else solve_rect(A, s1, depth_so_far + 1, allow_beam and depth_so_far < 1)
                cand = (1 + max(r0[0], r1[0]), r0[1] + r1[1], ("B", fm, tag, r0[2], r1[2]))
            if best is None or (cand[0], cand[1]) < (best[0], best[1]):
                best = cand
        return best

    depth, leaves, tree = solve_rect(fullA, fullB, 0, True)

    # 100% Independent Verification + Cut Geometry Analysis
    covered_cells = 0
    leaf_check = 0
    max_d_check = 0
    cut_mus = []
    cut_degs = []
    cut_tags = Counter()

    def verify_walk(node, A, B, d):
        nonlocal covered_cells, leaf_check, max_d_check
        if node[0] == "leaf":
            j = node[1]
            assert A != 0 and B != 0
            assert (A & A_cl[j]) == A and (B & B_cl[j]) == B, f"Rectangle leaf not monochromatic for clause {j}!"
            covered_cells += A.bit_count() * B.bit_count()
            leaf_check += 1
            if d > max_d_check:
                max_d_check = d
            return
        side, fm, tag, t0, t1 = node
        cut_tags[tag] += 1
        if side == "A":
            if monotone_only:
                assert is_monotone_boolean_fn(nA, fm), "Monotone protocol used non-monotone cut!"
            # Measure non-monotonicity of cut function on full side cube (or active subset)
            # For dynamic cuts defined only on active A, extend by 0 outside A; measure on active edges
            mu_flip, _ = non_monotonicity_index(nA, fm)
            deg, _ = anf_degree_and_sparsity(nA, [(fm >> u) & 1 for u in range(NA)])
            cut_mus.append(mu_flip)
            cut_degs.append(deg)
            a1 = A & fm
            a0 = A ^ a1
            assert a0 != 0 and a1 != 0
            verify_walk(t0, a0, B, d + 1)
            verify_walk(t1, a1, B, d + 1)
        else:
            if monotone_only:
                assert is_monotone_boolean_fn(nB, fm), "Monotone protocol used non-monotone cut!"
            mu_flip, _ = non_monotonicity_index(nB, fm)
            deg, _ = anf_degree_and_sparsity(nB, [(fm >> u) & 1 for u in range(NB)])
            cut_mus.append(mu_flip)
            cut_degs.append(deg)
            b1 = B & fm
            b0 = B ^ b1
            assert b0 != 0 and b1 != 0
            verify_walk(t0, A, b0, d + 1)
            verify_walk(t1, A, b1, d + 1)

    verify_walk(tree, fullA, fullB, 0)
    assert covered_cells == NA * NB, "Rectangle partition did not cover all 2^n cells!"
    assert leaf_check == leaves and max_d_check == depth

    return {
        "depth": depth,
        "leaves": leaves,
        "essential_lb": essential_root,
        "fooling_lb": best_fool,
        "mean_mu": sum(cut_mus) / len(cut_mus) if cut_mus else 0.0,
        "max_mu": max(cut_mus) if cut_mus else 0.0,
        "mean_deg": sum(cut_degs) / len(cut_degs) if cut_degs else 0.0,
        "cut_tags": dict(cut_tags),
    }


# =============================================================================
# 6. EXP 2B: Direct Monotone vs Non-Monotone KW Game: KW^+(f) vs KW(f)
# =============================================================================

def generate_monotone_function_min_max(name):
    """Return (N, U_minterms, V_maxterms) for canonical monotone functions."""
    if name == "MAJ_5":
        N = 5
        U = [m for m in range(1 << N) if m.bit_count() == 3]
        V = [m for m in range(1 << N) if m.bit_count() == 2]
        return N, U, V

    if name == "Triangle(K_4)":
        # 6 edges of K_4
        edges = list(combinations(range(4), 2))
        N = len(edges)
        e2i = {e: i for i, e in enumerate(edges)}
        tris = []
        for a, b, c in combinations(range(4), 3):
            tris.append((1 << e2i[(a, b)]) | (1 << e2i[(a, c)]) | (1 << e2i[(b, c)]))
        def has_tri(mask):
            return any((mask & t) == t for t in tris)
        U = tris
        # Maximal triangle-free graphs
        V = []
        for g in range(1 << N):
            if not has_tri(g):
                if all(has_tri(g | (1 << i)) for i in range(N) if not ((g >> i) & 1)):
                    V.append(g)
        return N, U, V

    if name == "Matching(K_3,3)":
        # 9 edges of K_{3,3}
        N = 9
        # Perfect matchings = 6 permutations of {0,1,2}
        from itertools import permutations
        U = []
        for perm in permutations(range(3)):
            mask = 0
            for u, v in enumerate(perm):
                mask |= (1 << (3 * u + v))
            U.append(mask)
        def has_pm(g):
            return any((g & m) == m for m in U)
        V = []
        for g in range(1 << N):
            if not has_pm(g):
                if all(has_pm(g | (1 << i)) for i in range(N) if not ((g >> i) & 1)):
                    V.append(g)
        return N, U, V

    if name == "3-Clique(K_5)":
        edges = list(combinations(range(5), 2))
        N = len(edges)
        e2i = {e: i for i, e in enumerate(edges)}
        tris = []
        for a, b, c in combinations(range(5), 3):
            tris.append((1 << e2i[(a, b)]) | (1 << e2i[(a, c)]) | (1 << e2i[(b, c)]))
        def has_tri(mask):
            return any((mask & t) == t for t in tris)
        U = tris
        V = []
        for g in range(1 << N):
            if not has_tri(g):
                if all(has_tri(g | (1 << i)) for i in range(N) if not ((g >> i) & 1)):
                    V.append(g)
        return N, U, V

    raise ValueError(name)


def solve_direct_kw_game(name, N, U, V, allow_negative=False):
    """Solve exact/near-exact KW^+(f) (allow_negative=False) vs KW(f) (allow_negative=True)
    on U x V.
    Colors:
      c = 0..N-1: positive polarity (x_i = 1, y_i = 0)
      c = N..2N-1: negative polarity (x_i = 0, y_i = 1) [only if allow_negative]
    """
    nU, nV = len(U), len(V)
    fullU = (1 << nU) - 1
    fullV = (1 << nV) - 1

    # Build color rectangles A_c x B_c
    colors = []  # (is_neg, var_idx, mask_U, mask_V)
    for i in range(N):
        mu = 0
        for r, x in enumerate(U):
            if (x >> i) & 1:
                mu |= (1 << r)
        mv = 0
        for c, y in enumerate(V):
            if not ((y >> i) & 1):
                mv |= (1 << c)
        colors.append((False, i, mu, mv))

    if allow_negative:
        for i in range(N):
            mu = 0
            for r, x in enumerate(U):
                if not ((x >> i) & 1):
                    mu |= (1 << r)
            mv = 0
            for c, y in enumerate(V):
                if (y >> i) & 1:
                    mv |= (1 << c)
            colors.append((True, i, mu, mv))

    nC = len(colors)
    # Build cell color bitmasks & check totality
    grid = [[0] * nV for _ in range(nU)]
    for ci, (_, _, mu, mv) in enumerate(colors):
        cbit = 1 << ci
        for r in range(nU):
            if (mu >> r) & 1:
                for c in range(nV):
                    if (mv >> c) & 1:
                        grid[r][c] |= cbit

    tot_colors_per_cell = 0
    for r in range(nU):
        for c in range(nV):
            assert grid[r][c] != 0, f"KW relation not total at ({r},{c})!"
            tot_colors_per_cell += grid[r][c].bit_count()
    mean_colors = tot_colors_per_cell / (nU * nV)

    # Max rectangle area (pos vs neg)
    max_pos_area = max((mu.bit_count() * mv.bit_count()) for neg, _, mu, mv in colors if not neg)
    max_neg_area = max((mu.bit_count() * mv.bit_count()) for neg, _, mu, mv in colors if neg) if allow_negative else 0

    # Fooling set lower bound (greedy over 10 random restarts)
    pts = [(grid[r][c].bit_count(), r, c) for r in range(nU) for c in range(nV)]
    best_fool = 0
    rng = random.Random(101)
    for trial in range(15):
        order = list(pts)
        if trial > 0:
            rng.shuffle(order)
            order.sort(key=lambda t: t[0])
        else:
            order.sort()
        clq = []
        for _, r, c in order:
            g = grid[r][c]
            if all((g & grid[r][c2] & grid[r2][c] & grid[r2][c2]) == 0 for r2, c2 in clq):
                clq.append((r, c))
        if len(clq) > best_fool:
            best_fool = len(clq)

    # Minimum monochromatic rectangle cover (exact branch-and-bound on the <= 20 colors!)
    # Each color covers a bitmask of cells (size nU * nV <= 450)
    cell_masks = []
    for _, _, mu, mv in colors:
        cm = 0
        for r in range(nU):
            if (mu >> r) & 1:
                cm |= (mv << (r * nV))
        cell_masks.append(cm)
    full_cells = (1 << (nU * nV)) - 1

    # Greedy upper bound for cover
    rem = full_cells
    cov_ub = 0
    while rem:
        best_c = max(range(nC), key=lambda i: (rem & cell_masks[i]).bit_count())
        rem &= ~cell_masks[best_c]
        cov_ub += 1

    # Exact branch-and-bound for minimum cover (fast since nC <= 20!)
    best_cov = cov_ub
    def bnb_cover(rem_mask, chosen_cnt):
        nonlocal best_cov
        if rem_mask == 0:
            if chosen_cnt < best_cov:
                best_cov = chosen_cnt
            return
        if chosen_cnt + 1 >= best_cov:
            return
        # Pick uncovered cell with FEWEST covering colors (MRV!)
        lsb = rem_mask & -rem_mask
        # Scan a few uncovered cells to find min-degree cell
        tmp = rem_mask
        best_cell = -1
        best_deg = 999
        checked = 0
        while tmp and checked < 80:
            lb = tmp & -tmp
            pos = lb.bit_length() - 1
            r, c = divmod(pos, nV)
            d = grid[r][c].bit_count()
            if d < best_deg:
                best_deg = d
                best_cell = pos
                if d == 1:
                    break
            tmp ^= lb
            checked += 1
        r, c = divmod(best_cell, nV)
        cand_mask = grid[r][c]
        cands = []
        while cand_mask:
            lb = cand_mask & -cand_mask
            ci = lb.bit_length() - 1
            cands.append(((rem_mask & cell_masks[ci]).bit_count(), ci))
            cand_mask ^= lb
        cands.sort(reverse=True)
        for _, ci in cands:
            bnb_cover(rem_mask & ~cell_masks[ci], chosen_cnt + 1)

    bnb_cover(full_cells, 0)

    # Solve KW Protocol Tree (depth & leaves)
    # Use exact DP / branch-and-bound on (A, B) with memoization!
    def find_mono_color(A, B):
        # Prefer negative? No, return any valid color (track neg vs pos later)
        for ci, (_, _, mu, mv) in enumerate(colors):
            if (A & mu) == A and (B & mv) == B:
                return ci
        return -1

    def kw_cover_score(A, B):
        jm = find_mono_color(A, B)
        if jm != -1:
            return 1
        # Fast greedy cover of A x B by colors
        rem_rows = []
        ta = A
        while ta:
            la = ta & -ta
            rem_rows.append((la.bit_length() - 1, B))
            ta ^= la
        uncov = A.bit_count() * B.bit_count()
        cnt = 0
        while uncov > 0:
            best_g = 0
            best_ci = -1
            for ci, (_, _, mu, mv) in enumerate(colors):
                if not (A & mu) or not (B & mv):
                    continue
                g = 0
                for r, rb in rem_rows:
                    if rb and ((mu >> r) & 1):
                        g += (rb & mv).bit_count()
                if g > best_g:
                    best_g = g
                    best_ci = ci
            _, _, mu, mv = colors[best_ci]
            nmv = ~mv
            rem_rows = [(r, rb & nmv if ((mu >> r) & 1) else rb) for r, rb in rem_rows]
            uncov -= best_g
            cnt += 1
        return cnt

    memo_kw = {}

    def solve_kw_tree(A, B, depth_left=None):
        jm = find_mono_color(A, B)
        if jm != -1:
            return (0, 1, ("leaf", jm))
        key = (A, B)
        if key in memo_kw:
            return memo_kw[key]

        # Exact depth-1 shortcut
        valid_B = [ci for ci, (_, _, mu, mv) in enumerate(colors) if (B & mv) == B and (A & mu)]
        for i in range(len(valid_B)):
            c1 = valid_B[i]
            a1 = A & colors[c1][2]
            for j in range(i + 1, len(valid_B)):
                c2 = valid_B[j]
                if (a1 | (A & colors[c2][2])) == A:
                    res = (1, 2, ("A", a1, ("leaf", c2), ("leaf", c1)))
                    memo_kw[key] = res
                    return res

        valid_A = [ci for ci, (_, _, mu, mv) in enumerate(colors) if (A & mu) == A and (B & mv)]
        for i in range(len(valid_A)):
            c1 = valid_A[i]
            b1 = B & colors[c1][3]
            for j in range(i + 1, len(valid_A)):
                c2 = valid_A[j]
                if (b1 | (B & colors[c2][3])) == B:
                    res = (1, 2, ("B", b1, ("leaf", c2), ("leaf", c1)))
                    memo_kw[key] = res
                    return res

        # Candidate splits:
        # If |A| <= 10, try ALL non-trivial partitions of A (at most 511)!
        # Otherwise, try all color-projection splits + pairwise unions + profile splits
        cands = []
        seenA = set()
        if A.bit_count() <= 10:
            rows = [r for r in range(nU) if (A >> r) & 1]
            nr = len(rows)
            # Fix first row in side 0 to break symmetry
            for sub in range(1, (1 << (nr - 1))):
                a1 = 0
                for idx in range(nr - 1):
                    if (sub >> idx) & 1:
                        a1 |= (1 << rows[idx + 1])
                a0 = A ^ a1
                if a0 == 0 or a1 == 0:
                    continue
                k2 = (a0, a1) if a0 < a1 else (a1, a0)
                if k2 in seenA:
                    continue
                seenA.add(k2)
                c0 = kw_cover_score(a0, B)
                c1 = kw_cover_score(a1, B)
                cands.append(((max(c0, c1), c0 + c1, abs(a0.bit_count() - a1.bit_count())), "A", a0, a1))
        else:
            for ci, (_, _, mu, mv) in enumerate(colors):
                a1 = A & mu
                if a1 == 0 or a1 == A:
                    continue
                a0 = A ^ a1
                k2 = (a0, a1) if a0 < a1 else (a1, a0)
                if k2 not in seenA:
                    seenA.add(k2)
                    c0 = kw_cover_score(a0, B)
                    c1 = kw_cover_score(a1, B)
                    cands.append(((max(c0, c1), c0 + c1, abs(a0.bit_count() - a1.bit_count())), "A", a0, a1))

        seenB = set()
        if B.bit_count() <= 8:
            cols = [c for c in range(nV) if (B >> c) & 1]
            nc = len(cols)
            for sub in range(1, (1 << (nc - 1))):
                b1 = 0
                for idx in range(nc - 1):
                    if (sub >> idx) & 1:
                        b1 |= (1 << cols[idx + 1])
                b0 = B ^ b1
                if b0 == 0 or b1 == 0:
                    continue
                k2 = (b0, b1) if b0 < b1 else (b1, b0)
                if k2 in seenB:
                    continue
                seenB.add(k2)
                c0 = kw_cover_score(A, b0)
                c1 = kw_cover_score(A, b1)
                cands.append(((max(c0, c1), c0 + c1, abs(b0.bit_count() - b1.bit_count())), "B", b0, b1))
        else:
            # All color projections + pairwise unions of color projections on B
            b_masks = []
            for ci, (_, _, mu, mv) in enumerate(colors):
                if A & mu:
                    b1 = B & mv
                    if b1 != 0 and b1 != B:
                        b_masks.append(b1)
            for i in range(len(b_masks)):
                b_masks.append(b_masks[i])
            for i in range(len(colors)):
                for j in range(i + 1, len(colors)):
                    b1 = B & (colors[i][3] | colors[j][3])
                    if b1 != 0 and b1 != B:
                        b_masks.append(b1)
            for b1 in b_masks:
                b0 = B ^ b1
                k2 = (b0, b1) if b0 < b1 else (b1, b0)
                if k2 in seenB:
                    continue
                seenB.add(k2)
                c0 = kw_cover_score(A, b0)
                c1 = kw_cover_score(A, b1)
                cands.append(((max(c0, c1), c0 + c1, abs(b0.bit_count() - b1.bit_count())), "B", b0, b1))

        cands.sort(key=lambda t: t[0])
        best = None
        for idx in range(min(4, len(cands))):
            _, side, s0, s1 = cands[idx]
            if side == "A":
                r0 = solve_kw_tree(s0, B)
                r1 = solve_kw_tree(s1, B)
                cand = (1 + max(r0[0], r1[0]), r0[1] + r1[1], ("A", s1, r0[2], r1[2]))
            else:
                r0 = solve_kw_tree(A, s0)
                r1 = solve_kw_tree(A, s1)
                cand = (1 + max(r0[0], r1[0]), r0[1] + r1[1], ("B", s1, r0[2], r1[2]))
            if best is None or (cand[0], cand[1]) < (best[0], best[1]):
                best = cand
        memo_kw[key] = best
        return best

    depth, leaves, tree = solve_kw_tree(fullU, fullV)

    # Verify KW protocol & count negative-polarity leaves
    neg_leaves = 0
    pos_leaves = 0
    cov_cells = 0

    def verify_kw(node, A, B):
        nonlocal neg_leaves, pos_leaves, cov_cells
        if node[0] == "leaf":
            ci = node[1]
            is_neg, _, mu, mv = colors[ci]
            assert (A & mu) == A and (B & mv) == B
            if is_neg:
                neg_leaves += 1
            else:
                pos_leaves += 1
            cov_cells += A.bit_count() * B.bit_count()
            return
        side, m1, t0, t1 = node
        if side == "A":
            a1 = A & m1
            a0 = A ^ a1
            verify_kw(t0, a0, B)
            verify_kw(t1, a1, B)
        else:
            b1 = B & m1
            b0 = B ^ b1
            verify_kw(t0, A, b0)
            verify_kw(t1, A, b1)

    verify_kw(tree, fullU, fullV)
    assert cov_cells == nU * nV
    assert pos_leaves + neg_leaves == leaves

    return {
        "name": name,
        "N": N,
        "nU": nU,
        "nV": nV,
        "mode": "KW (non-mon)" if allow_negative else "KW+ (monotone)",
        "mean_colors": mean_colors,
        "max_pos_area_pct": 100.0 * max_pos_area / (nU * nV),
        "max_neg_area_pct": 100.0 * max_neg_area / (nU * nV),
        "fooling_lb": best_fool,
        "min_cover": best_cov,
        "depth": depth,
        "leaves": leaves,
        "pos_leaves": pos_leaves,
        "neg_leaves": neg_leaves,
        "neg_leaf_pct": 100.0 * neg_leaves / leaves,
    }


# =============================================================================
# 7. Main Experimental Suite
# =============================================================================

def analyze_witness_compression(n, V_masks, w, label, rng):
    """Compute all metacomplexity surrogates for a verified witness w: {0,1}^n -> [m]."""
    verify_witness(n, V_masks, w)
    N = 1 << n
    H = shannon_entropy(w)
    m_used = len(set(w))
    mtbdd_sz, _ = optimize_mtbdd(n, w, n_restarts=12, rng=rng)
    lz_raw = lz76_complexity(w)
    zlib_raw = zlib_compressed_bits(w)

    # Shuffle control (exact same multiset & Shannon entropy H, destroyed Boolean structure!)
    shuf_lzs = []
    shuf_zlibs = []
    for _ in range(3):
        ws = list(w)
        rng.shuffle(ws)
        shuf_lzs.append(lz76_complexity(ws))
        shuf_zlibs.append(zlib_compressed_bits(ws))
    lz_shuf = sum(shuf_lzs) / len(shuf_lzs)
    zlib_shuf = sum(shuf_zlibs) / len(shuf_zlibs)

    return {
        "label": label,
        "H": H,
        "m_used": m_used,
        "mtbdd": mtbdd_sz,
        "lz": lz_raw,
        "lz_norm": lz_raw * math.log2(N) / N,
        "lz_struct_ratio": lz_raw / lz_shuf if lz_shuf > 0 else 1.0,
        "zlib_bits": zlib_raw,
        "zlib_bpe": zlib_raw / N,
        "zlib_struct_ratio": zlib_raw / zlib_shuf if zlib_shuf > 0 else 1.0,
    }


def analyze_sat_indicator(n, clauses, rng):
    """Metacomplexity of solution-set indicator S_Phi(x) = 1[Phi(x)=1] and
    violation-count landscape v_Phi(x) for SAT formulas (or 1-clause-removed UNSAT).
    """
    F_masks, V_masks, sat_mask, _, _ = build_formula_tables(n, clauses)
    N = 1 << n
    sol_cnt = sat_mask.bit_count()
    s_tbl = [(sat_mask >> x) & 1 for x in range(N)]
    v_cnt_tbl = [V_masks[x].bit_count() for x in range(N)]
    robdd_s, _ = optimize_mtbdd(n, s_tbl, n_restarts=12, rng=rng)
    deg_s, anf_nz = anf_degree_and_sparsity(n, s_tbl)
    lz_s = lz76_complexity(s_tbl)
    ws = list(s_tbl)
    rng.shuffle(ws)
    lz_s_shuf = lz76_complexity(ws)
    zlib_s = zlib_compressed_bits(s_tbl)
    robdd_v, _ = optimize_mtbdd(n, v_cnt_tbl, n_restarts=10, rng=rng)
    return {
        "sol_cnt": sol_cnt,
        "robdd_S": robdd_s,
        "anf_deg_S": deg_s,
        "anf_nz_S": anf_nz,
        "lz_S": lz_s,
        "lz_S_ratio": lz_s / lz_s_shuf if lz_s_shuf > 0 else 1.0,
        "zlib_S_bits": zlib_s,
        "robdd_Vcnt": robdd_v,
    }


def main():
    t0 = time.time()
    rng = random.Random(2026)

    print("=" * 100)
    print("TRACK 10: METACOMPLEXITY (K^t / MCSP) & KARCHMER-WIGDERSON GAMES")
    print("=" * 100)

    # -------------------------------------------------------------------------
    # Build Benchmark Suite
    # -------------------------------------------------------------------------
    unsat_benchmarks = []

    # 1. Tseitin family (n=6, 8, 9, 9, 12)
    for name, gen in [
        ("Tseitin(K_4)", generate_tseitin_k4),
        ("Tseitin(W_4)", generate_tseitin_w4),
        ("Tseitin(Prism_3)", generate_tseitin_prism3),
        ("Tseitin(K_3,3)", generate_tseitin_k33),
        ("Tseitin(Q_3)", generate_tseitin_q3),
    ]:
        n, cl = gen()
        unsat_benchmarks.append((name, "Tseitin", n, cl))

    # 2. PHP family (n=6, 8, 12)
    for name, p, h in [
        ("PHP_2^3 (tight)", 3, 2),
        ("PHP_2^4 (loose)", 4, 2),
        ("PHP_3^4 (tight)", 4, 3),
    ]:
        n, cl = generate_php(p, h)
        unsat_benchmarks.append((name, "PHP", n, cl))

    # 3. PC3-MUS (n=10, m=19) from Track 1
    n_pc3, cl_pc3 = generate_pc3_mus_n10()
    unsat_benchmarks.append(("PC3-MUS (n=10)", "PC3-MUS", n_pc3, cl_pc3))

    # 4. Random 3-SAT UNSAT at critical ratio alpha ~ 4.26 (n=6, 8, 9, 10, 12)
    #    Plus pruned Random 3-SAT MUS at n=10 for direct apples-to-apples with PC3-MUS!
    rng_sat = random.Random(314159)
    rand_unsat_groups = {}
    rand_sat_groups = {}
    for n, count_u, count_s in [(6, 5, 3), (8, 5, 3), (9, 5, 0), (10, 5, 3), (12, 3, 3)]:
        m_crit = round(4.26 * n)
        u_list = []
        s_list = []
        while len(u_list) < count_u or len(s_list) < count_s:
            cl = generate_random_3sat(n, m_crit, rng_sat)
            _, _, sm, _, _ = build_formula_tables(n, cl)
            if sm == 0 and len(u_list) < count_u:
                u_list.append(cl)
            elif sm != 0 and len(s_list) < count_s:
                s_list.append(cl)
        rand_unsat_groups[n] = u_list
        if count_s > 0:
            rand_sat_groups[n] = s_list

    # Pruned MUS of the 5 Random 3-SAT UNSAT instances at n=10
    rand10_mus_list = [prune_to_mus(10, cl) for cl in rand_unsat_groups[10]]

    # =========================================================================
    # EXPERIMENT 1: METACOMPLEXITY / COMPRESSION OF Search(Phi) & INDICATORS
    # =========================================================================
    print("\n[EXP 1A] METACOMPLEXITY / COMPRESSION OF REFUTATION WITNESS Search(Phi) (UNSAT)")
    print("-" * 100)
    hdr1 = (
        f"{'Instance':<19} {'n':>2} {'m':>3} | "
        f"{'d_DT':>4} {'L_DT':>5} {'L_ODT':>5} | "
        f"{'BDD(1st)':>8} {'BDD(ord)':>8} {'BDD(DT)':>7} | "
        f"{'H(ord)':>6} {'LZ(ord)':>7} {'LZ/shf':>6} {'zB/shf':>6}"
    )
    print(hdr1)
    print("-" * len(hdr1))

    exp1_results = []
    # Store auxiliary data for EXP 2A
    formula_cache = {}

    def run_exp1_single(name, family, n, clauses):
        F_masks, V_masks, sat_mask, unique_masks, var_pos = build_formula_tables(n, clauses)
        assert sat_mask == 0, f"{name} is not UNSAT!"
        N = 1 << n

        # 1. Naive first-violated witness
        w_first = [(V_masks[x] & -V_masks[x]).bit_length() - 1 for x in range(N)]
        st_first = analyze_witness_compression(n, V_masks, w_first, "first", rng)

        # 2. Optimal Ordered DT witness
        d_odt, l_odt, w_ord, best_ord = optimize_ordered_dt(n, V_masks, n_restarts=20, rng=rng)
        st_ord = analyze_witness_compression(n, V_masks, w_ord, "ord", rng)

        # 3. Optimal Unrestricted Decision Tree (Tree-like Res) witness
        d_dt, l_dt, w_dt, exact_d = solve_subcube_dt(n, clauses, F_masks, var_pos)
        st_dt = analyze_witness_compression(n, V_masks, w_dt, "dt", rng)

        # 4. 1-clause-removed indicator S_{Phi \ C*} (measures clause-boundary complexity)
        # Pick up to 3 clauses that make formula SAT when removed (for MUS, all clauses do)
        rem_stats = []
        for idx in range(min(len(clauses), 15)):
            cand = clauses[:idx] + clauses[idx + 1:]
            _, _, sm_c, _, _ = build_formula_tables(n, cand)
            if sm_c != 0:
                rem_stats.append(analyze_sat_indicator(n, cand, rng))
                if len(rem_stats) >= 3:
                    break

        rec = {
            "name": name,
            "family": family,
            "n": n,
            "m": len(clauses),
            "d_DT": d_dt,
            "exact_d_DT": exact_d,
            "L_DT": l_dt,
            "d_ODT": d_odt,
            "L_ODT": l_odt,
            "first": st_first,
            "ord": st_ord,
            "dt": st_dt,
            "rem_indicator": rem_stats,
        }
        formula_cache[name] = (n, clauses, F_masks, V_masks, unique_masks, var_pos, rec)
        return rec

    for name, fam, n, cl in unsat_benchmarks:
        r = run_exp1_single(name, fam, n, cl)
        exp1_results.append(r)
        ex_mark = "" if r["exact_d_DT"] else "*"
        print(
            f"{r['name']:<19} {r['n']:>2} {r['m']:>3} | "
            f"{str(r['d_DT'])+ex_mark:>4} {r['L_DT']:>5} {r['L_ODT']:>5} | "
            f"{r['first']['mtbdd']:>8} {r['ord']['mtbdd']:>8} {r['dt']['mtbdd']:>7} | "
            f"{r['ord']['H']:>6.2f} {r['ord']['lz']:>7} {r['ord']['lz_struct_ratio']:>6.3f} {r['ord']['zlib_struct_ratio']:>6.3f}"
        )

    # Random 3-SAT UNSAT groups (averages + first instance cached for EXP 2A)
    rand_exp1_summary = []
    for n in [6, 8, 9, 10, 12]:
        recs = []
        for i, cl in enumerate(rand_unsat_groups[n]):
            recs.append(run_exp1_single(f"Rand3SAT-U(n={n})#{i}", "Rand3SAT-U", n, cl))
        avg = {
            "name": f"Rand3SAT-U(n={n},x{len(recs)})",
            "n": n,
            "m": sum(r["m"] for r in recs) / len(recs),
            "d_DT": sum(r["d_DT"] for r in recs) / len(recs),
            "L_DT": sum(r["L_DT"] for r in recs) / len(recs),
            "L_ODT": sum(r["L_ODT"] for r in recs) / len(recs),
            "bdd_first": sum(r["first"]["mtbdd"] for r in recs) / len(recs),
            "bdd_ord": sum(r["ord"]["mtbdd"] for r in recs) / len(recs),
            "bdd_dt": sum(r["dt"]["mtbdd"] for r in recs) / len(recs),
            "H_ord": sum(r["ord"]["H"] for r in recs) / len(recs),
            "lz_ord": sum(r["ord"]["lz"] for r in recs) / len(recs),
            "lz_rat": sum(r["ord"]["lz_struct_ratio"] for r in recs) / len(recs),
            "zb_rat": sum(r["ord"]["zlib_struct_ratio"] for r in recs) / len(recs),
        }
        rand_exp1_summary.append(avg)
        print(
            f"{avg['name']:<19} {avg['n']:>2} {avg['m']:>3.0f} | "
            f"{avg['d_DT']:>4.1f} {avg['L_DT']:>5.1f} {avg['L_ODT']:>5.1f} | "
            f"{avg['bdd_first']:>8.1f} {avg['bdd_ord']:>8.1f} {avg['bdd_dt']:>7.1f} | "
            f"{avg['H_ord']:>6.2f} {avg['lz_ord']:>7.1f} {avg['lz_rat']:>6.3f} {avg['zb_rat']:>6.3f}"
        )

    # Pruned Random 3-SAT MUS at n=10
    mus_recs = [run_exp1_single(f"Rand3SAT-MUS(10)#{i}", "Rand3SAT-MUS", 10, cl)
                for i, cl in enumerate(rand10_mus_list)]
    avg_mus = {
        "name": f"Rand-MUS(10,x{len(mus_recs)})",
        "n": 10,
        "m": sum(r["m"] for r in mus_recs) / len(mus_recs),
        "d_DT": sum(r["d_DT"] for r in mus_recs) / len(mus_recs),
        "L_DT": sum(r["L_DT"] for r in mus_recs) / len(mus_recs),
        "L_ODT": sum(r["L_ODT"] for r in mus_recs) / len(mus_recs),
        "bdd_first": sum(r["first"]["mtbdd"] for r in mus_recs) / len(mus_recs),
        "bdd_ord": sum(r["ord"]["mtbdd"] for r in mus_recs) / len(mus_recs),
        "bdd_dt": sum(r["dt"]["mtbdd"] for r in mus_recs) / len(mus_recs),
        "H_ord": sum(r["ord"]["H"] for r in mus_recs) / len(mus_recs),
        "lz_ord": sum(r["ord"]["lz"] for r in mus_recs) / len(mus_recs),
        "lz_rat": sum(r["ord"]["lz_struct_ratio"] for r in mus_recs) / len(mus_recs),
        "zb_rat": sum(r["ord"]["zlib_struct_ratio"] for r in mus_recs) / len(mus_recs),
    }
    print(
        f"{avg_mus['name']:<19} {avg_mus['n']:>2} {avg_mus['m']:>3.1f} | "
        f"{avg_mus['d_DT']:>4.1f} {avg_mus['L_DT']:>5.1f} {avg_mus['L_ODT']:>5.1f} | "
        f"{avg_mus['bdd_first']:>8.1f} {avg_mus['bdd_ord']:>8.1f} {avg_mus['bdd_dt']:>7.1f} | "
        f"{avg_mus['H_ord']:>6.2f} {avg_mus['lz_ord']:>7.1f} {avg_mus['lz_rat']:>6.3f} {avg_mus['zb_rat']:>6.3f}"
    )

    # -------------------------------------------------------------------------
    # EXP 1B: SAT Solution-Set Indicator vs 1-Clause-Removed UNSAT Indicator
    # -------------------------------------------------------------------------
    print("\n[EXP 1B] CLAUSE-INDICATOR & SOLUTION-SET METACOMPLEXITY (SAT vs UNSAT\\{C*})")
    print("-" * 100)
    hdr1b = (
        f"{'Instance / Family':<24} {'n':>2} | {'#SAT':>6} | "
        f"{'ROBDD(S)':>8} {'deg_F2(S)':>9} {'ANF_nz(S)':>9} | "
        f"{'LZ(S)':>6} {'LZ/shf':>6} {'BDD(Vcnt)':>9}"
    )
    print(hdr1b)
    print("-" * len(hdr1b))

    exp1b_results = []
    # Structured UNSAT minus 1 clause (reveals the exact witness manifold!)
    for r in exp1_results:
        rs = r["rem_indicator"]
        if rs:
            avg_r = {
                "name": r["name"] + " \\ C*",
                "n": r["n"],
                "sol_cnt": sum(x["sol_cnt"] for x in rs) / len(rs),
                "robdd_S": sum(x["robdd_S"] for x in rs) / len(rs),
                "anf_deg_S": sum(x["anf_deg_S"] for x in rs) / len(rs),
                "anf_nz_S": sum(x["anf_nz_S"] for x in rs) / len(rs),
                "lz_S": sum(x["lz_S"] for x in rs) / len(rs),
                "lz_S_ratio": sum(x["lz_S_ratio"] for x in rs) / len(rs),
                "robdd_Vcnt": sum(x["robdd_Vcnt"] for x in rs) / len(rs),
            }
            exp1b_results.append(avg_r)
            print(
                f"{avg_r['name']:<24} {avg_r['n']:>2} | {avg_r['sol_cnt']:>6.1f} | "
                f"{avg_r['robdd_S']:>8.1f} {avg_r['anf_deg_S']:>9.1f} {avg_r['anf_nz_S']:>9.1f} | "
                f"{avg_r['lz_S']:>6.1f} {avg_r['lz_S_ratio']:>6.3f} {avg_r['robdd_Vcnt']:>9.1f}"
            )

    for n in [8, 10, 12]:
        rs = [analyze_sat_indicator(n, cl, rng) for cl in rand_sat_groups[n]]
        avg_r = {
            "name": f"Rand3SAT-SAT(n={n},x{len(rs)})",
            "n": n,
            "sol_cnt": sum(x["sol_cnt"] for x in rs) / len(rs),
            "robdd_S": sum(x["robdd_S"] for x in rs) / len(rs),
            "anf_deg_S": sum(x["anf_deg_S"] for x in rs) / len(rs),
            "anf_nz_S": sum(x["anf_nz_S"] for x in rs) / len(rs),
            "lz_S": sum(x["lz_S"] for x in rs) / len(rs),
            "lz_S_ratio": sum(x["lz_S_ratio"] for x in rs) / len(rs),
            "robdd_Vcnt": sum(x["robdd_Vcnt"] for x in rs) / len(rs),
        }
        exp1b_results.append(avg_r)
        print(
            f"{avg_r['name']:<24} {avg_r['n']:>2} | {avg_r['sol_cnt']:>6.1f} | "
            f"{avg_r['robdd_S']:>8.1f} {avg_r['anf_deg_S']:>9.1f} {avg_r['anf_nz_S']:>9.1f} | "
            f"{avg_r['lz_S']:>6.1f} {avg_r['lz_S_ratio']:>6.3f} {avg_r['robdd_Vcnt']:>9.1f}"
        )

    # =========================================================================
    # EXPERIMENT 2A: PROPOSITIONAL SEARCH GAME UNDER 5 RECTANGLE CLASSES
    # =========================================================================
    print("\n[EXP 2A] SEARCH(Phi) PARTITION GAMES: SUBCUBE vs MON-KW vs HALFSPACE vs AFFINE-F2 vs NONMON-KW")
    print("-" * 116)
    hdr2a = (
        f"{'Instance':<19} {'n':>2} {'LB':>3} | "
        f"{'Subcube':>9} | {'Mon-KW':>9} | {'Mon-HS':>9} | {'Sgn-HS':>9} | {'Affine-F2':>9} | "
        f"{'NonMon-KW':>9} {'mu':>5} {'deg':>4} | {'LZ(best)':>8}"
    )
    print(hdr2a)
    print("-" * len(hdr2a))

    exp2a_targets = [name for name, _, _, _ in unsat_benchmarks] + [
        "Rand3SAT-U(n=6)#0",
        "Rand3SAT-U(n=8)#0",
        "Rand3SAT-U(n=9)#0",
        "Rand3SAT-U(n=10)#0",
        "Rand3SAT-MUS(10)#0",
        "Rand3SAT-U(n=12)#0",
    ]

    # Cache parity cuts by n to avoid recomputing
    parity_cuts_cache = {}
    exp2a_results = []

    for name in exp2a_targets:
        n, clauses, F_masks, V_masks, unique_masks, var_pos, rec1 = formula_cache[name]
        if n not in parity_cuts_cache:
            parity_cuts_cache[n] = build_all_parity_cuts(n, var_pos)
        par_cuts = parity_cuts_cache[n]

        # 1. Subcube (already exact from EXP 1)
        d_sub, l_sub = rec1["d_DT"], rec1["L_DT"]

        # 2. Monotone Halfspaces & Signed Halfspaces
        bw = 2 if n <= 10 else 1
        mon_hs_cuts = build_halfspace_cuts(n, clauses, var_pos, signed=False)
        d_mhs, l_mhs, w_mhs, _ = build_blind_partition_tree(n, F_masks, unique_masks, mon_hs_cuts, beam_width=bw)

        sgn_hs_cuts = build_halfspace_cuts(n, clauses, var_pos, signed=True)
        d_shs, l_shs, w_shs, _ = build_blind_partition_tree(n, F_masks, unique_masks, sgn_hs_cuts, beam_width=bw)

        # 3. Affine F_2 subspaces
        d_f2, l_f2, w_f2, _ = build_blind_partition_tree(n, F_masks, unique_masks, par_cuts, beam_width=bw)

        # 4. Combinatorial Rectangles on balanced min-cut bipartition (X, Y)
        X_vars, Y_vars, cut_cls = choose_balanced_bipartition(n, clauses)
        res_mkw = solve_kw_rectangle_game(n, clauses, X_vars, Y_vars, monotone_only=True)
        res_nkw = solve_kw_rectangle_game(n, clauses, X_vars, Y_vars, monotone_only=False)

        # Measure witness compression paradox: Subcube (w_dt) vs Affine-F2 (w_f2) vs Mon-HS (w_mhs)
        st_f2 = analyze_witness_compression(n, V_masks, w_f2, "f2", rng)
        st_mhs = analyze_witness_compression(n, V_masks, w_mhs, "mhs", rng)
        best_struct_w = w_f2 if (d_f2, l_f2) <= (d_mhs, l_mhs) else w_mhs
        st_best = st_f2 if (d_f2, l_f2) <= (d_mhs, l_mhs) else st_mhs

        lb = max(res_nkw["essential_lb"], res_nkw["fooling_lb"])
        row = {
            "name": name,
            "n": n,
            "m": len(clauses),
            "cut_clauses": cut_cls,
            "essential_lb": res_nkw["essential_lb"],
            "fooling_lb": res_nkw["fooling_lb"],
            "subcube": (d_sub, l_sub),
            "mon_kw": (res_mkw["depth"], res_mkw["leaves"]),
            "mon_hs": (d_mhs, l_mhs),
            "sgn_hs": (d_shs, l_shs),
            "affine_f2": (d_f2, l_f2),
            "nonmon_kw": (res_nkw["depth"], res_nkw["leaves"]),
            "nonmon_mu": res_nkw["mean_mu"],
            "nonmon_max_mu": res_nkw["max_mu"],
            "nonmon_deg": res_nkw["mean_deg"],
            "nonmon_tags": res_nkw["cut_tags"],
            "dt_lz": rec1["dt"]["lz"],
            "dt_bdd": rec1["dt"]["mtbdd"],
            "f2_lz": st_f2["lz"],
            "f2_lz_ratio": st_f2["lz_struct_ratio"],
            "f2_bdd": st_f2["mtbdd"],
            "mhs_lz": st_mhs["lz"],
            "mhs_bdd": st_mhs["mtbdd"],
            "best_struct_lz": st_best["lz"],
            "best_struct_lz_ratio": st_best["lz_struct_ratio"],
            "best_struct_bdd": st_best["mtbdd"],
        }
        exp2a_results.append(row)
        fmt = lambda dl: f"d{dl[0]}/{dl[1]}L"
        print(
            f"{name:<19} {n:>2} {lb:>3} | "
            f"{fmt(row['subcube']):>9} | {fmt(row['mon_kw']):>9} | {fmt(row['mon_hs']):>9} | "
            f"{fmt(row['sgn_hs']):>9} | {fmt(row['affine_f2']):>9} | "
            f"{fmt(row['nonmon_kw']):>9} {row['nonmon_mu']:>5.2f} {row['nonmon_deg']:>4.1f} | "
            f"{st_best['lz']:>4}({st_best['lz_struct_ratio']:.2f})"
        )

    # Also average EXP 2A over all 5 Random 3-SAT UNSAT instances at n=10 (and 3 at n=12)
    # to confirm single-instance findings are representative!
    print("\n[EXP 2A-AVG] RANDOM 3-SAT UNSAT AVERAGED OVER MULTIPLE INSTANCES (n=8, 10, 12)")
    print("-" * 100)
    exp2a_rand_avg = []
    for n, prefix, cnt in [(8, "Rand3SAT-U(n=8)#", 5), (10, "Rand3SAT-U(n=10)#", 5),
                           (10, "Rand3SAT-MUS(10)#", 5), (12, "Rand3SAT-U(n=12)#", 3)]:
        rows_g = []
        par_cuts = parity_cuts_cache[n]
        for i in range(cnt):
            nm = f"{prefix}{i}"
            _, clauses, F_masks, V_masks, unique_masks, var_pos, rec1 = formula_cache[nm]
            d_sub, l_sub = rec1["d_DT"], rec1["L_DT"]
            mhs_cuts = build_halfspace_cuts(n, clauses, var_pos, signed=False)
            d_mhs, l_mhs, _, _ = build_blind_partition_tree(n, F_masks, unique_masks, mhs_cuts, beam_width=1)
            d_f2, l_f2, _, _ = build_blind_partition_tree(n, F_masks, unique_masks, par_cuts, beam_width=1)
            X_vars, Y_vars, _ = choose_balanced_bipartition(n, clauses)
            rm = solve_kw_rectangle_game(n, clauses, X_vars, Y_vars, monotone_only=True)
            rn = solve_kw_rectangle_game(n, clauses, X_vars, Y_vars, monotone_only=False)
            rows_g.append((d_sub, l_sub, rm["depth"], rm["leaves"], d_mhs, l_mhs, d_f2, l_f2,
                           rn["depth"], rn["leaves"], rn["mean_mu"], rn["mean_deg"]))
        av = [sum(x[k] for x in rows_g) / len(rows_g) for k in range(12)]
        exp2a_rand_avg.append((f"{prefix}avg({cnt})", n, av))
        print(
            f"{prefix}avg({cnt}): n={n:>2} | "
            f"Sub d{av[0]:.1f}/{av[1]:.1f}L | MonKW d{av[2]:.1f}/{av[3]:.1f}L | "
            f"MonHS d{av[4]:.1f}/{av[5]:.1f}L | AffF2 d{av[6]:.1f}/{av[7]:.1f}L | "
            f"NonMonKW d{av[8]:.1f}/{av[9]:.1f}L (mu={av[10]:.2f}, deg={av[11]:.1f})"
        )

    # =========================================================================
    # EXPERIMENT 2B: DIRECT MONOTONE vs NON-MONOTONE KW GAME (RAZBOROV TRANSITION)
    # =========================================================================
    print("\n[EXP 2B] DIRECT KW GAME: MONOTONE KW^+(f) vs NON-MONOTONE KW(f) (RAZBOROV TRANSITION)")
    print("-" * 108)
    hdr2b = (
        f"{'Function':<17} {'N':>2} {'|U|x|V|':>8} | {'Mode':<15} | "
        f"{'Col/cell':>8} {'MaxR+':>6} {'MaxR-':>6} | "
        f"{'Fool':>4} {'Cov':>4} {'Depth':>5} {'Leaves':>6} {'NegLeaf%':>8}"
    )
    print(hdr2b)
    print("-" * len(hdr2b))

    exp2b_results = []
    for fname in ["MAJ_5", "Triangle(K_4)", "Matching(K_3,3)", "3-Clique(K_5)"]:
        N, U, V = generate_monotone_function_min_max(fname)
        for allow_neg in (False, True):
            r = solve_direct_kw_game(fname, N, U, V, allow_negative=allow_neg)
            exp2b_results.append(r)
            uv = f"{r['nU']}x{r['nV']}"
            print(
                f"{r['name']:<17} {r['N']:>2} {uv:>8} | {r['mode']:<15} | "
                f"{r['mean_colors']:>8.2f} {r['max_pos_area_pct']:>5.1f}% {r['max_neg_area_pct']:>5.1f}% | "
                f"{r['fooling_lb']:>4} {r['min_cover']:>4} {r['depth']:>5} {r['leaves']:>6} {r['neg_leaf_pct']:>7.1f}%"
            )

    # =========================================================================
    # EXPERIMENT 2B-SLICE: EQUAL-WEIGHT SLICES (ZERO HAMMING-WEIGHT BIAS)
    # =========================================================================
    exp2b_slices = run_exp2b_equal_weight_slices()

    # Print Witness Compression Paradox summary
    print("\n[EXP 1C] WITNESS COMPRESSION PARADOX: SUBCUBE (DT) vs AFFINE-F2 vs MON-HS")
    print("-" * 92)
    print(f"{'Instance':<19} {'n':>2} | {'DT_L':>4} {'DT_BDD':>6} {'DT_LZ':>5} | "
          f"{'F2_L':>4} {'F2_BDD':>6} {'F2_LZ':>5} | {'HS_L':>4} {'HS_BDD':>6} {'HS_LZ':>5}")
    print("-" * 92)
    for r in exp2a_results:
        print(
            f"{r['name']:<19} {r['n']:>2} | {r['subcube'][1]:>4} {r['dt_bdd']:>6} {r['dt_lz']:>5} | "
            f"{r['affine_f2'][1]:>4} {r['f2_bdd']:>6} {r['f2_lz']:>5} | "
            f"{r['mon_hs'][1]:>4} {r['mhs_bdd']:>6} {r['mhs_lz']:>5}"
        )

    # Save structured JSON dump for reproducibility & exact report writing
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "exp1_structured": exp1_results,
            "exp1_random_unsat": rand_exp1_summary,
            "exp1_random_mus10": avg_mus,
            "exp1b_indicators": exp1b_results,
            "exp2a_single": exp2a_results,
            "exp2a_rand_avg": exp2a_rand_avg,
            "exp2b_kw_direct": exp2b_results,
            "exp2b_slices": exp2b_slices,
            "elapsed_sec": time.time() - t0,
        }, f, indent=2)

    print(f"\nAll proofs, witnesses, BDDs, and KW partitions 100% verified.")
    print(f"Saved JSON summary to {out_path} | Total runtime: {time.time() - t0:.2f}s")


def run_exp2b_equal_weight_slices():
    """Equal-weight slice control U_w x V_w (eliminating Hamming-weight asymmetry)."""
    print("\n[EXP 2B-SLICE] EQUAL-WEIGHT SLICE CONTROL U_w x V_w (ZERO WEIGHT ASYMMETRY)")
    print("-" * 92)
    print(f"{'Slice':<18} {'|U|x|V|':>8} | {'Mode':<15} | {'Col/cell':>8} {'MaxR+':>6} {'MaxR-':>6} | {'Fool':>4}")
    print("-" * 92)
    out = []

    def measure_slice(label, N, U, V):
        nU, nV = len(U), len(V)
        for allow_neg in (False, True):
            colors = []
            for i in range(N):
                mu = sum(1 << r for r, x in enumerate(U) if (x >> i) & 1)
                mv = sum(1 << c for c, y in enumerate(V) if not ((y >> i) & 1))
                colors.append((False, i, mu, mv))
            if allow_neg:
                for i in range(N):
                    mu = sum(1 << r for r, x in enumerate(U) if not ((x >> i) & 1))
                    mv = sum(1 << c for c, y in enumerate(V) if (y >> i) & 1)
                    colors.append((True, i, mu, mv))
            grid = [[0] * nV for _ in range(nU)]
            for ci, (_, _, mu, mv) in enumerate(colors):
                cb = 1 << ci
                for r in range(nU):
                    if (mu >> r) & 1:
                        for c in range(nV):
                            if (mv >> c) & 1:
                                grid[r][c] |= cb
            col_avg = sum(grid[r][c].bit_count() for r in range(nU) for c in range(nV)) / (nU * nV)
            max_p = max(mu.bit_count() * mv.bit_count() for neg, _, mu, mv in colors if not neg) * 100.0 / (nU * nV)
            max_n = (max(mu.bit_count() * mv.bit_count() for neg, _, mu, mv in colors if neg) * 100.0 / (nU * nV)) if allow_neg else 0.0
            pts = [(grid[r][c].bit_count(), r, c) for r in range(nU) for c in range(nV)]
            pts.sort()
            rng_s = random.Random(7)
            best_f = 0
            for t in range(10):
                ord_p = pts[:min(len(pts), 500)]
                if t > 0:
                    rng_s.shuffle(ord_p)
                    ord_p.sort(key=lambda z: z[0])
                clq = []
                for _, r, c in ord_p:
                    g = grid[r][c]
                    if all((g & grid[r][c2] & grid[r2][c] & grid[r2][c2]) == 0 for r2, c2 in clq):
                        clq.append((r, c))
                best_f = max(best_f, len(clq))
            mode = "KW (non-mon)" if allow_neg else "KW+ (monotone)"
            rec = {
                "slice": label, "nU": nU, "nV": nV, "mode": mode,
                "mean_colors": col_avg, "max_pos_pct": max_p, "max_neg_pct": max_n, "fooling_lb": best_f,
            }
            out.append(rec)
            print(f"{label:<18} {f'{nU}x{nV}':>8} | {mode:<15} | {col_avg:>8.2f} {max_p:>5.1f}% {max_n:>5.1f}% | {best_f:>4}")

    N6, U6_min, _ = generate_monotone_function_min_max("Triangle(K_4)")
    for w in (3, 4):
        Uw = [g for g in range(64) if g.bit_count() == w and any((g & t) == t for t in U6_min)]
        Vw = [g for g in range(64) if g.bit_count() == w and not any((g & t) == t for t in U6_min)]
        measure_slice(f"Tri(K_4) w={w}", N6, Uw, Vw)

    N9, U9_min, _ = generate_monotone_function_min_max("Matching(K_3,3)")
    for w in (4, 5):
        Uw = [g for g in range(512) if g.bit_count() == w and any((g & m) == m for m in U9_min)]
        Vw = [g for g in range(512) if g.bit_count() == w and not any((g & m) == m for m in U9_min)]
        measure_slice(f"Match(K_3,3) w={w}", N9, Uw, Vw)

    N10, U10_min, _ = generate_monotone_function_min_max("3-Clique(K_5)")
    for w in (4, 5):
        Uw = [g for g in range(1024) if g.bit_count() == w and any((g & m) == m for m in U10_min)]
        Vw = [g for g in range(1024) if g.bit_count() == w and not any((g & m) == m for m in U10_min)]
        measure_slice(f"3-Clique(K_5) w={w}", N10, Uw, Vw)

    return out


if __name__ == "__main__":
    import sys
    if "--slices-only" in sys.argv:
        run_exp2b_equal_weight_slices()
    else:
        main()
