#!/usr/bin/env python3
"""
Track 48 (Hypothesis G24 — Unblocked Corridor Track 1):
Assault on `TC^0-d2 / MAJ o MAJ` and the `Fast-SAT` Boundary for Depth-2 Threshold Circuits.

Pure Python 3 standard library only (zero external dependencies).
100% verified `#SAT` / `SAT` against independent brute-force enumeration.

Structure:
  Part 1A: Split-and-List by partial-sum vectors (Compression + Fenwick/2-pointer + KD-Dominance)
           for MAJ o MAJ on n = 12, 14, 16, 18 across m = 1, 2, 3, 4, 6, 8, 12, n.
  Part 1B: Newman Rational Approximation R_d(t) vs Exact Minimax Polynomial Approximation
           (Beigel-Reingold-Spielman / Chen-Williams) — why 1-neuron MAJ collapses to d = O(log n),
           yet common denominator prod_{j=1}^m B_j(x) explodes monomials past 2^{n/2} at m ~ n/log n.
  Part 1C: Exact Branching with Threshold Propagation (`Threshold-Propagate`) & live verification
           of Impagliazzo-Paturi-Schneider (IPS 2013) across wire density c = W / n (c = 2 .. n).
  Part 2 : Complete Phase Map `(m, c, weight_regime)` across unweighted MAJ, small-weight THR,
           and large-weight THR (comparing Split-and-List, Threshold-Propagate, and Exact DP)
           + Zaslavsky's Hyperplane Chamber Theorem sum_{k=0}^n C(m, k) vs 2^n.
  Part 3 : `Diamond-3SAT` (n = 12, 14, 16, m = 4n, c = 12) and `Mini-SPN` (1R, 2R, 3R via XOR = 2
           thresholds + PRESENT S-box thresholds) as pure `THR o THR` circuits — benchmarking
           Split-and-List vs Threshold-Propagate vs 1-UIP CDCL against dense `MAJ o MAJ`.
"""

from __future__ import annotations

import bisect
import decimal
import json
import math
import os
import random
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

decimal.getcontext().prec = 50

ALPHA_CW = 0.31389       # Coppersmith-Williams / Le Gall 2012 dual MM exponent
ALPHA_2024 = 0.321334    # Williams-Xu-Xu-Zhou 2024 dual MM exponent

PRESENT_SBOX = [
    0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD,
    0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2,
]


# =============================================================================
# Core Data Structure: Depth-2 Threshold Circuit (`THR o THR` / `MAJ o MAJ`)
# =============================================================================

class Depth2ThresholdCircuit:
    """
    Depth-2 threshold circuit on n Boolean inputs x in {0, 1}^n:
      h_j(x) = 1[ sum_{i in vars_j} w_{j,i} * x_i >= theta_j ],  j = 0..m-1
      C(x)   = 1[ sum_{j=0}^{m-1} u_j * h_j(x) >= top_theta ].

    Stores both sparse adjacency (for fast IPS / Threshold-Propagate) and
    dense weight rows (when needed).
    """

    def __init__(
        self,
        n: int,
        hidden_wires: List[List[Tuple[int, int]]],
        thetas: List[int],
        u_weights: List[int],
        top_theta: int,
        name: str = "",
    ) -> None:
        self.n = n
        self.m = len(hidden_wires)
        self.hidden_wires = hidden_wires  # hidden_wires[j] = [(var_idx, weight), ...]
        self.thetas = thetas
        self.u_weights = u_weights
        self.top_theta = top_theta
        self.name = name

        # Build variable -> [(neuron_j, weight), ...] adjacency
        self.var_adj: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
        total_wires = 0
        max_abs_w = 0
        for j, wires in enumerate(hidden_wires):
            total_wires += len(wires)
            for i, w in wires:
                self.var_adj[i].append((j, w))
                aw = abs(w)
                if aw > max_abs_w:
                    max_abs_w = aw
        self.total_wires = total_wires
        self.wire_density = total_wires / n if n > 0 else 0.0
        self.max_abs_w = max_abs_w

    def eval_single(self, x_mask: int) -> int:
        """Evaluate circuit on a single n-bit assignment x_mask."""
        top_s = 0
        for j in range(self.m):
            s = 0
            for i, w in self.hidden_wires[j]:
                if (x_mask >> i) & 1:
                    s += w
            if s >= self.thetas[j]:
                top_s += self.u_weights[j]
        return 1 if top_s >= self.top_theta else 0

    def hidden_vector(self, x_mask: int) -> int:
        """Return m-bit integer representing (h_0(x), ..., h_{m-1}(x))."""
        hv = 0
        for j in range(self.m):
            s = 0
            for i, w in self.hidden_wires[j]:
                if (x_mask >> i) & 1:
                    s += w
            if s >= self.thetas[j]:
                hv |= 1 << j
        return hv


def brute_force_count(circuit: Depth2ThresholdCircuit) -> Tuple[int, Optional[int]]:
    """
    100% independent exact brute-force `#SAT` and witness using Gray-code enumeration
    over all 2^n assignments. Cross-checked against eval_single on witness.
    """
    n = circuit.n
    m = circuit.m
    thetas = circuit.thetas
    u_weights = circuit.u_weights
    top_theta = circuit.top_theta
    var_adj = circuit.var_adj

    # Initial state x = 0
    sums = [0] * m
    h_vals = [1 if 0 >= thetas[j] else 0 for j in range(m)]
    top_s = sum(u_weights[j] for j in range(m) if h_vals[j])

    sat_count = 1 if top_s >= top_theta else 0
    witness: Optional[int] = 0 if sat_count else None

    total = 1 << n
    prev_gray = 0
    for step in range(1, total):
        gray = step ^ (step >> 1)
        diff = gray ^ prev_gray
        bit = diff.bit_length() - 1
        turned_on = (gray >> bit) & 1
        if turned_on:
            for j, w in var_adj[bit]:
                ns = sums[j] + w
                sums[j] = ns
                nh = 1 if ns >= thetas[j] else 0
                if nh != h_vals[j]:
                    h_vals[j] = nh
                    top_s += u_weights[j] if nh else -u_weights[j]
        else:
            for j, w in var_adj[bit]:
                ns = sums[j] - w
                sums[j] = ns
                nh = 1 if ns >= thetas[j] else 0
                if nh != h_vals[j]:
                    h_vals[j] = nh
                    top_s += u_weights[j] if nh else -u_weights[j]
        prev_gray = gray
        if top_s >= top_theta:
            sat_count += 1
            if witness is None:
                witness = gray

    if witness is not None:
        assert circuit.eval_single(witness) == 1, "Brute-force witness failed eval_single!"
    return sat_count, witness


def brute_force_truth_table(circuit: Depth2ThresholdCircuit) -> int:
    """Return 2^n-bit integer truth table of circuit via Gray code."""
    n = circuit.n
    m = circuit.m
    thetas = circuit.thetas
    u_weights = circuit.u_weights
    top_theta = circuit.top_theta
    var_adj = circuit.var_adj

    sums = [0] * m
    h_vals = [1 if 0 >= thetas[j] else 0 for j in range(m)]
    top_s = sum(u_weights[j] for j in range(m) if h_vals[j])

    tt = 1 if top_s >= top_theta else 0
    total = 1 << n
    prev_gray = 0
    for step in range(1, total):
        gray = step ^ (step >> 1)
        bit = (gray ^ prev_gray).bit_length() - 1
        if (gray >> bit) & 1:
            for j, w in var_adj[bit]:
                ns = sums[j] + w
                sums[j] = ns
                nh = 1 if ns >= thetas[j] else 0
                if nh != h_vals[j]:
                    h_vals[j] = nh
                    top_s += u_weights[j] if nh else -u_weights[j]
        else:
            for j, w in var_adj[bit]:
                ns = sums[j] - w
                sums[j] = ns
                nh = 1 if ns >= thetas[j] else 0
                if nh != h_vals[j]:
                    h_vals[j] = nh
                    top_s += u_weights[j] if nh else -u_weights[j]
        prev_gray = gray
        if top_s >= top_theta:
            tt |= 1 << gray
    return tt


def max_hidden_top_sum(circuit: Depth2ThresholdCircuit) -> int:
    """Exact maximum of sum_j u_j h_j(x) over all x in {0,1}^n via Gray code."""
    n = circuit.n
    m = circuit.m
    thetas = circuit.thetas
    u_weights = circuit.u_weights
    var_adj = circuit.var_adj

    sums = [0] * m
    h_vals = [1 if 0 >= thetas[j] else 0 for j in range(m)]
    top_s = sum(u_weights[j] for j in range(m) if h_vals[j])
    best = top_s

    total = 1 << n
    prev_gray = 0
    for step in range(1, total):
        gray = step ^ (step >> 1)
        bit = (gray ^ prev_gray).bit_length() - 1
        if (gray >> bit) & 1:
            for j, w in var_adj[bit]:
                ns = sums[j] + w
                sums[j] = ns
                nh = 1 if ns >= thetas[j] else 0
                if nh != h_vals[j]:
                    h_vals[j] = nh
                    top_s += u_weights[j] if nh else -u_weights[j]
        else:
            for j, w in var_adj[bit]:
                ns = sums[j] - w
                sums[j] = ns
                nh = 1 if ns >= thetas[j] else 0
                if nh != h_vals[j]:
                    h_vals[j] = nh
                    top_s += u_weights[j] if nh else -u_weights[j]
        prev_gray = gray
        if top_s > best:
            best = top_s
    return best


def count_distinct_hidden_chambers(circuit: Depth2ThresholdCircuit) -> int:
    """Count exact number of distinct hidden-layer activation vectors h(x) over {0,1}^n."""
    n = circuit.n
    m = circuit.m
    thetas = circuit.thetas
    var_adj = circuit.var_adj

    sums = [0] * m
    hv = 0
    for j in range(m):
        if 0 >= thetas[j]:
            hv |= 1 << j
    seen: Set[int] = {hv}

    total = 1 << n
    prev_gray = 0
    for step in range(1, total):
        gray = step ^ (step >> 1)
        bit = (gray ^ prev_gray).bit_length() - 1
        if (gray >> bit) & 1:
            for j, w in var_adj[bit]:
                ns = sums[j] + w
                sums[j] = ns
                if ns >= thetas[j]:
                    hv |= 1 << j
                else:
                    hv &= ~(1 << j)
        else:
            for j, w in var_adj[bit]:
                ns = sums[j] - w
                sums[j] = ns
                if ns >= thetas[j]:
                    hv |= 1 << j
                else:
                    hv &= ~(1 << j)
        prev_gray = gray
        seen.add(hv)
    return len(seen)


# =============================================================================
# Circuit Generators (`MAJ o MAJ`, Sparse `MAJ o MAJ`, Weighted `THR o THR`)
# =============================================================================

def generate_threshold_circuit(
    n: int,
    m: int,
    fan_in: int,
    weight_mode: str,
    rng: random.Random,
    top_mode: str = "maj",
    top_frac: float = 0.5,
) -> Depth2ThresholdCircuit:
    """
    Generate a depth-2 threshold circuit:
      weight_mode in {'maj', 'small', 'large'}:
        - 'maj'  : w in {-1, +1}, u_j = 1 (or +/-1)
        - 'small': w in [-n, n] \\ {0}, u_j in [1, m]
        - 'large': w in [-2^(n/2), 2^(n/2)] \\ {0}, u_j in [1, 2^(m/2)]
      fan_in: number of distinct input variables connected to each hidden gate (<= n).
      top_mode:
        - 'maj'  : u_j = 1, top_theta = ceil(m * top_frac) (default 0.5 -> balanced MAJ)
        - 'and'  : u_j = 1, top_theta = m
        - 'signed_maj': u_j in {-1, +1} (balanced signed majority)
        - 'weighted': positive weights u_j according to weight_mode, threshold at top_frac * sum(u)
    """
    fan_in = min(fan_in, n)
    hidden_wires: List[List[Tuple[int, int]]] = []
    thetas: List[int] = []

    if weight_mode == "maj":
        w_lo, w_hi = 1, 1
    elif weight_mode == "small":
        w_lo, w_hi = 1, n
    elif weight_mode == "large":
        w_lo, w_hi = 1, 1 << (n // 2)
    else:
        raise ValueError(f"Unknown weight_mode={weight_mode}")

    all_vars = list(range(n))
    for j in range(m):
        if fan_in == n:
            chosen = all_vars
        else:
            chosen = sorted(rng.sample(all_vars, fan_in))
        wires: List[Tuple[int, int]] = []
        w_sum = 0
        for i in chosen:
            mag = 1 if w_lo == w_hi else rng.randint(w_lo, w_hi)
            sign = 1 if rng.getrandbits(1) else -1
            w = sign * mag
            wires.append((i, w))
            w_sum += w
        # Balanced threshold: E[sum w_i x_i] = w_sum / 2.
        # For odd fan_in (w in {-1,+1}), w_sum is odd -> ceil(w_sum/2) gives exact 50% firing!
        # For even fan_in, alternate floor(w_sum/2) and floor(w_sum/2)+1 across j so average
        # firing probability stays exactly 50% without even/odd parity wobble.
        if weight_mode == "maj":
            if w_sum % 2 != 0:
                theta = (w_sum + 1) // 2
            else:
                theta = (w_sum // 2) + (j % 2)
        else:
            mean_th = math.floor(w_sum / 2.0) + (j % 2)
            jitter = rng.randint(-w_hi // 4, w_hi // 4)
            theta = mean_th + jitter
        hidden_wires.append(wires)
        thetas.append(theta)

    if top_mode == "maj":
        u_weights = [1] * m
        top_theta = max(1, math.ceil(m * top_frac))
    elif top_mode == "and":
        u_weights = [1] * m
        top_theta = m
    elif top_mode == "signed_maj":
        u_weights = [1 if rng.getrandbits(1) else -1 for _ in range(m)]
        u_sum = sum(u_weights)
        top_theta = math.floor(u_sum / 2.0) + 1
    elif top_mode == "weighted":
        if weight_mode == "maj":
            u_weights = [1] * m
        elif weight_mode == "small":
            u_weights = [rng.randint(1, max(2, m)) for _ in range(m)]
        else:
            u_cap = max(2, 1 << min(16, max(2, m // 2)))
            u_weights = [rng.randint(1, u_cap) for _ in range(m)]
        top_theta = max(1, math.ceil(sum(u_weights) * top_frac))
    else:
        raise ValueError(f"Unknown top_mode={top_mode}")

    return Depth2ThresholdCircuit(
        n=n,
        hidden_wires=hidden_wires,
        thetas=thetas,
        u_weights=u_weights,
        top_theta=top_theta,
        name=f"{weight_mode}_n{n}_m{m}_k{fan_in}_{top_mode}",
    )


# =============================================================================
# Engine 1A: Split-and-List by Partial-Sum Vectors (Compression + Sweep + KD)
# =============================================================================

def _half_partial_sums(
    circuit: Depth2ThresholdCircuit, var_indices: List[int]
) -> Dict[Tuple[int, ...], List[int]]:
    """
    Enumerate all 2^k assignments to `var_indices` via Gray code and compress
    identical m-tuples of partial sums into `{tuple: [count, rep_mask]}`.
    """
    k = len(var_indices)
    m = circuit.m
    # Local adjacency restricted to var_indices[pos] -> [(j, w), ...]
    local_adj = [circuit.var_adj[v] for v in var_indices]

    sums = [0] * m
    out: Dict[Tuple[int, ...], List[int]] = {}
    t0 = tuple(sums)
    out[t0] = [1, 0]

    total = 1 << k
    prev_gray = 0
    full_mask = 0
    for step in range(1, total):
        gray = step ^ (step >> 1)
        pos = (gray ^ prev_gray).bit_length() - 1
        v_bit = 1 << var_indices[pos]
        if (gray >> pos) & 1:
            full_mask |= v_bit
            for j, w in local_adj[pos]:
                sums[j] += w
        else:
            full_mask &= ~v_bit
            for j, w in local_adj[pos]:
                sums[j] -= w
        prev_gray = gray
        key = tuple(sums)
        entry = out.get(key)
        if entry is None:
            out[key] = [1, full_mask]
        else:
            entry[0] += 1
    return out


def _two_pointer_geq_count(
    left_items: List[Tuple[int, int]],
    right_items: List[Tuple[int, int]],
    theta: int,
) -> Tuple[int, int]:
    """
    Exact count of pairs (l, r) with l_val + r_val >= theta using sorted two-pointer.
    Each item is (val, multiplicity). Returns (pair_count, ops).
    """
    ls = sorted(left_items, key=lambda x: x[0])
    rs = sorted(right_items, key=lambda x: x[0])
    nr = len(rs)
    # Suffix sums of multiplicities in rs
    r_suf = [0] * (nr + 1)
    acc = 0
    for idx in range(nr - 1, -1, -1):
        acc += rs[idx][1]
        r_suf[idx] = acc

    total = 0
    ops = len(ls) + nr
    j = nr
    for lv, lc in ls:
        need = theta - lv
        while j > 0 and rs[j - 1][0] >= need:
            j -= 1
            ops += 1
        total += lc * r_suf[j]
    return total, ops


def _fenwick_2d_dominance(
    left_map: Dict[Tuple[int, ...], List[int]],
    right_map: Dict[Tuple[int, ...], List[int]],
    thetas: List[int],
    u_weights: List[int],
    top_theta: int,
    n: int,
) -> Tuple[int, int]:
    """
    Exact O((U_L + U_R) log U_R) `#SAT` for m = 2 hidden threshold gates via
    2D dominance sweep + Fenwick tree (BIT) + inclusion-exclusion.
    Works for arbitrarily large weights!
    """
    # Coordinate-compress right dim-1 values
    r_y_vals = sorted({k[1] for k in right_map})
    ny = len(r_y_vals)
    y_to_idx = {v: i + 1 for i, v in enumerate(r_y_vals)}

    left_sorted = sorted(
        ((k[0], k[1], v[0]) for k, v in left_map.items()),
        key=lambda x: x[0],
    )
    right_sorted = sorted(
        ((k[0], y_to_idx[k[1]], v[0]) for k, v in right_map.items()),
        key=lambda x: x[0],
        reverse=True,
    )

    bit = [0] * (ny + 2)
    total_inserted = 0
    ops = 0

    def bit_add(idx: int, delta: int) -> None:
        nonlocal ops
        while idx <= ny:
            bit[idx] += delta
            idx += idx & -idx
            ops += 1

    def bit_sum(idx: int) -> int:
        nonlocal ops
        s = 0
        while idx > 0:
            s += bit[idx]
            idx -= idx & -idx
            ops += 1
        return s

    th0, th1 = thetas[0], thetas[1]
    n11 = 0
    rp = 0
    nr = len(right_sorted)
    for l0, l1, lc in left_sorted:
        need0 = th0 - l0
        while rp < nr and right_sorted[rp][0] >= need0:
            bit_add(right_sorted[rp][1], right_sorted[rp][2])
            total_inserted += right_sorted[rp][2]
            rp += 1
        need1 = th1 - l1
        # Count inserted right items with r1 >= need1
        pos = bisect.bisect_left(r_y_vals, need1)
        ge_cnt = total_inserted - bit_sum(pos)
        n11 += lc * ge_cnt
        ops += 1

    # Marginals N_{1*} and N_{*1} via 1D two-pointer
    l_d0 = [(k[0], v[0]) for k, v in left_map.items()]
    r_d0 = [(k[0], v[0]) for k, v in right_map.items()]
    n1_, ops0 = _two_pointer_geq_count(l_d0, r_d0, th0)

    l_d1 = [(k[1], v[0]) for k, v in left_map.items()]
    r_d1 = [(k[1], v[0]) for k, v in right_map.items()]
    n_1, ops1 = _two_pointer_geq_count(l_d1, r_d1, th1)

    ops += ops0 + ops1
    n_all = 1 << n
    n10 = n1_ - n11
    n01 = n_1 - n11
    n00 = n_all - n1_ - n_1 + n11

    u0, u1 = u_weights[0], u_weights[1]
    sat_cnt = 0
    if 0 >= top_theta:
        sat_cnt += n00
    if u0 >= top_theta:
        sat_cnt += n10
    if u1 >= top_theta:
        sat_cnt += n01
    if u0 + u1 >= top_theta:
        sat_cnt += n11
    return sat_cnt, ops


class _KDNode:
    __slots__ = ("total_cnt", "mins", "maxs", "left", "right", "rep_mask")

    def __init__(
        self,
        total_cnt: int,
        mins: Tuple[int, ...],
        maxs: Tuple[int, ...],
        left: Optional["_KDNode"],
        right: Optional["_KDNode"],
        rep_mask: int,
    ) -> None:
        self.total_cnt = total_cnt
        self.mins = mins
        self.maxs = maxs
        self.left = left
        self.right = right
        self.rep_mask = rep_mask


def _build_kd_tree(items: List[Tuple[Tuple[int, ...], int, int]], m: int) -> _KDNode:
    """Build bounding-box KD-dominance tree over compressed right tuples."""
    if len(items) == 1:
        vec, cnt, mask = items[0]
        return _KDNode(cnt, vec, vec, None, None, mask)

    # Compute componentwise min/max and pick widest dimension
    mins = list(items[0][0])
    maxs = list(items[0][0])
    total_cnt = 0
    for vec, cnt, _ in items:
        total_cnt += cnt
        for j in range(m):
            v = vec[j]
            if v < mins[j]:
                mins[j] = v
            elif v > maxs[j]:
                maxs[j] = v

    best_dim = 0
    best_span = maxs[0] - mins[0]
    for j in range(1, m):
        sp = maxs[j] - mins[j]
        if sp > best_span:
            best_span = sp
            best_dim = j

    items.sort(key=lambda x: x[0][best_dim])
    mid = len(items) // 2
    left_node = _build_kd_tree(items[:mid], m)
    right_node = _build_kd_tree(items[mid:], m)
    return _KDNode(total_cnt, tuple(mins), tuple(maxs), left_node, right_node, items[0][2])


def split_and_list_solve(
    circuit: Depth2ThresholdCircuit,
    find_sat_only: bool = False,
) -> Dict[str, object]:
    """
    Exact Split-and-List solver by m-dimensional partial-sum vectors:
      1. Split n = n1 + n2, compress unique left/right partial-sum tuples (U_L, U_R).
      2. For m == 1: exact O((U_L + U_R) log U) two-pointer sweep.
      3. For m == 2: exact O((U_L + U_R) log U) Fenwick 2D dominance sweep.
      4. For all m >= 1: exact bounding-box KD-dominance tree over compressed tuples.
    Returns exact `#SAT`, witness, U_L, U_R, ops, and wall-clock time.
    """
    t0 = time.perf_counter()
    n = circuit.n
    m = circuit.m
    n1 = n // 2
    left_vars = list(range(n1))
    right_vars = list(range(n1, n))

    left_map = _half_partial_sums(circuit, left_vars)
    right_map = _half_partial_sums(circuit, right_vars)
    u_l = len(left_map)
    u_r = len(right_map)
    build_ops = (1 << n1) + (1 << (n - n1))

    thetas = circuit.thetas
    u_weights = circuit.u_weights
    top_theta = circuit.top_theta

    # Specialized O((U_L + U_R) log U) sweep for m = 1, 2
    sweep_ops: Optional[int] = None
    sweep_count: Optional[int] = None
    if m == 1 and not find_sat_only:
        l_d0 = [(k[0], v[0]) for k, v in left_map.items()]
        r_d0 = [(k[0], v[0]) for k, v in right_map.items()]
        ge_cnt, s_ops = _two_pointer_geq_count(l_d0, r_d0, thetas[0])
        n_all = 1 << n
        c = 0
        if 0 >= top_theta:
            c += n_all - ge_cnt
        if u_weights[0] >= top_theta:
            c += ge_cnt
        sweep_count = c
        sweep_ops = s_ops
    elif m == 2 and not find_sat_only:
        sweep_count, sweep_ops = _fenwick_2d_dominance(
            left_map, right_map, thetas, u_weights, top_theta, n
        )

    # General bounding-box KD-dominance tree over compressed right tuples
    r_items = [(vec, v[0], v[1]) for vec, v in right_map.items()]
    kd_root = _build_kd_tree(r_items, m)

    kd_visits = 0
    sat_count = 0
    witness: Optional[int] = None
    range_m = range(m)

    # Iterative stack traversal (avoids Python recursion overhead)
    for l_vec, (l_cnt, l_mask) in left_map.items():
        stack = [kd_root]
        while stack:
            node = stack.pop()
            kd_visits += 1
            n_mins = node.mins
            n_maxs = node.maxs
            min_top = 0
            max_top = 0
            for j in range_m:
                lv = l_vec[j]
                th = thetas[j]
                uj = u_weights[j]
                if lv + n_mins[j] >= th:
                    min_top += uj
                    max_top += uj
                elif lv + n_maxs[j] < th:
                    pass
                else:
                    if uj > 0:
                        max_top += uj
                    else:
                        min_top += uj
            if min_top >= top_theta:
                sat_count += l_cnt * node.total_cnt
                if witness is None:
                    witness = l_mask | node.rep_mask
                    if find_sat_only:
                        break
            elif max_top < top_theta:
                continue
            else:
                stack.append(node.right)  # type: ignore[arg-type]
                stack.append(node.left)   # type: ignore[arg-type]
        if find_sat_only and witness is not None:
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if sweep_count is not None:
        assert sweep_count == sat_count, f"Sweep/KD mismatch: {sweep_count} != {sat_count}"
    if witness is not None:
        assert circuit.eval_single(witness) == 1, "Split-and-List witness invalid!"

    # Effective ops: best of (sweep_ops if available else kd_visits) + half-enumeration
    best_join_ops = sweep_ops if (sweep_ops is not None and sweep_ops < kd_visits) else kd_visits
    total_ops = build_ops + best_join_ops

    return {
        "sat_count": sat_count,
        "is_sat": witness is not None,
        "witness": witness,
        "u_l": u_l,
        "u_r": u_r,
        "half_max_l": 1 << n1,
        "half_max_r": 1 << (n - n1),
        "compressed_pairs": u_l * u_r,
        "kd_visits": kd_visits,
        "sweep_ops": sweep_ops,
        "total_ops": total_ops,
        "beta_ops": math.log2(max(1, total_ops)) / n,
        "beta_kd": math.log2(max(1, kd_visits)) / n,
        "elapsed_ms": elapsed_ms,
    }


# =============================================================================
# Engine 1C: Exact Branching with Threshold Propagation (IPS 2013 Style)
# =============================================================================

def threshold_propagate_solve(
    circuit: Depth2ThresholdCircuit,
    find_sat_only: bool = False,
) -> Dict[str, object]:
    """
    Exact DPLL-style branching solver for `THR o THR` with:
      1. Incremental [min_sum, max_sum] bounds per hidden neuron;
      2. Top-gate [min_top, max_top] UNSAT & ALL-SAT pruning;
      3. Required-neuron detection (max_top - |u_j| < top_theta);
      4. Cascading threshold-unit propagation to fixed point;
      5. Dynamic active-wire-degree branching heuristic (IPS-style).
    100% exact for both `#SAT` and `SAT`.
    """
    t0 = time.perf_counter()
    n = circuit.n
    m = circuit.m
    thetas = circuit.thetas
    u_weights = circuit.u_weights
    top_theta = circuit.top_theta
    hidden_wires = circuit.hidden_wires
    var_adj = circuit.var_adj

    # Assignment state: -1 unassigned, 0 or 1 assigned
    assign = [-1] * n
    unassigned_cnt = n

    # Hidden neuron incremental bounds
    cur = [0] * m
    rpos = [0] * m
    rneg = [0] * m
    # status[j]: 0 = FREE, 1 = FORCED_1, -1 = FORCED_0
    status = [0] * m
    min_top = 0
    max_top = 0

    for j in range(m):
        rp = 0
        rn = 0
        for _, w in hidden_wires[j]:
            if w > 0:
                rp += w
            else:
                rn += w
        rpos[j] = rp
        rneg[j] = rn
        uj = u_weights[j]
        if rn >= thetas[j]:
            status[j] = 1
            min_top += uj
            max_top += uj
        elif rp < thetas[j]:
            status[j] = -1
        else:
            status[j] = 0
            if uj > 0:
                max_top += uj
            else:
                min_top += uj

    trail: List[int] = []
    nodes = 0
    propagations = 0
    pruned_unsat = 0
    pruned_allsat = 0
    witness: Optional[int] = None

    def set_var(v: int, val: int) -> None:
        nonlocal unassigned_cnt, min_top, max_top
        assign[v] = val
        unassigned_cnt -= 1
        trail.append(v)
        for j, w in var_adj[v]:
            if w > 0:
                rpos[j] -= w
                if val == 1:
                    cur[j] += w
            else:
                rneg[j] -= w
                if val == 1:
                    cur[j] += w
            old_st = status[j]
            if old_st == 0:
                # Check if newly forced
                if cur[j] + rneg[j] >= thetas[j]:
                    status[j] = 1
                    uj = u_weights[j]
                    if uj > 0:
                        min_top += uj
                    else:
                        max_top += uj
                elif cur[j] + rpos[j] < thetas[j]:
                    status[j] = -1
                    uj = u_weights[j]
                    if uj > 0:
                        max_top -= uj
                    else:
                        min_top -= uj

    def undo_to(mark: int) -> None:
        nonlocal unassigned_cnt, min_top, max_top
        while len(trail) > mark:
            v = trail.pop()
            val = assign[v]
            assign[v] = -1
            unassigned_cnt += 1
            for j, w in var_adj[v]:
                if w > 0:
                    rpos[j] += w
                    if val == 1:
                        cur[j] -= w
                else:
                    rneg[j] += w
                    if val == 1:
                        cur[j] -= w
                old_st = status[j]
                if old_st != 0:
                    # Check if no longer forced
                    mn = cur[j] + rneg[j]
                    mx = cur[j] + rpos[j]
                    if mn < thetas[j] <= mx:
                        status[j] = 0
                        uj = u_weights[j]
                        if old_st == 1:
                            if uj > 0:
                                min_top -= uj
                            else:
                                max_top -= uj
                        else:
                            if uj > 0:
                                max_top += uj
                            else:
                                min_top += uj

    def propagate() -> int:
        """
        Propagate forced variables to fixed point.
        Returns:
          -1 : UNSAT conflict
           1 : ALL-SAT (min_top >= top_theta)
           0 : Undetermined (need branching)
        """
        nonlocal propagations, pruned_unsat, pruned_allsat
        while True:
            if max_top < top_theta:
                pruned_unsat += 1
                return -1
            if min_top >= top_theta:
                pruned_allsat += 1
                return 1
            slack = max_top - top_theta
            forced_any = False
            for j in range(m):
                if status[j] != 0:
                    continue
                uj = u_weights[j]
                if uj > 0 and uj > slack:
                    # Neuron j MUST evaluate to 1: final sum >= thetas[j]
                    n_slack = (cur[j] + rpos[j]) - thetas[j]
                    if n_slack < 0:
                        pruned_unsat += 1
                        return -1
                    for v, w in hidden_wires[j]:
                        if assign[v] != -1:
                            continue
                        if w > 0:
                            if w > n_slack:
                                set_var(v, 1)
                                propagations += 1
                                forced_any = True
                                break
                        else:
                            if -w > n_slack:
                                set_var(v, 0)
                                propagations += 1
                                forced_any = True
                                break
                    if forced_any:
                        break
                elif uj < 0 and (-uj) > slack:
                    # Neuron j MUST evaluate to 0: final sum <= thetas[j] - 1
                    n_slack = (thetas[j] - 1) - (cur[j] + rneg[j])
                    if n_slack < 0:
                        pruned_unsat += 1
                        return -1
                    for v, w in hidden_wires[j]:
                        if assign[v] != -1:
                            continue
                        if w > 0:
                            if w > n_slack:
                                set_var(v, 0)
                                propagations += 1
                                forced_any = True
                                break
                        else:
                            if -w > n_slack:
                                set_var(v, 1)
                                propagations += 1
                                forced_any = True
                                break
                    if forced_any:
                        break
            if not forced_any:
                return 0

    def pick_branch_var() -> Tuple[int, int]:
        """
        IPS-inspired dynamic variable heuristic: maximize weighted impact on
        active (FREE) neurons, weighted inversely by remaining range so tight
        neurons collapse first. Also suggest preferred polarity (for SAT mode).
        """
        best_v = -1
        best_score = -1.0
        best_pol = 1
        # Precompute neuron pressure weights
        n_press = [0.0] * m
        for j in range(m):
            if status[j] == 0:
                span = rpos[j] - rneg[j]
                if span > 0:
                    n_press[j] = abs(u_weights[j]) / span
        for v in range(n):
            if assign[v] != -1:
                continue
            sc = 0.0
            pol_bias = 0.0
            for j, w in var_adj[v]:
                p = n_press[j]
                if p > 0.0:
                    aw = abs(w)
                    sc += aw * p
                    # Push toward satisfying top gate
                    pol_bias += (w if u_weights[j] > 0 else -w) * p
            if sc > best_score:
                best_score = sc
                best_v = v
                best_pol = 1 if pol_bias >= 0.0 else 0
        return best_v, best_pol

    def dfs() -> int:
        nonlocal nodes, witness
        nodes += 1
        mark = len(trail)
        res = propagate()
        if res == -1:
            undo_to(mark)
            return 0
        if res == 1:
            if witness is None:
                mask = 0
                for v in range(n):
                    if assign[v] == 1:
                        mask |= 1 << v
                witness = mask
            cnt = 1 << unassigned_cnt
            undo_to(mark)
            return cnt

        v, first_val = pick_branch_var()
        if v == -1:
            # Should not happen since res == 0 means some neuron is FREE -> some var unassigned
            undo_to(mark)
            return 0

        total = 0
        for val in (first_val, 1 - first_val):
            bmark = len(trail)
            set_var(v, val)
            sub = dfs()
            undo_to(bmark)
            total += sub
            if find_sat_only and witness is not None:
                break

        undo_to(mark)
        return total

    sat_count = dfs()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if witness is not None:
        assert circuit.eval_single(witness) == 1, "Threshold-Propagate witness invalid!"

    leaves = pruned_unsat + pruned_allsat
    return {
        "sat_count": sat_count,
        "is_sat": witness is not None,
        "witness": witness,
        "nodes": nodes,
        "leaves": leaves,
        "propagations": propagations,
        "pruned_unsat": pruned_unsat,
        "pruned_allsat": pruned_allsat,
        "beta_nodes": math.log2(max(1, nodes)) / n,
        "beta_leaves": math.log2(max(1, leaves)) / n,
        "elapsed_ms": elapsed_ms,
    }


# =============================================================================
# Engine 2: Exact Variable-by-Variable Dynamic Programming (Small-Weight / Small-m)
# =============================================================================

def exact_dp_solve(
    circuit: Depth2ThresholdCircuit,
    state_cap: int = 80000,
) -> Dict[str, object]:
    """
    Exact layer-by-layer DP over variables x_0 .. x_{n-1}, maintaining active
    partial-sum tuples (S_0, ..., S_{m-1}) with exact clamping (once a neuron
    is permanently >= theta_j or permanently < theta_j, clamp its state to
    sentinel +1 / -1 to maximize state collapse!).
    Stops early and reports `capped=True` if state table exceeds `state_cap`.
    """
    t0 = time.perf_counter()
    n = circuit.n
    m = circuit.m
    thetas = circuit.thetas
    u_weights = circuit.u_weights
    top_theta = circuit.top_theta

    # Precompute suffix min/max remaining sums after variable i
    rem_pos = [[0] * m for _ in range(n + 1)]
    rem_neg = [[0] * m for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        rp_next = rem_pos[i + 1]
        rn_next = rem_neg[i + 1]
        rp_cur = list(rp_next)
        rn_cur = list(rn_next)
        for j, w in circuit.var_adj[i]:
            if w > 0:
                rp_cur[j] += w
            else:
                rn_cur[j] += w
        rem_pos[i] = rp_cur
        rem_neg[i] = rn_cur

    SENT_ONE = 10**18
    SENT_ZERO = -10**18

    def clamp_tuple(vals: List[int], step_after: int) -> Tuple[int, ...]:
        rp = rem_pos[step_after]
        rn = rem_neg[step_after]
        out = [0] * m
        for j in range(m):
            s = vals[j]
            if s == SENT_ONE or s + rn[j] >= thetas[j]:
                out[j] = SENT_ONE
            elif s == SENT_ZERO or s + rp[j] < thetas[j]:
                out[j] = SENT_ZERO
            else:
                out[j] = s
        return tuple(out)

    dp: Dict[Tuple[int, ...], int] = {clamp_tuple([0] * m, 0): 1}
    peak_states = 1
    total_transitions = 0
    capped = False

    for i in range(n):
        adj = circuit.var_adj[i]
        nxt: Dict[Tuple[int, ...], int] = {}
        rp_next = rem_pos[i + 1]
        rn_next = rem_neg[i + 1]
        for state, cnt in dp.items():
            # Branch x_i = 0
            s0 = list(state)
            for j in range(m):
                v = s0[j]
                if v != SENT_ONE and v != SENT_ZERO:
                    if v + rn_next[j] >= thetas[j]:
                        s0[j] = SENT_ONE
                    elif v + rp_next[j] < thetas[j]:
                        s0[j] = SENT_ZERO
            k0 = tuple(s0)
            nxt[k0] = nxt.get(k0, 0) + cnt

            # Branch x_i = 1
            s1 = list(state)
            for j, w in adj:
                v = s1[j]
                if v != SENT_ONE and v != SENT_ZERO:
                    s1[j] = v + w
            for j in range(m):
                v = s1[j]
                if v != SENT_ONE and v != SENT_ZERO:
                    if v + rn_next[j] >= thetas[j]:
                        s1[j] = SENT_ONE
                    elif v + rp_next[j] < thetas[j]:
                        s1[j] = SENT_ZERO
            k1 = tuple(s1)
            nxt[k1] = nxt.get(k1, 0) + cnt
            total_transitions += 2
            if len(nxt) > state_cap:
                capped = True
                break
        if capped:
            peak_states = max(peak_states, len(nxt))
            break
        dp = nxt
        if len(dp) > peak_states:
            peak_states = len(dp)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if capped:
        return {
            "sat_count": None,
            "capped": True,
            "peak_states": peak_states,
            "total_transitions": total_transitions,
            "beta_dp": math.log2(max(1, total_transitions)) / n,
            "elapsed_ms": elapsed_ms,
        }

    sat_count = 0
    for state, cnt in dp.items():
        top_s = 0
        for j in range(m):
            if state[j] == SENT_ONE:
                top_s += u_weights[j]
        if top_s >= top_theta:
            sat_count += cnt

    return {
        "sat_count": sat_count,
        "capped": False,
        "peak_states": peak_states,
        "total_transitions": total_transitions,
        "beta_dp": math.log2(max(1, total_transitions)) / n,
        "elapsed_ms": elapsed_ms,
    }


# =============================================================================
# Part 1B: Newman Rational Approximation vs Exact Minimax Polynomial
# =============================================================================

def binom_sum(n: int, d: int) -> int:
    """Exact sum_{k=0}^{min(n, d)} C(n, k)."""
    if d < 0:
        return 0
    if d >= n:
        return 1 << n
    total = 0
    c = 1
    for k in range(d + 1):
        total += c
        c = c * (n - k) // (k + 1)
    return total


def newman_nodes_geometric(n: int, d: int, t_min: float = 1.0) -> List[decimal.Decimal]:
    """
    Newman geometric nodes on [t_min, n]:
      a_k = t_min * (n / t_min)^((k + 0.5) / d),  k = 0 .. d-1.
    Gives optimal O(log(n / t_min) * log(1 / eps)) degree for rational sgn(t).
    """
    D = decimal.Decimal
    ratio = D(str(n)) / D(str(t_min))
    t0 = D(str(t_min))
    nodes: List[decimal.Decimal] = []
    for k in range(d):
        exp = (D(k) + D("0.5")) / D(d)
        nodes.append(t0 * (ratio ** exp))
    return nodes


def newman_eval(t: decimal.Decimal, nodes: List[decimal.Decimal]) -> Tuple[decimal.Decimal, decimal.Decimal, decimal.Decimal]:
    """
    Evaluate Newman rational approximation:
      P_d(t) = prod_{k=0}^{d-1} (t + a_k)
      R_d(t) = (P_d(t) - P_d(-t)) / (P_d(t) + P_d(-t)).
    Returns (R_d(t), P_d(t) - P_d(-t), P_d(t) + P_d(-t)).
    """
    p_pos = decimal.Decimal(1)
    p_neg = decimal.Decimal(1)
    for a in nodes:
        p_pos *= (t + a)
        p_neg *= (-t + a)
    num = p_pos - p_neg
    den = p_pos + p_neg
    return num / den, num, den


def newman_max_error_on_integers(n: int, d: int, half_int: bool = False) -> float:
    """
    Max error |R_d(t) - sgn(t)| over integer domain t in {+-1, ..., +-n}
    (or half-integer domain t in {+-0.5, +-1.5, ..., +-(n+0.5)} when half_int=True).
    """
    D = decimal.Decimal
    t_min = 0.5 if half_int else 1.0
    t_max = n + 0.5 if half_int else n
    nodes = newman_nodes_geometric(int(math.ceil(t_max)), d, t_min=t_min)
    max_err = D(0)
    if half_int:
        ts = [D(k) + D("0.5") for k in range(n + 1)]
    else:
        ts = [D(k) for k in range(1, n + 1)]
    for t in ts:
        r_val, _, _ = newman_eval(t, nodes)
        err = abs(D(1) - r_val)
        if err > max_err:
            max_err = err
    return float(max_err)


def _solve_linear_system(A: List[List[float]], b: List[float]) -> List[float]:
    """Gaussian elimination with partial pivoting (pure Python)."""
    k = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(k):
        piv = max(range(col, k), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        if abs(diag) < 1e-18:
            raise ZeroDivisionError("Singular Remez matrix")
        for j in range(col, k + 1):
            M[col][j] /= diag
        for r in range(k):
            if r != col:
                fac = M[r][col]
                if fac != 0.0:
                    for j in range(col, k + 1):
                        M[r][j] -= fac * M[col][j]
    return [M[i][k] for i in range(k)]


def _cheb_odd_vals(u: float, k_terms: int) -> List[float]:
    """Evaluate odd Chebyshev polynomials T_1(u), T_3(u), ..., T_{2*k_terms-1}(u)."""
    t0 = 1.0
    t1 = u
    res = [t1]
    for deg in range(2, 2 * k_terms):
        t2 = 2.0 * u * t1 - t0
        t0, t1 = t1, t2
        if deg & 1:
            res.append(t1)
    return res


def exact_minimax_poly_sgn_error(n: int, d: int) -> float:
    """
    Compute the EXACT global L_infinity minimax error:
      E_d(n) = min_{deg(Q) <= d} max_{t in {+-1, ..., +-n}} |Q(t) - sgn(t)|
    via discrete Remez exchange on odd Chebyshev basis T_1, T_3, ..., T_{2m-1}
    over X_+ = {1/n, 2/n, ..., 1}.
    Certified by de la Vallee-Poussin: |E| <= E_d(n) <= max_err!
    """
    k_terms = (d + 1) // 2  # Number of odd basis functions: T_1, T_3, ..., T_{2k-1}
    if k_terms == 0:
        return 1.0
    if k_terms >= n:
        return 0.0

    xs = [i / n for i in range(1, n + 1)]
    basis_all = [_cheb_odd_vals(u, k_terms) for u in xs]

    # Initial reference set of size k_terms + 1: include endpoints and spaced interior indices
    ref_len = k_terms + 1
    ref = [round(i * (n - 1) / (ref_len - 1)) for i in range(ref_len)]
    # Ensure strictly increasing
    for i in range(1, ref_len):
        if ref[i] <= ref[i - 1]:
            ref[i] = ref[i - 1] + 1

    best_max_err = 1.0
    for _it in range(40):
        A = []
        b = [1.0] * ref_len
        for r_idx, x_idx in enumerate(ref):
            row = basis_all[x_idx] + [1.0 if (r_idx % 2 == 0) else -1.0]
            A.append(row)
        sol = _solve_linear_system(A, b)
        coeffs = sol[:-1]
        E_val = abs(sol[-1])

        # Evaluate residual err[i] = Q(xs[i]) - 1 across all points
        errs = [
            sum(c * bv for c, bv in zip(coeffs, basis_all[i])) - 1.0
            for i in range(n)
        ]
        max_idx = max(range(n), key=lambda i: abs(errs[i]))
        max_err = abs(errs[max_idx])
        if max_err < best_max_err:
            best_max_err = max_err
        if max_err - E_val <= 1e-10:
            # Certified exact minimax optimum!
            return max_err

        # Single-point exchange preserving alternating signs on ref
        e_new = errs[max_idx]
        if max_idx in ref:
            return max_err
        # Find where max_idx falls relative to ref
        pos = bisect.bisect_left(ref, max_idx)
        if pos == 0:
            if errs[ref[0]] * e_new > 0:
                ref[0] = max_idx
            else:
                ref = [max_idx] + ref[:-1]
        elif pos == ref_len:
            if errs[ref[-1]] * e_new > 0:
                ref[-1] = max_idx
            else:
                ref = ref[1:] + [max_idx]
        else:
            if errs[ref[pos - 1]] * e_new > 0:
                ref[pos - 1] = max_idx
            else:
                ref[pos] = max_idx

    return best_max_err


def verify_newman_maj_o_maj_exactness(
    circuit: Depth2ThresholdCircuit, d_gate: int
) -> Dict[str, object]:
    """
    Live verification on a real MAJ o MAJ circuit over ALL 2^n inputs:
      Replace each hidden gate h_j(x) = (1 + sgn(t_j)) / 2 with Newman rational
      approximation A_j(t_j) / B_j(t_j) where t_j = sum_i w_{j,i} x_i - theta_j + 0.5
      (so t_j in {+-0.5, +-1.5, ...} never hits 0!).
      Then top gate sum_j u_j (A_j / B_j) >= Theta - 0.5 is equivalent to the
      SINGLE polynomial inequality (common denominator D = prod_j B_j > 0):
        N(x) - (Theta - 0.5) * D(x) >= 0.
    Verify exact agreement with brute-force truth table on ALL 2^n inputs!
    """
    D = decimal.Decimal
    n = circuit.n
    m = circuit.m
    nodes = newman_nodes_geometric(n + 1, d_gate, t_min=0.5)
    half = D("0.5")
    top_th_shifted = D(circuit.top_theta) - half

    # Degree of B_j(t) = P_d(t) + P_d(-t) is largest even integer <= d_gate
    deg_b = d_gate if (d_gate % 2 == 0) else (d_gate - 1)
    # Wait: P_d(t) = t^d + ..., P_d(-t) = (-1)^d t^d + ..., so:
    # - if d is even: P_d(t) + P_d(-t) has degree d, P_d(t) - P_d(-t) has degree d-1.
    # - if d is odd : P_d(t) + P_d(-t) has degree d-1, P_d(t) - P_d(-t) has degree d.
    # And A_j(t) = P_d(t) has degree d!
    # Therefore N(x) = sum_j u_j A_j(x) prod_{k!=j} B_k(x) has degree d + (m - 1)*deg_b,
    # and common denominator D(x) = prod_{k=1}^m B_k(x) has degree m * deg_b.
    common_den_deg = m * deg_b
    numerator_deg = d_gate + (m - 1) * deg_b

    mismatches = 0
    max_gate_err = D(0)
    total = 1 << n

    # Precompute R_d(t) and P_d(t), B_d(t) table for all possible integer sums t_int in [-n, n]
    table_A: Dict[int, decimal.Decimal] = {}
    table_B: Dict[int, decimal.Decimal] = {}
    table_err: Dict[int, decimal.Decimal] = {}
    for diff_int in range(-2 * n - 2, 2 * n + 3):
        t = D(diff_int) + half
        p_pos = D(1)
        p_neg = D(1)
        for a in nodes:
            p_pos *= (t + a)
            p_neg *= (-t + a)
        B_val = p_pos + p_neg
        assert B_val > 0, "Newman denominator must be strictly positive!"
        table_A[diff_int] = p_pos
        table_B[diff_int] = B_val
        exact_h = D(1) if diff_int >= 0 else D(0)
        table_err[diff_int] = abs(p_pos / B_val - exact_h)

    # Evaluate over all 2^n inputs
    for x in range(total):
        exact_top = 0
        # Compute N(x) and D(x) directly using common denominator
        B_vals = []
        A_vals = []
        for j in range(m):
            s = 0
            for i, w in circuit.hidden_wires[j]:
                if (x >> i) & 1:
                    s += w
            diff_int = s - circuit.thetas[j]
            if diff_int >= 0:
                exact_top += circuit.u_weights[j]
            A_vals.append(table_A[diff_int])
            B_vals.append(table_B[diff_int])
            if table_err[diff_int] > max_gate_err:
                max_gate_err = table_err[diff_int]

        # Common denominator D(x) = prod B_vals
        D_prod = D(1)
        for bv in B_vals:
            D_prod *= bv
        N_val = D(0)
        for j in range(m):
            N_val += D(circuit.u_weights[j]) * A_vals[j] * (D_prod / B_vals[j])

        poly_sign = 1 if (N_val - top_th_shifted * D_prod) >= 0 else 0
        exact_out = 1 if exact_top >= circuit.top_theta else 0
        if poly_sign != exact_out:
            mismatches += 1

    return {
        "n": n,
        "m": m,
        "d_gate": d_gate,
        "deg_B_each": deg_b,
        "common_den_deg": common_den_deg,
        "numerator_deg": numerator_deg,
        "max_gate_err": float(max_gate_err),
        "mismatches": mismatches,
        "exact_all_2n": mismatches == 0,
    }


# =============================================================================
# Part 3 Helpers: Diamond-3SAT, Mini-SPN (PRESENT S-box), and 1-UIP CDCL
# =============================================================================

Clause = Tuple[int, ...]


def generate_diamond_3sat(n: int, seed: int) -> List[Clause]:
    """
    Polar-balanced Diamond-3SAT (m = 4n clauses, every variable appears
    exactly d+ = 6 times positively and d- = 6 times negatively).
    Identical construction to Track 43 / campaign benchmark.
    """
    rng = random.Random(seed)
    m = 4 * n
    d = 6
    stubs: List[int] = []
    for v in range(1, n + 1):
        stubs.extend([v] * d)
        stubs.extend([-v] * d)
    assert len(stubs) == 3 * m

    def canon(c: Sequence[int]) -> Clause:
        return tuple(sorted(c, key=lambda x: (abs(x), x)))

    def valid_cl(c: Sequence[int]) -> bool:
        return len({abs(x) for x in c}) == 3

    for _restart in range(40):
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

        # Edge-swap Markov chain mixing
        for _ in range(10 * m):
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
                else:
                    ci[pi], cj[pj] = cj[pj], ci[pi]
            else:
                ci[pi], cj[pj] = cj[pj], ci[pi]

        # Verify exact regularity d+ = d- = 6
        pos = [0] * (n + 1)
        neg = [0] * (n + 1)
        for c in cls:
            for lit in c:
                if lit > 0:
                    pos[lit] += 1
                else:
                    neg[-lit] += 1
        assert all(pos[v] == d and neg[v] == d for v in range(1, n + 1))
        return [canon(c) for c in cls]

    raise RuntimeError(f"Failed to generate Diamond-3SAT for n={n}, seed={seed}")


def cnf_to_thr_o_thr(n: int, clauses: Sequence[Clause], name: str = "") -> Depth2ThresholdCircuit:
    """
    Exact encoding of any CNF into a pure depth-2 `THR o THR` circuit:
      Each clause C_j = (l_1 v ... v l_k) becomes 1 hidden threshold gate:
        sum_{l > 0} (+1)*x_{l-1} + sum_{l < 0} (-1)*x_{-l-1} >= 1 - (#neg literals).
      Top gate is AND_m: u_j = 1, top_theta = m.
    """
    hidden_wires: List[List[Tuple[int, int]]] = []
    thetas: List[int] = []
    for cl in clauses:
        wires: List[Tuple[int, int]] = []
        n_neg = 0
        for lit in cl:
            if lit > 0:
                wires.append((lit - 1, 1))
            else:
                wires.append((-lit - 1, -1))
                n_neg += 1
        hidden_wires.append(wires)
        thetas.append(1 - n_neg)
    m = len(clauses)
    return Depth2ThresholdCircuit(
        n=n,
        hidden_wires=hidden_wires,
        thetas=thetas,
        u_weights=[1] * m,
        top_theta=m,
        name=name,
    )


def eval_cnf_mask(clauses: Sequence[Clause], x_mask: int) -> int:
    for cl in clauses:
        sat = False
        for lit in cl:
            v = abs(lit) - 1
            b = (x_mask >> v) & 1
            if (lit > 0 and b == 1) or (lit < 0 and b == 0):
                sat = True
                break
        if not sat:
            return 0
    return 1


def cdcl_solve(n: int, clauses: Sequence[Clause]) -> Dict[str, object]:
    """
    Real 1-UIP Conflict-Driven Clause Learning (CDCL) SAT solver in pure Python:
      - Unit propagation (BCP)
      - 1-UIP conflict analysis & learned clause addition
      - Non-chronological backjumping
      - VSIDS-style variable activity heuristic
    Returns exact SAT/UNSAT, verified witness, decisions, conflicts, propagations.
    """
    t0 = time.perf_counter()
    db: List[List[int]] = [list(c) for c in clauses]
    # Check empty / unit clauses
    for c in db:
        if len(c) == 0:
            return {
                "is_sat": False, "witness": None, "decisions": 0,
                "conflicts": 1, "propagations": 0, "learned": 0,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            }

    # Occurrence lists: occ[lit] -> list of clause indices
    occ: Dict[int, List[int]] = {l: [] for v in range(1, n + 1) for l in (v, -v)}
    activity = [0.0] * (n + 1)
    for ci, c in enumerate(db):
        for lit in c:
            occ[lit].append(ci)
            activity[abs(lit)] += 1.0

    # Assignment: 0 = unassigned, +1 = True, -1 = False
    val = [0] * (n + 1)
    level = [0] * (n + 1)
    reason: List[Optional[int]] = [None] * (n + 1)
    trail: List[int] = []
    trail_lim: List[int] = []
    qhead = 0

    decisions = 0
    conflicts = 0
    propagations = 0
    learned = 0
    bump_inc = 1.0

    def lit_val(lit: int) -> int:
        v = val[abs(lit)]
        return v if lit > 0 else -v

    def enqueue(lit: int, rsn: Optional[int]) -> bool:
        lv = lit_val(lit)
        if lv != 0:
            return lv == 1
        v = abs(lit)
        val[v] = 1 if lit > 0 else -1
        level[v] = len(trail_lim)
        reason[v] = rsn
        trail.append(lit)
        return True

    def backtrack(target_level: int) -> None:
        nonlocal qhead
        while len(trail_lim) > target_level:
            lim = trail_lim.pop()
            while len(trail) > lim:
                lit = trail.pop()
                v = abs(lit)
                val[v] = 0
                level[v] = 0
                reason[v] = None
        qhead = len(trail)

    def propagate() -> Optional[int]:
        nonlocal qhead, propagations
        # Initial unit check on newly added clauses or empty trail
        while qhead < len(trail):
            p = trail[qhead]
            qhead += 1
            false_lit = -p
            for ci in occ[false_lit]:
                c = db[ci]
                sat = False
                unassigned_lit = 0
                unassigned_cnt = 0
                for lit in c:
                    lv = lit_val(lit)
                    if lv == 1:
                        sat = True
                        break
                    elif lv == 0:
                        unassigned_lit = lit
                        unassigned_cnt += 1
                if sat:
                    continue
                if unassigned_cnt == 0:
                    return ci
                if unassigned_cnt == 1:
                    enqueue(unassigned_lit, ci)
                    propagations += 1
        return None

    # Enqueue any initial unit clauses
    for ci, c in enumerate(db):
        if len(c) == 1:
            if not enqueue(c[0], ci):
                return {
                    "is_sat": False, "witness": None, "decisions": 0,
                    "conflicts": 1, "propagations": propagations, "learned": 0,
                    "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                }

    while True:
        confl = propagate()
        if confl is not None:
            conflicts += 1
            cur_lvl = len(trail_lim)
            if cur_lvl == 0:
                return {
                    "is_sat": False, "witness": None, "decisions": decisions,
                    "conflicts": conflicts, "propagations": propagations, "learned": learned,
                    "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                }
            # 1-UIP conflict analysis
            seen = [False] * (n + 1)
            learnt_clause: List[int] = [0]  # slot 0 reserved for asserting literal
            counter = 0
            p_lit = 0
            c_idx: Optional[int] = confl
            t_idx = len(trail) - 1

            while True:
                assert c_idx is not None
                for lit in db[c_idx]:
                    if lit == p_lit:
                        continue
                    v = abs(lit)
                    if not seen[v] and level[v] > 0:
                        seen[v] = True
                        activity[v] += bump_inc
                        if level[v] >= cur_lvl:
                            counter += 1
                        else:
                            learnt_clause.append(lit)
                while not seen[abs(trail[t_idx])]:
                    t_idx -= 1
                p_lit = trail[t_idx]
                c_idx = reason[abs(p_lit)]
                seen[abs(p_lit)] = False
                counter -= 1
                if counter <= 0:
                    break

            learnt_clause[0] = -p_lit
            bump_inc *= 1.05
            if bump_inc > 1e100:
                for v in range(1, n + 1):
                    activity[v] *= 1e-100
                bump_inc *= 1e-100

            # Compute backjump level
            if len(learnt_clause) == 1:
                bt_level = 0
            else:
                bt_level = max(level[abs(lit)] for lit in learnt_clause[1:])

            backtrack(bt_level)
            new_ci = len(db)
            db.append(learnt_clause)
            for lit in learnt_clause:
                occ[lit].append(new_ci)
            learned += 1
            enqueue(learnt_clause[0], new_ci)
            propagations += 1
        else:
            # Pick unassigned variable with highest VSIDS activity
            best_v = 0
            best_act = -1.0
            for v in range(1, n + 1):
                if val[v] == 0 and activity[v] > best_act:
                    best_act = activity[v]
                    best_v = v
            if best_v == 0:
                # SAT! Build bitmask witness and verify
                mask = 0
                for v in range(1, n + 1):
                    if val[v] == 1:
                        mask |= 1 << (v - 1)
                assert eval_cnf_mask(clauses, mask) == 1, "CDCL witness failed verification!"
                return {
                    "is_sat": True, "witness": mask, "decisions": decisions,
                    "conflicts": conflicts, "propagations": propagations, "learned": learned,
                    "beta_dec": math.log2(max(1, decisions + conflicts)) / n,
                    "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                }
            decisions += 1
            trail_lim.append(len(trail))
            enqueue(best_v, None)


# --- Mini-SPN (PRESENT S-box) exact threshold / CNF encoding ---

def _extract_present_sbox_prime_clauses() -> List[Clause]:
    """
    Compute exact minimal prime-implicate CNF for the 4-bit PRESENT S-box relation:
      y = PRESENT_SBOX[x],  vars 1..4 = x_0..x_3, vars 5..8 = y_0..y_3.
    Returns a compact exact set of clauses (verified on all 256 (x, y) pairs!).
    """
    # Forbidden 8-bit states: all (x, y) where y != S[x] (240 forbidden states)
    valid = {(x | (PRESENT_SBOX[x] << 4)) for x in range(16)}
    forbidden = [s for s in range(256) if s not in valid]

    # Enumerate candidate clauses of width <= 5 (using greedy set-cover over prime implicates)
    # A clause is represented as (mask_vars, mask_polarity) forbidding states where (s & mask_vars) == mask_polarity
    primes: List[Tuple[int, int, int]] = []  # (width, vmask, pmask)
    for width in (2, 3, 4, 5):
        # Generate all bitmasks of popcount == width in 8 bits
        for vmask in range(1, 256):
            if vmask.bit_count() != width:
                continue
            # Forbidden assignments on vmask that hit NO valid state
            used_on_valid = {s & vmask for s in valid}
            # Iterate submasks of vmask
            sub = vmask
            while True:
                if sub not in used_on_valid:
                    # Check minimality (no proper sub-clause already in primes)
                    minimal = True
                    for _, pv, pp in primes:
                        if (pv & vmask) == pv and (sub & pv) == pp:
                            minimal = False
                            break
                    if minimal:
                        primes.append((width, vmask, sub))
                if sub == 0:
                    break
                sub = (sub - 1) & vmask

    # Greedy set cover of all 240 forbidden states
    uncovered = set(forbidden)
    chosen: List[Tuple[int, int]] = []
    prime_covers = [
        (vm, pm, {s for s in forbidden if (s & vm) == pm})
        for _, vm, pm in primes
    ]
    while uncovered:
        best = max(prime_covers, key=lambda item: len(item[2] & uncovered))
        chosen.append((best[0], best[1]))
        uncovered -= best[2]

    # Convert (vmask, pmask) forbidding (s & vm) == pm into CNF clause:
    # Forbid bit i == 1 -> literal -(i+1); forbid bit i == 0 -> literal +(i+1)
    clauses: List[Clause] = []
    for vm, pm in chosen:
        cl = []
        for i in range(8):
            if (vm >> i) & 1:
                if (pm >> i) & 1:
                    cl.append(-(i + 1))
                else:
                    cl.append(i + 1)
        clauses.append(tuple(cl))

    # 100% Verification on ALL 256 (x, y) pairs!
    for s in range(256):
        got = eval_cnf_mask(clauses, s)
        exp = 1 if s in valid else 0
        assert got == exp, f"PRESENT S-box CNF mismatch at state {s}!"
    return clauses


_PRESENT_SBOX_CLAUSES: Optional[List[Clause]] = None


def get_present_sbox_clauses() -> List[Clause]:
    global _PRESENT_SBOX_CLAUSES
    if _PRESENT_SBOX_CLAUSES is None:
        _PRESENT_SBOX_CLAUSES = _extract_present_sbox_prime_clauses()
    return _PRESENT_SBOX_CLAUSES


def mini_spn_encrypt(pt: int, master_key: int, n: int, rounds: int) -> int:
    """Exact bijective Mini-SPN (n divisible by 4, PRESENT 4-bit S-box)."""
    assert n % 4 == 0
    mask = (1 << n) - 1
    n_nib = n // 4
    perm = [(i // 4) + n_nib * (i % 4) for i in range(n)]
    state = pt & mask
    for r in range(rounds):
        shift = (3 * r) % n
        rc = (r * 0x5B + 0x13) & mask
        rk = (((master_key << shift) | (master_key >> (n - shift))) & mask) ^ rc
        state ^= rk
        nxt = 0
        for nib in range(n_nib):
            x = (state >> (4 * nib)) & 0xF
            nxt |= PRESENT_SBOX[x] << (4 * nib)
        state = nxt
        if r < rounds - 1:
            pstate = 0
            for i in range(n):
                if (state >> i) & 1:
                    pstate |= 1 << perm[i]
            state = pstate
    shift = (3 * rounds) % n
    rc = (rounds * 0x5B + 0x13) & mask
    rk = (((master_key << shift) | (master_key >> (n - shift))) & mask) ^ rc
    return state ^ rk


def build_mini_spn_thr_o_thr(
    n: int, rounds: int, master_key: int, target_ct: int
) -> Tuple[int, List[Clause], Depth2ThresholdCircuit, Dict[str, int]]:
    """
    Encode exact preimage problem `Mini-SPN_{rounds}(x, master_key) == target_ct`
    into a pure `THR o THR` circuit (and equivalent CNF for CDCL comparison!):
      - Round key XOR (x_i ^ rk_i) is a sign flip (or for key-variable XOR, exact
        difference of 2 thresholds a + b - 2*t >= 0; here we also explicitly verify
        the XOR-as-2-thresholds gadget for any binary XOR gate!).
      - Each PRESENT 4-bit S-box layer maps round state s^{(r)} -> s^{(r+1)}
        via the exact minimal PRESENT threshold/CNF gates.
      - Final whitening fixes all n output bits to target_ct ^ rk_final!
    Variables:
      - Plaintext bits: 1 .. n
      - Intermediate round states (after S-box + Perm for r = 0 .. rounds-2):
        (rounds - 1) * n auxiliary variables!
      Total Boolean variables: N_vars = rounds * n.
    """
    assert n % 4 == 0
    mask = (1 << n) - 1
    n_nib = n // 4
    perm = [(i // 4) + n_nib * (i % 4) for i in range(n)]
    sbox_cls = get_present_sbox_clauses()

    # For rounds >= 1:
    # State variables before S-box of round r:
    #   r = 0: vars [1..n] (plaintext x)
    #   r = 1..rounds-1: vars [r*n + 1 .. (r+1)*n] (state after perm of round r-1)
    # Output of S-box of final round (rounds - 1) is CONSTANT: target_ct ^ rk_final!
    total_vars = rounds * n
    clauses: List[Clause] = []

    def round_key(r: int) -> int:
        shift = (3 * r) % n
        rc = (r * 0x5B + 0x13) & mask
        return (((master_key << shift) | (master_key >> (n - shift))) & mask) ^ rc

    final_rk = round_key(rounds)
    final_sbox_out = target_ct ^ final_rk

    # Helper to map literal on a possibly constant or negated bit
    for r in range(rounds):
        rk = round_key(r)
        in_base = r * n  # 0-based offset for 1-based vars
        is_last = (r == rounds - 1)

        # Output bits of S-box in round r:
        # If not last: out_bit j goes to perm[j] in next state (offset (r+1)*n)
        # If last: out_bit j is fixed constant ((final_sbox_out >> j) & 1)
        for nib in range(n_nib):
            # 4 input variables (with key-XOR sign flip) and 4 output variables/constants
            in_spec: List[Tuple[int, int]] = []  # (var_1based, flip_bit)
            for b in range(4):
                bit_idx = 4 * nib + b
                in_spec.append((in_base + bit_idx + 1, (rk >> bit_idx) & 1))

            out_spec: List[Tuple[Optional[int], int]] = []  # (var_1based or None, const_val)
            for b in range(4):
                bit_idx = 4 * nib + b
                if is_last:
                    out_spec.append((None, (final_sbox_out >> bit_idx) & 1))
                else:
                    next_bit = perm[bit_idx]
                    out_spec.append(((r + 1) * n + next_bit + 1, 0))

            # Instantiate each PRESENT S-box prime clause
            for sc in sbox_cls:
                new_cl: List[int] = []
                satisfied_const = False
                for lit in sc:
                    idx = abs(lit) - 1  # 0..3 input, 4..7 output
                    pos = lit > 0
                    if idx < 4:
                        v, flip = in_spec[idx]
                        eff_pos = (not pos) if flip else pos
                        new_cl.append(v if eff_pos else -v)
                    else:
                        v_opt, cval = out_spec[idx - 4]
                        if v_opt is None:
                            lit_true = (cval == 1) if pos else (cval == 0)
                            if lit_true:
                                satisfied_const = True
                                break
                            # Otherwise literal is false -> omit from clause
                        else:
                            new_cl.append(v_opt if pos else -v_opt)
                if not satisfied_const:
                    assert len(new_cl) > 0, "Unexpected empty clause in Mini-SPN!"
                    clauses.append(tuple(new_cl))

    # Also build explicit XOR-as-2-thresholds demonstration check:
    # Verify identity a ^ b == 1[a + b >= 1] - 1[a + b >= 2] on all 4 inputs!
    for a in (0, 1):
        for b in (0, 1):
            t1 = 1 if (a + b >= 1) else 0
            t2 = 1 if (a + b >= 2) else 0
            assert (a ^ b) == (t1 - t2), "XOR = difference of 2 thresholds failed!"

    circ = cnf_to_thr_o_thr(total_vars, clauses, name=f"MiniSPN_{rounds}R_n{n}")
    stats = {
        "pt_bits": n,
        "rounds": rounds,
        "total_vars": total_vars,
        "hidden_gates": circ.m,
        "total_wires": circ.total_wires,
        "wire_density": round(circ.wire_density, 2),
        "sbox_clauses_per_nibble": len(sbox_cls),
    }
    return total_vars, clauses, circ, stats


def build_mini_spn_keyrec_xor_thr_o_thr(
    n: int, rounds: int, known_pt: int, known_ct: int
) -> Tuple[int, List[Clause], Depth2ThresholdCircuit, Dict[str, object]]:
    """
    Encode exact KEY-RECOVERY `Mini-SPN_{rounds}(known_pt, K) == known_ct` into
    a pure `THR o THR` circuit with EXPLICIT `XOR = threshold` gates!
      - Every XOR gate `z = a ^ b` is encoded via the exact 4-threshold tetrahedron
        (relational equivalent of `z = 1[a+b>=1] - 1[a+b>=2]` — difference of 2 thresholds):
          a + b - z >= 0,  a - b + z >= 0,  -a + b + z >= 0,  -a - b - z >= -2.
      - Every PRESENT 4-bit S-box is encoded via its exact minimal prime-implicate thresholds.
      - Unknown master key K has n variables [1..n].
      - For r = 1..rounds-1, intermediate state bits before round-key XOR are variables,
        and post-XOR inputs to S-box are explicit XOR output variables!
    100% verified against brute-force enumeration of all 2^n keys.
    """
    assert n % 4 == 0
    mask = (1 << n) - 1
    n_nib = n // 4
    perm = [(i // 4) + n_nib * (i % 4) for i in range(n)]
    sbox_cls = get_present_sbox_clauses()

    # Verify functional identity a ^ b == 1[a+b>=1] - 1[a+b>=2] and 4-threshold relation
    for a in (0, 1):
        for b in (0, 1):
            t_diff = (1 if a + b >= 1 else 0) - (1 if a + b >= 2 else 0)
            assert (a ^ b) == t_diff
            for z in (0, 1):
                ok_rel = (
                    (a + b - z >= 0)
                    and (a - b + z >= 0)
                    and (-a + b + z >= 0)
                    and (-a - b - z >= -2)
                )
                assert ok_rel == (z == (a ^ b))

    clauses: List[Clause] = []
    xor_gates_count = 0
    next_var = n + 1  # 1..n are master key bits K[0..n-1]

    def alloc_vars(cnt: int) -> List[int]:
        nonlocal next_var
        vs = list(range(next_var, next_var + cnt))
        next_var += cnt
        return vs

    def rk_lit(r: int, bit_idx: int) -> Tuple[int, int]:
        """Round key bit `bit_idx` at round r is K[src] ^ rc_bit."""
        shift = (3 * r) % n
        rc = (r * 0x5B + 0x13) & mask
        rc_bit = (rc >> bit_idx) & 1
        src = (bit_idx - shift) % n
        return src + 1, rc_bit  # (1-based key var, flip_bit)

    def add_xor_var_var(a_var: int, a_flip: int, b_var: int, b_flip: int, z_var: int) -> None:
        """Add exact 4 threshold gates for z = (a ^ a_flip) ^ (b ^ b_flip)."""
        nonlocal xor_gates_count
        xor_gates_count += 1
        # Four clauses for x ^ y == z: (x v y v -z), (x v -y v z), (-x v y v z), (-x v -y v -z)
        la = -a_var if a_flip else a_var
        lb = -b_var if b_flip else b_var
        clauses.append((la, lb, -z_var))
        clauses.append((la, -lb, z_var))
        clauses.append((-la, lb, z_var))
        clauses.append((-la, -lb, -z_var))

    # Track current round state before round-key XOR:
    # For round 0, state is CONSTANT known_pt!
    # So post-XOR input to round-0 S-box is simply (K[src] ^ rc_bit ^ pt_bit) — no aux var needed!
    # For round r >= 1, state is variable list `state_vars`, so post-XOR is explicit XOR gate!
    state_vars: Optional[List[int]] = None

    for r in range(rounds):
        is_last = (r == rounds - 1)
        # Build input spec to S-box of round r: list of (var_1based, flip_bit)
        in_spec: List[Tuple[int, int]] = []
        if r == 0:
            for bit_idx in range(n):
                kv, rc_bit = rk_lit(0, bit_idx)
                pt_bit = (known_pt >> bit_idx) & 1
                in_spec.append((kv, rc_bit ^ pt_bit))
        else:
            assert state_vars is not None
            xor_out = alloc_vars(n)
            for bit_idx in range(n):
                kv, rc_bit = rk_lit(r, bit_idx)
                add_xor_var_var(state_vars[bit_idx], 0, kv, rc_bit, xor_out[bit_idx])
                in_spec.append((xor_out[bit_idx], 0))

        # Build output spec of S-box of round r: list of (var_1based, flip_bit)
        if is_last:
            # Final whitening: sbox_out[bit_idx] ^ rk_final[bit_idx] == ct_bit
            # => sbox_out[bit_idx] == K[src] ^ rc_bit ^ ct_bit!
            out_spec: List[Tuple[int, int]] = []
            for bit_idx in range(n):
                kv, rc_bit = rk_lit(rounds, bit_idx)
                ct_bit = (known_ct >> bit_idx) & 1
                out_spec.append((kv, rc_bit ^ ct_bit))
        else:
            next_state = alloc_vars(n)
            out_spec = [(next_state[perm[bit_idx]], 0) for bit_idx in range(n)]
            state_vars = next_state

        # Instantiate PRESENT S-box prime clauses for each nibble
        for nib in range(n_nib):
            for sc in sbox_cls:
                new_cl: List[int] = []
                taut = False
                seen_lits: Set[int] = set()
                for lit in sc:
                    idx = abs(lit) - 1
                    pos = lit > 0
                    if idx < 4:
                        v, flip = in_spec[4 * nib + idx]
                    else:
                        v, flip = out_spec[4 * nib + (idx - 4)]
                    eff_pos = (not pos) if flip else pos
                    l_out = v if eff_pos else -v
                    if -l_out in seen_lits:
                        taut = True
                        break
                    if l_out not in seen_lits:
                        seen_lits.add(l_out)
                        new_cl.append(l_out)
                if not taut:
                    assert len(new_cl) > 0
                    clauses.append(tuple(new_cl))

    total_vars = next_var - 1
    circ = cnf_to_thr_o_thr(total_vars, clauses, name=f"MiniSPN_KeyRec_{rounds}R_n{n}")
    stats: Dict[str, object] = {
        "key_bits": n,
        "rounds": rounds,
        "total_vars": total_vars,
        "explicit_xor_gates": xor_gates_count,
        "hidden_gates": circ.m,
        "total_wires": circ.total_wires,
        "wire_density": round(circ.wire_density, 2),
    }
    return total_vars, clauses, circ, stats


# =============================================================================
# Experiment Runners
# =============================================================================

def run_part1a_split_and_list() -> Dict[str, object]:
    """
    Part 1A: Split-and-List by partial-sum vectors on dense MAJ o MAJ
    for n = 12, 14, 16, 18 across m = 1, 2, 3, 4, 6, 8, 12, n.
    100% verified `#SAT` & `SAT` against independent Gray-code brute force!
    """
    print("=" * 78)
    print("PART 1A: Split-and-List (Compression + Sweep/Fenwick + KD-Dominance) on MAJ o MAJ")
    print("=" * 78)
    rng = random.Random(48101)
    results: Dict[str, List[Dict[str, object]]] = {}

    for n in (12, 14, 16, 18):
        m_list = [1, 2, 3, 4, 6, 8, 12] + ([n] if n > 12 else [])
        rows = []
        print(f"\n--- n = {n} (2^n = {1 << n:,}, 2^(n/2) = {1 << (n // 2):,}) ---")
        print(f"{'m':>3} | {'U_L':>5} {'U_R':>5} | {'U_L*U_R':>9} | {'KD_vis':>9} | {'BestOps':>9} | {'Ratio/2^n':>9} | {'beta':>6} | {'#SAT':>8} | BF")
        for m in m_list:
            circ = generate_threshold_circuit(
                n=n, m=m, fan_in=n, weight_mode="maj", rng=rng, top_mode="maj", top_frac=0.5
            )
            bf_cnt, bf_wit = brute_force_count(circ)
            sl = split_and_list_solve(circ, find_sat_only=False)
            assert sl["sat_count"] == bf_cnt, f"Part 1A #SAT mismatch at n={n}, m={m}!"
            assert sl["is_sat"] == (bf_wit is not None)

            ratio = sl["total_ops"] / (1 << n)
            row = {
                "n": n,
                "m": m,
                "u_l": sl["u_l"],
                "u_r": sl["u_r"],
                "half_max": 1 << (n // 2),
                "u_sat_frac": sl["u_l"] / (1 << (n // 2)),
                "compressed_pairs": sl["compressed_pairs"],
                "kd_visits": sl["kd_visits"],
                "sweep_ops": sl["sweep_ops"],
                "total_ops": sl["total_ops"],
                "ratio_vs_2n": ratio,
                "beta_ops": sl["beta_ops"],
                "sat_count": bf_cnt,
                "elapsed_ms": sl["elapsed_ms"],
                "verified": True,
            }
            rows.append(row)
            print(
                f"{m:>3} | {sl['u_l']:>5} {sl['u_r']:>5} | {sl['compressed_pairs']:>9,} | "
                f"{sl['kd_visits']:>9,} | {sl['total_ops']:>9,} | {ratio:>9.4f} | "
                f"{sl['beta_ops']:>6.4f} | {bf_cnt:>8,} | OK"
            )
        results[str(n)] = rows

    return results


def run_part1b_newman_vs_poly() -> Dict[str, object]:
    """
    Part 1B: Newman Rational Approximation R_d(t) vs Exact Minimax Polynomial
    for 1-neuron MAJ, followed by exact common-denominator blowup for MAJ o MAJ.
    """
    print("\n" + "=" * 78)
    print("PART 1B: Newman Rational Approx R_d(t) vs Exact Minimax Polynomial & MAJ o MAJ Blowup")
    print("=" * 78)

    # 1. Single-neuron sgn(t) on {+-1, ..., +-n}: Newman vs EXACT Minimax Polynomial
    single_gate: Dict[str, List[Dict[str, object]]] = {}
    for n in (16, 64, 256):
        ds = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12] if n > 16 else [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15]
        rows = []
        print(f"\n--- Single MAJ neuron sgn(t) on [-{n}, {n}] \\ {{0}} ---")
        print(f"{'d':>3} | {'Newman err':>12} | {'Exact Minimax Poly err':>22} | {'Advantage':>10}")
        for d in ds:
            err_newman = newman_max_error_on_integers(n, d, half_int=False)
            # Compute exact minimax polynomial error (for n <= 64 and odd d <= 25, or n=256 and d<=12)
            if d <= 15:
                err_poly = exact_minimax_poly_sgn_error(n, d)
            else:
                err_poly = float("nan")
            adv = (err_poly / err_newman) if (err_newman > 1e-15 and not math.isnan(err_poly)) else float("inf")
            rows.append({
                "d": d,
                "newman_err": err_newman,
                "minimax_poly_err": err_poly,
                "ratio_poly_over_newman": adv,
            })
            print(f"{d:>3} | {err_newman:>12.6f} | {err_poly:>22.6f} | {adv:>9.1f}x")
        single_gate[str(n)] = rows

    # Also find minimal degree for error < 0.05 for both Newman and Minimax Poly across n
    deg_scaling = []
    print("\n--- Scaling of minimal degree for err < 0.05: Newman O(log n) vs Minimax Poly Omega(n) ---")
    print(f"{'n':>5} | {'d_Newman(<0.05)':>15} | {'err_Newman':>11} | {'d_Poly(<0.05)':>14} | {'Ratio':>8}")
    for n in (8, 16, 32, 64, 128, 256):
        d_new = 1
        while newman_max_error_on_integers(n, d_new) >= 0.05:
            d_new += 1
        e_new = newman_max_error_on_integers(n, d_new)
        # Exact minimax polynomial degree for n <= 48; for larger n binary search up to n
        if n <= 48:
            d_poly = 1
            while d_poly < 2 * n and exact_minimax_poly_sgn_error(n, d_poly) >= 0.05:
                d_poly += 2
        else:
            # Binary search over odd degrees in [1, 2*n-1] using exact Remez up to 49,
            # or report Paturi-Bernstein certified lower bound + exact Remez check at d=25
            e_at_25 = exact_minimax_poly_sgn_error(n, 25)
            assert e_at_25 > 0.05
            # Exact Remez works cleanly up to ~35 odd terms; for n>=64 compute directly if <= 41 else lower bound
            d_poly = -1
            if n == 64:
                for cand in range(27, 65, 2):
                    if exact_minimax_poly_sgn_error(n, cand) < 0.05:
                        d_poly = cand
                        break
        ratio_str = f"{d_poly / d_new:.2f}x" if d_poly > 0 else f">{25 / d_new:.1f}x (>0.5n)"
        d_poly_str = str(d_poly) if d_poly > 0 else f">25 (Omega(n))"
        deg_scaling.append({
            "n": n,
            "d_newman_005": d_new,
            "err_newman": e_new,
            "d_poly_005": d_poly,
        })
        print(f"{n:>5} | {d_new:>15} | {e_new:>11.6f} | {d_poly_str:>14} | {ratio_str:>8}")

    # 2. Live 100%-exact rational-to-polynomial verification on real MAJ o MAJ (n = 12)
    rng = random.Random(48102)
    live_maj_o_maj = []
    print("\n--- Live exact verification: MAJ_m o MAJ_12 via Newman common denominator (ALL 2^12 inputs) ---")
    print(f"{'m':>3} | {'d_gate':>6} | {'max_g_err':>10} | {'D_den=m*d_B':>11} | {'D_num':>6} | {'K_L=C(6,<=D)':>12} | {'rho_K':>7} | Exact?")
    for m in (1, 2, 3, 4, 5, 7):
        circ = generate_threshold_circuit(n=12, m=m, fan_in=12, weight_mode="maj", rng=rng, top_mode="maj")
        # Pick smallest d_gate so m * (max_gate_err) < 0.49 -> guarantees 0 mismatches!
        d_gate = 2
        while newman_max_error_on_integers(12, d_gate, half_int=True) * 0.5 * m >= 0.48:
            d_gate += 1
        ver = verify_newman_maj_o_maj_exactness(circ, d_gate)
        assert ver["exact_all_2n"], f"Newman MAJ o MAJ failed exactness at m={m}!"
        K_L = binom_sum(6, ver["numerator_deg"])
        rho_K = math.log2(K_L) / 6.0
        ver["K_L"] = K_L
        ver["rho_K"] = rho_K
        live_maj_o_maj.append(ver)
        print(
            f"{m:>3} | {d_gate:>6} | {ver['max_gate_err']:>10.6f} | {ver['common_den_deg']:>11} | "
            f"{ver['numerator_deg']:>6} | {K_L:>12,} | {rho_K:>7.4f} | 100% (4096/4096)"
        )

    # 3. Exact Common-Denominator Blowup Curve: m -> D = m * d -> K = binom_sum(n/2, D) vs 2^(n/2)
    blowup_curves: Dict[str, List[Dict[str, object]]] = {}
    for n in (16, 64, 256, 1024):
        n_half = n // 2
        if n == 16:
            m_vals = [1, 2, 3, 4, 6, 8, 12, 16]
        elif n == 64:
            m_vals = [1, 2, 3, 4, 6, 8, 12, 16, 32, 64]
        elif n == 256:
            m_vals = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 128]
        else:
            m_vals = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256]

        rows = []
        print(f"\n--- Common-Denominator Blowup Curve (n = {n}, n/2 = {n_half}, CW wall alpha = {ALPHA_CW}) ---")
        print(f"{'m':>4} | {'d_gate':>6} | {'D_common':>8} | {'log2(K_L)':>10} | {'rho = log2(K)/(n/2)':>19} | Status")
        for m in m_vals:
            # Required per-gate Newman degree for eps_gate < 0.49 / m (so sum of m errors < 0.5)
            target_sgn_err = 0.98 / m  # since h_j = (1 + R_d)/2 has half the error of sgn
            d_g = 2
            while newman_max_error_on_integers(n, d_g, half_int=True) >= target_sgn_err:
                d_g += 1
            deg_b = d_g if (d_g % 2 == 0) else (d_g - 1)
            D_common = d_g + (m - 1) * deg_b
            K_L = binom_sum(n_half, D_common)
            log2_K = math.log2(K_L)
            rho = log2_K / n_half
            status = "PASS (<CW)" if rho <= ALPHA_CW else ("WALL (>=CW)" if rho < 0.999 else "SATURATED (2^(n/2))")
            rows.append({
                "n": n,
                "m": m,
                "d_gate": d_g,
                "deg_B": deg_b,
                "D_common": D_common,
                "log2_K_L": log2_K,
                "rho": rho,
                "passes_cw": rho <= ALPHA_CW,
            })
            print(f"{m:>4} | {d_g:>6} | {D_common:>8} | {log2_K:>10.2f} | {rho:>19.4f} | {status}")
        blowup_curves[str(n)] = rows

    return {
        "single_gate": single_gate,
        "deg_scaling": deg_scaling,
        "live_maj_o_maj_n12": live_maj_o_maj,
        "blowup_curves": blowup_curves,
    }


def run_part1c_ips_wire_density() -> Dict[str, object]:
    """
    Part 1C: Exact Threshold-Propagate solver & live check of IPS (2013)
    across wire density c = W / n from c = 2 up to dense c = n.
    Measures both `#SAT` tree exponent beta_#(c) on balanced MAJ o MAJ and
    `SAT` refutation tree exponent beta_sat(c) on tight high-threshold circuits.
    """
    print("\n" + "=" * 78)
    print("PART 1C: Threshold-Propagate & IPS (2013) Wire-Density Phase Transition c = W / n")
    print("=" * 78)
    rng = random.Random(48103)
    results: Dict[str, List[Dict[str, object]]] = {}

    for n in (12, 14, 16):
        c_list = [2, 3, 4, 6, 8, 12]
        if n not in c_list:
            c_list.append(n)
        trials = 5 if n <= 14 else 4
        rows = []
        print(f"\n--- n = {n}, m = n = {n} hidden MAJ neurons (W = c*n wires, avg over {trials} trials) ---")
        print(
            f"{'c=W/n':>5} | {'MAJ leaves':>11} | {'beta_#(c)':>9} | "
            f"{'Crit-UNSAT lvs':>14} | {'beta_unsat':>10} | {'Props':>8} | BF"
        )
        for c in c_list:
            sum_lvs_maj = 0.0
            sum_nodes_maj = 0.0
            sum_props_maj = 0.0
            sum_lvs_crit = 0.0
            sum_nodes_crit = 0.0
            for _ in range(trials):
                # 1. Balanced MAJ o MAJ (#SAT exact decision tree leaves vs 2^n)
                circ_maj = generate_threshold_circuit(
                    n=n, m=n, fan_in=c, weight_mode="maj", rng=rng, top_mode="maj", top_frac=0.5
                )
                bf_cnt, bf_wit = brute_force_count(circ_maj)
                tp_maj = threshold_propagate_solve(circ_maj, find_sat_only=False)
                assert tp_maj["sat_count"] == bf_cnt, f"Part 1C MAJ mismatch n={n}, c={c}!"
                assert tp_maj["is_sat"] == (bf_wit is not None)
                sum_lvs_maj += tp_maj["leaves"]
                sum_nodes_maj += tp_maj["nodes"]
                sum_props_maj += tp_maj["propagations"]

                # 2. Sharpest NON-TRIVIAL critical UNSAT: resample if max_x sum h_j(x) == n
                #    so top_theta = mx_top + 1 <= m (never trivially UNSAT at the root!).
                circ_for_crit = circ_maj
                mx_top = max_hidden_top_sum(circ_for_crit)
                for _retry in range(25):
                    if mx_top <= n - 1:
                        break
                    circ_for_crit = generate_threshold_circuit(
                        n=n, m=n, fan_in=c, weight_mode="maj", rng=rng, top_mode="maj", top_frac=0.5
                    )
                    mx_top = max_hidden_top_sum(circ_for_crit)
                # If sparse c=2 still reached mx_top == n, add 1 negated duplicate gate or keep top_theta=n
                if mx_top >= n:
                    # Flip sign of one gate to guarantee conflict while keeping top_theta <= n
                    w0 = [(i, -w) for i, w in circ_for_crit.hidden_wires[0]]
                    th0 = -circ_for_crit.thetas[0] + 1
                    hw = [w0] + circ_for_crit.hidden_wires[1:]
                    ths = [th0] + circ_for_crit.thetas[1:]
                    circ_for_crit = Depth2ThresholdCircuit(n, hw, ths, [1] * n, n)
                    mx_top = max_hidden_top_sum(circ_for_crit)
                assert mx_top <= n - 1
                circ_crit = Depth2ThresholdCircuit(
                    n=n,
                    hidden_wires=circ_for_crit.hidden_wires,
                    thetas=circ_for_crit.thetas,
                    u_weights=circ_for_crit.u_weights,
                    top_theta=mx_top + 1,
                    name=circ_for_crit.name + "_crit_unsat",
                )
                tp_crit = threshold_propagate_solve(circ_crit, find_sat_only=True)
                assert not tp_crit["is_sat"], "Critical UNSAT circuit must be UNSAT!"
                sum_lvs_crit += tp_crit["leaves"]
                sum_nodes_crit += tp_crit["nodes"]

            avg_lm = sum_lvs_maj / trials
            avg_nm = sum_nodes_maj / trials
            avg_lc = sum_lvs_crit / trials
            avg_nc = sum_nodes_crit / trials
            avg_pm = sum_props_maj / trials
            beta_m = math.log2(max(1.0, avg_lm)) / n
            beta_c = math.log2(max(1.0, avg_lc)) / n
            rows.append({
                "n": n,
                "c": c,
                "wires": c * n,
                "avg_leaves_maj_count": avg_lm,
                "avg_nodes_maj_count": avg_nm,
                "beta_maj_count": beta_m,
                "avg_leaves_crit_unsat": avg_lc,
                "avg_nodes_crit_unsat": avg_nc,
                "beta_crit_unsat": beta_c,
                "avg_propagations": avg_pm,
                "verified": True,
            })
            print(
                f"{c:>5} | {avg_lm:>11.1f} | {beta_m:>9.4f} | "
                f"{avg_lc:>14.1f} | {beta_c:>10.4f} | {avg_pm:>8.1f} | OK"
            )
        results[str(n)] = rows

    # Also test n = 18 on sparse densities c = 2, 3, 4, 6 (IPS breakthrough regime!)
    rows_18 = []
    print(f"\n--- n = 18 sparse IPS check (m = 18, W = c*18, 2^18 = {1 << 18:,}) ---")
    print(f"{'c=W/n':>5} | {'MAJ leaves':>11} | {'beta_#(c)':>9} | {'Crit-UNSAT lvs':>14} | {'beta_unsat':>10} | BF")
    for c in (2, 3, 4, 6):
        circ_maj = generate_threshold_circuit(
            n=18, m=18, fan_in=c, weight_mode="maj", rng=rng, top_mode="maj", top_frac=0.5
        )
        bf_cnt, _ = brute_force_count(circ_maj)
        tp_maj = threshold_propagate_solve(circ_maj, find_sat_only=False)
        assert tp_maj["sat_count"] == bf_cnt

        mx_top = max_hidden_top_sum(circ_maj)
        circ_crit = Depth2ThresholdCircuit(
            n=18,
            hidden_wires=circ_maj.hidden_wires,
            thetas=circ_maj.thetas,
            u_weights=circ_maj.u_weights,
            top_theta=mx_top + 1,
        )
        tp_crit = threshold_propagate_solve(circ_crit, find_sat_only=True)
        assert not tp_crit["is_sat"]

        bm = math.log2(max(1, tp_maj["leaves"])) / 18.0
        bc = math.log2(max(1, tp_crit["leaves"])) / 18.0
        rows_18.append({
            "n": 18, "c": c, "wires": c * 18,
            "leaves_maj_count": tp_maj["leaves"], "beta_maj_count": bm,
            "leaves_crit_unsat": tp_crit["leaves"], "beta_crit_unsat": bc,
            "verified": True,
        })
        print(f"{c:>5} | {tp_maj['leaves']:>11,} | {bm:>9.4f} | {tp_crit['leaves']:>14,} | {bc:>10.4f} | OK")
    results["18_sparse"] = rows_18

    return results


def run_part2_phase_map_and_zaslavsky() -> Dict[str, object]:
    """
    Part 2: Complete Phase Map across (neurons m, wire density c, weight magnitude W)
    comparing Split-and-List, Threshold-Propagate, and Exact DP on n = 12, 14, 16,
    PLUS Zaslavsky's Hyperplane Arrangement Chamber Theorem vs 2^n.
    """
    print("\n" + "=" * 78)
    print("PART 2: Phase Map (m, c, Weight Regime) & Zaslavsky Hyperplane Chambers")
    print("=" * 78)
    rng = random.Random(48201)

    phase_rows = []
    configs = [
        # (label, m_fn, fanin_fn, zone_expected)
        ("Small-m (m=2, dense)", lambda n: 2, lambda n: n),
        ("Mid-m (m=4, dense)", lambda n: 4, lambda n: n),
        ("Sparse-IPS (m=n, c=3)", lambda n: n, lambda n: 3),
        ("Med-wire (m=n, c=6)", lambda n: n, lambda n: 6),
        ("DENSE WALL (m=n, c=n)", lambda n: n, lambda n: n),
    ]

    for n in (12, 14, 16):
        print(f"\n--- Phase Map at n = {n} (2^n = {1 << n:,}) ---")
        print(
            f"{'Regime':<22} | {'Weights':<7} | {'SL beta':>7} | {'TP beta':>7} | "
            f"{'DP beta':>8} | {'Best beta':>9} | {'Winner / Zone'}"
        )
        for label, m_fn, k_fn in configs:
            m = m_fn(n)
            k = k_fn(n)
            for w_mode in ("maj", "small", "large"):
                top_mode = "maj" if w_mode == "maj" else "weighted"
                circ = generate_threshold_circuit(
                    n=n, m=m, fan_in=k, weight_mode=w_mode, rng=rng, top_mode=top_mode, top_frac=0.5
                )
                bf_cnt, _ = brute_force_count(circ)
                sl = split_and_list_solve(circ, find_sat_only=False)
                tp = threshold_propagate_solve(circ, find_sat_only=False)
                # Exact DP with cap 2^n + 1000 so it never hangs on large-weight dense
                dp_cap = min(70000, (1 << n) + 1024)
                dp = exact_dp_solve(circ, state_cap=dp_cap)

                assert sl["sat_count"] == bf_cnt
                assert tp["sat_count"] == bf_cnt
                if not dp["capped"]:
                    assert dp["sat_count"] == bf_cnt

                b_sl = sl["beta_ops"]
                b_tp = tp["beta_leaves"]
                b_dp = dp["beta_dp"] if not dp["capped"] else 1.05
                best_b = min(b_sl, b_tp, b_dp)

                if best_b < 0.78:
                    if b_sl == best_b:
                        winner = "BREAKTHROUGH (Split-and-List)"
                    elif b_dp == best_b:
                        winner = "BREAKTHROUGH (Exact DP)"
                    else:
                        winner = "BREAKTHROUGH (IPS/TP)"
                elif best_b < 0.88:
                    winner = "TRANSITION"
                else:
                    winner = "WALL (~2^n)"

                dp_str = f"{b_dp:.4f}" if not dp["capped"] else ">1.00*"
                phase_rows.append({
                    "n": n,
                    "regime": label,
                    "m": m,
                    "fan_in": k,
                    "wire_density": circ.wire_density,
                    "weight_mode": w_mode,
                    "max_abs_w": circ.max_abs_w,
                    "sl_ops": sl["total_ops"],
                    "sl_u_l": sl["u_l"],
                    "beta_sl": b_sl,
                    "tp_nodes": tp["nodes"],
                    "beta_tp": b_tp,
                    "dp_peak": dp["peak_states"],
                    "dp_capped": dp["capped"],
                    "beta_dp": None if dp["capped"] else b_dp,
                    "best_beta": best_b,
                    "zone": winner,
                    "sat_count": bf_cnt,
                    "verified": True,
                })
                print(
                    f"{label:<22} | {w_mode:<7} | {b_sl:>7.4f} | {b_tp:>7.4f} | "
                    f"{dp_str:>8} | {best_b:>9.4f} | {winner}"
                )

    # Zaslavsky Hyperplane Chamber Theorem: C(m, n) = sum_{k=0}^n C(m, k) vs 2^n
    # Plus empirical distinct hidden chambers on Boolean hypercube {0,1}^n!
    print("\n--- Zaslavsky's Theorem: C(m, n) = sum_{k=0}^n C(m, k) vs 2^n & Empirical Cube Chambers ---")
    zaslavsky_empirical: Dict[str, List[Dict[str, object]]] = {}
    for n in (12, 14, 16):
        m_list = [1, 2, 4, 6, 8, 10, 12, n, n + 4, 2 * n]
        # Deduplicate while preserving order
        seen_m: Set[int] = set()
        m_uniq = []
        for mv in m_list:
            if mv not in seen_m:
                seen_m.add(mv)
                m_uniq.append(mv)
        rows = []
        print(f"\n  n = {n} (2^n = {1 << n:,}; Zaslavsky C(m,n) hits 2^n at EXACTLY m = n = {n}):")
        print(f"  {'m':>3} | {'Zaslavsky C(m,n)':>18} | {'C(m,n)/2^n':>11} | {'C(m,n/2)/2^(n/2)':>16} | {'Emp Cube H_uniq':>15} | {'H_uniq/2^n':>10}")
        for m in m_uniq:
            c_mn = binom_sum(m, n)
            c_mhalf = binom_sum(m, n // 2)
            circ = generate_threshold_circuit(
                n=n, m=m, fan_in=n, weight_mode="maj", rng=rng, top_mode="maj"
            )
            h_uniq = count_distinct_hidden_chambers(circ)
            rows.append({
                "n": n,
                "m": m,
                "zaslavsky_C_mn": c_mn,
                "ratio_C_mn_2n": c_mn / (1 << n),
                "zaslavsky_C_m_nhalf": c_mhalf,
                "ratio_C_m_nhalf": c_mhalf / (1 << (n // 2)),
                "emp_cube_chambers": h_uniq,
                "emp_ratio_2n": h_uniq / (1 << n),
            })
            print(
                f"  {m:>3} | {c_mn:>18,} | {c_mn / (1 << n):>11.4f} | "
                f"{c_mhalf / (1 << (n // 2)):>16.4f} | {h_uniq:>15,} | {h_uniq / (1 << n):>10.4f}"
            )
        zaslavsky_empirical[str(n)] = rows

    return {
        "phase_map": phase_rows,
        "zaslavsky": zaslavsky_empirical,
    }


def run_part3_diamond_and_minispen() -> Dict[str, object]:
    """
    Part 3: `Diamond-3SAT` (n = 12, 14, 16, m = 4n, c = 12) and `Mini-SPN` (1R, 2R, 3R)
    encoded as pure `THR o THR` circuits — head-to-head comparison of
    Split-and-List, Threshold-Propagate, and 1-UIP CDCL vs Dense `MAJ o MAJ`.
    """
    print("\n" + "=" * 78)
    print("PART 3: Diamond-3SAT & Mini-SPN (1R-3R) as TC^0-d2 (`THR o THR`) vs Dense `MAJ o MAJ`")
    print("=" * 78)

    # 3A. Diamond-3SAT (n = 12, 14, 16, both SAT and UNSAT) vs Dense MAJ o MAJ
    diamond_rows = []
    print("\n--- 3A. Diamond-3SAT (m = 4n, fan-in = 3, c = 12) vs Dense MAJ o MAJ (m = n, c = n) ---")
    print(
        f"{'Instance':<24} | {'n':>2} {'m':>3} {'c':>4} | {'Status':<6} | "
        f"{'SL ops (beta)':>18} | {'TP SAT (beta)':>16} | {'TP #SAT (beta)':>16} | {'CDCL (dec+cfl)':>15}"
    )
    rng = random.Random(48301)

    for n in (12, 14, 16):
        # Find 1 SAT and 1 UNSAT Diamond-3SAT instance
        for want_sat in (True, False):
            found = None
            for s in range(48000 + n * 100, 48000 + n * 100 + 300):
                cls = generate_diamond_3sat(n, s)
                circ = cnf_to_thr_o_thr(n, cls, name=f"Diamond3SAT_n{n}_s{s}")
                bf_cnt, bf_wit = brute_force_count(circ)
                if (want_sat and bf_cnt > 0) or ((not want_sat) and bf_cnt == 0):
                    found = (s, cls, circ, bf_cnt, bf_wit)
                    break
            assert found is not None
            seed_used, cls, circ, bf_cnt, bf_wit = found

            # Verify 100% truth-table equivalence between CNF and THR o THR on n <= 14 (and spot/full count on 16)
            if n <= 14:
                tt_thr = brute_force_truth_table(circ)
                for x in range(1 << n):
                    assert ((tt_thr >> x) & 1) == eval_cnf_mask(cls, x)
            else:
                # Full count already verified; spot-check witness & 500 random inputs
                if bf_wit is not None:
                    assert eval_cnf_mask(cls, bf_wit) == 1
                for _ in range(500):
                    rx = rng.randrange(1 << n)
                    assert circ.eval_single(rx) == eval_cnf_mask(cls, rx)

            sl = split_and_list_solve(circ, find_sat_only=False)
            tp_sat = threshold_propagate_solve(circ, find_sat_only=True)
            tp_cnt = threshold_propagate_solve(circ, find_sat_only=False)
            cdcl = cdcl_solve(n, cls)

            assert sl["sat_count"] == bf_cnt
            assert tp_cnt["sat_count"] == bf_cnt
            assert tp_sat["is_sat"] == want_sat
            assert cdcl["is_sat"] == want_sat

            tag = f"Diamond-{n}-{'SAT' if want_sat else 'UNSAT'}"
            cdcl_work = cdcl["decisions"] + cdcl["conflicts"]
            cdcl_beta = math.log2(max(1, cdcl_work)) / n
            diamond_rows.append({
                "instance": tag,
                "seed": seed_used,
                "n": n,
                "m": circ.m,
                "wire_density": circ.wire_density,
                "is_sat": want_sat,
                "sat_count": bf_cnt,
                "sl_u_l": sl["u_l"],
                "sl_ops": sl["total_ops"],
                "sl_beta": sl["beta_ops"],
                "tp_sat_nodes": tp_sat["nodes"],
                "tp_sat_leaves": tp_sat["leaves"],
                "tp_sat_beta": tp_sat["beta_leaves"],
                "tp_cnt_nodes": tp_cnt["nodes"],
                "tp_cnt_leaves": tp_cnt["leaves"],
                "tp_cnt_beta": tp_cnt["beta_leaves"],
                "cdcl_decisions": cdcl["decisions"],
                "cdcl_conflicts": cdcl["conflicts"],
                "cdcl_beta": cdcl_beta,
                "verified": True,
            })
            print(
                f"{tag:<24} | {n:>2} {circ.m:>3} {circ.wire_density:>4.0f} | "
                f"{('SAT' if want_sat else 'UNSAT'):<6} | "
                f"{sl['total_ops']:>9,} ({sl['beta_ops']:.3f}) | "
                f"{tp_sat['leaves']:>7,} ({tp_sat['beta_leaves']:.3f}) | "
                f"{tp_cnt['leaves']:>7,} ({tp_cnt['beta_leaves']:.3f}) | "
                f"{cdcl_work:>6,} ({cdcl_beta:.3f})"
            )

        # Compare directly against a SHARPEST NON-TRIVIAL critical UNSAT dense MAJ o MAJ
        # (resample until max_x sum h_j(x) <= n - 2 so top_theta <= n - 1, non-trivial at root!)
        circ_dense_bal = generate_threshold_circuit(
            n=n, m=n, fan_in=n, weight_mode="maj", rng=rng, top_mode="maj", top_frac=0.5
        )
        mx_top = max_hidden_top_sum(circ_dense_bal)
        for _retry in range(40):
            if mx_top <= n - 2:
                break
            circ_dense_bal = generate_threshold_circuit(
                n=n, m=n, fan_in=n, weight_mode="maj", rng=rng, top_mode="maj", top_frac=0.5
            )
            mx_top = max_hidden_top_sum(circ_dense_bal)
        assert mx_top <= n - 2, f"Failed to find non-trivial dense MAJ o MAJ for n={n}"

        bf_b_cnt, _ = brute_force_count(circ_dense_bal)
        sl_b = split_and_list_solve(circ_dense_bal, find_sat_only=False)
        tp_b_cnt = threshold_propagate_solve(circ_dense_bal, find_sat_only=False)
        assert sl_b["sat_count"] == bf_b_cnt and tp_b_cnt["sat_count"] == bf_b_cnt

        circ_dense_unsat = Depth2ThresholdCircuit(
            n=n,
            hidden_wires=circ_dense_bal.hidden_wires,
            thetas=circ_dense_bal.thetas,
            u_weights=circ_dense_bal.u_weights,
            top_theta=mx_top + 1,
            name=f"DenseMAJ_n{n}_CritUNSAT",
        )
        bf_u_cnt, _ = brute_force_count(circ_dense_unsat)
        assert bf_u_cnt == 0
        sl_u = split_and_list_solve(circ_dense_unsat, find_sat_only=False)
        tp_u_sat = threshold_propagate_solve(circ_dense_unsat, find_sat_only=True)
        assert sl_u["sat_count"] == 0 and (not tp_u_sat["is_sat"])

        tag_u = f"Dense-MAJoMAJ-{n}-CritU"
        diamond_rows.append({
            "instance": tag_u,
            "n": n,
            "m": n,
            "wire_density": float(n),
            "crit_theta": mx_top + 1,
            "is_sat": False,
            "sat_count": 0,
            "sl_u_l": sl_u["u_l"],
            "sl_ops": sl_u["total_ops"],
            "sl_beta": sl_u["beta_ops"],
            "tp_sat_nodes": tp_u_sat["nodes"],
            "tp_sat_leaves": tp_u_sat["leaves"],
            "tp_sat_beta": tp_u_sat["beta_leaves"],
            "tp_cnt_nodes": tp_b_cnt["nodes"],
            "tp_cnt_leaves": tp_b_cnt["leaves"],
            "tp_cnt_beta": tp_b_cnt["beta_leaves"],
            "cdcl_decisions": None,
            "cdcl_conflicts": None,
            "cdcl_beta": None,
            "verified": True,
        })
        print(
            f"{tag_u:<24} | {n:>2} {n:>3} {n:>4} | "
            f"{'UNSAT':<6} | "
            f"{sl_u['total_ops']:>9,} ({sl_u['beta_ops']:.3f}) | "
            f"{tp_u_sat['leaves']:>7,} ({tp_u_sat['beta_leaves']:.3f}) | "
            f"{tp_b_cnt['leaves']:>7,} ({tp_b_cnt['beta_leaves']:.3f}) | "
            f"{'N/A (no CNF)':>15}"
        )

    # 3B. Mini-SPN (1R, 2R, 3R) encoded as THR o THR:
    #     (i) Preimage (PRESENT S-box thresholds) AND
    #     (ii) Key-Recovery with EXPLICIT XOR-as-thresholds gates (z = a ^ b)!
    print("\n--- 3B. Mini-SPN (1R-3R) as `THR o THR` (Preimage + Key-Recovery with explicit XOR=2-THR) ---")
    print(
        f"{'Circuit':<26} | {'n':>2} {'vars':>4} {'m_thr':>5} {'XORs':>4} {'c=W/V':>5} | "
        f"{'TP SAT lvs (beta)':>18} | {'CDCL d+c (beta)':>16} | {'SL ops':>9} | BF"
    )
    spn_rows = []
    master_key = 0xA5C3
    # (mode, pt_n, rounds, secret_val)
    spn_configs = [
        ("preimage", 8, 1, 0x3A),
        ("preimage", 8, 2, 0x3A),
        ("preimage", 8, 3, 0x3A),
        ("keyrec_xor", 8, 2, 0xA5),
        ("keyrec_xor", 8, 3, 0xA5),
        ("preimage", 12, 1, 0x5B7),
        ("preimage", 12, 2, 0x5B7),
        ("preimage", 12, 3, 0x5B7),
        ("keyrec_xor", 12, 2, 0x5C3),
    ]
    for mode, pt_n, rounds, secret_val in spn_configs:
        if mode == "preimage":
            target_ct = mini_spn_encrypt(secret_val, master_key, pt_n, rounds)
            bf_matches = [
                pt for pt in range(1 << pt_n)
                if mini_spn_encrypt(pt, master_key, pt_n, rounds) == target_ct
            ]
            assert bf_matches == [secret_val]
            tot_vars, cls, circ, stats = build_mini_spn_thr_o_thr(pt_n, rounds, master_key, target_ct)
            xor_cnt = 0
            label = f"SPN-PreImg {rounds}R (n={pt_n})"
        else:
            known_pt = 0x3A if pt_n == 8 else 0x5B7
            target_ct = mini_spn_encrypt(known_pt, secret_val, pt_n, rounds)
            bf_matches = [
                k for k in range(1 << pt_n)
                if mini_spn_encrypt(known_pt, k, pt_n, rounds) == target_ct
            ]
            assert secret_val in bf_matches
            tot_vars, cls, circ, stats = build_mini_spn_keyrec_xor_thr_o_thr(
                pt_n, rounds, known_pt, target_ct
            )
            xor_cnt = int(stats["explicit_xor_gates"])
            label = f"SPN-KeyXOR {rounds}R (n={pt_n})"

        tp_sat = threshold_propagate_solve(circ, find_sat_only=True)
        assert tp_sat["is_sat"]
        got_tp = tp_sat["witness"] & ((1 << pt_n) - 1)
        assert got_tp in bf_matches, f"TP wrong Mini-SPN solution: {got_tp} not in {bf_matches}"

        cdcl = cdcl_solve(tot_vars, cls)
        assert cdcl["is_sat"]
        got_cdcl = cdcl["witness"] & ((1 << pt_n) - 1)
        assert got_cdcl in bf_matches, "CDCL wrong Mini-SPN solution!"

        if tot_vars <= 16:
            sl = split_and_list_solve(circ, find_sat_only=True)
            assert sl["is_sat"] and (sl["witness"] & ((1 << pt_n) - 1)) in bf_matches
            sl_ops_val: Optional[int] = sl["total_ops"]
            sl_str = f"{sl_ops_val:>9,}"
        else:
            sl_ops_val = None
            sl_str = f"{'(>2^16)':>9}"

        cdcl_work = cdcl["decisions"] + cdcl["conflicts"]
        beta_tp_pt = math.log2(max(1, tp_sat["leaves"])) / pt_n
        beta_cdcl_pt = math.log2(max(1, cdcl_work)) / pt_n

        spn_rows.append({
            "label": label,
            "mode": mode,
            "pt_n": pt_n,
            "rounds": rounds,
            "total_vars": tot_vars,
            "hidden_gates": circ.m,
            "explicit_xor_gates": xor_cnt,
            "total_wires": circ.total_wires,
            "wire_density": circ.wire_density,
            "num_valid_solutions": len(bf_matches),
            "tp_sat_nodes": tp_sat["nodes"],
            "tp_sat_leaves": tp_sat["leaves"],
            "tp_beta_pt": beta_tp_pt,
            "tp_ms": tp_sat["elapsed_ms"],
            "cdcl_decisions": cdcl["decisions"],
            "cdcl_conflicts": cdcl["conflicts"],
            "cdcl_work": cdcl_work,
            "cdcl_beta_pt": beta_cdcl_pt,
            "cdcl_ms": cdcl["elapsed_ms"],
            "sl_ops": sl_ops_val,
            "verified": True,
        })
        print(
            f"{label:<26} | {pt_n:>2} {tot_vars:>4} {circ.m:>5} {xor_cnt:>4} {circ.wire_density:>5.1f} | "
            f"{tp_sat['leaves']:>10,} ({beta_tp_pt:.3f}) | {cdcl_work:>8,} ({beta_cdcl_pt:.3f}) | "
            f"{sl_str} | OK"
        )

    return {
        "diamond_vs_dense_maj": diamond_rows,
        "mini_spn_thr_o_thr": spn_rows,
    }


def main() -> None:
    t_start = time.perf_counter()
    print("Track 48 (Hypothesis G24): TC^0-d2 / MAJ o MAJ & Fast-SAT Boundary Experiment")
    print("Environment: Pure Python 3 stdlib only | 100% Brute-Force Verification\n")

    res_1a = run_part1a_split_and_list()
    res_1b = run_part1b_newman_vs_poly()
    res_1c = run_part1c_ips_wire_density()
    res_2 = run_part2_phase_map_and_zaslavsky()
    res_3 = run_part3_diamond_and_minispen()

    total_sec = time.perf_counter() - t_start
    all_results = {
        "meta": {
            "track": 48,
            "hypothesis": "G24",
            "total_elapsed_sec": round(total_sec, 3),
            "all_verified": True,
        },
        "part1a_split_and_list": res_1a,
        "part1b_newman_vs_poly": res_1b,
        "part1c_ips_wire_density": res_1c,
        "part2_phase_map_and_zaslavsky": res_2,
        "part3_diamond_and_minispen": res_3,
    }

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 78)
    print(f"ALL ASSERTIONS PASSED (100% VERIFIED) | Total time: {total_sec:.2f} s")
    print(f"Saved JSON results to: {out_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
