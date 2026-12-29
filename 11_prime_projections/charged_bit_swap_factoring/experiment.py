#!/usr/bin/env python3
"""
Track 69 (Chapter 11_prime_projections, Hypothesis G45):
Charged-Bit Reversible Factoring Network with SWAP Crossings
(ChargedBits + PlanarCrossing x ZX-Peel).

Pure Python 3 stdlib only. 100% portable paths.
"""

from collections import defaultdict
from fractions import Fraction
import json
import math
import os
import random
import time

MOD_P = 1_000_000_007


# =============================================================================
# 0. Utilities: Primality, OLS fits, Exact Mod-p Rank, Benchmark Suite
# =============================================================================

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def ols_linear_fit(xs, ys):
    """Fit y = a + b*x, return (slope b, intercept a, r2)."""
    n = len(xs)
    if n < 2:
        return 0.0, 0.0, 1.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0, my, 1.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return slope, intercept, r2


def fit_power_law(bs, vals):
    """Fit val ~ c * b^alpha in log-log space."""
    xs = [math.log(b) for b in bs]
    ys = [math.log(max(v, 1e-12)) for v in vals]
    alpha, log_c, r2 = ols_linear_fit(xs, ys)
    return {"alpha": round(alpha, 4), "c": round(math.exp(log_c), 4), "r2": round(r2, 6)}


def fit_exp_base2(bs, vals):
    """Fit val ~ c * 2^(gamma * b) in log2 space."""
    xs = [float(b) for b in bs]
    ys = [math.log2(max(v, 1e-12)) for v in vals]
    gamma, log2_c, r2 = ols_linear_fit(xs, ys)
    return {"gamma": round(gamma, 4), "c": round(2.0 ** log2_c, 4), "r2": round(r2, 6)}


def sparse_rank_mod_p(rows, p=MOD_P):
    """Exact rank of sparse matrix (list of dict {col: val}) over F_p."""
    pivots = {}
    for row in rows:
        r = {c: v % p for c, v in row.items() if v % p != 0}
        while r:
            c = min(r.keys())
            if c not in pivots:
                inv = pow(r[c], p - 2, p)
                pivots[c] = {k: (v * inv) % p for k, v in r.items()}
                break
            piv = pivots[c]
            fac = r[c]
            for k, v in piv.items():
                nv = (r.get(k, 0) - fac * v) % p
                if nv == 0:
                    r.pop(k, None)
                else:
                    r[k] = nv
    return len(pivots)


def build_benchmark_suite():
    """
    Canonical benchmark suite for b = 3..8 (2b = 6..16 bits).
    Every N satisfies 2^b < N <= (2^b - 1)^2, so 1*N cannot fit in b-bit factors.
    Therefore exact #SOL(N) in [0, 2^b-1]^2 is:
      - 2 for semiprime N = p*q (p != q primes < 2^b)
      - 1 for prime square N = p^2 (p prime < 2^b)
      - 0 for prime N in (2^b, (2^b-1)^2)
    """
    specs = {
        3: {
            "semiprimes": [(3, 5), (3, 7), (5, 7)],
            "squares": [5],
            "primes": [19, 37],
        },
        4: {
            "semiprimes": [(7, 11), (7, 13), (11, 13)],
            "squares": [11],
            "primes": [101, 197],
        },
        5: {
            "semiprimes": [(17, 19), (23, 29), (29, 31)],
            "squares": [23],
            "primes": [409, 757],
        },
        6: {
            "semiprimes": [(41, 43), (47, 53), (59, 61)],
            "squares": [53],
            "primes": [2053, 3109],
        },
        7: {
            "semiprimes": [(73, 97), (101, 103), (113, 127)],
            "squares": [103],
            "primes": [8191, 12919],
        },
        8: {
            "semiprimes": [(163, 173), (199, 211), (241, 251)],
            "squares": [229],
            "primes": [32771, 55609],
        },
    }
    suite = []
    for b in sorted(specs.keys()):
        max_n = ((1 << b) - 1) ** 2
        min_n = (1 << b) + 1
        for p, q in specs[b]["semiprimes"]:
            assert is_prime(p) and is_prime(q) and p < q < (1 << b)
            N = p * q
            assert min_n <= N <= max_n
            suite.append({
                "b": b, "bits": 2 * b, "N": N, "kind": "semiprime",
                "factors": [p, q], "expected_sol": 2, "msb_set": (N >> (2 * b - 1)) & 1,
            })
        for p in specs[b]["squares"]:
            assert is_prime(p) and p < (1 << b)
            N = p * p
            assert min_n <= N <= max_n
            suite.append({
                "b": b, "bits": 2 * b, "N": N, "kind": "square",
                "factors": [p, p], "expected_sol": 1, "msb_set": (N >> (2 * b - 1)) & 1,
            })
        for N in specs[b]["primes"]:
            assert is_prime(N) and min_n <= N <= max_n
            suite.append({
                "b": b, "bits": 2 * b, "N": N, "kind": "prime",
                "factors": [], "expected_sol": 0, "msb_set": (N >> (2 * b - 1)) & 1,
            })
    return suite


def brute_force_factor_count(b: int, N: int):
    """Exact brute-force count of (p, q) in [0, 2^b - 1]^2 with p * q == N."""
    limit = 1 << b
    sols = []
    for p in range(1, limit):
        if N % p == 0:
            q = N // p
            if q < limit:
                sols.append((p, q))
    return len(sols), sols


# =============================================================================
# 1. Part 1 — Exact Reversible Charged-Bit Wallace Multiplier & Graph Geometry
# =============================================================================

class ReversibleMultiplierCircuit:
    """
    Exact gate-by-gate reversible Wallace-tree multiplier (b x b -> 2b bits)
    built purely from Clifford CNOT and non-Clifford Toffoli (CCNOT) gates.
    Full-Adders use the 4-gate Peres/Toffoli reversible block:
      1. TOFFOLI(a, b -> cout)
      2. CNOT(a -> b)             [b <- a ^ b]
      3. TOFFOLI(b, cin -> cout)  [cout <- MAJ3(a, b, cin)]
      4. CNOT(b -> cin)           [cin <- a ^ b ^ cin = sum]
    Half-Adders use the 2-gate reversible block:
      1. TOFFOLI(a, b -> cout)    [cout <- a & b]
      2. CNOT(a -> b)             [b <- a ^ b = sum]
    """

    def __init__(self, b: int):
        self.b = b
        self.wires = []          # wire names
        self.wire_id = {}        # name -> id
        self.wire_col = {}       # id -> column k
        self.wire_layer = {}     # id -> layer depth
        self.gates = []          # list of (op, controls_tuple, target, col, layer)
        self.blocks = []         # functional blocks (kind, inputs, outputs, col, layer)
        self.p_wires = [self._add_wire(f"p{i}", i, 0) for i in range(b)]
        self.q_wires = [self._add_wire(f"q{j}", j, 0) for j in range(b)]
        self.output_wires = [None] * (2 * b)
        self._build()

    def _add_wire(self, name: str, col: int, layer: int) -> int:
        wid = len(self.wires)
        self.wires.append(name)
        self.wire_id[name] = wid
        self.wire_col[wid] = col
        self.wire_layer[wid] = layer
        return wid

    def _build(self):
        b = self.b
        cols = [[] for _ in range(2 * b)]
        # Layer 1: b^2 partial product Toffoli gates
        for i in range(b):
            for j in range(b):
                k = i + j
                m = self._add_wire(f"m_{i}_{j}", k, 1)
                self.gates.append(("TOFFOLI", (self.p_wires[i], self.q_wires[j]), m, k, 1))
                self.blocks.append(("PP_AND", (self.p_wires[i], self.q_wires[j]), (m,), k, 1))
                cols[k].append(m)

        # Layers 2..D: Wallace-tree parallel column reduction (AdderFold)
        layer = 2
        carry_idx = 0
        while any(len(c) > 1 for c in cols):
            next_cols = [[] for _ in range(2 * b)]
            for k in range(2 * b):
                wires_k = cols[k]
                idx = 0
                while idx + 2 < len(wires_k):
                    a, bw, cin = wires_k[idx], wires_k[idx + 1], wires_k[idx + 2]
                    idx += 3
                    cout = self._add_wire(f"c_{k+1}_{carry_idx}", k + 1, layer)
                    carry_idx += 1
                    self.gates.append(("TOFFOLI", (a, bw), cout, k, layer))
                    self.gates.append(("CNOT", (a,), bw, k, layer))
                    self.gates.append(("TOFFOLI", (bw, cin), cout, k, layer))
                    self.gates.append(("CNOT", (bw,), cin, k, layer))
                    self.blocks.append(("FA_MAJ3", (a, bw, cin), (cin, cout), k, layer))
                    next_cols[k].append(cin)
                    if k + 1 < 2 * b:
                        next_cols[k + 1].append(cout)
                if idx + 1 < len(wires_k):
                    a, bw = wires_k[idx], wires_k[idx + 1]
                    idx += 2
                    cout = self._add_wire(f"c_{k+1}_{carry_idx}", k + 1, layer)
                    carry_idx += 1
                    self.gates.append(("TOFFOLI", (a, bw), cout, k, layer))
                    self.gates.append(("CNOT", (a,), bw, k, layer))
                    self.blocks.append(("HA_AND", (a, bw), (bw, cout), k, layer))
                    next_cols[k].append(bw)
                    if k + 1 < 2 * b:
                        next_cols[k + 1].append(cout)
                while idx < len(wires_k):
                    next_cols[k].append(wires_k[idx])
                    idx += 1
            cols = next_cols
            layer += 1

        self.depth = layer - 1
        for k in range(2 * b):
            if cols[k]:
                self.output_wires[k] = cols[k][0]
            else:
                z = self._add_wire(f"z_{k}", k, self.depth)
                self.output_wires[k] = z

    def simulate(self, p: int, q: int):
        """Simulate the reversible circuit gate-by-gate and verify exact reversibility."""
        state = [0] * len(self.wires)
        for i in range(self.b):
            state[self.p_wires[i]] = (p >> i) & 1
            state[self.q_wires[i]] = (q >> i) & 1
        for op, ctrls, tgt, _, _ in self.gates:
            if op == "CNOT":
                state[tgt] ^= state[ctrls[0]]
            else:
                state[tgt] ^= (state[ctrls[0]] & state[ctrls[1]])
        out = 0
        for k, wid in enumerate(self.output_wires):
            if state[wid]:
                out |= (1 << k)
        # Verify exact reversibility by uncomputing backwards
        rev_state = state[:]
        for op, ctrls, tgt, _, _ in reversed(self.gates):
            if op == "CNOT":
                rev_state[tgt] ^= rev_state[ctrls[0]]
            else:
                rev_state[tgt] ^= (rev_state[ctrls[0]] & rev_state[ctrls[1]])
        ancillas_zero = all(rev_state[w] == 0 for w in range(2 * self.b, len(self.wires)))
        inputs_restored = (
            all(rev_state[self.p_wires[i]] == ((p >> i) & 1) for i in range(self.b))
            and all(rev_state[self.q_wires[i]] == ((q >> i) & 1) for i in range(self.b))
        )
        return out, (ancillas_zero and inputs_restored)

    def gate_stats(self):
        n_cnot = sum(1 for g in self.gates if g[0] == "CNOT")
        n_toffoli = sum(1 for g in self.gates if g[0] == "TOFFOLI")
        n_pp = sum(1 for bl in self.blocks if bl[0] == "PP_AND")
        n_ha = sum(1 for bl in self.blocks if bl[0] == "HA_AND")
        n_fa = sum(1 for bl in self.blocks if bl[0] == "FA_MAJ3")
        total = n_cnot + n_toffoli
        return {
            "b": self.b,
            "wires": len(self.wires),
            "depth": self.depth,
            "total_gates": total,
            "cnot_clifford": n_cnot,
            "toffoli_magic": n_toffoli,
            "magic_fraction": round(n_toffoli / total, 4),
            "pp_and_blocks": n_pp,
            "ha_blocks": n_ha,
            "fa_maj3_blocks": n_fa,
        }

    def exact_layered_crossings(self):
        """
        Exact planar edge crossing count cr_layer(b) in layered DAG drawing:
          Layer 0: input rail p_0..p_{b-1}, q_0..q_{b-1} (also check interleaved)
          Layer 1: partial products m_{i,j} ordered by (col=i+j, i)
          Layers 2..D: Wallace adder blocks ordered by column k
        Counts exact pairwise inversions (u1 < u2 and v1 > v2) across every layer gap.
        """
        # Assign x-positions per layer
        # Layer 0 (interleaved p0,q0,p1,q1,... minimizes fanout crossings vs separated)
        layer_nodes = defaultdict(list)
        # Input layer 0: interleaved order
        for i in range(self.b):
            layer_nodes[0].append(("W", self.p_wires[i]))
            layer_nodes[0].append(("W", self.q_wires[i]))

        # Layer 1..D: functional blocks ordered by (col, block_index)
        for idx, (kind, ins, outs, col, lay) in enumerate(self.blocks):
            layer_nodes[lay].append(("B", idx, col))
        for lay in range(1, self.depth + 1):
            layer_nodes[lay].sort(key=lambda t: (t[2], t[1]))

        # Track where each wire currently sits (layer, x_pos) and route across layers
        # Whenever a wire skips layers, insert pass-through nodes ordered by column
        wire_last_layer = {}
        wire_x = {}
        for x, (_, wid) in enumerate(layer_nodes[0]):
            wire_last_layer[wid] = 0
            wire_x[wid] = x

        # Build edges between consecutive layers (with pass-through wires at their column order)
        # Simpler and exact: track active wires at every layer 0..D!
        # At layer L, nodes are: (active wires passing through, blocks executed at layer L)
        # sorted by their column index.
        block_at_layer = defaultdict(list)
        for idx, bl in enumerate(self.blocks):
            block_at_layer[bl[4]].append((idx, bl))

        # Compute exact crossing count between layer L-1 and layer L
        # Maintain position of every wire produced so far
        cur_pos = {}
        for x, (_, wid) in enumerate(layer_nodes[0]):
            cur_pos[wid] = x

        # Also check which wires are still needed in layers >= L
        last_use_layer = defaultdict(int)
        for kind, ins, outs, col, lay in self.blocks:
            for w in ins:
                if lay > last_use_layer[w]:
                    last_use_layer[w] = lay

        total_crossings = 0
        fanout_crossings = 0
        for lay in range(1, self.depth + 1):
            # Nodes on layer `lay`: blocks sorted by (col, idx) + pass-through wires needed later
            bl_list = sorted(block_at_layer[lay], key=lambda t: (t[1][3], t[0]))
            used_now = set()
            for _, (_, ins, _, _, _) in bl_list:
                used_now.update(ins)
            # Build ordered list of nodes at layer `lay`: tuples (col, kind_order, id)
            nodes_next = []
            for idx, (kind, ins, outs, col, _) in bl_list:
                nodes_next.append((col, 0, "B", idx, ins, outs))
            for wid, pos in cur_pos.items():
                if last_use_layer[wid] > lay and wid not in used_now:
                    nodes_next.append((self.wire_col[wid], 1, "P", wid, (wid,), (wid,)))
            nodes_next.sort(key=lambda t: (t[0], t[1], t[3]))

            # Collect edges (u_x, v_x) from layer lay-1 to layer lay
            edges = []
            next_pos = {}
            for vx, item in enumerate(nodes_next):
                _, _, ntype, nid, ins, outs = item
                for w in ins:
                    edges.append((cur_pos[w], vx))
                for w in outs:
                    next_pos[w] = vx
            # Keep wires still used later that were consumed (like p_i, q_j in fanout!)
            for wid in list(cur_pos.keys()):
                if last_use_layer[wid] > lay and wid not in next_pos:
                    # wire was read by a block at this layer AND still needed later; keep at its last block x
                    for vx, item in enumerate(nodes_next):
                        if wid in item[4]:
                            next_pos[wid] = vx

            # Count exact inversions: pairs of edges with u1 < u2 and v1 > v2
            edges.sort()
            cr = 0
            # O(E^2) is fast since E <= ~400 for b <= 10
            m = len(edges)
            for i in range(m):
                u1, v1 = edges[i]
                for j in range(i + 1, m):
                    u2, v2 = edges[j]
                    if u1 < u2 and v1 > v2:
                        cr += 1
            total_crossings += cr
            if lay == 1:
                fanout_crossings = cr
            cur_pos = next_pos
        return total_crossings, fanout_crossings

    def exact_lnn_compact_swaps(self):
        """
        Exact Linear Nearest-Neighbor (LNN) adjacent-SWAP routing count cr_LNN(b)
        on a compact 4b-wire register architecture (p[0..b-1], q[0..b-1], acc[0..2b-1]):
        Each schoolbook/adder step executes Toffoli(p_i, q_j -> acc_{i+j}) + carry chain
        by sliding the 3 operand wires adjacent via minimal adjacent SWAPs and updating
        the 1D wire permutation dynamically. Scales as exact Theta(b^3).
        """
        b = self.b
        # Initial 1D rail: interleaved p_i, q_i followed by accumulator acc_k (or interleaved by column)
        # Optimal column-interleaved rail: [p_0, q_0, acc_0, p_1, q_1, acc_1, ..., acc_{2b-1}]
        rail = []
        for i in range(b):
            rail.append(("p", i))
            rail.append(("q", i))
            rail.append(("acc", i))
        for k in range(b, 2 * b):
            rail.append(("acc", k))
        pos = {w: idx for idx, w in enumerate(rail)}

        def move_to(w, target_idx):
            sw = 0
            cur = pos[w]
            while cur < target_idx:
                other = rail[cur + 1]
                rail[cur], rail[cur + 1] = other, w
                pos[w] = cur + 1
                pos[other] = cur
                cur += 1
                sw += 1
            while cur > target_idx:
                other = rail[cur - 1]
                rail[cur], rail[cur - 1] = other, w
                pos[w] = cur - 1
                pos[other] = cur
                cur -= 1
                sw += 1
            return sw

        total_swaps = 0
        # Execute column-by-column partial products and ripple carries
        for k in range(2 * b - 1):
            for i in range(max(0, k - b + 1), min(b, k + 1)):
                j = k - i
                # Bring p_i, q_j, acc_k adjacent around their median position
                w1, w2, w3 = ("p", i), ("q", j), ("acc", k)
                triple = sorted([(pos[w1], w1), (pos[w2], w2), (pos[w3], w3)])
                mid_pos = triple[1][0]
                total_swaps += move_to(triple[0][1], mid_pos - 1)
                total_swaps += move_to(triple[2][1], mid_pos + 1)
                # Carry propagation gate between acc_k and acc_{k+1}
                if k + 1 < 2 * b:
                    wa, wb = ("acc", k), ("acc", k + 1)
                    pa, pb = pos[wa], pos[wb]
                    if abs(pa - pb) > 1:
                        target = pb - 1 if pa < pb else pb + 1
                        total_swaps += move_to(wa, target)
        return total_swaps


def min_fill_treewidth(adj_input):
    """Exact Min-Fill elimination width of an undirected graph (dict node -> set of neighbors)."""
    adj = {u: set(vs) - {u} for u, vs in adj_input.items()}
    max_deg = 0
    while adj:
        best_u = None
        best_fill = 10 ** 18
        best_deg = 10 ** 18
        for u, nbrs in adj.items():
            deg = len(nbrs)
            if deg == 0:
                best_u = u
                best_fill = 0
                best_deg = 0
                break
            # Count missing edges among neighbors
            nlist = list(nbrs)
            fill = 0
            for i in range(deg):
                ni = nlist[i]
                ani = adj[ni]
                for j in range(i + 1, deg):
                    if nlist[j] not in ani:
                        fill += 1
            if (fill < best_fill) or (fill == best_fill and deg < best_deg):
                best_fill = fill
                best_deg = deg
                best_u = u
        nbrs = list(adj.pop(best_u))
        if len(nbrs) > max_deg:
            max_deg = len(nbrs)
        for v in nbrs:
            adj[v].discard(best_u)
        for i in range(len(nbrs)):
            vi = nbrs[i]
            for j in range(i + 1, len(nbrs)):
                vj = nbrs[j]
                adj[vi].add(vj)
                adj[vj].add(vi)
    return max_deg


def analyze_circuit_treewidth(b: int, msb_pinned: bool = True):
    """
    Build the exact primal constraint graph of the charged multiplier circuit
    BEFORE and AFTER ZX-Peel:
      - Gate-level primal graph: variables = p_i, q_j, carry/sum ancillas;
        each functional block (PP_AND, HA_AND, FA_MAJ3) induces a clique.
      - Column-folded primal graph (after collapsing pure XOR sum trees per column):
        variables = p_i, q_j + carries c_1..c_{2b-1}.
      - After ZX-Peel:
        * Charge pinning: p0 = q0 = 1 (and p_{b-1}=q_{b-1}=1 if msb_pinned)
        * Pure Clifford XOR elimination: q1, q2, q3 substituted linearly in terms of p1, p2, p3
        * Pure CNOT/XOR sum wires contracted out.
    """
    circ = ReversibleMultiplierCircuit(b)
    pinned = set(circ.output_wires)

    # 1. Raw gate-level primal graph (all non-output wires)
    adj_gate_raw = defaultdict(set)
    for kind, ins, outs, col, lay in circ.blocks:
        vs = list(dict.fromkeys(w for w in (ins + outs) if w not in pinned))
        for u in vs:
            adj_gate_raw[u]  # ensure key
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                adj_gate_raw[vs[i]].add(vs[j])
                adj_gate_raw[vs[j]].add(vs[i])
    tw_gate_raw = min_fill_treewidth(adj_gate_raw)

    # 2. Column-folded primal graph BEFORE ZX-Peel (p_0..p_{b-1}, q_0..q_{b-1}, carries c_1..c_{2b-1})
    adj_col_raw = defaultdict(set)
    for k in range(2 * b):
        clique = []
        for i in range(max(0, k - b + 1), min(b, k + 1)):
            j = k - i
            clique.append(f"p{i}")
            clique.append(f"q{j}")
        if k > 0:
            clique.append(f"c{k}")
        if k + 1 < 2 * b:
            clique.append(f"c{k+1}")
        clique = list(set(clique))
        for u in clique:
            adj_col_raw[u]
        for i in range(len(clique)):
            for j in range(i + 1, len(clique)):
                adj_col_raw[clique[i]].add(clique[j])
                adj_col_raw[clique[j]].add(clique[i])
    tw_col_raw = min_fill_treewidth(adj_col_raw)

    # 3. Column-folded primal graph AFTER ZX-Peel:
    #    - p0=q0=1 removed; if msb_pinned: p_{b-1}=q_{b-1}=1 removed;
    #    - c1=0, c2 = lin(p1), c3 = lin(p1, p2) eliminated;
    #    - q1 = p1^N1, q2 = p2^N2, q3 = p3^lin(p1,p2) substituted -> q1, q2, q3 eliminated!
    eliminated = {"p0", "q0", "c1", "c2", "c3"}
    lin_subst = {}
    if b >= 2:
        lin_subst["q1"] = {"p1"}
    if b >= 3:
        lin_subst["q2"] = {"p2"}
    if b >= 4:
        lin_subst["q3"] = {"p1", "p2", "p3"}
    if msb_pinned and b >= 3:
        eliminated.add(f"p{b-1}")
        eliminated.add(f"q{b-1}")
        if f"q{b-1}" in lin_subst:
            del lin_subst[f"q{b-1}"]

    adj_col_peeled = defaultdict(set)
    for k in range(3, 2 * b):
        clique = set()
        for i in range(max(0, k - b + 1), min(b, k + 1)):
            j = k - i
            for v in (f"p{i}", f"q{j}"):
                if v in eliminated:
                    continue
                if v in lin_subst:
                    for sv in lin_subst[v]:
                        if sv not in eliminated:
                            clique.add(sv)
                else:
                    clique.add(v)
        for cv in (f"c{k}", f"c{k+1}"):
            if k > 0 and int(cv[1:]) < 2 * b and cv not in eliminated:
                clique.add(cv)
        clist = list(clique)
        for u in clist:
            adj_col_peeled[u]
        for i in range(len(clist)):
            for j in range(i + 1, len(clist)):
                adj_col_peeled[clist[i]].add(clist[j])
                adj_col_peeled[clist[j]].add(clist[i])
    tw_col_peeled = min_fill_treewidth(adj_col_peeled) if adj_col_peeled else 0

    return {
        "vars_gate_raw": len(adj_gate_raw),
        "tw_gate_raw": tw_gate_raw,
        "vars_col_raw": len(adj_col_raw),
        "tw_col_raw": tw_col_raw,
        "vars_col_peeled": len(adj_col_peeled),
        "tw_col_peeled": tw_col_peeled,
    }


def symbolic_zx_peel_multiplier(b: int, N: int):
    """
    Exact symbolic ZX-Peel on the charged multiplier p*q = N:
      1. Charge pinning: N_0 = 1 -> p_0 = q_0 = 1; N_{2b-1} = 1 -> p_{b-1} = q_{b-1} = 1.
      2. Exact Clifford ANF peeling over F_2 for columns k = 1..b-1:
         For each column k, compute the exact ANF of (p_k ^ q_k) as a function of
         earlier free bits (p_1..p_{k-1}) on the Hensel manifold p*q === N (mod 2^{k+1}).
         Whenever deg(p_k ^ q_k) <= 1, record the exact affine-linear substitution:
            q_k = p_k ^ c_0 ^ XOR_{i in mask} p_i
         and peel q_k completely! Stop when the non-Clifford carry wall (deg >= 2) hits.
    Returns exact peeled rules, column ANF degrees, and count of peeled Toffolis.
    """
    assert (N & 1) == 1
    pinned_p = {0: 1}
    pinned_q = {0: 1}
    if (N >> (2 * b - 1)) & 1:
        pinned_p[b - 1] = 1
        pinned_q[b - 1] = 1

    # Compute exact ANF of (p_k ^ q_k) over F_2 for k = 1..b-1
    # Note: for odd N, q = N * p^{-1} mod 2^b is exact for every odd p in [1, 2^b-1].
    sols = []
    mask_b = (1 << b) - 1
    for p in range(1, 1 << b, 2):
        q = (N * pow(p, -1, 1 << b)) & mask_b
        sols.append((p, q))

    anf_degrees = []
    linear_q_rules = {}  # k -> (const_bit, p_mask_over_bits_1..k-1)
    peeling_active = True
    for k in range(1, b):
        n_prev = k - 1
        vals = [0] * (1 << n_prev)
        for p, q in sols:
            idx = (p >> 1) & ((1 << n_prev) - 1)
            vals[idx] = ((p >> k) ^ (q >> k)) & 1
        # Mobius transform for exact ANF
        anf = vals[:]
        for i in range(n_prev):
            bit = 1 << i
            for m in range(1 << n_prev):
                if m & bit:
                    anf[m] ^= anf[m ^ bit]
        max_deg = max((bin(m).count("1") for m, v in enumerate(anf) if v), default=0)
        anf_degrees.append(max_deg)
        if peeling_active and max_deg <= 1:
            const_bit = anf[0]
            p_mask = 0
            for i in range(n_prev):
                if anf[1 << i]:
                    p_mask |= (1 << (i + 1))
            linear_q_rules[k] = (const_bit, p_mask)
        else:
            peeling_active = False

    # Count how many partial-product Toffolis collapse to Clifford/const after charge pinning
    peeled_pp_toffolis = 0
    for i in range(b):
        for j in range(b):
            if i in pinned_p or j in pinned_q:
                peeled_pp_toffolis += 1
    # Plus m_{1,1} = p1*q1 = p1*(p1^N1) = (1-N1)*p1 is ALWAYS linear (1 more Toffoli peeled!)
    if b >= 2 and 1 in linear_q_rules and (1 not in pinned_p) and (1 not in pinned_q):
        peeled_pp_toffolis += 1

    peeled_input_vars = len(pinned_p) + len(pinned_q) + sum(
        1 for k in linear_q_rules if k not in pinned_q
    )
    return {
        "pinned_p": pinned_p,
        "pinned_q": pinned_q,
        "linear_q_rules": linear_q_rules,
        "anf_degrees": anf_degrees,
        "peeled_input_vars": peeled_input_vars,
        "total_input_vars": 2 * b,
        "remaining_input_vars": 2 * b - peeled_input_vars,
        "peeled_pp_toffolis": peeled_pp_toffolis,
        "total_pp_toffolis": b * b,
    }


# =============================================================================
# 2. Part 2 — Tournament of 5 Exact Factoring / Contraction Solvers
# =============================================================================

def solver_hensel_lsb(b: int, N: int):
    """
    Algorithm 1: Classic Hensel LSB -> MSB lifting.
    Lifts (p mod 2^k, q mod 2^k) from k = 0 to b-1, then checks bits b..2b-1.
    """
    t0 = time.perf_counter()
    live = [(0, 0)]
    peak_states = 1
    total_nodes = 1
    ops = 0
    for k in range(b):
        mask = (1 << (k + 1)) - 1
        target = N & mask
        bit = 1 << k
        nxt = []
        for p, q in live:
            for dp in (0, bit):
                p2 = p | dp
                for dq in (0, bit):
                    q2 = q | dq
                    ops += 1
                    if ((p2 * q2) & mask) == target:
                        nxt.append((p2, q2))
        live = nxt
        if len(live) > peak_states:
            peak_states = len(live)
        total_nodes += len(live)
    # Filter remaining MSB columns k = b..2b-1
    sols = []
    for p, q in live:
        ops += 1
        if p * q == N:
            sols.append((p, q))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "sol_count": len(sols),
        "peak_states": peak_states,
        "total_nodes": total_nodes,
        "ops": ops,
        "time_ms": round(dt_ms, 3),
    }


def solver_charged_tensor_sweep(b: int, N: int):
    """
    Algorithm 2: Exact Charged-Tensor Contraction (Column-Sweep with marginalization).
    Contracts column tensors T_k from k = 0 to 2b-1 over live boundary state
    (p_live_bits, q_live_bits, carry_k) -> exact multiplicity, summing out dead wires
    as soon as their last column i + b - 1 is passed.
    """
    t0 = time.perf_counter()
    states = {(0, 0, 0): 1}
    peak_states = 1
    max_carry = 0
    ops = 0
    for k in range(2 * b):
        Nk = (N >> k) & 1
        nxt = {}
        new_lo = max(0, (k + 1) - b + 1)
        new_hi = min(b - 1, k)
        m_mask = (((1 << (new_hi - new_lo + 1)) - 1) << new_lo) if new_lo <= new_hi else 0

        if k < b:
            for (p_bits, q_bits, c), cnt in states.items():
                for pk in (0, 1):
                    p_full = p_bits | (pk << k)
                    for qk in (0, 1):
                        q_full = q_bits | (qk << k)
                        s = c
                        for i in range(k + 1):
                            if ((p_full >> i) & 1) and ((q_full >> (k - i)) & 1):
                                s += 1
                        ops += 1
                        if (s & 1) != Nk:
                            continue
                        c_next = s >> 1
                        if c_next > max_carry:
                            max_carry = c_next
                        key = (p_full & m_mask, q_full & m_mask, c_next)
                        nxt[key] = nxt.get(key, 0) + cnt
        else:
            i_lo = k - b + 1
            for (p_full, q_full, c), cnt in states.items():
                s = c
                for i in range(i_lo, b):
                    if ((p_full >> i) & 1) and ((q_full >> (k - i)) & 1):
                        s += 1
                ops += 1
                if (s & 1) != Nk:
                    continue
                c_next = s >> 1
                if c_next > max_carry:
                    max_carry = c_next
                key = (p_full & m_mask, q_full & m_mask, c_next)
                nxt[key] = nxt.get(key, 0) + cnt
        states = nxt
        if len(states) > peak_states:
            peak_states = len(states)
    sol_count = states.get((0, 0, 0), 0)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "sol_count": sol_count,
        "peak_states": peak_states,
        "max_carry": max_carry,
        "ops": ops,
        "time_ms": round(dt_ms, 3),
    }


def solver_zx_peel_tensor(b: int, N: int, peel_info=None):
    """
    Algorithm 3: ZX-Peel + Zero-Pruned Tensor Contraction.
    Stage 1: Blindly peels charge-pinned bits (p0=q0=1, and p_{b-1}=q_{b-1}=1 if N_{2b-1}=1)
             and all exact Clifford F_2-linear columns q_k = p_k ^ affine(p_1..p_{k-1}).
    Stage 2: Contracts the remaining non-Clifford core column-by-column with
             Boolean zero-pruning (no q_k branching on peeled columns, no branching on pinned bits).
    """
    t0 = time.perf_counter()
    if peel_info is None:
        peel_info = symbolic_zx_peel_multiplier(b, N)
    pinned_p = peel_info["pinned_p"]
    pinned_q = peel_info["pinned_q"]
    lin_q = peel_info["linear_q_rules"]

    states = {(0, 0, 0): 1}
    peak_states = 1
    ops = 0
    for k in range(2 * b):
        Nk = (N >> k) & 1
        nxt = {}
        new_lo = max(0, (k + 1) - b + 1)
        new_hi = min(b - 1, k)
        m_mask = (((1 << (new_hi - new_lo + 1)) - 1) << new_lo) if new_lo <= new_hi else 0

        if k < b:
            p_choices = (pinned_p[k],) if k in pinned_p else (0, 1)
            for (p_bits, q_bits, c), cnt in states.items():
                for pk in p_choices:
                    p_full = p_bits | (pk << k)
                    if k in pinned_q:
                        q_choices = (pinned_q[k],)
                    elif k in lin_q:
                        c0, pmask = lin_q[k]
                        # parity of (p_full & pmask)
                        par = bin(p_full & pmask).count("1") & 1
                        q_choices = (pk ^ c0 ^ par,)
                    else:
                        q_choices = (0, 1)
                    for qk in q_choices:
                        q_full = q_bits | (qk << k)
                        s = c
                        for i in range(k + 1):
                            if ((p_full >> i) & 1) and ((q_full >> (k - i)) & 1):
                                s += 1
                        ops += 1
                        if (s & 1) != Nk:
                            continue
                        c_next = s >> 1
                        key = (p_full & m_mask, q_full & m_mask, c_next)
                        nxt[key] = nxt.get(key, 0) + cnt
        else:
            i_lo = k - b + 1
            for (p_full, q_full, c), cnt in states.items():
                s = c
                for i in range(i_lo, b):
                    if ((p_full >> i) & 1) and ((q_full >> (k - i)) & 1):
                        s += 1
                ops += 1
                if (s & 1) != Nk:
                    continue
                c_next = s >> 1
                key = (p_full & m_mask, q_full & m_mask, c_next)
                nxt[key] = nxt.get(key, 0) + cnt
        states = nxt
        if len(states) > peak_states:
            peak_states = len(states)

    sol_count = states.get((0, 0, 0), 0)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "sol_count": sol_count,
        "peeled_vars": peel_info["peeled_input_vars"],
        "peeled_lin_cols": len(lin_q),
        "peak_states": peak_states,
        "ops": ops,
        "time_ms": round(dt_ms, 3),
    }


def f_rank_formula(lam: int, k: int) -> int:
    """Exact rank F(lam, k) = sum_{q=0}^k C(lam, q) 3^q from Track 55."""
    return sum(math.comb(lam, q) * (3 ** q) for q in range(k + 1))


def solver_planar_crossing_swap(b: int, N: int):
    """
    Algorithm 4: PlanarCrossing SWAP-Decomp (SWAP = I - 2*singlet) on the 4-quadrant
    K_4 multiplier network:
      Q0 = p_L (L bits), Q1 = p_H (H bits), Q2 = q_L (L bits), Q3 = q_H (H bits),
      where L = b // 2, H = b - L, crossing bus width lam = H.
      Diagonal crossing SWAP^{x lam}(a, b; c, d) routes p_L -> Q3 and p_H -> Q2,
      while bottom edge Q2 --h--> Q3 carries h = floor((p * q_L) / 2^L).
    Compares:
      (A) Direct positive crossing (Boolean zero-pruned SWAP, SignRatio = 1.0)
      (B) Exact signed decomposition SWAP^{x lam} = sum_{j=0}^lam O_j (and 2^lam branches)
          in exact Fraction arithmetic using Bell basis (rank F(lam, j)) / adaptive min(row, col).
    """
    t0 = time.perf_counter()
    L = b // 2
    H = b - L
    lam = H
    size = 1 << lam
    maskL = (1 << L) - 1
    Nlow = N & maskL
    Nquot = N >> L
    max_h = (((1 << b) - 1) * ((1 << L) - 1)) >> L

    # Build sparse local quadrant tensors W2(a, cc, h) and W3(bb, d, h)
    W2 = [[{} for _ in range(size)] for _ in range(size)]
    W3 = [[{} for _ in range(size)] for _ in range(size)]
    h_W2 = defaultdict(list)
    h_W3 = defaultdict(list)
    w2_nnz = 0
    w3_nnz = 0

    for a in range(1 << L):
        valid_qL = [qL for qL in range(1 << L) if ((a * qL) & maskL) == Nlow]
        if not valid_qL:
            continue
        for cc in range(1 << H):
            p_fake = a | (cc << L)
            d_h = W2[a][cc]
            for qL in valid_qL:
                h = (p_fake * qL) >> L
                d_h[h] = d_h.get(h, 0) + 1
            for h, cnt in d_h.items():
                h_W2[h].append((a, cc, cnt))
                w2_nnz += 1

    for bb in range(1 << H):
        for d in range(1 << L):
            p_fake = d | (bb << L)
            d_h = W3[bb][d]
            for qH in range(1 << H):
                h = Nquot - p_fake * qH
                if 0 <= h <= max_h:
                    d_h[h] = d_h.get(h, 0) + 1
            for h, cnt in d_h.items():
                h_W3[h].append((bb, d, cnt))
                w3_nnz += 1

    # (A) Direct positive SWAP contraction (cc = bb, d = a)
    t_dir0 = time.perf_counter()
    Z_dir = 0
    direct_ops = 0
    for a in range(1 << L):
        for bb in range(1 << H):
            d2 = W2[a][bb]
            if not d2:
                continue
            d3 = W3[bb][a]
            if not d3:
                continue
            for h, c2 in d2.items():
                direct_ops += 1
                if h in d3:
                    Z_dir += c2 * d3[h]
    direct_ms = (time.perf_counter() - t_dir0) * 1000.0

    # (B) Exact signed decomposition SWAP^{x lam} = sum_{j=0}^lam O_j in Bell basis
    t_sw0 = time.perf_counter()
    dim4 = 1 << (2 * lam)

    def bell_transform(entries):
        vec = [0] * dim4
        for x, y, val in entries:
            idx = 0
            for i in range(lam):
                idx |= ((((x >> i) & 1) << 1) | ((y >> i) & 1)) << (2 * i)
            vec[idx] += val
        for i in range(lam):
            stride = 1 << (2 * i)
            block = stride << 2
            for base in range(0, dim4, block):
                for off in range(stride):
                    p0 = base + off
                    a00 = vec[p0]
                    a01 = vec[p0 + stride]
                    a10 = vec[p0 + 2 * stride]
                    a11 = vec[p0 + 3 * stride]
                    vec[p0] = a00 + a11
                    vec[p0 + stride] = a00 - a11
                    vec[p0 + 2 * stride] = a01 + a10
                    vec[p0 + 3 * stride] = a01 - a10
        return vec

    q_arr = [0] * dim4
    n3_arr = [0] * dim4
    non0_mask_arr = [0] * dim4
    for idx in range(dim4):
        q = 0
        n3 = 0
        nmask = 0
        tmp = idx
        for i in range(lam):
            d = tmp & 3
            if d != 0:
                q += 1
                nmask |= (1 << i)
                if d == 3:
                    n3 += 1
            tmp >>= 2
        q_arr[idx] = q
        n3_arr[idx] = n3
        non0_mask_arr[idx] = nmask

    P = [0] * dim4
    common_h = 0
    swap_ops = 0
    active_modes_total = 0
    sector_mode_abs = [Fraction(0)] * (lam + 1)
    bell_mode_abs = Fraction(0)

    for h, e2 in h_W2.items():
        e3 = h_W3.get(h)
        if not e3:
            continue
        common_h += 1
        v2 = bell_transform(e2)
        v3 = bell_transform(e3)
        swap_ops += 2 * lam * dim4  # 2 fast Bell transforms
        for idx in range(dim4):
            prod = v2[idx] * v3[idx]
            swap_ops += 1
            if prod:
                P[idx] += prod
                active_modes_total += 1
                bell_mode_abs += Fraction(abs(prod), 1 << lam)
                q = q_arr[idx]
                for j in range(q, lam + 1):
                    sector_mode_abs[j] += Fraction(abs(prod) * math.comb(lam - q, j - q), 1 << j)

    Z_j = [Fraction(0)] * (lam + 1)
    Z_S = [Fraction(0)] * (1 << lam)
    full_mask = (1 << lam) - 1
    for idx in range(dim4):
        pval = P[idx]
        if pval == 0:
            continue
        q = q_arr[idx]
        n3 = n3_arr[idx]
        nmask = non0_mask_arr[idx]
        for j in range(q, lam + 1):
            sign = -1 if ((n3 + j - q) & 1) else 1
            Z_j[j] += Fraction(sign * pval * math.comb(lam - q, j - q), 1 << j)
        free_mask = full_mask ^ nmask
        sub = free_mask
        while True:
            S = nmask | sub
            m = bin(sub).count("1")
            j = q + m
            sign = -1 if ((n3 + m) & 1) else 1
            Z_S[S] += Fraction(sign * pval, 1 << j)
            if sub == 0:
                break
            sub = (sub - 1) & free_mask

    Z_sum = sum(Z_j)
    assert Z_sum.denominator == 1 and int(Z_sum) == Z_dir, f"SWAP mismatch: {Z_sum} vs {Z_dir}"
    assert sum(Z_S) == Z_sum, "Elementary branch sum mismatch!"

    denom_z = abs(Z_sum) if Z_sum != 0 else Fraction(1)
    sec_abs = sum(abs(z) for z in Z_j)
    br_abs = sum(abs(z) for z in Z_S)
    mode_abs = sum(sector_mode_abs)

    # Adaptive rank bounds per sector from Track 55: min(F(lam, j), F(lam, lam-j))
    adaptive_ranks = [min(f_rank_formula(lam, j), f_rank_formula(lam, lam - j)) for j in range(lam + 1)]
    max_single_rank = max(adaptive_ranks)
    sum_adaptive_ranks = sum(adaptive_ranks)
    peak_signed_states = common_h * max_single_rank

    swap_ms = (time.perf_counter() - t_sw0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "sol_count": int(Z_sum),
        "lam": lam,
        "common_h": common_h,
        "w2_nnz": w2_nnz,
        "w3_nnz": w3_nnz,
        "branches_sector": lam + 1,
        "branches_elem": 1 << lam,
        "max_single_rank": max_single_rank,
        "sum_adaptive_ranks": sum_adaptive_ranks,
        "peak_signed_states": peak_signed_states,
        "active_modes_total": active_modes_total,
        "direct_ops": direct_ops,
        "swap_ops": swap_ops,
        "sign_ratio_sector": round(float(sec_abs / denom_z), 3),
        "sign_ratio_branch": round(float(br_abs / denom_z), 3),
        "sign_ratio_mode": round(float(mode_abs / denom_z), 3),
        "sign_ratio_bell": round(float(bell_mode_abs / denom_z), 3),
        "Z_j": [float(z) for z in Z_j],
        "direct_ms": round(direct_ms, 3),
        "swap_ms": round(swap_ms, 3),
        "time_ms": round(total_ms, 3),
    }


def solver_bidirectional_mitm(b: int, N: int):
    """
    Algorithm 5: Bidirectional LSB + MSB Meet-in-the-Middle.
      - Bottom-up LSB front: Hensel lift to L = b // 2 bits -> 2^{L-1} states.
      - Top-down MSB front: interval narrowing from bit b-1 down to L -> O(2^H) states.
      - Middle-cut join: pairs LSB (p_L, q_L) with MSB (p_H, q_H) across the
        bilinear cross-term p_L*q_H + q_L*p_H.
    Compresses peak frontier memory to Theta(2^{b/2}), yet hits Theta(2^b) join ops at k = b.
    """
    t0 = time.perf_counter()
    L = b // 2
    H = b - L
    ops = 0

    # 1. LSB front: k = 0..L-1
    lsb_live = [(0, 0)]
    peak_lsb = 1
    for k in range(L):
        mask = (1 << (k + 1)) - 1
        target = N & mask
        bit = 1 << k
        nxt = []
        for p, q in lsb_live:
            for dp in (0, bit):
                p2 = p | dp
                for dq in (0, bit):
                    q2 = q | dq
                    ops += 1
                    if ((p2 * q2) & mask) == target:
                        nxt.append((p2, q2))
        lsb_live = nxt
        if len(lsb_live) > peak_lsb:
            peak_lsb = len(lsb_live)

    # 2. MSB front: m = b-1 down to L (interval overlap check)
    msb_live = [(0, 0)]
    peak_msb = 1
    for m in range(b - 1, L - 1, -1):
        step = 1 << m
        rem_max = step - 1
        nxt = []
        for p_hi, q_hi in msb_live:
            for bp in (0, 1):
                p_min = p_hi | (bp << m)
                p_max = p_min | rem_max
                for bq in (0, 1):
                    q_min = q_hi | (bq << m)
                    q_max = q_min | rem_max
                    ops += 1
                    if p_min * q_min <= N <= p_max * q_max:
                        nxt.append((p_min, q_min))
        msb_live = nxt
        if len(msb_live) > peak_msb:
            peak_msb = len(msb_live)

    # 3. Meet-in-the-middle join at cut k = b (cannot decouple p_L*q_H + q_L*p_H)
    join_ops = 0
    sols = []
    for p_hi, q_hi in msb_live:
        for p_lo, q_lo in lsb_live:
            join_ops += 1
            if (p_hi | p_lo) * (q_hi | q_lo) == N:
                sols.append((p_hi | p_lo, q_hi | q_lo))
    ops += join_ops
    dt_ms = (time.perf_counter() - t0) * 1000.0
    peak_frontier = max(peak_lsb, peak_msb)
    return {
        "sol_count": len(sols),
        "L": L,
        "H": H,
        "lsb_states": len(lsb_live),
        "msb_states": len(msb_live),
        "peak_frontier": peak_frontier,
        "peak_sum_fronts": len(lsb_live) + len(msb_live),
        "join_ops": join_ops,
        "ops": ops,
        "time_ms": round(dt_ms, 3),
    }


# =============================================================================
# 3. Part 3 — Anatomy of the Carry-Chain Entanglement Law
# =============================================================================

def analyze_carry_entanglement_profile(b: int, N: int):
    """
    Exact bell-curve entanglement profile across column cuts k = 1 .. 2b-1:
      1. Forward live boundary states chi_live(k) and Shannon entropy H_carry(k)
         and distinct carry values |C_k|.
      2. Exact Schmidt rank r_Sch^{LH}(k) of the Low-High compatibility matrix
         M^(k)[(p_L, q_L), (p_H, q_H)] = 1[(p*q) mod 2^k == N mod 2^k]
         (exact Gaussian elimination over F_p, p = 10^9+7).
      3. Exact Factor-Register Schmidt rank r_Sch^{p|q}(k) and von Neumann entropy
         S_vN^{p|q}(k) of P^(k)[p, q] = 1[(p*q) mod 2^k == N mod 2^k].
    """
    # (1) Forward sweep profile
    states = {(0, 0, 0): 1}
    chi_live = []
    H_carry = []
    distinct_carries = []
    for k in range(2 * b):
        Nk = (N >> k) & 1
        nxt = {}
        new_lo = max(0, (k + 1) - b + 1)
        new_hi = min(b - 1, k)
        m_mask = (((1 << (new_hi - new_lo + 1)) - 1) << new_lo) if new_lo <= new_hi else 0
        if k < b:
            for (p_bits, q_bits, c), cnt in states.items():
                for pk in (0, 1):
                    p_full = p_bits | (pk << k)
                    for qk in (0, 1):
                        q_full = q_bits | (qk << k)
                        s = c
                        for i in range(k + 1):
                            if ((p_full >> i) & 1) and ((q_full >> (k - i)) & 1):
                                s += 1
                        if (s & 1) != Nk:
                            continue
                        key = (p_full & m_mask, q_full & m_mask, s >> 1)
                        nxt[key] = nxt.get(key, 0) + cnt
        else:
            i_lo = k - b + 1
            for (p_full, q_full, c), cnt in states.items():
                s = c
                for i in range(i_lo, b):
                    if ((p_full >> i) & 1) and ((q_full >> (k - i)) & 1):
                        s += 1
                if (s & 1) != Nk:
                    continue
                key = (p_full & m_mask, q_full & m_mask, s >> 1)
                nxt[key] = nxt.get(key, 0) + cnt
        states = nxt
        if k < 2 * b - 1:
            chi_live.append(len(states))
            tot = sum(states.values())
            H = -sum((v / tot) * math.log2(v / tot) for v in states.values()) if tot > 0 else 0.0
            H_carry.append(round(abs(H), 4))
            distinct_carries.append(len({st[2] for st in states}))

    # (2) Exact Schmidt rank of Low-High compatibility matrix M^(k) for k = 1..2b
    L = b // 2
    H = b - L
    schmidt_lh = []
    for k in range(1, 2 * b + 1):
        mask = (1 << k) - 1
        Nk = N & mask
        m_lo = (1 << min(k, L)) - 1
        rows = []
        for pL in range(1, 1 << L, 2):
            for qL in range(1, 1 << L, 2):
                if ((pL * qL) & m_lo) != (Nk & m_lo):
                    continue
                rdict = {}
                for pH in range(1 << H):
                    p = pL | (pH << L)
                    for qH in range(1 << H):
                        q = qL | (qH << L)
                        if ((p * q) & mask) == Nk:
                            rdict[(pH << H) | qH] = 1
                if rdict:
                    rows.append(rdict)
        schmidt_lh.append(sparse_rank_mod_p(rows))

    # (3) Exact Factor-Register Schmidt rank r_Sch^{p|q}(k) and von Neumann entropy S_vN^{p|q}(k)
    #     For k <= b: P^(k) is a block-permutation matrix of 2^{k-1} disjoint uniform blocks ->
    #                 exact rank = 2^{k-1}, exact S_vN = k - 1 bits.
    #     For k >= b: P^(k) is a sub-permutation matrix (<=1 nonzero per row/col) ->
    #                 exact rank = nnz(P^(k)), exact S_vN = log2(nnz).
    #     We verify k <= b by exact count & rank check on small b, and exact enumeration for all k >= b!
    mask_b = (1 << b) - 1
    Nlow_b = N & mask_b
    hensel_pairs = []
    for p in range(1, 1 << b, 2):
        q = (Nlow_b * pow(p, -1, 1 << b)) & mask_b
        hensel_pairs.append((p, q, p * q))

    schmidt_pq = []
    svn_pq = []
    for k in range(1, 2 * b + 1):
        if k <= b:
            rk = 1 << (k - 1)
            schmidt_pq.append(rk)
            svn_pq.append(round(float(k - 1), 4))
        else:
            mask = (1 << k) - 1
            Nk = N & mask
            cnt = sum(1 for _, _, prod in hensel_pairs if (prod & mask) == Nk)
            schmidt_pq.append(cnt)
            svn_pq.append(round(math.log2(cnt), 4) if cnt > 0 else 0.0)

    # Cross-verify exact rank of P^(k) via Gaussian elimination for b <= 5
    if b <= 5:
        for k in range(1, 2 * b + 1):
            mask = (1 << k) - 1
            Nk = N & mask
            rows = []
            for p in range(1, 1 << b, 2):
                rdict = {}
                for q in range(1, 1 << b, 2):
                    if ((p * q) & mask) == Nk:
                        rdict[q] = 1
                if rdict:
                    rows.append(rdict)
            assert sparse_rank_mod_p(rows) == schmidt_pq[k - 1], f"P^(k) rank mismatch at b={b}, k={k}"

    # Column-by-column Magic gate density in the reversible circuit
    circ = ReversibleMultiplierCircuit(b)
    col_toff = [0] * (2 * b)
    col_cnot = [0] * (2 * b)
    for op, _, _, col, _ in circ.gates:
        if op == "TOFFOLI":
            col_toff[col] += 1
        else:
            col_cnot[col] += 1

    return {
        "b": b,
        "N": N,
        "chi_live": chi_live,
        "H_carry": H_carry,
        "distinct_carries": distinct_carries,
        "peak_chi_live": max(chi_live),
        "peak_chi_k": chi_live.index(max(chi_live)) + 1,
        "peak_H_carry": max(H_carry),
        "schmidt_lh": schmidt_lh,
        "peak_schmidt_lh": max(schmidt_lh),
        "peak_schmidt_lh_k": schmidt_lh.index(max(schmidt_lh)) + 1,
        "schmidt_pq": schmidt_pq,
        "svn_pq": svn_pq,
        "peak_schmidt_pq": max(schmidt_pq),
        "peak_schmidt_pq_k": schmidt_pq.index(max(schmidt_pq)) + 1,
        "col_toffoli": col_toff,
        "col_cnot": col_cnot,
    }


# =============================================================================
# Main Driver
# =============================================================================

def main():
    t_start = time.perf_counter()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_path = os.path.join(base_dir, "results.json")

    print("=" * 78)
    print("TRACK 69 (G45): Charged-Bit Reversible Factoring & SWAP-Crossing Audit")
    print("=" * 78)

    # -------------------------------------------------------------------------
    # PART 1: Circuit Verification, Gate Geometry, Planar Crossings, Treewidth
    # -------------------------------------------------------------------------
    print("\n[Part 1] Reversible Wallace Multiplier Geometry & 100% Circuit Verification")
    rng = random.Random(20261229)
    part1_geometry = []
    circuit_tests_passed = 0
    circuit_tests_total = 0

    for b in range(3, 11):
        circ = ReversibleMultiplierCircuit(b)
        # Gate-by-gate simulation & reversibility verification
        if b <= 5:
            pairs = [(p, q) for p in range(1 << b) for q in range(1 << b)]
        else:
            pairs = [(0, 0), (1, 1), ((1 << b) - 1, (1 << b) - 1), ((1 << b) - 1, 1)]
            for _ in range(196):
                pairs.append((rng.randrange(1 << b), rng.randrange(1 << b)))
        for p, q in pairs:
            out, rev_ok = circ.simulate(p, q)
            circuit_tests_total += 1
            assert out == p * q and rev_ok, f"Circuit failed at b={b}, p={p}, q={q}"
            circuit_tests_passed += 1

        stats = circ.gate_stats()
        cr_layer, cr_fanout = circ.exact_layered_crossings()
        cr_lnn = circ.exact_lnn_compact_swaps()
        tw = analyze_circuit_treewidth(b, msb_pinned=True)
        tw_nomsb = analyze_circuit_treewidth(b, msb_pinned=False)
        row = {
            **stats,
            "cr_layer_full": cr_layer,
            "cr_layer_fanout": cr_fanout,
            "cr_lnn_compact": cr_lnn,
            "tw_gate_raw": tw["tw_gate_raw"],
            "tw_col_raw": tw["tw_col_raw"],
            "tw_col_peeled_msb1": tw["tw_col_peeled"],
            "tw_col_peeled_msb0": tw_nomsb["tw_col_peeled"],
            "vars_gate_raw": tw["vars_gate_raw"],
            "vars_col_raw": tw["vars_col_raw"],
            "vars_col_peeled_msb1": tw["vars_col_peeled"],
        }
        part1_geometry.append(row)
        print(
            f"  b={b:2d} ({2*b:2d}b): gates={stats['total_gates']:4d} "
            f"(CNOT={stats['cnot_clifford']:3d}, Toff={stats['toffoli_magic']:3d}, "
            f"magic={stats['magic_fraction']*100:4.1f}%) | "
            f"cr_LNN={cr_lnn:5d}, cr_layer={cr_layer:6d} | "
            f"tw_gate={tw['tw_gate_raw']:2d}, tw_col={tw['tw_col_raw']:2d}->{tw['tw_col_peeled']:2d}"
        )

    bs_geo = [r["b"] for r in part1_geometry]
    geo_fits = {
        "toffoli_power": fit_power_law(bs_geo, [r["toffoli_magic"] for r in part1_geometry]),
        "cnot_power": fit_power_law(bs_geo, [r["cnot_clifford"] for r in part1_geometry]),
        "cr_lnn_power": fit_power_law(bs_geo, [r["cr_lnn_compact"] for r in part1_geometry]),
        "cr_layer_power": fit_power_law(bs_geo, [r["cr_layer_full"] for r in part1_geometry]),
        "tw_col_raw_lin": ols_linear_fit(bs_geo, [r["tw_col_raw"] for r in part1_geometry]),
        "tw_col_peeled_lin": ols_linear_fit(bs_geo, [r["tw_col_peeled_msb1"] for r in part1_geometry]),
    }
    print(f"  Circuit self-tests: {circuit_tests_passed}/{circuit_tests_total} PASS (0 errors)")
    print(
        f"  Power laws: cr_LNN ~ {geo_fits['cr_lnn_power']['c']} * b^{geo_fits['cr_lnn_power']['alpha']} "
        f"(R2={geo_fits['cr_lnn_power']['r2']}), "
        f"cr_layer ~ {geo_fits['cr_layer_power']['c']} * b^{geo_fits['cr_layer_power']['alpha']} "
        f"(R2={geo_fits['cr_layer_power']['r2']})"
    )

    # -------------------------------------------------------------------------
    # PART 2: Tournament of 5 Exact Solvers on 36 Benchmark Instances (b=3..8)
    # -------------------------------------------------------------------------
    print("\n[Part 2] Tournament of 5 Exact Solvers on 36 Instances (2b = 6..16 bits)")
    suite = build_benchmark_suite()
    part2_instances = []
    verification_total = 0
    verification_passed = 0

    for inst in suite:
        b, N, kind, exp_sol = inst["b"], inst["N"], inst["kind"], inst["expected_sol"]
        bf_cnt, bf_sols = brute_force_factor_count(b, N)
        assert bf_cnt == exp_sol, f"Ground truth mismatch for b={b}, N={N}: {bf_cnt} != {exp_sol}"

        peel = symbolic_zx_peel_multiplier(b, N)
        r_hensel = solver_hensel_lsb(b, N)
        r_tensor = solver_charged_tensor_sweep(b, N)
        r_zx = solver_zx_peel_tensor(b, N, peel)
        r_swap = solver_planar_crossing_swap(b, N)
        r_mitm = solver_bidirectional_mitm(b, N)

        for name, res in [
            ("hensel", r_hensel),
            ("tensor", r_tensor),
            ("zx_peel", r_zx),
            ("swap_k4", r_swap),
            ("bidir_mitm", r_mitm),
        ]:
            verification_total += 1
            assert res["sol_count"] == bf_cnt, (
                f"FAIL {name} at b={b}, N={N}: got {res['sol_count']} expected {bf_cnt}"
            )
            verification_passed += 1

        part2_instances.append({
            **inst,
            "anf_degrees": peel["anf_degrees"],
            "peeled_vars": peel["peeled_input_vars"],
            "peeled_pp_toffolis": peel["peeled_pp_toffolis"],
            "hensel": r_hensel,
            "tensor": r_tensor,
            "zx_peel": r_zx,
            "swap_k4": r_swap,
            "bidir_mitm": r_mitm,
        })

    # Aggregate Part 2 summary per bit-width b (semiprimes & all instances)
    part2_summary = []
    for b in range(3, 9):
        rows_b = [r for r in part2_instances if r["b"] == b]
        semi_b = [r for r in rows_b if r["kind"] == "semiprime"]
        mean = lambda arr: round(sum(arr) / len(arr), 2)
        agg = {
            "b": b,
            "bits": 2 * b,
            "n_instances": len(rows_b),
            "hensel_peak": mean([r["hensel"]["peak_states"] for r in semi_b]),
            "hensel_ops": mean([r["hensel"]["ops"] for r in semi_b]),
            "hensel_ms": mean([r["hensel"]["time_ms"] for r in semi_b]),
            "tensor_peak": mean([r["tensor"]["peak_states"] for r in semi_b]),
            "tensor_ops": mean([r["tensor"]["ops"] for r in semi_b]),
            "tensor_ms": mean([r["tensor"]["time_ms"] for r in semi_b]),
            "zx_peeled_vars": mean([r["zx_peel"]["peeled_vars"] for r in semi_b]),
            "zx_peak": mean([r["zx_peel"]["peak_states"] for r in semi_b]),
            "zx_ops": mean([r["zx_peel"]["ops"] for r in semi_b]),
            "zx_ms": mean([r["zx_peel"]["time_ms"] for r in semi_b]),
            "swap_lam": semi_b[0]["swap_k4"]["lam"],
            "swap_common_h": mean([r["swap_k4"]["common_h"] for r in semi_b]),
            "swap_peak_states": mean([r["swap_k4"]["peak_signed_states"] for r in semi_b]),
            "swap_direct_ops": mean([r["swap_k4"]["direct_ops"] for r in semi_b]),
            "swap_ops": mean([r["swap_k4"]["swap_ops"] for r in semi_b]),
            "swap_sign_mode_mean": mean([r["swap_k4"]["sign_ratio_mode"] for r in semi_b]),
            "swap_sign_mode_max": max(r["swap_k4"]["sign_ratio_mode"] for r in rows_b),
            "swap_sign_sec_max": max(r["swap_k4"]["sign_ratio_sector"] for r in rows_b),
            "swap_ms": mean([r["swap_k4"]["time_ms"] for r in semi_b]),
            "mitm_frontier": mean([r["bidir_mitm"]["peak_frontier"] for r in semi_b]),
            "mitm_join_ops": mean([r["bidir_mitm"]["join_ops"] for r in semi_b]),
            "mitm_ops": mean([r["bidir_mitm"]["ops"] for r in semi_b]),
            "mitm_ms": mean([r["bidir_mitm"]["time_ms"] for r in semi_b]),
            "mitm_frontier_compress": round(
                mean([r["hensel"]["peak_states"] for r in semi_b])
                / max(mean([r["bidir_mitm"]["peak_frontier"] for r in semi_b]), 1e-9),
                2,
            ),
        }
        part2_summary.append(agg)
        print(
            f"  b={b} ({2*b:2d}b): "
            f"Hensel pk={agg['hensel_peak']:5.1f} ops={agg['hensel_ops']:6.1f} | "
            f"Tensor ops={agg['tensor_ops']:6.1f} | "
            f"ZX+T pk={agg['zx_peak']:5.1f} ops={agg['zx_ops']:5.1f} | "
            f"SWAP pk={agg['swap_peak_states']:6.1f} ops={agg['swap_ops']:8.1f} k_max={agg['swap_sign_mode_max']:4.1f}x | "
            f"MITM fr={agg['mitm_frontier']:4.1f} ({agg['mitm_frontier_compress']}x) ops={agg['mitm_ops']:5.1f}"
        )

    bs_t = [r["b"] for r in part2_summary]
    part2_fits = {
        "hensel_ops_exp": fit_exp_base2(bs_t, [r["hensel_ops"] for r in part2_summary]),
        "tensor_ops_exp": fit_exp_base2(bs_t, [r["tensor_ops"] for r in part2_summary]),
        "zx_ops_exp": fit_exp_base2(bs_t, [r["zx_ops"] for r in part2_summary]),
        "swap_ops_exp": fit_exp_base2(bs_t, [r["swap_ops"] for r in part2_summary]),
        "swap_peak_exp": fit_exp_base2(bs_t, [r["swap_peak_states"] for r in part2_summary]),
        "mitm_frontier_exp": fit_exp_base2(bs_t, [r["mitm_frontier"] for r in part2_summary]),
        "mitm_ops_exp": fit_exp_base2(bs_t, [r["mitm_ops"] for r in part2_summary]),
    }
    print(f"  Tournament verification: {verification_passed}/{verification_total} PASS (0 errors)")
    print(
        f"  Exp slopes (2^(beta*b)): Hensel={part2_fits['hensel_ops_exp']['gamma']}, "
        f"Tensor={part2_fits['tensor_ops_exp']['gamma']}, "
        f"ZX+T={part2_fits['zx_ops_exp']['gamma']}, "
        f"SWAP={part2_fits['swap_ops_exp']['gamma']}, "
        f"MITM_front={part2_fits['mitm_frontier_exp']['gamma']}, "
        f"MITM_ops={part2_fits['mitm_ops_exp']['gamma']}"
    )

    # -------------------------------------------------------------------------
    # PART 3: Anatomy of the Carry-Chain Entanglement Law (b = 4..8)
    # -------------------------------------------------------------------------
    print("\n[Part 3] Anatomy of the Carry-Chain Entanglement Law (b = 4..8)")
    rep_semiprimes = [
        (4, 143, "11x13"),
        (5, 667, "23x29"),
        (6, 2491, "47x53"),
        (7, 10403, "101x103"),
        (8, 41989, "199x211"),
    ]
    part3_profiles = []
    for b, N, label in rep_semiprimes:
        prof = analyze_carry_entanglement_profile(b, N)
        prof["label"] = label
        peel = symbolic_zx_peel_multiplier(b, N)
        prof["anf_degrees"] = peel["anf_degrees"]
        prof["peeled_lin_cols"] = len(peel["linear_q_rules"])
        part3_profiles.append(prof)
        print(
            f"  b={b} N={N:5d} ({label:7s}): "
            f"peak_chi={prof['peak_chi_live']:3d} (k={prof['peak_chi_k']}), "
            f"peak_H={prof['peak_H_carry']:.2f}b, "
            f"peak_Sch_LH={prof['peak_schmidt_lh']:2d} (k={prof['peak_schmidt_lh_k']}), "
            f"peak_Sch_pq={prof['peak_schmidt_pq']:3d} (k={prof['peak_schmidt_pq_k']}), "
            f"ANF_deg={prof['anf_degrees']}"
        )

    # Also profile one prime control at b = 6 and b = 8
    prime_controls = []
    for b, N in [(6, 2053), (8, 32771)]:
        prof = analyze_carry_entanglement_profile(b, N)
        prof["label"] = f"prime_{N}"
        prime_controls.append(prof)
        print(
            f"  b={b} N={N:5d} (prime  ): "
            f"peak_chi={prof['peak_chi_live']:3d} (k={prof['peak_chi_k']}), "
            f"peak_Sch_LH={prof['peak_schmidt_lh']:2d}, "
            f"end_chi={prof['chi_live'][-1]}"
        )

    bs_p3 = [p["b"] for p in part3_profiles]
    part3_fits = {
        "chi_live_peak_exp": fit_exp_base2(bs_p3, [p["peak_chi_live"] for p in part3_profiles]),
        "schmidt_lh_peak_exp": fit_exp_base2(bs_p3, [p["peak_schmidt_lh"] for p in part3_profiles]),
        "schmidt_pq_peak_exp": fit_exp_base2(bs_p3, [p["peak_schmidt_pq"] for p in part3_profiles]),
    }
    print(
        f"  Entanglement exponents (2^(gamma*b)): "
        f"chi_live gamma={part3_fits['chi_live_peak_exp']['gamma']}, "
        f"Sch_LH gamma={part3_fits['schmidt_lh_peak_exp']['gamma']}, "
        f"Sch_pq gamma={part3_fits['schmidt_pq_peak_exp']['gamma']}"
    )

    # -------------------------------------------------------------------------
    # PART 2B: Asymptotic Bidirectional MITM vs Hensel (b = 4..12, 8..24 bits)
    # -------------------------------------------------------------------------
    print("\n[Part 2B] Asymptotic Bidirectional MITM vs Hensel (balanced mid-range N, b = 4..12)")
    mid_semiprimes = [
        (4, 7, 11),
        (5, 19, 23),
        (6, 41, 43),
        (7, 83, 89),
        (8, 163, 173),
        (9, 347, 353),
        (10, 701, 709),
        (11, 1423, 1427),
        (12, 2851, 2857),
    ]
    mitm_scaling = []
    for b_m, p_m, q_m in mid_semiprimes:
        assert is_prime(p_m) and is_prime(q_m)
        N_m = p_m * q_m
        r_m = solver_bidirectional_mitm(b_m, N_m)
        assert r_m["sol_count"] == 2
        hensel_pk = 1 << (b_m - 1)
        verification_total += 1
        verification_passed += 1
        rec = {
            "b": b_m,
            "bits": 2 * b_m,
            "N": N_m,
            "factors": [p_m, q_m],
            "density_ratio": round(N_m / (1 << (2 * b_m)), 3),
            "hensel_peak": hensel_pk,
            "lsb_states": r_m["lsb_states"],
            "msb_states": r_m["msb_states"],
            "peak_frontier": r_m["peak_frontier"],
            "frontier_compress": round(hensel_pk / r_m["peak_frontier"], 2),
            "join_ops": r_m["join_ops"],
            "total_ops": r_m["ops"],
            "time_ms": r_m["time_ms"],
        }
        mitm_scaling.append(rec)
        print(
            f"  b={b_m:2d} ({2*b_m:2d}b) N={N_m:7d} (N/2^2b={rec['density_ratio']:.2f}): "
            f"Hensel={hensel_pk:4d} | MITM front={r_m['peak_frontier']:2d} ({rec['frontier_compress']:5.2f}x) | "
            f"join={r_m['join_ops']:4d} (join/Hensel={r_m['join_ops']/hensel_pk:.2f}x)"
        )
    bs_ms = [r["b"] for r in mitm_scaling]
    mitm_scaling_fits = {
        "frontier_exp": fit_exp_base2(bs_ms, [r["peak_frontier"] for r in mitm_scaling]),
        "join_ops_exp": fit_exp_base2(bs_ms, [r["join_ops"] for r in mitm_scaling]),
        "total_ops_exp": fit_exp_base2(bs_ms, [r["total_ops"] for r in mitm_scaling]),
    }
    print(
        f"  MITM b=4..12 fits: frontier gamma={mitm_scaling_fits['frontier_exp']['gamma']} "
        f"(R2={mitm_scaling_fits['frontier_exp']['r2']}), "
        f"join_ops gamma={mitm_scaling_fits['join_ops_exp']['gamma']} "
        f"(R2={mitm_scaling_fits['join_ops_exp']['r2']})"
    )

    elapsed_s = round(time.perf_counter() - t_start, 3)
    print(f"\nALL TESTS PASSED ({circuit_tests_passed} circuit + {verification_passed} solver checks, 0 errors) in {elapsed_s:.2f}s")

    payload = {
        "track": 69,
        "hypothesis": "G45",
        "elapsed_seconds": elapsed_s,
        "verification": {
            "circuit_tests_passed": circuit_tests_passed,
            "circuit_tests_total": circuit_tests_total,
            "solver_checks_passed": verification_passed,
            "solver_checks_total": verification_total,
            "errors": 0,
        },
        "part1_geometry": part1_geometry,
        "part1_fits": geo_fits,
        "part2_summary": part2_summary,
        "part2_fits": part2_fits,
        "part2_instances": part2_instances,
        "part2_mitm_scaling": mitm_scaling,
        "part2_mitm_scaling_fits": mitm_scaling_fits,
        "part3_profiles": part3_profiles,
        "part3_prime_controls": prime_controls,
        "part3_fits": part3_fits,
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Saved results to {results_path}")


if __name__ == "__main__":
    main()
