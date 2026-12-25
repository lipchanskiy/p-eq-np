#!/usr/bin/env python3
"""
Track 15 Benchmarks: Real-World Applied NP Problems + Canonical Control Bosses.

All formulas use standard DIMACS integer encoding:
  - Variables: 1 .. num_vars
  - Literals:  +v (positive), -v (negative)
  - Clauses:   List[Tuple[int, ...]]

Every SAT benchmark ships with an independent domain-level verifier (not just CNF
clause checking, though both are verified!).
"""

from __future__ import annotations

import itertools
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

Clause = Tuple[int, ...]


def verify_cnf(clauses: Sequence[Clause], model: Dict[int, int]) -> bool:
    """Strictly verify a Boolean assignment dict {var_id: 0|1} on raw CNF clauses."""
    for cl in clauses:
        ok = False
        for lit in cl:
            v = abs(lit)
            val = model.get(v, 0)
            if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                ok = True
                break
        if not ok:
            return False
    return True


def canonicalize_clauses(clauses: Sequence[Clause]) -> List[Clause]:
    """Remove tautologies and duplicate literals/clauses."""
    out: List[Clause] = []
    seen: Set[Clause] = set()
    for cl in clauses:
        s = set(cl)
        if any(-l in s for l in s):
            continue
        c = tuple(sorted(s, key=lambda x: (abs(x), x)))
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


@dataclass
class Benchmark:
    name: str
    category: str
    num_vars: int
    clauses: List[Clause]
    expected: str  # "SAT" or "UNSAT"
    domain_verify: Optional[Callable[[Dict[int, int]], Tuple[bool, str]]] = None
    description: str = ""


# ============================================================================
# 1. RAMSEY NUMBERS R(s, t)
# ============================================================================

def generate_ramsey(n_verts: int, s: int, t: int) -> Benchmark:
    """
    2-coloring of edges of K_{n_verts} with no red K_s (all 1) and no blue K_t (all 0).
    UNSAT iff n_verts >= R(s, t).
    """
    edge_var: Dict[Tuple[int, int], int] = {}
    vid = 0
    for u in range(n_verts):
        for v in range(u + 1, n_verts):
            vid += 1
            edge_var[(u, v)] = vid

    clauses: List[Clause] = []
    # No red K_s (not all edges 1)
    for clique in itertools.combinations(range(n_verts), s):
        lits = tuple(-edge_var[(clique[i], clique[j])] for i in range(s) for j in range(i + 1, s))
        clauses.append(lits)
    # No blue K_t (not all edges 0)
    for indep in itertools.combinations(range(n_verts), t):
        lits = tuple(edge_var[(indep[i], indep[j])] for i in range(t) for j in range(i + 1, t))
        clauses.append(lits)

    # Known exact values for R(3,3)=6, R(3,4)=9
    known_r = {(3, 3): 6, (3, 4): 9, (4, 3): 9}
    expected = "UNSAT" if n_verts >= known_r[(s, t)] else "SAT"

    def verify(model: Dict[int, int]) -> Tuple[bool, str]:
        for clique in itertools.combinations(range(n_verts), s):
            if all(model.get(edge_var[(clique[i], clique[j])], 0) == 1
                   for i in range(s) for j in range(i + 1, s)):
                return False, f"Found red K_{s}: {clique}"
        for indep in itertools.combinations(range(n_verts), t):
            if all(model.get(edge_var[(indep[i], indep[j])], 0) == 0
                   for i in range(t) for j in range(i + 1, t)):
                return False, f"Found blue K_{t}: {indep}"
        red_edges = sum(1 for v in edge_var.values() if model.get(v, 0) == 1)
        return True, f"Valid 2-coloring of K_{n_verts} (red={red_edges}/{len(edge_var)}, no red K_{s}, no blue K_{t})"

    return Benchmark(
        name=f"Ramsey R({s},{t}) N={n_verts}",
        category="Ramsey",
        num_vars=vid,
        clauses=clauses,
        expected=expected,
        domain_verify=verify,
        description=f"Edge 2-coloring of K_{n_verts} avoiding red K_{s} and blue K_{t}",
    )


# ============================================================================
# 2. VAN DER WAERDEN NUMBERS W(2, k)
# ============================================================================

def generate_vdw(n_len: int, k: int) -> Benchmark:
    """
    2-coloring of {1..n_len} with no monochromatic k-term arithmetic progression.
    W(2,3) = 9, W(2,4) = 35.
    """
    clauses: List[Clause] = []
    aps: List[Tuple[int, ...]] = []
    for d in range(1, n_len):
        max_a = n_len - (k - 1) * d
        if max_a < 1:
            break
        for a in range(1, max_a + 1):
            ap = tuple(a + i * d for i in range(k))
            aps.append(ap)
            clauses.append(tuple(-x for x in ap))  # not all 1
            clauses.append(tuple(x for x in ap))   # not all 0

    known_w = {3: 9, 4: 35}
    expected = "UNSAT" if n_len >= known_w[k] else "SAT"

    def verify(model: Dict[int, int]) -> Tuple[bool, str]:
        for ap in aps:
            cols = {model.get(x, 0) for x in ap}
            if len(cols) == 1:
                return False, f"Monochromatic AP {ap}"
        bits = "".join(str(model.get(i, 0)) for i in range(1, n_len + 1))
        return True, f"Valid W(2,{k}) coloring len={n_len}: {bits[:24]}{'...' if n_len > 24 else ''}"

    return Benchmark(
        name=f"vdW W(2,{k}) N={n_len}",
        category="Van der Waerden",
        num_vars=n_len,
        clauses=clauses,
        expected=expected,
        domain_verify=verify,
        description=f"2-coloring of 1..{n_len} with no mono {k}-AP ({len(aps)} APs)",
    )


# ============================================================================
# 3. INTEGER FACTORIZATION & PRIMALITY PROVING VIA TSEITIN BINARY MULTIPLIER
# ============================================================================

class CircuitCNFBuilder:
    """Clean Tseitin gate encoder for Boolean circuits."""

    def __init__(self) -> None:
        self.num_vars: int = 0
        self.clauses: List[Clause] = []

    def new_var(self) -> int:
        self.num_vars += 1
        return self.num_vars

    def new_vars(self, k: int) -> List[int]:
        return [self.new_var() for _ in range(k)]

    def add_unit(self, lit: int) -> None:
        self.clauses.append((lit,))

    def add_and(self, a: int, b: int) -> int:
        """z <-> (a AND b)."""
        z = self.new_var()
        self.clauses.append((-z, a))
        self.clauses.append((-z, b))
        self.clauses.append((z, -a, -b))
        return z

    def add_or(self, a: int, b: int) -> int:
        """z <-> (a OR b)."""
        z = self.new_var()
        self.clauses.append((z, -a))
        self.clauses.append((z, -b))
        self.clauses.append((-z, a, b))
        return z

    def add_xor2(self, a: int, b: int) -> int:
        """z <-> (a XOR b)."""
        z = self.new_var()
        self.clauses.append((-z, -a, -b))
        self.clauses.append((-z, a, b))
        self.clauses.append((z, -a, b))
        self.clauses.append((z, a, -b))
        return z

    def add_xor3(self, a: int, b: int, c: int) -> int:
        """z <-> (a XOR b XOR c) directly as 4-var XOR (8 clauses)."""
        z = self.new_var()
        vs = (z, a, b, c)
        for bits in itertools.product((0, 1), repeat=4):
            if sum(bits) % 2 == 1:
                self.clauses.append(tuple(-v if bit == 1 else v for v, bit in zip(vs, bits)))
        return z

    def add_maj3(self, a: int, b: int, c: int) -> int:
        """z <-> MAJ(a, b, c) (carry out of full adder, 6 clauses)."""
        z = self.new_var()
        # z=1 if >=2 inputs are 1
        self.clauses.append((z, -a, -b))
        self.clauses.append((z, -a, -c))
        self.clauses.append((z, -b, -c))
        # z=0 if >=2 inputs are 0
        self.clauses.append((-z, a, b))
        self.clauses.append((-z, a, c))
        self.clauses.append((-z, b, c))
        return z

    def add_half_adder(self, a: int, b: int) -> Tuple[int, int]:
        return self.add_xor2(a, b), self.add_and(a, b)

    def add_full_adder(self, a: int, b: int, c: int) -> Tuple[int, int]:
        return self.add_xor3(a, b, c), self.add_maj3(a, b, c)


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for d in range(2, int(math.isqrt(n)) + 1):
        if n % d == 0:
            return False
    return True


def generate_factorization(target: int) -> Benchmark:
    """
    Encode p * q == target with 2 <= p <= isqrt(target), 2 <= q <= target // 2
    using an exact Tseitin binary Wallace-tree / column-reduction multiplier!
    - SAT if target is composite (model recovers exact nontrivial factors p, q).
    - UNSAT if target is prime (rigorously proves no nontrivial factors exist).
    """
    assert target >= 4
    w_p = max(2, int(math.isqrt(target)).bit_length())
    w_q = max(2, (target // 2).bit_length())
    out_bits = w_p + w_q

    cb = CircuitCNFBuilder()
    p_vars = cb.new_vars(w_p)
    q_vars = cb.new_vars(w_q)

    # Non-triviality: p >= 2 and q >= 2 (at least one bit above LSB is 1)
    cb.clauses.append(tuple(p_vars[1:]))
    cb.clauses.append(tuple(q_vars[1:]))

    # Partial product matrix columns: col[k] holds wires of weight 2^k
    cols: List[List[int]] = [[] for _ in range(out_bits + 2)]
    for i in range(w_p):
        for j in range(w_q):
            pp = cb.add_and(p_vars[i], q_vars[j])
            cols[i + j].append(pp)

    # Column-by-column Wallace reduction to single output bit per column
    prod_vars: List[int] = []
    for k in range(out_bits):
        while len(cols[k]) >= 3:
            a = cols[k].pop(0)
            b = cols[k].pop(0)
            c = cols[k].pop(0)
            s, carry = cb.add_full_adder(a, b, c)
            cols[k].append(s)
            cols[k + 1].append(carry)
        if len(cols[k]) == 2:
            a = cols[k].pop(0)
            b = cols[k].pop(0)
            s, carry = cb.add_half_adder(a, b)
            cols[k].append(s)
            cols[k + 1].append(carry)
        assert len(cols[k]) == 1
        prod_vars.append(cols[k][0])

    # Any leftover carry in column out_bits must be 0
    for c_wire in cols[out_bits]:
        cb.add_unit(-c_wire)

    # Clamp output bits to binary representation of target
    for k in range(out_bits):
        bit = (target >> k) & 1
        cb.add_unit(prod_vars[k] if bit == 1 else -prod_vars[k])

    expected = "UNSAT" if is_prime(target) else "SAT"

    def verify(model: Dict[int, int]) -> Tuple[bool, str]:
        p_val = sum((model.get(p_vars[i], 0) << i) for i in range(w_p))
        q_val = sum((model.get(q_vars[j], 0) << j) for j in range(w_q))
        ok = (2 <= p_val < target) and (2 <= q_val < target) and (p_val * q_val == target)
        return ok, f"{p_val} * {q_val} = {p_val * q_val} (target {target})"

    tag = "Primality" if expected == "UNSAT" else "Factor"
    return Benchmark(
        name=f"{tag} M={target}",
        category="Factorization",
        num_vars=cb.num_vars,
        clauses=canonicalize_clauses(cb.clauses),
        expected=expected,
        domain_verify=verify,
        description=f"Binary multiplier CNF ({w_p}b x {w_q}b = {target})",
    )


# ============================================================================
# 4. MINI-SPN CIPHER CRYPTANALYSIS (PRESENT 4-BIT NONLINEAR S-BOX)
# ============================================================================

PRESENT_SBOX = [0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD,
                0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2]

# Exact minimal prime-implicant CNF cache for PRESENT S-box (8 vars: x0..x3, y0..y3)
_SBOX_MINIMAL_CNF_CACHE: Optional[List[Tuple[Tuple[int, bool], ...]]] = None


def _compute_minimal_sbox_cnf(sbox: Sequence[int]) -> List[Tuple[Tuple[int, bool], ...]]:
    """
    Compute exact minimal CNF for 4-bit S-box y = S(x) via Quine-McCluskey prime implicants
    on the 240 forbidden 8-bit tuples (x0..x3, y0..y3).
    Returns list of clauses as tuples of (var_idx_0_to_7, is_pos).
    """
    # Forbidden points: mask = 8-bit int, valid iff (y == sbox[x])
    forbidden = set()
    for x in range(16):
        y_ok = sbox[x]
        for y in range(16):
            if y != y_ok:
                forbidden.add(x | (y << 4))

    # Represent cube as (val_bits, care_mask) covering all z with (z & care_mask) == val_bits
    # Find all prime implicants of forbidden set
    cur: Set[Tuple[int, int]] = {(z, 0xFF) for z in forbidden}
    primes: Set[Tuple[int, int]] = set()
    while cur:
        nxt: Set[Tuple[int, int]] = set()
        used: Set[Tuple[int, int]] = set()
        by_mask: Dict[int, List[int]] = defaultdict(list)
        for v, m in cur:
            by_mask[m].append(v)
        for m, vals in by_mask.items():
            vset = set(vals)
            for v in vals:
                for b in range(8):
                    bit = 1 << b
                    if (m & bit) and not (v & bit):
                        partner = v | bit
                        if partner in vset:
                            used.add((v, m))
                            used.add((partner, m))
                            nxt.add((v, m ^ bit))
        for item in cur:
            if item not in used:
                primes.add(item)
        cur = nxt

    # Greedy set cover of forbidden points by largest cubes (shortest clauses)
    prime_list = sorted(primes, key=lambda pm: (pm[1].bit_count(), pm[0]))
    prime_cov: List[Set[int]] = []
    for v, m in prime_list:
        cov = {z for z in forbidden if (z & m) == v}
        prime_cov.append(cov)

    uncovered = set(forbidden)
    chosen_cubes: List[Tuple[int, int]] = []
    while uncovered:
        best_i = max(
            range(len(prime_list)),
            key=lambda i: (len(prime_cov[i] & uncovered), -prime_list[i][1].bit_count()),
        )
        chosen_cubes.append(prime_list[best_i])
        uncovered -= prime_cov[best_i]

    # Convert each forbidden cube (v, m) into a clause forbidding (z & m) == v:
    # if bit b is in m and v has bit b=1 -> literal is ~var_b (False)
    # if bit b is in m and v has bit b=0 -> literal is +var_b (True)
    cnf_patterns: List[Tuple[Tuple[int, bool], ...]] = []
    for v, m in chosen_cubes:
        lits = []
        for b in range(8):
            if (m >> b) & 1:
                bit_val = (v >> b) & 1
                lits.append((b, bit_val == 0))
        cnf_patterns.append(tuple(lits))

    # Soundness assertion on all 256 (x, y) pairs
    for x in range(16):
        for y in range(16):
            z = x | (y << 4)
            sat = all(
                any((((z >> b) & 1) == 1) == pos for b, pos in cl)
                for cl in cnf_patterns
            )
            assert sat == (y == sbox[x]), "S-box CNF encoding bug!"
    return cnf_patterns


def get_present_sbox_cnf() -> List[Tuple[Tuple[int, bool], ...]]:
    global _SBOX_MINIMAL_CNF_CACHE
    if _SBOX_MINIMAL_CNF_CACHE is None:
        _SBOX_MINIMAL_CNF_CACHE = _compute_minimal_sbox_cnf(PRESENT_SBOX)
    return _SBOX_MINIMAL_CNF_CACHE


class MiniSPN:
    """
    Toy SPN block cipher with block_bits in {8, 12} (2 or 3 4-bit PRESENT S-boxes),
    master key of size block_bits, linear bit permutation, and cyclic key schedule.
    """

    def __init__(self, block_bits: int, rounds: int):
        assert block_bits in (8, 12)
        self.block_bits = block_bits
        self.n_nibbles = block_bits // 4
        self.rounds = rounds
        # Bit permutation P: sends bit i -> perm[i]
        # Designed so each nibble fans out across all nibbles (full diffusion!)
        if block_bits == 8:
            # 2 nibbles: bits 0,2,4,6 go to nibble 0; 1,3,5,7 to nibble 1 -> swap halves across bits
            self.perm = [0, 4, 1, 5, 2, 6, 3, 7]
        else:
            # 12 bits = 3 nibbles: standard transpose (bit b of nibble n -> bit n of nibble b%3)
            self.perm = [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]
        assert sorted(self.perm) == list(range(block_bits))
        self.round_consts = [((r * 0x5B + 0x13) & ((1 << block_bits) - 1)) for r in range(rounds + 1)]

    def round_key(self, master_key: int, r: int) -> int:
        # Cyclic left rotation by 3*r bits XOR round constant
        b = self.block_bits
        shift = (3 * r) % b
        mask = (1 << b) - 1
        rot = ((master_key << shift) | (master_key >> (b - shift))) & mask
        return rot ^ self.round_consts[r]

    def encrypt(self, pt: int, master_key: int) -> int:
        state = pt
        for r in range(self.rounds):
            # AddRoundKey
            state ^= self.round_key(master_key, r)
            # SubNibbles
            nxt = 0
            for nib in range(self.n_nibbles):
                x = (state >> (4 * nib)) & 0xF
                y = PRESENT_SBOX[x]
                nxt |= (y << (4 * nib))
            state = nxt
            # BitPerm (all rounds except last)
            if r < self.rounds - 1:
                pstate = 0
                for i in range(self.block_bits):
                    if (state >> i) & 1:
                        pstate |= (1 << self.perm[i])
                state = pstate
        # Final whitening key
        state ^= self.round_key(master_key, self.rounds)
        return state

    def encode_encryption_cnf(
        self,
        cb: CircuitCNFBuilder,
        pt_vars: List[int],
        key_vars: List[int],
    ) -> List[int]:
        """Encode ct_vars = Encrypt(pt_vars, key_vars) into cb, returning ct_vars."""
        sbox_cnf = get_present_sbox_cnf()
        b = self.block_bits
        state = list(pt_vars)

        def add_round_key_layer(st: List[int], r: int) -> List[int]:
            shift = (3 * r) % b
            rc = self.round_consts[r]
            out = []
            for i in range(b):
                # bit i of rotated key comes from master key bit (i - shift) % b
                k_bit_var = key_vars[(i - shift) % b]
                rc_bit = (rc >> i) & 1
                # z = st[i] XOR k_bit_var XOR rc_bit
                z = cb.new_var()
                # If rc_bit == 0: z ^ st[i] ^ k == 0; if rc_bit == 1: z ^ st[i] ^ k == 1
                vs = (z, st[i], k_bit_var)
                for bits in itertools.product((0, 1), repeat=3):
                    if (sum(bits) % 2) != rc_bit:
                        cb.clauses.append(tuple(-v if bit == 1 else v for v, bit in zip(vs, bits)))
                out.append(z)
            return out

        for r in range(self.rounds):
            state = add_round_key_layer(state, r)
            # SubNibbles
            after_s: List[int] = [0] * b
            for nib in range(self.n_nibbles):
                in_nib = state[4 * nib : 4 * nib + 4]
                out_nib = cb.new_vars(4)
                wires = in_nib + out_nib
                for pat in sbox_cnf:
                    cb.clauses.append(tuple(wires[idx] if pos else -wires[idx] for idx, pos in pat))
                after_s[4 * nib : 4 * nib + 4] = out_nib
            state = after_s
            # BitPerm (free wire rewiring!)
            if r < self.rounds - 1:
                pstate = [0] * b
                for i in range(b):
                    pstate[self.perm[i]] = state[i]
                state = pstate

        state = add_round_key_layer(state, self.rounds)
        return state


def generate_spn_key_recovery(
    block_bits: int,
    rounds: int,
    seed: int = 2026,
    n_pairs: int = 2,
) -> Benchmark:
    """Known-plaintext key recovery attack on Mini-SPN (SAT)."""
    rng = random.Random(seed)
    cipher = MiniSPN(block_bits, rounds)
    mask = (1 << block_bits) - 1
    secret_key = rng.randint(1, mask)
    pairs: List[Tuple[int, int]] = []
    seen_p: Set[int] = set()
    while len(pairs) < n_pairs:
        pt = rng.randint(0, mask)
        if pt in seen_p:
            continue
        seen_p.add(pt)
        ct = cipher.encrypt(pt, secret_key)
        pairs.append((pt, ct))

    cb = CircuitCNFBuilder()
    key_vars = cb.new_vars(block_bits)

    for pt, ct in pairs:
        pt_vars = cb.new_vars(block_bits)
        for i in range(block_bits):
            cb.add_unit(pt_vars[i] if ((pt >> i) & 1) else -pt_vars[i])
        ct_vars = cipher.encode_encryption_cnf(cb, pt_vars, key_vars)
        for i in range(block_bits):
            cb.add_unit(ct_vars[i] if ((ct >> i) & 1) else -ct_vars[i])

    def verify(model: Dict[int, int]) -> Tuple[bool, str]:
        k_val = sum((model.get(key_vars[i], 0) << i) for i in range(block_bits))
        for pt, ct in pairs:
            got = cipher.encrypt(pt, k_val)
            if got != ct:
                return False, f"Key 0x{k_val:x}: E(0x{pt:x})=0x{got:x} != 0x{ct:x}"
        match = "exact" if k_val == secret_key else "equiv"
        return True, f"Recovered key=0x{k_val:0{block_bits//4}x} ({match}), verified {len(pairs)} (P,C) pairs"

    return Benchmark(
        name=f"SPN-{block_bits}b {rounds}R KeyRec",
        category="Cryptanalysis",
        num_vars=cb.num_vars,
        clauses=canonicalize_clauses(cb.clauses),
        expected="SAT",
        domain_verify=verify,
        description=f"{rounds}-round {block_bits}-bit SPN key recovery ({n_pairs} P/C pairs)",
    )


def generate_spn_impossible_diff(block_bits: int = 8, rounds: int = 2) -> Benchmark:
    """
    Cryptanalytic UNSAT: prove that a specific differential (delta_in -> delta_out)
    is IMPOSSIBLE across ALL keys K and ALL plaintexts P for a 2-round SPN!
    We first find a genuinely impossible differential (0 solutions over all 2^(2*block_bits)
    (P, K) pairs) deterministically.
    """
    assert block_bits == 8 and rounds == 2
    cipher = MiniSPN(block_bits, rounds)

    # Check single-bit input difference delta_in = 0x01 and find an impossible delta_out
    # over ALL (P, K) in {0..255} x {0..255} (only 65536 pairs, instant exact check!)
    delta_in = 0x01
    reachable_out: Set[int] = set()
    for k in range(256):
        for p in range(256):
            c1 = cipher.encrypt(p, k)
            c2 = cipher.encrypt(p ^ delta_in, k)
            reachable_out.add(c1 ^ c2)
    impossible_outs = [d for d in range(1, 256) if d not in reachable_out]
    assert impossible_outs, "No impossible differential found!"
    delta_out = impossible_outs[0]

    cb = CircuitCNFBuilder()
    key_vars = cb.new_vars(block_bits)
    pt1_vars = cb.new_vars(block_bits)
    # pt2_vars = pt1_vars XOR delta_in (pure unit/negation rewiring!)
    pt2_vars = [(-pt1_vars[i] if ((delta_in >> i) & 1) else pt1_vars[i]) for i in range(block_bits)]
    # Wait: negative literals inside circuit builder's add_xor/sbox work seamlessly if we create explicit vars
    pt2_clean = cb.new_vars(block_bits)
    for i in range(block_bits):
        if (delta_in >> i) & 1:
            # pt2 = ~pt1
            cb.clauses.append((pt1_vars[i], pt2_clean[i]))
            cb.clauses.append((-pt1_vars[i], -pt2_clean[i]))
        else:
            # pt2 = pt1
            cb.clauses.append((-pt1_vars[i], pt2_clean[i]))
            cb.clauses.append((pt1_vars[i], -pt2_clean[i]))

    ct1_vars = cipher.encode_encryption_cnf(cb, pt1_vars, key_vars)
    ct2_vars = cipher.encode_encryption_cnf(cb, pt2_clean, key_vars)

    # Enforce ct1 XOR ct2 == delta_out
    for i in range(block_bits):
        if (delta_out >> i) & 1:
            cb.clauses.append((ct1_vars[i], ct2_vars[i]))
            cb.clauses.append((-ct1_vars[i], -ct2_vars[i]))
        else:
            cb.clauses.append((-ct1_vars[i], ct2_vars[i]))
            cb.clauses.append((ct1_vars[i], -ct2_vars[i]))

    return Benchmark(
        name=f"SPN-8b 2R ImpDiff",
        category="Cryptanalysis",
        num_vars=cb.num_vars,
        clauses=canonicalize_clauses(cb.clauses),
        expected="UNSAT",
        domain_verify=None,
        description=f"Prove differential 0x{delta_in:02x}->0x{delta_out:02x} impossible over all (P,K)",
    )


def generate_spn_no_collision(block_bits: int = 8, rounds: int = 2, fixed_key: int = 0xA5) -> Benchmark:
    """
    Cryptanalytic UNSAT: prove collision-freeness (bijectivity) of Mini-SPN for fixed key K:
    Does there exist P1 != P2 with E_K(P1) == E_K(P2)? (UNSAT!)
    """
    cipher = MiniSPN(block_bits, rounds)
    cb = CircuitCNFBuilder()
    key_vars = cb.new_vars(block_bits)
    for i in range(block_bits):
        cb.add_unit(key_vars[i] if ((fixed_key >> i) & 1) else -key_vars[i])

    pt1_vars = cb.new_vars(block_bits)
    pt2_vars = cb.new_vars(block_bits)
    # P1 != P2: at least one bit differs -> diff_i = pt1_i XOR pt2_i, OR_i diff_i = 1
    diff_vars = [cb.add_xor2(pt1_vars[i], pt2_vars[i]) for i in range(block_bits)]
    cb.clauses.append(tuple(diff_vars))

    ct1_vars = cipher.encode_encryption_cnf(cb, pt1_vars, key_vars)
    ct2_vars = cipher.encode_encryption_cnf(cb, pt2_vars, key_vars)

    # E_K(P1) == E_K(P2)
    for i in range(block_bits):
        cb.clauses.append((-ct1_vars[i], ct2_vars[i]))
        cb.clauses.append((ct1_vars[i], -ct2_vars[i]))

    return Benchmark(
        name=f"SPN-{block_bits}b {rounds}R NoColl",
        category="Cryptanalysis",
        num_vars=cb.num_vars,
        clauses=canonicalize_clauses(cb.clauses),
        expected="UNSAT",
        domain_verify=None,
        description=f"Prove no collision P1!=P2 with E_K(P1)=E_K(P2) for {rounds}R {block_bits}b SPN",
    )


# ============================================================================
# 5. CONTROL BOSSES FROM TRACKS 1-14
# ============================================================================

def _generate_random_3regular_graph(num_vertices: int, seed: int) -> List[Tuple[int, int]]:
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
    raise RuntimeError("Failed to generate 3-regular graph")


def generate_lifted_tseitin_and3(num_vertices: int = 20, k_lifted: int = 30, seed: int = 42) -> Benchmark:
    """Boss 1 (Track 5/6): T(20, f) o_30 AND_3 (90 vars, UNSAT)."""
    edges = _generate_random_3regular_graph(num_vertices, seed)
    rng = random.Random(seed + 2000)
    edge_order = list(range(len(edges)))
    rng.shuffle(edge_order)
    chosen_set = set(edge_order[:k_lifted])

    next_var = 1
    edge_vars: Dict[int, List[int]] = {}
    for ei in range(len(edges)):
        if ei in chosen_set:
            edge_vars[ei] = list(range(next_var, next_var + 3))
            next_var += 3
        else:
            edge_vars[ei] = [next_var]
            next_var += 1

    incident: Dict[int, List[int]] = defaultdict(list)
    for ei, (u, v) in enumerate(edges):
        incident[u].append(ei)
        incident[v].append(ei)

    rng_c = random.Random(seed + 1000)
    charges = [rng_c.randint(0, 1) for _ in range(num_vertices)]
    if sum(charges) % 2 == 0:
        charges[0] ^= 1

    clauses: List[Clause] = []
    for v in range(num_vertices):
        groups = [edge_vars[ei] for ei in incident[v]]
        rhs = charges[v]
        for bits in itertools.product((0, 1), repeat=3):
            if sum(bits) % 2 == (rhs % 2):
                continue
            disjunct_cnfs = []
            for grp, b in zip(groups, bits):
                if len(grp) == 1:
                    x = grp[0]
                    disjunct_cnfs.append([(-x,)] if b == 1 else [(x,)])
                else:
                    if b == 1:
                        disjunct_cnfs.append([tuple(-u for u in grp)])
                    else:
                        disjunct_cnfs.append([(u,) for u in grp])
            for combo in itertools.product(*disjunct_cnfs):
                lits: List[int] = []
                for part in combo:
                    lits.extend(part)
                clauses.append(tuple(lits))

    return Benchmark(
        name=f"T({num_vertices},f) o_{k_lifted} AND_3",
        category="Control Boss",
        num_vars=next_var - 1,
        clauses=canonicalize_clauses(clauses),
        expected="UNSAT",
        description="Cubic-lifted Tseitin (90 vars, UNSAT; Track 5/6 boss)",
    )


def generate_mycielski_m5() -> Benchmark:
    """Boss 2 (Track 12/13): 3-Coloring of Mycielski M5 (23 verts, 71 edges, chi=5, UNSAT)."""
    # Grotzsch M4
    e4 = set()
    for k in range(5):
        u, v = k, (k + 1) % 5
        e4.add((min(u, v), max(u, v)))
    for k in range(5):
        s = 5 + k
        for nb in ((k - 1) % 5, (k + 1) % 5):
            e4.add((min(s, nb), max(s, nb)))
    for k in range(5):
        e4.add((5 + k, 10))
    # Mycielski step -> M5
    n4 = 11
    e5 = set(e4)
    for u, v in e4:
        e5.add((min(u, n4 + v), max(u, n4 + v)))
        e5.add((min(v, n4 + u), max(v, n4 + u)))
    apex = 2 * n4
    for i in range(n4):
        e5.add((n4 + i, apex))
    n5 = 2 * n4 + 1
    edges = sorted(e5)

    clauses: List[Clause] = []
    for v in range(n5):
        clauses.append((3 * v + 1, 3 * v + 2, 3 * v + 3))
    for u, v in edges:
        for c in range(3):
            clauses.append((-(3 * u + c + 1), -(3 * v + c + 1)))

    return Benchmark(
        name="Mycielski M5 (3-COL)",
        category="Control Boss",
        num_vars=3 * n5,
        clauses=clauses,
        expected="UNSAT",
        description="3-coloring of Mycielski M5 (69 vars, 236 cl, triangle-free, chi=5)",
    )


def generate_php(n_holes: int = 8) -> Benchmark:
    """Boss 3 (Track 4): Pigeonhole Principle PHP_8 (9 pigeons -> 8 holes, UNSAT)."""
    n_pigeons = n_holes + 1

    def vid(p: int, h: int) -> int:
        return p * n_holes + h + 1

    clauses: List[Clause] = []
    for p in range(n_pigeons):
        clauses.append(tuple(vid(p, h) for h in range(n_holes)))
    for h in range(n_holes):
        for p1 in range(n_pigeons):
            for p2 in range(p1 + 1, n_pigeons):
                clauses.append((-vid(p1, h), -vid(p2, h)))

    return Benchmark(
        name=f"PHP_{n_holes}",
        category="Control Boss",
        num_vars=n_pigeons * n_holes,
        clauses=clauses,
        expected="UNSAT",
        description=f"Pigeonhole Principle {n_pigeons}->{n_holes} (UNSAT)",
    )


def generate_random_3sat_raw(n_vars: int, ratio: float, seed: int) -> List[Clause]:
    rng = random.Random(seed)
    m = int(round(n_vars * ratio))
    clauses: List[Clause] = []
    seen: Set[Clause] = set()
    while len(clauses) < m:
        vs = sorted(rng.sample(range(1, n_vars + 1), 3))
        cl = tuple(v if rng.random() < 0.5 else -v for v in vs)
        if cl not in seen:
            seen.add(cl)
            clauses.append(cl)
    return clauses


def generate_rand3sat_unsat_n50(seed: int = 5104) -> Benchmark:
    """Boss 4 (Track 14): Random 3-SAT UNSAT at n=50, alpha=4.26."""
    clauses = generate_random_3sat_raw(50, 4.26, seed)
    return Benchmark(
        name="Rand 3-SAT n=50 (UNSAT)",
        category="Control Boss",
        num_vars=50,
        clauses=clauses,
        expected="UNSAT",
        description=f"Random 3-SAT n=50, alpha=4.26, seed={seed} (Track 14 FL2 boss)",
    )


def generate_rand3sat_sat_n300(seed: int = 64000) -> Benchmark:
    """Boss 5 (Track 9): Random 3-SAT SAT at n=300, alpha=4.20."""
    rng = random.Random(seed)
    m = int(round(300 * 4.20))
    raw = [tuple(v if rng.random() < 0.5 else -v for v in rng.sample(range(1, 301), 3)) for _ in range(m)]
    clauses = canonicalize_clauses(raw)

    def verify(model: Dict[int, int]) -> Tuple[bool, str]:
        ok = verify_cnf(clauses, model)
        return ok, f"Satisfies all {len(clauses)}/{len(clauses)} clauses on n=300"

    return Benchmark(
        name="Rand 3-SAT n=300 (SAT)",
        category="Control Boss",
        num_vars=300,
        clauses=clauses,
        expected="SAT",
        domain_verify=verify,
        description=f"Random 3-SAT n=300, alpha=4.20, seed={seed} (Track 9 SID boss)",
    )


def build_all_benchmarks() -> List[Benchmark]:
    """Build the complete Track 15 benchmark suite."""
    return [
        # 1. Ramsey Numbers
        generate_ramsey(5, 3, 3),
        generate_ramsey(6, 3, 3),
        generate_ramsey(8, 3, 4),
        generate_ramsey(9, 3, 4),

        # 2. Van der Waerden Numbers
        generate_vdw(8, 3),
        generate_vdw(9, 3),
        generate_vdw(28, 4),
        generate_vdw(34, 4),
        generate_vdw(35, 4),

        # 3. Binary Multiplier Factorization & Primality
        generate_factorization(143),
        generate_factorization(221),
        generate_factorization(899),
        generate_factorization(64507),    # 251 * 257 (16-bit semiprime!)
        generate_factorization(256027),   # 503 * 509 (18-bit semiprime!)
        generate_factorization(101),
        generate_factorization(257),
        generate_factorization(65521),    # 16-bit prime!

        # 4. Mini-SPN Cryptanalysis (PRESENT 4-bit S-box)
        generate_spn_key_recovery(8, 2, seed=2026, n_pairs=2),
        generate_spn_key_recovery(8, 3, seed=2027, n_pairs=2),
        generate_spn_key_recovery(12, 3, seed=2028, n_pairs=2),
        generate_spn_key_recovery(12, 4, seed=2029, n_pairs=2),
        generate_spn_no_collision(8, 2, fixed_key=0xA5),
        generate_spn_impossible_diff(8, 2),

        # 5. Canonical Control Bosses (Tracks 4-14)
        generate_lifted_tseitin_and3(20, 30, seed=42),
        generate_mycielski_m5(),
        generate_php(8),
        generate_rand3sat_unsat_n50(seed=5104),
        generate_rand3sat_sat_n300(seed=64000),
    ]


if __name__ == "__main__":
    bms = build_all_benchmarks()
    print(f"Built {len(bms)} benchmarks:")
    for b in bms:
        print(f"  [{b.category:<15}] {b.name:<26} n={b.num_vars:>4}, m={len(b.clauses):>5}, exp={b.expected:<5} | {b.description}")
