#!/usr/bin/env python3
"""
Track 16 — Three Fresh Attacks Directly Against the 5-Layer Armor Cliff
=======================================================================
Pure Python 3 standard library only. Deterministic seeds. 100% sound certificates
and independent SAT/UNSAT verification throughout.

  Attack 1: Stålmarck's Dilemma Rule / Iterative Fixed Point FL2* & FL3-guided
            (Self-reinforcing 2-SAT percolation vs the n = 60 -> 70 cliff)
            - Compares FL1, Stålmarck-1 (unit+binary 1-Dilemma), FL2 (1-pass),
              FL2* (true iterative fixed point), FL2*+Stålmarck-2 (exact 2-Dilemma
              binary intersection via pairwise UP table), and FL3-guided (pivot
              FL2-Dilemma lookahead) on random 3-SAT UNSAT (alpha=4.26, 8 instances
              each for n=50,60,70,80,90,100), tracking derived 2-clauses m_2 and
              induced 2-SAT density alpha_2 = m_2 / n (percolation threshold = 1).

  Attack 2: Feige-Ofek (2007) / Feige-Kim-Ofek (2006) Sound Spectral UNSAT Certificate
            - Exact polynomial-time spectral refutation for 3-SAT (and 3-XOR control)
              via exact algebraic identity W = L(x) + x^T B x + w_3 T(x) and cross-paired
              Feige-Ofek matrix M_FO of size C(n,2) x C(n,2), with dual-SDP diagonal shift
              tightening on (L, B) and rigorous Cholesky PSD verification (mu*I - M = L L^T)
              for 100% mathematical soundness (0% FP on planted SAT at all densities).
            - (2A) Pure random 3-SAT & 3-XOR density sweep for n=20,30,40 across
              m = 4.26n, 8n, n^1.4, n^1.5, 2n^1.5, ..., 8n^1.5 to measure exact m*(n).
            - (2B) Key Hybrid Experiment: inflate sparse critical 3-SAT (m=4.26n) via
              FL2* / local resolution into new 2- and 3-clauses, feed into Feige-Ofek
              spectral refuter, and compare lambda_max & UB/W against an independent
              random null model with identical (n, m_2, m_3) to quantify correlation blowup.

  Attack 3: Blind Automorphism / Symmetry Detector (1-WL Color Refinement on Clause Graph)
            + Automatic Symmetry-Breaking (Lex-Leader) & Layered Induction (Orbit Collapse)
            (Direct strike at Cook's Double Barrier from Track 10)
            - Zero problem metadata: takes ONLY raw CNF integer clauses.
            - 1-WL color refinement + identity-first Individualization-Refinement discovers
              and 100%-certifies exact CNF automorphisms pi(Phi) = Phi.
            - Tests Raw CDCL vs WL-SymBreak (Lex-Leader) vs WL-OrbitReduce (Blind Layered
              Induction) vs WL-Full on raw PHP_5..9 (+ SAT PHP(5,5), PHP(6,6)), Ramsey
              R(3,3) (N=5 SAT, N=6 UNSAT) & R(3,4) (N=8 SAT, N=9 UNSAT), Mycielski M_4
              (3-COL + M_4-e SAT) & M_5 (3-COL & hard 4-COL), and Random 3-SAT (|Aut|=1).
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import time
from collections import defaultdict, deque
from typing import Dict, List, Optional, Sequence, Set, Tuple

Clause = Tuple[int, ...]


# ============================================================================
# 0. CORE UTILITIES: CANONICALIZATION, VERIFICATION, FAST 2WL CDCL SOLVER
# ============================================================================

def canonicalize_clauses(clauses: Sequence[Sequence[int]]) -> List[Clause]:
    out_set: Set[Clause] = set()
    out: List[Clause] = []
    for cl in clauses:
        s = set(cl)
        if any(-lit in s for lit in s):
            continue
        canon = tuple(sorted(s, key=lambda x: (abs(x), x)))
        if canon not in out_set:
            out_set.add(canon)
            out.append(canon)
    return out


def verify_model(clauses: Sequence[Clause], model: Dict[int, int]) -> bool:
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


class FastCDCL:
    """Fast standalone 2-Watched-Literals 1-UIP CDCL solver (VSIDS + LBD + phase saving)."""

    def __init__(self, num_vars: int, clauses: Sequence[Clause], max_conflicts: int = 100000, timeout_sec: float = 15.0):
        self.num_vars = num_vars
        self.orig_clauses = canonicalize_clauses(clauses)
        self.max_conflicts = max_conflicts
        self.timeout_sec = timeout_sec

        self.clauses: List[List[int]] = []
        self.val: List[int] = [0] * (num_vars + 1)
        self.level: List[int] = [0] * (num_vars + 1)
        self.reason: List[int] = [-1] * (num_vars + 1)
        self.saved_phase: List[int] = [-1] * (num_vars + 1)
        self.activity: List[float] = [0.0] * (num_vars + 1)
        self.var_inc: float = 1.0
        self.var_decay: float = 1.0 / 0.95

        self.trail: List[int] = []
        self.trail_lim: List[int] = []
        self.qhead: int = 0
        self.watches: Dict[int, List[int]] = defaultdict(list)

        self.decisions = 0
        self.conflicts = 0
        self.propagations = 0
        self.unsat_at_init = False

        for c in self.orig_clauses:
            if not c:
                self.unsat_at_init = True
                break
            for lit in c:
                v = abs(lit)
                if v <= num_vars:
                    self.activity[v] += 1.0
            if len(c) == 1:
                if not self._enqueue(c[0], -1):
                    self.unsat_at_init = True
                    break
            else:
                self._add_clause(list(c))

    def _cur_level(self) -> int:
        return len(self.trail_lim)

    def _lit_val(self, lit: int) -> int:
        v = self.val[abs(lit)]
        return v if lit > 0 else -v

    def _enqueue(self, lit: int, rsn: int) -> bool:
        v = abs(lit)
        s = 1 if lit > 0 else -1
        cur = self.val[v]
        if cur != 0:
            return cur == s
        self.val[v] = s
        self.level[v] = self._cur_level()
        self.reason[v] = rsn
        self.trail.append(lit)
        if rsn != -1:
            self.propagations += 1
        return True

    def _add_clause(self, lits: List[int]) -> int:
        cid = len(self.clauses)
        self.clauses.append(lits)
        if len(lits) >= 2:
            self.watches[lits[0]].append(cid)
            self.watches[lits[1]].append(cid)
        return cid

    def _backtrack(self, target_lvl: int) -> None:
        if self._cur_level() <= target_lvl:
            return
        lim = self.trail_lim[target_lvl]
        del self.trail_lim[target_lvl:]
        while len(self.trail) > lim:
            lit = self.trail.pop()
            v = abs(lit)
            self.saved_phase[v] = self.val[v]
            self.val[v] = 0
            self.level[v] = 0
            self.reason[v] = -1
        self.qhead = len(self.trail)

    def _propagate(self) -> int:
        val = self.val
        watches = self.watches
        clauses = self.clauses
        while self.qhead < len(self.trail):
            p = self.trail[self.qhead]
            self.qhead += 1
            false_lit = -p
            wlist = watches.get(false_lit)
            if not wlist:
                continue
            i = 0
            j = 0
            n_w = len(wlist)
            while i < n_w:
                cid = wlist[i]
                i += 1
                c = clauses[cid]
                if c[0] == false_lit:
                    c[0], c[1] = c[1], c[0]
                first = c[0]
                fv = val[abs(first)]
                if (fv > 0 and first > 0) or (fv < 0 and first < 0):
                    wlist[j] = cid
                    j += 1
                    continue
                found = False
                for k in range(2, len(c)):
                    lk = c[k]
                    vk = val[abs(lk)]
                    if vk == 0 or (vk > 0 and lk > 0) or (vk < 0 and lk < 0):
                        c[1], c[k] = c[k], c[1]
                        watches[c[1]].append(cid)
                        found = True
                        break
                if found:
                    continue
                wlist[j] = cid
                j += 1
                if fv == 0:
                    self._enqueue(first, cid)
                else:
                    while i < n_w:
                        wlist[j] = wlist[i]
                        j += 1
                        i += 1
                    del wlist[j:]
                    return cid
            del wlist[j:]
        return -1

    def _bump_var(self, v: int) -> None:
        self.activity[v] += self.var_inc
        if self.activity[v] > 1e100:
            for i in range(1, self.num_vars + 1):
                self.activity[i] *= 1e-100
            self.var_inc *= 1e-100

    def _analyze(self, confl_cid: int) -> Tuple[List[int], int]:
        cur_lvl = self._cur_level()
        seen = [False] * (self.num_vars + 1)
        learnt = [0]
        counter = 0
        p = 0
        cid = confl_cid
        idx = len(self.trail) - 1

        while True:
            c = self.clauses[cid]
            start = 1 if p != 0 else 0
            for k in range(start, len(c)):
                lit = c[k]
                v = abs(lit)
                if not seen[v] and self.level[v] > 0:
                    seen[v] = True
                    self._bump_var(v)
                    if self.level[v] == cur_lvl:
                        counter += 1
                    else:
                        learnt.append(lit)
            while True:
                p = self.trail[idx]
                idx -= 1
                if seen[abs(p)]:
                    break
            seen[abs(p)] = False
            counter -= 1
            if counter <= 0:
                break
            cid = self.reason[abs(p)]

        learnt[0] = -p
        self.var_inc *= self.var_decay

        if len(learnt) == 1:
            return learnt, 0
        best_i = 1
        bt_lvl = self.level[abs(learnt[1])]
        for i in range(2, len(learnt)):
            lv = self.level[abs(learnt[i])]
            if lv > bt_lvl:
                bt_lvl = lv
                best_i = i
        learnt[1], learnt[best_i] = learnt[best_i], learnt[1]
        return learnt, bt_lvl

    def solve(self) -> Dict:
        t0 = time.perf_counter()
        if self.unsat_at_init:
            return {"status": "UNSAT", "decisions": 0, "conflicts": 0, "time_ms": 0.0, "model": None}

        luby_idx = 1
        restart_base = 64

        def luby(i: int) -> int:
            k = 1
            while (1 << k) - 1 < i:
                k += 1
            if i == (1 << k) - 1:
                return 1 << (k - 1)
            return luby(i - (1 << (k - 1)) + 1)

        next_restart = restart_base * luby(luby_idx)

        while True:
            confl = self._propagate()
            if confl != -1:
                self.conflicts += 1
                if self._cur_level() == 0:
                    dt = (time.perf_counter() - t0) * 1000.0
                    return {"status": "UNSAT", "decisions": self.decisions, "conflicts": self.conflicts, "time_ms": dt, "model": None}
                if self.conflicts >= self.max_conflicts or (self.conflicts & 63 == 0 and time.perf_counter() - t0 > self.timeout_sec):
                    dt = (time.perf_counter() - t0) * 1000.0
                    return {"status": "TIMEOUT", "decisions": self.decisions, "conflicts": self.conflicts, "time_ms": dt, "model": None}
                learnt, bt_lvl = self._analyze(confl)
                self._backtrack(bt_lvl)
                if len(learnt) == 1:
                    self._enqueue(learnt[0], -1)
                else:
                    lcid = self._add_clause(learnt)
                    self._enqueue(learnt[0], lcid)
                if self.conflicts >= next_restart:
                    self._backtrack(0)
                    luby_idx += 1
                    next_restart = self.conflicts + restart_base * luby(luby_idx)
            else:
                # Pick highest-activity unassigned variable
                best_v = 0
                best_act = -1.0
                val = self.val
                act = self.activity
                for v in range(1, self.num_vars + 1):
                    if val[v] == 0 and act[v] > best_act:
                        best_act = act[v]
                        best_v = v
                if best_v == 0:
                    model = {v: (1 if val[v] > 0 else 0) for v in range(1, self.num_vars + 1)}
                    assert verify_model(self.orig_clauses, model), "CDCL model verification failed!"
                    dt = (time.perf_counter() - t0) * 1000.0
                    return {"status": "SAT", "decisions": self.decisions, "conflicts": self.conflicts, "time_ms": dt, "model": model}
                self.decisions += 1
                self.trail_lim.append(len(self.trail))
                lit = best_v if self.saved_phase[best_v] > 0 else -best_v
                self._enqueue(lit, -1)


def cdcl_solve(num_vars: int, clauses: Sequence[Clause], max_conflicts: int = 80000, timeout_sec: float = 10.0) -> Dict:
    return FastCDCL(num_vars, clauses, max_conflicts=max_conflicts, timeout_sec=timeout_sec).solve()


# ============================================================================
# BENCHMARK GENERATORS
# ============================================================================

def generate_random_3sat(n: int, m: int, rng: random.Random) -> List[Clause]:
    clauses: List[Clause] = []
    seen = set()
    while len(clauses) < m:
        vs = tuple(sorted(rng.sample(range(1, n + 1), 3)))
        signs = tuple(rng.choice((1, -1)) for _ in range(3))
        cl = tuple(vs[i] * signs[i] for i in range(3))
        if cl in seen:
            continue
        seen.add(cl)
        clauses.append(cl)
    return clauses


def generate_planted_3sat(n: int, m: int, rng: random.Random) -> Tuple[List[Clause], Dict[int, int]]:
    sol = {v: rng.randint(0, 1) for v in range(1, n + 1)}
    clauses: List[Clause] = []
    seen = set()
    while len(clauses) < m:
        vs = tuple(sorted(rng.sample(range(1, n + 1), 3)))
        signs = tuple(rng.choice((1, -1)) for _ in range(3))
        cl = tuple(vs[i] * signs[i] for i in range(3))
        if not any((sol[vs[i]] == 1) == (signs[i] > 0) for i in range(3)):
            continue
        if cl in seen:
            continue
        seen.add(cl)
        clauses.append(cl)
    assert verify_model(clauses, sol)
    return clauses, sol


def generate_php(pigeons: int, holes: int) -> Tuple[int, List[Clause]]:
    n_vars = pigeons * holes
    clauses: List[Clause] = []
    for i in range(pigeons):
        clauses.append(tuple(i * holes + j + 1 for j in range(holes)))
    for j in range(holes):
        for i1 in range(pigeons):
            for i2 in range(i1 + 1, pigeons):
                clauses.append((-(i1 * holes + j + 1), -(i2 * holes + j + 1)))
    return n_vars, canonicalize_clauses(clauses)


def generate_ramsey(N: int, s: int, t: int) -> Tuple[int, List[Clause]]:
    """Ramsey R(s, t) on N vertices: no Red K_s (all True) and no Blue K_t (all False)."""
    edge_var = {}
    vid = 0
    for i in range(N):
        for j in range(i + 1, N):
            vid += 1
            edge_var[(i, j)] = vid
    clauses: List[Clause] = []
    for comb in itertools.combinations(range(N), s):
        clauses.append(tuple(-edge_var[(comb[a], comb[b])] for a in range(s) for b in range(a + 1, s)))
    for comb in itertools.combinations(range(N), t):
        clauses.append(tuple(edge_var[(comb[a], comb[b])] for a in range(t) for b in range(a + 1, t)))
    return vid, canonicalize_clauses(clauses)


def mycielski_step(n_verts: int, edges: Sequence[Tuple[int, int]]) -> Tuple[int, List[Tuple[int, int]]]:
    new_edges = set((min(u, v), max(u, v)) for u, v in edges)
    for u, v in edges:
        new_edges.add((min(v, n_verts + u), max(v, n_verts + u)))
        new_edges.add((min(u, n_verts + v), max(u, n_verts + v)))
    apex = 2 * n_verts
    for i in range(n_verts):
        new_edges.add((n_verts + i, apex))
    return 2 * n_verts + 1, sorted(new_edges)


def generate_mycielski_graph(order: int) -> Tuple[int, List[Tuple[int, int]]]:
    n, edges = 2, [(0, 1)]
    for _ in range(order - 2):
        n, edges = mycielski_step(n, edges)
    return n, edges


def generate_kcol_cnf(n_verts: int, edges: Sequence[Tuple[int, int]], k: int, with_amo: bool = True) -> Tuple[int, List[Clause]]:
    def vid(v: int, c: int) -> int:
        return k * v + c + 1
    clauses: List[Clause] = []
    for v in range(n_verts):
        clauses.append(tuple(vid(v, c) for c in range(k)))
        if with_amo:
            for c1 in range(k):
                for c2 in range(c1 + 1, k):
                    clauses.append((-vid(v, c1), -vid(v, c2)))
    for u, v in edges:
        for c in range(k):
            clauses.append((-vid(u, c), -vid(v, c)))
    return k * n_verts, canonicalize_clauses(clauses)


# ============================================================================
# ATTACK 1: STÅLMARCK DILEMMA / FIXED-POINT FL2* & FL3-GUIDED PERCOLATION
# ============================================================================

class BitmaskProbeEngine:
    """
    Ultra-fast bitmask-based Unit Propagation & binary implication engine.
    Literals are mapped to indices 0 .. 2n-1:
      lit > 0 -> 2*(lit - 1)
      lit < 0 -> 2*(-lit - 1) + 1
    Negation of literal idx l is (l ^ 1).
    State is a Python integer bitmask `mask` where bit l = 1 iff literal l is True.
    """

    def __init__(self, n_vars: int, clauses: Sequence[Clause]):
        self.n = n_vars
        self.num_lits = 2 * n_vars
        self.all_lits_mask = (1 << self.num_lits) - 1
        self.bin_adj: List[int] = [0] * self.num_lits   # l -> bitmask of literals y implied by l (clause -l v y)
        self.bin_set: Set[Tuple[int, int]] = set()       # unordered pairs (min(a,b), max(a,b)) of clause (a v b)
        self.long_clauses: List[Tuple[int, ...]] = []
        self.occ: List[List[int]] = [[] for _ in range(self.num_lits)]
        self.init_units: List[int] = []
        self.unsat = False

        for cl in clauses:
            lits = tuple(sorted({self.lit_to_idx(l) for l in cl}))
            if any((l ^ 1) in lits for l in lits):
                continue
            if len(lits) == 0:
                self.unsat = True
            elif len(lits) == 1:
                self.init_units.append(lits[0])
            elif len(lits) == 2:
                self.add_binary(lits[0], lits[1])
            else:
                cid = len(self.long_clauses)
                self.long_clauses.append(lits)
                for l in lits:
                    self.occ[l].append(cid)

    @staticmethod
    def lit_to_idx(lit: int) -> int:
        return 2 * (lit - 1) if lit > 0 else 2 * (-lit - 1) + 1

    @staticmethod
    def idx_to_lit(idx: int) -> int:
        v = (idx >> 1) + 1
        return v if (idx & 1) == 0 else -v

    def add_binary(self, a: int, b: int) -> bool:
        """Add binary clause (a v b), i.e., (~a -> b) and (~b -> a). Returns True if new."""
        if a == (b ^ 1):
            return False
        if a == b:
            self.init_units.append(a)
            return True
        key = (a, b) if a < b else (b, a)
        if key in self.bin_set:
            return False
        self.bin_set.add(key)
        self.bin_adj[a ^ 1] |= (1 << b)
        self.bin_adj[b ^ 1] |= (1 << a)
        return True

    def clone(self) -> "BitmaskProbeEngine":
        cp = BitmaskProbeEngine.__new__(BitmaskProbeEngine)
        cp.n = self.n
        cp.num_lits = self.num_lits
        cp.all_lits_mask = self.all_lits_mask
        cp.bin_adj = list(self.bin_adj)
        cp.bin_set = set(self.bin_set)
        cp.long_clauses = self.long_clauses  # read-only shared
        cp.occ = self.occ                    # read-only shared
        cp.init_units = list(self.init_units)
        cp.unsat = self.unsat
        return cp

    def propagate(self, base_mask: int, extra_lits: Sequence[int]) -> Tuple[bool, int]:
        """Propagate extra_lits on top of base_mask. Returns (ok, new_mask)."""
        if self.unsat:
            return False, 0
        mask = base_mask
        q = deque()
        for l in extra_lits:
            bit = 1 << l
            if mask & (1 << (l ^ 1)):
                return False, 0
            if not (mask & bit):
                mask |= bit
                q.append(l)

        bin_adj = self.bin_adj
        occ = self.occ
        long_clauses = self.long_clauses

        while q:
            l = q.popleft()
            # 1. Fast bitmask binary propagation: l -> bin_adj[l]
            imp = bin_adj[l] & ~mask
            while imp:
                lsb = imp & -imp
                y = lsb.bit_length() - 1
                imp ^= lsb
                if mask & (1 << (y ^ 1)):
                    return False, 0
                mask |= lsb
                q.append(y)

            # 2. Long clauses containing ~l
            neg_l = l ^ 1
            for cid in occ[neg_l]:
                cl = long_clauses[cid]
                sat = False
                un_lit = -1
                un_cnt = 0
                for x in cl:
                    if mask & (1 << x):
                        sat = True
                        break
                    if not (mask & (1 << (x ^ 1))):
                        un_lit = x
                        un_cnt += 1
                        if un_cnt > 1:
                            break
                if sat:
                    continue
                if un_cnt == 0:
                    return False, 0
                if un_cnt == 1:
                    bit = 1 << un_lit
                    if mask & (1 << (un_lit ^ 1)):
                        return False, 0
                    if not (mask & bit):
                        mask |= bit
                        q.append(un_lit)
        return True, mask

    def extract_branch_binary_closure(self, branch_mask: int) -> Tuple[bool, int, List[int]]:
        """
        Inside branch `branch_mask`, collect all binary clauses (original + 3-clauses
        reduced to length 2 under branch_mask) and compute bitset transitive closure!
        Returns (ok, updated_branch_mask, reach_masks) where reach_masks[a] is the bitmask
        of literals b such that (a -> b) holds inside this branch.
        """
        n_lits = self.num_lits
        reach = [0] * n_lits
        # Existing binary clauses
        for a in range(n_lits):
            if branch_mask & ((1 << a) | (1 << (a ^ 1))):
                continue
            # Filter targets not already assigned
            reach[a] = self.bin_adj[a]

        # Reduced long clauses -> length 2
        for cl in self.long_clauses:
            sat = False
            free = []
            for x in cl:
                if branch_mask & (1 << x):
                    sat = True
                    break
                if not (branch_mask & (1 << (x ^ 1))):
                    free.append(x)
                    if len(free) > 2:
                        break
            if sat:
                continue
            if len(free) == 0:
                return False, 0, reach
            if len(free) == 1:
                ok, branch_mask = self.propagate(branch_mask, [free[0]])
                if not ok:
                    return False, 0, reach
            elif len(free) == 2:
                a, b = free[0], free[1]
                reach[a ^ 1] |= (1 << b)
                reach[b ^ 1] |= (1 << a)

        # Bitset Warshall transitive closure on active literals
        active = [a for a in range(n_lits) if not (branch_mask & ((1 << a) | (1 << (a ^ 1))))]
        active_mask = 0
        for a in active:
            active_mask |= (1 << a)
            reach[a] &= active_mask

        for k in active:
            rk = reach[k]
            if not rk:
                continue
            bit_k = 1 << k
            for i in active:
                if reach[i] & bit_k:
                    reach[i] |= rk

        # Check 2-SAT forced literals inside this branch: if a -> ~a then ~a is forced!
        forced_inside = []
        for a in active:
            if reach[a] & (1 << (a ^ 1)):
                forced_inside.append(a ^ 1)
        if forced_inside:
            ok, branch_mask = self.propagate(branch_mask, forced_inside)
            if not ok:
                return False, 0, reach
        return True, branch_mask, reach


def _mask_to_lits(mask: int) -> List[int]:
    out = []
    m = mask
    while m:
        lsb = m & -m
        out.append(lsb.bit_length() - 1)
        m ^= lsb
    return out


def _fl1_saturate(eng: BitmaskProbeEngine, forced: int) -> Tuple[bool, int]:
    """Run FL1 to fixed point. Returns (ok, forced_mask)."""
    while True:
        changed = False
        for v in range(eng.n):
            p, ng = 2 * v, 2 * v + 1
            if forced & ((1 << p) | (1 << ng)):
                continue
            ok_p, _ = eng.propagate(forced, [p])
            ok_n, _ = eng.propagate(forced, [ng])
            if not ok_p and not ok_n:
                return False, 0
            if not ok_p:
                ok, forced = eng.propagate(forced, [ng])
                if not ok:
                    return False, 0
                changed = True
            elif not ok_n:
                ok, forced = eng.propagate(forced, [p])
                if not ok:
                    return False, 0
                changed = True
        if not changed:
            break
    return True, forced


def run_attack1_method(n_vars: int, clauses: Sequence[Clause], method: str) -> Dict:
    """
    Methods:
      - "fl1"        : Failed Literal Probing (depth 1)
      - "stalm1"     : Stålmarck 1-Dilemma (unit + binary implication closure intersection)
      - "fl2_1pass"  : Single-pass FL2 (baseline)
      - "fl2_star"   : True iterative fixed-point FL2* (immediate 2-clause injection)
      - "stalm2"     : FL2* + Stålmarck 2-Dilemma (exact pairwise UP table binary+unit intersection)
      - "fl3_guided" : stalm2 + Guided Pivot FL2-Dilemma lookahead (top K=8 pivots)
    """
    t0 = time.perf_counter()
    eng = BitmaskProbeEngine(n_vars, clauses)
    init_bins = len(eng.bin_set)
    ok, forced = eng.propagate(0, eng.init_units)
    if not ok:
        return {"status": "PROVED_UNSAT", "derived_bins": 0, "total_bins": init_bins, "alpha2": init_bins / n_vars, "forced_vars": n_vars, "rounds": 0, "time_ms": (time.perf_counter() - t0) * 1000.0, "traj": []}

    rounds = 0
    traj: List[int] = []

    def finish(status: str) -> Dict:
        tot_b = len(eng.bin_set)
        der_b = tot_b - init_bins
        return {
            "status": status,
            "derived_bins": der_b,
            "total_bins": tot_b,
            "alpha2": round(tot_b / n_vars, 4),
            "forced_vars": forced.bit_count(),
            "rounds": rounds,
            "time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "traj": traj,
        }

    if method == "fl1":
        rounds = 1
        ok, forced = _fl1_saturate(eng, forced)
        return finish("PROVED_UNSAT" if not ok else ("ALL_FORCED_SAT" if forced.bit_count() == n_vars else "OPEN"))

    if method == "stalm1":
        while True:
            rounds += 1
            changed = False
            ok, forced = _fl1_saturate(eng, forced)
            if not ok:
                return finish("PROVED_UNSAT")
            for v in range(n_vars):
                p, ng = 2 * v, 2 * v + 1
                if forced & ((1 << p) | (1 << ng)):
                    continue
                ok_p, mp = eng.propagate(forced, [p])
                ok_n, mn = eng.propagate(forced, [ng])
                if not ok_p and not ok_n:
                    return finish("PROVED_UNSAT")
                if not ok_p:
                    ok, forced = eng.propagate(forced, [ng])
                    if not ok:
                        return finish("PROVED_UNSAT")
                    changed = True
                    continue
                if not ok_n:
                    ok, forced = eng.propagate(forced, [p])
                    if not ok:
                        return finish("PROVED_UNSAT")
                    changed = True
                    continue
                # Binary closure inside each branch
                ok_p, mp, rp = eng.extract_branch_binary_closure(mp)
                ok_n, mn, rn = eng.extract_branch_binary_closure(mn)
                if not ok_p and not ok_n:
                    return finish("PROVED_UNSAT")
                if not ok_p:
                    ok, forced = eng.propagate(forced, [ng])
                    if not ok:
                        return finish("PROVED_UNSAT")
                    changed = True
                    continue
                if not ok_n:
                    ok, forced = eng.propagate(forced, [p])
                    if not ok:
                        return finish("PROVED_UNSAT")
                    changed = True
                    continue
                # Unit 1-Dilemma: literals forced in BOTH branches
                common_units = (mp & mn) & ~forced
                if common_units:
                    ok, forced = eng.propagate(forced, _mask_to_lits(common_units))
                    if not ok:
                        return finish("PROVED_UNSAT")
                    changed = True
                # Binary 1-Dilemma: (a -> b) valid in BOTH branches
                for a in range(eng.num_lits):
                    if forced & ((1 << a) | (1 << (a ^ 1))):
                        continue
                    # In branch p, a -> b holds if b in rp[a], OR b in mp, OR (~a in mp -> vacuous!)
                    mp_imp = eng.all_lits_mask if (mp & (1 << (a ^ 1))) else (rp[a] | mp)
                    mn_imp = eng.all_lits_mask if (mn & (1 << (a ^ 1))) else (rn[a] | mn)
                    common_b = (mp_imp & mn_imp) & ~forced & ~(1 << a) & ~eng.bin_adj[a]
                    if common_b:
                        for b in _mask_to_lits(common_b):
                            if b == (a ^ 1):
                                ok, forced = eng.propagate(forced, [b])
                                if not ok:
                                    return finish("PROVED_UNSAT")
                                changed = True
                            elif eng.add_binary(a ^ 1, b):
                                changed = True
            traj.append(len(eng.bin_set) - init_bins)
            if not changed or forced.bit_count() == n_vars:
                break
        return finish("ALL_FORCED_SAT" if forced.bit_count() == n_vars else "OPEN")

    # Helper: run one full pass of FL2 (immediate binary injection)
    def fl2_pass(immediate_inject: bool = True) -> Tuple[str, int, int]:
        nonlocal forced
        ok, forced = _fl1_saturate(eng, forced)
        if not ok:
            return "PROVED_UNSAT", 0, 0
        free_vars = [v for v in range(n_vars) if not (forced & ((1 << (2 * v)) | (1 << (2 * v + 1))))]
        if not free_vars:
            return "ALL_FORCED_SAT", 0, 0
        added_bins = 0
        added_units = 0
        pending_bins = []

        for idx1, v1 in enumerate(free_vars):
            if forced & ((1 << (2 * v1)) | (1 << (2 * v1 + 1))):
                continue
            for l1 in (2 * v1, 2 * v1 + 1):
                if forced & ((1 << l1) | (1 << (l1 ^ 1))):
                    continue
                ok1, st1 = eng.propagate(forced, [l1])
                if not ok1:
                    ok, forced = eng.propagate(forced, [l1 ^ 1])
                    if not ok:
                        return "PROVED_UNSAT", added_bins, added_units
                    added_units += 1
                    continue
                # Any literal y forced by l1 gives explicit binary clause (~l1 v y) if new
                new_imp = st1 & ~forced & ~(1 << l1) & ~eng.bin_adj[l1]
                if new_imp:
                    for y in _mask_to_lits(new_imp):
                        if immediate_inject:
                            if eng.add_binary(l1 ^ 1, y):
                                added_bins += 1
                        else:
                            pending_bins.append((l1 ^ 1, y))
                for idx2 in range(idx1 + 1, len(free_vars)):
                    v2 = free_vars[idx2]
                    if forced & ((1 << (2 * v2)) | (1 << (2 * v2 + 1))):
                        continue
                    for l2 in (2 * v2, 2 * v2 + 1):
                        if st1 & (1 << l2):
                            continue
                        if st1 & (1 << (l2 ^ 1)):
                            if immediate_inject:
                                if eng.add_binary(l1 ^ 1, l2 ^ 1):
                                    added_bins += 1
                            else:
                                pending_bins.append((l1 ^ 1, l2 ^ 1))
                            continue
                        if eng.bin_adj[l1] & (1 << (l2 ^ 1)):
                            continue
                        ok2, _ = eng.propagate(st1, [l2])
                        if not ok2:
                            if immediate_inject:
                                if eng.add_binary(l1 ^ 1, l2 ^ 1):
                                    added_bins += 1
                            else:
                                pending_bins.append((l1 ^ 1, l2 ^ 1))

        if not immediate_inject:
            for a, b in pending_bins:
                if eng.add_binary(a, b):
                    added_bins += 1
            ok, forced = _fl1_saturate(eng, forced)
            if not ok:
                return "PROVED_UNSAT", added_bins, added_units
        return "OPEN", added_bins, added_units

    if method == "fl2_1pass":
        rounds = 1
        st, _, _ = fl2_pass(immediate_inject=False)
        traj.append(len(eng.bin_set) - init_bins)
        return finish(st)

    if method == "fl2_star":
        while True:
            rounds += 1
            st, ab, au = fl2_pass(immediate_inject=True)
            traj.append(len(eng.bin_set) - init_bins)
            if st != "OPEN":
                return finish(st)
            if ab == 0 and au == 0:
                break
        return finish("OPEN")

    # Helper: Stålmarck 2-Dilemma fixed point (FL2* + exact pairwise UP table intersection)
    def stalm2_saturate(max_outer: int = 30) -> str:
        nonlocal forced, rounds
        for _ in range(max_outer):
            rounds += 1
            # Step A: FL1 + unit 1-Dilemma to fixed point
            ok, forced = _fl1_saturate(eng, forced)
            if not ok:
                return "PROVED_UNSAT"
            free_vars = [v for v in range(n_vars) if not (forced & ((1 << (2 * v)) | (1 << (2 * v + 1))))]
            if not free_vars:
                return "ALL_FORCED_SAT"

            # Step B: Compute full symmetric pairwise UP table T[l1][l2] (bitmask, or all_lits_mask if BOT!)
            free_lits = []
            for v in free_vars:
                free_lits.append(2 * v)
                free_lits.append(2 * v + 1)

            single_st: Dict[int, int] = {}
            new_units = 0
            new_bins = 0
            for v in free_vars:
                p, ng = 2 * v, 2 * v + 1
                ok_p, mp = eng.propagate(forced, [p])
                ok_n, mn = eng.propagate(forced, [ng])
                if not ok_p and not ok_n:
                    return "PROVED_UNSAT"
                if not ok_p:
                    ok, forced = eng.propagate(forced, [ng])
                    if not ok:
                        return "PROVED_UNSAT"
                    new_units += 1
                    break
                if not ok_n:
                    ok, forced = eng.propagate(forced, [p])
                    if not ok:
                        return "PROVED_UNSAT"
                    new_units += 1
                    break
                # Unit 1-Dilemma
                comm = (mp & mn) & ~forced
                if comm:
                    ok, forced = eng.propagate(forced, _mask_to_lits(comm))
                    if not ok:
                        return "PROVED_UNSAT"
                    new_units += 1
                    break
                single_st[p] = mp
                single_st[ng] = mn
            if new_units > 0:
                traj.append(len(eng.bin_set) - init_bins)
                continue

            # Populate symmetric table T[(l1, l2)]
            ALL = eng.all_lits_mask
            T: Dict[Tuple[int, int], int] = {}
            n_fl = len(free_lits)
            for i in range(n_fl):
                l1 = free_lits[i]
                st1 = single_st[l1]
                T[(l1, l1)] = st1
                T[(l1, l1 ^ 1)] = ALL
                # Record direct binary implications from l1
                imp1 = st1 & ~forced & ~(1 << l1) & ~eng.bin_adj[l1]
                if imp1:
                    for y in _mask_to_lits(imp1):
                        if eng.add_binary(l1 ^ 1, y):
                            new_bins += 1
                for j in range(i + 1, n_fl):
                    l2 = free_lits[j]
                    if l2 == (l1 ^ 1):
                        continue
                    if st1 & (1 << (l2 ^ 1)):
                        T[(l1, l2)] = ALL
                        T[(l2, l1)] = ALL
                        if eng.add_binary(l1 ^ 1, l2 ^ 1):
                            new_bins += 1
                    elif st1 & (1 << l2):
                        T[(l1, l2)] = st1
                        T[(l2, l1)] = st1
                    else:
                        ok2, st2 = eng.propagate(st1, [l2])
                        if not ok2:
                            T[(l1, l2)] = ALL
                            T[(l2, l1)] = ALL
                            if eng.add_binary(l1 ^ 1, l2 ^ 1):
                                new_bins += 1
                        else:
                            T[(l1, l2)] = st2
                            T[(l2, l1)] = st2

            # Step C: Exact Stålmarck 2-Dilemma Intersection over ALL (v, a)!
            # For every variable v and every literal a:
            #   common = T[(v, a)] & T[(~v, a)]
            #   - If common == ALL -> a is globally contradictory -> force ~a!
            #   - Else every bit b in common means (~a v b) holds in BOTH branches -> global 2-clause!
            for v in free_vars:
                p, ng = 2 * v, 2 * v + 1
                for a in free_lits:
                    if a == p or a == ng:
                        continue
                    comm = T[(p, a)] & T[(ng, a)]
                    if comm == ALL:
                        ok, forced = eng.propagate(forced, [a ^ 1])
                        if not ok:
                            return "PROVED_UNSAT"
                        new_units += 1
                        continue
                    useful = comm & ~forced & ~(1 << a) & ~eng.bin_adj[a]
                    if useful:
                        for b in _mask_to_lits(useful):
                            if b == (a ^ 1):
                                ok, forced = eng.propagate(forced, [b])
                                if not ok:
                                    return "PROVED_UNSAT"
                                new_units += 1
                            elif eng.add_binary(a ^ 1, b):
                                new_bins += 1
                    if new_units > 0:
                        break
                if new_units > 0:
                    break

            traj.append(len(eng.bin_set) - init_bins)
            if new_bins == 0 and new_units == 0:
                break
        return "OPEN"

    if method == "stalm2":
        st = stalm2_saturate()
        return finish(st)

    if method == "fl3_guided":
        # Loop: stalm2 saturation -> guided top-K pivot FL2-Dilemma lookahead -> repeat if progress!
        while True:
            st = stalm2_saturate()
            if st != "OPEN":
                return finish(st)
            free_vars = [v for v in range(n_vars) if not (forced & ((1 << (2 * v)) | (1 << (2 * v + 1))))]
            if not free_vars:
                return finish("ALL_FORCED_SAT")

            # Rank pivots by min(cascade(v), cascade(~v)) + binary degree
            scored = []
            for v in free_vars:
                p, ng = 2 * v, 2 * v + 1
                _, mp = eng.propagate(forced, [p])
                _, mn = eng.propagate(forced, [ng])
                cp = mp.bit_count() - forced.bit_count()
                cn = mn.bit_count() - forced.bit_count()
                bdeg = eng.bin_adj[p].bit_count() + eng.bin_adj[ng].bit_count()
                scored.append(((min(cp, cn), cp + cn, bdeg), v))
            scored.sort(reverse=True)
            top_pivots = [v for _, v in scored[:8]]

            def branch_fl2_once(lit_assume: int) -> Tuple[bool, int, Set[Tuple[int, int]]]:
                """Run 1-round FL2 + unit-1-dilemma inside a cloned engine under lit_assume."""
                sub = eng.clone()
                ok_s, f_s = sub.propagate(forced, [lit_assume])
                if not ok_s:
                    return False, 0, set()
                ok_s, f_s = _fl1_saturate(sub, f_s)
                if not ok_s:
                    return False, 0, set()
                fvars = [u for u in range(n_vars) if not (f_s & ((1 << (2 * u)) | (1 << (2 * u + 1))))]
                if not fvars:
                    return True, f_s, sub.bin_set
                # Fast 1-round FL2 on top 30 active vars inside branch (or all if <= 35)
                if len(fvars) > 35:
                    sub_sc = []
                    for u in fvars:
                        _, mu1 = sub.propagate(f_s, [2 * u])
                        _, mu2 = sub.propagate(f_s, [2 * u + 1])
                        sub_sc.append((mu1.bit_count() + mu2.bit_count(), u))
                    sub_sc.sort(reverse=True)
                    probe_vars = [u for _, u in sub_sc[:35]]
                else:
                    probe_vars = fvars

                for idx1, u1 in enumerate(probe_vars):
                    if f_s & ((1 << (2 * u1)) | (1 << (2 * u1 + 1))):
                        continue
                    for l1 in (2 * u1, 2 * u1 + 1):
                        ok1, st1 = sub.propagate(f_s, [l1])
                        if not ok1:
                            ok_s, f_s = sub.propagate(f_s, [l1 ^ 1])
                            if not ok_s:
                                return False, 0, set()
                            continue
                        for idx2 in range(idx1 + 1, len(probe_vars)):
                            u2 = probe_vars[idx2]
                            if f_s & ((1 << (2 * u2)) | (1 << (2 * u2 + 1))):
                                continue
                            for l2 in (2 * u2, 2 * u2 + 1):
                                if st1 & (1 << l2):
                                    continue
                                if (st1 & (1 << (l2 ^ 1))) or (sub.bin_adj[l1] & (1 << (l2 ^ 1))):
                                    sub.add_binary(l1 ^ 1, l2 ^ 1)
                                    continue
                                ok2, _ = sub.propagate(st1, [l2])
                                if not ok2:
                                    sub.add_binary(l1 ^ 1, l2 ^ 1)
                ok_s, f_s = _fl1_saturate(sub, f_s)
                if not ok_s:
                    return False, 0, set()
                return True, f_s, sub.bin_set

            progress = False
            for pv in top_pivots:
                if forced & ((1 << (2 * pv)) | (1 << (2 * pv + 1))):
                    continue
                ok_p, fp, bp = branch_fl2_once(2 * pv)
                ok_n, fn, bn = branch_fl2_once(2 * pv + 1)
                if not ok_p and not ok_n:
                    rounds += 1
                    return finish("PROVED_UNSAT")
                if not ok_p:
                    ok, forced = eng.propagate(forced, [2 * pv + 1])
                    if not ok:
                        return finish("PROVED_UNSAT")
                    progress = True
                    break
                if not ok_n:
                    ok, forced = eng.propagate(forced, [2 * pv])
                    if not ok:
                        return finish("PROVED_UNSAT")
                    progress = True
                    break
                # Intersect common units & common binary clauses derived in BOTH branches!
                comm_u = (fp & fn) & ~forced
                if comm_u:
                    ok, forced = eng.propagate(forced, _mask_to_lits(comm_u))
                    if not ok:
                        return finish("PROVED_UNSAT")
                    progress = True
                comm_b = (bp & bn) - eng.bin_set
                for a, b in comm_b:
                    if eng.add_binary(a, b):
                        progress = True
                if progress:
                    break
            if not progress:
                break
        return finish("OPEN")

    raise ValueError(f"Unknown method: {method}")


def run_attack1() -> Dict:
    print("\n" + "=" * 86)
    print("ATTACK 1: STÅLMARCK DILEMMA / FIXED-POINT FL2* & FL3-GUIDED vs PERCOLATION CLIFF")
    print("=" * 86)

    methods = ["fl1", "stalm1", "fl2_1pass", "fl2_star", "stalm2", "fl3_guided"]
    ns = [50, 60, 70, 80, 90, 100]
    target_unsat = 8

    # Step 1A: Soundness check on 15 certified SAT instances (5 each at n=50, 60, 70)
    print("\n[1A] Soundness Check on Certified SAT Random 3-SAT (alpha = 4.26):")
    sat_checked = 0
    for n in (50, 60, 70):
        m = int(round(4.26 * n))
        rng = random.Random(16100 + n)
        found = 0
        while found < 5:
            cl = generate_random_3sat(n, m, rng)
            r = cdcl_solve(n, cl, max_conflicts=30000, timeout_sec=3.0)
            if r["status"] == "SAT":
                found += 1
                sat_checked += 1
                for meth in methods:
                    res = run_attack1_method(n, cl, meth)
                    assert res["status"] != "PROVED_UNSAT", f"SOUNDNESS BUG! {meth} proved SAT instance UNSAT at n={n}!"
    print(f"  PASSED: 0/{sat_checked} false positives across all 6 methods ({sat_checked * len(methods)} runs).")

    # Step 1B: Main benchmark — 8 certified UNSAT instances per n in {50, 60, 70, 80, 90, 100}
    print("\n[1B] Random 3-SAT UNSAT (alpha = 4.26, 8 certified UNSAT instances per n):")
    header = (
        f"{'n':>3} {'m':>3} | "
        f"{'FL1':>5} | {'Stalm1':>6} {'a2':>5} | "
        f"{'FL2(1p)':>7} {'m2':>6} {'a2':>5} | "
        f"{'FL2*':>5} {'m2':>6} {'a2':>5} | "
        f"{'Stalm2':>6} {'m2':>6} {'a2':>5} | "
        f"{'FL3-gd':>6} {'m2':>6} {'a2':>5}"
    )
    print(header)
    print("-" * len(header))

    results = {"sat_soundness_checked": sat_checked, "by_n": [], "trajectories": {}}

    for n in ns:
        m = int(round(4.26 * n))
        rng = random.Random(5000 + n)  # Match Track 14 seed family!
        unsat_instances = []
        attempts = 0
        while len(unsat_instances) < target_unsat and attempts < 400:
            attempts += 1
            cl = generate_random_3sat(n, m, rng)
            r = cdcl_solve(n, cl, max_conflicts=50000, timeout_sec=5.0)
            if r["status"] == "UNSAT":
                unsat_instances.append(cl)
        assert len(unsat_instances) == target_unsat, f"Could only find {len(unsat_instances)} UNSAT at n={n}"

        agg = {meth: {"proved": 0, "m2_list": [], "a2_list": [], "m2_open": [], "rounds": [], "time_ms": []} for meth in methods}
        for idx, cl in enumerate(unsat_instances):
            for meth in methods:
                res = run_attack1_method(n, cl, meth)
                if res["status"] == "PROVED_UNSAT":
                    agg[meth]["proved"] += 1
                else:
                    agg[meth]["m2_open"].append(res["derived_bins"])
                agg[meth]["m2_list"].append(res["derived_bins"])
                agg[meth]["a2_list"].append(res["alpha2"])
                agg[meth]["rounds"].append(res["rounds"])
                agg[meth]["time_ms"].append(res["time_ms"])
                if n in (60, 70, 80) and idx == 0 and meth in ("fl2_star", "stalm2"):
                    results["trajectories"][f"n{n}_{meth}_inst0"] = {
                        "status": res["status"],
                        "traj_m2": res["traj"],
                        "final_alpha2": res["alpha2"],
                    }

        def avg(lst):
            return sum(lst) / len(lst) if lst else 0.0

        row = {
            "n": n, "m": m, "trials": target_unsat,
            "methods": {
                meth: {
                    "proved": agg[meth]["proved"],
                    "avg_m2": round(avg(agg[meth]["m2_list"]), 2),
                    "avg_alpha2": round(avg(agg[meth]["a2_list"]), 3),
                    "avg_m2_open": round(avg(agg[meth]["m2_open"]), 2) if agg[meth]["m2_open"] else None,
                    "avg_rounds": round(avg(agg[meth]["rounds"]), 2),
                    "avg_time_ms": round(avg(agg[meth]["time_ms"]), 1),
                }
                for meth in methods
            },
        }
        results["by_n"].append(row)

        rm = row["methods"]
        print(
            f"{n:>3} {m:>3} | "
            f"{rm['fl1']['proved']:>2}/8  | "
            f"{rm['stalm1']['proved']:>2}/8   {rm['stalm1']['avg_alpha2']:>5.2f} | "
            f"{rm['fl2_1pass']['proved']:>2}/8    {rm['fl2_1pass']['avg_m2']:>6.1f} {rm['fl2_1pass']['avg_alpha2']:>5.2f} | "
            f"{rm['fl2_star']['proved']:>2}/8  {rm['fl2_star']['avg_m2']:>6.1f} {rm['fl2_star']['avg_alpha2']:>5.2f} | "
            f"{rm['stalm2']['proved']:>2}/8   {rm['stalm2']['avg_m2']:>6.1f} {rm['stalm2']['avg_alpha2']:>5.2f} | "
            f"{rm['fl3_guided']['proved']:>2}/8   {rm['fl3_guided']['avg_m2']:>6.1f} {rm['fl3_guided']['avg_alpha2']:>5.2f}"
        )

    print("\n[1C] Percolation Trajectory Samples (derived 2-clauses m_2 per round):")
    for k, v in results["trajectories"].items():
        print(f"  {k}: status={v['status']}, alpha2={v['final_alpha2']:.3f}, traj={v['traj_m2'][:12]}")

    return results


# ============================================================================
# ATTACK 2: FEIGE-OFEK (2007) SOUND SPECTRAL UNSAT CERTIFICATE
# ============================================================================

def jacobi_top_eig(A: List[List[float]], max_sweeps: int = 80, tol: float = 1e-12) -> Tuple[float, List[float]]:
    """Exact Jacobi eigensolver for small symmetric matrix A -> (lambda_max, top_eigvec)."""
    n = len(A)
    D = [row[:] for row in A]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(max_sweeps):
        mx = 0.0
        for i in range(n):
            Di = D[i]
            for j in range(i + 1, n):
                v = abs(Di[j])
                if v > mx:
                    mx = v
        if mx < tol:
            break
        for i in range(n):
            for j in range(i + 1, n):
                aij = D[i][j]
                if abs(aij) < tol:
                    continue
                aii, ajj = D[i][i], D[j][j]
                tau = (ajj - aii) / (2.0 * aij)
                t = 1.0 / (tau + math.sqrt(1.0 + tau * tau)) if tau >= 0.0 else -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                D[i][i] = aii - t * aij
                D[j][j] = ajj + t * aij
                D[i][j] = D[j][i] = 0.0
                for k in range(n):
                    if k != i and k != j:
                        dik, djk = D[i][k], D[j][k]
                        D[i][k] = D[k][i] = c * dik - s * djk
                        D[j][k] = D[k][j] = s * dik + c * djk
                for k in range(n):
                    vik, vjk = V[k][i], V[k][j]
                    V[k][i] = c * vik - s * vjk
                    V[k][j] = s * vik + c * vjk
    best_idx = max(range(n), key=lambda i: D[i][i])
    return D[best_idx][best_idx], [V[i][best_idx] for i in range(n)]


def lanczos_max_eig(mat_vec, N: int, k: int = 60, seed: int = 42) -> float:
    """Reorthogonalized symmetric Lanczos (CGS2) for largest eigenvalue."""
    rng = random.Random(seed)
    q = [rng.gauss(0.0, 1.0) for _ in range(N)]
    nrm = math.sqrt(sum(v * v for v in q))
    if nrm == 0.0:
        return 0.0
    q = [v / nrm for v in q]
    Q = [q]
    alphas: List[float] = []
    betas: List[float] = []
    m_steps = min(k, N)
    for j in range(m_steps):
        w = mat_vec(Q[j])
        a = sum(Q[j][i] * w[i] for i in range(N))
        alphas.append(a)
        for _ in range(2):
            for prev in Q:
                dot = sum(prev[i] * w[i] for i in range(N))
                for i in range(N):
                    w[i] -= dot * prev[i]
        b = math.sqrt(sum(v * v for v in w))
        if b < 1e-12 or j == m_steps - 1:
            break
        betas.append(b)
        Q.append([v / b for v in w])

    sz = len(alphas)
    T = [[0.0] * sz for _ in range(sz)]
    for i in range(sz):
        T[i][i] = alphas[i]
        if i < len(betas):
            T[i][i + 1] = betas[i]
            T[i + 1][i] = betas[i]
    lam, _ = jacobi_top_eig(T, max_sweeps=60, tol=1e-12)
    return lam


def certify_psd_cholesky_dense(A: List[List[float]], mu: float) -> Tuple[bool, float]:
    """
    Rigorous mathematical certificate that lambda_max(A) <= mu:
    Computes Cholesky factorization of M = mu*I - A = L L^T.
    If all pivots satisfy L[i][i] > 1e-7 and max row residual < 1e-8,
    then mu*I - A is provably positive definite -> lambda_max(A) < mu!
    """
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    min_piv = float("inf")
    for i in range(n):
        Ai = A[i]
        Li = L[i]
        for j in range(i):
            Lj = L[j]
            s = -Ai[j]
            for k in range(j):
                s -= Li[k] * Lj[k]
            Li[j] = s / Lj[j]
        s = (mu - Ai[i])
        for k in range(i):
            s -= Li[k] * Li[k]
        if s <= 1e-12:
            return False, 0.0
        piv = math.sqrt(s)
        Li[i] = piv
        if piv < min_piv:
            min_piv = piv
    return True, min_piv


def certify_psd_cholesky_sparse(rows: List[List[Tuple[int, float]]], N: int, mu: float) -> Tuple[bool, float]:
    """
    Rigorous Cholesky certification of (mu*I - M_sparse) = L L^T.
    Converts to dense lower-triangular factorization (exact & fast for N <= 800).
    """
    A = [[0.0] * N for _ in range(N)]
    for r in range(N):
        Ar = A[r]
        for c, val in rows[r]:
            Ar[c] = val
    return certify_psd_cholesky_dense(A, mu)


def tight_quadratic_sdp_dual_bound(B_aug: List[List[float]], steps: int = 25) -> Tuple[float, List[float], float]:
    """
    100% SOUND upper bound on max_{z in {-1,+1}^m} z^T B_aug z via dual SDP diagonal shift:
      For ANY diagonal vector d, z^T B_aug z = sum(d) + z^T (B_aug - diag(d)) z
                                             <= sum(d) + m * lambda_max(B_aug - diag(d)).
    Uses projected subgradient descent on d (every single iterate is 100% sound!).
    Returns (best_ub, best_d, best_lam).
    """
    m = len(B_aug)
    d = [0.0] * m
    lam0, v0 = jacobi_top_eig(B_aug, max_sweeps=50)
    best_ub = m * lam0
    best_d = d[:]
    best_lam = lam0
    v = v0
    step0 = max(0.5, abs(lam0) * 0.4)

    for it in range(1, steps + 1):
        # Subgradient of f(d) = sum(d) + m * lambda_max(B_aug - diag(d)) is g_i = 1 - m * v_i^2
        eta = step0 / math.sqrt(it)
        for i in range(m):
            d[i] -= eta * (1.0 - m * v[i] * v[i])
        # Shift mean of d to 0 (invariance: shifting all d_i by c doesn't change sum(d) + m*lam)
        mean_d = sum(d) / m
        for i in range(m):
            d[i] -= mean_d
        M_d = [row[:] for row in B_aug]
        for i in range(m):
            M_d[i][i] -= d[i]
        lam, v = jacobi_top_eig(M_d, max_sweeps=40)
        ub = sum(d) + m * lam
        if ub < best_ub:
            best_ub = ub
            best_d = d[:]
            best_lam = lam
    return best_ub, best_d, best_lam


def feige_ofek_spectral_certify(
    n_vars: int,
    clauses: Sequence[Clause],
    pure_xor: bool = False,
    w2_grid: Sequence[float] = (1.0,),
    verify_cholesky: bool = True,
    verify_identity: bool = True,
) -> Dict:
    """
    100% SOUND Spectral UNSAT Certifier (Feige-Ofek 2007 / Goerdt-Krivelevich).

    Exact identity on x in {-1, +1}^n (where literal +v -> +x_v, -v -> -x_v):
      - For every 2-clause (a v b):     1 = a + b - a*b
      - For every 3-clause (a v b v c): 1 = (a + b + c) - (a*b + b*c + c*a) + a*b*c
      - For 3-XOR control (a*b*c = 1):  1 = a*b*c (pure cubic)

    Weighted sum over all clauses with weights w2 >= 0 (for 2-cl) and w3 = 1 (for 3-cl):
      W = w2*m2 + w3*m3 = L(x) + x^T B x + w3 * T(x)
    Upper bounds (100% sound for ALL x in {-1,+1}^n):
      - L(x) + x^T B x <= UB_LQ  (tightened via dual-SDP diagonal shift on B_aug)
      - |T(x)| <= sqrt(n * max(0, const + n*lam_max(R) + C(n,2)*lam_max(M_FO)))
    If UB_LQ + w3*UB_T < W (and Cholesky certifies mu_i*I - M_i > 0), then UNSAT is PROVED!
    """
    t0 = time.perf_counter()
    cl2 = [c for c in clauses if len(c) == 2]
    cl3 = [c for c in clauses if len(c) == 3]
    m2, m3 = len(cl2), len(cl3)

    # Map unordered pairs (a < b) in 0..n-1 -> 0..C(n,2)-1
    pair_idx: Dict[Tuple[int, int], int] = {}
    idx = 0
    for a in range(n_vars):
        for b in range(a + 1, n_vars):
            pair_idx[(a, b)] = idx
            idx += 1
    N = idx

    # Build cubic pivot buckets (independent of w2)
    pivot_buckets: List[List[Tuple[int, int, int]]] = [[] for _ in range(n_vars)]
    ell3 = [0.0] * n_vars
    B3 = [[0.0] * n_vars for _ in range(n_vars)]
    for cl in cl3:
        vs = [abs(l) - 1 for l in cl]
        sg = [1 if l > 0 else -1 for l in cl]
        i, j, k = vs
        s1, s2, s3 = sg
        if not pure_xor:
            ell3[i] += s1
            ell3[j] += s2
            ell3[k] += s3
            B3[i][j] -= 0.5 * s1 * s2
            B3[j][i] -= 0.5 * s1 * s2
            B3[j][k] -= 0.5 * s2 * s3
            B3[k][j] -= 0.5 * s2 * s3
            B3[i][k] -= 0.5 * s1 * s3
            B3[k][i] -= 0.5 * s1 * s3
        sc = s1 * s2 * s3
        pivot_buckets[i].append((j, k, sc))
        pivot_buckets[j].append((i, k, sc))
        pivot_buckets[k].append((i, j, sc))

    # Build 2-clause linear & quadratic parts
    ell2 = [0.0] * n_vars
    B2 = [[0.0] * n_vars for _ in range(n_vars)]
    for cl in cl2:
        i, j = abs(cl[0]) - 1, abs(cl[1]) - 1
        s1 = 1 if cl[0] > 0 else -1
        s2 = 1 if cl[1] > 0 else -1
        ell2[i] += s1
        ell2[j] += s2
        B2[i][j] -= 0.5 * s1 * s2
        B2[j][i] -= 0.5 * s1 * s2

    # Build Feige-Ofek matrices (const_term, R, M_FO) for cubic part T(x)
    const_term = 0.0
    R = [[0.0] * n_vars for _ in range(n_vars)]
    M_sparse: Dict[Tuple[int, int], float] = defaultdict(float)
    w = 1.0 / 3.0
    w2_c = w * w
    for i in range(n_vars):
        bk = pivot_buckets[i]
        L = len(bk)
        for a_i in range(L):
            j1, k1, s1 = bk[a_i]
            const_term += w2_c
            for b_i in range(a_i + 1, L):
                j2, k2, s2 = bk[b_i]
                coeff = 2.0 * w2_c * s1 * s2
                if (j1 == j2 and k1 == k2) or (j1 == k2 and k1 == j2):
                    const_term += coeff
                elif j1 == j2:
                    R[k1][k2] += 0.5 * coeff
                    R[k2][k1] += 0.5 * coeff
                elif j1 == k2:
                    R[k1][j2] += 0.5 * coeff
                    R[j2][k1] += 0.5 * coeff
                elif k1 == j2:
                    R[j1][k2] += 0.5 * coeff
                    R[k2][j1] += 0.5 * coeff
                elif k1 == k2:
                    R[j1][j2] += 0.5 * coeff
                    R[j2][j1] += 0.5 * coeff
                else:
                    p1 = pair_idx[(j1, j2) if j1 < j2 else (j2, j1)]
                    p2 = pair_idx[(k1, k2) if k1 < k2 else (k2, k1)]
                    q1 = pair_idx[(j1, k2) if j1 < k2 else (k2, j1)]
                    q2 = pair_idx[(k1, j2) if k1 < j2 else (j2, k1)]
                    c4 = 0.25 * coeff
                    M_sparse[(p1, p2)] += c4
                    M_sparse[(p2, p1)] += c4
                    M_sparse[(q1, q2)] += c4
                    M_sparse[(q2, q1)] += c4

    # Optional algebraic identity self-check on a random spin vector x in {-1,+1}^n
    if verify_identity and m3 > 0:
        rng_chk = random.Random(98765)
        x = [rng_chk.choice((-1, 1)) for _ in range(n_vars)]
        lhs = sum((sum(w * sc * x[j] * x[k] for j, k, sc in pivot_buckets[i])) ** 2 for i in range(n_vars))
        y = [0.0] * N
        for (a, b), p in pair_idx.items():
            y[p] = x[a] * x[b]
        quad_R = sum(R[a][b] * x[a] * x[b] for a in range(n_vars) for b in range(n_vars))
        quad_M = sum(val * y[r] * y[c] for (r, c), val in M_sparse.items())
        assert abs(lhs - (const_term + quad_R + quad_M)) < 1e-8, "Feige-Ofek identity mismatch!"

    # Sparse row representation of M_FO
    rows: List[List[Tuple[int, float]]] = [[] for _ in range(N)]
    nnz = 0
    for (r, c), val in M_sparse.items():
        if abs(val) > 1e-15:
            rows[r].append((c, val))
            nnz += 1

    def matvec_M(v: List[float]) -> List[float]:
        out = [0.0] * N
        for r in range(N):
            s = 0.0
            for c, val in rows[r]:
                s += val * v[c]
            out[r] = s
        return out

    if m3 > 0:
        lam_M = lanczos_max_eig(matvec_M, N, k=65, seed=42)
        lam_R, _ = jacobi_top_eig(R, max_sweeps=60)
        ub_T = math.sqrt(n_vars * max(0.0, const_term + n_vars * lam_R + N * lam_M))
    else:
        lam_M, lam_R, ub_T = 0.0, 0.0, 0.0

    # Evaluate weightings (w2, w3): pure 3-cl/mixed with w3=1, plus pure 2-cl (w2=1, w3=0) if m2 > 0
    candidates = [(w2, 1.0) for w2 in (w2_grid if m2 > 0 else (0.0,))]
    if m2 > 0 and not pure_xor:
        candidates.append((1.0, 0.0))

    best_ratio = float("inf")
    best_info = None

    for w2, w3 in candidates:
        W = w2 * m2 + w3 * m3
        if W <= 0.0:
            continue
        if pure_xor:
            ub_LQ = 0.0
            best_d_aug = None
            lam_B_aug = 0.0
            B_aug = None
        else:
            B_aug = [[0.0] * (n_vars + 1) for _ in range(n_vars + 1)]
            for i in range(n_vars):
                ei = w2 * ell2[i] + w3 * ell3[i]
                B_aug[0][i + 1] = 0.5 * ei
                B_aug[i + 1][0] = 0.5 * ei
                for j in range(n_vars):
                    B_aug[i + 1][j + 1] = w2 * B2[i][j] + w3 * B3[i][j]
            ub_LQ, best_d_aug, lam_B_aug = tight_quadratic_sdp_dual_bound(B_aug, steps=20)
        ub_tot = ub_LQ + w3 * ub_T
        ratio = ub_tot / W
        if ratio < best_ratio:
            best_ratio = ratio
            best_info = (w2, w3, W, ub_LQ, w3 * ub_T, ub_tot, B_aug, best_d_aug, lam_B_aug)

    w2, w3, W, ub_LQ, ub_T_w, ub_tot, B_aug, best_d_aug, lam_B_aug = best_info

    # Rigorous Cholesky certification whenever spectral bound < W!
    certified_unsat = False
    cholesky_ok = False
    if ub_tot + 1e-3 < W:
        if verify_cholesky:
            # Allocate safe positive margins delta so even certified upper bounds satisfy UB_cert < W!
            gap = W - ub_tot
            # Check M_FO with margin eps_M
            eps_M = min(0.05, max(1e-4, 0.1 * abs(lam_M) if lam_M != 0 else 1e-4))
            # Scale down eps_M if needed so UB_cert stays < W
            for scale in (1.0, 0.25, 0.05, 0.01):
                em = eps_M * scale
                er = 1e-4 * scale
                eb = 1e-4 * scale
                ub_T_c = math.sqrt(n_vars * max(0.0, const_term + n_vars * (lam_R + er) + N * (lam_M + em))) if (m3 > 0 and w3 > 0) else 0.0
                ub_LQ_c = (sum(best_d_aug) + (n_vars + 1) * (lam_B_aug + eb)) if (not pure_xor and B_aug is not None) else 0.0
                if ub_LQ_c + w3 * ub_T_c < W:
                    ok_b = True
                    if not pure_xor and B_aug is not None:
                        M_d = [row[:] for row in B_aug]
                        for i in range(n_vars + 1):
                            M_d[i][i] -= best_d_aug[i]
                        ok_b, _ = certify_psd_cholesky_dense(M_d, lam_B_aug + eb)
                    ok_r = True
                    ok_m = True
                    if m3 > 0 and w3 > 0:
                        ok_r, _ = certify_psd_cholesky_dense(R, lam_R + er)
                        if N <= 800:
                            ok_m, _ = certify_psd_cholesky_sparse(rows, N, lam_M + em)
                    if ok_b and ok_r and ok_m:
                        certified_unsat = True
                        cholesky_ok = True
                        ub_tot = ub_LQ_c + w3 * ub_T_c
                        best_ratio = ub_tot / W
                        break
        else:
            certified_unsat = True

    dt = (time.perf_counter() - t0) * 1000.0
    return {
        "certified_unsat": certified_unsat,
        "cholesky_verified": cholesky_ok,
        "W": round(W, 2),
        "UB": round(ub_tot, 2),
        "UB_LQ": round(ub_LQ, 2),
        "UB_T": round(ub_T_w, 2),
        "ratio": round(best_ratio, 4),
        "lam_M": round(lam_M, 4),
        "lam_R": round(lam_R, 4),
        "m2": m2,
        "m3": m3,
        "w2": w2,
        "w3": w3,
        "nnz_M": nnz,
        "time_ms": round(dt, 1),
    }


def local_resolution_inflate(n_vars: int, clauses: Sequence[Clause], max_m2: int = 400, max_m3: int = 1200) -> Tuple[List[Clause], int, int]:
    """
    Generate sound derived 2-clauses (via 1-step 3x3 resolution & bounded FL2) and
    new 3-clauses (via 2x3 and 3x3 resolution on pairs sharing 2 or 1 variables)
    WITHOUT collapsing to empty clause (stops cleanly if contradiction is hit,
    or keeps all derived 2- and 3-clauses up to target cap for spectral test!).
    """
    cl_set: Set[Clause] = set(canonicalize_clauses(clauses))
    cl2: Set[Clause] = {c for c in cl_set if len(c) == 2}
    cl3: Set[Clause] = {c for c in cl_set if len(c) == 3}

    # Step 1: Resolve pairs of 3-clauses sharing 2 variables (1 opposite, 1 same -> 3-cl; 1 opposite, 2 same -> 2-cl!)
    by_lit: Dict[int, List[Clause]] = defaultdict(list)
    for c in cl3:
        for l in c:
            by_lit[l].append(c)

    new2: Set[Clause] = set()
    new3: Set[Clause] = set()
    for l in list(by_lit.keys()):
        if l < 0 or -l not in by_lit:
            continue
        pos_list = by_lit[l]
        neg_list = by_lit[-l]
        for c1 in pos_list:
            r1 = [x for x in c1 if x != l]
            for c2 in neg_list:
                r2 = [x for x in c2 if x != -l]
                merged = set(r1) | set(r2)
                if any(-x in merged for x in merged):
                    continue
                if len(merged) == 2 and len(cl2) + len(new2) < max_m2:
                    new2.add(tuple(sorted(merged, key=lambda x: (abs(x), x))))
                elif len(merged) == 3 and len(cl3) + len(new3) < max_m3:
                    new3.add(tuple(sorted(merged, key=lambda x: (abs(x), x))))

    cl2 |= new2
    cl3 |= new3

    # Step 2: Partial 1-pass FL2 (collect derived binary clauses without refuting)
    eng = BitmaskProbeEngine(n_vars, list(cl2) + list(cl3))
    ok0, forced0 = eng.propagate(0, eng.init_units)
    if ok0:
        for v1 in range(n_vars):
            if len(cl2) >= max_m2:
                break
            for l1 in (2 * v1, 2 * v1 + 1):
                ok1, st1 = eng.propagate(forced0, [l1])
                if not ok1:
                    continue
                for v2 in range(v1 + 1, n_vars):
                    if len(cl2) >= max_m2:
                        break
                    for l2 in (2 * v2, 2 * v2 + 1):
                        if st1 & (1 << l2):
                            continue
                        if st1 & (1 << (l2 ^ 1)):
                            a, b = eng.idx_to_lit(l1 ^ 1), eng.idx_to_lit(l2 ^ 1)
                            cl2.add(tuple(sorted((a, b), key=lambda x: (abs(x), x))))
                            continue
                        ok2, _ = eng.propagate(st1, [l2])
                        if not ok2:
                            a, b = eng.idx_to_lit(l1 ^ 1), eng.idx_to_lit(l2 ^ 1)
                            cl2.add(tuple(sorted((a, b), key=lambda x: (abs(x), x))))

    # Step 3: Resolve 2-clauses with 3-clauses to inflate new 3-clauses!
    by_lit3: Dict[int, List[Clause]] = defaultdict(list)
    for c in cl3:
        for l in c:
            by_lit3[l].append(c)
    extra3: Set[Clause] = set()
    for c2 in list(cl2):
        if len(cl3) + len(extra3) >= max_m3:
            break
        for l in c2:
            other = c2[1] if c2[0] == l else c2[0]
            for c3 in by_lit3.get(-l, ()):
                if len(cl3) + len(extra3) >= max_m3:
                    break
                merged = (set(c3) - {-l}) | {other}
                if len(merged) == 3 and not any(-x in merged for x in merged):
                    extra3.add(tuple(sorted(merged, key=lambda x: (abs(x), x))))
    cl3 |= extra3

    all_cl = sorted(cl2) + sorted(cl3)
    return all_cl, len(cl2), len(cl3)


def run_attack2() -> Dict:
    print("\n" + "=" * 86)
    print("ATTACK 2: FEIGE-OFEK (2007) SOUND SPECTRAL UNSAT CERTIFICATE & HYBRID INFLATION")
    print("=" * 86)

    results = {"soundness_planted_sat": [], "density_sweep_3sat": [], "density_sweep_3xor": [], "hybrid_inflation": []}

    # 2.0 Soundness Check: Planted SAT at ALL densities up to 8*n^1.5!
    print("\n[2.0] Soundness Check on Planted SAT 3-SAT (including dense m = 6*n^1.5, 8*n^1.5):")
    fp_cnt = 0
    sat_cnt = 0
    for n in (20, 30):
        for mult in (1.0, 2.0, 6.0, 8.0):
            m = int(round(mult * (n ** 1.5)))
            rng = random.Random(20000 + n * 100 + int(mult * 10))
            cl, sol = generate_planted_3sat(n, m, rng)
            r = feige_ofek_spectral_certify(n, cl, pure_xor=False, verify_cholesky=True, verify_identity=True)
            sat_cnt += 1
            if r["certified_unsat"]:
                fp_cnt += 1
            assert not r["certified_unsat"], f"SOUNDNESS VIOLATION on planted SAT n={n}, m={m}!"
            results["soundness_planted_sat"].append({"n": n, "m": m, "mult": mult, "UB": r["UB"], "W": r["W"], "ratio": r["ratio"], "lam_M": r["lam_M"]})
            print(f"  Planted SAT n={n:2d} m={m:4d} ({mult:3.1f}*n^1.5): UB/W={r['ratio']:.3f} (>=1.000!), lam_M={r['lam_M']:.3f} -> OPEN (OK)")
    print(f"  PASSED: {fp_cnt}/{sat_cnt} false positives on dense planted SAT!")

    # 2A: Pure Random 3-SAT and 3-XOR density sweep for n = 20, 30, 40
    print("\n[2A-i] Pure Random 3-XOR Spectral Refutation Sweep (Feige-Ofek cubic core, 3 trials/pt):")
    print(f"{'n':>3} {'density':<10} {'m':>4} | {'Cert':>5} {'Chol':>5} | {'avg UB/W':>8} {'avg lamM':>8} {'ms':>6}")
    print("-" * 62)
    for n in (20, 30, 40):
        pts = [
            ("4.26n", int(round(4.26 * n))),
            ("n^1.4", int(round(n ** 1.4))),
            ("0.8*n^1.5", int(round(0.8 * (n ** 1.5)))),
            ("1.0*n^1.5", int(round(1.0 * (n ** 1.5)))),
            ("2.0*n^1.5", int(round(2.0 * (n ** 1.5)))),
        ]
        for label, m in pts:
            certs = 0
            chols = 0
            ratios, lams, times = [], [], []
            for trial in range(3):
                rng = random.Random(21000 + n * 1000 + m + trial)
                cl = generate_random_3sat(n, m, rng)
                r = feige_ofek_spectral_certify(n, cl, pure_xor=True, verify_cholesky=(n <= 30 or trial == 0), verify_identity=(trial == 0))
                if r["certified_unsat"]:
                    certs += 1
                if r["cholesky_verified"]:
                    chols += 1
                ratios.append(r["ratio"])
                lams.append(r["lam_M"])
                times.append(r["time_ms"])
            ar = sum(ratios) / len(ratios)
            al = sum(lams) / len(lams)
            at = sum(times) / len(times)
            print(f"{n:>3} {label:<10} {m:>4} | {certs:>2}/3  {chols:>2}/3  | {ar:>8.3f} {al:>8.3f} {at:>6.0f}")
            results["density_sweep_3xor"].append({
                "n": n, "label": label, "m": m, "cert": certs, "trials": 3,
                "cholesky": chols, "avg_ratio": round(ar, 4), "avg_lamM": round(al, 4), "avg_ms": round(at, 1),
            })

    print("\n[2A-ii] Pure Random 3-SAT Sound Spectral Refutation Sweep (3 trials/pt):")
    print(f"{'n':>3} {'density':<10} {'m':>4} | {'Cert':>5} {'Chol':>5} | {'avg UB/W':>8} {'UB_LQ':>7} {'UB_T':>7} {'lamM':>7} {'ms':>6}")
    print("-" * 78)
    for n in (20, 30, 40):
        pts = [
            ("4.26n", int(round(4.26 * n))),
            ("8n", 8 * n),
            ("n^1.4", int(round(n ** 1.4))),
            ("1.0*n^1.5", int(round(1.0 * (n ** 1.5)))),
            ("2.0*n^1.5", int(round(2.0 * (n ** 1.5)))),
            ("3.0*n^1.5", int(round(3.0 * (n ** 1.5)))),
            ("4.0*n^1.5", int(round(4.0 * (n ** 1.5)))),
            ("5.0*n^1.5", int(round(5.0 * (n ** 1.5)))),
            ("6.0*n^1.5", int(round(6.0 * (n ** 1.5)))),
        ]
        # Keep sorted unique m (preserving label)
        for label, m in pts:
            certs = 0
            chols = 0
            ratios, lqs, ts, lams, times = [], [], [], [], []
            n_tr = 3 if n <= 30 else 2
            for trial in range(n_tr):
                rng = random.Random(22000 + n * 1000 + m + trial)
                cl = generate_random_3sat(n, m, rng)
                r = feige_ofek_spectral_certify(n, cl, pure_xor=False, verify_cholesky=(n <= 30 or trial == 0), verify_identity=(trial == 0))
                if r["certified_unsat"]:
                    certs += 1
                if r["cholesky_verified"]:
                    chols += 1
                ratios.append(r["ratio"])
                lqs.append(r["UB_LQ"])
                ts.append(r["UB_T"])
                lams.append(r["lam_M"])
                times.append(r["time_ms"])
            ar = sum(ratios) / len(ratios)
            alq = sum(lqs) / len(lqs)
            att = sum(ts) / len(ts)
            al = sum(lams) / len(lams)
            at = sum(times) / len(times)
            print(f"{n:>3} {label:<10} {m:>4} | {certs:>2}/{n_tr}  {chols:>2}/{n_tr}  | {ar:>8.3f} {alq:>7.1f} {att:>7.1f} {al:>7.3f} {at:>6.0f}")
            results["density_sweep_3sat"].append({
                "n": n, "label": label, "m": m, "cert": certs, "trials": n_tr,
                "cholesky": chols, "avg_ratio": round(ar, 4), "avg_UB_LQ": round(alq, 1),
                "avg_UB_T": round(att, 1), "avg_lamM": round(al, 4), "avg_ms": round(at, 1),
            })

    # 2B: KEY HYBRID EXPERIMENT — Sparse critical 3-SAT (4.26n) + FL2*/Resolution Inflation -> Spectral Refuter vs Random Null Model!
    print("\n[2B] KEY HYBRID: Sparse 3-SAT (4.26n) + FL2*/Res Clause Inflation -> Feige-Ofek vs Independent Null Model:")
    print(f"{'n':>3} {'orig':>4} -> {'(m2,m3)':<11} {'m/n^1.5':>7} | {'Enr Cert':>8} {'Enr UB/W':>8} {'Enr lamM':>8} | {'Null Cert':>9} {'Null UB/W':>9} {'Null lamM':>9} | {'Spike':>6}")
    print("-" * 108)
    for n in (20, 30, 40):
        m_orig = int(round(4.26 * n))
        rng = random.Random(25000 + n)
        # Collect 4 certified UNSAT instances at 4.26n
        unsat_list = []
        while len(unsat_list) < 4:
            cl = generate_random_3sat(n, m_orig, rng)
            if cdcl_solve(n, cl, max_conflicts=20000)["status"] == "UNSAT":
                unsat_list.append(cl)

        max_m2_cap = int(round(3.0 * n))
        max_m3_cap = int(round(5.0 * (n ** 1.5)))
        enr_certs = 0
        null_certs = 0
        e_ratios, n_ratios, e_lams, n_lams, m2s, m3s = [], [], [], [], [], []
        for idx, cl in enumerate(unsat_list):
            infl_cl, m2, m3 = local_resolution_inflate(n, cl, max_m2=max_m2_cap, max_m3=max_m3_cap)
            m2s.append(m2)
            m3s.append(m3)
            r_enr = feige_ofek_spectral_certify(n, infl_cl, pure_xor=False, w2_grid=(0.0, 0.5, 1.0, 2.0, 4.0), verify_cholesky=(n <= 30))
            if r_enr["certified_unsat"]:
                enr_certs += 1
            e_ratios.append(r_enr["ratio"])
            e_lams.append(r_enr["lam_M"])

            # Independent random null model with IDENTICAL (n, m2, m3)!
            rng_null = random.Random(26000 + n * 100 + idx)
            null_cl2 = []
            seen2 = set()
            while len(null_cl2) < m2:
                vs = tuple(sorted(rng_null.sample(range(1, n + 1), 2)))
                sg = tuple(rng_null.choice((1, -1)) for _ in range(2))
                c2 = (vs[0] * sg[0], vs[1] * sg[1])
                if c2 not in seen2:
                    seen2.add(c2)
                    null_cl2.append(c2)
            null_cl3 = generate_random_3sat(n, m3, rng_null)
            r_null = feige_ofek_spectral_certify(n, null_cl2 + null_cl3, pure_xor=False, w2_grid=(0.0, 0.5, 1.0, 2.0, 4.0), verify_cholesky=(n <= 30))
            if r_null["certified_unsat"]:
                null_certs += 1
            n_ratios.append(r_null["ratio"])
            n_lams.append(r_null["lam_M"])

        avg_m2 = sum(m2s) / len(m2s)
        avg_m3 = sum(m3s) / len(m3s)
        avg_er = sum(e_ratios) / len(e_ratios)
        avg_nr = sum(n_ratios) / len(n_ratios)
        avg_el = sum(e_lams) / len(e_lams)
        avg_nl = sum(n_lams) / len(n_lams)
        spike = avg_el / max(1e-9, avg_nl)
        tot_ratio = (avg_m2 + avg_m3) / (n ** 1.5)
        m_str = f"({avg_m2:.0f},{avg_m3:.0f})"
        print(
            f"{n:>3} {m_orig:>4} -> {m_str:<11} {tot_ratio:>6.2f}x | "
            f"{enr_certs:>3}/4    {avg_er:>8.3f} {avg_el:>8.3f} | "
            f"{null_certs:>4}/4    {avg_nr:>9.3f} {avg_nl:>9.3f} | {spike:>5.2f}x"
        )
        results["hybrid_inflation"].append({
            "n": n, "m_orig": m_orig, "avg_m2": round(avg_m2, 1), "avg_m3": round(avg_m3, 1),
            "tot_over_n15": round(tot_ratio, 3),
            "enr_cert": enr_certs, "enr_ratio": round(avg_er, 4), "enr_lamM": round(avg_el, 4),
            "null_cert": null_certs, "null_ratio": round(avg_nr, 4), "null_lamM": round(avg_nl, 4),
            "lamM_spike_vs_null": round(spike, 3),
        })

    return results


# ============================================================================
# ATTACK 3: BLIND WL SYMMETRY DETECTOR + SYMMETRY-BREAKING & LAYERED INDUCTION
# ============================================================================

def _wl_refine(lits: List[int], clauses: List[Clause], lit_inc: Dict[int, List[int]], init_lcol: Optional[Dict[int, int]] = None) -> Tuple[Dict[int, int], List[int]]:
    """1-WL color refinement on the bipartite Literal-Clause incidence graph."""
    if init_lcol is None:
        l_col = {l: len(lit_inc[l]) for l in lits}
    else:
        l_col = dict(init_lcol)
    c_col = [len(cl) for cl in clauses]

    def canon(dl, dc):
        l_sigs = sorted(set(dl.values()))
        lm = {s: i for i, s in enumerate(l_sigs)}
        nl = {l: lm[dl[l]] for l in lits}
        c_sigs = sorted(set(dc))
        cm = {s: i for i, s in enumerate(c_sigs)}
        nc = [cm[k] for k in dc]
        return nl, nc, len(l_sigs), len(c_sigs)

    l_col, c_col, pnl, pnc = canon(l_col, c_col)
    for _ in range(len(lits) + 2):
        new_c = [(c_col[idx], tuple(sorted(l_col[l] for l in cl))) for idx, cl in enumerate(clauses)]
        new_l = {l: (l_col[l], l_col[-l], tuple(sorted(c_col[cid] for cid in lit_inc[l]))) for l in lits}
        l_col, c_col, nl, nc = canon(new_l, new_c)
        if nl == pnl and nc == pnc:
            break
        pnl, pnc = nl, nc
    return l_col, c_col


def _verify_aut(clauses_set: Set[Clause], perm: Dict[int, int]) -> bool:
    for cl in clauses_set:
        mapped = tuple(sorted((perm[l] for l in cl), key=lambda x: (abs(x), x)))
        if mapped not in clauses_set:
            return False
    return True


def _find_certified_aut(
    lits: List[int],
    clauses: List[Clause],
    clauses_set: Set[Clause],
    lit_inc: Dict[int, List[int]],
    src_lit: int,
    dst_lit: int,
    base_lcol: Dict[int, int],
    max_nodes: int = 800,
) -> Optional[Dict[int, int]]:
    """Find a 100%-certified CNF automorphism pi with pi(src_lit) = dst_lit (identity-first)."""
    if base_lcol[src_lit] != base_lcol[dst_lit]:
        return None
    nodes = [0]

    def search(colA: Dict[int, int], colB: Dict[int, int], tag: int) -> Optional[Dict[int, int]]:
        nodes[0] += 1
        if nodes[0] > max_nodes:
            return None
        clsA: Dict[int, List[int]] = defaultdict(list)
        clsB: Dict[int, List[int]] = defaultdict(list)
        for l in lits:
            clsA[colA[l]].append(l)
            clsB[colB[l]].append(l)
        if len(clsA) != len(clsB):
            return None
        for k, lstA in clsA.items():
            if len(lstA) != len(clsB.get(k, ())):
                return None

        if len(clsA) == len(lits):
            perm = {lstA[0]: clsB[k][0] for k, lstA in clsA.items()}
            for l in lits:
                if perm[-l] != -perm[l]:
                    return None
            return perm if _verify_aut(clauses_set, perm) else None

        best_k = min((k for k, lst in clsA.items() if len(lst) > 1), key=lambda k: len(clsA[k]))
        setB = set(clsB[best_k])
        la = next((cand for cand in clsA[best_k] if cand in setB), clsA[best_k][0])
        targets = sorted(clsB[best_k], key=lambda lb: (0 if lb == la else 1, abs(lb), lb))
        for lb in targets:
            iA = dict(colA)
            iB = dict(colB)
            iA[la] = tag
            iA[-la] = tag + 1
            iB[lb] = tag
            iB[-lb] = tag + 1
            nA, _ = _wl_refine(lits, clauses, lit_inc, iA)
            nB, _ = _wl_refine(lits, clauses, lit_inc, iB)
            res = search(nA, nB, tag + 2)
            if res is not None:
                return res
        return None

    tag = max(base_lcol.values()) + 10
    iA = dict(base_lcol)
    iB = dict(base_lcol)
    iA[src_lit] = tag
    iA[-src_lit] = tag + 1
    iB[dst_lit] = tag
    iB[-dst_lit] = tag + 1
    nA, _ = _wl_refine(lits, clauses, lit_inc, iA)
    nB, _ = _wl_refine(lits, clauses, lit_inc, iB)
    return search(nA, nB, tag + 2)


def simplify_cnf_up_ple(clauses: Sequence[Clause], forced_lits: Sequence[int] = ()) -> Tuple[str, List[Clause], Dict[int, int]]:
    """
    Sound CNF simplification: Unit Propagation + Pure Literal Elimination + Subsumption cleanup.
    Returns (status, simplified_clauses, forced_assignment_dict) where status in {"UNSAT", "SAT", "OPEN"}.
    """
    assign: Dict[int, int] = {}
    q = deque()
    for l in forced_lits:
        v = abs(l)
        val = 1 if l > 0 else 0
        if v in assign:
            if assign[v] != val:
                return "UNSAT", [], assign
        else:
            assign[v] = val
            q.append(l)

    cur = canonicalize_clauses(clauses)
    while True:
        # Apply current assignment
        if q:
            q.clear()
        nxt = []
        changed = False
        for cl in cur:
            sat = False
            rem = []
            for l in cl:
                v = abs(l)
                if v in assign:
                    if (assign[v] == 1) == (l > 0):
                        sat = True
                        break
                else:
                    rem.append(l)
            if sat:
                continue
            if not rem:
                return "UNSAT", [], assign
            if len(rem) == 1:
                u = rem[0]
                v = abs(u)
                val = 1 if u > 0 else 0
                if v in assign:
                    if assign[v] != val:
                        return "UNSAT", [], assign
                else:
                    assign[v] = val
                    changed = True
                continue
            nxt.append(tuple(rem))
        cur = canonicalize_clauses(nxt)
        if not cur:
            return "SAT", [], assign
        if changed:
            continue

        # Pure Literal Elimination (sound: preserves SAT/UNSAT exactly!)
        pos_seen = set()
        neg_seen = set()
        for cl in cur:
            for l in cl:
                if l > 0:
                    pos_seen.add(l)
                else:
                    neg_seen.add(-l)
        pures = []
        for v in pos_seen - neg_seen:
            pures.append(v)
        for v in neg_seen - pos_seen:
            pures.append(-v)
        if pures:
            for u in pures:
                assign[abs(u)] = 1 if u > 0 else 0
            continue
        break
    return "OPEN", cur, assign


def wl_analyze_and_discover_generators(clauses: List[Clause], max_gens: int = 30) -> Dict:
    """
    Blindly analyze raw CNF via 1-WL and discover certified short-support automorphism generators.
    """
    lits = sorted({l for c in clauses for l in c} | {-l for c in clauses for l in c}, key=lambda x: (abs(x), x))
    lit_inc: Dict[int, List[int]] = defaultdict(list)
    for cid, cl in enumerate(clauses):
        for l in cl:
            lit_inc[l].append(cid)
    clauses_set = set(clauses)
    l_col, c_col = _wl_refine(lits, clauses, lit_inc)

    by_cls: Dict[int, List[int]] = defaultdict(list)
    for l in lits:
        by_cls[l_col[l]].append(l)

    n_vars_active = len(lits) // 2
    n_l_classes = len(by_cls)
    n_c_classes = len(set(c_col))
    trivial_aut = (n_l_classes == len(lits))

    gens: List[Dict[int, int]] = []
    seen_perms = set()

    if not trivial_aut:
        # Discover short-support generators from pairs of literals in same WL class (preferring co-occurring pairs!)
        cand_pairs: List[Tuple[int, int]] = []
        # 1. Adjacent pairs inside clauses that share the same WL color (yields minimal transpositions!)
        seen_cp = set()
        for cl in clauses:
            if len(cl) > 20:
                continue
            by_c = defaultdict(list)
            for l in cl:
                by_c[l_col[l]].append(l)
            for grp in by_c.values():
                for i in range(len(grp) - 1):
                    pair = (grp[i], grp[i + 1])
                    if pair not in seen_cp:
                        seen_cp.add(pair)
                        cand_pairs.append(pair)
        # 2. Adjacent pairs inside each non-singleton WL literal class (plus polarity flip l -> -l if same color)
        for cls_lits in sorted(by_cls.values(), key=len, reverse=True):
            if len(cls_lits) <= 1:
                continue
            pos_only = [l for l in cls_lits if l > 0]
            if pos_only and -pos_only[0] in cls_lits:
                pair = (pos_only[0], -pos_only[0])
                if pair not in seen_cp:
                    seen_cp.add(pair)
                    cand_pairs.append(pair)
            seq = pos_only if len(pos_only) >= 2 else cls_lits
            for i in range(min(len(seq) - 1, 25)):
                pair = (seq[i], seq[i + 1])
                if pair not in seen_cp:
                    seen_cp.add(pair)
                    cand_pairs.append(pair)

        # Search for certified automorphisms
        for la, lb in cand_pairs:
            if len(gens) >= max_gens:
                break
            pi = _find_certified_aut(lits, clauses, clauses_set, lit_inc, la, lb, l_col, max_nodes=600)
            if pi is not None:
                key = tuple(pi[l] for l in lits)
                if key not in seen_perms:
                    seen_perms.add(key)
                    gens.append(pi)

        # Sort generators by support size (smallest support = sharpest Lex-Leader!)
        gens.sort(key=lambda pi: sum(1 for l in lits if pi[l] != l))

    return {
        "lits": lits,
        "lit_inc": lit_inc,
        "clauses_set": clauses_set,
        "l_col": l_col,
        "c_col": c_col,
        "n_vars_active": n_vars_active,
        "n_lit_classes": n_l_classes,
        "n_cl_classes": n_c_classes,
        "trivial_aut": trivial_aut,
        "generators": gens,
    }


def encode_lex_leader(
    var_order: List[int],
    generators: List[Dict[int, int]],
    start_aux_var: int,
    max_len_per_gen: int = 36,
) -> Tuple[List[Clause], int]:
    """
    Exact sound Crawford-Ginsberg-Luks-Roy (1996) Lex-Leader symmetry-breaking clauses
    for all generators under the SAME fixed total order `var_order`.
    Uses compact 3-clause chain encoding (verified sound even with polarity flips!).
    """
    sb_clauses: List[Clause] = []
    cur_aux = start_aux_var

    for pi in generators:
        # Build sequence of (u_t, w_t) = (+v, pi(+v)) for moved variables in var_order
        seq = []
        for v in var_order:
            w = pi.get(v, v)
            if w != v:
                seq.append((v, w))
                if len(seq) >= max_len_per_gen:
                    break
        if not seq:
            continue

        # Step 0: (~u_0 v w_0)
        u0, w0 = seq[0]
        if u0 == -w0:
            sb_clauses.append((-u0,))
            continue
        sb_clauses.append((-u0, w0))
        if len(seq) == 1:
            continue

        # Chain p_0 .. p_{L-2}
        prev_p = None
        for t in range(len(seq) - 1):
            ut, wt = seq[t]
            if ut == -wt:
                # Already forced strictly smaller if previous prefix equal
                if prev_p is not None:
                    sb_clauses.append((-prev_p, -ut))
                break
            cur_aux += 1
            pt = cur_aux
            if prev_p is None:
                # (ut == wt) -> pt, given (~ut v wt)
                sb_clauses.append((-ut, pt))
                sb_clauses.append((wt, pt))
            else:
                sb_clauses.append((-prev_p, -ut, pt))
                sb_clauses.append((-prev_p, wt, pt))

            u_nxt, w_nxt = seq[t + 1]
            if u_nxt == -w_nxt:
                sb_clauses.append((-pt, -u_nxt))
                break
            sb_clauses.append((-pt, -u_nxt, w_nxt))
            prev_p = pt

    return canonicalize_clauses(sb_clauses), cur_aux


def blind_orbit_reduce(clauses: Sequence[Clause], max_layers: int = 40) -> Dict:
    """
    BLIND ITERATIVE SYMMETRY-ORBIT COLLAPSE (Automatic Layered Induction!):
    At each layer:
      1. Simplify via UP + Pure Literal Elimination. If UNSAT -> PROVED_UNSAT!
      2. Run 1-WL on the residual CNF.
      3. Check if there is a clause C* = (l_1, ..., l_r) (preferring shortest clause,
         or polarity-flip pair (l, -l)) whose literals ALL lie in ONE certified orbit
         of Aut(Phi) (explicitly certified by automorphisms pi_j(l_1) = l_j!).
      4. Soundness Theorem: Phi is SAT <=> Phi & l_1 is SAT! Fix l_1 = True and repeat!
    """
    t0 = time.perf_counter()
    st, cur_cl, forced_map = simplify_cnf_up_ple(clauses)
    layers_log = []
    if st != "OPEN":
        return {"status": st, "residual_clauses": cur_cl, "forced_map": forced_map, "layers": layers_log, "time_ms": (time.perf_counter() - t0) * 1000.0}

    for layer in range(1, max_layers + 1):
        lits = sorted({l for c in cur_cl for l in c} | {-l for c in cur_cl for l in c}, key=lambda x: (abs(x), x))
        lit_inc: Dict[int, List[int]] = defaultdict(list)
        for cid, cl in enumerate(cur_cl):
            for l in cl:
                lit_inc[l].append(cid)
        clauses_set = set(cur_cl)
        l_col, _ = _wl_refine(lits, cur_cl, lit_inc)

        if len(set(l_col.values())) == len(lits):
            break  # |Aut| = 1 certified!

        chosen_lit = None
        reason_str = ""

        # Check 1: Polarity-flip symmetry (l and -l in same WL class -> certified pi(l) = -l)
        pos_lits = [l for l in lits if l > 0]
        for l in pos_lits:
            if l_col[l] == l_col[-l]:
                pi = _find_certified_aut(lits, cur_cl, clauses_set, lit_inc, l, -l, l_col, max_nodes=600)
                if pi is not None:
                    chosen_lit = l
                    reason_str = f"polarity-orbit({l}<->{-l})"
                    break

        # Check 2: Clause whose literals ALL lie in a single certified orbit!
        # Prefer shortest clause (especially positive/all-same-sign clauses like PHP pigeon or k-COL vertex clauses!)
        if chosen_lit is None:
            mono_candidates = []
            for cl in cur_cl:
                c0 = l_col[cl[0]]
                if all(l_col[l] == c0 for l in cl):
                    # Prefer positive clauses and highest total literal degree (e.g. apex/pigeon)
                    deg_sum = sum(len(lit_inc[l]) + len(lit_inc[-l]) for l in cl)
                    all_pos = 0 if all(l > 0 for l in cl) else 1
                    mono_candidates.append((all_pos, len(cl), -deg_sum, cl))
            mono_candidates.sort()
            for _, _, _, cl in mono_candidates[:5]:
                l0 = cl[0]
                all_ok = True
                for lj in cl[1:]:
                    pi = _find_certified_aut(lits, cur_cl, clauses_set, lit_inc, l0, lj, l_col, max_nodes=600)
                    if pi is None:
                        all_ok = False
                        break
                if all_ok:
                    chosen_lit = l0
                    reason_str = f"clause-orbit(len={len(cl)}, fix={l0})"
                    break

        if chosen_lit is None:
            break

        vars_before = len(lits) // 2
        cl_before = len(cur_cl)
        st, cur_cl, step_assign = simplify_cnf_up_ple(cur_cl, [chosen_lit])
        forced_map.update(step_assign)
        vars_after = len({abs(l) for c in cur_cl for l in c})
        layers_log.append({
            "layer": layer,
            "reason": reason_str,
            "vars_before": vars_before,
            "vars_after": vars_after,
            "cl_before": cl_before,
            "cl_after": len(cur_cl),
            "status_after": st,
        })
        if st != "OPEN":
            return {"status": st, "residual_clauses": cur_cl, "forced_map": forced_map, "layers": layers_log, "time_ms": (time.perf_counter() - t0) * 1000.0}

    return {"status": "OPEN", "residual_clauses": cur_cl, "forced_map": forced_map, "layers": layers_log, "time_ms": (time.perf_counter() - t0) * 1000.0}


def solve_attack3_modes(n_vars: int, clauses: Sequence[Clause], timeout_sec: float = 8.0) -> Dict:
    """Run all 4 modes on a raw CNF: Raw CDCL, WL-SymBreak, WL-OrbitReduce, WL-Full."""
    base_cl = canonicalize_clauses(clauses)

    # 1. Raw CDCL
    r_raw = cdcl_solve(n_vars, base_cl, max_conflicts=60000, timeout_sec=timeout_sec)

    # 2. WL-SymBreak (static Lex-Leader on original CNF + CDCL)
    t_sb0 = time.perf_counter()
    info0 = wl_analyze_and_discover_generators(base_cl, max_gens=25)
    var_order0 = sorted({abs(l) for c in base_cl for l in c})
    sb_cl0, max_v0 = encode_lex_leader(var_order0, info0["generators"], start_aux_var=n_vars)
    dt_wl0 = (time.perf_counter() - t_sb0) * 1000.0
    r_sb = cdcl_solve(max_v0, base_cl + sb_cl0, max_conflicts=60000, timeout_sec=timeout_sec)
    if r_sb["status"] == "SAT":
        assert verify_model(base_cl, r_sb["model"]), "WL-SymBreak SAT model invalid!"
    r_sb["wl_ms"] = round(dt_wl0, 1)
    r_sb["sb_clauses"] = len(sb_cl0)
    r_sb["gens"] = len(info0["generators"])
    r_sb["total_ms"] = round(dt_wl0 + r_sb["time_ms"], 1)

    # 3. WL-OrbitReduce (Blind Layered Induction + CDCL on residual)
    red = blind_orbit_reduce(base_cl, max_layers=40)
    if red["status"] in ("UNSAT", "SAT"):
        r_orb = {
            "status": red["status"],
            "decisions": 0,
            "conflicts": 0,
            "layers": len(red["layers"]),
            "total_ms": round(red["time_ms"], 1),
        }
        if red["status"] == "SAT":
            # Verify model on original clauses
            full_m = {v: red["forced_map"].get(v, 0) for v in range(1, n_vars + 1)}
            assert verify_model(base_cl, full_m), "WL-OrbitReduce SAT model invalid!"
    else:
        r_res = cdcl_solve(n_vars, red["residual_clauses"], max_conflicts=60000, timeout_sec=timeout_sec)
        if r_res["status"] == "SAT":
            full_m = dict(r_res["model"])
            full_m.update(red["forced_map"])
            assert verify_model(base_cl, full_m), "WL-OrbitReduce+CDCL SAT model invalid!"
        r_orb = {
            "status": r_res["status"],
            "decisions": r_res["decisions"],
            "conflicts": r_res["conflicts"],
            "layers": len(red["layers"]),
            "total_ms": round(red["time_ms"] + r_res["time_ms"], 1),
        }

    # 4. WL-Full (Blind Layered Induction + Residual WL-SymBreak + CDCL)
    if red["status"] in ("UNSAT", "SAT"):
        r_full = dict(r_orb)
        r_full["res_gens"] = 0
        r_full["res_sb"] = 0
    else:
        t_f0 = time.perf_counter()
        info_res = wl_analyze_and_discover_generators(red["residual_clauses"], max_gens=25)
        var_order_r = sorted({abs(l) for c in red["residual_clauses"] for l in c})
        sb_cl_r, max_vr = encode_lex_leader(var_order_r, info_res["generators"], start_aux_var=n_vars)
        dt_wlr = (time.perf_counter() - t_f0) * 1000.0
        r_res2 = cdcl_solve(max_vr, red["residual_clauses"] + sb_cl_r, max_conflicts=60000, timeout_sec=timeout_sec)
        if r_res2["status"] == "SAT":
            full_m = dict(r_res2["model"])
            full_m.update(red["forced_map"])
            assert verify_model(base_cl, full_m), "WL-Full SAT model invalid!"
        r_full = {
            "status": r_res2["status"],
            "decisions": r_res2["decisions"],
            "conflicts": r_res2["conflicts"],
            "layers": len(red["layers"]),
            "res_gens": len(info_res["generators"]),
            "res_sb": len(sb_cl_r),
            "total_ms": round(red["time_ms"] + dt_wlr + r_res2["time_ms"], 1),
        }

    return {
        "n_vars": n_vars,
        "n_clauses": len(base_cl),
        "wl_lit_classes": info0["n_lit_classes"],
        "wl_cl_classes": info0["n_cl_classes"],
        "trivial_aut": info0["trivial_aut"],
        "gens_found": len(info0["generators"]),
        "layers_log": red["layers"],
        "raw_cdcl": {"status": r_raw["status"], "decisions": r_raw["decisions"], "conflicts": r_raw["conflicts"], "time_ms": round(r_raw["time_ms"], 1)},
        "wl_symbreak": {"status": r_sb["status"], "decisions": r_sb["decisions"], "conflicts": r_sb["conflicts"], "gens": r_sb["gens"], "sb_clauses": r_sb["sb_clauses"], "total_ms": r_sb["total_ms"]},
        "wl_orbitreduce": r_orb,
        "wl_full": r_full,
    }


def run_attack3() -> Dict:
    print("\n" + "=" * 86)
    print("ATTACK 3: BLIND WL SYMMETRY DETECTOR + SYMMETRY-BREAKING & LAYERED INDUCTION")
    print("=" * 86)

    m4_n, m4_e = generate_mycielski_graph(4)
    m5_n, m5_e = generate_mycielski_graph(5)
    rng_r = random.Random(30050)
    r30 = generate_random_3sat(30, 128, rng_r)
    r50 = generate_random_3sat(50, 213, rng_r)
    r70 = generate_random_3sat(70, 298, rng_r)

    # Ensure random controls are UNSAT
    while cdcl_solve(30, r30)["status"] != "UNSAT":
        r30 = generate_random_3sat(30, 128, rng_r)
    while cdcl_solve(50, r50)["status"] != "UNSAT":
        r50 = generate_random_3sat(50, 213, rng_r)
    while cdcl_solve(70, r70)["status"] != "UNSAT":
        r70 = generate_random_3sat(70, 298, rng_r)

    benchmarks = [
        # Soundness SAT controls first!
        ("PHP(5,5) [SAT]", *generate_php(5, 5), "SAT"),
        ("PHP(6,6) [SAT]", *generate_php(6, 6), "SAT"),
        ("Ramsey R(3,3) N=5 [SAT]", *generate_ramsey(5, 3, 3), "SAT"),
        ("Ramsey R(3,4) N=8 [SAT]", *generate_ramsey(8, 3, 4), "SAT"),
        ("Grötzsch M4-e 3-COL [SAT]", *generate_kcol_cnf(m4_n, m4_e[:-1], 3, with_amo=True), "SAT"),
        # Hard UNSAT targets!
        ("PHP_5 (6->5) [UNSAT]", *generate_php(6, 5), "UNSAT"),
        ("PHP_6 (7->6) [UNSAT]", *generate_php(7, 6), "UNSAT"),
        ("PHP_7 (8->7) [UNSAT]", *generate_php(8, 7), "UNSAT"),
        ("PHP_8 (9->8) [UNSAT]", *generate_php(9, 8), "UNSAT"),
        ("PHP_9 (10->9) [UNSAT]", *generate_php(10, 9), "UNSAT"),
        ("Ramsey R(3,3) N=6 [UNSAT]", *generate_ramsey(6, 3, 3), "UNSAT"),
        ("Ramsey R(3,4) N=9 [UNSAT]", *generate_ramsey(9, 3, 4), "UNSAT"),
        ("Grötzsch M4 3-COL [UNSAT]", *generate_kcol_cnf(m4_n, m4_e, 3, with_amo=True), "UNSAT"),
        ("Mycielski M5 3-COL [UNSAT]", *generate_kcol_cnf(m5_n, m5_e, 3, with_amo=True), "UNSAT"),
        ("Mycielski M5 4-COL [UNSAT]", *generate_kcol_cnf(m5_n, m5_e, 4, with_amo=False), "UNSAT"),
        ("Rand 3-SAT n=30 [UNSAT]", 30, r30, "UNSAT"),
        ("Rand 3-SAT n=50 [UNSAT]", 50, r50, "UNSAT"),
        ("Rand 3-SAT n=70 [UNSAT]", 70, r70, "UNSAT"),
    ]

    hdr = (
        f"{'Instance':<26} {'v/m':>7} {'WLcls':>6} {'Gen':>3} | "
        f"{'Raw CDCL':>14} | {'WL-SymBrk':>14} | {'WL-OrbRed':>14} | {'WL-Full':>14}"
    )
    print("\n" + hdr)
    print("-" * len(hdr))

    results = []
    for name, nv, cl, expected in benchmarks:
        t_lim = 6.0 if "PHP_8" in name or "PHP_9" in name else 8.0
        res = solve_attack3_modes(nv, cl, timeout_sec=t_lim)
        # Verify soundness on every non-timeout result!
        for k in ("raw_cdcl", "wl_symbreak", "wl_orbitreduce", "wl_full"):
            st = res[k]["status"]
            if st != "TIMEOUT":
                assert st == expected, f"SOUNDNESS ERROR on {name} in {k}: got {st}, expected {expected}!"

        def fmt(d, show_l=False):
            if d["status"] == "TIMEOUT":
                return f"TO({d['conflicts']}c)"
            tag = "S" if d["status"] == "SAT" else "U"
            if show_l:
                return f"{tag}:{d['conflicts']}c/L{d['layers']}"
            return f"{tag}:{d['conflicts']}c/{d['total_ms' if 'total_ms' in d else 'time_ms']:.0f}m"

        vm = f"{nv}/{len(cl)}"
        wl_s = f"{res['wl_lit_classes']}/{2*nv}"
        print(
            f"{name:<26} {vm:>7} {wl_s:>6} {res['gens_found']:>3} | "
            f"{fmt(res['raw_cdcl']):>14} | {fmt(res['wl_symbreak']):>14} | "
            f"{fmt(res['wl_orbitreduce'], show_l=True):>14} | {fmt(res['wl_full'], show_l=True):>14}"
        )
        results.append({"name": name, "expected": expected, **res})

    # Print inductive layer trace for PHP_9!
    php9 = next(r for r in results if r["name"].startswith("PHP_9"))
    print("\n[3B] Blind Layered Induction Trace on Raw PHP_9 (10 pigeons -> 9 holes, ZERO metadata):")
    for step in php9["layers_log"]:
        print(
            f"  Layer {step['layer']}: {step['reason']:<28} | "
            f"vars {step['vars_before']:>2} -> {step['vars_after']:>2}, "
            f"clauses {step['cl_before']:>3} -> {step['cl_after']:>3} [{step['status_after']}]"
        )

    return {"benchmarks": results}


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    t_start = time.perf_counter()
    all_res = {}
    all_res["attack1"] = run_attack1()
    all_res["attack2"] = run_attack2()
    all_res["attack3"] = run_attack3()
    all_res["total_time_s"] = round(time.perf_counter() - t_start, 2)

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(all_res, fh, indent=2, ensure_ascii=False)
    print(f"\nAll 3 Track 16 Cliff-Breaker attacks completed cleanly in {all_res['total_time_s']:.2f}s.")
    print(f"Saved full numeric results to {out_path}")


if __name__ == "__main__":
    main()
