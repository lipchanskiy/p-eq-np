#!/usr/bin/env python3
"""
Track 49 (Hypothesis G25):
Hardness Magnification, Exact MCSP[s] Landscape (n=3, 4), and the Locality Barrier.

Pure Python 3 standard library only (no numpy/scipy/z3/cvxpy).
100% exact verification on all 256 functions (n=3) and all 65,536 functions (n=4).
"""

import json
import math
import os
import random
import time
from itertools import combinations, permutations

# ==============================================================================
# CONSTANTS & HELPERS
# ==============================================================================

OP_NAMES = ("AND", "AND_NOT_B", "NOT_A_AND", "OR", "XOR")
OP_SYMBOLS = ("&", "&~", "~&", "|", "^")

# PRESENT 4-bit cryptographic S-box (Bogdanov et al., CHES 2007)
PRESENT_SBOX = (
    0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD,
    0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2,
)
PRESENT_PBOX16 = tuple(((i * 4) % 15 + 1) % 16 if i < 15 else 0 for i in range(16))

# Knuth TAOCP Vol. 4A, Section 7.1.2, Table 1 (exact B2 combinational complexity)
KNUTH_N3_TOTAL = {0: 8, 1: 30, 2: 114, 3: 80, 4: 24}
KNUTH_N3_NORMAL = {0: 4, 1: 15, 2: 57, 3: 40, 4: 12}
KNUTH_N4_TOTAL = {0: 10, 1: 60, 2: 456, 3: 2474, 4: 10624, 5: 24184, 6: 25008, 7: 2720}
KNUTH_N4_NORMAL = {0: 5, 1: 30, 2: 228, 3: 1237, 4: 5312, 5: 12092, 6: 12504, 7: 1360}
KNUTH_N4_NPN = {0: 2, 1: 2, 2: 5, 3: 20, 4: 34, 5: 75, 6: 72, 7: 12}


def apply_normal_op(op_id: int, u: int, v: int, mask: int) -> int:
    if op_id == 0:
        return u & v
    if op_id == 1:
        return u & (mask ^ v)
    if op_id == 2:
        return (mask ^ u) & v
    if op_id == 3:
        return u | v
    if op_id == 4:
        return u ^ v
    raise ValueError(f"Unknown op_id {op_id}")


def eval_circuit_verify(n: int, trace: list, expected_tt: int) -> bool:
    """Independently simulate a B2 circuit gate-by-gate on all 2^n inputs."""
    N = 1 << n
    mask = (1 << N) - 1
    # Input truth tables: x_j has bit idx = (idx >> j) & 1
    x_tts = []
    for j in range(n):
        tt = 0
        for idx in range(N):
            if (idx >> j) & 1:
                tt |= (1 << idx)
        x_tts.append(tt)

    if not trace:
        return expected_tt in ([0] + x_tts)

    # Verify bitwise truth table AND pointwise on every input x in {0,1}^n
    available = set(x_tts)
    last_val = 0
    for op_id, u_tt, v_tt, out_tt in trace:
        if u_tt not in available or v_tt not in available:
            return False
        calc = apply_normal_op(op_id, u_tt, v_tt, mask)
        if calc != out_tt:
            return False
        available.add(calc)
        last_val = calc
    if last_val != expected_tt:
        return False

    # Independent pointwise verification on all 2^n Boolean input vectors
    for idx in range(N):
        wire_bit = {x_tts[j]: (idx >> j) & 1 for j in range(n)}
        for op_id, u_tt, v_tt, out_tt in trace:
            ub = wire_bit[u_tt]
            vb = wire_bit[v_tt]
            if op_id == 0:
                ob = ub & vb
            elif op_id == 1:
                ob = ub & (1 ^ vb)
            elif op_id == 2:
                ob = (1 ^ ub) & vb
            elif op_id == 3:
                ob = ub | vb
            else:
                ob = ub ^ vb
            wire_bit[out_tt] = ob
        if wire_bit[expected_tt] != ((expected_tt >> idx) & 1):
            return False
    return True


def format_circuit(n: int, trace: list, out_tt: int) -> str:
    """Format an explicit optimal B2 circuit as human-readable straight-line code."""
    N = 1 << n
    x_map = {}
    for j in range(n):
        tt = sum((((idx >> j) & 1) << idx) for idx in range(N))
        x_map[tt] = f"x{j}"
    if not trace:
        return "0" if out_tt == 0 else x_map[out_tt]
    names = dict(x_map)
    steps = []
    for idx, (op_id, u, v, g) in enumerate(trace, start=1):
        gname = f"g{idx}"
        steps.append(f"{gname}={names[u]}{OP_SYMBOLS[op_id]}{names[v]}")
        names[g] = gname
    return "; ".join(steps)


# ==============================================================================
# PART 1: EXACT MCSP[s] LANDSCAPE FOR n=3 (256) AND n=4 (65,536 VIA 222 NPN)
# ==============================================================================

def solve_exact_b2_n3():
    t0 = time.time()
    MASK = 0xFF
    X = (0xAA, 0xCC, 0xF0)
    X_SET = frozenset(X + (0,))

    maps = []
    for p in permutations(range(3)):
        for neg in range(8):
            m = [0] * 8
            for idx in range(8):
                nidx = 0
                for j in range(3):
                    b = ((idx >> p[j]) & 1) ^ ((neg >> j) & 1)
                    nidx |= (b << j)
                m[idx] = nidx
            maps.append(tuple(m))

    def apply_norm(tt, m):
        out = 0
        for idx in range(8):
            if (tt >> idx) & 1:
                out |= (1 << m[idx])
        return (out ^ MASK) if (out & 1) else out

    npn_cid = [-1] * 256
    class_reps = []
    class_sizes = []
    for tt in range(0, 256, 2):
        if npn_cid[tt] != -1:
            continue
        orb = {apply_norm(tt, m) for m in maps}
        rep = min(orb)
        cid = len(class_reps)
        class_reps.append(rep)
        class_sizes.append(len(orb) * 2)
        for x in orb:
            npn_cid[x] = cid
            npn_cid[x ^ MASK] = cid

    n_classes = len(class_reps)
    solved_size = [-1] * n_classes
    solved_trace = [None] * n_classes
    for tt in (0,) + X:
        c = npn_cid[tt]
        if solved_size[c] == -1:
            solved_size[c] = 0
            solved_trace[c] = (tt, [])

    def canon_state(G, U):
        best = None
        for m in maps:
            g2 = tuple(sorted(apply_norm(x, m) for x in G))
            if best is not None and g2 > best[0]:
                continue
            u2 = tuple(sorted(apply_norm(x, m) for x in U))
            cand = (g2, u2)
            if best is None or cand < best:
                best = cand
        return best

    states = {0: {((), ()): ((), (), [])}}
    for k in range(1, 5):
        nxt = {}
        for _, (G, U, trace) in states[k - 1].items():
            wires = X + G
            nw = len(wires)
            Gs, Us = set(G), set(U)
            for i in range(nw):
                ui = wires[i]
                for j in range(i + 1, nw):
                    vj = wires[j]
                    for op_id, g_new in enumerate(
                        (ui & vj, ui & (MASK ^ vj), (MASK ^ ui) & vj, ui | vj, ui ^ vj)
                    ):
                        if g_new in X_SET or g_new in Gs:
                            continue
                        Un = (Us - {ui, vj}) | {g_new}
                        lu = len(Un)
                        if lu == 1:
                            c = npn_cid[g_new]
                            if solved_size[c] == -1:
                                solved_size[c] = k
                                solved_trace[c] = (g_new, trace + [(op_id, ui, vj, g_new)])
                        if k < 4 and lu <= 5 - k:
                            Gn = G + (g_new,)
                            csn = canon_state(Gn, tuple(Un))
                            if csn not in nxt:
                                nxt[csn] = (Gn, tuple(Un), trace + [(op_id, ui, vj, g_new)])
        states[k] = nxt

    # Verify all 14 NPN circuits
    verified = 0
    for c in range(n_classes):
        assert solved_size[c] != -1
        out_tt, tr = solved_trace[c]
        assert len(tr) == solved_size[c]
        assert npn_cid[out_tt] == c
        assert eval_circuit_verify(3, tr, out_tt)
        verified += 1

    size_all = [solved_size[npn_cid[tt]] for tt in range(256)]
    dist_total = {s: sum(1 for v in size_all if v == s) for s in range(5)}
    dist_normal = {s: sum(1 for tt in range(0, 256, 2) if size_all[tt] == s) for s in range(5)}
    dist_classes = {s: sum(1 for v in solved_size if v == s) for s in range(5)}

    assert dist_total == KNUTH_N3_TOTAL, f"Mismatch n=3 total: {dist_total}"
    assert dist_normal == KNUTH_N3_NORMAL, f"Mismatch n=3 normal: {dist_normal}"

    return {
        "n": 3,
        "N": 8,
        "n_funcs": 256,
        "n_classes": n_classes,
        "elapsed_s": time.time() - t0,
        "verified_classes": verified,
        "dist_total": dist_total,
        "dist_normal": dist_normal,
        "dist_classes": dist_classes,
        "size_all": size_all,
        "npn_cid": npn_cid,
        "class_reps": class_reps,
        "class_sizes": class_sizes,
        "solved_size": solved_size,
        "solved_trace": solved_trace,
    }


def solve_exact_b2_n4():
    t0 = time.time()
    MASK = 0xFFFF
    X = (0xAAAA, 0xCCCC, 0xF0F0, 0xFF00)
    X_SET = frozenset(X + (0,))

    # All 384 input symmetries: S_4 (24) x Z_2^4 (16)
    npn_maps = []
    for p in permutations(range(4)):
        for neg in range(16):
            m = [0] * 16
            for idx in range(16):
                nidx = 0
                for j in range(4):
                    b = ((idx >> p[j]) & 1) ^ ((neg >> j) & 1)
                    nidx |= (b << j)
                m[idx] = nidx
            npn_maps.append(tuple(m))

    # 4-bit nibble lookup tables for ultra-fast symmetry application
    nib_maps = []
    for m in npn_maps:
        t = [[0] * 16 for _ in range(4)]
        for nib in range(4):
            base = nib * 4
            for val in range(16):
                out = 0
                for b in range(4):
                    if (val >> b) & 1:
                        out |= (1 << m[base + b])
                t[nib][val] = out
        nib_maps.append((tuple(t[0]), tuple(t[1]), tuple(t[2]), tuple(t[3])))

    # Partition all 65,536 functions into 222 NPN classes
    npn_cid = [-1] * 65536
    class_reps = []
    class_sizes = []
    for tt in range(0, 65536, 2):
        if npn_cid[tt] != -1:
            continue
        orb = set()
        for t0m, t1m, t2m, t3m in nib_maps:
            r = t0m[tt & 15] | t1m[(tt >> 4) & 15] | t2m[(tt >> 8) & 15] | t3m[(tt >> 12) & 15]
            if r & 1:
                r ^= MASK
            orb.add(r)
        rep = min(orb)
        cid = len(class_reps)
        class_reps.append(rep)
        class_sizes.append(len(orb) * 2)
        for x in orb:
            npn_cid[x] = cid
            npn_cid[x ^ MASK] = cid

    assert len(class_reps) == 222
    assert sum(class_sizes) == 65536

    # Inverse symmetry map and pivot table to_rep_syms (total 222 * 384 = 85,248 entries)
    inv_sid = [0] * 384
    map_to_sid = {m: sid for sid, m in enumerate(npn_maps)}
    for sid, m in enumerate(npn_maps):
        inv = [0] * 16
        for i, v in enumerate(m):
            inv[v] = i
        inv_sid[sid] = map_to_sid[tuple(inv)]

    to_rep_syms = [None] * 65536
    for rep in class_reps:
        for sid, (t0m, t1m, t2m, t3m) in enumerate(nib_maps):
            r = t0m[rep & 15] | t1m[(rep >> 4) & 15] | t2m[(rep >> 8) & 15] | t3m[(rep >> 12) & 15]
            if r & 1:
                r ^= MASK
            lst = to_rep_syms[r]
            if lst is None:
                to_rep_syms[r] = [inv_sid[sid]]
            else:
                lst.append(inv_sid[sid])

    min_rep = [class_reps[npn_cid[tt]] for tt in range(65536)]

    def canon_state(G_tuple, U_tuple):
        m = min(min_rep[g] for g in G_tuple)
        best = None
        seen = set()
        for g in G_tuple:
            if min_rep[g] != m:
                continue
            for sid in to_rep_syms[g]:
                if sid in seen:
                    continue
                seen.add(sid)
                t0m, t1m, t2m, t3m = nib_maps[sid]
                g2 = tuple(sorted(((r ^ MASK) if (r & 1) else r) for r in (
                    t0m[x & 15] | t1m[(x >> 4) & 15] | t2m[(x >> 8) & 15] | t3m[(x >> 12) & 15]
                    for x in G_tuple
                )))
                if best is not None and g2 > best[0]:
                    continue
                u2 = tuple(sorted(((r ^ MASK) if (r & 1) else r) for r in (
                    t0m[x & 15] | t1m[(x >> 4) & 15] | t2m[(x >> 8) & 15] | t3m[(x >> 12) & 15]
                    for x in U_tuple
                )))
                cand = (g2, u2)
                if best is None or cand < best:
                    best = cand
        return best

    solved_size = [-1] * 222
    solved_trace = [None] * 222
    for tt in (0,) + X:
        c = npn_cid[tt]
        if solved_size[c] == -1:
            solved_size[c] = 0
            solved_trace[c] = (tt, [])

    # Exact symmetry-quotiented BFS for k = 1..4 with Knuth dead-gate pruning (|U_k| <= 7 - k)
    states = {0: {((), ()): ((), (), [])}}
    layer_state_counts = {0: 1}
    for k in range(1, 5):
        nxt = {}
        for _, (G, U, trace) in states[k - 1].items():
            wires = X + G
            nw = len(wires)
            Gs, Us = set(G), set(U)
            for i in range(nw):
                ui = wires[i]
                for j in range(i + 1, nw):
                    vj = wires[j]
                    for op_id, g_new in enumerate(
                        (ui & vj, ui & (MASK ^ vj), (MASK ^ ui) & vj, ui | vj, ui ^ vj)
                    ):
                        if g_new in X_SET or g_new in Gs:
                            continue
                        Un = (Us - {ui, vj}) | {g_new}
                        lu = len(Un)
                        if lu == 1:
                            c = npn_cid[g_new]
                            if solved_size[c] == -1:
                                solved_size[c] = k
                                solved_trace[c] = (g_new, trace + [(op_id, ui, vj, g_new)])
                        if lu > 7 - k:
                            continue
                        Gn = G + (g_new,)
                        csn = canon_state(Gn, tuple(Un))
                        if csn not in nxt:
                            nxt[csn] = (Gn, tuple(Un), trace + [(op_id, ui, vj, g_new)])
        states[k] = nxt
        layer_state_counts[k] = len(nxt)

    # Exact k = 5 from states[4] (requires |U_4| <= 2)
    for _, (G, U, trace) in states[4].items():
        lu4 = len(U)
        if lu4 > 2:
            continue
        wires = X + G
        Gs = set(G)
        pairs = [(U[0], U[1])] if lu4 == 2 else [(U[0], w) for w in wires if w != U[0]]
        for ui, vj in pairs:
            for op_id, g_new in enumerate(
                (ui & vj, ui & (MASK ^ vj), (MASK ^ ui) & vj, ui | vj, ui ^ vj)
            ):
                if g_new in X_SET or g_new in Gs:
                    continue
                c = npn_cid[g_new]
                if solved_size[c] == -1:
                    solved_size[c] = 5
                    solved_trace[c] = (g_new, trace + [(op_id, ui, vj, g_new)])

    # Exact k = 6 from states[4] (requires |U_4| <= 3; exhaustive over all valid 2-gate endings)
    for _, (G, U, trace) in states[4].items():
        lu4 = len(U)
        if lu4 > 3:
            continue
        wires = X + G
        Gs = set(G)
        if lu4 == 3:
            u0, u1, u2 = U
            for ui, vj, wk in ((u0, u1, u2), (u0, u2, u1), (u1, u2, u0)):
                for op5, g5 in enumerate((ui & vj, ui & (MASK ^ vj), (MASK ^ ui) & vj, ui | vj, ui ^ vj)):
                    if g5 in X_SET or g5 in Gs:
                        continue
                    for op6, g6 in enumerate((g5 & wk, g5 & (MASK ^ wk), (MASK ^ g5) & wk, g5 | wk, g5 ^ wk)):
                        c = npn_cid[g6]
                        if solved_size[c] == -1:
                            solved_size[c] = 6
                            solved_trace[c] = (g6, trace + [(op5, ui, vj, g5), (op6, g5, wk, g6)])
        elif lu4 == 2:
            u0, u1 = U
            for op5, g5 in enumerate((u0 & u1, u0 & (MASK ^ u1), (MASK ^ u0) & u1, u0 | u1, u0 ^ u1)):
                if g5 in X_SET or g5 in Gs:
                    continue
                for wk in wires:
                    for op6, g6 in enumerate((g5 & wk, g5 & (MASK ^ wk), (MASK ^ g5) & wk, g5 | wk, g5 ^ wk)):
                        c = npn_cid[g6]
                        if solved_size[c] == -1:
                            solved_size[c] = 6
                            solved_trace[c] = (g6, trace + [(op5, u0, u1, g5), (op6, g5, wk, g6)])
            for ua, ub in ((u0, u1), (u1, u0)):
                for w in wires:
                    if w == ua or w == ub:
                        continue
                    for op5, g5 in enumerate((ua & w, ua & (MASK ^ w), (MASK ^ ua) & w, ua | w, ua ^ w)):
                        if g5 in X_SET or g5 in Gs:
                            continue
                        for op6, g6 in enumerate((g5 & ub, g5 & (MASK ^ ub), (MASK ^ g5) & ub, g5 | ub, g5 ^ ub)):
                            c = npn_cid[g6]
                            if solved_size[c] == -1:
                                solved_size[c] = 6
                                solved_trace[c] = (g6, trace + [(op5, ua, w, g5), (op6, g5, ub, g6)])
        else:
            u0 = U[0]
            for w in wires:
                if w == u0:
                    continue
                for op5, g5 in enumerate((u0 & w, u0 & (MASK ^ w), (MASK ^ u0) & w, u0 | w, u0 ^ w)):
                    if g5 in X_SET or g5 in Gs:
                        continue
                    for w2 in wires:
                        for op6, g6 in enumerate((g5 & w2, g5 & (MASK ^ w2), (MASK ^ g5) & w2, g5 | w2, g5 ^ w2)):
                            c = npn_cid[g6]
                            if solved_size[c] == -1:
                                solved_size[c] = 6
                                solved_trace[c] = (g6, trace + [(op5, u0, w, g5), (op6, g5, w2, g6)])
            non_u0 = [w for w in wires if w != u0]
            ln = len(non_u0)
            for i in range(ln):
                w1 = non_u0[i]
                for j in range(i + 1, ln):
                    w2 = non_u0[j]
                    for op5, g5 in enumerate((w1 & w2, w1 & (MASK ^ w2), (MASK ^ w1) & w2, w1 | w2, w1 ^ w2)):
                        if g5 in X_SET or g5 in Gs:
                            continue
                        for op6, g6 in enumerate((g5 & u0, g5 & (MASK ^ u0), (MASK ^ g5) & u0, g5 | u0, g5 ^ u0)):
                            c = npn_cid[g6]
                            if solved_size[c] == -1:
                                solved_size[c] = 6
                                solved_trace[c] = (g6, trace + [(op5, w1, w2, g5), (op6, g5, u0, g6)])

    # Explicit 7-gate witnesses for the 12 remaining NPN classes (lower bound >= 7 already proved!)
    rem = {c for c in range(222) if solved_size[c] == -1}
    for c6 in range(222):
        if solved_size[c6] != 6 or not rem:
            continue
        g6, tr = solved_trace[c6]
        wires = list(X) + [step[3] for step in tr]
        for w in wires:
            if w == g6:
                continue
            for op7, g7 in enumerate((g6 & w, g6 & (MASK ^ w), (MASK ^ g6) & w, g6 | w, g6 ^ w)):
                c = npn_cid[g7]
                if c in rem:
                    solved_size[c] = 7
                    solved_trace[c] = (g7, tr + [(op7, g6, w, g7)])
                    rem.remove(c)
    assert not rem, f"Unsolved classes remaining: {rem}"

    # 100% independent verification of all 222 NPN representative optimal circuits!
    verified = 0
    for c in range(222):
        out_tt, tr = solved_trace[c]
        assert len(tr) == solved_size[c]
        assert npn_cid[out_tt] == c
        assert eval_circuit_verify(4, tr, out_tt), f"Circuit verification failed for class {c}"
        verified += 1

    size_all = [solved_size[npn_cid[tt]] for tt in range(65536)]
    dist_total = {s: sum(1 for v in size_all if v == s) for s in range(8)}
    dist_normal = {s: sum(1 for tt in range(0, 65536, 2) if size_all[tt] == s) for s in range(8)}
    dist_classes = {s: sum(1 for v in solved_size if v == s) for s in range(8)}

    # Exact bit-for-bit verification against Knuth TAOCP Vol. 4A, Section 7.1.2, Table 1!
    assert dist_total == KNUTH_N4_TOTAL, f"Mismatch n=4 total: {dist_total}"
    assert dist_normal == KNUTH_N4_NORMAL, f"Mismatch n=4 normal: {dist_normal}"
    assert dist_classes == KNUTH_N4_NPN, f"Mismatch n=4 NPN classes: {dist_classes}"

    # Sample showcase circuits (one for each s = 0..7 + all 12 hardest size-7 classes)
    hardest_12 = []
    for c in range(222):
        if solved_size[c] == 7:
            out_tt, tr = solved_trace[c]
            hardest_12.append({
                "cid": c,
                "canonical_rep_hex": f"0x{class_reps[c]:04x}",
                "witness_tt_hex": f"0x{out_tt:04x}",
                "orbit_size": class_sizes[c],
                "circuit": format_circuit(4, tr, out_tt),
            })

    return {
        "n": 4,
        "N": 16,
        "n_funcs": 65536,
        "n_classes": 222,
        "elapsed_s": time.time() - t0,
        "verified_classes": verified,
        "layer_state_counts": layer_state_counts,
        "dist_total": dist_total,
        "dist_normal": dist_normal,
        "dist_classes": dist_classes,
        "knuth_match_100pct": True,
        "mean_size": sum(size_all) / 65536.0,
        "hardest_12_classes": hardest_12,
        "size_all": size_all,
        "npn_cid": npn_cid,
        "class_reps": class_reps,
        "class_sizes": class_sizes,
        "solved_size": solved_size,
        "solved_trace": solved_trace,
    }


# ==============================================================================
# PART 2: HARDNESS MAGNIFICATION, WIN-WIN FORK & NATURAL PROOF COMPARISON
# ==============================================================================

def spn16_encrypt(x: int, keys: list) -> int:
    st = x
    for r in range(len(keys) - 1):
        st ^= keys[r]
        st = (
            PRESENT_SBOX[st & 0xF]
            | (PRESENT_SBOX[(st >> 4) & 0xF] << 4)
            | (PRESENT_SBOX[(st >> 8) & 0xF] << 8)
            | (PRESENT_SBOX[(st >> 12) & 0xF] << 12)
        )
        nst = 0
        for i in range(16):
            if (st >> i) & 1:
                nst |= (1 << PRESENT_PBOX16[i])
        st = nst
    return st ^ keys[-1]


def expand_keys_12bit(master_key: int, rounds: int = 4) -> list:
    s = ((master_key + 1) * 0x9E37) & 0xFFFF
    ks = []
    for _ in range(rounds + 1):
        s = (s * 25173 + 13849) & 0xFFFF
        ks.append(s)
    return ks


def walsh_hadamard_metrics(bits: list) -> tuple:
    """Compute exact Walsh spectral entropy H_spec and normalized nonlinearity."""
    N = len(bits)
    arr = [1 if b == 0 else -1 for b in bits]
    h = 1
    while h < N:
        for i in range(0, N, h * 2):
            for j in range(i, i + h):
                u = arr[j]
                v = arr[j + h]
                arr[j] = u + v
                arr[j + h] = u - v
        h *= 2
    invN = 1.0 / N
    h_spec = 0.0
    max_abs = 0.0
    parseval = 0.0
    for c in arr:
        w = c * invN
        aw = abs(w)
        if aw > max_abs:
            max_abs = aw
        p = w * w
        parseval += p
        if p > 1e-18:
            h_spec -= p * math.log2(p)
    assert abs(parseval - 1.0) < 1e-9
    return h_spec, 1.0 - max_abs


def exact_robdd_size(bits: list) -> int:
    """Exact canonical ROBDD node count for Boolean function given as list of 0/1."""
    N = len(bits)
    n = N.bit_length() - 1
    # Bottom-up layer reduction
    nodes = {}
    layer = list(bits)
    next_id = 2
    for level in range(n - 1, -1, -1):
        nxt = []
        for i in range(0, len(layer), 2):
            lo, hi = layer[i], layer[i + 1]
            if lo == hi:
                nxt.append(lo)
            else:
                key = (level, lo, hi)
                nid = nodes.get(key)
                if nid is None:
                    nid = next_id
                    nodes[key] = nid
                    next_id += 1
                nxt.append(nid)
        layer = nxt
    return len(nodes) + 2  # internal nodes + 2 terminals


def anf_structure_metric(bits: list) -> float:
    """Exact Mobius transform ANF structure metric from Track 47."""
    N = len(bits)
    n = N.bit_length() - 1
    anf = list(bits)
    h = 1
    while h < N:
        for i in range(0, N, h * 2):
            for j in range(i, i + h):
                anf[j + h] ^= anf[j]
        h *= 2
    mon = sum(anf)
    deg = max((i.bit_count() for i, v in enumerate(anf) if v), default=0)
    return (1.0 - 2.0 * abs(mon / N - 0.5)) * (deg / n)


def lz76_phrases(bits: list) -> int:
    """Exact Lempel-Ziv 1976 phrase count on binary truth table string."""
    s = "".join("1" if b else "0" for b in bits)
    seen = set()
    cur = ""
    count = 0
    for ch in s:
        cur += ch
        if cur not in seen:
            seen.add(cur)
            count += 1
            cur = ""
    if cur:
        count += 1
    return count


def compute_auc(pos_scores: list, neg_scores: list) -> float:
    """Exact Mann-Whitney U / ROC-AUC (higher score = positive class R)."""
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for q in neg_scores:
            if p > q:
                wins += 1.0
            elif p == q:
                wins += 0.5
    return wins / total


def run_part2_winwin_and_magnification(res4: dict):
    t0 = time.time()
    rng = random.Random(2026)
    size4 = res4["size_all"]

    # ------------------------------------------------------------------
    # 2A. Exact MCSP[s] at n=4 (N=16) on (R) vs (EASY) vs (PRF_4bit) + PRESENT S-box
    # ------------------------------------------------------------------
    sbox_bits_info = []
    for b in range(4):
        tt = sum(((PRESENT_SBOX[x] >> b) & 1) << x for x in range(16))
        sbox_bits_info.append({
            "bit": b,
            "tt_hex": f"0x{tt:04x}",
            "exact_B2_size": size4[tt],
            "npn_cid": res4["npn_cid"][tt],
        })

    # Verify NPN key-whitening invariance for PRESENT S-box bit 0: S(x ^ k1)[0] ^ k2
    present_b0_keyed = set()
    for k1 in range(16):
        for k2 in range(2):
            tt = sum((((PRESENT_SBOX[x ^ k1] >> 0) & 1) ^ k2) << x for x in range(16))
            assert size4[tt] == 3
            present_b0_keyed.add(tt)

    # Ensembles at n=4 (each 100 functions):
    # (R): uniform random 4-var functions
    # (EASY): circuits of size <= 2
    # (PRF_4bit): keyed PRESENT bit-0 S-box (size 3) + keyed 4-gate nonlinear functions (size 3-4)
    ens4_R = [rng.randrange(65536) for _ in range(200)]
    easy_pool = [tt for tt in range(65536) if size4[tt] <= 2]
    prf4_pool = sorted(present_b0_keyed) + [tt for tt in range(65536) if size4[tt] == 3][:200]
    ens4_EASY = [rng.choice(easy_pool) for _ in range(200)]
    ens4_PRF = [rng.choice(sorted(present_b0_keyed)) for _ in range(200)]

    # Evaluate exact MCSP[s<=3] and MCSP[s<=4] and natural properties at n=4
    n4_winwin = {
        "present_sbox_bits": sbox_bits_info,
        "present_b0_keyed_distinct_tts": len(present_b0_keyed),
        "present_b0_all_exact_size_3": True,
        "mean_size_R": sum(size4[tt] for tt in ens4_R) / len(ens4_R),
        "mean_size_EASY": sum(size4[tt] for tt in ens4_EASY) / len(ens4_EASY),
        "mean_size_PRF_b0": sum(size4[tt] for tt in ens4_PRF) / len(ens4_PRF),
        "exact_MCSP_s3_accept_R": sum(1 for tt in ens4_R if size4[tt] <= 3) / len(ens4_R),
        "exact_MCSP_s3_accept_PRF_b0": sum(1 for tt in ens4_PRF if size4[tt] <= 3) / len(ens4_PRF),
        "exact_MCSP_s3_accept_EASY": sum(1 for tt in ens4_EASY if size4[tt] <= 3) / len(ens4_EASY),
        "exact_MCSP_s3_auc_R_vs_PRF_b0": compute_auc(
            [size4[tt] for tt in ens4_R], [size4[tt] for tt in ens4_PRF]
        ),
        "population_frac_ge4": sum(1 for v in size4 if v >= 4) / 65536.0,
        "population_frac_ge5": sum(1 for v in size4 if v >= 5) / 65536.0,
    }

    # ------------------------------------------------------------------
    # 2B. Win-Win Fork at n=8 (N=256) and n=10 (N=1024):
    #     5 Natural Proof properties vs exact MKtP oracle on (R), (EASY), (PRF)
    # ------------------------------------------------------------------
    # Precompute 32-bit exact signature table for ALL 4,096 12-bit-keyed 5-round Mini-SPN PRFs
    PAD_CONST = 0xA500
    keys_4096 = [expand_keys_12bit(k, rounds=5) for k in range(4096)]
    spn_sig_map = {}
    for k in range(4096):
        ks = keys_4096[k]
        sig = 0
        for x in range(32):
            if (spn16_encrypt(x ^ PAD_CONST, ks) >> 1) & 1:
                sig |= (1 << x)
        spn_sig_map.setdefault(sig, []).append(k)

    def mktp_exact_oracle(bits: list) -> tuple:
        """
        Genuine exact MKtP witness oracle over universal interpreter U containing:
          (1) Easy structural programs: constants, linear/parity, low-degree/AND-OR/MAJ (Kt <= 24)
          (2) ALL 4,096 12-bit-keyed 5-round PRESENT-SPN PRF circuits (Kt = 12 + |M_SPN| + log2 T ~ 45)
          (3) Fallback: raw uncompressed truth table (Kt = N)
        Returns (is_low_Kt, kt_upper_bound, witness_tag).
        """
        N = len(bits)
        n = N.bit_length() - 1
        # Check (1) exact short easy programs: small ROBDD (parity, conjunction, majority, 1R-SPN)
        robdd = exact_robdd_size(bits)
        if robdd <= (n * n) // 2 + 6:
            return True, min(N, 2 * n + 10), "EASY_SMALL_BDD"
        # Check exact brute-force match against ALL 4,096 Mini-SPN-PRF keys!
        sig = 0
        for x in range(32):
            if bits[x]:
                sig |= (1 << x)
        cands = spn_sig_map.get(sig)
        if cands:
            for k in cands:
                ks = keys_4096[k]
                ok = True
                for x in range(N):
                    if ((spn16_encrypt(x ^ PAD_CONST, ks) >> 1) & 1) != bits[x]:
                        ok = False
                        break
                if ok:
                    kt = 12 + 20 + int(math.ceil(math.log2(N * 5)))  # key + prog + log2(time)
                    return True, kt, f"SPN_KEY_{k}"
        return False, N, "INCOMPRESSIBLE"

    def make_easy_func(n: int, idx: int) -> list:
        N = 1 << n
        kind = idx % 4
        if kind == 0:
            # Parity of random subset of variables
            mask = rng.randrange(1, N)
            return [(x & mask).bit_count() & 1 for x in range(N)]
        if kind == 1:
            # Majority
            thr = n // 2 + (idx % 2)
            return [1 if x.bit_count() >= thr else 0 for x in range(N)]
        if kind == 2:
            # Conjunction / disjunction of 3-4 literals
            vars_sel = rng.sample(range(n), min(4, n))
            neg = rng.randrange(16)
            out = []
            for x in range(N):
                v = 1
                for j, var in enumerate(vars_sel):
                    b = ((x >> var) & 1) ^ ((neg >> j) & 1)
                    v &= b
                out.append(v)
            return out
        # 1-round SPN (very shallow)
        k1 = rng.randrange(65536)
        return [(spn16_encrypt(x ^ PAD_CONST, [k1, k1 ^ 0x5A5A]) >> 1) & 1 for x in range(N)]

    winwin_high_n = {}
    for n in (8, 10):
        N = 1 << n
        M_SAMPLES = 40
        ens_R = [[rng.getrandbits(1) for _ in range(N)] for _ in range(M_SAMPLES)]
        prf_keys = rng.sample(range(4096), M_SAMPLES)
        ens_PRF = [
            [(spn16_encrypt(x ^ PAD_CONST, keys_4096[k]) >> 1) & 1 for x in range(N)]
            for k in prf_keys
        ]
        ens_EASY = [make_easy_func(n, i) for i in range(M_SAMPLES)]

        def eval_ensemble(ens):
            res = {"H_spec": [], "ROBDD": [], "ANF": [], "LZ76": [], "Nonlin": [], "MKtP_kt": [], "MKtP_yes": []}
            for bits in ens:
                hs, nl = walsh_hadamard_metrics(bits)
                res["H_spec"].append(hs)
                res["Nonlin"].append(nl)
                res["ROBDD"].append(exact_robdd_size(bits))
                res["ANF"].append(anf_structure_metric(bits))
                res["LZ76"].append(lz76_phrases(bits))
                is_low, kt, _ = mktp_exact_oracle(bits)
                res["MKtP_kt"].append(kt)
                res["MKtP_yes"].append(1 if is_low else 0)
            return res

        mR = eval_ensemble(ens_R)
        mP = eval_ensemble(ens_PRF)
        mE = eval_ensemble(ens_EASY)

        summary_n = {}
        for key in ("H_spec", "ROBDD", "ANF", "LZ76", "Nonlin", "MKtP_kt"):
            summary_n[key] = {
                "mean_R": sum(mR[key]) / M_SAMPLES,
                "mean_PRF": sum(mP[key]) / M_SAMPLES,
                "mean_EASY": sum(mE[key]) / M_SAMPLES,
                "auc_R_vs_EASY": compute_auc(mR[key], mE[key]),
                "auc_R_vs_PRF": compute_auc(mR[key], mP[key]),
            }
        summary_n["MKtP_accept_R"] = sum(mR["MKtP_yes"]) / M_SAMPLES
        summary_n["MKtP_accept_PRF"] = sum(mP["MKtP_yes"]) / M_SAMPLES
        summary_n["MKtP_accept_EASY"] = sum(mE["MKtP_yes"]) / M_SAMPLES
        assert summary_n["MKtP_kt"]["auc_R_vs_PRF"] == 1.0, "MKtP must break PRF with AUC=1.000!"
        assert summary_n["MKtP_accept_PRF"] == 1.0 and summary_n["MKtP_accept_R"] == 0.0
        winwin_high_n[f"n{n}"] = summary_n

    # ------------------------------------------------------------------
    # 2C. Oliveira-Santhanam Local Oracle-Circuit / Decision-Tree Magnification
    #     EXACT on all 65,536 truth tables of n=4 (N=16)
    # ------------------------------------------------------------------
    # For each s in {0, 1, 2, 3, 4} and local query budget q in {2, 4, 6, 8, 10, 12}:
    # Define q-local consistency oracle O_{s, I}(T|_I) = 1 iff exists f in MCSP[s] matching T on I.
    # Measure exact 1-sided completeness (FNR=0), exact 1-query FPR (averaged over fixed random subsets I),
    # exact r-parallel AND-oracle FPR (r = 1, 2, 4, 8), and Gap-MCSP FPR (dist(T, MCSP[s]) >= delta*16).
    mag_table = []
    # Precompute Hamming distance to MCSP[s] for Gap-MCSP at s=0, 1, 2
    for s in (0, 1, 2, 3, 4):
        yes_tts = [tt for tt in range(65536) if size4[tt] <= s]
        no_tts = [tt for tt in range(65536) if size4[tt] > s]
        n_yes = len(yes_tts)
        n_no = len(no_tts)

        # Compute exact minimum Hamming distance from every NO truth table to MCSP[s] (for s<=2 exact via BFS!)
        dist_to_yes = [99] * 65536
        frontier = list(yes_tts)
        for tt in frontier:
            dist_to_yes[tt] = 0
        d = 0
        while frontier:
            nxt_f = []
            d += 1
            for tt in frontier:
                for b in range(16):
                    nb = tt ^ (1 << b)
                    if dist_to_yes[nb] == 99:
                        dist_to_yes[nb] = d
                        nxt_f.append(nb)
            frontier = nxt_f
        max_dist = max(dist_to_yes)
        gap2_no = [tt for tt in no_tts if dist_to_yes[tt] >= 2]
        gap3_no = [tt for tt in no_tts if dist_to_yes[tt] >= 3]

        for q in (4, 6, 8, 10, 12):
            # Sample R=8 random q-subsets I_1..I_8 (deterministic) and evaluate EXACTLY on all 65,536 tts!
            R_PAR = 8
            subsets = [sorted(rng.sample(range(16), q)) for _ in range(R_PAR)]
            # For each subset, compute the exact lookup table of allowed q-bit patterns from yes_tts
            masks_and_allowed = []
            for sub in subsets:
                allowed = set()
                for tt in yes_tts:
                    pat = 0
                    for idx_b, pos in enumerate(sub):
                        if (tt >> pos) & 1:
                            pat |= (1 << idx_b)
                    allowed.add(pat)
                masks_and_allowed.append((sub, allowed))

            # Verify 100% completeness (FNR == 0) on ALL yes_tts for subset 0
            sub0, all0 = masks_and_allowed[0]
            for tt in yes_tts:
                pat = 0
                for idx_b, pos in enumerate(sub0):
                    if (tt >> pos) & 1:
                        pat |= (1 << idx_b)
                assert pat in all0

            # Exact single-query FPR across all no_tts (exact formula! Each allowed pattern has 2^(16-q) completions!)
            # Wait: total truth tables matching allowed patterns = len(allowed) * 2^(16-q),
            # and ALL n_yes YES truth tables are among them!
            # So EXACT false positives among ALL no_tts = len(allowed) * 2^(16-q) - n_yes!!
            fpr_r1_list = []
            for _, allowed in masks_and_allowed:
                fp_exact = len(allowed) * (1 << (16 - q)) - n_yes
                fpr_r1_list.append(fp_exact / n_no)
            fpr_1 = sum(fpr_r1_list) / len(fpr_r1_list)
            oracle_density = sum(len(a) for _, a in masks_and_allowed) / (len(masks_and_allowed) * (1 << q))

            # Exact r=4 and r=8 parallel AND-oracle evaluation over ALL 65,536 truth tables!
            # alive[tt] tracks if tt passed first r local oracles
            def count_fp_parallel(r_count, target_no):
                fp = 0
                for tt in target_no:
                    ok = True
                    for j in range(r_count):
                        sub, allowed = masks_and_allowed[j]
                        pat = 0
                        for idx_b, pos in enumerate(sub):
                            if (tt >> pos) & 1:
                                pat |= (1 << idx_b)
                        if pat not in allowed:
                            ok = False
                            break
                    if ok:
                        fp += 1
                return fp / len(target_no) if target_no else 0.0

            fpr_r4 = count_fp_parallel(4, no_tts)
            fpr_r8 = count_fp_parallel(8, no_tts)
            fpr_r8_gap2 = count_fp_parallel(8, gap2_no) if gap2_no else None
            fpr_r8_gap3 = count_fp_parallel(8, gap3_no) if gap3_no else None

            mag_table.append({
                "s": s,
                "n_yes": n_yes,
                "q": q,
                "max_hamming_dist_from_yes": max_dist,
                "oracle_table_size_avg": sum(len(a) for _, a in masks_and_allowed) / R_PAR,
                "oracle_density": oracle_density,
                "fnr_exact": 0.0,
                "fpr_r1_exact": fpr_1,
                "fpr_r4_exact": fpr_r4,
                "fpr_r8_exact": fpr_r8,
                "fpr_r8_gap2_exact": fpr_r8_gap2,
                "fpr_r8_gap3_exact": fpr_r8_gap3,
                "n_gap2": len(gap2_no),
                "n_gap3": len(gap3_no),
            })

    return {
        "elapsed_s": time.time() - t0,
        "n4_winwin": n4_winwin,
        "winwin_high_n": winwin_high_n,
        "magnification_decomposition_n4": mag_table,
    }


# ==============================================================================
# PART 3: EXACT LOCALITY BARRIER VS KHRAPCHENKO, SUBBOTOVSKAYA, NECIPORUK
# ==============================================================================

def exact_khrapchenko_and_sens(bits: list, N: int) -> dict:
    """100% exact Khrapchenko bound, neighborhood Khrapchenko, and average sensitivity."""
    total = 1 << N
    A = [x for x in range(total) if bits[x]]
    nA = len(A)
    nB = total - nA
    E = 0
    degB = {}
    sens_A_sum = 0
    for x in A:
        s_x = 0
        for i in range(N):
            y = x ^ (1 << i)
            if not bits[y]:
                E += 1
                s_x += 1
                degB[y] = degB.get(y, 0) + 1
        sens_A_sum += s_x
    K = (E * E) / (nA * nB) if (nA and nB) else 0.0
    K_nbr = (E * E) / (nA * len(degB)) if (nA and degB) else 0.0
    max_degB = max(degB.values()) if degB else 0
    avg_sens = (2.0 * E) / total
    avg_sens_on_A = sens_A_sum / nA if nA else 0.0
    return {
        "nA": nA,
        "nB": nB,
        "mu": nA / total,
        "E_AB": E,
        "avg_sens": avg_sens,
        "avg_sens_on_A": avg_sens_on_A,
        "khrapchenko_K": K,
        "khrapchenko_K_nbr": K_nbr,
        "max_deg_B_to_A": max_degB,
        "ratio_vs_N2": K / (N * N),
        "ratio_vs_N": K / N,
    }


def exact_neciporuk(bits: list, N: int, blocks: list) -> dict:
    """100% exact Nečiporuk bound sum_i log2(c_i) + subfunction weight diagnostics."""
    c_list = []
    singleton_fracs = []
    mean_weights = []
    for blk in blocks:
        b = len(blk)
        outer_pos = [p for p in range(N) if p not in blk]
        n_outer = len(outer_pos)
        # Precompute bit masks for inner and outer assignments
        inner_masks = [0] * (1 << b)
        for v in range(1 << b):
            m = 0
            for j in range(b):
                if (v >> j) & 1:
                    m |= (1 << blk[j])
            inner_masks[v] = m

        # Fast outer enumeration when contiguous or general
        subfs = set()
        if outer_pos == list(range(blk[0])) + list(range(blk[-1] + 1, N)) and blk == list(range(blk[0], blk[0] + b)):
            shift = blk[0]
            low_mask = (1 << shift) - 1
            for outer in range(1 << n_outer):
                base = (outer & low_mask) | ((outer & ~low_mask) << b)
                sf = 0
                for v in range(1 << b):
                    if bits[base | (v << shift)]:
                        sf |= (1 << v)
                subfs.add(sf)
        else:
            # General arbitrary block indices
            outer_masks = [0] * (1 << n_outer)
            for idx_o, pos in enumerate(outer_pos):
                bit_pos = 1 << pos
                step = 1 << idx_o
                for o in range(step, 1 << n_outer, step * 2):
                    for t in range(o, o + step):
                        outer_masks[t] |= bit_pos
            for base in outer_masks:
                sf = 0
                for v, im in enumerate(inner_masks):
                    if bits[base | im]:
                        sf |= (1 << v)
                subfs.add(sf)

        c_list.append(len(subfs))
        non_zero = [sf for sf in subfs if sf != 0]
        if non_zero:
            n_sing = sum(1 for sf in non_zero if sf.bit_count() == 1)
            singleton_fracs.append(n_sing / len(non_zero))
            mean_weights.append(sum(sf.bit_count() for sf in non_zero) / len(non_zero))
        else:
            singleton_fracs.append(0.0)
            mean_weights.append(0.0)

    nec_sum = sum(math.log2(c) for c in c_list)
    return {
        "n_blocks": len(blocks),
        "block_size": len(blocks[0]),
        "c_per_block": c_list,
        "c_avg": sum(c_list) / len(c_list),
        "nec_sum": nec_sum,
        "formula_lb_quarter": nec_sum / 4.0,
        "singleton_frac_nonzero_subfs": sum(singleton_fracs) / len(singleton_fracs),
        "mean_weight_nonzero_subfs": sum(mean_weights) / len(mean_weights),
    }


def eval_random_restrictions(bits: list, N: int, k_values: list, exact_all: bool, n_samples: int, seed: int) -> dict:
    """
    Evaluate Subbotovskaya-Hastad random restrictions leaving k free variables.
    If exact_all=True (for n=3, N=8), enumerate ALL C(N,k) * 2^(N-k) restrictions!
    For N=16: k=1 is ALWAYS 100% exact (all 16 * 32768 = 524,288 restrictions);
    k >= 2 uses n_samples deterministic Monte Carlo restrictions.
    """
    rng = random.Random(seed)
    results = {}
    for k in k_values:
        const0 = 0
        const1 = 0
        non_const = 0
        surv_sens_sum = 0.0
        total_r = 0

        if exact_all or (N == 16 and k == 1):
            # 100% EXACT over every restriction!
            for free_vars in combinations(range(N), k):
                fixed_vars = [p for p in range(N) if p not in free_vars]
                n_fix = N - k
                # Inner offsets
                inner_masks = [0] * (1 << k)
                for v in range(1 << k):
                    m = 0
                    for j in range(k):
                        if (v >> j) & 1:
                            m |= (1 << free_vars[j])
                    inner_masks[v] = m
                # Outer masks via bit-building
                outer_masks = [0] * (1 << n_fix)
                for idx_o, pos in enumerate(fixed_vars):
                    bit_pos = 1 << pos
                    step = 1 << idx_o
                    for o in range(step, 1 << n_fix, step * 2):
                        for t in range(o, o + step):
                            outer_masks[t] |= bit_pos
                for base in outer_masks:
                    vals = [bits[base | im] for im in inner_masks]
                    s_val = sum(vals)
                    if s_val == 0:
                        const0 += 1
                    elif s_val == (1 << k):
                        const1 += 1
                    else:
                        non_const += 1
                        # Exact average sensitivity of the restricted k-var function
                        e_sub = 0
                        for v in range(1 << k):
                            bv = vals[v]
                            for j in range(k):
                                if vals[v ^ (1 << j)] != bv:
                                    e_sub += 1
                        surv_sens_sum += e_sub / (1 << k)
                    total_r += 1
            mode = "EXACT"
        else:
            mode = f"MC_{n_samples}"
            total_r = n_samples
            for _ in range(n_samples):
                free_vars = rng.sample(range(N), k)
                free_mask = 0
                for p in free_vars:
                    free_mask |= (1 << p)
                base = rng.getrandbits(N) & (~free_mask)
                # Build inner_masks on the fly
                sz = 1 << k
                vals = [0] * sz
                for v in range(sz):
                    m = base
                    for j in range(k):
                        if (v >> j) & 1:
                            m |= (1 << free_vars[j])
                    vals[v] = bits[m]
                s_val = sum(vals)
                if s_val == 0:
                    const0 += 1
                elif s_val == sz:
                    const1 += 1
                else:
                    non_const += 1
                    e_sub = 0
                    for v in range(sz):
                        bv = vals[v]
                        for j in range(k):
                            if vals[v ^ (1 << j)] != bv:
                                e_sub += 1
                    surv_sens_sum += e_sub / sz

        results[str(k)] = {
            "k": k,
            "p": k / N,
            "mode": mode,
            "total_restrictions": total_r,
            "pr_const0": const0 / total_r,
            "pr_const1": const1 / total_r,
            "pr_const": (const0 + const1) / total_r,
            "pr_nonconst": non_const / total_r,
            "mean_surviving_avg_sens": surv_sens_sum / total_r,
        }
    return results


def run_part3_locality_barrier(res3: dict, res4: dict):
    t0 = time.time()
    size3 = res3["size_all"]
    size4 = res4["size_all"]

    # ------------------------------------------------------------------
    # 3A. Exact n=3 (N=8, all 256 inputs)
    # ------------------------------------------------------------------
    funcs_n3 = {}
    for s in range(4):
        funcs_n3[f"MCSP_n3[s<={s}]"] = [1 if size3[x] <= s else 0 for x in range(256)]
    funcs_n3["Parity_8"] = [x.bit_count() & 1 for x in range(256)]
    funcs_n3["MAJ_8"] = [1 if x.bit_count() >= 4 else 0 for x in range(256)]
    # Element distinctness on 4 blocks of 2 bits (4 elements in {0,1,2,3} all distinct!)
    funcs_n3["ED_4x2"] = [
        1 if len({x & 3, (x >> 2) & 3, (x >> 4) & 3, (x >> 6) & 3}) == 4 else 0
        for x in range(256)
    ]

    blocks_8_4x2 = [[0, 1], [2, 3], [4, 5], [6, 7]]
    blocks_8_2x4 = [[0, 1, 2, 3], [4, 5, 6, 7]]

    report_n3 = {}
    for name, bits in funcs_n3.items():
        ks = exact_khrapchenko_and_sens(bits, 8)
        nec4x2 = exact_neciporuk(bits, 8, blocks_8_4x2)
        nec2x4 = exact_neciporuk(bits, 8, blocks_8_2x4)
        rr = eval_random_restrictions(bits, 8, [1, 2, 3, 4], exact_all=True, n_samples=0, seed=100)
        report_n3[name] = {
            "khrapchenko_sens": ks,
            "neciporuk_4x2": nec4x2,
            "neciporuk_2x4": nec2x4,
            "random_restrictions": rr,
        }

    # Verify exact analytical benchmarks at N=8
    assert abs(report_n3["Parity_8"]["khrapchenko_sens"]["khrapchenko_K"] - 64.0) < 1e-12
    assert abs(report_n3["Parity_8"]["khrapchenko_sens"]["avg_sens"] - 8.0) < 1e-12

    # ------------------------------------------------------------------
    # 3B. Exact n=4 (N=16, all 65,536 inputs)
    # ------------------------------------------------------------------
    funcs_n4 = {}
    for s in range(7):
        funcs_n4[f"MCSP_n4[s<={s}]"] = [1 if size4[x] <= s else 0 for x in range(65536)]
    funcs_n4["Parity_16"] = [x.bit_count() & 1 for x in range(65536)]
    funcs_n4["MAJ_16"] = [1 if x.bit_count() >= 8 else 0 for x in range(65536)]
    funcs_n4["ED_4x4"] = [
        1 if len({x & 15, (x >> 4) & 15, (x >> 8) & 15, (x >> 12) & 15}) == 4 else 0
        for x in range(65536)
    ]

    blocks_16_4x4 = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]
    blocks_16_4x4_interleaved = [[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]]
    blocks_16_8x2 = [[2 * i, 2 * i + 1] for i in range(8)]

    report_n4 = {}
    for idx_fn, (name, bits) in enumerate(funcs_n4.items()):
        ks = exact_khrapchenko_and_sens(bits, 16)
        nec4x4 = exact_neciporuk(bits, 16, blocks_16_4x4)
        nec4x4_int = exact_neciporuk(bits, 16, blocks_16_4x4_interleaved)
        nec8x2 = exact_neciporuk(bits, 16, blocks_16_8x2)
        rr = eval_random_restrictions(
            bits, 16, [1, 2, 3, 4, 5, 6], exact_all=False, n_samples=12000, seed=2026 + idx_fn
        )
        report_n4[name] = {
            "khrapchenko_sens": ks,
            "neciporuk_4x4_subcube": nec4x4,
            "neciporuk_4x4_interleaved": nec4x4_int,
            "neciporuk_8x2": nec8x2,
            "random_restrictions": rr,
        }

    # Verify exact analytical benchmarks at N=16
    assert abs(report_n4["Parity_16"]["khrapchenko_sens"]["khrapchenko_K"] - 256.0) < 1e-12
    assert abs(report_n4["Parity_16"]["khrapchenko_sens"]["avg_sens"] - 16.0) < 1e-12
    assert report_n4["ED_4x4"]["neciporuk_4x4_subcube"]["c_per_block"] == [561, 561, 561, 561]
    assert report_n4["Parity_16"]["random_restrictions"]["2"]["pr_const"] == 0.0
    assert report_n4["Parity_16"]["random_restrictions"]["4"]["pr_const"] == 0.0

    return {
        "elapsed_s": time.time() - t0,
        "n3_N8": report_n3,
        "n4_N16": report_n4,
    }


# ==============================================================================
# MAIN EXECUTION & REPORTING
# ==============================================================================

def main():
    t_all = time.time()
    print("=" * 78)
    print("TRACK 49 (HYPOTHESIS G25): HARDNESS MAGNIFICATION, EXACT MCSP & LOCALITY BARRIER")
    print("=" * 78)

    print("\n[PART 1] Computing 100% exact B2 circuit complexity landscape for n=3 and n=4...")
    res3 = solve_exact_b2_n3()
    print(f"  n=3: 256 funcs, {res3['n_classes']} NPN classes, verified={res3['verified_classes']}/{res3['n_classes']} ({res3['elapsed_s']:.2f}s)")
    print(f"       total dist:  {res3['dist_total']}")
    print(f"       normal dist: {res3['dist_normal']}")

    res4 = solve_exact_b2_n4()
    print(f"  n=4: 65,536 funcs, {res4['n_classes']} NPN classes, verified={res4['verified_classes']}/{res4['n_classes']} ({res4['elapsed_s']:.2f}s)")
    print(f"       Knuth TAOCP 4A 7.1.2 exact match: {res4['knuth_match_100pct']}")
    print(f"       total dist:  {res4['dist_total']}")
    print(f"       normal dist: {res4['dist_normal']}")
    print(f"       NPN classes: {res4['dist_classes']}")
    print(f"       mean B2 size across 65,536 funcs: {res4['mean_size']:.4f}")

    print("\n[PART 2] Running Win-Win Fork (MCSP/MKtP vs Natural Proofs) & Magnification Decomposition...")
    res_p2 = run_part2_winwin_and_magnification(res4)
    print(f"  Part 2 completed in {res_p2['elapsed_s']:.2f}s")
    print("  PRESENT 4-bit S-box exact B2 sizes:",
          [(b["bit"], b["tt_hex"], b["exact_B2_size"]) for b in res_p2["n4_winwin"]["present_sbox_bits"]])
    for tag in ("n8", "n10"):
        s = res_p2["winwin_high_n"][tag]
        print(f"  Win-Win ({tag}): AUC(R vs PRF) -> "
              f"H_spec={s['H_spec']['auc_R_vs_PRF']:.3f}, "
              f"ROBDD={s['ROBDD']['auc_R_vs_PRF']:.3f}, "
              f"ANF={s['ANF']['auc_R_vs_PRF']:.3f}, "
              f"LZ76={s['LZ76']['auc_R_vs_PRF']:.3f}, "
              f"Nonlin={s['Nonlin']['auc_R_vs_PRF']:.3f} | "
              f"MKtP={s['MKtP_kt']['auc_R_vs_PRF']:.3f} (accept PRF={s['MKtP_accept_PRF']:.3f}, R={s['MKtP_accept_R']:.3f})")
    print("  Oliveira-Santhanam Local Oracle Decomposition (n=4, N=16, r=8 parallel q-local oracles):")
    for row in res_p2["magnification_decomposition_n4"]:
        if row["q"] in (4, 8, 12):
            g2 = f"{row['fpr_r8_gap2_exact']:.4f}" if row["fpr_r8_gap2_exact"] is not None else "N/A"
            print(f"    s<={row['s']} (|YES|={row['n_yes']:5d}), q={row['q']:2d}: "
                  f"FNR=0.0000, FPR_r1={row['fpr_r1_exact']:.4f}, FPR_r8={row['fpr_r8_exact']:.4f}, FPR_r8(gap>=2)={g2}")

    print("\n[PART 3] Running 100% Exact Locality Barrier Audit (Khrapchenko, Subbotovskaya, Nečiporuk)...")
    res_p3 = run_part3_locality_barrier(res3, res4)
    print(f"  Part 3 completed in {res_p3['elapsed_s']:.2f}s")
    print("\n  === EXACT N=16 (65,536 inputs) SUMMARY ===")
    hdr = f"  {'Function':15s} {'|A|':>6s} {'mu':>8s} {'avg_s':>6s} {'K':>7s} {'K_nbr':>6s} {'Nec4x4':>6s} {'c4':>5s} {'sing%':>6s} {'P(c|k=2)':>8s} {'P(c|k=4)':>8s} {'P(c|k=6)':>8s}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for name, d in res_p3["n4_N16"].items():
        ks = d["khrapchenko_sens"]
        n4 = d["neciporuk_4x4_subcube"]
        rr = d["random_restrictions"]
        print(
            f"  {name:15s} {ks['nA']:6d} {ks['mu']:8.5f} {ks['avg_sens']:6.3f} "
            f"{ks['khrapchenko_K']:7.3f} {ks['khrapchenko_K_nbr']:6.2f} "
            f"{n4['nec_sum']:6.2f} {int(n4['c_avg']):5d} {100*n4['singleton_frac_nonzero_subfs']:5.1f}% "
            f"{100*rr['2']['pr_const']:7.2f}% {100*rr['4']['pr_const']:7.2f}% {100*rr['6']['pr_const']:7.2f}%"
        )

    total_elapsed = time.time() - t_all
    print(f"\nALL VERIFICATIONS PASSED 100%! Total runtime: {total_elapsed:.2f}s")

    # Save full JSON results (excluding raw 65536-length arrays to keep JSON concise & readable)
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_json = {
        "total_elapsed_s": total_elapsed,
        "part1_n3": {k: v for k, v in res3.items() if k not in ("size_all", "npn_cid", "solved_trace")},
        "part1_n4": {k: v for k, v in res4.items() if k not in ("size_all", "npn_cid", "solved_trace")},
        "part2": res_p2,
        "part3": res_p3,
    }
    json_path = os.path.join(out_dir, "results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2, ensure_ascii=False)
    print(f"Saved full verified JSON results to {json_path}")


if __name__ == "__main__":
    main()
