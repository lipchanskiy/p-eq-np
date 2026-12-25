#!/usr/bin/env python3
"""
Track 17: Evolutionary / Genetic Discovery of Simple Hybrid Rules & Invariants
===============================================================================
(FunSearch / AlphaTensor style symbolic + algorithmic evolution in pure Python 3 stdlib)

Targets the primary barrier of Tracks 1-14:
  - Random 3-SAT UNSAT at phase transition (alpha = 4.267)
  - Structured UNSAT benchmarks (PHP, Grotzsch M4, Mycielski M5, Tseitin)
  - Unsolved SAT vs UNSAT separation ("pre-collapse mirage" of Track 12)

Strict Anti-Cheating Guarantees:
  1. 100% Soundness: Every evolved rule in Evolution A uses only mathematically
     sound inference steps (UP, 1-UIP, level-0 FL1/FL2/Stalmarck intersection,
     hyper-binary resolution, conservative ER/BVA definitions at level 0, read-only
     lookahead / conflict-forcing) AND is verified on disjoint SAT suites (0 false UNSAT,
     100% verified SAT models).
  2. Strict Train / Held-out Test Separation + Out-of-Distribution Scaling:
     - Evolution A trains ONLY on small n (Rand n=25,35,45, PHP_5, Grotzsch M4, Tseitin(14))
       with seeds in [1000..4999], plus parsimony penalty on AST size.
     - Held-out Test A runs ONLY on unseen seeds [50000..69999] and larger sizes:
       Rand 3-SAT UNSAT n=30,45,60,75,90 (measuring exact scaling exponent beta_evo vs beta_CDCL),
       PHP_6, Mycielski M5 (3-COL & 4-COL), Tseitin(18), + 15 unseen SAT soundness controls.
     - Evolution B trains ONLY on n=25,30,35 (seeds [2000..4999]) and tests ONLY on
       unseen n=30,40,50(,60) (seeds [60000..69999]) with exact permutation p-values.

Outputs:
  - JSON results saved to evo_rule_discovery/results.json
  - Detailed console transcript of evolution, formulas, and held-out validation.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import multiprocessing as mp
import os
import random
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

Clause = Tuple[int, ...]
OUT_DIR = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "02_logic_and_synthesis", "evo_rule_discovery")


# ============================================================================
# 0. CANONICAL BENCHMARK GENERATORS & MODEL VERIFIER (SELF-CONTAINED)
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


def verify_model(clauses: Sequence[Clause], model: Sequence[int]) -> bool:
    """Verify 1-indexed model (model[v] in {0, 1} for v=1..n)."""
    for cl in clauses:
        ok = False
        for lit in cl:
            v = abs(lit)
            val = model[v] if v < len(model) else 0
            if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                ok = True
                break
        if not ok:
            return False
    return True


def generate_random_3sat(n_vars: int, ratio: float = 4.267, seed: int = 100) -> Tuple[int, List[Clause]]:
    rng = random.Random(seed)
    m = int(round(n_vars * ratio))
    clauses: List[Clause] = []
    seen: Set[Clause] = set()
    while len(clauses) < m:
        vs = sorted(rng.sample(range(1, n_vars + 1), 3))
        cl = tuple(v if rng.random() < 0.5 else -v for v in vs)
        if cl in seen:
            continue
        seen.add(cl)
        clauses.append(cl)
    return n_vars, clauses


def generate_php(n_holes: int, n_pigeons: Optional[int] = None) -> Tuple[int, List[Clause]]:
    if n_pigeons is None:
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
    return n_pigeons * n_holes, canonicalize_clauses(clauses)


def mycielski_step(n_verts: int, edges: Sequence[Tuple[int, int]]) -> Tuple[int, List[Tuple[int, int]]]:
    new_edges: Set[Tuple[int, int]] = set()
    for u, v in edges:
        a, b = (u, v) if u < v else (v, u)
        new_edges.add((a, b))
        new_edges.add((min(u, n_verts + v), max(u, n_verts + v)))
        new_edges.add((min(v, n_verts + u), max(v, n_verts + u)))
    apex = 2 * n_verts
    for i in range(n_verts):
        new_edges.add((n_verts + i, apex))
    return 2 * n_verts + 1, sorted(new_edges)


def generate_mycielski(order: int) -> Tuple[int, List[Tuple[int, int]]]:
    n, edges = 2, [(0, 1)]
    for _ in range(order - 2):
        n, edges = mycielski_step(n, edges)
    return n, edges


def generate_graph_kcol_cnf(
    n_verts: int,
    edges: Sequence[Tuple[int, int]],
    k_colors: int,
    with_amo: bool = False,
    break_edge0_sym: bool = False,
) -> Tuple[int, List[Clause]]:
    def vid(v: int, c: int) -> int:
        return k_colors * v + c + 1

    clauses: List[Clause] = []
    for v in range(n_verts):
        clauses.append(tuple(vid(v, c) for c in range(k_colors)))
        if with_amo:
            for c1 in range(k_colors):
                for c2 in range(c1 + 1, k_colors):
                    clauses.append((-vid(v, c1), -vid(v, c2)))
    for u, v in edges:
        for c in range(k_colors):
            clauses.append((-vid(u, c), -vid(v, c)))
    if break_edge0_sym and edges:
        u0, v0 = edges[0]
        clauses.append((vid(u0, 0),))
        for c in range(1, k_colors):
            clauses.append((-vid(u0, c),))
        clauses.append((vid(v0, 1),))
        for c in range(k_colors):
            if c != 1:
                clauses.append((-vid(v0, c),))
    return k_colors * n_verts, canonicalize_clauses(clauses)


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
                clauses.append(tuple(-ev if b == 1 else ev for ev, b in zip(evars, bits)))
    return len(edges), canonicalize_clauses(clauses)


# ============================================================================
# 1. COMPACT SYMBOLIC AST ENGINE (GP / FunSearch-style)
# ============================================================================

def _sdiv(a: float, b: float) -> float:
    return a / (abs(b) + 0.25)


def _ssqrt(a: float) -> float:
    return math.sqrt(abs(a))


def _sq(a: float) -> float:
    if a > 1e4:
        return 1e8
    if a < -1e4:
        return 1e8
    return a * a


def _stanh(a: float) -> float:
    if a > 20.0:
        return 1.0
    if a < -20.0:
        return -1.0
    return math.tanh(a)


def _clamp(a: float, lo: float = -1e6, hi: float = 1e6) -> float:
    if math.isnan(a) or math.isinf(a):
        return 0.0
    return lo if a < lo else (hi if a > hi else a)


SAFE_ENV = {
    "_sdiv": _sdiv,
    "_ssqrt": _ssqrt,
    "_sq": _sq,
    "_stanh": _stanh,
    "abs": abs,
    "min": min,
    "max": max,
}

UNARY_OPS_ALL = ("sqrt", "sq", "tanh", "abs", "neg")
BINARY_OPS_ALL = ("+", "-", "*", "sdiv", "max", "min")


@dataclass(frozen=True)
class ASTNode:
    op: str  # "var", "const", unary op, or binary op
    val: Any = None  # var name or float const
    children: Tuple["ASTNode", ...] = ()


def ast_size(node: ASTNode) -> int:
    return 1 + sum(ast_size(c) for c in node.children)


def ast_depth(node: ASTNode) -> int:
    if not node.children:
        return 0
    return 1 + max(ast_depth(c) for c in node.children)


def ast_to_py(node: ASTNode) -> str:
    if node.op == "var":
        return str(node.val)
    if node.op == "const":
        return repr(float(node.val))
    if len(node.children) == 1:
        a = ast_to_py(node.children[0])
        if node.op == "sqrt":
            return f"_ssqrt({a})"
        if node.op == "sq":
            return f"_sq({a})"
        if node.op == "tanh":
            return f"_stanh({a})"
        if node.op == "abs":
            return f"abs({a})"
        if node.op == "neg":
            return f"(-({a}))"
    if len(node.children) == 2:
        a = ast_to_py(node.children[0])
        b = ast_to_py(node.children[1])
        if node.op in ("+", "-", "*"):
            return f"({a} {node.op} {b})"
        if node.op == "sdiv":
            return f"_sdiv({a}, {b})"
        if node.op in ("max", "min"):
            return f"{node.op}({a}, {b})"
    raise ValueError(f"Unknown AST op: {node.op}")


def ast_to_str(node: ASTNode) -> str:
    """Clean human-readable mathematical representation."""
    if node.op == "var":
        return str(node.val)
    if node.op == "const":
        v = float(node.val)
        return f"{v:g}"
    if len(node.children) == 1:
        a = ast_to_str(node.children[0])
        if node.op == "sqrt":
            return f"sqrt(|{a}|)"
        if node.op == "sq":
            return f"({a})^2"
        if node.op == "tanh":
            return f"tanh({a})"
        if node.op == "abs":
            return f"|{a}|"
        if node.op == "neg":
            return f"-({a})"
    if len(node.children) == 2:
        a = ast_to_str(node.children[0])
        b = ast_to_str(node.children[1])
        if node.op in ("+", "-", "*"):
            return f"({a} {node.op} {b})"
        if node.op == "sdiv":
            return f"({a} / (|{b}| + 0.25))"
        if node.op in ("max", "min"):
            return f"{node.op}({a}, {b})"
    return "?"


def simplify_ast(node: ASTNode) -> ASTNode:
    """Algebraic simplification for cleaner, shorter human-readable formulas."""
    if not node.children:
        return node
    ch = tuple(simplify_ast(c) for c in node.children)

    if len(ch) == 1:
        a = ch[0]
        if a.op == "const":
            x = float(a.val)
            if node.op == "sqrt":
                return ASTNode("const", round(_ssqrt(x), 4))
            if node.op == "sq":
                return ASTNode("const", round(_sq(x), 4))
            if node.op == "tanh":
                return ASTNode("const", round(_stanh(x), 4))
            if node.op == "abs":
                return ASTNode("const", round(abs(x), 4))
            if node.op == "neg":
                return ASTNode("const", round(-x, 4))
        if node.op == "abs" and a.op in ("abs", "sqrt", "sq"):
            return a
        if node.op == "neg" and a.op == "neg":
            return a.children[0]
        if node.op == "sq" and a.op in ("abs", "neg"):
            return ASTNode("sq", None, (a.children[0],))
        if node.op == "sqrt" and a.op in ("abs", "neg"):
            return ASTNode("sqrt", None, (a.children[0],))
        return ASTNode(node.op, None, ch)

    a, b = ch
    # Constant folding
    if a.op == "const" and b.op == "const":
        x, y = float(a.val), float(b.val)
        if node.op == "+":
            return ASTNode("const", round(x + y, 4))
        if node.op == "-":
            return ASTNode("const", round(x - y, 4))
        if node.op == "*":
            return ASTNode("const", round(x * y, 4))
        if node.op == "sdiv":
            return ASTNode("const", round(_sdiv(x, y), 4))
        if node.op == "max":
            return ASTNode("const", round(max(x, y), 4))
        if node.op == "min":
            return ASTNode("const", round(min(x, y), 4))

    # Identity rules
    if node.op == "+":
        if a.op == "const" and float(a.val) == 0.0:
            return b
        if b.op == "const" and float(b.val) == 0.0:
            return a
    elif node.op == "-":
        if b.op == "const" and float(b.val) == 0.0:
            return a
        if a == b:
            return ASTNode("const", 0.0)
    elif node.op == "*":
        if (a.op == "const" and float(a.val) == 0.0) or (b.op == "const" and float(b.val) == 0.0):
            return ASTNode("const", 0.0)
        if a.op == "const" and float(a.val) == 1.0:
            return b
        if b.op == "const" and float(b.val) == 1.0:
            return a
        if a == b:
            return ASTNode("sq", None, (a,))
    elif node.op == "sdiv":
        if a.op == "const" and float(a.val) == 0.0:
            return ASTNode("const", 0.0)
    elif node.op in ("max", "min"):
        if a == b:
            return a
    return ASTNode(node.op, None, (a, b))


def compile_ast(node: ASTNode, arg_names: Sequence[str]) -> Callable:
    expr = ast_to_py(node)
    src = f"lambda {', '.join(arg_names)}: {expr}"
    return eval(src, {"__builtins__": {}, **SAFE_ENV})


def random_ast(
    var_names: Sequence[str],
    consts: Sequence[float],
    unary_ops: Sequence[str],
    binary_ops: Sequence[str],
    max_depth: int,
    rng: random.Random,
    grow_prob: float = 0.65,
) -> ASTNode:
    if max_depth <= 0 or (rng.random() > grow_prob):
        if rng.random() < 0.78:
            return ASTNode("var", rng.choice(var_names))
        return ASTNode("const", rng.choice(consts))
    r = rng.random()
    if unary_ops and r < 0.25:
        op = rng.choice(unary_ops)
        c = random_ast(var_names, consts, unary_ops, binary_ops, max_depth - 1, rng, grow_prob)
        return simplify_ast(ASTNode(op, None, (c,)))
    op = rng.choice(binary_ops)
    c1 = random_ast(var_names, consts, unary_ops, binary_ops, max_depth - 1, rng, grow_prob)
    c2 = random_ast(var_names, consts, unary_ops, binary_ops, max_depth - 1, rng, grow_prob)
    return simplify_ast(ASTNode(op, None, (c1, c2)))


def _collect_paths(node: ASTNode, path: Tuple[int, ...] = ()) -> List[Tuple[Tuple[int, ...], ASTNode]]:
    out = [(path, node)]
    for i, c in enumerate(node.children):
        out.extend(_collect_paths(c, path + (i,)))
    return out


def _replace_at_path(node: ASTNode, path: Tuple[int, ...], repl: ASTNode) -> ASTNode:
    if not path:
        return repl
    idx = path[0]
    new_ch = list(node.children)
    new_ch[idx] = _replace_at_path(new_ch[idx], path[1:], repl)
    return ASTNode(node.op, node.val, tuple(new_ch))


def crossover_ast(
    a: ASTNode, b: ASTNode, max_depth: int, max_size: int, rng: random.Random
) -> ASTNode:
    pa = _collect_paths(a)
    pb = _collect_paths(b)
    for _ in range(8):
        path_a, _ = rng.choice(pa)
        _, sub_b = rng.choice(pb)
        cand = simplify_ast(_replace_at_path(a, path_a, sub_b))
        if ast_depth(cand) <= max_depth and ast_size(cand) <= max_size:
            return cand
    return a


def mutate_ast(
    node: ASTNode,
    var_names: Sequence[str],
    consts: Sequence[float],
    unary_ops: Sequence[str],
    binary_ops: Sequence[str],
    max_depth: int,
    max_size: int,
    rng: random.Random,
) -> ASTNode:
    paths = _collect_paths(node)
    path, target = rng.choice(paths)
    mode = rng.random()

    # Hoist/shrink mutation (promotes parsimony!)
    if mode < 0.22 and target.children:
        sub = rng.choice(target.children)
        return simplify_ast(_replace_at_path(node, path, sub))

    # Point mutation
    if mode < 0.58:
        if target.op == "var":
            repl = ASTNode("var", rng.choice(var_names))
        elif target.op == "const":
            repl = ASTNode("const", rng.choice(consts))
        elif len(target.children) == 1 and unary_ops:
            repl = ASTNode(rng.choice(unary_ops), None, target.children)
        elif len(target.children) == 2:
            repl = ASTNode(rng.choice(binary_ops), None, target.children)
        else:
            repl = target
        cand = simplify_ast(_replace_at_path(node, path, repl))
        if ast_depth(cand) <= max_depth and ast_size(cand) <= max_size:
            return cand

    # Subtree replacement
    rem_depth = max(0, max_depth - len(path))
    sub = random_ast(var_names, consts, unary_ops, binary_ops, min(2, rem_depth), rng)
    cand = simplify_ast(_replace_at_path(node, path, sub))
    if ast_depth(cand) <= max_depth and ast_size(cand) <= max_size:
        return cand
    return node


# ============================================================================
# 2. FAST PRE-PASS CTDS / MWU HEAT EXTRACTOR (FOR EVOLUTION A CROSS-DOMAIN FUSION)
# ============================================================================

def compute_ctds_var_heat(
    num_vars: int, clauses: Sequence[Clause], steps: int = 55, seed: int = 17
) -> Tuple[List[float], List[int]]:
    """
    Lightweight continuous CTDS/MWU pre-pass returning:
      - var_heat[1..n]: normalized variable heat from dynamical clause weights w_m
      - var_sign[1..n]: preferred spin sign (+1 or -1) from final continuous state s
    Runs in ~1-3 ms on n <= 90!
    """
    m = len(clauses)
    if m == 0 or num_vars == 0:
        return [1.0] * (num_vars + 1), [-1] * (num_vars + 1)

    rng = random.Random(seed)
    s = [rng.uniform(-0.8, 0.8) for _ in range(num_vars + 1)]
    log_w = [0.0] * m
    # Precompile clauses as tuples of (v, sign_float)
    comp = [tuple((abs(l), 1.0 if l > 0 else -1.0) for l in c) for c in clauses]
    w = [1.0] * m

    for _ in range(steps):
        ds = [0.0] * (num_vars + 1)
        k2s = [0.0] * m
        wk2_sum = 0.0
        for idx, lits in enumerate(comp):
            k = len(lits)
            wm = w[idx]
            if k == 3:
                (v0, c0), (v1, c1), (v2, c2) = lits
                u0 = 0.5 * (1.0 - c0 * s[v0])
                u1 = 0.5 * (1.0 - c1 * s[v1])
                u2 = 0.5 * (1.0 - c2 * s[v2])
                km = u0 * u1 * u2
                k2 = km * km
                k2s[idx] = k2
                wk2_sum += wm * k2
                fac = 2.0 * wm * km
                ds[v0] += fac * c0 * u1 * u2
                ds[v1] += fac * c1 * u0 * u2
                ds[v2] += fac * c2 * u0 * u1
            elif k == 2:
                (v0, c0), (v1, c1) = lits
                u0 = 0.5 * (1.0 - c0 * s[v0])
                u1 = 0.5 * (1.0 - c1 * s[v1])
                km = u0 * u1
                k2 = km * km
                k2s[idx] = k2
                wk2_sum += wm * k2
                fac = 2.0 * wm * km
                ds[v0] += fac * c0 * u1
                ds[v1] += fac * c1 * u0
            else:
                us = [0.5 * (1.0 - c * s[v]) for v, c in lits]
                km = 1.0
                for u in us:
                    km *= u
                k2 = km * km
                k2s[idx] = k2
                wk2_sum += wm * k2
                for i_l, (v, c) in enumerate(lits):
                    p = 1.0
                    for j_l in range(k):
                        if j_l != i_l:
                            p *= us[j_l]
                    ds[v] += 2.0 * wm * km * c * p

        max_ds = max(abs(x) for x in ds[1:]) if num_vars > 0 else 0.0
        h = 0.14 / (1.0 + 0.5 * max_ds)
        for v in range(1, num_vars + 1):
            nv = s[v] + h * ds[v]
            s[v] = -1.0 if nv < -1.0 else (1.0 if nv > 1.0 else nv)

        avg_wk2 = wk2_sum / m
        mean_lw = 0.0
        for idx in range(m):
            lw = log_w[idx] + h * 2.5 * (k2s[idx] - avg_wk2)
            lw = -8.0 if lw < -8.0 else (8.0 if lw > 8.0 else lw)
            log_w[idx] = lw
            mean_lw += lw
        mean_lw /= m
        exps = [math.exp(lw - mean_lw) for lw in log_w]
        inv_s = m / (sum(exps) + 1e-12)
        w = [e * inv_s for e in exps]

    heat = [0.0] * (num_vars + 1)
    deg = [0] * (num_vars + 1)
    for idx, lits in enumerate(comp):
        wm = w[idx]
        for v, _ in lits:
            heat[v] += wm
            deg[v] += 1
    for v in range(1, num_vars + 1):
        if deg[v] > 0:
            heat[v] = heat[v] / deg[v]
    avg_h = sum(heat[1:]) / max(1, num_vars)
    if avg_h > 1e-9:
        heat = [x / avg_h for x in heat]
    signs = [1 if s[v] >= 0.0 else -1 for v in range(num_vars + 1)]
    return heat, signs


# ============================================================================
# 3. EVOLUTION A: SOUND HYBRID CDCL + PROBING + STALMARCK + LOOKAHEAD + ER
# ============================================================================

FEATURES_A = ("c2", "c3", "vsids", "bal", "lbd", "ctds", "dom", "deg")
CONSTS_A = (0.25, 0.5, 1.0, 2.0)
UNARY_A = ("sqrt", "sq")
BINARY_A = ("+", "-", "*", "sdiv", "max", "min")


@dataclass
class RuleGenomeA:
    branch_ast: ASTNode
    probe_mode: int       # 0=off, 1=FL1, 2=FL1+Stalmarck, 3=FL1+FL2, 4=FL1+Stalmarck+FL2
    probe_interval: int   # 0=root only, 30, 80, 200
    hyper_bin: int        # 0=off, 1=add transitive binary clauses during level-0 probing
    lookahead_top_k: int  # 0=off, 4, 8, 14
    la_depth_cap: int     # 0, 4, 8, 20, 999
    er_mode: int          # 0=off, 1=BVA-pair, 2=AKS-1diff
    max_learnt_width: int # 0=unlimited, 6, 9, 14
    restart_base: int     # 32, 64, 128, 256
    phase_rule: int       # 0=phase-save, 1=neg-first, 2=ctds-sign, 3=dom-max-prop, 4=dom-min-prop
    ctds_mix: float       # 0.0, 0.3, 0.7

    def summary(self) -> str:
        pm = ["off", "FL1", "FL1+Stal", "FL1+FL2", "FL1+Stal+FL2"][self.probe_mode]
        em = ["off", "BVA-pair", "AKS-1diff"][self.er_mode]
        ph = ["save", "neg", "ctds", "dom-max", "dom-min"][self.phase_rule]
        return (
            f"score={ast_to_str(self.branch_ast)} | "
            f"probe={pm}(int={self.probe_interval},hb={self.hyper_bin}) | "
            f"LA(k={self.lookahead_top_k},d<={self.la_depth_cap}) | "
            f"ER={em} | maxW={self.max_learnt_width} | rst={self.restart_base} | "
            f"phase={ph} | ctds_mix={self.ctds_mix}"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "branch_formula": ast_to_str(self.branch_ast),
            "ast_size": ast_size(self.branch_ast),
            "probe_mode": self.probe_mode,
            "probe_interval": self.probe_interval,
            "hyper_bin": self.hyper_bin,
            "lookahead_top_k": self.lookahead_top_k,
            "la_depth_cap": self.la_depth_cap,
            "er_mode": self.er_mode,
            "max_learnt_width": self.max_learnt_width,
            "restart_base": self.restart_base,
            "phase_rule": self.phase_rule,
            "ctds_mix": self.ctds_mix,
        }


def baseline_cdcl_genome() -> RuleGenomeA:
    return RuleGenomeA(
        branch_ast=ASTNode("var", "vsids"),
        probe_mode=0,
        probe_interval=0,
        hyper_bin=0,
        lookahead_top_k=0,
        la_depth_cap=0,
        er_mode=0,
        max_learnt_width=0,
        restart_base=128,
        phase_rule=0,
        ctds_mix=0.0,
    )


def fl1_cdcl_genome() -> RuleGenomeA:
    return RuleGenomeA(
        branch_ast=ASTNode("var", "vsids"),
        probe_mode=1,
        probe_interval=0,
        hyper_bin=0,
        lookahead_top_k=0,
        la_depth_cap=0,
        er_mode=0,
        max_learnt_width=0,
        restart_base=128,
        phase_rule=0,
        ctds_mix=0.0,
    )


def random_genome_a(rng: random.Random) -> RuleGenomeA:
    return RuleGenomeA(
        branch_ast=random_ast(FEATURES_A, CONSTS_A, UNARY_A, BINARY_A, max_depth=3, rng=rng),
        probe_mode=rng.choice([0, 1, 2, 3, 4]),
        probe_interval=rng.choice([0, 30, 80, 200]),
        hyper_bin=rng.choice([0, 1]),
        lookahead_top_k=rng.choice([0, 4, 8, 14]),
        la_depth_cap=rng.choice([0, 4, 8, 20, 999]),
        er_mode=rng.choice([0, 1, 2]),
        max_learnt_width=rng.choice([0, 6, 9, 14]),
        restart_base=rng.choice([32, 64, 128, 256]),
        phase_rule=rng.choice([0, 1, 2, 3, 4]),
        ctds_mix=rng.choice([0.0, 0.3, 0.7]),
    )


def crossover_genome_a(a: RuleGenomeA, b: RuleGenomeA, rng: random.Random) -> RuleGenomeA:
    child_ast = crossover_ast(a.branch_ast, b.branch_ast, max_depth=3, max_size=11, rng=rng)
    return RuleGenomeA(
        branch_ast=child_ast,
        probe_mode=a.probe_mode if rng.random() < 0.5 else b.probe_mode,
        probe_interval=a.probe_interval if rng.random() < 0.5 else b.probe_interval,
        hyper_bin=a.hyper_bin if rng.random() < 0.5 else b.hyper_bin,
        lookahead_top_k=a.lookahead_top_k if rng.random() < 0.5 else b.lookahead_top_k,
        la_depth_cap=a.la_depth_cap if rng.random() < 0.5 else b.la_depth_cap,
        er_mode=a.er_mode if rng.random() < 0.5 else b.er_mode,
        max_learnt_width=a.max_learnt_width if rng.random() < 0.5 else b.max_learnt_width,
        restart_base=a.restart_base if rng.random() < 0.5 else b.restart_base,
        phase_rule=a.phase_rule if rng.random() < 0.5 else b.phase_rule,
        ctds_mix=a.ctds_mix if rng.random() < 0.5 else b.ctds_mix,
    )


def mutate_genome_a(g: RuleGenomeA, rng: random.Random) -> RuleGenomeA:
    g = copy.deepcopy(g)
    if rng.random() < 0.65:
        g.branch_ast = mutate_ast(
            g.branch_ast, FEATURES_A, CONSTS_A, UNARY_A, BINARY_A, max_depth=3, max_size=11, rng=rng
        )
    if rng.random() < 0.20:
        g.probe_mode = rng.choice([0, 1, 2, 3, 4])
    if rng.random() < 0.20:
        g.probe_interval = rng.choice([0, 30, 80, 200])
    if rng.random() < 0.15:
        g.hyper_bin = rng.choice([0, 1])
    if rng.random() < 0.20:
        g.lookahead_top_k = rng.choice([0, 4, 8, 14])
    if rng.random() < 0.20:
        g.la_depth_cap = rng.choice([0, 4, 8, 20, 999])
    if rng.random() < 0.15:
        g.er_mode = rng.choice([0, 1, 2])
    if rng.random() < 0.15:
        g.max_learnt_width = rng.choice([0, 6, 9, 14])
    if rng.random() < 0.15:
        g.restart_base = rng.choice([32, 64, 128, 256])
    if rng.random() < 0.20:
        g.phase_rule = rng.choice([0, 1, 2, 3, 4])
    if rng.random() < 0.15:
        g.ctds_mix = rng.choice([0.0, 0.3, 0.7])
    return g


@dataclass
class SolveResultA:
    status: str  # "SAT", "UNSAT", "TIMEOUT"
    conflicts: int = 0
    decisions: int = 0
    propagations: int = 0
    probe_units: int = 0
    probe_bins: int = 0
    er_vars: int = 0
    elapsed_ms: float = 0.0
    model: Optional[List[int]] = None


class EvoHybridCDCL:
    """
    100% Sound 2WL 1-UIP CDCL solver parameterized by RuleGenomeA.
    """

    def __init__(
        self,
        num_vars: int,
        clauses: Sequence[Clause],
        genome: RuleGenomeA,
        max_conflicts: int = 12000,
        timeout_sec: float = 5.0,
        precomputed_ctds: Optional[Tuple[List[float], List[int]]] = None,
    ):
        self.orig_num_vars = num_vars
        self.num_vars = num_vars
        self.orig_clauses = canonicalize_clauses(clauses)
        self.genome = genome
        self.max_conflicts = max_conflicts
        self.timeout_sec = timeout_sec
        self.score_fn = compile_ast(genome.branch_ast, FEATURES_A)
        self.uses_ctds = ("ctds" in ast_to_py(genome.branch_ast)) or (genome.ctds_mix > 0.0) or (genome.phase_rule == 2)
        self.uses_dom = ("dom" in ast_to_py(genome.branch_ast)) or (genome.phase_rule in (3, 4))

        # Clause DB
        self.clauses: List[List[int]] = []
        self.is_base: List[bool] = []
        self.is_deleted: List[bool] = []
        self.clause_lbd: List[int] = []
        self.binary_set: Set[Tuple[int, int]] = set()

        # Assignment & trail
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

        # Feature tables
        self.pos2: List[int] = [0] * (num_vars + 1)
        self.neg2: List[int] = [0] * (num_vars + 1)
        self.pos3: List[int] = [0] * (num_vars + 1)
        self.neg3: List[int] = [0] * (num_vars + 1)
        self.deg: List[int] = [0] * (num_vars + 1)
        self.lbd_score: List[float] = [0.0] * (num_vars + 1)
        self.dom_cache: List[float] = [0.0] * (num_vars + 1)
        self.dom_pos_cache: List[int] = [0] * (num_vars + 1)
        self.dom_neg_cache: List[int] = [0] * (num_vars + 1)

        if self.uses_ctds:
            if precomputed_ctds is not None:
                h, sg = precomputed_ctds
                self.ctds_heat = list(h)
                self.ctds_sign = list(sg)
            else:
                self.ctds_heat, self.ctds_sign = compute_ctds_var_heat(num_vars, self.orig_clauses)
        else:
            self.ctds_heat = [1.0] * (num_vars + 1)
            self.ctds_sign = [-1] * (num_vars + 1)

        # ER state
        self.ext_def_pairs: Dict[Tuple[int, int], int] = {}
        self.prev_learnt: Optional[Clause] = None
        self.total_hyper_bins: int = 0
        self.res = SolveResultA(status="TIMEOUT")
        self.unsat_at_init = False

        for c in self.orig_clauses:
            if len(c) == 0:
                self.unsat_at_init = True
                break
            for lit in c:
                self.activity[abs(lit)] += 1.0
            if len(c) == 1:
                if not self._enqueue(c[0], -1):
                    self.unsat_at_init = True
                    break
            else:
                self._add_clause(list(c), is_base=True, lbd=0)

        if genome.ctds_mix > 0.0 and num_vars > 0:
            avg_act = sum(self.activity[1:]) / max(1, num_vars)
            for v in range(1, num_vars + 1):
                self.activity[v] += genome.ctds_mix * avg_act * self.ctds_heat[v]

    def _cur_level(self) -> int:
        return len(self.trail_lim)

    def _enqueue(self, lit: int, rsn_cid: int) -> bool:
        v = abs(lit)
        s = 1 if lit > 0 else -1
        cur = self.val[v]
        if cur != 0:
            return cur == s
        self.val[v] = s
        dl = len(self.trail_lim)
        self.level[v] = dl
        self.reason[v] = -1 if dl == 0 else rsn_cid
        self.trail.append(lit)
        if rsn_cid != -1:
            self.res.propagations += 1
        return True

    def _add_clause(self, lits: List[int], is_base: bool, lbd: int, dedup_bin: bool = False) -> int:
        k = len(lits)
        if k == 2:
            key = (lits[0], lits[1]) if lits[0] < lits[1] else (lits[1], lits[0])
            if dedup_bin and key in self.binary_set:
                return -1
            self.binary_set.add(key)
        cid = len(self.clauses)
        self.clauses.append(lits)
        self.is_base.append(is_base)
        self.is_deleted.append(False)
        self.clause_lbd.append(lbd)
        if k >= 2:
            self.watches[lits[0]].append(cid)
            self.watches[lits[1]].append(cid)
        # Update static-like structural feature counters
        if k == 2:
            for lit in lits:
                v = abs(lit)
                if lit > 0:
                    self.pos2[v] += 1
                else:
                    self.neg2[v] += 1
                self.deg[v] += 1
        elif k == 3:
            for lit in lits:
                v = abs(lit)
                if lit > 0:
                    self.pos3[v] += 1
                else:
                    self.neg3[v] += 1
                self.deg[v] += 1
        else:
            for lit in lits:
                self.deg[abs(lit)] += 1
        if not is_base and lbd > 0:
            bonus = 1.0 / (lbd + 1.0)
            for lit in lits:
                self.lbd_score[abs(lit)] += bonus
        return cid

    def _add_clause_level0(self, lits: Sequence[int], is_base: bool, lbd: int, dedup_bin: bool = True) -> Tuple[bool, int]:
        """
        Safely simplify and add a clause at decision level 0, preserving 2WL invariants.
        Returns (ok, cid) where ok=False means immediate UNSAT at level 0.
        """
        assert len(self.trail_lim) == 0
        val = self.val
        reduced: List[int] = []
        seen_l: Set[int] = set()
        for lit in lits:
            if -lit in seen_l:
                return True, -1  # tautology
            if lit in seen_l:
                continue
            v = abs(lit)
            lv = val[v]
            if (lit > 0 and lv == 1) or (lit < 0 and lv == -1):
                return True, -1  # already satisfied at level 0
            if lv == 0:
                seen_l.add(lit)
                reduced.append(lit)
        if not reduced:
            return False, -1
        if len(reduced) == 1:
            ok = self._enqueue(reduced[0], -1) and (self._propagate() == -1)
            return ok, -1
        cid = self._add_clause(reduced, is_base=is_base, lbd=lbd, dedup_bin=dedup_bin)
        return True, cid

    def _backtrack(self, target_level: int) -> None:
        if len(self.trail_lim) <= target_level:
            return
        lim = self.trail_lim[target_level]
        del self.trail_lim[target_level:]
        val = self.val
        level = self.level
        reason = self.reason
        saved = self.saved_phase
        trail = self.trail
        while len(trail) > lim:
            lit = trail.pop()
            v = abs(lit)
            saved[v] = val[v]
            val[v] = 0
            level[v] = 0
            reason[v] = -1
        self.qhead = len(trail)

    def _propagate(self) -> int:
        val = self.val
        watches = self.watches
        clauses = self.clauses
        is_deleted = self.is_deleted
        trail = self.trail

        while self.qhead < len(trail):
            p = trail[self.qhead]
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
                if is_deleted[cid]:
                    continue
                c = clauses[cid]
                if c[0] == false_lit:
                    c[0], c[1] = c[1], c[0]
                first = c[0]
                fv = val[abs(first)]
                if (first > 0 and fv == 1) or (first < 0 and fv == -1):
                    wlist[j] = cid
                    j += 1
                    continue

                found = False
                for k in range(2, len(c)):
                    lk = c[k]
                    lv = val[abs(lk)]
                    if not ((lk > 0 and lv == -1) or (lk < 0 and lv == 1)):
                        c[1], c[k] = lk, false_lit
                        watches[lk].append(cid)
                        found = True
                        break
                if found:
                    continue

                wlist[j] = cid
                j += 1
                if (first > 0 and fv == -1) or (first < 0 and fv == 1):
                    while i < n_w:
                        wlist[j] = wlist[i]
                        i += 1
                        j += 1
                    del wlist[j:]
                    return cid
                else:
                    self._enqueue(first, cid)
            del wlist[j:]
        return -1

    def _probe_lit_readonly(self, lit: int) -> Tuple[bool, List[int]]:
        """
        Read-only 2WL lookahead probe of `lit` from current decision level.
        Returns (conflict_hit, implied_lits_excluding_lit).
        Restores exact trail/assignment state before returning (100% side-effect free!).
        """
        saved_dl = len(self.trail_lim)
        saved_len = len(self.trail)
        self.trail_lim.append(saved_len)
        ok = self._enqueue(lit, -1)
        if not ok:
            self._backtrack(saved_dl)
            return True, []
        confl = self._propagate()
        implied = self.trail[saved_len + 1:] if confl == -1 else []
        # Restore without mutating saved_phase!
        lim = self.trail_lim.pop()
        val = self.val
        level = self.level
        reason = self.reason
        trail = self.trail
        while len(trail) > lim:
            l = trail.pop()
            v = abs(l)
            val[v] = 0
            level[v] = 0
            reason[v] = -1
        self.qhead = len(trail)
        return (confl != -1), implied

    def _score_var(self, v: int, max_act: float, avg_deg: float, max_lbd: float, dom_override: Optional[float] = None) -> float:
        c2 = float(self.pos2[v] + self.neg2[v])
        c3 = float(self.pos3[v] + self.neg3[v]) * 0.25
        vsids = self.activity[v] / max_act
        bal = float((self.pos2[v] * 2 + self.pos3[v]) * (self.neg2[v] * 2 + self.neg3[v])) * 0.1
        lbd = self.lbd_score[v] / max_lbd
        ctds = self.ctds_heat[v]
        dom = self.dom_cache[v] if dom_override is None else dom_override
        deg = self.deg[v] / avg_deg
        return _clamp(self.score_fn(c2, c3, vsids, bal, lbd, ctds, dom, deg))

    def _level0_probe_pass(self, deadline: float) -> bool:
        """
        100% SOUND level-0 probing pass:
          - FL1 (failed literal)
          - Stalmarck branch intersection (common consequences of +v and -v)
          - Optional hyper-binary resolution (transitive binary implications)
          - Optional FL2-topK (depth-2 forbidden pairs on top-K scored variables)
        Returns False iff UNSAT is proved at level 0!
        """
        assert len(self.trail_lim) == 0
        if self._propagate() != -1:
            return False

        pm = self.genome.probe_mode
        if pm == 0 and not self.uses_dom:
            return True

        unassigned = [v for v in range(1, self.num_vars + 1) if self.val[v] == 0]
        if not unassigned:
            return True

        max_act = max((self.activity[v] for v in unassigned), default=1.0) + 1e-9
        avg_deg = (sum(self.deg[v] for v in unassigned) / len(unassigned)) + 1.0
        max_lbd = max((self.lbd_score[v] for v in unassigned), default=1.0) + 1e-9

        # Sort candidates by current branch_ast score
        unassigned.sort(key=lambda v: self._score_var(v, max_act, avg_deg, max_lbd), reverse=True)

        # If probe_mode == 0, only refresh dom_cache on top-30 variables
        if pm == 0:
            for v in unassigned[:30]:
                if self.val[v] != 0:
                    continue
                c_pos, imp_p = self._probe_lit_readonly(v)
                c_neg, imp_n = self._probe_lit_readonly(-v)
                pp = len(imp_p) if not c_pos else self.num_vars
                pn = len(imp_n) if not c_neg else self.num_vars
                self.dom_pos_cache[v] = pp
                self.dom_neg_cache[v] = pn
                self.dom_cache[v] = math.log1p((1 + pp) * (1 + pn) - 1)
            return True

        do_stal = pm in (2, 4)
        do_fl2 = pm in (3, 4)
        do_hb = (self.genome.hyper_bin == 1) and (self.total_hyper_bins < 80)

        # Pass 1: FL1 + Stalmarck + dom_cache update
        changed = True
        rounds = 0
        while changed and rounds < 3:
            changed = False
            rounds += 1
            for v in unassigned:
                if time.perf_counter() > deadline:
                    return True
                if self.val[v] != 0:
                    continue
                c_pos, imp_p = self._probe_lit_readonly(v)
                if c_pos:
                    # +v -> contradiction => -v is provably forced at level 0!
                    if not self._enqueue(-v, -1) or self._propagate() != -1:
                        return False
                    self.res.probe_units += 1
                    changed = True
                    continue
                c_neg, imp_n = self._probe_lit_readonly(-v)
                if c_neg:
                    # -v -> contradiction => +v is provably forced at level 0!
                    if not self._enqueue(v, -1) or self._propagate() != -1:
                        return False
                    self.res.probe_units += 1
                    changed = True
                    continue

                pp = len(imp_p)
                pn = len(imp_n)
                self.dom_pos_cache[v] = pp
                self.dom_neg_cache[v] = pn
                self.dom_cache[v] = math.log1p((1 + pp) * (1 + pn) - 1)

                if do_stal and imp_p and imp_n:
                    common = set(imp_p).intersection(imp_n)
                    for lit in common:
                        if self.val[abs(lit)] == 0:
                            if not self._enqueue(lit, -1) or self._propagate() != -1:
                                return False
                            self.res.probe_units += 1
                            changed = True

                if do_hb and self.total_hyper_bins < 80:
                    # Add up to 2 sound binary consequences (-v, l) or (v, l)
                    added_here = 0
                    for lit in imp_p[:3]:
                        if self.val[abs(lit)] == 0 and abs(lit) != v:
                            ok_c, cid = self._add_clause_level0([-v, lit], is_base=True, lbd=2, dedup_bin=True)
                            if not ok_c:
                                return False
                            if cid != -1:
                                self.res.probe_bins += 1
                                self.total_hyper_bins += 1
                                added_here += 1
                                if added_here >= 2 or self.total_hyper_bins >= 80:
                                    break
                    added_here = 0
                    for lit in imp_n[:3]:
                        if self.val[abs(lit)] == 0 and abs(lit) != v:
                            ok_c, cid = self._add_clause_level0([v, lit], is_base=True, lbd=2, dedup_bin=True)
                            if not ok_c:
                                return False
                            if cid != -1:
                                self.res.probe_bins += 1
                                self.total_hyper_bins += 1
                                added_here += 1
                                if added_here >= 2 or self.total_hyper_bins >= 80:
                                    break

        # Pass 2: FL2-topK (depth-2 forbidden pairs at level 0)
        if do_fl2:
            rem = [v for v in unassigned if self.val[v] == 0]
            k_lim = min(14, len(rem))
            lits_top = []
            for v in rem[:k_lim]:
                lits_top.append(v)
                lits_top.append(-v)

            new_bins = 0
            for idx_a, la in enumerate(lits_top):
                if time.perf_counter() > deadline or new_bins >= 36:
                    break
                if self.val[abs(la)] != 0:
                    continue
                # Push la to level 1
                saved_len = len(self.trail)
                self.trail_lim.append(saved_len)
                if not self._enqueue(la, -1) or self._propagate() != -1:
                    self._backtrack(0)
                    if not self._enqueue(-la, -1) or self._propagate() != -1:
                        return False
                    self.res.probe_units += 1
                    continue

                failed_b: List[int] = []
                for lb in lits_top[idx_a + 1:]:
                    if abs(lb) == abs(la) or self.val[abs(lb)] != 0:
                        continue
                    c_b, _ = self._probe_lit_readonly(lb)
                    if c_b:
                        failed_b.append(lb)
                        if len(failed_b) >= 6:
                            break

                self._backtrack(0)
                for lb in failed_b:
                    # (la AND lb) -> bot  ==>  sound binary clause (-la OR -lb)
                    ok_c, cid = self._add_clause_level0([-la, -lb], is_base=True, lbd=2, dedup_bin=True)
                    if not ok_c:
                        return False
                    if cid != -1:
                        self.res.probe_bins += 1
                        new_bins += 1
                        if self._propagate() != -1:
                            return False
        return True

    def _allocate_ext_var(self, init_act: float) -> int:
        self.num_vars += 1
        z = self.num_vars
        self.val.append(0)
        self.level.append(0)
        self.reason.append(-1)
        self.saved_phase.append(-1)
        self.activity.append(init_act)
        self.pos2.append(0)
        self.neg2.append(0)
        self.pos3.append(0)
        self.neg3.append(0)
        self.deg.append(0)
        self.lbd_score.append(0.0)
        self.dom_cache.append(0.0)
        self.dom_pos_cache.append(0)
        self.dom_neg_cache.append(0)
        self.ctds_heat.append(1.0)
        self.ctds_sign.append(-1)
        self.res.er_vars += 1
        return z

    def _level0_er_step(self) -> bool:
        """
        100% SOUND Extended Resolution / local BVA step at level 0.
        Introduces fresh z <-> (l1 OR l2) via 3 definitional clauses:
          (-z, l1, l2), (z, -l1), (z, -l2)
        and adds shortened clauses (z, R) for active clauses containing {l1, l2}.
        Strictly additive (never deletes base clauses), guaranteeing 100% equisatisfiability!
        """
        assert len(self.trail_lim) == 0
        if self.res.er_vars >= 18:
            return True

        em = self.genome.er_mode
        if em == 0:
            return True

        val = self.val
        pair_clauses: Dict[Tuple[int, int], List[int]] = defaultdict(list)

        if em == 1:
            # BVA-pair over active short clauses (len 3..6)
            for cid, c in enumerate(self.clauses):
                if self.is_deleted[cid]:
                    continue
                if len(c) < 3 or len(c) > 6:
                    continue
                # Skip satisfied clauses at level 0
                sat = False
                act_lits = []
                for lit in c:
                    v = abs(lit)
                    lv = val[v]
                    if (lit > 0 and lv == 1) or (lit < 0 and lv == -1):
                        sat = True
                        break
                    if lv == 0:
                        act_lits.append(lit)
                if sat or len(act_lits) < 3:
                    continue
                act_lits.sort()
                for i in range(len(act_lits)):
                    for j in range(i + 1, len(act_lits)):
                        pair_clauses[(act_lits[i], act_lits[j])].append(cid)
            best_pair = None
            best_score = 0.0
            max_act = max(self.activity[1:], default=1.0) + 1e-9
            avg_deg = (sum(self.deg[1:]) / max(1, self.num_vars)) + 1.0
            max_lbd = max(self.lbd_score[1:], default=1.0) + 1e-9
            for pair, cids in pair_clauses.items():
                if len(cids) < 3 or pair in self.ext_def_pairs:
                    continue
                if pair[0] == -pair[1]:
                    continue
                s0 = self._score_var(abs(pair[0]), max_act, avg_deg, max_lbd)
                s1 = self._score_var(abs(pair[1]), max_act, avg_deg, max_lbd)
                sc = len(cids) * (1.0 + 0.1 * max(0.0, s0 + s1))
                if sc > best_score:
                    best_score = sc
                    best_pair = (pair, cids)
            if best_pair is None:
                return True
            (l1, l2), cids = best_pair
        else:
            # AKS 1-diff on recent learnt clauses
            learnt_cids = [
                cid for cid in range(len(self.clauses) - 1, -1, -1)
                if not self.is_base[cid] and not self.is_deleted[cid] and 3 <= len(self.clauses[cid]) <= 8
            ][:60]
            res_map: Dict[Clause, List[Tuple[int, int]]] = defaultdict(list)
            for cid in learnt_cids:
                c = tuple(sorted(self.clauses[cid]))
                for idx, lit in enumerate(c):
                    rest = c[:idx] + c[idx + 1:]
                    res_map[rest].append((lit, cid))
            best_pair = None
            for rest, items in res_map.items():
                if len(items) < 2:
                    continue
                for i in range(len(items)):
                    for j in range(i + 1, len(items)):
                        l1, c1 = items[i]
                        l2, c2 = items[j]
                        if l1 == l2 or l1 == -l2:
                            continue
                        pair = (l1, l2) if l1 < l2 else (l2, l1)
                        if pair in self.ext_def_pairs:
                            continue
                        best_pair = (pair, [c1, c2])
                        break
                    if best_pair:
                        break
                if best_pair:
                    break
            if best_pair is None:
                return True
            (l1, l2), cids = best_pair

        init_act = 0.5 * (self.activity[abs(l1)] + self.activity[abs(l2)])
        z = self._allocate_ext_var(init_act)
        self.ext_def_pairs[(l1, l2)] = z
        # Conservative definition: z <-> (l1 OR l2)
        for def_c in ([-z, l1, l2], [z, -l1], [z, -l2]):
            ok_c, _ = self._add_clause_level0(def_c, is_base=True, lbd=0, dedup_bin=False)
            if not ok_c:
                return False
        # Add sound shortened clauses (z OR R)
        for cid in cids[:12]:
            new_c = [z] + [lit for lit in self.clauses[cid] if lit != l1 and lit != l2]
            ok_c, _ = self._add_clause_level0(new_c, is_base=False, lbd=2, dedup_bin=True)
            if not ok_c:
                return False
        return self._propagate() == -1

    def _cleanup_learnt_db(self) -> None:
        max_w = self.genome.max_learnt_width
        if max_w <= 0:
            return
        for cid in range(len(self.clauses)):
            if not self.is_base[cid] and not self.is_deleted[cid]:
                if len(self.clauses[cid]) > max_w and self.clause_lbd[cid] > 3:
                    self.is_deleted[cid] = True

    def _analyze_conflict(self, confl_cid: int) -> Tuple[List[int], int, int]:
        dl = len(self.trail_lim)
        learnt: List[int] = [0]
        seen: Set[int] = set()
        path_c = 0
        p_lit = 0
        cid = confl_cid
        idx = len(self.trail) - 1
        level = self.level
        activity = self.activity
        var_inc = self.var_inc

        while True:
            c = self.clauses[cid]
            p_var = abs(p_lit)
            for lit in c:
                v = abs(lit)
                if p_var != 0 and v == p_var:
                    continue
                lv = level[v]
                if v not in seen and lv > 0:
                    seen.add(v)
                    activity[v] += var_inc
                    if lv == dl:
                        path_c += 1
                    else:
                        learnt.append(lit)

            if path_c == 0:
                learnt.pop(0)
                if not learnt:
                    return [], -1, 0
                bt = max(level[abs(l)] for l in learnt)
                lbd = len({level[abs(l)] for l in learnt})
                return learnt, bt, lbd

            while abs(self.trail[idx]) not in seen:
                idx -= 1
            p_lit = self.trail[idx]
            idx -= 1
            v_p = abs(p_lit)
            seen.remove(v_p)
            path_c -= 1
            if path_c == 0:
                learnt[0] = -p_lit
                break
            cid = self.reason[v_p]
            if cid == -1:
                learnt[0] = -p_lit
                break

        if len(learnt) == 1:
            return learnt, 0, 1

        max_i = 1
        max_lv = level[abs(learnt[1])]
        for i in range(2, len(learnt)):
            lv = level[abs(learnt[i])]
            if lv > max_lv:
                max_lv = lv
                max_i = i
        learnt[1], learnt[max_i] = learnt[max_i], learnt[1]
        lbd = len({level[abs(l)] for l in learnt})
        return learnt, max_lv, lbd

    def _pick_decision_lit(self) -> int:
        val = self.val
        unassigned = [v for v in range(1, self.num_vars + 1) if val[v] == 0]
        if not unassigned:
            return 0

        # Fast-path for pure baseline VSIDS
        g = self.genome
        if g.branch_ast.op == "var" and g.branch_ast.val == "vsids" and g.lookahead_top_k == 0:
            best_v = max(unassigned, key=lambda v: self.activity[v])
            return self._choose_polarity(best_v, None, None)

        max_act = max((self.activity[v] for v in unassigned), default=1.0) + 1e-9
        avg_deg = (sum(self.deg[v] for v in unassigned) / len(unassigned)) + 1.0
        max_lbd = max((self.lbd_score[v] for v in unassigned), default=1.0) + 1e-9

        scored = [(self._score_var(v, max_act, avg_deg, max_lbd), v) for v in unassigned]

        dl = len(self.trail_lim)
        if g.lookahead_top_k > 0 and dl <= g.la_depth_cap:
            scored.sort(reverse=True)
            top_k = [v for _, v in scored[:g.lookahead_top_k]]
            best_v = top_k[0]
            best_sc = -1e18
            best_pp = 0
            best_pn = 0
            for v in top_k:
                c_pos, imp_p = self._probe_lit_readonly(v)
                if c_pos:
                    # 100% sound immediate conflict-forcing: decide +v so 1-UIP immediately learns -v!
                    return v
                c_neg, imp_n = self._probe_lit_readonly(-v)
                if c_neg:
                    return -v
                pp = len(imp_p)
                pn = len(imp_n)
                live_dom = math.log1p((1 + pp) * (1 + pn) - 1)
                sc = self._score_var(v, max_act, avg_deg, max_lbd, dom_override=live_dom)
                if sc > best_sc:
                    best_sc = sc
                    best_v = v
                    best_pp = pp
                    best_pn = pn
            return self._choose_polarity(best_v, best_pp, best_pn)

        _, best_v = max(scored)
        return self._choose_polarity(best_v, None, None)

    def _choose_polarity(self, v: int, pp: Optional[int], pn: Optional[int]) -> int:
        pr = self.genome.phase_rule
        if pr == 0:
            return v if self.saved_phase[v] == 1 else -v
        if pr == 1:
            return -v
        if pr == 2:
            return v if self.ctds_sign[v] >= 0 else -v
        p_pos = self.dom_pos_cache[v] if pp is None else pp
        p_neg = self.dom_neg_cache[v] if pn is None else pn
        if pr == 3:  # dom-max-prop (fail-first)
            return v if p_pos >= p_neg else -v
        # pr == 4: dom-min-prop
        return v if p_pos <= p_neg else -v

    def solve(self) -> SolveResultA:
        t0 = time.perf_counter()
        deadline = t0 + self.timeout_sec

        if self.unsat_at_init or self._propagate() != -1:
            self.res.status = "UNSAT"
            self.res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return self.res

        # Root level-0 probing pass
        if not self._level0_probe_pass(deadline):
            self.res.status = "UNSAT"
            self.res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return self.res

        rst_base = self.genome.restart_base
        next_restart = rst_base
        rst_mult = 1
        next_probe = self.genome.probe_interval if self.genome.probe_interval > 0 else 10**9

        while True:
            if time.perf_counter() > deadline or self.res.conflicts >= self.max_conflicts:
                self.res.status = "TIMEOUT"
                self.res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return self.res

            confl = self._propagate()
            if confl != -1:
                self.res.conflicts += 1
                if len(self.trail_lim) == 0:
                    self.res.status = "UNSAT"
                    self.res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return self.res

                learnt, bt_level, lbd = self._analyze_conflict(confl)
                if bt_level < 0 or not learnt:
                    self.res.status = "UNSAT"
                    self.res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return self.res

                self._backtrack(bt_level)
                if len(learnt) == 1:
                    if not self._enqueue(learnt[0], -1):
                        self.res.status = "UNSAT"
                        self.res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        return self.res
                else:
                    cid = self._add_clause(learnt, is_base=False, lbd=lbd, dedup_bin=False)
                    self._enqueue(learnt[0], cid)

                self.var_inc *= self.var_decay
                if self.var_inc > 1e100:
                    inv = 1e-100
                    for v in range(1, self.num_vars + 1):
                        self.activity[v] *= inv
                    self.var_inc *= inv

                # Periodic restart + optional level-0 probing / ER / cleanup
                if self.res.conflicts >= next_restart:
                    self._backtrack(0)
                    self._cleanup_learnt_db()
                    if self.genome.er_mode != 0:
                        if not self._level0_er_step():
                            self.res.status = "UNSAT"
                            self.res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                            return self.res
                    if self.res.conflicts >= next_probe:
                        if not self._level0_probe_pass(deadline):
                            self.res.status = "UNSAT"
                            self.res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                            return self.res
                        next_probe = self.res.conflicts + self.genome.probe_interval
                    rst_mult = min(16, rst_mult + 1)
                    next_restart = self.res.conflicts + int(rst_base * (1.0 + 0.35 * rst_mult))
            else:
                lit = self._pick_decision_lit()
                if lit == 0:
                    model = [0] + [1 if self.val[v] == 1 else 0 for v in range(1, self.orig_num_vars + 1)]
                    assert verify_model(self.orig_clauses, model), "CRITICAL: Invalid SAT model!"
                    self.res.status = "SAT"
                    self.res.model = model
                    self.res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return self.res
                self.res.decisions += 1
                self.trail_lim.append(len(self.trail))
                self._enqueue(lit, -1)


def solve_a(
    num_vars: int,
    clauses: Sequence[Clause],
    genome: RuleGenomeA,
    max_conflicts: int = 12000,
    timeout_sec: float = 5.0,
    precomputed_ctds: Optional[Tuple[List[float], List[int]]] = None,
) -> SolveResultA:
    return EvoHybridCDCL(
        num_vars, clauses, genome, max_conflicts=max_conflicts,
        timeout_sec=timeout_sec, precomputed_ctds=precomputed_ctds
    ).solve()


# ============================================================================
# 4. EVOLUTION B: SYMBOLIC DYNAMICAL LAWS (ds, dw) & UNSOLVED OBSERVABLE O(s,w)
# ============================================================================

DS_VARS = ("w", "K", "P", "M", "u", "cs", "I")
DW_VARS = ("K", "M", "I", "w", "avgK", "avgM")
OBS_VARS = (
    "E_mean", "E_min", "U_min", "U_mean", "W_ent", "W_top",
    "S_mag", "S_vel", "S_flip", "Q_ea", "W_drift", "E_slope", "K_std"
)
CONSTS_B = (0.0, 0.25, 0.5, 1.0, 2.0)
UNARY_B = ("sqrt", "sq", "tanh", "abs")
BINARY_B = ("+", "-", "*", "sdiv", "max", "min")


@dataclass
class DynGenomeB:
    ds_ast: ASTNode
    dw_ast: ASTNode
    obs_ast: ASTNode
    dt: float       # 0.08, 0.14, 0.22, 0.32
    beta_w: float   # 0.5, 1.5, 3.0, 5.0
    mom: float      # 0.0, 0.25, 0.5, 0.72
    damp: float     # -0.15, 0.0, 0.08, 0.20 (neg=polarize, pos=damp)
    w_decay: float  # 0.0, 0.02, 0.08

    def summary(self) -> str:
        return (
            f"ds = {ast_to_str(self.ds_ast)} | "
            f"dw = {ast_to_str(self.dw_ast)} | "
            f"O = {ast_to_str(self.obs_ast)} | "
            f"(dt={self.dt}, beta={self.beta_w}, mom={self.mom}, damp={self.damp}, wd={self.w_decay})"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ds_formula": ast_to_str(self.ds_ast),
            "dw_formula": ast_to_str(self.dw_ast),
            "obs_formula": ast_to_str(self.obs_ast),
            "ast_size_dyn": ast_size(self.ds_ast) + ast_size(self.dw_ast),
            "ast_size_obs": ast_size(self.obs_ast),
            "dt": self.dt,
            "beta_w": self.beta_w,
            "mom": self.mom,
            "damp": self.damp,
            "w_decay": self.w_decay,
        }


def canonical_ctds_genome() -> DynGenomeB:
    # ds = w * K * P, dw = K^2 - avgK, O = E_mean
    ds = ASTNode("*", None, (ASTNode("*", None, (ASTNode("var", "w"), ASTNode("var", "K"))), ASTNode("var", "P")))
    dw = ASTNode("-", None, (ASTNode("sq", None, (ASTNode("var", "K"),)), ASTNode("var", "avgK")))
    obs = ASTNode("var", "E_mean")
    return DynGenomeB(ds, dw, obs, dt=0.14, beta_w=2.5, mom=0.0, damp=0.0, w_decay=0.0)


def canonical_mwu_genome() -> DynGenomeB:
    # ds = w * M * P, dw = I - avgM, O = U_min
    ds = ASTNode("*", None, (ASTNode("*", None, (ASTNode("var", "w"), ASTNode("var", "M"))), ASTNode("var", "P")))
    dw = ASTNode("-", None, (ASTNode("var", "I"), ASTNode("var", "avgM")))
    obs = ASTNode("var", "U_min")
    return DynGenomeB(ds, dw, obs, dt=0.22, beta_w=1.5, mom=0.0, damp=0.0, w_decay=0.02)


def random_genome_b(rng: random.Random, fixed_dyn: Optional[DynGenomeB] = None) -> DynGenomeB:
    if fixed_dyn is not None:
        return DynGenomeB(
            ds_ast=fixed_dyn.ds_ast,
            dw_ast=fixed_dyn.dw_ast,
            obs_ast=random_ast(OBS_VARS, CONSTS_B, UNARY_B, BINARY_B, max_depth=3, rng=rng),
            dt=fixed_dyn.dt,
            beta_w=fixed_dyn.beta_w,
            mom=fixed_dyn.mom,
            damp=fixed_dyn.damp,
            w_decay=fixed_dyn.w_decay,
        )
    return DynGenomeB(
        ds_ast=random_ast(DS_VARS, CONSTS_B, UNARY_B, BINARY_B, max_depth=3, rng=rng),
        dw_ast=random_ast(DW_VARS, CONSTS_B, UNARY_B, BINARY_B, max_depth=2, rng=rng),
        obs_ast=random_ast(OBS_VARS, CONSTS_B, UNARY_B, BINARY_B, max_depth=3, rng=rng),
        dt=rng.choice([0.08, 0.14, 0.22, 0.32]),
        beta_w=rng.choice([0.5, 1.5, 3.0, 5.0]),
        mom=rng.choice([0.0, 0.25, 0.5, 0.72]),
        damp=rng.choice([-0.15, 0.0, 0.08, 0.20]),
        w_decay=rng.choice([0.0, 0.02, 0.08]),
    )


def crossover_genome_b(
    a: DynGenomeB, b: DynGenomeB, rng: random.Random, evolve_dyn: bool = True, evolve_obs: bool = True
) -> DynGenomeB:
    ds = crossover_ast(a.ds_ast, b.ds_ast, 3, 10, rng) if evolve_dyn else a.ds_ast
    dw = crossover_ast(a.dw_ast, b.dw_ast, 2, 7, rng) if evolve_dyn else a.dw_ast
    obs = crossover_ast(a.obs_ast, b.obs_ast, 3, 10, rng) if evolve_obs else a.obs_ast
    return DynGenomeB(
        ds_ast=ds,
        dw_ast=dw,
        obs_ast=obs,
        dt=(a.dt if rng.random() < 0.5 else b.dt) if evolve_dyn else a.dt,
        beta_w=(a.beta_w if rng.random() < 0.5 else b.beta_w) if evolve_dyn else a.beta_w,
        mom=(a.mom if rng.random() < 0.5 else b.mom) if evolve_dyn else a.mom,
        damp=(a.damp if rng.random() < 0.5 else b.damp) if evolve_dyn else a.damp,
        w_decay=(a.w_decay if rng.random() < 0.5 else b.w_decay) if evolve_dyn else a.w_decay,
    )


def mutate_genome_b(
    g: DynGenomeB, rng: random.Random, evolve_dyn: bool = True, evolve_obs: bool = True
) -> DynGenomeB:
    g = copy.deepcopy(g)
    if evolve_dyn:
        if rng.random() < 0.60:
            g.ds_ast = mutate_ast(g.ds_ast, DS_VARS, CONSTS_B, UNARY_B, BINARY_B, 3, 10, rng)
        if rng.random() < 0.50:
            g.dw_ast = mutate_ast(g.dw_ast, DW_VARS, CONSTS_B, UNARY_B, BINARY_B, 2, 7, rng)
        if rng.random() < 0.20:
            g.dt = rng.choice([0.08, 0.14, 0.22, 0.32])
        if rng.random() < 0.20:
            g.beta_w = rng.choice([0.5, 1.5, 3.0, 5.0])
        if rng.random() < 0.20:
            g.mom = rng.choice([0.0, 0.25, 0.5, 0.72])
        if rng.random() < 0.20:
            g.damp = rng.choice([-0.15, 0.0, 0.08, 0.20])
        if rng.random() < 0.15:
            g.w_decay = rng.choice([0.0, 0.02, 0.08])
    if evolve_obs:
        if rng.random() < 0.70:
            g.obs_ast = mutate_ast(g.obs_ast, OBS_VARS, CONSTS_B, UNARY_B, BINARY_B, 3, 10, rng)
    return g


def compile_3sat_flat(clauses: Sequence[Clause]) -> List[Tuple[int, float, int, float, int, float]]:
    out = []
    for c in clauses:
        assert len(c) == 3
        out.append((
            abs(c[0]) - 1, 1.0 if c[0] > 0 else -1.0,
            abs(c[1]) - 1, 1.0 if c[1] > 0 else -1.0,
            abs(c[2]) - 1, 1.0 if c[2] > 0 else -1.0,
        ))
    return out


def run_evolved_dynamics(
    n_vars: int,
    flat_clauses: Sequence[Tuple[int, float, int, float, int, float]],
    orig_clauses: Sequence[Clause],
    genome: DynGenomeB,
    steps: int = 120,
    seed: int = 42,
    compiled_fns: Optional[Tuple[Callable, Callable, Callable]] = None,
) -> Tuple[bool, int, Dict[str, float], float]:
    """
    Execute evolved continuous dynamical system on a 3-SAT instance.
    Returns (solved, steps_used, obs_dict, obs_score).
    Every reported SAT solution is strictly verified on orig_clauses!
    """
    if compiled_fns is None:
        ds_fn = compile_ast(genome.ds_ast, DS_VARS)
        dw_fn = compile_ast(genome.dw_ast, DW_VARS)
        obs_fn = compile_ast(genome.obs_ast, OBS_VARS)
    else:
        ds_fn, dw_fn, obs_fn = compiled_fns

    m = len(flat_clauses)
    rng = random.Random(seed)
    s = [rng.uniform(-0.85, 0.85) for _ in range(n_vars)]
    vel = [0.0] * n_vars
    log_w = [0.0] * m
    w = [1.0] * m

    dt = genome.dt
    beta_w = genome.beta_w
    mom = genome.mom
    damp = genome.damp
    w_decay = genome.w_decay

    half = steps // 2
    q3 = (3 * steps) // 4
    # Trajectory stats over second half
    e_sum = 0.0
    e_min = 1e9
    e_mid_sum = 0.0
    e_late_sum = 0.0
    u_sum = 0.0
    u_min = 1e9
    s_mag_sum = 0.0
    s_vel_sum = 0.0
    s_flip_sum = 0.0
    s_mean_acc = [0.0] * n_vars
    w_half = None
    cnt_half = 0
    cnt_mid = 0
    cnt_late = 0
    last_ks = [0.0] * m

    for step in range(steps):
        ds = [0.0] * n_vars
        ks = [0.0] * m
        ms = [0.0] * m
        is_v = [0.0] * m
        unsat_cnt = 0
        k_sum = 0.0
        m_sum = 0.0

        for idx, (v0, c0, v1, c1, v2, c2) in enumerate(flat_clauses):
            cs0 = c0 * s[v0]
            cs1 = c1 * s[v1]
            cs2 = c2 * s[v2]
            u0 = 0.5 * (1.0 - cs0)
            u1 = 0.5 * (1.0 - cs1)
            u2 = 0.5 * (1.0 - cs2)
            km = u0 * u1 * u2
            mm = u0 if u0 < u1 else u1
            if u2 < mm:
                mm = u2
            iv = 1.0 if mm >= 0.5 else 0.0
            if iv > 0.5:
                unsat_cnt += 1
            ks[idx] = km
            ms[idx] = mm
            is_v[idx] = iv
            k_sum += km
            m_sum += mm

            wm = w[idx]
            p0 = u1 * u2
            p1 = u0 * u2
            p2 = u0 * u1
            f0 = ds_fn(wm, km, p0, mm, u0, cs0, iv)
            f1 = ds_fn(wm, km, p1, mm, u1, cs1, iv)
            f2 = ds_fn(wm, km, p2, mm, u2, cs2, iv)
            # Clamp individual forces to avoid overflow
            if f0 > 30.0: f0 = 30.0
            elif f0 < -30.0: f0 = -30.0
            if f1 > 30.0: f1 = 30.0
            elif f1 < -30.0: f1 = -30.0
            if f2 > 30.0: f2 = 30.0
            elif f2 < -30.0: f2 = -30.0
            ds[v0] += c0 * f0
            ds[v1] += c1 * f1
            ds[v2] += c2 * f2

        if unsat_cnt == 0:
            model = [0] + [1 if x > 0.0 else 0 for x in s]
            if verify_model(orig_clauses, model):
                return True, step + 1, {}, -1e9

        avg_k = k_sum / m
        avg_m = m_sum / m
        u_frac = unsat_cnt / m
        if avg_k < e_min:
            e_min = avg_k
        if u_frac < u_min:
            u_min = u_frac
        last_ks = ks

        # Step spins
        max_ds = max((abs(x) for x in ds), default=0.0)
        if math.isnan(max_ds) or math.isinf(max_ds):
            max_ds = 1e6
        h = dt / (1.0 + 0.5 * max_ds)

        vel_step_acc = 0.0
        flip_step_acc = 0
        for i in range(n_vars):
            old_s = s[i]
            vi = mom * vel[i] + h * (ds[i] - damp * old_s)
            if vi > 1.5: vi = 1.5
            elif vi < -1.5: vi = -1.5
            vel[i] = vi
            ns = old_s + vi
            if ns > 1.0: ns = 1.0
            elif ns < -1.0: ns = -1.0
            s[i] = ns
            if step >= half:
                vel_step_acc += abs(ns - old_s)
                if (old_s > 0.0) != (ns > 0.0):
                    flip_step_acc += 1

        # Step clause weights
        mean_lw = 0.0
        for idx in range(m):
            dw_val = dw_fn(ks[idx], ms[idx], is_v[idx], w[idx], avg_k, avg_m)
            if dw_val > 20.0: dw_val = 20.0
            elif dw_val < -20.0: dw_val = -20.0
            lw = log_w[idx] + h * (beta_w * dw_val - w_decay * log_w[idx])
            if lw > 10.0: lw = 10.0
            elif lw < -10.0: lw = -10.0
            log_w[idx] = lw
            mean_lw += lw
        mean_lw /= m
        exps = [math.exp(lw - mean_lw) for lw in log_w]
        inv_s = m / (sum(exps) + 1e-12)
        w = [e * inv_s for e in exps]

        if step == half:
            w_half = list(w)

        if step >= half:
            cnt_half += 1
            e_sum += avg_k
            u_sum += u_frac
            s_mag_sum += sum(abs(x) for x in s) / n_vars
            s_vel_sum += vel_step_acc / n_vars
            s_flip_sum += flip_step_acc / n_vars
            for i in range(n_vars):
                s_mean_acc[i] += s[i]
            if step < q3:
                e_mid_sum += avg_k
                cnt_mid += 1
            else:
                e_late_sum += avg_k
                cnt_late += 1

    # Compute normalized trajectory observables
    inv_h = 1.0 / max(1, cnt_half)
    e_mean = e_sum * inv_h
    u_mean = u_sum * inv_h
    s_mag = s_mag_sum * inv_h
    s_vel = s_vel_sum * inv_h
    s_flip = s_flip_sum * inv_h
    q_ea = sum((x * inv_h) ** 2 for x in s_mean_acc) / n_vars

    # Weight entropy & top-10% share
    w_probs = [wi / m for wi in w]
    w_ent = -sum(p * math.log(p + 1e-15) for p in w_probs) / math.log(max(2, m))
    w_sorted = sorted(w_probs, reverse=True)
    top_k = max(1, m // 10)
    w_top = sum(w_sorted[:top_k])

    if w_half is not None:
        w_drift = sum(abs(w[i] - w_half[i]) for i in range(m)) / (2.0 * m)
    else:
        w_drift = 0.0

    e_mid = e_mid_sum / max(1, cnt_mid)
    e_late = e_late_sum / max(1, cnt_late)
    e_slope = (e_late - e_mid) / (e_mid + 1e-4)

    mean_lk = sum(last_ks) / m
    k_std = math.sqrt(sum((x - mean_lk) ** 2 for x in last_ks) / m)

    obs = {
        "E_mean": e_mean,
        "E_min": e_min,
        "U_min": u_min,
        "U_mean": u_mean,
        "W_ent": w_ent,
        "W_top": w_top,
        "S_mag": s_mag,
        "S_vel": s_vel,
        "S_flip": s_flip,
        "Q_ea": q_ea,
        "W_drift": w_drift,
        "E_slope": e_slope,
        "K_std": k_std,
    }
    score = _clamp(obs_fn(*(obs[k] for k in OBS_VARS)))
    return False, steps, obs, score


def compute_roc_auc(unsat_scores: Sequence[float], sat_scores: Sequence[float]) -> float:
    """ROC-AUC for predicting UNSAT (higher score = more likely UNSAT)."""
    if not unsat_scores or not sat_scores:
        return 0.5
    wins = 0.0
    for u in unsat_scores:
        for s in sat_scores:
            if u > s:
                wins += 1.0
            elif u == s:
                wins += 0.5
    return wins / (len(unsat_scores) * len(sat_scores))


def permutation_pvalue_auc(
    unsat_scores: Sequence[float], sat_scores: Sequence[float], n_perm: int = 3000, seed: int = 123
) -> Tuple[float, float]:
    """Exact two-sided permutation test for H0: AUC = 0.50."""
    obs_auc = compute_roc_auc(unsat_scores, sat_scores)
    if not unsat_scores or not sat_scores:
        return obs_auc, 1.0
    all_s = list(unsat_scores) + list(sat_scores)
    n_u = len(unsat_scores)
    rng = random.Random(seed)
    obs_dev = abs(obs_auc - 0.5)
    extreme = 0
    for _ in range(n_perm):
        rng.shuffle(all_s)
        auc_p = compute_roc_auc(all_s[:n_u], all_s[n_u:])
        if abs(auc_p - 0.5) >= obs_dev - 1e-12:
            extreme += 1
    p_val = (extreme + 1) / (n_perm + 1)
    return obs_auc, p_val


# ============================================================================
# 5. PARALLEL EVALUATION WORKERS & SCALING REGRESSION
# ============================================================================

_G_TRAIN_A = None
_G_SOUND_A = None
_G_BASE_REF_A = None
_G_CTDS_CACHE_A = None


def _init_worker_a(train_insts, sound_insts, base_refs, ctds_cache):
    global _G_TRAIN_A, _G_SOUND_A, _G_BASE_REF_A, _G_CTDS_CACHE_A
    _G_TRAIN_A = train_insts
    _G_SOUND_A = sound_insts
    _G_BASE_REF_A = base_refs
    _G_CTDS_CACHE_A = ctds_cache


def _eval_genome_a_worker(genome: RuleGenomeA) -> Tuple[float, Dict[str, Any]]:
    # 1. Soundness gate first!
    for name, nv, cls in _G_SOUND_A:
        r = solve_a(nv, cls, genome, max_conflicts=3000, timeout_sec=1.5, precomputed_ctds=_G_CTDS_CACHE_A[name])
        if r.status == "UNSAT":
            return 1e9, {"sound": False, "failed_on": name}
        if r.status == "SAT" and not verify_model(cls, r.model):
            return 1e9, {"sound": False, "failed_on": name}

    # 2. Train UNSAT benchmark evaluation
    total_cost = 0.0
    total_conf = 0
    total_dec = 0
    total_prop = 0
    timeouts = 0
    per_inst = {}
    for name, nv, cls in _G_TRAIN_A:
        r = solve_a(nv, cls, genome, max_conflicts=4000, timeout_sec=2.0, precomputed_ctds=_G_CTDS_CACHE_A[name])
        b_conf, b_dec, b_prop = _G_BASE_REF_A[name]
        if r.status == "SAT":
            # Should never happen on UNSAT train set!
            return 1e9, {"sound": False, "failed_on": name}
        if r.status == "TIMEOUT":
            timeouts += 1
            total_cost += 6.0
        else:
            ref_cd = max(1.0, b_conf + 0.5 * b_dec)
            cur_cd = r.conflicts + 0.5 * r.decisions
            # Primary: proof-tree size (conflicts + 0.5*decisions); tiny 0.08 regularization on propagations
            total_cost += 0.92 * math.log(1.0 + cur_cd / ref_cd) + 0.08 * math.log(1.0 + r.propagations / max(1.0, b_prop))
        total_conf += r.conflicts
        total_dec += r.decisions
        total_prop += r.propagations
        per_inst[name] = (r.conflicts, r.decisions, r.propagations)

    avg_cost = total_cost / len(_G_TRAIN_A)
    # Parsimony penalty favoring short, human-readable ASTs
    parsimony = 0.015 * ast_size(genome.branch_ast)
    fitness = avg_cost + parsimony
    return fitness, {
        "sound": True,
        "avg_cost": avg_cost,
        "parsimony": parsimony,
        "total_conf": total_conf,
        "total_dec": total_dec,
        "total_prop": total_prop,
        "timeouts": timeouts,
        "per_inst": per_inst,
    }


_G_TRAIN_B_SAT = None
_G_TRAIN_B_UNSAT = None


def _init_worker_b(sat_insts, unsat_insts):
    global _G_TRAIN_B_SAT, _G_TRAIN_B_UNSAT
    _G_TRAIN_B_SAT = sat_insts
    _G_TRAIN_B_UNSAT = unsat_insts


def _eval_genome_b1_worker(args: Tuple[DynGenomeB, int]) -> Tuple[float, Dict[str, Any]]:
    """Evolution B1: Maximize solved fraction on critical SAT under tight step budget."""
    genome, steps = args
    fns = (
        compile_ast(genome.ds_ast, DS_VARS),
        compile_ast(genome.dw_ast, DW_VARS),
        compile_ast(genome.obs_ast, OBS_VARS),
    )
    solved = 0
    step_sum = 0
    u_min_sum = 0.0
    for idx, (nv, flat, orig) in enumerate(_G_TRAIN_B_SAT):
        ok, used, obs, _ = run_evolved_dynamics(nv, flat, orig, genome, steps=steps, seed=100 + idx, compiled_fns=fns)
        if ok:
            solved += 1
            step_sum += used
        else:
            step_sum += steps
            u_min_sum += obs["U_min"]
    n_tot = len(_G_TRAIN_B_SAT)
    solve_rate = solved / n_tot
    avg_umin = u_min_sum / max(1, n_tot - solved) if solved < n_tot else 0.0
    speed_bonus = 0.05 * (1.0 - step_sum / (n_tot * steps))
    parsimony = 0.004 * (ast_size(genome.ds_ast) + ast_size(genome.dw_ast))
    # Maximize score (we return negative for minimization or positive for maximization; use maximization!)
    fitness = solve_rate + speed_bonus - 0.15 * avg_umin - parsimony
    return fitness, {"solved": solved, "total": n_tot, "solve_rate": solve_rate, "avg_steps": step_sum / n_tot}


def _eval_genome_b2_worker(args: Tuple[DynGenomeB, int]) -> Tuple[float, Dict[str, Any]]:
    """Evolution B2: Maximize ROC-AUC strictly on UNSOLVED SAT vs UNSAT."""
    genome, steps = args
    fns = (
        compile_ast(genome.ds_ast, DS_VARS),
        compile_ast(genome.dw_ast, DW_VARS),
        compile_ast(genome.obs_ast, OBS_VARS),
    )
    sat_unsolved_scores: List[float] = []
    sat_solved = 0
    for idx, (nv, flat, orig) in enumerate(_G_TRAIN_B_SAT):
        ok, _, _, sc = run_evolved_dynamics(nv, flat, orig, genome, steps=steps, seed=200 + idx, compiled_fns=fns)
        if ok:
            sat_solved += 1
        else:
            sat_unsolved_scores.append(sc)

    unsat_scores: List[float] = []
    for idx, (nv, flat, orig) in enumerate(_G_TRAIN_B_UNSAT):
        ok, _, _, sc = run_evolved_dynamics(nv, flat, orig, genome, steps=steps, seed=500 + idx, compiled_fns=fns)
        if ok:
            # Impossible on UNSAT (verified!)
            return -1e9, {"error": "unsat_solved"}
        unsat_scores.append(sc)

    if len(sat_unsolved_scores) < 10:
        return -1.0, {"auc": 0.5, "n_unsolved_sat": len(sat_unsolved_scores), "sat_solved": sat_solved}

    auc = compute_roc_auc(unsat_scores, sat_unsolved_scores)
    # Check variance to reject constant degenerate observables
    if len(set(round(x, 6) for x in unsat_scores + sat_unsolved_scores)) <= 2:
        return 0.0, {"auc": 0.5, "n_unsolved_sat": len(sat_unsolved_scores), "sat_solved": sat_solved}
    parsimony = 0.005 * ast_size(genome.obs_ast) + 0.002 * (ast_size(genome.ds_ast) + ast_size(genome.dw_ast))
    fitness = auc - parsimony
    return fitness, {
        "auc": auc,
        "n_unsolved_sat": len(sat_unsolved_scores),
        "n_unsat": len(unsat_scores),
        "sat_solved": sat_solved,
    }


def fit_beta_scaling(ns: Sequence[int], vals: Sequence[float]) -> Dict[str, float]:
    """Fit log2(val) = beta * n + c via OLS, returning beta, se_beta, c, r2."""
    xs = [float(x) for x in ns]
    ys = [math.log2(max(1.0, v)) for v in vals]
    k = len(xs)
    mx = sum(xs) / k
    my = sum(ys) / k
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    beta = sxy / sxx if sxx > 0 else 0.0
    c = my - beta * mx
    ss_res = sum((y - (beta * x + c)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - (ss_res / syy) if syy > 1e-12 else 1.0
    se_beta = math.sqrt((ss_res / max(1, k - 2)) / sxx) if k > 2 and sxx > 0 else 0.0
    return {"beta": beta, "se_beta": se_beta, "c": c, "r2": r2}


# ============================================================================
# 6. DATASET BUILDERS (STRICT TRAIN / TEST DISJOINTNESS)
# ============================================================================

def collect_random_instances(
    n: int, n_sat: int, n_unsat: int, seed_start: int, ratio: float = 4.267
) -> Tuple[List[Tuple[int, List[Clause]]], List[Tuple[int, List[Clause]]]]:
    sat_list: List[Tuple[int, List[Clause]]] = []
    unsat_list: List[Tuple[int, List[Clause]]] = []
    base = baseline_cdcl_genome()
    seed = seed_start
    while len(sat_list) < n_sat or len(unsat_list) < n_unsat:
        seed += 1
        nv, cls = generate_random_3sat(n, ratio=ratio, seed=seed)
        r = solve_a(nv, cls, base, max_conflicts=30000, timeout_sec=10.0)
        if r.status == "SAT" and len(sat_list) < n_sat:
            sat_list.append((seed, cls))
        elif r.status == "UNSAT" and len(unsat_list) < n_unsat:
            unsat_list.append((seed, cls))
    return sat_list, unsat_list


# ============================================================================
# 7. MAIN EXPERIMENT DRIVER
# ============================================================================

def run_evolution_a() -> Dict[str, Any]:
    print("=" * 84)
    print("EVOLUTION A: GENETIC DISCOVERY OF HYBRID INFERENCE / BRANCHING / ER RULES")
    print("=" * 84)
    t_start = time.perf_counter()

    # Build Train UNSAT set (seeds 1000..4999)
    train_insts: List[Tuple[str, int, List[Clause]]] = []
    for n, seed0 in [(25, 1100), (35, 1200), (45, 1300)]:
        _, unsats = collect_random_instances(n, 0, 3, seed0)
        for i, (sd, cls) in enumerate(unsats):
            train_insts.append((f"Rand_n{n}_tr{i}", n, cls))
    train_insts.append(("PHP_5", *generate_php(5)))
    train_insts.append(("Grotzsch_M4", *generate_graph_kcol_cnf(*generate_mycielski(4), 3)))
    train_insts.append(("Tseitin_14", *generate_tseitin(14, seed=1014, unsat=True)))

    # Build Train-time Soundness SAT Gate (seeds 9000..9999)
    sound_insts: List[Tuple[str, int, List[Clause]]] = []
    for n, seed0 in [(25, 9100), (35, 9200)]:
        sats, _ = collect_random_instances(n, 2, 0, seed0)
        for i, (sd, cls) in enumerate(sats):
            sound_insts.append((f"SAT_n{n}_{i}", n, cls))
    n4, e4 = generate_mycielski(4)
    sound_insts.append(("Grotzsch_M4-e_SAT", *generate_graph_kcol_cnf(n4, e4[:-1], 3)))
    sound_insts.append(("Tseitin_14_SAT", *generate_tseitin(14, seed=1014, unsat=False)))
    sound_insts.append(("PHP_3to3_SAT", *generate_php(3, 3)))

    # Precompute baseline CDCL reference and CTDS heat cache for train instances
    base_g = baseline_cdcl_genome()
    base_refs: Dict[str, Tuple[int, int, int]] = {}
    ctds_cache: Dict[str, Tuple[List[float], List[int]]] = {}
    print("\n[Train Set Baseline CDCL]:")
    base_tot_c = 0
    for name, nv, cls in train_insts:
        ctds_cache[name] = compute_ctds_var_heat(nv, cls)
        r = solve_a(nv, cls, base_g, max_conflicts=10000, timeout_sec=5.0)
        assert r.status == "UNSAT", f"Train instance {name} not UNSAT!"
        base_refs[name] = (r.conflicts, r.decisions, r.propagations)
        base_tot_c += r.conflicts
        print(f"  {name:<15} nv={nv:>2} m={len(cls):>3} | conf={r.conflicts:>4} dec={r.decisions:>4} prop={r.propagations:>6}")
    for name, nv, cls in sound_insts:
        ctds_cache[name] = compute_ctds_var_heat(nv, cls)
    print(f"  Total Train Baseline Conflicts: {base_tot_c}")

    # Re-create pool with worker globals for Evolution A
    n_workers = min(8, os.cpu_count() or 4)
    rng = random.Random(202601)
    POP_SIZE = 24
    N_GEN = 24

    pop: List[RuleGenomeA] = [baseline_cdcl_genome(), fl1_cdcl_genome()] + [
        random_genome_a(rng) for _ in range(POP_SIZE - 2)
    ]

    history = []
    hall_of_fame: List[Tuple[float, RuleGenomeA, Dict[str, Any]]] = []

    with mp.Pool(processes=n_workers, initializer=_init_worker_a, initargs=(train_insts, sound_insts, base_refs, ctds_cache)) as p_a:
        for gen in range(N_GEN):
            evals = p_a.map(_eval_genome_a_worker, pop)
            scored = sorted(zip(evals, pop), key=lambda x: x[0][0])
            best_fit, best_info = scored[0][0]
            best_g = scored[0][1]
            med_fit = scored[POP_SIZE // 2][0][0]
            history.append({
                "gen": gen,
                "best_fit": round(best_fit, 4),
                "med_fit": round(med_fit, 4),
                "best_conf": best_info.get("total_conf", -1),
                "best_formula": ast_to_str(best_g.branch_ast),
            })

            # Update structurally distinct Hall of Fame
            for (fit, info), g in scored[:6]:
                if not info.get("sound", False) or info.get("timeouts", 1) > 0:
                    continue
                sig = (ast_to_str(g.branch_ast), g.probe_mode, g.lookahead_top_k > 0, g.er_mode, g.phase_rule)
                exists = False
                for i_h, (hf, hg, _) in enumerate(hall_of_fame):
                    hsig = (ast_to_str(hg.branch_ast), hg.probe_mode, hg.lookahead_top_k > 0, hg.er_mode, hg.phase_rule)
                    if sig == hsig:
                        exists = True
                        if fit < hf:
                            hall_of_fame[i_h] = (fit, copy.deepcopy(g), info)
                        break
                if not exists:
                    hall_of_fame.append((fit, copy.deepcopy(g), info))
            hall_of_fame.sort(key=lambda x: x[0])
            hall_of_fame = hall_of_fame[:12]

            if gen % 4 == 0 or gen == N_GEN - 1:
                print(
                    f"  Gen {gen:>2}/{N_GEN-1}: best_fit={best_fit:.4f} (med={med_fit:.4f}) "
                    f"train_conf={best_info.get('total_conf')} | {best_g.summary()}"
                )

            # Next generation: elitism (3) + tournament(k=3) crossover + mutation
            next_pop = [copy.deepcopy(scored[i][1]) for i in range(3)]
            while len(next_pop) < POP_SIZE:
                def tourn():
                    cand = rng.sample(scored, 3)
                    return min(cand, key=lambda x: x[0][0])[1]
                p1, p2 = tourn(), tourn()
                child = crossover_genome_a(p1, p2, rng) if rng.random() < 0.75 else copy.deepcopy(p1)
                child = mutate_genome_a(child, rng)
                next_pop.append(child)
            pop = next_pop

    # Pick Top-3 genuinely distinct winners from Hall of Fame (different core mechanisms/formulas)
    top3: List[Tuple[str, float, RuleGenomeA, Dict[str, Any]]] = []
    used_keys: Set[Tuple] = set()
    for fit, g, info in hall_of_fame:
        key = (ast_to_str(g.branch_ast), g.probe_mode, g.lookahead_top_k, g.er_mode)
        if key in used_keys:
            continue
        used_keys.add(key)
        top3.append((f"EvoA_{len(top3)+1}", fit, g, info))
        if len(top3) == 3:
            break

    print("\n" + "-" * 84)
    print("TOP-3 EVOLVED RULES (EVOLUTION A):")
    for label, fit, g, info in top3:
        print(f"  {label} (train_fit={fit:.4f}, train_conf={info['total_conf']} vs base={base_tot_c}):")
        print(f"    {g.summary()}")

    # ========================================================================
    # STRICT BLIND HELD-OUT TEST SET (NEVER SEEN DURING EVOLUTION!)
    # ========================================================================
    print("\n" + "-" * 84)
    print("HELD-OUT BLIND TEST SET (UNSEEN SEEDS [50000..59999] + LARGER n)")
    print("-" * 84)

    test_rand_ns = [30, 45, 60, 75, 90]
    seeds_per_n = {30: 8, 45: 8, 60: 8, 75: 6, 90: 6}
    test_rand: Dict[int, List[Tuple[int, List[Clause]]]] = {}
    for n in test_rand_ns:
        _, unsats = collect_random_instances(n, 0, seeds_per_n[n], seed_start=50000 + n * 200)
        test_rand[n] = unsats

    test_struct = [
        ("PHP_6", *generate_php(6)),
        ("Mycielski_M5_3COL", *generate_graph_kcol_cnf(*generate_mycielski(5), 3)),
        ("Mycielski_M5_4COL", *generate_graph_kcol_cnf(*generate_mycielski(5), 4, with_amo=True, break_edge0_sym=True)),
        ("Tseitin_18", *generate_tseitin(18, seed=50018, unsat=True)),
    ]

    # Held-out Soundness SAT verification (15 unseen SAT instances!)
    heldout_sat: List[Tuple[str, int, List[Clause]]] = []
    for n, sd0 in [(30, 81000), (45, 82000), (60, 83000)]:
        sats, _ = collect_random_instances(n, 4, 0, sd0)
        for i, (sd, cls) in enumerate(sats):
            heldout_sat.append((f"UnseenSAT_n{n}_{i}", n, cls))
    heldout_sat.append(("Grotzsch_M4-e_SAT", *generate_graph_kcol_cnf(n4, e4[:-1], 3)))
    heldout_sat.append(("Tseitin_18_SAT", *generate_tseitin(18, seed=50018, unsat=False)))
    heldout_sat.append(("PHP_4to4_SAT", *generate_php(4, 4)))

    solvers_to_test = [
        ("CDCL_base", baseline_cdcl_genome()),
        ("CDCL+FL1", fl1_cdcl_genome()),
    ] + [(lbl, g) for lbl, _, g, _ in top3]

    # Verify 100% soundness on all 15 unseen SAT instances
    soundness_report = {}
    print("\n[Held-Out Soundness Check — 15 Unseen SAT Instances]:")
    for sname, sg in solvers_to_test:
        ok_cnt = 0
        fp_unsat = 0
        for iname, nv, cls in heldout_sat:
            r = solve_a(nv, cls, sg, max_conflicts=15000, timeout_sec=8.0)
            if r.status == "UNSAT":
                fp_unsat += 1
            elif r.status == "SAT":
                assert verify_model(cls, r.model)
                ok_cnt += 1
        soundness_report[sname] = {"verified_sat": ok_cnt, "false_unsat": fp_unsat, "total": len(heldout_sat)}
        print(f"  {sname:<12}: verified_SAT={ok_cnt}/{len(heldout_sat)}, false_UNSAT={fp_unsat}")

    # Evaluate on Held-Out Random 3-SAT UNSAT (n=30,45,60,75,90)
    rand_results: Dict[str, Dict[int, Dict[str, Any]]] = {sn: {} for sn, _ in solvers_to_test}
    scaling_fits: Dict[str, Dict[str, float]] = {}

    print("\n[Held-Out Random 3-SAT UNSAT Scaling (alpha = 4.267, Unseen Seeds)]:")
    header = f"{'Solver':<12} | " + " | ".join(f"n={n:>2} (conf/ms)" for n in test_rand_ns) + " | beta_conf (±SE)   R2"
    print(header)
    print("-" * len(header))

    for sname, sg in solvers_to_test:
        row_parts = []
        mean_confs = []
        mean_decs = []
        for n in test_rand_ns:
            confs, decs, props, times, p_units, p_bins = [], [], [], [], [], []
            timeouts = 0
            for sd, cls in test_rand[n]:
                r = solve_a(n, cls, sg, max_conflicts=25000, timeout_sec=12.0)
                assert r.status != "SAT", f"Soundness violation on UNSAT n={n} seed={sd}!"
                if r.status == "TIMEOUT":
                    timeouts += 1
                confs.append(r.conflicts)
                decs.append(r.decisions)
                props.append(r.propagations)
                times.append(r.elapsed_ms)
                p_units.append(r.probe_units)
                p_bins.append(r.probe_bins)
            mc = statistics.mean(confs)
            md = statistics.mean(decs)
            mp_v = statistics.mean(props)
            mt = statistics.mean(times)
            rand_results[sname][n] = {
                "mean_conf": mc,
                "median_conf": statistics.median(confs),
                "mean_dec": md,
                "mean_prop": mp_v,
                "mean_ms": mt,
                "mean_probe_units": statistics.mean(p_units),
                "mean_probe_bins": statistics.mean(p_bins),
                "timeouts": timeouts,
                "confs": confs,
            }
            mean_confs.append(mc)
            mean_decs.append(md)
            row_parts.append(f"{mc:>6.1f}/{mt:>5.1f}")
        # Fit beta on n=30..90 (also check n=45..90 where level-0 FL2 doesn't zero out n=30!)
        fit_all = fit_beta_scaling(test_rand_ns, mean_confs)
        fit_hi = fit_beta_scaling(test_rand_ns[1:], mean_confs[1:])
        fit_dec = fit_beta_scaling(test_rand_ns, mean_decs)
        scaling_fits[sname] = {
            "beta_all": fit_all["beta"],
            "se_all": fit_all["se_beta"],
            "r2_all": fit_all["r2"],
            "beta_45_90": fit_hi["beta"],
            "se_45_90": fit_hi["se_beta"],
            "r2_45_90": fit_hi["r2"],
            "beta_dec": fit_dec["beta"],
        }
        print(
            f"{sname:<12} | " + " | ".join(row_parts) +
            f" | {fit_all['beta']:.5f}±{fit_all['se_beta']:.5f} {fit_all['r2']:.3f}"
        )

    # Evaluate on Held-Out Structured UNSAT
    struct_results: Dict[str, Dict[str, Any]] = {sn: {} for sn, _ in solvers_to_test}
    print("\n[Held-Out Structured UNSAT Benchmarks]:")
    print(f"{'Solver':<12} | {'PHP_6 (c/ms)':>14} | {'M5_3COL (c/ms)':>15} | {'M5_4COL (c/ms)':>15} | {'Tseitin18 (c/ms)':>16}")
    print("-" * 84)
    for sname, sg in solvers_to_test:
        cells = []
        for iname, nv, cls in test_struct:
            r = solve_a(nv, cls, sg, max_conflicts=25000, timeout_sec=15.0)
            assert r.status != "SAT"
            struct_results[sname][iname] = {
                "status": r.status,
                "conflicts": r.conflicts,
                "decisions": r.decisions,
                "propagations": r.propagations,
                "elapsed_ms": r.elapsed_ms,
                "probe_units": r.probe_units,
                "probe_bins": r.probe_bins,
                "er_vars": r.er_vars,
            }
            tag = "TO" if r.status == "TIMEOUT" else f"{r.conflicts}/{r.elapsed_ms:.1f}"
            cells.append(tag)
        print(f"{sname:<12} | {cells[0]:>14} | {cells[1]:>15} | {cells[2]:>15} | {cells[3]:>16}")

    # Paired sign/permutation test on n=75 & n=90 conflicts vs CDCL_base
    base_75_90 = rand_results["CDCL_base"][75]["confs"] + rand_results["CDCL_base"][90]["confs"]
    paired_tests = {}
    for lbl, _, _, _ in top3:
        evo_75_90 = rand_results[lbl][75]["confs"] + rand_results[lbl][90]["confs"]
        diffs = [b - e for b, e in zip(base_75_90, evo_75_90)]
        obs_mean_diff = statistics.mean(diffs)
        rng_p = random.Random(777)
        ext = 0
        for _ in range(5000):
            s_diff = sum(d if rng_p.random() < 0.5 else -d for d in diffs) / len(diffs)
            if abs(s_diff) >= abs(obs_mean_diff) - 1e-12:
                ext += 1
        pval = (ext + 1) / 5001
        ratio = statistics.mean(evo_75_90) / max(1e-9, statistics.mean(base_75_90))
        paired_tests[lbl] = {
            "mean_conf_base_75_90": statistics.mean(base_75_90),
            "mean_conf_evo_75_90": statistics.mean(evo_75_90),
            "ratio_vs_base": ratio,
            "paired_perm_p": pval,
            "wins_of_12": sum(1 for d in diffs if d > 0),
        }
        print(
            f"  Paired test {lbl} vs CDCL_base on unseen n=75,90 (12 inst): "
            f"ratio={ratio:.3f}x, wins={paired_tests[lbl]['wins_of_12']}/12, p={pval:.4f}"
        )

    elapsed_a = time.perf_counter() - t_start
    print(f"\n[Evolution A finished in {elapsed_a:.1f}s]")

    return {
        "elapsed_sec": elapsed_a,
        "train_baseline_refs": base_refs,
        "history": history,
        "top3": [
            {"label": lbl, "train_fit": fit, "train_info": info, "genome": g.to_dict(), "summary": g.summary()}
            for lbl, fit, g, info in top3
        ],
        "soundness": soundness_report,
        "test_rand": rand_results,
        "scaling_fits": scaling_fits,
        "test_struct": struct_results,
        "paired_tests": paired_tests,
    }


def run_evolution_b() -> Dict[str, Any]:
    print("\n" + "=" * 84)
    print("EVOLUTION B: SYMBOLIC DYNAMICAL LAWS & UNSOLVED SAT/UNSAT INVARIANTS")
    print("=" * 84)
    t_start = time.perf_counter()

    # Build Train sets (n=25, 30, 35, alpha=4.267, seeds 2000..4999)
    train_sat_raw, train_unsat_raw = [], []
    for n, sd0 in [(25, 2100), (30, 2300), (35, 2500)]:
        sats, unsats = collect_random_instances(n, 12, 12, sd0)
        for sd, cls in sats:
            train_sat_raw.append((n, compile_3sat_flat(cls), cls))
        for sd, cls in unsats:
            train_unsat_raw.append((n, compile_3sat_flat(cls), cls))

    # Build COMPLETELY UNSEEN Held-out Test sets (n=30, 40, 50, alpha=4.267, seeds 60000..69999)
    test_sets: Dict[int, Dict[str, List[Tuple[int, List, List[Clause]]]]] = {}
    for n, n_each, sd0 in [(30, 25, 61000), (40, 25, 62000), (50, 25, 63000)]:
        sats, unsats = collect_random_instances(n, n_each, n_each, sd0)
        test_sets[n] = {
            "SAT": [(n, compile_3sat_flat(cls), cls) for _, cls in sats],
            "UNSAT": [(n, compile_3sat_flat(cls), cls) for _, cls in unsats],
        }
    # Extra unseen SAT at n=60 for Goal 1 scaling check
    sats60, _ = collect_random_instances(60, 20, 0, 64000)
    test_sat60 = [(60, compile_3sat_flat(cls), cls) for _, cls in sats60]

    n_workers = min(8, os.cpu_count() or 4)
    STEPS_B1 = 120
    STEPS_B2 = 100
    POP_SIZE = 24
    N_GEN = 20

    # --- SUB-EVOLUTION B1: Critical SAT Solver Dynamics ---
    print(f"\n[Evolution B1: Evolving (ds, dw) to maximize Critical SAT solve rate (steps={STEPS_B1})]")
    rng1 = random.Random(202602)
    pop1 = [canonical_ctds_genome(), canonical_mwu_genome()] + [random_genome_b(rng1) for _ in range(POP_SIZE - 2)]
    hist_b1 = []
    best_b1_fit = -1e9
    best_b1_g = None
    best_b1_info = None

    with mp.Pool(processes=n_workers, initializer=_init_worker_b, initargs=(train_sat_raw, train_unsat_raw)) as p_b:
        # Evaluate baselines on train first
        ctds_tr_b1 = _eval_genome_b1_worker_direct(canonical_ctds_genome(), STEPS_B1, train_sat_raw)
        mwu_tr_b1 = _eval_genome_b1_worker_direct(canonical_mwu_genome(), STEPS_B1, train_sat_raw)
        print(f"  Baseline Train SAT solve rate: CTDS={ctds_tr_b1['solved']}/{ctds_tr_b1['total']} ({100*ctds_tr_b1['solve_rate']:.1f}%), MWU={mwu_tr_b1['solved']}/{mwu_tr_b1['total']} ({100*mwu_tr_b1['solve_rate']:.1f}%)")

        for gen in range(N_GEN):
            evals = p_b.map(_eval_genome_b1_worker, [(g, STEPS_B1) for g in pop1])
            scored = sorted(zip(evals, pop1), key=lambda x: x[0][0], reverse=True)
            bf, bi = scored[0][0]
            bg = scored[0][1]
            if bf > best_b1_fit:
                best_b1_fit, best_b1_g, best_b1_info = bf, copy.deepcopy(bg), bi
            hist_b1.append({"gen": gen, "best_fit": round(bf, 4), "solve_rate": round(bi["solve_rate"], 4)})
            if gen % 4 == 0 or gen == N_GEN - 1:
                print(
                    f"  B1 Gen {gen:>2}/{N_GEN-1}: fit={bf:.4f} solved={bi['solved']}/{bi['total']} "
                    f"({100*bi['solve_rate']:.1f}%) | ds={ast_to_str(bg.ds_ast)} | dw={ast_to_str(bg.dw_ast)} "
                    f"(dt={bg.dt},b={bg.beta_w},m={bg.mom},d={bg.damp})"
                )
            next_pop = [copy.deepcopy(scored[i][1]) for i in range(3)]
            while len(next_pop) < POP_SIZE:
                p1 = max(rng1.sample(scored, 3), key=lambda x: x[0][0])[1]
                p2 = max(rng1.sample(scored, 3), key=lambda x: x[0][0])[1]
                ch = crossover_genome_b(p1, p2, rng1, evolve_dyn=True, evolve_obs=False) if rng1.random() < 0.75 else copy.deepcopy(p1)
                ch = mutate_genome_b(ch, rng1, evolve_dyn=True, evolve_obs=False)
                next_pop.append(ch)
            pop1 = next_pop

        # --- SUB-EVOLUTION B2a: Pure Observable O(s,w) on fixed Canonical CTDS ---
        print(f"\n[Evolution B2a: Evolving Observable O(s,w) on fixed Canonical CTDS (steps={STEPS_B2})]")
        ctds_fixed = canonical_ctds_genome()
        rng2a = random.Random(202603)
        pop2a = [copy.deepcopy(ctds_fixed)] + [random_genome_b(rng2a, fixed_dyn=ctds_fixed) for _ in range(POP_SIZE - 1)]
        best_b2a_fit, best_b2a_g, best_b2a_info = -1e9, None, None
        hist_b2a = []

        for gen in range(N_GEN):
            evals = p_b.map(_eval_genome_b2_worker, [(g, STEPS_B2) for g in pop2a])
            scored = sorted(zip(evals, pop2a), key=lambda x: x[0][0], reverse=True)
            bf, bi = scored[0][0]
            bg = scored[0][1]
            if bf > best_b2a_fit:
                best_b2a_fit, best_b2a_g, best_b2a_info = bf, copy.deepcopy(bg), bi
            hist_b2a.append({"gen": gen, "best_fit": round(bf, 4), "train_auc": round(bi["auc"], 4)})
            if gen % 4 == 0 or gen == N_GEN - 1:
                print(
                    f"  B2a Gen {gen:>2}/{N_GEN-1}: fit={bf:.4f} train_AUC={bi['auc']:.4f} "
                    f"(unsolved_SAT={bi['n_unsolved_sat']}) | O={ast_to_str(bg.obs_ast)}"
                )
            next_pop = [copy.deepcopy(scored[i][1]) for i in range(3)]
            while len(next_pop) < POP_SIZE:
                p1 = max(rng2a.sample(scored, 3), key=lambda x: x[0][0])[1]
                p2 = max(rng2a.sample(scored, 3), key=lambda x: x[0][0])[1]
                ch = crossover_genome_b(p1, p2, rng2a, evolve_dyn=False, evolve_obs=True) if rng2a.random() < 0.75 else copy.deepcopy(p1)
                ch = mutate_genome_b(ch, rng2a, evolve_dyn=False, evolve_obs=True)
                next_pop.append(ch)
            pop2a = next_pop

        # --- SUB-EVOLUTION B2b: Joint Evolution of (ds, dw, O) for Unsolved SAT vs UNSAT AUC ---
        print(f"\n[Evolution B2b: Jointly Evolving (ds, dw, O) for Unsolved SAT vs UNSAT AUC (steps={STEPS_B2})]")
        rng2b = random.Random(202604)
        pop2b = [canonical_ctds_genome(), copy.deepcopy(best_b1_g)] + [random_genome_b(rng2b) for _ in range(POP_SIZE - 2)]
        best_b2b_fit, best_b2b_g, best_b2b_info = -1e9, None, None
        hist_b2b = []

        for gen in range(N_GEN):
            evals = p_b.map(_eval_genome_b2_worker, [(g, STEPS_B2) for g in pop2b])
            scored = sorted(zip(evals, pop2b), key=lambda x: x[0][0], reverse=True)
            bf, bi = scored[0][0]
            bg = scored[0][1]
            if bf > best_b2b_fit:
                best_b2b_fit, best_b2b_g, best_b2b_info = bf, copy.deepcopy(bg), bi
            hist_b2b.append({"gen": gen, "best_fit": round(bf, 4), "train_auc": round(bi["auc"], 4)})
            if gen % 4 == 0 or gen == N_GEN - 1:
                print(
                    f"  B2b Gen {gen:>2}/{N_GEN-1}: fit={bf:.4f} train_AUC={bi['auc']:.4f} "
                    f"(unsolved_SAT={bi['n_unsolved_sat']}, solved_SAT={bi['sat_solved']}) | "
                    f"O={ast_to_str(bg.obs_ast)} | ds={ast_to_str(bg.ds_ast)}"
                )
            next_pop = [copy.deepcopy(scored[i][1]) for i in range(3)]
            while len(next_pop) < POP_SIZE:
                p1 = max(rng2b.sample(scored, 3), key=lambda x: x[0][0])[1]
                p2 = max(rng2b.sample(scored, 3), key=lambda x: x[0][0])[1]
                ch = crossover_genome_b(p1, p2, rng2b, evolve_dyn=True, evolve_obs=True) if rng2b.random() < 0.75 else copy.deepcopy(p1)
                ch = mutate_genome_b(ch, rng2b, evolve_dyn=True, evolve_obs=True)
                next_pop.append(ch)
            pop2b = next_pop

    # ========================================================================
    # STRICT BLIND HELD-OUT TEST FOR EVOLUTION B (UNSEEN n=30, 40, 50, 60!)
    # ========================================================================
    print("\n" + "-" * 84)
    print("HELD-OUT BLIND TEST SET FOR EVOLUTION B1 (CRITICAL SAT SOLVE RATE)")
    print("-" * 84)
    b1_models = [
        ("CTDS_base", canonical_ctds_genome()),
        ("MWU_base", canonical_mwu_genome()),
        ("EvoB1_Dyn", best_b1_g),
    ]
    b1_test_results = {}
    print(f"{'Model':<12} | {'n=30 (25)':>11} | {'n=40 (25)':>11} | {'n=50 (25)':>11} | {'n=60 (20)':>11} | {'Total (95)':>11}")
    print("-" * 84)
    for mname, mg in b1_models:
        fns = (compile_ast(mg.ds_ast, DS_VARS), compile_ast(mg.dw_ast, DW_VARS), compile_ast(mg.obs_ast, OBS_VARS))
        res_m = {}
        tot_s, tot_n = 0, 0
        cells = []
        for n_sz, ds_list in [(30, test_sets[30]["SAT"]), (40, test_sets[40]["SAT"]), (50, test_sets[50]["SAT"]), (60, test_sat60)]:
            s_cnt = 0
            st_sum = 0
            for idx, (nv, flat, orig) in enumerate(ds_list):
                ok, used, _, _ = run_evolved_dynamics(nv, flat, orig, mg, steps=STEPS_B1, seed=700 + idx, compiled_fns=fns)
                if ok:
                    s_cnt += 1
                    st_sum += used
                else:
                    st_sum += STEPS_B1
            res_m[n_sz] = {"solved": s_cnt, "total": len(ds_list), "rate": s_cnt / len(ds_list), "avg_steps": st_sum / len(ds_list)}
            tot_s += s_cnt
            tot_n += len(ds_list)
            cells.append(f"{s_cnt:>2}/{len(ds_list)} ({100*s_cnt/len(ds_list):>4.0f}%)")
        res_m["total"] = {"solved": tot_s, "total": tot_n, "rate": tot_s / tot_n}
        b1_test_results[mname] = res_m
        print(f"{mname:<12} | {cells[0]:>11} | {cells[1]:>11} | {cells[2]:>11} | {cells[3]:>11} | {tot_s:>2}/{tot_n} ({100*tot_s/tot_n:>4.1f}%)")

    print("\n" + "-" * 84)
    print("HELD-OUT BLIND TEST SET FOR EVOLUTION B2 (UNSOLVED SAT vs UNSAT AUC)")
    print("-" * 84)
    b2_models = [
        ("CTDS_Emean", canonical_ctds_genome()),
        ("MWU_Umin", canonical_mwu_genome()),
        ("EvoB2a_Obs", best_b2a_g),
        ("EvoB2b_Jnt", best_b2b_g),
    ]
    b2_test_results = {}
    print(f"{'Model':<12} | {'Train AUC':>9} | {'n=30 AUC (uS)':>14} | {'n=40 AUC (uS)':>14} | {'n=50 AUC (uS)':>14} | {'Pooled AUC (p-val)':>20}")
    print("-" * 96)
    for mname, mg in b2_models:
        fns = (compile_ast(mg.ds_ast, DS_VARS), compile_ast(mg.dw_ast, DW_VARS), compile_ast(mg.obs_ast, OBS_VARS))
        # Train AUC
        tr_us, tr_ss = [], []
        for idx, (nv, flat, orig) in enumerate(train_sat_raw):
            ok, _, _, sc = run_evolved_dynamics(nv, flat, orig, mg, steps=STEPS_B2, seed=200 + idx, compiled_fns=fns)
            if not ok:
                tr_ss.append(sc)
        for idx, (nv, flat, orig) in enumerate(train_unsat_raw):
            ok, _, _, sc = run_evolved_dynamics(nv, flat, orig, mg, steps=STEPS_B2, seed=500 + idx, compiled_fns=fns)
            if not ok:
                tr_us.append(sc)
        tr_auc = compute_roc_auc(tr_us, tr_ss)

        # Held-out Test per n and pooled
        res_m = {"train_auc": tr_auc, "train_unsolved_sat": len(tr_ss), "per_n": {}}
        pool_us, pool_ss = [], []
        cells = []
        for n_sz in (30, 40, 50):
            us, ss = [], []
            sat_solved_n = 0
            for idx, (nv, flat, orig) in enumerate(test_sets[n_sz]["SAT"]):
                ok, _, _, sc = run_evolved_dynamics(nv, flat, orig, mg, steps=STEPS_B2, seed=900 + idx, compiled_fns=fns)
                if ok:
                    sat_solved_n += 1
                else:
                    ss.append(sc)
            for idx, (nv, flat, orig) in enumerate(test_sets[n_sz]["UNSAT"]):
                ok, _, _, sc = run_evolved_dynamics(nv, flat, orig, mg, steps=STEPS_B2, seed=1200 + idx, compiled_fns=fns)
                assert not ok, f"IMPOSSIBLE: UNSAT n={n_sz} solved!"
                us.append(sc)
            auc_n, p_n = permutation_pvalue_auc(us, ss, n_perm=2000, seed=n_sz)
            res_m["per_n"][n_sz] = {
                "auc": auc_n, "p_val": p_n, "n_unsolved_sat": len(ss),
                "n_solved_sat": sat_solved_n, "n_unsat": len(us)
            }
            pool_us.extend(us)
            pool_ss.extend(ss)
            cells.append(f"{auc_n:.3f} ({len(ss):>2})")
        pool_auc, pool_p = permutation_pvalue_auc(pool_us, pool_ss, n_perm=3000, seed=999)
        res_m["pooled"] = {
            "auc": pool_auc, "p_val": pool_p,
            "n_unsolved_sat": len(pool_ss), "n_unsat": len(pool_us),
        }
        b2_test_results[mname] = res_m
        print(
            f"{mname:<12} | {tr_auc:>9.4f} | {cells[0]:>14} | {cells[1]:>14} | {cells[2]:>14} | "
            f"{pool_auc:.4f} (p={pool_p:.4f})"
        )

    # Also diagnose SINGLE raw observables on Canonical CTDS over the unseen test set (diagnostic ablation!)
    print("\n[Diagnostic Ablation: Single Raw Observables on Canonical CTDS (Unseen Test n=30,40,50)]:")
    ctds_g = canonical_ctds_genome()
    ctds_fns = (compile_ast(ctds_g.ds_ast, DS_VARS), compile_ast(ctds_g.dw_ast, DW_VARS), compile_ast(ctds_g.obs_ast, OBS_VARS))
    raw_u: Dict[str, List[float]] = {k: [] for k in OBS_VARS}
    raw_s: Dict[str, List[float]] = {k: [] for k in OBS_VARS}
    for n_sz in (30, 40, 50):
        for idx, (nv, flat, orig) in enumerate(test_sets[n_sz]["SAT"]):
            ok, _, obs, _ = run_evolved_dynamics(nv, flat, orig, ctds_g, steps=STEPS_B2, seed=900 + idx, compiled_fns=ctds_fns)
            if not ok:
                for k in OBS_VARS:
                    raw_s[k].append(obs[k])
        for idx, (nv, flat, orig) in enumerate(test_sets[n_sz]["UNSAT"]):
            ok, _, obs, _ = run_evolved_dynamics(nv, flat, orig, ctds_g, steps=STEPS_B2, seed=1200 + idx, compiled_fns=ctds_fns)
            for k in OBS_VARS:
                raw_u[k].append(obs[k])
    raw_obs_aucs = {}
    for k in OBS_VARS:
        auc_k, p_k = permutation_pvalue_auc(raw_u[k], raw_s[k], n_perm=1500, seed=42)
        raw_obs_aucs[k] = {"auc": auc_k, "p_val": p_k}
        print(f"  {k:<10}: AUC={auc_k:.4f} (p={p_k:.4f})")

    elapsed_b = time.perf_counter() - t_start
    print(f"\n[Evolution B finished in {elapsed_b:.1f}s]")

    return {
        "elapsed_sec": elapsed_b,
        "b1_winner": {"genome": best_b1_g.to_dict(), "summary": best_b1_g.summary(), "train_info": best_b1_info},
        "b2a_winner": {"genome": best_b2a_g.to_dict(), "summary": best_b2a_g.summary(), "train_info": best_b2a_info},
        "b2b_winner": {"genome": best_b2b_g.to_dict(), "summary": best_b2b_g.summary(), "train_info": best_b2b_info},
        "hist_b1": hist_b1,
        "hist_b2a": hist_b2a,
        "hist_b2b": hist_b2b,
        "b1_test": b1_test_results,
        "b2_test": b2_test_results,
        "raw_obs_aucs": raw_obs_aucs,
    }


def _eval_genome_b1_worker_direct(genome: DynGenomeB, steps: int, sat_insts) -> Dict[str, Any]:
    fns = (compile_ast(genome.ds_ast, DS_VARS), compile_ast(genome.dw_ast, DW_VARS), compile_ast(genome.obs_ast, OBS_VARS))
    solved = 0
    for idx, (nv, flat, orig) in enumerate(sat_insts):
        ok, _, _, _ = run_evolved_dynamics(nv, flat, orig, genome, steps=steps, seed=100 + idx, compiled_fns=fns)
        if ok:
            solved += 1
    return {"solved": solved, "total": len(sat_insts), "solve_rate": solved / len(sat_insts)}


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    res_a = run_evolution_a()
    res_b = run_evolution_b()
    total_sec = time.perf_counter() - t0
    all_res = {
        "total_elapsed_sec": total_sec,
        "evolution_a": res_a,
        "evolution_b": res_b,
    }
    out_path = os.path.join(OUT_DIR, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nAll done in {total_sec:.1f}s. Saved results to {out_path}")


if __name__ == "__main__":
    main()
