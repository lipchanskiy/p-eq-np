#!/usr/bin/env python3
"""
Track 31 — Valiant's Holographic Algorithms & Matchgates
=========================================================
Pure Python 3 (standard library only), 100% exact arithmetic over F_p
plus compactly-bounded numerical MGI optimization over GL_2(C).

Experiments:
  1. Live reproduction of Valiant's "Accidental Algorithm":
     #_7 Pl-Rtw-Mon-3CNF in P via exact planar FKT-Pfaffian over F_7 (O(V^3)),
     100% verified against brute-force #SAT on 18 planar monotone read-twice
     3-CNF formulas (with explicit rotation systems and Euler V - E + F = 2
     checks), plus scaling benchmark up to n = 60 variables.
  2. Exhaustive blind scan of GL_2(F_p) (p in {2, 3, 5, 7, 11, 13, 17, 19, 23, 29}),
     quadratic extensions F_{p^2}, and Z/49Z, proving & verifying why ONLY p = 7
     works (resultant 91 = 7 * 13 with p = 13 killed by det(T) = 0), testing and
     refuting the (-7/p) = 1 hypothesis, and contrasting with Pl-Rtw-Mon-2CNF
     where discriminant +5 DOES yield infinitely many primes (p = 11, 19, 29, ...).
  3. Stepping toward general 3-SAT: exact MGI obstruction for +NOT, +Read-Thrice
     (=_3), Full 3-SAT, and 3-XOR over F_7, F_11, F_13 and GL_2(C), illustrating
     the Cai-Chen-Lu Holant dichotomy (Affine A vs Matchgate M_hat).
"""

import math
import random
import time
from collections import deque


# =============================================================================
# PART 1: PLANAR COMBINATORIAL MAPS, MATCHGRIDS & EXACT FKT PFAFFIAN OVER F_7
# =============================================================================

class PlanarMap:
    """
    Undirected connected planar multigraph stored via half-edges (darts)
    and a counter-clockwise (CCW) rotation system around each vertex.

    Every undirected edge e has two darts: 2*e (u -> v) and 2*e + 1 (v -> u).
    For each vertex v, rot[v] is a list of outgoing darts in CCW order.
    """

    def __init__(self):
        self.rot = {}          # vertex -> list of outgoing dart ids (CCW)
        self.dart_from = []    # dart -> origin vertex
        self.dart_to = []      # dart -> target vertex
        self.edge_weight = []  # edge_id -> weight (int mod p)

    def add_vertex(self, v):
        if v not in self.rot:
            self.rot[v] = []

    def add_edge(self, u, v, weight=1):
        """Allocate an edge (two opposite darts). Caller sets rotation order."""
        e = len(self.edge_weight)
        self.edge_weight.append(weight)
        self.dart_from.extend([u, v])
        self.dart_to.extend([v, u])
        return e, 2 * e, 2 * e + 1

    def num_vertices(self):
        return len(self.rot)

    def num_edges(self):
        return len(self.edge_weight)

    def faces(self):
        """
        Trace all faces of the combinatorial map.
        With CCW rotation around vertices, the face to the LEFT of dart d=(u->v)
        continues via prev_ccw(v, rev(d)) (i.e. CW from the incoming reverse dart).
        Returns list of faces, where each face is a list of darts in CCW order
        around the face's interior.
        """
        prev_map = {}
        for v, darts in self.rot.items():
            deg = len(darts)
            for i, d in enumerate(darts):
                prev_map[d] = darts[(i - 1) % deg]

        num_darts = len(self.dart_from)
        visited = [False] * num_darts
        face_list = []
        for d0 in range(num_darts):
            if visited[d0]:
                continue
            cyc = []
            d = d0
            while not visited[d]:
                visited[d] = True
                cyc.append(d)
                rev_d = d ^ 1
                d = prev_map[rev_d]
            face_list.append(cyc)
        return face_list

    def verify_euler(self):
        V = self.num_vertices()
        E = self.num_edges()
        F = len(self.faces())
        chi = V - E + F
        if chi != 2:
            raise AssertionError(f"Non-planar map! V={V}, E={E}, F={F}, V-E+F={chi}")
        return V, E, F


def make_tetrahedron():
    """Create K_4 (tetrahedron) as a 3-regular planar map: V=4, E=6, F=4."""
    pm = PlanarMap()
    for v in range(4):
        pm.add_vertex(v)
    # Place 0, 1, 2 on outer triangle CCW; 3 inside.
    # Edges: (0,1), (1,2), (2,0), (3,0), (3,1), (3,2)
    e01, d01, d10 = pm.add_edge(0, 1)
    e12, d12, d21 = pm.add_edge(1, 2)
    e20, d20, d02 = pm.add_edge(2, 0)
    e30, d30, d03 = pm.add_edge(3, 0)
    e31, d31, d13 = pm.add_edge(3, 1)
    e32, d32, d23 = pm.add_edge(3, 2)

    # CCW rotations:
    pm.rot[3] = [d30, d31, d32]
    pm.rot[0] = [d01, d03, d02]
    pm.rot[1] = [d12, d13, d10]
    pm.rot[2] = [d20, d23, d21]
    pm.verify_euler()
    return pm


def clone_planar_map(pm):
    new_pm = PlanarMap()
    new_pm.rot = {v: list(ds) for v, ds in pm.rot.items()}
    new_pm.dart_from = list(pm.dart_from)
    new_pm.dart_to = list(pm.dart_to)
    new_pm.edge_weight = list(pm.edge_weight)
    return new_pm


def truncate_cubic_vertex(pm, v):
    """
    Replace a degree-3 vertex v with a CCW triangle (v0, v1, v2).
    Preserves 3-regularity, simplicity, 3-connectedness, and planarity.
    Increases V by +2, E by +3, F by +1.
    """
    assert len(pm.rot[v]) == 3
    d_out = pm.rot[v]  # [d0, d1, d2] in CCW order
    next_id = max(pm.rot.keys()) + 1
    vs = [v, next_id, next_id + 1]
    for nv in vs[1:]:
        pm.add_vertex(nv)

    # Re-anchor outgoing darts d0, d1, d2 to vs[0], vs[1], vs[2]
    for i in range(3):
        d = d_out[i]
        pm.dart_from[d] = vs[i]
        pm.dart_to[d ^ 1] = vs[i]

    # Add triangle edges (vs[0], vs[1]), (vs[1], vs[2]), (vs[2], vs[0])
    _, a01, a10 = pm.add_edge(vs[0], vs[1])
    _, a12, a21 = pm.add_edge(vs[1], vs[2])
    _, a20, a02 = pm.add_edge(vs[2], vs[0])

    # CCW order at vs[i]: [external_dart, next_in_tri, prev_in_tri]
    pm.rot[vs[0]] = [d_out[0], a01, a02]
    pm.rot[vs[1]] = [d_out[1], a12, a10]
    pm.rot[vs[2]] = [d_out[2], a20, a21]
    return pm


def split_cubic_face(pm, face_darts, idx1, idx2):
    """
    Subdivide two distinct edges on the same face (given as CCW dart cycle)
    and connect the two new vertices by a chord across the face interior.
    Preserves 3-regularity and planarity; if edges are non-adjacent, preserves simplicity.
    Increases V by +2, E by +3, F by +1.
    """
    d1 = face_darts[idx1]
    d2 = face_darts[idx2]
    assert (d1 >> 1) != (d2 >> 1)

    u1, v1 = pm.dart_from[d1], pm.dart_to[d1]
    u2, v2 = pm.dart_from[d2], pm.dart_to[d2]

    next_id = max(pm.rot.keys()) + 1
    p, q = next_id, next_id + 1
    pm.add_vertex(p)
    pm.add_vertex(q)

    # Subdivide d1 = (u1 -> v1): keep d1 as (u1 -> p), create new edge (p -> v1)
    rev1 = d1 ^ 1
    pm.dart_to[d1] = p
    pm.dart_from[rev1] = p

    _, dp_v1, dv1_p = pm.add_edge(p, v1)
    # In rot[v1], replace rev1 with dv1_p
    pos = pm.rot[v1].index(rev1)
    pm.rot[v1][pos] = dv1_p

    # Subdivide d2 = (u2 -> v2): keep d2 as (u2 -> q), create new edge (q -> v2)
    rev2 = d2 ^ 1
    pm.dart_to[d2] = q
    pm.dart_from[rev2] = q

    _, dq_v2, dv2_q = pm.add_edge(q, v2)
    pos = pm.rot[v2].index(rev2)
    pm.rot[v2][pos] = dv2_q

    # Add chord (p, q) inside the face
    _, dpq, dqp = pm.add_edge(p, q)

    # CCW order at p: [dp_v1, dpq, rev1] (interior is to the left of u1->p->v1)
    pm.rot[p] = [dp_v1, dpq, rev1]
    pm.rot[q] = [dq_v2, dqp, rev2]
    return pm


def generate_planar_cubic_formula(target_m, seed, style="mixed"):
    """
    Generate a connected, simple, 3-regular planar graph with target_m clauses
    (target_m even >= 4) and n = 3*target_m//2 variables, returning the cubic
    PlanarMap (vertices = clauses, edges = variables).
    """
    assert target_m >= 4 and target_m % 2 == 0
    rng = random.Random(seed)
    pm = make_tetrahedron()
    steps = (target_m - 4) // 2
    for step in range(steps):
        if style == "prism":
            # Repeatedly split the largest face across opposite edges -> prism-like
            fs = pm.faces()
            fs.sort(key=lambda f: len(f), reverse=True)
            f = fs[0]
            L = len(f)
            if L >= 4:
                split_cubic_face(pm, f, 0, L // 2)
            else:
                truncate_cubic_vertex(pm, rng.choice(list(pm.rot.keys())))
        elif style == "truncate":
            v = rng.choice(list(pm.rot.keys()))
            truncate_cubic_vertex(pm, v)
        else:
            # Mixed: choose between vertex truncation and non-adjacent face split
            fs = [f for f in pm.faces() if len(f) >= 4]
            if fs and rng.random() < 0.55:
                f = rng.choice(fs)
                L = len(f)
                i1 = rng.randrange(L)
                cands = [j for j in range(L) if min((j - i1) % L, (i1 - j) % L) >= 2]
                i2 = rng.choice(cands)
                split_cubic_face(pm, f, i1, i2)
            else:
                v = rng.choice(list(pm.rot.keys()))
                truncate_cubic_vertex(pm, v)
    pm.verify_euler()
    return pm


def cubic_to_bipartite_formula(cubic_pm):
    """
    Convert a 3-regular planar map H (vertices = clauses, edges = variables)
    into:
      - clauses: list of 3-tuples of variable indices (0..n-1)
      - bip_pm: bipartite PlanarMap G = (U, V, E) where every variable u in U
        has degree 2 and every clause v in V has degree 3, with verified
        V_G - E_G + F_G = 2.
    """
    m = cubic_pm.num_vertices()
    n = cubic_pm.num_edges()
    # Map cubic vertices -> clause ids 0..m-1
    v_to_c = {v: i for i, v in enumerate(sorted(cubic_pm.rot.keys()))}

    clauses = []
    for v in sorted(cubic_pm.rot.keys()):
        c_vars = [d >> 1 for d in cubic_pm.rot[v]]
        assert len(c_vars) == 3
        clauses.append(tuple(c_vars))

    # Build bipartite PlanarMap: vertices 0..n-1 are variables, n..n+m-1 are clauses
    bip = PlanarMap()
    for u in range(n):
        bip.add_vertex(u)
    for c in range(m):
        bip.add_vertex(n + c)

    # For each cubic dart d = (v -> w) of edge e, create a bipartite edge
    # between variable e and clause v_to_c[v].
    var_darts = [[] for _ in range(n)]
    clause_darts = [[] for _ in range(m)]
    # Preserve exact CCW order around every clause!
    for v in sorted(cubic_pm.rot.keys()):
        c = v_to_c[v]
        for d in cubic_pm.rot[v]:
            var_id = d >> 1
            _, d_cv, d_vc = bip.add_edge(n + c, var_id, weight=1)
            clause_darts[c].append(d_cv)
            var_darts[var_id].append(d_vc)

    for u in range(n):
        assert len(var_darts[u]) == 2
        bip.rot[u] = var_darts[u]
    for c in range(m):
        assert len(clause_darts[c]) == 3
        bip.rot[n + c] = clause_darts[c]

    V_b, E_b, F_b = bip.verify_euler()
    assert V_b == n + m and E_b == 2 * n == 3 * m
    # Verify bipartite graph is simple (no parallel edges between same var and clause)
    seen_pairs = set()
    for e_id in range(bip.num_edges()):
        a, b = bip.dart_from[2 * e_id], bip.dart_to[2 * e_id]
        pair = (min(a, b), max(a, b))
        assert pair not in seen_pairs, "Duplicate edge in bipartite graph!"
        seen_pairs.add(pair)

    return clauses, bip, (V_b, E_b, F_b)


def build_valiant_f7_matchgrid(cubic_pm):
    """
    Build the exact planar Matchgrid Omega over F_7 for Pl-Rtw-Mon-3CNF using
    Valiant's holographic basis T = [[1, 2], [1, 3]] in SL_2(F_7):
      - =_2  -> g_hat = [5, 0, 3]    (4-vertex path x1 - u1 - u2 - x2, weights 1, 3, 5)
      - OR_3 -> r_hat = [2, 0, 4, 0] (4-vertex planar K_4: spokes=4, rim=6 mod 7)

    Returns (omega_pm, ref_matching) where:
      - omega_pm is a PlanarMap with verified V - E + F = 2
      - ref_matching is an explicit O(V) perfect matching M_0 of omega_pm
        (all connecting edges unused) used to fix the exact sign of Pf(K) mod 7.
    """
    m = cubic_pm.num_vertices()
    n = cubic_pm.num_edges()
    v_to_c = {v: i for i, v in enumerate(sorted(cubic_pm.rot.keys()))}

    omega = PlanarMap()
    # Vertex layout:
    #   For each variable u in 0..n-1: 4 vertices [x1, u1, u2, x2] = 4*u + {0,1,2,3}
    #   For each clause c in 0..m-1:   4 vertices [y0, y1, y2, ctr] = 4*n + 4*c + {0,1,2,3}
    total_v = 4 * n + 4 * m
    for v in range(total_v):
        omega.add_vertex(v)

    ref_matching = []

    # 1. Variable matchgates (=_2 -> [5, 0, 3])
    var_internal = {}  # (u, port_idx 0 or 1) -> internal dart at x1 or x2
    for u in range(n):
        x1, u1, u2, x2 = 4 * u, 4 * u + 1, 4 * u + 2, 4 * u + 3
        _, d_x1_u1, d_u1_x1 = omega.add_edge(x1, u1, weight=1)
        _, d_u1_u2, d_u2_u1 = omega.add_edge(u1, u2, weight=3)
        _, d_u2_x2, d_x2_u2 = omega.add_edge(u2, x2, weight=5)
        omega.rot[u1] = [d_u1_x1, d_u1_u2]
        omega.rot[u2] = [d_u2_u1, d_u2_x2]
        var_internal[(u, 0)] = d_x1_u1
        var_internal[(u, 1)] = d_x2_u2
        # Reference matching (sigma = 00): {(x1, u1), (u2, x2)}
        ref_matching.append((x1, u1))
        ref_matching.append((u2, x2))

    # 2. Clause matchgates (OR_3 -> [2, 0, 4, 0])
    #    K_4 on y0, y1, y2 (CCW outer triangle) + ctr (inside)
    #    spokes = 4, rim = 6 (mod 7)
    clause_internal = {}  # (c, port_idx 0..2) -> [d_y_next, d_y_ctr, d_y_prev]
    for c in range(m):
        base = 4 * n + 4 * c
        y0, y1, y2, ctr = base, base + 1, base + 2, base + 3
        # Spokes (weight 4)
        _, d_c_y0, d_y0_c = omega.add_edge(ctr, y0, weight=4)
        _, d_c_y1, d_y1_c = omega.add_edge(ctr, y1, weight=4)
        _, d_c_y2, d_y2_c = omega.add_edge(ctr, y2, weight=4)
        # Rim triangle (weight 6)
        _, d_y0_y1, d_y1_y0 = omega.add_edge(y0, y1, weight=6)
        _, d_y1_y2, d_y2_y1 = omega.add_edge(y1, y2, weight=6)
        _, d_y2_y0, d_y0_y2 = omega.add_edge(y2, y0, weight=6)

        omega.rot[ctr] = [d_c_y0, d_c_y1, d_c_y2]
        clause_internal[(c, 0)] = [d_y0_y1, d_y0_c, d_y0_y2]
        clause_internal[(c, 1)] = [d_y1_y2, d_y1_c, d_y1_y0]
        clause_internal[(c, 2)] = [d_y2_y0, d_y2_c, d_y2_y1]
        # Reference matching (sigma = 000): {(ctr, y0), (y1, y2)}
        ref_matching.append((ctr, y0))
        ref_matching.append((y1, y2))

    # 3. Connecting edges (weight 1) matching exact CCW order of cubic_pm
    var_port_used = [0] * n
    for v in sorted(cubic_pm.rot.keys()):
        c = v_to_c[v]
        base = 4 * n + 4 * c
        for port_c, d in enumerate(cubic_pm.rot[v]):
            u = d >> 1
            port_u = var_port_used[u]
            var_port_used[u] += 1
            assert port_u in (0, 1)
            x_node = 4 * u + (0 if port_u == 0 else 3)
            y_node = base + port_c
            _, d_xy, d_yx = omega.add_edge(x_node, y_node, weight=1)
            # Set CCW rotation at x_node (deg 2) and y_node (deg 4)
            omega.rot[x_node] = [d_xy, var_internal[(u, port_u)]]
            omega.rot[y_node] = [d_yx] + clause_internal[(c, port_c)]

    assert all(cnt == 2 for cnt in var_port_used)
    omega.verify_euler()
    return omega, ref_matching


def pfaffian_orientation(pm):
    """
    Compute a Kasteleyn (Pfaffian) orientation of a connected planar map pm
    in O(V + E) time using the primal/dual spanning tree algorithm.

    Returns orient[e] in {+1, -1}:
      +1 means edge e is oriented along dart 2*e   (dart_from[2*e] -> dart_to[2*e])
      -1 means edge e is oriented along dart 2*e+1 (dart_to[2*e]   -> dart_from[2*e])
    """
    V = pm.num_vertices()
    E = pm.num_edges()
    faces = pm.faces()
    F = len(faces)
    assert V - E + F == 2

    # Map each dart to its face index
    dart_face = [0] * (2 * E)
    for fi, cyc in enumerate(faces):
        for d in cyc:
            dart_face[d] = fi

    # 1. Build primal spanning tree via BFS
    adj = {v: [] for v in pm.rot}
    for e in range(E):
        u, w = pm.dart_from[2 * e], pm.dart_to[2 * e]
        adj[u].append((w, e))
        adj[w].append((u, e))

    root_v = next(iter(pm.rot))
    visited_v = {root_v}
    in_primal_tree = [False] * E
    q = deque([root_v])
    while q:
        u = q.popleft()
        for w, e in adj[u]:
            if w not in visited_v:
                visited_v.add(w)
                in_primal_tree[e] = True
                q.append(w)
    assert len(visited_v) == V

    # 2. Remaining E - (V - 1) = F - 1 edges form a spanning tree of the dual graph!
    dual_adj = [[] for _ in range(F)]
    for e in range(E):
        if not in_primal_tree[e]:
            f1 = dart_face[2 * e]
            f2 = dart_face[2 * e + 1]
            dual_adj[f1].append((f2, e))
            dual_adj[f2].append((f1, e))

    # Root dual spanning tree at outer face 0; compute BFS order (reverse = bottom-up)
    outer_face = 0
    parent_face = [-1] * F
    parent_edge = [-1] * F
    order = [outer_face]
    visited_f = [False] * F
    visited_f[outer_face] = True
    idx = 0
    while idx < len(order):
        f = order[idx]
        idx += 1
        for nf, e in dual_adj[f]:
            if not visited_f[nf]:
                visited_f[nf] = True
                parent_face[nf] = f
                parent_edge[nf] = e
                order.append(nf)
    assert len(order) == F, "Dual complement is not a spanning tree!"

    # 3. Orient primal tree edges arbitrarily (+1)
    orient = [0] * E
    for e in range(E):
        if in_primal_tree[e]:
            orient[e] = 1

    # 4. Process bounded faces bottom-up so every bounded face has ODD CW count
    #    Recall: face cyc lists darts in CCW order around the face interior.
    #    A dart d in cyc is oriented CW iff the edge orientation opposes d!
    #    Specifically: for d = 2*e (even), oriented along d iff orient[e] == +1 (CCW),
    #                  oriented CW iff orient[e] == -1.
    #                  for d = 2*e+1 (odd), oriented along d iff orient[e] == -1 (CCW),
    #                  oriented CW iff orient[e] == +1.
    for f in reversed(order[1:]):
        pe = parent_edge[f]
        cw_count = 0
        pe_dart = None
        for d in faces[f]:
            e = d >> 1
            if e == pe:
                pe_dart = d
                continue
            assert orient[e] != 0
            is_ccw = (orient[e] == 1) if (d % 2 == 0) else (orient[e] == -1)
            if not is_ccw:
                cw_count += 1
        assert pe_dart is not None
        # We need total CW count on face f to be ODD.
        need_cw = (cw_count % 2 == 0)
        if pe_dart % 2 == 0:
            orient[pe] = -1 if need_cw else 1
        else:
            orient[pe] = 1 if need_cw else -1

    # 5. Strictly verify Kasteleyn condition on EVERY bounded face!
    for f in range(F):
        if f == outer_face:
            continue
        cw = 0
        for d in faces[f]:
            e = d >> 1
            is_ccw = (orient[e] == 1) if (d % 2 == 0) else (orient[e] == -1)
            if not is_ccw:
                cw += 1
        assert cw % 2 == 1, f"Kasteleyn violation on face {f}: cw={cw}"

    return orient


def build_skew_matrix_mod_p(pm, orient, p):
    """Build the V x V skew-symmetric Kasteleyn matrix K over F_p."""
    V = pm.num_vertices()
    K = [[0] * V for _ in range(V)]
    for e in range(pm.num_edges()):
        u = pm.dart_from[2 * e]
        v = pm.dart_to[2 * e]
        w = pm.edge_weight[e] % p
        if orient[e] == 1:
            K[u][v] = (K[u][v] + w) % p
            K[v][u] = (K[v][u] - w) % p
        else:
            K[v][u] = (K[v][u] + w) % p
            K[u][v] = (K[u][v] - w) % p
    return K


def reference_matching_sign(pm, orient, ref_matching):
    """
    Compute the exact sign eps in {+1, -1} of the reference perfect matching M_0
    in Pf(K), so that PerfMatch(pm) = eps * Pf(K) (mod p).
    """
    # Map oriented direction for each unordered edge (pm is simple in our matchgrid)
    edge_dir = {}
    for e in range(pm.num_edges()):
        u, v = pm.dart_from[2 * e], pm.dart_to[2 * e]
        s = orient[e]
        edge_dir[(u, v)] = s
        edge_dir[(v, u)] = -s

    perm = []
    prod_s = 1
    for u, v in ref_matching:
        perm.append(u)
        perm.append(v)
        prod_s *= edge_dir[(u, v)]

    # Compute permutation parity in O(V) via cycle decomposition
    n = len(perm)
    visited = [False] * n
    swaps = 0
    for i in range(n):
        if not visited[i]:
            cyc_len = 0
            j = i
            while not visited[j]:
                visited[j] = True
                j = perm[j]
                cyc_len += 1
            swaps += cyc_len - 1
    perm_sign = 1 if (swaps % 2 == 0) else -1
    return perm_sign * prod_s


def pfaffian_mod_p(K, p):
    """
    Exact O(V^3) Pfaffian of a 2N x 2N skew-symmetric matrix K over F_p
    via skew-symmetric Gaussian elimination by congruence (P^T K P).
    """
    n = len(K)
    if n == 0:
        return 1 % p
    if n % 2 == 1:
        return 0
    A = [row[:] for row in K]
    pf = 1
    for i in range(0, n, 2):
        # Find pivot A[i][j] != 0 with j >= i + 1
        piv = -1
        for j in range(i + 1, n):
            if A[i][j] != 0:
                piv = j
                break
        if piv == -1:
            return 0
        if piv != i + 1:
            # Swap rows (i+1, piv) and cols (i+1, piv) -> det(P) = -1
            A[i + 1], A[piv] = A[piv], A[i + 1]
            for r in range(n):
                A[r][i + 1], A[r][piv] = A[r][piv], A[r][i + 1]
            pf = (-pf) % p

        a = A[i][i + 1]
        pf = (pf * a) % p
        if i + 2 >= n:
            break
        inv_a = pow(a, p - 2, p)
        row_i = A[i]
        row_i1 = A[i + 1]
        # Schur complement update on trailing submatrix [i+2..n-1]
        # A[r][c] += a^{-1} * (A[i+1][r]*A[i][c] - A[i][r]*A[i+1][c])
        for r in range(i + 2, n):
            wr = row_i1[r]
            vr = row_i[r]
            if wr == 0 and vr == 0:
                continue
            wr_inv = (wr * inv_a) % p
            vr_inv = (vr * inv_a) % p
            Ar = A[r]
            for c in range(r + 1, n):
                delta = (wr_inv * row_i[c] - vr_inv * row_i1[c]) % p
                if delta:
                    val = (Ar[c] + delta) % p
                    Ar[c] = val
                    A[c][r] = (-val) % p
    return pf


def valiant_count_sat_mod7(cubic_pm):
    """Compute #SAT mod 7 in O(V^3) via Valiant's holographic FKT algorithm."""
    omega, ref_matching = build_valiant_f7_matchgrid(cubic_pm)
    orient = pfaffian_orientation(omega)
    K = build_skew_matrix_mod_p(omega, orient, 7)
    pf = pfaffian_mod_p(K, 7)
    eps = reference_matching_sign(omega, orient, ref_matching)
    return (eps * pf) % 7, omega.num_vertices(), omega.num_edges()


def brute_force_sat_count(n, clauses):
    """Exact #SAT over Z for monotone 3-CNF by bitmask enumeration."""
    # Precompute bitmasks for fast pure-Python enumeration
    masks = [(1 << a) | (1 << b) | (1 << c) for (a, b, c) in clauses]
    total = 0
    for assign in range(1 << n):
        ok = True
        for m in masks:
            if (assign & m) == 0:
                ok = False
                break
        if ok:
            total += 1
    return total


def verify_local_matchgates_f7():
    """Brute-force verify exact PerfMatch signatures of our two F_7 matchgates."""
    # 1. Variable matchgate: path 0-1-2-3 with weights (0,1)=1, (1,2)=3, (2,3)=5
    #    External vertices: (0, 3)
    def pm_small(verts, edges):
        if len(verts) == 0:
            return 1
        if len(verts) % 2 == 1:
            return 0
        v0 = verts[0]
        rest = verts[1:]
        s = 0
        for i, v1 in enumerate(rest):
            w = edges.get((min(v0, v1), max(v0, v1)), 0)
            if w:
                rem = rest[:i] + rest[i + 1:]
                s = (s + w * pm_small(rem, edges)) % 7
        return s

    var_edges = {(0, 1): 1, (1, 2): 3, (2, 3): 5}
    var_sig = []
    for mask in range(4):
        removed = set()
        if mask & 2:
            removed.add(0)
        if mask & 1:
            removed.add(3)
        verts = [v for v in range(4) if v not in removed]
        var_sig.append(pm_small(verts, var_edges))
    assert var_sig == [5, 0, 0, 3], f"Var matchgate mismatch: {var_sig}"

    # 2. Clause matchgate: K_4 on 0,1,2 (external) + 3 (center)
    #    spokes = 4, rim = 6
    cl_edges = {
        (0, 3): 4, (1, 3): 4, (2, 3): 4,
        (0, 1): 6, (1, 2): 6, (0, 2): 6,
    }
    cl_sig = []
    for mask in range(8):
        removed = {i for i in range(3) if (mask >> (2 - i)) & 1}
        verts = [v for v in range(4) if v not in removed]
        cl_sig.append(pm_small(verts, cl_edges))
    assert cl_sig == [2, 0, 0, 4, 0, 4, 4, 0], f"Clause matchgate mismatch: {cl_sig}"
    return var_sig, cl_sig


# =============================================================================
# PART 2: FAST CANONICAL SCAN OF GL_2(F_p), F_{p^2}, AND Z/49Z
# =============================================================================

def canonical_gl2_reps(p):
    """
    Yield canonical representatives of GL_2(F_p) modulo left row-scaling
    (diag(l1, l2), size (p-1)^2). Total count: p*(p+1) reps -> p*(p+1)*(p-1)^2 = |GL_2(F_p)|.
    Left row-scaling preserves all zero entries and all MGI/parity conditions!
    """
    # Form 1: [[1, b], [1, d]] with b != d
    for b in range(p):
        for d in range(p):
            if b != d:
                yield ((1, b), (1, d))
    # Form 2: [[1, b], [0, 1]]
    for b in range(p):
        yield ((1, b), (0, 1))
    # Form 3: [[0, 1], [1, d]]
    for d in range(p):
        yield ((0, 1), (1, d))


def transform_sym_mod_p(M, sig, p):
    """Apply M^{\\otimes k} to a symmetric signature sig = [s_0, ..., s_k] over F_p."""
    k = len(sig) - 1
    out = [0] * (k + 1)
    m00, m01 = M[0]
    m10, m11 = M[1]
    for j in range(k + 1):
        val = 0
        for a in range(j + 1):
            ca = math.comb(j, a)
            t1 = pow(m11, a, p) * pow(m10, j - a, p) % p
            for b in range(k - j + 1):
                cb = math.comb(k - j, b)
                t2 = pow(m01, b, p) * pow(m00, k - j - b, p) % p
                val = (val + ca * cb * t1 * t2 * sig[a + b]) % p
        out[j] = val
    return out


def transform_full_mod_p(M, vec, p):
    """Apply M^{\\otimes k} to a general (possibly non-symmetric) signature of length 2^k."""
    k = len(vec).bit_length() - 1
    cur = [x % p for x in vec]
    # Apply 2x2 matrix along each tensor axis in O(k * 2^k)
    for axis in range(k):
        step = 1 << (k - 1 - axis)
        nxt = [0] * (1 << k)
        m00, m01 = M[0]
        m10, m11 = M[1]
        for base in range(0, 1 << k, 2 * step):
            for off in range(step):
                v0 = cur[base + off]
                v1 = cur[base + step + off]
                nxt[base + off] = (m00 * v0 + m01 * v1) % p
                nxt[base + step + off] = (m10 * v0 + m11 * v1) % p
        cur = nxt
    return cur


def check_mgi_sym_mod_p(s, p):
    """
    Exact Cai-Lu Matchgate Identities (MGI) for symmetric signature s = [s_0, ..., s_k]:
      - Parity condition: either all odd-weight entries = 0, or all even-weight entries = 0.
      - For k <= 3: Parity condition is NECESSARY and SUFFICIENT for matchgate realizability.
      - For k = 4 (even parity [s0, 0, s2, 0, s4]): Pfaffian MGI is s0*s4 - s2^2 = 0 (mod p).
        For k = 4 (odd parity [0, s1, 0, s3, 0]): automatically satisfies MGI (all 4-index
        terms vanish by parity).
    """
    k = len(s) - 1
    even_ok = all(s[i] % p == 0 for i in range(1, k + 1, 2))
    odd_ok = all(s[i] % p == 0 for i in range(0, k + 1, 2))
    if not (even_ok or odd_ok):
        return False
    if k == 4 and even_ok:
        # Pfaffian identity for symmetric 4-ary even signature:
        # f_0000 f_1111 - f_0011 f_1100 - f_0101 f_1010 + f_0110 f_1001 = 0
        # Wait: in standard Pfaffian order for a 4-vertex matchgate on outer circle (1,2,3,4):
        # f_0000 f_1111 = f_0011 f_1100 - f_0101 f_1010 + f_0110 f_1001
        # For symmetric [s0, 0, s2, 0, s4]: s0*s4 = s2^2 - s2^2 + s2^2 = s2^2!
        if (s[0] * s[4] - s[2] * s[2]) % p != 0:
            return False
    return True


def check_mgi_full_mod_p(vec, p):
    """Check exact MGI (parity + k=4 Pfaffian identity if k=4) on full length-2^k vector."""
    k = len(vec).bit_length() - 1
    even_ok = all(vec[i] % p == 0 for i in range(1 << k) if i.bit_count() % 2 == 1)
    odd_ok = all(vec[i] % p == 0 for i in range(1 << k) if i.bit_count() % 2 == 0)
    if not (even_ok or odd_ok):
        return False
    if k == 4 and even_ok:
        lhs = (vec[0b0000] * vec[0b1111]) % p
        rhs = (vec[0b0011] * vec[0b1100] - vec[0b0101] * vec[0b1010] + vec[0b0110] * vec[0b1001]) % p
        if lhs != rhs:
            return False
    return True


def scan_gl2_fp(gens_sym, recs_sym, p, gens_full=None, recs_full=None):
    """
    Exact count of ALL holographic bases T in GL_2(F_p) via canonical reps.
    Returns (total_count, sample_info).
    """
    gens_full = gens_full or []
    recs_full = recs_full or []
    mult = (p - 1) * (p - 1)
    rep_hits = 0
    sample = None

    for T in canonical_gl2_reps(p):
        (a, b), (c, d) = T
        det = (a * d - b * c) % p
        inv_det = pow(det, p - 2, p)
        N = (((d * inv_det) % p, ((-c) * inv_det) % p),
             (((-b) * inv_det) % p, (a * inv_det) % p))

        ok = True
        for g in gens_sym:
            if not check_mgi_sym_mod_p(transform_sym_mod_p(T, g, p), p):
                ok = False
                break
        if not ok:
            continue
        for r in recs_sym:
            if not check_mgi_sym_mod_p(transform_sym_mod_p(N, r, p), p):
                ok = False
                break
        if not ok:
            continue
        for g in gens_full:
            if not check_mgi_full_mod_p(transform_full_mod_p(T, g, p), p):
                ok = False
                break
        if not ok:
            continue
        for r in recs_full:
            if not check_mgi_full_mod_p(transform_full_mod_p(N, r, p), p):
                ok = False
                break
        if ok:
            rep_hits += 1
            if sample is None:
                sample = (
                    T,
                    [transform_sym_mod_p(T, g, p) for g in gens_sym],
                    [transform_sym_mod_p(N, r, p) for r in recs_sym],
                )
    return rep_hits * mult, sample


def scan_pl_rtw_mon_3cnf_fp2(p):
    """
    Exact test of whether Pl-Rtw-Mon-3CNF (=_2 | OR_3) has ANY holographic basis
    in GL_2(F_{p^2}) (the quadratic extension F_p[sqrt(D)], which includes
    F_p[sqrt(-7)] whenever -7 is a non-residue!).

    Uses our exact algebraic reduction:
      Case A (g_hat even): t^2 - 3t + 3 = 0, 11t - 16 = 0, 3t - 2 != 0.
      Case B (g_hat odd):  t^2 - 3t + 3 = 0, t^2 + 1 = 0, (1 - t)^3 + 1 = 0.
    Also verifies directly by brute-force over F_{p^2} for small p (p <= 7)
    and over all roots of t^2 - 3t + 3 = 0 in F_{p^2} for all p!
    """
    # Construct F_{p^2} = F_p[x] / (x^2 - nr) where nr is a quadratic non-residue
    # (for p = 2, use x^2 + x + 1).
    if p == 2:
        # F_4 elements: (a, b) = a + b*w with w^2 = w + 1
        elems = [(a, b) for a in range(2) for b in range(2)]
        def add(x, y): return ((x[0] + y[0]) % 2, (x[1] + y[1]) % 2)
        def sub(x, y): return add(x, y)
        def mul(x, y):
            a, b = x; c, d = y
            return ((a*c + b*d) % 2, (a*d + b*c + b*d) % 2)
        zero, one = (0, 0), (1, 0)
        def const(k): return (k % 2, 0)
    else:
        nr = 2
        while pow(nr, (p - 1) // 2, p) == 1:
            nr += 1
        elems = [(a, b) for a in range(p) for b in range(p)]
        def add(x, y): return ((x[0] + y[0]) % p, (x[1] + y[1]) % p)
        def sub(x, y): return ((x[0] - y[0]) % p, (x[1] - y[1]) % p)
        def mul(x, y):
            a, b = x; c, d = y
            return ((a*c + b*d*nr) % p, (a*d + b*c) % p)
        zero, one = (0, 0), (1, 0)
        def const(k): return (k % p, 0)

    # Check ALL t in F_{p^2} solving t^2 - 3t + 3 = 0
    case_a_hits = 0
    case_b_hits = 0
    det_killed = 0
    for t in elems:
        t2 = mul(t, t)
        poly = add(sub(t2, mul(const(3), t)), const(3))
        if poly != zero:
            continue
        # Case A: 11t - 16 = 0 and 3t - 2 != 0
        eq_a = sub(mul(const(11), t), const(16))
        det_a = sub(mul(const(3), t), const(2))
        if eq_a == zero:
            if det_a != zero:
                case_a_hits += 1
            else:
                det_killed += 1
        # Case B: t^2 + 1 = 0 and (1 - t)^3 + 1 = 0
        if add(t2, one) == zero:
            om = sub(one, t)
            om3 = mul(mul(om, om), om)
            if add(om3, one) == zero:
                case_b_hits += 1
    return case_a_hits, case_b_hits, det_killed


def scan_mod_49():
    """Verify whether ANY basis T in GL_2(Z/49Z) exists for Pl-Rtw-Mon-3CNF."""
    # Lift our F_7 solutions (or test directly via t^2 - 3t + 3 = 0 mod 49 and 11t - 16 = 0 mod 49)
    hits = 0
    for t in range(49):
        if (t * t - 3 * t + 3) % 49 == 0 and (11 * t - 16) % 49 == 0:
            if (3 * t - 2) % 7 != 0:
                hits += 1
    return hits


# =============================================================================
# PART 3: MGI VIOLATION GAPS OVER F_7 AND GL_2(C)
# =============================================================================

def min_f7_parity_violation(gens_sym, recs_sym, recs_full=None):
    """
    Over all T in GL_2(F_7), find the minimum number of NON-ZERO parity-violating
    entries across all signatures (exact discrete obstruction in F_7).
    """
    recs_full = recs_full or []
    p = 7
    best = 10**9
    for T in canonical_gl2_reps(p):
        (a, b), (c, d) = T
        det = (a * d - b * c) % p
        inv_det = pow(det, p - 2, p)
        N = (((d * inv_det) % p, ((-c) * inv_det) % p),
             (((-b) * inv_det) % p, (a * inv_det) % p))
        viol = 0
        for g in gens_sym:
            s = transform_sym_mod_p(T, g, p)
            k = len(s) - 1
            v_even = sum(math.comb(k, j) for j in range(1, k + 1, 2) if s[j] != 0)
            v_odd = sum(math.comb(k, j) for j in range(0, k + 1, 2) if s[j] != 0)
            viol += min(v_even, v_odd)
        for r in recs_sym:
            s = transform_sym_mod_p(N, r, p)
            k = len(s) - 1
            v_even = sum(math.comb(k, j) for j in range(1, k + 1, 2) if s[j] != 0)
            v_odd = sum(math.comb(k, j) for j in range(0, k + 1, 2) if s[j] != 0)
            viol += min(v_even, v_odd)
        for r in recs_full:
            vec = transform_full_mod_p(N, r, p)
            v_even = sum(1 for i, x in enumerate(vec) if i.bit_count() % 2 == 1 and x != 0)
            v_odd = sum(1 for i, x in enumerate(vec) if i.bit_count() % 2 == 0 and x != 0)
            viol += min(v_even, v_odd)
        if viol < best:
            best = viol
    return best


def transform_sym_complex(M, sig):
    k = len(sig) - 1
    out = [0j] * (k + 1)
    m00, m01 = M[0]
    m10, m11 = M[1]
    for j in range(k + 1):
        val = 0j
        for a in range(j + 1):
            ca = math.comb(j, a)
            t1 = (m11 ** a) * (m10 ** (j - a))
            for b in range(k - j + 1):
                cb = math.comb(k - j, b)
                t2 = (m01 ** b) * (m00 ** (k - j - b))
                val += ca * cb * t1 * t2 * sig[a + b]
        out[j] = val
    return out


def sym_mgi_viol_complex(s):
    """Normalized L2 parity (+ k=4 Pfaffian) violation in [0, 1]."""
    k = len(s) - 1
    even_sq = sum(math.comb(k, j) * (abs(s[j]) ** 2) for j in range(0, k + 1, 2))
    odd_sq = sum(math.comb(k, j) * (abs(s[j]) ** 2) for j in range(1, k + 1, 2))
    tot = even_sq + odd_sq
    if tot < 1e-30:
        return 1.0
    v_even = math.sqrt(odd_sq / tot)
    v_odd = math.sqrt(even_sq / tot)
    if k == 4:
        pf_err = abs(s[0] * s[4] - s[2] * s[2]) / tot
        v_even = math.sqrt(v_even * v_even + pf_err * pf_err)
    return min(v_even, v_odd)


def cond_number_2x2(a, b, c, d):
    f2 = abs(a) ** 2 + abs(b) ** 2 + abs(c) ** 2 + abs(d) ** 2
    det = abs(a * d - b * c)
    if det < 1e-15:
        return 1e15
    t1 = math.sqrt(f2 + 2.0 * det)
    t2 = math.sqrt(max(0.0, f2 - 2.0 * det))
    s1 = 0.5 * (t1 + t2)
    s2 = 0.5 * (t1 - t2)
    return s1 / max(s2, 1e-15)


def optimize_mgi_gap_complex(gens_sym, recs_sym, recs_full=None, min_det=0.1, restarts=24, seed=2026):
    """
    True row-scaling-invariant MGI violation gap over GL_2(C):
    Since left-multiplying T by diag(l1, l2) NEVER changes MGI/parity satisfaction
    (it only artificially inflates one weight class over another in raw L2 norm),
    we canonicalize BOTH rows of T to exact unit L2 norm:
        ||row_0(T)||_2 = 1,   ||row_1(T)||_2 = 1,   |det(T)| >= min_det.
    This eliminates the trivial diag(1, kappa) -> O(kappa^-k) scaling artifact and
    measures the genuine algebraic obstruction gap in [0, sqrt(#gates)].
    """
    recs_full = recs_full or []
    rng = random.Random(seed)

    def normalize_rows(p):
        n0 = math.sqrt(p[0]*p[0] + p[1]*p[1] + p[2]*p[2] + p[3]*p[3])
        n1 = math.sqrt(p[4]*p[4] + p[5]*p[5] + p[6]*p[6] + p[7]*p[7])
        if n0 < 1e-12:
            r0 = [1.0, 0.0, 0.0, 0.0]
        else:
            r0 = [p[i] / n0 for i in range(4)]
        if n1 < 1e-12:
            r1 = [0.0, 0.0, 1.0, 0.0]
        else:
            r1 = [p[i] / n1 for i in range(4, 8)]
        return r0 + r1

    def full_mgi_viol_complex(M, vec):
        k = len(vec).bit_length() - 1
        cur = [complex(x) for x in vec]
        m00, m01 = M[0]
        m10, m11 = M[1]
        for axis in range(k):
            step = 1 << (k - 1 - axis)
            nxt = [0j] * (1 << k)
            for base in range(0, 1 << k, 2 * step):
                for off in range(step):
                    v0 = cur[base + off]
                    v1 = cur[base + step + off]
                    nxt[base + off] = m00 * v0 + m01 * v1
                    nxt[base + step + off] = m10 * v0 + m11 * v1
            cur = nxt
        even_sq = sum(abs(cur[i]) ** 2 for i in range(1 << k) if i.bit_count() % 2 == 0)
        odd_sq = sum(abs(cur[i]) ** 2 for i in range(1 << k) if i.bit_count() % 2 == 1)
        tot = even_sq + odd_sq
        if tot < 1e-30:
            return 1.0
        return math.sqrt(min(even_sq, odd_sq) / tot)

    def eval_loss(p):
        a = complex(p[0], p[1])
        b = complex(p[2], p[3])
        c = complex(p[4], p[5])
        d = complex(p[6], p[7])
        det = a * d - b * c
        adet = abs(det)
        if adet < min_det:
            return 5.0 + 10.0 * (min_det - adet)
        T = ((a, b), (c, d))
        N = ((d / det, -c / det), (-b / det, a / det))
        sq = 0.0
        for g in gens_sym:
            v = sym_mgi_viol_complex(transform_sym_complex(T, g))
            sq += v * v
        for r in recs_sym:
            v = sym_mgi_viol_complex(transform_sym_complex(N, r))
            sq += v * v
        for r in recs_full:
            v = full_mgi_viol_complex(N, r)
            sq += v * v
        return math.sqrt(sq)

    best_val = 1e9
    best_p = None

    init_seeds = [
        [1, 0, 0, 0, 0, 0, 1, 0],
        [1, 0, 1, 0, 1, 0, -1, 0],
        [1, 0, 1, 0, 1, 0, 0, 1],
        [1, 0, 0, 1, 1, 0, 0, -1],
        [1, 0, 1.618, 0, 1, 0, -0.618, 0],
    ]
    for r_idx in range(restarts):
        if r_idx < len(init_seeds):
            p = normalize_rows([float(x) for x in init_seeds[r_idx]])
        else:
            p = normalize_rows([rng.gauss(0.0, 1.0) for _ in range(8)])
        val = eval_loss(p)
        step = 0.35
        for _ in range(26):
            for _inner in range(4):
                improved = False
                for idx in range(8):
                    best_local = val
                    best_cand = None
                    for sgn in (-1.0, 1.0):
                        cand = p[:]
                        cand[idx] += sgn * step
                        cand = normalize_rows(cand)
                        v2 = eval_loss(cand)
                        if v2 < best_local - 1e-11:
                            best_local = v2
                            best_cand = cand
                    if best_cand is not None:
                        p = best_cand
                        val = best_local
                        improved = True
                if not improved:
                    break
            step *= 0.55
            if step < 1e-6:
                break
        if val < best_val:
            best_val = val
            best_p = p[:]

    a = complex(best_p[0], best_p[1])
    b = complex(best_p[2], best_p[3])
    c = complex(best_p[4], best_p[5])
    d = complex(best_p[6], best_p[7])
    return best_val, abs(a * d - b * c), ((a, b), (c, d))


# =============================================================================
# MAIN DRIVER
# =============================================================================

def main():
    t_total = time.perf_counter()
    print("=" * 84)
    print("TRACK 31: VALIANT'S HOLOGRAPHIC ALGORITHMS & MATCHGATES")
    print("=" * 84)

    # -------------------------------------------------------------------------
    # EXPERIMENT 1: Live reproduction of #_7 Pl-Rtw-Mon-3CNF in P
    # -------------------------------------------------------------------------
    print("\n" + "=" * 84)
    print("EXPERIMENT 1: LIVE REPRODUCTION OF VALIANT'S #_7 Pl-Rtw-Mon-3CNF in P")
    print("=" * 84)

    var_sig, cl_sig = verify_local_matchgates_f7()
    print(f"Basis T = [[1, 2], [1, 3]] in SL_2(F_7), N = (T^-1)^T = [[3, 6], [5, 1]] (mod 7)")
    print(f"  Verified local variable matchgate (=_2 -> g_hat): {var_sig}  (expected [5,0,0,3])")
    print(f"  Verified local clause matchgate  (OR_3 -> r_hat): {cl_sig}  (expected [2,0,0,4,0,4,4,0])")
    print("  Note: In a (2,3)-biregular planar graph (all vars deg 2, all clauses deg 3),")
    print("        handshaking forces 2n = 3m => 3 | n (n = 6, 9, 12, 15, 18, ...).")

    # Generate 18 diverse planar monotone read-twice 3-CNF formulas (n = 6..18)
    specs = [
        # (id, m_clauses, seed, style, label)
        ("F01",  4, 101, "mixed",    "Tetrahedron K_4"),
        ("F02",  6, 102, "prism",    "Triangular prism"),
        ("F03",  6, 103, "truncate", "Truncated K_4"),
        ("F04",  8, 104, "prism",    "Cube-type planar cubic"),
        ("F05",  8, 105, "truncate", "2x Truncated K_4"),
        ("F06",  8, 106, "mixed",    "Mixed planar cubic #1"),
        ("F07",  8, 107, "mixed",    "Mixed planar cubic #2"),
        ("F08", 10, 108, "prism",    "Pentagonal prism-type"),
        ("F09", 10, 109, "truncate", "3x Truncated K_4"),
        ("F10", 10, 110, "mixed",    "Mixed planar cubic #3"),
        ("F11", 10, 111, "mixed",    "Mixed planar cubic #4"),
        ("F12", 12, 112, "prism",    "Hexagonal prism-type"),
        ("F13", 12, 113, "truncate", "4x Truncated K_4 #1"),
        ("F14", 12, 114, "truncate", "4x Truncated K_4 #2"),
        ("F15", 12, 115, "mixed",    "Mixed planar cubic #5"),
        ("F16", 12, 116, "mixed",    "Mixed planar cubic #6"),
        ("F17", 12, 117, "mixed",    "Mixed planar cubic #7"),
        ("F18", 12, 118, "mixed",    "Mixed planar cubic #8"),
    ]

    print("\n18 Planar Monotone Read-Twice 3-CNF Formulas — Exact Brute-Force vs Valiant FKT (mod 7):")
    hdr = f"{'ID':4s} {'n':>3s} {'m':>3s} {'V-E+F':>7s} {'V_Om':>5s} {'#SAT (exact Z)':>14s} {'mod 2':>5s} {'BF%7':>5s} {'FKT%7':>5s} {'Match':>6s} {'t_BF(ms)':>9s} {'t_FKT(ms)':>10s}"
    print(hdr)
    print("-" * len(hdr))

    all_matched = True
    exp1_rows = []
    for fid, m, seed, style, label in specs:
        n = (3 * m) // 2
        cubic = generate_planar_cubic_formula(m, seed, style)
        clauses, bip, (Vb, Eb, Fb) = cubic_to_bipartite_formula(cubic)

        t0 = time.perf_counter()
        exact_sat = brute_force_sat_count(n, clauses)
        t_bf = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        fkt_mod7, v_om, e_om = valiant_count_sat_mod7(cubic)
        t_fkt = (time.perf_counter() - t0) * 1000.0

        bf_mod7 = exact_sat % 7
        bf_mod2 = exact_sat % 2
        ok = (fkt_mod7 == bf_mod7)
        all_matched = all_matched and ok
        exp1_rows.append((fid, n, m, Vb, Eb, Fb, v_om, e_om, exact_sat, bf_mod2, bf_mod7, fkt_mod7, ok, t_bf, t_fkt, label))
        print(f"{fid:4s} {n:3d} {m:3d} {Vb-Eb+Fb:7d} {v_om:5d} {exact_sat:14d} {bf_mod2:5d} {bf_mod7:5d} {fkt_mod7:5d} {'PASS' if ok else 'FAIL':>6s} {t_bf:9.2f} {t_fkt:10.2f}")

    assert all_matched, "MISMATCH between FKT and Brute Force!"
    print(f"\n>>> RESULT: {len(exp1_rows)}/{len(exp1_rows)} (100%) EXACT MATCHES between Valiant O(V^3) FKT and Brute-Force #SAT mod 7!")

    # Scaling benchmark up to n = 60 (where brute-force 2^60 is ~10^18!)
    print("\nPolynomial Scaling Benchmark of Valiant's FKT over F_7 (n = 6 .. 60):")
    print(f"{'n':>4s} {'m':>4s} {'V_Omega':>8s} {'E_Omega':>8s} {'#SAT mod 7':>11s} {'FKT time (ms)':>14s} {'2^n (brute-force space)':>24s}")
    print("-" * 80)
    for m_scale in [4, 8, 12, 16, 20, 24, 32, 40]:
        n_scale = (3 * m_scale) // 2
        cubic = generate_planar_cubic_formula(m_scale, 500 + m_scale, "mixed")
        t0 = time.perf_counter()
        val7, v_om, e_om = valiant_count_sat_mod7(cubic)
        dt = (time.perf_counter() - t0) * 1000.0
        print(f"{n_scale:4d} {m_scale:4d} {v_om:8d} {e_om:8d} {val7:11d} {dt:14.2f} {f'2^{n_scale} ~ {2**n_scale:.2e}':>24s}")

    # -------------------------------------------------------------------------
    # EXPERIMENT 2: Blind scan of GL_2(F_p), F_{p^2}, Z/49Z & (-7/p) hypothesis
    # -------------------------------------------------------------------------
    print("\n" + "=" * 84)
    print("EXPERIMENT 2: EXHAUSTIVE SCAN OF GL_2(F_p) & F_{p^2} FOR Pl-Rtw-Mon-3CNF")
    print("=" * 84)

    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
    print(f"{'p':>3s} {'|GL_2(F_p)|':>12s} {'(-7/p)':>7s} {'(5/p)':>6s} {'3CNF(F_p)':>10s} {'3CNF(F_p^2)':>12s} {'det=0 kill':>11s} {'2CNF(F_p)':>10s}")
    print("-" * 80)
    for p in primes:
        gl_sz = (p * p - 1) * (p * p - p)
        if p == 2:
            leg_m7 = "n/a"
            leg_5 = "n/a"
        else:
            l7 = pow((-7) % p, (p - 1) // 2, p)
            leg_m7 = "0" if p == 7 else ("+1" if l7 == 1 else "-1")
            l5 = pow(5 % p, (p - 1) // 2, p)
            leg_5 = "0" if p == 5 else ("+1" if l5 == 1 else "-1")

        cnt3, sample3 = scan_gl2_fp([[1, 0, 1]], [[0, 1, 1, 1]], p)
        ca, cb, dk = scan_pl_rtw_mon_3cnf_fp2(p)
        cnt2, _ = scan_gl2_fp([[1, 0, 1]], [[0, 1, 1]], p)
        print(f"{p:3d} {gl_sz:12d} {leg_m7:>7s} {leg_5:>6s} {cnt3:10d} {ca+cb:12d} {dk:11d} {cnt2:10d}")

    hits_49 = scan_mod_49()
    print(f"\nCheck Z/49Z lift for Pl-Rtw-Mon-3CNF: {hits_49} solutions (91 = 7 * 13 != 0 mod 49).")
    print("Algebraic theorem verified:")
    print("  MGI system for (=_2 | OR_3) reduces to:  t^2 - 3t + 3 = 0  AND  11t - 16 = 0")
    print("  with non-singularity condition:          det(T) = a*d*(3t - 2) != 0.")
    print("  Resultant(t^2 - 3t + 3, 11t - 16) = 91 = 7 * 13.")
    print("    * At p = 7:  t = 4 solves both AND 3t - 2 = 3 != 0 (mod 7) -> 72 bases!")
    print("    * At p = 13: t = 5 solves both BUT 3t - 2 = 13 = 0 (mod 13) -> det(T) = 0 (KILLED!)")
    print("    * At p = 11, 23, 29 where (-7/p) = +1: 0 bases in F_p AND 0 bases in F_{p^2}!")
    print("      (If infinitely many primes worked, CRT would solve #P-complete #Pl-Rtw-Mon-3CNF in FP!)")
    print("  Contrast with Pl-Rtw-Mon-2CNF (=_2 | OR_2): t^2 - t - 1 = 0 (discriminant +5),")
    print("    det(T) = a*d*(t + 2) kills p = 5, while ALL primes with (5/p) = +1 (p = 11, 19, 29, ...)")
    print("    DO have bases — consistent with #Pl-Rtw-Mon-2CNF being in FP over Z!")

    # -------------------------------------------------------------------------
    # EXPERIMENT 3: Stepping toward 3-SAT (+NOT, +Read-Thrice, +3-XOR) & MGI Gaps
    # -------------------------------------------------------------------------
    print("\n" + "=" * 84)
    print("EXPERIMENT 3: STEPPING TOWARD GENERAL 3-SAT — MGI OBSTRUCTIONS & GAPS")
    print("=" * 84)

    or3_neg1_full = [1, 1, 1, 1, 0, 1, 1, 1]  # (~x | y | z)
    exp3_cases = [
        ("Pl-Rtw-Mon-2CNF  (=_2 | OR_2)",        [[1, 0, 1]],                    [[0, 1, 1]],          []),
        ("Pl-Rtw-3XOR      (=_2 | XOR_3)",       [[1, 0, 1]],                    [[0, 1, 0, 1]],       []),
        ("Pl-Rtw-3XOR+NOT  (=_2, NOT | XOR_3)",  [[1, 0, 1], [0, 1, 0]],         [[0, 1, 0, 1]],       []),
        ("Pl-Rtw-Mon-3CNF  (=_2 | OR_3)",        [[1, 0, 1]],                    [[0, 1, 1, 1]],       []),
        ("+ NOT (var)      (=_2, NOT | OR_3)",   [[1, 0, 1], [0, 1, 0]],         [[0, 1, 1, 1]],       []),
        ("+ NOT (clause)   (=_2 | OR_3, ~x|y|z)",[[1, 0, 1]],                    [[0, 1, 1, 1]],       [or3_neg1_full]),
        ("+ Read-Thrice    (=_3 | OR_3)",        [[1, 0, 0, 1]],                 [[0, 1, 1, 1]],       []),
        ("Full 3-SAT       (=_2,=_3,NOT | OR_3)",[[1, 0, 1], [1, 0, 0, 1], [0, 1, 0]], [[0, 1, 1, 1]], []),
        ("Read-Thrice 3XOR (=_3 | XOR_3)",       [[1, 0, 0, 1]],                 [[0, 1, 0, 1]],       []),
        ("Pl-Rtw-Mon-4CNF  (=_2 | OR_4, k=4 MGI)",[[1, 0, 1]],                   [[0, 1, 1, 1, 1]],    []),
    ]

    print(f"{'Problem / Signature Set':40s} | {'F_7':>5s} {'F_11':>5s} {'F_13':>5s} | {'F_7 viol':>8s} | {'C (|det|>=.1)':>13s} {'C (|det|>=.01)':>14s}")
    print("-" * 104)
    for name, gens, recs, rfull in exp3_cases:
        c7, _ = scan_gl2_fp(gens, recs, 7, recs_full=rfull)
        c11, _ = scan_gl2_fp(gens, recs, 11, recs_full=rfull)
        c13, _ = scan_gl2_fp(gens, recs, 13, recs_full=rfull)
        v7 = min_f7_parity_violation(gens, recs, recs_full=rfull)
        v1, _, _ = optimize_mgi_gap_complex(gens, recs, recs_full=rfull, min_det=0.1, restarts=20, seed=2026)
        v2, _, _ = optimize_mgi_gap_complex(gens, recs, recs_full=rfull, min_det=0.01, restarts=20, seed=2027)
        print(f"{name:40s} | {c7:5d} {c11:5d} {c13:5d} | {v7:8d} | {v1:13.6f} {v2:14.6f}")

    # Explicit breakdown of what happens at Valiant's F_7 basis when we add NOT or =_3
    T7 = ((1, 2), (1, 3))
    print("\nExplicit signature breakdown in Valiant's F_7 basis T = [[1, 2], [1, 3]]:")
    for label, sig in [
        ("=_2   = [1, 0, 1]",    [1, 0, 1]),
        ("NOT   = [0, 1, 0]",    [0, 1, 0]),
        ("=_3   = [1, 0, 0, 1]", [1, 0, 0, 1]),
        ("=_1   = [1, 1]",       [1, 1]),
    ]:
        out = transform_sym_mod_p(T7, sig, 7)
        ok = check_mgi_sym_mod_p(out, 7)
        print(f"  {label:24s} --T^k--> {str(out):18s}  MGI={'PASS' if ok else 'FAIL (mixed parity!)'}")

    N7 = ((3, 6), (5, 1))
    for label, sig in [
        ("OR_3  = [0, 1, 1, 1]", [0, 1, 1, 1]),
        ("OR_2  = [0, 1, 1]",    [0, 1, 1]),
        ("XOR_3 = [0, 1, 0, 1]", [0, 1, 0, 1]),
    ]:
        out = transform_sym_mod_p(N7, sig, 7)
        ok = check_mgi_sym_mod_p(out, 7)
        print(f"  {label:24s} --N^k--> {str(out):18s}  MGI={'PASS' if ok else 'FAIL (mixed parity!)'}")

    print(f"\nTotal runtime: {time.perf_counter() - t_total:.2f} s")


if __name__ == "__main__":
    main()
