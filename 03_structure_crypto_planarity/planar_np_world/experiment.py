#!/usr/bin/env python3
"""
Track 27: Planar NP-Complete World WITHOUT Expansion (planar_np_world)
Hamiltonian Cycle in Planar 3-Regular (Cubic) Graphs (Garey-Johnson-Tarjan 1976).

Pure Python 3 (stdlib only). 100%-verified planar combinatorial embeddings (V - E + F = 2).
Implements and benchmarks:
  - Rich library of classic non-Hamiltonian planar cubic graphs (Holton-McKay 38,
    TuttePair 40, Tutte 46, Grinberg 46, 2-connected V=14..34) & Hamiltonian twins
    (Prisms, Dodecahedron, HoltonMcKay-Twisted 38, Tutte-Twisted 46, RandPlanar, C60, HexGrids)
  - Mechanism P1: Grinberg's Theorem (1968) - mod-m & exact subset-sum DP over face degrees
  - Mechanism P2: Kasteleyn's Algorithm (FKT) - exact Pfaffian #PM in O(V^3), singular spectrum,
    and exact 2-factor cycle-count decomposition N_c(G) + Tait even 2-factors
  - Mechanism P3: Dual 2-Tree Partitioning Solver (on G*) vs Primal Backtracking vs
    CNF SAT-modulo-Subtours + 2D Betti-Energy Allosteric Local Search
  - Mechanism P4: Lipton-Tarjan O(sqrt(n)) Planar Separator vs 3-Regular Expanders,
    Exact Frontier Non-Crossing Profile DP (#HC), and Catalan Meander Matrix Rank Wall!
"""

import json
import math
import os
import random
import time
from collections import Counter, defaultdict, deque

# ==============================================================================
# PART 0: PLANAR MAP / COMBINATORIAL EMBEDDING CORE & VERIFICATION
# ==============================================================================

def extract_faces(rot):
    """Extract all faces from a clockwise (CW) rotation system.
    Turning right (prev in CW order around v) keeps the face interior on the right,
    so every bounded face is traversed CW (and the outer face CCW around the graph)."""
    visited = set()
    faces = []
    for u in sorted(rot.keys()):
        for v in rot[u]:
            if (u, v) in visited:
                continue
            face = []
            cu, cv = u, v
            while (cu, cv) not in visited:
                visited.add((cu, cv))
                face.append((cu, cv))
                nv = rot[cv]
                idx = nv.index(cu)
                nxt = nv[(idx - 1) % len(nv)]
                cu, cv = cv, nxt
            faces.append(face)
    return faces


def graph_metrics(rot):
    """Compute V, E, F, Euler char, vertex connectivity (1/2/3), girth, diameter, radius."""
    V = len(rot)
    assert set(rot.keys()) == set(range(V)), "Vertices must be 0..V-1"
    for u, nbrs in rot.items():
        assert len(nbrs) == 3, f"Vertex {u} has degree {len(nbrs)} != 3"
        assert len(set(nbrs)) == 3, f"Vertex {u} has parallel edges or self-loop"
        assert u not in nbrs, f"Self-loop at {u}"
        for v in nbrs:
            assert u in rot[v], f"Asymmetric edge {u}-{v}"
    E = 3 * V // 2
    faces = extract_faces(rot)
    F = len(faces)
    euler = V - E + F
    assert euler == 2, f"Not planar genus-0! V={V}, E={E}, F={F}, V-E+F={euler}"

    # Check connectivity, girth, diameter, radius
    girth = 999
    eccs = []
    for s in range(V):
        dist = [-1] * V
        par = [-1] * V
        dist[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for w in rot[u]:
                if dist[w] == -1:
                    dist[w] = dist[u] + 1
                    par[w] = u
                    q.append(w)
                elif par[u] != w:
                    girth = min(girth, dist[u] + dist[w] + 1)
        assert all(d >= 0 for d in dist), "Graph is disconnected!"
        eccs.append(max(dist))

    # Vertex connectivity (for cubic graphs, kappa in {1, 2, 3})
    kappa = 3
    # Check 1-cut
    for a in range(V):
        s = 1 if a == 0 else 0
        vis = {a, s}
        q = deque([s])
        while q:
            u = q.popleft()
            for w in rot[u]:
                if w not in vis:
                    vis.add(w)
                    q.append(w)
        if len(vis) < V:
            kappa = 1
            break
    if kappa == 3:
        for a in range(V):
            for b in range(a + 1, V):
                s = next(x for x in range(V) if x != a and x != b)
                vis = {a, b, s}
                q = deque([s])
                while q:
                    u = q.popleft()
                    for w in rot[u]:
                        if w not in vis:
                            vis.add(w)
                            q.append(w)
                if len(vis) < V:
                    kappa = 2
                    break
            if kappa == 2:
                break

    fdist = dict(sorted(Counter(len(f) for f in faces).items()))
    return {
        "V": V, "E": E, "F": F, "euler": euler,
        "kappa": kappa, "girth": girth,
        "diam": max(eccs), "rad": min(eccs),
        "faces": faces, "fdist": fdist,
    }


def fmt_fdist(fdist):
    return " ".join(f"{k}^{c}" for k, c in sorted(fdist.items()))


# ==============================================================================
# PART 1: AUTHENTIC PLANAR CUBIC GRAPH CONSTRUCTORS
# ==============================================================================

# Unique 16-vertex 3-connected planar cubic graph with forced Hamiltonian edges
# (found exhaustively among all 233 3-connected cubic planar graphs on 16 vertices;
# forced edges: (1,3), (4,6), (14,15); Tutte fragment = H16 \ {1}, top port = 3).
H16_TUTTE = {
    0: [10, 2, 14], 1: [5, 4, 3], 2: [3, 0, 13], 3: [1, 14, 2],
    4: [6, 1, 7], 5: [1, 13, 7], 6: [15, 4, 9], 7: [4, 5, 11],
    8: [10, 15, 9], 9: [6, 11, 8], 10: [0, 8, 12], 11: [9, 7, 12],
    12: [10, 11, 13], 13: [5, 2, 12], 14: [0, 3, 15], 15: [6, 8, 14],
}

K4_ROT = {0: [1, 2, 3], 1: [2, 0, 3], 2: [3, 0, 1], 3: [1, 0, 2]}


def relabel_rot(rot):
    keys = sorted(rot.keys())
    mp = {old: idx for idx, old in enumerate(keys)}
    return {mp[u]: [mp[w] for w in rot[u]] for u in keys}


def replace_vertices_with_tutte(base_rot, replacements):
    """Replace each (v_target, forced_nbr) in base_rot by a 15-vertex Tutte fragment
    oriented so its top port connects toward forced_nbr, preserving exact planarity."""
    cur = {u: list(ws) for u, ws in base_rot.items()}
    rem_h = [x for x in range(16) if x != 1]
    for v_target, forced_nbr in replacements:
        nbrs = cur[v_target]
        k = nbrs.index(forced_nbr)
        n0, n1, n2 = nbrs[k], nbrs[(k + 1) % 3], nbrs[(k + 2) % 3]
        base_id = max(cur.keys()) + 1
        placed = False
        for p1, p2 in ((4, 5), (5, 4)):
            cand = {u: list(ws) for u, ws in cur.items() if u != v_target}
            hmap = {x: base_id + i for i, x in enumerate(rem_h)}
            port_ext = {3: n0, p1: n1, p2: n2}
            for x in rem_h:
                cand[hmap[x]] = [port_ext[x] if w == 1 else hmap[w] for w in H16_TUTTE[x]]
            cand[n0][cand[n0].index(v_target)] = hmap[3]
            cand[n1][cand[n1].index(v_target)] = hmap[p1]
            cand[n2][cand[n2].index(v_target)] = hmap[p2]
            faces = extract_faces(cand)
            if len(cand) - 3 * len(cand) // 2 + len(faces) == 2:
                cur = cand
                placed = True
                break
        assert placed, f"Planar Tutte replacement failed at v={v_target}"
    return relabel_rot(cur)


def build_tutte_46():
    """Tutte's 1946 46-vertex 3-connected planar cubic non-Hamiltonian graph."""
    return replace_vertices_with_tutte(K4_ROT, [(1, 0), (2, 0), (3, 0)])


def build_tutte_twisted_46():
    """Hamiltonian twin of Tutte-46: rotate ONE Tutte fragment so its top port points
    at neighbor 1 instead of central vertex 0 (identical #PM = 960, V=46, E=69, F=25!)."""
    return replace_vertices_with_tutte(K4_ROT, [(3, 1), (1, 0), (2, 0)])


def build_grinberg_46():
    """Grinberg's 1968 46-vertex 3-connected planar cubic non-Hamiltonian graph.
    Faces: 21 pentagons, 3 octagons, 1 nonagon -> refuted in O(V) by Grinberg mod 3!"""
    rot = {}
    for i in range(9):
        c, s, m, a = i, 9 + i, 18 + i, 27 + i
        rot[c] = [s, (i - 1) % 9, (i + 1) % 9]
        rot[s] = [18 + i, 18 + (i - 1) % 9, c]
        rot[m] = [a, 9 + i, 9 + (i + 1) % 9]
    for k in range(3):
        a0, a1, a2 = 27 + 3 * k, 27 + 3 * k + 1, 27 + 3 * k + 2
        m0, m1, m2 = 18 + 3 * k, 18 + 3 * k + 1, 18 + 3 * k + 2
        xk, yk, zk = 36 + k, 39 + k, 42 + k
        z_prev = 42 + (k - 1) % 3
        x_next = 36 + (k + 1) % 3
        p = 45
        rot[a0] = [xk, m0, a1]
        rot[a1] = [a0, m1, a2]
        rot[a2] = [yk, a1, m2]
        rot[xk] = [z_prev, a0, yk]
        rot[yk] = [zk, xk, a2]
        rot[zk] = [p, yk, x_next]
    rot[45] = [42, 43, 44]
    return rot


def expand_face(rot, face, i, j):
    """Barnette-Grunbaum planar face-splitting expansion: adds 2 vertices, 3 edges,
    preserving planarity, 3-regularity, and 3-connectivity."""
    u1, v1 = face[i]
    u2, v2 = face[j]
    n = len(rot)
    a, b = n, n + 1
    new_rot = {k: list(v) for k, v in rot.items()}
    new_rot[u1][new_rot[u1].index(v1)] = a
    new_rot[v1][new_rot[v1].index(u1)] = a
    new_rot[u2][new_rot[u2].index(v2)] = b
    new_rot[v2][new_rot[v2].index(u2)] = b
    new_rot[a] = [u1, v1, b]
    new_rot[b] = [u2, v2, a]
    return new_rot


def build_base_v10_for_hm38():
    """Exact 10-vertex 3-connected planar cubic base graph (with forbidden HC edge pair
    (0,9) and (1,5)) whose 2-vertex Tutte expansion produces a 38-vertex Barnette-Bosak-
    Lederberg / Holton-McKay minimal 3-connected planar cubic non-Hamiltonian graph!"""
    # Build deterministically from K4 via 3 face splits and find the unique base with forbidden pair
    def canonical_key(rot):
        best = None
        for mirror in (False, True):
            for u0 in rot:
                for v0 in rot[u0]:
                    label = {u0: 0, v0: 1}
                    order = [u0, v0]
                    first_nbr = {u0: v0, v0: u0}
                    edges_seq = []
                    idx_ptr = 0
                    while idx_ptr < len(order):
                        u = order[idx_ptr]
                        idx_ptr += 1
                        nbrs = list(reversed(rot[u])) if mirror else rot[u]
                        k = nbrs.index(first_nbr[u])
                        row = []
                        for w in nbrs[k:] + nbrs[:k]:
                            if w not in label:
                                label[w] = len(order)
                                order.append(w)
                                first_nbr[w] = u
                            row.append(label[w])
                        edges_seq.append(tuple(row))
                    cand = tuple(edges_seq)
                    if best is None or cand < best:
                        best = cand
        return best

    def all_hc_edges(rot):
        n = len(rot)
        vis = [False] * n
        vis[0] = True
        path = [0]
        res = []
        def dfs(u, d):
            if d == n:
                if 0 in rot[u]:
                    res.append({(min(path[k], path[(k + 1) % n]), max(path[k], path[(k + 1) % n])) for k in range(n)})
                return
            for v in rot[u]:
                if not vis[v]:
                    vis[v] = True
                    path.append(v)
                    dfs(v, d + 1)
                    path.pop()
                    vis[v] = False
        dfs(0, 1)
        return res

    cur = {canonical_key(K4_ROT): K4_ROT}
    levels = {4: cur}
    for V in (6, 8, 10, 12):
        nxt = {}
        for r in cur.values():
            for face in extract_faces(r):
                L = len(face)
                for i in range(L):
                    for j in range(i + 1, L):
                        cand = expand_face(r, face, i, j)
                        if all(len(set(ws)) == 3 for ws in cand.values()):
                            k = canonical_key(cand)
                            if k not in nxt:
                                nxt[k] = cand
        cur = nxt
        levels[V] = cur

    found = {}
    for V in (10, 12):
        for r in levels[V].values():
            hcs = all_hc_edges(r)
            edges = [(u, v) for u in r for v in r[u] if u < v]
            for i in range(len(edges)):
                for j in range(i + 1, len(edges)):
                    e1, e2 = edges[i], edges[j]
                    if len({e1[0], e1[1], e2[0], e2[1]}) == 4:
                        if not any(e1 in c and e2 in c for c in hcs):
                            # Also find a compatible pair for Hamiltonian twisted twin!
                            good_pair = None
                            for c in hcs:
                                if e1 in c:
                                    # Find an edge at e2[0] that IS in c
                                    for w in r[e2[0]]:
                                        ew = (min(e2[0], w), max(e2[0], w))
                                        if ew in c and w != e1[0]:
                                            good_pair = (e1, (e2[0], w))
                                            break
                                if good_pair:
                                    break
                            found[V] = (r, e1, e2, good_pair)
                            break
                if V in found:
                    break
            if V in found:
                break
    return found


def build_prism(m):
    """m-gonal prism (V = 2m, E = 3m, F = m + 2), 3-connected Hamiltonian planar cubic."""
    rot = {}
    # Inner ring 0..m-1 (CCW), outer ring m..2m-1 (CCW)
    for i in range(m):
        u = i
        v = m + i
        # Around inner u: outward is v (East), CW is (i-1)%m (South), CCW is (i+1)%m (North)
        rot[u] = [v, (i - 1) % m, (i + 1) % m]
        # Around outer v: inward is u (West), CCW is m+(i+1)%m (North), CW is m+(i-1)%m (South)
        rot[v] = [m + (i - 1) % m, u, m + (i + 1) % m]
    return rot


def build_dodecahedron():
    """Exact Dodecahedron (V=20, E=30, F=12 pentagons)."""
    # Inner 5-cycle 0..4, mid-inner 5..9, mid-outer 10..14, outer 15..19
    rot = {}
    for i in range(5):
        c = i
        s = 5 + i
        m = 10 + i
        o = 15 + i
        rot[c] = [s, (i - 1) % 5, (i + 1) % 5]
        rot[s] = [10 + i, 10 + (i - 1) % 5, c]
        rot[m] = [o, 5 + i, 5 + (i + 1) % 5]
        rot[o] = [15 + (i - 1) % 5, m, 15 + (i + 1) % 5]
    return rot


def build_c60_fullerene():
    """Truncated Icosahedron / C60 Fullerene (V=60, E=90, F=32: 12 pentagons + 20 hexagons).
    Constructed by truncating every degree-5 vertex of the exact planar Icosahedron."""
    # Exact Icosahedron CW rotation system (12 vertices, all degree 5):
    # North pole 0, upper ring 1..5 (CCW), lower ring 6..10 (CCW, shifted +0.5), South pole 11
    ico = {}
    # Looking from outside north pole: upper ring 1..5 goes CW? Let's place 0 at center, 1..5 CCW around 0:
    # CW order around 0 is [5, 4, 3, 2, 1] -> wait: if 1..5 are at angles 2pi*i/5 (CCW), CW around 0 is [1,5,4,3,2]!
    ico[0] = [1, 5, 4, 3, 2]
    for i in range(5):
        u = 1 + i
        u_ccw = 1 + (i + 1) % 5
        u_cw = 1 + (i - 1) % 5
        l_ccw = 6 + i          # angle i + 0.5 (NE)
        l_cw = 6 + (i - 1) % 5 # angle i - 0.5 (SE)
        # Around u (at angle i): inward is 0 (West), CCW is u_ccw (N), NE is l_ccw, SE is l_cw, CW is u_cw (S)
        # CW order: N -> NE -> SE -> S -> W => [u_ccw, l_ccw, l_cw, u_cw, 0]
        ico[u] = [u_ccw, l_ccw, l_cw, u_cw, 0]
    for i in range(5):
        l = 6 + i
        l_ccw = 6 + (i + 1) % 5
        l_cw = 6 + (i - 1) % 5
        u_cw = 1 + i           # angle i (SW)
        u_ccw = 1 + (i + 1) % 5 # angle i + 1 (NW)
        # Around l (at angle i+0.5): outward is 11 (East), N is l_ccw, NW is u_ccw, SW is u_cw, S is l_cw
        # CW order: East -> S -> SW -> NW -> N => [11, l_cw, u_cw, u_ccw, l_ccw]
        ico[l] = [11, l_cw, u_cw, u_ccw, l_ccw]
    # Around south pole 11 (at infinity): 6..10 go CCW on plane => CW around infinity!
    ico[11] = [6, 7, 8, 9, 10]
    # Verify icosahedron Euler: 12 - 30 + 20 = 2
    assert len(extract_faces(ico)) == 20

    # Truncate every vertex u of ico into a 5-cycle of darts (u, v)!
    dart_id = {}
    idx = 0
    for u in range(12):
        for v in ico[u]:
            dart_id[(u, v)] = idx
            idx += 1
    rot = {}
    for u in range(12):
        nbrs = ico[u]
        for k in range(5):
            v = nbrs[k]
            v_cw = nbrs[(k + 1) % 5]
            v_ccw = nbrs[(k - 1) % 5]
            me = dart_id[(u, v)]
            ext = dart_id[(v, u)]
            nxt_cw = dart_id[(u, v_cw)]
            nxt_ccw = dart_id[(u, v_ccw)]
            # Standing on the small pentagon around u at corner (u,v):
            # Outward ray goes to ext=(v,u). Going CW around u goes to nxt_cw (to the right of outward ray!).
            # Going CCW around u goes to nxt_ccw (to the left of outward ray!).
            # So CW order around corner `me`: [ext, nxt_cw, nxt_ccw]!
            rot[me] = [ext, nxt_cw, nxt_ccw]
    return rot


def build_k23_nonham(branch_sizes):
    """Build 2-connected planar cubic non-Hamiltonian graph by replacing the 3 branches
    of K_{2,3} with planar 2-port cubic gadgets of even sizes (b0, b1, b2) >= 4.
    Total V = 2 + b0 + b1 + b2. Any cycle uses at most 2 of the 3 branches -> UNSAT!"""
    assert all(b >= 4 and b % 2 == 0 for b in branch_sizes)
    # 2-port planar cubic gadget of size b >= 4 (even):
    # Take a ladder / prism minus 1 edge: two parallel paths of length b/2:
    # top path t_0 - t_1 - ... - t_{k-1}, bottom path b_0 - b_1 - ... - b_{k-1} (k = b/2 >= 2)
    # Connect rungs t_i - b_i for i = 0..k-1, plus end-cap? Wait:
    # For k = 2 (b = 4, diamond): t0, t1, b0, b1: edges (t0,t1), (t0,b0), (t1,b1), (b0,b1), (t0,b1) -> wait t0 has deg 3, b1 has deg 3, t1 & b0 have deg 2 (ports)!
    # Better: for ANY even b = 2k >= 4:
    # Left port L = t_0 (deg 2 internally), right port R = b_{k-1} (deg 2 internally) if we add diagonal or extra chord?
    # Even cleaner! Put L = 0 (connects to u_left), R = b-1 (connects to u_right):
    # Make a cycle of b-2 vertices? Let's just start with diamond (4 vertices: L=0, a=1, c=2, R=3; edges (0,1),(0,2),(1,2),(1,3),(2,3))
    # and repeatedly subdivide two opposite edges (top edge and bottom edge) and add a vertical rung!
    # Check diamond (b=4):
    #   L=0 (CW: ext_L, a=1, c=2) -> wait: L on left, a on top, c on bottom, R on right!
    #   Edges: (0,1), (0,2), (1,2), (1,3), (2,3).
    #   Degrees: deg(0)=2 (+ext_L=3), deg(1)=3, deg(2)=3, deg(3)=2 (+ext_R=3)!
    #   Simple, planar, 2-connected!
    # For b = 2k >= 4 (k >= 2):
    #   Left port L, Right port R; top row t_1..t_{k-1}, bottom row d_1..d_{k-1} (total 2 + 2(k-1) = 2k = b vertices!)
    #   Edges:
    #     L -- t_1, L -- d_1
    #     R -- t_{k-1}, R -- d_{k-1}
    #     t_i -- t_{i+1} and d_i -- d_{i+1} for i = 1..k-2
    #     rungs t_i -- d_i for i = 1..k-1!
    #   Check degrees!
    #     L: ext_L, t_1, d_1 (deg 3!)
    #     R: ext_R, t_{k-1}, d_{k-1} (deg 3!)
    #     if k == 2: t_1 connects to L, R, d_1 (deg 3!); d_1 connects to L, R, t_1 (deg 3!)
    #     if k >= 3:
    #       t_1: L, t_2, d_1 (deg 3!)
    #       t_i (1<i<k-1): t_{i-1}, t_{i+1}, d_i (deg 3!)
    #       t_{k-1}: t_{k-2}, R, d_{k-1} (deg 3!)
    #       same for d_1..d_{k-1}!
    #   Check planarity: literally drawn in the plane (top row y=+1, bottom row y=-1, L at x=0, R at x=k)!
    #   CW rotation around each vertex in the 2D drawing:
    #     L (left, facing East): ext_L is West, t_1 is NE, d_1 is SE -> CW: [t_1, d_1, ext_L]
    #     R (right): ext_R is East, d_{k-1} is SW, t_{k-1} is NW -> CW: [ext_R, d_{k-1}, t_{k-1}]
    #     t_i (top): left_nbr is W, right_nbr is E, d_i is S -> CW: [right_nbr, d_i, left_nbr]
    #     d_i (bottom): left_nbr is W, right_nbr is E, t_i is N -> CW: [t_i, right_nbr, left_nbr]
    #   Now connect 3 parallel branches (top branch 0, mid branch 1, bot branch 2) between uL=0 and uR=1!
    #   Around uL (left): branches go to East (top=0, mid=1, bot=2) -> CW: [L0, L1, L2]
    #   Around uR (right): branches come from West (bot=2, mid=1, top=0) -> CW: [R2, R1, R0]
    rot = {}
    uL, uR = 0, 1
    nxt = 2
    Ls, Rs = [], []
    for b in branch_sizes:
        k = b // 2
        L = nxt; nxt += 1
        R = nxt; nxt += 1
        ts = [nxt + i for i in range(k - 1)]; nxt += k - 1
        ds = [nxt + i for i in range(k - 1)]; nxt += k - 1
        Ls.append(L)
        Rs.append(R)
        rot[L] = [ts[0], ds[0], uL]
        rot[R] = [uR, ds[-1], ts[-1]]
        for i in range(k - 1):
            left_t = L if i == 0 else ts[i - 1]
            right_t = R if i == k - 2 else ts[i + 1]
            rot[ts[i]] = [right_t, ds[i], left_t]
            left_d = L if i == 0 else ds[i - 1]
            right_d = R if i == k - 2 else ds[i + 1]
            rot[ds[i]] = [ts[i], right_d, left_d]
    rot[uL] = [Ls[0], Ls[1], Ls[2]]
    rot[uR] = [Rs[2], Rs[1], Rs[0]]
    return rot


def build_random_3conn_planar_cubic(V, seed=42):
    """Build a genuine random 3-connected planar cubic graph on V vertices (V even >= 6)
    by random non-adjacent Barnette-Grunbaum face expansions from K4."""
    assert V >= 6 and V % 2 == 0
    rng = random.Random(seed)
    rot = {k: list(v) for k, v in K4_ROT.items()}
    while len(rot) < V:
        faces = extract_faces(rot)
        # Prefer larger faces slightly to keep girth healthy and avoid degenerate trees of triangles
        weights = [len(f) ** 2 for f in faces]
        face = rng.choices(faces, weights=weights, k=1)[0]
        L = len(face)
        # Pick two edges of face (prefer non-adjacent if L >= 4)
        if L >= 4:
            pairs = [(i, j) for i in range(L) for j in range(i + 2, L) if not (i == 0 and j == L - 1)]
        else:
            pairs = [(i, j) for i in range(L) for j in range(i + 1, L)]
        i, j = rng.choice(pairs)
        cand = expand_face(rot, face, i, j)
        if all(len(set(ws)) == 3 for ws in cand.values()):
            rot = cand
    return rot


def build_planar_hexgrid_cubic(rows, cols):
    """Build a genuine 2D bulk planar cubic graph (brickwall / hexagonal grid patch
    closed cleanly along the boundary with NO wrap-around crossings -> exact genus 0!).
    Wait: take an R x C grid (R >= 2, C >= 4 even), where vertex (r, c) connects:
      - horizontally to (r, c-1) and (r, c+1) (for interior),
      - vertically in brickwall pattern: (r, c) connects to (r+1, c) when (r + c) % 2 == 0!
    To make EVERY boundary vertex degree 3 while staying strictly planar on the 2D sheet:
      - Require R >= 2 even, C >= 4 even.
      - Place vertices on a planar grid of R rows x C cols (V = R * C).
      - Horizontal edges along every row r: (r, c) -- (r, c+1) for c = 0..C-2.
      - Vertical edges between row r and r+1 (0 <= r < R-1):
          at c = 0 and c = C-1 (left/right borders): connect ALL pairs (r, 0)-(r+1, 0) if needed?
          Let's check degrees cleanly!
          Start with a standard (R) x (C) brickwall inside a rectangular boundary:
          - Every internal vertex (0 < r < R-1, 0 < c < C-1) has 2 horizontal edges + 1 vertical edge
            (going UP if (r+c)%2==1, going DOWN if (r+c)%2==0) => degree 3!
          - Top row (r=0, 0 < c < C-1): has 2 horizontal edges.
            If c is even: has vertical edge DOWN to (1, c) -> degree 3!
            If c is odd: needs 1 more edge! Pair consecutive odd columns (0, 2k+1) with (0, 2k+3)? No, arches cross?
            NO! Arches along the top edge connecting adjacent unmatched vertices (0, 1)-(0, 3) don't cross ANYTHING!
            Wait: check! Only EVEN columns go down; ODD columns are degree 2 -> if we just DON'T include unmatched top/bottom degree-2 vertices (i.e. contract them out, which just leaves a clean planar hexagonal lattice patch!), let's check exact coordinates!
    Even cleaner: build a planar brickwall cylinder (open at top & bottom, closed around the circumference = planar on the sphere!)
    Wait: a cylinder IS planar (embed concentric circles r=0..R-1 in the plane)!
    Check degrees on a concentric brickwall cylinder with R rings (R >= 2) and C vertices per ring (C >= 4 even):
      - Ring r (0 <= r < R) is a cycle of length C: (r, c) -- (r, (c+1)%C). (Gives degree 2 everywhere!)
      - Between ring r and ring r+1 (0 <= r < R-1): add spoke (r, c) -- (r+1, c) whenever (r + c) % 2 == 0!
      - Now check remaining degree-2 vertices!
        - Innermost ring r=0: vertices with c odd (C/2 vertices) still have degree 2!
        - Outermost ring r=R-1: vertices with (R-1+c) odd (C/2 vertices) still have degree 2!
        - Every intermediate ring 0 < r < R-1 has degree 3 EVERYWHERE!
      - Close the innermost ring (C/2 degree-2 vertices, require C/2 even or contract/pair adjacent ones in the inner disk!):
        Simply pair adjacent degree-2 vertices along the inner ring with non-crossing chords? Wait: adjacent unmatched vertices on r=0 are at c=1, 3, 5, ..., C-1!
        Connecting (0, 1)-(0, 3), (0, 5)-(0, 7), ... (when C % 4 == 0) creates ZERO crossings in the inner disk (just short chords around the inner polygon!) AND makes EVERY vertex on r=0 degree 3!
        Wait: if C = 4, (0,1)-(0,3) is a single chord -> works! If C = 8, (0,1)-(0,3) and (0,5)-(0,7) -> works!
        Wait: does connecting (0,1)-(0,3) create a parallel edge? No, 1 and 3 are distance 2 apart on the C-cycle (for C >= 6; for C=4 distance 2 is non-adjacent so still NO parallel edge!).
        AND symmetrically on the outermost ring r=R-1: connect consecutive unmatched vertices in pairs by non-crossing outer chords in the outer face!!
    Let's check V = R * C (with C divisible by 4, R >= 2), exact 2D planar coordinates -> exact CW rotation system -> V - E + F = 2 GUARANTEED!!"""
    assert rows >= 2 and cols >= 4 and cols % 4 == 0
    V = rows * cols
    def vid(r, c):
        return r * cols + (c % cols)

    # Place ring r at radius r + 1, angle 2*pi*c/cols (CCW around origin)
    # Build adjacency with explicit geometric angles for each edge so CW order is 100% automatic!
    adj_angles = defaultdict(list)
    # Concentric ring edges
    for r in range(rows):
        for c in range(cols):
            u = vid(r, c)
            v_ccw = vid(r, (c + 1) % cols)
            v_cw = vid(r, (c - 1) % cols)
            # Local frame at (r, c): outward = 0, CCW = +pi/2, inward = pi, CW = -pi/2
            adj_angles[u].append((math.pi / 2, v_ccw))
            adj_angles[u].append((-math.pi / 2, v_cw))
    # Radial spokes between r and r+1
    for r in range(rows - 1):
        for c in range(cols):
            if (r + c) % 2 == 0:
                u = vid(r, c)
                v = vid(r + 1, c)
                adj_angles[u].append((0.0, v))      # outward
                adj_angles[v].append((math.pi, u))  # inward
    # Close inner ring (r=0, c odd): pair (1,3), (5,7), ... inside inner disk (inward angle pi)
    inner_unmatched = [c for c in range(cols) if c % 2 == 1]
    for i in range(0, len(inner_unmatched), 2):
        c1, c2 = inner_unmatched[i], inner_unmatched[i + 1]
        u, v = vid(0, c1), vid(0, c2)
        adj_angles[u].append((math.pi, v))
        adj_angles[v].append((math.pi, u))
    # Close outer ring (r=rows-1, (rows-1+c) even? Wait: spokes from rows-2 to rows-1 exist when (rows-2+c)%2==0 => (rows-1+c)%2==1!
    # So unmatched vertices on rows-1 have (rows-1+c)%2 == 0!)
    outer_unmatched = [c for c in range(cols) if (rows - 1 + c) % 2 == 0]
    for i in range(0, len(outer_unmatched), 2):
        c1, c2 = outer_unmatched[i], outer_unmatched[i + 1]
        u, v = vid(rows - 1, c1), vid(rows - 1, c2)
        adj_angles[u].append((0.0, v))
        adj_angles[v].append((0.0, u))

    # Convert local angles (CCW from outward: -pi/2 (CW/South), 0 (East/out), +pi/2 (CCW/North), pi (West/in))
    # CW order around u is DECREASING angle! (pi -> +pi/2 -> 0 -> -pi/2)
    rot = {}
    for u in range(V):
        items = sorted(adj_angles[u], key=lambda x: -x[0])
        rot[u] = [v for _, v in items]
    return rot


def build_random_3reg_expander(V, seed=101):
    """Build a random simple 3-regular graph (generic non-planar expander baseline for Shield 3)."""
    assert V % 2 == 0 and V >= 6
    rng = random.Random(seed)
    for attempt in range(500):
        stubs = []
        for u in range(V):
            stubs.extend([u, u, u])
        rng.shuffle(stubs)
        adj = [set() for _ in range(V)]
        ok = True
        for i in range(0, len(stubs), 2):
            u, v = stubs[i], stubs[i + 1]
            if u == v or v in adj[u]:
                ok = False
                break
            adj[u].add(v)
            adj[v].add(u)
        if not ok:
            continue
        # Check connected
        vis = {0}
        q = deque([0])
        while q:
            u = q.popleft()
            for w in adj[u]:
                if w not in vis:
                    vis.add(w)
                    q.append(w)
        if len(vis) == V:
            return {u: sorted(adj[u]) for u in range(V)}
    raise RuntimeError("Failed to sample random 3-regular graph")


# ==============================================================================
# PART 2: MECHANISM P1 - GRINBERG'S THEOREM (1968)
# ==============================================================================

def check_grinberg(V, faces):
    """Check Grinberg's necessary condition: sum_{f in I} (deg(f) - 2) = V - 2.
    Returns modular obstructions (mod 3 and any mod 2..12) AND exact DP count of
    face subsets I satisfying Grinberg's integer equation!"""
    weights = [len(f) - 2 for f in faces]
    target = V - 2
    assert sum(weights) == 2 * target

    # 1. Modular checks m = 2..12
    mod_refuted = []
    for m in range(2, 13):
        reach = 1  # bitmask of reachable sums mod m
        mask = (1 << m) - 1
        for w in weights:
            wm = w % m
            if wm != 0:
                shifted = ((reach << wm) | (reach >> (m - wm))) & mask
                reach |= shifted
        if not ((reach >> (target % m)) & 1):
            mod_refuted.append(m)

    # 2. Exact Subset-Sum DP: count subsets I with sum(w_f) == target
    dp = [0] * (target + 1)
    dp[0] = 1
    for w in weights:
        if w <= target:
            for s in range(target, w - 1, -1):
                dp[s] += dp[s - w]
    exact_solutions = dp[target] // 2  # divide by 2 for inside/outside symmetry

    return {
        "mod3_refuted": 3 in mod_refuted,
        "mod_refuted_list": mod_refuted,
        "exact_solutions": exact_solutions,
        "grinberg_refutes": exact_solutions == 0,
    }


# ==============================================================================
# PART 3: MECHANISM P2 - KASTELEYN (FKT) PFAFFIAN, SPECTRUM & 2-FACTORS
# ==============================================================================

def bareiss_det(M):
    """Exact fraction-free integer determinant via Bareiss algorithm in O(n^3)."""
    n = len(M)
    A = [row[:] for row in M]
    sign = 1
    prev_pivot = 1
    for k in range(n - 1):
        if A[k][k] == 0:
            piv = None
            for i in range(k + 1, n):
                if A[i][k] != 0:
                    piv = i
                    break
            if piv is None:
                return 0
            A[k], A[piv] = A[piv], A[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                A[i][j] = (A[k][k] * A[i][j] - A[i][k] * A[k][j]) // prev_pivot
        prev_pivot = A[k][k]
    return sign * A[n - 1][n - 1]


def jacobi_eigenvalues_symmetric(A, max_iter=5000, tol=1e-11):
    """Compute all real eigenvalues of symmetric matrix A via cyclic Jacobi rotations."""
    n = len(A)
    M = [[float(A[i][j]) for j in range(n)] for i in range(n)]
    for _ in range(max_iter):
        # Find largest off-diagonal element
        max_val = 0.0
        p, q = 0, 1
        for i in range(n):
            row = M[i]
            for j in range(i + 1, n):
                av = abs(row[j])
                if av > max_val:
                    max_val = av
                    p, q = i, j
        if max_val < tol:
            break
        app, aqq, apq = M[p][p], M[q][q], M[p][q]
        if abs(app - aqq) < 1e-15:
            theta = math.pi / 4.0 if apq > 0 else -math.pi / 4.0
        else:
            tau = (aqq - app) / (2.0 * apq)
            t = (1.0 if tau >= 0 else -1.0) / (abs(tau) + math.sqrt(1.0 + tau * tau))
            theta = math.atan(t)
        c = math.cos(theta)
        s = math.sin(theta)
        for i in range(n):
            if i != p and i != q:
                mip, miq = M[i][p], M[i][q]
                M[i][p] = M[p][i] = c * mip - s * miq
                M[i][q] = M[q][i] = s * mip + c * miq
        M[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        M[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        M[p][q] = M[q][p] = 0.0
    return sorted(M[i][i] for i in range(n))


def kasteleyn_fkt(rot, compute_spectrum=False):
    """Exact Kasteleyn (FKT) algorithm for #PM on any 2-connected planar graph.
    Verifies 100% of bounded faces have odd CW edge count."""
    t0 = time.perf_counter()
    n = len(rot)
    faces = extract_faces(rot)
    F = len(faces)
    dart_face = {}
    for fi, face in enumerate(faces):
        for (u, v) in face:
            dart_face[(u, v)] = fi

    # Primal spanning tree T
    T_edges = set()
    vis = {0}
    q = deque([0])
    while q:
        u = q.popleft()
        for v in rot[u]:
            if v not in vis:
                vis.add(v)
                q.append(v)
                T_edges.add((min(u, v), max(u, v)))

    # Dual cotree T*
    dual_adj = [[] for _ in range(F)]
    for u in rot:
        for v in rot[u]:
            if u < v and (u, v) not in T_edges:
                f1, f2 = dart_face[(u, v)], dart_face[(v, u)]
                dual_adj[f1].append((f2, (u, v)))
                dual_adj[f2].append((f1, (u, v)))

    f_out = max(range(F), key=lambda fi: len(faces[fi]))
    parent_face = {f_out: None}
    parent_edge = {}
    order = []
    q = deque([f_out])
    while q:
        f = q.popleft()
        order.append(f)
        for nf, e in dual_adj[f]:
            if nf not in parent_face:
                parent_face[nf] = f
                parent_edge[nf] = e
                q.append(nf)
    assert len(order) == F, "Dual cotree must span all faces"

    orient = {e: e for e in T_edges}
    for f in reversed(order):
        if f == f_out:
            continue
        pe = parent_edge[f]
        cw_cnt = 0
        pe_dir = None
        for (u, v) in faces[f]:
            ek = (min(u, v), max(u, v))
            if ek == pe:
                pe_dir = (u, v)
            elif orient[ek] == (u, v):
                cw_cnt += 1
        assert pe_dir is not None
        orient[pe] = pe_dir if cw_cnt % 2 == 0 else (pe_dir[1], pe_dir[0])

    # 100% verification of every bounded face
    verified_faces = 0
    for fi, face in enumerate(faces):
        if fi == f_out:
            continue
        cw_cnt = sum(1 for (u, v) in face if orient[(min(u, v), max(u, v))] == (u, v))
        assert cw_cnt % 2 == 1, f"Pfaffian verification failed on face {fi}: cw={cw_cnt}"
        verified_faces += 1

    K = [[0] * n for _ in range(n)]
    for _, (u, v) in orient.items():
        K[u][v] = 1
        K[v][u] = -1
    detK = bareiss_det(K)
    pm = math.isqrt(detK)
    assert pm * pm == detK, f"det(K)={detK} is not a perfect square"
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    spec = None
    if compute_spectrum:
        # Compute K^T K = -K^2 (symmetric PSD, eigenvalues = lambda_j^2 with multiplicity 2)
        KtK = [[sum(K[k][i] * K[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
        evals = jacobi_eigenvalues_symmetric(KtK)
        # Pair eigenvalues (each appears twice)
        svals = [math.sqrt(max(0.0, 0.5 * (evals[2 * i] + evals[2 * i + 1]))) for i in range(n // 2)]
        prod_check = 1.0
        for s in svals:
            prod_check *= s
        # Spectral entropy of normalized singular values
        tot = sum(svals)
        ent = -sum((s / tot) * math.log(s / tot) for s in svals if s > 1e-12)
        spec = {
            "svals": svals,
            "lam_min": svals[0],
            "lam_max": svals[-1],
            "prod_err": abs(prod_check - pm) / max(1, pm),
            "entropy": ent,
        }

    return {
        "pm": pm,
        "verified_bounded_faces": verified_faces,
        "time_ms": elapsed_ms,
        "spectrum": spec,
    }


def enumerate_2factors(rot, max_pm=30000):
    """Exact enumeration of ALL perfect matchings (= 2-factors in a cubic graph) when
    #PM <= max_pm. Computes exact cycle-count histogram N_c(G) and count of even 2-factors
    (which correspond to Tait 3-edge-colorings!)."""
    n = len(rot)
    adj = [rot[i] for i in range(n)]
    matched = [False] * n
    mate = [-1] * n
    cycle_hist = Counter()
    even_2factors = 0
    total_pm = 0

    def analyze_2factor():
        nonlocal even_2factors
        vis = [False] * n
        num_cycles = 0
        all_even = True
        for start in range(n):
            if vis[start]:
                continue
            num_cycles += 1
            cur = start
            prev = -1
            clen = 0
            while True:
                vis[cur] = True
                clen += 1
                # Pick a non-matching neighbor != prev
                nxt = -1
                for w in adj[cur]:
                    if w != mate[cur] and w != prev:
                        nxt = w
                        break
                if nxt == start:
                    break
                prev, cur = cur, nxt
            if clen % 2 == 1:
                all_even = False
        cycle_hist[num_cycles] += 1
        if all_even:
            even_2factors += 1

    def backtrack(unmatched_cnt):
        nonlocal total_pm
        if total_pm > max_pm:
            return
        if unmatched_cnt == 0:
            total_pm += 1
            analyze_2factor()
            return
        # Pick unmatched vertex with fewest unmatched neighbors (MRV -> instant pruning!)
        best_u = -1
        best_deg = 4
        for u in range(n):
            if not matched[u]:
                d = sum(1 for w in adj[u] if not matched[w])
                if d == 0:
                    return
                if d < best_deg:
                    best_deg = d
                    best_u = u
                    if d == 1:
                        break
        u = best_u
        matched[u] = True
        for w in adj[u]:
            if not matched[w]:
                matched[w] = True
                mate[u] = w
                mate[w] = u
                backtrack(unmatched_cnt - 2)
                matched[w] = False
                if total_pm > max_pm:
                    break
        matched[u] = False

    backtrack(n)
    if total_pm > max_pm:
        return None
    return {
        "total_pm": total_pm,
        "cycle_hist": dict(sorted(cycle_hist.items())),
        "N1_hc": cycle_hist.get(1, 0),
        "N2": cycle_hist.get(2, 0),
        "even_2factors": even_2factors,
    }


# ==============================================================================
# PART 4: MECHANISM P3 - DUAL 2-TREE SOLVER vs PRIMAL vs CNF-SAT vs BETTI SA
# ==============================================================================

def build_dual_multigraph(rot):
    """Build exact dual planar multigraph G* (preserving edge multiplicities for 2-connected G)
    and mapping from each dual edge to its primal edge."""
    faces = extract_faces(rot)
    F = len(faces)
    dart_face = {}
    for fi, face in enumerate(faces):
        for (u, v) in face:
            dart_face[(u, v)] = fi
    # Dual adjacency with multiplicities and primal edge references
    dual_adj = [defaultdict(int) for _ in range(F)]
    primal_edges = []
    for u in rot:
        for v in rot[u]:
            if u < v:
                f1, f2 = dart_face[(u, v)], dart_face[(v, u)]
                dual_adj[f1][f2] += 1
                dual_adj[f2][f1] += 1
                primal_edges.append((u, v, f1, f2))
    return F, faces, dual_adj, primal_edges


def verify_hamiltonian_cycle(rot, cyc_edges):
    n = len(rot)
    if len(cyc_edges) != n:
        return False
    deg = [0] * n
    adj = [[] for _ in range(n)]
    for u, v in cyc_edges:
        if v not in rot[u]:
            return False
        deg[u] += 1
        deg[v] += 1
        adj[u].append(v)
        adj[v].append(u)
    if any(d != 2 for d in deg):
        return False
    vis = {0}
    q = deque([0])
    while q:
        u = q.popleft()
        for w in adj[u]:
            if w not in vis:
                vis.add(w)
                q.append(w)
    return len(vis) == n


def solve_dual_2tree(rot, use_grinberg_bound=False):
    """Exact Hamiltonian Cycle solver directly in Dual 2-Tree Partitioning space G*!
    A 2-coloring (R, B) of F = V/2 + 2 faces is a Hamiltonian cycle iff BOTH G*[R] and G*[B]
    are trees (connected & acyclic multigraphs).
    Topological pruning at every node:
      1. Multi-edges force opposite colors;
      2. DSU cycle-forbidding: any unassigned u with >=2 neighbors in the SAME color component
         cannot take that color -> forced opposite;
      3. Global connectivity check: all colored vertices of color c must be mutually reachable
         inside G*[Color(c) U Unassigned];
      4. Articulation-point forcing: any unassigned u separating two c-vertices in G*[c U Unassigned]
         is FORCED to take color c!
      (Optional: Grinberg face-weight bound sum_{f in R} (deg(f)-2) == V-2)."""
    t0 = time.perf_counter()
    V = len(rot)
    F, faces, dual_adj, primal_edges = build_dual_multigraph(rot)
    f_weights = [len(f) - 2 for f in faces]
    target_w = V - 2
    nbr_list = [list(dual_adj[f].keys()) for f in range(F)]
    multi_nbrs = [[w for w, mult in dual_adj[f].items() if mult >= 2] for f in range(F)]

    # Color: -1 unassigned, 0 Red, 1 Blue
    # Symmetry breaking: fix highest-degree face = Red (0)
    f0 = max(range(F), key=lambda f: len(faces[f]))

    stats = {"branches": 0, "propagations": 0, "prunes_cycle": 0, "prunes_conn": 0}
    solution = [None]

    def get_components(colors, c):
        """Return component ID array for vertices currently colored c, and count of comps."""
        comp = [-1] * F
        cid = 0
        for u in range(F):
            if colors[u] == c and comp[u] == -1:
                q = deque([u])
                comp[u] = cid
                while q:
                    x = q.popleft()
                    for y in nbr_list[x]:
                        if colors[y] == c and comp[y] == -1:
                            comp[y] = cid
                            q.append(y)
                cid += 1
        return comp, cid

    def check_and_force_connectivity(colors, c):
        """Check if all c-vertices are connected in G*[c U Unassigned],
        and return unassigned articulation vertices that MUST be colored c."""
        c_verts = [u for u in range(F) if colors[u] == c]
        if len(c_verts) <= 1:
            return True, []
        # BFS from c_verts[0] over allowed vertices (color c or -1)
        vis = [False] * F
        q = deque([c_verts[0]])
        vis[c_verts[0]] = True
        seen_c = 1
        while q:
            u = q.popleft()
            for w in nbr_list[u]:
                if not vis[w] and colors[w] != (1 - c):
                    vis[w] = True
                    if colors[w] == c:
                        seen_c += 1
                    q.append(w)
        if seen_c < len(c_verts):
            return False, []
        # Articulation forcing via Tarjan's DFS on G*[c U Unassigned] (fast O(F)!)
        disc = [-1] * F
        low = [0] * F
        sub_has_c = [False] * F
        forced = []
        timer = [0]

        def dfs_art(u, par):
            disc[u] = low[u] = timer[0]
            timer[0] += 1
            has_c = (colors[u] == c)
            is_cut_for_c = False
            for w in nbr_list[u]:
                if colors[w] == (1 - c) or w == par:
                    continue
                if disc[w] == -1:
                    child_c = dfs_art(w, u)
                    if child_c:
                        has_c = True
                    if low[w] >= disc[u] and child_c:
                        is_cut_for_c = True
                    if low[w] < low[u]:
                        low[u] = low[w]
                else:
                    if disc[w] < low[u]:
                        low[u] = disc[w]
            if par != -1 and colors[u] == -1 and is_cut_for_c:
                forced.append(u)
            return has_c

        dfs_art(c_verts[0], -1)
        return True, forced

    def assign(colors, u, c):
        """Assign colors[u] = c and check immediate cycle / multi-edge violation."""
        if colors[u] == c:
            return True
        if colors[u] == (1 - c):
            return False
        # Multi-edge check
        for w in multi_nbrs[u]:
            if colors[w] == c:
                stats["prunes_cycle"] += 1
                return False
        # Check if u has >=2 neighbors in the SAME c-component (would create a cycle!)
        c_nbrs = [w for w in nbr_list[u] if colors[w] == c]
        if len(c_nbrs) >= 2:
            # Check connectivity among c_nbrs in current G*[c]
            comp, _ = get_components(colors, c)
            seen_comps = set()
            for w in c_nbrs:
                if comp[w] in seen_comps:
                    stats["prunes_cycle"] += 1
                    return False
                seen_comps.add(comp[w])
        colors[u] = c
        return True

    def propagate(colors):
        changed = True
        while changed:
            changed = False
            if use_grinberg_bound:
                rw = sum(f_weights[u] for u in range(F) if colors[u] == 0)
                rem = sum(f_weights[u] for u in range(F) if colors[u] == -1)
                if rw > target_w or rw + rem < target_w:
                    return False
            # 1. Multi-edge & Cycle forcing for both colors
            for c in (0, 1):
                comp, _ = get_components(colors, c)
                for u in range(F):
                    if colors[u] != -1:
                        continue
                    # Multi-edge to color c -> must be 1-c
                    if any(colors[w] == c for w in multi_nbrs[u]):
                        if not assign(colors, u, 1 - c):
                            return False
                        stats["propagations"] += 1
                        changed = True
                        continue
                    # >=2 neighbors in same c-component -> must be 1-c
                    seen_c = set()
                    conflict = False
                    for w in nbr_list[u]:
                        if colors[w] == c:
                            if comp[w] in seen_c:
                                conflict = True
                                break
                            seen_c.add(comp[w])
                    if conflict:
                        if not assign(colors, u, 1 - c):
                            return False
                        stats["propagations"] += 1
                        changed = True
            # 2. Global connectivity & articulation forcing for both colors
            for c in (0, 1):
                ok, forced = check_and_force_connectivity(colors, c)
                if not ok:
                    stats["prunes_conn"] += 1
                    return False
                for u in forced:
                    if colors[u] == -1:
                        if not assign(colors, u, c):
                            return False
                        stats["propagations"] += 1
                        changed = True
        return True

    def dfs(colors):
        if solution[0] is not None:
            return
        if not propagate(colors):
            return
        # Check if all assigned
        unassigned = [u for u in range(F) if colors[u] == -1]
        if not unassigned:
            # Verify both trees non-empty and single component
            for c in (0, 1):
                _, cnt = get_components(colors, c)
                if cnt != 1:
                    return
            # Extract primal cycle edges
            cyc = [(u, v) for (u, v, f1, f2) in primal_edges if colors[f1] != colors[f2]]
            assert verify_hamiltonian_cycle(rot, cyc), "Dual 2-tree solution failed HC verification!"
            solution[0] = (colors[:], cyc)
            return

        # Branching heuristic: unassigned vertex with most colored neighbors (tie-break: highest degree)
        u = max(unassigned, key=lambda x: (sum(1 for w in nbr_list[x] if colors[w] != -1), len(nbr_list[x])))
        stats["branches"] += 1
        # Try Red then Blue (or color with fewer current vertices)
        for c in (0, 1):
            nxt = colors[:]
            if assign(nxt, u, c):
                dfs(nxt)
                if solution[0] is not None:
                    return

    init_colors = [-1] * F
    init_colors[f0] = 0
    dfs(init_colors)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "sat": solution[0] is not None,
        "branches": stats["branches"],
        "propagations": stats["propagations"],
        "prunes_cycle": stats["prunes_cycle"],
        "prunes_conn": stats["prunes_conn"],
        "time_ms": elapsed_ms,
        "cycle": solution[0][1] if solution[0] else None,
    }


def solve_primal_hc(rot, max_branches=200000):
    """Primal Hamiltonian Cycle backtracking solver with forced-edge degree-2 propagation
    and subtour rejection (standard edge-state solver for fair comparison against Dual 2-Tree)."""
    t0 = time.perf_counter()
    n = len(rot)
    edges = []
    inc = [[] for _ in range(n)]
    for u in range(n):
        for v in rot[u]:
            if u < v:
                eid = len(edges)
                edges.append((u, v))
                inc[u].append(eid)
                inc[v].append(eid)
    m = len(edges)
    # State of each edge: -1 undecided, 1 IN cycle, 0 OUT of cycle
    stats = {"branches": 0, "propagations": 0, "timeout": False}
    solution = [None]

    def propagate_and_check(state):
        in_deg = [0] * n
        out_deg = [0] * n
        for eid, (u, v) in enumerate(edges):
            s = state[eid]
            if s == 1:
                in_deg[u] += 1
                in_deg[v] += 1
            elif s == 0:
                out_deg[u] += 1
                out_deg[v] += 1
        q = deque(range(n))
        while q:
            u = q.popleft()
            if in_deg[u] > 2 or out_deg[u] > 1:
                return False
            if in_deg[u] == 2:
                for eid in inc[u]:
                    if state[eid] == -1:
                        state[eid] = 0
                        stats["propagations"] += 1
                        a, b = edges[eid]
                        out_deg[a] += 1
                        out_deg[b] += 1
                        q.append(a); q.append(b)
            elif out_deg[u] == 1:
                for eid in inc[u]:
                    if state[eid] == -1:
                        state[eid] = 1
                        stats["propagations"] += 1
                        a, b = edges[eid]
                        in_deg[a] += 1
                        in_deg[b] += 1
                        q.append(a); q.append(b)
        # Check for premature subtours among IN edges
        vis = [False] * n
        adj_in = [[] for _ in range(n)]
        in_cnt = 0
        for eid, (u, v) in enumerate(edges):
            if state[eid] == 1:
                adj_in[u].append(v)
                adj_in[v].append(u)
                in_cnt += 1
        for s in range(n):
            if vis[s] or len(adj_in[s]) == 0:
                continue
            # Traverse component of IN edges
            comp = []
            st = [s]
            vis[s] = True
            all_deg2 = True
            while st:
                x = st.pop()
                comp.append(x)
                if len(adj_in[x]) != 2:
                    all_deg2 = False
                for y in adj_in[x]:
                    if not vis[y]:
                        vis[y] = True
                        st.append(y)
            if all_deg2 and len(comp) < n:
                return False  # premature subtour!
        return True

    def dfs(state):
        if solution[0] is not None or stats["timeout"]:
            return
        if not propagate_and_check(state):
            return
        # Find undecided edge incident to a vertex with in_deg == 1 (extends active path!)
        in_deg = [0] * n
        for eid, (u, v) in enumerate(edges):
            if state[eid] == 1:
                in_deg[u] += 1
                in_deg[v] += 1
        pick = -1
        for eid, (u, v) in enumerate(edges):
            if state[eid] == -1:
                if in_deg[u] == 1 or in_deg[v] == 1:
                    pick = eid
                    break
                if pick == -1:
                    pick = eid
        if pick == -1:
            cyc = [edges[eid] for eid in range(m) if state[eid] == 1]
            if verify_hamiltonian_cycle(rot, cyc):
                solution[0] = cyc
            return
        if stats["branches"] >= max_branches:
            stats["timeout"] = True
            return
        stats["branches"] += 1
        for val in (1, 0):
            nxt = state[:]
            nxt[pick] = val
            dfs(nxt)
            if solution[0] is not None or stats["timeout"]:
                return

    # Symmetry breaking: at vertex 0, exclude edge 0 OR include edge 0? Just fix edge inc[0][0]=1 and inc[0][1]=1 or branch cleanly
    init = [-1] * m
    dfs(init)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "sat": solution[0] is not None,
        "timeout": stats["timeout"],
        "branches": stats["branches"],
        "propagations": stats["propagations"],
        "time_ms": elapsed_ms,
    }


def solve_cnf_sat_hc(rot, max_decisions=50000):
    """Pure CNF DPLL + Lazy Subtour-Elimination Clauses (SAT-modulo-Cycles).
    Variables: x_1..x_E for edges.
    Static CNF: for each vertex v with 3 edges (a,b,c), exact-2-of-3:
      (a v b), (a v c), (b v c), (~a v ~b v ~c).
    Whenever a partial/total assignment closes a subtour S of length < V, learn the
    pure CNF blocking clause: (v_{e in S} ~x_e) and backtrack!"""
    t0 = time.perf_counter()
    n = len(rot)
    edges = []
    inc = [[] for _ in range(n)]
    for u in range(n):
        for v in rot[u]:
            if u < v:
                eid = len(edges) + 1  # 1-indexed SAT vars
                edges.append((u, v))
                inc[u].append(eid)
                inc[v].append(eid)
    m = len(edges)
    clauses = []
    for u in range(n):
        a, b, c = inc[u]
        clauses.append([a, b])
        clauses.append([a, c])
        clauses.append([b, c])
        clauses.append([-a, -b, -c])

    # Watch/occurrence lists for fast unit propagation
    stats = {"decisions": 0, "learned_subtours": 0, "timeout": False}
    solution = [None]

    def find_subtour(val):
        adj_in = [[] for _ in range(n)]
        for eid, (u, v) in enumerate(edges, 1):
            if val[eid] == 1:
                adj_in[u].append((v, eid))
                adj_in[v].append((u, eid))
        vis = [False] * n
        for s in range(n):
            if vis[s] or len(adj_in[s]) == 0:
                continue
            comp_v = []
            comp_e = set()
            st = [s]
            vis[s] = True
            all_deg2 = True
            while st:
                x = st.pop()
                comp_v.append(x)
                if len(adj_in[x]) != 2:
                    all_deg2 = False
                for y, eid in adj_in[x]:
                    comp_e.add(eid)
                    if not vis[y]:
                        vis[y] = True
                        st.append(y)
            if all_deg2 and len(comp_v) < n:
                return sorted(comp_e)
        return None

    def unit_propagate(val):
        changed = True
        while changed:
            changed = False
            for cl in clauses:
                sat = False
                unset_lit = 0
                unset_cnt = 0
                for lit in cl:
                    v = val[abs(lit)]
                    if (lit > 0 and v == 1) or (lit < 0 and v == 0):
                        sat = True
                        break
                    if v == -1:
                        unset_lit = lit
                        unset_cnt += 1
                if not sat:
                    if unset_cnt == 0:
                        return False
                    if unset_cnt == 1:
                        val[abs(unset_lit)] = 1 if unset_lit > 0 else 0
                        changed = True
        return True

    def dpll(val):
        if solution[0] is not None or stats["timeout"]:
            return
        if not unit_propagate(val):
            return
        sub = find_subtour(val)
        if sub is not None:
            # Learn CNF blocking clause for this subtour!
            if len(clauses) < 4000:
                clauses.append([-eid for eid in sub])
            stats["learned_subtours"] += 1
            return
        # Pick unassigned var (prefer edge incident to a vertex with 1 true edge, or first unset)
        pick = -1
        for eid in range(1, m + 1):
            if val[eid] == -1:
                pick = eid
                break
        if pick == -1:
            cyc = [edges[eid - 1] for eid in range(1, m + 1) if val[eid] == 1]
            if verify_hamiltonian_cycle(rot, cyc):
                solution[0] = cyc
            return
        if stats["decisions"] >= max_decisions:
            stats["timeout"] = True
            return
        stats["decisions"] += 1
        for assign_v in (1, 0):
            nxt = val[:]
            nxt[pick] = assign_v
            dpll(nxt)
            if solution[0] is not None or stats["timeout"]:
                return

    val = [-1] * (m + 1)
    dpll(val)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "sat": solution[0] is not None,
        "timeout": stats["timeout"],
        "decisions": stats["decisions"],
        "learned_subtours": stats["learned_subtours"],
        "static_clauses": 4 * n,
        "vars": m,
        "time_ms": elapsed_ms,
    }


def betti_energy_local_search(rot, restarts=12, steps=1200, seed=7):
    """2D Dual-Tree Allosteric / Betti-Energy Local Search on G*.
    Minimizes topological defect:
      E(R, B) = beta1(R) + beta1(B) + (beta0(R) - 1) + (beta0(B) - 1)
    with exact identity: E(R, B) == 0 iff (R, B) is a Dual 2-Tree (Hamiltonian Cycle!)."""
    rng = random.Random(seed)
    F, faces, dual_adj, primal_edges = build_dual_multigraph(rot)

    def energy(colors):
        # Compute beta0 and beta1 for both R (0) and B (1) in multigraph G*
        tot_e = 0
        for c in (0, 1):
            verts = [u for u in range(F) if colors[u] == c]
            if not verts:
                return 999
            vis = set()
            b0 = 0
            ecnt_twice = 0
            for u in verts:
                for w, mult in dual_adj[u].items():
                    if colors[w] == c:
                        ecnt_twice += mult
                if u not in vis:
                    b0 += 1
                    q = deque([u])
                    vis.add(u)
                    while q:
                        x = q.popleft()
                        for y in dual_adj[x]:
                            if colors[y] == c and y not in vis:
                                vis.add(y)
                                q.append(y)
            ecnt = ecnt_twice // 2
            b1 = ecnt - len(verts) + b0
            tot_e += b1 + (b0 - 1)
        return tot_e

    best_e = 999
    hits_zero = 0
    for r in range(restarts):
        colors = [rng.randint(0, 1) for _ in range(F)]
        if sum(colors) == 0:
            colors[0] = 1
        elif sum(colors) == F:
            colors[0] = 0
        cur_e = energy(colors)
        if cur_e < best_e:
            best_e = cur_e
        if cur_e == 0:
            hits_zero += 1
            continue
        T_start, T_end = 2.0, 0.08
        for step in range(steps):
            T = T_start * ((T_end / T_start) ** (step / steps))
            u = rng.randrange(F)
            colors[u] ^= 1
            ne = energy(colors)
            de = ne - cur_e
            if de <= 0 or rng.random() < math.exp(-de / T):
                cur_e = ne
                if cur_e < best_e:
                    best_e = cur_e
                if cur_e == 0:
                    hits_zero += 1
                    break
            else:
                colors[u] ^= 1
    return {"min_energy": best_e, "hits_zero": hits_zero, "restarts": restarts}


# ==============================================================================
# PART 5: MECHANISM P4 - PLANAR SEPARATOR, FRONTIER DP & CATALAN MEANDER RANK
# ==============================================================================

def find_balanced_separator(adj):
    """Find the best balanced vertex separator S and balanced edge cut E(A, B)
    (with |A|, |B| <= ceil(2*V/3)) via BFS-layering from every root vertex
    (Lipton-Tarjan BFS-level separator + greedy boundary refinement)."""
    V = len(adj)
    max_part = (2 * V) // 3
    best_vsep = V
    best_ecut = 3 * V

    for root in range(V):
        # BFS order & layers
        dist = [-1] * V
        dist[root] = 0
        order = [root]
        q = deque([root])
        while q:
            u = q.popleft()
            for w in adj[u]:
                if dist[w] == -1:
                    dist[w] = dist[u] + 1
                    order.append(w)
                    q.append(w)
        # Sweep prefixes of BFS order (balanced cuts between V/3 and 2V/3)
        in_A = [False] * V
        cut_edges = 0
        # Also track boundary vertices in A (those with a neighbor in B)
        for idx, u in enumerate(order):
            in_A[u] = True
            for w in adj[u]:
                if in_A[w]:
                    cut_edges -= 1
                else:
                    cut_edges += 1
            szA = idx + 1
            szB = V - szA
            if szA <= max_part and szB <= max_part:
                if cut_edges < best_ecut:
                    best_ecut = cut_edges
                # Vertex separator = boundary of A (or boundary of B, whichever is smaller!)
                bA = sum(1 for x in order[:szA] if any(not in_A[y] for y in adj[x]))
                bB = sum(1 for x in order[szA:] if any(in_A[y] for y in adj[x]))
                vsep = min(bA, bB)
                if vsep < best_vsep:
                    best_vsep = vsep

        # Also test single BFS layer as vertex separator
        layers = defaultdict(list)
        for u, d in enumerate(dist):
            layers[d].append(u)
        cum = 0
        for d in sorted(layers.keys()):
            L = layers[d]
            below = cum
            above = V - cum - len(L)
            if below <= max_part and above <= max_part:
                if len(L) < best_vsep:
                    best_vsep = len(L)
            cum += len(L)

    return {
        "vsep": best_vsep,
        "ecut": best_ecut,
        "vsep_over_V": best_vsep / V,
        "vsep_over_sqrtV": best_vsep / math.sqrt(V),
        "ecut_over_V": best_ecut / V,
        "ecut_over_sqrtV": best_ecut / math.sqrt(V),
    }


def min_frontier_order(adj):
    """Greedy min-frontier vertex ordering (starting from best BFS root) to minimize
    the maximum active edge-frontier width w = |E(P, V\\P)| for Frontier Profile DP."""
    V = len(adj)
    best_order = None
    best_w = 10 ** 9
    # Try multiple start vertices (first 12 or all if V <= 64)
    starts = list(range(V)) if V <= 64 else list(range(0, V, max(1, V // 16)))
    for s in starts:
        placed = [False] * V
        placed[s] = True
        order = [s]
        deg_in = [0] * V
        for w in adj[s]:
            deg_in[w] += 1
        cur_f = len(adj[s])
        max_f = cur_f
        for _ in range(V - 1):
            # Pick unplaced vertex with highest deg_in (maximally reduces/minimally grows frontier!)
            # Tie-break: vertex adjacent to earliest placed vertices (keeps frontier compact)
            best_u = -1
            best_score = -1
            for u in range(V):
                if not placed[u] and deg_in[u] > 0:
                    if deg_in[u] > best_score:
                        best_score = deg_in[u]
                        best_u = u
            u = best_u
            placed[u] = True
            order.append(u)
            cur_f += (len(adj[u]) - 2 * deg_in[u])
            if cur_f > max_f:
                max_f = cur_f
            for w in adj[u]:
                if not placed[w]:
                    deg_in[w] += 1
        if max_f < best_w:
            best_w = max_f
            best_order = order
    return best_order, best_w


def frontier_dp_count_hc(adj, max_states_limit=200000):
    """Exact Frontier Profile DP (Transfer-Matrix / Tensor Contraction) counting the EXACT
    number of Hamiltonian cycles #HC(G)!
    State along active frontier edges F = [e_0, ..., e_{w-1}]:
      tuple of length w where:
        0 = edge not used in cycle
        k > 0 = endpoint of path segment k (canonical relabeling 1, 2, ... by first occurrence!).
    Tracks exact max frontier width w_max and peak live DP states."""
    t0 = time.perf_counter()
    V = len(adj)
    order, est_w = min_frontier_order(adj)

    def canonicalize(arr):
        mp = {}
        nxt = 1
        out = []
        for x in arr:
            if x == 0:
                out.append(0)
            else:
                if x not in mp:
                    mp[x] = nxt
                    nxt += 1
                out.append(mp[x])
        return tuple(out)

    # DP dict: state_tuple -> count of valid partial path coverings
    frontier = []  # list of undirected edges (min(u,v), max(u,v))
    dp = {(): 1}
    placed = set()
    max_w = 0
    peak_states = 1

    for step, u in enumerate(order):
        is_last = (step == V - 1)
        placed.add(u)
        in_edges = []
        out_edges = []
        for w in adj[u]:
            ek = (min(u, w), max(u, w))
            if w in placed:
                in_edges.append(ek)
            else:
                out_edges.append(ek)
        in_idx = [frontier.index(ek) for ek in in_edges]
        in_idx_set = set(in_idx)
        keep_idx = [i for i in range(len(frontier)) if i not in in_idx_set]
        new_frontier = [frontier[i] for i in keep_idx] + out_edges
        if len(new_frontier) > max_w:
            max_w = len(new_frontier)

        # Every cubic vertex u must pick EXACTLY 2 of its 3 incident edges!
        # Let deg_in = len(in_edges), deg_out = len(out_edges), deg_in + deg_out = 3.
        # Choose subset of out_edges of size (2 - k_in) where k_in is # of active in_edges!
        nxt_dp = defaultdict(int)
        n_out = len(out_edges)

        for state, cnt in dp.items():
            # Active incoming labels
            active_in = [state[i] for i in in_idx if state[i] != 0]
            k_in = len(active_in)
            if k_in > 2:
                continue
            need_out = 2 - k_in
            if need_out > n_out or need_out < 0:
                continue

            base_keep = [state[i] for i in keep_idx]

            if k_in == 2:
                # Must choose 0 outgoing edges! Merge or close the two active incoming ends!
                a, b = active_in[0], active_in[1]
                if a == b:
                    # Closing a cycle! Valid ONLY if this is the very last vertex AND no other active edges!
                    if is_last and all(x == 0 for x in base_keep):
                        nxt_dp[()] += cnt
                else:
                    # Merge label b into label a across base_keep
                    merged = [a if x == b else x for x in base_keep] + [0] * n_out
                    nxt_dp[canonicalize(merged)] += cnt

            elif k_in == 1:
                # Extend single active label `a` onto 1 of the n_out outgoing edges
                a = active_in[0]
                for oi in range(n_out):
                    ext = [0] * n_out
                    ext[oi] = a
                    nxt_dp[canonicalize(base_keep + ext)] += cnt

            elif k_in == 0:
                # Start a NEW path segment using 2 of the n_out outgoing edges!
                new_lbl = 999
                for oi in range(n_out):
                    for oj in range(oi + 1, n_out):
                        ext = [0] * n_out
                        ext[oi] = new_lbl
                        ext[oj] = new_lbl
                        nxt_dp[canonicalize(base_keep + ext)] += cnt

        frontier = new_frontier
        dp = nxt_dp
        if len(dp) > peak_states:
            peak_states = len(dp)
        if peak_states > max_states_limit:
            return {
                "hc_count": None,
                "max_w": max_w,
                "peak_states": peak_states,
                "aborted": True,
                "time_ms": (time.perf_counter() - t0) * 1000.0,
            }

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "hc_count": dp.get((), 0),
        "max_w": max_w,
        "peak_states": peak_states,
        "aborted": False,
        "time_ms": elapsed_ms,
    }


def compute_catalan_meander_ranks(max_m=6):
    """Compute exact ranks over F2 and Q of the C_m x C_m planar non-crossing
    single-loop (Meander) compatibility matrix H_m[pi, sigma] = 1[c(pi U sigma) == 1]."""
    def gen_nc(m):
        if m == 0:
            return [()]
        res = []
        for k in range(m):
            j = 2 * k + 1
            for L in gen_nc(k):
                Ls = tuple((a + 1, b + 1) for a, b in L)
                for R in gen_nc(m - 1 - k):
                    Rs = tuple((a + j + 1, b + j + 1) for a, b in R)
                    res.append(((0, j),) + Ls + Rs)
        return res

    def is_single(p1, p2, n):
        a1, a2 = {}, {}
        for x, y in p1:
            a1[x] = y; a1[y] = x
        for x, y in p2:
            a2[x] = y; a2[y] = x
        cur, vis = 0, 0
        while True:
            cur = a1[cur]; vis += 1
            cur = a2[cur]; vis += 1
            if cur == 0:
                break
        return vis == n

    def rank_mod(mat, p):
        rows = [row[:] for row in mat]
        R, C = len(rows), len(rows[0])
        r = 0
        for c in range(C):
            piv = next((i for i in range(r, R) if rows[i][c] % p != 0), None)
            if piv is None:
                continue
            rows[r], rows[piv] = rows[piv], rows[r]
            inv = pow(rows[r][c], p - 2, p)
            rows[r] = [(x * inv) % p for x in rows[r]]
            for i in range(R):
                if i != r and rows[i][c] != 0:
                    f = rows[i][c]
                    rows[i] = [(rows[i][j] - f * rows[r][j]) % p for j in range(C)]
            r += 1
        return r

    out = []
    for m in range(1, max_m + 1):
        ms = gen_nc(m)
        Cm = len(ms)
        H = [[1 if is_single(ms[i], ms[j], 2 * m) else 0 for j in range(Cm)] for i in range(Cm)]
        rk2 = rank_mod(H, 2)
        rkQ = rank_mod(H, 1000000007)
        out.append({"m": m, "cut_edges": 2 * m, "catalan": Cm, "rank_F2": rk2, "rank_Q": rkQ, "rank_PM": 1})
    return out


# ==============================================================================
# PART 6: FULL EXPERIMENTAL SUITE
# ==============================================================================

def main():
    print("=" * 92)
    print("TRACK 27: PLANAR NP-COMPLETE WORLD WITHOUT EXPANSION (planar_np_world)")
    print("Hamiltonian Cycle in 100%-Verified Planar Cubic Graphs vs P-Time Pfaffian / Grinberg")
    print("=" * 92)

    # Build base graphs for Holton-McKay 38 and TuttePair 40
    bases = build_base_v10_for_hm38()
    b10, e1_10, e2_10, good10 = bases[10]
    b12, e1_12, e2_12, _ = bases[12]

    # Assemble rich verified benchmark suite
    suite = [
        # --- Classic 3-connected Non-Hamiltonian ---
        ("Holton-McKay-38", "NonHam-3conn",
         replace_vertices_with_tutte(b10, [(e1_10[0], e1_10[1]), (e2_10[0], e2_10[1])])),
        ("TuttePair-40", "NonHam-3conn",
         replace_vertices_with_tutte(b12, [(e1_12[0], e1_12[1]), (e2_12[0], e2_12[1])])),
        ("Tutte-46", "NonHam-3conn", build_tutte_46()),
        ("Grinberg-46", "NonHam-3conn", build_grinberg_46()),
        # --- Smaller 2-connected Non-Hamiltonian ---
        ("K23-NonHam-14", "NonHam-2conn", build_k23_nonham((4, 4, 4))),
        ("K23-NonHam-16", "NonHam-2conn", build_k23_nonham((4, 4, 6))),
        ("K23-NonHam-20", "NonHam-2conn", build_k23_nonham((6, 6, 6))),
        ("K23-NonHam-26", "NonHam-2conn", build_k23_nonham((8, 8, 8))),
        ("K23-NonHam-34", "NonHam-2conn", build_k23_nonham((10, 10, 12))),
        # --- Hamiltonian Planar Cubic Twins (3-connected!) ---
        ("Prism-12", "Ham-3conn", build_prism(6)),
        ("Prism-16", "Ham-3conn", build_prism(8)),
        ("RandPlanar-16", "Ham-3conn", build_random_3conn_planar_cubic(16, seed=11)),
        ("Dodecahedron-20", "Ham-3conn", build_dodecahedron()),
        ("RandPlanar-20", "Ham-3conn", build_random_3conn_planar_cubic(20, seed=21)),
        ("RandPlanar-26", "Ham-3conn", build_random_3conn_planar_cubic(26, seed=31)),
        ("RandPlanar-34", "Ham-3conn", build_random_3conn_planar_cubic(34, seed=41)),
        ("HM-Twisted-38", "Ham-3conn",
         replace_vertices_with_tutte(b10, [(good10[0][0], good10[0][1]), (good10[1][0], good10[1][1])])),
        ("RandPlanar-38", "Ham-3conn", build_random_3conn_planar_cubic(38, seed=51)),
        ("Prism-46", "Ham-3conn", build_prism(23)),
        ("Tutte-Twisted-46", "Ham-3conn", build_tutte_twisted_46()),
        ("RandPlanar-46a", "Ham-3conn", build_random_3conn_planar_cubic(46, seed=61)),
        ("RandPlanar-46b", "Ham-3conn", build_random_3conn_planar_cubic(46, seed=62)),
        ("Fullerene-C60", "Ham-3conn", build_c60_fullerene()),
    ]

    # Verify ALL graphs first!
    print("\n[SECTION 1] 100%-VERIFIED PLANAR CUBIC GRAPH SUITE (V - E + F = 2)")
    print("-" * 104)
    print(f"{'Graph':<18} {'Class':<13} {'V':>3} {'E':>3} {'F':>3} {'χ':>2} {'κ':>2} {'g':>2} {'D':>2} {'r':>2}  Face Vector")
    print("-" * 104)
    meta = {}
    for name, cls, rot in suite:
        m = graph_metrics(rot)
        meta[name] = (cls, rot, m)
        print(f"{name:<18} {cls:<13} {m['V']:>3} {m['E']:>3} {m['F']:>3} {m['euler']:>2} "
              f"{m['kappa']:>2} {m['girth']:>2} {m['diam']:>2} {m['rad']:>2}  {fmt_fdist(m['fdist'])}")

    results_json = {"graphs": {}, "p4_scaling": [], "meander_ranks": []}

    # ==========================================================================
    # MECHANISM P1: GRINBERG'S THEOREM
    # ==========================================================================
    print("\n" + "=" * 92)
    print("[MECHANISM P1] GRINBERG'S THEOREM (1968): Mod-m & Exact Subset-Sum DP")
    print("-" * 92)
    print(f"{'Graph':<18} {'Class':<13} {'V':>3} {'mod3?':>7} {'mods_refuted':<14} {'#Grinberg_Part':>15}  Verdict")
    print("-" * 92)
    for name, cls, rot in suite:
        m = meta[name][2]
        g = check_grinberg(m["V"], m["faces"])
        if g["mod3_refuted"]:
            verdict = "REFUTED (mod 3, O(V)!)"
        elif g["grinberg_refutes"]:
            verdict = "REFUTED (exact DP!)"
        elif cls.startswith("NonHam"):
            verdict = "SLIPS PAST GRINBERG!"
        else:
            verdict = "consistent (Ham)"
        mods_s = str(g["mod_refuted_list"]) if g["mod_refuted_list"] else "none"
        print(f"{name:<18} {cls:<13} {m['V']:>3} {str(g['mod3_refuted']):>7} {mods_s:<14} {g['exact_solutions']:>15,}  {verdict}")
        results_json["graphs"][name] = {"class": cls, "V": m["V"], "E": m["E"], "F": m["F"],
                                        "kappa": m["kappa"], "girth": m["girth"], "diam": m["diam"],
                                        "fdist": m["fdist"], "grinberg": g}

    # ==========================================================================
    # MECHANISM P2: KASTELEYN (FKT) PFAFFIAN, SPECTRUM & 2-FACTOR DECOMPOSITION
    # ==========================================================================
    print("\n" + "=" * 92)
    print("[MECHANISM P2] KASTELEYN (FKT) PFAFFIAN #PM vs 2-FACTOR CYCLE HISTOGRAM N_c(G)")
    print("-" * 108)
    print(f"{'Graph':<18} {'Class':<13} {'V':>3} {'#PM (FKT)':>12} {'FKT ms':>7} {'N1(#HC)':>8} {'N2':>7} {'Even2F':>8} {'λ_min':>7} {'λ_max':>7} {'H(λ)':>6}")
    print("-" * 108)
    spec_targets = {"Holton-McKay-38", "HM-Twisted-38", "RandPlanar-38",
                    "Tutte-46", "Tutte-Twisted-46", "Grinberg-46", "RandPlanar-46a", "RandPlanar-46b", "Prism-46",
                    "Dodecahedron-20", "K23-NonHam-20"}
    for name, cls, rot in suite:
        m = meta[name][2]
        do_spec = name in spec_targets
        fkt = kasteleyn_fkt(rot, compute_spectrum=do_spec)
        # Enumerate all 2-factors when #PM <= 25000 (100% cross-verification of FKT!)
        tf = enumerate_2factors(rot, max_pm=25000) if fkt["pm"] <= 25000 else None
        if tf is not None:
            assert tf["total_pm"] == fkt["pm"], f"FKT mismatch on {name}: {fkt['pm']} != {tf['total_pm']}"
            n1_s = f"{tf['N1_hc']:,}"
            n2_s = f"{tf['N2']:,}"
            ev_s = f"{tf['even_2factors']:,}"
        else:
            n1_s, n2_s, ev_s = "(>25k)", "-", "-"
        if fkt["spectrum"] is not None:
            assert fkt["spectrum"]["prod_err"] < 1e-6, f"Spectrum product mismatch on {name}"
            lmin = f"{fkt['spectrum']['lam_min']:.4f}"
            lmax = f"{fkt['spectrum']['lam_max']:.4f}"
            ent = f"{fkt['spectrum']['entropy']:.3f}"
        else:
            lmin = lmax = ent = "-"
        print(f"{name:<18} {cls:<13} {m['V']:>3} {fkt['pm']:>12,} {fkt['time_ms']:>7.2f} {n1_s:>8} {n2_s:>7} {ev_s:>8} {lmin:>7} {lmax:>7} {ent:>6}")
        results_json["graphs"][name]["fkt"] = {
            "pm": fkt["pm"], "time_ms": round(fkt["time_ms"], 3),
            "verified_bounded_faces": fkt["verified_bounded_faces"],
            "two_factors": tf,
            "spectrum_summary": ({k: v for k, v in fkt["spectrum"].items() if k != "svals"}
                                 if fkt["spectrum"] else None),
        }

    # Deep comparison: Tutte-46 vs Tutte-Twisted-46 & Grinberg-46
    print("\n  [P2 SURGICAL COMPARISON — Exact 2-Factor Cycle Decomposition N_c(G)]")
    for cname in ("Holton-McKay-38", "HM-Twisted-38", "Tutte-46", "Tutte-Twisted-46", "Grinberg-46", "RandPlanar-46a", "RandPlanar-46b"):
        info = results_json["graphs"][cname]["fkt"]
        tf = info["two_factors"]
        print(f"    {cname:<18}: #PM={info['pm']:>6,} | N_c={tf['cycle_hist']} | Even(Tait)={tf['even_2factors']:,} | "
              f"λ_min={info['spectrum_summary']['lam_min']:.5f}, λ_max={info['spectrum_summary']['lam_max']:.5f}")

    # ==========================================================================
    # MECHANISM P3: DUAL 2-TREE SOLVER vs PRIMAL vs CNF-SAT vs BETTI LOCAL SEARCH
    # ==========================================================================
    print("\n" + "=" * 92)
    print("[MECHANISM P3] DUAL 2-TREE (G*) vs PRIMAL BACKTRACK vs CNF-SAT vs 2D BETTI LOCAL SEARCH")
    print("-" * 116)
    print(f"{'Graph':<18} {'V':>3} {'F':>3} {'SAT?':>5} | {'Dual2T br':>9} {'ms':>7} | {'Primal br':>9} {'ms':>7} | {'CNF dec':>8} {'subCl':>6} {'ms':>7} | {'Betti minE':>10}")
    print("-" * 116)
    p3_suite = [x for x in suite if x[0] != "Fullerene-C60"]
    for name, cls, rot in p3_suite:
        m = meta[name][2]
        d2t = solve_dual_2tree(rot, use_grinberg_bound=False)
        # Cross-verify SAT/UNSAT against 2-factor enumeration if available!
        tf = results_json["graphs"][name]["fkt"]["two_factors"]
        if tf is not None:
            assert d2t["sat"] == (tf["N1_hc"] > 0), f"Dual2T SAT mismatch on {name}!"
        prim = solve_primal_hc(rot, max_branches=150000)
        if not prim["timeout"]:
            assert prim["sat"] == d2t["sat"], f"Primal mismatch on {name}!"
        sat_r = solve_cnf_sat_hc(rot, max_decisions=25000)
        if not sat_r["timeout"]:
            assert sat_r["sat"] == d2t["sat"], f"CNF-SAT mismatch on {name}!"
        betti = betti_energy_local_search(rot, restarts=10, steps=1000, seed=17)
        if not d2t["sat"]:
            assert betti["min_energy"] >= 1, "Non-Ham graph achieved Betti energy 0!"

        p_br = f">{prim['branches']}" if prim["timeout"] else f"{prim['branches']}"
        c_dec = f">{sat_r['decisions']}" if sat_r["timeout"] else f"{sat_r['decisions']}"
        b_str = f"{betti['min_energy']} ({betti['hits_zero']}/{betti['restarts']})"
        print(f"{name:<18} {m['V']:>3} {m['F']:>3} {'YES' if d2t['sat'] else 'NO':>5} | "
              f"{d2t['branches']:>9,} {d2t['time_ms']:>7.1f} | "
              f"{p_br:>9} {prim['time_ms']:>7.1f} | "
              f"{c_dec:>8} {sat_r['learned_subtours']:>6} {sat_r['time_ms']:>7.1f} | "
              f"{b_str:>10}")
        results_json["graphs"][name]["p3"] = {
            "dual_2tree": {k: v for k, v in d2t.items() if k != "cycle"},
            "primal": prim,
            "cnf_sat": sat_r,
            "betti_sa": betti,
        }

    # Also test Dual 2-Tree on C60 Fullerene!
    c60_d2t = solve_dual_2tree(meta["Fullerene-C60"][1], use_grinberg_bound=False)
    print(f"  [Bonus V=60] Fullerene-C60: Dual 2-Tree found verified 60-cycle in {c60_d2t['branches']} branches ({c60_d2t['time_ms']:.1f} ms)!")
    results_json["graphs"]["Fullerene-C60"]["p3"] = {"dual_2tree": {k: v for k, v in c60_d2t.items() if k != "cycle"}}

    # ==========================================================================
    # MECHANISM P4: LIPTON-TARJAN SEPARATOR vs EXPANDERS, FRONTIER DP & MEANDER WALL
    # ==========================================================================
    print("\n" + "=" * 92)
    print("[MECHANISM P4a] SHIELD 3 REMOVED: PLANAR O(sqrt(V)) SEPARATOR vs 3-REGULAR EXPANDERS")
    print("-" * 98)
    print(f"{'Graph':<20} {'Family':<15} {'V':>4} {'|S|_v':>5} {'|S|/V':>7} {'|S|/√V':>7} {'eCut':>5} {'eCut/V':>7} {'eCut/√V':>8}")
    print("-" * 98)

    p4_graphs = [
        ("Dodecahedron-20", "Planar-3conn", meta["Dodecahedron-20"][1]),
        ("RandPlanar-26", "Planar-3conn", meta["RandPlanar-26"][1]),
        ("Holton-McKay-38", "Planar-NonHam", meta["Holton-McKay-38"][1]),
        ("Tutte-46", "Planar-NonHam", meta["Tutte-46"][1]),
        ("Grinberg-46", "Planar-NonHam", meta["Grinberg-46"][1]),
        ("Fullerene-C60", "Planar-3conn", meta["Fullerene-C60"][1]),
        ("RandPlanar-80", "Planar-3conn", build_random_3conn_planar_cubic(80, seed=81)),
        ("RandPlanar-100", "Planar-3conn", build_random_3conn_planar_cubic(100, seed=101)),
        ("HexGrid-16 (4x4)", "Planar-2DGrid", build_planar_hexgrid_cubic(4, 4)),
        ("HexGrid-48 (6x8)", "Planar-2DGrid", build_planar_hexgrid_cubic(6, 8)),
        ("HexGrid-64 (8x8)", "Planar-2DGrid", build_planar_hexgrid_cubic(8, 8)),
        ("HexGrid-144 (12x12)", "Planar-2DGrid", build_planar_hexgrid_cubic(12, 12)),
        ("HexGrid-256 (16x16)", "Planar-2DGrid", build_planar_hexgrid_cubic(16, 16)),
        ("Expander-20", "Expander-3reg", build_random_3reg_expander(20, seed=201)),
        ("Expander-38", "Expander-3reg", build_random_3reg_expander(38, seed=202)),
        ("Expander-46", "Expander-3reg", build_random_3reg_expander(46, seed=203)),
        ("Expander-60", "Expander-3reg", build_random_3reg_expander(60, seed=204)),
        ("Expander-100", "Expander-3reg", build_random_3reg_expander(100, seed=205)),
        ("Expander-144", "Expander-3reg", build_random_3reg_expander(144, seed=206)),
        ("Expander-256", "Expander-3reg", build_random_3reg_expander(256, seed=208)),
    ]
    # Verify all extra planar graphs satisfy V - E + F = 2!
    for name, fam, adj in p4_graphs:
        if fam.startswith("Planar"):
            m_chk = graph_metrics(adj)
            assert m_chk["euler"] == 2
        sep = find_balanced_separator(adj)
        V = len(adj)
        print(f"{name:<20} {fam:<15} {V:>4} {sep['vsep']:>5} {sep['vsep_over_V']:>7.3f} {sep['vsep_over_sqrtV']:>7.3f} "
              f"{sep['ecut']:>5} {sep['ecut_over_V']:>7.3f} {sep['ecut_over_sqrtV']:>8.3f}")
        results_json["p4_scaling"].append({"name": name, "family": fam, "V": V, **sep})

    print("\n[MECHANISM P4b] EXACT FRONTIER PROFILE DP (NON-CROSSING TENSOR CONTRACTION -> #HC)")
    print("-" * 92)
    print(f"{'Graph':<20} {'Family':<14} {'V':>3} {'w_max':>5} {'PeakStates':>11} {'Exact #HC':>14} {'Time ms':>9}")
    print("-" * 92)
    dp_targets = [
        ("Prism-16", "Prism (TW=3)", meta["Prism-16"][1]),
        ("Prism-46", "Prism (TW=3)", meta["Prism-46"][1]),
        ("Dodecahedron-20", "Planar-3conn", meta["Dodecahedron-20"][1]),
        ("Holton-McKay-38", "Planar-NonHam", meta["Holton-McKay-38"][1]),
        ("HM-Twisted-38", "Planar-Ham", meta["HM-Twisted-38"][1]),
        ("Tutte-46", "Planar-NonHam", meta["Tutte-46"][1]),
        ("Tutte-Twisted-46", "Planar-Ham", meta["Tutte-Twisted-46"][1]),
        ("Grinberg-46", "Planar-NonHam", meta["Grinberg-46"][1]),
        ("RandPlanar-46a", "Planar-Ham", meta["RandPlanar-46a"][1]),
        ("Fullerene-C60", "Planar-3conn", meta["Fullerene-C60"][1]),
        ("HexGrid-16 (4x4)", "Planar-2DGrid", build_planar_hexgrid_cubic(4, 4)),
        ("HexGrid-36 (3x12)", "Planar-2DGrid", build_planar_hexgrid_cubic(3, 12)),
        ("HexGrid-48 (6x8)", "Planar-2DGrid", build_planar_hexgrid_cubic(6, 8)),
        ("HexGrid-64 (8x8)", "Planar-2DGrid", build_planar_hexgrid_cubic(8, 8)),
        ("Expander-20", "Expander-3reg", build_random_3reg_expander(20, seed=201)),
        ("Expander-30", "Expander-3reg", build_random_3reg_expander(30, seed=207)),
        ("Expander-38", "Expander-3reg", build_random_3reg_expander(38, seed=202)),
        ("Expander-46", "Expander-3reg", build_random_3reg_expander(46, seed=203)),
        ("Expander-60", "Expander-3reg", build_random_3reg_expander(60, seed=204)),
    ]
    results_json["p4_dp"] = []
    for name, fam, adj in dp_targets:
        dp_r = frontier_dp_count_hc(adj, max_states_limit=150000)
        # Cross-verify exact #HC against 2-factor enumeration when available!
        if name in results_json["graphs"] and results_json["graphs"][name]["fkt"]["two_factors"] is not None:
            expected_hc = results_json["graphs"][name]["fkt"]["two_factors"]["N1_hc"]
            assert dp_r["hc_count"] == expected_hc, f"Frontier DP #HC mismatch on {name}: {dp_r['hc_count']} != {expected_hc}"
        hc_s = "ABORT" if dp_r["aborted"] else f"{dp_r['hc_count']:,}"
        print(f"{name:<20} {fam:<14} {len(adj):>3} {dp_r['max_w']:>5} {dp_r['peak_states']:>11,} {hc_s:>14} {dp_r['time_ms']:>9.2f}")
        results_json["p4_dp"].append({"name": name, "family": fam, "V": len(adj), **dp_r})

    print("\n[MECHANISM P4c] THE 2D ALGEBRAIC WALL: CATALAN MEANDER MATRIX RANK H_m")
    print("  H_m[pi, sigma] = 1 iff non-crossing matchings pi, sigma on 2m boundary edges form 1 loop")
    print("-" * 82)
    print(f"{'m':>3} {'2m (cut)':>9} {'Catalan C_m':>12} {'rank_Q(H_m)':>12} {'rank_F2(H_m)':>13} {'rank(#PM J_m)':>14}")
    print("-" * 82)
    mranks = compute_catalan_meander_ranks(max_m=6)
    results_json["meander_ranks"] = mranks
    for row in mranks:
        print(f"{row['m']:>3} {row['cut_edges']:>9} {row['catalan']:>12} {row['rank_Q']:>12} {row['rank_F2']:>13} {row['rank_PM']:>14}")

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results_json, f, indent=2)
    print(f"\nSaved full structured results to {out_path}")


if __name__ == "__main__":
    main()
