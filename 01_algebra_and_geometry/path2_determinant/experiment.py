#!/usr/bin/env python3
"""
Path 2 Investigation: Filtering Hamiltonian Cycles via Determinants,
Pfaffians, Characteristic-2 Cancellation, and Nilpotent / Matrix Algebras.

Pure Python 3 (standard library only).
"""

import random
import time
from collections import Counter, defaultdict

# ============================================================================
# 1. Exact Finite Field Arithmetic: F_p and F_{2^16}
# ============================================================================

PRIME_P = 1_000_000_007


class GF2_16:
    """Exact arithmetic in F_{2^16} = F_2[x] / (x^16 + x^12 + x^3 + x + 1)."""
    POLY = 0x1100B  # x^16 + x^12 + x^3 + x + 1 (primitive over F_2)
    ORDER = 1 << 16
    MASK = ORDER - 1

    def __init__(self):
        self.exp = [0] * (2 * self.MASK + 2)
        self.log = [-1] * self.ORDER
        x = 1
        for i in range(self.MASK):
            self.exp[i] = x
            self.exp[i + self.MASK] = x
            assert self.log[x] == -1, "Polynomial is not primitive!"
            self.log[x] = i
            x <<= 1
            if x & self.ORDER:
                x ^= self.POLY
        assert x == 1, "Generator order != 2^16 - 1"

    def mul(self, a, b):
        if a == 0 or b == 0:
            return 0
        return self.exp[self.log[a] + self.log[b]]

    def inv(self, a):
        if a == 0:
            raise ZeroDivisionError("Zero inversion in GF(2^16)")
        return self.exp[self.MASK - self.log[a]]

    def det(self, mat):
        """Gaussian elimination determinant over F_{2^16}."""
        n = len(mat)
        a = [row[:] for row in mat]
        det_val = 1
        exp = self.exp
        log = self.log
        mask = self.MASK
        for col in range(n):
            pivot = -1
            for r in range(col, n):
                if a[r][col] != 0:
                    pivot = r
                    break
            if pivot == -1:
                return 0
            if pivot != col:
                a[col], a[pivot] = a[pivot], a[col]
                # char 2: sign swap is +1
            pv = a[col][col]
            det_val = exp[log[det_val] + log[pv]]
            inv_pv_log = mask - log[pv]
            row_col = a[col]
            for r in range(col + 1, n):
                val = a[r][col]
                if val != 0:
                    factor_log = (log[val] + inv_pv_log) % mask
                    row_r = a[r]
                    for c in range(col + 1, n):
                        rc = row_col[c]
                        if rc != 0:
                            row_r[c] ^= exp[factor_log + log[rc]]
                    row_r[col] = 0
        return det_val

    def mat_mul(self, A, B):
        n = len(A)
        exp = self.exp
        log = self.log
        C = [[0] * n for _ in range(n)]
        for i in range(n):
            Ai = A[i]
            Ci = C[i]
            for k in range(n):
                aik = Ai[k]
                if aik == 0:
                    continue
                laik = log[aik]
                Bk = B[k]
                for j in range(n):
                    bkj = Bk[j]
                    if bkj != 0:
                        Ci[j] ^= exp[laik + log[bkj]]
        return C

    def mat_pow_entry(self, A, power, r, c):
        """Compute (A^power)[r][c] over F_{2^16}."""
        n = len(A)
        # Compute e_r^T * A^power via vector-matrix multiplication? No, binary exp is O(n^3 log n).
        res = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
        base = [row[:] for row in A]
        p = power
        while p > 0:
            if p & 1:
                res = self.mat_mul(res, base)
            p >>= 1
            if p > 0:
                base = self.mat_mul(base, base)
        return res[r][c]

    def mat_pow_block_trace(self, A, power, block_idx, d):
        """Compute tr((A^power)[block_idx, block_idx]) for a d x d diagonal block over F_{2^16}."""
        n = len(A)
        res = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
        base = [row[:] for row in A]
        p = power
        while p > 0:
            if p & 1:
                res = self.mat_mul(res, base)
            p >>= 1
            if p > 0:
                base = self.mat_mul(base, base)
        tr = 0
        off = block_idx * d
        for i in range(d):
            tr ^= res[off + i][off + i]
        return tr

    def mat_pow_trace(self, A, power):
        """Compute tr(A^power) over F_{2^16}."""
        n = len(A)
        # Binary exponentiation
        res = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
        base = [row[:] for row in A]
        p = power
        while p > 0:
            if p & 1:
                res = self.mat_mul(res, base)
            p >>= 1
            if p > 0:
                base = self.mat_mul(base, base)
        tr = 0
        for i in range(n):
            tr ^= res[i][i]
        return tr


GF = GF2_16()


def det_fp(mat, p=PRIME_P):
    """Exact determinant over F_p via Gaussian elimination."""
    n = len(mat)
    a = [[x % p for x in row] for row in mat]
    det_val = 1
    for col in range(n):
        pivot = -1
        for r in range(col, n):
            if a[r][col] != 0:
                pivot = r
                break
        if pivot == -1:
            return 0
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
            det_val = (p - det_val) % p
        pv = a[col][col]
        det_val = (det_val * pv) % p
        inv_pv = pow(pv, p - 2, p)
        row_col = a[col]
        for r in range(col + 1, n):
            val = a[r][col]
            if val != 0:
                factor = (val * inv_pv) % p
                row_r = a[r]
                for c in range(col + 1, n):
                    if row_col[c] != 0:
                        row_r[c] = (row_r[c] - factor * row_col[c]) % p
                row_r[col] = 0
    return det_val


def det_f2(mat):
    """Exact determinant over F_2."""
    n = len(mat)
    a = [row[:] for row in mat]
    for col in range(n):
        pivot = -1
        for r in range(col, n):
            if a[r][col]:
                pivot = r
                break
        if pivot == -1:
            return 0
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
        for r in range(col + 1, n):
            if a[r][col]:
                for c in range(col, n):
                    a[r][c] ^= a[col][c]
    return 1


# ============================================================================
# 2. Test Graphs (n = 6..12)
# ============================================================================

def make_graph(name, n, edges, desc):
    adj = [set() for _ in range(n)]
    clean_edges = []
    seen = set()
    for u, v in edges:
        if u > v:
            u, v = v, u
        if u != v and (u, v) not in seen:
            seen.add((u, v))
            clean_edges.append((u, v))
            adj[u].add(v)
            adj[v].add(u)
    clean_edges.sort()
    return {
        "name": name,
        "n": n,
        "edges": clean_edges,
        "adj": [sorted(s) for s in adj],
        "desc": desc,
    }


def build_test_graphs():
    graphs = []

    # 1. Two disjoint triangles (n=6, NON-HAM)
    graphs.append(make_graph(
        "2xK3", 6,
        [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)],
        "2 disjoint triangles (disconnected, no PM, has C3+C3)"
    ))

    # 2. Two triangles joined by a bridge (n=6, NON-HAM)
    graphs.append(make_graph(
        "K3_bridge_K3", 6,
        [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (2, 3)],
        "2 triangles + bridge (connected, has PM & C3+C3)"
    ))

    # 3. K_{3,3} (n=6, HAM, bipartite, 3-regular)
    graphs.append(make_graph(
        "K3_3", 6,
        [(u, v) for u in range(3) for v in range(3, 6)],
        "Complete bipartite K_{3,3} (3-reg, even #HC per edge)"
    ))

    # 4. Triangular Prism (n=6, HAM, 3-regular)
    graphs.append(make_graph(
        "Prism_6", 6,
        [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)],
        "Triangular prism (3-reg, non-bipartite)"
    ))

    # 5. Wheel W_7 (n=7, HAM, odd n)
    graphs.append(make_graph(
        "Wheel_7", 7,
        [(0, i) for i in range(1, 7)] + [(i, 1 + (i % 6)) for i in range(1, 7)],
        "Wheel graph on 7 vertices (odd n, Hamiltonian)"
    ))

    # 6. Toughness-violating 2-connected graph (n=8, NON-HAM)
    # Cut pair {0,1} with edge (0,1), plus 3 disjoint K2 components (2,3),(4,5),(6,7)
    # Removing {0,1} leaves 3 components > 2 => non-Hamiltonian, yet 2-connected with PM & C4+2K2!
    graphs.append(make_graph(
        "Toughness_8", 8,
        [(0, 1), (2, 3), (4, 5), (6, 7),
         (0, 2), (1, 3), (0, 4), (1, 5), (0, 6), (1, 7)],
        "2-connected, cut {0,1} leaves 3 K2s (has PM & C4+2K2)"
    ))

    # 7. 3D Cube Q_3 (n=8, HAM, 3-regular, bipartite)
    graphs.append(make_graph(
        "Cube_8", 8,
        [(u, u ^ (1 << b)) for u in range(8) for b in range(3)],
        "Hypercube Q_3 (3-reg, bipartite)"
    ))

    # 8. Petersen graph (n=10, NON-HAM, 3-regular, 3-connected, hypohamiltonian)
    petersen_edges = (
        [(i, (i + 1) % 5) for i in range(5)] +
        [(5 + i, 5 + ((i + 2) % 5)) for i in range(5)] +
        [(i, i + 5) for i in range(5)]
    )
    graphs.append(make_graph(
        "Petersen", 10, petersen_edges,
        "Petersen graph (3-reg, 3-conn, hypohamiltonian, NON-HAM)"
    ))

    # 9. Mobius ladder M_10 (n=10, HAM, 3-regular, 3-connected twin of Petersen)
    mobius_edges = (
        [(i, (i + 1) % 10) for i in range(10)] +
        [(i, i + 5) for i in range(5)]
    )
    graphs.append(make_graph(
        "Mobius_10", 10, mobius_edges,
        "Mobius ladder M_10 (3-reg, 3-conn, HAM twin of Petersen)"
    ))

    # 10. Tietze's graph (n=12, NON-HAM, 3-regular, 3-connected)
    # Replace vertex 0 of Petersen (neighbors 1, 4, 5) with triangle (0, 10, 11)
    tietze_edges = [e for e in petersen_edges if 0 not in e] + [
        (0, 10), (10, 11), (11, 0),
        (0, 1), (10, 4), (11, 5),
    ]
    graphs.append(make_graph(
        "Tietze_12", 12, tietze_edges,
        "Tietze graph (3-reg, 3-conn, NON-HAM)"
    ))

    # 11. Hexagonal Prism (n=12, HAM, 3-regular, 3-connected twin of Tietze)
    prism12_edges = (
        [(i, (i + 1) % 6) for i in range(6)] +
        [(6 + i, 6 + ((i + 1) % 6)) for i in range(6)] +
        [(i, i + 6) for i in range(6)]
    )
    graphs.append(make_graph(
        "Prism_12", 12, prism12_edges,
        "Hexagonal prism (3-reg, 3-conn, HAM twin of Tietze)"
    ))

    return graphs


# ============================================================================
# 3. Exact Ground Truth: Hamiltonian Cycles & Full Cycle Cover Classification
# ============================================================================

def count_hamiltonian_cycles_dp(g):
    """Exact count of undirected Hamiltonian cycles and cycles using edge (v0, v1)."""
    n = g["n"]
    adj = g["adj"]
    # DP: paths starting at 0, ending at u, visiting mask
    dp = defaultdict(int)
    dp[(1, 0)] = 1
    for mask in range(1, 1 << n):
        if not (mask & 1):
            continue
        for u in range(n):
            cnt = dp.get((mask, u), 0)
            if cnt == 0:
                continue
            for v in adj[u]:
                if not (mask & (1 << v)):
                    dp[(mask | (1 << v), v)] += cnt
    full = (1 << n) - 1
    directed_total = 0
    for u in adj[0]:
        directed_total += dp.get((full, u), 0)
    undirected_total = directed_total // 2

    # Also count directed Hamiltonian cycles using edge 0 -> v1 for each v1 in adj[0]
    per_edge = {}
    for v1 in adj[0]:
        dp2 = defaultdict(int)
        dp2[((1 << 0) | (1 << v1), v1)] = 1
        for mask in range(1, 1 << n):
            if not ((mask & 1) and (mask & (1 << v1))):
                continue
            for u in range(n):
                cnt = dp2.get((mask, u), 0)
                if cnt == 0:
                    continue
                for w in adj[u]:
                    if not (mask & (1 << w)):
                        dp2[(mask | (1 << w), w)] += cnt
        c = 0
        for u in adj[0]:
            if u != v1:
                c += dp2.get((full, u), 0)
        per_edge[(0, v1)] = c

    return undirected_total, per_edge


def enumerate_cycle_covers(g, forced_edge=None):
    """
    Enumerate ALL directed cycle covers (permutations sigma with (i, sigma(i)) in E).
    If forced_edge=(v0, v1) is given, enforce sigma(v0)=v1 and sigma(v1)!=v0.
    Returns Counter of sorted tuple of cycle lengths, plus surviving counts under
    various algebraic filters.
    """
    n = g["n"]
    adj = g["adj"]
    out_opts = [list(adj[i]) for i in range(n)]
    if forced_edge is not None:
        v0, v1 = forced_edge
        out_opts[v0] = [v1]
        out_opts[v1] = [w for w in out_opts[v1] if w != v0]

    # Order vertices by minimum out-degree for fast backtracking
    order = sorted(range(n), key=lambda u: len(out_opts[u]))
    perm = [-1] * n
    used = [False] * n
    type_counts = Counter()

    def backtrack(idx):
        if idx == n:
            # Decompose perm into cycles
            vis = [False] * n
            lens = []
            for i in range(n):
                if not vis[i]:
                    cur = i
                    L = 0
                    while not vis[cur]:
                        vis[cur] = True
                        cur = perm[cur]
                        L += 1
                    lens.append(L)
            lens.sort(reverse=True)
            type_counts[tuple(lens)] += 1
            return
        u = order[idx]
        for v in out_opts[u]:
            if not used[v]:
                used[v] = True
                perm[u] = v
                backtrack(idx + 1)
                used[v] = False

    backtrack(0)
    return type_counts


# ============================================================================
# 4. Algebraic Constructions (Ideas 1, 2, 3A, 3B, 3C, and Exponential Control)
# ============================================================================

def test_idea1_fp_det(g, rng, trials=5):
    """Idea 1A: Random weighted determinant over F_p (asymmetric & symmetric)."""
    n = g["n"]
    asym_nz = 0
    sym_nz = 0
    for _ in range(trials):
        A_asym = [[0] * n for _ in range(n)]
        A_sym = [[0] * n for _ in range(n)]
        for u, v in g["edges"]:
            w1 = rng.randrange(1, PRIME_P)
            w2 = rng.randrange(1, PRIME_P)
            A_asym[u][v] = w1
            A_asym[v][u] = w2
            A_sym[u][v] = w1
            A_sym[v][u] = w1
        if det_fp(A_asym) != 0:
            asym_nz += 1
        if det_fp(A_sym) != 0:
            sym_nz += 1
    return asym_nz > 0, sym_nz > 0


def test_idea1b_tutte_skew(g, rng, trials=5):
    """Idea 1B: Skew-symmetric Tutte matrix determinant (= Pfaffian^2) over F_p."""
    n = g["n"]
    nz = 0
    for _ in range(trials):
        A = [[0] * n for _ in range(n)]
        for u, v in g["edges"]:
            w = rng.randrange(1, PRIME_P)
            A[u][v] = w
            A[v][u] = (PRIME_P - w) % PRIME_P
        if det_fp(A) != 0:
            nz += 1
    return nz > 0


def test_idea2_char2_det(g, rng, trials=5):
    """
    Idea 2 (Char-2 Pairing / Bjorklund root-breaking):
    - 2A: Pure symmetric over F_{2^16} (kills all cycles >=3, leaves perfect matchings).
    - 2B: Forced root edge v0->v1, symmetric rest over F_{2^16} (kills all non-v0 cycles >=3,
          keeps C_0 through v0->v1 + any disjoint 2-cycles!).
    - 2C: Unweighted (F_2) forced root edge v0->v1 (shows false cancellation when #HC is even!).
    Tested over all v1 in N(0).
    """
    n = g["n"]
    v0 = 0

    # 2A: pure symmetric over F_{2^16}
    sym_nz = False
    for _ in range(trials):
        A = [[0] * n for _ in range(n)]
        for u, v in g["edges"]:
            w = rng.randrange(1, GF.ORDER)
            A[u][v] = w
            A[v][u] = w
        if GF.det(A) != 0:
            sym_nz = True
            break

    # 2B: root-broken over F_{2^16}, OR over all v1 in N(v0)
    root_any_nz = False
    root_per_v1 = {}
    for v1 in g["adj"][v0]:
        nz_cnt = 0
        for _ in range(trials):
            A = [[0] * n for _ in range(n)]
            for u, v in g["edges"]:
                w = rng.randrange(1, GF.ORDER)
                A[u][v] = w
                A[v][u] = w
            # Force v0 -> v1 and forbid v1 -> v0
            for j in range(n):
                if j != v1:
                    A[v0][j] = 0
            A[v1][v0] = 0
            if GF.det(A) != 0:
                nz_cnt += 1
        root_per_v1[v1] = (nz_cnt > 0)
        if nz_cnt > 0:
            root_any_nz = True

    # 2C: unweighted over F_2 (forced v0 -> v1)
    unweighted_per_v1 = {}
    for v1 in g["adj"][v0]:
        A = [[0] * n for _ in range(n)]
        for u, v in g["edges"]:
            A[u][v] = 1
            A[v][u] = 1
        for j in range(n):
            if j != v1:
                A[v0][j] = 0
        A[v1][v0] = 0
        unweighted_per_v1[v1] = (det_f2(A) != 0)

    return sym_nz, root_any_nz, root_per_v1, unweighted_per_v1


# ============================================================================
# 5. Division-Free Berkowitz Determinant over Arbitrary Commutative Ring R
# ============================================================================

def berkowitz_det(mat, zero, one, add, sub, mul):
    """
    Samuelson-Berkowitz division-free determinant over ANY commutative ring.
    Returns det(mat) using only +, -, * (no division!).
    For characteristic 2 rings, sub == add.
    """
    n = len(mat)
    # p represents coefficients of char poly det(lambda I - A) = sum_{k=0}^n p[k] lambda^{n-k}
    # Start with p = [1] (for 0x0) and build up via Toeplitz products
    p = [one]
    for i in range(n - 1, -1, -1):
        # Current submatrix starts at index i: size m = n - i
        # Block: [ a_ii   R ]
        #        [  C     M ]
        m = n - i
        a_ii = mat[i][i]
        # Compute c_0 = 1, c_1 = -a_ii, c_k = -(R * M^{k-2} * C) for k >= 2
        c = [zero] * (m + 1)
        c[0] = one
        c[1] = sub(zero, a_ii)
        if m >= 2:
            # v = C (column vector of length m-1)
            v = [mat[i + 1 + r][i] for r in range(m - 1)]
            R = [mat[i][i + 1 + col] for col in range(m - 1)]
            # k = 2: - R * v
            for k in range(2, m + 1):
                dot = zero
                for idx in range(m - 1):
                    prod = mul(R[idx], v[idx])
                    dot = add(dot, prod)
                c[k] = sub(zero, dot)
                if k < m:
                    # v = M * v
                    nv = [zero] * (m - 1)
                    for r in range(m - 1):
                        s = zero
                        row_idx = i + 1 + r
                        for col in range(m - 1):
                            prod = mul(mat[row_idx][i + 1 + col], v[col])
                            s = add(s, prod)
                        nv[r] = s
                    v = nv
        # Multiply Toeplitz matrix of c (size (m+1) x m) by vector p (size m)
        np_vec = [zero] * (m + 1)
        for row in range(m + 1):
            s = zero
            for col in range(min(row + 1, m)):
                prod = mul(c[row - col], p[col])
                s = add(s, prod)
            np_vec[row] = s
        p = np_vec
    # det(A) = (-1)^n * p[n]
    det_val = p[n]
    if n % 2 == 1:
        det_val = sub(zero, det_val)
    return det_val


def test_idea3a_exact_nilpotent_ring(g, v1):
    """
    Idea 3A (Exact): R = F_2[x_1, ..., x_m] / (x_1^2, ..., x_m^2).
    Sparse bitmask representation: element = frozenset of edge-bitmasks.
    Force v0 -> v1 (with weight 1), all other undirected edges e get weight x_e.
    Uses Berkowitz division-free determinant.
    Returns (num_monomials_in_det, max_intermediate_terms).
    """
    n = g["n"]
    v0 = 0
    edge_id = {e: idx for idx, e in enumerate(g["edges"])}
    forced_e = (min(v0, v1), max(v0, v1))

    ZERO = frozenset()
    ONE = frozenset([0])
    peak_terms = [0]

    def add(a, b):
        if not a:
            return b
        if not b:
            return a
        res = a ^ b
        if len(res) > peak_terms[0]:
            peak_terms[0] = len(res)
        return res

    def mul(a, b):
        if not a or not b:
            return ZERO
        if a == ONE:
            return b
        if b == ONE:
            return a
        res = set()
        for m1 in a:
            for m2 in b:
                if (m1 & m2) == 0:
                    comb = m1 | m2
                    if comb in res:
                        res.remove(comb)
                    else:
                        res.add(comb)
        if len(res) > peak_terms[0]:
            peak_terms[0] = len(res)
        return frozenset(res)

    A = [[ZERO] * n for _ in range(n)]
    for u, v in g["edges"]:
        if (u, v) == forced_e:
            continue
        el = frozenset([1 << edge_id[(u, v)]])
        A[u][v] = el
        A[v][u] = el
    # Force v0 -> v1 with weight 1, clear rest of row v0 and (v1, v0)
    for j in range(n):
        A[v0][j] = ZERO
    A[v0][v1] = ONE
    A[v1][v0] = ZERO

    det_poly = berkowitz_det(A, ZERO, ONE, add, add, mul)
    return len(det_poly), peak_terms[0]


def test_idea3a_compressed_nilpotent(g, v1, r, rng):
    """
    Idea 3A (Compressed): A_r = F_{2^16}[e_1, ..., e_r] / (e_1^2, ..., e_r^2).
    Dimension = 2^r.
    Each non-forced edge e is mapped to random linear form sum_{j=0}^{r-1} c_{e,j} e_j.
    Note: in char 2, EVERY linear form squares to 0!
    Uses Berkowitz determinant over A_r.
    Returns True if det != 0.
    """
    n = g["n"]
    v0 = 0
    dim = 1 << r
    forced_e = (min(v0, v1), max(v0, v1))

    # Represent elements of A_r as sparse dicts {mask: coeff in GF(2^16)}
    ZERO = {}
    ONE = {0: 1}
    gf_mul = GF.mul

    def add(a, b):
        if not a:
            return b
        if not b:
            return a
        res = a.copy()
        for m, v in b.items():
            nv = res.get(m, 0) ^ v
            if nv:
                res[m] = nv
            elif m in res:
                del res[m]
        return res

    def mul(a, b):
        if not a or not b:
            return ZERO
        if len(a) == 1 and 0 in a and a[0] == 1:
            return b
        if len(b) == 1 and 0 in b and b[0] == 1:
            return a
        res = {}
        for m1, v1_c in a.items():
            for m2, v2_c in b.items():
                if (m1 & m2) == 0:
                    comb = m1 | m2
                    prod = gf_mul(v1_c, v2_c)
                    nv = res.get(comb, 0) ^ prod
                    if nv:
                        res[comb] = nv
                    elif comb in res:
                        del res[comb]
        return res

    A = [[ZERO] * n for _ in range(n)]
    for u, v in g["edges"]:
        if (u, v) == forced_e:
            continue
        el = {}
        for j in range(r):
            c = rng.randrange(1, GF.ORDER)
            el[1 << j] = c
        A[u][v] = el
        A[v][u] = el
    for j in range(n):
        A[v0][j] = ZERO
    A[v0][v1] = ONE
    A[v1][v0] = ZERO

    det_val = berkowitz_det(A, ZERO, ONE, add, add, mul)
    return len(det_val) > 0


def test_idea3b_truncated_poly(g, v1, degree_cap, rng):
    """
    Idea 3B: Commutative univariate truncated polynomial ring F_{2^16}[t] / (t^degree_cap).
    Every non-forced edge gets w_e * t; forced edge v0->v1 gets 1 (or w * t).
    Here every edge gets w_e * t so degree(cycle cover) == n ALWAYS.
    """
    n = g["n"]
    v0 = 0
    ZERO = ()
    ONE = (1,)
    gf_mul = GF.mul

    def add(a, b):
        la, lb = len(a), len(b)
        if la == 0:
            return b
        if lb == 0:
            return a
        L = max(la, lb)
        res = [0] * L
        for i in range(la):
            res[i] ^= a[i]
        for i in range(lb):
            res[i] ^= b[i]
        while res and res[-1] == 0:
            res.pop()
        return tuple(res)

    def mul(a, b):
        if not a or not b:
            return ZERO
        la, lb = len(a), len(b)
        L = min(degree_cap, la + lb - 1)
        res = [0] * L
        for i in range(la):
            ai = a[i]
            if ai == 0:
                continue
            lim = min(lb, degree_cap - i)
            for j in range(lim):
                bj = b[j]
                if bj:
                    res[i + j] ^= gf_mul(ai, bj)
        while res and res[-1] == 0:
            res.pop()
        return tuple(res)

    A = [[ZERO] * n for _ in range(n)]
    for u, v in g["edges"]:
        w = rng.randrange(1, GF.ORDER)
        el = (0, w) if degree_cap > 1 else ZERO
        A[u][v] = el
        A[v][u] = el
    for j in range(n):
        if j != v1:
            A[v0][j] = ZERO
    A[v1][v0] = ZERO

    det_val = berkowitz_det(A, ZERO, ONE, add, add, mul)
    return len(det_val) > 0, det_val


def random_nilpotent_matrix(d, rng, symmetric=False):
    """
    Generate a random d x d matrix X over F_{2^16} satisfying X^2 = 0.
    - If symmetric=True (requires d >= 3): pick random isotropic vector u (sum u_i = 0)
      so u^T u = (sum u_i)^2 = 0 in char 2, and set X = u u^T (symmetric, rank 1, X^2 = 0).
    - If symmetric=False (d even, e.g. d=2 or d=4): rank d/2 nilpotent X = U V^T with V^T U = 0.
    """
    if symmetric:
        assert d >= 3
        u = [rng.randrange(1, GF.ORDER) for _ in range(d - 1)]
        last = 0
        for x in u:
            last ^= x
        if last == 0:
            u[0] ^= 1
            last ^= 1
        u.append(last)
        X = [[GF.mul(u[i], u[j]) for j in range(d)] for i in range(d)]
        return X
    else:
        # Rank d//2 nilpotent: conjugate J by random invertible matrix P
        k = d // 2
        while True:
            P = [[rng.randrange(0, GF.ORDER) for _ in range(d)] for _ in range(d)]
            if GF.det(P) != 0:
                break
        # Invert P over GF(2^16)
        aug = [P[i][:] + [1 if i == j else 0 for j in range(d)] for i in range(d)]
        for col in range(d):
            piv = next(r for r in range(col, d) if aug[r][col] != 0)
            aug[col], aug[piv] = aug[piv], aug[col]
            inv_p = GF.inv(aug[col][col])
            for c in range(2 * d):
                aug[col][c] = GF.mul(aug[col][c], inv_p)
            for r in range(d):
                if r != col and aug[r][col] != 0:
                    f = aug[r][col]
                    for c in range(2 * d):
                        aug[r][c] ^= GF.mul(f, aug[col][c])
        P_inv = [row[d:] for row in aug]
        J = [[0] * d for _ in range(d)]
        for i in range(k):
            J[2 * i][2 * i + 1] = 1
        X = GF.mat_mul(GF.mat_mul(P, J), P_inv)
        return X


def test_idea3c_noncomm_nilpotent(g, rng, d_block=2, d_trace=3, trials=3):
    """
    Idea 3C: Non-commutative matrix algebra Mat_d(F_{2^16}) with X_e^2 = 0!
    1) Block determinant det(A_block) of size (n*d) x (n*d):
       - Variant 1 (Bd): forced edge v0->v1 gets X_{v0,v1} (nilpotent, rank d/2) -> ALWAYS 0!
       - Variant 2 (BI): forced edge v0->v1 gets I_d (invertible), all other edges get nilpotent X_e^2 = 0.
    2) Non-backtracking walk matrix power with symmetric X_e = u_e u_e^T (X_e^2 = 0, d=3) and forced v0->v1:
       - Variant 3 (Tr): full trace tr(A_block^n) -> cancels ALL even-n HC (n = 0 mod 2 cyclic shifts)!
       - Variant 4 (W0): rooted block trace tr((A_block^n)[v0, v0]) -> fixes start vertex v0,
         keeps HC for all n, kills backtracking, yet STILL leaks non-simple walks (C_3^2, C_5^2, figure-8)!
    """
    n = g["n"]
    v0 = 0

    block_nilp_forced_any = False
    block_id_forced_any = False
    nb_trace_any = False
    nb_rooted_any = False

    for v1 in g["adj"][v0]:
        forced_e = (min(v0, v1), max(v0, v1))
        for _ in range(trials):
            # Build block matrices for det
            N = n * d_block
            B1 = [[0] * N for _ in range(N)]  # forced edge = X_e
            B2 = [[0] * N for _ in range(N)]  # forced edge = I_d
            for u, v in g["edges"]:
                X = random_nilpotent_matrix(d_block, rng, symmetric=False)
                if (u, v) == forced_e:
                    for r in range(d_block):
                        for c in range(d_block):
                            B1[v0 * d_block + r][v1 * d_block + c] = X[r][c]
                    for r in range(d_block):
                        B2[v0 * d_block + r][v1 * d_block + r] = 1
                else:
                    for r in range(d_block):
                        for c in range(d_block):
                            if u != v0:
                                B1[u * d_block + r][v * d_block + c] = X[r][c]
                                B2[u * d_block + r][v * d_block + c] = X[r][c]
                            if v != v0:
                                B1[v * d_block + r][u * d_block + c] = X[r][c]
                                B2[v * d_block + r][u * d_block + c] = X[r][c]
            if GF.det(B1) != 0:
                block_nilp_forced_any = True
            if GF.det(B2) != 0:
                block_id_forced_any = True

            # Build block matrix for non-backtracking walks with symmetric X_e = u_e u_e^T
            Nt = n * d_trace
            T = [[0] * Nt for _ in range(Nt)]
            for u, v in g["edges"]:
                X = random_nilpotent_matrix(d_trace, rng, symmetric=True)
                if (u, v) == forced_e:
                    for r in range(d_trace):
                        for c in range(d_trace):
                            T[v0 * d_trace + r][v1 * d_trace + c] = X[r][c]
                else:
                    for r in range(d_trace):
                        for c in range(d_trace):
                            if u != v0:
                                T[u * d_trace + r][v * d_trace + c] = X[r][c]
                            if v != v0:
                                T[v * d_trace + r][u * d_trace + c] = X[r][c]
            if GF.mat_pow_trace(T, n) != 0:
                nb_trace_any = True
            if GF.mat_pow_block_trace(T, n, v0, d_trace) != 0:
                nb_rooted_any = True

    return block_nilp_forced_any, block_id_forced_any, nb_trace_any, nb_rooted_any


def test_control_walk_ie_char2(g, rng):
    r"""
    Gold-standard exponential control (2^{n-2} matrix powers over F_{2^16}):
    For each v1 in N(0), compute sum_{S subseteq V\{0,v1}} (A[S u {0,v1}]^n)[0][0] over F_{2^16}
    with row 0 forced to 0->v1 and A[v1][0]=0, symmetric random weights on rest.
    Using the rooted (0,0) entry (NOT full trace tr(A^n)!) avoids the n=0 (mod 2)
    cyclic-shift self-cancellation for even n.
    By inclusion-exclusion, a closed walk of length n starting at 0 via 0->v1 and
    visiting all n vertices is EXACTLY a Hamiltonian cycle!
    """
    n = g["n"]
    v0 = 0
    weights = {}
    for u, v in g["edges"]:
        weights[(u, v)] = rng.randrange(1, GF.ORDER)

    for v1 in g["adj"][v0]:
        others = [u for u in range(n) if u != v0 and u != v1]
        k = len(others)
        total_val = 0
        for mask in range(1 << k):
            verts = [v0, v1] + [others[i] for i in range(k) if (mask >> i) & 1]
            m = len(verts)
            pos = {v: i for i, v in enumerate(verts)}
            A = [[0] * m for _ in range(m)]
            for u, v in g["edges"]:
                if u in pos and v in pos:
                    w = weights[(u, v)]
                    iu, iv = pos[u], pos[v]
                    A[iu][iv] = w
                    A[iv][iu] = w
            # Force v0 -> v1 (indices 0 -> 1)
            for j in range(m):
                if j != 1:
                    A[0][j] = 0
            A[1][0] = 0
            total_val ^= GF.mat_pow_entry(A, n, 0, 0)
        if total_val != 0:
            return True
    return False


# ============================================================================
# 6. Main Experiment Runner
# ============================================================================

def main():
    rng = random.Random(20261224)
    graphs = build_test_graphs()

    # Sanity check: verify nilpotent matrix generators satisfy X^2 = 0 and X1*X2 != 0
    X1 = random_nilpotent_matrix(2, rng, symmetric=False)
    X2 = random_nilpotent_matrix(2, rng, symmetric=False)
    assert all(v == 0 for row in GF.mat_mul(X1, X1) for v in row), "X1^2 != 0"
    assert any(v != 0 for row in GF.mat_mul(X1, X2) for v in row), "X1*X2 == 0"
    S1 = random_nilpotent_matrix(3, rng, symmetric=True)
    S2 = random_nilpotent_matrix(3, rng, symmetric=True)
    assert all(v == 0 for row in GF.mat_mul(S1, S1) for v in row), "S1^2 != 0"
    assert any(v != 0 for row in GF.mat_mul(S1, S2) for v in row), "S1*S2 == 0"
    assert S1 == [[S1[j][i] for j in range(3)] for i in range(3)], "S1 not symmetric"

    print("=" * 98)
    print("PATH 2 EXPERIMENTS: DETERMINANTS, CHAR-2 PAIRING, AND NILPOTENT / MATRIX ALGEBRAS")
    print("=" * 98)

    # ------------------------------------------------------------------------
    # PART A: Exact Cycle Cover Census & Main Comparison Table
    # ------------------------------------------------------------------------
    print("\n[PART A] Ground Truth vs Algebraic Tests (F_p, Pfaffian, Char-2, Non-Comm Nilpotent, Exp-IE)")
    header = (
        f"{'Graph':<14} {'n':>2} {'HC':>4} | "
        f"{'1A:Fp':>5} {'1B:Pf':>5} | "
        f"{'2A:S2':>5} {'2B:R2':>5} {'2C:F2':>5} | "
        f"{'3C:Bd':>5} {'3C:BI':>5} {'3C:Tr':>5} {'3C:W0':>5} | "
        f"{'ExpIE':>5}"
    )
    print(header)
    print("-" * len(header))

    results_summary = []
    for g in graphs:
        hc_undir, hc_per_edge = count_hamiltonian_cycles_dp(g)
        is_ham = hc_undir > 0

        fp_asym, fp_sym = test_idea1_fp_det(g, rng)
        pf_nz = test_idea1b_tutte_skew(g, rng)
        c2_sym, c2_root, c2_root_per, f2_unw_per = test_idea2_char2_det(g, rng)
        f2_unw_any = any(f2_unw_per.values())
        b_nilp, b_id, nb_tr, nb_w0 = test_idea3c_noncomm_nilpotent(g, rng, d_block=2, d_trace=3, trials=3)
        exp_ie = test_control_walk_ie_char2(g, rng)

        def fmt(val, truth):
            tag = "1" if val else "0"
            if val == truth:
                return f" {tag} OK"
            elif val and not truth:
                return f" {tag} FP"
            else:
                return f" {tag} FN"

        print(
            f"{g['name']:<14} {g['n']:>2} {hc_undir:>4} | "
            f"{fmt(fp_asym, is_ham):>5} {fmt(pf_nz, is_ham):>5} | "
            f"{fmt(c2_sym, is_ham):>5} {fmt(c2_root, is_ham):>5} {fmt(f2_unw_any, is_ham):>5} | "
            f"{fmt(b_nilp, is_ham):>5} {fmt(b_id, is_ham):>5} {fmt(nb_tr, is_ham):>5} {fmt(nb_w0, is_ham):>5} | "
            f"{fmt(exp_ie, is_ham):>5}"
        )
        results_summary.append((g, hc_undir, hc_per_edge, c2_root_per, f2_unw_per))

    print("\nLegend: 1/0 = nonzero/zero; OK = exact match; FP = False Positive (leaked non-HC); FN = False Negative (cancelled HC)")
    print("  1A:Fp = Random F_p det; 1B:Pf = Skew-symmetric Tutte/Pfaffian F_p;")
    print("  2A:S2 = Symmetric F_{2^16} det; 2B:R2 = Root-broken F_{2^16} det (Bjorklund trick); 2C:F2 = Unweighted F_2 root-broken det;")
    print("  3C:Bd = Block det (d=2, X_e^2=0 incl. forced); 3C:BI = Block det (d=2, forced=I_2, rest X_e^2=0);")
    print("  3C:Tr = full tr(A^n) (d=3, sym X_e^2=0); 3C:W0 = rooted tr((A^n)[v0,v0]) (d=3, sym X_e^2=0);")
    print("  ExpIE = Exact 2^{n-2} inclusion-exclusion rooted walk (A[S]^n)[v0,v0] over F_{2^16}.")

    # ------------------------------------------------------------------------
    # PART B: Anatomy of Leaking Cycle Covers & False Cancellation
    # ------------------------------------------------------------------------
    print("\n" + "=" * 98)
    print("[PART B] Exact Cycle-Cover Anatomy (What Leaks Through Idea 2B vs What Cancels)")
    print("=" * 98)
    for g, hc_undir, hc_per_edge, c2_root_per, f2_unw_per in results_summary:
        v0 = 0
        v1 = g["adj"][0][0]
        all_covers = enumerate_cycle_covers(g, forced_edge=None)
        forced_covers = enumerate_cycle_covers(g, forced_edge=(v0, v1))
        # Which forced covers survive Idea 2B?
        # Any cover with a cycle >= 3 NOT containing v0 cancels in char 2!
        # Wait: since v0->v1 is forced, the cycle containing v0 has length >= 3.
        # So a cover survives Idea 2B iff ALL OTHER cycles have length 2 (i.e. at most ONE cycle of length >= 3)!
        surviving_2b = {k: v for k, v in forced_covers.items() if sum(1 for L in k if L >= 3) == 1}
        cancelled_2b = {k: v for k, v in forced_covers.items() if sum(1 for L in k if L >= 3) >= 2}
        print(f"\nGraph: {g['name']} (n={g['n']}, m={len(g['edges'])}, HC_undir={hc_undir}) | forced edge 0->{v1} (HC_through_edge={hc_per_edge[(0, v1)]})")
        print(f"  All cycle covers (unforced): {dict(sorted(all_covers.items()))}")
        print(f"  Forced 0->{v1} covers CANCELLED by char-2 reversal (2+ cycles >=3): {dict(sorted(cancelled_2b.items()))}")
        print(f"  Forced 0->{v1} covers SURVIVING Idea 2B (1 cycle >=3 + 2-cycles):   {dict(sorted(surviving_2b.items()))}")
        # Highlight unweighted F_2 false cancellation on Hamiltonian graphs
        if hc_undir > 0:
            cancelled_edges = [e for e, cnt in hc_per_edge.items() if cnt > 0 and not f2_unw_per[e[1]]]
            if cancelled_edges:
                print(f"  >> FALSE CANCELLATION in unweighted F_2 on edges {cancelled_edges}: "
                      f"HC counts = {[hc_per_edge[e] for e in cancelled_edges]} (even => cancel mod 2!)")

    # ------------------------------------------------------------------------
    # PART C: Idea 3A — Exact Nilpotent Ring F_2[x_e]/(x_e^2) via Berkowitz
    # ------------------------------------------------------------------------
    print("\n" + "=" * 98)
    print("[PART C] Idea 3A (Exact Nilpotent Ring R = F_2[x_1..x_m]/(x_e^2) via Berkowitz Determinant)")
    print("=" * 98)
    print(f"{'Graph':<14} {'n':>2} {'m':>2} {'Edge':>5} | {'True HC(e)':>10} {'Det Monomials':>13} {'Peak Terms':>11} {'Time(s)':>8} {'Status':>7}")
    print("-" * 80)
    for g, hc_undir, hc_per_edge, _, _ in results_summary:
        v1 = g["adj"][0][0]
        # For Hamiltonian graphs, pick an edge that actually lies on a HC if possible
        for cand in g["adj"][0]:
            if hc_per_edge[(0, cand)] > 0:
                v1 = cand
                break
        t0 = time.perf_counter()
        n_mon, peak = test_idea3a_exact_nilpotent_ring(g, v1)
        dt = time.perf_counter() - t0
        true_cnt = hc_per_edge[(0, v1)]
        status = "EXACT" if n_mon == true_cnt else "MISMATCH"
        print(f"{g['name']:<14} {g['n']:>2} {len(g['edges']):>2}  0->{v1:<2} | {true_cnt:>10} {n_mon:>13} {peak:>11} {dt:>8.3f} {status:>7}")

    # Also measure exponential blowup of active ring terms on dense graphs K_n (n=4..8)
    print("\n  Exponential growth of active monomials in R = F_2[x_e]/(x_e^2) on complete graphs K_n:")
    for kn in range(4, 9):
        kg = make_graph(f"K_{kn}", kn, [(i, j) for i in range(kn) for j in range(i + 1, kn)], f"Complete K_{kn}")
        t0 = time.perf_counter()
        n_mon, peak = test_idea3a_exact_nilpotent_ring(kg, 1)
        dt = time.perf_counter() - t0
        # Number of directed HCs through 0->1 in K_n is (n-2)!
        fact = 1
        for k in range(2, kn - 1):
            fact *= k
        print(f"    K_{kn} (n={kn}, m={len(kg['edges']):>2}): True HC(0->1)={(kn-2)}!={fact:<6} | "
              f"Det Monomials={n_mon:<6} | Peak Terms={peak:<6} | Time={dt:.3f}s")

    # ------------------------------------------------------------------------
    # PART D: Compression Wall — A_r = F_{2^16}[e_1..e_r]/(e_j^2), dim = 2^r
    # ------------------------------------------------------------------------
    print("\n" + "=" * 98)
    print("[PART D] Dimension Wall in Commutative Square-Zero Algebras A_r = F_{2^16}[e_1..e_r]/(e_j^2)")
    print("         Testing det_{A_r}(A) as r varies from 1 to n-1 (dim = 2^r)")
    print("=" * 98)
    for g, hc_undir, hc_per_edge, _, _ in results_summary:
        if g["n"] > 8:
            continue
        v1 = g["adj"][0][0]
        for cand in g["adj"][0]:
            if hc_per_edge[(0, cand)] > 0:
                v1 = cand
                break
        row_str = []
        for r in range(1, g["n"]):
            nz = test_idea3a_compressed_nilpotent(g, v1, r, rng)
            row_str.append(f"r={r}(2^{r}={1<<r}):{'1' if nz else '0'}")
        print(f"{g['name']:<14} (n={g['n']}, HC(0->{v1})={hc_per_edge[(0, v1)]}): " + "  ".join(row_str))

    # ------------------------------------------------------------------------
    # PART E: Idea 3B — Univariate Truncated Polynomial Ring F_{2^16}[t]/(t^d)
    # ------------------------------------------------------------------------
    print("\n" + "=" * 98)
    print("[PART E] Idea 3B: Univariate Truncated Ring F_{2^16}[t]/(t^d) on Petersen vs Mobius_10 (n=10)")
    print("=" * 98)
    for name in ("Petersen", "Mobius_10", "Toughness_8", "Cube_8"):
        g = next(x for x in graphs if x["name"] == name)
        v1 = g["adj"][0][0]
        n = g["n"]
        res_n, _ = test_idea3b_truncated_poly(g, v1, n, rng)       # mod t^n
        res_np1, poly = test_idea3b_truncated_poly(g, v1, n + 1, rng)  # mod t^{n+1}
        deg_nonzero = [i for i, c in enumerate(poly) if c != 0]
        print(f"  {name:<12} (n={n}): mod t^{n} -> {'NONZERO' if res_n else 'ZERO   '} | "
              f"mod t^{n+1} -> {'NONZERO' if res_np1 else 'ZERO   '} (nonzero degrees: {deg_nonzero})")


if __name__ == "__main__":
    main()
