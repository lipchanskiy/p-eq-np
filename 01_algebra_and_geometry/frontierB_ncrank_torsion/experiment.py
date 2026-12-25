#!/usr/bin/env python3
"""
Frontier B: The Exact Algebraic Fault Line Between
  - Non-Commutative Rank (nc-rank over the Free Skew Field -> Deterministic P, IQS 2017)
  - Commutative Rank (comm-rank over F(X) -> RP/BPP, Schwartz-Zippel)
  - Singularity over Quotient Rings with Relations (x_e^2 = 0, x_i^2 = x_i -> NP/coNP-hard)
and the Intermediate Non-Commutative Quadratic Zone:
  - Exterior Algebra Lambda(V) (x_i x_j = -x_j x_i, x_i^2 = 0)
  - Clifford Algebra Cl(V, Q) (x_i x_j + x_j x_i = c_ij, x_i^2 = 0)
  - Free Nilpotent Algebra N_2 = F_2<X>/(x_e^2 = 0) & Gelfand-Retakh Quasideterminants
  - Connection to Frontier A (IPS / ABP via Higman-Cohn Linearization)

Pure Python 3 (standard library only).
"""

import random
import time
from collections import Counter, defaultdict
from itertools import combinations


# ============================================================================
# 1. Exact Finite Field Arithmetic: F_p and F_{2^16}
# ============================================================================

class PrimeField:
    """Exact arithmetic in F_p."""
    def __init__(self, p=1_000_000_007):
        self.p = p
        self.name = f"F_{p}"
        self.char = p
        self.order = p

    def add(self, a, b):
        return (a + b) % self.p

    def sub(self, a, b):
        return (a - b) % self.p

    def neg(self, a):
        return (self.p - a) % self.p

    def mul(self, a, b):
        return (a * b) % self.p

    def inv(self, a):
        if a == 0:
            raise ZeroDivisionError("Zero inversion in PrimeField")
        return pow(a, self.p - 2, self.p)

    def elem(self, k):
        return k % self.p

    def rand_nonzero(self, rng):
        return rng.randrange(1, self.p)


class GF2_16:
    """Exact arithmetic in F_{2^16} = F_2[x] / (x^16 + x^12 + x^3 + x + 1)."""
    POLY = 0x1100B
    ORDER = 1 << 16
    MASK = ORDER - 1

    def __init__(self):
        self.name = "F_{2^16}"
        self.char = 2
        self.order = self.ORDER
        self.exp = [0] * (2 * self.MASK + 2)
        self.log = [-1] * self.ORDER
        x = 1
        for i in range(self.MASK):
            self.exp[i] = x
            self.exp[i + self.MASK] = x
            assert self.log[x] == -1
            self.log[x] = i
            x <<= 1
            if x & self.ORDER:
                x ^= self.POLY
        assert x == 1

    def add(self, a, b):
        return a ^ b

    def sub(self, a, b):
        return a ^ b

    def neg(self, a):
        return a

    def mul(self, a, b):
        if a == 0 or b == 0:
            return 0
        return self.exp[self.log[a] + self.log[b]]

    def inv(self, a):
        if a == 0:
            raise ZeroDivisionError("Zero inversion in GF(2^16)")
        return self.exp[self.MASK - self.log[a]]

    def elem(self, k):
        """Inject integer 0..65535 as distinct field element (1 -> 1, 2 -> x, etc.)."""
        return k & self.MASK

    def rand_nonzero(self, rng):
        return rng.randrange(1, self.ORDER)


FP = PrimeField(1_000_000_007)
GF = GF2_16()


# ============================================================================
# 2. Fast Exact Linear Algebra over PrimeField & GF(2^16)
# ============================================================================

def mat_rank(mat, F):
    """Exact rank of an r x c matrix over field F."""
    if not mat:
        return 0
    rows = len(mat)
    cols = len(mat[0])
    a = [row[:] for row in mat]
    r = 0
    if isinstance(F, PrimeField):
        p = F.p
        for c in range(cols):
            piv = -1
            for i in range(r, rows):
                if a[i][c] != 0:
                    piv = i
                    break
            if piv == -1:
                continue
            if piv != r:
                a[r], a[piv] = a[piv], a[r]
            inv_pv = pow(a[r][c], p - 2, p)
            row_r = a[r]
            for j in range(c, cols):
                if row_r[j]:
                    row_r[j] = (row_r[j] * inv_pv) % p
            for i in range(r + 1, rows):
                val = a[i][c]
                if val:
                    row_i = a[i]
                    for j in range(c, cols):
                        if row_r[j]:
                            row_i[j] = (row_i[j] - val * row_r[j]) % p
            r += 1
            if r == rows:
                break
        return r
    else:
        exp = F.exp
        log = F.log
        mask = F.MASK
        for c in range(cols):
            piv = -1
            for i in range(r, rows):
                if a[i][c] != 0:
                    piv = i
                    break
            if piv == -1:
                continue
            if piv != r:
                a[r], a[piv] = a[piv], a[r]
            inv_log = mask - log[a[r][c]]
            row_r = a[r]
            for j in range(c, cols):
                if row_r[j]:
                    row_r[j] = exp[(log[row_r[j]] + inv_log) % mask]
            for i in range(r + 1, rows):
                val = a[i][c]
                if val:
                    lv = log[val]
                    row_i = a[i]
                    for j in range(c, cols):
                        rj = row_r[j]
                        if rj:
                            row_i[j] ^= exp[lv + log[rj]]
            r += 1
            if r == rows:
                break
        return r


def mat_det(mat, F):
    """Exact determinant of an n x n matrix over field F."""
    n = len(mat)
    a = [row[:] for row in mat]
    det = 1
    if isinstance(F, PrimeField):
        p = F.p
        for c in range(n):
            piv = -1
            for i in range(c, n):
                if a[i][c] != 0:
                    piv = i
                    break
            if piv == -1:
                return 0
            if piv != c:
                a[c], a[piv] = a[piv], a[c]
                det = (p - det) % p
            pv = a[c][c]
            det = (det * pv) % p
            inv_pv = pow(pv, p - 2, p)
            row_c = a[c]
            for i in range(c + 1, n):
                val = a[i][c]
                if val:
                    fac = (val * inv_pv) % p
                    row_i = a[i]
                    for j in range(c + 1, n):
                        if row_c[j]:
                            row_i[j] = (row_i[j] - fac * row_c[j]) % p
                    row_i[c] = 0
        return det
    else:
        exp = F.exp
        log = F.log
        mask = F.MASK
        for c in range(n):
            piv = -1
            for i in range(c, n):
                if a[i][c] != 0:
                    piv = i
                    break
            if piv == -1:
                return 0
            if piv != c:
                a[c], a[piv] = a[piv], a[c]
            pv = a[c][c]
            det = exp[log[det] + log[pv]]
            inv_log = mask - log[pv]
            row_c = a[c]
            for i in range(c + 1, n):
                val = a[i][c]
                if val:
                    fac_log = (log[val] + inv_log) % mask
                    row_i = a[i]
                    for j in range(c + 1, n):
                        rc = row_c[j]
                        if rc:
                            row_i[j] ^= exp[fac_log + log[rc]]
                    row_i[c] = 0
        return det


class LinearMapInfo:
    """
    Gauss-Jordan decomposition E * A = R (RREF) for an N x N matrix A over F.
    Provides:
      - rank R
      - ker(A) basis
      - O(N^2) image membership test & right-inverse lift: A * v = w
    """
    def __init__(self, A, F):
        self.N = len(A)
        self.F = F
        N = self.N
        R = [row[:] for row in A]
        E = [[1 if i == j else 0 for j in range(N)] for i in range(N)]
        piv_cols = []
        r = 0
        if isinstance(F, PrimeField):
            p = F.p
            for c in range(N):
                piv = -1
                for i in range(r, N):
                    if R[i][c] != 0:
                        piv = i
                        break
                if piv == -1:
                    continue
                if piv != r:
                    R[r], R[piv] = R[piv], R[r]
                    E[r], E[piv] = E[piv], E[r]
                inv_pv = pow(R[r][c], p - 2, p)
                Rr = R[r]
                Er = E[r]
                for j in range(c, N):
                    if Rr[j]:
                        Rr[j] = (Rr[j] * inv_pv) % p
                for j in range(N):
                    if Er[j]:
                        Er[j] = (Er[j] * inv_pv) % p
                for i in range(N):
                    if i == r:
                        continue
                    val = R[i][c]
                    if val:
                        Ri = R[i]
                        Ei = E[i]
                        for j in range(c, N):
                            if Rr[j]:
                                Ri[j] = (Ri[j] - val * Rr[j]) % p
                        for j in range(N):
                            if Er[j]:
                                Ei[j] = (Ei[j] - val * Er[j]) % p
                piv_cols.append(c)
                r += 1
        else:
            exp = F.exp
            log = F.log
            mask = F.MASK
            for c in range(N):
                piv = -1
                for i in range(r, N):
                    if R[i][c] != 0:
                        piv = i
                        break
                if piv == -1:
                    continue
                if piv != r:
                    R[r], R[piv] = R[piv], R[r]
                    E[r], E[piv] = E[piv], E[r]
                inv_log = mask - log[R[r][c]]
                Rr = R[r]
                Er = E[r]
                for j in range(c, N):
                    if Rr[j]:
                        Rr[j] = exp[(log[Rr[j]] + inv_log) % mask]
                for j in range(N):
                    if Er[j]:
                        Er[j] = exp[(log[Er[j]] + inv_log) % mask]
                for i in range(N):
                    if i == r:
                        continue
                    val = R[i][c]
                    if val:
                        lv = log[val]
                        Ri = R[i]
                        Ei = E[i]
                        for j in range(c, N):
                            rj = Rr[j]
                            if rj:
                                Ri[j] ^= exp[lv + log[rj]]
                        for j in range(N):
                            ej = Er[j]
                            if ej:
                                Ei[j] ^= exp[lv + log[ej]]
                piv_cols.append(c)
                r += 1

        self.rank = r
        self.piv_cols = piv_cols
        self.R = R
        self.E = E
        piv_set = set(piv_cols)
        self.free_cols = [c for c in range(N) if c not in piv_set]

        # Kernel basis: for each free col fc, set v[fc]=1, v[piv_cols[i]] = -R[i][fc]
        ker = []
        for fc in self.free_cols:
            v = [0] * N
            v[fc] = 1
            for i, pc in enumerate(piv_cols):
                if R[i][fc]:
                    v[pc] = F.neg(R[i][fc])
            ker.append(v)
        self.ker = ker

    def in_im_and_lift(self, w):
        """
        Check if w in im(A). If yes, return (True, v) with A*v = w.
        If no, return (False, None).
        """
        N = self.N
        r = self.rank
        E = self.E
        F = self.F
        if isinstance(F, PrimeField):
            p = F.p
            # Check zero rows r..N-1 first
            for i in range(r, N):
                Ei = E[i]
                s = 0
                for j in range(N):
                    if w[j] and Ei[j]:
                        s = (s + Ei[j] * w[j]) % p
                if s != 0:
                    return False, None
            v = [0] * N
            for i, pc in enumerate(self.piv_cols):
                Ei = E[i]
                s = 0
                for j in range(N):
                    if w[j] and Ei[j]:
                        s = (s + Ei[j] * w[j]) % p
                v[pc] = s
            return True, v
        else:
            exp = F.exp
            log = F.log
            for i in range(r, N):
                Ei = E[i]
                s = 0
                for j in range(N):
                    wj = w[j]
                    eij = Ei[j]
                    if wj and eij:
                        s ^= exp[log[eij] + log[wj]]
                if s != 0:
                    return False, None
            v = [0] * N
            for i, pc in enumerate(self.piv_cols):
                Ei = E[i]
                s = 0
                for j in range(N):
                    wj = w[j]
                    eij = Ei[j]
                    if wj and eij:
                        s ^= exp[log[eij] + log[wj]]
                v[pc] = s
            return True, v


class IncrementalSpan:
    """Online echelon basis over field F for vectors of length dim."""
    def __init__(self, dim, F):
        self.dim = dim
        self.F = F
        self.pivots = {}  # col -> normalized vector (pivots[col][col] == 1)

    def add(self, vec):
        """Return True if vec was linearly independent and added, else False."""
        v = vec[:]
        F = self.F
        pivots = self.pivots
        dim = self.dim
        if isinstance(F, PrimeField):
            p = F.p
            for c in range(dim):
                val = v[c]
                if val == 0:
                    continue
                piv = pivots.get(c)
                if piv is None:
                    inv_val = pow(val, p - 2, p)
                    for j in range(c, dim):
                        if v[j]:
                            v[j] = (v[j] * inv_val) % p
                    pivots[c] = v
                    return True
                for j in range(c, dim):
                    if piv[j]:
                        v[j] = (v[j] - val * piv[j]) % p
            return False
        else:
            exp = F.exp
            log = F.log
            mask = F.MASK
            for c in range(dim):
                val = v[c]
                if val == 0:
                    continue
                piv = pivots.get(c)
                if piv is None:
                    inv_log = mask - log[val]
                    for j in range(c, dim):
                        if v[j]:
                            v[j] = exp[(log[v[j]] + inv_log) % mask]
                    pivots[c] = v
                    return True
                lv = log[val]
                for j in range(c, dim):
                    pj = piv[j]
                    if pj:
                        v[j] ^= exp[lv + log[pj]]
            return False

    def basis(self):
        return [self.pivots[c] for c in sorted(self.pivots.keys())]

    def __len__(self):
        return len(self.pivots)


def mat_vec(A, v, F):
    """Multiply n x n matrix A by vector v over F."""
    n = len(A)
    res = [0] * n
    if isinstance(F, PrimeField):
        p = F.p
        for i in range(n):
            Ai = A[i]
            s = 0
            for j in range(n):
                if Ai[j] and v[j]:
                    s = (s + Ai[j] * v[j]) % p
            res[i] = s
    else:
        exp = F.exp
        log = F.log
        for i in range(n):
            Ai = A[i]
            s = 0
            for j in range(n):
                a = Ai[j]
                vj = v[j]
                if a and vj:
                    s ^= exp[log[a] + log[vj]]
            res[i] = s
    return res


def subspace_image_dim(mats, basis_U, F):
    """Compute dim(B(U)) = dim(span{A_k u : k, u in U})."""
    if not basis_U or not mats:
        return 0
    n = len(mats[0])
    sp = IncrementalSpan(n, F)
    for u in basis_U:
        for A in mats:
            sp.add(mat_vec(A, u, F))
    return len(sp)


# ============================================================================
# 3. Exact Polynomial-Time Algorithm for nc-rank (Ivanyos-Qiao-Subrahmanyam 2017)
#    Second Wong Sequences + Deterministic Blow-up + Dual Certification
# ============================================================================

def build_blowup_matrix(mats, coeffs, d, F):
    """
    Build nd x nd matrix A = sum_k A_k (x) C_k in B^{[d]},
    where block (p, q) (size n x n) is sum_k C_k[p][q] * A_k.
    """
    n = len(mats[0])
    N = n * d
    A = [[0] * N for _ in range(N)]
    if isinstance(F, PrimeField):
        p_mod = F.p
        for k, Ak in enumerate(mats):
            Ck = coeffs[k]
            for bp in range(d):
                row_off = bp * n
                for bq in range(d):
                    c = Ck[bp][bq]
                    if c == 0:
                        continue
                    col_off = bq * n
                    for i in range(n):
                        Aki = Ak[i]
                        Ai = A[row_off + i]
                        for j in range(n):
                            if Aki[j]:
                                Ai[col_off + j] = (Ai[col_off + j] + c * Aki[j]) % p_mod
    else:
        exp = F.exp
        log = F.log
        for k, Ak in enumerate(mats):
            Ck = coeffs[k]
            for bp in range(d):
                row_off = bp * n
                for bq in range(d):
                    c = Ck[bp][bq]
                    if c == 0:
                        continue
                    lc = log[c]
                    col_off = bq * n
                    for i in range(n):
                        Aki = Ak[i]
                        Ai = A[row_off + i]
                        for j in range(n):
                            akij = Aki[j]
                            if akij:
                                Ai[col_off + j] ^= exp[lc + log[akij]]
    return A


def add_scaled_block(A, Ak, p_blk, q_blk, lam, F):
    """Return copy of A + lam * (Ak (x) E_{p_blk, q_blk})."""
    n = len(Ak)
    res = [row[:] for row in A]
    ro = p_blk * n
    co = q_blk * n
    if isinstance(F, PrimeField):
        p_mod = F.p
        for i in range(n):
            Aki = Ak[i]
            ri = res[ro + i]
            for j in range(n):
                if Aki[j]:
                    ri[co + j] = (ri[co + j] + lam * Aki[j]) % p_mod
    else:
        exp = F.exp
        log = F.log
        if lam == 0:
            return res
        ll = log[lam]
        for i in range(n):
            Aki = Ak[i]
            ri = res[ro + i]
            for j in range(n):
                akij = Aki[j]
                if akij:
                    ri[co + j] ^= exp[ll + log[akij]]
    return res


def second_wong_sequence(A, info, mats, d, F):
    """
    Compute the Second Wong Sequence (V_i, W_i) of (A, B^{[d]}):
      W_0 = {0}, V_0 = ker(A),
      W_{i+1} = B^{[d]}(V_i), V_{i+1} = A^{-1}(W_{i+1}).

    Tracks exact parent pointers on basis vectors of V_i so that if W_ell
    escapes im(A), we immediately recover an explicit Wong chain:
      v_0 in ker(A), B_1 v_0 = A v_1, ..., B_{ell-1} v_{ell-2} = A v_{ell-1},
      B_ell v_{ell-1} not in im(A),
    where each B_s = A_{k_s} (x) E_{p_s, q_s}.

    Returns:
      ("shrunk", U_basis, Z_dim) if W^* <= im(A), OR
      ("chain", ell, chain_ops, v0) where chain_ops = [(k_1, p_1, q_1), ..., (k_ell, p_ell, q_ell)].
    """
    n = len(mats[0])
    N = n * d
    m = len(mats)

    V_span = IncrementalSpan(N, F)
    # List of (vector, parent_idx, op=(k, p, q))
    V_nodes = []
    frontier_indices = []
    for v in info.ker:
        if V_span.add(v):
            idx = len(V_nodes)
            V_nodes.append((v, -1, None))
            frontier_indices.append(idx)

    # Also track U_span = proj(V) in F^n and Z_span = B(U) in F^n for fast stabilization
    U_span = IncrementalSpan(n, F)
    Z_span = IncrementalSpan(n, F)

    ell = 0
    while frontier_indices:
        ell += 1
        next_frontier = []
        # Collect new coordinate blocks from frontier vectors (preserving node index & q)
        new_blocks = []  # (node_idx, q, u_vec)
        for node_idx in frontier_indices:
            v = V_nodes[node_idx][0]
            for q in range(d):
                u = v[q * n:(q + 1) * n]
                if any(u) and U_span.add(u):
                    new_blocks.append((node_idx, q, u))

        if not new_blocks:
            break

        # Apply all A_k to new blocks u, and place in all target blocks p in [d]
        for node_idx, q, u in new_blocks:
            for k in range(m):
                z = mat_vec(mats[k], u, F)
                if not any(z):
                    continue
                if not Z_span.add(z):
                    continue
                # z is a genuinely new direction in Z = B(U); test z (x) e_p in im(A) for all p
                for p_blk in range(d):
                    w_full = [0] * N
                    w_full[p_blk * n:(p_blk + 1) * n] = z
                    ok, lift_v = info.in_im_and_lift(w_full)
                    if not ok:
                        # Reconstruct exact chain from V_0 = ker(A) to this escape step!
                        chain = [(k, p_blk, q)]
                        cur = node_idx
                        while V_nodes[cur][1] != -1:
                            _, par, op = V_nodes[cur]
                            chain.append(op)
                            cur = par
                        chain.reverse()
                        return ("chain", len(chain), chain, V_nodes[cur][0])
                    if V_span.add(lift_v):
                        new_idx = len(V_nodes)
                        V_nodes.append((lift_v, node_idx, (k, p_blk, q)))
                        next_frontier.append(new_idx)

        frontier_indices = next_frontier

    # Stabilized with W^* <= im(A)!
    return ("shrunk", U_span.basis(), len(Z_span))


def iqs_nc_rank(mats, F, max_d=12, verify=True):
    """
    Exact deterministic Ivanyos-Qiao-Subrahmanyam (2017) algorithm for nc-rank
    of linear matrix space B = <A_1, ..., A_m> <= M(n x n, F).

    Returns dict with:
      nc_rank: exact integer
      shrunk_U: basis of optimal shrunk subspace U <= F^n
      dim_U: dim(U)
      dim_BU: dim(B(U))
      blowup_d: witness blow-up size d
      steps: number of Wong-sequence iterations
      certified: True (dual lower & upper bounds verified!)
    """
    n = len(mats[0])
    m = len(mats)
    if m == 0 or all(all(x == 0 for row in Ak for x in row) for Ak in mats):
        U = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
        return {
            "nc_rank": 0, "shrunk_U": U, "dim_U": n, "dim_BU": 0,
            "blowup_d": 1, "steps": 1, "certified": True,
        }

    d = 1
    coeffs = [[[0] * d for _ in range(d)] for _ in range(m)]
    A = [[0] * n for _ in range(n)]
    steps = 0

    while True:
        steps += 1
        info = LinearMapInfo(A, F)
        R = info.rank

        # Quick check: full rank R == n * d => nc_rank == n, U = {0}!
        if R == n * d:
            return {
                "nc_rank": n, "shrunk_U": [], "dim_U": 0, "dim_BU": 0,
                "blowup_d": d, "steps": steps, "certified": True,
            }

        res = second_wong_sequence(A, info, mats, d, F)
        if res[0] == "shrunk":
            _, U_basis, dim_BU = res
            dim_U = len(U_basis)
            assert R % d == 0, f"Impossible: W^* <= im(A) yet d={d} does not divide R={R}!"
            nc_r = R // d
            if verify:
                # Independently verify BOTH dual certificates:
                # 1) Lower bound: rank(sum A_k (x) C_k) == d * nc_r
                A_check = build_blowup_matrix(mats, coeffs, d, F)
                assert mat_rank(A_check, F) == d * nc_r
                # 2) Upper bound: dim(U) - dim(B(U)) == n - nc_r
                actual_dim_BU = subspace_image_dim(mats, U_basis, F)
                assert dim_U - actual_dim_BU == n - nc_r, (
                    f"Shrunk subspace mismatch: {dim_U} - {actual_dim_BU} != {n} - {nc_r}"
                )
            return {
                "nc_rank": nc_r, "shrunk_U": U_basis,
                "dim_U": dim_U, "dim_BU": dim_BU,
                "blowup_d": d, "steps": steps, "certified": True,
            }

        # Otherwise, W_ell escapes im(A) with explicit Wong chain!
        _, ell, chain, _v0 = res

        if ell == 1:
            # Deterministic rank-1 increment inside the SAME d!
            k_bad, p_bad, q_bad = chain[0]
            increased = False
            for t in range(1, R + 3):
                lam = F.elem(t)
                if lam == 0:
                    continue
                A_try = add_scaled_block(A, mats[k_bad], p_bad, q_bad, lam, F)
                if mat_rank(A_try, F) > R:
                    coeffs[k_bad][p_bad][q_bad] = F.add(coeffs[k_bad][p_bad][q_bad], lam)
                    A = A_try
                    increased = True
                    break
            assert increased, "Ell=1 increment failed (field too small?)"
            continue

        # ell >= 2: First try deterministic in-place rank increment inside the SAME d!
        # (Essential when d does not divide R, or when d is already large enough!)
        increased = False

        # Strategy 2a: Try deterministic Vandermonde-weighted perturbations inside B^{[d]}
        # Specifically, combine chain generators with distinct deterministic powers of alpha
        # and also try general deterministic Vandermonde probe in B^{[d]} (zero randomness!).
        for probe_seed in (1, 2, 3):
            # Build deterministic probe B_probe in B^{[d]}
            probe_coeffs = [[[0] * d for _ in range(d)] for _ in range(m)]
            if probe_seed == 1:
                # Sparse probe supported on the chain generators with shifted blocks
                alpha = 3
                val = 1
                for idx_c, (kc, pc, qc) in enumerate(chain):
                    for bp in range(d):
                        for bq in range(d):
                            val = (val * alpha + idx_c + 1) % (F.order - 1)
                            if val == 0:
                                val = 1
                            probe_coeffs[kc][bp][bq] = F.add(probe_coeffs[kc][bp][bq], F.elem(val))
            else:
                # Deterministic Vandermonde-like linear combination over all generators in B^{[d]}
                base = 5 * probe_seed + 2
                val = 1
                for k in range(m):
                    for bp in range(d):
                        for bq in range(d):
                            val = (val * base + 7 * k + 3 * bp + bq + 1) % (F.order - 1)
                            if val == 0:
                                val = 1
                            probe_coeffs[k][bp][bq] = F.elem(val)

            B_probe = build_blowup_matrix(mats, probe_coeffs, d, F)
            # Test A + lam * B_probe for lam = 1..R+2 (deterministic)
            for t in range(1, min(R + 3, 10)):
                lam = F.elem(t)
                A_try = [
                    [F.add(A[i][j], F.mul(lam, B_probe[i][j])) for j in range(n * d)]
                    for i in range(n * d)
                ]
                if mat_rank(A_try, F) > R:
                    for k in range(m):
                        for bp in range(d):
                            for bq in range(d):
                                coeffs[k][bp][bq] = F.add(
                                    coeffs[k][bp][bq], F.mul(lam, probe_coeffs[k][bp][bq])
                                )
                    A = A_try
                    increased = True
                    break
            if increased:
                break

        if increased:
            continue

        # Strategy 2b: Current blow-up d is genuinely stuck (r_max(d) == R == r*d < d*nc_rank)!
        # Try minimal additive blow-up d_new = d + 1 first (keeps d minimal, e.g. d=2 for skew-sym),
        # and fall back to exact guaranteed Wong-chain ell-block blow-up M_ell + lam * B_ell (x) E_{ell,1}!
        assert R % d == 0, f"In-place increment failed when d={d} does not divide R={R}!"
        cur_r = R // d

        # Try additive d_new = d + 1 with deterministic Vandermonde matrix in B^{[d+1]}
        if d + 1 <= max_d:
            d_try = d + 1
            c_try = [[[0] * d_try for _ in range(d_try)] for _ in range(m)]
            base = 17 + 13 * d_try
            val = 1
            for k in range(m):
                for bp in range(d_try):
                    for bq in range(d_try):
                        val = (val * base + 11 * k + 5 * bp + 3 * bq + 1) % (F.order - 1)
                        if val == 0:
                            val = 1
                        c_try[k][bp][bq] = F.elem(val)
            A_try = build_blowup_matrix(mats, c_try, d_try, F)
            R_try = mat_rank(A_try, F)
            if R_try > cur_r * d_try:
                d = d_try
                coeffs = c_try
                A = A_try
                continue

        # Exact deterministic Wong-chain ell-block blow-up:
        # M_0 has A on the ell diagonal blocks and B_{ell-1}, ..., B_1 on the superdiagonal;
        # adding lam * (B_ell (x) E_{ell-1, 0}) is MATHEMATICALLY GUARANTEED to have rank >= ell*R + 1!
        d_new = ell * d
        c_new = [[[0] * d_new for _ in range(d_new)] for _ in range(m)]
        # Diagonal blocks: copy coeffs into each of the ell blocks
        for blk in range(ell):
            off = blk * d
            for k in range(m):
                for bp in range(d):
                    for bq in range(d):
                        c_new[k][off + bp][off + bq] = coeffs[k][bp][bq]
        # Superdiagonal blocks: block (blk, blk+1) gets B_{ell - 1 - blk} for blk = 0..ell-2
        for blk in range(ell - 1):
            kc, pc, qc = chain[ell - 2 - blk]
            ro = blk * d + pc
            co = (blk + 1) * d + qc
            c_new[kc][ro][co] = F.add(c_new[kc][ro][co], 1)

        M0 = build_blowup_matrix(mats, c_new, d_new, F)
        R0 = mat_rank(M0, F)
        if R0 > ell * R:
            d = d_new
            coeffs = c_new
            A = M0
            continue

        # Add lam * B_ell in bottom-left block (ell-1, 0)
        k_last, p_last, q_last = chain[ell - 1]
        ro_last = (ell - 1) * d + p_last
        co_last = q_last
        found_blowup = False
        for t in range(1, ell * R + 3):
            lam = F.elem(t)
            if lam == 0:
                continue
            M_try = add_scaled_block(M0, mats[k_last], ro_last, co_last, lam, F)
            if mat_rank(M_try, F) > ell * R:
                c_new[k_last][ro_last][co_last] = F.add(c_new[k_last][ro_last][co_last], lam)
                d = d_new
                coeffs = c_new
                A = M_try
                found_blowup = True
                break
        assert found_blowup, "Exact Wong-chain blow-up failed!"


def comm_rank(mats, F, rng=None, trials=8):
    """
    Compute commutative rank of L(X) = sum_k A_k x_k over F(X)
    via Schwartz-Zippel evaluations over F (error prob < (n/|F|)^trials).
    """
    if rng is None:
        rng = random.Random(2026)
    n = len(mats[0])
    m = len(mats)
    best = 0
    for _ in range(trials):
        A = [[0] * n for _ in range(n)]
        for k in range(m):
            c = F.rand_nonzero(rng)
            Ak = mats[k]
            for i in range(n):
                for j in range(n):
                    if Ak[i][j]:
                        A[i][j] = F.add(A[i][j], F.mul(c, Ak[i][j]))
        r = mat_rank(A, F)
        if r > best:
            best = r
            if best == n:
                break
    return best


def affine_comm_rank(A0, mats, F, rng=None, trials=8):
    """Compute commutative rank of affine pencil A0 + sum_k A_k x_k over F(X)."""
    if rng is None:
        rng = random.Random(2026)
    n = len(A0)
    m = len(mats)
    best = 0
    for _ in range(trials):
        A = [row[:] for row in A0]
        for k in range(m):
            c = F.rand_nonzero(rng)
            Ak = mats[k]
            for i in range(n):
                for j in range(n):
                    if Ak[i][j]:
                        A[i][j] = F.add(A[i][j], F.mul(c, Ak[i][j]))
        r = mat_rank(A, F)
        if r > best:
            best = r
            if best == n:
                break
    return best


# ============================================================================
# 4. Graph Library (reusing exact graphs from Path 2 + PM test graphs)
# ============================================================================

def make_graph(name, n, edges, desc=""):
    adj = [set() for _ in range(n)]
    clean = []
    seen = set()
    for u, v in edges:
        if u > v:
            u, v = v, u
        if u != v and (u, v) not in seen:
            seen.add((u, v))
            clean.append((u, v))
            adj[u].add(v)
            adj[v].add(u)
    clean.sort()
    return {
        "name": name, "n": n, "edges": clean,
        "adj": [sorted(s) for s in adj], "desc": desc,
    }


def build_graphs():
    petersen_edges = (
        [(i, (i + 1) % 5) for i in range(5)]
        + [(5 + i, 5 + ((i + 2) % 5)) for i in range(5)]
        + [(i, i + 5) for i in range(5)]
    )
    tietze_edges = [e for e in petersen_edges if 0 not in e] + [
        (0, 10), (10, 11), (11, 0), (0, 1), (10, 4), (11, 5),
    ]
    graphs = {
        "K3": make_graph("K3", 3, [(0, 1), (1, 2), (2, 0)], "Triangle K_3 (odd)"),
        "Star_4": make_graph("Star_4", 4, [(0, 1), (0, 2), (0, 3)], "Star K_{1,3} (no frac PM)"),
        "C5": make_graph("C5", 5, [(i, (i + 1) % 5) for i in range(5)], "5-cycle (odd)"),
        "2xK3": make_graph(
            "2xK3", 6,
            [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)],
            "2 disjoint triangles (no PM, no HC)",
        ),
        "K3_bridge_K3": make_graph(
            "K3_bridge_K3", 6,
            [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (2, 3)],
            "2 triangles + bridge (has PM, no HC)",
        ),
        "K3_3": make_graph(
            "K3_3", 6,
            [(u, v) for u in range(3) for v in range(3, 6)],
            "Complete bipartite K_{3,3} (has PM, has HC)",
        ),
        "K2_4": make_graph(
            "K2_4", 6,
            [(u, v) for u in range(2) for v in range(2, 6)],
            "Complete bipartite K_{2,4} (no PM, no frac PM)",
        ),
        "Prism_6": make_graph(
            "Prism_6", 6,
            [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)],
            "Triangular prism (has PM, has HC)",
        ),
        "Wheel_7": make_graph(
            "Wheel_7", 7,
            [(0, i) for i in range(1, 7)] + [(i, 1 + (i % 6)) for i in range(1, 7)],
            "Wheel W_7 (odd n, has HC)",
        ),
        "Toughness_8": make_graph(
            "Toughness_8", 8,
            [(0, 1), (2, 3), (4, 5), (6, 7),
             (0, 2), (1, 3), (0, 4), (1, 5), (0, 6), (1, 7)],
            "2-conn non-tough (has PM, C4+2K2, no HC)",
        ),
        "Toughness_8p": make_graph(
            "Toughness_8p", 8,
            # Isomorphic to Toughness_8 with vertices 3 <-> 4 swapped so K2's are (2,4),(3,5),(6,7)
            [(0, 1), (2, 4), (3, 5), (6, 7),
             (0, 2), (1, 4), (0, 3), (1, 5), (0, 6), (1, 7)],
            "Relabeled Toughness_8 (non-adjacent 2-cycles in row order)",
        ),
        "Cube_8": make_graph(
            "Cube_8", 8,
            [(u, u ^ (1 << b)) for u in range(8) for b in range(3)],
            "Hypercube Q_3 (bipartite, has PM & HC)",
        ),
        "3xK3_star_10": make_graph(
            "3xK3_star_10", 10,
            # Vertex 0 joined to 3 disjoint triangles (1,2,3), (4,5,6), (7,8,9):
            # Tutte violator S={0} -> 3 odd components => max matching = 4 (size 8),
            # yet fractional PM exists (weight 5 -> size 10)!
            [(0, 1), (0, 4), (0, 7),
             (1, 2), (2, 3), (3, 1),
             (4, 5), (5, 6), (6, 4),
             (7, 8), (8, 9), (9, 7)],
            "Hub + 3 triangles (NO PM, max match=4, FULL frac PM=5)",
        ),
        "Petersen": make_graph(
            "Petersen", 10, petersen_edges,
            "Petersen graph (3-reg, hypohamiltonian, has PM, NO HC)",
        ),
        "Mobius_10": make_graph(
            "Mobius_10", 10,
            [(i, (i + 1) % 10) for i in range(10)] + [(i, i + 5) for i in range(5)],
            "Mobius ladder M_10 (3-reg, has PM & HC)",
        ),
        "Tietze_12": make_graph(
            "Tietze_12", 12, tietze_edges,
            "Tietze graph (3-reg, has PM, NO HC)",
        ),
        "Prism_12": make_graph(
            "Prism_12", 12,
            [(i, (i + 1) % 6) for i in range(6)]
            + [(6 + i, 6 + ((i + 1) % 6)) for i in range(6)]
            + [(i, i + 6) for i in range(6)],
            "Hexagonal prism (3-reg, has PM & HC)",
        ),
    }
    return graphs


def count_hc_dp(g):
    """Exact number of undirected HCs and directed HCs per edge 0 -> v1."""
    n = g["n"]
    adj = g["adj"]
    full = (1 << n) - 1
    per_edge = {}
    total_dir = 0
    for v1 in adj[0]:
        dp = defaultdict(int)
        dp[(1 | (1 << v1), v1)] = 1
        for mask in range(1, 1 << n):
            if not ((mask & 1) and (mask & (1 << v1))):
                continue
            for u in range(n):
                cnt = dp.get((mask, u), 0)
                if cnt == 0:
                    continue
                for w in adj[u]:
                    if not (mask & (1 << w)):
                        dp[(mask | (1 << w), w)] += cnt
        c = sum(dp.get((full, u), 0) for u in adj[0] if u != v1)
        per_edge[v1] = c
        total_dir += c
    return total_dir // 2, per_edge


def max_matching_exact(g):
    """Exact maximum matching size via bitmask DP (for n <= 14)."""
    n = g["n"]
    edges = g["edges"]
    dp = [-1] * (1 << n)
    dp[0] = 0
    best = 0
    for mask in range(1 << n):
        cur = dp[mask]
        if cur < 0:
            continue
        if cur > best:
            best = cur
        # Pick first unmatched vertex u to avoid duplicate branching
        u = 0
        while u < n and (mask & (1 << u)):
            u += 1
        if u >= n:
            continue
        # Option 1: leave u unmatched
        m1 = mask | (1 << u)
        if cur > dp[m1]:
            dp[m1] = cur
        # Option 2: match u with an unmatched neighbor v
        for v in g["adj"][u]:
            if not (mask & (1 << v)):
                m2 = mask | (1 << u) | (1 << v)
                if cur + 1 > dp[m2]:
                    dp[m2] = cur + 1
    return best


def max_2matching_exact(g):
    """
    2 * (max fractional matching) = n - max_{S independent} (|S| - |N(S)|)
    (by Tutte/Balinski/Lovasz half-integral matching theorem).
    """
    n = g["n"]
    adj_mask = [0] * n
    for u, v in g["edges"]:
        adj_mask[u] |= (1 << v)
        adj_mask[v] |= (1 << u)
    max_def = 0
    for mask in range(1, 1 << n):
        # Check if mask is independent and compute N(mask)
        nb = 0
        ok = True
        tmp = mask
        cnt = 0
        while tmp:
            lsb = tmp & -tmp
            u = lsb.bit_length() - 1
            tmp ^= lsb
            cnt += 1
            if adj_mask[u] & mask:
                ok = False
                break
            nb |= adj_mask[u]
        if ok:
            df = cnt - nb.bit_count()
            if df > max_def:
                max_def = df
    return n - max_def


# ============================================================================
# 5. Matrix Pencils & Exact Ring Determinant (Berkowitz over F_2[x]/(x_e^2))
# ============================================================================

def tutte_pencil(g, F, skew=True):
    """
    Build linear matrix pencil L(X) = sum_{e=(u,v)} x_e A_e:
      - skew=True (for char != 2): A_e[u][v] = 1, A_e[v][u] = -1
      - skew=False (for char 2):   A_e[u][v] = 1, A_e[v][u] = 1
    """
    n = g["n"]
    mats = []
    minus1 = F.neg(1) if skew else 1
    for u, v in g["edges"]:
        M = [[0] * n for _ in range(n)]
        M[u][v] = 1
        M[v][u] = minus1
        mats.append(M)
    return mats


def hc_root_pencil(g, v1, F, symmetric=True):
    """
    Root-broken Hamiltonian Cycle linear matrix pencil L_HC(X) for edge 0 -> v1:
      Row 0 has ONLY (0, v1) with variable x_{0,v1}; entry (v1, 0) = 0;
      All other edges e=(u,v) have A_e[u][v] = 1, A_e[v][u] = (+1 if symmetric else -1).
    """
    n = g["n"]
    mats = []
    other_sign = 1 if symmetric else F.neg(1)
    for u, v in g["edges"]:
        M = [[0] * n for _ in range(n)]
        if (u, v) == (0, v1) or (v, u) == (0, v1):
            M[0][v1] = 1
        elif u == 0:
            M[v][0] = other_sign
        elif v == 0:
            M[u][0] = other_sign
        else:
            M[u][v] = 1
            M[v][u] = other_sign
        mats.append(M)
    return mats


def berkowitz_det_nilpotent_f2(g, v1):
    """
    Exact determinant of root-broken adjacency matrix over R = F_2[x_e]/(x_e^2)
    via Samuelson-Berkowitz division-free algorithm.
    Returns number of surviving square-free monomials (== exact #HC through 0->v1).
    """
    n = g["n"]
    edge_id = {e: idx for idx, e in enumerate(g["edges"])}
    # Elements of R are Python frozenset/set of bitmasks (sum of square-free monomials mod 2)
    zero = set()
    one = {0}

    def r_add(a, b):
        if not a:
            return set(b)
        if not b:
            return set(a)
        return a ^ b

    def r_mul(a, b):
        if not a or not b:
            return set()
        res = set()
        for ma in a:
            for mb in b:
                if (ma & mb) == 0:
                    m = ma | mb
                    if m in res:
                        res.remove(m)
                    else:
                        res.add(m)
        return res

    # Build matrix A over R (with A[0][v1] = 1, A[v1][0] = 0, rest x_e)
    A = [[set() for _ in range(n)] for _ in range(n)]
    for idx, (u, v) in enumerate(g["edges"]):
        if (u, v) == (0, v1) or (v, u) == (0, v1):
            A[0][v1] = {0}
        elif u == 0:
            A[v][0] = {1 << idx}
        elif v == 0:
            A[u][0] = {1 << idx}
        else:
            A[u][v] = {1 << idx}
            A[v][u] = {1 << idx}

    # Berkowitz algorithm (over char 2, signs are all +1)
    p_vec = [one]  # characteristic polynomial coefficients (degree 0 -> n)
    for k in range(n - 1, -1, -1):
        sub_sz = n - 1 - k
        # Extract R_row (1 x sub_sz), C_col (sub_sz x 1), M (sub_sz x sub_sz)
        R_row = [A[k][k + 1 + j] for j in range(sub_sz)]
        C_col = [A[k + 1 + i][k] for i in range(sub_sz)]
        # Compute c_0 = 1, c_1 = A[k][k], c_{t+2} = R_row * M^t * C_col
        c = [one, A[k][k]]
        if sub_sz > 0:
            v_cur = C_col[:]  # M^0 * C_col
            for t in range(sub_sz):
                # dot(R_row, v_cur)
                s = set()
                for j in range(sub_sz):
                    if R_row[j] and v_cur[j]:
                        s ^= r_mul(R_row[j], v_cur[j])
                c.append(s)
                if t + 1 < sub_sz:
                    v_next = [set() for _ in range(sub_sz)]
                    for i in range(sub_sz):
                        si = set()
                        for j in range(sub_sz):
                            mij = A[k + 1 + i][k + 1 + j]
                            if mij and v_cur[j]:
                                si ^= r_mul(mij, v_cur[j])
                        v_next[i] = si
                    v_cur = v_next
        # Toeplitz multiply: new_p[i] = sum_{j=0}^{min(i, len(c)-1)} c[j] * p_vec[i-j]
        new_len = len(p_vec) + 1
        new_p = [set() for _ in range(new_len)]
        for i in range(new_len):
            s = set()
            for j in range(min(i + 1, len(c))):
                pj_idx = i - j
                if pj_idx < len(p_vec) and c[j] and p_vec[pj_idx]:
                    s ^= r_mul(c[j], p_vec[pj_idx])
            new_p[i] = s
        p_vec = new_p
    return len(p_vec[n])


# ============================================================================
# 6. Intermediate Non-Commutative Quadratic Algebras:
#    6A. Exterior Algebra Lambda(V) over F_p (exact & compressed Lambda(F_p^r))
#    6B. Clifford Algebra Cl_{2k}(F_p) ~= M_{2^k}(F_p) with isotropic x_e^2 = 0
#    6C. Free Nilpotent Algebra N_2 = F_2<X>/(x_e^2=0), 4D Rep M_2(F_{2^16}),
#        and Gelfand-Retakh Quasideterminants |I - t A|_{v0, v0}
# ============================================================================

def enumerate_root_cycle_covers(g, v1):
    """
    Enumerate ALL directed cycle covers sigma of g with sigma(0) = v1, sigma(v1) != 0.
    Returns list of (perm, sgn_int) where sgn_int in {+1, -1}.
    """
    n = g["n"]
    out_opts = [list(g["adj"][i]) for i in range(n)]
    out_opts[0] = [v1]
    out_opts[v1] = [w for w in out_opts[v1] if w != 0]
    order = sorted(range(n), key=lambda u: len(out_opts[u]))
    perm = [-1] * n
    used = [False] * n
    covers = []

    def bt(idx):
        if idx == n:
            # Compute sign (-1)^{n - c(perm)}
            vis = [False] * n
            cyc = 0
            for i in range(n):
                if not vis[i]:
                    cyc += 1
                    cur = i
                    while not vis[cur]:
                        vis[cur] = True
                        cur = perm[cur]
            sgn = 1 if ((n - cyc) % 2 == 0) else -1
            covers.append((perm[:], sgn))
            return
        u = order[idx]
        for v in out_opts[u]:
            if not used[v]:
                used[v] = True
                perm[u] = v
                bt(idx + 1)
                used[v] = False

    bt(0)
    return covers


def rdet_exterior_exact(g, v1, skew=True, F=FP):
    """
    Exact row-ordered determinant rdet(A) = sum_sigma sgn(sigma) A_{0,s(0)} ... A_{n-1,s(n-1)}
    over the Exterior (Grassmann) Algebra Lambda(F_p^m) (x_i x_j = -x_j x_i, x_i^2 = 0).
      - A[0][v1] = 1 (in Lambda^0), A[v1][0] = 0
      - For other edges e=(u,v) with u<v: A[u][v] = x_e, A[v][u] = (-x_e if skew else +x_e).
    Returns number of surviving non-zero Grassmann monomials.
    """
    p = F.p
    edge_id = {e: idx for idx, e in enumerate(g["edges"])}
    covers = enumerate_root_cycle_covers(g, v1)
    acc = defaultdict(int)  # bitmask -> coeff mod p

    for perm, sgn in covers:
        mask = 0
        sign = sgn
        zero_term = False
        for u, v in enumerate(perm):
            if u == 0 and v == v1:
                continue  # factor 1 in Lambda^0
            if u < v:
                eid = edge_id[(u, v)]
            else:
                eid = edge_id[(v, u)]
                if skew:
                    sign = -sign
            bit = 1 << eid
            if mask & bit:
                zero_term = True  # x_e^2 = 0!
                break
            # Koszul sign: number of bits in mask strictly greater than eid
            higher = (mask >> (eid + 1)).bit_count()
            if higher & 1:
                sign = -sign
            mask |= bit
        if not zero_term:
            acc[mask] = (acc[mask] + sign) % p

    return sum(1 for c in acc.values() if c != 0)


def rdet_exterior_compressed(g, v1, r, rng, F=FP):
    """
    Test compressed Exterior Algebra Lambda(F_p^r) (dim = 2^r) where each edge
    is mapped to a random 1-form x_e = sum_{j=0}^{r-1} c_{e,j} eps_j in Lambda^1(F_p^r).
    Since entries are in Lambda^1, rdet of skew-symmetric A equals sum over HCs of
    det(C_H) * (eps_0 ^ ... ^ eps_{n-2}) when r = n-1, and 0 when r < n-1!
    Here we compute the FULL exact element in Lambda(F_p^r) (all 2^r basis vectors)
    directly from the row-ordered determinant over all cycle covers!
    """
    p = F.p
    m = len(g["edges"])
    edge_id = {e: idx for idx, e in enumerate(g["edges"])}
    # Random 1-form for each edge: list of r coeffs in F_p
    forms = [[rng.randrange(1, p) for _ in range(r)] for _ in range(m)]
    covers = enumerate_root_cycle_covers(g, v1)

    # Pre-multiply 1-forms in Lambda(F_p^r): a wedge of k 1-forms is a dict mask -> coeff
    total = defaultdict(int)
    for perm, sgn in covers:
        # Collect the list of (edge_id, edge_sign) in row order
        factors = []
        for u, v in enumerate(perm):
            if u == 0 and v == v1:
                continue
            if u < v:
                factors.append((edge_id[(u, v)], 1))
            else:
                factors.append((edge_id[(v, u)], -1))
        # Early exit: if len(factors) > r, any wedge of > r 1-forms in Lambda(F^r) is 0!
        if len(factors) > r:
            continue
        # Multiply 1-forms in Lambda(F_p^r)
        cur = {0: sgn % p}
        for eid, esgn in factors:
            vec = forms[eid]
            nxt = defaultdict(int)
            for mask, coeff in cur.items():
                if esgn == -1:
                    coeff = (p - coeff) % p
                for j in range(r):
                    bit = 1 << j
                    if mask & bit:
                        continue
                    c = (coeff * vec[j]) % p
                    if (mask >> (j + 1)).bit_count() & 1:
                        c = (p - c) % p
                    nm = mask | bit
                    nxt[nm] = (nxt[nm] + c) % p
            cur = {m_: c_ for m_, c_ in nxt.items() if c_ != 0}
            if not cur:
                break
        for mask, c in cur.items():
            total[mask] = (total[mask] + c) % p
    return any(c != 0 for c in total.values())


def build_clifford_generators(k, F):
    """
    Construct faithful representation of split Clifford algebra Cl_{2k}(F) ~= M_{2^k}(F)
    with hyperbolic isotropic basis u_0..u_{k-1}, v_0..v_{k-1}:
      u_j^2 = 0, v_j^2 = 0, u_j v_j + v_j u_j = I,
      u_i u_j + u_j u_i = 0, v_i v_j + v_j v_i = 0, u_i v_j + v_j u_i = 0 (i != j).
    Dimension of matrix = 2^k, algebra dimension = 4^k = 2^{2k}.
    """
    dim = 1 << k
    p = F.p
    # Standard Jordan-Wigner representation on 2^k basis states |b_0 ... b_{k-1}>
    u_mats = []
    v_mats = []
    for j in range(k):
        U = [[0] * dim for _ in range(dim)]
        V = [[0] * dim for _ in range(dim)]
        bit = 1 << j
        low_mask = bit - 1
        for state in range(dim):
            parity = (state & low_mask).bit_count() & 1
            sgn = (p - 1) if parity else 1
            if not (state & bit):
                # u_j raises bit j: |0> -> |1>
                U[state | bit][state] = sgn
            else:
                # v_j lowers bit j: |1> -> |0>
                V[state ^ bit][state] = sgn
        u_mats.append(U)
        v_mats.append(V)
    return u_mats, v_mats


def mat_mul_fp(A, B, p):
    d = len(A)
    C = [[0] * d for _ in range(d)]
    for i in range(d):
        Ai = A[i]
        Ci = C[i]
        for k in range(d):
            aik = Ai[k]
            if aik == 0:
                continue
            Bk = B[k]
            for j in range(d):
                if Bk[j]:
                    Ci[j] = (Ci[j] + aik * Bk[j]) % p
    return C


def rdet_clifford(g, v1, k, rng, F=FP):
    """
    Row-ordered determinant rdet(A) over split Clifford algebra Cl_{2k}(F_p) ~= M_{2^k}(F_p)
    (algebra dim = 4^k), where every edge gets a random ISOTROPIC 1-vector:
      x_e = sum_j (a_{e,j} u_j + b_{e,j} v_j) with Q(x_e) = sum_j a_{e,j} b_{e,j} = 0 (mod p),
    so x_e^2 = 0 EXACTLY, while x_e x_f + x_f x_e = c_{ef} * I != 0!
    Uses skew-symmetric A_{uv} = -A_{vu} = x_e (A[0][v1] = I).
    Returns (rdet_nonzero_bool, product_of_n_minus_1_nonzero_bool).
    """
    p = F.p
    dim = 1 << k
    u_mats, v_mats = build_clifford_generators(k, F)
    m = len(g["edges"])
    edge_id = {e: idx for idx, e in enumerate(g["edges"])}

    # Generate random isotropic 1-vectors x_e with x_e^2 = 0
    X_mats = []
    for _ in range(m):
        a = [rng.randrange(1, p) for _ in range(k)]
        b = [rng.randrange(1, p) for _ in range(k)]
        if k == 1:
            # For k=1, Q = a_0 b_0 = 0 => either a_0=0 or b_0=0 (alternate to get non-commuting u, v!)
            if len(X_mats) % 2 == 0:
                b[0] = 0
            else:
                a[0] = 0
        else:
            # Solve a_{k-1} b_{k-1} = -sum_{j<k-1} a_j b_j mod p
            s = sum(a[j] * b[j] for j in range(k - 1)) % p
            b[k - 1] = ((p - s) * pow(a[k - 1], p - 2, p)) % p
        M = [[0] * dim for _ in range(dim)]
        for j in range(k):
            aj, bj = a[j], b[j]
            uj, vj = u_mats[j], v_mats[j]
            for r in range(dim):
                for c in range(dim):
                    if uj[r][c] and aj:
                        M[r][c] = (M[r][c] + aj * uj[r][c]) % p
                    if vj[r][c] and bj:
                        M[r][c] = (M[r][c] + bj * vj[r][c]) % p
        # Verify x_e^2 == 0!
        M2 = mat_mul_fp(M, M, p)
        assert all(x == 0 for row in M2 for x in row), "Clifford generator not isotropic!"
        X_mats.append(M)

    # Check if product of (n-1) distinct edge generators is nonzero (testing dim barrier!)
    n = g["n"]
    prod = [[1 if i == j else 0 for j in range(dim)] for i in range(dim)]
    for idx in range(min(n - 1, m)):
        prod = mat_mul_fp(prod, X_mats[idx], p)
    prod_nz = any(x != 0 for row in prod for x in row)

    # Compute exact rdet(A) in Cl_{2k}(F_p)
    covers = enumerate_root_cycle_covers(g, v1)
    acc = [[0] * dim for _ in range(dim)]
    I_mat = [[1 if i == j else 0 for j in range(dim)] for i in range(dim)]
    for perm, sgn in covers:
        cur = I_mat
        sign = sgn
        for u, v in enumerate(perm):
            if u == 0 and v == v1:
                continue
            if u < v:
                eid = edge_id[(u, v)]
            else:
                eid = edge_id[(v, u)]
                sign = -sign
            cur = mat_mul_fp(cur, X_mats[eid], p)
        smod = 1 if sign > 0 else (p - 1)
        for r in range(dim):
            for c in range(dim):
                if cur[r][c]:
                    acc[r][c] = (acc[r][c] + smod * cur[r][c]) % p

    rdet_nz = any(x != 0 for row in acc for x in row)
    return rdet_nz, prod_nz


def test_free_nilpotent_N2(g, v1):
    """
    Exact symbolic analysis over the Free Nilpotent Algebra
      N_2 = F_2<x_1, ..., x_m> / (x_e^2 = 0)  (NON-COMMUTATIVE, x_e^2 = 0)
    and its 4-dimensional representation M_2(F_{2^16}) with X_e = u_e v_e^T (X_e^2 = 0).

    Computes:
      1) Exact rdet_{N_2}(A): number of surviving nonzero words (and how many 2-cycles died/survived)
      2) Exact (A^n)_{0,0} over N_2: number of non-backtracking closed walks of length n from 0
      3) Exact Gelfand-Retakh quasideterminant |I - t A|_{0,0} coeff of t^n over N_2[[t]]:
         exact number of FIRST-RETURN non-backtracking walks of length n from 0!
         (plus one explicit leaking non-HC witness walk if non-Hamiltonian and nonzero!)
      4) Polynomial-time 4D matrix representation M_2(F_{2^16})[[t]] check of |I - t A|_{0,0} at t^n!
    """
    n = g["n"]
    adj = g["adj"]
    edge_id = {e: idx for idx, e in enumerate(g["edges"])}
    m = len(g["edges"])

    # 1) Exact rdet_{N_2}(A) over F_2<X>/(x_e^2 = 0)
    covers = enumerate_root_cycle_covers(g, v1)
    word_parity = Counter()
    killed_adj = 0
    for perm, _sgn in covers:
        word = []
        dead = False
        for u, v in enumerate(perm):
            if u == 0 and v == v1:
                continue  # factor 1
            eid = edge_id[(u, v) if u < v else (v, u)]
            if word and word[-1] == eid:
                dead = True  # x_e * x_e = 0 in N_2!
                break
            word.append(eid)
        if dead:
            killed_adj += 1
        else:
            word_parity[tuple(word)] ^= 1
    rdet_words = sum(word_parity.values())

    # 2) & 3) Exact non-backtracking closed walks & first-return walks of length n from 0
    # In N_2 = F_2<X>/(x_e^2=0), distinct non-backtracking walks produce DISTINCT basis words!
    # Wait: could two DIFFERENT walks give the same edge-word? Only if same start vertex 0 ->
    # an edge sequence from vertex 0 UNIQUELY determines the walk! So NO cancellation ever happens!
    # We count them cleanly via DP over (cur_vertex, last_edge_id).
    # Closed walks of length n from 0 (non-backtracking):
    dp_all = {(0, -1): 1}
    for _step in range(n):
        nxt = defaultdict(int)
        for (u, last_e), cnt in dp_all.items():
            for w in adj[u]:
                eid = edge_id[(u, w) if u < w else (w, u)]
                if eid == last_e:
                    continue  # x_e^2 = 0 kills immediate backtracking
                nxt[(w, eid)] += cnt
        dp_all = nxt
    nb_closed_walks = sum(cnt for (u, _), cnt in dp_all.items() if u == 0)

    # First-return non-backtracking walks of length n from 0 (coefficient of t^n in |I - t A|_{0,0}!)
    # (Also forbid returning to 0 at steps 1..n-1; start at 0 -> any neighbor, or specifically 0 -> v1)
    dp_fr = {(0, -1): 1}
    for step in range(1, n + 1):
        nxt = defaultdict(int)
        for (u, last_e), cnt in dp_fr.items():
            for w in adj[u]:
                if step < n and w == 0:
                    continue  # first-return: cannot hit 0 early!
                if step == n and w != 0:
                    continue
                eid = edge_id[(u, w) if u < w else (w, u)]
                if eid == last_e:
                    continue
                nxt[(w, eid)] += cnt
        dp_fr = nxt
    nb_first_return = sum(dp_fr.values())

    # Find an explicit leaking non-HC first-return non-backtracking walk of length n (if any)
    leak_walk = None
    if nb_first_return > 0:
        # BFS/DFS for a first-return non-backtracking walk of length n that repeats some vertex != 0
        # (using memoized reachability from step+1..n)
        reach = [set() for _ in range(n + 1)]
        reach[n].add((0, -2))  # dummy; build backward from step n
        # Backward DP: states (u, last_e) at step t that can reach 0 at step n without hitting 0 early
        can_reach = [set() for _ in range(n + 1)]
        for w in adj[0]:
            eid = edge_id[(0, w) if 0 < w else (w, 0)]
            can_reach[n - 1].add((w, eid))  #Wait: last_e is edge arriving at w; edge to 0 must != last_e
        # Simpler: forward DFS with memo on (step, u, last_e) for finding a non-simple walk
        memo_dead = set()

        def find_non_simple(step, u, last_e, path, visited_set, has_repeat):
            if step == n:
                return path if (u == 0 and has_repeat) else None
            key = (step, u, last_e, has_repeat)
            if key in memo_dead:
                return None
            for w in adj[u]:
                if step + 1 < n and w == 0:
                    continue
                if step + 1 == n and w != 0:
                    continue
                eid = edge_id[(u, w) if u < w else (w, u)]
                if eid == last_e:
                    continue
                rep = has_repeat or (step + 1 < n and w in visited_set)
                res = find_non_simple(
                    step + 1, w, eid, path + [w], visited_set | {w}, rep
                )
                if res is not None:
                    return res
            memo_dead.add(key)
            return None

        leak_walk = find_non_simple(0, 0, -1, [0], {0}, False)

    # 4) Polynomial-time 4D representation M_2(F_{2^16})[[t]]/(t^{n+1}) check of |I - t A|_{0,0}!
    # X_e = u_e v_e^T where u_e = (1, alpha_e)^T, v_e = (alpha_e, 1)^T => X_e^2 = 0 in char 2,
    # and X_{e1}...X_{eL} != 0 for EVERY non-backtracking word of ANY length L!
    rng = random.Random(777 + n)
    alphas = rng.sample(range(1, GF.ORDER), m)
    X2 = []
    for a in alphas:
        a2 = GF.mul(a, a)
        X2.append([[a, 1], [a2, a]])
    # Verify X_e^2 == 0 and product of (n-1) distinct X_e is nonzero
    prod2 = [[1, 0], [0, 1]]
    for idx in range(min(n - 1, m)):
        X = X2[idx]
        # multiply 2x2 over GF
        nxt_p = [[0, 0], [0, 0]]
        for r in range(2):
            for c in range(2):
                nxt_p[r][c] = GF.add(
                    GF.mul(prod2[r][0], X[0][c]), GF.mul(prod2[r][1], X[1][c])
                )
        prod2 = nxt_p
    rep4d_prod_nz = any(x != 0 for row in prod2 for x in row)

    # Compute M_block = 2n x 2n block adjacency matrix over GF(2^16)
    # and polynomial-time quasideterminant |I - t M|_{0,0} = ( ((I - t M)^{-1})_{0,0} )^{-1} mod t^{n+1}
    # Step A: S_k = (M_block^k)[0..1, 0..1] for k = 0..n (via vector-matrix powers in O(n^3)!)
    # Even simpler: multiply 2n x 2 matrix P_k = M_block^k * E_0 (just 2 columns!)
    N2 = 2 * n
    # Build sparse block adjacency list for fast O(m * n) matrix-2col multiply
    P = [[0, 0] for _ in range(N2)]
    P[0][0] = 1
    P[1][1] = 1
    S = [None] * (n + 1)  # S[k] = 2x2 matrix = ((I - t M)^{-1})_{0,0} coeff of t^k
    S[0] = [[1, 0], [0, 1]]
    for k in range(1, n + 1):
        P_nxt = [[0, 0] for _ in range(N2)]
        for idx, (u, v) in enumerate(g["edges"]):
            X = X2[idx]
            for a_v, b_v in ((u, v), (v, u)):
                oa, ob = 2 * a_v, 2 * b_v
                for col in (0, 1):
                    pb0, pb1 = P[ob][col], P[ob + 1][col]
                    if pb0 or pb1:
                        P_nxt[oa][col] ^= GF.add(GF.mul(X[0][0], pb0), GF.mul(X[0][1], pb1))
                        P_nxt[oa + 1][col] ^= GF.add(GF.mul(X[1][0], pb0), GF.mul(X[1][1], pb1))
        P = P_nxt
        S[k] = [[P[0][0], P[0][1]], [P[1][0], P[1][1]]]

    # Invert the 2x2 power series S(t) = I + S_1 t + ... + S_n t^n mod t^{n+1}:
    # Q(t) = S(t)^{-1} = I + Q_1 t + ... + Q_n t^n, where Q_k = sum_{j=1}^k S_j Q_{k-j} (char 2!)
    Q = [None] * (n + 1)
    Q[0] = [[1, 0], [0, 1]]
    for k in range(1, n + 1):
        Qk = [[0, 0], [0, 0]]
        for j in range(1, k + 1):
            Sj = S[j]
            Qprev = Q[k - j]
            for r in range(2):
                for c in range(2):
                    Qk[r][c] ^= GF.add(
                        GF.mul(Sj[r][0], Qprev[0][c]), GF.mul(Sj[r][1], Qprev[1][c])
                    )
        Q[k] = Qk
    # Q[n] is the EXACT coeff of t^n in the Gelfand-Retakh quasideterminant |I - t A|_{0,0} in M_2(F_{2^16})!
    qdet_4d_nz = any(x != 0 for row in Q[n] for x in row)
    pow_4d_nz = any(x != 0 for row in S[n] for x in row)

    # Also compute exact block rank of root-broken A_block in M_{2n}(F_{2^16})
    # with X_e^2 = 0 (rank 1) on non-forced edges and I_2 on forced edge 0 -> v1:
    A_blk = [[0] * N2 for _ in range(N2)]
    for idx, (u, v) in enumerate(g["edges"]):
        if (u, v) == (0, v1) or (v, u) == (0, v1):
            A_blk[0][2 * v1] = 1
            A_blk[1][2 * v1 + 1] = 1
        elif u == 0:
            X = X2[idx]
            for r in range(2):
                for c in range(2):
                    A_blk[2 * v + r][c] = X[r][c]
        elif v == 0:
            X = X2[idx]
            for r in range(2):
                for c in range(2):
                    A_blk[2 * u + r][c] = X[r][c]
        else:
            X = X2[idx]
            for r in range(2):
                for c in range(2):
                    A_blk[2 * u + r][2 * v + c] = X[r][c]
                    A_blk[2 * v + r][2 * u + c] = X[r][c]
    blk_rank = mat_rank(A_blk, GF)

    return {
        "rdet_words": rdet_words,
        "killed_adj": killed_adj,
        "total_covers": len(covers),
        "nb_closed": nb_closed_walks,
        "nb_first_return": nb_first_return,
        "leak_walk": leak_walk,
        "rep4d_prod_nz": rep4d_prod_nz,
        "pow_4d_nz": pow_4d_nz,
        "qdet_4d_nz": qdet_4d_nz,
        "blk_rank": blk_rank,
        "blk_size": N2,
    }


def first_return_nb_any_root(g):
    """Find a vertex v0 in g that has a non-simple first-return non-backtracking walk of length n."""
    n = g["n"]
    adj = g["adj"]
    edge_id = {e: idx for idx, e in enumerate(g["edges"])}
    for v0 in range(n):
        memo_dead = set()

        def dfs(step, u, last_e, path, vis, rep):
            if step == n:
                return path if (u == v0 and rep) else None
            key = (step, u, last_e, rep)
            if key in memo_dead:
                return None
            for w in adj[u]:
                if step + 1 < n and w == v0:
                    continue
                if step + 1 == n and w != v0:
                    continue
                eid = edge_id[(u, w) if u < w else (w, u)]
                if eid == last_e:
                    continue
                res = dfs(step + 1, w, eid, path + [w], vis | {w}, rep or (step + 1 < n and w in vis))
                if res is not None:
                    return res
            memo_dead.add(key)
            return None

        w = dfs(0, v0, -1, [v0], {v0}, False)
        if w is not None:
            return v0, w
    return None, None


# ============================================================================
# 7. Frontier A <-> Frontier B Bridge:
#    General ABP -> Higman-Cohn Linear Matrix Pencil L(X) = A_0 + sum A_k x_k
#    + Explicit IPS Certificates & 3-SAT Indicator Linearization
# ============================================================================

class ABP:
    """
    Algebraic Branching Program (layered/topological DAG) over field F on variables x_0..x_{n-1}.
    Vertices 0 .. V-1 in topological order; source = 0, sink = V-1.
    Edges (u -> v) with u < v carry an affine-linear weight: c0 + sum_k c_k x_k.
    """
    def __init__(self, n_vars, F):
        self.n_vars = n_vars
        self.F = F
        self.edges = defaultdict(lambda: [0] * (n_vars + 1))  # (u, v) -> [c0, c1..cn]
        self.num_nodes = 2  # 0 = source, 1 = sink (can add intermediate nodes)

    def new_node(self):
        idx = self.num_nodes
        self.num_nodes += 1
        return idx

    def add_edge(self, u, v, const=0, var_coeffs=None):
        """Add affine weight (const + sum var_coeffs[k] * x_k) to edge u -> v."""
        w = self.edges[(u, v)]
        if const:
            w[0] = self.F.add(w[0], self.F.elem(const))
        if var_coeffs:
            for k, c in var_coeffs.items():
                w[1 + k] = self.F.add(w[1 + k], self.F.elem(c))

    def add_term_path(self, src, snk, coeff, literal_factors):
        """
        Add a product path coeff * prod_j (a_j + b_j x_{k_j}) from src to snk.
        Each item in literal_factors is a tuple (const_val, var_idx_or_None, var_coeff).
        """
        if not literal_factors:
            self.add_edge(src, snk, const=coeff)
            return
        cur = src
        for idx, (c0, vk, cv) in enumerate(literal_factors):
            nxt = snk if idx == len(literal_factors) - 1 else self.new_node()
            mult = coeff if idx == 0 else 1
            c0_m = self.F.mul(self.F.elem(mult), self.F.elem(c0))
            vc = None
            if vk is not None and cv != 0:
                vc = {vk: self.F.mul(self.F.elem(mult), self.F.elem(cv))}
            self.add_edge(cur, nxt, const=c0_m, var_coeffs=vc)
            cur = nxt

    def to_higman_cohn_pencil(self):
        """
        Compile ABP into an EXACT Higman-Cohn Linear Matrix Pencil:
          L(X) = A_0 + sum_{k=0}^{n_vars-1} A_{k+1} x_k
        of size (V+1) x (V+1), where V = num_nodes:
          L(X) = [  0      e_0^T     ]
                 [ -e_1   I_V - N(X) ]
        Since N(X) is strictly upper triangular (in topological order, putting sink last),
        I_V - N(X) is unit-upper-triangular (invertible over EVERY ring, det = 1!),
        so:
          - Quasideterminant |L(X)|_{0,0} = (I - N(X))^{-1}_{src, snk} = f(X) in F<X>!
          - Commutative det(L(X)) = f(X) in F[X] (exact, up to sign +1)!
        Returns (A0, [A_1, ..., A_{n_vars}]) where homogenized pencil is [A0, A_1, ..., A_n].
        """
        # Topological sort of nodes (src=0 first, snk=1 last)
        adj = defaultdict(list)
        indeg = {i: 0 for i in range(self.num_nodes)}
        for (u, v), w in self.edges.items():
            if any(w):
                adj[u].append(v)
                indeg[v] += 1
        queue = [i for i in range(self.num_nodes) if indeg[i] == 0]
        topo = []
        while queue:
            u = queue.pop(0)
            topo.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)
        assert len(topo) == self.num_nodes, "ABP contains a cycle!"
        pos = {u: idx for idx, u in enumerate(topo)}
        V = self.num_nodes
        S = V + 1
        F = self.F

        A0 = [[0] * S for _ in range(S)]
        Ak_list = [[[0] * S for _ in range(S)] for _ in range(self.n_vars)]

        # Row 0: e_{pos[src]}^T shifted by +1
        A0[0][1 + pos[0]] = 1
        # Col 0: -e_{pos[snk]} shifted by +1
        A0[1 + pos[1]][0] = F.neg(1)
        # Diagonal of bottom-right V x V block: I_V
        for i in range(V):
            A0[1 + i][1 + i] = 1
        # Subtract N(X) in bottom-right V x V block
        for (u, v), w in self.edges.items():
            pu, pv = pos[u], pos[v]
            assert pu < pv, "Edge violates topological order!"
            if w[0]:
                A0[1 + pu][1 + pv] = F.sub(A0[1 + pu][1 + pv], w[0])
            for k in range(self.n_vars):
                if w[1 + k]:
                    Ak_list[k][1 + pu][1 + pv] = F.sub(Ak_list[k][1 + pu][1 + pv], w[1 + k])

        return A0, Ak_list

    def eval_at(self, vals):
        """Evaluate ABP directly on assignment vals = [v_0, ..., v_{n-1}] over F."""
        # Topological evaluation
        adj = defaultdict(list)
        indeg = {i: 0 for i in range(self.num_nodes)}
        for (u, v), w in self.edges.items():
            if any(w):
                adj[u].append(v)
                indeg[v] += 1
        queue = [i for i in range(self.num_nodes) if indeg[i] == 0]
        topo = []
        while queue:
            u = queue.pop(0)
            topo.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)
        F = self.F
        dp = [0] * self.num_nodes
        dp[0] = 1
        for u in topo:
            du = dp[u]
            if du == 0:
                continue
            for v in adj[u]:
                w = self.edges[(u, v)]
                wt = w[0]
                for k in range(self.n_vars):
                    if w[1 + k] and vals[k]:
                        wt = F.add(wt, F.mul(w[1 + k], vals[k]))
                if wt:
                    dp[v] = F.add(dp[v], F.mul(du, wt))
        return dp[1]


def eval_pencil_det(A0, Ak_list, vals, F):
    """Evaluate det(A0 + sum vals[k] * A_k) over F."""
    S = len(A0)
    M = [row[:] for row in A0]
    for k, v in enumerate(vals):
        if v == 0:
            continue
        Ak = Ak_list[k]
        for i in range(S):
            for j in range(S):
                if Ak[i][j]:
                    M[i][j] = F.add(M[i][j], F.mul(v, Ak[i][j]))
    return mat_det(M, F)


def boolean_vanishing_check(A0, Ak_list, n_vars, F):
    """
    Exact check whether det(L(X)) === 0 in the Boolean quotient ring F[X]/(x_i^2 - x_i)
    (equivalently, det(L(x)) == 0 for ALL x in {0, 1}^n_vars!).
    Returns (is_singular_on_boolean, num_nonzero_assignments).
    """
    nz = 0
    for mask in range(1 << n_vars):
        vals = [(mask >> k) & 1 for k in range(n_vars)]
        if eval_pencil_det(A0, Ak_list, vals, F) != 0:
            nz += 1
    return (nz == 0), nz


def build_minimal_m3_counterexample_clauses():
    """
    Exact provably minimal UNSAT 3-CNF counterexample to static M_3 from Path 1 (n=4, m=9).
    Variables 0..3 correspond to x_1..x_4.
    Clause format: list of (var_idx, is_positive_bool).
    """
    return [
        [(0, True),  (1, True),  (2, True)],   # C1: (x1 v x2 v x3)       forbids 0000, 0001
        [(0, True),  (1, True),  (3, False)],  # C2: (x1 v x2 v ~x4)      forbids 0001, 0011
        [(0, False), (2, True),  (3, True)],   # C3: (~x1 v x3 v x4)      forbids 1000, 1100
        [(0, True),  (1, False), (3, True)],   # C4: (x1 v ~x2 v x4)      forbids 0100, 0110
        [(1, True),  (2, False), (3, True)],   # C5: (x2 v ~x3 v x4)      forbids 0010, 1010
        [(0, False), (1, False), (2, False)],  # C6: (~x1 v ~x2 v ~x3)    forbids 1110, 1111
        [(0, False), (2, True),  (3, False)],  # C7: (~x1 v x3 v ~x4)     forbids 1001, 1101
        [(0, True),  (1, False), (3, False)],  # C8: (x1 v ~x2 v ~x4)     forbids 0101, 0111
        [(0, False), (2, False), (3, False)],  # C9: (~x1 v ~x3 v ~x4)    forbids 1011, 1111
    ]


def clause_to_factors(clause):
    """
    Convert clause to list of 3 affine factors for f_C(x) = prod bar(l_i):
      if l = x_k (pos=True):  bar(l) = 1 - x_k  -> (1, k, -1)
      if l = ~x_k (pos=False): bar(l) = x_k     -> (0, k, 1)
    """
    return [(1, v, -1) if pos else (0, v, 1) for (v, pos) in clause]


def build_indicator_abp(n_vars, clauses, F):
    """
    Build ABP of size O(m) computing F_Phi(x) = prod_{j=1}^m (1 - f_{C_j}(x)).
    F_Phi(x) == 1 iff x satisfies all clauses; 0 iff x falsifies at least one clause.
    """
    abp = ABP(n_vars, F)
    cur = 0
    for idx, cl in enumerate(clauses):
        nxt = 1 if idx == len(clauses) - 1 else abp.new_node()
        # Edge for +1
        abp.add_edge(cur, nxt, const=1)
        # Path for -f_C(x)
        abp.add_term_path(cur, nxt, -1, clause_to_factors(cl))
        cur = nxt
    return abp


# ============================================================================
# 8. Main Experimental Runner
# ============================================================================

def run_part1():
    print("=" * 84)
    print("PART 1: EXACT IQS (2017) nc-rank ALGORITHM VERIFICATION (Wong Sequences + Blow-up)")
    print("=" * 84)

    def make_skew(n, F):
        mats = []
        for i in range(n):
            for j in range(i + 1, n):
                M = [[0] * n for _ in range(n)]
                M[i][j] = 1
                M[j][i] = F.neg(1)
                mats.append(M)
        return mats

    # Block-shrunk 4x4: has 2x3 zero lower-right block => U = span(e_1, e_2, e_3) (dim 3), B(U) <= span(e_0, e_1) (dim 2)
    def make_shrunk_4x4(F):
        mats = []
        positions = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3), (2, 0), (3, 0)]
        for r, c in positions:
            M = [[0] * 4 for _ in range(4)]
            M[r][c] = 1
            mats.append(M)
        return mats

    # Mixed 5x5: (3x3 skew-symmetric) (+) (2x2 rank-1 subspace) => comm-rank = 2+1=3, nc-rank = 3+1=4
    def make_mixed_5x5(F):
        mats = []
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            M = [[0] * 5 for _ in range(5)]
            M[i][j] = 1
            M[j][i] = F.neg(1)
            mats.append(M)
        # Rank-1 block on rows {3,4}, cols {3,4}: only row 3 is nonzero => U=span(e_3,e_4) -> B(U)=span(e_3)
        for c in (3, 4):
            M = [[0] * 5 for _ in range(5)]
            M[3][c] = 1
            mats.append(M)
        return mats

    # Fano-like / 2-generator pencil (m=2): Kronecker theorem => nc-rank == comm-rank always
    def make_pencil_m2(F):
        A1 = [[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 1]]
        A2 = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]
        return [A1, A2]

    cases = [
        ("Skew 3x3 (x,y,z)", lambda F: make_skew(3, F)),
        ("Skew 5x5", lambda F: make_skew(5, F)),
        ("Skew 7x7", lambda F: make_skew(7, F)),
        ("Block-shrunk 4x4 (2x3 zero)", make_shrunk_4x4),
        ("Mixed 5x5 (Skew3 (+) Rank1_2)", make_mixed_5x5),
        ("2-matrix pencil 4x4 (m=2)", make_pencil_m2),
    ]

    print(f"{'Pencil':<30} | {'Field':<8} | {'n':>2} | {'m':>2} | {'comm':>4} | {'nc':>3} | {'d':>2} | {'U->B(U)':>8} | {'steps':>5} | {'cert'}")
    print("-" * 92)
    rng = random.Random(42)
    for name, builder in cases:
        for F in (FP, GF):
            mats = builder(F)
            n = len(mats[0])
            m = len(mats)
            cr = comm_rank(mats, F, rng)
            res = iqs_nc_rank(mats, F, verify=True)
            ub = f"{res['dim_U']}->{res['dim_BU']}"
            print(
                f"{name:<30} | {F.name:<8} | {n:>2} | {m:>2} | {cr:>4} | "
                f"{res['nc_rank']:>3} | {res['blowup_d']:>2} | {ub:>8} | {res['steps']:>5} | "
                f"{'OK' if res['certified'] else 'FAIL'}"
            )
    print()


def run_part2(graphs):
    print("=" * 84)
    print("PART 2A: PERFECT MATCHING (Tutte Matrix) — nc-rank (P) vs comm-rank (RP)")
    print("=" * 84)
    pm_names = [
        "K3", "Star_4", "C5", "2xK3", "K3_bridge_K3", "K3_3", "K2_4",
        "Toughness_8", "Cube_8", "3xK3_star_10", "Petersen", "Mobius_10", "Tietze_12",
    ]
    print(
        f"{'Graph':<14} | {'n':>2} | {'2*MM':>4} | {'2*FMM':>5} | "
        f"{'Fp:comm':>7} | {'Fp:nc':>5} | {'d':>2} | {'U->BU':>6} | "
        f"{'F2^16:comm':>10} | {'F2^16:nc':>8} | {'Gap?'}"
    )
    print("-" * 102)
    rng = random.Random(101)
    for name in pm_names:
        g = graphs[name]
        n = g["n"]
        mm2 = 2 * max_matching_exact(g)
        fmm2 = max_2matching_exact(g)
        mats_fp = tutte_pencil(g, FP, skew=True)
        mats_gf = tutte_pencil(g, GF, skew=False)
        cr_fp = comm_rank(mats_fp, FP, rng)
        nc_fp = iqs_nc_rank(mats_fp, FP, verify=True)
        cr_gf = comm_rank(mats_gf, GF, rng)
        nc_gf = iqs_nc_rank(mats_gf, GF, verify=True)
        assert cr_fp == mm2 and cr_gf == mm2, f"Tutte comm_rank mismatch on {name}"
        assert nc_fp["nc_rank"] == fmm2 and nc_gf["nc_rank"] == fmm2, f"Tutte nc_rank mismatch on {name}"
        gap = f"GAP +{nc_fp['nc_rank'] - cr_fp}" if nc_fp["nc_rank"] > cr_fp else "equal"
        ub = f"{nc_fp['dim_U']}->{nc_fp['dim_BU']}"
        print(
            f"{name:<14} | {n:>2} | {mm2:>4} | {fmm2:>5} | "
            f"{cr_fp:>7} | {nc_fp['nc_rank']:>5} | {nc_fp['blowup_d']:>2} | {ub:>6} | "
            f"{cr_gf:>10} | {nc_gf['nc_rank']:>8} | {gap}"
        )

    print()
    print("=" * 84)
    print("PART 2B: HAMILTONIAN CYCLE (Root-Broken v0->v1 Pencil) — 3 REGIMES")
    print("         Free Skew Field (nc-rank, P) vs Commutative (RP) vs F_2[x]/(x_e^2) (NP)")
    print("=" * 84)
    hc_names = [
        "2xK3", "K3_bridge_K3", "K3_3", "Prism_6", "Wheel_7",
        "Toughness_8", "Cube_8", "Petersen", "Mobius_10", "Tietze_12", "Prism_12",
    ]
    print(
        f"{'Graph':<14} | {'n':>2} | {'#HC':>3} | {'v0->v1':>6} | "
        f"{'Fp:comm/nc':>10} | {'F2^16:nc(d)':>11} | {'F2^16:comm':>10} | "
        f"{'Nilp_det':>8} | {'Regime Separation'}"
    )
    print("-" * 108)
    for name in hc_names:
        g = graphs[name]
        n = g["n"]
        total_hc, per_edge = count_hc_dp(g)
        # Pick v1 in N(0): if Hamiltonian, pick one with HC > 0; else pick first neighbor (0 -> adj[0][0])
        # Also verify across ALL neighbors v1 in N(0) for non-Hamiltonian graphs!
        best_v1 = g["adj"][0][0]
        if total_hc > 0:
            for cand in g["adj"][0]:
                if per_edge[cand] > 0:
                    best_v1 = cand
                    break

        # Compute max over all v1 in N(0) for F_{2^16} comm and nc, and exact nilpotent det on best_v1
        mats_fp = hc_root_pencil(g, best_v1, FP, symmetric=True)
        mats_gf = hc_root_pencil(g, best_v1, GF, symmetric=True)
        cr_fp = comm_rank(mats_fp, FP, rng)
        nc_fp = iqs_nc_rank(mats_fp, FP, verify=True)
        cr_gf = comm_rank(mats_gf, GF, rng)
        nc_gf = iqs_nc_rank(mats_gf, GF, verify=True)
        nilp_cnt = berkowitz_det_nilpotent_f2(g, best_v1)
        assert nilp_cnt == per_edge[best_v1], f"Berkowitz mismatch on {name}: {nilp_cnt} vs {per_edge[best_v1]}"

        # Check all neighbors for non-Ham graphs to be sure max over v1 behaves identically
        if total_hc == 0:
            max_cr_gf = cr_gf
            max_nc_gf = nc_gf["nc_rank"]
            for cand in g["adj"][0]:
                if cand == best_v1:
                    continue
                mg = hc_root_pencil(g, cand, GF, symmetric=True)
                max_cr_gf = max(max_cr_gf, comm_rank(mg, GF, rng))
                max_nc_gf = max(max_nc_gf, iqs_nc_rank(mg, GF, verify=True)["nc_rank"])
            # Note if max over v1 differs from best_v1
            assert max_cr_gf == cr_gf and max_nc_gf == nc_gf["nc_rank"], (
                f"Neighbor dependence on {name}: best_v1 gave ({cr_gf},{nc_gf['nc_rank']}), max ({max_cr_gf},{max_nc_gf})"
            )

        if total_hc > 0:
            sep = "ALL FULL (HC exists)"
        elif cr_gf < n and nc_gf["nc_rank"] == n:
            sep = "nc=FULL(FP) > comm<n(OK) & nilp=0"
        elif cr_gf == n and nilp_cnt == 0:
            sep = "nc=comm=FULL(FP) > nilp=0(OK)"
        else:
            sep = "ALL SINGULAR"

        print(
            f"{name:<14} | {n:>2} | {total_hc:>3} | 0->{best_v1:<3} | "
            f"{cr_fp:>4}/{nc_fp['nc_rank']:<5} | {nc_gf['nc_rank']:>6} (d={nc_gf['blowup_d']}) | "
            f"{cr_gf:>10} | {nilp_cnt:>8} | {sep}"
        )
    print()


def run_part3(graphs):
    print("=" * 84)
    print("PART 3A: EXTERIOR ALGEBRA Lambda(V) (x_i x_j = -x_j x_i, x_i^2 = 0) over F_p (char != 2)")
    print("=" * 84)
    test_names = ["2xK3", "K3_bridge_K3", "K3_3", "Prism_6", "Wheel_7", "Toughness_8", "Toughness_8p", "Cube_8", "Petersen"]
    print(f"{'Graph':<14} | {'n':>2} | {'HC(0->v1)':>9} | {'Lambda_skew':>11} | {'Lambda_sym':>10} | {'Verdict (Skew Lambda)'}")
    print("-" * 82)
    for name in test_names:
        g = graphs[name]
        total_hc, per_edge = count_hc_dp(g)
        v1 = g["adj"][0][0]
        if total_hc > 0:
            v1 = next(c for c in g["adj"][0] if per_edge[c] > 0)
        sk_cnt = rdet_exterior_exact(g, v1, skew=True, F=FP)
        sy_cnt = rdet_exterior_exact(g, v1, skew=False, F=FP)
        assert sk_cnt == per_edge[v1], f"Skew exterior mismatch on {name}!"
        verdict = "EXACT (char != 2!)" if sk_cnt == per_edge[v1] else "MISMATCH"
        print(f"{name:<14} | {g['n']:>2} | {per_edge[v1]:>9} | {sk_cnt:>11} | {sy_cnt:>10} | {verdict}")

    print("\nDimension barrier in compressed Exterior Algebra Lambda(F_p^r) (dim = 2^r):")
    rng = random.Random(303)
    for name in ("K3_3", "Prism_6", "Wheel_7"):
        g = graphs[name]
        n = g["n"]
        _, per_edge = count_hc_dp(g)
        v1 = next(c for c in g["adj"][0] if per_edge[c] > 0)
        row = []
        for r in range(1, n):
            nz = rdet_exterior_compressed(g, v1, r, rng, F=FP)
            row.append(f"r={r}(dim={1<<r}):{'1' if nz else '0'}")
        print(f"  {name:<10} (n={n}): " + ", ".join(row))

    print()
    print("=" * 84)
    print("PART 3B: CLIFFORD ALGEBRA Cl_{2k}(F_p) (x_i x_j + x_j x_i = c_ij, isotropic x_e^2 = 0)")
    print("=" * 84)
    print(f"{'Graph':<14} | {'n':>2} | {'HC':>2} | {'Cl_2 (dim=4) rdet/prod':>22} | {'Cl_4 (dim=16) rdet/prod':>23} | {'Cl_6 (dim=64) rdet/prod':>23}")
    print("-" * 100)
    rng = random.Random(404)
    for name in ("2xK3", "K3_bridge_K3", "K3_3", "Prism_6", "Toughness_8", "Toughness_8p", "Petersen"):
        g = graphs[name]
        total_hc, per_edge = count_hc_dp(g)
        v1 = g["adj"][0][0]
        if total_hc > 0:
            v1 = next(c for c in g["adj"][0] if per_edge[c] > 0)
        cols = []
        for k in (1, 2, 3):
            rdet_nz, prod_nz = rdet_clifford(g, v1, k, rng, F=FP)
            tag = "FP!" if (total_hc == 0 and rdet_nz) else ("OK" if ((total_hc > 0) == rdet_nz) else "FN!")
            cols.append(f"rdet={'1' if rdet_nz else '0'}({tag}) prod={'1' if prod_nz else '0'}")
        print(f"{name:<14} | {g['n']:>2} | {total_hc:>2} | {cols[0]:>22} | {cols[1]:>23} | {cols[2]:>23}")

    print()
    print("=" * 84)
    print("PART 3C: FREE NILPOTENT ALGEBRA N_2 = F_2<X>/(x_e^2 = 0) & GELFAND-RETAKH QUASIDET")
    print("=" * 84)
    print(
        f"{'Graph':<14} | {'n':>2} | {'HC':>2} | {'rdet_N2':>7} | {'2c_kill':>7} | "
        f"{'(A^n)_00':>8} | {'qdet_N2':>7} | {'4D_prod':>7} | {'4D_qdet':>7} | {'blk_rk':>7}"
    )
    print("-" * 104)
    leaks = []
    for name in ("2xK3", "K3_bridge_K3", "Prism_6", "K3_3", "Toughness_8", "Toughness_8p", "Cube_8", "Petersen"):
        g = graphs[name]
        total_hc, per_edge = count_hc_dp(g)
        v1 = g["adj"][0][0]
        if total_hc > 0:
            v1 = next(c for c in g["adj"][0] if per_edge[c] > 0)
        res = test_free_nilpotent_N2(g, v1)
        br = f"{res['blk_rank']}/{res['blk_size']}"
        print(
            f"{name:<14} | {g['n']:>2} | {total_hc:>2} | "
            f"{res['rdet_words']:>7} | {res['killed_adj']:>7} | "
            f"{res['nb_closed']:>8} | {res['nb_first_return']:>7} | "
            f"{'1' if res['rep4d_prod_nz'] else '0':>7} | "
            f"{'1' if res['qdet_4d_nz'] else '0':>7} | {br:>7}"
        )
        if total_hc == 0:
            if res["leak_walk"] is not None:
                leaks.append((name, 0, res["leak_walk"]))
            else:
                v0_alt, w_alt = first_return_nb_any_root(g)
                if w_alt is not None:
                    leaks.append((name, v0_alt, w_alt))
    if leaks:
        print("\nExplicit leaking first-return non-backtracking walks in |I - t A|_{v0,v0} over N_2:")
        for name, v0, walk in leaks:
            print(f"  {name:<14} (v0={v0}): " + " -> ".join(map(str, walk)))
    print()


def run_part4():
    print("=" * 84)
    print("PART 4: FRONTIER A <-> FRONTIER B — HIGMAN-COHN LINEARIZATION OF ABPs & IPS/3-SAT")
    print("=" * 84)
    rng = random.Random(505)
    F = FP

    abp_cases = []

    # Case 1: Commutator f_1(x, y) = x*y - y*x
    abp1 = ABP(2, F)
    abp1.add_term_path(0, 1, 1, [(0, 0, 1), (0, 1, 1)])
    abp1.add_term_path(0, 1, -1, [(0, 1, 1), (0, 0, 1)])
    abp_cases.append(("C1: xy - yx (commutator)", abp1, 2))

    # Case 2: Boolean-vanishing non-commutative polynomial f_2(x, y) = x*y*(1 - x)
    abp2 = ABP(2, F)
    abp2.add_term_path(0, 1, 1, [(0, 0, 1), (0, 1, 1), (1, 0, -1)])
    abp_cases.append(("C2: x*y*(1-x) (Bool=0)", abp2, 2))

    # Case 3a: Valid ORDERED IPS certificate for UNSAT 3-SAT (n=3, all 8 clauses):
    # P_ord(x) = sum_{a,b,c in {0,1}} l_1(a)*l_2(b)*l_3(c) - 1 === 0 ALREADY in F<X>!
    abp3a = ABP(3, F)
    for mask in range(8):
        cl = [(k, bool((mask >> k) & 1)) for k in range(3)]
        abp3a.add_term_path(0, 1, 1, clause_to_factors(cl))
    abp3a.add_edge(0, 1, const=-1)
    abp_cases.append(("C3a: IPS n=3 (ordered)", abp3a, 3))

    # Case 3b: Valid SCRAMBLED-ORDER IPS certificate for UNSAT 3-SAT (n=3, all 8 clauses):
    # Swap variable order on clause (x_1, x_2, x_3) to (x_2, x_1, x_3) =>
    # P_scr(x) != 0 in F<X>, yet P_scr(x) === 0 in F[X]!
    abp3b = ABP(3, F)
    for mask in range(8):
        cl = [(k, bool((mask >> k) & 1)) for k in range(3)]
        facs = clause_to_factors(cl)
        if mask == 0:
            facs = [facs[1], facs[0], facs[2]]  # swap x_0 and x_1 order!
        abp3b.add_term_path(0, 1, 1, facs)
    abp3b.add_edge(0, 1, const=-1)
    abp_cases.append(("C3b: IPS n=3 (scrambled)", abp3b, 3))

    # Case 4a & 4b: Path 1 minimal M_3-counterexample (n=4, m=9, UNSAT)!
    # Notice: C1 forbids {0000, 0001}, C2 forbids {0001, 0011}, C3..C9 partition remaining 13 vertices!
    #Wait: {0000..1111} has 16 vertices. Let's check exact Boolean sum:
    # C1=(1-x1)(1-x2)(1-x3) hits 0000,0001; C2=(1-x1)(1-x2)x4 hits 0001,0011 -> overlap ONLY at 0001!
    # C6=x1 x2 x3 hits 1110,1111; C9=x1 x3 x4 hits 1011,1111 -> overlap ONLY at 1111!
    # So on {0,1}^4:
    #   (1 - x4)*f_C1 + f_C2 + f_C3 + f_C4 + f_C5 + (1 - x4)*f_C6 + f_C7 + f_C8 + f_C9 === 1 (mod x_i^2 - x_i)!
    # Let's check! (1-x4)*f_C1 hits ONLY 0000 (degree 4!); f_C2 hits 0001,0011;
    # (1-x4)*f_C6 hits ONLY 1110 (degree 4!); f_C9 hits 1011,1111; C3,C4,C5,C7,C8 hit the remaining 10 disjointly!
    # Total = 1 + 2 + 1 + 2 + 10 = 16 disjoint Boolean points!
    # Wait: DOES P_4a(x) = sum g_j f_{C_j} - 1 vanish formally in F[X], or ONLY mod (x_i^2 - x_i)?!
    # Let's check: f_C1 = (1-x1)(1-x2)(1-x3) -> (1-x4)f_C1 is multilinear! Wait: EVERY g_j f_{C_j} is multilinear!
    # What if instead we multiply C2 by x3 (which is 1 on 0011 and 0 on 0001, Wait: x3*f_C2 hits 0011)
    # AND include a quadratic Boolean step (1 - x4)*f_C2 = (1-x4)*x4*(1-x1)(1-x2) === 0 mod (x4^2 - x4)!
    # Even cleaner:
    #   In P_4a (Boolean-quotient IPS certificate WITHOUT explicit (x_i^2 - x_i) terms):
    #     P_4a(x) = (1 - x4)*f_C1 + f_C2 + ... + x4*(1-x4)*(1-x1)(1-x2) - 1
    #   WAIT: let's take a REAL Nullstellensatz certificate that REQUIRES x_i^2 - x_i:
    #   Multiply C2 by (1 - x4) -> Wait, f_C2 ALREADY contains x4!
    #   Better: take f_C1 + x3*f_C2 + f_C3 + f_C4 + f_C5 + (1-x4)*f_C6 + f_C7 + f_C8 + f_C9 - 1
    #   Wait: f_C1 = (1-x1)(1-x2)(1-x3) hits {0000, 0001}; x3*f_C2 = x3(1-x1)(1-x2)x4 hits {0011}.
    #   That is ALSO multilinear, so let's check if it vanishes formally! Yes, any multilinear polynomial
    #   vanishing on {0,1}^n is IDENTICALLY 0 in F[X]!
    #   To require (x_i^2 - x_i), use a clause multiplier sharing a variable with the clause:
    #   e.g. (1 - x1)*f_C1 + x3*f_C2 + ... - 1! On {0,1}^4, (1-x1)^2 = (1-x1), so it equals f_C1 on {0,1}^4,
    #   YET formally (1-x1)^2 - (1-x1) = x1^2 - x1 != 0 in F[X]!
    clauses_m3 = build_minimal_m3_counterexample_clauses()

    # Verify exact disjoint coverage of {0,1}^4 by our degree-4 multipliers!
    # Multipliers: C1 -> (1 - x1), C2 -> x3, C3..C5 -> 1, C6 -> (1 - x4), C7..C9 -> 1
    abp4a = ABP(4, F)
    mults_4a = [
        [(1, 0, -1)],  # (1 - x1) * f_C1 -> introduces (1 - x1)^2 = (1 - x1) + (x1^2 - x1)!
        [(0, 2, 1)],   # x3 * f_C2
        [], [], [],
        [(1, 3, -1)],  # (1 - x4) * f_C6
        [], [], [],
    ]
    for cl, mf in zip(clauses_m3, mults_4a):
        abp4a.add_term_path(0, 1, 1, mf + clause_to_factors(cl))
    abp4a.add_edge(0, 1, const=-1)
    abp_cases.append(("C4a: IPS n=4 (mod x^2-x)", abp4a, 4))

    # Case 4b: Full IPS certificate WITH explicit Boolean axiom term -(x1^2 - x1)(1-x2)(1-x3):
    # Now P_4b(x) === 0 FORMALLY in F[X] (comm-rank drops to SINGULAR!),
    # while still NONZERO in F<X> (nc-rank stays FULL!)!
    abp4b = ABP(4, F)
    for cl, mf in zip(clauses_m3, mults_4a):
        abp4b.add_term_path(0, 1, 1, mf + clause_to_factors(cl))
    abp4b.add_edge(0, 1, const=-1)
    # Subtract (x1^2 - x1)*(1-x2)*(1-x3) = -x1*(1-x1)*(1-x2)*(1-x3) -> wait:
    # (1 - x1)^2 = (1 - x1) - x1*(1 - x1) = (1 - x1) + (x1^2 - x1), so adding +x1*(1-x1)*(1-x2)*(1-x3) cancels it!
    abp4b.add_term_path(0, 1, 1, [(0, 0, 1), (1, 0, -1), (1, 1, -1), (1, 2, -1)])
    abp_cases.append(("C4b: Full IPS n=4 (+x^2-x)", abp4b, 4))

    # Case 5a & 5b: Direct 3-SAT Indicator ABP F_Phi(x) = prod (1 - f_{C_j}(x))
    # 5a: SAT 3-CNF (drop C1 from the 9 clauses -> 2 satisfying assignments: 0000!)
    clauses_sat = clauses_m3[1:]
    abp5a = build_indicator_abp(4, clauses_sat, F)
    abp_cases.append(("C5a: 3-SAT Ind (n=4 SAT)", abp5a, 4))

    # 5b: UNSAT 3-CNF (all 9 clauses of Path 1 minimal M_3-counterexample)
    abp5b = build_indicator_abp(4, clauses_m3, F)
    abp_cases.append(("C5b: 3-SAT Ind (n=4 UNSAT)", abp5b, 4))

    print(
        f"{'ABP / Formula':<27} | {'size':>4} | {'nc-rank':>7} | {'d':>2} | "
        f"{'comm-rk':>7} | {'Bool_det':>9} | {'#SAT/nz':>7} | {'Fault Line'}"
    )
    print("-" * 106)
    for name, abp, nv in abp_cases:
        A0, Ak_list = abp.to_higman_cohn_pencil()
        S = len(A0)
        # Verify Higman-Cohn identity det(L(x)) == ABP(x) on 5 random field points!
        for _ in range(5):
            pt = [F.rand_nonzero(rng) for _ in range(nv)]
            d_val = eval_pencil_det(A0, Ak_list, pt, F)
            a_val = abp.eval_at(pt)
            assert d_val == a_val, f"Higman-Cohn identity failed on {name}: det={d_val}, abp={a_val}"

        # Homogenize L(X) = A_0 x_0 + sum A_k x_k for nc-rank (exact by Cohn's theorem!)
        hom_mats = [A0] + Ak_list
        nc_res = iqs_nc_rank(hom_mats, F, verify=True)
        cr = affine_comm_rank(A0, Ak_list, F, rng)
        bool_sing, bool_nz = boolean_vanishing_check(A0, Ak_list, nv, F)

        nc_full = (nc_res["nc_rank"] == S)
        cr_full = (cr == S)
        if not nc_full:
            line = "SINGULAR in P (nc-PIT)"
        elif not cr_full:
            line = "nc=FULL > comm=SING (RP PIT)"
        elif bool_sing:
            line = "nc=comm=FULL > Bool=SING (coNP!)"
        else:
            line = "FULL everywhere (SAT / !=0)"

        print(
            f"{name:<27} | {S:>4} | {nc_res['nc_rank']:>3}/{S:<3} | {nc_res['blowup_d']:>2} | "
            f"{cr:>3}/{S:<3} | {'SING(0)' if bool_sing else 'FULL(!=0)':>9} | "
            f"{bool_nz:>3}/{1<<nv:<3} | {line}"
        )
    print()


def main():
    t0 = time.time()
    graphs = build_graphs()
    run_part1()
    run_part2(graphs)
    run_part3(graphs)
    run_part4()
    print(f"Total runtime: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
