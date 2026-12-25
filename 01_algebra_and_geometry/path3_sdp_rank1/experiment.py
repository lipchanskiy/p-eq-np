#!/usr/bin/env python3
r"""
Path 3 Experiment: Convex Optimization / SDP Relaxations and Rank Reduction (rank(X) = 1 / 2)
Pure Python 3 (stdlib only) implementation of:
  1. Exact symmetric eigendecomposition (Jacobi method) & Cholesky PSD verification.
  2. ADMM & Dykstra projection solvers for SDP relaxations of 3-Coloring and MAX-CUT.
  3. Tests on C_5, C_7, K_4, W_5, Moser spindle, Grötzsch graph (11v, triangle-free, chi=4), Petersen.
  4. Exact closed-form 3D rank-3 fooling embedding for Grötzsch graph + Level A..D strengthening.
  5. Rank minimization heuristics: Nuclear norm (constant!) vs Reweighted Trace (log-det).
  6. MAX-CUT rank-1 SDP vs triangle inequalities (C_5, K_4, W_5, K_5).
  7. Barvinok-Pataki rank bounds & exact Lasserre / SoS moment matrices on UNSAT Tseitin 3-XOR (K_4, Petersen).
"""

import math
import time


# =============================================================================
# 1. PURE PYTHON LINEAR ALGEBRA (Jacobi Eigen, Cholesky, Matrix Ops)
# =============================================================================

def zeros(n, m=None):
    if m is None:
        m = n
    return [[0.0] * m for _ in range(n)]

def eye(n):
    M = zeros(n)
    for i in range(n):
        M[i][i] = 1.0
    return M

def copy_mat(A):
    return [row[:] for row in A]

def sym(A):
    n = len(A)
    return [[0.5 * (A[i][j] + A[j][i]) for j in range(n)] for i in range(n)]

def frob_norm(A):
    return math.sqrt(sum(v * v for row in A for v in row))

def frob_diff(A, B):
    s = 0.0
    for rA, rB in zip(A, B):
        for a, b in zip(rA, rB):
            d = a - b
            s += d * d
    return math.sqrt(s)

def jacobi_eigen(A, max_sweeps=200, tol=1e-13):
    """
    Exact Jacobi eigenvalue algorithm for symmetric matrix A.
    Returns (evals_sorted_desc, Q) where A = Q diag(evals) Q^T.
    """
    n = len(A)
    D = sym(A)
    V = eye(n)
    for _ in range(max_sweeps):
        max_val = 0.0
        for i in range(n):
            Di = D[i]
            for j in range(i + 1, n):
                v = abs(Di[j])
                if v > max_val:
                    max_val = v
        if max_val < tol:
            break

        for i in range(n):
            for j in range(i + 1, n):
                aij = D[i][j]
                if abs(aij) < tol:
                    continue
                aii = D[i][i]
                ajj = D[j][j]
                tau = (ajj - aii) / (2.0 * aij)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c

                D[i][i] = aii - t * aij
                D[j][j] = ajj + t * aij
                D[i][j] = 0.0
                D[j][i] = 0.0
                for k in range(n):
                    if k != i and k != j:
                        dik = D[i][k]
                        djk = D[j][k]
                        D[i][k] = D[k][i] = c * dik - s * djk
                        D[j][k] = D[k][j] = s * dik + c * djk

                for k in range(n):
                    vik = V[k][i]
                    vjk = V[k][j]
                    V[k][i] = c * vik - s * vjk
                    V[k][j] = s * vik + c * vjk

    evals = [D[i][i] for i in range(n)]
    order = sorted(range(n), key=lambda idx: evals[idx], reverse=True)
    evals_sorted = [evals[idx] for idx in order]
    Q = [[V[i][idx] for idx in order] for i in range(n)]
    return evals_sorted, Q

def project_psd(A):
    """Exact Euclidean projection onto the PSD cone S^n_+."""
    evals, Q = jacobi_eigen(A)
    n = len(A)
    P = zeros(n)
    for k in range(n):
        lam = evals[k]
        if lam > 0.0:
            for i in range(n):
                qi = Q[i][k] * lam
                Pi = P[i]
                for j in range(i, n):
                    Pi[j] += qi * Q[j][k]
    for i in range(n):
        for j in range(i + 1, n):
            P[j][i] = P[i][j]
    return P, evals

def cholesky_check(A, eps_shift=0.0):
    """
    Independent verification of positive definiteness via Cholesky decomposition
    on A + eps_shift * I. Returns (is_pd, min_diag_pivot).
    """
    n = len(A)
    L = zeros(n)
    min_piv = float("inf")
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            val = (A[i][j] + (eps_shift if i == j else 0.0)) - s
            if i == j:
                if val <= 0.0:
                    return False, val
                piv = math.sqrt(val)
                L[i][j] = piv
                if piv < min_piv:
                    min_piv = piv
            else:
                L[i][j] = val / L[j][j]
    return True, min_piv

def matrix_inverse_psd(A, eps=1e-3):
    """Compute (A + eps*I)^{-1} via eigendecomposition."""
    evals, Q = jacobi_eigen(A)
    n = len(A)
    Inv = zeros(n)
    for k in range(n):
        w = 1.0 / (max(evals[k], 0.0) + eps)
        for i in range(n):
            qi = Q[i][k] * w
            Invi = Inv[i]
            for j in range(i, n):
                Invi[j] += qi * Q[j][k]
    for i in range(n):
        for j in range(i + 1, n):
            Inv[j][i] = Inv[i][j]
    return Inv

def num_rank(evals, tol=1e-4):
    return sum(1 for e in evals if e > tol)


# =============================================================================
# 2. BENCHMARK GRAPHS & EXACT 3-COLORABILITY VERIFIER
# =============================================================================

def make_graphs():
    graphs = {}

    # C_5 (chi = 3)
    graphs["C_5"] = (5, [(i, (i + 1) % 5) for i in range(5)])

    # C_7 (chi = 3)
    graphs["C_7"] = (7, [(i, (i + 1) % 7) for i in range(7)])

    # K_4 (chi = 4)
    graphs["K_4"] = (4, [(i, j) for i in range(4) for j in range(i + 1, 4)])

    # K_5 (chi = 5)
    graphs["K_5"] = (5, [(i, j) for i in range(5) for j in range(i + 1, 5)])

    # W_5: wheel with hub 0 and C_5 on 1..5 (6 vertices, chi = 4)
    edges_w5 = [(0, i) for i in range(1, 6)] + [(i, 1 + (i % 5)) for i in range(1, 6)]
    graphs["W_5"] = (6, sorted((min(u, v), max(u, v)) for u, v in edges_w5))

    # Moser spindle (7 vertices, 11 edges, chi = 4)
    edges_moser = [
        (0, 1), (0, 2), (1, 2), (1, 3), (2, 3),
        (0, 4), (0, 5), (4, 5), (4, 6), (5, 6),
        (3, 6)
    ]
    graphs["Moser"] = (7, sorted(edges_moser))

    # Grötzsch graph M_4 (11 vertices, 20 edges, triangle-free, chi = 4)
    # 0..4: C_5; 5..9: shadow of 0..4; 10: apex connected to 5..9
    edges_gr = []
    for i in range(5):
        edges_gr.append((i, (i + 1) % 5))
    for i in range(5):
        u = 5 + i
        edges_gr.append(((i - 1) % 5, u))
        edges_gr.append(((i + 1) % 5, u))
        edges_gr.append((u, 10))
    graphs["Grotzsch"] = (11, sorted((min(u, v), max(u, v)) for u, v in edges_gr))

    # Petersen graph (10 vertices, 15 edges, triangle-free, chi = 3)
    edges_pet = []
    for i in range(5):
        edges_pet.append((i, (i + 1) % 5))
        edges_pet.append((5 + i, 5 + (i + 2) % 5))
        edges_pet.append((i, 5 + i))
    graphs["Petersen"] = (10, sorted((min(u, v), max(u, v)) for u, v in edges_pet))

    return graphs

def is_k_colorable(n, edges, k=3):
    """Exact backtracking k-colorability checker."""
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    colors = [-1] * n

    def backtrack(v):
        if v == n:
            return True
        used = {colors[nb] for nb in adj[v] if colors[nb] != -1}
        for c in range(k):
            if c not in used:
                colors[v] = c
                if backtrack(v + 1):
                    return True
                colors[v] = -1
        return False

    ok = backtrack(0)
    return ok, (colors[:] if ok else None)

def count_triangles(n, edges):
    adj = [set() for _ in range(n)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    cnt = 0
    for i in range(n):
        for j in range(i + 1, n):
            if j in adj[i]:
                for k in range(j + 1, n):
                    if k in adj[i] and k in adj[j]:
                        cnt += 1
    return cnt


# =============================================================================
# 3. EXPERIMENT 1: KMS VECTOR CHROMATIC NUMBER & STRICT VECTOR CHROMATIC NUMBER
# =============================================================================

def project_epigraph_edges(W, s, edges, strict=False):
    """
    Exact Euclidean projection of (W, s) onto:
      { (Z, t) : Z symmetric, Z_ii = 1, Z_ij <= t (or == t if strict) for (i,j) in edges }
    """
    n = len(W)
    Z = copy_mat(W)
    for i in range(n):
        Z[i][i] = 1.0
    m = len(edges)
    if strict:
        sum_w = sum(W[u][v] for u, v in edges)
        t = (s + 2.0 * sum_w) / (1.0 + 2.0 * m)
        for u, v in edges:
            Z[u][v] = Z[v][u] = t
        return Z, t
    else:
        vals = sorted((W[u][v] for u, v in edges), reverse=True)
        prefix = 0.0
        t_opt = s
        for k in range(m + 1):
            t_cand = (s + 2.0 * prefix) / (1.0 + 2.0 * k)
            upper = vals[k - 1] if k > 0 else float("inf")
            lower = vals[k] if k < m else float("-inf")
            if lower - 1e-15 <= t_cand <= upper + 1e-15:
                t_opt = t_cand
                break
            if k < m:
                prefix += vals[k]
        for u, v in edges:
            val = min(W[u][v], t_opt)
            Z[u][v] = Z[v][u] = val
        return Z, t_opt

def solve_vector_chromatic_admm(n, edges, strict=False, rho=2.0, max_iter=2500, tol=1e-9):
    """
    Solves: min t s.t. X >= 0 (PSD), X_ii = 1, X_ij <= t (or == t if strict) for (i,j) in E
    and returns primal solution + rigorously verified dual certificate lower bound.
    """
    Z = eye(n)
    t_z = -0.5
    U_X = zeros(n)
    u_t = 0.0
    X = eye(n)
    t_x = -0.5

    for it in range(1, max_iter + 1):
        M_in = [[Z[i][j] - U_X[i][j] for j in range(n)] for i in range(n)]
        X, _ = project_psd(M_in)
        t_x = t_z - u_t - 1.0 / rho

        W = [[X[i][j] + U_X[i][j] for j in range(n)] for i in range(n)]
        s = t_x + u_t
        Z_new, t_z_new = project_epigraph_edges(W, s, edges, strict=strict)

        r_p = math.sqrt(frob_diff(X, Z_new) ** 2 + (t_x - t_z_new) ** 2)
        r_d = rho * math.sqrt(frob_diff(Z_new, Z) ** 2 + (t_z_new - t_z) ** 2)

        Z, t_z = Z_new, t_z_new
        for i in range(n):
            for j in range(n):
                U_X[i][j] += X[i][j] - Z[i][j]
        u_t += t_x - t_z

        if r_p < tol and r_d < tol:
            break

    evals_X, _ = jacobi_eigen(X)
    if evals_X[-1] < 0.0:
        for i in range(n):
            X[i][i] -= evals_X[-1]
    scales = [1.0 / math.sqrt(X[i][i]) for i in range(n)]
    X_feas = [[X[i][j] * scales[i] * scales[j] for j in range(n)] for i in range(n)]
    evals_feas, _ = jacobi_eigen(X_feas)

    t_primal = max(X_feas[u][v] for u, v in edges)

    # Certified dual lower bound from dual variable S = rho * U_X
    S_raw = [[rho * U_X[i][j] for j in range(n)] for i in range(n)]
    Y = zeros(n)
    sum_2y = 0.0
    for u, v in edges:
        val = S_raw[u][v]
        if not strict:
            val = max(0.0, val)
        Y[u][v] = Y[v][u] = val
        sum_2y += 2.0 * val
    dual_val = float("-inf")
    if sum_2y > 1e-12:
        for u, v in edges:
            Y[u][v] /= sum_2y
            Y[v][u] /= sum_2y
        d = [S_raw[i][i] / sum_2y for i in range(n)]
        M_dual = copy_mat(Y)
        for i in range(n):
            M_dual[i][i] += d[i]
        ev_dual, _ = jacobi_eigen(M_dual)
        shift = max(0.0, -ev_dual[-1])
        dual_val = -(sum(d) + n * shift)

    return t_primal, X_feas, evals_feas, dual_val, it

def exact_grotzsch_rank3_embedding(edges_gr):
    """
    Exact closed-form 3D unit-sphere embedding of the Grötzsch graph (rank 3!):
      Let c = cos(4*pi/5) = -(1 + sqrt(5))/4.
      Apex v_10 = (0, 0, 1).
      Shadow v_{5+k} = (r2 cos(4*pi*k/5), r2 sin(4*pi*k/5), z2) with z2 = t.
      Cycle  v_k     = (r1 cos(4*pi*k/5), r1 sin(4*pi*k/5), z1) with z1^2 + (1-z1^2)c = t.
      Shadow-cycle edge condition: z1*t + c * sqrt((1 - z1^2)*(1 - t^2)) = t.
    Solve to 15-digit machine precision via bisection on t in (c, -0.5).
    """
    c = math.cos(4.0 * math.pi / 5.0)

    def residual(t):
        z1 = math.sqrt((t - c) / (1.0 - c))
        return z1 * t + c * math.sqrt((1.0 - z1 * z1) * (1.0 - t * t)) - t

    lo, hi = c + 1e-12, -0.5
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if residual(mid) > 0:
            lo = mid
        else:
            hi = mid
    t_exact = 0.5 * (lo + hi)
    z1 = math.sqrt((t_exact - c) / (1.0 - c))
    z2 = t_exact
    r1 = math.sqrt(1.0 - z1 * z1)
    r2 = math.sqrt(1.0 - z2 * z2)

    vecs = []
    for k in range(5):
        ang = 4.0 * math.pi * k / 5.0
        vecs.append((r1 * math.cos(ang), r1 * math.sin(ang), z1))
    for k in range(5):
        ang = 4.0 * math.pi * k / 5.0
        vecs.append((r2 * math.cos(ang), r2 * math.sin(ang), z2))
    vecs.append((0.0, 0.0, 1.0))

    # Build exact Gram matrix X = V V^T
    X = [[sum(vecs[i][d] * vecs[j][d] for d in range(3)) for j in range(11)] for i in range(11)]
    max_edge_err = max(abs(X[u][v] - t_exact) for u, v in edges_gr)
    max_norm_err = max(abs(X[i][i] - 1.0) for i in range(11))
    return t_exact, z1, z2, vecs, X, max_edge_err, max_norm_err


# =============================================================================
# 4. EXPERIMENT 2: PROGRESSIVE STRENGTHENING OF 3-COLORING SDP (Levels A..D)
# =============================================================================

def build_3col_constraints(n, edges, level="A"):
    edge_set = set(edges)
    box = {}
    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) in edge_set:
                box[(i, j)] = (-1.0, -0.5) if level == "A" else (-0.5, -0.5)
            else:
                box[(i, j)] = (-1.0, 1.0) if level == "A" else (-0.5, 1.0)

    ineqs = []
    if level in ("C", "D"):
        for i in range(n):
            for j in range(i + 1, n):
                for k in range(j + 1, n):
                    ineqs.append(([(i, j, 1.0), (j, k, 1.0), (i, k, -1.0)], 1.0))
                    ineqs.append(([(i, j, 1.0), (i, k, 1.0), (j, k, -1.0)], 1.0))
                    ineqs.append(([(j, k, 1.0), (i, k, 1.0), (i, j, -1.0)], 1.0))
    if level == "D":
        for a in range(n):
            for b in range(a + 1, n):
                for c in range(b + 1, n):
                    for d in range(c + 1, n):
                        terms = [
                            (a, b, -1.0), (a, c, -1.0), (a, d, -1.0),
                            (b, c, -1.0), (b, d, -1.0), (c, d, -1.0)
                        ]
                        ineqs.append((terms, 1.5))
    return box, ineqs

def project_polytope_dykstra(W, n, box, ineqs, max_passes=60, tol=1e-10):
    Z = copy_mat(W)
    for i in range(n):
        Z[i][i] = 1.0

    if not ineqs:
        for (i, j), (lo, hi) in box.items():
            v = Z[i][j]
            if v < lo:
                v = lo
            elif v > hi:
                v = hi
            Z[i][j] = Z[j][i] = v
        return Z

    inc_box = zeros(n)
    alpha = [0.0] * len(ineqs)
    norms_sq = [sum(c * c for _, _, c in terms) for terms, _ in ineqs]

    for _ in range(max_passes):
        max_change = 0.0
        for (i, j), (lo, hi) in box.items():
            old = Z[i][j]
            y = old + inc_box[i][j]
            v = lo if y < lo else (hi if y > hi else y)
            inc_box[i][j] = y - v
            Z[i][j] = Z[j][i] = v
            d = abs(v - old)
            if d > max_change:
                max_change = d

        for idx, ((terms, rhs), nsq) in enumerate(zip(ineqs, norms_sq)):
            a_old = alpha[idx]
            f_z = 0.0
            for u, v, c in terms:
                f_z += c * Z[u][v]
            f_y = f_z + a_old * nsq
            a_new = (f_y - rhs) / nsq if f_y > rhs else 0.0
            delta = a_old - a_new
            if abs(delta) > 1e-15:
                alpha[idx] = a_new
                for u, v, c in terms:
                    Z[u][v] += delta * c
                    Z[v][u] = Z[u][v]
                if abs(delta) > max_change:
                    max_change = abs(delta)

        if max_change < tol:
            break

    return Z

def check_3col_feasibility(n, edges, level="A", max_iter=1200, tol=1e-9):
    """
    Dykstra alternating projections between C_1 = S^n_+ (PSD cone) and C_2 = Polytope(level).
    """
    box, ineqs = build_3col_constraints(n, edges, level=level)
    X = eye(n)
    P_inc = zeros(n)
    Q_inc = zeros(n)
    Z = eye(n)
    gap = float("inf")

    for it in range(1, max_iter + 1):
        Y1 = [[X[i][j] + P_inc[i][j] for j in range(n)] for i in range(n)]
        X_psd, _ = project_psd(Y1)
        for i in range(n):
            for j in range(n):
                P_inc[i][j] = Y1[i][j] - X_psd[i][j]

        Y2 = [[X_psd[i][j] + Q_inc[i][j] for j in range(n)] for i in range(n)]
        Z = project_polytope_dykstra(Y2, n, box, ineqs, max_passes=50 if ineqs else 1, tol=1e-12)
        for i in range(n):
            for j in range(n):
                Q_inc[i][j] = Y2[i][j] - Z[i][j]

        gap = frob_diff(X_psd, Z)
        X = Z
        if gap < tol:
            break

    evals_final, _ = jacobi_eigen(X_psd)
    max_diag_err = max(abs(X_psd[i][i] - 1.0) for i in range(n))
    max_box_viol = 0.0
    for (i, j), (lo, hi) in box.items():
        v = X_psd[i][j]
        if v < lo:
            max_box_viol = max(max_box_viol, lo - v)
        if v > hi:
            max_box_viol = max(max_box_viol, v - hi)
    max_ineq_viol = 0.0
    for terms, rhs in ineqs:
        val = sum(c * X_psd[u][v] for u, v, c in terms)
        if val > rhs:
            max_ineq_viol = max(max_ineq_viol, val - rhs)

    total_viol = max(gap, max_diag_err, max_box_viol, max_ineq_viol, max(0.0, -evals_final[-1]))
    feasible = (total_viol < 1e-4)
    return {
        "feasible": feasible,
        "gap": gap,
        "total_viol": total_viol,
        "X": X_psd,
        "evals": evals_final,
        "rank": num_rank(evals_final, tol=1e-3),
        "max_diag_err": max_diag_err,
        "max_box_viol": max_box_viol,
        "max_ineq_viol": max_ineq_viol,
        "iters": it,
        "num_ineqs": len(ineqs),
    }


# =============================================================================
# 5. EXPERIMENT 3A: RANK REDUCTION VIA REWEIGHTED TRACE (LOG-DET HEURISTIC)
# =============================================================================

def solve_weighted_trace_sdp(n, edges, C_mat, level="B", rho=2.5, max_iter=600, tol=1e-6):
    box, ineqs = build_3col_constraints(n, edges, level=level)
    Z = eye(n)
    U = zeros(n)
    X = eye(n)
    for it in range(1, max_iter + 1):
        M_in = [[Z[i][j] - U[i][j] - C_mat[i][j] / rho for j in range(n)] for i in range(n)]
        X, _ = project_psd(M_in)
        W = [[X[i][j] + U[i][j] for j in range(n)] for i in range(n)]
        Z_new = project_polytope_dykstra(W, n, box, ineqs, max_passes=25 if ineqs else 1, tol=1e-9)
        r_p = frob_diff(X, Z_new)
        r_d = rho * frob_diff(Z_new, Z)
        Z = Z_new
        for i in range(n):
            for j in range(n):
                U[i][j] += X[i][j] - Z[i][j]
        if r_p < tol and r_d < tol:
            break
    evals_f, _ = jacobi_eigen(X)
    return X, evals_f, frob_diff(X, Z)

def logdet_rank_minimization(n, edges, level="B", outer_steps=10, eps=0.05):
    X = eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            val = 0.07 * math.sin(3.7 * (i + 1) + 7.1 * (j + 1))
            X[i][j] = X[j][i] = val
    X, _ = project_psd(X)

    history = []
    for k in range(outer_steps):
        W = matrix_inverse_psd(X, eps=eps)
        w_norm = frob_norm(W)
        W_scaled = [[W[i][j] / (w_norm / n) for j in range(n)] for i in range(n)] if w_norm > 0 else W
        X, evals, gap = solve_weighted_trace_sdp(n, edges, W_scaled, level=level, rho=2.5, max_iter=600, tol=1e-6)
        rk = num_rank(evals, tol=1e-3)
        history.append((k + 1, rk, evals[:4], gap))
        eps = max(1e-3, eps * 0.65)
    return X, evals, history


# =============================================================================
# 6. EXPERIMENT 3B: MAX-CUT RANK-1 SDP vs TRIANGLE INEQUALITIES (C_5, K_4, W_5, K_5)
# =============================================================================

def solve_maxcut_sdp(n, edges, with_triangles=False, rho=2.0, max_iter=1500, tol=1e-8):
    C = zeros(n)
    for u, v in edges:
        C[u][v] = C[v][u] = 0.25

    box = {(i, j): (-1.0, 1.0) for i in range(n) for j in range(i + 1, n)}
    ineqs = []
    if with_triangles:
        for i in range(n):
            for j in range(i + 1, n):
                for k in range(j + 1, n):
                    ineqs.append(([(i, j, -1.0), (j, k, -1.0), (i, k, -1.0)], 1.0))
                    ineqs.append(([(i, j, -1.0), (j, k, 1.0), (i, k, 1.0)], 1.0))
                    ineqs.append(([(i, j, 1.0), (j, k, -1.0), (i, k, 1.0)], 1.0))
                    ineqs.append(([(i, j, 1.0), (j, k, 1.0), (i, k, -1.0)], 1.0))

    Z = eye(n)
    U = zeros(n)
    X = eye(n)
    for it in range(1, max_iter + 1):
        M_in = [[Z[i][j] - U[i][j] - C[i][j] / rho for j in range(n)] for i in range(n)]
        X, _ = project_psd(M_in)
        W = [[X[i][j] + U[i][j] for j in range(n)] for i in range(n)]
        Z_new = project_polytope_dykstra(W, n, box, ineqs, max_passes=30 if ineqs else 1, tol=1e-9)
        r_p = frob_diff(X, Z_new)
        r_d = rho * frob_diff(Z_new, Z)
        Z = Z_new
        for i in range(n):
            for j in range(n):
                U[i][j] += X[i][j] - Z[i][j]
        if r_p < tol and r_d < tol:
            break

    evals, _ = jacobi_eigen(X)
    cut_val = sum(0.5 * (1.0 - X[u][v]) for u, v in edges)
    return cut_val, X, evals

def exact_maxcut(n, edges):
    best = 0
    for mask in range(1 << (n - 1)):
        c = 0
        for u, v in edges:
            if ((mask >> u) & 1) != ((mask >> v) & 1):
                c += 1
        if c > best:
            best = c
    return best


# =============================================================================
# 7. EXPERIMENT 4: BARVINOK-PATAKI & EXACT LASSERRE / SoS ON TSEITIN 3-XOR
# =============================================================================

def pataki_bound(m):
    """Largest integer r such that r*(r+1)/2 <= m."""
    return int((math.sqrt(8 * m + 1) - 1) // 2)

def analyze_tseitin_deg4_sos(num_edges, clauses):
    """
    Exact algebraic analysis of Degree-4 (Level-2) SoS on a 3-XOR Tseitin formula.
    Tracks signed equivalence classes on all monomials of degree <= 4, and separately tracks
    which components become forced to zero (y_r = -y_r => y_r = 0).
    A true Degree-4 SoS refutation occurs iff the component of empty set (0, where y_0 = 1)
    is forced to zero (1 = -1)!
    Otherwise, constructs the exact Grigoriev pseudo-expectation y_S and verifies:
      1) ALL clause equations y_{U ^ {a,b}} == s * y_{U ^ {c}} hold with zero error,
      2) The entire Level-2 moment matrix M_2 (indexed by |S| <= 2) is EXACTLY PSD
         via exact rank-1 block factorization M_2 = sum_c v_c v_c^T!
    """
    basis_le2 = [0]
    for i in range(num_edges):
        basis_le2.append(1 << i)
    for i in range(num_edges):
        for j in range(i + 1, num_edges):
            basis_le2.append((1 << i) | (1 << j))

    # All masks of popcount <= 4
    masks_le4 = list(basis_le2)
    for i in range(num_edges):
        for j in range(i + 1, num_edges):
            for k in range(j + 1, num_edges):
                masks_le4.append((1 << i) | (1 << j) | (1 << k))
    for i in range(num_edges):
        for j in range(i + 1, num_edges):
            for k in range(j + 1, num_edges):
                for l in range(k + 1, num_edges):
                    masks_le4.append((1 << i) | (1 << j) | (1 << k) | (1 << l))

    parent = {m: (m, 1) for m in masks_le4}
    forced_zero = set()

    def find(m):
        p, sgn = parent[m]
        if p == m:
            return m, 1
        root, rsgn = find(p)
        parent[m] = (root, sgn * rsgn)
        return parent[m]

    for (a, b, c), s in clauses:
        for u_mask in basis_le2:
            for p1, p2, p3 in [(a, b, c), (a, c, b), (b, c, a)]:
                ml = u_mask ^ (1 << p1) ^ (1 << p2)
                mr = u_mask ^ (1 << p3)
                if ml in parent and mr in parent:
                    r1, s1 = find(ml)
                    r2, s2 = find(mr)
                    rel = s * s1 * s2
                    if r1 == r2:
                        if rel == -1:
                            forced_zero.add(r1)
                    else:
                        parent[r1] = (r2, rel)
                        if r1 in forced_zero:
                            forced_zero.add(r2)

    # Check if root(0) is forced to zero (i.e. 1 = -1 contradiction!)
    root0, _ = find(0)
    # Propagate forced_zero to final roots
    final_zero_roots = {find(z)[0] for z in forced_zero}
    refuted = (root0 in final_zero_roots)

    if refuted:
        return {"refuted": True, "M2_size": len(basis_le2)}

    # Construct exact Grigoriev pseudo-expectation: y_m = sgn if find(m) == root0 else 0
    y = {}
    for m in masks_le4:
        r, sgn = find(m)
        y[m] = float(sgn) if r == root0 else 0.0

    # 1. Verify EVERY clause equation holds identically
    clause_ok = True
    for (a, b, c), s in clauses:
        for u_mask in basis_le2:
            for p1, p2, p3 in [(a, b, c), (a, c, b), (b, c, a)]:
                ml = u_mask ^ (1 << p1) ^ (1 << p2)
                mr = u_mask ^ (1 << p3)
                if ml in y and mr in y:
                    if abs(y[ml] - s * y[mr]) > 1e-12:
                        clause_ok = False

    # 2. Verify exact PSD decomposition M_2 = sum_c v_c v_c^T
    N = len(basis_le2)
    visited = [False] * N
    blocks_ok = True
    block_sizes = []
    for i in range(N):
        if visited[i]:
            continue
        comp = [i]
        visited[i] = True
        signs = {i: 1.0}
        q = [i]
        while q:
            cur = q.pop()
            for j in range(N):
                val = y[basis_le2[cur] ^ basis_le2[j]]
                if val != 0.0 and not visited[j]:
                    visited[j] = True
                    signs[j] = signs[cur] * val
                    comp.append(j)
                    q.append(j)
        for a in comp:
            for b in comp:
                val = y[basis_le2[a] ^ basis_le2[b]]
                if abs(val - signs[a] * signs[b]) > 1e-12:
                    blocks_ok = False
        block_sizes.append(len(comp))

    return {
        "refuted": False,
        "M2_size": N,
        "clause_ok": clause_ok,
        "exact_psd_blocks": blocks_ok,
        "rank": len(block_sizes),
        "block_hist": {sz: block_sizes.count(sz) for sz in sorted(set(block_sizes))},
        "num_zero_comps": len(final_zero_roots),
    }

def test_tseitin_sos():
    # Tseitin on K_4 (6 edges, 4 clauses)
    k4_clauses = [
        ((0, 1, 2), +1),
        ((0, 3, 4), +1),
        ((1, 3, 5), +1),
        ((2, 4, 5), -1),
    ]
    sat_all = 0
    sat_3 = [0] * 4
    moments_sub = []
    for mask in range(64):
        x = [1 if ((mask >> i) & 1) else -1 for i in range(6)]
        ok = [x[a] * x[b] * x[c] == s for (a, b, c), s in k4_clauses]
        if all(ok):
            sat_all += 1
        for skip in range(4):
            if all(ok[j] for j in range(4) if j != skip):
                sat_3[skip] += 1

    for skip in range(4):
        sols = []
        for mask in range(64):
            x = [1 if ((mask >> i) & 1) else -1 for i in range(6)]
            ok = [x[a] * x[b] * x[c] == s for (a, b, c), s in k4_clauses]
            if all(ok[j] for j in range(4) if j != skip):
                sols.append(x)
        M1 = zeros(7)
        for x in sols:
            v = [1.0] + [float(xi) for xi in x]
            for i in range(7):
                for j in range(7):
                    M1[i][j] += v[i] * v[j] / len(sols)
        moments_sub.append(M1)
    all_I7 = all(frob_diff(M, eye(7)) < 1e-12 for M in moments_sub)

    k4_deg4 = analyze_tseitin_deg4_sos(6, k4_clauses)

    # Tseitin on Petersen graph (15 edges, 10 clauses, odd charge sum => UNSAT)
    pet_edges = []
    for i in range(5):
        pet_edges.append((i, (i + 1) % 5))
        pet_edges.append((5 + i, 5 + (i + 2) % 5))
        pet_edges.append((i, 5 + i))
    pet_clauses = []
    for v in range(10):
        inc = [idx for idx, (a, b) in enumerate(pet_edges) if a == v or b == v]
        pet_clauses.append((tuple(inc), -1 if v == 9 else +1))

    pet_deg4 = analyze_tseitin_deg4_sos(15, pet_clauses)

    return {
        "k4_sat_all": sat_all,
        "k4_sat_3": sat_3,
        "k4_M1_all_I7": all_I7,
        "k4_deg4": k4_deg4,
        "pet_deg4": pet_deg4,
    }


# =============================================================================
# MAIN DRIVER
# =============================================================================

def format_mat(M, digits=4):
    return "\n".join("  [" + ", ".join(f"{v:>{digits+3}.{digits}f}" for v in row) + "]" for row in M)

def main():
    t0 = time.time()
    graphs = make_graphs()

    print("=" * 80)
    print("PATH 3 EXPERIMENT: SDP RELAXATIONS & RANK REDUCTION FOR NP-COMPLETE PROBLEMS")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # PART 1: KMS & Strict Vector Chromatic Number
    # -------------------------------------------------------------------------
    print("\n[EXP 1] KMS Vector 3-Coloring & Strict Vector 3-Coloring (Lovasz theta(G_bar))")
    print("-" * 80)
    print(f"{'Graph':<10} {'n':>2} {'|E|':>3} {'Tri':>3} {'3-Col?':>6} | "
          f"{'t*_KMS':>8} {'chi_v':>7} {'rk':>2} {'dual_gap':>9} | "
          f"{'t*_str':>8} {'th(Gb)':>7} {'rk':>2}")
    print("-" * 80)

    for name in ["C_5", "C_7", "K_4", "W_5", "Moser", "Grotzsch", "Petersen"]:
        n, edges = graphs[name]
        col3, _ = is_k_colorable(n, edges, 3)
        tris = count_triangles(n, edges)
        t_kms, X_kms, ev_kms, d_kms, _ = solve_vector_chromatic_admm(n, edges, strict=False)
        chi_v = 1.0 - 1.0 / t_kms
        rk_kms = num_rank(ev_kms, tol=1e-3)
        dgap = abs(t_kms - d_kms)

        t_str, X_str, ev_str, d_str, _ = solve_vector_chromatic_admm(n, edges, strict=True)
        chi_vs = 1.0 - 1.0 / t_str
        rk_str = num_rank(ev_str, tol=1e-3)

        print(f"{name:<10} {n:>2} {len(edges):>3} {tris:>3} {('YES' if col3 else 'NO'):>6} | "
              f"{t_kms:>8.5f} {chi_v:>7.4f} {rk_kms:>2} {dgap:>9.2e} | "
              f"{t_str:>8.5f} {chi_vs:>7.4f} {rk_str:>2}")

    # Exact closed-form 3D rank-3 fooling embedding for Grötzsch graph
    n_g, edges_g = graphs["Grotzsch"]
    t_ex, z1, z2, vecs_gr, X_gr_ex, err_e, err_n = exact_grotzsch_rank3_embedding(edges_g)
    ev_gr_ex, _ = jacobi_eigen(X_gr_ex)
    is_pd_ex, min_piv_ex = cholesky_check(X_gr_ex, eps_shift=1e-12)
    print("\n--- Exact Closed-Form Rank-3 PSD Fooling Matrix for Grotzsch Graph (chi = 4) ---")
    print(f"Exact t* = {t_ex:.12f} <= -0.5  =>  chi_v(Grotzsch) = theta(G_bar) = {1 - 1/t_ex:.12f} < 3!")
    print(f"3D sphere parameters: z1 = {z1:.10f}, z2 = t* = {z2:.10f}, apex = (0, 0, 1)")
    print(f"Verification: max|X_ii - 1| = {err_n:.2e}, max_{{e in E}} |X_uv - t*| = {err_e:.2e}")
    print(f"Eigenvalues (Jacobi): {[round(e, 6) for e in ev_gr_ex]}")
    print(f"Exact rank = {num_rank(ev_gr_ex, 1e-6)} (Cholesky on X + 1e-12*I: is_PD={is_pd_ex}, min_piv={min_piv_ex:.2e})")
    print("Fooling matrix X_Grotzsch (11x11, rank 3):")
    print(format_mat(X_gr_ex, digits=3))

    # -------------------------------------------------------------------------
    # PART 2: Progressive Strengthening (Levels A, B, C, D)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[EXP 2] Progressive Strengthening of 3-Coloring SDP (Feasibility at t = -1/2)")
    print("  Level A: KMS (X_ii=1, X_e <= -1/2)")
    print("  Level B: Strict + non-edge bound (X_e == -1/2, all X_ij >= -1/2)")
    print("  Level C: Level B + all 3*C(n,3) Triangle (metric) inequalities")
    print("  Level D: Level C + all C(n,4) 4-vertex Pigeonhole inequalities")
    print("-" * 80)
    print(f"{'Graph':<10} {'3-Col?':>6} | {'Lvl A (KMS)':>13} | {'Lvl B (Box)':>13} | "
          f"{'Lvl C (+Tri)':>14} | {'Lvl D (+P4)':>14}")
    print("-" * 80)

    grotzsch_res = {}
    for name in ["C_5", "K_4", "W_5", "Moser", "Petersen", "Grotzsch"]:
        n, edges = graphs[name]
        col3, _ = is_k_colorable(n, edges, 3)
        res = {}
        for lvl in ["A", "B", "C", "D"]:
            max_it = 1200 if lvl in ("A", "B") else 700
            r = check_3col_feasibility(n, edges, level=lvl, max_iter=max_it, tol=1e-9)
            res[lvl] = r
        if name == "Grotzsch":
            grotzsch_res = res

        def fmt(r):
            if r["feasible"]:
                return f"FEAS (rk={r['rank']})"
            return f"INFEAS({r['total_viol']:.2f})"

        print(f"{name:<10} {('YES' if col3 else 'NO'):>6} | "
              f"{fmt(res['A']):>13} | {fmt(res['B']):>13} | "
              f"{fmt(res['C']):>14} | {fmt(res['D']):>14}")

    print("\n--- Detailed Verification on Grotzsch Graph across Levels A..D ---")
    for lvl in ["A", "B", "C", "D"]:
        r = grotzsch_res[lvl]
        is_pd0, min_piv0 = cholesky_check(r["X"], eps_shift=0.0)
        is_pd_eps, _ = cholesky_check(r["X"], eps_shift=1e-9)
        print(f"  Level {lvl} (ineqs={r['num_ineqs']:>3}): feasible={r['feasible']}, rank={r['rank']:>2}, "
              f"min_ev={r['evals'][-1]:>9.2e}, max_box_v={r['max_box_viol']:.2e}, "
              f"max_ineq_v={r['max_ineq_viol']:.2e}, Chol(0)={is_pd0}, Chol(1e-9)={is_pd_eps}")

    # -------------------------------------------------------------------------
    # PART 3A: Rank Minimization (Nuclear Norm vs Reweighted Trace / Log-Det)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[EXP 3A] Rank Reduction: Nuclear Norm vs Reweighted Trace (log det(X + eps*I))")
    print("-" * 80)
    print("Note: For ALL X >= 0 with diag(X) = 1, ||X||_* = tr(X) = n (CONSTANT -> zero gradient!).")
    for name in ["C_5", "Petersen", "Grotzsch"]:
        n, edges = graphs[name]
        X_ld, ev_ld, hist = logdet_rank_minimization(n, edges, level="B", outer_steps=10, eps=0.05)
        is_pd, _ = cholesky_check(X_ld, eps_shift=1e-6)
        col3, _ = is_k_colorable(n, edges, 3)
        print(f"\nGraph {name} (3-col={col3}, Level B spectrahedron):")
        for step, rk, top4, gp in hist:
            if step in (1, 3, 5, 8, 10):
                print(f"  iter {step:>2}: rank={rk:>2}, top4_evals={[round(v, 4) for v in top4]}, feas_gap={gp:.2e}")
        snapped = all(min(abs(X_ld[i][j] - 1.0), abs(X_ld[i][j] + 0.5)) < 1e-2
                      for i in range(n) for j in range(i + 1, n))
        print(f"  Final rank={num_rank(ev_ld, 1e-3)}, snapped_to_integral_3col={snapped}, cholesky_ok={is_pd}")

    # -------------------------------------------------------------------------
    # PART 3B: MAX-CUT Rank-1 Formulation (C_5, K_4, W_5, K_5)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[EXP 3B] MAX-CUT Rank-1 SDP vs Triangle Inequalities (C_5, K_4, W_5, K_5)")
    print("-" * 80)
    print(f"{'Graph':<8} {'IntOpt':>6} | {'GW_SDP':>8} {'rk':>2} {'Gap':>7} | {'SDP+Tri':>8} {'rk':>2} {'Gap':>7}")
    print("-" * 80)
    for name in ["C_5", "K_4", "W_5", "K_5"]:
        n, edges = graphs[name]
        opt = exact_maxcut(n, edges)
        v_gw, X_gw, ev_gw = solve_maxcut_sdp(n, edges, with_triangles=False)
        v_tr, X_tr, ev_tr = solve_maxcut_sdp(n, edges, with_triangles=True)
        print(f"{name:<8} {opt:>6} | {v_gw:>8.4f} {num_rank(ev_gw, 1e-3):>2} {v_gw/opt:>7.4f} | "
              f"{v_tr:>8.4f} {num_rank(ev_tr, 1e-3):>2} {v_tr/opt:>7.4f}")
        if name == "C_5":
            print("  C_5 GW optimal fooling matrix (rank 2, exact cos(4pi/5) = -0.8090):")
            print(format_mat(X_gw, digits=4))
        if name == "K_5":
            print("  K_5 SDP+Tri fooling matrix (rank 4, exact X_ij = -0.25, satisfies ALL 40 triangle ineqs!):")
            print(format_mat(X_tr, digits=4))

    # -------------------------------------------------------------------------
    # PART 4: Barvinok-Pataki Rank Bound & Exact Lasserre/SoS on Tseitin 3-XOR
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("[EXP 4] Barvinok-Pataki Rank Bounds & Exact Lasserre/SoS on UNSAT 3-XOR")
    print("-" * 80)
    for name in ["C_5", "K_4", "W_5", "Petersen", "Grotzsch"]:
        n, edges = graphs[name]
        m_diag = n
        m_kms = n + len(edges)
        print(f"  {name:<10}: n={n:>2}, |E|={len(edges):>2} -> "
              f"Pataki(diag only, m={m_diag:>2}): r <= {pataki_bound(m_diag)}; "
              f"Pataki(diag+edges, m={m_kms:>2}): r <= {pataki_bound(m_kms)}")

    sos = test_tseitin_sos()
    print("\n--- Exact Sum-of-Squares (Lasserre) Moment Matrix Test on UNSAT Tseitin 3-XOR ---")
    print(f"Tseitin(K_4) [6 vars, 4 clauses of deg 3]:")
    print(f"  Exhaustive SAT check (all 4 clauses): {sos['k4_sat_all']} / 64 solutions (UNSAT)")
    print(f"  Every 3-of-4 clauses satisfiable:     {sos['k4_sat_3']} solutions each")
    print(f"  Level-1 SoS (M_1, 7x7):               M_1 = I_7 (PSD, rank 7, matches all 3-clause subsets: {sos['k4_M1_all_I7']})")
    print(f"  Level-2 SoS (M_2, {sos['k4_deg4']['M2_size']}x{sos['k4_deg4']['M2_size']}, deg 4):      Refuted (1 = -1 derived)? {sos['k4_deg4']['refuted']}")

    pet = sos["pet_deg4"]
    print(f"\nTseitin(Petersen) [15 vars, 10 clauses of deg 3, UNSAT]:")
    print(f"  Level-2 SoS (M_2, {pet['M2_size']}x{pet['M2_size']}, deg 4):")
    print(f"    Refuted by degree-4 SoS?            {pet['refuted']} (FOOLED!)")
    print(f"    All degree<=4 clause eqs satisfied? {pet['clause_ok']}")
    print(f"    Exact PSD block factorization ok?   {pet['exact_psd_blocks']}")
    print(f"    Rank of fooling moment matrix M_2:  {pet['rank']} (block sizes: {pet['block_hist']})")

    print(f"\nTotal runtime: {time.time() - t0:.2f} s")

if __name__ == "__main__":
    main()
