#!/usr/bin/env python3
"""
Трек 68 (Глава 11, Гипотеза Г44):
Тэта-Код МакВильямса, Дзета-функции Дюурсмы и голографический поворот T in GL_2.

Полностью автономный скрипт на чистом Python 3 (только stdlib).
Проверяет:
  Часть 1: Конструктивное построение 4 эталонных кодов (H_8, G_24, G_12, QR_17_ext)
           + контрольного самодвойственного кода H_8 + I_2 = [10, 5, 2]_2;
           проверка самодвойственности / изодвойственности, побитового тождества
           МакВильямса как голографического поворота H_q in GL_2, точных
           дзета-полиномов Дюурсмы P_C(T), функционального уравнения и
           Гипотезы Римана для кодов (корни методом Дюрана-Кернера).
  Часть 2: Конструкция A (Code -> Lattice -> Modular Forms):
           E_8 = Lambda_A(H_8), Lambda_A(G_24) (решётка Нимайера A_1^24),
           решётка Лича Lambda_24, критерий простоты r_{E_8}(2n) = 240*(n^3 + 1)
           на всех n in [2, 200], извлечение tau(n) Рамануджана из тэта-рядов
           кодов, мультипликативность, рекурсия Гекке и граница Делиня на p <= 100.
  Часть 3: Почему перемасштабирование кодов (пуассоновская двойственность tau -> -1/tau)
           не даёт O(polylog N) экстрактора r_{E_8}(2N) и pi(x):
           модулярное уравнение Theta_{E_8}(e^{-2pi t}) = t^{-4} Theta_{E_8}(e^{-2pi/t}),
           быстрая SL_2(Z)-редукция, контурный интеграл Коши и порог алиасинга M_min(N),
           и сингулярный ряд Харди-Литтлвуда (барьер Omega(sqrt(N)) на полупростых).
"""

import cmath
import json
import math
import os
import time
from fractions import Fraction


# =============================================================================
# ВСПОМОГАТЕЛЬНЫЕ АРИФМЕТИЧЕСКИЕ ФУНКЦИИ
# =============================================================================

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n < 4:
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def prime_factors(n: int):
    """Возвращает список (p, e) разложения n >= 1 на простые множители."""
    res = []
    d = 2
    x = n
    while d * d <= x:
        if x % d == 0:
            e = 0
            while x % d == 0:
                x //= d
                e += 1
            res.append((d, e))
        d += 1 if d == 2 else 2
    if x > 1:
        res.append((x, 1))
    return res


def sigma3(n: int) -> int:
    """Точная сумма кубов делителей sigma_3(n) = sum_{d | n} d^3."""
    res = 1
    for p, e in prime_factors(n):
        p3 = p * p * p
        res *= (p3 ** (e + 1) - 1) // (p3 - 1)
    return res


def mobius(n: int) -> int:
    pf = prime_factors(n)
    for _, e in pf:
        if e > 1:
            return 0
    return -1 if (len(pf) % 2 == 1) else 1


def euler_phi(n: int) -> int:
    res = n
    for p, _ in prime_factors(n):
        res = res // p * (p - 1)
    return res


def ramanujan_sum(q: int, n: int) -> int:
    """Точная сумма Рамануджана c_q(n) = mu(q/g) * phi(q) / phi(q/g), g = gcd(q, n)."""
    g = math.gcd(q, n)
    m = q // g
    mu_m = mobius(m)
    if mu_m == 0:
        return 0
    return mu_m * (euler_phi(q) // euler_phi(m))


def rref_mod_q(rows, q: int):
    """Приведённый ступенчатый вид (RREF) матрицы над F_q (простое q)."""
    m = [r[:] for r in rows]
    nrows = len(m)
    ncols = len(m[0])
    r = 0
    for c in range(ncols):
        piv = None
        for i in range(r, nrows):
            if m[i][c] % q != 0:
                piv = i
                break
        if piv is None:
            continue
        m[r], m[piv] = m[piv], m[r]
        inv = pow(m[r][c] % q, q - 2, q)
        m[r] = [(x * inv) % q for x in m[r]]
        for i in range(nrows):
            if i != r and m[i][c] % q != 0:
                fac = m[i][c] % q
                m[i] = [(m[i][j] - fac * m[r][j]) % q for j in range(ncols)]
        r += 1
    return m[:r]


# =============================================================================
# ЧАСТЬ 1: КОДЫ, МАКВИЛЬЯМС (GL_2-ПОВОРОТ), ДЗЕТА ДЮУРСМЫ И ГИПОТЕЗА РИМАНА
# =============================================================================

def build_H8():
    """Расширенный код Хэмминга H_8 = [8, 4, 4]_2: G = [I_4 | J_4 - I_4]."""
    G = []
    for i in range(4):
        left = [1 if j == i else 0 for j in range(4)]
        right = [0 if j == i else 1 for j in range(4)]
        G.append(left + right)
    return G


def build_G24():
    """Бинарный расширенный код Голея G_24 = [24, 12, 8]_2 (окаймлённый циркулянт по Q_11)."""
    # Квадратичные вычеты mod 11: {1, 3, 4, 5, 9}; S = {0} U Q_11 (мощность 6)
    Q11 = {pow(a, 2, 11) for a in range(1, 11)}
    S = {0} | Q11
    B = [[0] * 12 for _ in range(12)]
    for j in range(1, 12):
        B[0][j] = 1
        B[j][0] = 1
    for i in range(11):
        for j in range(11):
            if (j - i) % 11 in S:
                B[i + 1][j + 1] = 1
    G = []
    for i in range(12):
        left = [1 if j == i else 0 for j in range(12)]
        G.append(left + B[i])
    return G


def build_G12():
    """Тернарный расширенный код Голея G_12 = [12, 6, 6]_3 (матрица Пэли по Q_5)."""
    # Символ Лежандра mod 5: 0 -> 0, Q_5={1,4} -> 1, N_5={2,3} -> -1 == 2 (mod 3)
    Q5 = {pow(a, 2, 5) for a in range(1, 5)}
    B = [[0] * 6 for _ in range(6)]
    for j in range(1, 6):
        B[0][j] = 1
        B[j][0] = 1
    for i in range(5):
        for j in range(5):
            d = (j - i) % 5
            if d == 0:
                B[i + 1][j + 1] = 0
            elif d in Q5:
                B[i + 1][j + 1] = 1
            else:
                B[i + 1][j + 1] = 2  # -1 mod 3
    G = []
    for i in range(6):
        left = [1 if j == i else 0 for j in range(6)]
        G.append(left + B[i])
    return G


def build_QR17_ext():
    """
    Расширенный квадратично-вычетный код QR_17_ext = [18, 9, 6]_2.
    Строится напрямую из квадратичных вычетов по простому p = 17:
    идемпотент e(x) = 1 + sum_{a in Q_17} x^a в F_2[x]/(x^17 - 1) + бит чётности.
    """
    Q17 = {pow(a, 2, 17) for a in range(1, 17)}
    rows = []
    for shift in range(17):
        row = [0] * 18
        for j in range(17):
            idx = (j - shift) % 17
            if idx == 0 or idx in Q17:
                row[j] = 1
        row[17] = sum(row[:17]) % 2
        rows.append(row)
    G = rref_mod_q(rows, 2)
    return G


def build_H8_plus_I2():
    """
    Контрольный строго самодвойственный (но не экстремальный) код H_8 + I_2 = [10, 5, 2]_2.
    Удовлетворяет тождеству МакВильямса и функциональному уравнению Дюурсмы,
    но НАРУШАЕТ Гипотезу Римана для кодов.
    """
    G8 = build_H8()
    G = [r + [0, 0] for r in G8]
    G.append([0] * 8 + [1, 1])
    return G


def enumerate_weight_distribution(G, q: int):
    """Точный полный перебор всех q^k кодовых слов с подсчётом весов Хэмминга."""
    k = len(G)
    n = len(G[0])
    weights = {}
    if q == 2:
        # Быстрая побитовая генерация кодом Грея / битовыми масками
        row_masks = []
        for row in G:
            m = 0
            for j, bit in enumerate(row):
                if bit:
                    m |= (1 << j)
            row_masks.append(m)
        # Линейный проход кодом Грея: O(1) на слово
        cw = 0
        weights[0] = 1
        for step in range(1, 1 << k):
            # Индекс изменённого бита в коде Грея = ctz(step)
            bit_idx = (step & -step).bit_length() - 1
            cw ^= row_masks[bit_idx]
            wt = cw.bit_count()
            weights[wt] = weights.get(wt, 0) + 1
    else:
        # Точный перебор над F_q (для q=3, k=6 это всего 729 слов)
        total = q ** k
        for idx in range(total):
            x = idx
            cw = [0] * n
            for i in range(k):
                c = x % q
                x //= q
                if c:
                    ri = G[i]
                    for j in range(n):
                        cw[j] = (cw[j] + c * ri[j]) % q
            wt = sum(1 for v in cw if v != 0)
            weights[wt] = weights.get(wt, 0) + 1
    assert sum(weights.values()) == q ** k
    return dict(sorted(weights.items()))


def check_orthogonality(G1, G2, q: int) -> bool:
    """Проверяет G1 * G2^T == 0 (mod q)."""
    k1 = len(G1)
    k2 = len(G2)
    n = len(G1[0])
    for i in range(k1):
        for j in range(k2):
            s = sum(G1[i][m] * G2[j][m] for m in range(n)) % q
            if s != 0:
                return False
    return True


def verify_macwilliams_exact(weights: dict, n: int, k: int, q: int):
    """
    Побитовая проверка тождества МакВильямса в точной int-арифметике:
      |C| * W_C(x, y) == W_C(x + (q-1)y, x - y),
    что эквивалентно инвариантности W_C(x, y) относительно голографического
    поворота базиса H_q = (1/sqrt(q)) * [[1, q-1], [1, -1]] in GL_2.
    """
    size_C = q ** k
    # Вычисляем коэффициенты при x^(n-w) y^w в W_C(x + (q-1)y, x - y)
    # (x + (q-1)y)^(n-i) * (x - y)^i:
    # коэф. при x^(n-w) y^w есть сумма по r: C(n-i, w-r) * (q-1)^(w-r) * C(i, r) * (-1)^r
    transformed = {}
    for w in range(n + 1):
        coeff = 0
        for i, A_i in weights.items():
            # Многочлен Кравчука K_w(i; n, q)
            krav = 0
            r_min = max(0, w - (n - i))
            r_max = min(w, i)
            for r in range(r_min, r_max + 1):
                term = math.comb(i, r) * math.comb(n - i, w - r)
                term *= ((-1) ** r) * ((q - 1) ** (w - r))
                krav += term
            coeff += A_i * krav
        if coeff != 0:
            transformed[w] = coeff

    exact_match = True
    max_diff = 0
    for w in range(n + 1):
        lhs = size_C * weights.get(w, 0)
        rhs = transformed.get(w, 0)
        diff = abs(lhs - rhs)
        if diff > max_diff:
            max_diff = diff
        if lhs != rhs:
            exact_match = False

    # Также проверяем алгебраические свойства матрицы H_q in GL_2:
    # H_q = (1/sqrt(q)) * [[1, q-1], [1, -1]]
    # H_q^2 = (1/q) * [[1 + (q-1), (q-1) - (q-1)], [1 - 1, (q-1) + 1]] = I_2
    # det(H_q) = (1/q) * (-1 - (q-1)) = -1
    M_unnorm = [[1, q - 1], [1, -1]]
    M_sq = [
        [M_unnorm[0][0] * M_unnorm[0][0] + M_unnorm[0][1] * M_unnorm[1][0],
         M_unnorm[0][0] * M_unnorm[0][1] + M_unnorm[0][1] * M_unnorm[1][1]],
        [M_unnorm[1][0] * M_unnorm[0][0] + M_unnorm[1][1] * M_unnorm[1][0],
         M_unnorm[1][0] * M_unnorm[0][1] + M_unnorm[1][1] * M_unnorm[1][1]],
    ]
    involution_ok = (M_sq == [[q, 0], [0, q]])
    det_unnorm = M_unnorm[0][0] * M_unnorm[1][1] - M_unnorm[0][1] * M_unnorm[1][0]
    det_ok = (det_unnorm == -q)  # det(H_q) = -q / q = -1

    return {
        "exact_int_match": exact_match,
        "max_int_diff": max_diff,
        "H_q_involution_ok": involution_ok,
        "H_q_det_is_minus_one": det_ok,
    }


def compute_duursma_zeta_poly(n: int, k: int, d: int, q: int, weights: dict):
    """
    Точное вычисление дзета-полинома Дюурсмы P_C(T) в точной Fraction-арифметике.
    По определению Дюурсмы (1999):
      [T^(n-d)] ( P_C(T) / ((1 - T)(1 - qT)) * (y(1 - T) + xT)^n ) = (W_C(x, y) - x^n) / (q - 1).
    Для формально самодвойственного кода род g = n/2 + 1 - d, deg(P_C) = 2g = n + 2 - 2d.
    """
    N = n - d
    c = [Fraction(0)] * (N + 1)
    for m in range(N + 1):
        i = d + m
        rhs = Fraction(weights.get(i, 0), (q - 1) * math.comb(n, i))
        s = Fraction(0)
        for j in range(m):
            s += c[j] * ((-1) ** (m - j)) * math.comb(i, m - j)
        c[m] = rhs - s

    P_full = [Fraction(0)] * (N + 1)
    for m in range(N + 1):
        val = c[m]
        if m >= 1:
            val -= (q + 1) * c[m - 1]
        if m >= 2:
            val += q * c[m - 2]
        P_full[m] = val

    deg_expected = n + 2 - 2 * d  # для формально самодвойственного кода d = d_perp
    trailing_zero_ok = all(P_full[m] == 0 for m in range(deg_expected + 1, N + 1))
    P = P_full[:deg_expected + 1]

    # Проверка нормировки P_C(1) == 1
    p_at_1 = sum(P, Fraction(0))
    norm_ok = (p_at_1 == Fraction(1))

    # Проверка функционального уравнения P_C(T) == (q T^2)^g P_C(1 / (qT))
    # Эквивалентно: p_{2g - j} == q^(g - j) * p_j для j = 0 .. 2g
    g = deg_expected // 2
    func_eq_ok = True
    for j in range(deg_expected + 1):
        lhs = P[deg_expected - j]
        rhs = P[j] * (Fraction(q) ** (g - j))
        if lhs != rhs:
            func_eq_ok = False
            break

    return {
        "degree": deg_expected,
        "genus": g,
        "coeffs_fraction": P,
        "coeffs_str": [str(x) for x in P],
        "trailing_zero_ok": trailing_zero_ok,
        "P_at_1_is_1": norm_ok,
        "functional_eq_ok": func_eq_ok,
    }


def durand_kerner_roots(coeffs_asc, max_iter=5000, tol=1e-14):
    """
    Метод Дюрана-Кернера для нахождения всех комплексных корней многочлена
    P(T) = sum_{j=0}^d coeffs_asc[j] * T^j с точностью < 1e-13.
    """
    c_raw = [complex(x) for x in coeffs_asc]
    while len(c_raw) > 1 and abs(c_raw[-1]) == 0.0:
        c_raw.pop()
    d = len(c_raw) - 1
    lead = c_raw[-1]
    c = [x / lead for x in c_raw]  # приведённый (monic) многочлен

    def eval_monic(z: complex) -> complex:
        val = 0j
        for a in reversed(c):
            val = val * z + a
        return val

    # Асимметричные стартовые точки на окружности радиуса 0.73
    roots = [0.73 * cmath.exp(2j * math.pi * m / d + 0.1731j) for m in range(d)]
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        max_delta = 0.0
        new_roots = []
        for i in range(d):
            denom = 1.0 + 0j
            ri = roots[i]
            for j in range(d):
                if i != j:
                    denom *= (ri - roots[j])
            delta = eval_monic(ri) / denom
            new_roots.append(ri - delta)
            ad = abs(delta)
            if ad > max_delta:
                max_delta = ad
        roots = new_roots
        if max_delta < tol:
            break

    # Верификация: максимальная невязка |P(T_j)| и теорема Виета (сумма и произведение)
    max_res = max(abs(eval_monic(r) * lead) for r in roots)
    vieta_sum_err = abs(sum(roots) - (-c[-2]))
    prod = 1.0 + 0j
    for r in roots:
        prod *= r
    vieta_prod_err = abs(prod - ((-1) ** d) * c[0])

    # Сортируем корни по (модуль, аргумент)
    roots.sort(key=lambda z: (round(abs(z), 9), math.atan2(z.imag, z.real)))
    return {
        "roots": roots,
        "iterations": iters,
        "max_residual": max_res,
        "vieta_sum_err": vieta_sum_err,
        "vieta_prod_err": vieta_prod_err,
    }


def run_part1():
    print("=" * 78)
    print("ЧАСТЬ 1: КОДЫ, ТОЖДЕСТВО МАКВИЛЬЯМСА (GL_2) И ГИПОТЕЗА РИМАНА ДЮУРСМЫ")
    print("=" * 78)

    specs = [
        ("H8", "Расширенный Хэмминг [8,4,4]_2", 8, 4, 2, build_H8(), True, "primary"),
        ("G24", "Бинарный расширенный Голей [24,12,8]_2", 24, 12, 2, build_G24(), True, "primary"),
        ("G12", "Тернарный расширенный Голей [12,6,6]_3", 12, 6, 3, build_G12(), True, "primary"),
        ("QR17_ext", "Расширенный QR_17 [18,9,6]_2 (p=17)", 18, 9, 2, build_QR17_ext(), False, "primary"),
        ("H8_plus_I2", "Контрольный самодвойственный H_8+I_2 [10,5,2]_2", 10, 5, 2, build_H8_plus_I2(), True, "control_non_extremal"),
    ]

    results = {}
    weight_enums = {}

    for key, name, n, k, q, G, expect_strict_sd, role in specs:
        t0 = time.perf_counter()
        assert len(G) == k and len(G[0]) == n, f"Bad generator dimensions for {key}"

        strict_sd = check_orthogonality(G, G, q)
        isodual_info = None
        if key == "QR17_ext":
            # Для p = 17 == 1 (mod 8) имеем -1 in Q_17, поэтому QR_17_ext изодвойствен
            # (формально самодвойствен): перестановка sigma_3(j) = 3*j mod 17 переводит C в C^perp.
            G_perm = [[G[i][(3 * j) % 17] if j < 17 else G[i][17] for j in range(18)] for i in range(k)]
            isodual_ok = check_orthogonality(G, G_perm, 2)
            assert (not strict_sd) and isodual_ok
            isodual_info = {
                "permutation": "j -> 3*j mod 17 (j<17), 17 -> 17",
                "G_times_GpermT_zero_mod_2": isodual_ok,
            }
        else:
            assert strict_sd == expect_strict_sd, f"Self-duality mismatch for {key}"

        weights = enumerate_weight_distribution(G, q)
        weight_enums[key] = weights
        d_min = min(w for w in weights if w > 0)

        mw = verify_macwilliams_exact(weights, n, k, q)
        assert mw["exact_int_match"] and mw["H_q_involution_ok"] and mw["H_q_det_is_minus_one"]

        zeta = compute_duursma_zeta_poly(n, k, d_min, q, weights)
        assert zeta["trailing_zero_ok"] and zeta["P_at_1_is_1"] and zeta["functional_eq_ok"]

        dk = durand_kerner_roots([float(x) for x in zeta["coeffs_fraction"]])
        assert dk["max_residual"] < 1e-12, f"DK residual too large for {key}: {dk['max_residual']}"
        assert dk["vieta_sum_err"] < 1e-11 and dk["vieta_prod_err"] < 1e-11

        crit_radius = 1.0 / math.sqrt(q)
        devs = [abs(abs(r) - crit_radius) for r in dk["roots"]]
        max_rh_dev = max(devs)
        rh_holds = (max_rh_dev < 1e-11)
        on_circle_count = sum(1 for dv in devs if dv < 1e-10)

        if role == "primary":
            assert rh_holds, f"Expected RH to hold for {key}, max_dev={max_rh_dev}"
        else:
            assert not rh_holds, f"Expected RH to FAIL for control code {key}"

        # Для контрольного кода проверим спаривание внекритических корней |T_1|*|T_2| = 1/q
        moduli_sorted = sorted(abs(r) for r in dk["roots"])
        reciprocal_pair_err = max(
            abs(moduli_sorted[i] * moduli_sorted[-1 - i] - 1.0 / q)
            for i in range(len(moduli_sorted) // 2)
        )
        assert reciprocal_pair_err < 1e-12

        dt = time.perf_counter() - t0
        print(
            f"  [{key:10s}] [{n:2d},{k:2d},{d_min}]_{q} |C|={q**k:4d} | "
            f"SD={str(strict_sd):5s} MW=OK deg(P)={zeta['degree']:2d} | "
            f"RH={'YES' if rh_holds else 'NO ':3s} (max||T|-1/sqrt(q)|={max_rh_dev:.2e}, "
            f"on_circle={on_circle_count}/{zeta['degree']}) [{dt*1000:.1f} ms]"
        )

        results[key] = {
            "name": name,
            "role": role,
            "params": {"n": n, "k": k, "d": d_min, "q": q, "size": q ** k},
            "strictly_self_dual": strict_sd,
            "isodual_info": isodual_info,
            "weights": {str(w): cnt for w, cnt in weights.items()},
            "macwilliams_gl2": mw,
            "duursma_zeta": {
                "degree": zeta["degree"],
                "genus": zeta["genus"],
                "coeffs_exact": zeta["coeffs_str"],
                "trailing_zero_ok": zeta["trailing_zero_ok"],
                "P_at_1_is_1": zeta["P_at_1_is_1"],
                "functional_eq_ok": zeta["functional_eq_ok"],
            },
            "roots_analysis": {
                "critical_radius": crit_radius,
                "durand_kerner_iterations": dk["iterations"],
                "max_poly_residual": dk["max_residual"],
                "vieta_sum_err": dk["vieta_sum_err"],
                "vieta_prod_err": dk["vieta_prod_err"],
                "max_rh_deviation": max_rh_dev,
                "rh_holds": rh_holds,
                "roots_on_critical_circle": on_circle_count,
                "total_roots": len(dk["roots"]),
                "reciprocal_pair_err": reciprocal_pair_err,
                "roots_polar": [
                    {
                        "re": round(r.real, 14),
                        "im": round(r.imag, 14),
                        "abs": round(abs(r), 14),
                        "arg_deg": round(math.degrees(math.atan2(r.imag, r.real)), 6),
                    }
                    for r in dk["roots"]
                ],
            },
            "elapsed_ms": round(dt * 1000.0, 2),
        }

    return results, weight_enums


# =============================================================================
# ЧАСТЬ 2: КОНСТРУКЦИЯ A (CODE -> LATTICE -> MODULAR FORMS)
# =============================================================================

def poly_mul_int(a, b, max_deg: int):
    """Умножение разреженных целочисленных степенных рядов до степени max_deg."""
    res = [0] * (max_deg + 1)
    nz_b = [(j, v) for j, v in enumerate(b) if v != 0]
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        lim = max_deg - i
        for j, bj in nz_b:
            if j > lim:
                break
            res[i + j] += ai * bj
    return res


def poly_pow_int(a, exp: int, max_deg: int):
    res = [0] * (max_deg + 1)
    res[0] = 1
    base = a[:max_deg + 1]
    e = exp
    while e > 0:
        if e & 1:
            res = poly_mul_int(res, base, max_deg)
        e >>= 1
        if e > 0:
            base = poly_mul_int(base, base, max_deg)
    return res


def run_part2(weight_enums: dict):
    print("\n" + "=" * 78)
    print("ЧАСТЬ 2: КОНСТРУКЦИЯ A (E_8, РЕШЁТКА ЛИЧА Lambda_24, ПРОСТЫЕ И tau(n))")
    print("=" * 78)
    t0 = time.perf_counter()

    N_E8 = 200
    N_LEECH = 100
    T_E8 = 4 * N_E8  # переменная t = q^(1/4), т.е. q = t^4

    # Точные целочисленные ряды Якоби в переменной t = q^(1/4):
    # A(t) = theta_3(2 tau) = sum_{m in Z} t^(4 m^2)
    # B(t) = theta_2(2 tau) = sum_{m in Z} t^((2m+1)^2)
    A = [0] * (T_E8 + 1)
    B = [0] * (T_E8 + 1)
    m = 0
    while 4 * m * m <= T_E8:
        A[4 * m * m] += 1 if m == 0 else 2
        m += 1
    m = 0
    while (2 * m + 1) ** 2 <= T_E8:
        B[(2 * m + 1) ** 2] += 2
        m += 1

    # 1. Подъём H_8 -> E_8 по весовому многочлену W_{H_8}(A, B)
    W_H8 = weight_enums["H8"]
    assert W_H8 == {0: 1, 4: 14, 8: 1}
    A4 = poly_pow_int(A, 4, T_E8)
    B4 = poly_pow_int(B, 4, T_E8)
    A8 = poly_mul_int(A4, A4, T_E8)
    B8 = poly_mul_int(B4, B4, T_E8)
    A4B4 = poly_mul_int(A4, B4, T_E8)

    E8_t = [W_H8[0] * A8[j] + W_H8[4] * A4B4[j] + W_H8[8] * B8[j] for j in range(T_E8 + 1)]
    # Все дробные степени q (j % 4 != 0) должны строго занулиться (чётная решётка!)
    assert all(E8_t[j] == 0 for j in range(T_E8 + 1) if j % 4 != 0)
    r_E8 = [E8_t[4 * n] for n in range(N_E8 + 1)]

    # Верификация r_{E_8}(2n) == 240 * sigma_3(n) для всех n = 1..200
    e8_matches = sum(1 for n in range(1, N_E8 + 1) if r_E8[n] == 240 * sigma3(n))
    assert e8_matches == N_E8, f"E8 mismatch: {e8_matches}/{N_E8}"

    # Критерий простоты E_8 на всех n in [2, 200]
    tp = tn = fp = fn = 0
    for n in range(2, N_E8 + 1):
        pred_prime = (r_E8[n] == 240 * (n ** 3 + 1))
        true_prime = is_prime(n)
        if pred_prime and true_prime:
            tp += 1
        elif (not pred_prime) and (not true_prime):
            tn += 1
        elif pred_prime and (not true_prime):
            fp += 1
        else:
            fn += 1
    assert fp == 0 and fn == 0 and tp == 46 and tn == 153

    # 2. Подъём G_24 -> Lambda_A(G_24) и решётка Лича Lambda_24 до n = 100
    W_G24 = weight_enums["G24"]
    assert W_G24 == {0: 1, 8: 759, 12: 2576, 16: 759, 24: 1}
    T_L = 4 * N_LEECH
    A4_L, B4_L = A4[:T_L + 1], B4[:T_L + 1]
    A8_L, B8_L = A8[:T_L + 1], B8[:T_L + 1]
    A12 = poly_mul_int(A8_L, A4_L, T_L)
    A16 = poly_mul_int(A8_L, A8_L, T_L)
    A24 = poly_mul_int(A16, A8_L, T_L)
    B12 = poly_mul_int(B8_L, B4_L, T_L)
    B16 = poly_mul_int(B8_L, B8_L, T_L)
    B24 = poly_mul_int(B16, B8_L, T_L)
    A16B8 = poly_mul_int(A16, B8_L, T_L)
    A12B12 = poly_mul_int(A12, B12, T_L)
    A8B16 = poly_mul_int(A8_L, B16, T_L)

    LA_t = [
        W_G24[0] * A24[j]
        + W_G24[8] * A16B8[j]
        + W_G24[12] * A12B12[j]
        + W_G24[16] * A8B16[j]
        + W_G24[24] * B24[j]
        for j in range(T_L + 1)
    ]
    assert all(LA_t[j] == 0 for j in range(T_L + 1) if j % 4 != 0)
    r_LA_G24 = [LA_t[4 * n] for n in range(N_LEECH + 1)]
    assert r_LA_G24[0] == 1 and r_LA_G24[1] == 48  # 48 корней нормы 2 (система A_1^24)

    # Независимое вычисление Delta(q) = q * prod_{m>=1} (1 - q^m)^24 через пентагональную теорему Эйлера
    pent = [0] * (N_LEECH + 1)
    k_idx = 0
    while True:
        g1 = k_idx * (3 * k_idx - 1) // 2
        g2 = k_idx * (3 * k_idx + 1) // 2
        if g1 > N_LEECH and g2 > N_LEECH:
            break
        sgn = 1 if (k_idx % 2 == 0) else -1
        if g1 <= N_LEECH:
            pent[g1] += sgn
        if k_idx > 0 and g2 <= N_LEECH:
            pent[g2] += sgn
        k_idx += 1
    pent24 = poly_pow_int(pent, 24, N_LEECH)
    tau_euler = [0] + pent24[:N_LEECH]

    # Независимая проверка тождества Якоби: (theta_2 * theta_3 * theta_4)^8 == 256 * Delta(q)
    A2_L = poly_mul_int(A[:T_L + 1], A[:T_L + 1], T_L)
    B2_L = poly_mul_int(B[:T_L + 1], B[:T_L + 1], T_L)
    AB_L = poly_mul_int(A[:T_L + 1], B[:T_L + 1], T_L)
    t3_sq = [A2_L[j] + B2_L[j] for j in range(T_L + 1)]
    t4_sq = [A2_L[j] - B2_L[j] for j in range(T_L + 1)]
    t2_sq = [2 * AB_L[j] for j in range(T_L + 1)]
    jacobi_prod8 = poly_pow_int(poly_mul_int(poly_mul_int(t3_sq, t4_sq, T_L), t2_sq, T_L), 4, T_L)
    jacobi_delta_matches = sum(
        1 for n in range(1, N_LEECH + 1) if jacobi_prod8[4 * n] == 256 * tau_euler[n]
    )
    assert jacobi_delta_matches == N_LEECH

    # Извлечение tau(n) НАПРЯМУЮ из тэта-рядов кодов H_8 и G_24:
    # Theta_{E_8}^3 - Theta_{Lambda_A(G_24)} = 672 * Delta(q)
    E8_cubed = poly_pow_int(r_E8[:N_LEECH + 1], 3, N_LEECH)
    assert all((E8_cubed[n] - r_LA_G24[n]) % 672 == 0 for n in range(N_LEECH + 1))
    tau_from_codes = [(E8_cubed[n] - r_LA_G24[n]) // 672 for n in range(N_LEECH + 1)]

    # Тэта-ряд решётки Лича Lambda_24: удаление 48 корней нормы 2 (сдвиг Конвея-Слоуна)
    # Theta_{Lambda_24} = Theta_{Lambda_A(G_24)} - 48 * Delta = Theta_{E_8}^3 - 720 * Delta
    r_Leech = [E8_cubed[n] - 720 * tau_from_codes[n] for n in range(N_LEECH + 1)]
    assert r_Leech[0] == 1 and r_Leech[1] == 0 and r_Leech[2] == 196560 and r_Leech[3] == 16773120
    assert all(r_Leech[n] == r_LA_G24[n] - 48 * tau_euler[n] for n in range(N_LEECH + 1))

    # Проверка совпадения tau_from_codes vs tau_euler на всех n = 1..100
    tau_matches = sum(1 for n in range(1, N_LEECH + 1) if tau_from_codes[n] == tau_euler[n])
    assert tau_matches == N_LEECH

    # Проверка мультипликативности tau(a*b) == tau(a)*tau(b) для ВСЕХ взаимно простых a, b >= 2, a*b <= 100
    mult_checked = 0
    mult_ok = 0
    prime_pair_checked = 0
    prime_pair_ok = 0
    for a in range(2, N_LEECH + 1):
        for b in range(a, N_LEECH // a + 1):
            if math.gcd(a, b) == 1:
                mult_checked += 1
                ok = (tau_from_codes[a * b] == tau_from_codes[a] * tau_from_codes[b])
                if ok:
                    mult_ok += 1
                if is_prime(a) and is_prime(b):
                    prime_pair_checked += 1
                    if ok:
                        prime_pair_ok += 1
    assert mult_ok == mult_checked and prime_pair_ok == prime_pair_checked

    # Проверка рекурсии Гекке на степенях простых: tau(p^(k+1)) = tau(p)*tau(p^k) - p^11 * tau(p^(k-1))
    hecke_checked = 0
    hecke_ok = 0
    primes_100 = [p for p in range(2, N_LEECH + 1) if is_prime(p)]
    for p in primes_100:
        pk_prev = 1
        pk = p
        while pk * p <= N_LEECH:
            hecke_checked += 1
            rhs = tau_from_codes[p] * tau_from_codes[pk] - (p ** 11) * tau_from_codes[pk_prev]
            if tau_from_codes[pk * p] == rhs:
                hecke_ok += 1
            pk_prev = pk
            pk *= p
    assert hecke_ok == hecke_checked

    # Проверка границы Рамануджана-Делиня |tau(p)| <= 2 * p^(11/2) на всех 25 простых p <= 100
    deligne_rows = []
    deligne_ok = 0
    max_ratio = 0.0
    max_ratio_p = None
    for p in primes_100:
        tp_val = tau_from_codes[p]
        bound = 2.0 * (p ** 5.5)
        ratio = abs(tp_val) / bound
        if ratio <= 1.0:
            deligne_ok += 1
        if ratio > max_ratio:
            max_ratio = ratio
            max_ratio_p = p
        satake_deg = math.degrees(math.acos(max(-1.0, min(1.0, tp_val / bound))))
        deligne_rows.append({
            "p": p,
            "tau_p": tp_val,
            "bound_2p11_2": round(bound, 3),
            "ratio": round(ratio, 6),
            "satake_angle_deg": round(satake_deg, 3),
        })
    assert deligne_ok == len(primes_100) == 25

    dt = time.perf_counter() - t0
    print(f"  [E_8 = Lambda_A(H_8)]  r_E8(2n) == 240*sigma_3(n): {e8_matches}/{N_E8} ТОЧНО")
    print(f"  [Критерий простоты E8] n in [2, 200]: TP={tp}, TN={tn}, FP={fp}, FN={fn} (100.0%)")
    print(f"  [Lambda_A(G_24)]       r(2)={r_LA_G24[1]} (корни A_1^24), r(4)={r_LA_G24[2]}, r(6)={r_LA_G24[3]}")
    print(f"  [Решётка Лича L_24]    r(2)={r_Leech[1]}, r(4)={r_Leech[2]} (киссинг), r(6)={r_Leech[3]}")
    print(f"  [Delta / tau(n)]       совпадение код vs Эйлер: {tau_matches}/{N_LEECH}, Якоби: {jacobi_delta_matches}/{N_LEECH}")
    print(f"  [Мультипликативность]  все взаимно простые: {mult_ok}/{mult_checked}; пары простых: {prime_pair_ok}/{prime_pair_checked}; Гекке p^k: {hecke_ok}/{hecke_checked}")
    print(f"  [Граница Делиня]       p <= 100: {deligne_ok}/{len(primes_100)}, max |tau(p)|/(2p^5.5) = {max_ratio:.6f} при p={max_ratio_p} [{dt*1000:.1f} ms]")

    return {
        "E8": {
            "max_n": N_E8,
            "exact_matches_240_sigma3": e8_matches,
            "first_10_coeffs": r_E8[:10],
            "primality_criterion_2_to_200": {
                "primes_TP": tp,
                "composites_TN": tn,
                "false_positives": fp,
                "false_negatives": fn,
                "accuracy": 1.0,
            },
        },
        "G24_and_Leech": {
            "max_n": N_LEECH,
            "Lambda_A_G24_first_6": r_LA_G24[:6],
            "Leech_first_6": r_Leech[:6],
            "tau_code_vs_euler_matches": tau_matches,
            "jacobi_identity_matches": jacobi_delta_matches,
            "tau_first_12": tau_from_codes[1:13],
            "multiplicativity_coprime_pairs": {"passed": mult_ok, "total": mult_checked},
            "multiplicativity_prime_pairs": {"passed": prime_pair_ok, "total": prime_pair_checked},
            "hecke_prime_power_recursion": {"passed": hecke_ok, "total": hecke_checked},
            "ramanujan_deligne_bound": {
                "primes_passed": deligne_ok,
                "primes_total": len(primes_100),
                "max_ratio": round(max_ratio, 6),
                "max_ratio_prime": max_ratio_p,
                "all_primes_table": deligne_rows,
            },
        },
        "elapsed_ms": round(dt * 1000.0, 2),
    }


# =============================================================================
# ЧАСТЬ 3: ПЕРЕМАСШТАБИРОВАНИЕ, ИНТЕГРАЛ КОШИ И БАРЬЕР ХАРДИ-ЛИТТЛВУДА
# =============================================================================

def theta_e8_direct(tau: complex) -> complex:
    """Прямое вычисление Theta_{E_8}(q) = W_{H_8}(theta_3(2 tau), theta_2(2 tau))."""
    y = tau.imag
    m_max = int(math.sqrt(45.0 / (2.0 * math.pi * y))) + 3
    c0 = 2j * math.pi * tau
    t3 = 1.0 + 0j
    for m in range(1, m_max + 1):
        t3 += 2.0 * cmath.exp(c0 * (m * m))
    t2 = 0.0 + 0j
    for m in range(0, m_max + 1):
        x = m + 0.5
        t2 += 2.0 * cmath.exp(c0 * (x * x))
    t3_4 = (t3 * t3) ** 2
    t2_4 = (t2 * t2) ** 2
    return t3_4 * t3_4 + 14.0 * t3_4 * t2_4 + t2_4 * t2_4


def theta_e8_sl2z(tau: complex):
    """
    Быстрое вычисление Theta_{E_8}(tau) через модулярную редукцию SL_2(Z)
    в фундаментальную область {|tau| >= 1, |Re(tau)| <= 1/2}:
      Theta(tau + 1) = Theta(tau),  Theta(-1/tau) = tau^4 * Theta(tau).
    Возвращает (значение, число_шагов_инверсии).
    """
    factor = 1.0 + 0j
    z = tau
    steps = 0
    while True:
        k = round(z.real)
        if k != 0:
            z -= k
        if abs(z) >= 1.0 - 1e-12:
            break
        z2 = z * z
        factor /= (z2 * z2)
        z = -1.0 / z
        steps += 1
        if steps > 200:
            break
    # В фундаментальной области Im(z) >= sqrt(3)/2 ~ 0.866 -> хватает 4 членов
    c0 = 2j * math.pi * z
    t3 = 1.0 + 0j
    for m in range(1, 5):
        t3 += 2.0 * cmath.exp(c0 * (m * m))
    t2 = 0.0 + 0j
    for m in range(0, 5):
        x = m + 0.5
        t2 += 2.0 * cmath.exp(c0 * (x * x))
    t3_4 = (t3 * t3) ** 2
    t2_4 = (t2 * t2) ** 2
    return factor * (t3_4 * t3_4 + 14.0 * t3_4 * t2_4 + t2_4 * t2_4), steps


def cauchy_e8_estimate(N: int, M: int, t_val: float):
    """
    Трапецеидальная квадратура контурного интеграла Коши:
      r_{E_8}(2N) = (1 / (2pi i)) oint_{|q|=e^{-2pi t}} Theta_{E_8}(q) q^{-N-1} dq
                  ~ (e^{2pi N t} / M) * sum_{k=0}^{M-1} Theta_{E_8}(k/M + i t) e^{-2pi i N k / M}.
    Использует сопряжённую симметрию Theta(-theta + i t) = conj(Theta(theta + i t)) для 2x ускорения.
    """
    s_real = 0.0
    total_steps = 0
    # k = 0
    v0, st0 = theta_e8_sl2z(1j * t_val)
    s_real += v0.real
    total_steps += st0

    half = (M - 1) // 2
    two_pi_N_over_M = -2.0 * math.pi * N / M
    for k in range(1, half + 1):
        val, st = theta_e8_sl2z(k / M + 1j * t_val)
        total_steps += 2 * st
        ang = two_pi_N_over_M * k
        # 2 * Re(val * e^{i ang})
        s_real += 2.0 * (val.real * math.cos(ang) - val.imag * math.sin(ang))

    if M % 2 == 0:
        k = M // 2
        val, st = theta_e8_sl2z(0.5 + 1j * t_val)
        total_steps += st
        sgn = -1.0 if (N % 2 == 1) else 1.0
        s_real += sgn * val.real

    est = (s_real / M) * math.exp(2.0 * math.pi * N * t_val)
    return est, total_steps / M


def find_exact_M_min(N: int, exact: int, t_val: float):
    """
    Находит минимальное M > N, начиная с которого ошибка интеграла Коши < 0.5
    (и остаётся < 0.5 на окне из 5 последовательных M, исключая случайные
    осцилляции немонотонного sigma_3(N+M)).
    """
    # Аналитическая оценка порога: 240*(N+M)^3 * exp(-2*pi*t*M) ~ 0.5
    # Итеративно находим стартовую точку
    m_est = max(N + 1, int(math.log(480.0 * (3 * N) ** 3) / (2.0 * math.pi * t_val)))
    # Идём вниз пока ошибка < 0.5, потом линейно вверх
    m_start = max(N + 1, int(0.80 * m_est))
    consec = 0
    first_ok = None
    best_info = None
    M = m_start
    while M <= max(15 * N, m_est + 200):
        est, avg_st = cauchy_e8_estimate(N, M, t_val)
        err = abs(est - exact)
        if err < 0.5:
            if consec == 0:
                first_ok = M
                best_info = (M, err, est, avg_st)
            consec += 1
            if consec >= 5:
                return best_info
        else:
            consec = 0
            first_ok = None
        M += 1
    raise RuntimeError(f"Failed to find M_min for N={N}, t={t_val}")


def linear_fit_r2(xs, ys):
    """Простая линейная регрессия y = a*x + b и коэффициент детерминации R^2."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    a = sxy / sxx
    b = my - a * mx
    ss_res = sum((y - (a * x + b)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return a, b, r2


def run_part3():
    print("\n" + "=" * 78)
    print("ЧАСТЬ 3: ПЕРЕМАСШТАБИРОВАНИЕ, ИНТЕГРАЛ КОШИ И БАРЬЕР ХАРДИ-ЛИТТЛВУДА")
    print("=" * 78)
    t0 = time.perf_counter()

    # 3.1. Проверка модулярного уравнения Theta_{E_8}(e^{-2pi t}) = t^{-4} Theta_{E_8}(e^{-2pi/t})
    t_grid = [0.1, 0.25, 0.5, 1.0, 2.0]
    modular_rows = []
    max_mod_rel_err = 0.0
    for t_val in t_grid:
        lhs = theta_e8_direct(1j * t_val).real
        rhs = (t_val ** -4) * theta_e8_direct(1j / t_val).real
        rel = abs(lhs - rhs) / abs(rhs)
        if rel > max_mod_rel_err:
            max_mod_rel_err = rel

        # Сколько членов q-ряда sum r_{E_8}(2n) e^{-2pi t n} нужно для точности 1e-12 vs двойственного
        def q_series_terms(y):
            # 240 * n^3 * exp(-2*pi*y*n) < 1e-12 * max(1, y^-4)
            target = 1e-12 * max(1.0, y ** -4)
            n = 1
            while n < 5000:
                if 240.0 * (n ** 3) * math.exp(-2.0 * math.pi * y * n) < target:
                    return n
                n += 1
            return n

        n_direct_q = q_series_terms(t_val)
        n_dual_q = q_series_terms(1.0 / t_val)
        modular_rows.append({
            "t": t_val,
            "lhs_Theta_t": lhs,
            "rhs_t_m4_Theta_1_t": rhs,
            "rel_err": rel,
            "q_terms_direct_1e12": n_direct_q,
            "q_terms_dual_1e12": n_dual_q,
        })
    assert max_mod_rel_err < 1e-13, f"Modular equation rel err too big: {max_mod_rel_err}"

    # Самотест SL_2(Z)-редукции против прямого ряда Якоби на 18 комплексных точках
    sl2z_max_rel = 0.0
    for theta in [0.0, 0.137, 0.3333, 0.417, 0.6180339887, 0.85]:
        for y in [0.05, 0.01, 0.005]:
            tau = theta + 1j * y
            v1 = theta_e8_direct(tau)
            v2, _ = theta_e8_sl2z(tau)
            rel = abs(v1 - v2) / max(1.0, abs(v1))
            if rel > sl2z_max_rel:
                sl2z_max_rel = rel
    assert sl2z_max_rel < 1e-13, f"SL2Z mismatch: {sl2z_max_rel}"
    print(f"  [Модулярное ур-е]  max rel_err = {max_mod_rel_err:.2e} (< 1e-13), SL2Z self-test = {sl2z_max_rel:.2e}")

    # 3.2. Извлечение r_{E_8}(2N) из интеграла Коши для N = 10, 20, 30, 50, 80, 100
    # Измеряем на двух канонических окружностях:
    # (A) |q| = e^{-2pi / N}  (t = 1/N)
    # (B) |q| = e^{-4 / N}    (t^* = 2/(pi*N), седловая точка e^{2pi N t} t^{-4})
    # Также проверяем жёсткий барьер алиасинга M = N (где ошибка >> 1) и случай t = 1/M.
    N_list = [10, 20, 30, 50, 80, 100]
    cauchy_t_invN = []
    cauchy_saddle = []

    print("  [Интеграл Коши]    поиск M_min(N) для |est - r_E8(2N)| < 0.5:")
    for N in N_list:
        exact = 240 * sigma3(N)

        # (A) t = 1/N
        t_a = 1.0 / N
        M_a, err_a, est_a, st_a = find_exact_M_min(N, exact, t_a)
        est_alias_a, _ = cauchy_e8_estimate(N, N, t_a)
        err_alias_a = abs(est_alias_a - exact)
        assert err_a < 0.5 and err_alias_a > 100.0

        # Проверка жёсткой связки t = 1/M (|q| = e^{-2pi/M} с M точками) при M = M_a:
        est_tied, _ = cauchy_e8_estimate(N, M_a, 1.0 / M_a)
        err_tied = abs(est_tied - exact)

        cauchy_t_invN.append({
            "N": N,
            "is_prime": is_prime(N),
            "exact_r_E8_2N": exact,
            "t": round(t_a, 6),
            "M_min": M_a,
            "M_min_over_N": round(M_a / N, 4),
            "err_at_M_min": round(err_a, 4),
            "avg_sl2z_steps": round(st_a, 2),
            "err_at_M_eq_N_alias": round(err_alias_a, 1),
            "err_if_tied_t_eq_1_over_M": round(err_tied, 1),
        })

        # (B) седловая точка t^* = 2/(pi*N)
        t_b = 2.0 / (math.pi * N)
        M_b, err_b, est_b, st_b = find_exact_M_min(N, exact, t_b)
        est_alias_b, _ = cauchy_e8_estimate(N, N, t_b)
        err_alias_b = abs(est_alias_b - exact)
        assert err_b < 0.5 and err_alias_b > 100.0

        cauchy_saddle.append({
            "N": N,
            "exact_r_E8_2N": exact,
            "t": round(t_b, 6),
            "M_min": M_b,
            "M_min_over_N": round(M_b / N, 4),
            "err_at_M_min": round(err_b, 4),
            "avg_sl2z_steps": round(st_b, 2),
            "err_at_M_eq_N_alias": round(err_alias_b, 1),
        })

        print(
            f"    N={N:3d}: t=1/N -> M_min={M_a:3d} ({M_a/N:.2f}N, err={err_a:.3f}, "
            f"alias@N={err_alias_a:.0f}); saddle -> M_min={M_b:3d} ({M_b/N:.2f}N)"
        )

    # Аппроксимация M_min(N) = a * N * ln(N) + b
    xs_nlogn = [r["N"] * math.log(r["N"]) for r in cauchy_t_invN]
    a_invN, b_invN, r2_invN = linear_fit_r2(xs_nlogn, [r["M_min"] for r in cauchy_t_invN])
    a_sad, b_sad, r2_sad = linear_fit_r2(xs_nlogn, [r["M_min"] for r in cauchy_saddle])
    assert r2_invN > 0.999 and r2_sad > 0.999

    # 3.3. Сингулярный ряд Харди-Литтлвуда (модулярные дуги a/q) и барьер Omega(sqrt(N))
    # r_{E_8}(2N) = (8 pi^4 / 3) * N^3 * sum_{q=1}^{inf} c_q(N) / q^4
    hl_const = 240.0 * (math.pi ** 4) / 90.0  # 8 * pi^4 / 3
    # Проверка точности сингулярного ряда на N=10 до Q=500
    s_test = sum(ramanujan_sum(q, 10) / (q ** 4) for q in range(1, 501)) * hl_const * (10 ** 3)
    hl_self_test_err = abs(s_test - 240 * sigma3(10))
    assert hl_self_test_err < 0.01

    # Парное сравнение: простое vs сбалансированное полупростое p1 * p2
    pairs = [
        (73, 77, 7, 11),
        (139, 143, 11, 13),
        (317, 323, 17, 19),
        (887, 899, 29, 31),
    ]
    hl_pairs_report = []
    print("  [Дуги Харди-Литтлвуда] простые vs сбалансированные полупростые (барьер lpf(N) ~ sqrt(N)):")
    for p_prime, N_semi, p1, p2 in pairs:
        assert is_prime(p_prime) and N_semi == p1 * p2 and is_prime(p1) and is_prime(p2)
        Q_before = p1 - 1
        Q_hit = p1
        Q_both = p2

        # Нормированная сумма D_Q(N) = (pi^4 / 90) * sum_{q=1}^Q c_q(N) / q^4
        # Должна стремиться к sigma_3(N) / N^3 (= 1 + 1/N^3 для простого)
        def partial_sums(N_val, Q_targets):
            s = 0.0
            out = {}
            qmax = max(Q_targets)
            for q in range(1, qmax + 1):
                s += ramanujan_sum(q, N_val) / (q ** 4)
                if q in Q_targets:
                    S_Q = hl_const * (N_val ** 3) * s
                    prime_hyp = 240 * (N_val ** 3 + 1)
                    out[q] = {
                        "S_Q": S_Q,
                        "normalized_sigma_ratio": (math.pi ** 4 / 90.0) * s,
                        "excess_over_prime_hyp": S_Q - prime_hyp,
                    }
            return out

        qs = [Q_before, Q_hit, Q_both]
        ps_prime = partial_sums(p_prime, qs)
        ps_semi = partial_sums(N_semi, qs)

        # Главная проверка: при Q = p1 - 1 нормированные ряды простого и полупростого СОВПАДАЮТ ПОБИТОВО!
        norm_diff_before = abs(
            ps_prime[Q_before]["normalized_sigma_ratio"]
            - ps_semi[Q_before]["normalized_sigma_ratio"]
        )
        assert norm_diff_before == 0.0, f"Expected exact blindness before p1={p1}, got {norm_diff_before}"

        # При Q = p1 происходит резкий скачок избытка полупростого над гипотезой простоты
        exact_excess_semi = 240 * (sigma3(N_semi) - (N_semi ** 3 + 1))
        farey_cusps_to_p1 = sum(euler_phi(q) for q in range(1, p1 + 1))
        jump_ratio = (
            abs(ps_semi[Q_hit]["excess_over_prime_hyp"])
            / max(1.0, abs(ps_prime[Q_hit]["excess_over_prime_hyp"]))
        )
        capture_frac_at_p1 = ps_semi[Q_hit]["excess_over_prime_hyp"] / exact_excess_semi

        print(
            f"    {p_prime:3d} vs {N_semi:3d}={p1}*{p2}: "
            f"Q={Q_before:2d} diff_norm={norm_diff_before:.1e} (СЛЕПОТА!) | "
            f"Q={Q_hit:2d} скачок={jump_ratio:5.1f}x ({capture_frac_at_p1*100:.1f}% избытка, "
            f"каспов Фарея={farey_cusps_to_p1})"
        )

        hl_pairs_report.append({
            "prime": p_prime,
            "semiprime": N_semi,
            "factors": [p1, p2],
            "Q_before_lpf": Q_before,
            "Q_at_lpf": Q_hit,
            "Q_at_p2": Q_both,
            "normalized_diff_before_lpf": norm_diff_before,
            "exact_excess_semiprime": exact_excess_semi,
            "prime_excess_before_lpf": round(ps_prime[Q_before]["excess_over_prime_hyp"], 1),
            "semi_excess_before_lpf": round(ps_semi[Q_before]["excess_over_prime_hyp"], 1),
            "prime_excess_at_lpf": round(ps_prime[Q_hit]["excess_over_prime_hyp"], 1),
            "semi_excess_at_lpf": round(ps_semi[Q_hit]["excess_over_prime_hyp"], 1),
            "semi_excess_at_p2": round(ps_semi[Q_both]["excess_over_prime_hyp"], 1),
            "capture_fraction_at_lpf": round(capture_frac_at_p1, 4),
            "signal_to_noise_jump_at_lpf": round(jump_ratio, 2),
            "farey_cusps_up_to_lpf": farey_cusps_to_p1,
            "farey_ratio_over_N": round(farey_cusps_to_p1 / N_semi, 4),
        })

    dt = time.perf_counter() - t0
    print(f"  [Аппроксимация]    t=1/N: M_min ~ {a_invN:.4f} N ln N + ({b_invN:.2f}) (R^2={r2_invN:.6f})")
    print(f"                     saddle: M_min ~ {a_sad:.4f} N ln N + ({b_sad:.2f}) (R^2={r2_sad:.6f}) [{dt*1000:.1f} ms]")

    return {
        "modular_rescaling": {
            "max_rel_err": max_mod_rel_err,
            "sl2z_vs_direct_max_rel_err": sl2z_max_rel,
            "table": modular_rows,
        },
        "cauchy_integral": {
            "circle_t_eq_1_over_N": cauchy_t_invN,
            "circle_saddle_t_eq_2_over_piN": cauchy_saddle,
            "fit_t_invN_NlogN": {"a": round(a_invN, 6), "b": round(b_invN, 4), "r2": round(r2_invN, 6)},
            "fit_saddle_NlogN": {"a": round(a_sad, 6), "b": round(b_sad, 4), "r2": round(r2_sad, 6)},
        },
        "hardy_littlewood_major_arcs": {
            "singular_series_self_test_err_N10_Q500": round(hl_self_test_err, 6),
            "prime_vs_semiprime_pairs": hl_pairs_report,
        },
        "elapsed_ms": round(dt * 1000.0, 2),
    }


# =============================================================================
# ГЛАВНЫЙ ЗАПУСК И СОХРАНЕНИЕ ПРОТОКОЛА
# =============================================================================

def main():
    t_total_start = time.perf_counter()
    base_dir = os.path.dirname(os.path.abspath(__file__))

    part1, weight_enums = run_part1()
    part2 = run_part2(weight_enums)
    part3 = run_part3()

    total_sec = time.perf_counter() - t_total_start

    output = {
        "track": 68,
        "chapter": "11_prime_projections",
        "hypothesis": "G44",
        "title": "Тэта-Код МакВильямса, Дзета-функции Дюурсмы и голографический поворот T in GL_2",
        "self_tests_passed": True,
        "total_runtime_sec": round(total_sec, 4),
        "part1_codes_macwilliams_duursma": part1,
        "part2_construction_A_lattices_modular": part2,
        "part3_rescaling_cauchy_hardy_littlewood": part3,
    }

    out_path = os.path.join(base_dir, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 78)
    print(f"[SELF-TEST OK] ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ (0 ошибок). Время: {total_sec:.3f} с")
    print(f"Результаты сохранены в: {os.path.basename(out_path)}")
    print("=" * 78)


if __name__ == "__main__":
    main()
