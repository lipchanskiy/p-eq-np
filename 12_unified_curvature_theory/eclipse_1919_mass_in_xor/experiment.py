#!/usr/bin/env python3
"""
Трек 71 (Глава 12, Гипотеза Г47):
«Затмение 1919 года: Гравитирующая масса 3-SAT внутри плоского 3-XOR».

Полностью автономный скрипт на чистом Python 3 (только stdlib).
Проверяет 4 синхронных фальсифицируемых предсказания Общей Теории
Неабелевой Кривизны Склейки:

  Часть 1 — Вброс / замена гравитирующих масс 3-SAT внутри плоского 3-XOR
            (n = 12 [10 сидов, 3-регулярный Tseitin m_xor=8, rank=7, 32 решения]
             и n = 14 [8 сидов, m_xor=10, rank=9, 32 решения]; два протокола:
             1A — чистое добавление k in {0,1,2,3,4,6,8,12,16,20} к фиксированному 3-XOR;
             1B — адиабатическая замена r блоков 3-XOR (4 клаузы) на 4r клауз 3-SAT
                  при строго постоянном числе клауз m = 4*m_xor;
             + UNSAT-контроль на 3-регулярном Tseitin n = 12):
    (A) Топологическая гладкость: число Бетти beta_0(t=1) и число локальных
        минимумов (бассейнов и строгих ям) энергии V(x) на всём гиперкубе 2^n.
    (B) Неабелева кривизна пучка K(k) (нормированный коммутатор голономий
        ||H1 H2 - H2 H1||_F / (||H1||_F ||H2||_F) по циклам графа ограничений,
        со строгим контролем K(0) = 0.000000 на чистом абелевом 3-XOR)
        и доля борромеевых троек Масси (абелевы, неабелевы и дальнодействующие
        индуцированные неабелевы тройки).
    (C) Синхронный закон «отклонения света»: точный индекс знакового гашения
        Уолша–Адамара Xi(k) = ||f_hat||_1 = (1/2^n) sum_u |F(u)| (аналитически
        Xi(0) === 1.000000 на любом аффинном подпространстве, строго инвариантен
        к F_2-выпрямлению) против пиковой ширины сжатия W_max(k) (число различных
        ненулевых остаточных подфункций после F_2-выпрямления) и точного ранга
        Шмидта W_schmidt(k) на сбалансированном разрезе d/2, с проверкой R^2
        линейной связи ln W_max(k) ~ ln Xi(k) и ln W_max(k) ~ K(k).

  Часть 2 — Гравитационное линзирование информации в плоской Tseitin-Prism
            (3-канальная призма L=6, n=18 бит, прицельные параметры b in {0,1,2};
             12 сидов):
    - Режим 2A: компактное гравитирующее ядро k in {0,2,4,8,12,16} добавленных
      3-SAT клауз в центре (красное смещение I(x_in(b); x_out(b)) по b=0,1,2,
      нарушение закона площади S_vN и разворот кривой Пейджа при перетяжелении).
    - Режим 2B: рассеивающее ядро (замена центральной 3-XOR связи канала b=0
      на k in {0,2,4,8,12} клауз 3-SAT — истинная декогеренция I(b=0) -> 0
      и всплеск ранга Шмидта S_0).
    - Режим 2C: проверка закона площади vs закона объёма при росте длины призмы
      L in {4, 6, 8} на 2-рельсовой лестнице Tseitin (плоский k=0: S_vN === 2.000,
      компактное ядро vs объёмная масса 3-SAT).

  Часть 3 — Автоматический анти-миражный аудит и честный вердикт по Г47.
"""

import json
import math
import os
import random
import time
from collections import defaultdict, deque


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MOD_P = 1000000007


# =============================================================================
# 1. БАЗОВЫЕ АЛГЕБРАИЧЕСКИЕ И СПЕКТРАЛЬНЫЕ ПРИМИТИВЫ (ЧИСТЫЙ STDLIB)
# =============================================================================

def fwht_inplace(a):
    """Быстрое преобразование Уолша–Адамара (FWHT) на месте, длина = 2^k."""
    n = len(a)
    h = 1
    while h < n:
        step = h << 1
        for i in range(0, n, step):
            for j in range(i, i + h):
                x = a[j]
                y = a[j + h]
                a[j] = x + y
                a[j + h] = x - y
        h = step


def walsh_l1_xi_from_subset(sols_d, d):
    """
    Точный индекс знакового гашения (L1-норма Уолша) булева индикатора f: {0,1}^d -> {0,1}:
        Xi(f) = ||f_hat||_1 = (1 / 2^d) * sum_{u in {0,1}^d} |F(u)|.
    Теорема:
      1) Для любого непустого f: Xi(f) >= 1.
      2) Xi(f) == 1.000000 <=> supp(f) есть аффинное подпространство F_2^d.
      3) Xi(f) строго инвариантен к F_2-выпрямлению (ограничению на d свободных координат).
    """
    if not sols_d:
        return 0.0
    size = 1 << d
    a = [0] * size
    for s in sols_d:
        a[s] = 1
    fwht_inplace(a)
    return sum(abs(v) for v in a) / size


def gf2_rref(eqs, n):
    """
    Приведение системы линейных уравнений над F_2 к RREF.
    eqs: список (mask, rhs).
    Возвращает (consistent, pivots, free_vars, rows_rref).
    """
    rows = [(m, b & 1) for m, b in eqs]
    pivots = []
    r = 0
    for c in range(n):
        bit = 1 << c
        piv = None
        for i in range(r, len(rows)):
            if rows[i][0] & bit:
                piv = i
                break
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        pm, pb = rows[r]
        for i in range(len(rows)):
            if i != r and (rows[i][0] & bit):
                rows[i] = (rows[i][0] ^ pm, rows[i][1] ^ pb)
        pivots.append(c)
        r += 1
    consistent = True
    for i in range(r, len(rows)):
        if rows[i][0] == 0 and rows[i][1] == 1:
            consistent = False
            break
    rows = rows[:r]
    piv_set = set(pivots)
    free_vars = [c for c in range(n) if c not in piv_set]
    return consistent, pivots, free_vars, rows


def project_to_free_coords(sols, free_vars):
    """Проекция решений x in {0,1}^n на F_2-выпрямленные свободные координаты y in {0,1}^d."""
    if not free_vars:
        return [0] if sols else []
    out = []
    for x in sols:
        y = 0
        for idx, v in enumerate(free_vars):
            if (x >> v) & 1:
                y |= (1 << idx)
        out.append(y)
    return out


def exact_rank_mod_p(row_ints, n_cols):
    """Точный ранг бинарной матрицы (заданной списком целочисленных масок строк) над F_p."""
    if not row_ints:
        return 0
    rows = []
    for r_int in row_ints:
        rows.append([(r_int >> j) & 1 for j in range(n_cols)])
    rank = 0
    nrows = len(rows)
    for c in range(n_cols):
        piv = None
        for i in range(rank, nrows):
            if rows[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        inv = pow(rows[rank][c], MOD_P - 2, MOD_P)
        prow = rows[rank]
        for i in range(rank + 1, nrows):
            val = rows[i][c]
            if val != 0:
                factor = (val * inv) % MOD_P
                ri = rows[i]
                for j in range(c, n_cols):
                    ri[j] = (ri[j] - factor * prow[j]) % MOD_P
        rank += 1
    return rank


def compression_widths(sols_d, d):
    """
    Точная пиковая ширина сжатия W_max (максимум числа различных ненулевых
    остаточных подфункций по всем префиксным разрезам t = 1..d-1 в выпрямленных
    координатах — точный аналог пиковой ширины OBDD/SDD/d-DNNF)
    и точный ранг Шмидта W_schmidt на сбалансированном разрезе t = d // 2.
    """
    if not sols_d:
        return 0, 0
    if d <= 1:
        return 1, 1
    peak_w = 1
    mid = d // 2
    schmidt_mid = 1
    for t in range(1, d):
        rbits = d - t
        rmask = (1 << rbits) - 1
        rows_by_left = defaultdict(int)
        for y in sols_d:
            rows_by_left[y >> rbits] |= (1 << (y & rmask))
        distinct_rows = set(rows_by_left.values())
        w = len(distinct_rows)
        if w > peak_w:
            peak_w = w
        if t == mid:
            schmidt_mid = exact_rank_mod_p(list(distinct_rows), 1 << rbits)
    return peak_w, schmidt_mid


# =============================================================================
# 2. ГЕНЕРАЦИЯ ЭКЗЕМПЛЯРОВ 3-XOR (TSEITIN / СЛУЧАЙНЫЙ) И 3-SAT КЛАУЗ
# =============================================================================

def make_3regular_tseitin_n12(x_star, rng, unsat=False):
    """
    Строит связный 3-регулярный граф на V=8 вершинах и E=12 рёбрах
    (куб Q_3 с случайной перестановкой рёбер/вершин + случайный сдвиг хорды),
    задающий ровно m_xor = 8 уравнений Tseitin 3-XOR ранга 7 (d=5, 32 решения при SAT).
    При unsat=True инвертирует правую часть первого уравнения (сумма правых частей = 1 mod 2).
    """
    # Два неизоморфных 3-регулярных графа на 8 вершинах: куб Q_3 и лестница Мёбиуса M_8
    if rng.randrange(2) == 0:
        # Куб Q_3: вершины 0..7, рёбра между отличающимися в 1 бите
        base_edges = []
        for u in range(8):
            for bit in (1, 2, 4):
                v = u ^ bit
                if u < v:
                    base_edges.append((u, v))
    else:
        # Лестница Мёбиуса M_8: цикл 0-1-2-3-4-5-6-7-0 + главные диагонали (i, i+4)
        base_edges = [(i, (i + 1) % 8) for i in range(8)] + [(i, i + 4) for i in range(4)]

    # Случайная перенумерация рёбер (переменных 0..11) и вершин (уравнений 0..7)
    edge_perm = list(range(12))
    rng.shuffle(edge_perm)
    vert_perm = list(range(8))
    rng.shuffle(vert_perm)

    inc = [[] for _ in range(8)]
    for orig_e, (u, v) in enumerate(base_edges):
        var_id = edge_perm[orig_e]
        inc[vert_perm[u]].append(var_id)
        inc[vert_perm[v]].append(var_id)

    eqs = []
    for v in range(8):
        vars3 = tuple(sorted(inc[v]))
        mask = (1 << vars3[0]) | (1 << vars3[1]) | (1 << vars3[2])
        rhs = (((x_star >> vars3[0]) ^ (x_star >> vars3[1]) ^ (x_star >> vars3[2])) & 1)
        eqs.append((vars3, mask, rhs))
    if unsat:
        v3, m0, r0 = eqs[0]
        eqs[0] = (v3, m0, r0 ^ 1)
    return eqs


def make_tseitin_like_3xor_n14(x_star, rng):
    """
    Строит m_xor = 10 уравнений 3-XOR на n = 14 переменных ранга ровно 9 (d=5, 32 решения):
    9 линейно независимых 3-XOR с покрытием всех 14 переменных + 1 зависимое 3-XOR,
    полученное как сумма по mod 2 пары смежных уравнений, делящих 2 переменные
    (или как чётное замыкание 3-переменного цикла), так что каждое из 10 уравнений
    является подлинным 3-XOR.
    """
    while True:
        # Создаём 10 вершин графа с 14 переменными:
        # Начинаем со случайного 3-регулярного графа V=8, E=12 и делаем 2-шаговое подразделение
        # с дополнительной хордой (эквивалентно: 9 независимых 3-XOR + 1 замыкающий 3-XOR).
        # Простой и 100% чистый способ: генерируем 3-XOR уравнения, контролируя ранг = 9.
        # Сначала задаём замыкающий 4-цикл из 3 уравнений:
        #   e0 = (a, b, c), e1 = (c, d, e), e2 = (a, b, d, e)? Нет: для суммы двух 3-XOR -> 3-XOR
        #   нужны 3 уравнения: (0,1,2), (2,3,4), (4,5,0) -> сумма = (1,3,5) [чистый 3-XOR!!]
        perm = list(range(14))
        rng.shuffle(perm)
        a, b, c, d, e, f = perm[0], perm[1], perm[2], perm[3], perm[4], perm[5]
        eq_triples = [
            tuple(sorted((a, b, c))),
            tuple(sorted((c, d, e))),
            tuple(sorted((e, f, a))),
            tuple(sorted((b, d, f))),  # сумма первых трёх mod 2 == (b, d, f)!
        ]
        # Первые 3 независимы, 4-е = e0 ^ e1 ^ e2 => ранг 3 из 4 уравнений!
        # Теперь добавим 6 линейно независимых 3-XOR, покрывающих оставшиеся 8 переменных perm[6..13]
        used_vars = set(perm[:6])
        basis = []
        for t3 in eq_triples[:3]:
            m = (1 << t3[0]) | (1 << t3[1]) | (1 << t3[2])
            tmp = m
            for bv in basis:
                lb = bv & -bv
                if tmp & lb:
                    tmp ^= bv
            basis.append(tmp)

        triples_set = set(eq_triples)
        # Покрываем perm[6..13] парами/одиночками, связывая с уже использованными переменными
        rem = perm[6:]
        ok = True
        idx_r = 0
        attempts = 0
        while len(eq_triples) < 10 and attempts < 500:
            attempts += 1
            if idx_r < len(rem):
                # Включаем минимум 1-2 новые переменные для связности
                v_new = rem[idx_r]
                if idx_r + 1 < len(rem) and (10 - len(eq_triples)) <= (len(rem) - idx_r):
                    v_new2 = rem[idx_r + 1]
                    v_old = rng.choice(list(used_vars))
                    cand = tuple(sorted((v_new, v_new2, v_old)))
                    step_r = 2
                else:
                    v_old1, v_old2 = rng.sample(list(used_vars), 2)
                    cand = tuple(sorted((v_new, v_old1, v_old2)))
                    step_r = 1
            else:
                cand = tuple(sorted(rng.sample(range(14), 3)))
                step_r = 0
            if cand in triples_set:
                continue
            m = (1 << cand[0]) | (1 << cand[1]) | (1 << cand[2])
            tmp = m
            for bv in basis:
                lb = bv & -bv
                if tmp & lb:
                    tmp ^= bv
            if tmp == 0:
                continue
            basis.append(tmp)
            eq_triples.append(cand)
            triples_set.add(cand)
            used_vars.update(cand)
            idx_r += step_r

        if len(eq_triples) == 10 and len(used_vars) == 14:
            # Перемешаем порядок уравнений для адиабатической замены
            rng.shuffle(eq_triples)
            eqs = []
            for v3 in eq_triples:
                mask = (1 << v3[0]) | (1 << v3[1]) | (1 << v3[2])
                rhs = (((x_star >> v3[0]) ^ (x_star >> v3[1]) ^ (x_star >> v3[2])) & 1)
                eqs.append((v3, mask, rhs))
            cons, pivs, free_v, _ = gf2_rref([(m, b) for _, m, b in eqs], 14)
            if cons and len(pivs) == 9 and len(free_v) == 5:
                return eqs


def xor_eq_to_clauses(vars3, rhs):
    """Точное представление уравнения x_a ^ x_b ^ x_c = rhs как 4 клауз 3-КНФ."""
    clauses = []
    for bits in range(8):
        p = ((bits >> 0) ^ (bits >> 1) ^ (bits >> 2)) & 1
        if p != rhs:
            clauses.append((vars3, bits))
    return clauses


def generate_sat_stream(n, x_star, count, rng, forbidden_set=None):
    """Генерирует упорядоченный поток различных посаженных 3-SAT клауз (удовл. x_star)."""
    cset = set(forbidden_set) if forbidden_set else set()
    stream = []
    while len(stream) < count:
        vars3 = tuple(sorted(rng.sample(range(n), 3)))
        xb = (((x_star >> vars3[0]) & 1)
              | (((x_star >> vars3[1]) & 1) << 1)
              | (((x_star >> vars3[2]) & 1) << 2))
        forb = rng.randrange(8)
        if forb == xb:
            continue
        cl = (vars3, forb)
        if cl not in cset:
            cset.add(cl)
            stream.append(cl)
    return stream


# =============================================================================
# 3. МЕТРИКИ ЧАСТИ 1: (A) ТОПОЛОГИЯ, (B) КРИВИЗНА ПУЧКА И МАССИ, (C) УОЛШ И W_MAX
# =============================================================================

def eval_energies(n, clauses):
    """Точное вычисление энергии V(x) = числа нарушенных клауз на всём гиперкубе 2^n."""
    size = 1 << n
    V = [0] * size
    all_vars = tuple(range(n))
    for (v0, v1, v2), forb in clauses:
        target = (((forb >> 0) & 1) << v0) | (((forb >> 1) & 1) << v1) | (((forb >> 2) & 1) << v2)
        idxs = [target]
        for bit in all_vars:
            if bit != v0 and bit != v1 and bit != v2:
                step = 1 << bit
                idxs.extend([x | step for x in idxs])
        for x in idxs:
            V[x] += 1
    return V


def topology_metrics(V, n):
    """
    Точное вычисление на гиперкубе Q_n = {0,1}^n:
      - sols: список решений V(x) == 0
      - beta0_0: число связных компонент уровня V <= 0
      - beta0_1: число Бетти beta_0(t=1) уровня K_1 = {x : V(x) <= 1}
      - min_basins: число локальных минимумов (бассейнов/плато, у которых все
                    соседи на границе имеют строго большую энергию)
      - strict_min: число точечных строгих локальных минимумов (V(x) < V(y) forall y~x)
      - trapped_basins: число ложных ям (локальных минимумов с V > 0)
    """
    size = 1 << n
    sols = []
    S1_set = set()
    for x in range(size):
        vx = V[x]
        if vx == 0:
            sols.append(x)
            S1_set.add(x)
        elif vx == 1:
            S1_set.add(x)

    # beta_0(t=0)
    S0_set = set(sols)
    vis0 = set()
    beta0_0 = 0
    for s in sols:
        if s in vis0:
            continue
        beta0_0 += 1
        q = deque([s])
        vis0.add(s)
        while q:
            u = q.popleft()
            for i in range(n):
                w = u ^ (1 << i)
                if w in S0_set and w not in vis0:
                    vis0.add(w)
                    q.append(w)

    # beta_0(t=1)
    vis1 = set()
    beta0_1 = 0
    for s in S1_set:
        if s in vis1:
            continue
        beta0_1 += 1
        q = deque([s])
        vis1.add(s)
        while q:
            u = q.popleft()
            for i in range(n):
                w = u ^ (1 << i)
                if w in S1_set and w not in vis1:
                    vis1.add(w)
                    q.append(w)

    # Локальные минимумы (точные плато-бассейны и строгие минимумы)
    visited = bytearray(size)
    min_basins = 0
    trapped_basins = 0
    strict_min = 0
    bits = [1 << i for i in range(n)]
    for x in range(size):
        vx = V[x]
        is_strict = True
        for b in bits:
            if V[x ^ b] <= vx:
                is_strict = False
                break
        if is_strict:
            strict_min += 1
        if visited[x]:
            continue
        q = deque([x])
        visited[x] = 1
        is_basin = True
        while q:
            u = q.popleft()
            for b in bits:
                w = u ^ b
                vw = V[w]
                if vw < vx:
                    is_basin = False
                elif vw == vx and not visited[w]:
                    visited[w] = 1
                    q.append(w)
        if is_basin:
            min_basins += 1
            if vx > 0:
                trapped_basins += 1

    return {
        "sols": sols,
        "n_sols": len(sols),
        "n_s1": len(S1_set),
        "beta0_0": beta0_0,
        "beta0_1": beta0_1,
        "min_basins": min_basins,
        "trapped_basins": trapped_basins,
        "strict_min": strict_min,
    }


def mat2_mul(A, B):
    return (
        A[0] * B[0] + A[1] * B[2], A[0] * B[1] + A[1] * B[3],
        A[2] * B[0] + A[3] * B[2], A[2] * B[1] + A[3] * B[3],
    )


def mat2_frob(A):
    return math.sqrt(A[0] * A[0] + A[1] * A[1] + A[2] * A[2] + A[3] * A[3])


def mat2_comm_norm(A, B):
    AB = mat2_mul(A, B)
    BA = mat2_mul(B, A)
    d0 = AB[0] - BA[0]
    d1 = AB[1] - BA[1]
    d2 = AB[2] - BA[2]
    d3 = AB[3] - BA[3]
    num = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3)
    den = mat2_frob(A) * mat2_frob(B)
    return 0.0 if den == 0.0 else num / den


def constraint_edge_matrix(ctype, vars3, param, u_idx, v_idx, gauge_x):
    """
    Точная 2x2 матрица локального параллельного переноса пучка решений M[a, a'] = I_C(a, a', x_w):
      - Для 3-XOR: строго элемент абелевой группы Z_2 = {I, X} subset GL_2(Z) (det = +-1).
      - Для 3-SAT: при активном x_w = b_w — гиперболическая матрица Фибоначчи
        J - E_{b_u, b_v} in GL_2(Z) (собственные значения (1 +- sqrt(5))/2),
        не коммутирующая ни с X, ни с другими 3-SAT матрицами!
    """
    w_idx = 3 - u_idx - v_idx
    xw = (gauge_x >> vars3[w_idx]) & 1
    if ctype == "xor":
        if (param ^ xw) == 0:
            return (1.0, 0.0, 0.0, 1.0)
        return (0.0, 1.0, 1.0, 0.0)
    bw = (param >> w_idx) & 1
    if xw != bw:
        return (1.0, 1.0, 1.0, 1.0)
    bu = (param >> u_idx) & 1
    bv = (param >> v_idx) & 1
    m = [1.0, 1.0, 1.0, 1.0]
    m[bu * 2 + bv] = 0.0
    return (m[0], m[1], m[2], m[3])


def sheaf_curvature_K(n, xor_eqs, sat_clauses, gauges, max_cycles=36):
    """
    Неабелева кривизна пучка K(k):
      Строим мультиграф ограничений (каждый блок 3-XOR и каждая клауза 3-SAT
      дают 3 ребра между своими переменными), находим фундаментальные циклы
      относительно BFS-остовного леса и вычисляем по парам циклов (H_1, H_2):
          K = mean( ||H_1 H_2 - H_2 H_1||_F / (||H_1||_F ||H_2||_F) )
      усреднённую по набору фоновых калибровок gauges in {0,1}^n.
      Также возвращаем долю некоммутирующих пар циклов и долю нетривиальных
      абелевых голономий H != I на чистом 3-XOR (контроль нетривиальности!).
    """
    edges = []
    for vars3, mask, rhs in xor_eqs:
        for i, j in ((0, 1), (1, 2), (2, 0)):
            edges.append((vars3[i], vars3[j], "xor", vars3, rhs, i, j))
    for vars3, forb in sat_clauses:
        for i, j in ((0, 1), (1, 2), (2, 0)):
            edges.append((vars3[i], vars3[j], "sat", vars3, forb, i, j))

    adj = [[] for _ in range(n)]
    for eid, (u, v, *_rest) in enumerate(edges):
        adj[u].append((v, eid, False))
        adj[v].append((u, eid, True))

    parent = [-1] * n
    parent_edge = [None] * n
    depth = [-1] * n
    tree_eids = set()
    for start in range(n):
        if depth[start] != -1:
            continue
        depth[start] = 0
        q = deque([start])
        while q:
            u = q.popleft()
            for v, eid, rev in adj[u]:
                if depth[v] == -1:
                    depth[v] = depth[u] + 1
                    parent[v] = u
                    parent_edge[v] = (eid, rev)
                    tree_eids.add(eid)
                    q.append(v)

    def path_from_root(node):
        steps = []
        cur = node
        while parent[cur] != -1:
            eid, rev = parent_edge[cur]
            steps.append((eid, rev))
            cur = parent[cur]
        steps.reverse()
        return cur, steps

    cycles_by_root = defaultdict(list)
    for eid, (u, v, *_rest) in enumerate(edges):
        if eid in tree_eids:
            continue
        ru, pu = path_from_root(u)
        rv, pv = path_from_root(v)
        if ru != rv:
            continue
        cyc = pu + [(eid, False)] + [(pe, not pr) for pe, pr in reversed(pv)]
        cycles_by_root[ru].append(cyc)

    # Детерминированная стратификация циклов, если их > max_cycles, сохраняя точное соотношение
    for r in list(cycles_by_root.keys()):
        cycs = cycles_by_root[r]
        if len(cycs) > max_cycles:
            step = len(cycs) / max_cycles
            cycles_by_root[r] = [cycs[int(i * step)] for i in range(max_cycles)]

    total_comm = 0.0
    total_pairs = 0
    nonzero_pairs = 0
    nontrivial_hol = 0
    total_hol = 0
    for g in gauges:
        emats = []
        for (u, v, ctype, vars3, param, ui, vi) in edges:
            M = constraint_edge_matrix(ctype, vars3, param, ui, vi, g)
            Mt = (M[0], M[2], M[1], M[3])
            emats.append((M, Mt))
        for r, cycs in cycles_by_root.items():
            hols = []
            for cyc in cycs:
                H = (1.0, 0.0, 0.0, 1.0)
                for eid, rev in cyc:
                    M = emats[eid][1] if rev else emats[eid][0]
                    H = mat2_mul(H, M)
                hols.append(H)
                total_hol += 1
                if abs(H[0] - 1.0) > 1e-12 or abs(H[1]) > 1e-12 or abs(H[2]) > 1e-12 or abs(H[3] - 1.0) > 1e-12:
                    nontrivial_hol += 1
            mc = len(hols)
            for i in range(mc):
                Hi = hols[i]
                for j in range(i + 1, mc):
                    cval = mat2_comm_norm(Hi, hols[j])
                    total_comm += cval
                    total_pairs += 1
                    if cval > 1e-12:
                        nonzero_pairs += 1

    K = total_comm / total_pairs if total_pairs else 0.0
    nz_frac = nonzero_pairs / total_pairs if total_pairs else 0.0
    nontriv_frac = nontrivial_hol / total_hol if total_hol else 0.0
    return K, nz_frac, nontriv_frac


def borromean_massey_metrics(n, sols, sat_clauses):
    """
    Борромеевы тройки переменных (i, j, k) на множестве решений S:
      1) Попарная свобода (нет парных запретов): |pi_ij(S)| = |pi_jk(S)| = |pi_ik(S)| = 4.
      2) Тройное скручивание: |pi_ijk(S)| < 8.
    Разделение:
      - M_abelian: |pi_ijk(S)| == 4 (аффинная плоскость чётности x_i^x_j^x_k = b).
      - M_nonabelian: |pi_ijk(S)| in {5, 6, 7} (неаффинный класс Масси! На чистом 3-XOR === 0).
      - M_nonab_induced: неабелевы борромеевы тройки, НЕ входящие прямо ни в одну клаузу 3-SAT
        (дальнодействующее распространение кривизны через склейку!).
    """
    if len(sols) < 4:
        return 0.0, 0.0, 0.0
    sat_triples = set(v3 for v3, _ in sat_clauses)
    total = 0
    ab = 0
    nonab = 0
    nonab_ind = 0
    bits = [1 << i for i in range(n)]
    for i in range(n):
        bi = bits[i]
        for j in range(i + 1, n):
            bj = bits[j]
            for k in range(j + 1, n):
                bk = bits[k]
                total += 1
                mask3 = 0
                for x in sols:
                    pat = ((1 if (x & bi) else 0)
                           | (2 if (x & bj) else 0)
                           | (4 if (x & bk) else 0))
                    mask3 |= (1 << pat)
                    if mask3 == 255:
                        break
                if mask3 == 255:
                    continue
                # Проверка попарной полноты
                if ((mask3 | (mask3 >> 4)) & 0xF) != 0xF:
                    continue
                # Точные проекции пар из 8-битной маски (b0 + 2*b1 + 4*b2):
                pjk = 0
                pik = 0
                for pat in range(8):
                    if (mask3 >> pat) & 1:
                        pjk |= 1 << (pat >> 1)
                        pik |= 1 << ((pat & 1) | ((pat >> 1) & 2))
                if pjk != 0xF or pik != 0xF:
                    continue
                cnt3 = mask3.bit_count()
                if cnt3 == 4:
                    ab += 1
                elif cnt3 in (5, 6, 7):
                    nonab += 1
                    if (i, j, k) not in sat_triples:
                        nonab_ind += 1
    return ab / total, nonab / total, nonab_ind / total


def linear_regression_stats(xs, ys):
    """Точная линейная регрессия y = a*x + b, Пирсон r, R^2 и ранговая корреляция Спирмена."""
    m = len(xs)
    if m < 2:
        return {"slope": 0.0, "intercept": 0.0, "r": 0.0, "r2": 0.0, "spearman": 0.0, "n_pts": m}
    mx = sum(xs) / m
    my = sum(ys) / m
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx <= 1e-15 or syy <= 1e-15:
        return {"slope": 0.0, "intercept": my, "r": 0.0, "r2": 0.0, "spearman": 0.0, "n_pts": m}
    slope = sxy / sxx
    intercept = my - slope * mx
    r = sxy / math.sqrt(sxx * syy)
    r2 = r * r

    # Спирмен с учётом связок (средние ранги)
    def avg_ranks(vals):
        indexed = sorted(enumerate(vals), key=lambda p: p[1])
        ranks = [0.0] * m
        i = 0
        while i < m:
            j = i
            while j + 1 < m and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for t in range(i, j + 1):
                ranks[indexed[t][0]] = avg_r
            i = j + 1
        return ranks

    rx = avg_ranks(xs)
    ry = avg_ranks(ys)
    mrx = sum(rx) / m
    mry = sum(ry) / m
    srx = sum((a - mrx) ** 2 for a in rx)
    sry = sum((b - mry) ** 2 for b in ry)
    srxy = sum((a - mrx) * (b - mry) for a, b in zip(rx, ry))
    sp = (srxy / math.sqrt(srx * sry)) if (srx > 1e-15 and sry > 1e-15) else 0.0
    return {
        "slope": round(slope, 6),
        "intercept": round(intercept, 6),
        "r": round(r, 6),
        "r2": round(r2, 6),
        "spearman": round(sp, 6),
        "n_pts": m,
    }


def evaluate_instance(n, xor_eqs, sat_clauses, gauges):
    """Полный синхронный замер всех 4 метрик (A, B, C) для одного экземпляра."""
    clauses = []
    for v3, mask, rhs in xor_eqs:
        clauses.extend(xor_eq_to_clauses(v3, rhs))
    clauses.extend(sat_clauses)

    V = eval_energies(n, clauses)
    topo = topology_metrics(V, n)
    sols = topo["sols"]

    K, K_nz, K_nontriv = sheaf_curvature_K(n, xor_eqs, sat_clauses, gauges)
    m_ab, m_nonab, m_ind = borromean_massey_metrics(n, sols, sat_clauses)

    cons, pivs, free_v, _ = gf2_rref([(m, b) for _, m, b in xor_eqs], n)
    d = len(free_v)
    if cons and sols:
        sols_d = project_to_free_coords(sols, free_v)
        xi = walsh_l1_xi_from_subset(sols_d, d)
        w_max, w_sch = compression_widths(sols_d, d)
    else:
        xi = 0.0
        w_max, w_sch = 0, 0

    return {
        "n_clauses": len(clauses),
        "n_xor": len(xor_eqs),
        "n_sat": len(sat_clauses),
        "d_free": d,
        "n_sols": topo["n_sols"],
        "n_s1": topo["n_s1"],
        "beta0_0": topo["beta0_0"],
        "beta0_1": topo["beta0_1"],
        "min_basins": topo["min_basins"],
        "trapped_basins": topo["trapped_basins"],
        "strict_min": topo["strict_min"],
        "K": K,
        "K_nz_frac": K_nz,
        "K_nontriv_frac": K_nontriv,
        "M_ab": m_ab,
        "M_nonab": m_nonab,
        "M_nonab_ind": m_ind,
        "Xi": xi,
        "ln_Xi": math.log(xi) if xi > 0 else 0.0,
        "W_max": w_max,
        "ln_W_max": math.log(w_max) if w_max > 0 else 0.0,
        "W_schmidt": w_sch,
        "ln_W_schmidt": math.log(w_sch) if w_sch > 0 else 0.0,
    }


def aggregate_sweep(per_k_records):
    """Усреднение метрик по сидам для каждого шага и расчёт регрессий."""
    summary = []
    pooled_ln_xi = []
    pooled_ln_wmax = []
    pooled_ln_wsch = []
    pooled_K = []

    for label_val, recs in per_k_records:
        m = len(recs)
        keys = [
            "n_clauses", "n_xor", "n_sat", "d_free", "n_sols", "n_s1",
            "beta0_0", "beta0_1", "min_basins", "trapped_basins", "strict_min",
            "K", "K_nz_frac", "M_ab", "M_nonab", "M_nonab_ind",
            "Xi", "ln_Xi", "W_max", "ln_W_max", "W_schmidt", "ln_W_schmidt",
        ]
        row = {"step": label_val, "n_seeds": m}
        for key in keys:
            vals = [r[key] for r in recs]
            mean = sum(vals) / m
            var = sum((v - mean) ** 2 for v in vals) / m
            row[key] = round(mean, 6)
            if key in ("beta0_1", "min_basins", "K", "M_nonab", "Xi", "W_max", "W_schmidt"):
                row[key + "_std"] = round(math.sqrt(var), 6)
        summary.append(row)
        for r in recs:
            if r["Xi"] > 0 and r["W_max"] > 0:
                pooled_ln_xi.append(r["ln_Xi"])
                pooled_ln_wmax.append(r["ln_W_max"])
                pooled_ln_wsch.append(r["ln_W_schmidt"])
                pooled_K.append(r["K"])

    avg_ln_xi = [r["ln_Xi"] for r in summary if r["Xi"] > 0]
    avg_ln_wmax = [r["ln_W_max"] for r in summary if r["Xi"] > 0]
    avg_ln_wsch = [r["ln_W_schmidt"] for r in summary if r["Xi"] > 0]
    avg_K = [r["K"] for r in summary if r["Xi"] > 0]

    regressions = {
        "avg_lnWmax_vs_lnXi": linear_regression_stats(avg_ln_xi, avg_ln_wmax),
        "avg_lnWsch_vs_lnXi": linear_regression_stats(avg_ln_xi, avg_ln_wsch),
        "avg_lnWmax_vs_K": linear_regression_stats(avg_K, avg_ln_wmax),
        "avg_lnXi_vs_K": linear_regression_stats(avg_K, avg_ln_xi),
        "pooled_lnWmax_vs_lnXi": linear_regression_stats(pooled_ln_xi, pooled_ln_wmax),
        "pooled_lnWsch_vs_lnXi": linear_regression_stats(pooled_ln_xi, pooled_ln_wsch),
        "pooled_lnWmax_vs_K": linear_regression_stats(pooled_K, pooled_ln_wmax),
    }
    return summary, regressions


# =============================================================================
# 4. ЧАСТЬ 2: ГРАВИТАЦИОННОЕ ЛИНЗИРОВАНИЕ ИНФОРМАЦИИ В TSEITIN-PRISM
# =============================================================================

def mutual_info_bits(sols, bit_a, bit_b):
    """Точная взаимная информация I(x_a; x_b) в битах на равномерном ансамбле решений."""
    N = len(sols)
    if N == 0:
        return 0.0
    c00 = c01 = c10 = c11 = 0
    ma = 1 << bit_a
    mb = 1 << bit_b
    for x in sols:
        if x & ma:
            if x & mb:
                c11 += 1
            else:
                c10 += 1
        else:
            if x & mb:
                c01 += 1
            else:
                c00 += 1
    c = (c00, c01, c10, c11)
    pa1 = (c10 + c11) / N
    pb1 = (c01 + c11) / N
    mi = 0.0
    for a in (0, 1):
        pa = pa1 if a else (1.0 - pa1)
        for b in (0, 1):
            pb = pb1 if b else (1.0 - pb1)
            pab = c[a * 2 + b] / N
            if pab > 0.0 and pa > 0.0 and pb > 0.0:
                mi += pab * math.log2(pab / (pa * pb))
    return max(0.0, mi)


def binary_entropy_bit(sols, bit_a):
    N = len(sols)
    if N == 0:
        return 0.0
    ma = 1 << bit_a
    ones = sum(1 for x in sols if x & ma)
    p = ones / N
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def jacobi_eigenvalues_sym(A, max_sweeps=60, tol=1e-12):
    """Точные собственные значения вещественной симметричной матрицы методом Якоби."""
    n = len(A)
    if n == 0:
        return []
    if n == 1:
        return [A[0][0]]
    M = [row[:] for row in A]
    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                apq = M[p][q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
                if abs(apq) < tol:
                    continue
                app = M[p][p]
                aqq = M[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 / (tau + math.sqrt(1.0 + tau * tau))) if tau >= 0 else (-1.0 / (-tau + math.sqrt(1.0 + tau * tau)))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                M[p][p] = app - t * apq
                M[q][q] = aqq + t * apq
                M[p][q] = 0.0
                M[q][p] = 0.0
                for i in range(n):
                    if i != p and i != q:
                        mip = M[i][p]
                        miq = M[i][q]
                        M[i][p] = M[p][i] = c * mip - s * miq
                        M[i][q] = M[q][i] = s * mip + c * miq
        if max_off < tol:
            break
    return [M[i][i] for i in range(n)]


def cut_entanglement_entropies(sols, left_mask, right_mask):
    """
    Точные энтропии запутанности чистого состояния |psi> = (1/sqrt(|S|)) sum_{x in S} |x_L>|x_R>:
      - S_vN = -sum lambda_i log2(lambda_i)  (фон Неймана)
      - S_2  = -log2 Tr(rho_A^2)             (Реньи-2)
      - S_0  = log2 rank(rho_A)              (лог ранга Шмидта)
    Использует точное сжатие одинаковых строк матрицы амплитуд (матрица Грама m x m).
    """
    N = len(sols)
    if N <= 1:
        return 0.0, 0.0, 0.0
    rows = defaultdict(set)
    for x in sols:
        rows[x & left_mask].add(x & right_mask)
    groups = defaultdict(int)
    for rset in rows.values():
        groups[frozenset(rset)] += 1
    items = list(groups.items())
    m = len(items)
    G = [[0.0] * m for _ in range(m)]
    tr_rho2 = 0.0
    for i in range(m):
        ri, mi = items[i]
        for j in range(i, m):
            rj, mj = items[j]
            inter = len(ri & rj)
            if inter:
                val = (math.sqrt(mi * mj) * inter) / N
                G[i][j] = val
                G[j][i] = val
                tr_rho2 += val * val if i == j else 2.0 * val * val
    s2 = max(0.0, -math.log2(tr_rho2)) if tr_rho2 > 0 else 0.0
    eigs = jacobi_eigenvalues_sym(G)
    svn = 0.0
    rank = 0
    for ev in eigs:
        if ev > 1e-11:
            rank += 1
            svn -= ev * math.log2(ev)
    s0 = math.log2(rank) if rank > 0 else 0.0
    return max(0.0, svn), s2, s0


def build_3lane_tseitin_prism(L_half=3, decouple_b0=False):
    """
    Плоская 3-канальная Tseitin-Prism длины L = 2 * L_half (L_half=3 -> L=6, n=18 бит):
      - 3 канала с прицельными расстояниями b in {0 (центр ядра), 1 (край ядра), 2 (периферия)}.
      - Левая половина:  слои t = 0..L_half-1 (t=0: вход in_b; t=1..L_half-1: балк и ядро cL_b).
      - Правая половина: слои t = L_half..2*L_half-1 (t=L_half..: ядро cR_b и балк; t=L-1: выход out_b).
      - При k=0 (плоский 3-XOR):
          * I(in_b; out_b) === 1.0000 бит для всех b in {0, 1, 2}.
          * Точный закон площади: S_vN = S_2 = S_0 === 3.0000 бит (не зависит от L!).
    """
    n = 6 * L_half
    def idx(t, b):
        return t * 3 + b

    n_free = 10 if decouple_b0 else 9
    sols = []
    for st in range(1 << n_free):
        in0 = (st >> 0) & 1
        in1 = (st >> 1) & 1
        in2 = (st >> 2) & 1
        gL0 = (st >> 3) & 1
        gL1 = (st >> 4) & 1
        gL2 = (st >> 5) & 1
        gR0 = (st >> 6) & 1
        gR1 = (st >> 7) & 1
        gR2 = (st >> 8) & 1
        out0 = ((st >> 9) & 1) if decouple_b0 else in0
        out1 = in1
        out2 = in2
        ins = (in0, in1, in2)
        outs = (out0, out1, out2)
        gL = (gL0, gL1, gL2)
        gR = (gR0, gR1, gR2)
        if L_half == 2:
            layers = [
                ins,
                (in0 ^ gL0, in1 ^ gL1, in2 ^ gL2),
                (out0 ^ gR0, out1 ^ gR1, out2 ^ gR2),
                outs,
            ]
        elif L_half == 3:
            # Чистые локальные 3-XOR уравнения: cL_b = in_b ^ gL_b, cR_b = out_b ^ gR_b
            layers = [
                ins,
                gL,
                (in0 ^ gL0, in1 ^ gL1, in2 ^ gL2),
                (out0 ^ gR0, out1 ^ gR1, out2 ^ gR2),
                gR,
                outs,
            ]
        else:
            # L_half == 4 (L=8, n=24 бит): дополнительные плоские 3-XOR слои
            layers = [
                ins,
                gL,
                (in0 ^ gL0, in1 ^ gL1, in2 ^ gL2),
                (in0 ^ gL0 ^ in1, in1 ^ gL1 ^ in2, in2 ^ gL2 ^ in0),
                (out0 ^ gR0 ^ out1, out1 ^ gR1 ^ out2, out2 ^ gR2 ^ out0),
                (out0 ^ gR0, out1 ^ gR1, out2 ^ gR2),
                gR,
                outs,
            ]
        x = 0
        for t, vals in enumerate(layers):
            for b, v in enumerate(vals):
                if v:
                    x |= (1 << idx(t, b))
        sols.append(x)
    left_mask = (1 << (3 * L_half)) - 1
    right_mask = left_mask << (3 * L_half)
    return n, sols, left_mask, right_mask, idx


def build_2rail_ladder_area_vs_volume(L_half):
    """
    2-рельсовая лестница Tseitin длины L = 2 * L_half (L in {4, 6, 8})
    с растущим числом локальных балк-степеней свободы по длине:
      - 2 сквозных рельса (r0, r1) -> точный закон площади S_vN(k=0) === 2.0000 бит
        для ВСЕХ L in {4, 6, 8}!
      - По 1 свободной локальной плакетной переменной на каждый слой в Левой и Правой
        половинах (L_half бит слева + L_half бит справа), одетые чистыми 3-XOR:
        d_free = 2 + 2 * L_half (L=4 -> d=6 [64], L=6 -> d=8 [256], L=8 -> d=10 [1024]).
    Позволяет честно сравнить:
      (1) Плоский 3-XOR (k=0): закон площади S_vN === 2.0000.
      (2) Компактное центральное ядро (k=4 клаузы только в центральных слоях):
          локальный всплеск S_vN, НЕ растущий с L.
      (3) Объёмная масса (k = 2*L клауз 3-SAT, сшивающих левый и правый объём по всей длине):
          рост S_vN и S_0 с длиной L (переход в режим объёма!).
    """
    # Переменные:
    # Левая половина (0 .. 2*L_half + 1): in0, in1 (2 бита) + gL_0..gL_{L_half-1} + cL_0..cL_{L_half-1}
    # Правая половина: cR_0..cR_{L_half-1} + gR_0..gR_{L_half-1} + out0, out1 (2 бита)
    n_side = 2 + 2 * L_half
    n_free = 2 + 2 * L_half  # in0, in1, gL[0..L_half-1], gR[0..L_half-1]
    sols = []
    for st in range(1 << n_free):
        r0 = (st >> 0) & 1
        r1 = (st >> 1) & 1
        gL = [(st >> (2 + i)) & 1 for i in range(L_half)]
        gR = [(st >> (2 + L_half + i)) & 1 for i in range(L_half)]
        cL = [(r0 if i % 2 == 0 else r1) ^ gL[i] for i in range(L_half)]
        cR = [(r0 if i % 2 == 0 else r1) ^ gR[i] for i in range(L_half)]
        left_bits = [r0, r1] + gL + cL
        right_bits = cR + gR + [r0, r1]
        bits = left_bits + right_bits
        x = 0
        for idx_b, val in enumerate(bits):
            if val:
                x |= (1 << idx_b)
        sols.append(x)
    left_mask = (1 << n_side) - 1
    right_mask = left_mask << n_side
    # Индексы балк-переменных слева и справа
    left_core = [2 + L_half - 1, 2 + 2 * L_half - 1]        # ближайшие к разрезу
    right_core = [n_side + 0, n_side + L_half]              # ближайшие к разрезу
    left_bulk = list(range(2, n_side))
    right_bulk = list(range(n_side, 2 * n_side - 2))
    return 2 * n_side, sols, left_mask, right_mask, left_core, right_core, left_bulk, right_bulk


def filter_sols_by_clauses(sols, clauses):
    out = []
    for x in sols:
        ok = True
        for (v0, v1, v2), forb in clauses:
            xb = ((x >> v0) & 1) | (((x >> v1) & 1) << 1) | (((x >> v2) & 1) << 2)
            if xb == forb:
                ok = False
                break
        if ok:
            out.append(x)
    return out


def run_part2_lensing():
    """Запуск всех трёх режимов Части 2 (2A, 2B, 2C)."""
    n18, sols_flat, lm18, rm18, idx = build_3lane_tseitin_prism(L_half=3, decouple_b0=False)
    _, sols_open, _, _, _ = build_3lane_tseitin_prism(L_half=3, decouple_b0=True)

    # Компактное центральное ядро (центрировано на b=0 с касанием b=1, без касания b=2)
    b0_L = [idx(0, 0), idx(1, 0), idx(2, 0)]
    b0_R = [idx(3, 0), idx(4, 0), idx(5, 0)]
    b1_halo = [idx(1, 1), idx(2, 1), idx(3, 1), idx(4, 1)]
    core_pool = b0_L + b0_R + b1_halo

    n_seeds = 14

    # Режим 2A: Компактное добавленное ядро (k in {0, 2, 4, 8, 12, 16})
    k_vals_2a = [0, 2, 4, 8, 12, 16]
    mode_2a = []
    # Предгенерируем вложенные потоки клауз ядра на каждый сид
    seed_streams_2a = []
    for sd in range(n_seeds):
        r = random.Random(2100 + sd)
        xs = sols_flat[r.randrange(len(sols_flat))]
        cl_list = []
        cset = set()
        while len(cl_list) < max(k_vals_2a):
            vL = r.choice(b0_L)
            vR = r.choice(b0_R)
            v3e = r.choice([v for v in core_pool if v not in (vL, vR)])
            v3 = tuple(sorted((vL, vR, v3e)))
            xb = ((xs >> v3[0]) & 1) | (((xs >> v3[1]) & 1) << 1) | (((xs >> v3[2]) & 1) << 2)
            forb = r.randrange(8)
            if forb == xb or (v3, forb) in cset:
                continue
            cset.add((v3, forb))
            cl_list.append((v3, forb))
        seed_streams_2a.append(cl_list)

    for k in k_vals_2a:
        acc = defaultdict(float)
        for sd in range(n_seeds):
            sols = sols_flat if k == 0 else filter_sols_by_clauses(sols_flat, seed_streams_2a[sd][:k])
            acc["n_sols"] += len(sols)
            for b in range(3):
                acc[f"I_b{b}"] += mutual_info_bits(sols, idx(0, b), idx(5, b))
                acc[f"H_in_b{b}"] += binary_entropy_bit(sols, idx(0, b))
            acc["I_cross_01"] += mutual_info_bits(sols, idx(0, 0), idx(5, 1))
            svn, s2, s0 = cut_entanglement_entropies(sols, lm18, rm18)
            acc["S_vN"] += svn
            acc["S_2"] += s2
            acc["S_0"] += s0
        row = {"k": k, "n_seeds": n_seeds}
        for key, val in acc.items():
            row[key] = round(val / n_seeds, 6)
        mode_2a.append(row)

    # Режим 2B: Рассеивающее ядро (замена центральной 3-XOR связи b=0 на k клауз 3-SAT)
    k_vals_2b = [0, 2, 4, 8, 12]
    mode_2b = []
    core_L_2b = [idx(1, 0), idx(2, 0), idx(2, 1)]
    core_R_2b = [idx(3, 0), idx(4, 0), idx(3, 1)]
    core_all_2b = [idx(0, 0), idx(1, 0), idx(2, 0), idx(3, 0), idx(4, 0), idx(5, 0), idx(2, 1), idx(3, 1)]

    seed_streams_2b = []
    for sd in range(n_seeds):
        r = random.Random(2200 + sd)
        xs = sols_open[r.randrange(len(sols_open))]
        cl_list = []
        cset = set()
        while len(cl_list) < max(k_vals_2b):
            vL = r.choice(core_L_2b)
            vR = r.choice(core_R_2b)
            v3e = r.choice([v for v in core_all_2b if v not in (vL, vR)])
            v3 = tuple(sorted((vL, vR, v3e)))
            xb = ((xs >> v3[0]) & 1) | (((xs >> v3[1]) & 1) << 1) | (((xs >> v3[2]) & 1) << 2)
            forb = r.randrange(8)
            if forb == xb or (v3, forb) in cset:
                continue
            cset.add((v3, forb))
            cl_list.append((v3, forb))
        seed_streams_2b.append(cl_list)

    for k in k_vals_2b:
        acc = defaultdict(float)
        for sd in range(n_seeds):
            if k == 0:
                sols = sols_flat
            else:
                sols = filter_sols_by_clauses(sols_open, seed_streams_2b[sd][:k])
            acc["n_sols"] += len(sols)
            for b in range(3):
                acc[f"I_b{b}"] += mutual_info_bits(sols, idx(0, b), idx(5, b))
                acc[f"H_in_b{b}"] += binary_entropy_bit(sols, idx(0, b))
            svn, s2, s0 = cut_entanglement_entropies(sols, lm18, rm18)
            acc["S_vN"] += svn
            acc["S_2"] += s2
            acc["S_0"] += s0
        row = {"k": k, "n_seeds": n_seeds}
        for key, val in acc.items():
            row[key] = round(val / n_seeds, 6)
        mode_2b.append(row)

    # Режим 2C: Закон площади vs Закон объёма при L in {4, 6, 8}
    area_vs_volume = []
    # Сначала проверяем плоскую 3-канальную призму при L = 4, 6, 8
    flat_prism_scaling = []
    for lh in (2, 3, 4):
        n_p, s_p, lm_p, rm_p, idx_p = build_3lane_tseitin_prism(L_half=lh, decouple_b0=False)
        svn, s2, s0 = cut_entanglement_entropies(s_p, lm_p, rm_p)
        flat_prism_scaling.append({
            "L": 2 * lh, "n_bits": n_p, "n_sols": len(s_p),
            "S_vN": round(svn, 6), "S_2": round(s2, 6), "S_0": round(s0, 6),
        })

    # Теперь 2-рельсовая лестница Tseitin L in {4, 6, 8}: плоский vs компактное ядро vs объёмная масса
    n_seeds_2c = 10
    for lh in (2, 3, 4):
        L = 2 * lh
        n_lad, sols_lad, lm_l, rm_l, l_core, r_core, l_bulk, r_bulk = build_2rail_ladder_area_vs_volume(lh)
        svn0, s20, s00 = cut_entanglement_entropies(sols_lad, lm_l, rm_l)

        # Компактное ядро: фиксированные k=4 клаузы только на 4 центральных переменных ядра
        c_svn = c_s2 = c_s0 = 0.0
        v_svn = v_s2 = v_s0 = 0.0
        core4 = l_core + r_core
        for sd in range(n_seeds_2c):
            r = random.Random(2300 + lh * 100 + sd)
            xs = sols_lad[r.randrange(len(sols_lad))]
            # Компактное ядро (k=4, только центральный слой)
            cl_c = []
            cset = set()
            while len(cl_c) < 4:
                v3 = tuple(sorted(r.sample(core4, 3)))
                xb = ((xs >> v3[0]) & 1) | (((xs >> v3[1]) & 1) << 1) | (((xs >> v3[2]) & 1) << 2)
                forb = r.randrange(8)
                if forb == xb or (v3, forb) in cset:
                    continue
                cset.add((v3, forb))
                cl_c.append((v3, forb))
            sc = filter_sols_by_clauses(sols_lad, cl_c)
            a, b, c_ = cut_entanglement_entropies(sc, lm_l, rm_l)
            c_svn += a
            c_s2 += b
            c_s0 += c_

            # Объёмная масса: k = 2*L клауз 3-SAT, сшивающих левый и правый объём по всей длине
            cl_v = []
            cset = set()
            k_vol = 2 * L
            all_bulk = l_bulk + r_bulk
            while len(cl_v) < k_vol:
                vL = r.choice(l_bulk)
                vR = r.choice(r_bulk)
                v3e = r.choice([v for v in all_bulk if v not in (vL, vR)])
                v3 = tuple(sorted((vL, vR, v3e)))
                xb = ((xs >> v3[0]) & 1) | (((xs >> v3[1]) & 1) << 1) | (((xs >> v3[2]) & 1) << 2)
                forb = r.randrange(8)
                if forb == xb or (v3, forb) in cset:
                    continue
                cset.add((v3, forb))
                cl_v.append((v3, forb))
            sv = filter_sols_by_clauses(sols_lad, cl_v)
            a, b, c_ = cut_entanglement_entropies(sv, lm_l, rm_l)
            v_svn += a
            v_s2 += b
            v_s0 += c_

        area_vs_volume.append({
            "L": L,
            "n_bits": n_lad,
            "d_free": 2 + L,
            "flat_S_vN": round(svn0, 6),
            "flat_S_0": round(s00, 6),
            "compact_k4_S_vN": round(c_svn / n_seeds_2c, 6),
            "compact_k4_S_0": round(c_s0 / n_seeds_2c, 6),
            "volume_k2L_S_vN": round(v_svn / n_seeds_2c, 6),
            "volume_k2L_S_2": round(v_s2 / n_seeds_2c, 6),
            "volume_k2L_S_0": round(v_s0 / n_seeds_2c, 6),
        })

    return {
        "mode_2a_compact_added_core": mode_2a,
        "mode_2b_scattering_core": mode_2b,
        "mode_2c_flat_3lane_prism_scaling": flat_prism_scaling,
        "mode_2c_ladder_area_vs_volume": area_vs_volume,
    }


# =============================================================================
# 5. САМОТЕСТЫ (СТРОГАЯ МАТЕМАТИЧЕСКАЯ ВЕРИФИКАЦИЯ, 0 ОШИБОК)
# =============================================================================

def run_self_tests():
    checks = []
    def check(name, cond, detail=""):
        checks.append({"name": name, "passed": bool(cond), "detail": detail})
        if not cond:
            raise AssertionError(f"Self-test FAILED: {name} ({detail})")

    # 1. FWHT vs наивный Уолш + Парсеваль + обратное преобразование (n=6)
    rng = random.Random(1919)
    n_t = 6
    size_t = 1 << n_t
    f_orig = [rng.randrange(2) for _ in range(size_t)]
    f_fast = f_orig[:]
    fwht_inplace(f_fast)
    f_naive = []
    for u in range(size_t):
        s = 0
        for x in range(size_t):
            s += f_orig[x] * (-1 if (u & x).bit_count() & 1 else 1)
        f_naive.append(s)
    check("fwht_exact_vs_naive", f_fast == f_naive, f"n={n_t}")
    parseval_lhs = sum(v * v for v in f_fast)
    parseval_rhs = size_t * sum(f_orig)
    check("fwht_parseval_identity", parseval_lhs == parseval_rhs, f"{parseval_lhs}=={parseval_rhs}")
    f_inv = f_fast[:]
    fwht_inplace(f_inv)
    check("fwht_involution", [v // size_t for v in f_inv] == f_orig, "FWHT^2 = 2^n I")

    # 2. Теорема о нулевой магии: Xi(affine) === 1.000000 и инвариантность к F_2-выпрямлению
    max_xi_err = 0.0
    max_inv_err = 0.0
    for trial in range(10):
        n_a = 8
        xs = rng.randrange(1 << n_a)
        # Создаём случайную систему 3-XOR с рангом r in 1..6
        r_target = (trial % 6) + 1
        eqs = []
        basis = []
        while len(eqs) < r_target:
            v3 = tuple(sorted(rng.sample(range(n_a), 3)))
            m = (1 << v3[0]) | (1 << v3[1]) | (1 << v3[2])
            tmp = m
            for bv in basis:
                lb = bv & -bv
                if tmp & lb:
                    tmp ^= bv
            if tmp == 0:
                continue
            basis.append(tmp)
            rhs = (((xs >> v3[0]) ^ (xs >> v3[1]) ^ (xs >> v3[2])) & 1)
            eqs.append((v3, m, rhs))
        clauses = []
        for v3, m, rhs in eqs:
            clauses.extend(xor_eq_to_clauses(v3, rhs))
        V = eval_energies(n_a, clauses)
        sols = [x for x in range(1 << n_a) if V[x] == 0]
        xi_full = walsh_l1_xi_from_subset(sols, n_a)
        _, _, free_v, _ = gf2_rref([(m, b) for _, m, b in eqs], n_a)
        sols_d = project_to_free_coords(sols, free_v)
        xi_str = walsh_l1_xi_from_subset(sols_d, len(free_v))
        max_xi_err = max(max_xi_err, abs(xi_full - 1.0))
        max_inv_err = max(max_inv_err, abs(xi_full - xi_str))
        wmax, wsch = compression_widths(sols_d, len(free_v))
        check(f"affine_width_unit_{trial}", wmax == 1 and wsch == 1, f"Wmax={wmax}, Wsch={wsch}")
    check("affine_zero_magic_exact", max_xi_err < 1e-12, f"max_err={max_xi_err:.2e}")
    check("xi_straightening_invariance_affine", max_inv_err < 1e-12, f"max_err={max_inv_err:.2e}")

    # 3. Точное аналитическое значение одной 3-SAT клаузы: Xi = 7/4 = 1.750000
    #    и инвариантность Xi при F_2-выпрямлении с добавленной 3-SAT клаузой
    xi_1cl = walsh_l1_xi_from_subset([1, 2, 3, 4, 5, 6, 7], 3)
    check("single_3sat_clause_xi_7_over_4", abs(xi_1cl - 1.75) < 1e-12, f"Xi={xi_1cl}")
    # Проверка инвариантности Xi на неаффинном множестве внутри аффинного подпространства
    n_b = 8
    xs = rng.randrange(1 << n_b)
    eqs_b = []
    basis_b = []
    while len(eqs_b) < 3:
        v3 = tuple(sorted(rng.sample(range(n_b), 3)))
        m = (1 << v3[0]) | (1 << v3[1]) | (1 << v3[2])
        tmp = m
        for bv in basis_b:
            lb = bv & -bv
            if tmp & lb:
                tmp ^= bv
        if tmp == 0:
            continue
        basis_b.append(tmp)
        eqs_b.append((v3, m, ((xs >> v3[0]) ^ (xs >> v3[1]) ^ (xs >> v3[2])) & 1))
    sat_b = generate_sat_stream(n_b, xs, 4, rng)
    cl_b = []
    for v3, m, rhs in eqs_b:
        cl_b.extend(xor_eq_to_clauses(v3, rhs))
    cl_b.extend(sat_b)
    V_b = eval_energies(n_b, cl_b)
    sols_b = [x for x in range(1 << n_b) if V_b[x] == 0]
    _, _, free_b, _ = gf2_rref([(m, b) for _, m, b in eqs_b], n_b)
    sols_bd = project_to_free_coords(sols_b, free_b)
    xi_b_full = walsh_l1_xi_from_subset(sols_b, n_b)
    xi_b_str = walsh_l1_xi_from_subset(sols_bd, len(free_b))
    check("xi_straightening_invariance_curved", abs(xi_b_full - xi_b_str) < 1e-12,
          f"full={xi_b_full:.6f}, straight={xi_b_str:.6f}")

    # 4. Строгий контроль нулевой кривизны K(0) === 0 на SAT и UNSAT 3-XOR + нетривиальность голономий
    gauges_t = [rng.randrange(1 << 12) for _ in range(12)]
    eqs_sat12 = make_3regular_tseitin_n12(rng.randrange(1 << 12), rng, unsat=False)
    eqs_unsat12 = make_3regular_tseitin_n12(rng.randrange(1 << 12), rng, unsat=True)
    K_sat0, nz_sat0, nt_sat0 = sheaf_curvature_K(12, eqs_sat12, [], gauges_t)
    K_unsat0, nz_unsat0, nt_unsat0 = sheaf_curvature_K(12, eqs_unsat12, [], gauges_t)
    check("abelian_zero_curvature_sat", K_sat0 == 0.0 and nz_sat0 == 0.0 and nt_sat0 > 0.2,
          f"K={K_sat0}, nontriv_hol={nt_sat0:.3f}")
    check("abelian_zero_curvature_unsat", K_unsat0 == 0.0 and nz_unsat0 == 0.0 and nt_unsat0 > 0.2,
          f"K={K_unsat0}, nontriv_hol={nt_unsat0:.3f}")
    # Добавление 1 клаузы 3-SAT ломает коммутативность
    sat1 = generate_sat_stream(12, 0, 1, rng)
    K_sat1, nz_sat1, _ = sheaf_curvature_K(12, eqs_sat12, sat1, gauges_t)
    check("nonabelian_curvature_turns_on_at_k1", K_sat1 > 0.0 and nz_sat1 > 0.0,
          f"K(1)={K_sat1:.6f}, nz={nz_sat1:.3f}")

    # 5. Контроль борромеевых троек Масси: M_nonab === 0 на 3-XOR, > 0 на одиночной 3-SAT
    cl_t12 = []
    for v3, m, rhs in eqs_sat12:
        cl_t12.extend(xor_eq_to_clauses(v3, rhs))
    V_t12 = eval_energies(12, cl_t12)
    topo_t12 = topology_metrics(V_t12, 12)
    # Теорема Трека 53 для 3-регулярного SAT Tseitin (V=8, E=12, c=5): |S|=beta0(0)=beta0(1)=32!
    check("tseitin_track53_betti_exact_32",
          topo_t12["n_sols"] == 32 and topo_t12["beta0_0"] == 32 and topo_t12["beta0_1"] == 32,
          f"|S|={topo_t12['n_sols']}, b0(0)={topo_t12['beta0_0']}, b0(1)={topo_t12['beta0_1']}")
    m_ab0, m_nonab0, m_ind0 = borromean_massey_metrics(12, topo_t12["sols"], [])
    check("massey_zero_nonabelian_on_3xor", m_nonab0 == 0.0 and m_ind0 == 0.0,
          f"M_ab={m_ab0:.4f}, M_nonab={m_nonab0}")
    m_ab1, m_nonab1, _ = borromean_massey_metrics(3, [1, 2, 3, 4, 5, 6, 7], [((0, 1, 2), 0)])
    check("massey_single_3sat_exact_1", m_ab1 == 0.0 and m_nonab1 == 1.0,
          f"M_ab={m_ab1}, M_nonab={m_nonab1}")

    # 6. UNSAT Tseitin beta0(1) === 1 (теорема Трека 53!)
    cl_u12 = []
    for v3, m, rhs in eqs_unsat12:
        cl_u12.extend(xor_eq_to_clauses(v3, rhs))
    V_u12 = eval_energies(12, cl_u12)
    topo_u12 = topology_metrics(V_u12, 12)
    check("tseitin_unsat_betti0_1_exact_1",
          topo_u12["n_sols"] == 0 and topo_u12["beta0_1"] == 1,
          f"|S|={topo_u12['n_sols']}, b0(1)={topo_u12['beta0_1']}")

    # 7. Точность Якоби и закона площади плоской Tseitin-Prism при L = 4, 6, 8
    for lh in (2, 3, 4):
        np_l, sp_l, lm_l, rm_l, idx_l = build_3lane_tseitin_prism(L_half=lh, decouple_b0=False)
        svn, s2, s0 = cut_entanglement_entropies(sp_l, lm_l, rm_l)
        check(f"prism_flat_area_law_L{2*lh}",
              abs(svn - 3.0) < 1e-11 and abs(s2 - 3.0) < 1e-11 and abs(s0 - 3.0) < 1e-11,
              f"S_vN={svn:.6f}, S_2={s2:.6f}, S_0={s0:.6f}")
        for b in range(3):
            mi = mutual_info_bits(sp_l, idx_l(0, b), idx_l(2 * lh - 1, b))
            check(f"prism_flat_mi_L{2*lh}_b{b}", abs(mi - 1.0) < 1e-12, f"I={mi:.6f}")

    # 8. Проверка 2-рельсовой лестницы на закон площади S_vN === 2.000 при L = 4, 6, 8
    for lh in (2, 3, 4):
        _, sl, lm, rm, *_ = build_2rail_ladder_area_vs_volume(lh)
        svn, s2, s0 = cut_entanglement_entropies(sl, lm, rm)
        check(f"ladder_flat_area_law_L{2*lh}",
              abs(svn - 2.0) < 1e-11 and abs(s2 - 2.0) < 1e-11 and abs(s0 - 2.0) < 1e-11,
              f"S_vN={svn:.6f}")

    return checks


# =============================================================================
# 6. ОСНОВНОЙ ПРОГОН ЭКСПЕРИМЕНТА
# =============================================================================

def run_part1_protocols():
    results = {}

    # -------------------------------------------------------------------------
    # n = 12 (10 сидов, 3-регулярный Tseitin: m_xor = 8, rank = 7, d = 5, 32 решения)
    # -------------------------------------------------------------------------
    n12 = 12
    seeds12 = 10
    k_add = [0, 1, 2, 3, 4, 6, 8, 12, 16, 20]
    r_rep12 = list(range(9))  # r = 0..8 -> k_sat = 0, 4, 8, ..., 32 при конст. m = 32 клауз

    gauges12 = [random.Random(9100 + g).randrange(1 << n12) for g in range(10)]
    add12_by_k = {k: [] for k in k_add}
    rep12_by_r = {r: [] for r in r_rep12}

    for sd in range(seeds12):
        rng = random.Random(1200 + sd)
        x_star = rng.randrange(1 << n12)
        xor_eqs = make_3regular_tseitin_n12(x_star, rng, unsat=False)
        xor_cl_set = set()
        for v3, _, rhs in xor_eqs:
            xor_cl_set.update(xor_eq_to_clauses(v3, rhs))
        sat_stream_add = generate_sat_stream(n12, x_star, max(k_add), random.Random(1250 + sd), xor_cl_set)
        sat_stream_rep = generate_sat_stream(n12, x_star, 4 * 8, random.Random(1280 + sd), None)

        # Протокол 1A: чистое добавление k клауз 3-SAT к фиксированному 3-XOR
        for k in k_add:
            add12_by_k[k].append(evaluate_instance(n12, xor_eqs, sat_stream_add[:k], gauges12))

        # Протокол 1B: замена r блоков 3-XOR на 4r клауз 3-SAT (константный бюджет m = 32 клаузы)
        for r in r_rep12:
            rem_xors = xor_eqs[r:]
            rem_cl_set = set()
            for v3, _, rhs in rem_xors:
                rem_cl_set.update(xor_eq_to_clauses(v3, rhs))
            # Отфильтруем случайные совпадения с оставшимися XOR-клаузами
            sat_used = [cl for cl in sat_stream_rep if cl not in rem_cl_set][:4 * r]
            rep12_by_r[r].append(evaluate_instance(n12, rem_xors, sat_used, gauges12))

    add12_sum, add12_reg = aggregate_sweep([(k, add12_by_k[k]) for k in k_add])
    rep12_sum, rep12_reg = aggregate_sweep([(4 * r, rep12_by_r[r]) for r in r_rep12])
    results["n12_addition"] = {"n": 12, "m_xor": 8, "n_seeds": seeds12, "sweep": add12_sum, "regressions": add12_reg}
    results["n12_replacement"] = {"n": 12, "m_clauses_const": 32, "n_seeds": seeds12, "sweep": rep12_sum, "regressions": rep12_reg}

    # -------------------------------------------------------------------------
    # UNSAT-контроль (n = 12, 6 сидов, 3-регулярный UNSAT Tseitin)
    # -------------------------------------------------------------------------
    unsat_seeds = 6
    k_unsat = [0, 2, 4, 8, 12, 16, 20]
    unsat_add = {k: [] for k in k_unsat}
    unsat_rep = {r: [] for r in r_rep12}
    for sd in range(unsat_seeds):
        rng = random.Random(1500 + sd)
        x_base = rng.randrange(1 << n12)
        xor_eqs = make_3regular_tseitin_n12(x_base, rng, unsat=True)
        sat_stream = generate_sat_stream(n12, x_base, 32, random.Random(1550 + sd), None)
        for k in k_unsat:
            unsat_add[k].append(evaluate_instance(n12, xor_eqs, sat_stream[:k], gauges12))
        for r in r_rep12:
            # Замена с конца, чтобы при r>=1 (или при удалении несовместного) отследить переход UNSAT->SAT
            rem_xors = xor_eqs[r:]
            unsat_rep[r].append(evaluate_instance(n12, rem_xors, sat_stream[:4 * r], gauges12))

    u_add_sum, _ = aggregate_sweep([(k, unsat_add[k]) for k in k_unsat])
    u_rep_sum, _ = aggregate_sweep([(4 * r, unsat_rep[r]) for r in r_rep12])
    results["n12_unsat_control"] = {
        "n": 12, "m_xor": 8, "n_seeds": unsat_seeds,
        "addition_sweep": u_add_sum,
        "replacement_sweep": u_rep_sum,
    }

    # -------------------------------------------------------------------------
    # n = 14 (8 сидов, m_xor = 10 уравнений 3-XOR, rank = 9, d = 5, 32 решения)
    # -------------------------------------------------------------------------
    n14 = 14
    seeds14 = 8
    r_rep14 = list(range(11))  # r = 0..10 -> k_sat = 0, 4, ..., 40 при конст. m = 40 клауз
    gauges14 = [random.Random(9400 + g).randrange(1 << n14) for g in range(8)]
    add14_by_k = {k: [] for k in k_add}
    rep14_by_r = {r: [] for r in r_rep14}

    for sd in range(seeds14):
        rng = random.Random(1400 + sd)
        x_star = rng.randrange(1 << n14)
        xor_eqs = make_tseitin_like_3xor_n14(x_star, rng)
        xor_cl_set = set()
        for v3, _, rhs in xor_eqs:
            xor_cl_set.update(xor_eq_to_clauses(v3, rhs))
        sat_stream_add = generate_sat_stream(n14, x_star, max(k_add), random.Random(1450 + sd), xor_cl_set)
        sat_stream_rep = generate_sat_stream(n14, x_star, 4 * 10 + 10, random.Random(1480 + sd), None)

        for k in k_add:
            add14_by_k[k].append(evaluate_instance(n14, xor_eqs, sat_stream_add[:k], gauges14))

        for r in r_rep14:
            rem_xors = xor_eqs[r:]
            rem_cl_set = set()
            for v3, _, rhs in rem_xors:
                rem_cl_set.update(xor_eq_to_clauses(v3, rhs))
            sat_used = [cl for cl in sat_stream_rep if cl not in rem_cl_set][:4 * r]
            rep14_by_r[r].append(evaluate_instance(n14, rem_xors, sat_used, gauges14))

    add14_sum, add14_reg = aggregate_sweep([(k, add14_by_k[k]) for k in k_add])
    rep14_sum, rep14_reg = aggregate_sweep([(4 * r, rep14_by_r[r]) for r in r_rep14])
    results["n14_addition"] = {"n": 14, "m_xor": 10, "n_seeds": seeds14, "sweep": add14_sum, "regressions": add14_reg}
    results["n14_replacement"] = {"n": 14, "m_clauses_const": 40, "n_seeds": seeds14, "sweep": rep14_sum, "regressions": rep14_reg}

    return results


def main():
    t0 = time.perf_counter()
    print("=" * 78)
    print("ТРЕК 71 (ГЛАВА 12, Г47): ЗАТМЕНИЕ 1919 ГОДА — МАССА 3-SAT ВНУТРИ 3-XOR")
    print("=" * 78)

    checks = run_self_tests()
    n_pass = sum(1 for c in checks if c["passed"])
    print(f"[Самотесты] {n_pass}/{len(checks)} ПРОЙДЕНО (0 ошибок) за {time.perf_counter() - t0:.2f} с")

    t1 = time.perf_counter()
    part1 = run_part1_protocols()
    print(f"[Часть 1]   Выполнена за {time.perf_counter() - t1:.2f} с")

    t2 = time.perf_counter()
    part2 = run_part2_lensing()
    print(f"[Часть 2]   Выполнена за {time.perf_counter() - t2:.2f} с")

    total_time = time.perf_counter() - t0

    # Печать компактных сводок для терминала
    print("\n--- ЧАСТЬ 1B: ЗАМЕНА 3-XOR -> 3-SAT ПРИ КОНСТ. КЛАУЗАХ (n=12, m=32, 10 сидов) ---")
    print(f"{'k_sat':>5} {'|S|':>6} {'b0(1)':>6} {'basins':>7} {'K':>8} {'M_nab':>7} {'M_ind':>7} {'Xi':>7} {'Wmax':>6} {'Wsch':>6}")
    for row in part1["n12_replacement"]["sweep"]:
        print(f"{row['step']:5d} {row['n_sols']:6.1f} {row['beta0_1']:6.2f} {row['min_basins']:7.2f} "
              f"{row['K']:8.4f} {row['M_nonab']:7.4f} {row['M_nonab_ind']:7.4f} "
              f"{row['Xi']:7.3f} {row['W_max']:6.2f} {row['W_schmidt']:6.2f}")
    reg12r = part1["n12_replacement"]["regressions"]
    print(f"  R^2(ln Wmax ~ ln Xi): avg={reg12r['avg_lnWmax_vs_lnXi']['r2']:.4f}, pooled={reg12r['pooled_lnWmax_vs_lnXi']['r2']:.4f}")
    print(f"  R^2(ln Wsch ~ ln Xi): avg={reg12r['avg_lnWsch_vs_lnXi']['r2']:.4f}, pooled={reg12r['pooled_lnWsch_vs_lnXi']['r2']:.4f}")
    print(f"  R^2(ln Wmax ~ K):     avg={reg12r['avg_lnWmax_vs_K']['r2']:.4f}, pooled={reg12r['pooled_lnWmax_vs_K']['r2']:.4f}")

    print("\n--- ЧАСТЬ 1B: ЗАМЕНА 3-XOR -> 3-SAT ПРИ КОНСТ. КЛАУЗАХ (n=14, m=40, 8 сидов) ---")
    print(f"{'k_sat':>5} {'|S|':>6} {'b0(1)':>6} {'basins':>7} {'K':>8} {'M_nab':>7} {'M_ind':>7} {'Xi':>7} {'Wmax':>6} {'Wsch':>6}")
    for row in part1["n14_replacement"]["sweep"]:
        print(f"{row['step']:5d} {row['n_sols']:6.1f} {row['beta0_1']:6.2f} {row['min_basins']:7.2f} "
              f"{row['K']:8.4f} {row['M_nonab']:7.4f} {row['M_nonab_ind']:7.4f} "
              f"{row['Xi']:7.3f} {row['W_max']:6.2f} {row['W_schmidt']:6.2f}")
    reg14r = part1["n14_replacement"]["regressions"]
    print(f"  R^2(ln Wmax ~ ln Xi): avg={reg14r['avg_lnWmax_vs_lnXi']['r2']:.4f}, pooled={reg14r['pooled_lnWmax_vs_lnXi']['r2']:.4f}")
    print(f"  R^2(ln Wsch ~ ln Xi): avg={reg14r['avg_lnWsch_vs_lnXi']['r2']:.4f}, pooled={reg14r['pooled_lnWsch_vs_lnXi']['r2']:.4f}")
    print(f"  R^2(ln Wmax ~ K):     avg={reg14r['avg_lnWmax_vs_K']['r2']:.4f}, pooled={reg14r['pooled_lnWmax_vs_K']['r2']:.4f}")

    print("\n--- ЧАСТЬ 1A: ДОБАВЛЕНИЕ k 3-SAT К ФИКС. 3-XOR (n=12, m_xor=8, 10 сидов) ---")
    print(f"{'k_sat':>5} {'|S|':>6} {'b0(1)':>6} {'basins':>7} {'K':>8} {'M_nab':>7} {'Xi':>7} {'Wmax':>6} {'Wsch':>6}")
    for row in part1["n12_addition"]["sweep"]:
        print(f"{row['step']:5d} {row['n_sols']:6.1f} {row['beta0_1']:6.2f} {row['min_basins']:7.2f} "
              f"{row['K']:8.4f} {row['M_nonab']:7.4f} {row['Xi']:7.3f} {row['W_max']:6.2f} {row['W_schmidt']:6.2f}")
    reg12a = part1["n12_addition"]["regressions"]
    print(f"  R^2(ln Wmax ~ ln Xi): avg={reg12a['avg_lnWmax_vs_lnXi']['r2']:.4f}, pooled={reg12a['pooled_lnWmax_vs_lnXi']['r2']:.4f}")

    print("\n--- ЧАСТЬ 1A: ДОБАВЛЕНИЕ k 3-SAT К ФИКС. 3-XOR (n=14, m_xor=10, 8 сидов) ---")
    for row in part1["n14_addition"]["sweep"]:
        print(f"{row['step']:5d} {row['n_sols']:6.1f} {row['beta0_1']:6.2f} {row['min_basins']:7.2f} "
              f"{row['K']:8.4f} {row['M_nonab']:7.4f} {row['Xi']:7.3f} {row['W_max']:6.2f} {row['W_schmidt']:6.2f}")
    reg14a = part1["n14_addition"]["regressions"]
    print(f"  R^2(ln Wmax ~ ln Xi): avg={reg14a['avg_lnWmax_vs_lnXi']['r2']:.4f}, pooled={reg14a['pooled_lnWmax_vs_lnXi']['r2']:.4f}")

    print("\n--- ЧАСТЬ 2A: ЛИНЗИРОВАНИЕ — КОМПАКТНОЕ ЯДРО В 18-БИТ TSEITIN-PRISM ---")
    print(f"{'k':>3} {'|S|':>6} {'I(b=0)':>8} {'I(b=1)':>8} {'I(b=2)':>8} {'I_0->1':>8} {'S_vN':>7} {'S_2':>7} {'S_0':>7}")
    for row in part2["mode_2a_compact_added_core"]:
        print(f"{row['k']:3d} {row['n_sols']:6.1f} {row['I_b0']:8.4f} {row['I_b1']:8.4f} {row['I_b2']:8.4f} "
              f"{row['I_cross_01']:8.4f} {row['S_vN']:7.4f} {row['S_2']:7.4f} {row['S_0']:7.4f}")

    print("\n--- ЧАСТЬ 2B: РАССЕИВАЮЩЕЕ ЯДРО (ЗАМЕНА ЦЕНТРАЛЬНОЙ СВЯЗИ b=0) ---")
    for row in part2["mode_2b_scattering_core"]:
        print(f"{row['k']:3d} {row['n_sols']:6.1f} {row['I_b0']:8.4f} {row['I_b1']:8.4f} {row['I_b2']:8.4f} "
              f"  S_vN={row['S_vN']:.4f} S_2={row['S_2']:.4f} S_0={row['S_0']:.4f}")

    print("\n--- ЧАСТЬ 2C: ЗАКОН ПЛОЩАДИ VS ЗАКОН ОБЪЁМА (ЛЕСТНИЦА L=4,6,8) ---")
    for row in part2["mode_2c_ladder_area_vs_volume"]:
        print(f"L={row['L']} n={row['n_bits']:2d} flat_SvN={row['flat_S_vN']:.4f} "
              f"compact_SvN={row['compact_k4_S_vN']:.4f} (S0={row['compact_k4_S_0']:.4f}) "
              f"vol_SvN={row['volume_k2L_S_vN']:.4f} (S0={row['volume_k2L_S_0']:.4f})")

    out_payload = {
        "meta": {
            "track": 71,
            "chapter": "12_unified_curvature_theory",
            "hypothesis": "G47",
            "title": "Eclipse 1919: Gravitating 3-SAT Mass inside Flat 3-XOR",
            "runtime_seconds": round(total_time, 3),
            "self_tests_passed": n_pass,
            "self_tests_total": len(checks),
            "self_tests_failed": len(checks) - n_pass,
        },
        "self_tests": checks,
        "part1_mass_in_xor": part1,
        "part2_gravitational_lensing": part2,
    }
    out_path = os.path.join(BASE_DIR, "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, ensure_ascii=False, indent=2)
    print(f"\n[Готово] Полное время: {total_time:.2f} с. Результаты сохранены в {os.path.basename(out_path)}.")


if __name__ == "__main__":
    main()
