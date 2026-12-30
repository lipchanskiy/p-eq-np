<div align="center">

# `p-eq-np`
### 74 sposoby, jak **NIE** udowodnić P = NP: interaktywna autopsja w czystym Pythonie

[English](README.md) · [Русский](README.ru.md) · **Polski**

[![Python 3 Stdlib Only](https://img.shields.io/badge/python-3%20stdlib%20only-3776AB?style=flat-square&logo=python&logoColor=white)](#szybki-start)
[![Eksperymenty](https://img.shields.io/badge/zweryfikowane%20eksperymenty-74-2dd4a0?style=flat-square)](#logiczna-mapa-12-rozdziałów)
[![Fałszywe UNSAT](https://img.shields.io/badge/fałszywe%20UNSAT-0%25-2dd4a0?style=flat-square)](#dyscyplina-anty-mirażowa)
[![License: MIT](https://img.shields.io/badge/license-MIT-58a6ff?style=flat-square)](LICENSE)

**[Otwórz Interaktywny Atlas i 3 grywalne mini-laboratoria (GitHub Pages)](https://lipchanskiy.github.io/p-eq-np/?lang=pl)**

</div>

---

> **Szczere zastrzeżenie na start:** nie, to repozytorium **nie** dowodzi $P = NP$ (ani $P \neq NP$).
> Jest to natomiast **w 100% uruchamialne laboratorium bez żadnych zewnętrznych bibliotek**, obejmujące **74 niezależne podejścia** z matematyki, informatyki teoretycznej, fizyki, biologii, teorii liczb, 100 koncepcji z 10 nauk, projekcji liczb pierwszych oraz Zunifikowanej Teorii Nieabelowej Krzywizny Sklejania — ułożone nie w przypadkowej kolejności chronologicznej, lecz jako **mapa przyczynowo-skutkowa**: co zadziałało, o jaką ścianę się rozbiliśmy i dlaczego każda ściana wymusiła kolejny krok.

Wokół problemu $P$ vs $NP$ istnieje ogromna przepaść: artykuły popularnonaukowe kończą się na *„łatwiej sprawdzić Sudoku niż je rozwiązać”*, a prace naukowe to 60-stronicowe PDF-y bez jednej linijki kodu. `p-eq-np` zasypuje tę przepaść: każdą słynną barierę — od linearyzacji Macaulaya, krat LLL i holograficznego cudu Valianta `#_7`, przez macierze Kikuchiego, pętle czasowe Deutscha, kolaps `MOD_6` Williamsa, dokładny `MCSP` na wszystkich 65 536 funkcjach 4 zmiennych, wielokrotności `GCT`, przełom Babaia w `GI`, tropikalne `P ≠ NP` aż po pułapkę szyfrów Razborowa–Rudicha — możesz **uruchomić lokalnie w kilka sekund, używając wyłącznie standardowego Pythona 3**.

---

## Logiczna mapa 12 rozdziałów

Zainspirowana metodą **Abrahama Walda** (analizą miejsc, w których samoloty dostają trafienia, zamiast świętowania jedynie tych, które wróciły), struktura układa wszystkie 74 eksperymenty w przejrzysty łańcuch dedukcji:

```mermaid
flowchart TD
    C1["01. Gładka algebra i geometria<br/>Gauss, det, SDP, LLL, Valiant #7, Kikuchi, Lovász, CC-Proj"]
    C2["02. Dynamiczna logika i synteza<br/>Res+F2, Alg-IPS, Domino FL2/FL3, 1-WL, Ewolucja, SDD"]
    C3["03. Struktura, krypto i planarność<br/>XSL 4R, 32-bit faktoryzacja, Tutte-46, 3DM, WQO, Hybrid v2"]
    C4["04. Fizyka, biologia i dzikie modele<br/>Szkła spinowe, Snopy, Śluzowiec, 100 nauk, Kwanty, 4D, CTC, Magic-ZH"]
    C5["05. Autopsja Walda i 3 Wielkie Meta-Bariery<br/>Relatywizacja (25/25) · Natural Proofs (5/5 pułapka PRF) · Algebryzacja (10/10)"]
    C6["06. JEDYNY niezablokowany korytarz współczesnej nauki<br/>Williams i TC0-d2 · Lupa MCSP · Wielokrotności GCT"]
    C7["07. Następny horyzont<br/>Babai GI (2-WL) · Tropikalne P != NP · Homologia trwała · Redukcja wymiarów"]
    C8["08. Podwykładnicze #3-SAT i nowe granice<br/>SWAP=I-2*singlet (ETH) · Uniwersalny Gauss-CSP · Wyznacznikowy PCP i IP2"]
    C9["09. Chirurgiczne koktajle krzyżowe<br/>CC-Proj <-> GD · FL2* <-> GD x M08 (-63%!) · ZX+SDD+SWAP · Signed-PCA -> M04/4D"]
    C10["10. Dekompozycja i upraszczanie<br/>Backdoors i Shattering · Dualność Lagrange'a (117/117 0d) · Zoo jądrowania"]
    C11["11. Liczby pierwsze jako projekcje i nowe hybrydy<br/>Riemann–Weil · Kwazikryształ · Langlands GL2 · Theta-Kody (E8/Leech) · SWAP-Fakt. · Potok vs Shor QFT"]
    C12["12. Zunifikowana Teoria Nieabelowej Krzywizny<br/>Zaćmienie 1919 (W_max ~ Xi^1.567) · Pączek/Lejek/Zamek · Tunel Barringtona [A5,A5]=A5 · Curv-GPS (×121!)"]

    C1 -->|"Bariery stałego stopnia i nie-Cliffordowskiej magii"| C2
    C2 -->|"6-tarczowy Diamentowy Boss (3-SAT)"| C3
    C3 -->|"Ściany stoją NAWET bez ekspansji"| C4
    C4 -->|"Prawo zachowania złożoności (×3820 energii)"| C5
    C5 -->|"19/20 hipotez zablokowanych -> 1 wąski korytarz"| C6
    C6 -->|"Wewnętrzne zamki: Newman, imadło MCSP, padding 0/5"| C7
    C7 -->|"Jeden znak «−1» anihiluje duchy -> sprawdzamy skrzyżowania i F_p!"| C8
    C8 -->|"Ortogonalne martwe punkty -> łączymy dopełniające się silniki!"| C9
    C9 -->|"Czy można rozbić problem na niezależne części lub zredukować do jądra?"| C10
    C10 -->|"A gdyby same liczby pierwsze były projekcją ogólniejszej abstrakcji?"| C11
    C11 -->|"Czy JEDNO prawo w stylu Einsteina wyjaśni wszystkie 70 ścian i przetrwa testy?"| C12
```

| Rozdział | Kluczowe pytanie | Najważniejsze przełomy | Odsłonięte fundamentalne ściany |
| :--- | :--- | :--- | :--- |
| **[`01_algebra_and_geometry/`](01_algebra_and_geometry/)** *(11 ścieżek)* | Czy logikę boolowską da się wygładzić do równań, macierzy, krat lub wielościanów? | Cud Valianta `#_7` (`n=60`, $2^{60}$ stanów w **10.6 ms**); `HKM` Kikuchi (**−44.8%** na 3-XOR); dokładna projekcja Fouriera–Motzkina `CC-Proj` (**0 rozgałęzień aż do `Diamond(32)`** i `Grötzsch M4`, **26.4× silniejsza od PSD**) | Uniwersalny duch Macaulaya `n=4, m=9`; bariera $\dim \ge 2^{n-1}$; kula LLL $B_1(\frac{1}{2},\frac{1}{2})$; rugownik $91=7\times 13$; 12-wierzch. super-kwiat Wagnera–Möbiusa; fosa Bułatowa–Żuka $\mathrm{MinBD}\ge 0.544n$ |
| **[`02_logic_and_synthesis/`](02_logic_and_synthesis/)** *(12 ścieżek)* | A gdyby dynamicznie syntetyzować nowe zmienne, symetrie i reguły? | `Alg-IPS` (kompresja **139 388×** na `T∘AND₄/MAJ₃`, 0d); ślepe symetrie `1-WL` (`PHP₉` w **0c**, Ramsey `R(3,4)` **113×**); szkolne domino `FL2/FL3` (`n=80` w 0d); `SDD` **22.9×** mniejsze na pryzmach | Podwójna bariera Cooka; twierdzenie `SMUS-ER` (brak triku Strassena dla małych `Diamond`); szczyt składania `SDD` ($2^{0.245n}$ w 65% procesu); lawina spektralna Walsha–Hadamarda ($2^{-n/2}$) |
| **[`03_structure_crypto_planarity/`](03_structure_crypto_planarity/)** *(8 ścieżek)* | Co się stanie, gdy zdejmiemy krypto-obfuskację, usuniemy ekspansję (grafy planarne) lub zmienimy cel? | **`HybridSolver v2` (`36/36` w `6.87 s` — `11.7×` szybciej od CDCL)**; ślepy `XSL` (`4R SPN −97%`); pierwszość 32-bitowa (`109 ms`); `Tutte-46` (`5.3 ms`) | **Ściana meandrów Catalana** ($\operatorname{rank}_{\mathbb{F}_2}=2^{m-1}$ nawet przy zerowej ekspansji!); interfejs 3-XOR kwiatów 3DM; Monolityczna kopuła (`0/1266` łatwych bitów); **100% antyłańcuch MUS (`0/870`)** |
| **[`04_physics_biology_wild/`](04_physics_biology_wild/)** *(9 ścieżek)* | Czy fizyka, mechanika kwantowa, 4D-kwaterniony, biologia, pętle czasu lub 100 nauk potrafią oszukać ścianę? | `Survey Propagation` (`n=1000` SAT `67%` vs `0%` CDCL); śluzowiec `Physarum` (kontrast `1139×`); martenzyt `M08` (`−50.5%` na Diamond UNSAT); `Magic-ZH` (`542×` dla małej magii $t$) | **Fizyczne prawo zachowania złożoności** (`×3820` energii analogowej, uniwersalne $\beta_{\text{arc}}\approx 0.071$); rozwidlenie dodatkowego wymiaru ($d^*=3,4$); drzewo $2^n$ kopii CTC; problem znaku $2^{1.355n}$ |
| **[`05_autopsy_and_metabarriers/`](05_autopsy_and_metabarriers/)** *(4 ścieżki)* | Dlaczego **każdy** atak utknął? Autopsja Walda i 3 Wielkie Meta-Bariery | Konstruktywna weryfikacja w kodzie wszystkich 3 barier: **Baker–Gill–Solovay (`25/25`)**, **Razborow–Rudich (`5/5` miar ślepych wobec małego szyfru `PRF`: `AUC≈0.50`)**, **Aaronson–Wigderson (`10/10`)** | 19 z 20 hipotez strukturalnie zablokowanych przez Relatywizację, Natural Proofs lub Algebryzację — wyłoniony **jedyny niezablokowany korytarz** |
| **[`06_unblocked_frontier/`](06_unblocked_frontier/)** *(6 ścieżek)* | Co się dzieje przy szturmie wszystkich 3 ścieżek niezablokowanego korytarza? | Kolaps `MOD_6` Williamsa (**9.14×**) i metoda 4 Rosjan (**226×**); **dokładny `MCSP` dla wszystkich 65 536 funkcji `n=4`** (100% zgodności z tabelą Knutha) + `MKtP` łamie `PRF` (`AUC=1.000`); jawne przeszkody wielokrotności `GCT` przy `D=33` (`a=3 > sk=1`) | Wspólny mianownik Newmana w `MAJ∘MAJ` (`m=4`, równe wagi `±1` **469×** trudniejsze niż 3-SAT); „Podwójne imadło” bariery lokalności MCSP (`K ↓6554×` vs `FPR=99%`); **katastrofa paddingu GCT `0/5`** (`sk ×5009` dla `D=44`) + problem znaku `GapP` (`2^{0.916D}`) |
| **[`07_next_horizon/`](07_next_horizon/)** *(4 ścieżki)* | Co dalej — `GI`, tropikalne `P ≠ NP`, topologia dziur i redukcja wymiarów? | Dychotomia Babaia *Split-or-Johnson* na 22 trudnych grafach; **Tropikalne `P ≠ NP`** (luka `5.18×10^{10}×` na `2DM` + **anihilacja 415× duchów jednym znakiem `-1`**); dokładne tw. Bettiego dla `Tseitin` (`3998/3998` testów Eulera) | **Paradoks sztywności** (`100%` singletonów = zwycięstwo w `GI`, porażka w `Diamond-3SAT`); `Diamond` jest `2.5–3×` *gładszy* topologicznie niż wielomianowy `3-XOR`; **U-kształtne prawo zachowania wymiarów** ($n\text{D}\to 1\text{D}$ zrywa `83%` krawędzi i zamienia $n$ na długość $0.90\cdot 2^n$) |
| **[`08_subexponential_and_new_frontiers/`](08_subexponential_and_new_frontiers/)** *(3 ścieżki)* | Czy `SWAP = I − 2·singlet` łamie `ETH`, czy jedna reguła Gaussa rozwiązuje wszystkie P-CSP i jak wyznaczniki dają PCP? | Dokładna tożsamość `SWAP = I − 2·singlet` (`row·col < 12^λ`, `20/20` `#3-SAT`!); **Uniwersalny `Gauss-Deletion`** łamie Lichtera–Pago (`2 ms`), 6 klas P-CSP, surowe `Grötzsch M4`, `Mycielski M5` (`302 ms`) i **`Diamond(36)` w 0d!**; Wyznacznikowy PCP łapie oszusta w **3 zapytania (`85%`)** | Galaktyczny próg ETH ($n_{\text{cross}} \approx 10^{71}$ na kroku 1, $10^{1.33\times 10^9}$ dla $2^{0.5n}$); urwisko `Gauss-Deletion(k=3)` przy `n=34–38` (tabele-duchy `7 ≡ 1 mod 2`); sztywność `IP₂` i prostokąt `12×5` |
| **[`09_cross_track_hybrids/`](09_cross_track_hybrids/)** *(4 ścieżki)* | Co się stanie, gdy chirurgicznie połączymy silniki o dopełniających się martwych punktach? | **Superaddytywna synergia `1+1>2`!** `FL2* ↔ GD(k=3)` bierze **`90%` (18/20) na `Diamond(42..48)` w 0d**, a `FL2*+GD+M08` ustanawia **rekord CDCL (`−61..−63%` konfliktów, `3725×` na hybrydach XOR!)**; `CC-Proj ↔ GD` łamie **`5/5` wzajemnie ślepych hybryd** i `Diamond(36) 3/3`; `ZX+SDD/SWAP` bije wszystkich 3 rodziców `12–21×`; `Signed-PCA` skraca kroki `4D Quat-Div` `3.17×` | Synchroniczne wysychanie mostów dla `n≥38`; niezmienne $\beta \approx 0.080$ na czystym `Diamond`; `SWAP` psuje zerowanie `d-DNNF`; **Pułapka ciepłego startu** na dyskretnym `M04` (bariera `+9.11` w dolinie 1-RSB vs `+0.20`) |
| **[`10_decomposition_and_simplification/`](10_decomposition_and_simplification/)** *(3 ścieżki)* | Czy można rozbić duży problem NP na niezależne części albo zredukować go do małego jądra? | `CS-Cut` rozbija `Tseitin-Prism V=32` na głębokości `4` (`323d` vs `CDCL TIMEOUT`) z **ściśle liniowym `#SAT` bez Gaussa!**; **Dualność Lagrange'a** dowodzi **`117/117` dokładnych 0d UNSAT** (`Grötzsch M₄`, `Mycielski M₅ L*=1.088`, `PHP₅`, `Tseitin+3SAT` **5.7×**); **Zoo jądrowania** zwija `Tseitin-Prism`/drzewa/siatki w **`100%`**, przyspiesza `Mini-SPN` **10.1×** i mnożniki **6.2×** | **Nieściśliwe jądro ekspandera:** na `Diamond-3SAT` silne backdoory są liniowe (`BD_2SAT = 0.514n`, `0` dynamicznych rozbić), pseudomarginały WJW blokują `Tree-DD = 0.000` (`w*(n) ≈ 0.4–0.5n`), a wszystkie 6 reguł SAT usuwa **`0.00%` zmiennych** dla `n ≥ 24` (jedyne półcałkowite optimum LP $x \equiv \frac{1}{2}$ na `100%` regularnych ekspanderów) |
| **[`11_prime_projections/`](11_prime_projections/)** *(6 ścieżek)* | Czy liczby pierwsze są cieniem wyższej abstrakcji (fale, kryształy, węzły, $\mathrm{GL}_2$, theta-kody, sieci SWAP, potoki adelowe)? | **500 zer Riemanna** (`2.2e-13`, `10/10` z 16 potęg pierwszych); **piki Torquato** (`2905.00`) + torus 4D (`0.63 pp` na LOS); **`95/95` (`100%`) Langlands $\mathrm{GL}_2$** ($f_{11}\leftrightarrow E_{11}$) i `121` pierścieni Boromeusza; **RH dla 4/4 kodów (`10⁻¹⁶`)** + `200/200` $E_8$ i `100/100` Leech $\tau(n)$; **dokładny Shor `QFT` (`12/12` w `1.14–1.51` próby!)** i `32.5×` kompresja pamięci `MITM` | **Prawa zachowania projekcji i przeniesień:** Fourier $0.515\,N\ln N$; Bragg $\equiv$ koło; wieża `2↑↑4` i ekspander Ramanujana; aliasing Cauchy'ego $0.839\,N\ln N$ i ślepota Hardy'ego–Littlewooda dla $Q < \operatorname{lpf}(N)$; **Bariera Przeniesień** ($\chi_{\max}=2^{b-1}$, `SWAP` gorszy `1058×`); **Ślepota Adelowa** (`KL=MI=L*=0` na `76/76` warstwach) i dekoherencja Shora $\operatorname{sinc}^2(\eta)$ |
| **[`12_unified_curvature_theory/`](12_unified_curvature_theory/)** *(4 ścieżki)* | Czy JEDNO prawo w stylu Einsteina (Nieabelowa Krzywizna Sklejania) wyjaśnia wszystkie 70 ścian, przetrwa falsyfikację i przyspieszy solver? | **Prawo Zaćmienia 1919:** uniwersalne **$W_{\max}\approx \Xi^{1.567}$** ($R^2=0.992$, wygładzenie `22–32×`, `46.7%` trójek Masseya i soczewkowanie `−37.4%`!); **Tunel Barringtona:** `200/200` nieabelowych ekspanderów $S_3, H_3(\mathbb{F}_3)$ w **`0` rozgałęzień** vs żywy kompilator $A_5$ (`174/174`); **GPS Grawitacyjny (`Curv-GPS + Gauss`)** bije `CDCL+Gauss (VSIDS)` **`22.6×–120.9×`** (`≥687×` vs Pure!) przy $\phi\le 0.35$ i `#1` na `M₄/M₅`! | **Uściślone prawo samodomkniętej krzywizny:** naiwne $[H_1,H_2]\neq 0$ pada przez tunele rozwiązalne ($S_3, H_3$) — czarna dziura zaczyna się w **$[G,G]=G$** (`360` komutatorów w $A_5$ vs `0` w $S_3/H_3$); szew `Diamond` to `0.68n` (`Seam==Random`); `Mini-SPN` zatrzaskuje się dokładnie przy **$r^*=3$** (`ROBDD: 8→64/64`); dla jednorodnego `CV(κ)=0` GPS wraca do `1.00×` |

---

## Szybki start

**Zero zewnętrznych zależności.** Wymagany jest wyłącznie standardowy Python 3.9+.

```bash
git clone https://github.com/lipchanskiy/p-eq-np.git
cd p-eq-np

# Wyświetl wszystkie 74 eksperymenty pogrupowane w 12 logicznych rozdziałów
python3 run_lab.py --list

# Uruchom 12 szybkich eksperymentów pokazowych (~80 sekund łącznie)
python3 run_lab.py --showcase

# Uruchom dowolny eksperyment po numerze lub nazwie
python3 run_lab.py 31           # Holograficzny cud Valianta #_7 (n=60 w 10 ms)
python3 run_lab.py swap-eth     # SWAP = I - 2*singlet #3-SAT i galaktyczny próg ETH
python3 run_lab.py tropical     # Tropikalne P != NP i anihilacja 415x duchów jednym minusem
python3 run_lab.py metabarriers # Żywe BGS (25/25) + pułapka Razborowa-Rudicha + Algebryzacja
```

Aby uruchomić interaktywny trójjęzyczny atlas (**EN | RU | PL**) z **3 grywalnymi mini-laboratoriami w przeglądarce**, wystarczy otworzyć [`docs/index.html`](docs/index.html) (lub włączyć **GitHub Pages → Deploy from branch `main`, `/docs`**).

---

## Dyscyplina anty-mirażowa

Każdy eksperyment w tym repozytorium spełnia cztery rygorystyczne zasady:
1. **100% weryfikacji (`0%` fałszywych UNSAT):** każde rozwiązanie SAT jest sprawdzane klauzula po klauzuli; każdy certyfikat UNSAT jest weryfikowany w dokładnej arytmetyce wymiernej `Fraction` (dualność Farkasa) lub dokładnej algebrze ciał skończonych.
2. **Wzorzec bez przecieków (`Diamond-3SAT`):** podczas badań złapaliśmy i obnażyliśmy dwie klasyczne pułapki mylące publikacje ML-for-SAT — *Miraż polaryzacji* (`AUC = 0.83` z nierównowagi $d^+ - d^-$) i *Paradoks Simpsona*. Wszystkie kluczowe testy odbywają się przy ustalonym $n$ na ściśle regularnym, zbalansowanym i sztywnym `Diamond-3SAT` ($d^+ \equiv d^- \equiv 6, |\mathrm{Aut}| = 1$).
3. **Zasada Abrahama Walda:** dokumentujemy minimalne kontrprzykłady i dokładne progi załamania zamiast ukrywać je za przyspieszeniem na łatwych instancjach.
4. **Wyłącznie czysty Python 3 stdlib:** sympleks z LU Markowitza, Jacobi, całkowitoliczbowy LLL, Pfaffian FKT, 2WL-CDCL, kompilator SDD, FWHT, silnik charakterów Murnaghana–Nakayamy oraz reduktor homologii trwałej ELZ zostały napisane od zera.

---

## Więcej w repozytorium
- Interaktywny trójjęzyczny atlas (`EN / RU / PL`) + mini-laboratoria: [`docs/index.html`](docs/index.html)
- Pełny dziennik techniczny (74 ścieżki, 50 hipotez Г1–Г50): [`RESEARCH_LOG.md`](RESEARCH_LOG.md)
- Wersja angielska: [`README.md`](README.md) · Wersja rosyjska: [`README.ru.md`](README.ru.md)
