<div align="center">

# `p-eq-np`
### 74 Ways **NOT** to Prove P = NP: An Interactive Autopsy in Pure Python

**English** · [Русский](README.ru.md) · [Polski](README.pl.md)

[![Python 3 Stdlib Only](https://img.shields.io/badge/python-3%20stdlib%20only-3776AB?style=flat-square&logo=python&logoColor=white)](#quick-start)
[![Experiments](https://img.shields.io/badge/verified%20experiments-74-2dd4a0?style=flat-square)](#the-12-chapter-causal-map)
[![False UNSAT](https://img.shields.io/badge/false%20UNSAT-0%25-2dd4a0?style=flat-square)](#methodology-anti-mirage-discipline)
[![License: MIT](https://img.shields.io/badge/license-MIT-58a6ff?style=flat-square)](LICENSE)

**[Explore the Interactive Atlas & 3 Playable Browser Mini-Labs (GitHub Pages)](https://lipchanskiy.github.io/p-eq-np/)**

</div>

---

> **Honest disclaimer up front:** No, this repository does **not** prove $P = NP$ (nor $P \neq NP$).
> Instead, it is a **zero-dependency, 100% runnable experimental laboratory** of **74 independent attacks** across mathematics, theoretical computer science, physics, biology, number theory, and 100 cross-disciplinary concepts — organized not as a messy diary, but as a **causal map of where every approach succeeds, where it breaks, and why each wall forced the next idea**.

Around $P$ vs $NP$ there is a massive gap: popular explanations stop at *"checking a Sudoku is easier than solving it"*, while academic papers are 60-page PDFs with zero runnable code. `p-eq-np` bridges that gap: every single barrier — from Macaulay linearization and LLL lattices to Valiant's `#_7` holographic miracle, Kikuchi matrices, Lovász matroid parity, Deutsch time loops, Ryan Williams' `MOD_6` collapse, exact `MCSP` on all 65,536 4-variable functions, `GCT` multiplicity obstructions, Babai's Graph Isomorphism split, Tropical `P ≠ NP`, and Razborov–Rudich's Natural Proofs cipher trap — can be **run on your laptop in seconds using nothing but standard Python 3**.

---

## The 12-Chapter Causal Map

Rather than listing 74 experiments in the order we happened to try them, the repository is structured as a **chain of deductions** — inspired by **Abraham Wald's failure autopsy** (focusing on where planes get hit, not just celebrating survivors):

```mermaid
flowchart TD
    C1["01. Smooth Algebra & Geometry<br/>Gauss, det, SDP, LLL, Valiant #7, Kikuchi, Lovász, CC-Proj"]
    C2["02. Dynamic Logic & Synthesis<br/>Res+F2, Alg-IPS, Domino FL2/FL3, 1-WL, Evolution, SDD"]
    C3["03. Structure, Crypto & Planarity<br/>XSL 4R, 32-bit Factoring, Tutte-46, 3DM Blossoms, WQO, Hybrid v2"]
    C4["04. Physics, Biology & Wild Models<br/>Spin Glasses, Sheaves, Slime Mold, 100 Sciences, Quantum, 4D, CTC, Magic-ZH"]
    C5["05. Abraham Wald Autopsy & 3 Meta-Barriers<br/>Relativization (25/25) · Natural Proofs (5/5 PRF Trap) · Algebrization (10/10)"]
    C6["06. The ONLY Unblocked Frontier Corridor<br/>Williams Fast-SAT & TC0-d2 · Hardness Magnification (MCSP) · GCT Multiplicities"]
    C7["07. The Next Horizon<br/>Babai GI (2-WL) · Tropical P != NP · Persistent Homology · Dimension Reduction"]
    C8["08. Subexponential #3-SAT & New Frontiers<br/>SWAP=I-2*singlet (ETH) · Unified Gauss-Deletion CSP · Determinant-PCP & IP2 Rigidity"]
    C9["09. Surgical Cross-Track Cocktails<br/>CC-Proj <-> GD · FL2* <-> GD x M08 (-63%!) · ZX+SDD+SWAP · Signed-PCA -> M04/4D"]
    C10["10. Decomposition & Simplification<br/>Backdoors & Component Shattering · Lagrangian Dual (117/117 0d) · Kernelization Zoo"]
    C11["11. Primes as Higher Projections & Hybrid Syntheses<br/>Riemann-Weil · Quasicrystal · Langlands GL2 · Theta-Codes (E8/Leech) · SWAP-Factor · Adelic vs Shor QFT"]
    C12["12. Unified Non-Abelian Curvature Theory<br/>Eclipse 1919 (W_max ~ Xi^1.567) · Donut/Funnel/Snap · Barrington Wormhole [A5,A5]=A5 · Curv-GPS (x121!)"]

    C1 -->|"Fixed-degree & non-Clifford walls"| C2
    C2 -->|"6-shield Diamond-3SAT Boss"| C3
    C3 -->|"Walls survive EVEN without expansion"| C4
    C4 -->|"Conservation of Complexity (3820x energy)"| C5
    C5 -->|"19/20 hypotheses blocked -> 1 narrow corridor"| C6
    C6 -->|"Inner locks: Newman, Locality Vise, Padding 0/5"| C7
    C7 -->|"One '-1' sign annihilates ghosts -> test crossing & F_p deletion!"| C8
    C8 -->|"Orthogonal blind spots -> fuse complementary engines!"| C9
    C9 -->|"Can we shatter or simplify the formula into independent pieces first?"| C10
    C10 -->|"What if primes themselves are a projection of a simpler higher object?"| C11
    C11 -->|"Can ONE Einstein-style principle unify all 70 walls — and survive falsification?"| C12
```

| Chapter | Core Question | Signature Breakthroughs | Fundamental Walls Exposed |
| :--- | :--- | :--- | :--- |
| **[`01_algebra_and_geometry/`](01_algebra_and_geometry/)** *(11 tracks)* | Can we smooth Boolean logic into equations, matrices, lattices, or polytopes? | Valiant `#_7` (`n=60`, $2^{60}$ states in **10.6 ms**); `HKM` Kikuchi (**−44.8%** on 3-XOR); exact Fourier–Motzkin `CC-Proj` (**0-branch UNSAT up to `Diamond(32)`** & `Grötzsch M4`, **26.4× stronger than PSD**) | `n=4, m=9` universal Macaulay ghost; $\dim \ge 2^{n-1}$ nilpotent barrier; LLL ball $B_1(\frac{1}{2},\frac{1}{2})$; MGI resultant $91=7\times 13$; Wagner–Möbius 12v super-blossom; Bulatov–Zhuk moat $\mathrm{MinBD}\ge 0.544n$ |
| **[`02_logic_and_synthesis/`](02_logic_and_synthesis/)** *(12 tracks)* | What if we synthesize new variables, symmetries, or rules dynamically? | `Alg-IPS` (**139,388×** matrix-pencil compression on `T∘AND₄/MAJ₃`, 0d); blind `1-WL` (`PHP₉` in **0c**, Ramsey `R(3,4)` **113×**); school domino `FL2/FL3` (`n=80` in 0d); `SDD` **22.9×** smaller on prisms | Cook's Double Barrier; `SMUS-ER` theorem (no Strassen trick on small `Diamond`); `SDD` Assembly Peak ($2^{0.245n}$ at 65% merge); Walsh–Hadamard spectral avalanche ($2^{-n/2}$) |
| **[`03_structure_crypto_planarity/`](03_structure_crypto_planarity/)** *(8 tracks)* | What if we strip real crypto/factoring, remove expansion (planar graphs), or change target? | **`HybridSolver v2` (`36/36` in `6.87s` — `11.7×` faster than CDCL)**; blind `XSL` (`4R SPN −97%`); 32-bit primality (`109 ms`); `Tutte-46` (`5.3 ms`) | **Catalan Meander Wall** ($\operatorname{rank}_{\mathbb{F}_2}=2^{m-1}$ even with zero expansion!); 3-XOR blossom interface; Monolithic Backbone Dome (`0/1266` easy bits); **100% MUS Antichain (`0/870`)** |
| **[`04_physics_biology_wild/`](04_physics_biology_wild/)** *(9 tracks)* | Can physics, quantum mechanics, 4D quaternions, biology, time loops, or 100 sciences cheat? | Survey Propagation (`n=1000` SAT `67%` vs `0%` CDCL); `Physarum` slime mold (`1139×` MUS contrast); `M08` martensite (`−50.5%` on Diamond UNSAT); `Magic-ZH` (`542×` on $t$-magic) | **Physical Conservation Law** (`×3820` analog energy, universal $\beta_{\text{arc}}\approx 0.071$); Extra-Dimension Fork ($d^*=3,4$ false zeros); Deutsch CTC `2^n` copy-tree; `2^{1.355n}` sign problem |
| **[`05_autopsy_and_metabarriers/`](05_autopsy_and_metabarriers/)** *(4 tracks)* | Why did **every** attack stall? Wald's Autopsy & the 3 Great Meta-Barriers | Live constructive proof of all 3 barriers: **Baker–Gill–Solovay (`25/25`)**, **Razborov–Rudich (`5/5` rulers blind on tiny `O(n)` PRF: `AUC≈0.50`)**, **Aaronson–Wigderson (`10/10`)** | 19 of 20 hypotheses structurally blocked by Relativization, Natural Proofs, or Algebrization — isolating the **single unblocked corridor** |
| **[`06_unblocked_frontier/`](06_unblocked_frontier/)** *(6 tracks)* | What happens when we storm all 3 lanes of the unblocked corridor? | Williams `MOD_6` (**9.14×** collapse) & Four-Russians (**226×**); **exact `MCSP` for all 65,536 4-var functions** (100% match with Knuth TAOCP 4A) + `MKtP` breaks PRF (`AUC=1.000`); explicit `GCT` multiplicity obstructions at `D=33` (`a=3 > sk=1`) | `MAJ∘MAJ` Newman common denominator (`m=4`, `±1` weights **469×** harder than 3-SAT); MCSP Locality Barrier Double Vise (`K ↓6554×` vs `FPR=99%`); **GCT padding crash `0/5`** (`sk ×5009` at `D=44`) + `GapP` sign problem (`2^{0.916D}`) |
| **[`07_next_horizon/`](07_next_horizon/)** *(4 tracks)* | What lies beyond — `GI`, Tropical `P ≠ NP`, Topology, & Decreasing Dimensions? | Babai's `Split-or-Johnson` verified on 22 hard graphs (`CFI`, `Chang`, `J(k,2)`); **Tropical `P ≠ NP`** (`5.18×10^{10}×` gap on `2DM` + **415× ghost annihilation by one `-1` sign**); exact `Tseitin` Betti theorem (`3998/3998` Euler checks) | **Rigidity Paradox** (`2-WL` 100% singletons = victory on `GI`, defeat on `Diamond-3SAT`); `Diamond` is `2.5–3×` *smoother* topologically than polynomial `3-XOR`; **U-shaped Dimensional Conservation Law** (`nD → 1D` tears `83%` of cube edges & trades $n$ for $0.90\cdot 2^n$ length) |
| **[`08_subexponential_and_new_frontiers/`](08_subexponential_and_new_frontiers/)** *(3 tracks)* | Can `SWAP = I − 2·singlet` break `ETH`, can one Gauss-deletion rule solve all P-CSPs, and can rank-1 determinants power PCP? | Exact `SWAP = I − 2·singlet` rank theorem (`row·col < 12^λ`, `20/20` `#3-SAT` verified!); **Unified `Gauss-Deletion`** crushes Lichter–Pago (`2 ms`), all 6 P-CSPs, raw `Grötzsch M4`, `Mycielski M5` (`302 ms`), & **`Diamond(36)` in 0d!**; Determinant-PCP catches half-cut cheaters in **3 queries (`85%`)** | Galactic ETH crossover ($n_{\text{cross}} \approx 10^{71}$ at step 1, $10^{1.33\times 10^9}$ for $2^{0.5n}$); `Gauss-Deletion(k=3)` stalls at `n=34–38` via `7 ≡ 1 (mod 2)` ghost tables; `IP₂` Walsh–Hadamard rigidity & `3-XOR=SWAP` `12×5` rectangle barrier |
| **[`09_cross_track_hybrids/`](09_cross_track_hybrids/)** *(4 tracks)* | What happens when we surgically fuse engines whose blind spots cancel each other? | **Superadditive `1+1>2` synergies!** `FL2* ↔ GD(k=3)` jumps to **`90%` (18/20) on `Diamond(42..48)` in 0d** & `FL2*+GD+M08` sets an **all-time CDCL record (`−61..−63%` conflicts, `3725×` on XOR hybrids!)**; `CC-Proj ↔ GD` crushes **`5/5` mutually-blind hybrids** & `Diamond(36) 3/3`; `ZX+SDD/SWAP` beats all 3 parents `12–21×` on mixed Clifford+Magic; `Signed-PCA` cuts `4D Quat-Div` steps `3.17×` | Synchronous bridge drying at `n≥38` (expander girth); invariant $\beta \approx 0.080$ on pure `Diamond`; `SWAP` breaks `d-DNNF` zero-pruning on pure 3-SAT; **Warm-Start Trap** on discrete `M04` (`+9.11` 1-RSB barrier vs `+0.20` ridge) |
| **[`10_decomposition_and_simplification/`](10_decomposition_and_simplification/)** *(3 tracks)* | Can we shatter a large NP problem into independent pieces or shrink it to a tiny kernel? | `CS-Cut` shatters `Tseitin-Prism V=32` at depth `4` (`323d` vs `CDCL TIMEOUT`) with **strictly linear `#SAT` without Gauss!**; **Lagrangian Dual `Block-DD`/`Mixed XOR+Block`** proves **`117/117` exact 0d UNSAT** (`Grötzsch M₄`, `Mycielski M₅ L*=1.088`, `PHP₅`, `Tseitin+3SAT` **5.7×**); **Kernelization Zoo** collapses `Tseitin-Prism`/trees/grids **`100%`**, speeds `Mini-SPN` **10.1×** & multipliers **6.2×** | **Incompressible Expander Core:** on `Diamond-3SAT`, strong backdoors are linear (`BD_2SAT = 0.514n`, `0` dynamic shatters), WJW pseudomarginals lock `Tree-DD = 0.000` (`w*(n) ≈ 0.4–0.5n`), and all 6 industrial SAT simplifiers delete **`0.00%` variables** for `n ≥ 24` (unique half-integral LP optimum $x \equiv \frac{1}{2}$ on `100%` of regular expanders) |
| **[`11_prime_projections/`](11_prime_projections/)** *(6 tracks)* | Are prime numbers a shadow of a higher object (waves, crystals, knots, $\mathrm{GL}_2$, theta-codes, charged SWAP-circuits, adelic flows)? | **500 Riemann zeros** (`2.2e-13`, `10/10` blind recovery from 16 prime powers); **Torquato Bragg peaks** (`2905.00`) + 4D torus (`0.63 pp` on LOS); **`95/95` (`100%`) $\mathrm{GL}_2$ Langlands** ($f_{11}\leftrightarrow E_{11}$) & `121` Borromean rings; **RH for 4/4 extremal codes (`10⁻¹⁶`)** & `200/200` $E_8$ / `100/100` Leech $\tau(n)$; **exact pure-Python Shor QFT (`12/12` in `1.14–1.51` runs!)** & `32.5×` MITM memory shrink | **Projection & Carry Conservation Laws:** Fourier uncertainty $0.515\,N\ln N$; Bragg $\equiv$ wheel; `2↑↑4` witness tower & Ramanujan knot expander; Cauchy aliasing $0.839\,N\ln N$ & Hardy–Littlewood blindness for all $Q < \operatorname{lpf}(N)$; **Carry-Chain Wall** ($\chi_{\max}=2^{b-1}$, `SWAP` explodes `1058×`); **Adelic Blindness** (`KL=MI=L*=0` on `76/76` layers) & Shor decoherence `SNR` $\propto \operatorname{sinc}^2(\eta)$ |
| **[`12_unified_curvature_theory/`](12_unified_curvature_theory/)** *(4 tracks)* | Can ONE Einstein-style principle (Non-Abelian Gluing Curvature) explain all 70 walls, survive falsification & build a faster solver? | **Eclipse 1919 Law:** universal **$W_{\max}\approx \Xi^{1.567}$** ($R^2=0.992$, `22–32×` smoother landscape, `46.7%` Borromean Massey triples & info lensing `−37.4%`!); **Barrington Wormhole:** `200/200` non-abelian $S_3, H_3(\mathbb{F}_3)$ expanders solved in **`0` branches** vs live $A_5$ 5-BP compiler (`174/174`); **Gravity GPS (`Curv-GPS + Gauss`)** crushes `CDCL+Gauss (VSIDS)` by **`22.6×–120.9×`** (`≥687×` vs Pure!) when $\phi \le 0.35$ & ranks `#1` on `M₄/M₅`! | **Refined Self-Closing Curvature Law:** naive $[H_1,H_2]\neq 0$ breaks via solvable wormholes ($S_3, H_3$) — true hardness starts at **$[G,G]=G$** (`360` self-similar commutators in $A_5$ vs `0` in $S_3/H_3$); `Diamond` seam is `0.68n` (`Seam==Random`); `Mini-SPN` phase-snaps at **$r^*=3$** (`ROBDD: 8→64/64`); `Curv-GPS` cleanly reverts to `1.00×` at homogeneous `CV(κ)=0` |

---

## Quick Start

**Zero dependencies.** Only Python 3.9+ standard library is required.

```bash
git clone https://github.com/lipchanskiy/p-eq-np.git
cd p-eq-np

# List all 74 experiments grouped by the 12 logical chapters
python3 run_lab.py --list

# Run 12 fast signature experiments (~80 seconds total)
python3 run_lab.py --showcase

# Run any individual experiment by ID or keyword
python3 run_lab.py 31          # Valiant's #_7 holographic miracle (n=60 in 10ms)
python3 run_lab.py swap-eth    # SWAP = I - 2*singlet #3-SAT crossing & galactic threshold
python3 run_lab.py tropical    # Tropical P != NP & 415x ghost annihilation by one minus sign
python3 run_lab.py metabarriers # Live BGS (25/25) + Razborov-Rudich PRF Trap + Algebrization
```

To open the interactive trilingual visualization (`EN | RU | PL`) with **3 playable browser mini-labs**, simply open [`docs/index.html`](docs/index.html) in any browser — or enable **GitHub Pages → Deploy from branch (`main`, `/docs`)**.

---

## Methodology: Anti-Mirage Discipline

Every single experiment in this repository obeys four strict rules:
1. **100% Verification (`0%` false UNSAT):** Every claimed SAT solution is checked clause-by-clause; every algebraic/LP UNSAT certificate is verified in exact rational `Fraction` arithmetic (Farkas duality) or exact finite-field / `int` algebra.
2. **The Anti-Mirage Benchmark (`Diamond-3SAT`):** Early experiments caught two classic traps that regularly fool ML-for-SAT studies — the *Polarity Mirage* (binomial $d^+ - d^-$ leaks giving fake `AUC = 0.83`, Chapter 02) and *Simpson's Paradox* (pooling different $n$, Chapter 04). All core claims are audited at **fixed $n$** on unplanted, strictly regular, polarity-balanced, rigid `Diamond-3SAT` ($d^+ \equiv d^- \equiv 6, |\mathrm{Aut}| = 1$).
3. **Abraham Wald's Principle:** We document *minimal counterexamples* and exact failure thresholds rather than hiding failures behind portfolio speedups.
4. **Pure Python 3 Stdlib Only:** Every simplex solver, Markowitz LU, Jacobi eigensolver, exact integer LLL, FKT Pfaffian, 2WL-CDCL, SDD compiler, FWHT, Murnaghan–Nakayama character engine, and ELZ persistent homology reducer is written transparently from scratch.

---

## Further Reading Inside the Repo
- Interactive Trilingual Atlas (`EN / RU / PL`) + Live Mini-Labs: [`docs/index.html`](docs/index.html)
- Complete Technical Research Log (74 tracks, 50 hypotheses Г1–Г50): [`RESEARCH_LOG.md`](RESEARCH_LOG.md)
- Russian README: [`README.ru.md`](README.ru.md) · Polish README: [`README.pl.md`](README.pl.md)
