#!/usr/bin/env python3
"""
p-eq-np — Interactive Experiment Runner (Pure Python 3, zero external dependencies).

Usage:
  python3 run_lab.py --list                List all 12 chapters and 74 experiments
  python3 run_lab.py --chapter 01          List experiments in a specific chapter
  python3 run_lab.py --showcase            Run 12 fast signature experiments (~80s total)
  python3 run_lab.py <id_or_slug>          Run any single experiment (e.g., 31, 52, valiant)
"""

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))

CHAPTERS = [
    ("01_algebra_and_geometry", "01. Smooth Algebra, Determinants, Lattices & Polytopes"),
    ("02_logic_and_synthesis", "02. Dynamic Logic, Blind Synthesis, Evolution & Knowledge Compilation"),
    ("03_structure_crypto_planarity", "03. Breaking Structure, Crypto, Planarity & Changing Targets"),
    ("04_physics_biology_wild", "04. Physics, Higher Dimensions, Biology, 100 Sciences & Time Loops"),
    ("05_autopsy_and_metabarriers", "05. Failure Autopsy (Abraham Wald) & The 3 Great Meta-Barriers"),
    ("06_unblocked_frontier", "06. Assaulting the ONLY Unblocked Corridor in Complexity Theory"),
    ("07_next_horizon", "07. The Next Horizon: Babai GI, Tropical P != NP, TDA & Dimension Reduction"),
    ("08_subexponential_and_new_frontiers", "08. Subexponential #3-SAT, Unified Gauss-CSP & Determinant-PCP"),
    ("09_cross_track_hybrids", "09. Surgical Cross-Track Cocktails (Superadditive Synergies & Traps)"),
    ("10_decomposition_and_simplification", "10. Decomposition & Simplification (Backdoors, Lagrangian Dual & Kernelization)"),
    ("11_prime_projections", "11. Primes as Projections (Riemann-Weil, Adelic Quasicrystal, Knots & Langlands GL2)"),
    ("12_unified_curvature_theory", "12. Unified Non-Abelian Curvature Theory (Eclipse 1919, Barrington Wormhole & Curv-GPS)"),
]

# (id, chapter, slug, script_relpath, title, is_showcase)
EXPERIMENTS = [
    # Chapter 01
    (1,  "01_algebra_and_geometry", "macaulay",    "01_algebra_and_geometry/path1_linearization/experiment.py", "Macaulay & PC_d Linearization (n=4, m=9 universal ghost)", False),
    (2,  "01_algebra_and_geometry", "determinant", "01_algebra_and_geometry/path2_determinant/experiment.py", "Determinants, Tutte & Nilpotent Algebras (dim >= 2^(n-1))", False),
    (3,  "01_algebra_and_geometry", "sdp",         "01_algebra_and_geometry/path3_sdp_rank1/experiment.py", "SDP, Rank-1 & SoS (Grötzsch survives 825 cuts)", False),
    (7,  "01_algebra_and_geometry", "ncrank",      "01_algebra_and_geometry/frontierB_ncrank_torsion/experiment.py", "Exact nc-rank (IQS 2017) & Commutativity-Torsion Razor", False),
    (20, "01_algebra_and_geometry", "lll",         "01_algebra_and_geometry/lattice_lll_attack/experiment.py", "Exact Integer LLL/BKZ & 3-CNF Flatness Barrier B_1(1/2,1/2)", False),
    (31, "01_algebra_and_geometry", "valiant",     "01_algebra_and_geometry/valiant_holographic_matchgates/experiment.py", "Valiant Holographic Matchgates (#_7 miracle, resultant 91=7x13)", True),
    (32, "01_algebra_and_geometry", "kikuchi",     "01_algebra_and_geometry/kikuchi_refutation_hkm/experiment.py", "Reweighted Kikuchi Matrices (HKM 2023-2025, -44.8% on 3-XOR)", False),
    (33, "01_algebra_and_geometry", "lovasz",      "01_algebra_and_geometry/lovasz_matroid_parity/experiment.py", "Lovász Linear Matroid Parity & Wagner-Möbius Super-Blossom", False),
    (38, "01_algebra_and_geometry", "hyperbolic",  "01_algebra_and_geometry/hyperbolic_polymorphisms/experiment.py", "Hyperbolic Cones & Bulatov-Zhuk Polymorphism Moat (MinBD>=0.54n)", False),
    (42, "01_algebra_and_geometry", "hyp-ceiling", "01_algebra_and_geometry/veronese_hyp_ceiling/experiment.py", "Veronese-2 + Hyp(e2) Ceiling (n*=26-28) & PSD vs ClauseCubic", False),
    (45, "01_algebra_and_geometry", "cc-proj",     "01_algebra_and_geometry/clause_cubic_algebra/experiment.py", "Exact Fourier-Motzkin Projection ClauseCubic -> CC-Proj (n*=32-34)", False),

    # Chapter 02
    (4,  "02_logic_and_synthesis", "hybrid-v0",    "02_logic_and_synthesis/path4_resolutions_linalg/experiment.py", "Res + F_2 Gauss + Cutting Planes (PHP_10 & Tseitin in 0d)", False),
    (5,  "02_logic_and_synthesis", "sparse-anf",   "02_logic_and_synthesis/path4_resolutions_linalg/experiment_v2.py", "Res(XOR), Stabbing Planes & Sparse-ANF (3789x compression)", False),
    (6,  "02_logic_and_synthesis", "alg-ips",      "02_logic_and_synthesis/frontierA_ips_extension/experiment.py", "Blind Extension Synthesis Alg-IPS (139,388x pencil compression)", False),
    (10, "02_logic_and_synthesis", "conflict-er",  "02_logic_and_synthesis/hypothesis_g5_conflict_ef/experiment.py", "Conflict-ER & Cook's Double Barrier on PHP_7", False),
    (14, "02_logic_and_synthesis", "domino-fl2",   "02_logic_and_synthesis/olympiad_school_ideas/experiment.py", "School Olympiad Math: Domino FL2 (UNSAT up to n=60!) & Erdős", True),
    (16, "02_logic_and_synthesis", "1wl-cliff",    "02_logic_and_synthesis/cliff_breakers/experiment.py", "FL3-guided (n=80), Feige-Ofek PSD & Blind 1-WL Symmetries (R(3,4) 113x)", False),
    (17, "02_logic_and_synthesis", "evo-rules",    "02_logic_and_synthesis/evo_rule_discovery/experiment.py", "Evolutionary Rule Discovery (PHP_7 41x) & Polarity Mirage -> Diamond-3SAT", False),
    (18, "02_logic_and_synthesis", "evo-beyond",   "02_logic_and_synthesis/evo_beyond_resolution/evo_exp1.py", "Evolution Beyond Resolution & Direct IPS-Evo Matrix Pencils", False),
    (21, "02_logic_and_synthesis", "metasat",      "02_logic_and_synthesis/metasat_strassen_mining/experiment.py", "Meta-SAT Strassen Mining & SMUS-ER Barrier Theorem", False),
    (34, "02_logic_and_synthesis", "alwz",         "02_logic_and_synthesis/alwz_robust_sunflowers/experiment.py", "ALWZ Robust Sunflowers in Live CDCL Clauses", False),
    (40, "02_logic_and_synthesis", "post-obvious", "02_logic_and_synthesis/trivial_postobvious_ideas/experiment.py", "4 Post-Obvious Tricks (Equiv-Probe, Moser-Tardos, Exact-Ball, MitM)", False),
    (41, "02_logic_and_synthesis", "sdd-walsh",    "02_logic_and_synthesis/component_compilation_sdd_gl/experiment.py", "Component Compilation SDD/d-DNNF & Walsh-Hadamard Avalanche", True),

    # Chapter 03
    (8,  "03_structure_crypto_planarity", "spectral-sp", "03_structure_crypto_planarity/nonlocal_spectral_synthesis/experiment.py", "Blind Spectral-SP (31x vs Beame-Cut) & Expansion Wall", False),
    (15, "03_structure_crypto_planarity", "hybrid-v1",   "03_structure_crypto_planarity/unified_hybrid_solver/solver.py", "HybridSolver v1 (28/28, R(3,3) & factoring in 0d)", False),
    (19, "03_structure_crypto_planarity", "crypto-xsl",  "03_structure_crypto_planarity/structured_nonlinearity_attack/experiment.py", "Blind XSL (4R SPN -97%) & 32-bit Wallace AdderFold (109ms)", False),
    (24, "03_structure_crypto_planarity", "hybrid-v2",   "03_structure_crypto_planarity/hybrid_solver_v2/run_arena.py", "HybridSolver v2 Arena (36/36 in 6.87s — 11.7x faster than CDCL)", False),
    (27, "03_structure_crypto_planarity", "planar-hc",   "03_structure_crypto_planarity/planar_np_world/experiment.py", "Planar NP World (Tutte-46 in 5.3ms) & Catalan Meander Wall", False),
    (28, "03_structure_crypto_planarity", "3dm-blossom", "03_structure_crypto_planarity/edmonds_3dm_blossoms/experiment.py", "Edmonds 3D-Blossoms (102 minimal blossoms & 9v 3-XOR counterexample)", False),
    (29, "03_structure_crypto_planarity", "1clause",     "03_structure_crypto_planarity/last_clause_surgery/experiment.py", "1-Clause Surgery (97.5% frozen backbone, 0/1266 easy bits)", False),
    (39, "03_structure_crypto_planarity", "wqo-tww",     "03_structure_crypto_planarity/wqo_twinwidth_knuth/experiment.py", "Knuth's WQO Path, Twin-Width & 100% MUS Antichain (0/870)", False),

    # Chapter 04
    (9,  "04_physics_biology_wild", "spin-glass",  "04_physics_biology_wild/physics_sp_tensor/experiment.py", "Survey Propagation 1-RSB (n=1000 SAT!) & Tensor Volume Law", False),
    (12, "04_physics_biology_wild", "sheaf-ctds",  "04_physics_biology_wild/unconventional_theories/litmus_test.py", "6 Contrarian Inversions: Fibered Sheaf H^2 & Replicator-CTDS", False),
    (13, "04_physics_biology_wild", "ctds-sheaf",  "04_physics_biology_wild/ctds_sheaf_ef_synthesis/experiment.py", "Hot-Core Sheaf Telescope (M_5 in 0d) & Sync-ER Slowdown", False),
    (22, "04_physics_biology_wild", "biophysics",  "04_physics_biology_wild/bio_organic_mechanisms/experiment.py", "Organic Biophysics: Physarum Slime Mold (1139x MUS) & Kuramoto", False),
    (23, "04_physics_biology_wild", "100-concepts","04_physics_biology_wild/hundred_concepts_screen/experiment.py", "100 Concepts from 10 Sciences (M08 -50.5%, M04 90% SAT, Simpson Paradox)", False),
    (25, "04_physics_biology_wild", "quantum",     "04_physics_biology_wild/nonclassical_physics_models/experiment.py", "Exact QAA/QAOA & Conservation Law of Analog Machines (3820x energy)", False),
    (26, "04_physics_biology_wild", "4d-lifting",  "04_physics_biology_wild/higher_dim_lifting/experiment.py", "Higher-Dim Lifting: 4D Quaternions, C^n & Extra-Dimension Fork", False),
    (35, "04_physics_biology_wild", "deutsch-ctc", "04_physics_biology_wild/deutsch_ctc_simulator/experiment.py", "Deutsch Closed Timelike Curves (Nonlinear 2-copy rho x rho = PSPACE)", False),
    (37, "04_physics_biology_wild", "magic-zh",    "04_physics_biology_wild/magic_zh_decomposition/experiment.py", "Magic-ZH Stabilizer Decomposition (542x on t-magic, 2^(1.355n) sign problem)", False),

    # Chapter 05
    (11, "05_autopsy_and_metabarriers", "metacomplexity", "05_autopsy_and_metabarriers/metacomplexity_kw/experiment.py", "Metacomplexity, Syntactic Compression Paradox & KW Games", False),
    (30, "05_autopsy_and_metabarriers", "world-radar",    None, "Global P vs NP Literature & Wild Ideas Radar (Report Only)", False),
    (36, "05_autopsy_and_metabarriers", "wald-autopsy",   "05_autopsy_and_metabarriers/failure_autopsy_and_cures/cures_litmus.py", "Abraham Wald's 6-Breach Autopsy & Targeted Cures", False),
    (47, "05_autopsy_and_metabarriers", "metabarriers",   "05_autopsy_and_metabarriers/three_metabarriers_audit/experiment.py", "Live Audit of All 3 Meta-Barriers (BGS 25/25, Razborov-Rudich 5/5, Alg 10/10)", True),

    # Chapter 06
    (43, "06_unblocked_frontier", "williams",    "06_unblocked_frontier/williams_fastsat_polynomial/experiment.py", "Ryan Williams Polynomial Method (MOD_6 9.14x, Four-Russians 226x, SETH)", False),
    (44, "06_unblocked_frontier", "sumcheck",    "06_unblocked_frontier/sumcheck_folding_pcp/experiment.py", "Sumcheck (IP=PSPACE), Nova Folding & Prover/Verifier 205,784x Gap", False),
    (46, "06_unblocked_frontier", "vp-vnp-gct",  "06_unblocked_frontier/gct_perm_vs_det/experiment.py", "VP vs VNP & GCT: Pólya 0/512, Grenet 2^n-1, Hessian n^2 vs 2m", False),
    (48, "06_unblocked_frontier", "tc0-maj",     "06_unblocked_frontier/tc0_maj_maj_fastsat/experiment.py", "Lane 1: TC^0-d2 (MAJ o MAJ), Newman Rational 25,562x & +-1 Weight Paradox", False),
    (49, "06_unblocked_frontier", "mcsp-mag",    "06_unblocked_frontier/hardness_magnification_mcsp/experiment.py", "Lane 2: Hardness Magnification, Exact MCSP on 65,536 fns (Knuth) & Locality Vise", False),
    (50, "06_unblocked_frontier", "gct-mult",    "06_unblocked_frontier/gct_multiplicity_obstructions/experiment.py", "Lane 3: GCT Multiplicity Obstructions (a>sk at D=33, 0/5 Padding Crash)", False),

    # Chapter 07
    (51, "07_next_horizon", "babai-gi",    "07_next_horizon/babai_gi_vs_np/experiment.py", "Babai's GI Split-or-Johnson (2-WL) vs NP-Complete Rigidity Paradox", False),
    (52, "07_next_horizon", "tropical",    "07_next_horizon/tropical_newton_polytopes/experiment.py", "Tropical Geometry (Tropical P != NP) & Power of One Minus Sign (415x ghosts)", True),
    (53, "07_next_horizon", "homology",    "07_next_horizon/persistent_homology_sat/experiment.py", "Persistent Homology (Betti H0/H1/H2) of SAT Energy Landscapes", False),
    (54, "07_next_horizon", "dim-reduce",  "07_next_horizon/dimension_reduction_collapse/experiment.py", "Dimension Reduction (nD -> kD -> 1D): Gray/Kronecker/JL/Burer-Monteiro U-Curve", False),

    # Chapter 08
    (55, "08_subexponential_and_new_frontiers", "swap-eth",    "08_subexponential_and_new_frontiers/swap_singlet_eth_tensors/experiment.py", "Subexponential #3-SAT Tensor Crossing (SWAP = I - 2*singlet & Galactic n ~ 10^71)", True),
    (56, "08_subexponential_and_new_frontiers", "gauss-csp",   "08_subexponential_and_new_frontiers/gauss_deletion_csp/experiment.py", "Unified Gauss-Deletion CSP (Lichter-Pago 2ms, Grötzsch/M_5 0d, Diamond-36 0d!)", False),
    (57, "08_subexponential_and_new_frontiers", "det-pcp",     "08_subexponential_and_new_frontiers/determinant_pcp_and_ip_tc0/experiment.py", "Determinant-PCP (Rank-1 Mixing Lines, 85% catch in 3 queries) & IP_2 Rigidity", False),

    # Chapter 09
    (58, "09_cross_track_hybrids", "cc-gd-pp",     "09_cross_track_hybrids/cc_proj_gauss_pingpong/experiment.py", "Cocktail 1: CC-Proj (R>=0) <-> Gauss-Deletion (F2/F3) Ping-Pong (5/5 blind & D36 0d)", False),
    (59, "09_cross_track_hybrids", "fl2-gd-m08",   "09_cross_track_hybrids/fl2_gauss_martensite_cdcl/experiment.py", "Cocktail 2: FL2* <-> Gauss-Deletion x M08 Martensite (-63% CDCL & D48 0d!)", False),
    (60, "09_cross_track_hybrids", "zx-sdd-swap",  "09_cross_track_hybrids/swap_sdd_magic_zh/experiment.py", "Cocktail 3: ZX-Peel + SDD/SWAP-Cut (12-21x beats all 3 parents on mixed Clifford+Magic)", True),
    (61, "09_cross_track_hybrids", "pca-m04-quat", "09_cross_track_hybrids/signed_pca_m04_quat/experiment.py", "Cocktail 4: Signed-PCA -> M04 / 4D Quat-Div (3.17x steps on 4D & Warm-Start Trap)", False),

    # Chapter 10
    (62, "10_decomposition_and_simplification", "backdoors",   "10_decomposition_and_simplification/backdoors_and_shattering/experiment.py", "Backdoors & Component Shattering (CS-Cut Linear #SAT on Prism vs 0 Shatters on Diamond)", False),
    (63, "10_decomposition_and_simplification", "lagrangian",  "10_decomposition_and_simplification/lagrangian_dual_decomposition/experiment.py", "Lagrangian Dual Decomposition (117/117 Exact 0d Certs: M4/M5/PHP5/Mixed XOR vs WJW Gap)", False),
    (64, "10_decomposition_and_simplification", "kernel-zoo",  "10_decomposition_and_simplification/kernelization_simplification_zoo/experiment.py", "Kernelization & Industrial SAT Simplification Zoo (10.1x SPN, 100% Prism vs 0.00% Diamond)", True),

    # Chapter 11
    (65, "11_prime_projections", "riemann-weil", "11_prime_projections/riemann_weil_spectral_projection/experiment.py", "Riemann-Weil Spectral Projection (500 Zeros 2.2e-13, GUE 37x & Fourier Law 0.515 N ln N)", True),
    (66, "11_prime_projections", "quasicrystal", "11_prime_projections/adelic_torus_quasicrystal/experiment.py", "Adelic Torus & Dyson-Torquato Quasicrystal (Bragg Peaks = Wheel, LOS -62.4 sigma)", False),
    (67, "11_prime_projections", "langlands",    "11_prime_projections/diophantine_knots_langlands/experiment.py", "26-Var Prime Polynomial (2^^4 Tower), Mazur Borromean Knots & GL_2 Langlands (95/95 100%)", False),
    (68, "11_prime_projections", "theta-codes",  "11_prime_projections/theta_code_macwilliams_duality/experiment.py", "Theta-Code MacWilliams & Duursma Zeta (RH for Codes, E_8/Leech 200/200 vs Hardy-Littlewood)", True),
    (69, "11_prime_projections", "swap-factor",  "11_prime_projections/charged_bit_swap_factoring/experiment.py", "Charged-Bit Factoring + SWAP-Cut (ZX-Peel, 32.5x MITM Memory vs 2^(b-1) Carry-Chain Wall)", False),
    (70, "11_prime_projections", "adelic-shor",  "11_prime_projections/adelic_flow_dual_resonator/experiment.py", "Adelic Flow Dual Resonator vs Exact Shor QFT (KL=MI=0 Blindness & sinc^2 Decoherence Law)", False),

    # Chapter 12
    (71, "12_unified_curvature_theory", "eclipse-1919", "12_unified_curvature_theory/eclipse_1919_mass_in_xor/experiment.py", "Eclipse 1919: 3-SAT Mass in Flat 3-XOR (W_max ~ Xi^1.567 R^2=0.992 & Info Lensing)", True),
    (72, "12_unified_curvature_theory", "donut-lock",   "12_unified_curvature_theory/donut_funnel_lock_snap/experiment.py", "Donut Seam Nails (78.9x Grid vs 0.68n Diamond), Darwinian Funnel & Lock Snap (r*=3)", False),
    (73, "12_unified_curvature_theory", "barrington",   "12_unified_curvature_theory/barrington_solvable_wormhole/experiment.py", "Barrington Wormhole: Z_2 -> S_3 -> H_3(F_3) (200/200 0d!) vs [A_5,A_5]=A_5 5-BP Compiler", False),
    (74, "12_unified_curvature_theory", "curv-gps",     "12_unified_curvature_theory/curvature_guided_cdcl/experiment.py", "Gravity GPS: Curvature-Guided CDCL + Gauss (22-121x over Gauss-VSIDS, 1.00x on Diamond)", True),
]


def list_experiments(chapter_filter=None):
    print("\n=== p-eq-np: 74 Experiments Organized into 12 Logical Chapters ===\n")
    for ch_dir, ch_title in CHAPTERS:
        if chapter_filter and not ch_dir.startswith(chapter_filter):
            continue
        print(f"[{ch_title}] ({ch_dir}/)")
        for eid, ch, slug, script, title, is_show in EXPERIMENTS:
            if ch != ch_dir:
                continue
            tag = " [SHOWCASE]" if is_show else (" [REPORT]" if script is None else "")
            print(f"  #{eid:02d}  {slug:<15s}  {title}{tag}")
        print()


def run_single(exp):
    eid, ch, slug, script, title, _ = exp
    if script is None:
        print(f"[#{eid:02d} {slug}] This entry is a literature/report track (no runnable script).")
        return 0
    full = os.path.join(ROOT, script)
    print(f"\n{'='*76}\nRunning #{eid:02d} [{slug}] — {title}\nScript: {script}\n{'='*76}")
    t0 = time.perf_counter()
    rc = subprocess.run([sys.executable, full], cwd=ROOT).returncode
    dt = time.perf_counter() - t0
    status = "PASS" if rc == 0 else f"FAIL (rc={rc})"
    print(f"--> Finished #{eid:02d} [{slug}] in {dt:.2f}s: {status}")
    return rc


def main():
    parser = argparse.ArgumentParser(description="p-eq-np zero-dependency experiment runner")
    parser.add_argument("target", nargs="?", help="Experiment ID (e.g. 31) or slug (e.g. tropical)")
    parser.add_argument("--list", action="store_true", help="List all 74 experiments by 12 logical chapters")
    parser.add_argument("--chapter", help="Filter list by chapter prefix (e.g. 01, 06, 12)")
    parser.add_argument("--showcase", action="store_true", help="Run 12 fast signature experiments (~80s total)")
    args = parser.parse_args()

    if args.list or args.chapter or (not args.target and not args.showcase):
        list_experiments(args.chapter)
        return 0

    if args.showcase:
        selected = [e for e in EXPERIMENTS if e[5]]
        print(f"Running {len(selected)} showcase experiments (pure Python 3 stdlib)...")
        rc_all = 0
        for e in selected:
            rc = run_single(e)
            if rc != 0:
                rc_all = rc
        return rc_all

    q = args.target.strip().lower()
    matches = [e for e in EXPERIMENTS if str(e[0]) == q or e[2] == q or q in e[2]]
    if not matches:
        print(f"No experiment matching '{args.target}'. Run `python3 run_lab.py --list` to see all options.")
        return 1
    if len(matches) > 1:
        exact = [e for e in matches if str(e[0]) == q or e[2] == q]
        if len(exact) == 1:
            matches = exact
        else:
            print("Multiple matches:", [(e[0], e[2], e[4]) for e in matches])
            return 1
    return run_single(matches[0])


if __name__ == "__main__":
    sys.exit(main())
