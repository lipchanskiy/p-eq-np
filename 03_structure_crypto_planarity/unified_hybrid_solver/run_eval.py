#!/usr/bin/env python3
"""
Track 15 Evaluation Harness: Pure 2WL-CDCL vs Unified Super-Hybrid Solver.
Verifies 100% soundness (CNF + domain-level verification for every SAT answer,
cross-checking every UNSAT answer).
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from benchmarks import Benchmark, build_all_benchmarks, verify_cnf
from solver import HybridSolver, SolverResult, solve_cdcl_2wl


def run_benchmark_suite(timeout_sec: float = 12.0) -> List[Dict[str, Any]]:
    bms = build_all_benchmarks()
    hybrid = HybridSolver(timeout_sec=timeout_sec, seed=42)

    print("=" * 150)
    print(f"TRACK 15 EVALUATION: Pure 2WL-CDCL vs Unified HybridSolver (timeout={timeout_sec:.1f}s per solver)")
    print("=" * 150)
    header = (
        f"{'Benchmark':<25} {'n':>3} {'m':>4} {'Exp':<5} | "
        f"{'Pure CDCL (d/c, ms)':<26} | "
        f"{'Hybrid (d/c, ms)':<22} | "
        f"{'Solved By':<21} | {'Saved Br':>9} | {'Verify'}"
    )
    print(header)
    print("-" * 150)

    records: List[Dict[str, Any]] = []

    for bm in bms:
        # 1. Pure 2WL-CDCL baseline
        r_pure = solve_cdcl_2wl(
            bm.num_vars, bm.clauses,
            init_activity=None, use_f2_gauss=False,
            max_conflicts=250000, timeout_sec=timeout_sec,
        )
        # Verify Pure CDCL SAT model if found
        if r_pure.status == "SAT":
            assert r_pure.model is not None and verify_cnf(bm.clauses, r_pure.model), (
                f"Pure CDCL CNF verify failed on {bm.name}"
            )
            if bm.domain_verify is not None:
                ok_d, msg_d = bm.domain_verify(r_pure.model)
                assert ok_d, f"Pure CDCL domain verify failed on {bm.name}: {msg_d}"

        # 2. Unified HybridSolver
        r_hyb = hybrid.solve(bm.num_vars, bm.clauses)

        # Strict soundness checks!
        if r_pure.status != "TIMEOUT" and r_hyb.status != "TIMEOUT":
            assert r_pure.status == r_hyb.status, (
                f"DISAGREEMENT on {bm.name}: Pure={r_pure.status} vs Hybrid={r_hyb.status}!"
            )
        if r_hyb.status != "TIMEOUT":
            assert r_hyb.status == bm.expected, (
                f"EXPECTED MISMATCH on {bm.name}: expected={bm.expected}, got={r_hyb.status}!"
            )

        verify_msg = "UNSAT-SOUND" if r_hyb.status == "UNSAT" else "TIMEOUT"
        if r_hyb.status == "SAT":
            assert r_hyb.model is not None and verify_cnf(bm.clauses, r_hyb.model), (
                f"Hybrid CNF verify failed on {bm.name}!"
            )
            if bm.domain_verify is not None:
                ok_d, msg_d = bm.domain_verify(r_hyb.model)
                assert ok_d, f"Hybrid domain verify failed on {bm.name}: {msg_d}"
                verify_msg = msg_d
            else:
                verify_msg = "SAT-CNF-OK"

        # Format Pure CDCL cell
        if r_pure.status == "TIMEOUT":
            pure_s = f"TO({r_pure.decisions}d/{r_pure.conflicts}c)"
        else:
            pure_s = f"{r_pure.decisions}d/{r_pure.conflicts}c ({r_pure.elapsed_ms:.1f}ms)"

        # Format Hybrid cell
        if r_hyb.status == "TIMEOUT":
            hyb_s = f"TO({r_hyb.decisions}d/{r_hyb.conflicts}c)"
        else:
            hyb_s = f"{r_hyb.decisions}d/{r_hyb.conflicts}c ({r_hyb.elapsed_ms:.1f}ms)"

        # Branch savings
        if r_pure.status == "TIMEOUT" and r_hyb.status != "TIMEOUT":
            saved_s = f">{r_pure.decisions - r_hyb.decisions}d"
        elif r_pure.status != "TIMEOUT" and r_hyb.status != "TIMEOUT":
            diff_d = r_pure.decisions - r_hyb.decisions
            if r_pure.decisions > 0:
                pct = 100.0 * diff_d / r_pure.decisions
                saved_s = f"{diff_d:+d} ({pct:+.0f}%)"
            else:
                saved_s = "0 (0%)"
        else:
            saved_s = "-"

        short_v = verify_msg if len(verify_msg) <= 44 else (verify_msg[:41] + "...")
        print(
            f"{bm.name:<25} {bm.num_vars:>3} {len(bm.clauses):>4} {bm.expected:<5} | "
            f"{pure_s:<26} | {hyb_s:<22} | {r_hyb.solved_by:<21} | {saved_s:>9} | {short_v}"
        )

        records.append({
            "name": bm.name,
            "category": bm.category,
            "num_vars": bm.num_vars,
            "num_clauses": len(bm.clauses),
            "expected": bm.expected,
            "pure_cdcl": {
                "status": r_pure.status,
                "decisions": r_pure.decisions,
                "conflicts": r_pure.conflicts,
                "propagations": r_pure.propagations,
                "elapsed_ms": round(r_pure.elapsed_ms, 2),
            },
            "hybrid": {
                "status": r_hyb.status,
                "solved_by": r_hyb.solved_by,
                "decisions": r_hyb.decisions,
                "conflicts": r_hyb.conflicts,
                "propagations": r_hyb.propagations,
                "elapsed_ms": round(r_hyb.elapsed_ms, 2),
                "notes": r_hyb.notes,
                "stage_trace": [(s, round(ms, 2), info) for s, ms, info in r_hyb.stage_trace],
            },
            "verify": verify_msg,
        })

    print("=" * 150)
    out_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2, ensure_ascii=False)
    print(f"Saved full results to {out_json}")
    return records


if __name__ == "__main__":
    run_benchmark_suite(timeout_sec=12.0)
