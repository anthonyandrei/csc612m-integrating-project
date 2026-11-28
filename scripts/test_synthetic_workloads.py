#!/usr/bin/env python3
"""
Verification suite for Issue #17: Generate and run reproducible synthetic workloads.

Checks:
  1. Fixed-seed determinism: generating the same (candidates, dim, seed) twice
     produces byte-for-byte identical MVE1 files.
  2. Dataset reuse: running sweeps that vary only K or workers reuses the exact
     same binary file without regenerating it.
  3. Sweep plan accuracy: reference config is (40,000, 384, K=10, workers=4);
     one setting varies at a time across the agreed values; worker sweep runs
     strictly for the multicore mode.
  4. End-to-end execution through movie_search on existing modes (scalar, simd,
     and partitioned as a multicore-style worker-sweep dry run), including the
     dim=385 AVX2 remainder case.
"""

import argparse
import os
import sys
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from generate_synthetic_workloads import (
    DEFAULT_SEED,
    REF_CANDIDATES,
    REF_DIM,
    REF_K,
    REF_WORKERS,
    ensure_dataset,
)
from run_synthetic_benchmarks import (
    CANDIDATE_SWEEP,
    DIM_SWEEP,
    K_SWEEP,
    WORKER_SWEEP,
    build_sweep_plan,
    detect_search_binary,
    run_sweeps,
)


def test_determinism_and_reuse() -> None:
    with tempfile.TemporaryDirectory(prefix="synth_det_") as tmp:
        dir_a = os.path.join(tmp, "a")
        dir_b = os.path.join(tmp, "b")

        info_a, reused_a = ensure_dataset(dir_a, candidates=200, dim=385, base_seed=DEFAULT_SEED)
        info_b, reused_b = ensure_dataset(dir_b, candidates=200, dim=385, base_seed=DEFAULT_SEED)

        assert not reused_a and not reused_b
        assert info_a["num_movies"] == 201
        assert info_a["dim"] == 385
        assert info_a["sha256"] == info_b["sha256"], "Same seed/config must produce identical bytes"

        mtime_before = os.path.getmtime(info_a["path"])
        info_a2, reused_a2 = ensure_dataset(dir_a, candidates=200, dim=385, base_seed=DEFAULT_SEED)
        mtime_after = os.path.getmtime(info_a["path"])

        assert reused_a2 is True, "Second call for same config must reuse existing file"
        assert info_a2["sha256"] == info_a["sha256"]
        assert mtime_before == mtime_after, "Reused dataset must not be rewritten"

    print("  [PASS] test_determinism_and_reuse (fixed seed byte-identical, reuse verified)")


def test_sweep_plan_structure() -> None:
    plan = build_sweep_plan(modes=["scalar", "simd"], multicore_mode="openmp")

    assert (REF_CANDIDATES, REF_DIM, REF_K, REF_WORKERS) == (40000, 384, 10, 4)
    assert CANDIDATE_SWEEP == [1000, 10000, 40000]
    assert DIM_SWEEP == [128, 384, 385]
    assert K_SWEEP == [1, 10, 100]
    assert WORKER_SWEEP == [1, 2, 4, 8]

    by_mode = {"scalar": [], "simd": [], "openmp": []}
    for entry in plan:
        by_mode[entry["mode"]].append(entry)

    # Non-multicore modes: 7 unique points each
    # (c=1k,10k,40k at d=384,K=10) + (d=128,385 at c=40k,K=10) + (K=1,100 at c=40k,d=384)
    for m in ("scalar", "simd"):
        assert len(by_mode[m]) == 7, f"Expected 7 points for {m}, got {len(by_mode[m])}"
        for e in by_mode[m]:
            assert "workers" not in e["sweeps"], f"Worker sweep must not run for {m}"
            assert e["workers"] == 1

    # Multicore mode: 7 + 3 extra worker counts (1, 2, 8; w=4 is already the reference point) = 10
    assert len(by_mode["openmp"]) == 10, f"Expected 10 points for openmp, got {len(by_mode['openmp'])}"
    mc_workers = sorted({e["workers"] for e in by_mode["openmp"] if "workers" in e["sweeps"]})
    assert mc_workers == [1, 2, 4, 8], f"Unexpected worker sweep values: {mc_workers}"

    # Verify reference point (40000, 384, 10, 4) belongs to all 4 sweeps in multicore mode
    ref_entries = [
        e for e in by_mode["openmp"]
        if (e["candidates"], e["dim"], e["k"], e["workers"]) == (40000, 384, 10, 4)
    ]
    assert len(ref_entries) == 1
    assert set(ref_entries[0]["sweeps"]) == {"candidates", "dimension", "k", "workers"}

    print("  [PASS] test_sweep_plan_structure (4 sweeps, reference 40000/384/K=10/w=4, workers multicore-only)")


def test_end_to_end_runner(binary: str) -> None:
    """
    Exercise the runner end-to-end on existing modes (scalar, simd, and partitioned
    for the worker sweep) including the 385-value AVX2 remainder dimension.
    Uses compact candidate counts for fast CI verification while testing all 4 sweeps.
    """
    with tempfile.TemporaryDirectory(prefix="synth_e2e_") as tmp:
        data_dir = os.path.join(tmp, "synthetic_data")
        report_dir = os.path.join(tmp, "synthetic_reports")

        rows = run_sweeps(
            binary=binary,
            modes=["scalar", "simd"],
            multicore_mode="partitioned",
            seed=DEFAULT_SEED,
            data_dir=data_dir,
            report_dir=report_dir,
            candidate_values=[120, 250],
            dim_values=[128, 384, 385],
            k_values=[1, 10, 50],
            worker_values=[1, 2, 4, 8],
            ref_candidates=250,
            ref_dim=384,
            ref_k=10,
            ref_workers=4,
        )

        # Verify 385 remainder dimension ran and produced matching top-1 IDs across all modes
        rem_rows = [r for r in rows if r["dim"] == 385]
        assert len(rem_rows) == 3, f"Expected 3 modes for dim=385, got {len(rem_rows)}"
        top1_ids = {r["top_result_id"] for r in rem_rows}
        assert len(top1_ids) == 1, f"Top-1 mismatch across modes at dim=385: {rem_rows}"

        # Verify K and worker sweeps reused the exact same (250, 384) file
        ref_files = {r["dataset_file"] for r in rows if r["candidates"] == 250 and r["dim"] == 384}
        assert len(ref_files) == 1, f"Expected single reused dataset file, got {ref_files}"

        # Verify reports were written separately
        assert os.path.isfile(os.path.join(report_dir, "synthetic_results.csv"))
        assert os.path.isfile(os.path.join(report_dir, "synthetic_results.json"))

    print("  [PASS] test_end_to_end_runner (scalar, simd, partitioned + dim=385 remainder verified)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify synthetic workload generator and runner (Issue #17).")
    parser.add_argument("--binary", default=detect_search_binary(), help="Path to movie_search binary")
    args = parser.parse_args()

    print("=========================================================")
    print(" Synthetic Workload Verification Suite (Issue #17)")
    print("=========================================================")
    test_determinism_and_reuse()
    test_sweep_plan_structure()
    test_end_to_end_runner(args.binary)
    print("\n=========================================================")
    print(" ALL SYNTHETIC WORKLOAD TESTS PASSED.")
    print("=========================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
