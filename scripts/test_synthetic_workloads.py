#!/usr/bin/env python3
"""
Verification suite for Issue #17: Generate and run reproducible synthetic workloads.

Checks:
  1. Fixed-seed determinism, SHA-256 verified cache reuse, and tampering detection
     (modifying vector bytes without changing file size triggers regeneration).
  2. Single source of truth for sweep datasets and sweep plan structure.
  3. Accurate parsing of `threads_used` when OpenMP caps thread count below requested workers.
  4. End-to-end execution through movie_search on existing modes (scalar, simd,
     and partitioned as a worker-sweep dry run), including the dim=385 AVX2 remainder case.
"""

import argparse
import os
import sys
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from generate_synthetic_workloads import (
    CANDIDATE_SWEEP,
    DEFAULT_SEED,
    DIM_SWEEP,
    K_SWEEP,
    REF_CANDIDATES,
    REF_DIM,
    REF_K,
    REF_WORKERS,
    WORKER_SWEEP,
    ensure_dataset,
    get_sweep_datasets,
)
from run_synthetic_benchmarks import (
    build_sweep_plan,
    detect_search_binary,
    parse_search_output,
    run_sweeps,
)


def test_determinism_reuse_and_tamper_detection() -> None:
    """Check that generation is reproducible and reuse detects tampered files."""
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

        assert reused_a2 is True, "Second call for unmodified file must reuse existing file"
        assert info_a2["sha256"] == info_a["sha256"]
        assert mtime_before == mtime_after, "Reused dataset must not be rewritten"

        # Tamper with vector bytes WITHOUT changing file size; SHA-256 check must regenerate.
        with open(info_a["path"], "r+b") as f:
            f.seek(-4, os.SEEK_END)
            orig_bytes = f.read(4)
            f.seek(-4, os.SEEK_END)
            f.write(bytes([b ^ 0xFF for b in orig_bytes]))

        info_a3, reused_a3 = ensure_dataset(dir_a, candidates=200, dim=385, base_seed=DEFAULT_SEED)
        assert reused_a3 is False, "Modified bytes (same file size) must NOT be reused"
        assert info_a3["sha256"] == info_a["sha256"], "Regenerated file must restore exact original SHA-256"

    print("  [PASS] test_determinism_reuse_and_tamper_detection (byte-identical, SHA-256 cache check verified)")


def test_sweep_plan_and_shared_datasets() -> None:
    """Check planned configurations and shared corpus reuse across modes."""
    plan = build_sweep_plan(modes=["scalar", "simd"], multicore_mode="multicore")

    assert (REF_CANDIDATES, REF_DIM, REF_K, REF_WORKERS) == (40000, 384, 10, 4)
    assert CANDIDATE_SWEEP == [1000, 10000, 40000]
    assert DIM_SWEEP == [128, 384, 385]
    assert K_SWEEP == [1, 10, 100]
    assert WORKER_SWEEP == [1, 2, 4, 8]

    # Generator dataset list and runner plan dataset pairs must stay strictly in sync.
    gen_pairs = set(get_sweep_datasets())
    plan_pairs = {(e["candidates"], e["dim"]) for e in plan}
    assert gen_pairs == plan_pairs, f"Generator/runner dataset mismatch: {gen_pairs} != {plan_pairs}"

    by_mode = {"scalar": [], "simd": [], "multicore": []}
    for entry in plan:
        by_mode[entry["mode"]].append(entry)

    for m in ("scalar", "simd"):
        assert len(by_mode[m]) == 7, f"Expected 7 points for {m}, got {len(by_mode[m])}"
        for e in by_mode[m]:
            assert "workers" not in e["sweeps"], f"Worker sweep must not run for {m}"
            assert e["workers"] == 1

    assert len(by_mode["multicore"]) == 10, f"Expected 10 points for multicore, got {len(by_mode['multicore'])}"
    mc_workers = sorted({e["workers"] for e in by_mode["multicore"] if "workers" in e["sweeps"]})
    assert mc_workers == [1, 2, 4, 8], f"Unexpected worker sweep values: {mc_workers}"

    ref_entries = [
        e for e in by_mode["multicore"]
        if (e["candidates"], e["dim"], e["k"], e["workers"]) == (40000, 384, 10, 4)
    ]
    assert len(ref_entries) == 1
    assert set(ref_entries[0]["sweeps"]) == {"candidates", "dimension", "k", "workers"}

    print("  [PASS] test_sweep_plan_and_shared_datasets (shared single source of truth, 4 sweeps verified)")


def test_parse_threads_used() -> None:
    """Check that the runner reads the actual worker count from CLI output."""
    sample_stdout = (
        "movies=1001 dimension=384 query=1 K=2 runs=30 warmups=1\n"
        "candidate_normalization_ms=1.250000 query_median_ms=0.500000 threads_used=2 verify=ok\n"
        "result\t42\tSynthetic Candidate 41\t0.25\n"
        "result\t17\tSynthetic Candidate 16\t0.20\n"
    )
    parsed = parse_search_output(sample_stdout, expected_movies=1001, expected_dim=384, expected_k=2)
    assert parsed["threads_used"] == 2, f"Expected threads_used=2, got {parsed['threads_used']}"
    print("  [PASS] test_parse_threads_used (captures actual OpenMP threads_used)")


def test_end_to_end_runner(binary: str) -> None:
    """
    Exercise the runner end-to-end on existing modes (scalar, simd, and partitioned
    for the worker sweep) including the 385-value AVX2 remainder dimension.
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

        rem_rows = [r for r in rows if r["dim"] == 385]
        assert len(rem_rows) == 3, f"Expected 3 modes for dim=385, got {len(rem_rows)}"
        top1_ids = {r["top_result_id"] for r in rem_rows}
        assert len(top1_ids) == 1, f"Top-1 mismatch across modes at dim=385: {rem_rows}"

        ref_files = {r["dataset_file"] for r in rows if r["candidates"] == 250 and r["dim"] == 384}
        assert len(ref_files) == 1, f"Expected single reused dataset file, got {ref_files}"

        assert os.path.isfile(os.path.join(report_dir, "synthetic_results.csv"))
        assert os.path.isfile(os.path.join(report_dir, "synthetic_results.json"))

    print("  [PASS] test_end_to_end_runner (scalar, simd, partitioned + dim=385 remainder verified)")


def main() -> int:
    """Run the synthetic workload checks and return the CLI exit status."""
    parser = argparse.ArgumentParser(description="Verify synthetic workload generator and runner (Issue #17).")
    parser.add_argument("--binary", default=detect_search_binary(), help="Path to movie_search binary")
    args = parser.parse_args()

    print("=========================================================")
    print(" Synthetic Workload Verification Suite (Issue #17)")
    print("=========================================================")
    test_determinism_reuse_and_tamper_detection()
    test_sweep_plan_and_shared_datasets()
    test_parse_threads_used()
    test_end_to_end_runner(args.binary)
    print("\n=========================================================")
    print(" ALL SYNTHETIC WORKLOAD TESTS PASSED.")
    print("=========================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
