#!/usr/bin/env python3
"""
Run the four agreed synthetic benchmark sweeps for CSC612M Issue #17.

Reference configuration (change one setting at a time):
  - Candidate count : 40,000  (sweep: 1,000, 10,000, 40,000)
  - Vector length   : 384     (sweep: 128, 384, 385)
  - K               : 10      (sweep: 1, 10, 100)
  - OpenMP workers  : 4       (sweep: 1, 2, 4, 8 — multicore mode only)

Reuses the exact same verified MVE1 binary file when only K or worker count
changes, validates every run's output and exit status, records actual
`threads_used` reported by the executable alongside `requested_workers`, and
writes separate synthetic reports to data/reports/synthetic/.
"""

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from generate_synthetic_workloads import (
    CANDIDATE_SWEEP,
    DEFAULT_OUTPUT_DIR as DEFAULT_DATA_DIR,
    DEFAULT_SEED,
    DIM_SWEEP,
    K_SWEEP,
    QUERY_WIKI_ID,
    REF_CANDIDATES,
    REF_DIM,
    REF_K,
    REF_WORKERS,
    WORKER_SWEEP,
    ensure_dataset,
    get_sweep_datasets,
)

DEFAULT_REPORT_DIR = os.path.join("data", "reports", "synthetic")

HEADER_RE = re.compile(
    r"^movies=(\d+)\s+dimension=(\d+)\s+query=(\d+)\s+K=(\d+)\s+runs=(\d+)\s+warmups=(\d+)$"
)
KV_RE = re.compile(r"([a-zA-Z0-9_]+)=([^\s]+)")


@dataclass(frozen=True)
class SweepPoint:
    candidates: int
    dim: int
    k: int
    workers: int


def detect_search_binary() -> str:
    """Locate the runnable movie_search binary across Windows MSVC and Unix."""
    candidates = [
        os.path.join("x64", "Release", "Project1.exe"),
        os.path.join("tests", "movie_search.exe"),
        os.path.join("tests", "movie_search"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return os.path.abspath(path)
    return os.path.abspath(candidates[-1])


def build_sweep_plan(
    modes: list[str],
    multicore_mode: str | None = None,
    candidate_values: list[int] | None = None,
    dim_values: list[int] | None = None,
    k_values: list[int] | None = None,
    worker_values: list[int] | None = None,
    ref_candidates: int = REF_CANDIDATES,
    ref_dim: int = REF_DIM,
    ref_k: int = REF_K,
    ref_workers: int = REF_WORKERS,
) -> list[dict]:
    """
    Build the deduplicated list of benchmark runs while preserving every sweep
    membership tag (candidates, dimension, k, workers).

    Worker count is varied ONLY for `multicore_mode`.
    """
    c_vals = candidate_values if candidate_values is not None else CANDIDATE_SWEEP
    d_vals = dim_values if dim_values is not None else DIM_SWEEP
    k_vals = k_values if k_values is not None else K_SWEEP
    w_vals = worker_values if worker_values is not None else WORKER_SWEEP

    all_modes = list(modes)
    if multicore_mode and multicore_mode not in all_modes:
        all_modes.append(multicore_mode)

    ordered_keys: list[tuple[str, SweepPoint]] = []
    sweep_tags: dict[tuple[str, SweepPoint], list[str]] = {}

    def add_point(mode: str, sweep_name: str, pt: SweepPoint) -> None:
        """Add a configuration to the sweep plan for the given search mode."""
        key = (mode, pt)
        if key not in sweep_tags:
            ordered_keys.append(key)
            sweep_tags[key] = []
        if sweep_name not in sweep_tags[key]:
            sweep_tags[key].append(sweep_name)

    for mode in all_modes:
        is_mc = multicore_mode is not None and mode == multicore_mode
        base_workers = ref_workers if is_mc else 1

        for c in c_vals:
            add_point(mode, "candidates", SweepPoint(c, ref_dim, ref_k, base_workers))
        for d in d_vals:
            add_point(mode, "dimension", SweepPoint(ref_candidates, d, ref_k, base_workers))
        for k in k_vals:
            add_point(mode, "k", SweepPoint(ref_candidates, ref_dim, k, base_workers))
        if is_mc:
            for w in w_vals:
                add_point(mode, "workers", SweepPoint(ref_candidates, ref_dim, ref_k, w))

    plan = []
    for mode, pt in ordered_keys:
        plan.append(
            {
                "mode": mode,
                "is_multicore": multicore_mode is not None and mode == multicore_mode,
                "candidates": pt.candidates,
                "dim": pt.dim,
                "k": pt.k,
                "workers": pt.workers,
                "sweeps": sweep_tags[(mode, pt)],
            }
        )
    return plan


def parse_search_output(stdout_text: str, expected_movies: int, expected_dim: int, expected_k: int) -> dict:
    """Parse and validate stdout from movie_search."""
    lines = [line.rstrip("\r\n") for line in stdout_text.splitlines() if line.strip()]
    if len(lines) < 2 + expected_k:
        raise ValueError(f"Expected at least {2 + expected_k} output lines, got {len(lines)}")

    header_match = HEADER_RE.match(lines[0])
    if not header_match:
        raise ValueError(f"Unexpected header line: {lines[0]!r}")

    movies, dim, query_id, k, runs, warmups = (int(x) for x in header_match.groups())
    if movies != expected_movies or dim != expected_dim or query_id != QUERY_WIKI_ID or k != expected_k:
        raise ValueError(
            f"Header mismatch: got movies={movies} dim={dim} query={query_id} K={k}, "
            f"expected movies={expected_movies} dim={expected_dim} query={QUERY_WIKI_ID} K={expected_k}"
        )

    metrics = {}
    for key, val in KV_RE.findall(lines[1]):
        if val.endswith("x"):
            try:
                metrics[key] = float(val[:-1])
                continue
            except ValueError:
                pass
        try:
            metrics[key] = float(val)
        except ValueError:
            metrics[key] = val

    for required in ("candidate_normalization_ms", "query_median_ms"):
        if required not in metrics or not isinstance(metrics[required], float) or not math.isfinite(metrics[required]):
            raise ValueError(f"Missing or non-finite metric {required} in line: {lines[1]!r}")

    threads_used = None
    if "threads_used" in metrics and isinstance(metrics["threads_used"], float):
        threads_used = int(metrics["threads_used"])

    result_lines = lines[2:]
    if len(result_lines) != expected_k:
        raise ValueError(f"Expected {expected_k} result lines, got {len(result_lines)}")

    results = []
    prev_score = None
    prev_id = None
    for line in result_lines:
        parts = line.split("\t")
        if len(parts) != 4 or parts[0] != "result":
            raise ValueError(f"Malformed result line: {line!r}")
        rid = int(parts[1])
        title = parts[2]
        score = float(parts[3])
        if rid == QUERY_WIKI_ID:
            raise ValueError("Query movie ID was not excluded from results")
        if not math.isfinite(score):
            raise ValueError(f"Non-finite score for movie {rid}")
        if prev_score is not None:
            if score > prev_score:
                raise ValueError(f"Results not sorted descending: {score} > {prev_score}")
            if score == prev_score and rid < prev_id:
                raise ValueError(f"Exact tie not broken by ascending ID: {rid} < {prev_id}")
        prev_score = score
        prev_id = rid
        results.append({"id": rid, "title": title, "score": score})

    return {
        "movies": movies,
        "dim": dim,
        "query_id": query_id,
        "k": k,
        "runs": runs,
        "warmups": warmups,
        "candidate_normalization_ms": metrics["candidate_normalization_ms"],
        "query_median_ms": metrics["query_median_ms"],
        "threads_used": threads_used,
        "extra_metrics": metrics,
        "top_result": results[0] if results else None,
        "result_ids": [r["id"] for r in results],
    }


def run_single_benchmark(binary: str, dataset_path: str, entry: dict) -> dict:
    """Invoke the search binary for one sweep entry and validate its output."""
    resolved_binary = os.path.abspath(binary)
    resolved_dataset = os.path.abspath(dataset_path)
    cmd = [
        resolved_binary,
        resolved_dataset,
        str(QUERY_WIKI_ID),
        str(entry["k"]),
        entry["mode"],
    ]
    env = os.environ.copy()
    if entry["is_multicore"]:
        cmd.append(str(entry["workers"]))
        env["OMP_NUM_THREADS"] = str(entry["workers"])

    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )

    parsed = parse_search_output(
        proc.stdout,
        expected_movies=entry["candidates"] + 1,
        expected_dim=entry["dim"],
        expected_k=entry["k"],
    )
    return {
        "command": " ".join(cmd),
        "parsed": parsed,
    }


def run_sweeps(
    binary: str,
    modes: list[str],
    multicore_mode: str | None = None,
    seed: int = DEFAULT_SEED,
    data_dir: str = DEFAULT_DATA_DIR,
    report_dir: str = DEFAULT_REPORT_DIR,
    force_regen: bool = False,
    candidate_values: list[int] | None = None,
    dim_values: list[int] | None = None,
    k_values: list[int] | None = None,
    worker_values: list[int] | None = None,
    ref_candidates: int = REF_CANDIDATES,
    ref_dim: int = REF_DIM,
    ref_k: int = REF_K,
    ref_workers: int = REF_WORKERS,
) -> list[dict]:
    """Run the planned workloads, save CSV and JSON reports, and return the result rows."""
    resolved_binary = os.path.abspath(binary)
    if not os.path.isfile(resolved_binary):
        raise FileNotFoundError(
            f"Search binary not found at {resolved_binary!r}. Build it first (e.g. `make` or MSBuild Release|x64)."
        )

    plan = build_sweep_plan(
        modes=modes,
        multicore_mode=multicore_mode,
        candidate_values=candidate_values,
        dim_values=dim_values,
        k_values=k_values,
        worker_values=worker_values,
        ref_candidates=ref_candidates,
        ref_dim=ref_dim,
        ref_k=ref_k,
        ref_workers=ref_workers,
    )

    # Derive unique (candidates, dim) datasets from the shared single source of truth.
    dataset_cache: dict[tuple[int, int], dict] = {}
    unique_pairs = get_sweep_datasets(
        candidate_values=candidate_values,
        dim_values=dim_values,
        ref_candidates=ref_candidates,
        ref_dim=ref_dim,
    )
    print(f"Preparing {len(unique_pairs)} unique synthetic dataset(s) (seed={seed})...")
    for candidates, dim in unique_pairs:
        info, reused = ensure_dataset(data_dir, candidates, dim, base_seed=seed, force=force_regen)
        dataset_cache[(candidates, dim)] = info
        tag = "REUSED" if reused else "GENERATED"
        print(f"  [{tag:9s}] c={candidates:<5d} dim={dim:<3d} sha256={info['sha256'][:12]} -> {info['path']}")

    print(f"\nRunning {len(plan)} synthetic benchmark configuration(s) via {resolved_binary}...")
    rows = []
    scalar_times: dict[tuple[int, int, int], float] = {}

    for idx, entry in enumerate(plan, start=1):
        ds = dataset_cache[(entry["candidates"], entry["dim"])]
        run_out = run_single_benchmark(resolved_binary, ds["path"], entry)
        parsed = run_out["parsed"]

        if entry["mode"] == "scalar":
            scalar_times[(entry["candidates"], entry["dim"], entry["k"])] = parsed["query_median_ms"]

        requested_workers = entry["workers"]
        if parsed["threads_used"] is not None:
            threads_used = parsed["threads_used"]
        elif not entry["is_multicore"]:
            threads_used = 1
        else:
            threads_used = ""

        row = {
            "sweeps": ",".join(entry["sweeps"]),
            "mode": entry["mode"],
            "candidates": entry["candidates"],
            "num_movies": entry["candidates"] + 1,
            "dim": entry["dim"],
            "k": entry["k"],
            "requested_workers": requested_workers,
            "threads_used": threads_used,
            "seed": seed,
            "dataset_file": ds["path"],
            "dataset_sha256": ds["sha256"],
            "candidate_normalization_ms": parsed["candidate_normalization_ms"],
            "query_median_ms": parsed["query_median_ms"],
            "speedup_vs_scalar": "",
            "top_result_id": parsed["top_result"]["id"] if parsed["top_result"] else "",
            "top_result_score": parsed["top_result"]["score"] if parsed["top_result"] else "",
            "command": run_out["command"],
        }
        rows.append(row)
        threads_display = threads_used if threads_used != "" else "n/a"
        cap_note = (
            f" [CAPPED: requested {requested_workers}]"
            if isinstance(threads_used, int) and threads_used != requested_workers
            else ""
        )
        print(
            f"  [{idx:2d}/{len(plan):2d}] mode={entry['mode']:<11s} "
            f"c={entry['candidates']:<5d} dim={entry['dim']:<3d} K={entry['k']:<3d} "
            f"req_w={requested_workers} threads_used={threads_display}{cap_note}  "
            f"norm={parsed['candidate_normalization_ms']:.4f}ms  "
            f"query={parsed['query_median_ms']:.4f}ms  "
            f"top1={row['top_result_id']} ({row['top_result_score']:.6f})  "
            f"sweeps=[{row['sweeps']}]"
        )

    # Populate speedup_vs_scalar for matched (candidates, dim, k) workloads
    for row in rows:
        key = (row["candidates"], row["dim"], row["k"])
        if key in scalar_times and row["query_median_ms"] > 0:
            row["speedup_vs_scalar"] = round(scalar_times[key] / row["query_median_ms"], 4)

    os.makedirs(report_dir, exist_ok=True)
    csv_path = os.path.join(report_dir, "synthetic_results.csv")
    json_path = os.path.join(report_dir, "synthetic_results.json")

    fieldnames = [
        "sweeps",
        "mode",
        "candidates",
        "num_movies",
        "dim",
        "k",
        "requested_workers",
        "threads_used",
        "seed",
        "dataset_file",
        "dataset_sha256",
        "candidate_normalization_ms",
        "query_median_ms",
        "speedup_vs_scalar",
        "top_result_id",
        "top_result_score",
        "command",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "binary": resolved_binary,
        "seed": seed,
        "reference_config": {
            "candidates": ref_candidates,
            "dim": ref_dim,
            "k": ref_k,
            "workers": ref_workers,
        },
        "modes": modes,
        "multicore_mode": multicore_mode,
        "results": rows,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved synthetic sweep reports:\n  CSV : {csv_path}\n  JSON: {json_path}")
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse synthetic benchmark runner options."""
    parser = argparse.ArgumentParser(
        description="Run reproducible synthetic benchmark sweeps through movie_search (Issue #17)."
    )
    parser.add_argument(
        "--binary",
        default=detect_search_binary(),
        help="Path to movie_search / Project1.exe binary (auto-detected and resolved to absolute path)",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["scalar", "simd"],
        help="Non-multicore search modes to sweep (default: scalar simd)",
    )
    parser.add_argument(
        "--multicore-mode",
        default=None,
        help="Optional multicore mode name (e.g. multicore or openmp) for the worker sweep (1, 2, 4, 8)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Fixed RNG seed (default: {DEFAULT_SEED})")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help=f"Synthetic dataset directory (default: {DEFAULT_DATA_DIR})")
    parser.add_argument("--report-dir", default=DEFAULT_REPORT_DIR, help=f"Synthetic report directory (default: {DEFAULT_REPORT_DIR})")
    parser.add_argument("--force-regen", action="store_true", help="Force regeneration of synthetic .bin files")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the requested benchmark sweeps and return the CLI exit status."""
    args = parse_args(argv)
    run_sweeps(
        binary=args.binary,
        modes=args.modes,
        multicore_mode=args.multicore_mode,
        seed=args.seed,
        data_dir=args.data_dir,
        report_dir=args.report_dir,
        force_regen=args.force_regen,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
