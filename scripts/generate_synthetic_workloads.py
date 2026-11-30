#!/usr/bin/env python3
"""
Generate reproducible synthetic MVE1 binary datasets for CSC612M Issue #17.

Each dataset stores (candidates + 1) movie records so that after movie_search
excludes the query movie (wiki_id = 1), exactly `candidates` candidate movies
are scored. Vectors are drawn deterministically from a fixed seed and stored as
unnormalized float32 values matching include/movie_contract.h.
"""

import argparse
import hashlib
import json
import os
import struct
import sys
import numpy as np

MAGIC_BYTES = b"MVE1"
MAX_TITLE_LEN = 128
MIN_NORM = 1e-3  # Well above MOVIE_CONTRACT_MIN_NORM (1e-6f)

DEFAULT_SEED = 6122026
QUERY_WIKI_ID = 1
DEFAULT_OUTPUT_DIR = os.path.join("data", "synthetic")
MANIFEST_FILENAME = "synthetic_manifest.json"

# Single source of truth for the reference configuration and agreed sweeps (Issue #17 AC 2 & 3).
# Imported by scripts/run_synthetic_benchmarks.py so generator and runner stay in sync.
REF_CANDIDATES = 40000
REF_DIM = 384
REF_K = 10
REF_WORKERS = 4

CANDIDATE_SWEEP = [1000, 10000, 40000]
DIM_SWEEP = [128, 384, 385]
K_SWEEP = [1, 10, 100]
WORKER_SWEEP = [1, 2, 4, 8]


def get_sweep_datasets(
    candidate_values: list[int] | None = None,
    dim_values: list[int] | None = None,
    ref_candidates: int = REF_CANDIDATES,
    ref_dim: int = REF_DIM,
) -> list[tuple[int, int]]:
    """
    Derive the unique (candidates, dim) datasets needed for all four sweeps.
    K and OpenMP worker sweeps reuse the (ref_candidates, ref_dim) dataset.
    """
    c_vals = candidate_values if candidate_values is not None else CANDIDATE_SWEEP
    d_vals = dim_values if dim_values is not None else DIM_SWEEP

    datasets: list[tuple[int, int]] = []
    for c in c_vals:
        pair = (c, ref_dim)
        if pair not in datasets:
            datasets.append(pair)
    for d in d_vals:
        pair = (ref_candidates, d)
        if pair not in datasets:
            datasets.append(pair)
    return datasets


def dataset_filename(candidates: int, dim: int, seed: int) -> str:
    """Name a corpus file from the candidate count, dimension, and seed."""
    return f"synth_c{candidates}_d{dim}_s{seed}.bin"


def derive_config_seed(base_seed: int, candidates: int, dim: int) -> int:
    """Derive a deterministic 64-bit seed per (base_seed, candidates, dim)."""
    token = f"csc612m-mve1-synth:{base_seed}:{candidates}:{dim}".encode("utf-8")
    digest = hashlib.sha256(token).digest()
    return int.from_bytes(digest[:8], "little")


def expected_file_size(num_movies: int, dim: int) -> int:
    """Return the MVE1 file size in bytes, including metadata and vectors."""
    return 12 + (num_movies * 136) + (num_movies * dim * 4)


def sha256_file(filepath: str) -> str:
    """Hash the file contents and return the hexadecimal SHA-256 digest."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest(output_dir: str) -> dict:
    """Read the workload manifest, or return an empty dict if it cannot be read as a JSON object."""
    manifest_path = os.path.join(output_dir, MANIFEST_FILENAME)
    if not os.path.isfile(manifest_path):
        return {}
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_manifest_entry(output_dir: str, info: dict) -> None:
    """Record dataset metadata in the output directory manifest."""
    os.makedirs(output_dir, exist_ok=True)
    manifest = _load_manifest(output_dir)
    existing = manifest.get("datasets", [])
    if not isinstance(existing, list):
        existing = []

    filename = os.path.basename(info["path"])
    updated = [
        rec for rec in existing
        if not (
            isinstance(rec, dict)
            and os.path.basename(rec.get("path", "")) == filename
        )
    ]
    entry = dict(info)
    entry.pop("reused", None)
    updated.append(entry)
    updated.sort(key=lambda r: (r.get("candidates", 0), r.get("dim", 0), r.get("base_seed", 0)))

    manifest_out = {
        "contract": "MVE1",
        "base_seed": info["base_seed"],
        "query_id": QUERY_WIKI_ID,
        "reference_config": {
            "candidates": REF_CANDIDATES,
            "dim": REF_DIM,
            "k": REF_K,
            "workers": REF_WORKERS,
        },
        "datasets": updated,
    }
    manifest_path = os.path.join(output_dir, MANIFEST_FILENAME)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_out, f, indent=2)


def _lookup_recorded_sha256(output_dir: str, filename: str, candidates: int, dim: int, base_seed: int) -> str | None:
    """Return the recorded digest for this workload, or None if there is no match."""
    manifest = _load_manifest(output_dir)
    for rec in manifest.get("datasets", []):
        if (
            isinstance(rec, dict)
            and os.path.basename(rec.get("path", "")) == filename
            and rec.get("candidates") == candidates
            and rec.get("dim") == dim
            and rec.get("base_seed") == base_seed
            and isinstance(rec.get("sha256"), str)
        ):
            return rec["sha256"]
    return None


def generate_vectors(num_movies: int, dim: int, seed: int) -> np.ndarray:
    """Generate finite, nonzero float32 vectors deterministically."""
    rng = np.random.default_rng(seed)
    vectors = rng.standard_normal(size=(num_movies, dim), dtype=np.float32)

    # Guard against any degenerate near-zero vector so MVE1 validation always passes.
    norms = np.linalg.norm(vectors, axis=1)
    bad = (~np.isfinite(norms)) | (norms < MIN_NORM)
    while np.any(bad):
        bad_count = int(np.sum(bad))
        vectors[bad] = rng.standard_normal(size=(bad_count, dim), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1)
        bad = (~np.isfinite(norms)) | (norms < MIN_NORM)

    return np.ascontiguousarray(vectors, dtype="<f4")


def write_mve1_synthetic(filepath: str, candidates: int, dim: int, base_seed: int) -> dict:
    """Write a valid MVE1 binary file with (candidates + 1) movies."""
    num_movies = candidates + 1
    config_seed = derive_config_seed(base_seed, candidates, dim)
    vectors = generate_vectors(num_movies, dim, config_seed)

    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    with open(filepath, "wb") as f:
        # Header (12 bytes): magic[4], num_movies (uint32), vector_dim (uint32)
        f.write(struct.pack("<4sII", MAGIC_BYTES, num_movies, dim))

        # Metadata table: num_movies * (uint64 wiki_id + char[128] title)
        meta_chunks = []
        for idx in range(num_movies):
            wiki_id = idx + 1  # 1 = query, 2..candidates+1 = candidates
            title = "Synthetic Query" if wiki_id == QUERY_WIKI_ID else f"Synthetic Candidate {idx}"
            title_bytes = title.encode("utf-8")[: MAX_TITLE_LEN - 1].ljust(MAX_TITLE_LEN, b"\x00")
            meta_chunks.append(struct.pack("<Q", wiki_id) + title_bytes)
        f.write(b"".join(meta_chunks))

        # Contiguous float32 vector buffer
        f.write(vectors.tobytes())

    exp_size = expected_file_size(num_movies, dim)
    act_size = os.path.getsize(filepath)
    if act_size != exp_size:
        raise RuntimeError(f"MVE1 size mismatch for {filepath}: {act_size} != {exp_size}")

    return {
        "path": filepath,
        "candidates": candidates,
        "num_movies": num_movies,
        "dim": dim,
        "query_id": QUERY_WIKI_ID,
        "base_seed": base_seed,
        "config_seed": config_seed,
        "size_bytes": act_size,
        "sha256": sha256_file(filepath),
    }


def ensure_dataset(
    output_dir: str,
    candidates: int,
    dim: int,
    base_seed: int = DEFAULT_SEED,
    force: bool = False,
) -> tuple[dict, bool]:
    """
    Return (metadata_dict, reused_flag) for the requested synthetic dataset.

    Reuses an existing file ONLY if both its byte size matches the MVE1 contract
    AND its SHA-256 digest matches the recorded digest in synthetic_manifest.json.
    If the file is missing, unrecorded, or modified on disk, it is regenerated.
    """
    filename = dataset_filename(candidates, dim, base_seed)
    filepath = os.path.join(output_dir, filename)
    num_movies = candidates + 1
    exp_size = expected_file_size(num_movies, dim)

    if not force and os.path.isfile(filepath) and os.path.getsize(filepath) == exp_size:
        recorded_sha = _lookup_recorded_sha256(output_dir, filename, candidates, dim, base_seed)
        if recorded_sha is not None:
            actual_sha = sha256_file(filepath)
            if actual_sha == recorded_sha:
                return (
                    {
                        "path": filepath,
                        "candidates": candidates,
                        "num_movies": num_movies,
                        "dim": dim,
                        "query_id": QUERY_WIKI_ID,
                        "base_seed": base_seed,
                        "config_seed": derive_config_seed(base_seed, candidates, dim),
                        "size_bytes": exp_size,
                        "sha256": actual_sha,
                    },
                    True,
                )

    info = write_mve1_synthetic(filepath, candidates, dim, base_seed)
    _save_manifest_entry(output_dir, info)
    return info, False


def generate_all_sweep_datasets(
    output_dir: str = DEFAULT_OUTPUT_DIR,
    base_seed: int = DEFAULT_SEED,
    force: bool = False,
    datasets: list[tuple[int, int]] | None = None,
) -> dict:
    """Generate (or reuse) all synthetic datasets needed for the benchmark sweeps."""
    target_datasets = datasets if datasets is not None else get_sweep_datasets()
    os.makedirs(output_dir, exist_ok=True)
    records = []
    for candidates, dim in target_datasets:
        info, reused = ensure_dataset(output_dir, candidates, dim, base_seed=base_seed, force=force)
        info["reused"] = reused
        records.append(info)
        status = "REUSED" if reused else "GENERATED"
        size_mb = info["size_bytes"] / (1024.0 * 1024.0)
        print(
            f"  [{status:9s}] c={candidates:<5d} (N={info['num_movies']:<5d}) "
            f"dim={dim:<3d}  {size_mb:6.2f} MB  sha256={info['sha256'][:12]}  -> {info['path']}"
        )

    return _load_manifest(output_dir)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse synthetic workload generation options."""
    parser = argparse.ArgumentParser(
        description="Generate reproducible synthetic MVE1 datasets for Issue #17."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Base RNG seed (default: {DEFAULT_SEED})")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--force", action="store_true", help="Regenerate files even if they already exist")
    parser.add_argument("--candidates", type=int, help="Generate only a single dataset with this candidate count")
    parser.add_argument("--dim", type=int, help="Vector dimension when --candidates is set (default: 384)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Generate the requested synthetic corpora and return the CLI exit status."""
    args = parse_args(argv)
    print(f"Synthetic MVE1 Generator (seed={args.seed}, output_dir={args.output_dir})")
    if args.candidates is not None:
        dim = args.dim if args.dim is not None else REF_DIM
        if args.candidates <= 0 or dim <= 0:
            print("Error: --candidates and --dim must be positive integers.", file=sys.stderr)
            return 1
        generate_all_sweep_datasets(
            output_dir=args.output_dir,
            base_seed=args.seed,
            force=args.force,
            datasets=[(args.candidates, dim)],
        )
    else:
        generate_all_sweep_datasets(
            output_dir=args.output_dir,
            base_seed=args.seed,
            force=args.force,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
