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

# Reference configuration (Issue #17 AC 2)
REF_CANDIDATES = 40000
REF_DIM = 384
REF_K = 10
REF_WORKERS = 4

# Unique (candidates, dim) datasets required for all four one-at-a-time sweeps:
#   - Candidate count: 1,000, 10,000, 40,000 (at dim=384)
#   - Vector length:   128, 384, 385         (at candidates=40,000)
#   - K sweep (1, 10, 100) and OpenMP workers sweep (1, 2, 4, 8) reuse (40,000, 384).
SWEEP_DATASETS = [
    (1000, 384),
    (10000, 384),
    (40000, 384),
    (40000, 128),
    (40000, 385),
]


def dataset_filename(candidates: int, dim: int, seed: int) -> str:
    return f"synth_c{candidates}_d{dim}_s{seed}.bin"


def derive_config_seed(base_seed: int, candidates: int, dim: int) -> int:
    """Derive a deterministic 64-bit seed per (base_seed, candidates, dim)."""
    token = f"csc612m-mve1-synth:{base_seed}:{candidates}:{dim}".encode("utf-8")
    digest = hashlib.sha256(token).digest()
    return int.from_bytes(digest[:8], "little")


def expected_file_size(num_movies: int, dim: int) -> int:
    return 12 + (num_movies * 136) + (num_movies * dim * 4)


def sha256_file(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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
    Reuses an existing file if its size matches the MVE1 contract (unless force=True).
    """
    filepath = os.path.join(output_dir, dataset_filename(candidates, dim, base_seed))
    num_movies = candidates + 1
    exp_size = expected_file_size(num_movies, dim)

    if not force and os.path.isfile(filepath) and os.path.getsize(filepath) == exp_size:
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
                "sha256": sha256_file(filepath),
            },
            True,
        )

    info = write_mve1_synthetic(filepath, candidates, dim, base_seed)
    return info, False


def generate_all_sweep_datasets(
    output_dir: str = DEFAULT_OUTPUT_DIR,
    base_seed: int = DEFAULT_SEED,
    force: bool = False,
    datasets: list[tuple[int, int]] | None = None,
) -> dict:
    """Generate (or reuse) all synthetic datasets needed for the benchmark sweeps."""
    target_datasets = datasets if datasets is not None else SWEEP_DATASETS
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

    manifest = {
        "contract": "MVE1",
        "base_seed": base_seed,
        "query_id": QUERY_WIKI_ID,
        "reference_config": {
            "candidates": REF_CANDIDATES,
            "dim": REF_DIM,
            "k": REF_K,
            "workers": REF_WORKERS,
        },
        "datasets": records,
    }
    manifest_path = os.path.join(output_dir, "synthetic_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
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
