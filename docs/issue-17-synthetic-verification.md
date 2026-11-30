# Issue #17 — Reproducible Synthetic Workloads & Benchmark Runner

- **Issue**: [#17 Generate and run reproducible synthetic workloads](https://github.com/anthonyandrei/csc612m-integrating-project/issues/17)
- **Parent Milestone**: [#13 Week 13 final milestone](https://github.com/anthonyandrei/csc612m-integrating-project/issues/13)
- **Branch**: `feature/issue-17-synthetic-workloads`

> **Separation from real-movie runs:** All synthetic datasets are written to `data/synthetic/` (gitignored), and all synthetic sweep outputs are written to `data/reports/synthetic/` (`synthetic_results.csv` and `synthetic_results.json`), completely separate from `data/sample_movies.bin`, `data/full_movies.bin`, and `data/reports/manifest.json`.

---

## Fixed Seed & Dataset Contract

- **Base Seed**: `6122026` (deterministic per-config 64-bit seed derived via SHA-256 of `csc612m-mve1-synth:<base_seed>:<candidates>:<dim>`).
- **Binary Format**: `MVE1` (`include/movie_contract.h`), raw unnormalized `float32` vectors drawn from `N(0, 1)` with norm guard (`>= 1e-3`, well above `MOVIE_CONTRACT_MIN_NORM = 1e-6f`).
- **Record Count Convention**: Each file stores `candidates + 1` records (`wiki_id = 1` is `"Synthetic Query"`, `wiki_id = 2..candidates+1` are candidates) so that after `movie_search` excludes the query movie, **exactly `candidates`** vectors are scored.
- **Reuse Guarantee**: Only **5** unique `.bin` files are generated for all four sweeps; `synth_c40000_d384_s6122026.bin` is reused unchanged across the reference point, all `K` values (`1, 10, 100`), and all OpenMP worker counts (`1, 2, 4, 8`).

| Dataset | Candidates | `num_movies` | Dim | SHA-256 (prefix) | Reused By |
| --- | ---: | ---: | ---: | --- | --- |
| `synth_c1000_d384_s6122026.bin` | 1,000 | 1,001 | 384 | `7c6db1e533d5` | Candidate sweep |
| `synth_c10000_d384_s6122026.bin` | 10,000 | 10,001 | 384 | `3dbb9f3fd47c` | Candidate sweep |
| `synth_c40000_d384_s6122026.bin` | 40,000 | 40,001 | 384 | `64f090e7eb82` | Reference, Candidate, Dim, K, and Worker sweeps |
| `synth_c40000_d128_s6122026.bin` | 40,000 | 40,001 | 128 | `ea8792d779b3` | Dimension sweep |
| `synth_c40000_d385_s6122026.bin` | 40,000 | 40,001 | 385 | `e51b478396ee` | Dimension sweep (AVX2 remainder: `48*8 + 1`) |

---

## Agreed One-at-a-Time Sweep Matrix

Reference configuration: **40,000 candidates, dim = 384, K = 10, OpenMP workers = 4**.

| Setting | Swept Values | Applies To |
| --- | --- | --- |
| Candidate count | `1,000`, `10,000`, `40,000` | All modes |
| Vector length | `128`, `384`, `385` | All modes |
| `K` | `1`, `10`, `100` | All modes |
| OpenMP workers | `1`, `2`, `4`, `8` | Multicore mode only (`--multicore-mode <mode>`) |

---

## Reproducible Commands

### macOS / Linux (`Makefile`)

```bash
# 1. Verify determinism, dataset reuse, sweep plan, and dim=385 remainder end-to-end
make test-synthetic

# 2. Generate the 5 synthetic MVE1 datasets into data/synthetic/
make generate-synthetic

# 3. Run the synthetic sweeps on existing modes (scalar, simd)
make run-synthetic
```

### Windows x64 MSVC Release

```bat
:: Build Release|x64 first
msbuild Project1.sln /p:Configuration=Release /p:Platform=x64 /t:Rebuild

:: Verify synthetic generator and runner (including dim=385 remainder)
python scripts\test_synthetic_workloads.py --binary x64\Release\Project1.exe

:: Run full synthetic sweeps on scalar + simd
python scripts\run_synthetic_benchmarks.py --binary x64\Release\Project1.exe --modes scalar simd

:: Once Issue #16 (OpenMP multicore) is merged, include the worker sweep (1, 2, 4, 8):
python scripts\run_synthetic_benchmarks.py --binary x64\Release\Project1.exe --modes scalar simd --multicore-mode <openmp_mode_name>
```

---

## Verification Notes

- `make test-synthetic`: **PASS**
  - `test_determinism_reuse_and_tamper_detection`: byte-identical SHA-256 across independent generations, mtime unchanged on valid cache reuse, and automatic regeneration when vector bytes are modified without changing file size.
  - `test_sweep_plan_and_shared_datasets`: verified shared single source of truth between generator and runner (`(40000, 384, 10, 4)` reference, 7 points per non-multicore mode, 10 points for multicore mode, worker sweep strictly restricted to multicore mode).
  - `test_parse_threads_used`: verified parsing of actual `threads_used` when OpenMP caps thread count below `requested_workers`.
  - `test_end_to_end_runner`: verified `scalar`, `simd`, and `partitioned` (with worker sweep `1, 2, 4, 8`) including `dim = 385` remainder parity.
- **No ARM64 fallback timings checked in**: `data/reports/synthetic/synthetic_results.{csv,json}` are generated locally on demand by `run_synthetic_benchmarks.py` so that macOS ARM64 C-fallback timings are never committed in place of Windows x64 MSVC AVX2/OpenMP benchmark results.
- **Windows path handling**: `--binary` and dataset paths are resolved with `os.path.abspath()` before launching `subprocess.run`, so forward-slash relative paths like `x64/Release/Project1.exe` launch cleanly on Windows.
