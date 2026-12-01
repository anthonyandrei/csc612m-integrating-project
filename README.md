# SIMD and multicore acceleration for movie recommendations

CSC612M (Advanced Computer Architecture), De La Salle University, 1st Term SY 2026-2027.

This command-line program finds similar movies by comparing their plot embeddings. It includes a scalar C baseline, a single-thread AVX2 implementation, and an OpenMP implementation that combines AVX2 scoring with per-worker top-K selection.

## Final report

- [Project report](docs/project-report.md)
- [Project report video](https://drive.google.com/file/d/162-6UkgrapOgT_f1z5b2WkLdyxZsifQu/view?usp=sharing)
- [Source and Visual Studio build](Project1.sln)
- [Correctness output and benchmark logs](docs/benchmark/README.md)

## Mid-milestone

- [Mid-milestone video](https://drive.google.com/file/d/12p9rj7fIBnkOU6R-_yARsYb9zws33eut/view?usp=sharing)

## Proposal

- [Proposal document](docs/proposal-doc.pdf)
- [Proposal video](https://drive.google.com/file/d/1ja09MC404rA_IRstCRpHqdqC-wjBU5wy/view?usp=sharing)

## Run the sample on Windows

1. Install Visual Studio with the Desktop development with C++ workload and the MSVC v143 toolset. Install NASM and make sure `nasm` is on `PATH` before opening Visual Studio.
2. Open [Project1.sln](Project1.sln), select **Release | x64**, and build the solution. The benchmark modes that use SIMD require AVX2.
3. From the repository root in PowerShell, run the executable against the included 16-movie fixture.

```powershell
.\x64\Release\Project1.exe data\sample_movies.bin 30007 5 both
.\x64\Release\Project1.exe data\sample_movies.bin 30007 5 multicore 4
```

The fixture is ready to use. Python is needed for generating datasets and running the synthetic benchmark driver.

The Visual Studio console below shows a four-worker run on the full corpus.

![Visual Studio console showing ten recommendations, query time, and verify=ok for a four-worker full-corpus run.](docs/benchmark/figures/sample-execution.png)

## Search modes

The arguments are `<corpus.bin> <query-id> <K> [mode] [partitions-or-workers]`. Use a Wikipedia movie ID present in the corpus and a K from 1 to the number of other movies.

| Mode | Scoring | Result selection |
|---|---|---|
| `scalar` | Scalar C | Full sort |
| `simd` | Single-thread AVX2 | Full sort |
| `both` (default) | Runs scalar and SIMD | Full sort for each |
| `partitioned` | Scalar C over serial partitions | Per-partition top-K heaps and final merge |
| `multicore` | AVX2 over OpenMP worker ranges | Per-worker top-K heaps and final merge |

Partition and worker counts default to 4 and accept values from 1 to 4096. Multicore reports the actual thread count in `threads_used`. Both heap-based modes check their results against a full sort using the same scores. All modes exclude the query and rank by descending score, then ascending movie ID for exact ties.

The executable reports candidate normalization separately from query time. Query time is the median of 30 runs after one warmup. Use the sample for a smoke test and the full corpus or synthetic workloads for timing comparisons.

## Prepare the full movie corpus

The offline pipeline uses `all-MiniLM-L6-v2` to produce 384-dimensional float32 embeddings from the CMU Movie Summary Corpus. Search reads the compiled MVE1 file directly.

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r scripts\requirements.txt
New-Item -ItemType Directory -Force -Path data\raw
Invoke-WebRequest -Uri "http://www.cs.cmu.edu/~ark/personas/data/MovieSummaries.tar.gz" -OutFile "data\raw\MovieSummaries.tar.gz"
tar -xzf data\raw\MovieSummaries.tar.gz -C data\raw MovieSummaries/plot_summaries.txt MovieSummaries/movie.metadata.tsv
.\.venv\Scripts\python.exe scripts\prepare_full_vectors.py
```

On Linux or macOS, create the environment with `python3 -m venv .venv`, install the same requirements with `.venv/bin/python -m pip`, and extract the two archive members into `data/raw/MovieSummaries/`. Run `make prepare-full` to generate the corpus.

- `data/full_movies.bin` is generated locally. The file stores unpadded vectors and the C loader aligns the vector buffer in memory.
- [Manifest](data/reports/manifest.json) records the model name, input hashes, output hash, and counts. The saved corpus contains 42,207 accepted movies.
- [Rejections](data/reports/rejections.csv) records rejected rows and their reasons. The first well-formed row for an ID reserves that ID before metadata and embedding checks. Later rows with the same ID are logged as duplicates.

Run `make verify-full` in a working Make toolchain to load the corpus with the C verifier and compare its movie count with the manifest. Use `make profile-plots` and `make sample-data` to profile plot lengths or regenerate the sample fixture.

## Run checks and benchmarks

Use [the report's reproduction commands](docs/project-report.md#reproducing-the-measurements) to rerun the saved benchmarks with the Visual Studio build.

The [Makefile](Makefile) provides a separate build and test workflow for systems with GNU Make and a compatible C toolchain. On x86-64 it requires NASM. OpenMP defaults to `-fopenmp` and can be set with `OMP_FLAGS` for the installed compiler. Use an OpenMP-enabled build for worker scaling measurements. The sample executable is `tests/movie_search` on Unix and `tests/movie_search.exe` on Windows.

| Command | Purpose |
|---|---|
| `make test` | Run loader, search, SIMD, partition, and multicore correctness checks |
| `make test-synthetic` | Check synthetic dataset generation and sweep coverage, including the 385-component SIMD tail |
| `make multicore-demo` | Run the sample and multicore checks, saving both logs under `results/` |
| `make help` | List other targets |

See the [SIMD verification note](docs/issue-15-simd-verification.md) and the [synthetic workload verification note](docs/issue-17-synthetic-verification.md) for the original checks recorded for those issues.
