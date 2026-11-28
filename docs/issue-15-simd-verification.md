# Issue #15 — Single-Thread SIMD Search with SIMD Normalization Verification

- **Issue**: [#15 Run single-thread SIMD search with SIMD normalization](https://github.com/anthonyandrei/csc612m-integrating-project/issues/15)
- **Parent Milestone**: [#13 Week 13 final milestone](https://github.com/anthonyandrei/csc612m-integrating-project/issues/13)
- **Branch**: `feature/issue-15-simd-normalization`

## Implementation Summary

- **AVX2 Normalization Kernel (`src/normalize_simd_x64.asm`)**:
  - Implements `void normalize_movie_simd(const float* raw, float* normalized, uint32_t dim)` using 256-bit AVX2 registers (`YMM0`–`YMM5`, volatile-only across both Windows x64 and System V AMD64 ABIs).
  - Uses the same overflow-safe 3-pass max-abs scaling algorithm as scalar `normalize_movie`:
    1. Pass 1: `scale = max_i |raw[i]|` (`vandps` + `vmaxps`, horizontal max + scalar remainder loop).
    2. Pass 2: `sum = sum_i (raw[i] / scale)^2` (`vdivps` + `vmulps` + `vaddps`, horizontal sum + scalar remainder loop), then `inv_norm = 1.0f / sqrt(sum)`.
    3. Pass 3: `normalized[i] = (raw[i] / scale) * inv_norm` (`vdivps` + `vmulps`, scalar remainder loop).
  - Supports arbitrary dimensions (including `dim < 8` and `dim % 8 != 0` remainders), extreme finite values (`FLT_MAX`), and in-place normalization (`raw == normalized`).
- **Single-Thread SIMD Search (`src/main.c`)**:
  - Candidate vectors are normalized once outside the query timer via `normalize_candidates()` and reported separately as `candidate_normalization_ms`.
  - In `simd` mode, both candidate normalization and query normalization call `normalize_movie_simd`, and scoring calls `dot_product_simd_ymm`.
  - In `scalar` and `partitioned` modes, scalar `normalize_movie` and scalar dot product are preserved as the baseline.
  - In `both` mode, scalar candidate normalization + scalar search and SIMD candidate normalization + SIMD search are timed separately and reported (`scalar_normalization_ms`, `simd_normalization_ms`, `scalar_median_ms`, `simd_median_ms`, `speedup`).
- **Documented Tolerance**:
  - `SCORE_TOLERANCE = 1e-5` against independent double-precision normalization (`reference_normalize`) and cosine similarity (`reference_cosine` / `reference_score_dim`).
  - Covered across remainder dimensions (`1, 2, 3, 7, 8, 9, 11, 15, 16, 31, 32, 383, 384, 385`), `FLT_MAX` scaling, exact tie-breaking, query exclusion, and invalid-input validation in `tests/test_simd.c` and `tests/test_search.c`.

---

## Windows x64 MSVC Release Verification Commands (AC 4)

Run the following commands from a **Visual Studio x64 Native Tools Command Prompt** in the repository root:

### 1. Build Release|x64 via MSBuild (MSVC + NASM)

```bat
msbuild Project1.sln /p:Configuration=Release /p:Platform=x64 /t:Rebuild
```

### 2. Run the Single-Thread SIMD Search (`scalar`, `simd`, and `both`)

On the sample corpus (`data\sample_movies.bin`, query `30007` = *The Matrix*, `K=5`):

```bat
x64\Release\Project1.exe data\sample_movies.bin 30007 5 scalar
x64\Release\Project1.exe data\sample_movies.bin 30007 5 simd
x64\Release\Project1.exe data\sample_movies.bin 30007 5 both
```

On the full CMU corpus (if `data\full_movies.bin` is present, query `30007` = *The Matrix*, `K=10`):

```bat
x64\Release\Project1.exe data\full_movies.bin 30007 10 scalar
x64\Release\Project1.exe data\full_movies.bin 30007 10 simd
x64\Release\Project1.exe data\full_movies.bin 30007 10 both
```

### 3. Build and Run the SIMD Kernel & End-to-End Verification Tests on MSVC x64

```bat
nasm -f win64 src\dot_simd_x64.asm -o build\vs\x64\Release\dot_simd_x64.obj
nasm -f win64 src\normalize_simd_x64.asm -o build\vs\x64\Release\normalize_simd_x64.obj
cl /nologo /O2 /W3 /Iinclude tests\test_simd.c src\movie_loader.c src\movie_search.c src\simd_support.c build\vs\x64\Release\dot_simd_x64.obj build\vs\x64\Release\normalize_simd_x64.obj /Fe:tests\test_simd.exe
tests\test_simd.exe

copy /Y x64\Release\Project1.exe tests\movie_search.exe
cl /nologo /O2 /W3 /Iinclude tests\test_search.c /Fe:tests\test_search.exe
tests\test_search.exe
```

---

## Windows x64 MSVC Release Output (To Be Recorded on Windows x64)

> **Note:** Implementation and cross-format NASM assembly were verified on macOS ARM64 (`arm64`). Paste the actual Windows x64 MSVC Release command output below after running the commands above on a Windows x64 AVX2 machine.

```text
<Paste Windows x64 MSVC Release output from msbuild, Project1.exe, test_simd.exe, and test_search.exe here>
```

---

## Local Verification Log (macOS ARM64 + NASM Cross-Assembly)

- `nasm -f win64 src/normalize_simd_x64.asm` — **PASS** (0 errors, 0 warnings)
- `nasm -f elf64 src/normalize_simd_x64.asm` — **PASS** (0 errors, 0 warnings)
- `nasm -f macho64 src/normalize_simd_x64.asm` — **PASS** (0 errors, 0 warnings)
- `make test` (`test_loader`, `test_search`, `test_simd_support`, `test_simd`, `test_partition`) — **PASS** (all assertions passed with `-Wall -Wextra -pedantic -std=c11`)

Sample runnable output (`./tests/movie_search data/sample_movies.bin 30007 5 both`):

```text
movies=16 dimension=384 query=30007 K=5 runs=30 warmups=1
candidate_normalization_ms=0.008000 query_median_ms=0.003000 scalar_normalization_ms=0.009000 simd_normalization_ms=0.008000 scalar_median_ms=0.003000 simd_median_ms=0.003000 speedup=1.00x
result	23270459	Inception	0.417729497
result	2466773	The Godfather	0.353045642
result	4273140	Avatar	0.341090858
result	1009041	Fight Club	0.326255739
result	30625	The Shawshank Redemption	0.315926492
```
