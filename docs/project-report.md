# SIMD and multicore acceleration for movie recommendations

CSC612M (Advanced Computer Architecture), De La Salle University, 1st Term SY 2026-2027

## Project overview

The program recommends movies by ranking their plot embeddings by cosine similarity to a query movie. An offline Python pipeline encodes plots from the CMU Movie Summary Corpus with `all-MiniLM-L6-v2` and writes 384-dimensional vectors to an MVE1 binary. The C search program loads that file and returns the top K matches, excluding the query movie itself.

The scalar baseline uses C arithmetic to score every candidate and sorts all scores before returning the top K. The single-thread SIMD mode keeps the full sort and uses 256-bit AVX2 assembly for normalization and dot products. Each vector iteration handles eight float32 values, with a scalar loop for any remaining components. The multicore mode divides candidates among OpenMP workers. Each worker uses the AVX2 dot product and keeps its best K matches in a bounded heap. A final merge produces the ranked results.

## Benchmark method

The benchmarks used the MSVC `Release | x64` build (`v143` project toolset) on Windows. Each reported query time is the median of 30 measured queries after one warmup. Query timing includes query normalization, scoring, and result selection. It also includes worker coordination and the final merge for multicore mode. Candidate normalization is measured separately. File loading, verification, and result printing are outside the query timer.

The full-corpus benchmark uses movie ID `30007` with `K=10`, so each search scores 42,206 candidates from a corpus of 42,207 movies. The synthetic benchmark uses deterministic datasets with seed `6122026`. Its four sweeps cover 24 unique configurations, with the reference configuration reused across sweeps.

The local benchmark machine has an AMD Ryzen 9 5950X (16 cores, 32 logical processors). The debug symbols matching the local Release x64 executable identify the C compiler as MSVC `19.44.35207.1`.

## Full-corpus results

![Horizontal bar chart of median full-corpus query time for scalar, SIMD, and four-worker multicore.](benchmark/figures/full-corpus-query-time.png)

| Mode | Workers used | Candidate normalization (ms) | Median query time (ms) | Query speedup vs. scalar |
|---|---:|---:|---:|---:|
| Scalar | 1 | 34.831 | 15.099 | 1.00× |
| SIMD | 1 | 29.107 | 9.014 | 1.68× |
| Multicore | 4 | 17.516 | 2.906 | 5.20× |

Four-worker multicore search took about one third of the single-thread SIMD query time. Its advantage includes both parallel scoring and bounded top-K selection, so this comparison combines two implementation changes. The worker sweep below compares thread counts within the same multicore implementation.

An independent Python calculation recomputed cosine similarity in double precision for every candidate. All three modes returned the same top 10 movie IDs in the same order as the reference. The largest absolute score differences were `3.034e-7` for scalar and `7.079e-8` for both SIMD and multicore, within the `1e-5` tolerance used for the check.

Full logs: [scalar](benchmark/scalar.md), [SIMD](benchmark/simd.md), and [multicore](benchmark/multicore.md).

### Example recommendation output

For query movie ID `30007` with `K=10`, the four-worker multicore run returned these first three matches.

| Rank | Movie ID | Title | Cosine similarity |
|---:|---:|---|---:|
| 1 | 123417 | The Matrix Reloaded | 0.843974292 |
| 2 | 210998 | The Matrix Revolutions | 0.804281592 |
| 3 | 180606 | The Animatrix | 0.758663177 |

## Synthetic results

All times below are median query times in milliseconds. Scalar and SIMD used one thread. Multicore used four threads except in the worker-count sweep. The tables use the saved [CSV](benchmark/synthetic/synthetic_results.csv) and [JSON](benchmark/synthetic/synthetic_results.json) exports.

### Candidate count

Vector dimension was 384 and `K=10`.

| Candidates | Scalar (ms) | SIMD (ms) | Multicore (ms) |
|---:|---:|---:|---:|
| 1,000 | 0.2873 | 0.0900 | 0.0565 |
| 10,000 | 3.2519 | 1.3624 | 0.3087 |
| 40,000 | 13.6696 | 7.2758 | 2.6656 |

Query time rose with candidate count in every mode. Four-worker multicore was fastest at all three sizes.

### Vector dimension

Candidate count was 40,000 and `K=10`.

| Dimension | Scalar (ms) | SIMD (ms) | Multicore (ms) |
|---:|---:|---:|---:|
| 128 | 7.1655 | 5.3415 | 0.8618 |
| 384 | 13.6696 | 7.2758 | 2.6656 |
| 385 | 13.6697 | 7.4694 | 2.3821 |

All three modes were fastest at dimension 128. Dimension 385 exercises the SIMD tail with one leftover component. These runs use different datasets for each dimension, so the difference between 384 and 385 does not isolate the cost of that component.

### Result count

Candidate count was 40,000 and vector dimension was 384.

| K | Scalar (ms) | SIMD (ms) | Multicore (ms) |
|---:|---:|---:|---:|
| 1 | 13.6448 | 8.0267 | 2.4182 |
| 10 | 13.6696 | 7.2758 | 2.6656 |
| 100 | 13.6631 | 7.6694 | 2.4722 |

Scalar stayed within about 0.03 ms across the three values of K. SIMD and multicore times varied without a consistent trend as K increased. Every mode still scored the full candidate set.

### Worker count

Candidate count was 40,000, vector dimension was 384, and `K=10`. The requested worker count matched the number of threads used in each run.

![Line chart of multicore query time with 1, 2, 4, and 8 workers. The time rises slightly from two to four workers.](benchmark/figures/query-time-by-worker-count.png)

| Workers | Multicore query time (ms) | Speedup vs. one worker |
|---:|---:|---:|
| 1 | 4.2223 | 1.00× |
| 2 | 2.5210 | 1.67× |
| 4 | 2.6656 | 1.58× |
| 8 | 1.8472 | 2.29× |

Eight workers gave the lowest measured query time. Two workers were slightly faster than four in this sweep, so the measured gains did not increase at every step. The timings give the median within each configuration and do not quantify variation across independent benchmark sessions.

## Reproducing the measurements

From the repository root in PowerShell, build `Project1` in `Release | x64` and run the executable with the same corpus and query. The [repository README](../README.md) describes how to prepare the corpus.

```powershell
.\x64\Release\Project1.exe data\full_movies.bin 30007 10 scalar
.\x64\Release\Project1.exe data\full_movies.bin 30007 10 simd
.\x64\Release\Project1.exe data\full_movies.bin 30007 10 multicore 4
python scripts\run_synthetic_benchmarks.py --binary x64\Release\Project1.exe --modes scalar simd --multicore-mode multicore --report-dir docs\benchmark\synthetic
```

## Conclusion

On the full corpus, replacing the scalar kernels with AVX2 reduced median query time from 15.10 ms to 9.01 ms. Adding OpenMP workers and bounded top-K selection brought it to 2.91 ms with four workers and preserved the reference top 10 for the tested query. These measurements cover search latency on precomputed embeddings. They do not measure the time to encode plots or whether users find the recommendations relevant.

## Lessons and unfinished evaluation

The full-corpus comparison showed why the choice of top-K algorithm matters when interpreting parallel speedup. Multicore search changed both the scoring schedule and the selection algorithm, so the worker-count sweep gives a more direct comparison of thread scaling. The four-worker run was slightly slower than the two-worker run in that sweep, which makes it worth measuring worker counts on the machine used for the demo.

The evaluation still leaves open how much timings vary across independent sessions and how much speedup comes from the heap-based selection alone. Recommendation relevance and end-to-end time including embedding generation remain unmeasured.
