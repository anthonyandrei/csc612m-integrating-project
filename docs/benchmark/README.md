# Benchmark results

The [project report](../project-report.md) explains the method, compares query times, and records the double-precision correctness check.

## Full movie corpus

The Release x64 runs used query ID `30007` with `K=10` on 42,207 movies.

- [Scalar log](scalar.md)
- [SIMD log](simd.md)
- [Multicore log, four workers](multicore.md)

## Synthetic workloads

The saved sweep covers 24 configurations using seed `6122026`. Download the [CSV](synthetic/synthetic_results.csv) or [JSON](synthetic/synthetic_results.json) for per-configuration timings, workload hashes, and commands.

## Archive

The [earlier scalar run](archive/scalar-earlier-run.txt) records a previous measurement. The report uses the Release x64 scalar log linked above.
