# How to benchmark Lynx

A `10+6` run reports 56.56 GB/s for one missing 1 MiB shard. A reader looking for bytes restored per second should divide by ten. The [six-parity driver](adapters/bench_shootout_10plus6.cpp) counts the whole stripe, while the [summary adapter](adapters/bench_adapter_lynx.cpp) counts the outputs of a repair.

Start with [the worked calculation](../docs/BENCHMARKS.md) or [the table key](../docs/benchmark_tables.md). All commands below run from the repository root. Use a new output directory for each timed run.

## Can I check the harness without installing competitors?

On Linux with CMake 3.22+, C11, C++20 and Python 3, build the harness and Lynx adapter. Use the smoke checks for correctness and accounting. Ignore the timings they print.

```bash
cmake -S bench -B build-bench -DCMAKE_BUILD_TYPE=Release
cmake --build build-bench --parallel --target lynx_bench_harness bench_adapter_lynx
build-bench/bench/lynx_bench_harness --smoke
build-bench/bench/adapters/bench_adapter_lynx --smoke
python3 -B scripts/run_lynx_benchmarks.py --self-test
```

The [harness](lynx_bench_harness.cpp) checks interval merging, sector counts and an XOR microbenchmark. [Allocation wrapping](common/lynx_bench_alloc_audit.hpp) on Linux checks that three positive controls are visible before counting hot-path allocations.

Sanitizers can disable wrapping. An empty counter means unavailable.

## Which implementations am I comparing?

Use [competitors.lock](competitors.lock) for exact revisions, field choices and build constraints. The table distinguishes timed code in this tree from external libraries.

| Workload | Code that runs |
| --- | --- |
| Clay101, Flat-T16 and local repair | [Lynx adapter](adapters/bench_adapter_lynx.cpp), profiles `101`, `230`, `300`, `311` and `312` |
| Six parity drives | [Dedicated one-thread driver](adapters/bench_shootout_10plus6.cpp), profiles `105`, `106`, `300` and `312` plus optional Cheetah and ISA-L |
| Intel ISA-L RS | [Cauchy matrix adapter](adapters/bench_adapter_isal.cpp) |
| Ceph-CLAY and reference CLAY layouts | [In-tree coupled-layer implementations](adapters/bench_adapter_clay_ref.cpp) using ISA-L, with separate partial repair and full decode |
| Five-group LESS and Ceph LRC | [Incidence adapter](adapters/bench_adapter_less_incidence.cpp) and [LRC model](common/lynx_bench_ceph_lrc.hpp) using ISA-L |
| Cheetah and Leopard2 | [Cheetah](adapters/bench_adapter_cheetah.cpp) and [Leopard2](adapters/bench_adapter_leopard.cpp) in separate processes, linked to the supplied checkouts |
| Upstream LESS and spool-labs/clay | [C++ adapter](adapters/bench_adapter_less_official.cpp) and [Rust runner](external/spool_clay_runner/Cargo.toml) in the external suite |

A Ceph label identifies the algorithm being modeled. The process runs local codec operations and omits the Ceph storage service. The [ISA-L bridge](common/lynx_bench_isal.hpp) converts coefficients between field representations when needed.

## How do I check a comparison build?

Supply an ISA-L installation prefix with headers and library. Point the optional source paths at the pinned Cheetah and Leopard trees or omit a path to build without that competitor. Check the emitted statuses, as an unavailable adapter can report `UNSUPPORTED`.

```bash
cmake -S bench -B build-compare -DCMAKE_BUILD_TYPE=Release \
  -DLYNX_ISAL_ROOT=/path/to/isa-l-prefix \
  -DLYNX_CHEETAH_SOURCE_DIR=/path/to/cheetah \
  -DLYNX_LEOPARD_SOURCE_DIR=/path/to/leopard
cmake --build build-compare --parallel
ctest --test-dir build-compare --output-on-failure
python3 -B scripts/run_lynx_benchmarks.py \
  --build-dir build-compare --out-dir build-compare/smoke \
  --threads 1 --smoke-test
python3 -B scripts/validate_results_schema.py \
  --results-dir build-compare/smoke --lockfile bench/competitors.lock
```

The standalone Ceph LRC test and the runner's in-tree CLAY and LESS comparisons expect ISA-L. For a correctness check without that library, invoke `bench_adapter_ceph_lrc`, `bench_adapter_clay_ref` or `bench_adapter_less_incidence` directly with `--smoke --allow-scalar`. Keep scalar results separate from SIMD comparisons.

The root project's `-DLYNX_BUILD_BENCHMARKS=ON` also enables the [shared targets](../cmake/track_bench.cmake). The [standalone build](CMakeLists.txt) adds the separate Ceph LRC target and can build upstream LESS with `LYNX_LESS_DIR` and `LYNX_GF_COMPLETE_ROOT`.

## How do I collect a timed run?

On a quiet Linux host, restrict process affinity to the CPUs you intend to use. The [runner](../scripts/run_lynx_benchmarks.py) selects the lowest allowed CPU for single-thread tests. The published summary used CPU 2 and monitored its SMT sibling as well.

```bash
python3 -B scripts/run_lynx_benchmarks.py \
  --build-dir build-compare --out-dir build-compare/measured \
  --lockfile bench/competitors.lock --threads 1 \
  --microscope --families all --cache-regime auto
python3 -B scripts/validate_results_schema.py \
  --results-dir build-compare/measured --lockfile bench/competitors.lock
```

The `--microscope` preset checks one-minute load average against 0.15 for at least 30 seconds, screens for competing processes and limits outside CPU activity to 5% on monitored cores. Confirm the recorded affinity, contamination flags and allocation wrapping in `provenance_manifest.json`.

| Option | Scope |
| --- | --- |
| `--threads` | Harness, Cheetah and Leopard adapters. The Lynx summary adapter runs on one core. |
| `--families` | Lynx summary selection, `all` or a comma list of `clay,cyclic,lrc` |
| `--isa-sweep`, `--shard-sizes`, `--reps` | Lynx backends, comma-separated byte sizes and repetitions |
| `--cache-regime` | `auto`, `warm_cache`, `cold_dram` or `both` |
| `--max-ring-mib`, `--max-op-ms` | Lynx rotating-buffer memory and per-operation time limits. Check which rows and how many observations remain. |

The runner writes `raw/`, `summary/`, `diagnostics_report.json` and `provenance_manifest.json`. Match the operation, requested size, effective size, backend, cache setting and thread count before calculating ratios. Empty p99 fields indicate too few samples for the runner's 1,000-observation threshold.

<details>
<summary>Where do the six-parity and external CSVs come from?</summary>

With ISA-L enabled, the dedicated `10+6` program calls AVX-512+GFNI entry points directly. Run that build on a compatible CPU with the required ISA-L symbols.

It checks the codes and output bytes, then times the selected cases. The optional `--pin-cpu` accepts a logical CPU in your affinity mask.

```bash
build-compare/bench/adapters/bench_shootout_10plus6 \
  --cache both --sizes 32768,65536,262144,1048576 \
  --csv build-compare/one-thread.csv
```

This driver produces the one-thread format. The [eight-thread run](../results/lynx_10plus6_8t_9980x_r6.csv) and [width sweep](../results/lynx_r6_multigeom_9980x.csv) are separate inputs to the plots. Setting `--threads 8` on the Python runner does not regenerate them.

The [external runner](scripts/run_external_simd_competitors.py) fetches pinned sources, applies the LESS build and lifecycle patches in its scratch tree, builds dependencies and writes independent CSVs. Use a fresh scratch directory and provide Git, GNU build tools, a static ISA-L library and Cargo.

```bash
python3 -B bench/scripts/run_external_simd_competitors.py \
  --work-dir build-compare/external-work \
  --out-dir build-compare/external-results \
  --isal-root /path/to/isa-l-prefix
```

</details>

## How do I verify the published data and plot the six charts?

Run the commands below from the repository root. `plot_benchmarks.py --verify-only` checks the published summaries and manifest without writing charts or tables. The full schema validator above needs a local run with raw observations.

`plot_lynx_benchmarks.py` produces four charts from the summaries and two more from the three six-parity CSVs. It also reads `results/rs_competitors_summary/` when present.

```bash
python3 -B scripts/plot_benchmarks.py --self-test
python3 -B scripts/plot_benchmarks.py --results-dir results --verify-only
python3 -B -W error::UserWarning scripts/plot_lynx_benchmarks.py \
  --summary-dir results/summary --manifest results/provenance_manifest.json \
  --lockfile bench/competitors.lock \
  --r6-shootout-csv results/lynx_10plus6_shootout_9980x_r6.csv \
  --r6-8t-csv results/lynx_10plus6_8t_9980x_r6.csv \
  --r6-multigeom-csv results/lynx_r6_multigeom_9980x.csv \
  --out-dir build-bench/charts
```

Plotting uses NumPy and Matplotlib. For your own hardware, set `--cpu-label` and use matching input files throughout. Inspect the chart labels and cross-check them against the [adapter masks](../docs/benchmark_tables.md#which-nodes-failed) and CSV rows before quoting a result.

### What if I have the full archive?

Reserve `--require-all-29` for a complete archive. The flag retains its original name, but the [validator](../scripts/plot_benchmarks.py) checks 30 distinct geometry and adapter pairs. The published summaries cover nine, so this flag reports 21 missing.

With a complete archive under `archive/results`, direct both diagnostic outputs away from the published charts and hand-edited tables.

```bash
python3 -B -W error::UserWarning scripts/plot_benchmarks.py \
  --results-dir archive/results --require-all-29 \
  --out-charts build-bench/diagnostics --out-tables build-bench/generated.md
```
