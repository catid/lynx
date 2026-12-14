# Lynx Benchmark Harness and Competitor Suite (Track F)

This directory contains the reproducible competitor lockfile, dual logical/physical I/O accounting headers, process-isolated competitor adapters, and quiet-host orchestration tooling for Lynx.

## Layout

| Path | Role |
|---|---|
| [`competitors.lock`](competitors.lock) | Pinned upstream repositories, 40-hex commit SHAs, fairness patch contracts (all 5 `LESS` patches), `5-Group GF(2^8) LESS-Incidence` parameters, and `Ceph d = h + 1` LRC reference parameters. |
| [`common/lynx_bench_prng.hpp`](common/lynx_bench_prng.hpp) | Master seed `987` `SplitMix64` + `Xoshiro256**` stream-separated payload generator and 64-byte aligned buffers. |
| [`common/lynx_bench_io_metrics.hpp`](common/lynx_bench_io_metrics.hpp) | Strict upward shard alignment, canonical interval union, `4 KiB`-aligned sector overread/coalescing/split-command accounting, Cold-DRAM ring sizing, and labeled `[MODEL]`/`[DERIVED]` device/network evaluators. |
| [`common/lynx_bench_schema.hpp`](common/lynx_bench_schema.hpp) | Exact 41-column `COMMON_KEY` CSV writer, Axis 1/2/5 raw schemas, and Linux CPU pinning helpers. |
| [`common/lynx_bench_gf256.hpp`](common/lynx_bench_gf256.hpp) | Self-contained `GF(2^8)` arithmetic supporting both `0x11B` (AES / Lynx / Clay / 5-Group LESS-Incidence) and `0x11D` (Ceph / Jerasure / ISA-L). |
| [`lynx_bench_harness.cpp`](lynx_bench_harness.cpp) | Core dual-metric harness verifying `4 KiB` coalescer anchors, positive-control zero-malloc link-time hooks (`-Wl,--wrap`), and 1T/MT `lynx_xor_diff` goodput. |
| [`adapters/bench_adapter_lynx.cpp`](adapters/bench_adapter_lynx.cpp) | Direct C11 ABI adapter linking `lynx::lynx`. |
| [`adapters/bench_adapter_clay_ref.cpp`](adapters/bench_adapter_clay_ref.cpp) | Reference Coupled-Layer Clay MSR adapter (`ceph_clay_is_repair_msb`, `clay_linear_lsb`, `clay_balanced_c4_c5`, `clay_hot_group0`, `ceph_clay_full_decode`) with `nullptr`-enforced partial repair and frozen `10+4` shortened delta vector check. |
| [`adapters/bench_adapter_less_incidence.cpp`](adapters/bench_adapter_less_incidence.cpp) | `5-Group GF(2^8) LESS-Incidence` (`alpha = 4`, `1` extent/helper, `7.000S` on `16+4`, `8.000S-8.750S` on `20+4`) and `Ceph d = h + 1` (`0x11D`) LRC reference adapter. |
| [`adapters/bench_adapter_cheetah.cpp`](adapters/bench_adapter_cheetah.cpp) | Process-isolated `Cheetah-RS` adapter (`-DLYNX_CHEETAH_SOURCE_DIR=<path>`). |
| [`adapters/bench_adapter_leopard.cpp`](adapters/bench_adapter_leopard.cpp) | Process-isolated `Leopard2-RS` adapter (`-DLYNX_LEOPARD_SOURCE_DIR=<path>`). |
| [`adapters/bench_adapter_isal.cpp`](adapters/bench_adapter_isal.cpp) | Process-isolated `Intel ISA-L` adapter (`gf_gen_cauchy1_matrix` + Parity-Split Cauchy Azure-LRC self-test; auto-detects `libisal` via `-DLYNX_ISAL_ROOT=<prefix>`). |
| [`../scripts/run_lynx_benchmarks.py`](../scripts/run_lynx_benchmarks.py) | Orchestrator with Mode-B quiet-host preflight (`1`-min `loadavg < 0.15` sustained for `30s`), per-thread `/proc/<pid>/task/<tid>/stat` external contamination monitor, summary aggregation (`p99 == ""` when `n_obs < 1000`), per-profile Optimization Arena diagnostics (`diagnostics_report.json`: 5-component timing breakdown, logical vs `4 KiB` overread ratio, roofline utilization, and per-node `min/p50/p95/max` spread), and `provenance_manifest.json` emission. |
| [`../scripts/validate_results_schema.py`](../scripts/validate_results_schema.py) | Standalone schema, 16-column primary-key, foreign-key, nullability, and SHA-256 provenance validator. |
| [`../cmake/track_bench.cmake`](../cmake/track_bench.cmake) | Reusable CMake integration module included by both [`CMakeLists.txt`](CMakeLists.txt) and the root project (`-DLYNX_BUILD_BENCHMARKS=ON`). |

## Building and Running

Standalone build (requires no modifications to the root `CMakeLists.txt`):

```bash
cmake -S bench -B build-bench -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLYNX_CHEETAH_SOURCE_DIR=/path/to/cheetah \
  -DLYNX_LEOPARD_SOURCE_DIR=/path/to/leopard
cmake --build build-bench -j
ctest --test-dir build-bench --output-on-failure
```

Mode-A untimed correctness and schema smoke check:

```bash
python3 -B scripts/run_lynx_benchmarks.py --self-test
python3 -B scripts/run_lynx_benchmarks.py \
  --build-dir build-bench \
  --out-dir build-bench/smoke_results \
  --threads 4 \
  --smoke-test
```

Mode-B quiet-host timed run (enforces sustained `1`-min `loadavg < 0.15` for `30s`, active competing-process check, and per-core external CPU contamination `<= 5%`):

```bash
python3 -B scripts/run_lynx_benchmarks.py \
  --build-dir build-bench \
  --out-dir results \
  --threads 8 \
  --max-loadavg 0.15 \
  --quiet-hold-sec 30 \
  --max-ext-cpu-pct 5.0
```
