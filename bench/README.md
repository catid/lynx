# Lynx Benchmark Harness and Competitor Suite (Track F)

This directory contains the reproducible competitor lockfile, dual logical/physical I/O accounting headers, process-isolated competitor adapters, and quiet-host orchestration tooling for Lynx.

## Layout

| Path | Role |
|---|---|
| [`competitors.lock`](competitors.lock) | Pinned upstream repositories, 40-hex commit SHAs, fairness patch contracts (all 5 `LESS` patches), `5-Group GF(2^8) LESS-Incidence` parameters, and `Ceph d = h + 1` LRC reference parameters. |
| [`common/lynx_bench_alloc_audit.hpp`](common/lynx_bench_alloc_audit.hpp) | Shared 23-symbol link-time `-Wl,--wrap` heap (`malloc`/`calloc`/`realloc`/`reallocarray`/`free`/`posix_memalign`/`aligned_alloc`/`memalign`/`valloc`/`pvalloc`), C++20 `operator new`/`new[]` (8 manglings), and OS VM (`mmap`/`munmap`/`mremap`/`brk`/`sbrk`) exact `1+1+1 = 3` positive-control zero-malloc audit used by both `lynx_bench_harness` and `bench_adapter_lynx` (emits empty `""` unavailable fields under sanitizer builds where `--wrap` is disabled). |
| [`common/lynx_bench_prng.hpp`](common/lynx_bench_prng.hpp) | Master seed `987` `SplitMix64` + `Xoshiro256**` stream-separated payload generator and 64-byte aligned buffers. |
| [`common/lynx_bench_io_metrics.hpp`](common/lynx_bench_io_metrics.hpp) | Strict upward shard alignment, canonical interval union, `4 KiB`-aligned sector overread/coalescing/split-command accounting, Cold-DRAM ring sizing, and labeled `[MODEL]`/`[DERIVED]` device/network evaluators. |
| [`common/lynx_bench_schema.hpp`](common/lynx_bench_schema.hpp) | Exact 41-column `COMMON_KEY` CSV writer, Axis 1/2/4/5/7 raw schemas, and Linux CPU pinning helpers. |
| [`common/lynx_bench_gf256.hpp`](common/lynx_bench_gf256.hpp) | Self-contained `GF(2^8)` arithmetic supporting both `0x11D` (Lynx / Ceph / Jerasure / ISA-L) and `0x11B` (AES / CLAY-Ref / 5-Group LESS-Incidence). |
| [`lynx_bench_harness.cpp`](lynx_bench_harness.cpp) | Core dual-metric harness verifying `4 KiB` coalescer anchors, 23-symbol positive-control zero-malloc hooks (`-Wl,--wrap`), and persistent-pool 1T/MT `lynx_xor_diff` goodput. |
| [`adapters/bench_adapter_lynx.cpp`](adapters/bench_adapter_lynx.cpp) | Anti-Greedy Optimization Arena adapter wiring ALL 3 Lynx families side-by-side (Family 1: Clay `100` `HELPER_MINIMAX`/`SECTOR_AWARE` + `SHARED16 101`; Family 2: Cyclic `201/202/211..213` + Flat T16 `230`; Family 3: ALL 14 LRC Arena variants `300/301/305/308/309` + `1001..1009` including BOTH `5B` `8.89 MiB` and `8B` `9.61 MiB` `FROB16_ORBIT_SORTED`) with 5-part timing breakdown, host-supported ISA sweeps, A2 coalescer, strictly unauthenticated `repair_single`/`repair_single_parity` separated from authenticated `heal_auth_ec` / `repair_single_leaf_vtc`, full forged-digest 0-mutation VTC tests, concrete 4 KiB write amplification, per-op cold-DRAM ring sizing (`--max-ring-mib`, `--max-op-ms`), and 23-symbol `hot_alloc == 0 && hot_vm == 0` proof. |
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

Mode-B Quiet Microscope 0 / Checkpoint / Final Arena Sweep (strictly enforces sustained `1`-min `loadavg < 0.15` for `30s`, `0` competing processes, per-core external CPU contamination `<= 5%`, host-supported ISA sweep, separate `cold_dram` and `warm_cache` regimes with per-op cold-ring sizing via `--max-ring-mib` and per-op adaptive budget `--max-op-ms`, and emits `diagnostics_report.json` with `arena_analysis` highlighting `worst_bottleneck_cliff`, `strongest_flagship_shape` on `cold_dram`, separate `warm_cache_flagship` and `worst_auth_ec_cliff`, exact-op `isa_ladder`, and cohort-separated `integrity_vtc` across all wired contenders):

```bash
python3 -B scripts/run_lynx_benchmarks.py \
  --build-dir build-bench \
  --out-dir results/microscope0 \
  --threads 8 \
  --microscope
```

Flag scopes in `scripts/run_lynx_benchmarks.py`:
- `--microscope`, `--families`, `--isa-sweep`, `--shard-sizes`, `--cache-regime`, `--reps`, `--max-ring-mib`, and `--max-op-ms` apply to `bench_adapter_lynx` (the 1T Lynx Optimization Arena adapter).
- `--threads` (`1..256`) applies to the multi-threaded harness and competitor adapters (`lynx_bench_harness`, `bench_adapter_cheetah`, `bench_adapter_leopard`); `bench_adapter_lynx`, `bench_adapter_clay_ref`, `bench_adapter_less_incidence`, and `bench_adapter_isal` always run pinned to a single core (`--pin-cpu`).
- `--smoke-test` applies to all executed binaries (Mode-A untimed correctness/schema smoke check; smoke timings are diagnostic-only and never publishable benchmark claims).
- In `diagnostics_report.json`, `arena_analysis` evaluates primary `strongest_flagship_shape` and `worst_bottleneck_cliff` on `cold_dram` core erasure ops (falling back to `warm_cache` only when no `cold_dram` or other non-warm ops exist), while per-profile `integrity_vtc` cohorts (`recovery_trials`, `forged_reject_trials`, `clean_verify_trials`) live under `profiles[*]/integrity_vtc`.
