# Lynx benchmark tables

Why does `(12,2,2)` show a **1.78×** reduction when a data repair reads exactly half the stripe's data? Count all 16 possible failed drives. Fourteen data or local-parity failures cost six shard reads each and the two global parities cost twelve each.

That gives (14 × 6 + 2 × 12) / 16 = 6.75 shard reads on average. Dividing 12 by 6.75 gives **1.78**. If your service mostly repairs data, you may prefer to model the six-read case directly.

[Read volume](#how-many-sectors-will-the-drives-read) · [CPU](#how-fast-are-encode-and-recovery) · [Pipeline](#what-if-disk-network-and-cpu-overlap) · [Memory](#how-much-memory-should-i-reserve) · [Integrity](#what-did-the-integrity-tests-exercise) · [Comparisons](#which-other-implementations-were-timed)

## Where are the measurements?

The [9980X manifest](../results/provenance_manifest.json) identifies run `lynx_1e455ad8_9980x`, seed 987. It records a one-thread run pinned to CPU 2, monitoring CPUs 2 and 66. All seven processes finished without a reported contamination event.

The [summary verifier](../scripts/plot_benchmarks.py) counts **nine active Lynx profile and geometry pairs** and **seven competitor families**. It groups Lynx results by `geometry` and `adapter_variant`, excluding the Axis 1 planner model (`lynx_io_planner_model`) and the XOR microbenchmark (`lynx_c11_xor_diff`) on Axes 2 and 5. Their rows still count toward the CSV totals below.

Use the [six-chart recipe](../bench/README.md#how-do-i-verify-the-published-data-and-plot-the-six-charts) to check the summaries and refresh the figures. Update these tables from the verified CSVs. The archival generator writes a different set of tables.

| CSV | Rows | What to look up |
| --- | ---: | --- |
| [Axis 1](../results/summary/axis1_io_extents_summary.csv) | 95 | Single-loss helper ranges and sector counts |
| [Axis 2](../results/summary/axis2_rebuild_walltime_summary.csv) | 6,286 | 4,041 measured CPU rows and 2,245 derived model rows |
| [Axis 4](../results/summary/axis4_overwrite_summary.csv) | 54 | Changed parity sectors after one aligned overwrite |
| [Axis 5](../results/summary/axis5_encode_memory_summary.csv) | 597 | Encode time and allocation counts |
| [Axis 7](../results/summary/axis7_integrity_summary.csv) | 876 | Recovery and rejection tests |

For profiles `105` and `106`, see the [six-parity tables](BENCHMARKS.md#which-106-code-should-i-time). Those three CSVs cover one thread (384 rows), eight threads (240) and a separate width sweep (420). Their CPU metric always counts a whole data stripe.

## How many sectors will the drives read?

These **physical read reductions** divide `k × requested shard bytes` by the mean sector-rounded bytes across single failures. Larger is better. At 4 KiB per shard, a one-byte request still fetches a full sector, so contacting more than `k` helpers can put the ratio **below 1**.

| Profile · stripe | 4 KiB | 16 KiB | 64 KiB | 256 KiB | 1 MiB | 4 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 101 · 10+4 | 0.77× | 1.28× | 2.57× | 2.57× | 2.57× | 2.57× |
| 101 · 16+4 | 0.84× | 1.38× | 2.69× | 2.69× | 2.69× | 2.69× |
| 230 · 64+16 | 0.81× | 2.81× | 7.37× | 7.37× | 7.37× | 7.37× |
| 300 · (12,2,2) | 1.78× | 1.78× | 1.78× | 1.78× | 1.78× | 1.78× |
| 300 · (16,2,4) | 1.69× | 1.69× | 1.69× | 1.69× | 1.69× | 1.69× |
| 300 · (32,4,4) | 3.08× | 3.08× | 3.08× | 3.08× | 3.08× | 3.08× |
| 311 · (12,2,2) | 1.78× | 1.78× | 1.78× | 1.78× | 1.78× | 1.78× |
| 311 · (20,2,3) | 1.79× | 1.79× | 1.79× | 1.79× | 1.79× | 1.79× |
| 312 · (21,3,3) | 2.45× | 2.45× | 2.45× | 2.45× | 2.45× | 2.45× |

### How fragmented are the reads?

At **256 KiB** these profiles keep the same read reduction after sector rounding. The logical column uses exact bytes and the physical column uses 4 KiB sectors.

Worst uses the single most expensive target. For each target, count the most ranges requested from any one helper, then take the median and maximum across targets.

| Profile · stripe | Logical | Physical | Worst | Ranges · p50 / max | Parity sectors changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 101 · 10+4 | 2.57× | 2.57× | 2.50× | 2 / 2 | 7 |
| 101 · 16+4 | 2.69× | 2.69× | 2.56× | 2 / 2 | 7 |
| 230 · 64+16 | 7.37× | 7.37× | 7.37× | 1 / 1 | 31 |
| 300 · (12,2,2) | 1.78× | 1.78× | 1.00× | 1 / 1 | 3 |
| 300 · (16,2,4) | 1.69× | 1.69× | 1.00× | 1 / 1 | 5 |
| 300 · (32,4,4) | 3.08× | 3.08× | 1.00× | 1 / 1 | 5 |
| 311 · (12,2,2) | 1.78× | 1.78× | 1.00× | 1 / 1 | 3 |
| 311 · (20,2,3) | 1.79× | 1.79× | 1.00× | 1 / 1 | 4 |
| 312 · (21,3,3) | 2.45× | 2.45× | 1.00× | 1 / 1 | 4 |

For the last column the [adapter](../bench/adapters/bench_adapter_lynx.cpp) changes the first 4 KiB of data shard 0, re-encodes and counts parity sectors whose bytes differ. It tests one aligned overwrite per configuration and size. Device write amplification and the cost of computing an XOR difference are separate questions.

## How fast are encode and recovery?

Every cell is **cold / warm GB/s** on one thread using `AVX512_GFNI`. A dash means there is no row for that cache setting and size.

These tables select `encode_ns` from Axis 5 and `total_cpu_ns` from Axis 2. The measured rows on both axes passed their known-answer checks.

- **Encode** counts `k × requested shard bytes` per median encode time.
- **Repair and decode** count the bytes restored across all requested outputs per median CPU time. The ordinary repair rows use trusted inputs. Verification has its [own measurements](#what-did-the-integrity-tests-exercise).
- **Cold** uses rotating buffers. **Warm** reuses a stripe. The [Lynx adapter](../bench/adapters/bench_adapter_lynx.cpp) checks the working set of each operation and can omit a regime.

### 256 KiB shards

| Profile · stripe | Encode | Data | Parity | Pair, same | Pair, cross | Multi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 101 · 10+4 | 16.68 / 45.14 | 4.68 / 17.51 | 4.68 / 19.97 | 4.31 / 9.22 | 3.39 / 6.56 | 9.53 / 17.04 |
| 101 · 16+4 | 20.50 / 42.77 | 3.82 / 9.66 | 3.83 / 9.77 | 3.07 / 6.02 | 2.58 / 4.50 | 6.40 / 10.70 |
| 230 · 64+16 | 14.68 / — | 2.48 / — | 2.58 / — | 0.56 / — | 2.40 / — | 0.73 / — |
| 300 · (12,2,2) | 28.87 / 122.84 | 7.60 / 22.98 | 3.16 / 12.04 | 5.20 / 17.74 | 7.67 / 23.34 | 7.13 / 19.44 |
| 300 · (16,2,4) | 22.41 / 40.21 | 5.36 / 18.10 | 1.99 / 7.89 | 3.93 / 11.25 | 5.49 / 18.23 | 6.75 / 12.11 |
| 300 · (32,4,4) | 23.71 / 61.05 | 5.32 / 17.40 | 1.02 / 4.03 | 2.11 / 6.70 | 5.54 / 18.14 | 2.68 / 7.77 |
| 311 · (12,2,2) | 29.12 / 122.36 | 7.47 / 23.02 | 3.14 / 12.16 | 5.19 / 18.05 | 7.73 / 23.20 | 7.12 / 17.26 |
| 311 · (20,2,3) | 25.65 / 68.66 | 4.31 / 14.36 | 1.96 / 6.81 | 3.09 / 10.65 | 4.46 / 14.40 | 5.12 / 12.28 |
| 312 · (21,3,3) | 23.64 / 64.77 | 5.76 / 20.29 | 1.79 / 6.43 | 2.82 / 10.73 | 6.05 / 20.55 | 4.93 / 13.11 |

<details>
<summary>64 KiB shards</summary>

| Profile · stripe | Encode | Data | Parity | Pair, same | Pair, cross | Multi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 101 · 10+4 | 13.55 / 45.44 | 4.46 / 15.96 | 4.45 / 17.49 | 3.93 / 9.48 | 3.03 / 5.91 | 8.78 / 17.37 |
| 101 · 16+4 | 16.46 / 48.45 | 3.38 / 10.35 | 3.22 / 10.42 | 2.76 / 6.71 | 2.25 / 4.56 | 5.84 / 11.74 |
| 230 · 64+16 | 13.25 / 32.78 | 2.30 / 4.41 | 2.34 / 4.74 | 0.55 / 0.77 | 2.07 / 3.27 | 0.76 / 1.03 |
| 300 · (12,2,2) | 20.38 / 115.48 | 7.18 / 34.10 | 3.13 / 13.41 | 5.11 / 18.36 | 7.39 / 26.82 | 6.98 / 20.86 |
| 300 · (16,2,4) | 18.43 / 39.44 | 5.17 / 26.83 | 2.00 / 7.74 | 3.92 / 10.82 | 5.35 / 17.29 | 6.50 / 11.74 |
| 300 · (32,4,4) | 21.42 / 58.22 | 4.94 / 25.76 | 0.99 / 3.72 | 2.02 / 5.95 | 5.23 / 17.43 | 2.59 / 7.92 |
| 311 · (12,2,2) | 20.55 / 115.31 | 7.24 / 33.05 | 3.17 / 13.11 | 5.23 / 19.19 | 7.47 / 26.28 | 7.15 / 20.82 |
| 311 · (20,2,3) | 16.77 / 82.10 | 4.11 / 17.68 | 1.91 / 6.82 | 2.84 / 10.26 | 4.13 / 13.52 | 4.89 / 11.42 |
| 312 · (21,3,3) | 16.07 / 82.44 | 6.08 / 24.60 | 1.76 / 6.55 | 2.74 / 10.38 | 6.20 / 20.45 | 4.93 / 10.82 |

</details>

<details>
<summary>1 MiB shards</summary>

| Profile · stripe | Encode | Data | Parity | Pair, same | Pair, cross | Multi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 101 · 10+4 | 20.52 / 37.33 | 5.24 / 15.33 | 5.38 / 17.31 | 4.61 / 9.45 | 3.61 / 6.96 | 8.89 / 14.16 |
| 101 · 16+4 | 23.18 / — | 3.81 / — | 3.91 / — | 3.00 / — | 2.58 / — | 5.84 / — |
| 230 · 64+16 | 14.90 / — | 2.59 / — | 2.71 / — | 0.56 / — | 2.49 / — | 0.70 / — |
| 300 · (12,2,2) | 31.44 / 68.71 | 7.56 / 19.72 | 3.15 / 11.96 | 5.34 / 17.38 | 7.49 / 23.47 | 7.13 / 16.42 |
| 300 · (16,2,4) | 21.64 / — | 5.34 / — | 2.03 / — | 4.05 / — | 5.55 / — | 6.73 / — |
| 300 · (32,4,4) | 22.40 / — | 5.62 / — | 1.02 / — | 2.08 / — | 5.53 / — | 2.49 / — |
| 311 · (12,2,2) | 31.33 / 70.13 | 7.54 / 23.74 | 3.18 / 12.15 | 5.32 / 17.21 | 7.65 / 23.58 | 6.90 / 18.14 |
| 311 · (20,2,3) | 26.46 / — | 4.39 / — | 1.97 / — | 3.15 / — | 4.50 / — | 4.73 / — |
| 312 · (21,3,3) | 26.36 / — | 5.94 / — | 1.86 / — | 2.98 / — | 6.21 / — | 4.74 / — |

</details>

### Which nodes failed?

**Data** removes node 0. **Parity** removes node `k` for MDS and the first global parity `k+l` for an LRC.

**Same** and **cross** pair node 0 with a data node in the same or a different repair group. The adapter uses the Clay mother-code groups, Flat-T16 plane groups or LRC local groups as appropriate.

On `64+16` those pairs are `{0,16}` and `{0,1}`. The first needs 60.625 shard reads and the second 16.75 with aligned shards. That difference accounts for much of the gap between the two columns.

| Multi-column case | Nodes removed | Rebuilt shards |
| --- | --- | ---: |
| 101 · 10+4 and 16+4 | `0, 1, 2, 3` | 4 |
| 230 · 64+16 | `0, 31, 64, 79` | 4 |
| 300 and 311 · (12,2,2) | `0, 1, 6` | 3 |
| 300 · (16,2,4) | `0, 1, 8, 9, 18` | 5 |
| 300 · (32,4,4) | `0, 1, 2, 8, 9, 10` | 6 |
| 311 · (20,2,3) | `0, 1, 10, 22` | 4 |
| 312 · (21,3,3) | `0, 1, 7, 24` | 4 |

These are specific masks from `decode_multi`. [Check the code's erasure budget](../codec_details.md) before extrapolating to a different mask of the same size.

<details>
<summary>How do the x86 backends compare?</summary>

All columns use 256 KiB shards and GB/s. Warm encode uses `300` at `(12,2,2)` and `101` at `10+4`. Cold data repair uses `101` at `16+4` and `230` at `64+16`.

| Backend | 300 · encode | 101 · encode | 101 · repair | 230 · repair |
| --- | ---: | ---: | ---: | ---: |
| SCALAR | 3.44 | 1.11 | 0.27 | 0.27 |
| SSSE3 | 17.24 | 7.82 | 1.41 | 1.10 |
| AVX2 | 38.50 | 19.91 | 2.14 | 1.79 |
| AVX2_GFNI | 64.18 | 37.19 | 2.71 | 1.96 |
| AVX512 | 65.47 | 31.77 | 3.12 | 2.08 |
| AVX512_GFNI | 122.84 | 45.14 | 3.82 | 2.48 |

See [SIMD and dispatch](../simd_details.md) for the difference between the backends.

</details>

## What if disk, network and CPU overlap?

These **milliseconds per data-node repair** come from `model_wall_pipe_us` rows in Axis 2, using cold one-thread CPU samples. The [service model](../bench/common/lynx_bench_io_metrics.hpp) divides the work into eight pieces. It charges scheduling and one RPC, fills the pipeline once, then charges the slowest stage seven more times before commit.

| Profile · stripe | 256 KiB · 25G | 256 KiB · 100G | 1 MiB · 25G | 1 MiB · 100G |
| --- | ---: | ---: | ---: | ---: |
| 101 · 10+4 | 0.4064 | 0.1260 | 1.5466 | 0.4287 |
| 101 · 16+4 | 0.6131 | 0.1789 | 2.3767 | 0.6434 |
| 230 · 64+16 | 0.8402 | 0.2392 | 3.2826 | 0.8825 |
| 300 · (12,2,2) | 0.5858 | 0.1687 | 2.2683 | 0.6033 |
| 300 · (16,2,4) | 0.7700 | 0.2160 | 3.0049 | 0.7928 |
| 300 · (32,4,4) | 0.7701 | 0.2161 | 3.0039 | 0.7918 |
| 311 · (12,2,2) | 0.5859 | 0.1687 | 2.2683 | 0.6034 |
| 311 · (20,2,3) | 0.9539 | 0.2631 | 3.7397 | 0.9805 |
| 312 · (21,3,3) | 0.6784 | 0.1928 | 2.6377 | 0.6991 |

Both models use 92% of the nominal link speed for the trimmed bytes sent to the repair node. Each helper's disk time is the largest of its sequential transfer, IOPS and queue-latency estimates. The slowest helper sets the disk stage.

| Model | Drive GB/s | IOPS | Request latency | Queue depth | RPC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gen4 + 25 GbE | 3.5 | 500,000 | 75 µs | 8 | 25 µs |
| Gen5 + 100 GbE | 7.0 | 600,000 | 60 µs | 32 | 20 µs |

These are modeled times. The [six-parity network comparison](BENCHMARKS.md#when-do-read-savings-pay-off) instead adds line-rate transfer and CPU time serially.

## How much memory should I reserve?

These byte counts come from the **public API** in a 64-bit Release build. Add `lynx_info_t.plan_bytes` to `lynx_need_t.workspace_bytes` from `lynx_requirements` for `LYNX_OP_ENCODE`, one worker and zero segment descriptors. Both 256 KiB and 1 MiB shards gave these values with the default layouts.

| Profile | Stripe | Plan, B | Workspace, B | Total, B |
| --- | --- | ---: | ---: | ---: |
| 101 | 6+4 | 4,096 | 157,824 | 161,920 |
| 101 | 10+4 | 4,096 | 158,016 | 162,112 |
| 101 | 12+4 | 4,096 | 158,080 | 162,176 |
| 101 | 16+4 | 4,096 | 158,272 | 162,368 |
| 101 | 20+4 | 4,096 | 158,464 | 162,560 |
| 105 | 10+6 | 8,192 | 1,182,400 | 1,190,592 |
| 105 | 16+6 | 8,192 | 1,606,400 | 1,614,592 |
| 105 | 18+6 | 8,192 | 1,606,464 | 1,614,656 |
| 106 | 10+6 | 8,192 | 39,104 | 47,296 |
| 106 | 16+6 | 8,192 | 39,424 | 47,616 |
| 106 | 18+6 | 8,192 | 39,488 | 47,680 |
| 106 | 24+6 | 8,192 | 39,808 | 48,000 |
| 230 | 64+16 | 8,192 | 401,600 | 409,792 |
| 300 | (10,2,4) | 4,096 | 20,736 | 24,832 |
| 300 | (12,2,2) | 4,096 | 2,304 | 6,400 |
| 300 | (16,2,4) | 4,096 | 21,056 | 25,152 |
| 300 | (32,4,4) | 4,096 | 21,888 | 25,984 |
| 311 | (12,2,2) | 4,096 | 2,304 | 6,400 |
| 311 | (20,2,3) | 4,096 | 2,816 | 6,912 |
| 312 | (10,3,3) | 4,096 | 2,304 | 6,400 |
| 312 | (21,3,3) | 4,096 | 2,880 | 6,976 |

These totals assume **caller-owned plan storage**. The [allocating constructors](../src/api/lynx_api.cpp) reserve 8,192 bytes even for a 4,096-byte plan. For example, `312` at `(10,3,3)` needs 6,400 bytes with the exact arena or 10,496 with the convenience constructor.

Exclude payloads, repair schedules, thread stacks and allocator overhead from both figures. Query your own plan for other layouts, operations, worker counts and segmented buffers. [Workspace sizing](USAGE.md#how-do-i-size-memory) shows the sequence.

The adapter's `peak_live_bytes` is a separate accounting measure. All 553 Lynx rows in Axis 5, including the XOR microbenchmark, recorded zero for both `hot_path_alloc_max` and `hot_path_mmap_sbrk_max` with allocation wrapping enabled.

## What did the integrity tests exercise?

Axis 7 contains 552 recovery observations and 324 forged-digest rejections. The recovery rows report successful recovery within the tested radius. Across the file, the recorded detection fraction is 1, the unchecked fraction of reads is 0, and the maximum number of bytes changed on rejection is 0.

Here are **single observations** with 1 MiB shards on `AVX512_GFNI`. For MDS, recovery is one known erasure (`vtc_erasure_s1_auth`). For LRC, it is one unknown corrupt shard (`auth_pmds_e1_vtc`).

Rejection uses `vtc_forged_digest_reject`. Cache settings and workloads differ between the columns.

| Profile · stripe | Recovery · cold, ms | Rejection · warm, ms |
| --- | ---: | ---: |
| 101 · 10+4 | 2.998 | 2.850 |
| 101 · 16+4 | 3.802 | 3.566 |
| 230 · 64+16 | 18.650 | 18.599 |
| 300 · (12,2,2) | 9.058 | 6.271 |
| 300 · (16,2,4) | 12.923 | 9.216 |
| 300 · (32,4,4) | 26.610 | 18.249 |
| 311 · (12,2,2) | 9.065 | 6.238 |
| 311 · (20,2,3) | 15.564 | 10.683 |
| 312 · (21,3,3) | 16.831 | 11.345 |

These cases check specific inputs. The file does not measure a real-world corruption rate or a false-positive rate. See [what the integrity APIs check](USAGE.md#how-do-i-check-the-bytes).

## Which other implementations were timed?

The following tables show 44 single-repair observations and corresponding encodes for other implementations. Each has `n_obs = 1`, while the Lynx 256 KiB CPU medians above have seven observations each. Match geometry, size, cache setting and operation when comparing results.

The first two numerical columns are **GB/s**. Logical, 4 KiB and worst use the same read-reduction definitions as above. Ranges gives the median and maximum per-target helper range counts.

A dash indicates no matching geometry row in Axis 1. The `6+3` CLAY rows pad 262,144 requested bytes to 262,656.

<details>
<summary>Warm cache · ISA-L, Ceph-CLAY, CLAY reference layouts, LESS and Ceph LRC</summary>

| Stripe | Shard | Adapter | Encode | Repair | Logical | 4 KiB | Worst | Ranges |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6+3 | 256 KiB | Ceph-CLAY repair | 28.23 | 18.963 | 2.25× | 1.90× | 1.60× | 3 / 9 |
| 6+3 | 256 KiB | CLAY linear | 29.55 | 18.908 | 2.25× | 1.90× | 1.60× | 3 / 9 |
| 8+2 | 64 KiB | ISA-L RS | 96.95 | 19.247 | — | — | — | — |
| 10+4 | 256 KiB | Ceph-CLAY full | 21.82 | 1.495 | 0.77× | 0.77× | 0.77× | 1 / 1 |
| 10+4 | 256 KiB | Ceph-CLAY repair | 20.77 | 10.233 | 3.08× | 1.66× | 0.77× | 1 / 16 |
| 10+4 | 256 KiB | CLAY balanced | 21.61 | 10.102 | 3.08× | 1.76× | 1.64× | 13 / 17 |
| 10+4 | 256 KiB | CLAY linear | 21.74 | 10.040 | 3.08× | 1.66× | 0.77× | 1 / 16 |
| 10+4 | 256 KiB | ISA-L RS | 26.44 | 7.842 | — | — | — | — |
| 12+4 | 256 KiB | Ceph-CLAY full | 27.77 | 1.536 | 0.80× | 0.80× | 0.80× | 1 / 1 |
| 12+4 | 256 KiB | Ceph-CLAY repair | 26.83 | 9.662 | 3.20× | 1.83× | 0.80× | 2 / 16 |
| 12+4 | 256 KiB | CLAY balanced | 27.01 | 9.392 | 3.20× | 1.85× | 1.71× | 13 / 17 |
| 12+4 | 256 KiB | CLAY linear | 27.56 | 9.004 | 3.20× | 1.83× | 0.80× | 2 / 16 |
| 16+4 | 256 KiB | ISA-L RS | 55.24 | 6.038 | — | — | — | — |
| 16+4 | 256 KiB | Five-group LESS | 12.53 | 8.696 | 2.29× | 2.29× | 2.29× | 1 / 1 |
| 16+4 | 1 MiB | Ceph-CLAY full | 9.41 | 0.387 | 0.84× | 0.84× | 0.84× | 1 / 1 |
| 16+4 | 1 MiB | Ceph-CLAY repair | 8.29 | 6.134 | 3.37× | 2.11× | 0.84× | 4 / 64 |
| 16+4 | 1 MiB | CLAY balanced | 8.85 | 4.729 | 3.37× | 2.13× | 1.83× | 44 / 64 |
| 16+4 | 1 MiB | CLAY linear | 9.47 | 4.337 | 3.37× | 2.11× | 0.84× | 4 / 64 |
| 20+4 | 256 KiB | Five-group LESS | 23.53 | 9.546 | 2.32× | 2.32× | 2.29× | 1 / 1 |
| 64+16 | 64 KiB | ISA-L RS | 19.70 | 1.920 | — | — | — | — |
| (12,2,2) | 64 KiB | Ceph LRC | 68.05 | 37.385 | 1.71× | 1.71× | 1.71× | 1 / 1 |
| (12,2,2) | 256 KiB | Ceph LRC | 59.92 | 20.708 | 1.71× | 1.71× | 1.71× | 1 / 1 |
| (12,2,2) | 1 MiB | Ceph LRC | 51.83 | 20.433 | 1.71× | 1.71× | 1.71× | 1 / 1 |
| (12,2,2) | 4 MiB | Ceph LRC | 13.83 | 6.678 | 1.71× | 1.71× | 1.71× | 1 / 1 |
| (16,2,4) | 64 KiB | Ceph LRC | 52.09 | 27.160 | 1.60× | 1.60× | 1.60× | 1 / 1 |
| (16,2,4) | 256 KiB | Ceph LRC | 51.80 | 15.061 | 1.60× | 1.60× | 1.60× | 1 / 1 |
| (16,2,4) | 1 MiB | Ceph LRC | 33.91 | 14.554 | 1.60× | 1.60× | 1.60× | 1 / 1 |
| (16,2,4) | 4 MiB | Ceph LRC | 14.63 | 4.725 | 1.60× | 1.60× | 1.60× | 1 / 1 |
| (32,4,4) | 64 KiB | Ceph LRC | 50.34 | 32.078 | 3.56× | 3.56× | 3.56× | 1 / 1 |
| (32,4,4) | 256 KiB | Ceph LRC | 41.48 | 13.597 | 3.56× | 3.56× | 3.56× | 1 / 1 |
| (32,4,4) | 1 MiB | Ceph LRC | 15.98 | 10.862 | 3.56× | 3.56× | 3.56× | 1 / 1 |
| (32,4,4) | 4 MiB | Ceph LRC | 11.27 | 5.287 | 3.56× | 3.56× | 3.56× | 1 / 1 |

</details>

<details>
<summary>Cold DRAM · Cheetah and Leopard2</summary>

Cheetah uses `AVX512_GFNI`. Leopard2 uses `AVX2` and covers data-node repair only.

| Stripe | Shard | Adapter | Encode | Repair | Logical | 4 KiB | Worst | Ranges |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6+3 | 256 KiB | Cheetah direct | 23.50 | 6.952 | 1.00× | 1.00× | 1.00× | 1 / 1 |
| 8+2 | 256 KiB | Cheetah direct | 26.60 | 4.843 | 1.00× | 1.00× | 1.00× | 1 / 1 |
| 10+4 | 256 KiB | Cheetah direct | 24.42 | 2.759 | 1.00× | 1.00× | 1.00× | 1 / 1 |
| 10+4 | 256 KiB | Leopard2 | 23.55 | 2.126 | 1.00× | 1.00× | 1.00× | 1 / 1 |
| 12+4 | 256 KiB | Cheetah direct | 24.65 | 2.144 | 1.00× | 1.00× | 1.00× | 1 / 1 |
| 12+4 | 256 KiB | Leopard2 | 18.96 | 1.904 | 1.00× | 1.00× | 1.00× | 1 / 1 |
| 16+4 | 1 MiB | Cheetah direct | 25.68 | 1.614 | 1.00× | 1.00× | 1.00× | 1 / 1 |
| 16+4 | 1 MiB | Leopard2 | 19.90 | 1.644 | 1.00× | 1.00× | 1.00× | 1 / 1 |
| 20+4 | 1 MiB | Cheetah direct | 26.27 | 1.373 | 1.00× | 1.00× | 1.00× | 1 / 1 |
| 20+4 | 1 MiB | Leopard2 | 20.24 | 1.427 | 1.00× | 1.00× | 1.00× | 1 / 1 |
| 64+16 | 256 KiB | Cheetah LCH | 22.36 | 0.388 | 1.00× | 1.00× | 1.00× | 1 / 1 |
| 64+16 | 256 KiB | Leopard2 | 13.77 | 0.362 | 1.00× | 1.00× | 1.00× | 1 / 1 |

</details>

The [harness guide](../bench/README.md) identifies the adapters. The [upstream LESS and spool-labs/clay runs](BENCHMARKS.md#what-about-reedsolomon-clay-and-less) have separate CSVs. This page excludes the analytical planner row and standalone XOR timings from codec comparisons.
