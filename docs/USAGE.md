# Lynx Integration & Rebuild Planning Guide

This guide covers exact sub-shard rebuild read volumes across single and multiple failures, repair planner policies (`LYNX_MIN_BYTES`, `LYNX_MIN_FANOUT`, and `LYNX_MIN_COST`), throughput and network-link accounting, schedule-bound `SHA-256` verification, and zero-allocation workspace sizing.

For Rust, Go, Python, and WebAssembly (`ESM`/`TypeScript`) packages, see **[bindings/](../bindings/)**. For mobile and edge builds, see [Package.swift](../Package.swift), [scripts/build_ios_xcframework.sh](../scripts/build_ios_xcframework.sh), [scripts/build_android.sh](../scripts/build_android.sh), and [scripts/build_wasm.sh](../scripts/build_wasm.sh). For full benchmark tables, see **[docs/BENCHMARKS.md](BENCHMARKS.md)**.

---

## 1. Exact Sub-Shard Rebuild Read Volumes

Let `S` denote one shard (for example, `1 MiB` = `256` sectors of `4 KiB` each). Read volume sums the physical bytes fetched across all surviving helper nodes:

| Stripe & Profile | Losses | Standard RS Reads | Lynx Reads | Planner Schedule & Distribution |
| :--- | :---: | ---: | ---: | :--- |
| `16+4` `CLAY_SHARED16` (`Clay101`) | `1` | `16 S` | **`5.95 S`** | Uniform mean across all `20` targets (range `5.5–6.25 S`; `<= 2` contiguous reads/helper) |
| `16+4` `CLAY_SHARED16` (`Clay101`) | `2` | `16 S` | `16 S` | `Pair16` schedule with `LYNX_MIN_FANOUT` or `max_helpers = 16` |
| `16+4` `CLAY_SHARED16` (`Clay101`) | `2, 3, 4` | `16 S` | `18 S, 17 S, 16 S` | `LYNX_FULL` schedule under `LYNX_MIN_BYTES` |
| `10+6` `SHARED16_R6` | `1` (data or parity) | `10 S` | **`3.50 S`** | Exact `896` `4 KiB` sectors for every data and parity target |
| `10+6` `FLAT64_R6` | `1` (data) | `10 S` | **`3.1867 S`** | Uniform mean across the `10` data targets (`815.8` sectors, range `649–859` sectors) |
| `10+6` `FLAT64_R6` | `1` (parity) | `10 S` | `10 S` | Reads all `10` data shards |
| `10+6` `SHARED16_R6` / `FLAT64_R6` | `2` (nodes `{0,1}`) | `10 S` | `6.00 / 6.03 S` | `1,536 / 1,544` `4 KiB` sectors |
| `10+6` `SHARED16_R6` / `FLAT64_R6` | `3–6` | `10 S` | `10 S` | Full MDS decode |
| `64+16` `TRANSPOSE_FLAT_T16` | `1` / `2` | `64 S` | **`8.69 S`** / `19.49 S` | `1` read/helper on 1-loss; `16.75 S` cross-group pair (`19.4921875 S` worst-pair 16-stripe cycle mean via `lynx_flat_t16_logical_to_physical_slot`) |

### Schedule & Subpacketization Notes

- **Cost-aware rack & WAN repair (`LYNX_MIN_COST`):** Set `req.objective = LYNX_MIN_COST` with per-node transit weights in `io.helper_price` (`lynx_cost_t.price`) when surviving helpers span asymmetric rack, availability-zone, or WAN links. On `MR-LRC` stripes, the planner selects a minimum-cost valid recovery basis so higher-cost remote helpers are read only when local capacity is exhausted.
- **Diagonal wide-stripe rotation (`LYNX_LAYOUT_DIAGONAL_MDS`):** On `64+16` `TRANSPOSE_FLAT_T16` stripes (`S >= 64 KiB`), `lynx_wide16_diagonal(shard_bytes)` rotates sector planes diagonally across drives while keeping single-drive repair at `8.69 S` (`1` contiguous read per helper).
- **`Clay101` helper caps:** With no cached reads or slow-node exclusions, `LYNX_REPAIR_AUTO` with `LYNX_MIN_BYTES` selects `Pair16` on two losses (`16` full helpers) and reads all surviving nodes (`17` or `16`) on three or four losses. Setting `max_helpers = 16` therefore rules out the `17`-helper three-loss schedule unless relaxed.
- **`Flat64` plane granularity:** On a `1 MiB` shard (`256` `4 KiB` sectors), a single `4 KiB` plane is `0.390625%` of a shard, and a 4-plane component totals `16 KiB` (`1.5625%`). Single-data repairs span `649–859` sectors (`815.8` mean; node `0` used in the benchmark suite sits at the `859`-sector worst case).
- **Two-loss distributions (`10+6`):** `SHARED16_R6` reads `6.00 S` for `48` of `120` failure pairs, `6.125 S` for `64` pairs, and `10.00 S` for `8` pairs (`6.33 S` uniform mean). `FLAT64_R6` achieves `~6.03 S` across cross-group pairs and falls back to full-component reads when both failed nodes share a coupled group.
- **Reduced subpacketization vs. theoretical MSR cut-set:** `Clay101` (profile `101`, `16` slices) and `Shared16` (profile `105`, `16` slices) deliberately bound subpacketization to `16` slices (`64` in `Flat64`) so `1 MiB` shards yield large, `4 KiB`-aligned contiguous disk reads rather than thousands of scattered sub-kilobyte I/Os.
- **Small objects (`MR-LRC` & circular ring placement):** `LYNX_PROFILE_LRC_MR2_GF8` (`311`, `l = 2, r <= 3, k <= 20`), `LYNX_PROFILE_LRC_MR3_GF8` (`312`, `l = 3, r <= 3, k <= 21`), and `LYNX_PROFILE_LRC_MR_SUMRANK` (`300`, `r <= 4`) rebuild any single lost data or local-parity shard from its own local group (`1` contiguous read per local peer) down to `4 KiB` shards while guaranteeing Exact-MR recovery of every topology-admissible multi-drive failure. Opting into `LYNX_LAYOUT_CIRCULAR_INTERLEAVED` (`lynx_lrc_interleaved`) interleaves equal-sized local groups around the physical ring so every contiguous burst of `l + r` adjacent nodes (`25/25` on `20+2+3`, `27/27` on `21+3+3`) recovers cleanly.
- **Wide-stripe `64+16` diagonal burst layout (`LYNX_LAYOUT_DIAGONAL_MDS = 9`):** Opt-in on `LYNX_PROFILE_TRANSPOSE_FLAT_T16` (`230`), permuting the `80` drives along a coprime diagonal bijection so `80`-disk contiguous `51/256` burst patterns distribute evenly across all `16` planes while keeping `8.69 S` single-drive rebuild I/O and full any-`16` MDS fault tolerance.

---

## 2. Interpreting Throughput & Network-Rebuild Metrics

In **[docs/BENCHMARKS.md](BENCHMARKS.md)** and the benchmark CSVs:

- **Stripe CPU goodput (`GB/s`):** Counts the full logical data stripe `G_CPU = (k * S) / t_CPU`.
- **Reconstructed-byte throughput (`GB/s`):** Counts only the `e` rebuilt shards `(e * S) / t_CPU`. For example, `56.18 GB/s` of `10+6` stripe CPU goodput for `e = 1` failed drive corresponds to `5.618 GB/s` of reconstructed output bytes before network transfer.
- **Serialized CPU-plus-link rate (`MB/s`):** Models end-to-end rebuild throughput over a bottleneck link of rate `R` bytes/s (`25 GbE` or `100 GbE`) with no CPU/network overlap: `G_link = (e * S) / (t_CPU + B_read / R)`, where `B_read` is the exact physical helper read volume scheduled by `lynx_schedule_create`.

---

## 3. Workspaces, Integrity & `SIMD` Isolation

- **Zero Hot-Path Allocations (`<lynx/lynx.h>` & `<lynx/lynx.hpp>`):** Query exact `64`-byte-aligned workspace sizes via `lynx_requirements(plan, op, schedule, ...)` once and reuse caller-owned buffers across stripes (`0` `malloc`/`free`/`mmap` on encode, decode, or sub-shard repair; built with `-fno-exceptions -fno-rtti -fno-lto`).
- **Schedule-Bound `SHA-256` Integrity:** Pass `info.binding_hash` on `lynx_in_t.binding` to prevent mismatched slice schedules from being fed into `lynx_repair_from_slices`. Enable `LYNX_HELPER_AND_TARGET_SHA256` with trusted digests to verify helper slices prior to decoding and reconstructed targets prior to commit (see [`docs/math/05-vtc-integrity-and-references.md`](math/05-vtc-integrity-and-references.md)).
- **Cross-Platform `SIMD` Dispatch:** A single native binary dispatches automatically at runtime across `AVX-512+GFNI`, `AVX-512`, `AVX2+GFNI`, `AVX2`, `SSSE3`, `ARMv8.2-A NEON+EOR3`, `ARMv8-A NEON+PMULL`, baseline `ARMv8.0-A NEON` (Linux, macOS, iOS, Android, Raspberry Pi), and portable `Scalar` — alongside freestanding zero-import `WebAssembly SIMD128` reactor builds (`bindings/wasm/`) — with bit-identical outputs across every target.
