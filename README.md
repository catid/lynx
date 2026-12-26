# <img src="docs/logo.svg" alt="Lynx logo" width="64" height="64" align="absmiddle">&nbsp; Lynx — Low-I/O Storage Erasure Coding

Classical Reed–Solomon forces a storage cluster to read `k` full shards across the network just to heal a single dead drive (`16` shards on `16+4`, `64` shards on `64+16`) — saturating disks and East-West switch links right when the cluster is degraded.

**Lynx** replaces full-stripe rebuild storms with sub-shard and rack-local repair schedules across three erasure-coding families:

- **General MDS storage stripes (`Clay101` at `k = 6, 10, 12, 16, 20` + `4`, `Shared16` at `6+6..18+6`, and `Flat64` at `6+6..24+6`):** Cuts single-drive rebuild traffic by **`63%–68%`** with **zero extra storage overhead**, surviving the exact same **any 4** or **any 6** simultaneous drive failures.
- **Wide archival stripes (`64+16` at `1.25×` storage overhead):** Cuts single-drive rebuild reads by **`86%`** (**`7.37×` less I/O** in one contiguous read per helper drive) while surviving **any 16** failures.
- **Rack-aware Maximally Recoverable Local Reconstruction Codes (`MR-LRC`):** Works down to **`4 KiB+` small objects** (`64 B` algebraic floor), healing any single lost data or local-parity shard inside one local rack (`50%–75%` less I/O) while guaranteeing recovery of every erasure pattern permitted by the local + global parity budget.

Lynx supports simultaneous multi-drive recovery, configurable repair objectives (`LYNX_MIN_BYTES`, `LYNX_MIN_FANOUT`, `LYNX_MIN_COST`), and optional schedule-bound `SHA-256` Verify-Then-Commit integrity checking in zero-allocation C11/C++20 with Rust, Go, Python, Swift, and WebAssembly bindings.

![Lynx storage cluster FEC animation: local Group 1 fast repair with Group 2 idle, plus global parity G1 and G2 rescuing double failures](docs/charts/lynx_cluster_demo.gif)

## How the Core Trick Works

Classical Reed–Solomon encodes each byte offset independently across drives, so solving for one missing byte forces you to read that byte offset from `k` surviving drives. Lynx changes the geometry across three code families:

- **Coupled sub-stripe slices (`Clay101`, `Shared16`, `Flat64`):** Each shard is divided into `16` slices (`4 KiB`-aligned for `S >= 64 KiB`) or `64` slices (`4 KiB`-aligned for `S >= 256 KiB`), and pairs of slices across drives are mixed through invertible `2×2` MDS transforms. Because slices are coupled across nodes, healing a dead drive only needs `1` or `2` contiguous `4 KiB`-aligned reads from each helper drive while preserving full **any-`r`** MDS fault tolerance.
- **Transposed wide archives (`Flat-T16`) & Maximally Recoverable `LRC`:** On wide `64+16` archival stripes, transposed parity layouts (`TRANSPOSE_FLAT_T16`) read just `8.69` shards worth of data instead of `64`, with optional cyclic and diagonal plane rotation across drives (`19.49` shards mean on two-drive failures). For small `4 KiB+` objects, 1-byte `GF(256)` mother curves (`LRC_MR2_GF8`, `LRC_MR3_GF8`) and Sum-Rank `LRC_MR_SUMRANK` heal single failures inside one local rack with optional ring-interleaved rack placement.
- **Schedule-bound `SHA-256` verification:** Optional Verify-Then-Commit integrity checking (`LYNX_HELPER_AND_TARGET_SHA256`) validates helper slices against trusted digests before decoding and verifies reconstructed shards before writing outputs.

## Which Profile Should I Pick?

| Cluster Workload | Lynx Profile | Stripes | 1-Drive Rebuild Read Savings | Fault Tolerance |
| :--- | :--- | :---: | :---: | :--- |
| **6-parity, fastest data-drive rebuilds** | `LYNX_PROFILE_FLAT64_R6` | `6+6..24+6` | **`68%` less** (`3.19 S` on `10+6` data; `10 S` on parity) | Survives **any 6** losses |
| **6-parity, uniform data & parity rebuilds** | `LYNX_PROFILE_SHARED16_R6` | `6+6..18+6` | **`65%` less** (`3.50 S` on every `10+6` data & parity drive) | Survives **any 6** losses |
| **4-parity general storage** | `LYNX_PROFILE_CLAY_SHARED16` | `k = 6, 10, 12, 16, 20` | **`63%` less** (`5.95 S` mean on `16+4`, `<= 2` reads/drive) | Survives **any 4** losses |
| **Wide archive (`1.25×` storage)** | `LYNX_PROFILE_TRANSPOSE_FLAT_T16` | `64+16` | **`86%` less** (`8.69 S` vs. `64 S`, `1` read/drive) | Survives **any 16** losses |
| **Small `4 KiB+` objects / racks** | `LYNX_PROFILE_LRC_MR2_GF8` / `LYNX_PROFILE_LRC_MR3_GF8` / `LYNX_PROFILE_LRC_MR_SUMRANK` | e.g. `(12,2,2)`, `(20,2,3)`, `(21,3,3)`, `(16,2,4)`, `(32,4,4)` | **`50%–75%` less** (`1` read/drive inside local group) | Exact-MR local + global parities |

Detailed single- and multi-failure read schedules, repair planner policies (`LYNX_MIN_BYTES`, `LYNX_MIN_FANOUT`, `LYNX_MIN_COST`), and integrity options live in **[docs/USAGE.md](docs/USAGE.md)**.

## Performance & Cluster Rebuild Impact

Because Lynx fetches roughly one-third as many bytes from DRAM and across the network on a `10+6` single-drive failure, cold-DRAM CPU rebuild goodput and `25 GbE` / `100 GbE` end-to-end rebuild rates jump by **2.4×–3.0×** over Intel ISA-L and symmetric Reed–Solomon (`AMD Ryzen Threadripper 9980X`, `1 MiB` shards):

![Lynx r = 6 10+6 Cold-DRAM Shootout](docs/charts/lynx_r6_shootout.png)

![Lynx r = 6 Estimated Network Rebuild and Multi-Geometry Scaling](docs/charts/lynx_r6_network_and_multigeom.png)

On `4 KiB+` rack-local stripes, 1-byte `GF(256)` Exact-MR mother curves (`LRC_MR2_GF8` `20+2+3` and `LRC_MR3_GF8` `21+3+3`) encode at **`68.8 / 67.2 GB/s` warm** (**`26.8 / 26.5 GB/s` cold DRAM**, `1T` `9980X`), while `10+3+3` heals single-drive losses from `4` local peers at **`324.0 GB/s` warm / `85.0 GB/s` cold** (**`2,285 MB/s`** cold `100 GbE` rebuild, **`3.04×`** Intel ISA-L RS). Full `32 KiB–1 MiB` benchmark tables across [Clay101](docs/charts/lynx_clay101_vs_competitors.png), [wide `64+16` stripes](docs/charts/lynx_wide64_vs_rs.png), [local repair (`LRC`)](docs/charts/lynx_lrc_performance.png), and [CPU `SIMD` backends](docs/charts/lynx_isa_scaling.png) live in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

## Where Lynx Fits

- **NVMe-oF & high-density object stores:** Heal failed drives in a fraction of the network window without starving foreground client reads and writes.
- **Cross-rack & multi-zone clusters:** Keep single-drive repairs inside one local rack (`LRC`) or cut cross-spine rebuild traffic by two-thirds (`Clay101`, `Shared16`, `Flat64`).
- **Wide archival pools (`64+16`):** Store cold data at `1.25×` overhead without triggering a `64`-drive read storm every time a drive drops offline.
- **Zero-allocation storage engines:** Embed directly into SPDK, kernel-bypass, or custom daemons using caller-owned `64`-byte-aligned workspaces (`0` hot-path `malloc`/`mmap`).

## Quick Start

Build and run the test suite with CMake and a C11/C++20 compiler:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build --output-on-failure
```

### Sub-Shard Rebuild Example (`rebuild.cpp`)

Resolve a profile once on the write path via `lynx_recommend_profile()`, store the `64`-byte `info.wire` (`lynx_wire_t`) alongside stripe metadata, and reopen persisted stripes via `lynx_plan_from_wire()` (never reopen persisted data with `LYNX_PROFILE_AUTO`). This example encodes a `16+4` `Clay101` stripe (`64 KiB` shards), reopens it from `info.wire`, schedules the sub-shard reads to heal drive `0` (`6.25` shards worth of data instead of `16`), and verifies exact reconstruction:

```cpp
#include <lynx/lynx.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

void check(LynxResult rc) {
    if (rc != LYNX_SUCCESS) {
        std::fprintf(stderr, "%s\n", lynx_result_string(rc));
        std::exit(1);
    }
}

int main() {
    constexpr size_t k = 16, r = 4, S = 65536;
    lynx_config_t auto_cfg = {LYNX_PROFILE_AUTO, LYNX_LAYOUT_AUTO, 0, k, r, 0, S};
    lynx_config_t resolved{};
    check(lynx_recommend_profile(&auto_cfg, nullptr, &resolved));

    lynx_info_t meta{};
    check(lynx_describe(&resolved, LYNX_ISA_AUTO, &meta));
    const lynx_wire_t persisted_wire = meta.wire; // Persist these 64 bytes with the stripe!

    lynx_plan_t* plan = nullptr;
    check(lynx_plan_from_wire(&persisted_wire, LYNX_ISA_AUTO, &plan));

    std::vector<uint8_t> shards((k + r) * S);
    const void* data[k];
    void* parity[r];
    for (size_t i = 0; i < k; ++i) {
        data[i] = &shards[i * S];
        for (size_t j = 0; j < S; ++j)
            shards[i * S + j] = static_cast<uint8_t>(31 * i + j);
    }
    for (size_t i = 0; i < r; ++i) parity[i] = &shards[(k + i) * S];

    lynx_need_t need{};
    check(lynx_requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1, 0, &need));
    void* ws = lynx_alloc_aligned(need.workspace_bytes);
    check(lynx_encode_shards(plan, data, parity, ws, need.workspace_bytes, nullptr));
    lynx_free_aligned(ws);

    // Plan and execute sub-shard reads to rebuild node 0.
    lynx_repair_request_t req{};
    req.unavailable.words[0] = req.wanted.words[0] = 1;
    lynx_io_policy_t io{};
    io.policy = LYNX_IO_DEVICE;
    lynx_schedule_t* schedule = nullptr;
    check(lynx_schedule_create(plan, &req, &io, &schedule));
    lynx_schedule_info_t info{};
    check(lynx_schedule_info(schedule, &info));

    std::vector<lynx_ro_t> reads;
    for (size_t i = 0; i < info.source_count; ++i) {
        const auto& s = info.sources[i];
        reads.push_back({&shards[s.node * S + s.off], static_cast<size_t>(s.len)});
    }
    lynx_in_t in{};
    in.space = LYNX_SOURCE_SLOTS;
    in.buffers = reads.data();
    in.count = reads.size();
    in.binding = &info.binding_hash;
    std::vector<uint8_t> rebuilt(S);
    lynx_rw_t target{rebuilt.data(), S};
    lynx_out_t out{};
    out.buffers = &target;
    out.count = 1;

    check(lynx_requirements(plan, LYNX_OP_REPAIR, schedule, nullptr, 1, 0, &need));
    lynx_exec_t exec{};
    exec.workers = 1;
    exec.workspace = {lynx_alloc_aligned(need.workspace_bytes), need.workspace_bytes};
    check(lynx_repair_from_slices(plan, schedule, &in, &out, &exec));
    lynx_free_aligned(exec.workspace.data);
    lynx_schedule_destroy(schedule);
    lynx_plan_destroy(plan);

    if (std::memcmp(rebuilt.data(), data[0], S) != 0) return 1;
    std::printf("Rebuilt node 0 from %.2f shards\n", double(info.physical_bytes) / S);
}
```

```bash
c++ -std=c++20 -Iinclude rebuild.cpp build/liblynx.a -o rebuild && ./rebuild
```

## Documentation & Formal Proofs

- **[docs/USAGE.md](docs/USAGE.md)** — Exact `1`..`6`-failure read-volume breakdowns, planner policies (`LYNX_MIN_BYTES`, `LYNX_MIN_FANOUT`, `LYNX_MIN_COST`), throughput metrics, `SHA-256` slice verification, and C11/C++20 workspace sizing.
- **[bindings/](bindings/)** — **[Rust](bindings/rust/)**, **[Go](bindings/go/)**, **[Python](bindings/python/)**, and zero-copy **[WebAssembly SIMD128 (ESM/TypeScript)](bindings/wasm/)** bindings, plus **[SwiftPM](Package.swift)**, **[iOS XCFramework](scripts/build_ios_xcframework.sh)**, and **[Android NDK](scripts/build_android.sh)** builds.
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** — Full `Threadripper 9980X` cold-DRAM & network-modeled shootouts across `Clay101`, `Shared16`, `Flat64`, `Flat-T16`, and `LRC`.
- **[code_details.md](code_details.md)** — Visual matrix & sub-packet plane walkthrough showing how encoding and sub-shard repair traverse every Lynx profile.
- **[math.md](math.md)**, **[math_details.md](math_details.md)** & **[proofs/](proofs/transposed_parity_mds/README.md)** — 5-minute mathematical overview, full [`docs/math/`](docs/math/01-distributed-storage-repair-io.md) derivations, and `26` machine-checked Lean 4 theorems.
- **[Whitepaper / Defensive Prior Art](docs/papers/01_block_tower_storage_fec.pdf)** ([TDCommons #14269](https://www.tdcommons.org/dpubs_series/14269), [Zenodo DOI 10.5281/zenodo.25497474](https://doi.org/10.5281/zenodo.25497474), [LaTeX](docs/papers/01_block_tower_storage_fec.tex)) — Block fountain, tower-FFT, and distributed storage erasure-coding technical whitepaper and defensive publication.

## Acknowledgments & License

- **Acknowledgments:** Special thanks to **Jeff Reid** for the Augmented Self-Reciprocal RS (`ASR-RS`) `k > 10` outer generator and `2-Vec` paired-register LUT-sharing kernel architecture in `SHARED16_R6` / `FLAT64_R6`.
- **License:** Created by **Christopher A. Taylor** (`catid/lynx`), released under the **BSD 3-Clause License** ([`License.md`](License.md); Lean 4 proofs Apache-2.0) and **[PATENTS.md](PATENTS.md)** (irrevocable patent grant & non-assertion pledge).

*Note: AI research tools (including Google Gemini and OpenAI models) assisted with algorithm exploration, proof search, and benchmarking; all formal theorems are machine-checked in Lean 4 and all implementations are independently tested and verified.*
