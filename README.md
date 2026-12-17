# <img src="docs/logo.svg" alt="Lynx logo" width="64" height="64" align="absmiddle">&nbsp; Lynx — Storage-Native Erasure Coding with Low Repair I/O

> [!WARNING]
> **Work in Progress:** Lynx is under active development — we are currently designing and implementing next-generation `r = 6` (`10+6` and general `(k, 6)`) exact-MDS Clay / regenerating codes alongside the four production profiles below.

**Lynx (`LYNX_1.0`)** is a zero-allocation erasure coding library in C11 and C++20 designed to reduce distributed storage's primary operational bottleneck: **disk rebuild traffic**.

In erasure-coded storage, each object is split into `k` **data shards** and encoded into extra **parity shards** (`r` parities in a `k+r` MDS stripe, or `l` local + `h` global parities in a `(k, l, h)` LRC stripe) stored across independent drives. Standard Reed–Solomon (RS) codes treat each shard as an indivisible unit (`α = 1`), so rebuilding a single failed drive requires reading `k` full surviving shards across the network. Lynx replaces standard RS with four storage-native codes that reduce planned `4 KiB` physical repair reads by **`2.57×–7.37×`** on measured `10+4`, `16+4`, and `64+16` stripes (`2.0×–4.0×` on data-disk LRC rebuilds) while delivering **`1.69×–6.48×`** faster single-disk CPU repair than SIMD RS (`Intel ISA-L`, `Cheetah`, `Leopard2`), **`48.4×–58.2×`** faster repair than in-tree scalar reference CLAY/LESS implementations, and up to **`56.2×`** faster encode than in-tree scalar LESS.

- **Four active profiles behind one 47-export C11 ABI (`<lynx/lynx.h>`) and header-only C++20 wrapper (`<lynx/lynx.hpp>`):** Covers low-I/O `6+4`..`20+4` MDS (`Clay101 Shared16`), wide-stripe `64+16` MDS (`Cyc230 Flat-T16`), and low-fanout local repair (`LRC300 MR-SumRank` & `LRC301 Cauchy Opt`).
- **Co-designed around `4 KiB` NVMe sectors:** Caps sub-packetization at `α = 16` (`Clay101`, `Flat-T16`) or `α = 1` (`LRC300`, `LRC301`) so single-node repairs issue **`1–2` contiguous extents per helper** (under `Shared-Rotate`, prior to max-transfer splitting) via a deterministic three-level NVMe coalescer — achieving zero sector overread whenever shard bases are sector-aligned and `4096 | L` (`65536 | S_eff` for `α = 16`).
- **Zero hot-path allocations & Verify-Then-Commit (VTC) integrity:** Caller-owned 64-byte-aligned arenas (`hot_path_alloc_max = 0`), canonical 64-byte wire descriptors, and domain-separated `SHA-256` commitments (`LYNX_STRIPE_SHA256` for full-stripe `lynx_correct` VTC; `LYNX_LEAF_SHA256` for `LYNX_REQUIRE_LEAVES` partial repair) ensuring `0` mutated caller shard output bytes on any rejected authenticated call.
- **7-ISA runtime dispatch:** Dedicated per-TU backends for `AVX-512+GFNI`, `AVX-512`, `AVX2+GFNI`, `AVX2`, `SSSE3`, baseline `ARMv8.0-A NEON`, and portable `Scalar` — compiled with `-fno-exceptions -fno-rtti` and producing bit-identical wire outputs across every architecture.

---

## Choosing a Code (3-Row Workload Picker)

Notation: `k+r` denotes an MDS stripe of `k` data and `r` parity shards (`n = k + r`); `(k, l, h)` denotes an LRC stripe of `k` data shards partitioned into `l` local XOR groups (`l` local parities) plus `h` global parities (`n = k + l + h`).

| Storage Goal | Recommended Profile | Geometries | Planned `4 KiB` Single-Disk Repair I/O | Fault Tolerance & Integrity |
| :--- | :--- | :--- | :--- | :--- |
| **Low repair I/O on standard MDS clusters** | `LYNX_CLAY_SHARED16` (`101`) | `6+4`, `10+4`, `12+4`, `16+4`, `20+4` | **`2.11×–2.76×` less read** (`2.57×` on `10+4`, `2.69×` on `16+4`; `≤ 2` ext/helper under `Shared-Rotate`, pre-split) | Exact MDS (any `4` failures) + VTC `SHA-256` |
| **Low-overhead wide stripes (`1.25×` space)** | `LYNX_PROFILE_TRANSPOSE_FLAT_T16` (`230`) | `64+16` (`80` drives) | **`7.37×` less read** (`8.69` vs `64` shard-equivalents, **`1` ext/helper**) | Exact MDS (any `16` failures; **19 Lean 4 theorems**) + erasure/integrity verification |
| **Fewest disks touched & fast local rebuilds** | `LYNX_LRC_MR_SUMRANK` (`300`) / `LYNX_PROFILE_LRC_CAUCHY_OPT` (`301`) | `(12,2,2)`, `(16,2,4)`, `(32,4,4)` | **`2.0×–4.0×` less data-disk read** (`6–8` local disks, **`1` ext**; `1.00×` on global parity) | `300`: Maximal Recoverability + `LYNX_EC_AUTH_PMDS`; `301`: faster `(16,2,4)` 1-byte Cauchy encode & multi-decode |

---

## Performance at a Glance

Measured single-threaded (`1T`) on an **AMD Ryzen Threadripper 9980X** (Lynx & in-tree scalar reference runs from `run_id = lynx_v1_d7ddce2_9980x` paired with sibling `rs_competitors_summary/` baselines: `AVX-512+GFNI` vs. `Intel ISA-L` `ISAL_AUTO` SIMD, `Cheetah RS` `AVX-512+GFNI`, `Leopard2 RS` `AVX2` data-only, and in-tree scalar reference implementations of Ceph-style CLAY and LESS-style incidence; per-cell benchmark KATs `kat_pass_count == kat_total_count`, `0` Lynx hot-path heap/VM allocations):

### Head-to-Head Competitor Summary (`1T`, Apples-to-Apples Cache Regimes)

| Stripe & Workload | Implementation | Cache / Shard Size | Planned `4 KiB` Repair Cut (Extents) | Single-Disk Repair | Encode Throughput | Lynx Plan + Enc WS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`10+4` MDS** | **Lynx `Clay101 Shared16`** | Warm / `256 KiB` | **`2.57×`** (`≤ 2` ext) | **14.97 GB/s** *(3.02× ISA-L, 48.4× Ceph ref)* | **40.59 GB/s** *(1.41× ISA-L)* | **152.6 KiB** |
| `10+4` MDS | Intel ISA-L RS *(SIMD)* | Warm / `256 KiB` | `1.00×*` (`1` ext) | 4.96 GB/s | 28.87 GB/s | — |
| `10+4` MDS | Ceph-style CLAY *(in-tree scalar ref)* | Warm / `256 KiB` | `1.66×` (`≤ 16` ext) | 0.309 GB/s | 0.809 GB/s | — |
| **`10+4` MDS (Cold)** | **Lynx `Clay101 Shared16`** | Cold / `256 KiB` | **`2.57×`** (`≤ 2` ext) | **4.72 GB/s** *(1.78× Cheetah, 2.22× Leo2)* | 16.06 GB/s | **152.6 KiB** |
| `10+4` MDS (Cold) | Cheetah RS *(AVX-512+GFNI)* | Cold / `256 KiB` | `1.00×` (`1` ext) | 2.66 GB/s | 22.94 GB/s | — |
| `10+4` MDS (Cold) | Leopard2 RS *(AVX2, data-only)* | Cold / `256 KiB` | `1.00×` (`1` ext) | 2.13 GB/s | **23.11 GB/s** | — |
| **`16+4` MDS** | **Lynx `Clay101 Shared16`** | Warm / `256 KiB` | **`2.69×`** (`≤ 2` ext) | **8.95 GB/s** *(1.69× ISA-L, 58.2× LESS ref)* | 39.93 GB/s *(56.2× LESS ref)* | **152.6 KiB** |
| `16+4` MDS | Intel ISA-L RS *(SIMD)* | Warm / `256 KiB` | `1.00×*` (`1` ext) | 5.29 GB/s | **57.58 GB/s** | — |
| `16+4` MDS | LESS-style incidence *(in-tree scalar ref)* | Warm / `256 KiB` | `2.29×` (`1` ext) | 0.154 GB/s | 0.710 GB/s | — |
| **`16+4` MDS (Cold)** | **Lynx `Clay101 Shared16`** | Cold / `1 MiB` | **`2.69×`** (`≤ 2` ext) | **3.46 GB/s** *(2.27× Cheetah, 2.00× Leo2)* | 19.58 GB/s | **152.6 KiB** |
| `16+4` MDS (Cold) | Cheetah RS *(AVX-512+GFNI)* | Cold / `1 MiB` | `1.00×` (`1` ext) | 1.53 GB/s | **27.01 GB/s** | — |
| `16+4` MDS (Cold) | Leopard2 RS *(AVX2, data-only)* | Cold / `1 MiB` | `1.00×` (`1` ext) | 1.73 GB/s | 19.56 GB/s | — |
| **`64+16` Wide MDS** | **Lynx `Cyc230 Flat-T16`** | Cold / `256 KiB` | **`7.37×`** (`1` ext) | **2.41 GB/s** *(6.03× Cheetah, 6.48× Leo2)* | 12.52 GB/s | **390.2 KiB** |
| `64+16` Wide MDS | Cheetah RS *(AVX-512+GFNI)* | Cold / `256 KiB` | `1.00×` (`1` ext) | 0.400 GB/s | **21.68 GB/s** | — |
| `64+16` Wide MDS | Leopard2 RS *(AVX2, data-only)* | Cold / `256 KiB` | `1.00×` (`1` ext) | 0.372 GB/s | 12.59 GB/s | — |
| **`64+16` Wide MDS** | **Lynx `Cyc230 Flat-T16`** | Warm / `64 KiB` | **`7.37×`** (`1` ext) | **3.72 GB/s** *(1.98× ISA-L)* | **29.17 GB/s** *(1.51× ISA-L)* | **390.2 KiB** |
| `64+16` Wide MDS | Intel ISA-L RS *(SIMD)* | Warm / `64 KiB` | `1.00×*` (`1` ext) | 1.87 GB/s | 19.36 GB/s | — |
| **`(12,2,2)` MR-LRC** | **Lynx `LRC300 MR-SumRank`** | Warm / Cold `256 KiB` | **`1.78×`** (`2.0×` data, `1` ext) | 20.89 / 7.29 GB/s *(3-erasure: **18.18 / 6.85**)* | **113.11** / 29.09 GB/s | 264.8 KiB |
| **`(12,2,2)` Cauchy LRC** | **Lynx `LRC301 Cauchy Opt`** | Warm / Cold `256 KiB` | **`1.78×`** (`2.0×` data, `1` ext) | **20.92 / 7.40 GB/s** *(3-erasure: 18.11 / 6.75)* | 112.10 / **29.24 GB/s** | 264.8 KiB |
| **`(16,2,4)` MR-LRC** | **Lynx `LRC300 MR-SumRank`** | Warm / Cold `256 KiB` | **`1.69×`** (`2.0×` data, `1` ext) | **16.43 / 5.44 GB/s** *(5-erasure: 9.72 / 5.51)* | 36.12 / 21.72 GB/s | 264.8 KiB |
| **`(16,2,4)` Cauchy LRC** | **Lynx `LRC301 Cauchy Opt`** | Warm / Cold `256 KiB` | **`1.69×`** (`2.0×` data, `1` ext) | 16.32 / 5.40 GB/s *(5-erasure: **14.42 / 6.70**)* | **58.71 / 22.81 GB/s** | 264.8 KiB |
| **`(32,4,4)` MR-LRC** | **Lynx `LRC300 MR-SumRank`** | Warm / Cold `256 KiB` | **`3.08×`** (`4.0×` data, `1` ext) | **16.16 / 5.40 GB/s** *(6-erasure: 6.99 / 2.63)* | 34.78 / 22.77 GB/s | 264.8 KiB |

**Benchmark Methodology & Tradeoffs:**
- **Encode vs. Repair:** On bulk encode (`Cheetah RS` cold DRAM; `Intel ISA-L RS` warm `16+4`), standard SIMD Reed–Solomon (`α = 1`) leads because it avoids sub-packet coupling work during encode. During single-disk rebuilds over NVMe or cluster networks, Lynx cuts planned `4 KiB` helper reads `2.11×–7.37×` across all supported MDS geometries (`2.57×–7.37×` on measured `10+4`, `16+4`, and `64+16` stripes with sector-aligned shards `≥ 64 KiB` and `4096 | L`) and outperforms SIMD RS on single-disk CPU repair by `1.69×–6.48×`.
- **Timing Scope & Targets:** CPU repair timings measure unauthenticated recovery of **data target 0** (authenticated leaf/stripe hashing adds hashing overhead); Axis 1 planned `4 KiB` I/O cuts average across all `n` targets (`*` denotes analytical `α = 1` full-shard RS `k × S` baseline where ISA-L has no Axis 1 row; Leopard2 Axis 1 averages `k` data targets only). Adapter timing boundaries differ: `Lynx` times schedule + gather + execute (recording `0` separate commit time on displayed repairs, `n = 7` observations), in-tree scalar refs run `n = 1` observation, `ISA-L` (warm-only encode/repair rows) and `Cheetah` time decode only (`n = 1`), and `Leopard2` times schedule + decode on `AVX2` for data shards only (`repair_single_data_only`, `n = 1`).
- **Multi-Erasure & Memory:** LRC multi-erasure throughput equals `erased_count × S / p50_time` across `3` erasures (`(12,2,2)`), `5` erasures (`(16,2,4)`), and `6` erasures (`(32,4,4)`). `Lynx Plan + Enc WS` reports Axis 5 `peak_live_bytes` excluding stripe payload (`152.6 KiB` for `Clay101`, `390.2 KiB` for `Flat-T16`, and `264.8 KiB` for `LRC300`/`LRC301` at `S = 256 KiB` — which includes `3,132 B` `LrcRepairPlan` alongside `261.8 KiB` encode plan + workspace); external adapters report incompatible quantities (lookup tables vs. full `n × S` stripe buffers) and are omitted (`—`).

![Clay101 Shared16 vs Intel ISA-L RS and In-Tree Scalar CLAY/LESS References](docs/charts/lynx_clay101_vs_competitors.png)

![Wide-Stripe 64+16 Flat-T16 vs Cheetah RS and Leopard2](docs/charts/lynx_wide64_vs_rs.png)

![Selected LRC300 and LRC301 Encode, Local Repair and Multi-Erasure Recovery](docs/charts/lynx_lrc_performance.png)

### Multi-ISA Runtime Scaling (`Scalar` through `AVX-512+GFNI`)

Every profile dispatches automatically across **5 x86-64 SIMD backends** (`SSSE3`, `AVX2`, `AVX2+GFNI`, `AVX-512`, `AVX-512+GFNI`) + baseline `ARMv8.0-A NEON` + portable `Scalar` (**7 backends total**) with bit-identical wire outputs. On x86-64 at uniform `S = 256 KiB`, runtime SIMD dispatch scales up to **`39.4×`** on warm encode (`Clay101 10+4`; `35.0×` on `LRC300 (12,2,2)`) and **`13.5×`** on cold-DRAM single-disk repair (`Clay101 16+4`; `9.5×` on `Flat-T16 64+16`) over portable scalar C++:

![Multi-ISA Scaling Across 6 x86-64 ISAs at Uniform 256 KiB](docs/charts/lynx_isa_scaling.png)

---

## Core Capabilities

1. **`4 KiB`-Aligned Sub-Packetized MDS (`Clay101 Shared16` & `64+16` `Flat-T16`):** Keeps subpackets large (`α = 16`) so single-node repairs on aligned shards (`65536 | S_eff`) touch `1–2` contiguous NVMe extents per helper (under `Shared-Rotate`, pre-split) instead of `16–64` fragmented reads — delivering `2.11×–7.37×` planned physical `4 KiB` I/O reduction (`2.57×` on `10+4`, `2.69×` on `16+4`, `7.37×` on `64+16`) at multi-GB/s SIMD speed inside `152.6–390.2 KiB` encode plan + workspace.
2. **Formally Checked Wide-Stripe Algebra & Fast Local Repair (`LRC300`/`LRC301`):** Pairs `Flat-T16` (`64+16` exact MDS, backed by **19 machine-checked Lean 4 theorems** in `proofs/transposed_parity_mds/` covering symbolic MDS/repair proofs and existential `GF(256)` witnesses, with production normalized-Cauchy tables and SIMD kernels tested by CTest) with maximal-recoverable Sum-Rank (`LRC300`, `113.11 GB/s` at `256 KiB` warm / `139.24 GB/s` peak at `16 KiB` warm / `31.33 GB/s` at `1 MiB` cold encode) and 1-byte Cauchy LRC (`LRC301`, `14.42 GB/s` warm / `6.70 GB/s` cold `(16,2,4)` 5-erasure decode at `256 KiB`).
3. **Zero-Allocation C11 ABI & VTC Integrity:** Caller-owned 64-byte-aligned arenas (`hot_path_alloc_max = 0`), a deterministic three-level NVMe coalescer, and domain-separated `SHA-256` commitments (`LYNX_STRIPE_SHA256` full-stripe VTC via `lynx_correct` and `LYNX_LEAF_SHA256` target-leaf verification via `LYNX_REQUIRE_LEAVES`) with `0` mutated caller shard output bytes on any rejected authenticated call.

---

## Quick Start & Integration

### Prerequisites & Build (`CMake 3.22+`, C11 & C++20 Compiler)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
sudo cmake --install build
```

### Link via CMake or Direct CLI Flags

**CMake:**

```cmake
find_package(lynx CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE lynx::lynx) # or lynx::lynx_shared
```

**Direct CLI (C11 or C++20 against an installed prefix or local `build/`):**

```bash
cc  -std=c11   -O3 app.c   -Iinclude -Lbuild -Wl,-rpath,./build -llynx -o app
c++ -std=c++20 -O3 app.cpp -Iinclude -Lbuild -Wl,-rpath,./build -llynx -o app
```

**C++20 Header-Only Wrapper (`<lynx/lynx.hpp>`):** C++20 callers can also include `<lynx/lynx.hpp>` for zero-overhead `noexcept` RAII handles (`lynx::Plan`, `lynx::Schedule`, `lynx::Workspace`) and `std::span` buffer helpers compatible with `-fno-exceptions -fno-rtti`.

### Complete C11 / C++20 Example (`<lynx/lynx.h>`)

This example encodes a `10+4` `Clay101 Shared16` stripe (`64 KiB` distinct shards), computes and verifies its `SHA-256` stripe digest (note: an unkeyed `SHA-256` digest provides integrity checking when stored/authenticated by the caller, not cryptographic signing), simulates losing disk `0`, plans the profile-minimal `Clay101 Shared16` sub-shard NVMe read slices (**`60.0%` I/O saved** — reading `4.0` shard-equivalents instead of `10.0`), and performs trusted-input sub-shard repair (`LYNX_TRUST_INPUTS`) to rebuild disk `0` bit-for-bit. *(For authenticated partial repair, pass `LYNX_REQUIRE_LEAVES` with `LYNX_LEAF_SHA256` leaf digests; for full-stripe VTC silent-corruption healing, call `lynx_correct` with `LYNX_STRIPE_SHA256`.)*

```c
#include <lynx/lynx.h>

#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    const uint32_t k = 10u, r = 4u, n = 14u;
    const uint64_t shard_bytes = 65536u; /* 64 KiB shards (4 KiB per subpacket) */

    LynxResult rc = LYNX_SUCCESS;
    lynx_config_t cfg;
    lynx_info_t info;
    lynx_io_info_t io_info;
    lynx_need_t need;
    lynx_build_t build;
    lynx_repair_request_t rreq;
    lynx_in_t enc_in, ver_in, rep_in;
    lynx_out_t enc_out, rep_out;
    lynx_exec_t ex;
    lynx_hash_t digest;
    lynx_integrity_t auth;
    lynx_ro_t data_ro[10], all_ro[14], src_ro[32];
    lynx_rw_t par_rw[4], rec_rw[1];

    void *plan_mem = NULL, *sched_scratch = NULL, *sched_mem = NULL, *ws_mem = NULL;
    uint8_t *stripe = NULL, *rebuilt = NULL;
    LynxPlan *plan = NULL;
    lynx_io_plan_t *sched = NULL;
    size_t max_ws = 0u;
    uint64_t helper_bytes = 0u;
    int exit_code = 1;

    /* 1. Describe & create a Clay101 Shared16 (10+4) plan in a caller-owned 64B arena */
    memset(&cfg, 0, sizeof(cfg));
    cfg.struct_size = (uint32_t)sizeof(cfg);
    cfg.family      = LYNX_CODE_CLAY;
    cfg.profile     = LYNX_CLAY_SHARED16;
    cfg.layout      = LYNX_SHARED_ROTATE;
    cfg.k           = k;
    cfg.r           = r;
    cfg.shard_bytes = shard_bytes;

    memset(&info, 0, sizeof(info));
    info.struct_size = (uint32_t)sizeof(info);
    if ((rc = lynx_describe(&cfg, NULL, LYNX_ISA_AUTO, &info)) != LYNX_SUCCESS) goto cleanup;

    plan_mem = lynx_alloc_aligned(info.plan_bytes);
    if (!plan_mem) { rc = LYNX_OUT_OF_MEMORY; goto cleanup; }
    if ((rc = lynx_plan_create(&cfg, NULL, LYNX_ISA_AUTO, plan_mem, info.plan_bytes, &plan)) != LYNX_SUCCESS) {
        goto cleanup;
    }

    /* 2. Plan single-disk trusted-input repair for failed node 0 (BOUND -> MEASURE -> BUILD) */
    memset(&rreq, 0, sizeof(rreq));
    rreq.struct_size          = (uint32_t)sizeof(rreq);
    rreq.objective            = LYNX_MIN_BYTES;
    rreq.trust                = LYNX_TRUST_INPUTS;
    rreq.unavailable.words[0] = UINT64_C(1) << 0u; /* Node 0 failed */
    rreq.wanted.words[0]      = UINT64_C(1) << 0u; /* Rebuild node 0 */

    memset(&build, 0, sizeof(build));
    build.struct_size = (uint32_t)sizeof(build);
    build.mode        = LYNX_BOUND;
    if ((rc = lynx_plan_repair(plan, &rreq, NULL, &build)) != LYNX_SUCCESS) goto cleanup;

    sched_scratch = lynx_alloc_aligned(build.scratch_bytes);
    if (!sched_scratch) { rc = LYNX_OUT_OF_MEMORY; goto cleanup; }
    build.mode          = LYNX_MEASURE;
    build.scratch.data  = sched_scratch;
    build.scratch.bytes = build.scratch_bytes;
    if ((rc = lynx_plan_repair(plan, &rreq, NULL, &build)) != LYNX_SUCCESS) goto cleanup;

    sched_mem = lynx_alloc_aligned(build.storage_bytes);
    if (!sched_mem) { rc = LYNX_OUT_OF_MEMORY; goto cleanup; }
    build.mode          = LYNX_BUILD;
    build.storage.data  = sched_mem;
    build.storage.bytes = build.storage_bytes;
    if ((rc = lynx_plan_repair(plan, &rreq, NULL, &build)) != LYNX_SUCCESS) goto cleanup;
    sched = build.plan;

    memset(&io_info, 0, sizeof(io_info));
    io_info.struct_size = (uint32_t)sizeof(io_info);
    if ((rc = lynx_io_plan_info(sched, &io_info)) != LYNX_SUCCESS) goto cleanup;
    if (io_info.source_count > 32u) { rc = LYNX_INVALID_SIZE; goto cleanup; }

    /* 3. Query worst-case workspace with exact descriptor counts for all 4 operations */
    {
        const LynxOperation ops[4] = {LYNX_OP_ENCODE, LYNX_OP_DIGEST, LYNX_OP_VERIFY, LYNX_OP_REPAIR};
        const size_t descs[4] = {(size_t)n, (size_t)k, (size_t)n, (size_t)io_info.source_count + 1u};
        for (size_t i = 0u; i < 4u; ++i) {
            memset(&need, 0, sizeof(need));
            need.struct_size = (uint32_t)sizeof(need);
            if ((rc = lynx_requirements(plan, ops[i], (ops[i] == LYNX_OP_REPAIR) ? sched : NULL,
                                        NULL, 1u, descs[i], &need)) != LYNX_SUCCESS) {
                goto cleanup;
            }
            if (need.workspace_bytes > max_ws) max_ws = need.workspace_bytes;
        }
    }
    ws_mem  = lynx_alloc_aligned(max_ws);
    stripe  = (uint8_t *)lynx_alloc_aligned((size_t)n * (size_t)shard_bytes);
    rebuilt = (uint8_t *)lynx_alloc_aligned((size_t)shard_bytes);
    if (!ws_mem || !stripe || !rebuilt) { rc = LYNX_OUT_OF_MEMORY; goto cleanup; }

    /* Populate k distinct, non-periodic data shards */
    for (uint32_t s = 0u; s < k; ++s) {
        uint8_t *dst = stripe + (size_t)s * (size_t)shard_bytes;
        for (size_t off = 0u; off < (size_t)shard_bytes; ++off) {
            dst[off] = (uint8_t)((((off * 73u) ^ ((size_t)(s + 1u) * 131u) ^ ((off >> 8u) * 37u)) + 19u) & 0xFFu);
        }
    }
    memset(stripe + (size_t)k * (size_t)shard_bytes, 0, (size_t)r * (size_t)shard_bytes);

    /* 4. Encode 4 parity shards and compute/verify the SHA-256 stripe digest */
    for (uint32_t i = 0u; i < k; ++i) {
        data_ro[i].data  = stripe + (size_t)i * (size_t)shard_bytes;
        data_ro[i].bytes = (size_t)shard_bytes;
    }
    for (uint32_t i = 0u; i < r; ++i) {
        par_rw[i].data  = stripe + (size_t)(k + i) * (size_t)shard_bytes;
        par_rw[i].bytes = (size_t)shard_bytes;
    }
    for (uint32_t i = 0u; i < n; ++i) {
        all_ro[i].data  = stripe + (size_t)i * (size_t)shard_bytes;
        all_ro[i].bytes = (size_t)shard_bytes;
    }

    memset(&ex, 0, sizeof(ex));
    ex.struct_size     = (uint32_t)sizeof(ex);
    ex.workers         = 1u;
    ex.workspace.data  = ws_mem;
    ex.workspace.bytes = max_ws;

    memset(&enc_in, 0, sizeof(enc_in));
    enc_in.struct_size = (uint32_t)sizeof(enc_in);
    enc_in.buffers     = data_ro;
    enc_in.count       = k;

    memset(&enc_out, 0, sizeof(enc_out));
    enc_out.struct_size = (uint32_t)sizeof(enc_out);
    enc_out.buffers     = par_rw;
    enc_out.count       = r;

    if ((rc = lynx_encode(plan, &enc_in, &enc_out, &ex)) != LYNX_SUCCESS) goto cleanup;
    if ((rc = lynx_digest(plan, &enc_in, 1u, 1u, NULL, &digest, &ex)) != LYNX_SUCCESS) goto cleanup;

    memset(&auth, 0, sizeof(auth));
    auth.struct_size     = (uint32_t)sizeof(auth);
    auth.scheme          = LYNX_STRIPE_SHA256;
    auth.stripe_id       = 1u;
    auth.generation      = 1u;
    auth.expected_digest = digest;
    ex.auth              = &auth;

    memset(&ver_in, 0, sizeof(ver_in));
    ver_in.struct_size = (uint32_t)sizeof(ver_in);
    ver_in.buffers     = all_ro;
    ver_in.count       = n;
    if ((rc = lynx_verify(plan, &ver_in, &ex)) != LYNX_SUCCESS) goto cleanup;
    ex.auth = NULL; /* Trusted-input repair below (pass LYNX_REQUIRE_LEAVES + LYNX_LEAF_SHA256 to verify leaves) */

    /* 5. Fetch ONLY the minimal sub-shard helper slices planned by Lynx and rebuild node 0 */
    for (size_t s = 0u; s < io_info.source_count; ++s) {
        src_ro[s].data  = stripe + (size_t)io_info.sources[s].node * (size_t)shard_bytes
                                 + (size_t)io_info.sources[s].off;
        src_ro[s].bytes = (size_t)io_info.sources[s].len;
        helper_bytes   += io_info.sources[s].len;
    }

    memset(&rep_in, 0, sizeof(rep_in));
    rep_in.struct_size = (uint32_t)sizeof(rep_in);
    rep_in.space       = LYNX_SOURCE_SLOTS;
    rep_in.buffers     = src_ro;
    rep_in.count       = io_info.source_count;
    rep_in.binding     = &io_info.binding_hash;

    rec_rw[0].data  = rebuilt;
    rec_rw[0].bytes = (size_t)shard_bytes;
    memset(&rep_out, 0, sizeof(rep_out));
    rep_out.struct_size = (uint32_t)sizeof(rep_out);
    rep_out.buffers     = rec_rw;
    rep_out.count       = 1u;

    if ((rc = lynx_repair_from_slices(plan, sched, &rep_in, &rep_out, &ex)) != LYNX_SUCCESS) goto cleanup;
    if (memcmp(rebuilt, stripe, (size_t)shard_bytes) != 0) { rc = LYNX_INTEGRITY_FAILURE; goto cleanup; }

    printf("Rebuilt node 0 bit-exact from %u slices (read %.2f vs %u shards: %.1f%% I/O saved)\n",
           (unsigned)io_info.source_count,
           (double)helper_bytes / (double)shard_bytes,
           k,
           100.0 * (1.0 - (double)helper_bytes / ((double)k * (double)shard_bytes)));
    exit_code = 0;

cleanup:
    if (exit_code != 0) {
        fprintf(stderr, "Lynx failed: %s\n", lynx_result_string(rc));
    }
    lynx_io_plan_destroy(sched);
    lynx_plan_destroy(plan);
    lynx_free_aligned(rebuilt);
    lynx_free_aligned(stripe);
    lynx_free_aligned(ws_mem);
    lynx_free_aligned(sched_mem);
    lynx_free_aligned(sched_scratch);
    lynx_free_aligned(plan_mem);
    return exit_code;
}
```

### Language Bindings (`bindings/`)

Rust, Go, and Python bindings are available under `bindings/`. Rust's raw FFI crate (`lynx-sys`) exposes all `47/47` frozen `LYNX_1.0` symbols, while the safe `lynx` Rust crate, Go package (`22` wrapped exports), and Python package (`24` wrapped exports) expose idiomatic high-level encode, digest, verify, plan, and repair workflows:

| Language | Directory & Demo | Package / Module | Quick Test & Demo |
| :--- | :--- | :--- | :--- |
| **Rust** | `bindings/rust/` (`examples/demo.rs`) | `lynx` + `lynx-sys` (`47/47` raw ABI, zero-CMake `cc` build) | `cd bindings/rust && cargo test && cargo run --release --example demo` |
| **Go** | `bindings/go/` (`cmd/demo/main.go`) | `github.com/catid/lynx/bindings/go/lynx` (Go 1.21+, `cgo`) | `cd bindings/go && go generate ./... && go test -race ./... && go run ./cmd/demo` |
| **Python** | `bindings/python/` (`demo.py`) | `lynx-ec` (`import lynx`, Python 3.9+, stdlib `ctypes`) | `cd bindings/python && python3 -B build_native.py && python3 -B -W error -m unittest discover -s tests && python3 -B demo.py` |

*(For Python, `build_native.py` compiles `lynx/_liblynx.so` directly without CMake; alternatively point `LYNX_LIB_PATH` or `LYNX_LIB_DIR` at an existing CMake-built `liblynx.so`.)*

```python
import lynx  # High-level Python workflow (see also bindings/rust/examples/demo.rs & bindings/go/cmd/demo/main.go)

cfg = lynx.Config.clay_shared16(10, 4, 65536)
with lynx.Plan(cfg) as plan, lynx.Workspace() as ws:
    data = [bytearray((((i * 73) ^ ((s + 1) * 131) ^ ((i >> 8) * 37)) + 19) & 0xFF for i in range(65536)) for s in range(10)]
    shards = data + plan.encode(data, ws=ws)
    with plan.plan_repair([0], [0]) as sched:
        if plan.repair_shards(sched, shards, ws=ws)[0] != shards[0]:
            raise RuntimeError("repair mismatch")
```

---

## How Lynx Works (High-Level Intuition)

Standard Reed–Solomon treats each shard as one indivisible block, so rebuilding 1 lost disk requires reading `k` full surviving disks. Lynx avoids that bottleneck in three complementary ways:

1. **Sub-Packet Coupling (`Clay101 Shared16`, `6+4`..`20+4`):** Splits each shard into `16` large subpackets (`16 KiB` on `256 KiB` shards) coupled in reversible pairs via a self-inverse `2×2` transform over $`\mathbb{F}_{2^8}`$ (`0x11D`). When one disk fails, non-sibling helpers send only `1/4` of their shard in `≤ 2` contiguous `4 KiB`-aligned reads (under `Shared-Rotate`, pre-split) — cutting planned disk/network traffic by `2.11×–2.76×` (`2.57×` on `10+4`, `2.69×` on `16+4`) while keeping exact 4-failure MDS protection.
2. **Transposed-Parity Wide Stripes (`Cyc230 Flat-T16`, `64+16`):** Arranges 80 drives × 16 planes as a matrix over a degree-16 extension field $`E_{16}`$ obeying $`V X + \gamma (U X)^{\mathsf{T}} = 0`$. Rebuilding any single drive reads `4` same-group helpers plus just **1 of 16 planes** (`1` contiguous extent) from the other `75` drives — `8.69` full-shard equivalents instead of `64` (**`7.37×` less planned I/O**) while keeping exact 16-failure MDS tolerance backed by **19 machine-checked Lean 4 theorems**.
3. **Local XOR Groups + Global Parities (`LRC300` & `LRC301`) + VTC Integrity:** Partitions data disks into local XOR groups so single data or local-parity failures read only local group neighbors (`6–8` disks on the showcased `(12,2,2)`, `(16,2,4)`, and `(32,4,4)` geometries; `1` extent/helper), while global parities recover multi-disk failures (`LRC300` guarantees theoretical Maximal Recoverability; `LRC301` delivers faster 1-byte Cauchy encode and multi-decode on `(16,2,4)`). Optional **Verify-Then-Commit** pairs algebraic error locators with domain-separated `SHA-256` stripe commitments in `lynx_correct` (and leaf digests in `LYNX_REQUIRE_LEAVES` partial repair) so rejected candidates never mutate caller shard output buffers.

For complete mathematical derivations, finite-field formulas, and Lean 4 theorem tables, read **[math.md](math.md)** (~5-minute overview) or dive into the five split chapters at **[math_details.md](math_details.md)**.

---

## Credits, Prior Art & References

Lynx is created and maintained by **Christopher A. Taylor** (`catid/lynx`). The C/C++ library and bindings are released under the **BSD 3-Clause License** (`License.md`), and the standalone Lean 4 proof package (`proofs/transposed_parity_mds/LICENSE`) is released under the **Apache-2.0 License**.

Lynx builds upon foundational storage-coding theory and open-source erasure coding engineering:

- **Minimum-Storage Regenerating (MSR) Codes:** A. G. Dimakis, P. B. Godfrey, Y. Wu, M. J. Wainwright, and K. Ramchandran, *"Network Coding for Distributed Storage Systems,"* *IEEE Trans. Inf. Theory*, 56(9):4539–4551, 2010; M. Ye and A. Barg, *"Explicit Constructions of High-Rate MDS Array Codes with Optimal Repair Bandwidth,"* *IEEE Trans. Inf. Theory*, 63(4):2001–2014, 2017.
- **Coupled-Layer (CLAY) Codes:** M. Vajha, V. Ramkumar, B. Puranik, G. Kini, E. Lobo, B. Sasidharan, P. V. Kumar, A. Barg, M. Ye, S. Narayanamurthy, S. Hussain, and S. Nandi, *"Clay Codes: Moulding MDS Codes to Yield an MSR Code,"* *USENIX FAST '18*, 2018.
- **Locally Repairable & Maximally Recoverable Codes (LRC / PMDS):** C. Huang, H. Simitci, Y. Xu, A. Ogus, B. Calder, P. Gopalan, J. Li, and S. Yekhanin, *"Erasure Coding in Windows Azure Storage,"* *USENIX ATC '12*, 2012; P. Gopalan, C. Huang, H. Simitci, and S. Yekhanin, *"On the Locality of Codeword Symbols,"* *IEEE Trans. Inf. Theory*, 58(11):6925–6934, 2012; M. Blaum, J. L. Hafner, and S. Hetzler, *"Partial-MDS Codes and Their Application to RAID Type of Architectures,"* *IEEE Trans. Inf. Theory*, 59(7):4510–4519, 2013; I. Tamo and A. Barg, *"A Family of Optimal Locally Recoverable Codes,"* *IEEE Trans. Inf. Theory*, 60(8):4661–4676, 2014; U. Martínez-Peñas and F. R. Kschischang, *"Universal and Dynamic Locally Repairable Codes with Maximal Recoverability via Sum-Rank Codes,"* *IEEE Trans. Inf. Theory*, 65(12):7790–7805, 2019.
- **Open-Source Storage EC Ecosystems & Benchmark Baselines:** Intel ISA-L (`intel/isa-l`), Jerasure (`J. S. Plank`), Leopard (`catid/leopard`), Cheetah (`catid/cheetah`), plus in-tree scalar reference implementations modeled on Ceph CLAY and FAST'26 LESS incidence constructions.
