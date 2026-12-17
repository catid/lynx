# <img src="docs/logo.svg" alt="Lynx logo" width="64" height="64" align="absmiddle">&nbsp; Lynx — Storage-Native Erasure Coding with Low Repair I/O

**Lynx (`LYNX_1.0`)** is a zero-allocation C11 and C++20 erasure coding library built to slash distributed storage's primary operational bottleneck: **disk and network rebuild traffic**. Standard Reed–Solomon (RS) reads all $`k`$ surviving shards to rebuild one failed drive; Lynx ships **six storage-native profiles** aligned to **`4 KiB` NVMe sectors** that cut physical repair reads by **`55%–86%`** (`2.0×–7.37×` less I/O) while outperforming SIMD RS on cold-DRAM single-core and multi-core rebuilds.

- **Exact-MDS `r = 6` regenerating codes (`FLAT64_R6` `106` & `SHARED16_R6` `105`):** Cut `4 KiB` single-disk reads by **`65%–69%`** and dual-disk reads by **`40%–44%`** across `6+6..24+6`, reaching **`55.7 GB/s` (`1T`) / `120.3 GB/s` (`8T`)** on `10+6` and **`150.4 GB/s` (`8T`)** on `24+6` cold DRAM (`1 MiB` shards).
- **Complete 6-profile suite behind one `47`-export C11 ABI (`<lynx/lynx.h>`) & C++20 wrapper (`<lynx/lynx.hpp>`):** Covers `r = 6` MDS (`105`, `106`), `r = 4` MDS (`Clay101 Shared16` `101`, `2.11×–2.76×` cut), wide `64+16` MDS (`Flat-T16` `230`, `7.37×` cut, **19 Lean 4 theorems**), and local repair (`LRC300` & `LRC301`).
- **NVMe-aligned extents & Verify-Then-Commit (VTC) integrity:** Caller-owned 64-byte arenas (`0` hot-path allocations), three-level NVMe coalescing (`1–2` extents/helper), and domain-separated `SHA-256` verification (`LYNX_STRIPE_SHA256` / `LYNX_LEAF_SHA256`) with `0` mutated output bytes on any rejected call.
- **7-ISA runtime dispatch:** Isolated per-TU backends for `AVX-512+GFNI`, `AVX-512`, `AVX2+GFNI`, `AVX2`, `SSSE3`, baseline `ARMv8.0-A NEON`, and portable `Scalar` (`-fno-exceptions -fno-rtti`), emitting bit-identical wire bytes across every platform.

---

## When to Pick Each Profile

| Storage Goal | Profile (ID) | Geometries | `4 KiB` Repair I/O Cut | Fault Tolerance & Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Fastest `r = 6` MDS & widest `k`** | `LYNX_PROFILE_FLAT64_R6` (`106`) | `6+6..24+6` | **`-66%..-69%`** data 1L, **`-40%..-44%`** 2L | Exact MDS (any `6` losses); parity 1L reads full $`k S`$ |
| **Symmetric data + parity `r = 6` MDS** | `LYNX_PROFILE_SHARED16_R6` (`105`) | `6+6..18+6` | **`-65%`** data & parity 1L, **`-40%`** 2L (`10+6`) | Exact MDS (any `6` losses); `<= 2` extents/helper |
| **Low-I/O `r = 4` MDS clusters** | `LYNX_CLAY_SHARED16` (`101`) | `6+4..20+4` | **`2.11×–2.76×`** (`-61%..-63%`, `<= 2` ext) | Exact MDS (any `4` losses) + VTC `SHA-256` |
| **Low-overhead wide stripes (`1.25×`)** | `LYNX_PROFILE_TRANSPOSE_FLAT_T16` (`230`) | `64+16` | **`7.37×`** (`-86.4%`, `1` ext/helper) | Exact MDS (any `16` losses; **19 Lean 4 theorems**) |
| **Maximal Recoverability LRC** | `LYNX_LRC_MR_SUMRANK` (`300`) | `(12,2,2)`, `(16,2,4)`, `(32,4,4)` | **`2.0×–4.0×`** data (`1` ext) | Unconditional MR + `LYNX_EC_AUTH_PMDS` healing |
| **Fastest 1-byte Cauchy LRC** | `LYNX_PROFILE_LRC_CAUCHY_OPT` (`301`) | `(12,2,2)`, `(16,2,4)` | **`2.0×`** data (`1` ext) | Optimal $`d_{\min} = h + 2`$; fastest `(16,2,4)` encode |

---

## Performance: `10+6` Exact-MDS Shootout (Cold DRAM)

Measured on an idle **AMD Ryzen Threadripper 9980X** (`AVX-512+GFNI`, `GCC 13.3 -O3`, cold DRAM ring `> 4 × LLC`, `0` Lynx hot-path allocs, `100%` KAT verified; [`results/lynx_10plus6_shootout_9980x_r6.csv`](results/lynx_10plus6_shootout_9980x_r6.csv) & [`results/lynx_10plus6_8t_9980x_r6.csv`](results/lynx_10plus6_8t_9980x_r6.csv)) against `512`-bit **Intel ISA-L** (`max(best_chunked, unchunked)`) and **Cheetah RS** (`AVX-512+GFNI`, `max(auto, direct)`):

| `10+6` Op (`S = 1 MiB`, Cold) | `FLAT64_R6` (`106`) | `SHARED16_R6` (`105`) | Intel ISA-L | Cheetah RS | `4K` Sectors (F64 / S16 / RS) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`1T` Encode** | 15.33 GB/s | 13.63 GB/s | 11.90 GB/s | **18.80 GB/s** | `2,560 / 2,560 / 2,560` |
| **`1T` 1-Loss (Data)** | **55.74 GB/s** | 41.02 GB/s | 19.16 GB/s | 23.66 GB/s | **`859` (`-66%`) / `896` (`-65%`)** / `2,560` |
| **`1T` 1-Loss (Parity)** | 16.28 GB/s | **41.31 GB/s** | 19.16 GB/s | 23.66 GB/s | `2,560` / **`896` (`-65%`)** / `2,560` |
| **`1T` 2-Loss Repair** | **22.44 GB/s** | 15.94 GB/s | 19.44 GB/s | 16.95 GB/s | `1,544` (`-40%`) / **`1,536` (`-40%`)** / `2,560` |
| **`1T` `25 GbE` (1L / 2L)** | **798 / 842 MB/s** | 733 / 785 MB/s | 269 / 538 MB/s | 276 / 528 MB/s | `2.7×–3.0×` 1L · `1.46×–1.56×` 2L |
| **`1T` `100 GbE` (1L / 2L)** | **2,233 / 2,155 MB/s** | 1,909 / 1,806 MB/s | 756 / 1,521 MB/s | 818 / 1,439 MB/s | `2.5×–3.0×` 1L · `1.19×–1.42×` 2L |
| **`8T` Encode** | **35.60 GB/s** | 20.29 GB/s | 23.70 GB/s | 18.99 GB/s | `1.50×` ISA-L (`FLAT64_R6`) |
| **`8T` 1-Loss (Data / Par)** | **120.30** / 45.03 GB/s | 106.35 / **108.66 GB/s** | 44.07 GB/s | 24.30 GB/s | `2.41×–2.73×` ISA-L |
| **`8T` 2-Loss Repair** | **59.58 GB/s** | 46.16 GB/s | 37.19 GB/s | 16.93 GB/s | `1.24×–1.60×` ISA-L |

*Honest `SHARED16_R6` vs. `FLAT64_R6` tradeoff:* `FLAT64_R6` beats Intel ISA-L across `100%` of `1T` and `8T` cold encode (`15.26–15.43 GB/s` `1T`), data 1-loss (`43.63–55.74 GB/s`), and 2-loss (`19.32–22.44 GB/s` across `32K–1M`). `SHARED16_R6` adds symmetric parity 1-loss (`39.61–41.31 GB/s` `1T`, `-65%` sectors at `64K–1M`) and beats ISA-L on `25 GbE` (`1.35×–1.50×`), `100 GbE` (`1.04×–1.30×`), and `8T` cold `256K/1M` 2-loss (`38.45 / 46.16 GB/s`), while its raw in-RAM `1T` cold `2`-loss CPU (`10.30 / 14.47 / 14.84 / 15.94 GB/s` at `32K/64K/256K/1M`) trails `10S` ISA-L at `32K`, `256K`, and `1M` (`0.73×`, `0.73×`, `0.82×`) due to coupled $`E_2`$ solver work. Choose `FLAT64_R6` for maximum raw throughput or `k > 18`; choose `SHARED16_R6` when parity disks need the same `-65%` repair cut as data disks.

![Lynx r = 6 10+6 Cold-DRAM Shootout](docs/charts/lynx_r6_shootout.png)

### Multi-Geometry `r = 6` Scaling (`S = 1 MiB`, Cold DRAM)

Source: [`results/lynx_r6_multigeom_9980x.csv`](results/lynx_r6_multigeom_9980x.csv) (`100%` KAT PASS across `10+6`, `16+6`, `18+6`, `24+6`):

| Geometry | Profile | `4K` Sectors: 1L Data / 2L | `1T` Cold: 1L Data / 2L | `8T` Cold: 1L Data / 2L | `8T` Cold: 1L Par / 6L Dec |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`10+6`** | `FLAT64_R6` / `SHARED16_R6` | `859` (`-66%`) / `1,536` (`-40%`) | **57.0** / **22.5 GB/s** | **117.3** / **59.9 GB/s** | **113.6** (`S16`) / 27.1 GB/s |
| **`16+6`** | `FLAT64_R6` / `SHARED16_R6` | `1,330` (`-68%`) / `2,304` (`-44%`) | **57.0** / **23.3 GB/s** | **133.9** / **62.2 GB/s** | **118.3** (`S16`) / 30.3 GB/s |
| **`18+6`** | `FLAT64_R6` / `SHARED16_R6` | `1,419` (`-69%`) / `2,576` (`-44%`) | **53.5** / **21.7 GB/s** | **145.6** / **65.6 GB/s** | **128.1** (`S16`) / 29.7 GB/s |
| **`24+6`** | `FLAT64_R6` (`106`) | **`1,890` (`-69%`) / `3,432` (`-44%`)** | **56.0** / **24.3 GB/s** | **150.4** / **69.3 GB/s** | 46.3 / **34.2 GB/s** |

![Lynx r = 6 Pipelined Network Rebuild and Multi-Geometry Scaling](docs/charts/lynx_r6_network_and_multigeom.png)

### Core `r = 4` MDS, Wide-Stripe `64+16` & LRC (`1T` Cold DRAM)

Full multi-axis tables across all `6` profiles and `6` x86 ISAs live in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** (`results/summary/` & `results/rs_competitors_summary/`):

| Stripe & Profile | Shard Size | `4 KiB` Cut (Ext) | `1T` Cold Repair | `1T` Cold Encode | Plan + Enc WS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`10+4` `Clay101` (`101`)** | `256 KiB` | **`2.57×`** (`<= 2`) | **4.72 GB/s** *(1.78× Cheetah)* | 16.06 GB/s | `152.6 KiB` |
| **`16+4` `Clay101` (`101`)** | `1 MiB` | **`2.69×`** (`<= 2`) | **3.46 GB/s** *(2.27× Cheetah)* | 19.58 GB/s | `152.6 KiB` |
| **`64+16` `Flat-T16` (`230`)** | `256 KiB` | **`7.37×`** (`1`) | **2.41 GB/s** *(6.03× Cheetah)* | 12.52 GB/s | `390.2 KiB` |
| **`(12,2,2)` `LRC300` / `301`** | `256 KiB` | **`2.0×`** data (`1`) | **7.29 / 7.40 GB/s** | **29.09 / 29.24 GB/s** | `264.8 KiB` |
| **`(16,2,4)` `LRC300` / `301`** | `256 KiB` | **`2.0×`** data (`1`) | **5.44 / 5.40 GB/s** | 21.72 / **22.81 GB/s** | `264.8 KiB` |
| **`(32,4,4)` `LRC300` (`300`)** | `256 KiB` | **`4.0×`** data (`1`) | **5.40 GB/s** | **22.77 GB/s** | `264.8 KiB` |

![Wide-Stripe 64+16 Flat-T16 vs Cheetah RS and Leopard2](docs/charts/lynx_wide64_vs_rs.png)

![Multi-ISA Scaling Across 6 x86-64 ISAs at Uniform 256 KiB](docs/charts/lynx_isa_scaling.png)

---

## Quick Start

Requires CMake 3.22+ and a C11 / C++20 compiler. Link via `find_package(lynx CONFIG REQUIRED)` (`lynx::lynx` or `lynx::lynx_shared`) or `-Iinclude -Lbuild -llynx`:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build --output-on-failure
```

### Complete C11 / C++20 Example (`10+6` `SHARED16_R6`, `65.0%` Repair I/O Saved)

Encodes a `10+6` `SHARED16_R6` stripe (`64 KiB` shards), verifies its `SHA-256` stripe digest, plans minimal sub-shard NVMe reads for failed disk `0` (`3.50` vs. `10` shards — **`65.0%` I/O saved**), and rebuilds disk `0` bit-exact. *(Swap `LYNX_PROFILE_SHARED16_R6` + `LYNX_SHARED_ROTATE` for `LYNX_PROFILE_FLAT64_R6` + `LYNX_LAYOUT_LINEAR` for peak raw throughput; pass `LYNX_REQUIRE_LEAVES` + `LYNX_LEAF_SHA256` for authenticated partial repair, or use `<lynx/lynx.hpp>` for `noexcept` C++20 RAII wrappers.)*

```c
#include <lynx/lynx.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    const uint32_t k = 10u, r = 6u, n = 16u;
    const uint64_t sb = 65536u; /* 64 KiB shards (4 KiB per subpacket) */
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
    lynx_ro_t data_ro[10], all_ro[16], src_ro[32];
    lynx_rw_t par_rw[6], rec_rw[1];
    void *plan_mem = NULL, *scratch = NULL, *sched_mem = NULL, *ws = NULL;
    uint8_t *stripe = NULL, *rebuilt = NULL;
    LynxPlan *plan = NULL;
    lynx_io_plan_t *sched = NULL;
    size_t max_ws = 0u;
    uint64_t helper_bytes = 0u;
    int exit_code = 1;

    memset(&cfg, 0, sizeof(cfg));
    cfg.struct_size = (uint32_t)sizeof(cfg);
    cfg.family = LYNX_CODE_CLAY;
    cfg.profile = LYNX_PROFILE_SHARED16_R6;
    cfg.layout = LYNX_SHARED_ROTATE;
    cfg.k = k; cfg.r = r; cfg.shard_bytes = sb;

    memset(&info, 0, sizeof(info)); info.struct_size = (uint32_t)sizeof(info);
    if ((rc = lynx_describe(&cfg, NULL, LYNX_ISA_AUTO, &info)) != LYNX_SUCCESS) goto done;
    if (!(plan_mem = lynx_alloc_aligned(info.plan_bytes))) { rc = LYNX_OUT_OF_MEMORY; goto done; }
    if ((rc = lynx_plan_create(&cfg, NULL, LYNX_ISA_AUTO, plan_mem, info.plan_bytes, &plan)) != LYNX_SUCCESS) goto done;

    memset(&rreq, 0, sizeof(rreq));
    rreq.struct_size = (uint32_t)sizeof(rreq);
    rreq.objective = LYNX_MIN_BYTES;
    rreq.trust = LYNX_TRUST_INPUTS;
    rreq.unavailable.words[0] = UINT64_C(1) << 0u;
    rreq.wanted.words[0] = UINT64_C(1) << 0u;

    memset(&build, 0, sizeof(build)); build.struct_size = (uint32_t)sizeof(build);
    build.mode = LYNX_BOUND;
    if ((rc = lynx_plan_repair(plan, &rreq, NULL, &build)) != LYNX_SUCCESS) goto done;
    if (!(scratch = lynx_alloc_aligned(build.scratch_bytes))) { rc = LYNX_OUT_OF_MEMORY; goto done; }
    build.mode = LYNX_MEASURE; build.scratch.data = scratch; build.scratch.bytes = build.scratch_bytes;
    if ((rc = lynx_plan_repair(plan, &rreq, NULL, &build)) != LYNX_SUCCESS) goto done;
    if (!(sched_mem = lynx_alloc_aligned(build.storage_bytes))) { rc = LYNX_OUT_OF_MEMORY; goto done; }
    build.mode = LYNX_BUILD; build.storage.data = sched_mem; build.storage.bytes = build.storage_bytes;
    if ((rc = lynx_plan_repair(plan, &rreq, NULL, &build)) != LYNX_SUCCESS) goto done;
    sched = build.plan;

    memset(&io_info, 0, sizeof(io_info)); io_info.struct_size = (uint32_t)sizeof(io_info);
    if ((rc = lynx_io_plan_info(sched, &io_info)) != LYNX_SUCCESS) goto done;
    if (io_info.source_count > 32u) { rc = LYNX_INVALID_SIZE; goto done; }

    {
        const LynxOperation ops[4] = {LYNX_OP_ENCODE, LYNX_OP_DIGEST, LYNX_OP_VERIFY, LYNX_OP_REPAIR};
        const size_t descs[4] = {(size_t)n, (size_t)k, (size_t)n, (size_t)io_info.source_count + 1u};
        for (size_t i = 0u; i < 4u; ++i) {
            memset(&need, 0, sizeof(need)); need.struct_size = (uint32_t)sizeof(need);
            if ((rc = lynx_requirements(plan, ops[i], (ops[i] == LYNX_OP_REPAIR) ? sched : NULL,
                                        NULL, 1u, descs[i], &need)) != LYNX_SUCCESS) goto done;
            if (need.workspace_bytes > max_ws) max_ws = need.workspace_bytes;
        }
    }
    ws = lynx_alloc_aligned(max_ws);
    stripe = (uint8_t *)lynx_alloc_aligned((size_t)n * (size_t)sb);
    rebuilt = (uint8_t *)lynx_alloc_aligned((size_t)sb);
    if (!ws || !stripe || !rebuilt) { rc = LYNX_OUT_OF_MEMORY; goto done; }

    for (uint32_t s = 0u; s < k; ++s) {
        uint8_t *p = stripe + (size_t)s * (size_t)sb;
        for (size_t i = 0u; i < (size_t)sb; ++i) p[i] = (uint8_t)(((i * 73u) ^ ((size_t)(s + 1u) * 131u)) + 19u);
    }
    for (uint32_t i = 0u; i < k; ++i) { data_ro[i].data = stripe + (size_t)i * (size_t)sb; data_ro[i].bytes = (size_t)sb; }
    for (uint32_t i = 0u; i < r; ++i) { par_rw[i].data = stripe + (size_t)(k + i) * (size_t)sb; par_rw[i].bytes = (size_t)sb; }
    for (uint32_t i = 0u; i < n; ++i) { all_ro[i].data = stripe + (size_t)i * (size_t)sb; all_ro[i].bytes = (size_t)sb; }

    memset(&ex, 0, sizeof(ex)); ex.struct_size = (uint32_t)sizeof(ex);
    ex.workers = 1u; ex.workspace.data = ws; ex.workspace.bytes = max_ws;
    memset(&enc_in, 0, sizeof(enc_in)); enc_in.struct_size = (uint32_t)sizeof(enc_in); enc_in.buffers = data_ro; enc_in.count = k;
    memset(&enc_out, 0, sizeof(enc_out)); enc_out.struct_size = (uint32_t)sizeof(enc_out); enc_out.buffers = par_rw; enc_out.count = r;
    if ((rc = lynx_encode(plan, &enc_in, &enc_out, &ex)) != LYNX_SUCCESS) goto done;
    if ((rc = lynx_digest(plan, &enc_in, 1u, 1u, NULL, &digest, &ex)) != LYNX_SUCCESS) goto done;

    memset(&auth, 0, sizeof(auth)); auth.struct_size = (uint32_t)sizeof(auth);
    auth.scheme = LYNX_STRIPE_SHA256; auth.stripe_id = 1u; auth.generation = 1u; auth.expected_digest = digest;
    ex.auth = &auth;
    memset(&ver_in, 0, sizeof(ver_in)); ver_in.struct_size = (uint32_t)sizeof(ver_in); ver_in.buffers = all_ro; ver_in.count = n;
    if ((rc = lynx_verify(plan, &ver_in, &ex)) != LYNX_SUCCESS) goto done;
    ex.auth = NULL;

    for (size_t s = 0u; s < io_info.source_count; ++s) {
        src_ro[s].data = stripe + (size_t)io_info.sources[s].node * (size_t)sb + (size_t)io_info.sources[s].off;
        src_ro[s].bytes = (size_t)io_info.sources[s].len;
        helper_bytes += io_info.sources[s].len;
    }
    memset(&rep_in, 0, sizeof(rep_in)); rep_in.struct_size = (uint32_t)sizeof(rep_in);
    rep_in.space = LYNX_SOURCE_SLOTS; rep_in.buffers = src_ro; rep_in.count = io_info.source_count; rep_in.binding = &io_info.binding_hash;
    rec_rw[0].data = rebuilt; rec_rw[0].bytes = (size_t)sb;
    memset(&rep_out, 0, sizeof(rep_out)); rep_out.struct_size = (uint32_t)sizeof(rep_out); rep_out.buffers = rec_rw; rep_out.count = 1u;
    if ((rc = lynx_repair_from_slices(plan, sched, &rep_in, &rep_out, &ex)) != LYNX_SUCCESS) goto done;
    if (memcmp(rebuilt, stripe, (size_t)sb) != 0) { rc = LYNX_INTEGRITY_FAILURE; goto done; }

    printf("Rebuilt node 0 bit-exact from %u slices (%.2f vs %u shards: %.1f%% I/O saved)\n",
           (unsigned)io_info.source_count, (double)helper_bytes / (double)sb, k,
           100.0 * (1.0 - (double)helper_bytes / ((double)k * (double)sb)));
    exit_code = 0;
done:
    if (exit_code != 0) fprintf(stderr, "Lynx failed: %s\n", lynx_result_string(rc));
    lynx_io_plan_destroy(sched); lynx_plan_destroy(plan);
    lynx_free_aligned(rebuilt); lynx_free_aligned(stripe); lynx_free_aligned(ws);
    lynx_free_aligned(sched_mem); lynx_free_aligned(scratch); lynx_free_aligned(plan_mem);
    return exit_code;
}
```

### Language Bindings (`bindings/`)

Self-contained Rust (`lynx-sys` `47/47` ABI + safe `lynx`), Go (`cgo`), and Python (`ctypes`) bindings live under `bindings/`:

| Language | Path | Quick Test & Demo |
| :--- | :--- | :--- |
| **Rust** | [`bindings/rust/`](bindings/rust/) | `cd bindings/rust && cargo test && cargo run --release --example demo` |
| **Go** | [`bindings/go/`](bindings/go/) | `cd bindings/go && go generate ./... && go test -race ./... && go run ./cmd/demo` |
| **Python** | [`bindings/python/`](bindings/python/) | `cd bindings/python && python3 -B build_native.py && python3 -B -W error -m unittest discover -s tests && python3 -B demo.py` |

```python
import lynx
cfg = lynx.Config.shared16_r6(10, 65536) # or lynx.Config.flat64_r6(10, 65536)
with lynx.Plan(cfg) as plan, lynx.Workspace() as ws:
    data = [bytearray((((i * 73) ^ ((s + 1) * 131)) + 19) & 0xFF for i in range(65536)) for s in range(10)]
    shards = data + plan.encode(data, ws=ws)
    with plan.plan_repair([0], [0]) as sched:
        if plan.repair_shards(sched, shards, ws=ws)[0] != shards[0]:
            raise RuntimeError("repair mismatch")
```

---

## How Lynx Works

1. **Exact-MDS `r = 6` Regenerating Codes (`FLAT64_R6` `106` & `SHARED16_R6` `105`):** Build a prefix-shortened Consecutive Vandermonde outer code over $`\mathbb{F}_{2^8}`$ (`0x11D`) whose bit-0 symmetry cuts `10+6` parity evaluation from `60` to **`20` multiplies**. `SHARED16_R6` (`6+6..18+6`) couples `16` subpackets using Half-Multiply $`E_2`$ (`0x20`) involutory transforms ($`0.5`$ muls/byte, `134,596/134,596` MDS) so both data and parity 1-loss read `3.50 S` (`-65%`, `<= 2` extents). `FLAT64_R6` (`6+6..24+6`) splits each shard with zero tail into $`S = 6 L_6 + 4 L_4`$ and twists parities over $`E_2`$ (`k <= 16`) or quartic $`E_4`$ (`0x06`, `0.25` muls/byte, `593,775/593,775` MDS to `24+6`), accelerated by `3`-mul Karatsuba $`E_2`$ kernels (`e2_lincomb_128`).
2. **`r = 4` Coupled Subpackets (`Clay101 Shared16`, `6+4..20+4`):** Splits shards into `16` large subpackets coupled via self-inverse $`2 \times 2`$ transforms ($`c = \mathtt{0x07}`$), cutting planned `4 KiB` single-disk reads `2.11×–2.76×` in `<= 2` extents/helper.
3. **Wide-Stripe Transposed Parity (`Flat-T16`, `64+16`):** Satisfies $`V X + \gamma (U X)^{\mathsf{T}} = 0`$ over $`E_{16}`$ (`16` planes), reading `8.69` vs. `64` shard-equivalents (**`7.37×`** less I/O, `1` extent/helper) backed by **19 machine-checked Lean 4 theorems**.
4. **Local XOR Groups (`LRC300`/`LRC301`) & VTC Integrity:** Rebuilds single data/local-parity failures from local XOR neighbors (`1` extent/helper) while global parities handle multi-disk losses (`LRC300` guarantees Maximal Recoverability). Domain-separated `SHA-256` VTC guarantees `0` mutated caller bytes on any rejected call.

Full proofs and specifications live in **[math.md](math.md)** (~5 min) and **[math_details.md](math_details.md)** (`6` split chapters under `docs/math/`).

---

## Credits & Prior Art

Created and maintained by **Christopher A. Taylor** (`catid/lynx`, **BSD 3-Clause License** in `License.md`; standalone Lean 4 proof package `proofs/transposed_parity_mds/` under **Apache-2.0**). Builds on MSR codes (Dimakis et al. 2010; Ye–Barg 2017), CLAY codes (Vajha et al., USENIX FAST '18), Locally Repairable & Maximally Recoverable codes (Huang et al. 2012; Gopalan et al. 2012; Blaum–Hafner–Hetzler 2013; Tamo–Barg 2014; Martínez-Peñas–Kschischang 2019), and open-source storage EC baselines (`Intel ISA-L`, `Jerasure`, `catid/cheetah`, `catid/leopard`, Ceph CLAY, FAST'26 LESS).
