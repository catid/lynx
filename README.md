# <img src="docs/logo.svg" alt="Lynx logo" width="64" height="64" align="absmiddle">&nbsp; Lynx — Erasure coding for smaller rebuild reads

When a drive fails in a `16+4` Reed–Solomon stripe, a conventional rebuild reads 16 full shards. **Lynx reads 5.95 shards on average**, saving 63% of disk and network traffic. You keep the same storage capacity and can still recover from **any four drive failures**.

Clay101 divides each shard into 16 slices and couples pairs of slices across drives. A rebuild can then read just the needed slices from most surviving drives. At `1 MiB` per shard, each helper serves at most two contiguous, `4 KiB`-aligned reads.

![Lynx storage cluster FEC animation: local Group 1 fast repair with Group 2 idle, plus global parity G1 and G2 rescuing double failures](docs/charts/lynx_cluster_demo.gif)

## How Much Data Does a Rebuild Read?

Here $`S`$ is one `1 MiB` shard, or 256 sectors of `4 KiB` each. Read volume sums the bytes fetched from all helpers. A helper can supply less than one shard.

| Stripe | Losses | Standard RS | Lynx reads | Repair choice |
| :--- | :--- | ---: | ---: | :--- |
| `16+4` Clay101 | 1 | `16 S` | **`5.95 S`** | Uniform mean over all 20 targets, range `5.5–6.25 S` |
| `16+4` Clay101 | 2 | `16 S` | `16 S` | Pair16 with `LYNX_MIN_FANOUT` or `max_helpers=16` |
| `16+4` Clay101 | 2, 3, 4 | `16 S` | `18 S, 17 S, 16 S` | `LYNX_FULL` with `LYNX_MIN_BYTES` |
| `10+6` Shared16 | 1 data or parity | `10 S` | **`3.50 S`** | 896 sectors for every target |
| `10+6` Flat64 | 1 data | `10 S` | **`3.1867 S`** | Uniform mean over the ten data targets |
| `10+6` Flat64 | 1 parity | `10 S` | `10 S` | Read all data shards |
| `10+6` Shared16 / Flat64 | 2, nodes `{0,1}` | `10 S` | `6.00 / 6.03 S` | 1,536 / 1,544 sectors |
| `10+6` either profile | 3–6 | `10 S` | `10 S` | Full decode |

**Clay101 helper selection.** With no cached reads or slow helpers, the default `LYNX_REPAIR_AUTO` and `LYNX_MIN_BYTES` select Pair16 for two losses, reading 16 full helpers. The planner reads all survivors for three or four losses. A 16-helper cap therefore rules out the three-loss schedule.

**Flat64 target selection.** Single-data repairs span **649–859 sectors**, averaging **815.8 sectors**. The benchmark uses node 0, tied for the worst case at **859 sectors**. One `4 KiB` plane is `0.390625%` of a shard. The four-plane component totals `16 KiB` (`1.5625%`).

**Two losses.** Shared16 reads `6 S` for 48 of 120 pairs, `6.125 S` for 64 and `10 S` for eight. The mean is `6.33 S`. Flat64 can fall back to full-component reads when the lost nodes share a group.

**Small objects.** Local repair codes (LRC) can rebuild a missing data shard from its own group, even at `4 KiB` per shard. Their recovery guarantees depend on which groups lose drives.

---

## Which Mode Should I Pick?

| Cluster & Goal | Lynx Mode | Stripes | 1-Drive Rebuild I/O | Fault Tolerance |
| :--- | :--- | :---: | :---: | :--- |
| **6-parity, fast data rebuilds** | `LYNX_PROFILE_FLAT64_R6` | `6+6..24+6` | **`68%` less** on average for `10+6` data | Survives **any 6** losses |
| **6-parity, low parity-drive I/O too** | `LYNX_PROFILE_SHARED16_R6` | `6+6..18+6` | **`65%` less** for `10+6` data and parity | Survives **any 6** losses |
| **4-parity** | `LYNX_PROFILE_CLAY_SHARED16` | `k = 6, 10, 12, 16, 20` | **`2.11×–2.76×` less** (`<= 2` reads/drive) | Survives **any 4** losses |
| **Wide archive (`1.25×` storage)** | `LYNX_PROFILE_TRANSPOSE_FLAT_T16` | `64+16` | **`7.37×` less** (`8.69` vs. `64` drives, `1` read) | Survives **any 16** losses |
| **Tiny `4 KiB+` objects / local groups** | `LYNX_PROFILE_LRC_MR_SUMRANK` / `LYNX_PROFILE_LRC_CAUCHY_OPT` | e.g. `(12,2,2)`, `(16,2,4)`, `(32,4,4)` | **`2.0×–4.0×` less** (`1` read/drive) | Local group + global parities |

Clay101 (101) and Shared16 (105) are reduced-subpacketization coupled-layer MDS codes. They keep the slice count small and read more than the theoretical MSR cut-set minimum.

---

## Speed & Network Impact (`10+6` vs. Intel ISA-L & Cheetah RS)

Measured on an idle **AMD Ryzen Threadripper 9980X** (`AVX-512+GFNI`, `GCC 13.3 -O3`, cold DRAM `> 4 ×` L3 cache, `1 MiB` shards, `0` Lynx hot-path allocations; verified CSVs in [`results/lynx_10plus6_shootout_9980x_r6.csv`](results/lynx_10plus6_shootout_9980x_r6.csv) and [`results/lynx_10plus6_8t_9980x_r6.csv`](results/lynx_10plus6_8t_9980x_r6.csv)):

![Lynx r = 6 10+6 Cold-DRAM Shootout](docs/charts/lynx_r6_shootout.png)

CPU goodput in GB/s counts the whole data stripe, $`G_{\mathrm{CPU}} = k S / t_{\mathrm{CPU}}`$. Reconstructed-byte throughput counts only the $`e`$ rebuilt shards, $`e S / t`$. For example, `56.24 GB/s` of CPU goodput for one loss in `10+6` means `5.624 GB/s` of rebuilt data before transfer time.

The GbE rows give a **serialized CPU-plus-link estimate** of $`e S / (t_{\mathrm{CPU}} + B_{\mathrm{read}}/R)`$ in MB/s. The model transfers all helper bytes over a link of rate $`R`$ bytes/s with no overlap.

| `10+6` Operation (`1 MiB`, Cold DRAM) | Lynx `FLAT64_R6` | Lynx `SHARED16_R6` | Intel ISA-L RS | Cheetah RS |
| :--- | :---: | :---: | :---: | :---: |
| **`1T` Encode** | 15.04 GB/s | 13.83 GB/s | 12.02 GB/s | **19.34 GB/s** |
| **`1T` 1-Drive Rebuild (Data)** | **56.24 GB/s** (`-66%` I/O) | 41.62 GB/s (`-65%` I/O) | 19.36 GB/s | 23.28 GB/s |
| **`1T` 1-Drive Rebuild (Parity)** | 20.04 GB/s | **41.71 GB/s** (`-65%` I/O) | 19.36 GB/s‡ | 23.28 GB/s‡ |
| **`1T` 2-Drive Rebuild** | **40.69 GB/s** (`-40%` I/O) | 38.05 GB/s (`-40%` I/O) | 19.82 GB/s | 16.35 GB/s |
| **`1T` `25 GbE` Rebuild (1L / 2L)** | **799 / 919 MB/s** | 735 / 916 MB/s | 269 / 540 MB/s | 276 / 525 MB/s |
| **`1T` `100 GbE` Rebuild (1L / 2L)** | **2,241 / 2,746 MB/s** | 1,922 / 2,692 MB/s | 760 / 1,533 MB/s | 813 / 1,417 MB/s |
| **`8T` Encode** | **75.32 GB/s** | 71.32 GB/s | 49.17 GB/s | 18.79 GB/s |
| **`8T` 1-Drive Rebuild (Data / Par)** | **299.05** / 98.25 GB/s | 249.88 / **244.17 GB/s** | 152.18 GB/s‡ | 23.54 GB/s‡ |
| **`8T` 2-Drive Rebuild** | 135.87 GB/s | **166.03 GB/s** | 124.45 GB/s | 16.41 GB/s |

*‡Symmetric MDS Reed–Solomon (`Intel ISA-L`, `Cheetah RS`) reads all `k = 10` surviving shards identically for any single data or parity failure; these cells show the measured symmetric `1-Loss` RS rate (`repair_1loss_data`) from the shootout CSVs.*

![Lynx r = 6 Estimated Network Rebuild and Multi-Geometry Scaling](docs/charts/lynx_r6_network_and_multigeom.png)

See [benchmarks](docs/BENCHMARKS.md) for `32 KiB–1 MiB` shards and the full comparisons for [Clay101](docs/charts/lynx_clay101_vs_competitors.png), [wide stripes](docs/charts/lynx_wide64_vs_rs.png), [local repair](docs/charts/lynx_lrc_performance.png) and [CPU instruction sets](docs/charts/lynx_isa_scaling.png).

---

## Production Safety & Platform Support

- **Zero hot-path allocations:** Caller-owned 64-byte-aligned workspaces behind a compact C11 API (`<lynx/lynx.h>`) and header-only C++20 wrapper (`<lynx/lynx.hpp>`), built without C++ exceptions or RTTI.
- **Silent corruption protection:** Use `LYNX_HELPER_AND_TARGET_SHA256` with trusted digests to verify helper ranges before decoding and rebuilt shards before writing outputs. [Integrity and correction](docs/math/05-vtc-integrity-and-references.md) describes the limits for each profile.
- **Bit-identical across x86-64 and ARM64:** Automatic runtime dispatch across `AVX-512+GFNI`, `AVX-512`, `AVX2+GFNI`, `AVX2`, `SSSE3`, `ARMv8.0-A NEON` (with optional `ARMv8.2 EOR3` acceleration), and portable `Scalar` — with strict per-file ISA isolation so one binary per architecture runs safely across CPU generations.

---

## Quick Start

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build --output-on-failure
```

This C++20 example uses the `LYNX_2.0` C11 API. Save it as `rebuild.cpp`. Node 0 is one of the `6.25 S` targets.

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
    auto cfg = lynx_clay4(k, S);
    lynx_plan_t* plan = nullptr;
    check(lynx_plan_create(&cfg, LYNX_ISA_AUTO, &plan));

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

    // Rebuild node 0 from the scheduled reads. Keep its original only for comparison.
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
c++ -std=c++20 -Iinclude rebuild.cpp build/liblynx.a -o rebuild
./rebuild
```

- **Bindings:** **Rust** ([`bindings/rust/`](bindings/rust/)), **Go** ([`bindings/go/`](bindings/go/)), and **Python** ([`bindings/python/`](bindings/python/)).
- **Math & Proofs:** 5-minute overview in **[math.md](math.md)**, full specs in **[math_details.md](math_details.md)** (`docs/math/`), and 19 Lean 4 theorems in **[proofs/transposed_parity_mds/](proofs/transposed_parity_mds/)**.
- **Whitepaper / Defensive Prior Art:** **[PDF](docs/papers/01_block_tower_storage_fec.pdf)** ([Zenodo DOI 10.5281/zenodo.25497474](https://doi.org/10.5281/zenodo.25497474), [Markdown](docs/papers/01_block_tower_storage_fec.md), [LaTeX](docs/papers/01_block_tower_storage_fec.tex)) — `38`-page block fountain, tower-FFT, and distributed storage erasure-coding technical whitepaper and open defensive publication (`INV-W1..W3`, `INV-C1..C3`, `INV-L1..L3`).
- **Acknowledgments:** Special thanks to **Jeff Reid** for the Augmented Self-Reciprocal RS (`ASR-RS`) `k > 10` outer generator and `2-Vec` paired-register LUT-sharing kernel architecture in `SHARED16_R6` / `FLAT64_R6`.
- **License:** Created by **Christopher A. Taylor** (`catid/lynx`), **BSD 3-Clause** ([`License.md`](License.md); Lean 4 proofs Apache-2.0).
