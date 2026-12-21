# <img src="docs/logo.svg" alt="Lynx logo" width="64" height="64" align="absmiddle">&nbsp; Lynx — Reed–Solomon Fault Tolerance with Up to 3×–7× Less Rebuild I/O

When **1 drive fails** in a standard `16+4` Reed–Solomon storage cluster, you have to read **16 full drives** over the network just to rebuild that 1 lost drive. **Lynx** reads **~6 drives (`5.95` drives — `2.69×` less disk and network traffic)** while keeping the **exact same 4-drive fault tolerance** and **exact same storage space**. On `10+6` clusters (6 parity drives), Lynx reads **`3.4–3.5` drives instead of `10`** when 1 drive fails (**`65%–66%` less I/O**) and **`6.0` drives instead of `10`** on typical paired 2-drive failures (**`40%` less I/O**; `6.33` drives mean across all `120` `Shared16` pairs).

### Is This Just Splitting Drives into Smaller Reed–Solomon Groups?

**No.** Splitting a `16+4` stripe into smaller local RS groups weakens fault tolerance (certain 4-drive failures permanently lose data). Instead, Lynx slices each shard into `16` `4 KiB`-aligned chunks, mixes pairs of chunks across drives with a reversible 2-byte step, and runs Reed–Solomon across each slice. Every drive still protects every other drive — **any** `4` drives in `16+4` (or **any** `6` in `10+6`) can fail at once with zero data loss — yet rebuilding 1 drive only needs ~1/3 of each surviving drive in **`<= 2` sequential `4 KiB`-aligned reads per drive**.

---

![Lynx storage cluster FEC animation: local Group 1 fast repair with Group 2 idle, plus global parity G1 and G2 rescuing double failures](docs/charts/lynx_cluster_demo.gif)

## How Many Drives Are Read?

All rows below keep **exact Reed–Solomon fault tolerance** (100% of failure patterns up to the parity count recover cleanly, with zero extra storage overhead):

| Cluster | Simultaneous Failures | Standard RS Reads | Lynx Reads (`1 MiB` Shards) | I/O Saved vs. RS |
| :--- | :--- | :---: | :---: | :---: |
| **`16+4`** *(any 4 losses)* | **1 drive down** | `16` drives | **`5.95` drives** (`<= 2` reads/drive) | **`2.69×` less (`-63%`)** |
| **`16+4`** *(any 4 losses)* | **2, 3, or 4 drives down** | `16` drives | **`16` drives** | Same as RS *(any 2–4 lost drives)* |
| **`10+6`** *(any 6 losses)* | **1 drive down** | `10` drives | **`3.4–3.5` drives** (`859–896` `4K` sectors)\* | **`2.86×–2.98×` less (`-65%..-66%`)** |
| **`10+6`** *(any 6 losses)* | **2 drives down** | `10` drives | **`6.0` drives** (`1,536–1,544` `4K` sectors)† | **`1.66×` less (`-40%`)**† |
| **`10+6`** *(any 6 losses)* | **3 to 6 drives down** | `10` drives | **`10` drives** (`2,560` `4K` sectors) | Same as RS *(any 3–6 lost drives)* |

*\*On `10+6`, `SHARED16_R6` reads `3.50` drives (`896` sectors, `-65%`) for both data and parity 1-drive rebuilds; `FLAT64_R6` reads `3.36` drives (`859` sectors, `-66%`) for data rebuilds at higher CPU speed and `10` drives for a single parity drive.*  
*†For `10+6` 2-drive failures (`1 MiB`), `SHARED16_R6` reads `6.0` drives (`1,536` sectors, `-40%`) on `48/120` paired erasures (e.g. `{0,1}`), `6.125` drives (`1,568` sectors) on `64/120` cross-pair erasures, and `10.0` drives (`2,560` sectors) on `8/120` same-partner erasures (all-pair mean `6.33` drives); `FLAT64_R6` reads `6.03` drives (`1,544` sectors, `-40%`) on distinct-group pairs `{0,1}` and falls back to full-component decode on same-group pairs (e.g. `{0,6}`).*

**Tiny `4 KiB` objects:** Lynx also offers optional **Local Repair (`LRC`)** modes (`(12,2,2)`, `(16,2,4)`, `(32,4,4)`) for `1`-piece neighbor reads (`2×–4×` less I/O) down to `4 KiB` shards, trading a small fraction of worst-case multi-drive failure combinations for local parity groups.

---

## Which Mode Should I Pick?

| Cluster & Goal | Lynx Mode | Stripes | 1-Drive Rebuild I/O | Fault Tolerance |
| :--- | :--- | :---: | :---: | :--- |
| **6-parity, fastest CPU & network** | `LYNX_PROFILE_FLAT64_R6` | `6+6..24+6` | **`-66%..-69%`** data (`-40%..-44%` 2L) | Survives **any 6** losses |
| **6-parity, low parity-drive I/O too** | `LYNX_PROFILE_SHARED16_R6` | `6+6..18+6` | **`-64%..-69%`** data & parity (`-40%` `10+6` paired 2L) | Survives **any 6** losses |
| **4-parity (`10+4`, `16+4`, `20+4`)** | `LYNX_CLAY_SHARED16` | `6+4..20+4` | **`2.11×–2.76×` less** (`<= 2` reads/drive) | Survives **any 4** losses |
| **Wide archive (`1.25×` storage)** | `LYNX_PROFILE_TRANSPOSE_FLAT_T16` | `64+16` | **`7.37×` less** (`8.69` vs. `64` drives, `1` read) | Survives **any 16** losses |
| **Tiny `4 KiB+` objects / local groups** | `LYNX_LRC_MR_SUMRANK` / `LRC_CAUCHY_OPT` | `(12,2,2)..(32,4,4)` | **`2.0×–4.0×` less** (`1` read/drive) | Local group + global parities |

---

## Speed & Network Impact (`10+6` vs. Intel ISA-L & Cheetah RS)

Measured on an idle **AMD Ryzen Threadripper 9980X** (`AVX-512+GFNI`, `GCC 13.3 -O3`, cold DRAM `> 4 ×` L3 cache, `1 MiB` shards, `0` Lynx hot-path allocations; verified CSVs in [`results/lynx_10plus6_shootout_9980x_r6.csv`](results/lynx_10plus6_shootout_9980x_r6.csv) and [`results/lynx_10plus6_8t_9980x_r6.csv`](results/lynx_10plus6_8t_9980x_r6.csv)):

![Lynx r = 6 10+6 Cold-DRAM Shootout](docs/charts/lynx_r6_shootout.png)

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

![Lynx r = 6 Pipelined Network Rebuild and Multi-Geometry Scaling](docs/charts/lynx_r6_network_and_multigeom.png)

Full `32 KiB–1 MiB`, `16+4`, `24+6` (`394.2 GB/s` `8T`), `64+16`, `LRC`, 512-bit ISA-L `Ceph-CLAY`/`LESS`/`Ceph-LRC`, and multi-ISA matrices live in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

---

## Production Safety & Platform Support

- **Zero hot-path allocations:** Caller-owned 64-byte-aligned workspaces behind a compact C11 API (`<lynx/lynx.h>`) and header-only C++20 wrapper (`<lynx/lynx.hpp>`), built without C++ exceptions or RTTI.
- **Silent corruption protection:** Optional hardware-accelerated `SHA-256` (`x86 SHA-NI` & `ARMv8 SHA2`) stripe and leaf checks reject bad helper reads before touching output buffers (`0` bytes modified on error), plus built-in corrupted-shard healing.
- **Bit-identical across x86-64 and ARM64:** Automatic runtime dispatch across `AVX-512+GFNI`, `AVX-512`, `AVX2+GFNI`, `AVX2`, `SSSE3`, `ARMv8.0-A NEON` (with optional `ARMv8.2 EOR3` acceleration), and portable `Scalar` — with strict per-file ISA isolation so one binary per architecture runs safely across CPU generations.

---

## Quick Start

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build --output-on-failure
```

```cpp
#include <lynx/lynx.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void chk(LynxResult rc) { if (rc != LYNX_SUCCESS) std::abort(); }

int main() {
    constexpr uint32_t k = 10, r = 6;
    constexpr size_t S = 65536; // 64 KiB per drive (4 KiB per slice)
    const lynx_config_t cfg = lynx::make_shared16_r6_config(k, S);

    lynx_info_t info{};
    chk(lynx::describe(&cfg, nullptr, info));
    lynx::Workspace plan_mem, scratch, sched_mem, ws;
    chk(plan_mem.allocate(info.plan_bytes));
    lynx::Plan plan;
    chk(lynx::create(plan, plan_mem.borrow(), &cfg));

    // 1. Encode 10 data drives -> 6 parity drives
    lynx_need_t need{};
    chk(lynx::requirements(plan, LYNX_OP_ENCODE, nullptr, nullptr, 1, k + r, need));
    chk(ws.allocate(need.workspace_bytes));
    std::vector<uint8_t> drives((k + r) * S, 0x5Au);
    lynx_ro_t data_in[k]{};
    lynx_rw_t par_out[r]{};
    for (uint32_t i = 0; i < k; ++i) data_in[i] = {drives.data() + i * S, S};
    for (uint32_t i = 0; i < r; ++i) par_out[i] = {drives.data() + (k + i) * S, S};
    chk(lynx::encode(plan, lynx::inputs(data_in), lynx::outputs(par_out), lynx::exec(ws.borrow())));

    // 2. Plan & rebuild failed drive 0 reading only 3.50 drives (-65% I/O)
    auto req = lynx::zero_init<lynx_repair_request_t>();
    req.objective = LYNX_MIN_BYTES;
    req.trust = LYNX_TRUST_INPUTS;
    req.unavailable.words[0] = req.wanted.words[0] = 1ULL << 0;

    size_t st_b = 0, sc_b = 0;
    chk(lynx::bound<lynx_plan_repair>(plan, req, nullptr, st_b, sc_b));
    chk(scratch.allocate(sc_b));
    chk(sched_mem.allocate(st_b));
    lynx::RepairPlan sched;
    chk(lynx::prepare<lynx_plan_repair>(sched, plan, req, nullptr, sched_mem.borrow(), scratch.borrow()));

    lynx_io_info_t io{};
    chk(lynx::io_plan_info(sched, io));
    std::vector<lynx_ro_t> slices(io.source_count);
    size_t bytes_read = 0;
    for (size_t s = 0; s < io.source_count; ++s) {
        slices[s] = {drives.data() + io.sources[s].node * S + io.sources[s].off, io.sources[s].len};
        bytes_read += io.sources[s].len;
    }

    chk(lynx::requirements(plan, LYNX_OP_REPAIR, &sched, nullptr, 1, io.source_count + 1, need));
    if (ws.size() < need.workspace_bytes) { ws.reset(); chk(ws.allocate(need.workspace_bytes)); }
    std::vector<uint8_t> rebuilt(S);
    lynx_rw_t rec[1] = {{rebuilt.data(), S}};
    chk(lynx::run(plan, sched, lynx::inputs(slices, {}, &io.binding_hash), lynx::outputs(rec), lynx::exec(ws.borrow())));
    if (std::memcmp(rebuilt.data(), drives.data(), S) != 0) std::abort();
    std::printf("Rebuilt drive 0 reading %.2f drives instead of %u\n", double(bytes_read) / double(S), k);
}
```

- **Bindings:** **Rust** ([`bindings/rust/`](bindings/rust/)), **Go** ([`bindings/go/`](bindings/go/)), and **Python** ([`bindings/python/`](bindings/python/)).
- **Math & Proofs:** 5-minute overview in **[math.md](math.md)**, full specs in **[math_details.md](math_details.md)** (`docs/math/`), and 19 Lean 4 theorems in **[proofs/transposed_parity_mds/](proofs/transposed_parity_mds/)**.
- **Whitepaper / Defensive Prior Art:** **[PDF](docs/papers/01_block_tower_storage_fec.pdf)** ([Zenodo DOI 10.5281/zenodo.25497474](https://doi.org/10.5281/zenodo.25497474), [Markdown](docs/papers/01_block_tower_storage_fec.md), [LaTeX](docs/papers/01_block_tower_storage_fec.tex)) — `38`-page block fountain, tower-FFT, and distributed storage erasure-coding technical whitepaper and open defensive publication (`INV-W1..W3`, `INV-C1..C3`, `INV-L1..L3`).
- **Acknowledgments:** Special thanks to **Correspondence with Jeff Reid** (`<jeffareid@jeffareid.net>`) for the Augmented Self-Reciprocal RS (`ASR-RS`) `k > 10` outer generator and `2-Vec` paired-register LUT-sharing kernel architecture in `SHARED16_R6` / `FLAT64_R6`.
- **License:** Created by **Christopher A. Taylor** (`catid/lynx`), **BSD 3-Clause** ([`License.md`](License.md); Lean 4 proofs Apache-2.0).
