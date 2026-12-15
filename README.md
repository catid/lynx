# Lynx

**Storage-native C11 & C++20 erasure coding that cuts `4 KiB` physical disk-repair reads by up to `7.37x` in `1–2` contiguous NVMe extents — with zero hot-path allocations and cryptographic silent bit-rot healing.**

Standard Reed-Solomon codes read $`K`$ full shards across the network just to heal a single failed drive (`16 MiB` for one `1 MiB` shard in `16+4`; `64 MiB` in `64+16`), while naive Minimum-Storage Regenerating (CLAY) codes shatter `4 KiB` physical SSD sectors into `64` scattered extents per drive and `20 MiB` workspaces. **Lynx** co-designs sub-packetized MSR, wide-stripe Transposed-Parity & Cyclic MDS, and Maximally Recoverable Locally Repairable Codes (LRC) around **`4 KiB` block alignment**, **7-ISA SIMD dispatch** (`AVX-512+GFNI`, `AVX-512`, `AVX2+GFNI`, `AVX2`, `SSSE3`, `ARM64 NEON`, `Scalar`), **caller-owned 64 B arenas (`0` heap/mmap calls)**, and **Verify-Then-Commit (VTC) `SHA-256` integrity**.

---

## Benchmarks at a Glance

Verified on an idle **AMD Ryzen Threadripper 9980X** (`1T` pinned core, `AVX-512+GFNI`, `20,944` verified summary cells across **all `29` Lynx Arena contenders** vs **Intel ISA-L**, **Cheetah-RS**, **Leopard 2**, **Ceph CLAY**, **CLAY-Ref**, and **LESS FAST'26**):

| Storage Regime | Lynx Contender (`1T`) | Verified Physical I/O & Throughput |
| :--- | :--- | :--- |
| **Object Storage MSR (`10+4`, `256 KiB` / `1 MiB`)** | **`Clay101 Shared16`** (`101`) | **`2.57x` `4 KiB` cut in `2` extents** (`3.08x` on `Clay100`); **`41.5 GB/s` warm / `18.0 GB/s` cold enc**; **`2.81x` faster 1-repair** than Intel ISA-L & **`2.3x–2.7x` faster `25G` NVMe rebuild** than RS |
| **Object Storage MSR (`16+4`, `256 KiB` / `1 MiB`)** | **`Clay101 Shared16`** & **`Clay100 Sector4K`** | **`2.69x` `4 KiB` cut in `2` extents** (vs Ceph CLAY `2.11x` / `0.84x` worst-target / `64` extents); **`19.2 GB/s` cold / `50.8 GB/s` warm enc** in **`152.6 KiB` RAM** (`21.9x` faster & `134x` leaner than Ceph CLAY) |
| **Wide-Stripe MDS (`64+16`, `256 KiB` / `1 MiB`)** | **`Cyc230 Flat-t16`** (`230`) & **`Cyc201/202`** | **`7.37x` `4 KiB` cut in `1` extent** (`19` Lean 4 theorems); **`8.48 GB/s` cold enc**, **`4.8x` faster 1-repair** & **`7.1x` faster `25G` NVMe rebuild** than RS (`7.3 KiB` RAM on `DFT-g3/g4`) |
| **Cluster LRC (`(12,2,2)` .. `(64,8,8)`, `1 MiB`)** | **`18` LRC Contenders** (`300..309`, `1001..1009`) | **`1.69x–7.11x` `4 KiB` cut in `1` extent**; up to **`26.5 GB/s` cold (`63.4 GB/s` warm) enc**, **`7.32 GB/s` cold 1-repair**, **`0.60–0.89 ms` `100G` Gen5 NVMe rebuild**, and optimal $`b_P = r + 1`$ `4K` small writes |
| **Silent Bit-Rot & Forgery Gate (Axis 7)** | **All `29` Contenders** | **`100%` corruption/forgery detection**, **`0%` clean false positives**, **`0%` `4K` overread blind spot**, **`0 B` mutated output** on rejected digests |

| MDS / CLAY `4 KiB` Physical Cut & Extents | Wide `64+16` & LRC `4 KiB` Repair Cut |
| :---: | :---: |
| ![Axis 1 MDS and CLAY 4 KiB Cut and Extents](docs/charts/01_axis1_mds_clay_4k_cut_and_extents.png) | ![Axis 1 Wide Cyclic and LRC 4 KiB Repair Cut](docs/charts/02_axis1_wide_cyclic_and_lrc_4k_pareto.png) |

![Axis 2 Single-Node Repair vs Multi-Failure Decode CPU Goodput](docs/charts/03_axis2_repair_and_multidecode_goodput.png)

![Lynx Complete 29-Contender Multi-Axis Decision Matrix](docs/charts/08_lynx_29_contender_decision_matrix.png)

Full 8-chart suite (`25G`/`100G` NVMe rebuild latency, `4 KiB` small-write fanout $`b_P`$, encode vs memory Pareto, VTC latency, and 6-ISA scaling) plus regimes where scalar RS (`Cheetah-RS`, `Intel ISA-L`, `Leopard 2`) leads raw encode/multi-decode: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** · **[docs/benchmark_tables.md](docs/benchmark_tables.md)**.

---

## Architectural Highlights & The 29-Contender Arena

- **`4 KiB`-Native Physical I/O & Extent Coalescing:** Explicit read/write range planners (`lynx_io_coalescer`) account for `4 KiB` physical block rounding, sector overread, and contiguous NVMe extent counts rather than idealized subpacket math.
- **All `29` Arena Contenders Preserved Alive (`5` Clay + `6` Cyclic + `18` LRC):** Alongside the `13` persistent `v1.0` Tier-A profiles in [`include/lynx/lynx.h`](include/lynx/lynx.h) (`100`, `101`, `201`, `202`, `211`–`213`, `230`, `300`, `301`, `305`, `308`, `309`), Lynx benchmarks `9` side-by-side LRC Arena Challengers (`1001`–`1009`: Artin-Schreier `AS_PACK4_LW/RF`, Kummer `FROB16_ONDEMAND` & `5B/8B` `ORBIT_SORTED`, `D32/A32` & `D64/A64` Transposed LRC, and `SCALAR_64_8_8`) without prematurely freezing `LYNX_AUTO` or `311`–`319` wire IDs.
- **Zero Hidden Allocations & Strict Per-TU ISA Isolation:** Fixed-width, zero-padding C11 ABI (`47` exported symbols, `38` `-Wpadded`-clean records across LP64/LLP64/ILP32/ARMv7/AArch64) and `noexcept` C++20 wrappers ([`include/lynx/lynx.hpp`](include/lynx/lynx.hpp)), audited by [`tests/audit_isa.py`](tests/audit_isa.py) for `0` baseline SIMD leaks, `0` `.text` COMDAT/weak/static-ctor emissions, and `0` hot-path `malloc`/`mmap`/`sbrk` calls (23-symbol `-Wl,--wrap` proof).
- **Machine-Checked Lean 4 Formalization:** [`proofs/transposed_parity_mds/`](proofs/transposed_parity_mds/README.md) contains the complete `19`-theorem Lean `v4.35.0-rc2` + Mathlib formalization of Transposed-Parity MDS array codes (`Flat T16`, `Flat T8`, `Rack T8`), verified across Lean, `nanoda`, and `con-ron` and published on orphan branch [`palomar/transposed-parity-mds`](https://github.com/catid/lynx/tree/palomar/transposed-parity-mds).

Mathematical overview & full profile equations: **[math.md](math.md)** · **[math_details.md](math_details.md)**.

---

## Persistent `v1.0` Tier-A Profile Registry & LRC Arena Challengers

| Family | Profile / Variant ID | Constant / Arena Symbol | Geometry & Role |
| :--- | :---: | :--- | :--- |
| **1 (`CLAY`)** | `100` (`layouts 4, 6`) | `LYNX_PROFILE_CLAY_STANDARD` | Coupled-layer Clay MSR (`10+4`, `16+4`; `HELPER_MINIMAX` & `4 KiB` `SECTOR_AWARE`) |
| **1 (`CLAY`)** | `101` (`layout 7`) | `LYNX_CLAY_SHARED16` | 16-subpacket shared coupled-layer MSR (`2.57x–2.69x` `4K` cut in `<= 2` extents, `152.6 KiB` RAM) |
| **2 (`WIDE`)** | `201`, `202` (`layout 5`) | `LYNX_PROFILE_CYCLIC_DFT_G3 / G4` | Odd-Abelian grouped cyclic MDS (`64+16`, $`\alpha = 225 / 3375`$, `1–2` extents, `7.3 KiB` RAM) |
| **2 (`WIDE`)** | `211`, `212`, `213` | `LYNX_PROFILE_CYCLIC_F2_255 / 257 / 4369` | Pure-XOR cyclotomic binary ring MDS over $`\mathbb{F}_2[x]/(x^p - 1)`$ (`64+16`) |
| **2 (`WIDE`)** | `230` | `LYNX_PROFILE_TRANSPOSE_FLAT_T16` | Lean-4-proved flat 16-plane transposed-parity MDS (`64+16`, **`7.37x` `4K` cut in `1` extent**) |
| **3 (`LRC`)** | `300`, `301` | `LYNX_LRC_MR_SUMRANK / CAUCHY_OPT_DIST` | Maximally recoverable Sum-Rank & 1-byte $`d = r + 2`$ Cauchy LRC (`(12,2,2)`, `(16,2,4)`, `(32,4,4)`) |
| **3 (`LRC`)** | `305`, `308`, `309` | `LYNX_PROFILE_LRC_1BYTE_H3 / H4_ORBIT / SHIFT4` | Certified 1-byte $`\mathbb{F}_{2^8}`$ exact PMDS/MR (`(16,2,3)` $`h=3`$; `(16,2,4)` $`\alpha=1`$ & $`\alpha=4`$ $`10S`$-pair) |
| **3 (`ARENA`)** | `1001`–`1009` | `LRC_VAR_ARENA_*` ([`lrc_arena.hpp`](src/profiles/lrc/lrc_arena.hpp)) | Unfrozen LRC challengers (`AS_PACK4_LW/RF`, `FROB16_ONDEMAND/ORBIT`, `D32/A32`, `D64/A64`, `SCALAR_64_8_8`) |

---

## Building, Auditing & Benchmarking

```bash
# Release build & unit/KAT test suite
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# Per-TU SIMD isolation, scalar purity & 47-symbol dynamic ABI audit (x86-64 ELF)
python3 -B tests/audit_isa.py --self-test
python3 -B tests/audit_isa.py --build-dir build --hooks-off --require-shared --check-linked-elfs

# AddressSanitizer + UndefinedBehaviorSanitizer verification
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DLYNX_ENABLE_SANITIZERS=ON
cmake --build build-asan -j && ctest --test-dir build-asan --output-on-failure

# Verify all 20,944 benchmark summary cells & regenerate all 8 300-DPI charts + Markdown tables
python3 -B scripts/plot_benchmarks.py --self-test
python3 -B scripts/plot_benchmarks.py --results-dir results --require-all-29
```

---

## Documentation

- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** & **[docs/benchmark_tables.md](docs/benchmark_tables.md)** — Full 8-chart Multi-Axis Arena analysis and verified summary tables across all 29 Lynx contenders and 6 external competitor families.
- **[math.md](math.md)** & **[math_details.md](math_details.md)** — 5-minute mathematical overview, full profile constructions, `4 KiB` cut & overwrite fanout equations, and VTC soundness.
- **[bench/README.md](bench/README.md)** & **[bench/competitors.lock](bench/competitors.lock)** — Process-isolated competitor adapters, 23-symbol zero-malloc audit harness, and reproducible quiet-host runner.
- **[proofs/transposed_parity_mds/](proofs/transposed_parity_mds/README.md)** — 19-theorem Lean 4 + Mathlib formalization of Transposed-Parity MDS array codes.

## License

Lynx library source code is licensed under the 3-Clause BSD License — see **[License.md](License.md)**. The Lean 4 formalization under **[proofs/transposed_parity_mds/](proofs/transposed_parity_mds/README.md)** is licensed under Apache-2.0 per Palomar Registry requirements — see **[proofs/transposed_parity_mds/LICENSE](proofs/transposed_parity_mds/LICENSE)**.
