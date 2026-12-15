# Lynx — Multi-Axis Storage Benchmark Arena (`29` Contenders vs `6` External Baselines)

> **Navigation:** [Overview](../README.md) · [Verified Summary Tables](benchmark_tables.md) · [Math in 5 Minutes](../math.md) · [Full Mathematical Details](../math_details.md) · [Benchmark Harness & Lockfile](../bench/README.md) · [Lean 4 Proofs](../proofs/transposed_parity_mds/README.md)

Lynx evaluates storage erasure codes across **five orthogonal systems axes** — physical `4 KiB` disk-sector repair I/O and extent fragmentation (Axis 1), CPU repair goodput and pipelined `25G`/`100G` NVMe rebuild walltime (Axis 2), `4 KiB` aligned small-write parity amplification (Axis 4), systematic encode goodput, live memory, and zero-hot-allocation proofs (Axis 5), and cryptographic Verify-Then-Commit (VTC) silent bit-rot healing (Axis 7).

Because no single algebraic code dominates every corner of the `(repair I/O, extent count, small-write fanout, multi-loss CPU, live memory)` space, Lynx intentionally keeps **all `29` `(geometry, variant)` Arena contenders alive side-by-side** (`5` Clay MSR + `6` Wide Cyclic/Transposed MDS + `18` LRC across `13` persistent `v1.0` Tier-A profile IDs and `9` side-by-side `1001..1009` LRC Arena Challengers) without prematurely locking `LYNX_AUTO` or `311..319` wire defaults.

### Contents

- [Methodology & Fail-Closed Verification Gates](#methodology--fail-closed-verification-gates)
- [Complete 29-Contender Multi-Axis Decision Matrix](#complete-29-contender-multi-axis-decision-matrix)
- [Axis 1 — Logical Cut vs `4 KiB` Physical Cut & Coalesced Extents](#axis-1--logical-cut-vs-4-kib-physical-cut--coalesced-extents)
- [Axis 2 — 1-Node Repair, Multi-Decode CPU Goodput & `25G`/`100G` NVMe Rebuild](#axis-2--1-node-repair-multi-decode-cpu-goodput--25g100g-nvme-rebuild)
- [Axis 4 — `4 KiB` Aligned Small-Write Overwrite Amplification](#axis-4--4-kib-aligned-small-write-overwrite-amplification)
- [Axis 5 — Systematic Encode Throughput, Live Memory & Zero-Hot-Alloc Gate](#axis-5--systematic-encode-throughput-live-memory--zero-hot-alloc-gate)
- [Axis 7 — Authenticated VTC Integrity & 6-ISA Vector Scaling](#axis-7--authenticated-vtc-integrity--6-isa-vector-scaling)
- [Where External Scalar RS Libraries Are Faster & When to Pick Each Profile](#where-external-scalar-rs-libraries-are-faster--when-to-pick-each-profile)
- [Reproducing Benchmarks & Regenerating Charts](#reproducing-benchmarks--regenerating-charts)

---

## Methodology & Fail-Closed Verification Gates

All `20,944` verified summary rows (`197` Axis 1, `16,286` Axis 2, `168` Axis 4, `1,659` Axis 5, `2,634` Axis 7) were captured on an idle **AMD Ryzen Threadripper 9980X** (`AVX-512+GFNI`, pinned single-core `1T` CPU execution, `GCC 13.3 -O3 -DNDEBUG`, PGO OFF) against pinned upstream competitors from [`bench/competitors.lock`](../bench/competitors.lock):

- **External Competitors Measured:** **Intel ISA-L** (`isal_cauchy_gf256`, `ISAL_AUTO`), **Cheetah-RS** (`cheetah_auto` Direct `GF(2^8)` & Pruned LCH-FFT `GF(2^8)`, `AVX512_GFNI`), **Leopard 2** (`leopard2_auto`, FFT-RS), **Ceph CLAY** (`ceph_clay_is_repair_msb`, `ceph_clay_full_decode`), **CLAY-Ref** (`clay_linear_lsb`, `clay_balanced_c4_c5`), and **LESS FAST'26** (`less_5group_incidence_gf256`).
- **Separate Cold-DRAM vs Warm-L3 Regimes:** Large-working-set runs rotate through a cold DRAM ring exceeding $`4 \times \mathrm{LLC}`$ (`[C]` / `cold`), while L3-resident cells are explicitly labeled `[W]` / `warm` — never silently conflated.
- **Strict Fail-Closed Gates Enforced by [`scripts/plot_benchmarks.py`](../scripts/plot_benchmarks.py):**
  1. `provenance_manifest.json` SHA-256 verification and `contaminated == false` (`<= 5%` external CPU noise) on every execution.
  2. `100%` Known-Answer Test (`kat_pass_count == kat_total_count > 0`) bit-exactness on every `[MEASURED]` Axis 2 and Axis 5 row.
  3. **23-symbol `-Wl,--wrap` Zero-Hot-Alloc Proof:** `hot_path_alloc_max == 0` and `hot_path_mmap_sbrk_max == 0` across **100%** of Lynx encode/decode/repair executions.
  4. **Cryptographic VTC Zero-Mutation Gate:** `detected_frac == 1.0000` on corrupted/forged trials (`0.0000` false-positive rate on clean `auth_stripe_verify`), `blind_spot_frac_of_read == 0.0000`, and `max_rejected_mutated_bytes == 0`.

---

## Complete 29-Contender Multi-Axis Decision Matrix

![Lynx Complete 29-Contender Multi-Axis Decision Matrix](charts/08_lynx_29_contender_decision_matrix.png)

Every cell above reports verified `S = 1 MiB` (`AVX512_GFNI`, `cold_dram` CPU / `io_geometry` disk) measurements across all `29` Arena contenders (`5` Clay + `6` Cyclic + `18` LRC). Full numeric tables across `256 KiB` and `1 MiB` live in **[benchmark_tables.md](benchmark_tables.md)**.

---

## Axis 1 — Logical Cut vs `4 KiB` Physical Cut & Coalesced Extents

![Axis 1 MDS and CLAY Physical 4 KiB Cut and Extents](charts/01_axis1_mds_clay_4k_cut_and_extents.png)

![Axis 1 Wide Cyclic 64+16 and LRC 4 KiB Repair Cut](charts/02_axis1_wide_cyclic_and_lrc_4k_pareto.png)

### Key Axis 1 Findings

1. **`Clay101 Shared16` Solves CLAY's `4 KiB` Sector & Extent Fragmentation Cliff (`10+4`, `16+4`):**
   - Standard $`\alpha = 1024`$ CLAY (`ceph_clay_is_repair_msb`, `clay_linear_lsb`) promises a `3.37x` logical cut on `16+4`, but `4 KiB` sector rounding drops its mean physical cut to `2.11x`, degrades worst-target parity repair to **`0.84x` (worse than reading $`K`$ full RS shards!)**, and fragments helper disk reads into up to **`64` disjoint extents per drive**.
   - Lynx `lynx_clay100_sector_aware` (`layout = 4`) lifts `16+4` physical `4 KiB` cut to **`2.41x` (`2.34x` worst-target)** at `S = 1 MiB` (`1.87x` at `256 KiB`).
   - Lynx **`lynx_clay101_shared16`** ($`\alpha = 16`$, `layout = 7`) delivers **`2.69x` physical `4 KiB` cut (`2.56x` worst-target) on `16+4`** and **`2.57x` (`2.50x` worst-target) on `10+4`** in **at most `2` contiguous extents per helper** all the way down to `S = 64 KiB` — outperforming Ceph CLAY (`2.11x`, `64` extents), CLAY-Ref Balanced (`2.13x`, `64` extents), LESS FAST'26 (`2.29x`, `1` extent), and scalar RS (`1.00x`).
2. **Wide-Stripe `64+16` Transposed-Parity MDS Achieves `7.37x` `4 KiB` Cut in `1` Extent:**
   - **`lynx_cyc230_flat_t16`** (Profile `230`, Lean-4-proved `Flat T16`) reads only `8.6875 S` vs `64 S` for Reed-Solomon (**`7.37x` physical `4 KiB` cut on every node, `1` extent per helper**) from `S = 256 KiB` to `4 MiB`, while **`lynx_cyc201_dft_g3`** (`2.17x` cut, `1` extent) and **`lynx_cyc202_dft_g4`** (`2.67x` cut, `2` extents; `2.78x` planner model at `13.8 MB`) operate in just **`7.3 KiB` of live memory**.
3. **All `18` LRC Contenders Read Exactly `1` Contiguous Extent per Helper (`1.69x` to `7.11x` Cut):**
   - Data-local LRCs deliver `1.78x` (`(12,2,2)`), `1.75x` (`(16,2,3)`), `1.69x–1.83x` (`(16,2,4)`), `2.99x–3.08x` (`(32,4,4)`), and `4.71x` (`(64,8,8)`) mean `4 KiB` cuts.
   - All-symbol challengers eliminate the $`1.00\times`$ global-parity rebuild bottleneck completely, lifting **worst-target** `4 KiB` cut to **`2.00x`** on `(16,2,4)` (`lrc1002_as_pack4_rf`), **`3.56x`** on `(32,4,4)` (`lrc1006_a32_transpose`), and **`7.11x`** on `(64,8,8)` (`lrc1008_a64_transpose`).

---

## Axis 2 — 1-Node Repair, Multi-Decode CPU Goodput & `25G`/`100G` NVMe Rebuild

![Axis 2 Single-Node Repair vs Multi-Failure Decode CPU Goodput](charts/03_axis2_repair_and_multidecode_goodput.png)

![Axis 2 25G and 100G NVMe Pipelined Rebuild Walltime](charts/04_axis2_nvme_25g_100g_rebuild_walltime.png)

### Apples-to-Apples Head-to-Head (`1T` Pinned Core, Same Geometry & Cache Regime)

| Geometry & Shard `S` | Regime | Lynx Leader | External Competitors | Lynx Advantage |
| :--- | :---: | :--- | :--- | :--- |
| **`10+4` (`256 KiB`)** | `warm` | `Clay101 Shared16`: **`13.95 GB/s`** 1-repair (`41.54 GB/s` enc) | Intel ISA-L: `4.96 GB/s` 1-repair (`28.87 GB/s` enc); Ceph/CLAY-Ref: `0.31 GB/s` | **`2.81x` faster 1-repair** & **`1.44x` faster encode** vs ISA-L (`45x` vs Ceph CLAY) |
| **`10+4` (`256 KiB`)** | `cold` | `Clay101 Shared16`: **`4.64 GB/s`** 1-repair (**`0.41 ms`** `25G` pipe; `0.35 ms` `Clay100`) | Cheetah-RS Direct: `2.66 GB/s` 1-repair (`0.96 ms` `25G` pipe) | **`1.74x` faster cold CPU repair** & **`2.34x–2.74x` faster `25G` NVMe rebuild** |
| **`16+4` (`256 KiB`)** | `warm` | `Clay101 Shared16`: **`9.79 GB/s`** 1-repair (`50.78 GB/s` enc) | Intel ISA-L: `5.29 GB/s` 1-repair (`57.58 GB/s` enc); LESS FAST'26: `0.15 GB/s` | **`1.85x` faster 1-repair** vs ISA-L (`65x` faster vs LESS FAST'26) |
| **`16+4` (`1 MiB`)** | `cold` | `Clay101 Shared16`: **`3.51 GB/s`** 1-repair, **`4.99 GB/s`** multi-dec (`1.85 ms` `25G` on `Clay100`) | Cheetah-RS Direct: `1.53 GB/s` 1-repair (`5.98 ms` `25G`); Ceph CLAY: `0.23 GB/s` (`4.88 ms`) | **`2.29x` faster cold 1-repair** vs Cheetah-RS & **`2.51x–3.23x` faster `25G` rebuild** |
| **`64+16` (`256 KiB`)** | `cold` | `Cyc230 Flat-t16`: **`1.92 GB/s`** 1-repair (**`0.84 ms`** `25G` pipe; `1.99 GB/s` at `1 MiB`) | Cheetah-RS LCH: `0.40 GB/s` 1-repair (`5.95 ms` `25G`); ISA-L (`64 KiB` warm): `1.87 GB/s` | **`4.80x` faster cold 1-repair** & **`7.08x` faster `25G` NVMe rebuild** vs RS |
| **`(12,2,2)` .. `(64,8,8)` (`1 MiB`)** | `cold` | `LRC300..309` & `1001..1009`: **`5.25–7.32 GB/s`** 1-repair, up to **`7.51 GB/s`** multi-dec | `25G` pipe **`2.27–3.01 ms`**, `100G` pipe **`0.60–0.79 ms`** even on 80-node `(64,8,8)` | Sub-millisecond `100G` Gen5 NVMe single-shard rebuild up to `80` drives |

---

## Axis 4 — `4 KiB` Aligned Small-Write Overwrite Amplification

![Axis 4 Small-Write Overwrite Parity Amplification](charts/05_axis4_small_write_overwrite_fanout.png)

Sub-packetized codes can amplify small random `4 KiB` overwrites if one `4 KiB` data write couples across many parity sectors ($`b_P`$). Measuring exact `4 KiB` sector fanout across `S = 4 KiB .. 4 MiB` exposes the key Arena trade-offs:

- **Clay `16+4` (`S = 256 KiB / 1 MiB`):** Standard `lynx_clay100_minimax` writes `63 / 27` parity sectors per `4 KiB` update, whereas **`lynx_clay100_sector_aware`** cuts fanout to **`7 / 9` sectors** (`3.0x–9.0x` reduction!) and **`lynx_clay101_shared16`** holds fanout flat at **`7` parity sectors (`1.75x` per parity node)** across `64 KiB .. 4 MiB` (`4` sectors = `1.00x` MDS-optimal at `S = 4 KiB`).
- **Wide `64+16` (`S = 1 MiB`):** Binary cyclotomic rings fan out across `991–4,096` parity sectors, whereas **`lynx_cyc202_dft_g4`** writes only **`48` sectors (`3.00x`)** and **`lynx_cyc230_flat_t16`** writes only **`31` sectors (`1.94x` across `16` parity drives)** while preserving its `7.37x` repair cut.
- **LRC (`S = 4 KiB .. 4 MiB`):** All data-local LRC profiles (`300`, `301`, `305`, `308`, `309`, `1001`, `1003`–`1005`, `1007`, `1009`) achieve exact optimal $`b_P = r + 1`$ (`3` sectors on `(12,2,2)`, `4` on `(16,2,3)`, `5` on `(16,2,4)` & `(32,4,4)`, `9` on `(64,8,8)`). Note that `(16,2,4)` `lrc1002_as_pack4_rf` trades $`b_P = 9`$ vs $`5`$ in exchange for its `2.00x` worst-target global-parity repair cut — illustrating why both `1001` and `1002` remain active in the Arena.

---

## Axis 5 — Systematic Encode Throughput, Live Memory & Zero-Hot-Alloc Gate

![Axis 5 Systematic Encode Goodput and Peak Live Memory](charts/06_axis5_encode_goodput_and_memory.png)

Every Lynx contender executes with **`0` hot-path heap (`malloc`/`new`) and `0` OS VM (`mmap`/`sbrk`) allocations** verified via 23-symbol link-time wrapping:

- **LRC Systematic Encode (`1T` Pinned Core, `AVX512_GFNI`):** Reaches **`26.52 GB/s` cold DRAM (`63.42 GB/s` warm L3)** on `(12,2,2)` (`lrc301_cauchy_opt_dist`), **`25.51 GB/s` cold** on `(16,2,3)` (`lrc305`), **`24.23 GB/s` cold** on `(16,2,4)` (`lrc301`), **`22.35 GB/s` cold** on `(32,4,4)` (`lrc300` / `lrc1003` in `1,049 KiB`), and **`13.84 GB/s` cold** on 80-node `(64,8,8)` (`lrc1009` in `2,073 KiB`).
- **Clay MSR Systematic Encode (`1T`, `AVX512_GFNI`):** `lynx_clay101_shared16` sustains **`19.23 GB/s` cold DRAM on `16+4` (`1 MiB`)** and **`50.78 GB/s` warm L3 (`256 KiB`)** in **`152.6 KiB` live memory** — **`21.9x` faster** and **`134x` leaner in RAM** than Ceph CLAY (`0.88 GB/s`, `20,480 KiB`), and matching Leopard 2 (`19.56 GB/s` cold, `8,192.5 KiB`) while cutting `4 KiB` repair reads by `2.69x`.
- **Wide `64+16` Systematic Encode (`1T`, `AVX512_GFNI`):** `lynx_cyc230_flat_t16` reaches **`8.48 GB/s` cold DRAM** (`390.3 KiB` live memory) and `lynx_cyc201_dft_g3` reaches **`7.89 GB/s` cold DRAM** (`14.10 GB/s` warm L3 at `64 KiB`) in **`7.3 KiB` live memory**.

---

## Axis 7 — Authenticated VTC Integrity & 6-ISA Vector Scaling

![Axis 7 VTC Cryptographic Integrity and 6-ISA Vector Scaling](charts/07_axis7_vtc_integrity_and_6isa_scaling.png)

### Axis 7A — Cryptographic Verify-Then-Commit (VTC) Bit-Rot Healing

Across all `2,634` Axis 7 trials (`auth_pmds_e1_vtc`, `bdd_e1_auth_vtc`, `p308_e1_auth_vtc`, `vtc_erasure_s1_auth`, `auth_stripe_verify`, `vtc_forged_digest_reject`, `auth_digest_forged_reject`), Lynx achieved **`100%` corruption & forgery detection (`1.0000`)**, **`0%` clean-stripe false positives (`0.0000`)**, **`0%` physical overread blind spot (`0.0000`)**, and **`0` mutated caller bytes on rejected forgeries**:

- **Clay `10+4` & `16+4` (`S = 1 MiB`):** Authenticated single-erasure VTC heal completes in **`23.27 ms` (`10+4`)** and **`37.15 ms` (`16+4`)** on `Clay101 Shared16` (`23.05 ms` / `36.85 ms` forged-digest rejection).
- **LRC (`S = 1 MiB`):** Bounded-distance & PMDS VTC bit-rot healing completes in **`36.65 ms`** on `(12,2,2)` (`lrc301`), **`51.49 ms`** on `(16,2,4)` (`lrc309`), and **`38.13–38.39 ms`** clean-stripe verification on `(16,2,4)` `lrc1001`/`1002` (`75.51–79.22 ms` on 40-node `(32,4,4)` and `155.85–162.29 ms` on 80-node `(64,8,8)`). Notice on the log-scale Axis 7A chart why benchmarking forged-digest worst cases matters: `(16,2,4)` `lrc308_h4_orbit_1b` heals genuine 1-disk bit-rot in `86.85 ms`, whereas adversarial forged-digest exhaustion takes `3,715.31 ms` vs `51.77–52.27 ms` on `lrc301`/`lrc309`.

### Axis 5C — Forced 6-ISA Vector Scaling (`S = 1 MiB`, Cold DRAM, `1T` Encode `GB/s`)

| Geometry | Contender | `SCALAR` | `SSSE3` | `AVX2` | `AVX2_GFNI` | `AVX512` | `AVX512_GFNI` | SIMD Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `10+4` | `lynx_clay101_shared16` | 1.00 | 5.65 | 9.04 | 10.51 | 14.00 | **18.03** | **18.1x** |
| `16+4` | `lynx_clay101_shared16` | 1.07 | 6.31 | 10.78 | 11.82 | 18.76 | **19.23** | **17.9x** |
| `16+4` | `lynx_clay100_sector_aware` | 1.11 | 3.64 | 5.16 | 5.80 | 6.24 | **10.26** | **9.3x** |
| `64+16` | `lynx_cyc201_dft_g3` | 0.34 | 1.77 | 3.08 | 4.83 | 5.65 | **7.89** | **23.0x** |
| `64+16` | `lynx_cyc230_flat_t16` | 0.72 | 3.40 | 5.52 | 6.57 | 7.44 | **8.48** | **11.8x** |
| `(12,2,2)` | `lrc300_mr_sumrank` | 2.89 | 11.64 | 18.54 | 23.82 | 25.50 | **26.40** | **9.1x** |
| `(16,2,4)` | `lrc301_cauchy_opt_dist` | 1.85 | 7.98 | 14.53 | 19.72 | 20.78 | **24.23** | **13.1x** |
| `(16,2,4)` | `lrc309_h4_shift4_a4` | 1.76 | 7.73 | 14.12 | 19.11 | 20.19 | **23.18** | **13.2x** |
| `(32,4,4)` | `lrc1003_frob16_ondemand` | 0.84 | 4.08 | 8.56 | 12.65 | 13.10 | **22.31** | **26.6x** |
| `(32,4,4)` | `lrc1005_d32_transpose` | 1.51 | 4.54 | 6.53 | 11.48 | 11.40 | **16.21** | **10.7x** |
| `(64,8,8)` | `lrc1009_scalar_64_8_8` | 0.76 | 3.43 | 5.58 | 9.39 | 9.79 | **13.84** | **18.3x** |

---

## Where External Scalar RS Libraries Are Faster & When to Pick Each Profile

1. **Where Scalar RS (`Intel ISA-L`, `Cheetah-RS`, `Leopard 2`) Leads:**
   - Because scalar $`\alpha = 1`$ Reed-Solomon codes avoid subpacket coupling and extension-field transposes, **`Cheetah-RS`** (`22.94–27.01 GB/s` cold DRAM on `10+4..20+4`, `21.68 GB/s` cold on `64+16` LCH) and **`Intel ISA-L`** (`57.58 GB/s` warm L3 on `16+4 256 KiB`, `19.36 GB/s` warm on `64+16 64 KiB`) achieve higher raw single-core **encode** goodput and minimal `b_P = R` small-write fanout than sub-packetized MSR/Array MDS codes, and **`Cheetah-RS` / `Leopard 2`** lead worst-case $`R`$-simultaneous-failure **multi-decode** on wide `64+16` stripes (where Lynx `64+16` cyclic/transposed multi-decode is currently `0.27–0.40 GB/s`). Choose scalar RS (such as [`Cheetah-RS`](https://github.com/catid/cheetah)) when write ingest or simultaneous 16-drive catastrophe speed outweighs single-drive rebuild network/NVMe traffic.
2. **When Lynx Wins Decisively (Degraded Reads & Disk Rebuild Walltime — 99%+ of Storage Repairs):**
   - **Medium MDS (`10+4`, `16+4`):** `lynx_clay101_shared16` (`2.57x–2.69x` `4 KiB` cut, `2` extents, `18–19 GB/s` cold / `41–51 GB/s` warm encode, `b_P = 7`, `152.6 KiB` RAM) or `lynx_clay100_minimax` / `sector_aware` when maximum `3.08x` (`10+4`) cut at `S >= 1 MiB` is paramount.
   - **Wide MDS (`64+16`, exact 16-failure tolerance):** `lynx_cyc230_flat_t16` (`7.37x` `4 KiB` cut, `1` extent, `8.48 GB/s` cold encode, `b_P = 31`, `7.1x` faster `25G` rebuild than RS) or `lynx_cyc201_dft_g3` / `lynx_cyc202_dft_g4` when tiny `7.3 KiB` memory footprint is required.
   - **Cluster / Rack LRC (`(12,2,2)` .. `(64,8,8)`):** `lrc300`/`lrc301`/`lrc305`/`lrc309` for `23–26.5 GB/s` cold encode + $`b_P = r + 1`$; `lrc1003_frob16_ondemand` for zero-LUT `(32,4,4)` MR; `lrc1002`/`lrc1006`/`lrc1008` when uniform worst-target global-parity repair cut (`2.00x`, `3.56x`, `7.11x`) is required.

---

## Reproducing Benchmarks & Regenerating Charts

```bash
# 1. Fast (< 0.05s) pure-Python schema, KAT, zero-alloc, and VTC gate self-test
python3 -B scripts/plot_benchmarks.py --self-test

# 2. Verify all 5 summary CSVs + provenance_manifest.json and regenerate all 8 PNG charts & tables
python3 -B -W error::UserWarning scripts/plot_benchmarks.py \
  --results-dir results \
  --lockfile bench/competitors.lock \
  --require-all-29 \
  --out-charts docs/charts \
  --out-tables docs/benchmark_tables.md
```
