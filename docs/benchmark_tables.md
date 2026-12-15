# Lynx Verified Multi-Axis Benchmark Summary Tables

- **Verified Rows Loaded:** Axis 1 = `197`, Axis 2 = `16286`, Axis 4 = `168`, Axis 5 = `1659`, Axis 7 = `2634`
- **Lynx Contenders Present:** `29` `(geometry, variant)` contenders (target headline ISA: `AVX512_GFNI`, cache selector: `auto`)
- **Verified Competitor Families Present:** `ceph_clay`, `cheetah_rs_ec`, `clay_ref`, `isal_rs`, `leopard2`, `less_fast26`
- **Excluded `UNSUPPORTED` Cells:** `cheetah_rs_ec:cheetah_auto` (1), `isal_rs:isal_cauchy_gf256` (1), `leopard2:leopard2_auto` (1), `lynx:lynx_clay100_minimax` (1), `lynx:lynx_clay100_sector_aware` (1), `lynx:lynx_cyc202_dft_g4` (2), `lynx:lynx_cyc213_f2_4369` (2)
- **Verified-Only Gates:** `100%` KAT pass on all `[MEASURED]` Axis 2 & Axis 5 rows; `0` hot-path `malloc`/`mmap`/`sbrk` bytes across all Lynx Axis 5 rows; `100%` corruption/forgery detection, `0%` blind-spot overread, and `0 B` mutated output on Axis 7.

## Axis 1 — Logical Cut vs `4 KiB` Physical Cut & Coalesced Extents

Ratios report single-node repair cut relative to reading `K` full shards (`> 1.0x` means fewer `4 KiB` disk sectors read than Reed-Solomon; higher is better).

| Geometry | Shard `S` | Codec / Contender | Evidence | `4 KiB` Cut (Req) | `4 KiB` Cut (Worst) | Logical Cut | Extents (p50 / max) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `6+3` | `256 KiB` | `ceph_clay_is_repair_msb` (Ceph CLAY (repair) [REF]) | `[MEASURED]` | **1.90x** | 1.60x | 2.25x | `3` / `9` |
| `6+3` | `256 KiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `6+3` | `256 KiB` | `clay_linear_lsb` (CLAY-Ref (LSB) [REF]) | `[MEASURED]` | **1.90x** | 1.60x | 2.25x | `3` / `9` |
| `10+4` | `256 KiB` | `lynx_clay100_minimax` (Clay100 Minimax) | `[MEASURED]` | **2.08x** | 1.98x | 3.08x | `10` / `10` |
| `10+4` | `1 MiB` | `lynx_clay100_minimax` (Clay100 Minimax) | `[MEASURED]` | **3.08x** | 3.08x | 3.08x | `11` / `11` |
| `10+4` | `256 KiB` | `lynx_clay101_shared16` (Clay101 Shared16) | `[MEASURED]` | **2.57x** | 2.50x | 2.57x | `2` / `2` |
| `10+4` | `1 MiB` | `lynx_clay101_shared16` (Clay101 Shared16) | `[MEASURED]` | **2.57x** | 2.50x | 2.57x | `2` / `2` |
| `10+4` | `256 KiB` | `ceph_clay_full_decode` (Ceph CLAY (full) [REF]) | `[MEASURED]` | **0.77x** | 0.77x | 0.77x | `1` / `1` |
| `10+4` | `256 KiB` | `ceph_clay_is_repair_msb` (Ceph CLAY (repair) [REF]) | `[MEASURED]` | **1.66x** | 0.77x | 3.08x | `1` / `16` |
| `10+4` | `256 KiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `10+4` | `256 KiB` | `clay_balanced_c4_c5` (CLAY-Ref (Bal) [REF]) | `[MEASURED]` | **1.76x** | 1.64x | 3.08x | `13` / `17` |
| `10+4` | `256 KiB` | `clay_linear_lsb` (CLAY-Ref (LSB) [REF]) | `[MEASURED]` | **1.66x** | 0.77x | 3.08x | `1` / `16` |
| `10+4` | `256 KiB` | `leopard2_auto_data_only` (Leopard 2 (AUTO)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `12+4` | `256 KiB` | `ceph_clay_full_decode` (Ceph CLAY (full) [REF]) | `[MEASURED]` | **0.80x** | 0.80x | 0.80x | `1` / `1` |
| `12+4` | `256 KiB` | `ceph_clay_is_repair_msb` (Ceph CLAY (repair) [REF]) | `[MEASURED]` | **1.83x** | 0.80x | 3.20x | `2` / `16` |
| `12+4` | `256 KiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `12+4` | `256 KiB` | `clay_balanced_c4_c5` (CLAY-Ref (Bal) [REF]) | `[MEASURED]` | **1.85x** | 1.71x | 3.20x | `13` / `17` |
| `12+4` | `256 KiB` | `clay_linear_lsb` (CLAY-Ref (LSB) [REF]) | `[MEASURED]` | **1.83x** | 0.80x | 3.20x | `2` / `16` |
| `12+4` | `256 KiB` | `leopard2_auto_data_only` (Leopard 2 (AUTO)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `16+4` | `256 KiB` | `lynx_clay100_minimax` (Clay100 Minimax) | `[MEASURED]` | **1.19x** | 1.13x | 3.37x | `13` / `14` |
| `16+4` | `1 MiB` | `lynx_clay100_minimax` (Clay100 Minimax) | `[MEASURED]` | **2.21x** | 2.18x | 3.37x | `40` / `41` |
| `16+4` | `256 KiB` | `lynx_clay100_sector_aware` (Clay100 Sector4K) | `[MEASURED]` | **1.87x** | 1.68x | 3.37x | `8` / `16` |
| `16+4` | `1 MiB` | `lynx_clay100_sector_aware` (Clay100 Sector4K) | `[MEASURED]` | **2.41x** | 2.34x | 3.37x | `24` / `46` |
| `16+4` | `256 KiB` | `lynx_clay101_shared16` (Clay101 Shared16) | `[MEASURED]` | **2.69x** | 2.56x | 2.69x | `2` / `2` |
| `16+4` | `1 MiB` | `lynx_clay101_shared16` (Clay101 Shared16) | `[MEASURED]` | **2.69x** | 2.56x | 2.69x | `2` / `2` |
| `16+4` | `1 MiB` | `ceph_clay_full_decode` (Ceph CLAY (full) [REF]) | `[MEASURED]` | **0.84x** | 0.84x | 0.84x | `1` / `1` |
| `16+4` | `1 MiB` | `ceph_clay_is_repair_msb` (Ceph CLAY (repair) [REF]) | `[MEASURED]` | **2.11x** | 0.84x | 3.37x | `4` / `64` |
| `16+4` | `1 MiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `16+4` | `1 MiB` | `clay_balanced_c4_c5` (CLAY-Ref (Bal) [REF]) | `[MEASURED]` | **2.13x** | 1.83x | 3.37x | `44` / `64` |
| `16+4` | `1 MiB` | `clay_linear_lsb` (CLAY-Ref (LSB) [REF]) | `[MEASURED]` | **2.11x** | 0.84x | 3.37x | `4` / `64` |
| `16+4` | `1 MiB` | `leopard2_auto_data_only` (Leopard 2 (AUTO)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `16+4` | `256 KiB` | `less_5group_incidence_gf256` (LESS FAST'26 [REF]) | `[MEASURED]` | **2.29x** | 2.29x | 2.29x | `1` / `1` |
| `20+4` | `1 MiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `20+4` | `1 MiB` | `leopard2_auto_data_only` (Leopard 2 (AUTO)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `20+4` | `256 KiB` | `less_5group_incidence_gf256` (LESS FAST'26 [REF]) | `[MEASURED]` | **2.32x** | 2.29x | 2.32x | `1` / `1` |
| `64+16` | `256 KiB` | `lynx_cyc201_dft_g3` (Cyc201 DFT-g3) | `[MEASURED]` | **2.06x** | 2.04x | 2.10x | `1` / `1` |
| `64+16` | `1 MiB` | `lynx_cyc201_dft_g3` (Cyc201 DFT-g3) | `[MEASURED]` | **2.17x** | 2.15x | 2.18x | `1` / `1` |
| `64+16` | `256 KiB` | `lynx_cyc202_dft_g4` (Cyc202 DFT-g4) | `[MEASURED]` | **1.62x** | 1.57x | 1.69x | `2` / `2` |
| `64+16` | `1 MiB` | `lynx_cyc202_dft_g4` (Cyc202 DFT-g4) | `[MEASURED]` | **2.67x** | 2.66x | 2.70x | `2` / `2` |
| `64+16` | `256 KiB` | `lynx_cyc211_f2_255` (Cyc211 F2-255) | `[MEASURED]` | **1.02x** | 1.01x | 1.06x | `8` / `8` |
| `64+16` | `1 MiB` | `lynx_cyc211_f2_255` (Cyc211 F2-255) | `[MEASURED]` | **1.06x** | 1.05x | 1.06x | `8` / `8` |
| `64+16` | `256 KiB` | `lynx_cyc212_f2_257` (Cyc212 F2-257) | `[MEASURED]` | **0.81x** | 0.81x | 1.08x | `3` / `3` |
| `64+16` | `1 MiB` | `lynx_cyc212_f2_257` (Cyc212 F2-257) | `[MEASURED]` | **1.08x** | 1.08x | 1.08x | `65` / `65` |
| `64+16` | `256 KiB` | `lynx_cyc213_f2_4369` (Cyc213 F2-4369) | `[MEASURED]` | **0.81x** | 0.81x | 1.08x | `1` / `1` |
| `64+16` | `1 MiB` | `lynx_cyc213_f2_4369` (Cyc213 F2-4369) | `[MEASURED]` | **0.81x** | 0.81x | 1.08x | `1` / `1` |
| `64+16` | `256 KiB` | `lynx_cyc230_flat_t16` (Cyc230 Flat-t16) | `[MEASURED]` | **7.37x** | 7.37x | 7.37x | `1` / `1` |
| `64+16` | `1 MiB` | `lynx_cyc230_flat_t16` (Cyc230 Flat-t16) | `[MEASURED]` | **7.37x** | 7.37x | 7.37x | `1` / `1` |
| `64+16` | `13500 KiB` | `lynx_io_planner_model` (Lynx DFT-g4 [MODEL]) | `[MODEL]` | **2.78x** | 2.78x | 2.78x | `2` / `2` |
| `64+16` | `256 KiB` | `cheetah_auto_Regime1_LCH_GF256` (Cheetah-RS (LCH)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `64+16` | `256 KiB` | `leopard2_auto_data_only` (Leopard 2 (AUTO)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `(12,2,2)` | `256 KiB` | `lrc300_mr_sumrank` (LRC300 MR-SR) | `[MEASURED]` | **1.78x** | 1.00x | 1.78x | `1` / `1` |
| `(12,2,2)` | `1 MiB` | `lrc300_mr_sumrank` (LRC300 MR-SR) | `[MEASURED]` | **1.78x** | 1.00x | 1.78x | `1` / `1` |
| `(12,2,2)` | `256 KiB` | `lrc301_cauchy_opt_dist` (LRC301 Cauchy) | `[MEASURED]` | **1.78x** | 1.00x | 1.78x | `1` / `1` |
| `(12,2,2)` | `1 MiB` | `lrc301_cauchy_opt_dist` (LRC301 Cauchy) | `[MEASURED]` | **1.78x** | 1.00x | 1.78x | `1` / `1` |
| `(16,2,3)` | `256 KiB` | `lrc305_h3_certified` (LRC305 h3-Cert) | `[MEASURED]` | **1.75x** | 1.00x | 1.75x | `1` / `1` |
| `(16,2,3)` | `1 MiB` | `lrc305_h3_certified` (LRC305 h3-Cert) | `[MEASURED]` | **1.75x** | 1.00x | 1.75x | `1` / `1` |
| `(16,2,4)` | `256 KiB` | `lrc300_mr_sumrank` (LRC300 MR-SR) | `[MEASURED]` | **1.69x** | 1.00x | 1.69x | `1` / `1` |
| `(16,2,4)` | `1 MiB` | `lrc300_mr_sumrank` (LRC300 MR-SR) | `[MEASURED]` | **1.69x** | 1.00x | 1.69x | `1` / `1` |
| `(16,2,4)` | `256 KiB` | `lrc301_cauchy_opt_dist` (LRC301 Cauchy) | `[MEASURED]` | **1.69x** | 1.00x | 1.69x | `1` / `1` |
| `(16,2,4)` | `1 MiB` | `lrc301_cauchy_opt_dist` (LRC301 Cauchy) | `[MEASURED]` | **1.69x** | 1.00x | 1.69x | `1` / `1` |
| `(16,2,4)` | `256 KiB` | `lrc308_h4_orbit_1b` (LRC308 Orbit-1B) | `[MEASURED]` | **1.69x** | 1.00x | 1.69x | `1` / `1` |
| `(16,2,4)` | `1 MiB` | `lrc308_h4_orbit_1b` (LRC308 Orbit-1B) | `[MEASURED]` | **1.69x** | 1.00x | 1.69x | `1` / `1` |
| `(16,2,4)` | `256 KiB` | `lrc309_h4_shift4_a4` (LRC309 Shift4) | `[MEASURED]` | **1.69x** | 1.00x | 1.69x | `1` / `1` |
| `(16,2,4)` | `1 MiB` | `lrc309_h4_shift4_a4` (LRC309 Shift4) | `[MEASURED]` | **1.69x** | 1.00x | 1.69x | `1` / `1` |
| `(16,2,4)` | `256 KiB` | `lrc1001_as_pack4_lw` (LRC1001 AS-LW) | `[MEASURED]` | **1.83x** | 1.00x | 1.83x | `1` / `1` |
| `(16,2,4)` | `1 MiB` | `lrc1001_as_pack4_lw` (LRC1001 AS-LW) | `[MEASURED]` | **1.83x** | 1.00x | 1.83x | `1` / `1` |
| `(16,2,4)` | `256 KiB` | `lrc1002_as_pack4_rf` (LRC1002 AS-RF) | `[MEASURED]` | **2.26x** | 2.00x | 2.26x | `1` / `1` |
| `(16,2,4)` | `1 MiB` | `lrc1002_as_pack4_rf` (LRC1002 AS-RF) | `[MEASURED]` | **2.26x** | 2.00x | 2.26x | `1` / `1` |
| `(32,4,4)` | `256 KiB` | `lrc300_mr_sumrank` (LRC300 MR-SR) | `[MEASURED]` | **3.08x** | 1.00x | 3.08x | `1` / `1` |
| `(32,4,4)` | `1 MiB` | `lrc300_mr_sumrank` (LRC300 MR-SR) | `[MEASURED]` | **3.08x** | 1.00x | 3.08x | `1` / `1` |
| `(32,4,4)` | `256 KiB` | `lrc1003_frob16_ondemand` (LRC1003 Frob-OD) | `[MEASURED]` | **2.99x** | 0.91x | 2.99x | `1` / `1` |
| `(32,4,4)` | `1 MiB` | `lrc1003_frob16_ondemand` (LRC1003 Frob-OD) | `[MEASURED]` | **2.99x** | 0.91x | 2.99x | `1` / `1` |
| `(32,4,4)` | `256 KiB` | `lrc1004_frob16_orbit_5b` (LRC1004 Frob-5B) | `[MEASURED]` | **2.99x** | 0.91x | 2.99x | `1` / `1` |
| `(32,4,4)` | `1 MiB` | `lrc1004_frob16_orbit_5b` (LRC1004 Frob-5B) | `[MEASURED]` | **2.99x** | 0.91x | 2.99x | `1` / `1` |
| `(32,4,4)` | `256 KiB` | `lrc1004_frob16_orbit_8b` (LRC1004 Frob-8B) | `[MEASURED]` | **2.99x** | 0.91x | 2.99x | `1` / `1` |
| `(32,4,4)` | `1 MiB` | `lrc1004_frob16_orbit_8b` (LRC1004 Frob-8B) | `[MEASURED]` | **2.99x** | 0.91x | 2.99x | `1` / `1` |
| `(32,4,4)` | `256 KiB` | `lrc1005_d32_transpose` (LRC1005 D32-Tr) | `[MEASURED]` | **3.08x** | 1.00x | 3.08x | `1` / `1` |
| `(32,4,4)` | `1 MiB` | `lrc1005_d32_transpose` (LRC1005 D32-Tr) | `[MEASURED]` | **3.08x** | 1.00x | 3.08x | `1` / `1` |
| `(32,4,4)` | `256 KiB` | `lrc1006_a32_transpose` (LRC1006 A32-Tr) | `[MEASURED]` | **3.56x** | 3.56x | 3.56x | `1` / `1` |
| `(32,4,4)` | `1 MiB` | `lrc1006_a32_transpose` (LRC1006 A32-Tr) | `[MEASURED]` | **3.56x** | 3.56x | 3.56x | `1` / `1` |
| `(64,8,8)` | `256 KiB` | `lrc1007_d64_transpose` (LRC1007 D64-Tr) | `[MEASURED]` | **4.71x** | 1.00x | 4.71x | `1` / `1` |
| `(64,8,8)` | `1 MiB` | `lrc1007_d64_transpose` (LRC1007 D64-Tr) | `[MEASURED]` | **4.71x** | 1.00x | 4.71x | `1` / `1` |
| `(64,8,8)` | `256 KiB` | `lrc1008_a64_transpose` (LRC1008 A64-Tr) | `[MEASURED]` | **7.11x** | 7.11x | 7.11x | `1` / `1` |
| `(64,8,8)` | `1 MiB` | `lrc1008_a64_transpose` (LRC1008 A64-Tr) | `[MEASURED]` | **7.11x** | 7.11x | 7.11x | `1` / `1` |
| `(64,8,8)` | `256 KiB` | `lrc1009_scalar_64_8_8` (LRC1009 Scalar64) | `[MEASURED]` | **4.71x** | 1.00x | 4.71x | `1` / `1` |
| `(64,8,8)` | `1 MiB` | `lrc1009_scalar_64_8_8` (LRC1009 Scalar64) | `[MEASURED]` | **4.71x** | 1.00x | 4.71x | `1` / `1` |

## Axes 2, 4 & 5 — Encode, Repair, Pipelined Rebuild, Overwrite & Live Memory

Throughput is single-thread target goodput in `GB/s` (higher is better); `25G` / `100G` NVMe pipelined rebuild walltime is in `ms` (lower is better); overwrite fanout `b_P` counts `4 KiB` parity sectors written per `4 KiB` data update (lower is better).

| Geometry | Shard `S` | Contender / Competitor | ISA (Regime) | Encode (`GB/s`) | 1-Node Repair (`GB/s`) | Multi-Decode (`GB/s`) | `25G` Pipe (`ms`) | `100G` Pipe (`ms`) | `4K` Fanout `b_P` | Live Mem (`KiB`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `8+2` | `256 KiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `AVX512_GFNI` (cold) | 27.25 | 3.63 | — | 0.77 | — | — | 0.6 |
| `8+2` | `64 KiB` | `isal_cauchy_gf256` (Intel ISA-L (Cauchy)) | `ISAL_AUTO` (warm) | 52.83 | 17.36 | — | — | — | — | 0.5 |
| `6+3` | `256 KiB` | `ceph_clay_is_repair_msb` (Ceph CLAY (repair) [REF]) | `SCALAR_REF` (warm) | 1.24 | 0.54 | — | 0.55 | — | — | 2308.5 |
| `6+3` | `256 KiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `AVX512_GFNI` (cold) | 23.21 | 5.02 | — | 0.59 | — | — | 13.1 |
| `6+3` | `256 KiB` | `clay_linear_lsb` (CLAY-Ref (LSB) [REF]) | `SCALAR_REF` (warm) | 1.39 | 0.55 | — | 0.55 | — | — | 2308.5 |
| `10+4` | `1 MiB` | `lynx_clay100_minimax` (Clay100 Minimax) | `AVX512_GFNI` (cold) | 12.08 | 4.95 | 5.93 | 1.26 | 0.35 | 14.0 | 518.6 |
| `10+4` | `1 MiB` | `lynx_clay101_shared16` (Clay101 Shared16) | `AVX512_GFNI` (cold) | 18.03 | 5.36 | 7.51 | 1.55 | 0.43 | 7.0 | 152.6 |
| `10+4` | `256 KiB` | `ceph_clay_full_decode` (Ceph CLAY (full) [REF]) | `SCALAR_REF` (warm) | 0.98 | 0.13 | — | 2.13 | — | — | 3584.0 |
| `10+4` | `256 KiB` | `ceph_clay_is_repair_msb` (Ceph CLAY (repair) [REF]) | `SCALAR_REF` (warm) | 0.81 | 0.31 | — | 0.92 | — | — | 3584.0 |
| `10+4` | `256 KiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `AVX512_GFNI` (cold) | 22.94 | 2.66 | — | 0.96 | — | — | 17.2 |
| `10+4` | `256 KiB` | `clay_balanced_c4_c5` (CLAY-Ref (Bal) [REF]) | `SCALAR_REF` (warm) | 0.88 | 0.31 | — | 0.94 | — | — | 3584.0 |
| `10+4` | `256 KiB` | `clay_linear_lsb` (CLAY-Ref (LSB) [REF]) | `SCALAR_REF` (warm) | 0.81 | 0.31 | — | 0.92 | — | — | 3584.0 |
| `10+4` | `256 KiB` | `isal_cauchy_gf256` (Intel ISA-L (Cauchy)) | `ISAL_AUTO` (warm) | 28.87 | 4.96 | — | — | — | — | 1.2 |
| `10+4` | `256 KiB` | `leopard2_auto_data_only` (Leopard 2 (AUTO)) | `AVX2` (cold) | 23.11 | — | — | — | — | — | 2048.4 |
| `12+4` | `256 KiB` | `ceph_clay_full_decode` (Ceph CLAY (full) [REF]) | `SCALAR_REF` (warm) | 1.31 | 0.14 | — | 2.14 | — | — | 4096.0 |
| `12+4` | `256 KiB` | `ceph_clay_is_repair_msb` (Ceph CLAY (repair) [REF]) | `SCALAR_REF` (warm) | 1.10 | 0.30 | — | 0.94 | — | — | 4096.0 |
| `12+4` | `256 KiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `AVX512_GFNI` (cold) | 24.54 | 2.40 | — | 1.14 | — | — | 17.2 |
| `12+4` | `256 KiB` | `clay_balanced_c4_c5` (CLAY-Ref (Bal) [REF]) | `SCALAR_REF` (warm) | 1.16 | 0.30 | — | 0.97 | — | — | 4096.0 |
| `12+4` | `256 KiB` | `clay_linear_lsb` (CLAY-Ref (LSB) [REF]) | `SCALAR_REF` (warm) | 1.33 | 0.30 | — | 0.94 | — | — | 4096.0 |
| `12+4` | `256 KiB` | `leopard2_auto_data_only` (Leopard 2 (AUTO)) | `AVX2` (cold) | 19.43 | — | — | — | — | — | 2048.4 |
| `16+4` | `1 MiB` | `lynx_clay100_minimax` (Clay100 Minimax) | `AVX512_GFNI` (cold) | 10.56 | 3.23 | 2.95 | 1.85 | 0.52 | 27.0 | 1027.6 |
| `16+4` | `1 MiB` | `lynx_clay100_sector_aware` (Clay100 Sector4K) | `AVX512_GFNI` (cold) | 10.26 | 3.15 | 2.81 | 1.86 | 0.51 | 9.0 | 1027.6 |
| `16+4` | `1 MiB` | `lynx_clay101_shared16` (Clay101 Shared16) | `AVX512_GFNI` (cold) | 19.23 | 3.51 | 4.99 | 2.38 | 0.65 | 7.0 | 152.6 |
| `16+4` | `1 MiB` | `ceph_clay_full_decode` (Ceph CLAY (full) [REF]) | `SCALAR_REF` (warm) | 1.10 | 0.08 | — | 14.39 | — | — | 20480.0 |
| `16+4` | `1 MiB` | `ceph_clay_is_repair_msb` (Ceph CLAY (repair) [REF]) | `SCALAR_REF` (warm) | 0.88 | 0.23 | — | 4.88 | — | — | 20480.0 |
| `16+4` | `1 MiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `AVX512_GFNI` (cold) | 27.01 | 1.53 | — | 5.98 | — | — | 17.2 |
| `16+4` | `1 MiB` | `clay_balanced_c4_c5` (CLAY-Ref (Bal) [REF]) | `SCALAR_REF` (warm) | 0.86 | 0.22 | — | 5.18 | — | — | 20480.0 |
| `16+4` | `1 MiB` | `clay_linear_lsb` (CLAY-Ref (LSB) [REF]) | `SCALAR_REF` (warm) | 0.95 | 0.21 | — | 5.34 | — | — | 20480.0 |
| `16+4` | `256 KiB` | `isal_cauchy_gf256` (Intel ISA-L (Cauchy)) | `ISAL_AUTO` (warm) | 57.58 | 5.29 | — | — | — | — | 2.0 |
| `16+4` | `1 MiB` | `leopard2_auto_data_only` (Leopard 2 (AUTO)) | `AVX2` (cold) | 19.56 | — | — | — | — | — | 8192.5 |
| `16+4` | `256 KiB` | `less_5group_incidence_gf256` (LESS FAST'26 [REF]) | `SCALAR_REF` (warm) | 0.71 | 0.15 | — | — | — | — | 5120.0 |
| `20+4` | `1 MiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `AVX512_GFNI` (cold) | 26.94 | 1.35 | — | 7.45 | — | — | 17.5 |
| `20+4` | `1 MiB` | `leopard2_auto_data_only` (Leopard 2 (AUTO)) | `AVX2` (cold) | 19.99 | — | — | — | — | — | 8192.6 |
| `20+4` | `256 KiB` | `less_5group_incidence_gf256` (LESS FAST'26 [REF]) | `SCALAR_REF` (warm) | 0.70 | 0.13 | — | — | — | — | 6144.0 |
| `64+16` | `1 MiB` | `lynx_cyc201_dft_g3` (Cyc201 DFT-g3) | `AVX512_GFNI` (cold) | 7.89 | 0.62 | 0.27 | 11.08 | 2.95 | 288.0 | 7.3 |
| `64+16` | `1 MiB` | `lynx_cyc202_dft_g4` (Cyc202 DFT-g4) | `AVX512_GFNI` (cold) | 4.99 | 0.64 | 0.30 | 8.92 | 2.41 | 48.0 | 7.3 |
| `64+16` | `1 MiB` | `lynx_cyc211_f2_255` (Cyc211 F2-255) | `AVX512_GFNI` (cold) | 1.90 | 0.36 | 0.13 | 22.18 | 5.84 | 991.0 | 570.9 |
| `64+16` | `1 MiB` | `lynx_cyc212_f2_257` (Cyc212 F2-257) | `AVX512_GFNI` (cold) | 0.75 | 0.50 | 0.13 | 22.04 | 5.77 | 2053.0 | 615.0 |
| `64+16` | `1 MiB` | `lynx_cyc213_f2_4369` (Cyc213 F2-4369) | `AVX512_GFNI` (cold) | 0.65 | 0.26 | 0.07 | 22.31 | 6.04 | 4096.0 | 4947.6 |
| `64+16` | `1 MiB` | `lynx_cyc230_flat_t16` (Cyc230 Flat-t16) | `AVX512_GFNI` (cold) | 8.48 | 1.99 | 0.40 | 3.30 | 0.90 | 31.0 | 390.3 |
| `64+16` | `256 KiB` | `cheetah_auto_Regime1_LCH_GF256` (Cheetah-RS (LCH)) | `AVX512_GFNI` (cold) | 21.68 | 0.40 | — | 5.95 | — | — | 129.5 |
| `64+16` | `64 KiB` | `isal_cauchy_gf256` (Intel ISA-L (Cauchy)) | `ISAL_AUTO` (warm) | 19.36 | 1.87 | — | — | — | — | 32.0 |
| `64+16` | `256 KiB` | `leopard2_auto_data_only` (Leopard 2 (AUTO)) | `AVX2` (cold) | 12.59 | — | — | — | — | — | 8194.0 |
| `(12,2,2)` | `1 MiB` | `lrc300_mr_sumrank` (LRC300 MR-SR) | `AVX512_GFNI` (cold) | 26.40 | 7.32 | 7.51 | 2.27 | 0.60 | 3.0 | 1049.2 |
| `(12,2,2)` | `1 MiB` | `lrc301_cauchy_opt_dist` (LRC301 Cauchy) | `AVX512_GFNI` (cold) | 26.52 | 7.28 | 7.23 | 2.27 | 0.60 | 3.0 | 1049.2 |
| `(16,2,3)` | `1 MiB` | `lrc305_h3_certified` (LRC305 h3-Cert) | `AVX512_GFNI` (cold) | 25.51 | 5.48 | 5.56 | 3.00 | 0.79 | 4.0 | 1049.2 |
| `(16,2,4)` | `1 MiB` | `lrc300_mr_sumrank` (LRC300 MR-SR) | `AVX512_GFNI` (cold) | 21.18 | 5.53 | 4.78 | 3.00 | 0.79 | 5.0 | 1049.2 |
| `(16,2,4)` | `1 MiB` | `lrc301_cauchy_opt_dist` (LRC301 Cauchy) | `AVX512_GFNI` (cold) | 24.23 | 5.49 | 6.79 | 3.00 | 0.79 | 5.0 | 1049.2 |
| `(16,2,4)` | `1 MiB` | `lrc308_h4_orbit_1b` (LRC308 Orbit-1B) | `AVX512_GFNI` (cold) | 24.04 | 5.45 | 6.77 | 3.00 | 0.79 | 5.0 | 20505.2 |
| `(16,2,4)` | `1 MiB` | `lrc309_h4_shift4_a4` (LRC309 Shift4) | `AVX512_GFNI` (cold) | 23.18 | 5.40 | 6.23 | 3.00 | 0.79 | 5.0 | 13337.2 |
| `(16,2,4)` | `1 MiB` | `lrc1001_as_pack4_lw` (LRC1001 AS-LW) | `AVX512_GFNI` (cold) | 20.33 | 2.99 | 6.53 | 2.66 | 0.72 | 5.0 | 5657.2 |
| `(16,2,4)` | `1 MiB` | `lrc1002_as_pack4_rf` (LRC1002 AS-RF) | `AVX512_GFNI` (cold) | 16.22 | 3.09 | 4.99 | 2.66 | 0.72 | 9.0 | 1049.2 |
| `(32,4,4)` | `1 MiB` | `lrc300_mr_sumrank` (LRC300 MR-SR) | `AVX512_GFNI` (cold) | 22.35 | 5.43 | 2.49 | 3.00 | 0.79 | 5.0 | 1049.2 |
| `(32,4,4)` | `1 MiB` | `lrc1003_frob16_ondemand` (LRC1003 Frob-OD) | `AVX512_GFNI` (cold) | 22.31 | 5.49 | 2.72 | 3.00 | 0.79 | 5.0 | 1049.2 |
| `(32,4,4)` | `1 MiB` | `lrc1004_frob16_orbit_5b` (LRC1004 Frob-5B) | `AVX512_GFNI` (cold) | 22.23 | 5.37 | 2.60 | 3.00 | 0.79 | 5.0 | 10151.0 |
| `(32,4,4)` | `1 MiB` | `lrc1004_frob16_orbit_8b` (LRC1004 Frob-8B) | `AVX512_GFNI` (cold) | 21.73 | 5.49 | 2.71 | 3.00 | 0.79 | 5.0 | 10888.9 |
| `(32,4,4)` | `1 MiB` | `lrc1005_d32_transpose` (LRC1005 D32-Tr) | `AVX512_GFNI` (cold) | 16.21 | 5.54 | 3.11 | 3.00 | 0.79 | 5.0 | 5401.2 |
| `(32,4,4)` | `1 MiB` | `lrc1006_a32_transpose` (LRC1006 A32-Tr) | `AVX512_GFNI` (cold) | 14.25 | 4.68 | 3.02 | 3.37 | 0.89 | 5.0 | 5401.2 |
| `(64,8,8)` | `1 MiB` | `lrc1007_d64_transpose` (LRC1007 D64-Tr) | `AVX512_GFNI` (cold) | 11.21 | 5.25 | 1.41 | 3.01 | 0.79 | 9.0 | 8857.2 |
| `(64,8,8)` | `1 MiB` | `lrc1008_a64_transpose` (LRC1008 A64-Tr) | `AVX512_GFNI` (cold) | 10.31 | 4.49 | 1.31 | 3.37 | 0.89 | 9.0 | 8857.2 |
| `(64,8,8)` | `1 MiB` | `lrc1009_scalar_64_8_8` (LRC1009 Scalar64) | `AVX512_GFNI` (cold) | 13.84 | 5.42 | 1.90 | 3.00 | 0.79 | 9.0 | 2073.2 |

## Axis 7 — Silent Bit-Rot Healing, Stripe Verification & Forged-Digest Rejection

Every row below passed the fail-closed Axis 7 integrity gate: `detected_frac = 1.0000` on corrupted/forged stripes (`0.0000` false-positive rate on clean `auth_stripe_verify`), `blind_spot_frac_of_read = 0.0000`, and `max_rejected_mutated_bytes = 0`.

| Geometry | Shard `S` | Contender | Operation | ISA (Regime) | Median Latency (`ms`) | Detected | Blind Spot | Mutated Bytes |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `10+4` | `1 MiB` | `lynx_clay100_minimax` | `vtc_erasure_s1_auth` | `AVX512_GFNI` (cold) | 23.54 | `1.0000` | `0.0000` | `0` |
| `10+4` | `1 MiB` | `lynx_clay100_minimax` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 23.20 | `1.0000` | `0.0000` | `0` |
| `10+4` | `1 MiB` | `lynx_clay101_shared16` | `vtc_erasure_s1_auth` | `AVX512_GFNI` (cold) | 23.27 | `1.0000` | `0.0000` | `0` |
| `10+4` | `1 MiB` | `lynx_clay101_shared16` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 23.05 | `1.0000` | `0.0000` | `0` |
| `16+4` | `1 MiB` | `lynx_clay100_minimax` | `vtc_erasure_s1_auth` | `AVX512_GFNI` (cold) | 37.65 | `1.0000` | `0.0000` | `0` |
| `16+4` | `1 MiB` | `lynx_clay100_minimax` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 37.09 | `1.0000` | `0.0000` | `0` |
| `16+4` | `1 MiB` | `lynx_clay100_sector_aware` | `vtc_erasure_s1_auth` | `AVX512_GFNI` (cold) | 37.50 | `1.0000` | `0.0000` | `0` |
| `16+4` | `1 MiB` | `lynx_clay100_sector_aware` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 37.09 | `1.0000` | `0.0000` | `0` |
| `16+4` | `1 MiB` | `lynx_clay101_shared16` | `vtc_erasure_s1_auth` | `AVX512_GFNI` (cold) | 37.15 | `1.0000` | `0.0000` | `0` |
| `16+4` | `1 MiB` | `lynx_clay101_shared16` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 36.85 | `1.0000` | `0.0000` | `0` |
| `64+16` | `1 MiB` | `lynx_cyc201_dft_g3` | `bdd_e1_auth_vtc` | `AVX512_GFNI` (cold) | 225.23 | `1.0000` | `0.0000` | `0` |
| `64+16` | `1 MiB` | `lynx_cyc201_dft_g3` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 229.79 | `1.0000` | `0.0000` | `0` |
| `64+16` | `1 MiB` | `lynx_cyc202_dft_g4` | `bdd_e1_auth_vtc` | `AVX512_GFNI` (cold) | 332.04 | `1.0000` | `0.0000` | `0` |
| `64+16` | `1 MiB` | `lynx_cyc202_dft_g4` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 335.54 | `1.0000` | `0.0000` | `0` |
| `64+16` | `1 MiB` | `lynx_cyc211_f2_255` | `bdd_e1_auth_vtc` | `AVX512_GFNI` (cold) | 226.37 | `1.0000` | `0.0000` | `0` |
| `64+16` | `1 MiB` | `lynx_cyc211_f2_255` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 230.73 | `1.0000` | `0.0000` | `0` |
| `64+16` | `1 MiB` | `lynx_cyc212_f2_257` | `bdd_e1_auth_vtc` | `AVX512_GFNI` (cold) | 298.51 | `1.0000` | `0.0000` | `0` |
| `64+16` | `1 MiB` | `lynx_cyc212_f2_257` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 302.14 | `1.0000` | `0.0000` | `0` |
| `64+16` | `1 MiB` | `lynx_cyc213_f2_4369` | `bdd_e1_auth_vtc` | `AVX512_GFNI` (cold) | 279.88 | `1.0000` | `0.0000` | `0` |
| `64+16` | `1 MiB` | `lynx_cyc213_f2_4369` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 329.34 | `1.0000` | `0.0000` | `0` |
| `64+16` | `1 MiB` | `lynx_cyc230_flat_t16` | `vtc_erasure_s1_auth` | `AVX512_GFNI` (cold) | 153.17 | `1.0000` | `0.0000` | `0` |
| `64+16` | `1 MiB` | `lynx_cyc230_flat_t16` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 153.38 | `1.0000` | `0.0000` | `0` |
| `(12,2,2)` | `1 MiB` | `lrc300_mr_sumrank` | `auth_pmds_e1_vtc` | `AVX512_GFNI` (cold) | 63.56 | `1.0000` | `0.0000` | `0` |
| `(12,2,2)` | `1 MiB` | `lrc300_mr_sumrank` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 67.69 | `1.0000` | `0.0000` | `0` |
| `(12,2,2)` | `1 MiB` | `lrc301_cauchy_opt_dist` | `bdd_e1_auth_vtc` | `AVX512_GFNI` (cold) | 36.65 | `1.0000` | `0.0000` | `0` |
| `(12,2,2)` | `1 MiB` | `lrc301_cauchy_opt_dist` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 36.93 | `1.0000` | `0.0000` | `0` |
| `(16,2,3)` | `1 MiB` | `lrc305_h3_certified` | `auth_pmds_e1_vtc` | `AVX512_GFNI` (cold) | 84.01 | `1.0000` | `0.0000` | `0` |
| `(16,2,3)` | `1 MiB` | `lrc305_h3_certified` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 89.02 | `1.0000` | `0.0000` | `0` |
| `(16,2,4)` | `1 MiB` | `lrc300_mr_sumrank` | `auth_pmds_e1_vtc` | `AVX512_GFNI` (cold) | 82.32 | `1.0000` | `0.0000` | `0` |
| `(16,2,4)` | `1 MiB` | `lrc300_mr_sumrank` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 84.42 | `1.0000` | `0.0000` | `0` |
| `(16,2,4)` | `1 MiB` | `lrc301_cauchy_opt_dist` | `bdd_e1_auth_vtc` | `AVX512_GFNI` (cold) | 51.54 | `1.0000` | `0.0000` | `0` |
| `(16,2,4)` | `1 MiB` | `lrc301_cauchy_opt_dist` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 51.77 | `1.0000` | `0.0000` | `0` |
| `(16,2,4)` | `1 MiB` | `lrc308_h4_orbit_1b` | `p308_e1_auth_vtc` | `AVX512_GFNI` (cold) | 86.85 | `1.0000` | `0.0000` | `0` |
| `(16,2,4)` | `1 MiB` | `lrc308_h4_orbit_1b` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 3715.31 | `1.0000` | `0.0000` | `0` |
| `(16,2,4)` | `1 MiB` | `lrc309_h4_shift4_a4` | `bdd_e1_auth_vtc` | `AVX512_GFNI` (cold) | 51.49 | `1.0000` | `0.0000` | `0` |
| `(16,2,4)` | `1 MiB` | `lrc309_h4_shift4_a4` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 52.27 | `1.0000` | `0.0000` | `0` |
| `(16,2,4)` | `1 MiB` | `lrc1001_as_pack4_lw` | `auth_stripe_verify` | `AVX512_GFNI` (cold) | 38.39 | `0.0000` | `0.0000` | `0` |
| `(16,2,4)` | `1 MiB` | `lrc1001_as_pack4_lw` | `auth_digest_forged_reject` | `AVX512_GFNI` (warm) | 36.13 | `1.0000` | `0.0000` | `0` |
| `(16,2,4)` | `1 MiB` | `lrc1002_as_pack4_rf` | `auth_stripe_verify` | `AVX512_GFNI` (cold) | 38.13 | `0.0000` | `0.0000` | `0` |
| `(16,2,4)` | `1 MiB` | `lrc1002_as_pack4_rf` | `auth_digest_forged_reject` | `AVX512_GFNI` (warm) | 36.35 | `1.0000` | `0.0000` | `0` |
| `(32,4,4)` | `1 MiB` | `lrc300_mr_sumrank` | `auth_pmds_e1_vtc` | `AVX512_GFNI` (cold) | 161.45 | `1.0000` | `0.0000` | `0` |
| `(32,4,4)` | `1 MiB` | `lrc300_mr_sumrank` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 235.77 | `1.0000` | `0.0000` | `0` |
| `(32,4,4)` | `1 MiB` | `lrc1003_frob16_ondemand` | `auth_stripe_verify` | `AVX512_GFNI` (cold) | 75.62 | `0.0000` | `0.0000` | `0` |
| `(32,4,4)` | `1 MiB` | `lrc1003_frob16_ondemand` | `auth_digest_forged_reject` | `AVX512_GFNI` (warm) | 72.47 | `1.0000` | `0.0000` | `0` |
| `(32,4,4)` | `1 MiB` | `lrc1004_frob16_orbit_5b` | `auth_stripe_verify` | `AVX512_GFNI` (cold) | 77.20 | `0.0000` | `0.0000` | `0` |
| `(32,4,4)` | `1 MiB` | `lrc1004_frob16_orbit_5b` | `auth_digest_forged_reject` | `AVX512_GFNI` (warm) | 72.63 | `1.0000` | `0.0000` | `0` |
| `(32,4,4)` | `1 MiB` | `lrc1004_frob16_orbit_8b` | `auth_stripe_verify` | `AVX512_GFNI` (cold) | 75.51 | `0.0000` | `0.0000` | `0` |
| `(32,4,4)` | `1 MiB` | `lrc1004_frob16_orbit_8b` | `auth_digest_forged_reject` | `AVX512_GFNI` (warm) | 72.97 | `1.0000` | `0.0000` | `0` |
| `(32,4,4)` | `1 MiB` | `lrc1005_d32_transpose` | `auth_stripe_verify` | `AVX512_GFNI` (cold) | 79.02 | `0.0000` | `0.0000` | `0` |
| `(32,4,4)` | `1 MiB` | `lrc1005_d32_transpose` | `auth_digest_forged_reject` | `AVX512_GFNI` (warm) | 72.56 | `1.0000` | `0.0000` | `0` |
| `(32,4,4)` | `1 MiB` | `lrc1006_a32_transpose` | `auth_stripe_verify` | `AVX512_GFNI` (cold) | 79.22 | `0.0000` | `0.0000` | `0` |
| `(32,4,4)` | `1 MiB` | `lrc1006_a32_transpose` | `auth_digest_forged_reject` | `AVX512_GFNI` (warm) | 72.48 | `1.0000` | `0.0000` | `0` |
| `(64,8,8)` | `1 MiB` | `lrc1007_d64_transpose` | `auth_stripe_verify` | `AVX512_GFNI` (cold) | 160.59 | `0.0000` | `0.0000` | `0` |
| `(64,8,8)` | `1 MiB` | `lrc1007_d64_transpose` | `auth_digest_forged_reject` | `AVX512_GFNI` (warm) | 145.27 | `1.0000` | `0.0000` | `0` |
| `(64,8,8)` | `1 MiB` | `lrc1008_a64_transpose` | `auth_stripe_verify` | `AVX512_GFNI` (cold) | 162.29 | `0.0000` | `0.0000` | `0` |
| `(64,8,8)` | `1 MiB` | `lrc1008_a64_transpose` | `auth_digest_forged_reject` | `AVX512_GFNI` (warm) | 145.04 | `1.0000` | `0.0000` | `0` |
| `(64,8,8)` | `1 MiB` | `lrc1009_scalar_64_8_8` | `auth_stripe_verify` | `AVX512_GFNI` (cold) | 155.85 | `0.0000` | `0.0000` | `0` |
| `(64,8,8)` | `1 MiB` | `lrc1009_scalar_64_8_8` | `auth_digest_forged_reject` | `AVX512_GFNI` (warm) | 145.74 | `1.0000` | `0.0000` | `0` |
