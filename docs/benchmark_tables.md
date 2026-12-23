# Lynx Verified Multi-Axis Benchmark Summary Tables

- **Verified Rows Loaded:** Axis 1 = `89`, Axis 2 = `5686`, Axis 4 = `48`, Axis 5 = `537`, Axis 7 = `780`
- **Lynx Contenders Present:** `6` active `LYNX_2.0` `(geometry, variant)` contenders in this historical baseline archive (`101`, `230`, `300`), plus `2` archived rows for retired non-MR `301` (`lrc301_cauchy_opt_dist`, superseded in `LYNX_2.0` by active `GF(2^8)` Exact-MR Profiles `311` and `312`; target headline ISA: `AVX512_GFNI`, cache selector: `auto`)
- **Verified Competitor Families Present:** `ceph_clay`, `ceph_lrc`, `cheetah_rs_ec`, `clay_ref`, `isal_rs`, `leopard2`, `less_fast26`
- **Verified-Only Gates:** `100%` KAT pass on all `[MEASURED]` Axis 2 & Axis 5 rows; `0` hot-path `malloc`/`mmap`/`sbrk` bytes across all Lynx Axis 5 rows; `100%` corruption/forgery detection, `0%` blind-spot overread, and `0 B` mutated output on Axis 7.

## Axis 1 — Logical Cut vs `4 KiB` Physical Cut & Coalesced Extents

Ratios report single-node repair cut relative to reading `K` full shards (`> 1.0x` means fewer `4 KiB` disk sectors read than Reed-Solomon; higher is better).

| Geometry | Shard `S` | Codec / Contender | Evidence | `4 KiB` Cut (Req) | `4 KiB` Cut (Worst) | Logical Cut | Extents (p50 / max) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `6+3` | `256 KiB` | `ceph_clay_is_repair_msb` (Ceph CLAY (repair)) | `[MEASURED]` | **1.90x** | 1.60x | 2.25x | `3` / `9` |
| `6+3` | `256 KiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `6+3` | `256 KiB` | `clay_linear_lsb` (CLAY-Ref (LSB)) | `[MEASURED]` | **1.90x** | 1.60x | 2.25x | `3` / `9` |
| `10+4` | `256 KiB` | `lynx_clay101_shared16` (Clay101 Shared16) | `[MEASURED]` | **2.57x** | 2.50x | 2.57x | `2` / `2` |
| `10+4` | `1 MiB` | `lynx_clay101_shared16` (Clay101 Shared16) | `[MEASURED]` | **2.57x** | 2.50x | 2.57x | `2` / `2` |
| `10+4` | `256 KiB` | `ceph_clay_full_decode` (Ceph CLAY (full)) | `[MEASURED]` | **0.77x** | 0.77x | 0.77x | `1` / `1` |
| `10+4` | `256 KiB` | `ceph_clay_is_repair_msb` (Ceph CLAY (repair)) | `[MEASURED]` | **1.66x** | 0.77x | 3.08x | `1` / `16` |
| `10+4` | `256 KiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `10+4` | `256 KiB` | `clay_balanced_c4_c5` (CLAY-Ref (Bal)) | `[MEASURED]` | **1.76x** | 1.64x | 3.08x | `13` / `17` |
| `10+4` | `256 KiB` | `clay_linear_lsb` (CLAY-Ref (LSB)) | `[MEASURED]` | **1.66x** | 0.77x | 3.08x | `1` / `16` |
| `10+4` | `256 KiB` | `leopard2_auto_data_only` (Leopard 2 (AUTO)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `12+4` | `256 KiB` | `ceph_clay_full_decode` (Ceph CLAY (full)) | `[MEASURED]` | **0.80x** | 0.80x | 0.80x | `1` / `1` |
| `12+4` | `256 KiB` | `ceph_clay_is_repair_msb` (Ceph CLAY (repair)) | `[MEASURED]` | **1.83x** | 0.80x | 3.20x | `2` / `16` |
| `12+4` | `256 KiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `12+4` | `256 KiB` | `clay_balanced_c4_c5` (CLAY-Ref (Bal)) | `[MEASURED]` | **1.85x** | 1.71x | 3.20x | `13` / `17` |
| `12+4` | `256 KiB` | `clay_linear_lsb` (CLAY-Ref (LSB)) | `[MEASURED]` | **1.83x** | 0.80x | 3.20x | `2` / `16` |
| `12+4` | `256 KiB` | `leopard2_auto_data_only` (Leopard 2 (AUTO)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `16+4` | `256 KiB` | `lynx_clay101_shared16` (Clay101 Shared16) | `[MEASURED]` | **2.69x** | 2.56x | 2.69x | `2` / `2` |
| `16+4` | `1 MiB` | `lynx_clay101_shared16` (Clay101 Shared16) | `[MEASURED]` | **2.69x** | 2.56x | 2.69x | `2` / `2` |
| `16+4` | `1 MiB` | `ceph_clay_full_decode` (Ceph CLAY (full)) | `[MEASURED]` | **0.84x** | 0.84x | 0.84x | `1` / `1` |
| `16+4` | `1 MiB` | `ceph_clay_is_repair_msb` (Ceph CLAY (repair)) | `[MEASURED]` | **2.11x** | 0.84x | 3.37x | `4` / `64` |
| `16+4` | `1 MiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `16+4` | `1 MiB` | `clay_balanced_c4_c5` (CLAY-Ref (Bal)) | `[MEASURED]` | **2.13x** | 1.83x | 3.37x | `44` / `64` |
| `16+4` | `1 MiB` | `clay_linear_lsb` (CLAY-Ref (LSB)) | `[MEASURED]` | **2.11x** | 0.84x | 3.37x | `4` / `64` |
| `16+4` | `1 MiB` | `leopard2_auto_data_only` (Leopard 2 (AUTO)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `16+4` | `256 KiB` | `less_5group_incidence_gf256` (LESS FAST'26) | `[MEASURED]` | **2.29x** | 2.29x | 2.29x | `1` / `1` |
| `20+4` | `1 MiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `20+4` | `1 MiB` | `leopard2_auto_data_only` (Leopard 2 (AUTO)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `20+4` | `256 KiB` | `less_5group_incidence_gf256` (LESS FAST'26) | `[MEASURED]` | **2.32x** | 2.29x | 2.32x | `1` / `1` |
| `64+16` | `256 KiB` | `lynx_cyc230_flat_t16` (Cyc230 Flat-t16) | `[MEASURED]` | **7.37x** | 7.37x | 7.37x | `1` / `1` |
| `64+16` | `1 MiB` | `lynx_cyc230_flat_t16` (Cyc230 Flat-t16) | `[MEASURED]` | **7.37x** | 7.37x | 7.37x | `1` / `1` |
| `64+16` | `13500 KiB` | `lynx_io_planner_model` (Lynx DFT-g4 [MODEL]) | `[MODEL]` | **2.78x** | 2.78x | 2.78x | `2` / `2` |
| `64+16` | `256 KiB` | `cheetah_auto_Regime1_LCH_GF256` (Cheetah-RS (LCH)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `64+16` | `256 KiB` | `leopard2_auto_data_only` (Leopard 2 (AUTO)) | `[MEASURED]` | **1.00x** | 1.00x | 1.00x | `1` / `1` |
| `(12,2,2)` | `256 KiB` | `lrc300_mr_sumrank` (LRC300 MR-SR) | `[MEASURED]` | **1.78x** | 1.00x | 1.78x | `1` / `1` |
| `(12,2,2)` | `1 MiB` | `lrc300_mr_sumrank` (LRC300 MR-SR) | `[MEASURED]` | **1.78x** | 1.00x | 1.78x | `1` / `1` |
| `(12,2,2)` | `256 KiB` | `lrc301_cauchy_opt_dist` (Archived LRC301 Cauchy, retired) | `[MEASURED]` | **1.78x** | 1.00x | 1.78x | `1` / `1` |
| `(12,2,2)` | `1 MiB` | `lrc301_cauchy_opt_dist` (Archived LRC301 Cauchy, retired) | `[MEASURED]` | **1.78x** | 1.00x | 1.78x | `1` / `1` |
| `(12,2,2)` | `256 KiB` | `ceph_lrc_d_h_plus_1_0x11d` (Ceph LRC) | `[MEASURED]` | **1.71x** | 1.71x | 1.71x | `1` / `1` |
| `(12,2,2)` | `1 MiB` | `ceph_lrc_d_h_plus_1_0x11d` (Ceph LRC) | `[MEASURED]` | **1.71x** | 1.71x | 1.71x | `1` / `1` |
| `(16,2,4)` | `256 KiB` | `lrc300_mr_sumrank` (LRC300 MR-SR) | `[MEASURED]` | **1.69x** | 1.00x | 1.69x | `1` / `1` |
| `(16,2,4)` | `1 MiB` | `lrc300_mr_sumrank` (LRC300 MR-SR) | `[MEASURED]` | **1.69x** | 1.00x | 1.69x | `1` / `1` |
| `(16,2,4)` | `256 KiB` | `lrc301_cauchy_opt_dist` (Archived LRC301 Cauchy, retired) | `[MEASURED]` | **1.69x** | 1.00x | 1.69x | `1` / `1` |
| `(16,2,4)` | `1 MiB` | `lrc301_cauchy_opt_dist` (Archived LRC301 Cauchy, retired) | `[MEASURED]` | **1.69x** | 1.00x | 1.69x | `1` / `1` |
| `(16,2,4)` | `256 KiB` | `ceph_lrc_d_h_plus_1_0x11d` (Ceph LRC) | `[MEASURED]` | **1.60x** | 1.60x | 1.60x | `1` / `1` |
| `(16,2,4)` | `1 MiB` | `ceph_lrc_d_h_plus_1_0x11d` (Ceph LRC) | `[MEASURED]` | **1.60x** | 1.60x | 1.60x | `1` / `1` |
| `(32,4,4)` | `256 KiB` | `lrc300_mr_sumrank` (LRC300 MR-SR) | `[MEASURED]` | **3.08x** | 1.00x | 3.08x | `1` / `1` |
| `(32,4,4)` | `1 MiB` | `lrc300_mr_sumrank` (LRC300 MR-SR) | `[MEASURED]` | **3.08x** | 1.00x | 3.08x | `1` / `1` |
| `(32,4,4)` | `256 KiB` | `ceph_lrc_d_h_plus_1_0x11d` (Ceph LRC) | `[MEASURED]` | **3.56x** | 3.56x | 3.56x | `1` / `1` |
| `(32,4,4)` | `1 MiB` | `ceph_lrc_d_h_plus_1_0x11d` (Ceph LRC) | `[MEASURED]` | **3.56x** | 3.56x | 3.56x | `1` / `1` |

## Axes 2, 4 & 5 — Encode, Repair, Pipelined Rebuild, Overwrite & Live Memory

For Lynx, Live Mem uses current direct-shard plan and encode workspace requirements at the listed geometry. Competitor memory and all rates remain from the pinned runs.

Throughput is single-thread target goodput in `GB/s` (higher is better); `25G` / `100G` NVMe pipelined rebuild walltime is in `ms` (lower is better); overwrite fanout `b_P` counts `4 KiB` parity sectors written per `4 KiB` data update (lower is better).

| Geometry | Shard `S` | Contender / Competitor | ISA (Regime) | Encode (`GB/s`) | 1-Node Repair (`GB/s`) | Multi-Decode (`GB/s`) | `25G` Pipe (`ms`) | `100G` Pipe (`ms`) | `4K` Fanout `b_P` | Live Mem (`KiB`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `8+2` | `256 KiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `AVX512_GFNI` (cold) | 25.90 | 3.61 | — | 0.77 | — | — | 0.6 |
| `8+2` | `64 KiB` | `isal_cauchy_gf256` (Intel ISA-L (Cauchy)) | `ISAL_AUTO` (warm) | 107.50 | 17.83 | — | — | — | — | 0.5 |
| `6+3` | `256 KiB` | `ceph_clay_is_repair_msb` (Ceph CLAY (repair)) | `ISAL_AUTO` (warm) | 27.01 | 18.44 | — | 0.28 | — | — | 2308.5 |
| `6+3` | `256 KiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `AVX512_GFNI` (cold) | 23.75 | 7.74 | — | 0.59 | — | — | 13.1 |
| `6+3` | `256 KiB` | `clay_linear_lsb` (CLAY-Ref (LSB)) | `ISAL_AUTO` (warm) | 27.35 | 17.10 | — | 0.29 | — | — | 2308.5 |
| `10+4` | `1 MiB` | `lynx_clay101_shared16` (Clay101 Shared16) | `AVX512_GFNI` (cold) | 18.27 | 5.45 | 7.41 | 1.55 | 0.43 | 7.0 | 158.3125 |
| `10+4` | `256 KiB` | `ceph_clay_full_decode` (Ceph CLAY (full)) | `ISAL_AUTO` (warm) | 20.27 | 1.36 | — | 1.24 | — | — | 3584.0 |
| `10+4` | `256 KiB` | `ceph_clay_is_repair_msb` (Ceph CLAY (repair)) | `ISAL_AUTO` (warm) | 19.27 | 9.47 | — | 0.33 | — | — | 3584.0 |
| `10+4` | `256 KiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `AVX512_GFNI` (cold) | 25.07 | 2.98 | — | 0.96 | — | — | 17.2 |
| `10+4` | `256 KiB` | `clay_balanced_c4_c5` (CLAY-Ref (Bal)) | `ISAL_AUTO` (warm) | 19.92 | 9.25 | — | 0.35 | — | — | 3584.0 |
| `10+4` | `256 KiB` | `clay_linear_lsb` (CLAY-Ref (LSB)) | `ISAL_AUTO` (warm) | 20.01 | 9.25 | — | 0.33 | — | — | 3584.0 |
| `10+4` | `256 KiB` | `isal_cauchy_gf256` (Intel ISA-L (Cauchy)) | `ISAL_AUTO` (warm) | 39.03 | 8.82 | — | — | — | — | 1.2 |
| `10+4` | `256 KiB` | `leopard2_auto_data_only` (Leopard 2 (AUTO)) | `AVX2` (cold) | 24.30 | — | — | — | — | — | 2048.4 |
| `12+4` | `256 KiB` | `ceph_clay_full_decode` (Ceph CLAY (full)) | `ISAL_AUTO` (warm) | 25.52 | 1.41 | — | 1.43 | — | — | 4096.0 |
| `12+4` | `256 KiB` | `ceph_clay_is_repair_msb` (Ceph CLAY (repair)) | `ISAL_AUTO` (warm) | 24.73 | 8.99 | — | 0.38 | — | — | 4096.0 |
| `12+4` | `256 KiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `AVX512_GFNI` (cold) | 23.46 | 2.30 | — | 1.14 | — | — | 17.2 |
| `12+4` | `256 KiB` | `clay_balanced_c4_c5` (CLAY-Ref (Bal)) | `ISAL_AUTO` (warm) | 25.06 | 8.60 | — | 0.40 | — | — | 4096.0 |
| `12+4` | `256 KiB` | `clay_linear_lsb` (CLAY-Ref (LSB)) | `ISAL_AUTO` (warm) | 25.49 | 8.40 | — | 0.38 | — | — | 4096.0 |
| `12+4` | `256 KiB` | `leopard2_auto_data_only` (Leopard 2 (AUTO)) | `AVX2` (cold) | 18.94 | — | — | — | — | — | 2048.4 |
| `16+4` | `1 MiB` | `lynx_clay101_shared16` (Clay101 Shared16) | `AVX512_GFNI` (cold) | 19.53 | 3.53 | 5.11 | 2.38 | 0.65 | 7.0 | 158.5625 |
| `16+4` | `1 MiB` | `ceph_clay_full_decode` (Ceph CLAY (full)) | `ISAL_AUTO` (warm) | 9.52 | 0.39 | — | 7.33 | — | — | 20480.0 |
| `16+4` | `1 MiB` | `ceph_clay_is_repair_msb` (Ceph CLAY (repair)) | `ISAL_AUTO` (warm) | 8.54 | 5.98 | — | 1.79 | — | — | 20480.0 |
| `16+4` | `1 MiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `AVX512_GFNI` (cold) | 24.97 | 1.45 | — | 5.99 | — | — | 17.2 |
| `16+4` | `1 MiB` | `clay_balanced_c4_c5` (CLAY-Ref (Bal)) | `ISAL_AUTO` (warm) | 8.91 | 4.73 | — | 1.85 | — | — | 20480.0 |
| `16+4` | `1 MiB` | `clay_linear_lsb` (CLAY-Ref (LSB)) | `ISAL_AUTO` (warm) | 9.53 | 4.12 | — | 1.83 | — | — | 20480.0 |
| `16+4` | `256 KiB` | `isal_cauchy_gf256` (Intel ISA-L (Cauchy)) | `ISAL_AUTO` (warm) | 66.52 | 5.66 | — | — | — | — | 2.0 |
| `16+4` | `1 MiB` | `leopard2_auto_data_only` (Leopard 2 (AUTO)) | `AVX2` (cold) | 19.67 | — | — | — | — | — | 8192.5 |
| `16+4` | `256 KiB` | `less_5group_incidence_gf256` (LESS FAST'26) | `ISAL_AUTO` (warm) | 11.51 | 8.15 | — | 0.68 | — | — | 5120.0 |
| `20+4` | `1 MiB` | `cheetah_auto_Regime0DirectGF256` (Cheetah-RS (Direct)) | `AVX512_GFNI` (cold) | 25.99 | 1.34 | — | 7.46 | — | — | 17.5 |
| `20+4` | `1 MiB` | `leopard2_auto_data_only` (Leopard 2 (AUTO)) | `AVX2` (cold) | 20.27 | — | — | — | — | — | 8192.6 |
| `20+4` | `256 KiB` | `less_5group_incidence_gf256` (LESS FAST'26) | `ISAL_AUTO` (warm) | 22.05 | 8.97 | — | 0.84 | — | — | 6144.0 |
| `64+16` | `1 MiB` | `lynx_cyc230_flat_t16` (Cyc230 Flat-t16) | `AVX512_GFNI` (cold) | 13.23 | 2.56 | 0.69 | 3.28 | 0.88 | 31.0 | 400.1875 |
| `64+16` | `256 KiB` | `cheetah_auto_Regime1_LCH_GF256` (Cheetah-RS (LCH)) | `AVX512_GFNI` (cold) | 21.79 | 0.40 | — | 5.95 | — | — | 129.5 |
| `64+16` | `64 KiB` | `isal_cauchy_gf256` (Intel ISA-L (Cauchy)) | `ISAL_AUTO` (warm) | 19.44 | 1.69 | — | — | — | — | 32.0 |
| `64+16` | `256 KiB` | `leopard2_auto_data_only` (Leopard 2 (AUTO)) | `AVX2` (cold) | 13.43 | — | — | — | — | — | 8194.0 |
| `(12,2,2)` | `1 MiB` | `lrc300_mr_sumrank` (LRC300 MR-SR) | `AVX512_GFNI` (cold) | 32.11 | 7.53 | 7.13 | 2.27 | 0.60 | 3.0 | 6.25 |
| `(12,2,2)` | `1 MiB` | `lrc301_cauchy_opt_dist` (Archived LRC301 Cauchy, retired) | `AVX512_GFNI` (cold) | 32.08 | 7.57 | 7.06 | 2.27 | 0.60 | 3.0 | 6.25 |
| `(12,2,2)` | `1 MiB` | `ceph_lrc_d_h_plus_1_0x11d` (Ceph LRC) | `ISAL_AUTO` (warm) | 49.84 | 19.12 | — | 2.62 | — | — | 16384.0 |
| `(16,2,4)` | `1 MiB` | `lrc300_mr_sumrank` (LRC300 MR-SR) | `AVX512_GFNI` (cold) | 20.99 | 5.61 | 4.85 | 3.00 | 0.79 | 5.0 | 24.5625 |
| `(16,2,4)` | `1 MiB` | `lrc301_cauchy_opt_dist` (Archived LRC301 Cauchy, retired) | `AVX512_GFNI` (cold) | 23.60 | 5.52 | 6.25 | 3.00 | 0.79 | 5.0 | 6.5625 |
| `(16,2,4)` | `1 MiB` | `ceph_lrc_d_h_plus_1_0x11d` (Ceph LRC) | `ISAL_AUTO` (warm) | 25.88 | 12.97 | — | 3.72 | — | — | 22528.0 |
| `(32,4,4)` | `1 MiB` | `lrc300_mr_sumrank` (LRC300 MR-SR) | `AVX512_GFNI` (cold) | 22.61 | 5.63 | 2.45 | 3.00 | 0.79 | 5.0 | 25.375 |
| `(32,4,4)` | `1 MiB` | `ceph_lrc_d_h_plus_1_0x11d` (Ceph LRC) | `ISAL_AUTO` (warm) | 15.17 | 10.87 | — | 3.36 | — | — | 40960.0 |

### Direct-shard encode memory

**Plan + Enc WS** (Live Mem) is `lynx_describe`’s `info.plan_bytes` plus `need.workspace_bytes` from `lynx_requirements` with `LYNX_OP_ENCODE`, `workers=1` and `descriptors=0`. The `LYNX_2.0` Release library returned identical byte counts at **256 KiB and 1 MiB** per shard with automatic ISA selection. These totals exclude shard buffers and repair storage.

| Profile | Geometry | Plan (B) | Enc WS (B) | Total (B) | Total (KiB) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 101 | `6+4` | 4,096 | 157,824 | 161,920 | 158.125 |
| 101 | `10+4` | 4,096 | 158,016 | 162,112 | 158.3125 |
| 101 | `12+4` | 4,096 | 158,080 | 162,176 | 158.375 |
| 101 | `16+4` | 4,096 | 158,272 | 162,368 | 158.5625 |
| 101 | `20+4` | 4,096 | 158,464 | 162,560 | 158.75 |
| 105 | `10+6` | 8,192 | 1,182,400 | 1,190,592 | 1162.6875 |
| 106 | `10+6` | 8,192 | 39,104 | 47,296 | 46.1875 |
| 106 | `24+6` | 8,192 | 39,808 | 48,000 | 46.875 |
| 230 | `64+16` | 8,192 | 401,600 | 409,792 | 400.1875 |
| 300 GF8 | `(12,2,2)` | 4,096 | 2,304 | 6,400 | 6.25 |
| 300 GF16 | `(16,2,4)` | 4,096 | 21,056 | 25,152 | 24.5625 |
| 300 GF16 | `(32,4,4)` | 4,096 | 21,888 | 25,984 | 25.375 |
| 311 GF8 | `(12,2,2)` | 4,096 | 2,304 | 6,400 | 6.25 |
| 311 GF8 | `(20,2,3)` | 4,096 | 2,816 | 6,912 | 6.75 |
| 312 GF8 | `(21,3,3)` | 4,096 | 2,880 | 6,976 | 6.8125 |

## Axis 7 — Silent Bit-Rot Healing, Stripe Verification & Forged-Digest Rejection

Every row below passed the fail-closed Axis 7 integrity gate: `detected_frac = 1.0000` on corrupted/forged stripes (`0.0000` false-positive rate on clean `auth_stripe_verify`), `blind_spot_frac_of_read = 0.0000`, and `max_rejected_mutated_bytes = 0`.

| Geometry | Shard `S` | Contender | Operation | ISA (Regime) | Median Latency (`ms`) | Detected | Blind Spot | Mutated Bytes |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `10+4` | `1 MiB` | `lynx_clay101_shared16` | `vtc_erasure_s1_auth` | `AVX512_GFNI` (cold) | 23.14 | `1.0000` | `0.0000` | `0` |
| `10+4` | `1 MiB` | `lynx_clay101_shared16` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 22.84 | `1.0000` | `0.0000` | `0` |
| `16+4` | `1 MiB` | `lynx_clay101_shared16` | `vtc_erasure_s1_auth` | `AVX512_GFNI` (cold) | 36.99 | `1.0000` | `0.0000` | `0` |
| `16+4` | `1 MiB` | `lynx_clay101_shared16` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 36.56 | `1.0000` | `0.0000` | `0` |
| `64+16` | `1 MiB` | `lynx_cyc230_flat_t16` | `vtc_erasure_s1_auth` | `AVX512_GFNI` (cold) | 150.17 | `1.0000` | `0.0000` | `0` |
| `64+16` | `1 MiB` | `lynx_cyc230_flat_t16` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 150.66 | `1.0000` | `0.0000` | `0` |
| `(12,2,2)` | `1 MiB` | `lrc300_mr_sumrank` | `auth_pmds_e1_vtc` | `AVX512_GFNI` (cold) | 55.24 | `1.0000` | `0.0000` | `0` |
| `(12,2,2)` | `1 MiB` | `lrc300_mr_sumrank` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 28.33 | `1.0000` | `0.0000` | `0` |
| `(12,2,2)` | `1 MiB` | `lrc301_cauchy_opt_dist` *(archived/retired)* | `bdd_e1_auth_vtc` | `AVX512_GFNI` (cold) | 28.63 | `1.0000` | `0.0000` | `0` |
| `(12,2,2)` | `1 MiB` | `lrc301_cauchy_opt_dist` *(archived/retired)* | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 28.98 | `1.0000` | `0.0000` | `0` |
| `(16,2,4)` | `1 MiB` | `lrc300_mr_sumrank` | `auth_pmds_e1_vtc` | `AVX512_GFNI` (cold) | 79.71 | `1.0000` | `0.0000` | `0` |
| `(16,2,4)` | `1 MiB` | `lrc300_mr_sumrank` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 42.97 | `1.0000` | `0.0000` | `0` |
| `(16,2,4)` | `1 MiB` | `lrc301_cauchy_opt_dist` *(archived/retired)* | `bdd_e1_auth_vtc` | `AVX512_GFNI` (cold) | 39.02 | `1.0000` | `0.0000` | `0` |
| `(16,2,4)` | `1 MiB` | `lrc301_cauchy_opt_dist` *(archived/retired)* | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 39.61 | `1.0000` | `0.0000` | `0` |
| `(32,4,4)` | `1 MiB` | `lrc300_mr_sumrank` | `auth_pmds_e1_vtc` | `AVX512_GFNI` (cold) | 156.59 | `1.0000` | `0.0000` | `0` |
| `(32,4,4)` | `1 MiB` | `lrc300_mr_sumrank` | `vtc_forged_digest_reject` | `AVX512_GFNI` (warm) | 82.32 | `1.0000` | `0.0000` | `0` |
