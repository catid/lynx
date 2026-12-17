# Lynx — Verified Benchmark Suite (All 6 Production Profiles)

> **Navigation:** [Overview](../README.md) · [Math in 5 Minutes](../math.md) · [Mathematical Details](../math_details.md) · [Ch. 6: r = 6 Exact-MDS](math/06-clay-r6-exact-mds.md) · [Harness & Lockfile](../bench/README.md) · [Lean 4 Proofs](../proofs/transposed_parity_mds/README.md)

All numbers below are taken strictly from pinned **AMD Ryzen Threadripper 9980X** (`AVX-512+GFNI`, `GCC 13.3 -O3 -DNDEBUG`, PGO OFF, `0` Lynx hot-path allocations, `100%` bit-exact KAT verification) CSVs stored under `results/`. Cold-DRAM runs rotate through working-set rings exceeding `4 × LLC` and are never mixed with warm-cache runs.

---

## 1. Exact-MDS `r = 6` Shootout (`10+6`, Cold DRAM, `1T` & `8T`)

Sources: [`results/lynx_10plus6_shootout_9980x_r6.csv`](../results/lynx_10plus6_shootout_9980x_r6.csv) (`1T`, `384` rows) and [`results/lynx_10plus6_8t_9980x_r6.csv`](../results/lynx_10plus6_8t_9980x_r6.csv) (`8T`, `240` rows), comparing **`FLAT64_R6` (`106`)** and **`SHARED16_R6` (`105`)** against `512`-bit **Intel ISA-L** (`max(best_chunked, unchunked)` for `1T`; `isal_rs_8t_best` for `8T`) and **Cheetah RS** (`AVX-512+GFNI`, `max(auto, direct)`).

![Lynx r = 6 10+6 Cold-DRAM Shootout](charts/lynx_r6_shootout.png)

### 1.1 Single-Thread (`1T`) Cold DRAM CPU Goodput & Physical `4 KiB` Sectors (`10+6`)

| Op / Shard | `FLAT64_R6` (106) | `SHARED16_R6` (105) | Intel ISA-L (best) | Cheetah RS (best) | `4K` Sectors (F64 / S16 / RS) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Encode `32K`** | **15.26 GB/s** | 14.53 GB/s | 12.55 GB/s | 13.81 GB/s | `80 / 80 / 80` |
| **Encode `64K`** | 15.35 GB/s | 13.62 GB/s | 12.92 GB/s | **17.52 GB/s** | `160 / 160 / 160` |
| **Encode `256K`** | 15.43 GB/s | 13.81 GB/s | 11.97 GB/s | **18.59 GB/s** | `640 / 640 / 640` |
| **Encode `1M`** | 15.33 GB/s | 13.63 GB/s | 11.90 GB/s | **18.80 GB/s** | `2,560 / 2,560 / 2,560` |
| **1-Loss Data `32K`** | **43.63 GB/s** | 38.13 GB/s | 19.78 GB/s | 22.02 GB/s | **`35` / `36`** / `80` (`-56%`) |
| **1-Loss Data `64K`** | **46.05 GB/s** | 39.66 GB/s | 19.79 GB/s | 23.59 GB/s | **`59` / `56`** / `160` (`-65%`) |
| **1-Loss Data `256K`** | **53.16 GB/s** | 40.67 GB/s | 19.73 GB/s | 23.33 GB/s | **`219` / `224`** / `640` (`-66%`) |
| **1-Loss Data `1M`** | **55.74 GB/s** | 41.02 GB/s | 19.16 GB/s | 23.66 GB/s | **`859` / `896`** / `2,560` (`-66%`) |
| **1-Loss Par `64K`** | 16.16 GB/s | **39.61 GB/s** | 19.79 GB/s | 23.59 GB/s | `160` / **`56`** / `160` (`-65%`) |
| **1-Loss Par `256K`** | 16.55 GB/s | **40.52 GB/s** | 19.73 GB/s | 23.33 GB/s | `640` / **`224`** / `640` (`-65%`) |
| **1-Loss Par `1M`** | 16.28 GB/s | **41.31 GB/s** | 19.16 GB/s | 23.66 GB/s | `2,560` / **`896`** / `2,560` (`-65%`) |
| **2-Loss `32K`** | **19.32 GB/s** | 10.30 GB/s | 14.13 GB/s | 16.95 GB/s | `52` / **`48`** / `80` (`-40%`) |
| **2-Loss `64K`** | **20.53 GB/s** | 14.47 GB/s | 13.88 GB/s | 17.50 GB/s | `104` / **`96`** / `160` (`-40%`) |
| **2-Loss `256K`** | **22.07 GB/s** | 14.84 GB/s | 20.21 GB/s | 17.14 GB/s | `392` / **`384`** / `640` (`-40%`) |
| **2-Loss `1M`** | **22.44 GB/s** | 15.94 GB/s | 19.44 GB/s | 16.95 GB/s | `1,544` / **`1,536`** / `2,560` (`-40%`) |

### 1.2 Pipelined `25 GbE` / `100 GbE` Rebuild (`1T` Cold) & `8T` Cold DRAM Scaling (`10+6`)

| Op / Shard | `1T` `25 GbE` (F64 / S16 / ISA-L, MB/s) | `1T` `100 GbE` (F64 / S16 / ISA-L, MB/s) | `8T` Cold CPU (F64 / S16 / ISA-L, GB/s) |
| :--- | :---: | :---: | :---: |
| **Encode `256K` / `1M`** | — | — | **33.66** / 17.54 / 23.21 · **35.60** / 20.29 / 23.70 |
| **1-Loss Data `32K`** | **613.8** / 587.5 / 269.9 | **1,726.5** / 1,607.1 / 766.0 | **67.19** / 38.63 / 35.68 |
| **1-Loss Data `64K`** | 715.7 / **728.8** / 269.9 | **1,952.6** / 1,879.2 / 766.1 | **78.00** / 44.55 / 35.82 |
| **1-Loss Data `256K`** | **779.4** / 732.1 / 269.8 | **2,165.1** / 1,901.6 / 765.2 | **101.65** / 76.11 / 43.17 |
| **1-Loss Data `1M`** | **798.0** / 733.3 / 268.7 | **2,232.9** / 1,909.2 / 756.5 | **120.30** / 106.35 / 44.07 |
| **1-Loss Par `1M`** | 262.2 / **734.2** / 268.7 | 707.0 / **1,915.4** / 756.5 | 45.03 / **108.66** / 44.07 |
| **2-Loss `32K`** | **769.9** / 691.7 / 511.8 | **1,927.3** / 1,378.1 / 1,326.7 | **44.52** / 19.29 / 30.90 |
| **2-Loss `64K`** | **779.1** / 766.0 / 510.1 | **1,986.0** / 1,707.9 / 1,315.2 | **47.80** / 20.56 / 32.98 |
| **2-Loss `256K`** | **828.8** / 771.1 / 541.3 | **2,120.8** / 1,733.3 / 1,544.5 | **54.06** / 38.45 / 37.26 |
| **2-Loss `1M`** | **841.9** / 785.1 / 538.4 | **2,155.1** / 1,805.9 / 1,521.5 | **59.58** / 46.16 / 37.19 |
| **6-Loss Split `1M`** | — | — | 26.94 / **27.33** / 23.04 |

*Transparent tradeoff note:* On raw in-RAM `1T` `cold/repair_2loss`, `SHARED16_R6` runs at `10.30 / 14.47 / 14.84 / 15.94 GB/s` across `32K / 64K / 256K / 1M` (`0.73× / 1.04× / 0.73× / 0.82×` vs. `10S` ISA-L CPU), while cutting `4 KiB` sectors by `-40.0%`, beating ISA-L on `25 GbE` (`1.35×–1.50×`), `100 GbE` (`1.04×–1.30×`), and `8T` cold at `256K/1M` (`1.03×/1.24×`). `FLAT64_R6` beats ISA-L on `100%` of `1T` and `8T` cold encode, data 1-loss, and 2-loss cells (`19.32–22.44 GB/s` `1T` 2-loss, `1.09×–1.48×` ISA-L).

---

## 2. Multi-Geometry `r = 6` Scaling (`10+6`, `16+6`, `18+6`, `24+6`)

Source: [`results/lynx_r6_multigeom_9980x.csv`](../results/lynx_r6_multigeom_9980x.csv) (`420` rows, `100%` KAT PASS, cold DRAM at `S = 1 MiB`):

![Lynx r = 6 Pipelined Network Rebuild and Multi-Geometry Scaling](charts/lynx_r6_network_and_multigeom.png)

| Geometry & Profile | `4K` Sectors: 1L Data / 1L Par / 2L | `1T` Cold: 1L Data / 1L Par / 2L (GB/s) | `8T` Cold: Enc / 1L Data / 2L (GB/s) | `8T` Cold: 1L Par / 6L Dec (GB/s) |
| :--- | :---: | :---: | :---: | :---: |
| **`10+6` `FLAT64_R6`** | `859` (`-66%`) / `2,560` / `1,544` (`-40%`) | **57.02** / 17.22 / **22.45** | **35.48** / **117.29** / **59.93** | 45.39 / 26.71 |
| **`10+6` `SHARED16_R6`** | `896` (`-65%`) / **`896`** / **`1,536`** (`-40%`) | 41.94 / **42.31** / 15.58 | 20.30 / 106.22 / 45.91 | **113.60** / **27.06** |
| **`16+6` `FLAT64_R6`** | `1,330` (`-68%`) / `4,096` / `2,400` (`-41%`) | **56.96** / 18.74 / **23.29** | **31.52** / **133.85** / **62.23** | 45.01 / **30.32** |
| **`16+6` `SHARED16_R6`** | **`1,280`** (`-69%`) / **`1,472`** / **`2,304`** (`-44%`) | 34.44 / **32.73** / 8.74 | 30.08 / 116.13 / 42.05 | **118.27** / 28.39 |
| **`18+6` `FLAT64_R6`** | **`1,419`** (`-69%`) / `4,608` / **`2,576`** (`-44%`) | **53.50** / 18.37 / **21.69** | 32.50 / **145.56** / **65.60** | 45.18 / 23.80 |
| **`18+6` `SHARED16_R6`** | `1,600` (`-65%`) / **`1,600`** / `2,816` (`-39%`) | 35.83 / **35.62** / 8.62 | **32.58** / 114.78 / 43.24 | **128.14** / **29.65** |
| **`24+6` `FLAT64_R6`** | **`1,890`** (`-69%`) / `6,144` / **`3,432`** (`-44%`) | **56.02** / 18.88 / **24.32** | **34.70** / **150.35** / **69.33** | 46.28 / **34.18** |

---

## 3. Core `r = 4` MDS, Wide-Stripe `64+16`, LRC & Multi-ISA Scaling

Sources: [`results/summary/`](../results/summary/) (`run_id = lynx_v1_d7ddce2_9980x`) and [`results/rs_competitors_summary/`](../results/rs_competitors_summary/) (pinned `1T`, `AVX-512+GFNI`, verified `provenance_manifest.json`, `0` hot allocs).

| Stripe & Profile | Regime / Shard | Planned `4 KiB` Cut (Extents) | 1-Disk Repair (Cold / Warm) | Encode (Cold / Warm) | Plan + Enc WS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`10+4` `Clay101` (`101`)** | `256 KiB` | **`2.57×`** (`<= 2` ext) | **4.72** / **14.97 GB/s** | 16.06 / **40.59 GB/s** | `152.6 KiB` |
| **`16+4` `Clay101` (`101`)** | `1 MiB` / `256K` | **`2.69×`** (`<= 2` ext) | **3.46** (`1M`) / **8.95** (`256K`) | 19.58 (`1M`) / 39.93 (`256K`) | `152.6 KiB` |
| **`64+16` `Flat-T16` (`230`)** | `256 KiB` / `64K` | **`7.37×`** (`1` ext) | **2.41** (`256K`) / **3.72** (`64K`) | 12.52 (`256K`) / **29.17** (`64K`) | `390.2 KiB` |
| **`(12,2,2)` `LRC300` / `301`** | `256 KiB` | **`2.0×`** data (`1` ext) | **7.29 / 7.40** (cold) | **29.09 / 29.24** (cold) | `264.8 KiB` |
| **`(16,2,4)` `LRC300` / `301`** | `256 KiB` | **`2.0×`** data (`1` ext) | **5.44 / 5.40** (cold) | 21.72 / **22.81** (cold) | `264.8 KiB` |
| **`(32,4,4)` `LRC300` (`300`)** | `256 KiB` | **`4.0×`** data (`1` ext) | **5.40** (cold) / **16.16** (warm) | **22.77** (cold) / 34.78 (warm) | `264.8 KiB` |

![Clay101 Shared16 vs Intel ISA-L RS and Scalar Refs](charts/lynx_clay101_vs_competitors.png)

![Wide-Stripe 64+16 Flat-T16 vs Cheetah RS and Leopard2](charts/lynx_wide64_vs_rs.png)

![LRC300 and LRC301 Encode, Local Repair and Multi-Erasure Recovery](charts/lynx_lrc_performance.png)

![Multi-ISA Scaling Across 6 x86-64 ISAs at Uniform 256 KiB](charts/lynx_isa_scaling.png)

---

## 4. Reproducing Benchmarks & Regenerating Charts

```bash
# Regenerate all 6 charts from verified CSVs (0 UserWarnings allowed)
python3 -B -W error::UserWarning scripts/plot_lynx_benchmarks.py \
  --summary-dir results/summary \
  --r6-shootout-csv results/lynx_10plus6_shootout_9980x_r6.csv \
  --r6-8t-csv results/lynx_10plus6_8t_9980x_r6.csv \
  --r6-multigeom-csv results/lynx_r6_multigeom_9980x.csv \
  --out-dir docs/charts

# Run fail-closed source & regression gate self-tests
python3 -B -W error scripts/verify_perf_gates.py --self-test --check-source .
```
