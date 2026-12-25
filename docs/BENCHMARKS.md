# Lynx — Verified Benchmark Suite (All 7 Production Profiles)

> **Navigation:** [Overview](../README.md) · [Math in 5 Minutes](../math.md) · [Mathematical Details](../math_details.md) · [Ch. 6: r = 6 Exact-MDS](math/06-clay-r6-exact-mds.md) · [Harness & Lockfile](../bench/README.md) · [Lean 4 Proofs](../proofs/transposed_parity_mds/README.md)

Throughput measurements come from pinned **AMD Ryzen Threadripper 9980X** (`AVX-512+GFNI`, `GCC 13.3 -O3 -DNDEBUG`, PGO OFF, `performance` governor, `0` Lynx hot-path allocations, `100%` bit-exact KAT verification) CSVs stored under `results/`. Cold-DRAM runs rotate through working-set rings exceeding `4 × LLC` and are never mixed with warm-cache runs.

---

## 1. Exact-MDS `r = 6` Shootout (`10+6`, Cold DRAM, `1T` & `8T`)

Sources: [`results/lynx_10plus6_shootout_9980x_r6.csv`](../results/lynx_10plus6_shootout_9980x_r6.csv) (`1T`, `384` rows) and [`results/lynx_10plus6_8t_9980x_r6.csv`](../results/lynx_10plus6_8t_9980x_r6.csv) (`8T`, `240` rows), comparing **`FLAT64_R6` (`106`)** and **`SHARED16_R6` (`105`)** against `512`-bit **Intel ISA-L `v2.32.1`** (`max(best_chunked, unchunked)` for `1T`; `isal_rs_8t_best` for `8T`) and **Cheetah RS** (`AVX-512+GFNI`, `max(auto, direct)`).

![Lynx r = 6 10+6 Cold-DRAM Shootout](charts/lynx_r6_shootout.png)

**How to read the rates.** The R6 tables report CPU goodput $`G_{\mathrm{CPU}} = k S / t_{\mathrm{CPU}}`$ in decimal GB/s, counting the full data stripe even when only $`e`$ shards are missing. Reconstructed-byte throughput is $`e S / t`$, so the `10+6` one-loss CPU result of `56.43 GB/s` corresponds to `5.643 GB/s` of reconstructed bytes before transfer. The network columns give a **serialized CPU-plus-link estimate** in decimal MB/s,

```math
G_{\mathrm{rebuild}} = \frac{e S}{t_{\mathrm{CPU}} + B_{\mathrm{read}}/R}.
```

The model adds measured CPU time to the time to transfer all helper bytes $`B_{\mathrm{read}}`$ at $`R`$ bytes/s, with no overlap. The `8T` GB/s column remains CPU goodput. The core comparison in §3 uses the separate target-byte repair metric.

**Flat64 single-data targets.** With `10+6` and `1 MiB` shards, the `4 KiB` device schedules span **649–859 sectors**. The uniform mean is **815.8 sectors** ($`3.1867 S`$). The measured node-0 case is tied for worst at **859**. One $`L_4=4\text{ KiB}`$ plane is **0.390625%** of the shard. The four-plane component $`4L_4=16\text{ KiB}`$ is **1.5625%**. Parity targets read all 2,560 sectors.

### 1.1 Single-Thread (`1T`) Cold DRAM CPU Goodput & Physical `4 KiB` Sectors (`10+6`)

| Op / Shard | `FLAT64_R6` (106) | `SHARED16_R6` (105) | Intel ISA-L (best) | Cheetah RS (best) | `4K` Sectors (F64 / S16 / RS) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Encode `32K`** | **15.30 GB/s** | 14.68 GB/s | 12.13 GB/s | 13.98 GB/s | `80 / 80 / 80` |
| **Encode `64K`** | **17.96 GB/s** | 13.60 GB/s | 13.03 GB/s | 17.61 GB/s | `160 / 160 / 160` |
| **Encode `256K`** | **18.76 GB/s** | 13.62 GB/s | 12.03 GB/s | 18.28 GB/s | `640 / 640 / 640` |
| **Encode `1M`** | **19.00 GB/s** | 13.70 GB/s | 11.87 GB/s | 18.56 GB/s | `2,560 / 2,560 / 2,560` |
| **1-Loss Data `32K`** | **43.10 GB/s** | 39.61 GB/s | 20.07 GB/s | 22.32 GB/s | **`35` / `36`** / `80` (`-56%` / `-55%`) |
| **1-Loss Data `64K`** | **46.94 GB/s** | 40.12 GB/s | 19.70 GB/s | 23.32 GB/s | **`59` / `56`** / `160` (`-63%` / `-65%`) |
| **1-Loss Data `256K`** | **53.62 GB/s** | 40.70 GB/s | 19.44 GB/s | 23.13 GB/s | **`219` / `224`** / `640` (`-66%` / `-65%`) |
| **1-Loss Data `1M`** | **56.18 GB/s** | 41.16 GB/s | 18.89 GB/s | 23.16 GB/s | **`859` / `896`** / `2,560` (`-66%` / `-65%`) |
| **1-Loss Par `64K`** | 19.06 GB/s | **40.30 GB/s** | 19.70 GB/s\* | 23.32 GB/s\* | `160` / **`56`** / `160` (`-65%`) |
| **1-Loss Par `256K`** | 19.80 GB/s | **40.51 GB/s** | 19.44 GB/s\* | 23.13 GB/s\* | `640` / **`224`** / `640` (`-65%`) |
| **1-Loss Par `1M`** | 19.72 GB/s | **41.11 GB/s** | 18.89 GB/s\* | 23.16 GB/s\* | `2,560` / **`896`** / `2,560` (`-65%`) |
| **2-Loss `32K`** | 31.37 GB/s | **31.80 GB/s** | 20.15 GB/s | 16.38 GB/s | `52` / **`48`** / `80` (`-35%` / `-40%`) |
| **2-Loss `64K`** | **34.68 GB/s** | 34.26 GB/s | 19.98 GB/s | 16.48 GB/s | `104` / **`96`** / `160` (`-35%` / `-40%`) |
| **2-Loss `256K`** | **38.77 GB/s** | 37.29 GB/s | 19.98 GB/s | 16.56 GB/s | `392` / **`384`** / `640` (`-39%` / `-40%`) |
| **2-Loss `1M`** | **39.82 GB/s** | 38.65 GB/s | 19.37 GB/s | 16.29 GB/s | `1,544` / **`1,536`** / `2,560` (`-40%`) |

*\*Symmetric MDS Reed–Solomon (`Intel ISA-L`, `Cheetah RS`) reads all `k = 10` surviving shards identically for any single data or parity failure; `1-Loss Par` RS cells show the measured symmetric `1-Loss` (`repair_1loss_data`) RS reference rate. Dual-loss (`2-Loss`) measurements use paired erasure `{0,1}` (`SHARED16_R6` reads `1,536` sectors on `48/120` paired erasures, `1,568` on `64/120` cross-pair, and `2,560` on `8/120` same-partner; mean `6.33 S` across all `120` pairs).*

### 1.2 Estimated `25 GbE` / `100 GbE` Network Rebuild (`1T` Cold) & `8T` Cold DRAM Scaling (`10+6`)

| Op / Shard | `1T` `25 GbE` (F64 / S16 / ISA-L, MB/s) | `1T` `100 GbE` (F64 / S16 / ISA-L, MB/s) | `8T` Cold CPU (F64 / S16 / ISA-L, GB/s) |
| :--- | :---: | :---: | :---: |
| **Encode `256K` / `1M`** | — | — | **67.38** / 51.87 / 66.60 · **75.32** / 71.32 / 49.17 |
| **1-Loss Data `32K`** | **612.8** / 590.9 / 270.4 | **1,718.2** / 1,632.8 / 770.3 | 49.42 / 44.22 / **59.28** |
| **1-Loss Data `64K`** | 717.9 / **730.3** / 269.7 | **1,968.4** / 1,889.5 / 764.8 | 70.06 / **75.30** / 69.69 |
| **1-Loss Data `256K`** | **780.3** / 732.2 / 269.2 | **2,172.7** / 1,902.1 / 760.8 | **183.18** / 166.08 / 105.50 |
| **1-Loss Data `1M`** | **798.9** / 733.7 / 268.1 | **2,239.9** / 1,912.1 / 752.2 | **299.05** / 249.88 / 152.18 |
| **1-Loss Par `1M`** | 269.8 / **733.5** / 268.1\* | 765.1 / **1,911.2** / 752.2\* | 98.25 / **244.17** / 152.18\* |
| **2-Loss `32K`** | 833.8 / **895.1** / 541.1 | 2,384.5 / **2,517.4** / 1,542.8 | 47.35 / 45.70 / **56.22** |
| **2-Loss `64K`** | 844.5 / **904.2** / 540.5 | 2,474.1 / **2,591.1** / 1,537.7 | **69.99** / 62.62 / 68.88 |
| **2-Loss `256K`** | 901.7 / **914.0** / 540.5 | **2,674.0** / 2,673.1 / 1,538.0 | **120.24** / 109.20 / 102.65 |
| **2-Loss `1M`** | 917.0 / **918.0** / 538.2 | **2,726.2** / 2,707.4 / 1,519.5 | 135.87 / **166.03** / 124.45 |
| **6-Loss Split `1M`** | — | — | 36.84 / 32.60 / **49.94** |

*Key `r = 6` summary:* Both `FLAT64_R6` (`encode`: `15.30–19.00 GB/s` cold / `58.51–69.35 GB/s` warm; `2-loss`: `31.37–39.82 GB/s`, `1.56×–2.06×` ISA-L) and `SHARED16_R6` (`2-loss`: `31.80–38.65 GB/s`, `1.58×–2.00×` ISA-L) beat `512`-bit Intel ISA-L on `100%` of `1T` cold encode, 1-loss data, and 2-loss cells across `32K–1M` (`FLAT64_R6` also leads Cheetah RS on all four `1T` cold encode sizes), cutting physical `4 KiB` NVMe sectors by `-65%..-66%` (`1-loss`) and `-39%..-40%` (`2-loss` paired) at `256 KiB–1 MiB` (`-63%..-65%` / `-35%..-40%` at `64 KiB`, and `-56%` / `-35%` Flat64, `-55%` / `-40%` Shared16 at `32 KiB`). Network rebuild columns estimate effective throughput by summing measured CPU compute time and modeled network transfer time. In `8T` cold scaling, tiny `32 KiB` stripes are thread-dispatch-bound (`44–49 GB/s` vs ISA-L `56–59 GB/s`), whereas `256 KiB–1 MiB` scales strongly ahead of ISA-L up to **`299 GB/s`** (`10+6`) and **`394 GB/s`** (`24+6`, `FLAT64_R6`; `SHARED16_R6` covers `6+6..18+6`). (\*ISA-L `1-Loss Par` columns reuse the measured symmetric `1-Loss` RS reference rate.)

---

## 2. Multi-Geometry `r = 6` Scaling (`10+6`, `16+6`, `18+6`, `24+6`)

Source: [`results/lynx_r6_multigeom_9980x.csv`](../results/lynx_r6_multigeom_9980x.csv) (`420` rows, `100%` KAT PASS, cold DRAM at `S = 1 MiB`):

![Lynx r = 6 Estimated Network Rebuild and Multi-Geometry Scaling](charts/lynx_r6_network_and_multigeom.png)

| Geometry & Profile | `4K` Sectors: 1L Data / 1L Par / 2L | `1T` Cold: 1L Data / 1L Par / 2L (GB/s) | `8T` Cold: Enc / 1L Data / 2L (GB/s) | `8T` Cold: 1L Par / 6L Dec (GB/s) |
| :--- | :---: | :---: | :---: | :---: |
| **`10+6` `FLAT64_R6`** | `859` (`-66%`) / `2,560` / `1,544` (`-40%`) | **53.97** / 16.83 / **39.57** | **72.74** / **283.28** / 130.63 | 89.81 / **37.32** |
| **`10+6` `SHARED16_R6`** | `896` (`-65%`) / **`896`** / **`1,536`** (`-40%`) | 39.72 / **40.22** / 37.07 | 71.54 / 251.20 / **162.28** | **246.47** / 32.17 |
| **`16+6` `FLAT64_R6`** | `1,330` (`-68%`) / `4,096` / `2,400` (`-41%`) | **54.19** / 18.58 / 25.11 | **68.68** / **327.26** / **159.74** | 105.30 / **48.50** |
| **`16+6` `SHARED16_R6`** | **`1,280`** (`-69%`) / **`1,472`** / **`2,304`** (`-44%`) | 32.85 / **31.21** / **25.90** | 68.09 / 199.45 / 147.91 | **193.44** / 33.76 |
| **`18+6` `FLAT64_R6`** | **`1,419`** (`-69%`) / `4,608` / **`2,576`** (`-44%`) | **51.21** / 18.32 / 22.57 | **72.24** / **327.42** / 155.74 | 107.15 / **48.51** |
| **`18+6` `SHARED16_R6`** | `1,600` (`-65%`) / **`1,600`** / `2,816` (`-39%`) | 33.29 / **33.68** / **26.67** | 72.02 / 204.83 / **155.81** | **209.19** / 36.81 |
| **`24+6` `FLAT64_R6`** | **`1,890`** (`-69%`) / `6,144` / **`3,432`** (`-44%`) | **55.35** / 18.65 / **24.56** | **79.53** / **394.23** / **179.41** | 101.70 / **57.28** |

---

## 3. Core `r = 4` MDS, Wide-Stripe `64+16`, LRC & Multi-ISA Scaling

Source: unified [`results/summary/`](../results/summary/) (`run_id = lynx_v2_78eefb8_9980x`, pinned `1T`, `AVX-512+GFNI` vs. `512`-bit Intel ISA-L `v2.32.1`, Cheetah RS, and Leopard2, verified [`results/provenance_manifest.json`](../results/provenance_manifest.json), `0` hot allocs).

### 3.1 Core profiles (`AVX-512+GFNI`, `1T`)

| Stripe & Profile | Regime / Shard | Planned `4 KiB` Cut (Extents) | 1-Disk Repair (Cold / Warm) | Encode (Cold / Warm) | Plan + Enc WS (B) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`10+4` `Clay101` (`101`)** | `256 KiB` | **`2.57×`** (`<= 2` ext) | **4.73** / **15.32 GB/s** | 17.40 / **44.57 GB/s** | `162,112` |
| **`16+4` `Clay101` (`101`)** | `1 MiB` / `256K` | **`2.69×`** (`<= 2` ext) | **3.78** (`1M`) / **10.54** (`256K`) | 22.94 (`1M`) / **48.06** (`256K`) | `162,368` |
| **`64+16` `Flat-T16` (`230`)** | `256 KiB` / `64K` | **`7.37×`** (`1` ext) | **2.51** (`256K`) / **4.24** (`64K`) | 15.87 (`256K`) / **34.07** (`64K`) | `409,792` |
| **`(12,2,2)` `LRC300` / `311`** | `256 KiB` | **`1.78×`** mean (`1` ext) | **7.46 / 7.14** (cold) · **23.06 / 22.98** (warm) | 28.64 / **30.90** (cold) · **123.23 / 122.08** (warm) | `6,400` |
| **`(16,2,4)` `LRC300` (`300`)** | `256 KiB` | **`1.69×`** mean (`1` ext) | **5.41** (cold) / **18.04** (warm) | **22.56** (cold) / **40.76** (warm) | `25,152` |
| **`(20,2,3)` `LRC311` (`311`)** | `256 KiB` | **`1.79×`** mean (`2.00×` data, `1` ext) | **4.30** (cold) / **14.07** (warm) | **24.54** (cold) / **68.81** (warm) | `6,912` |
| **`(21,3,3)` `LRC312` (`312`)** | `256 KiB` | **`2.45×`** mean (`3.00×` data, `1` ext) | **5.98** (cold) / **20.20** (warm) | **25.50** (cold) / **67.16** (warm) | `6,976` |
| **`(10,3,3)` `LRC312` (`312`, `10+6` basis\*)** | `1 MiB` | **`2.50×`** data (`1,024` vs `2,560` `4K` sec) | **84.96** (cold) / **323.95** (warm) | **19.70** (cold) / **59.04** (warm) | `6,592` |
| **`(32,4,4)` `LRC300` (`300`)** | `256 KiB` | **`3.08×`** mean (`1` ext) | **5.39** (cold) / **17.98** (warm) | **23.85** (cold) / **41.28** (warm) | `25,984` |

*\*`(10,3,3)` row reports stripe-wide CPU goodput $`k S / t`$ from `bench_shootout_10plus6` (`4` helpers = `1,024` `4 KiB` sectors, `2,284.6 MB/s` cold / `2,850.1 MB/s` warm `100 GbE` effective rebuild = **`3.04×` / `2.55×`** Intel ISA-L RS, and `72.07 / 60.43 / 50.27 GB/s` warm on 5-loss / 6-loss split / 6-loss cyclic Exact-MR decode = **`1.67×–1.96×`** `LRC300(10,2,4)`).*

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

### 3.2 `512`-Bit ISA-L In-Tree & External Official SIMD Competitors (`1T`, `S = 256 KiB`, Warm)

Sources: unified [`results/summary/`](../results/summary/) (`ISAL_AUTO` `512`-bit Intel ISA-L `v2.32.1`) and [`results/external_simd/`](../results/external_simd/) (official `adslabcuhk/less` `0db57f7a` & `spool-labs/clay` `076f827b`, pinned `1T` on 9980X):

| Competitor Reference | Geometry & Configuration | ISA Tier | 1-Disk Repair (`256K` Warm) | Lynx Peer (`256K` Warm) |
| :--- | :--- | :---: | :---: | :---: |
| **Intel ISA-L RS** (`isal_cauchy_gf256`) | `10+4` / `16+4` (`α = 1`) | `512`-bit ISA-L | `7.65 / 6.17 GB/s` | **`15.32 / 10.54 GB/s`** (`2.00× / 1.71×`) |
| **Ceph-CLAY** (`ceph_clay_is_repair_msb`) | `10+4` / `12+4` | `512`-bit ISA-L | `10.38 / 9.63 GB/s` | **`15.32 GB/s`** (`10+4`, `1.48×`) |
| **5-Grp LESS** (`less_5group_incidence_gf256`) | `16+4` / `20+4` | `512`-bit ISA-L | `8.94 / 9.60 GB/s` | **`10.54 GB/s`** (`16+4`, `1.18×`) |
| **Ceph LRC** (`ceph_lrc_d_h_plus_1_0x11d`) | `(12,2,2)` / `(16,2,4)` / `(32,4,4)` | `512`-bit ISA-L | `20.69 / 15.03 / 16.50 GB/s` | **`23.06 / 18.04 / 17.98 GB/s`** (`1.09×–1.20×`) |
| **Official `adslabcuhk/less`** (`upstream / cached`) | `10+4` `α=4 w=8` · `16+4` `α=2 w=8` | `512`-bit ISA-L | `10.47 / 11.51` · `9.76 / 10.71 GB/s` | **`15.32`** (`10+4`) · **`10.54`** (`16+4`, `2.69×` cut) |
| **Official `adslabcuhk/less`** (`upstream / cached`) | `16+4` `α=4 w=16` · `20+4` `α=4 w=16` | `AVX2` (`gf-complete`) | `0.65 / 0.66` · `0.52 / 0.52 GB/s` | **`10.54 GB/s`** (`16+4`, `16.1×–16.2×`) |
| **Official `spool-labs/clay`** (`clay-codes 0.3.0`) | `10+4` / `16+4` / `10+6` MSR (`256K`) | `AVX-512+GFNI` | `4.58 / 2.89 / 6.19 GB/s` | **`15.32 / 10.54`** · **`18.06–22.10`** warm / **`4.03–5.36`** cold (`10+6` `256K`, target-shard basis; `180.6–221.0` / `40.3–53.6 GB/s` stripe-wide) |

![Clay101 Shared16 vs Intel ISA-L RS and 512-Bit ISA-L Ceph-CLAY and LESS](charts/lynx_clay101_vs_competitors.png)

![Wide-Stripe 64+16 Flat-T16 vs Cheetah RS and Leopard2](charts/lynx_wide64_vs_rs.png)

![MR-LRC Encode, Local Repair and Multi-Erasure Recovery](charts/lynx_lrc_performance.png)

![Multi-ISA Scaling Across 6 x86-64 ISAs at Uniform 256 KiB](charts/lynx_isa_scaling.png)

---

## 4. Reproducing Benchmarks & Regenerating Charts

```bash
# Regenerate all 6 charts from verified CSVs (0 UserWarnings allowed)
python3 -B -W error::UserWarning scripts/plot_lynx_benchmarks.py   --summary-dir results/summary   --manifest results/provenance_manifest.json   --lockfile bench/competitors.lock   --r6-shootout-csv results/lynx_10plus6_shootout_9980x_r6.csv   --r6-8t-csv results/lynx_10plus6_8t_9980x_r6.csv   --r6-multigeom-csv results/lynx_r6_multigeom_9980x.csv   --out-dir docs/charts

# Run fail-closed source & regression gate self-tests
python3 -B -W error scripts/verify_perf_gates.py --self-test --check-source .
```
