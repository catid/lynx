# How fast can Lynx rebuild a shard?

Data drive 0 fails in a `10+6` stripe with 1 MiB shards. On one core of an AMD Ryzen Threadripper 9980X, Flat64 took **185.406 µs** to reconstruct the missing shard from cold memory. What speed should you quote?

| Question | Calculation | Result |
| --- | --- | ---: |
| How much user data did the stripe represent per second? | 10 MiB / 185.406 µs | **56.56 GB/s** |
| How many bytes did the CPU rebuild per second? | 1 MiB / 185.406 µs | **5.656 GB/s** |
| What if the reads first cross one 100 GbE link? | 1 MiB / (281.477 + 185.406) µs | **2,245.9 MB/s** |

The third line is an estimate. The plan calls for 859 sectors of 4 KiB each. Sending 3,518,464 bytes at 12,500 bytes/µs accounts for the extra 281.477 µs.

[Six parities](#which-106-code-should-i-time) · [Network](#when-do-read-savings-pay-off) · [Eight threads](#when-do-eight-threads-help) · [Local repair](#what-if-i-can-use-local-parity) · [Wider stripes](#does-the-result-carry-over-to-wider-stripes) · [Other profiles](#how-do-the-other-profiles-compare) · [Detailed tables](benchmark_tables.md) · [Reproduction](../bench/README.md)

## Which 10+6 code should I time?

At 1 MiB per shard, `FLAT64_R6` (`106`) reads 859 sectors to rebuild data node 0 and `SHARED16_R6` (`105`) reads 896. For parity node 12 the same codes read **2,560 and 896**. Both codes can recover any six lost nodes.

The [one-thread CSV](../results/lynx_10plus6_shootout_9980x_r6.csv) measures CPU time in memory. These tables use **stripe GB/s** throughout the six-parity comparisons. Divide by ten for the output rate of one rebuilt shard, or multiply by 2/10 for the combined output rate of a pair.

- **Data**, **parity** and **pair** mean nodes `{0}`, `{12}` and `{0,1}`. Node numbers start at zero. Read counts refer to those exact failures.
- **ISA-L** shows the faster of unchunked and best chunked Reed–Solomon (RS). **Cheetah** shows the faster of direct and automatic RS. Each choice is independent per row.
- A dash means the measurement is absent. Neither RS implementation has a separate parity-repair row here. Encode counts input sectors only.

### Cold memory, one thread

| Job | Shard | 106 | 105 | ISA-L | Cheetah | Sectors · 106 / 105 / ISA-L |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Encode | 32 KiB | 14.92 | 14.61 | 12.86 | 13.95 | 80 / 80 / 80 |
| Encode | 64 KiB | 17.78 | 13.56 | 12.07 | 17.61 | 160 / 160 / 160 |
| Encode | 256 KiB | 18.52 | 13.63 | 12.04 | 18.21 | 640 / 640 / 640 |
| Encode | 1 MiB | 18.80 | 13.59 | 11.89 | 18.68 | 2,560 / 2,560 / 2,560 |
| Data | 32 KiB | 42.55 | 39.42 | 20.67 | 22.29 | 35 / 36 / 80 |
| Data | 64 KiB | 46.98 | 40.12 | 19.74 | 23.45 | 59 / 56 / 160 |
| Data | 256 KiB | 53.41 | 40.73 | 19.45 | 23.30 | 219 / 224 / 640 |
| Data | 1 MiB | 56.56 | 40.96 | 18.93 | 23.13 | 859 / 896 / 2,560 |
| Parity | 32 KiB | 18.74 | 39.95 | — | — | 80 / 36 / — |
| Parity | 64 KiB | 19.02 | 40.07 | — | — | 160 / 56 / — |
| Parity | 256 KiB | 19.70 | 40.41 | — | — | 640 / 224 / — |
| Parity | 1 MiB | 19.68 | 41.21 | — | — | 2,560 / 896 / — |
| Pair | 32 KiB | 31.19 | 31.25 | 20.25 | 16.58 | 52 / 48 / 80 |
| Pair | 64 KiB | 35.07 | 33.78 | 19.93 | 16.55 | 104 / 96 / 160 |
| Pair | 256 KiB | 38.96 | 37.10 | 19.80 | 16.53 | 392 / 384 / 640 |
| Pair | 1 MiB | 39.61 | 37.65 | 19.59 | 16.23 | 1,544 / 1,536 / 2,560 |

For the pair, Flat64 reached 1.54×–2.02× ISA-L and Shared16 reached 1.54×–1.92×. At 64 KiB Shared16 reads eight fewer sectors for the pair, yet Flat64 takes less CPU time. The number of equations matters too.

![Cold 10+6 stripe goodput and input sectors for one and eight threads](charts/lynx_r6_shootout.png)

<details>
<summary>What changes when the stripe stays in cache?</summary>

The [one-thread driver](../bench/adapters/bench_shootout_10plus6.cpp) reuses one stripe for warm measurements. Cold measurements rotate through at least 512 MiB of input stripes.

The R6 repair timer covers binding the buffers and running a prepared repair with trusted inputs. It excludes building the schedule, reading disks and checking digests.

Flat64 encode spans 14.92–18.80 GB/s cold and 56.12–66.74 GB/s warm. Cheetah leads warm encode at the three largest sizes.

| Job | Shard | 106 | 105 | ISA-L | Cheetah |
| --- | --- | ---: | ---: | ---: | ---: |
| Encode | 32 KiB | 62.71 | 18.23 | 44.53 | 61.65 |
| Encode | 64 KiB | 56.12 | 26.72 | 38.65 | 71.16 |
| Encode | 256 KiB | 59.49 | 26.34 | 38.22 | 72.40 |
| Encode | 1 MiB | 66.74 | 26.26 | 32.93 | 70.24 |
| Data | 32 KiB | 196.07 | 169.31 | 166.20 | 148.55 |
| Data | 64 KiB | 217.85 | 192.61 | 160.93 | 135.97 |
| Data | 256 KiB | 224.78 | 185.81 | 106.97 | 106.75 |
| Data | 1 MiB | 221.17 | 172.01 | 108.54 | 106.15 |
| Parity | 32 KiB | 119.90 | 169.42 | — | — |
| Parity | 64 KiB | 116.15 | 192.05 | — | — |
| Parity | 256 KiB | 97.22 | 186.44 | — | — |
| Parity | 1 MiB | 96.51 | 175.70 | — | — |
| Pair | 32 KiB | 109.52 | 150.95 | 131.07 | 108.25 |
| Pair | 64 KiB | 113.17 | 173.86 | 134.58 | 101.87 |
| Pair | 256 KiB | 123.00 | 136.22 | 84.65 | 87.59 |
| Pair | 1 MiB | 126.09 | 151.24 | 92.24 | 77.95 |

</details>

## When do read savings pay off?

Suppose all helpers share one bottleneck and every sector crosses it. Add the transfer time at line rate to the **cold one-thread** CPU time, then divide the bytes restored by that sum. This model allows no overlap and omits disk latency, protocol overhead, verification and writes to the replacement drive.

The unit below is **MB/s of rebuilt data**, counting both outputs for a pair. At 1 MiB per shard, Flat64's data repair reaches 2.98× ISA-L at both link speeds. Shared16 has the higher parity rebuild rate.

| Loss | Shard | 25 GbE · 106 / 105 / ISA-L | 100 GbE · 106 / 105 / ISA-L |
| --- | --- | ---: | ---: |
| Data | 32 KiB | 611.6 / 590.4 / 271.5 | 1,709.4 / 1,629.5 / 778.9 |
| Data | 64 KiB | 718.0 / 730.3 / 269.8 | 1,969.0 / 1,889.5 / 765.4 |
| Data | 256 KiB | 779.9 / 732.3 / 269.2 | 2,169.2 / 1,903.0 / 761.0 |
| Data | 1 MiB | 799.6 / 733.1 / 268.2 | 2,245.9 / 1,907.9 / 752.9 |
| Parity | 32 KiB | 267.8 / 591.6 / — | 749.8 / 1,638.5 / — |
| Parity | 64 KiB | 268.4 / 730.2 / — | 754.2 / 1,888.4 / — |
| Parity | 256 KiB | 269.7 / 731.3 / — | 764.8 / 1,895.9 / — |
| Parity | 1 MiB | 269.7 / 733.9 / — | 764.4 / 1,913.2 / — |
| Pair | 32 KiB | 833.1 / 892.9 / 541.4 | 2,379.3 / 2,500.0 / 1,545.7 |
| Pair | 64 KiB | 845.6 / 902.5 / 540.3 | 2,484.0 / 2,577.3 / 1,536.5 |
| Pair | 256 KiB | 902.2 / 913.4 / 539.8 | 2,678.5 / 2,668.2 / 1,532.5 |
| Pair | 1 MiB | 916.4 / 915.1 / 539.0 | 2,721.3 / 2,682.5 / 1,526.3 |

The [pipeline estimates](benchmark_tables.md#what-if-disk-network-and-cpu-overlap) in the summary data use a different model with disk service, RPC overhead and overlap.

## When do eight threads help?

With 32 or 64 KiB shards, ISA-L beats both R6 codes on cold data and pair repairs in the [eight-thread run](../results/lynx_10plus6_8t_9980x_r6.csv). Small jobs leave less work per thread to cover dispatch costs. The right panel groups results by the thread count recorded in the CSV. It does not measure how many workers each library kept busy. At 1 MiB, eight threads reach **282.52 GB/s** on Flat64 data repair, or **28.25 GB/s of reconstructed bytes**.

Here are the cold **stripe GB/s** against the CSV's `isal_rs_8t_best_(10+6)`. Six split loses three data nodes on each side of the stripe, `{0,1,2,5,6,7}`. For that failure, ISA-L is fastest among these three codes at every size.

| Job | Shard | 106 | 105 | ISA-L |
| --- | --- | ---: | ---: | ---: |
| Encode | 32 KiB | 29.91 | 21.96 | 57.31 |
| Encode | 64 KiB | 41.13 | 33.63 | 65.77 |
| Encode | 256 KiB | 66.06 | 53.18 | 68.50 |
| Encode | 1 MiB | 73.22 | 71.98 | 47.05 |
| Data | 32 KiB | 50.57 | 53.73 | 71.13 |
| Data | 64 KiB | 72.46 | 83.68 | 101.61 |
| Data | 256 KiB | 181.15 | 167.69 | 124.06 |
| Data | 1 MiB | 282.52 | 252.84 | 150.63 |
| Parity | 32 KiB | 42.39 | 53.20 | — |
| Parity | 64 KiB | 56.08 | 82.94 | — |
| Parity | 256 KiB | 99.38 | 165.78 | — |
| Parity | 1 MiB | 116.44 | 243.44 | — |
| Pair | 32 KiB | 48.47 | 50.27 | 73.21 |
| Pair | 64 KiB | 67.11 | 62.86 | 76.00 |
| Pair | 256 KiB | 112.29 | 111.77 | 108.88 |
| Pair | 1 MiB | 130.21 | 158.88 | 123.34 |
| Six split | 32 KiB | 19.69 | 14.12 | 49.80 |
| Six split | 64 KiB | 26.72 | 22.85 | 43.11 |
| Six split | 256 KiB | 37.97 | 31.73 | 49.57 |
| Six split | 1 MiB | 38.38 | 32.26 | 50.16 |

<details>
<summary>What happens on eight threads with a warm stripe?</summary>

At 256 KiB ISA-L repairs one data shard at 622.12 stripe GB/s, ahead of both R6 profiles. At 1 MiB the two R6 profiles are faster on single data repair. ISA-L still leads the pair repair.

| Job | Shard | 106 | 105 | ISA-L |
| --- | --- | ---: | ---: | ---: |
| Encode | 32 KiB | 40.87 | 30.76 | 89.12 |
| Encode | 64 KiB | 59.54 | 52.23 | 134.96 |
| Encode | 256 KiB | 112.41 | 128.55 | 251.32 |
| Encode | 1 MiB | 107.31 | 163.01 | 236.45 |
| Data | 32 KiB | 68.25 | 76.02 | 126.09 |
| Data | 64 KiB | 118.01 | 136.83 | 243.38 |
| Data | 256 KiB | 379.77 | 333.02 | 622.12 |
| Data | 1 MiB | 858.22 | 812.91 | 653.56 |
| Parity | 32 KiB | 84.24 | 75.48 | — |
| Parity | 64 KiB | 148.13 | 136.47 | — |
| Parity | 256 KiB | 387.64 | 338.84 | — |
| Parity | 1 MiB | 562.90 | 823.12 | — |
| Pair | 32 KiB | 77.90 | 68.22 | 122.14 |
| Pair | 64 KiB | 137.62 | 100.10 | 224.58 |
| Pair | 256 KiB | 345.65 | 192.61 | 563.54 |
| Pair | 1 MiB | 537.48 | 486.76 | 571.18 |
| Six split | 32 KiB | 25.94 | 23.14 | 92.72 |
| Six split | 64 KiB | 38.78 | 38.13 | 147.09 |
| Six split | 256 KiB | 67.19 | 46.72 | 283.28 |
| Six split | 1 MiB | 47.22 | 49.10 | 293.20 |

</details>

## What if I can use local parity?

Keep ten data shards and sixteen drives. Profile `300` uses two local and four global parities. Profile `312` uses three of each.

Their [failure budgets](../codec_details.md#2-what-if-two-neighbors-fail) depend on which groups are hit. Only the MDS codes in this comparison guarantee **every** six-node failure.

With `312` and 1 MiB shards, the four local peers of data node 0 supply 1,024 sectors. The 100 GbE model gives **2,296.6 MB/s cold** and **2,851.0 MB/s warm**, against ISA-L's 752.9 and 1,120.9 MB/s. At 25 GbE, the cold result of 716.6 MB/s trails both R6 codes because of the extra reads.

The following **one-thread stripe GB/s** include three larger failures. The [driver](../bench/adapters/bench_shootout_10plus6.cpp) uses the LRC engine directly and requests `LYNX_FULL` for the R6 five- and six-node decodes.

- **Five** removes `{0,1,2,5,6}`.
- **Six split** adds node 7.
- **Six cyclic** removes `{3,6,7,10,12,13}`, including parity.

| Code | Cache | Encode | Data | Pair | Five | Six split | Six cyclic |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 106 | cold | 18.80 | 56.56 | 39.61 | 6.93 | 6.60 | 7.50 |
| 105 | cold | 13.59 | 40.96 | 37.65 | 4.17 | 4.90 | 3.38 |
| ISA-L | cold | 11.89 | 18.93 | 19.59 | 13.25 | 11.80 | 13.42 |
| Cheetah | cold | 18.68 | 23.13 | 16.23 | 13.17 | 20.79 | — |
| 300 | cold | 14.66 | 72.70 | 23.35 | 12.38 | 14.31 | 11.94 |
| 312 | cold | 19.81 | 86.63 | 25.97 | 17.11 | 16.06 | 15.95 |
| 106 | warm | 66.74 | 221.17 | 126.09 | 12.52 | 11.77 | 16.93 |
| 105 | warm | 26.26 | 172.01 | 151.24 | 6.65 | 6.69 | 4.98 |
| ISA-L | warm | 32.93 | 108.54 | 92.24 | 60.24 | 49.06 | 62.30 |
| Cheetah | warm | 70.24 | 106.15 | 77.95 | 52.43 | 69.52 | — |
| 300 | warm | 45.23 | 222.10 | 80.59 | 36.64 | 37.09 | 28.21 |
| 312 | warm | 59.72 | 325.15 | 104.09 | 75.86 | 63.09 | 51.26 |

On these three warm multi-loss patterns, `312` is 2.07×, 1.70× and 1.82× as fast as `300`. Cheetah leads the warm six-split case, and ISA-L leads warm six-cyclic. The one-node ranking alone would miss both results.

<details>
<summary>Do the local codes also benefit from eight threads?</summary>

For the same 1 MiB shards, the [eight-thread CSV](../results/lynx_10plus6_8t_9980x_r6.csv) includes encode, one data loss, a pair and the six-split case. Each Cheetah cell uses the faster of `AUTO` and `DIRECT`. The figures still count **stripe GB/s**. For example, `312` at 364.94 GB/s cold restores one shard at 36.49 GB/s.

| Code | Cache | Encode | Data | Pair | Six split |
| --- | --- | ---: | ---: | ---: | ---: |
| 106 | cold | 73.22 | 282.52 | 130.21 | 38.38 |
| 105 | cold | 71.98 | 252.84 | 158.88 | 32.26 |
| ISA-L | cold | 47.05 | 150.63 | 123.34 | 50.16 |
| Cheetah | cold | 18.74 | 23.27 | 16.23 | 21.19 |
| 300 | cold | 53.60 | 272.73 | 116.12 | 60.16 |
| 312 | cold | 64.17 | 364.94 | 134.73 | 73.35 |
| 106 | warm | 107.31 | 858.22 | 537.48 | 47.22 |
| 105 | warm | 163.01 | 812.91 | 486.76 | 49.10 |
| ISA-L | warm | 236.45 | 653.56 | 571.18 | 293.20 |
| Cheetah | warm | 38.61 | 101.79 | 70.43 | 33.95 |
| 300 | warm | 315.84 | 1,975.46 | 490.86 | 224.44 |
| 312 | warm | 435.71 | 2,316.27 | 592.52 | 358.44 |

The six-split pattern touches both local groups in `300` and all three in `312`. Each code uses all its global checks. A six-node failure that misses a group would exceed its budget.

</details>

## Does the result carry over to wider stripes?

The [stripe-width run](../results/lynx_r6_multigeom_9980x.csv) times each geometry separately. To measure scaling for `10+6` Flat64 data repair in this run, compare 55.23 GB/s with one thread to 303.48 with eight. The 56.56 and 282.52 figures above come from the dedicated `10+6` runs.

These tables use **cold 1 MiB shards**, 4 KiB sectors and stripe GB/s. At `24+6` only Flat64 is supported. A 357.09 GB/s data repair there restores 357.09 / 24 ≈ 14.88 GB/s of missing bytes.

### One thread across stripe widths

| Stripe | Profile | Sectors · data / parity / pair | Encode | Data | Parity | Pair | Six split |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10+6 | 106 | 859 / 2,560 / 1,544 | 17.08 | 55.23 | 19.40 | 40.29 | 6.67 |
| 10+6 | 105 | 896 / 896 / 1,536 | 13.62 | 41.16 | 41.02 | 37.66 | 4.86 |
| 16+6 | 106 | 1,330 / 4,096 / 2,400 | 14.73 | 57.69 | 21.47 | 27.63 | 7.53 |
| 16+6 | 105 | 1,280 / 1,472 / 2,304 | 11.36 | 33.29 | 31.77 | 25.75 | 5.08 |
| 18+6 | 106 | 1,419 / 4,608 / 2,576 | 13.96 | 51.87 | 20.78 | 23.99 | 4.51 |
| 18+6 | 105 | 1,600 / 1,600 / 2,816 | 12.87 | 34.12 | 34.34 | 25.88 | 5.42 |
| 24+6 | 106 | 1,890 / 6,144 / 3,432 | 15.34 | 55.66 | 21.38 | 25.58 | 11.14 |

### Eight threads across stripe widths

| Stripe | Profile | Encode | Data | Parity | Pair | Six split |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 10+6 | 106 | 75.14 | 303.48 | 107.57 | 135.62 | 37.90 |
| 10+6 | 105 | 70.81 | 253.02 | 234.65 | 165.30 | 32.34 |
| 16+6 | 106 | 70.49 | 345.47 | 128.43 | 172.74 | 45.54 |
| 16+6 | 105 | 69.23 | 201.81 | 194.32 | 142.62 | 32.66 |
| 18+6 | 106 | 70.86 | 320.51 | 126.60 | 160.27 | 28.68 |
| 18+6 | 105 | 74.75 | 207.81 | 211.35 | 149.25 | 35.30 |
| 24+6 | 106 | 76.28 | 357.09 | 123.54 | 179.76 | 63.09 |

![Estimated 10+6 rebuild rates and measured cold throughput for 10, 16, 18 and 24 data shards](charts/lynx_r6_network_and_multigeom.png)

At `16+6` Shared16 reads fewer sectors in all three cases. Flat64 still reconstructs the tested data node faster. If your workload mixes parity and data repairs, [ask the planner](USAGE.md#how-much-will-i-read) about each target before predicting a fleet average.

## How do the other profiles compare?

**The repair unit changes here.** The [summary CSVs](../results/summary/) count output bytes for repair and input data bytes for encode. The following results use 256 KiB shards, one thread and AVX-512+GFNI. Both rates are GB/s, cold first.

Read reduction divides `k` whole shards by the mean planned 4 KiB read volume across **all** single failures. The CPU repair column times **data node 0**.

For example, `312` reads seven shards for a data repair, a 3× reduction. A global parity rebuild can read all 21, pulling the all-target reduction down to 2.45×.

| Profile · stripe | Read reduction | Max ranges per helper | Repair · cold / warm | Encode · cold / warm |
| --- | ---: | ---: | ---: | ---: |
| 101 · 10+4 | 2.57× | 2 | 4.68 / 17.51 | 16.68 / 45.14 |
| 101 · 16+4 | 2.69× | 2 | 3.82 / 9.66 | 20.50 / 42.77 |
| 230 · 64+16 | 7.37× | 1 | 2.48 / — | 14.68 / — |
| 300 · (12,2,2) | 1.78× | 1 | 7.60 / 22.98 | 28.87 / 122.84 |
| 300 · (16,2,4) | 1.69× | 1 | 5.36 / 18.10 | 22.41 / 40.21 |
| 300 · (32,4,4) | 3.08× | 1 | 5.32 / 17.40 | 23.71 / 61.05 |
| 311 · (12,2,2) | 1.78× | 1 | 7.47 / 23.02 | 29.12 / 122.36 |
| 311 · (20,2,3) | 1.79× | 1 | 4.31 / 14.36 | 25.65 / 68.66 |
| 312 · (21,3,3) | 2.45× | 1 | 5.76 / 20.29 | 23.64 / 64.77 |

Warm results are available only for selected working sets. At **64 KiB**, `64+16` repairs at 4.41 GB/s and encodes at 32.78 GB/s warm. At **1 MiB**, `16+4` repairs at 3.81 GB/s and encodes at 23.18 GB/s cold.

The [detailed tables](benchmark_tables.md) cover parity and pair failures, overwrite cost, authentication and [plan plus workspace size](benchmark_tables.md#how-much-memory-should-i-reserve).

### What about Reed–Solomon, CLAY and LESS?

These are warm, one-thread, 256 KiB single-data-shard results in **rebuilt GB/s**. The [in-tree comparisons](../bench/README.md#which-implementations-am-i-comparing) time ISA-L implementations of the stated algorithms. Full Ceph services, storage and network stacks are outside the measurement.

| Stripe | Lynx | Other implementation | Other GB/s | Lynx / other |
| --- | ---: | --- | ---: | ---: |
| 10+4 | 17.51 | Intel ISA-L RS | 7.84 | 2.23× |
| 10+4 | 17.51 | Ceph-CLAY repair | 10.23 | 1.71× |
| 16+4 | 9.66 | Intel ISA-L RS | 6.04 | 1.60× |
| 16+4 | 9.66 | Five-group LESS | 8.70 | 1.11× |
| (12,2,2) · 300 | 22.98 | Ceph LRC | 20.71 | 1.11× |
| (16,2,4) · 300 | 18.10 | Ceph LRC | 15.06 | 1.20× |
| (32,4,4) · 300 | 17.40 | Ceph LRC | 13.60 | 1.28× |

![Clay101 and ISA-L comparisons at 10+4 and 16+4, including physical reads](charts/lynx_clay101_vs_competitors.png)

<details>
<summary>How do the upstream implementations compare?</summary>

These [external results](../results/external_simd/) are separate runs. Each entry uses `output_bytes / total_cpu_ns` from a warm one-thread `repair_single` observation with 256 KiB requested per shard. The [LESS adapter](../bench/adapters/bench_adapter_less_official.cpp) reports both the upstream path and a path with a cached repair plan.

| Stripe | LESS field bits | Backend | Upstream GB/s | Plan cached GB/s |
| --- | ---: | --- | ---: | ---: |
| 10+4 | 8 | ISA-L | 10.47 | 11.51 |
| 12+4 | 8 | ISA-L | 12.71 | 14.28 |
| 16+4 | 8 | ISA-L | 9.76 | 10.71 |
| 16+4 | 16 | AVX2 | 0.65 | 0.66 |
| 20+4 | 16 | AVX2 | 0.52 | 0.52 |

For `16+4`, both 8-bit LESS results exceed Clay101's 9.66 GB/s. Using the 16-bit comparison alone would give a misleading picture.

The [spool-labs/clay runner](../bench/external/spool_clay_runner/src/main.rs) reports the following AVX-512+GFNI results. The `10+6` six-way split rounds the effective shard up to 262,656 bytes.

| Stripe | Helpers | Split | Rebuilt GB/s |
| --- | ---: | ---: | ---: |
| 10+4 | 13 | 4 | 4.58 |
| 16+4 | 19 | 4 | 2.89 |
| 20+4 | 23 | 4 | 1.00 |
| 10+6 | 15 | 6 | 6.19 |
| 10+6 | 13 | 4 | 4.34 |

To compare the `10+6` rows on the same output basis, divide the dedicated 256 KiB data-repair measurements by ten. Shared16 gives **18.58 GB/s warm** and **4.07 cold**. Flat64 gives **22.48 warm** and **5.34 cold**.

</details>

### Where does the wide code save work?

For `64+16`, Flat-T16 (`230`) reads 8.6875 shards in total, one range from each of 79 helpers. The cold 256 KiB run measured 2.48 GB/s on Lynx, 0.388 on Cheetah and 0.362 on Leopard2. The Leopard2 comparison covers lost data only.

![Wide-stripe single data repair, cold CPU rates and planned bytes](charts/lynx_wide64_vs_rs.png)

### What does locality buy?

Two failures in different groups can each use local XOR. Two in the same group need additional equations. The [failure sets](benchmark_tables.md#which-nodes-failed) explain why a multi-loss bar can represent a different number of outputs for each geometry.

![LRC encode, local repair and multi-node decode by geometry](charts/lynx_lrc_performance.png)

For profile `312` at `(21,3,3)`, the [adapter](../bench/adapters/bench_adapter_lynx.cpp) removes **four nodes** `{0,1,7,24}`. With 256 KiB shards the cold decode restores 4 × 262,144 = 1,048,576 bytes in [212,506 ns](../results/summary/axis2_rebuild_walltime_summary.csv), or **4.93 GB/s**.

### Does a wider vector always help?

For warm `10+4` encode, AVX2+GFNI reached 37.19 GB/s, ahead of AVX-512 without GFNI at 31.77. AVX-512+GFNI reached 45.14. [How Lynx uses SIMD](../simd_details.md) explains why the multiplication instruction matters as well as the register width.

![Six x86 backends on warm encode and cold single data repair at 256 KiB](charts/lynx_isa_scaling.png)

## How can I check a number?

Use the [table key](benchmark_tables.md) to locate the operation, size, cache setting, backend and units. The [provenance manifest](../results/provenance_manifest.json) records the summary run, seed, host, commands, file hashes and allocation checks. The dedicated six-parity CSVs and external runs are separate inputs.

Follow the [six-chart recipe](../bench/README.md#how-do-i-verify-the-published-data-and-plot-the-six-charts) to verify the published inputs and regenerate the figures. To predict a real rebuild, price the actual schedule's reads, device queueing, transfer and target writes on your machines. All rates here use decimal GB and MB, and shard sizes use binary KiB and MiB.
