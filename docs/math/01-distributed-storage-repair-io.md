# 1. How many bytes does a repair read?

[Five-minute guide](../../math.md) · [Chapter index](../../math_details.md) · [Next — Clay101](02-clay-shared16-and-layouts.md)

Suppose a helper owes us bytes 0–2,047 and 6,144–8,191. Each range occupies half of a different 4 KiB sector. The decoder needs 4 KiB but the drive reads 8 KiB, possibly in one request.

Move the second range to bytes 2,048–4,095. The decoder needs the same bytes by count, but now **one sector covers both ranges**. This is why placement matters even after we have fixed the code.

[Lower bound](#what-is-the-least-a-helper-can-send) · [Rounding](#when-do-the-byte-counts-agree) · [Examples](#how-much-does-alignment-matter) · [Scheduling](#how-do-ranges-become-requests) · [Writes](#what-happens-on-a-small-write)

## What is the least a helper can send?

An MDS stripe stores $`kS`$ independent bytes on $`n=k+r`$ nodes, each holding $`S`$ bytes. Any $`k`$ nodes determine the stripe. Suppose we contact $`d`$ survivors to rebuild one node, with $`k\le d\le n-1`$.

Imagine a reader who already holds any $`k-1`$ of the helpers' entire shards. With the repaired shard the reader could reconstruct all $`kS`$ bytes. The helpers the reader already knows cannot provide new information, so the **other** $`d-k+1`$ helpers must supply at least $`S`$ bytes between them.

If every helper sends $`\beta`$ bytes, the single-failure [cut-set bound](05-vtc-integrity-and-references.md#references) at minimum storage is

```math
\begin{aligned}
(d-k+1)\beta &\ge S,\\
B_{\min}(d)&=\frac{dS}{d-k+1}.
\end{aligned}
```

Unequal transmissions obey the same total lower bound. Average the inequality over all subsets of $`d-k+1`$ helpers. Each helper's contribution appears in a fraction $`(d-k+1)/d`$ of the subsets.

The argument assumes no side information beyond the stored shards. It ignores indivisible symbols and physical I/O.

Contacting all survivors gives $`B_{\min}=(n-1)S/r`$. A minimum-storage regenerating (MSR) code attains the bound for its specified helper count. This is a useful reference for the coupled codes in Lynx.

| Stripe | All-helper lower bound | Lynx single-repair reads, in shards |
| --- | ---: | --- |
| `16+4` | 19/4 = 4.75 | Clay101 averages 5.95 over 20 targets |
| `10+6` | 15/6 = 2.5 | Shared16 reads 3.5 from 13 helpers |
| `64+16` | 79/16 = 4.9375 | Flat-T16 reads 139/16 from 79 helpers |

For Shared16 the tighter comparison at $`d=13`$ is $`13/4=3.25`$ shards. Twelve helpers send a quarter shard and one sends a half. The extra quarter supplies [coupled symbols on a shared coordinate](06-clay-r6-exact-mds.md).

A [local reconstruction code](04-lrc-sumrank-and-cauchy.md) can read fewer than $`k`$ helpers. Its failure guarantee depends on the locations of the erasures, so the premise about *any* $`k`$ survivors does not apply.

## When do the byte counts agree?

First distinguish the requested payload $`S_0`$ from the stored shard size $`S`$. With the profile's minimum $`m`$ and multiple $`b`$, `lynx_round_shard_bytes` computes

```math
S=b\left\lceil\frac{\max(S_0,m)}{b}\right\rceil .
```

The [size grid](../USAGE.md#which-geometries-fit) is algebraic. For example, `105` accepts multiples of 2 KiB, but 16 equal planes land on sector boundaries for **multiples of 64 KiB**. The diagonal layout of `230` requires that larger grid even for plan creation.

For the next calculation assume aligned shard bases, one contiguous region per shard, no cache and no extra gaps read to meet request limits. Let $`Q`$ be the sector size and $`I=[a,b)`$ a nonempty interval in bytes. Outward rounding yields

```math
A_Q(I)=
\left[Q\left\lfloor\frac aQ\right\rfloor,\;
      Q\left\lceil\frac bQ\right\rceil\right).
```

Take the union **on each helper** before adding lengths. Two ranges in the same sector cost one sector, whereas the same offset on two helpers costs two.

```math
\begin{aligned}
B_{\rm logical}&=\sum_i\left\lvert\bigcup_{I\in\mathcal R_i}I\right\rvert,\\
B_Q&=\sum_i\left\lvert\bigcup_{I\in\mathcal R_i}A_Q(I)\right\rvert .
\end{aligned}
```

The volumes agree precisely when each helper's union consists of complete sectors. Alignment of every individual plane is sufficient. It is also necessary if *any one plane* must be readable in isolation without overread.

- For uniform planes of length $`L=S/\alpha`$, check $`Q\mid L`$.
- For Flat64, check $`Q\mid\gcd(L_6,L_4)`$. The two lengths follow from the [component split](06-clay-r6-exact-mds.md).
- For an LRC helper sending a full shard, check $`Q\mid S`$.

The model counts bytes requested at the block interface. An SSD may move a different number of bytes internally.

## How much does alignment matter?

Take $`Q=4096`$ and `10+6` Shared16. Each single repair needs 56 planes. With 32 KiB shards the planes are 2 KiB each.

Rebuilding node 0 needs 112 KiB of useful bytes but fetches **36 sectors, or 144 KiB**, in 20 requests. With 64 KiB shards it needs 224 KiB and fetches exactly 224 KiB.

Even a plane *larger* than a sector can cause overread. With 68 KiB shards and 16 planes, $`L=4352`$ bytes. The second plane starts 256 bytes into a sector.

To compare with reading $`k`$ whole payloads, divide by the **mean read volume**, weighting each possible failed node equally. The benchmark tables call these ratios cuts or read reductions.

```math
\begin{aligned}
C_{\rm logical}&=\frac{kS_0}{\overline B_{\rm logical}},\\
C_{\rm physical}&=\frac{kS_0}{\overline B_Q},\\
C_{\rm stored}&=\frac{kS}{\overline B_Q}.
\end{aligned}
```

The following comparisons use the default layouts and no padding. The 68 KiB column illustrates the misalignment by querying `lynx_schedule_info` for each failure.

| Code | Logical reduction | 4 KiB shards | 68 KiB shards | 256 KiB shards |
| --- | ---: | ---: | ---: | ---: |
| Clay101 `10+4` | 2.57× | 0.77× | 1.94× | 2.57× |
| Clay101 `16+4` | 2.69× | 0.84× | 2.07× | 2.69× |
| Shared16 `10+6` | 2.86× | 0.77× | 2.07× | 2.86× |
| Flat-T16 `64+16` | 7.37× | 0.81× | 4.99× | 7.37× |
| LRC `(12,2,2)` | 1.78× | 1.78× | 1.78× | 1.78× |

At 4 KiB per shard each participating helper sends at least one full sector. For example, Clay101 at `16+4` contacts 19 helpers so the ratio drops to $`16/19`$. For this object size, [locality](04-lrc-sumrank-and-cauchy.md) can save more than a fine subdivision of each shard.

<details>
<summary>How do target selection and plane count change the result?</summary>

On `10+6` Flat64 with 256 KiB shards the ten data targets need 169–219 sectors, averaging 207.8. A parity target costs 640. With 1 MiB shards, the corresponding data mean is 815.8 sectors and a parity target costs 2,560.

| Shard size | Data-only reduction | All-target reduction | Worst target |
| --- | ---: | ---: | ---: |
| 256 KiB | 3.08× | 1.73× | 1.00× |
| 1 MiB | 3.14× | 1.74× | 1.00× |

For comparison, an all-helper `16+4` CLAY construction with a separate base-four coordinate for each of five groups has $`4^5=1024`$ planes. At 1 MiB each plane holds 1 KiB.

Selecting one value of the fastest-changing digit in linear order picks one plane per sector. All 19 helpers then read their whole shard.

See the [sector tables](../benchmark_tables.md#how-many-sectors-will-the-drives-read) and [six-parity target measurements](../BENCHMARKS.md#which-106-code-should-i-time).

</details>

## How do ranges become requests?

In physical plane order let $`m_j`$ be 1 when a helper must send plane $`j`$ and 0 otherwise. Each transition from 0 to 1 starts a run. Before rounding or splitting, the number of extents is

```math
R=m_0+\sum_{j=1}^{\alpha-1}m_j(1-m_{j-1}).
```

For example, `00110110` requests four planes in two runs. A permutation can change this count while leaving the number of selected planes unchanged. [Shared-Rotate](02-clay-shared16-and-layouts.md) uses that freedom.

The [I/O coalescer](../../src/io/lynx_io_coalescer.cpp) translates the algebra into a request list.

1. Merge adjacent or overlapping logical ranges by node and role. These are the schedule's `exact` ranges.
2. Subtract resident bytes, map the rest into device regions and round outward. Merge intervals that overlap.
3. Bridge gaps if needed to meet an extent limit and split transfers that exceed the region limit. The `sources` array includes both physical reads and resident bytes.
4. Build the `map` from source offsets back to exact ranges. The equations only consume the required bytes, even when a read includes neighbors.

With a null policy or `LYNX_IO_EXACT`, the base alignment is 1. With `LYNX_IO_DEVICE` the requested sector size defaults to 4 KiB. The [API](../../src/api/lynx_api.cpp) caps it at the largest power of two dividing $`S`$.

A region can raise the effective alignment with `offset_align`. The aligned interval must fit inside the accessible device bounds.

Use the schedule totals for fragmented or cached storage. The returned `physical_bytes` includes any extra gap reads. `cached_bytes` counts useful bytes served from memory.

[Setting prices and budgets](../USAGE.md#how-do-i-choose-helpers) · [Submitting reads](../USAGE.md#how-do-i-submit-reads)

## What happens on a small write?

Suppose we change a single 4 KiB sector of data node 0. For a linear code, encoding the XOR difference between the old and new data gives the parity difference. Let $`b_P`$ count the parity sectors that contain a nonzero difference.

The following examples use 1 MiB shards and default layouts. Start with a zero stripe, fill the specified sector with byte `01`, encode and count the changed parity sectors. The first column of counts uses the same position as the [overwrite benchmark](../../results/summary/axis4_overwrite_summary.csv) for its supported geometries.

| Code | First sector | Sector at 64 KiB | Parity drives touched |
| --- | ---: | ---: | ---: |
| Clay101 `10+4` | 7 | 14 | 4 |
| Clay101 `16+4` | 7 | 11 | 4 |
| Shared16 `10+6` | 27 | 27 | 6 |
| Flat64 `10+6` | 6 | 6 | 6 |
| Flat-T16 `64+16` | 31 | 31 | 16 |
| LRC `(12,2,2)` | 3 | 3 | 3 |
| LRC `(20,2,3)` or `(21,3,3)` | 4 | 4 | 4 |
| LRC `(16,2,4)` or `(32,4,4)` | 5 | 5 | 5 |

In a local code one local parity and each of the $`r`$ globals change, so $`b_P=r+1`$. A coupling between planes can change several sectors on one parity drive.

Even Flat64's six-sector example depends on position. Moving the write to offset 168 KiB changes **seven** sectors.

Divide $`b_P`$ by the total number of parity drives to compare with a scheme that writes once to each. Divide it by the number of drives actually touched to measure the extra writes *on those drives*. Neither ratio accounts for journaling or device-internal amplification.

`lynx_xor_diff` computes the bytewise difference. Your application still needs to calculate and persist the new parity and update any affected integrity metadata.

[Next — How Clay101 couples planes](02-clay-shared16-and-layouts.md)
