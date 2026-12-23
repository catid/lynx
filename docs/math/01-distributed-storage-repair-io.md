# Chapter 1: Distributed Storage Repair I/O & 4 KiB Coalescing

> **Navigation:** [5-Min Overview](../../math.md) · [Chapter Index](../../math_details.md) · [Next: Ch. 2](02-clay-shared16-and-layouts.md)

> [!NOTE]
> **What you'll learn in this chapter:** Why logical MSR repair bandwidth diverges sharply from planned `4 KiB` physical NVMe sector I/O, profile shard-size alignment rules, the exact $`4096 \mid L`$ zero-overread condition, helper extent count $`R`$, three-level NVMe I/O coalescing (`LYNX_IO_*` policies), and small-write `4 KiB` parity overwrite fanout ($`b_P`$).

---

## 1.1 Logical MSR Cut-Set Bound & Shard Alignment Rules

Consider an $`(n, k)`$ MDS array code with $`k`$ systematic data nodes, $`r = n - k`$ parity nodes, effective shard size $`S`$ bytes, and sub-packetization $`\alpha \ge 1`$. Uniform planes have size $`L=S/\alpha`$. Flat64 uses two plane sizes.

Under MDS reconstruction, symmetric helper transmission, and divisible symbol units (byte-granular systems take a ceiling; non-MDS LRCs obey separate locality bounds), when a single node fails and $`d_{\mathrm{help}}`$ surviving helper nodes ($`k \le d_{\mathrm{help}} \le n - 1`$) each transmit $`\beta`$ bytes of repair data, the Dimakis et al. Minimum-Storage Regenerating (MSR) cut-set lower bound ([Dimakis et al., 2010](05-vtc-integrity-and-references.md#ref-dimakis2010)) gives:

```math
\beta_{\min} = \frac{S}{d_{\mathrm{help}} - k + 1}, \qquad B_{\min} = \frac{d_{\mathrm{help}} S}{d_{\mathrm{help}} - k + 1}.
```

Contacting all $`d_{\mathrm{help}} = n - 1`$ surviving helpers minimizes total repair traffic to

```math
B_{\min} = \frac{n - 1}{r}\, S, \qquad \mathrm{Cut}_{\max} = \frac{k S}{B_{\min}} = \frac{k r}{n - 1}.
```

For example, `10+4` has $`\mathrm{Cut}_{\max} = 40 / 13 \approx 3.077\times`$, `16+4` has $`\mathrm{Cut}_{\max} = 64 / 19 \approx 3.368\times`$, and `64+16` has $`\mathrm{Cut}_{\max} = 1024 / 79 \approx 12.962\times`$.

### Profile Alignment Grid (`LYNX_INVALID_SIZE`) & Caller Padding

For each resolved profile, `lynx_describe` reports the minimum $`m`$ (`min_shard_bytes`) and multiple $`b`$ (`shard_multiple`) in bytes. Use `lynx_round_shard_bytes` and pad each shard before binding the plan.

```math
S_{\mathrm{eff}} = b \left\lceil \frac{\max(S_{\mathrm{req}}, m)}{b} \right\rceil
```

| Profile | $`m`$ | $`b`$ | `subpacket_bytes` for stored size $`S=S_{\mathrm{eff}}`$ |
| :--- | ---: | ---: | :--- |
| 101 Clay101 | 1024 | 1024 | $`S/16`$ |
| 105 Shared16 R6 | 2048 | 2048 | $`S/16`$ |
| 106 Flat64 R6 | 4096 | 512 | $`\gcd(L_6,L_4)`$ |
| 230 Flat-T16 | 1024 | 1024 | $`S/16`$ |
| 300 MR Sum-Rank | 64 | 64 | $`S`$ |
| 311 MR2 GF8 | 64 | 64 | $`S`$ |
| 312 MR3 GF8 | 64 | 64 | $`S`$ |

All seven active production profiles accept positive multiples of `4 KiB` without padding. A zero size queries geometry without producing a stored descriptor. An explicit off-grid nonzero size returns `LYNX_INVALID_SIZE`. For Flat64 the plane quantum describes the split $`S=6L_6+4L_4`$ and can differ from the binding multiple.

Clay101 (101) and Shared16 R6 (105) are reduced-subpacketization coupled-layer MDS codes. Their uniform-target means of $`5.95 S`$ on `16+4` and $`3.50 S`$ on `10+6` exceed the all-helper MSR cut-set bounds of $`4.75 S`$ and $`2.50 S`$, respectively.

---

## 1.2 Planned `4 KiB` Physical Sector Union & Zero-Overread Condition

Block devices address storage in physical sectors of $`Q = 4096`$ bytes. Any logical byte read interval $`I = [a, b)`$ ($`0 \le a \lt b \le S_{\mathrm{eff}}`$) issued to a drive expands outward to the aligned sector interval

```math
A_Q([a, b)) = \left[ Q \left\lfloor \frac{a}{Q} \right\rfloor,\; Q \left\lceil \frac{b}{Q} \right\rceil \right).
```

Let $`\mathcal{R}_i`$ be the normalized set of logical byte intervals requested from surviving helper $`i`$. The exact logical read volume and planned `4 KiB` physical device read volume across the stripe are:

```math
B_{\mathrm{logical}} = \sum_i \left\lvert \bigcup_{I \in \mathcal{R}_i} I \right\rvert, \qquad B_{4\mathrm{K}} = \sum_i \left\lvert \bigcup_{I \in \mathcal{R}_i} A_{4096}(I) \right\rvert.
```

Taking the **union** $`\bigcup_{I \in \mathcal{R}_i} A_{4096}(I)`$ per helper avoids double-counting when two distinct logical subpackets fall inside the same `4 KiB` sector. Averaging $`\overline{B}_{\mathrm{logical}}`$ and $`\overline{B}_{4\mathrm{K}}`$ across all $`n`$ single-node failure targets defines Lynx's planned cut ratios:

```math
C_{\mathrm{logical}} = \frac{k S_{\mathrm{req}}}{\overline{B}_{\mathrm{logical}}}, \qquad C_{\mathrm{physical}} = \frac{k S_{\mathrm{req}}}{\overline{B}_{4\mathrm{K}}}, \qquad C_{\mathrm{effective}} = \frac{k S_{\mathrm{eff}}}{\overline{B}_{4\mathrm{K}}}.
```

> [!NOTE]
> **Scope of the physical sector model:** $`B_{4\mathrm{K}}`$ models planned aligned `4 KiB` logical block reads issued to block devices (`pread` / NVMe LBA granularity), not end-to-end SSD firmware throughput. Internal flash translation layer (FTL) page/erase-block amplification sits below the host block interface and is outside this model.

### Exact Zero-Overread Condition ($`4096 \mid L`$) & Small-Shard Behavior

For subpacket reads to incur **zero `4 KiB` sector overread**, $`L \ge 4096`$ alone is **not** sufficient: shard base offsets must be `4 KiB`-aligned **and** the subpacket size must divide cleanly by `4 KiB` (**$`4096 \mid L`$**, i.e., **$`65536 \mid S_{\mathrm{eff}}`$** when $`\alpha = 16`$):

- **Non-multiple subpackets ($`L \ge 4096`$, $`4096 \nmid L`$):** At valid aligned $`S = 68\text{ KiB}`$ ($`69{,}632`$ B, $`\alpha = 16 \Rightarrow L = 4{,}352`$ B), outward `4 KiB` rounding expands subpacket edges and drops planned cuts from `2.57×` to `1.94×` (`10+4`), `2.69×` to `2.07×` (`16+4`), and `7.37×` to `4.99×` (`64+16`).
- **Tiny shards ($`S = 4\text{ KiB}`$, $`L = 256`$ B):** Every contacted helper touches its single `4 KiB` sector, so contacting $`n - 1 \gt k`$ helpers drives planned `4 KiB` cuts below `1.00×` (`0.77×` on `10+4`, `0.84×` on `16+4`, `0.81×` on `64+16`), whereas scalar LRC ($`\alpha = 1`$) preserves full `4 KiB` locality down to `S = 4 KiB`.
- **High-sub-packetization CLAY:** In the `1 MiB` linear-LSB reference of classical `16+4` CLAY ($`\alpha = 4^5 = 1024 \Rightarrow L = 1\text{ KiB}`$), scattered reads touch up to `64` disjoint extents per helper and drop worst-target physical cut to `0.84×`.

The table uses aligned `256 KiB` shards and the default layouts. For uniform 16-plane profiles, multiples of `64 KiB` suffice for sector-aligned planes. Flat64 requires $`4096 \mid \gcd(L_6,L_4)`$ to align every plane. Its `10+6` data targets at `256 KiB` read 169–219 sectors and parity targets read 640. Mean cuts use all targets unless marked otherwise.

| Profile & Geometry | $`\alpha`$ | Subpacket $`L`$ at `256 KiB` | Mean `4 KiB` Cut $`C_{\mathrm{physical}}`$ | Worst-Target `4 KiB` Cut | Max Extents / Helper |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Clay101 Shared16`** (`k = 6, 10, 12, 16, 20`) | `16` | `16 KiB` | **`2.11×–2.76×`** (`10+4`: `2.57×`, `16+4`: `2.69×`) | `2.50×` (`10+4`), `2.56×` (`16+4`) | `2` |
| **`SHARED16_R6`** (105, `10+6`) | `16` | `16 KiB` | **`2.86×`** (224 sectors) | `2.86×` | `2` |
| **`FLAT64_R6`** (106, `10+6`) | `6+4` | `40 / 4 KiB` | **`1.73×`** (`3.08×` data only) | `1.00×` (parity), `2.92×` (data) | `2` |
| **`Cyc230 Flat-T16`** (`64+16`) | `16` | `16 KiB` | **`7.37×`** (`1024/139 ≈ 7.3669×`) | `7.37×` | **`1`** |
| **`LRC300` / `LRC311`** `(12,2,2)` | `1` | `256 KiB` | **`1.78×`** (`2.00×` data/local targets) | `1.00×` *(global parity)* | **`1`** |
| **`LRC300`** `(16,2,4)` | `1` | `256 KiB` | **`1.69×`** (`2.00×` data/local targets) | `1.00×` *(global parity)* | **`1`** |
| **`LRC311`** `(20,2,3)` | `1` | `256 KiB` | **`1.79×`** (`2.00×` data/local targets) | `1.00×` *(global parity)* | **`1`** |
| **`LRC312`** `(21,3,3)` | `1` | `256 KiB` | **`2.45×`** (`3.00×` data/local targets) | `1.00×` *(global parity)* | **`1`** |
| **`LRC300`** `(32,4,4)` | `1` | `256 KiB` | **`3.08×`** (`4.00×` data/local targets) | `1.00×` *(global parity)* | **`1`** |

At `1 MiB` per shard, Shared16 R6 still cuts reads by `2.86×` (896 sectors). Flat64 R6 reads 649–859 sectors for data and 2,560 for parity. Its 815.8-sector data mean yields a `3.14×` cut. Averaging over all 16 targets gives `1.74×`.

---

## 1.3 Helper Extent Fragmentation

Beyond total bytes read, random `pread` / NVMe command count dominates tail latency on small shards. Given a helper's physical subpacket selection mask $`m_p \in \{0, 1\}`$ for physical slots $`p = 0, \dots, \alpha - 1`$, the number of contiguous helper extents prior to sector expansion and max-transfer splitting is

```math
R = m_0 + \sum_{p = 1}^{\alpha - 1} m_p (1 - m_{p - 1}).
```

Every `0 -> 1` transition opens a new extent. Across the seven profiles, `Flat-T16` single-node repair and LRC local repair always issue **`R = 1`** contiguous read per helper, and the two Shared16 profiles under `Shared-Rotate` use at most two for the aligned examples above. Flat64 can select a separate run in each component.

---

## 1.4 Three-Level NVMe I/O Coalescer & Scheduling Policies

Lynx separates algebraic repair planning from block-device I/O scheduling via a deterministic three-level coalescer (`src/io/lynx_io_coalescer.cpp`):

| Level | Exact Responsibility |
| :---: | :--- |
| **Level 1** | Sort and merge overlapping or adjacent logical ranges per `(node, role)`. |
| **Level 2** | Exclude already resident/supplied bytes, map onto device regions, align outward per policy and region, union physical spans, bridge gaps when policy permits, and split spans exceeding device max-transfer limits. |
| **Level 3** | Build explicit many-to-many `lynx_piece_t` gather tables mapping fetched physical extents back to exact logical subpacket offsets — ensuring `0` unchecked overread bytes enter the decoder. |

### Choosing a physical read policy

`lynx_io_policy_t` selects the base alignment. An explicit region can raise the effective alignment to $`\max(\text{base alignment},\text{offset alignment})`$.

- **`LYNX_IO_EXACT` (0)** always uses base alignment 1, even with a nonzero `sector_bytes`. A null policy selects the same default. Exact reads never bridge gaps. An explicit region’s `offset_align` still applies.
- **`LYNX_IO_DEVICE` (1)** uses the specified power-of-two `sector_bytes`, defaulting to 4096 and capped by the largest power of two dividing the shard size. It can bridge gaps to satisfy `max_extents_per_helper` within the read and overread budgets.

The separate `lynx_repair_request_t.objective` ranks candidate schedules by bytes (`LYNX_MIN_BYTES`, default), helpers (`LYNX_MIN_FANOUT`), cost (`LYNX_MIN_COST`) or time (`LYNX_MIN_TIME`). On `16+4` with two losses and no slow or resident helpers, automatic byte and fanout selection both choose Pair16 with 16 full helpers. Explicit `LYNX_FULL` reads all 18 survivors. Three and four losses use 17 and 16 survivors.

---

## 1.5 Small-Write `4 KiB` Parity Overwrite Fanout ($`b_P`$)

In-place updates to a single aligned `4 KiB` sector on one data shard ($`\Delta D = D_{\mathrm{new}} \oplus D_{\mathrm{old}}`$) must update every parity sector algebraically coupled to that data slice. Let $`b_P`$ denote the exact count of modified `4 KiB` parity sectors across all $`R_{\mathrm{total}}`$ parity drives (and $`R_{\mathrm{touched}} \le R_{\mathrm{total}}`$ touched parity drives):

```math
\mathrm{Amp}_{\mathrm{total}} = \frac{b_P}{R_{\mathrm{total}}}, \qquad \mathrm{Amp}_{\mathrm{touched}} = \frac{b_P}{R_{\mathrm{touched}}}.
```

For the `1 MiB` overwrite probe, change the first `4 KiB` of data node 0 and compare the parity sectors before and after re-encoding. These counts describe the default layouts at that position.

| Profile | Geometry | $`b_P`$ sectors | $`\mathrm{Amp}_{\mathrm{total}}`$ |
| :--- | :--- | ---: | ---: |
| Standard RS | $`k+r`$ | $`r`$ | 1.00× |
| 101 Clay101 | `10+4`, `16+4` | 7 | 1.75× |
| 105 `SHARED16_R6` | `10+6` | 27 | 4.50× |
| 106 `FLAT64_R6` | `10+6` | 6 | 1.00× |
| 230 Flat-T16 | `64+16` | 31 | 1.94× |
| 300 / 311 MR-LRC | `(12,2,2)` | 3 | 0.75× |
| 311 / 312 MR-LRC | `(20,2,3)`, `(21,3,3)` | 4 | 0.80× / 0.67× |
| 300 MR-LRC | `(16,2,4)` | 5 | 0.83× |
| 300 LRC | `(32,4,4)` | 5 | 0.625× |

LRC touches one local parity and all $`h`$ globals, giving $`b_P=h+1`$. Coupled codes can vary with the plane. At offset 65,536 on node 0, Clay101 modifies 14 sectors in `10+4` and 11 in `16+4`.
