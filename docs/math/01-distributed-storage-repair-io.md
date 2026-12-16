# Chapter 1: Distributed Storage Repair I/O & 4 KiB Coalescing

[**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Ch. 2: CLAY MSR & Shared16 →](02-clay-msr-and-shared16.md)

> [!NOTE]
> **What you'll learn in this chapter:** Why logical MSR repair bandwidth diverges sharply from true `4 KiB` physical NVMe sector I/O, how Lynx defines effective shard alignment, unioned physical cut ratios, helper extent fragmentation, three-level gap-bridging I/O coalescing, and small-write `4 KiB` parity overwrite fanout ($`b_P`$).

---

## 1.1 Logical MSR Cut-Set Bound & Aligned Effective Shards

Consider an $`(n, k)`$ erasure code with $`k`$ systematic data nodes, $`r = n - k`$ parity nodes, effective shard size $`S`$ bytes, and sub-packetization $`\alpha \ge 1`$ (each shard splits into $`\alpha`$ subpackets of $`L = S / \alpha`$ bytes).

When a single node fails and $`d`$ surviving helper nodes ($`k \le d \le n - 1`$) each transmit $`\beta`$ bytes of repair data, the classical Dimakis et al. Minimum-Storage Regenerating (MSR) information-theoretic cut-set lower bound gives:

```math
\beta_{\min} = \frac{S}{d - k + 1}, \qquad B_{\min} = \frac{d S}{d - k + 1}.
```

Contacting all $`d = n - 1`$ surviving helpers minimizes total repair traffic to

```math
B_{\min} = \frac{n - 1}{r}\, S, \qquad \mathrm{Cut}_{\max} = \frac{k S}{B_{\min}} = \frac{k r}{n - 1}.
```

For example, `10+4` has $`\mathrm{Cut}_{\max} = 40 / 13 \approx 3.077\times`$, `16+4` has $`\mathrm{Cut}_{\max} = 64 / 19 \approx 3.368\times`$, and `64+16` has $`\mathrm{Cut}_{\max} = 1024 / 79 \approx 12.962\times`$.

### 64-Byte Subpacket Alignment

SIMD kernels across `AVX-512+GFNI`, `AVX2`, and `NEON` operate on aligned 64-byte cachelines. For profiles requiring 64-byte-aligned subpackets, a caller-requested shard length $`S_{\mathrm{req}}`$ rounds up to the effective shard size

```math
S_{\mathrm{eff}} = 64 \alpha \left\lceil \frac{S_{\mathrm{req}}}{64 \alpha} \right\rceil, \qquad L = \frac{S_{\mathrm{eff}}}{\alpha} = 64 \left\lceil \frac{S_{\mathrm{req}}}{64 \alpha} \right\rceil.
```

When $`\alpha`$ is large (e.g., $`\alpha = 3375`$ in Cyclic DFT `G4`), $`64 \alpha = 216{,}000`$ bytes, so $`S_{\mathrm{eff}}`$ can slightly exceed $`S_{\mathrm{req}}`$; Lynx tracks both $`S_{\mathrm{req}}`$ and $`S_{\mathrm{eff}}`$ explicitly so padding inflation is never hidden from repair-cut metrics.

---

## 1.2 True `4 KiB` Physical Sector Union & Cut Ratios

Block devices address storage in physical sectors of $`Q = 4096`$ bytes. Any logical byte read interval $`I = [a, b)`$ ($`0 \le a \lt b \le S_{\mathrm{eff}}`$) issued to a drive expands outward to the aligned sector interval

```math
A_Q([a, b)) = \left[ Q \left\lfloor \frac{a}{Q} \right\rfloor,\; Q \left\lceil \frac{b}{Q} \right\rceil \right).
```

Let $`\mathcal{R}_i`$ be the normalized set of logical byte intervals requested from surviving helper $`i`$. The exact logical read volume and the true `4 KiB` physical device read volume across the stripe are:

```math
B_{\mathrm{logical}} = \sum_i \left\lvert \bigcup_{I \in \mathcal{R}_i} I \right\rvert, \qquad B_{4\mathrm{K}} = \sum_i \left\lvert \bigcup_{I \in \mathcal{R}_i} A_{4096}(I) \right\rvert.
```

Taking the **union** $`\bigcup_{I \in \mathcal{R}_i} A_{4096}(I)`$ per helper is mathematically essential: two distinct logical subpackets that fall inside the same `4 KiB` sector incur only one physical sector read, whereas naive per-interval rounding would double-count shared sectors.

Averaging $`\overline{B}_{\mathrm{logical}}`$ and $`\overline{B}_{4\mathrm{K}}`$ across all $`n`$ single-node failure targets defines Lynx's three benchmark cut ratios (`bench/common/lynx_bench_io_metrics.hpp`):

```math
C_{\mathrm{logical}} = \frac{k S_{\mathrm{req}}}{\overline{B}_{\mathrm{logical}}}, \qquad C_{\mathrm{physical}} = \frac{k S_{\mathrm{req}}}{\overline{B}_{4\mathrm{K}}}, \qquad C_{\mathrm{effective}} = \frac{k S_{\mathrm{eff}}}{\overline{B}_{4\mathrm{K}}}.
```

> [!NOTE]
> **Scope of the physical sector model:** $`B_{4\mathrm{K}}`$ models aligned `4 KiB` logical block reads issued to block devices (`pread` / NVMe LBA granularity). Internal SSD flash translation layer (FTL) page/erase-block amplification sits below the host block interface and is outside this model.

### Why Subpacket Size Dominates `4 KiB` Efficiency

When $`L \lt 4096`$ bytes (for instance, standard `16+4` CLAY has $`\alpha = 4^5 = 1024 \Rightarrow L = 1024`$ bytes at $`S = 1\text{ MiB}`$, four subpackets per sector), a helper reading $`1/4`$ of the subpackets in a scattered order can touch **one subpacket inside every `4 KiB` sector** — forcing $`B_{4\mathrm{K}} \to (n - 1) S`$ (`19 MiB` read on `16+4`, yielding $`C_{\mathrm{physical}} = 16 / 19 \approx 0.84\times`$, strictly worse than scalar Reed–Solomon!). Co-designing subpacket layouts (Ch. 2) or bounding $`\alpha`$ (`Shared16` $`\alpha = 16`$, `Flat T16` $`\alpha = 16`$) keeps $`L \ge 4096`$ bytes or packs sibling planes into shared `4 KiB` sectors.

---

## 1.3 Helper Extent Fragmentation

Beyond total bytes read, random `pread` / NVMe command count dominates small-shard tail latency. Given a helper's physical subpacket selection mask $`m_p \in \{0, 1\}`$ for physical slots $`p = 0, \dots, \alpha - 1`$, the number of contiguous helper extents prior to sector expansion and max-transfer splitting is

```math
R = m_0 + \sum_{p = 1}^{\alpha - 1} m_p (1 - m_{p - 1}).
```

Every `0 -> 1` transition opens a new extent. Optimal physical permutations minimize $`\max_{\text{helper}, \text{target}} R`$ (yielding $`R = 1`$ for `Flat T16` and local LRC repair, $`R \le 2`$ for `Shared16` and `Cyclic DFT`, and exact lower-bound maxima on `CLAY 100 Helper-Minimax`).

---

## 1.4 Three-Level NVMe I/O Coalescer & Gap-Bridging Law

Lynx separates algebraic repair planning from block-device I/O scheduling via a deterministic three-level coalescer (`src/io/lynx_io_coalescer.cpp`):

| Level | Exact Responsibility |
| :---: | :--- |
| **Level 1** | Sort and merge overlapping or adjacent logical ranges per `(node, role)`. |
| **Level 2** | Exclude already resident/supplied bytes, map onto device regions, align outward by $`Q = 4096`$, union physical spans, apply gap-bridging and optional equal-size alignment, and split spans exceeding device max-transfer limits. |
| **Level 3** | Build explicit many-to-many `lynx_piece_t` gather tables mapping fetched physical extents back to exact logical subpacket offsets — ensuring `0` unchecked overread bytes enter the decoder. |

### Latency-vs.-Bandwidth Gap-Bridging Threshold

Suppose bridging a gap of $`G`$ unneeded bytes between adjacent physical extents saves $`m \ge 1`$ NVMe I/O requests on a device with per-request latency $`t_{\mathrm{ns}}`$ nanoseconds and sequential bandwidth $`v`$ bytes/second. Merging reduces estimated wall time whenever the extra transfer time $`G / v`$ does not exceed the saved command overhead $`m \cdot t_{\mathrm{ns}} \cdot 10^{-9}`$, i.e., in exact integer arithmetic:

```math
10^9 G \le m\, t_{\mathrm{ns}}\, v.
```

With Lynx's default NVMe parameters ($`t_{\mathrm{ns}} = 10{,}000\text{ ns/req}`$, $`v = 3.5 \times 10^9\text{ B/s}`$), saving $`m = 1`$ request justifies bridging any gap up to

```math
G_{\max}(1) = \frac{10{,}000 \times 3.5 \times 10^9}{10^9} = 35{,}000\text{ bytes}.
```

Four scheduling policies govern Level 2: `EXACT` (no gap bridging), `MIN_BYTES` (align & union only), `MIN_REQUESTS` (coalesce aggressively within budget), and `MIN_ESTIMATED_TIME` (apply the $`10^9 G \le m\, t_{\mathrm{ns}} v`$ criterion). Any plan violating caller-supplied hard byte or request budgets fails cleanly with `LYNX_IO_BUDGET_EXCEEDED`.

---

## 1.5 Worked `4 KiB` Verification: Cyclic DFT G4 (`64+16`, $`\alpha = 3375`$)

For `Profile 202` (`G4`, $`k = 64, r = 16, n = 80, \alpha = 3375`$), every single-node repair reads $`19`$ same-group full shards plus $`1/15`$ of each of the $`60`$ foreign helpers, giving logical volume $`B_{\mathrm{logical}} = 23 S_{\mathrm{eff}}`$ and logical cut $`64 / 23 \approx 2.782609\times`$. Because $`64 \alpha = 216{,}000`$ bytes and $`216{,}000 / 4096 = 52.734375`$ is non-integral, `16 MiB` ($`16{,}777{,}216`$ B) aligns to $`S_{\mathrm{eff}} = 16{,}848{,}000`$ B ($`L = 4992`$ B) while $`13{,}824{,}000`$ B aligns exactly to $`L = 4096`$ B:

| Requested Shard $`S_{\mathrm{req}}`$ | Effective Shard $`S_{\mathrm{eff}}`$ | Mean Physical `4 KiB` Sectors | Mean $`B_{4\mathrm{K}}`$ (Bytes) | Physical Cut $`C_{\mathrm{physical}}`$ |
| ---: | ---: | ---: | ---: | ---: |
| `13,824,000 B` | `13,824,000 B` | `77,625` | `317,952,000` | $`64 / 23 = 2.782609\times`$ |
| `16,777,216 B` (`16 MiB`) | `16,848,000 B` | `94,686` | `387,833,856` | $`2.768561\times`$ |

Even with `1–2` extents per foreign helper under `Gray-Bucket`, non-sector-multiple $`L = 4992`$ B adds fractional boundary sectors that shave physical cut from $`2.7826\times`$ to $`2.7686\times`$ — illustrating why Lynx measures exact unioned `4 KiB` sectors rather than asymptotic ratios.

---

## 1.6 Small-Write `4 KiB` Parity Overwrite Fanout ($`b_P`$)

In-place updates to a single aligned `4 KiB` sector on one data shard ($`\Delta D = D_{\mathrm{new}} \oplus D_{\mathrm{old}}`$) must update every parity sector algebraically coupled to that data slice. Let $`b_P`$ denote the exact count of modified `4 KiB` parity sectors across all $`R_{\mathrm{total}}`$ parity drives (and $`R_{\mathrm{touched}} \le R_{\mathrm{total}}`$ touched parity drives):

```math
\mathrm{Amp}_{\mathrm{total}} = \frac{b_P}{R_{\mathrm{total}}}, \qquad \mathrm{Amp}_{\mathrm{touched}} = \frac{b_P}{R_{\mathrm{touched}}}.
```

- **Scalar MDS ($`\alpha = 1`$):** $`b_P = r`$ ($`\mathrm{Amp}_{\mathrm{total}} = 1.00\times`$).
- **Data-only scalar LRC ($`\alpha = 1`$):** $`b_P = h + 1`$ ($`1`$ local parity + $`h`$ global parities; e.g., $`b_P = 3`$ on `(12,2,2)`, $`4`$ on `(16,2,3)`, $`5`$ on `(16,2,4)` and `(32,4,4)`).
- **Sub-packetized codes at $`S = 1\text{ MiB}`$:** Coupling spreads one data plane across companion parity planes — `Clay101 Shared16` achieves $`b_P = 7`$ ($`1.75\times`$), `Clay100 Sector-Aware` drops $`b_P`$ from `27` (`63` at `256 KiB`) down to `9` ($`2.25\times`$), and `Flat T16` (`64+16`) updates $`16 + 15 = 31`$ parity sectors ($`1.94\times`$ per parity drive).

---

[**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Ch. 2: CLAY MSR & Shared16 →](02-clay-msr-and-shared16.md)
