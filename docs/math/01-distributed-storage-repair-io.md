# Chapter 1: Distributed Storage Repair I/O & 4 KiB Coalescing

> **Navigation:** [5-Min Overview](../../math.md) · [Chapter Index](../../math_details.md) · [Next: Ch. 2](02-clay-shared16-and-layouts.md)

> [!NOTE]
> **What you'll learn in this chapter:** Why logical MSR repair bandwidth diverges sharply from planned `4 KiB` physical NVMe sector I/O, profile shard-size alignment rules, the exact $`4096 \mid L`$ zero-overread condition, helper extent count $`R`$, three-level NVMe I/O coalescing (`LYNX_IO_*` policies), and small-write `4 KiB` parity overwrite fanout ($`b_P`$).

---

## 1.1 Logical MSR Cut-Set Bound & Shard Alignment Rules

Consider an $`(n, k)`$ MDS array code with $`k`$ systematic data nodes, $`r = n - k`$ parity nodes, effective shard size $`S`$ bytes, and sub-packetization $`\alpha \ge 1`$ (each shard splits into $`\alpha`$ subpackets of $`L = S / \alpha`$ bytes).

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

SIMD kernels across `AVX-512+GFNI`, `AVX2`, `SSSE3`, and `NEON` operate on aligned 64-byte cachelines, so each profile requires `shard_bytes` to be a nonzero multiple of $`64\alpha`$ bytes (`1024 B` for `Clay101` and `Flat-T16`, `64 B` for `LRC300` and `LRC301`). The public API does **not** silently pad arbitrary lengths: passing a nonzero `shard_bytes` outside the profile grid returns **`LYNX_INVALID_SIZE`** (`src/wire/lynx_wire.cpp`). Callers and benchmark harnesses normalize arbitrary logical lengths $`S_{\mathrm{req}}`$ by padding to

```math
S_{\mathrm{eff}} = 64 \alpha \left\lceil \frac{S_{\mathrm{req}}}{64 \alpha} \right\rceil, \qquad L = \frac{S_{\mathrm{eff}}}{\alpha} = 64 \left\lceil \frac{S_{\mathrm{req}}}{64 \alpha} \right\rceil.
```

Because $`64 \alpha \in \{64, 1024\}`$ bytes across all four active profiles, every `4 KiB`-aligned shard size (including `64 KiB`, `256 KiB`, `1 MiB`, `4 MiB`) satisfies the grid with **zero padding inflation** ($`S_{\mathrm{eff}} = S_{\mathrm{req}}`$).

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

When $`65536 \mid S_{\mathrm{eff}}`$ (`64 KiB`, `256 KiB`, `1 MiB`, `4 MiB`), all five wire-supported `Clay101` geometries (`6+4: 2.11×`, `10+4: 2.57×`, `12+4: 2.67×`, `16+4: 2.69×`, `20+4: 2.76×`), `Flat-T16`, and `LRC300`/`LRC301` achieve zero sector overread:

| Profile & Geometry | $`\alpha`$ | Subpacket $`L`$ at `256 KiB` | Mean `4 KiB` Cut $`C_{\mathrm{physical}}`$ | Worst-Target `4 KiB` Cut | Max Extents / Helper |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Clay101 Shared16`** (`6+4` .. `20+4`) | `16` | `16 KiB` | **`2.11×–2.76×`** (`10+4`: `2.57×`, `16+4`: `2.69×`) | `2.50×` (`10+4`), `2.56×` (`16+4`) | `2` |
| **`Cyc230 Flat-T16`** (`64+16`) | `16` | `16 KiB` | **`7.37×`** (`1024/139 ≈ 7.3669×`) | `7.37×` | **`1`** |
| **`LRC300` / `LRC301`** `(12,2,2)` | `1` | `256 KiB` | **`1.78×`** (`2.00×` data/local targets) | `1.00×` *(global parity)* | **`1`** |
| **`LRC300` / `LRC301`** `(16,2,4)` | `1` | `256 KiB` | **`1.69×`** (`2.00×` data/local targets) | `1.00×` *(global parity)* | **`1`** |
| **`LRC300`** `(32,4,4)` | `1` | `256 KiB` | **`3.08×`** (`4.00×` data/local targets) | `1.00×` *(global parity)* | **`1`** |

---

## 1.3 Helper Extent Fragmentation

Beyond total bytes read, random `pread` / NVMe command count dominates tail latency on small shards. Given a helper's physical subpacket selection mask $`m_p \in \{0, 1\}`$ for physical slots $`p = 0, \dots, \alpha - 1`$, the number of contiguous helper extents prior to sector expansion and max-transfer splitting is

```math
R = m_0 + \sum_{p = 1}^{\alpha - 1} m_p (1 - m_{p - 1}).
```

Every `0 -> 1` transition opens a new extent. Across Lynx's four active profiles, `Flat-T16` single-node repair and LRC local repair always issue **`R = 1`** contiguous read per helper, and `Clay101 Shared16` under `Shared-Rotate` guarantees **`R <= 2`**.

---

## 1.4 Three-Level NVMe I/O Coalescer & Scheduling Policies

Lynx separates algebraic repair planning from block-device I/O scheduling via a deterministic three-level coalescer (`src/io/lynx_io_coalescer.cpp`):

| Level | Exact Responsibility |
| :---: | :--- |
| **Level 1** | Sort and merge overlapping or adjacent logical ranges per `(node, role)`. |
| **Level 2** | Exclude already resident/supplied bytes, map onto device regions, align outward by $`Q = 4096`$, union physical spans, apply policy-controlled gap bridging and optional equal-size alignment, and split spans exceeding device max-transfer limits. |
| **Level 3** | Build explicit many-to-many `lynx_piece_t` gather tables mapping fetched physical extents back to exact logical subpacket offsets — ensuring `0` unchecked overread bytes enter the decoder. |

### `LynxIoPolicy` Constants & Gap-Bridging Threshold

`<lynx/lynx.h>` defines five `LynxIoPolicy` identifiers governing Level 2 (`LYNX_IO_MIN_BYTES` is the default when `limits == NULL`):

- **`LYNX_IO_EXACT` (`0`):** Defaults to byte alignment (no forced `4 KiB` outward sector expansion unless requested via `sector_bytes`) and never bridges gaps.
- **`LYNX_IO_MIN_BYTES` (`1`, default) / `LYNX_IO_MIN_BYTES_UNDER_REQUEST_LIMIT` (`1`, frozen alias):** Minimize physical `4 KiB` bytes read; bridge smallest gaps only if required to stay within caller `max_extents` / `max_extents_per_helper` limits (`include/lynx/lynx.h`).
- **`LYNX_IO_MIN_REQUESTS` (`2`):** Coalesce extents aggressively to minimize request count within caller byte/transfer budgets.
- **`LYNX_IO_MIN_ESTIMATED_TIME` (`3`):** Bridge a gap of $`G`$ unneeded bytes saving $`m \ge 1`$ NVMe requests on a device with per-request latency $`t_{\mathrm{ns}}`$ and sequential bandwidth $`v`$ whenever $`G / v \le m \cdot t_{\mathrm{ns}} \cdot 10^{-9}`$, i.e., in exact integer arithmetic:

```math
10^9 G \le m\, t_{\mathrm{ns}}\, v.
```

Under optional `LYNX_IO_MIN_ESTIMATED_TIME` with default NVMe cost parameters ($`t_{\mathrm{ns}} = 10{,}000\text{ ns/req}`$, $`v = 3.5 \times 10^9\text{ B/s}`$), saving $`m = 1`$ request justifies bridging any gap up to $`G_{\max}(1) = 35{,}000`$ bytes. Any schedule violating caller byte or request caps fails explicitly with `LYNX_IO_BUDGET_EXCEEDED`.

---

## 1.5 Small-Write `4 KiB` Parity Overwrite Fanout ($`b_P`$)

In-place updates to a single aligned `4 KiB` sector on one data shard ($`\Delta D = D_{\mathrm{new}} \oplus D_{\mathrm{old}}`$) must update every parity sector algebraically coupled to that data slice. Let $`b_P`$ denote the exact count of modified `4 KiB` parity sectors across all $`R_{\mathrm{total}}`$ parity drives (and $`R_{\mathrm{touched}} \le R_{\mathrm{total}}`$ touched parity drives):

```math
\mathrm{Amp}_{\mathrm{total}} = \frac{b_P}{R_{\mathrm{total}}}, \qquad \mathrm{Amp}_{\mathrm{touched}} = \frac{b_P}{R_{\mathrm{touched}}}.
```

- **Standard RS ($`\alpha = 1`$):** $`b_P = r`$ ($`\mathrm{Amp}_{\mathrm{total}} = 1.00\times`$).
- **`LRC300` / `LRC301` ($`\alpha = 1`$):** $`b_P = h + 1`$ (`1` local parity + `h` global parities: $`b_P = 3`$ on `(12,2,2)`, $`b_P = 5`$ on `(16,2,4)` and `(32,4,4)`).
- **Sub-packetized MDS at $`S = 1\text{ MiB}`$:** On the benchmark overwrite probe (`node 0, offset 0`), `Clay101 Shared16` updates $`b_P = 7`$ parity sectors (`1.75×` across 4 parity drives), while other aligned data-plane impulses across the stripe modify `7`, `11`, or `14` parity sectors (for example, at `1 MiB`, `node 0, offset 65,536` modifies `14` parity sectors in `10+4` and `11` in `16+4`). `Flat-T16` (`64+16`) updates $`16 + 15 = 31`$ parity sectors (`1.94×` across 16 parity drives).
