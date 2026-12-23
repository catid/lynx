# Chapter 2: Clay101 Shared16 & Subpacket Layouts

> **Navigation:** [5-Min Overview](../../math.md) · [Chapter Index](../../math_details.md) · [Prev: Ch. 1](01-distributed-storage-repair-io.md) · [Next: Ch. 3](03-wide-stripe-flat-t16-and-lean4.md)

> [!NOTE]
> **What you'll learn in this chapter:** The primitive Reed–Solomon field $`\mathbb{F}_{2^8}`$ (`0x11D`), involutory pairwise coupling $`T_c`$, the shared-plane Vandermonde construction of **`Clay101 Shared16` (`Profile 101`)**, its exact sibling-helper repair bandwidth formula $`B_{101}`$ across all five wire-supported geometries, why bounding $`\alpha = 16`$ wins physically on `4 KiB` NVMe drives, and its two active physical layouts (`LINEAR` and `SHARED_ROTATE`).

---

## 2.1 Base Field and Involutory Pairwise Coupling

`Clay101 Shared16` operates over the primitive Reed–Solomon finite field

```math
F = \mathbb{F}_{2^8} = \mathbb{F}_2[x] / (x^8 + x^4 + x^3 + x^2 + 1) \qquad (\text{hex } \mathtt{0x11D},\;\; \text{primitive generator } \mathtt{0x02}),
```

where addition is bitwise XOR. On x86-64 `GFNI` CPUs, production kernels broadcast direct `0x11D` constant-multiplication matrices (`kGf8Tables.mul_mat_11d[c]`) into `VGF2P8AFFINEQB`; non-GFNI x86 SIMD (`AVX-512`, `AVX2`, `SSSE3`) and baseline `ARMv8.0-A NEON` execute 4-bit split-nibble lookups (`VPSHUFB`/`PSHUFB`/`vqtbl1q_u8` + XOR).

Given a nonzero coupling scalar $`c \in F^{\times}`$ (`c = 0x07` in `Profile 101`), the pairwise forward transform (PFT) between stored symbols $`(a, b)`$ and uncoupled symbols $`(a', b')`$ is the exact involution:

```math
T_c = \begin{pmatrix} 1 + c & c \\ c & 1 + c \end{pmatrix}, \qquad u = c(a + b), \qquad T_c(a, b) = (a + u,\; b + u).
```

In characteristic 2, $`(1 + c)^2 + c^2 = 1 + c^2 + c^2 = 1`$, so

```math
T_c^2 = I, \qquad \det T_c = 1.
```

Because $`T_c`$ is self-inverse and requires only one field multiply and three XORs per pair, forward coupling and inverse uncoupling execute the identical kernel.

---

## 2.2 Shared-Plane `Shared16` Construction (`Profile 101`)

The classical all-helper Coupled-Layer (CLAY) construction ([Vajha et al., FAST '18](05-vtc-integrity-and-references.md#ref-clay2018)) assigns each group of $`q = r`$ nodes its own base-$`q`$ digit dimension, causing sub-packetization $`\alpha = q^t`$ ($`t = \lceil (k + r) / r \rceil`$) to grow to $`\alpha = 4^5 = 1024`$ on `16+4` (`1 KiB` subpackets on `1 MiB` shards).

**`LYNX_PROFILE_CLAY_SHARED16` (`Profile 101`, `src/profiles/clay/clay_engine.cpp`, `clay_reference.cpp`)** is a reduced-subpacketization coupled-layer MDS code with parity count **$`q = r = 4`$** and **$`\alpha = 4^2 = 16`$** across all five wire-supported geometries $`k \in \{6, 10, 12, 16, 20\}`$:

### Mother-Code Coordinates & Shortening

Let $`t = \lceil (k + 4) / 4 \rceil \in \{3, 4, 5, 6\}`$, mother stripe width $`N_0 = 4 t`$, and mother data count $`K_0 = 4(t - 1)`$. When $`4 \nmid (k + 4)`$ (`6+4` embeds into `8+4` with $`t = 3`$, and `10+4` embeds into `12+4` with $`t = 4`$), shortening places virtual zero mother data nodes at indices $`k, \dots, K_0 - 1`$, and external parity node $`k + p`$ maps to mother index $`K_0 + p`$.

Each mother node $`i = 4 g + j`$ ($`0 \le g \lt t`$, $`0 \le j \lt 4`$) selects one of **two shared base-4 digit dimensions** $`d(g) = g \bmod 2 \in \{0, 1\}`$ of the 16-plane subpacket index $`z \in \{0, \dots, 15\}`$:

```math
z_d = \left\lfloor \frac{z}{4^{d(g)}} \right\rfloor \bmod 4, \qquad z' = z + (j - z_d)\, 4^{d(g)}.
```

- When $`j = z_d`$ (diagonal position), the stored symbol $`A_{i, z}`$ equals the uncoupled symbol $`B_{i, z}`$ unchanged.
- When $`j \ne z_d`$, $`(4 g + j, z)`$ couples with its within-group companion $`(4 g + z_d, z')`$ via $`(B_{i, z}, B_{i^*, z'}) = T_{\mathtt{0x07}}(A_{i, z}, A_{i^*, z'})`$.

### Systematic Vandermonde Uncoupled Layer & Exact MDS Certification

Across every uncoupled plane $`z \in \{0, \dots, 15\}`$, the uncoupled symbols satisfy the $`(N_0, K_0)`$ scalar MDS Vandermonde parity-check equations over $`\mathbb{F}_{2^8}`$ (`0x11D`):

```math
V_{a, i} = i^a \quad (0^0 = 1,\;\; 0 \le a \lt 4,\;\; 0 \le i \lt 4t), \qquad H_{\mathrm{sys}} = V_P^{-1} V, \qquad \sum_{i = 0}^{N_0 - 1} (H_{\mathrm{sys}})_{a, i}\, B_{i, z} = 0.
```

Because $`T_{\mathtt{0x07}}`$ is invertible within each group, any 4-node erasure pattern recovers identically iff the corresponding 4-node submatrix of the coupled system is invertible. All **$`\binom{24}{4} = 10{,}626`$** four-node erasure patterns of the largest mother code (`20+4`) have been exhaustively verified invertible, certifying exact MDS fault tolerance of any 4 simultaneous node failures across `6+4`, `10+4`, `12+4`, `16+4`, and `20+4`.

---

## 2.3 Single-Disk Repair Bandwidth Formula & Physical `4 KiB` Advantage

Consider repairing a single failed mother node $`f = 4 g_f + j_f`$ on repair slice $`\mathcal{S}_f = \{z : z_{d(g_f)} = j_f\}`$ (4 of 16 planes). Surviving helpers divide into three algebraic roles (`clay_reference.cpp`, `clay_engine.cpp`):

- **Sibling helpers ($`g_h \bmod 2 = g_f \bmod 2`$, $`j_h = j_f`$, $`g_h \ne g_f`$):** Because these helpers share both the same digit axis $`d(g_f)`$ and the same local offset $`j_f`$ as the failed node, they supply their **full shard** ($`S`$ bytes) so that all off-slice companion symbols coupled to same-axis foreign helpers are available. Let $`s_f`$ denote the number of surviving sibling helpers.
- **Different-axis foreign helpers ($`g_h \bmod 2 \ne g_f \bmod 2`$, hence $`g_h \ne g_f`$):** Their coupling dimension is orthogonal to $`d(g_f)`$, so every coupled pair required on slice $`\mathcal{S}_f`$ closes **on-slice** within the 4 planes of $`\mathcal{S}_f`$. Each supplies $`S / 4`$ bytes.
- **Same-axis foreign non-sibling helpers ($`g_h \bmod 2 = g_f \bmod 2`$, $`g_h \ne g_f`$, $`j_h \ne j_f`$):** On slice $`\mathcal{S}_f`$, their coupled pairs reach off-slice planes of their own group's full-shard sibling helper (e.g., for failed node `0` on slice $`z_0 = 0`$, foreign group `2` computes $`B_{9, 0} = (1 + c) A_{9, 0} + c A_{8, 1}`$, where off-slice $`A_{8, 1}`$ is supplied by full-shard sibling node `8`). Each supplies only its 4 on-slice planes ($`S / 4`$ bytes).
- **Own-group surviving peers ($`g_h = g_f`$, $`j_h \ne j_f`$):** Supply their 4 on-slice planes ($`S / 4`$ bytes) to reconstruct the failed node's uncoupled symbols $`B_{f, z}`$ on slice $`\mathcal{S}_f`$ (shortened virtual zero mother nodes contribute identically zero), which then decouple with the surviving own-group peers to recover all 12 remaining off-slice planes of $`f`$ (`clay_reference.cpp`).

Summing across all $`n - 1`$ helpers gives the exact single-node repair volume:

```math
B_{101} = \left( s_f + \frac{n - 1 - s_f}{4} \right) S.
```

Across all five wire-supported geometries (assuming sector-aligned shard bases and $`4096 \mid L`$, i.e., $`65536 \mid S_{\mathrm{eff}}`$):

| Geometry | Mother $`t`$ | Sibling Count $`s_f`$ | Mean Repair Volume $`\overline{B}_{101}`$ | Mean Planned `4 KiB` Cut | Worst-Target `4 KiB` Cut |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`6+4`** | `3` | `0` or `1` | `2.85 S` | **`2.11×`** | `2.00×` |
| **`10+4`** | `4` | `0` or `1` | `3.89 S` (`3.25 S` – `4.00 S`) | **`2.57×`** (`2.5688×`) | `2.50×` |
| **`12+4`** | `4` | `1` | `4.50 S` | **`2.67×`** | `2.67×` |
| **`16+4`** | `5` | `1` or `2` | `5.95 S` (`5.50 S` – `6.25 S`) | **`2.69×`** (`2.6891×`) | `2.56×` |
| **`20+4`** | `6` | `2` | `7.25 S` | **`2.76×`** | `2.76×` |

> [!IMPORTANT]
> **Why `Shared16` wins on real `4 KiB` drives:** Logically, `16+4` classical all-helper CLAY reaches the MSR cut-set volume $`4.75 S`$ (`3.37×`), whereas `Shared16` averages $`5.95 S`$ uniformly over all targets (`2.69×`). On the `1 MiB` linear-LSB in-tree reference (`ceph_clay_is_repair_msb`, $`\alpha = 1024, L = 1\text{ KiB}`$), sub-sector overread reduces planned `4 KiB` cut to `2.11×` mean / `0.84×` worst-target with up to `64` disjoint extents per helper (and `20 MiB` full-stripe reference buffer footprint; the balanced in-tree reference `clay_balanced_c4_c5` reaches `2.13×` mean / `1.83×` worst-target at `1 MiB`, still with `64` extents). `Shared16` keeps $`4096 \mid L`$ for every $`65536 \mid S_{\mathrm{eff}}`$, achieving **`2.69×` mean / `2.56×` worst-target planned `4 KiB` cut** in **`≤ 2` extents per helper** (under `Shared-Rotate`, pre-split) with **`158.5625 KiB`** of plan and encode workspace on `16+4`. Repair has separate staging requirements.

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

---

## 2.4 Active Physical Subpacket Layouts (`LINEAR` & `SHARED_ROTATE`)

A physical layout assigns each helper $`h`$ a bijection $`\pi_h : \{0, \dots, 15\} \to \{0, \dots, 15\}`$ mapping logical plane $`z`$ to physical slot $`p = \pi_h(z)`$ (`shared_rotate_l2p`), with inverse $`z = \pi_h^{-1}(p)`$ (`shared_rotate_p2l`) giving the logical plane stored at physical slot $`p`$ (`src/profiles/clay/clay_layouts.cpp`). Re-indexing planes leaves the algebraic code unchanged while controlling helper extent count $`R`$:

1. **`LYNX_LAYOUT_LINEAR` (`layout = 1`):** Identity permutation $`p = z`$. Helpers selecting digit $`1`$ ($`z_1 = j`$) read `1` contiguous run of 4 planes, while helpers selecting digit $`0`$ ($`z_0 = j`$) read `4` disjoint runs of 1 plane (`R <= 4`).
2. **`LYNX_LAYOUT_SHARED_ROTATE` (`layout = 7`, default via `LYNX_LAYOUT_AUTO`):** Uses a 16-entry quaternary Gray base sequence $`(d_0[p], d_1[p])`$ indexed by **physical slot** $`p = 0, \dots, 15`$. For mother node $`m_h = 4 g_h + j_h`$, table index $`\mathrm{tid} = ((g_h \bmod 2) \ll 2) \mid j_h`$ rotates the first Gray digit by $`+j_h \bmod 4`$ and swaps $`(z_0, z_1)`$ for odd groups $`g_h`$:

```math
a_r = (d_0[p] + j_h) \bmod 4, \qquad
(z_0, z_1) = \begin{cases} (a_r,\; d_1[p]) & g_h \equiv 0 \pmod{2}, \\ (d_1[p],\; a_r) & g_h \equiv 1 \pmod{2}, \end{cases}
\qquad \pi_h^{-1}(p) = z_0 + 4 z_1.
```

   For helper group `0`, `j_h = 0`, the **physical-to-logical** sequence `shared_rotate_p2l[0][p]` ($`z = \pi_0^{-1}(p)`$ for $`p = 0, \dots, 15`$, with forward map $`p = \pi_0(z)`$ given by its inverse `shared_rotate_l2p[0]`) is:

```text
p = 0..15  ->  z = 0, 1, 5, 6, 10, 11, 15, 12, 4, 7, 3, 2, 14, 13, 9, 8
```

   Under `SHARED_ROTATE`, sibling helpers read **`1` contiguous full-shard run**, and every partial helper reads **at most `2` contiguous runs of 2 planes (`R <= 2`)** across every failed target.
