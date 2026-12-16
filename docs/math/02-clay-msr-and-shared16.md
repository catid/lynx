# Chapter 2: CLAY MSR, Shared16 & Physical Subpacket Layouts

[← Ch. 1: Repair I/O & 4 KiB Coalescing](01-distributed-storage-repair-io.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Ch. 3: Wide-Stripe Cyclic & Transposed-Parity →](03-wide-cyclic-and-transposed-parity.md)

> [!NOTE]
> **What you'll learn in this chapter:** The exact involutory pairwise coupling of Coupled-Layer (CLAY) codes over the primitive RS field $`\mathbb{F}_{2^8}`$ (`0x11D`), the precise structural differences between Standard CLAY (`Profile 100`, Normalized Cauchy, exact MSR) and `Shared16` (`Profile 101`, Vandermonde, $`\alpha = 16`$, sibling-helper bandwidth), and all seven subpacket layouts — including the exact `Helper-Minimax` transition lower bound attained by all 14 embedded permutations.

---

## 2.1 Base Field and Involutory Pairwise Coupling

Both CLAY profiles operate over the primitive Reed–Solomon finite field

```math
F = \mathbb{F}_{2^8} = \mathbb{F}_2[x] / (x^8 + x^4 + x^3 + x^2 + 1) \qquad (\text{hex } \mathtt{0x11D},\;\; \text{primitive generator } \mathtt{0x02}),
```

where addition is bitwise XOR. Given a nonzero coupling scalar $`c \in F^{\times}`$, the pairwise transform (PFT) between stored symbols $`(a, b)`$ and uncoupled symbols $`(a', b')`$ is the exact involution:

```math
T_c = \begin{pmatrix} 1 + c & c \\ c & 1 + c \end{pmatrix}, \qquad u = c(a + b), \qquad T_c(a, b) = (a + u,\; b + u).
```

In characteristic 2, $`(1 + c)^2 + c^2 = 1 + c^2 + c^2 = 1`$, so

```math
T_c^2 = I, \qquad \det T_c = 1.
```

Because $`T_c`$ is self-inverse and requires only one field multiply and three XORs per pair, forward coupling and inverse uncoupling execute the identical kernel.

### Mother-Code Coordinates & Companion Pairing

Let $`q = r`$ be the parity count, $`t = \lceil (k + r) / r \rceil`$ the number of coupled groups, $`N_0 = q t`$ the mother stripe size, and $`K_0 = q(t - 1)`$ the mother data count. When $`q \nmid (k + r)`$ (e.g., `10+4` embeds into `12+4` with $`q = 4, t = 4`$), shortening inserts virtual zero mother data nodes at indices $`k, \dots, K_0 - 1`$, and external parity node $`k + p`$ maps to mother index $`K_0 + p`$.

Each mother node $`i = q g + j`$ ($`0 \le g \lt t`$, $`0 \le j \lt q`$) selects a base-$`q`$ digit dimension $`d(g)`$ of the subpacket index $`z \in \{0, \dots, \alpha - 1\}`$:

```math
z_d = \left\lfloor \frac{z}{q^d} \right\rfloor \bmod q, \qquad z' = z + (j - z_d)\, q^d.
```

- When $`j = z_d`$ (diagonal position), the stored symbol $`A_{i, z}`$ equals the uncoupled symbol $`B_{i, z}`$ unchanged.
- When $`j \ne z_d`$, $`(q g + j, z)`$ pairs with its companion $`(q g + z_d, z')`$ via $`(B_{i, z}, B_{i^*, z'}) = T_c(A_{i, z}, A_{i^*, z'})`$.

Across every uncoupled plane $`z \in \{0, \dots, \alpha - 1\}`$, the uncoupled symbols satisfy the $`(N_0, K_0)`$ scalar MDS parity checks:

```math
\sum_{i = 0}^{N_0 - 1} H_{a, i}\, B_{i, z} = 0 \qquad (0 \le a < r).
```

---

## 2.2 Profile 100 (Standard CLAY) vs. Profile 101 (`Shared16`)

Although both profiles share the same involutory coupling skeleton (`src/profiles/clay/clay_reference.cpp`), their parity-check matrices, coupling scalars, digit maps, and repair bandwidth formulas differ fundamentally:

| Parameter | `100` (`LYNX_PROFILE_CLAY_STANDARD`) | `101` (`LYNX_CLAY_SHARED16`) |
| :--- | :--- | :--- |
| Parity count $`q = r`$ | $`2, 3, 4`$ | $`4`$ |
| Groups $`t = \lceil (k + r) / r \rceil`$ | $`t \le 12`$, $`k \ge 2`$, $`q t \le 24`$ | $`k \in \{6, 10, 12, 16, 20\}`$ |
| Sub-packetization $`\alpha`$ | $`q^t \le 4096`$ | $`16`$ (fixed) |
| Coupling scalar $`c`$ | `0x02` | `0x07` |
| Digit dimension $`d(g)`$ | $`g`$ (distinct per group) | $`g \bmod 2`$ (shared across groups) |
| Uncoupled check matrix $`H`$ | Normalized Cauchy $`[C \mid I_r]`$ | Systematic Vandermonde $`V_P^{-1} V`$ |
| Minimum distance $`d_{\min}`$ | $`r + 1`$ | $`5`$ |
| Single-node repair volume | $`B_{100} = \frac{n - 1}{r} S`$ (exact MSR) | $`B_{101} = \big(s_f + \frac{n - 1 - s_f}{4}\big) S`$ |

### Profile 100: Normalized Cauchy Exact-MSR CLAY

Setting $`x_a = K_0 + a`$ ($`0 \le a \lt r`$) and $`y_j = j`$ ($`0 \le j \lt K_0`$), the systematic parity-check matrix $`H = [C \mid I_r]`$ uses the normalized Cauchy block

```math
C_{a, j} = \frac{x_a (K_0 \oplus y_j)}{K_0 (x_a \oplus y_j)}.
```

Because every group $`g`$ owns its own unique digit $`d(g) = g`$, repairing failed node $`f = q g_f + j_f`$ requires every surviving helper to supply only the slice $`\{z : z_{g_f} = j_f\}`$ of size $`\alpha / q`$:

1. For every helper outside group $`g_f`$, each required pair $`(i, z)`$ and its companion $`(i^*, z')`$ both satisfy $`z_{g_f} = z'_{g_f} = j_f`$, so all uncoupled symbols $`B_{i, z}`$ on the slice recover locally without reading outside $`z_{g_f} = j_f`$.
2. For the $`q - 1`$ helpers inside group $`g_f`$, each $`(q g_f + j, z)`$ on $`z_{g_f} = j_f`$ couples directly with the failed node $`(f, z')`$ at $`z'_{g_f} = j`$; solving the $`r`$ uncoupled MDS equations on slice $`z_{g_f} = j_f`$ recovers $`B_{f, z}`$ and all $`B_{q g_f + j, z}`$, which then invert $`T_c`$ pairwise to reconstruct all remaining planes $`z'_{g_f} \ne j_f`$ of the failed node!

Every surviving helper sends exactly $`S / r`$ bytes, achieving the exact MSR cut-set bound:

```math
B_{100} = \frac{n - 1}{r}\, S.
```

### Profile 101: Shared-Plane 16-Subpacket `Shared16`

To eliminate the $`q^t`$ explosion (e.g., $`\alpha = 1024`$ on `16+4`), `Shared16` fixes $`r = 4`$ and $`\alpha = 4^2 = 16`$ by folding all $`t`$ groups onto two digit dimensions $`d(g) = g \bmod 2`$, using coupling constant $`c = \mathtt{0x07}`$ and mother-node Vandermonde checks:

```math
V_{a, i} = i^a \quad (0^0 = 1,\;\; 0 \le a < 4,\;\; 0 \le i < 4t), \qquad H_{\mathrm{sys}} = V_P^{-1} V.
```

All $`\binom{24}{4} = 10{,}626`$ four-node erasure patterns of the largest mother code ($`20+4`$) have been exhaustively verified invertible, certifying exact MDS fault tolerance of any 4 node failures.

Because multiple groups share the same digit dimension $`d(g) = g \bmod 2`$, repairing failed node $`f = 4 g_f + j_f`$ triggers **full-shard sibling helpers**: any surviving helper $`h = 4 g_h + j_h`$ satisfying

```math
g_h \bmod 2 = g_f \bmod 2, \qquad j_h = j_f
```

couples its off-slice planes into the same slice $`z_{d(g_f)} = j_f`$ and must therefore supply its full shard ($`S`$ bytes), while all other surviving helpers supply $`S / 4`$ bytes (4 of 16 planes). With $`s_f`$ surviving sibling helpers, the exact logical repair volume is

```math
B_{101} = \left( s_f + \frac{n - 1 - s_f}{4} \right) S.
```

> [!IMPORTANT]
> **Logical cut-set vs. physical `4 KiB` trade-off:** Because $`s_f \ge 1`$ whenever $`t \ge 3`$, $`B_{101}`$ generally exceeds the classical MSR cut-set $`B_{\min} = \frac{n - 1}{4} S`$ (for `16+4`, $`s_f = 1`$ for parity/odd-group targets gives $`5.5 S`$ and $`s_f = 2`$ for even-group targets gives $`6.25 S`$, versus $`4.75 S`$ MSR). Yet because $`\alpha = 16`$ keeps subpackets at $`64\text{ KiB}`$ on $`1\text{ MiB}`$ shards (and $`\ge 4\text{ KiB}`$ all the way down to $`64\text{ KiB}`$ shards), `Shared16` completely eliminates `4 KiB` sector overread, reads at most **`2` contiguous extents per helper**, and delivers **`2.69x` physical `4 KiB` cut (`2.56x` worst-target)** in **`152.6 KiB` RAM** — outperforming standard `16+4` CLAY physically across `64 KiB .. 1 MiB`!

---

## 2.3 Physical Subpacket Permutations & Layout Bounds

A physical layout is a bijection $`\pi : \{0, \dots, \alpha - 1\} \to \{0, \dots, \alpha - 1\}`$ mapping logical subpacket $`z`$ to physical disk slot $`p = \pi(z)`$ (`src/profiles/clay/clay_layouts.cpp`). Re-indexing subpackets leaves the algebraic code unchanged while dramatically reshaping both `4 KiB` sector overlap and contiguous extent count $`R`$:

| Layout | Construction & Verified Bounds |
| :--- | :--- |
| **Linear** | Identity $`p = z`$. Digit $`g`$ reads $`q^{t - g - 1}`$ runs (up to `256` runs for $`g = 0`$ at $`\alpha = 1024`$). |
| **Balanced C4** | Quaternary Gray construction ($`\alpha = 256`$), advancing its two two-digit Gray indices in a repeating `9:7` schedule. Maximum **`19` runs**. |
| **Balanced C5** | Extends `C4` with a fifth digit ($`\alpha = 1024`$) in a `3:1` schedule. Maximum **`64` runs**. |
| **Hot-Group** | Swaps a designated hot group's digit into the most significant position, yielding **`1` contiguous run** for that group. |
| **Sector-Aware** (`layout = 4`) | Specialized for $`q = 4, t = 5`$ ($`\alpha = 1024`$): groups subpackets into 32 high-bit classes with $`2 \times 2`$ low-bit packing inside `4 KiB` sectors. At $`S = 1\text{ MiB}`$, each helper reads **`84–92` of 256 sectors** (`2.41x` physical cut, `b_P = 9`). |
| **Shared-Rotate** (`layout = 7`) | For `Shared16` ($`\alpha = 16`$): rotates the first Gray digit by helper position and swaps digits for odd helper groups. Siblings read **`1` full run**; partial helpers read **at most `2` runs of 2 planes** (`<= 2` extents). |
| **Helper-Minimax** (`layout = 6`) | Helper-specific compressed-signature permutations for $`q = 4`$, $`k = 9, \dots, 16`$ (`src/profiles/clay/clay_minimax_tables.hpp`). |

The two-digit quaternary Gray sequence underlying `Balanced C4/C5` and `Shared-Rotate` is:

```text
0, 1, 5, 6, 10, 11, 15, 12, 4, 7, 3, 2, 14, 13, 9, 8
```

### Exact Signature-Transition Lower Bound for `Helper-Minimax`

Consider a fixed helper node $`h`$ in a $`q = 4`$ stripe ($`k \in \{9, \dots, 16\}`$) and let $`m_g \in \{0, 1, 2, 3, 4\}`$ be the number of active failed-node targets in **every** group $`g \in \{0, \dots, t - 1\}`$ (excluding only the helper node $`h`$ itself, since in standard CLAY MSR a helper also supplies $`\alpha / 4`$ planes for its $`m_{g_h} \le 3`$ same-group siblings). Each subpacket $`z`$ presents a compressed signature recording which active failure targets select $`z`$. Define the number of distinct active signatures $`N`$ and full-group count $`f`$:

```math
N = \prod_g \min(4, m_g + 1), \qquad f = \lvert \{g : m_g = 4\} \rvert.
```

Because every step between adjacent physical slots $`p - 1 \to p`$ can change the active-target membership along at most one transition per group, summing extent-opening transitions across all targets yields the exact minimax lower bound:

```math
R_{\max} \ge \left\lceil \frac{N + f - 1}{2 \sum_g m_g - 4 f} \right\rceil.
```

All **14 embedded permutations** in `clay_minimax_tables.hpp` attain this bound with equality:

| Geometry ($`k + 4`$) | Full-Group Helper $`R_{\max}`$ | Shortened-Group Helper $`R_{\max}`$ |
| :--- | ---: | ---: |
| `9+4` | `9` | `6` |
| `10+4` | `11` | `10` |
| `11+4` | `13` | `13` |
| `12+4` | `15` | — |
| `13+4` | `26` | `17` |
| `14+4` | `35` | `29` |
| `15+4` | `43` | `39` |
| `16+4` | `47` | — |

---

[← Ch. 1: Repair I/O & 4 KiB Coalescing](01-distributed-storage-repair-io.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Ch. 3: Wide-Stripe Cyclic & Transposed-Parity →](03-wide-cyclic-and-transposed-parity.md)
