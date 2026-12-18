# Chapter 6 — Exact-MDS `r = 6` Regenerating Codes (`SHARED16_R6` & `FLAT64_R6`)

> **Navigation:** [Overview](../../README.md) · [Math in 5 Minutes](../../math.md) · [Chapter Index](../../math_details.md) · [← Ch. 5: VTC & References](05-vtc-integrity-and-references.md)

This chapter specifies Lynx's two six-parity ($`r = 6`$) exact-MDS regenerating profiles: **`LYNX_PROFILE_SHARED16_R6` (`Profile 105`, `6+6..18+6`, $`\alpha = 16`$)** for symmetric data and parity single-node repair, and **`LYNX_PROFILE_FLAT64_R6` (`Profile 106`, `6+6..24+6`, heterogeneous $`\alpha = 6 + 4`$)** for peak cold-DRAM throughput and wide `k <= 24` scaling. Both profiles operate over the primitive Reed–Solomon base field $`\mathbb{F}_{2^8} = \mathbb{F}_2[x]/(x^8 + x^4 + x^3 + x^2 + 1)`$ (`0x11D`, generator `0x02`) and share the exact `47`-export `LYNX_1.0` C11 ABI, `A2` NVMe coalescer, `A3` Verify-Then-Commit `SHA-256` integrity, and `7`-ISA zero-spill kernel architecture.

---

## 6.1 Outer Systematic MDS Generators: Consecutive Vandermonde ($`k \le 10`$) & `ASR-RS` ($`k \gt 10`$)

For $`r = 6`$ parity shards, both profiles build a systematic $`6 \times k_{\mathrm{outer}}`$ base-field generator matrix $`G \in \mathbb{F}_{2^8}^{6 \times k_{\mathrm{outer}}}`$ ($`[\,G \mid I_6\,]`$ exact MDS) tailored to two width regimes (`FLAT64_R6` sets $`k_{\mathrm{outer}} = k`$, whereas prefix-shortened `SHARED16_R6` sets $`k_{\mathrm{outer}} = k_0 = 4 \max(4, \lceil(k+6)/4\rceil) - 6 \in \{10, 14, 18\}`$ with omitted data nodes $`D_j = 0`$ for $`k \le j \lt k_0`$):

1. **$`k \le 10`$ — Prefix-Shortened Consecutive Vandermonde:** Evaluates on integer field elements $`0, 1, \dots, 15 \in \mathbb{F}_{2^8}`$ with parity anchor $`p_{\mathrm{start}} = 10`$:

```math
V_D = \bigl[\, c^{r} \,\bigr]_{0 \le r \lt 6,\; 0 \le c \lt k}, \qquad
V_P = \bigl[\, (10 + c)^{r} \,\bigr]_{0 \le r \lt 6,\; 0 \le c \lt 6}, \qquad
G = V_P^{-1} V_D,
```

unlocking exact `20`-multiply bit-0 XOR symmetry on the canonical `10+6` stripe (§6.2).

2. **$`k \gt 10`$ — Augmented Self-Reciprocal Reed–Solomon (`ASR-RS`, Correspondence with Jeff Reid `<jeffareid@jeffareid.net>`):** On wider stripes (`11+6` through `24+6`), parities $`P_0 \dots P_4`$ form a systematic degree-5 cyclic RS remainder (with $`P_p`$ multiplying $`x^p`$, so $`P_0`$ is the constant term and $`P_4`$ is the $`x^4`$ coefficient) modulo the palindromic self-reciprocal generator over $`\alpha = \mathtt{0x02} \in \mathbb{F}_{2^8}`$ (`0x11D`):

```math
g_5(x) = \prod_{m=-2}^{2} (x \oplus \alpha^{m}) = x^5 \oplus \mathtt{0xCE}\,x^4 \oplus \mathtt{0xE6}\,x^3 \oplus \mathtt{0xE6}\,x^2 \oplus \mathtt{0xCE}\,x \oplus 1,
```

while $`P_5`$ extends the consecutive root locus from $`\{\alpha^{-2}, \dots, \alpha^{2}\}`$ to six consecutive powers $`\{\alpha^{-2}, \dots, \alpha^{3}\}`$ via simultaneous Horner evaluation of the degree-5 codeword $`C_5(x)`$ at $`\alpha^3 = \mathtt{0x08}`$:

```math
C_5(x) = \bigoplus_{j=0}^{k_{\mathrm{outer}}-1} D_j x^{k_{\mathrm{outer}} + 4 - j} \;\oplus\; \bigoplus_{p=0}^{4} P_p x^{p}, \qquad
P_5 = C_5(\alpha^3).
```

Because $`g_5`$ is palindromic with unit constant term, each LFSR feedback step costs **2 constant multiplies** (`0xCE`, `0xE6`) plus `1` Horner multiply (`0x08`) for $`P_5`$ — cutting full 6-parity layer-1 encode from $`6 k_{\mathrm{outer}}`$ multiplies to **$`3 k_{\mathrm{outer}} + 4`$ nontrivial multiplies** after omitting the initial multiplication of zero ($`3 k_{\mathrm{outer}} + 5`$ literal multiply evaluations in the unsimplified loop; `52` nontrivial vs `96` on `16+6`, `76` vs `144` on `24+6`). `clay_r6_asr_rs_for_isa` dispatches specialized register-resident LFSR kernels on `Scalar`, `AVX-512`, `AVX-512+GFNI`, and `NEON`, while `SSSE3`, `AVX2`, and `AVX2+GFNI` evaluate the identical systematic matrix $`G`$ via batched `matvec_3rows`.

| Profile | ID | Supported $`k`$ | Outer Systematic $`G`$ | Extension Field & Twist Constant | Exhaustive 6-Loss MDS Support |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **`SHARED16_R6`** | `105` | `6..10` | Consecutive Vandermonde ($`p_{\mathrm{start}} = 10`$) | $`E_2`$ (`2 B`): $`a_0 = \mathtt{0x20}`$ | All $`\binom{16}{6} = 8{,}008`$ patterns (`10+6` mother) |
| **`SHARED16_R6`** | `105` | `11..18` | `ASR-RS` at mother $`k_0 \in \{14, 18\}`$ | $`E_2`$ (`2 B`): $`a_0 = \mathtt{0x2B}`$ | All $`\binom{20}{6} = 38{,}760`$ (`14+6`) & $`\binom{24}{6} = 134{,}596`$ (`18+6`) |
| **`FLAT64_R6`** | `106` | `6..10` | Consecutive Vandermonde ($`p_{\mathrm{start}} = 10`$) | $`E_2`$ (`2 B`): $`a_{0,6} = a_{0,4} = \mathtt{0x20}`$ | All $`18{,}656`$ patterns across $`k = 6..10`$ (`8,008` on `10+6`) |
| **`FLAT64_R6`** | `106` | `11..16` | `ASR-RS` at stripe width $`k`$ | $`E_2`$ (`2 B`): $`a_{0,6} = \mathtt{0x2B},\; a_{0,4} = \mathtt{0x60}`$ | All $`225{,}709`$ patterns across $`k = 11..16`$ (`74,613` on `16+6`) |
| **`FLAT64_R6`** | `106` | `17..24` | `ASR-RS` at stripe width $`k`$ | $`E_4`$ (`4 B`): $`c_0 = \mathtt{0x06}`$ | All $`\binom{30}{6} = 593{,}775`$ patterns (`24+6`, `0` singular across $`k = 17..24`$) |

*Note (Coupled-Array & All-Width MDS vs Outer-Minor Checks):* Checking $`6 \times 6`$ outer RS minors (or only the widest `Flat64` $`k`$) is insufficient for coupled or transposed array codes because `FLAT64_R6` builds `ASR-RS` directly at width $`k`$ while grouping data columns modulo $`\alpha \in \{6, 4\}`$. As locked by Negative Controls B, C, and D plus 11 permanent regression cases in `tests/clay_r6/test_clay_r6.cpp`, naive Cauchy + $`E_2`$ (`0x20`) drops rank on `16+6`, unadjusted $`a_0 = \mathtt{0x20}`$ on `18+6` `Shared16` drops rank on `2 / 134,596` supports, and $`(0x20, 0x27)`$ on `Flat64` passes `16+6` yet drops rank on `11` intermediate $`k \in \{12..15\}`$ supports. Selecting irreducible constants $`a_0 = \mathtt{0x2B}`$ (`Shared16` $`k \gt 10`$) and $`(a_{0,6}, a_{0,4}) = (\mathtt{0x2B}, \mathtt{0x60})`$ (`Flat64` $`11 \le k \le 16`$) achieves **`100%` full rank across every shipped width and erasure support**.

---

## 6.2 20-Multiply XOR-Symmetric Consecutive Vandermonde (`10+6`)

On the canonical `10+6` stripe ($`D = \{0..9\}`$, $`P = \{10..15\}`$), a direct $`6 \times 10`$ matrix-vector product over $`\mathbb{F}_{2^8}`$ costs **`60` byte multiplies**. Because consecutive pairs $`(2j, 2j+1)`$ satisfy $`(2j+1) = (2j) \oplus 1 = (2j) + 1`$ in characteristic 2, evaluating the Lagrange basis polynomials at bit-0 mirror pairs $`(p, p \oplus 1)`$ induces an exact **bit-0 involutory symmetry** on every row pair $`(P_{2m}, P_{2m+1})`$ ($`m \in \{0, 1, 2\}`$):

For input bytes $`b_0, \dots, b_9`$, define the five pair sums and right-hand inputs

```math
y_j = b_{2j+1}, \qquad s_j = b_{2j} \oplus b_{2j+1} \quad (j = 0, \dots, 4),
```

along with the shared prefix XORs $`Y = y_0 \oplus y_1 \oplus y_2 \oplus y_3`$, $`W = s_0 \oplus s_1 \oplus s_2 \oplus s_3`$, $`y_{04} = y_0 \oplus y_4`$, and $`s_{04} = s_0 \oplus s_4`$. Then each parity pair $`(u_m, v_m) = (P_{2m}, P_{2m+1})`$ evaluates with **7 byte multiplies**:

```math
\begin{aligned}
u_0 &= 129\,s_0 \oplus 175\,s_1 \oplus 210\,s_2 \oplus 254\,s_3 \oplus 3\,s_4 \oplus 22\,Y \oplus y_{04} \oplus y_1, &
v_0 &= u_0 \oplus 22\,W \oplus s_{04} \oplus s_1, \\
p_{191} &= 191\,s_0, \\
u_1 &= p_{191} \oplus 98\,s_1 \oplus 6\,s_2 \oplus 223\,s_3 \oplus 5\,s_4 \oplus 104\,Y \oplus y_{04} \oplus y_2, &
v_1 &= u_1 \oplus 104\,W \oplus s_{04} \oplus s_2, \\
u_2 &= p_{191} \oplus 76\,s_1 \oplus 85\,s_2 \oplus 160\,s_3 \oplus 7\,s_4 \oplus 126\,Y \oplus y_{04} \oplus y_3, &
v_2 &= u_2 \oplus 126\,W \oplus s_{04} \oplus s_3.
\end{aligned}
```

Because rows `2` and `4` share the exact $`s_0`$ coefficient $`191`$ (`0xBF`), $`p_{191}`$ is computed once and reused across both pairs, cutting all six `10+6` parity shards to exactly **`20` $`\mathbb{F}_{2^8}`$ multiplies** (`xorsym_20mul_10to6`) — a **`3.0×` multiply reduction** over standard `60`-mul RS. The same bit-0 symmetry extends dynamically at plan time to `21`-mul symmetric 6-loss decode (`xorsym_pair_10in`, `3` pairs × `7` muls) and `14`-mul 1-loss repair (`try_build_xorsym_4x10_rows0123`, `2` pairs × `7` muls).

---

## 6.3 `SHARED16_R6` (`Profile 105`, `6+6..18+6`, $`\alpha = 16`$)

### Quadratic Artin–Schreier Field $`E_2`$ & Half-Multiply Involutory Coupling $`T_z`$

In `Clay101` ($`r = 4`$), pairwise subpacket coupling uses a base-field scalar $`c = \mathtt{0x07} \in \mathbb{F}_{2^8}`$. Lifting directly to $`r = 6`$ with a base-field scalar fails MDS: as verified by Negative Control A in `tests/clay_r6/test_clay_r6.cpp`, coupling `10+6` `Shared16` with $`c = \mathtt{0x07}`$ collapses to rank **`95 < 96`** on the erasure pattern $`\{0, 2, 4, 7, 11, 13\}`$.

`SHARED16_R6` eliminates every base-field cancellation by lifting payload symbols to the quadratic Artin–Schreier extension field

```math
E_2 = \mathbb{F}_{2^8}[z] / (z^2 + z + a_0), \qquad
a_0 = \begin{cases} \mathtt{0x20} & (k \le 10,\; a_0^{-1} = \mathtt{0x6C}), \\ \mathtt{0x2B} & (11 \le k \le 18,\; a_0^{-1} = \mathtt{0x4A}). \end{cases}
```

Every `128 B` payload strip is laid out as `[64B lo][64B hi]`, representing `64` parallel $`E_2`$ elements $`A = a_l + z a_h`$. Multiplication by the generator $`z`$ uses $`z^2 = z \oplus a_0`$:

```math
z \cdot (d_l + z d_h) = (a_0 d_h) + z (d_l \oplus d_h),
```

which costs **only `1` $`\mathbb{F}_{2^8}`$ multiply per `2` payload bytes (`0.5` muls/byte)** — hence **Half-Multiply coupling**. Defining the $`2 \times 2`$ pairwise coupling transform $`T_z`$ on paired subpackets $`(A, B) \in E_2^2`$ via $`\Delta = A \oplus B`$:

```math
T_z(A, B) = \bigl(\, A \oplus z(A \oplus B),\;\; B \oplus z(A \oplus B) \,\bigr)
= \begin{pmatrix} 1 \oplus z & z \\ z & 1 \oplus z \end{pmatrix}
\begin{pmatrix} A \\ B \end{pmatrix}.
```

**Proposition 6.1 (Exact Involution & Mixed-Peel Inversion).** Over any characteristic-2 field $`E_2`$, $`T_z^2 = I`$:

```math
(1 \oplus z)^2 \oplus z^2 = (1 \oplus z^2) \oplus z^2 = 1, \qquad
z(1 \oplus z) \oplus (1 \oplus z)z = 0.
```

Moreover, given one uncoupled data coordinate $`D`$ and the coupled parity coordinate $`B' = z D \oplus (1 \oplus z) P`$, setting $`U = B' \oplus D = (1 \oplus z)(D \oplus P)`$ and using $`(1 \oplus z)^{-1} = a_0^{-1} z`$ (since $`z(1 \oplus z) = z \oplus z^2 = a_0`$) recovers the uncoupled parity $`P`$ and coupled data $`A'`$ with **one scalar multiply by $`a_0^{-1}`$** (`shared16_peel_mixed_tz`):

```math
P = D \oplus a_0^{-1} z\, U, \qquad A' = U \oplus P.
```

Because $`z \notin \mathbb{F}_{2^8}`$ while all outer matrix entries lie in $`\mathbb{F}_{2^8}`$, every coupled $`6`$-erasure system decomposes into Tarjan strongly connected components over $`E_2`$ that remain nonsingular across all $`\binom{16}{6} = 8{,}008`$ patterns on `10+6`, all $`\binom{20}{6} = 38{,}760`$ patterns on `14+6`, and all $`\binom{24}{6} = 134{,}596`$ patterns up to `18+6`. In CTest `clay_r6_mds_mothers`, all `857,760` six-mother patterns are rank-certified under locked SHA-256 `80e0033c969e65e19d3ba1e3bbd2c6dcc7256da8643ee93b87c2101c22ef6a82` alongside all `244,365` quadratic `FLAT64_R6` $`k = 6..16`$ patterns (`225,709` across $`k = 11..16`$) under locked SHA-256 `19b8c31bfdd7be0f9237df10432ddfbf490cf1d7d8966b262781ecee56a7dcff`, backed by compile-time `consteval` Rabin irreducibility `static_assert`s on every $`E_2`$ and $`E_4`$ modulus.

### All-Node Symmetric Repair, `Shared-Rotate` Layouts & Centralized 2-Loss Repair

Mother nodes $`m \in [0, 4t - 1]`$ ($`t = \max(4, \lceil (k+6)/4 \rceil) \le 6`$) partition into $`t`$ groups of `4` nodes ($`g = \lfloor m / 4 \rfloor`$, $`v = m \bmod 4`$) folded onto the two quaternary plane digits $`z = x + 4y \in \{0..15\}`$ ($`x, y \in \{0..3\}`$). Every real node (both data and parity!) pairs across the parity of its group index $`g \bmod 2`$:

- **Single-Node Repair (Data *and* Parity Symmetric):** Rebuilding failed mother node $`m_f = 4 g_f + u_f`$ (axis $`d_f = g_f \bmod 2`$, buddy $`b_f = u_f \oplus 1`$) picks a distinct **same-axis** partner $`g_p \ne g_f`$ ($`g_p \equiv d_f \pmod 2`$) and omits **only** the `2` non-buddy partner nodes $`4 g_p + (u_f \oplus 2)`$, $`4 g_p + (u_f \oplus 3)`$ (`0` B). Real partner $`4 g_p + u_f`$ reads `8` planes ($`1/2`$ shard: digits $`\{u_f, b_f\}`$), real buddy $`4 g_p + b_f`$ reads `4` planes ($`1/4`$ shard: digit $`u_f`$), a real 3rd same-axis hub $`4 g + u_f`$ (only when $`g_f`$ has a 2nd distinct real partner on that axis — absent on odd-axis $`t = 5`$ and virtual shortened slots) reads `16` planes (`1` shard), and all other real helpers (including $`m_f`$'s real same-group siblings for off-diagonal peeling) read `4` planes ($`1/4`$ shard, digit $`u_f`$). On `10+6` ($`t = 4`$), **`13` helpers (`0` full + `1` half + `12` quarter)** read **$`\tfrac{1}{2} + 12 \cdot \tfrac{1}{4} = 3.50\,S`$** (**`896` vs `2,560` `4K` sectors at `1 MiB`**, **`-65.0%`**, `2.86×` cut).
- **`Shared-Rotate` Physical Plane Maps (`Layout-64K+` & `Layout-32K`):**
  - For $`L_{16} = S / 16 \ge 4096\text{ B}`$ ($`S \ge 64\text{ KiB}`$), `kUw64` rotates the `16` logical planes per node via $`(x, y) = (u \oplus v, w \oplus v)`$ (even $`g`$) or $`(w \oplus v, u \oplus v)`$ (odd $`g`$) so every single-node repair reads **`<= 2` contiguous extents per helper** with `0` sector overread (`56 / 224 / 896` sectors at `64K / 256K / 1M`).
  - For $`S = 32\text{ KiB}`$ ($`L_{16} = 2\text{ KiB}`$, two planes per `4 KiB` sector), `kAw32` packs cross-axis repair pairs into adjacent `2 KiB` halves of the same `4 KiB` sector, eliminating cross-axis overread (`36` sectors vs `80` RS, **`-55.0%`** even at `32 KiB`).
- **Centralized Two-Node Partial-Read Repair:** Solving any two failed nodes reads only the union of the planes required to close their coupled cycles, cutting `10+6` dual-loss reads from `10.0 S` (`2,560` sectors) to **`6.00 S`** (**`1,536` sectors**, **`-40.0%`**).

---

## 6.4 `FLAT64_R6` (`Profile 106`, `6+6..24+6`, Heterogeneous $`\alpha = 6 + 4`$)

### Zero-Tail Frobenius Shard Decomposition ($`S = 6 L_6 + 4 L_4`$)

`FLAT64_R6` partitions each shard of $`S`$ bytes ($`S \ge 4096`$, $`512 \mid S`$) with **zero padding tail** into two independent linear-layout components: a `6`-plane **`Flat6`** component of plane size $`L_6`$ and a `4`-plane **`Flat4`** component of plane size $`L_4`$:

```math
S = 6 L_6 + 4 L_4.
```

Specifically (`clay_r6_split_flat64_sizes` evaluates three priority branches in order):
1. **`4 KiB` $`L_4`$ branch:** Whenever $`S \ge 17{,}920`$ and $`1536 \mid (S - 16384)`$ (`64 KiB`, `256 KiB`, `1 MiB`), fix $`L_4 = 4096\text{ B}`$ (`1` sector) and $`L_6 = (S - 16384) / 6`$ — giving $`L_6 = 8, 40, 168\text{ KiB}`$ (`2`, `10`, `42` exact `4 KiB` sectors: $`6 \times 168 + 4 \times 4 = 1024\text{ KiB}`$).
2. **`2 KiB` $`L_4`$ branch:** Otherwise, whenever $`S \ge 9{,}728`$ and $`1536 \mid (S - 8192)`$ (`32 KiB`, `128 KiB`, `512 KiB`), fix $`L_4 = 2048\text{ B}`$ and $`L_6 = (S - 8192) / 6`$ — giving $`(L_6, L_4) = (4, 2)\text{ KiB}`$ at `32 KiB`, $`(20, 2)\text{ KiB}`$ at `128 KiB`, and $`(84, 2)\text{ KiB}`$ at `512 KiB`.
3. **General Frobenius fallback:** Otherwise, for $`512 \mid S`$ ($`m = S / 512 \ge 8`$), set $`b \equiv 2m \pmod 3`$ with $`b \in \{1, 2, 3\}`$ ($`b = 3`$ when $`3 \mid m`$) and $`a = (m - 2b)/3`$, giving $`L_6 = 256 a`$, $`L_4 = 256 b`$, $`6 L_6 + 4 L_4 = S`$.

### Transposed Parity Twists over $`E_2`$ (`k <= 16`) & Quartic $`E_4`$ (`17 <= k <= 24`)

In a component of $`\alpha \in \{6, 4\}`$ planes, data node $`j \in [0, k-1]`$ belongs to group $`g(j) = j \bmod \alpha`$. First, the outer systematic matrix $`G`$ generates uncoupled layer-1 parities $`L^{(1)}_{p, t} = \bigoplus_{j=0}^{k-1} G_{p,j} X_{j, t}`$ independently on each plane $`t \in [0, \alpha - 1]`$ (using `20`-mul `xorsym_20mul_10to6` when $`k = 10`$, and $`3k+4`$-nontrivial-mul `ASR-RS` when $`k \gt 10`$). Defining the group-aggregated plane matrix $`Y_{t, p} = \bigoplus_{0 \le j \lt k,\; j \bmod \alpha = t} X_{j, p}`$, each parity shard $`p \lt \alpha`$ on every plane $`t \in [0, \alpha - 1]`$ (including the diagonal $`t = p`$, matching `flat64_apply_twist_and_store`) receives the additive **transposed extension-field twist** $`\theta Y_{t, p} = \theta (Y^{\mathsf{T}})_{p, t}`$:

```math
P_{p, t} =
\begin{cases}
L^{(1)}_{p, t} \oplus \theta \displaystyle\bigoplus_{\substack{0 \le j \lt k \\ j \bmod \alpha = t}} X_{j, p} & \text{if } p \lt \alpha, \\[10pt]
L^{(1)}_{p, t} & \text{if } p \ge \alpha.
\end{cases}
```

Eliminating uncoupled planes reduces any six-node erasure pattern with $`g_E`$ active erased data groups to a normalized operator on $`Y \in E^{g_E \times g_E}`$ with active-group coupling matrix $`B \in \mathbb{F}_{2^8}^{g_E \times g_E}`$ (requiring no invertibility assumption on $`B`$):

```math
L(Y) = Y \oplus \theta B Y^{\mathsf{T}}, \qquad
\det L = \det(I \oplus \theta B)\,\det(I \oplus \theta^2 \wedge^2 B),
```

which follows by triangularizing $`B`$ over an algebraic closure (diagonal entries contribute $`1 \oplus \theta \lambda_i`$ and off-diagonal pairs contribute $`1 \oplus \theta^2 \lambda_i \lambda_j`$), where the twist generator $`\theta`$ is:
- **$`k \in [6, 16]`$ (`2 B` strips, `flat_e2_twist_add`):** $`\theta = z \in E_2 = \mathbb{F}_{2^8}[z]/(z^2 + z + a_0)`$ with $`(a_{0,6}, a_{0,4}) = (\mathtt{0x20}, \mathtt{0x20})`$ ($`a_0^{-1} = \mathtt{0x6C}`$) for $`k \le 10`$ and $`(\mathtt{0x2B}, \mathtt{0x60})`$ ($`a_{0,6}^{-1} = \mathtt{0x4A},\; a_{0,4}^{-1} = \mathtt{0x24}`$) for $`11 \le k \le 16`$, costing `0.5` muls/byte (`1` multiply per `128 B` strip pair).
- **$`k \in [17, 24]`$ (`4 B` strips, `flat_e4_twist_add`):** $`\theta = u \in E_4 = \mathbb{F}_{2^8}[u]/(u^4 + u^3 + u^2 + \mathtt{0x06})`$ stored in `256 B` `[4 × 64B]` strips:

```math
u \cdot (x_0 + u x_1 + u^2 x_2 + u^3 x_3) = (c_0 x_3) + u\, x_0 + u^2 (x_1 \oplus x_3) + u^3 (x_2 \oplus x_3) \qquad (c_0 = \mathtt{0x06}),
```

costing **only `1` $`\mathbb{F}_{2^8}`$ multiply per `4` payload bytes (`0.25` muls/byte!)** and achieving exact MDS across all **$`\binom{30}{6} = 593{,}775`$** six-node erasures up to `24+6`!

### Why Heterogeneous `6 + 4` Excels on Data 1-Loss & 2-Loss Repair

- **Data Single-Disk Repair:** Rebuilding data node $`f`$ reads each component $`\alpha \in \{6, 4\}`$ (group $`g_\alpha = f \bmod \alpha`$) independently: full component bytes $`\alpha L_\alpha`$ from same-group data peers ($`h \lt k,\; h \bmod \alpha = g_\alpha`$) plus **plane $`g_\alpha`$ only** ($`L_\alpha`$) from every other surviving data shard and every participating parity row (all `6` parities $`p \in [0, 5]`$ on `Flat6`; parities $`p \in [0, 3]`$ on `Flat4`, coalescing into `1–2` extents/helper). Because $`L_4 = 4\text{ KiB}`$ is `1.56%` of `1 MiB`, `4 KiB` sectors drop by **`-66.4%`** on `10+6` (`859` vs `2,560`), **`-67.5%`** on `16+6` (`1,330` vs `4,096`), and **`-69.2%`** on `18+6`/`24+6` (`1,419`/`1,890`).
- **Dual-Disk Repair:** Whenever a component's two failed nodes occupy **distinct groups** ($`f_1 \not\equiv f_2 \pmod \alpha`$) and its `2`-plane reduced operator is invertible, that component reads $`2/\alpha`$ of its planes from partial-read helpers (otherwise falling back to full-component decode on that component, e.g. same-group `10+6` `{0, 6}` = `2,550` sectors or `16+6` `{0, 12}` = `4,096` sectors). Distinct-group pairs (`{0, 1}`) cut `1 MiB` `4 KiB` sectors by **`-39.7%`** on `10+6` (`1,544` vs `2,560`; `{0, 2}` = `1,542`), **`-41.4%`** on `16+6` (`2,400`), and **`-44.1%`** on `18+6`/`24+6` (`2,576`/`3,432`) in **`1–4` coalesced extents per partial-read helper** under `LYNX_IO_MIN_BYTES` (e.g. `1` extent on `10+6` `{0, 1}` helper `6`, `4` on `{0, 2}` helper `1`).
- **Parity Single-Disk Tradeoff:** Because `FLAT64_R6` couples data nodes onto parity planes without coupling parities back onto data, rebuilding a single failed *parity* shard reads all $`k`$ data shards (`2,560` sectors on `10+6`). Deployments requiring symmetric sub-shard repair for *both* data and parity disks select `SHARED16_R6` (`105`).

---

## 6.5 Karatsuba `e2_lincomb_128` & Zero-Spill 7-ISA Execution

Multi-erasure solvers over $`E_2`$ repeatedly evaluate $`r \times c`$ matrix-vector products ($`1 \le r \le 4`$) on `128 B` `[64B lo][64B hi]` strips. Every $`E_2`$-linear multiplication by $`\alpha = u + z v \in E_2`$ acts on $`(x_l, x_h) \in \mathbb{F}_{2^8}^2`$ via the $`2 \times 2`$ matrix

```math
M(\alpha) = \begin{pmatrix} m_{00} & m_{01} \\ m_{10} & m_{11} \end{pmatrix}
= \begin{pmatrix} u & a_0 v \\ v & u \oplus v \end{pmatrix},
\qquad \text{which satisfies } m_{10} = m_{00} \oplus m_{11}.
```

Exploiting $`m_{10} = m_{00} \oplus m_{11}`$, `ClayR6E2Coeff` stores only the three bytes $`(c_0, c_1, c_2) = (m_{00}, m_{01}, m_{11})`$ and computes each matrix-vector term using **3 $`\mathbb{F}_{2^8}`$ multiplies** instead of 4:

```math
p = c_0 x_l, \qquad t = c_1 x_h, \qquad q = c_2 (x_l \oplus x_h), \qquad
r_l \mathrel{\oplus}= p \oplus t, \qquad r_h \mathrel{\oplus}= p \oplus q.
```

Indeed, $`r_l = u x_l \oplus a_0 v x_h`$ and $`r_h = u x_l \oplus (u \oplus v)(x_l \oplus x_h) = v x_l \oplus (u \oplus v) x_h`$. Special-casing `kind == 2` ($`v = 0`$, `2` muls), `kind == 1` (identity, `0` muls), and `kind == 0` (skip) lets `e2_lincomb_128` hold up to `4` output rows (`8` `ZMM` accumulators on AVX-512) completely in registers across all `7` ISAs (`AVX-512+GFNI`, `AVX-512`, `AVX2+GFNI`, `AVX2`, `SSSE3`, baseline `ARMv8.0-A NEON`, `Scalar`) with **`0` `%zmm` spills**, **`0` ARM64 `Q`-register spills**, stack frames `<= 1,680 B`, and cache-size-gated non-temporal stores (`stripe_bytes * workers > 16 MiB` with per-function `_mm_sfence()`).

Base-field $`3`$-, $`4`$-, and $`6`$-row matrix-vector passes execute as one or two batches of `matvec_3rows`. On `SSSE3`, `AVX2`, `AVX2+GFNI`, `AVX-512`, and `NEON`, `matvec_3rows` employs **`2-Vec` paired-register LUT sharing** (*Correspondence with Jeff Reid `<jeffareid@jeffareid.net>`*): advancing two consecutive vectors (`2 × W` bytes: `32 B` on `SSSE3`/`NEON`, `64 B` on `AVX2`, `128 B` on `AVX-512`) per input column builds or loads each `GFNI` affine matrix or 4-bit split-nibble `PSHUFB`/`TBL` table once across both vectors, while `AVX-512+GFNI` uses an unrolled `4-Vec` (`256 B`) `VGF2P8AFFINEQB` pipeline — halving table-setup overhead on 16-register ISAs with zero wire changes and zero register spills.
