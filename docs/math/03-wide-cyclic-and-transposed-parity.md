# Chapter 3: Wide-Stripe Cyclic, Cyclotomic & Transposed-Parity MDS

[← Ch. 2: CLAY MSR & Shared16](02-clay-msr-and-shared16.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Ch. 4: LRC Family →](04-lrc-sumrank-frob-and-transpose.md)

> [!NOTE]
> **What you'll learn in this chapter:** Three exact-MDS array code families for wide `64+16` stripes without MSR's $`16^5`$ sub-packetization explosion — Odd-Abelian Grouped Cyclic DFT (`201`/`202`), Binary Cyclotomic Quotient Rings (`211`–`213`), and Transposed-Parity MDS `Flat T16` (`230`, `8.6875 S` single-node repair = `7.37x` cut in `1` extent) together with its complete **19-theorem Lean 4 formalization**.

---

## 3.1 Odd-Abelian Grouped Cyclic DFT (`Profiles 201 & 202`)

Because $`15`$ is odd ($`\gcd(15, 2) = 1`$), the group algebra $`\mathbb{F}_{2^8}[G]`$ over the finite Abelian group

```math
G = (\mathbb{Z} / 15\mathbb{Z})^{g - 1}, \qquad \alpha = 15^{g - 1}, \qquad \omega_{15} = \mathtt{0x02}^{17} = \mathtt{0x98} \in \mathbb{F}_{2^8}^{\times}
```

splits semisimply under a $`(g - 1)`$-dimensional DFT (`src/profiles/cyclic/cyclic_dft.cpp`):

- **`201` (`DFT_G3`):** $`g = 3`$ groups, $`\alpha = 15^2 = 225`$.
- **`202` (`DFT_G4`):** $`g = 4`$ groups, $`\alpha = 15^3 = 3375`$.

Nodes partition into $`g`$ balanced contiguous groups with constraints $`15 \le r \le \lfloor n / g \rfloor`$ and $`\lceil n / g \rceil \le 30`$. For node $`i`$ in group $`a \in \{0, \dots, g - 1\}`$ at local index $`u`$, set

```math
\beta_i = \mathtt{0x02}^{2 a + \lfloor u / 15 \rfloor}\, \omega_{15}^{u \bmod 15}.
```

Let $`e_a \in G`$ be the $`a`$-th standard basis shift for $`a \lt g - 1`$ and $`e_{g - 1} = 0`$. The spatial parity-check equations over $`w \in G`$ are:

```math
\sum_{i = 0}^{n - 1} \beta_i^j\, X_i(w + j e_{a_i}) = 0 \qquad (0 \le j < r).
```

Taking the $`(g - 1)`$-dimensional DFT at frequency $`\xi \in G`$ converts shifts into scalar multipliers with evaluation points

```math
x_i(\xi) = \beta_i\, \omega_{15}^{-\xi_{a_i}} \qquad (\xi_{g - 1} := 0).
```

Because the cosets $`\mathtt{0x02}^{2 a + \lfloor u / 15 \rfloor} \langle \omega_{15} \rangle`$ are pairwise disjoint across groups and sub-blocks, all $`n`$ evaluation points $`x_i(\xi)`$ are distinct at every frequency $`\xi`$, giving exact Vandermonde MDS recovery of any $`r`$ node failures.

### Grouped Repair Volume & `Gray-Bucket` Coalescing

To repair one failed node in a group of size $`M`$, rows $`0, \dots, 14`$ fold into a single cyclic projection along $`e_{a_f}`$: the $`M - 1`$ surviving same-group helpers supply full shards, while each of the $`n - M`$ foreign-group helpers supplies only $`1/15`$ of its subpackets (row `15` provides an independent check witness whenever $`r \ge 16`$):

```math
B = \left( M - 1 + \frac{n - M}{15} \right) S.
```

At `64+16` ($`n = 80`$, $`M = 20`$ for `G4`), $`B = (19 + 60 / 15) S = \mathbf{23 S}`$ (`64 / 23 = 2.7826x` logical cut). Pairing `201`/`202` with `LYNX_GRAY_BUCKET = 5` packs foreign-helper slices into `1` extent (`201`) or `2` extents (`202`) inside **`7.3 KiB` live workspace**.

---

## 3.2 Binary Cyclotomic Quotient Rings (`Profiles 211, 212, 213`)

Profiles `211`–`213` replace $`\mathbb{F}_{2^8}`$ spatial arithmetic with cyclic polynomial rings over $`\mathbb{F}_2`$ (`src/profiles/cyclic/cyclic_f2.cpp`):

```math
R_p = \mathbb{F}_2[Z] / (\Phi_p(Z)), \qquad \alpha = \varphi(p), \qquad \sum_{i = 0}^{n - 1} Z^{j i}\, X_i(Z) \equiv 0 \pmod{\Phi_p(Z)}.
```

The exact cyclotomic polynomials over $`\mathbb{F}_2`$ are:

```math
\Phi_{255}(Z) = \frac{(Z^{255} + 1)(Z^3 + 1)(Z^5 + 1)(Z^{17} + 1)}{(Z + 1)(Z^{15} + 1)(Z^{51} + 1)(Z^{85} + 1)}, \qquad
\Phi_{257}(Z) = \sum_{i = 0}^{256} Z^i, \qquad
\Phi_{4369}(Z) = \frac{\sum_{i = 0}^{16} Z^{257 i}}{\sum_{i = 0}^{16} Z^i}.
```

> [!IMPORTANT]
> **Products of fields, not single extension fields:** Over $`\mathbb{F}_2`$, $`\Phi_p(Z)`$ factors into $`\varphi(p) / \mathrm{ord}_p(2)`$ irreducible factors (Frobenius orbits), so each ring $`R_p`$ decomposes via the Chinese Remainder Theorem into a direct product of extension fields — **not** a single field.

| Profile | $`p`$ | $`\alpha = \varphi(p)`$ | Transform Field | Primitive $`p`$-th Root | Frobenius Orbits | CRT Subroots |
| :--- | ---: | ---: | :--- | :--- | ---: | :--- |
| **`211`** | `255` | `128` | $`\mathbb{F}_{2^8}`$ | `0x02` | `16` | Order-17: $`\mathtt{0x02}^{120} = \mathtt{0x3B}`$ |
| **`212`** | `257` | `256` | $`\mathbb{F}_{2^{16}}`$ | $`\omega_{257} = \gamma_{16}^{255} = \mathtt{0xA40F}`$ | `16` | Rader generator $`3 \bmod 257`$ (`5,695` muls) |
| **`213`** | `4369` | `4096` | $`\mathbb{F}_{2^{16}}`$ | $`\omega_{4369} = \gamma_{16}^{15} = \mathtt{0x63F3}`$ | `256` | Order-17: $`\omega_{4369}^{2313} = \mathtt{0x0060}`$; order-257: $`\omega_{4369}^{2057} = \mathtt{0x6DE0}`$ |

Here $`\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \mathtt{0x20})`$ over `0x11D` with primitive generator $`\gamma_{16} = \mathtt{0x0104}`$, and Rader's prime-length FFT uses integer generator $`3`$ modulo both $`17`$ and $`257`$.

---

## 3.3 Transposed-Parity MDS `Flat T16` (`Profile 230`)

`Profile 230` (`LYNX_PROFILE_TRANSPOSE_FLAT_T16`, `src/profiles/cyclic/transpose_flat_t16.cpp`) achieves a **`7.37x` physical `4 KiB` single-node repair cut in `1` contiguous extent per helper** on `64+16` ($`k = 64, r = 16, n = 80, \alpha = a = 16`$).

### Degree-16 Extension Field & Coupled Matrix Equation

Extend the `0x11D` base field $`F = \mathbb{F}_{2^8}`$ to the degree-16 field $`E_{16}`$ (16 bytes per symbol) with twist scalar $`\gamma`$:

```math
E_{16} = F[z] / (z^{16} + z^3 + z + \mathtt{0x06}), \qquad \gamma = 1 + z.
```

Arrange the $`n = 80`$ shards of $`a = 16`$ planes each as an **$`n \times a`$ matrix** $`X \in E_{16}^{80 \times 16}`$ (row $`c`$ = node $`c`$, column $`t`$ = plane $`t`$). External data node $`i \in \{0, \dots, 63\}`$ maps to internal column $`c = 16 + i`$, and external parity $`64 + p`$ maps to $`c = p`$, with group assignment $`\mathrm{grp}(c) = c \bmod 16`$ (16 groups of $`M = 5`$ nodes). Define three scalar matrices over the base field $`F = \mathbb{F}_{2^8}`$:

- $`V = [I_{16} \mid C] \in F^{16 \times 80}`$ with unit-column-sum normalized Cauchy entries

```math
C_{p, c} = \frac{(p \oplus c)^{-1}}{\sum_{j = 0}^{15} (j \oplus c)^{-1}} \qquad (0 \le p < 16,\;\; 16 \le c < 80);
```

- $`U \in F^{16 \times 80}`$ the group-incidence matrix ($`U_{g, c} = 1`$ iff $`c \bmod 16 = g`$);
- $`P \in F^{16 \times 16}`$ the projection matrix ($`P = I_{16}`$ in production `Flat T16`).

An array $`X \in E_{16}^{n \times a}`$ is a valid codeword iff its coupled transposed-parity syndrome vanishes:

```math
V X + \gamma P (U X)^{\mathsf{T}} = 0.
```

### Closed-Form Systematic Encoder

Partitioning $`X = \begin{pmatrix} X_P \\ X_D \end{pmatrix}`$, $`V = [I_r \mid V_D]`$, and $`U = [U_P \mid U_D]`$ with $`U_P P = I_a`$ and $`1 - \gamma^2 \ne 0`$ (in characteristic 2, $`1 + \gamma^2 = z^2 \ne 0`$), multiplying the parity equation on the left by $`U_P`$ yields a $`2 \times 2`$ transpose relation for $`Y := U X`$:

```math
C' = -V_D X_D, \qquad Y_0 = U_D X_D + U_P C', \qquad Y = \frac{Y_0 - \gamma Y_0^{\mathsf{T}}}{1 - \gamma^2}, \qquad X_P = C' - \gamma P Y^{\mathsf{T}}.
```

### Exact Repair Volumes (`Flat T16`, `64+16`)

To heal a single failed node $`f`$ in group $`g = \mathrm{grp}(f)`$, the decoder reads full shards ($`16`$ planes) from the $`M - 1 = 4`$ same-group helpers and **only plane $`g`$** ($`1`$ plane, **`1` contiguous extent**) from each of the $`n - M = 75`$ foreign-group helpers. Projecting the syndrome onto column $`g`$ eliminates the unknown non-group transpose entries via a rank-one column update, uniquely solving for all 16 planes of node $`f`$:

| Recovery Operation | Helper Planes Read | Shard Equivalents | Physical `4 KiB` Cut | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Single-node repair** | $`4(16) + 75 = 139`$ | **`8.6875 S`** | **`7.3669x`** (`7.37x`) | `1` contiguous extent per helper |
| **Cross-group pair** (3,000 pairs) | $`8(16) + 70(2) = 268`$ | **`16.75 S`** | `3.8209x` | 2 planes from each of 70 foreign helpers |
| **Same-group pair** (160 pairs) | $`13(67) + 3(33) = 970`$ | **`60.625 S`** | `1.0557x` | Full multi-plane recovery |
| **Diagonal single-plane** (internal) | $`63 + 1 = 64`$ | **`4.00 S`** | — | Reads plane $`t`$ from 63 data + parity $`64 + t`$ |

*(Implementation note: the internal diagonal single-plane routine exists in `transpose_flat_t16.cpp`, while the public repair planner currently rejects sub-shard target requests.)*

### Multi-Erasure Coupled-Recurrence Nonsingularity & Collision-Quotient Boundary

For general $`e`$-erasure decoding ($`1 \le e \le 16`$) affecting $`m = \lvert G_E \rvert`$ groups ($`m_2`$ erased-parity groups and $`d_G = m - m_2`$ surviving-parity affected groups, with $`d_E = e - m_2 \ge d_G`$ erased data shards and $`16 - m`$ idle parity rows $`p \notin G_E`$), augmenting the selected check set $`R_E`$ with surviving idle parity rows partitions $`G_E`$ into $`[J, P, H]`$ of sizes $`m_1 = \lvert J \rvert = \max(0,\, d_E - (16 - m))`$, $`m_2 = \lvert P \rvert`$, and $`m_3 = \lvert H \rvert = d_G - m_1`$. Eliminating $`R_E`$ reduces Stage 1 to two coupled $`F`$-linear operators on $`E_{16}`$:

```math
\mathcal{L}_{DD}(Y_{JJ}) = Y_{JJ} + \gamma B_{DD} Y_{JJ}^{\mathsf{T}}, \qquad \mathcal{L}_{PD}(Y_{PJ}) = Y_{PJ} + \gamma^2 Y_{PJ} B_{DD}^{\mathsf{T}},
```

where $`B_{DD} \in F^{m_1 \times m_1}`$ ($`m_1 \le 16`$). In $`E_{16}`$ over $`F = \mathbb{F}_{2^8}`$ (`0x11D`), $`\gamma = 1 + z`$ has minimal polynomial $`g^{16} + g^3 + g^2 + \mathtt{0x07} \in F[g]`$, so $`\gamma^{16} + \gamma^3 + \gamma^2 + \mathtt{0x07} = 0`$ in $`E_{16}`$, $`[F(\gamma):F] = [F(\gamma^2):F] = 16`$, and $`\mathtt{0x07}^2 = \mathtt{0x15}`$:

1. **Compositum Eigenvalue Nonsingularity:** Over $`\overline{F}`$, the eigenvalues of $`B_{DD} \otimes (\gamma^2 I)`$ and of the squared transpose operator $`W \mapsto \gamma^2 B_{DD} W B_{DD}^{\mathsf{T}}`$ have the form $`\lambda \gamma^2`$ and $`\lambda \mu \gamma^2`$ for eigenvalues $`\lambda, \mu`$ of $`B_{DD}`$ of degree $`d_1, d_2 \le m_1 \le 16`$ over $`F`$. Whenever $`d_1, d_2 \lt 16`$, $`[F(\lambda, \mu):F] = \operatorname{lcm}(d_1, d_2)`$ cannot be divisible by the prime power $`16 = 2^4`$, so $`\gamma^{-2} \notin F(\lambda, \mu)`$ and $`1 + \lambda \mu \gamma^2 \ne 0`$ unconditionally; the remaining irreducible $`m_1 = 16`$ case is excluded from kernel collision by global `Flat T16` MDS uniqueness (`transposed_parity_mds_charTwo`).
2. **Affine-Rank Quotient & Collision-Class Rank Boundary:** Let $`\pi_{\mathrm{hi}}(x) = x \mathbin{\&} \mathtt{0xF0} \in \{0, 16, 32, 48, 64\}`$ denote the high-nibble projection of each selected internal point $`x \in \{0, \dots, 79\}`$. Without low-nibble residue collisions ($`m = 16`$), when the high-nibble projections $`\pi_{\mathrm{hi}}(x)`$ of all 16 selected points lie in an $`\mathbb{F}_2`$-affine coset $`a + W_0 \subset \{0, 16, 32, 48, 64\}`$ ($`\lvert W_0 \rvert \in \{1, 2, 4\}`$, full-point affine coset size $`16 \lvert W_0 \rvert \in \{16, 32, 64\}`$), the high-nibble subspace polynomial $`w_0(y) = \prod_{u \in W_0}(y \oplus u)`$ satisfies $`w_0(y \oplus a) = w_0(y) \oplus w_0(a)`$, forcing an exact affine quotient of dimension $`K = 16 / \lvert W_0 \rvert \in \{16, 8, 4\}`$. When duplicate low-nibble residues occur ($`m \lt 16`$) and the projected high-nibble differences $`\pi_{\mathrm{hi}}(x) \oplus \pi_{\mathrm{hi}}(x')`$ span an $`\mathbb{F}_2`$-linear subspace $`W_{\mathrm{hi}} \subset \mathbb{F}_{2^8}`$ of size $`\lvert W_{\mathrm{hi}} \rvert \in \{2, 4, 8\}`$ (collision classes $`K = 16 / \lvert W_{\mathrm{hi}} \rvert \in \{8, 4, 2\}`$, full-point affine span of cardinality $`\le 16 \lvert W_{\mathrm{hi}} \rvert`$ with equality — $`32`$, $`64`$, and $`128`$ — on the three witnesses below), however, the summed $`m \times m`$ group-quotient matrix $`Q_{GG}`$ is **not** universally nonsingular: although $`\operatorname{rank}(Q_{GG}) \ge K`$ always holds, minor deficiencies $`\operatorname{rank}(Q_{GG}) = m - 1`$ arise across all three collision classes $`K \in \{8, 4, 2\}`$ (for example, under `0x11D`, external shard sets `{0,5,6,8,9,11,17,18,19,21,22,24,25,28,29,31}` at $`K = 8, m = 12`$; `{0,1,3,12,13,17,25,26,27,29,38,40,41,43,44,47}` at $`K = 4, m = 11`$; and `{4,12,15,19,23,25,30,33,38,46,47,50,51,52,60,61}` at $`K = 2, m = 11`$). Any collision-quotient shortcut must therefore validate $`\operatorname{rank}(Q_{GG}) = m`$ before inversion.
3. **Production SIMD Erasure Solvers (`src/profiles/cyclic/cyclic_simd_t16.cpp`):**
   - **Idle-Row Direct & Reduced Solve (`E5`):** Whenever $`d_E \le 16 - m`$ (equivalently $`e + m - m_2 \le 16`$, including all $`e \le 8`$), $`m_1 = 0`$ eliminates the coupled $`\mathcal{L}_{DD}`$ solve completely (and when $`m_2 = 0`$ as well, $`m_1 + m_2 = 0`$ bypasses Stage 1 altogether); checked decode replays all $`16 - e`$ residual equations in $`Q_E`$ (including $`H`$) before committing output bytes.
   - **Itoh–Tsujii Frobenius Norm Setup (`E1`):** For monic $`f(x) = \min_F(B_{DD}) = x^d + \sum_{i = 0}^{d - 1} f_i x^i`$ ($`f_d = 1`$) and $`E = F[g]/(g^{16} + g^3 + g^2 + \mathtt{0x07})`$, forms the reciprocal polynomial $`L(g, x) = \sum_{i = 0}^{d} f_i g^{-2 i} x^{d - i} \bmod f(x) = f_0 \sum_{i = 0}^{d - 1} f_i x^i + \sum_{i = 1}^{d - 1} f_i g^{-2 i} x^{d - i} + g^{-2 d}`$ (well-defined even when $`f(0) = 0`$), evaluates $`W(g, x) = \prod_{k = 1}^{15} \sigma^k(L)`$ and $`N(x) = W(g, x) L(g, x) = \prod_{k = 0}^{15} \sigma^k(L) \in F[x]/(f(x))`$ via a 6-product coefficient-Frobenius chain ($`\sigma : g \mapsto g^{256}`$, scalar norm exponent $`(256^{16} - 1)/255`$), inverts $`N(x) \bmod f(x)`$ over $`F`$ (with $`(x + 1)`$ deflation when $`f(1) = 0`$), and contracts four batched Kronecker products.
   - **Immutable `Cross` PD Operator (`E2`):** Precomputes $`R^{-1} = (I_{m_1} + A_0 + \mathtt{0x15}\, B_{DD}^{16})^{-1}`$, $`A_0, A_1, A_2`$, and $`B_{DD}, B_{DD}^2, B_{DD}^4, B_{DD}^8`$ in `2,048 B` of `const` plan state (`sizeof(T16ErasureDecodePlan) = 71,488 B = 69.8125 KiB`), solving $`\mathcal{L}_{PD}`$ in native AoS via `e16_xor_mul_gamma_pow_aos`.
   - **7-ISA Wire-Basis Reciprocal (`E3`):** Evaluates $`\mathcal{L}_{DD}^{-1}`$ in the Zeta basis $`\{(1 + z)^h\}_{h=0}^{15}`$ via in-register bit-plane transpose and $`2 \times 4`$ outer-product steps (`t16_wire_reciprocal`, `+0 B` workspace).

---

## 3.4 Machine-Checked Lean 4 Formalization (19 Theorems)

[`proofs/transposed_parity_mds/`](../../proofs/transposed_parity_mds/README.md) formalizes Transposed-Parity MDS array codes in **Lean `v4.35.0-rc2` + Mathlib** under namespace `TransposedParityMds` (`Challenge.lean` $`\leftrightarrow`$ `Solution.lean`, zero `sorry`, verified against `lake build`, `lake comparator`, `nanoda`, and `con-ron`).

### Exact 19-Theorem Inventory

| # | Lean Theorem Name | Module | Result |
| ---: | :--- | :--- | :--- |
| 1 | `transposed_parity_mds_unique_recovery` | `MDS.lean` | General finite-field MDS uniqueness ($`a = 2^k`$) |
| 2 | `transposed_parity_mds_charTwo` | `MDS.lean` | Characteristic-2 specialization ($`\deg \min_F(\gamma) = a`$) |
| 3 | `transposed_parity_mds_quadratic` | `MDS.lean` | Arbitrary-field two-plane MDS ($`a = 2, \gamma^2 \notin F`$) |
| 4 | `systematic_codeword_iff` | `MDS.lean` | Exact closed-form systematic encoder characterization |
| 5 | `det_smul_add_colOuterBasis` | `FlatRepair.lean` | $`\det(\gamma R + w e_g^{\mathsf{T}}) = \gamma^a \det R + \gamma^{a - 1} \det R^{(g \leftarrow w)}`$ |
| 6 | `det_smul_one_add_colOuterBasis` | `FlatRepair.lean` | $`\det(\gamma I + w e_g^{\mathsf{T}}) = \gamma^{a - 1}(\gamma + w_g)`$ |
| 7 | `flat_single_node_repair_unique` | `FlatRepair.lean` | End-to-end flat single-node repair uniqueness |
| 8 | `flatRepairVolume_eq_formula` | `FlatRepair.lean` | General flat bandwidth $`M - 1 + \frac{n - M - (r - a)}{a}`$ |
| 9 | `flat_T16_repair_bandwidth` | `FlatRepair.lean` | Exact `Flat T16` single-node volume: $`139 / 16 = 8.6875 S`$ |
| 10 | `flat_T8_repair_bandwidth` | `FlatRepair.lean` | Exact `Flat T8` single-node volume: $`67 / 4 = 16.75 S`$ |
| 11 | `rack_single_node_repair_unique` | `RackRepair.lean` | Conditional rack-aware aggregated repair uniqueness |
| 12 | `rack_T8_cross_rack_bandwidth_achieves_cutset` | `RackRepair.lean` | `Rack T8` cross-rack volume $`7 / 2 = 3.50 S`$ = cut-set |
| 13 | `rackShiftMatrix_nilpotent` | `RackRepair.lean` | $`M^5 = 0`$ and $`(M^4)_{4, 3} = c`$ (exact index 5 for $`c \ne 0`$) |
| 14 | `rack_error_tag_identity` | `RackRepair.lean` | $`(x I_8 - M) a(x) = x^4 (e_3 + (\lambda - c/x) e_7)`$ |
| 15 | `rack_five_moment_error_localization` | `RackRepair.lean` | Unique localization of a single nonzero remote error |
| 16 | `rack_five_moment_corrupt_repair_unique` | `RackRepair.lean` | Joint failed-node + corrupt-remote-disk recovery |
| 17 | `nonvacuous_flat_T16_64_plus_16` | `NonVacuity.lean` | Constructive symbolic `64+16` `Flat T16` witness over $`\mathbb{F}_{2^8}`$ |
| 18 | `nonvacuous_flat_T8_64_plus_16` | `NonVacuity.lean` | Constructive symbolic `64+16` `Flat T8` witness over $`\mathbb{F}_{2^8}`$ |
| 19 | `nonvacuous_rack_T8_64_plus_16` | `NonVacuity.lean` | Constructive symbolic `64+16` `Rack T8` witness over $`\mathbb{F}_{2^8}`$ |

### Principal Hypotheses, Flat vs. Rack Identities & Scope Boundaries

- **MDS Hypotheses (`EigenvalueObstruction.lean`, `MDS.lean`):** $`a = 2^k`$ ($`k \ge 1`$), scalar MDS check matrix $`V`$, unit column sums (`HasUnitColSums`) for $`V, U, P`$, and minimal-polynomial degree $`\deg \min_F(\gamma^2) = a`$ (in characteristic 2, $`\deg \min_F(\gamma) = a`$ suffices; for $`a = 2`$, any field with $`\gamma^2 \notin F`$ works).
- **General Flat Bandwidth Formula (`flatRepairVolume_eq_formula`):** With $`a`$ groups of size $`M`$ and $`r - a`$ omitted stragglers,

```math
\frac{B_{\mathrm{flat}}}{S} = M - 1 + \frac{n - M - (r - a)}{a}.
```

  At `64+16` ($`n = 80, r = 16`$): setting $`a = 16, M = 5`$ gives `139/16 = 8.6875 S` (`flat_T16_repair_bandwidth`); setting $`a = 8, M = 10`$ (8 omitted stragglers) gives `67/4 = 16.75 S` (`flat_T8_repair_bandwidth`). **Note the distinction:** the Lean `16.75 S` theorem certifies **Flat T8 single-node repair**, whereas the C++ `Flat T16` implementation independently achieves the same numeric volume (`268/16 = 16.75 S`) for **cross-group pair repair**.
- **Rack 5-Moment Localization (`RackRepair.lean`):** With shift matrix $`M(v_0, \dots, v_7) = (v_1, v_2, v_3, 0, v_5, v_6, v_7, c v_3)`$,

```math
(x I_8 - M)\, a(x) = x^4 \big(e_3 + (\lambda - c / x)\, e_7\big).
```

  Unique recovery of a failed node alongside one corrupt remote disk additionally assumes the projection/shift identities, invertible $`A P`$, nonzero evaluation points $`x_i`$, and injective corruption tags $`\lambda_{\mathrm{grp}(i)} - c / x_i`$.
- **Explicit Scope Boundaries:** The Lean formalization does not exhaustively verify the C++ `0x11D` lookup tables or prove an information-theoretic cut-set converse; `nonvacuous_rack_T8_64_plus_16` certifies ordinary 4-moment rack repair without instantiating all extra 5-moment hypotheses.

---

[← Ch. 2: CLAY MSR & Shared16](02-clay-msr-and-shared16.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md) · [Ch. 4: LRC Family →](04-lrc-sumrank-frob-and-transpose.md)
