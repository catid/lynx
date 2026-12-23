# Chapter 3: Wide-Stripe `64+16` Transposed-Parity MDS (`Flat-T16`) & Lean 4 Proofs

> **Navigation:** [5-Min Overview](../../math.md) · [Chapter Index](../../math_details.md) · [Prev: Ch. 2](02-clay-shared16-and-layouts.md) · [Next: Ch. 4](04-lrc-sumrank-and-cauchy.md)

> [!NOTE]
> **What you'll learn in this chapter:** How **`Cyc230 Flat-T16` (`LYNX_PROFILE_TRANSPOSE_FLAT_T16 = 230`)** achieves exact 16-failure MDS tolerance and a planned **`1024 / 139 ≈ 7.37×` physical `4 KiB` single-disk repair cut in `1` contiguous extent per helper** on 80-node `64+16` stripes without classical all-helper CLAY's $`16^5`$ sub-packetization blowup — together with its SIMD multi-erasure solvers and all **26 machine-checked Lean 4 theorems**.

---

## 3.1 Degree-16 Extension Field & Coupled Transposed-Parity Equation

Classical all-helper CLAY on `64+16` requires $`\alpha = 16^5 = 1{,}048{,}576`$ subpackets per shard (cf. [Ye & Barg, 2017](05-vtc-integrity-and-references.md#ref-yebarg2017)). **`Profile 230`** (`src/profiles/cyclic/transpose_flat_t16.cpp`, `cyclic_simd_t16.cpp`) keeps **$`\alpha = a = 16`$** by extending the `0x11D` base field $`F = \mathbb{F}_{2^8}`$ to the degree-16 field $`E_{16}`$ (16 bytes per symbol) with twist element $`\gamma`$:

```math
E_{16} = F[z] / (z^{16} + z^3 + z + \mathtt{0x06}), \qquad \gamma = 1 + z.
```

Each subpacket of $`L`$ bytes comprises $`L / 16`$ independent extension-symbol lanes. On each lane independently, arrange the $`n = 80`$ shards of $`a = 16`$ planes as an **$`n \times a`$ matrix** $`X \in E_{16}^{80 \times 16}`$ (row $`c`$ = internal node $`c`$, column $`t`$ = plane $`t`$). External data node $`i \in \{0, \dots, 63\}`$ maps to internal index $`c = 16 + i`$, and external parity $`64 + p`$ maps to $`c = p`$, assigning nodes into 16 balanced groups of $`M = 5`$ via $`\mathrm{grp}(c) = c \bmod 16`$. Define three scalar matrices over the base field $`F = \mathbb{F}_{2^8}`$:

- $`V = [I_{16} \mid C] \in F^{16 \times 80}`$ with unit-column-sum normalized Cauchy entries

```math
C_{p, c} = \frac{(p \oplus c)^{-1}}{\sum_{j = 0}^{15} (j \oplus c)^{-1}} \qquad (0 \le p \lt 16,\;\; 16 \le c \lt 80);
```

- $`U \in F^{16 \times 80}`$ the group-incidence matrix ($`U_{g, c} = 1`$ iff $`c \bmod 16 = g`$);
- $`P_{\mathrm{proj}} = I_{16} \in F^{16 \times 16}`$ the projection matrix.

An array $`X \in E_{16}^{80 \times 16}`$ is a valid `Flat-T16` codeword iff its coupled transposed-parity syndrome vanishes on every lane:

```math
V X + \gamma P_{\mathrm{proj}} (U X)^{\mathsf{T}} = 0.
```

### Closed-Form Systematic Encoder

Partitioning $`X = \begin{pmatrix} X_P \\ X_D \end{pmatrix}`$, $`V = [I_{16} \mid V_D]`$, and $`U = [U_P \mid U_D]`$ with $`U_P P_{\mathrm{proj}} = I_{16}`$ and $`1 + \gamma^2 = z^2 \ne 0`$ in characteristic 2, left-multiplying the parity equation by $`U_P`$ yields a closed-form $`2 \times 2`$ transpose relation for $`Y := U X`$:

```math
C' = -V_D X_D, \qquad Y_0 = U_D X_D + U_P C', \qquad Y = \frac{Y_0 - \gamma Y_0^{\mathsf{T}}}{1 - \gamma^2}, \qquad X_P = C' - \gamma P_{\mathrm{proj}} Y^{\mathsf{T}}.
```

### Exact Repair Volumes (`Flat-T16`, `64+16`)

To rebuild any single failed node $`f`$ in group $`g = \mathrm{grp}(f)`$, the decoder reads full shards ($`16`$ planes) from the $`M - 1 = 4`$ same-group helpers and **only plane $`g`$ (`1` plane, `1` contiguous extent)** from each of the $`75`$ foreign-group helpers. Projecting the syndrome onto column $`g`$ cancels unknown non-group transpose entries via a rank-one column update, recovering all 16 planes of node $`f`$ uniquely across all 80 data and parity targets identically (for sector-aligned shards with $`65536 \mid S_{\mathrm{eff}}`$):

| Recovery Operation | Helper Planes Read | Normalized Volume $`B / S`$ | Planned `4 KiB` Cut | Max Helper Extents |
| :--- | ---: | ---: | ---: | :---: |
| **Single-node repair** (all 80 targets) | $`4(16) + 75 = 139`$ | **`139 / 16 = 8.6875`** | **`1024 / 139 ≈ 7.37×`** | **`1`** |
| **Cross-group pair** (`3,000` pairs) | $`8(16) + 70(2) = 268`$ | **`268 / 16 = 16.75`** | `3.82×` (`256 / 67`) | `≤ 2` *(375 pairs: 1; 2,625: 2)* |
| **Same-group pair** (`160` pairs) | $`33(16) + 34(13) + 11(0) = 970`$ | **`970 / 16 = 60.625`** | `1.06×` (`512 / 485`) | `≤ 1` *(33 full, 34 partial, 11 skipped)* |

#### Multi-Stripe `GF(16)` Phase Rotation (`lynx_flat_t16_logical_to_physical_slot`)

Under static node-to-disk assignment, the `160` same-group pairs ($`b_1 = b_2`$) read $`60.625 S`$ on every stripe. Partitioning the `80` physical disks into five 16-disk banks — parity bank $`a = 0`$ (nodes `64..79`, identity) and four data banks $`a = 1 + \lfloor d / 16 \rfloor \in \{1, 2, 3, 4\}`$ (nodes `0..63`) — the involutory placement helper `lynx_flat_t16_logical_to_physical_slot(node, stripe_id)` maps logical node $`(a, b)`$ in stripe phase $`s = \mathrm{stripe\_id} \bmod 16`$ to physical slot

```math
b_{\mathrm{phys}} = b \oplus (a \cdot s) \quad \text{in } \mathbb{F}_{2^4} \cong \mathbb{F}_2[x]/(x^4 + x + 1) \;\; (\mathtt{0x13}),
```

requiring zero wire-descriptor or parity-byte changes. Same-bank physical disk pairs ($`600`$ pairs) never share a group ($`16.75 S`$ always), while cross-bank pairs ($`2{,}560`$ pairs) satisfy $`(a_1 \oplus a_2) s = b_1 \oplus b_2`$ at a **unique** phase $`s \in \{0, \dots, 15\}`$. Across any window of $`W`$ consecutive stripes, every physical disk pair collides at most $`\lceil W / 16 \rceil`$ times, achieving the minimax worst-pair horizon mean

```math
\overline{B}_{\max}(W) = \left(16.75 + \frac{43.875 \lceil W / 16 \rceil}{W}\right) S \implies \overline{B}_{\max}(16) = \frac{15(16.75) + 60.625}{16}\, S = \frac{2495}{128}\, S = 19.4921875\, S,
```

a **`3.11×` worst-pair reduction** over static placement (`60.625 S -> 19.4921875 S`) while preserving the `18.97152 S` uniform-pair mean and single-stripe `LYNX_2.0` compatibility.

---

## 3.2 Multi-Erasure Coupled-Recurrence Nonsingularity & SIMD Solvers

For general $`e`$-erasure decoding ($`1 \le e \le 16`$) touching $`m = \lvert G_E \rvert`$ groups ($`m_2`$ erased-parity groups and $`d_G = m - m_2`$ surviving-parity affected groups, with $`d_E = e - m_2 \ge d_G`$ erased data shards and $`16 - m`$ idle parity rows $`p \notin G_E`$), augmenting the check set $`R_E`$ with surviving idle parity rows partitions $`G_E`$ into $`[J, P, H]`$ of sizes $`m_1 = \max(0,\, d_E - (16 - m))`$, $`m_2 = \lvert P \rvert`$, and $`m_3 = d_G - m_1`$. Eliminating $`R_E`$ leaves two coupled $`F`$-linear operators on $`E_{16}`$:

```math
\mathcal{L}_{DD}(Y_{JJ}) = Y_{JJ} + \gamma B_{DD} Y_{JJ}^{\mathsf{T}}, \qquad \mathcal{L}_{PD}(Y_{PJ}) = Y_{PJ} + \gamma^2 Y_{PJ} B_{DD}^{\mathsf{T}},
```

where $`B_{DD} \in F^{m_1 \times m_1}`$ ($`m_1 \le 16`$). Setting $`g := \gamma = 1 + z`$ over $`F = \mathbb{F}_{2^8}`$ (`0x11D`), its minimal polynomial is $`g^{16} + g^3 + g^2 + \mathtt{0x07} \in F[g]`$, so $`[F(g) : F] = [F(g^2) : F] = 16`$ and $`\mathtt{0x07}^2 = \mathtt{0x15}`$:

1. **Compositum Eigenvalue Nonsingularity (`EigenvalueObstruction.lean`, `MDS.lean`):** Over $`\overline{F}`$, eigenvalues of $`B_{DD} \otimes (g^2 I)`$ and of the squared transpose operator $`W \mapsto g^2 B_{DD} W B_{DD}^{\mathsf{T}}`$ take the form $`\lambda g^2`$ and $`\lambda \mu g^2`$ for eigenvalues $`\lambda, \mu`$ of $`B_{DD}`$ of degree $`d_1, d_2 \le m_1`$ over $`F`$. Whenever $`d_1, d_2 \lt 16`$, $`[F(\lambda, \mu) : F] = \operatorname{lcm}(d_1, d_2)`$ is not divisible by the prime power $`16 = 2^4`$, so $`g^{-2} \notin F(\lambda, \mu)`$ and $`1 + \lambda \mu g^2 \ne 0`$ unconditionally. When $`m_1 = 16`$, the normalized Cauchy construction gives $`B_{DD}`$ unit column sums, so $`(x - 1)`$ divides its characteristic polynomial and every irreducible factor has degree $`\le 15`$; the exact same degree-$`\lt 16`$ compositum obstruction therefore closes $`m_1 = 16`$ as well.
2. **Collision-Quotient Rank Boundary (16 Selected Internal Points):** For any **16 distinct selected internal points** touching $`m \lt 16`$ low-nibble groups whose high-nibble differences $`\pi_{\mathrm{hi}}(x) \oplus \pi_{\mathrm{hi}}(x')`$ span an $`\mathbb{F}_2`$-subspace $`W_{\mathrm{hi}}`$ of size $`\lvert W_{\mathrm{hi}} \rvert \in \{2, 4, 8\}`$ (with $`16 \le m \lvert W_{\mathrm{hi}} \rvert`$ and $`K = 16 / \lvert W_{\mathrm{hi}} \rvert \in \{8, 4, 2\}`$), the grouped-Lagrange $`m \times m`$ quotient matrix $`Q_{GG}`$ satisfies $`\operatorname{rank}(Q_{GG}) \ge K`$ and can drop to $`\operatorname{rank}(Q_{GG}) = m - 1`$. Production (`cyclic_simd_t16.cpp`) never computes $`\operatorname{rank}(Q_{GG})`$ or assumes quotient invertibility — it inverts $`V_{R_E, E}`$, constructs reduced blocks, and handles rank-deficient quotient supports directly through the coupled recurrence solvers below (exercised by singular witnesses in `tests/test_wave3_infra.cpp`).
3. **Production 7-ISA Erasure Solvers (`src/profiles/cyclic/cyclic_simd_t16.cpp`, `cyclic_engine.cpp`):**
   - **Idle-Row Bypass & Solver Dispatch:** Whenever `allow_idle_rows` is enabled (disabled on partial distinct-group repair) and $`d_E \le 16 - m`$ (including every pattern with $`e \le 8`$), $`m_1 = 0`$ eliminates the coupled $`\mathcal{L}_{DD}`$ solve completely; checked decode replays all $`16 - e`$ residual equations before committing output bytes. When $`m_1 \gt 0`$, `build_t16_erasure_decode_plan` dispatches directly across $`m_1 = 1`$ scalar, $`B_{DD}^2 = c I`$, Frobenius-norm ($`m_1 \ge 6`$), and general coupled-recurrence solvers.
   - **Itoh–Tsujii Frobenius Norm Setup ($`m_1 \ge 6`$):** For monic minimal polynomial $`f(x) = \min_F(B_{DD}) = x^{d_f} + \sum_{i = 0}^{d_f - 1} f_i x^i`$ ($`f_{d_f} = 1`$), forms $`L(g, x) = \sum_{i = 0}^{d_f} f_i g^{-2i} x^{d_f - i} \bmod f(x)`$, evaluates $`W(g, x) = \prod_{k = 1}^{15} \sigma^k(L)`$ and $`N(x) = W(g, x) L(g, x) \in F[x]/(f(x))`$ via a 6-product Frobenius chain ($`\sigma : g \mapsto g^{256}`$), inverts $`N(x) \bmod f(x)`$ over $`F`$ (with $`(x + 1)`$ deflation if $`f(1) = 0`$), and executes four batched matrix operations assembling two Kronecker terms.
   - **Per-Decode `Cross` PD Operator & Wire-Basis Reciprocal:** Sets $`A_0 = B_{DD}^{13} + B_{DD}^{14}`$, $`A_1 = B_{DD}^{14} + B_{DD}^{15}`$, $`A_2 = B_{DD}^{15}`$, and precomputes $`R^{-1} = (I_{m_1} + A_0 + \mathtt{0x15}\, B_{DD}^{16})^{-1}`$ along with powers of $`B_{DD}`$ **once per decode call inside caller-supplied execution workspace** (`sizeof(T16ErasureDecodePlan) = 71,488 B`, passed as `const T16ErasureDecodePlan&` across all strip tiles and MT workers). It solves $`\mathcal{L}_{PD}`$ in AoS via `e16_xor_mul_gamma_pow_aos` and evaluates $`\mathcal{L}_{DD}^{-1}`$ in the Zeta basis $`\{(1 + z)^h\}_{h = 0}^{15}`$ (`t16_wire_reciprocal`, zero additional workspace beyond existing decoder scratch).

---

## 3.3 Machine-Checked Lean 4 Formalization (26 Theorems)

The `proofs/transposed_parity_mds/` package ([Lynx Lean 4 Formalization](05-vtc-integrity-and-references.md#ref-lynx-lean)) formalizes Transposed-Parity MDS array codes, $`\mathbb{F}_{2^8}`$ MR-LRC mother curves (`Profiles 311 & 312`), and physical storage layout bounds in **Lean `v4.35.0-rc2` + Mathlib** under namespace `TransposedParityMds`. All 26 public theorem names are declared in `Solution.lean` and delegate to `prove_<name>` across 8 proof modules (`0` `sorry`, `0` `native_decide`, and no custom axioms — only standard `propext`, `Quot.sound`, `Classical.choice`, verified across 3 independent kernels via `lake build` and `lake comparator`; `Challenge.lean` intentionally holds the 26 statement-only placeholders):

| # | Lean Theorem Name (`Solution.lean`) | Proof Implementation Module | Result |
| ---: | :--- | :--- | :--- |
| 1 | `transposed_parity_mds_unique_recovery` | `MDS.lean` | General finite-field MDS uniqueness ($`a = 2^k`$) |
| 2 | `transposed_parity_mds_charTwo` | `MDS.lean` | Characteristic-2 specialization ($`\deg \min_F(\gamma) = a`$) |
| 3 | `transposed_parity_mds_quadratic` | `MDS.lean` | Arbitrary-field two-plane MDS ($`a = 2, \gamma^2 \notin F`$) |
| 4 | `systematic_codeword_iff` | `MDS.lean` | Exact closed-form systematic encoder characterization |
| 5 | `det_smul_add_colOuterBasis` | `FlatRepair.lean` | $`\det(\gamma R + w e_g^{\mathsf{T}}) = \gamma^a \det R + \gamma^{a - 1} \det R^{(g \leftarrow w)}`$ |
| 6 | `det_smul_one_add_colOuterBasis` | `FlatRepair.lean` | $`\det(\gamma I + w e_g^{\mathsf{T}}) = \gamma^{a - 1}(\gamma + w_g)`$ |
| 7 | `flat_single_node_repair_unique` | `FlatRepair.lean` | End-to-end flat single-node repair uniqueness |
| 8 | `flatRepairVolume_eq_formula` | `FlatRepair.lean` | General flat bandwidth $`M - 1 + \frac{n - M - (r - a)}{a}`$ |
| 9 | `flat_T16_repair_bandwidth` | `FlatRepair.lean` | Exact `Flat-T16` single-node ratio: $`139 / 16 = 8.6875`$ |
| 10 | `flat_T8_repair_bandwidth` | `FlatRepair.lean` | Exact `Flat-T8` single-node ratio: $`67 / 4 = 16.75`$ |
| 11 | `rack_single_node_repair_unique` | `RackRepair.lean` | Conditional rack-aware aggregated repair uniqueness |
| 12 | `rack_T8_cross_rack_bandwidth_achieves_cutset` | `RackRepair.lean` | `Rack-T8` cross-rack ratio $`7 / 2 = 3.50`$ = cut-set |
| 13 | `rackShiftMatrix_nilpotent` | `RackRepair.lean` | $`M^5 = 0`$ and $`(M^4)_{4, 3} = c`$ (exact index 5 for $`c \ne 0`$) |
| 14 | `rack_error_tag_identity` | `RackRepair.lean` | $`(x I_8 - M) a(x) = x^4 (e_3 + (\lambda - c/x) e_7)`$ |
| 15 | `rack_five_moment_error_localization` | `RackRepair.lean` | Unique localization of a single nonzero remote error |
| 16 | `rack_five_moment_corrupt_repair_unique` | `RackRepair.lean` | Unique failed-shard recovery and nonzero remote-error localization |
| 17 | `nonvacuous_flat_T16_64_plus_16` | `NonVacuity.lean` | Existential symbolic `64+16` `Flat-T16` witness over $`\mathbb{F}_{2^8}`$ |
| 18 | `nonvacuous_flat_T8_64_plus_16` | `NonVacuity.lean` | Existential symbolic `64+16` `Flat-T8` witness over $`\mathbb{F}_{2^8}`$ |
| 19 | `nonvacuous_rack_T8_64_plus_16` | `NonVacuity.lean` | Existential symbolic `64+16` `Rack-T8` witness over $`\mathbb{F}_{2^8}`$ |
| 20 | `mr2_gf8_mother_curve_block_symmetry_and_rank` | `ByteMrLrc.lean` | `Profile 311` (`20+2+3`) involutory shear, `[A,A;B,C;C,B]` symmetry, `40`-mul encode & $`3 \times 3`$ MR rank |
| 21 | `mr3_gf8_coset_hyperplane_exclusion_and_rank` | `ByteMrLrc.lean` | `Profile 312` (`21+3+3`) index-2 hyperplane coset exclusion ($`\tau_{312} = 10 \notin H_{312}`$) & $`3 \times 3`$ MR rank |
| 22 | `nonvacuous_mr2_gf256_20_2_3` | `ByteMrLrc.lean` | Symbolic zero-`native_decide` `20+2+3` `Profile 311` witness over $`\mathbb{F}_{2^8}`$ |
| 23 | `nonvacuous_mr3_gf256_21_3_3` | `ByteMrLrc.lean` | Symbolic zero-`native_decide` `21+3+3` `Profile 312` witness over $`\mathbb{F}_{2^8}`$ |
| 24 | `circular_interleaved_burst_recovery_bound` | `LayoutBounds.lean` | `CIRCULAR_INTERLEAVED` burst excess $`\Delta(B(p_0, g + h)) = h`$ (`25/25`, `27/27`) & $`\lvert I \rvert \ge g + h + 1`$ converse |
| 25 | `flat_t16_slot_rotation_horizon_bound` | `LayoutBounds.lean` | `Flat-T16` $`\mathbb{F}_{16}`$ slot rotation $`\le \lceil W / 16 \rceil`$ horizon collision bound, lower bound & $`2495 / 128\,S`$ cycle mean |
| 26 | `clay64_sixty_six_runs_five_extent_lower_bound` | `LayoutBounds.lean` | `64`-plane 3-axis Clay $`\ge 66`$ runs / $`\ge 5`$ active extents minimax lower bound & sharp `= 5` witness |

### Principal Hypotheses & Scope Boundaries

- **Hypotheses:** General MDS (`transposed_parity_mds_unique_recovery`) assumes a finite base field $`F`$, $`a = 2^k`$, unit column sums for $`V`$, $`U`$, and $`P_{\mathrm{proj}}`$, MDS check matrix $`V`$, and $`\deg \min_F(\gamma^2) = a`$ (in characteristic 2, `transposed_parity_mds_charTwo` simplifies this to $`\deg \min_F(\gamma) = a`$); 5-moment rack localization assumes nonzero error amplitude $`\delta \ne 0`$ and injective nonzero remote-rack evaluation tags $`x_i \ne 0`$ (while $`c \ne 0`$ is required specifically for Theorem 13's nilpotency index 5, not localization).
- **General Flat Bandwidth Formula (`flatRepairVolume_eq_formula`):** With $`a`$ groups of size $`M`$ and $`r - a`$ omitted stragglers,

```math
\frac{B_{\mathrm{flat}}}{S} = M - 1 + \frac{n - M - (r - a)}{a}.
```

At `64+16` ($`n = 80, r = 16`$): setting $`a = 16, M = 5`$ gives $`B/S = 139/16 = 8.6875`$ (`flat_T16_repair_bandwidth`); setting $`a = 8, M = 10`$ gives $`B/S = 67/4 = 16.75`$ (`flat_T8_repair_bandwidth`, distinct from C++ `Flat-T16`'s cross-group pair ratio $`268/16 = 16.75`$).

- **Symbolic Proof vs. Production Binary:** `NonVacuity.lean` constructs existential **systematic Vandermonde** witnesses over $`\mathbb{F}_{2^8}`$ (including `Flat-T8` and `Rack-T8` models alongside `Flat-T16`), proving the theorem hypotheses are jointly satisfiable. Concrete production normalized-Cauchy hexadecimal tables and executable C++/SIMD kernels are verified empirically by the CTest suite (not inside Lean), Lean does not prove an information-theoretic cut-set converse, and `nonvacuous_rack_T8_64_plus_16` certifies ordinary 4-moment rack repair without instantiating all extra 5-moment hypotheses.
