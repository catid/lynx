# Chapter 4: Local Repair Codes (`LRC300 MR-SumRank` & `LRC301 Cauchy`)

> **Navigation:** [5-Min Overview](../../math.md) · [Chapter Index](../../math_details.md) · [Prev: Ch. 3](03-wide-stripe-flat-t16-and-lean4.md) · [Next: Ch. 5](05-vtc-integrity-and-references.md)

> [!NOTE]
> **What you'll learn in this chapter:** The excess-erasure budget $`\Delta(I) \le h`$ over augmented local groups $`H_g = D_g \cup \{L_g\}`$, the Sum-Rank Moore construction and ordered field precedence of **`LRC300` (`Profile 300`)**, the 1-byte optimal-distance Normalized Cauchy construction of **`LRC301` (`Profile 301`)**, concise MR / minimum-distance proofs with a concrete non-MR counterexample, and geometry-dependent trade-offs.

---

## 4.1 Locality, Excess Erasure Budget & Maximal Recoverability

A Locally Repairable Code with geometry $`(k, \ell, h)`$ (`cfg.k` = $`k`$, `cfg.l` = $`\ell`$, `cfg.r` = $`h`$, total width $`n = k + \ell + h`$) partitions $`k`$ systematic data shards into $`\ell`$ balanced contiguous **data groups** $`D_0, \dots, D_{\ell - 1}`$, pairs each data group with a local XOR parity

```math
L_g = \bigoplus_{i \in D_g} D_i \qquad (0 \le g \lt \ell),
```

and adds $`h`$ global parities $`P = \{P_0, \dots, P_{h - 1}\}`$ ([Huang et al., ATC '12](05-vtc-integrity-and-references.md#ref-azurelrc2012); [Gopalan et al., 2012](05-vtc-integrity-and-references.md#ref-gopalan2012); [Tamo & Barg, 2014](05-vtc-integrity-and-references.md#ref-tamobarg2014)). Define the **augmented local groups** $`H_g = D_g \cup \{L_g\}`$ ($`\lvert H_g \rvert = \lvert D_g \rvert + 1`$). Any single failure of a **data shard or local parity** inside $`H_g`$ rebuilds by reading only the other $`\lvert D_g \rvert`$ shards in $`H_g`$ (`1` contiguous extent per helper) and XORing them — whereas repairing a failed **global parity** reads all $`k`$ data shards (`1.00×` worst-target cut).

For any erasure support $`I \subseteq \{0, \dots, n - 1\}`$, the **excess erasure count** ([Blaum et al., 2013](05-vtc-integrity-and-references.md#ref-blaum2013)) counts erasures beyond one local parity per augmented group $`H_g`$:

```math
\Delta(I) = \lvert I \cap P \rvert + \sum_{g = 0}^{\ell - 1} \max\!\big(0,\, \lvert I \cap H_g \rvert - 1\big).
```

(For example, erasing one data shard together with its own local parity $`L_g`$ yields $`\lvert I \cap H_g \rvert = 2 \Rightarrow \Delta(I) = 1`$, matching `src/profiles/lrc/lrc_active.cpp`.) Information-theoretically, no $`(k, \ell, h)`$ LRC can recover a pattern with $`\Delta(I) \gt h`$, and the maximum achievable minimum distance is $`d_{\min} = h + 2`$. A code is **Maximally Recoverable (MR / PMDS)** iff **every** pattern $`I`$ satisfying $`\Delta(I) \le h`$ is algebraically recoverable.

---

## 4.2 `LRC300` — Sum-Rank Moore MR-LRC (`LYNX_PROFILE_LRC_MR_SUMRANK`)

`Profile 300` (`src/profiles/lrc/lrc_active.cpp`) implements a linearized Sum-Rank / Moore-matrix MR-LRC ([Martínez-Peñas & Kschischang, 2019](05-vtc-integrity-and-references.md#ref-mpk2019)) with scalar sub-packetization $`\alpha = 1`$, optimal minimum distance $`d_{\min} = h + 2`$, and common admissibility constraints $`1 \le \ell \le k`$, $`1 \le h \le 4`$, $`k + \ell + h \le 256`$.

For Frobenius power $`Q \in \{16, 256\}`$, define the linearized monomials

```math
M_j(a, v) = a^{(Q^j - 1) / (Q - 1)}\, v^{Q^j} \qquad (0 \le j \lt h).
```

Assign each local group $`g \in \{0, \dots, \ell - 1\}`$ the group scalar $`a_g = \gamma^g`$, each within-group data shard $`i`$ the evaluation point $`x_i = \eta^i`$ and linearized weight $`v_i = \sum_{t = 1}^h \gamma^{t - 1} x_i^t`$, and form the $`h \times h`$ parity normalization matrix $`W_{j, c} = M_j(\gamma^{\ell}, \gamma^c)`$. The systematic global-parity coefficient columns are

```math
C_{g, i} = W^{-1} M(a_g, v_i).
```

`src/wire/lynx_wire.cpp` selects the field domain in **strict precedence order** (first matching row wins, where $`k_{\max} = \lceil k / \ell \rceil`$):

| Precedence | Domain Condition | Field | $`Q`$ | $`m`$ | $`\gamma`$ | $`\eta`$ | Production Examples |
| :---: | :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| **1** | $`k_{\max} \le 15,\; \ell \le 14,\; h \le 2`$ | $`\mathbb{F}_{2^8}`$ (`0x11D`) | `16` | `2` | `0x02` | `0x98` | **`(12,2,2)`** (1-byte GFNI) |
| **2** | $`k_{\max} \le 15,\; \ell \le 14,\; h \in \{3, 4\}`$ | $`\mathbb{F}_{2^{16}}`$ (`u^2+u+0x20`) | `16` | `4` | `0x0104` | `0x0098` | **`(16,2,4)`**, **`(32,4,4)`** |
| **3** | $`h \le 2,\; k_{\max} \le 255,\; \ell \le 254`$ | $`\mathbb{F}_{2^{16}}`$ (`u^2+u+0x20`) | `256` | `2` | `0x0104` | `0x0002` | Wide $`h \le 2`$ stripes |

Here $`\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \mathtt{0x20})`$ extends `0x11D` with primitive generator `0x0104`.

### Why the reduced checks have full rank

The ambient extension is $`F=\mathbb{F}_{Q^m}`$ with $`m \ge h`$. The three rows above use $`(Q,m)=(16,2)`$ for $`h\in\{1,2\}`$, $`(16,4)`$ for $`h\in\{3,4\}`$ and $`(256,2)`$ for $`h\in\{1,2\}`$, respectively. The number of Moore rows is $`h`$ even when the extension degree is larger.

For nonzero $`a\in F`$, the norm is

```math
N_{\mathbb{F}_{Q^m}/\mathbb{F}_Q}(a)
= a^{(Q^m - 1)/(Q - 1)} \in \mathbb{F}_Q^{\times}.
```

Since $`\gamma`$ is primitive, its norm generates the group of order $`Q-1`$. Thus $`1,\gamma,\ldots,\gamma^\ell`$ have pairwise distinct norms because $`\ell+1\le Q-1`$. They represent distinct Frobenius conjugacy classes, one per local group and one for the global parity columns.

**Local-parity coordinates have evaluation weight 0.** Use $`x_{L_g}=0`$ and $`v_{L_g}=0`$. Choose one erased pivot in each affected group. Its local XOR equation eliminates it, leaving global columns with weights $`v_i-v_{\mathrm{piv}}`$ by $`\mathbb F_Q`$-linearity. This works whether the pivot is data or local parity.

For $`r_g`$ remaining unknowns in a group, $`r_g\le h`$ whenever $`\Delta(I)\le h`$. In the independent basis elements $`1,\gamma,\ldots,\gamma^{h-1}`$, the first $`r_g`$ coefficients of these differences are $`x_i^t-x_{\mathrm{piv}}^t`$, $`1\le t\le r_g`$. Their determinant is the Vandermonde determinant on the distinct pivot and remaining points, obtained by subtracting the pivot column and expanding along the constant row. Thus each group's weights are independent over $`\mathbb F_Q`$. The erased global parity weights are a subset of the independent powers $`\gamma^c`$.

Undoing the invertible normalization $`W^{-1}`$ now gives a generalized Moore matrix with independent weights within each class and distinct norms across classes. The sum-rank full-rank criterion [of Martínez-Peñas and Kschischang](05-vtc-integrity-and-references.md#ref-mpk2019) gives rank $`\Delta(I)`$ for every $`\Delta(I)\le h`$. The same criterion on the global class alone gives invertibility of $`W`$. Exhaustive checks covered 69,597,782 admissible supports in `(12,2,2)`, `(16,2,4)` and `(32,4,4)`.

- **Authenticated Healing:** Beyond unconditional MR erasure recovery for all $`\Delta(S) \le h`$, `LRC300` supports **`LYNX_EC_AUTH_PMDS`** authenticated silent-corruption healing subject to locator coverage within candidate acceptance budget $`\Delta(E \cup S) \le h - 1`$ plus pure-erasure and pure-global-error exceptions ([Ch. 5](05-vtc-integrity-and-references.md)).

---

## 4.3 `LRC301` — Optimal-Distance Normalized Cauchy LRC (`LYNX_PROFILE_LRC_CAUCHY_OPT`)

`Profile 301` (`LYNX_PROFILE_LRC_CAUCHY_OPT`, `src/profiles/lrc/lrc_active.cpp`) keeps all global-parity arithmetic strictly inside 1-byte $`\mathbb{F}_{2^8}`$ (`0x11D`, $`\alpha = 1`$) under the exact admissibility guard

```math
1 \le \ell \le k, \qquad 1 \le h \le 4, \qquad k + h + 1 \le 256, \qquad k + \ell + h \le 256
```

(ensuring $`1 \le k \le 255 - h`$ subject to $`k + \ell + h \le 256`$, so $`0 \le j \lt k \lt k + a + 1 \le 255`$, guaranteeing both $`k \ne 0`$ and $`(k + a + 1) \oplus j \ne 0`$ in $`\mathbb{F}_{2^8}`$; e.g., `(254,1,1)` is admissible), with normalized Cauchy global parity coefficients:

```math
C_{a, j} = \frac{(k + a + 1)(k \oplus j)}{k \big((k + a + 1) \oplus j\big)} \qquad (0 \le a \lt h,\;\; 0 \le j \lt k).
```

- **Optimal Distance $`d_{\min} = h + 2`$ Proof:** Any $`\le h + 1`$ erasures fall into two cases: (1) if some augmented group $`H_g`$ contains exactly `1` erasure, its local XOR equation $`L_g = \bigoplus_{i \in D_g} D_i`$ resolves that coordinate immediately and leaves $`\le h`$ erasures, which recover uniquely because every $`t \times t`$ submatrix ($`t \le h`$) of the Cauchy global check matrix is nonsingular; (2) if no touched group has a single erasure, then every touched group has $`\ge 2`$ erasures — and with total weight $`\le h + 1`$ and $`\Delta(I) \le h`$, substituting one local XOR equation per touched group eliminates $`\ge 1`$ unknown while appending the all-ones local-parity row to the normalized Cauchy global matrix yields full column rank across all $`\le h + 1`$ columns (`0` failures within distance $`h + 2`$). Conversely, erasing $`h + 2`$ positions within one group (or $`2`$ positions in one group plus $`h`$ global parities) yields excess $`\Delta = h + 1 \gt h`$, proving $`d_{\min} \le h + 2`$ and hence exact $`d_{\min} = h + 2`$.
- **Non-MR Counterexample Above Distance $`h + 1`$:** Because `LRC301` stays in $`\mathbb{F}_{2^8}`$ without a Sum-Rank MR guarantee, patterns with $`\Delta(I) \le h`$ and weight $`\lvert I \rvert \ge h + 2`$ are tested explicitly for reduced-matrix invertibility. For example, on `(12,2,2)`, erasing $`I = \{0, 3, 8, 11\}`$ (`2` erasures in each local group, $`\Delta(I) = 2 = h`$) yields `4×4` check-matrix submatrix rank `3 / 4` (equivalently, pivot-reduced `2×2` global rank `1 / 2`, unrecoverable) on `LRC301`, whereas `LRC300` retains full rank `4 / 4` (pivot-reduced `2 / 2`).
- **Geometry-Dependent Performance:** On `(16,2,4)` — where `LRC300` uses 2-byte $`\mathbb{F}_{2^{16}}`$ while `LRC301` stays 1-byte $`\mathbb{F}_{2^8}`$ — `LRC301` wins all `60/60` encode cells (`58.71` vs `36.12 GB/s` warm `256 KiB`; `22.81` vs `21.72 GB/s` cold `256 KiB`; `23.71` vs `20.80 GB/s` cold `1 MiB`) and all `60/60` multi-erasure decode cells (`14.42` vs `9.72 GB/s` warm `256 KiB`; `6.70` vs `5.51 GB/s` cold `256 KiB`; `6.15` vs `4.76 GB/s` cold `1 MiB`). On `(12,2,2)`, both profiles operate in 1-byte $`\mathbb{F}_{2^8}`$: `LRC300` leads on `44/66` multi-erasure decode cells (`21/66` for `LRC301`, `1` exact tie on `16 KiB` cold `AVX2` at `5.3572 GB/s`; `18.18` vs `18.11 GB/s` warm `256 KiB`, `7.08` vs `6.65 GB/s` cold `1 MiB`), while encode splits `48/66` for `LRC301`, `16/66` for `LRC300`, and `2` exact ties (`4 KiB` warm `AVX-512` at `56.4317 GB/s` and `AVX-512+GFNI` at `87.6150 GB/s`) — with `LRC300` leading warm `256 KiB` (`113.11` vs `112.10 GB/s`) and `LRC301` leading cold `256 KiB` (`29.24` vs `29.09 GB/s`).

---

## 4.4 Choosing Between `LRC300` and `LRC301`

| Property | `LRC300` (`LYNX_PROFILE_LRC_MR_SUMRANK`) | `LRC301` (`LYNX_PROFILE_LRC_CAUCHY_OPT`) |
| :--- | :--- | :--- |
| **`LYNX_PROFILE_AUTO` Resolution** | First choice for default LRC workloads | Fallback if MR is unavailable, first choice for `LYNX_MUTABLE` |
| **Geometries Highlighted** | `(12,2,2)`, `(16,2,4)`, `(32,4,4)` | `(12,2,2)`, `(16,2,4)` |
| **Field Width** | 1 B (`(12,2,2)`) / 2 B (`(16,2,4)`, `(32,4,4)`) | 1 B ($`\mathbb{F}_{2^8}`$) everywhere |
| **Maximal Recoverability ($`\Delta(I) \le h`$)** | **Guaranteed unconditionally** | Tested per pattern above $`d_{\min} - 1`$ |
| **Silent-Corruption Healing** | `BDD` + **`LYNX_EC_AUTH_PMDS`** (locator-qualified) | `BDD` ($`2e + s \le d_{\min} - 1`$) |
| **Data/Local-Parity Repair Cut** | `2.0×` (`12,2,2` / `16,2,4`), **`4.0×`** (`32,4,4`) | `2.0×` (`12,2,2` / `16,2,4`) |
| **Global-Parity Repair Cut** | `1.00×` (reads all $`k`$ data shards) | `1.00×` (reads all $`k`$ data shards) |
