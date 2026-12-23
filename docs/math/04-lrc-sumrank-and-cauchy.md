# Chapter 4: Maximally Recoverable Local Repair Codes (`LRC300`, `LRC311` & `LRC312`)

> **Navigation:** [5-Min Overview](../../math.md) · [Chapter Index](../../math_details.md) · [Prev: Ch. 3](03-wide-stripe-flat-t16-and-lean4.md) · [Next: Ch. 5](05-vtc-integrity-and-references.md)

> [!NOTE]
> **What you'll learn in this chapter:** The excess-erasure budget $`\Delta(I) \le h`$ over augmented local groups $`H_g = D_g \cup \{L_g\}`$, the Sum-Rank Moore construction of **`LRC300` (`Profile 300`)**, the 1-byte $`\mathbb{F}_{2^8}`$ Exact-MR mother curves **`LRC311` (`Profile 311`, `20+2+3`)** and **`LRC312` (`Profile 312`, `21+3+3`)** (retiring legacy non-MR Cauchy `301`), column-shortening & global-puncturing MR invariance, and **`LYNX_LAYOUT_CIRCULAR_INTERLEAVED` (`layout = 8`)** full circular burst tolerance.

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

## 4.3 `LRC311` (`20+2+3`) & `LRC312` (`21+3+3`) — 1-Byte $`\mathbb{F}_{2^8}`$ Exact-MR Mother Curves

For $`h = 3`$ global parities, Sum-Rank `LRC300` promotes arithmetic to 2-byte $`\mathbb{F}_{2^{16}}`$ ($`Q = 16, m = 4`$), whereas legacy non-MR Cauchy `301` (now retired fail-closed with `LYNX_UNSUPPORTED`) suffered singular reduced minors on `150` admissible patterns at `20+2+3` (`98` at `18+2+3`, `85` at `16+2+3`, `5` at `12+2+2`) and `856` patterns at `21+3+3`.

**`Profile 311` (`LYNX_PROFILE_LRC_MR2_GF8 = 311`, `30 B` `.rodata`)** and **`Profile 312` (`LYNX_PROFILE_LRC_MR3_GF8 = 312`, `63 B` `.rodata`)** achieve **100% Exact Maximal Recoverability strictly inside 1-byte $`\mathbb{F}_{2^8}`$ (`0x11D`, $`\alpha = 1`$)** over Lynx's existing strip-mined `KernelTable` `VGF2P8AFFINEQB` / `VPSHUFB` / `NEON` panels (`src/profiles/lrc/lrc_active.cpp`):

1. **`LRC311` (`20+2+3` Mother, $`\ell = 2,\; 1 \le h \le 3,\; 2 \le k \le 20`$):** Partitions the `20`-column mother into two 10-data local groups $`g \in \{0, 1\}`$. Group `0` uses projective curve columns $`[1,\; a_t,\; b_t]^{\mathsf{T}}`$ and Group `1` uses $`[a_t,\; b_t,\; c_t]^{\mathsf{T}}`$ ($`0 \le t \lt 10`$), so within Group `0` every local-parity-eliminated difference column has zero top coordinate $`[0,\; a_u \oplus a_v,\; b_u \oplus b_v]^{\mathsf{T}}`$ (`100%` `4`-secant-free across all $`\binom{10}{2} \binom{10}{2} = 2{,}025`$ cross-group pairs). Exhaustively certified across **all `64,401 / 64,401` MR-admissible masks** (`0` singular minors).
2. **`LRC312` (`21+3+3` Mother, $`\ell = 3,\; 1 \le h \le 3,\; 3 \le k \le 21`$):** Partitions the `21`-column mother into three 7-data local groups $`g \in \{0, 1, 2\}`$ (`63 B` table `kMr3[3][21]`), using index-2 $`\mathbb{F}_2`$-hyperplane coset exclusion ($`\tau_{312} = 10 \notin H_{312} \subset \mathbb{F}_{16}`$) so `(1,1,1)` 3-group chords never cancel; machine-checked symbolically in Lean 4 (`ByteMrLrc.lean`, Theorems `20–23` in [Ch. 3 §3.3](03-wide-stripe-flat-t16-and-lean4.md)) and exhaustively certified across **all `316,197 / 316,197` MR-admissible masks**.
3. **Exact-MR Invariance Under Shortening & Global Puncturing:**
   - *Data shortening ($`k \lt k_{\mathrm{mother}}`$):* Assigning balanced group sizes $`s_g = \lfloor k / \ell \rfloor + [g \lt (k \bmod \ell)]`$ selects prefix slice $`t \in [0, s_g)`$ from mother group $`g`$ (`g * 10 + t` on `311`, `g * 7 + t` on `312`). Setting unused mother coordinates to zero restricts check minors to a sub-collection of certified nonsingular mother minors (covering `12+2+2`, `12+2+3`, `16+2+3`, `18+2+3` on `311`, and `10+3+3`, `15+3+3`, `18+3+3` on `312`).
   - *Global parity puncturing ($`h \in \{1, 2\}`$):* Retaining the first $`h`$ global parity rows of an $`h = 3`$ MR-LRC is algebraically identical to permanently erasing global parities $`\{P_h, \dots, P_2\}`$ in the $`h = 3`$ code, preserving $`\Delta_{h}(I) \le h \iff \Delta_3(I \cup \{P_h, \dots, P_2\}) \le 3`$ (`0` failures across all `1,607` / `11,520` supports on `20+2+1`/`20+2+2` and `8,261` / `58,103` supports on `21+3+1`/`21+3+2`).

---

## 4.4 Circular Group-Interleaved Ring Layout (`LYNX_LAYOUT_CIRCULAR_INTERLEAVED = 8`)

Under `LYNX_LAYOUT_LINEAR` (`layout = 1`), placing contiguous data shards $`D_0`$ adjacent on a physical ring allows a single contiguous burst of $`\ell + h`$ adjacent nodes to fall entirely inside $`D_0`$ ($`\Delta = \ell + h - 1 \gt h`$ for $`\ell \ge 2`$). For balanced geometries ($`\ell \mid k`$, $`g_{\mathrm{data}} = k / \ell`$), opting into **`LYNX_LAYOUT_CIRCULAR_INTERLEAVED` (`layout = 8`)** via `lynx_lrc_interleaved` maps logical shard $`i`$ to physical ring slot (`lynx_lrc_logical_to_ring_slot`, reported in `lynx_node_info().position`):

```math
\pi_{\mathrm{ring}}(i) =
\begin{cases}
(i \bmod g_{\mathrm{data}})\, \ell + \lfloor i / g_{\mathrm{data}} \rfloor, & 0 \le i \lt k, \\
i, & k \le i \lt k + \ell + h.
\end{cases}
```

Every circular window of $`w = \ell + h`$ adjacent ring slots touches all $`\ell`$ local groups (contributing at least one local parity cancellation per group, so $`\Delta(I) \le (\ell + h) - \ell = h`$), achieving **100% contiguous circular burst survival** (`21/21` on `16+2+3`, `23/23` on `18+2+3`, `25/25` on `20+2+3`, and `27/27` on `21+3+3`; machine-checked with matching $`\lvert I \rvert \ge \ell + h + 1`$ converse in `LayoutBounds.lean`, Theorem `24`) with zero codec changes and fail-closed `wire_hash` binding (`LYNX_WIRE_MISMATCH` on layout mismatch).

---

## 4.5 Choosing Among `LRC300`, `LRC311` and `LRC312`

| Property | `LRC311` (`LYNX_PROFILE_LRC_MR2_GF8`) | `LRC312` (`LYNX_PROFILE_LRC_MR3_GF8`) | `LRC300` (`LYNX_PROFILE_LRC_MR_SUMRANK`) |
| :--- | :--- | :--- | :--- |
| **`LYNX_PROFILE_AUTO` Priority** | Default for $`\ell = 2,\; h = 3`$ (or `LYNX_MUTABLE` $`\ell = 2, h \le 3`$) | Default for $`\ell = 3,\; h = 3`$ (or `LYNX_MUTABLE` $`\ell = 3, h \le 3`$) | Default for $`h = 4`$, $`\ell \ge 4`$, or wide $`k \gt 21`$ |
| **Supported Geometries** | $`\ell = 2,\; 1 \le h \le 3,\; 2 \le k \le 20`$ | $`\ell = 3,\; 1 \le h \le 3,\; 3 \le k \le 21`$ | $`1 \le \ell \le k,\; 1 \le h \le 4,\; n \le 256`$ |
| **Field Width** | **1 B ($`\mathbb{F}_{2^8}`$ `0x11D`) everywhere** | **1 B ($`\mathbb{F}_{2^8}`$ `0x11D`) everywhere** | 1 B ($`h \le 2, k_{\max} \le 15`$) / 2 B ($`\mathbb{F}_{2^{16}}`$) |
| **Maximal Recoverability ($`\Delta(I) \le h`$)** | **100% Exact MR** (`64,401/64,401` at `20+2+3`) | **100% Exact MR** (`316,197/316,197` at `21+3+3`) | **100% Exact MR** (Sum-Rank Moore) |
| **Silent-Corruption Healing** | `BDD` + **`LYNX_EC_AUTH_PMDS`** | `BDD` + **`LYNX_EC_AUTH_PMDS`** | `BDD` + **`LYNX_EC_AUTH_PMDS`** |
| **Physical Ring Layout** | `LINEAR` (`1`) or `CIRCULAR_INTERLEAVED` (`8`) | `LINEAR` (`1`) or `CIRCULAR_INTERLEAVED` (`8`) | `LINEAR` (`1`) or `CIRCULAR_INTERLEAVED` (`8`, $`\ell \mid k`$) |
