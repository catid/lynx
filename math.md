# Lynx — Mathematics in 5 Minutes

> **Navigation:** [Overview](README.md) · [Chapter Index & Notation Hub](math_details.md)

Standard Reed–Solomon (RS) erasure codes treat each storage shard as one indivisible symbol ($`\alpha = 1`$). Rebuilding a single failed drive in a $`(k + r)`$ RS stripe therefore reads $`k`$ full surviving shards across the cluster — $`16\text{ MiB}`$ of disk and network I/O to rebuild one $`1\text{ MiB}`$ shard in `16+4`, or $`64\text{ MiB}`$ in `64+16`.

**Lynx (`LYNX_1.0`)** replaces standard RS with **six storage-native codes** co-designed around **`4 KiB` physical block-device alignment**, **contiguous NVMe extent coalescing**, and **Verify-Then-Commit (VTC) cryptographic integrity**:

1. **`Clay101 Shared16` (`Profile 101`, `6+4` .. `20+4`):** Cuts planned `4 KiB` single-disk repair I/O by **`2.11×–2.76×`** across all five supported geometries (`2.57×` on `10+4`, `2.69×` on `16+4`, for sector-aligned shards with $`65536 \mid S_{\mathrm{eff}}`$) in $`\le 2`$ contiguous extents per helper, using **`152.6 KiB`** single-worker encode plan + workspace (excluding stripe payload) while preserving exact 4-failure Maximum Distance Separable (MDS) fault tolerance.
2. **`SHARED16_R6` (`Profile 105`, `6+6..18+6`, $`\alpha = 16`$) & `FLAT64_R6` (`Profile 106`, `6+6..24+6`, $`\alpha = 6 + 4`$):** Exact six-parity (`r = 6`) MDS regenerating codes over Consecutive Vandermonde (`20`-mul XOR-symmetric `10+6` encode for $`k \le 10`$) + `ASR-RS` ($`3 k_{\mathrm{outer}} + 4`$ nontrivial / $`3 k_{\mathrm{outer}} + 5`$ literal multiplies for $`k \gt 10`$) and extension-field twists ($`E_2`$ `0x20`/`0x2B`/`0x60` and quartic $`E_4`$ `0x06`), cutting `4 KiB` single-disk reads by **`65%–69%`** (`-40%..-44%` on dual-disk repair; `SHARED16_R6` cuts data & parity symmetrically, `FLAT64_R6` scales across every width `6+6..24+6`).
3. **`Cyc230 Flat-T16` (`Profile 230`, wide `64+16`):** Avoids the $`r^{\lceil n/r \rceil}`$ sub-packetization explosion of classical all-helper CLAY on 80-node stripes, reaching a planned **`1024/139 ≈ 7.37×` (`B/S = 139/16 = 8.6875`) `4 KiB` repair cut in `1` contiguous extent per helper** with exact 16-failure MDS tolerance backed by **19 machine-checked Lean 4 theorems** (symbolic MDS/repair proofs and existential $`\mathbb{F}_{2^8}`$ witnesses; concrete normalized-Cauchy tables and SIMD kernels are verified empirically by CTest).
4. **`LRC300 MR-SumRank` (`Profile 300`) & `LRC301 Cauchy Opt` (`Profile 301`):** Rebuild single data or local-parity failures inside local XOR groups (`1` extent per helper — `2.0×–4.0×` less data-disk repair I/O on the showcased `(12,2,2)`, `(16,2,4)`, and `(32,4,4)` geometries; global parity rebuilds read all $`k`$ data shards) while global parities recover multi-disk failures (`LRC300` guarantees unconditional Maximal Recoverability for erasures and adds locator-coverage-qualified `LYNX_EC_AUTH_PMDS` authenticated silent-corruption healing; `LRC301` stays in 1-byte $`\mathbb{F}_{2^8}`$ for faster `(16,2,4)` encode and multi-erasure decode).

---

## 1. Logical Cut vs. True `4 KiB` Physical Sector Cut

In an $`\alpha`$-sub-packetized $`(k, r)`$ MDS array code ($`n = k + r`$), each aligned shard of $`S`$ bytes splits into $`\alpha`$ subpackets of $`L = S / \alpha`$ bytes. Under MDS reconstruction with symmetric helper transmission and divisible symbol units, the Dimakis et al. Minimum-Storage Regenerating (MSR) cut-set lower bound for contacting all $`d_{\mathrm{help}} = n - 1`$ surviving helpers is

```math
B_{\min} = \frac{n - 1}{r}\, S \implies \mathrm{Cut}_{\max} = \frac{k r}{n - 1}.
```

Real NVMe SSDs and HDDs address storage in aligned $`Q = 4096`$-byte physical sectors. Rounding each helper's requested byte interval $`I = [a, b)`$ outward to $`A_{4096}([a, b)) = [4096 \lfloor a / 4096 \rfloor, 4096 \lceil b / 4096 \rceil)`$ and taking the per-helper union yields the planned physical read volume:

```math
B_{4\mathrm{K}} = \sum_{i} \left\lvert \bigcup_{I \in \mathcal{R}_i} A_{4096}(I) \right\rvert, \qquad C_{\mathrm{physical}} = \frac{k S_{\mathrm{req}}}{\overline{B}_{4\mathrm{K}}}.
```

When subpackets shrink below `4 KiB` — as in the `1 MiB` linear-LSB in-tree reference of classical `16+4` CLAY ($`\alpha = 4^5 = 1024 \Rightarrow L = 1\text{ KiB}`$) — scattered reads touch whole `4 KiB` sectors around tiny subpackets, fragmenting I/O into up to **`64` disjoint extents per helper** and dropping worst-target physical cut to **`0.84×`**. Lynx avoids sub-sector overread by capping sub-packetization at **$`\alpha = 16`$** (`Clay101`, `SHARED16_R6`, `Flat-T16`), **$`\alpha = 6 + 4`$** (`FLAT64_R6`), or **$`\alpha = 1`$** (`LRC300`, `LRC301`), guaranteeing zero sector overread whenever shard bases are sector-aligned and $`4096 \mid L`$ ($`65536 \mid S_{\mathrm{eff}}`$ for $`\alpha = 16`$; smaller or non-multiple subpackets such as $`S = 68\text{ KiB}`$ or $`S = 4\text{ KiB}`$ incur outward-rounding overread). Every profile pairs with a three-level NVMe coalescer defaulting to **`LYNX_IO_MIN_BYTES`**, with optional **`LYNX_IO_MIN_ESTIMATED_TIME`** cost-based gap bridging (`35,000 B` break-even per saved request under default cost parameters) ([Ch. 1](docs/math/01-distributed-storage-repair-io.md)).

---

## 2. `Clay101 Shared16` (`6+4` .. `20+4`, $`\alpha = 16`$)

`Profile 101` operates over the primitive Reed–Solomon field $`\mathbb{F}_{2^8} = \mathbb{F}_2[x]/(x^8 + x^4 + x^3 + x^2 + 1)`$ (`0x11D`, generator `0x02`) and couples subpacket pairs $`(a, b)`$ via the exact involutory pairwise transform with $`c = \mathtt{0x07}`$:

```math
T_c = \begin{pmatrix} 1 + c & c \\ c & 1 + c \end{pmatrix}, \qquad T_c^2 = I, \qquad \det T_c = 1.
```

By fixing $`r = 4`$ and folding all $`t = \lceil (k + 4) / 4 \rceil`$ groups onto two shared base-4 digit dimensions $`d(g) = g \bmod 2`$ ($`\alpha = 4^2 = 16`$) with mother-code Vandermonde checks $`V_{a, i} = i^a`$ (all $`\binom{24}{4} = 10{,}626`$ four-node selections verified invertible), sibling helpers sharing $`(g \bmod 2, j)`$ supply full shards while all other helpers supply $`1/4`$ of their shard:

```math
B_{101} = \left( s_f + \frac{n - 1 - s_f}{4} \right) S.
```

Whenever $`65536 \mid S_{\mathrm{eff}}`$ (so $`4096 \mid L`$), pairing `Profile 101` with the quaternary Gray **`Shared-Rotate`** layout (`layout = 7`) delivers **`2.11×–2.76×`** planned physical `4 KiB` cuts across all five wire-supported geometries (`2.57×` on `10+4`, `2.69×` on `16+4`; `2.50×`/`2.56×` worst-target) in **`≤ 2` extents per helper** and **`152.6 KiB`** single-worker encode plan + workspace ([Ch. 2](docs/math/02-clay-shared16-and-layouts.md)).

---

## 3. Exact-MDS `r = 6` Regenerating Codes (`SHARED16_R6` & `FLAT64_R6`)

Lifting `Clay101` to six parities ($`r = 6`$) with a base-field coupling scalar fails MDS (at `10+6`, 1-byte $`c = \mathtt{0x07}`$ drops to rank `95 < 96`). Lynx solves $`r = 6`$ with two complementary exact-MDS profiles combining a **prefix-shortened Consecutive Vandermonde** outer code $`G = V_P^{-1} V_D`$ for $`k \le 10`$ (`20`-mul bit-0 XOR-symmetric `10+6` encode) with **Augmented Self-Reciprocal RS (`ASR-RS`)** for $`k \gt 10`$ ($`3 k_{\mathrm{outer}} + 4`$ nontrivial multiplies; evaluated at mother width $`k_0 \in \{14, 18\}`$ on shortened `SHARED16_R6` and directly at stripe width $`k`$ on `FLAT64_R6`):

- **`SHARED16_R6` (`Profile 105`, `6+6..18+6`, $`\alpha = 16`$):** Lifts payload symbols to $`E_2 = \mathbb{F}_{2^8}[z]/(z^2 + z + a_0)`$ ($`a_0 = \mathtt{0x20}`$ for $`k \le 10`$, $`\mathtt{0x2B}`$ for $`11 \le k \le 18`$) and applies **Half-Multiply involutory pairwise coupling** $`T_z(A, B) = (A \oplus z(A \oplus B),\; B \oplus z(A \oplus B))`$ (`0.5` muls/byte, $`T_z^2 = I`$). Eliminates every rank cancellation across all $`\binom{20}{6} = 38{,}760`$ (`14+6`) and $`\binom{24}{6} = 134{,}596`$ (`18+6`) patterns, cutting `10+6` `4 KiB` reads symmetrically for **both data and parity** 1-loss to `3.50 S` (**`-65.0%`**, `<= 2` extents/helper under `Shared-Rotate`) and 2-loss to `6.00 S` (**`-40.0%`**).
- **`FLAT64_R6` (`Profile 106`, `6+6..24+6`, heterogeneous $`\alpha = 6 + 4`$):** Splits each shard with zero padding tail into $`S = 6 L_6 + 4 L_4`$ ($`L_4 = 4\text{ KiB}`$ whenever $`S \ge 17{,}920`$ and $`1536 \mid (S - 16384)`$, covering `64 KiB`, `256 KiB`, `1 MiB`) and applies additive transposed parity twists over $`E_2`$ ($`(\mathtt{0x20}, \mathtt{0x20})`$ for $`k \le 10`$; $`(\mathtt{0x2B}, \mathtt{0x60})`$ across all $`225{,}709`$ $`11 \le k \le 16`$ patterns) or quartic $`E_4 = \mathbb{F}_{2^8}[u]/(u^4 + u^3 + u^2 + \mathtt{0x06})`$ (`0.25` muls/byte for $`17 \le k \le 24`$, MDS across all $`\binom{30}{6} = 593{,}775`$ `24+6` patterns). Cuts `4 KiB` data 1-loss reads by **`-66.4%`** (`10+6`) to **`-69.2%`** (`24+6`) and 2-loss reads by **`-39.7%`** to **`-44.1%`**, accelerated by `3`-mul Karatsuba $`E_2`$ linear combinations (`e2_lincomb_128`) across all 7 ISAs ([Ch. 6](docs/math/06-clay-r6-exact-mds.md)).

---

## 4. Wide-Stripe `64+16` Transposed-Parity MDS (`Flat-T16`, `Profile 230`)

Classical all-helper CLAY on `64+16` requires $`\alpha = 16^5 = 1{,}048{,}576`$ subpackets — impractical for megabyte shards. **`Flat-T16` (`Profile 230`)** keeps **$`\alpha = 16`$** by storing an $`80 \times 16`$ symbol array $`X \in E_{16}^{80 \times 16}`$ over the degree-16 extension field $`E_{16} = \mathbb{F}_{2^8}[z]/(z^{16} + z^3 + z + \mathtt{0x06})`$ with twist $`\gamma = 1 + z`$, normalized Cauchy matrix $`V \in \mathbb{F}_{2^8}^{16 \times 80}`$, group incidence $`U \in \mathbb{F}_{2^8}^{16 \times 80}`$ ($`c \bmod 16`$), and $`P_{\mathrm{proj}} = I_{16}`$:

```math
V X + \gamma P_{\mathrm{proj}} (U X)^{\mathsf{T}} = 0.
```

Single-node repair reads full shards from the $`4`$ same-group helpers and **only plane $`g`$ (`1` of `16` planes, `1` contiguous extent)** from the $`75`$ foreign-group helpers — a repair volume of **$`B / S = 139 / 16 = 8.6875`$**, giving a planned **`1024 / 139 ≈ 7.37×` `4 KiB` repair cut** for $`65536 \mid S_{\mathrm{eff}}`$ (and $`B / S = 268 / 16 = 16.75`$ across all `3,000` cross-group failure pairs). **19 machine-checked Lean 4 theorems** (`proofs/transposed_parity_mds/`, `0` `sorry` in `Solution.lean` and its 6 proof modules, standard axioms only) formally prove symbolic MDS uniqueness, closed-form systematic encoding, rank-one flat repair ($`139 / 16`$), rack-aware repair, 5-moment corrupt-disk localization, and existential $`\mathbb{F}_{2^8}`$ `64+16` witnesses ([Ch. 3](docs/math/03-wide-stripe-flat-t16-and-lean4.md)).

---

## 5. Local Repair Codes (`LRC300 MR-SumRank` & `LRC301 Cauchy Opt`)

An $`(k, \ell, h)`$ LRC ($`n = k + \ell + h`$; `cfg.k` = $`k`$, `cfg.l` = $`\ell`$, `cfg.r` = $`h`$) partitions $`k`$ data shards into $`\ell`$ balanced data groups $`D_0, \dots, D_{\ell - 1}`$ with local XOR parities $`L_g = \bigoplus_{i \in D_g} D_i`$. Define the augmented local groups $`H_g = D_g \cup \{L_g\}`$ and global parity set $`P = \{P_0, \dots, P_{h - 1}\}`$. Any single data or local-parity failure heals by reading only $`\lvert D_g \rvert`$ local neighbors (`1` extent per helper — cut factor $`\ell`$ on balanced groups, i.e., **`2.0×–4.0×`** across `(12,2,2)`, `(16,2,4)`, and `(32,4,4)`, while global-parity failures read all $`k`$ data shards), and $`h`$ global parities achieve minimum distance $`d_{\min} = h + 2`$. A code is **Maximally Recoverable (MR / PMDS)** when every erasure pattern $`I`$ with excess erasures $`\Delta(I) = \lvert I \cap P \rvert + \sum_g \max(0, \lvert I \cap H_g \rvert - 1) \le h`$ is recoverable ([Ch. 4](docs/math/04-lrc-sumrank-and-cauchy.md)):

- **`LRC300` (`Profile 300`, Sum-Rank Moore MR-LRC):** Uses linearized Moore-matrix global parities over $`\mathbb{F}_{2^8}`$ (`(12,2,2)`) or $`\mathbb{F}_{2^{16}}`$ (`(16,2,4)`, `(32,4,4)`), unconditionally certifying recovery of every erasure pattern with $`\Delta(I) \le h`$ and supporting locator-coverage-qualified `LYNX_EC_AUTH_PMDS` authenticated silent-corruption healing within $`\Delta(E \cup S) \le h - 1`$ ([Ch. 5](docs/math/05-vtc-integrity-and-references.md)).
- **`LRC301` (`Profile 301`, `LYNX_PROFILE_LRC_CAUCHY_OPT`):** Uses 1-byte $`\mathbb{F}_{2^8}`$ normalized Cauchy global parities (`(12,2,2)`, `(16,2,4)`), delivering faster encode and multi-erasure decode than 2-byte $`\mathbb{F}_{2^{16}}`$ `LRC300` on `(16,2,4)` (while matching `LRC300` closely on 1-byte `(12,2,2)`) and testing reduced-matrix invertibility explicitly for patterns above distance $`d_{\min} - 1`$.

---

## 6. Authenticated Verify-Then-Commit (VTC) Integrity

Algebraic bounded-distance decoding ($`2e + s \le d_{\min} - 1`$) alone cannot stop out-of-radius Byzantine corruptions from returning a wrong codeword. Lynx pairs algebraic error locators (`BDD` on `Clay101`/`LRC300`/`LRC301`, plus locator-coverage-qualified `LYNX_EC_AUTH_PMDS` on `LRC300` with candidate budget $`\Delta(E \cup S) \le h - 1`$ and deterministic **Vandermonde basis-lane probing** $`v(x) = \sum_{j=0}^{m-1} x^j b_j`$, upper-bound schedules `1/19` mixed and `1/19/29` no-erasure; Profile `230` supports erasure recovery + integrity verification without silent-error correction) with domain-separated `SHA-256` commitments (`"LYNX-STRIPE-V1\0"` for full-stripe `lynx_correct` VTC; `"LYNX-LEAF-V1\0"` for `LYNX_REQUIRE_LEAVES` partial repair). On rejected authenticated calls, execution aborts in scratch memory before writing caller shard output buffers, guaranteeing **$`\Delta_{\text{caller shard bytes}} = 0`$** ([Ch. 5](docs/math/05-vtc-integrity-and-references.md)).

---

## Where to Go Next

Continue to **[math_details.md](math_details.md)** for the full chapter index and notation table, or jump straight to any chapter:

- [Ch. 1: Distributed Storage Repair I/O & 4 KiB Coalescing](docs/math/01-distributed-storage-repair-io.md)
- [Ch. 2: Clay101 Shared16 & Subpacket Layouts](docs/math/02-clay-shared16-and-layouts.md)
- [Ch. 3: Wide-Stripe 64+16 Flat-T16 & 19 Lean 4 Theorems](docs/math/03-wide-stripe-flat-t16-and-lean4.md)
- [Ch. 4: LRC300 Sum-Rank MR-LRC & LRC301 Cauchy LRC](docs/math/04-lrc-sumrank-and-cauchy.md)
- [Ch. 5: Verify-Then-Commit Integrity, 7-ISA Backends & References](docs/math/05-vtc-integrity-and-references.md)
- [Ch. 6: Exact-MDS r = 6 Regenerating Codes (`SHARED16_R6` & `FLAT64_R6`)](docs/math/06-clay-r6-exact-mds.md)
