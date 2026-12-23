# Lynx — Mathematics in 5 Minutes

> **Navigation:** [Overview](README.md) · [Chapter Index & Notation Hub](math_details.md)

Standard Reed–Solomon (RS) erasure codes treat each storage shard as one indivisible symbol ($`\alpha = 1`$). Rebuilding a single failed drive in a $`(k + r)`$ RS stripe therefore reads $`k`$ full surviving shards across the cluster — $`16\text{ MiB}`$ of disk and network I/O to rebuild one $`1\text{ MiB}`$ shard in `16+4`, or $`64\text{ MiB}`$ in `64+16`.

Lynx (`LYNX_2.0`) gives the caller a repair schedule that names the exact byte ranges needed from each helper. Its seven active production profiles use the following strategies to reduce those reads.

- **Clay101 (101)** repairs a `16+4` shard with a uniform-target mean of $`5.95 S`$, ranging from $`5.5 S`$ to $`6.25 S`$. Supported data widths are 6, 10, 12, 16 and 20.
- **Shared16 R6 (105)** reads $`3.50 S`$ for every `10+6` target, data or parity. Both Shared16 codes use reduced-subpacketization coupled-layer MDS. They keep the plane count at 16 and exceed the theoretical all-helper MSR cut-set minima of $`4.75 S`$ and $`2.50 S`$, respectively.
- **Flat64 R6 (106)** optimizes data repair up to `24+6`. At `10+6` with `1 MiB` shards, its ten data targets average $`3.1867 S`$. A parity repair reads all ten data shards.
- **Flat-T16 (230)** repairs any one node of a `64+16` stripe from $`8.6875 S`$ (`1` extent/helper), and its `GF(16)` stripe phase rotation bounds any 16-stripe worst-pair mean to $`19.4921875 S`$.
- **Exact-MR LRCs (300, 311, 312)** use local XOR groups for small objects and unconditionally guarantee recovery of every erasure pattern allowed by the locality constraints (with 1-byte $`\mathbb{F}_{2^8}`$ mother curves `311` up to `20+2+3` and `312` up to `21+3+3`, plus Sum-Rank `300` up to `r = 4`).

---

## 1. Logical Cut vs. True `4 KiB` Physical Sector Cut

For each resolved profile, `lynx_describe` reports the minimum $`m`$ (`min_shard_bytes`) and multiple $`b`$ (`shard_multiple`) in bytes. Use `lynx_round_shard_bytes` and pad each shard before binding the plan.

```math
S_{\mathrm{eff}} = b \left\lceil \frac{\max(S_{\mathrm{req}}, m)}{b} \right\rceil
```

| Profile | $`m`$ | $`b`$ | `subpacket_bytes` for stored size $`S=S_{\mathrm{eff}}`$ |
| :--- | ---: | ---: | :--- |
| 101 Clay101 | 1024 | 1024 | $`S/16`$ |
| 105 Shared16 R6 | 2048 | 2048 | $`S/16`$ |
| 106 Flat64 R6 | 4096 | 512 | $`\gcd(L_6,L_4)`$ |
| 230 Flat-T16 | 1024 | 1024 | $`S/16`$ |
| 300 MR Sum-Rank | 64 | 64 | $`S`$ |
| 311 MR2 GF8 | 64 | 64 | $`S`$ |
| 312 MR3 GF8 | 64 | 64 | $`S`$ |

In a uniformly $`\alpha`$-sub-packetized $`(k, r)`$ MDS array code ($`n = k + r`$), each aligned shard of $`S`$ bytes splits into $`\alpha`$ subpackets of $`L = S / \alpha`$ bytes. Under MDS reconstruction with symmetric helper transmission and divisible symbol units, the Dimakis et al. Minimum-Storage Regenerating (MSR) cut-set lower bound for contacting all $`d_{\mathrm{help}} = n - 1`$ surviving helpers is

```math
B_{\min} = \frac{n - 1}{r}\, S \implies \mathrm{Cut}_{\max} = \frac{k r}{n - 1}.
```

Model the device with aligned $`Q = 4096`$-byte sectors. Rounding each helper's requested byte interval $`I = [a, b)`$ outward to $`A_{4096}([a, b)) = [4096 \lfloor a / 4096 \rfloor, 4096 \lceil b / 4096 \rceil)`$ and taking the per-helper union yields the planned physical read volume:

```math
B_{4\mathrm{K}} = \sum_{i} \left\lvert \bigcup_{I \in \mathcal{R}_i} A_{4096}(I) \right\rvert, \qquad C_{\mathrm{physical}} = \frac{k S_{\mathrm{req}}}{\overline{B}_{4\mathrm{K}}}.
```

At `1 MiB`, classical `16+4` CLAY has 1,024 subpackets of `1 KiB` each. In the linear-LSB reference, a helper can need 64 separate reads, reducing the worst-target physical cut to `0.84×`. With aligned shard bases, $`4096\mid L`$ avoids sector overread for uniform planes. For Flat64 check both $`L_6`$ and $`L_4`$. `LYNX_IO_EXACT` uses base alignment 1. Explicit regions can raise alignment, and `LYNX_IO_DEVICE` requests sector rounding ([Ch. 1](docs/math/01-distributed-storage-repair-io.md)).

---

## 2. `Clay101 Shared16` (`k = 6, 10, 12, 16, 20`, $`\alpha = 16`$)

`Profile 101` operates over the primitive Reed–Solomon field $`\mathbb{F}_{2^8} = \mathbb{F}_2[x]/(x^8 + x^4 + x^3 + x^2 + 1)`$ (`0x11D`, generator `0x02`) and couples subpacket pairs $`(a, b)`$ via the exact involutory pairwise transform with $`c = \mathtt{0x07}`$:

```math
T_c = \begin{pmatrix} 1 + c & c \\ c & 1 + c \end{pmatrix}, \qquad T_c^2 = I, \qquad \det T_c = 1.
```

By fixing $`r = 4`$ and folding all $`t = \lceil (k + 4) / 4 \rceil`$ groups onto two shared base-4 digit dimensions $`d(g) = g \bmod 2`$ ($`\alpha = 4^2 = 16`$) with mother-code Vandermonde checks $`V_{a, i} = i^a`$ (all $`\binom{24}{4} = 10{,}626`$ four-node selections verified invertible), sibling helpers sharing $`(g \bmod 2, j)`$ supply full shards while all other helpers supply $`1/4`$ of their shard:

```math
B_{101} = \left( s_f + \frac{n - 1 - s_f}{4} \right) S.
```

Whenever $`65536 \mid S_{\mathrm{eff}}`$ (so $`4096 \mid L`$), pairing `Profile 101` with the quaternary Gray **`Shared-Rotate`** layout (`layout = 7`) delivers **`2.11×–2.76×`** planned physical `4 KiB` cuts across all five wire-supported geometries (`2.57×` on `10+4`, `2.69×` on `16+4`; `2.50×`/`2.56×` worst-target) in **`≤ 2` extents per helper** with **`158.5625 KiB`** of plan and encode workspace at `16+4` ([Ch. 2](docs/math/02-clay-shared16-and-layouts.md)).

---

## 3. Exact-MDS `r = 6` Regenerating Codes (`SHARED16_R6` & `FLAT64_R6`)

Simply reusing Clay101’s `0x07` coupling at `10+6` gives a singular six-loss system of rank 95 out of 96. Both six-parity profiles instead use extension-field coefficients. They share a consecutive Vandermonde outer code through $`k=10`$ and Jeff Reid’s Augmented Self-Reciprocal Reed–Solomon generator at larger widths.

**`SHARED16_R6` (105, `6+6..18+6`)** pairs planes over the quadratic field $`E_2 = \mathbb{F}_{2^8}[z]/(z^2+z+a_0)`$. For $`\Delta=A\oplus B`$, the transform $`T_z(A,B)=(A\oplus z\Delta,B\oplus z\Delta)`$ preserves the XOR difference. Applying it twice restores the original pair. At `10+6`, a single repair reads half a shard from one helper and a quarter from twelve others. Rebuilding `{0,1}` reads `6.00 S`, compared with `6.33 S` averaged over all pairs.

**`FLAT64_R6` (106, `6+6..24+6`)** splits the entire shard into $`S=6 L_6+4 L_4`$. For `1 MiB` shards, $`L_6=168\text{ KiB}`$ and $`L_4=4\text{ KiB}`$. Each component uses a transposed parity term. A data rebuild needs one plane from most helpers and the full component from peers in the same group. At `10+6` this takes 649–859 sectors of `4 KiB`, averaging 815.8. Node 0 ties the worst data case.

The Flat64 twist uses a quadratic extension through $`k=16`$ and a quartic extension at $`17\le k\le24`$. The quartic rank certificate covers 2,384,418 six-loss supports including 593,775 at `24+6`. [Chapter 6](docs/math/06-clay-r6-exact-mds.md) gives the generators, exact plane sizes and determinant checks.

---

## 4. Wide-Stripe `64+16` Transposed-Parity MDS (`Flat-T16`, `Profile 230`)

Classical all-helper CLAY on `64+16` requires $`\alpha = 16^5 = 1{,}048{,}576`$ subpackets — impractical for megabyte shards. **`Flat-T16` (`Profile 230`)** keeps **$`\alpha = 16`$** by storing an $`80 \times 16`$ symbol array $`X \in E_{16}^{80 \times 16}`$ over the degree-16 extension field $`E_{16} = \mathbb{F}_{2^8}[z]/(z^{16} + z^3 + z + \mathtt{0x06})`$ with twist $`\gamma = 1 + z`$, normalized Cauchy matrix $`V \in \mathbb{F}_{2^8}^{16 \times 80}`$, group incidence $`U \in \mathbb{F}_{2^8}^{16 \times 80}`$ ($`c \bmod 16`$), and $`P_{\mathrm{proj}} = I_{16}`$:

```math
V X + \gamma P_{\mathrm{proj}} (U X)^{\mathsf{T}} = 0.
```

Single-node repair reads full shards from the $`4`$ same-group helpers and **only plane $`g`$ (`1` of `16` planes, `1` contiguous extent)** from the $`75`$ foreign-group helpers — a repair volume of **$`B / S = 139 / 16 = 8.6875`$**, giving a planned **`1024 / 139 ≈ 7.37×` `4 KiB` repair cut** for $`65536 \mid S_{\mathrm{eff}}`$ (and $`B / S = 268 / 16 = 16.75`$ across all `3,000` cross-group failure pairs). **26 machine-checked Lean 4 theorems** (`proofs/transposed_parity_mds/`, `0` `sorry` in `Solution.lean` and its 8 proof modules, standard axioms only) formally prove symbolic Transposed-Parity MDS uniqueness, rank-one flat ($`139 / 16`$) and rack-aware repair, 5-moment corrupt-disk localization, $`\mathbb{F}_{2^8}`$ MR-LRC mother curves (`Profiles 311 & 312`), circular interleaved burst admissibility, `Flat-T16` $`\mathbb{F}_{16}`$ slot-rotation collision bounds ($`2495 / 128`$), and the `64`-plane Clay `5`-extent minimax lower bound ([Ch. 3](docs/math/03-wide-stripe-flat-t16-and-lean4.md)).

---

## 5. Maximally Recoverable Local Repair Codes (`LRC300`, `LRC311` & `LRC312`)

An $`(k, \ell, h)`$ LRC ($`n = k + \ell + h`$; `cfg.k` = $`k`$, `cfg.l` = $`\ell`$, `cfg.r` = $`h`$) partitions $`k`$ data shards into $`\ell`$ balanced data groups $`D_0, \dots, D_{\ell - 1}`$ with local XOR parities $`L_g = \bigoplus_{i \in D_g} D_i`$. Define the augmented local groups $`H_g = D_g \cup \{L_g\}`$ and global parity set $`P = \{P_0, \dots, P_{h - 1}\}`$. Any single data or local-parity failure heals by reading only $`\lvert D_g \rvert`$ local neighbors (`1` extent per helper — cut factor $`\ell`$ on balanced groups, i.e., **`2.0×–4.0×`**, while global-parity failures read all $`k`$ data shards), and $`h`$ global parities achieve minimum distance $`d_{\min} = h + 2`$. Every active Lynx LRC profile is **Maximally Recoverable (MR / PMDS)** — unconditionally recovering **100%** of erasure patterns $`I`$ with excess erasures $`\Delta(I) = \lvert I \cap P \rvert + \sum_g \max(0, \lvert I \cap H_g \rvert - 1) \le h`$ ([Ch. 4](docs/math/04-lrc-sumrank-and-cauchy.md)):

- **`LRC300` (`Profile 300`, Sum-Rank Moore MR-LRC):** Linearized Moore-matrix global parities over $`\mathbb{F}_{2^8}`$ (`(12,2,2)`) or $`\mathbb{F}_{2^{16}}`$ (`(16,2,4)`, `(32,4,4)`), covering general $`1 \le h \le 4`$.
- **`LRC311` (`Profile 311`, `20+2+3` Mother) & `LRC312` (`Profile 312`, `21+3+3` Mother):** 1-byte $`\mathbb{F}_{2^8}`$ (`0x11D`) Exact-MR mother curves (`30 B` and `63 B` `.rodata`) covering $`\ell \in \{2, 3\},\; 1 \le h \le 3`$ at full 1-byte `VGF2P8AFFINEQB` / `VPSHUFB` / `NEON` speed with `BDD` and `LYNX_EC_AUTH_PMDS` healing, plus optional `LYNX_LAYOUT_CIRCULAR_INTERLEAVED` (`layout = 8`) physical ring placement (`25/25` and `27/27` contiguous circular burst tolerance).

---

## 6. Authenticated Verify-Then-Commit (VTC) Integrity

Bounded-distance decoding ($`2e+s\le d_{\min}-1`$) cannot exclude a wrong codeword outside its radius. R6 uses a deterministic 300-set cover for three errors. Flat-T16 supports one unknown error with no erasures. Profiles 300, 311 and 312 also provide locator-qualified `LYNX_EC_AUTH_PMDS`.

For authenticated correction, `LYNX-STRIPE-V2` commits to the ordered `LYNX-SHARD-V2` data digests. Partial repairs use `LYNX-LEAF-V1` for targets or, with `LYNX_HELPER_AND_TARGET_SHA256`, for exact helper ranges followed by targets. Protect the expected digests and generations separately. A rejection leaves caller shard outputs unchanged ([Ch. 5](docs/math/05-vtc-integrity-and-references.md)).

## 7. Direct-shard encode memory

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

## Where to Go Next

Continue to **[math_details.md](math_details.md)** for the full chapter index and notation table, or jump straight to any chapter:

- [Ch. 1: Distributed Storage Repair I/O & 4 KiB Coalescing](docs/math/01-distributed-storage-repair-io.md)
- [Ch. 2: Clay101 Shared16 & Subpacket Layouts](docs/math/02-clay-shared16-and-layouts.md)
- [Ch. 3: Wide-Stripe 64+16 Flat-T16 & 26 Lean 4 Theorems](docs/math/03-wide-stripe-flat-t16-and-lean4.md)
- [Ch. 4: Maximally Recoverable LRCs (`LRC300` Sum-Rank & `LRC311`/`LRC312` `GF(256)` Mothers)](docs/math/04-lrc-sumrank-and-cauchy.md)
- [Ch. 5: Verify-Then-Commit Integrity, 8-ISA Backends & References](docs/math/05-vtc-integrity-and-references.md)
- [Ch. 6: Exact-MDS r = 6 Regenerating Codes (`SHARED16_R6` & `FLAT64_R6`)](docs/math/06-clay-r6-exact-mds.md)
