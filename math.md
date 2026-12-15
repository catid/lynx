# Lynx — Mathematics in 5 Minutes

> **Navigation:** [Overview](README.md) · [Chapter Index & Formal Map](math_details.md) · [Benchmarks & 29-Contender Arena](docs/BENCHMARKS.md) · [Verified Summary Tables](docs/benchmark_tables.md) · [Lean 4 Proofs](proofs/transposed_parity_mds/README.md)

Standard Reed–Solomon (RS) erasure codes treat each storage shard as one scalar symbol ($`\alpha = 1`$). Rebuilding a single failed drive in a $`(k + r)`$ RS stripe therefore reads $`k`$ full shards across the cluster — $`16\text{ MiB}`$ of disk and network I/O to heal one $`1\text{ MiB}`$ shard in `16+4`, or $`64\text{ MiB}`$ in `64+16`.

**Lynx** replaces scalar RS with three families of **sub-packetized and locality-aware algebraic codes** co-designed around **`4 KiB` physical block-device alignment**, **contiguous NVMe extent coalescing**, and **Verify-Then-Commit (VTC) cryptographic silent bit-rot healing**:

1. **Family 1 — Coupled-Layer CLAY MSR & `Shared16` (`10+4`, `16+4`):** Cut single-node repair traffic down to the MSR cut-set bound (or near-MSR at $`\alpha = 16`$ with $`\le 2`$ extents and `152.6 KiB` RAM) while preserving exact Maximum Distance Separable (MDS) fault tolerance.
2. **Family 2 — Wide-Stripe Cyclic & Transposed-Parity Array MDS (`64+16`):** Avoid the $`r^{\lceil n/r \rceil}`$ sub-packetization explosion of MSR codes on 80-node stripes, reaching up to an exact **`7.37x` (`64 / 8.6875`) physical `4 KiB` repair cut in `1` contiguous extent per helper** with exact MDS tolerance of any 16 node failures and a 19-theorem Lean 4 formalization.
3. **Family 3 — Maximally Recoverable (MR / PMDS) & Transposed LRCs (`(12,2,2)` .. `(64,8,8)`):** Heal single-node failures inside small local XOR groups (`1` extent per helper, `1.69x–7.11x` `4 KiB` cut) while algebraically certifying recovery of multi-failure patterns across groups.

---

## 1. Logical Cut vs. True `4 KiB` Physical Sector Cut

In an $`\alpha`$-sub-packetized $`(k, r)`$ code ($`n = k + r`$), each effective shard of $`S`$ bytes splits into $`\alpha`$ subpackets of $`L = S / \alpha`$ bytes. For single-node repair with all $`d = n - 1`$ helpers, the classical Minimum-Storage Regenerating (MSR) cut-set bound is

```math
B_{\min} = \frac{n - 1}{r}\, S \implies \mathrm{Cut}_{\max} = \frac{k r}{n - 1}.
```

Logical subpacket counts, however, ignore block-device geometry. Modern NVMe SSDs and HDDs read aligned $`Q = 4096`$-byte physical sectors. Rounding each helper's requested byte interval $`I = [a, b)`$ outward to $`A_{4096}([a, b)) = [4096 \lfloor a / 4096 \rfloor, 4096 \lceil b / 4096 \rceil)`$ and taking the per-helper union yields the true physical read volume:

```math
B_{4\mathrm{K}} = \sum_{i} \left\lvert \bigcup_{I \in \mathcal{R}_i} A_{4096}(I) \right\rvert, \qquad C_{\mathrm{physical}} = \frac{k S_{\mathrm{req}}}{\overline{B}_{4\mathrm{K}}}.
```

When subpackets shrink below `4 KiB` (e.g., standard `16+4` CLAY has $`\alpha = 4^5 = 1024 \Rightarrow L = 1\text{ KiB}`$ at $`S = 1\text{ MiB}`$), unoptimized layouts touch whole `4 KiB` sectors around scattered subpackets — shattering reads into up to **`64` disjoint extents per helper** and dragging worst-target `4 KiB` cut below $`1.0\times`$ (`0.84x`, worse than plain RS!).

Lynx closes this gap with a three-level I/O coalescer (whose default NVMe gap-bridging crossover is `35,000 B` per saved request) and physical subpacket layouts co-designed with `4 KiB` sectors ([Ch. 1](docs/math/01-distributed-storage-repair-io.md)).

---

## 2. Family 1 — CLAY MSR (`100`) & Shared-Plane `Shared16` (`101`)

Both profiles operate over the primitive Reed–Solomon field $`\mathbb{F}_{2^8} = \mathbb{F}_2[x]/(x^8 + x^4 + x^3 + x^2 + 1)`$ (`0x11D`, generator `0x02`; accelerated on x86-64 `GFNI` via planar `vgf2p8affineqb` tables and the self-inverse Pascal ring isomorphism $`T = \mathtt{0xFFAACC88F0A0C080}`$, $`T^2 = I`$) and couple subpacket pairs $`(a, b)`$ via the exact involutory matrix

```math
T_c = \begin{pmatrix} 1 + c & c \\ c & 1 + c \end{pmatrix}, \qquad T_c^2 = I, \qquad \det T_c = 1.
```

- **Standard CLAY (`LYNX_PROFILE_CLAY_STANDARD = 100`):** Uses $`q = r \in \{2, 3, 4\}`$, $`t = \lceil n/r \rceil`$, $`\alpha = q^t \le 4096`$, coupling constant $`c = \mathtt{0x02}`$, distinct digit dimension $`d(g) = g`$ per group, and **Normalized Cauchy** uncoupled parity checks. Every surviving helper sends slice $`z_{g_f} = j_f`$, attaining the exact MSR bound $`B_{100} = \frac{n - 1}{r} S`$. Lynx pairs Profile `100` with **`Helper-Minimax`** permutations (all 14 embedded tables attain the exact signature-transition run lower bound) and **`Sector-Aware`** $`2 \times 2`$ `4 KiB` packing (`84–92` of 256 sectors/helper at $`1\text{ MiB}`$, cutting small-write parity fanout $`b_P`$ from `27–63` down to `7–9`).
- **Shared-Plane `Shared16` (`LYNX_CLAY_SHARED16 = 101`):** Fixes $`r = 4`$ and $`\alpha = 16`$ across $`k \in \{6, 10, 12, 16, 20\}`$ by sharing digit dimensions $`d(g) = g \bmod 2`$ with coupling $`c = \mathtt{0x07}`$ and **Vandermonde** checks $`V_{a, i} = i^a`$ (all $`\binom{24}{4} = 10{,}626`$ four-node selections verified invertible). Sibling helpers sharing $`(g \bmod 2, j)`$ contribute full shards, so $`B_{101} = \big(s_f + \frac{n - 1 - s_f}{4}\big) S`$ exceeds the classical MSR cut-set logically — yet because $`L = S / 16`$ stays $`\ge 4\text{ KiB}`$ down to $`S = 64\text{ KiB}`$, **`Shared-Rotate`** delivers **`2.57x–2.69x` physical `4 KiB` cut in $`\le 2`$ extents per helper** (`2.56x` worst-target on `16+4`) inside **`152.6 KiB` RAM** ([Ch. 2](docs/math/02-clay-msr-and-shared16.md)).

---

## 3. Family 2 — Wide-Stripe `64+16` Cyclic & Transposed-Parity MDS

Standard MSR codes on `64+16` need $`\alpha = 16^5 = 1{,}048{,}576`$ subpackets — impractical for megabyte shards. Lynx provides three exact-MDS array families for 80-node stripes ([Ch. 3](docs/math/03-wide-cyclic-and-transposed-parity.md)):

1. **Transposed-Parity MDS `Flat T16` (`Profile 230`, $`\alpha = 16`$):** Stores an $`n \times a`$ array $`X \in E_{16}^{80 \times 16}`$ over $`E_{16} = \mathbb{F}_{2^8}[z]/(z^{16} + z^3 + z + \mathtt{0x06})`$ with twist $`\gamma = 1 + z`$ and scalar matrices $`V \in \mathbb{F}_{2^8}^{16 \times 80}`$ (normalized Cauchy), $`U \in \mathbb{F}_{2^8}^{16 \times 80}`$ (group incidence $`c \bmod 16`$), and $`P = I_{16}`$:

```math
V X + \gamma P (U X)^{\mathsf{T}} = 0.
```

   Single-node repair reads full shards from the $`4`$ same-group helpers and just $`1`$ of $`16`$ planes from the $`75`$ other helpers — **$`139 / 16 = 8.6875 S`$**, giving an exact **`7.37x` (`64 / 8.6875`) `4 KiB` repair cut in `1` contiguous extent per helper** (and `268 / 16 = 16.75 S` across all 3,000 cross-group pairs). **19 machine-checked Lean 4 theorems** in [`proofs/transposed_parity_mds/`](proofs/transposed_parity_mds/README.md) formally prove exact MDS uniqueness, closed-form systematic encoding, rank-one flat repair (`Flat T16` `139/16 S`, `Flat T8` `67/4 = 16.75 S`), rack-aware repair (`Rack T8` `7/2 = 3.50 S`), 5-moment corrupt-disk localization, and symbolic `64+16` non-vacuity; multi-node erasure decode combines idle-parity row selection (`[J, P, H]`), Itoh–Tsujii Frobenius norm setup, an immutable `Cross` projected operator, and a 7-ISA wire-basis reciprocal solver.
2. **Odd-Abelian Grouped Cyclic DFT (`201` G3 $`\alpha = 225`$, `202` G4 $`\alpha = 3375`$):** Encodes over the group algebra of $`G = (\mathbb{Z}/15\mathbb{Z})^{g-1}`$ with $`\omega_{15} = \mathtt{0x02}^{17} = \mathtt{0x98}`$, achieving $`B = \big(M - 1 + \frac{n - M}{15}\big) S`$ (`23S` at `64+16` G4) in `1–2` extents under `Gray-Bucket` and **`7.3 KiB` RAM**.
3. **Binary Cyclotomic Ring MDS (`211` $`p = 255`$, `212` $`p = 257`$, `213` $`p = 4369`$):** Operates over $`R_p = \mathbb{F}_2[Z]/(\Phi_p(Z))`$ ($`\alpha = \varphi(p) \in \{128, 256, 4096\}`$, decomposing into 16/16/256 Frobenius extension fields) using cyclic polynomial shifts and XORs.

---

## 4. Family 3 — Locally Repairable Codes & Arena Challengers

An $`(k, \ell, h)`$ LRC ($`n = k + \ell + h`$) groups data into $`\ell`$ local XOR blocks $`L_g = \bigoplus_{i \in G_g} D_i`$ for **`1`-extent local single-node repair** while $`h`$ global parities raise minimum distance to $`d = h + 2`$. A code is **Maximally Recoverable (MR / PMDS)** when every erasure pattern $`I`$ with excess erasures $`\Delta(I) = \lvert I \cap P \rvert + \sum_g \max(0, \lvert I \cap G_g \rvert - 1) \le h`$ is recoverable ([Ch. 4](docs/math/04-lrc-sumrank-frob-and-transpose.md)):

- **Persistent Tier-A Profiles (`300`, `301`, `305`, `308`, `309`):** Cover Sum-Rank Moore MR-LRC (`300`), 1-byte optimal-distance Cauchy (`301`, $`d = h + 2`$, no general MR guarantee), exhaustively certified 1-byte $`h = 3`$ PMDS (`305`, 4 geometries, `179,940` verified patterns), and certified 1-byte `16+2+4` exact MR (`308` Orbit $`\alpha = 1`$; `309` Shift4 $`\alpha = 4`$ with **`10S` same-group pair repair** across all 72 pairs; `71,181` patterns each).
- **LRC Arena Challengers (`1001`–`1009`, unfrozen research variants):** Benchmark `AS-Pack4` LW/RF (`16+2+4`, $`\mathbb{F}_{2^{16}}, \alpha = 4`$), `Frob16` Kummer (`32+4+4`, $`\mathbb{F}_{2^{16}}`$, `251,895` Burnside Frobenius orbits), wide Transposed LRCs `D32`/`A32` ($`\mathbb{F}_{2^{64}}, \alpha = 4`$, `14.00S`/`14.75S` pair) and `D64`/`A64` ($`\mathbb{F}_{2^{256}}, \alpha = 8`$, `15.00S`/`15.875S` pair, **`7.11x` all-node `4 KiB` cut**), plus scalar $`\mathbb{F}_{2^{32}}`$ comparator `1009`.

---

## 5. Authenticated Verify-Then-Commit (VTC) Healing

Algebraic bounded-distance decoding ($`2e + s \le d - 1`$) cannot stop out-of-radius Byzantine corruptions from silently returning a wrong codeword. Lynx pairs algebraic locators (`BDD`, `AUTH_PMDS` $`\Delta(E \cup S) \le h - 1`$ on `300`/`305`, `Orbit-308`, `Erasure-Trial`) with deterministic **Vandermonde basis-lane probing** ($`v(x) = \sum_{j=0}^{m-1} x^j b_j`$, $`N_{\mathrm{probes}} \in \{1, 19, 29\}`$ eliminating disjoint-offset blind spots within qualified locator regimes) and domain-separated `SHA-256` commitments (`"LYNX-STRIPE-V1\0"` and `"LYNX-LEAF-V1\0"`). Candidates are checked in scratch memory — including full parity replay and digest verification even at zero syndrome — **before** writing output buffers, guaranteeing **zero mutated caller shard bytes** ($`\Delta_{\text{caller shard bytes}} = 0`$) on any rejection ([Ch. 5](docs/math/05-vtc-integrity-and-references.md)).

---

## Where to Go Next

Continue to **[math_details.md](math_details.md)** for the full chapter index, notation table, and 29-contender algebraic map, or jump straight to any chapter:

- [Ch. 1: Distributed Storage Repair I/O & 4 KiB Coalescing](docs/math/01-distributed-storage-repair-io.md)
- [Ch. 2: CLAY MSR, Shared16 & Minimax / Sector-Aware Layouts](docs/math/02-clay-msr-and-shared16.md)
- [Ch. 3: Wide-Stripe Cyclic, Cyclotomic & Transposed-Parity MDS (+ 19 Lean 4 Theorems)](docs/math/03-wide-cyclic-and-transposed-parity.md)
- [Ch. 4: LRC Family — Sum-Rank, Certified 1-Byte, AS-Pack4, Frob16 & Transpose LRCs](docs/math/04-lrc-sumrank-frob-and-transpose.md)
- [Ch. 5: Verify-Then-Commit Integrity & Primary References](docs/math/05-vtc-integrity-and-references.md)
