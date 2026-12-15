# Lynx — Detailed Mathematical Specification & Chapter Index

> **Navigation:** [Overview](README.md) · [Math in 5 Minutes](math.md) · [Benchmarks & 29-Contender Arena](docs/BENCHMARKS.md) · [Verified Summary Tables](docs/benchmark_tables.md) · [Lean 4 Proofs](proofs/transposed_parity_mds/README.md)

This index maps the finite-field constructions, `4 KiB` physical block-device I/O models, subpacket storage permutations, Verify-Then-Commit (VTC) soundness contracts, and Lean 4 formal proofs across all **29 Lynx Arena contenders** into five focused chapters.

---

## Chapter Map

| Chapter | Topics Covered |
| :--- | :--- |
| **[Ch. 1 — Distributed Storage Repair I/O](docs/math/01-distributed-storage-repair-io.md)** | Classical MSR cut-set bound vs. `4 KiB` physical sector union $`B_{4\mathrm{K}}`$, 64 B aligned effective shards, helper extent fragmentation $`R`$, three-level NVMe gap-bridging coalescer (`35,000 B`/req default), `G4` numerical verification, and small-write parity fanout $`b_P`$. |
| **[Ch. 2 — CLAY MSR & Shared16](docs/math/02-clay-msr-and-shared16.md)** | Primitive RS field $`\mathbb{F}_{2^8}`$ (`0x11D`), involutory coupling $`T_c`$, Standard CLAY (`100`, Normalized Cauchy, $`c = \mathtt{0x02}`$, exact MSR $`B_{100}`$), `Shared16` (`101`, Vandermonde, $`c = \mathtt{0x07}`$, full-shard sibling formula $`B_{101}`$), and all 7 physical layouts (`C4`, `C5`, `Sector-Aware`, `Shared-Rotate`, `Helper-Minimax` lower bound). |
| **[Ch. 3 — Wide-Stripe Cyclic & Transposed-Parity MDS](docs/math/03-wide-cyclic-and-transposed-parity.md)** | Odd-Abelian Grouped Cyclic DFT (`201`/`202`, $`G = (\mathbb{Z}/15\mathbb{Z})^{g-1}`$), Binary Cyclotomic Rings (`211`/`212`/`213`, $`R_p = \mathbb{F}_2[Z]/(\Phi_p(Z))`$), Transposed-Parity MDS `Flat T16` (`230`, `8.6875 S` single / `16.75 S` pair, coupled-recurrence nonsingularity, collision-quotient rank boundary, and Frobenius norm / `Cross` / wire-basis solvers), and the **19-theorem Lean 4 formalization** (`proofs/transposed_parity_mds/`). |
| **[Ch. 4 — LRC Family: Sum-Rank, Frob16 & Transpose](docs/math/04-lrc-sumrank-frob-and-transpose.md)** | Excess erasure budget $`\Delta(I) \le h`$, `P300` Sum-Rank Moore MR-LRC, `P301` optimal-distance Cauchy, `P305` certified 1-byte $`h = 3`$ PMDS (`179,940` patterns), `P308`/`P309` 1-byte `16+2+4` Orbit & Shift4 (`10S` pair, `71,181` patterns), plus Arena Challengers `AS-Pack4` (`1001`/`1002`), `Frob16` Kummer (`1003`/`1004`, `251,895` orbits), and Transpose LRCs `D32`/`A32`/`D64`/`A64` (`1005`–`1008`). |
| **[Ch. 5 — VTC Integrity & Primary References](docs/math/05-vtc-integrity-and-references.md)** | Domain-separated SHA-256 preimages (`"LYNX-STRIPE-V1\0"` / `"LYNX-LEAF-V1\0"`), pre-read `LYNX_AUTH_REQUIRED` gate, BDD ($`2e + s \le d - 1`$) vs. `AUTH_PMDS` ($`\Delta(E \cup S) \le h - 1`$) capability bounds, Vandermonde basis-lane probing ($`N_{\mathrm{probes}} \in \{1, 19, 29\}`$), zero-mutation VTC atomicity, and literature references. |

---

## Core Conventions & Base-Field Determinism

All $`\mathbb{F}_{2^8}`$ arithmetic across Lynx uses the primitive Reed–Solomon polynomial

```math
\mathbb{F}_{2^8} \cong \mathbb{F}_2[x] / (x^8 + x^4 + x^3 + x^2 + 1) \qquad (\text{hex } \mathtt{0x11D},\;\; \text{primitive generator } \mathtt{0x02}),
```

accelerated on x86-64 `GFNI` via planar `vgf2p8affineqb` constant-multiply matrices and conjugation by the self-inverse Pascal ring isomorphism $`T = \mathtt{0xFFAACC88F0A0C080}`$ ($`T^2 = I`$) to/from hardware `0x11B`, so `AVX-512+GFNI`, `AVX-512`, `AVX2+GFNI`, `AVX2`, `SSSE3`, `ARM64 NEON` (`0x1D` deferred `PMULL.P8`), and portable `Scalar` backends produce bit-for-bit identical wire bytes. Larger towers extend $`\mathbb{F}_{2^8}`$ via iterated Artin–Schreier equations ($`\mathbb{F}_{2^{16}}`$ with `0x20`, $`\mathbb{F}_{2^{32}}`$ with `0x2000`, $`\mathbb{F}_{2^{64}}`$ and $`\mathbb{F}_{2^{256}}`$ in Transpose LRCs) or the degree-16 extension $`E_{16} = \mathbb{F}_{2^8}[z]/(z^{16} + z^3 + z + \mathtt{0x06})`$ in `Flat T16`.

Every persistent stripe is bound by a canonical 64-byte little-endian wire descriptor (`lynx_wire_descriptor_t`, magic `"LYNX"`, `<4s4H5IQ6I>`) hashed via SHA-256 (`W_32`), and all hot-path planning and execution reside in caller-supplied 64-byte-aligned arenas (`hot_path_alloc_max = 0`, `hot_path_mmap_sbrk_max = 0`).

---

## Notation Reference

| Symbol | Meaning |
| :--- | :--- |
| $`k, r, n`$ | Data shard count, parity count ($`h`$ global + $`\ell`$ local for LRCs), total stripe width $`n = k + r`$ |
| $`\alpha, L`$ | Sub-packetization factor (subpackets per shard) and subpacket byte size $`L = S_{\mathrm{eff}} / \alpha`$ |
| $`S_{\mathrm{req}}, S_{\mathrm{eff}}`$ | Requested shard size and aligned effective shard size $`64\alpha \lceil S_{\mathrm{req}} / (64\alpha) \rceil`$ |
| $`Q, A_Q(I)`$ | Block-device physical sector size ($`Q = 4096`$ B) and outward sector rounding $`[Q\lfloor a/Q \rfloor, Q\lceil b/Q \rceil)`$ |
| $`B_{\mathrm{logical}}, B_{4\mathrm{K}}`$ | Exact logical helper read bytes vs. unioned `4 KiB` physical device read bytes |
| $`C_{\mathrm{logical}}, C_{\mathrm{physical}}`$ | Repair cut ratios $`k S_{\mathrm{req}} / \overline{B}_{\mathrm{logical}}`$ and $`k S_{\mathrm{req}} / \overline{B}_{4\mathrm{K}}`$ |
| $`R, b_P`$ | Contiguous helper extent run count; small-write `4 KiB` parity sector fanout |
| $`\Delta(I)`$ | LRC excess erasure count $`\lvert I \cap P \rvert + \sum_g \max(0, \lvert I \cap G_g \rvert - 1)`$ |
| $`e, s, d`$ | Unknown corruptions, known erasures, and minimum Hamming distance |

---

## Profile & 29-Contender Arena Map

| Family | IDs | Construction & Geometry | Key Metric & Chapter |
| :--- | :---: | :--- | :--- |
| **CLAY MSR** | `100` | Coupled-layer MSR (`10+4`, `16+4`, $`\alpha = q^t`$, Normalized Cauchy, $`c = \mathtt{0x02}`$) | Exact MSR $`B_{100}`$; `Helper-Minimax` & `Sector-Aware` ([Ch. 2](docs/math/02-clay-msr-and-shared16.md)) |
| **Shared16** | `101` | Shared-plane coupled MSR ($`r = 4, \alpha = 16`$, Vandermonde, $`c = \mathtt{0x07}`$) | $`\le 2`$ extents/helper, `2.57x–2.69x` `4K` cut, `152.6 KiB` RAM ([Ch. 2](docs/math/02-clay-msr-and-shared16.md)) |
| **Cyclic DFT** | `201`, `202` | Odd-Abelian $`G = (\mathbb{Z}/15\mathbb{Z})^{g-1}`$ (`64+16`, $`\alpha = 225 / 3375`$) | `23S` logical at G4, `1–2` extents (`Gray-Bucket`), `7.3 KiB` RAM ([Ch. 3](docs/math/03-wide-cyclic-and-transposed-parity.md)) |
| **Cyclotomic $`\mathbb{F}_2`$** | `211`–`213` | Binary quotient rings $`R_p = \mathbb{F}_2[Z]/(\Phi_p(Z))`$, $`p \in \{255, 257, 4369\}`$ | Pure-XOR cyclic ring checks, 16/16/256 Frobenius orbits ([Ch. 3](docs/math/03-wide-cyclic-and-transposed-parity.md)) |
| **Flat T16** | `230` | Transposed-Parity MDS (`64+16`, $`E_{16}, \alpha = 16`$, $`V X + \gamma (U X)^{\mathsf{T}} = 0`$) | `139/16 = 8.6875 S` (**`7.37x`** cut, `1` extent), 19 Lean 4 theorems ([Ch. 3](docs/math/03-wide-cyclic-and-transposed-parity.md)) |
| **Tier-A LRC** | `300`, `301`, `305`, `308`, `309` | Sum-Rank MR (`300`), Cauchy $`d = h + 2`$ (`301`), 1-byte PMDS (`305`), 1-byte `16+2+4` Orbit/Shift4 (`308`/`309`) | Exact PMDS up to `179,940` / `71,181` patterns; `10S` pair on `309` ([Ch. 4](docs/math/04-lrc-sumrank-frob-and-transpose.md)) |
| **Arena LRC** | `1001`–`1009` | Unfrozen challengers: `AS-Pack4` LW/RF, `Frob16` Kummer, Transpose `D32`/`A32`/`D64`/`A64`, Scalar `64+8+8` | `251,895` Frob16 orbits; up to **`7.11x`** `4K` cut on `A64` ([Ch. 4](docs/math/04-lrc-sumrank-frob-and-transpose.md)) |

---

## Formal Proof & Verification Status

- **Lean 4 (`proofs/transposed_parity_mds/`):** 19 zero-`sorry` theorems in Lean `v4.35.0-rc2` + Mathlib under namespace `TransposedParityMds` ([Ch. 3 §3.4](docs/math/03-wide-cyclic-and-transposed-parity.md#34-machine-checked-lean-4-formalization-19-theorems)).
- **Independent Algebraic Verification:** All field roots and cyclotomic orbits, `E_16` irreducibility, all `10,626` four-node `Shared16` blocks, all `14` `Helper-Minimax` permutations, all `179,940` `P305` and `71,181` `P308`/`P309` maximal erasure patterns, and the `251,895` `Frob16` Burnside orbit count are exhaustively checked alongside the `20,944`-cell benchmark suite.
