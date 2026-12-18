# Lynx — Detailed Mathematical Specification & Chapter Index

> **Navigation:** [Overview](README.md) · [Math in 5 Minutes](math.md)

This index maps the finite-field constructions, `4 KiB` physical block-device I/O models, subpacket storage layouts, Verify-Then-Commit (VTC) integrity contracts, and Lean 4 formal proofs for **Lynx's six active profiles (`101`, `105`, `106`, `230`, `300`, `301`)** across six focused chapters.

---

## Chapter Map

| Chapter | Topics Covered |
| :--- | :--- |
| **[Ch. 1 — Distributed Storage Repair I/O](docs/math/01-distributed-storage-repair-io.md)** | Classical MSR cut-set bound vs. planned `4 KiB` physical sector union $`B_{4\mathrm{K}}`$, profile shard-size grids (`LYNX_INVALID_SIZE`), zero-overread divisibility ($`4096 \mid L`$), helper extent count $`R`$, three-level NVMe coalescer (default `LYNX_IO_MIN_BYTES`; optional `LYNX_IO_MIN_ESTIMATED_TIME` `35,000 B`/req), and small-write parity fanout $`b_P`$. |
| **[Ch. 2 — Clay101 Shared16 & Layouts](docs/math/02-clay-shared16-and-layouts.md)** | Primitive RS field $`\mathbb{F}_{2^8}`$ (`0x11D`), involutory pairwise coupling $`T_c`$ ($`c = \mathtt{0x07}`$), `Shared16` (`Profile 101`, $`r = 4, \alpha = 16`$, Vandermonde checks verified across all `10,626` 4-node patterns, sibling-helper formula $`B_{101}`$, all five geometries `2.11×–2.76×`), and active layouts `LINEAR` (`1`) & `SHARED_ROTATE` (`7`, `p2l`/`l2p`). |
| **[Ch. 3 — Wide-Stripe 64+16 Flat-T16 & Lean 4](docs/math/03-wide-stripe-flat-t16-and-lean4.md)** | Transposed-Parity MDS `Flat-T16` (`Profile 230`, `64+16`, $`E_{16}, \alpha = 16`$, $`B/S = 139/16 = 8.6875`$ single / $`16.75`$ cross-group pair, unit-column-sum $`(x-1)`$ compositum nonsingularity, collision-quotient rank boundary, per-decode `T16ErasureDecodePlan` SIMD solvers), and all **19 Lean 4 theorems** (`proofs/transposed_parity_mds/`). |
| **[Ch. 4 — LRC300 Sum-Rank & LRC301 Cauchy](docs/math/04-lrc-sumrank-and-cauchy.md)** | Excess erasure budget $`\Delta(I) \le h`$ over augmented groups $`H_g = D_g \cup \{L_g\}`$, `LRC300` Sum-Rank Moore MR-LRC (ordered $`\mathbb{F}_{2^8}`$/$`\mathbb{F}_{2^{16}}`$ domain precedence, MR proof), `LRC301` optimal-distance 1-byte Normalized Cauchy LRC ($`d_{\min} = h + 2`$, admissibility guard, non-MR counterexample), and geometry-dependent trade-offs. |
| **[Ch. 5 — VTC Integrity, 7-ISA Backends & References](docs/math/05-vtc-integrity-and-references.md)** | Domain-separated `SHA-256` preimages (`"LYNX-STRIPE-V1\0"` / `"LYNX-LEAF-V1\0"`), pre-read vs. post-read authentication checks, BDD ($`2e + s \le d_{\min} - 1`$) vs. `LYNX_EC_AUTH_PMDS` on `LRC300`, deterministic Vandermonde probing (`1/19` mixed, `1/19/29` no-erasure), full-stripe VTC vs. `LYNX_REQUIRE_LEAVES` contracts, 7-ISA table, and primary references. |
| **[Ch. 6 — Exact-MDS `r = 6` Regenerating Codes](docs/math/06-clay-r6-exact-mds.md)** | Consecutive Vandermonde (`20`-mul XOR-symmetric `10+6`) & `ASR-RS` ($`k \gt 10`$), `SHARED16_R6` (`105`, Half-Multiply $`E_2`$ `0x20`/`0x2B` coupling $`T_z`$, `134,596/134,596` MDS to `18+6`, `Layout-32K`/`Layout-64K+`), `FLAT64_R6` (`106`, $`S = 6 L_6 + 4 L_4`$, $`E_2`$ `0x20`/`0x2B`/`0x60` & $`E_4`$ `0x06`, `593,775/593,775` MDS to `24+6`), Karatsuba `e2_lincomb_128`, and `2-Vec` LUT sharing. |

---

## Core Conventions & Base-Field Determinism

All $`\mathbb{F}_{2^8}`$ arithmetic across Lynx uses the primitive Reed–Solomon polynomial

```math
\mathbb{F}_{2^8} \cong \mathbb{F}_2[x] / (x^8 + x^4 + x^3 + x^2 + 1) \qquad (\text{hex } \mathtt{0x11D},\;\; \text{primitive generator } \mathtt{0x02}).
```

Production x86-64 `GFNI` kernels broadcast direct `0x11D` constant-multiplication matrices into `VGF2P8AFFINEQB` (`kGf8Tables.mul_mat_11d[c]`), non-GFNI x86 SIMD backends (`AVX-512`, `AVX2`, `SSSE3`) use 4-bit split-nibble `VPSHUFB`/`PSHUFB`, and baseline `ARMv8.0-A NEON` uses 4-bit split-nibble `vqtbl1q_u8` + `veorq_u8` — guaranteeing bit-identical wire outputs across all 7 backends. Extension fields build directly atop `0x11D`: `LRC300` uses the Artin–Schreier tower $`\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \mathtt{0x20})`$ (generator `0x0104`), `SHARED16_R6`/`FLAT64_R6` use $`E_2 = \mathbb{F}_{2^8}[z]/(z^2 + z + a_0)`$ ($`a_0 \in \{\mathtt{0x20}, \mathtt{0x2B}, \mathtt{0x60}\}`$) and quartic $`E_4 = \mathbb{F}_{2^8}[u]/(u^4 + u^3 + u^2 + \mathtt{0x06})`$, and `Flat-T16` uses the degree-16 extension $`E_{16} = \mathbb{F}_{2^8}[z]/(z^{16} + z^3 + z + \mathtt{0x06})`$.

Every persistent stripe is bound by a canonical 64-byte little-endian wire descriptor (`lynx_wire_descriptor_t`, magic `"LYNX"`, struct format `<4s4H5IQ6I`, final two reserved `uint32_t` words zero) hashed via `SHA-256` ($`W_{32}`$), and all hot-path planning and execution reside in caller-supplied 64-byte-aligned arenas (`hot_path_alloc_max = 0`).

---

## Notation Reference

| Symbol | Meaning |
| :--- | :--- |
| $`k, r, n`$ | MDS data shards (`cfg.k`), parity shards (`cfg.r`), and total width $`n = k + r`$ |
| $`k, \ell, h`$ | LRC data shards (`cfg.k`), local XOR parities (`cfg.l`), and global parities (`cfg.r`), $`n = k + \ell + h`$ |
| $`\alpha, L`$ | Sub-packetization factor (subpackets per shard) and subpacket byte size $`L = S_{\mathrm{eff}} / \alpha`$ |
| $`S_{\mathrm{req}}, S_{\mathrm{eff}}`$ | Requested shard size and caller-aligned effective shard size $`64\alpha \lceil S_{\mathrm{req}} / (64\alpha) \rceil`$ |
| $`Q, A_Q(I)`$ | Block-device physical sector size ($`Q = 4096`$ B) and outward sector rounding $`[Q\lfloor a/Q \rfloor, Q\lceil b/Q \rceil)`$ |
| $`B_{\mathrm{logical}}, B_{4\mathrm{K}}`$ | Exact logical helper read bytes vs. unioned `4 KiB` physical device read bytes |
| $`C_{\mathrm{logical}}, C_{\mathrm{physical}}`$ | Planned repair cut ratios $`k S_{\mathrm{req}} / \overline{B}_{\mathrm{logical}}`$ and $`k S_{\mathrm{req}} / \overline{B}_{4\mathrm{K}}`$ |
| $`R, b_P`$ | Contiguous helper extent run count; small-write `4 KiB` parity sector fanout |
| $`D_g, H_g, P`$ | LRC data group $`D_g`$, augmented local group $`H_g = D_g \cup \{L_g\}`$, and global parity set $`P`$ |
| $`\Delta(I)`$ | LRC excess erasure count $`\lvert I \cap P \rvert + \sum_g \max(0, \lvert I \cap H_g \rvert - 1)`$ |
| $`d_{\mathrm{help}}, d_{\min}, d_f`$ | Helper count ($`k \le d_{\mathrm{help}} \le n - 1`$), minimum Hamming distance, and polynomial degree $`d_f`$ |
| $`P_{\mathrm{proj}}`$ | Projection matrix ($`I_{16}`$) in the `Flat-T16` equation $`V X + \gamma P_{\mathrm{proj}} (U X)^{\mathsf{T}} = 0`$ |
| $`e, s`$ | Unknown corrupted node count and known erasure count |

---

## Six Active Production Profiles

| Profile | ID | Construction & Geometries | Key Properties & Chapter |
| :--- | :---: | :--- | :--- |
| **`LYNX_CLAY_SHARED16`** | `101` | Shared-plane coupled MDS ($`r = 4, \alpha = 16`$, Vandermonde, $`c = \mathtt{0x07}`$, `6+4`..`20+4`) | $`\le 2`$ ext/helper (`Shared-Rotate`, single-node, pre-split), **`2.11×–2.76×`** `4 KiB` cut (`2.57×`/`2.69×` on `10+4`/`16+4`), `152.6 KiB` enc plan+WS ([Ch. 2](docs/math/02-clay-shared16-and-layouts.md)) |
| **`LYNX_PROFILE_SHARED16_R6`** | `105` | All-node Half-Multiply $`E_2`$ (`0x20`/`0x2B`) coupled MDS ($`r = 6, \alpha = 16`$, `6+6..18+6`) | Symmetric data+parity 1-loss (**`-65.0%`** `10+6`, $`\le 2`$ ext), **`-40.0%`** 2-loss, `134,596` MDS ([Ch. 6](docs/math/06-clay-r6-exact-mds.md)) |
| **`LYNX_PROFILE_FLAT64_R6`** | `106` | Heterogeneous `XorSym-Flat6+Flat4` MDS ($`r = 6, \alpha = 6+4`$, $`E_2`$/$`E_4`$, `6+6..24+6`) | Peak cold DRAM `1T`/`8T` encode & data repair (**`-66%..-69%`** 1-loss, **`-40%..-44%`** 2-loss), `593,775` MDS ([Ch. 6](docs/math/06-clay-r6-exact-mds.md)) |
| **`LYNX_PROFILE_TRANSPOSE_FLAT_T16`** | `230` | Transposed-Parity MDS (`64+16`, $`E_{16}, \alpha = 16`$, $`V X + \gamma (U X)^{\mathsf{T}} = 0`$) | $`B/S = 139/16 = 8.6875`$ (**`1024/139 ≈ 7.37×`** cut, `1` ext single-node), 19 Lean 4 theorems ([Ch. 3](docs/math/03-wide-stripe-flat-t16-and-lean4.md)) |
| **`LYNX_LRC_MR_SUMRANK`** | `300` | Sum-Rank Moore MR-LRC ($`\alpha = 1`$, $`\mathbb{F}_{2^8}`$ & $`\mathbb{F}_{2^{16}}`$, `(12,2,2)`, `(16,2,4)`, `(32,4,4)`) | Unconditional MR erasure recovery ($`\Delta(I) \le h`$), locator-qualified `LYNX_EC_AUTH_PMDS` healing ([Ch. 4](docs/math/04-lrc-sumrank-and-cauchy.md)) |
| **`LYNX_PROFILE_LRC_CAUCHY_OPT`** | `301` | Optimal-distance 1-byte Cauchy LRC ($`\alpha = 1`$, $`\mathbb{F}_{2^8}`$, `(12,2,2)`, `(16,2,4)`) | Exact $`d_{\min} = h + 2`$, faster `(16,2,4)` encode & multi-decode, `BDD` healing ([Ch. 4](docs/math/04-lrc-sumrank-and-cauchy.md)) |

---

## Formal Proof & Verification Status

- **Lean 4 (`proofs/transposed_parity_mds/`):** 19 public theorems in `Solution.lean` delegating to `prove_<name>` across 6 proof modules (`0` `sorry` and standard axioms `propext`, `Quot.sound`, `Classical.choice` only; `Challenge.lean` intentionally contains 19 statement-only placeholders) in Lean `v4.35.0-rc2` + Mathlib under namespace `TransposedParityMds`. The Lean proofs cover symbolic finite-field MDS/repair properties and existential systematic-Vandermonde $`\mathbb{F}_{2^8}`$ witnesses ([Ch. 3 §3.3](docs/math/03-wide-stripe-flat-t16-and-lean4.md)).
- **Empirical CTest & ISA/ABI Audits:** Concrete `0x11D` normalized-Cauchy tables, sampled $`E_{16}`$ inverses (`test_cyclic_c0.cpp`), all `10,626` four-node `Clay101 Shared16` erasure patterns, compile-time `consteval` Rabin irreducibility `static_assert` proofs over $`\mathbb{F}_{2^8}`$ (`0x11D`) for all extension moduli ($`E_2`$, $`E_4`$, $`E_{16}`$, and `Flat-T16` $`\gamma`$), exhaustive `8,008 / 8,008` real-payload `10+6` six-node MDS patterns for both `SHARED16_R6` and `FLAT64_R6`, and the dedicated `clay_r6_mds_mothers` CTest exhaustively certifying all `857,760 / 857,760` six-node erasure patterns across all six mother codes (`SHARED16` `10+6/14+6/18+6` and `FLAT64` `10+6/16+6/24+6`, incl. all `841,744` `>10+6` patterns; locked SHA-256 certificate `80e0033c969e65e19d3ba1e3bbd2c6dcc7256da8643ee93b87c2101c22ef6a82`, plus exhaustive all-width `FLAT64_R6` $`k = 6..16`$ `244,365 / 244,365` incl. `225,709 / 225,709` $`k = 11..16`$ under locked SHA-256 certificate `19b8c31bfdd7be0f9237df10432ddfbf490cf1d7d8966b262781ecee56a7dcff`, 11 intermediate-width regression supports, and negative singular controls), `Flat-T16` single/pair/multi-erasure identities, `LRC300`/`LRC301` recovery checks, and VTC `SHA-256` zero-mutation atomicity are verified by the CTest suite alongside `tests/audit_isa.py` (`47/47 @@LYNX_1.0` ABI exports, `0` x86 `%zmm` register spills in hot loops, `0` `.text` COMDAT leaks, plus optional `--arm64-obj` cross-compiled baseline `ARMv8.0-A` NEON ISA-isolation audit).
