# Lynx — Detailed Mathematical Specification & Chapter Index

> **Navigation:** [Overview](README.md) · [Math in 5 Minutes](math.md)

This index maps the finite-field constructions, `4 KiB` physical block-device I/O models, subpacket storage layouts, Verify-Then-Commit (VTC) integrity contracts, and Lean 4 formal proofs for **Lynx's seven active profiles (`101`, `105`, `106`, `230`, `300`, `311`, `312`)** across six focused chapters.

---

## Chapter Map

| Chapter | Topics Covered |
| :--- | :--- |
| **[Ch. 1 — Distributed Storage Repair I/O](docs/math/01-distributed-storage-repair-io.md)** | Classical MSR cut-set bound vs. planned `4 KiB` physical sector union $`B_{4\mathrm{K}}`$, profile shard-size grids (`LYNX_INVALID_SIZE`), zero-overread divisibility ($`4096 \mid L`$), helper extent count $`R`$, three-level NVMe coalescer (`LYNX_IO_EXACT` or `LYNX_IO_DEVICE`, default objective `LYNX_MIN_BYTES`), and small-write parity fanout $`b_P`$. |
| **[Ch. 2 — Clay101 Shared16 & Layouts](docs/math/02-clay-shared16-and-layouts.md)** | Primitive RS field $`\mathbb{F}_{2^8}`$ (`0x11D`), involutory pairwise coupling $`T_c`$ ($`c = \mathtt{0x07}`$), `Shared16` (`Profile 101`, $`r = 4, \alpha = 16`$, Vandermonde checks verified across all `10,626` 4-node patterns, sibling-helper formula $`B_{101}`$, all five geometries `2.11×–2.76×`), and active layouts `LINEAR` (`1`) & `SHARED_ROTATE` (`7`, `p2l`/`l2p`). |
| **[Ch. 3 — Wide-Stripe 64+16 Flat-T16 & Lean 4](docs/math/03-wide-stripe-flat-t16-and-lean4.md)** | Transposed-Parity MDS `Flat-T16` (`Profile 230`, `64+16`, $`E_{16}, \alpha = 16`$, $`B/S = 139/16 = 8.6875`$ single / $`16.75`$ cross-group pair / $`19.4921875`$ 16-stripe `GF(16)` rotated worst-pair mean, unit-column-sum $`(x-1)`$ compositum nonsingularity, per-decode `T16ErasureDecodePlan` SIMD solvers), and all **26 Lean 4 theorems** (`proofs/transposed_parity_mds/`). |
| **[Ch. 4 — Maximally Recoverable LRCs (`300`, `311`, `312`)](docs/math/04-lrc-sumrank-and-cauchy.md)** | Excess erasure budget $`\Delta(I) \le h`$ over augmented groups $`H_g = D_g \cup \{L_g\}`$, `LRC300` Sum-Rank Moore MR-LRC ($`\mathbb{F}_{2^8}`$/$`\mathbb{F}_{2^{16}}`$), 1-byte $`\mathbb{F}_{2^8}`$ Exact-MR mother curves `LRC311` (`20+2+3`) & `LRC312` (`21+3+3`) (replacing retired non-MR `301`), puncturing/shortening MR proofs, and `LYNX_LAYOUT_CIRCULAR_INTERLEAVED` (`layout = 8`). |
| **[Ch. 5 — VTC Integrity, 8-ISA Backends & References](docs/math/05-vtc-integrity-and-references.md)** | Domain-separated `SHA-256` preimages (V2 stripe and shard digests, V1 range leaves, V2 recipes and V1 bindings), pre-read vs. post-read authentication checks, BDD ($`2e + s \le d_{\min} - 1`$) vs. `LYNX_EC_AUTH_PMDS` on `LRC300`/`311`/`312`, deterministic Vandermonde probing (`1/19` mixed, `1/19/29` no-erasure), full-stripe VTC vs. `LYNX_REQUIRE_LEAVES` contracts, 8-ISA table, and primary references. |
| **[Ch. 6 — Exact-MDS `r = 6` Regenerating Codes](docs/math/06-clay-r6-exact-mds.md)** | Consecutive Vandermonde (`20`-mul XOR-symmetric `10+6`) & `ASR-RS` ($`k \gt 10`$), `SHARED16_R6` (`105`, Half-Multiply $`E_2`$ `0x20`/`0x2B` coupling $`T_z`$, `134,596/134,596` MDS to `18+6`, `Layout-32K`/`Layout-64K+`), `FLAT64_R6` (`106`, $`S = 6 L_6 + 4 L_4`$, $`E_2`$ `0x20`/`0x2B`/`0x60` & $`E_4`$ `0x06`, 2,384,418 supports for `k = 17..24` including 593,775 at `24+6`), Karatsuba `e2_lincomb_128`, and `2-Vec` LUT sharing. |

---

## Core Conventions & Base-Field Determinism

All $`\mathbb{F}_{2^8}`$ arithmetic across Lynx uses the primitive Reed–Solomon polynomial

```math
\mathbb{F}_{2^8} \cong \mathbb{F}_2[x] / (x^8 + x^4 + x^3 + x^2 + 1) \qquad (\text{hex } \mathtt{0x11D},\;\; \text{primitive generator } \mathtt{0x02}).
```

Production x86-64 `GFNI` kernels broadcast direct `0x11D` constant-multiplication matrices into `VGF2P8AFFINEQB` (`kGf8Tables.mul_mat_11d[c]`), non-GFNI x86 SIMD backends (`AVX-512`, `AVX2`, `SSSE3`) use 4-bit split-nibble `VPSHUFB`/`PSHUFB`, baseline `ARMv8.0-A NEON` uses 4-bit split-nibble `vqtbl1q_u8` + `veorq_u8` (with optional `ARMv8 Crypto PMULL` leaves), and `WASM SIMD128` uses `wasm_i8x16_swizzle` — guaranteeing bit-identical wire outputs across all 8 public ISA backends. Extension fields build directly atop `0x11D`: `LRC300` uses the Artin–Schreier tower $`\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \mathtt{0x20})`$ (generator `0x0104`), `SHARED16_R6`/`FLAT64_R6` use $`E_2 = \mathbb{F}_{2^8}[z]/(z^2 + z + a_0)`$ ($`a_0 \in \{\mathtt{0x20}, \mathtt{0x2B}, \mathtt{0x60}\}`$) and quartic $`E_4 = \mathbb{F}_{2^8}[u]/(u^4 + u^3 + u^2 + \mathtt{0x06})`$, and `Flat-T16` uses the degree-16 extension $`E_{16} = \mathbb{F}_{2^8}[z]/(z^{16} + z^3 + z + \mathtt{0x06})`$.

Every persistent stripe is bound by a canonical 64-byte little-endian wire descriptor (`lynx_wire_t`, magic `"LYNX"`, struct format `<4s4H5IQ6I`, final two reserved `uint32_t` words zero) hashed via `SHA-256` ($`W_{32}`$), and all hot-path planning and execution reside in caller-supplied 64-byte-aligned arenas (`hot_path_alloc_max = 0`).

---

## Notation Reference

| Symbol | Meaning |
| :--- | :--- |
| $`k, r, n`$ | MDS data shards (`cfg.k`), parity shards (`cfg.r`), and total width $`n = k + r`$ |
| $`k, \ell, h`$ | LRC data shards (`cfg.k`), local XOR parities (`cfg.l`), and global parities (`cfg.r`), $`n = k + \ell + h`$ |
| $`\alpha, L`$ | Sub-packetization factor and uniform plane byte size $`L = S_{\mathrm{eff}} / \alpha`$ |
| $`S_{\mathrm{req}}, S_{\mathrm{eff}}`$ | Requested shard size and size on the profile grid below |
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

## Seven Active Production Profiles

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

Families 1, 2 and 3 respectively contain the three Clay-family profiles, Flat-T16 alone, and the three MR-LRC profiles (legacy non-MR profile `301` is retired fail-closed with `LYNX_UNSUPPORTED`). Clay101 and Shared16 R6 are reduced-subpacketization coupled-layer MDS codes. Their uniform single-target means of $`5.95 S`$ at `16+4` and $`3.50 S`$ at `10+6` exceed the respective MSR cut-set bounds of $`4.75 S`$ and $`2.50 S`$.

| Profile | ID | Construction & Geometries | Key Properties & Chapter |
| :--- | :---: | :--- | :--- |
| **`LYNX_PROFILE_CLAY_SHARED16`** | `101` | Shared-plane coupled MDS ($`r = 4, \alpha = 16`$, Vandermonde, $`c = \mathtt{0x07}`$, `k = 6, 10, 12, 16, 20`) | $`\le 2`$ ext/helper (`Shared-Rotate`, single-node, pre-split), **`2.11×–2.76×`** `4 KiB` cut (`2.57×`/`2.69×` on `10+4`/`16+4`), `158.5625 KiB` at `16+4` for plan + encode workspace ([Ch. 2](docs/math/02-clay-shared16-and-layouts.md)) |
| **`LYNX_PROFILE_SHARED16_R6`** | `105` | All-node Half-Multiply $`E_2`$ (`0x20`/`0x2B`) coupled MDS ($`r = 6, \alpha = 16`$, `6+6..18+6`) | Symmetric data+parity 1-loss (**`-65.0%`** `10+6`, $`\le 2`$ ext), **`-40.0%`** for `{0,1}`, `134,596` MDS ([Ch. 6](docs/math/06-clay-r6-exact-mds.md)) |
| **`LYNX_PROFILE_FLAT64_R6`** | `106` | Heterogeneous `XorSym-Flat6+Flat4` MDS ($`r = 6, \alpha = 6+4`$, $`E_2`$/$`E_4`$, `6+6..24+6`) | Peak cold DRAM `1T`/`8T` encode & data repair (**`-66%..-69%`** 1-loss, **`-40%..-44%`** 2-loss), `593,775` supports at `24+6` ([Ch. 6](docs/math/06-clay-r6-exact-mds.md)) |
| **`LYNX_PROFILE_TRANSPOSE_FLAT_T16`** | `230` | Transposed-Parity MDS (`64+16`, $`E_{16}, \alpha = 16`$, $`V X + \gamma (U X)^{\mathsf{T}} = 0`$) | $`B/S = 139/16 = 8.6875`$ (**`1024/139 ≈ 7.37×`** cut, `1` ext single-node), 26 Lean 4 theorems ([Ch. 3](docs/math/03-wide-stripe-flat-t16-and-lean4.md)) |
| **`LYNX_PROFILE_LRC_MR_SUMRANK`** | `300` | Sum-Rank Moore MR-LRC ($`\alpha = 1`$, $`\mathbb{F}_{2^8}`$ & $`\mathbb{F}_{2^{16}}`$, `(12,2,2)`, `(16,2,4)`, `(32,4,4)`) | Unconditional MR erasure recovery ($`\Delta(I) \le h`$, $`h \le 4`$), `BDD` & `LYNX_EC_AUTH_PMDS` healing ([Ch. 4](docs/math/04-lrc-sumrank-and-cauchy.md)) |
| **`LYNX_PROFILE_LRC_MR2_GF8`** | `311` | 1-byte $`\mathbb{F}_{2^8}`$ Exact-MR 2-group mother curve ($`\alpha = 1, \ell = 2, 1 \le h \le 3, 2 \le k \le 20`$) | `64,401/64,401` Exact-MR on `20+2+3`, 1-byte GFNI speed, `BDD` & `LYNX_EC_AUTH_PMDS`, optional `CIRCULAR_INTERLEAVED` `25/25` bursts ([Ch. 4](docs/math/04-lrc-sumrank-and-cauchy.md)) |
| **`LYNX_PROFILE_LRC_MR3_GF8`** | `312` | 1-byte $`\mathbb{F}_{2^8}`$ Exact-MR 3-group mother curve ($`\alpha = 1, \ell = 3, 1 \le h \le 3, 3 \le k \le 21`$) | `316,197/316,197` Exact-MR on `21+3+3`, 1-byte GFNI speed, `BDD` & `LYNX_EC_AUTH_PMDS`, optional `CIRCULAR_INTERLEAVED` `27/27` bursts ([Ch. 4](docs/math/04-lrc-sumrank-and-cauchy.md)) |

---

## Direct-shard encode memory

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

## Formal Proof & Verification Status

- **Lean 4 (`proofs/transposed_parity_mds/`):** 26 public theorems in `Solution.lean` delegating to `prove_<name>` across 8 proof modules (`0` `sorry`, `0` `native_decide`, and standard axioms `propext`, `Quot.sound`, `Classical.choice` only, verified by `con-ron`, `nanoda`, and Lean's default kernel; `Challenge.lean` intentionally contains 26 statement-only placeholders) in Lean `v4.35.0-rc2` + Mathlib under namespace `TransposedParityMds`. The suite covers Transposed-Parity MDS/repair (`1..19`), $`\mathbb{F}_{2^8}`$ MR-LRC mother curves `311` & `312` (`ByteMrLrc.lean`, `20..23`), and circular ring / `Flat-T16` slot-rotation / `64`-plane Clay `5`-extent layout bounds (`LayoutBounds.lean`, `24..26`; [Ch. 3 §3.3](docs/math/03-wide-stripe-flat-t16-and-lean4.md)).
- **CTest** covers the production Flat-T16 normalized-Cauchy tables and SIMD solvers. The Lean Flat-T8 single-repair ratio $`67/4`$ is a separate statement from profile 230’s Flat-T16 pair repair. CTest also checks 10,626 Clay101 four-node supports, 8,008 real-payload `10+6` six-loss cases for each R6 profile, LRC recovery and zero-mutation rejection of failed integrity checks.
- **ISA and ABI** checks use `tests/audit_isa.py` for the 40 `@@LYNX_2.0` exports and ISA isolation. The source gate tracks 44 live slots across three kernel tables.

### Six-loss rank certificates

`clay_r6_mds_mothers` checks each support and hashes the ordered witnesses. The mother and width sweeps overlap. The width sweeps alone cover all 2,628,783 Flat64 supports at `k = 6..24` with zero singular cases.

| Scope | Supports | SHA-256 |
| :--- | ---: | :--- |
| Shared16 `10/14/18` and Flat64 `10/16/24` mothers | 857,760 | `80e0033c969e65e19d3ba1e3bbd2c6dcc7256da8643ee93b87c2101c22ef6a82` |
| Flat64 quadratic `k = 6..16` | 244,365 | `19b8c31bfdd7be0f9237df10432ddfbf490cf1d7d8966b262781ecee56a7dcff` |
| Flat64 quartic `k = 17..24` | 2,384,418 | `a388f389acaafd7b82e7c79b6b819c0f26b313355b75c50e2ceec826c518a223` |
