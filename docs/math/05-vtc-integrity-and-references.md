# Chapter 5: Verify-Then-Commit Integrity, 8-ISA Backends & References

> **Navigation:** [5-Min Overview](../../math.md) · [Chapter Index](../../math_details.md) · [Prev: Ch. 4](04-lrc-sumrank-and-cauchy.md)

> [!NOTE]
> **In this chapter** we cover V2 stripe commitments, authenticated range reads, schedule hashes, error-correction limits and the eight public execution backends.

## 5.1 Domain-separated SHA-256 commitments

Let $`H`$ denote [SHA-256](#ref-fips180), $`W_{32}`$ the hash of the canonical 64-byte `lynx_wire_t`, and $`\Vert`$ byte concatenation. Each quoted domain ends in one NUL byte. The caller must protect the expected digest and its metadata externally. An unkeyed digest alone cannot establish who supplied them.

### Whole stripes

`LYNX_STRIPE_SHA256` uses a **two-level Merkle vector commitment**. First hash each data shard with its index under `"LYNX-SHARD-V2\0"` (14 B). Then hash the ordered vector of 32-byte digests under `"LYNX-STRIPE-V2\0"` (15 B).

```math
\begin{aligned}
M(g) &= W_{32} \Vert \operatorname{LE64}(\mathrm{stripeId}) \Vert \operatorname{LE64}(g), \\
h_i &= H(\texttt{"LYNX-SHARD-V2}\backslash\texttt{0"} \Vert M(g) \Vert \operatorname{LE32}(i) \Vert D_i), \\
H_S &= H(\texttt{"LYNX-STRIPE-V2}\backslash\texttt{0"} \Vert M(g) \Vert h_0 \Vert \cdots \Vert h_{k-1}).
\end{aligned}
```

Here $`g`$ is the stripe generation. The shard header takes 66 bytes and the root preimage takes $`63+32k`$ bytes. Only the $`k`$ systematic shards enter the vector. Full-stripe correction checks parity equations separately. Recompute old V1 stripe digests before using V2. The persistent wire descriptor remains version 1.

### Stored ranges

Both repair schemes use `"LYNX-LEAF-V1\0"` (13 B) with the individual leaf generation $`g_L`$. Each 81-byte header binds the exact stored interval.

```math
\begin{aligned}
A &= \texttt{"LYNX-LEAF-V1}\backslash\texttt{0"} \Vert M(g_L) \Vert \operatorname{LE32}(\mathrm{node}),\\
H_L &= H(A \Vert \operatorname{LE64}(\mathrm{offset}) \Vert \operatorname{LE64}(\mathrm{length}) \Vert \mathrm{storedBytes}).
\end{aligned}
```

- `LYNX_LEAF_SHA256` takes one leaf per wanted output in schedule order.
- `LYNX_HELPER_AND_TARGET_SHA256` takes `exact_count + output_count` leaves. Supply the exact logical helper ranges in `schedule_info.exact` order, followed by the target ranges in `outputs` order. Verify helpers before decoding and targets before commit. Device padding and bridged gaps are outside these commitments. Both schemes satisfy `LYNX_REQUIRE_LEAVES`.

### Logical recipes and physical bindings

`compute_recipe_hash` in `src/api/lynx_api.cpp` uses **`"LYNX-RECIPE-V2\0"` (15 B)**. The earlier `"LYNX-RECIPE-V1\0"` (15 B) domain is incompatible. The recipe hashes the wire hash, operation, resolved and requested methods, objective, trust, helper cap, interleaved unavailable/wanted/slow masks, decode erasure list, exact ranges and outputs. Fixed-width integers use little-endian order.

`compute_binding_hash` uses **`"LYNX-BINDING-V1\0"` (16 B)** followed by the recipe hash and the counted region, source and piece-map arrays. `lynx_rebind_io` preserves the logical recipe. Pass the current `binding_hash` with `LYNX_SOURCE_SLOTS` or a stale submission returns `LYNX_STALE`. `LYNX_EXACT_SLOTS` uses a null binding.

---

## 5.2 Authentication Before Payload Access & Post-Read Verification

`src/integrity/lynx_sha256.cpp` (`validate_ec_auth_preread`) and `src/api/lynx_api.cpp` enforce authentication checks in two distinct phases:

### Phase 1 — Pre-Read Validation (Before Touching Payload Bytes)

| Mode & Condition | Returned Error Code |
| :--- | :--- |
| `LYNX_EC_AUTH_PMDS`: missing `auth` or `scheme != LYNX_STRIPE_SHA256` | `LYNX_AUTH_REQUIRED` |
| `LYNX_EC_BOUNDED_DISTANCE` (`BDD`): `auth == NULL` | `LYNX_SUCCESS` *(unauthenticated BDD allowed)* |
| `LYNX_EC_BOUNDED_DISTANCE` (`BDD`): `auth != NULL` with `scheme != LYNX_STRIPE_SHA256` | `LYNX_INVALID_ARGUMENT` |
| Any full-stripe EC mode: nonempty leaf descriptors (`leaves != NULL` or `leaf_count != 0`) | `LYNX_INVALID_ARGUMENT` |
| `LYNX_EC_AUTH_PMDS` outside profiles 300/311/312, or a positive `error_budget` with erasures on 230 | `LYNX_UNSUPPORTED` |

### Phase 2 — Post-Read Verification (Before Committing Caller Buffers)

| Verification Failure Condition | Returned Error Code |
| :--- | :--- |
| Recomputed `LYNX_STRIPE_SHA256` or `LYNX_LEAF_SHA256` digest fails constant-time comparison | `LYNX_INTEGRITY_FAILURE` |
| Error pattern exceeds active locator coverage or algebraic rank constraints | `LYNX_UNCORRECTABLE` / `LYNX_INTEGRITY_FAILURE` |

---

## 5.3 Error & Erasure Budgets and Capability Boundaries

Let $`e`$ be the count of unknown corrupted nodes, $`s`$ the count of known erasures, and $`d_{\min}`$ the minimum Hamming distance of the code.

- **Bounded-Distance Decoding (`LYNX_EC_BOUNDED_DISTANCE`):**

```math
2 e + s \le d_{\min} - 1.
```

  Within this Hamming radius, at most one codeword matches all uncorrupted surviving nodes. `auth` is optional in BDD mode; when supplied, full-stripe `LYNX_STRIPE_SHA256` verification guards against out-of-radius corruptions.
- **Authenticated PMDS (`LYNX_EC_AUTH_PMDS`, advertised on Exact-MR `LRC300`, `LRC311`, and `LRC312`):** For unknown error set $`E`$ and known erasure set $`S`$, candidate acceptance enforces the excess-erasure budget

```math
\Delta(E \cup S) \le h - 1, \qquad \Delta(I) = \lvert I \cap P \rvert + \sum_{g = 0}^{\ell - 1} \max\!\big(0,\, \lvert I \cap H_g \rvert - 1\big),
```

  together with pure-erasure recovery up to $`\Delta(S) \le h`$ and an authenticated pure-global-error path when $`S = \varnothing`$ and systematic data are intact (`src/profiles/lrc/lrc_ec.cpp`).
- **Explicit Locator & Profile Boundaries:**
  - `LRC300`, `LRC311`, and `LRC312` guarantee unconditional MR *erasure* recovery for all $`\Delta(S) \le h`$, while authenticated silent-error healing additionally depends on locator coverage: generalized multi-column syndrome localization (MK) handles full-rank error rows across up to 8 independent syndrome columns, whereas low-weight support search ($`w \le 3`$) and projected syndrome matching plus the `(32,4,4)` inverse-Frobenius locator cover additional rank-deficient cases. Rank-deficient 4-error patterns outside specialized locators (e.g., identical-value rank-1 corruption on `{0, 1, 2, 8}` in `(16,2,4)` with $`\Delta = 2 \le 3`$) fail safely without committing wrong data (`LYNX_UNCORRECTABLE` / `LYNX_INTEGRITY_FAILURE`).
  - **Flat-T16 (230)** supports single-error localization and correction ($`e=1,\ s=0`$). At the first nonzero syndrome position, `t16_locate_one` tests each candidate column $`c`$ against $`S_{p,t}=V_{p,c}x_t+[t=c\bmod 16]\gamma x_p`$. The engine stages erasure recovery for the matching node and checks the full result. For known erasures set `error_budget=0`. The five-moment rack theorem in Lean describes a separate construction.
  - **R6 (105 and 106)** supports $`2e+s\le6`$. After singleton and pair searches, the $`e=3,\ s=0`$ pass uses a deterministic **300-set covering**. Ten six-node blocks translated by all 30 cyclic shifts cover every triple on 30 nodes. For shorter stripes, intersect with real nodes, discard sets smaller than three and pad the rest to six distinct nodes. A set containing the true triple leaves a clean decoding basis. The decoder checks candidate discrepancies and the error budget before accepting.

---

## 5.4 Deterministic Vandermonde Basis-Lane Probing

Silent bit-rot across multiple corrupted drives can strike **disjoint byte offsets**: drive $`i_1`$ may corrupt only offset `0x0040`, while drive $`i_2`$ corrupts only offset `0x7F10`. Inspecting a single byte lane misses the joint error support.

To combine disjoint-offset syndromes deterministically without RNG dependence, `src/profiles/lrc/lrc_ec.cpp` extracts $`m \le 8`$ linearly independent nonzero syndrome columns $`b_0, \dots, b_{m - 1}`$ across symbol offsets and evaluates linear combinations along the **Vandermonde curve** over the code's field ($`x = 1, 2, \dots, N_{\mathrm{probes}}`$):

```math
v(x) = \sum_{j = 0}^{m - 1} x^j\, b_j.
```

Under the hypothesis that the extracted basis spans the error support and each corrupted coordinate $`u \in E`$ contributes a nonzero polynomial of degree $`\le m - 1`$ to $`v(x)`$, each active coordinate vanishes at most $`m - 1`$ times, so at most $`e(m - 1)`$ evaluation points can cancel any corrupted coordinate. Thus $`N_{\mathrm{probes}} \gt e(m - 1)`$ is a **sufficient** condition guaranteeing at least one cancellation-free probe. Production runs three deterministic upper-bound schedules:

- **Mixed error + erasure regime (projected basis dimension $`m_{\mathrm{proj}} \le 3`$):** $`N_{\mathrm{probes}} = 1`$ for $`m_{\mathrm{proj}} = 1`$, and $`N_{\mathrm{probes}} = 19`$ for $`m_{\mathrm{proj}} \ge 2`$.
- **Singleton inverse-Frobenius locator on `LRC300 (32,4,4)` ($`s = 0`$, $`m \le 4`$):** Across at most `4` active local groups, at most $`4(m - 1)`$ distinct evaluation points can cancel any active group's local syndrome, so the tight schedule $`N_{\mathrm{singleton}}(m) = 4(m - 1) + 1`$ (`1, 5, 9, 13` probes for $`m = 1, 2, 3, 4`$) is necessary and sufficient.
- **General no-erasure regime ($`s = 0`$, $`m \le 8`$):**

```math
N_{\mathrm{probes}}(m) = \begin{cases} 1 & m = 1, \\ 19 & 2 \le m \le 4, \\ 29 & 5 \le m \le 8. \end{cases}
```

> [!IMPORTANT]
> **Qualified scope:** Where $`N_{\mathrm{probes}} \gt e(m - 1)`$ holds under spanning and independence hypotheses, at least one probe retains the full error support. High-rank corner cases where $`e(m - 1) \ge N_{\mathrm{probes}}`$ (e.g., $`e = m = 6 \Rightarrow e(m - 1) = 30 \gt 29`$) fall outside the deterministic non-cancellation guarantee, and mandatory cryptographic VTC digest verification prevents any unverified candidate from committing.

---

## 5.5 Integrity Contracts Across API Modes

Lynx separates integrity enforcement cleanly across its execution contracts (`include/lynx/lynx.h`, `src/api/lynx_api.cpp`):

1. **Full-Stripe Verify-Then-Commit (`lynx_correct_errors` or `lynx_correct_views` with `LYNX_STRIPE_SHA256`):** Executes a six-step commit barrier inside caller scratch memory before mutating caller shard output buffers: (1) validate `auth`, capabilities, dimensions, workspace, and non-overlap; (2) stage survivors and reconstruct candidate errors/erasures; (3) verify unchanged survivors byte-for-byte; (4) replay complete parity equations across all lanes; (5) verify the trusted full-stripe `SHA-256` digest $`H_S`$ unconditionally — **even at zero algebraic syndrome**; (6) commit recovered shards via non-failing memory copies. Any rejection in steps 1–5 aborts before Step 6 with zero mutation of caller shard output buffers:

```math
\Delta_{\text{caller shard bytes}} = 0.
```

2. **Partial repair** with `lynx_repair_from_slices` can require authenticated leaves. Target-only verification checks the staged output. Helper-and-target verification also checks every exact input range before algebraic recovery. Either failure leaves caller output unchanged.
3. **Optional-Digest BDD & Trusted-Input Repair (`LYNX_TRUST_INPUTS` with `exec.auth == NULL`):** When caller infrastructure already guarantees storage integrity (and passes `exec.auth == NULL` in trusted-input repair or unauthenticated BDD), Lynx skips cryptographic hashing and executes pure algebraic recovery. *(If leaf authentication is attached to `exec.auth` alongside trusted-input planning, `lynx_api.cpp` still validates it.)*

---

## 5.6 Per-TU ISA Kernel Isolation (8 Public Backends + Hardware Crypto/PMULL/EOR3 Leaves)

The three tables have **44 live slots** (23 `KernelTable` + 9 `ClayKernelTable` + 12 `ClayR6KernelTable`). SHA-256 dispatches to scalar compression, SIMD multi-buffer kernels, x86 SHA-NI or ARMv8 SHA2 according to CPU and batch size. The eight public backends and optional hardware crypto/PMULL/EOR3 leaves (`X86_SHANI`, `ARM_PMULL`, `ARM_SHA2`, `ARM_SHA3`) compile into isolated per-ISA translation units (`src/kernels/kernels_*.cpp`, `src/profiles/clay/clay_kernels_*.cpp`, `src/profiles/clay_r6/clay_r6_kernels_*.cpp`, `src/integrity/lynx_sha256*.cpp`) with `-fno-exceptions -fno-rtti -fno-lto`, audited by `tests/audit_isa.py` for `0` x86 `%zmm` and ARM64 Q-register spills in hot loops, `0` `.text` COMDAT leaks, exact `40/40 @@LYNX_2.0` ABI exports, and strict baseline `ARMv8.0-A` NEON ISA isolation:

| Backend | Vector Width | Primary $`\mathbb{F}_{2^8}`$ (`0x11D`) & $`\mathbb{F}_{2^{16}}`$ Primitive |
| :--- | :---: | :--- |
| `AVX512_GFNI` | 512-bit (64 B) | `VGF2P8AFFINEQB` direct `0x11D` planar constant-multiply matrices (`kGf8Tables.mul_mat_11d`) |
| `AVX512` | 512-bit (64 B) | 4-bit split-nibble `VPSHUFB` (512-bit) |
| `AVX2_GFNI` | 256-bit (32 B) | `VGF2P8AFFINEQB` direct `0x11D` planar constant-multiply matrices (256-bit) |
| `AVX2` | 256-bit (32 B) | 4-bit split-nibble `VPSHUFB` (256-bit) |
| `SSSE3` | 128-bit (16 B) | 4-bit split-nibble `PSHUFB` (128-bit) |
| `NEON` (Baseline `ARMv8.0-A`) | 128-bit (16 B) | 4-bit split-nibble `vqtbl1q_u8` + `veorq_u8` (`0` SVE / Crypto `pmull.1q` / `eor3`; optional `ARM_PMULL` `vmull_p64` leaf) |
| `WASM_SIMD128` | 128-bit (16 B) | 4-bit split-nibble `wasm_i8x16_swizzle` + 4-lane `v128.bitselect` SHA-256 |
| `Scalar` | 64-bit (8 B) | Portable table / word-sliced fallback |

---

## 5.7 Primary References

- <a id="ref-dimakis2010"></a>**[Dimakis et al., 2010]** A. G. Dimakis, P. B. Godfrey, Y. Wu, M. J. Wainwright, and K. Ramchandran, *"Network Coding for Distributed Storage Systems,"* IEEE Trans. Inf. Theory, 56(9):4539–4551, 2010.
- <a id="ref-clay2018"></a>**[Vajha et al., FAST '18]** M. Vajha, V. Ramkumar, B. Puranik, G. Kini, E. Lobo, B. Sasidharan, P. V. Kumar, A. Barg, M. Ye, S. Narayanamurthy, S. Hussain, and S. Nandi, *"Clay Codes: Moulding MDS Codes to Yield an MSR Code,"* USENIX FAST '18, 2018.
- <a id="ref-yebarg2017"></a>**[Ye & Barg, 2017]** M. Ye and A. Barg, *"Explicit Constructions of High-Rate MDS Array Codes with Optimal Repair Bandwidth,"* IEEE Trans. Inf. Theory, 63(4):2001–2014, 2017.
- <a id="ref-azurelrc2012"></a>**[Huang et al., ATC '12]** C. Huang, H. Simitci, Y. Xu, A. Ogus, B. Calder, P. Gopalan, J. Li, and S. Yekhanin, *"Erasure Coding in Windows Azure Storage,"* USENIX ATC '12, 2012.
- <a id="ref-gopalan2012"></a>**[Gopalan et al., 2012]** P. Gopalan, C. Huang, H. Simitci, and S. Yekhanin, *"On the Locality of Codeword Symbols,"* IEEE Trans. Inf. Theory, 58(11):6925–6934, 2012.
- <a id="ref-blaum2013"></a>**[Blaum et al., 2013]** M. Blaum, J. L. Hafner, and S. Hetzler, *"Partial-MDS Codes and Their Application to RAID Type of Architectures,"* IEEE Trans. Inf. Theory, 59(7):4510–4519, 2013.
- <a id="ref-tamobarg2014"></a>**[Tamo & Barg, 2014]** I. Tamo and A. Barg, *"A Family of Optimal Locally Recoverable Codes,"* IEEE Trans. Inf. Theory, 60(8):4661–4676, 2014.
- <a id="ref-mpk2019"></a>**[Martínez-Peñas & Kschischang, 2019]** U. Martínez-Peñas and F. R. Kschischang, *"Universal and Dynamic Locally Repairable Codes with Maximal Recoverability via Sum-Rank Codes,"* IEEE Trans. Inf. Theory, 65(12):7790–7805, 2019.
- <a id="ref-fips180"></a>**[NIST FIPS 180-4]** National Institute of Standards and Technology, *"Secure Hash Standard (SHS),"* FIPS PUB 180-4, 2015.
- <a id="ref-lynx-lean"></a>**[Lynx Lean 4 Formalization]** `proofs/transposed_parity_mds/` — 26 machine-checked Lean `v4.35.0-rc2` + Mathlib theorems certifying Transposed-Parity MDS array codes (`Flat-T16`, `Flat-T8`, `Rack-T8`, 5-moment corrupt-disk localization), $`\mathbb{F}_{2^8}`$ MR-LRC mother curves (`Profiles 311 & 312`), and physical storage layout bounds (`CIRCULAR_INTERLEAVED`, `Flat-T16` $`\mathbb{F}_{16}`$ slot rotation, and `64`-plane Clay `5`-extent lower bound).
