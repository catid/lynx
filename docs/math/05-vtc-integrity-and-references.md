# Chapter 5: Verify-Then-Commit Integrity, 7-ISA Backends & References

> **Navigation:** [5-Min Overview](../../math.md) · [Chapter Index](../../math_details.md) · [Prev: Ch. 4](04-lrc-sumrank-and-cauchy.md)

> [!NOTE]
> **What you'll learn in this chapter:** How Lynx binds algebraic decoding to domain-separated `SHA-256` commitments (`"LYNX-STRIPE-V1\0"` and `"LYNX-LEAF-V1\0"`), pre-read vs. post-read authentication validation, bounded-distance and `LYNX_EC_AUTH_PMDS` capability boundaries, deterministic Vandermonde basis-lane probing, Verify-Then-Commit (VTC) contracts across API modes, all 7 per-TU ISA backends, and primary references.

---

## 5.1 Domain-Separated `SHA-256` Commitments

Every persistent stripe descriptor (`lynx_wire_descriptor_t`, 64 bytes) hashes via `SHA-256` ([NIST FIPS 180-4](05-vtc-integrity-and-references.md#ref-fips180)) to a 32-byte wire digest $`W_{32}`$. Lynx defines two explicit, NUL-terminated domain-separated `SHA-256` preimages (`include/lynx/lynx.h`, `src/integrity/lynx_sha256.cpp`, max preimage length $`2^{61} - 1`$ bytes):

- **Full-stripe commitment (`15`-byte domain prefix `"LYNX-STRIPE-V1\0"`):**

```math
H_S = \operatorname{SHA256}\!\big( \texttt{"LYNX-STRIPE-V1}\backslash\texttt{0"} \;\Vert\; W_{32} \;\Vert\; \operatorname{LE64}(\mathrm{stripeId}) \;\Vert\; \operatorname{LE64}(\mathrm{generation}) \;\Vert\; D_0 \;\Vert\; \cdots \;\Vert\; D_{k - 1} \big).
```

  Only the $`k`$ systematic data shards enter $`H_S`$; in full-stripe `lynx_correct` VTC, parity shards are verified by replaying the algebraic parity equations over all lanes before acceptance. (An unkeyed `SHA-256` digest provides integrity verification when the caller stores and authenticates the expected digest and generation metadata externally; it is not a cryptographic signature.)

- **Stored-leaf commitment (`13`-byte domain prefix `"LYNX-LEAF-V1\0"`):**

```math
H_L = \operatorname{SHA256}\!\big( \texttt{"LYNX-LEAF-V1}\backslash\texttt{0"} \;\Vert\; W_{32} \;\Vert\; \operatorname{LE64}(\mathrm{stripeId}) \;\Vert\; \operatorname{LE64}(\mathrm{leafGeneration}) \;\Vert\; \operatorname{LE32}(\mathrm{node}) \;\Vert\; \operatorname{LE64}(\mathrm{offset}) \;\Vert\; \operatorname{LE64}(\mathrm{length}) \;\Vert\; \mathrm{storedBytes} \big).
```

---

## 5.2 Authentication Before Payload Access & Post-Read Verification

`src/integrity/lynx_sha256.cpp` (`validate_ec_auth_preread`) and `src/api/lynx_api.cpp` enforce authentication checks in two distinct phases:

### Phase 1 — Pre-Read Validation (Before Touching Payload Bytes)

| Mode & Condition | Returned Error Code |
| :--- | :--- |
| `LYNX_EC_AUTH_PMDS` / `LYNX_EC_AUTH_MK`: missing `auth` or `scheme != LYNX_STRIPE_SHA256` | `LYNX_AUTH_REQUIRED` |
| `LYNX_EC_BOUNDED_DISTANCE` (`BDD`): `auth == NULL` | `LYNX_SUCCESS` *(unauthenticated BDD allowed)* |
| `LYNX_EC_BOUNDED_DISTANCE` (`BDD`): `auth != NULL` with `scheme != LYNX_STRIPE_SHA256` | `LYNX_INVALID_ARGUMENT` |
| Any mode: incorrect `auth->struct_size` | `LYNX_ABI_MISMATCH` |
| Any full-stripe EC mode: nonempty leaf descriptors (`leaves != NULL` or `leaf_count != 0`) | `LYNX_INVALID_ARGUMENT` |
| Profile lacks requested capability (e.g., `LYNX_EC_AUTH_MK`, non-`LRC300` `AUTH_PMDS`, or `Profile 230` with `max_errors > 0`) | `LYNX_UNSUPPORTED` |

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
- **Authenticated PMDS (`LYNX_EC_AUTH_PMDS`, advertised strictly on `LRC300`):** For unknown error set $`E`$ and known erasure set $`S`$, candidate acceptance enforces the excess-erasure budget

```math
\Delta(E \cup S) \le h - 1, \qquad \Delta(I) = \lvert I \cap P \rvert + \sum_{g = 0}^{\ell - 1} \max\!\big(0,\, \lvert I \cap H_g \rvert - 1\big),
```

  together with pure-erasure recovery up to $`\Delta(S) \le h`$ and an authenticated pure-global-error path when $`S = \varnothing`$ and systematic data are intact (`src/profiles/lrc/lrc_ec.cpp`).
- **Explicit Locator & Profile Boundaries:**
  - `LRC300` guarantees unconditional MR *erasure* recovery for all $`\Delta(S) \le h`$, while authenticated silent-error healing additionally depends on locator coverage: generalized multi-column syndrome localization (MK) handles full-rank error rows across up to 8 independent syndrome columns, whereas low-weight support search ($`w \le 3`$) and projected syndrome matching plus the `(32,4,4)` inverse-Frobenius locator cover additional rank-deficient cases. Rank-deficient 4-error patterns outside specialized locators (e.g., identical-value rank-1 corruption on `{0, 1, 2, 8}` in `(16,2,4)` with $`\Delta = 2 \le 3`$) fail safely without committing wrong data (`LYNX_UNCORRECTABLE` / `LYNX_INTEGRITY_FAILURE`).
  - `Flat-T16` (`Profile 230`) rejects `ec->max_errors > 0` (`LYNX_UNSUPPORTED`), providing erasure recovery and integrity verification rather than silent-error location/correction. Public `LYNX_EC_AUTH_MK` is currently unsupported.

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

Lynx separates integrity enforcement cleanly across its three execution contracts (`include/lynx/lynx.h`, `src/api/lynx_api.cpp`):

1. **Full-Stripe Verify-Then-Commit (`lynx_correct` with `LYNX_STRIPE_SHA256`):** Executes a six-step commit barrier inside caller scratch memory before mutating caller shard output buffers: (1) validate `auth`, capabilities, dimensions, workspace, and non-overlap; (2) stage survivors and reconstruct candidate errors/erasures; (3) verify unchanged survivors byte-for-byte; (4) replay complete parity equations across all lanes; (5) verify the trusted full-stripe `SHA-256` digest $`H_S`$ unconditionally — **even at zero algebraic syndrome**; (6) commit recovered shards via non-failing memory copies. Any rejection in steps 1–5 aborts before Step 6 with zero mutation of caller shard output buffers:

```math
\Delta_{\text{caller shard bytes}} = 0.
```

2. **Target-Leaf Authentication on Partial Repair (`lynx_repair_from_slices` with `LYNX_REQUIRE_LEAVES` + `LYNX_LEAF_SHA256`):** Because partial sub-shard repair intentionally reads only a subset of helper slices rather than the full stripe, it authenticates the reconstructed target leaves against caller-supplied `LYNX-LEAF-V1\0` digests before committing caller shard output buffers ($`\Delta_{\text{caller shard bytes}} = 0`$ on leaf mismatch).
3. **Optional-Digest BDD & Trusted-Input Repair (`LYNX_TRUST_INPUTS` with `exec.auth == NULL`):** When caller infrastructure already guarantees storage integrity (and passes `exec.auth == NULL` in trusted-input repair or unauthenticated BDD), Lynx skips cryptographic hashing and executes pure algebraic recovery. *(If leaf authentication is attached to `exec.auth` alongside trusted-input planning, `lynx_api.cpp` still validates it.)*

---

## 5.6 Per-TU ISA Kernel Isolation (7 Core Backends + Hardware Crypto/EOR3 Leaves)

All `23` `KernelTable` slots, `9` `ClayKernelTable` slots, `12` `ClayR6KernelTable` slots, and optional hardware crypto/EOR3 leaves (`X86_SHANI`, `ARM_SHA2`, `ARM_SHA3`) compile into isolated per-ISA translation units (`src/kernels/kernels_*.cpp`, `src/profiles/clay/clay_kernels_*.cpp`, `src/profiles/clay_r6/clay_r6_kernels_*.cpp`, `src/integrity/lynx_sha256*.cpp`) with `-fno-exceptions -fno-rtti -fno-lto`, audited by `tests/audit_isa.py` for `0` x86 `%zmm` and ARM64 Q-register spills in hot loops, `0` `.text` COMDAT leaks, exact `47/47 @@LYNX_1.0` ABI exports, and strict baseline `ARMv8.0-A` NEON ISA isolation:

| Backend | Vector Width | Primary $`\mathbb{F}_{2^8}`$ (`0x11D`) & $`\mathbb{F}_{2^{16}}`$ Primitive |
| :--- | :---: | :--- |
| `AVX512_GFNI` | 512-bit (64 B) | `VGF2P8AFFINEQB` direct `0x11D` planar constant-multiply matrices (`kGf8Tables.mul_mat_11d`) |
| `AVX512` | 512-bit (64 B) | 4-bit split-nibble `VPSHUFB` (512-bit) |
| `AVX2_GFNI` | 256-bit (32 B) | `VGF2P8AFFINEQB` direct `0x11D` planar constant-multiply matrices (256-bit) |
| `AVX2` | 256-bit (32 B) | 4-bit split-nibble `VPSHUFB` (256-bit) |
| `SSSE3` | 128-bit (16 B) | 4-bit split-nibble `PSHUFB` (128-bit) |
| `NEON` (Baseline `ARMv8.0-A`) | 128-bit (16 B) | 4-bit split-nibble `vqtbl1q_u8` + `veorq_u8` (`0` SVE / Crypto `pmull.1q` / `eor3`) |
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
- <a id="ref-lynx-lean"></a>**[Lynx Lean 4 Formalization]** `proofs/transposed_parity_mds/` — 19 machine-checked Lean `v4.35.0-rc2` + Mathlib theorems certifying Transposed-Parity MDS array codes (`Flat-T16`, `Flat-T8`, `Rack-T8`, 5-moment corrupt-disk localization, and existential symbolic `64+16` witnesses).
