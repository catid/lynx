# Chapter 5: Verify-Then-Commit Integrity & Primary References

[← Ch. 4: LRC Family](04-lrc-sumrank-frob-and-transpose.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md)

> [!NOTE]
> **What you'll learn in this chapter:** How Lynx binds algebraic decoding to domain-separated SHA-256 commitments (`"LYNX-STRIPE-V1\0"` and `"LYNX-LEAF-V1\0"`), the exact bounded-distance and `AUTH_PMDS` error/erasure budgets (including capability boundaries), why deterministic Vandermonde basis-lane probing eliminates disjoint-offset corruption blind spots within qualified locator regimes, and how Verify-Then-Commit (VTC) atomicity guarantees zero mutated caller shard bytes on rejection.

---

## 5.1 Domain-Separated SHA-256 Commitments

Every persistent stripe descriptor (`lynx_wire_descriptor_t`, 64 bytes) hashes via SHA-256 to a 32-byte wire digest $`W_{32}`$. Lynx defines two explicit, NUL-terminated domain-separated SHA-256 preimages (`include/lynx/lynx.h`, `src/integrity/lynx_sha256.cpp`, max preimage length $`2^{61} - 1`$ bytes):

- **Full-stripe commitment (`15`-byte domain prefix `"LYNX-STRIPE-V1\0"`):**

```math
H_S = \operatorname{SHA256}\!\big( \text{\texttt{"LYNX-STRIPE-V1\textbackslash 0"}} \;\Vert\; W_{32} \;\Vert\; \operatorname{LE64}(\mathrm{stripeId}) \;\Vert\; \operatorname{LE64}(\mathrm{generation}) \;\Vert\; D_0 \;\Vert\; \cdots \;\Vert\; D_{k - 1} \big).
```

  Only the $`k`$ systematic data shards enter $`H_S`$; parity shards are independently verified by replaying the full algebraic parity equations over all lanes before acceptance.
- **Stored-leaf commitment (`13`-byte domain prefix `"LYNX-LEAF-V1\0"`):**

```math
H_L = \operatorname{SHA256}\!\big( \text{\texttt{"LYNX-LEAF-V1\textbackslash 0"}} \;\Vert\; W_{32} \;\Vert\; \operatorname{LE64}(\mathrm{stripeId}) \;\Vert\; \operatorname{LE64}(\mathrm{leafGeneration}) \;\Vert\; \operatorname{LE32}(\mathrm{node}) \;\Vert\; \operatorname{LE64}(\mathrm{offset}) \;\Vert\; \operatorname{LE64}(\mathrm{length}) \;\Vert\; \mathrm{storedBytes} \big).
```

---

## 5.2 Pre-Read Authentication Gate

Authenticated recovery modes (`src/api/lynx_api.cpp`) validate the caller's trusted `LYNX_STRIPE_SHA256` commitment **before** touching payload bytes or running algebraic solvers:

| Validation Failure Condition | Returned Error Code |
| :--- | :--- |
| Missing authentication record or wrong scheme | `LYNX_AUTH_REQUIRED` |
| Incorrect authentication structure byte size | `LYNX_ABI_MISMATCH` |
| Nonempty leaf descriptors passed to stripe authentication | `LYNX_INVALID_ARGUMENT` |
| Profile does not advertise the requested authenticated mode | `LYNX_UNSUPPORTED` |
| Recomputed stripe digest fails constant-time comparison | `LYNX_INTEGRITY_FAILURE` |

---

## 5.3 Error & Erasure Budgets and Capability Boundaries

Let $`e`$ be the count of unknown corrupted nodes, $`s`$ the count of known erasures, and $`d`$ the minimum Hamming distance of the code.

### Bounded-Distance Decoding (BDD) vs. Authenticated PMDS (`AUTH_PMDS`)

- **Unconditional bounded-distance uniqueness:**

```math
2 e + s \le d - 1.
```

  Within this Hamming radius, at most one codeword matches all uncorrupted surviving nodes.
- **Authenticated PMDS budget (`src/profiles/lrc/lrc_ec.cpp`):** For an $`(k, \ell, h)`$ MR/PMDS LRC with unknown error set $`E`$ and known erasure set $`S`$,

```math
\Delta(E \cup S) \le h - 1,
```

  where $`\Delta(I) = \lvert I \cap P \rvert + \sum_g \max(0, \lvert I \cap G_g \rvert - 1)`$. The scalar LRC engine also handles pure erasures up to $`\Delta(S) \le h`$ and an authenticated pure-global-error case with $`S = \varnothing`$ and intact systematic data.

### Explicit Solver & Profile Boundaries

- **MITM vs. Generalized MK:** Meet-in-the-middle (MITM) search handles low-degree error localization without requiring full error-row rank; generalized multi-column syndrome locators (MK) require full error-row rank $`e`$.
- **Advertised `AUTH_PMDS` support:** Currently advertised **only for Profiles `300` and `305`**.
- **Experimental / Unsupported Modes:** `P308` authenticated 3-error probing remains experimental; public `AUTH_MK` is currently unsupported (its specified future budget is $`e + s \le r - 1`$); `Flat T16` (`230`) does not advertise general 8-error BDD.

---

## 5.4 Deterministic Vandermonde Basis-Lane Probing

Silent bit-rot across multiple corrupted drives can strike **disjoint byte offsets**: drive $`i_1`$ may flip a byte only at offset `0x0040`, while drive $`i_2`$ flips a byte only at offset `0x7F10`. Inspecting a single byte lane sees at most one error and misses the joint error support!

To defeat disjoint-offset cancellation deterministically without RNG dependence, Lynx extracts $`m \le 8`$ linearly independent nonzero syndrome columns $`b_0, \dots, b_{m - 1}`$ across symbol offsets and evaluates linear combinations along the **Vandermonde curve** over the code's field:

```math
v(x) = \sum_{j = 0}^{m - 1} x^j\, b_j.
```

For each corrupted coordinate $`u \in E`$, its contribution to $`v(x)`$ is a nonzero polynomial of degree $`\le m - 1`$ (under the support and independence hypotheses), which has at most $`m - 1`$ roots in the field. Consequently, across $`e`$ active error coordinates, at most $`e(m - 1)`$ evaluation points $`x`$ can cancel **any** corrupted coordinate. Testing more than $`e(m - 1)`$ distinct evaluation points guarantees at least one probe $`x^*`$ in which **every** corrupted coordinate is simultaneously nonzero!

Capping the extracted basis dimension at $`m \le 8`$, Lynx evaluates:

```math
N_{\mathrm{probes}}(m) = \begin{cases} 1 & m = 1, \\ 19 & 2 \le m \le 4, \\ 29 & 5 \le m \le 8. \end{cases}
```

> [!IMPORTANT]
> **Qualified scope of the blind-spot guarantee:** Deterministic Vandermonde probing eliminates disjoint-offset corruption blind spots **within the qualified locator regimes** (bounded $`e`$, extracted basis dimension $`m`$, and rank/support hypotheses of each solver). Claiming an unrestricted zero-blind-spot guarantee for arbitrary corruption counts or out-of-budget adversaries would exceed the supported mathematics — which is precisely why cryptographic VTC verification is mandatory even after probing succeeds.

---

## 5.5 Verify-Then-Commit (VTC) Atomicity

Every authenticated decode or repair executes a strict six-step commit barrier inside caller-supplied scratch memory before mutating caller output shards:

1. **Validate** authentication record, profile capability, dimensions, workspace size, and buffer non-overlap.
2. **Stage** surviving shards into scratch and reconstruct candidate errors and erasures via the active locator.
3. **Verify unchanged survivors** byte-for-byte against staged inputs.
4. **Replay complete parity equations** across every byte lane of the candidate stripe.
5. **Verify the trusted full-stripe SHA-256 digest** $`H_S`$ — unconditionally, **even when the algebraic syndrome is identically zero** (stopping silent codeword-to-codeword forgery).
6. **Commit** the selected recovered shards to caller output buffers using non-failing memory copies.

Whenever any step 1–5 rejects a forged digest, stale generation, or out-of-radius Byzantine corruption, execution aborts prior to Step 6 with exact zero-mutation atomicity on caller shards:

```math
\Delta_{\text{caller shard bytes}} = 0.
```

*(Scratch workspace buffers and explicitly requested diagnostic status fields are outside the caller shard output buffers.)*

---

## 5.6 Primary References

- <a id="ref-dimakis2010"></a>**[Dimakis et al., 2010]** A. G. Dimakis, P. B. Godfrey, Y. Wu, M. J. Wainwright, and K. Ramchandran, *"Network Coding for Distributed Storage Systems,"* IEEE Trans. Inf. Theory, 56(9):4539–4551, 2010. (Classical MSR cut-set bound $`B_{\min} = \frac{d S}{d - k + 1}`$.)
- <a id="ref-clay2018"></a>**[Vajha et al., FAST '18]** M. Vajha, V. Ramkumar, B. Puranik, G. Kini, E. Lobo, B. Sasidharan, P. V. Kumar, A. Barg, M. Ye, S. Narayanamurthy, S. Hussain, and S. Nandi, *"Clay Codes: Moulding MDS Codes to Yield an MSR Code,"* USENIX FAST '18. (Coupled-layer pairwise transformation underlying Ch. 2.)
- <a id="ref-yebarg2017"></a>**[Ye & Barg, 2017]** M. Ye and A. Barg, *"Explicit Constructions of High-Rate MDS Array Codes with Optimal Repair Bandwidth,"* IEEE Trans. Inf. Theory, 63(4):2001–2014, 2017. (High-rate MDS array constructions motivating wide-stripe array codes in Ch. 3.)
- <a id="ref-gopalan2012"></a>**[Gopalan et al., 2012]** P. Gopalan, C. Huang, H. Simitci, and S. Yekhanin, *"On the Locality of Codeword Symbols,"* IEEE Trans. Inf. Theory, 58(11):6925–6934, 2012. (LRC minimum-distance Singleton-type bound $`d \le h + 2`$.)
- <a id="ref-blaum2013"></a>**[Blaum et al., 2013]** M. Blaum, J. L. Hafner, and S. Hetzler, *"Partial-MDS Codes and Their Application to RAID Type of Architectures,"* IEEE Trans. Inf. Theory, 59(7):4510–4519, 2013. (PMDS / Maximal Recoverability criterion $`\Delta(I) \le h`$.)
- <a id="ref-mpk2019"></a>**[Martínez-Peñas & Kschischang, 2019]** U. Martínez-Peñas and F. R. Kschischang, *"Universal and Dynamic Locally Repairable Codes with Maximal Recoverability via Sum-Rank Codes,"* IEEE Trans. Inf. Theory, 65(12):7790–7805, 2019. (Moore-matrix Sum-Rank MR-LRC construction in Profile `300`.)
- <a id="ref-ggy2020"></a>**[Gopi, Guruswami & Yekhanin, 2020]** S. Gopi, V. Guruswami, and S. Yekhanin, *"Maximally Recoverable LRCs: A Field Size Lower Bound and Constructions for Few Heavy Parities,"* IEEE Trans. Inf. Theory, 66(10):6066–6083, 2020. (Small-field $`h \in \{3, 4\}`$ MR-LRC constructions informing Ch. 4.)
- <a id="ref-fips180"></a>**[NIST FIPS 180-4]** National Institute of Standards and Technology, *"Secure Hash Standard (SHS),"* FIPS PUB 180-4, 2015. (SHA-256 underlying domain-separated VTC commitments.)
- <a id="ref-lynx-lean"></a>**[Lynx Palomar Lean 4 Suite]** [`proofs/transposed_parity_mds/`](../../proofs/transposed_parity_mds/README.md) — 19 machine-checked Lean `v4.35.0-rc2` + Mathlib theorems certifying Transposed-Parity MDS array codes (`Flat T16`, `Flat T8`, `Rack T8`, 5-moment corrupt-disk localization, and symbolic `64+16` non-vacuity).

---

[← Ch. 4: LRC Family](04-lrc-sumrank-frob-and-transpose.md) · [**Chapter Index**](../../math_details.md) · [5-Min Overview](../../math.md)
