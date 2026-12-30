# 5. When is it safe to write the recovered bytes?

[Chapter index](../../math_details.md) · [Previous — Local codes](04-lrc-sumrank-and-cauchy.md) · [Next — Six parities](06-clay-r6-exact-mds.md)

Two shards begin with `01` and `02`, so their local parity starts with `03`. The first shard disappears and the second silently changes to `06`. An ordinary XOR repair returns `03 ⊕ 06 = 05`.

The answer fits the local equation. **It is the wrong byte.** A trusted digest of the target would stop the write. A trusted digest of the helper could stop the read from entering the decoder at all.

[Trust](#what-evidence-do-i-need) · [Digest format](#which-bytes-do-i-hash) · [Schedules](#what-changes-when-i-rebind-io) · [Correction](#how-many-bad-nodes-can-lynx-correct) · [Locators](#why-can-the-same-four-nodes-give-different-results) · [References](#references)

## What evidence do I need?

Keep the expected digests, stripe identity and generation in metadata that your service protects. A SHA-256 digest lets Lynx compare bytes to a trusted value. The caller supplies that trust and decides which generation is current.

| Operation | Scheme | Supply |
| --- | --- | --- |
| Encode, verify, locate or correct | `LYNX_STRIPE_SHA256` | One `expected_digest` for the data, no leaves |
| Partial repair with trusted helpers | `LYNX_LEAF_SHA256` | One leaf for each entry of `outputs` |
| Partial repair with checked helpers | `LYNX_HELPER_AND_TARGET_SHA256` | One leaf per `exact` input followed by one per `outputs` entry |

Both leaf schemes satisfy `LYNX_REQUIRE_LEAVES`. To check every input, explicitly use the last scheme. A schedule planned with `LYNX_TRUST_INPUTS` still checks the leaves if you attach them to `exec.auth`.

Use the order of each schedule array. A helper leaf covers the exact **stored range**, even if several disk requests supply its pieces. Extra bytes from sector rounding or from joining reads across a gap are outside the leaf.

For authenticated encoding, Lynx checks the data digest before writing parity. For full correction Lynx stages the changed nodes, checks the reconstructed stripe against the parity equations and checks the data digest when provided, even if all syndromes are zero. For authenticated repair it verifies the requested helpers before decoding and every staged target before copying results.

A failed check leaves caller destinations unchanged. A successful memory copy still needs your storage service's write and metadata commit protocol.

## Which bytes do I hash?

**Migrating from 1.x** requires recomputing full-stripe digests with `lynx_digest` from trusted data for the same stripe ID and generation. Both the intermediate shard hashes and the final stripe hash use v2 domains. The 64-byte wire descriptor and range leaves remain v1.

Use `lynx_digest` with `LYNX_EXACT_SLOTS`, assembling the same logical buffers even if the inputs are segmented. For the whole stripe, pass the $`k`$ data shards in logical order and a null `leaf`. For one leaf, pass one range with role `LYNX_STORED` and just its bytes.

For interoperability let $`H`$ be [SHA-256](https://csrc.nist.gov/pubs/fips/180-4/upd1/final), $`W=H(\mathrm{wire})`$ the 32-byte digest of the 64 descriptor bytes, and $`\Vert`$ concatenation. Integers are unsigned and little-endian. Append **one zero byte** to each ASCII domain below.

| Symbol | Literal domain | Size including zero |
| --- | --- | ---: |
| $`D`$ | `LYNX-SHARD-V2` | 14 B |
| $`T`$ | `LYNX-STRIPE-V2` | 15 B |
| $`L`$ | `LYNX-LEAF-V1` | 13 B |

For stripe ID $`s`$ and generation $`g`$, the [hash implementation](../../src/integrity/lynx_sha256.cpp) uses

```math
\begin{aligned}
M(g)&=W\Vert\mathrm{LE64}(s)\Vert\mathrm{LE64}(g),\\
h_i&=H(D\Vert M(g)\Vert\mathrm{LE32}(i)\Vert X_i),\\
H_{\rm stripe}&=H(T\Vert M(g)\Vert h_0\Vert\cdots\Vert h_{k-1}).
\end{aligned}
```

Each complete data shard $`X_i`$ follows a 66-byte header. The final hash takes $`63+32k`$ bytes, including the raw 32 bytes of each intermediate digest. The code equations check parity separately.

The 81-byte leaf header includes the leaf's **own** generation $`g_L`$. An unchanged range can have $`g_L\lt g`$ if your metadata still vouches for that leaf. A later generation fails verification.

```math
\begin{aligned}
A&=L\Vert M(g_L)\Vert\mathrm{LE32}(\mathrm{node}),\\
B&=\mathrm{LE64}(\mathrm{off})\Vert\mathrm{LE64}(\mathrm{len}),\\
H_{\rm leaf}&=H(A\Vert B\Vert\mathrm{bytes}).
\end{aligned}
```

<details>
<summary>Check your implementation against a short stripe</summary>

Use `lynx_lrc(311, 4, 2, 3, 64)` with the default linear layout and stripe ID 7. As in the [worked example](../../codec_details.md#1-rebuild-a-shard-by-hand), the four 64-byte data shards begin with `01`, `02`, `04` and `08` respectively. All remaining bytes are zero.

Hash the stripe at generation 3. Separately hash bytes 0–63 of stored node 0 at leaf generation 2. In order, the hex lines below are `wire_hash`, the stripe digest and the leaf digest.

```text
30a79e53619f777d8c36dcda99ba6467a1d2eab1757def9f8a1073d6e274a9d3
4e708fdc29588156282d2fce26edd89909a8c1d37c1b6779188f38a627fa76d2
1214c9b6f37043196c3467965c68ab17f26ebff3a338263a1eaa544fed441ae4
```

</details>

## What changes when I rebind I/O?

Moving a helper to a new device need not change which logical bytes the decoder uses. `lynx_rebind_io` keeps the recipe and binds it to the new storage map. Two hashes in [the scheduling code](../../src/api/lynx_api.cpp) let the caller distinguish these cases.

- `recipe_hash` identifies the repair calculation and logical ranges. It includes the planner's internal ordered list of nodes to decode. Keep the value Lynx returns. The public masks alone cannot tell you the decode order.
- You can recompute `binding_hash` from the returned `recipe_hash`, regions, sources and piece map. With `LYNX_SOURCE_SLOTS`, pass the binding hash saved at submission. A mismatch returns `LYNX_STALE`. Use a null binding with `LYNX_EXACT_SLOTS`.

These hashes describe the schedule. Use the digest schemes above to verify payload bytes.

<details>
<summary>What does Lynx hash, and how can I recompute the binding?</summary>

Both are SHA-256 over the following fields in order. Include the trailing zero in each domain and serialize unsigned integers little-endian.

1. Lynx starts the recipe with `LYNX-RECIPE-V2` and `wire_hash`. The next six 32-bit fields are operation, resolved method, requested method, objective, trust and `max_helpers`. Before hashing, the planner resolves objective 0 to `LYNX_MIN_BYTES` (4) and trust 0 to `LYNX_TRUST_INPUTS` (1).
2. For word indices 0 through 3, Lynx appends the 64-bit unavailable, wanted and slow words for that index. The planner's internal decode list follows as a 32-bit count and that many 32-bit node IDs in order.
3. Lynx appends the exact ranges and then the outputs, each array prefixed by its own 64-bit count. Each range contains 32-bit node and role followed by 64-bit offset and length.

To recompute the binding, start a separate hash with `LYNX-BINDING-V1` and the 32 raw bytes of the returned `recipe_hash`. Append regions, sources and map entries in that order, each array prefixed by its 64-bit count. Use [C declaration order](../../include/lynx/lynx.h) and field widths for the 64-, 32- and 32-byte records.

</details>

## How many bad nodes can Lynx correct?

A node whose location you already know is an **erasure**. A wrong value at an unknown node is an **error**. Count the number $`s`$ of known erasures and $`e`$ of other bad nodes, regardless of how many bytes are wrong on each.

With `LYNX_EC_BOUNDED_DISTANCE`, two possible original stripes could disagree at most on the $`s`$ missing nodes and two sets of $`e`$ bad nodes. They must be identical if $`2e+s\lt d_{\min}`$. The locator also has to support that case.

| Profile | Erasures alone | Supported with unknown errors |
| --- | --- | --- |
| `101` | $`s\le4`$ | $`2e+s\le4`$ |
| `105`, `106` | $`s\le6`$ | $`2e+s\le6`$ |
| `230` | $`s\le16`$ | One error with no erasures |
| `300`, `311`, `312` | [Excess](04-lrc-sumrank-and-cauchy.md#why-count-one-free-loss-per-group) $`\Delta\le r`$ | $`2e+s\le r+1`$ |

Set `error_budget = 0` for erasures alone. A positive budget caps the number of unknown errors the decoder may accept.

`LYNX_EC_MAX_RADIUS` requests the supported bounded-distance radius. On `230` any positive budget together with erasures returns `LYNX_UNSUPPORTED`.

A stripe digest is optional for bounded-distance decoding. Beyond the radius, algebra alone can select a different valid stripe. If you supply a trusted digest, Lynx checks it even for a stripe that already satisfies all the equations.

### How do the six-parity and wide locators work?

For three unknown errors on `105` or `106`, there can be no erasures. The [six-parity decoder](../../src/profiles/clay_r6/clay_r6_engine.cpp) uses ten six-node sets and their 30 cyclic translations. Together the 300 sets contain every triple on 30 nodes.

For a shorter stripe intersect each set with the real nodes, skip sets with fewer than three members and fill the rest back to six distinct nodes. A trial containing the true triple leaves a clean set of $`k`$ nodes. Check the reconstructed stripe and count its disagreements with the inputs before accepting.

For `230`, [t16_locate_one](../../src/profiles/cyclic/cyclic_simd_t16.cpp) takes a nonzero syndrome at one symbol position. Test each possible failed internal column $`c`$ against the [transposed checks](03-wide-stripe-flat-t16-and-lean4.md) with error vector $`x`$.

```math
S_{p,t}=V_{p,c}x_t+[t=c\bmod16]\gamma x_p .
```

The group column gives the candidate vector. The other columns test it. Repairing that node and verifying the complete stripe checks offsets that the first syndrome never saw.

### Can a trusted digest help a local code go further?

For `300`, `311` and `312`, `LYNX_EC_AUTH_PMDS` uses a trusted stripe digest to decide among candidate reconstructions. Let $`S`$ be the erased set and $`E`$ the proposed additional error locations. The [candidate checks](../../src/profiles/lrc/lrc_ec.cpp) distinguish three cases.

| Candidate | Required budget |
| --- | --- |
| Known erasures alone | $`\Delta(S)\le r`$ |
| No erasures, errors only on globals | Up to $`r`$ globals |
| Other candidates with unknown errors | $`\Delta(E\cup S)\le r-1`$ |

The error count still has to fit `error_budget`. Passing the excess check makes a candidate eligible. **The locator must first find it.** Only the erasure guarantee covers every pattern within its excess budget.

## Why can the same four nodes give different results?

Use profile `300` at `(16,2,4)`, 128 bytes per shard, no erasures, a trusted stripe digest and an error budget of four in authenticated PMDS mode. Change nodes 0, 1, 2 and 8 by XORing one byte on each with `01`. The excess is two either way.

| Byte offsets on the four nodes | Independent syndrome columns | Result |
| --- | ---: | --- |
| 0, 2, 4, 6 | 4 | All four repaired |
| 0, 0, 0, 0 | 1 | `LYNX_UNCORRECTABLE`, buffers unchanged |

A syndrome is the vector of failed parity checks at a symbol position. With independent errors, the syndromes can span precisely the check columns of the bad nodes. When all four errors coincide, the decoder sees just one combination of those columns.

The multi-column locator collects up to eight independent syndrome columns. With erasures it projects out the known columns.

It tests which remaining check columns lie in the span and proposes that set when the count equals the dimension. Searches for small sets and a special locator for `300` at `(32,4,4)` cover additional cases.

### How do deterministic probes combine evidence from different offsets?

Let $`b_0,\ldots,b_{m-1}`$ be the independent columns. Combine them at distinct field points $`x`$ using

```math
v(x)=\sum_{j=0}^{m-1}x^j b_j .
```

Suppose the basis spans the needed error contributions and each of $`e`$ active locations has a nonzero coefficient polynomial. Each polynomial has at most $`m-1`$ roots. More than $`e(m-1)`$ probes suffice for one to retain every contribution at once.

| Search | Number of points tried, up to early success or rejection |
| --- | --- |
| Three unknown errors with erasures, projected dimension 1–3 | 1 at dimension 1, otherwise 19 |
| Inverse Frobenius for one error per affected group at `(32,4,4)`, no erasures | $`4(m-1)+1`$ for $`1\le m\le4`$ |
| General probes without erasures | 1 at dimension 1, 19 at 2–4, 29 at 5–8 |

The root count is a sufficient bound. It gives no simultaneous guarantee at $`e=m=6`$, for example, since $`6\cdot5=30`$. Retaining all contributions also does not by itself identify the support.

### What should I do on failure?

`lynx_locate` reports a candidate without writing the stripe. `lynx_correct_errors` and `lynx_correct_views` apply verified changes. Check the return value before using a result or publishing a repair.

| Result | What to check |
| --- | --- |
| `LYNX_AUTH_REQUIRED` | Supply the required scheme, including a trusted stripe digest for authenticated PMDS. |
| `LYNX_INVALID_ARGUMENT` | Check reserved fields, scheme and counts. Full-stripe EC forbids attached leaf arrays. |
| `LYNX_UNSUPPORTED` | Check the profile, mode and combination of known and unknown losses. |
| `LYNX_INTEGRITY_FAILURE` | Check the trusted identity, generation, ranges and bytes. |
| `LYNX_UNCORRECTABLE` | No acceptable recovery was established. Consult another trusted copy. |

See the [API guide](../USAGE.md) for buffer ownership and the [SIMD guide](../../simd_details.md) for SHA-256 dispatch.

## References

| Question | Further reading |
| --- | --- |
| How much must helpers send? | Dimakis et al., [Network Coding for Distributed Storage Systems](https://arxiv.org/abs/0803.0632) |
| How can an array code reduce repair traffic? | Vajha et al., [Clay Codes](https://www.usenix.org/conference/fast18/presentation/vajha) and Ye & Barg, [High-rate MDS array codes](https://arxiv.org/abs/1604.00454) |
| Why add local parities? | Huang et al., [Erasure Coding in Windows Azure Storage](https://www.usenix.org/conference/atc12/technical-sessions/presentation/huang) and Gopalan et al., [On the Locality of Codeword Symbols](https://arxiv.org/abs/1106.3625) |
| What are the distance and erasure goals? | Tamo & Barg, [A Family of Optimal Locally Recoverable Codes](https://arxiv.org/abs/1311.3284) and Blaum et al., [Partial-MDS Codes](https://arxiv.org/abs/1205.0997) |
| Why do the Moore checks work? | Martínez-Peñas & Kschischang, [Maximal recoverability via sum-rank codes](https://arxiv.org/abs/1809.11158) |
| How is SHA-256 defined? | NIST, [Secure Hash Standard](https://csrc.nist.gov/pubs/fips/180-4/upd1/final) |
| Which results have formal proofs? | [The 26 Lean theorem statements and their scope](../../proofs/transposed_parity_mds/README.md) |
