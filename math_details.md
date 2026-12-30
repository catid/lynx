# Lynx math and profile reference

Three stripes each have ten data shards and six parity shards. One needs 896 sectors to repair node 0, one needs 859 and one needs 1,024. Why?

The first two have different plane equations. The third spends three parity shards on local XORs.

The examples use 1 MiB shards, aligned 4 KiB reads, no cached data and the default layouts. The `profile` in the [64-byte descriptor](codec_details.md#7-what-do-i-save-with-the-stripe) tells you which equations to use.

[Five-minute guide](math.md) · [Scalar examples](codec_details.md) · [SIMD implementation](simd_details.md) · [API guide](docs/USAGE.md) · [Measurements](docs/BENCHMARKS.md)

## Which chapter answers my question?

| I want to know… | Start here |
| --- | --- |
| How many bytes reach the device? | [1. Repair I/O](docs/math/01-distributed-storage-repair-io.md) derives the lower bound, rounds ranges to sectors and counts requests and parity writes. |
| How can a quarter shard give me a whole one? | [2. Clay101](docs/math/02-clay-shared16-and-layouts.md) works through pair inversion, shortened groups, rank and physical ordering. |
| How does the wide stripe work? | [3. Flat-T16](docs/math/03-wide-stripe-flat-t16-and-lean4.md) covers the transpose equation, MDS proof, pairs, drive rotation and diagonal sectors. |
| Which combinations of failures can I survive? | [4. Local reconstruction](docs/math/04-lrc-sumrank-and-cauchy.md) derives the excess rule, Moore and byte coefficients, helper costs and ring placement. |
| Can I trust the reconstructed data? | [5. Integrity](docs/math/05-vtc-integrity-and-references.md) gives digest inputs, a test vector, correction limits, locator examples and [references](docs/math/05-vtc-integrity-and-references.md#references). |
| Why are there two six-parity codes? | [6. Shared16 and Flat64](docs/math/06-clay-r6-exact-mds.md) compares the generators, plane sizes, repair equations and rank tests. |

## Which profile am I looking at?

The [public header](include/lynx/lynx.h) names seven profiles. The [resolver](src/wire/lynx_wire.cpp) checks the geometry and layout.

The examples below all lose data node 0. They count sectors fetched for one target, so they can differ from the [all-target means](docs/benchmark_tables.md#how-many-sectors-will-the-drives-read).

### MDS codes

An MDS stripe $`k+r`$ has $`n=k+r`$ nodes and minimum distance $`r+1`$. Any $`k`$ survivors determine the data. A single-target repair can read **parts of more than** $`k`$ survivors.

| ID | C profile | Supported data widths | Example | Sectors |
| --- | --- | --- | --- | ---: |
| `101` | `LYNX_PROFILE_CLAY_SHARED16` | 6, 10, 12, 16, 20 | `16+4` | 1,600 |
| `105` | `LYNX_PROFILE_SHARED16_R6` | 6–18 | `10+6` | 896 |
| `106` | `LYNX_PROFILE_FLAT64_R6` | 6–24 | `10+6` | 859 |
| `230` | `LYNX_PROFILE_TRANSPOSE_FLAT_T16` | 64 | `64+16` | 2,224 |

`101`, `105` and `106` belong to `LYNX_CODE_CLAY`. The first two couple pairs on every type of node, while Flat64 adds a transposed group sum to parity only. `230` belongs to `LYNX_CODE_WIDE` and includes both data and parity nodes in the group sums.

### Maximally recoverable local codes

In $`(k,\ell,r)`$, the API fields are `k` data nodes, `l` local parity nodes and `r` global parity nodes, with $`n=k+\ell+r\le256`$. Each local parity is the XOR of its group. The first group gets one of the larger shares when $`k`$ is uneven.

| ID | C profile | Groups and globals | Example | Sectors |
| --- | --- | --- | --- | ---: |
| `300` | `LYNX_PROFILE_LRC_MR_SUMRANK` | $`1\le\ell\le k`$, 1–4 globals subject to field limits | `(12,2,2)` | 1,536 |
| `311` | `LYNX_PROFILE_LRC_MR2_GF8` | 2 groups, 2–20 data, 1–3 globals | `(20,2,3)` | 2,560 |
| `312` | `LYNX_PROFILE_LRC_MR3_GF8` | 3 groups, 3–21 data, 1–3 globals | `(10,3,3)` | 1,024 |

These profiles belong to `LYNX_CODE_LRC`. For `300`, three or four globals require at most 14 groups and at most 15 data nodes in each group. For one or two globals, larger configurations can use [two-byte symbols](docs/math/04-lrc-sumrank-and-cauchy.md#how-does-300-build-the-global-equations).

All three have distance $`r+2`$ and can also recover larger erasure sets. Let $`H_g`$ include group $`g`$ and its local parity, and let $`P`$ be the global nodes. All lost nodes $`I`$ can be rebuilt exactly when

```math
\lvert I\cap P\rvert+\sum_g\max(0,\lvert I\cap H_g\rvert-1)\le r.
```

For a subset of the losses the planner can sometimes isolate the requested nodes even if this inequality fails. For unknown corruptions, use the [error budgets](docs/math/05-vtc-integrity-and-references.md#how-many-bad-nodes-can-lynx-correct).

## How do the symbols map to stored bytes?

For an explicit profile and layout, call `lynx_describe` to get the minimum $`m`$ and multiple $`b`$. A requested payload of $`S_0`$ bytes per shard needs a stored length $`S`$ of

```math
S=b\left\lceil\frac{\max(S_0,m)}{b}\right\rceil .
```

For example, requesting 4,097 bytes on Flat64 gives $`512\lceil4097/512\rceil=4608`$. Use `lynx_round_shard_bytes` to handle the size and overflow checks. If you use automatic selection, [resolve the profile](docs/USAGE.md#which-geometries-fit) before assuming a particular grid.

| Profile and layout | Minimum, B | Multiple, B | Planes $`\alpha`$ | `subpacket_bytes` |
| --- | ---: | ---: | ---: | --- |
| `101` | 1,024 | 1,024 | 16 | $`S/16`$ |
| `105` | 2,048 | 2,048 | 16 | $`S/16`$ |
| `106` | 4,096 | 512 | 10 | $`\gcd(L_6,L_4)`$ |
| `230` linear | 1,024 | 1,024 | 16 | $`S/16`$ |
| `230` diagonal | 65,536 | 65,536 | 16 | $`S/16`$ |
| `300`, `311`, `312` | 64 | 64 | 1 | $`S`$ |

For `106`, $`S=6L_6+4L_4`$ and the common divisor is a size unit. Query `lynx_plane_info` for the actual lengths. For `230` diagonal, use the [sector map](docs/math/03-wide-stripe-flat-t16-and-lean4.md#what-if-every-drive-loses-the-same-sectors) for physical addresses.

<details>
<summary>Which layouts and fields can appear in a descriptor?</summary>

`LYNX_LAYOUT_LINEAR` (1) works for every profile. `LYNX_LAYOUT_SHARED_ROTATE` (7) is the default for `101` and `105`. The other five default to linear.

`LYNX_LAYOUT_CIRCULAR_INTERLEAVED` (8) needs an LRC with equal-sized groups. `LYNX_LAYOUT_DIAGONAL_MDS` (9) is specific to `230`. The optional rotation of wide-stripe **drives** is an external placement rule, independent of the choice of sector layout.

Every field starts with the byte polynomial `0x11D`. Constants below are hexadecimal byte labels. Each modulus describes how to reduce powers of the extension variable.

| Profile | Bytes per symbol | Arithmetic |
| --- | ---: | --- |
| `101` | 1 | Byte field, pair weight `0x07` |
| `105` | 2 | $`z^2+z+c`$, $`c`$ is `20` or `2B` |
| `106` | 2 or 4 | $`z^2+z+c`$ with `20`, `2B` or `60` through 16 data nodes. Above that use $`z^4+z^3+z^2+\mathtt{06}`$. |
| `230` | 16 | $`z^{16}+z^3+z+\mathtt{06}`$, twist $`1+z`$ |
| `300` | 1 or 2 | Byte field or $`z^2+z+\mathtt{20}`$ |
| `311`, `312` | 1 | Byte field with points drawn from a 16-element subfield |

The descriptor binds the chosen code, grouping, size and layout. For example, changing `105` to `106` at the same width changes both the plane lengths and the meaning of parity. Use `lynx_plan_from_wire` to reopen the stripe.

</details>

## Which numbers can I compare?

Read volumes, CPU rates and link estimates answer different questions. Use the same profile, payload size, failure pattern, cache state and worker count when comparing rows.

| Quantity | How to read it |
| --- | --- |
| Logical bytes | The exact input ranges used by the algebra. |
| Physical bytes | Bytes in planned device reads after placement, cache coverage, alignment and any extra gaps read. |
| Read reduction | For a uniform target distribution, $`kS_0`$ divided by the mean read volume. The stored-size comparison uses $`kS`$ instead. |
| CPU rate | Encoding uses $`kS/t`$. For recovery the summary uses reconstructed bytes, while the dedicated six-parity comparison uses $`kS/t`$. |
| Working memory | Plan, schedule if needed, and workspace for the specific operation and worker count. Shard buffers are separate. |

For example, the single-worker encode query at `10+6` with 1 MiB shards returns **1,190,592 bytes** of plan plus workspace for Shared16 and **47,296 bytes** for Flat64. The [memory table](docs/benchmark_tables.md#how-much-memory-should-i-reserve) gives the individual components. [Query your own plan](docs/USAGE.md#how-do-i-size-memory) for repair, segmented buffers or additional workers.

## How do I verify a result?

The [math guide](math.md) explains the mechanisms. The [Lean project](proofs/transposed_parity_mds/README.md) checks 26 statements about transposed parity, flat and rack repair, byte-field curves and physical placement. A theorem about matrices is separate from a test of the coefficients, memory order or SIMD instructions in a compiled library.

| Evidence | Where to look |
| --- | --- |
| Four-parity MDS and repair | [Clay tests](tests/clay/) cover the five supported widths and the two-target path at `16+4`. |
| Six-parity MDS and repair | [Six-parity tests](tests/clay_r6/test_clay_r6.cpp) exercise payloads and compute the rank certificates below. |
| Wide stripes | [Cyclic tests](tests/cyclic/) cover the normalized Cauchy construction. [API tests](tests/test_a0_api.cpp) exercise the diagonal layout. |
| Local reconstruction | [LRC tests](tests/lrc/) check erasure sets, pivots and error correction. |
| ABI and dispatch | [ISA audit](tests/audit_isa.py) checks isolation and the 40 `LYNX_2.0` exports in a hooks-off ELF shared build. |
| Performance | [Benchmark tables](docs/benchmark_tables.md) link to the underlying CSVs. [Benchmark instructions](bench/README.md) explain what each program measures. |

### Six-loss rank certificates

The `clay_r6_mds_mothers` test enumerates sets of six lost nodes. For every set it checks nonsingularity, then hashes an ordered record of the case and its finite-field results.

The digest lets you compare runs of the same test. [Chapter 6](docs/math/06-clay-r6-exact-mds.md#why-can-any-six-nodes-fail) explains why the smaller determinants suffice.

| Check | Data counts $`k`$ | Six-node sets |
| --- | --- | ---: |
| Six parent configurations | `105` at 10, 14, 18 and `106` at 10, 16, 24 | 857,760 |
| Flat64 quadratic | `106` at 6–16 | 244,365 |
| Flat64 quartic | `106` at 17–24 | 2,384,418 |

The last two rows cover **2,628,783** distinct Flat64 cases. The first row repeats three of those widths. Adding all three counts would count some patterns twice.

<details>
<summary>Reproduce the ordered SHA-256 digests</summary>

From a configured build with tests enabled, run

```bash
ctest --test-dir build -R clay_r6_mds_mothers -V
```

Compare the three `cert_sha256` lines in table order.

```text
80e0033c969e65e19d3ba1e3bbd2c6dcc7256da8643ee93b87c2101c22ef6a82
19b8c31bfdd7be0f9237df10432ddfbf490cf1d7d8966b262781ecee56a7dcff
a388f389acaafd7b82e7c79b6b819c0f26b313355b75c50e2ceec826c518a223
```

</details>

[Back to Lynx](README.md) · [Choose a repair method](docs/USAGE.md#how-do-i-choose-helpers) · [How the CPU runs the equations](simd_details.md)
