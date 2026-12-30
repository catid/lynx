# 2. How does Clay101 recover 16 planes from four?

[Chapter index](../../math_details.md) · [Previous — Repair I/O](01-distributed-storage-repair-io.md) · [Next — Wide stripes](03-wide-stripe-flat-t16-and-lean4.md)

Suppose node 0 fails in `16+4`. On node 1 we read planes 0, 4, 8 and 12. How can any of those tell us about the missing **plane 1** on node 0?

The answer is a pair of symbols. The byte stored at `(node 1, plane 0)` is mixed with the byte at `(node 0, plane 1)` in the parity equations. If we know the mixed and unmixed versions of the first byte, we can solve for the second.

[Pair rule](#how-do-we-undo-a-pair) · [Coordinates](#which-symbols-form-a-pair) · [Repair](#why-are-four-planes-enough) · [MDS check](#does-every-set-of-four-failures-work) · [Layout](#how-do-we-keep-the-reads-together)

## How do we undo a pair?

Work at one byte offset within every plane. The byte field is

```math
F=\mathbb F_2[x]/(x^8+x^4+x^3+x^2+1).
```

The polynomial is `0x11D` and `0x02` generates the nonzero elements. Addition is XOR.

For Clay101 (`LYNX_PROFILE_CLAY_SHARED16`, `101`) let $`c=\mathtt{07}`$ in hexadecimal. Write $`a,b`$ for stored bytes and $`a',b'`$ for the values in the outer parity checks.

```math
\begin{pmatrix}a'\\b'\end{pmatrix}
=\underbrace{\begin{pmatrix}1+c&c\\c&1+c\end{pmatrix}}_{T_c}
\begin{pmatrix}a\\b\end{pmatrix}.
```

Compute $`u=c(a+b)`$ once, then add it to both inputs. This gives $`a'=a+u`$ and $`b'=b+u`$.

Since $`a'+b'=a+b`$, a second application adds exactly the same $`u`$ and cancels the first. Thus $`T_c^2=I`$. Its determinant is $`(1+c)^2+c^2=1`$.

For a repair we can have just $`b`$ and $`b'`$. Because $`c\ne0`$,

```math
a=b+c^{-1}(b+b').
```

With $`b=\mathtt{04}`$ and $`b'=\mathtt{03}`$ the difference is `07`, so $`a=\mathtt{04}+\mathtt{01}=\mathtt{05}`$. [Try the complete pair by hand](../../codec_details.md#3-how-can-a-quarter-of-a-shard-help).

## Which symbols form a pair?

Number the 16 planes by $`z=z_0+4z_1`$. Think of $`z_0`$ as column and $`z_1`$ as row.

Divide the nodes into groups of four. Even-numbered groups use columns and odd-numbered groups use rows.

For a node at position $`j`$ in group $`g`$, put $`i=4g+j`$ and $`d=g\bmod2`$. Exchange its position with the digit $`z_d`$ to get its companion.

```math
(i,z)\longleftrightarrow
\bigl(4g+z_d,\;z+(j-z_d)4^d\bigr).
```

When $`j=z_d`$ the byte is a fixed point and stays unchanged. Every other position belongs to one pair. In particular $`(0,1)`$ pairs with $`(1,0)`$.

<details>
<summary>How do groups of four work when there are 10 or 14 nodes?</summary>

The [layout code](../../src/profiles/clay/clay_layouts.cpp) uses a larger array called the mother code. It has $`t=\lceil(k+4)/4\rceil`$ groups, $`N_0=4t`$ nodes and $`K_0=N_0-4`$ data nodes.

| Stripe | Real data indices | Virtual data indices | Parity indices in the mother code |
| --- | --- | --- | --- |
| `6+4` | 0–5 | 6, 7 | 8–11 |
| `10+4` | 0–9 | 10, 11 | 12–15 |
| `12+4` | 0–11 | None | 12–15 |
| `16+4` | 0–15 | None | 16–19 |
| `20+4` | 0–19 | None | 20–23 |

In the API, parity node $`k+p`$ maps to $`K_0+p`$. Use the mother indices for pairing and layout.

Set every **stored** virtual byte to zero. A virtual byte paired with a nonzero neighbor can still have a nonzero *mixed* value. For instance, $`T_c(0,b)=(cb,(1+c)b)`$.

</details>

### How do the outer equations work?

Write $`A_{i,z}`$ for stored symbols and $`B_{i,z}`$ for the mixed symbols. On each plane the latter satisfy four Vandermonde checks. Treat each index as a field byte and put $`V_{a,i}=i^a`$, with $`0^0=1`$.

```math
\sum_{i=0}^{N_0-1} V_{a,i}B_{i,z}=0,\qquad a=0,1,2,3.
```

Any four columns are independent because their evaluation points are distinct. Let $`V_P`$ contain the last four columns. Multiplication on the left by $`V_P^{-1}`$ makes the parity part of the check matrix the identity.

To encode, pair the stored data, compute the four mixed parity symbols on each plane and apply the same pair rule to the parity group to get stored parity. The data stays systematic. See the [scalar checks and systematic matrix](../../src/profiles/clay/clay_reference.cpp).

## Why are four planes enough?

For a failure $`f=4g_f+j_f`$ select the four planes whose digit on the failed group's axis equals $`j_f`$. At node 0 this is column 0.

```text
         Column
          0   1   2   3
Row 0    [0]  1   2   3
Row 1    [4]  5   6   7
Row 2    [8]  9  10  11
Row 3   [12] 13  14  15
```

Start by constructing the mixed symbols of all **other groups** on that column.

- A group using rows changes only the row digit. Both halves of every required pair lie in column 0. Read one quarter from each member.
- A group using columns needs column 0 on each member and the other columns on its position-0 node. Read node 8 in full because equations like $`B_{9,0}=(1+c)A_{9,0}+cA_{8,1}`$ reach into its other columns. A virtual partner contributes its known stored zeros.

On each selected plane the four checks now have at most four unknown mixed symbols, all in the failed group. Solve the four-column system.

The position-0 value is the missing diagonal symbol. For each of the other three values, use the stored byte from the same plane of the corresponding peer and undo the pair.

That gives **one diagonal and three off-diagonal bytes** for each of four rows. Repeat at every byte offset. The [repair engine](../../src/profiles/clay/clay_engine.cpp) combines these operations so it can process several checks in one pass.

### What does each width cost?

Let $`s_f`$ count the other real nodes with the same axis and position as the failed node. They send full shards. Every remaining helper, including the surviving members of the failed group, sends a quarter.

```math
\frac{B_f}{S}=s_f+\frac{n-1-s_f}{4}.
```

For `16+4` the 12 targets in even groups each have two such helpers, the eight in odd groups have one. Thus $`(12\cdot6.25+8\cdot5.5)/20=5.95`$. The all-helper [MSR bound](01-distributed-storage-repair-io.md#what-is-the-least-a-helper-can-send) is 4.75.

| Stripe | Possible full helpers | Single-target reads in shards | Mean | Mean reduction | Worst reduction |
| --- | --- | --- | ---: | ---: | ---: |
| `6+4` | 0 or 1 | 2.25 or 3 | 2.85 | 2.11× | 2.00× |
| `10+4` | 0 or 1 | 3.25 or 4 | 3.8929 | 2.57× | 2.50× |
| `12+4` | 1 | 4.5 | 4.5 | 2.67× | 2.67× |
| `16+4` | 1 or 2 | 5.5 or 6.25 | 5.95 | 2.69× | 2.56× |
| `20+4` | 2 | 7.25 | 7.25 | 2.76× | 2.76× |

The table averages uniformly over real data and parity targets. The reductions divide $`kS`$ by the mean or largest read. They apply directly to 4 KiB sectors when the bases are aligned, $`65536\mid S`$, and the scheduler needs no extra reads.

## Does every set of four failures work?

The pair rule is invertible when both symbols are known. A failure can remove just one half of a pair. To establish the MDS guarantee, check the equations in the **stored** coordinates.

Substitute all the pair rules into the four checks on each of 16 planes. The resulting matrix has 64 rows and a block of 16 columns for each stored node.

A diagonal symbol contributes its ordinary Vandermonde column on its own plane. An off-diagonal symbol contributes twice.

| Rows of the check matrix | Coefficient of $`A_{i,z}`$ |
| --- | --- |
| Its own plane $`z`$ | $`(1+c)V_{:,i}`$ |
| Its companion's plane $`z'`$ | $`cV_{:,i'}`$ |

For four erased nodes, concatenate their four column blocks. A nonsingular $`64\times64`$ matrix determines the 64 missing bytes after subtracting survivor contributions. Every smaller erased set is a subset of a four-node set, so its columns are independent too.

The [minor test](../../tests/clay/test_clay_b0.cpp) checks all $`\binom{k+4}{4}`$ sets for each width. For the stored construction these counts are 210, 1,001, 1,820, 4,845 and 10,626, totaling **18,502 distinct sets**.

The test also examines a separate coupling choice. Its combined counter includes both passes.

### Can we skip two extra helpers for a pair?

At `16+4` any 16 of the 18 survivors suffice after two losses. The Pair16 schedule treats two more nodes as unavailable for the solve and returns the wanted results. It can omit slow helpers or account for unavailable device ranges.

With `LYNX_LAYOUT_SHARED_ROTATE` and default settings the [planner](../../src/api/lynx_api.cpp) picks Pair16 for all 190 pairs. `LYNX_FULL` reads the 18 survivors.

With three failures the default repair reads 17 survivors, and with four it reads 16. See the [pair schedule and byte tests](../../tests/clay/test_clay_pair16.cpp).

## How do we keep the reads together?

The layout maps logical planes to byte offsets. With `LYNX_LAYOUT_LINEAR`, plane $`z`$ starts at offset $`zS/16`$. A row occupies one continuous range and a column occupies four.

With `LYNX_LAYOUT_SHARED_ROTATE`, the default, **each node has its own order**. When node 0 fails, node 1 supplies the four selected planes in two reads at physical positions 5–6 and 9–10. Node 8 sends a whole shard in one read.

### How can I reproduce the permutation?

Start with the following physical-to-logical sequence for mother node 0. Entry $`p`$ is the logical plane stored at physical position $`p`$.

```text
position    0  1  2  3   4   5   6   7  8  9 10 11  12  13 14 15
plane       0  1  5  6  10  11  15  12  4  7  3  2  14  13  9  8
```

Split each entry into digits $`d_0+4d_1`$. For helper $`4g+j`$ replace $`d_0`$ by $`u=(d_0+j)\bmod 4`$. Swap the digits when $`g`$ is odd.

```math
z(p)=
\begin{cases}
u+4d_1 & g\text{ even},\\
d_1+4u & g\text{ odd}.
\end{cases}
```

Invert this table to get the position for a logical plane. `lynx_plane_info` performs the lookup for the caller.

For each value of $`d_1`$ the table has two adjacent pairs. The same holds for nonzero $`d_0`$.

The exceptional set $`d_0=0`$ occupies positions 0, 7, 8, 15. A helper selecting that set would share the failed node's axis and position. It already sends the whole shard.

This gives **at most two runs per helper** for the default single-repair pattern, before region or transfer splitting. The [I/O chapter](01-distributed-storage-repair-io.md) explains physical rounding.

<details>
<summary>Would a third base-four coordinate still fit in two reads?</summary>

Consider a separate 64-plane layout with three digits. There are twelve coordinate slices, four per digit.

The first plane starts three runs. Each of the next 63 planes differs from its predecessor in at least one digit and starts another run. Thus there are at least 66 runs in total.

Even if we disregard one slice, we discard at most 16 runs. That leaves 50 runs among eleven slices, so some remaining slice needs at least five. The [Lean layout theorem](../../proofs/transposed_parity_mds/TransposedParityMds/LayoutBounds.lean) also supplies a permutation reaching five for the eleven retained slices.

This result concerns a hypothetical three-digit layout. The [Flat64 profile](06-clay-r6-exact-mds.md) has ten planes in two components.

</details>

[Next — Transposed parity on 80 nodes](03-wide-stripe-flat-t16-and-lean4.md)
