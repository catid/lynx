# How Lynx rebuilds a missing shard

[Architecture](#architecture-and-core-innovations) · [Local XOR](#1-rebuild-a-shard-by-hand) · [Global parity](#2-what-if-two-neighbors-fail) · [CLAY](#3-how-can-a-quarter-of-a-shard-help) · [Flat64](#4-why-does-flat64-read-859-sectors) · [Wide stripes](#5-how-does-a-wide-stripe-work) · [Placement](#6-where-should-the-bytes-live) · [Descriptor](#7-what-do-i-save-with-the-stripe)

## Architecture and core innovations

Lynx is a zero-allocation storage erasure-coding library designed to minimize **physical `4 KiB`-sector repair I/O, disk seeks, and cross-rack read amplification** rather than logical symbol count alone. Conventional `(k, r)` Reed–Solomon codes couple offset `x` solely to offset `x` across nodes, forcing any single-drive rebuild to read `k` full shards (`k × S` bytes). Lynx breaks that `k × S` lower bound along two orthogonal axes—**sub-packetized cross-plane MDS coupling** (`α ≤ 16` coarse planes so every logical plane remains a multi-sector contiguous extent on `1 MiB` shards, avoiding the `4⁵ = 1,024`-plane `1 KiB` sub-sector read amplification of classical MSR CLAY) and **Maximally Recoverable (MR) Local Reconstruction Codes (LRCs)** with priced helper elimination—while encoding every stripe's exact field, layout, and generator into a self-describing `64 B` `LYNX` wire descriptor ([lynx.h](include/lynx/lynx.h), [lynx_wire.cpp](src/wire/lynx_wire.cpp), [lynx_api.cpp](src/api/lynx_api.cpp)):

| Profile ID & Name | Algebraic & Sub-Packetization Structure | Fault Tolerance | Single-Node Rebuild Read Volume (e.g. `1 MiB` Shards, `4 KiB` Sectors) | Physical Layout & Planner Features | Source Anchor |
| --- | --- | --- | --- | --- | --- |
| **`300` `LRC_MR_SUMRANK`<br>`311` `LRC_MR2_GF8`<br>`312` `LRC_MR3_GF8`** | `(k, l, r)`: `l` disjoint local `GF(2)` XOR parities + `r` global parities over `GF(2⁸)` (`0x11D`: `311` `l=2, k≤20, r≤3` mother-curve symmetry; `312` `l=3, k≤21, r≤3` coset-hyperplane exclusion) or `GF(2⁸)`/`GF(2¹⁶)` sum-rank (`300`, `r≤4`) | **Exact MR:** recovers *every* erasure pattern allocating `1` free loss per hit group plus `≤ r` excess data/global losses | **`⌈k/l⌉` local peers** (`0` cross-rack bytes); `LYNX_MIN_COST` eliminates high-price online peers via global equations when cheaper | `lynx_lrc_interleaved` circular ring order absorbs any contiguous circular burst of `≤ l + r` failed drives across equal groups | [lrc_active.cpp](src/profiles/lrc/lrc_active.cpp), [lrc_ec.cpp](src/profiles/lrc/lrc_ec.cpp) |
| **`101` `CLAY_SHARED16`** (`r = 4`, `GF(2⁸)`) | `16` equal planes arranged as a `4 × 4` grid; node groups of `4` alternate row vs column coordinates and apply involutive pairwise cross-plane twists (`a' = a ⊕ u`, `b' = b ⊕ u`, `u = 0x07·(a⊕b)`) before outer MDS checks | **Exact MDS** (any `4` node erasures) | **`5.95` shards mean on `16+4`** (`62.8%` less I/O than `16`-shard RS) with `64 KiB` (`16`-sector) contiguous plane reads | Coordinate sharing caps sub-packetization at `α = 16` independent of `k + r` so small-shard reads never fragment below `4 KiB` | [clay_engine.cpp](src/profiles/clay/clay_engine.cpp), [clay_layouts.cpp](src/profiles/clay/clay_layouts.cpp) |
| **`105` `SHARED16_R6`** (`r = 6`, `GF(2¹⁶)`) | `16`-plane `4 × 4` shared-coordinate involutive cross-plane pairing over `GF(2¹⁶)` (`z² = z + c`), using `6` outer parity checks to solve `4` failed-group planes **plus `2` omitted sibling nodes** simultaneously | **Exact MDS** (any `6` node erasures) | **`3.50` shards (`56` planes = `896` sectors) on `10+6`** for *any* failed data or parity node (`2.86×` less than `2,560`-sector RS; `13` helpers, `2` drives idle) | Symmetric data and parity rebuild I/O; coalesced multi-plane contiguous extent schedule via `lynx_schedule_info` | [clay_r6_engine.cpp](src/profiles/clay_r6/clay_r6_engine.cpp) |
| **`106` `FLAT64_R6`** (`r = 6`, `GF(2¹⁶)`) | Uncoupled systematic data; `10` planes split into two exact components (`6 × 168 KiB` + `4 × 4 KiB` at `1 MiB`), injecting transposed cross-plane group sums `plane p → parity plane t` strictly inside parity shards | **Exact MDS** (any `6` node erasures) | **`649–859` sectors (`815.8` mean = `3.19` shards) on `10+6` data loss** (`2,560` sectors on single parity loss) | Zero read-modify-write data coupling on unaligned reads; independent 2-component multi-loss planner (`1,544` sectors on non-colliding data pairs) | [clay_r6_engine.cpp](src/profiles/clay_r6/clay_r6_engine.cpp) |
| **`230` `TRANSPOSE_FLAT_T16`** (`64+16` wide MDS) | `80` nodes in `16` groups of `5` (`4` data + `1` parity), `16` equal planes/node; check `(p, t)` couples horizontal weighted sum on plane `t` with vertical group-`t` sum on plane `p` across *both* data and parity (`16` diagonal `1×1` + `120` mirror `(p,t)↔(t,p)` `2×2` encoder solves) | **Exact MDS** (any `16` whole-node erasures; `2e + s ≤ 16` bounded-distance corruption) | **`8.6875` shards (`139/16` planes = `8 MiB + 704 KiB` vs `64 MiB` RS, `7.37×` I/O cut)** for *any* failed data or parity node (`1` contiguous extent per survivor) | `lynx_flat_t16_logical_to_physical_slot` stripe-ID phase rotation bounds worst-pair `2`-failure mean to `19.49` shards; opt-in `LYNX_LAYOUT_DIAGONAL_MDS` survives a correlated `⌊S_sec/5⌋`-sector burst across all `80` drives | [cyclic_engine.cpp](src/profiles/cyclic/cyclic_engine.cpp), [transpose_flat_t16.cpp](src/profiles/cyclic/transpose_flat_t16.cpp), [diagonal_mds_t16.cpp](src/profiles/cyclic/diagonal_mds_t16.cpp) |

*The sections below walk through the same mechanics step by step with small numerical examples; skip them if the summary above is already clear.*

---

## 1. Rebuild a shard by hand

Start with four data shards. Put `A` and `B` in one group and `C` and `D` in another. Give each group a local parity shard that stores the XOR of its two data shards.

Look at the first byte of each shard, in hexadecimal. These are real values for profile `311` with four data shards, two local groups and three global parities. Use 64-byte shards and fill the other bytes with zeros.

| Group | First data byte | Second data byte | Local parity |
| --- | --- | --- | --- |
| 0 | `A = 01` | `B = 02` | `L0 = 01 ⊕ 02 = 03` |
| 1 | `C = 04` | `D = 08` | `L1 = 04 ⊕ 08 = 0c` |

Suppose `A` disappears. Read `B` and `L0`. Two copies of the same byte cancel under XOR.

```text
L0 ⊕ B = (A ⊕ B) ⊕ B = A
03 ⊕ 02 = 01
```

Repeat at every byte offset. **Two reads recover the entire shard.** Group 1 and all three global parities can stay idle.

Losing `L0` is just as easy. Read `A` and `B` and XOR them again.

This is a **local reconstruction code** (LRC). To confine a repair to one rack, put the data and its local parity there. Lynx supplies the read list and your storage service fetches the bytes.

### What changes with ten data shards?

Write `(k, l, r)` for data shards, local groups and global parities. In `(10, 3, 3)` the first group gets the extra data shard. The logical node numbers are fixed.

| Group | Data nodes | Local parity | Read these if the first data node fails |
| --- | --- | ---: | --- |
| 0 | 0, 1, 2, 3 | 10 | 1, 2, 3, 10 |
| 1 | 4, 5, 6 | 11 | 5, 6, 11 |
| 2 | 7, 8, 9 | 12 | 8, 9, 12 |

Nodes 13–15 hold the global parities. To regenerate one of those from the data, read all ten data shards. The location of the failure matters even when the number of failures stays the same.

## 2. What if two neighbors fail?

Suppose we lose both `A` and `B`. We still know `A ⊕ B = 03`, but `00 ⊕ 03` and `01 ⊕ 02` both fit. Reading the other group's local parity tells us nothing about `A` or `B`.

A **global parity** mixes data from both groups using different weights. Here is the first global row for this stripe.

```text
G0 = 80·A ⊕ 39·B ⊕ 80·C ⊕ 39·D
   = 80   ⊕ 72   ⊕ 3a   ⊕ d5   = 1d
```

Read `C`, `D`, `L0` and `G0`. Remove `C` and `D` from the global parity and substitute `B = 03 ⊕ A`.

```text
80·A ⊕ 39·B = 1d ⊕ 3a ⊕ d5 = f2
(80 ⊕ 39)·A = f2 ⊕ 39·03   = f2 ⊕ 4b = b9
       b9·A = b9
          A = 01
          B = 03 ⊕ 01 = 02
```

The two weights differ, so `80 ⊕ 39` is nonzero and we can divide by it. **One local equation and one global equation recovered both losses.**

<details>
<summary>How do you multiply two hex bytes?</summary>

In the 256-element field `GF(2⁸)`, addition and subtraction are XOR. Double a byte by shifting left one bit. If bit 8 appears, XOR the result with `0x11D`.

For example, `02·80 = 100 ⊕ 11d = 1d` and `04·80 = 02·1d = 3a`. The bits of `03` select two terms, so `39·03 = 39 ⊕ 72 = 4b`.

The [coefficient tables](src/profiles/lrc/lrc_active.cpp) give profile `311` the first-row weights `80, 39` at the start of *each* group. The three global bytes in this example are `1d e7 85`. The [field chapter](docs/math/04-lrc-sumrank-and-cauchy.md) explains how the weights are chosen.

</details>

### How many failures can the local code tolerate?

Give each affected group one free loss. Count data and local parity together. **Each additional loss in that group and each lost global parity costs one unit of the global budget `r`.**

Try these patterns on `(10, 3, 3)`. The first column counts losses in groups 0, 1 and 2 in that order, including local parities.

| Group losses | Globals lost | Budget used | Recover all? |
| --- | ---: | --- | --- |
| 2, 2, 2 | 0 | 1 + 1 + 1 = 3 | Yes |
| 4, 1, 0 | 0 | 3 | Yes |
| 5, 0, 0 | 0 | 4 | No |
| 2, 1, 1 | 2 | 1 + 2 = 3 | Yes |

A lost local parity uses up its group's free loss. If it survives, substitute the local equation for one missing data shard as above. Either way, only the excess data losses need global equations.

**Maximally recoverable** (MR) means the weights make that smaller system solvable for every pattern within the budget. It also explains the limit. Five losses in one group can defeat this stripe even though six well-distributed losses are recoverable.

| Profile | Where the weights come from | When it fits |
| --- | --- | --- |
| `300` · `LRC_MR_SUMRANK` | Sum-rank construction over one- or two-byte symbols | Up to four global parities, with [group size limits](docs/USAGE.md#which-geometries-fit) |
| `311` · `LRC_MR2_GF8` | Two groups of byte coefficients from a 20-data-shard parent code | Two groups, 2–20 data shards, 1–3 globals |
| `312` · `LRC_MR3_GF8` | Three groups with distinct algebraic tags in a 21-data-shard parent code | Three groups, 3–21 data shards, 1–3 globals |

For a smaller stripe, `311` and `312` take the first columns of **each** group and the first `r` global rows. That is how we got the small stripe above. All three profiles use the same local XOR rule.

### Would you ever read four shards instead of two?

Suppose `A` is missing but `B` sits on an expensive link. Assign `B` a price of 100 per byte and all other helpers a price of 1. With `LYNX_MIN_COST` and these prices the planner can use the two-loss solution even though `B` is still online.

| Read list | Bytes at 64 B per shard | Cost |
| --- | ---: | ---: |
| `B, L0` | 128 | 64 × 101 = 6,464 |
| `C, D, L0, G0` | 256 | 64 × 4 = 256 |

The second plan uses the equations to cancel `B` and returns only `A`. In a larger stripe the planner tries to eliminate expensive survivors and compares the resulting read list with local XOR when available. [Cache contents and helper limits](docs/USAGE.md#how-do-i-choose-helpers) can change the winner.

[Why the global equations stay independent](docs/math/04-lrc-sumrank-and-cauchy.md)

## 3. How can a quarter of a shard help?

Suppose we need recovery from **any six** missing nodes in a 16-node stripe. With all six parity shards in a maximum distance separable (MDS) code, any ten whole survivors determine the data. How much of each survivor do we need for a *single* loss?

In a conventional Reed–Solomon (RS) rebuild, one equation at byte offset 0 only says something about offset 0. To recover an entire shard, a typical decoder reads ten entire shards.

Lynx's Shared16 codes split a shard into 16 equal pieces called **planes**. They mix pairs of symbols from different planes on different nodes. That lets a symbol read on plane 0 tell us something about a missing symbol on plane 1.

The `10+6` stripe uses two-byte symbols (profile `105`). To see the pairing step with smaller numbers, start with the four-parity code (profile `101`), where each symbol is one byte.

### A pair you can undo with one multiplication

Take two stored bytes from profile `101`, one on node 0 at plane 1 and one on node 1 at plane 0. Call them `a` and `b`. To form the values used by the parity equations, add the same amount to both.

```text
a = 05                  b = 04
change = 07·(05 ⊕ 04) = 07
a′ = 05 ⊕ 07 = 02       b′ = 04 ⊕ 07 = 03
```

The change cancels in `a′ ⊕ b′`. Applying the same rule again therefore gives the two stored bytes back.

Lose node 0. We read `b = 04` on node 1, and suppose the parity equations on plane 0 give us `b′ = 03`. The missing byte on plane 1 follows immediately.

```text
change = b ⊕ b′ = 07
a ⊕ b  = 07 / 07 = 01
a      = 01 ⊕ 04 = 05
```

We didn't have to read plane 1 from node 1. **The key is having both the stored byte and its value in the parity equation.**

### Where does the other value come from?

Number the planes as a four-by-four grid. Groups of four nodes take turns using the column or the row as their coordinate.

```text
           column
           0   1   2   3
row 0     [0]  1   2   3
row 1     [4]  5   6   7
row 2     [8]  9  10  11
row 3    [12] 13  14  15
```

Node 0 belongs to a group that uses columns. The decoder selects column 0, the four bracketed planes.

In each row of the grid, the symbol on node 0 at column 0 passes through unchanged. The other three symbols on node 0 pair with the column-0 symbols on nodes 1, 2 and 3.

The outer code supplies independent equations on each selected plane. Solving them gives the four values for the failed group, including the primed values of its three surviving siblings. Undoing the three pairs per row gives us all 16 planes.

### Count the reads on a 10+6 stripe

Profile `105` (`SHARED16_R6`) uses the same pairing rule with two-byte symbols and a different multiplier. The six parity equations can cover the four unknowns in the failed group **and two omitted nodes** in another group that also uses columns.

For node 0, the groups are `0–3`, `4–7`, `8–11` and `12–15`. Nodes 10–15 are parity. Here is the entire helper list in logical plane order.

| Nodes | What to read from each | Planes read |
| --- | --- | ---: |
| 1, 2, 3 | Column 0 for the three pairs | 12 |
| 4–7 and 12–15 | Column 0. Their pairs change rows and stay in this column. | 32 |
| 8 | Columns 0 and 1 to supply the pairs for node 9 | 8 |
| 9 | Column 0 | 4 |
| 10, 11 | Nothing | 0 |
| **Total** | **13 helpers** | **56** |

At 1 MiB per shard, each plane holds 64 KiB. We read **56 × 64 KiB = 3.5 MiB**, or 896 sectors of 4 KiB, for any one failed data or parity node in this geometry. A ten-shard RS read takes 2,560 sectors.

<details>
<summary>How do the four-parity and six-parity designs differ?</summary>

Profile `101` (`CLAY_SHARED16`, also called Clay101) needs all four checks for the failed group. Each other group using the same coordinate sends a full shard from the node in the failed position, if present. The other helpers each supply a quarter shard.

On `16+4`, node 0 needs two full reads, from nodes 8 and 16, and 17 quarter reads. That makes `2 + 17/4 = 6.25` shards. Eight of the 20 possible targets need only one full read, bringing the mean down to `5.95` shards.

Both designs share two coordinates among several groups to keep the planes large. At `16+4`, giving five groups their own coordinates would produce `4⁵ = 1,024` planes, just 1 KiB each for a 1 MiB shard. Fetching a 1 KiB piece can still cost a 4 KiB sector.

Classical CLAY targets the [minimum-storage regenerating (MSR) repair bound](docs/math/01-distributed-storage-repair-io.md#what-is-the-least-a-helper-can-send). Sharing coordinates trades some logical bandwidth for larger planes. At `10+6`, for instance, the all-helper bound is `15/6 = 2.5` shards and profile `105` reads 3.5.

</details>

[Four-parity construction](docs/math/02-clay-shared16-and-layouts.md) · [Six-parity construction](docs/math/06-clay-r6-exact-mds.md)

## 4. Why does Flat64 read 859 sectors?

Profile `106` (`FLAT64_R6`) keeps data in place and puts the cross-plane terms in parity. Each shard has **ten planes in two components**. At 1 MiB, six large planes and four small planes fill the shard exactly.

| Planes | Plane size | Sectors per plane | Total sectors |
| --- | ---: | ---: | ---: |
| 6 | 168 KiB | 42 | 252 |
| 4 | 4 KiB | 1 | 4 |

In a component with `a` planes, data node `j` belongs to group `j mod a`. Form six ordinary weighted parity sums on each plane. Then, in parity row `p` below `a`, add a weighted XOR of **plane `p` from all data nodes in group `t`** to parity plane `t`.

Why swap `p` and `t`? Lose node 0 and read parity plane 0. Row 0 lets us solve for the missing plane 0.

Row 1 now has a known ordinary sum and one unknown contribution from plane 1 of group 0. The same trick recovers all the other planes.

This works if we also read the other group-0 data nodes in full for that component. Count the sectors on `10+6`.

| Source | Six planes | Four planes |
| --- | ---: | ---: |
| Other data in group 0 | 252 from node 6 | 4 each from nodes 4 and 8 |
| Remaining data | 8 × 42 | 7 × 1 |
| Parity | 6 × 42 | 4 × 1 |
| **Sectors** | **840** | **19** |

That gives **859 sectors**. Lose node 4 instead and the six-plane group has no other data member, so the count drops to 649. Across all ten data targets the mean is 815.8 sectors.

The direction of the extra terms matters. Regenerating a single parity shard normally reads all ten data shards. If parity repairs are frequent, compare this cost with `105` before choosing.

<details>
<summary>What happens with two or more failures?</summary>

The planner treats the two components separately. Two missing data nodes in distinct groups can use two selected planes when the reduced equations are invertible. If they collide, that component can use a full decode.

At 1 MiB each, nodes 0 and 1 need 1,544 sectors. Nodes 0 and 6 collide in the six-plane component.

A pair including a parity node takes a full read on this geometry. With three through six erasures both six-parity profiles can use ten whole survivors.

See the [repair volumes](docs/USAGE.md#how-much-will-i-read) for the difference between a specific pair and an average.

</details>

## 5. How does a wide stripe work?

At `64+16`, a conventional RS rebuild of a 1 MiB shard reads 64 MiB. Lynx's Wide-64 profile `230` (`TRANSPOSE_FLAT_T16`) reads **8 MiB and 704 KiB**. It still survives any 16 whole-shard erasures.

Arrange the 80 nodes in 16 groups. Group 3 contains data nodes 3, 19, 35 and 51, plus parity node 67. Each node has 16 equal planes.

Lose any member of group 3. Read the four surviving group members in full. From every other node, read only plane 3.

| Helpers | Count | Planes per helper | Planes read |
| --- | ---: | ---: | ---: |
| Same group | 4 | 16 | 64 |
| Other groups | 75 | 1 | 75 |
| **Total** | **79** | | **139** |

The volume is `139/16 = 8.6875` shards. With aligned 1 MiB shards and ordinary 4 KiB reads, each helper supplies one contiguous range. **All 79 survivors participate.** This matters if opening a request costs more than transferring the bytes.

### Why is one plane enough from most nodes?

Each parity check combines a weighted sum along one plane with a group sum in the other direction. Both sums include parity nodes. This gives a parity node the same repair pattern as a data node.

Keep the plane fixed at 3. Check 3 uses the weighted sum on plane 3 and the group-3 sum on plane 3. Only one symbol is missing, so solve for it first.

Check 7 still uses the weighted sum on **plane 3**, now entirely known. Its other term sums **plane 7 of group 3**. We read all four peers, so only the failed node's plane 7 is unknown.

<details>
<summary>Does including parity in its own checks make encoding circular?</summary>

For each position, arrange the unknown parity symbols in a 16-by-16 square. On the diagonal each equation contains just one unknown after the data terms are removed.

Every off-diagonal position `(p, t)` couples only to its mirror `(t, p)`. The encoder solves 16 one-variable equations and 120 two-variable systems. The [wide-stripe chapter](docs/math/03-wide-stripe-flat-t16-and-lean4.md) gives the coefficients and explains why the systems are invertible.

</details>

## 6. Where should the bytes live?

Physical placement answers three different questions. The first two choices below assign logical nodes to devices. The third changes the interpretation of sector offsets inside a shard.

### Can adjacent failures hit different local groups?

With equal-sized LRC groups, put the first data node of every group on the ring, then the second of every group, and so on. Follow them with local parities in group order and then globals. For the four-byte example the circular order is

```text
A  C  B  D  L0  L1  G0  G1  G2
```

Any five consecutive positions, even across the end, include both groups. Each group absorbs one loss, leaving at most three for the globals. For `l` equal groups and `r` globals, the same argument covers any circular burst of up to `l + r` nodes.

Use `lynx_lrc_interleaved` and apply the [ring mapping](include/lynx/lynx.h) when placing shards. The uneven `4, 3, 3` groups in `(10, 3, 3)` cannot use this layout.

### Can the same two drives be expensive on every wide stripe?

Two failed nodes in different Flat-T16 groups need 16.75 shards. Two in the same group need 60.625. With fixed placement, a difficult pair stays difficult for every stripe.

The optional `lynx_flat_t16_logical_to_physical_slot` mapping rotates the data within four banks of 16 drives using the stripe ID. It leaves parity drives fixed.

A physical pair shares a group at most once in 16 consecutive stripes, so its worst average is `(15 × 16.75 + 60.625) / 16 = 19.4921875` shards. An individual stripe can still cost 60.625.

### What if the same sector range is lost on every drive?

Flat-T16's optional `LYNX_LAYOUT_DIAGONAL_MDS` permutes plane positions and shifts sectors within the planes by bank. The same physical range now lands in different parts of the equations. The decoder groups damaged sectors by their logical offset within a plane and solves each offset separately.

At 1 MiB there are 256 sectors per drive. The layout protects a common contiguous burst of up to `floor(256 / 5) = 51` sectors on all 80 drives.

For scattered damage the [per-offset condition](docs/math/03-wide-stripe-flat-t16-and-lean4.md) matters. The same total number of bad sectors can have very different outcomes.

## 7. What do I save with the stripe?

Two stripes with ten data and six parity shards might use `105`, `106` or an LRC. Even knowing the number of local parities may leave several choices. **Save the self-describing 64-byte wire descriptor** in `info.wire` for the chosen shard size.

A reader can reconstruct the code from these bytes alone. Here are all 64 bytes for `10+6` Shared16 with 1 MiB shards and the default rotated layout. Read multi-byte integers least significant byte first.

```text
4c 59 4e 58 01 00 01 00 69 00 07 00 00 00 00 00
0a 00 00 00 06 00 00 00 00 00 00 00 10 00 00 00
00 00 10 00 00 00 00 00 1d 01 00 00 20 00 00 00
01 00 06 00 10 00 00 00 00 00 00 00 00 00 00 00
```

| Byte offsets | Meaning in this stripe |
| --- | --- |
| 0–15 | `LYNX` magic, wire format number, family 1, profile `0x69 = 105`, layout 7, zero layout parameter |
| 16–31 | `k = 10`, `r = 6`, `l = 0`, 16 planes |
| 32–47 | 1,048,576 bytes, field tag `0x11D`, extension parameter `0x20` |
| 48–63 | Generator tag `0x60001`, group tag 16, two reserved zero words |

At read time, `lynx_plan_from_wire` validates the descriptor and reconstructs the code. It cannot tell you which object the bytes belong to. Keep the object length, logical-to-device mapping, stripe ID, generation and any trusted digests in your own metadata.

For the next step, [run a repair](README.md#quick-start), [integrate a storage service](docs/USAGE.md), [follow the same arithmetic through SIMD](simd_details.md) or [check the recovery guarantees](math.md).
