# 4. Which losses can a local code survive?

[Chapter index](../../math_details.md) · [Previous — Wide stripes](03-wide-stripe-flat-t16-and-lean4.md) · [Next — Integrity](05-vtc-integrity-and-references.md)

Lose six shards in a stripe with ten data shards, three local parities and three global parities. Can you recover? It depends on **where the six losses fell**.

In profile `312` the ten data shards split into groups of four, three and three. Count a missing local parity with its own group. Each affected group can account for one loss by itself.

| Losses in group 0 | Group 1 | Group 2 | Globals lost | Global equations needed | Equations left | Recover all? |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 2 | 2 | 2 | 0 | 3 | 3 | Yes |
| 3 | 1 | 1 | 1 | 2 | 2 | Yes |
| 3 | 3 | 0 | 0 | 4 | 3 | No |

The first two patterns touch every group. In the third, the healthy group's XOR equation tells us nothing about the missing shards. This chapter explains how Lynx gets every recovery the remaining equations allow.

[Budget](#why-count-one-free-loss-per-group) · [Read costs](#which-helpers-should-pay-for-the-repair) · [Profile 300](#how-does-300-build-the-global-equations) · [Byte codes](#how-do-311-and-312-fit-three-checks-into-byte-arithmetic) · [Rank checks](#what-about-missing-global-parities) · [Ring placement](#can-placement-protect-every-contiguous-burst)

## Why count one free loss per group?

Write $`(k,\ell,r)`$ for the number of data shards, local groups and global parities. In the API these are `k`, `l` and `r`.

Each of the $`\ell`$ groups gets $`\lfloor k/\ell\rfloor`$ consecutive data nodes. The first $`k\bmod\ell`$ groups get one extra each.

Let $`D_g`$ be the data indices in group $`g`$, $`H_g=D_g\cup\{k+g\}`$ the group including its local parity, and $`P`$ the last $`r`$ nodes. For a single symbol position the equations are

```math
\begin{aligned}
X_{k+g}&=\sum_{i\in D_g}X_i,\\
X_{k+\ell+j}&=\sum_{i=0}^{k-1}C_{j,i}X_i .
\end{aligned}
```

Addition is XOR. Give the local parity a zero column in the global checks.

Pick one missing node in each affected group as a **pivot**. Its local equation expresses it in terms of the others. For each other missing node $`i`$ in that group, substitution leaves the column $`C_i+C_{\rm pivot}`$.

If the local parity is missing, use it as the pivot. Its column is zero, so the data columns are unchanged.

If a global parity is missing, it costs one of the available global equations. Equivalently, include its unit column among the unknowns.

For lost nodes $`I`$, the number of remaining unknowns in the latter convention is

```math
\Delta(I)=\lvert I\cap P\rvert+
\sum_g\max(0,\lvert I\cap H_g\rvert-1).
```

**Maximal recoverability** (MR, also called partial MDS here) means the reduced columns are independent whenever $`\Delta(I)\le r`$. Above that limit there are more unknowns than equations for this topology. A particular requested node can still be determined, for instance by an intact local equation.

Every set of $`r+1`$ losses touches at least one group, so its excess is at most $`r`$. Lose one data shard, its local parity and all globals and the data value is unconstrained. This proves $`d_{\min}=r+2`$.

## Which helpers should pay for the repair?

For one data loss the cheapest read in bytes is usually the rest of its group. Locality can be expensive if even one member is across a metered link.

In the [four-byte example](../../codec_details.md#2-what-if-two-neighbors-fail), node 0 is missing. Price node 1 at 100 per byte and the rest at 1.

With 64-byte shards the local equation reads nodes 1 and 4 for a cost of 6,464. Eliminating node 1 with a global check leaves nodes 2, 3, 4 and 6 for **256**.

The [planner](../../src/profiles/lrc/lrc_active.cpp) tries local XOR where available. It also reduces the check matrix on unavailable columns and checks that each requested unknown can be isolated. Extra independent rows let it eliminate survivors, trying slow and high-cost sources first.

For `LYNX_MIN_COST` the score sums price times shard bytes over distinct helpers. A single [resident range covering a whole shard](../USAGE.md#how-do-i-choose-helpers) makes that helper free. Partial caching can reduce the eventual physical reads without changing the score.

Among feasible alternatives the planner prefers fewer slow reads, then a smaller score, then fewer bytes. This is a comparison of candidate plans, with no guarantee of a global optimum over all helper sets.

## How does 300 build the global equations?

Profile `300` supports $`1\le\ell\le k`$, $`1\le r\le4`$ and $`k+\ell+r\le256`$, subject to the field limits below. Let $`d=\lceil k/\ell\rceil`$. The [profile selector](../../src/wire/lynx_wire.cpp) uses the first matching case.

| Condition | Base size $`Q`$ | Degree $`m`$ | Symbol | $`\gamma`$ | $`\eta`$ |
| --- | ---: | ---: | ---: | --- | --- |
| $`d\le15,\ \ell\le14,\ r\le2`$ | 16 | 2 | 1 byte | `0x02` | `0x98` |
| $`d\le15,\ \ell\le14,\ 3\le r\le4`$ | 16 | 4 | 2 bytes | `0x0104` | `0x0098` |
| $`d\le255,\ \ell\le254,\ r\le2`$ | 256 | 2 | 2 bytes | `0x0104` | `0x0002` |

The symbol field $`F=\mathbb F_{Q^m}`$ uses the byte polynomial `0x11D` and, for two bytes, $`u^2+u+\mathtt{20}`$ with hexadecimal constant `0x20`. A stripe with four global checks needs the middle row. If its groups are too large, this profile cannot represent it.

Use the group number $`g`$ and zero-based position $`i`$ within it. Put $`x_i=\eta^i`$ for data and $`x=0`$ for a local parity.

Pack the first $`r`$ powers of the point into one weight $`v(x)`$. Each row $`0\le j\lt r`$ uses that weight as follows.

```math
\begin{aligned}
v(x)&=\sum_{t=1}^{r}\gamma^{t-1}x^t,\\
M_j(a,v)&=a^{(Q^j-1)/(Q-1)}v^{Q^j}.
\end{aligned}
```

The column $`M(a,v)`$ begins with $`v,av^Q`$ when there are at least two checks. Give each group its own multiplier $`a=\gamma^g`$ and reserve the next one for the globals.

Normalize the global columns to the identity. This gives the check column $`C^{(g)}_i`$ for position $`i`$ in group $`g`$.

```math
\begin{aligned}
W_{:,c}&=M(\gamma^\ell,\gamma^c),\quad 0\le c\lt r,\\
C^{(g)}_i&=W^{-1}M(\gamma^g,v(x_i)).
\end{aligned}
```

### Why does the sum-rank construction survive elimination?

For up to $`r`$ columns and $`r`$ rows, the generalized Moore rank criterion for [linearized Reed–Solomon codes](05-vtc-integrity-and-references.md#references) asks for two properties.

1. Within each class the weights are independent over $`\mathbb F_Q`$.
2. The multipliers represent distinct conjugacy classes for the map $`x\mapsto x^Q`$. Two nonzero multipliers are conjugate here if their ratio is a $`(Q-1)`$-st power.

**Within a group**, $`M(a,\cdot)`$ is linear over $`\mathbb F_Q`$. Subtracting a pivot at point $`y`$ leaves weights $`v(x_i)-v(y)`$. For $`s`$ remaining unknowns, look at the first $`s`$ coefficients in the independent powers $`1,\gamma,\ldots,\gamma^{r-1}`$.

```math
\begin{aligned}
&\det [x_i^t-y^t]_{1\le t,i\le s}\\
&\quad=\prod_{i=1}^s(x_i-y)
 \prod_{1\le i\lt j\le s}(x_j-x_i).
\end{aligned}
```

This is the Vandermonde determinant on the pivot and the other points, expanded after subtracting the pivot column. The points are distinct in the base field, including zero. In the global class the weights are directly a subset of the independent powers of $`\gamma`$.

**Across groups**, the norm of the primitive element $`\gamma`$ has order $`Q-1`$. There are $`\ell+1\le Q-1`$ classes, with pairwise distinct norms $`(\gamma^g)^{(Q^m-1)/(Q-1)}`$.

The criterion gives full rank for the global class alone, so $`W`$ is invertible. It also gives rank $`\Delta(I)`$ for the reduced checks. Multiplication by $`W^{-1}`$ preserves it.

## How do 311 and 312 fit three checks into byte arithmetic?

For three globals, profile `300` uses two-byte symbols. If there are just two or three groups, Lynx can choose a smaller set of points very carefully. Profiles `311` and `312` use one byte per symbol for the whole stripe.

| Profile | Data shards | Local groups | Global parities | Full parent code |
| --- | --- | ---: | ---: | --- |
| `311` | 2–20 | 2 | 1–3 | Ten data per group and three globals |
| `312` | 3–21 | 3 | 1–3 | Seven data per group and three globals |

Both use $`B=\mathbb F_{16}`$ inside $`F=\mathbb F_{256}`$. The labels below are **decimal byte values** in the `0x11D` representation.

A label belongs to $`B`$ exactly when $`t^{16}=t`$. Multiplication is field multiplication, so, for example, $`215\cdot79=10`$.

A difference between two points on a curve is called a chord here. Adding the point at zero represents the local parity. After eliminating a local pivot, every remaining unknown in its group contributes a chord from that pivot.

### Why can 311 swap two rows?

At the first position, group 0 uses the column $`(128,66,20)^{\mathsf T}`$ and group 1 uses $`(128,20,66)^{\mathsf T}`$. The same interchange works at all ten positions. That is why the [implementation](../../src/profiles/lrc/lrc_active.cpp) only stores three arrays of ten bytes.

In a different basis these columns have a simple shape.

```math
\begin{aligned}
p(t)&=(t,t^2,t^3)^{\mathsf T},\\
q(t)&=p(t)+(0,0,153t+137t^2)^{\mathsf T}.
\end{aligned}
```

Three chords from the same pivot on either curve give a Vandermonde determinant on four distinct points. For two chords from one group and one from the other, undo the first group's shear. The lone chord then has a third coordinate outside $`B`$, because $`137\notin B`$ multiplies a nonzero difference of squares.

The first two chords lie in $`B^3`$ and their first two coordinates have nonzero determinant. The component outside $`B`$ therefore survives in the three-column determinant. This handles the mixed case.

#### Reconstruct the 30 constants or combine a pair of data symbols

Apply $`W^{-1}`$ to the two curves. The matrix $`W`$ has determinant 121. The shear fixes the first column and exchanges the other two.

```math
W=\begin{pmatrix}1&1&1\\54&25&25\\67&197&145\end{pmatrix}.
```

In table order the points are `214, 78, 146, 221, 10, 153, 147, 1, 69, 79`. For example, apply $`W`$ to the first stored column $`(128,66,20)^{\mathsf T}`$. This gives $`(214,215,1)^{\mathsf T}=p(214)`$.

For a pair of stored columns $`(A,B',C)^{\mathsf T}`$ and $`(A,C,B')^{\mathsf T}`$, take data bytes $`x,y`$, put $`s=x+y`$ and $`d=B'+C`$. The three contributions are $`As,\ B's+dy,\ B's+dx`$. This identity uses four field products with one shared term.

### How does 312 keep three groups apart?

With three groups there can be **one chord from each**. Their first two coordinates might line up. Lynx chooses the points so a component of the determinant lies in a set that excludes zero.

Divide a chord between distinct points $`t,u`$ in group $`g`$ by $`t+u`$. Before the change of basis, the normalized column has the form

```math
(1,\ t+u+b_g,\ z+\eta a_g)^{\mathsf T},\quad z\in B.
```

Use $`\eta=3\notin B`$. The tags are $`a=(0,1,214)`$, with shifts $`b=(79,0,0)`$. For each group $`g`$, let $`s_g`$ be the sum of the other two tags.

For example, $`s_0=1+214=215`$, giving $`s=(215,214,1)`$. Every allowed point in group $`g`$ satisfies $`s_g t\in H`$ for the additive subgroup

```math
H=\{0,1,214,215,78,79,152,153\}.
```

Expand the determinant in the basis $`1,\eta`$. The coefficient of $`\eta`$ is

```math
\sum_{g=0}^2 s_g(t_g+u_g+b_g)\in 10+H.
```

The point terms lie in $`H`$, and the shifts contribute $`215\cdot79=10\notin H`$. So the coefficient cannot vanish.

With two chords from the same pivot and one from another group, the first two have different second coordinates and the third has a different tag. With three from one pivot, the Vandermonde argument applies again.

#### Reproduce all 63 bytes of the 312 coefficient table

In group $`g`$ take the following column, then multiply by $`W^{-1}`$. The same point zero still gives the zero column for local parity.

```math
p_g(t)=\begin{pmatrix}
t\\t^2+b_gt\\A_gt^3+f_gt^2+(e_g+\eta a_g)t
\end{pmatrix}.
```

Here $`W`$ has determinant 79.

```math
W=\begin{pmatrix}0&0&1\\1&1&123\\78&1&4\end{pmatrix}.
```

| Group | $`A_g`$ | $`f_g`$ | $`e_g`$ | Points in order |
| ---: | ---: | ---: | ---: | --- |
| 0 | 215 | 221 | 221 | 214, 215, 1, 147, 69, 68, 146 |
| 1 | 146 | 153 | 0 | 215, 1, 214, 221, 10, 220, 11 |
| 2 | 79 | 152 | 69 | 1, 214, 215, 78, 79, 152, 153 |

Concatenate the groups in each row of the resulting matrix to get `kMr3`.

## What about missing global parities?

The curve arguments explain the chord determinants. To check the **stored code**, include a unit column for each missing global parity after normalization. In the curve basis those are columns of $`W`$.

The [Lean results](../../proofs/transposed_parity_mds/README.md) concern the symbolic curve arguments. The concrete columns and the choice of global basis can also be checked directly by finite enumeration.

For each nonempty erased set with $`\Delta\le r`$, take the first erased member of each affected group as pivot, form all remaining differences, append the lost global columns and check rank $`\Delta`$. The following counts include patterns recoverable by local XOR alone.

| Profile and data groups | One global | Two globals | Three globals |
| --- | ---: | ---: | ---: |
| `311` · 10 + 10 | 1,607 | 11,520 | 64,401 |
| `312` · 7 + 7 + 7 | 8,261 | 58,103 | 316,197 |

All these patterns have full reduced rank. Across all supported widths and all three global counts the totals are 367,043 for `311` and 1,679,963 for `312`. For `300` the same check covers 2,264 patterns at `(12,2,2)`, 106,623 at `(16,2,4)` and 69,488,895 at `(32,4,4)`.

### How can I check the counts independently?

Let $`m_g=\lvert H_g\rvert`$, including local parity. A group contributes either no losses, one of $`m_g`$ free losses, or $`j`$ losses costing $`j-1`$ units. Multiply these counting polynomials and include one factor for each global.

```math
\begin{aligned}
F_g(x)&=1+m_g+\sum_{j=2}^{m_g}\binom{m_g}{j}x^{j-1},\\
F(x)&=(1+x)^r\prod_g F_g(x).
\end{aligned}
```

Sum the integer coefficients of degrees 0 through $`r`$, then subtract one for the empty pattern. This checks the size of the enumeration.

Rank still needs field arithmetic. See the [LRC tests](../../tests/lrc/) for executable checks on the codecs.

**Shorter stripes** take the first columns of each group, setting unused parent data to zero. The reduced columns are a subset of the parent's possibilities.

**Fewer globals** retain the first $`r`$ rows. Treat the other $`3-r`$ globals as erased in the parent, giving total excess $`\Delta+3-r\le3`$.

## Can placement protect every contiguous burst?

When $`\ell\mid k`$, let $`d=k/\ell`$. With `LYNX_LAYOUT_CIRCULAR_INTERLEAVED`, data position zero of each group comes first, then position one, and so on. Place the local parities in group order and finish with the globals.

Every parity stays at its logical index. A data node $`0\le i\lt k`$ moves to ring position

```math
\pi(i)=(i\bmod d)\ell+\lfloor i/d\rfloor.
```

For `(4,2,3)` the ring holds logical nodes `0 2 1 3 4 5 6 7 8`. Lose `7 8 0 2 1` across the wrap. The stripe survives because the losses cost two globals plus one excess in group 0.

Delete any global positions from a circular window of $`\ell+r`$ failures. At least $`\ell`$ consecutive entries remain in the repeating group order, so every group is touched and $`\Delta=r`$.

One more failure exceeds the budget under **any** placement. A shorter burst fits inside a protected window.

Use `lynx_lrc_logical_to_ring_slot` or the `position` field from `lynx_node_info` to place the shards. Keep logical indices in codec calls. See the [layout proof](../../proofs/transposed_parity_mds/README.md) and [error correction rules](05-vtc-integrity-and-references.md) for the limits of these guarantees.
