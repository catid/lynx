# 6. Which six-parity code fits the repair?

[Chapter index](../../math_details.md) · [Previous — Integrity](05-vtc-integrity-and-references.md) · [Five-minute guide](../../math.md)

A `10+6` stripe with 1 MiB shards loses data node 0. Shared16 reads **896 sectors** and Flat64 reads **859**. If parity node 10 fails instead, the first cost stays at 896 and the second rises to **2,560**.

Both codes recover from any six missing nodes. Shared16 pairs symbols on **all** nodes to let a reader skip most of a shard. Flat64 adds the cross-plane terms to **parity**.

| Profile | Data count | Planes per shard | Shard size in bytes |
| --- | --- | --- | --- |
| `105` · `SHARED16_R6` | 6–18 | 16 equal | Positive multiple of 2,048 |
| `106` · `FLAT64_R6` | 6–24 | Six in one component, four in the other | Multiple of 512, at least 4,096 |

[Shared checks](#how-are-the-six-ordinary-checks-built) · [Shared16](#how-can-shared16-skip-two-helpers) · [Flat64](#why-does-flat64-use-two-plane-sizes) · [Rank](#why-can-any-six-nodes-fail) · [Evidence](#what-do-the-tests-cover)

## How are the six ordinary checks built?

At one offset in one plane, let $`F=\mathbb F_{256}`$ with polynomial `0x11D`. Both profiles start from a six-row check matrix $`H=[G\mid I_6]`$ over $`F`$. The width $`K`$ of $`G`$ depends on the construction.

- Flat64 uses $`K=k`$.
- Shared16 uses the smallest of 10, 14 and 18 at least as large as $`k`$. Set the omitted **stored** data nodes $`k,\ldots,K-1`$ to zero. API parity node $`k+p`$ becomes node $`K+p`$ for pairing and arithmetic.

The [plan builder](../../src/profiles/clay_r6/clay_r6_engine.cpp) computes $`G`$ once. Every six columns of $`H`$ are independent. Coupling planes changes the equations, so the complete code needs a [separate check](#why-can-any-six-nodes-fail).

### What makes ten inputs special?

For $`K\le10`$, assign data labels $`0,\ldots,K-1`$ and parity labels $`10,\ldots,15`$. Even a six-input Flat64 stripe starts parity at **label 10**. Give each label a Vandermonde column.

```math
\begin{aligned}
v(c)&=(1,c,c^2,c^3,c^4,c^5)^{\mathsf T},\\
V_D&=[v(0)\ \cdots\ v(K-1)],\\
V_P&=[v(10)\ \cdots\ v(15)],\\
G&=V_P^{-1}V_D.
\end{aligned}
```

Any six different labels give an invertible matrix. At $`K=10`$, adding field element 1 exchanges the members of each adjacent pair of labels, including the parity labels. Translating a polynomial preserves its degree, so translating the labels preserves the check space.

The result is a useful symmetry. If an even-numbered parity row weights an adjacent data pair by $`(a,b)`$, the next row weights it by $`(b,a)`$. The sum of the two outputs needs only $`(a+b)`$ times the sum of the inputs.

#### How do 60 entries turn into 20 constant products?

Take the ten input bytes $`x_0,\ldots,x_9`$. Define $`y_j=x_{2j+1}`$ and $`s_j=x_{2j}+y_j`$. Let $`Y`$ and $`W`$ sum the first four $`y_j`$ and $`s_j`$ respectively.

These are XORs. Read each entry in this table as a decimal field byte.

| Pair $`m`$ | Five coefficients $`A_{m,j}`$ | $`b_m`$ | $`i_m`$ |
| ---: | --- | ---: | ---: |
| 0 | 129, 175, 210, 254, 3 | 22 | 1 |
| 1 | 191, 98, 6, 223, 5 | 104 | 2 |
| 2 | 191, 76, 85, 160, 7 | 126 | 3 |

```math
\begin{aligned}
P_{2m} &=\sum_{j=0}^4 A_{m,j}s_j+b_mY\\
       &\quad +y_0+y_4+y_{i_m},\\
P_{2m+1} &=P_{2m}+b_mW+s_0+s_4+s_{i_m}.
\end{aligned}
```

Five products with $`s_j`$ and two with $`b_m`$ give seven per pair. The term $`191s_0`$ occurs twice, so `xorsym_20mul_10to6` can share it. That gives $`3\cdot7-1=20`$ for the outer transform.

Coupling, XORs, loads and stores are separate work.

For repair and decoding, the engine tests the actual reduced matrices for suitable pairings. Two or three seven-product pairs can supply four or six rows when that test succeeds. A general matrix product handles the other cases.

### What happens above ten inputs?

Jeff Reid's augmented self-reciprocal Reed–Solomon construction uses the first five parity bytes as the remainder of $`x^5D(x)`$ modulo $`g(x)`$. With $`\alpha=\mathtt{02}`$ and decimal coefficients 206 and 230,

```math
\begin{aligned}
D(x)&=\sum_{j=0}^{K-1}D_j x^{K-1-j},\\
g(x)&=\prod_{i=-2}^{2}(x+\alpha^i)\\
&=x^5+206x^4+230x^3\\
&\quad +230x^2+206x+1,\\
C(x)&=x^5D(x)+\sum_{p=0}^{4}P_p x^p,\\
P_5&=C(\alpha^3).
\end{aligned}
```

The first five checks say $`C`$ vanishes at five consecutive powers. The sixth stores its value at the next power, $`\alpha^3=8`$.

The palindromic coefficients let a feedback register share two products per input byte. A Horner accumulator uses one more. Omitting its initial multiplication by zero gives $`3K+4`$ products including finalization.

Why is this MDS? If the sixth parity is among the losses, the first five checks can solve for the other five. Otherwise all six consecutive evaluations are known.

Each unknown coefficient of $`x^j`$ contributes a Vandermonde column on $`\alpha^j`$ scaled by $`\alpha^{-2j}`$. The exponents here are distinct modulo 255.

See the [SIMD guide](../../simd_details.md) for how a backend evaluates these byte transforms.

## How can Shared16 skip two helpers?

Number the planes $`t=x+4y`$ with $`0\le x,y\lt4`$. Group $`g`$ contains nodes $`4g,\ldots,4g+3`$.

Use $`x`$ in even groups and $`y`$ in odd groups. As in [Clay101](02-clay-shared16-and-layouts.md#which-symbols-form-a-pair), exchange a node's position in its group with the selected plane digit.

### What does a pair store?

Use two-byte symbols in $`E=F[z]/(z^2+z+a)`$. The constant is `0x20` at $`K=10`$ and `0x2B` at $`K=14,18`$. Write $`A,B`$ for stored symbols and $`A',B'`$ for the mixed values used in $`H`$.

```math
\begin{aligned}
A'&=A+z(A+B),\\
B'&=B+z(A+B).
\end{aligned}
```

The two outputs sum to $`A+B`$, so applying the same transform twice restores the inputs. A fixed point stays unchanged. For $`u,v\in F`$, multiplying $`u+zv`$ by $`z`$ produces $`av+z(u+v)`$ with one byte multiplication.

Sometimes one stored value and the other mixed value are already known. If they are $`A`$ and $`B'`$, form $`U=B'+A=(1+z)(A+B)`$. Since $`z(1+z)=a`$, the other two values follow.

```math
B=A+(z/a)U,\qquad A'=U+B .
```

The encoder uses this case where a group contains both data and parity. A shortened node has stored value zero and can still contribute a nonzero mixed symbol.

### Follow node 0 on a full 10+6 stripe

Group 0 uses columns. Fix $`x=0`$ and work through the four values of $`y`$.

At each plane the decoder treats all four **mixed** group-0 values as unknown. Two spare checks let it treat nodes 10 and 11 in the other column group as unknown too.

| Helpers | Stored planes per helper | Why |
| --- | ---: | --- |
| 1, 2, 3 | 4 | Column 0 supplies the stored halves of the failed node's pairs. |
| 4–7, 12–15 | 4 | Pairing changes the row, staying in column 0. |
| 8 | 8 | Column 0 and the companion column 1 supply the terms for node 9. |
| 9 | 4 | Its column 0 pairs with column 1 on node 8. |
| 10, 11 | 0 | The two spare checks cover these nodes. |

Ten mixed survivors suffice for the six-column solve. In each row the group-0 diagonal gives one stored symbol of node 0. Each other recovered mixed value, together with its known stored half, gives a missing symbol by division by $`z`$.

There are 12 quarter reads and one half read, or $`56/16=3.5`$ shards. The same count holds for any single data or parity target at this width.

The [all-helper lower bound](01-distributed-storage-repair-io.md) is 2.5 shards. The bound for the 13 helpers actually used is 3.25.

<details>
<summary>Change the failed position, width or layout</summary>

Let the failed position be $`u`$ in its group. Choose a different group using the same digit.

In that partner group omit positions $`u\oplus2`$ and $`u\oplus3`$. Read digit values $`u`$ and $`u\oplus1`$ from position $`u`$, and digit $`u`$ from position $`u\oplus1`$.

In a third group sharing the digit, position $`u`$ supplies its entire shard. All other participating survivors supply digit $`u`$ only. Skipping virtual nodes can give a shortened stripe different costs by target.

The default `LYNX_LAYOUT_SHARED_ROTATE` orders the plane grid with `kUw64` for planes of at least 4 KiB. In the engine's table order $`(v,w)`$, XOR both coordinates with the helper's position and exchange them for an odd group. A single repair then has at most two runs per helper before device splitting.

For shorter planes, `kAw32` gives pairs $`(a,w)`$ expanded to $`(2a,w)`$ and $`(2a+1,w)`$ before that mapping. At 32 KiB per shard, two planes fit one sector.

The 56 logical planes cost 36 sectors. At 64 KiB, 256 KiB and 1 MiB they cost 56, 224 and 896 sectors. For other sizes [round each helper's ranges](01-distributed-storage-repair-io.md#when-do-the-byte-counts-agree).

</details>

### What if two nodes fail together?

The planner can solve for both targets using a common set of planes. At `10+6` with 1 MiB shards and the default layout, the 120 unordered pairs fall into three classes. The digit is the row or column used by the group.

| Failed positions | Example | Pairs | Sectors of 4 KiB | Shards read |
| --- | --- | ---: | ---: | ---: |
| Same digit, different positions | 0, 1 | 48 | 1,536 | 6 |
| Different digits | 0, 4 | 64 | 1,568 | 6.125 |
| Same digit and position in two groups | 0, 8 | 8 | 2,560 | 10 |

With both nodes missing at the same position on the same axis, each would need the other to supply companions. The plan uses ten complete survivors. Averaging all three rows with their pair counts gives $`760/120=6\tfrac13`$ shards.

## Why does Flat64 use two plane sizes?

Six equal planes cannot fill a power-of-two shard in whole sectors. Flat64 encodes **two independent components**, each with six parity nodes.

Six planes of length $`L_6`$ and four of length $`L_4`$ together cover every byte. The lengths can coincide, as they do at 40 KiB.

```math
S=6L_6+4L_4.
```

| Shard size | $`L_6`$ | $`L_4`$ | Both sector-aligned? |
| --- | ---: | ---: | --- |
| 32 KiB | 4 KiB | 2 KiB | No |
| 40 KiB | 4 KiB | 4 KiB | Yes |
| 64 KiB | 8 KiB | 4 KiB | Yes |
| 128 KiB | 20 KiB | 2 KiB | No |
| 256 KiB | 40 KiB | 4 KiB | Yes |
| 512 KiB | 84 KiB | 2 KiB | No |
| 1 MiB | 168 KiB | 4 KiB | Yes |

<details>
<summary>Compute the split for any supported shard size</summary>

`clay_r6_split_flat64_sizes` tries $`L_4=4096`$ and then $`L_4=2048`$ bytes. Accept the first for which $`S-4L_4`$ is a positive multiple of $`6\cdot256`$. Divide the remainder by six for $`L_6`$.

Otherwise write $`m=S/512`$. Pick $`b\in\{1,2,3\}`$ congruent to $`2m`$ modulo 3. Put $`a=(m-2b)/3`$.

Both are positive integers because $`m\ge8`$. Then $`L_6=256a`$ and $`L_4=256b`$ solve the size equation. For example, at 4 KiB the lengths are 512 and 256 bytes.

</details>

### How does one parity plane reveal all the data planes?

Consider one component with $`a`$ planes, $`a=6`$ or $`4`$. Data node $`j`$ belongs to group $`j\bmod a`$. Let $`X_{j,t}`$ be the symbol in plane $`t`$.

First take the ordinary weighted parity sum. For $`p\lt a`$ add a term that looks at plane **$`p`$** in group **$`t`$**, including the diagonal.

```math
\begin{aligned}
T_{p,t}&=\begin{cases}
\theta\displaystyle\sum_{j\bmod a=t}X_{j,p},&p\lt a,\\
0,&p\ge a,
\end{cases}\\
P_{p,t}&=\sum_j G_{p,j}X_{j,t}+T_{p,t}.
\end{aligned}
```

The multiplier $`\theta`$ is the residue of $`z`$ modulo the indicated polynomial. Constants in the table are hexadecimal field bytes.

| Data count | Modulus | Six-plane constant | Four-plane constant |
| --- | --- | --- | --- |
| 6–10 | $`z^2+z+c`$ | `0x20` | `0x20` |
| 11–16 | $`z^2+z+c`$ | `0x2B` | `0x60` |
| 17–24 | $`z^4+z^3+z^2+c`$ | `0x06` | `0x06` |

Suppose data node $`f`$ fails. Put $`g=f\bmod a`$.

Read plane $`g`$ from all remaining data and the first $`a`$ parity nodes. Also get every other plane from the surviving data in group $`g`$. Cancel all known terms to obtain

```math
G_{p,f}X_{f,g}+\theta X_{f,p}=b_p,\qquad 0\le p\lt a.
```

At $`p=g`$ the coefficient $`G_{g,f}+\theta`$ is nonzero because $`\theta\notin F`$. Solve once for $`X_{f,g}`$, then for the rest by substitution.

These equations recover data. Rebuilding a single parity uses all $`k`$ data shards.

### Where do the 859 sectors come from?

If $`h`$ other data nodes share the failed group, $`h`$ send the full component, $`k-1-h`$ send one plane, and $`a`$ parity nodes send one plane. The total is $`[ah+(k-1-h)+a]L_a`$ bytes.

At `10+6` with 1 MiB per shard, node 0 has one peer in the six-plane component and two in the four-plane component. Thus $`20\cdot42+19\cdot1=859`$ sectors. Nodes 4 and 5 have no six-plane peer.

| Lost data node | Six-plane sectors | Four-plane sectors | Total |
| --- | ---: | ---: | ---: |
| 0, 1, 8 or 9 | 840 | 19 | 859 |
| 2, 3, 6 or 7 | 840 | 16 | 856 |
| 4 or 5 | 630 | 19 | 649 |

The mean over ten data targets is **815.8 sectors**. The [benchmark](../BENCHMARKS.md#which-106-code-should-i-time) times a specific target. Include the six parity targets at 2,560 each and the uniform all-node mean rises to 1,469.875 sectors.

### How much do two failed data nodes share?

For two different groups, read both group planes from partial helpers and full components from surviving data in those groups. Four equations involving the two failed rows and two selected planes determine the four crossing symbols when the reduced matrix is invertible. The remaining symbols follow as in single repair.

A component falls back to a full solve if the groups coincide or the matrix is singular. Compute each component independently. At 1 MiB per shard, the schedules give the following **4 KiB sector counts**.

| Missing data | `10+6` | `16+6` | `18+6` | `24+6` |
| --- | ---: | ---: | ---: | ---: |
| 0, 1 | 1,544 | 2,400 | 2,576 | 3,432 |
| 0, 2 | 1,542 | 2,400 | 2,574 | 3,432 |
| 0, 6 | 2,550 | 4,080 | 4,590 | 6,120 |
| 0, 12 | No data node 12 | 4,096 | 4,608 | 6,144 |

Nodes 0 and 6 collide only modulo 6. Nodes 0 and 12 collide in both components. A pair including parity also uses a full decode.

## Why can any six nodes fail?

Knowing that $`H`$ is MDS settles a plane with no coupling. A failed drive takes a stored value from **every** plane, including just one side of some pairs. The [rank tests](../../tests/clay_r6/test_clay_r6.cpp) use two different reductions to check the extra dependencies.

Let $`E`$ index the six lost nodes and $`J`$ the survivors. Invert $`H_E`$ and put $`R=H_E^{-1}H_J`$. Smaller erasure sets extend to a six-node set by temporarily ignoring more survivors.

### Shared16 — which pairs depend on each other?

For mixed symbols $`C`$ the outer equations read $`C_E=RC_J`$ on each plane. The difficult pairs have one lost endpoint $`e`$ and one surviving endpoint $`j`$. The stored symbol $`A_j`$ is known. Applying the involution in reverse gives

```math
\begin{aligned}
A_j&=(1+z)C_j+z C_e,\\
C_j&=\frac{A_j}{1+z}+\frac{z}{1+z}C_e .
\end{aligned}
```

Use one variable for the mixed value on the erased side of each such pair. Substituting the second expression into the outer equations creates a dependency only where an erased endpoint and another pair's surviving endpoint lie on the same plane.

More precisely, let $`t_i`$ and $`u_i`$ be the erased and surviving plane indices of pair $`i`$. The coefficient from pair $`j`$ into equation $`i`$ is

```math
M_{ij}=[i=j]+[t_i=u_j]\,R_{e_i,h_j}\frac{z}{1+z}.
```

Here $`h_j`$ is the survivor column of pair $`j`$. The scalar factor equals $`1+z/a`$. A single pair has distinct planes, so its diagonal is one.

The dependency graph splits into strongly connected components. Ordering them gives a block triangular matrix.

Check the determinant of each nontrivial diagonal block over the quadratic field. Once these variables are known, the outer equations recover the other erased mixed symbols and the involution recovers the stored values.

The three parent widths cover the shortened stripes. Setting an omitted stored coordinate to a known zero adds no new unknowns.

### Flat64 — what does transposing the group sums cost?

Work on one component. Collect the groups with at least one erased data node into a set $`A`$. For group $`g\in A`$ and plane $`t`$, put $`Y_{g,t}`$ equal to the sum of its erased data symbols on that plane.

The twist from missing data is zero on planes outside $`A`$, so solve those planes with $`H_E^{-1}`$ first. On the remaining planes, keep only the square submatrix of $`Y`$ indexed by $`A`$.

Sum the solved data rows by group. For $`g,p\in A`$, the reduced system uses the following matrix $`B`$.

```math
\begin{aligned}
B_{g,p}&=\sum_{\substack{e\in E,\ e\lt k\\ e\bmod a=g}}
   (H_E^{-1})_{\mathrm{pos}_E(e),p},\\
\mathcal L(Y)&=Y+\theta B Y^{\mathsf T}=Z .
\end{aligned}
```

$`Z`$ contains known contributions. With no missing data, there is no reduced solve. Otherwise the test computes

```math
\det\mathcal L=\det(I+\theta B)\,
              \det(I+\theta^2\textstyle\bigwedge^2 B).
```

The second matrix uses the two-by-two minors of $`B`$. Even at six active groups the two determinants have sizes at most 6 and 15. Neither calculation requires $`B`$ itself to be invertible.

<details>
<summary>Why do the two determinants suffice?</summary>

Over a splitting field, choose $`P`$ with $`T=P^{-1}BP`$ upper triangular. Substitute $`Y=PXP^{\mathsf T}`$ and apply the inverse change to the output. The map becomes $`X\mapsto X+\theta TX^{\mathsf T}`$.

Process unordered pairs of indices in decreasing order of their sum. Strictly upper triangular entries contribute only terms with a larger index sum, already processed. Write $`\lambda_i=T_{ii}`$.

- A diagonal entry has coefficient $`1+\theta\lambda_i`$.
- Each off-diagonal pair $`(i,j),(j,i)`$ gives a two-by-two block of determinant $`1+\theta^2\lambda_i\lambda_j`$.

The products are exactly the two factors above, since the second exterior power has diagonal entries $`\lambda_i\lambda_j`$ for $`i\lt j`$. Solving the group sums then fixes each twist, leaving ordinary plane solves.

</details>

## What do the tests cover?

For `10+6`, `test_exhaustive_8008_mds` reconstructs real payloads for all $`\binom{16}{6}=8{,}008`$ six-loss patterns on **each** profile. It uses 2 KiB shards on `105` and 4 KiB on `106`.

The rank checks cover the following disjoint sets of six-node patterns.

| Profile | Widths checked | Patterns |
| --- | --- | ---: |
| `105` | Parents with 10, 14 and 18 data nodes | 181,364 |
| `106` | Each data count from 6 to 10 | 18,656 |
| `106` | Each data count from 11 to 16 | 225,709 |
| `106` | Each data count from 17 to 24 | 2,384,418 |

Flat64 needs every width because the generator and the assignment of nodes to groups matter together. At `24+6` alone there are 593,775 cases. The [certificate digests](../../math_details.md#six-loss-rank-certificates) cover overlapping selections of these tests.

Run `ctest --test-dir build -R clay_r6 --output-on-failure` after building the tests. See [the timing guide](../BENCHMARKS.md) to compare CPU time with the cost of transferring these reads.
