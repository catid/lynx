# 3. Why do 79 helpers send less than nine shards?

[Chapter index](../../math_details.md) · [Previous — Clay101](02-clay-shared16-and-layouts.md) · [Next — Local codes](04-lrc-sumrank-and-cauchy.md)

Lose data node 3 on an 80-drive stripe. Read data nodes 19, 35 and 51 and parity node 67 in full. With 1 MiB shards, that is four whole MiB plus 75 reads of 64 KiB for **plane 3 only** on the other drives.

That plan costs $`4+75/16=139/16=8.6875`$ shards. Losing parity 67 instead gives the same cost. The reason is that the parity equations treat all five nodes in group 3 alike.

[Equation](#what-is-transposed) · [Single repair](#how-does-the-first-plane-unlock-the-rest) · [MDS proof](#why-can-any-16-nodes-disappear) · [Pairs](#what-if-two-drives-fail) · [Bursts](#what-if-every-drive-loses-the-same-sectors) · [Lean](#which-claims-does-lean-check)

## What is transposed?

Profile `230` (`LYNX_PROFILE_TRANSPOSE_FLAT_T16`) stores 64 data shards and 16 parity shards. Each has 16 planes of equal length. Work with one 16-byte symbol from the same offset in each plane. The [field implementation](../../src/profiles/cyclic/cyclic_gf.cpp) uses

```math
K=F[z]/(z^{16}+z^3+z+\mathtt{06}).
```

The base field $`F=\mathbb F_{256}`$ uses `0x11D`. Set $`\gamma=1+z`$ in the extension field $`K`$.

Stack the symbols as a matrix $`X\in K^{80\times16}`$. Write a node's internal index as $`c=16a+g`$, where $`a`$ is its bank and $`g`$ its group.

| Role | API node | Internal index | Bank |
| --- | --- | --- | --- |
| Parity | `64 + p` | $`p`$ | 0 |
| Data | `i` | $`16+i`$ | 1–4 |

There are five nodes in each group $`g=c\bmod16`$. Let $`U_{g,c}`$ be 1 for members of group $`g`$ and 0 otherwise. The product $`UX`$ sums the symbols in each group, plane by plane.

The [plan constructor](../../src/profiles/cyclic/transpose_flat_t16.cpp) builds the check matrix $`V=[I_{16}\mid C]`$ over $`F`$. For data column $`16\le c\lt80`$ and row $`0\le p\lt16`$ it normalizes a Cauchy column to sum to one.

```math
V_{p,c}=\frac{(p\oplus c)^{-1}}
                 {\sum_{j=0}^{15}(j\oplus c)^{-1}}.
```

The row labels and data labels are distinct field bytes. All square Cauchy minors are nonzero, and scaling columns by nonzero factors preserves that property. With the identity columns included, any 16 columns of $`V`$ are independent.

Now add the transpose of the group sums to the weighted checks. At row $`p`$ and plane $`t`$ the two terms look in different directions.

```math
\begin{aligned}
VX+\gamma(UX)^{\mathsf T}&=0,\\
\sum_c V_{p,c}X_{c,t}+\gamma\sum_{c:\,c\bmod16=t}X_{c,p}&=0.
\end{aligned}
```

The first term uses **plane $`t`$ on every node**. The second uses **plane $`p`$ in group $`t`$**. Holding $`t`$ fixed while changing $`p`$ is what makes the reduced read possible.

## How does the first plane unlock the rest?

Let $`f`$ be the failed internal node and $`g=f\bmod16`$. Fix $`t=g`$.

The reads in the opening example give every term except the failed node's values. Collect the known terms as $`b_p`$. In characteristic two, moving them across the equality leaves their signs unchanged.

```math
V_{p,f}X_{f,g}+\gamma X_{f,p}=b_p .
```

For $`p=g`$ there is just one unknown. Its coefficient $`V_{g,f}+\gamma`$ is nonzero because $`V_{g,f}\in F`$ and $`\gamma\notin F`$. Recover that symbol and substitute into the other 15 equations.

```math
\begin{aligned}
X_{f,g}&=\frac{b_g}{V_{g,f}+\gamma},\\
X_{f,p}&=\frac{b_p+V_{p,f}X_{f,g}}{\gamma}
\quad(p\ne g).
\end{aligned}
```

This is a diagonal matrix plus one column, $`\gamma I+V_{:,f}e_g^{\mathsf T}`$. Its determinant is $`\gamma^{15}(\gamma+V_{g,f})`$. The argument works for both roles, including a missing parity node.

### How can the encoder solve for parity when parity occurs in both terms?

Split $`X`$ into parity rows $`X_P`$ and data rows $`X_D`$. Both $`V`$ and $`U`$ have identity parity columns. Put $`Y=UX`$, $`D=CX_D`$ and $`Y_0=U_D X_D+D`$. Then $`X_P=D+\gamma Y^{\mathsf T}`$, so

```math
Y+\gamma Y^{\mathsf T}=Y_0,
\qquad
Y=\frac{Y_0+\gamma Y_0^{\mathsf T}}{1+\gamma^2}.
```

The denominator is $`z^2\ne0`$. Solve each diagonal entry independently and the off-diagonal entries in 120 mirror pairs. Substitute the result back into $`X_P`$ to finish systematic encoding.

## Why can any 16 nodes disappear?

Assume two codewords agree outside 16 nodes $`E`$. A smaller set can be padded to 16.

Let $`Z`$ be the difference on those rows. Restrict the check matrices to the indicated columns and set $`Y=U_EZ`$.

```math
\begin{aligned}
V_EZ&=\gamma Y^{\mathsf T},\\
Y&=\gamma B Y^{\mathsf T},\qquad B=U_E V_E^{-1}.
\end{aligned}
```

Transpose and substitute once. A nonzero solution would have to satisfy $`Y=\gamma^2 B Y B^{\mathsf T}`$.

The linear map $`Y\mapsto BYB^{\mathsf T}`$ has eigenvalues of the form $`\lambda\mu`$ for eigenvalues of $`B`$. This follows by triangularizing $`B`$ over a splitting field. We would need $`\lambda\mu=\gamma^{-2}`$.

Here the unit column sums matter. Both $`U_E`$ and $`V_E`$ have them, so $`B`$ does too. The row of all ones is a left eigenvector for 1.

Removing that linear factor from the degree-16 characteristic polynomial leaves only 15 degrees. **Every eigenvalue has degree at most 15 over the byte field.**

If the two degrees are $`d_1,d_2`$, the field generated over $`F`$ by the eigenvalues has degree $`\mathrm{lcm}(d_1,d_2)`$. Neither degree contains a factor of 16, so their least common multiple cannot contain one either.

But $`\gamma^{-2}`$ has degree 16. Squaring and inversion preserve the degree of a nonzero element in a finite field.

The required product is impossible. Thus $`Y=0`$, and the invertible $`V_E`$ then gives $`Z=0`$. Several failed nodes can belong to the same group because the argument never needs an inverse for $`U_E`$.

### How does the decoder avoid solving a 256-variable system for every symbol?

The [decoder](../../src/profiles/cyclic/cyclic_simd_t16.cpp) builds a `T16ErasureDecodePlan` for a pattern and reuses it across strips. It chooses independent rows from the ordinary check matrix first. Rows outside affected groups can remove unknown data contributions without introducing another unknown group sum.

Let $`m`$ count affected groups, $`d`$ missing data nodes and $`p`$ missing parity nodes. With all survivor planes available, there are $`16-m`$ such idle rows. The remaining coupled data block has dimension

```math
m_1=\max(0,d-(16-m)).
```

For up to eight losses $`m+d\le16`$, so the full-read solver can skip this block. The partial-read path for distinct groups cannot assume it has the extra planes. The builder disables the idle-row shortcut there.

Writing $`D`$ for the reduced byte matrix `B_DD`, the remaining linear systems include the maps

```math
\begin{aligned}
Y&\longmapsto Y+\gamma D Y^{\mathsf T},\\
Z&\longmapsto Z+\gamma^2 Z D^{\mathsf T}.
\end{aligned}
```

One-row systems and matrices with $`D^2=cI`$ have short direct solutions. For the general case with $`m_1\ge6`$, the implementation tries a Frobenius norm. A general recurrence solver is also available.

For the norm calculation let $`f(x)=\sum_{i=0}^{h} f_i x^i`$ be the monic minimal polynomial of $`D`$. Work modulo $`f`$ and apply $`\sigma:u\mapsto u^{256}`$ to coefficients.

```math
\begin{aligned}
L(x)&=\sum_{i=0}^{h}f_i\gamma^{-2i}x^{h-i},\\
W&=\prod_{j=1}^{15}\sigma^j(L),\qquad N=LW.
\end{aligned}
```

The norm $`N`$ has coefficients in $`F`$. This turns inversion of $`L`$ into a byte-field polynomial inversion followed by multiplication by $`W`$. The implementation forms products of 2, 3, 6, 12, 15 and 16 conjugates by reusing shorter products.

For the second map, $`\gamma^{16}+\gamma^3+\gamma^2+\mathtt{07}=0`$. Squaring gives a relation for $`\gamma^2`$ with constant $`\mathtt{15}`$ in hex.

The general cross-block setup precomputes matrix powers and the inverse of $`I+D^{13}+D^{14}+\mathtt{15}D^{16}`$. The [SIMD guide](../../simd_details.md) describes the shared arithmetic underneath.

## What if two drives fail?

Different groups let the decoder project onto two different planes. For nodes 0 and 1 it reads all eight peers in the affected groups and two planes from each of 70 other nodes.

Two losses in one group, for example 0 and 16, would select the same plane twice. The [planner](../../src/profiles/cyclic/cyclic_engine.cpp) uses a larger set of checks.

| Default repair | Helper planes | Shards read | Number of targets or pairs |
| --- | --- | ---: | ---: |
| One failure | 4 × 16 + 75 | 8.6875 | 80 |
| Two groups | 8 × 16 + 70 × 2 | 16.75 | 3,000 |
| One group, two failures | 33 × 16 + 34 × 13 | 60.625 | 160 |

The same-group schedule skips 11 survivors. In linear order the 13 selected planes are adjacent. The diagonal layout permutes planes and can split that interval.

<details>
<summary>How many requests does this generate?</summary>

For each pair take the largest number of extents sent by any one helper. These are counts of pairs with each maximum, for aligned 1 MiB shards, no cache and no transfer limit.

| Placement | Pair | One extent | Two extents | Three extents |
| --- | --- | ---: | ---: | ---: |
| Linear | Different groups | 375 | 2,625 | 0 |
| Linear | Same group | 160 | 0 | 0 |
| Diagonal | Different groups | 200 | 2,800 | 0 |
| Diagonal | Same group | 0 | 0 | 160 |

For instance, in linear order there are 15 adjacent pairs of plane numbers. Each pair of groups offers five choices for each failed node, giving $`15\cdot5^2=375`$ adjacent cases. Single-node repair has one extent per helper in both layouts.

</details>

### What about three or more losses?

For $`e`$ failed nodes in distinct groups the partial strategy reads $`4e`$ full peers and $`e`$ planes from each of the $`80-5e`$ other nodes.

```math
B/S=4e+\frac{(80-5e)e}{16}.
```

The automatic planner uses this for three through eight distinct groups, and for nine through twelve with shard sizes of at least 256 KiB. For example, three distinct groups cost 24.1875 shards.

The default full-read path for other multi-node cases takes all $`80-e`$ survivors. A slow mask or explicit helper limit can change the effective erasure set.

### How can we avoid repeatedly paying for the same pair?

The optional [drive mapping](../../include/lynx/lynx.h) uses $`s=\text{stripe ID}\bmod16`$. Represent the bank number $`a`$ and device position $`b`$ as elements of $`\mathbb F_{16}`$, with polynomial $`x^4+x+1`$ (`0x13`). A drive at position $`b`$ stores logical group

```math
g=b\oplus (a\cdot s).
```

Applying the map twice restores the original position and bank zero stays fixed. Your service handles this placement, so the writer and reader must agree on the stripe ID.

Two different positions in one bank never collide. Across banks, $`(a_1+a_2)s=b_1+b_2`$ has exactly one solution per 16 stripes.

Over $`W`$ consecutive stripes a pair therefore collides at most $`\lceil W/16\rceil`$ times. When the parity bank covers all groups on every stripe, some parity position must meet any fixed data drive at least that often, by counting.

The worst pair over 16 stripes costs an average of

```math
\frac{15\cdot16.75+60.625}{16}S=19.4921875S.
```

The number of difficult pairs within any *one* stripe stays at 160. Rotation spreads that work across different physical pairs.

## What if every drive loses the same sectors?

The `LYNX_LAYOUT_DIAGONAL_MDS` layout (9) permutes the 4 KiB sectors **within** each shard. Select it at encoding time with `lynx_wide16_diagonal`. It uses a multiple of 64 KiB per shard.

Let $`L=S/(16\cdot4096)`$ be sectors per plane and $`N=16L`$ sectors per drive. Bank $`a`$ shifts each plane by $`s_a=\lfloor aL/5\rfloor`$ sectors.

On a node in bank $`a`$ and group $`g`$, put logical plane $`t`$ and sector $`u`$ at physical sector

```math
\pi_{a,g}(t,u)=(t\oplus g)L+((u+s_a)\bmod L).
```

The XOR permutes entire planes. The shift wraps inside each plane, so the full plane remains contiguous. Single-drive repair costs the same as in the ordinary layout.

For example, take a 1 MiB shard, so $`L=16`$. The five bank shifts are 0, 3, 6, 9 and 12 sectors.

At data node 19, bank 2 and group 3, logical plane 3 occupies physical plane 0. Its logical sector 0 is at physical sector 6.

### Which damage patterns fit?

For a fixed logical sector offset $`u`$, a **diagonal** is a pair $`(a,b)`$ of bank and physical plane. It covers the same physical sector on all 16 drives of the bank, one logical plane $`t=b\oplus g`$ per group. The planner counts that diagonal as missing if *any* of those sectors is missing.

The [burst planner](../../src/profiles/cyclic/diagonal_mds_t16.cpp) accepts up to **16 missing diagonals at each offset**. If even one offset exceeds this count, the request returns `LYNX_UNCORRECTABLE`. Two masks of equal size can have very different counts.

For a common contiguous loss, number the 80 diagonals by $`5b+a`$, from 0 to 79. At any fixed offset their sector positions are a circular shift by $`u`$ of the following list.

```math
bL+\lfloor aL/5\rfloor=\lfloor(5b+a)L/5\rfloor.
```

Positions 16 entries apart differ by at least $`\lfloor16L/5\rfloor`$ sectors, including across the wrap. A window of that many consecutive sectors therefore contains at most 16 positions, counting multiplicities. This proves the common-burst bound $`\lfloor N/5\rfloor`$.

| Size per drive | Sectors per plane | Sectors per drive | Common burst on all 80 drives |
| --- | ---: | ---: | ---: |
| 64 KiB | 1 | 16 | 3 sectors, 12 KiB |
| 256 KiB | 4 | 64 | 12 sectors, 48 KiB |
| 1 MiB | 16 | 256 | 51 sectors, 204 KiB |

#### Why can the equations recover 16 missing diagonals?

Fix $`u`$ and a symbol within its sector. Index a diagonal by $`j=16a+b`$, and reindex its 16 symbols as $`W_j(t)=X_{16a+(b\oplus t),t}`$. Use the original check at row $`p=s\oplus t`$ on plane $`t`$.

The normalized Cauchy entries obey $`V_{s\oplus t,16a+(b\oplus t)}=V_{s,16a+b}`$. XOR by $`t`$ cancels in the numerator and permutes the 16 terms in the normalizing sum. The identity columns also obey this relation. The checks become

```math
\sum_j V_{s,j}W_j(t)+
\gamma\sum_{a=0}^4 W_{16a+s}(s\oplus t)=0.
```

View each $`W_j`$ as a function of the four bits of $`t`$. Its 16 coefficients in the basis of square-free monomials describe the same 16 values.

Translation $`t\mapsto s\oplus t`$ adds constants to those bits. It keeps the leading monomial and adds only lower-degree terms.

With at most 16 missing diagonals, pad the unknown set to 16 columns $`E`$. Solve from highest degree downward so that the effects of higher-degree monomials are already known. At each monomial the unknowns have coefficient matrix $`V_E+\gamma U_E`$.

As above, $`U_E V_E^{-1}`$ has all eigenvalues of degree at most 15. Singularity would require the eigenvalue $`\gamma^{-1}`$, of degree 16. This proves invertibility.

The implementation builds reduced Cauchy systems and solves the remaining shifts.

For a burst, mark affected nodes unavailable and describe the intact ranges on those nodes with `io.resident`. The planner counts complete covered sectors as intact.

Here these entries describe availability. They can still generate `LYNX_READ` requests. Supply the scheduled sources and commit only the returned output intervals.

The [API tests](../../tests/test_a0_api.cpp) include interior and wrapping bursts, irregular masks, overload rejection and recovery of only the wanted nodes.

## Which claims does Lean check?

The [Lean package](../../proofs/transposed_parity_mds/README.md) covers the symbolic MDS and encoding theorems, the flat repair equations, the drive-rotation bound and additional rack, local-code and layout results. Its general equation has an extra matrix $`P`$ multiplying the transpose term. Profile `230` uses $`P=I_{16}`$.

| Statement | Meaning of 16.75 shards |
| --- | --- |
| Lean `flat_T8_repair_bandwidth` | **One** failed node in an eight-plane model with eight omitted foreign helpers |
| C++ Flat-T16 `230` | **Two** failed nodes in distinct groups, 268 planes in total |

The concrete Lean flat witnesses use systematic Vandermonde matrices. The [scalar tests](../../tests/cyclic/test_cyclic_c0.cpp) and [engine tests](../../tests/cyclic/test_cyclic_c1.cpp) cover the normalized Cauchy coefficients and repair in the implementation. The sector argument above is separate from the Lean drive-rotation theorem.

[Next — How local and global checks share a budget](04-lrc-sumrank-and-cauchy.md)
