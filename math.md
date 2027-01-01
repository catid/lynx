# The math behind Lynx in five minutes

You have sixteen drives, ten for data and six for parity. One data drive fails. How much of the other fifteen drives do you need to read to rebuild a **1 MiB** shard?

A conventional Reed–Solomon decoder can take any ten complete survivors. That costs 10 MiB. Shared16 asks for these reads instead.

| Helpers | Read from each | Subtotal |
| ---: | ---: | ---: |
| 12 | 256 KiB | 3 MiB |
| 1 | 512 KiB | ½ MiB |
| 2 | Nothing | 0 |

That's **3½ MiB**, even if the missing shard is parity. Profile `105` still recovers from any six losses. The trick is to make a byte on one drive tell us something about a **different offset** on another drive.

[Scalar walkthrough](codec_details.md) · [All six chapters](math_details.md) · [Measurements](docs/BENCHMARKS.md)

## How can one offset tell us about another?

Take a simpler four-parity code, Clay101. Split each shard into 16 equal pieces called **planes**. Lay the planes out as a four-by-four grid, then pair some symbols across that grid.

Suppose the missing byte $`a`$ is on node 0, plane 1. Its partner $`b`$ is on node 1, plane 0. For the parity equations, mix the two bytes by adding the same amount to both.

```math
u=c(a+b),\quad a'=a+u,\quad b'=b+u .
```

Addition is XOR. Multiplication and division use a finite field, where every nonzero weight has an inverse. In Clay101 the weight $`c`$ is hex `07`.

Read `04` from node 1. Suppose the checks on plane 0 give `03` for its mixed value. The missing byte on **plane 1** follows in three small steps.

| Step | Field calculation, in hex | Result |
| --- | --- | --- |
| Find the change | `04 ⊕ 03` | `07` |
| Divide by the weight | `07 / 07` | `01` |
| Cancel the known byte | `01 ⊕ 04` | **`05`** |

We never needed plane 1 from node 1. Each row of the grid has one direct answer and three pairs like this. That is how solving on one column can give back all four columns.

<details>
<summary>How does that explain the 13 helpers at the top?</summary>

On `10+6` Shared16, number the drives 0–15 in groups of four. Groups 0 and 2 use columns, and groups 1 and 3 use rows. Lose node 0 and read column 0.

The six checks can solve for four mixed values in the failed group and **two more** in group 2, so skip nodes 10 and 11. Node 8 sends a second column to complete the pairs with node 9. Every other participating helper sends just the first column.

The six-parity code uses two-byte field elements and a different weight. The same cancellation works because $`a'+b'=a+b`$. The [four-parity derivation](docs/math/02-clay-shared16-and-layouts.md) and [six-parity derivation](docs/math/06-clay-r6-exact-mds.md) show the two solves.

</details>

## How low could the read cost go?

A maximum distance separable (MDS) stripe has $`k`$ data shards and $`r`$ parity shards. Any $`k`$ nodes determine all the data. Let each shard contain $`S`$ bytes.

Imagine you already know the contents of nine of the `10+6` helpers. With the rebuilt shard you'd know ten whole shards, enough to determine **all ten MiB**. At least one MiB of new information must have come from the remaining helpers.

With all 15 helpers participating, that argument applies to **any six**. If they send equal amounts, each must supply at least one sixth of a shard.

Summing gives a minimum of $`15/6=2.5`$ shards. The [cut-set argument](docs/math/01-distributed-storage-repair-io.md) gives the same total bound for unequal reads.

More generally, with $`d`$ helpers the single-repair lower bound at minimum storage is

```math
B\ge\frac{d}{d-k+1}S .
```

A minimum-storage regenerating (MSR) code reaches this bound for its helper count. For the 13 helpers in the opening example the bound is $`13/4=3.25`$ shards. Shared16 spends another quarter shard to work with just 16 planes.

## Why stop at 16 planes?

Suppose each of five groups in a `16+4` CLAY code gets its own four-way coordinate. That makes $`4^5=1024`$ planes, each only 1 KiB in a 1 MiB shard.

Read every fourth plane in linear order and you ask for just a quarter of the shard. On a drive that reads 4 KiB sectors, you touch **every sector**. Sharing coordinates leaves larger planes and can save real disk reads even when the equations ask for more bytes.

[Clay101](docs/math/02-clay-shared16-and-layouts.md) shares two coordinates across the five groups. For twelve possible failures it needs two whole helpers and seventeen quarters. For the other eight it needs one whole helper and eighteen quarters. The mean in units of one shard is

```math
\frac{12(2+17/4)+8(1+18/4)}{20}=5.95.
```

A conventional full-shard rebuild reads 16. At 1 MiB per shard the 64 KiB planes fit whole sectors. At 4 KiB **per shard**, even a partial read costs one full sector on each of the 19 helpers.

## What if most of the stripe could send just one plane?

In [Flat-T16](docs/math/03-wide-stripe-flat-t16-and-lean4.md), put 80 drives in 16 groups of five. Give each drive 16 planes. The parity check at row $`p`$ and plane $`t`$ combines two sums.

- A weighted sum of plane $`t`$ across the drives.
- A weighted group sum of plane $`p`$ from the five drives in group $`t`$.

Lose a drive in group 3. Read the other four members in full and plane 3 from every other drive. Keep $`t=3`$ and vary $`p`$.

The first sum keeps asking for the same missing symbol. The second visits every missing plane. Solve row 3 first and the others follow by substitution.

The cost is **$`4+75/16=8.6875`$ shards**. All 79 survivors participate. That is a useful trade when bytes dominate and a potential drawback when each additional helper is expensive.

[Flat64](docs/math/06-clay-r6-exact-mds.md#why-does-flat64-use-two-plane-sizes) uses a similar swap for data repair on a six-parity stripe. At `10+6` and 1 MiB per shard, a failed data node costs 649–859 sectors. A failed parity node costs 2,560.

## What if I want to stay inside one rack?

Spend three of the six parity shards on local XORs for groups of four, three and three data shards. A missing member can now be rebuilt from just the three or four other members of its group. The remaining three parity shards cover the whole stripe.

Count a lost local parity with its group. Each affected group gets one free loss. Every extra loss there and every lost global parity costs one unit of the global budget.

| Six failures on `(10,3,3)` | Budget used | Can I recover all six? |
| --- | ---: | --- |
| Two in each group | 1 + 1 + 1 = 3 | Yes |
| Three in each of two groups | 2 + 2 = 4 | No |
| One in each group and all three globals | 0 + 3 = 3 | Yes |

Profiles `300`, `311` and `312` are **maximally recoverable**. They handle every erasure pattern that fits this rule. The [local code chapter](docs/math/04-lrc-sumrank-and-cauchy.md) shows why the global equations stay independent and how prices can change the read list.

## What if a drive returns the wrong bytes?

A known missing drive costs one erasure. An unknown bad drive also has to be located. With six MDS parity shards, two unknown errors and two known erasures fit the bounded-distance rule $`2e+s\le6`$.

The [integrity chapter](docs/math/05-vtc-integrity-and-references.md) explains each profile's limits, how to verify a partial read and why an acceptable erasure pattern alone cannot guarantee recovery from silent corruption.

[Choose a profile](math_details.md#which-profile-am-i-looking-at) · [Try a repair](README.md#quick-start) · [Read the Lean results](proofs/transposed_parity_mds/README.md)

## Papers and supporting material

[Technical whitepaper](docs/papers/01_block_tower_storage_fec.pdf) · [LaTeX source](docs/papers/01_block_tower_storage_fec.tex) · [TDCommons](https://www.tdcommons.org/dpubs_series/14269) · [Zenodo](https://doi.org/10.5281/zenodo.25497474) · [Delta Addendum](https://doi.org/10.5281/zenodo.25765389) ([TDCommons #14576](https://www.tdcommons.org/dpubs_series/14576))
