# What does Lean prove about Lynx?

Four drives send a whole shard each and another 75 send one sixteenth each. That is `4 + 75/16 = 139/16` shards, or **8.6875**. Why do those bytes uniquely determine the missing drive?

The [flat repair proof](TransposedParityMds/FlatRepair.lean) shows that any two stripes agreeing on everything the helpers sent also agree on the missing node. A separate theorem counts the volume. A third constructs parameters satisfying the hypotheses.

[Build the proofs](#how-do-i-check-the-proofs) · [26 theorems](#which-theorem-should-i-read) · [Relation to C++](#what-does-this-tell-me-about-the-library) · [Contributing](CONTRIBUTING.md)

## How do I check the proofs?

With Elan, Python 3 and Git available, run these commands from the Lynx root. The [toolchain](lean-toolchain) and [Mathlib dependency](lakefile.toml) pin `v4.35.0-rc2`. The first build needs access to the pinned dependencies or a populated cache.

```bash
cd proofs/transposed_parity_mds
python3 -B scripts/check-lean-sources.py
lake build
```

The default build includes [AxiomAudit](AxiomAudit.lean). Look for `AxiomAudit PASS` and a successful build. For the separate kernel comparison, metadata validation and module limits, follow the [verification instructions](CONTRIBUTING.md).

### Why does Challenge contain `sorry`?

[Challenge.lean](Challenge.lean) states the contract. Its 26 theorem bodies are intentionally left open.

All definitions have bodies. [Solution.lean](Solution.lean) gives each theorem a proof under the same name and type, importing the [proof library](TransposedParityMds.lean) independently.

The audit compares the two environments, checks the [manifest](comparator.json) and [statement list](formalization.yaml), and inspects the proofs and their axiom dependencies. The permitted axioms are `propext`, `Quot.sound` and `Classical.choice`. It checks the structure of five existence statements as well.

## Which theorem should I read?

Names below belong to `TransposedParityMds`. In the linked modules, search for the same name with `prove_` in front. The numbers follow the manifest.

### 1–4. Can any chosen nodes be lost?

[Definitions](TransposedParityMds/Defs.lean) · [MDS and encoding](TransposedParityMds/MDS.lean) · [Eigenvalue argument](TransposedParityMds/EigenvalueObstruction.lean)

Rows of $`X`$ are nodes and its $`a`$ columns are planes. The code satisfies $`VX+\gamma P(UX)^{\mathsf T}=0`$.

The first three theorems assume an MDS matrix $`V`$ with $`r`$ rows, and unit column sums for $`V,U,P`$. Two codewords agreeing outside at most $`r`$ erased rows are equal.

1. `transposed_parity_mds_unique_recovery` uses a finite base field, $`a=2^k`$ with $`k\ge1`$, and degree $`a`$ for $`\gamma^2`$.
2. `transposed_parity_mds_charTwo` needs degree $`a`$ for $`\gamma`$ in characteristic two.
3. `transposed_parity_mds_quadratic` covers two planes over an arbitrary base field with $`\gamma^2`$ outside it.
4. `systematic_codeword_iff` characterizes parity by a closed-form encoder when the parity blocks satisfy $`V_P=I`$, $`U_P P=I`$ and $`1-\gamma^2\ne0`$.

### 5–10. What can flat helpers omit?

[FlatRepair.lean](TransposedParityMds/FlatRepair.lean) · [Worked Flat-T16 calculation](../../docs/math/03-wide-stripe-flat-t16-and-lean4.md)

5. `det_smul_add_colOuterBasis` expands a scaled determinant after adding one column vector in a chosen position.
6. `det_smul_one_add_colOuterBasis` specializes this to the identity, giving $`\gamma^{a-1}(\gamma+w_g)`$.
7. `flat_single_node_repair_unique` recovers the failed row from its peers and one plane per participating foreign node. A projection must cancel omitted foreign columns and keep $`AP`$ invertible, with $`\gamma`$ outside the base field.
8. `flatRepairVolume_eq_formula` counts full peers and fractional foreign reads when $`r-a`$ foreign nodes are omitted.
9. `flat_T16_repair_bandwidth` counts four full peers and 75 sixteenths, giving $`139/16`$ shards.
10. `flat_T8_repair_bandwidth` counts nine full peers and 62 eighths after eight omissions, giving $`67/4`$ shards.

### 11–16. What can a remote rack send?

[RackRepair.lean](TransposedParityMds/RackRepair.lean) studies a rack that aggregates weighted sums, called moments, before transmitting. Its volume counts **cross-rack traffic**. Local reads are separate.

11. `rack_single_node_repair_unique` proves uniqueness from local peers and remote moments under the stated factorization and determinant conditions.
12. `rack_T8_cross_rack_bandwidth_achieves_cutset` counts four eighths from each of seven remote racks. The volume and the stated cut-set expression both equal $`7/2`$.
13. `rackShiftMatrix_nilpotent` proves $`M^5=0`$ and $`(M^4)_{4,3}=c`$. The index is exactly five when $`c\ne0`$.
14. `rack_error_tag_identity` reduces a shifted check vector to two potentially nonzero coordinates, exposing a disk tag.
15. `rack_five_moment_error_localization` identifies a nonzero error and its location when the tags are injective and the evaluation points are nonzero.
16. `rack_five_moment_corrupt_repair_unique` uses the five observed moments per remote rack and the stated shifted checks to determine the failed row with at most one corrupt remote contributor. It also identifies a nonzero corruption.

### 17–19. Are there matrices meeting the assumptions?

[NonVacuity.lean](TransposedParityMds/NonVacuity.lean) constructs examples with 64 data nodes and 16 parity nodes over extensions of `GaloisField 2 8`. An existence theorem shows that the assumptions can be met simultaneously.

17. `nonvacuous_flat_T16_64_plus_16` gives a 16-plane instance with five nodes per group and no omissions.
18. `nonvacuous_flat_T8_64_plus_16` gives an eight-plane instance with a choice of eight omitted nodes and a projection for each target.
19. `nonvacuous_rack_T8_64_plus_16` supplies the balanced rack construction with four moments per remote rack. The five-moment corruption theorem has additional hypotheses.

### 20–23. Why do local pivot differences stay independent?

[ByteMrLrc.lean](TransposedParityMds/ByteMrLrc.lean) · [Byte coefficients and missing globals](../../docs/math/04-lrc-sumrank-and-cauchy.md)

20. `mr2_gf8_mother_curve_block_symmetry_and_rank` proves the shear is an involution, derives the row swap and shared products in a compatible basis, and proves rank for three pivot differences split between two groups.
21. `mr3_gf8_coset_hyperplane_exclusion_and_rank` covers splits of three differences across up to three groups. It also checks the concrete byte offset 10 and the eight-element subgroup used for exclusion.
22. `nonvacuous_mr2_gf256_20_2_3` constructs two groups with ten nonzero points each, a compatible basis and the stated mixed determinant.
23. `nonvacuous_mr3_gf256_21_3_3` constructs three groups of seven nonzero points and proves the one-difference-per-group determinant for that example.

### 24–26. What can placement guarantee?

[LayoutBounds.lean](TransposedParityMds/LayoutBounds.lean) proves three separate results about physical ordering.

24. `circular_interleaved_burst_recovery_bound` proves the excess budget for equal groups around a ring and the converse for larger sets. All 25 starts of a five-node burst fit at `(20,2,3)` and all 27 starts of a six-node burst fit at `(21,3,3)`. Grouped data order gives 10 and 6 successful starts respectively.
25. `flat_t16_slot_rotation_horizon_bound` proves the rotation is self-inverse, fixes parity, and limits a distinct pair to $`\lceil W/16\rceil`$ group collisions in $`W`$ stripes. It includes the matching parity counting bound and the arithmetic for a mean of $`2495/128`$ shards.
26. `clay64_sixty_six_runs_five_extent_lower_bound` proves at least 66 total runs for 12 slices of a three-axis, 64-plane array. Even after exempting one slice, some slice needs five or more runs. A construction attains five for all eleven active slices with the stated exemption.

## What does this tell me about the library?

| Result | Where it applies |
| --- | --- |
| Flat-T16 | Profile `230` uses 16 planes and normalized Cauchy columns. The Lean flat witnesses use systematic Vandermonde columns. The general theorems state the conditions on either choice. |
| Flat-T8 and Rack-T8 | These are mathematical constructions. In the C++ library, 16.75 shards is the cost of **two** Flat-T16 losses in different groups. In Flat-T8 it is a **single** repair. |
| Byte curves | The symbolic results explain profiles `311` and `312`. [Native tests](../../tests/lrc/) exercise the stored tables, including cases with missing global coordinates. |
| Layouts | Drive rotation differs from [diagonal sector placement](../../docs/math/03-wide-stripe-flat-t16-and-lean4.md#what-if-every-drive-loses-the-same-sectors). The 64-plane run bound concerns a different grid from the 16-plane Shared16 codes. |

Lean checks the mathematical statements. Use the [implementation tests](../../tests/) for byte layout, SIMD arithmetic and decoder behavior. The proof package has its own [Apache-2.0 license](LICENSE).
