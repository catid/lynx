# TransposedParityMds — Formal Verification of Transposed-Parity MDS Array Codes, Byte-Field MR-LRC Mother Curves & Physical Storage Layout Bounds

Lean `v4.35.0-rc2` + Mathlib formalization of **Transposed-Parity Maximum Distance Separable (MDS)
Array Codes** ($`V X + \gamma P (U X)^\top = 0`$), exact low-bandwidth single-node repair for flat
and rack-aware geometries, **Byte-Field (`GF(256)`) Maximally Recoverable LRC Mother Curves
(`Profiles 311 & 312`)**, and **Physical Storage Layout Bounds** (`catid/lynx`), prepared for
submission to the [Palomar Registry](https://palomar-registry.org/) via
[https://submit.palomar-registry.org/](https://submit.palomar-registry.org/).

All `23` public definitions carry complete bodies (`0` definition `sorry`s), and all `26` advertised
theorems in `Challenge.lean` (`910` physical lines, `49,852 B` / `48.68 KiB`)
have complete symbolic proofs in `Solution.lean` (`TransposedParityMds/*`) using only the standard
Lean axioms (`propext`, `Quot.sound`, `Classical.choice`) with zero `native_decide`.

## Repository Structure

- `Challenge.lean` — Small, self-contained trusted statement surface importing only `Mathlib.*`
  (`23` definitions, `26` advertised theorems, `0` definition holes, `910` physical lines).
- `Solution.lean` — Connects every advertised declaration in `Challenge.lean` (`comparator.json`)
  to its completed symbolic proof using only `propext`, `Quot.sound`, and `Classical.choice`.
- `TransposedParityMds/Defs.lean` — Core array-code, repair-transcript, MR-LRC curve, and storage
  layout definitions.
- `TransposedParityMds/EigenvalueObstruction.lean` — Commuting Cayley–Hamilton simultaneous
  eigenvector peeling and finite-field power-of-two ($`a = 2^k`$) degree-obstruction proofs.
- `TransposedParityMds/MDS.lean` — General, characteristic-2, and arbitrary-field $`a = 2`$ MDS
  unique-recovery theorems plus closed-form systematic encoding (`systematic_codeword_iff`).
- `TransposedParityMds/FlatRepair.lean` — Unified rank-one column-update determinant identity and
  end-to-end flat single-node repair (`Flat T16` $`139 / 16 = 8.6875\,S`$, `Flat T8` $`67 / 4 = 16.75\,S`$).
- `TransposedParityMds/RackRepair.lean` — Conditional rack-aware aggregated single-node and
  straggler-omission repair (`Rack T8` $`7 / 2 = 3.50\,S`$), nilpotency of `rackShiftMatrix c` of
  index at most `5` (and exact index `5` when $`c \ne 0`$), and end-to-end 5-moment
  single-corrupt-remote-disk unique recovery.
- `TransposedParityMds/NonVacuity.lean` — Constructive, purely symbolic `64 + 16` ($`n = 80, r = 16`$)
  non-vacuity witnesses over `GaloisField 2 8` (`GF(256)`) for `Flat T16`, `Flat T8`, and `Rack T8`.
- `TransposedParityMds/ByteMrLrc.lean` — Symbolic byte-field (`GF(256)`) MR-LRC mother-curve proofs
  and concrete zero-`native_decide` `GaloisField 2 8` witnesses (`4` theorems): `Profile 311`
  (`20+2+3`) involutory shear, `[A,A; B,C; C,B]` block symmetry, `40`-multiply shared-product
  encoding identity, and $`3 \times 3`$ pivot-difference nonsingularity across `(3,0), (0,3), (2,1),
  (1,2)` over $`\mathbb{F}_{16} \subset \mathbb{F}_{256}`$ (`mr2_gf8_mother_curve_block_symmetry_and_rank`,
  `nonvacuous_mr2_gf256_20_2_3`); and `Profile 312` (`21+3+3`) index-2 hyperplane coset-sum
  exclusion ($`\sum_g s_g b_g = 10 \notin H = \{0,1,214,215,78,79,152,153\}`$) preventing
  `(1,1,1)` 3-group tag cancellation alongside `(3,0,0)` and `(2,1,0)` nonsingularity
  (`mr3_gf8_coset_hyperplane_exclusion_and_rank`, `nonvacuous_mr3_gf256_21_3_3`).
- `TransposedParityMds/LayoutBounds.lean` — Physical storage placement and partial-read bounds (`3`
  theorems): circular group-interleaved ring maximum-burst admissibility $`\Delta(B(p_0, g + h)) = h`$
  across `25/25` starts on `20+2+3` (vs `10/25` grouped) and `27/27` on `21+3+3` (vs `6/27` grouped)
  with matching $`\lvert I\rvert \ge g + h + 1 \implies \Delta(I) \ge h + 1`$ converse
  (`circular_interleaved_burst_recovery_bound`); `Flat-T16` physical slot rotation
  $`b' = b + a \cdot s`$ stripe-horizon collision ceiling $`\le \lceil W / 16 \rceil`$ with matching
  parity-pigeonhole lower bound and $`2495 / 128\,S = 19.4921875\,S`$ worst-pair cycle mean
  (`flat_t16_slot_rotation_horizon_bound`); and the `64`-plane 3-axis Clay partial-read minimax
  lower bound ($`\ge 66`$ total runs, $`\le 16`$ exempt runs, $`\ge 50`$ active runs $`\implies \ge 5`$
  extents) with an explicit `64`-plane bijection achieving `= 5` extents on all `11` active slices
  (`clay64_sixty_six_runs_five_extent_lower_bound`).
- `AxiomAudit.lean` — Elaboration-time statement-parity, definition `isDefEq`, transitive axiom,
  full proof-body (`allowOpaque := true`), and existential witness audit.
- `comparator.json` — Declaration manifest (`26` theorems) verified by `lake comparator`.
- `formalization.yaml` — `v0.4` formalization metadata and 26-theorem source-to-Lean alignment table.

## Local Verification

```bash
ulimit -n 65536
export PATH="$HOME/.elan/bin:$PATH"
python3 -B scripts/check-lean-sources.py
ruby scripts/validate-formalization.rb formalization.yaml
ruby test/validate_formalization_test.rb
lake build
./scripts/verify-comparator.sh
```
