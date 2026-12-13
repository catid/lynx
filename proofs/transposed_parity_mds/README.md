# TransposedParityMds — Formal Verification of Transposed-Parity MDS Array Codes

Lean `v4.35.0-rc2` + Mathlib formalization of **Transposed-Parity Maximum Distance Separable (MDS)
Array Codes** (`V X + γ P (U X)ᵀ = 0`) and exact low-bandwidth single-node repair for flat and
rack-aware distributed storage geometries (`catid/lynx`), prepared for submission to the
[Palomar Registry](https://palomar-registry.org/) via
[https://submit.palomar-registry.org/](https://submit.palomar-registry.org/).

## Repository Structure

- `Challenge.lean` — Small, self-contained trusted statement surface importing only `Mathlib.*`
  (`19` advertised theorems, `0` definition holes).
- `Solution.lean` — Connects every advertised declaration in `Challenge.lean` (`comparator.json`)
  to its completed symbolic proof using only `propext`, `Quot.sound`, and `Classical.choice`.
- `TransposedParityMds/Defs.lean` — Core array-code, repair-transcript, and bandwidth definitions.
- `TransposedParityMds/EigenvalueObstruction.lean` — Commuting Cayley–Hamilton simultaneous
  eigenvector peeling and finite-field power-of-two (`a = 2 ^ k`) degree-obstruction proofs.
- `TransposedParityMds/MDS.lean` — General, characteristic-2, and arbitrary-field `a = 2` MDS
  unique-recovery theorems plus closed-form systematic encoding (`systematic_codeword_iff`).
- `TransposedParityMds/FlatRepair.lean` — Unified rank-one column-update determinant identity and
  end-to-end flat single-node repair (`Flat T16` `139 / 16 = 8.6875 S`, `Flat T8` `67 / 4 = 16.75 S`).
- `TransposedParityMds/RackRepair.lean` — Conditional rack-aware aggregated single-node and
  straggler-omission repair (`Rack T8` `7 / 2 = 3.50 S`), nilpotency of `rackShiftMatrix c` of
  index at most `5` (and exact index `5` when `c ≠ 0`), and end-to-end 5-moment
  single-corrupt-remote-disk unique recovery.
- `TransposedParityMds/NonVacuity.lean` — Constructive, purely symbolic `64 + 16` (`n = 80, r = 16`)
  non-vacuity witnesses over `GaloisField 2 8` (`GF(256)`) for `Flat T16`, `Flat T8`, and `Rack T8`.
- `comparator.json` — Declaration manifest verified by `lake comparator`.
- `formalization.yaml` — `v0.4` formalization metadata and source-to-Lean alignment table.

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
