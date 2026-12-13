module

public import Mathlib.Algebra.CharP.Basic
public import Mathlib.Data.Finset.Card
public import Mathlib.Data.Matrix.Basic
public import Mathlib.Data.Rat.Defs
public import Mathlib.FieldTheory.Finite.GaloisField
public import Mathlib.FieldTheory.Minpoly.Basic
public import Mathlib.LinearAlgebra.Dimension.Finrank
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic

@[expose] public section

/-!
# Transposed-Parity MDS Array Codes and Exact Low-Bandwidth Single-Node Repair

This module specifies the trusted mathematical statement surface for **Transposed-Parity Array
Codes**, defined over a base field `F` and an extension field `K` with twist element `γ : K` by
the coupled array parity-check equation

$$V X + \gamma \, P (U X)^\top = 0,$$

where:
- `X : Matrix (Fin n) (Fin a) K` is an `n`-node stripe with `a` outer planes per node;
- `V : Matrix (Fin r) (Fin n) F` is an `r × n` scalar MDS parity-check matrix with unit column
  sums;
- `U : Matrix (Fin a) (Fin n) F` is an `a × n` outer-group incidence/aggregation matrix with unit
  column sums;
- `P : Matrix (Fin r) (Fin a) F` is an `r × a` parity-plane injection matrix with unit column sums.

## Principal Formalized Results

1. **General Transposed-Parity MDS Unique-Recovery Theorem (`transposed_parity_mds_unique_recovery`,
   `transposed_parity_mds_charTwo`, `transposed_parity_mds_quadratic`):**
   Over any finite field `F` (of arbitrary characteristic) with `a = 2 ^ k` (`k ≥ 1`) and
   `(minpoly F (γ ^ 2)).natDegree = a` (or `(minpoly F γ).natDegree = a` in characteristic `2`),
   every codeword is uniquely determined by its values outside any erasure set `E` of cardinality
   `|E| ≤ r`. For `a = 2`, MDS unique recovery holds over *any* field `F` (finite or infinite)
   whenever `γ ^ 2 ∉ Set.range (algebraMap F K)`.
2. **Closed-Form Systematic Encoder (`systematic_codeword_iff`):**
   When the parity columns of `V` form the identity `I_r`, `U_P * P = I_a`, and `1 - γ ^ 2 ≠ 0`,
   every data payload `X_D` admits a unique parity extension `X_P`, given in closed form without
   solving a general linear system over `K`.
3. **Unified Rank-1 Repair Determinant & Exact Single-Node Repair (`det_smul_add_colOuterBasis`,
   `flat_single_node_repair_unique`, `flatRepairVolume_eq_formula`, `flat_T16_repair_bandwidth`,
   `flat_T8_repair_bandwidth`):**
   Every single failed node `f` (data or parity) is uniquely recoverable from the full shards of
   its `M - 1` surviving same-group peers together with *only plane `grp f`* from
   `n - (M + (r - a))` participating foreign helpers (`0` planes from `r - a` omitted foreign
   nodes), achieving exact rational shard-equivalent repair read volume
   `(M - 1) + (n - (M + (r - a))) / a` — in particular `139 / 16 = 8.6875` shards for `Flat T16`
   (`64 + 16, a = 16`) and `67 / 4 = 16.75` shards for `Flat T8` (`64 + 16, a = 8`).
4. **Rack-Aware Single-Node Repair, Conditional Straggler-Omission Regimes & End-to-End 5-Moment
   Corrupt-Remote-Disk Recovery (`rack_single_node_repair_unique`,
   `rack_T8_cross_rack_bandwidth_achieves_cutset`, `rackShiftMatrix_nilpotent`,
   `rack_error_tag_identity`, `rack_five_moment_error_localization`,
   `rack_five_moment_corrupt_repair_unique`):**
   When node coordinates lie on fibres of a rack invariant `lam_rack`, each remote rack aggregates
   plane `grp f` into `m` weighted scalar moments (`m = 4` eighth-shard slices per remote rack for
   `Rack T8`, yielding `7 × 4 / 8 = 7 / 2 = 3.50` shards of cross-rack traffic — matching the
   published rack-aware MSR cut-set formula `d_bar / (d_bar - k_bar + 1) = 7 / 2`). We establish
   general conditional unique recovery covering both the standard nonsingular regime
   (`IsUnit (A_Q * P).det`) and the rank-`(2m - 1)` omission-restoration regime (`(A_Q * P).det = 0`
   with invertible target-column update), index-at-most-`5` nilpotency (exact index `5` when
   `c ≠ 0`) of the moment-shift operator `rackShiftMatrix c` (where `c : F` is an arbitrary
   base-field constant specializing to AES byte `0x02 ≠ 0` in `GF(256)`), and full end-to-end
   5-moment unique recovery and localization under a single corrupted remote disk
   (`rack_five_moment_corrupt_repair_unique`).
5. **Symbolic Non-Vacuity Witnesses over `GF(256)` (`nonvacuous_flat_T16_64_plus_16`,
   `nonvacuous_flat_T8_64_plus_16`, `nonvacuous_rack_T8_64_plus_16`):**
   Purely symbolic existence proofs over `GaloisField 2 8` with exact extension degrees
   `Module.finrank (GaloisField 2 8) K = 16` and `8`, instantiating the `64 + 16` (`n = 80,
   r = 16`) `Flat T16`, `Flat T8`, and `Rack T8` regimes simultaneously for MDS recovery and
   all-node single-node repair.
-/

namespace TransposedParityMds

/-! ## Core Definitions -/

/-- Every column of `M` sums to `1`. -/
def HasUnitColSums {m n : ℕ} {R : Type*} [AddCommMonoid R] [One R]
    (M : Matrix (Fin m) (Fin n) R) : Prop :=
  ∀ j : Fin n, (∑ i : Fin m, M i j) = 1

/-- An `r × n` matrix `V` over a commutative ring `R` is MDS if `r ≤ n` and every `r × r` column
submatrix selected by an injection `e : Fin r ↪ Fin n` has invertible determinant. -/
def IsMDSMatrix {r n : ℕ} {R : Type*} [CommRing R]
    (V : Matrix (Fin r) (Fin n) R) : Prop :=
  r ≤ n ∧ ∀ e : Fin r ↪ Fin n, IsUnit (V.submatrix id e).det

/-- The coupled transposed-parity syndrome `V X + γ • (P (U X)ᵀ)` of an `n × a` array `X` over `K`
with scalar check matrices `V, U, P` over `F` and twist scalar `γ : K`. -/
def transposedParitySyndrome {r n a : ℕ} {F K : Type*}
    [CommSemiring F] [CommSemiring K] [Algebra F K]
    (V : Matrix (Fin r) (Fin n) F) (U : Matrix (Fin a) (Fin n) F)
    (P : Matrix (Fin r) (Fin a) F) (γ : K)
    (X : Matrix (Fin n) (Fin a) K) : Matrix (Fin r) (Fin a) K :=
  V.map (algebraMap F K) * X +
    γ • (P.map (algebraMap F K) * (U.map (algebraMap F K) * X).transpose)

/-- An array `X : Matrix (Fin n) (Fin a) K` belongs to the transposed-parity code `(V, U, P, γ)`
if its transposed-parity syndrome vanishes. -/
def IsTransposedParityCodeword {r n a : ℕ} {F K : Type*}
    [CommSemiring F] [CommSemiring K] [Algebra F K]
    (V : Matrix (Fin r) (Fin n) F) (U : Matrix (Fin a) (Fin n) F)
    (P : Matrix (Fin r) (Fin a) F) (γ : K)
    (X : Matrix (Fin n) (Fin a) K) : Prop :=
  transposedParitySyndrome V U P γ X = 0

/-- Group-incidence matrix `U : Matrix (Fin a) (Fin n) R` assigning column `i` to standard basis
vector `e_{grp i}`. -/
def groupIncidenceMatrix {a n : ℕ} (R : Type*) [Zero R] [One R]
    (grp : Fin n → Fin a) : Matrix (Fin a) (Fin n) R :=
  Matrix.of fun g i => if grp i = g then 1 else 0

/-- Rank-one outer product `w e_gᵀ` placing vector `w` in column `g` and `0` elsewhere. -/
def colOuterBasis {a : ℕ} {R : Type*} [Zero R]
    (w : Fin a → R) (g : Fin a) : Matrix (Fin a) (Fin a) R :=
  Matrix.of fun i j => if j = g then w i else 0

/-! ## Part I: General Transposed-Parity MDS Unique-Recovery Theorems -/

/-- **Flagship Theorem 1 (General Transposed-Parity MDS Unique Recovery):**
Over any finite field `F` (of arbitrary characteristic) and field extension `K / F`, if `a = 2 ^ k`
with `1 ≤ k`, `V` is an `r × n` MDS matrix over `F`, `V, U, P` each have unit column sums, and
`γ ^ 2` has minimal-polynomial degree `a` over `F`, then the transposed-parity array code is exact
MDS: any two codewords agreeing outside an erasure set `E` of size `|E| ≤ r` are identical. -/
theorem transposed_parity_mds_unique_recovery
    {r n a k : ℕ} {F K : Type*} [Field F] [Finite F] [Field K] [Algebra F K]
    (ha : a = 2 ^ k) (hk : 1 ≤ k)
    (V : Matrix (Fin r) (Fin n) F) (U : Matrix (Fin a) (Fin n) F)
    (P : Matrix (Fin r) (Fin a) F) (γ : K)
    (hV : IsMDSMatrix V) (hV_sum : HasUnitColSums V)
    (hU_sum : HasUnitColSums U) (hP_sum : HasUnitColSums P)
    (hγ : (minpoly F (γ ^ 2)).natDegree = a)
    (E : Finset (Fin n)) (hE : E.card ≤ r)
    (X₁ X₂ : Matrix (Fin n) (Fin a) K)
    (hX₁ : IsTransposedParityCodeword V U P γ X₁)
    (hX₂ : IsTransposedParityCodeword V U P γ X₂)
    (hagree : ∀ i ∉ E, X₁ i = X₂ i) :
    X₁ = X₂ := by
  sorry

/-- **Characteristic-2 Transposed-Parity MDS Corollary:**
Over a finite field `F` of characteristic `2`, `(minpoly F γ).natDegree = a` (`a = 2 ^ k`, `1 ≤ k`)
automatically implies `(minpoly F (γ ^ 2)).natDegree = a` via Frobenius perfection, yielding exact
MDS unique recovery across all erasure sets `|E| ≤ r`. -/
theorem transposed_parity_mds_charTwo
    {r n a k : ℕ} {F K : Type*} [Field F] [Finite F] [CharP F 2] [Field K] [Algebra F K]
    (ha : a = 2 ^ k) (hk : 1 ≤ k)
    (V : Matrix (Fin r) (Fin n) F) (U : Matrix (Fin a) (Fin n) F)
    (P : Matrix (Fin r) (Fin a) F) (γ : K)
    (hV : IsMDSMatrix V) (hV_sum : HasUnitColSums V)
    (hU_sum : HasUnitColSums U) (hP_sum : HasUnitColSums P)
    (hγ : (minpoly F γ).natDegree = a)
    (E : Finset (Fin n)) (hE : E.card ≤ r)
    (X₁ X₂ : Matrix (Fin n) (Fin a) K)
    (hX₁ : IsTransposedParityCodeword V U P γ X₁)
    (hX₂ : IsTransposedParityCodeword V U P γ X₂)
    (hagree : ∀ i ∉ E, X₁ i = X₂ i) :
    X₁ = X₂ := by
  sorry

/-- **Arbitrary-Field Two-Plane (`a = 2`) Transposed-Parity MDS Theorem:**
When `a = 2`, every eigenvalue of `B = U_E V_E⁻¹ P` after factoring out `1` already lies in `F`,
so exact MDS unique recovery holds over *any* base field `F` (finite or infinite, of any
characteristic) whenever `γ ^ 2 ∉ Set.range (algebraMap F K)`. -/
theorem transposed_parity_mds_quadratic
    {r n : ℕ} {F K : Type*} [Field F] [Field K] [Algebra F K]
    (V : Matrix (Fin r) (Fin n) F) (U : Matrix (Fin 2) (Fin n) F)
    (P : Matrix (Fin r) (Fin 2) F) (γ : K)
    (hV : IsMDSMatrix V) (hV_sum : HasUnitColSums V)
    (hU_sum : HasUnitColSums U) (hP_sum : HasUnitColSums P)
    (hγ : γ ^ 2 ∉ Set.range (algebraMap F K))
    (E : Finset (Fin n)) (hE : E.card ≤ r)
    (X₁ X₂ : Matrix (Fin n) (Fin 2) K)
    (hX₁ : IsTransposedParityCodeword V U P γ X₁)
    (hX₂ : IsTransposedParityCodeword V U P γ X₂)
    (hagree : ∀ i ∉ E, X₁ i = X₂ i) :
    X₁ = X₂ := by
  sorry

/-! ## Part II: Closed-Form Systematic Encoder -/

/-- Closed-form systematic parity encoder mapping data rows `X_D : Matrix (Fin d) (Fin a) K` to
parity rows `X_P : Matrix (Fin r) (Fin a) K` for systematic check block `V = [I_r | V_D]` and
`U = [U_P | U_D]` satisfying `U_P * P = I_a` and `1 - γ ^ 2 ≠ 0`. -/
noncomputable def systematicEncode {r d a : ℕ} {F K : Type*}
    [Field F] [Field K] [Algebra F K]
    (V_D : Matrix (Fin r) (Fin d) F)
    (U_P : Matrix (Fin a) (Fin r) F) (U_D : Matrix (Fin a) (Fin d) F)
    (P : Matrix (Fin r) (Fin a) F) (γ : K)
    (X_D : Matrix (Fin d) (Fin a) K) : Matrix (Fin r) (Fin a) K :=
  let C' : Matrix (Fin r) (Fin a) K := -(V_D.map (algebraMap F K) * X_D)
  let Y₀ : Matrix (Fin a) (Fin a) K :=
    U_D.map (algebraMap F K) * X_D + U_P.map (algebraMap F K) * C'
  let Y : Matrix (Fin a) (Fin a) K := (1 - γ ^ 2)⁻¹ • (Y₀ - γ • Y₀.transpose)
  C' - γ • (P.map (algebraMap F K) * Y.transpose)

/-- **Systematic Encoding Existence, Uniqueness, and Closed-Form Characterization:**
When the first `r` columns of `V : Matrix (Fin r) (Fin (r + d)) F` form the identity matrix `I_r`,
`U_P * P = I_a`, and `1 - γ ^ 2 ≠ 0`, a stacked stripe `Fin.addCases X_P X_D` is a valid
transposed-parity codeword if and only if `X_P` equals `systematicEncode V_D U_P U_D P γ X_D`. -/
theorem systematic_codeword_iff
    {r d a : ℕ} {F K : Type*} [Field F] [Field K] [Algebra F K]
    (V : Matrix (Fin r) (Fin (r + d)) F)
    (U : Matrix (Fin a) (Fin (r + d)) F)
    (P : Matrix (Fin r) (Fin a) F) (γ : K)
    (hVP : V.submatrix id (Fin.castAdd d) = 1)
    (hUP : (U.submatrix id (Fin.castAdd d)) * P = 1)
    (hγ : 1 - γ ^ 2 ≠ 0)
    (X_P : Matrix (Fin r) (Fin a) K) (X_D : Matrix (Fin d) (Fin a) K) :
    IsTransposedParityCodeword V U P γ (Matrix.of (Fin.addCases X_P X_D)) ↔
      X_P = systematicEncode
        (V.submatrix id (Fin.natAdd r))
        (U.submatrix id (Fin.castAdd d))
        (U.submatrix id (Fin.natAdd r))
        P γ X_D := by
  sorry

/-! ## Part III: Unified Repair Determinant and Flat Single-Node Repair -/

/-- **Unified Rank-One Column-Update Determinant Identity:**
For `1 ≤ a`, `det(γ R + w e_gᵀ) = γ^a det(R) + γ^(a - 1) det(R^(g ← w))`. -/
theorem det_smul_add_colOuterBasis
    {a : ℕ} {F K : Type*} [CommRing F] [CommRing K] [Algebra F K]
    (ha : 1 ≤ a) (R : Matrix (Fin a) (Fin a) F)
    (w : Fin a → F) (g : Fin a) (γ : K) :
    (γ • R.map (algebraMap F K) + (colOuterBasis w g).map (algebraMap F K)).det =
      γ ^ a * algebraMap F K R.det +
        γ ^ (a - 1) * algebraMap F K (R.updateCol g w).det := by
  sorry

/-- Special case `R = I_a`: `det(γ I_a + w e_gᵀ) = γ^(a - 1) (γ + w_g)`. -/
theorem det_smul_one_add_colOuterBasis
    {a : ℕ} {F K : Type*} [CommRing F] [CommRing K] [Algebra F K]
    (ha : 1 ≤ a) (w : Fin a → F) (g : Fin a) (γ : K) :
    (γ • (1 : Matrix (Fin a) (Fin a) K) + (colOuterBasis w g).map (algebraMap F K)).det =
      γ ^ (a - 1) * (γ + algebraMap F K (w g)) := by
  sorry

/-- Exact shard-equivalent helper read volume of flat single-node repair for failed node `f`:
each surviving same-group peer (`i ≠ f`, `grp i = grp f`) supplies `1` full shard (`a` planes),
each participating foreign helper (`grp i ≠ grp f`, `i ∉ S_omit`) supplies `1 / a` shard (plane
`grp f` only), and each omitted node (`i ∈ S_omit`) supplies `0`. -/
def flatRepairVolume {n a : ℕ} (grp : Fin n → Fin a)
    (S_omit : Finset (Fin n)) (f : Fin n) : ℚ :=
  ∑ i ∈ Finset.univ.erase f,
    if grp i = grp f then (1 : ℚ)
    else if i ∉ S_omit then (1 : ℚ) / (a : ℚ)
    else (0 : ℚ)

/-- **Flagship Theorem 2A (Flat Single-Node Repair Unique Recovery):**
Let `U = groupIncidenceMatrix F grp`. For any failed node `f : Fin n` (data or parity), if `S_omit`
is a set of foreign nodes (`f ∉ S_omit`, `∀ i ∈ S_omit, grp i ≠ grp f`) annihilated by an `a × r`
projection `A` (`∀ i ∈ S_omit, ∀ p, (A * V) p i = 0`) with `A * P` invertible over `F`, `1 ≤ a`,
and `γ ∉ Set.range (algebraMap F K)`, then `X f` is uniquely determined by:
1. the full shards `X i` (`a` planes) of surviving same-group peers `i ≠ f`, `grp i = grp f`; and
2. the single contiguous plane `X i (grp f)` (`1 / a` shard) of participating foreign helpers
   `grp i ≠ grp f`, `i ∉ S_omit` (with zero data read from `S_omit`). -/
theorem flat_single_node_repair_unique
    {r n a : ℕ} {F K : Type*} [Field F] [Field K] [Algebra F K]
    (ha : 1 ≤ a)
    (V : Matrix (Fin r) (Fin n) F) (grp : Fin n → Fin a)
    (P : Matrix (Fin r) (Fin a) F) (γ : K)
    (hγ : γ ∉ Set.range (algebraMap F K))
    (f : Fin n) (S_omit : Finset (Fin n))
    (hf_omit : f ∉ S_omit)
    (hforeign_omit : ∀ i ∈ S_omit, grp i ≠ grp f)
    (A : Matrix (Fin a) (Fin r) F)
    (hA_omit : ∀ i ∈ S_omit, ∀ p : Fin a, (A * V) p i = 0)
    (hAP : IsUnit (A * P).det)
    (X₁ X₂ : Matrix (Fin n) (Fin a) K)
    (hX₁ : IsTransposedParityCodeword V (groupIncidenceMatrix F grp) P γ X₁)
    (hX₂ : IsTransposedParityCodeword V (groupIncidenceMatrix F grp) P γ X₂)
    (hsame : ∀ i : Fin n, i ≠ f → grp i = grp f → X₁ i = X₂ i)
    (hforeign : ∀ i : Fin n, grp i ≠ grp f → i ∉ S_omit → X₁ i (grp f) = X₂ i (grp f)) :
    X₁ f = X₂ f := by
  sorry

/-- **Exact Closed-Form Flat Single-Node Repair Bandwidth Formula:**
When group `grp f` has size `M` and `S_omit` omits `r - a` foreign helpers (`a ≤ r`,
`M + (r - a) ≤ n`, `1 ≤ a`), the exact helper volume `flatRepairVolume grp S_omit f` equals
`(M - 1) + (n - (M + (r - a))) / a`. -/
theorem flatRepairVolume_eq_formula
    {n r a M : ℕ} (ha : 1 ≤ a) (har : a ≤ r) (hMn : M + (r - a) ≤ n)
    (grp : Fin n → Fin a) (S_omit : Finset (Fin n)) (f : Fin n)
    (hM : (Finset.univ.filter fun i : Fin n => grp i = grp f).card = M)
    (hforeign_omit : ∀ i ∈ S_omit, grp i ≠ grp f)
    (hcard_omit : S_omit.card = r - a) :
    flatRepairVolume grp S_omit f =
      ((M : ℚ) - 1) + ((n - (M + (r - a)) : ℕ) : ℚ) / (a : ℚ) := by
  sorry

/-- **`Flat T16` (`64 + 16`, `n = 80, r = 16, a = 16, M = 5`) Exact Repair Bandwidth:**
Every single-node repair reads exactly `139 / 16 = 8.6875` shard-equivalents (`4` full shards +
`75` sixteenth-shards). -/
theorem flat_T16_repair_bandwidth
    (grp : Fin 80 → Fin 16) (f : Fin 80)
    (hM : (Finset.univ.filter fun i : Fin 80 => grp i = grp f).card = 5) :
    flatRepairVolume grp ∅ f = 139 / 16 := by
  sorry

/-- **`Flat T8` (`64 + 16`, `n = 80, r = 16, a = 8, M = 10`) Exact Repair Bandwidth:**
With `8` omitted foreign helpers, every single-node repair reads exactly `67 / 4 = 16.75`
shard-equivalents (`9` full shards + `62` eighth-shards). -/
theorem flat_T8_repair_bandwidth
    (grp : Fin 80 → Fin 8) (S_omit : Finset (Fin 80)) (f : Fin 80)
    (hM : (Finset.univ.filter fun i : Fin 80 => grp i = grp f).card = 10)
    (hforeign_omit : ∀ i ∈ S_omit, grp i ≠ grp f)
    (hcard_omit : S_omit.card = 8) :
    flatRepairVolume grp S_omit f = 67 / 4 := by
  sorry

/-! ## Part IV: Rack-Aware Single-Node Repair, Omission & 5-Moment Corrupt-Disk Recovery -/

/-- The `2m`-component rack evaluation vector `(1, x, ..., x^(m-1), λ, λ x, ..., λ x^(m-1))ᵀ`. -/
def rackCheckVec {m : ℕ} {R : Type*} [CommSemiring R]
    (lam x : R) : Fin (2 * m) → R :=
  fun p =>
    if p.val < m then x ^ p.val
    else lam * x ^ (p.val - m)

/-- Weighted `j`-th scalar moment of plane `grp f` aggregated locally inside remote rack `h`,
reading *only* remote disks with nonzero weight `q_weight i ≠ 0` (so stragglers with `Q(x_i) = 0`
are completely skipped). -/
def rackRemoteMoment {n m : ℕ} {F K : Type*}
    [CommRing F] [DecidableEq F] [CommRing K] [Algebra F K]
    (grp : Fin n → Fin (2 * m)) (x q_weight : Fin n → F)
    (f : Fin n) (X : Matrix (Fin n) (Fin (2 * m)) K)
    (h : Fin (2 * m)) (j : Fin m) : K :=
  ∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h ∧ q_weight i ≠ 0),
    algebraMap F K (q_weight i * (x i) ^ j.val) * X i (grp f)

/-- Exact cross-rack shard-equivalent transfer volume when each of the `(a - 1)` remote racks
transmits `m` packets of size `1 / a` shard (instantiated at `a = 2 * m`). -/
def rackCrossRackVolume {n : ℕ} (a m : ℕ) (grp : Fin n → Fin a) (f : Fin n) : ℚ :=
  ∑ _h ∈ Finset.univ.erase (grp f), (m : ℚ) / (a : ℚ)

/-- Published rack-aware minimum-storage regenerating (MSR) cross-rack cut-set lower-bound
expression `d_bar / (d_bar - k_bar + 1)` (in shard-equivalents, valid in the regime
`k_bar ≤ d_bar` where `d_bar` is the number of contacted remote racks and `k_bar = ⌊k / v⌋`). -/
def rackCutSetLowerBound (d_bar k_bar : ℕ) : ℚ :=
  (d_bar : ℚ) / ((d_bar : ℚ) - (k_bar : ℚ) + 1)

/-- **Flagship Theorem 2B (Conditional Rack-Aware Aggregated Single-Node & Omission Repair):**
Let `U = groupIncidenceMatrix F grp` across `2m` racks (`1 ≤ m`). Suppose `A_Q` maps `V` to the
`q_weight`-weighted rack evaluation vectors `q_weight i * rackCheckVec (lam_rack (grp i)) (x i)`.
Whenever *either*:
- the nonsingular recovery regime holds (`IsUnit (A_Q * P).det` and `γ ∉ Set.range (algebraMap F K)`),
  or
- the rank-`(2m - 1)` omission-restoration regime holds (`(A_Q * P).det = 0`, target-column
  replacement `((A_Q * P).updateCol (grp f) w_f)` invertible, and `γ ≠ 0`),
the failed shard `X f` is uniquely recovered from:
1. the surviving local shards `X i` (`i ≠ f`, `grp i = grp f`) inside the host rack; and
2. only `m` aggregated plane-`grp f` moments `rackRemoteMoment` from each remote rack `h ≠ grp f`
   (reading zero bytes from omitted remote disks where `q_weight i = 0`). -/
theorem rack_single_node_repair_unique
    {r n m : ℕ} {F K : Type*} [Field F] [DecidableEq F] [Field K] [Algebra F K]
    (hm : 1 ≤ m)
    (V : Matrix (Fin r) (Fin n) F) (grp : Fin n → Fin (2 * m))
    (P : Matrix (Fin r) (Fin (2 * m)) F) (γ : K)
    (x q_weight : Fin n → F) (lam_rack : Fin (2 * m) → F)
    (A_Q : Matrix (Fin (2 * m)) (Fin r) F)
    (hAQ : ∀ (p : Fin (2 * m)) (i : Fin n),
      (A_Q * V) p i = q_weight i * rackCheckVec (lam_rack (grp i)) (x i) p)
    (f : Fin n)
    (hreg :
      (IsUnit (A_Q * P).det ∧ γ ∉ Set.range (algebraMap F K)) ∨
      ((A_Q * P).det = 0 ∧
        IsUnit ((A_Q * P).updateCol (grp f)
          (fun p => q_weight f * rackCheckVec (lam_rack (grp f)) (x f) p)).det ∧
        γ ≠ 0))
    (X₁ X₂ : Matrix (Fin n) (Fin (2 * m)) K)
    (hX₁ : IsTransposedParityCodeword V (groupIncidenceMatrix F grp) P γ X₁)
    (hX₂ : IsTransposedParityCodeword V (groupIncidenceMatrix F grp) P γ X₂)
    (hlocal : ∀ i : Fin n, i ≠ f → grp i = grp f → X₁ i = X₂ i)
    (hremote : ∀ (h : Fin (2 * m)), h ≠ grp f → ∀ j : Fin m,
      rackRemoteMoment grp x q_weight f X₁ h j =
        rackRemoteMoment grp x q_weight f X₂ h j) :
    X₁ f = X₂ f := by
  sorry

/-- **`Rack T8` (`8 × 10` balanced racks, `64 + 16`, `m = 4` moments across `7` remote racks)
Cross-Rack Bandwidth vs Cut-Set Formula:**
For any balanced `8 × 10` rack partition `grp`, `Rack T8` transfers `7 / 2 = 3.50`
shard-equivalents across racks, matching the evaluated cut-set formula
`rackCutSetLowerBound 7 (64 / 10) = 7 / 2`. -/
theorem rack_T8_cross_rack_bandwidth_achieves_cutset
    (grp : Fin 80 → Fin 8)
    (hbal : ∀ r : Fin 8, (Finset.univ.filter fun i : Fin 80 => grp i = r).card = 10)
    (f : Fin 80) :
    rackCrossRackVolume 8 4 grp f = 7 / 2 ∧
      rackCutSetLowerBound 7 (64 / 10) = 7 / 2 := by
  sorry

/-- The sparse `8 × 8` rack moment-shift matrix `M(v₀,…,v₇) = (v₁, v₂, v₃, 0, v₅, v₆, v₇, c v₃)`,
parameterized by an arbitrary base-field constant `c : R` (specializing to AES byte `0x02 ≠ 0` in
`GF(256)`). -/
def rackShiftMatrix {R : Type*} [CommRing R] (c : R) : Matrix (Fin 8) (Fin 8) R :=
  Matrix.of fun i j =>
    if i.val = 0 ∧ j.val = 1 then 1
    else if i.val = 1 ∧ j.val = 2 then 1
    else if i.val = 2 ∧ j.val = 3 then 1
    else if i.val = 4 ∧ j.val = 5 then 1
    else if i.val = 5 ∧ j.val = 6 then 1
    else if i.val = 6 ∧ j.val = 7 then 1
    else if i.val = 7 ∧ j.val = 3 then c
    else 0

/-- `rackShiftMatrix c` is nilpotent of index at most `5`, and exact index `5` when `c ≠ 0`
(`M ^ 5 = 0`, while `(M ^ 4) 4 3 = c`). -/
theorem rackShiftMatrix_nilpotent {R : Type*} [CommRing R] (c : R) :
    (rackShiftMatrix c) ^ 5 = 0 ∧ ((rackShiftMatrix c) ^ 4) 4 3 = c := by
  sorry

/-- **1-Corrupt-Remote-Disk Error-Tag Algebraic Identity:**
For `x ≠ 0`, `(x I₈ - M) a(x) = x⁴ (e₃ + (λ - c / x) e₇)`. -/
theorem rack_error_tag_identity {F : Type*} [Field F]
    (c lam x : F) (hx : x ≠ 0) :
    (x • (1 : Matrix (Fin 8) (Fin 8) F) - rackShiftMatrix c).mulVec
        (rackCheckVec (m := 4) lam x) =
      fun p : Fin 8 =>
        if p.val = 3 then x ^ 4
        else if p.val = 7 then x ^ 4 * (lam - c / x)
        else 0 := by
  sorry

/-- **Isolated 5-Moment Error-Tag Injectivity Lemma:**
Whenever all node coordinates `x i` are nonzero and the scalar error tags
`i ↦ lam_rack (grp i) - c / x i` are pairwise distinct, the shifted error-tag vector
`δ • ((x i • I₈ - M) a(x i))_K` uniquely determines both the remote disk index `i` and its nonzero
corruption amplitude `δ : K`. -/
theorem rack_five_moment_error_localization
    {n : ℕ} {F K : Type*} [Field F] [Field K] [Algebra F K]
    (c : F) (grp : Fin n → Fin 8) (x : Fin n → F) (lam_rack : Fin 8 → F)
    (hx : ∀ i : Fin n, x i ≠ 0)
    (htag_inj : Function.Injective (fun i : Fin n => lam_rack (grp i) - c / x i))
    (i₁ i₂ : Fin n) (δ₁ δ₂ : K) (hδ₁ : δ₁ ≠ 0) (hδ₂ : δ₂ ≠ 0)
    (hsynd :
      (fun p : Fin 8 =>
        δ₁ * algebraMap F K
          (((x i₁ • (1 : Matrix (Fin 8) (Fin 8) F) - rackShiftMatrix c).mulVec
            (rackCheckVec (m := 4) (lam_rack (grp i₁)) (x i₁))) p)) =
      (fun p : Fin 8 =>
        δ₂ * algebraMap F K
          (((x i₂ • (1 : Matrix (Fin 8) (Fin 8) F) - rackShiftMatrix c).mulVec
            (rackCheckVec (m := 4) (lam_rack (grp i₂)) (x i₂))) p))) :
    i₁ = i₂ ∧ δ₁ = δ₂ := by
  sorry

/-- Unweighted `j`-th scalar moment (`j : Fin 5`, `4.375` shards cross-rack across `7` remote
racks) of plane `grp f` aggregated locally inside remote rack `h`. -/
def rackFiveRemoteMoment {n : ℕ} {F K : Type*}
    [CommRing F] [CommRing K] [Algebra F K]
    (grp : Fin n → Fin 8) (x : Fin n → F)
    (f : Fin n) (X : Matrix (Fin n) (Fin 8) K)
    (h : Fin 8) (j : Fin 5) : K :=
  ∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
    algebraMap F K ((x i) ^ j.val) * X i (grp f)

/-- **End-to-End 5-Moment Single-Corrupt-Remote-Disk Unique Recovery Theorem:**
Suppose `A * V` evaluates `a(x)` (`m = 4`), `A_shift * V` evaluates `x • a(x)`, and
`A_shift * P = rackShiftMatrix c * (A * P)` with `A * P` invertible over `F`,
`γ ∉ Set.range (algebraMap F K)`, nonzero coordinates `x`, and pairwise distinct scalar error tags
`i ↦ lam_rack (grp i) - c / x i`. If two codewords `X₁, X₂` agree on the surviving local shards of
host rack `grp f` (`i ≠ f`) and produce the same 5 aggregated moments on every remote rack
`h ≠ grp f` under at most one corrupted remote disk `(i₁, δ₁)` (`grp i₁ ≠ grp f`) and `(i₂, δ₂)`
(`grp i₂ ≠ grp f`), then the failed target shard is uniquely recovered (`X₁ f = X₂ f`) and the
remote corruption is uniquely identified (`(δ₁ = 0 ∧ δ₂ = 0) ∨ (i₁ = i₂ ∧ δ₁ = δ₂)`). -/
theorem rack_five_moment_corrupt_repair_unique
    {r n : ℕ} {F K : Type*} [Field F] [Field K] [Algebra F K]
    (c : F) (V : Matrix (Fin r) (Fin n) F) (grp : Fin n → Fin 8)
    (P : Matrix (Fin r) (Fin 8) F) (γ : K)
    (x : Fin n → F) (lam_rack : Fin 8 → F)
    (A A_shift : Matrix (Fin 8) (Fin r) F)
    (hA : ∀ (p : Fin 8) (i : Fin n),
      (A * V) p i = rackCheckVec (m := 4) (lam_rack (grp i)) (x i) p)
    (hA_shift : ∀ (p : Fin 8) (i : Fin n),
      (A_shift * V) p i = x i * rackCheckVec (m := 4) (lam_rack (grp i)) (x i) p)
    (hshiftP : A_shift * P = rackShiftMatrix c * (A * P))
    (hAP : IsUnit (A * P).det)
    (hγ : γ ∉ Set.range (algebraMap F K))
    (hx : ∀ i : Fin n, x i ≠ 0)
    (htag_inj : Function.Injective (fun i : Fin n => lam_rack (grp i) - c / x i))
    (f : Fin n)
    (X₁ X₂ : Matrix (Fin n) (Fin 8) K)
    (hX₁ : IsTransposedParityCodeword V (groupIncidenceMatrix F grp) P γ X₁)
    (hX₂ : IsTransposedParityCodeword V (groupIncidenceMatrix F grp) P γ X₂)
    (hlocal : ∀ i : Fin n, i ≠ f → grp i = grp f → X₁ i = X₂ i)
    (i₁ i₂ : Fin n) (hi₁ : grp i₁ ≠ grp f) (hi₂ : grp i₂ ≠ grp f)
    (δ₁ δ₂ : K)
    (hobs : ∀ (h : Fin 8), h ≠ grp f → ∀ j : Fin 5,
      rackFiveRemoteMoment grp x f X₁ h j +
        (if grp i₁ = h then algebraMap F K ((x i₁) ^ j.val) * δ₁ else 0) =
      rackFiveRemoteMoment grp x f X₂ h j +
        (if grp i₂ = h then algebraMap F K ((x i₂) ^ j.val) * δ₂ else 0)) :
    X₁ f = X₂ f ∧ ((δ₁ = 0 ∧ δ₂ = 0) ∨ (i₁ = i₂ ∧ δ₁ = δ₂)) := by
  sorry

/-! ## Part V: Symbolic Non-Vacuity Witnesses over `GF(256)` (`GaloisField 2 8`) -/

/-- **Non-Vacuity Witness 1 (`Flat T16`, `64 + 16` over `GF(256)`):**
There exist a finite degree-16 field extension `K` of `GaloisField 2 8`, twist element `γ : K`,
systematic `16 × 80` MDS matrix `V`, balanced 16-group partition `grp : Fin 80 → Fin 16` (`5`
nodes per group), and `16 × 16` parity injection `P` satisfying *all* hypotheses of:
1. `transposed_parity_mds_charTwo` (`k = 4, a = 16, r = 16, n = 80`),
2. `systematic_codeword_iff` (`V_P = I₁₆`, `U_P * P = I₁₆`, `1 - γ ^ 2 ≠ 0`), and
3. `flat_single_node_repair_unique` for *every* failed node `f : Fin 80` with `S_omit = ∅` and
   exact repair volume `139 / 16` (`8.6875` shards). -/
theorem nonvacuous_flat_T16_64_plus_16 :
    ∃ (K : Type) (_ : Field K) (_ : Fintype K) (_ : Algebra (GaloisField 2 8) K)
      (γ : K)
      (V : Matrix (Fin 16) (Fin 80) (GaloisField 2 8))
      (grp : Fin 80 → Fin 16)
      (P : Matrix (Fin 16) (Fin 16) (GaloisField 2 8)),
      Module.finrank (GaloisField 2 8) K = 16 ∧
      IsMDSMatrix V ∧
      HasUnitColSums V ∧
      HasUnitColSums (groupIncidenceMatrix (GaloisField 2 8) grp) ∧
      HasUnitColSums P ∧
      (minpoly (GaloisField 2 8) γ).natDegree = 16 ∧
      (minpoly (GaloisField 2 8) (γ ^ 2)).natDegree = 16 ∧
      V.submatrix id (Fin.castAdd 64) = 1 ∧
      ((groupIncidenceMatrix (GaloisField 2 8) grp).submatrix id (Fin.castAdd 64)) * P = 1 ∧
      1 - γ ^ 2 ≠ 0 ∧
      γ ∉ Set.range (algebraMap (GaloisField 2 8) K) ∧
      (∀ f : Fin 80,
        (Finset.univ.filter fun i : Fin 80 => grp i = grp f).card = 5 ∧
        IsUnit ((1 : Matrix (Fin 16) (Fin 16) (GaloisField 2 8)) * P).det ∧
        flatRepairVolume grp ∅ f = 139 / 16) := by
  sorry

/-- **Non-Vacuity Witness 2 (`Flat T8`, `64 + 16` over `GF(256)`):**
There exist a finite degree-8 field extension `K` of `GaloisField 2 8`, twist element `γ : K`,
systematic `16 × 80` MDS matrix `V`, balanced 8-group partition `grp : Fin 80 → Fin 8` (`10` nodes
per group), and `16 × 8` parity injection `P` satisfying *all* hypotheses of
`transposed_parity_mds_charTwo` (`k = 3, a = 8, r = 16, n = 80`), `systematic_codeword_iff`, and
for *every* failed node `f : Fin 80`, an 8-node foreign omitted set `S_omit` and `8 × 16`
projection `A` satisfying `flat_single_node_repair_unique` with exact repair volume `67 / 4`
(`16.75` shards). -/
theorem nonvacuous_flat_T8_64_plus_16 :
    ∃ (K : Type) (_ : Field K) (_ : Fintype K) (_ : Algebra (GaloisField 2 8) K)
      (γ : K)
      (V : Matrix (Fin 16) (Fin 80) (GaloisField 2 8))
      (grp : Fin 80 → Fin 8)
      (P : Matrix (Fin 16) (Fin 8) (GaloisField 2 8)),
      Module.finrank (GaloisField 2 8) K = 8 ∧
      IsMDSMatrix V ∧
      HasUnitColSums V ∧
      HasUnitColSums (groupIncidenceMatrix (GaloisField 2 8) grp) ∧
      HasUnitColSums P ∧
      (minpoly (GaloisField 2 8) γ).natDegree = 8 ∧
      (minpoly (GaloisField 2 8) (γ ^ 2)).natDegree = 8 ∧
      V.submatrix id (Fin.castAdd 64) = 1 ∧
      ((groupIncidenceMatrix (GaloisField 2 8) grp).submatrix id (Fin.castAdd 64)) * P = 1 ∧
      1 - γ ^ 2 ≠ 0 ∧
      γ ∉ Set.range (algebraMap (GaloisField 2 8) K) ∧
      (∀ f : Fin 80,
        (Finset.univ.filter fun i : Fin 80 => grp i = grp f).card = 10 ∧
        ∃ (S_omit : Finset (Fin 80)) (A : Matrix (Fin 8) (Fin 16) (GaloisField 2 8)),
          f ∉ S_omit ∧
          (∀ i ∈ S_omit, grp i ≠ grp f) ∧
          S_omit.card = 8 ∧
          (∀ i ∈ S_omit, ∀ p : Fin 8, (A * V) p i = 0) ∧
          IsUnit (A * P).det ∧
          flatRepairVolume grp S_omit f = 67 / 4) := by
  sorry

/-- **Non-Vacuity Witness 3 (`Rack T8`, `8 × 10`, `64 + 16` over `GF(256)`):**
Using 8 disjoint 10-element fibres of `x ↦ x ^ 5 + x⁻¹ ^ 5` in `(GaloisField 2 8)ˣ`, there exist
a finite degree-8 extension `(K, γ)` of `GaloisField 2 8`, systematic `16 × 80` MDS matrix `V`,
balanced 8-rack assignment `grp : Fin 80 → Fin 8` (`10` nodes per rack), injective nonzero
coordinates `x : Fin 80 → GaloisField 2 8`, rack labels `lam_rack : Fin 8 → GaloisField 2 8`,
`16 × 8` parity injection `P`, and `8 × 16` repair operator `A` satisfying *all* hypotheses of
`transposed_parity_mds_charTwo` and `rack_single_node_repair_unique` for *every* failed node
`f : Fin 80` with exact cross-rack volume `7 / 2` (`3.50` shards). -/
theorem nonvacuous_rack_T8_64_plus_16 :
    ∃ (K : Type) (_ : Field K) (_ : Fintype K) (_ : Algebra (GaloisField 2 8) K)
      (γ : K)
      (V : Matrix (Fin 16) (Fin 80) (GaloisField 2 8))
      (grp : Fin 80 → Fin 8)
      (x : Fin 80 → GaloisField 2 8)
      (lam_rack : Fin 8 → GaloisField 2 8)
      (P : Matrix (Fin 16) (Fin 8) (GaloisField 2 8))
      (A : Matrix (Fin 8) (Fin 16) (GaloisField 2 8)),
      Module.finrank (GaloisField 2 8) K = 8 ∧
      IsMDSMatrix V ∧
      HasUnitColSums V ∧
      HasUnitColSums (groupIncidenceMatrix (GaloisField 2 8) grp) ∧
      HasUnitColSums P ∧
      (minpoly (GaloisField 2 8) γ).natDegree = 8 ∧
      (minpoly (GaloisField 2 8) (γ ^ 2)).natDegree = 8 ∧
      V.submatrix id (Fin.castAdd 64) = 1 ∧
      Function.Injective x ∧
      (∀ i : Fin 80, x i ≠ 0 ∧ (x i) ^ 5 + (x i)⁻¹ ^ 5 = lam_rack (grp i)) ∧
      (∀ r : Fin 8, (Finset.univ.filter fun i : Fin 80 => grp i = r).card = 10) ∧
      (∀ (p : Fin 8) (i : Fin 80),
        (A * V) p i = 1 * rackCheckVec (m := 4) (lam_rack (grp i)) (x i) p) ∧
      IsUnit (A * P).det ∧
      γ ∉ Set.range (algebraMap (GaloisField 2 8) K) ∧
      (∀ f : Fin 80, rackCrossRackVolume 8 4 grp f = 7 / 2) := by
  sorry

end TransposedParityMds
