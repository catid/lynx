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
# Core Definitions for Transposed-Parity MDS Array Codes

Shared definitions matching `Challenge.lean` verbatim so `Solution.lean` and `Challenge.lean`
export identical definitional bodies under `lake comparator`.
-/

namespace TransposedParityMds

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

/-- Exact shard-equivalent helper read volume of flat single-node repair for failed node `f`. -/
def flatRepairVolume {n a : ℕ} (grp : Fin n → Fin a)
    (S_omit : Finset (Fin n)) (f : Fin n) : ℚ :=
  ∑ i ∈ Finset.univ.erase f,
    if grp i = grp f then (1 : ℚ)
    else if i ∉ S_omit then (1 : ℚ) / (a : ℚ)
    else (0 : ℚ)

/-- The `2m`-component rack evaluation vector `(1, x, ..., x^(m-1), λ, λ x, ..., λ x^(m-1))ᵀ`. -/
def rackCheckVec {m : ℕ} {R : Type*} [CommSemiring R]
    (lam x : R) : Fin (2 * m) → R :=
  fun p =>
    if p.val < m then x ^ p.val
    else lam * x ^ (p.val - m)

/-- Weighted `j`-th scalar moment of plane `grp f` aggregated locally inside remote rack `h`. -/
def rackRemoteMoment {n m : ℕ} {F K : Type*}
    [CommRing F] [DecidableEq F] [CommRing K] [Algebra F K]
    (grp : Fin n → Fin (2 * m)) (x q_weight : Fin n → F)
    (f : Fin n) (X : Matrix (Fin n) (Fin (2 * m)) K)
    (h : Fin (2 * m)) (j : Fin m) : K :=
  ∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h ∧ q_weight i ≠ 0),
    algebraMap F K (q_weight i * (x i) ^ j.val) * X i (grp f)

/-- Exact cross-rack shard-equivalent transfer volume across the `(a - 1)` remote racks. -/
def rackCrossRackVolume {n : ℕ} (a m : ℕ) (grp : Fin n → Fin a) (f : Fin n) : ℚ :=
  ∑ _h ∈ Finset.univ.erase (grp f), (m : ℚ) / (a : ℚ)

/-- Rack-aware MSR cross-rack cut-set lower bound `d_bar / (d_bar - k_bar + 1)`. -/
def rackCutSetLowerBound (d_bar k_bar : ℕ) : ℚ :=
  (d_bar : ℚ) / ((d_bar : ℚ) - (k_bar : ℚ) + 1)

/-- The sparse `8 × 8` rack moment-shift matrix `M(v₀,…,v₇) = (v₁, v₂, v₃, 0, v₅, v₆, v₇, c v₃)`. -/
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

/-- Unweighted `j`-th scalar moment (`j : Fin 5`) of plane `grp f` aggregated locally inside
remote rack `h`. -/
def rackFiveRemoteMoment {n : ℕ} {F K : Type*}
    [CommRing F] [CommRing K] [Algebra F K]
    (grp : Fin n → Fin 8) (x : Fin n → F)
    (f : Fin n) (X : Matrix (Fin n) (Fin 8) K)
    (h : Fin 8) (j : Fin 5) : K :=
  ∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
    algebraMap F K ((x i) ^ j.val) * X i (grp f)

end TransposedParityMds
