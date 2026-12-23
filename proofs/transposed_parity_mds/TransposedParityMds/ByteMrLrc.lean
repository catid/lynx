module

public import TransposedParityMds.Defs
public import TransposedParityMds.NonVacuity
import Mathlib.Algebra.Polynomial.Roots
import Mathlib.FieldTheory.Finite.Basic
import Mathlib.LinearAlgebra.Basis.VectorSpace
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.LinearAlgebra.Dimension.Finite
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.Tactic.FinCases

@[expose] public section

/-!
# Byte-Field (`GF(2^8)`) Maximally Recoverable LRC Mother Curves (`Profiles 311 & 312`)

Zero-`sorry`, zero-`native_decide` symbolic proofs and concrete `GaloisField 2 8` instantiations
for Lynx's byte-field (`0x11D`) MR-LRC mother profiles:
1. **Profile `311` (`20+2+3`, `prove_mr2_gf8_mother_curve_block_symmetry_and_rank`):**
   Involutory shear `S^2 = I_3`, `[A, A; B, C; C, B]` stored global block symmetry, `40`-multiply
   shared-product encoding identity, and full `3 × 3` pivot-difference rank across all four 2-group
   excess partitions `(3,0), (0,3), (2,1), (1,2)` over `GF(16) < GF(256)`.
2. **Profile `312` (`21+3+3`, `prove_mr3_gf8_coset_hyperplane_exclusion_and_rank`):**
   Hyperplane coset-sum exclusion (`∑ s_g b_g ∉ H`) preventing 3-group tag cancellation on
   `(1,1,1)` together with `(3,0,0)` and `(2,1,0)` `3 × 3` pivot-difference nonsingularity, plus
   exact `0x11D` byte verification (`∑ s_g b_g = 10 ∉ H = {0,1,214,215,78,79,152,153}`).
3. **Concrete `GaloisField 2 8` Witnesses (`prove_nonvacuous_mr2_gf256_20_2_3`,
   `prove_nonvacuous_mr3_gf256_21_3_3`):**
   Full `20`-data (`2 × 10`) and `21`-data (`3 × 7`) instantiations over `GaloisField 2 8`
   constructed purely symbolically (`0` `native_decide`).
-/

namespace TransposedParityMds

/-! ## Helper Lemmas: Characteristic-`2` Arithmetic & Subfield Linear Independence -/

private lemma char2_add_self {R : Type*} [CommRing R] [CharP R 2] (x : R) : x + x = 0 := by
  have h2 : (2 : R) = 0 := CharP.cast_eq_zero R 2
  calc x + x = 2 * x := by ring
    _ = 0 := by rw [h2, zero_mul]

private lemma char2_neg_eq {R : Type*} [CommRing R] [CharP R 2] (x : R) : -x = x := by
  have h := char2_add_self x
  calc -x = -x + (x + x) := by rw [h, add_zero]
    _ = x := by ring

private lemma char2_sub_eq_add {R : Type*} [CommRing R] [CharP R 2] (x y : R) :
    x - y = x + y := by
  rw [sub_eq_add_neg, char2_neg_eq]

private lemma char2_sq_sub_sq {R : Type*} [CommRing R] [CharP R 2] (x y : R) :
    x ^ 2 - y ^ 2 = (x - y) ^ 2 := by
  have h2 : (2 : R) = 0 := CharP.cast_eq_zero R 2
  calc x ^ 2 - y ^ 2 = (x - y) ^ 2 + 2 * (x * y - y ^ 2) := by ring
    _ = (x - y) ^ 2 := by rw [h2, zero_mul, add_zero]

private lemma char2_add_pow_16 {R : Type*} [CommRing R] [CharP R 2] (a b : R) :
    (a + b) ^ 16 = a ^ 16 + b ^ 16 := by
  have h2 : ∀ x y : R, (x + y) ^ 2 = x ^ 2 + y ^ 2 := by
    intro x y
    have htwo : (2 : R) = 0 := CharP.cast_eq_zero R 2
    calc (x + y) ^ 2 = x ^ 2 + 2 * (x * y) + y ^ 2 := by ring
      _ = x ^ 2 + y ^ 2 := by rw [htwo, zero_mul, add_zero]
  have h4 : ∀ x y : R, (x + y) ^ 4 = x ^ 4 + y ^ 4 := fun x y => by
    calc (x + y) ^ 4 = ((x + y) ^ 2) ^ 2 := by ring
      _ = (x ^ 2 + y ^ 2) ^ 2 := by rw [h2]
      _ = x ^ 4 + y ^ 4 := by rw [h2]; ring
  have h8 : ∀ x y : R, (x + y) ^ 8 = x ^ 8 + y ^ 8 := fun x y => by
    calc (x + y) ^ 8 = ((x + y) ^ 4) ^ 2 := by ring
      _ = (x ^ 4 + y ^ 4) ^ 2 := by rw [h4]
      _ = x ^ 8 + y ^ 8 := by rw [h2]; ring
  calc (a + b) ^ 16 = ((a + b) ^ 8) ^ 2 := by ring
    _ = (a ^ 8 + b ^ 8) ^ 2 := by rw [h8]
    _ = a ^ 16 + b ^ 16 := by rw [h2]; ring

private lemma zmod2_pow_16 (r : ZMod 2) : r ^ 16 = r := by
  have : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  have h2 : ∀ x : ZMod 2, x ^ 2 = x := by
    intro x
    have h := FiniteField.pow_card x
    rwa [ZMod.card 2] at h
  calc r ^ 16 = (((r ^ 2) ^ 2) ^ 2) ^ 2 := by ring
    _ = r := by rw [h2, h2, h2, h2]

private lemma not_zero_of_linear_outside_subfield
    {F : Type*} [Field F] [CharP F 2]
    {B : Set F}
    (hB_mul : ∀ x ∈ B, ∀ y ∈ B, x * y ∈ B)
    (hB_inv : ∀ x ∈ B, x⁻¹ ∈ B)
    {δ b₀ c : F} (hδ : δ ∉ B) (hb₀ : b₀ ∈ B) (hcB : c ∈ B) (hc0 : c ≠ 0) :
    b₀ + δ * c ≠ 0 := by
  intro hzero
  have hδc : δ * c = b₀ := by
    calc δ * c = (b₀ + δ * c) + b₀ := by
          rw [add_comm (b₀ + δ * c) b₀, ← add_assoc, char2_add_self, zero_add]
      _ = b₀ := by rw [hzero, zero_add]
  have hδ_eq : δ = b₀ * c⁻¹ := by
    calc δ = (δ * c) * c⁻¹ := by rw [mul_assoc, mul_inv_cancel₀ hc0, mul_one]
      _ = b₀ * c⁻¹ := by rw [hδc]
  exact hδ (hδ_eq ▸ hB_mul b₀ hb₀ c⁻¹ (hB_inv c hcB))

private lemma colMatrix3_mul_eq
    {F : Type*} [CommRing F]
    (W_inv : Matrix (Fin 3) (Fin 3) F)
    (v₀ v₁ v₂ : Fin 3 → F) :
    Matrix.of (fun r (j : Fin 3) =>
      if j.val = 0 then W_inv.mulVec v₀ r
      else if j.val = 1 then W_inv.mulVec v₁ r
      else W_inv.mulVec v₂ r) =
    W_inv * Matrix.of (fun r (j : Fin 3) =>
      if j.val = 0 then v₀ r
      else if j.val = 1 then v₁ r
      else v₂ r) := by
  ext r j
  simp only [Matrix.mul_apply, Matrix.of_apply, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
  fin_cases j <;> simp

private lemma rawColMatrix3_det
    {F : Type*} [CommRing F] (v₀ v₁ v₂ : Fin 3 → F) :
    (Matrix.of (fun r (j : Fin 3) =>
      if j.val = 0 then v₀ r
      else if j.val = 1 then v₁ r
      else v₂ r)).det =
    v₀ 0 * v₁ 1 * v₂ 2 - v₀ 0 * v₂ 1 * v₁ 2 -
    v₁ 0 * v₀ 1 * v₂ 2 + v₁ 0 * v₂ 1 * v₀ 2 +
    v₂ 0 * v₀ 1 * v₁ 2 - v₂ 0 * v₁ 1 * v₀ 2 := by
  rw [Matrix.det_fin_three]
  simp only [Matrix.of_apply, Fin.val_zero, Fin.val_one, Fin.val_two, ↓reduceIte,
     Nat.one_ne_zero, OfNat.ofNat_ne_zero, OfNat.ofNat_ne_one]

/-! ## Section 1: Profile `311` (`20+2+3`) Subfield-Cubic Mother Curve & `[A,A; B,C; C,B]` Rank -/

theorem prove_mr2_gf8_mother_curve_block_symmetry_and_rank
    {F : Type*} [Field F] [CharP F 2]
    (B : Set F)
    (hB_add : ∀ x ∈ B, ∀ y ∈ B, x + y ∈ B)
    (hB_mul : ∀ x ∈ B, ∀ y ∈ B, x * y ∈ B)
    (hB_inv : ∀ x ∈ B, x⁻¹ ∈ B)
    (α₀ δ : F) (hα₀ : α₀ ∈ B) (hδ : δ ∉ B) :
    let S := mr2ShearMatrix α₀ δ
    (S * S = 1 ∧
      ∀ t : F, S.mulVec (mr2CurveGroup0 t) = mr2CurveGroup1 α₀ δ t) ∧
    (∀ (W W_inv : Matrix (Fin 3) (Fin 3) F) (t : F),
      W_inv * W = 1 →
      W * W_inv = 1 →
      S.mulVec (fun r => W r 0) = (fun r => W r 0) →
      S.mulVec (fun r => W r 1) = (fun r => W r 2) →
      S.mulVec (fun r => W r 2) = (fun r => W r 1) →
      let g₀ := W_inv.mulVec (mr2CurveGroup0 t)
      let g₁ := W_inv.mulVec (mr2CurveGroup1 α₀ δ t)
      g₁ 0 = g₀ 0 ∧ g₁ 1 = g₀ 2 ∧ g₁ 2 = g₀ 1 ∧
      ∀ x y : F,
        let s := x + y
        let d := g₀ 1 + g₀ 2
        g₀ 0 * x + g₁ 0 * y = g₀ 0 * s ∧
        g₀ 1 * x + g₁ 1 * y = g₀ 1 * s + d * y ∧
        g₀ 2 * x + g₁ 2 * y = g₀ 1 * s + d * x) ∧
    (∀ (W_inv : Matrix (Fin 3) (Fin 3) F), IsUnit W_inv.det →
      (∀ t₀ t₁ t₂ t₃ : F,
        t₁ ≠ t₀ → t₂ ≠ t₀ → t₃ ≠ t₀ → t₂ ≠ t₁ → t₃ ≠ t₁ → t₃ ≠ t₂ →
        IsUnit (Matrix.of (fun r (j : Fin 3) =>
          if j.val = 0 then W_inv.mulVec (mr2CurveGroup0 t₁ - mr2CurveGroup0 t₀) r
          else if j.val = 1 then W_inv.mulVec (mr2CurveGroup0 t₂ - mr2CurveGroup0 t₀) r
          else W_inv.mulVec (mr2CurveGroup0 t₃ - mr2CurveGroup0 t₀) r)).det) ∧
      (∀ u₀ u₁ u₂ u₃ : F,
        u₁ ≠ u₀ → u₂ ≠ u₀ → u₃ ≠ u₀ → u₂ ≠ u₁ → u₃ ≠ u₁ → u₃ ≠ u₂ →
        IsUnit (Matrix.of (fun r (j : Fin 3) =>
          if j.val = 0 then W_inv.mulVec (mr2CurveGroup1 α₀ δ u₁ - mr2CurveGroup1 α₀ δ u₀) r
          else if j.val = 1 then W_inv.mulVec (mr2CurveGroup1 α₀ δ u₂ - mr2CurveGroup1 α₀ δ u₀) r
          else W_inv.mulVec (mr2CurveGroup1 α₀ δ u₃ - mr2CurveGroup1 α₀ δ u₀) r)).det) ∧
      (∀ t₀ t₁ t₂ u₀ u₁ : F,
        t₀ ∈ B → t₁ ∈ B → t₂ ∈ B → u₀ ∈ B → u₁ ∈ B →
        t₁ ≠ t₀ → t₂ ≠ t₀ → t₂ ≠ t₁ → u₁ ≠ u₀ →
        IsUnit (Matrix.of (fun r (j : Fin 3) =>
          if j.val = 0 then W_inv.mulVec (mr2CurveGroup0 t₁ - mr2CurveGroup0 t₀) r
          else if j.val = 1 then W_inv.mulVec (mr2CurveGroup0 t₂ - mr2CurveGroup0 t₀) r
          else W_inv.mulVec (mr2CurveGroup1 α₀ δ u₁ - mr2CurveGroup1 α₀ δ u₀) r)).det) ∧
      (∀ t₀ t₁ u₀ u₁ u₂ : F,
        t₀ ∈ B → t₁ ∈ B → u₀ ∈ B → u₁ ∈ B → u₂ ∈ B →
        t₁ ≠ t₀ → u₁ ≠ u₀ → u₂ ≠ u₀ → u₂ ≠ u₁ →
        IsUnit (Matrix.of (fun r (j : Fin 3) =>
          if j.val = 0 then W_inv.mulVec (mr2CurveGroup0 t₁ - mr2CurveGroup0 t₀) r
          else if j.val = 1 then W_inv.mulVec (mr2CurveGroup1 α₀ δ u₁ - mr2CurveGroup1 α₀ δ u₀) r
          else W_inv.mulVec (mr2CurveGroup1 α₀ δ u₂ - mr2CurveGroup1 α₀ δ u₀) r)).det)) := by
  dsimp only
  let S := mr2ShearMatrix α₀ δ
  have bAdd : ∀ {x y : F}, x ∈ B → y ∈ B → x + y ∈ B := fun hx hy => hB_add _ hx _ hy
  have bSub : ∀ {x y : F}, x ∈ B → y ∈ B → x - y ∈ B := fun hx hy => by
    rw [char2_sub_eq_add]; exact bAdd hx hy
  have bMul : ∀ {x y : F}, x ∈ B → y ∈ B → x * y ∈ B := fun hx hy => hB_mul _ hx _ hy
  have bSq : ∀ {x : F}, x ∈ B → x ^ 2 ∈ B := fun hx => by
    rw [sq]; exact bMul hx hx
  have bCube : ∀ {x : F}, x ∈ B → x ^ 3 ∈ B := fun {x} hx => by
    have : x ^ 3 = x * x ^ 2 := by ring
    rw [this]; exact bMul hx (bSq hx)
  have hS_sq : S * S = 1 := by
    ext i j
    simp only [S, mr2ShearMatrix, Matrix.mul_apply, Matrix.of_apply, Fin.sum_univ_three,
      Matrix.one_apply, Fin.val_zero, Fin.val_one, Fin.val_two]
    fin_cases i <;> fin_cases j <;> simp [char2_add_self]
  have hS_curve : ∀ t : F, S.mulVec (mr2CurveGroup0 t) = mr2CurveGroup1 α₀ δ t := by
    intro t
    ext i
    simp only [S, mr2ShearMatrix, mr2CurveGroup0, mr2CurveGroup1, Matrix.mulVec, dotProduct,
      Matrix.of_apply, Fin.sum_univ_three, Fin.val_zero, Fin.val_one, Fin.val_two]
    fin_cases i <;> simp [add_comm, add_left_comm, add_assoc]
  refine ⟨⟨hS_sq, hS_curve⟩, ?_, ?_⟩
  · -- Part 2: [A,A; B,C; C,B] block symmetry & 40-multiply shared-product identity
    intro W W_inv t hW_left hW_right hSw0 hSw1 hSw2
    let P₁₂ : Matrix (Fin 3) (Fin 3) F :=
      Matrix.of fun i j =>
        if i.val = 0 ∧ j.val = 0 then 1
        else if i.val = 1 ∧ j.val = 2 then 1
        else if i.val = 2 ∧ j.val = 1 then 1
        else 0
    have hSW : S * W = W * P₁₂ := by
      ext r j
      have hc0 := congrFun hSw0 r
      have hc1 := congrFun hSw1 r
      have hc2 := congrFun hSw2 r
      simp only [Matrix.mulVec, dotProduct, Fin.sum_univ_three] at hc0 hc1 hc2
      simp only [P₁₂, Matrix.mul_apply, Matrix.of_apply, Fin.sum_univ_three,
        Fin.val_zero, Fin.val_one, Fin.val_two]
      fin_cases j
      · simpa using hc0
      · simpa using hc1
      · simpa using hc2
    have hWinvS : W_inv * S = P₁₂ * W_inv := by
      calc W_inv * S = W_inv * S * (W * W_inv) := by rw [hW_right, Matrix.mul_one]
        _ = W_inv * (S * W) * W_inv := by simp [Matrix.mul_assoc]
        _ = W_inv * (W * P₁₂) * W_inv := by rw [hSW]
        _ = (W_inv * W) * P₁₂ * W_inv := by simp [Matrix.mul_assoc]
        _ = P₁₂ * W_inv := by rw [hW_left, Matrix.one_mul]
    have hg1_eq :
        W_inv.mulVec (mr2CurveGroup1 α₀ δ t) = P₁₂.mulVec (W_inv.mulVec (mr2CurveGroup0 t)) := by
      rw [← hS_curve t, Matrix.mulVec_mulVec, hWinvS, ← Matrix.mulVec_mulVec]
    let g₀ := W_inv.mulVec (mr2CurveGroup0 t)
    have hg10 : (W_inv.mulVec (mr2CurveGroup1 α₀ δ t)) 0 = g₀ 0 := by
      rw [hg1_eq]
      simp [P₁₂, g₀, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
    have hg11 : (W_inv.mulVec (mr2CurveGroup1 α₀ δ t)) 1 = g₀ 2 := by
      rw [hg1_eq]
      simp [P₁₂, g₀, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
    have hg12 : (W_inv.mulVec (mr2CurveGroup1 α₀ δ t)) 2 = g₀ 1 := by
      rw [hg1_eq]
      simp [P₁₂, g₀, Matrix.mulVec, dotProduct, Fin.sum_univ_three]
    refine ⟨hg10, hg11, hg12, ?_⟩
    intro x y
    rw [hg10, hg11, hg12]
    refine ⟨by ring, ?_, ?_⟩
    · calc g₀ 1 * x + g₀ 2 * y
          = (g₀ 1 * (x + y) + (g₀ 1 + g₀ 2) * y) - (g₀ 1 * y + g₀ 1 * y) := by ring
        _ = g₀ 1 * (x + y) + (g₀ 1 + g₀ 2) * y := by rw [char2_add_self, sub_zero]
    · calc g₀ 2 * x + g₀ 1 * y
          = (g₀ 1 * (x + y) + (g₀ 1 + g₀ 2) * x) - (g₀ 1 * x + g₀ 1 * x) := by ring
        _ = g₀ 1 * (x + y) + (g₀ 1 + g₀ 2) * x := by rw [char2_add_self, sub_zero]
  · -- Part 3: Full 3x3 pivot-difference rank across (3,0), (0,3), (2,1), (1,2)
    intro W_inv hWinv
    refine ⟨?_, ?_, ?_, ?_⟩
    · -- Case (3, 0): 3 differences in Group 0
      intro t₀ t₁ t₂ t₃ h10 h20 h30 h21 h31 h32
      rw [colMatrix3_mul_eq, Matrix.det_mul]
      refine IsUnit.mul hWinv (isUnit_iff_ne_zero.mpr ?_)
      rw [rawColMatrix3_det]
      simp only [Pi.sub_apply, mr2CurveGroup0, Fin.val_zero, Fin.val_one, Fin.val_two,
        ↓reduceIte, Nat.one_ne_zero, OfNat.ofNat_ne_zero, OfNat.ofNat_ne_one]
      have hdet_poly :
          (t₁ - t₀) * (t₂ ^ 2 - t₀ ^ 2) * (t₃ ^ 3 - t₀ ^ 3) -
          (t₁ - t₀) * (t₃ ^ 2 - t₀ ^ 2) * (t₂ ^ 3 - t₀ ^ 3) -
          (t₂ - t₀) * (t₁ ^ 2 - t₀ ^ 2) * (t₃ ^ 3 - t₀ ^ 3) +
          (t₂ - t₀) * (t₃ ^ 2 - t₀ ^ 2) * (t₁ ^ 3 - t₀ ^ 3) +
          (t₃ - t₀) * (t₁ ^ 2 - t₀ ^ 2) * (t₂ ^ 3 - t₀ ^ 3) -
          (t₃ - t₀) * (t₂ ^ 2 - t₀ ^ 2) * (t₁ ^ 3 - t₀ ^ 3) =
          (t₁ - t₀) * (t₂ - t₀) * (t₃ - t₀) * (t₂ - t₁) * (t₃ - t₁) * (t₃ - t₂) := by ring
      rw [hdet_poly]
      exact mul_ne_zero (mul_ne_zero (mul_ne_zero (mul_ne_zero (mul_ne_zero
        (sub_ne_zero.mpr h10) (sub_ne_zero.mpr h20)) (sub_ne_zero.mpr h30))
        (sub_ne_zero.mpr h21)) (sub_ne_zero.mpr h31)) (sub_ne_zero.mpr h32)
    · -- Case (0, 3): 3 differences in Group 1
      intro u₀ u₁ u₂ u₃ h10 h20 h30 h21 h31 h32
      rw [colMatrix3_mul_eq, Matrix.det_mul]
      refine IsUnit.mul hWinv (isUnit_iff_ne_zero.mpr ?_)
      rw [rawColMatrix3_det]
      simp only [Pi.sub_apply, mr2CurveGroup1, Fin.val_zero, Fin.val_one, Fin.val_two,
        ↓reduceIte, Nat.one_ne_zero, OfNat.ofNat_ne_zero, OfNat.ofNat_ne_one]
      have hdet_poly :
          (u₁ - u₀) * (u₂ ^ 2 - u₀ ^ 2) * ((u₃ ^ 3 + α₀ * u₃ + δ * u₃ ^ 2) - (u₀ ^ 3 + α₀ * u₀ + δ * u₀ ^ 2)) -
          (u₁ - u₀) * (u₃ ^ 2 - u₀ ^ 2) * ((u₂ ^ 3 + α₀ * u₂ + δ * u₂ ^ 2) - (u₀ ^ 3 + α₀ * u₀ + δ * u₀ ^ 2)) -
          (u₂ - u₀) * (u₁ ^ 2 - u₀ ^ 2) * ((u₃ ^ 3 + α₀ * u₃ + δ * u₃ ^ 2) - (u₀ ^ 3 + α₀ * u₀ + δ * u₀ ^ 2)) +
          (u₂ - u₀) * (u₃ ^ 2 - u₀ ^ 2) * ((u₁ ^ 3 + α₀ * u₁ + δ * u₁ ^ 2) - (u₀ ^ 3 + α₀ * u₀ + δ * u₀ ^ 2)) +
          (u₃ - u₀) * (u₁ ^ 2 - u₀ ^ 2) * ((u₂ ^ 3 + α₀ * u₂ + δ * u₂ ^ 2) - (u₀ ^ 3 + α₀ * u₀ + δ * u₀ ^ 2)) -
          (u₃ - u₀) * (u₂ ^ 2 - u₀ ^ 2) * ((u₁ ^ 3 + α₀ * u₁ + δ * u₁ ^ 2) - (u₀ ^ 3 + α₀ * u₀ + δ * u₀ ^ 2)) =
          (u₁ - u₀) * (u₂ - u₀) * (u₃ - u₀) * (u₂ - u₁) * (u₃ - u₁) * (u₃ - u₂) := by ring
      rw [hdet_poly]
      exact mul_ne_zero (mul_ne_zero (mul_ne_zero (mul_ne_zero (mul_ne_zero
        (sub_ne_zero.mpr h10) (sub_ne_zero.mpr h20)) (sub_ne_zero.mpr h30))
        (sub_ne_zero.mpr h21)) (sub_ne_zero.mpr h31)) (sub_ne_zero.mpr h32)
    · -- Case (2, 1): 2 differences in Group 0 + 1 difference in Group 1
      intro t₀ t₁ t₂ u₀ u₁ ht₀ ht₁ ht₂ hu₀ hu₁ h10 h20 h21 hu10
      rw [colMatrix3_mul_eq, Matrix.det_mul]
      refine IsUnit.mul hWinv (isUnit_iff_ne_zero.mpr ?_)
      rw [rawColMatrix3_det]
      simp only [Pi.sub_apply, mr2CurveGroup0, mr2CurveGroup1, Fin.val_zero, Fin.val_one,
        Fin.val_two, ↓reduceIte, Nat.one_ne_zero, OfNat.ofNat_ne_zero, OfNat.ofNat_ne_one]
      let b₀ : F :=
        (t₁ - t₀) * (t₂ ^ 2 - t₀ ^ 2) * ((u₁ ^ 3 + α₀ * u₁) - (u₀ ^ 3 + α₀ * u₀)) -
        (t₁ - t₀) * (u₁ ^ 2 - u₀ ^ 2) * (t₂ ^ 3 - t₀ ^ 3) -
        (t₂ - t₀) * (t₁ ^ 2 - t₀ ^ 2) * ((u₁ ^ 3 + α₀ * u₁) - (u₀ ^ 3 + α₀ * u₀)) +
        (t₂ - t₀) * (u₁ ^ 2 - u₀ ^ 2) * (t₁ ^ 3 - t₀ ^ 3) +
        (u₁ - u₀) * (t₁ ^ 2 - t₀ ^ 2) * (t₂ ^ 3 - t₀ ^ 3) -
        (u₁ - u₀) * (t₂ ^ 2 - t₀ ^ 2) * (t₁ ^ 3 - t₀ ^ 3)
      let c : F := (u₁ ^ 2 - u₀ ^ 2) * (t₁ - t₀) * (t₂ - t₀) * (t₂ - t₁)
      have hdet_poly :
          (t₁ - t₀) * (t₂ ^ 2 - t₀ ^ 2) * ((u₁ ^ 3 + α₀ * u₁ + δ * u₁ ^ 2) - (u₀ ^ 3 + α₀ * u₀ + δ * u₀ ^ 2)) -
          (t₁ - t₀) * (u₁ ^ 2 - u₀ ^ 2) * (t₂ ^ 3 - t₀ ^ 3) -
          (t₂ - t₀) * (t₁ ^ 2 - t₀ ^ 2) * ((u₁ ^ 3 + α₀ * u₁ + δ * u₁ ^ 2) - (u₀ ^ 3 + α₀ * u₀ + δ * u₀ ^ 2)) +
          (t₂ - t₀) * (u₁ ^ 2 - u₀ ^ 2) * (t₁ ^ 3 - t₀ ^ 3) +
          (u₁ - u₀) * (t₁ ^ 2 - t₀ ^ 2) * (t₂ ^ 3 - t₀ ^ 3) -
          (u₁ - u₀) * (t₂ ^ 2 - t₀ ^ 2) * (t₁ ^ 3 - t₀ ^ 3) =
          b₀ + δ * c := by dsimp only [b₀, c]; ring
      rw [hdet_poly]
      have hb₀B : b₀ ∈ B :=
        bSub (bAdd (bAdd (bSub (bSub
          (bMul (bMul (bSub ht₁ ht₀) (bSub (bSq ht₂) (bSq ht₀)))
            (bSub (bAdd (bCube hu₁) (bMul hα₀ hu₁)) (bAdd (bCube hu₀) (bMul hα₀ hu₀))))
          (bMul (bMul (bSub ht₁ ht₀) (bSub (bSq hu₁) (bSq hu₀))) (bSub (bCube ht₂) (bCube ht₀))))
          (bMul (bMul (bSub ht₂ ht₀) (bSub (bSq ht₁) (bSq ht₀)))
            (bSub (bAdd (bCube hu₁) (bMul hα₀ hu₁)) (bAdd (bCube hu₀) (bMul hα₀ hu₀)))))
          (bMul (bMul (bSub ht₂ ht₀) (bSub (bSq hu₁) (bSq hu₀))) (bSub (bCube ht₁) (bCube ht₀))))
          (bMul (bMul (bSub hu₁ hu₀) (bSub (bSq ht₁) (bSq ht₀))) (bSub (bCube ht₂) (bCube ht₀))))
          (bMul (bMul (bSub hu₁ hu₀) (bSub (bSq ht₂) (bSq ht₀))) (bSub (bCube ht₁) (bCube ht₀)))
      have hcB : c ∈ B :=
        bMul (bMul (bMul (bSub (bSq hu₁) (bSq hu₀)) (bSub ht₁ ht₀)) (bSub ht₂ ht₀)) (bSub ht₂ ht₁)
      have hc0 : c ≠ 0 := by
        dsimp only [c]
        rw [char2_sq_sub_sq]
        exact mul_ne_zero (mul_ne_zero (mul_ne_zero (pow_ne_zero 2 (sub_ne_zero.mpr hu10))
          (sub_ne_zero.mpr h10)) (sub_ne_zero.mpr h20)) (sub_ne_zero.mpr h21)
      exact not_zero_of_linear_outside_subfield hB_mul hB_inv hδ hb₀B hcB hc0
    · -- Case (1, 2): 1 difference in Group 0 + 2 differences in Group 1
      intro t₀ t₁ u₀ u₁ u₂ ht₀ ht₁ hu₀ hu₁ hu₂ ht10 hu10 hu20 hu21
      rw [colMatrix3_mul_eq, Matrix.det_mul]
      refine IsUnit.mul hWinv (isUnit_iff_ne_zero.mpr ?_)
      rw [rawColMatrix3_det]
      simp only [Pi.sub_apply, mr2CurveGroup0, mr2CurveGroup1, Fin.val_zero, Fin.val_one,
        Fin.val_two, ↓reduceIte, Nat.one_ne_zero, OfNat.ofNat_ne_zero, OfNat.ofNat_ne_one]
      let b₁ : F :=
        (t₁ - t₀) * (u₁ ^ 2 - u₀ ^ 2) * ((u₂ ^ 3 + α₀ * u₂) - (u₀ ^ 3 + α₀ * u₀)) -
        (t₁ - t₀) * (u₂ ^ 2 - u₀ ^ 2) * ((u₁ ^ 3 + α₀ * u₁) - (u₀ ^ 3 + α₀ * u₀)) -
        (u₁ - u₀) * (t₁ ^ 2 - t₀ ^ 2) * ((u₂ ^ 3 + α₀ * u₂) - (u₀ ^ 3 + α₀ * u₀)) +
        (u₁ - u₀) * (u₂ ^ 2 - u₀ ^ 2) * (t₁ ^ 3 - t₀ ^ 3) +
        (u₂ - u₀) * (t₁ ^ 2 - t₀ ^ 2) * ((u₁ ^ 3 + α₀ * u₁) - (u₀ ^ 3 + α₀ * u₀)) -
        (u₂ - u₀) * (u₁ ^ 2 - u₀ ^ 2) * (t₁ ^ 3 - t₀ ^ 3)
      let c₁ : F := -((t₁ ^ 2 - t₀ ^ 2) * (u₁ - u₀) * (u₂ - u₀) * (u₂ - u₁))
      have hdet_poly :
          (t₁ - t₀) * (u₁ ^ 2 - u₀ ^ 2) * ((u₂ ^ 3 + α₀ * u₂ + δ * u₂ ^ 2) - (u₀ ^ 3 + α₀ * u₀ + δ * u₀ ^ 2)) -
          (t₁ - t₀) * (u₂ ^ 2 - u₀ ^ 2) * ((u₁ ^ 3 + α₀ * u₁ + δ * u₁ ^ 2) - (u₀ ^ 3 + α₀ * u₀ + δ * u₀ ^ 2)) -
          (u₁ - u₀) * (t₁ ^ 2 - t₀ ^ 2) * ((u₂ ^ 3 + α₀ * u₂ + δ * u₂ ^ 2) - (u₀ ^ 3 + α₀ * u₀ + δ * u₀ ^ 2)) +
          (u₁ - u₀) * (u₂ ^ 2 - u₀ ^ 2) * (t₁ ^ 3 - t₀ ^ 3) +
          (u₂ - u₀) * (t₁ ^ 2 - t₀ ^ 2) * ((u₁ ^ 3 + α₀ * u₁ + δ * u₁ ^ 2) - (u₀ ^ 3 + α₀ * u₀ + δ * u₀ ^ 2)) -
          (u₂ - u₀) * (u₁ ^ 2 - u₀ ^ 2) * (t₁ ^ 3 - t₀ ^ 3) =
          b₁ + δ * c₁ := by dsimp only [b₁, c₁]; ring
      rw [hdet_poly]
      have hb₁B : b₁ ∈ B :=
        bSub (bAdd (bAdd (bSub (bSub
          (bMul (bMul (bSub ht₁ ht₀) (bSub (bSq hu₁) (bSq hu₀)))
            (bSub (bAdd (bCube hu₂) (bMul hα₀ hu₂)) (bAdd (bCube hu₀) (bMul hα₀ hu₀))))
          (bMul (bMul (bSub ht₁ ht₀) (bSub (bSq hu₂) (bSq hu₀)))
            (bSub (bAdd (bCube hu₁) (bMul hα₀ hu₁)) (bAdd (bCube hu₀) (bMul hα₀ hu₀)))))
          (bMul (bMul (bSub hu₁ hu₀) (bSub (bSq ht₁) (bSq ht₀)))
            (bSub (bAdd (bCube hu₂) (bMul hα₀ hu₂)) (bAdd (bCube hu₀) (bMul hα₀ hu₀)))))
          (bMul (bMul (bSub hu₁ hu₀) (bSub (bSq hu₂) (bSq hu₀))) (bSub (bCube ht₁) (bCube ht₀))))
          (bMul (bMul (bSub hu₂ hu₀) (bSub (bSq ht₁) (bSq ht₀)))
            (bSub (bAdd (bCube hu₁) (bMul hα₀ hu₁)) (bAdd (bCube hu₀) (bMul hα₀ hu₀)))))
          (bMul (bMul (bSub hu₂ hu₀) (bSub (bSq hu₁) (bSq hu₀))) (bSub (bCube ht₁) (bCube ht₀)))
      have hc₁B : c₁ ∈ B := by
        dsimp only [c₁]
        rw [char2_neg_eq]
        exact bMul (bMul (bMul (bSub (bSq ht₁) (bSq ht₀)) (bSub hu₁ hu₀)) (bSub hu₂ hu₀)) (bSub hu₂ hu₁)
      have hc₁0 : c₁ ≠ 0 := by
        dsimp only [c₁]
        rw [char2_neg_eq, char2_sq_sub_sq]
        exact mul_ne_zero (mul_ne_zero (mul_ne_zero (pow_ne_zero 2 (sub_ne_zero.mpr ht10))
          (sub_ne_zero.mpr hu10)) (sub_ne_zero.mpr hu20)) (sub_ne_zero.mpr hu21)
      exact not_zero_of_linear_outside_subfield hB_mul hB_inv hδ hb₁B hc₁B hc₁0

/-! ## Section 2: Profile `312` (`21+3+3`) Hyperplane Coset-Sum Exclusion (`∑ s_g b_g = 10 ∉ H`) -/

private lemma mr3_0x11D_coset_tag_certificate :
    let H₃₁₂ : Finset ℕ := {0, 1, 214, 215, 78, 79, 152, 153}
    let s₀ : ℕ := 1 ^^^ 214
    let s₁ : ℕ := 0 ^^^ 214
    let s₂ : ℕ := 0 ^^^ 1
    let τ : ℕ := gf256ByteMul0x11D s₀ 79 ^^^ gf256ByteMul0x11D s₁ 0 ^^^ gf256ByteMul0x11D s₂ 0
    H₃₁₂.card = 8 ∧
    (∀ x ∈ H₃₁₂, ∀ y ∈ H₃₁₂, (x ^^^ y) ∈ H₃₁₂) ∧
    s₀ = 215 ∧ s₁ = 214 ∧ s₂ = 1 ∧
    τ = 10 ∧
    τ ∉ H₃₁₂ ∧
    0 ∉ H₃₁₂.image (fun h => h ^^^ τ) := by
  decide

theorem prove_mr3_gf8_coset_hyperplane_exclusion_and_rank
    {F : Type*} [Field F] [CharP F 2]
    (B : Set F)
    (hB_add : ∀ x ∈ B, ∀ y ∈ B, x + y ∈ B)
    (hB_mul : ∀ x ∈ B, ∀ y ∈ B, x * y ∈ B)
    (hB_inv : ∀ x ∈ B, x⁻¹ ∈ B)
    (η : F) (hη : η ∉ B)
    (H : Set F) (hHB : H ⊆ B)
    (hH_add : ∀ x ∈ H, ∀ y ∈ H, x + y ∈ H)
    (a b A f e : Fin 3 → F)
    (ha_B : ∀ g, a g ∈ B) (ha_inj : Function.Injective a)
    (hb_B : ∀ g, b g ∈ B)
    (hA_B : ∀ g, A g ∈ B) (hA_ne : ∀ g, A g ≠ 0)
    (hf_B : ∀ g, f g ∈ B) (he_B : ∀ g, e g ∈ B)
    (hcoset_excl : (a 1 + a 2) * b 0 + (a 0 + a 2) * b 1 + (a 0 + a 1) * b 2 ∉ H)
    (W_inv : Matrix (Fin 3) (Fin 3) F) (hWinv : IsUnit W_inv.det) :
    let s₀ := a 1 + a 2
    let s₁ := a 0 + a 2
    let s₂ := a 0 + a 1
    let v (g : Fin 3) (t : F) := mr3CosetCurve (b g) (A g) (f g) (e g) η (a g) t
    (∀ (g : Fin 3) (t₀ t₁ t₂ t₃ : F),
      t₁ ≠ t₀ → t₂ ≠ t₀ → t₃ ≠ t₀ → t₂ ≠ t₁ → t₃ ≠ t₁ → t₃ ≠ t₂ →
      IsUnit (Matrix.of (fun r (j : Fin 3) =>
        if j.val = 0 then W_inv.mulVec (v g t₁ - v g t₀) r
        else if j.val = 1 then W_inv.mulVec (v g t₂ - v g t₀) r
        else W_inv.mulVec (v g t₃ - v g t₀) r)).det) ∧
    (∀ (g₁ g₂ : Fin 3) (t₀ t₁ t₂ u₀ u₁ : F),
      g₁ ≠ g₂ →
      t₀ ∈ B → t₁ ∈ B → t₂ ∈ B → u₀ ∈ B → u₁ ∈ B →
      t₁ ≠ t₀ → t₂ ≠ t₀ → t₂ ≠ t₁ → u₁ ≠ u₀ →
      IsUnit (Matrix.of (fun r (j : Fin 3) =>
        if j.val = 0 then W_inv.mulVec (v g₁ t₁ - v g₁ t₀) r
        else if j.val = 1 then W_inv.mulVec (v g₁ t₂ - v g₁ t₀) r
        else W_inv.mulVec (v g₂ u₁ - v g₂ u₀) r)).det) ∧
    (∀ (t₀ t₁ : Fin 3 → F),
      (∀ g, t₀ g ∈ B ∧ t₁ g ∈ B ∧ t₁ g ≠ t₀ g) →
      s₀ * (t₁ 0 + t₀ 0) ∈ H →
      s₁ * (t₁ 1 + t₀ 1) ∈ H →
      s₂ * (t₁ 2 + t₀ 2) ∈ H →
      IsUnit (Matrix.of (fun r (j : Fin 3) =>
        if j.val = 0 then W_inv.mulVec (v 0 (t₁ 0) - v 0 (t₀ 0)) r
        else if j.val = 1 then W_inv.mulVec (v 1 (t₁ 1) - v 1 (t₀ 1)) r
        else W_inv.mulVec (v 2 (t₁ 2) - v 2 (t₀ 2)) r)).det) ∧
    (let H₃₁₂ : Finset ℕ := {0, 1, 214, 215, 78, 79, 152, 153}
     let τ₃₁₂ : ℕ :=
       gf256ByteMul0x11D (1 ^^^ 214) 79 ^^^
       gf256ByteMul0x11D (0 ^^^ 214) 0 ^^^
       gf256ByteMul0x11D (0 ^^^ 1) 0
     H₃₁₂.card = 8 ∧
     (∀ x ∈ H₃₁₂, ∀ y ∈ H₃₁₂, (x ^^^ y) ∈ H₃₁₂) ∧
     τ₃₁₂ = 10 ∧
     τ₃₁₂ ∉ H₃₁₂ ∧
     0 ∉ H₃₁₂.image (fun h => h ^^^ τ₃₁₂)) := by
  dsimp only
  have bAdd : ∀ {x y : F}, x ∈ B → y ∈ B → x + y ∈ B := fun hx hy => hB_add _ hx _ hy
  have bSub : ∀ {x y : F}, x ∈ B → y ∈ B → x - y ∈ B := fun hx hy => by
    rw [char2_sub_eq_add]; exact bAdd hx hy
  have bMul : ∀ {x y : F}, x ∈ B → y ∈ B → x * y ∈ B := fun hx hy => hB_mul _ hx _ hy
  have bSq : ∀ {x : F}, x ∈ B → x ^ 2 ∈ B := fun hx => by
    rw [sq]; exact bMul hx hx
  have bCube : ∀ {x : F}, x ∈ B → x ^ 3 ∈ B := fun {x} hx => by
    have : x ^ 3 = x * x ^ 2 := by ring
    rw [this]; exact bMul hx (bSq hx)
  have hvB_part : ∀ (g : Fin 3) (x y : F), x ∈ B → y ∈ B →
      (A g * x ^ 3 + f g * x ^ 2 + e g * x) - (A g * y ^ 3 + f g * y ^ 2 + e g * y) ∈ B ∧
      (x ^ 2 + b g * x) - (y ^ 2 + b g * y) ∈ B := fun g _ _ hx hy =>
    ⟨bSub (bAdd (bAdd (bMul (hA_B g) (bCube hx)) (bMul (hf_B g) (bSq hx))) (bMul (he_B g) hx))
      (bAdd (bAdd (bMul (hA_B g) (bCube hy)) (bMul (hf_B g) (bSq hy))) (bMul (he_B g) hy)),
     bSub (bAdd (bSq hx) (bMul (hb_B g) hx)) (bAdd (bSq hy) (bMul (hb_B g) hy))⟩
  refine ⟨?_, ?_, ?_, ?_⟩
  · -- (1) Single-group (3, 0, 0) case
    intro g t₀ t₁ t₂ t₃ h10 h20 h30 h21 h31 h32
    rw [colMatrix3_mul_eq, Matrix.det_mul]
    refine IsUnit.mul hWinv (isUnit_iff_ne_zero.mpr ?_)
    rw [rawColMatrix3_det]
    simp only [Pi.sub_apply, mr3CosetCurve, Fin.val_zero, Fin.val_one, Fin.val_two,
      ↓reduceIte, Nat.one_ne_zero, OfNat.ofNat_ne_zero, OfNat.ofNat_ne_one]
    have hdet_poly :
        (t₁ - t₀) * ((t₂ ^ 2 + b g * t₂) - (t₀ ^ 2 + b g * t₀)) *
          ((A g * t₃ ^ 3 + f g * t₃ ^ 2 + (e g + η * a g) * t₃) - (A g * t₀ ^ 3 + f g * t₀ ^ 2 + (e g + η * a g) * t₀)) -
        (t₁ - t₀) * ((t₃ ^ 2 + b g * t₃) - (t₀ ^ 2 + b g * t₀)) *
          ((A g * t₂ ^ 3 + f g * t₂ ^ 2 + (e g + η * a g) * t₂) - (A g * t₀ ^ 3 + f g * t₀ ^ 2 + (e g + η * a g) * t₀)) -
        (t₂ - t₀) * ((t₁ ^ 2 + b g * t₁) - (t₀ ^ 2 + b g * t₀)) *
          ((A g * t₃ ^ 3 + f g * t₃ ^ 2 + (e g + η * a g) * t₃) - (A g * t₀ ^ 3 + f g * t₀ ^ 2 + (e g + η * a g) * t₀)) +
        (t₂ - t₀) * ((t₃ ^ 2 + b g * t₃) - (t₀ ^ 2 + b g * t₀)) *
          ((A g * t₁ ^ 3 + f g * t₁ ^ 2 + (e g + η * a g) * t₁) - (A g * t₀ ^ 3 + f g * t₀ ^ 2 + (e g + η * a g) * t₀)) +
        (t₃ - t₀) * ((t₁ ^ 2 + b g * t₁) - (t₀ ^ 2 + b g * t₀)) *
          ((A g * t₂ ^ 3 + f g * t₂ ^ 2 + (e g + η * a g) * t₂) - (A g * t₀ ^ 3 + f g * t₀ ^ 2 + (e g + η * a g) * t₀)) -
        (t₃ - t₀) * ((t₂ ^ 2 + b g * t₂) - (t₀ ^ 2 + b g * t₀)) *
          ((A g * t₁ ^ 3 + f g * t₁ ^ 2 + (e g + η * a g) * t₁) - (A g * t₀ ^ 3 + f g * t₀ ^ 2 + (e g + η * a g) * t₀)) =
        A g * ((t₁ - t₀) * (t₂ - t₀) * (t₃ - t₀) * (t₂ - t₁) * (t₃ - t₁) * (t₃ - t₂)) := by ring
    rw [hdet_poly]
    exact mul_ne_zero (hA_ne g) (mul_ne_zero (mul_ne_zero (mul_ne_zero (mul_ne_zero (mul_ne_zero
      (sub_ne_zero.mpr h10) (sub_ne_zero.mpr h20)) (sub_ne_zero.mpr h30))
      (sub_ne_zero.mpr h21)) (sub_ne_zero.mpr h31)) (sub_ne_zero.mpr h32))
  · -- (2) Two-group (2, 1, 0) case
    intro g₁ g₂ t₀ t₁ t₂ u₀ u₁ hg12 ht₀ ht₁ ht₂ hu₀ hu₁ h10 h20 h21 hu10
    rw [colMatrix3_mul_eq, Matrix.det_mul]
    refine IsUnit.mul hWinv (isUnit_iff_ne_zero.mpr ?_)
    rw [rawColMatrix3_det]
    simp only [Pi.sub_apply, mr3CosetCurve, Fin.val_zero, Fin.val_one, Fin.val_two,
      ↓reduceIte, Nat.one_ne_zero, OfNat.ofNat_ne_zero, OfNat.ofNat_ne_one]
    let q₁ := (t₁ ^ 2 + b g₁ * t₁) - (t₀ ^ 2 + b g₁ * t₀)
    let q₂ := (t₂ ^ 2 + b g₁ * t₂) - (t₀ ^ 2 + b g₁ * t₀)
    let qu := (u₁ ^ 2 + b g₂ * u₁) - (u₀ ^ 2 + b g₂ * u₀)
    let z₁ := (A g₁ * t₁ ^ 3 + f g₁ * t₁ ^ 2 + e g₁ * t₁) - (A g₁ * t₀ ^ 3 + f g₁ * t₀ ^ 2 + e g₁ * t₀)
    let z₂ := (A g₁ * t₂ ^ 3 + f g₁ * t₂ ^ 2 + e g₁ * t₂) - (A g₁ * t₀ ^ 3 + f g₁ * t₀ ^ 2 + e g₁ * t₀)
    let zu := (A g₂ * u₁ ^ 3 + f g₂ * u₁ ^ 2 + e g₂ * u₁) - (A g₂ * u₀ ^ 3 + f g₂ * u₀ ^ 2 + e g₂ * u₀)
    let β₀ : F :=
      (t₁ - t₀) * q₂ * zu - (t₁ - t₀) * qu * z₂ -
      (t₂ - t₀) * q₁ * zu + (t₂ - t₀) * qu * z₁ +
      (u₁ - u₀) * q₁ * z₂ - (u₁ - u₀) * q₂ * z₁
    let β₁ : F := (a g₂ - a g₁) * (u₁ - u₀) * (t₁ - t₀) * (t₂ - t₀) * (t₂ - t₁)
    have hdet_eq :
        (t₁ - t₀) * ((t₂ ^ 2 + b g₁ * t₂) - (t₀ ^ 2 + b g₁ * t₀)) *
          ((A g₂ * u₁ ^ 3 + f g₂ * u₁ ^ 2 + (e g₂ + η * a g₂) * u₁) -
           (A g₂ * u₀ ^ 3 + f g₂ * u₀ ^ 2 + (e g₂ + η * a g₂) * u₀)) -
        (t₁ - t₀) * ((u₁ ^ 2 + b g₂ * u₁) - (u₀ ^ 2 + b g₂ * u₀)) *
          ((A g₁ * t₂ ^ 3 + f g₁ * t₂ ^ 2 + (e g₁ + η * a g₁) * t₂) -
           (A g₁ * t₀ ^ 3 + f g₁ * t₀ ^ 2 + (e g₁ + η * a g₁) * t₀)) -
        (t₂ - t₀) * ((t₁ ^ 2 + b g₁ * t₁) - (t₀ ^ 2 + b g₁ * t₀)) *
          ((A g₂ * u₁ ^ 3 + f g₂ * u₁ ^ 2 + (e g₂ + η * a g₂) * u₁) -
           (A g₂ * u₀ ^ 3 + f g₂ * u₀ ^ 2 + (e g₂ + η * a g₂) * u₀)) +
        (t₂ - t₀) * ((u₁ ^ 2 + b g₂ * u₁) - (u₀ ^ 2 + b g₂ * u₀)) *
          ((A g₁ * t₁ ^ 3 + f g₁ * t₁ ^ 2 + (e g₁ + η * a g₁) * t₁) -
           (A g₁ * t₀ ^ 3 + f g₁ * t₀ ^ 2 + (e g₁ + η * a g₁) * t₀)) +
        (u₁ - u₀) * ((t₁ ^ 2 + b g₁ * t₁) - (t₀ ^ 2 + b g₁ * t₀)) *
          ((A g₁ * t₂ ^ 3 + f g₁ * t₂ ^ 2 + (e g₁ + η * a g₁) * t₂) -
           (A g₁ * t₀ ^ 3 + f g₁ * t₀ ^ 2 + (e g₁ + η * a g₁) * t₀)) -
        (u₁ - u₀) * ((t₂ ^ 2 + b g₁ * t₂) - (t₀ ^ 2 + b g₁ * t₀)) *
          ((A g₁ * t₁ ^ 3 + f g₁ * t₁ ^ 2 + (e g₁ + η * a g₁) * t₁) -
           (A g₁ * t₀ ^ 3 + f g₁ * t₀ ^ 2 + (e g₁ + η * a g₁) * t₀)) =
        β₀ + η * β₁ := by dsimp only [β₀, β₁, q₁, q₂, qu, z₁, z₂, zu]; ring
    rw [hdet_eq]
    have hq1B : q₁ ∈ B := (hvB_part g₁ t₁ t₀ ht₁ ht₀).2
    have hq2B : q₂ ∈ B := (hvB_part g₁ t₂ t₀ ht₂ ht₀).2
    have hquB : qu ∈ B := (hvB_part g₂ u₁ u₀ hu₁ hu₀).2
    have hz1B : z₁ ∈ B := (hvB_part g₁ t₁ t₀ ht₁ ht₀).1
    have hz2B : z₂ ∈ B := (hvB_part g₁ t₂ t₀ ht₂ ht₀).1
    have hzuB : zu ∈ B := (hvB_part g₂ u₁ u₀ hu₁ hu₀).1
    have hβ₀B : β₀ ∈ B :=
      bSub (bAdd (bAdd (bSub (bSub
        (bMul (bMul (bSub ht₁ ht₀) hq2B) hzuB)
        (bMul (bMul (bSub ht₁ ht₀) hquB) hz2B))
        (bMul (bMul (bSub ht₂ ht₀) hq1B) hzuB))
        (bMul (bMul (bSub ht₂ ht₀) hquB) hz1B))
        (bMul (bMul (bSub hu₁ hu₀) hq1B) hz2B))
        (bMul (bMul (bSub hu₁ hu₀) hq2B) hz1B)
    have hβ₁B : β₁ ∈ B :=
      bMul (bMul (bMul (bMul (bSub (ha_B g₂) (ha_B g₁)) (bSub hu₁ hu₀)) (bSub ht₁ ht₀))
        (bSub ht₂ ht₀)) (bSub ht₂ ht₁)
    have ha_ne : a g₂ ≠ a g₁ := fun h => hg12 (ha_inj h.symm)
    have hβ₁0 : β₁ ≠ 0 := mul_ne_zero (mul_ne_zero (mul_ne_zero (mul_ne_zero
      (sub_ne_zero.mpr ha_ne) (sub_ne_zero.mpr hu10)) (sub_ne_zero.mpr h10))
      (sub_ne_zero.mpr h20)) (sub_ne_zero.mpr h21)
    exact not_zero_of_linear_outside_subfield hB_mul hB_inv hη hβ₀B hβ₁B hβ₁0
  · -- (3) Three-group (1, 1, 1) case via hyperplane coset-sum exclusion
    intro t₀ t₁ ht_props hs0H hs1H hs2H
    rw [colMatrix3_mul_eq, Matrix.det_mul]
    refine IsUnit.mul hWinv (isUnit_iff_ne_zero.mpr ?_)
    rw [rawColMatrix3_det]
    simp only [Pi.sub_apply, mr3CosetCurve, Fin.val_zero, Fin.val_one, Fin.val_two,
      ↓reduceIte, Nat.one_ne_zero, OfNat.ofNat_ne_zero, OfNat.ofNat_ne_one]
    let d₀ := t₁ 0 - t₀ 0
    let d₁ := t₁ 1 - t₀ 1
    let d₂ := t₁ 2 - t₀ 2
    let r₀ := t₁ 0 + t₀ 0 + b 0
    let r₁ := t₁ 1 + t₀ 1 + b 1
    let r₂ := t₁ 2 + t₀ 2 + b 2
    let q₀ := (t₁ 0 ^ 2 + b 0 * t₁ 0) - (t₀ 0 ^ 2 + b 0 * t₀ 0)
    let q₁ := (t₁ 1 ^ 2 + b 1 * t₁ 1) - (t₀ 1 ^ 2 + b 1 * t₀ 1)
    let q₂ := (t₁ 2 ^ 2 + b 2 * t₁ 2) - (t₀ 2 ^ 2 + b 2 * t₀ 2)
    let z₀ := (A 0 * t₁ 0 ^ 3 + f 0 * t₁ 0 ^ 2 + e 0 * t₁ 0) - (A 0 * t₀ 0 ^ 3 + f 0 * t₀ 0 ^ 2 + e 0 * t₀ 0)
    let z₁ := (A 1 * t₁ 1 ^ 3 + f 1 * t₁ 1 ^ 2 + e 1 * t₁ 1) - (A 1 * t₀ 1 ^ 3 + f 1 * t₀ 1 ^ 2 + e 1 * t₀ 1)
    let z₂ := (A 2 * t₁ 2 ^ 3 + f 2 * t₁ 2 ^ 2 + e 2 * t₁ 2) - (A 2 * t₀ 2 ^ 3 + f 2 * t₀ 2 ^ 2 + e 2 * t₀ 2)
    let γ₀ : F :=
      d₀ * q₁ * z₂ - d₀ * q₂ * z₁ -
      d₁ * q₀ * z₂ + d₁ * q₂ * z₀ +
      d₂ * q₀ * z₁ - d₂ * q₁ * z₀
    let γ₁ : F := d₀ * d₁ * d₂ * (r₀ * (a 1 - a 2) + r₁ * (a 2 - a 0) + r₂ * (a 0 - a 1))
    have hdet_eq :
        (t₁ 0 - t₀ 0) * ((t₁ 1 ^ 2 + b 1 * t₁ 1) - (t₀ 1 ^ 2 + b 1 * t₀ 1)) *
          ((A 2 * t₁ 2 ^ 3 + f 2 * t₁ 2 ^ 2 + (e 2 + η * a 2) * t₁ 2) -
           (A 2 * t₀ 2 ^ 3 + f 2 * t₀ 2 ^ 2 + (e 2 + η * a 2) * t₀ 2)) -
        (t₁ 0 - t₀ 0) * ((t₁ 2 ^ 2 + b 2 * t₁ 2) - (t₀ 2 ^ 2 + b 2 * t₀ 2)) *
          ((A 1 * t₁ 1 ^ 3 + f 1 * t₁ 1 ^ 2 + (e 1 + η * a 1) * t₁ 1) -
           (A 1 * t₀ 1 ^ 3 + f 1 * t₀ 1 ^ 2 + (e 1 + η * a 1) * t₀ 1)) -
        (t₁ 1 - t₀ 1) * ((t₁ 0 ^ 2 + b 0 * t₁ 0) - (t₀ 0 ^ 2 + b 0 * t₀ 0)) *
          ((A 2 * t₁ 2 ^ 3 + f 2 * t₁ 2 ^ 2 + (e 2 + η * a 2) * t₁ 2) -
           (A 2 * t₀ 2 ^ 3 + f 2 * t₀ 2 ^ 2 + (e 2 + η * a 2) * t₀ 2)) +
        (t₁ 1 - t₀ 1) * ((t₁ 2 ^ 2 + b 2 * t₁ 2) - (t₀ 2 ^ 2 + b 2 * t₀ 2)) *
          ((A 0 * t₁ 0 ^ 3 + f 0 * t₁ 0 ^ 2 + (e 0 + η * a 0) * t₁ 0) -
           (A 0 * t₀ 0 ^ 3 + f 0 * t₀ 0 ^ 2 + (e 0 + η * a 0) * t₀ 0)) +
        (t₁ 2 - t₀ 2) * ((t₁ 0 ^ 2 + b 0 * t₁ 0) - (t₀ 0 ^ 2 + b 0 * t₀ 0)) *
          ((A 1 * t₁ 1 ^ 3 + f 1 * t₁ 1 ^ 2 + (e 1 + η * a 1) * t₁ 1) -
           (A 1 * t₀ 1 ^ 3 + f 1 * t₀ 1 ^ 2 + (e 1 + η * a 1) * t₀ 1)) -
        (t₁ 2 - t₀ 2) * ((t₁ 1 ^ 2 + b 1 * t₁ 1) - (t₀ 1 ^ 2 + b 1 * t₀ 1)) *
          ((A 0 * t₁ 0 ^ 3 + f 0 * t₁ 0 ^ 2 + (e 0 + η * a 0) * t₁ 0) -
           (A 0 * t₀ 0 ^ 3 + f 0 * t₀ 0 ^ 2 + (e 0 + η * a 0) * t₀ 0)) =
        γ₀ + η * γ₁ := by
      dsimp only [γ₀, γ₁, d₀, d₁, d₂, r₀, r₁, r₂, q₀, q₁, q₂, z₀, z₁, z₂]
      ring
    rw [hdet_eq]
    have h0 := ht_props 0
    have h1 := ht_props 1
    have h2 := ht_props 2
    have hγ₀B : γ₀ ∈ B :=
      bSub (bAdd (bAdd (bSub (bSub
        (bMul (bMul (bSub h0.2.1 h0.1) (hvB_part 1 _ _ h1.2.1 h1.1).2) (hvB_part 2 _ _ h2.2.1 h2.1).1)
        (bMul (bMul (bSub h0.2.1 h0.1) (hvB_part 2 _ _ h2.2.1 h2.1).2) (hvB_part 1 _ _ h1.2.1 h1.1).1))
        (bMul (bMul (bSub h1.2.1 h1.1) (hvB_part 0 _ _ h0.2.1 h0.1).2) (hvB_part 2 _ _ h2.2.1 h2.1).1))
        (bMul (bMul (bSub h1.2.1 h1.1) (hvB_part 2 _ _ h2.2.1 h2.1).2) (hvB_part 0 _ _ h0.2.1 h0.1).1))
        (bMul (bMul (bSub h2.2.1 h2.1) (hvB_part 0 _ _ h0.2.1 h0.1).2) (hvB_part 1 _ _ h1.2.1 h1.1).1))
        (bMul (bMul (bSub h2.2.1 h2.1) (hvB_part 1 _ _ h1.2.1 h1.1).2) (hvB_part 0 _ _ h0.2.1 h0.1).1)
    have hcoset_sum_eq :
        r₀ * (a 1 - a 2) + r₁ * (a 2 - a 0) + r₂ * (a 0 - a 1) =
        ((a 1 + a 2) * (t₁ 0 + t₀ 0) + (a 0 + a 2) * (t₁ 1 + t₀ 1) + (a 0 + a 1) * (t₁ 2 + t₀ 2)) +
        ((a 1 + a 2) * b 0 + (a 0 + a 2) * b 1 + (a 0 + a 1) * b 2) := by
      dsimp only [r₀, r₁, r₂]
      rw [char2_sub_eq_add (a 1) (a 2), char2_sub_eq_add (a 2) (a 0), char2_sub_eq_add (a 0) (a 1),
        add_comm (a 2) (a 0)]
      ring
    have hH_part :
        (a 1 + a 2) * (t₁ 0 + t₀ 0) + (a 0 + a 2) * (t₁ 1 + t₀ 1) + (a 0 + a 1) * (t₁ 2 + t₀ 2) ∈ H :=
      hH_add _ (hH_add _ hs0H _ hs1H) _ hs2H
    have hcoset_ne :
        r₀ * (a 1 - a 2) + r₁ * (a 2 - a 0) + r₂ * (a 0 - a 1) ≠ 0 := by
      rw [hcoset_sum_eq]
      intro hzero
      have hτ_eq :
          (a 1 + a 2) * b 0 + (a 0 + a 2) * b 1 + (a 0 + a 1) * b 2 =
          (a 1 + a 2) * (t₁ 0 + t₀ 0) + (a 0 + a 2) * (t₁ 1 + t₀ 1) + (a 0 + a 1) * (t₁ 2 + t₀ 2) := by
        let h_el := (a 1 + a 2) * (t₁ 0 + t₀ 0) + (a 0 + a 2) * (t₁ 1 + t₀ 1) + (a 0 + a 1) * (t₁ 2 + t₀ 2)
        let τ_el := (a 1 + a 2) * b 0 + (a 0 + a 2) * b 1 + (a 0 + a 1) * b 2
        change τ_el = h_el
        have hz : h_el + τ_el = 0 := hzero
        calc τ_el = (h_el + τ_el) + h_el := by
              rw [add_comm (h_el + τ_el) h_el, ← add_assoc, char2_add_self, zero_add]
          _ = h_el := by rw [hz, zero_add]
      exact hcoset_excl (hτ_eq ▸ hH_part)
    have hγ₁B : γ₁ ∈ B := by
      dsimp only [γ₁, d₀, d₁, d₂]
      rw [hcoset_sum_eq]
      exact bMul (bMul (bMul (bSub h0.2.1 h0.1) (bSub h1.2.1 h1.1)) (bSub h2.2.1 h2.1))
        (bAdd (hHB hH_part) (bAdd (bAdd
          (bMul (bAdd (ha_B 1) (ha_B 2)) (hb_B 0))
          (bMul (bAdd (ha_B 0) (ha_B 2)) (hb_B 1)))
          (bMul (bAdd (ha_B 0) (ha_B 1)) (hb_B 2))))
    have hγ₁0 : γ₁ ≠ 0 := by
      dsimp only [γ₁, d₀, d₁, d₂]
      exact mul_ne_zero (mul_ne_zero (mul_ne_zero
        (sub_ne_zero.mpr h0.2.2) (sub_ne_zero.mpr h1.2.2)) (sub_ne_zero.mpr h2.2.2)) hcoset_ne
    exact not_zero_of_linear_outside_subfield hB_mul hB_inv hη hγ₀B hγ₁B hγ₁0
  · -- (4) Concrete 0x11D coset-sum certificate
    rcases mr3_0x11D_coset_tag_certificate with ⟨hc, hxor, _, _, _, hτ, hnotin, h0notin⟩
    exact ⟨hc, hxor, hτ, hnotin, h0notin⟩

/-! ## Section 3: Concrete `GaloisField 2 8` Witnesses for `20+2+3` & `21+3+3` (`0` `native_decide`) -/

private lemma exists_gf16_in_gf256 :
    let F := GaloisField 2 8
    ∃ (_ : CharP F 2) (U : Submodule (ZMod 2) F) (δ : F),
      Nat.card F = 256 ∧
      (∀ z : F, z ∈ U ↔ z ^ 16 = z) ∧
      Nat.card U = 16 ∧
      Module.finrank (ZMod 2) U = 4 ∧
      δ ∉ U := by
  classical
  let F := GaloisField 2 8
  have : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  let _ : Fintype F := Fintype.ofFinite F
  have hnatF : Nat.card F = 256 := by
    rw [GaloisField.card 2 8 (by norm_num)]
    norm_num
  have hcardF : Fintype.card F = 256 := by
    rw [← Nat.card_eq_fintype_card]; exact hnatF
  have hchar : CharP F 2 :=
    charP_of_injective_algebraMap (RingHom.injective (algebraMap (ZMod 2) F)) 2
  have : CharP F 2 := hchar
  have hF256 : ∀ x : F, x ^ 256 = x := fun x => by
    simpa [hcardF] using FiniteField.pow_card x
  let U : Submodule (ZMod 2) F :=
    { carrier := {z : F | z ^ 16 = z}
      add_mem' := fun {a b} ha hb => by
        change (a + b) ^ 16 = a + b
        rw [char2_add_pow_16, ha, hb]
      zero_mem' := by change (0 : F) ^ 16 = 0; simp
      smul_mem' := fun c a ha => by
        change (c • a) ^ 16 = c • a
        have ha16 : a ^ 16 = a := ha
        rw [Algebra.smul_def, mul_pow, ← map_pow, zmod2_pow_16, ha16] }
  let _ : Fintype U := Fintype.ofFinite U
  have hcardU_le : Fintype.card U ≤ 16 := by
    let P₁₆ : Polynomial F := Polynomial.X ^ 16 - Polynomial.X
    have hP16_mon : P₁₆.Monic := by
      refine Polynomial.Monic.sub_of_left (Polynomial.monic_X_pow 16) ?_
      rw [Polynomial.degree_X, Polynomial.degree_X_pow]
      exact WithBot.coe_lt_coe.mpr (by norm_num)
    have hP16_ne : P₁₆ ≠ 0 := hP16_mon.ne_zero
    have hP16_deg : P₁₆.natDegree = 16 := by
      dsimp only [P₁₆]
      rw [Polynomial.natDegree_sub_eq_left_of_natDegree_lt]
      · exact Polynomial.natDegree_X_pow 16
      · rw [Polynomial.natDegree_X, Polynomial.natDegree_X_pow]; norm_num
    let emb : U ↪ {x : F // x ∈ P₁₆.roots.toFinset} :=
      ⟨fun z => ⟨z.1, Multiset.mem_toFinset.mpr ((Polynomial.mem_roots hP16_ne).mpr (by
          simp only [P₁₆, Polynomial.IsRoot.def, Polynomial.eval_sub, Polynomial.eval_pow,
            Polynomial.eval_X]
          exact sub_eq_zero.mpr z.2))⟩,
       fun a b h => Subtype.ext (Subtype.mk.inj h)⟩
    calc Fintype.card U
        ≤ Fintype.card {x : F // x ∈ P₁₆.roots.toFinset} := Fintype.card_le_of_embedding emb
      _ = P₁₆.roots.toFinset.card := Fintype.card_coe _
      _ ≤ P₁₆.roots.card := Multiset.toFinset_card_le _
      _ ≤ P₁₆.natDegree := Polynomial.card_roots' P₁₆
      _ = 16 := hP16_deg
  have hcardU_ge : 16 ≤ Fintype.card U := by
    let P₁₆ : Polynomial F := Polynomial.X ^ 16 - Polynomial.X
    let R_comp : Polynomial F := ∑ k ∈ Finset.range 17, (Polynomial.X ^ 15) ^ k
    have hP256_fact : (Polynomial.X ^ 256 - Polynomial.X : Polynomial F) = P₁₆ * R_comp := by
      have hgeom : (Polynomial.X ^ 15 - 1 : Polynomial F) * R_comp = (Polynomial.X ^ 15) ^ 17 - 1 :=
        mul_geom_sum (Polynomial.X ^ 15 : Polynomial F) 17
      calc (Polynomial.X ^ 256 - Polynomial.X : Polynomial F)
          = Polynomial.X * ((Polynomial.X ^ 15) ^ 17 - 1) := by ring
        _ = Polynomial.X * ((Polynomial.X ^ 15 - 1) * R_comp) := by rw [← hgeom]
        _ = P₁₆ * R_comp := by dsimp only [P₁₆]; ring
    have hR_deg : R_comp.natDegree ≤ 240 := by
      refine (Polynomial.natDegree_sum_le _ _).trans ?_
      rw [Finset.fold_max_le]
      refine ⟨by norm_num, fun k hk => ?_⟩
      change ((Polynomial.X ^ 15 : Polynomial F) ^ k).natDegree ≤ 240
      rw [← pow_mul, Polynomial.natDegree_X_pow]
      have hk17 : k < 17 := Finset.mem_range.mp hk
      omega
    have hR_ne : R_comp ≠ 0 := by
      intro hR0
      have hP0 : (Polynomial.X ^ 256 - Polynomial.X : Polynomial F) = 0 := by
        rw [hP256_fact, hR0, mul_zero]
      have hdeg256 : (Polynomial.X ^ 256 - Polynomial.X : Polynomial F).natDegree = 256 := by
        rw [Polynomial.natDegree_sub_eq_left_of_natDegree_lt]
        · exact Polynomial.natDegree_X_pow 256
        · rw [Polynomial.natDegree_X, Polynomial.natDegree_X_pow]; norm_num
      rw [hP0, Polynomial.natDegree_zero] at hdeg256
      norm_num at hdeg256
    let S_U : Finset F := Finset.univ.filter (fun x : F => P₁₆.eval x = 0)
    let S_R : Finset F := Finset.univ.filter (fun x : F => R_comp.eval x = 0)
    have hcov : (Finset.univ : Finset F) ⊆ S_U ∪ S_R := by
      intro x _
      have hx0 : (Polynomial.X ^ 256 - Polynomial.X : Polynomial F).eval x = 0 := by
        simp [hF256 x]
      rw [hP256_fact, Polynomial.eval_mul] at hx0
      rcases mul_eq_zero.mp hx0 with hU0 | hR0
      · exact Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨Finset.mem_univ x, hU0⟩)
      · exact Finset.mem_union_right _ (Finset.mem_filter.mpr ⟨Finset.mem_univ x, hR0⟩)
    have hSR_le : S_R.card ≤ 240 := by
      have hsub : S_R ⊆ R_comp.roots.toFinset := by
        intro x hx
        have hx0 : R_comp.eval x = 0 := (Finset.mem_filter.mp hx).2
        exact Multiset.mem_toFinset.mpr ((Polynomial.mem_roots hR_ne).mpr hx0)
      calc S_R.card
          ≤ R_comp.roots.toFinset.card := Finset.card_le_card hsub
        _ ≤ R_comp.roots.card := Multiset.toFinset_card_le _
        _ ≤ R_comp.natDegree := Polynomial.card_roots' R_comp
        _ ≤ 240 := hR_deg
    have h256_le : 256 ≤ S_U.card + S_R.card := by
      calc 256 = (Finset.univ : Finset F).card := hcardF.symm
        _ ≤ (S_U ∪ S_R).card := Finset.card_le_card hcov
        _ ≤ S_U.card + S_R.card := Finset.card_union_le S_U S_R
    have hSU_eq : S_U.card = Fintype.card U := by
      rw [← Fintype.card_coe]
      refine Fintype.card_congr
        ⟨fun x => ⟨x.1, by
            have hx0 : P₁₆.eval x.1 = 0 := (Finset.mem_filter.mp x.2).2
            simp only [P₁₆, Polynomial.eval_sub, Polynomial.eval_pow, Polynomial.eval_X] at hx0
            exact sub_eq_zero.mp hx0⟩,
         fun z => ⟨z.1, Finset.mem_filter.mpr ⟨Finset.mem_univ z.1, by
            simp only [P₁₆, Polynomial.eval_sub, Polynomial.eval_pow, Polynomial.eval_X]
            exact sub_eq_zero.mpr z.2⟩⟩,
         fun _ => rfl, fun _ => rfl⟩
    omega
  have hcardU : Fintype.card U = 16 := le_antisymm hcardU_le hcardU_ge
  have hnatU : Nat.card U = 16 := by rw [Nat.card_eq_fintype_card, hcardU]
  have hfinU : Module.finrank (ZMod 2) U = 4 := by
    have hpow : Fintype.card U = 2 ^ Module.finrank (ZMod 2) U := by
      rw [Module.card_eq_pow_finrank (K := ZMod 2) (V := U), ZMod.card 2]
    rw [hcardU] at hpow
    have : 2 ^ Module.finrank (ZMod 2) U = 2 ^ 4 := by simpa using hpow.symm
    exact Nat.pow_right_injective (by norm_num) this
  have hex_δ : ∃ δ : F, δ ∉ U := by
    let S_in : Finset F := Finset.univ.filter (fun z : F => z ∈ U)
    have hU_card : S_in.card = 16 := by
      rw [← Fintype.card_coe]
      exact (Fintype.card_congr
        ⟨fun x => ⟨x.1, (Finset.mem_filter.mp x.2).2⟩,
         fun z => ⟨z.1, Finset.mem_filter.mpr ⟨Finset.mem_univ z.1, z.2⟩⟩,
         fun _ => rfl, fun _ => rfl⟩).trans hcardU
    have hdiff_card : (Finset.univ \ S_in).card = 240 := by
      rw [Finset.card_sdiff_of_subset (Finset.subset_univ S_in), Finset.card_univ, hcardF, hU_card]
    have hpos : 0 < (Finset.univ \ S_in).card := by omega
    rcases Finset.card_pos.mp hpos with ⟨δ, hδ_mem⟩
    have hnot : δ ∉ S_in := (Finset.mem_sdiff.mp hδ_mem).2
    exact ⟨δ, fun h => hnot (Finset.mem_filter.mpr ⟨Finset.mem_univ δ, h⟩)⟩
  rcases hex_δ with ⟨δ, hδ⟩
  exact ⟨hchar, U, δ, hnatF, fun _ => Iff.rfl, hnatU, hfinU, hδ⟩

theorem prove_nonvacuous_mr2_gf256_20_2_3 :
    ∃ (B : Set (GaloisField 2 8))
      (α₀ δ : GaloisField 2 8)
      (t : Fin 11 → GaloisField 2 8)
      (W W_inv : Matrix (Fin 3) (Fin 3) (GaloisField 2 8))
      (A_row B_row C_row : Fin 10 → GaloisField 2 8)
      (G : Matrix (Fin 3) (Fin 20) (GaloisField 2 8)),
      Nat.card (GaloisField 2 8) = 256 ∧
      (∀ z : GaloisField 2 8, z ∈ B ↔ z ^ 16 = z) ∧
      α₀ ∈ B ∧ δ ∉ B ∧
      Function.Injective t ∧
      t 0 = 0 ∧
      (∀ i : Fin 11, t i ∈ B) ∧
      W_inv * W = 1 ∧ W * W_inv = 1 ∧ IsUnit W_inv.det ∧
      (∀ i : Fin 10,
        let j0 : Fin 20 := Fin.castAdd 10 i
        let j1 : Fin 20 := Fin.natAdd 10 i
        G 0 j0 = A_row i ∧ G 1 j0 = B_row i ∧ G 2 j0 = C_row i ∧
        G 0 j1 = A_row i ∧ G 1 j1 = C_row i ∧ G 2 j1 = B_row i ∧
        (fun r => G r j0) = W_inv.mulVec (mr2CurveGroup0 (t i.succ)) ∧
        (fun r => G r j1) = W_inv.mulVec (mr2CurveGroup1 α₀ δ (t i.succ))) ∧
      (∀ i₀ i₁ i₂ : Fin 11, ∀ k₀ k₁ : Fin 11,
        i₁ ≠ i₀ → i₂ ≠ i₀ → i₂ ≠ i₁ → k₁ ≠ k₀ →
        IsUnit (Matrix.of (fun r (j : Fin 3) =>
          if j.val = 0 then W_inv.mulVec (mr2CurveGroup0 (t i₁) - mr2CurveGroup0 (t i₀)) r
          else if j.val = 1 then W_inv.mulVec (mr2CurveGroup0 (t i₂) - mr2CurveGroup0 (t i₀)) r
          else W_inv.mulVec (mr2CurveGroup1 α₀ δ (t k₁) - mr2CurveGroup1 α₀ δ (t k₀)) r)).det) := by
  classical
  have : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  let F := GaloisField 2 8
  rcases exists_gf16_in_gf256 with ⟨hchar, U, δ, hnatF, hU_iff, hnatU, _, hδU⟩
  have : CharP F 2 := hchar
  let _ : Fintype U := Fintype.ofFinite U
  have hcardU : Fintype.card U = 16 := by rw [← Nat.card_eq_fintype_card, hnatU]
  let B : Set F := {z : F | z ^ 16 = z}
  have hB_add : ∀ x ∈ B, ∀ y ∈ B, x + y ∈ B := fun x hx y hy => by
    change (x + y) ^ 16 = x + y
    rw [char2_add_pow_16, hx, hy]
  have hB_mul : ∀ x ∈ B, ∀ y ∈ B, x * y ∈ B := fun x hx y hy => by
    change (x * y) ^ 16 = x * y
    rw [mul_pow, hx, hy]
  have hB_inv : ∀ x ∈ B, x⁻¹ ∈ B := fun x hx => by
    change (x⁻¹) ^ 16 = x⁻¹
    rw [inv_pow, hx]
  have h1B : (1 : F) ∈ B := by change (1 : F) ^ 16 = 1; norm_num
  have hδB : δ ∉ B := fun h => hδU ((hU_iff δ).mpr h)
  have h0B : (0 : F) ∈ B := by change (0 : F) ^ 16 = 0; simp
  have hδ_ne : δ ≠ 0 := fun h => hδB (h ▸ h0B)
  let e16 : Fin 16 ≃ U := Fintype.equivOfCardEq (by rw [Fintype.card_fin, hcardU])
  let zeroU : U := ⟨0, (hU_iff 0).mpr h0B⟩
  let e16_0 : Fin 16 ≃ U := (Equiv.swap 0 (e16.symm zeroU)).trans e16
  have he16_zero : (e16_0 0 : F) = 0 := by
    simp [e16_0, zeroU]
  let t : Fin 11 → F := fun i => (e16_0 ⟨i.val, by omega⟩ : F)
  have ht_inj : Function.Injective t := by
    intro i j hij
    have hsub : e16_0 ⟨i.val, by omega⟩ = e16_0 ⟨j.val, by omega⟩ := Subtype.ext hij
    exact Fin.ext (Fin.mk.inj (e16_0.injective hsub))
  have ht0 : t 0 = 0 := he16_zero
  have htB : ∀ i : Fin 11, t i ∈ B := fun i => (hU_iff _).mp (e16_0 ⟨i.val, by omega⟩).2
  -- Explicit shear-symmetric basis W and exact inverse W_inv for α₀ = 1, δ ≠ 0:
  let W : Matrix (Fin 3) (Fin 3) F :=
    Matrix.of fun r c =>
      if r.val = 0 ∧ c.val = 0 then δ
      else if r.val = 1 then 1
      else if r.val = 2 ∧ c.val = 2 then δ
      else 0
  let W_inv : Matrix (Fin 3) (Fin 3) F :=
    Matrix.of fun r c =>
      if r.val = 0 ∧ c.val = 0 then δ⁻¹
      else if r.val = 1 ∧ c.val = 0 then δ⁻¹
      else if r.val = 1 ∧ c.val = 1 then 1
      else if r.val = 1 ∧ c.val = 2 then δ⁻¹
      else if r.val = 2 ∧ c.val = 2 then δ⁻¹
      else 0
  have hWinvW : W_inv * W = 1 := by
    ext i j
    simp only [W, W_inv, Matrix.mul_apply, Matrix.of_apply, Fin.sum_univ_three,
      Matrix.one_apply, Fin.val_zero, Fin.val_one, Fin.val_two]
    fin_cases i <;> fin_cases j <;> simp [inv_mul_cancel₀ hδ_ne, char2_add_self]
  have hWWinv : W * W_inv = 1 := by
    ext i j
    simp only [W, W_inv, Matrix.mul_apply, Matrix.of_apply, Fin.sum_univ_three,
      Matrix.one_apply, Fin.val_zero, Fin.val_one, Fin.val_two]
    fin_cases i <;> fin_cases j <;> simp [mul_inv_cancel₀ hδ_ne, char2_add_self]
  have hWinv_unit : IsUnit W_inv.det := by
    have hdet1 : (W_inv * W).det = 1 := by rw [hWinvW, Matrix.det_one]
    rw [Matrix.det_mul] at hdet1
    exact IsUnit.of_mul_eq_one W.det hdet1
  let S := mr2ShearMatrix (1 : F) δ
  have hSw0 : S.mulVec (fun r => W r 0) = (fun r => W r 0) := by
    ext r
    simp only [S, W, mr2ShearMatrix, Matrix.mulVec, dotProduct, Matrix.of_apply,
      Fin.sum_univ_three, Fin.val_zero, Fin.val_one, Fin.val_two]
    fin_cases r <;> simp [char2_add_self]
  have hSw1 : S.mulVec (fun r => W r 1) = (fun r => W r 2) := by
    ext r
    simp only [S, W, mr2ShearMatrix, Matrix.mulVec, dotProduct, Matrix.of_apply,
      Fin.sum_univ_three, Fin.val_zero, Fin.val_one, Fin.val_two]
    fin_cases r <;> simp
  have hSw2 : S.mulVec (fun r => W r 2) = (fun r => W r 1) := by
    ext r
    simp only [S, W, mr2ShearMatrix, Matrix.mulVec, dotProduct, Matrix.of_apply,
      Fin.sum_univ_three, Fin.val_zero, Fin.val_one, Fin.val_two]
    fin_cases r <;> simp [char2_add_self]
  have hmr2 := prove_mr2_gf8_mother_curve_block_symmetry_and_rank B hB_add hB_mul hB_inv 1 δ h1B hδB
  let A_row : Fin 10 → F := fun i => (W_inv.mulVec (mr2CurveGroup0 (t i.succ))) 0
  let B_row : Fin 10 → F := fun i => (W_inv.mulVec (mr2CurveGroup0 (t i.succ))) 1
  let C_row : Fin 10 → F := fun i => (W_inv.mulVec (mr2CurveGroup0 (t i.succ))) 2
  let G : Matrix (Fin 3) (Fin 20) F :=
    fun r j =>
      if hj : j.val < 10 then
        (W_inv.mulVec (mr2CurveGroup0 (t ⟨j.val + 1, by omega⟩))) r
      else
        (W_inv.mulVec (mr2CurveGroup1 1 δ (t ⟨j.val - 10 + 1, by omega⟩))) r
  refine ⟨B, 1, δ, t, W, W_inv, A_row, B_row, C_row, G, hnatF, fun _ => Iff.rfl,
    h1B, hδB, ht_inj, ht0, htB, hWinvW, hWWinv, hWinv_unit, ?_, ?_⟩
  · intro i
    have hlt0 : i.val < 10 := i.isLt
    have hsym := hmr2.2.1 W W_inv (t i.succ) hWinvW hWWinv hSw0 hSw1 hSw2
    have hidx0 : (⟨i.val + 1, by omega⟩ : Fin 11) = i.succ := rfl
    have hG0 : ∀ r : Fin 3, G r (Fin.castAdd 10 i) = (W_inv.mulVec (mr2CurveGroup0 (t i.succ))) r := by
      intro r; simp [G, hlt0, hidx0]
    have hG1 : ∀ r : Fin 3, G r (Fin.natAdd 10 i) = (W_inv.mulVec (mr2CurveGroup1 1 δ (t i.succ))) r := by
      intro r; simp [G, hidx0]
    dsimp only
    refine ⟨hG0 0, hG0 1, hG0 2, ?_, ?_, ?_, funext hG0, funext hG1⟩
    · rw [hG1 0]; exact hsym.1
    · rw [hG1 1]; exact hsym.2.1
    · rw [hG1 2]; exact hsym.2.2.1
  · intro i₀ i₁ i₂ k₀ k₁ h10 h20 h21 hk10
    exact (hmr2.2.2 W_inv hWinv_unit).2.2.1
      (t i₀) (t i₁) (t i₂) (t k₀) (t k₁)
      (htB i₀) (htB i₁) (htB i₂) (htB k₀) (htB k₁)
      (fun h => h10 (ht_inj h))
      (fun h => h20 (ht_inj h))
      (fun h => h21 (ht_inj h))
      (fun h => hk10 (ht_inj h))

theorem prove_nonvacuous_mr3_gf256_21_3_3 :
    ∃ (B : Set (GaloisField 2 8))
      (H : Finset (GaloisField 2 8))
      (η : GaloisField 2 8)
      (a b A f e : Fin 3 → GaloisField 2 8)
      (t : Fin 3 → Fin 8 → GaloisField 2 8),
      Nat.card (GaloisField 2 8) = 256 ∧
      (∀ z : GaloisField 2 8, z ∈ B ↔ z ^ 16 = z) ∧
      η ∉ B ∧
      H.card = 8 ∧
      (↑H : Set (GaloisField 2 8)) ⊆ B ∧
      (0 : GaloisField 2 8) ∈ H ∧
      (∀ x ∈ H, ∀ y ∈ H, x + y ∈ H) ∧
      Function.Injective a ∧
      (∀ g : Fin 3, a g ∈ B ∧ b g ∈ B ∧ A g ∈ B ∧ A g ≠ 0 ∧ f g ∈ B ∧ e g ∈ B) ∧
      ((a 1 + a 2) * b 0 + (a 0 + a 2) * b 1 + (a 0 + a 1) * b 2) ∈ B ∧
      ((a 1 + a 2) * b 0 + (a 0 + a 2) * b 1 + (a 0 + a 1) * b 2) ∉ H ∧
      (∀ g : Fin 3, Function.Injective (t g) ∧ t g 0 = 0 ∧ ∀ j : Fin 8, t g j ∈ B) ∧
      (∀ idx₀ idx₁ : Fin 3 → Fin 8,
        (∀ g : Fin 3, idx₁ g ≠ idx₀ g) →
        let v (g : Fin 3) (x : GaloisField 2 8) := mr3CosetCurve (b g) (A g) (f g) (e g) η (a g) x
        IsUnit (Matrix.of (fun r (j : Fin 3) =>
          if j.val = 0 then (v 0 (t 0 (idx₁ 0)) - v 0 (t 0 (idx₀ 0))) r
          else if j.val = 1 then (v 1 (t 1 (idx₁ 1)) - v 1 (t 1 (idx₀ 1))) r
          else (v 2 (t 2 (idx₁ 2)) - v 2 (t 2 (idx₀ 2))) r)).det) := by
  classical
  have : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  let F := GaloisField 2 8
  rcases exists_gf16_in_gf256 with ⟨hchar, U, η, hnatF, hU_iff, _, hfinU, hηU⟩
  have : CharP F 2 := hchar
  let B : Set F := {z : F | z ^ 16 = z}
  have hB_add : ∀ x ∈ B, ∀ y ∈ B, x + y ∈ B := fun x hx y hy => by
    change (x + y) ^ 16 = x + y
    rw [char2_add_pow_16, hx, hy]
  have hB_mul : ∀ x ∈ B, ∀ y ∈ B, x * y ∈ B := fun x hx y hy => by
    change (x * y) ^ 16 = x * y
    rw [mul_pow, hx, hy]
  have hB_inv : ∀ x ∈ B, x⁻¹ ∈ B := fun x hx => by
    change (x⁻¹) ^ 16 = x⁻¹
    rw [inv_pow, hx]
  have h0B : (0 : F) ∈ B := by change (0 : F) ^ 16 = 0; simp
  have h1B : (1 : F) ∈ B := by change (1 : F) ^ 16 = 1; norm_num
  have hηB : η ∉ B := fun h => hηU ((hU_iff η).mpr h)
  let _ : FiniteDimensional (ZMod 2) U := FiniteDimensional.of_finrank_pos (by omega)
  let u_b : Module.Basis (Fin 4) (ZMod 2) U :=
    (Module.Free.chooseBasis (ZMod 2) U).reindex
      (Fintype.equivOfCardEq (by
        have hcb := Module.finrank_eq_card_basis (Module.Free.chooseBasis (ZMod 2) U)
        rw [hfinU] at hcb
        simp [← hcb]))
  let buildH : (Fin 3 → ZMod 2) →ₗ[ZMod 2] U :=
    { toFun := fun c => ∑ i : Fin 3, c i • u_b ⟨i.val, by omega⟩
      map_add' := fun c₁ c₂ => by
        simp only [Pi.add_apply, add_smul, Finset.sum_add_distrib]
      map_smul' := fun r c => by
        simp only [Pi.smul_apply, smul_eq_mul, mul_smul, Finset.smul_sum, RingHom.id_apply] }
  have hbuild_repr : ∀ (c : Fin 3 → ZMod 2) (k : Fin 4),
      (u_b.repr (buildH c)) k = if hk : k.val < 3 then c ⟨k.val, hk⟩ else 0 := by
    intro c k
    dsimp only [buildH, LinearMap.coe_mk, AddHom.coe_mk]
    rw [map_sum, Finsupp.finsetSum_apply]
    simp only [map_smul, Finsupp.coe_smul, Pi.smul_apply, u_b.repr_self,
      Finsupp.single_apply, smul_eq_mul]
    by_cases hk : k.val < 3
    · simp only [hk, ↓reduceDIte]
      rw [Finset.sum_eq_single ⟨k.val, hk⟩]
      · simp
      · intro i _ hne
        have : (⟨i.val, by omega⟩ : Fin 4) ≠ k := fun h => hne (Fin.ext (Fin.mk.inj h))
        simp [this]
      · intro habs; exact False.elim (habs (Finset.mem_univ _))
    · simp only [hk, ↓reduceDIte]
      refine Finset.sum_eq_zero fun i _ => ?_
      have : (⟨i.val, by omega⟩ : Fin 4) ≠ k := fun h => hk (h ▸ i.isLt)
      simp [this]
  have hbuildF_inj : Function.Injective (fun c : Fin 3 → ZMod 2 => (buildH c : F)) := by
    intro c₁ c₂ hEq
    have hUeq : buildH c₁ = buildH c₂ := Subtype.ext hEq
    ext i
    have hrep := congrArg (fun u => (u_b.repr u) ⟨i.val, by omega⟩) hUeq
    simpa [hbuild_repr, i.isLt] using hrep
  let H : Finset F := Finset.univ.image (fun c : Fin 3 → ZMod 2 => (buildH c : F))
  have hH_card : H.card = 8 := by
    rw [Finset.card_image_of_injective _ hbuildF_inj, Finset.card_univ, Fintype.card_pi,
      Finset.prod_const, Finset.card_univ, Fintype.card_fin, ZMod.card 2]
    norm_num
  have hHB : (↑H : Set F) ⊆ B := by
    intro z hz
    rcases Finset.mem_image.mp hz with ⟨c, _, rfl⟩
    exact (hU_iff _).mp (buildH c).2
  have h0H : (0 : F) ∈ H := by
    refine Finset.mem_image.mpr ⟨0, Finset.mem_univ _, ?_⟩
    simp [buildH]
  have hH_add : ∀ x ∈ H, ∀ y ∈ H, x + y ∈ H := by
    intro x hx y hy
    rcases Finset.mem_image.mp hx with ⟨c₁, _, rfl⟩
    rcases Finset.mem_image.mp hy with ⟨c₂, _, rfl⟩
    refine Finset.mem_image.mpr ⟨c₁ + c₂, Finset.mem_univ _, ?_⟩
    rw [map_add, Submodule.coe_add]
  let τ_elem : F := (u_b 3 : F)
  have hτ_B : τ_elem ∈ B := (hU_iff _).mp (u_b 3).2
  have hτ_notH : τ_elem ∉ H := by
    intro hmem
    rcases Finset.mem_image.mp hmem with ⟨c, _, hc_eq⟩
    have hUeq : buildH c = u_b 3 := Subtype.ext hc_eq
    have hrep := congrArg (fun u => (u_b.repr u) 3) hUeq
    rw [hbuild_repr c 3, u_b.repr_self, Finsupp.single_eq_same] at hrep
    simp at hrep
  let a : Fin 3 → F := fun g =>
    if g.val = 0 then 0
    else if g.val = 1 then (u_b 0 : F)
    else (u_b 1 : F)
  have ha_B : ∀ g : Fin 3, a g ∈ B := by
    intro g
    fin_cases g
    · exact h0B
    · exact (hU_iff _).mp (u_b 0).2
    · exact (hU_iff _).mp (u_b 1).2
  have hub0_ne : (u_b 0 : F) ≠ 0 := by
    intro h0
    have hU : u_b 0 = 0 := Subtype.ext h0
    have hr := congrArg (fun u => (u_b.repr u) 0) hU
    simp [u_b.repr_self] at hr
  have hub1_ne : (u_b 1 : F) ≠ 0 := by
    intro h0
    have hU : u_b 1 = 0 := Subtype.ext h0
    have hr := congrArg (fun u => (u_b.repr u) 1) hU
    simp [u_b.repr_self] at hr
  have hub01_ne : (u_b 0 : F) ≠ (u_b 1 : F) := by
    intro hEq
    have hU : u_b 0 = u_b 1 := Subtype.ext hEq
    have hr := congrArg (fun u => (u_b.repr u) 0) hU
    simp [u_b.repr_self] at hr
  have ha_inj : Function.Injective a := by
    intro i j hij
    fin_cases i <;> fin_cases j
    · rfl
    · exact False.elim (hub0_ne hij.symm)
    · exact False.elim (hub1_ne hij.symm)
    · exact False.elim (hub0_ne hij)
    · rfl
    · exact False.elim (hub01_ne hij)
    · exact False.elim (hub1_ne hij)
    · exact False.elim (hub01_ne hij.symm)
    · rfl
  let s : Fin 3 → F := fun g =>
    if g.val = 0 then a 1 + a 2
    else if g.val = 1 then a 0 + a 2
    else a 0 + a 1
  have hs_ne : ∀ g : Fin 3, s g ≠ 0 := by
    intro g
    fin_cases g
    · change a 1 + a 2 ≠ 0
      rw [← char2_sub_eq_add]
      exact sub_ne_zero.mpr (fun h => by have := ha_inj h; norm_num at this)
    · change a 0 + a 2 ≠ 0
      rw [← char2_sub_eq_add]
      exact sub_ne_zero.mpr (fun h => by have := ha_inj h; norm_num at this)
    · change a 0 + a 1 ≠ 0
      rw [← char2_sub_eq_add]
      exact sub_ne_zero.mpr (fun h => by have := ha_inj h; norm_num at this)
  have hs_B : ∀ g : Fin 3, s g ∈ B := by
    intro g
    fin_cases g <;> exact hB_add _ (ha_B _) _ (ha_B _)
  let b : Fin 3 → F := fun g => if g.val = 0 then (s 0)⁻¹ * τ_elem else 0
  let A_vec : Fin 3 → F := fun _ => 1
  let z_vec : Fin 3 → F := fun _ => 0
  have hb_B : ∀ g : Fin 3, b g ∈ B := by
    intro g
    fin_cases g
    · exact hB_mul _ (hB_inv _ (hs_B 0)) _ hτ_B
    · exact h0B
    · exact h0B
  have hcoset_eq : (a 1 + a 2) * b 0 + (a 0 + a 2) * b 1 + (a 0 + a 1) * b 2 = τ_elem := by
    change s 0 * ((s 0)⁻¹ * τ_elem) + s 1 * 0 + s 2 * 0 = τ_elem
    rw [mul_zero, mul_zero, add_zero, add_zero, ← mul_assoc, mul_inv_cancel₀ (hs_ne 0), one_mul]
  let e8 : Fin 8 ≃ (Fin 3 → ZMod 2) :=
    Fintype.equivOfCardEq (by
      rw [Fintype.card_fin, Fintype.card_pi, Finset.prod_const, Finset.card_univ,
        Fintype.card_fin, ZMod.card 2]
      norm_num)
  let e8_0 : Fin 8 ≃ (Fin 3 → ZMod 2) := (Equiv.swap 0 (e8.symm 0)).trans e8
  have he8_zero : e8_0 0 = 0 := by simp [e8_0]
  let t : Fin 3 → Fin 8 → F := fun g j => (buildH (e8_0 j) : F) * (s g)⁻¹
  have ht_props : ∀ g : Fin 3, Function.Injective (t g) ∧ t g 0 = 0 ∧ ∀ j : Fin 8, t g j ∈ B := by
    intro g
    refine ⟨?_, ?_, ?_⟩
    · intro j₁ j₂ hEq
      have hmul := congrArg (· * s g) hEq
      dsimp only [t] at hmul
      rw [mul_assoc, inv_mul_cancel₀ (hs_ne g), mul_one,
        mul_assoc, inv_mul_cancel₀ (hs_ne g), mul_one] at hmul
      exact e8_0.injective (hbuildF_inj hmul)
    · dsimp only [t]
      rw [he8_zero, map_zero, Submodule.coe_zero, zero_mul]
    · intro j
      exact hB_mul _ ((hU_iff _).mp (buildH (e8_0 j)).2) _ (hB_inv _ (hs_B g))
  have hst_H : ∀ (g : Fin 3) (j₁ j₀ : Fin 8), s g * (t g j₁ + t g j₀) ∈ (↑H : Set F) := by
    intro g j₁ j₀
    dsimp only [t]
    have hcalc : s g * ((buildH (e8_0 j₁) : F) * (s g)⁻¹ + (buildH (e8_0 j₀) : F) * (s g)⁻¹) =
        (buildH (e8_0 j₁) : F) + (buildH (e8_0 j₀) : F) := by
      rw [← add_mul, mul_comm (s g), mul_assoc, inv_mul_cancel₀ (hs_ne g), mul_one]
    rw [hcalc]
    exact hH_add _ (Finset.mem_image_of_mem _ (Finset.mem_univ _)) _
      (Finset.mem_image_of_mem _ (Finset.mem_univ _))
  have hmr3 := prove_mr3_gf8_coset_hyperplane_exclusion_and_rank
    B hB_add hB_mul hB_inv η hηB (↑H : Set F) hHB
    (fun x hx y hy => hH_add x hx y hy)
    a b A_vec z_vec z_vec ha_B ha_inj hb_B
    (fun _ => h1B) (fun _ => one_ne_zero) (fun _ => h0B) (fun _ => h0B)
    (by rw [hcoset_eq]; exact hτ_notH)
    (1 : Matrix (Fin 3) (Fin 3) F) (by rw [Matrix.det_one]; exact isUnit_one)
  refine ⟨B, H, η, a, b, A_vec, z_vec, z_vec, t, hnatF, fun _ => Iff.rfl, hηB,
    hH_card, hHB, h0H, hH_add, ha_inj,
    fun g => ⟨ha_B g, hb_B g, h1B, one_ne_zero, h0B, h0B⟩,
    by rw [hcoset_eq]; exact hτ_B,
    by rw [hcoset_eq]; exact hτ_notH,
    ht_props, ?_⟩
  intro idx₀ idx₁ hidx_ne
  dsimp only
  have h111 := hmr3.2.2.1 (fun g => t g (idx₀ g)) (fun g => t g (idx₁ g))
    (fun g => ⟨(ht_props g).2.2 (idx₀ g), (ht_props g).2.2 (idx₁ g),
      fun hEq => hidx_ne g ((ht_props g).1 hEq)⟩)
    (hst_H 0 (idx₁ 0) (idx₀ 0))
    (hst_H 1 (idx₁ 1) (idx₀ 1))
    (hst_H 2 (idx₁ 2) (idx₀ 2))
  simpa only [Matrix.one_mulVec] using h111

end TransposedParityMds
