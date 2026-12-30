module

public import TransposedParityMds.MDS
public import TransposedParityMds.RackRepair
public import Mathlib.FieldTheory.Separable
public import Mathlib.FieldTheory.SplittingField.Construction
public import Mathlib.LinearAlgebra.Matrix.Block
public import Mathlib.LinearAlgebra.Vandermonde

@[expose] public section

/-!
# Symbolic Non-Vacuity Witnesses over `GF(256)` (`GaloisField 2 8`)

Constructive, purely symbolic proofs (zero boolean-reflection tactics, zero brute-force table
enumeration) of:
- `nonvacuous_flat_T16_64_plus_16`
- `nonvacuous_flat_T8_64_plus_16`
- `nonvacuous_rack_T8_64_plus_16`
-/

namespace TransposedParityMds

/-! ## Section 1: Degree-`a` Finite Field Extensions of `GF(256)` -/

/-- `GaloisField 2 8` is finite of cardinality `256` and characteristic `2`. -/
private lemma gf256_natCard_and_char :
    Finite (GaloisField 2 8) ∧
    Nat.card (GaloisField 2 8) = 256 ∧
    CharP (GaloisField 2 8) 2 := by
  have : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  have hfin : Finite (GaloisField 2 8) := inferInstance
  have hcard : Nat.card (GaloisField 2 8) = 256 := by
    rw [GaloisField.card 2 8 (by decide)]
    norm_num
  have hchar : CharP (GaloisField 2 8) 2 :=
    charP_of_injective_algebraMap
      (RingHom.injective (algebraMap (ZMod 2) (GaloisField 2 8))) 2
  exact ⟨hfin, hcard, hchar⟩

/-- For every `2 ≤ a`, there exists a finite field `K : Type` extending `F = GaloisField 2 8` with
`Module.finrank F K = a` and an element `γ : K` satisfying `(minpoly F γ).natDegree = a`,
`(minpoly F (γ ^ 2)).natDegree = a`, `1 - γ ^ 2 ≠ 0`, and `γ ∉ Set.range (algebraMap F K)`. -/
lemma exists_gf256_degree_extension (a : ℕ) (ha : 2 ≤ a) :
    ∃ (K : Type) (_ : Field K) (_ : Fintype K) (_ : Algebra (GaloisField 2 8) K) (γ : K),
      Module.finrank (GaloisField 2 8) K = a ∧
      (minpoly (GaloisField 2 8) γ).natDegree = a ∧
      (minpoly (GaloisField 2 8) (γ ^ 2)).natDegree = a ∧
      1 - γ ^ 2 ≠ 0 ∧
      γ ∉ Set.range (algebraMap (GaloisField 2 8) K) := by
  classical
  let F := GaloisField 2 8
  obtain ⟨hfinF, hnatCardF, hcharF⟩ := gf256_natCard_and_char
  have : Finite F := hfinF
  have : CharP F 2 := hcharF
  have : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  let _ : Fintype F := Fintype.ofFinite F
  have hcardF : Fintype.card F = 256 := by
    rw [← Nat.card_eq_fintype_card]; exact hnatCardF
  let N : ℕ := 256 ^ a
  have hN_eq : N = 2 ^ (8 * a) := by
    dsimp [N]
    rw [show (256 : ℕ) = 2 ^ 8 by norm_num, ← pow_mul]
  have hN_gt1 : 1 < N := by
    dsimp [N]
    calc
      1 < 256 ^ 1 := by decide
      _ ≤ 256 ^ a := Nat.pow_le_pow_right (by decide) (by omega)
  let p : Polynomial F := Polynomial.X ^ N - Polynomial.X
  have hp_deg : p.natDegree = N := by
    dsimp [p]
    rw [Polynomial.natDegree_sub_eq_left_of_natDegree_lt]
    · exact Polynomial.natDegree_X_pow N
    · rw [Polynomial.natDegree_X, Polynomial.natDegree_X_pow]
      exact hN_gt1
  have hp_monic : p.Monic := by
    dsimp [p]
    refine Polynomial.Monic.sub_of_left (Polynomial.monic_X_pow N) ?_
    rw [Polynomial.degree_X, Polynomial.degree_X_pow]
    exact WithBot.coe_lt_coe.mpr hN_gt1
  have hN_cast_zero : (N : F) = 0 := by
    apply (CharP.cast_eq_zero_iff F 2 N).mpr
    rw [hN_eq]
    exact dvd_pow_self 2 (by omega)
  have hp_deriv : Polynomial.derivative p = -1 := by
    dsimp [p]
    rw [Polynomial.derivative_sub, Polynomial.derivative_X_pow, Polynomial.derivative_X,
      hN_cast_zero, Polynomial.C_0, zero_mul, zero_sub]
  have hp_sep : p.Separable := by
    refine ⟨0, -1, ?_⟩
    rw [hp_deriv]
    simp
  let L : Type := Polynomial.SplittingField p
  have : CharP L 2 := charP_of_injective_algebraMap (RingHom.injective (algebraMap F L)) 2
  let p_L : Polynomial L := p.map (algebraMap F L)
  have hpL_monic : p_L.Monic := hp_monic.map (algebraMap F L)
  have hpL_deg : p_L.natDegree = N := by
    rw [hp_monic.natDegree_map (algebraMap F L), hp_deg]
  have hpL_splits : p_L.Splits := Polynomial.SplittingField.splits p
  have hpL_nodup : p_L.roots.Nodup := Polynomial.nodup_roots hp_sep.map
  have hroots_card : p_L.roots.toFinset.card = N := by
    rw [Multiset.toFinset_card_of_nodup hpL_nodup,
      ← Polynomial.Splits.natDegree_eq_card_roots hpL_splits, hpL_deg]
  have halg_fix : ∀ c : F, (algebraMap F L c) ^ N = algebraMap F L c := by
    intro c
    have hc1 : c ^ 256 = c := by
      rw [← hcardF]
      exact FiniteField.pow_card c
    have hca : ∀ m : ℕ, c ^ (256 ^ m) = c := by
      intro m
      induction m with
      | zero => simp
      | succ m ih => rw [pow_succ, pow_mul, ih, hc1]
    rw [← map_pow, hca a]
  let E : IntermediateField F L :=
    { carrier := {z : L | z ^ N = z}
      mul_mem' := fun {x y} hx hy => by show (x * y) ^ N = x * y; rw [mul_pow, hx, hy]
      one_mem' := one_pow N
      add_mem' := fun {x y} hx hy => by
        show (x + y) ^ N = x + y
        rw [hN_eq, add_pow_char_pow, ← hN_eq, hx, hy]
      zero_mem' := zero_pow (by omega)
      algebraMap_mem' := halg_fix
      inv_mem' := fun x hx => by show x⁻¹ ^ N = x⁻¹; rw [inv_pow, hx] }
  have hmem_roots : ∀ z : L, z ∈ E ↔ z ∈ p_L.roots.toFinset := by
    intro z
    rw [Multiset.mem_toFinset, Polynomial.mem_roots hpL_monic.ne_zero, Polynomial.IsRoot.def]
    have heval : Polynomial.eval z p_L = z ^ N - z := by
      simp [p_L, p]
    rw [heval, sub_eq_zero]
    rfl
  let equivRoots : ↥E ≃ ↥(p_L.roots.toFinset) :=
    { toFun := fun z => ⟨z.1, (hmem_roots z.1).mp z.2⟩
      invFun := fun z => ⟨z.1, (hmem_roots z.1).mpr z.2⟩
      left_inv := fun _ => Subtype.ext rfl
      right_inv := fun _ => Subtype.ext rfl }
  let fK : Fintype ↥E := Fintype.ofEquiv ↥(p_L.roots.toFinset) equivRoots.symm
  let _ : Fintype ↥E := fK
  have hcardK : Fintype.card ↥E = N := by
    rw [Fintype.card_congr equivRoots, Fintype.card_coe, hroots_card]
  have hfinrank : Module.finrank F ↥E = a := by
    have hpow := Module.card_eq_pow_finrank (K := F) (V := ↥E)
    rw [hcardK, hcardF] at hpow
    exact Nat.pow_right_injective (by decide : 2 ≤ 256) hpow.symm
  have : FiniteDimensional F ↥E := FiniteDimensional.of_finrank_pos (by omega)
  obtain ⟨u, hu_gen⟩ := IsCyclic.exists_generator (α := (↥E)ˣ)
  have hord : orderOf u = N - 1 := by
    rw [orderOf_eq_card_of_forall_mem_zpowers hu_gen, Nat.card_eq_fintype_card,
      Fintype.card_units, hcardK]
  let γ : ↥E := (u : ↥E)
  have hint : IsIntegral F γ := ⟨p, hp_monic, by
    apply Subtype.ext
    have hu_fix : ((u : ↥E) : L) ^ N = ((u : ↥E) : L) := (u : ↥E).2
    simp [p, γ, hu_fix]⟩
  let E_γ := IntermediateField.adjoin F ({γ} : Set ↥E)
  let d := (minpoly F γ).natDegree
  have hd_pos : 1 ≤ d := minpoly.natDegree_pos hint
  have hd_eq_fin : Module.finrank F ↥E_γ = d := IntermediateField.adjoin.finrank hint
  have hd_le_a : d ≤ a := by
    rw [← hd_eq_fin, ← hfinrank]
    exact Submodule.finrank_le E_γ.toSubalgebra.toSubmodule
  have ha_le_d : a ≤ d := by
    let _ : Fintype ↥E_γ := Fintype.ofFinite ↥E_γ
    have hcard_Eγ : Fintype.card ↥E_γ = 256 ^ d := by
      rw [Module.card_eq_pow_finrank (K := F) (V := ↥E_γ), hcardF, hd_eq_fin]
    let gen : ↥E_γ := IntermediateField.AdjoinSimple.gen F γ
    have hpow_gen : gen ^ (256 ^ d) = gen := by
      rw [← hcard_Eγ]
      exact FiniteField.pow_card gen
    have hpow_γ : γ ^ (256 ^ d) = γ := by
      simpa [gen, map_pow] using congr_arg (algebraMap ↥E_γ ↥E) hpow_gen
    have hpow_pos : 1 ≤ 256 ^ d := Nat.one_le_pow d 256 (by decide)
    have hu_pow : u ^ (256 ^ d - 1) = 1 := by
      apply Units.ext
      have hsplit : 256 ^ d = (256 ^ d - 1) + 1 := by omega
      have hmul : ((u ^ (256 ^ d - 1) : (↥E)ˣ) : ↥E) * γ = 1 * γ := by
        rw [Units.val_pow_eq_pow_val, show ((u : (↥E)ˣ) : ↥E) = γ from rfl,
          ← pow_succ, ← hsplit, hpow_γ, one_mul]
      exact mul_right_cancel₀ u.ne_zero hmul
    have hdvd_pow : (256 ^ a - 1) ∣ (256 ^ d - 1) := by
      change (N - 1) ∣ (256 ^ d - 1)
      rw [← hord]
      exact orderOf_dvd_iff_pow_eq_one.mpr hu_pow
    have hdvd : a ∣ d := dvd_of_pow_sub_one_dvd_pow_sub_one (by decide) (by omega) hdvd_pow
    exact Nat.le_of_dvd (by omega) hdvd
  have hdeg_γ : (minpoly F γ).natDegree = a := by omega
  have hdeg_γ2 : (minpoly F (γ ^ 2)).natDegree = a := by
    rw [minpoly_sq_natDegree_eq_of_charTwo γ, hdeg_γ]
  have h1_sub_ne : 1 - γ ^ 2 ≠ 0 := by
    intro h0
    have hsq1 : γ ^ 2 = algebraMap F ↥E 1 := by
      rw [map_one]
      exact (sub_eq_zero.mp h0).symm
    have hdeg1 : (minpoly F (γ ^ 2)).natDegree = 1 := by
      rw [hsq1, minpoly.eq_X_sub_C_of_algebraMap_inj (1 : F) (RingHom.injective (algebraMap F ↥E)),
        Polynomial.natDegree_X_sub_C]
    omega
  have hγ_not_F : γ ∉ Set.range (algebraMap F ↥E) := by
    rintro ⟨c, hc⟩
    have hdeg1 : (minpoly F γ).natDegree = 1 := by
      rw [← hc, minpoly.eq_X_sub_C_of_algebraMap_inj c (RingHom.injective (algebraMap F ↥E)),
        Polynomial.natDegree_X_sub_C]
    omega
  exact ⟨↥E, inferInstance, fK, inferInstance, γ, hfinrank, hdeg_γ, hdeg_γ2, h1_sub_ne, hγ_not_F⟩

/-! ## Section 2: Systematic Vandermonde MDS Matrices and Balanced Group Partitions -/

/-- Every `groupIncidenceMatrix R grp` has unit column sums. -/
private lemma hasUnitColSums_groupIncidenceMatrix {a n : ℕ} {R : Type*} [CommSemiring R]
    (grp : Fin n → Fin a) :
    HasUnitColSums (groupIncidenceMatrix R grp) := by
  intro i
  simp [groupIncidenceMatrix]

/-- Transposed Vandermonde determinant on injective points is invertible over a field. -/
private lemma isUnit_det_vandermonde_transpose {m : ℕ} {F : Type*} [Field F]
    (v : Fin m → F) (hv : Function.Injective v) :
    IsUnit (Matrix.vandermonde v).transpose.det := by
  rw [Matrix.det_transpose, Matrix.det_vandermonde, isUnit_iff_ne_zero]
  refine Finset.prod_ne_zero_iff.mpr fun i _ => ?_
  refine Finset.prod_ne_zero_iff.mpr fun j hj => ?_
  have hij : i ≠ j := ne_of_lt (Finset.mem_Ioi.mp hj)
  exact sub_ne_zero.mpr fun heq => hij (hv heq.symm)

/-- Systematic `16 × 80` MDS matrix `V = W_P⁻¹ * W` with unit column sums from any injective
`x : Fin 80 → F`. -/
private lemma exists_systematic_vandermonde_16_80 {F : Type*} [Field F]
    (x : Fin 80 → F) (hx : Function.Injective x) :
    ∃ V : Matrix (Fin 16) (Fin 80) F,
      IsMDSMatrix V ∧
      HasUnitColSums V ∧
      V.submatrix id (Fin.castAdd 64) = 1 := by
  let W : Matrix (Fin 16) (Fin 80) F := Matrix.of fun j i => (x i) ^ j.val
  have hW_sub : ∀ e : Fin 16 ↪ Fin 80,
      W.submatrix id e = (Matrix.vandermonde (x ∘ e)).transpose := by
    intro e
    ext j k
    simp [W, Matrix.vandermonde]
  have hW_unit : ∀ e : Fin 16 ↪ Fin 80, IsUnit (W.submatrix id e).det := by
    intro e
    rw [hW_sub e]
    exact isUnit_det_vandermonde_transpose (x ∘ e) (hx.comp e.injective)
  let eP : Fin 16 ↪ Fin 80 := ⟨Fin.castAdd 64, Fin.castAdd_injective 16 64⟩
  let W_P : Matrix (Fin 16) (Fin 16) F := W.submatrix id eP
  have hWP_unit : IsUnit W_P.det := hW_unit eP
  let V : Matrix (Fin 16) (Fin 80) F := W_P⁻¹ * W
  have hV_sys : V.submatrix id (Fin.castAdd 64) = 1 := by
    have hmul : V.submatrix id (Fin.castAdd 64) = W_P⁻¹ * W_P := by
      ext p q
      simp [V, W_P, eP, Matrix.mul_apply]
    rw [hmul, Matrix.nonsing_inv_mul W_P hWP_unit]
  have hV_mds : IsMDSMatrix V := by
    refine ⟨by decide, fun e => ?_⟩
    have hsub : V.submatrix id e = W_P⁻¹ * (W.submatrix id e) := by
      ext p q
      simp [V, Matrix.mul_apply]
    rw [hsub, Matrix.det_mul]
    have hinv_unit : IsUnit (W_P⁻¹).det := by
      rw [Matrix.isUnit_nonsing_inv_det_iff]
      exact hWP_unit
    exact hinv_unit.mul (hW_unit e)
  have hWV : W_P * V = W := by
    dsimp [V]
    rw [← Matrix.mul_assoc, Matrix.mul_nonsing_inv W_P hWP_unit, Matrix.one_mul]
  have hV_sum : HasUnitColSums V := by
    intro i
    have hrow0 := congr_fun (congr_fun hWV ⟨0, by decide⟩) i
    have hW0 : W ⟨0, by decide⟩ i = 1 := by simp [W]
    have hWP0 : ∀ p : Fin 16, W_P ⟨0, by decide⟩ p = 1 := fun p => by simp [W_P, W]
    rw [hW0] at hrow0
    rw [← hrow0, Matrix.mul_apply]
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [hWP0 p, one_mul]
  exact ⟨V, hV_mds, hV_sum, hV_sys⟩

/-- Explicit cardinality of `{i : Fin (a * M) | i.val % a = r.val}` via bijection with `Fin M`. -/
private lemma card_mod_fiber {a M : ℕ} (ha : 1 ≤ a) (r : Fin a) :
    (Finset.univ.filter fun i : Fin (a * M) =>
      (⟨i.val % a, Nat.mod_lt _ (by omega)⟩ : Fin a) = r).card = M := by
  let S := Finset.univ.filter fun i : Fin (a * M) =>
    (⟨i.val % a, Nat.mod_lt _ (by omega)⟩ : Fin a) = r
  have heq : S.card = Fintype.card (Fin M) := by
    rw [← Fintype.card_coe]
    refine Fintype.card_congr
      { toFun := fun i => ⟨i.1.val / a, Nat.div_lt_of_lt_mul (by nlinarith [i.1.isLt])⟩
        invFun := fun b =>
          ⟨⟨r.val + a * b.val, by nlinarith [r.isLt, b.isLt]⟩,
            by
              simp only [S, Finset.mem_filter, Finset.mem_univ, true_and, Fin.ext_iff]
              rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt r.isLt]⟩
        left_inv := fun i => by
          apply Subtype.ext; apply Fin.ext
          have hi : i.1.val % a = r.val := congr_arg Fin.val (Finset.mem_filter.mp i.2).2
          dsimp
          rw [← hi, add_comm]
          exact Nat.div_add_mod i.1.val a
        right_inv := fun b => by
          apply Fin.ext; dsimp
          rw [Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_zero_iff.mpr (Or.inr r.isLt),
            zero_add] }
  simpa using heq

/-- Explicit cardinality of `{i : Fin (a * M) | i.val / M = r.val}` via bijection with `Fin M`. -/
private lemma card_div_fiber {a M : ℕ} (hM : 1 ≤ M) (r : Fin a) :
    (Finset.univ.filter fun i : Fin (a * M) =>
      (⟨i.val / M, Nat.div_lt_of_lt_mul (by nlinarith [i.isLt])⟩ : Fin a) = r).card = M := by
  let S := Finset.univ.filter fun i : Fin (a * M) =>
    (⟨i.val / M, Nat.div_lt_of_lt_mul (by nlinarith [i.isLt])⟩ : Fin a) = r
  have heq : S.card = Fintype.card (Fin M) := by
    rw [← Fintype.card_coe]
    refine Fintype.card_congr
      { toFun := fun i => ⟨i.1.val % M, Nat.mod_lt _ (by omega)⟩
        invFun := fun b =>
          ⟨⟨b.val + M * r.val, by nlinarith [r.isLt, b.isLt]⟩,
            by
              simp only [S, Finset.mem_filter, Finset.mem_univ, true_and, Fin.ext_iff]
              rw [Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_zero_iff.mpr (Or.inr b.isLt),
                zero_add]⟩
        left_inv := fun i => by
          apply Subtype.ext; apply Fin.ext
          have hi : i.1.val / M = r.val := congr_arg Fin.val (Finset.mem_filter.mp i.2).2
          dsimp
          rw [← hi, add_comm]
          exact Nat.div_add_mod i.1.val M
        right_inv := fun b => by
          apply Fin.ext; dsimp
          rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt b.isLt] }
  simpa using heq

/-- Existence of an injective coordinate map `Fin 80 → GaloisField 2 8`. -/
private lemma exists_inj_fin80_gf256 :
    ∃ x : Fin 80 → GaloisField 2 8, Function.Injective x := by
  obtain ⟨hfinF, hnatCardF, _⟩ := gf256_natCard_and_char
  have : Finite (GaloisField 2 8) := hfinF
  let _ : Fintype (GaloisField 2 8) := Fintype.ofFinite (GaloisField 2 8)
  have hcard : Fintype.card (GaloisField 2 8) = 256 := by
    rw [← Nat.card_eq_fintype_card]; exact hnatCardF
  let eqv : Fin 256 ≃ GaloisField 2 8 := (Fintype.equivFinOfCardEq hcard).symm
  refine ⟨fun i => eqv (Fin.castLE (by decide) i), ?_⟩
  intro i j hij
  exact (Fin.castLE_injective (by decide)) (eqv.injective hij)

/-! ## Section 3: Proofs of `nonvacuous_flat_T16_64_plus_16` and `nonvacuous_flat_T8_64_plus_16` -/

/-- Proof of `nonvacuous_flat_T16_64_plus_16`. -/
theorem prove_nonvacuous_flat_T16_64_plus_16 :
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
  let F := GaloisField 2 8
  obtain ⟨K, hFieldK, hFinK, hAlgK, γ, hfinrank, hdegγ, hdegγ2, h1sub, hγnot⟩ :=
    exists_gf256_degree_extension 16 (by decide)
  obtain ⟨x, hx_inj⟩ := exists_inj_fin80_gf256
  obtain ⟨V, hV_mds, hV_sum, hV_sys⟩ := exists_systematic_vandermonde_16_80 x hx_inj
  let grp : Fin 80 → Fin 16 := fun i => ⟨i.val % 16, Nat.mod_lt _ (by decide)⟩
  let P : Matrix (Fin 16) (Fin 16) F := 1
  have hP_sum : HasUnitColSums P := fun j => by simp [P, Matrix.one_apply]
  have hUP : ((groupIncidenceMatrix F grp).submatrix id (Fin.castAdd 64)) * P = 1 := by
    rw [Matrix.mul_one]
    ext g p
    have hp_mod : p.val % 16 = p.val := Nat.mod_eq_of_lt p.isLt
    simp only [groupIncidenceMatrix, Matrix.submatrix_apply, Matrix.of_apply, id_eq,
      Fin.val_castAdd, grp, Fin.ext_iff, hp_mod, Matrix.one_apply]
    by_cases hpg : p.val = g.val
    · simp [hpg]
    · simp [hpg, Ne.symm hpg]
  have hcard5 : ∀ f : Fin 80, (Finset.univ.filter fun i : Fin 80 => grp i = grp f).card = 5 :=
    fun f => card_mod_fiber (a := 16) (M := 5) (by decide) (grp f)
  refine ⟨K, hFieldK, hFinK, hAlgK, γ, V, grp, P, hfinrank, hV_mds, hV_sum,
    hasUnitColSums_groupIncidenceMatrix grp, hP_sum, hdegγ, hdegγ2, hV_sys, hUP, h1sub, hγnot, ?_⟩
  intro f
  refine ⟨hcard5 f, ?_, prove_flat_T16_repair_bandwidth grp f (hcard5 f)⟩
  simp [P]

/-- Helper for `Flat T8`: from systematic MDS `V : 16 × 80` and `P = [I₈; 0]`, construct an 8-node
foreign omitted set `S_omit` and `8 × 16` elimination operator `A` for any failed node `f`. -/
private lemma exists_flat_T8_omit_and_elim {F : Type*} [Field F]
    (V : Matrix (Fin 16) (Fin 80) F)
    (P : Matrix (Fin 16) (Fin 8) F)
    (hP : ∀ (p : Fin 16) (g : Fin 8), P p g = if p.val = g.val then 1 else 0)
    (hV_mds : IsMDSMatrix V)
    (hV_sys : V.submatrix id (Fin.castAdd 64) = 1)
    (grp : Fin 80 → Fin 8)
    (hgrp : ∀ i : Fin 80, grp i = ⟨i.val % 8, Nat.mod_lt _ (by decide)⟩)
    (hcard10 : ∀ f : Fin 80, (Finset.univ.filter fun i : Fin 80 => grp i = grp f).card = 10)
    (f : Fin 80) :
    ∃ (S_omit : Finset (Fin 80)) (A : Matrix (Fin 8) (Fin 16) F),
      f ∉ S_omit ∧
      (∀ i ∈ S_omit, grp i ≠ grp f) ∧
      S_omit.card = 8 ∧
      (∀ i ∈ S_omit, ∀ p : Fin 8, (A * V) p i = 0) ∧
      IsUnit (A * P).det ∧
      flatRepairVolume grp S_omit f = 67 / 4 := by
  let g' : Fin 8 := if (grp f).val = 0 then ⟨1, by decide⟩ else ⟨0, by decide⟩
  have hg'_ne : g' ≠ grp f := by
    dsimp [g']
    split_ifs with h0 <;> (intro h; have hv := congr_arg Fin.val h; omega)
  let f_omit : Fin 8 → Fin 80 := fun t =>
    ⟨g'.val + 8 * (t.val + 2), by have := g'.isLt; have := t.isLt; omega⟩
  have hf_omit_inj : Function.Injective f_omit := by
    intro t₁ t₂ h
    have hv := congr_arg Fin.val h
    dsimp [f_omit] at hv
    exact Fin.ext (by omega)
  let e_omit : Fin 8 ↪ Fin 80 := ⟨f_omit, hf_omit_inj⟩
  let S_omit : Finset (Fin 80) := Finset.univ.map e_omit
  have hcard_omit : S_omit.card = 8 := by simp [S_omit]
  have hforeign_omit : ∀ i ∈ S_omit, grp i ≠ grp f := by
    intro i hi
    rcases Finset.mem_map.mp hi with ⟨t, _, rfl⟩
    have hgi : grp (f_omit t) = g' := by
      rw [hgrp]
      apply Fin.ext
      dsimp [f_omit]
      rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt g'.isLt]
    change grp (f_omit t) ≠ grp f
    rw [hgi]
    exact hg'_ne
  have hf_omit : f ∉ S_omit := fun hmem => hforeign_omit f hmem rfl
  let f16 : Fin 16 → Fin 80 := fun q =>
    if hq : q.val < 8 then ⟨q.val, by omega⟩
    else f_omit ⟨q.val - 8, by omega⟩
  have hf16_inj : Function.Injective f16 := by
    intro q₁ q₂ hq
    have hv := congr_arg Fin.val hq
    dsimp [f16, f_omit] at hv
    by_cases h1 : q₁.val < 8 <;> by_cases h2 : q₂.val < 8
    · simp only [h1, h2, ↓reduceDIte] at hv
      exact Fin.ext hv
    · simp only [h1, h2, ↓reduceDIte] at hv; omega
    · simp only [h1, h2, ↓reduceDIte] at hv; omega
    · simp only [h1, h2, ↓reduceDIte] at hv
      exact Fin.ext (by omega)
  let e16 : Fin 16 ↪ Fin 80 := ⟨f16, hf16_inj⟩
  have hM16_unit : IsUnit (V.submatrix id e16).det := hV_mds.2 e16
  let V_top : Matrix (Fin 8) (Fin 8) F :=
    Matrix.of fun p t => V ⟨p.val, by omega⟩ (f_omit t)
  let V_bot : Matrix (Fin 8) (Fin 8) F :=
    Matrix.of fun p t => V ⟨8 + p.val, by omega⟩ (f_omit t)
  have hV_parity_entry : ∀ (r16 : Fin 16) (p : Fin 8),
      V r16 ⟨p.val, by omega⟩ = if r16.val = p.val then 1 else 0 := by
    intro r16 p
    have hsys_entry := congr_fun (congr_fun hV_sys r16) ⟨p.val, by omega⟩
    simpa [Matrix.submatrix_apply, Matrix.one_apply, Fin.ext_iff] using hsys_entry
  let eqv16 : Fin 8 ⊕ Fin 8 ≃ Fin 16 := finSumFinEquiv
  have hblock_eq :
      (V.submatrix id e16).reindex eqv16.symm eqv16.symm =
        Matrix.fromBlocks (1 : Matrix (Fin 8) (Fin 8) F) V_top 0 V_bot := by
    ext r_sum c_sum
    rcases r_sum with r_top | r_bot <;> rcases c_sum with c_left | c_right
    · simp only [Matrix.reindex_apply, Matrix.submatrix_apply, id_eq, Equiv.symm_symm,
        Matrix.fromBlocks_apply₁₁]
      have hc : e16 (eqv16 (Sum.inl c_left)) = ⟨c_left.val, by omega⟩ := by
        have hlt : (eqv16 (Sum.inl c_left)).val < 8 := c_left.isLt
        simp [e16, f16, hlt]; rfl
      rw [hc, hV_parity_entry]
      have hr : (eqv16 (Sum.inl r_top)).val = r_top.val := rfl
      rw [hr]
      simp [Matrix.one_apply, Fin.ext_iff]
    · simp only [Matrix.reindex_apply, Matrix.submatrix_apply, id_eq, Equiv.symm_symm,
        Matrix.fromBlocks_apply₁₂, V_top, Matrix.of_apply]
      have hc : e16 (eqv16 (Sum.inr c_right)) = f_omit c_right := by
        have hr_val : (eqv16 (Sum.inr c_right)).val = 8 + c_right.val := rfl
        have hnlt : ¬((eqv16 (Sum.inr c_right)).val < 8) := by rw [hr_val]; omega
        simp only [e16, Function.Embedding.coeFn_mk, f16, hnlt, ↓reduceDIte]
        congr 1; apply Fin.ext; dsimp; rw [hr_val]; omega
      have hr : eqv16 (Sum.inl r_top) = ⟨r_top.val, by omega⟩ := rfl
      rw [hc, hr]
    · simp only [Matrix.reindex_apply, Matrix.submatrix_apply, id_eq, Equiv.symm_symm,
        Matrix.fromBlocks_apply₂₁, Matrix.zero_apply]
      have hc : e16 (eqv16 (Sum.inl c_left)) = ⟨c_left.val, by omega⟩ := by
        have hlt : (eqv16 (Sum.inl c_left)).val < 8 := c_left.isLt
        simp [e16, f16, hlt]; rfl
      rw [hc, hV_parity_entry]
      have hr : (eqv16 (Sum.inr r_bot)).val = 8 + r_bot.val := rfl
      have hne : (eqv16 (Sum.inr r_bot)).val ≠ c_left.val := by
        rw [hr]; have := c_left.isLt; omega
      simp [hne]
    · simp only [Matrix.reindex_apply, Matrix.submatrix_apply, id_eq, Equiv.symm_symm,
        Matrix.fromBlocks_apply₂₂, V_bot, Matrix.of_apply]
      have hc : e16 (eqv16 (Sum.inr c_right)) = f_omit c_right := by
        have hr_val : (eqv16 (Sum.inr c_right)).val = 8 + c_right.val := rfl
        have hnlt : ¬((eqv16 (Sum.inr c_right)).val < 8) := by rw [hr_val]; omega
        simp only [e16, Function.Embedding.coeFn_mk, f16, hnlt, ↓reduceDIte]
        congr 1; apply Fin.ext; dsimp; rw [hr_val]; omega
      have hr : eqv16 (Sum.inr r_bot) = ⟨8 + r_bot.val, by omega⟩ := rfl
      rw [hc, hr]
  have hVbot_unit : IsUnit V_bot.det := by
    have hdet_re := Matrix.det_reindex_self eqv16.symm (V.submatrix id e16)
    rw [hblock_eq, Matrix.det_fromBlocks_zero₂₁, Matrix.det_one, one_mul] at hdet_re
    rwa [hdet_re]
  let W_elim : Matrix (Fin 8) (Fin 8) F := -(V_top * V_bot⁻¹)
  let A : Matrix (Fin 8) (Fin 16) F :=
    Matrix.of fun p q =>
      if hq : q.val < 8 then (if p.val = q.val then 1 else 0)
      else W_elim p ⟨q.val - 8, by omega⟩
  have hAP_eq1 : A * P = 1 := by
    ext p g
    rw [Matrix.mul_apply, Finset.sum_eq_single ⟨g.val, by omega⟩]
    · have hlt : (⟨g.val, by omega⟩ : Fin 16).val < 8 := g.isLt
      simp only [A, Matrix.of_apply, hlt, ↓reduceDIte, hP, Matrix.one_apply]
      by_cases hpg : p = g
      · subst hpg; simp
      · have hv : p.val ≠ g.val := fun h => hpg (Fin.ext h)
        simp [hpg, hv]
    · intro q _ hne
      have hv : q.val ≠ g.val := fun h => hne (Fin.ext h)
      simp [hP, hv]
    · intro hnot; exact absurd (Finset.mem_univ _) hnot
  have hAP_unit : IsUnit (A * P).det := by rw [hAP_eq1, Matrix.det_one]; exact isUnit_one
  have hA_omit : ∀ i ∈ S_omit, ∀ p : Fin 8, (A * V) p i = 0 := by
    intro i hi p
    rcases Finset.mem_map.mp hi with ⟨t, _, rfl⟩
    change (∑ q : Fin (8 + 8), A p q * V q (f_omit t)) = 0
    rw [Fin.sum_univ_add]
    have hleft :
        (∑ q : Fin 8, A p (Fin.castAdd 8 q) * V (Fin.castAdd 8 q) (f_omit t)) = V_top p t := by
      rw [Finset.sum_eq_single p]
      · simp [A, V_top]; rfl
      · intro q _ hqp
        have hne : p.val ≠ q.val := fun hv => hqp (Fin.ext hv.symm)
        simp [A, hne]
      · intro hnot; exact absurd (Finset.mem_univ _) hnot
    have hright :
        (∑ q : Fin 8, A p (Fin.natAdd 8 q) * V (Fin.natAdd 8 q) (f_omit t)) =
          (W_elim * V_bot) p t := by
      rw [Matrix.mul_apply]
      refine Finset.sum_congr rfl fun q _ => ?_
      have hnlt : ¬((Fin.natAdd 8 q).val < 8) := by simp
      have hsub : (⟨(Fin.natAdd 8 q).val - 8, by omega⟩ : Fin 8) = q := by
        apply Fin.ext; simp
      simp only [A, Matrix.of_apply, hnlt, ↓reduceDIte, hsub, V_bot]
      rfl
    have hWV_cancel : W_elim * V_bot = -V_top := by
      dsimp [W_elim]
      rw [Matrix.neg_mul, Matrix.mul_assoc, Matrix.nonsing_inv_mul V_bot hVbot_unit,
        Matrix.mul_one]
    rw [hleft, hright, hWV_cancel, Matrix.neg_apply, add_neg_cancel]
  exact ⟨S_omit, A, hf_omit, hforeign_omit, hcard_omit, hA_omit, hAP_unit,
    prove_flat_T8_repair_bandwidth grp S_omit f (hcard10 f) hforeign_omit hcard_omit⟩

/-- Proof of `nonvacuous_flat_T8_64_plus_16`. -/
theorem prove_nonvacuous_flat_T8_64_plus_16 :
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
  let F := GaloisField 2 8
  obtain ⟨K, hFieldK, hFinK, hAlgK, γ, hfinrank, hdegγ, hdegγ2, h1sub, hγnot⟩ :=
    exists_gf256_degree_extension 8 (by decide)
  obtain ⟨x, hx_inj⟩ := exists_inj_fin80_gf256
  obtain ⟨V, hV_mds, hV_sum, hV_sys⟩ := exists_systematic_vandermonde_16_80 x hx_inj
  let grp : Fin 80 → Fin 8 := fun i => ⟨i.val % 8, Nat.mod_lt _ (by decide)⟩
  let P : Matrix (Fin 16) (Fin 8) F :=
    Matrix.of fun p g => if p.val = g.val then 1 else 0
  have hP_sum : HasUnitColSums P := by
    intro g
    rw [Finset.sum_eq_single (Fin.castAdd 8 g)]
    · simp [P]
    · intro p _ hne
      have hval_ne : p.val ≠ g.val := fun hv => hne (Fin.ext hv)
      simp [P, hval_ne]
    · intro hnot; exact absurd (Finset.mem_univ _) hnot
  have hUP : ((groupIncidenceMatrix F grp).submatrix id (Fin.castAdd 64)) * P = 1 := by
    ext g h
    rw [Matrix.mul_apply, Finset.sum_eq_single (Fin.castAdd 8 h)]
    · have hh_mod : h.val % 8 = h.val := Nat.mod_eq_of_lt h.isLt
      simp only [groupIncidenceMatrix, Matrix.submatrix_apply, Matrix.of_apply, id_eq,
        Fin.val_castAdd, grp, Fin.ext_iff, hh_mod, P, ↓reduceIte, mul_one, Matrix.one_apply]
      by_cases hgh : h.val = g.val
      · simp [hgh]
      · simp [hgh, Ne.symm hgh]
    · intro p _ hne
      have hval_ne : p.val ≠ h.val := fun hv => hne (Fin.ext hv)
      simp [P, hval_ne]
    · intro hnot; exact absurd (Finset.mem_univ _) hnot
  have hcard10 : ∀ f : Fin 80, (Finset.univ.filter fun i : Fin 80 => grp i = grp f).card = 10 :=
    fun f => card_mod_fiber (a := 8) (M := 10) (by decide) (grp f)
  refine ⟨K, hFieldK, hFinK, hAlgK, γ, V, grp, P, hfinrank, hV_mds, hV_sum,
    hasUnitColSums_groupIncidenceMatrix grp, hP_sum, hdegγ, hdegγ2, hV_sys, hUP, h1sub, hγnot, ?_⟩
  intro f
  exact ⟨hcard10 f,
    exists_flat_T8_omit_and_elim V P (fun _ _ => rfl) hV_mds hV_sys grp (fun _ => rfl) hcard10 f⟩

/-! ## Section 4: Proof of `nonvacuous_rack_T8_64_plus_16` -/

/-- Construct 80 injective nonzero coordinates in `GaloisField 2 8` partitioned into 8 fibres of
size 10 of `x ↦ x ^ 5 + x⁻¹ ^ 5` with `lam_rack 0 ≠ lam_rack 1` under `grp i = i / 10`. -/
private lemma exists_gf256_rack_fibres :
    ∃ (grp : Fin 80 → Fin 8)
      (x : Fin 80 → GaloisField 2 8)
      (lam_rack : Fin 8 → GaloisField 2 8),
      (∀ i : Fin 80, grp i = ⟨i.val / 10, by omega⟩) ∧
      Function.Injective x ∧
      (∀ i : Fin 80, x i ≠ 0 ∧ (x i) ^ 5 + (x i)⁻¹ ^ 5 = lam_rack (grp i)) ∧
      (∀ r : Fin 8, (Finset.univ.filter fun i : Fin 80 => grp i = r).card = 10) ∧
      lam_rack 0 ≠ lam_rack 1 := by
  classical
  let F := GaloisField 2 8
  obtain ⟨hfinF, hnatCardF, _⟩ := gf256_natCard_and_char
  have : Finite F := hfinF
  let _ : Fintype F := Fintype.ofFinite F
  have hcardF : Fintype.card F = 256 := by
    rw [← Nat.card_eq_fintype_card]; exact hnatCardF
  obtain ⟨g₀, hg₀_gen⟩ := IsCyclic.exists_generator (α := Fˣ)
  have hord : orderOf g₀ = 255 := by
    rw [orderOf_eq_card_of_forall_mem_zpowers hg₀_gen, Nat.card_eq_fintype_card,
      Fintype.card_units, hcardF]
  have hg₀_255 : g₀ ^ 255 = 1 := by rw [← hord]; exact pow_orderOf_eq_one g₀
  let grp : Fin 80 → Fin 8 := fun i => ⟨i.val / 10, by omega⟩
  let slot : Fin 80 → Fin 10 := fun i => ⟨i.val % 10, by omega⟩
  have hbal : ∀ r : Fin 8, (Finset.univ.filter fun i : Fin 80 => grp i = r).card = 10 :=
    fun r => card_div_fiber (a := 8) (M := 10) (by decide) r
  let expOf : Fin 8 → Fin 10 → ℕ := fun r b =>
    if b.val < 5 then (r.val + 1) + 51 * b.val
    else (51 - (r.val + 1)) + 51 * (b.val - 5)
  have hexp_lt : ∀ r b, expOf r b < 255 := by
    intro r b; dsimp [expOf]; split_ifs <;> (have := r.isLt; have := b.isLt; omega)
  have hexp_inj : ∀ r₁ b₁ r₂ b₂, expOf r₁ b₁ = expOf r₂ b₂ → r₁ = r₂ ∧ b₁ = b₂ := by
    intro r₁ b₁ r₂ b₂ heq
    dsimp [expOf] at heq
    have hr₁ := r₁.isLt; have hb₁ := b₁.isLt; have hr₂ := r₂.isLt; have hb₂ := b₂.isLt
    split_ifs at heq with h1 h2 h2
    · exact ⟨Fin.ext (by omega), Fin.ext (by omega)⟩
    · omega
    · omega
    · exact ⟨Fin.ext (by omega), Fin.ext (by omega)⟩
  let unitCoord : Fin 80 → Fˣ := fun i => g₀ ^ expOf (grp i) (slot i)
  let x : Fin 80 → F := fun i => (unitCoord i : F)
  have hx_inj : Function.Injective x := by
    intro i₁ i₂ hxeq
    have hu_eq : unitCoord i₁ = unitCoord i₂ := Units.ext hxeq
    dsimp [unitCoord] at hu_eq
    have hexp_eq : expOf (grp i₁) (slot i₁) = expOf (grp i₂) (slot i₂) := by
      have h1 : expOf (grp i₁) (slot i₁) < orderOf g₀ := by rw [hord]; exact hexp_lt _ _
      have h2 : expOf (grp i₂) (slot i₂) < orderOf g₀ := by rw [hord]; exact hexp_lt _ _
      exact pow_injOn_Iio_orderOf h1 h2 hu_eq
    obtain ⟨hgrp_eq, hslot_eq⟩ := hexp_inj _ _ _ _ hexp_eq
    have hg_val : i₁.val / 10 = i₂.val / 10 := congr_arg Fin.val hgrp_eq
    have hs_val : i₁.val % 10 = i₂.val % 10 := congr_arg Fin.val hslot_eq
    apply Fin.ext
    have hd1 := Nat.div_add_mod i₁.val 10
    have hd2 := Nat.div_add_mod i₂.val 10
    omega
  let lam_rack : Fin 8 → F := fun r =>
    (((g₀ ^ (5 * (r.val + 1)) : Fˣ) : F)) + ((((g₀ ^ (5 * (r.val + 1)))⁻¹ : Fˣ) : F))
  have hx_fibre : ∀ i : Fin 80, x i ≠ 0 ∧ (x i) ^ 5 + (x i)⁻¹ ^ 5 = lam_rack (grp i) := by
    intro i
    refine ⟨(unitCoord i).ne_zero, ?_⟩
    let r := grp i
    let b := slot i
    change ((unitCoord i : F)) ^ 5 + ((unitCoord i : F))⁻¹ ^ 5 = lam_rack r
    have hinv_val : ((unitCoord i : F))⁻¹ = (((unitCoord i)⁻¹ : Fˣ) : F) := by simp
    rw [hinv_val, ← Units.val_pow_eq_pow_val, ← Units.val_pow_eq_pow_val]
    dsimp [unitCoord, expOf]
    by_cases hb : b.val < 5
    · have hpow5 : (g₀ ^ (if b.val < 5 then (r.val + 1) + 51 * b.val
          else (51 - (r.val + 1)) + 51 * (b.val - 5))) ^ 5 = g₀ ^ (5 * (r.val + 1)) := by
        simp only [hb, ↓reduceIte, ← pow_mul]
        have hexp : ((r.val + 1) + 51 * b.val) * 5 = 5 * (r.val + 1) + 255 * b.val := by ring
        rw [hexp, pow_add, pow_mul g₀ 255 b.val, hg₀_255, one_pow, mul_one]
      have hinv5 : ((g₀ ^ (if b.val < 5 then (r.val + 1) + 51 * b.val
          else (51 - (r.val + 1)) + 51 * (b.val - 5)))⁻¹) ^ 5 =
            (g₀ ^ (5 * (r.val + 1)))⁻¹ := by
        rw [inv_pow, hpow5]
      change (((g₀ ^ _) ^ 5 : Fˣ) : F) + ((((g₀ ^ _)⁻¹) ^ 5 : Fˣ) : F) = lam_rack r
      rw [hpow5, hinv5]
    · have hpow5 : (g₀ ^ (if b.val < 5 then (r.val + 1) + 51 * b.val
          else (51 - (r.val + 1)) + 51 * (b.val - 5))) ^ 5 = (g₀ ^ (5 * (r.val + 1)))⁻¹ := by
        simp only [hb, ↓reduceIte, ← pow_mul]
        have hr_lt : r.val < 8 := r.isLt
        have hexp : ((51 - (r.val + 1)) + 51 * (b.val - 5)) * 5 + 5 * (r.val + 1) =
            255 * (1 + (b.val - 5)) := by omega
        apply mul_right_cancel (b := g₀ ^ (5 * (r.val + 1)))
        rw [inv_mul_cancel, ← pow_add, hexp, pow_mul g₀ 255 _, hg₀_255, one_pow]
      have hinv5 : ((g₀ ^ (if b.val < 5 then (r.val + 1) + 51 * b.val
          else (51 - (r.val + 1)) + 51 * (b.val - 5)))⁻¹) ^ 5 = g₀ ^ (5 * (r.val + 1)) := by
        rw [inv_pow, hpow5, inv_inv]
      change (((g₀ ^ _) ^ 5 : Fˣ) : F) + ((((g₀ ^ _)⁻¹) ^ 5 : Fˣ) : F) = lam_rack r
      rw [hpow5, hinv5, add_comm]
  have hlam01_ne : lam_rack 0 ≠ lam_rack 1 := by
    intro hlam_eq
    let z₁ : Fˣ := g₀ ^ 5
    let z₂ : Fˣ := g₀ ^ 10
    have heqF : (z₁ : F) + (z₁ : F)⁻¹ = (z₂ : F) + (z₂ : F)⁻¹ := by
      simpa [lam_rack, z₁, z₂] using hlam_eq
    have hz₁_ne : (z₁ : F) ≠ 0 := z₁.ne_zero
    have hz₂_ne : (z₂ : F) ≠ 0 := z₂.ne_zero
    have hfac : ((z₁ : F) - (z₂ : F)) * ((z₁ : F) * (z₂ : F) - 1) = 0 := by
      have hmul0 :
          (z₁ : F) * (z₂ : F) * (((z₁ : F) + (z₁ : F)⁻¹) - ((z₂ : F) + (z₂ : F)⁻¹)) = 0 := by
        rw [sub_eq_zero.mpr heqF, mul_zero]
      have hid :
          (z₁ : F) * (z₂ : F) * (((z₁ : F) + (z₁ : F)⁻¹) - ((z₂ : F) + (z₂ : F)⁻¹)) =
            ((z₁ : F) - (z₂ : F)) * ((z₁ : F) * (z₂ : F) - 1) := by
        have h1 : (z₁ : F) * (z₂ : F) * (z₁ : F)⁻¹ = (z₂ : F) := by
          rw [mul_comm (z₁ : F) (z₂ : F), mul_assoc, mul_inv_cancel₀ hz₁_ne, mul_one]
        have h2 : (z₁ : F) * (z₂ : F) * (z₂ : F)⁻¹ = (z₁ : F) := by
          rw [mul_assoc, mul_inv_cancel₀ hz₂_ne, mul_one]
        calc
          (z₁ : F) * (z₂ : F) * (((z₁ : F) + (z₁ : F)⁻¹) - ((z₂ : F) + (z₂ : F)⁻¹))
            = (z₁ : F) * (z₂ : F) * (z₁ : F) + (z₁ : F) * (z₂ : F) * (z₁ : F)⁻¹ -
              ((z₁ : F) * (z₂ : F) * (z₂ : F) + (z₁ : F) * (z₂ : F) * (z₂ : F)⁻¹) := by ring
          _ = (z₁ : F) * (z₂ : F) * (z₁ : F) + (z₂ : F) -
              ((z₁ : F) * (z₂ : F) * (z₂ : F) + (z₁ : F)) := by rw [h1, h2]
          _ = ((z₁ : F) - (z₂ : F)) * ((z₁ : F) * (z₂ : F) - 1) := by ring
      rwa [hid] at hmul0
    rcases mul_eq_zero.mp hfac with hsub0 | hprod1
    · have hz_eq : z₁ = z₂ := Units.ext (sub_eq_zero.mp hsub0)
      have hg5 : g₀ ^ 5 = 1 := by
        have hmul : g₀ ^ 5 * 1 = g₀ ^ 5 * g₀ ^ 5 := by
          rw [mul_one, ← pow_add]
          exact hz_eq
        exact (mul_left_cancel hmul).symm
      have hdvd : 255 ∣ 5 := by
        rw [← hord]
        exact orderOf_dvd_iff_pow_eq_one.mpr hg5
      omega
    · have hz_prod : z₁ * z₂ = 1 := by
        apply Units.ext
        simpa using sub_eq_zero.mp hprod1
      have hg15 : g₀ ^ 15 = 1 := by
        have h15 : z₁ * z₂ = g₀ ^ 15 := by dsimp [z₁, z₂]; rw [← pow_add]
        rwa [h15] at hz_prod
      have hdvd : 255 ∣ 15 := by
        rw [← hord]
        exact orderOf_dvd_iff_pow_eq_one.mpr hg15
      omega
  exact ⟨grp, x, lam_rack, fun _ => rfl, hx_inj, hx_fibre, hbal, hlam01_ne⟩

/-- From rack-fibre coordinates `(grp, x, lam_rack)`, construct systematic MDS `V`, projection `A`,
and unit-column-sum `P` with `IsUnit (A * P).det`. -/
private lemma exists_rack_T8_matrices {F : Type*} [Field F]
    (grp : Fin 80 → Fin 8) (x : Fin 80 → F) (lam_rack : Fin 8 → F)
    (hgrp : ∀ i : Fin 80, grp i = ⟨i.val / 10, by omega⟩)
    (hx_inj : Function.Injective x)
    (hx_fibre : ∀ i : Fin 80, x i ≠ 0 ∧ (x i) ^ 5 + (x i)⁻¹ ^ 5 = lam_rack (grp i))
    (hlam01_ne : lam_rack 0 ≠ lam_rack 1) :
    ∃ (V : Matrix (Fin 16) (Fin 80) F)
      (P : Matrix (Fin 16) (Fin 8) F)
      (A : Matrix (Fin 8) (Fin 16) F),
      IsMDSMatrix V ∧
      HasUnitColSums V ∧
      HasUnitColSums P ∧
      V.submatrix id (Fin.castAdd 64) = 1 ∧
      (∀ (p : Fin 8) (i : Fin 80),
        (A * V) p i = 1 * rackCheckVec (m := 4) (lam_rack (grp i)) (x i) p) ∧
      IsUnit (A * P).det := by
  classical
  let W : Matrix (Fin 16) (Fin 80) F := Matrix.of fun t i => (x i) ^ t.val * (x i)⁻¹ ^ 5
  have hW_unit : ∀ e : Fin 16 ↪ Fin 80, IsUnit (W.submatrix id e).det := by
    intro e
    let D_scale : Matrix (Fin 16) (Fin 16) F := Matrix.diagonal fun k => (x (e k))⁻¹ ^ 5
    have hfactor : W.submatrix id e = (Matrix.vandermonde (x ∘ e)).transpose * D_scale := by
      ext t k
      simp [W, D_scale, Matrix.mul_apply, Matrix.diagonal_apply, Matrix.vandermonde]
    rw [hfactor, Matrix.det_mul]
    have hv_unit := isUnit_det_vandermonde_transpose (x ∘ e) (hx_inj.comp e.injective)
    have hd_unit : IsUnit D_scale.det := by
      rw [Matrix.det_diagonal, isUnit_iff_ne_zero]
      refine Finset.prod_ne_zero_iff.mpr fun k _ => ?_
      exact pow_ne_zero 5 (inv_ne_zero (hx_fibre (e k)).1)
    exact hv_unit.mul hd_unit
  let eP : Fin 16 ↪ Fin 80 := ⟨Fin.castAdd 64, Fin.castAdd_injective 16 64⟩
  let W_P : Matrix (Fin 16) (Fin 16) F := W.submatrix id eP
  have hWP_unit : IsUnit W_P.det := hW_unit eP
  let V : Matrix (Fin 16) (Fin 80) F := W_P⁻¹ * W
  have hV_sys : V.submatrix id (Fin.castAdd 64) = 1 := by
    have hmul : V.submatrix id (Fin.castAdd 64) = W_P⁻¹ * W_P := by
      ext p q; simp [V, W_P, eP, Matrix.mul_apply]
    rw [hmul, Matrix.nonsing_inv_mul W_P hWP_unit]
  have hV_mds : IsMDSMatrix V := by
    refine ⟨by decide, fun e => ?_⟩
    have hsub : V.submatrix id e = W_P⁻¹ * (W.submatrix id e) := by
      ext p q; simp [V, Matrix.mul_apply]
    rw [hsub, Matrix.det_mul]
    have hinv_unit : IsUnit (W_P⁻¹).det :=
      (Matrix.isUnit_nonsing_inv_det_iff (A := W_P)).mpr hWP_unit
    exact hinv_unit.mul (hW_unit e)
  have hWV : W_P * V = W := by
    dsimp [V]
    rw [← Matrix.mul_assoc, Matrix.mul_nonsing_inv W_P hWP_unit, Matrix.one_mul]
  have hW_row5 : ∀ i : Fin 80, W ⟨5, by decide⟩ i = 1 := by
    intro i
    dsimp [W]
    rw [← mul_pow, mul_inv_cancel₀ (hx_fibre i).1, one_pow]
  have hV_sum : HasUnitColSums V := by
    intro i
    have hrow5 := congr_fun (congr_fun hWV ⟨5, by decide⟩) i
    rw [hW_row5 i] at hrow5
    rw [← hrow5, Matrix.mul_apply]
    refine Finset.sum_congr rfl fun p _ => ?_
    have hWP5 : W_P ⟨5, by decide⟩ p = 1 := hW_row5 (eP p)
    rw [hWP5, one_mul]
  let A : Matrix (Fin 8) (Fin 16) F :=
    Matrix.of fun p q => rackCheckVec (m := 4) (lam_rack (grp (eP q))) (x (eP q)) p
  have hW_entry_pow : ∀ (j : ℕ) (hj : 5 + j < 16) (i : Fin 80),
      W ⟨5 + j, hj⟩ i = (x i) ^ j := by
    intro j _ i
    dsimp [W]
    rw [add_comm 5 j, pow_add, mul_assoc, ← mul_pow, mul_inv_cancel₀ (hx_fibre i).1,
      one_pow, mul_one]
  have hW_entry_lam : ∀ (j : ℕ) (hj : j < 4) (i : Fin 80),
      W ⟨10 + j, by omega⟩ i + W ⟨j, by omega⟩ i = lam_rack (grp i) * (x i) ^ j := by
    intro j _ i
    dsimp [W]
    rw [← (hx_fibre i).2, add_mul]
    congr 1
    · rw [show 10 + j = j + 5 + 5 by omega, pow_add (x i) (j + 5) 5, mul_assoc, ← mul_pow,
        mul_inv_cancel₀ (hx_fibre i).1, one_pow, mul_one, pow_add, mul_comm]
    · ring
  let C_coeff : Matrix (Fin 8) (Fin 16) F :=
    Matrix.of fun p t =>
      if hp : p.val < 4 then
        if t.val = 5 + p.val then 1 else 0
      else
        if t.val = 10 + (p.val - 4) then 1
        else if t.val = p.val - 4 then 1
        else 0
  have hCW : ∀ (p : Fin 8) (i : Fin 80),
      (C_coeff * W) p i = rackCheckVec (m := 4) (lam_rack (grp i)) (x i) p := by
    intro p i
    rw [Matrix.mul_apply]
    by_cases hp : p.val < 4
    · rw [Finset.sum_eq_single ⟨5 + p.val, by omega⟩]
      · simp [C_coeff, hp, rackCheckVec, hW_entry_pow p.val (by omega) i]
      · intro t _ hne
        have htv : t.val ≠ 5 + p.val := fun hv => hne (Fin.ext hv)
        simp [C_coeff, hp, htv]
      · intro hnot; exact absurd (Finset.mem_univ _) hnot
    · let j : ℕ := p.val - 4
      have hj_lt : j < 4 := by have := p.isLt; omega
      let t₁ : Fin 16 := ⟨10 + j, by omega⟩
      let t₂ : Fin 16 := ⟨j, by omega⟩
      have ht_ne : t₁ ≠ t₂ := by
        intro h; have hv := congr_arg Fin.val h; dsimp [t₁, t₂] at hv; omega
      have hsum2 :
          (∑ t : Fin 16, C_coeff p t * W t i) = C_coeff p t₁ * W t₁ i + C_coeff p t₂ * W t₂ i := by
        refine (Finset.sum_subset (Finset.subset_univ ({t₁, t₂} : Finset (Fin 16))) ?_).symm.trans
          (Finset.sum_pair ht_ne)
        intro t _ hnot
        simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hnot
        have h1 : t.val ≠ 10 + j := fun hv => hnot.1 (Fin.ext hv)
        have h2 : t.val ≠ j := fun hv => hnot.2 (Fin.ext hv)
        simp [C_coeff, hp, j, h1, h2]
      rw [hsum2]
      have hc1 : C_coeff p t₁ = 1 := by simp [C_coeff, hp, t₁, j]
      have hc2 : C_coeff p t₂ = 1 := by simp [C_coeff, hp, t₂, j]
      rw [hc1, hc2, one_mul, one_mul]
      simpa [rackCheckVec, hp, t₁, t₂, j] using hW_entry_lam j hj_lt i
  have hA_eq_CWP : A = C_coeff * W_P := by
    ext p q
    have hq := hCW p (eP q)
    simpa [A, W_P, Matrix.mul_apply] using hq.symm
  have hAV : ∀ (p : Fin 8) (i : Fin 80),
      (A * V) p i = 1 * rackCheckVec (m := 4) (lam_rack (grp i)) (x i) p := by
    intro p i
    rw [one_mul, hA_eq_CWP, Matrix.mul_assoc, hWV]
    exact hCW p i
  let f₈ : Fin 8 → Fin 16 := fun k =>
    if hk : k.val < 4 then ⟨k.val, by omega⟩
    else ⟨10 + (k.val - 4), by omega⟩
  have hf₈_inj : Function.Injective f₈ := by
    intro k₁ k₂ hk
    have hv := congr_arg Fin.val hk
    dsimp [f₈] at hv
    by_cases h1 : k₁.val < 4 <;> by_cases h2 : k₂.val < 4
    · simp only [h1, h2, ↓reduceDIte] at hv; exact Fin.ext hv
    · simp only [h1, h2, ↓reduceDIte] at hv; omega
    · simp only [h1, h2, ↓reduceDIte] at hv; omega
    · simp only [h1, h2, ↓reduceDIte] at hv; exact Fin.ext (by omega)
  let e₈ : Fin 8 ↪ Fin 16 := ⟨f₈, hf₈_inj⟩
  let A₈ : Matrix (Fin 8) (Fin 8) F := A.submatrix id e₈
  let x₀ : Fin 4 → F := fun s => x ⟨s.val, by omega⟩
  let x₁ : Fin 4 → F := fun s => x ⟨10 + s.val, by omega⟩
  let V₀T : Matrix (Fin 4) (Fin 4) F := (Matrix.vandermonde x₀).transpose
  let V₁T : Matrix (Fin 4) (Fin 4) F := (Matrix.vandermonde x₁).transpose
  let eqv8 : Fin 4 ⊕ Fin 4 ≃ Fin 8 := finSumFinEquiv
  have hA8_block :
      A₈.reindex eqv8.symm eqv8.symm =
        Matrix.fromBlocks V₀T V₁T (lam_rack 0 • V₀T) (lam_rack 1 • V₁T) := by
    ext r_sum c_sum
    rcases r_sum with r_top | r_bot <;> rcases c_sum with c_l | c_r
    · simp only [Matrix.reindex_apply, Matrix.submatrix_apply, id_eq, Equiv.symm_symm,
        Matrix.fromBlocks_apply₁₁, A₈, A, Matrix.of_apply, V₀T, Matrix.transpose_apply,
        Matrix.vandermonde]
      have he : eP (e₈ (eqv8 (Sum.inl c_l))) = ⟨c_l.val, by omega⟩ := by
        have hlt : (eqv8 (Sum.inl c_l)).val < 4 := c_l.isLt
        simp [e₈, f₈, hlt, eP]; rfl
      have hr : (eqv8 (Sum.inl r_top)).val = r_top.val := rfl
      have hlt : r_top.val < 4 := r_top.isLt
      rw [he]
      simp [rackCheckVec, hr, hlt, x₀]
    · simp only [Matrix.reindex_apply, Matrix.submatrix_apply, id_eq, Equiv.symm_symm,
        Matrix.fromBlocks_apply₁₂, A₈, A, Matrix.of_apply, V₁T, Matrix.transpose_apply,
        Matrix.vandermonde]
      have he : eP (e₈ (eqv8 (Sum.inr c_r))) = ⟨10 + c_r.val, by omega⟩ := by
        have hc_val : (eqv8 (Sum.inr c_r)).val = 4 + c_r.val := rfl
        apply Fin.ext
        simp [e₈, f₈, eP, hc_val]
      have hr : (eqv8 (Sum.inl r_top)).val = r_top.val := rfl
      have hlt : r_top.val < 4 := r_top.isLt
      rw [he]
      simp [rackCheckVec, hr, hlt, x₁]
    · simp only [Matrix.reindex_apply, Matrix.submatrix_apply, id_eq, Equiv.symm_symm,
        Matrix.fromBlocks_apply₂₁, A₈, A, Matrix.of_apply, V₀T, Matrix.smul_apply,
        Matrix.transpose_apply, Matrix.vandermonde, smul_eq_mul]
      have he : eP (e₈ (eqv8 (Sum.inl c_l))) = ⟨c_l.val, by omega⟩ := by
        have hlt : (eqv8 (Sum.inl c_l)).val < 4 := c_l.isLt
        simp [e₈, f₈, hlt, eP]; rfl
      have hgrp0 : grp ⟨c_l.val, by omega⟩ = 0 := by
        rw [hgrp]; apply Fin.ext; dsimp; have := c_l.isLt; omega
      have hr : (eqv8 (Sum.inr r_bot)).val = 4 + r_bot.val := rfl
      rw [he, hgrp0]
      simp [rackCheckVec, hr, x₀]
    · simp only [Matrix.reindex_apply, Matrix.submatrix_apply, id_eq, Equiv.symm_symm,
        Matrix.fromBlocks_apply₂₂, A₈, A, Matrix.of_apply, V₁T, Matrix.smul_apply,
        Matrix.transpose_apply, Matrix.vandermonde, smul_eq_mul]
      have he : eP (e₈ (eqv8 (Sum.inr c_r))) = ⟨10 + c_r.val, by omega⟩ := by
        have hc_val : (eqv8 (Sum.inr c_r)).val = 4 + c_r.val := rfl
        apply Fin.ext
        simp [e₈, f₈, eP, hc_val]
      have hgrp1 : grp ⟨10 + c_r.val, by omega⟩ = 1 := by
        rw [hgrp]; apply Fin.ext; dsimp; have := c_r.isLt; omega
      have hr : (eqv8 (Sum.inr r_bot)).val = 4 + r_bot.val := rfl
      rw [he, hgrp1]
      simp [rackCheckVec, hr, x₁]
  have hA8_unit : IsUnit A₈.det := by
    have hfactor :
        Matrix.fromBlocks V₀T V₁T (lam_rack 0 • V₀T) (lam_rack 1 • V₁T) =
          Matrix.fromBlocks (1 : Matrix (Fin 4) (Fin 4) F) 0
            (lam_rack 0 • (1 : Matrix (Fin 4) (Fin 4) F)) (1 : Matrix (Fin 4) (Fin 4) F) *
          Matrix.fromBlocks V₀T V₁T 0 ((lam_rack 1 - lam_rack 0) • V₁T) := by
      rw [Matrix.fromBlocks_multiply]
      simp [sub_smul]
    have hdet_re := (Matrix.det_reindex_self eqv8.symm A₈).symm
    rw [hdet_re, hA8_block, hfactor, Matrix.det_mul,
      Matrix.det_fromBlocks_zero₁₂, Matrix.det_one, one_mul, one_mul,
      Matrix.det_fromBlocks_zero₂₁, Matrix.det_smul, Fintype.card_fin]
    have hv₀ : IsUnit V₀T.det :=
      isUnit_det_vandermonde_transpose x₀ fun s₁ s₂ h => by
        have hv : s₁.val = s₂.val := congr_arg (Fin.val : Fin 80 → ℕ) (hx_inj h)
        exact Fin.ext hv
    have hv₁ : IsUnit V₁T.det :=
      isUnit_det_vandermonde_transpose x₁ fun s₁ s₂ h => by
        have hv := congr_arg (Fin.val : Fin 80 → ℕ) (hx_inj h)
        dsimp at hv; exact Fin.ext (by omega)
    have hdiff_unit : IsUnit ((lam_rack 1 - lam_rack 0) ^ 4) := by
      rw [isUnit_iff_ne_zero]
      exact pow_ne_zero 4 (sub_ne_zero.mpr hlam01_ne.symm)
    exact hv₀.mul (hdiff_unit.mul hv₁)
  let R_target : Matrix (Fin 8) (Fin 8) F :=
    Matrix.of fun i j =>
      if i.val = 0 then 1
      else if i = j then 1
      else 0
  have hR_tri : R_target.BlockTriangular id := by
    intro i j hij
    have hlt : j.val < i.val := hij
    have hi_pos : i.val ≠ 0 := by omega
    have hi0 : i ≠ 0 := fun h => hi_pos (by simp [h])
    have hne : i ≠ j := fun h => by rw [h] at hlt; omega
    simp [R_target, hi0, hne]
  have hR_unit : IsUnit R_target.det := by
    rw [Matrix.det_of_isUpperTriangular hR_tri, isUnit_iff_ne_zero]
    refine Finset.prod_ne_zero_iff.mpr fun i _ => ?_
    by_cases hi0 : i = 0 <;> simp [R_target, hi0]
  let P₀ : Matrix (Fin 8) (Fin 8) F := A₈⁻¹ * R_target
  let P : Matrix (Fin 16) (Fin 8) F :=
    Matrix.of fun q g =>
      if hmem : ∃ k : Fin 8, e₈ k = q then P₀ (Classical.choose hmem) g else 0
  have hPe₈ : ∀ (k : Fin 8) (g : Fin 8), P (e₈ k) g = P₀ k g := by
    intro k g
    have hmem : ∃ k' : Fin 8, e₈ k' = e₈ k := ⟨k, rfl⟩
    have hchoose : Classical.choose hmem = k := e₈.injective (Classical.choose_spec hmem)
    dsimp [P]
    rw [dite_eq_left_of_eq_true (eq_true hmem), hchoose]
  have hAP_eq : A * P = R_target := by
    have hAP_A8P0 : A * P = A₈ * P₀ := by
      ext p g
      rw [Matrix.mul_apply, Matrix.mul_apply]
      have himg1 :
          (∑ q : Fin 16, A p q * P q g) =
            ∑ q ∈ Finset.univ.image e₈, A p q * P q g := by
        symm
        refine Finset.sum_subset (Finset.subset_univ _) fun q _ hnot => ?_
        have hno_k : ¬∃ k : Fin 8, e₈ k = q := by
          rintro ⟨k, rfl⟩
          exact hnot (Finset.mem_image_of_mem e₈ (Finset.mem_univ k))
        have hPq : P q g = 0 := by dsimp [P]; rw [dite_eq_right_of_eq_false (eq_false hno_k)]
        rw [hPq, mul_zero]
      rw [himg1, Finset.sum_image (fun _ _ _ _ h => e₈.injective h)]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [hPe₈ k g]
      rfl
    rw [hAP_A8P0]
    dsimp [P₀]
    rw [← Matrix.mul_assoc, Matrix.mul_nonsing_inv A₈ hA8_unit, Matrix.one_mul]
  have hAP_unit : IsUnit (A * P).det := by rw [hAP_eq]; exact hR_unit
  have hP_sum : HasUnitColSums P := by
    intro g
    have hrow0 := congr_fun (congr_fun hAP_eq ⟨0, by decide⟩) g
    have hR0 : R_target ⟨0, by decide⟩ g = 1 := by simp [R_target]
    rw [hR0] at hrow0
    rw [← hrow0, Matrix.mul_apply]
    refine Finset.sum_congr rfl fun q _ => ?_
    have hA0 : A ⟨0, by decide⟩ q = 1 := by simp [A, rackCheckVec]
    rw [hA0, one_mul]
  exact ⟨V, P, A, hV_mds, hV_sum, hP_sum, hV_sys, hAV, hAP_unit⟩

/-- Proof of `nonvacuous_rack_T8_64_plus_16`. -/
theorem prove_nonvacuous_rack_T8_64_plus_16 :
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
  obtain ⟨K, hFieldK, hFinK, hAlgK, γ, hfinrank, hdegγ, hdegγ2, _, hγnot⟩ :=
    exists_gf256_degree_extension 8 (by decide)
  obtain ⟨grp, x, lam_rack, hgrp, hx_inj, hx_fibre, hbal, hlam01_ne⟩ :=
    exists_gf256_rack_fibres
  obtain ⟨V, P, A, hV_mds, hV_sum, hP_sum, hV_sys, hAV, hAP_unit⟩ :=
    exists_rack_T8_matrices grp x lam_rack hgrp hx_inj hx_fibre hlam01_ne
  refine ⟨K, hFieldK, hFinK, hAlgK, γ, V, grp, x, lam_rack, P, A,
    hfinrank, hV_mds, hV_sum, hasUnitColSums_groupIncidenceMatrix grp, hP_sum,
    hdegγ, hdegγ2, hV_sys, hx_inj, hx_fibre, hbal, hAV, hAP_unit, hγnot, ?_⟩
  intro f
  exact (prove_rack_T8_cross_rack_bandwidth_achieves_cutset grp hbal f).1

end TransposedParityMds
