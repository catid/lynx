module

public import TransposedParityMds.Defs
public import Mathlib.Data.Rat.Lemmas
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.NormNum
public import Mathlib.Tactic.Ring

@[expose] public section

/-!
# Unified Repair Determinant and Flat Single-Node Repair Proofs
-/

namespace TransposedParityMds

/-- Auxiliary helper: if a square matrix over a commutative ring has invertible determinant and
annihilates a vector `v`, then `v = 0`. -/
lemma eq_zero_of_isUnit_det_mulVec {m : ℕ} {R : Type*} [CommRing R]
    (M : Matrix (Fin m) (Fin m) R) (hM : IsUnit M.det)
    (v : Fin m → R) (hv : M.mulVec v = 0) : v = 0 := by
  have hinv : M⁻¹ * M = 1 := Matrix.nonsing_inv_mul M hM
  calc
    v = (1 : Matrix (Fin m) (Fin m) R).mulVec v := (Matrix.one_mulVec v).symm
    _ = (M⁻¹ * M).mulVec v := by rw [hinv]
    _ = M⁻¹.mulVec (M.mulVec v) := (Matrix.mulVec_mulVec v M⁻¹ M).symm
    _ = M⁻¹.mulVec 0 := by rw [hv]
    _ = 0 := Matrix.mulVec_zero M⁻¹

/-- Proof of `det_smul_add_colOuterBasis`. -/
theorem prove_det_smul_add_colOuterBasis
    {a : ℕ} {F K : Type*} [CommRing F] [CommRing K] [Algebra F K]
    (_ha : 1 ≤ a) (R : Matrix (Fin a) (Fin a) F)
    (w : Fin a → F) (g : Fin a) (γ : K) :
    (γ • R.map (algebraMap F K) + (colOuterBasis w g).map (algebraMap F K)).det =
      γ ^ a * algebraMap F K R.det +
        γ ^ (a - 1) * algebraMap F K (R.updateCol g w).det := by
  let R_K : Matrix (Fin a) (Fin a) K := R.map (algebraMap F K)
  let w_K : Fin a → K := fun i => algebraMap F K (w i)
  have hmat :
      γ • R_K + (colOuterBasis w g).map (algebraMap F K) =
        (γ • R_K).updateCol g ((fun i => (γ • R_K) i g) + w_K) := by
    ext i j
    by_cases hj : j = g
    · subst hj
      simp [colOuterBasis, Matrix.updateCol_self, Pi.add_apply, w_K]
    · simp [colOuterBasis, hj]
  rw [show γ • R.map (algebraMap F K) + (colOuterBasis w g).map (algebraMap F K) =
        (γ • R_K).updateCol g ((fun i => (γ • R_K) i g) + w_K) from hmat]
  rw [Matrix.det_updateCol_add]
  have hself : (γ • R_K).updateCol g (fun i => (γ • R_K) i g) = γ • R_K := by
    ext i j
    by_cases hj : j = g
    · subst hj; simp [Matrix.updateCol_self]
    · simp [Matrix.updateCol_ne hj]
  rw [hself, Matrix.det_smul, Matrix.det_updateCol_smul_left, Fintype.card_fin]
  have hmap_R : R_K.det = algebraMap F K R.det := by
    simpa [R_K, RingHom.mapMatrix_apply] using (RingHom.map_det (algebraMap F K) R).symm
  have hupd_map : R_K.updateCol g w_K = (R.updateCol g w).map (algebraMap F K) := by
    ext i j
    by_cases hj : j = g
    · subst hj; simp [R_K, w_K, Matrix.updateCol_self]
    · simp [R_K, Matrix.updateCol_ne hj]
  have hmap_upd : (R_K.updateCol g w_K).det = algebraMap F K (R.updateCol g w).det := by
    rw [hupd_map]
    simpa [RingHom.mapMatrix_apply] using
      (RingHom.map_det (algebraMap F K) (R.updateCol g w)).symm
  rw [hmap_R, hmap_upd]

/-- Proof of `det_smul_one_add_colOuterBasis`. -/
theorem prove_det_smul_one_add_colOuterBasis
    {a : ℕ} {F K : Type*} [CommRing F] [CommRing K] [Algebra F K]
    (ha : 1 ≤ a) (w : Fin a → F) (g : Fin a) (γ : K) :
    (γ • (1 : Matrix (Fin a) (Fin a) K) + (colOuterBasis w g).map (algebraMap F K)).det =
      γ ^ (a - 1) * (γ + algebraMap F K (w g)) := by
  have hone_map : (1 : Matrix (Fin a) (Fin a) F).map (algebraMap F K) = 1 := by
    ext i j
    by_cases hij : i = j
    · subst hij; simp
    · simp [Matrix.one_apply_ne hij]
  rw [← hone_map, prove_det_smul_add_colOuterBasis ha (1 : Matrix (Fin a) (Fin a) F) w g γ]
  have hdet_upd : ((1 : Matrix (Fin a) (Fin a) F).updateCol g w).det = w g := by
    have hsum : w = fun k : Fin a => ∑ i : Fin a, (w i) • (1 : Matrix (Fin a) (Fin a) F) k i := by
      funext k
      simp [Matrix.one_apply]
    conv_lhs => rw [hsum]
    rw [Matrix.det_updateCol_sum, Matrix.det_one, smul_eq_mul, mul_one]
  rw [Matrix.det_one, map_one, hdet_upd, mul_one]
  obtain ⟨m, rfl⟩ : ∃ m, a = m + 1 := Nat.exists_eq_succ_of_ne_zero (by omega)
  simp only [Nat.add_sub_cancel, pow_succ]
  ring

/-- Unified invertibility criterion for `γ • R_K + (w e_gᵀ)_K` covering both the nonsingular
`R` regime (`γ ∉ F`) and the rank-`(a - 1)` restoration regime (`det R = 0`, `det R^(g ← w) ≠ 0`,
`γ ≠ 0`). -/
lemma isUnit_det_smul_add_colOuterBasis
    {a : ℕ} {F K : Type*} [Field F] [Field K] [Algebra F K]
    (ha : 1 ≤ a) (R : Matrix (Fin a) (Fin a) F) (w : Fin a → F) (g : Fin a) (γ : K)
    (hreg :
      (IsUnit R.det ∧ γ ∉ Set.range (algebraMap F K)) ∨
      (R.det = 0 ∧ IsUnit (R.updateCol g w).det ∧ γ ≠ 0)) :
    IsUnit (γ • R.map (algebraMap F K) + (colOuterBasis w g).map (algebraMap F K)).det := by
  rw [isUnit_iff_ne_zero, prove_det_smul_add_colOuterBasis ha R w g γ]
  obtain ⟨m, rfl⟩ : ∃ m, a = m + 1 := Nat.exists_eq_succ_of_ne_zero (by omega)
  simp only [Nat.add_sub_cancel, pow_succ]
  have hfactor :
      γ ^ m * γ * algebraMap F K R.det + γ ^ m * algebraMap F K (R.updateCol g w).det =
        γ ^ m * (γ * algebraMap F K R.det + algebraMap F K (R.updateCol g w).det) := by
    ring
  rw [hfactor]
  rcases hreg with ⟨hR, hγ⟩ | ⟨hR0, hupd, hγ0⟩
  · have hγ0 : γ ≠ 0 := by
      intro h0
      apply hγ
      exact ⟨0, by simp [h0]⟩
    refine mul_ne_zero (pow_ne_zero m hγ0) ?_
    intro hlin
    apply hγ
    have hR_ne : R.det ≠ 0 := IsUnit.ne_zero hR
    have hR_K_ne : algebraMap F K R.det ≠ 0 := by
      simpa using (RingHom.injective (algebraMap F K)).ne hR_ne
    refine ⟨-(R.updateCol g w).det / R.det, ?_⟩
    rw [map_div₀, map_neg]
    have hγ_eq : γ = -algebraMap F K (R.updateCol g w).det / algebraMap F K R.det := by
      rw [eq_div_iff hR_K_ne]
      exact eq_neg_of_add_eq_zero_left hlin
    exact hγ_eq.symm
  · refine mul_ne_zero (pow_ne_zero m hγ0) ?_
    rw [hR0, map_zero, mul_zero, zero_add]
    have hupd_ne : (R.updateCol g w).det ≠ 0 := IsUnit.ne_zero hupd
    simpa using (RingHom.injective (algebraMap F K)).ne hupd_ne

/-- Difference of two transposed-parity codewords has zero transposed-parity syndrome. -/
lemma transposedParitySyndrome_sub_eq_zero
    {r n a : ℕ} {F K : Type*} [CommRing F] [CommRing K] [Algebra F K]
    (V : Matrix (Fin r) (Fin n) F) (U : Matrix (Fin a) (Fin n) F)
    (P : Matrix (Fin r) (Fin a) F) (γ : K)
    {X₁ X₂ : Matrix (Fin n) (Fin a) K}
    (hX₁ : IsTransposedParityCodeword V U P γ X₁)
    (hX₂ : IsTransposedParityCodeword V U P γ X₂) :
    transposedParitySyndrome V U P γ (X₁ - X₂) = 0 := by
  unfold IsTransposedParityCodeword transposedParitySyndrome at *
  rw [Matrix.mul_sub, Matrix.mul_sub, Matrix.transpose_sub, Matrix.mul_sub, smul_sub]
  calc
    V.map (algebraMap F K) * X₁ - V.map (algebraMap F K) * X₂ +
        (γ • (P.map (algebraMap F K) * (U.map (algebraMap F K) * X₁).transpose) -
          γ • (P.map (algebraMap F K) * (U.map (algebraMap F K) * X₂).transpose))
      = (V.map (algebraMap F K) * X₁ +
          γ • (P.map (algebraMap F K) * (U.map (algebraMap F K) * X₁).transpose)) -
        (V.map (algebraMap F K) * X₂ +
          γ • (P.map (algebraMap F K) * (U.map (algebraMap F K) * X₂).transpose)) := by
          abel
    _ = 0 - 0 := by rw [hX₁, hX₂]
    _ = 0 := sub_self 0

/-- Left-multiplying `transposedParitySyndrome V U P γ D = 0` by `A_K` yields
`(A * V)_K * D + γ • ((A * P)_K * (U_K * D)ᵀ) = 0`. -/
lemma projected_syndrome_eq_zero
    {m r n a : ℕ} {F K : Type*} [CommRing F] [CommRing K] [Algebra F K]
    (A : Matrix (Fin m) (Fin r) F)
    (V : Matrix (Fin r) (Fin n) F) (U : Matrix (Fin a) (Fin n) F)
    (P : Matrix (Fin r) (Fin a) F) (γ : K)
    (D : Matrix (Fin n) (Fin a) K)
    (hD : transposedParitySyndrome V U P γ D = 0) :
    (A * V).map (algebraMap F K) * D +
      γ • ((A * P).map (algebraMap F K) * (U.map (algebraMap F K) * D).transpose) = 0 := by
  have hmul : A.map (algebraMap F K) * transposedParitySyndrome V U P γ D = 0 := by
    rw [hD, Matrix.mul_zero]
  unfold transposedParitySyndrome at hmul
  rw [Matrix.mul_add, ← Matrix.mul_assoc, Matrix.mul_smul, ← Matrix.mul_assoc] at hmul
  have hAV : A.map (algebraMap F K) * V.map (algebraMap F K) = (A * V).map (algebraMap F K) := by
    simp [← Matrix.map_mul]
  have hAP : A.map (algebraMap F K) * P.map (algebraMap F K) = (A * P).map (algebraMap F K) := by
    simp [← Matrix.map_mul]
  rwa [hAV, hAP] at hmul

/-- Proof of `flat_single_node_repair_unique`. -/
theorem prove_flat_single_node_repair_unique
    {r n a : ℕ} {F K : Type*} [Field F] [Field K] [Algebra F K]
    (ha : 1 ≤ a)
    (V : Matrix (Fin r) (Fin n) F) (grp : Fin n → Fin a)
    (P : Matrix (Fin r) (Fin a) F) (γ : K)
    (hγ : γ ∉ Set.range (algebraMap F K))
    (f : Fin n) (S_omit : Finset (Fin n))
    (_hf_omit : f ∉ S_omit)
    (_hforeign_omit : ∀ i ∈ S_omit, grp i ≠ grp f)
    (A : Matrix (Fin a) (Fin r) F)
    (hA_omit : ∀ i ∈ S_omit, ∀ p : Fin a, (A * V) p i = 0)
    (hAP : IsUnit (A * P).det)
    (X₁ X₂ : Matrix (Fin n) (Fin a) K)
    (hX₁ : IsTransposedParityCodeword V (groupIncidenceMatrix F grp) P γ X₁)
    (hX₂ : IsTransposedParityCodeword V (groupIncidenceMatrix F grp) P γ X₂)
    (hsame : ∀ i : Fin n, i ≠ f → grp i = grp f → X₁ i = X₂ i)
    (hforeign : ∀ i : Fin n, grp i ≠ grp f → i ∉ S_omit → X₁ i (grp f) = X₂ i (grp f)) :
    X₁ f = X₂ f := by
  let U := groupIncidenceMatrix F grp
  let D := X₁ - X₂
  let g := grp f
  have hD_same : ∀ i : Fin n, i ≠ f → grp i = g → ∀ q : Fin a, D i q = 0 := by
    intro i hif hgi q
    have hrow := hsame i hif hgi
    simp [D, hrow]
  have hproj := projected_syndrome_eq_zero A V U P γ D
    (transposedParitySyndrome_sub_eq_zero V U P γ hX₁ hX₂)
  have hUD : ∀ q : Fin a, (U.map (algebraMap F K) * D).transpose q g = D f q := by
    intro q
    rw [Matrix.transpose_apply, Matrix.mul_apply]
    rw [Finset.sum_eq_single f]
    · simp [U, groupIncidenceMatrix, g]
    · intro i _ hif
      by_cases hgi : grp i = g
      · rw [hD_same i hif hgi q, mul_zero]
      · simp [U, groupIncidenceMatrix, g, hgi]
    · intro hf; exact absurd (Finset.mem_univ f) hf
  have hAVD : ∀ p : Fin a, ((A * V).map (algebraMap F K) * D) p g =
      algebraMap F K ((A * V) p f) * D f g := by
    intro p
    rw [Matrix.mul_apply, Finset.sum_eq_single f]
    · simp [g]
    · intro i _ hif
      by_cases hgi : grp i = g
      · rw [hD_same i hif hgi g, mul_zero]
      · by_cases hi_omit : i ∈ S_omit
        · simp [hA_omit i hi_omit p]
        · have hfg := hforeign i hgi hi_omit
          have hDig : D i g = 0 := by simp [D, g, hfg]
          rw [hDig, mul_zero]
    · intro hf; exact absurd (Finset.mem_univ f) hf
  let M_rec : Matrix (Fin a) (Fin a) K :=
    γ • (A * P).map (algebraMap F K) +
      (colOuterBasis (fun p => (A * V) p f) g).map (algebraMap F K)
  have hmulVec : M_rec.mulVec (D f) = 0 := by
    ext p
    have hp := congr_fun (congr_fun hproj p) g
    simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.zero_apply] at hp
    rw [hAVD p] at hp
    have hsecond :
        ((A * P).map (algebraMap F K) * (U.map (algebraMap F K) * D).transpose) p g =
          ∑ q : Fin a, algebraMap F K ((A * P) p q) * D f q := by
      rw [Matrix.mul_apply]
      refine Finset.sum_congr rfl fun q _ => ?_
      rw [hUD q, Matrix.map_apply]
    rw [hsecond] at hp
    simp only [M_rec, Matrix.mulVec, dotProduct, Matrix.add_apply, Matrix.smul_apply,
      Matrix.map_apply, colOuterBasis, Matrix.of_apply, smul_eq_mul, add_mul, Pi.zero_apply]
    rw [Finset.sum_add_distrib]
    have hleft :
        (∑ q : Fin a, γ * algebraMap F K ((A * P) p q) * D f q) =
          γ * ∑ q : Fin a, algebraMap F K ((A * P) p q) * D f q := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun q _ => by ring
    have hright :
        (∑ q : Fin a, (algebraMap F K (if q = g then (A * V) p f else 0)) * D f q) =
          algebraMap F K ((A * V) p f) * D f g := by
      rw [Finset.sum_eq_single g]
      · simp
      · intro q _ hqg; simp [hqg]
      · intro hg; exact absurd (Finset.mem_univ g) hg
    rw [hleft, hright, add_comm]
    exact hp
  have hunit : IsUnit M_rec.det :=
    isUnit_det_smul_add_colOuterBasis ha (A * P) (fun p => (A * V) p f) g γ (Or.inl ⟨hAP, hγ⟩)
  have hDf : D f = 0 := eq_zero_of_isUnit_det_mulVec M_rec hunit (D f) hmulVec
  ext q
  have hq := congr_fun hDf q
  simpa [D, sub_eq_zero] using hq

/-- Proof of `flatRepairVolume_eq_formula`. -/
theorem prove_flatRepairVolume_eq_formula
    {n r a M : ℕ} (_ha : 1 ≤ a) (_har : a ≤ r) (_hMn : M + (r - a) ≤ n)
    (grp : Fin n → Fin a) (S_omit : Finset (Fin n)) (f : Fin n)
    (hM : (Finset.univ.filter fun i : Fin n => grp i = grp f).card = M)
    (hforeign_omit : ∀ i ∈ S_omit, grp i ≠ grp f)
    (hcard_omit : S_omit.card = r - a) :
    flatRepairVolume grp S_omit f =
      ((M : ℚ) - 1) + ((n - (M + (r - a)) : ℕ) : ℚ) / (a : ℚ) := by
  let G_same : Finset (Fin n) := Finset.univ.filter fun i : Fin n => grp i = grp f
  have hf_mem : f ∈ G_same := by simp [G_same]
  have hM_pos : 1 ≤ M := by
    rw [← hM]
    exact Finset.card_pos.mpr ⟨f, hf_mem⟩
  let E_all : Finset (Fin n) := Finset.univ.erase f
  let S_same : Finset (Fin n) := E_all.filter fun i : Fin n => grp i = grp f
  let S_for : Finset (Fin n) := E_all.filter fun i : Fin n => ¬(grp i = grp f)
  have hsame_eq : S_same = G_same.erase f := by
    ext i; simp [S_same, E_all, G_same, and_comm]
  have hcard_same : S_same.card = M - 1 := by
    rw [hsame_eq, Finset.card_erase_of_mem hf_mem, hM]
  have hcard_E : E_all.card = n - 1 := by
    simp [E_all, Finset.card_erase_of_mem (Finset.mem_univ f)]
  have hpart_E : S_same.card + S_for.card = E_all.card :=
    Finset.card_filter_add_card_filter_not (fun i : Fin n => grp i = grp f)
  have hcard_for : S_for.card = n - M := by
    omega
  have hsub_omit : S_omit ⊆ S_for := by
    intro i hi
    have hne : grp i ≠ grp f := hforeign_omit i hi
    have hif : i ≠ f := fun h => hne (by rw [h])
    simp [S_for, E_all, hif, hne]
  let S_part : Finset (Fin n) := S_for.filter fun i : Fin n => i ∉ S_omit
  have hpart_eq : S_part = S_for \ S_omit := by
    ext i; simp [S_part, Finset.mem_sdiff]
  have hcard_part : S_part.card = n - (M + (r - a)) := by
    rw [hpart_eq, Finset.card_sdiff, Finset.inter_eq_left.mpr hsub_omit, hcard_for, hcard_omit]
    omega
  unfold flatRepairVolume
  change (∑ i ∈ E_all,
    if grp i = grp f then (1 : ℚ) else if i ∉ S_omit then (1 : ℚ) / (a : ℚ) else 0) = _
  rw [← Finset.sum_filter_add_sum_filter_not E_all (fun i : Fin n => grp i = grp f)]
  have hsum1 :
      (∑ i ∈ S_same,
        if grp i = grp f then (1 : ℚ) else if i ∉ S_omit then (1 : ℚ) / (a : ℚ) else 0) =
        (M : ℚ) - 1 := by
    have h1 :
        (∑ i ∈ S_same,
          if grp i = grp f then (1 : ℚ) else if i ∉ S_omit then (1 : ℚ) / (a : ℚ) else 0) =
          ∑ _i ∈ S_same, (1 : ℚ) := by
      refine Finset.sum_congr rfl fun i hi => ?_
      have hgi : grp i = grp f := (Finset.mem_filter.mp hi).2
      simp [hgi]
    rw [h1, Finset.sum_const, nsmul_eq_mul, mul_one, hcard_same, Nat.cast_sub hM_pos, Nat.cast_one]
  have hsum2 :
      (∑ i ∈ S_for,
        if grp i = grp f then (1 : ℚ) else if i ∉ S_omit then (1 : ℚ) / (a : ℚ) else 0) =
        ((n - (M + (r - a)) : ℕ) : ℚ) / (a : ℚ) := by
    have h2 :
        (∑ i ∈ S_for,
          if grp i = grp f then (1 : ℚ) else if i ∉ S_omit then (1 : ℚ) / (a : ℚ) else 0) =
          ∑ i ∈ S_for, if i ∉ S_omit then (1 : ℚ) / (a : ℚ) else 0 := by
      refine Finset.sum_congr rfl fun i hi => ?_
      have hgi : ¬(grp i = grp f) := (Finset.mem_filter.mp hi).2
      simp [hgi]
    rw [h2, ← Finset.sum_filter]
    change (∑ _i ∈ S_part, (1 : ℚ) / (a : ℚ)) = _
    rw [Finset.sum_const, nsmul_eq_mul, hcard_part]
    ring
  change (∑ i ∈ S_same, _) + (∑ i ∈ S_for, _) = _
  rw [hsum1, hsum2]

/-- Proof of `flat_T16_repair_bandwidth`. -/
theorem prove_flat_T16_repair_bandwidth
    (grp : Fin 80 → Fin 16) (f : Fin 80)
    (hM : (Finset.univ.filter fun i : Fin 80 => grp i = grp f).card = 5) :
    flatRepairVolume grp ∅ f = 139 / 16 := by
  rw [prove_flatRepairVolume_eq_formula (n := 80) (r := 16) (a := 16) (M := 5)
    (by decide) (by decide) (by decide) grp ∅ f hM (by simp) (by simp)]
  norm_num

/-- Proof of `flat_T8_repair_bandwidth`. -/
theorem prove_flat_T8_repair_bandwidth
    (grp : Fin 80 → Fin 8) (S_omit : Finset (Fin 80)) (f : Fin 80)
    (hM : (Finset.univ.filter fun i : Fin 80 => grp i = grp f).card = 10)
    (hforeign_omit : ∀ i ∈ S_omit, grp i ≠ grp f)
    (hcard_omit : S_omit.card = 8) :
    flatRepairVolume grp S_omit f = 67 / 4 := by
  rw [prove_flatRepairVolume_eq_formula (n := 80) (r := 16) (a := 8) (M := 10)
    (by decide) (by decide) (by decide) grp S_omit f hM hforeign_omit hcard_omit]
  norm_num

end TransposedParityMds
