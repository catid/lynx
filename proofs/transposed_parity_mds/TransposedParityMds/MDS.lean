module

public import TransposedParityMds.EigenvalueObstruction
public import Mathlib.Data.Fintype.EquivFin

@[expose] public section

/-!
# Transposed-Parity MDS Unique Recovery and Closed-Form Systematic Encoding Proofs
-/

namespace TransposedParityMds

/-! ## Section 1: Unit Column Sums Preservation and Erasure-Submatrix Reduction -/

/-- Product of two matrices with unit column sums has unit column sums. -/
lemma hasUnitColSums_mul {l m n : ℕ} {R : Type*} [CommSemiring R]
    {M₁ : Matrix (Fin l) (Fin m) R} {M₂ : Matrix (Fin m) (Fin n) R}
    (h₁ : HasUnitColSums M₁) (h₂ : HasUnitColSums M₂) :
    HasUnitColSums (M₁ * M₂) := by
  intro j
  simp only [Matrix.mul_apply]
  rw [Finset.sum_comm]
  calc
    (∑ k : Fin m, ∑ i : Fin l, M₁ i k * M₂ k j)
      = ∑ k : Fin m, (∑ i : Fin l, M₁ i k) * M₂ k j := by
          refine Finset.sum_congr rfl fun k _ => (Finset.sum_mul _ _ _).symm
    _ = ∑ k : Fin m, 1 * M₂ k j := by
          refine Finset.sum_congr rfl fun k _ => by rw [h₁ k]
    _ = ∑ k : Fin m, M₂ k j := by simp
    _ = 1 := h₂ j

/-- Selecting columns via `e` preserves unit column sums. -/
lemma hasUnitColSums_submatrix_cols {m n r : ℕ} {R : Type*} [AddCommMonoid R] [One R]
    {M : Matrix (Fin m) (Fin n) R} (hM : HasUnitColSums M) (e : Fin r → Fin n) :
    HasUnitColSums (M.submatrix id e) := by
  intro k
  exact hM (e k)

/-- The nonsingular inverse of a square matrix with unit column sums also has unit column sums. -/
lemma hasUnitColSums_nonsing_inv {r : ℕ} {R : Type*} [CommRing R]
    {M : Matrix (Fin r) (Fin r) R} (hM : HasUnitColSums M) (hunit : IsUnit M.det) :
    HasUnitColSums M⁻¹ := by
  let row1 : Matrix (Fin 1) (Fin r) R := Matrix.of fun _ _ => 1
  have hrowM : row1 * M = row1 := by
    ext i k
    simp only [row1, Matrix.mul_apply, Matrix.of_apply, one_mul]
    exact hM k
  have hrowMinv : row1 * M⁻¹ = row1 := by
    calc
      row1 * M⁻¹ = (row1 * M) * M⁻¹ := by rw [hrowM]
      _ = row1 * (M * M⁻¹) := by rw [Matrix.mul_assoc]
      _ = row1 * (1 : Matrix (Fin r) (Fin r) R) := by rw [Matrix.mul_nonsing_inv M hunit]
      _ = row1 := Matrix.mul_one row1
  intro k
  have hk := congr_fun (congr_fun hrowMinv 0) k
  simpa [row1, Matrix.mul_apply] using hk

/-- Multiplying `M_K * D` when `D` vanishes outside `Set.range e` reduces to the `e`-submatrices. -/
private lemma mul_eq_submatrix_mul_of_support_subset_range
    {m n r a : ℕ} {F K : Type*} [CommSemiring F] [CommSemiring K] [Algebra F K]
    (M : Matrix (Fin m) (Fin n) F) (D : Matrix (Fin n) (Fin a) K)
    (e : Fin r ↪ Fin n)
    (hD_out : ∀ i : Fin n, i ∉ Set.range e → ∀ q : Fin a, D i q = 0) :
    M.map (algebraMap F K) * D =
      (M.submatrix id e).map (algebraMap F K) * D.submatrix e id := by
  ext p q
  simp only [Matrix.mul_apply, Matrix.map_apply, Matrix.submatrix_apply, id_eq]
  symm
  rw [← Finset.sum_image (f := fun i : Fin n => algebraMap F K (M p i) * D i q)
    (fun x _ y _ hxy => e.injective hxy)]
  refine Finset.sum_subset (Finset.subset_univ _) fun i _ hi => ?_
  have hnot_range : i ∉ Set.range e := by
    intro hmem
    rcases hmem with ⟨k, rfl⟩
    exact hi (Finset.mem_image_of_mem e (Finset.mem_univ k))
  rw [hD_out i hnot_range q, mul_zero]

/-- General erasure-set reduction for Transposed-Parity MDS unique recovery: reduces `X₁ = X₂`
across any erasure set `|E| ≤ r` to showing `B_K * Y * B_Kᵀ = (γ ^ 2)⁻¹ • Y → Y = 0` for
unit-column-sum `B : Matrix (Fin a) (Fin a) F`. -/
lemma mds_reduce_to_conj_eq_zero
    {r n a : ℕ} {F K : Type*} [Field F] [Field K] [Algebra F K]
    (V : Matrix (Fin r) (Fin n) F) (U : Matrix (Fin a) (Fin n) F)
    (P : Matrix (Fin r) (Fin a) F) (γ : K)
    (hV : IsMDSMatrix V) (hV_sum : HasUnitColSums V)
    (hU_sum : HasUnitColSums U) (hP_sum : HasUnitColSums P)
    (hγ0 : γ ≠ 0)
    (hobs : ∀ B : Matrix (Fin a) (Fin a) F, HasUnitColSums B →
      ∀ Y : Matrix (Fin a) (Fin a) K,
        B.map (algebraMap F K) * Y * (B.map (algebraMap F K)).transpose = (γ ^ 2)⁻¹ • Y →
        Y = 0)
    (E : Finset (Fin n)) (hE : E.card ≤ r)
    (X₁ X₂ : Matrix (Fin n) (Fin a) K)
    (hX₁ : IsTransposedParityCodeword V U P γ X₁)
    (hX₂ : IsTransposedParityCodeword V U P γ X₂)
    (hagree : ∀ i ∉ E, X₁ i = X₂ i) :
    X₁ = X₂ := by
  let D := X₁ - X₂
  have hD_synd : transposedParitySyndrome V U P γ D = 0 :=
    transposedParitySyndrome_sub_eq_zero V U P γ hX₁ hX₂
  have hD_outE : ∀ i ∉ E, ∀ q : Fin a, D i q = 0 := by
    intro i hi q
    simp [D, hagree i hi]
  have hr_le : r ≤ Fintype.card (Fin n) := by
    simpa using hV.1
  obtain ⟨E', hEE', hE'_card⟩ := Finset.exists_superset_card_eq hE hr_le
  let equivE : Fin r ≃ ↥E' := (Finset.equivFinOfCardEq hE'_card).symm
  let e : Fin r ↪ Fin n := equivE.toEmbedding.trans (Function.Embedding.subtype _)
  have hD_out : ∀ i : Fin n, i ∉ Set.range e → ∀ q : Fin a, D i q = 0 := by
    intro i hi q
    have hiE' : i ∉ E' := by
      intro hmem
      apply hi
      refine ⟨equivE.symm ⟨i, hmem⟩, ?_⟩
      simp [e]
    exact hD_outE i (fun hmemE => hiE' (hEE' hmemE)) q
  let V_E : Matrix (Fin r) (Fin r) F := V.submatrix id e
  let U_E : Matrix (Fin a) (Fin r) F := U.submatrix id e
  let D_E : Matrix (Fin r) (Fin a) K := D.submatrix e id
  have hVD : V.map (algebraMap F K) * D = V_E.map (algebraMap F K) * D_E :=
    mul_eq_submatrix_mul_of_support_subset_range V D e hD_out
  have hUD : U.map (algebraMap F K) * D = U_E.map (algebraMap F K) * D_E :=
    mul_eq_submatrix_mul_of_support_subset_range U D e hD_out
  set Y : Matrix (Fin a) (Fin a) K := U_E.map (algebraMap F K) * D_E with hY_def
  unfold transposedParitySyndrome at hD_synd
  rw [hVD, hUD] at hD_synd
  change V_E.map (algebraMap F K) * D_E + γ • (P.map (algebraMap F K) * Y.transpose) = 0 at hD_synd
  have hVE_unit : IsUnit V_E.det := hV.2 e
  have hVE_inv_mul : V_E⁻¹ * V_E = 1 := Matrix.nonsing_inv_mul V_E hVE_unit
  have hVE_inv_K_mul : (V_E⁻¹).map (algebraMap F K) * V_E.map (algebraMap F K) = 1 := by
    rw [← Matrix.map_mul, hVE_inv_mul]
    ext i j
    by_cases hij : i = j
    · subst hij; simp
    · simp [Matrix.one_apply_ne hij]
  have hDE_eq :
      D_E = -(γ • (((V_E⁻¹ * P).map (algebraMap F K)) * Y.transpose)) := by
    have hmul := congr_arg (fun M => (V_E⁻¹).map (algebraMap F K) * M) hD_synd
    simp only [Matrix.mul_zero, Matrix.mul_add, ← Matrix.mul_assoc, hVE_inv_K_mul, Matrix.one_mul,
      Matrix.mul_smul, ← Matrix.map_mul] at hmul
    exact eq_neg_of_add_eq_zero_left hmul
  let B : Matrix (Fin a) (Fin a) F := U_E * V_E⁻¹ * P
  have hB_sum : HasUnitColSums B := by
    have hUE_sum : HasUnitColSums U_E := hasUnitColSums_submatrix_cols hU_sum e
    have hVE_sum : HasUnitColSums V_E := hasUnitColSums_submatrix_cols hV_sum e
    have hVE_inv_sum : HasUnitColSums V_E⁻¹ := hasUnitColSums_nonsing_inv hVE_sum hVE_unit
    exact hasUnitColSums_mul (hasUnitColSums_mul hUE_sum hVE_inv_sum) hP_sum
  have hY_eq : Y = -(γ • (B.map (algebraMap F K) * Y.transpose)) := by
    calc
      Y = U_E.map (algebraMap F K) * D_E := hY_def
      _ = U_E.map (algebraMap F K) *
            (-(γ • (((V_E⁻¹ * P).map (algebraMap F K)) * Y.transpose))) := by rw [hDE_eq]
      _ = -(γ • (B.map (algebraMap F K) * Y.transpose)) := by
            rw [Matrix.mul_neg, Matrix.mul_smul, ← Matrix.mul_assoc, ← Matrix.map_mul,
              ← Matrix.mul_assoc]
  have hconj :
      B.map (algebraMap F K) * Y * (B.map (algebraMap F K)).transpose = (γ ^ 2)⁻¹ • Y := by
    generalize Y = Z at hY_eq ⊢
    have hZT_eq : Z.transpose = -(γ • (Z * (B.map (algebraMap F K)).transpose)) := by
      have htr := congr_arg Matrix.transpose hY_eq
      rwa [Matrix.transpose_neg, Matrix.transpose_smul, Matrix.transpose_mul,
        Matrix.transpose_transpose] at htr
    have hZ_sq : Z = (γ ^ 2) • (B.map (algebraMap F K) * Z * (B.map (algebraMap F K)).transpose) := by
      conv_lhs => rw [hY_eq]
      rw [hZT_eq, Matrix.mul_neg, smul_neg, neg_neg, Matrix.mul_smul, smul_smul, ← sq,
        Matrix.mul_assoc]
    have hγ2_ne : γ ^ 2 ≠ 0 := pow_ne_zero 2 hγ0
    have hsmul := congr_arg (fun M => (γ ^ 2)⁻¹ • M) hZ_sq
    simp only [smul_smul, inv_mul_cancel₀ hγ2_ne, one_smul] at hsmul
    exact hsmul.symm
  have hY0 : Y = 0 := hobs B hB_sum Y hconj
  have hDE0 : D_E = 0 := by
    rw [hDE_eq, hY0, Matrix.transpose_zero, Matrix.mul_zero, smul_zero, neg_zero]
  have hD0 : D = 0 := by
    ext i q
    by_cases hi : i ∈ Set.range e
    · rcases hi with ⟨k, rfl⟩
      simpa [D_E] using congr_fun (congr_fun hDE0 k) q
    · exact hD_out i hi q
  ext i q
  have hiq := congr_fun (congr_fun hD0 i) q
  simpa [D, sub_eq_zero] using hiq

/-! ## Section 2: Proof of Flagship MDS Theorems -/

/-- Proof of `transposed_parity_mds_unique_recovery`. -/
theorem prove_transposed_parity_mds_unique_recovery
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
  have ha_ge2 : 2 ≤ a := by
    rw [ha]
    calc
      2 = 2 ^ 1 := rfl
      _ ≤ 2 ^ k := Nat.pow_le_pow_right (by decide) hk
  have hγ0 : γ ≠ 0 := by
    intro h0
    have hsq0 : γ ^ 2 = 0 := by simp [h0]
    rw [hsq0, minpoly.zero, Polynomial.natDegree_X] at hγ
    omega
  exact mds_reduce_to_conj_eq_zero V U P γ hV hV_sum hU_sum hP_sum hγ0
    (fun B hB_sum Y hconj => eq_zero_of_conj_eq_inv_sq_smul ha hk B hB_sum γ hγ Y hconj)
    E hE X₁ X₂ hX₁ hX₂ hagree

/-- In characteristic `2` over a finite field `F`, Frobenius perfection gives
`(minpoly F (γ ^ 2)).natDegree = (minpoly F γ).natDegree`. -/
lemma minpoly_sq_natDegree_eq_of_charTwo
    {F K : Type*} [Field F] [Finite F] [CharP F 2] [Field K] [Algebra F K]
    (γ : K) :
    (minpoly F (γ ^ 2)).natDegree = (minpoly F γ).natDegree := by
  have : CharP K 2 := charP_of_injective_algebraMap (RingHom.injective (algebraMap F K)) 2
  have : ExpChar F 2 := ExpChar.prime (by decide)
  have : ExpChar K 2 := ExpChar.prime (by decide)
  let frobF : F →+* F := frobenius F 2
  have hfrob_bij : Function.Bijective frobF :=
    Finite.injective_iff_bijective.mp (RingHom.injective frobF)
  let φ : F ≃+* F := RingEquiv.ofBijective frobF hfrob_bij
  have hφ_apply : ∀ c : F, φ c = c ^ 2 := fun c => rfl
  have haeval_map :
      ∀ p : Polynomial F,
        (Polynomial.aeval (γ ^ 2)) (p.map φ.toRingHom) = ((Polynomial.aeval γ) p) ^ 2 := by
    intro p
    induction p using Polynomial.induction_on' with
    | add p q ihp ihq =>
      rw [Polynomial.map_add, map_add, map_add, ihp, ihq]
      exact (RingHom.map_add (frobenius K 2)
        ((Polynomial.aeval γ) p) ((Polynomial.aeval γ) q)).symm
    | monomial m c =>
      rw [Polynomial.map_monomial, Polynomial.aeval_monomial, Polynomial.aeval_monomial,
        show φ.toRingHom c = c ^ 2 from rfl, map_pow, mul_pow, ← pow_mul, mul_comm 2 m, pow_mul]
  have hmap_symm_map : ∀ q : Polynomial F, (q.map φ.symm.toRingHom).map φ.toRingHom = q := by
    intro q
    rw [Polynomial.map_map]
    have hcomp : φ.toRingHom.comp φ.symm.toRingHom = RingHom.id F := by
      ext c; exact φ.apply_symm_apply c
    rw [hcomp, Polynomial.map_id]
  by_cases hint : IsIntegral F γ
  · have hp_monic : (minpoly F γ).Monic := minpoly.monic hint
    let p_sq : Polynomial F := (minpoly F γ).map φ.toRingHom
    have hp_sq_monic : p_sq.Monic := hp_monic.map φ.toRingHom
    have hp_sq_deg : p_sq.natDegree = (minpoly F γ).natDegree :=
      hp_monic.natDegree_map φ.toRingHom
    have hp_sq_eval : (Polynomial.aeval (γ ^ 2)) p_sq = 0 := by
      rw [haeval_map, minpoly.aeval F γ, zero_pow (by decide)]
    have hint_sq : IsIntegral F (γ ^ 2) := ⟨p_sq, hp_sq_monic, hp_sq_eval⟩
    have hle₁ : (minpoly F (γ ^ 2)).natDegree ≤ (minpoly F γ).natDegree := by
      rw [← hp_sq_deg]
      exact Polynomial.natDegree_le_of_dvd (minpoly.dvd F (γ ^ 2) hp_sq_eval) hp_sq_monic.ne_zero
    have hq_monic : (minpoly F (γ ^ 2)).Monic := minpoly.monic hint_sq
    let q_sqrt : Polynomial F := (minpoly F (γ ^ 2)).map φ.symm.toRingHom
    have hq_sqrt_monic : q_sqrt.Monic := hq_monic.map φ.symm.toRingHom
    have hq_sqrt_deg : q_sqrt.natDegree = (minpoly F (γ ^ 2)).natDegree :=
      hq_monic.natDegree_map φ.symm.toRingHom
    have hq_sqrt_eval : (Polynomial.aeval γ) q_sqrt = 0 := by
      have hsq0 : ((Polynomial.aeval γ) q_sqrt) ^ 2 = 0 := by
        rw [← haeval_map q_sqrt, hmap_symm_map, minpoly.aeval F (γ ^ 2)]
      exact eq_zero_of_pow_eq_zero hsq0
    have hle₂ : (minpoly F γ).natDegree ≤ (minpoly F (γ ^ 2)).natDegree := by
      rw [← hq_sqrt_deg]
      exact Polynomial.natDegree_le_of_dvd (minpoly.dvd F γ hq_sqrt_eval) hq_sqrt_monic.ne_zero
    omega
  · have hnot_sq : ¬IsIntegral F (γ ^ 2) := by
      intro hint_sq
      apply hint
      obtain ⟨q, hq_monic, hq_eval⟩ := hint_sq
      refine ⟨q.map φ.symm.toRingHom, hq_monic.map φ.symm.toRingHom, ?_⟩
      have hsq0 : ((Polynomial.aeval γ) (q.map φ.symm.toRingHom)) ^ 2 = 0 := by
        rw [← haeval_map, hmap_symm_map, Polynomial.aeval_def, hq_eval]
      exact eq_zero_of_pow_eq_zero hsq0
    rw [minpoly.eq_zero hint, minpoly.eq_zero hnot_sq]

/-- Proof of `transposed_parity_mds_charTwo`. -/
theorem prove_transposed_parity_mds_charTwo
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
  have hγ_sq : (minpoly F (γ ^ 2)).natDegree = a := by
    rw [minpoly_sq_natDegree_eq_of_charTwo γ, hγ]
  exact prove_transposed_parity_mds_unique_recovery ha hk V U P γ
    hV hV_sum hU_sum hP_sum hγ_sq E hE X₁ X₂ hX₁ hX₂ hagree

/-- Proof of `transposed_parity_mds_quadratic`. -/
theorem prove_transposed_parity_mds_quadratic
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
  have hγ0 : γ ≠ 0 := by
    intro h0
    apply hγ
    exact ⟨0, by simp [h0]⟩
  exact mds_reduce_to_conj_eq_zero V U P γ hV hV_sum hU_sum hP_sum hγ0
    (fun B hB_sum Y hconj => eq_zero_of_conj_eq_inv_sq_smul_fin2 B hB_sum γ hγ Y hconj)
    E hE X₁ X₂ hX₁ hX₂ hagree

/-! ## Section 3: Closed-Form Systematic Encoder Characterization -/

/-- Block multiplication split along `Fin.addCases X_P X_D`. -/
private lemma mul_addCases_eq
    {m r d a : ℕ} {F K : Type*} [CommSemiring F] [CommSemiring K] [Algebra F K]
    (M : Matrix (Fin m) (Fin (r + d)) F)
    (X_P : Matrix (Fin r) (Fin a) K) (X_D : Matrix (Fin d) (Fin a) K) :
    M.map (algebraMap F K) * Matrix.of (Fin.addCases X_P X_D) =
      (M.submatrix id (Fin.castAdd d)).map (algebraMap F K) * X_P +
        (M.submatrix id (Fin.natAdd r)).map (algebraMap F K) * X_D := by
  ext p q
  simp only [Matrix.mul_apply, Matrix.map_apply, Matrix.of_apply, Matrix.add_apply,
    Matrix.submatrix_apply, id_eq, Fin.sum_univ_add]
  congr 1
  · refine Finset.sum_congr rfl fun i _ => ?_
    have hl : Fin.addCases (motive := fun _ => Fin a → K) X_P X_D (Fin.castAdd d i) q = X_P i q :=
      congr_fun (@Fin.addCases_left r d (fun _ => Fin a → K) X_P X_D i) q
    rw [hl]
  · refine Finset.sum_congr rfl fun i _ => ?_
    have hr : Fin.addCases (motive := fun _ => Fin a → K) X_P X_D (Fin.natAdd r i) q = X_D i q :=
      congr_fun (@Fin.addCases_right r d (fun _ => Fin a → K) X_P X_D i) q
    rw [hr]

/-- Proof of `systematic_codeword_iff`. -/
theorem prove_systematic_codeword_iff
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
  let V_D := V.submatrix id (Fin.natAdd r)
  let U_P := U.submatrix id (Fin.castAdd d)
  let U_D := U.submatrix id (Fin.natAdd r)
  let C' : Matrix (Fin r) (Fin a) K := -(V_D.map (algebraMap F K) * X_D)
  let Y₀ : Matrix (Fin a) (Fin a) K :=
    U_D.map (algebraMap F K) * X_D + U_P.map (algebraMap F K) * C'
  let Y : Matrix (Fin a) (Fin a) K := (1 - γ ^ 2)⁻¹ • (Y₀ - γ • Y₀.transpose)
  have h1_map_r : (1 : Matrix (Fin r) (Fin r) F).map (algebraMap F K) = 1 := by
    ext i j
    by_cases hij : i = j
    · subst hij; simp
    · simp [Matrix.one_apply_ne hij]
  have h1_map_a : (1 : Matrix (Fin a) (Fin a) F).map (algebraMap F K) = 1 := by
    ext i j
    by_cases hij : i = j
    · subst hij; simp
    · simp [Matrix.one_apply_ne hij]
  have hUP_K : U_P.map (algebraMap F K) * P.map (algebraMap F K) = 1 := by
    rw [← Matrix.map_mul, hUP, h1_map_a]
  have hVX :
      V.map (algebraMap F K) * Matrix.of (Fin.addCases X_P X_D) = X_P - C' := by
    rw [mul_addCases_eq, hVP, h1_map_r, Matrix.one_mul]
    simp [C', V_D, sub_neg_eq_add]
  have hUX :
      U.map (algebraMap F K) * Matrix.of (Fin.addCases X_P X_D) =
        U_P.map (algebraMap F K) * X_P + U_D.map (algebraMap F K) * X_D :=
    mul_addCases_eq U X_P X_D
  unfold IsTransposedParityCodeword transposedParitySyndrome systematicEncode
  rw [hVX, hUX]
  change (X_P - C' +
      γ • (P.map (algebraMap F K) *
        (U_P.map (algebraMap F K) * X_P + U_D.map (algebraMap F K) * X_D).transpose) = 0) ↔
    X_P = C' - γ • (P.map (algebraMap F K) * Y.transpose)
  constructor
  · intro hsynd
    let W : Matrix (Fin a) (Fin a) K :=
      U_P.map (algebraMap F K) * X_P + U_D.map (algebraMap F K) * X_D
    have hXP : X_P = C' - γ • (P.map (algebraMap F K) * W.transpose) := by
      have h1 : X_P - C' = -(γ • (P.map (algebraMap F K) * W.transpose)) :=
        eq_neg_of_add_eq_zero_left hsynd
      ext i j
      have hij := congr_fun (congr_fun h1 i) j
      simp only [Matrix.sub_apply, Matrix.neg_apply] at hij ⊢
      exact eq_sub_of_add_eq (by
        calc
          X_P i j + (γ • (P.map (algebraMap F K) * W.transpose)) i j
            = (X_P i j - C' i j) + (γ • (P.map (algebraMap F K) * W.transpose)) i j + C' i j := by
                ring
          _ = 0 + C' i j := by rw [hij]; ring
          _ = C' i j := zero_add _)
    have hW_eq : W = Y₀ - γ • W.transpose := by
      change U_P.map (algebraMap F K) * X_P + U_D.map (algebraMap F K) * X_D = _
      rw [hXP, Matrix.mul_sub, Matrix.mul_smul, ← Matrix.mul_assoc, hUP_K, Matrix.one_mul]
      ext i j
      simp only [Y₀, Matrix.add_apply, Matrix.sub_apply]
      ring
    have hWY : W = Y := by
      ext i j
      have hij := congr_fun (congr_fun hW_eq i) j
      have hji := congr_fun (congr_fun hW_eq j) i
      simp only [Matrix.sub_apply, Matrix.smul_apply, Matrix.transpose_apply, smul_eq_mul] at hij hji
      have hlin : (1 - γ ^ 2) * W i j = Y₀ i j - γ * Y₀ j i := by
        calc
          (1 - γ ^ 2) * W i j
            = W i j - γ ^ 2 * W i j := by ring
          _ = (Y₀ i j - γ * W j i) - γ ^ 2 * W i j := by rw [hij]
          _ = (Y₀ i j - γ * (Y₀ j i - γ * W i j)) - γ ^ 2 * W i j := by rw [hji]
          _ = Y₀ i j - γ * Y₀ j i := by ring
      simp only [Y, Matrix.smul_apply, Matrix.sub_apply, Matrix.transpose_apply, smul_eq_mul]
      rw [← hlin, inv_mul_cancel_left₀ hγ]
    rwa [hWY] at hXP
  · intro hXP
    have hY_fixed : Y₀ - γ • Y.transpose = Y := by
      ext i j
      simp only [Y, Matrix.sub_apply, Matrix.smul_apply, Matrix.transpose_apply, smul_eq_mul]
      field_simp [hγ]
      ring
    have hW_Y : U_P.map (algebraMap F K) * X_P + U_D.map (algebraMap F K) * X_D = Y := by
      rw [hXP, Matrix.mul_sub, Matrix.mul_smul, ← Matrix.mul_assoc, hUP_K, Matrix.one_mul]
      have hcomm :
          U_P.map (algebraMap F K) * C' - γ • Y.transpose + U_D.map (algebraMap F K) * X_D =
            Y₀ - γ • Y.transpose := by
        ext i j
        simp only [Y₀, Matrix.add_apply, Matrix.sub_apply]
        ring
      rw [hcomm, hY_fixed]
    rw [hW_Y, hXP]
    ext i j
    simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.zero_apply]
    ring

end TransposedParityMds
