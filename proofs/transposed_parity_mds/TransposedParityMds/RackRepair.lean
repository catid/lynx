module

public import TransposedParityMds.FlatRepair
public import Mathlib.Tactic.FinCases

@[expose] public section

/-!
# Rack-Aware Cut-Set-Optimal Repair, Straggler Omission, and Error-Tag Localization Proofs
-/

namespace TransposedParityMds

/-- Proof of `rack_single_node_repair_unique`. -/
theorem prove_rack_single_node_repair_unique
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
  have ha : 1 ≤ 2 * m := by omega
  let U := groupIncidenceMatrix F grp
  let D := X₁ - X₂
  let g := grp f
  let w_f : Fin (2 * m) → F := fun p => q_weight f * rackCheckVec (lam_rack g) (x f) p
  have hD_local : ∀ i : Fin n, i ≠ f → grp i = g → ∀ q : Fin (2 * m), D i q = 0 := by
    intro i hif hgi q
    have hrow := hlocal i hif hgi
    simp [D, hrow]
  have hproj := projected_syndrome_eq_zero A_Q V U P γ D
    (transposedParitySyndrome_sub_eq_zero V U P γ hX₁ hX₂)
  have hUD : ∀ q : Fin (2 * m), (U.map (algebraMap F K) * D).transpose q g = D f q := by
    intro q
    rw [Matrix.transpose_apply, Matrix.mul_apply, Finset.sum_eq_single f]
    · simp [U, groupIncidenceMatrix, g]
    · intro i _ hif
      by_cases hgi : grp i = g
      · rw [hD_local i hif hgi q, mul_zero]
      · simp [U, groupIncidenceMatrix, g, hgi]
    · intro hf; exact absurd (Finset.mem_univ f) hf
  have hmoment_diff_zero :
      ∀ (h : Fin (2 * m)), h ≠ g → ∀ j : Fin m,
        (∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
          algebraMap F K (q_weight i * (x i) ^ j.val) * D i g) = 0 := by
    intro h hne j
    have hrem := sub_eq_zero.mpr (hremote h hne j)
    unfold rackRemoteMoment at hrem
    rw [← Finset.sum_sub_distrib] at hrem
    have hrem' :
        (∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h ∧ q_weight i ≠ 0),
          algebraMap F K (q_weight i * (x i) ^ j.val) * D i g) = 0 := by
      rw [← hrem]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp [D, g, mul_sub]
    rw [← hrem']
    symm
    refine Finset.sum_subset (fun i hi => ?_) (fun i hi hni => ?_)
    · simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi ⊢
      exact hi.1
    · simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hi hni
      have hq0 : q_weight i = 0 := by
        by_contra hne0
        exact hni ⟨hi, hne0⟩
      simp [hq0]
  have hfiber_zero :
      ∀ (h : Fin (2 * m)), h ≠ g → ∀ p : Fin (2 * m),
        (∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
          algebraMap F K ((A_Q * V) p i) * D i g) = 0 := by
    intro h hne p
    by_cases hp : p.val < m
    · let j : Fin m := ⟨p.val, hp⟩
      have hcongr :
          (∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
            algebraMap F K ((A_Q * V) p i) * D i g) =
          ∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
            algebraMap F K (q_weight i * (x i) ^ j.val) * D i g := by
        refine Finset.sum_congr rfl fun i hi => ?_
        have hgi : grp i = h := (Finset.mem_filter.mp hi).2
        rw [hAQ p i, hgi]
        simp [rackCheckVec, hp, j]
      rw [hcongr, hmoment_diff_zero h hne j]
    · let j : Fin m := ⟨p.val - m, by omega⟩
      have hcongr :
          (∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
            algebraMap F K ((A_Q * V) p i) * D i g) =
          algebraMap F K (lam_rack h) *
            ∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
              algebraMap F K (q_weight i * (x i) ^ j.val) * D i g := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i hi => ?_
        have hgi : grp i = h := (Finset.mem_filter.mp hi).2
        rw [hAQ p i, hgi]
        simp only [rackCheckVec, hp, ↓reduceIte, j, map_mul]
        ring
      rw [hcongr, hmoment_diff_zero h hne j, mul_zero]
  have hAVD : ∀ p : Fin (2 * m), ((A_Q * V).map (algebraMap F K) * D) p g =
      algebraMap F K (w_f p) * D f g := by
    intro p
    rw [Matrix.mul_apply]
    rw [← Finset.sum_fiberwise_of_maps_to (g := grp) (fun i _ => Finset.mem_univ (grp i))]
    rw [Finset.sum_eq_single g]
    · rw [Finset.sum_eq_single f]
      · simp [w_f, g, hAQ p f]
      · intro i hi hif
        have hgi : grp i = g := (Finset.mem_filter.mp hi).2
        rw [hD_local i hif hgi g, mul_zero]
      · intro hf_not
        exfalso
        apply hf_not
        simp [g]
    · intro h _ hne
      simpa using hfiber_zero h hne p
    · intro hg_not; exact absurd (Finset.mem_univ g) hg_not
  let M_rec : Matrix (Fin (2 * m)) (Fin (2 * m)) K :=
    γ • (A_Q * P).map (algebraMap F K) +
      (colOuterBasis w_f g).map (algebraMap F K)
  have hmulVec : M_rec.mulVec (D f) = 0 := by
    ext p
    have hp := congr_fun (congr_fun hproj p) g
    simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.zero_apply] at hp
    rw [hAVD p] at hp
    have hsecond :
        ((A_Q * P).map (algebraMap F K) * (U.map (algebraMap F K) * D).transpose) p g =
          ∑ q : Fin (2 * m), algebraMap F K ((A_Q * P) p q) * D f q := by
      rw [Matrix.mul_apply]
      refine Finset.sum_congr rfl fun q _ => ?_
      rw [hUD q, Matrix.map_apply]
    rw [hsecond] at hp
    simp only [M_rec, Matrix.mulVec, dotProduct, Matrix.add_apply, Matrix.smul_apply,
      Matrix.map_apply, colOuterBasis, Matrix.of_apply, smul_eq_mul, add_mul, Pi.zero_apply]
    rw [Finset.sum_add_distrib]
    have hleft :
        (∑ q : Fin (2 * m), γ * algebraMap F K ((A_Q * P) p q) * D f q) =
          γ * ∑ q : Fin (2 * m), algebraMap F K ((A_Q * P) p q) * D f q := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun q _ => by ring
    have hright :
        (∑ q : Fin (2 * m), (algebraMap F K (if q = g then w_f p else 0)) * D f q) =
          algebraMap F K (w_f p) * D f g := by
      rw [Finset.sum_eq_single g]
      · simp
      · intro q _ hqg; simp [hqg]
      · intro hg; exact absurd (Finset.mem_univ g) hg
    rw [hleft, hright, add_comm]
    exact hp
  have hunit : IsUnit M_rec.det :=
    isUnit_det_smul_add_colOuterBasis ha (A_Q * P) w_f g γ hreg
  have hDf : D f = 0 := eq_zero_of_isUnit_det_mulVec M_rec hunit (D f) hmulVec
  ext q
  have hq := congr_fun hDf q
  simpa [D, sub_eq_zero] using hq

/-- Proof of `rack_T8_cross_rack_bandwidth_achieves_cutset`. -/
theorem prove_rack_T8_cross_rack_bandwidth_achieves_cutset
    (grp : Fin 80 → Fin 8)
    (_hbal : ∀ r : Fin 8, (Finset.univ.filter fun i : Fin 80 => grp i = r).card = 10)
    (f : Fin 80) :
    rackCrossRackVolume 8 4 grp f = 7 / 2 ∧
      rackCutSetLowerBound 7 (64 / 10) = 7 / 2 := by
  constructor
  · unfold rackCrossRackVolume
    rw [Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ (grp f)),
      Finset.card_univ, Fintype.card_fin]
    norm_num
  · unfold rackCutSetLowerBound
    norm_num

/-- Proof of `rackShiftMatrix_nilpotent` (`M ^ 5 = 0 ∧ (M ^ 4) 4 3 = c`). -/
theorem prove_rackShiftMatrix_nilpotent {R : Type*} [CommRing R] (c : R) :
    (rackShiftMatrix c) ^ 5 = 0 ∧ ((rackShiftMatrix c) ^ 4) 4 3 = c := by
  let M := rackShiftMatrix c
  have h2 : M * M =
      Matrix.of fun i j : Fin 8 =>
        if i.val = 0 ∧ j.val = 2 then 1
        else if i.val = 1 ∧ j.val = 3 then 1
        else if i.val = 4 ∧ j.val = 6 then 1
        else if i.val = 5 ∧ j.val = 7 then 1
        else if i.val = 6 ∧ j.val = 3 then c
        else 0 := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [M, Matrix.mul_apply, Fin.sum_univ_eight, rackShiftMatrix]
  have h4_eq : M ^ 4 = (M * M) * (M * M) := by
    simp [pow_succ, pow_zero, Matrix.mul_assoc]
  have h4 : (M * M) * (M * M) =
      Matrix.of fun i j : Fin 8 =>
        if i.val = 4 ∧ j.val = 3 then c else 0 := by
    rw [h2]
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Matrix.mul_apply, Fin.sum_univ_eight]
  constructor
  · have h5 : M ^ 5 = ((M * M) * (M * M)) * M := by
      simp [pow_succ, pow_zero, Matrix.mul_assoc]
    rw [h5, h4]
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [M, Matrix.mul_apply, Fin.sum_univ_eight, rackShiftMatrix]
  · rw [h4_eq, h4]
    rfl

/-- Proof of `rack_error_tag_identity`. -/
theorem prove_rack_error_tag_identity {F : Type*} [Field F]
    (c lam x : F) (hx : x ≠ 0) :
    (x • (1 : Matrix (Fin 8) (Fin 8) F) - rackShiftMatrix c).mulVec
        (rackCheckVec (m := 4) lam x) =
      fun p : Fin 8 =>
        if p.val = 3 then x ^ 4
        else if p.val = 7 then x ^ 4 * (lam - c / x)
        else 0 := by
  funext p
  fin_cases p
  · simp [Matrix.mulVec, dotProduct, Fin.sum_univ_eight, rackShiftMatrix, rackCheckVec]
  · simp [Matrix.mulVec, dotProduct, Fin.sum_univ_eight, rackShiftMatrix, rackCheckVec]; ring
  · simp [Matrix.mulVec, dotProduct, Fin.sum_univ_eight, rackShiftMatrix, rackCheckVec]; ring
  · simp [Matrix.mulVec, dotProduct, Fin.sum_univ_eight, rackShiftMatrix, rackCheckVec]; ring
  · simp [Matrix.mulVec, dotProduct, Fin.sum_univ_eight, rackShiftMatrix, rackCheckVec]; ring
  · simp [Matrix.mulVec, dotProduct, Fin.sum_univ_eight, rackShiftMatrix, rackCheckVec]; ring
  · simp [Matrix.mulVec, dotProduct, Fin.sum_univ_eight, rackShiftMatrix, rackCheckVec]; ring
  · simp [Matrix.mulVec, dotProduct, Fin.sum_univ_eight, rackShiftMatrix, rackCheckVec]
    field_simp [hx]
    ring

/-- Proof of `rack_five_moment_error_localization`. -/
theorem prove_rack_five_moment_error_localization
    {n : ℕ} {F K : Type*} [Field F] [Field K] [Algebra F K]
    (c : F) (grp : Fin n → Fin 8) (x : Fin n → F) (lam_rack : Fin 8 → F)
    (hx : ∀ i : Fin n, x i ≠ 0)
    (htag_inj : Function.Injective (fun i : Fin n => lam_rack (grp i) - c / x i))
    (i₁ i₂ : Fin n) (δ₁ δ₂ : K) (_hδ₁ : δ₁ ≠ 0) (hδ₂ : δ₂ ≠ 0)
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
  have hp3 := congr_fun hsynd ⟨3, by decide⟩
  have hp7 := congr_fun hsynd ⟨7, by decide⟩
  rw [prove_rack_error_tag_identity c (lam_rack (grp i₁)) (x i₁) (hx i₁),
      prove_rack_error_tag_identity c (lam_rack (grp i₂)) (x i₂) (hx i₂)] at hp3 hp7
  have hp3_eq : δ₁ * algebraMap F K (x i₁ ^ 4) = δ₂ * algebraMap F K (x i₂ ^ 4) := by
    simpa using hp3
  have hp7_eq :
      δ₁ * algebraMap F K (x i₁ ^ 4 * (lam_rack (grp i₁) - c / x i₁)) =
      δ₂ * algebraMap F K (x i₂ ^ 4 * (lam_rack (grp i₂) - c / x i₂)) := by
    simpa using hp7
  clear hp3 hp7
  rw [map_mul, map_mul] at hp7_eq
  have hmul7 :
      (δ₁ * algebraMap F K (x i₁ ^ 4)) * algebraMap F K (lam_rack (grp i₁) - c / x i₁) =
      (δ₂ * algebraMap F K (x i₂ ^ 4)) * algebraMap F K (lam_rack (grp i₂) - c / x i₂) := by
    calc
      (δ₁ * algebraMap F K (x i₁ ^ 4)) * algebraMap F K (lam_rack (grp i₁) - c / x i₁)
        = δ₁ * (algebraMap F K (x i₁ ^ 4) * algebraMap F K (lam_rack (grp i₁) - c / x i₁)) := by
            ring
      _ = δ₂ * (algebraMap F K (x i₂ ^ 4) * algebraMap F K (lam_rack (grp i₂) - c / x i₂)) := hp7_eq
      _ = (δ₂ * algebraMap F K (x i₂ ^ 4)) * algebraMap F K (lam_rack (grp i₂) - c / x i₂) := by
            ring
  rw [hp3_eq] at hmul7
  have hx2_ne : algebraMap F K (x i₂ ^ 4) ≠ 0 := by
    simpa using (RingHom.injective (algebraMap F K)).ne (pow_ne_zero 4 (hx i₂))
  have hprod_ne : δ₂ * algebraMap F K (x i₂ ^ 4) ≠ 0 := mul_ne_zero hδ₂ hx2_ne
  have htag_K :
      algebraMap F K (lam_rack (grp i₁) - c / x i₁) =
      algebraMap F K (lam_rack (grp i₂) - c / x i₂) :=
    mul_left_cancel₀ hprod_ne hmul7
  have htag : lam_rack (grp i₁) - c / x i₁ = lam_rack (grp i₂) - c / x i₂ :=
    (RingHom.injective (algebraMap F K)) htag_K
  have hi : i₁ = i₂ := htag_inj htag
  subst hi
  have hδ : δ₁ = δ₂ := mul_right_cancel₀ hx2_ne hp3_eq
  exact ⟨rfl, hδ⟩

/-- Proof of `rack_five_moment_corrupt_repair_unique`. -/
theorem prove_rack_five_moment_corrupt_repair_unique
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
  let U := groupIncidenceMatrix F grp
  let D := X₁ - X₂
  let g := grp f
  let R := A * P
  let M := rackShiftMatrix c
  let a_vec : Fin n → Fin 8 → F := fun i => rackCheckVec (m := 4) (lam_rack (grp i)) (x i)
  let tag : Fin n → F := fun i => lam_rack (grp i) - c / x i
  have hD_local : ∀ i : Fin n, i ≠ f → grp i = g → ∀ q : Fin 8, D i q = 0 := by
    intro i hif hgi q
    simp [D, hlocal i hif hgi]
  have hUD : ∀ q : Fin 8, (U.map (algebraMap F K) * D).transpose q g = D f q := by
    intro q
    rw [Matrix.transpose_apply, Matrix.mul_apply, Finset.sum_eq_single f]
    · simp [U, groupIncidenceMatrix, g]
    · intro i _ hif
      by_cases hgi : grp i = g
      · rw [hD_local i hif hgi q, mul_zero]
      · simp [U, groupIncidenceMatrix, g, hgi]
    · intro hf; exact absurd (Finset.mem_univ f) hf
  have hmom_diff :
      ∀ (h : Fin 8), h ≠ g → ∀ j : Fin 5,
        (∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
          algebraMap F K ((x i) ^ j.val) * D i g) =
        (if grp i₂ = h then algebraMap F K ((x i₂) ^ j.val) * δ₂ else 0) -
        (if grp i₁ = h then algebraMap F K ((x i₁) ^ j.val) * δ₁ else 0) := by
    intro h hne j
    have hj := hobs h hne j
    unfold rackFiveRemoteMoment at hj
    have hsub :
        (∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
          algebraMap F K ((x i) ^ j.val) * X₁ i g) -
        (∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
          algebraMap F K ((x i) ^ j.val) * X₂ i g) =
        (if grp i₂ = h then algebraMap F K ((x i₂) ^ j.val) * δ₂ else 0) -
        (if grp i₁ = h then algebraMap F K ((x i₁) ^ j.val) * δ₁ else 0) := by
      have hj' :
          (∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
            algebraMap F K ((x i) ^ j.val) * X₁ i g) +
          (if grp i₁ = h then algebraMap F K ((x i₁) ^ j.val) * δ₁ else 0) =
          (∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
            algebraMap F K ((x i) ^ j.val) * X₂ i g) +
          (if grp i₂ = h then algebraMap F K ((x i₂) ^ j.val) * δ₂ else 0) := hj
      calc
        (∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
            algebraMap F K ((x i) ^ j.val) * X₁ i g) -
          (∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
            algebraMap F K ((x i) ^ j.val) * X₂ i g)
          = ((∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
              algebraMap F K ((x i) ^ j.val) * X₁ i g) +
             (if grp i₁ = h then algebraMap F K ((x i₁) ^ j.val) * δ₁ else 0)) -
            (∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
              algebraMap F K ((x i) ^ j.val) * X₂ i g) -
            (if grp i₁ = h then algebraMap F K ((x i₁) ^ j.val) * δ₁ else 0) := by ring
        _ = (if grp i₂ = h then algebraMap F K ((x i₂) ^ j.val) * δ₂ else 0) -
            (if grp i₁ = h then algebraMap F K ((x i₁) ^ j.val) * δ₁ else 0) := by
              rw [hj']; ring
    rw [← Finset.sum_sub_distrib] at hsub
    rw [← hsub]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp [D, g, mul_sub]
  have hfiber_unshifted :
      ∀ (h : Fin 8), h ≠ g → ∀ p : Fin 8,
        (∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
          algebraMap F K (a_vec i p) * D i g) =
        (if grp i₂ = h then algebraMap F K (a_vec i₂ p) * δ₂ else 0) -
        (if grp i₁ = h then algebraMap F K (a_vec i₁ p) * δ₁ else 0) := by
    intro h hne p
    by_cases hp : p.val < 4
    · let j : Fin 5 := ⟨p.val, by omega⟩
      have h1 :
          (∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
            algebraMap F K (a_vec i p) * D i g) =
          ∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
            algebraMap F K ((x i) ^ j.val) * D i g := by
        refine Finset.sum_congr rfl fun i _ => ?_
        simp [a_vec, rackCheckVec, hp, j]
      rw [h1, hmom_diff h hne j]
      simp [a_vec, rackCheckVec, hp, j]
    · let j : Fin 5 := ⟨p.val - 4, by omega⟩
      have h1 :
          (∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
            algebraMap F K (a_vec i p) * D i g) =
          algebraMap F K (lam_rack h) *
            ∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
              algebraMap F K ((x i) ^ j.val) * D i g := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i hi => ?_
        have hgi : grp i = h := (Finset.mem_filter.mp hi).2
        simp only [a_vec, rackCheckVec, hp, ↓reduceIte, hgi, j, map_mul]
        ring
      rw [h1, hmom_diff h hne j, mul_sub]
      congr 1
      · by_cases h2 : grp i₂ = h
        · simp only [h2, ↓reduceIte, a_vec, rackCheckVec, hp, j, map_mul]; ring
        · simp [h2]
      · by_cases h1' : grp i₁ = h
        · simp only [h1', ↓reduceIte, a_vec, rackCheckVec, hp, j, map_mul]; ring
        · simp [h1']
  have hfiber_shifted :
      ∀ (h : Fin 8), h ≠ g → ∀ p : Fin 8,
        (∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
          algebraMap F K (x i * a_vec i p) * D i g) =
        (if grp i₂ = h then algebraMap F K (x i₂ * a_vec i₂ p) * δ₂ else 0) -
        (if grp i₁ = h then algebraMap F K (x i₁ * a_vec i₁ p) * δ₁ else 0) := by
    intro h hne p
    by_cases hp : p.val < 4
    · let j : Fin 5 := ⟨p.val + 1, by omega⟩
      have hx_pow : ∀ u : F, u * u ^ p.val = u ^ j.val := fun u => by
        simp only [j, pow_succ']
      have h1 :
          (∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
            algebraMap F K (x i * a_vec i p) * D i g) =
          ∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
            algebraMap F K ((x i) ^ j.val) * D i g := by
        refine Finset.sum_congr rfl fun i _ => ?_
        simp [a_vec, rackCheckVec, hp, hx_pow]
      rw [h1, hmom_diff h hne j]
      simp [a_vec, rackCheckVec, hp, hx_pow]
    · let j : Fin 5 := ⟨(p.val - 4) + 1, by omega⟩
      have hx_pow : ∀ u lam : F, u * (lam * u ^ (p.val - 4)) = lam * u ^ j.val := fun u lam => by
        simp only [j, pow_succ']; ring
      have h1 :
          (∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
            algebraMap F K (x i * a_vec i p) * D i g) =
          algebraMap F K (lam_rack h) *
            ∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
              algebraMap F K ((x i) ^ j.val) * D i g := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i hi => ?_
        have hgi : grp i = h := (Finset.mem_filter.mp hi).2
        simp only [a_vec, rackCheckVec, hp, ↓reduceIte, hgi, hx_pow, map_mul]
        ring
      rw [h1, hmom_diff h hne j, mul_sub]
      congr 1
      · by_cases h2 : grp i₂ = h
        · simp only [h2, ↓reduceIte, a_vec, rackCheckVec, hp, hx_pow, map_mul]; ring
        · simp [h2]
      · by_cases h1' : grp i₁ = h
        · simp only [h1', ↓reduceIte, a_vec, rackCheckVec, hp, hx_pow, map_mul]; ring
        · simp [h1']
  have hsum_remote_ite :
      ∀ (v₁ v₂ : K),
        (∑ h ∈ Finset.univ.erase g,
          ((if grp i₂ = h then v₂ else 0) - (if grp i₁ = h then v₁ else 0))) = v₂ - v₁ := by
    intro v₁ v₂
    rw [Finset.sum_sub_distrib]
    have h2 : (∑ h ∈ Finset.univ.erase g, if grp i₂ = h then v₂ else 0) = v₂ := by
      rw [Finset.sum_eq_single (grp i₂)]
      · simp
      · intro h _ hne; simp [hne.symm]
      · intro hnot; exact absurd (Finset.mem_erase.mpr ⟨hi₂, Finset.mem_univ _⟩) hnot
    have h1 : (∑ h ∈ Finset.univ.erase g, if grp i₁ = h then v₁ else 0) = v₁ := by
      rw [Finset.sum_eq_single (grp i₁)]
      · simp
      · intro h _ hne; simp [hne.symm]
      · intro hnot; exact absurd (Finset.mem_erase.mpr ⟨hi₁, Finset.mem_univ _⟩) hnot
    rw [h2, h1]
  have hprojA := projected_syndrome_eq_zero A V U P γ D
    (transposedParitySyndrome_sub_eq_zero V U P γ hX₁ hX₂)
  have hprojS := projected_syndrome_eq_zero A_shift V U P γ D
    (transposedParitySyndrome_sub_eq_zero V U P γ hX₁ hX₂)
  have hAVD : ∀ p : Fin 8, ((A * V).map (algebraMap F K) * D) p g =
      algebraMap F K (a_vec f p) * D f g +
      algebraMap F K (a_vec i₂ p) * δ₂ -
      algebraMap F K (a_vec i₁ p) * δ₁ := by
    intro p
    rw [Matrix.mul_apply,
      ← Finset.sum_fiberwise_of_maps_to (g := grp) (fun i _ => Finset.mem_univ (grp i)),
      ← Finset.add_sum_erase _ _ (Finset.mem_univ g)]
    have hloc :
        (∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = g),
          (A * V).map (algebraMap F K) p i * D i g) =
        algebraMap F K (a_vec f p) * D f g := by
      rw [Finset.sum_eq_single f]
      · simp [hA p f, a_vec]
      · intro i hi hif
        rw [hD_local i hif (Finset.mem_filter.mp hi).2 g, mul_zero]
      · intro hf_not; exfalso; apply hf_not; simp [g]
    have hrem :
        (∑ h ∈ Finset.univ.erase g,
          ∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
            (A * V).map (algebraMap F K) p i * D i g) =
        algebraMap F K (a_vec i₂ p) * δ₂ - algebraMap F K (a_vec i₁ p) * δ₁ := by
      have hcongr :
          (∑ h ∈ Finset.univ.erase g,
            ∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
              (A * V).map (algebraMap F K) p i * D i g) =
          ∑ h ∈ Finset.univ.erase g,
            ((if grp i₂ = h then algebraMap F K (a_vec i₂ p) * δ₂ else 0) -
             (if grp i₁ = h then algebraMap F K (a_vec i₁ p) * δ₁ else 0)) := by
        refine Finset.sum_congr rfl fun h hh => ?_
        have hne : h ≠ g := (Finset.mem_erase.mp hh).1
        rw [← hfiber_unshifted h hne p]
        refine Finset.sum_congr rfl fun i _ => by simp [hA p i, a_vec]
      rw [hcongr, hsum_remote_ite]
    rw [hloc, hrem]
    ring
  have hASVD : ∀ p : Fin 8, ((A_shift * V).map (algebraMap F K) * D) p g =
      algebraMap F K (x f * a_vec f p) * D f g +
      algebraMap F K (x i₂ * a_vec i₂ p) * δ₂ -
      algebraMap F K (x i₁ * a_vec i₁ p) * δ₁ := by
    intro p
    rw [Matrix.mul_apply,
      ← Finset.sum_fiberwise_of_maps_to (g := grp) (fun i _ => Finset.mem_univ (grp i)),
      ← Finset.add_sum_erase _ _ (Finset.mem_univ g)]
    have hloc :
        (∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = g),
          (A_shift * V).map (algebraMap F K) p i * D i g) =
        algebraMap F K (x f * a_vec f p) * D f g := by
      rw [Finset.sum_eq_single f]
      · simp [hA_shift p f, a_vec]
      · intro i hi hif
        rw [hD_local i hif (Finset.mem_filter.mp hi).2 g, mul_zero]
      · intro hf_not; exfalso; apply hf_not; simp [g]
    have hrem :
        (∑ h ∈ Finset.univ.erase g,
          ∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
            (A_shift * V).map (algebraMap F K) p i * D i g) =
        algebraMap F K (x i₂ * a_vec i₂ p) * δ₂ -
        algebraMap F K (x i₁ * a_vec i₁ p) * δ₁ := by
      have hcongr :
          (∑ h ∈ Finset.univ.erase g,
            ∑ i ∈ Finset.univ.filter (fun i : Fin n => grp i = h),
              (A_shift * V).map (algebraMap F K) p i * D i g) =
          ∑ h ∈ Finset.univ.erase g,
            ((if grp i₂ = h then algebraMap F K (x i₂ * a_vec i₂ p) * δ₂ else 0) -
             (if grp i₁ = h then algebraMap F K (x i₁ * a_vec i₁ p) * δ₁ else 0)) := by
        refine Finset.sum_congr rfl fun h hh => ?_
        have hne : h ≠ g := (Finset.mem_erase.mp hh).1
        rw [← hfiber_shifted h hne p]
        refine Finset.sum_congr rfl fun i _ => by simp [hA_shift p i, a_vec]
      rw [hcongr, hsum_remote_ite]
    rw [hloc, hrem]
    ring
  have heq1 : ∀ p : Fin 8,
      algebraMap F K (a_vec f p) * D f g +
      algebraMap F K (a_vec i₂ p) * δ₂ -
      algebraMap F K (a_vec i₁ p) * δ₁ +
      γ * (R.map (algebraMap F K)).mulVec (D f) p = 0 := by
    intro p
    have hp := congr_fun (congr_fun hprojA p) g
    simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.zero_apply, smul_eq_mul] at hp
    rw [hAVD p] at hp
    have hR : ((A * P).map (algebraMap F K) * (U.map (algebraMap F K) * D).transpose) p g =
        (R.map (algebraMap F K)).mulVec (D f) p := by
      simp only [R, Matrix.mul_apply, Matrix.mulVec, dotProduct]
      refine Finset.sum_congr rfl fun q _ => by rw [hUD q]
    rwa [hR] at hp
  have heq2 : ∀ p : Fin 8,
      algebraMap F K (x f * a_vec f p) * D f g +
      algebraMap F K (x i₂ * a_vec i₂ p) * δ₂ -
      algebraMap F K (x i₁ * a_vec i₁ p) * δ₁ +
      γ * (M.map (algebraMap F K)).mulVec ((R.map (algebraMap F K)).mulVec (D f)) p = 0 := by
    intro p
    have hp := congr_fun (congr_fun hprojS p) g
    simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.zero_apply, smul_eq_mul] at hp
    rw [hASVD p, hshiftP] at hp
    have hMR : ((M * R).map (algebraMap F K) * (U.map (algebraMap F K) * D).transpose) p g =
        (M.map (algebraMap F K)).mulVec ((R.map (algebraMap F K)).mulVec (D f)) p := by
      rw [Matrix.map_mul, Matrix.mul_assoc]
      simp only [Matrix.mul_apply, Matrix.mulVec, dotProduct]
      refine Finset.sum_congr rfl fun q _ => ?_
      congr 1
      refine Finset.sum_congr rfl fun k _ => by rw [hUD k]
    rwa [hMR] at hp
  let T_vec : Fin n → Fin 8 → F := fun i =>
    (x i • (1 : Matrix (Fin 8) (Fin 8) F) - M).mulVec (a_vec i)
  have hT_eq : ∀ p : Fin 8,
      algebraMap F K (T_vec f p) * D f g +
      algebraMap F K (T_vec i₂ p) * δ₂ -
      algebraMap F K (T_vec i₁ p) * δ₁ = 0 := by
    intro p
    have hM_eq1 :
        ∑ q : Fin 8, algebraMap F K (M p q) *
          (algebraMap F K (a_vec f q) * D f g +
           algebraMap F K (a_vec i₂ q) * δ₂ -
           algebraMap F K (a_vec i₁ q) * δ₁ +
           γ * (R.map (algebraMap F K)).mulVec (D f) q) = 0 := by
      refine Finset.sum_eq_zero fun q _ => ?_
      rw [heq1 q, mul_zero]
    have h2p := heq2 p
    have hdiff :
        (algebraMap F K (x f * a_vec f p) * D f g +
         algebraMap F K (x i₂ * a_vec i₂ p) * δ₂ -
         algebraMap F K (x i₁ * a_vec i₁ p) * δ₁ +
         γ * (M.map (algebraMap F K)).mulVec ((R.map (algebraMap F K)).mulVec (D f)) p) -
        (∑ q : Fin 8, algebraMap F K (M p q) *
          (algebraMap F K (a_vec f q) * D f g +
           algebraMap F K (a_vec i₂ q) * δ₂ -
           algebraMap F K (a_vec i₁ q) * δ₁ +
           γ * (R.map (algebraMap F K)).mulVec (D f) q)) = 0 := by
      rw [h2p, hM_eq1, sub_self]
    have hT_expand : ∀ i : Fin n,
        algebraMap F K (T_vec i p) =
          algebraMap F K (x i * a_vec i p) -
          ∑ q : Fin 8, algebraMap F K (M p q) * algebraMap F K (a_vec i q) := by
      intro i
      have h1 : ((x i • (1 : Matrix (Fin 8) (Fin 8) F) - M).mulVec (a_vec i)) p =
          x i * a_vec i p - ∑ q : Fin 8, M p q * a_vec i q := by
        rw [Matrix.sub_mulVec, Pi.sub_apply]
        congr 1
        simp [Matrix.mulVec, dotProduct, Matrix.one_apply]
      change algebraMap F K (((x i • (1 : Matrix (Fin 8) (Fin 8) F) - M).mulVec (a_vec i)) p) = _
      rw [h1, map_sub, map_sum]
      congr 1
      refine Finset.sum_congr rfl fun q _ => map_mul (algebraMap F K) (M p q) (a_vec i q)
    rw [hT_expand f, hT_expand i₂, hT_expand i₁]
    have hM_vec :
        (M.map (algebraMap F K)).mulVec ((R.map (algebraMap F K)).mulVec (D f)) p =
          ∑ q : Fin 8, algebraMap F K (M p q) * (R.map (algebraMap F K)).mulVec (D f) q := by
      simp [Matrix.mulVec, dotProduct]
    rw [hM_vec] at hdiff
    have hsplit_sum :
        (∑ q : Fin 8, algebraMap F K (M p q) *
          (algebraMap F K (a_vec f q) * D f g +
           algebraMap F K (a_vec i₂ q) * δ₂ -
           algebraMap F K (a_vec i₁ q) * δ₁ +
           γ * (R.map (algebraMap F K)).mulVec (D f) q)) =
        (∑ q : Fin 8, algebraMap F K (M p q) * algebraMap F K (a_vec f q)) * D f g +
        (∑ q : Fin 8, algebraMap F K (M p q) * algebraMap F K (a_vec i₂ q)) * δ₂ -
        (∑ q : Fin 8, algebraMap F K (M p q) * algebraMap F K (a_vec i₁ q)) * δ₁ +
        γ * ∑ q : Fin 8, algebraMap F K (M p q) * (R.map (algebraMap F K)).mulVec (D f) q := by
      simp only [Finset.sum_mul, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun q _ => by ring
    rw [hsplit_sum] at hdiff
    linear_combination hdiff
  have hT_coord3 : ∀ i : Fin n, T_vec i ⟨3, by decide⟩ = (x i) ^ 4 := by
    intro i
    have hid := prove_rack_error_tag_identity c (lam_rack (grp i)) (x i) (hx i)
    simpa [T_vec, M, a_vec] using congr_fun hid ⟨3, by decide⟩
  have hT_coord7 : ∀ i : Fin n, T_vec i ⟨7, by decide⟩ = (x i) ^ 4 * tag i := by
    intro i
    have hid := prove_rack_error_tag_identity c (lam_rack (grp i)) (x i) (hx i)
    simpa [T_vec, M, a_vec, tag] using congr_fun hid ⟨7, by decide⟩
  let η' : K := algebraMap F K ((x f) ^ 4) * D f g
  let δ₂' : K := algebraMap F K ((x i₂) ^ 4) * δ₂
  let δ₁' : K := algebraMap F K ((x i₁) ^ 4) * δ₁
  have hc3 : η' + δ₂' - δ₁' = 0 := by
    have h3 := hT_eq ⟨3, by decide⟩
    rwa [hT_coord3 f, hT_coord3 i₂, hT_coord3 i₁] at h3
  have hc7 :
      algebraMap F K (tag f) * η' +
      algebraMap F K (tag i₂) * δ₂' -
      algebraMap F K (tag i₁) * δ₁' = 0 := by
    have h7 := hT_eq ⟨7, by decide⟩
    rw [hT_coord7 f, hT_coord7 i₂, hT_coord7 i₁, map_mul, map_mul, map_mul] at h7
    calc
      algebraMap F K (tag f) * η' + algebraMap F K (tag i₂) * δ₂' -
          algebraMap F K (tag i₁) * δ₁'
        = (algebraMap F K ((x f) ^ 4) * algebraMap F K (tag f)) * D f g +
          (algebraMap F K ((x i₂) ^ 4) * algebraMap F K (tag i₂)) * δ₂ -
          (algebraMap F K ((x i₁) ^ 4) * algebraMap F K (tag i₁)) * δ₁ := by
            simp only [η', δ₂', δ₁']; ring
      _ = 0 := h7
  have hxf4_ne : (x f) ^ 4 ≠ 0 := pow_ne_zero 4 (hx f)
  have hx14_ne : (x i₁) ^ 4 ≠ 0 := pow_ne_zero 4 (hx i₁)
  have hx24_ne : (x i₂) ^ 4 ≠ 0 := pow_ne_zero 4 (hx i₂)
  have hη0 : D f g = 0 := by
    by_contra hη_ne
    have hη'_ne : η' ≠ 0 := by
      refine mul_ne_zero ?_ hη_ne
      simpa using (RingHom.injective (algebraMap F K)).ne hxf4_ne
    by_cases hij : i₁ = i₂
    · subst hij
      have hsub_δ : δ₂' - δ₁' = -η' := by
        calc
          δ₂' - δ₁' = (η' + δ₂' - δ₁') - η' := by ring
          _ = 0 - η' := by rw [hc3]
          _ = -η' := zero_sub _
      have htag_diff : (algebraMap F K (tag f) - algebraMap F K (tag i₁)) * η' = 0 := by
        calc
          (algebraMap F K (tag f) - algebraMap F K (tag i₁)) * η'
            = algebraMap F K (tag f) * η' + algebraMap F K (tag i₁) * (-η') := by ring
          _ = algebraMap F K (tag f) * η' + algebraMap F K (tag i₁) * (δ₂' - δ₁') := by
                rw [← hsub_δ]
          _ = algebraMap F K (tag f) * η' + algebraMap F K (tag i₁) * δ₂' -
              algebraMap F K (tag i₁) * δ₁' := by ring
          _ = 0 := hc7
      have htag_eq_K : algebraMap F K (tag f) = algebraMap F K (tag i₁) :=
        sub_eq_zero.mp ((mul_eq_zero.mp htag_diff).resolve_right hη'_ne)
      have hfi₁ : f = i₁ := htag_inj ((RingHom.injective (algebraMap F K)) htag_eq_K)
      exact hi₁ (by rw [hfi₁])
    · have htag_ne : tag i₁ - tag i₂ ≠ 0 :=
        sub_ne_zero.mpr (fun h => hij (htag_inj h))
      have htag_ne_K : algebraMap F K (tag i₁) - algebraMap F K (tag i₂) ≠ 0 := by
        rw [← map_sub]
        simpa using (RingHom.injective (algebraMap F K)).ne htag_ne
      let β₂ : F := (tag f - tag i₁) / (tag i₁ - tag i₂)
      let β₁ : F := (tag f - tag i₂) / (tag i₁ - tag i₂)
      have hδ₂'_eq : δ₂' = algebraMap F K β₂ * η' := by
        have hcomb :
            (algebraMap F K (tag i₁) - algebraMap F K (tag i₂)) * δ₂' =
              (algebraMap F K (tag f) - algebraMap F K (tag i₁)) * η' := by
          calc
            (algebraMap F K (tag i₁) - algebraMap F K (tag i₂)) * δ₂'
              = algebraMap F K (tag i₁) * (η' + δ₂' - δ₁') -
                (algebraMap F K (tag f) * η' + algebraMap F K (tag i₂) * δ₂' -
                 algebraMap F K (tag i₁) * δ₁') +
                (algebraMap F K (tag f) - algebraMap F K (tag i₁)) * η' := by ring
            _ = (algebraMap F K (tag f) - algebraMap F K (tag i₁)) * η' := by
                  rw [hc3, hc7]; ring
        have hβ₂_map :
            algebraMap F K β₂ =
              (algebraMap F K (tag f) - algebraMap F K (tag i₁)) /
              (algebraMap F K (tag i₁) - algebraMap F K (tag i₂)) := by
          simp [β₂, map_div₀, map_sub]
        rw [hβ₂_map, div_mul_eq_mul_div, eq_div_iff htag_ne_K, mul_comm]
        exact hcomb
      have hδ₁'_eq : δ₁' = algebraMap F K β₁ * η' := by
        have h1 : δ₁' = η' + δ₂' := by
          calc
            δ₁' = (η' + δ₂') - (η' + δ₂' - δ₁') := by ring
            _ = η' + δ₂' := by rw [hc3, sub_zero]
        rw [h1, hδ₂'_eq]
        have hβ : 1 + algebraMap F K β₂ = algebraMap F K β₁ := by
          have hβ_F : 1 + β₂ = β₁ := by
            dsimp [β₁, β₂]
            field_simp [htag_ne]
            ring
          simpa using congr_arg (algebraMap F K) hβ_F
        calc
          η' + algebraMap F K β₂ * η' = (1 + algebraMap F K β₂) * η' := by ring
          _ = algebraMap F K β₁ * η' := by rw [hβ]
      let α₂ : F := β₂ * (x f) ^ 4 / (x i₂) ^ 4
      let α₁ : F := β₁ * (x f) ^ 4 / (x i₁) ^ 4
      have hδ₂_eq : δ₂ = algebraMap F K α₂ * D f g := by
        have hx2_K : algebraMap F K ((x i₂) ^ 4) ≠ 0 := by
          simpa using (RingHom.injective (algebraMap F K)).ne hx24_ne
        dsimp [δ₂', η'] at hδ₂'_eq
        have hα₂_map :
            algebraMap F K α₂ =
              algebraMap F K β₂ * algebraMap F K ((x f) ^ 4) / algebraMap F K ((x i₂) ^ 4) := by
          simp [α₂, map_div₀, map_mul]
        rw [hα₂_map, div_mul_eq_mul_div, eq_div_iff hx2_K]
        calc
          δ₂ * algebraMap F K ((x i₂) ^ 4) = algebraMap F K ((x i₂) ^ 4) * δ₂ := mul_comm _ _
          _ = algebraMap F K β₂ * (algebraMap F K ((x f) ^ 4) * D f g) := hδ₂'_eq
          _ = algebraMap F K β₂ * algebraMap F K ((x f) ^ 4) * D f g := by ring
      have hδ₁_eq : δ₁ = algebraMap F K α₁ * D f g := by
        have hx1_K : algebraMap F K ((x i₁) ^ 4) ≠ 0 := by
          simpa using (RingHom.injective (algebraMap F K)).ne hx14_ne
        dsimp [δ₁', η'] at hδ₁'_eq
        have hα₁_map :
            algebraMap F K α₁ =
              algebraMap F K β₁ * algebraMap F K ((x f) ^ 4) / algebraMap F K ((x i₁) ^ 4) := by
          simp [α₁, map_div₀, map_mul]
        rw [hα₁_map, div_mul_eq_mul_div, eq_div_iff hx1_K]
        calc
          δ₁ * algebraMap F K ((x i₁) ^ 4) = algebraMap F K ((x i₁) ^ 4) * δ₁ := mul_comm _ _
          _ = algebraMap F K β₁ * (algebraMap F K ((x f) ^ 4) * D f g) := hδ₁'_eq
          _ = algebraMap F K β₁ * algebraMap F K ((x f) ^ 4) * D f g := by ring
      let w : Fin 8 → F := fun p => a_vec f p + α₂ * a_vec i₂ p - α₁ * a_vec i₁ p
      let M_rec : Matrix (Fin 8) (Fin 8) K :=
        γ • R.map (algebraMap F K) + (colOuterBasis w g).map (algebraMap F K)
      have hmulVec : M_rec.mulVec (D f) = 0 := by
        ext p
        have hp := heq1 p
        rw [hδ₂_eq, hδ₁_eq] at hp
        simp only [M_rec, Matrix.mulVec, dotProduct, Matrix.add_apply, Matrix.smul_apply,
          Matrix.map_apply, colOuterBasis, Matrix.of_apply, smul_eq_mul, add_mul, Pi.zero_apply]
        rw [Finset.sum_add_distrib]
        have hleft :
            (∑ q : Fin 8, γ * algebraMap F K (R p q) * D f q) =
              γ * (R.map (algebraMap F K)).mulVec (D f) p := by
          simp only [Matrix.mulVec, dotProduct, Matrix.map_apply, Finset.mul_sum]
          refine Finset.sum_congr rfl fun q _ => by ring
        have hright :
            (∑ q : Fin 8, algebraMap F K (if q = g then w p else 0) * D f q) =
              algebraMap F K (w p) * D f g := by
          rw [Finset.sum_eq_single g]
          · simp
          · intro q _ hqg; simp [hqg]
          · intro hg; exact absurd (Finset.mem_univ g) hg
        rw [hleft, hright]
        have hw_map :
            algebraMap F K (w p) * D f g =
              algebraMap F K (a_vec f p) * D f g +
              algebraMap F K (a_vec i₂ p) * (algebraMap F K α₂ * D f g) -
              algebraMap F K (a_vec i₁ p) * (algebraMap F K α₁ * D f g) := by
          simp only [w, map_sub, map_add, map_mul]
          ring
        rw [hw_map]
        linear_combination hp
      have hunit : IsUnit M_rec.det :=
        isUnit_det_smul_add_colOuterBasis (by decide) R w g γ (Or.inl ⟨hAP, hγ⟩)
      have hDf0 : D f = 0 := eq_zero_of_isUnit_det_mulVec M_rec hunit (D f) hmulVec
      exact hη_ne (congr_fun hDf0 g)
  have hη'_zero : η' = 0 := by simp [η', hη0]
  rw [hη'_zero, zero_add] at hc3
  rw [hη'_zero, mul_zero, zero_add] at hc7
  have hδ'_eq : δ₂' = δ₁' := sub_eq_zero.mp hc3
  have hloc_err : (δ₁ = 0 ∧ δ₂ = 0) ∨ (i₁ = i₂ ∧ δ₁ = δ₂) := by
    by_cases hδ₁0 : δ₁ = 0
    · left
      have hδ₁'0 : δ₁' = 0 := by simp [δ₁', hδ₁0]
      have hδ₂'0 : δ₂' = 0 := by rw [hδ'_eq, hδ₁'0]
      have hx2_K : algebraMap F K ((x i₂) ^ 4) ≠ 0 := by
        simpa using (RingHom.injective (algebraMap F K)).ne hx24_ne
      exact ⟨hδ₁0, (mul_eq_zero.mp hδ₂'0).resolve_left hx2_K⟩
    · right
      have hx1_K : algebraMap F K ((x i₁) ^ 4) ≠ 0 := by
        simpa using (RingHom.injective (algebraMap F K)).ne hx14_ne
      have hδ₁'_ne : δ₁' ≠ 0 := mul_ne_zero hx1_K hδ₁0
      rw [hδ'_eq] at hc7
      have htag_sub : (algebraMap F K (tag i₂) - algebraMap F K (tag i₁)) * δ₁' = 0 := by
        calc
          (algebraMap F K (tag i₂) - algebraMap F K (tag i₁)) * δ₁'
            = algebraMap F K (tag i₂) * δ₁' - algebraMap F K (tag i₁) * δ₁' := by ring
          _ = 0 := hc7
      have htag_K : algebraMap F K (tag i₂) = algebraMap F K (tag i₁) :=
        sub_eq_zero.mp ((mul_eq_zero.mp htag_sub).resolve_right hδ₁'_ne)
      have hij : i₁ = i₂ := (htag_inj ((RingHom.injective (algebraMap F K)) htag_K)).symm
      subst hij
      have hδ_eq : δ₁ = δ₂ := (mul_left_cancel₀ hx1_K hδ'_eq).symm
      exact ⟨rfl, hδ_eq⟩
  have ha_cancel : ∀ p : Fin 8,
      algebraMap F K (a_vec i₂ p) * δ₂ - algebraMap F K (a_vec i₁ p) * δ₁ = 0 := by
    intro p
    rcases hloc_err with ⟨h1, h2⟩ | ⟨rfl, rfl⟩
    · simp [h1, h2]
    · ring
  have hγ_ne : γ ≠ 0 := by
    intro h0; exact hγ ⟨0, by simp [h0]⟩
  have hR_mulVec : (R.map (algebraMap F K)).mulVec (D f) = 0 := by
    ext p
    have hp := heq1 p
    rw [hη0, mul_zero, zero_add] at hp
    have hrem0 := ha_cancel p
    have hγR : γ * (R.map (algebraMap F K)).mulVec (D f) p = 0 := by
      linear_combination hp - hrem0
    exact (mul_eq_zero.mp hγR).resolve_left hγ_ne
  have hRK_unit : IsUnit (R.map (algebraMap F K)).det := by
    have hdet_map : (R.map (algebraMap F K)).det = algebraMap F K R.det := by
      simpa [RingHom.mapMatrix_apply] using (RingHom.map_det (algebraMap F K) R).symm
    rw [hdet_map, isUnit_iff_ne_zero]
    simpa using (RingHom.injective (algebraMap F K)).ne (IsUnit.ne_zero hAP)
  have hDf0 : D f = 0 := eq_zero_of_isUnit_det_mulVec _ hRK_unit (D f) hR_mulVec
  refine ⟨?_, hloc_err⟩
  ext q
  have hq := congr_fun hDf0 q
  simpa [D, sub_eq_zero] using hq

end TransposedParityMds
