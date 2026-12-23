module

public import TransposedParityMds

@[expose] public section

/-!
# Proved Solution Surface for Transposed-Parity MDS Array Codes

Connects every advertised theorem in `Challenge.lean` (as listed in `comparator.json`) to its
completed symbolic proof in `TransposedParityMds`, using only standard Lean axioms
(`propext`, `Quot.sound`, `Classical.choice`).
-/

namespace TransposedParityMds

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
    X₁ = X₂ :=
  prove_transposed_parity_mds_unique_recovery ha hk V U P γ
    hV hV_sum hU_sum hP_sum hγ E hE X₁ X₂ hX₁ hX₂ hagree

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
    X₁ = X₂ :=
  prove_transposed_parity_mds_charTwo ha hk V U P γ
    hV hV_sum hU_sum hP_sum hγ E hE X₁ X₂ hX₁ hX₂ hagree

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
    X₁ = X₂ :=
  prove_transposed_parity_mds_quadratic V U P γ
    hV hV_sum hU_sum hP_sum hγ E hE X₁ X₂ hX₁ hX₂ hagree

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
        P γ X_D :=
  prove_systematic_codeword_iff V U P γ hVP hUP hγ X_P X_D

theorem det_smul_add_colOuterBasis
    {a : ℕ} {F K : Type*} [CommRing F] [CommRing K] [Algebra F K]
    (ha : 1 ≤ a) (R : Matrix (Fin a) (Fin a) F)
    (w : Fin a → F) (g : Fin a) (γ : K) :
    (γ • R.map (algebraMap F K) + (colOuterBasis w g).map (algebraMap F K)).det =
      γ ^ a * algebraMap F K R.det +
        γ ^ (a - 1) * algebraMap F K (R.updateCol g w).det :=
  prove_det_smul_add_colOuterBasis ha R w g γ

theorem det_smul_one_add_colOuterBasis
    {a : ℕ} {F K : Type*} [CommRing F] [CommRing K] [Algebra F K]
    (ha : 1 ≤ a) (w : Fin a → F) (g : Fin a) (γ : K) :
    (γ • (1 : Matrix (Fin a) (Fin a) K) + (colOuterBasis w g).map (algebraMap F K)).det =
      γ ^ (a - 1) * (γ + algebraMap F K (w g)) :=
  prove_det_smul_one_add_colOuterBasis ha w g γ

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
    X₁ f = X₂ f :=
  prove_flat_single_node_repair_unique ha V grp P γ hγ f S_omit hf_omit hforeign_omit
    A hA_omit hAP X₁ X₂ hX₁ hX₂ hsame hforeign

theorem flatRepairVolume_eq_formula
    {n r a M : ℕ} (ha : 1 ≤ a) (har : a ≤ r) (hMn : M + (r - a) ≤ n)
    (grp : Fin n → Fin a) (S_omit : Finset (Fin n)) (f : Fin n)
    (hM : (Finset.univ.filter fun i : Fin n => grp i = grp f).card = M)
    (hforeign_omit : ∀ i ∈ S_omit, grp i ≠ grp f)
    (hcard_omit : S_omit.card = r - a) :
    flatRepairVolume grp S_omit f =
      ((M : ℚ) - 1) + ((n - (M + (r - a)) : ℕ) : ℚ) / (a : ℚ) :=
  prove_flatRepairVolume_eq_formula ha har hMn grp S_omit f hM hforeign_omit hcard_omit

theorem flat_T16_repair_bandwidth
    (grp : Fin 80 → Fin 16) (f : Fin 80)
    (hM : (Finset.univ.filter fun i : Fin 80 => grp i = grp f).card = 5) :
    flatRepairVolume grp ∅ f = 139 / 16 :=
  prove_flat_T16_repair_bandwidth grp f hM

theorem flat_T8_repair_bandwidth
    (grp : Fin 80 → Fin 8) (S_omit : Finset (Fin 80)) (f : Fin 80)
    (hM : (Finset.univ.filter fun i : Fin 80 => grp i = grp f).card = 10)
    (hforeign_omit : ∀ i ∈ S_omit, grp i ≠ grp f)
    (hcard_omit : S_omit.card = 8) :
    flatRepairVolume grp S_omit f = 67 / 4 :=
  prove_flat_T8_repair_bandwidth grp S_omit f hM hforeign_omit hcard_omit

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
    X₁ f = X₂ f :=
  prove_rack_single_node_repair_unique hm V grp P γ x q_weight lam_rack A_Q hAQ
    f hreg X₁ X₂ hX₁ hX₂ hlocal hremote

theorem rack_T8_cross_rack_bandwidth_achieves_cutset
    (grp : Fin 80 → Fin 8)
    (hbal : ∀ r : Fin 8, (Finset.univ.filter fun i : Fin 80 => grp i = r).card = 10)
    (f : Fin 80) :
    rackCrossRackVolume 8 4 grp f = 7 / 2 ∧
      rackCutSetLowerBound 7 (64 / 10) = 7 / 2 :=
  prove_rack_T8_cross_rack_bandwidth_achieves_cutset grp hbal f

theorem rackShiftMatrix_nilpotent {R : Type*} [CommRing R] (c : R) :
    (rackShiftMatrix c) ^ 5 = 0 ∧ ((rackShiftMatrix c) ^ 4) 4 3 = c :=
  prove_rackShiftMatrix_nilpotent c

theorem rack_error_tag_identity {F : Type*} [Field F]
    (c lam x : F) (hx : x ≠ 0) :
    (x • (1 : Matrix (Fin 8) (Fin 8) F) - rackShiftMatrix c).mulVec
        (rackCheckVec (m := 4) lam x) =
      fun p : Fin 8 =>
        if p.val = 3 then x ^ 4
        else if p.val = 7 then x ^ 4 * (lam - c / x)
        else 0 :=
  prove_rack_error_tag_identity c lam x hx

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
    i₁ = i₂ ∧ δ₁ = δ₂ :=
  prove_rack_five_moment_error_localization c grp x lam_rack hx htag_inj i₁ i₂ δ₁ δ₂ hδ₁ hδ₂ hsynd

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
    X₁ f = X₂ f ∧ ((δ₁ = 0 ∧ δ₂ = 0) ∨ (i₁ = i₂ ∧ δ₁ = δ₂)) :=
  prove_rack_five_moment_corrupt_repair_unique c V grp P γ x lam_rack A A_shift
    hA hA_shift hshiftP hAP hγ hx htag_inj f X₁ X₂ hX₁ hX₂ hlocal i₁ i₂ hi₁ hi₂ δ₁ δ₂ hobs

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
        flatRepairVolume grp ∅ f = 139 / 16) :=
  prove_nonvacuous_flat_T16_64_plus_16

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
          flatRepairVolume grp S_omit f = 67 / 4) :=
  prove_nonvacuous_flat_T8_64_plus_16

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
      (∀ f : Fin 80, rackCrossRackVolume 8 4 grp f = 7 / 2) :=
  prove_nonvacuous_rack_T8_64_plus_16

theorem mr2_gf8_mother_curve_block_symmetry_and_rank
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
          else W_inv.mulVec (mr2CurveGroup1 α₀ δ u₂ - mr2CurveGroup1 α₀ δ u₀) r)).det)) :=
  prove_mr2_gf8_mother_curve_block_symmetry_and_rank B hB_add hB_mul hB_inv α₀ δ hα₀ hδ

theorem mr3_gf8_coset_hyperplane_exclusion_and_rank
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
     0 ∉ H₃₁₂.image (fun h => h ^^^ τ₃₁₂)) :=
  prove_mr3_gf8_coset_hyperplane_exclusion_and_rank B hB_add hB_mul hB_inv η hη H hHB hH_add
    a b A f e ha_B ha_inj hb_B hA_B hA_ne hf_B he_B hcoset_excl W_inv hWinv

theorem nonvacuous_mr2_gf256_20_2_3 :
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
          else W_inv.mulVec (mr2CurveGroup1 α₀ δ (t k₁) - mr2CurveGroup1 α₀ δ (t k₀)) r)).det) :=
  prove_nonvacuous_mr2_gf256_20_2_3

theorem nonvacuous_mr3_gf256_21_3_3 :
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
          else (v 2 (t 2 (idx₁ 2)) - v 2 (t 2 (idx₀ 2))) r)).det) :=
  prove_nonvacuous_mr3_gf256_21_3_3

theorem circular_interleaved_burst_recovery_bound
    (g s h : ℕ) (hg : 1 ≤ g) (hs : 1 ≤ s) :
    let N := g * s + h
    have hN : 0 < N := Nat.add_pos_left (Nat.mul_pos hg hs) h
    (∀ I J : Finset (Fin N), I ⊆ J →
      lrcInterleavedExcess g s h I ≤ lrcInterleavedExcess g s h J) ∧
    (∀ p₀ : ℕ,
      lrcInterleavedExcess g s h (circularBurstWindow N p₀ (g + h) hN) = h) ∧
    (∀ p₀ L : ℕ, L ≤ g + h →
      lrcInterleavedExcess g s h (circularBurstWindow N p₀ L hN) ≤ h) ∧
    (∀ I : Finset (Fin N), g + h + 1 ≤ I.card →
      h + 1 ≤ lrcInterleavedExcess g s h I) ∧
    ((Finset.range 25).filter (fun p₀ =>
      lrcInterleavedExcess 2 11 3 (circularBurstWindow 25 p₀ 5 (Nat.zero_lt_succ 24)) ≤ 3)).card = 25 ∧
    ((Finset.range 25).filter (fun p₀ =>
      lrcGroupedExcess 2 10 3 (circularBurstWindow 25 p₀ 5 (Nat.zero_lt_succ 24)) ≤ 3)).card = 10 ∧
    ((Finset.range 27).filter (fun p₀ =>
      lrcInterleavedExcess 3 8 3 (circularBurstWindow 27 p₀ 6 (Nat.zero_lt_succ 26)) ≤ 3)).card = 27 ∧
    ((Finset.range 27).filter (fun p₀ =>
      lrcGroupedExcess 3 7 3 (circularBurstWindow 27 p₀ 6 (Nat.zero_lt_succ 26)) ≤ 3)).card = 6 :=
  prove_circular_interleaved_burst_recovery_bound g s h hg hs

theorem flat_t16_slot_rotation_horizon_bound
    {F₁₆ : Type*} [Field F₁₆] [CharP F₁₆ 2] [Fintype F₁₆] [DecidableEq F₁₆]
    (hcard : Fintype.card F₁₆ = 16)
    (bankVal : Fin 5 → F₁₆) (hbank_inj : Function.Injective bankVal)
    (hbank0 : bankVal 0 = 0)
    (phase : ℕ → F₁₆)
    (hper : ∀ t : ℕ, phase (t + 16) = phase t)
    (hbij16 : Function.Injective (fun r : Fin 16 => phase r.val)) :
    let rotSlot (p : Fin 5 × F₁₆) (t : ℕ) : F₁₆ := p.2 + bankVal p.1 * phase t
    (∀ (b : F₁₆) (t : ℕ), rotSlot (0, b) t = b) ∧
    (∀ (a : Fin 5) (b : F₁₆) (t : ℕ), rotSlot (a, rotSlot (a, b) t) t = b) ∧
    (∀ (a : Fin 5) (b₁ b₂ : F₁₆) (t : ℕ), b₁ ≠ b₂ → rotSlot (a, b₁) t ≠ rotSlot (a, b₂) t) ∧
    (∀ (p₁ p₂ : Fin 5 × F₁₆) (t₀ W : ℕ), p₁ ≠ p₂ →
      ((Finset.range W).filter (fun k =>
        rotSlot p₁ (t₀ + k) = rotSlot p₂ (t₀ + k))).card ≤ (W + 15) / 16) ∧
    (∀ (grp : ℕ → (Fin 5 × F₁₆) → F₁₆),
      (∀ t : ℕ, Function.Surjective (fun b : F₁₆ => grp t (0, b))) →
      ∀ (p_d : Fin 5 × F₁₆) (t₀ W : ℕ),
        ∃ b_p : F₁₆,
          (W + 15) / 16 ≤ ((Finset.range W).filter (fun k =>
            grp (t₀ + k) p_d = grp (t₀ + k) (0, b_p))).card) ∧
    (((15 : ℚ) * (268 / 16) + (970 / 16)) / 16 = 2495 / 128) :=
  prove_flat_t16_slot_rotation_horizon_bound hcard bankVal hbank_inj hbank0 phase hper hbij16

theorem clay64_sixty_six_runs_five_extent_lower_bound
    (π : Fin 64 → (Fin 3 → Fin 4)) (hπ : Function.Injective π)
    (d₀ : Fin 3) (j₀ : Fin 4) :
    66 ≤ (∑ p : Fin 3 × Fin 4, clay64SliceExtentCount π p.1 p.2) ∧
    clay64SliceExtentCount π d₀ j₀ ≤ 16 ∧
    50 ≤ (∑ p ∈ (Finset.univ : Finset (Fin 3 × Fin 4)).erase (d₀, j₀),
      clay64SliceExtentCount π p.1 p.2) ∧
    (∃ p ∈ (Finset.univ : Finset (Fin 3 × Fin 4)).erase (d₀, j₀),
      5 ≤ clay64SliceExtentCount π p.1 p.2) ∧
    (∃ π_opt : Fin 64 → (Fin 3 → Fin 4),
      Function.Injective π_opt ∧
      ∀ p ∈ (Finset.univ : Finset (Fin 3 × Fin 4)).erase (0, 0),
        clay64SliceExtentCount π_opt p.1 p.2 = 5) :=
  prove_clay64_sixty_six_runs_five_extent_lower_bound π hπ d₀ j₀

end TransposedParityMds
