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

end TransposedParityMds
