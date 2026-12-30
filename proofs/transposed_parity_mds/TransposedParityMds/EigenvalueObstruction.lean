module

public import TransposedParityMds.FlatRepair
public import Mathlib.Algebra.CharP.Frobenius
public import Mathlib.FieldTheory.Finite.Basic
public import Mathlib.FieldTheory.IntermediateField.Adjoin.Basic
public import Mathlib.FieldTheory.IsAlgClosed.AlgebraicClosure
public import Mathlib.LinearAlgebra.Matrix.Charpoly.Basic
public import Mathlib.LinearAlgebra.Matrix.Charpoly.Minpoly
public import Mathlib.RingTheory.IntegralDomain

@[expose] public section

/-!
# Commuting Cayley–Hamilton Peeling and Power-of-Two Finite-Field Degree Obstruction

This module establishes the algebraic engine behind Transposed-Parity MDS recovery:
1. If `B : Matrix (Fin a) (Fin a) F` has unit column sums (`HasUnitColSums B`, `1 ≤ a`), then
   `1` is a root of `B.charpoly`, so `B.charpoly = (X - 1) * g` with `g` monic of degree `a - 1`.
   Consequently every root `λ` of `B.charpoly` in any field extension `L / F` satisfies
   `(minpoly F λ).natDegree ≤ a - 1` (for `2 ≤ a`), and for `a = 2` lies directly in `F`.
2. If `Y : Matrix (Fin a) (Fin a) K` is nonzero and `B_K * Y * B_Kᵀ = μ • Y`, commuting
   Cayley–Hamilton peeling over `AlgebraicClosure K` yields roots `λ₁, λ₂` of `B.charpoly` whose
   product equals `algebraMap K (AlgebraicClosure K) μ`.
3. Over any finite field `F`, two algebraic elements of degrees `d₁, d₂ < 2 ^ k` (`1 ≤ k`) cannot
   multiply to `(γ ^ 2)⁻¹` when `(minpoly F (γ ^ 2)).natDegree = 2 ^ k`.
-/

namespace TransposedParityMds

/-! ## Section 1: Characteristic Polynomial Factor `(X - 1)` from Unit Column Sums -/

/-- If `B : Matrix (Fin a) (Fin a) F` has unit column sums and `1 ≤ a`, then `B.charpoly.eval 1 = 0`. -/
lemma charpoly_eval_one_eq_zero_of_hasUnitColSums
    {a : ℕ} {F : Type*} [Field F] (ha : 1 ≤ a)
    (B : Matrix (Fin a) (Fin a) F) (hB : HasUnitColSums B) :
    Polynomial.eval (1 : F) B.charpoly = 0 := by
  rw [Matrix.eval_charpoly]
  have hscalar : Matrix.scalar (Fin a) (1 : F) = (1 : Matrix (Fin a) (Fin a) F) := by
    ext i j; simp [Matrix.scalar_apply]
  rw [hscalar]
  by_contra hne
  have hunitT : IsUnit ((1 : Matrix (Fin a) (Fin a) F) - B.transpose).det := by
    have htr : ((1 : Matrix (Fin a) (Fin a) F) - B.transpose) = (1 - B).transpose := by
      rw [Matrix.transpose_sub, Matrix.transpose_one]
    rw [htr, Matrix.det_transpose]
    exact Ne.isUnit hne
  let ones : Fin a → F := fun _ => 1
  have hmul : ((1 : Matrix (Fin a) (Fin a) F) - B.transpose).mulVec ones = 0 := by
    ext j
    simp only [ones, Matrix.mulVec, dotProduct, mul_one, Pi.zero_apply, Matrix.sub_apply,
      Matrix.transpose_apply]
    rw [Finset.sum_sub_distrib]
    have hone : (∑ x : Fin a, (1 : Matrix (Fin a) (Fin a) F) j x) = 1 := by
      simp [Matrix.one_apply]
    rw [hone, hB j, sub_self]
  have hones0 : ones = 0 := eq_zero_of_isUnit_det_mulVec _ hunitT ones hmul
  have h01 : (1 : F) = 0 := congr_fun hones0 ⟨0, by omega⟩
  exact one_ne_zero h01

/-- When `HasUnitColSums B` and `1 ≤ a`, `B.charpoly = (X - 1) * g` for a monic polynomial `g`
of degree `a - 1`. -/
lemma exists_charpoly_eq_X_sub_one_mul
    {a : ℕ} {F : Type*} [Field F] (ha : 1 ≤ a)
    (B : Matrix (Fin a) (Fin a) F) (hB : HasUnitColSums B) :
    ∃ g : Polynomial F, g.Monic ∧ g.natDegree = a - 1 ∧
      B.charpoly = (Polynomial.X - 1) * g := by
  have hroot : Polynomial.IsRoot B.charpoly 1 :=
    charpoly_eval_one_eq_zero_of_hasUnitColSums ha B hB
  obtain ⟨g, hg_eq⟩ := Polynomial.dvd_iff_isRoot.mpr hroot
  rw [map_one] at hg_eq
  have hX1_monic : (Polynomial.X - (1 : Polynomial F)).Monic := by
    simpa using Polynomial.monic_X_sub_C (1 : F)
  have hB_monic : B.charpoly.Monic := Matrix.charpoly_monic B
  rw [hg_eq] at hB_monic
  have hg_monic : g.Monic := hX1_monic.of_mul_monic_left hB_monic
  have hdegB : B.charpoly.natDegree = a := by
    simp [Matrix.charpoly_natDegree_eq_dim]
  rw [hg_eq, hX1_monic.natDegree_mul hg_monic] at hdegB
  have hdegX1 : (Polynomial.X - (1 : Polynomial F)).natDegree = 1 := by
    simpa using Polynomial.natDegree_X_sub_C (1 : F)
  rw [hdegX1] at hdegB
  exact ⟨g, hg_monic, by omega, hg_eq⟩

/-- Every root `lam : L` of `B.charpoly` (`2 ≤ a`, `HasUnitColSums B`) is integral over `F` with
`1 ≤ (minpoly F lam).natDegree ≤ a - 1`. -/
lemma minpoly_natDegree_le_pred_of_charpoly_root
    {a : ℕ} {F L : Type*} [Field F] [Field L] [Algebra F L]
    (ha : 2 ≤ a) (B : Matrix (Fin a) (Fin a) F) (hB : HasUnitColSums B)
    {lam : L} (hlam : (Polynomial.aeval lam) B.charpoly = 0) :
    IsIntegral F lam ∧ 1 ≤ (minpoly F lam).natDegree ∧ (minpoly F lam).natDegree ≤ a - 1 := by
  obtain ⟨g, hg_monic, hg_deg, hchar⟩ := exists_charpoly_eq_X_sub_one_mul (by omega) B hB
  rw [hchar, map_mul, map_sub, Polynomial.aeval_X, map_one] at hlam
  rcases mul_eq_zero.mp hlam with h1 | hg0
  · have hlam1 : lam = algebraMap F L 1 := by
      rw [map_one]
      exact sub_eq_zero.mp h1
    rw [hlam1]
    have hint : IsIntegral F (algebraMap F L 1) := isIntegral_algebraMap
    refine ⟨hint, ?_, ?_⟩
    · exact minpoly.natDegree_pos hint
    · rw [minpoly.eq_X_sub_C_of_algebraMap_inj (1 : F) (RingHom.injective (algebraMap F L)),
        Polynomial.natDegree_X_sub_C]
      omega
  · have hint : IsIntegral F lam := ⟨g, hg_monic, hg0⟩
    refine ⟨hint, minpoly.natDegree_pos hint, ?_⟩
    have hdvd : minpoly F lam ∣ g := minpoly.dvd F lam hg0
    calc
      (minpoly F lam).natDegree ≤ g.natDegree :=
        Polynomial.natDegree_le_of_dvd hdvd hg_monic.ne_zero
      _ = a - 1 := hg_deg

/-- For `a = 2` and `HasUnitColSums B`, every root `lam : L` of `B.charpoly` lies in
`Set.range (algebraMap F L)`. -/
lemma mem_range_algebraMap_of_charpoly_root_fin2
    {F L : Type*} [Field F] [Field L] [Algebra F L]
    (B : Matrix (Fin 2) (Fin 2) F) (hB : HasUnitColSums B)
    {lam : L} (hlam : (Polynomial.aeval lam) B.charpoly = 0) :
    lam ∈ Set.range (algebraMap F L) := by
  obtain ⟨g, hg_monic, hg_deg, hchar⟩ := exists_charpoly_eq_X_sub_one_mul (by decide) B hB
  have hg1 : g.natDegree = 1 := by omega
  rw [hchar, map_mul, map_sub, Polynomial.aeval_X, map_one] at hlam
  rcases mul_eq_zero.mp hlam with h1 | hg0
  · refine ⟨1, ?_⟩
    rw [map_one]
    exact (sub_eq_zero.mp h1).symm
  · have hg_form : g = Polynomial.X + Polynomial.C (g.coeff 0) := by
      ext d
      rcases d with _ | d
      · simp
      · rcases d with _ | d
        · have hlc : g.coeff 1 = 1 := by
            rw [← hg1]; exact hg_monic.leadingCoeff
          simp [hlc]
        · have hgt : g.natDegree < d + 2 := by omega
          simp [Polynomial.coeff_eq_zero_of_natDegree_lt hgt, Polynomial.coeff_X]
    rw [hg_form, map_add, Polynomial.aeval_X, Polynomial.aeval_C] at hg0
    refine ⟨-g.coeff 0, ?_⟩
    rw [map_neg]
    exact (eq_neg_of_add_eq_zero_left hg0).symm

/-! ## Section 2: Commuting Cayley–Hamilton Simultaneous-Eigenvector Peeling -/

/-- Helper: `B - r • 1` commutes with `B`. -/
private lemma matrix_sub_smul_one_comm {a : ℕ} {L : Type*} [CommRing L]
    (B : Matrix (Fin a) (Fin a) L) (r : L) :
    (B - r • (1 : Matrix (Fin a) (Fin a) L)) * B =
      B * (B - r • (1 : Matrix (Fin a) (Fin a) L)) := by
  simp [Matrix.sub_mul, Matrix.mul_sub]

/-- Helper: `(B - s • 1)` commutes with `(B - t • 1)`. -/
private lemma matrix_sub_smul_comm_sub_smul {a : ℕ} {L : Type*} [CommRing L]
    (B : Matrix (Fin a) (Fin a) L) (s t : L) :
    (B - s • (1 : Matrix (Fin a) (Fin a) L)) * (B - t • 1) =
      (B - t • 1) * (B - s • 1) := by
  simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.smul_mul, Matrix.mul_smul,
    Matrix.one_mul, Matrix.mul_one, smul_sub, smul_smul]
  ext i j
  simp only [Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
  ring

/-- Helper: `(B - s • 1)` commutes with the product of `(B - t • 1)` over any list `rs`. -/
private lemma matrix_sub_smul_comm_list_prod {a : ℕ} {L : Type*} [CommRing L]
    (B : Matrix (Fin a) (Fin a) L) (s : L) (rs : List L) :
    (B - s • (1 : Matrix (Fin a) (Fin a) L)) *
        (rs.map fun t => B - t • (1 : Matrix (Fin a) (Fin a) L)).prod =
      (rs.map fun t => B - t • (1 : Matrix (Fin a) (Fin a) L)).prod *
        (B - s • (1 : Matrix (Fin a) (Fin a) L)) := by
  induction rs with
  | nil => simp
  | cons t rest ih =>
    simp only [List.map_cons, List.prod_cons]
    calc
      (B - s • 1) * ((B - t • 1) * (rest.map fun u => B - u • 1).prod)
        = ((B - s • 1) * (B - t • 1)) * (rest.map fun u => B - u • 1).prod := by
            rw [← Matrix.mul_assoc]
      _ = ((B - t • 1) * (B - s • 1)) * (rest.map fun u => B - u • 1).prod := by
            rw [matrix_sub_smul_comm_sub_smul]
      _ = (B - t • 1) * ((B - s • 1) * (rest.map fun u => B - u • 1).prod) := by
            rw [Matrix.mul_assoc]
      _ = (B - t • 1) * ((rest.map fun u => B - u • 1).prod * (B - s • 1)) := by
            rw [ih]
      _ = ((B - t • 1) * (rest.map fun u => B - u • 1).prod) * (B - s • 1) := by
            rw [← Matrix.mul_assoc]

/-- Helper: the product of `(B - r • 1)` over any list `rs` commutes with `B`. -/
private lemma list_prod_sub_smul_one_comm {a : ℕ} {L : Type*} [CommRing L]
    (B : Matrix (Fin a) (Fin a) L) (rs : List L) :
    (rs.map fun r => B - r • (1 : Matrix (Fin a) (Fin a) L)).prod * B =
      B * (rs.map fun r => B - r • (1 : Matrix (Fin a) (Fin a) L)).prod := by
  simpa using (matrix_sub_smul_comm_list_prod B 0 rs).symm

/-- Left peeling: if `∏_{r ∈ rs} (B - r I) * W = 0` with `W ≠ 0` and `B W Bᵀ = μ W`, there exist
`r₁ ∈ rs` and `W₁ ≠ 0` with `B W₁ = r₁ W₁` and `B W₁ Bᵀ = μ W₁`. -/
private lemma peel_left_eigenmatrix {a : ℕ} {L : Type*} [CommRing L]
    (B : Matrix (Fin a) (Fin a) L) (μ : L) :
    ∀ (rs : List L) (W : Matrix (Fin a) (Fin a) L),
      W ≠ 0 →
      B * W * B.transpose = μ • W →
      (rs.map fun r => B - r • (1 : Matrix (Fin a) (Fin a) L)).prod * W = 0 →
      ∃ r₁ ∈ rs, ∃ W₁ : Matrix (Fin a) (Fin a) L,
        W₁ ≠ 0 ∧ B * W₁ = r₁ • W₁ ∧ B * W₁ * B.transpose = μ • W₁
  | [], W, hW, _, hprod => by
    simp at hprod
    exact absurd hprod hW
  | r :: tail, W, hW, hconj, hprod => by
    let P_tail := (tail.map fun s => B - s • (1 : Matrix (Fin a) (Fin a) L)).prod
    simp only [List.map_cons, List.prod_cons] at hprod
    rw [Matrix.mul_assoc] at hprod
    by_cases hPW : P_tail * W = 0
    · obtain ⟨r₁, hr₁, W₁, hW₁, heig, hconj₁⟩ :=
        peel_left_eigenmatrix B μ tail W hW hconj hPW
      exact ⟨r₁, List.mem_cons_of_mem r hr₁, W₁, hW₁, heig, hconj₁⟩
    · refine ⟨r, List.mem_cons_self, P_tail * W, hPW, ?_, ?_⟩
      · have hsub : (B - r • (1 : Matrix (Fin a) (Fin a) L)) * (P_tail * W) = 0 := hprod
        rw [Matrix.sub_mul, Matrix.smul_mul, Matrix.one_mul] at hsub
        exact sub_eq_zero.mp hsub
      · have hcomm := list_prod_sub_smul_one_comm B tail
        change B * (P_tail * W) * B.transpose = μ • (P_tail * W)
        calc
          B * (P_tail * W) * B.transpose
            = ((B * P_tail) * W) * B.transpose := by simp [Matrix.mul_assoc]
          _ = ((P_tail * B) * W) * B.transpose := by rw [← hcomm]
          _ = P_tail * (B * W * B.transpose) := by simp [Matrix.mul_assoc]
          _ = P_tail * (μ • W) := by rw [hconj]
          _ = μ • (P_tail * W) := Matrix.mul_smul P_tail μ W

/-- Right peeling: if `W * ∏_{s ∈ rs} (Bᵀ - s I) = 0` with `W ≠ 0`, `B W = r₁ W`, and
`B W Bᵀ = μ W`, there exist `r₂ ∈ rs` and `W₂ ≠ 0` with `B W₂ = r₁ W₂`, `W₂ Bᵀ = r₂ W₂`, and
`B W₂ Bᵀ = μ W₂`. -/
private lemma peel_right_eigenmatrix {a : ℕ} {L : Type*} [CommRing L]
    (B : Matrix (Fin a) (Fin a) L) (μ r₁ : L) :
    ∀ (rs : List L) (W : Matrix (Fin a) (Fin a) L),
      W ≠ 0 →
      B * W = r₁ • W →
      B * W * B.transpose = μ • W →
      W * (rs.map fun s => B.transpose - s • (1 : Matrix (Fin a) (Fin a) L)).prod = 0 →
      ∃ r₂ ∈ rs, ∃ W₂ : Matrix (Fin a) (Fin a) L,
        W₂ ≠ 0 ∧ B * W₂ = r₁ • W₂ ∧ W₂ * B.transpose = r₂ • W₂ ∧
        B * W₂ * B.transpose = μ • W₂
  | [], W, hW, _, _, hprod => by
    simp at hprod
    exact absurd hprod hW
  | s :: tail, W, hW, hleft, hconj, hprod => by
    let P_tail := (tail.map fun t => B.transpose - t • (1 : Matrix (Fin a) (Fin a) L)).prod
    simp only [List.map_cons, List.prod_cons] at hprod
    have hcomm_QP :
        (B.transpose - s • (1 : Matrix (Fin a) (Fin a) L)) * P_tail =
          P_tail * (B.transpose - s • 1) :=
      matrix_sub_smul_comm_list_prod B.transpose s tail
    change W * ((B.transpose - s • 1) * P_tail) = 0 at hprod
    rw [hcomm_QP, ← Matrix.mul_assoc] at hprod
    by_cases hWP : W * P_tail = 0
    · obtain ⟨r₂, hr₂, W₂, hW₂, hl₂, hr₂_eq, hc₂⟩ :=
        peel_right_eigenmatrix B μ r₁ tail W hW hleft hconj hWP
      exact ⟨r₂, List.mem_cons_of_mem s hr₂, W₂, hW₂, hl₂, hr₂_eq, hc₂⟩
    · refine ⟨s, List.mem_cons_self, W * P_tail, hWP, ?_, ?_, ?_⟩
      · rw [← Matrix.mul_assoc, hleft, Matrix.smul_mul]
      · have hsub : (W * P_tail) * (B.transpose - s • 1) = 0 := hprod
        rw [Matrix.mul_sub, Matrix.mul_smul, Matrix.mul_one] at hsub
        exact sub_eq_zero.mp hsub
      · have hcomm_B : P_tail * B.transpose = B.transpose * P_tail :=
          list_prod_sub_smul_one_comm B.transpose tail
        calc
          B * (W * P_tail) * B.transpose
            = (B * W) * (P_tail * B.transpose) := by simp [Matrix.mul_assoc]
          _ = (B * W) * (B.transpose * P_tail) := by rw [hcomm_B]
          _ = (B * W * B.transpose) * P_tail := by simp [Matrix.mul_assoc]
          _ = (μ • W) * P_tail := by rw [hconj]
          _ = μ • (W * P_tail) := Matrix.smul_mul μ W P_tail

/-- Evaluating `∏_{r ∈ rs} (X - C r)` at a matrix `M` equals `∏_{r ∈ rs} (M - r • 1)`. -/
private lemma aeval_list_prod_X_sub_C {a : ℕ} {L : Type*} [CommRing L]
    (M : Matrix (Fin a) (Fin a) L) (rs : List L) :
    (Polynomial.aeval M) ((rs.map fun r => Polynomial.X - Polynomial.C r).prod) =
      (rs.map fun r => M - r • (1 : Matrix (Fin a) (Fin a) L)).prod := by
  induction rs with
  | nil => simp
  | cons r tail ih =>
    simp only [List.map_cons, List.prod_cons, map_mul, map_sub, Polynomial.aeval_X,
      Polynomial.aeval_C, ih]
    congr 1
    ext i j
    simp [Algebra.algebraMap_eq_smul_one]

/-- **Simultaneous-Eigenvector Factorization Theorem:**
If `Y : Matrix (Fin a) (Fin a) K` is nonzero and `B_K * Y * B_Kᵀ = μ • Y`, then in
`AlgebraicClosure K`, there exist roots `λ₁, λ₂` of `B.charpoly` such that
`algebraMap K (AlgebraicClosure K) μ = λ₁ * λ₂`. -/
lemma exists_charpoly_roots_mul_eq_of_conj_eq_smul
    {a : ℕ} {F K : Type*} [Field F] [Field K] [Algebra F K]
    (B : Matrix (Fin a) (Fin a) F) (μ : K)
    (Y : Matrix (Fin a) (Fin a) K) (hY : Y ≠ 0)
    (hconj : B.map (algebraMap F K) * Y * (B.map (algebraMap F K)).transpose = μ • Y) :
    ∃ lam₁ lam₂ : AlgebraicClosure K,
      (Polynomial.aeval lam₁) B.charpoly = 0 ∧
      (Polynomial.aeval lam₂) B.charpoly = 0 ∧
      algebraMap K (AlgebraicClosure K) μ = lam₁ * lam₂ := by
  let L := AlgebraicClosure K
  let B_L : Matrix (Fin a) (Fin a) L := B.map (algebraMap F L)
  let Y_L : Matrix (Fin a) (Fin a) L := Y.map (algebraMap K L)
  let μ_L : L := algebraMap K L μ
  have hYL_ne : Y_L ≠ 0 := by
    intro h0
    apply hY
    ext i j
    have hij : algebraMap K L (Y i j) = 0 := by
      simpa [Y_L] using congr_fun (congr_fun h0 i) j
    exact (RingHom.injective (algebraMap K L)) (by simpa using hij)
  have hBL_eq : (B.map (algebraMap F K)).map (algebraMap K L) = B_L := by
    ext i j; simp [B_L, IsScalarTower.algebraMap_apply F K L]
  have hconj_L : B_L * Y_L * B_L.transpose = μ_L • Y_L := by
    have hmap := congr_arg (fun M : Matrix (Fin a) (Fin a) K => M.map (algebraMap K L)) hconj
    have htr : ((B.map (algebraMap F K)).transpose).map (algebraMap K L) = B_L.transpose := by
      ext i j; simp [B_L, IsScalarTower.algebraMap_apply F K L]
    have hlhs :
        (B.map (algebraMap F K) * Y * (B.map (algebraMap F K)).transpose).map (algebraMap K L) =
          B_L * Y_L * B_L.transpose := by
      simp only [Matrix.map_mul, hBL_eq, htr, Y_L]
    have hrhs : (μ • Y).map (algebraMap K L) = μ_L • Y_L := by
      ext i j; simp [Y_L, μ_L]
    rwa [hlhs, hrhs] at hmap
  let p_L : Polynomial L := B.charpoly.map (algebraMap F L)
  have hp_monic : p_L.Monic := (Matrix.charpoly_monic B).map (algebraMap F L)
  have hp_splits : p_L.Splits := IsAlgClosed.splits p_L
  have hp_prod : p_L = (p_L.roots.map fun x => Polynomial.X - Polynomial.C x).prod :=
    Polynomial.Splits.eq_prod_roots_of_monic hp_splits hp_monic
  let rs : List L := p_L.roots.toList
  have hp_list : p_L = (rs.map fun x => Polynomial.X - Polynomial.C x).prod := by
    rw [hp_prod]
    have hcoe : (rs : Multiset L) = p_L.roots := Multiset.coe_toList p_L.roots
    rw [← hcoe]
    simp
  have hBL_char : B_L.charpoly = p_L := by
    simpa [B_L, p_L, RingHom.mapMatrix_apply] using
      (Matrix.charpoly_map B (algebraMap F L))
  have hCH_L : (rs.map fun r => B_L - r • (1 : Matrix (Fin a) (Fin a) L)).prod = 0 := by
    rw [← aeval_list_prod_X_sub_C B_L rs, ← hp_list, ← hBL_char]
    exact Matrix.aeval_self_charpoly B_L
  have hCH_R : (rs.map fun r => B_L.transpose - r • (1 : Matrix (Fin a) (Fin a) L)).prod = 0 := by
    rw [← aeval_list_prod_X_sub_C B_L.transpose rs, ← hp_list, ← hBL_char,
      ← Matrix.charpoly_transpose B_L]
    exact Matrix.aeval_self_charpoly B_L.transpose
  have hkill_L : (rs.map fun r => B_L - r • (1 : Matrix (Fin a) (Fin a) L)).prod * Y_L = 0 := by
    rw [hCH_L, Matrix.zero_mul]
  obtain ⟨lam₁, hlam₁_mem, W₁, hW₁_ne, hW₁_left, hW₁_conj⟩ :=
    peel_left_eigenmatrix B_L μ_L rs Y_L hYL_ne hconj_L hkill_L
  have hkill_R :
      W₁ * (rs.map fun s => B_L.transpose - s • (1 : Matrix (Fin a) (Fin a) L)).prod = 0 := by
    rw [hCH_R, Matrix.mul_zero]
  obtain ⟨lam₂, hlam₂_mem, W₂, hW₂_ne, hW₂_left, hW₂_right, hW₂_conj⟩ :=
    peel_right_eigenmatrix B_L μ_L lam₁ rs W₁ hW₁_ne hW₁_left hW₁_conj hkill_R
  have hroot_of_mem : ∀ r ∈ rs, (Polynomial.aeval r) B.charpoly = 0 := by
    intro r hr
    have hr_ms : r ∈ p_L.roots := by
      simpa [rs] using hr
    have heval : Polynomial.eval r p_L = 0 := (Polynomial.mem_roots hp_monic.ne_zero).mp hr_ms
    simpa [p_L, Polynomial.aeval_def, Polynomial.eval_map] using heval
  have hsmul_eq : μ_L • W₂ = (lam₁ * lam₂) • W₂ := by
    calc
      μ_L • W₂ = B_L * W₂ * B_L.transpose := hW₂_conj.symm
      _ = (lam₁ • W₂) * B_L.transpose := by rw [hW₂_left]
      _ = lam₁ • (W₂ * B_L.transpose) := Matrix.smul_mul lam₁ W₂ B_L.transpose
      _ = lam₁ • (lam₂ • W₂) := by rw [hW₂_right]
      _ = (lam₁ * lam₂) • W₂ := smul_smul lam₁ lam₂ W₂
  have hex_entry : ∃ i j : Fin a, W₂ i j ≠ 0 := by
    by_contra hall
    apply hW₂_ne
    ext i j
    by_contra hij
    exact hall ⟨i, j, hij⟩
  obtain ⟨i, j, hij_ne⟩ := hex_entry
  have hentry := congr_fun (congr_fun hsmul_eq i) j
  simp only [Matrix.smul_apply, smul_eq_mul] at hentry
  exact ⟨lam₁, lam₂, hroot_of_mem lam₁ hlam₁_mem, hroot_of_mem lam₂ hlam₂_mem,
    mul_right_cancel₀ hij_ne hentry⟩

/-! ## Section 3: Finite-Field Power-of-Two Degree Obstruction -/

/-- Elementary `ℕ` divisibility lemma: if `2 ≤ q`, `1 ≤ A`, and `(q ^ A - 1) ∣ (q ^ B - 1)`, then
`A ∣ B`. -/
lemma dvd_of_pow_sub_one_dvd_pow_sub_one {q A B : ℕ}
    (hq : 2 ≤ q) (hA : 1 ≤ A) (hdvd : (q ^ A - 1) ∣ (q ^ B - 1)) : A ∣ B := by
  have hstep : ∀ n : ℕ, (q ^ A - 1) ∣ (q ^ (A * n) - 1) := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      have hdecomp : q ^ (A * (n + 1)) - 1 = q ^ A * (q ^ (A * n) - 1) + (q ^ A - 1) := by
        have h1 : 1 ≤ q ^ (A * n) := Nat.one_le_pow _ _ (by omega)
        have h2 : 1 ≤ q ^ A := Nat.one_le_pow _ _ (by omega)
        have hprod_ge : q ^ A ≤ q ^ A * q ^ (A * n) := Nat.le_mul_of_pos_right _ h1
        rw [Nat.mul_add, Nat.mul_one, pow_add, mul_comm (q ^ (A * n)) (q ^ A),
          Nat.mul_sub_one]
        omega
      rw [hdecomp]
      exact dvd_add (dvd_mul_of_dvd_right ih (q ^ A)) dvd_rfl
  let quot := B / A
  let rem := B % A
  have hB : A * quot + rem = B := Nat.div_add_mod B A
  have hrem_lt : rem < A := Nat.mod_lt B hA
  have hsplit : q ^ B - 1 = q ^ rem * (q ^ (A * quot) - 1) + (q ^ rem - 1) := by
    have h1 : 1 ≤ q ^ (A * quot) := Nat.one_le_pow _ _ (by omega)
    have h2 : 1 ≤ q ^ rem := Nat.one_le_pow _ _ (by omega)
    have hprod_ge : q ^ rem ≤ q ^ rem * q ^ (A * quot) := Nat.le_mul_of_pos_right _ h1
    rw [← hB, pow_add, mul_comm (q ^ (A * quot)) (q ^ rem), Nat.mul_sub_one]
    omega
  rw [hsplit] at hdvd
  have hdvd_rem : (q ^ A - 1) ∣ (q ^ rem - 1) :=
    (Nat.dvd_add_right (dvd_mul_of_dvd_right (hstep quot) (q ^ rem))).mp hdvd
  have hlt : q ^ rem - 1 < q ^ A - 1 := by
    have hpow_lt : q ^ rem < q ^ A := Nat.pow_lt_pow_right (by omega) hrem_lt
    have h1 : 1 ≤ q ^ rem := Nat.one_le_pow _ _ (by omega)
    omega
  have hrem_pow_zero : q ^ rem - 1 = 0 := Nat.eq_zero_of_dvd_of_lt hdvd_rem hlt
  have hrem_zero : rem = 0 := by
    by_contra hne
    have hge : q ^ 1 ≤ q ^ rem := Nat.pow_le_pow_right (by omega) (Nat.pos_of_ne_zero hne)
    rw [pow_one] at hge
    omega
  exact Nat.dvd_of_mod_eq_zero hrem_zero

/-- Prime power `2 ^ k` dividing `Nat.lcm d₁ d₂` divides `d₁` or `d₂`. -/
lemma two_pow_dvd_of_dvd_lcm :
    ∀ {k d₁ d₂ : ℕ}, 2 ^ k ∣ Nat.lcm d₁ d₂ → 2 ^ k ∣ d₁ ∨ 2 ^ k ∣ d₂
  | 0, _, _, _ => Or.inl (one_dvd _)
  | k + 1, d₁, d₂, hdvd => by
    have h2_prime : Nat.Prime 2 := Nat.prime_two
    have hdvd_mul : 2 ^ (k + 1) ∣ d₁ * d₂ := dvd_trans hdvd (Nat.lcm_dvd_mul d₁ d₂)
    by_cases h1 : 2 ∣ d₁
    · by_cases h2 : 2 ∣ d₂
      · obtain ⟨a₁, rfl⟩ := h1
        obtain ⟨a₂, rfl⟩ := h2
        rw [Nat.lcm_mul_left, pow_succ'] at hdvd
        have hdvd' : 2 ^ k ∣ Nat.lcm a₁ a₂ :=
          (Nat.mul_dvd_mul_iff_left (by decide : 0 < 2)).mp hdvd
        rcases two_pow_dvd_of_dvd_lcm hdvd' with ha₁ | ha₂
        · exact Or.inl (by rw [pow_succ']; exact mul_dvd_mul_left 2 ha₁)
        · exact Or.inr (by rw [pow_succ']; exact mul_dvd_mul_left 2 ha₂)
      · have hcop : Nat.Coprime (2 ^ (k + 1)) d₂ :=
          (h2_prime.coprime_iff_not_dvd.mpr h2).pow_left (k + 1)
        exact Or.inl (hcop.dvd_of_dvd_mul_right hdvd_mul)
    · have hcop : Nat.Coprime (2 ^ (k + 1)) d₁ :=
        (h2_prime.coprime_iff_not_dvd.mpr h1).pow_left (k + 1)
      rw [mul_comm] at hdvd_mul
      exact Or.inr (hcop.dvd_of_dvd_mul_right hdvd_mul)

/-- Iterated Frobenius power: if `x ^ (q ^ d) = x` and `d ∣ m`, then `x ^ (q ^ m) = x`. -/
private lemma pow_pow_eq_self_of_dvd {M : Type*} [Monoid M] {x : M} {q d m : ℕ}
    (hx : x ^ (q ^ d) = x) (hdvd : d ∣ m) : x ^ (q ^ m) = x := by
  obtain ⟨c, rfl⟩ := hdvd
  induction c with
  | zero => simp
  | succ c ih =>
    rw [Nat.mul_succ, pow_add, pow_mul, ih, hx]

/-- Any element `lam : L` integral over a finite field `F` satisfies
`lam ^ ((Fintype.card F) ^ (minpoly F lam).natDegree) = lam`. -/
private lemma pow_card_pow_minpoly_natDegree_eq_self
    {F L : Type*} [Field F] [Fintype F] [Field L] [Algebra F L]
    {lam : L} (hint : IsIntegral F lam) :
    lam ^ ((Fintype.card F) ^ (minpoly F lam).natDegree) = lam := by
  let E := IntermediateField.adjoin F ({lam} : Set L)
  have hfinrank : Module.finrank F E = (minpoly F lam).natDegree :=
    IntermediateField.adjoin.finrank hint
  have hpos : 0 < Module.finrank F E := by
    rw [hfinrank]
    exact minpoly.natDegree_pos hint
  have : FiniteDimensional F E := FiniteDimensional.of_finrank_pos hpos
  have : Finite E := Module.finite_of_finite F
  let _ : Fintype E := Fintype.ofFinite E
  have hcard : Fintype.card E = (Fintype.card F) ^ (minpoly F lam).natDegree := by
    rw [Module.card_eq_pow_finrank (K := F) (V := E), hfinrank]
  let gen : E := IntermediateField.AdjoinSimple.gen F lam
  have hpowE : gen ^ Fintype.card E = gen := FiniteField.pow_card gen
  rw [hcard] at hpowE
  have hmap := congr_arg (algebraMap E L) hpowE
  simpa [gen, map_pow] using hmap

/-- If `α : K` satisfies `(minpoly F α).natDegree = A` with `2 ≤ A` over `[Field F] [Fintype F]`,
and `α ^ ((Fintype.card F) ^ m) = α` with `1 ≤ m`, then `A ∣ m`. -/
private lemma minpoly_natDegree_dvd_of_pow_card_pow_eq_self
    {F K : Type*} [Field F] [Fintype F] [Field K] [Algebra F K]
    {α : K} {A m : ℕ} (hA : 2 ≤ A) (_hm : 1 ≤ m)
    (hdeg : (minpoly F α).natDegree = A)
    (hfix : α ^ ((Fintype.card F) ^ m) = α) : A ∣ m := by
  classical
  let q := Fintype.card F
  have hq : 2 ≤ q := Fintype.one_lt_card
  have hint : IsIntegral F α := by
    by_contra hnot
    rw [minpoly.eq_zero hnot, Polynomial.natDegree_zero] at hdeg
    omega
  obtain ⟨p, hcharF, e, hp_prime, hq_eq⟩ := FiniteField.card' F
  have : CharP F p := hcharF
  have : CharP K p := charP_of_injective_algebraMap (RingHom.injective (algebraMap F K)) p
  have : Fact p.Prime := ⟨hp_prime⟩
  have hqm_eq : q ^ m = p ^ ((e : ℕ) * m) := by
    change (Fintype.card F) ^ m = p ^ ((e : ℕ) * m)
    rw [hq_eq, ← pow_mul]
  have hqm_pos : 1 ≤ q ^ m := Nat.one_le_pow m q (by omega)
  have halg_fix : ∀ c : F, (algebraMap F K c) ^ (q ^ m) = algebraMap F K c := by
    intro c
    have hc : c ^ (q ^ 1) = c := by simpa [q] using FiniteField.pow_card c
    have hcm : c ^ (q ^ m) = c := pow_pow_eq_self_of_dvd hc (one_dvd m)
    rw [← map_pow, hcm]
  let S_fix : IntermediateField F K :=
    { carrier := {z : K | z ^ (q ^ m) = z}
      mul_mem' := fun {x y} hx hy => by
        show (x * y) ^ (q ^ m) = x * y
        rw [mul_pow, hx, hy]
      one_mem' := one_pow (q ^ m)
      add_mem' := fun {x y} hx hy => by
        show (x + y) ^ (q ^ m) = x + y
        rw [hqm_eq, add_pow_char_pow, ← hqm_eq, hx, hy]
      zero_mem' := zero_pow (by omega)
      algebraMap_mem' := halg_fix
      inv_mem' := fun x hx => by
        show x⁻¹ ^ (q ^ m) = x⁻¹
        rw [inv_pow, hx] }
  let E := IntermediateField.adjoin F ({α} : Set K)
  have hE_le : E ≤ S_fix :=
    IntermediateField.adjoin_le_iff.mpr (Set.singleton_subset_iff.mpr hfix)
  have hfinrank : Module.finrank F E = A := by
    rw [IntermediateField.adjoin.finrank hint, hdeg]
  have : FiniteDimensional F E := FiniteDimensional.of_finrank_pos (by omega)
  have : Finite E := Module.finite_of_finite F
  let _ : Fintype E := Fintype.ofFinite E
  have hcardE : Fintype.card E = q ^ A := by
    rw [Module.card_eq_pow_finrank (K := F) (V := E), hfinrank]
  obtain ⟨g, hg_gen⟩ := IsCyclic.exists_generator (α := Eˣ)
  have hord : orderOf g = Fintype.card Eˣ := by
    rw [orderOf_eq_card_of_forall_mem_zpowers hg_gen, Nat.card_eq_fintype_card]
  rw [Fintype.card_units, hcardE] at hord
  have hg_fix_K : ((g : E) : K) ^ (q ^ m) = ((g : E) : K) := hE_le (g : E).2
  have hg_fix_E : (g : E) ^ (q ^ m) = (g : E) := by
    apply Subtype.ext
    simpa using hg_fix_K
  have hg_pow_sub : g ^ (q ^ m - 1) = 1 := by
    apply Units.ext
    have hsplit : q ^ m = (q ^ m - 1) + 1 := by omega
    have hmul_g : ((g ^ (q ^ m - 1) : Eˣ) : E) * (g : E) = 1 * (g : E) := by
      rw [Units.val_pow_eq_pow_val, ← pow_succ, ← hsplit, hg_fix_E, one_mul]
    exact mul_right_cancel₀ g.ne_zero hmul_g
  have hdvd_pow : (q ^ A - 1) ∣ (q ^ m - 1) := by
    rw [← hord]
    exact orderOf_dvd_iff_pow_eq_one.mpr hg_pow_sub
  exact dvd_of_pow_sub_one_dvd_pow_sub_one hq (by omega) hdvd_pow

/-- **Master Finite-Field Degree-Obstruction Theorem:**
Over `[Field F] [Finite F]`, if `a = 2 ^ k` with `1 ≤ k`, `B : Matrix (Fin a) (Fin a) F` has unit
column sums, `(minpoly F (γ ^ 2)).natDegree = a`, and
`B_K * Y * B_Kᵀ = (γ ^ 2)⁻¹ • Y`, then `Y = 0`. -/
theorem eq_zero_of_conj_eq_inv_sq_smul
    {a k : ℕ} {F K : Type*} [Field F] [Finite F] [Field K] [Algebra F K]
    (ha : a = 2 ^ k) (hk : 1 ≤ k)
    (B : Matrix (Fin a) (Fin a) F) (hB : HasUnitColSums B)
    (γ : K) (hγ : (minpoly F (γ ^ 2)).natDegree = a)
    (Y : Matrix (Fin a) (Fin a) K)
    (hconj : B.map (algebraMap F K) * Y * (B.map (algebraMap F K)).transpose = (γ ^ 2)⁻¹ • Y) :
    Y = 0 := by
  let _ : Fintype F := Fintype.ofFinite F
  have ha_ge2 : 2 ≤ a := by
    rw [ha]
    calc
      2 = 2 ^ 1 := rfl
      _ ≤ 2 ^ k := Nat.pow_le_pow_right (by decide) hk
  by_contra hY_ne
  let L := AlgebraicClosure K
  obtain ⟨lam₁, lam₂, hroot₁, hroot₂, hprod⟩ :=
    exists_charpoly_roots_mul_eq_of_conj_eq_smul B (γ ^ 2)⁻¹ Y hY_ne hconj
  obtain ⟨hint₁, hd₁_pos, hd₁_le⟩ :=
    minpoly_natDegree_le_pred_of_charpoly_root ha_ge2 B hB hroot₁
  obtain ⟨hint₂, hd₂_pos, hd₂_le⟩ :=
    minpoly_natDegree_le_pred_of_charpoly_root ha_ge2 B hB hroot₂
  let q := Fintype.card F
  let d₁ := (minpoly F lam₁).natDegree
  let d₂ := (minpoly F lam₂).natDegree
  let m := Nat.lcm d₁ d₂
  have hm_pos : 1 ≤ m := by
    have hm_ne : m ≠ 0 := Nat.lcm_ne_zero (by omega) (by omega)
    omega
  have hlam₁_fix : lam₁ ^ (q ^ m) = lam₁ :=
    pow_pow_eq_self_of_dvd (pow_card_pow_minpoly_natDegree_eq_self hint₁) (Nat.dvd_lcm_left d₁ d₂)
  have hlam₂_fix : lam₂ ^ (q ^ m) = lam₂ :=
    pow_pow_eq_self_of_dvd (pow_card_pow_minpoly_natDegree_eq_self hint₂) (Nat.dvd_lcm_right d₁ d₂)
  have hprod_fix : (algebraMap K L ((γ ^ 2)⁻¹)) ^ (q ^ m) = algebraMap K L ((γ ^ 2)⁻¹) := by
    rw [hprod, mul_pow, hlam₁_fix, hlam₂_fix]
  rw [← map_pow] at hprod_fix
  have hinv_fix : ((γ ^ 2)⁻¹) ^ (q ^ m) = (γ ^ 2)⁻¹ :=
    (RingHom.injective (algebraMap K L)) hprod_fix
  have hγ2_fix : (γ ^ 2) ^ (q ^ m) = γ ^ 2 := by
    have hinv2 := congr_arg Inv.inv hinv_fix
    rwa [← inv_pow, inv_inv] at hinv2
  have ha_dvd_m : a ∣ m :=
    minpoly_natDegree_dvd_of_pow_card_pow_eq_self ha_ge2 hm_pos hγ hγ2_fix
  rw [ha] at ha_dvd_m
  rcases two_pow_dvd_of_dvd_lcm ha_dvd_m with hdvd₁ | hdvd₂
  · have hle : 2 ^ k ≤ d₁ := Nat.le_of_dvd (by omega) hdvd₁
    omega
  · have hle : 2 ^ k ≤ d₂ := Nat.le_of_dvd (by omega) hdvd₂
    omega

/-- **Arbitrary-Field `a = 2` Obstruction Theorem:**
Over *any* field `F`, if `B : Matrix (Fin 2) (Fin 2) F` has unit column sums,
`γ ^ 2 ∉ Set.range (algebraMap F K)`, and `B_K * Y * B_Kᵀ = (γ ^ 2)⁻¹ • Y`, then `Y = 0`. -/
theorem eq_zero_of_conj_eq_inv_sq_smul_fin2
    {F K : Type*} [Field F] [Field K] [Algebra F K]
    (B : Matrix (Fin 2) (Fin 2) F) (hB : HasUnitColSums B)
    (γ : K) (hγ : γ ^ 2 ∉ Set.range (algebraMap F K))
    (Y : Matrix (Fin 2) (Fin 2) K)
    (hconj : B.map (algebraMap F K) * Y * (B.map (algebraMap F K)).transpose = (γ ^ 2)⁻¹ • Y) :
    Y = 0 := by
  by_contra hY_ne
  let L := AlgebraicClosure K
  obtain ⟨lam₁, lam₂, hroot₁, hroot₂, hprod⟩ :=
    exists_charpoly_roots_mul_eq_of_conj_eq_smul B (γ ^ 2)⁻¹ Y hY_ne hconj
  obtain ⟨c₁, rfl⟩ := mem_range_algebraMap_of_charpoly_root_fin2 B hB hroot₁
  obtain ⟨c₂, rfl⟩ := mem_range_algebraMap_of_charpoly_root_fin2 B hB hroot₂
  have hinv_eq : algebraMap K L ((γ ^ 2)⁻¹) = algebraMap K L (algebraMap F K (c₁ * c₂)) := by
    rw [hprod, ← map_mul, IsScalarTower.algebraMap_apply F K L]
  have hinv_K : (γ ^ 2)⁻¹ = algebraMap F K (c₁ * c₂) :=
    (RingHom.injective (algebraMap K L)) hinv_eq
  apply hγ
  refine ⟨(c₁ * c₂)⁻¹, ?_⟩
  rw [map_inv₀, ← hinv_K, inv_inv]

end TransposedParityMds
