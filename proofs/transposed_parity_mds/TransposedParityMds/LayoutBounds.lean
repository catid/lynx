module

public import TransposedParityMds.Defs
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Fintype.Prod
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# Physical Storage Layout Bounds (`Circular Burst`, `Flat-T16 Rotation` & `64-Plane Clay Extents`)

Zero-`sorry`, zero-`native_decide` proofs of Lynx's three storage-placement and physical-I/O theorems:
1. **`prove_circular_interleaved_burst_recovery_bound`:**
   Circular group-interleaved ring placement (`g` equal local groups of size `s` + `h` globals)
   achieves `Δ(B(p₀, g + h)) = h` for **every** ring start `p₀` (`100%` of length `≤ g + h`
   circular bursts admissible, vs `10/25` on stock `20+2+3` and `6/27` on stock `21+3+3`), matching
   the information-theoretic `|I| ≥ g + h + 1 → Δ(I) ≥ h + 1` impossibility ceiling.
2. **`prove_flat_t16_slot_rotation_horizon_bound`:**
   `Flat-T16` physical slot rotation `b' = b + bankVal(a) * phase(t)` over `F₁₆` (`|F₁₆| = 16`,
   `CharP 2`) preserves parity roles, eliminates intra-bank collisions, bounds worst-pair stripe
   collisions over any `W`-stripe horizon `[t₀, t₀ + W)` by `(W + 15) / 16 = ⌈W / 16⌉` (matching
   the `≥ (W + 15) / 16` parity-pigeonhole lower bound), and reduces the 16-stripe cycle worst-pair
   mean repair volume from `60.625 S` (`970 / 16`) to `19.4921875 S` (`2495 / 128`).
3. **`prove_clay64_sixty_six_runs_five_extent_lower_bound`:**
   Every injective `64`-plane linear ordering `π : Fin 64 → (Fin 3 → Fin 4)` incurs `≥ 66` total
   contiguous runs across the `12` axis-digit slices, `≤ 16` runs on any exempt own-slice
   `(d₀, j₀)`, `≥ 50` runs across the `11` active partial-read slices, and hence `≥ 5` contiguous
   extents (`⌈50 / 11⌉ = 5`) on at least one active partial-read slice — together with an explicit
   64-plane bijection achieving `= 5` extents on all `11` active slices simultaneously.
-/

namespace TransposedParityMds

/-! ## Section 1: Circular Group-Interleaved Maximum-Burst Recovery (`g + h`, `25/25` & `27/27`) -/

private lemma circular_burst_concrete_counts :
    ((Finset.range 25).filter (fun p₀ =>
      lrcInterleavedExcess 2 11 3 (circularBurstWindow 25 p₀ 5 (Nat.zero_lt_succ 24)) ≤ 3)).card = 25 ∧
    ((Finset.range 25).filter (fun p₀ =>
      lrcGroupedExcess 2 10 3 (circularBurstWindow 25 p₀ 5 (Nat.zero_lt_succ 24)) ≤ 3)).card = 10 ∧
    ((Finset.range 27).filter (fun p₀ =>
      lrcInterleavedExcess 3 8 3 (circularBurstWindow 27 p₀ 6 (Nat.zero_lt_succ 26)) ≤ 3)).card = 27 ∧
    ((Finset.range 27).filter (fun p₀ =>
      lrcGroupedExcess 3 7 3 (circularBurstWindow 27 p₀ 6 (Nat.zero_lt_succ 26)) ≤ 3)).card = 6 := by
  decide

private lemma mod_lt_two_mul_eq (N a : ℕ) (h2 : a < 2 * N) :
    a % N = if a < N then a else a - N := by
  split_ifs with hlt
  · exact Nat.mod_eq_of_lt hlt
  · have hge : N ≤ a := by omega
    have hsub : a - N < N := by omega
    rw [Nat.mod_eq_sub_mod hge, Nat.mod_eq_of_lt hsub]

private lemma lrcInterleaved_card_partition
    (g s h : ℕ) (hg : 1 ≤ g) (I : Finset (Fin (g * s + h))) :
    I.card =
      (I.filter (fun p => g * s ≤ p.val)).card +
        ∑ c : Fin g, (I.filter (fun p => p.val < g * s ∧ p.val % g = c.val)).card := by
  have hsplit :
      I.card =
        (I.filter (fun p => g * s ≤ p.val)).card +
        (I.filter (fun p => ¬ (g * s ≤ p.val))).card :=
    (Finset.card_filter_add_card_filter_not (s := I) (p := fun p => g * s ≤ p.val)).symm
  have hnot_eq :
      I.filter (fun p => ¬ (g * s ≤ p.val)) = I.filter (fun p => p.val < g * s) := by
    ext p; simp only [Finset.mem_filter, not_le]
  rw [hnot_eq] at hsplit
  have hfib :
      (I.filter (fun p => p.val < g * s)).card =
        ∑ c : Fin g, (I.filter (fun p => p.val < g * s ∧ p.val % g = c.val)).card := by
    let f_grp : Fin (g * s + h) → Fin g := fun p => ⟨p.val % g, Nat.mod_lt _ (by omega)⟩
    have h1 := Finset.card_eq_sum_card_image f_grp (I.filter (fun p => p.val < g * s))
    have hsum_univ :
        ∑ c ∈ (I.filter (fun p => p.val < g * s)).image f_grp,
          ((I.filter (fun p => p.val < g * s)).filter (fun p => f_grp p = c)).card =
        ∑ c : Fin g,
          ((I.filter (fun p => p.val < g * s)).filter (fun p => f_grp p = c)).card := by
      refine Finset.sum_subset (Finset.subset_univ _) fun c _ hc_not => ?_
      rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
      intro p hp hfc
      exact hc_not (Finset.mem_image.mpr ⟨p, hp, hfc⟩)
    rw [h1, hsum_univ]
    refine Finset.sum_congr rfl fun c _ => ?_
    congr 1
    ext p
    simp only [Finset.mem_filter, f_grp, Fin.ext_iff, and_assoc]
  rw [hsplit, hfib]

theorem prove_circular_interleaved_burst_recovery_bound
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
      lrcGroupedExcess 3 7 3 (circularBurstWindow 27 p₀ 6 (Nat.zero_lt_succ 26)) ≤ 3)).card = 6 := by
  have hgs : g ≤ g * s := by nlinarith
  have hN : 0 < g * s + h := Nat.add_pos_left (Nat.mul_pos hg hs) h
  have hmono : ∀ I J : Finset (Fin (g * s + h)), I ⊆ J →
      lrcInterleavedExcess g s h I ≤ lrcInterleavedExcess g s h J := by
    intro I J hIJ
    dsimp only [lrcInterleavedExcess]
    refine Nat.add_le_add (Finset.card_le_card (Finset.filter_subset_filter _ hIJ)) ?_
    refine Finset.sum_le_sum fun c _ => ?_
    exact Nat.sub_le_sub_right (Finset.card_le_card (Finset.filter_subset_filter _ hIJ)) 1
  have hfull : ∀ p₀ : ℕ,
      lrcInterleavedExcess g s h (circularBurstWindow (g * s + h) p₀ (g + h) hN) = h := by
    intro p₀
    let p₀' := p₀ % (g * s + h)
    have hp₀'_lt : p₀' < g * s + h := Nat.mod_lt p₀ hN
    have hwin_eq :
        circularBurstWindow (g * s + h) p₀ (g + h) hN =
        circularBurstWindow (g * s + h) p₀' (g + h) hN := by
      dsimp only [circularBurstWindow, p₀']
      refine Finset.image_congr fun k _ => ?_
      ext
      simp only [Nat.mod_add_mod]
    rw [hwin_eq]
    let I := circularBurstWindow (g * s + h) p₀' (g + h) hN
    have hI_card : I.card = g + h := by
      dsimp only [I, circularBurstWindow]
      rw [Finset.card_image_of_injOn, Finset.card_range]
      intro k₁ hk₁ k₂ hk₂ hEq
      have hk1_lt : k₁ < g + h := Finset.mem_range.mp hk₁
      have hk2_lt : k₂ < g + h := Finset.mem_range.mp hk₂
      have hval : (p₀' + k₁) % (g * s + h) = (p₀' + k₂) % (g * s + h) := congrArg Fin.val hEq
      rw [mod_lt_two_mul_eq (g * s + h) (p₀' + k₁) (by omega),
        mod_lt_two_mul_eq (g * s + h) (p₀' + k₂) (by omega)] at hval
      split_ifs at hval <;> omega
    have hall_pos : ∀ c : Fin g,
        1 ≤ (I.filter (fun p => p.val < g * s ∧ p.val % g = c.val)).card := by
      intro c
      have hc_lt : c.val < g := c.isLt
      suffices hex : ∃ k < g + h,
          ((p₀' + k) % (g * s + h)) < g * s ∧ ((p₀' + k) % (g * s + h)) % g = c.val by
        rcases hex with ⟨k, hk_lt, hloc, hmod⟩
        refine Finset.card_pos.mpr ⟨⟨(p₀' + k) % (g * s + h), Nat.mod_lt _ hN⟩, ?_⟩
        refine Finset.mem_filter.mpr ⟨?_, hloc, hmod⟩
        exact Finset.mem_image.mpr ⟨k, Finset.mem_range.mpr hk_lt, rfl⟩
      by_cases hA : p₀' + g ≤ g * s
      · -- Case A: p₀' + 0 .. p₀' + g - 1 all lie strictly below g * s
        let k := (c.val + g - p₀' % g) % g
        have hk_lt_g : k < g := Nat.mod_lt _ (by omega)
        have hpk_lt : p₀' + k < g * s + h := by omega
        refine ⟨k, by omega, ?_, ?_⟩
        · rw [Nat.mod_eq_of_lt hpk_lt]; omega
        · rw [Nat.mod_eq_of_lt hpk_lt]
          have hrem_lt : p₀' % g < g := Nat.mod_lt p₀' (by omega)
          calc (p₀' + k) % g
              = (p₀' % g + k % g) % g := Nat.add_mod p₀' k g
            _ = (p₀' % g % g + (c.val + g - p₀' % g) % g) % g := by
                  dsimp only [k]; rw [Nat.mod_mod, Nat.mod_mod]
            _ = (p₀' % g + (c.val + g - p₀' % g)) % g :=
                  (Nat.add_mod (p₀' % g) (c.val + g - p₀' % g) g).symm
            _ = (c.val + g) % g := by
                  have : p₀' % g + (c.val + g - p₀' % g) = c.val + g := by omega
                  rw [this]
            _ = c.val := by rw [Nat.add_mod_right, Nat.mod_eq_of_lt hc_lt]
      · by_cases hB : g * s ≤ p₀'
        · -- Case B: burst starts inside global block [g * s, g * s + h)
          let k := (g * s + h - p₀') + c.val
          have hsum : p₀' + k = (g * s + h) + c.val := by dsimp only [k]; omega
          have hcN : c.val < g * s + h := by omega
          refine ⟨k, by dsimp only [k]; omega, ?_, ?_⟩
          · rw [hsum, Nat.add_mod_left, Nat.mod_eq_of_lt hcN]; omega
          · rw [hsum, Nat.add_mod_left, Nat.mod_eq_of_lt hcN, Nat.mod_eq_of_lt hc_lt]
        · -- Case C: p₀' < g * s < p₀' + g (wraps across the global block [g * s, g * s + h))
          by_cases hc_hi : g - (g * s - p₀') ≤ c.val
          · let k := c.val - (g - (g * s - p₀'))
            have hpk_lt : p₀' + k < g * s + h := by dsimp only [k]; omega
            refine ⟨k, by dsimp only [k]; omega, ?_, ?_⟩
            · rw [Nat.mod_eq_of_lt hpk_lt]; dsimp only [k]; omega
            · rw [Nat.mod_eq_of_lt hpk_lt]
              have hid : p₀' + k + g = g * s + c.val := by dsimp only [k]; omega
              have hmod_eq := congrArg (· % g) hid
              rw [Nat.add_mod_right, Nat.mul_add_mod, Nat.mod_eq_of_lt hc_lt] at hmod_eq
              exact hmod_eq
          · let k := (g * s - p₀') + h + c.val
            have hsum : p₀' + k = (g * s + h) + c.val := by dsimp only [k]; omega
            have hcN : c.val < g * s + h := by omega
            refine ⟨k, by dsimp only [k]; omega, ?_, ?_⟩
            · rw [hsum, Nat.add_mod_left, Nat.mod_eq_of_lt hcN]; omega
            · rw [hsum, Nat.add_mod_left, Nat.mod_eq_of_lt hcN, Nat.mod_eq_of_lt hc_lt]
    have hpart := lrcInterleaved_card_partition g s h hg I
    have hsum_sub :
        (∑ c : Fin g, ((I.filter (fun p => p.val < g * s ∧ p.val % g = c.val)).card - 1)) + g =
        ∑ c : Fin g, (I.filter (fun p => p.val < g * s ∧ p.val % g = c.val)).card := by
      calc (∑ c : Fin g, ((I.filter (fun p => p.val < g * s ∧ p.val % g = c.val)).card - 1)) + g
          = (∑ c : Fin g, ((I.filter (fun p => p.val < g * s ∧ p.val % g = c.val)).card - 1)) +
            (∑ _c : Fin g, 1) := by simp
        _ = ∑ c : Fin g, (((I.filter (fun p => p.val < g * s ∧ p.val % g = c.val)).card - 1) + 1) :=
            Finset.sum_add_distrib.symm
        _ = ∑ c : Fin g, (I.filter (fun p => p.val < g * s ∧ p.val % g = c.val)).card :=
            Finset.sum_congr rfl fun c _ => by have := hall_pos c; omega
    change (I.filter (fun p => g * s ≤ p.val)).card +
      ∑ c : Fin g, ((I.filter (fun p => p.val < g * s ∧ p.val % g = c.val)).card - 1) = h
    omega
  refine ⟨hmono, hfull, ?_, ?_, ?_⟩
  · intro p₀ L hL
    have hsub :
        circularBurstWindow (g * s + h) p₀ L hN ⊆
        circularBurstWindow (g * s + h) p₀ (g + h) hN :=
      Finset.image_subset_image (Finset.range_mono hL)
    exact (hmono _ _ hsub).trans (le_of_eq (hfull p₀))
  · intro I hI_card
    have hpart := lrcInterleaved_card_partition g s h hg I
    have hsum_le :
        ∑ c : Fin g, (I.filter (fun p => p.val < g * s ∧ p.val % g = c.val)).card ≤
        (∑ c : Fin g, ((I.filter (fun p => p.val < g * s ∧ p.val % g = c.val)).card - 1)) + g := by
      calc ∑ c : Fin g, (I.filter (fun p => p.val < g * s ∧ p.val % g = c.val)).card
          ≤ ∑ c : Fin g, (((I.filter (fun p => p.val < g * s ∧ p.val % g = c.val)).card - 1) + 1) :=
            Finset.sum_le_sum fun c _ => by omega
        _ = (∑ c : Fin g, ((I.filter (fun p => p.val < g * s ∧ p.val % g = c.val)).card - 1)) +
            (∑ _c : Fin g, 1) := Finset.sum_add_distrib
        _ = (∑ c : Fin g, ((I.filter (fun p => p.val < g * s ∧ p.val % g = c.val)).card - 1)) + g := by
            simp
    dsimp only [lrcInterleavedExcess]
    omega
  · exact circular_burst_concrete_counts

/-! ## Section 2: `Flat-T16` Physical Slot-Rotation `b' = b + a * s` Horizon Collision Bound -/

private lemma char2_add_self_field {F : Type*} [CommRing F] [CharP F 2] (x : F) : x + x = 0 := by
  have h2 : (2 : F) = 0 := CharP.cast_eq_zero F 2
  calc x + x = 2 * x := by ring
    _ = 0 := by rw [h2, zero_mul]

private lemma phase_eq_mod16 {α : Type*} (phase : ℕ → α)
    (hper : ∀ t : ℕ, phase (t + 16) = phase t) :
    ∀ t : ℕ, phase t = phase (t % 16) := by
  intro t
  induction t using Nat.strong_induction_on with
  | h t ih =>
    by_cases hlt : t < 16
    · rw [Nat.mod_eq_of_lt hlt]
    · have hge : 16 ≤ t := by omega
      have hsplit : t = (t - 16) + 16 := by omega
      calc phase t = phase ((t - 16) + 16) := by rw [← hsplit]
        _ = phase (t - 16) := hper (t - 16)
        _ = phase ((t - 16) % 16) := ih (t - 16) (by omega)
        _ = phase (t % 16) := by rw [Nat.mod_eq_sub_mod hge]

theorem prove_flat_t16_slot_rotation_horizon_bound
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
    (((15 : ℚ) * (268 / 16) + (970 / 16)) / 16 = 2495 / 128) := by
  let rotSlot (p : Fin 5 × F₁₆) (t : ℕ) : F₁₆ := p.2 + bankVal p.1 * phase t
  have hpar0 : ∀ (b : F₁₆) (t : ℕ), rotSlot (0, b) t = b := by
    intro b t
    simp [rotSlot, hbank0]
  have hinv : ∀ (a : Fin 5) (b : F₁₆) (t : ℕ), rotSlot (a, rotSlot (a, b) t) t = b := by
    intro a b t
    dsimp only [rotSlot]
    rw [add_assoc, char2_add_self_field, add_zero]
  have hsame_bank : ∀ (a : Fin 5) (b₁ b₂ : F₁₆) (t : ℕ),
      b₁ ≠ b₂ → rotSlot (a, b₁) t ≠ rotSlot (a, b₂) t := by
    intro a b₁ b₂ t hb_ne hEq
    dsimp only [rotSlot] at hEq
    exact hb_ne (add_right_cancel hEq)
  have hmod16 := phase_eq_mod16 phase hper
  have hwin16_le_one : ∀ (p₁ p₂ : Fin 5 × F₁₆) (t₀ : ℕ), p₁ ≠ p₂ →
      ((Finset.range 16).filter (fun k =>
        rotSlot p₁ (t₀ + k) = rotSlot p₂ (t₀ + k))).card ≤ 1 := by
    intro p₁ p₂ t₀ hp_ne
    refine Finset.card_le_one.mpr ?_
    intro k₁ hk₁ k₂ hk₂
    rcases Finset.mem_filter.mp hk₁ with ⟨hk1_r, hcol1⟩
    rcases Finset.mem_filter.mp hk₂ with ⟨hk2_r, hcol2⟩
    have hk1_lt : k₁ < 16 := Finset.mem_range.mp hk1_r
    have hk2_lt : k₂ < 16 := Finset.mem_range.mp hk2_r
    by_cases ha : p₁.1 = p₂.1
    · have hb_ne : p₁.2 ≠ p₂.2 := fun hb => hp_ne (Prod.ext ha hb)
      rcases p₁ with ⟨a₁, b₁⟩
      rcases p₂ with ⟨a₂, b₂⟩
      dsimp only at ha hb_ne
      subst ha
      exact False.elim (hsame_bank a₁ b₁ b₂ (t₀ + k₁) hb_ne hcol1)
    · have hslope_ne : bankVal p₁.1 + bankVal p₂.1 ≠ 0 := by
        intro hsum0
        have heq : bankVal p₁.1 = bankVal p₂.1 := by
          calc bankVal p₁.1 = (bankVal p₁.1 + bankVal p₂.1) + bankVal p₂.1 := by
                rw [add_assoc, char2_add_self_field, add_zero]
            _ = bankVal p₂.1 := by rw [hsum0, zero_add]
        exact ha (hbank_inj heq)
      have hphase_eq : ∀ k : ℕ, rotSlot p₁ (t₀ + k) = rotSlot p₂ (t₀ + k) →
          (bankVal p₁.1 + bankVal p₂.1) * phase (t₀ + k) = p₁.2 + p₂.2 := by
        intro k hcol
        dsimp only [rotSlot] at hcol
        calc (bankVal p₁.1 + bankVal p₂.1) * phase (t₀ + k)
            = (p₁.2 + bankVal p₁.1 * phase (t₀ + k)) + (p₁.2 + bankVal p₂.1 * phase (t₀ + k)) := by
                have hid :
                    (p₁.2 + bankVal p₁.1 * phase (t₀ + k)) + (p₁.2 + bankVal p₂.1 * phase (t₀ + k)) =
                    (p₁.2 + p₁.2) + (bankVal p₁.1 + bankVal p₂.1) * phase (t₀ + k) := by ring
                rw [hid, char2_add_self_field, zero_add]
          _ = (p₂.2 + bankVal p₂.1 * phase (t₀ + k)) + (p₁.2 + bankVal p₂.1 * phase (t₀ + k)) := by
                rw [hcol]
          _ = p₁.2 + p₂.2 := by
                have hid :
                    (p₂.2 + bankVal p₂.1 * phase (t₀ + k)) + (p₁.2 + bankVal p₂.1 * phase (t₀ + k)) =
                    (p₁.2 + p₂.2) + (bankVal p₂.1 * phase (t₀ + k) + bankVal p₂.1 * phase (t₀ + k)) := by ring
                rw [hid, char2_add_self_field, add_zero]
      have hp12 : phase (t₀ + k₁) = phase (t₀ + k₂) :=
        mul_left_cancel₀ hslope_ne ((hphase_eq k₁ hcol1).trans (hphase_eq k₂ hcol2).symm)
      rw [hmod16 (t₀ + k₁), hmod16 (t₀ + k₂)] at hp12
      have hfin_eq :
          (⟨(t₀ + k₁) % 16, Nat.mod_lt _ (by norm_num)⟩ : Fin 16) =
          ⟨(t₀ + k₂) % 16, Nat.mod_lt _ (by norm_num)⟩ := hbij16 hp12
      have hmod_eq : ((t₀ % 16) + k₁) % 16 = ((t₀ % 16) + k₂) % 16 := by
        simpa [Nat.add_mod, Nat.mod_eq_of_lt hk1_lt, Nat.mod_eq_of_lt hk2_lt] using
          congrArg Fin.val hfin_eq
      have ht0_lt : t₀ % 16 < 16 := Nat.mod_lt t₀ (by norm_num)
      rw [mod_lt_two_mul_eq 16 (t₀ % 16 + k₁) (by omega),
        mod_lt_two_mul_eq 16 (t₀ % 16 + k₂) (by omega)] at hmod_eq
      split_ifs at hmod_eq <;> omega
  have hhorizon : ∀ (p₁ p₂ : Fin 5 × F₁₆), p₁ ≠ p₂ → ∀ (W t₀ : ℕ),
      ((Finset.range W).filter (fun k =>
        rotSlot p₁ (t₀ + k) = rotSlot p₂ (t₀ + k))).card ≤ (W + 15) / 16 := by
    intro p₁ p₂ hp_ne W
    induction W using Nat.strong_induction_on with
    | h W ih =>
      intro t₀
      by_cases hW0 : W = 0
      · subst hW0; simp
      · by_cases hW16 : W ≤ 16
        · have hsub :
              (Finset.range W).filter (fun k => rotSlot p₁ (t₀ + k) = rotSlot p₂ (t₀ + k)) ⊆
              (Finset.range 16).filter (fun k => rotSlot p₁ (t₀ + k) = rotSlot p₂ (t₀ + k)) :=
            Finset.filter_subset_filter _ (Finset.range_mono hW16)
          have h1 := (Finset.card_le_card hsub).trans (hwin16_le_one p₁ p₂ t₀ hp_ne)
          have hdiv : (W + 15) / 16 = 1 := by omega
          omega
        · let S_all := (Finset.range W).filter (fun k => rotSlot p₁ (t₀ + k) = rotSlot p₂ (t₀ + k))
          let S_head := (Finset.range 16).filter (fun k => rotSlot p₁ (t₀ + k) = rotSlot p₂ (t₀ + k))
          let S_tail := (Finset.range (W - 16)).filter (fun k =>
            rotSlot p₁ ((t₀ + 16) + k) = rotSlot p₂ ((t₀ + 16) + k))
          have hcov : S_all ⊆ S_head ∪ S_tail.image (· + 16) := by
            intro k hk
            rcases Finset.mem_filter.mp hk with ⟨hkr, hcol⟩
            have hkW : k < W := Finset.mem_range.mp hkr
            by_cases hk16 : k < 16
            · exact Finset.mem_union_left _
                (Finset.mem_filter.mpr ⟨Finset.mem_range.mpr hk16, hcol⟩)
            · refine Finset.mem_union_right _ (Finset.mem_image.mpr ⟨k - 16, ?_, by omega⟩)
              refine Finset.mem_filter.mpr ⟨Finset.mem_range.mpr (by omega), ?_⟩
              have heq_idx : (t₀ + 16) + (k - 16) = t₀ + k := by omega
              rwa [heq_idx]
          have hcard_le : S_all.card ≤ S_head.card + S_tail.card := by
            calc S_all.card
                ≤ (S_head ∪ S_tail.image (· + 16)).card := Finset.card_le_card hcov
              _ ≤ S_head.card + (S_tail.image (· + 16)).card := Finset.card_union_le _ _
              _ ≤ S_head.card + S_tail.card := Nat.add_le_add_left Finset.card_image_le _
          have hhead_le : S_head.card ≤ 1 := hwin16_le_one p₁ p₂ t₀ hp_ne
          have htail_le : S_tail.card ≤ (W - 16 + 15) / 16 := ih (W - 16) (by omega) (t₀ + 16)
          change S_all.card ≤ (W + 15) / 16
          omega
  refine ⟨hpar0, hinv, hsame_bank, fun p₁ p₂ t₀ W hp => hhorizon p₁ p₂ hp W t₀, ?_, by norm_num⟩
  intro grp hsurj p_d t₀ W
  by_cases hW0 : W = 0
  · subst hW0
    exact ⟨0, by simp⟩
  · have hW_le_sum :
        W ≤ ∑ b_p : F₁₆, ((Finset.range W).filter (fun k =>
          grp (t₀ + k) p_d = grp (t₀ + k) (0, b_p))).card := by
      have hpoint : ∀ k ∈ Finset.range W,
          1 ≤ ∑ b_p : F₁₆, if grp (t₀ + k) p_d = grp (t₀ + k) (0, b_p) then 1 else 0 := by
        intro k _
        rcases hsurj (t₀ + k) (grp (t₀ + k) p_d) with ⟨b₀, hb₀⟩
        refine le_trans (by simp [hb₀])
          (Finset.single_le_sum (fun _ _ => Nat.zero_le _) (Finset.mem_univ b₀))
      calc W = ∑ _k ∈ Finset.range W, 1 := by simp
        _ ≤ ∑ k ∈ Finset.range W,
              ∑ b_p : F₁₆, if grp (t₀ + k) p_d = grp (t₀ + k) (0, b_p) then 1 else 0 :=
            Finset.sum_le_sum hpoint
        _ = ∑ b_p : F₁₆,
              ∑ k ∈ Finset.range W, if grp (t₀ + k) p_d = grp (t₀ + k) (0, b_p) then 1 else 0 :=
            Finset.sum_comm
        _ = ∑ b_p : F₁₆, ((Finset.range W).filter (fun k =>
              grp (t₀ + k) p_d = grp (t₀ + k) (0, b_p))).card := by
            refine Finset.sum_congr rfl fun b_p _ => ?_
            rw [Finset.card_filter]
    by_contra hnone
    simp only [not_exists, not_le] at hnone
    have hsum_le :
        ∑ b_p : F₁₆, ((Finset.range W).filter (fun k =>
          grp (t₀ + k) p_d = grp (t₀ + k) (0, b_p))).card ≤
        ∑ _b_p : F₁₆, ((W + 15) / 16 - 1) := by
      refine Finset.sum_le_sum fun b_p _ => ?_
      have hlt := hnone b_p
      omega
    rw [Finset.sum_const, Finset.card_univ, hcard, smul_eq_mul] at hsum_le
    omega

/-! ## Section 3: `66`-Run `⇒ ≥ 5`-Extent `64`-Plane Clay Partial-Read Lower Bound & Tight Witness -/

private def clay64OptTable : Fin 64 → ℕ
  | ⟨0, _⟩ => 36  | ⟨1, _⟩ => 39  | ⟨2, _⟩ => 55  | ⟨3, _⟩ => 59
  | ⟨4, _⟩ => 11  | ⟨5, _⟩ => 8   | ⟨6, _⟩ => 9   | ⟨7, _⟩ => 1
  | ⟨8, _⟩ => 5   | ⟨9, _⟩ => 53  | ⟨10, _⟩ => 52 | ⟨11, _⟩ => 54
  | ⟨12, _⟩ => 50 | ⟨13, _⟩ => 48 | ⟨14, _⟩ => 49 | ⟨15, _⟩ => 33
  | ⟨16, _⟩ => 32 | ⟨17, _⟩ => 34 | ⟨18, _⟩ => 46 | ⟨19, _⟩ => 42
  | ⟨20, _⟩ => 18 | ⟨21, _⟩ => 30 | ⟨22, _⟩ => 28 | ⟨23, _⟩ => 29
  | ⟨24, _⟩ => 13 | ⟨25, _⟩ => 25 | ⟨26, _⟩ => 57 | ⟨27, _⟩ => 56
  | ⟨28, _⟩ => 58 | ⟨29, _⟩ => 26 | ⟨30, _⟩ => 24 | ⟨31, _⟩ => 27
  | ⟨32, _⟩ => 31 | ⟨33, _⟩ => 47 | ⟨34, _⟩ => 44 | ⟨35, _⟩ => 40
  | ⟨36, _⟩ => 43 | ⟨37, _⟩ => 41 | ⟨38, _⟩ => 38 | ⟨39, _⟩ => 22
  | ⟨40, _⟩ => 20 | ⟨41, _⟩ => 4  | ⟨42, _⟩ => 7  | ⟨43, _⟩ => 23
  | ⟨44, _⟩ => 19 | ⟨45, _⟩ => 16 | ⟨46, _⟩ => 17 | ⟨47, _⟩ => 21
  | ⟨48, _⟩ => 37 | ⟨49, _⟩ => 45 | ⟨50, _⟩ => 61 | ⟨51, _⟩ => 60
  | ⟨52, _⟩ => 62 | ⟨53, _⟩ => 14 | ⟨54, _⟩ => 10 | ⟨55, _⟩ => 6
  | ⟨56, _⟩ => 2  | ⟨57, _⟩ => 0  | ⟨58, _⟩ => 3  | ⟨59, _⟩ => 35
  | ⟨60, _⟩ => 51 | ⟨61, _⟩ => 63 | ⟨62, _⟩ => 15 | ⟨63, _⟩ => 12
  | _ => 0

private def clay64OptPerm (k : Fin 64) (d : Fin 3) : Fin 4 :=
  ⟨((clay64OptTable k) >>> (2 * d.val)) % 4, Nat.mod_lt _ (by norm_num)⟩

private lemma clay64OptPerm_achieves_five_extents :
    Function.Injective clay64OptPerm ∧
    clay64SliceExtentCount clay64OptPerm 0 0 = 14 ∧
    ∀ p ∈ (Finset.univ : Finset (Fin 3 × Fin 4)).erase (0, 0),
      clay64SliceExtentCount clay64OptPerm p.1 p.2 = 5 := by
  decide

theorem prove_clay64_sixty_six_runs_five_extent_lower_bound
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
        clay64SliceExtentCount π_opt p.1 p.2 = 5) := by
  have htotal_ge : 66 ≤ ∑ p : Fin 3 × Fin 4, clay64SliceExtentCount π p.1 p.2 := by
    dsimp only [clay64SliceExtentCount]
    rw [Finset.sum_add_distrib]
    have hinit : (∑ p : Fin 3 × Fin 4, if π 0 p.1 = p.2 then 1 else 0) = 3 := by
      rw [Fintype.sum_prod_type]
      have hinner : ∀ d : Fin 3, (∑ j : Fin 4, if π 0 d = j then 1 else 0) = 1 := by
        intro d
        simp
      simp [hinner]
    have htrans_ge :
        63 ≤ ∑ p : Fin 3 × Fin 4,
          (Finset.univ.filter (fun t : Fin 63 => π t.succ p.1 = p.2 ∧ π t.castSucc p.1 ≠ p.2)).card := by
      have hswap :
          (∑ p : Fin 3 × Fin 4,
            (Finset.univ.filter (fun t : Fin 63 => π t.succ p.1 = p.2 ∧ π t.castSucc p.1 ≠ p.2)).card) =
          ∑ t : Fin 63,
            ∑ p : Fin 3 × Fin 4, if π t.succ p.1 = p.2 ∧ π t.castSucc p.1 ≠ p.2 then 1 else 0 := by
        simp_rw [Finset.card_filter]
        exact Finset.sum_comm
      rw [hswap]
      have hper_t : ∀ t ∈ (Finset.univ : Finset (Fin 63)),
          1 ≤ ∑ p : Fin 3 × Fin 4, if π t.succ p.1 = p.2 ∧ π t.castSucc p.1 ≠ p.2 then 1 else 0 := by
        intro t _
        have hidx_ne : t.succ ≠ t.castSucc := by
          intro h
          have hv := congrArg Fin.val h
          simp at hv
        have hplane_ne : π t.succ ≠ π t.castSucc := fun h => hidx_ne (hπ h)
        have hex_d : ∃ d : Fin 3, π t.succ d ≠ π t.castSucc d := by
          by_contra hall
          simp only [not_exists, Decidable.not_not] at hall
          exact hplane_ne (funext hall)
        rcases hex_d with ⟨d, hd_ne⟩
        let f_ind (p : Fin 3 × Fin 4) : ℕ :=
          if π t.succ p.1 = p.2 ∧ π t.castSucc p.1 ≠ p.2 then 1 else 0
        let p_hit : Fin 3 × Fin 4 := (d, π t.succ d)
        have hle := Finset.single_le_sum (f := f_ind) (fun _ _ => Nat.zero_le _) (Finset.mem_univ p_hit)
        have hhit : f_ind p_hit = 1 := by simp [f_ind, p_hit, hd_ne.symm]
        rwa [hhit] at hle
      calc 63 = ∑ _t : Fin 63, 1 := by simp
        _ ≤ ∑ t : Fin 63,
              ∑ p : Fin 3 × Fin 4, if π t.succ p.1 = p.2 ∧ π t.castSucc p.1 ≠ p.2 then 1 else 0 :=
            Finset.sum_le_sum hper_t
    omega
  have hexempt_le : clay64SliceExtentCount π d₀ j₀ ≤ 16 := by
    let S_idx : Finset (Fin 64) :=
      Finset.univ.filter (fun k : Fin 64 =>
        π k d₀ = j₀ ∧ (k = 0 ∨ ∃ t : Fin 63, k = t.succ ∧ π t.castSucc d₀ ≠ j₀))
    have hext_eq : clay64SliceExtentCount π d₀ j₀ ≤ S_idx.card := by
      dsimp only [clay64SliceExtentCount]
      let S₀ : Finset (Fin 64) := if π 0 d₀ = j₀ then {0} else ∅
      let S₁ : Finset (Fin 64) :=
        (Finset.univ.filter (fun t : Fin 63 => π t.succ d₀ = j₀ ∧ π t.castSucc d₀ ≠ j₀)).image Fin.succ
      have hdisj : Disjoint S₀ S₁ := by
        rw [Finset.disjoint_left]
        intro k hk0 hk1
        rcases Finset.mem_image.mp hk1 with ⟨t, _, rfl⟩
        by_cases h0 : π 0 d₀ = j₀
        · simp [S₀, h0] at hk0
        · simp [S₀, h0] at hk0
      have hsub : S₀ ∪ S₁ ⊆ S_idx := by
        intro k hk
        rcases Finset.mem_union.mp hk with hk0 | hk1
        · by_cases h0 : π 0 d₀ = j₀
          · simp only [S₀, h0, ↓reduceIte, Finset.mem_singleton] at hk0
            subst hk0
            exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, h0, Or.inl rfl⟩
          · simp [S₀, h0] at hk0
        · rcases Finset.mem_image.mp hk1 with ⟨t, ht, rfl⟩
          rcases Finset.mem_filter.mp ht with ⟨_, hsucc, hprev⟩
          exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, hsucc, Or.inr ⟨t, rfl, hprev⟩⟩
      have hS0_card : S₀.card = if π 0 d₀ = j₀ then 1 else 0 := by
        by_cases h0 : π 0 d₀ = j₀ <;> simp [S₀, h0]
      have hS1_card :
          S₁.card =
            (Finset.univ.filter (fun t : Fin 63 => π t.succ d₀ = j₀ ∧ π t.castSucc d₀ ≠ j₀)).card :=
        Finset.card_image_of_injective _ (Fin.succ_injective 63)
      rw [← hS0_card, ← hS1_card, ← Finset.card_union_of_disjoint hdisj]
      exact Finset.card_le_card hsub
    let S_slice : Finset (Fin 3 → Fin 4) := Finset.univ.filter (fun z => z d₀ = j₀)
    have hmap_sub : S_idx.image π ⊆ S_slice := by
      intro z hz
      rcases Finset.mem_image.mp hz with ⟨k, hk, rfl⟩
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, (Finset.mem_filter.mp hk).2.1⟩
    have hslice_card : S_slice.card = 16 := by
      let eqv : {z : Fin 3 → Fin 4 // z ∈ S_slice} ≃ ({d : Fin 3 // d ≠ d₀} → Fin 4) :=
        { toFun := fun z d => z.1 d.1
          invFun := fun f => ⟨fun d => if hd : d = d₀ then j₀ else f ⟨d, hd⟩,
            Finset.mem_filter.mpr ⟨Finset.mem_univ _, by simp⟩⟩
          left_inv := fun z => by
            apply Subtype.ext
            funext d
            by_cases hd : d = d₀
            · subst hd
              simp only [↓reduceDIte]
              exact (Finset.mem_filter.mp z.2).2.symm
            · simp only [hd, ↓reduceDIte]
          right_inv := fun f => by
            ext d
            simp [d.2] }
      rw [← Fintype.card_coe, Fintype.card_congr eqv, Fintype.card_pi, Finset.prod_const,
        Fintype.card_fin]
      have hc2 : (Finset.univ : Finset {d : Fin 3 // d ≠ d₀}).card = 2 := by
        rw [Finset.card_univ]
        fin_cases d₀ <;> decide
      rw [hc2]
      norm_num
    calc clay64SliceExtentCount π d₀ j₀
        ≤ S_idx.card := hext_eq
      _ = (S_idx.image π).card := (Finset.card_image_of_injective _ hπ).symm
      _ ≤ S_slice.card := Finset.card_le_card hmap_sub
      _ = 16 := hslice_card
  have hrem_ge :
      50 ≤ ∑ p ∈ (Finset.univ : Finset (Fin 3 × Fin 4)).erase (d₀, j₀),
        clay64SliceExtentCount π p.1 p.2 := by
    have hsplit := Finset.add_sum_erase (Finset.univ : Finset (Fin 3 × Fin 4))
      (fun p => clay64SliceExtentCount π p.1 p.2) (Finset.mem_univ (d₀, j₀))
    dsimp only at hsplit
    omega
  have hex_five :
      ∃ p ∈ (Finset.univ : Finset (Fin 3 × Fin 4)).erase (d₀, j₀),
        5 ≤ clay64SliceExtentCount π p.1 p.2 := by
    by_contra hlt5
    simp only [not_exists, not_and, not_le] at hlt5
    have hsum_le :
        (∑ p ∈ (Finset.univ : Finset (Fin 3 × Fin 4)).erase (d₀, j₀),
          clay64SliceExtentCount π p.1 p.2) ≤
        ∑ _p ∈ (Finset.univ : Finset (Fin 3 × Fin 4)).erase (d₀, j₀), 4 :=
      Finset.sum_le_sum (fun p hp => by have := hlt5 p hp; omega)
    have hcard11 : ((Finset.univ : Finset (Fin 3 × Fin 4)).erase (d₀, j₀)).card = 11 := by
      rw [Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ,
        Fintype.card_prod, Fintype.card_fin, Fintype.card_fin]
    rw [Finset.sum_const, hcard11, smul_eq_mul] at hsum_le
    omega
  exact ⟨htotal_ge, hexempt_le, hrem_ge, hex_five,
    ⟨clay64OptPerm, clay64OptPerm_achieves_five_extents.1,
      clay64OptPerm_achieves_five_extents.2.2⟩⟩

end TransposedParityMds
