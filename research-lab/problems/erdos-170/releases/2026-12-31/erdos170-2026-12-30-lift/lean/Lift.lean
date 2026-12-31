import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/- Conditional algebra for the canonical finite map. No measure theory presumed. -/
namespace TriangleLift
open Finset
variable {ι : Type*}

theorem normalized (A : Finset ι) (p d : ι → ℝ)
    (pos : 0 < ∑ i ∈ A, p i * d i) :
    ∑ i ∈ A, (p i * d i) / (∑ k ∈ A, p k * d k) = 1 := by
  simp only [div_eq_mul_inv, ← sum_mul]
  exact mul_inv_cancel₀ pos.ne'

theorem pullback (A : Finset ι) (p d c : ι → ℝ) (D : ℝ)
    (pos : ∀ i ∈ A, 0 < d i) :
    ∑ i ∈ A, (p i * d i / D) * (c i / d i) =
    (∑ i ∈ A, p i * c i) / D := by
  rw [div_eq_mul_inv, sum_mul]
  refine sum_congr rfl fun i hi => ?_
  have h := (pos i hi).ne'
  rw [div_mul_div_comm, mul_assoc, mul_comm (d i), ← mul_assoc]
  exact mul_div_mul_right _ _ h

theorem reciprocalError (d b c e m : ℝ)
    (hm : 0 < m) (hd : m ≤ d) (hb : m ≤ b)
    (hc : |c| ≤ 1) (he : |d-b| ≤ e) :
    |c/b-c/d| ≤ e / m^2 := by
  have hd' := hm.trans_le hd
  have hb' := hm.trans_le hb
  rw [show c/b-c/d = c*(d-b)/(b*d) by field_simp,
      abs_div, abs_mul, abs_of_pos (mul_pos hb' hd')]
  rw [div_le_div_iff₀ (mul_pos hb' hd') (pow_pos hm 2), sq]
  have h₁ : |c| * |d-b| ≤ e := by
    simpa using mul_le_mul hc he (abs_nonneg _) zero_le_one
  exact mul_le_mul h₁ (mul_le_mul hb hd hm.le hb'.le) (mul_self_nonneg _) ((abs_nonneg _).trans he)

theorem projection (A : Finset ι) (p q c : ι → ℝ) (K : ℝ)
    (bound : ∀ i ∈ A, |c i| ≤ K) :
    |(∑ i ∈ A, c i * p i) - ∑ i ∈ A, c i * q i| ≤
      K * ∑ i ∈ A, |p i - q i| := by
  rw [← sum_sub_distrib, mul_sum]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i hi => ?_)
  rw [← mul_sub, abs_mul]
  exact mul_le_mul_of_nonneg_right (bound i hi) (abs_nonneg _)

theorem twoRoots (x y r g : ℝ) (hr : 0 ≤ r)
    (hx : r ≤ x) (hy : r ≤ y) (h : g ≤ x+y) :
    r*(g-r) ≤ x*y := by
  nlinarith only [mul_nonneg (sub_nonneg.mpr hx) (sub_nonneg.mpr hy),
    mul_le_mul_of_nonneg_left h hr]

theorem offBand (x y d : ℝ) (h : 0 < d) (hd : d ≤ 2)
    (hx : 14/10^7 ≤ x) (hy : 14/10^7 ≤ y) (hxy : 3/1000 ≤ x+y) :
    8/10^18 ≤ (x*y)^2 / d := by
  have t := twoRoots x y _ _ (by norm_num) hx hy hxy
  have z := pow_le_pow_left₀ (by norm_num : (0:ℝ) ≤ 14/10^7*(3/1000-14/10^7)) t 2
  rw [le_div_iff₀ h]
  linarith only [hd,z]

noncomputable def budget : ℝ := 12/10^34
noncomputable def loss : ℝ := 15/10^17

theorem comparison (u v u' v' : ℝ)
    (h₁ : |u-u'| ≤ 70001/(16*10^37))
    (h₂ : |v-v'| ≤ 70001/(16*10^37))
    (h₃ : |u'-v'| ≤ 250000/10^39) : |u-v| ≤ budget := by
  unfold budget
  rw [abs_le] at *
  constructor <;> linarith

theorem leakage (mass F : ℝ) (hm : (8/10^18)*mass ≤ F)
    (hf : F ≤ budget) : mass ≤ loss := by
  unfold budget at hf
  unfold loss
  linarith

def Seen (m w : ℝ) : Prop :=
    (w - 1/10^39 ≤ m + loss) ∨
    ∃ A : ℝ, 45/10^7 ≤ A ∧
      (95/100)*A*w ≤ (101/100)*A*m + budget/(14/10^7)^2

theorem retained (m w : ℝ) (hw : 1/100 ≤ w) (h : Seen m w) :
    (9/10)*w ≤ m := by
  rcases h with h|⟨A,hA,h⟩
  · unfold loss at h
    linarith
  · unfold budget at h
    have ha : 0 < A := by linarith
    have hp := mul_le_mul hA hw (by norm_num) ha.le
    apply le_of_mul_le_mul_left _ ha
    linarith only [h,hp]

/-- The last premise is the physical probability theorem, supplied externally. -/
theorem exclude (ma mb wa wb out F : ℝ)
    (ha : 1/100 ≤ wa) (hb : 1/100 ≤ wb)
    (a : Seen ma wa) (b : Seen mb wb)
    (hf : F ≤ budget) (hm : (8/10^18)*out ≤ F)
    (triangle : (9/10)*wa ≤ ma → (9/10)*wb ≤ mb → 4/10^16 < out) :
    False := by
  have ht := triangle (retained _ _ ha a) (retained _ _ hb b)
  have hl := leakage out F hm hf
  unfold loss at hl
  linarith only [ht,hl]

#print axioms normalized
#print axioms pullback
#print axioms reciprocalError
#print axioms projection
#print axioms twoRoots
#print axioms offBand
#print axioms comparison
#print axioms leakage
#print axioms retained
#print axioms exclude
end TriangleLift
