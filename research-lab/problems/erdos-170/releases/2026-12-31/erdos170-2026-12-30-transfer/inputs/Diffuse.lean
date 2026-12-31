import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

namespace Diffuse71
noncomputable def projection (A B u : ℝ) := u*(A+B*u^2)

theorem chord (A B u v z t : ℝ)
    (hu : 0 ≤ u) (hv : u ≤ v) (hz : 0 ≤ z)
    (ht : 0 ≤ t) (ht' : t ≤ 1) (hs : z^2 = (1-t)*u^2+t*v^2)
    (ha : 0 ≤ A) (hb : 3*v^2*B ≤ A) :
    (1-t)*projection A B u+t*projection A B v ≤ projection A B z := by
  have hull : (1-t)*u+t*v ≤ z := by
    have e : z^2-((1-t)*u+t*v)^2 = t*(1-t)*(u-v)^2 := by rw [hs]; ring
    have e' := mul_nonneg (mul_nonneg ht (sub_nonneg.mpr ht')) (sq_nonneg (u-v))
    by_contra! h
    nlinarith only [e,e',mul_pos (sub_pos.mpr h) (show 0 < (1-t)*u+t*v+z by linarith)]
  have hv0 := hu.trans hv
  have hzv : z ≤ v := by
    have hw := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hu hv 2) (sub_nonneg.mpr ht')
    by_contra! h
    nlinarith only [hw,hs,mul_pos (sub_pos.mpr h) (show 0 < z+v by linarith)]
  have bound : (u*v+z*(u+v))*B ≤ A := by
    rcases le_total B 0 with h|h
    · exact le_trans (mul_nonpos_of_nonneg_of_nonpos (by positivity) h) ha
    · apply le_trans _ hb
      apply mul_le_mul_of_nonneg_right _ h
      nlinarith only [mul_le_mul_of_nonneg_right hv hv0,
        mul_le_mul hzv hv hu hv0, mul_le_mul_of_nonneg_right hzv hv0]
  have eq : projection A B z-((1-t)*projection A B u+t*projection A B v) =
      (z-((1-t)*u+t*v))*(A-(u*v+z*(u+v))*B) +
      B*(z+u+v)*(z^2-((1-t)*u^2+t*v^2)) := by
    unfold projection
    ring
  rw [sub_eq_zero.mpr hs, mul_zero, add_zero] at eq
  exact sub_nonneg.mp (eq.symm ▸ mul_nonneg (sub_nonneg.mpr hull) (sub_nonneg.mpr bound) :
      (0:ℝ) ≤ projection A B z-((1-t)*projection A B u+t*projection A B v))

#print axioms chord
end Diffuse71
