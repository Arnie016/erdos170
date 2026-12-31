/- Charge, chord, endpoint and averaging from the private Verified.lean checkpoint.
   momentReject adapts its reject to a signed price F and a corrected average.
   Assume strict endpoint slack after decreasing each price by 10^(-15). -/
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Topology.Order.OrderClosed

/- Exact interfaces for the audit. No analytic or enclosure theorem is postulated.
   u + iv is the common mark mean. a + ib is the group coefficient. -/
namespace Condition71
open Finset Filter Topology

theorem identity (D z u v a b σ : ℝ) :
    D^2*(a^2+b^2+z^2*σ) - 2*D*z*(u*a-v*b) =
      (D*a-z*u)^2 + (D*b+z*v)^2 + z^2*(D^2*σ-(u^2+v^2)) := by ring

theorem charge (D z u v a b σ : ℝ) (hd : 0 < D) (hz : 0 < z)
    (hu : u^2+v^2 ≤ D^2*σ) :
    u*a-v*b ≤ D*((a^2+b^2)/z + z*σ)/2 := by
  have hs := mul_nonneg (sq_nonneg z) (sub_nonneg.mpr hu)
  have hh := identity D z u v a b σ
  have hx : 2*D*z*(u*a-v*b) ≤ D^2*(a^2+b^2+z^2*σ) := by
    linarith only [hh, hs, sq_nonneg (D*a-z*u), sq_nonneg (D*b+z*v)]
  apply le_of_mul_le_mul_left _ (show 0 < 2*D*z by positivity)
  refine hx.trans_eq ?_
  field_simp

noncomputable def mix (x y s : ℝ) := (1-s)*x+s*y
noncomputable def old (a b c d z s : ℝ) :=
  mix (a^2+b^2) (c^2+d^2) s / z + z*s
noncomputable def gap (a b c d z w s : ℝ) :=
  old a b c d z s - ((mix a c s)^2+(mix b d s)^2)/w - w*s

set_option maxHeartbeats 800000 in
theorem chord (a b c d z w x y t : ℝ) (hw : 0 < w) (ht : 0 ≤ t) (ht' : t ≤ 1) :
    mix (gap a b c d z w x) (gap a b c d z w y) t ≤ gap a b c d z w (mix x y t) := by
  have e : gap a b c d z w (mix x y t) - mix (gap a b c d z w x) (gap a b c d z w y) t =
      t*(1-t)*(x-y)^2*((a-c)^2+(b-d)^2)/w := by
    unfold gap old mix
    ring
  exact sub_nonneg.mp (e.symm ▸ div_nonneg
    (mul_nonneg (mul_nonneg (mul_nonneg ht (sub_nonneg.mpr ht')) (sq_nonneg _))
       (add_nonneg (sq_nonneg _) (sq_nonneg _))) hw.le : (0 : ℝ) ≤ _)

theorem endpoint (a b c d z w x y t D D₀ u v A B : ℝ)
    (hw : 0 < w) (ht : 0 ≤ t) (ht' : t ≤ 1)
    (hd : 0 < D₀) (hle : D₀ ≤ D)
    (hu : u^2+v^2 ≤ D^2 * mix x y t)
    (hx : 0 ≤ gap a b c d z w x) (hy : 0 ≤ gap a b c d z w y)
    (ex : A+B*x < D₀/2*gap a b c d z w x)
    (ey : A+B*y < D₀/2*gap a b c d z w y) :
    let s := mix x y t
    u*mix a c s - v*mix b d s + (A+B*s) < D/2*old a b c d z s := by
  let s := mix x y t
  let g := gap a b c d z w
  have hc : mix (g x) (g y) t ≤ g s := chord a b c d z w x y t hw ht ht'
  have h0 : 0 ≤ mix (g x) (g y) t :=
    add_nonneg (mul_nonneg (sub_nonneg.mpr ht') hx) (mul_nonneg ht hy)
  have h1 : D₀/2*mix (g x) (g y) t ≤ D/2*g s :=
    mul_le_mul (by linarith only [hle]) hc h0 (by linarith only [hd,hle])
  have h2 : A+B*s < D₀/2*mix (g x) (g y) t := by
    have H := mul_pos (lt_min (sub_pos.mpr ex) (sub_pos.mpr ey)) (show (0:ℝ) < 1 by norm_num)
    have J := mul_le_mul_of_nonneg_left (min_le_left (D₀/2*g x-(A+B*x)) (D₀/2*g y-(A+B*y))) (sub_nonneg.mpr ht')
    have K := mul_le_mul_of_nonneg_left (min_le_right (D₀/2*g x-(A+B*x)) (D₀/2*g y-(A+B*y))) ht
    change 0 < min (D₀/2*g x-(A+B*x)) (D₀/2*g y-(A+B*y)) * 1 at H
    change A+B*((1-t)*x+t*y) < D₀/2*((1-t)*g x+t*g y)
    linarith only [H,J,K]
  have h3 := charge D w u v (mix a c s) (mix b d s) s (hd.trans_le hle) hw hu
  have h4 := h2.trans_le h1
  change u*mix a c s - v*mix b d s + (A+B*s) < D/2*old a b c d z s
  unfold g gap at h4
  linarith only [h3,h4]

theorem averageStrict {ι : Type*} (s : Finset ι) (p f : ι → ℝ) (m : ℝ)
    (hp : ∀ j ∈ s, 0 ≤ p j) (hm : ∑ j ∈ s, p j = 1)
    (h : ∀ j ∈ s, f j < m) : ∑ j ∈ s, p j * f j < m := by
  obtain ⟨i,hi,hi'⟩ : ∃ i ∈ s, 0 < p i := by
    by_contra! hh
    have hz := sum_nonpos hh
    linarith only [hz,hm]
  calc
    _ < ∑ j ∈ s, p j * m := sum_lt_sum (fun j hj => mul_le_mul_of_nonneg_left (h j hj).le (hp j hj))
      ⟨i,hi,mul_lt_mul_of_pos_left (h i hi) hi'⟩
    _ = m := by rw [← sum_mul,hm,one_mul]
#print axioms chord
#print axioms endpoint
#print axioms averageStrict

/-- Full signed residual, before adding the affine allowance and removing the requested margin. -/
noncomputable def residual (u v D z s a b : ℝ) : ℝ :=
  u*a - v*b - D/2*((a^2+b^2)/z + z*s)

theorem momentReject {ι : Type*} (I : Finset ι) (r a b w F X Y : ι → ℝ)
    (c d z x y t s D D₀ u v A B P N l h : ℝ)
    (ht : 0 ≤ t) (ht' : t ≤ 1) (hs : s = mix x y t) (hstar : s < 1)
    (hr : ∀ j ∈ I, 0 ≤ r j) (htot : ∑ j ∈ I, r j = 1-s)
    (hd : 0 < D₀) (hle : D₀ ≤ D) (hu : u^2+v^2 ≤ D^2*s)
    (hedge : ∀ j ∈ I, 0 < w j ∧
        0 ≤ gap (a j) (b j) c d z (w j) x ∧ 0 ≤ gap (a j) (b j) c d z (w j) y ∧
        A+F j+B*x < D₀/2*gap (a j) (b j) c d z (w j) x ∧
        A+F j+B*y < D₀/2*gap (a j) (b j) c d z (w j) y)
    (hx : P*(l-∑ j ∈ I, r j/(1-s)*X j) ≤ 0)
    (hy : N*(h-∑ j ∈ I, r j/(1-s)*Y j) ≤ 0)
    (hcorrect : 0 ≤ ∑ j ∈ I, r j/(1-s)*(F j+P*(l-X j)+N*(h-Y j)))
    (hpass : 0 ≤ (∑ j ∈ I, r j*residual u v D z s (a j) (b j)) +
       s*residual u v D z s c d + (A+B*s)) : False := by
  let f := residual u v D z s
  let q := fun j => r j/(1-s)
  have hdv := sub_pos.mpr hstar
  have hq : ∑ j ∈ I, q j = 1 := by
    unfold q
    simp only [div_eq_mul_inv, ← sum_mul, htot, mul_inv_cancel₀ hdv.ne']
  have hp : ∀ j ∈ I, 0 ≤ q j := fun j hj => div_nonneg (hr _ hj) hdv.le
  have hsum : 0 ≤ ∑ j ∈ I, q j*F j := by
    have eq :
        ∑ j ∈ I, q j*(F j+P*(l-X j)+N*(h-Y j)) =
        (∑ j ∈ I, q j*F j) + P*(l-∑ j ∈ I, q j*X j) + N*(h-∑ j ∈ I, q j*Y j) := by
      calc
        _ = ∑ j ∈ I, (q j*F j+(q j*(P*l)-P*(q j*X j))+(q j*(N*h)-N*(q j*Y j))) := by
          apply sum_congr rfl
          intros
          ring
        _ = _ := by
          rw [sum_add_distrib,sum_add_distrib,sum_sub_distrib,sum_sub_distrib,
            ← mul_sum,← mul_sum,← sum_mul,← sum_mul,hq]
          ring
    unfold q at eq ⊢
    linarith only [eq,hx,hy,hcorrect]
  have hneg : ∀ j ∈ I, (1-s)*f (a j) (b j) + F j < -(s*f c d + (A+B*s)) := by
    intro j hj
    obtain ⟨hw,hx,hy,ex,ey⟩ := hedge j hj
    have h := endpoint (a j) (b j) c d z (w j) x y t D D₀ u v (A+F j) B hw ht ht' hd hle
       (hs ▸ hu : u^2+v^2 ≤ D^2*mix x y t) hx hy ex ey
    dsimp only at h
    rw [← hs] at h
    have eq : (1-s)*f (a j) (b j) + F j + (s*f c d + (A+B*s)) =
        (u*mix (a j) c s - v*mix (b j) d s + (A+F j+B*s)) - D/2*old (a j) (b j) c d z s := by
      unfold f residual old mix
      ring
    linarith only [eq,h]
  have hstrict := averageStrict I q (fun j => (1-s)*f (a j) (b j)+F j)
    (-(s*f c d+(A+B*s))) hp hq hneg
  have step : ∀ j, q j*((1-s)*f (a j) (b j)) = r j*f (a j) (b j) := by
    intro j
    rw [← mul_assoc]
    unfold q
    rw [div_mul_cancel₀ _ hdv.ne']
  simp only [mul_add, step, sum_add_distrib] at hstrict
  unfold f at hstrict
  linarith only [hstrict,hpass,hsum]


#print axioms momentReject
end Condition71
