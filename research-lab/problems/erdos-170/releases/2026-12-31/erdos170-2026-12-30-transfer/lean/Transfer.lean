import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/- Profile on [0,1]. We may extend h by endpoint constants to obtain global
   continuity. Only the indicated overlap is integrated. -/
namespace StepTransfer
noncomputable section
open MeasureTheory Finset Set
def node (n i : ℕ) : ℝ := (i:ℝ)/n
def H (n : ℕ) (h : ℝ → ℝ) (i : ℕ) := h (node n i)+6/(n:ℝ)
def C (n : ℕ) (h : ℝ → ℝ) (k : ℕ) :=
  ∑ j ∈ Finset.range (n-k), (1/(n:ℝ))*(H n h j * H n h (j+k))

variable {n : ℕ}
theorem span (n j : ℕ) : node n (j+1)-node n j = 1/(n:ℝ) := by
  unfold node
  rw [Nat.cast_add,Nat.cast_one,add_div]
  ring
theorem plus (n j k : ℕ) : node n (j+k) = node n j+node n k := by
  unfold node
  rw [Nat.cast_add,add_div]
theorem mono {j k : ℕ} (n : ℕ) (h : j ≤ k) : node n j ≤ node n k := by
  exact div_le_div_of_nonneg_right (Nat.cast_le.mpr h) (Nat.cast_nonneg _)
theorem zer (n : ℕ) : node n 0 = 0 := by simp [node]
theorem last (hn : 0 < n) : node n n = 1 := by
  exact div_self (show (n:ℝ) ≠ 0 by positivity)
theorem between (hn : 0 < n) {i : ℕ} (hi : i ≤ n) : node n i ∈ Icc (0:ℝ) 1 := by
  constructor
  · exact (zer n).symm.le.trans (mono n (Nat.zero_le _))
  · exact (mono n hi).trans (last hn).le
theorem inside (hn : 0 < n) {i : ℕ} (hi : i < n)
    {x : ℝ} (hx : x ∈ Icc (node n i) (node n (i+1))) : x ∈ Icc (0:ℝ) 1 :=
  ⟨(between hn hi.le).1.trans hx.1,hx.2.trans (between hn hi).2⟩

variable {h : ℝ → ℝ}
def Lip (h : ℝ → ℝ) : Prop :=
   ∀ x ∈ Icc (0:ℝ) 1, ∀ y ∈ Icc (0:ℝ) 1, |h x - h y| ≤ 6*|x-y|

theorem sandwich (hn : 0 < n) (hl : Lip h) {i : ℕ} (hi : i < n)
    {x : ℝ} (hx : x ∈ Icc (node n i) (node n (i+1))) :
    h x ≤ H n h i ∧ H n h i ≤ h x + 12/(n:ℝ) := by
  have a := hl x (inside hn hi hx) _ (between hn hi.le)
  rw [abs_of_nonneg (sub_nonneg.mpr hx.1),abs_le] at a
  have b := span n i
  unfold H
  simp only [div_eq_mul_inv] at b ⊢
  constructor <;> linarith only [a.1,a.2,b,hx.2]

theorem gridBound (hn : 0 < n) (hc : Continuous h) (hl : Lip h)
    (hp : ∀ x ∈ Icc (0:ℝ) 1, 0 ≤ h x) {k : ℕ} (hk : k ≤ n) :
    (∫ x in (0:ℝ)..(1-node n k), h x*h (x+node n k)) ≤ C n h k := by
  have e : node n (n-k) = 1-node n k := by
    have t := plus n (n-k) k
    rw [Nat.sub_add_cancel hk,last hn] at t
    linarith only [t]
  let f := fun x => h x*h (x+node n k)
  have cf : Continuous f := hc.mul (hc.comp (continuous_id.add continuous_const))
  have part := intervalIntegral.sum_integral_adjacent_intervals
    (μ:=volume) (a:=node n) (f:=f) (n:=n-k) (fun j _ => cf.intervalIntegrable _ _)
  rw [zer,e] at part
  change (∫ x in (0:ℝ)..(1-node n k), f x) ≤ _
  rw [← part]
  refine sum_le_sum fun j hj => ?_
  have hj' := mem_range.mp hj
  have jn : j < n := by omega
  have jk : j+k < n := by omega
  have le : node n j ≤ node n (j+1) := mono n (by omega)
  have upper : ∀ x ∈ Icc (node n j) (node n (j+1)), f x ≤ H n h j*H n h (j+k) := by
    intro x hx
    have hx' : x+node n k ∈ Icc (node n (j+k)) (node n (j+k+1)) := by
      rw [show j+k+1=j+1+k by omega,plus n (j+1) k,plus n j k]
      exact ⟨add_le_add_left hx.1 _,add_le_add_left hx.2 _⟩
    have h₁ := (sandwich hn hl jn hx).1
    exact mul_le_mul h₁ (sandwich hn hl jk hx').1 (hp _ (inside hn jk hx'))
      ((hp _ (inside hn jn hx)).trans h₁)
  have z := intervalIntegral.integral_mono_on (μ:=volume) le (cf.intervalIntegrable _ _)
     (intervalIntegrable_const (c:=H n h j*H n h (j+k))) upper
  rw [intervalIntegral.integral_const,span,smul_eq_mul] at z
  exact z

theorem cost (hn : 0 < n) (hc : Continuous h) (hl : Lip h) :
    (∑ j ∈ Finset.range n, (1/(n:ℝ))*H n h j) ≤
       (∫ x in (0:ℝ)..1, h x)+12/(n:ℝ) := by
  let f := fun x => h x+12/(n:ℝ)
  have cf : Continuous f := hc.add continuous_const
  have part := intervalIntegral.sum_integral_adjacent_intervals
    (μ:=volume) (a:=node n) (f:=f) (n:=n) (fun j _ => cf.intervalIntegrable _ _)
  rw [zer,last hn] at part
  have eq : (∫ x in (0:ℝ)..1, f x) = (∫ x in (0:ℝ)..1, h x)+12/(n:ℝ) := by
    unfold f
    rw [intervalIntegral.integral_add (hc.intervalIntegrable _ _) intervalIntegrable_const,
      intervalIntegral.integral_const,smul_eq_mul]
    ring
  rw [← eq,← part]
  refine sum_le_sum fun j hj => ?_
  have z := intervalIntegral.integral_mono_on (μ:=volume)
    (mono (j:=j) (k:=j+1) n (by omega)) (intervalIntegrable_const (c:=H n h j))
    (cf.intervalIntegrable _ _) (fun _ hx => (sandwich hn hl (mem_range.mp hj) hx).2)
  rw [intervalIntegral.integral_const,span,smul_eq_mul] at z
  exact z

theorem score (hn : 0 < n) (hc : Continuous h) (hl : Lip h)
    (hp : ∀ x ∈ Icc (0:ℝ) 1, 0 ≤ h x) (L : ℝ)
    (hlag : ∀ t ∈ Icc (0:ℝ) 1, L ≤ h t + ∫ x in (0:ℝ)..(1-t), h x*h (x+t))
    (i e : ℕ) (hi : i < n) (he : e ≤ 1) :
    L ≤ H n h i + C n h (i+e) := by
  have hk : i+e ≤ n := by omega
  have hg := gridBound hn hc hl hp hk
  have cell : node n (i+e) ∈ Icc (node n i) (node n (i+1)) :=
    ⟨mono n (by omega),mono n (by omega)⟩
  exact (hlag _ (between hn hk)).trans (add_le_add (sandwich hn hl hi cell).1 hg)

#print axioms gridBound
#print axioms score
#print axioms cost
end
end StepTransfer
