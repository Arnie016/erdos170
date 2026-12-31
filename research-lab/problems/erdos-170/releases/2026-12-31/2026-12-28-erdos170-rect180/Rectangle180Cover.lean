import Mathlib.Topology.MetricSpace.Basic
import Mathlib.Tactic.Linarith

section
variable (x y : ℝ)

/-- Four closed subrectangles cover the original rectangle in scaled moment coordinates. -/
theorem rectangle180_cover
    (hx₀ : 876500000 ≤ x) (hx₁ : x ≤ 1002000000)
    (hy₀ : 751000000 ≤ y) (hy₁ : y ≤ 876500000) :
    (876500000 ≤ x ∧ x ≤ 939250000 ∧ 751000000 ≤ y ∧ y ≤ 813750000) ∨
    (876500000 ≤ x ∧ x ≤ 939250000 ∧ 813750000 ≤ y ∧ y ≤ 876500000) ∨
    (939250000 ≤ x ∧ x ≤ 1002000000 ∧ 751000000 ≤ y ∧ y ≤ 813750000) ∨
    (939250000 ≤ x ∧ x ≤ 1002000000 ∧ 813750000 ≤ y ∧ y ≤ 876500000) := by
  rcases le_total x 939250000 with hx | hx <;>
  rcases le_total y 813750000 with hy | hy
  · exact Or.inl ⟨hx₀, hx, hy₀, hy⟩
  · exact Or.inr (Or.inl ⟨hx₀, hx, hy, hy₁⟩)
  · exact Or.inr (Or.inr (Or.inl ⟨hx, hx₁, hy₀, hy⟩))
  · exact Or.inr (Or.inr (Or.inr ⟨hx, hx₁, hy, hy₁⟩))

end

/-- A contraction cannot have two distinct fixed points within its certified domain.
The application uses the parent's two candidate fixed points. -/
theorem contraction_fixed_points_agree
    {X : Type*} [MetricSpace X] (T : X → X) (a b : X) (q : ℝ)
    (hq : q < 1) (ha : T a = a) (hb : T b = b)
    (h : dist (T a) (T b) ≤ q * dist a b) : a = b := by
  by_contra hne
  have hp : 0 < dist a b := dist_pos.mpr hne
  have hp' : 0 < (1-q) * dist a b := mul_pos (sub_pos.mpr hq) hp
  rw [ha, hb] at h
  nlinarith

#print axioms rectangle180_cover
#print axioms contraction_fixed_points_agree
