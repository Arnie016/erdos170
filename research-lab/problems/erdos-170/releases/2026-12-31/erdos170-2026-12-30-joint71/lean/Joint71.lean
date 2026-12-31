import Init

/- Pure algebra behind the two case 71 certificates. The external analysis
   and every numerical certificate remain hypotheses or separate work. -/
open Lean.Grind Std
namespace Joint71
variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

/-- A midpoint split always covers a point of the parent simplex.
    Keep all the other coordinates. The first component of the result
    records the orientation retaining the first endpoint. -/
theorem edge_cover (a b : R) (ha : 0 ≤ a) (hb : 0 ≤ b) :
    (∃ u v : R, 0 ≤ u ∧ 0 ≤ v ∧ u+v=a+b ∧ 2*a=2*u+v ∧ 2*b=v) ∨
    (∃ u v : R, 0 ≤ u ∧ 0 ≤ v ∧ u+v=a+b ∧ 2*b=2*u+v ∧ 2*a=v) := by
  by_cases h : b ≤ a
  · left
    exact ⟨a-b, 2*b, by grind⟩
  · right
    exact ⟨b-a, 2*a, by grind⟩

private theorem factor {x y : R} (pos : 0 < x) (eq : x*y = 0) : y=0 := by
  by_cases lo : y < 0
  · have h := OrderedRing.mul_lt_mul_of_pos_left lo pos
    grind
  by_cases hi : 0 < y
  · have h := OrderedRing.mul_lt_mul_of_pos_left hi pos
    grind
  grind

/-- U and V are the averaged signed corrections. X, Y are the
    averaged moment defects, which vanish by construction. -/
theorem cancel (a b c d U V X Y : R)
    (ha : 0 < a) (hd : 0 < 3*(b*c-a*d))
    (hu : 3*(b*c-a*d)*U=X*b-Y*a) (hv : a*V=X-U*c)
    (hx : X=0) (hy : Y=0) : U=0 ∧ V=0 := by
  have t : 3*(b*c-a*d)*U=0 := by grind
  have u : U=0 := factor hd t
  have v : a*V=0 := by grind
  exact ⟨u, factor ha v⟩

/-- Taylor error for the circle of radius r = g/sigma.
    The error and the leading term are abstract scalar bounds. -/
theorem circle (g sigma r err lead : R)
    (hr : 0 < r) (small : 100*r ≤ 3)
    (eq : sigma*r = g)
    (tay : 1000*err ≤ 1000*g + 285*(r*r))
    (slope : (100*sigma + 1)*r ≤ 100*lead) : err < lead := by
  have h := OrderedRing.mul_le_mul_of_nonneg_right small (show 0 ≤ r by grind)
  grind

/-- If the common averaged test is strictly above the entire error
    budget with uniform margin, the same probability cannot cancel it.
    f is the averaged nominal wave, h its shifted version, and cap bounds
    the mean after cancellation. No analytic estimates are implicit. -/
theorem impossible {X : Type} (f h : X → R) (cap loss gap : R)
    (E : (X → R) → R)
    (mon : ∀ a b : X → R, (∀ x, a x ≤ b x) → E a ≤ E b)
    (norm : ∀ c : R, E (fun _ => c) = c)
    (mean : E h ≤ cap) (pos : 0 < gap)
    (test : ∀ x, cap+loss+gap ≤ f x)
    (move : ∀ x, f x ≤ h x+loss) : False := by
  have m := mon (fun _ => cap+gap) h (by
    intro x
    have t := test x
    have v := move x
    grind)
  rw [norm] at m
  grind

#print axioms edge_cover
#print axioms cancel
#print axioms circle
#print axioms impossible
end Joint71
