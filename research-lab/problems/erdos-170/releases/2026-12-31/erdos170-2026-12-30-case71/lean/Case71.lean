import Init

/- Conditional algebra for the 27 complex equations in case 71.
   All constants are cleared. No real analysis is imported here. -/
open Lean.Grind Std
namespace C71
variable {R : Type} [CommRing R] [LE R] [LT R] [LawfulOrderLT R]
  [IsLinearOrder R] [OrderedRing R]

/-- d is the distance between the actual zero and the fixed test center.
    g is the modulus of the actual transform at the test center. -/
theorem small_motion (d g : R)
    (nd : 0 ≤ d) (disk : 1000*d ≤ 776)
    (taylor : 300*d ≤ 1000*g + 265*(d*d))
    (small : 100000*g ≤ 36) : 800*d < 1 := by
  have first := OrderedRing.mul_le_mul_of_nonneg_right disk nd
  have near : 1000*d ≤ 4 := by grind
  have second := OrderedRing.mul_le_mul_of_nonneg_right near nd
  grind

/-- Test and target are scaled by 10000. A is the real-frequency term.
    f is the fixed test, while h is the true vanishing part plus A.
    The two uniform estimates and cancellation are external hypotheses. -/
theorem necessary (g d : Fin 27 → R)
    (bounds : ∀ j, 0 ≤ d j ∧ 1000*d j ≤ 776 ∧
      300*d j ≤ 1000*g j + 265*(d j*d j))
    {X : Type} (f h A : X → R) (cap : R)
    (E : (X → R) → R)
    (mon : ∀ a b : X → R, (∀ x, a x ≤ b x) → E a ≤ E b)
    (norm : ∀ c : R, E (fun _ => c) = c)
    (cancel : E h = E A) (mean : E A ≤ cap)
    (test : ∀ x, cap + 485 ≤ f x)
    (variation : (∀ j, 800*d j < 1) → ∀ x, f x ≤ h x + 450) :
    ∃ j, 36 < 100000*g j := by
  apply Classical.byContradiction
  intro fail
  have motion : ∀ j, 800*d j < 1 := by
    intro j
    have b := bounds j
    have e : ¬ 36 < 100000*g j := fun e => fail ⟨j,e⟩
    exact small_motion _ _ b.1 b.2.1 b.2.2 (by grind)
  have mh := mon (fun _ => cap + 35) h (by
    intro x
    have f1 := test x
    have f2 := variation motion x
    grind)
  rw [norm, cancel] at mh
  grind

#print axioms small_motion
#print axioms necessary
end C71
