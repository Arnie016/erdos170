import Init
open Lean.Grind Std

/- All variables are scalars in a linearly ordered commutative ring.
   No analytic fact or finite certificate is asserted by this file. -/
namespace Joint71
variable {R : Type} [CommRing R]

/-- Replacing b by the midpoint writes the old quadratic form in
    the new coordinates u=a-b, v=2*b. Cross terms with unchanged
    coordinates are grouped in p,q, the residual part in k. -/
theorem midpoint_form (a b aa ab bb p q k : R) :
    let u := a-b
    let v := 2*b
    4*(aa*a*a+2*ab*a*b+bb*b*b+2*p*a+2*q*b+k) =
      4*aa*u*u+4*(aa+ab)*u*v+(aa+2*ab+bb)*v*v+
      8*p*u+4*(p+q)*v+4*k := by
  grind

variable [LE R] [LT R] [LawfulOrderLT R] [IsLinearOrder R] [OrderedRing R]

/-- Cleared scalar inequality used to charge a covariance. -/
theorem covariance_budget (x y : R) : 300*x*y ≤ 9*x*x+2500*y*y := by
  by_cases h : 0 ≤ 3*x-50*y
  · have h2 := OrderedRing.mul_le_mul_of_nonneg_right h h
    grind
  · have h1 : 0 ≤ 50*y-3*x := by grind
    have h2 := OrderedRing.mul_le_mul_of_nonneg_right h1 h1
    grind

/-- x,y are the actual moments, X,Y their approximations, and loss is
    the integral of the projection charge, all in units of 10^-6.
    err includes transform approximation and nominal residual in 10^-9.
    The analytic exclusion inside the padded box is an explicit premise. -/
theorem projection (x y X Y loss : R) (err : Fin 27 → R)
    (box : 531375 ≤ x ∧ x ≤ 562750 ∧ 29375 ≤ y ∧ y ≤ 60750)
    (mx : 2*(X-x) ≤ 9*loss+2 ∧ 2*(x-X) ≤ 9*loss+2)
    (my : 2*(Y-y) ≤ 9*loss+2 ∧ 2*(y-Y) ≤ 9*loss+2)
    (mv : ∀ j, err j ≤ 1000*loss+4001)
    (exclude : 531000 ≤ X → X ≤ 563000 → 29000 ≤ Y → Y ≤ 61000 →
       (∀ j, err j ≤ 60000) → False) : 55 < loss := by
  apply Classical.byContradiction
  intro small
  apply exclude (by grind) (by grind) (by grind) (by grind)
  intro j
  have h := mv j
  grind

theorem mass (loss m : R) (charge : 55 < loss)
    (bound : loss ≤ 3370000*m) : 11 < 674000*m := by grind

theorem mass_stronger (loss m : R) (charge : 55 < loss)
    (bound : loss ≤ 300000*m) : 11 < 60000*m := by grind

#print axioms midpoint_form
#print axioms covariance_budget
#print axioms projection
#print axioms mass
#print axioms mass_stronger
end Joint71
