import Mathlib.Tactic.Ring
import Lean.Elab.Tactic.Omega

namespace Erdos170

theorem residue_four_identity (a b c d : ℤ) :
    a^2 + b^2 + c^2 + d^2 - (2*a*c + 2*b*d) =
      (a-c)^2 + (b-d)^2 := by ring

theorem residue_four_odd (a b c d : ℤ) :
    a*b + b*c + c*d + d*a = (a+c)*(b+d) := by ring

theorem square_mod_nine (x : ℤ) :
    x^2 % 9 = 0 ∨ x^2 % 9 = 1 ∨ x^2 % 9 = 4 ∨ x^2 % 9 = 7 := by
  have hx : x % 9 = 0 ∨ x % 9 = 1 ∨ x % 9 = 2 ∨ x % 9 = 3 ∨
      x % 9 = 4 ∨ x % 9 = 5 ∨ x % 9 = 6 ∨ x % 9 = 7 ∨ x % 9 = 8 := by omega
  rw [pow_two, Int.mul_emod]
  rcases hx with h|h|h|h|h|h|h|h|h <;> rw [h] <;> decide

theorem no_squares_six (x y : ℤ) (h : x^2+y^2=6) : False := by
  have hx := square_mod_nine x
  have hy := square_mod_nine y
  have hm := congrArg (fun z : ℤ => z % 9) h
  rw [Int.add_emod] at hm
  rcases hx with hx|hx|hx|hx <;> rcases hy with hy|hy|hy|hy <;> omega

/-- Any four integer residue populations are impossible for the fixture
    whose zero lag count is 20 and lag-two count is 14. -/
theorem residue_four_fixture_impossible (a b c d : ℤ)
    (h0 : a^2+b^2+c^2+d^2 = 20)
    (h2 : 2*a*c+2*b*d = 14) : False := by
  apply no_squares_six (a-c) (b-d)
  have he := residue_four_identity a b c d
  omega

#print axioms residue_four_identity
#print axioms residue_four_odd
#print axioms residue_four_fixture_impossible
end Erdos170
