import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/- A Bernstein control row as a sequence. Only the first n+1 entries matter. -/
namespace Subdivision71
noncomputable section

def blend (t : ℝ) (f : ℕ → ℝ) (i : ℕ) : ℝ := (1-t)*f i+t*f (i+1)
def walk (t : ℝ) : ℕ → (ℕ → ℝ) → (ℕ → ℝ)
| 0, f => f
| n+1, f => blend t (walk t n f)
def subrow (a b : ℝ) (n : ℕ) (f : ℕ → ℝ) (i : ℕ) : ℝ :=
  walk b i (walk a (n-i) f) 0

theorem swap (x y : ℝ) (f : ℕ → ℝ) :
    blend x (blend y f) = blend y (blend x f) := by
  funext i
  unfold blend
  ring

theorem slide (x y : ℝ) (n : ℕ) (f : ℕ → ℝ) :
    walk x n (blend y f) = blend y (walk x n f) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [walk, ih, swap, ← walk]

theorem strip (x : ℝ) (n : ℕ) (f : ℕ → ℝ) :
    walk x (n+1) f = walk x n (blend x f) := by rw [walk,slide]

theorem localEval (t : ℝ) (n : ℕ) (f g : ℕ → ℝ)
    (h : ∀ i, i ≤ n → f i = g i) : walk t n f 0 = walk t n g 0 := by
  induction n generalizing f g with
  | zero => exact h 0 le_rfl
  | succ n ih =>
    rw [strip,strip]
    apply ih
    intro i hi
    unfold blend
    rw [h i (by omega),h (i+1) (by omega)]

theorem refineRow (a b t : ℝ) (n i : ℕ) (f : ℕ → ℝ) (hi : i ≤ n) :
    blend t (subrow a b (n+1) f) i =
      subrow a b n (blend ((1-t)*a+t*b) f) i := by
  unfold blend
  unfold subrow
  rw [show n+1-i=n-i+1 by omega, show n+1-(i+1)=n-i by omega]
  rw [walk, walk, slide b a]
  change _ = walk b i (walk a (n-i) (blend ((1-t)*a+t*b) f)) 0
  rw [slide a ((1-t)*a+t*b), slide b ((1-t)*a+t*b)]
  unfold blend
  ring

theorem restriction (a b t : ℝ) (n : ℕ) (f : ℕ → ℝ) :
    walk t n (subrow a b n f) 0 = walk ((1-t)*a+t*b) n f 0 := by
  induction n generalizing f with
  | zero => rfl
  | succ n ih =>
    rw [strip,strip ((1-t)*a+t*b)]
    refine Eq.trans (localEval _ _ _ _ ?_) (ih (blend ((1-t)*a+t*b) f))
    exact fun i hi => refineRow a b t n i f hi

theorem positive (t : ℝ) (ht : 0 ≤ t) (hu : t ≤ 1) (n : ℕ) (f : ℕ → ℝ)
    (h : ∀ i, i ≤ n → 0 ≤ f i) : 0 ≤ walk t n f 0 := by
  induction n generalizing f with
  | zero => exact h 0 le_rfl
  | succ n ih =>
    rw [strip]
    apply ih
    intro i hi
    exact add_nonneg (mul_nonneg (sub_nonneg.mpr hu) (h i (by omega)))
      (mul_nonneg ht (h (i+1) (by omega)))

theorem certificate (a b t : ℝ) (ht : 0 ≤ t) (hu : t ≤ 1) (n : ℕ) (f : ℕ → ℝ)
    (h : ∀ i, i ≤ n → 0 ≤ subrow a b n f i) :
    0 ≤ walk ((1-t)*a+t*b) n f 0 := by
  rw [← restriction]
  exact positive t ht hu _ _ h

#print axioms restriction
#print axioms certificate
end
end Subdivision71
