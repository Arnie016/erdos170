import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace Distance170

def Near (S : Set ℝ) (g t : ℝ) := ∃ x ∈ S, |x-t| ≤ g

theorem far {S : Set ℝ} {g a x y D : ℝ} (hg : 0 < g) (ha : |(y-x)-a| ≤ g/100)
    (hs : ∀ b ∈ S, ∀ c ∈ S, 3*g < |a+b-c|) :
    ¬ Near S g D ∨ ¬ Near S g (D+(y-x)) := by
  by_cases h : Near S g D
  · right
    intro k
    obtain ⟨b,hb,hb'⟩ := h
    obtain ⟨c,hc,hc'⟩ := k
    obtain ⟨ha₁,ha₂⟩ := abs_le.mp ha
    obtain ⟨hb₁,hb₂⟩ := abs_le.mp hb'
    obtain ⟨hc₁,hc₂⟩ := abs_le.mp hc'
    apply (not_le.mpr (hs b hb c hc))
    exact abs_le.mpr ⟨by linarith,by linarith⟩
  · exact Or.inl h

/-- Four points, two prescribed lengths. Orient the selected cross difference
    positively. At least one is separated from zero and all output centers. -/
theorem cross {S : Set ℝ} {g a b x y u v : ℝ} (hg : 0 < g)
    (hl : x < y) (ha : |(y-x)-a| ≤ g/100) (hb : |(v-u)-b| ≤ g/100)
    (hab : 20*g < b-a)
    (hs : ∀ p ∈ S, ∀ q ∈ S, 3*g < |a+p-q|) :
    ∃ t : ℝ, (t=x-u ∨ t=y-u ∨ t=v-x ∨ t=v-y) ∧ 9*g < t ∧ ¬ Near S g t := by
  have h₁ := abs_le.mp ha
  have h₂ := abs_le.mp hb
  by_cases h : 9*g < x-u
  · rcases far (D:=x-u) hg ha hs with h' | h'
    · exact ⟨x-u,Or.inl rfl,h,h'⟩
    · rw [show x-u+(y-x)=y-u by ring] at h'
      exact ⟨y-u,Or.inr (Or.inl rfl),by linarith,h'⟩
  · have hv : 9*g < v-y := by linarith [h₁.2,h₂.1]
    rcases far (D:=v-y) hg ha hs with h' | h'
    · exact ⟨v-y,Or.inr (Or.inr (Or.inr rfl)),hv,h'⟩
    · rw [show v-y+(y-x)=v-x by ring] at h'
      exact ⟨v-x,Or.inr (Or.inr (Or.inl rfl)),by linarith,h'⟩

theorem buffer {S : Set ℝ} {g t u : ℝ} (hg : 0 < g) (ht : 9*g < t)
    (h : ¬ Near S g t) (hu : |u-t| ≤ 4*(g/100)) :
    8*g < u ∧ ¬ Near S (g/100) u := by
  obtain ⟨h₁,h₂⟩ := abs_le.mp hu
  refine ⟨by linarith,?_⟩
  rintro ⟨z,hz,hzu⟩
  obtain ⟨h₃,h₄⟩ := abs_le.mp hzu
  exact h ⟨z,hz,abs_le.mpr ⟨by linarith,by linarith⟩⟩

/-- H is the folded excess on the output band. q is the lag-law mass there.
    The premises are lower bounds from measure theory, not asserted by Lean. -/
theorem transport {H q : ℝ} (hh : 1/10000000 < H)
    (hm : ((8/1000000 : ℝ)^2/8)*H ≤ (2/1000)*q) :
    4/10000000000000000 < q := by linarith only [hh,hm]

#print axioms cross
#print axioms buffer
#print axioms transport
end Distance170
