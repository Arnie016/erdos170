import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

namespace Case71

def Outside (d : ℝ) : Prop :=
    ∀ r : ℝ, |r-d| ≤ 4/10^7 → 1/100 < r ∧ (r < 11*(501/72000) ∨ 15*(501/72000) < r)

theorem pick (d l : ℝ) (hd : 11/1000 < d) (hl : |l-78/1000| ≤ 1/10^7) :
    Outside d ∨ Outside (d+l) := by
  have h := (abs_le.mp hl).1
  by_cases k : d+4/10^7 < 11*(501/72000)
  · left
    intro r hr
    have w := abs_le.mp hr
    exact ⟨by linarith only [hd,w.1],Or.inl (by linarith only [k,w.2])⟩
  · right
    intro r hr
    have w := (abs_le.mp hr).1
    exact ⟨by linarith only [hd,h,w],Or.inr (by linarith only [k,h,w])⟩

theorem cross71 (x y u v : ℝ)
    (ha : |y-x-78/1000| ≤ 1/10^7) (hb : |v-u-102/1000| ≤ 1/10^7) :
    ∃ d, (d=x-u ∨ d=y-u ∨ d=v-x ∨ d=v-y) ∧ Outside d := by
  by_cases h : 11/1000 < x-u
  · rcases pick (x-u) (y-x) h ha with hd|hd
    · exact ⟨x-u,Or.inl rfl,hd⟩
    · exact ⟨x-u+(y-x),Or.inr (Or.inl (by ring)),hd⟩
  · have h' : 11/1000 < v-y := by
      linarith only [h,(abs_le.mp ha).2,(abs_le.mp hb).1]
    rcases pick (v-y) (y-x) h' ha with hd|hd
    · exact ⟨v-y,Or.inr (Or.inr (Or.inr rfl)),hd⟩
    · exact ⟨v-y+(y-x),Or.inr (Or.inr (Or.inl (by ring))),hd⟩

/-- w and z are the two moving target masses. -/
theorem target (t : ℝ) (ht : 0 ≤ t) (hu : t ≤ 1) :
    let w := (1-t)*(22/100)+t*(43/100)
    let z := (1-t)*(698/1000)+t*(384/1000)
    22/100 ≤ w ∧ 384/1000 ≤ z ∧ 12/100 < (9/10*w)*(9/10*z) := by
  dsimp only
  refine ⟨by linarith, by linarith, ?_⟩
  nlinarith only [ht,mul_nonneg ht (sub_nonneg.mpr hu)]

/-- Inputs from the second-moment integrals and L1 proximity. -/
theorem retain (w z m n : ℝ)
    (hw : 22/100 ≤ w) (hz : 384/1000 ≤ z)
    (h : 12/100 < (9/10*w)*(9/10*z))
    (ha : w - 5/10^12 ≤ m + (7/100)*(52/10^12+1/10^32)*((501/72000)/(1/10^7))^2)
    (hb : z - 5/10^12 ≤ n + (11/100)*(52/10^12+1/10^32)*((501/72000)/(1/10^7))^2) :
    12/100 < m*n := by
  exact h.trans_le (mul_le_mul (by linarith) (by linarith) (by linarith) (by linarith))

/-- K edge lower bounds are expressed after clearing the two d upper bounds. -/
theorem force (p H out : ℝ) (hp : 12/100 < p)
    (hh : 2*(198/10^5)^2*p ≤
      (H+16/10^7)*(25*(6091/2500))*((2239/500)^2*(78/1000+1/10^7)^2/2)*
        ((2239/500)^2*(102/1000+1/10^7)^2/2))
    (tr : ((1/100)^2/8)*H ≤ (1/500)*out) :
    4/10^9 < out := by
  have h : 8/10^7 < H := by linarith only [hp,hh]
  linarith only [h,tr]

theorem separate (t m n out H : ℝ) (ht : 0 ≤ t) (hu : t ≤ 1)
    (ha : (1-t)*(22/100)+t*(43/100) - 5/10^12 ≤
       m + (7/100)*(52/10^12+1/10^32)*((501/72000)/(1/10^7))^2)
    (hb : (1-t)*(698/1000)+t*(384/1000) - 5/10^12 ≤
       n + (11/100)*(52/10^12+1/10^32)*((501/72000)/(1/10^7))^2)
    (hh : 2*(198/10^5)^2*(m*n) ≤
      (H+16/10^7)*(25*(6091/2500))*((2239/500)^2*(78/1000+1/10^7)^2/2)*
        ((2239/500)^2*(102/1000+1/10^7)^2/2))
    (tr : ((1/100)^2/8)*H ≤ (1/500)*out)
    (small : out ≤ 5/10^12) : False := by
  obtain ⟨hw,hz,h⟩ := target t ht hu
  have hmn := retain _ _ m n hw hz h ha hb
  have r := force _ _ _ hmn hh tr
  linarith only [small,r]

#print axioms cross71
#print axioms target
#print axioms retain
#print axioms force
#print axioms separate
end Case71
