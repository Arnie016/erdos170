import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace ShortLag

/-- q is positive-lag probability below 11h, E is folded excess in [r,11h).
  K is total pair mass at distance at most r, P its heavy-heavy part. -/
theorem accounting (q E K P N s : ℝ)
    (hq : q ≤ 1/10^14) (hs : 0 ≤ s)
    (hE : 9*(1/10^7)^2 * E ≤ (1/500)*q)
    (hk : 6091/2500-2 ≤ K+E+35/1000*(1-s))
    (hp : K ≤ P+2*(1/2000)*(8/5))
    (hn : 7/100*(N-1) ≤ (1/2000)*(8/5)+E) :
    2/5 < K ∧ 399/1000 + 35/1000*s < P ∧ N ≤ 1015/1000 := by
  have e : E ≤ 1/4500 := by linarith only [hq,hE]
  exact ⟨by linarith, by linarith, by linarith⟩

/-- N is the squared norm of the smoothed remainder, B the maximum needed
    negative projection of the unsmoothed remainder. -/
theorem cancellation (B N : ℝ)
    (hn : N ≤ 1015/1000)
    (h : (995/1000*B)^2 ≤ (22/7)/(2*(2239/500))*N) : B ≤ 6/10 := by
  by_contra! hh
  have D := pow_le_pow_left₀ (by norm_num : (0:ℝ) ≤ 6/10) hh.le 2
  linarith only [D,hn,h]

theorem squareGap (v s A : ℝ) (hv : v^2 ≤ 1/500*s)
    (ha : 0 ≤ A) (hle : A ≤ 61/100+v) :
    A^2 < 399/1000+35/1000*s := by
  have hu := pow_le_pow_left₀ ha hle 2
  have g := sq_nonneg (1650*v-61)
  linarith only [hu,hv,g]

/-- The measure-theoretic assumptions are explicit. Hit d says that a
    ball of radius r has mass at least d. -/
theorem required (q E K P N s v A B : ℝ) (Hit : ℝ → Prop)
    (hs : 0 ≤ s) (hs' : s ≤ 1)
    (hE : 9*(1/10^7)^2 * E ≤ (1/500)*q)
    (hk : 6091/2500-2 ≤ K+E+35/1000*(1-s))
    (hp : K ≤ P+2*(1/2000)*(8/5))
    (hn : 7/100*(N-1) ≤ (1/2000)*(8/5)+E)
    (hb : (995/1000*B)^2 ≤ (22/7)/(2*(2239/500))*N)
    (hv : v^2 ≤ 1/500*s) (ha : 0 ≤ A) (haa : P ≤ A^2)
    (hfirst : 2/5 < K → Hit (1/4))
    (hsecond : A*(59/100) < P → Hit (59/100))
    (phase : ∀ m, 0 < m → Hit m →
      A ≤ v+B+(2239/500)*(1/10^7)*(8/5)+(584/10^5)/m) :
    1/10^14 < q := by
  by_contra! hq
  obtain ⟨k,p,n⟩ := accounting q E K P N s hq hs hE hk hp hn
  have bb := cancellation B N n hb
  have vv : v ≤ 45/1000 := by
    by_contra! hh
    have w := pow_le_pow_left₀ (by norm_num : (0:ℝ) ≤ 45/1000) hh.le 2
    linarith only [hv,hs',w]
  have first := phase (1/4) (by norm_num) (hfirst k)
  have cap : A < 67/100 := by linarith only [vv,bb,first]
  have h : A*(59/100) < P := by linarith only [cap,p,hs]
  have second := phase (59/100) (by norm_num) (hsecond h)
  have last : A ≤ 61/100+v := by linarith only [bb,second]
  exact (not_lt_of_ge (p.le.trans haa)) (squareGap v s A hv ha last)

#print axioms accounting
#print axioms cancellation
#print axioms squareGap
#print axioms required
end ShortLag
