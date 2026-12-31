import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Topology.Instances.Real.Lemmas
import Mathlib.Topology.Order.OrderClosed

/- Exact interfaces for the audit. No analytic or enclosure theorem is postulated.
   u + iv is the common mark mean. a + ib is the group coefficient. -/
namespace Local170
open Finset Filter Topology

theorem identity (D z u v a b σ : ℝ) :
    D^2*(a^2+b^2+z^2*σ) - 2*D*z*(u*a-v*b) =
      (D*a-z*u)^2 + (D*b+z*v)^2 + z^2*(D^2*σ-(u^2+v^2)) := by ring

theorem charge (D z u v a b σ : ℝ) (hd : 0 < D) (hz : 0 < z)
    (hu : u^2+v^2 ≤ D^2*σ) :
    u*a-v*b ≤ D*((a^2+b^2)/z + z*σ)/2 := by
  have hs := mul_nonneg (sq_nonneg z) (sub_nonneg.mpr hu)
  have hh := identity D z u v a b σ
  have hx : 2*D*z*(u*a-v*b) ≤ D^2*(a^2+b^2+z^2*σ) := by
    linarith only [hh, hs, sq_nonneg (D*a-z*u), sq_nonneg (D*b+z*v)]
  apply le_of_mul_le_mul_left _ (show 0 < 2*D*z by positivity)
  refine hx.trans_eq ?_
  field_simp

theorem tight (D z u v a b σ : ℝ) (_hd : 0 < D) (hz : 0 < z)
    (hu : u^2+v^2 ≤ D^2*σ) :
    (2*D*z*(u*a-v*b) = D^2*(a^2+b^2+z^2*σ)) ↔
    D*a=z*u ∧ D*b= -(z*v) ∧ u^2+v^2=D^2*σ := by
  have hh := identity D z u v a b σ
  constructor
  · intro h
    have hs := mul_nonneg (sq_nonneg z) (sub_nonneg.mpr hu)
    have ha : (D*a-z*u)^2 = 0 := by
      linarith only [hh,hs,h,sq_nonneg (D*a-z*u),sq_nonneg (D*b+z*v)]
    have hb : (D*b+z*v)^2 = 0 := by
      linarith only [hh,hs,h,ha,sq_nonneg (D*b+z*v)]
    have hc : z^2*(D^2*σ-(u^2+v^2))=0 := by linarith only [hh,h,ha,hb]
    have he := (mul_eq_zero.mp hc).resolve_left (pow_ne_zero 2 hz.ne')
    exact ⟨sub_eq_zero.mp (sq_eq_zero_iff.mp ha),eq_neg_of_add_eq_zero_left (sq_eq_zero_iff.mp hb),
      (sub_eq_zero.mp he).symm⟩
  · rintro ⟨ha,hb,hc⟩
    rw [ha,hb,hc] at hh
    linarith only [hh]

theorem joint {ι : Type*} (s : Finset ι) (p a b : ι → ℝ) (D z u v σ : ℝ)
    (hd : 0 < D) (hz : 0 < z) (hu : u^2+v^2 ≤ D^2*σ)
    (hp : ∀ j ∈ s, 0 ≤ p j) (hm : ∑ j ∈ s, p j = 1) :
    ∑ j ∈ s, p j*(u*a j-v*b j) ≤
      (D/2) * ((∑ j ∈ s, p j*(a j^2+b j^2))/z + z*σ) := by
  calc
    _ ≤ ∑ j ∈ s, ((D/2) * ((p j*(a j^2+b j^2))/z + p j*(z*σ))) := by
      refine sum_le_sum fun j hj => ?_
      refine (mul_le_mul_of_nonneg_left (charge D z u v (a j) (b j) σ hd hz hu) (hp j hj)).trans_eq ?_
      ring
    _ = _ := by
      rw [← mul_sum, sum_add_distrib, ← sum_mul, hm, one_mul]
      simp only [div_eq_mul_inv, sum_mul]

/-- The finite dual calculation only needs the two endpoint signs for this row. -/
theorem plane {ι : Type*} (s : Finset ι) (p h k w : ι → ℝ) (x y a b μ : ℝ)
    (hp : ∀ j ∈ s, 0 ≤ p j) (hm : ∑ j ∈ s, p j = 1)
    (hx : x * (a - ∑ j ∈ s, p j * h j) ≤ 0)
    (hy : y * (b - ∑ j ∈ s, p j * k j) ≤ 0)
    (he : ∀ j ∈ s, μ ≤ w j + x * (a - h j) + y * (b - k j)) :
    μ ≤ ∑ j ∈ s, p j * w j := by
  have H : ∑ j ∈ s, p j * μ ≤ ∑ j ∈ s,
      (p j * w j + (p j * (x*a) - x*(p j*h j)) + (p j*(y*b)-y*(p j*k j))) := by
    refine sum_le_sum fun j hj => ?_
    refine (mul_le_mul_of_nonneg_left (he j hj) (hp j hj)).trans_eq ?_
    ring
  rw [← sum_mul, hm, one_mul, sum_add_distrib, sum_add_distrib,
      sum_sub_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum,
      ← sum_mul, ← sum_mul, hm] at H
  linarith only [H,hx,hy]

/-- A nonzero asymptotic gap must be uniform or supported by an extra argument. -/
theorem epsilonLift (f : ℕ → ℝ) (ρ B : ℝ) (hc : Tendsto f atTop (𝓝 ρ))
    (offers : ∀ ε : ℝ, 0 < ε → ∀ K : ℕ, ∃ n > K, f n ≤ B+ε) : ρ ≤ B := by
  by_contra! hh
  have h : ∀ᶠ n in atTop, B+(ρ-B)/2 < f n :=
    hc.eventually (lt_mem_nhds (by linarith))
  obtain ⟨K,hK⟩ := eventually_atTop.1 h
  obtain ⟨n,hn,hw⟩ := offers ((ρ-B)/2) (by linarith) K
  exact (not_lt.mpr hw) (hK n hn.le)

/-- A strict per-N lower bound and a strict lower exclusion at the limit
    yield one strict uniform bound for all N, including the initial segment. -/
theorem uniformGap (f : ℕ → ℝ) (ρ R : ℝ) (hc : Tendsto f atTop (𝓝 ρ))
    (fin : ∀ n : ℕ, 0 < n → R < f n) (inf : R < ρ) :
    ∃ b : ℝ, R < b ∧ ∀ n : ℕ, 0 < n → b ≤ f n := by
  have tail : ∀ᶠ n in atTop, (R+ρ)/2 < f n := hc.eventually (lt_mem_nhds (by linarith))
  obtain ⟨K,hK⟩ := eventually_atTop.1 tail
  have pre : ∀ j : ℕ, ∃ b : ℝ, R < b ∧ b ≤ (R+ρ)/2 ∧ ∀ n : ℕ, 0 < n → n ≤ j → b ≤ f n := by
    intro j
    induction j with
    | zero =>
      exact ⟨(R+ρ)/2, by linarith, le_rfl, fun n hn hn0 => False.elim (hn.not_ge hn0)⟩
    | succ j ih =>
      obtain ⟨b,hb,ht,hf⟩ := ih
      refine ⟨min b (f (j+1)), lt_min hb (fin _ (Nat.succ_pos _)),
         (min_le_left _ _).trans ht, ?_⟩
      intro n hn hnj
      rcases hnj.eq_or_lt with he|he
      · rw [he]; exact min_le_right _ _
      · exact (min_le_left _ _).trans (hf n hn (Nat.le_of_lt_succ he))
  obtain ⟨b,hb,ht,hf⟩ := pre K
  refine ⟨b,hb,fun n hn => ?_⟩
  rcases le_total n K with h|h
  · exact hf n hn h
  · exact ht.trans (hK n h).le

#print axioms charge
#print axioms tight
#print axioms joint
#print axioms plane
#print axioms epsilonLift
#print axioms uniformGap

/-- A scalar endpoint cannot be lost by taking a one-sided trace. -/
theorem leftTrace (a b L : ℝ) (h : ∀ t : ℝ, 0 < t → t < 1 → L ≤ (1-t)*a+t*b) : L ≤ a := by
  by_contra! ha
  have hmid := h (1/2) (by norm_num) (by norm_num)
  have hba : 0 < 2*(b-a) := by linarith
  let t := (L-a)/(2*(b-a))
  have ht : 0 < t := div_pos (by linarith) hba
  have h1 : t < 1 := (div_lt_iff₀ hba).mpr (by linarith)
  have h2 : t*(2*(b-a))=L-a := div_mul_cancel₀ _ hba.ne'
  linarith only [ha,h2,h t ht h1]

theorem bothTraces (a b L : ℝ) (h : ∀ t : ℝ, 0 < t → t < 1 → L ≤ (1-t)*a+t*b) :
    L ≤ a ∧ L ≤ b := by
  refine ⟨leftTrace a b L h, leftTrace b a L ?_⟩
  intro t ht h1
  have g := h (1-t) (by linarith) (by linarith)
  linarith

/-- Cost convergence of step majorants suffices. No claim that the offers exist. -/
theorem liftProfiles (f g : ℕ → ℝ) (ρ B : ℝ) (hf : Tendsto f atTop (𝓝 ρ))
    (hg : Tendsto g atTop (𝓝 B))
    (transfer : ∀ ν : ℕ, 2 ≤ ν → ∀ ε : ℝ, 0 < ε → ∀ K : ℕ, ∃ n > K, f n ≤ g ν+ε) :
    ρ ≤ B := by
  apply epsilonLift f ρ B hf
  intro ε hε K
  have h : ∀ᶠ i in atTop, g i < B+ε/2 := hg.eventually (gt_mem_nhds (by linarith))
  obtain ⟨j,hj⟩ := eventually_atTop.1 h
  obtain ⟨n,hn,hw⟩ := transfer (j+2) (by omega) (ε/2) (by linarith) K
  exact ⟨n,hn,by linarith [hj (j+2) (by omega)]⟩

def mn : ℕ := 18286531647673925161498926054487584349556223565945974889537045252617823
def md : ℕ := 7340310099073285178007320076652496169372819032872893778249471764725760
def tn : ℕ := 13866842223167558038152245155365550010625
def td : ℕ := 5444517870735015415413993718908291383296
def ceiling : ℕ := 2436776637802091835934739846898604421
/-- The new ceiling lies strictly between the costs at the two floors, after clearing denominators. -/
theorem exactBracket :
    td < tn * 10^30 ∧ 12*td < tn * 10^38 ∧
    mn^2 * td * 10^38 * 10^36 < ceiling * md^2 * (tn*10^38-12*td) ∧
    ceiling * md^2 * (tn*10^30-td) < mn^2 * td * 10^30 * 10^36 := by
  decide +kernel
#print axioms bothTraces
#print axioms liftProfiles
#print axioms exactBracket


noncomputable def mix (x y s : ℝ) := (1-s)*x+s*y
noncomputable def old (a b c d z s : ℝ) :=
  mix (a^2+b^2) (c^2+d^2) s / z + z*s
noncomputable def gap (a b c d z w s : ℝ) :=
  old a b c d z s - ((mix a c s)^2+(mix b d s)^2)/w - w*s

set_option maxHeartbeats 800000 in
theorem chord (a b c d z w x y t : ℝ) (hw : 0 < w) (ht : 0 ≤ t) (ht' : t ≤ 1) :
    mix (gap a b c d z w x) (gap a b c d z w y) t ≤ gap a b c d z w (mix x y t) := by
  have e : gap a b c d z w (mix x y t) - mix (gap a b c d z w x) (gap a b c d z w y) t =
      t*(1-t)*(x-y)^2*((a-c)^2+(b-d)^2)/w := by
    unfold gap old mix
    ring
  exact sub_nonneg.mp (e.symm ▸ div_nonneg
    (mul_nonneg (mul_nonneg (mul_nonneg ht (sub_nonneg.mpr ht')) (sq_nonneg _))
       (add_nonneg (sq_nonneg _) (sq_nonneg _))) hw.le : (0 : ℝ) ≤ _)

theorem endpoint (a b c d z w x y t D D₀ u v A B : ℝ)
    (hw : 0 < w) (ht : 0 ≤ t) (ht' : t ≤ 1)
    (hd : 0 < D₀) (hle : D₀ ≤ D)
    (hu : u^2+v^2 ≤ D^2 * mix x y t)
    (hx : 0 ≤ gap a b c d z w x) (hy : 0 ≤ gap a b c d z w y)
    (ex : A+B*x < D₀/2*gap a b c d z w x)
    (ey : A+B*y < D₀/2*gap a b c d z w y) :
    let s := mix x y t
    u*mix a c s - v*mix b d s + (A+B*s) < D/2*old a b c d z s := by
  let s := mix x y t
  let g := gap a b c d z w
  have hc : mix (g x) (g y) t ≤ g s := chord a b c d z w x y t hw ht ht'
  have h0 : 0 ≤ mix (g x) (g y) t :=
    add_nonneg (mul_nonneg (sub_nonneg.mpr ht') hx) (mul_nonneg ht hy)
  have h1 : D₀/2*mix (g x) (g y) t ≤ D/2*g s :=
    mul_le_mul (by linarith only [hle]) hc h0 (by linarith only [hd,hle])
  have h2 : A+B*s < D₀/2*mix (g x) (g y) t := by
    have H := mul_pos (lt_min (sub_pos.mpr ex) (sub_pos.mpr ey)) (show (0:ℝ) < 1 by norm_num)
    have J := mul_le_mul_of_nonneg_left (min_le_left (D₀/2*g x-(A+B*x)) (D₀/2*g y-(A+B*y))) (sub_nonneg.mpr ht')
    have K := mul_le_mul_of_nonneg_left (min_le_right (D₀/2*g x-(A+B*x)) (D₀/2*g y-(A+B*y))) ht
    change 0 < min (D₀/2*g x-(A+B*x)) (D₀/2*g y-(A+B*y)) * 1 at H
    change A+B*((1-t)*x+t*y) < D₀/2*((1-t)*g x+t*g y)
    linarith only [H,J,K]
  have h3 := charge D w u v (mix a c s) (mix b d s) s (hd.trans_le hle) hw hu
  have h4 := h2.trans_le h1
  change u*mix a c s - v*mix b d s + (A+B*s) < D/2*old a b c d z s
  unfold g gap at h4
  linarith only [h3,h4]

theorem averageStrict {ι : Type*} (s : Finset ι) (p f : ι → ℝ) (m : ℝ)
    (hp : ∀ j ∈ s, 0 ≤ p j) (hm : ∑ j ∈ s, p j = 1)
    (h : ∀ j ∈ s, f j < m) : ∑ j ∈ s, p j * f j < m := by
  obtain ⟨i,hi,hi'⟩ : ∃ i ∈ s, 0 < p i := by
    by_contra! hh
    have hz := sum_nonpos hh
    linarith only [hz,hm]
  calc
    _ < ∑ j ∈ s, p j * m := sum_lt_sum (fun j hj => mul_le_mul_of_nonneg_left (h j hj).le (hp j hj))
      ⟨i,hi,mul_lt_mul_of_pos_left (h i hi) hi'⟩
    _ = m := by rw [← sum_mul,hm,one_mul]
#print axioms chord
#print axioms endpoint
#print axioms averageStrict

/-- Full signed residual, before adding the affine allowance and removing the requested margin. -/
noncomputable def residual (u v D z s a b : ℝ) : ℝ :=
  u*a - v*b - D/2*((a^2+b^2)/z + z*s)

/-- Conditional band exclusion. The archive must independently imply nonnegativity
    in hpass. r is the actual nonstar part of the lag law. Neither renormalized
    weights nor a probabilistic independence hypothesis are passed in. -/
theorem reject {ι : Type*} (I : Finset ι) (r a b w : ι → ℝ)
    (c d z x y t s D D₀ u v A B : ℝ)
    (ht : 0 ≤ t) (ht' : t ≤ 1) (hs : s = mix x y t) (hstar : s < 1)
    (hr : ∀ j ∈ I, 0 ≤ r j) (htot : ∑ j ∈ I, r j = 1-s)
    (hd : 0 < D₀) (hle : D₀ ≤ D) (hu : u^2+v^2 ≤ D^2*s)
    (hedge : ∀ j ∈ I, 0 < w j ∧
        0 ≤ gap (a j) (b j) c d z (w j) x ∧ 0 ≤ gap (a j) (b j) c d z (w j) y ∧
        A+B*x < D₀/2*gap (a j) (b j) c d z (w j) x ∧
        A+B*y < D₀/2*gap (a j) (b j) c d z (w j) y)
    (hpass : 0 ≤ (∑ j ∈ I, r j*residual u v D z s (a j) (b j)) +
       s*residual u v D z s c d + (A+B*s)) : False := by
  let f := residual u v D z s
  let q := fun j => r j/(1-s)
  have hdv := sub_pos.mpr hstar
  have hq : ∑ j ∈ I, q j = 1 := by
    unfold q
    simp only [div_eq_mul_inv, ← sum_mul, htot, mul_inv_cancel₀ hdv.ne']
  have hp : ∀ j ∈ I, 0 ≤ q j := fun j hj => div_nonneg (hr _ hj) hdv.le
  have hneg : ∀ j ∈ I, (1-s)*f (a j) (b j) < -(s*f c d + (A+B*s)) := by
    intro j hj
    obtain ⟨hw,hx,hy,ex,ey⟩ := hedge j hj
    have h := endpoint (a j) (b j) c d z (w j) x y t D D₀ u v A B hw ht ht' hd hle
       (hs ▸ hu : u^2+v^2 ≤ D^2*mix x y t) hx hy ex ey
    dsimp only at h
    rw [← hs] at h
    have eq : (1-s)*f (a j) (b j) + (s*f c d + (A+B*s)) =
        (u*mix (a j) c s - v*mix (b j) d s + (A+B*s)) - D/2*old (a j) (b j) c d z s := by
      unfold f residual old mix
      ring
    linarith only [eq,h]
  have hstrict := averageStrict I q (fun j => (1-s)*f (a j) (b j))
    (-(s*f c d+(A+B*s))) hp hq hneg
  have step : ∀ j, q j*((1-s)*f (a j) (b j)) = r j*f (a j) (b j) := by
    intro j
    rw [← mul_assoc]
    unfold q
    rw [div_mul_cancel₀ _ hdv.ne']
  simp only [step] at hstrict
  unfold f at hstrict
  linarith only [hstrict,hpass]

#print axioms reject

/- Closed natural arithmetic only. Reflect the common sign of the imaginary coordinates.
   upper uses C = shift, lower uses C = star_charge. -/
namespace Bands
def S : Nat := 1000000000
def K : Nat := 2000000
def J : Nat := 28539
def sq (t a b c d : Nat) : Nat := ((S-t)*a+t*c)^2+((S-t)*b+t*d)^2
def lin (t a b c d : Nat) : Nat := (S-t)*(a^2+b^2)+t*(c^2+d^2)
def due (upper : Bool) (C t : Nat) : Nat := if upper then S^2*C*(S-t) else C*t
def test (upper : Bool) (C M Z c d a b W t : Nat) : Bool :=
  let L := S*W*(lin t a b c d+Z^2*t)
  let R := S*W*Z*W*t + Z*sq t a b c d
  decide (R < L ∧ K*Z*W*due upper C t < J*S*(L-R)+K*Z*W*M*S^3)
def obstruction (upper : Bool) (C M Z c d a b t : Nat) : Bool :=
  let U := J*(lin t a b c d + Z^2*t)*S^2 + K*Z*M*S^3
  let V := K*Z*due upper C t
  decide (V < U ∧ (U-V)^2 < 4*J^2*Z^2*S^3*t*sq t a b c d)
def band (upper : Bool) (t X C M Z c d : Nat) (rows : List (Nat × Nat × Nat)) : Bool :=
  let nextT := if upper then X-1 else X+1
  decide (0 < t ∧ t < S ∧ 1 < X ∧ X+1 < S ∧ 0 < Z ∧ 0 < C ∧ 0 < M ∧ rows.length = 10) &&
  (if upper then decide (X < t) else decide (t < X ∧ J*S^2*Z ≤ K*(C-1))) &&
  (rows.all fun (a,b,W) =>
    decide (0 < W ∧ W^2*X*S ≤ sq X a b c d ∧ sq X a b c d < (W+1)^2*X*S) &&
    test upper C M Z c d a b W t && test upper C M Z c d a b W X) &&
  (rows.any fun (a,b,_) => obstruction upper C M Z c d a b nextT)
set_option maxRecDepth 4096
set_option maxHeartbeats 1000000
theorem r15lo : band false 101254367 101258849 456632152474934476339652 46236 32000000 7165878 7421201
    [(7029077,8918661,35339987),(7145822,7842646,33247528),(7210508,7299035,32260316),(7263006,7364151,32495390),(7265736,7366403,32505332),(7268707,7367532,32513491),(7283896,7416039,32641283),(7169808,7419906,32424360),(7127794,7349226,32198391),(7135772,7356931,32229700)] = true := by decide +kernel
#print axioms r15lo
theorem r15hi : band true 321055000 320791577 1200000 814734 13174829 3781627 6410584
    [(4801182,5536907,12957183),(4884448,5367388,12858524),(4975991,5461277,13014979),(4988467,5539818,13098056),(4988620,5541716,13099955),(4989439,5543758,13102485),(4820456,5968580,13384909),(4290033,8380620,15500304),(3896994,9007781,15961112),(3916550,9439804,16440822)] = true := by decide +kernel
#print axioms r15hi
theorem r70lo : band false 77716822 77717807 456632152474934476339652 35488 32000000 6207161 6538684
    [(6164098,7807952,35414163),(6242051,6913196,33326949),(6281646,6397030,32173699),(6329418,6452417,32415196),(6329423,6454695,32420595),(6329972,6454109,32420479),(6337324,6474815,32486469),(6225491,6510406,32314098),(6188820,6438437,32058242),(6190244,6438765,32062288)] = true := by decide +kernel
#print axioms r70lo
theorem r70hi : band true 257770000 257564469 1200000 890676 17559467 4581697 7695937
    [(5501933,6861357,17379160),(5718544,6625553,17297676),(5789420,6673335,17416753),(5789711,6716636,17466772),(5792307,6725764,17479617),(5791396,6720104,17472283),(5603036,6886967,17497771),(5296365,9859603,20915036),(5373319,12474468,24384074),(4887652,10530002,21509639)] = true := by decide +kernel
#print axioms r70hi
theorem r71lo : band false 82642158 82675782 1712370571781004286273692 141514 120000000 24773447 25261328
    [(21181015,34466424,138999115),(23367278,28986694,128912598),(24650472,25101105,122412304),(24988745,25316575,123659249),(24988149,25327812,123683437),(24971127,25286242,123550888),(24953464,25255987,123442609),(25006953,26687273,126849284),(24630632,26528297,125658419),(24728436,26460105,125712691)] = true := by decide +kernel
#print axioms r71lo
theorem r71hi : band true 186008334 185904534 1200000 976790 27123139 6123712 10064457
    [(7151210,9514543,27532875),(7374799,8940771,26920520),(7479369,9001150,27132011),(7444310,8962828,27034220),(7448147,8979937,27064105),(7428176,8935006,26974092),(7356408,9098262,27134372),(6625889,12433182,31673536),(6387953,13353664,33007661),(5525175,12274614,30462945)] = true := by decide +kernel
#print axioms r71hi
theorem r74lo : band false 91112725 91113868 456632152474934476339652 41605 32000000 6619180 7028488
    [(6740178,7239967,32698798),(6762883,7106415,32452840),(6754585,7032759,32275175),(6720938,6957532,32041665),(6720867,6957708,32041898),(6738085,6989214,32146194),(6749443,7020024,32236785),(6665497,7092040,32219940),(6592690,6923554,31700702),(6615616,6989784,31892891)] = true := by decide +kernel
#print axioms r74lo
theorem r74hi : band true 284314167 284276244 1200000 858823 20088307 5528458 8937552
    [(6943670,7887967,19653586),(6959192,7940741,19721957),(6948653,8114766,19896465),(6983847,8219332,20036141),(6984257,8220039,20037228),(6965934,8226635,20029098),(6726883,8437322,20059825),(5499621,9450345,20279515),(5698766,12810814,24385414),(4883287,11392205,22195165)] = true := by decide +kernel
#print axioms r74hi
theorem r75lo : band false 77327012 77327050 456632152474934476339652 35310 32000000 6130455 6428990
    [(6301316,7366769,34632414),(6221128,6667247,32727089),(6260521,6461732,32323017),(6259146,6439832,32267660),(6258676,6439838,32266588),(6263272,6445518,32290734),(6263665,6450877,32304405),(6140405,6433793,31980017),(6089700,6329052,31612667),(6107294,6380346,31775904)] = true := by decide +kernel
#print axioms r75lo
theorem r75hi : band true 239315000 239124487 1200000 912822 22447911 5655836 9443504
    [(6924932,8233025,22070234),(6946522,8216831,22070987),(6982583,8293253,22199276),(7006625,8409972,22365742),(7007822,8413733,22371512),(7008497,8414890,22373579),(6707633,8539578,22246498),(6262207,11652390,25961346),(6185696,13265307,28133755),(5380395,12393767,26369694)] = true := by decide +kernel
#print axioms r75hi
end Bands

end Local170
