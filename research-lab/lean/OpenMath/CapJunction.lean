import Std

set_option autoImplicit false
set_option warningAsError true

namespace CapJunction

/-- Coordinates (u,v) stand for the doubled position u*(4*r+3)+v. -/
def Mark (r u v : Int) : Prop :=
  (∃ i, 0 ≤ i ∧ i < r ∧ u = 0 ∧ v = 2*i) ∨
  (∃ i, 1 ≤ i ∧ i ≤ r ∧ u = i ∧ v = -i) ∨
  (∃ j, 1 ≤ j ∧ j ≤ 2*r ∧ u = r+1+2*j ∧ v = -r-1) ∨
  (∃ i, 1 ≤ i ∧ i ≤ r ∧ u = 5*r+1+i ∧ v = i-r-1) ∨
  (∃ i, 0 ≤ i ∧ i ≤ r ∧ u = 6*r+2 ∧ v = 2*i) ∨
  (u = 2 ∧ v = 2*r)

/-- The normalized doubled distance (p,s) is the difference of two raw marks. -/
def Difference (r u v u' v' p s : Int) : Prop :=
  (p = u'-u ∧ s = v'-v) ∨ (p = u'-u-1 ∧ s = v'-v+(4*r+3))

/-- Five disjoint rows, one of them a progression indexed by k=0,...,r+1. -/
def Hole (r p s : Int) : Prop :=
  (p = r ∧ s = 3*r+2) ∨
  (∃ k, 0 ≤ k ∧ k ≤ r+1 ∧ p = 4*r+k ∧ s = k) ∨
  (p = 5*r ∧ s = r+2) ∨ (p = 5*r+1 ∧ s = r+3) ∨
  (p = 6*r+1 ∧ s = 2*r+3)

theorem hole_not_represented (r p s u v u' v' : Int) (hr : 5 ≤ r)
    (hx : Mark r u v) (hy : Mark r u' v') (hh : Hole r p s) :
    ¬ Difference r u v u' v' p s := by
  intro hd
  rcases hx with ⟨i, hi, hi', rfl, rfl⟩ | ⟨i, hi, hi', rfl, rfl⟩ |
    ⟨i, hi, hi', rfl, rfl⟩ | ⟨i, hi, hi', rfl, rfl⟩ |
    ⟨i, hi, hi', rfl, rfl⟩ | ⟨rfl, rfl⟩
  all_goals rcases hy with ⟨j, hj, hj', rfl, rfl⟩ | ⟨j, hj, hj', rfl, rfl⟩ |
    ⟨j, hj, hj', rfl, rfl⟩ | ⟨j, hj, hj', rfl, rfl⟩ |
    ⟨j, hj, hj', rfl, rfl⟩ | ⟨rfl, rfl⟩
  all_goals rcases hh with ⟨hp, hs⟩ | ⟨k, hk, hk', hp, hs⟩ | ⟨hp, hs⟩ |
    ⟨hp, hs⟩ | ⟨hp, hs⟩
  all_goals rcases hd with ⟨hdp, hds⟩ | ⟨hdp, hds⟩
  all_goals omega

private theorem unique_digits (q p s t w : Int) (hq : 0 < q)
    (hs : 0 ≤ s ∧ s < q) (hw : 0 ≤ w ∧ w < q)
    (heq : p*q+s = t*q+w) : p = t ∧ s = w := by
  have quot (a b : Int) (hb : 0 ≤ b ∧ b < q) : (a*q+b)/q = a := by
    rw [Int.add_comm, Int.add_mul_ediv_right _ _ (by omega : q ≠ 0),
        Int.ediv_eq_zero_of_lt hb.1 hb.2]
    omega
  have same := congrArg (fun n : Int => n/q) heq
  change (p*q+s)/q = (t*q+w)/q at same
  rw [quot p s hs, quot t w hw] at same
  subst t
  exact ⟨rfl, by omega⟩

private theorem remainder_bounds (r u v : Int) (hr : 5 ≤ r) (h : Mark r u v) :
    -r-1 ≤ v ∧ v ≤ 2*r := by
  rcases h with ⟨i, hi, hi', hu, hv⟩ | ⟨i, hi, hi', hu, hv⟩ |
    ⟨i, hi, hi', hu, hv⟩ | ⟨i, hi, hi', hu, hv⟩ |
    ⟨i, hi, hi', hu, hv⟩ | ⟨hu, hv⟩ <;> omega

/-- The listed holes are absent from the actual integer differences of the doubled marks. -/
theorem hole_not_integer_difference (r p s u v u' v' : Int) (hr : 5 ≤ r)
    (hx : Mark r u v) (hy : Mark r u' v') (hh : Hole r p s) :
    p*(4*r+3)+s ≠ (u'*(4*r+3)+v') - (u*(4*r+3)+v) := by
  intro heq
  let q := 4*r+3
  change p*q+s = (u'*q+v')-(u*q+v) at heq
  have hq : 0 < q := by dsimp [q]; omega
  have hs : 0 ≤ s ∧ s < q := by
    dsimp [q]
    rcases hh with ⟨hp, h⟩ | ⟨k, hk, hk', hp, h⟩ | ⟨hp, h⟩ |
      ⟨hp, h⟩ | ⟨hp, h⟩ <;> omega
  have bx := remainder_bounds r u v hr hx
  have by' := remainder_bounds r u' v' hr hy
  have hdiff : p*q+s = (u'-u)*q+(v'-v) := by rw [Int.sub_mul]; omega
  apply hole_not_represented r p s u v u' v' hr hx hy hh
  by_cases pos : 0 ≤ v'-v
  · left
    apply unique_digits q _ _ _ _ hq hs ⟨pos, by dsimp [q]; omega⟩ hdiff
  · right
    have hb : p*q+s = (u'-u-1)*q+(v'-v+q) := by
      rw [Int.sub_mul (u'-u) 1 q, Int.one_mul]
      omega
    apply unique_digits q _ _ _ _ hq hs _ hb
    dsimp [q]
    omega

#print axioms hole_not_represented
#print axioms hole_not_integer_difference
end CapJunction

