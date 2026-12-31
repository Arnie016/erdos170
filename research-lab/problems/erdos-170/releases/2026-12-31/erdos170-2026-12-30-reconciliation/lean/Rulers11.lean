namespace Rulers11
def A : List Nat := [0,1,2,6,8,11]
def B : List Nat := [0,1,6,7,9,11]
def reflected (s : List Nat) := (s.map (fun x => 11-x)).reverse
def count (s : List Nat) (d : Nat) : Nat :=
  (s.filter (fun x => s.contains (x+d))).length
def triple (s : List Nat) : Nat :=
  (s.filter (fun x => s.contains (x+1) && s.contains (x+2))).length
def complete (s : List Nat) : Bool :=
  s.all (fun x => decide (x ≤ 11)) && (List.range 12).all (fun d => decide (0 < count s d))
theorem same_pairs :
  A.Nodup ∧ B.Nodup ∧ complete A = true ∧ complete B = true ∧
  (List.range 12).map (count A) = (List.range 12).map (count B) ∧
  A ≠ B ∧ A ≠ reflected B ∧ triple A = 1 ∧ triple B = 0 ∧ triple (reflected B) = 0 := by
  decide +kernel
#print axioms same_pairs
end Rulers11
