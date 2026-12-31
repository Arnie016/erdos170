import Init

/- No Mathlib or native code generation. An ordered additive target suffices.
   X j k is the integrated overlap on the j-th cell for lag k/n.
   Y j k is its constant majorant H_j H_{j+k}/n before padding. -/
namespace Cropped
variable {F : Type} [Zero F] [Add F] [LE F]

def total : Nat → (Nat → F) → F
  | 0, _ => 0
  | m+1, f => total m f + f m

theorem padded (fz : ∀ a : F, a+0=a) (n k : Nat) (f : Nat → F) :
    total n (fun j => if j+k<n then f j else 0) = total (n-k) f := by
  have mid : ∀ m, m ≤ n-k →
      total m (fun j => if j+k<n then f j else 0) = total m f := by
    intro m
    induction m with
    | zero => intro _; rfl
    | succ j ih =>
      intro h
      simp only [total,ih (by omega),if_pos (show j+k<n by omega)]
  have tail : ∀ d, total (n-k+d) (fun j => if j+k<n then f j else 0) =
      total (n-k) f := by
    intro d
    induction d with
    | zero => exact mid _ (by omega)
    | succ d ih =>
      rw [← Nat.add_assoc, total, if_neg (by omega), fz]
      exact ih
  have e := tail (n-(n-k))
  rw [show n-k+(n-(n-k))=n by omega] at e
  exact e

variable (zr : (0:F) ≤ 0)
  (addLe : ∀ {a b c d : F}, a ≤ b → c ≤ d → a+c ≤ b+d)

include zr addLe in
theorem sumBound (n : Nat) (f g : Nat → F) (h : ∀ j, j<n → f j ≤ g j) :
    total n f ≤ total n g := by
  induction n with
  | zero => exact zr
  | succ j ih =>
    exact addLe (ih fun i hi => h i (by omega)) (h j (by omega))

include zr addLe in
theorem score (fz : ∀ a : F, a+0=a)
    (chain : ∀ {a b c : F}, a ≤ b → b ≤ c → a ≤ c)
    (n : Nat) (h H : Nat → F) (X Y : Nat → Nat → F) (L : F)
    (floor : ∀ k, k≤n → L ≤ h k + total (n-k) (fun j => X j k))
    (cell : ∀ i k, i<n → i≤k → k≤i+1 → h k ≤ H i)
    (overlap : ∀ j k, j+k<n → X j k ≤ Y j k)
    (i e : Nat) (hi : i<n) (he : e≤1) :
    L ≤ H i + total n (fun j => if j+(i+e)<n then Y j (i+e) else 0) := by
  rw [padded fz n (i+e) (fun j => Y j (i+e))]
  apply chain (floor (i+e) (by omega))
  refine addLe (cell i (i+e) hi (by omega) (by omega)) ?_
  exact sumBound zr addLe _ _ _ fun j hj => overlap j (i+e) (by omega)

theorem endpoint (fz : ∀ a : F, a+0=a) (n : Nat) (f : Nat → F) :
    total n (fun j => if j+n<n then f j else 0) = 0 := by
  rw [padded fz n n f, Nat.sub_self]
  rfl

#print axioms padded
#print axioms score
#print axioms endpoint
end Cropped
