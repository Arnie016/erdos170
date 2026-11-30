import json
from pathlib import Path
from itertools import accumulate
M,A,S,c,w = json.loads(Path("candidate.json").read_text())
N=len(w)
prefix=list(accumulate(w,initial=0))
def chunks(xs):
 return "[\n"+",\n".join("  "+str(xs[i:i+20]) for i in range(0,len(xs),20))+"\n]"
code=f'''import Lean

namespace Lp480
def M : Nat := {M}
def A : Nat := {A}
def S : Nat := {S}
def c : Nat := {c}
def N : Nat := {N}
def ws : List (List Nat) := {chunks(w)}
def ps : List (List Nat) := {chunks(prefix)}
def get (cs : List (List Nat)) (i : Nat) : Nat := (cs[i / 20]?.getD [])[i % 20]?.getD 0
def w := get ws
def p := get ps
def lhs (e i : Nat) :=
  let d := i+e
  let end₁ := N-d
  let start₁ := min end₁ (A-d)
  let start₂ := min N (A+d)
  M*(w i + if A ≤ i then c else 0) + (p end₁-p start₁) + (p N-p start₂)

def check (P : Nat → Bool) (start : Nat) : Nat → Bool
  | 0 => true
  | n+1 => P (start+n) && check P start n

theorem check_ok {{P : Nat → Bool}} {{start n : Nat}} (h : check P start n = true) :
    ∀ i < n, P (start+i) = true := by
  induction n with
  | zero => intro i hi; omega
  | succ n ih =>
    simp only [check, Bool.and_eq_true] at h
    intro i hi
    by_cases e : i=n
    · subst i; exact h.1
    · exact ih h.2 i (by omega)

set_option maxHeartbeats 0
set_option maxRecDepth 20000

def good (i : Nat) : Bool :=
  decide (p (i+1) = p i + w i ∧ M*S ≤ lhs 0 i ∧ M*S ≤ lhs 1 i)

'''
for j in range(N//20):
 code+=f'theorem block{j} : check good {20*j} 20 = true := by decide\n'
code+=f'''theorem all_good (i : Nat) (hi : i < N) : good i = true := by
  have b : i/20 < {N//20} := by unfold N at hi; omega
  have j : i%20 < 20 := Nat.mod_lt _ (by decide)
  have h : i = 20 * (i/20) + i%20 := by omega
  have hb : check good (20*(i/20)) 20 = true := by
'''
# omega derives 84 alternatives; split via nested by_cases to avoid mathlib.
for j in range(N//20):
 code+=f'    by_cases he : i/20 = {j}\n    · rw [he]; exact block{j}\n'
code+='''    omega
  have v := check_ok hb (i%20) j
  exact h ▸ v
theorem endpoints : p 0 = 0 ∧ p N = 3480965834 := by decide

#print axioms all_good
#print axioms endpoints
end Lp480
'''
Path("Lp480.lean").write_text(code)
