# Proof obligations — what a rigorous lower bound ρ > 2.4364 along this route still needs

These items are ordered by how much each one blocks.

## A. Blocking mathematics

**A1. All-ones separator lemma (open; the decisive item).**
- Needed: for every cell of the cover, the all-ones prefix 1ⁿ is separable at R = 2.4364, for some n with all n windows valid.
- Status: with 21 windows and features (0, 6, 14), the best float margin inside an ω₃ = 137 slab is 0 at 2.4364, and positive only up to ≈ 2.43634.
- Next probes:
  - 23–30 windows, now controllable through ω₃;
  - richer adjustment features, e.g. all l ≤ n;
  - additional real frequencies θₖ in the separator. The cost is |Cₖ|√(G(θₖ)/R)/κₖ, which is affine-concave in the law exactly as at θ.
- Falsification output if it fails: the dual of the separator linear program, a correlated measure on (mark, law), stored as an exact rational witness.

**A2. A third moment in the law class (supported by numerics; the proof part is trivial).**
- Lemma 2's proof covers every ω ≥ 2θ, so h_ω₃ ∈ [0, 1] for ω₃ ∈ {80, 110, 137, 150}. A one-line check is still owed per ω₃ used.
- The cover becomes 3-dimensional: boxes, or rectangles × slabs. Coverage of [−0.002, 1.002]³ must be proved, by closed slabs or by exact volume plus disjoint interiors, as in the paper.

## B. Engineering that must be done exactly (not hard, but large)

**B1. Extend `dual.py`'s `Box` to three slopes**, i.e. three moments, together with the sign rule z_i = ℓ_i − ε for λ_i ≥ 0 and u_i + ε for λ_i < 0. Re-run the packed-digit sign test. `repair()` is a two-variable cut generator; replace it with any untrusted proposer, since only the final digit test matters.

**B2. Generalize R in `verify.py`, `control.py`, `rules.py` and `short.py`.** The short-span lemma needs a new constant:
- at R = 2.4364, R − 2 − 1.944/θ = 0.0022776 > 9/4000, so the paper's ceiling constant must be raised, e.g. to 0.0023;
- slack at N = 500 is then 1.23 − 1.15 − 0.0022 ≈ 0.078 > 0;
- the simple bound itself fails at about R ≈ 2.43658, which is fine for 2.4364 and 2.4365.

**B3. For every cell:**
- re-centre the windows (w, b);
- take caps from an untrusted linear program;
- choose the smallest admissible ρ and r;
- re-optimize the separators and rebuild the prefix tree.

Only the exact verifier decides. About 60 CPU-hours (estimate).

**B4. An independent second implementation for at least the critical cells.** The authors' `--mode other` shares parser and reduction, so it does not count.

## C. Unrelated premises that remain open
- **C1. The forward transfer ρ ≤ B\*** (ARR / Eriksson): not audited. It is needed only for the upper end of the bracket.
- **C2. Lean.** The authors' Lean proof is conditional (`LocalChecks` and convergence are premises). Nothing here was Lean-checked.

## D. Closed this run (no further action)
- The analytic chain of v2 (§§2–4, 6) was checked by hand. Two obligations remain owed:
  - an independent human reading;
  - the exact replay of all 182 cases (see the logs).
- C1 and C2 as extra law constraints: valid, and useless at the binding laws.
- Two-moment rectangle refinement for deep windows: does not work (irreducible caps).
