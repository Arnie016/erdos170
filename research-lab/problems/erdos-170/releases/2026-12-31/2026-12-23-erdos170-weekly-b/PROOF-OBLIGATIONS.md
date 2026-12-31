# Proof obligations for ρ > 2.4364 — status after run b

Ordered by how much each one blocks.

## A. The cover (blocking; mostly computation now)

**A1. Which rectangles need extra moments.**
- For each of the 182 published rectangles, test at R = 6091/2500 whether the published two-moment tree still closes after re-deriving caps and re-optimizing leaves.
- Known so far: rectangle 53 does not (verified witness).
- Cost: a few CPU-minutes per rectangle. This is the next thing to run, and it needs no rented machine.

**A2. A box cover in the extra moments for each hard rectangle.**
- Each box needs an exactly certified window family and prefix tree.
- Done: one box of rectangle 53, all 26 leaves exact.
- Open questions the map must answer:
  - Do h₄₂ and h₆₅ suffice everywhere, or do some boxes need h₁₃₇ or narrower slabs? The centre box has slack only 3.7·10⁻⁵.
  - Are the best frequencies the same for every rectangle? They were chosen for rectangle 53.
- Boxes with no law must be certified too. The exact test does this automatically through its slopes; no separator is needed there.

**A3. Coverage proof.** The boxes must cover every possible moment vector.
- Each extra moment lies in [0, 1] by Lemma 2's argument, since ω ≥ 2θ; write this out once.
- Extend the slab-merging coverage check (or the area check) from rectangles to boxes, with the same ±20·10⁻⁹ enlargement.

## B. Verifier engineering (exact, not hard)

- **B1. A K-moment data format and parser** with the authors' type, range and uniqueness checks. `BoxK` currently takes its cell from my driver script.
- **B2. An independent second implementation** of the enclosures for at least the thin-margin leaves. Today's exact results all use the authors' `rules.py`, `control.py` and `balls.py`.
- **B3. Short spans at the new R.** Done: `programs/short_spans_R.py` passes at 6091/2500 with ceiling 23/10000. The same bound fails near R ≈ 2.43658.
- **B4. Speed.** The all-ones linear program takes about 18 CPU-minutes per cell. Warm starts from the neighbouring cell and a per-mark tangent for the √σ price should cut this several-fold; the per-mark tangent would also need a small change to the exact test.

## C. Unchanged premises
- **C1. Lean.** The authors' Lean proof of 2.43625 is conditional on `LocalChecks` and convergence. Nothing in this run is Lean-checked.
- **C2. Transfer (upper side only).** Audited by the sub-agent with no gap found. Still owed: a sandboxed `lake build` of both Lean projects, and a human reading.
- **C3. Human review** of everything here.

## D. Limits of the method (so the target is chosen sensibly)
- The error-free all-ones margin for the most dangerous law family is 2.2·10⁻⁴ at 2.4364, 1.6·10⁻⁴ at 2.4365, 9.0·10⁻⁵ at 2.4366 and 2.8·10⁻⁵ at 2.4367 (numerics).
- Every certified cell must keep its total error below that margin. 2.4364 looks reachable with 2–3 extra moments. 2.4365 would need roughly half the error again. 2.4366 and beyond need a new idea for the second-order term.
- One idea not yet tried: convex parts of the quadratic term can be linearized at the worst law at no cost; only the concave parts need a bound. I expect a factor of about 2, not more.

## E. Closed in this run
- "Is the two-moment all-ones failure numerical?" No: verified witness (CLAIM-LEDGER R7–R8).
- "Do deeper windows fix it?" No, not by themselves (RESULT conclusions 5–6).
- "Does refining the published rectangles fix it?" No (caps are intrinsic).
- "Can one stubborn leaf pass exactly at 2.4364?" Yes: three in the published cell, and all five in a 4-moment cell.
