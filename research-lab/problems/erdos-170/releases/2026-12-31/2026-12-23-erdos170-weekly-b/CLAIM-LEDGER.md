# Claim ledger — 23 Dec 2026, run b

Evidence tiers:
- **E** = exact computation;
- **P** = ordinary proof (no Lean, no human review);
- **L** = Lean-checked with the stated premises;
- **C** = cited, not re-done here;
- **N** = numerics or heuristic;
- **S** = from the delegated sub-agent's audit (same session; not an independent reviewer).

## Frontier (unchanged by this run)

| # | Statement | Value | Tier | Status |
|---|---|---|---|---|
| F1–F3 | Castro Puertas v2: every feasible measure has mass² > 1949/800; 800·\|A\|² ≥ 1949N + 1; c² > 1949/800 | 2.43625 | E (replay with the authors' verifier, earlier today) + P + L (implications only) | holds as audited; no independent implementation |
| U1 | B\* ≤ 2.4367766378020918359347… (Sag2026 port) | exact fraction | E + P | unchanged |
| U2 | ρ ≤ B\* (forward transfer; ARR-2026-3Y19VD63TP8SHBP5 Thm 1.1 + (5.1); also Eriksson Thm 1.2 / Cor 1.3) | — | S (re-derived line by line by the sub-agent; finite mechanisms checked exactly on small instances) + my own re-derivation of the hyperplane-pencil covering step (P) | **no gap found**; Lean read but not compiled; no peer review |
| B1 | 2.43625 < ρ < 2.4367766378021 | width 5.27·10⁻⁴ | mixed | conditional bracket; the right side now rests on an audited but unreviewed proof |

## This run

| # | Claim (scope) | Tier |
|---|---|---|
| R1 | Rectangle 53, published two-moment cell, R = 6091/2500: leaves 1¹⁷0, 1¹⁸0, 1¹⁹0 pass the authors' exact `branch()` after re-optimization, slacks 1 382 812, 617 187 and 95 214 (units 10⁻⁹); windows 0–19 pass exact `root()`; window 20 fails | E (authors' code, R line changed) |
| R2 | `BoxK` with K = 2 gives the same exact slacks as the authors' `Box` on two leaves; 200 random packed-vs-direct comparisons agree; 11 negative controls rejected | E |
| R3 | 4-moment cell (rectangle 53 × E h₄₂ ∈ [0.213485947, 0.231238831] × E h₆₅ ∈ [0.103072576, 0.112119104]), R = 6091/2500: 21 windows pass exact Lemma 3 and cap checks; all 26 leaves pass exactly; all-ones slack 37 376·10⁻⁹; the leaves partition all 2²⁰ words | E (authors' `root()`/`branch()` + `BoxK`) |
| R4 | 5-moment cell (R3 plus E h₁₃₇ ∈ [0.052067321, 0.063634408]): all-ones leaf passes exactly, slack 78 848·10⁻⁹ | E |
| R5 | Literal Fraction re-check of the all-ones leaf of R3 at 104 mark controls × 2447 lag columns: packed entries equal the literal values and all columns are positive after the 4 slopes | E (adapted from the authors' `spot.py`) |
| R6 | A K-moment cell is a valid cell for Proposition 5: the proof uses only that the actual law's means lie in some certified cell, and Lemma 2's argument gives h_ω ∈ [0, 1] for every ω ≥ 2θ | P (one paragraph; not written out formally) |
| R7 | Witness against the all-ones separator family (17) with exact price, two-moment rectangle 53, R = 6091/2500, 20 windows, features slack/6/14: 97 (mark, law) pairs; all laws inside the rectangle; every block's weighted gain ≤ weighted cost + 4.5·10⁻¹⁴ | E for the evaluation (50 digits, standalone script); the witness itself came from a float linear program |
| R8 | Consequence of R7: every separator of that family, with those window parameters and error terms, has margin ≤ 4.5·10⁻¹⁴ × (sum of coefficient norms) | P (weighted-sum argument, three lines) + E |
| R9 | R7's window parameters are my choices (caps = 1.02 × linear-program supremum, smallest admissible ρ); with all error terms scaled by 0.9 the optimum is still 0 | N |
| R10 | Error-free single-law all-ones margins are positive at 2.4364–2.4367 (table in RESULT §3.1) and tend to 0 only near B\* | N (float linear programs; zero count checked by the argument principle) |
| R11 | Caps under two-moment conditioning are intrinsic: shrinking rectangle 53 to a point lowers them by only 5–12% | N |
| R12 | Extra moments at ω ≈ 42, 65, 137 cut the caps of windows 4–7, 8–12, 13–20 by up to 3×, 2.8× and 5× | N (then E inside the certified cells: the caps pass exact checks) |
| R13 | Float all-ones margins in other (h₄₂, h₆₅) cells of rectangle 53: see RESULT §3.3 | N, or E where marked there |
| R14 | Short-span lemma at R = 6091/2500 with ceiling 23/10000: \|A\|² > RN for 1 ≤ N ≤ 500 | E (Fractions) + P (the paper's Section 6 argument, unchanged) |
| R15 | Cell counts for rectangle 53: 76 non-empty (h₄₂, h₆₅) cells at 10 slabs each; 533 with h₁₃₇ | N |
| R16 | No bound above 2.43625 is claimed | — |

## Discrepancies and corrections
1. **Earlier today I wrote that the all-ones separator has "margin 0" with 21 windows inside third-moment (ω = 137) slabs at 2.4364.** That stands for that cell design. The cause was mis-attributed: it is not the depth of the windows but the caps of windows 4–12, which a moment at 137 does not touch. With h₄₂ and h₆₅ the same leaf passes exactly.
2. **Earlier float margins were inflated.** The earlier optimizer under-counted coefficient norms by up to 0.9% (outer polygon). At these scales that is ≈ 10⁻⁴, comparable to the margins. The new optimizer uses norms that are exact at the optimum, and its float margins now agree with the exact slacks to within 15%.
3. **"Add deeper windows" was the wrong next step** in the earlier PROOF-OBLIGATIONS (item A1). See RESULT conclusions 5 and 6.

## Sources
- Hexagon 2612.03517v2 source: archived in `../2026-12-23-erdos170-weekly/data/hexagon-2612.03517v2/` (hashes there).
- Transfer papers and repository: `transfer-audit/sources/SOURCES.txt` (URLs, retrieval times, SHA-256).
- Not re-fetched in this run: erdosproblems.com/170, the Formal Conjectures file, Uyar, Patel, teorth 1c.md.
