# Erdős 170 · private verification checkpoint

30 December 2026 · Arnav Salkade's research workspace · no circulation

**Case 71 remains open.** The necessary interval for its star probability narrowed from **(0.082675782, 0.185904534)** to **(0.082706361, 0.185819248)** under the existing physical, window and sign reductions at the trial squared mass 6091/2500. The decrease in width is 0.000115865. No new global bound, existence result, solution or claim of priority follows.

The triangle condition applies to distances between real points. It gives tests on one explicit common vector of Bernstein weights through cell totals and low-degree polynomial averages. Using the printed positions of individual controls as distances is unsound. The case 71 triangle test excludes a family throughout the old paired interval, but dispersed examples satisfy the same box and evade the test at each star value. The [countermodel](notes/LIMIT.md) even satisfies all three averaged branch inequalities with one shared Fourier mean for every star value in [0.082720, 0.185808]. The interval change above comes from conserving both moments and the common weights.

## Review sequence

| Question | Read | Evidence and remaining assumption |
|---|---|---|
| Which physical object has the distance law? | [Three laws, exact map and counterexamples](notes/MAP.md) | Use the smoothed probability for the large finite case. The arbitrary analytic identity alone does not give the factorization. |
| What information do finite controls retain? | [Quantitative finite test](notes/FINITE.md) | [Exact rational checks](logs/lift.log) for all 66 individual laws from the old case 53 diagnostic. Neither the outer mixture nor a rectangle is excluded by those checks. |
| Does the triangle condition help in 71? | [Concentrated and dispersed families](notes/CASE71.md) | [Moment checks](logs/examples71.log) and [finite separation](logs/separation71.log) with radius 5 × 10⁻¹² for the two-center family. The probability extraction is written mathematics. |
| Where did the numeric gain come from? | [Derivation and slopes](notes/MOMENTS.md) | [Rational verifier](logs/verify71.log), [second integer implementation](logs/second-final.log), [obstructions to the weaker test](logs/obstruction71.log). The simpler column test gives (0.082705580, 0.185819720). |
| What does the derivation inherit? | [Joint receipts](inputs/snapshot/joint/PROOF.md), [pairing](inputs/STAR.md), [prior endpoints](logs/bridge71.log) | [Both 71 trees replayed](logs/trees71.log). The old enclosures, contraction arguments, choice of roots and mark-to-column transfer remain dependencies. |
| What should a reviewer try to break? | [Proof obligations and exact failures](notes/REVIEW.md) | Check the common choice across all rows, sign of the star charges, discarded controls and nonlinearity of the triangle test first. |

## Reproduction

From this folder or its extracted ZIP, use one command at a time. No installation or network access is required for the Python checks. They use the standard library with assertions enabled. The full tree run is slower. The Lean run requires a pre-existing local Lean 4.31.0 and Mathlib build. Skip it if absent. The logs identify the exact runtime used here.

~~~sh
shasum -a 256 -c SHA256SUMS
bash checks/replay.sh short
bash checks/replay.sh trees
bash checks/replay.sh lean
~~~

The short replay runs the nine checks in order and reproduces [this output](logs/quick.log). The trees use the original reader and shared interval library. Timing and process memory will vary. For Lean, the local wrapper accepts LEAN431 for the direct executable and COMPARATOR for the parent of the source checkout with prebuilt dependencies. It calls the compiler once per file, single-threaded, without building packages. It is configured for the original Mac. The copies of the old source notes retain links into their original checkouts. Use the review sequence above for self-contained links in this package.

[Run and provenance record](RUN.md) · [Exact control integer pairs](results/H.txt) · [Private source snapshot hashes](logs/pin71.log). The snapshot and pin scripts document initial acquisition and intentionally refuse to overwrite existing files. They are unnecessary for replay. Use the package-level SHA256SUMS for this subset. The deep joint manifest refers to the complete earlier checkout.
