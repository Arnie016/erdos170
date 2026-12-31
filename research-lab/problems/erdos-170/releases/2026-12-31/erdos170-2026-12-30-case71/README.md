# Erdős 170 · case 71 and the two-gap test

Private checkpoint, 30 December 2026. **The complete case is open.** I have neither a proof of forced violation nor a feasible counterexample for all 27 coupled equations. There is no new global bound here.

## What changed

The [previous comparison](inputs/TWO-GAPS.md) supplied a particular canonical vector that violates the signed inequality \(J>3/200\). The [earlier zero argument](inputs/WINDOWS.md) exhibited a common mark law for three equations. The new checks ask for many more equations simultaneously at the actual transform zeros of a single lag law.

**Sixteen equations still allow either outcome.** [Example C](notes/SIXTEEN.md) keeps the star, low-frequency mean and averaged scores fixed. Moving \(10^{-47}\) of probability inside one lag cell takes \(J\) from below .007571 to above .038335. One intermediate law attains exact equality. All these laws admit the first 16 actual equations, each using one positive mark law. They fail when the 17th is added. The direct weighted excess remains below .008 throughout. Passing its finite majorant alone has limited force.

**Seventeen equations are compatible with passing.** [Example B](notes/EXAMPLES.md) passes both the direct and finite two-gap tests. A positive mark probability satisfies its first 17 actual equations with the prescribed mean. The 18th cannot be added, even allowing any mean in the permitted disk. At the opposite extreme, B permits all 27 equations at freely selected points in the correct disks. **Every one of those 27 points misses the required zero.**

| Test law | Finite charge | Actual equations simultaneously feasible | First impossible prefix |
|---|---:|---:|---:|
| A−, including the earlier short bands at the midpoint | \(<.007571\) | 15 | 16 |
| A+ | \(>.038335\) | 15 | 16 |
| A0, second short band shifted | \(>.030864\) | 15 | 16 |
| C− to C+ | Crosses .015 once | 16 | 17 |
| B | \(>.246819\) | 17 | 18 |

Prefixes start at index zero. The feasible lengths refer to individual examples and the specific order of the saved windows. They give no maximum over other laws, phases, orderings or subsets. Each example also meets the two moment bounds, mass cost, positivity on the real axis and the three averaged constraints. For this reason, an argument using that list plus only the first 17 equations cannot prove universal violation. The auxiliary mark laws need not generate the proposed lag laws as their differences.

**Necessary condition for all 27.** On the all-ones branch, with star \(s\le.186\), suppose one common mark law of mean modulus at most \(.02854\sqrt{s}\) uses actual zeros of one lag transform in the original disks. Then the sum of absolute differences between the canonical control vector and B's vector must exceed **\(1/3400\)**. This follows from a [weighted residual test](notes/WEIGHTED.md). It excludes a neighborhood, irrespective of the row score. It gives no exclusion of a whole star value or of case 71.

## Review map

| Question | Evidence in this package | Remaining obligation |
|---|---|---|
| Which problem is tested? | [Scope, definitions and attribution](notes/SCOPE.md). [Earlier physical argument](inputs/SHORT-LAGS.md), [comb](inputs/COMB.md), [transfer](inputs/ANNULUS.md), [signed row](inputs/TWO-GAPS-ROW.json). | Review the inherited reduction and all branch assumptions. The signed row is a necessary condition for physical measures under its hypotheses. |
| Are the prescribed points true zeros? | [Analytic enclosure proof](notes/ZEROS.md) for A and B, and [C](notes/SIXTEEN.md). Strict comparisons on 27 nested pairs, including continuous A interpolation. | Prove existence and location for every surviving law or eliminate it by another test. |
| Are the mark equations compatible? | [Validated inverse and free-point failure](notes/EXAMPLES.md), [separators](notes/SEPARATION.md). Two different arithmetic implementations cover the mark interval at 12 settings with 3,074 terminal intervals in the second. | The subdivision covers one-dimensional mark intervals and eight parameter steps for A. No partition of all admissible lag laws was completed. |
| How do controls transfer? | [Conditioning, uniform projection errors and conditional mixing lemma](notes/TRANSFER.md), [weighted exclusion](notes/WEIGHTED.md). | Preserve one measure across windows and moments. Arbitrary control weights may have no common preimage. A sufficiently robust 27-equation witness would imply a passing finite witness. Existence and interiority remain open. |
| What did Lean establish? | [Kernel-checked source](lean/Case71.lean) and [axiom output](logs/lean.log). Conditional small-motion and 27-index contradiction with a .00036 residual threshold. | The analytic premises, actual numbers and improved weighted result remain outside the kernel. |
| Is there global coverage? | [Earlier coverage report](inputs/COVERAGE.md) distinguishes the archived \(22+128+32\) classification from feasibility. [Execution and provenance](RUN.md). | Reconcile and verify every remaining orientation, rectangle and limiting step. No update to the global census is inferred. |

## Most useful next experiment

Keep the same 27 fixed frequencies and enclose their complex residuals **jointly** with the moments and star using a shared admissible lag vector. On any proposed subdivision, upper-bound each modulus by the farthest corner of its outward rectangle and compute the weighted upper sum. Eliminate a cell only if both upper bounds in [the weighted test](notes/WEIGHTED.md) are at or below their respective thresholds. Otherwise retain it, including boundary points. Use exact signed-row bounds in a separate calculation. The C segment shows why a rounding tolerance adequate for residuals cannot be assumed adequate for the two-gap charge.

A counterexample search should require all 27 actual roots and one common probability, then check the norm, averaged tests, real-axis positivity, mass, moments and signed row with outward errors. Such a witness would settle a question about a finite relaxation. A physical or asymptotic result needs the remaining chain.
