# Case 71 · joint coverage checkpoint

Private continuation for Arnav Salkade, 30 December 2026 UTC. **Case 71 remains open.** This package proves conditional exclusions with written mathematics and exact finite checks. It supplies neither a full counterexample nor an improvement to the global sparse ruler bound.

## Principal conclusions

Consider the [specific all-ones branch and definitions](notes/CORE.md). Assume the original lag probability has star in \([.082,.186]\) and the two case 71 moments. Require one true transform zero in each of the 27 saved disks and one positive mark probability satisfying all the corresponding equations and the allowed mean bound.

1. **A necessary tail.** Such a law must place more than \(11/674000\) of its probability on positive lags outside \([.0698,.1121]\). The star does not count. The stronger [weighted condition](notes/PENALTY.md) takes distance from this interval into account. If no positive lag lies below .05, the necessary amount is more than \(11/60000\). This applies to continuous distributions as well as to atoms.
2. **Mixtures with large tails.** [The extension](notes/MIXTURES.md) excludes every convex mixture of the central class with 80 specified three-atom lag laws. One seed may be replaced by its uniform bands. A separate [six-law calculation](notes/HULL.md) excludes a .00016 uniform transform neighborhood on the original disks. These describe specific families and may overlap. No claim of exhaustive coverage is made.
3. **A limit of the old criterion.** [Example X](notes/EDGE.md) and a simple two-atom midpoint satisfy both alternatives of the earlier fixed-center necessary condition. Subdivision using only those two cutoffs cannot exclude either point. The new method excludes both.
4. **A limit of shorter prefixes.** X passes the moment, excess, real-axis, averaged and signed tests, and admits the first 17 equations at its actual zeros with a common mark probability. Its finite signed charge lies in \((35.96656020,35.96686240)\), well above .015. The 18th equation is impossible for X under the allowed mean bound. It is outside the original interval and six-law regions, and is covered by the subsequent mixture extension. This is a counterexample to the sufficiency of a shorter test. It is not a counterexample to the full case.

The new argument lets the reference zeros move together. First interpolate the moment numerators and the transform numerator with a common denominator. Corrections at the ends and center cancel on averaging. The very same weights then give a quadratic error estimate for moving all the zeros and the mark test together. Each cell needs one separator valid for all its vertices. A separate mark probability at each frequency would invalidate the contradiction.

## Proof obligations and what was checked

| Question | Present evidence | Still required |
|---|---|---|
| Which system? | [Definitions](notes/CORE.md) and [inherited scope](inputs/SCOPE.md). The trial mass is only a parameter. | Justify for every relevant original object the chosen branch, moment box, star bounds, common lag law, windows and mark allowance. |
| What happens in the central interval? | [Band proof](notes/BAND.md), [projection refinement](notes/PENALTY.md), 304 signed settings on two closed slabs. | Human review of the interpolation, remainder and sign estimates. No atomic-support assumption is needed. |
| How far beyond this interval? | [80 additional laws and their mixtures](notes/MIXTURES.md) and [a separate six-law region](notes/HULL.md). | Cover the complement or find an admissible full-system witness there. A list of seed laws alone would not establish the mixture result. |
| Do true zeros and a common mark probability matter? | [Example, direct signed-row calculation and independent residual check](notes/EDGE.md). | The first 18 contradiction is specific to X. No prefix maximum over all laws is established. |
| What is formal? | [Four conditional lemmas](lean/Joint71.lean) and [five further lemmas](lean/Projection71.lean). [Run ledger and replay instructions](RUN.md). | Formalize the analytic estimates, numerical verification, actual probability model and connection to the reduction. |
| What remains globally? | [Earlier coverage classification](inputs/COVERAGE.md) for provenance only. | Validate the remaining windows, signs, other rectangles and the asymptotic passage. This run changes no rectangle status. |

## Next mathematical test

The new inequalities can guide an exact search of the complement. Keep \(s\), both moments and every complex residual as linear functions of one lag law at fixed test points. Retain \(\int W>55/10^6\) and the three averaged inequalities. Choose new reference points from a surviving law and test one common separator against a whole enclosing region using the bounds in CORE. Attempt to construct a positive mark basis at the selected **actual** zeros as a competing test. A failure of an enclosure is inconclusive. A feasible finite-system witness would still need independent checks of the factorization and physical interpretation. Reusing the old fixed-center cutoffs alone will fail even under arbitrarily fine subdivision.

## Attribution and provenance

Arnav Salkade directed the joint constraint, correlation, triangle and subdivision investigation and requested adversarial verification with common laws. Earlier private Claude and Codex Astra Max work supplied the case, windows, saved averaged expressions, two-gap row, previous examples and prior arithmetic. This Codex continuation developed the shared signed interpolation, moving-zero estimates, mixture certificates, example X and new checks. No human verification or endorsement is represented.

The public framework is due to Adrián Castro Puertas, *Fourier zeros and the restricted sparse ruler constant*, [v2, 17 December 2026](https://hexagonmath.org/2612.03517v2), especially the local manuscript's definitions and reduction around lines 143–301 and orientation tests around 330–378. Reference only. The local main.tex SHA-256 is fa4a7cbc05fce5902d7032c33f921eb03dd07dc8be30de8d244d85a5703a3b65. The manuscript's own trial and theorem must be distinguished from this private trial. No current public ranking or correspondence was used to verify these arguments.

[Start replay](RUN.md) · [source hashes](logs/pin.log) · [additional hashes](logs/edge.log). Immutable excerpts in inputs preserve relative links from their original directories. Follow links from the new notes for the self-contained checks. Some historical links require the preceding private checkpoint.
