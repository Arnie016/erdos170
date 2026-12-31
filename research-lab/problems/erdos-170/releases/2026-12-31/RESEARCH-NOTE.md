# Joint Fourier-zero constraints and partial exact certificates for the restricted sparse-ruler constant

**Arnav Salkade — AI-assisted research note, 31 December 2026**  
Status: research in progress, not peer reviewed. **No global bound beyond the published comparison is established.**

## 1. Question and baseline

A complete restricted sparse ruler of integer span N is a set A in {0,...,N} whose differences cover every integer from 0 through N. Let F(N) be the smallest cardinality; Erdős #170 asks for c = lim F(N)/sqrt(N). We investigate rho = c². Squared and unsquared bounds are not interchangeable. The working comparison is 2.43625 < rho ≤ approximately 2.4367766382483355, using Castro Puertas's v2 lower certificate and the reported kernel-checked Martini upper theorem with its limit interpretation. The precise value is not known in this work.

The public lower argument treats candidate nonnegative measures on [0,1] and controls Fourier zeros on a 182-rectangle parameter domain. At rho = 6091/2500, the same orientation trees cannot simply be reused at the larger threshold: zero motion and repeated-distance constraints must be re-established.

## 2. Audit and local extension

The Dec 23 run reports exact replay of the original 182-rectangle integer certificate and 25 deliberate corruptions rejected by the published verifier. On a critical leaf the measured slack exceeds 5.7e-4, versus the asserted floor 1.5e-6. That is a margin audit, not a new theorem. The subsequent search exposes the second-order displacement penalty and the need for common moment constraints. The original author's integer routines were reused for part of the checking, so neither this replay nor the partial extension is a clean-room proof.

Several local exclusions at R=2.4364 are recorded in the archived exact certificate runs, including 53, 10 and 180 and the later atlas. The Dec 30 reconciliation ledger accounts for 22 original cases (15 passing trees, six geometric exclusions and one earlier subdivision), with 128 needing window work and 32 needing branch work. This classification is not an independent replay of all 22 and is not a percentage of proof completion. See [the exact review obligations](erdos170-2026-12-30-reconciliation/review/OBLIGATIONS.md). Earlier certificate counts overlap and must not be summed.

## 3. Common-law tests and case 71

The problem requires a single nonnegative physical mark law whose autocorrelation supplies a consistent lag distribution; independently admissible Fourier windows alone do not establish this common factorization. The reconciliation, lift and transfer checkpoints sharpen necessary star-probability constraints, test whether repeated-distance bands admit a physical factor, and distinguish relaxed or numerical witnesses from actual counterexamples. For the case 71 all-ones branch, the lift checkpoint reports a conditional star interval (0.082706361, 0.185819248), narrower than the prior interval. The two-gap check demonstrates that a simpler one-interval condition is inadequate, under the stated physical and normalization assumptions.

The actual-root experiments exhibit laws with compatible common mark probabilities for up to 17 of the ordered 27 equations in the saved family. Example X has a strictly verified obstruction to the 18th; neither this nor the other example-specific exclusions exclude every admissible law. In particular, pointwise allowable root locations are insufficient if they do not represent true zeros of a common transform.

In [joint71](erdos170-2026-12-30-joint71/README.md), a new signed interpolation and moving-zero approach uses one common set of weights to track all 27 roots together. Conditional on the precise branch assumptions, star and moments, the work reports a necessary positive-lag tail exceeding 11/674000 outside [0.0698,0.1121]; the bound exceeds 11/60000 if there is no positive lag below 0.05. A finite mixture extension excludes a central class mixed with 80 specified seed laws, plus a separate six-law region. These are specified families, not an exhaustive partition. The exact arithmetic and independent selected-row checks are documented in the run ledger. Nine conditional Lean lemmas were recorded as kernel-checked with standard axioms; the conversion from the physical problem, outward analytic estimates and global coverage remain outside those formal statements.

## 4. Why it matters and what to review

The practical mathematical contribution is not one more floating-point estimate. It is an attempt to bridge a relaxed common-law Fourier certificate to a rigorous physical-measure obstruction, with counterexamples that expose precisely why shortcuts fail. This can help distinguish numerical instability from actual admissible configurations and reduce wasted search on false adversaries.

We invite specific criticism of these points:

1. Does the same physical law, not an independent control vector at every window, underlie the signed interpolation and actual-zero estimates in [CORE](erdos170-2026-12-30-joint71/notes/CORE.md) and [PENALTY](erdos170-2026-12-30-joint71/notes/PENALTY.md)?
2. Are the rounding, moment-face padding and star-charge inequalities correctly transferred from exact integer predicates to the analytic hypotheses, particularly on boundaries?
3. Which surviving complement family should be attacked next? A separator excluding the full class or a reproducible physical/common-law witness is useful; a failed floating-point search is inconclusive.

A successful new global lower bound would eliminate every relevant rectangle and sign orientation, establish the uniform limiting passage and receive independent reproduction. This release does not satisfy those obligations. A global certificate at 2.4364 would eliminate about 28.5% of the present squared numerical interval, not solve #170.

## 5. Reproduction and references

[Release index and dependencies](README.md) · [Reconciliation and scope](erdos170-2026-12-30-reconciliation/README.md) · [Joint71 verification ledger](erdos170-2026-12-30-joint71/RUN.md) · [Public sources and attribution](erdos170-2026-12-30-reconciliation/review/SOURCES.md).

Primary references: [Erdős Problems #170](https://www.erdosproblems.com/170), [Castro Puertas v2](https://hexagonmath.org/2612.03517v2), [Lluís Eriksson, autocorrelation reduction v2](https://airr.science/papers/ARR-2026-10K61V251K9NX9NG/versions/v2/), [Martini Lean development](https://github.com/rolottr/erdos-170-sparse-rulers). Older [public Arnie016 refinement](https://github.com/Arnie016/erdos170/commit/eb74bbf7d1ce7d01d7e5081c29a399d186767ce6) is distinct from these new partial lower-certificate experiments. Authorship and attribution are to the cited mathematical works and research contributions; the investigation and documentation employed Claude and Codex as disclosed in the individual checkpoints. No external review or priority assertion follows from publication.
