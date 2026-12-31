# Erdős 170 · private proof-obligation map

30 December 2026 · separate continuation of the lift checkpoint · human review pending

**The local advance** is an inequality on canonical control probabilities for physical measures when the star mass is at most .186. A single interval of omitted lags can miss two separated bands. Using two gaps in the autocorrelation of one averaging function gives a stricter test on an explicit family. Its rational charge is below .008 where a physical common vector would require more than .015. Both statements are conditional on the normalization, hypotheses and label definitions below. The entire case remains open. No new global bound or solution follows.

## Suggested order of review

1. Read [the two-gap comparison](notes/TWO-GAPS.md) for the exact statement, including a counterexample to sufficiency of a simpler family of inequalities. Its [machine-readable row](TWO-GAPS-ROW.json) applies to canonical \(q=Q\nu\) with \(s\le93/500\), at the private test value \(R=6091/2500\). Apply the 15 listed coefficients to cell zero, coefficient 105 to the **sum** over cells 1–10, and zero elsewhere. The outer scaling is already included. The strict lower threshold is \(3/200\). All fractions must be evaluated exactly.
2. Check [the smoothing argument](notes/COMB.md) and [the transfer to finite labels](notes/ANNULUS.md). The two-gap version changes the support spacing, the omitted bands and the first-cell polynomials. The anchor and projection steps are detailed in [the first lemma](notes/SHORT-LAGS.md). The precise canonical map comes from [the previous checkpoint](inputs/MAP.md). No arbitrary feasible column vector is identified with a physical law.
3. [The case 71 analysis](notes/WINDOWS.md) proves compatibility of several reduced requirements on the same parameters even though the proposed excess cannot be a physical autocorrelation. This separates a real obstruction from the limited claims made by reduced tests. A [secondary geometric cross-check](notes/CLUSTER.md) uses three ordered centers and is independent of the new smoothing argument.
4. [Domain and sign coverage](notes/COVERAGE.md) and [the finite profile bridge](notes/TRANSFER.md) are separate investigations. Neither relies on the new row. [Run ledger and evidence inventory](RUN.md) records exactly what executed.

## Proof obligations

| Stage | Status of this checkpoint | Still needed |
|---|---|---|
| Physical input | Assume a nonnegative Borel measure on a support of diameter at most 1.002, mass squared \(R\), with signed difference measure dominating length on \([-1,1]\). The transformation for smoothed finite rulers is described in the previous map. | Apply this to the correct candidate with its trial scaling. Keep smoothed and unsmoothed means separate. |
| Common law | Short-lag, annular and two-gap implications proved on paper under these hypotheses. Exact arithmetic checks the stated constants and rational row. | Review the measure argument, including the angular projection, use of the same law and endpoint assignments. Only the first scalar deduction is checked in Lean. |
| Case 71 | The previous conditional interval \(0.082706361<s<0.185819248\) is unchanged. The example families range over \(0.082720\le s\le0.185808\). The new inequality excludes specific vectors there. | Derive a contradiction for **every** candidate, or give a physical factorization. No value of \(s\) has been newly excluded for the entire box. |
| Analytic | For those examples only, all real frequencies, 27 nested pairs of disks and a common probability satisfying three complex bit-1 equations are accounted for. | Uniform window and error estimates across the cell class, remaining 24 equations or a valid substitute, all orientation inequalities. |
| Coverage | All 182 rectangle domains and their clipped bounding boxes match. Six cuts are empty. Both case 71 prefix covers match. The 22/128/32 split is an inherited classification. | Certify positivity and analytic premises for retained branches. No full replay of the other 16 legacy successes or newer archives is inferred. |
| Profile direction | The specific density has exact joins, is 6-Lipschitz and has a strict decrease. A grid construction gives the previous rounded price if the previous lag floor holds. | Import or prove the continuum floor and instantiate the external finite construction and asymptotic theorem. No stronger price claimed. |
| Final theorem | Open. | Full reduction, coverage, analytic estimates, limiting arguments, independent verification. |

## What changed with the examples

| Proposed short-distance support | Survives | Excluded by |
|---|---|---|
| None, as in the preceding spread family | Earlier averaged tests | Necessary probability in cells 0–10 above \(10^{-14}\) |
| One band centered at .006 | That probability test | First annulus row |
| One band centered at .0001 | The preceding annulus bound | Stronger annulus row |
| One band centered at .00006 | Both annulus bounds | Single omitted interval with coefficient 20 |
| Bands centered at .00002 and .00010 | All tests of the particular form \(E+20F_b>.015\) with one omitted interval of ratio three | Two omitted intervals of the same kernel and the explicit combined finite row |

The examples in rows 2–5 also satisfy both true case moments, the three averaged inequalities, positivity at all real frequencies and the limited complex tests described above. The three-equation auxiliary mark law need not reproduce the proposed difference measure. Each row of this table is a local test of implication. It is not a census of all admissible distributions.

## Exact independent row check

The first implementation [expands the polynomials](checks/twogaps.js) in powers of \(u\), checks at 17 exact points and converts to degree-16 Bernstein coefficients. The [second implementation](checks/homogeneous.js) uses \(z=u/(1-u)\) and reads ordinary coefficients of \((1+z)^{16}P(hz/(1+z))\) for the **combined** row. The binomial factors cancel in the price quotient. It uses integer polynomial products and cleared denominators. It imports no first implementation or generator. Both share the mathematical polynomials and Taylor denominator convention. [Comparison log](logs/compare-rows.log) checks all 15 fractions and remaining row parameters. The agreement tests arithmetic, not the physical premise. Coefficients are extremely ill conditioned, with individual unscaled magnitudes near \(10^{47}\).

**Next discriminating check.** Before a large search, formulate the first-cell unknowns as nonnegative moments on shorter intervals, prove their projection to the existing degree-16 controls with the last Taylor remainder, and test the explicit row together with the averaged requirements and the next common complex equation. A single surviving vector would still need a positive factor. An infeasibility result would need exact dual or interval certification across the entire star interval.

## Privacy and credit

Arnav Salkade proposed the triangle, subdivision, correlation and geometry questions and directed this continuation. Prior Claude and Codex work supplied the archived reductions, cases and countermodels. The new arguments and checks in this folder were developed with OpenAI Codex. The public lower-bound framework and ancillary data are due to [Adrián Castro Puertas, v2](https://hexagonmath.org/2612.03517v2). [Lluis Eriksson’s profile framework](https://airr.science/papers/ARR-2026-10K61V251K9NX9NG/) and [SeanSagait’s coefficient data](https://github.com/SeanSagait/c1c-autocorrelation-certificate/blob/308005a40a6df640b4f2124ef7d812522b792f42/pwcert_p20_dps40_S120.json) concern the separate construction direction. No priority, outside review or endorsement is represented.

Only [the proof-free summary](RESEARCH-SUMMARY.md) was written for a possible external audience. [Potential recipients](notes/RECIPIENTS.md) are listed privately. No part of this package has been sent or published.
