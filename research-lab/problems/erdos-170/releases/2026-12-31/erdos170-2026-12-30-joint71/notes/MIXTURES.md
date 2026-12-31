# Adding lag laws left outside the two original regions

The [interval theorem](BAND.md) and the [six-law theorem](HULL.md) both miss X. The following additional argument uses the interval separators to include X and **arbitrary convex mixtures** with a specified set of other laws. No general convexity of the feasibility problem is assumed.

## Region excluded

Let \(\mathcal C\) be the class of lag probabilities in the moment box with \(.082\le s\le.186\) and \(\int W\,d\nu\le55/10^6\), using the [projection cost](PENALTY.md). Let \(S_0,\ldots,S_{79}\) be the three-atom laws in [seeds.json](../inputs/seeds.json). Within each row divide both entries of each pair by \(10^7\) for the lag and its probability mass. Add the remaining mass at the star. For instance, row 0 collapses X's bands to their centers. Row 50 puts .414779 at .078, .424500 at .100 and .047721 at .980, with .113 at the star.

Every law in the convex hull of \(\mathcal C\) and these 80 seeds fails the 27 all-ones conditions. The statement still holds if in this construction one replaces any fraction of seed 0 by [the uniform bands X](EDGE.md). This covers examples with a substantial tail. It neither shows that the convex hull is exhaustive nor subsumes the whole six-law neighborhood.

## Proof

The class \(\mathcal C\) is convex by its linear conditions. Thus any desired mixture has the form
\[
 \lambda\,\nu_0+\sum_{i=0}^{79}\lambda_i S_i,
 \qquad \nu_0\in\mathcal C,\quad
 \lambda+\sum_i\lambda_i=1,\quad \lambda,\lambda_i\ge0,
\]
with the optional replacement at row 0. If \(\lambda>0\), choose the slab of **the component** \(\nu_0\) as in the interval argument. When \(\lambda=0\), use slab 0. The [seed verifier](../checks/bridge.js) checks each star lies in \([.082,.14]\), both moment bounds, the excess budget, and the .020 curvature bound. The band replacement has identical star. Thus the actual mixture satisfies the chosen slab's upper bound on the star even if its nonstar mass is outside that slab.

Apply the interval construction to \(\nu_0\). It supplies one set of weights for all 27 modes and an approximation error no greater than \(59\cdot10^{-6}\). Multiply those weights by \(\lambda\) and append the 80 weights \(\lambda_i\). The seed functions are their actual transforms, with point centers as rational proposals for the **zeros**. The optional replacement costs below \(4\cdot10^{-12}\) uniformly on the enlarged disks. The proof in EDGE uses only \(|z|<180\) and \(\cosh(.114\cdot4.56)<2\) for the spreading estimate, so it extends unchanged. Convexity preserves the uniform error bound. The rational zero residuals still cost below \(10^{-9}\).

The [extra checks](../checks/bridge.cjs) use exactly the same reference pairs, heights, slope floors and separating coefficients as each of the two existing slab proofs. They verify every extra row separately, including strict positivity of the remainder after summing the full 27 costs. Those remainders are linear lower bounds **after** the common reference and covariance estimate. Thus their weighted average proves the same strict inequality on the enlarged simplex. The center and clearance bounds average with those same weights. The argument in [CORE](CORE.md) gives the contradiction at the actual zeros of the mixture. A separate separator for each seed would not justify this inference.

| Slab | Extra rows | Complex residuals | Mark leaves | Extra row remainder above |
|---|---:|---:|---:|---:|
| [0](../logs/bridge0.log) | 80 | 2,160 | 20,500 | .00171940 |
| [1](../logs/bridge1.log) | 80 | 2,160 | 20,480 | .01006575 |

In the special case \(\lambda=0\) the interpolation error for the atomic mixture is zero. Hence the same contradiction works for any lag probability with \(s\le.186\) whose transform is within .000059 uniformly on the enlarged disks of such an atomic mixture. Slab 0 and its upper star cap suffice. This last conclusion does not need the moment hypotheses on the perturbed law.

## What would close the remaining coverage gap

One viable sufficient test for an unclassified law is to exhibit such a mixture, or an interval component and a seed mixture with the stated shared approximation budget. The moment and star constraints alone have not been shown to supply that representation. A proposed representation must use common weights across frequencies. The 80 seeds were selected by numerical screening, and the selection is deliberately nonexhaustive. Their verification proves nothing about rejected or unsampled laws.
