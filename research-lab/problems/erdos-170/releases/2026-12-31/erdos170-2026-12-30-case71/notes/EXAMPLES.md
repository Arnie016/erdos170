# Examples that separate the tests

See [scope and notation](SCOPE.md). All decimals in the definitions below are exact. Bands are uniform probabilities of the indicated total weights, including their width. The positive measures on the mark side in this note are **auxiliary** witnesses for specific equations. They are not asserted to realize the given excess.

## A family and two explicit examples

For A put \(s=.082+.104t,\ 0\le t\le1,\ w=.220+.210t,\ v=.698-.314t\). The main components have centers .078 and .102, masses \(w,v-p_0\), radii at most .00001 and mean equal to center. Arbitrary main distributions with those sufficient conditions are allowed. Put \(0\le p_0\le10^{-7}\) in cell 0, with any positive-lag law there. The rest is the star. For the analytic exclusions we only require the transform and the specified mark conditions. A general choice arbitrarily close to zero may not have a finite excess. The examples below have finite excess.

| Model | Star | Band center | Half-width | Weight |
|---|---:|---:|---:|---:|
| A0 | .134 | .078 | .00001 | .325 |
| A0 | | .102 | .00001 | .5409999 |
| A0 | | .00002 | .00000002 | .00000001 |
| A0 | | .00012 | .00000012 | .00000009 |
| B | .11545 | .07 | .000001 | .28865 |
| B | | .1105 | .000001 | .5958999 |
| B | | .0001 | .00000001 | .0000001 |

A0 is the midpoint of A with a different second short band from the preceding checkpoint. In B a main band has moved into cell 10. B lies close to the lower face of the first moment and the upper face of the second. It was found by searching for lag laws that allow more simultaneous equations. These are test laws, not physical rulers.

## Side conditions for both examples

Take \(\zeta=(190951+243000i)/309049,\ \phi=\sqrt{\delta s/R}\,\zeta\). The numerator has modulus 309049. [Exact side calculations](../checks/sides.js) · [log](../logs/sides.log).

* On the main bands \(d>.048\), by a center evaluation and \(|d'|<5\). On short bands \(d\ge9t^2\). On a band \([l,u]\) with weight \(p\), the lower bound for excess is \(2\delta p/(\theta u)^2\). The short-band upper bound is \(\delta p/(9l^2)\). For a main band use \(\delta p/(d(\text{center})-5\cdot\text{half-width})\). The total positive-lag excess costs less than .02808 for A0 or .02383 for B. The remainder of \(M\) is placed at zero. The resulting mass at zero exceeds \(.62^2\).
* A0’s fourth band lies above .00011. B’s first band is below \(c\) but above both omitted bands. Equation (1) in the scope note gives \(J>.030864\) for A0 and \(J>.246819\) for B. The plain annular charges exceed .00275 in both cases. These are rigorous lower estimates, not rounded evaluations of signed coefficients.
* The derivative bound for \(h_\omega\) on the main bands is \((\theta/\omega)^2(\omega/.048+2\theta/.048^2)\). For B use the tighter second derivative bound from differentiating the quotient, with \(1/d<21,\ |d''|<21\). The expectation error for a uniform half-width \(w\) is at most \(\sup|h''|w^2/6\). All short-band terms combined cost at most \(2\cdot10^{-7}\), since \(h_\omega\le\theta^2/18<2\) there. The script checks all four box faces with a further \(20\cdot10^{-9}\) allowance. B’s first mean is in \((.5314095,.5314100)\), second in \((.0607372,.0607377)\).
* Each band lies entirely inside its stated control cell. Minimizing the averaged score over **every** nominal label of that cell safely bounds its contribution even if the actual within-cell weights are unknown. Both examples pass all three averaged constraints with residuals greater than .000021. The large star charges must be read as integers, not converted via binary floating point.
* For \(|u|\ge6\), \(G(u)\ge M-2/6-2H((0,L])>.005\). For \(0\le u\le6\), use \(1-\cos(ut)\le u^2t^2/2\) and \(1-\cos(\theta t)\ge(\theta t)^2(1-(.111\theta)^2/12)/2\). Hence \(G(u)\ge M+2\,\mathrm{sinc}(u)-K u^2\), where \(K=.002\cdot.918/[\theta^2(1-(.111\theta)^2/12)]\). This is positive through 3 by the sign of sine. On [3,6] its absolute second derivative is at most \(2/3+2K<1\), by the integral formula for sinc. The exact 301-node check subtracts \(1/80000\) for interpolation and leaves more than .0000366. Evenness covers negative arguments.

## Simultaneous positive mark solutions

A0 admits the first 15 bit-one equations for its **actual** zeros with the stated mean. B admits the first 17. [A0 receipt](../logs/feasible.log) · [B receipt](../logs/feasibleB.log). The exclusions in [the separation proof](SEPARATION.md) show the next equation is impossible in each case, even allowing any phase in the prescribed norm disk.

Here is a reproducible existence proof, including the positivity and perturbation budgets.

1. Take \(n=107\) for A0, \(n=179\) for B. For \(j<n\) column \(j\) corresponds to unit mass at \(x=j/(n-1)\). Column \(n\) corresponds to the uniform average of all \(n\) columns. Its inclusion gives positive mass on the entire grid. The chosen indices are in the primal lists in [witness.json](../inputs/witness.json) and [second.json](../inputs/second.json). With \(k\) equations take \(2k+3\) such columns.
2. The rows are mass, the two components of \(e^{i\theta x}\), and the two components of each \(e^{iz_j(1-x)}\). The target \(y\) consists of 1, the two components of \(\phi\), then zeros. Write \(A\) for the true matrix and \(N\) for the matrix at the rounded center roots. These numbers are not assumed exact roots. The [zero enclosures](ZEROS.md) guarantee the corresponding actual roots are within \(4\cdot10^{-6}\) for A0 and \(10^{-8}\) for B.
3. On the original disk with lower imaginary part \(\gamma_j\), integrating the derivative along a segment bounds each entry error by the radius above divided by \(2\gamma_j\). Indeed \(y_0e^{-\gamma_j y_0}\le1/(e\gamma_j)<1/(2\gamma_j)\) for \(y_0=1-x\). Include zero errors for the first three rows. Denote this error vector by \(d\).
4. Interval elimination checks every pivot avoids zero and encloses the actual inverse \(W=N^{-1}\). The map \(v\mapsto W(y+(N-A)v)\) preserves the sum of coordinates, by the mass row. On the simplex its coordinates are bounded below by those of \(Wy-|W|d\). They exceed .000713 for A0 and .00000567 for B. Its sum-norm Lipschitz bound is \(\sum_i(|W|d)_i\), below .0091 and .000045 respectively. Thus iteration has a fixed point in the simplex, solving \(Av=y\). This proves exact existence, not merely a small numerical residual. No claim is made that the two examples share a mark law.

## The 27-point counterexample to disk membership alone

Keep **B** and its exact mean. Replace its required zeros by the 27 explicitly rational complex points in [free.json](../inputs/free.json). Each is strictly inside the corresponding inner disk and therefore also the outer disk. The same inverse argument with \(n=221,\ k=27,\ d=0\) gives a positive solution with the smallest basis weight above \(3.81\cdot10^{-7}\). Here the matrix of the rational complex points still has transcendental entries. The successful interval inverse uses precision \(10^{-64}\). The earlier \(10^{-32}\) enclosure was too wide to decide positivity.

**Exact failure.** At all 27 freely selected points, the modulus of the center-atom approximation to B's transform exceeds \(2\cdot10^{-9}\), the uniform spreading allowance. At the first point even the true modulus exceeds .0010249. None is the required zero. This counterexample satisfies the equations with arbitrary disk points and the listed side constraints. It fails the common-transform condition. [Checker](../checks/free.js) · [receipt](../logs/free.log)

## Direct independent physical obstruction

A0 and B have no positive-lag atoms and their excesses vanish on some interval \((0,\epsilon)\). If either were produced by a physical measure, the diagonal pair mass \(>.62^2\) forces a single atom of mass \(>.62\), since two different atoms would yield a positive-lag atom. Let \(\beta\) be the atomless remainder. Its pair measure has no diagonal atom and off zero is bounded on that interval by the baseline. Smoothing it with a centered uniform interval of width \(\ell<\epsilon\) gives squared \(L^2\) norm at most 1 by integrating the triangular overlap. Its support fits in one cosine period for all sufficiently small \(\ell\). Rotating the phase of its Fourier coefficient, discarding the negative part of cosine and applying Cauchy–Schwarz gives the bound \(\sqrt{\pi/(2\theta)}<.6\) after sending \(\ell\) to zero. Thus the original Fourier modulus exceeds .02, contradicting \(\sqrt{\delta s}<.02\). This argument is about the particular lag laws. The [control-neighborhood conclusions](TRANSFER.md) instead use mark equations.
