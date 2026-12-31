# Supported endpoint atom and a sharp negative control

Private review note, 30 December 2026. The input splines are [SeanSagait's public rational coefficients](https://github.com/SeanSagait/c1c-autocorrelation-certificate/blob/308005a40a6df640b4f2124ef7d812522b792f42/pwcert_p20_dps40_S120.json). The local December 13 Claude project already replaced the spike by an atom and clipped the tail. The new work is a finer certification for that **same** supported measure and a proof of how to pass its particular support and jumps through finite profiles. No claim of priority, global optimality or change at the precision of the public bracket.

## Exact assertion

Keep the first ten pieces ending at 1, use zero before the first, and extend by zero outside [0,1]. Use the original local variable on each piece. Discard the final piece beyond 1. Put \(\mu=\delta_0+h(x)dx\), \(m=1+\int h\), and let \(T\) be the exact rational in [profile.json](../inputs/profile.json). For lag \(0<t<1\) the continuous part of the difference law has density
\[
g(t)=h(t)+\int_\mathbb{R}h(u)h(u+t)\,du .
\]
For negative lags use reflection. The diagonal atom is nonnegative. Piece values on the finite set of knots do not affect measure domination.

The exact checks give \(h\ge0\) almost everywhere and \(g(t)\ge\lambda=T-12/10^{38}>0\) on the open cells, including both one-sided traces. Hence \(\mu/\sqrt\lambda\) has autocorrelation dominating length on [−1,1]. The cost satisfies
\[
m^2/\lambda=2.43677663780209183593473984689860442026049\ldots
   <2.436776637802091835934739846898604421.
\]
The former local floor was \(T-10^{-30}\), costing about \(9.56747913\cdot10^{-31}\) more. The claim is about precision of this certificate. The archived [historical values](../inputs/historical.json) contain the exact fractions.

At \(t=7197555990377691/9007199254740992\), direct rational integration yields \(g(t)-(T-11/10^{38})\) strictly negative, approximately \(-1.24674027274\cdot10^{-39}\). This point is interior to a polynomial cell, so continuity gives an interval of failure of positive length. The stronger floor fails even in the almost-everywhere formulation for this fixed measure. It does not rule out another profile.

## Two ways to check the continuum

1. [Truncated powers](../checks/triangle.py). For each knot take the jump polynomial with coefficients \(J_{ai}\) in powers of \(x-a\). Extend pieces by zero. Expansion from the left gives terms \(J_{ai}(x-a)_+^i\). Expansion from the right gives \((-1)^{j+1}J_{bj}(b-x)_+^j\). Both representations are tested on every piece. The triangle of overlap contributes
\[
J_{ai}(-1)^{j+1}J_{bj}\,\frac{i!j!}{(i+j+1)!}(b-a-t)_+^{i+j+1}.
\]
This follows by substituting the fraction of the overlap length for the integration variable and integrating the two powers. Add the direct term. The only internal breakpoints come from knots and knot differences.
2. [Direct intersections](../checks/intersections.py). At 42 distinct interior points per cell, compute the integral on each pair of intersecting supports by translating the polynomials to the left end and integrating their product. Each overlap endpoint is constant or affine in \(t\) on that cell. Degree is at most \(20+20+1=41\). Thus 42 exact values **determine** the polynomial. Newton interpolation uses nodes \(j/43\), \(1\le j\le42\). No generator, truncated-power code or optimization library is imported.

The two implementations share the public input and the Bernstein hull criterion. A polynomial in the Bernstein basis is a convex combination of its coefficients on the unit interval. Midpoint subdivision is exact. Both computations needed 16 initial lag cells, 14 splits, 30 terminal cells and depth at most 5. Both obtained the same worst lower ordinate \(T-1.1695751537663421206\ldots\,10^{-37}\). This is a certified lower coefficient, not necessarily the true minimum. SHA-256 of the exact reduced fraction as ASCII numerator/denominator is `0dd201f5dc451c3c01b4a2125fa1e404b7696545f8014fef18044815e27bce3b`. The separate v2 profile passes the first method at its own floor.

## A direct bridge for this class of profiles

Assume [Eriksson's discrete profile theorem](https://github.com/lluiseriksson/erdos-170-autocorrelation/blob/5c0be5b9419ee06ef640023ea6cc2b61d3712e3d/AutocorrRulers/Main.lean#L30-L44) and convergence of the restricted squared minima. The argument here needs no general transfer from arbitrary measures.

Partition [0,1] into \(n\ge2\) equal cells and take \(H_i=\operatorname{ess\,sup}h\) on cell \(i\). Let \(H\) be their step function extended by zero. For \(k\ge0\) put \(A_k=n^{-1}\sum_i H_iH_{i+k}\) with zero padding. For \(t=(i+s)/n\), \(0<s<1\), the overlap of two cells has length \((1-s)/n\) or \(s/n\). Since \(H\ge h\ge0\) almost everywhere,
\[
\lambda\le H_i+(1-s)A_i+sA_{i+1}
\]
almost everywhere. The right side is affine on the open cell, so it satisfies the inequality everywhere there, and in both endpoint limits. In particular \(A_n=0\) in the final cell. Neither side of a jump is silently replaced by the other.

Take \(b_i=H_i/(n\sqrt\lambda)\), \(b_L=1/\sqrt\lambda\), \(b_R=0\). Under the published [forward score definition](https://github.com/lluiseriksson/erdos-170-autocorrelation/blob/5c0be5b9419ee06ef640023ea6cc2b61d3712e3d/AutocorrRulers/Profile.lean#L117-L119),
\[
C^+(b,b)(i,e)=(H_i+A_{i+e})/\lambda\ge1\qquad(e=0,1).
\]
The mass tends to \(m/\sqrt\lambda\). For example the error of the unscaled upper sums is at most \(\operatorname{Var}(h)/n\), finite for a bounded piecewise polynomial with finitely many jumps. For each grid, every positive ε and every cutoff, the discrete theorem supplies some larger complete ruler of squared cost at most the profile cost plus ε. The minimum is no larger. Convergence along all lengths, then the limit of the grid costs, gives \(\rho\le m^2/\lambda\). A subsequence of examples alone would give only a liminf inequality.

The [Lean file](../lean/Verified.lean) proves the scalar trace, limit implications and cleared price comparison. Integration, the Bernstein enclosure, the finite profile interface, the choice of majorants, convergence of the actual minima and the external transfer theorem are outside that kernel check. No end-to-end kernel claim.

[First log](../logs/profiles.log) · [Second log](../logs/intersections.log)
