# A finite necessary test for a physical control vector

Private written proof with exact numerical checks. Its measure-theoretic steps remain outside Lean.

## Observable polynomial integrals

Use the hypotheses, cells and canonical vector \(q=Q\nu\) in [the map](MAP.md). For each cell choose a polynomial \(f_j=\sum c_{ji}P_i\), with \(|c_{ji}|\le1\) and the two discarded coefficients zero. Write
\[
 F(\nu)=\sum_j\int_{C_j} f_j(u)/d(t)\,d\nu,\qquad
 \mathcal F(q)=\sum_{ji} c_{ji}q_{ji}/\bar D_{ji}.
\]
Unlike the exact support test, a nonzero final coefficient is allowed. The fixed rational denominators in [arith170.py](../checks/arith170.py) are independent of the interval package. At each left endpoint both sine and cosine use degree 94 with error at most \(6^{95}/95!\), then round down in units of \(10^{-60}\). Convert the Taylor polynomial on the cell to controls, then round down in units of \(10^{-50}\). The check bounds \(|D_{ji}(u)-\bar D_{ji}|\) by \(10^{-49}\) for \(i<16\) and \(7\cdot10^{-41}\) for \(i=16\), including the true remainder. The lower bounds for both members are \(4\cdot10^{-6}\) everywhere retained, and \(4\cdot10^{-4}\) outside the first cell or at the final index of any cell.

Replacing \(1/D_{ji}(u)\) by \(1/\bar D_{ji}\) under the canonical weights gives
\[
 |F(\nu)-\mathcal F(q)|\le e=
 \frac{10^{-49}}{(4\cdot10^{-6})^2}+
 \frac{7\cdot10^{-41}}{(4\cdot10^{-4})^2}
 =4.3750625\cdot10^{-34}.
\]
The weights integrate to at most one, so no factor of 2,446 is needed. This proof also ensures integrability at the open endpoint. For a target \(\nu_0\) and \(\|q-Q\nu_0\|_1\le10^{-39}\), the discrepancy in the true integrals is at most \(2e+250000\cdot10^{-39}<\eta=1.2\cdot10^{-33}\). The norm is the sum of absolute differences of **all** coordinates, including the star.

## From two bands to a contradiction

The [earlier physical lemma](../inputs/TRIANGLES.md) uses independent draws of points from \(p_0\). The geometry is in [Distances.lean](../inputs/Distances.lean). We use its written argument here. Let \(\gamma=10^{-6},\ \epsilon=10^{-8}\). For proposed positive centers \(S\) require minimum \(>10\gamma\), pair spacing \(>20\gamma\) and \(|a+b-c|>3\gamma\) for all triples in \(S\), including repeats. Normalize the proposed weights including the star. For two centers choose the largest
\[
 \beta_a=0.00198\,(0.9w_a)/\min(2,\theta^2(a+\epsilon)^2/2).
\]
If their physical bands of radius \(\epsilon\) retain at least \(0.9w_a\), then their \(K\)-masses are at least \(\beta_a\).

For clarity, an oriented edge at \(a\) has probability at least \(\beta_a/(2R)\). Discarding left and right endpoints of conditional degree less than \(\beta_a/(5R)\) costs at most \(2\beta_a/(5R)\). Thus one selected edge has endpoint neighborhoods of radius \(2\epsilon\) of mass at least \(\beta_a/(5R)\) each. Select a second edge the same way. The longer edge protrudes on one side by \(D>9\gamma\). The distances from that exterior point to the two endpoints of the shorter edge are \(D,D+\ell\) for \(|\ell-a|\le\epsilon\). The triple condition forces at least one farther than \(\gamma\) from every center. Its radius-\(4\epsilon\) band \(J\) is above \(8\gamma\) and outside all proposed bands. Its ordered pair contributions from the two corresponding disjoint neighborhoods, in both directions, imply
\[
 H(J)\ge 2\beta_a\beta_b/(25R)-16\epsilon .
\]
The subtracted term bounds the background density two over length \(8\epsilon\). Truncate to the allowed lag interval as needed. This uses Tonelli on bounded Borel indicators and the triangle identity on the real line. The checked lower bound exceeds \(10^{-7}\). As \(d(t)\ge t^2/8\) on this interval, \(\nu(J)>4\cdot10^{-16}\). The sine estimate follows from \(\sin v\ge v-v^3/6\ge0.15v\) for \(v=\theta t/2\le2.25\).

## A sufficient finite exclusion criterion

Let \(A_j\) denote the proposed local coordinates in each cell, now **including** \(u=1\) if present. The following hypotheses hold for each of the 66 normalized archived laws. There are at most two roots per cell, at most one on the first cell. Shared-cell spacing is at least \(g=0.003\) in the local variable. Each selected weight is at least \(0.01\).

Use \(f_j=\prod_{a\in A_j}(u-a)^2\), with the empty product one. Multiply by \(u^2\) in cell zero. Each affine factor has endpoint magnitudes at most one. The product formula for Bernstein coefficients takes convex combinations of products of those endpoints. Degree elevation preserves this bound. The first two coefficients in cell zero vanish. The target satisfies \(F(\nu_0)=0\).

Call a point outside if it is farther than \(\epsilon\) from every center **in its own cell**. This convention also catches points near a center across a boundary. Write \(r=1.4\cdot10^{-6}<\epsilon/h<1.5\cdot10^{-6}\). In a two-root cell the absolute coordinate distances \(x,y\) obey \(x,y\ge r,\ x+y\ge g\) outside. Thus \(xy\ge r(g-r)\) by expanding \((x-r)(y-r)\). Consequently \(f_j/d\ge c=8\cdot10^{-18}\) outside. For two roots use \(d\le2\). For a single root the bound is stronger, and in the first cell \(d\le(\theta h)^2u^2/2\le2u^2\) cancels the extra factor. The same argument covers empty cells. Hence \(F\le\eta\) forces total outside mass at most \(\eta/c=1.5\cdot10^{-16}\).

The following tests on the finite vector together are impossible under the physical hypothesis.

1. Require \(\mathcal F(q)+e\le\eta\).
2. For a selected center alone in its cell require cell mass \(\ge w_a-10^{-39}\). The outside-mass estimate implies that at least \(0.9w_a\) stays inside its band.
3. For a selected center with local coordinate \(a\) sharing a cell with \(b\), use \(g_a=(u-b)^2\) on that cell, zero elsewhere. Denote its corresponding functional by \(\mathcal G_a\), and set \(A=(a-b)^2/d(t_a)\), where \(t_a\) is the physical center. Require \(\mathcal G_a(q)-e\ge0.95Aw_a\). A rigorous upper enclosure of \(A\) is safe on the right.

Indeed \(A\ge 4.5\cdot10^{-6}\). Outside the selected local band the contribution to \(G_a\) is at most \(F/r^2\). Inside, \(g_a/d\le1.01A\) since
\[
 (1+\epsilon/(hg))^2 (1+\theta\epsilon/(4\cdot10^{-4})) < 1.01 .
\]
Here \(|d'|\le\theta\) and a noninitial cell has \(d\ge4\cdot10^{-4}\). So \(0.95Aw_a\le1.01A\,\nu(I_a)+\eta/r^2\), giving \(\nu(I_a)\ge0.9w_a\). The physical lemma now forces strictly more than \(4\cdot10^{-16}\) outside, a contradiction. This is a disjunction of finite constraints. It must not be discarded by averaging different disjuncts together.

For any canonical vector within \(10^{-39}\) of the target, the first test follows from \(2e+250000\cdot10^{-39}<\eta\). For the third, the same bound on the shortfall is less than \(0.05Aw_a\). The cell mass test follows by summation. Therefore all 66 target vectors have distance **strictly greater** than \(10^{-39}\) from every physical canonical vector at the trial mass. These are 66 individual laws in an old case 53 separator experiment, from 97 stored mark-law pairs. The conclusion says nothing about their mixture or the whole box. No floating-point feasibility tolerance of ordinary size resolves this distance.

[Exact hypotheses and margins](../logs/lift.log) · [new rational replay](../checks/lift.py) · [Lean algebra](../lean/Lift.lean). The kernel proofs assume the indicated estimates. The measure argument and its translation to these estimates are written mathematics. [Case 71](CASE71.md) uses a stronger, differently scaled test.
