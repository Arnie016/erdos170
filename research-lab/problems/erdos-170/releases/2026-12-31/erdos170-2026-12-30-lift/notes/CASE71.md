# Case 71 · what the triangle test changes

Private · 30 December 2026 · zero-based ID 71. The box in the pinned file is
\[
 0.531375\le E h_{25}\le0.562750,\qquad
 0.029375\le E h_{57}\le0.060750.
\]
Here \(s\) denotes star probability, distinct from the fixed shift in the source. Use the notation and physical hypotheses of [the common map](MAP.md). Bounds below concern only this box at \(R=6091/2500\).

## Two families spanning the same star interval

For \(0\le t\le1\) interpolate the following probability weights affinely. The lag locations are fixed at \(a=0.078,\ b=0.102\). Entries in the last two columns are lower decimal truncations, each within \(10^{-12}\) of the exact value.

| t | star | weight w at a | weight z at b | mean 25 | mean 57 |
|---|---:|---:|---:|---:|---:|
|0|0.082|0.220|0.698|0.559960469497|0.032948082989|
|1|0.186|0.430|0.384|0.533001562443|0.058020773388|

The [exact enclosures](../logs/examples71.log) use rational Taylor bounds, including the column error allowance. Both endpoints are strictly inside the box. The whole segment is inside by linearity.

* **Concentrated.** Every such two-point nonstar law fails physical realizability. Below we exclude every physical canonical vector within \(5\cdot10^{-12}\) in the unhalved \(L^1\) norm of any of their canonical vectors.
* **Spread.** Replace each atom by a uniform distribution of the same mass on the interval of radius \(5\cdot10^{-6}\) about that center. On both intervals \(d>1/20\). The quotient rule gives \(|h_\omega'|\le(\theta^2/\omega+2\theta^3/(\omega^2 d))/d<140\). Thus shifting the moments by at most \(0.0007\) leaves both constraints strict, even allowing \(20/10^9\) in the control columns. Each band of radius \(10^{-8}\) has mass at most 0.002, too little for the [66-law test](FINITE.md), which requires at least 0.009. Each band of radius \(10^{-7}\) has mass at most 0.02, too little for the product test below. Consequently the finite sufficient exclusions derived from those band thresholds cannot fire on this diffuse example. Independently, the single lag 0.089 with star 0.16 satisfies both moments and has no second positive atom.

These are examples for the moment and control relaxations. The diffuse family has a compatible mean for the [three averaged inequalities](LIMIT.md) over a central segment. Its full autocorrelation and sign branch are unproved. It proves that these triangle tests **plus the two means alone** cannot exclude any \(s\) in the remaining interval. The two families use the same star mass at a given parameter, without requiring the two means to be identical. [A separate collision](MAP.md) has identical finite columns.

## A stronger finite exclusion specific to this pair

Let \(j_a=11,\ j_b=14\). Their local coordinates are \(u_a=35/167,\ u_b=110/167\). For each center \(x=a,b\) write \(q_j=\sum_i q_{ji}\) and use the rational functional \(V_x(q)=\sum_i c_i q_{ji}/\bar D_{ji}\) for \((u-u_x)^2\) in its own cell. Define
\[
 r=10^{-7},\quad e=4.3750625\cdot10^{-34},\quad
 M_x=q_{j_x}-d_x^+\,(V_x(q)+e)(h/r)^2,\qquad
 (d_a^+,d_b^+)=(0.07,0.11).
\]
Those are upper bounds for \(d\) on the whole respective cells, by \(d(t)\le\theta^2t^2/2\). Using [the reciprocal estimate](FINITE.md), the true mass \(m_x\) in the radius-\(r\) band is at least \(M_x\). On its cell outside that band the integrand is at least \((r/h)^2/d_x^+\). Endpoints of both bands lie strictly inside their cells.

**Necessary alternative on the finite vector.** If \(M_a,M_b\) are nonnegative and \(M_aM_b\ge0.12\), then the sum of nonstar weights outside cells 11 and 14 exceeds \(4\cdot10^{-9}\). The product condition is nonlinear. Applying it to each component of an arbitrary convex combination would be invalid.

To prove it, take \(\beta_x=0.00198\,m_x/[\theta^2(x+r)^2/2]\). The two oriented-edge extractions in [the physical argument](FINITE.md) still apply. Their lengths differ by at least \(b-a-2r>0.022\), so a protrusion \(D>0.011\) exists. Of the distances \(D,D+\ell\), with \(|\ell-a|\le r\), at least one has its entire radius-\(4r\) band outside the hull \([11h,15h]\), since \(\ell>4h+8r\). The band is above 0.01. From the two populated neighborhoods we obtain
\[
 H(J)\ge2\beta_a\beta_b/(25R)-16r
 \ \ge 8.2764\cdot10^{-7}>8\cdot10^{-7}.
\]
Then \(\nu(J)\ge(0.01)^2 H(J)/(8\delta)>4\cdot10^{-9}\). Cell sums transfer this back exactly. The band need not be centered on a finite label.

For the concentrated family the target integrals of both squared deviations are zero. Both coefficient sup norms are below 10 after division by the rational denominators. If \(q\) is within \(5\cdot10^{-12}\), then \(V_x(q)<52\cdot10^{-12}\), and each cell total falls by at most \(5\cdot10^{-12}\). Thus \(M_a\ge w-0.017625>0.9w\) and \(M_b\ge z-0.027696>0.9z\). The product \(wz\) is concave along this segment because the weights have opposite slopes. At both endpoints \(0.81wz>0.12\). The necessary alternative contradicts total outside weight at most \(5\cdot10^{-12}\). This proves the asserted separation, including equality at the input radius.

[Exact replay](../checks/separation71.py) · [bounds](../logs/separation71.log) · [Lean geometry and implication](../lean/Case71.lean). The geometry uses true distances between points. The passage from probabilities to the scalar hypotheses in Lean is analytical.

## What did narrow the interval

[The two-moment calculation](MOMENTS.md) uses the same canonical vector and old sign-tree implications. It does not spend any of the triangle-test slack. Conditional on that chain, the surviving range is \(0.082706361<s<0.185819248\). A scalar gain from a triangle condition would need a further argument that the other branch constraints force one of the concentration or correlation conditions. The diffuse examples give a failure of the simplest such implication.
