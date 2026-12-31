# How the simultaneous equations exclude candidates

Use [these definitions](SCOPE.md) and the [zero bounds](ZEROS.md). We identify complex numbers with real pairs and write \(\langle a,b\rangle=\Re(\overline a b)\). This convention is specific to this test. The earlier receipt uses the real part of a product without conjugation.

For \(x\in[0,1]\) put \(y=1-x\). With chosen centers \(z_j\) and coefficients divided by \(10^{10}\), set
\[
 f(x)=\langle A,e^{i\theta x}\rangle+\sum_j\langle c_j,e^{iz_j y}\rangle,
 \qquad K(s)=D\sqrt{s}|A|,\qquad D=.02854.
\]
If the equations hold at these points for one probability and \(|\phi|\le D\sqrt s\), its average of \(f\) is at most \(K(s)\). The norm relaxation follows from \(\delta<R D^2(1-\theta^2/6000000)^2\). A uniform strict lower bound \(f>K(s)\), after allowing for actual zero motion, contradicts feasibility. There is no phase restriction beyond this disk.

## A necessary test on the full 27-equation branch

Let \(b_j\) be the fixed rational centers of [B](../inputs/second.json) for \(0\le j<27\), and use the [27 coefficients and mean pair](../inputs/allcoeff.json). These do not depend on the unknown law. If \(s\le.186\), \(G_\nu(\xi_j)=0\) in the respective original windows, and a single positive mark probability satisfies the bit-one equations at those zeros and the norm condition, then
\[
 \boxed{\displaystyle\max_{0\le j<27}|G_\nu(b_j)|>.00036.}      \tag{1}
\]
This is a disjunction of tests on the **same** lag law. It says nothing about whether the remaining laws meet the two-gap inequality.

**Proof.** At \(z_j=b_j\) both implementations below give \(f(x)>K(.186)+.0485\) everywhere. Write \(d_j=|\xi_j-b_j|,\ g_j=|G_\nu(b_j)|\). The maximum outer radius is .387561531 so \(d_j<.776\). Expand \(B\) at \(b_j\), where \(|B'(b_j)|>.38\). Bound its remainder by \(.265d_j^2\) and the change in the integral of \(V\) by \(.08d_j\). This gives
\[
 .30d_j\le g_j+.265d_j^2.
\]
If all \(g_j\le.00036\), substituting \(d_j\le.776\) in one factor of the quadratic gives \(d_j\le.004\), and repeating gives \(d_j<1/800\).

In the test replace each wave by \(e^{ib_j a_j}e^{i\xi_j(y-a_j)}\), with \(a_j=.28/\Im b_j\). This has exactly zero mean by the given equation. With \(\beta=\Im b_j>1\),
\[
 \max_{0\le y\le1}|y-.28/\beta|e^{-\beta y}\le.28/\beta
\]
because the positive-side maximum on the half-line is \(e^{-1.28}/\beta\). Integration along the complex frequency segment introduces at most the additional factor \(e^{1/800}\) since \(|y-a_j|\le1\). The replacement loss is therefore at most
\[
 \frac1{800}\sum_j\frac{.281|c_j|}{\Im b_j}
 <35.157/800<.045.
\]
The new function exceeds \(K(.186)+.0035\) everywhere and its mean is at most \(K(.186)\), a contradiction. The weak inequalities in the assumption include equality at .00036. [Exact arithmetic](../checks/cross.js) · [receipt](../logs/cross.log).

**Lean scope.** [Case71.lean](../lean/Case71.lean) proves C71.small_motion and C71.necessary over an ordered commutative ring. In the second statement use \(10^4\) times the original and modified tests, the real-frequency term and the cap. The assumptions include the distance and Taylor inequalities, monotonicity and normalization of the average, cancellation, the mean bound, the pointwise test and its variation. The kernel checks the deduction from these hypotheses, including the strict conclusion for some index. The embedding of the analysis, the coefficient checks, and the connection to a ruler are outside that theorem. [Axiom output](../logs/lean.log).

## Two different checks on the continuous mark interval

**Closed grid intervals with a second derivative bound.** Work in \(y\), with \(n=8192\) for the shorter tests and 16384 for (1). Start the mean wave at \(e^{i\theta}\), the others at 1. Use outward complex arithmetic for the initial values and each single-step multiplier. Each computed midpoint differs from its exact value by at most \(2\cdot10^{-19}\). The true multipliers have norm at most 1. Rounding the complex product toward zero costs at most \(2\cdot10^{-32}\). By induction, the computed state has norm below 2 and its error grows by at most \(5\cdot10^{-19}\) at each step, remaining below \(10^{-14}\). Sum the dot products with integers before one downward rounding. The sum of coefficient norms is below 300 for the shorter tests and 500 for (1), so subtract \(3\cdot10^{-12}\) or \(5\cdot10^{-12}\). On every closed grid interval subtract in addition
\[
 (|A|\theta^2+\textstyle\sum_j |c_j||z_j|^2)/(8n^2)
\]
by the second derivative interpolation inequality. The [27-mode log](../logs/cross.log) gives a minimum above the cap by more than .049875 before motion.

**Independent polynomial subdivision.** [This second implementation](../checks/bernstein.js) uses its own \(10^{-30}\) integer scale and no arithmetic functions from the first. For each of 256 equal \(y\)-intervals use the local coordinate \(u\in[0,1]\) and step \(v=iz/256\), of norm less than .7. For the mean use the opposite direction, with the start phase evaluated from the right. The divided powers \(v^k/k!\) are formed recursively. Complex truncation costs less than \(2\cdot10^{-30}\) per operation, and \(.7\) bounds the propagation factor, so each divided power has error below \(10^{-29}\). For propagation to cell starts, use degree 31, with tail below \(3/32!<10^{-30}\). The step error is less than \(32\cdot10^{-29}\), including rounding. The computed states have norm below 2 by explicit checks. Propagation over 256 steps against true multipliers of modulus at most 1 gives error below \(10^{-24}\).

Within each cell use degree 14. The sum of absolute real and imaginary coefficients is below 1000. Errors from starts, powers and products through 15 terms are less than \(10^{-18}\) in value on the unit interval. The tail is at most \(3000(.7)^{15}/15!<2\cdot10^{-11}\). The checker sets aside \(10^{-10}\) on top of an upward bound on \(K\) by integer squaring. Convert monomials using \(\binom ik/\binom{14}k\) for \(k\le i\), rounding each contribution down. If necessary subdivide at the midpoint by repeated downward-rounded averages. Nonnegative Bernstein basis values summing to one justify the strict comparison on every closed leaf. Both children are required whenever a split is made.

[All 12 settings passed](../logs/bernstein.log). Nine A settings used 256 leaves each with reserve .0017. B with 18 equations and the test for (1) each used 257 leaves, with reserves .0025 and .0485. The [C comparison](SIXTEEN.md) adds 256 leaves for 17 equations with reserve .004. The total of 3,074 leaves concerns **one-dimensional mark intervals**. The check reuses the proposed rational frequencies and coefficients. It does not independently reproduce root locations or cover the space of lag measures.

## Extending the shorter tests

For B use the first 18 waves and the dual in second.json. For a root in an outer disk put \(\gamma_j=\Im w_j-r_j>0\), \(H_j=1/(2\gamma_j)\). Along a segment there, both the first and second derivatives in frequency of the wave have norm at most \(H_j\), by \(y^2\le y\) and \(ye^{-\gamma_j y}\le1/(e\gamma_j)\). Subtract \(\sum H_j |c_j|a\) for displacement \(a\). With \(a=10^{-8}\), the grid proof leaves more than .00347497. For \(a=3\cdot10^{-5}\) with an additional norm cost \(10^{-7}\) it leaves more than .00267639. [Tight](../logs/separateB.log) · [enlarged](../logs/near-B.log).

For A interpolate both coefficient pairs and centers between adjacent nodes in witness.json. For each wave, let \(C_j\) be the larger endpoint coefficient norm and \(\Delta\) the endpoint difference. The cost in addition to the smaller endpoint gap is bounded by
\[
 \sum_{j<16}H_j\left[C_j(a+|\Delta z_j|^2/8)+
              |\Delta c_j||\Delta z_j|/4\right].
\]
Indeed differentiate the dot product of the two interpolants twice to bound the chord error, then account for the radius \(a\) about the interpolated center. For the mean pair replace its interpolated norm by the linear interpolation of the endpoint norms. For \(s_0<s_1\) the extra cost above the chord of \(K\) is at most
\[
 D\left(\max_i|A_i|\frac{(\Delta s)^2}{32s_0^{3/2}}+
           \big||A_1|-|A_0|\big|\frac{\Delta\sqrt{s}}4\right).
\]
Use the curvature of the square root and the product of the two linear interpolants. This includes every interior value and both endpoints of all eight parameter intervals. With \(a=10^{-5}\) the grid calculation gives slack greater than .00114113. With \(a=3\cdot10^{-5}\) and a further \(10^{-7}\) norm cost it gives more than .00067712. [First proof](../logs/separate.log) · [enlarged](../logs/near-separate.log). These are gaps in the auxiliary test, with no direct interpretation as an improvement in a ruler constant.
