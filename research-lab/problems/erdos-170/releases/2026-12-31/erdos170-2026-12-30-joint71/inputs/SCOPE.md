# The constraints being tested

Private continuation, 30 December 2026. The two-gap expression is the one in the [preceding note](../inputs/TWO-GAPS.md) and the [exact saved row](../inputs/TWO-GAPS-ROW.json). IDs and array positions in the artifacts start at zero. “First 16 equations” below uses positions 0 through 15.

## Four levels of the question

1. **The physical problem.** A nonnegative finite measure \(\mu\) with support diameter at most \(L=501/500\), mass squared \(R=6091/2500\), has signed differences dominating length on \([-1,1]\). The earlier finite-ruler reduction uses smoothing and separately keeps the unsmoothed mark law for its zero tests. Under the preceding two-gap argument a physical law with star \(s\le.186\) must have combined charge \(J>.015\). A conclusion \(J\le.015\) from its other hypotheses would therefore be an exclusion, not an example of a physical law. This argument is mathematical, not a kernel-checked reduction.
2. **Product identity.** In the analytic reduction one asks for a mark probability \(p\) on \([0,1]\) and an allowed entire multiplier \(\tau\) with \(G(z)=R\tau(z)^2\widehat p(z)\widehat p(-z)\) identically. The multiplier has no zeros in the upper half-plane, \(\tau(0)=1\), and \(|\tau(\theta)|\ge1-\theta^2/6000000\). The supported version has \(\tau=1\). A general formal multiplier by itself need not provide a physical autocorrelation factor.
3. **Coupled 27-window requirements.** After the archived companion exclusions the branch of interest is all ones. Given one lag probability, each of its 27 selected transform zeros must be used in the corresponding mark equation. All equations and the low-frequency mean use the **same** positive mark law. The moments, common control vector, real-axis positivity and three averaged receipts are additional requirements. This finite system is necessary under the preceding reduction. This run does not identify it with either the product identity or a physical measure.
4. **Relaxations.** Requiring fewer simultaneous equations, or allowing arbitrary points of the disks in those equations, loses information. The counterexamples here address these exact relaxations. Neither of them completes level 3.

No full-system feasible witness or full case contradiction has been established. Any statement that different lag laws or a different branch have been eliminated needs its own coverage proof.

## Definitions for the private trial

Let \(\theta=2239/500,\ d(t)=1-\cos(\theta t)\), \(M=R-2\), \(B(z)=M+2\,\mathrm{sinc}(z)\), \(\delta=B(\theta)\), with \(\mathrm{sinc}(0)=1\). Use a probability \(\nu\) on \((0,L]\sqcup\{*\}\) with star mass \(s\) and
\[
 V(z,t)=\delta(1-\cos(zt))/d(t),\qquad
 G_\nu(z)=B(z)-\int V(z,t)\,d\nu(t).
\]
Star entries of lag functions are zero. Off zero the folded excess is \(H(dt)=\delta\,\nu(dt)/d(t)\) on positive lags. This must cost at most \(M\) to allow the remaining mass at zero. In these conventions \(G(0)=R,\ G(\theta)=\delta s\). On the real axis \(G\ge0\) for a physical measure. The two moments in this box are
\[
 .531375\le\int h_{25}\,d\nu\le.562750,\qquad
 .029375\le\int h_{57}\,d\nu\le.060750,\qquad
 h_\omega=(\theta/\omega)^2(1-\cos(\omega t))/d(t).
\]
The inherited conditional star interval is \((.082706361,.185819248)\). The broader family checks use \([.082,.186]\). The 27-mode necessary test needs only \(0\le s\le.186\). Those scope conditions should not be dropped.

The bit-one equation at \(z_j\) is
\[
 \widehat p(-z_j)=0 \quad\Longleftrightarrow\quad
 \int e^{iz_j(1-x)}\,dp(x)=0.
\]
Set \(\phi=\widehat p(\theta)=\int e^{i\theta x}dp(x)\). We allow \(|\phi|\le .02854\sqrt s\), an outward relaxation of the archived bound including smoothing. The actual example means have the supported norm exactly. The original 27 disks come from the first, second and ninth entries of each window in partial71, scaled by \(10^9\). The inner ones come from pilot71. The 0.059 star extraction in the previous computation changes the representation of a given lag law. Here all functions of the law refer to the original \(\nu\).

## The three archived averaged constraints

Write \(q=Q\nu\) for the [canonical Taylor/Bernstein weights](../inputs/MAP.md). For a receipt with scale \(z=Z/10^9\) and complex entries \(T_g\) divided by \(10^9\), put
\[
 A(T)=\Re(\phi T)-\tfrac12\widehat D(|T|^2/z+zs),\qquad
 \widehat D=2853950952968340477122819290111903193/10^{38}.
\]
Each original lower, restricted lower and upper receipt requires a positive residual
\(\sum_{ji}q_{ji}A(T_{g(ji)})+sA(T_*)+\mathcal L(s)\).
Here \(g(ji)\) counts cutoffs strictly below \((167/24000)(j+i/16)\). The last row is the star. Subtract the receipt's margin divided by \(10^9\) in each allowance, adding the recorded star charge times \(s/10^{27}\) for a lower receipt or shift times \((1-s)/10^9\) for an upper receipt. The control labels specify the coefficients, not measured distances. The [inherited construction](../inputs/LIMIT.md) explains the common phase and interpolation. The checks in this run test the resulting inequalities, not the archived derivation of them from millions of sign inequalities.

## Exact two-gap functional

Put \(h=167/24000,\ c=11h,\ r=10^{-9},\ U=[.00001,.00003]\cup[.00009,.00011]\). For the combined saved row, \(J(q)\) uses its 15 signed prices for cell 0, price 105 throughout cells 1 to 10, and zero beyond and at the star. Its necessary inequality in the preceding physical argument is \(J(q)>3/200\). The separate analytic lower bound
\[
  J(Q\nu)\ge H([r,c))+20H([r,c)\setminus U)                \tag{1}
\]
is just a pointwise majorization, valid even for a proposed lag law before physical factorization. In particular a **lower** bound for \(J\) above .015 proves a law passes that row. A small right side would not prove a violation. The source [finite transfer](../inputs/ANNULUS.md) and [two polynomials](../inputs/TWO-GAPS.md) explain the directed change of the last denominator. The row was independently reconstructed twice in the previous checkpoint. This run uses (1) to avoid subtracting prices of order \(10^{46}\) on rounded weights.

## Provenance and scope of independence

Arnav Salkade directed the investigation of triangles, common laws, subdivisions and correlation. Earlier Claude and Codex work produced the archived ledger, windows, joint charges, examples and two-gap construction. The new searches, examples, direct window estimates, separation tests and checks were developed in this Codex continuation. Adrián Castro Puertas’s v2, *Fourier zeros and the restricted sparse ruler constant*, supplied the public probability and zero framework. The local manuscript used for definitions was the same archived source as the previous checkpoint, lines 69–108, 143–213, 238–262 and 312–321, SHA-256 fa4a7cbc05fce5902d7032c33f921eb03dd07dc8be30de8d244d85a5703a3b65. The private trial differs from the paper’s theorem. No public literature ranking or new public bound was audited here.

The arithmetic and independent Bernstein paths reuse the **same proposed coefficients and centers**. They use different arithmetic and different ways to cover the real mark interval. They do not count as independent human reviews or separate model investigations. Relative links within immutable copies under inputs point to their original project locations.
