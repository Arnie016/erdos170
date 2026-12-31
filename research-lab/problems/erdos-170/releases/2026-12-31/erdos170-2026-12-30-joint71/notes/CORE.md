# One law for 27 zeros and one probability for all the marks

Private mathematical note, 30 December 2026. Read with the [interval certificate](BAND.md), [six-law certificate](HULL.md) and [test outside them](EDGE.md). Decimal inputs are rational numbers. This is a written proof supported by integer inequalities. See [the run ledger](../RUN.md) for the boundary of the Lean checks.

## Statement being tested

Let \(R=6091/2500,\ L=501/500,\ \theta=2239/500\). Set
\[
 d(t)=1-\cos(\theta t),\quad B(z)=R-2+2\,\mathrm{sinc}(z),\quad
 \delta=B(\theta),\quad V(z,t)=\delta\frac{1-\cos(zt)}{d(t)}.
\]
Use the entire continuation \(\mathrm{sinc}(0)=1\). A probability \(\nu\) on \((0,L]\sqcup\{*\}\) has star mass \(s=\nu(*)\), and
\[
 G_\nu(z)= B(z)-\int V(z,t)\,d\nu(t),\qquad
 h_\omega(t)=(\theta/\omega)^2(1-\cos(\omega t))/d(t).
\]
Set \(V=h_\omega=0\) at the star. These are the original variables, before any extraction of a fixed star mass. The trial moment box is
\[
 .531375\le \int h_{25}\,d\nu\le .562750,\qquad
 .029375\le \int h_{57}\,d\nu\le .060750.
\]
The inherited range for this stage is enlarged to \(.082\le s\le.186\). The two endpoints are included. The derivation of this range from older branch calculations is a separate obligation. See [prior scope](../inputs/SCOPE.md).

For \(j=0,\ldots,26\) take the closed disk with center \(w_j\) and radius \(r_j\) from entries 0, 1 and 8 of row \(j\) of [windows](../inputs/partial71.json), divided by \(10^9\). We test the following simultaneous conditions, called the all-ones branch.

* There is a zero \(\xi_j\) of **this** \(G_\nu\) in each of the 27 disks.
* One probability \(p\) on \([0,1]\) satisfies
\[
 \left|\int e^{i\theta x}\,dp(x)\right|\le .02854\sqrt{s},
 \qquad \int e^{i\xi_j(1-x)}\,dp(x)=0\quad(0\le j<27).
\]
The allowance for the first equation follows, for example, from the product identity with the lower multiplier bound in the earlier scope. Both checkers verify
\(\delta<R(.02854)^2(1-\theta^2/6000000)^2\).
We use only the displayed conditions. Correlation charges, the three averaged scores, real nonnegativity and the excess mass budget could restrict this set further. No independence of the 27 choices of lag law or mark probability is allowed.

## Universal estimates and zero identification

For [the band proof](../checks/band.js) enlarge each radius by .03. For [the hull proof](../checks/joint.js) leave it unchanged. Write \(\rho\) for the working radius, \(Y=\Im w+\rho,\ Z=|w|-\rho\). The checks give positive lower imaginary part, \(Z>10,\ |w|+\rho<180\), and \(Y<4.56\) (hull 4.52). On these disks
\[
 |B''|\le {2\cosh Y\over Z}(1+2/Z+2/Z^2)=B_2(w),\qquad
 |B'''|\le {2\cosh Y\over Z}(1+3/Z+6/Z^2+6/Z^3).
\]
Use constant bounds \(B_2=.55,B_3=.60\) (hull .53 and .70). The derivative formulas follow by differentiating \(2\sin z/z\).

For lags split at .16 and .4 the three lower bounds on \(d\) are \(9t^2,.24,1.2\), respectively. First use the quartic lower bound on \(1-\cos\). On either later interval \([l,u]\), \(\theta(l+u)<6.28<2\pi\) makes the left endpoint a minimum. The corresponding upper bounds on \(\cosh(Yt)\) are \(1.3,4,49\) (47 in the last range for the hull). Both sine and cosine have modulus at most this hyperbolic cosine. Integrating from zero once and twice gives
\[
 |\sin(zt)|\le |zt|\cosh(Yt),\qquad
 |1-\cos(zt)|\le |zt|^2\cosh(Yt)/2 .
\]
These inequalities near zero and the direct ones elsewhere, with \(.00198<\delta<.002\), give \(|V|\le5,\ |V_z|<.085,\ |V_{zz}|<.085\) (hull .08 and .081 for the derivatives). The removable singularity as \(t\downarrow0\) permits differentiation under the integral, locally uniformly in \(z\).

Subtract the constant derivative \(B'(w)\) before integrating along a chord. For any lag probability,
\[
 |G_\nu(z)-G_\nu(z')|\ \ge\
 (|B'(w)|-\rho B_2(w)-.085)|z-z'|.
\]
For the hull use .08. The coefficient is verified positive in every working disk. This gives uniqueness and simplicity whenever a zero exists. It does not supply existence in an original disk for an arbitrary law.

## Interpolation of zeros with shared weights

Fix one parameter cell. For every frequency use the same \(\lambda_i\ge0,\ \sum_i\lambda_i=1\). There are analytic functions \(G_i=B-U_i\), possibly from signed lag combinations, with \(|U_i''|\le H\). Let \(G_*=\sum_i\lambda_i G_i\). The respective applications prove a uniform error \(|G_\nu-G_*|\le\epsilon\) on the working disks. At each frequency suppress \(j\) and take the rational points \(z_i\) in the fourth field of the anchors divided by \(10^{12}\). The arithmetic checks \(|G_i(z_i)|<10^{-9}\). No equality at these points is presumed.

Use the weighted expectation \(E\) over \(i\), set \(b=Ez_i,\ W_i=U_i'(z_i)\), and
\[
 M_2=E|z_i-b|^2=\sum_{i<k}\lambda_i\lambda_k|z_i-z_k|^2 .
\]
Taylor expand \(B(z_i)\) at \(b\) and \(U_i(b)\) at \(z_i\). The first-order term of \(B\) vanishes on averaging. Thus
\[
 |G_*(b)|\le10^{-9}+\tfrac12(B_2+H)M_2+
 |E[W_i(z_i-b)]|.
\]
Taylor expansion of \(B'\) and the first derivative bound for \(U_i'\) give
\[
 \Im G_*'(b)\ge E\Im G_i'(z_i)-\tfrac12 B_3 M_2-H\sqrt{M_2}.
\]
Suppose the last expression is at least \(\sigma+.01,\ \sigma>0\). Let \(g>0\) dominate the bound for \(|G_*(b)|\) plus \(\epsilon\). The checks keep the closed circle of radius \(r=g/\sigma\le .03\) about \(b\) inside the working disk. On the circle,
\[
 |G_\nu(z)-G_*'(b)(z-b)|\le g+\tfrac12(B_2+H)r^2
 \le g+.285r^2 <(\sigma+.01)r .
\]
Rouché gives a zero within the circle. Uniqueness on the working disk identifies it with the original required zero, even if the circle extends outside the original disk. If an original disk has no zero the tested conditions already fail. This proof needs no derivative estimate for the interpolation error.

## A single separating inequality

With \(y=1-x\) and \(\langle c,f\rangle=\Re(\overline c f)\), the mark check proves, simultaneously for all \(x\in[0,1]\) at each vertex,
\[
 f_i(x)=\langle A,e^{i\theta x}\rangle+
 \sum_j \langle c_j,e^{iz_{ij}y}\rangle >
 .02854\sqrt{s_{\rm top}}|A|+H_i .
\]
Here \((A,c_0,\ldots,c_{26})\) are consecutive complex pairs in coeff divided by \(10^{10}\), fixed across the cell, and \(H_i\) is min6 at row \(i\) divided by \(10^6\). The curvature constant \(H\) and the mark margins \(H_i\) are distinct.

Average with those same \(\lambda_i\). For one frequency let \(1<\beta\le\min_i\Im z_i\). Replacing the averaged wave by \(e^{iby}\) costs at most \(.271 M_2/\beta^2\) since the first-order terms cancel and the second derivative is bounded by \(y^2e^{-\beta y}\le4e^{-2}/\beta^2\). Next use \(a=.28/\Im b\) and replace it by \(e^{iba}e^{i\xi(y-a)}\), which integrates to zero by the assumed equation. Indeed \(a\in[0,1]\), and
\[
 |y-a|e^{-\Im b\,y}\le .28/\Im b
\]
by maximizing on the two sides of \(a\) and using \(e^{-1.28}<.28\). The second replacement costs at most \(.289g/(\beta\sigma)\) by integrating the exponential along the frequency segment and using \(.28e^{.03}<.289\). It is enough, therefore, that
\[
 E H_i>\sum_j |c_j|\left({.271M_{2,j}\over\beta_j^2}
             +{.289g_j\over\beta_j\sigma_j}\right).
\]
Integrate against the common \(p\). The shifted waves disappear and the mean term is at most the cap. The strict inequality contradicts this. Only this last inference uses positivity and normalization of the mark law. The full analytic argument remains outside Lean.

## Integer proof of the pointwise mark inequalities

The two mark scripts use one implementation of a Taylor and Bernstein proof adapted from the earlier project. They do not call the interval library for the zero calculations. Divide \(y\) into 256 closed intervals, use an affine local parameter in \([0,1]\), and work in ticks of \(10^{-30}\). For each wave \(iz/256\) is exactly representable with norm below .7. Repeated multiplication followed by division by the power index computes divided powers with truncation below two ticks in complex norm per step. Contraction bounds the accumulated error in one divided power by \(10^{-29}\). The degree 31 step exponential has error under \(32\cdot10^{-29}\), including the tail \(3/32!\). Up to 256 advances from 1 cost less than \(10^{-24}\), since the true step has modulus at most 1 and computed states are checked below 2. The real-frequency term starts at the reversed knot and negates the odd local powers.

With total component norm of the coefficients below 1000, degree 14 local tails sum to at most \(3000(.7)^{15}/15!<2\cdot10^{-11}\). The remaining arithmetic error before basis change is below \(10^{-18}\) by summing the power and state errors over the 15 terms and the final products. The checker reserves \(10^{-10}\) and obtains an upper bound on the mean cap by adjacent squares at scale \(10^{-12}\). The coefficient of Bernstein index \(i\) gains from power \(k\le i\) the factor \(\binom{i}{k}/\binom{14}{k}\). Round every contribution down, including negative ones. Unless every coefficient exceeds the full target, take both de Casteljau halves, rounding averages down. Nonnegative basis functions sum to one, so this covers all real marks including endpoints. A failed strict comparison, an uncovered child or a depth cap would not count as a proof.

The other numerical checks use [outward integer intervals](../inputs/arithmetic.js) at scale \(10^{-32}\), and [higher precision](../inputs/arithmetic64.js) at \(10^{-64}\) for example X. Each exponential uses the argument divided by 256, Taylor degree 32 or 64 with component error one tick from \(3/33!\) or \(3/65!\), then eight squarings. Products use all four corners, divisions have positive denominators after sign correction, and square roots use consecutive integer squares. BigInt has no fixed word overflow. Numeric inputs for proof arithmetic are safe integers before conversion. Decisions in the search scripts play no part in these inequalities.
