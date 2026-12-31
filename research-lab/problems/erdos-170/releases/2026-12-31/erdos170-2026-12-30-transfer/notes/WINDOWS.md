# Case 71 · analytic counterexamples with real-axis positivity

Private · 30 December 2026 · this is a test of necessary conditions

## What is and is not compatible

For **every** \(s\in[0.082720,0.185808]\), the following reduced conditions are jointly feasible. They include the short-lag probability threshold, both case 71 means, the three averaged residuals, positivity of the entire difference transform on the full real axis, the 27 original and 27 nested zero disks for this family, and the first **three** bit-1 mark equations with a common mark mean. The finer of the two perturbations also passes the actual annular excess test and hence its finite majorant below.

There is no positive mark measure factoring **this specified lag law**. This last assertion has a short proof at the end. The three-equation mark law is required to give the Fourier mean and the three zeros only. One cannot silently require that same law to give the proposed autocorrelation. I do not exclude a different lag law with the same projected information. I do not check the remaining 24 mark equations. The interval in the preceding private work remains open.

## Probabilities and means

Use the notation \(R,\delta,\theta,d,H,s,\nu\) of [the physical calculation](SHORT-LAGS.md), now **without** assuming a physical factorization. Write \(U_x\) for the uniform law on \([x-10^{-5},x+10^{-5}]\), and put \(p=10^{-7}\). Interpolate \((s,w,v)\) between \((.082,.220,.698)\) and \((.186,.430,.384)\). Take
\[
 \nu=wU_{.078}+(v-p)U_{.102}+pU_f+s\delta_*,\qquad
 f=.006\ \text{or}\ .0001 .
\]
There is no atom at a positive distance. The three bands are strictly inside cells 11, 14 and 0 respectively. A short mass of \(p\) exceeds \(10^{-14}\). Define \(H=\delta\,\nu/d\) off the star and zero, and place the remaining mass from \(R-2\) at zero. On the main bands \(d>.05\). On either short band \(d\ge9t^2\). The short band's contribution to \(H\) is below .003 and the other two together cost at most .04. Thus \(H(\{0\})>.39\). The smaller center .0001 puts more than .001 into the annulus \([10^{-7},11h)\), by \(d(t)\le\theta^2 t^2/2\). All these comparisons include interval endpoints.

For \(h_\omega=(\theta/\omega)^2(1-\cos\omega t)/d(t)\), \(\omega=25,57\), the derivative on the main bands is bounded by
\[
 (\theta/\omega)^2(\omega/.05+2\theta/.05^2)<140.
\]
On the short bands \(0\le h_\omega\le\theta^2/18<2\). Both main bands also have values between zero and two. Hence it costs at most \(140\cdot10^{-5}+2p\) to spread and move the mass from the centers. Affine interpolation of the two endpoint means with outward arithmetic gives
\(0.53160<x<0.56137,\ 0.03154<y<0.05943\), strictly inside the box. [Calculation](../checks/family.py) · [log](../logs/family.log). This script spells out the .006 center. The replacement .0001 has the identical group and the same upper bound of 2. Its smaller denominator is handled separately in [the integer checks](../checks/real-axis.js).

## Simultaneous average inequalities

Use the two overlapping phase rows in [the previous construction](../inputs/LIMIT.md) and \(\phi=\sqrt{\delta s/R}\,\zeta\), with \(|\zeta|=1\) and \(|\phi|<.02\). For each receipt use its own coefficients \(T_g\), star \(T_*\), positive price \(z\) and allowance \(\mathcal L\). The nonstar group is the number of listed cutoffs **strictly** below the nominal label position. Form
\[
 b_g(s)=\sqrt{\delta s/R}\big((1-s)A_g+s A_*\big)
 -\frac{\widehat D}{2}\left(\frac{(1-s)|T_g|^2+s|T_*|^2}{z}+zs\right)
 +\mathcal L(s),\qquad A_g=\Re(\zeta T_g).
\]
Here \(\widehat D=2853950952968340477122819290111903193/10^{38}\), \(S=10^9\), \(T_g\) and \(z\) are the stored joint entries divided by \(S\). Use star charge times \(s/S^3\) for each lower allowance or shift times \((1-s)/S\) for the upper one, subtracting the stored margin divided by \(S\) in both cases. These are the **averaged requirements**, separately from their derivation from the sign trees.

For every involved group, \(A_g,A_*>0\) and \(3s(A_*-A_g)-A_g<0\) at both ends of the applicable phase interval. The latter expression is affine in \(s\) and controls the sign of the second derivative. Each \(b_g\) is concave, so a rational lower square root at the endpoints suffices. Groups 3, 4 and 5 cover the main bands. The short band lies entirely in group 0 after dropping null labels. Its relative nonstar weight is \(p/(1-s)<1/8000000\). The combined lower estimate is the least main-group lower bound plus the negative part of the difference between group 0 and that lower bound times \(1/8000000\). This is valid for the actual common vector without fixing the internal group shares. All six checks are strictly positive. The smallest displayed lower bound is about \(7.87545\cdot10^{-10}\). Group 0 by itself can be negative, so testing it in isolation would give the wrong conclusion. This check uses the archived coefficients, the old choice of phases and a new independent calculation of the trigonometric errors. It is not independent of the earlier choice of model.

## Every real frequency

The associated entire even function is
\[
 G(z)=B(z)-\int V(z,t)\,d\nu(t),\qquad
 B(z)=R-2+2\,\mathrm{sinc}(z),\quad
 V(z,t)=\delta(1-\cos(zt))/d(t)
\]
with the star integrand zero. Then \(G(0)=R\), \(G(\theta)=\delta s\). The main and short supports avoid zero. For \(|u|\ge6\),
\(G(u)\ge R-2-2/6-2(.04+.003)>0\).
For \(0\le u\le6\), use \(1-\cos(ut)\le(ut)^2/2\), \(t\le.11\), and the cosine lower bound for \(d\). This gives
\[
 G(u)\ge F(u)=R-2+2\,\mathrm{sinc}(u)-a u^2,\qquad
 a=\frac{.002\cdot .918}{\theta^2(1-(.11\theta)^2/12)}.
\]
On \([0,3]\) sinc is nonnegative. On \([3,6]\), \(|F''|\le2/3+2a<1\) by differentiating the integral of \(2\cos(ut)\) from \(t=0\) to 1. The [independent integer check](../checks/real-axis.js) proves \(F(j/100)>43/10^6\) at all 301 nodes using the alternating lower polynomial of degree 38 for sinc. The tail starts positive and decreases in magnitude there. The linear interpolation error is at most \((1/100)^2/8\) by the second derivative bound. Thus \(G>3\cdot10^{-5}\) on the real line. [Log](../logs/real-axis.log)

## Every window for this family

Use the 27 outer center-radius pairs \((w,r)\) from partial71 and the 27 conditioned pairs from pilot71, all scaled by \(10^9\). The disks in the first list are disjoint and each inner disk lies strictly in its corresponding outer disk. For either list on \(|z-w|=r\) compare \(G(z)\) to \(B'(w)(z-w)\). Put \(Y=\Im w+r<5,\ Z=|w|-r>10\). The upper bound on the difference is
\[
 \max_{\text{two endpoints}}|B(w)-w_a V(w,.078)-w_b V(w,.102)|
 +10^{-5}+.009 r+
 \frac{\cosh Y}{Z}\left(1+\frac2Z+\frac2{Z^2}\right)r^2,
\]
where \((w_a,w_b)\) are the original unperturbed weights. Their central expression has a convex norm along the interpolation interval. The final term bounds the second-order remainder of \(B\) by differentiating \(2\sin z/z\) twice.

* For all disks \(|z|<180\) and \(|\cos(zt)|,|\sin(zt)|\le\cosh(.55)<2\). On main bands \(|d'|<5, |d''|<21\), so differentiating twice in \(t\) bounds \(|V_{tt}|\) by 7922.4. Symmetry kills the linear term in the uniform average. The resulting error is at most \(7922.4\cdot10^{-10}/2\).
* On **either** short band use \(|1-\cos(zt)|\le |z|^2t^2\) and \(|\sin(zt)|\le2|z|t\) by integration along a segment. Hence \(|V|\le.002\cdot180^2/9<20\) and \(|V_z|\le.002\cdot360/9\). These also cover the tiny band without dividing by a coarse constant. The mass transfer costs at most \(p(20+.12)\) and the total derivative in \(z\) costs less than .009. Together with the center error this fits the \(10^{-5}\) allowance.
* The complex exponential calculation truncates \(e^{iz/256}\) at degree 36 and performs eight squarings on a \(10^{-36}\) grid. The modulus error starts below \(3/37!+2\cdot10^{-36}\), then obeys \(e'\le201e+2\cdot10^{-36}\) using the tested bound on the computed magnitude. The resulting error is below \(10^{-15}\). The rational checker pays \(10^{-12}\) for the derivative and \(10^{-10}\) for the center expression. All square roots are bounded by verified integer floors and upper neighbors. Decimal displays are diagnostic.

[Disk checker](../checks/disks.py) · [log](../logs/disks.log). The lower bound for \(|B'(w)|r\) exceeds the error by **more than 1/5000** in all 54 tests. Rouché's theorem gives exactly one zero counting multiplicity in each disk, the same zero in each nested pair. This direct proof does not certify windows for arbitrary laws of the rectangle or the archived linear estimates of root motion.

## Three simultaneous bit-1 equations

For the first three zeros \(z_j\) take support \(x=k/36\), \(k=0,3,13,16,20,22,27,32,36\). Use the nine real rows consisting of mass, real and imaginary parts of \(e^{i\theta x}\) and the real and imaginary parts of \(e^{iz_j(1-x)}\). Target \(y=(1,\Re\phi,\Im\phi,0,\ldots,0)\). The last six rows impose \(\widehat p_{\rm mark}(-z_j)=0\) because their nonzero prefactors are \(e^{iz_j}\). These are bit 1 in the source convention.

Let \(A\) be the true matrix and \(N\) its rational center approximation. [The checker](../checks/marks.py) constructs an exact inverse \(W\) of \(N\). Each entry error for a zero row is bounded by \(10^{-15}+r/[2(\Im w-r)]\), since \(u e^{-bu}\le1/(eb)<1/(2b)\) for \(u\ge0\). For the two mean rows the radius is \(10^{-15}\), and for the mass row zero. Write the vector of these bounds as \(d\). The map \(p\mapsto W(y+(N-A)p)\) preserves the total mass one by the first row. On the simplex every coordinate is at least \(W_{i1}-(|W_{i2}|+|W_{i3}|)/50-(|W|d)_i>.024\) with one-based indices. The Lipschitz constant in the sum norm is at most \(\sum_i(|W|d)_i<.091\). Thus it has a positive fixed point solving \(Ap=y\). [Log](../logs/marks.log). This argument uses the same disk arithmetic as the zero check. It does not solve the other 24 equations.

## Why no positive factor produces the specified excess

If \(K\) came from \(\mu\), it would have exactly one atom of \(\mu\) of mass \(b=\sqrt{H(\{0\})}>.62\). Indeed the diagonal mass is the sum of squared atom masses, and two distinct atoms would create a positive-lag atom. Let \(\beta\) be the atomless remainder. Its pair measure has no diagonal mass and is dominated off zero, at distances below the first band, by the folded baseline. Smooth \(\beta\) by a centered uniform interval of width \(\ell\) strictly smaller than the first positive band edge. The overlap identity in [the short-lag proof](SHORT-LAGS.md) gives squared norm at most 1. Sending \(\ell\) to zero in the positive-cosine estimate gives \(|\widehat\beta(\theta)|\le\sqrt{\pi/(2\theta)}<.6\). Therefore \(|\widehat\mu(\theta)|>.02\), contradicting \(\sqrt{\delta s}<.02\). This argument even allows support diameter \(L\). It uses the **gap of this specified law**. An arbitrary law with the same finite controls need not have that gap. See [the finite separation](ANNULUS.md) for what can be concluded about the vectors.
