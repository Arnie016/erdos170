# A stronger test on the same finite control probabilities

Private · 30 December 2026 · includes two local separations for case 71

## What changes

The [first proof](SHORT-LAGS.md) actually established \(H([10^{-7},c))>1/4500\) before converting it to short probability. The second set of constants below gives
\[
 \boxed{\,s\le.186\ \Longrightarrow\ H([10^{-9},c))>.00275\,},\qquad
 c=11h,\quad h=167/24000.
\]
Here \(H\) is the folded positive excess of a **physical measure** as in that proof, and \(s\) is the star mass. The condition on \(s\) covers the entire previously reported conditional interval for case 71. It is not asserted for every law of the rectangle.

The difficulty is that \(H\) is not the recorded probability. Its mass near zero is divided out by the factor \(d/\delta\), and the first two labels are omitted. A polynomial that vanishes twice at zero gives a usable one-sided test. For two particular three-band families this rules out even a *different* physical representative with the same canonical control vector. A general collection of weights in an outer relaxation is not assumed to have this representation.

## Second set of constants

Repeat the Borel heavy-set, interval overlap and anchor argument in [Short positive lags](SHORT-LAGS.md) using
\[
 r=10^{-9},\qquad \tau=10^{-4},\qquad \ell=.076,\qquad E=H([r,c)).
\]
Assume \(E\le.00275\) and \(s\le.186\). The upper bound \(H([c,L])\le.035(1-s)\le.035\) is unchanged. With \(M=\sqrt R<1.6\),
\[
 K_0\ge.39865,\quad a^2\ge P\ge.39833,\quad
 N\le1+(.00016+.00275)/.076=7891/7600.
\]
Here \(a=\mu(A)\), \(P\) is the near heavy-heavy pair mass and \(N\) is the smoothed remainder's squared norm. As \(\ell<c\), the same tent bound applies. The sinc factor is above .995 and \(\theta(L+\ell)<2\pi\). Thus the Fourier bound for the remainder is below .607. Also \(|\widehat\mu(\theta)|\le\sqrt{.002\cdot.186}<.0193\). For any interval of radius \(r\) with mass at least \(m>0\), the same covering proof gives
\[
 a\le .0193+.607+\theta r(1.6)+\frac{.002+12r(1.6)/\tau}{m}.
\]
The numerator is .002192. First \(K_0>.24M\) gives an anchor with \(m=.24\), yielding \(a<.637\). Now \(P>.62\cdot.637\) gives one with \(m=.62\), yielding \(a<.63\). But \(.63^2=.3969<.39833\). This contradiction also covers equality in the assumed excess bound. [Rational comparison and polynomial construction](../checks/annulus2.js) · [log](../logs/annulus2.log)

## A finite inequality for any admissible polynomial

Write \(q_{ji}=(Q\nu)_{ji}\) for [the common Taylor map](../inputs/MAP.md), \(q_j=\sum_i q_{ji}\). For a polynomial \(P(t)\) of degree at most 16 on \([0,h]\) assume
\[
 P(0)=P'(0)=0,\quad P(t)\ge0,\quad P(t)\ge1\text{ for }r\le t\le h,\quad P(h)>0.
\]
Write \(P(hu)=\sum_i b_i\binom{16}i u^i(1-u)^{16-i}\). The first two coefficients vanish. For \(2\le i\le16\) use the exact rational Taylor denominators \(D^0_{0i}\) of the preceding map, decreasing **only the last** by \(\epsilon=10^{-40}\) to obtain \(\bar D_i\). Indeed \(\theta h<1/32\), \((1/32)^{17}/17!<\epsilon\), and \(\bar D_i>10^{-6}\) with \(\bar D_{16}>1/3000\). All these denominators are rational because the first cell starts at zero.

Define the rational linear expression
\[
 J_P(q)=\frac1{500}\left(\sum_{i=2}^{16}\frac{b_i}{\bar D_i}q_{0i}+
        2500\sum_{j=1}^{10}q_j\right).
\]
The **direction** of the last adjustment matters. All other coefficients are exact, even if signed. The final coefficient \(b_{16}=P(h)>0\) multiplies \(D_{0,16}(u)/\bar D_{16}\ge1\), so substituting the true common probabilities majorizes the numerator \(P(t)\) pointwise. More explicitly the first sum integrates
\[
 \frac{P(t)+b_{16}u^{16}(D_{0,16}(u)/\bar D_{16}-1)}{d(t)}
\]
against \(\nu\) on cell 0. The correction is nonnegative and at most \(2\epsilon\cdot3000\, b_{16}u^{16}\) in the numerator. For cells 1 through 10, \(d(t)\ge 9h^2>1/2500\). Since \(\delta<1/500\), we conclude
\[
 H([r,c))\le J_P(q).
\]
There is no evaluation of \(1/d\) at zero. The two null labels play no role. The interval includes \(r\) and excludes \(c\), exactly as required by the half-open cell rule.

### Medium perturbation at .006

Take \(f=.006,\ r=10^{-7}\) and
\[
 P(t)=(t/r)^2[2(t-f)/f]^6+4(t/f)^2 .
\]
On \([r,f/2]\) the first term is at least one, and on \([f/2,h]\) the second is at least one. On \(|t-f|\le10^{-5}\), \(P<4.1\). Also \(b_{16}<10^9\) by \(h<.007\) and \(2(h-f)/f<1/3\). Hence the correction is below \(6\cdot10^{-28}\). On this band \(d(t)>.0003\). The [medium example](WINDOWS.md) puts only \(10^{-7}\) here and no weight in cells 1–10, so
\(J_P(q)<1/300000<1/4500\). The short-lag mass threshold alone allowed the vector. This row excludes it at every star value of the example.

### Tiny perturbation at .0001

Use \(r=10^{-9}, f=.0001,\ x=t/f,\ C=10010000000\). Put
\[
 P(t)=1+(1-x)^{14}\big(Cx^2-14x-1\big).
\]
At zero both the value and first derivative vanish. For \(0\le x\le10^{-5}\), \((1-x)^{14}(1+14x)\le1\) by differentiation, so \(P\ge0\). At \(x=10^{-5}\) the bracket is positive and increasing thereafter. This proves \(P\ge1\) throughout \([r,h]\). On the band \(0.9\le x\le1.1\) we have \(P\le1+.1^{14}C(1.1)^2<1.000122\). With \(X=h/f>1\), \(b_{16}\le1+CX^{16}\), so the numerator correction is at most
\[
 6000\epsilon(1+CX^{16})(1.1/X)^{16}<10^{-20}.
\]
Therefore for the tiny example,
\[
 J_P(q)\le\frac{.002\cdot10^{-7}(1.000122+10^{-20})}{9(.00009)^2}
       <.002744<.002750.
\]
This separates its **entire common vector** from physical vectors with the same star. The example did pass the earlier annulus bound \(1/4500\). No choice of another lag distribution sharing the vector repairs this second violation. Both rows also exclude the earlier unperturbed vectors, for which \(J_P=0\).

## Practical limit

The second row has coefficients of order \(10^{42}\) before the outer factor. These are exact rational comparisons on a known family. Fixed-width accumulation, ordinary floating point or replacing a real vector by rounded coordinates could lose the entire margin. A proposed numerical solver would need a rigorous rounding budget, or an adaptive refinement of the first cell. The proof imposes a necessary inequality. It does **not** establish that all other feasible vectors in the case violate it. The smallest useful next test is an exact feasibility or separation check with these inequalities on a refined first cell, coupled to the same common mean and any further zero equations. Refinement would need a verified parent projection preserving all previous bounds.
