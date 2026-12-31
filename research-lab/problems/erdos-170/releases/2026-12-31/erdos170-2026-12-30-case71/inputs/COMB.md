# A finite linear constraint from averaging on separated intervals

Private · 30 December 2026 · principal new local result for review

## Result and example

Write \(R=6091/2500,\ \theta=2239/500,\ L=501/500,\ h=L/144,\ c=11h\). Assume the **physical measure** and Fourier normalization in [the first lemma](SHORT-LAGS.md) and \(s\le.186\). Use its folded excess \(H\). Set
\[
 f=.00006,\quad r=10^{-9},\quad
 E=H([r,c)),\qquad F=H([r,c)\setminus[f/2,3f/2]).
\]
Then
\[
 \boxed{E+20F>.015.} \tag{1}
\]
For the same canonical control probabilities \(q=Q\nu\) this yields a rational linear inequality
\[
 \boxed{J_{P_{\rm all}}(q)+20J_{P_{\rm out}}(q)>.015.} \tag{2}
\]
Both polynomials are specified below. This includes any physical candidate satisfying the earlier conditional star interval, without assuming the previous receipts or their validity for other cases.

The diagnostic example uses [the spread weights and phases](WINDOWS.md) with short center \(f=.00006\) and half-width .00001. This third redistribution has more than .004 and less than .009 of excess on \([.00005,.00007]\) by \(9t^2\le d(t)\le\theta^2t^2/2\). It passes the earlier probability and **both** annular thresholds, hence both of their finite majorants. All moment, averaged, root, three-mark and real-axis tests there still pass. For clarity, the band lies in cell zero, its relative weight and label group are unchanged, and the near-zero bounds for \(V,V_z,h_\omega\) hold on this entire cell. Only two coarse budgets change. The atom at zero of the proposed excess is greater than \(.4364-.04-.009=.3874>.62^2\), and the tail lower bound on the real axis is now \(.4364-2/6-2(.04+.009)>.005\). [Exact substitutions](../checks/escape.js) · [log](../logs/escape.log)

The specified lag law has \(F=0\), so (1) excludes it. More strongly, its vector has left side of (2) **below .0094**. The gap in this particular functional exceeds .0056. This is neither a separation in the global objective nor a uniform distance in probability, as the coefficients are very large. No claim is made about other candidates in case 71.

## 1. A smoothing function that removes the troublesome band

Keep the heavy set \(A=\{x:\mu([x-r,x+r])>\tau\}\), \(\tau=.0001\), \(B=A^c,\ a=\mu(A)\), and \(K_0,P\) of [the first lemma](SHORT-LAGS.md). Take \(m=630\) intervals of width \(w=f/2\), with centers
\[
     (j-(m-1)/2)\,2f,\qquad 0\le j<m.
\]
Normalize their indicator to a probability density \(k\). The total length is \(W=mw=.0189\), and the support spans \(d_0=.07551<c\). With \(\widetilde k(x)=k(-x)\), the function \(k*\widetilde k\) is nonnegative, of integral one, supported in \([-d_0,d_0]\), and bounded by \(1/W\). It vanishes when \(f/2\le |t|\le3f/2\). Indeed self-overlap of an interval vanishes at distance \(w\), and the next pair first touches at \(2f-w\). Single-point overlaps have zero length, including at the two endpoints.

Replace the single uniform average in the first proof by \(g=\mu_B*k\), \(N=\|g\|_2^2\). Integrating the autocorrelation of \(k\) against the pairs of \(\mu_B\), the portion with distance at most \(r\) is at most \(\tau M/W\), since each endpoint in \(B\) sees at most \(\tau\) total mass in that ball, \(M=\sqrt R\). On the rest the signed baseline costs at most one and the excess at most \(F/W\). In particular
\[
 N\le1+(.00016+F)/.0189 .
\]
Symmetry and \(\cos y\ge1-y^2/2\) give
\[
 \widehat k(\theta)\ge 1-\theta^2[w^2+(m^2-1)(2f)^2]/24>.995,
\]
by the variance of a uniform interval and a centered arithmetic progression. The support of \(g\) fits within one period. The positive-cosine argument gives, with \(B_0=|\widehat{\mu_B}(\theta)|\),
\[
 B_0^2\le b_2 N,\qquad b_2=\frac{22/7}{2\theta\cdot.995^2}.
\]
This step uses positivity, the support length and the physical pair law. Positivity of the proposed entire function on real frequencies supplies none of these facts by itself.

## 2. Eliminating the two mass variables

Suppose \(E+20F\le.015\). Then \(E\le.015,\ F\le.00075\), so \(B_0<.61\) and
\[
 K_0\ge .4014-E\ge .3864,\qquad a^2\ge P\ge .40108-E\ge .38608 .
\]
The .035 allowance for long lags is valid for all star values. Also \(v=|\widehat\mu(\theta)|\le\sqrt{.002s}<.0193\). As in the covering argument, each radius-\(r\) anchor of mass at least \(u\) implies
\[
 a\le B_0+.0193+1.6\theta r+.002192/u.
\]
First \(K_0>.24M\) gives \(u=.24\) by averaging, hence \(a<.64\). Then \(P>.60\cdot .64\) gives \(u=.60\) by averaging over \(A\), hence \(a<B_0+.023\).

For \(b\ge0\), completing the square at \(b=.6\) gives
\[
 (b+.023)^2\le (1+.023/.6)b^2+.023(.6+.023).
\]
Substituting \(B_0^2\le b_2(1+(.00016+F)/.0189)\), the resulting affine expression has intercept below .386 and slope below 20. But
\[
 .38608+20F\le .40108-E\le P\le a^2< .386+20F,
\]
a contradiction. This proves (1), including the equality boundary. The [exact script](../checks/comb.js) verifies the constants for the linear inequality and also a simpler disjunction used during development. [Log](../logs/comb.log)

## 3. Passage to the finite vector

Use \(x=t/f,\ C=3603600000\) and
\[
 P_{\rm all}=1+(1-x)^{14}(Cx^2-14x-1),\qquad
 P_{\rm out}=Cx^2(1-x)^{14}.
\]
Both are nonnegative on the first cell and vanish twice at zero. For \(P_{\rm all}\) the verification in [the annular lemma](ANNULUS.md) applies with \(r/f=1/60000\). Its bracket is positive and increasing from \(r/f\) onwards. For \(P_{\rm out}\), the derivative is \(2Cx(1-x)^{13}(1-8x)\). Thus the minimum on \([r/f,1/2]\) occurs at an endpoint, and it is increasing on \([3/2,h/f]\). All three endpoint values exceed one. Inside the omitted band it need only be nonnegative.

Use **exactly** the same functional \(J_P\) as in [the annular lemma](ANNULUS.md), with the directed last denominator. For the second row its pointwise majorization is needed only outside the omitted band, which is contained in cell zero. In both rows cells 1–10 enter with the same coarse price. This yields \(E\le J_{P_{\rm all}}\), \(F\le J_{P_{\rm out}}\) and proves (2).

## 4. The exact upper test on the diagnostic vector

Put \(X=h/f\) and \(p=10^{-7}\). Only the short band contributes to either row for this example. In both rows \(b_{16}\le 1+CX^{16}\). The extra numerator from the last denominator is at most
\[
 6000\cdot10^{-40}(1+CX^{16})(7/(6X))^{16}<10^{-20}.
\]
Write \(b=.002p/(9(.00005)^2)\). The variable \(x-1\) is uniform on \([-1/6,1/6]\). Using \(d(t)\ge9t^2\) cancels the factor \(x^2\) in the outer row, giving
\[
 J_{P_{\rm out}}\le
 b\,10^{-20}+\frac{.002 p C}{9f^2}\frac1{15\cdot6^{14}}=:D<.000019 .
\]
Since \(P_{\rm all}\le1+P_{\rm out}\), the **separate** correction estimate gives \(J_{P_{\rm all}}\le b+D\). The combined charge is at most \(b+21D<.0094\). The calculation uses the actual uniform average of the fourteenth power. Replacing it by its maximum would be much less precise.

This argument is a written proof supported by exact rational checks. Neither the measure argument nor (1) or (2) is claimed as a kernel theorem. The largest absolute unscaled first-cell coefficient is about \(7.04\cdot10^{45}\). The row is suitable for exact evaluation on specified inputs. Feeding rounded controls or machine integers into it without a new error analysis is unsafe.
