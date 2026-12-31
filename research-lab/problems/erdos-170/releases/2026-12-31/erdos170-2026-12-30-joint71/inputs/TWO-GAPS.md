# Two separated short bands defeat every single-gap test of one form

Private · 30 December 2026 · strongest family comparison in this run

**Scope.** This is a separation between two explicit tests. It concerns a family of proposed lag laws for case 71, not all candidate laws. All claims about physical measures use the hypotheses in [the short-lag note](SHORT-LAGS.md), with \(s\le.186\). The signed coefficients below require exact arithmetic.

## A counterexample to sufficiency of the first family of tests

Use the [case 71 interpolation](WINDOWS.md) at any \(s\) in the two phase intervals. Keep the main bands, star and phases fixed. Put the transferred \(10^{-7}\) of probability into **two** short bands, each uniform on its interval.

| Center | Relative half-width | Probability | Lower bound for folded excess | Upper bound |
|---|---:|---:|---:|---:|
| .00002 | .001 | \(10^{-8}\) | .004 | .006 |
| .00010 | .001 | \(9\cdot10^{-8}\) | .001 | .0021 |

On a band \([l,u]\) of probability \(p\), the excess lies between \(.00198\cdot 2p/(\theta u)^2\) and \(.002 p/(9l^2)\). The two exact upper bounds sum to less than .008. Only these bands enter \(E=H([10^{-9},c))\). Both are in cell 0. As before all three averaged tests, both means, the 27 pairs of disks, the three common bit-1 equations and positivity for all real frequencies hold. Indeed the substitution preserves the total group-0 weight. The bounds on \(V,V_z,h_\omega\) used there are uniform throughout the first cell. The positive-lag excess costs less than \(.04+.008\), so the real-axis tail still exceeds .005, and the proposed atom at zero still exceeds \(.62^2\). The previous no-factor argument applies.

For any one interval \([b/2,3b/2]\), \(b>0\), at least one whole short band is disjoint from it. The lower endpoint of the upper band exceeds three times the upper endpoint of the lower band. Write \(F_b\) for the excess in the annulus outside that one interval. Then \(F_b>.001\) and
\[
 E+20F_b>.020>.015 .
\]
This passes **every** test of the form \(E+20F_b>.015\), including the pointwise finite majorants of that form. This statement concerns precisely this ratio, weight and threshold. It does not say one can use the same kernel proof for every \(b\). Both simpler annulus bounds and the short-probability bound are satisfied too.

## A two-gap test and its proof

Write \(f=.00002,\ r=10^{-9}\), and
\[
 U=[f/2,3f/2]\cup[9f/2,11f/2],\qquad
 F_U=H([r,c)\setminus U).
\]
The new necessary condition is
\[
             E+20F_U>.015. \tag{1}
\]
Use [the separated-interval proof](COMB.md) with 1,890 intervals of width \(f/2\), center spacing \(2f\). Total length .0189 is unchanged. Their span .07557 is below \(c\), and the cosine multiplier still exceeds .995 by the same variance calculation. The overlap of two intervals is supported within \(f/2\) of a multiple of \(2f\) and vanishes at the endpoints. Thus the smoothing autocorrelation vanishes on **both** components of \(U\). In particular the squared norm of the smoothed remainder is bounded by \(1+(.00016+F_U)/.0189\). All inequalities in section 2 of that proof now apply verbatim with \(F_U\). This proves (1). The proposed law has \(F_U=0\) and \(E<.008\). Excluding a given vector even when it might admit other lag representatives needs one more step.

## Finite transfer using degree 16, with signed coefficients

Let \(x=t/f,\ C=400400000,\ B=38/5,\ R_0(x)=(1-x)^6(1-x/5)^8\). Define
\[
 P_{\rm out}(t)=Cx^2R_0(x),\qquad
 P_{\rm all}(t)=1+R_0(x)(Cx^2-Bx-1).
\]
Both first-order jets vanish at zero since \(R_0(0)=1,\ R_0'(0)=-B\). For \(0\le x\le a=r/f=1/20000\), \(R_0(x)\le e^{-Bx}\le1/(1+Bx)\), giving \(P_{\rm all}\ge0\). The bracket is positive and increasing from \(a\) onwards. Thus \(P_{\rm all}\ge1\) in the annulus of cell zero.

For \(P_{\rm out}\), its logarithm is concave on each of \([a,1/2]\) and \([3/2,9/2]\) since it is a sum of positive multiples of logarithms of positive affine functions there. Its minimum on each interval is at an endpoint. Beyond \(11/2\) the positive factors are increasing. The five endpoint values exceed one, verified by exact arithmetic. Everywhere else \(P_{\rm out}\ge0\).

Use the rational \(J_P\) from [the finite transfer](ANNULUS.md), with its one-sided decrease of the last denominator. Since both polynomials are positive at \(h\), we have
\[
          J_{P_{\rm all}}(q)+20J_{P_{\rm out}}(q)>.015
          \quad\text{for every physical canonical vector under the hypotheses.} \tag{2}
\]
On the first short band \(P_{\rm out}\le C(1.001)^2(.001)^6\), and on the second it is at most \(C(5.005)^2(4.005)^6(.001)^8\). Both are below \(10^{-9}\). Also \(P_{\rm all}\le1+P_{\rm out}\). For \(X=h/f\) the directed correction to each numerator is at most
\(6000\cdot 10^{-40}(1+CX^{16})(5.005/X)^{16}<10^{-16}\).
The sum of the two exact upper bounds \(.002 p/(9l^2)\), multiplied by \(1+21(10^{-9}+10^{-16})\), is still below .008. This is an upper bound on the left side of (2) for the proposed common vector. The strict functional gap exceeds .007. This excludes all physical representatives of that particular vector for each \(s\) in the interpolation interval, even if the representing lag law has a different support.

[Exact calculations](../checks/twogaps.js) · [log](../logs/twogaps.log). The arithmetic implementation shares fraction helpers and the projection convention with the earlier checks. The fact that both rows have degree at most 16 allows direct reproduction from 17 exact evaluations or by coefficient expansion. The code checks the expansion at those 17 points. The largest absolute row price **before** the common factor and the combination is about \(8.52\cdot10^{46}\). A rounded LP using these prices without certified errors has no evidential force. No numerical branch closure is asserted.

## What remains

A single window of omitted lags can miss the correlation between distances near the first and fifth odd multiples of the support spacing divided by two. The second test uses both gaps of the same smoothing autocorrelation. This is a concrete benefit of the arithmetic progression of support centers. The next obstruction is whether the actual receipt constraints force a sufficient portion of all compatible short-distance excess into such gaps. The examples above were constructed to test implications and cannot establish that universal statement.
