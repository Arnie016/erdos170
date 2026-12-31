# Enclosing the required zeros

Use the [notation](SCOPE.md) and [examples](EXAMPLES.md) in this directory. All bounds are on **closed** parameter intervals. Strict boundary inequalities allow Rouché's theorem to count zeros with multiplicity. This argument and the error estimates are written mathematics supported by rational enclosures.

## Arithmetic convention

[The main arithmetic](../checks/arithmetic.js) encloses each real number by two integers in units of \(10^{-32}\). Multiplication minimizes and maximizes all four corner products, division requires a strictly positive denominator after any sign correction, integer rounding is outwards even for negative dividends, and square root is checked by adjacent integer squares. For \(e^{iz}\) check \(|z|<256\), evaluate the degree 32 exponential at \(iz/256\) by interval Horner arithmetic, add one unit each way in both components for a tail bounded by \(3/33!<10^{-32}\), then square eight times. [The high precision version](../checks/arithmetic64.js) uses degree 64 and \(3/65!<10^{-64}\). All reported strict tests compare disjoint enclosures. Decimal displays in logs may truncate, so use the integer tests for acceptance. Numerical searches supplied proposals only.

## Bounds common to every probability

In a window with center \(w\) and radius \(r\), put \(Y=\Im w+r,\ Z=|w|-r\). The inner disks lie strictly inside their respective outer disks and the latter have disjoint real projections. The bounds \(|z|<180,\ Y<4.52,\ Z>10\) hold on the outer windows. Direct differentiation gives
\[
 |B''(z)|\le C(w,r)=2\cosh(Y)(1+2/Z+2/Z^2)/Z<.53 .
\]
For the three lag ranges split at .16 and .4, the bounds on \(d\) are \(9t^2,\ .24,\ 1.2\) from below. Use \(1-\cos u\ge u^2/2-u^4/24\) first, then the smaller endpoint value. For each later interval \([l,u]\), \(\theta(l+u)<6.28\) makes the left endpoint the smaller. The respective bounds on \(\cosh(Yt)\) are 1.3, 4 and 47. Absolute values of complex sine and cosine are bounded by this hyperbolic cosine. Integrate the cosine once and twice on the segment from zero to obtain
\[
 |\sin(zt)|\le |zt|\cosh(Yt),\qquad |1-\cos(zt)|\le |zt|^2\cosh(Yt)/2.
\]
Using these near zero, and the direct bounds on the two other ranges, gives \(|V|\le5,\ |V_z|<.08\) for all lags since \(.00198<\delta<.002\). The removable lag singularity also allows differentiation under the probability integral on compact sets.

On the straight segment between two points of one outer disk, subtract the constant derivative \(B'(w)\) before estimating the remainder. Thus
\[
 |G(z)-G(z')|\ge(|B'(w)|-rC(w,r)-.08)|z-z'|
 >.06885564 |z-z'| \quad (z\ne z').
\]
This gives uniqueness whenever existence has been supplied. [Computation](../checks/projection.js) · [bounds](../logs/projection.log). It does not give a zero for an arbitrary law.

## Family A

Write \(F_t=B-w_t V(\,\cdot\,,.078)-v_t V(\,\cdot\,,.102)\) for the two-atom baseline using the weights in [the example table](EXAMPLES.md). Both main bands have \(d>.05\). On them \(|V_z|<.0088,\ |V_{zz}|<.001\) by \(\cosh(.55)<2\). With subscript \(u\) denoting lag, \(|d'|<5,\ |d''|<21\) give
\[
 |V_{uu}|\le.002\left(\frac{2\cdot180^2}{d}+
 \frac{4\cdot180\cdot5+3\cdot21}{d^2}+\frac{6\cdot25}{d^3}\right)<7923.
\]
The zero first centered moment on each main band makes the spreading error at most \(7923\cdot10^{-10}/2\). The loss from reallocating mass into cell 0 is at most \(10^{-7}(7.2+.12)\) by the twice-integrated bound with \(\cosh(Yh)<2\) there. Together \(|G-F_t|<1.2\cdot10^{-6}=E\). The curvature of \(F_t\) is at most .6.

For each of the 54 disk boundaries, compare to the linear function \(B'(w)(z-w)\). By affine dependence on \(t\), it suffices that
\[
 \max(|F_0(w)|,|F_1(w)|)+E+.009r+C(w,r)r^2/2 < |B'(w)|r.
\]
The [window tests](../checks/windows.js) give [slack above .00020983](../logs/windows.log). Each pair of nested disks therefore selects the same unique simple zero.

For a tighter enclosure take the nine sets of rational centers \(z_{ij}\) in witness.json divided by \(10^{12}\), at \(t=i/8\). All 243 have residual below \(10^{-10}\) for \(F_t\), derivative modulus above .38 and clearance above .00060698 in the corresponding inner disk. Adjacent centers differ by less than \(D=.0045\). Interpolate the centers by a line \(z(\lambda)\), \(t=(i+\lambda)/8\), \(0\le\lambda\le1\). Each first derivative of \(F\) changes under this parameter step at fixed \(z\) by at most \(.524\cdot.009/8<.0006\). Twice differentiating \(F_t(z(\lambda))\) gives the chord error bound \((.6D^2+2\cdot.0006D)/8\) by integration of the second derivative. Its derivative in **z** has modulus at least \(.38-.6D-.0006\). At radius \(a=10^{-5}\) the linear comparison holds since
\[
 10^{-10}+E+(.6D^2+2\cdot.0006D)/8+.3a^2
 < a(.38-.6D-.0006).
\]
At a node omit the interpolation error and slope loss. This permits \(a=4\cdot10^{-6}\) at A0. Convexity of an inner disk with the clearance subtracted ensures all these circles lie inside it. With an **additional** transform error \(6\cdot10^{-6}\), the same argument works at \(a=3\cdot10^{-5}\) across A. [Enlarged calculation](../logs/near-windows.log).

## Example B

Use \(F_B\) equal to the transform for three atoms at the centers of B with their stated masses. On main bands \(d>.048,\ 1/d<21\), so the same second derivative estimate in lag is below 9000. Uniform spreading costs at most \(9000\cdot10^{-12}/6\). On the short band the once and twice integrated bounds above with \(\cosh(Yt)<2,\ d\ge9t^2,\ |d'|\le21t\) give \(|V_t|\le32/t\). The additional error is at most \(32\cdot10^{-15}/.00009999\), giving total \(E_B=2\cdot10^{-9}\) as a strict upper bound. The curvature of \(F_B\) is bounded by \(C+.0011<.6\), using \(.002\cdot2\cdot.111^2/.048\) on main bands and \(10^{-7}\cdot.002\cdot2/9\) for the small atom.

Let \(b_j\) be the centers in second.json divided by \(10^{12}\). For a disk \((w,r)\) the successful linear comparison is with \(F_B'(b_j)(z-b_j)\). Here \(|z-b_j|\le2r\), so on the boundary it suffices to check
\[
 (|F_B'(b_j)|-.6r)(r-|b_j-w|)>|F_B(b_j)|+E_B.
\]
A first estimate based at the original window center was inconclusive at index 26. Recentring proves the comparison on both window lists with slack above .000624. At radius \(a=10^{-8}\) about \(b_j\) we instead check \(a|F_B'(b_j)|>|F_B(b_j)|+E_B+.3a^2\). The corresponding zero lies strictly inside. With an additional \(6\cdot10^{-6}\) change the proof works with \(a=3\cdot10^{-5}\). [B calculations](../checks/windowB.js) · [tight bounds](../logs/feasibleB.log) · [enlarged bounds](../logs/near-B.log).
