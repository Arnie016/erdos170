# A stronger, distance-sensitive obstruction

The [band argument](BAND.md) has spare room. The same signed vertices, integer certificates and closed slabs yield the following stronger necessary condition under the identical hypotheses.

Let \(I=[.0698,.1121]\), \(W(*)=0\), and use distance in the original lag coordinate. Define
\[
 W(t)=
 \begin{cases}
 3.37 & 0<t<.02,\\
 1.38 & .02\le t<.05,\\
 \min\{.30,38\,\mathrm{dist}(t,I)\} & .05\le t\le .16,\\
 .18 & .16<t\le 1.002 .
 \end{cases}
\]
Then
\[
 \boxed{\int W\,d\nu>55/10^6.}
\]
In particular \(\nu((0,L]\setminus I)>11/674000\). If there is no mass in \((0,.05)\), the lower bound improves to \(11/60000\). This is a necessary condition and supplies no lower bound for \(J\). The value at the star and the absence of any division by the nonstar probability matter here.

## Proof

Let \(\pi\) be nearest-point projection onto \(I\) and fix the star. We prove, on all enlarged disks and for both frequencies,
\[
 |V(z,t)-V(z,\pi t)|\le W(t),\qquad
 |h_\omega(t)-h_\omega(\pi t)|\le 4.5\,W(t).
\]
The [common estimates](CORE.md) give \(|V(z,\pi t)|<.002(1+1.2)/.048<.092\) and \(0\le h_\omega\le1.12\) everywhere. This last bound suffices for the second inequality whenever \(W\ge.30\). For \(t>.16\) the projection is .1121, and both denominators exceed .12. Thus both nonnegative moments are below \(2(\theta/25)^2/.12<.18\cdot4.5\).

For \(t<.02\), the quartic inequality gives \(d\ge10t^2\), and \(\cosh(4.56t)<1.01\). Apply the twice-integrated cosine bound to obtain \(|V|\le.002\cdot180^2\cdot1.01/20\). On \([.02,.05)\) and \([.05,.16]\) the bound is \(.002\cdot2.3/(9l^2)\), where \(l=.02\) or \(l=.05\). Above .16 use \(.002\cdot5/.24\) up to .4 and \(.002\cdot50/1.2\) thereafter. Adding .092 fits each constant in the definition.

For \(t\in[.05,.16]\), the whole segment to \(\pi t\) stays in that interval. Since \(|d'|\le21t\), we have \(d\ge d_*=9(.05)^2\) and \(|d'|/d^2\le C_*=21/(81(.05)^3)\). Differentiating in lag gives
\[
 |\partial_t V|\le .002(234/d_*+2.3 C_*)<38,\qquad
 |h_\omega'|\le(\theta/\omega)^2(\omega/d_*+2C_*)<4.5\cdot38.
\]
Integrate on the segment to obtain both distance bounds, including zero on \(I\).

If the displayed integral were at most \(55/10^6\), project the law by \(\pi\) in place of the coarse move in the band proof. The weighted bounds apply simultaneously to the same projected law for every frequency. After the additional interpolation errors, each moment changes by at most
\(4.5\cdot55/10^6+10^{-6}=.0002485\).
The upper faces have .000250 padding and the lower faces have .000375. Both allow this change. Including nominal residuals, the transform cost is at most \(55/10^6+4/10^6+10^{-9}<.00006\). The rest of the band proof is unchanged and gives a contradiction. For the probability consequences, use \(W=0\) on \(I\) and at the star and the global caps 3.37 or .30 on the indicated sets.

[Checked constants](../checks/penalty.js) · [receipt](../logs/penalty.log). The calculus, integration and substitution into the band proof are written arguments. This refinement adds no new hypothesis on the actual support.
