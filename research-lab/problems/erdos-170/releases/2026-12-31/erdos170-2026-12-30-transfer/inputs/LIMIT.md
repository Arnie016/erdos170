# A countermodel to the averaged tests

Private · case 71. This is a limitation of the reduced constraints. No physical factorization, root locations or sign choices are asserted.

For **every** \(s\in[0.082720,0.185808]\) there is a common vector and a common complex number satisfying the following conditions together.

* The vector comes from a genuine lag probability by the canonical map. Its two true moments are strictly inside the case 71 box.
* The lag probability evades both quantitative triangle tests here. It also has no positive atoms.
* A folded nonnegative excess can be assigned total mass \(R-2\). The transform normalization at 0 and at \(\pm\theta\) holds in the supported version with \(\tau=1\). The common number is a Fourier mean of some probability on \([0,1]\) and saturates the exact supported norm.
* All three **averaged** residual requirements (1) in [the moment note](MOMENTS.md) hold simultaneously, including the earlier preliminary lower receipt. This is stronger than satisfying the two-moment slack test separately.

## Construction

Use the spread family in [the case study](CASE71.md), with interpolation parameter \((s-0.082)/0.104\). Its nonstar law lies inside cells 11 and 14. These generate labels only in groups 3, 4 and 5. On those two narrow intervals \(d>1/20\), so assigning \(H(dt)=\delta\,\nu(dt)/d(t)\) on positive lags takes mass at most \(20\delta< R-2\). Put the rest at zero. The star does not enter \(H\). The resulting transform at \(\theta\) is \(\delta s\).

Choose \(\phi=\sqrt{\delta s/R}\,\zeta\) using either applicable row.

| Star interval | Unit complex number \(\zeta\) |
|---|---|
| \([0.082720,0.18]\) | \((82502511+83660000i)/117497489\) |
| \([0.10,0.185808]\) | \((190951+243000i)/309049\) |

Both have positive coordinates. The phase \(\alpha\in(0,\pi/2)\) of \(\zeta\) is attained at \(\alpha/\theta\in[0,1]\). Put probability \(|\phi|\) there and split the rest equally between 0 and \(\pi/\theta\). This gives the specified \(\phi\). **This witness for the mean does not produce the specified excess.** Its pair law is atomic and cannot dominate Lebesgue measure. Another factorization is precisely what the reduced test does not establish.

For each receipt set \(A=\Re(\zeta T_g)>0,\ C=\Re(\zeta T_*)>0\). In group \(g\) the left side of (1) after pairing with the star, including its affine allowance, is
\[
 \sqrt{\delta/R}\sqrt{s}\,[A+(C-A)s]
 -\frac{\widehat D}{2}\left(\frac{(1-s)|T_g|^2+s|T_*|^2}{z}+zs\right)
 +\mathcal L(s).
\]
The full residual is its average over nonstar groups. For both phase rows, each receipt and all three groups, the [exact checker](../checks/diffuse71.py) verifies \(3s(C-A)-A<0\) at both ends and strictly positive residual larger than \(10^{-10}\) at both ends, using a lower rational square root at scale \(10^{22}\). The smallest tested lower bound is about \(7.89\cdot10^{-10}\) on the restricted receipt, group 4. [Replay log](../logs/diffuse71.log)

The nonlinear term is concave, as its second derivative apart from the positive constant is \((3s(C-A)-A)/(4s^{3/2})\). There is also a purely algebraic argument, [checked in Lean](../lean/Diffuse.lean). For \(z^2=(1-t)u^2+tv^2,\ 0\le u\le v,\ z\ge0,\ 0\le t\le1\), the excess of \(z(A+Bz^2)\) over its chord in \(z^2\) is
\[
 (z-(1-t)u-tv)\,[A-B(uv+z(u+v))].
\]
Both factors are nonnegative for \(A\ge0,\ 3v^2 B\le A\). Here \(u,v,z\) denote square roots of star probabilities, \(B=C-A\). The price scale denoted by \(z\) in (1) is independent of those variables. Thus one phase works for the entire subinterval and all receipts. The two subintervals overlap, proving the assertion.

## What this rules out

Any proof using only the enumerated conditions cannot remove this central segment. The countermodel leaves untested the complex factorization at other frequencies, compatibility with the specified window roots, the individual mark equations and the full sign assignment. A useful next test is to reinstate a shared complex root equation at a specific window for the same spread family and keep quantitative control of the phase. Failure of this one construction would not exclude all measures in the box.
