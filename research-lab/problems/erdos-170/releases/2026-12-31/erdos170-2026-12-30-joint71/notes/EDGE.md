# What the two exclusions leave out

The [example check](../checks/X.js) and its [receipt](../logs/X.log) establish the following separation with outward bounds. All bands here are **uniform** and the rows refer to the original probability. This is a counterexample to replacing all 27 all-ones equations by the first 17 in a proposed coverage argument. It fails the 18th. It supplies neither a witness to the complete finite system nor a physical ruler.

## The test law X

| Center | Half-width | Mass |
|---:|---:|---:|
| .075 | \(10^{-8}\) | .34252 |
| .113 | \(10^{-8}\) | .5524799 |
| .0001 | \(10^{-10}\) | .0000001 |
| star | | .105 |

The prescribed mark mean is \(\phi=\sqrt{\delta s/R}(190951+243000i)/309049\). The direction is an exact unit vector. The mean is for the supported version of the finite tests.

* The lag mass outside \([.0698,.1121]\) is .55248. The .113 band alone gives \(\int W>.01\) for the [distance test](PENALTY.md).
* At the **center of outer window 24**, the real part of \(G_X\) exceeds that of every hull seed by more than .00512625 even after allowing \(2\cdot10^{-9}\) for spreading. Convexity proves that the entire .00016 neighborhood in [the second result](HULL.md) misses X.
* The two means lie in \((.53148101,.53148144)\) and \((.05420338,.05420379)\). The cost \(\int_{t\ne *}\delta/d(t)\,d\nu\) is below .02312. The three averaged lower, restricted and upper scores exceed .00001754, .00003486 and .00009279, respectively.
* For the direct charge in [the previous definition](../inputs/SCOPE.md), \(E+20F>.25507397\). For the actual finite signed row, [an independent restriction of the price polynomial](../checks/charge.cjs) gives
\[
 35.96656020<J(Q\nu_X)<35.96686240.
\]
The two quantities have very different magnitudes. Both pass the strict threshold .015.

## Why the side tests hold

Put \(h=167/24000\). The bands stay strictly within cells 10, 16 and 0. On the main bands \(d>.048\) by evaluation at the center and \(|d'|\le5\), and \(d\ge9t^2\) on the short one. For a band of mass \(p\) and upper endpoint \(u\), use \(2\delta p/(\theta u)^2\) for a lower bound on its excess. The .075 band is below \(11h\), above both omitted bands, and contributes to both \(E\) and \(F\). For the moment bounds use the center value, the uniform second-moment error \(\sup|h_\omega''|w^2/6\) for half-width \(w\), and \(2\cdot10^{-7}\) for the short band. The code even allows \(w=10^{-6}\) in this particular estimate. An upper bound on the second derivative is
\[
 (\theta/\omega)^2(21\omega^2+2\omega\cdot5\cdot21^2+2\cdot21\cdot21^2+4\cdot25\cdot21^3)
\]
by the quotient rule.

For real \(|z|\le6\), \(G_X(z)\ge B(z)-Kz^2\) where
\[
 K={.002\cdot.918\over\theta^2(1-(.114\theta)^2/12)}.
\]
Use the quartic bound on \(d\). Up to 3 the sinc is nonnegative. Between 3 and 6 the comparison function has second derivative bounded by \(2/3+2K<1\), using \(\mathrm{sinc}(z)=\int_0^1\cos(zu)\,du\). Linear interpolation with mesh .01 costs at most \(1/80000\) and leaves more than .0000344. Beyond 6 use \(R-2-1/3-2\int\delta/d\,d\nu>.005\). Evenness covers negative frequencies.

For each archived averaged test the [replay](../checks/replay.cjs) checks target, case and word and reads the original charge digits as an integer. It evaluates the [specified score](../inputs/SCOPE.md) at \(\phi\), taking the **minimum** over all 17 possible group labels of each occupied cell before multiplying by its mass. The same nonnegative weights apply throughout. The star is charged separately. These are evaluations of the three saved expressions. Their derivation from the earlier sign trees and applicability to a physical law are distinct questions.

## Direct evaluation of the finite row

Use the [canonical map](../inputs/MAP.md) and [archived prices](../inputs/TWO-GAPS-ROW.json). For cell \(j\), \(t=h(j+u)\), write \(P_i(u)=\binom{16}{i}u^i(1-u)^{16-i}\). The degree 16 Taylor polynomial of \(d\) at \(jh\), in these coordinates, has Bernstein coefficients \(D^0_{ji}\). The canonical weights integrate \(P_iD_{ji}/d\) against the lag law, where only the last denominator changes, adding the exact remainder divided by \(u^{16}\) for \(u>0\). These weights sum to the mass of the cell. On cells 10 and 16 all the coefficients remain positive since \(9(jh)^2>(\theta h)/(1-\theta h)\), which bounds the variation including the last remainder. All of cell 10 has price 105 and cell 16 has price zero, so together they supply 35.9646.

In cell 0 compute \(D^0_{0i}\) exactly by summing the even powers \(k=2,4,\ldots\le i\) with alternating signs and factors \((\theta h)^k\binom ik(16-k)!/16!\). The first two vanish. Form the degree 16 numerator with coefficients equal to these numbers times the **saved** signed prices. Restrict it to the short band's exact normalized interval \([l,u]\). Its new coefficient \(k\) is obtained by 16 de Casteljau steps, \(k\) at \(u\) and the others at \(l\). This follows by multilinearity and symmetry of the polynomial in 16 separate arguments whose diagonal is the Bernstein representation. An integer common denominator avoids cancellation error. Every restricted coefficient exceeds .00198. The last price is positive, and the omitted cosine remainder for \(d\) lies between 0 and \((\theta t)^{18}/18!\). Including this price times the remainder gives an upper bound .00202. The short mass divided by \(d\) is between .99 and 1.12 throughout its band. Adding the resulting interval to the main charge gives the [stated bounds](../logs/charge.log). This calculation does not use the earlier majorant to infer the finite charge.

## Actual zeros and one common positive mark law

Use \(F\) from replacing the three uniform bands by their centers. On the main bands, \(\cosh(4.52\cdot .114)<2\), \(|d''|\le21\), \(1/d<21\). The quotient rule gives
\[
 |\partial_t^2 V| \le .002\left(2\cdot180^2\cdot21+
 (4\cdot180\cdot5+3\cdot21)\cdot21^2+6\cdot25\cdot21^3\right)<9000.
\]
On the short band the integrated cosine estimates from [the common proof](CORE.md) give \(|\partial_t V|\le32/t\). Uniform symmetry on the first two bands and the mass of the third give
\[
 |G_X-F|\le9000\cdot10^{-16}/6+32\cdot10^{-17}/.00009999<4\cdot10^{-12}.
\]
The lag correction in \(F''\) is below .0011 by \(.002\cdot2\cdot.114^2/.048+10^{-7}\cdot.002\cdot2/9\), so \(|F''|<.6\) on both window lists. The [rational centers](../inputs/X.json) \(b_j\) use scale \(10^{-12}\). For each original and pilot disk \((w,r)\), check
\[
 (|F'(b_j)|-.6r)(r-|b_j-w|)>|F(b_j)|+4\cdot10^{-12}.
\]
Taylor's inequality uses \(|z-b_j|\le2r\) there. This is a strict Rouché comparison to \(F'(b_j)(z-b_j)\). With \(a=2\cdot10^{-11}\), the disk centered at \(b_j\) fits both, and the analogous check is \(a|F'(b_j)|>|F(b_j)|+4\cdot10^{-12}+.3a^2\). It follows that both windows select the same unique simple zero, with \(|\xi_j-b_j|<a\), for every index.

For the first 17 equations define a real column at a mark \(x\) by stacking mass one, the real and imaginary parts of \(e^{i\theta x}\), and the two parts of each \(e^{i\xi_j(1-x)}\). Use the 37 indices in primal, a subset of the 331 marks \(k/330\) plus index 331 representing the uniform mixture of all those marks. Let \(A\) be this square matrix, \(N\) the same at the rational frequencies, and \(b\) the target of mass one, prescribed complex mean and remaining zeros. Interval elimination at \(10^{-64}\) proves the pivots are invertible and encloses \(U=N^{-1}\). Entry errors in row \(i\) are bounded by \(d_i=0\) for the first three rows and \(a/(2\gamma_j)\) for each pair from window \(j\), with \(\gamma_j=\Im w_j-r_j\). Indeed \(y e^{-\gamma_j y}\le1/(e\gamma_j)\).

The map \(v\mapsto U(b+(N-A)v)\) preserves the sum one and maps the probability simplex to itself. Every coordinate of \(Ub-|U|d\) exceeds .00003177. Its Lipschitz bound in sum norm is \(\sum_i(|U|d)_i<.000002\). Thus a fixed point exists, is strictly positive and solves \(Av=b\). This proves existence at the true zeros without presenting approximate weights as exact solutions.

For the first 18 equations the coefficients dual10 scaled by \(10^{-10}\) give a separator as in the common proof. The [check](../checks/X.js) takes 8,192 equal intervals in \(y\), starts the real-frequency factor at \(e^{i\theta}\), and advances each phase by a fixed bounded complex step. Midpoint step error is below \(2\cdot10^{-19}\). Since the true step has norm at most one, induction gives absolute error below \(10^{-14}\) over all steps, using computed magnitude below 2. The total coefficient norm is below 300. The comparison subtracts \(3\cdot10^{-12}\) for rounding and the curvature sum divided by \(8\cdot8192^2\) for interpolation. After the real-frequency cap and actual root displacement it still leaves a strict separation above .00140906. Thus no common mark probability works for the first 18 even allowing the whole mean disk.

## Independent check of the older residual criterion

[The earlier fixed-center criterion](../inputs/WEIGHTED.md) requires the maximum residual to exceed .00185 **or** its weighted sum to exceed .0512. [This separate implementation](../checks/independent.py) checks *lower* bounds at B's fixed centers. It uses rational arithmetic and direct unreduced degree 760 sine and cosine series. It imports no proposal or JavaScript arithmetic. The floor at each complex recurrence costs at most \(2\cdot10^{-150}\) in norm. Each rounding error propagates into the sum by a factor at most \(e^{180}<3^{180}\), from the factorial denominators. The checked bound \(2\cdot761\cdot3^{180}/10^{150}<10^{-55}\) handles all such errors, and \(3^{180}180^{761}/761!<10^{-55}\) handles the tail. Thus \(10^{-50}\) suffices per output. For these points \(|z|>10\), each computed lag denominator exceeds \(10^{-8}\), the true one exceeds \(10^{-8}/2\), and the lag cosine has computed component sum below 10. Propagating through the quotients with total lag mass at most one costs much less than the reserved \(10^{-20}\). Square roots are rounded down. X also pays its spreading error.

| Law | Lower bound on maximum | Lower bound on weighted sum |
|---|---:|---:|
| .325 at .078, .541 at .102, remainder at star | .02000554 | 1.0221431 |
| X | .01384755 | .4281118 |

[Receipt](../logs/independent.log). Both satisfy both alternatives. Every enclosure containing either law must fail to exclude that law by the older cutoff rule alone, however fine the subdivision. This is an obstruction to **that proof strategy**. The midpoint is excluded by the new joint proof, and X by the first 18 test. No universal maximum feasible prefix is inferred.
