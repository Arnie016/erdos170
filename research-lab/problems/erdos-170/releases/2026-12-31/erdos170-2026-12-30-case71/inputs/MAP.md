# What survives the move to control weights

Private working proof · 30 December 2026 · local case studies only

## Three different laws

The triangle argument is about independent points on an interval. A probability on the lag interval may satisfy several Fourier conditions without coming from such points. A finite vector may pass the column tests without coming from any lag law. Keeping these three levels distinct resolves the question.

Use \(R=6091/2500,\ \theta=2239/500,\ L=501/500,\ h=L/144,\ d(t)=1-\cos(\theta t)\) and \(\delta=R-2+2\sin(\theta)/\theta\). Here \(0.00198<\delta<0.002\). This is the private trial mass. The constants in the original paper at a different mass must be recomputed.

1. **Physical hypothesis.** For a probability \(p_0\) supported in an interval of diameter at most \(L\) and independent \(X,Y\sim p_0\), assume
   \[
   K=R\,\mathrm{Law}(|X-Y|)=2{\bf1}_{[0,1]}dt+H,\qquad H\ge0 .
   \]
   The measure \(H\) here is the folded excess, including any atom at zero. On \(0<t\le L\) use \(\nu=dH/\delta\), meaning \(\nu(dt)=d(t)H(dt)/\delta\), and assign the unused probability \(s\) to a separate star. Indeed \(\int d\,dK=R(1-|\widehat p_0(\theta)|^2)\) and the baseline contributes \(2-2\sin(\theta)/\theta\). Thus \(s=R|\widehat p_0(\theta)|^2/\delta\). In the supported case use the scaled mark law. For a slotted ruler with \(N\ge501\) and the trial mass inequality, use the **smoothed** law for this calculation. Convolution by the uniform cell of width \(1/N\) gives the tent density in the source, with support diameter \(1+1/N\le L\) and density at least one before folding on \([-1,1]\). The original, unsmoothed mark mean is used for the window tests. Their difference at \(\theta\) is the smoothing factor. An arbitrary analytic multiplier satisfying just the complex zero conditions supplies no such probability representation.
2. **Lag relaxation.** A probability \(\nu\) on \((0,L]\sqcup\{*\}\) is meaningful without the first hypothesis. The two means of \(h_\omega=(\theta/\omega)^2(1-\cos(\omega t))/d(t)\), \(\omega=25,57\), with zero star entries, select a box. The physical implication is one way.
3. **Control relaxation.** The proof can always use the particular vector \(Q\nu\) constructed below. Arbitrary feasible column weights need not be of this form. In particular, attaching the printed location of a control to a point mass can create spurious distances.

Source used here is the local text of [Adrián Castro Puertas, v2, 17 December 2026](https://hexagonmath.org/2612.03517v2), main.tex lines 69–108, 332–364 and 490–508, SHA256 fa4a7cbc05fce5902d7032c33f921eb03dd07dc8be30de8d244d85a5703a3b65. The supplied source was read locally. This is a continuation of the archived comparison, without a fresh literature ranking.

## A common and measurable choice

Assign positive \(t\) to cell \(j=\min(\lfloor t/h\rfloor,143)\). Set \(u=t/h-j\) and \(P_i=\binom{16}{i}u^i(1-u)^{16-i}\). The fixed Taylor controls of \(d\) are
\[
D^0_{ji}=1-\sum_{k=0}^i\cos(\theta jh+k\pi/2)
       \frac{(\theta h)^k}{k!}\frac{\binom ik}{\binom{16}k}.
\]
Set \(D_{ji}(u)=D^0_{ji}\) except for \(i=16\). There add the actual remainder \(d(t)-\sum P_iD^0_{ji}\) divided by \(u^{16}\) for \(u>0\), and zero at \(u=0\). Its magnitude is at most \((\theta h)^{17}u/17!\). Drop precisely \((0,0),(0,1)\), where both the coefficients and all relevant numerator coefficients vanish. All other denominators are positive by the bounds below. Endpoints stay in their assigned cell, including \(t=L\).

Define the 2,446 nonstar probabilities and the star by
\[
 (Q\nu)_{ji}=\int_{C_j}\frac{P_i D_{ji}(u)}{d(t)}\,d\nu(t),
 \qquad (Q\nu)_*=s .
\]
The integrands are Borel, lie in \([0,1]\), and sum to one at each positive lag. Their cell sums are exactly \(\nu(C_j)\). No lower bound on \(d(t)\) uniform down to zero is needed. For every simultaneous numerator, the same Taylor construction with its allowed remainder gives a pointwise sum using these weights and the numerator-to-denominator ratios. Integrating conditional on a label of positive mass leaves its representative inside the corresponding convex enclosure. Unused labels can have any allowed representative. The star is unchanged. Thus this choice works simultaneously for the moments, displacements and derivatives used by the source. Selection of the coefficients \(T_g\) by **label** in the later joint inequality leaves this choice valid. This is an existence argument for the original physical candidate. A subsequent change in windows or grouping requires checking all dependencies again.

## An exact recovery statement with support hypotheses

For a polynomial \(f=\sum_i c_iP_i\) on one cell assume \(c_{16}=0\) and, on the first cell, \(c_0=c_1=0\). The map gives exactly
\[
 \sum_{i\ {\rm retained}} c_i (Q\nu)_{ji}/D^0_{ji}
   =\int_{C_j} f(u)/d(t)\,d\nu .
\]
If a target lag law has at most seven distinct points with \(u<1\) per cell and at most six on the first, its canonical vector determines it uniquely **among all lag laws**. A possible final point at \(L\) is extra. For each occupied cell let \(A\) contain its target coordinates below one and set \(b(u)=u^2\) in the first cell, one elsewhere. Test
\[
 f=b(u)(1-u)\prod_{a\in A}(u-a)^2.
\]
Its degree is at most 16, with the required zero coefficients. A matching vector forces the integral of this nonnegative function divided by \(d\) to vanish. Only points of \(A\) and possibly \(u=1\) can remain. The latter belongs only to the final cell. For any \(a\in A\) omit its squared factor to read off its mass by a strictly positive multiplier. The cell total recovers any mass at \(L\). Empty cells are handled by their total, the star by its coordinate. This also covers a left endpoint in a noninitial cell. The recovery argument does not need either atomicity of the competitor or a probability factorization.

## Two limits on possible converses

**Literal control positions fail even for an autocorrelation at another mass.** Put \(t_0=10.5h\) and \(\mu=2\delta_0+\tfrac14\delta_{t_0}+f\,dx\) on \([0,1]\). Extend \(f\) by zero. On the closed sup-norm space of bounded Borel functions with \(0\le f\le1/2\) on this interval define
\[
 (Tf)(t)=\tfrac12\left(1-\tfrac14[f(t_0+t)+f(t_0-t)]
                      -\int_\mathbb R f(u)f(u+t)\,du\right).
\]
The image lies between \(1/4\) and \(1/2\). The Lipschitz constant is at most \((1/2+1)/2=3/4\), since the product integral changes by at most the sup difference over length at most one. Borel measurability follows by integration. The fixed point gives positive-lag density one almost everywhere by expansion of \(\mu*\widetilde\mu\). By symmetry, after folding and subtracting the baseline the only positive atom is \(t_0\) of mass one. The other atom is at zero. Normalize by \(R'=|\mu|^2\in[25/4,121/16]\) and use its own \(\delta'\) and star. Thus the physical law has one positive lag, but the canonical vector has all 17 positive controls in cell 10. The nominal positions lie in \([10h,11h]\), with no additive triple even allowing repeats.

Indeed any positive atom in an independent difference law comes from atoms of its factors, by integrating the mass of singletons and using countability. Two distinct positive atomic distances require three or more point atoms. Three ordered atoms force a triple \(a,b,a+b\) of positive distances. The nonatomic baseline and positive \(d\) preserve these atoms. The nominal positions in the example violate that necessary condition. This refutes the general label interpretation. It does not posit a physical example at the trial mass.

**Equal control vectors can hide different triangle supports even in the case 71 box.** Put \(t_k=0.089+k/25000\), \(0\le k\le19\), all strictly inside one noninitial cell. Let \(c_k\) be the coefficients of
\[
 (z-1)^{17}\big(z^2-2\cos(\theta/25000)z+1\big).
\]
Their signs alternate strictly, with negative even coefficients. The signed measure \(\sum c_k d(t_k)\delta_{t_k}\) has total zero, by evaluation at 1 and \(e^{i\theta/25000}\). For \(i<16\) the denominator cancels and the control sum vanishes because each \(P_i\) is polynomial of degree **16**, annihilated by the order-17 difference. The last control then cancels by the cell total. Normalize either sign to mass 0.839, adding the same atom of mass 0.001 at \(2t_0=0.178\) (here \(t_0=0.089\)) and star 0.16. Both give exactly the same vector. The even support contains \(t_0+t_0=2t_0\), the odd support has no additive triple. [Exact checks](../checks/examples71.py) verify the signs, cancellations of powers, triples and moment-box enclosures. Neither example is claimed physical. In particular this invalidates an unrestricted recovery of support geometry. It does not contradict sparse recovery above.

See the [quantitative finite test](FINITE.md) and [case 71](CASE71.md).
