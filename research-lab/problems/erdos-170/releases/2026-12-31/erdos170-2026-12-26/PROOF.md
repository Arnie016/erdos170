# Why the constraints work

The target is \(R=6091/2500=2.4364\) in **squared** units. The tests below rule out possible parts of a counterexample at this value. A global improvement would require exhausting the whole cover.

## 1. The map and the bits

For a restricted ruler, \(F(N)\) is the least number of marks in \(\{0,\ldots,N\}\) measuring every integer distance through \(N\). Write \(c=\lim F(N)/\sqrt N\). The project uses the [Castro Puertas v2 comparison](https://hexagonmath.org/2612.03517v2), with the [forward transfer](https://airr.science/papers/ARR-2026-3Y19VD63TP8SHBP5/) for its upper endpoint. This run has no new upper construction.

Use the normalization and window estimates of v2 at the trial mass. Suppose a candidate has normalized mark probability \(p\) on \([0,1]\) and \(\phi(z)=\int e^{izx}\,dp(x)\). Put
\[
M=R-2,\quad L=1.002,\quad \theta=4.478,\quad
d_w(t)=1-\cos(wt),\quad \delta=M+2\sin(\theta)/\theta.
\]
For the continuous problem, scale up the mass if needed and take \(H=Rp*\widetilde p-\mathbf{1}_{[-1,1]}dt\). For finite spans \(N\ge501\), use the triangular smoothing in v2. In both cases the excess \(H\) is even and nonnegative on \([-L,L]\), has mass \(M\), and
\[
G(z)=R\tau(z)^2\phi(z)\phi(-z)=2\sin(z)/z+\int\cos(zt)\,dH(t).
\]
The useful extra property here is **real-axis positivity at every tested frequency**. The two applications use \(\tau=1\) or \(\tau(z)=\operatorname{sinc}(z/(2N))\). Both are real on the real line, so \(G(w)\ge0\) for real \(w\). This explicitly restricts the argument to those applications. Assuming a function real only at \(\theta\) would be insufficient by itself for this step.

Let \(\nu\) have lag part given by folding \(d_\theta H/\delta\) onto the positive half-line, and a separate atom of mass \(\sigma=G(\theta)/\delta\) at \(\star\). It is a probability since \(\int d_\theta\,dH+G(\theta)=\delta\). Define
\[
h_j(t)=(\theta/j)^2 d_j(t)/d_\theta(t),\qquad h_j(\star)=0,\qquad
\xi_j=E_\nu h_j,\qquad j=25,57 .
\]
The range lemma in v2 puts both coordinates in \([0,1]\). The paper's 182 rectangles have small padding outside that square. The display clips axes and area fractions to the physical square. Raw boxes are in the CSV.

In each zero window, a bit records which of \(\phi(z),\phi(-z)\) vanishes. Reflection swaps all bits and leaves the lag law unchanged. Therefore it suffices to check the \(2^{d-1}\) words of length \(d\) beginning with 1. A prefix of length \(n\) covers \(2^{d-n}\) completions. The code checks that their binary intervals exactly partition the required half. The all-ones word has constant orientation across windows. Its survival as an unresolved word supplies no example of a ruler.

## 2. A direct Fourier exclusion independent of the window checker

Let \(P\) be the folded probability \(H/M\), including any mass at zero. Cancellation of \(d_\theta\) gives
\[
\xi_j=E_P f_j(t),\qquad f_j(t)=M(\theta/j)^2 d_j(t)/\delta.
\]
For any real \(a,b\) and nonnegative multipliers \(\lambda_w\),
\[
a\xi_{25}+b\xi_{57}\le
\max_{0\le t\le L}\left\{a f_{25}(t)+b f_{57}(t)
 +\sum_w\lambda_w[M\cos(wt)+2\sin(w)/w]\right\}.
\]
Indeed, the expectation of each bracketed term is \(G(w)\ge0\). Taking an upper bound on the maximum proves a necessary linear inequality. All decimal inputs below are rational.

| Linear form | Nonzero pairs \((w,\lambda_w)\) | Rounded-up bound | Excluded rectangle IDs |
|---|---|---:|---|
| \(\xi_{57}\) | (4.495, 289.8), (105, 0.4555) | 0.750629035749 | 178, 179, 180, 181 |
| \(\xi_{57}-0.88\xi_{25}\) | (4.5, 7.74), (200, 0.0315) | 0.028609337869 | 63, 172, 178 |

For the box test, relax these upper bounds to strict bounds \(0.7507\) and \(0.029\). Rectangle 178 occurs twice, hence six distinct exclusions. For instance, in 63 the second form is at least \(0.249-0.88(0.249)=0.02988\). In 172 it is at least \(0.5-0.88(0.5)=0.06\).

[direct.py](direct.py) uses rational arithmetic and integers, independently of the paper's code. Each sum has the form \(C+\sum c_w\cos(wt)\). On \(N_g=32768\) equal subintervals the distance from its linear interpolant is at most
\[
\frac{L^2}{8N_g^2}\sum_w |c_w|w^2 .
\]
This follows from the second derivative bound and includes points between grid nodes. With \(Q=10^{40}\), the degree-40 exponential Taylor polynomial on \(|x|\le1\) has remainder bounded by \(1/41!<1/Q\). Rounding both components down adds less than \(2/Q\) in norm. Multiplying the rounded step repeatedly, the error in units of \(1/Q\) satisfies \(e_{k+1}\le(1+3/Q)e_k+5\), hence \(e_k\le8k\) on this grid. Repeated squaring for the scalar sine uses \(e\mapsto3e+2\) while \(e<Q\). Coefficient rounding and the lower and upper enclosures of \(\delta\) are charged in the unfavorable direction. Both deliberately stronger thresholds 0.75 and 0.028 fail with the same multipliers. This is a check on the verifier, with no claim that those stronger inequalities are false.

[envelope.py](envelope.py) verifies 48 more support inequalities in [envelope.json](envelope.json) and repeats polygon clipping with rational vertices. The enclosing polygon has area \(0.289310445036906\ldots\) in the unit square. It leaves twenty boxes partly clipped, six empty and 156 geometrically unchanged. **Area is unrelated to the fraction of the proof completed.** For a clipped replay the containing rectangle rounds each retained endpoint outward to a multiple of \(10^{-9}\). The polygon test and the branch test together are required.

## 3. A rank-one restriction that can be checked linearly

A separator must use the same \(p\) for every lag. Under the product \(p\otimes\nu\), the masses on any finite pair of partitions form a nonnegative rank-one matrix. All its two-by-two minors vanish. This is the algebraic connection. A general joint distribution can have the same one-dimensional averages while violating that property.

The identity at \(\theta\) gives
\[
|\phi(\theta)|\le D\sqrt{\sigma},\qquad
D=\frac{\sqrt{\delta/R}}{1-\theta^2/6000000}<0.029.
\]
For every nonnegative lag weight \(g\),
\[
\left|E_{p\otimes\nu}e^{i\theta X}g(T)\right|
\le D\sqrt{\sigma}\,E_\nu g(T)\le0.029\,E_\nu g(T).
\]
Equivalently every occupied group has the same conditional Fourier mean. We only need that the true candidate admits a product representation. No uniqueness or independence of the original physical marks and their pairwise distances is assumed.

[rank.py](rank.py) treats the archived 97-pair mixture as rational decimals, normalizing each lag law and the outer weights. A degree-40 Taylor enclosure gives aggregate modulus about 0.01589, while all eight occupied groups violate the weaker 0.029 test. In \((0.08,0.10]\) the real component is approximately \(-0.67767\), rigorously below \(-0.677\). Thus this particular mixture obstructs a weaker relaxation and cannot serve as a product witness in the stronger one. It is unrelated to the existence of an actual ruler at the target.

### How the grouped certificate works

Use the v2 predictor notation \(X_j,F_j,q_j,m_j,e_j,A_j\), where
\[
E_p X_j=0,\quad |X_j-(F_j+q_jm_j)|\le e_j,\quad
|X_j-F_j|\le A_j=e_j+a_j|q_j|.
\]
Here \(a_j\) bounds the displacement predictor. First pay the ordinary tangent cost \(D|C|(Y+\sigma/Y)/2\) for \(Ce^{i\theta x}\), with \(Y>0\), and \(|c_j|e_j\) for each predicted mode. Group the lag controls with weights \(r_g\ge0,\ \sum r_g=1\). Add to the lower estimate
\[
\sum_g r_g\left[
 \Re\left(B_ge^{i\theta x}+\sum_j U_{gj} F_j(x)\right)
 -P_0|B_g|-\sum_j |U_{gj}| A_j(x)\right],
\qquad P_0\ge D\sqrt{\sigma}.
\]
The \(p\)-average of the added quantity is nonpositive. For each group the first term is bounded by \(P_0|B_g|\), and the remaining terms use \(E_p X_j=0\) and the second error estimate. Thus a uniform positive lower bound after all charges contradicts the proposed law. The \(r_g\) are fixed before integrating in \(x\), so the check is affine in the lag weights at every mark control.

The groups used for certificates are labels on **Bernstein controls**. The v2 denominator conversion uses shared weights \(P_i(t)d_i/\sum_kP_k(t)d_k\) for all numerator functions simultaneously. Averaging those weights gives a common lag vector independent of the mark. Summing it over any fixed sets of columns is valid. No assumption that continuous lag bins coincide with control labels is required. The 97-pair diagnostic used actual lag bins instead.

In rectangle 0 the new term uses only \(B_g\) and \(P_0=0.029\). The leaf of sixteen ones passes at a separator margin \(11980/10^9\). Removing the new coefficients with the rest held fixed fails, as do a corrupted margin and a wrong target. [literal.py](literal.py) rebuilds the lag vectors, then explicitly tests all \(2520\times2447=6,166,440\) integer inequalities, including the star. The comparison uses the same underlying window and interval library and slope proposals. It is a cross-check of the final arithmetic, with no independent verification of the full analytical reduction. A separator margin is internal to its chosen normalization and cannot be added to \(R\).

## 4. Recovering missing windows

The same Fourier positivity gives \(E_\nu U(w,t)\le M+2\sin(w)/w\), with \(U=\delta d_w/d_\theta\) on the lag interval and zero at the star. Also \(E_\nu[\delta/d_\theta]\le M\) when the integrand is zero at the star. The latter may be strict due to mass at zero. A control lower bound on this integrand uses \(\delta/d_i\) with outward rounding, optionally capped from above. The two dropped denominator controls near zero can only reduce this lower estimate since their omitted Bernstein weights are nonnegative. All additional rows therefore have nonpositive mean after subtracting their upper limits.

[window.py](window.py) subtracts nonnegative multiples of these rows before maximizing each projected displacement and derivative. It checks the resulting integer upper bound on every column. Forty rational directions and a \(200/199\) angular correction bound each disk, plus two real strip tests. The trial window still has to pass the paper's radius and curvature conditions. [try_last.py](try_last.py) then tests every prefix with that window.

| Rectangle | Rounded cap with two coordinates | With additional constraints | Result |
|---|---:|---:|---|
| 65 | 0.463341075 | 0.377892915 | Both window checks pass |
| 145 | 0.516807162 | 0.447252491 | Only the strengthened search found a radius |
| 168 | 0.465096392 | 0.356373444 | Both window checks pass |

In all three cases the remaining two words end in 0 and 1 after an all-ones prefix. The pre-screen used a coarser numerical proposal with 2% inflation. This comparison separates the effect of tightening that proposal from the effect of adding rows. A missing numerical radius leaves the test undecided.

## 5. A next inequality to try

For fixed \(s>0\), a single charge for all the real-frequency coefficients is possible.
\[
D\sqrt{\sigma}\left|C+\sum_g r_gB_g\right|
 \le \frac D2\left(s\sum_g r_g|C+B_g|^2+\frac{\sigma}{s}\right).
\]
This follows from convexity of squared modulus followed by the arithmetic-geometric mean inequality. The right side stays affine in the lag weights. For fixed coefficients it accounts for cancellation between \(C\) and \(B_g\). One can retain the old bound whenever it works better. This is a proposed search variant. None of the reported exclusions relies on it.
