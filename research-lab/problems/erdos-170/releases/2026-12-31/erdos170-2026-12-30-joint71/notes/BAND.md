# A necessary amount of mass outside a central lag interval

**Conditional result.** Under the moment, star, root and common mark hypotheses of the [common proof](CORE.md),
\[
 \boxed{\displaystyle \nu\big((0,501/500]\setminus[.0698,.1121]\big)>1/200000.}
\]
This is probability mass of the original lag law. The star does not contribute. The number is not a bound on the excess measure or on the ruler constant. No hypothesis of discrete support is used.

## 1. Move into the interval and keep common interpolation weights

Write \(A=.0698,\ C=.09095,\ D=.1121,\ I=[A,D]\) and \(q=1-s\). If outside mass is at most \(5\cdot10^{-6}\), move it to \(A\), leaving the star alone. Each moment changes by at most \(10^{-5}\) since \(0\le h_\omega\le2\). For \(t\le.16\) this follows from \(\theta^2/18<2\), elsewhere from \(2(\theta/25)^2/.24<2\). The cost to \(G\) on every enlarged disk is at most \(5\cdot10^{-5}\) since \(|V|\le5\).

Partition \(I\) into three closed intervals of width .0141. On each interpolate separately at local parameters \(0,1/6,\ldots,1\), using the same degree six operator on the denominator \(d\) and the three kinds of numerators
\[
 \delta(1-\cos zt),\qquad (\theta/\omega)^2(1-\cos\omega t)
 \quad(\omega=25,57).
\]
There are 19 distinct knots \(t_k=.0698+.00235k\). Denote interpolation by a tilde. For real \(v\in[0,1]\), \(\prod_{k=0}^6|v-k/6|<1/2000\). The verifier bounds each factor by its greater endpoint value on each of 600 closed intervals. Put
\[
 T(u)={(.0141u)^7\over 2000\cdot7!}.
\]
The interpolation error for \(d\) is at most \(T(\theta)<10^{-14}\). For the complex numerator it is at most \(.0024 T(180)\), since \(\cosh(4.56D)<1.2\). The real interpolation theorem applies to projection along the complex error direction at the point being estimated. This avoids assuming a complex mean value theorem. The moment numerator errors are bounded by \((\theta/\omega)^2T(\omega)\).

Throughout \(I\), \(d>.048\) by monotonicity and the left endpoint check, so \(\widetilde d>.047\). For a true ratio \(F=N/d\), the error in \(\widetilde N/\widetilde d\) is at most
\[
 (|\widetilde N-N|+|F|\,|\widetilde d-d|)/.047 .
\]
The checked bounds are \(4\cdot10^{-6}\) for the transform contribution and \(10^{-6}\) for each moment. These bounds persist on integration since \(q\le1\).

On one subinterval let \(P_i\) denote the degree six Bernstein basis. The integer matrix T6 in [band.js](../checks/band.js), divided by 3600, is the inverse of the collocation matrix \(P_i(k/6)\). All 49 entries of their product are checked exactly. Indexing knots locally, put
\[
 D_i=\sum_k T6_{ik}\,d(t_k)/3600,\qquad
 R_i=\sum_k {T6_{ik}d(t_k)\over3600D_i}\,\delta_{t_k}.
\]
Here \(\delta_t\) is a unit atom. The \(R_i\) have total mass one and may be signed. Every \(D_i>.04\). Consequently
\[
 {\widetilde N\over\widetilde d}
 =\sum_i{P_i(v)D_i\over\widetilde d(v)}\int F\,dR_i
\]
has **nonnegative weights summing to one**, independent of \(F\) and \(z\). Coincident endpoint rows agree, so atoms exactly at a shared endpoint pose no ambiguity. Integrating these weights against the moved nonstar law and dividing by \(q>0\) gives a single probability vector \(\alpha\) on 19 rows. Write \(H_{\omega i}=\int h_\omega\,dR_i\), and
\[
 x=q\sum_i\alpha_i H_{25i},\qquad y=q\sum_i\alpha_i H_{57i}.
\]
The original box and the two errors put \(x\in[.531,.563]\), \(y\in[.029,.061]\). The predicted transform \(B-q\sum_i\alpha_i\int V\,dR_i\) differs from \(G_\nu\) by at most .000054 uniformly on the working disks.

## 2. Use both moments without subdividing each frequency separately

Split \(q\) into the two closed slabs \([.814,.860]\), \([.860,.918]\). Their respective upper bounds on \(s\) are .186 and .140. At each of the eight corners \(q',x',y'\) in a slab times the padded moment rectangle, and each row \(i\), put
\[
 X=x'-q'H_{25i},\quad Y=y'-q'H_{57i}.
\]
Let \((a,b)= (h_{25},h_{57})(A)-(h_{25},h_{57})(D)\), and \((c,d_0)\) the corresponding difference at \(C\) from \(D\). We check \(a>0\) and \(bc-ad_0>0\). Use the signed virtual lag combination
\[
 u={Xb-Ya\over3(bc-ad_0)},\quad v={X-uc\over a},
 \qquad S_{i,q',x',y'}=q'R_i+v(\delta_A-\delta_D)+u(\delta_C-\delta_D).
\]
The factor 3 is a free choice made for the estimates. An individual virtual point need not have moments \(x',y'\). Use weights \(\lambda\) equal to \(\alpha_i\) times the trilinear interpolation weights of \((q,x,y)\) in this box. Then \(E X=E Y=0\) by the definitions of \(x,y\) and the product weights. The equations for \(u,v\) are linear, hence \(E u=E v=0\). In particular
\[
 E S_{i,q',x',y'}=q\sum_i\alpha_iR_i .
\]
This cancellation is the essential part of the argument. Treating signed vertices as independent lag probabilities, or optimizing over different weights for different zeros, would lose it. Lean checks the final algebraic cancellation assuming the averaged equations and signs. Integration, positivity of the weights and the derivation of the averaged equations are written arguments.

## 3. Charge each joint residual once

Index the \(19\cdot8=152\) vertices in each slab by \(i\) anew. Use \(U_i=\int V\,dS_i\). The checker bounds \(|U_i''|<.020\) by summing the absolute weighted curvature bounds, including the signed terms. At each frequency the reference values \(Z,W\) are the two complex pairs in ctr scaled by \(10^{-12}\). In the notation of [the common proof](CORE.md) define
\[
 P_i=|z_i-Z|^2,\quad Q_i=|W_i-W|^2,\quad
 K_i=.315P_i+(25/3)Q_i .
\]
Then \(M_2\le E P_i\). Subtract \(W\) inside the covariance term, apply Cauchy–Schwarz and \(ab\le .03a^2+(25/3)b^2\). The Taylor curvature charge is \((.55+.020)/2=.285\), giving the displayed .315. Thus \(g=.00006+E K_i\) covers both the estimated residual and the approximation error, including the \(10^{-9}\) nominal error.

The frequency constants \(\beta,\sigma\) are the two integers in floors divided by 1000. Each row satisfies
\[
 \Im z_i>\beta>1,\qquad
 \Im G_i'(z_i)>\sigma+.0105+P_i/2,\qquad \sigma>.35 .
\]
Since \(.02\sqrt{M_2}\le.2M_2+.0005\), the averaged slope is above \(\sigma+.01\). Individually \(K_i+.00006<.01\sigma\) and each center is over .01 from the enlarged boundary. The required covering circle fits by convexity.

Finally, on each row subtract from \(H_i\) the following sum over **all 27** frequencies
\[
 \sum_j|c_j|\left({.271P_{ij}\over\beta_j^2}+
 { .289(K_{ij}+.00006)\over\beta_j\sigma_j}\right).
\]
A positive remainder on every row yields the averaged contradiction. This also handles measures on shared faces of the parameter boxes and equality in the outside-mass hypothesis.

| Slab for \(q\) | Rows | Complex residuals | Mark interval leaves | Strict remainder above |
|---|---:|---:|---:|---:|
| [.814,.860] | 152 | 4,104 | 38,924 | .00723816 |
| [.860,.918] | 152 | 4,104 | 38,928 | .002937049 |

[Slab 0](../logs/band0.log) · [slab 1](../logs/band1.log) · [mark checks 0](../logs/bandMark0.log) · [mark checks 1](../logs/bandMark1.log). The largest recorded anchor residual is below \(3.11\cdot10^{-13}\). The remainders are in units of the chosen separating functions and cannot be read as improvements to \(R\).
