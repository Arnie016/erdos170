# Mathematical review of the local Erdős #170 certificates

**Verdict.** I found no mathematical defect in the reduction or in the proposed joint inequality for rectangles 45, 72 and 177 at the trial squared mass \(R=6091/2500\). I checked all the scalar window conditions and expanded all the directional, strip and slack inequalities for these four routes. The conclusion about a **whole rectangle** also requires the companion sign tests and the all-ones integer comparison, plus the Fourier polygon for a narrowed box. The scope below distinguishes those dependencies from the checks I ran.

This is an AI review of the named local sources. It gives no global bound at the trial mass. It does not establish a value for the limit, a new upper construction or independent formal verification.

## Inputs and scope

The manuscript is [Castro Puertas v2, local TeX](<HOME>/Documents/ChatGPT/math%20breakthroughs/runs/2026-12-23-erdos170-weekly/data/hexagon-2612.03517v2/main.tex), called **v2** below. Its `anc/integer/` directory contains the cited `balls.py`, `control.py`, `dual.py` and `rules.py`. The auxiliary trial modules are in [weekly-b/programs/hexmod](<HOME>/Documents/ChatGPT/math%20breakthroughs/runs/2026-12-23-erdos170-weekly-b/programs/hexmod). Project references point to the [first proof](../../erdos170-2026-12-26/PROOF.md), [joint proof](../../erdos170-2026-12-26/joint/PROOF.md), [joint checker](../../erdos170-2026-12-26/joint/check_joint.py) and adjacent files. Line numbers refer to the copies reviewed. [The scalar log](scoped.log) records the local manuscript hash. I checked the input digest against v2 lines 457–460.

| Route | Box used for the sign tree, in billionths | Windows | Prefixes | Maximum contraction bound | Minimum \(\rho-a-\eta\) |
|---|---|---:|---:|---:|---:|
| 45 | [249000000,311750000] × [123500000,186250000] | 16 | 21 | 0.159543827 | 0.000006762 |
| 72 narrowed | [562750000,625500000] × [8666290,60750000] | 27 | 32 | 0.091631927 | 0.000002076 |
| 177 narrowed | [751000000,922994190] × [625500000,750609030] | 10 | 16 | 0.256354030 | 0.000003132 |
| 72 original | [562750000,625500000] × [−2000000,60750000] | 27 | 32 | 0.095778234 | 0.000003180 |

The original 72 route is a second test of the same rectangle. Rectangle 45 uses the refitted windows. The two narrowed trees rely on the enclosing boxes in `envelope.json`. I matched the boxes, hashes, window tuples and slack parameter \(k\) to the relevant local files. The validity of narrowing additionally depends on the independent geometric proof.

## 1. Reduction and constants — pass

**Sources.** v2 lines 38–47, 69–115, 490–528. First proof lines 7–27 and 60–72. `survey.py` lines 9–33, `control.py` lines 9–23 and `joint/inputs.py` lines 9–36.

A positive measure on \([0,1]\) dominating length by its autocorrelation can, if its squared mass is at most \(R\), be scaled up to \(\sqrt R\,p\). The difference between its autocorrelation and length is then an even nonnegative \(H\) of mass \(M=R-2\). For a ruler with \(N\ge501\) and \(|A|^2\le RN\), let \(p\) be the empirical law of \(a/N\). Smoothing \(\sqrt R\,p\) by the centered uniform cell of length \(1/N\) gives the difference density
\[
\frac{RN}{|A|^2}\sum_{a,b\in A}(1-|Nt-(a-b)|)_+ .
\]
It is at least one at each required knot, hence throughout \([-1,1]\) by linearity. Its support fits in \([-L,L]\), \(L=1.002\). The smoothing stays in the transform factor \(\tau\), so the original marks are in \([0,1]\).

With \(\phi(z)=\int e^{izx}\,dp(x)\), \(d_z(t)=1-\cos(zt)\) and \(B(z)=M+2\operatorname{sinc} z\), both applications give
\[
G(z)=R\tau(z)^2\phi(z)\phi(-z)=B(z)-\int d_z\,dH .
\]
Here \(\tau=1\) or \(\operatorname{sinc}(z/(2N))\). Neither has an upper half-plane zero. Both are real on the real axis, so \(G(w)\ge0\) there. For \(0<w\le300\), integration of \(\cos u\ge1-u^2/2\) gives
\[
\tau(w)\ge1-w^2/(24N^2)\ge1-w^2/6000000>0
\]
in the smoothed case. The continuous case is immediate. This last lower bound at the auxiliary frequencies is an application-specific hypothesis.

At \(\theta=4.478\), set \(\delta=B(\theta)\). Fold \(d_\theta H/\delta\) onto \((0,L]\), adjoining a star with probability \(\sigma=G(\theta)/\delta\). These masses sum to one. An atom of \(H\) at zero contributes no weight. The denominator is positive off zero because \(\theta L<2\pi\). The ratio \(U(z,t)=\delta d_z(t)/d_\theta(t)\) extends continuously at zero and is set to zero at the star. Then \(G=B-E_\nu U\) and
\[
|\phi(\theta)|\le D\sqrt{\sigma},\qquad
D=\sqrt{\delta/R}/(1-\theta^2/6000000).
\]
The coordinates \(h_j=(\theta/j)^2d_j/d_\theta\), \(j=25,57\), zero at the star, are in \([0,1]\) by the sine comparison in v2 lines 110–115. Thus the padded source square still applies.

**The mass change matters.** The theorem and numerical lemma in v2 lines 39 and 306–310 are for \(1949/800\). The old rectangle metadata do not transfer the inequalities. The trial modules differ from v2's four checked modules solely in the selection of \(R\) in `control.py`. I obtained independent rational bounds
\[
0.001984443316854646\le\delta\le0.001984443316854647,\quad
0.028539509529683404\le D\le0.028539509529683405.
\]
They validate the trial module's disk for \(\delta\) and upper bound for \(D\). The old \(9/4000\) short-span loss allowance in v2 lines 518–521 fails at this mass. The project already replaces it by \(23/10000\) in `weekly-b/programs/short_spans_R.py` lines 16–24. The actual loss is \(12749/5597500\). I separately checked the telescoping bound for \(1\le N\le500\) with rational sine and cosine enclosures. The least lower bound on \(|A|^2-RN\) was at least \(0.028097433\). This finite check does not resolve the larger spans.

## 2. Zero disks and vanishing factors — pass

**Sources.** v2 lines 145–265, 380–402. `rules.py` lines 13–92, `dual.py` lines 64–116.

For window \((w,b)\), \(b\ne0\), the mean displacement and derivative are
\[
m=E_\nu[(U(w,t)-B(w))/b]=-G(w)/b,\quad
E_\nu\gamma=1-G'(w)/b .
\]
The star contributes \(-B(w)/b\) and \(1-B'(w)/b\). The other columns use \(U'=\delta t\sin(wt)/d_\theta(t)\). The caps apply to these **means**. They need not hold entry by entry.

The combination \(B''+iB'=2i e^{iz}/z-2B'/z-2i\sin z/z^2\) has the bound in v2 lines 161–170 with \(Z=|w|-r>0\). For \(U''+iU'\) the factor \(\delta t^2/d_\theta(t)\) increases because \(\sin y/y\) decreases on \(0<y<\pi\). Near zero use \(|\sin(zt)|\le |z|t\cosh((\Im w+r)t)\). On the other intervals the coefficients of \(e^{izt}\) and \(e^{-izt}\) are respectively \((1+1/t)/2\) and \((1-1/t)/2\) times that increasing factor. The absolute value in the second coefficient is essential across \(t=1\). I reproduced the six-interval bound with independent rational estimates, calling the resulting bound on \(|(G''+iG')/b|\) \(M_c\) to avoid confusing it with the mass.

For \(v(u)=i\log(1-iu)\), the right half-plane contains the logarithm's argument for \(|u|\le\rho<1\). The test \((1-\rho)e^r>1\) ensures \(|v|<r<\Im w\). For \(T(u)=u-G(w+v(u))/b\),
\[
T''(u)=-\frac{(G''+iG')(w+v(u))}{b(1-iu)^2},
\]
where the numerator is evaluated at \(w+v(u)\). Integration along the radius gives \(|T'(u)|\le g+J|u|\), \(J=M_c/(1-\rho)\). I verified \(g+J\rho<1\), \(g\rho+J\rho^2/2\le\eta\) and \(a+\eta<\rho\) using the actual parameters. The fixed point satisfies \(|u-m|\le\eta\) and gives an upper half-plane zero. The possibly shifted disk follows from
\[
|u^2+h_0|^2=(|u|^2-h_0)^2+4h_0(\Re u)^2
\]
with \(|\Re u|\le p_0+\eta\). I checked the center selection and the required \(b_2\) including \(193\rho^3/[200(1-\rho)]\). The separate proposal formula for \(\eta\) in `rules.py` line 48 causes no logical gap because the contraction inequalities are tested directly on lines 49–55.

Let \(\zeta=w+v(u)\). Bit 1 chooses \(\phi(-\zeta)=0\), using \(y=x-0.895\). Bit 0 chooses \(\phi(\zeta)=0\), using \(y=1-x-0.895\). Indeed the averages of \(X=e^{-iy\zeta}\) are \(e^{0.895i\zeta}\phi(-\zeta)\) and \(e^{-0.105i\zeta}\phi(\zeta)\), respectively. Reflection interchanges factors and preserves \(G,H,\nu\), so a single global reflection suffices. Either bit is allowed when both vanish. Distinct windows may select the same zero.

With \(f=e^{-iyw}\), \(q=-iyf\), \(T_2=y(1-y)f/2\), expand \(X=f(1-iu)^y\). The cubic-to-quadratic coefficient ratio is at most \((2+0.895)/3=193/200\) and subsequent ratios are at most one. Zero quadratic coefficient gives a terminating expansion. This proves
\[
F=f-h_0 T_2,\quad
|X-F-qm|\le e=\eta|q|+b_2|T_2|,\qquad |X-F|\le A=e+a|q|.
\]
The signs of the displacement, quadratic shift and bit reversal agree with the code.

## 3. Continuum interpolation, averaging and slopes — pass

**Sources.** v2 lines 332–416. `balls.py` lines 28–82 and 90–136, `control.py` lines 25–48, `rules.py` lines 64–91 and 117–129. First proof lines 83–94. `rank_cert.py` lines 20–28.

On a cell \(y=a_0+hv\), use the degree \(d-m\) exponential expansion times \(y^m\) for \(m=0,1,2\). The remainder is at most the product of the two endpoint maxima for \(|y|^m,|e^{zy}|\) times \(|zh|^{d-m+1}v^{d-m+1}/(d-m+1)!\). For \(m=0,1\) it fits in the last Bernstein weight \(v^d\). For \(m=2\) give the allowance to every control. My check expands the Bernstein conversion into monomials for both degrees. The enclosure arithmetic uses integer square roots, two units for component flooring, a positive divisor lower bound and the widened degree-40 exponential after halving. These operations have the required outward direction.

At the first lag cell the constant and linear coefficients of \(d_z\) and \(t\sin(zt)\) vanish. Removing both initial controls is valid, including for each new real frequency. All 2,446 remaining denominator disks are strictly positive after real projection. The true denominator representatives \(d_i\) can be chosen real by conjugation. For each lag the same weights
\[
\alpha_i(t)=P_i(t)d_i/\sum_kP_k(t)d_k
\]
represent every numerator ratio simultaneously. Atoms and varying representatives cause no difficulty. The remainder construction provides measurable representatives cell by cell, or one may take the compact convex hull of the simultaneous control boxes. Keep the star as a separate exact indicator. Averaging yields a single control law \(\lambda\) with star mass \(\sigma\). Its grouped sums \(r_g\) are fixed before any mark is integrated. Group labels may be arbitrary fixed control labels. No physical mark–distance independence is needed.

At a fixed mark, use the same 168-cell, degree-14 weights for the real waves and all modal terms. Reversing cell and control for bit 0 maps index \(i\) to \(2519-i\). The triangle inequality gives upper interpolants for \(e,A\). Interpolating after taking the common lag mean is valid because the modal coefficients and that law are fixed.

For rounded means \(E_\lambda\widehat H_j\in[\ell_j-\epsilon,u_j+\epsilon]\), \(\epsilon=20/10^9\), a slope \(s_j\) multiplies \(z_j-\widehat H_j\) with the lower enlarged endpoint for \(s_j\ge0\), the upper for \(s_j<0\). This correction has nonpositive mean. Hence strict columnwise positivity after correction implies positive uncorrected mean. The forty rational directions have gap at most \(0.2\) radians, so one projection captures at least \(199/200\) of any mean vector. Subtracting \(\epsilon\) before the comparison covers the projection error in complex norm. Both real strips and the slack cap \(2-k\sigma>0\) use the same rule.

## 4. Joint inequality and integer translation — pass

**Sources.** First proof lines 110–117. Joint proof lines 7–39. `joint/check_joint.py` lines 36–99, 119–162 and 194–230. v2 lines 406–445.

For \(z>0\), \(T_g=C+B_g\) and \(\sum r_g=1\), the exact average of the real-frequency gain is bounded by
\[
\Re\!\left(\phi(\theta)\sum_g r_gT_g\right)
\le D\sqrt{\sigma}\,\sqrt{\sum_g r_g|T_g|^2}
\le \frac D2\left(\frac{\sum_g r_g|T_g|^2}{z}+z\sigma\right).
\]
The first step uses the common mark mean and weighted Cauchy–Schwarz, the second uses a square. This works also at \(\sigma=0\). Both debits are affine in \(\lambda\). For each mode,
\[
E_p[\Re(c_j(F_j+q_jm_j))-|c_j|e_j]\le0,\qquad
E_p[\Re(U_{gj}F_j)-|U_{gj}|A_j]\le0.
\]
Indeed each integrand is bounded above by the real part of its coefficient times \(X_j\), whose average is zero. Multiply the second expression by \(r_g\), sum, and add the real-wave gain minus its charge. The resulting test has nonpositive mark average. A positive uniform lower bound yields the contradiction. This proof never requires a separate \(\phi\) for each group.

With \(S=10^9\), \(Q=10^{38}\), \(D\le d/Q\), \(T_g=(a+ib)/S\) and \(z=Z/S\), the \(S^3\)-scaled costs must be rounded **up** to
\[
\left\lceil d S^2(a^2+b^2)/(2QZ)\right\rceil,\qquad
\left\lceil d S^2 Z/(2Q)\right\rceil .
\]
The star pays both its group cost and the separate star cost. A margin \(\mu/S\) reduces the constant by \(\mu S^2\). The implementation has these signs and units. Complex multiplication against \((\beta_r,\beta_i)\) uses \((\Re(c\widehat q),-\Im(c\widehat q))\). The rounding cost follows from
\[
|qm-\widehat q\,\widehat m|
\le |q-\widehat q|\,|m|+|\widehat q|\,|m-\widehat m|
\le \epsilon(a+B_q).
\]
The code uses the cap of the true **mean** in the first term. The group correction only needs \(\epsilon+\bar e+aB_q\). Using an individual \(|\beta_i|\le a\) here would have been unsound. I found no such use.

## 5. Original-box 72 with real frequencies — pass with a wording clarification

**Sources.** Joint proof lines 41–47. `project.py` lines 7–18, `window.py` lines 12–19, `joint/waves.py` lines 10–22 and `joint/check_joint.py` lines 16–35 and 73–76. [Saved 72 inputs](../../erdos170-2026-12-26/joint/wide/072.json).

Let \(V_i/S\) be a lower bound for \(U(w,t)-B(w)\) at control \(i\), including the star. For \(\kappa_w=1-w^2/6000000\), the code uses
\[
H_i=-\lfloor V_i/(R\kappa_w^2)\rfloor/S .
\]
The minus sign after flooring gives an upper bound, including for negative \(V_i\). Then \(E_\lambda H\ge G(w)/(R\kappa_w^2)\ge|\phi(w)|^2\). Individual \(H_i\) may be negative. For \(t_w>0\), the necessary nonpositive average follows from
\[
\Re(A_w\phi(w))\le |A_w||\phi(w)|
\le (|A_w|^2/t_w+t_w E_\lambda H)/2 .
\]
For \(A_w=(a+ib)/S,\ t_w=T/S\), the constant integer cost is \(\lceil(a^2+b^2)S^2/(2T)\rceil\) and the column multiplier is \(-TS/2\) against the integer \(SH_i\). Both agree with the checker. The mass row would also be valid because dropping the two zero-denominator weights can only lower the weighted estimate of \(\delta/d_\theta\), whose mean is at most \(M\).

There are eight perspective terms. **Only 4.495, 181 and 220 have nonzero mark coefficients.** The other five frequencies 17, 36, 61, 105 and 143 have \(A_w=0\) and \(t_w=10^{-9}\), so their small column costs remain. The optional mass multiplier is zero. Describing eight nonzero coefficients or an active mass cut would overstate this witness. No change to the inequality is needed.

## 6. Coverage and limits of this review

**Sources.** v2 lines 240–245 and 322–330. `joint/check_joint.py` lines 163–230. `clipped.py` lines 7–15. `envelope.py` lines 11–26 and 49–87.

The sorted prefix intervals exactly partition \([2^{n-1},2^n)\) in all four trees. For the three primary trees this gives 69 prefixes and 67,142,144 words summed within the respective boxes. Their companion arrays have no optional adjustment terms. The standard direct and affine tests thus use the basic vanishing modes and the real-frequency estimate. A separate check of every stored inequality is necessary. Counting words does not give a proportion of the global problem.

For a Fourier cut, with \(P\) the folded law \(H/M\), one has \(\xi_j=E_P[M(\theta/j)^2d_j/\delta]\) and \(E_P[M\cos(wt)+2\operatorname{sinc}w]=G(w)\ge0\). Adding nonnegative multiples before maximizing is therefore in the correct direction. A twice differentiable function on an interval of length \(h\) exceeds its linear interpolant by at most \(h^2\sup|f''|/8\). The first proof's grid error and the outward polygon endpoint rule are consistent. My check binds the narrowed input hashes and bounds. I did not numerically reconstruct all 50 support cuts here.

### Reproduction and proof boundary

Run from this directory with the local project and December 23 archive available. `ERDOS_RUNS` can point to the directory containing the two weekly run folders.

~~~sh
python3 -I -B -S check_logic.py
python3 -I -B -S check_caps.py
~~~

* [Scalar test](check_logic.py) and [output](scoped.log). I bounded the trig functions with alternating rational sums, exponentials by positive series with a geometric tail and reciprocal bounds, and square roots by integer bracketing. The new estimates verify the scalar hypotheses using the actual \(\eta,h_0,b_2\) from `rules.calc`. They include all 80 target window uses. The same inexpensive scalar routine also checked 162 window tuples in other conditional trees, their endpoint arithmetic, and the available special final disks. These additional checks give no additional exclusion.
* [Cap test](check_caps.py) and [output](caps.log). I regenerated the rounded columns using the archived integer disk code. The archived packed solver supplied candidate slopes. I explicitly checked positivity of every corrected value using ordinary unpermuted integers, including the star. There were \(80(40+40+2)+4=6564\) queries and **16,062,108** column comparisons. All passed.
* The code review covers the analytic translation to mark inequalities. This review did not independently recompute the complete mark-by-lag separator arrays, the 50-cut polygon, or the historical rectangle 53 certificate. The scalar and cap scripts share the stated source modules. No claim of formal proof or human verification follows from agreement.

**Recommended wording.** State the local exclusion with its named box and evidence dependencies, identify the three nonzero auxiliary coefficients on the original 72 route, and keep the trial threshold separate from v2's proved threshold. No analytical repair was required for the four routes examined.
