# One quadratic charge for a common Fourier mean

These checks concern the trial squared mass \(R=6091/2500\) for restricted sparse rulers. Use the normalization, interval estimates, real-axis hypotheses and zero windows in [the earlier note](../PROOF.md). The proof here is a local argument within that reduction. The numerical optimization supplies candidate coefficients only.

## What changes

Let \(p\) be the mark law and \(\nu\) the common normalized law on the lag controls and the star. Its star mass is \(\sigma=G(\theta)/\delta\) at \(\theta=4.478\). The mark characteristic function satisfies \(|\phi(\theta)|\le D\sqrt{\sigma}\), with
\[
D=\frac{\sqrt{\delta/R}}{1-\theta^2/6000000}.
\]
The common Bernstein weights for the lag controls split into 11 groups, including the star. Their probabilities \(r_g\) sum to one. These labels are attached to the controls. They need not form a partition of the underlying continuous lag variable.

The same \(p\) works in every group. Set \(T_g=C+B_g\) and choose \(z=1/s>0\). The total mark average of the real-frequency term satisfies
\[
 \Re\left(\phi(\theta)\sum_g r_g T_g\right)
 \le D\sqrt{\sigma}\left|\sum_g r_gT_g\right|
 \le \frac D2\left(\frac{\sum_g r_g |T_g|^2}{z}+z\sigma\right).
\]
The last step uses convexity of the squared modulus and \(2uv\le u^2+v^2\). Combining \(C\) and \(B_g\) first retains cancellation. The expression on the right is affine in the lag law, including its star component. The product structure enters through the common mean \(\phi(\theta)\). This argument uses no assertion that physical marks and distances are independent.

For the all-ones word, use the vanishing modes and error disks from §3 of [the earlier note](../PROOF.md). Their contribution at mark \(x\) is
\[
 \sum_j \left[\Re c_j(F_j+q_j m_j)-|c_j| e_j\right]
 +\sum_g r_g\sum_j\left[\Re U_{gj} F_j-|U_{gj}| A_j\right].
\]
Here \(\Re\) applies to the full indicated complex product, \(E_p X_j=0\), \(|X_j-F_j-q_jm_j|\le e_j\), and \(|X_j-F_j|\le A_j\). Each bracket has nonpositive mark average. The \(m_j\) are affine in the lag weights. Add the real-frequency term minus its single charge above. Call the resulting lower test \(F\). If a proposed law exists then \(E_p F\le0\). Uniform positivity on all admissible lag laws at every mark control contradicts that inequality. The archived mark interpolation and lag denominator rules are essential to passing from control values to the continuum.

## Integer implementation

Let \(S=10^9\), and write \(D\le d/Q\) using the enclosing disk in the archived control module. For \(T_g=(a+ib)/S\) and \(z=Z/S\), subtract from the group and star columns, respectively, in units \(S^3\),
\[
 P_g=\left\lceil\frac{d S^2 (a^2+b^2)}{2QZ}\right\rceil,\qquad
 P_\star=\left\lceil\frac{d S^2 Z}{2Q}\right\rceil .
\]
The constant term for a requested margin \(\mu/S\) is reduced by \(\mu S^2\). Complex norms use integer upper bounds. The saved 177 comparison retains the two old norm error allowances even though the new charge uses their sum as a complex number. This isolates the effect of the new payment and the choice of \(z\).

For each mark the packed checker supplies two integer slopes. A nonnegative slope multiplies the lower moment endpoint minus 20 minus its scaled column. A negative slope uses the upper endpoint plus 20 minus the column. Either correction has nonpositive mean. The raw expansion explicitly checks that every corrected entry is strictly positive. [The checker](check_joint.py) bounds absolute products and sums below \(2^{124}\) before calling [the signed 128-bit loop](literal.cpp). Python integers also check selected full rows and all native minima. [The 177 replay](logs/replay177.log) uses Python integers throughout the expanded loop, including a second check of all saved slopes.

The initial half of the words is handled by reflection. For \(n\) windows, a prefix \(w\) beginning with 1 covers an integer interval of length \(2^{n-|w|}\) starting at \(\operatorname{int}(w,2)2^{n-|w|}\). The verifier checks that those intervals cover \([2^{n-1},2^n)\) exactly once. Every other prefix goes back through the archived integer branch checker. For narrowed boxes the independent rational polygon computation is also required.

## The second route through 72

The original box and original windows also pass with eight auxiliary real frequencies. For \(0<w\le300\), write \(\kappa_w=1-w^2/6000000\). In the continuous and smoothed finite applications here, \(\tau(w)\ge\kappa_w>0\). The integer upper columns \(H_w\) in [waves.py](waves.py) obey
\[
 |\phi(w)|^2 \le G(w)/(R\kappa_w^2)\le E_\nu H_w .
\]
This uses a lower enclosure of \(\delta(1-\cos wt)/(1-\cos\theta t)\) before the subtraction giving \(G(w)\). Add \(\Re(A_we^{iwx})-(|A_w|^2/t_w+t_w E_\nu H_w)/2\) with \(t_w>0\). Its average is nonpositive. The optional mass row has nonpositive mean and a nonnegative multiplier. The two routes share interval software and count as one rectangle.

## Two-sided restrictions when a complete exclusion fails

* Lower endpoint. Omit only the star payment \(P_\star\sigma\). The resulting test has average at most \(P_\star\sigma/S^3\). A strict uniform margin \(\mu/S\) forces \(\sigma>\mu S^2/P_\star\). Round the lower limit down to billionths.
* Upper endpoint. Keep the full test and add \(y(1-\sigma)\), \(y=Y/S>0\). A strict uniform margin \(\mu/S\) forces \(\sigma<1-\mu/Y\). Round the upper limit up to billionths.
* Reference range. [limits.py](limits.py) adds nonnegative multiples of necessary nonpositive-mean rows to the upper-bound test and checks all 2,447 entries with integers. The basic comparison is zero to the ceiling obtained from the two moment coordinates. Additional positivity rows did not improve that reference ceiling in these five boxes.
* Scope. Every other prefix is excluded by the companion check. The second endpoint uses precisely the same windows, box, source and companion proof parameters, with a link to their hash. Only the interval between the limits survives this pair of tests. Its width gives no probability or estimate of remaining proof effort.

## Feeding a proved floor back into rectangle 71

The first tests imply \(\sigma>0.059380400\). Thus \(\nu=(59/1000)\delta_\star+(941/1000)\nu'\) for a probability \(\nu'\). For any affine test with column values \(V_i\), the transformed columns are \(941 V_i+59 V_\star\), in units scaled by another 1000. The measured moment functions vanish at the star. The remaining law therefore uses moment columns \(941h_i/1000\). Round them up for the lower correction and down for the upper correction so both corrections remain conservative.

[peel.py](peel.py) proposes new disks under this restriction. [bootstrap.py](bootstrap.py) checks the transformed slope condition, every disk and every companion sign prefix again. The identity of the root selected in each disk could change, which is why a new sign tree is required. For the all-ones test, the literal expansion multiplies once more by 1000 and uses the exact transformed moments without rounding. Only a successful second tree can strengthen the first floor. The original upper limit remains necessary for any candidate in the box.

## Limits

This work adds locally checked inequalities to the earlier project. It relies on the archived normalization, coverage, zero-window and interval code. No formal verification or independent end-to-end proof review has been made. A failed numerical proposal has no impossibility implication. The earlier result for rectangle 53 remains an archived calculation with a structural check. A positive margin in one branch has no direct conversion to an increase in the squared ruler bound.
