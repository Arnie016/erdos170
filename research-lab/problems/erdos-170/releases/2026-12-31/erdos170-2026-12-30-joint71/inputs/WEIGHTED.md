# A larger exclusion using all 27 residuals

This strengthens the simple \(13\cdot10^{-6}\) neighborhood in [the transfer note](TRANSFER.md). It uses the same [fixed test](SEPARATION.md), whose lower gap exceeds .0485 by two computations. This refinement is a written argument with exact numerical checks. It is outside the Lean theorems.

**Necessary condition.** Suppose \(s\le.186\) and the same positive mark probability satisfies the allowed mean condition and all 27 bit-one equations at actual zeros in the respective original windows of one lag law. Use the fixed rational points \(b_j\) of [B](../inputs/second.json) and coefficients \(c_j\) from [the full test](../inputs/allcoeff.json), dropping the first pair for the real-frequency mean. Write
\[
 g_j=|G_\nu(b_j)|,\qquad a_j=|c_j|/\Im b_j.
\]
Then
\[
 \boxed{\quad \max_j g_j>.00185\quad\text{or}\quad \sum_j a_jg_j>.0512.\quad}       \tag{1}
\]
The two alternatives may overlap. This gives a way to reject a whole enclosure of candidate transforms even if one residual exceeds the earlier .00036 test.

**Proof.** Suppose neither alternative holds. Put \(d_j=|\xi_j-b_j|\) for each selected zero \(\xi_j\). The [motion argument](SEPARATION.md) gives \(d_j\le.776\) and
\[
 (.30-.265d_j)d_j\le g_j .
\]
Use the preceding bound in the first factor, first obtaining \(d_j<.02\) and then \(d_j<.007\). Thus \(.298d_j\le g_j\). For the same shifted vanishing waves used there, the error bound is \(.28 e^{.007}\sum_j a_j d_j\). This is less than
\[
 .282\cdot.0512/.298 < .0485.
\]
More precisely the strict comparison with .0485 holds even when every displacement is zero. The modified function has average at most the cap and is everywhere strictly above that cap, a contradiction.

## Uniform exclusion in canonical coordinates

Let \(\rho=\|Q\nu-Q\nu_B\|_1\) include the star. Under the above hypotheses,
\[
                         \boxed{\rho>1/3400.}
\]
For one of the test points \(z=b_j\) set
\[
 M_j=\max\left(\tfrac12,\frac{.002\cdot1.1|z|^2}{18(1-|z|h/3)}\right).
\]
The fixed numerator/denominator ratio at **every** retained control for this frequency is bounded by \(M_j\). To see this, use the notation \(b_k\) for binomial ratios from [the transfer note](TRANSFER.md) only within the following calculation, writing \(r_k\) for them to distinguish them from the complex centers.

* For cell \(m\le10\), the numerator Taylor constant and linear terms are bounded using \(|1-\cos(zmh)|\le1.1|zmh|^2/2\) and \(|\sin(zmh)|\le1.1|zmh|\). The degree-two and higher terms use \(r_k\le r_2\) and successive majorant ratio \(|z|h/3\). Together the numerator modulus is at most
\[
 .002\cdot1.1 |z|^2h^2\left(m^2+2mr_1+r_2/(1-|z|h/3)\right)/2.
\]
The denominator is at least \(9h^2(m^2+2mr_1+r_2)\).
* For later cells divide according to the **left** endpoint \(mh\) at .16 and .4. The denominator lower bounds are .025, .207 and 1.167, using variation below .033. The corresponding numerator caps are \(.002(1+4C)\) with \(C=1.3,4,47\) by the Taylor coefficient estimates. Each ratio is below \(1/2\). The retained star ratio is zero.

Apply the transfer error \(10^{-10}\) twice and allow \(3\cdot10^{-9}\) for B's own residual, obtaining \(g_j\le M_j\rho+3.2\cdot10^{-9}\). The [arithmetic computation](../checks/weighted.js) gives
\[
 \max_j M_j<6.25,\qquad \sum_j a_j<126,\qquad \sum_j a_jM_j<172.1.
\]
For \(\rho\le1/3400\), the maximum residual is below .00185 and the weighted sum is below .0512. This contradicts (1), including the distance endpoint. [Receipt](../logs/weighted.log)

The conclusion excludes a neighborhood of the canonical vector of B. Its center is specified by a law with uniform bands and is not a list of rounded weights. Nothing here identifies arbitrary feasible finite controls with canonical vectors. The remaining region is not covered by this proof.
