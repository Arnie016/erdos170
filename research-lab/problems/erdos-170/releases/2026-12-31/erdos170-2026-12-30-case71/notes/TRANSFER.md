# What transfers to common controls

Use [the definitions](SCOPE.md). Everything here concerns the particular common control vector of one measure. An arbitrary independently feasible vector need not have a representing probability. The [earlier map](../inputs/MAP.md) and [two-gap majorant](../inputs/TWO-GAPS.md) are the conventions used throughout.

## A pair with opposite finite outcomes at almost identical weights

Keep both main bands, the star and the mean of A0 in [the example table](EXAMPLES.md). Replace the short bands as follows. All bands below are uniform and the widths are exact.

| Short interval | Probability in A− | Probability in A+ |
|---|---:|---:|
| [.00001998, .00002002] | \(10^{-8}\) | \(10^{-8}\) |
| [.0000999, .0001001] | \(9\cdot10^{-8}\) | \(9\cdot10^{-8}-10^{-47}\) |
| [.00690, .00692] | 0 | \(10^{-47}\) |

A− is the preceding two-band example at the midpoint. Both variants belong to family A. Each admits its own common positive mark law with the same prescribed mean for its first 15 **actual** zeros. Their 16th simultaneous equations are impossible. All short mass stays in cell 0, whose labels are all in group 0. The three averaged scores are unchanged from A0. The same \(2\cdot10^{-7}\) short-band moment allowance applies. Positive-lag mass cost from the short bands is below .007571 in both cases. The main mass costs at most \(.002\cdot.866/.05\). Thus the mass and real-axis arguments in the example note apply unchanged. The entire cell is below \(h\), and the nonstar support is below .111.

For \(J\), [a new exact rational evaluator](../checks/pair.js) reads the signed coefficients directly from the saved file. It uses neither of the polynomial generators. For band midpoint \(m\), half-width \(a\) and \(-1\le v\le1\), expand the following polynomial over the rationals with \(u=(m+av)/h\) and supplied prices \(p_i\).
\[
 W(v)=\sum_{i=2}^{16}p_iD^0_{0i}\binom{16}{i}u^i(1-u)^{16-i}.
\]
Keep the constant term and bound the rest by the sum of the absolute nonconstant coefficients. Add \(|p_{16}|10^{-40}((m+a)/h)^{16}\) in both directions for the actual final denominator, since \((\theta h)^{17}/17!<10^{-40}\). The lower numerator is positive on each band. Divide using \(9(m-a)^2\le d(t)\le(\theta(m+a))^2/2\) and weight by the exact band probabilities. All other occupied cells and the star have zero prices. [Results, endpoints rounded out](../logs/pair.log)

| Law | Lower bound on \(J\) | Upper bound on \(J\) | Finite test \(J>.015\) |
|---|---:|---:|---|
| A− | .006768658 | .007570690 | Fails |
| A+ | .038335114 | .044651092 | Passes |

For **both** laws \(H([r,c))+20H([r,c)\setminus U)<.008\). Only the third short band can add to the second term. Thus A+ also exhibits strict loss in the finite majorization. Its passing score is compatible with failure of the direct inequality. The earlier two constructions of the signed prices were [also replayed](../logs/row.log).

The map \(Q\) sends a unit mass to a probability vector, so \(\|Q\nu_+-Q\nu_-\|_1\le2\cdot10^{-47}\). On every outer disk the transform change is at most \(10^{-46}\) by \(|V|\le5\). On the entire real line it is below \(10^{-42}\) by \(|1-\cos|\le2\) and the same denominator bounds. The map is continuous. The example demonstrates why tolerances suitable for zero tests can be grossly inadequate for this signed row. It does not exhibit a discontinuity or decide the full 27 equations.

## A quantitative transfer for the zero tests

Set \(h=167/24000,\ t=(j+u)h,\ 0\le u\le1\), with the half-open cell convention and the final endpoint assigned to cell 143. Write \(P_i=\binom{16}i u^i(1-u)^{16-i}\) and \(b_k=\binom ik/\binom{16}k\) for \(k\le i\), zero otherwise. Use \(D^0_{ji}\) from the [map](../inputs/MAP.md) and \(N^0_{ji}(z)\) defined by the same degree-16 Taylor-to-Bernstein rule for \(\delta(1-\cos(zt))\) about \(jh\). Only coefficient 16 is adjusted by the Taylor remainder divided by \(u^{16}\), taken as zero at \(u=0\), in either expansion. This gives \(D_{ji}(u),N_{ji}(z,u)\). Drop indices 0 and 1 in cell zero. The retained weights \(P_i D_{ji}(u)/d(t)\) are nonnegative and sum to one.

For any frequency in the outer windows put \(q=Q\nu\). We show
\[
 \left|G_\nu(z)-\left(B(z)-\sum_{ji}q_{ji}N^0_{ji}(z)/D^0_{ji}\right)\right|<10^{-10},
 \qquad \max_{ji}|N^0_{ji}/D^0_{ji}|<26 .
\]
The star term in the sum is zero. [Budget checks](../checks/projection.js) · [log](../logs/projection.log).

* Write \(U=.032>\theta h,\ X=11\theta h<.344\). For \(j\le10\), the constant term is at least \(9j^2h^2\). The linear term is at least \(18jh^2 b_1\) by \(\sin x\ge x-x^3/6\). In the quadratic and higher terms \(b_k\le b_2\) for \(k\ge2\). Their lower bound in units \(h^2 b_2\) when \(b_2>0\) is \(\theta^2((1-X^2/2)/2-U/(6(1-U/4)))>9\). This includes the absolute tail bound starting at degree three. Thus \(D^0_{ji}\ge 9h^2(j^2+2jb_1+b_2)\).
* For \(j\ge11\), \(d(jh)>.058\) by the endpoint argument. The other terms have sum of moduli at most \(e^U-1<.033\), so \(D^0_{ji}>.025\). Every retained denominator exceeds .000003 and every last denominator exceeds .0004, also after its correction of size below \(10^{-39}\).
* Put \(T=1.26>180h\). In cell zero the complex numerator has modulus bounded by \(.002 b_2 T^2/[2(1-T/3)]\) since the first two terms vanish. For \(1\le j\le10\) use \(.002(1+1.1\cdot4)\), since \(e^T<4\) and \(\cosh(4.52\cdot11h)<1.1\). For later cells use \(.002(1+47\cdot4)\). These give the claimed ratio bound.
* The numerator adjustment at index 16 costs at most \(.002\cdot47 T^{17}/17!<2\cdot10^{-14}\). The ratio error there is below \((2\cdot10^{-14}+26\cdot10^{-39})/.0004<10^{-10}\). Take the convex combination pointwise and integrate. This avoids any assumption about the smallest occupied lag.

It follows for two lag laws that
\[
 \sup_z |G_{\nu_1}(z)-G_{\nu_2}(z)|
 \le26\|Q\nu_1-Q\nu_2\|_1+2\cdot10^{-10}
\]
on the outer disks. Here the distance **includes the star** and is the full sum of absolute differences.

1. A distance at most \(2\cdot10^{-7}\) from any A law or B permits a uniform error below \(6\cdot10^{-6}\). At either end the square roots of the two star values sum to more than .56. The mean cost increases by less than \(3\cdot.02854\cdot2\cdot10^{-7}/.56<10^{-7}\) because the corresponding mean coefficient norms are below 3. The enlarged comparisons in [Zeros](ZEROS.md) and [Separation](SEPARATION.md) therefore still exclude the first 16 or 18 equations respectively.
2. A distance at most \(13\cdot10^{-6}\) from B with \(s\le.186\) excludes the all-ones 27 equations. At each \(b_j\) the atomic residual is below \(10^{-9}\), and spreading costs at most \(2\cdot10^{-9}\). Thus \(26\cdot13\cdot10^{-6}+2\cdot10^{-10}+3\cdot10^{-9}<.00036\), contradicting the [necessary disjunction](SEPARATION.md). [Explicit extra checks](../logs/aux.log).

## An obstruction to proving violation by a robust finite witness

Here is a **conditional** argument for the finite list only. Suppose a proposed law satisfies all the [level 3 conditions](SCOPE.md) before adding the two-gap row, with the following additional hypotheses.

* \(s\in[.082,.186]\), and each of the three averaged residuals exceeds \(10^{-39}\).
* Its actual 27 selected zeros lie in both corresponding disks with clearance at least \(10^{-7}\). For a proof using the previous logarithmic motion bound, \((1-\rho)\exp(r-10^{-7})>1\) was checked on both window lists. Applicability of that earlier motion estimate must be justified for any use of this observation.
* The convex hull in \(\mathbb R^{56}\) of the columns \((e^{i\theta x}, (e^{i\xi_j(1-x)})_{j<27})\), \(0\le x\le1\), with each complex coordinate split into two reals, contains the full closed infinity-norm ball of radius \(10^{-37}\) about \((\phi,0,\ldots,0)\).

Then a possibly different law meets that finite list **and passes the signed row**. Consequently a proof that the finite list forces violation would also have to rule out all such robustly feasible points.

For the same star take template weights \(w,v-.00005,.00005\) at .078, .102 and .006 respectively, using the A interpolation. The template meets the moment box by affinity and the two endpoint tests. It has excess cost at most \(.002(20+.00005/.0003)\), with .0003 below \(d(.006)\). Real-axis positivity follows from this cost on the tail and the earlier [uniform comparison](EXAMPLES.md) on \([0,6]\). In the archived polynomial \(P_{\rm out}\), .006 corresponds to \(x=300\). Its value is \(400400000\cdot300^2\cdot299^6\cdot59^8\). The last denominator adjustment can only increase the polynomial contribution, and \(d(.006)<.0004\). Even its weighted contribution alone gives \(J>10^{40}\).

Mix the template into the given lag law with probability \(\lambda=10^{-41}\). The star, chosen mean, linear inequalities on the excess, moments and real-axis positivity are preserved. Each averaged residual loses at most \(2\lambda\), because the score at fixed \(s,\phi\) has absolute value below 1 by \(|T|<.1,\ .02<z<1,\ |\phi|<.1\). The signed row was nonnegative on the original canonical vector by pointwise majorization. Linearity gives \(J>.1\) after mixing.

The transform changes by at most \(10\lambda\) throughout the disks. On a circle of radius \(10^{-38}\) about an original zero, the old modulus is at least \(.06\cdot10^{-38}>10\lambda\). Rouché gives a new zero within that distance and the uniform lower Lipschitz bound ensures uniqueness in the outer disk. The new columns move by at most \(10^{-38}\) in infinity norm because \(y|e^{izy}|\le1\). Every support function of the compact convex hull therefore loses at most \(10^{-38}\) times the dual 1-norm of its direction. The assumed ball ensures the target stays inside the new hull by hyperplane separation. This supplies a new common positive mark probability. [Scalar checks](../checks/stability.js) · [receipt](../logs/stability.log).

Existence of the initial 27-equation witness and the quantitative interior condition are **open**. No claim is made for a boundary witness, other unlisted constraints, the full product identity, physical factorization or an asymptotic conclusion.
