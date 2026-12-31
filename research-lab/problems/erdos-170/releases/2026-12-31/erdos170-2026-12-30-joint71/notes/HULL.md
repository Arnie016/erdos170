# The six-law region and its neighborhoods

**Second conditional result.** Let \(s\le.186\) and assume the 27 zero and mark conditions in [the common proof](CORE.md). Then for every convex mixture \(\eta\) of the six probabilities below,
\[
 \max_j\sup_{|z-w_j|\le r_j}|G_\nu(z)-G_\eta(z)|>.00016.
\]
Here the original disks suffice. This implication needs neither the moment rectangle nor a lower bound on the actual \(s\). Each reference law itself satisfies the moment, star and excess mass budgets by [direct checks](../checks/joint.js). Those checks imply no physical realization.

Every pair is (lag, probability mass). Assign the remaining mass to the star.

| Seed | Atoms |
|---|---|
| \(A_L\) | (.078,.220), (.102,.698) |
| \(A_R\) | (.078,.430), (.102,.384) |
| \(B_0\) | (.070,.28865), (.1105,.5958999), (.0001,.0000001) |
| \(C_0\) | (.077,.2663), (.109,.6386999), (.00002,.00000001), (.0001,.00000009) |
| \(E\) | (.085,.790), (.98,.105) |
| \(D\) | (.010,.048), (.102,.859) |

The last two seeds have considerable mass outside the central band. The first four use point masses, even when a related earlier example used uniform bands. The [interval result](BAND.md) also applies to those narrow bands under its hypotheses.

## Coverage in the mixture parameters

Use the expression
\[
 dD+(1-d)\left(eE+(1-e)\sum_{k=0}^3 b_k L_k\right),
 \qquad 0\le d,e\le1,\quad b_k\ge0,\quad\sum b_k=1
\]
where \(L_k\) are the first four rows. Every mixture has this form by taking its mass at \(D\), then its conditional mass at \(E\), then its remaining conditional distribution. A conditional vector with zero parent mass can be chosen arbitrarily. Split the \((d,e)\) square into four closed rectangles in the table below. On any one rectangle, taking endpoint weights for \(d,e\) and the same \(b_k\) produces exactly the desired mixture by multilinearity. At \(e=1\) the choices of \(k\) coincide, and at \(d=1\) all remaining choices coincide. Merging these duplicates preserves coverage. We prove a stronger inequality for **any** probability weights on the resulting vertices.

## Pair charges and exact subdivision

Work with \(G_i\) of the vertex probabilities and \(G_*=G_\eta\). On the original disks the bound \(H=.014\) follows from the absolute second derivative sums at the six seeds. For each frequency put
\[
 d_{ik}=|z_i-z_k|,\qquad T_{ik}=.272 d_{ik}^2+d_{ik}|W_i-W_k|.
\]
The curvature contribution is \((.53+.014)/2=.272\). The covariance in the common proof equals \(\sum_{i<k}\lambda_i\lambda_k(W_i-W_k)(z_i-z_k)\), by expanding the products. Set
\[
 g=.000160001+\sum_{i<k}\lambda_i\lambda_k T_{ik}.
\]
This covers the nominal and uniform errors. For each frequency let \(\beta=\min_i\Im z_i\), \(m=\max d_{ik}^2/2\) and
\[
 \sigma=\min_i\Im G_i'(z_i)-.35m-.014\sqrt m-.01 .
\]
Since \(\sum_{i<k}\lambda_i\lambda_k\le1/2\), \(M_2\le m\) and \(g\le .000160001+\max T_{ik}/2\). The arithmetic checks \(\beta>1,\sigma>.25\), radius below .03 and clearance from the boundary larger than the radius. The slope bound follows as in the common proof.

For \(p_j=.289|c_j|/(\beta_j\sigma_j)\) put
\[
 H'_i=H_i-.000160001\sum_j p_j,\qquad
 C_{ik}=\sum_j\left(p_j T_{ik,j}+
   .271|c_j|d_{ik,j}^2/\beta_j^2\right).
\]
Take \(C_{ii}=0\). The mark margin after paying these costs equals the quadratic form \(\lambda^\top A\lambda\), where
\(A_{ik}=(H'_i+H'_k-C_{ik})/2\). Its positivity is certified by a covering subdivision.

Start with lower bounds rounded toward minus infinity. If every entry is positive, the minimum bounds the form because \(\sum_{i,k}\lambda_i\lambda_k=1\). Otherwise a nonpositive diagonal fails the test. Split a worst off-diagonal edge \((a,b)\) at its midpoint. When \(\lambda_a\ge\lambda_b\), keep vertex \(a\) with weight \(\lambda_a-\lambda_b\), put \(2\lambda_b\) at the midpoint and keep other weights. In the opposite case exchange \(a,b\). These two closed children include ties. The midpoint row against another vertex is the average of the old rows, and its diagonal is \((A_{aa}+2A_{ab}+A_{bb})/4\). Downward rounding preserves a lower bound throughout. This constructive argument is why the tree covers the parent. The dyadic volume check is an additional consistency test.

| Cell | \(d\) | \(e\) | Vertices | Pairs per frequency | Simplex leaves | Mark leaves | Remainder above |
|---|---|---|---:|---:|---:|---:|---:|
| [0](../logs/joint0.log) | [0,.25] | [0,.5] | 16 | 120 | 3 | 4,105 | .00273875 |
| [1](../logs/joint1.log) | [0,.25] | [.5,1] | 10 | 45 | 1 | 2,563 | .04031722 |
| [2](../logs/joint2.log) | [.25,.5] | [0,1] | 10 | 45 | 1 | 2,563 | .02155320 |
| [3](../logs/joint3.log) | [.5,1] | [0,1] | 6 | 15 | 1 | 1,537 | .03648209 |

The maximum subdivision depth is two. The 42 vertex occurrences count shared faces again. The conclusion is uniform over a specified transform neighborhood of these mixtures. There is no demonstration that every lag law can be so approximated. [Example X](EDGE.md) gives a concrete failure of that premise even with 17 mark equations.
