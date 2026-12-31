# Short positive lags are necessary at the trial mass

Private working theorem, 30 December 2026. The argument below is independent of the archived complex-window estimates. It uses the same normalization as [Adrián Castro Puertas, v2, 17 December 2026](https://hexagonmath.org/2612.03517v2), with all constants evaluated at the private trial mass.

## Statement and its scope

Let \(\mu\) be any nonnegative finite Borel measure supported in an interval of diameter at most \(L=501/500\), of total mass \(M=\sqrt{R}\), \(R=6091/2500\). Assume
\[
 \mu*\widetilde\mu={\bf1}_{[-1,1]}\,dt+H_{\rm sgn},\qquad H_{\rm sgn}\ge0.
\]
Fold the two measures by absolute distance to obtain \(K\) and \(H\). The baseline after folding has density two on \((0,1)\). Write
\[
 \theta=2239/500,\quad d(t)=1-\cos(\theta t),\quad
 \delta=R-2+2\sin(\theta)/\theta,\quad
 s=|\widehat\mu(\theta)|^2/\delta,\quad
 \nu(dt)=d(t)H(dt)/\delta\quad(t>0).
\]
Here \(\widehat\mu(\theta)=\int e^{i\theta x}\,\mu(dx)\). Then
\(\int d\,dH=\delta(1-s)\), \(0\le s\le1\), by taking the real Fourier transform of the domination identity. Add the remaining probability \(s\) at the star. A physical atom at zero does not contribute to \(\nu\).

**Claim.** With \(c=11L/144=1837/24000\),
\[
                  \boxed{\nu((0,c))>10^{-14}.}
\]
The open interval excludes both endpoints. The conclusion also applies to the sum of the nonstar probabilities in cells 0 through 10 of the canonical control law, by the cell-mass identity in [the preceding map](../inputs/MAP.md). It requires no guess about the individual control locations. It applies to the actual smoothed law for a finite ruler in the reduction and to a directly supported physical measure. It does not follow from a hypothetical entire-function multiplier with no positive measure factor.

## Proof

Assume \(q=\nu((0,c))\le10^{-14}\). Set
\[
 r=10^{-7},\quad \tau=1/2000,\quad \ell=7/100,\quad
 A=\{x:\mu([x-r,x+r])>\tau\},\quad B=\mathbb R\setminus A.
\]
The set is Borel by integration of the bounded interval indicator. Use \(a=\mu(A)\), and write \(\mu_A,\mu_B\) for the restrictions. We only need an upper bound \(M<8/5\). The [constant audit](../checks/shortlag.py) verifies \(0.00198<\delta<0.002\). On \([0,c]\) we have \(d(t)\ge9t^2\) by the lower Taylor bound \((\theta t)^2/2-(\theta t)^4/24\). On \([c,L]\), \(d(t)\ge d(c)>0.058\) by symmetry of cosine and \(\theta(L+c)<2\pi\).

### 1. There must be substantial mass in small neighborhoods

Let \(E=H([r,c))\), \(K_0=K([0,r])\), and \(P=(\mu_A\otimes\mu_A)\{|x-y|\le r\}\). The atom at zero is allowed. We have
\[
 E\le\delta q/(9r^2)\le 1/4500,\quad
 H([c,L])\le0.035(1-s),\quad K_0\ge R-2-E-0.035(1-s).
\]
Counting a possible atom at \(r\) twice only relaxes the last inequality. Pairs at distance at most \(r\) with one endpoint in \(B\) have total mass at most \(2\tau M\) by integrating in that endpoint. Consequently
\[
     K_0>0.4,\qquad a^2\ge P>0.399+0.035s.                 \tag{1}
\]

### 2. The remainder cannot cancel a large Fourier mean

Let \(g=\mu_B*({\bf1}_{[-\ell/2,\ell/2]}/\ell)\), \(N=\|g\|_2^2\). Integration of the overlapping intervals gives exactly
\[
 N=\ell^{-1}\iint(1-|x-y|/\ell)_+\,\mu_B(dx)\mu_B(dy).
\]
On distances at most \(r\) use \(\tau M\), discarding the triangular weight. On larger distances up to \(\ell<c\) dominate the pair measure by \(K\). Its baseline contributes at most \(\int_0^\ell 2(1-t/\ell)\,dt=\ell\), and the excess at most \(E\). Thus \(N\le1+(\tau M+E)/\ell\le1.015\).

Choose a phase making the Fourier integral of \(g\) real and nonnegative, or any phase if it vanishes. Since \(g\ge0\), discarding the negative part of the rotated cosine is an upper bound. Its positive part squared integrates over the support interval to at most its integral over a full period, \(\pi/(2\theta)\), since \(\theta(L+\ell)<2\pi\). Cauchy–Schwarz and the uniform smoothing factor give
\[
 (0.995\,|\widehat{\mu_B}(\theta)|)^2\le
 |\widehat g(\theta)|^2\le N\,\frac{\pi}{2\theta}.
\]
Here \(\operatorname{sinc}(\theta\ell/2)\ge1-(\theta\ell/2)^2/6>0.995\). With \(\pi<22/7\), the result is \(|\widehat{\mu_B}(\theta)|\le0.6\). This step uses positivity and the support interval, rather than a pointwise bound on a putative density of \(\mu_B\).

### 3. Two successive bounds on the same concentration problem

Take any interval \(I=[x_0-r,x_0+r]\) of mass at least \(m>0\). We claim
\[
 a\le v+0.6+\theta r(8/5)+0.00584/m,\qquad
 v=|\widehat\mu(\theta)|.                                  \tag{2}
\]
To see this, choose maximally many points of \(A\) separated by more than \(2r\). Their closed radius-\(r\) intervals are disjoint, each of mass greater than \(\tau\). Thus a greedy selection stops in at most \(M/\tau\le3200\) steps and the radius-\(2r\) intervals cover \(A\). For \(x\in A,y\in I\), the **signed** difference \(x-y\) lies in at most 3200 intervals of length \(6r\) each. Integrating \(d(x-y)\) over this subcollection of pairs costs at most \(2\cdot6r\cdot3200+\delta=0.00384+\delta\le0.00584\). This uses the baseline density one on signed lags and the total nonnegative weighted excess. Overlaps cannot hurt an upper bound. The Lipschitz constant \(\theta\) for \(d\) gives
\[
 \int_A d(x-x_0)\,\mu(dx)\le\theta r M+0.00584/m .
\]
Subtract this from \(a\) to obtain a lower bound on the projection of \(\widehat{\mu_A}\) in direction \(e^{i\theta x_0}\). Combine with the triangle inequality and step 2 to get (2). The anchor need not contain all of \(A\).

Because \(K_0>0.4\), averaging the interval mass against \(\mu\) gives an anchor with \(m=1/4\). As \(v^2=\delta s\le0.002\), (2) implies \(a<0.67\). By (1), \(P>0.399>0.59a\). Average now over \(A\) alone. Another interval has mass at least \(0.59\), as otherwise \(P\le0.59a\). Substituting that stronger anchor into (2) gives \(a\le0.61+v\).

### 4. Contradiction, including endpoint star values

For \(v^2\le0.002s\), completing a square yields
\[
 0.399+0.035s-(0.61+v)^2
 \ \ge\ 0.399-0.61^2-\frac{1.22^2}{4\cdot16.5}
 =\frac{287}{66000}>0 .
\]
This contradicts (1). There is no division by \(s\) or \(1-s\). The proof uses no decomposition into atoms and an absolutely continuous part.

## Verification boundary and consequence

[Lean](../lean/ShortLag.lean) checks the scalar deductions including both anchor substitutions, the cancellation cap and the contradiction, given the displayed inequalities and the two existence implications. [Compiler output](../logs/short-lean.log) and [exact arithmetic](../logs/shortlag.log) are included. The Borel, convolution, projection, covering and Fourier arguments above require mathematical review. No end-to-end formalization is claimed.

Every vector of the previous two-spread family has zero mass in cells 0–10, at every star value in its range. It is therefore separated from **every physical canonical vector** by more than \(10^{-14}\) in total variation, or \(2\cdot10^{-14}\) in unhalved \(L^1\). The same is true for every law supported on the two relevant cells and the star, regardless of width. This is an implication about the physical class if nonempty. A probability threshold this small cannot be substituted directly for the old rounded moment tolerance. An additional inequality on actual common probabilities would be needed.
