# Which part of the coverage argument is verified?

30 December 2026 · private · IDs start at zero

## The projection and its outer polygon

Use the notation in [Short positive lags](SHORT-LAGS.md). For a physical law \(H\) of mass \(m=R-2\), let \(P=H/m\), **including** the atom at zero. For \(w=25,57\) set
\[
 f_w(t)=\frac{m}{\delta}\left(\frac{\theta}{w}\right)^2(1-\cos wt).
\]
Then \(x=E_P f_{25},y=E_P f_{57}\) are the true pair of moments of the previous map. Each is in \([0,1]\). Indeed the nonstar integrand is the squared ratio of the two sinc functions at \(wt/2\) and \(\theta t/2\). On the first lobe sinc decreases, by differentiating or integrating cosine. Past it the numerator is bounded by \(1/\pi\), while the denominator exceeds \(1/\pi\) up to \(\theta L/2\). For the latter, \(\theta L/2<9/4\), and the alternating lower Taylor polynomial \(1-u^2/6+u^4/120-u^6/5040\) at \(9/4\) exceeds \(1/3\). The zero endpoint is handled before division. The star integrand is zero.

For every stored row the new [envelope check](../checks/envelope.py) establishes on \(0\le t\le L\)
\[
 a f_{25}(t)+b f_{57}(t)+
 \sum_{(w,k)} k\{m\cos(wt)+2\sin(w)/w\}<c,\qquad k\ge 0.
\]
Upon taking \(P\)-expectations every bracket is \(|\widehat\mu(w)|^2\ge0\). Thus \(ax+by<c\). Closed clipping at the **original** \(c\) is safe. The same implication holds with any nonnegative real-axis transform satisfying that identity for the bracket. No continuum inference is made from sampling.

* The verifier uses a degree-14 expansion on each of 512 intervals. The coefficient for \(u^k\) at Bernstein index \(i\) is multiplied by \(\binom{i}{k}/\binom{14}{k}\). The omitted tail on each interval is bounded by \((wh)^{15}/15!\) with \(h=L/512\).
* In units \(10^{-23}\) the short exponential pair from degree 31 has norm error at most 4, counting truncation and flooring in both coordinates. The base advances by complex multiplication. With computed norm less than 2 the error increases by at most \(2\cdot4+2=10\) per interval, using true step norm one. Each mask has computed norm below 3, so \(3\cdot5120+4<16000\) covers the product including both floors. Nine doublings for the separate sine constants use the recurrence \(e'=3e+2\). Whole-coefficient multiplication, constants and the denominator of the moment normalization have separate outward allowances in the code.
* Signed integer floor and ceiling are used even for negative inputs. Every midpoint subdivision rounds each ordinate **up**. Convexity of the Bernstein basis propagates this upper bound. Strict slack is tested in integers of unbounded precision. The archived threshold check used 50 rows, 17 frequencies, 25,795 final cells, maximum depth 5. Smallest slack after allowances was \(83019624540669/10^{23}\), cut 19. [Log](../logs/envelope.log)

## The domain and the sign partition

[Coverage checker](../checks/coverage.py) slices all 182 rectangles into an exact recursive partition of the padded square \([-0.002,1.002]^2\). It clips each rectangle successively to the unit square and the 50 closed half-planes using rational edge intersections. The smallest outward-rounded bounding boxes at scale \(10^9\) match both the archived envelope map and the ledger. The empty IDs are **63, 172, 178, 179, 180, 181**. Rounding of a retained box only adds points. Thirteen other boxes shrink beyond cropping to the unit square.

The public inputs are at a **different trial mass**. Only domains and prefix combinatorics transfer without new positivity proofs. The public file has 4,684 prefixes accounting for 3,285,660,672 first-bit-fixed words summed over rectangles. A binary trie rejects a gap, duplicate or descendant of an accepted leaf. For case 71 the public prefixes and both private lists, including their tree entries, agree. Each covers \(2^{26}\) words by 32 prefixes, given first bit 1. There is no multiplication of coverage by two. Corruptions involving a one-unit rectangle gap, missing prefix, nested prefix and duplicate prefix were rejected. [Log](../logs/coverage.log)

[Lean](../lean/Cover.lean) checks a literal tree after shifting by 2,000,000 in scaled coordinates. It proves existence of a covering indexed leaf for every real point in the square, including shared boundaries, and existence of a listed prefix for every infinite binary continuation of the first bit in case 71. The index and signs are related to the JSON by an **external** literal equality check. The kernel does not parse the JSON or certify the analytic cuts. [Log](../logs/cover-lean.log)

For a genuine factorization, the reduction to first bit 1 uses reflection. The transform changes to \(e^{iz}\widehat p(-z)\), so every choice swaps and the product is unchanged. See [Castro Puertas v2](https://hexagonmath.org/2612.03517v2), section “Two orientations for each window”, local source lines 238–246. This argument does not require assuming that an individual measure is symmetric.

## What remains open

The **archived labels** are 15 pass, 6 cut, 1 prior subdivision, 128 window and 32 leaf. The old accounting \(22+128+32=182\) is reproduced as a classification of that snapshot. Here the six empty domains are checked anew. The other sixteen legacy successes require their own complete analytic premises and positivity checks. No fresh census of every other working directory is inferred. A full proof would require valid windows for every law of each retained rectangle and positive leaf inequalities for every resulting orientation, with the supporting reductions and limiting argument. A correct partition alone provides none of those inequalities.
