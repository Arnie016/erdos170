# A tighter test for the five remaining all-ones branches

Private review note, 30 December 2026. All IDs are zero based. This is a **conditional local exclusion of two subintervals per rectangle**, at the trial squared mass \(R=6091/2500\). Each of the five remaining intervals is nonempty.

## What changes

The input is the [joint proof](../inputs/snapshot/joint/PROOF.md) and the associated exact receipts, whose generator we do not use to choose new coefficients. We keep every old window, sign tree, multiplier and slope. Arnav's suggestion to keep correlations and use subdivisions motivates conditioning on the star. This refinement was derived in the continuation. There is no priority claim.

Write \(s=\sigma\) for the star's probability in the normalized **control law**. The 10 nonstar labels have weights \(r_j\ge0\), total \(1-s\). The terminal label has weight exactly \(s\) since every physical control is at most \(1.002\) and equality stays in the preceding bin. The common mark mean \(\phi=u+iv\) obeys \(|\phi|^2\le \widehat D^2 s\), where the code uses
\(\widehat D=2853950952968340477122819290111903193/10^{38}\).
The analytic bound is \(\sqrt{\delta/R}/(1-\theta^2/6000000)\), with \(\theta=4.478\) and \(\delta=R-2+2\sin(\theta)/\theta\). This requires the archived enclosure of that expression. The complex coefficient \(T_j=a_j+ib_j\) includes the shared and group terms. Use \(\operatorname{Re}(\phi T_j)=u a_j-v b_j\).

For \(z>0\) the difference between the old charge and this term, multiplied by \(2\widehat D z\), is
\[
(\widehat D a_j-zu)^2+(\widehat D b_j+zv)^2+
 z^2(\widehat D^2s-u^2-v^2).
\]
Equality needs both squares zero and norm saturation for every positive-weight label. At \(s=0\) this requires zero active coefficients. No argument takes \(z=0\). The unpaired result also holds at \(s=1\).

Set \(F_j=\operatorname{Re}(\phi T_j)-\widehat D(|T_j|^2/z+zs)/2\), with the same definition at the star. If the archived all-ones test survives all companion exclusions, its **strict positivity** and the nonpositive averages of its other terms require
\[
\sum_{j\ne *}r_j F_j + s F_* + L(s)>0 .
\]
Here \(S=10^9\), \(M\) is the archived integer margin, \(Z=Sz\), and

* for a lower receipt \(L(s)=Cs/S^3-M/S\), where \(C\) is the upward-rounded star charge,
* for an upper receipt \(L(s)=Y(1-s)/S-M/S\), where \(Y\) is the integer shift.

The signs matter. The lower test omits the star charge, so adding back the rounded charge gives an upper estimate on its possible mean. The upper test already subtracts both charges, then adds the shift. Upward rounding of every subtracted term only helps this implication. Each receipt has its own coefficients. No common orientation is assumed between two receipts.

## A proof over the entire band

All tested endpoints satisfy \(0<s<1\). Pair **each** nonstar coefficient with the star and average the pairs with weights \(q_j=r_j/(1-s)\). Define
\[
P_j(s)=(1-s)T_j+sT_*,\qquad
B_j(s)=\frac{(1-s)|T_j|^2+s|T_*|^2}{z}+zs-
        \frac{|P_j(s)|^2}{w_j}-w_j s.
\]
Apply the same square inequality to the mean and \(P_j(s)\) at an arbitrary fixed \(w_j>0\). It gives
\[
(1-s)F_j+sF_*\le -\widehat D B_j(s)/2 .
\]
For the simple choice \(w_j=z\), \(B_j=s(1-s)|T_j-T_*|^2/z\). This is the variance missing from the original affine estimate. We choose a better rational scale per pair. It stays fixed across each short band, which is essential.

For \(s=(1-t)x+ty\) and \(0\le t\le1\), the amount by which \(B_j\) exceeds its chord is exactly
\[
t(1-t)(x-y)^2 |T_j-T_*|^2/w_j\ge0.
\]
Let \(D_0=28539/10^6\le\widehat D\). Verify **both** \(B_j>0\) and \(D_0 B_j/2>L\) at both endpoints for each group. Concavity and affinity propagate the tests through the band. Average with the \(q_j\) to contradict the required sign above. This also handles zero individual weights. The proof discards all other group correlations, so an obstruction here is specific to this sufficient test.

## Exact inputs and outputs

Units are \(10^{-9}\), with open endpoints. The bands excluded are the two closed pieces between the old and new endpoints, intersected with the old open interval. The final columns identify a nonstar group, numbered from zero, that blocks the next inward unit.

| ID | Old lower | New lower | New upper | Old upper | Blocker L | Blocker U |
|---|---:|---:|---:|---:|---:|---:|
|15|101254367|101258849|320791577|321055000|8|6|
|70|77716822|77717807|257564469|257770000|8|0|
|71|82642158|82675782|185904534|186008334|2|0|
|74|91112725|91113868|284276244|284314167|9|7|
|75|77327012|77327050|239124487|239315000|7|6|

For 71 the original lower receipt first forces \(s>0.059380400\). The conditioned tree extracts \(59/1000\) of star mass and checks all 27 new windows and all 31 companion prefixes. Its stronger lower test still concerns the **original** \(s\). The upper receipt uses the original tree. Thus the new width is 0.103228752, down by 0.000137424. No rectangle closes.

At the new endpoint \(X/S\), take \(W_j=\lfloor S|P_j(X/S)|/\sqrt{X/S}\rfloor\), \(w_j=W_j/S\). The source signs of the imaginary parts are all negative. The natural-number tests store their absolute values, which simultaneously conjugates both coefficients and leaves both squared norms unchanged. For integer pairs \(a,b\) (nonstar and star) and an endpoint \(t/S\), put
\[
P=\|(S-t)a+tb\|^2,\quad H=(S-t)\|a\|^2+t\|b\|^2,\quad
J=SW[H+Zt(Z-W)]-ZP.
\]
Then \(D_0 B_j/2=28539J/(2000000 Z W S^3)\). The lower or upper right side, respectively, is \((Q-MS^3)/S^4\) with \(Q=Ct\) or \(Q=S^2Y(S-t)\). This is the denominator clearing implemented in Lean. Both sides of each natural subtraction have been ordered before using it. The floor witness at the new endpoint uses \(W^2XS\le P(X)<(W+1)^2 XS\).

To see why mere retuning of the scale stalls, at the adjacent inward point maximize the left side over **all** positive \(w\). By AM–GM the largest possible slack is
\[
R_0-D_0\sqrt{s}|P_j(s)|,\quad
R_0=\tfrac{D_0}2\left(((1-s)|T_j|^2+s|T_*|^2)/z+zs\right)-L(s).
\]
A listed group satisfies \(0<R_0\) and \(R_0^2<D_0^2s|P_j(s)|^2\). This does not assert the same obstruction for a different multiplier, different analytic constant, coupled group constraints, additional moments or new windows. The minimum successful slack is about \(1.8778271446\,10^{-15}\) on the upper test for 75, group 6.

[Exact rational check](../checks/bands.py) · [rational output](../logs/bands.log) · [Lean](../lean/Verified.lean) · [JSON transcribed inputs](../inputs/star-coefficients.json)

**Next experiment.** For fixed \(s\), retain the two moment conditions when averaging the per-group savings. Bound the average from below by an affine function of the two controls, using rational slopes and all 2,447 columns. Try only 71 first. The pairwise minimum ignores this restriction. If the active group cannot carry the entire law, the obstruction above need not persist. Any new mass extraction or changed disks require a new full companion-tree check.
