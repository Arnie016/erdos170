# Two means and the common weights in case 71

Private · 30 December 2026. This is a conditional exclusion of two closed pieces at the ends of one open interval. Neither proof below uses a physical triangle condition.

## Inputs and the inherited hypothesis

Use [the joint proof](../inputs/snapshot/joint/PROOF.md), [the earlier pairing argument](../inputs/STAR.md), and the [new replay](../logs/trees71.log). Indices are zero based. The charge is the **upper endpoint** \(\widehat D=(\mathrm{COST.x}+\mathrm{COST.e})/10^{38}=2853950952968340477122819290111903193/10^{38}\). Its square times \(R(1-\theta^2/6000000)^2\) exceeds the recomputed upper enclosure for \(\delta\). The charge center alone is smaller by three units of \(10^{-38}\). The use of the larger endpoint agrees with the original prices.

[Rechecking the old endpoints](../logs/bridge71.log) connects the original receipts to the earlier paired interval. The original 27-window tree supplies the upper receipt and the preliminary restriction \(s>0.059380400\). Hence \(0.059\) of star mass can be removed. The second 27-window tree with the transformed law supplies the stronger lower receipt. The change of variables in its all-ones test recovers the original \(s\) and original means. **All the probabilities below refer to that original law.** Both trees partition the sign words with first sign fixed. Each has 31 companion prefixes and the all-ones word. These two trees apply to the same case. They do not count as separate global cases.

Set \(S=10^9\). Use \(z=Z/S,\ T_g=(a_g+ib_g)/S\) from the relevant joint record and \(T_*\) from its last row. Here \(a_g,b_g\) are the stored integers. A label \((j,i)\) is assigned a group by counting the listed upper cutoffs strictly below \(h(j+i/16)\). The endpoint \(L\) stays in group 9, and only the star is group 10. These labels encode the choice of coefficients. Their nominal positions can differ from the measured physical distances.

For star probability \(s\), let \(r_i\) be the original nonstar control weights, suppressing cell indices, and \(p_i=r_i/(1-s)\). Let \(\phi\) be the common unsmoothed mark mean, \(|\phi|^2\le\widehat D^2s\). Put
\[
 E(T)=\Re(\phi T)-\widehat D(|T|^2/z+zs)/2 .
\]
The needed input from each all-ones receipt after the companions are excluded is
\[
 0\le \sum_i r_i E(T_{g(i)})+s E(T_*)+\mathcal L(s).
 \tag{1}
\]
With the receipt's own margin \(M\), the lower allowance is \(\mathcal L(s)=Cs/S^3-M/S\) where \(C\) is the rounded-up omitted star price. The upper allowance is \(\mathcal L(s)=Y(1-s)/S-M/S\) where \(Y\) is its integer shift. These signs follow by averaging the strict positive entry test, using the nonpositive expectations of the other terms, and replacing each subtracted rounded-up charge by its smaller analytical value. Weak inequality suffices. The lower recovery of (1) does not charge the extracted mass twice. This step requires the window and interpolation arguments in the archive. The new kernel proof takes (1) as an explicit assumption.

## A common correction over a band

For a fixed band joining \(s_0\) to \(s_1\) choose positive **constant** scales
\(w_g=\lfloor S|(1-s_1)T_g+s_1T_*|/\sqrt{s_1}\rfloor/S\).
Write \(P_g(s)=(1-s)T_g+sT_*\) and
\[
 B_g(s)=\frac{(1-s)|T_g|^2+s|T_*|^2}{z}+zs-
        \frac{|P_g(s)|^2}{w_g}-w_gs.
\]
Young's inequality, or completion of the two squares with the common mean, gives \((1-s)E(T_g)+s E(T_*)\le-\widehat D B_g(s)/2\). For \(s=(1-t)s_0+ts_1\) the excess of \(B_g\) over its chord is \(t(1-t)(s_0-s_1)^2|T_g-T_*|^2/w_g\). It follows that
\[
 f_g=\min_{v\in\{s_0,s_1\}}\{\widehat D B_g(v)/2-\mathcal L(v)\}
\]
is a uniform lower bound for this net saving. It may be negative. Equation (1) therefore requires \(\sum p_i f_{g(i)}\le0\). No direction or multiplier is shared between the two receipts.

Let \(X_i,Y_i\) be the [two archived integer columns](../results/H.txt) divided by \(S\). The last values are zero. Each column has error at most \(20/S\), checked again directly with an independent Taylor expansion. Thus
\[
 E_p X\ge l=\frac{531375000-20}{S(1-\min(s_0,s_1))},\qquad
 E_p Y\le u=\frac{60750000+20}{S(1-\max(s_0,s_1))}.
\]
The positive lower numerator and \(s<1\) are essential. Only these two faces of the box are used. For fixed \(\lambda>0,\ \mu<0\) the correction \(\lambda(l-X_i)+\mu(u-Y_i)\) has nonpositive average. A sufficient contradiction is therefore
\[
 E_p W\ge 10^{-14},\qquad
 W_i=f_{g(i)}+\lambda(l-X_i)+\mu(u-Y_i).
 \tag{2}
\]
The [conditional Lean theorem](../lean/Moment.lean) uses \(F_i=f_{g(i)}-10^{-15}\) to make both endpoint comparisons strict. This still leaves positive average in (2). It permits arbitrary nonnegative weights with the asserted means and corrected average. No mark-lag independence hypothesis is used.

## Four exact certificates

Endpoints below are in units of \(10^{-9}\) and slopes in units of \(10^{-18}\). The second coordinate slope includes its sign. Each row covers the **whole closed band** between the displayed endpoints. The last two rows start anew at the earlier paired endpoints.

| Check | Receipt | Start | End | \(\lambda\) | \(\mu\) |
|---|---|---:|---:|---:|---:|
| All individual columns | restricted lower |82675782|82705580|61855465954|−244338409358|
| All individual columns | original upper |185904534|185819720|227968087091|−213052776832|
| Canonical common law | restricted lower |82675782|82706361|53038510135|−220729312587|
| Canonical common law | original upper |185904534|185819248|210750527958|−202770915701|

The first two checks take the minimum across all 2,446 nonstar columns. The other two have 13 and 14 negative entries, respectively, so this simple minimum fails. The negative entries are allowed **only** by proving that their common weighted contribution passes.

For a positive lag in cell \(j\), it suffices by [the map](MAP.md) to prove
\[
 \sum_i P_i(u) D_{ji}(u)\,(W_{ji}-10^{-14})\ge0 .
\]
This is sufficient after division by \(d(t)>0\), integration against \(\nu\) and normalization by \(1-s>0\). Replace each summand coefficient by
\[
 v_{ji}=(W_{ji}-10^{-14})\bar D_{ji}
         -|W_{ji}-10^{-14}|\,e_i,
\]
where \(e_i=10^{-49}\) for \(i<16\) and \(7\cdot10^{-41}\) for \(i=16\). The two exact null entries are zero. No representative varying with \(u\) is frozen without its error. The resulting degree-16 polynomial is a lower bound. Its nonnegative Bernstein coefficients certify a cell, and the same test applies after subdividing the cell at its midpoint by adjacent averages. All endpoints are covered, including 1 in the last cell.

| Receipt | Cells needing splits | Leaves over 144 cells | Maximum depth | Most negative original column |
|---|---|---:|---:|---:|
| lower | 8, 14, 17 | 155 | 5 | 143, about \(-5.669\cdot10^{-9}\) |
| upper | 2, 12, 17 | 154 | 5 | 45, about \(-3.361\cdot10^{-9}\) |

The [first verifier](../checks/verify71.py) uses rational arithmetic, no import of the original generator or disk routines. It validates both moment arrays, including the real Taylor remainders. To handle larger phases it starts at one sixteenth of the phase and uses four double-angle steps. Component errors grow at most by a factor six plus one rounding unit per step, using exact component size at most one and approximate size below two. The result log's decimal error display near one is rounded. The comparison against 20 is rational.

The [second verifier](../checks/second71.py) reuses the original denominator disks and integer columns. It independently clears the square and charge denominators, rounds individual lower terms down to \(10^{-30}\), and uses uniform splits into 32 parts of each disputed cell. For subinterval \([r/32,(r+1)/32]\), its \(i\)-th Bernstein coefficient uses the weights of the sum of \(16-i\) Bernoulli variables of parameter \(r/32\) and \(i\) of parameter \((r+1)/32\). This follows by independently choosing the upper endpoint with local probability \(u\) in each trial and conditioning on the count. Expanding the two binomials evaluates the numerator with denominator \(32^{16}\). Both charges, labels, and the columns refer to the same underlying receipts in both implementations. No independent human or independent proof of the whole reduction is implied.

For the six disputed cells [Critical.lean](../lean/Critical.lean) checks adjacent averages rounded **down** with an offset of \(10^{18}\) and coefficient units \(10^{-24}\). A reversed list gives the right half in reverse order, which preserves positivity. The test accepts at depth at most five. The second script reconstructs all 102 literals, and the first checks their lower-bound relation to its own coefficients. [Subdivision.lean](../lean/Subdivision.lean) proves the real restriction identity and sufficiency for arbitrary degree. The interpretation of the integer routine, the extraction of inputs and their analytic provenance are outside that kernel theorem.

## A strict failure of the weaker test

For either final endpoint, allow arbitrary control weights with the two box means. The [explicit witnesses](../logs/obstruction71.log) use three nonstar columns, conditioned on the nonstar mass. Their full means in integer units are exactly \((531375021,60749979)\), inside the box with 21 units to the active faces. The support indices are \((143,246,291)\) and \((45,204,291)\). They cannot be canonical, since each occupied cell has only a single positive interior label. Positive weight at an interior label of such a cell would give positive mass to the whole row of labels.

Even allowing any positive pair scales, AM–GM bounds the best possible net saving for group \(g\) by
\[
 \widehat D\left(\frac{(1-s)|T_g|^2+s|T_*|^2}{2z}+\frac{zs}{2}
        -\sqrt{s|P_g(s)|^2}\right)-\mathcal L(s).
\]
The [checker](../checks/obstruction71.py) floors the square root to \(10^{-22}\) and averages the resulting upper bound. The results are below \(-10^{-9}\) and \(-5\cdot10^{-10}\), respectively. Thus this paired inequality with the moments alone cannot exclude the stronger endpoints over arbitrary control vectors. This says nothing against other choices of original multipliers, the full joint norm, or other inequalities. No optimality in the quoted last digits is asserted.

## Conclusion

Conditional on the earlier paired band and both archive implications, the new necessary interval is
\[
 \boxed{0.082706361<s<0.185819248}.
\]
The earlier width 0.103228752 decreases by 0.000115865 to 0.103112887. Both new endpoints are excluded, including equality. The [triangle tests](CASE71.md) play no role in that decrease. Establishing a nonempty necessary interval does not exhibit a feasible physical law.
