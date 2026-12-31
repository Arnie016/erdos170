# Sixteen actual equations still allow both sides and equality

This is the strongest direct comparison in this checkpoint. The statement uses the [finite signed row and definitions](SCOPE.md). It does not assume the physical autocorrelation identity.

**Claim.** At a fixed star \(s=.095\) and fixed mean \(\phi=\sqrt{\delta s/R}(190951+243000i)/309049\), there is a continuous segment of lag probabilities with the following properties.

* Each has the two case 71 moments, allowed mass cost, real-axis positivity, the three positive averaged residuals, and a unique transform zero in each of both lists of 27 disks.
* For each lag law separately, a single positive probability on \([0,1]\) has the prescribed mean and vanishes in the bit-one sense at the first **16** of those actual zeros. The probability may depend on the lag law.
* The finite signed charge takes values below, equal to, and above \(3/200\). The full segment has diameter at most \(2\cdot10^{-47}\) in the sum norm of the canonical controls.
* No member admits the first **17** bit-one equations simultaneously under the allowed mean bound, even with the phase free. The underlying direct two-gap excess stays below .008. These are counterexamples to an implication from the shortened list only.

## Construction and exact charges

Use main uniform bands centered at .077 and .109, each of half-width .000001, with weights .2663 and .6386999. Add the following short uniform bands, for \(0\le t\le1\).

| Interval | Probability |
|---|---:|
| [.00001998, .00002002] | \(10^{-8}\) |
| [.0000999, .0001001] | \(9\cdot10^{-8}-t\,10^{-47}\) |
| [.00690, .00692] | \(t\,10^{-47}\) |

Call the endpoints C− and C+. The short data are exactly those of the [A− and A+ calculation](TRANSFER.md). Both main bands lie past \(c=11h\), in cells 11 and 15. All their row prices and the star price are zero. The direct [rational calculation](../checks/pair.js) therefore gives the same [enclosures](../logs/pair.log) here.

| Endpoint | Enclosure for the finite charge |
|---|---|
| C− | [.006768658, .007570690] |
| C+ | [.038335114, .044651092] |

The charge is affine because the canonical map integrates a fixed vector and the row is linear. Consequently \(t_*=(.015-J_-)/(J_+-J_-)\) lies strictly between 0 and 1 and is the **unique** equality point. This is an exact definition. No claim that \(t_*\) is rational is required. Equality fails the strict necessary test. For every \(t\) the direct weighted excess is less than .008 by the endpoint bounds and affinity.

## Checks on the common data

The [side calculation](../checks/sides.js) gives a positive-lag cost below .027346 for C−, a 25 moment in \((.5314636,.5314641)\) and a 57 moment in \((.0368805,.0368811)\). The three averaged residuals exceed .00001402, .00001892 and .00010341. The estimates use the second-order centered error for main bands as in B. All nonstar group shares are unchanged under the move inside cell 0. The same \(2\cdot10^{-7}\) allowance covers all short-band moments. The short excess costs less than .007571 throughout, while the main excess costs at most \(.002(.905)/.048\). Hence the same proof of positivity on the whole real axis applies. [Receipt](../logs/sides.log).

## Simultaneous zero checks

Use [the rational centers and coefficients](../inputs/third.json). Approximate with the four center atoms of C−. The main-band spreading allowance is \(9000\cdot10^{-12}/6\) by [the derivative argument for B](ZEROS.md). On either short band the bound \(32/u\) on the lag derivative gives total spreading error at most \(32\cdot10^{-7}/999\) by relative half-width .001. The additional shift in the transform is at most \(10^{-46}\) across all outer disks, since \(|V|\le5\). The checker allows \(10^{-20}\) for that last term. The sum is below \(5\cdot10^{-9}\).

Using this allowance for both window lists, the same linear comparison as for B gives boundary slack above .00042918 and an actual root within \(2\cdot10^{-8}\) of each rational center. The mean and all first 16 equations use the same mark probability, by the [validated inverse argument](EXAMPLES.md) with \(n=447,\ k=16\), 35 selected columns and that radius. The lower bound for each selected weight exceeds .00014092. The contraction constant is below .000123. This proof is uniform in \(t\), even though the witnesses may vary.

For the first 17 use the [continuous separation argument](SEPARATION.md) with the C coefficients. The minimum at the fixed centers exceeds the mean cap by .00530024 using the chord bound. The root movement costs less than .0000005, leaving a gap above .00529974. The independent Bernstein implementation also verifies a fixed-center reserve of .004 on 256 closed intervals. Thus this whole comparison stops at 16. [Exact calculation](../checks/C.js) · [receipt](../logs/C.log) · [second calculation](../logs/bernstein.log).

There is no assertion about all other choices of 17 equations. The [separate example B](EXAMPLES.md) admits the first 17 and fails at 18. Neither family supplies a common probability at all 27 actual zeros.
