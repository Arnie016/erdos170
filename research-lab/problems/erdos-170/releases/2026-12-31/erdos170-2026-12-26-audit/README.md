# Erdős 170 · independent local verification

**Rectangles 177, 45 and 72 passed the local replay.** The joint charge also passed with the original 177 coefficients held fixed, isolating the effect at control 626. I found no invalid inequality, lost branch, uncovered part of a named rectangle, insufficient rounding allowance, overflow or mismatched source digest in the audited paths.

**The project still lists 160 of 182 rectangles open.** This audit establishes no global bound. It supplies computational evidence and a written mathematical review under the assumptions below. No theorem prover, human referee, public submission or publication was involved.

[Analytic reduction](logic/REVIEW.md) · [Geometry](geometry/REVIEW.md) · [Integrity and coverage](integrity/REVIEW.md) · [Arithmetic and exact margins](arithmetic/REVIEW.md) · [Machine totals](summary.json) · [Run ledger](RUN.md)

## Which cases passed

All numbers in the last two columns are **billionths of the indicated all-ones score**. The minimum is the exact optimum of the fixed, rounded finite test, displayed rounded to three decimal places. The requested margin is what the certificate proves with its own saved plane. Indices start at zero.

| Source | Required geometry | Windows | Prefixes | Sign strings | Required | Minimum |
|---|---|---:|---:|---:|---:|---:|
| [177](../erdos170-2026-12-26/joint/certificates/177.json) | Cuts 0 and 1 | 10 | 16 | 512 | 15,320 | 19,150.613 |
| [45](../erdos170-2026-12-26/joint/certificates/045.json) | Entire box, refitted windows | 16 | 21 | 32,768 | 10,635 | 13,293.659 |
| [72 narrowed](../erdos170-2026-12-26/joint/certificates/072.json) | Cut 44 | 27 | 32 | 67,108,864 | 11,753 | 14,691.713 |
| [72 original](../erdos170-2026-12-26/joint/wide/072.json) | Entire box, auxiliary frequencies | 27 | 32 | 67,108,864 | 794 | 992.154 |

The last two rows cover the same rectangle. Count 72 once. The three primary trees have 69 prefixes in total. Within each tree they partition the sign strings, covering 67,142,144 strings in all after global reflection. Every companion prefix passed too. Some required margins there are just one billionth. The all-ones minima apply only to these branch scores. They cannot be added to the squared mass.

On 177, cuts 0 and 1 imply \(x\le0.92299419,\ y\le0.75060903\). For narrow 72, cut 44 implies \(x-3y\le0.53675113\), hence \(y\ge0.00866629\) on its source box. The [geometry receipt](geometry/receipt.json) verifies all 50 inequalities over the continuous lag range using 4,833 interval cells. The 182 original boxes tile the padded square, with exactly one owner for every one of the 667 elementary cell interiors. All 182 enclosing boxes were recomputed.

## Why 626 changed

With one common mark law, group weights \(r_g\) sum to one. For the shared Fourier coefficient plus each group correction \(T_g\), the star mass \(\sigma\), and any \(z>0\), the upper charge follows from
\[
\operatorname{Re}\!\left(\phi(\theta)\sum_g r_gT_g\right)
\le D\sqrt{\sigma}\sqrt{\sum_g r_g|T_g|^2}
\le \frac{D}{2}\left(\frac{\sum_g r_g|T_g|^2}{z}+z\sigma\right).
\]
The first inequality uses the bound on the common Fourier mean and weighted Cauchy–Schwarz. The second follows from a square. Both charges are affine in the lag probabilities when \(z\) is fixed. The star pays its group term and the star term. This relies on the same mark mean in every group. It requires no physical independence of marks and distances.

At mark 626 the same rational weights on lag columns 94 and 143 give a score of about \(-2.56531\cdot10^{-6}\) with the old separate charges and \(+1.20351\cdot10^{-5}\) with the joint charge. Keeping the original coefficients and their rounding allowances, \(z=0.175545\) clears 18 billionths over all 2,520 marks. The limiting mark becomes 628 at 25.391 billionths. The scale chosen for 626 alone fails at 2401. The 15,320-billionth result in the table includes a subsequent coefficient refit. [Exact weights and witnesses](arithmetic/results/margin-frozen177.json) · [Direct check](arithmetic/witness.py)

The finite minimum allows any lag probability whose two rounded moments lie in the error-expanded box. A rational mixture of at most three columns attains each minimum. Matching affine lower bounds cover all columns and all marks. A mixture in this relaxation need not come from a ruler. A small residual after one saved slope is applied also differs from the actual minimum of this finite test.

## Assumptions and findings

* The trial squared mass is \(R=6091/2500\). The reduction assumes a probability on \([0,1]\), even nonnegative autocorrelation excess on \([-1.002,1.002]\) of mass \(R-2\), and the transform identity in the [mathematical review](logic/REVIEW.md). It applies to the stated dominating-measure case or restricted rulers smoothed by the centered cell for \(N\ge501\). The smoothing factor is 1 or \(\operatorname{sinc}(z/(2N))\). It must have no upper-half-plane zero, give real-axis positivity at every tested frequency and satisfy the lower bounds used for the extra real waves. A condition at \(\theta=4.478\) alone would be insufficient.
* The v2 archive uses \(1949/800\). The trial requires recomputing constants, zero windows and branch inequalities. The old short-span allowance \(9/4000\) is too small here. The project already uses \(23/10000\). Independent rational estimates checked spans 1 through 500. The actual loss is \(12749/5597500\).
* All 80 window uses across the four routes passed. The largest contraction bound was at most 0.256354030 and the smallest positive inclusion slack was 0.000002076. The two algebraically zero controls were removed and 2,446 remaining denominators were strictly positive. The rounding comparison bounded the archived errors by 2.236942 billionths against an allowance of 20. Expected rounding differences are quantified in the [arithmetic report](arithmetic/REVIEW.md).
* The wide 72 route includes eight frequency terms. Only 4.495, 181 and 220 have nonzero mark coefficients. Five small column costs remain, and the optional mass multiplier is zero.
* The [coverage audit](integrity/REVIEW.md) found that the field **allones_after** retains the earlier fixed-box status “open” for eight clipped passes, IDs 64, 67, 68, 148, 152, 171, 173 and 175. Use **category**, **method** and **open_words** for the final status. The original exports were preserved.
* The project accounts for 15 full trees, six direct geometric exclusions and an archived subdivision for 53. It lists 128 cases needing windows and 32 needing branch work. The five conditional cases remain open. This audit verified geometry across the atlas and fully replayed only the three requested tree IDs. Other completed trees received provenance checks. The external subdivision for 53 and the separate 97-pair witness were not independently replayed. No completeness percentage follows.

## What ran and how independent it was

Three separate AI reviewers worked on the [mathematics](logic/REVIEW.md), [geometry](geometry/REVIEW.md) and [provenance](integrity/REVIEW.md). These were one-time reviews. They share the problem statement and underlying sources, with no claim of separate model families. The mathematical reviewer used the archived disk and slope code for one additional [cap comparison](logic/caps.log) and an independent rational check of scalar conditions. The geometry and integrity implementations import no project code.

I wrote separate disk and branch implementations and had the original verifier regenerate the rounded columns from the pinned ZIP. Each complete sweep includes 16,062,108 cap, strip and slack comparisons, 65,410,757 affine companion comparisons, 30,832,200 joint comparisons including the two supplementary runs, plus 217,709 direct scalar tests. The three primary joint tests alone contain 18,499,320 comparisons. Work counts repeat identical domains where needed to cross-check an alternative.

The new native implementation and Python arbitrary-precision sweeps check every individual column. The original Python verifier also ran on all four routes. A fresh build of the original scalar C++ function checked the rounded transcripts and the exact-margin transcripts. Signed-overflow traps were enabled for both C++ builds. The largest accepted absolute-sum bound needed 95 bits. The largest raw column magnitude needed 33 bits. A solver proposed supports only. All final inequalities and minimum witnesses were verified with integers or rationals.

[Fresh enclosure log](logs/fresh.log) · [Independent native replay](logs/independent.log) · [Archived source replay](logs/reference.log) · [Fresh Python sweep](logs/python-exact.log) · [Recorded Python sweep](logs/python-recorded.log) · [Rebuilt scalar kernel](logs/literal.log) · [Binding witnesses](logs/witness.log) · [Prefix provenance](integrity/leaf-provenance.csv)

## Inputs and integrity

I retrieved the public [Hexagon v2 source](https://hexagonmath.org/src/2612.03517v2) and [paper](https://hexagonmath.org/pdf/2612.03517v2) separately. All 23 uncompressed source members and the PDF matched the archived bytes. The [publisher receipt](publisher.json) records the comparison. The integrity reviewer worked from local pins only. The later public download is an additional check. These are HTTPS and SHA-256 comparisons without a publisher signature.

The [source lock](source-lock.json) covers 522 original files. The original 332-member ZIP and 485-member combined ZIP passed member and manifest checks. The combined archive preserves all 332 earlier members. The SHA-256 for the primary data is **6b306a958003e399eb33fd11f933c1a1d476145b262b5e15ff76d4dd41f87257**. The [integrity receipt](integrity/receipt.json) and [audit manifest](SHA256SUMS) give individual hashes. The latter excludes itself, temporary work and the outer bundle.

## Reproduce offline

From this audit directory use the commands below. Inside the extracted bundle use the same flags with **python3 run.py** at the bundle root. Keep the complete directory layout. Python 3.11+ is recommended. The full check also uses Clang++ with signed-overflow trapping. The Python integer sweeps need no compiler, NumPy or optimizer.

~~~sh
python3 -B replay.py --quick
python3 -B replay.py --full
python3 -B replay.py --pure
python3 -B replay.py --pure-recorded
~~~

* **Quick** checks pinned bytes, geometry, coverage, scalar conditions, totals and eight pivotal rational witnesses. It skips the complete branch expansion.
* **Full** adds regenerated enclosures, independent native scans on fresh and archived values, verification of the archived scalar kernel, all exact minimum transcripts and the additional cap cross-check. It uses captured archived columns only after checking them against the regenerated bounds.
* **Pure** regenerates the independent enclosures and checks every saved fresh plane with unbounded integers. **Pure-recorded** does the same with the archived rounding and exact saved joint slopes. Each can take several minutes.
* **Original** is optional. Running **python3 -B replay.py --original** uses the original archived Python verifier and recreates the captured columns for comparison. This path imports NumPy, SciPy and highspy. It needs no optimizer run or network access. Do not use Python optimization flags that remove assertions.

The [watcher](guard.py) checks for changes to the pinned files. It exits with failure on drift, missing files or unsafe paths, and never updates its baseline. It observes pinned paths at polling times and cannot detect every intervening change or unlisted new files. The [logged watch](logs/guard.log) was bounded and ended. To start a fresh watch locally, run the second command below. At the bundle root substitute **python3 run.py guard** for **python3 -B guard.py**.

~~~sh
python3 -B guard.py --audit-files --self-test
python3 -B guard.py --audit-files --watch 15 --for-seconds 210
~~~

The [live drift test](test_watcher.py) copied all 522 inputs into a temporary tree, started the real watcher, and changed one byte of the copy of 177's margin from 15320 to 15321. [The next poll rejected that file](logs/guard-live.log), returned exit code 1 and left the original files unchanged. Run **python3 -I -B -S test_watcher.py** in the audit folder to reproduce it.

All normal replays read the evidence without changing it. They create and discard temporary work where needed. All outputs in this review are local. No unattended AI service was installed.
