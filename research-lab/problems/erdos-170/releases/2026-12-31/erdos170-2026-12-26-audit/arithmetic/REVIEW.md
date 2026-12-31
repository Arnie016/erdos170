# Independent numerical review

The four complete trees passed. The frozen 177 comparison also passed on its one branch. [Source lock](../source-lock.json) · [Machine totals](../summary.json) · [Analytic argument](../logic/REVIEW.md) · [Geometry](../geometry/REVIEW.md)

## What was independent

* [enclose.py](enclose.py) starts from the source data and receipt parameters. It uses integer disks at \(10^{-56}\), nearest centers, a fixed reduction of 1024, a degree-48 exponential sum and ten squarings. Each cell starts with a directly evaluated phase. The archived implementation uses a different grid, rounding and phase computation. The two share the mathematical basis, inputs, grid dimensions, frequencies and normalization.
* [independent.py](independent.py) walks both children of every uncovered prefix. It reconstructs unpermuted columns, reverse indices, the star and signed real parts. In fresh mode it reads the receipt containing the old slopes, checks its structure and computes its own slopes without using the recorded values. In recorded mode it requires those exact joint slopes and reproduces the saved minimum, location and focus entries. The original verifier did not save a slope for every companion or disk. The new checker supplies independent ones for those rows.
* [planes.cpp](planes.cpp) proposes multipliers by cutting a polygon with failing columns. Floating-point decisions affect the search only. Acceptance requires a strictly positive integer minimum over every column. The Python path consumes a transcript of multipliers without native or packed arithmetic and requires the same exact minimum and first minimizing column on every row. Both paths use the new Python row builder.
* [reference.py](reference.py) extracts the pinned original ZIP to a temporary directory, runs all four archived checks in fresh processes with the Python comparison selected and captures rounded values as they are evaluated. This is a shared-code reproduction. [literal_recheck.py](literal_recheck.py) separately compiles the archived scalar C++ function, supplying independent rows and transposed inputs. It verifies the captured-column transcripts and additional extremum transcripts. Neither uses a previously compiled project binary.
* [margins.py](margins.py) determines the finite minima defined below. [witness.py](witness.py) independently rebuilds the binding scores and historical challenges by expanding a triple product at each individual lag. It uses only the Python standard library, the captured values, source coefficients and rational witnesses. This smaller check covers the indicated marks only.

## Zero windows and rounding

The lag basis has 144 cells of degree 16. The constant and linear controls of \(1-\cos(wt)\) and \(t\sin(wt)\) vanish at the origin. The checker verifies their disks contain zero, drops exactly those two and checks all 2,446 remaining denominator controls. The smallest lower bound exceeds \(4.04545\cdot10^{-6}\). The star gives 2,447 columns. There are 168 mark cells of degree 14, giving 2,520 mark controls.

Taylor terms for \(y^m e^{zy}\) are multiplied by the shifted power and converted by binomial convolution. For \(m=0,1\) the error is bounded by a constant times \(u^{d+1-m}\le u^d\) on \([0,1]\), so the last Bernstein ordinate alone can carry the allowance. All ordinates carry it for \(m=2\). A projected-real disk keeps its radius. Division requires the denominator disk to miss zero and uses the reciprocal displacement bound \(r/(|c|(|c|-r))\). One unit of Euclidean radius covers rounding each component by at most half a grid unit. The exponential tail after reduction is at most \(2(1/4)^{49}/49!<10^{-56}\).

For each of 80 window uses, I recomputed six curvature estimates, logarithmic inclusion, contraction derivative, displacement, shifted quadratic disk and binomial tail. All scalar slack lower bounds were positive. The smallest \(\rho-a-\eta\) was \(2076\cdot10^{-9}\) on narrow 72. There are 40 rational directions for each of two complex means, two real strips and one slack row per route. After rescaling down, the recorded-column replay's smallest certified excesses were at least \(4.897707935\cdot10^{-9}\), \(4.561208342\cdot10^{-9}\) and \(3.903314664\cdot10^{-9}\) respectively for the two projections and the real strip. They depend on the chosen valid slopes.

The error allowance is \(20\cdot10^{-9}\) in complex norm. Fresh error is at most \(0.822728\cdot10^{-9}\). Archived error is at most \(2.236942\cdot10^{-9}\) by the triangle inequality, using the largest fresh radius in each family plus an upward bound on the center difference. Of 844,536 comparisons including repeated common values, 627,636 rounded centers differ, as expected under different rounding conventions. All 201,600 pairs of norm and error charges match. The archived upper bound for \(D\) exceeds the fresh upward rounding at 38 places by \(694\cdot10^{-38}\). For the extra frequencies on 72, the archived upper bounds exceed the fresh ones by zero or one unit in \(10^{-9}\). Both directions are conservative.

## Exact checks and overflow

| Type | Tests per sweep | Individual column comparisons |
|---|---:|---:|
| Zero-window caps, strips and slack | 6,564 | 16,062,108 |
| Companion rows requiring an affine correction | 26,731 | 65,410,757 |
| Joint rows across four paths and frozen 177 | 12,600 | 30,832,200 |
| **Total** | **45,895** | **112,305,065** |

There are also 217,709 positive direct companion comparisons. The two companion cases total \(97 \times 2520\) mark tests. These work counts include the alternate route through 72 and the frozen comparison. The three primary all-ones tests alone have 18,499,320 comparisons.

The new native path bounds \(\sum_i |a_i|\max_j|v_{ij}|<2^{122}\) in Python before calling the signed 128-bit kernel. Slopes have magnitude below \(2^{83}\) and each endpoint or moment is below \(2^{34}\), leaving room for both correction products. Every accepted row also has an exact check of its minimizing column and absolute-sum bound. The largest accepted bound uses 95 bits. Raw column magnitudes use at most 33 bits in signed 64-bit storage. The original scalar kernel folds the constant correction before summation. Its independently recomputed bounds stayed below \(2^{124}\), also at most 95 bits. Both builds used Clang signed-overflow traps. The original packed Python path uses unbounded integers and checks magnitude bounds against half a \(2^{144}\) digit. The new Python replays avoid this representation. These guarantees apply to the inputs and paths checked.

For each complete tree I separately raised the requested margin to 0.01, multiplied \(z\) by 25 and supplied a corrupt slope at mark 626. All 12 altered tests failed a strict integer comparison. These test sensitivity of the proposed planes. A failed plane alone does not show that no valid plane exists.

## What the margin means

Let \(S=10^9\) and let \(W_{ij}\) be the integer rounded all-ones score before subtracting the requested margin or applying a box correction. Hold the coefficients, including \(z\), fixed. For each mark \(i\) allow any lag probability \(p\) with both rounded moments in the box enlarged by 20 units at each endpoint. The exact number is
\[
m=\frac1{S^3}\min_i\min_p \sum_j p_j W_{ij}.
\]
This relaxation includes the star and imposes only those two moment constraints. A minimizing mixture need not arise from a ruler or admissible autocorrelation. The minimum concerns this score only. It does not quantify the optimum over coefficients, actual rulers or any global improvement.

A numerical LP proposed at most three support indices per candidate. Exact elimination gave nonnegative rational weights and a matching supporting plane. The verifier checks both moments, equality and every column residual. At every other mark it subtracts \(\lfloor m S^3\rfloor\) and proves a strictly positive integer residual with an integer slope. This gives a lower bound of at least \(\lfloor m S^3\rfloor+1\). All five tests have one binding mark and 2,519 strict rows each. Reproduction needs no proposal solver. The strict transcripts also passed the separately compiled dot product. [Witness log](../logs/witness.log)

| Test | Required in billionths | Minimum in billionths, rounded | Binding mark | Lag support | Least extra integer with saved plane, mark, lag |
|---|---:|---:|---:|---|---|
| [177](results/margin-177.json) | 15,320 | 19,150.612580 | 1817 | 0, 274, 2446 | 98,642,077,936 · 820 · 2446 |
| [45](results/margin-045.json) | 10,635 | 13,293.659109 | 1789 | 0, 192, 2446 | 99,513,249,065 · 1237 · 2446 |
| [72 narrow](results/margin-072.json) | 11,753 | 14,691.713481 | 0 | 182, 241, 291 | 99,329,680,407 · 592 · 2446 |
| [72 original](results/margin-wide072.json) | 794 | 992.153882 | 0 | 183, 268, 2446 | 81,947,346,610 · 1095 · 2446 |
| [177 frozen](results/margin-frozen177.json) | 18 | 25.390877 | 628 | 94, 143 | 98,676,855,359 · 1420 · 2446 |

Indices start at zero. Lag 2446 is the star. The last column is the minimum remaining after subtracting the requested margin and applying the particular archived slope, in units of \(10^{-27}\). Its small size is a feature of that plane. Different valid slopes can have much more slack. Each target tree also has companion leaves with requested margins as low as one billionth. The [route totals](../summary.json) preserve their minimum extra direct and affine slacks.

## Challenge to the old 177 test

With the old coefficients, lag weights \(281946471/300387376\) and \(18440905/300387376\) on columns 94 and 143 satisfy the enlarged moments. At mark 626 the separate charges produce \(-2.56531246455\cdot10^{-6}\) before asking for a positive margin. The direct triangle shortcut fails too. At the same mark and weights, changing only to the joint charge with \(z=0.175545\), preserving the separate rounding penalties, gives \(+1.20350798807\cdot10^{-5}\). The exact worst mark of that balanced comparison is 628. The single-mark choice \(z=0.209731816\) fails at 2401 with a feasible score of \(-6.15067448649\cdot10^{-5}\). The [rational witnesses](results/margin-frozen177.json) rule out those failed affine tests even with optimal slopes under these two moment constraints.

## Files

* The fresh and recorded JSON files in [results](results/) contain per-window slacks, companion checks, excesses, integer limits and input hashes. The corresponding compressed transcripts contain rows in execution order as \([s_x,s_y,\text{minimum},\text{first minimizing lag}]\).
* The margin files contain exact numerator and denominator pairs. The adjacent compressed transcript gives one entry per mark with a null at an equality covered by the rational proof. Frozen 177 uses the primary box and rounded columns and the [frozen coefficients](../../erdos170-2026-12-26/joint/comparison/frozen177.json).
* [Captured columns](../captured/) are compressed intermediate values from the pinned reference run. Decompressed SHA-256 values are in each recorded receipt. The full replay checks them against the fresh arithmetic. The optional original replay recreates them from the archive.
