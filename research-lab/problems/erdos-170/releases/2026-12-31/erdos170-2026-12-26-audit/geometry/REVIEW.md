# Independent geometry review · Erdős 170

**PASS for the local geometry at \(R=6091/2500\).** The source rectangles cover the entire padded square. All 50 supporting inequalities hold continuously under the assumptions below. Each of the four files specifies a box that contains every eligible point of its source rectangle. No discrepancy was found in this scope.

## What the four boxes cover

Coordinates below are integers in billionths. IDs and cut indices start at zero.

| File in the source project | Original closed box, x × y | Box in file, x × y | Sufficient cuts |
|---|---|---|---|
| `joint/certificates/045.json` | [249000000, 311750000] × [123500000, 186250000] | Entire original | None |
| `joint/certificates/072.json` | [562750000, 625500000] × [−2000000, 60750000] | [562750000, 625500000] × [8666290, 60750000] | 44 |
| `joint/wide/072.json` | [562750000, 625500000] × [−2000000, 60750000] | Entire original, including negative padding | None |
| `joint/certificates/177.json` | [751000000, 1002000000] × [625500000, 751000000] | [751000000, 922994190] × [625500000, 750609030] | 0, 1 |

For 72, \(x-3y\le0.53675113\) and \(x\ge0.56275\) give \(y\ge0.00866629\) exactly. For 177, the two axis bounds are \(x\le0.92299419\) and \(y\le0.75060903\). In each case the minimal listed subsystem already gives the displayed bounding box on the raw rectangle, even without imposing the unit square. Using all 50 cuts and the unit square gives the same narrow bounds. The wide 72 and narrow 72 files concern a single original rectangle.

| Cut | Form | Independent continuous upper bound, rounded up | Required upper bound |
|---|---|---:|---:|
| 0 | \(x\) | 0.922994151 | 0.92299419 |
| 1 | \(y\) | 0.750608899 | 0.75060903 |
| 44 | \(x-3y\) | 0.536749847 | 0.53675113 |
| 48 | \(y\), direct test | 0.750628918 | 0.750629035749 |
| 49 | \(y-0.88x\), direct test | 0.028609289 | 0.028609337869 |

The last two rows use the tighter numbers in `PROOF.md`. The map itself uses 0.7507 and 0.029 for those two cuts.

## What the geometry assumes

The check takes the normalization of `PROOF.md` §§1–2 as its starting point. Let \(H\) be nonnegative and even on \([-L,L]\), of mass \(M=R-2=1091/2500\), with \(L=501/500\) and \(\theta=2239/500\). Assume \(G(w)=2\sin(w)/w+\int\cos(wt)\,dH(t)\ge0\) at \(\theta\) and every used real frequency. The calculation encloses \(\delta=M+2\sin(\theta)/\theta\) strictly between 0.00198444331685464 and 0.00198444331685465.

The lag measure \(d_\theta H/\delta\), folded to nonnegative lags and augmented at the star by \(G(\theta)/\delta\), has mass one. Here \(d_w(t)=1-\cos(wt)\). For \(j\in\{25,57\}\), put \(k=j/\theta>5\), \(z=\theta t/2\in[0,9/4)\). The coordinate integrand on nonzero lags is \((\sin(kz)/(k\sin z))^2\). For \(kz\le\pi\) it is at most one by monotonicity of sinc on \([0,\pi]\). For \(kz\ge\pi\), the sine chord bounds on \([0,\pi]\) and \(\pi/k\le z<3\pi/4\) give \(\sin z\ge\min(2/k,1/2)\). The integrand is again at most one. At zero the continuous limit is one, and at the star the value is zero. This gives \((x,y)\in[0,1]^2\) for the two expectations.

With \(P\) the folded probability \(H/M\), cancellation gives \(x=E_P f_{25}\), \(y=E_P f_{57}\), where \(f_j=M(\theta/j)^2 d_j/\delta\). Any mass at zero contributes zero after cancellation. For each input cut \((a,b,c,\lambda)\) we check
\[
F(t)=a f_{25}(t)+b f_{57}(t)
       +\sum_w\lambda_w\left(M\cos(wt)+2\sin(w)/w\right)<c
       \quad(0\le t\le L).
\]
The code requires every multiplier to be nonnegative. Thus \(ax+by\le E_P F<c\), which permits clipping by the closed half-plane. This review does not establish the original ruler-to-measure transfer, the zero windows, the prefix certificates, the joint inequalities, or a global bound.

## Independent computation

1. **Continuous support.** `continuous.py` evaluates each distinct trigonometric argument from scratch. It divides the argument by \(2^{10}\), checks that it is at most \(1/2\), and sums the degree-31 sine and cosine Taylor polynomials as exact integer numerators over a common denominator. Each scalar remainder is at most \(2^{-32}/32!<10^{-34}\). It encloses both values with outward integer rounding at scale \(10^{34}\) and performs ten interval double-angle steps. All products use the four endpoint products with floor and ceiling. The reciprocal of positive \(\delta\) uses reversed endpoints.
2. **Between evaluation points.** Write \(F=C+\sum c_w\cos(wt)\). For each closed dyadic cell of center \(m\) and radius \(r\), the code bounds the supremum by an upper bound on \(F(m)\) plus \(r|F'(m)|+r^2\sum|c_w|w^2/2\), with outward bounds on every term. It bisects until the upper bound is strictly below the target. Each traversal checks adjacent endpoints, final endpoint \(L\), and total width. The 50 proofs used 4,833 terminal cells in all, at maximum depth 17. The receipt records a SHA-256 digest of the ordered text lines `depth index upper` followed by a newline for each cell. The upper bound in these lines is an integer in units of \(10^{-34}\).
3. **Cover.** `planar.py` compresses all source endpoints into 23 x-intervals and 29 y-intervals. Each of the 667 closed grid cells lies wholly in exactly one source rectangle. Adjacent rectangles can share edges. The covered square is \([-0.002,1.002]^2\) and the sum of source areas is \(63001/62500\). The old data field 243625000 is only a source marker here. The new support calculation uses \(R=6091/2500\).
4. **Clipping.** The code enumerates intersections of every pair of nonparallel bounding lines, filters by all other inequalities in homogeneous integer coordinates, then orders the resulting vertices by rational cross products. A bounded nonempty intersection has a vertex. The code explicitly checks that there are no isolated points or segments mistaken for empty regions. It rounds minima down and maxima up to billionths. Exact shoelace area of the 35-vertex envelope is \(4166070408531449/14400000000000000\), equal to the sum over the 182 retained pieces. Six pieces are empty, 20 are partial and 156 are unchanged relative to their parts inside the unit square. All 182 stored boxes match. Only comparison to the map's display numbers uses floats. All display values match too.
5. **Negative checks.** On raw rectangles the direct tests remove IDs 178–181 and 63, 172, 178 respectively, giving six distinct empty boxes. Pointwise lower bounds at \(t=501/65536000\) for cut 48 and \(t=201903/13107200\) for cut 49 exceed 0.75 and 0.028 respectively. This rejects those tighter pointwise tests with the same multipliers. Separate in-memory controls reject five single-unit box contractions, a one-unit gap in the source cover and a negative multiplier. No input files are modified.

## Reproduction

The source marker `data.json` in the receipt refers to `<HOME>/Documents/ChatGPT/math breakthroughs/runs/2026-12-23-erdos170-weekly/data/hexagon-2612.03517v2/anc/data.json`. Other input keys are relative to `<HOME>/Documents/ChatGPT/Orchestrator of Threads/research/erdos170-2026-12-26`. The SHA-256 pins for all seven inputs are in `verify.py` and `receipt.json`. The receipt also records the three executed scripts' SHA-256 values. The verifier imports only its two sibling modules and the Python standard library. It does not call the project's code.

From this folder, the executed Python 3.14.3 commands were

```sh
<HOME>/.local/share/mise/installs/python/3.14.3/bin/python3 -B -S verify.py > receipt.json
<HOME>/.local/share/mise/installs/python/3.14.3/bin/python3 -B -S verify.py | cmp - receipt.json
shasum -a 256 *.py receipt.json
```

For a read-only replay use the second and third commands. Keep assertions enabled. The two runs on 2026-12-26 at 20:33:27–20:33:32 UTC agreed byte for byte. The receipt SHA-256 is `5c48047fdc849b36433d3a8ff72e361e6c9fcddb3f3ba014a816c26954710fae`.
