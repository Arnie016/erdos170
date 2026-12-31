# Erdős #170 — 23 Dec 2026 (SGT), run b: why the all-ones branch fails at 2.4364, a verified witness, and the first exact cell at 2.4364

**What ran.** A user-directed continuation of the 23 Dec session, following Arnav's four priorities. Model as reported to me during this run: Claude Fable 5.2 (`claude-fable-5-2`); earlier parts of the same session ran as Opus 5.6 and Opus 5.5. One delegated sub-agent (same session) did the transfer audit; it is not an independent reviewer. Spend $0, no rented compute. Nothing was published, pushed, posted or sent. No earlier folder was modified.

**No new bound on ρ is claimed.** The bracket is unchanged: 2.43625 < ρ < 2.4367766378021 (right side through the transfer theorem).

## 1. Strongest conclusions

1. **One complete cell is exactly certified at R = 6091/2500 = 2.4364.** (Exact computation.)
   - Cell: rectangle 53 of the published cover, intersected with E h₄₂ ∈ [0.213485947, 0.231238831] and E h₆₅ ∈ [0.103072576, 0.112119104]. Here h_ω is the paper's moment function (5) at a new frequency ω.
   - All 21 windows pass the exact Lemma 3 and cap checks. In the published two-moment cell, window 20 fails them at this R.
   - All 26 leaves of the published prefix tree pass the exact integer separator test, covering all 1 048 576 factor-sign words. The all-ones leaf passes with slack 3.7·10⁻⁵ (`logs/cell4-tree.log`).
   - With a third extra moment (E h₁₃₇), the all-ones leaf passes with slack 7.9·10⁻⁵ (`logs/exact-cell5.log`).
   - Five further cells of the same rectangle have an all-ones leaf that passes exactly (§3.3); their other leaves were not run.
   - This is one complete cell out of about 76 non-empty ones for this rectangle, and one rectangle out of 182. It is a milestone for the method, not a bound.
2. **Three of the five stubborn leaves also pass in the published two-moment cell at 2.4364** after re-optimization: 1¹⁷0, 1¹⁸0 and 1¹⁹0, with exact slacks 1.38·10⁻³, 6.2·10⁻⁴ and 9.5·10⁻⁵ (authors' code, only the R line changed). That makes 24 of 26 leaves. The other two (1²⁰0 and 1²¹) need window 20 and cannot exist in a two-moment cell.
3. **The all-ones failure in the two-moment cell is real, not numerical.** (Exact evaluation at 50 digits of a witness found by linear programming.)
   - The witness is a probability on 97 (mark, law) pairs over 67 marks. Every law lies strictly inside rectangle 53.
   - For each of the 81 coefficient blocks of the separator family (17), with the exact price |C|·D·√σ, the witness's weighted gain is at most its weighted cost, up to 4.5·10⁻¹⁴.
   - Consequence: any separator of that family (all-ones prefix, 20 windows with these parameters, features slack/6/14) has margin ≤ 4.5·10⁻¹⁴ × (sum of coefficient norms). Replay: `programs/verify_witness.py`, which needs only mpmath.
   - Shape of the witness: mass 0.402 on marks within 0.01 of 0, none in (0.02, 0.2), and 0.598 spread over [0.2, 1]. That is the shape of the best known feasible measure (atom 0.401 at 0, density on [0.16, 1]). The relaxation cannot tell this pseudo-solution from a real one.
   - Scaling all error terms by 0.9 still gives optimum 0. At 0.8 and 0.7 the solver stalled with a positive running bound, so the threshold is not determined.
4. **The method itself is not the obstacle; the second-order error term is.** (Numerics.)
   - With no error terms and a single law, the all-ones separator has positive margin with 21 windows: 3.2·10⁻⁴ at 2.4364, 3.1·10⁻⁴ at 2.4365, 3.0·10⁻⁴ at 2.4366 (single-atom law at the centre of rectangle 53).
   - For the most dangerous family I could build (laws shaped like the excess of the best known feasible measure), the minimum is 2.2·10⁻⁴ at 2.4364, 1.6·10⁻⁴ at 2.4365, 9.0·10⁻⁵ at 2.4366 and 2.8·10⁻⁵ at 2.4367. It tends to 0 only as R → B\* ≈ 2.43678.
   - The published design loses ≈ 3·10⁻⁴ of that to errors: its all-ones margin at 2.43625 is only 2.9·10⁻⁵ in the same normalization. The loss is the quadratic term of the zero displacement, of size cap² per window.
   - **The caps are intrinsic to two-moment conditioning.** Shrinking rectangle 53 to a single point lowers them by only 5–12% (window 5: 0.044 → 0.040; window 9: 0.084 → 0.076). Refining the published cover cannot help.
5. **Adaptive frequency selection: condition on more moments, each near the windows it should pin.** (Numerics, then exact in the certified cells.)
   - One extra moment at ω ≈ 40–45 cuts the caps of windows 4–7 by up to 3×. One at ω ≈ 65 cuts windows 8–12 by up to 2.8×, and one at ω ≈ 137 cuts windows 13–20 by 1.4–5×.
   - With h₄₂ and h₆₅ slabs (10% of range each) the caps of windows 0–9 fall to 0.005–0.029 and the all-ones separator reappears at 2.4364.
   - Of seven (h₄₂, h₆₅) cells of rectangle 53 tried, six have an all-ones leaf that passes exactly (slacks 3.7·10⁻⁵ to 5.2·10⁻⁴). The seventh has no separator with two extra moments; with h₁₃₇ as well it passes exactly with slack 2.1·10⁻⁵ (§3.3).
6. **Windows 23–30 are not the main lever.** (Numerics.)
   - In every solved instance the coefficients on windows beyond the twelfth are under 0.5% of the budget.
   - Deep windows do help once pinned: adding h₁₃₇ (windows 13–20) doubled the centre-cell margin, from 4.2·10⁻⁵ to 8.0·10⁻⁵.
   - Without pinning, windows from 20 on fail Lemma 3 outright. The error-free problem says windows 22–30 are worth at most about +30% (3.2·10⁻⁴ → 4.3·10⁻⁴).
   - I did not run windows 23–30; a test needs a further moment near ω ≈ 160.
7. **Transfer audit (delegated sub-agent): no gap found in the forward transfer ρ ≤ B\*.** (Ordinary proof re-derived by the sub-agent; exact small-instance checks; Lean read, not compiled.)
   - Mechanism: sample a base set at multiplicity q, then remove the q-fold redundancy with subspace fibres over F_q. Each distance row gets q+1 disjoint base pairs whose fibres cover a pencil of hyperplanes, so redundancy is 1 + 1/q. Then fold coordinates with carry-synchronized digits and repair the bad bands at cost O(√(e·N)).
   - This is consistent with Chen–Gu (only the base is sampled independently) and with our 21 Dec finding that a near-exact tiling is needed.
   - I re-derived the covering step myself: a functional on a 2-dimensional image vanishes on some line, so the q+1 hyperplanes cover everything.
   - Our measure meets every hypothesis, so conditional on our certificate ρ ≤ 2.4367766378….
   - Caveats: no peer review; neither Lean project was compiled; the rulers are astronomically large (log₁₀log₁₀N ≥ 143 with the proof's constants), so no numerical experiment can test the cost. Full report: `transfer-audit/REPORT.md`.

## 2. What was verified, and how independently

| item | check | result |
|---|---|---|
| `BoxK`, my K-slope version of the authors' `Box` (same packed-digit acceptance test; slopes proposed by an untrusted float linear program) | run with K = 2 against the authors' `Box` on the same windows and leaves | identical exact slacks, 95 214 and 1 382 812 (`programs/validate_boxk.py`) |
| `BoxK` packing | 200 random vectors, K = 4, 2447 columns: packed test vs plain integers; 11 negative controls | PASS (`programs/boxk_selftest.py`) |
| all-ones leaf, 4-moment cell | literal re-check adapted from the authors' `spot.py`: 104 mark controls × 2447 lag columns, every raw column recomputed with Fractions, then the 4 slopes applied literally | PASS; smallest corrected entry 8.3·10⁻⁷ (`logs/spot-cell4.log`) |
| witness | standalone mpmath script, 50 digits, reading only the JSON | PASS (`logs/verify-witness-exactprice-paper.log`) |
| short spans at R = 6091/2500 | exact Fractions; ceiling 23/10000 in place of the paper's 9/4000 | PASS; reproduces the paper's numbers at 1949/800 (`programs/short_spans_R.py`) |

Not independent: the exact leaf and window checks use the authors' integer modules (`rules.py`, `control.py`, `balls.py`). I did not write a second implementation of the enclosures.

## 3. Numbers

### 3.1 Error-free all-ones margins (`logs/ideal-single-atom.log`, `logs/landscape-shape.log`)
Normalization: the coefficient norms sum to 1.

| R | single-atom law at rectangle 53's centre, n = 12 / 16 / 21 / 30 / 45 | excess-shaped family, minimum over its scale, n = 21 |
|---|---|---|
| 2.43625 | 1.3e-4 / 2.8e-4 / 3.4e-4 / ≈4.3e-4 / 5.1e-4 | — |
| 2.4364 | 5.3e-5 / 2.2e-4 / 3.2e-4 / ≈4.3e-4 / 5.0e-4 | 2.2e-4 (σ ≈ 0.15) |
| 2.4365 | 7.0e-6 / 1.9e-4 / 3.1e-4 / — / 5.0e-4 | 1.6e-4 |
| 2.4366 | 0 / 1.7e-4 / 3.0e-4 / — / 4.9e-4 | 9.0e-5 |
| 2.4367 | — | 2.8e-5 |

The dual of this problem is a pseudo-solution: an atom of weight ≈ 0.40 at mark 0 plus a comb on [0.2, 1] that gets finer as windows are added.

### 3.2 Caps (zero-displacement uncertainty) at R = 2.4364, rectangle 53 (`logs/capscale-*.log`, `logs/thirdscan-*.log`)

| conditioning | windows 0–4 | windows 5–9 | windows 10–14 | windows 15–20 |
|---|---|---|---|---|
| two moments, published rectangle | .006 .009 .007 .017 .034 | .044 .045 .033 .046 .084 | .12 .16 .19 .22 .24 | .26 .28 .32 .38 .44 fail |
| two moments fixed exactly (rectangle shrunk to a point) | .006 .008 .006 .015 .030 | .040 .040 .029 .041 .076 | .11 .15 .18 .21 .23 | .25 .26 .29 .35 .41 fail |
| + h₄₂, h₆₅ slabs (centre cell) | .005 .006 .006 .009 .011 | .011 .015 .018 .019 .029 | .059 .10 .14 .18 .21 | .23 .24 .26 .28 .31 .35 |
| + h₁₃₇ slab as well | .005 .006 .006 .009 .011 | .011 .015 .018 .019 .028 | .052 .082 .11 .12 .13 | .14 .14 .13 .12 .095 .071 |

The error term per window is about cap² (the paper's b₂). Summed over windows 3–9 it is 1.4·10⁻² with two moments and about 2·10⁻³ in the 4-moment cell.

### 3.3 All-ones leaf by cell, R = 2.4364, features slack/6/14

Positions are given as fractions of the feasible range of each extra moment (the h₆₅ range is taken after fixing the h₄₂ slab); every slab is 10% of its range wide. Exact bounds are in each `data/*.exact.json`.

| cell of rectangle 53 | windows | float margin | exact integer slack |
|---|---|---|---|
| published two-moment rectangle | 20 valid | 0 (verified witness) | — |
| h₄₂ 50%, h₆₅ 50% (centre) | 21 | 4.2e-5 | **3.7e-5 PASS**; whole tree 26/26 PASS |
| centre + h₁₃₇ 50% | 21 | 8.0e-5 | **7.9e-5 PASS** |
| h₄₂ 15%, h₆₅ 20% | 21 | 5.3e-4 | **5.2e-4 PASS** |
| h₄₂ 85%, h₆₅ 80% | 21 | 1.8e-4 | **1.8e-4 PASS** |
| h₄₂ 50%, h₆₅ 10% | 21 | 2.9e-4 | **2.8e-4 PASS** |
| h₄₂ 50%, h₆₅ 90% | 20 (prefix leaf 1²⁰) | 3.0e-4 | **2.9e-4 PASS** |
| h₄₂ 35%, h₆₅ 50% | 21 | 2.1e-4 | **2.0e-4 PASS** |
| h₄₂ 65%, h₆₅ 50% | 21 | **0: no separator** | — |
| h₄₂ 65%, h₆₅ 50% + h₁₃₇ 50% | 21 | 2.5e-5 | **2.1e-5 PASS** |

So seven cells with two extra moments were tried: six pass exactly, and one has no all-ones separator until the third extra moment is added; it then passes exactly, with a thin slack of 2.1·10⁻⁵. Only the centre cell had its whole tree checked; the other rows are the all-ones leaf alone.

### 3.4 Size of a full certificate (estimate, `logs/cellcount.log`)
- Rectangle 53 with 10 slabs per extra moment: 76 non-empty (h₄₂, h₆₅) cells, or 533 with h₁₃₇ as well. With 5 slabs: 22 and 88.
- One cell cost about 31 CPU-minutes here for windows plus all 26 leaves; the all-ones linear program is most of it and is not yet tuned.
- So roughly 40–70 CPU-hours per rectangle that needs the extra moments, more where the third extra moment is needed.
- How many of the 182 rectangles need them at 2.4364 is not known. §3.5 suggests it may be most of them.

### 3.5 A first look at other rectangles (`logs/recert-sample-R6091_2500.log`, `logs/rect181-allones.log`)
Published coefficients, caps re-derived, exact test at R = 6091/2500, two-moment cells:

| rectangle | windows failing (published centres) | leaves passing with published coefficients |
|---|---|---|
| 0 | none | 19 of 21 |
| 40 | 22, 23 | 24 of 29 |
| 90 | 21 | 23 of 27 |
| 125 | 20 | 21 of 26 |
| 140 | 15 | 19 of 22 |
| 181 | 8 (valid once re-centred) | 12 of 14 |

- In all six, the failing leaves sit at the all-ones end of the tree.
- Rectangle 181 has only 9 windows. Re-optimizing its all-ones leaf with every first-order feature gives no usable separator (optimistic bound 4.7·10⁻⁶, conservative 0). So re-optimization alone does not rescue it; it needs more windows or extra moments.
- I did not re-optimize the other five.

## 4. Replay

```bash
# needs python3 with numpy, scipy, mpmath; paths at the top of lawlp.load / int_slack.load / exact_cell.py point to the Hexagon v2 data.json
python3 programs/verify_witness.py data/witness-exactprice-R6091_2500-n20-paper.json      # 50-digit witness check (mpmath only)
python3 programs/short_spans_R.py                                                          # exact short-span lemma at 6091/2500
python3 programs/boxk_selftest.py
HEX_R=6091/2500 python3 programs/validate_boxk.py 20 11111111111111111110 111111111111111110
HEX_R=6091/2500 python3 programs/reopt_stubborn.py 111111111111111110 1111111111111111110 11111111111111111110
python3 programs/ideal.py; python3 programs/landscape.py shape 2.4364 2.4365 2.4366 2.4367
python3 programs/capscale.py 6091/2500; python3 programs/thirdscan.py 6091/2500 13
python3 programs/cell4.py 6091/2500 21 paper 42:0.5:0.1 65:0.5:0.1                         # float all-ones separator in the cell (~18 min)
HEX_R=6091/2500 python3 programs/exact_cell.py data/cell4-6091_2500-n21-paper-42-0.5-0.1_65-0.5-0.1.npy   # exact (~3 min)
HEX_R=6091/2500 python3 programs/cell_tree.py  data/cell4-6091_2500-n21-paper-42-0.5-0.1_65-0.5-0.1.npy   # all 26 leaves (~31 min)
HEX_R=6091/2500 python3 programs/spot_cell.py  data/cell4-6091_2500-n21-paper-42-0.5-0.1_65-0.5-0.1.exact.json 20
python3 programs/witness_exact.py 6091/2500 21 paper                                       # regenerates the witness (float LP)
```

`programs/hexmod/` holds the authors' five integer modules (only the R line of `control.py` differs) plus my `boxk.py`.

## 5. The one remaining lemma that would most change the answer

**A complete multi-moment cover at 2.4364.** For every rectangle of the published cover, find finitely many closed boxes in the extra moments (E h₄₂, E h₆₅, and E h₁₃₇ where needed) that cover every possible value, with an exactly certified window family and prefix tree in each box.

- Why it is now plausible: one cell is done exactly; six of seven sampled cells have an exact all-ones pass with two extra moments; the error-free margin is 2–3·10⁻⁴ everywhere I looked.
- Why it is still hard: margins are thin near the centre (3.7·10⁻⁵, and one neighbouring cell fails outright with two extra moments), so part of each rectangle needs the third extra moment or narrower slabs; empty boxes must be certified too; and the count is in the thousands of cells.
- What would kill it: a cell whose all-ones leaf has no separator however the extra moments are refined. The witness tool finds such cells and says why.
- Beyond 2.4364: the error-free margin halves by 2.4366 and is 10× smaller at 2.4367, so this method runs out near 2.4366 unless the second-order error is handled analytically.

## 6. Failed or inconclusive attempts (exact statements)
- **Subdividing the published rectangles.** Shrinking rectangle 53 (down to a point) lowers the caps by only 5–12%. Refining the published two-moment cover is useless.
- **All first-order features.** At 2.43625 with stored windows, using every window's predictor as a feature raises the all-ones bound only from 3.0·10⁻⁵ to 3.8·10⁻⁵ (coarse grid; that run was stopped before the fine check). With 12 windows and all features there is no separator at all.
- **16 windows in the 4-moment cell.** No separator; 21 windows are needed there.
- **Chord price and per-mark tangent iterations** for the witness did not settle. The cutting-plane method over explicit laws with the exact price did.
- **Error scaling.** ×0.9: no separator. ×0.8 and ×0.7: the solver stalled with a positive running bound (7.3·10⁻⁵ after three rounds at ×0.7); inconclusive.
- **Windows 23–30.** Not run (see conclusion 6).
- **Lean.** Nothing was compiled, by me or the sub-agent.

## 7. Time and compute
- About 3 h 40 min of wall time for this run (22 Dec 23:04 UTC → 23 Dec 02:45 UTC), including 44 minutes for the transfer audit.
- Two cloud CPU cores. Roughly 4 CPU-hours of linear programs and exact checks.
