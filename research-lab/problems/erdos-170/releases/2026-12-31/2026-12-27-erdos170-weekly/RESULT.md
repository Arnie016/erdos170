# Erdős #170 weekly run, 27 Dec 2026 (scheduled 18:37 UTC)

## 1. Strongest conclusion

**Rectangle 10 of Castro Puertas v2's 182 now closes exactly at R = 6091/2500 = 2.4364, with only the two published moments.**
- One re-optimised separator for the all-ones leaf is enough.
- It is the second rectangle certified at this R, after rectangle 53 (23 Dec). It is the first to need **no extra moments and no cell cover**.
- This is one rectangle, not a new bound. The bracket is unchanged: 2.43625 < ρ < 2.4367766378021, where the right-hand side is conditional on the cited transfer theorem.

**The sampled map is the other headline.** With the published coefficients, none of 24 rectangles closes at 2.4364.
- Those 24 are 17 new today plus 7 from 23 Dec.
- The all-ones leaf fails in all 24. In total, 93 of 596 leaves fail, always at the deep all-ones end of the tree.
- Re-optimising rescued 4 of 4 non-all-ones failures tried (rectangles 0, 30, 70), and 1 of 4 all-ones failures (rectangle 10).

**Integrity.** All hashed files in the seven newest folders check OK (777 files).
- The rectangle-53 certificate replayed in full, the first full replay since 23 Dec:
  - 78 of 78 trees WHOLE TREE OK;
  - the 100-cell exact cover PASS;
  - 7 of 7 negative controls rejected.
- It is the same program on a fresh copy, so this is a determinism check, not an independent proof.

## 2. The construction

Rectangle 10 of `data.json` (sha256 `6b306a95…7257`) has moment box lo = (0.37450, −0.00200), 27 windows and a 32-leaf prefix tree. At R = 6091/2500:

1. **Windows.** Caps come from `recert.py` (23 Dec, unmodified): float LP suprema × 1.02, rounded up to integers. The integer caps and ρ values are saved in `data/recert-10-6091_2500.json`. The authors' `rules.root` then checks each cap exactly: β and γ by `box.disk`, the strip by `box.pos`, plus the Rouché, contraction and inverse-motion conditions. All 27 windows pass.
2. **31 leaves** pass the authors' exact `branch()` with their **published** separators. Minimum slack 503906·10⁻⁹ (leaf 1²¹0).
3. **The all-ones leaf (1²⁷)** fails with its published separator (exact slack 0).
   - `leafopt.run` was re-run on a 401 mark × 900 lag grid (fine check 1001 × 1000). It gives float margins 8.9e-5 (coarse) and 4.8e-5 (fine), and **exact integer slack 21361·10⁻⁹**.
   - On the default 201 × 450 grid the same LP gave −2.3e-5 on the fine check. The violation sat between grid points.
   - Saved separator: `data/leaf10-R6091_2500-111111111111111111111111111.json`.
4. **Tree.** The 32 words are prefix-free, all begin with 1, and have Kraft sum exactly 1/2. So they cover every sign word beginning with 1, which is the paper's completeness test.
5. **Negative controls**, 5 of 5 rejected:
   - the all-ones leaf at 4× its slack;
   - its first coefficient negated;
   - all its coefficients zeroed;
   - the published all-ones separator;
   - the tree without the all-ones leaf.

`programs/verify_rect10.py` checks items 1–5 in a fresh process. It exits 0; see `logs/verify-rect10.log`.

**What this certificate is.** It certifies rectangle 10 under the paper's per-rectangle criterion, with the R line of `control.py` set to 6091/2500. Everything rests on the authors' enclosure modules (`control`, `rules`, `balls`, `dual`). There is no independent second implementation; this is the same standard as the rectangle-53 result.

## 3. The sampled map (stage A1)

Method: `recert.py`, unmodified, with inflation 1.02. Control: rectangle 181 rerun today is identical to the 23 Dec saved JSON. With the script default 1.03 the caps differ by 1% but the pass/fail pattern is the same.

| rect | windows | windows failing Lemma 3 | leaves | pass | failing leaves (shallowest depth / windows) |
|---|---|---|---|---|---|
| 0 | 16 | – | 21 | 19 | 2 (16/16) |
| **10** | 27 | – | 32 | 31 | 1, all-ones only (27/27); **rescued** |
| 20 | 26 | 24, 25 | 31 | 25 | 6 (21/26) |
| 30 | 27 | – | 32 | 29 | 3 (22/27) |
| 40 | 24 | 22, 23 | 29 | 24 | 5 (20/24) |
| 50 | 18 | 17 | 23 | 19 | 4 (16/18) |
| 52 | 20 | 19 | 25 | 21 | 4 (15/20) |
| 53 | 21 | 20 | 26 | 20 | 6 (16/21) |
| 54 | 21 | 20 | 26 | 20 | 6 (16/21) |
| 60 | 17 | 16 | 22 | 19 | 3 (15/17) |
| 70 | 27 | – | 32 | 30 | 2 (21/27) |
| 80 | 27 | 25, 26 | 32 | 27 | 5 (24/27) |
| 90 | 22 | 21 | 27 | 23 | 4 (20/22) |
| 100 | 22 | 21 | 27 | 24 | 3 (20/22) |
| 110 | 21 | 20 | 26 | 20 | 6 (17/21) |
| 120 | 19 | 18 | 24 | 20 | 4 (17/19) |
| 125 | 21 | 20 | 26 | 21 | 5 (18/21) |
| 130 | 20 | 19 | 25 | 19 | 6 (16/20) |
| 140 | 16 | 15 | 22 | 19 | 3 (15/16) |
| 150 | 16 | 15 | 22 | 19 | 3 (15/16) |
| 160 | 13 | 12 | 19 | 15 | 4 (13/13) |
| 170 | 13 | 12 | 19 | 15 | 4 (13/13) |
| 180 | 9 | – | 14 | 12 | 2 (9/9) |
| 181 | 9 | 8 | 14 | 12 | 2 (9/9) |

Rows 0, 40, 53, 90, 125, 140 and 181 are from the 23 Dec sample (weekly-b logs). The other 17 rows ran today.

**Pattern.**
- Five rectangles (0, 10, 30, 70, 180) lose no window to Lemma 3. Their failures are in the separator alone.
- The other 19 lose their deepest one or two windows to the Lemma 3 root check at the larger R. The leaves using those windows then fail by construction (slack `None`), and re-optimising the separator cannot rescue them. Those rectangles need deeper or re-centred windows, or extra moments as in rectangle 53.

**Re-optimisation** (`programs/reopt_rect.py`, a parameterised copy of the 23 Dec `reopt_stubborn.py`), exact integer slacks in units of 10⁻⁹:
- rect 0, leaf 1¹⁵0: 2171875;
- rect 30, leaf 1²¹0: 613281;
- rect 30, leaf 1²⁴0: 154296;
- rect 70, leaf 1²⁰0: 1414062;
- rect 10, all-ones: 21361 on the fine grid.

Rectangles 0 and 30: the all-ones LP returns margin exactly 0 on both grids, so it found no two-moment separator. Rectangle 70, all-ones: margin 0 on the default grid; the fine-grid run hit its 400 s limit and is **inconclusive**.

So after this run:
- **rectangles 0 and 30** each need only the all-ones leaf;
- **rectangle 70** needs only its all-ones leaf; its fine-grid LP is still open.

## 4. Failed or inconclusive attempts (exact statements)

- Rect 0, all-ones leaf 1¹⁶: no separator. LP margin 0.000 at 201×450 and at 401×900.
- Rect 30, all-ones leaf 1²⁷: no separator. LP margin 0.000 at both grids.
- Rect 70, all-ones leaf 1²⁷: margin 0.000 at 201×450; the 401×900 run timed out after 400 s.
- Rect 10, all-ones leaf at 201×450: coarse +9.04e-5, fine −2.34e-5, so the exact test was not attempted. Fixed by the finer grid.
- T1 (finite transfer) was not attempted. See §7 for why.

## 5. Replay

Python 3 with numpy, scipy, highspy and mpmath. The cloud copy used Python 3.13.

```bash
bash programs/setup_paths.sh inputs/sibling-bundle.tar.gz   # recreates the hard-coded /home/claude/w23 paths
cd /home/claude/w23/programs && export HEX_R=6091/2500 OPENBLAS_NUM_THREADS=1
python3 -B <this folder>/programs/verify_rect10.py /home/claude/w23/logs/recert-10-6091_2500.json \
        /home/claude/w23/data/leaf10-R6091_2500-111111111111111111111111111.json        # rect 10, ~5 min, exit 0
python3 -B recert.py 10 1.02                                    # regenerate the caps and the 31-leaf pass (~4 min)
NM=401 NL=900 python3 -B reopt_rect_grid.py 10 111111111111111111111111111             # regenerate the leaf (~100 s)
bash <this folder>/programs/map_sample.sh 10 20 30 …            # the map rows
python3 <this folder>/programs/map_summary.py <this folder>/logs/recert-*.log <this folder>/logs/dec23-sample/recert-*.log
bash <this folder>/programs/replay_all_trees.sh /home/claude/w/runs/2026-12-23-erdos170-allones-cells <outdir>   # rect 53, 78 trees, ~40 min on 2 cores
```

`inputs/sibling-bundle.tar.gz` (sha256 `e0fc7a2f…086f`) is a byte copy of the five sibling folders these programs read. No existing run folder was modified.

## 6. The one remaining lemma that would most change the answer

**A separator for the all-ones leaf under two moments, in rectangles whose windows all survive Lemma 3.**
- Today's evidence: 1 of 4 such rectangles has one (rect 10). Two have provably zero LP margin at both grids (0 and 30), and one is open (70).
- If most rectangles fall in the other class (19 of 24 lose deep windows to Lemma 3), the decisive question becomes whether re-centred or added windows restore Lemma 3 at 2.4364 without extra moments.
- If they do not, the cost is about one rectangle-53-sized job (about 1 h on 8 cores) per hard rectangle, which is roughly 180 hours of 8-core time. That would run locally at $0, but slowly.

## 7. Claim table

| Claim | Label |
|---|---|
| Rectangle 10 closes at R = 6091/2500 (windows, 32 leaves, tree completeness, controls) | exact computation (authors' modules, R line changed), given the paper's per-rectangle criterion; ordinary proof for the criterion's use; no Lean, no human review |
| Rectangle 53 certificate replays (78/78 trees, cover PASS, 7/7 controls) | exact computation; same program, determinism replay |
| SHA256SUMS of 7 newest folders, 777 files OK | exact computation |
| Map table: pass/fail of published leaves in 24 rectangles | exact computation (integer `branch()` and `root()`); caps proposed by float LP, then exactly checked |
| Rescued leaves in rectangles 0, 30, 70 | exact computation |
| "No two-moment separator" for the all-ones leaves of 0 and 30 | numerics (float LP margin 0); not a proof of nonexistence |
| The Lemma 3 / separator split in the failure pattern, and the cost projection | heuristic |
| Bracket 2.43625 < ρ < 2.4367766378021 | cited (Castro Puertas v2; our 13 Dec B* port), upper side conditional on the ARR / Eriksson transfer |
| Frontier unchanged | cited: tracker HEAD 3a1c465 (27 Dec) adds [Du2026-1c-LB] (Lean, +1.6e-40) and [Yam2026-1c79] (+2.6e-44) to C_1c lower, both in the one-spike family; no sparse-ruler or B* row; no newer sparse-ruler lower bound found by web search (standard search, not exhaustive) |

**Not claimed:** any new bound on ρ or c; anything about the other 158 untested rectangles; an independent implementation.

**Why T2 and not T1:**
- T0 is done (13 Dec).
- The mark-level T1 discretizations are dead (21 Dec). The 23 Dec transfer audit found that the cited transfers' rulers are astronomically large, so a finite test of that mechanism is infeasible at N ≤ 1e7.
- The lower-bound map is item 1 owed for ρ > 2.4364 (allones-cells PROOF-OBLIGATIONS).
