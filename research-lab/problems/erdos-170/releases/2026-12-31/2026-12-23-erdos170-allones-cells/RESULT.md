# Erdős #170: rectangle 53 at R = 6091/2500 = 2.4364, every cell certified (23 Dec 2026, SGT evening)

**Rectangle 53 of the 182 now has a complete exact certificate at R = 2.4364.** This is one rectangle, not a new bound. The bracket is unchanged: 2.43625 < ρ < 2.4367766378021 (upper side conditional on the transfer theorem).

## What was asked
The milestone in the notes: certify the all-ones leaf in the 74 remaining cells of the exact cover, and recheck the other leaves if window parameters change. The windows are re-centred in each cell, so they did change, and the other leaves were run too.

## Result
| Part of the 10 × 10 cover (E h42 × E h65) | Cells | Evidence |
|---|---|---|
| Proved empty | 25 | exact, `2026-12-23-erdos170-exact-cover` (replayed today, PASS) |
| Centre cell (4,4) | 1 | exact, whole tree this morning; repeated here with new windows |
| All-ones leaf passes on the whole cell | 71 | exact, this folder |
| All-ones leaf fails on the whole cell, passes on both halves in E h137 | 3 | exact, this folder: cells 5-4, 6-3, 6-4 |

- The other leaves of the published prefix tree also pass in all 78 pieces: 1946 leaves. 1924 passed with the centre cell's saved coefficients, and 22 needed a new linear program.
- Four cells (2-8, 3-7, 3-8, 4-7) have 20 valid windows rather than 21. Their tree is cut at depth 20 and still covers every sign word.

## How thin it is
All-ones slack, in units of 1e-9, for the pieces closest to failing: 5-3 has 2430, 5-5 has 6326, 6-4 (upper half) 6689, 6-3 (upper half) 9583, 6-5 11091. The centre cell has 36189 (this morning: 37376) and the median piece about 229 000. A positive integer slack is a pass however small, but cells 5-3 and 5-5 leave little room for a larger R with this partition.

## Checks
| Check | Outcome |
|---|---|
| Control: centre cell redone from scratch | PASS, float margin 4.258e-5 against 4.246e-5 this morning |
| Separate re-check of saved pieces from their integers, no linear program for the separator | 79 of 79 pass (includes one extra test piece) |
| Separate re-check of whole trees, including that the leaves cover all sign words | 78 of 78 pass (48 on the Mac, 30 in the cloud) |
| Pieces tile each split cell's certified E h137 range | 3 of 3, no gaps |
| Damaged leaf certificates (raised slack, reduced cap, flipped sign, widened cell) | 12 of 12 rejected; 3 of 3 untouched copies accepted |
| Damaged trees (missing leaf, overlapping leaf, raised slack) | 9 of 9 rejected; 3 of 3 untouched copies accepted |
| Plain-fraction re-check of the thinnest cell, 5-3 (earlier `spot_cell.py`, no packed arithmetic) | PASS at 34 mark controls × 2447 lag columns; 8 more used the direct test |
| Four cells computed on both the Mac and the cloud (2-8, 4-3, 4-6, 4-7) | both pass, slacks within 1% |

## What failed or needed repair
- Whole cells 5-4, 6-3 and 6-4 have positive float margins (2.5e-6 to 5.8e-6) but fail the exact test. Their JSON files are kept with status LEAF_FAILS_EXACT.
- Six pieces had a window that narrowly missed its cap; slightly larger caps (2% to 40%) fixed all of them, exactly checked.
- The warm-started solver stalled on four cells. A time limit with an interior-point fallback fixed that. It affects proposals only, not acceptance.

## Limits
- All exact positivity rests on the authors' own enclosure modules (`control`, `rules`, `balls`) with the R line changed, plus `BoxK` for the extra moments. The re-checks here reuse those modules. There is **no independent second implementation**.
- Nothing here touches the other 181 rectangles. Six others sampled this morning (0, 40, 90, 125, 140, 181) all lose leaves at 2.4364 with the published coefficients.
- No C1/C2 code from the afternoon session was used, and its export has not been checked yet.

## Cost
About an hour from start to certificates, on 4 cloud cores and 4 cores of the Mac's virtual machine. Spend: $0. Nothing published or sent.

## Replay (Python 3 with numpy, scipy, highspy, mpmath; run inside `programs/`, beside the sibling run folders)
```bash
python3 -B verify_cells.py                         # every saved piece, then coverage (~20 min on one core; --part K N splits it)
python3 -B tree_piece.py ../cells/cell-5-3.json --verify ../trees/tree-5-3.json
python3 -B tree_all.py "$(cd .. && pwd)" verify $(ls ../trees | sed 's/^tree-//; s/.json$//')
python3 -B summary.py                              # table and the 25 + 75 = 100 coverage line
python3 -B corrupt_test.py ../cells/cell-5-3.json; python3 -B corrupt_tree_test.py 5-3
python3 -B allones_cell.py 5 3 --out /tmp          # redo one cell from scratch
```
