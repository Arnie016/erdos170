# Claim ledger
E = exact integer computation with the authors' modules plus BoxK. N = float only. P = short proof in text. R = reported elsewhere, not re-run here.

| # | Claim | Status | Where |
|---|---|---|---|
| A1 | In 71 of the 74 outstanding cells the all-ones leaf passes on the whole cell at R = 6091/2500 | E | `cells/`, `logs/verify-part*.log` |
| A2 | Cells 5-4, 6-3 and 6-4 fail whole, and pass on two halves in E h137 that tile the certified range | E | same |
| A3 | All other leaves of the prefix tree pass in all 78 pieces, with each piece's own windows | E | `trees/`, `logs/treecheck-*` |
| A4 | In every piece the leaves are prefix-free and cover all sign words beginning with 1 | E (count) | `tree_piece.py: complete` |
| A5 | 25 cells of the cover are empty, and the 100 cells cover rectangle 53 | E, earlier run, replayed today | `2026-12-23-erdos170-exact-cover` |
| A6 | A1 to A5 together certify rectangle 53 at R = 6091/2500 | P, given the paper's per-rectangle criterion and its extension to extra moments (weekly-b notes) | RESULT.md |
| A7 | Float margins and the size of the slack left for larger R | N | `cells-table.csv` |
| A8 | The afternoon session's C1/C2 comparisons and its rectangle 0, 53 and 181 runs | R | not checked, export not received |

**Not claimed:** any new lower bound for ρ; anything about the other 181 rectangles; an independent implementation.
