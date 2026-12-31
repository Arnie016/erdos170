# Erdős #170 at 2.4364

[Open the interactive map](map/index.html) · [182-row CSV](map/rectangles.csv) · [Mathematical argument](PROOF.md) · [Audit totals](logs/summary.json)

**19 of 182 rectangles are accounted for locally. 163 remain open.** The lower bound has not moved. The trial is a controlled test at squared mass 6091/2500. The earlier [Codex thread]([private reference omitted]) and the December 23 run folders hold the baseline.

## How close is the estimate?

The [Castro Puertas v2 manuscript](https://hexagonmath.org/2612.03517v2) reports **2.43625 < c² < 2.436776637802093** for the restricted sparse ruler constant. The upper side uses the [forward transfer preprint](https://airr.science/papers/ARR-2026-3Y19VD63TP8SHBP5/). The local December 23 audit reports a complete replay of the lower certificate with the author's software. This analysis uses the slightly rounded-up comparison in v2. It makes no claim about priority or the latest world record.

The width is 0.000526637802093 in squared units. The corresponding endpoints for c are approximately 1.56084912788 and 1.56101782110, separated by about 0.01081% of the lower endpoint. A complete lower proof at 2.4364 would remove 28.4826% of the squared gap. Measuring the remaining work by that percentage, the polygon's area or a count of rectangles would be misleading.

## What was checked

All IDs are zero based. The categories below are disjoint.

| Result at 2.4364 | Count | Rectangles or evidence |
|---|---:|---|
| Excluded by two real Fourier inequalities | 6 | 63, 172, 178, 179, 180, 181 |
| Complete new trees using ordinary refits | 3 | 10, 13, 69 |
| Complete new trees after narrowing the box | 4 | 148, 152, 173, 175 |
| Complete new tree using the common mark distribution | 1 | 0 |
| Complete new trees combining smaller boxes and grouped coefficients | 4 | 64, 67, 68, 171 |
| Earlier subdivision in extra moments | 1 | 53, recorded on December 23 |
| Still need at least one zero window | 128 | Filter by “Needs windows” |
| All windows found, still need branch inequalities | 35 | Filter by “Needs branches” |

For the twelve new trees, the integer replay verifies 260 prefixes covering 201,437,696 sign strings summed over the individual rectangles. These strings repeat across rectangles. There is no global probability interpretation. For 53, [prior.py](prior.py) checks the archived structure of 25 recorded empty cells and 75 others split into 78 pieces, including the interval partitions and 1,946 companion leaves. This run relies on the archived inequality checks for those pieces.

The first pass kept each source center and derivative parameter, re-estimated the displacement caps and radii, and tested the original coefficients with a minimum margin of one unit in a billion. Of 3,737 windows, 3,554 passed. Of 4,684 prefixes, 3,958 passed, 370 failed the inequality check, and 356 required a missing window. No whole rectangle passed unchanged. The 183 missing radii all occurred near the end, with 139 last, 37 penultimate and seven third from last. “No radius” describes a failed numerical search. It gives no impossibility proof.

Further work used the 50 verified support inequalities, narrowed 18 of the 20 partially cut rectangles, and tried selected new coefficient fits. The other two already had complete replays on their original boxes. A second window test on 65, 145 and 168 verified all three missing disks. The additional inequalities made the difference in 145. Two sign tests remain open on each of the three. The run did not exhaust possible centers, subdivisions or coefficients.

## The tensor connection and the next test

Each bit chooses which Fourier factor vanishes at a zero. Separately, the same mark distribution must work across every lag group. The corresponding product has rank one on finite partitions. The [mathematical note](PROOF.md) derives linear tests from that restriction. The earlier 97-pair obstruction fails in every occupied group. The full tree passes in rectangle 0 with a grouped real-frequency term, and in four more clipped cases with adjustments for the first three vanishing modes.

| Rectangle | All-ones length | Accepted separator margin in units of 10⁻⁹ | Extra test |
|---|---:|---:|---|
| 0 | 16 | 11,980 | Real-frequency term, damaged controls rejected |
| 64 | 13 | 7,975 | Three additional modes |
| 67 | 13 | 1 | Larger proposal failed at control 730 |
| 68 | 12 | 29,852 | Three additional modes |
| 171 | 11 | 32,525 | Three additional modes |

The margin depends on the normalization of the particular inequality. The small value for 67 warrants special care. The group tests combine earlier enclosure machinery with new coefficients. [Literal scalar checks](literal.py) use signed integers and retain the original interval and slope dependencies. An independent proof review is outstanding.

**The all-ones word remains unresolved in every open rectangle.** In 15, 45, 70, 71, 72, 74, 75 and 177 it is the only remaining prefix. The strongest next experiment is **177**. Its all-ones word has length ten. A coarse estimate near 0.0000307 dropped below zero on a denser sample, then recovered to about 0.00000774 after refinement. The integer test still rejected the candidate at mark control 626, even for a requested margin of 10⁻⁹. See the [failed coefficients](rank-misses-clipped/177.json) and [search log](logs/rank-clip.log).

Refit against the actual 2,520 mark controls with the offending control active from the start. Use common lag groups for the three modes and compare the joint cost from the end of PROOF.md against the current cost. Retain the same windows for a fair comparison, then require the full tree replay. If the interval check still fails, try splitting only the retained area of 177 using the 42 and 65 moments from 53. This is a proposal for further work.

## Reading the data

- The interactive map is self-contained. The control at the bottom selects the eight cases with one pattern left. The arrows navigate the filtered list. Toggle the outline and zoom into small rectangles.
- The CSV and [JSON](map/survey.json) keep original padded endpoints. Area fractions use the physical square. The field `box` contains the outward-rounded narrowed box in billionths, ordered as low x, low y, high x, high y.
- `passed`, `blocked`, `rejected`, `windows_ok`, `bad_windows`, `pending_rejections` and `pending_blocked` refer to the initial box and subsequent fixed-box repairs. `open_words` is the unresolved list for the selected final route. A prefix can be blocked before its inequality is tested. `clip_grouped` flags the extra grouped modes in clipped boxes. The field `caps` gives the two tightened displacement bounds in billionths for the three last-window trials.
- `fixed/` holds all 182 initial results. `clipped/`, `repairs/`, `rank-leaves/`, `rank-clipped/`, `windows/` and `last/` hold follow-ups. The complete new receipts are in `replays/` and `replays-clipped/`. Only accepted rows from these routes contribute to the pass count.

## Reproduction

Run in this folder, with Python assertions enabled. The arithmetic of the two main cuts and the exported receipt audit run without external packages. The first command checks both inequalities without depending on any archived input.

```sh
python3 -I -B -S direct.py
python3 -I -B -S audit.py
```

The remaining checks use the existing local research archive. The archive path defaults to the directory below. A relocated copy must retain the same subdirectory layout. The source data SHA-256 is `6b306a958003e399eb33fd11f933c1a1d476145b262b5e15ff76d4dd41f87257`. The analysis used Python 3.14.3, NumPy 2.4.3, SciPy 1.17.1, HiGHS Python 1.15.1 and mpmath 1.3.0. The tree tools import the local December 23 verifier modules. Solver proposals do not decide acceptance.

```sh
export ERDOS_RUNS="$HOME/Documents/ChatGPT/math breakthroughs/runs"
P="$HOME/.local/share/mise/installs/python/3.14.3/bin/python3"
DATA="$ERDOS_RUNS/2026-12-23-erdos170-weekly/data/hexagon-2612.03517v2/anc/data.json"
"$P" -I -B -S direct.py "$DATA"
"$P" -B -S envelope.py --verify
"$P" -B -S rank.py
"$P" -B -S prior.py
"$P" -I -B -S "$ERDOS_RUNS/2026-12-23-erdos170-weekly-b/programs/short_spans_R.py"
"$P" -B rank_cert.py 0
"$P" -B try_last.py 145 65 168
"$P" -B replay.py 0 10 13 69
"$P" -B replay.py --clipped 64 67 68 148 152 171 173 175
"$P" -B literal.py 0 64 67 68 171
"$P" -B summarize.py > logs/summary.json
"$P" -I -B -S audit.py
```

The full replay rewrites local receipts and timing fields. To repeat the initial survey separately, use `survey.py --dir replication --seconds 9000` with the same Python. It skips completed entries. The generator uses a 450-point grid parameter, 24 angular proposals and 2% inflation, followed by integer validation. The screenshot checks are in [ui-check.cjs](ui-check.cjs) and use local Playwright and Chrome.

**Evidence boundary.** The checks are local, computational and unaudited. The v2 enclosure and zero-window code is shared. No formal proof, independent full implementation, publication, priority claim or human review is asserted. The archived December 23 inputs were read only.
