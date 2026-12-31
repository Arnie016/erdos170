# Erdős #170: rectangle 180 exact certificate, 28 December 2026

Target R = 6091/2500 = 2.4364. **A third original rectangle of Castro Puertas v2 closes at this target: rectangle 180, using only the two published moment coordinates.** This is a new local certificate, not a proof of the global bound, a new explicit finite ruler, or a priority claim.

## Construction

Source: Castro Puertas, Fourier zeros and the restricted sparse ruler constant, https://hexagonmath.org/2612.03517v2, data.json SHA-256 6b306a958003e399eb33fd11f933c1a1d476145b262b5e15ff76d4dd41f87257. Its analytic criterion conditions on two shared moment means. All integer coordinates in this report are scaled by 10^9. Original box [876500000,1002000000] x [751000000,876500000]. Parent caps are the Dec 27 weekly run's nine recomputed caps. Its failing leaves were 111111110 and 111111111. Our new separator for 111111110 passes at exact asserted margin 1703125. All 13 non-all-ones leaves now pass the parent check. The published all-ones separator fails and same-grid reoptimization gives zero float margin.

For the all-ones prefix alone, use four closed rectangles with midpoints 939250000 and 813750000. Right-hand cells use the original parent windows; left-hand cells use newly optimized caps, with adjustments 0,4,7 (slack and two law-dependent predictors, not additional conditioning moments).

| Cell i,j | lower | upper | root caps | exact margin (10^-9) |
|---|---|---|---|---:|
| 0,0 | 876500000,751000000 | 939250000,813750000 | child | 96191 |
| 0,1 | 876500000,813750000 | 939250000,876500000 | child | 24291 |
| 1,0 | 939250000,751000000 | 1002000000,813750000 | parent | 154296 |
| 1,1 | 939250000,813750000 | 1002000000,876500000 | parent | 135741 |

Why mixing caps is sound: fix any actual law in the parent. Parent Lemma 3 proves the map T(u)=u-G(w+v(u))/b is a strict contraction on its parent closed u-disk. Child parameters retain the same w,b (first four integer entries) with child rho and r no larger than parent. A child fixed point lies in the parent disk, so it is identical by contraction uniqueness. Thus the same zero orientations apply in the parent and child. The prefix tree partitions the 256 length-nine binary words beginning with 1. Choose the parent-certified non-all-ones prefix or the all-ones certificate in a closed child containing the law; the zero choices agree. Apply the paper's separating inequality. This excludes the parent rectangle under the paper's criterion at this R. Boundary overlaps introduce no gaps. This argument does not require a common tighter cap for every cell.

## Exact replays

- Root verification: 9 parent root checks, 13 non-all-ones leaves, 4 all-ones leaf checks and 18 child-specific root checks all successful. All 256 words partitioned using half-open prefix intervals; four child rectangles explicitly cover parent. Both child rho and r nested. Minimum recorded positive margin 24291e-9 = 0.000024291.
- Independent reviewer: copied original authors' integer modules, changed only R. Implemented independent geometry check using exact elementary-grid sweep and all 256 literal words; replayed same 17 separators and all roots, checked same w,b and nested rho. Independent wrapper/coverage verification and ordinary proof of root consistency, NOT independently implemented enclosure arithmetic.
- Six negative controls reject missing cell, one-unit gap, missing all-ones prefix, nonnested rho, four-times claimed margin, and zero coefficients. Three additional controls on 111111110 rejected original separator, 4x margin and zero coefficients.
- Independent reviewer also verified the Dec 27 weekly result for rectangle 10: 156/156 manifest entries, 27 roots, 32 leaves and 67,108,864 relevant words via interval partition; minimum verified margin 21361e-9; five controls rejected. Rect53 had already been checked independently for coverage on Dec27, and weekly run performed 78/78 original program replays. Counts: rectangles 10, 53, 180 certified locally at target; 179 others not certified in available records. Not a percentage of proof completion.

## Commands

Use Python 3.14.3 (or compatible integer-only Python); from this folder:

    shasum -a 256 -c SHA256SUMS
    HEX_R=6091/2500 python3 -B programs/verify_cover180.py
    HEX_R=6091/2500 python3 -B programs/negative_cover180.py
    python3 -B rect180-audit/audit.py
    python3 -B rect10-audit/audit.py

Independent audit copies have R fixed in control.py. Root modules differ from original only by environment parameterization of R (same as weekly run). LP generation uses numpy/scipy/highspy; not required for exact replay. Proposal scripts include unsuccessful and deliberately stopped exploratory runs; certifying data are the indicated four child JSONs and patched parent leaf. Old folders left intact. Original source data included. Authors' enclosure proofs remain required. Neither the complete 182-rectangle map, continuous-to-discrete transfer, nor exact limiting value is proved here.

## Next experiment

Apply same selective subdivision at rectangle 0 (16 windows), then 30 or 70. Start from already repaired non-all-ones branches; split only all-ones, keep common centers and prove nested radii when recapping. Do not begin expensive rectangle-53 third-moment pipeline unless these targeted tests fail. For 19/24 sampled rectangles with failed deep windows, try exact child cap checks before redesigning windows. Preserve weekly schedule. No spend, publication, submission, or external contact.

Public lower endpoint remains 2.43625 (v2 author index); conditional upper 2.4367766378021 remains unchanged. Official problem page blocked by robots; no newer comparable lower bound found. No claim of public novelty.

## Lean kernel sublemmas

Rectangle180Cover.lean compiled with Lean 4.31.0, toolchain commit 68218e876d2a38b1985b8590fff244a83c321783, in the pinned comparator checkout HEAD 52f50fbbce0503d5d1af4abc076ee1d17593d467. The two exact statements are the real-square four-cell cover and contraction_fixed_points_agree for arbitrary metric-space fixed points. Both depend only on propext, Classical.choice, Quot.sound, no sorryAx. This formalizes geometry and uniqueness, not the connection from numerical controls to the contraction hypotheses or the 182-rectangle theorem. See logs/lean-cover.log and logs/lean-version.log. From the comparator checkout run lake env lean /absolute/path/to/Rectangle180Cover.lean.
