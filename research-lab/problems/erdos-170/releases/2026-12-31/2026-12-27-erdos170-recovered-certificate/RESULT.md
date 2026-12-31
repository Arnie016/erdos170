# Dec 27: recovered rectangle 53 certificate and modular obstruction formalization

## Important correction to earlier status
The December 23 evening folder `2026-12-23-erdos170-allones-cells` is present on the Mac. Its RESULT.md records full exact certification of rectangle 53 at R=6091/2500, not merely one central cell. This is a recovered earlier result, not a newly proved lower bound. The other 181 original rectangles have not been certified here.

Independent verifier: 535 allones and 9 exact-cover manifest entries, source hash, 100 unique grid cells, exact 25 exclusions and all 75 conditional h137 intervals over 2,447 controls. 72 remaining base cells have a whole-cell tree, three split into two exact adjacent pieces, giving 78 required trees. All sign intervals are covered without overlaps; 1,946 non-all-ones leaves, minimum recorded slack 2,430 e-9. No reliance on the earlier LP or its packed arithmetic for the cover inequalities. Uses the authors' existing Bernstein control generator. It does not independently establish all 78 trees' separator positivity.

Root independently reran the original integer acceptance routine for the thinnest cell 5-3 and upper half of split cell 6-4, both exit zero and WHOLE TREE OK; no LP optimization. Saved all-tree replays reported in prior folder; today's independent audit did not rerun all 78. A whole-rectangle numerical certificate is still not a full Lean proof, and independent second enclosure implementation remains open.

## Distinct new result: Lean kernel check
Yesterday's residue-four arithmetic obstruction is now compiled with pinned Lean 4.31.0. `ResidueFourKernel.lean` proves the cyclic zero-minus-two count identity and odd count identity over integer populations, and excludes all integer populations with c0=20, c2=14 using squares modulo nine (0,1,4,7); hence no sum of two squares equals six. Axiom audit: propext and Quot.sound only, no sorryAx. `fixture.py` separately verifies literal A/B, coverage, integer mean histogram, and cyclic counts. The kernel file handles the algebraic obstruction, not the full finite-set-to-cyclic-count bridge or global theorem. Mixture is full real Fourier nonnegative since each summand is an actual squared exponential sum. No new finite benchmark or global bound.

## New negative experiment
Applied the multiscale shell constraint to actual saved 97-pair, 66-distinct-law weekly-b relaxed witness. Exact rational conservative tail-mass lower bounds and rational tangent shell thresholds for 103 even scales from 4 through 2000: zero extra exclusions (indeed zero shell violations). Prior C1/C2 exclusions 45/66 and 33.7897% of mixture weight reproduced; C1 alone 36/66. This is a concrete negative result on that historical witness, not a claim the cut is generally redundant or that the witness survives any new conditioning. Do not spend compute repeating this shell test.

Public comparator: Castro Puertas v2 2.43625, Martini kernel upper witness 2.436776638248335463528, tighter conditional upper 2.4367766378021; official Erdős page inaccessible during search, no priority or novelty claim. Conditional bracket unchanged. Astra override failed (unsupported account); independent default worker completed the structural check. No public action, external contact, paid compute or global lower-bound improvement.

## Next step
Use the recovered complete rectangle as regression target, not redo its map. Test a different previously failing original rectangle, flag any missing moment-cover or leaf; independently implement small Bernstein enclosure primitive checks. Continue weekly agent's actual map separately. For the modular cut, only investigate a pinned near-target finite solver if available; no more isolated toy searches.
