# Private execution ledger · 30 December 2026 UTC

**IMPROVED :)** A passing example reaches 17 actual equations. Another family takes both sides and equality for the signed two-gap row through 16 equations. A weighted obstruction to satisfying all 27 applies to a neighborhood of one example. The outstanding question concerns all surviving lag laws. Human review is NOT_TESTED.

## Time and safeguards

Planned 20–35 minutes and 18k–35k tokens. Started at 17:27:21 UTC. Through 17:59:20 UTC, the investigation, replay and local link checks took 31 minutes 59 seconds before packaging. Actual model tokens and provider cost were not surfaced. External spend was $0. The work used the project and the local manuscript already on disk. No public query, upload, contact, credential access, installation or external compute service was used. No changes were made in the preceding checkpoint or in the project history.

Mac memory pressure was at warning level 2 at the outset. Checks ran one at a time. Small arithmetic jobs ran in the session's in-memory JavaScript interpreter, in bounded serial groups. Local activity was limited to small reads, artifact writes, hashes and one guarded Lean check during a return to normal pressure. The [intermediate resource checkpoint](notes/RESOURCE.md) records the change. The last pre-packaging sample at 17:59:20 was level 2 with a free-percentage query of 48% and about 101.0 GB available on the data volume. The warning takes precedence over that percentage. Further compiler runs and local Node jobs were deferred. No owned job is left running. The disk reserve of 15 GB was maintained, with over 16.5 GB required at each output write.

## What ran

* **Continuity.** [First 20 pinned files](logs/pin.log) were compared to the preceding manifest. [Continuity checks](logs/continuity.log) verified the previous ZIP again, both copies of all 20 files, two additional reference notes, and the local v2 manuscript. SHA-256 of the prior transfer archive is `6e9bc8b919a40d43eeb30a8467b0537c837c1dcb14aa13ce4cab3c4f5e7cfbc1`. Copied input notes retain links from their original workspaces. The hashes establish artifact identity. They do not establish any theorem.
* **Proposal search.** Floating-point root iterations and finite grids suggested the A, B and C centers, auxiliary probability bases and separators. The three proposal files regenerated their corresponding fields in witness.json, second.json and third.json in the session interpreter. Exploratory searches for longer prefixes did not produce a verified 18-equation witness. Failure to find one on a grid gives no impossibility result. The selected free points and 27-mode coefficients are supplied as inputs. The full heuristic search history for them is not required for acceptance and is not packaged.
* **Exact replay.** [19 named comparisons](logs/replay.log) ran serially after reading the saved files back. The session ran the body of [replay.cjs](checks/replay.cjs) with a read-only in-memory map of those texts for the file reads, a name in the argument slot and captured output. Each complete multiline log matched. The shell wrapper passed a syntax check. The separate local Node process route was prepared and deferred while pressure remained elevated.
* **Arithmetic boundary.** Integer and rational enclosures, signed prices and matrix pivots are outside Lean. JavaScript BigInt has no fixed-width overflow. Ordinary numeric inputs used as integers are checked for safe conversion in the interval constructors, and the huge stored star charges are extracted as digit strings before conversion. Any floating proposal may be replaced. Its validity depends on the accompanying acceptance checks. The signed-row evaluator in [pair.js](checks/pair.js) bounds the supplied row after exact cancellation in a band coordinate. Two earlier row constructions were independently compared with the same stored row. The [12-setting Bernstein test](logs/bernstein.log) shares the inputs with the grid calculation but has separate arithmetic, exponential propagation and coverage logic. All work here was carried out in one Codex continuation, without a second human or a separate agent.
* **Lean.** The local Lean 4.31.0 binary checked the two conditional declarations in [Case71.lean](lean/Case71.lean) under a 512 MB setting, one worker, warnings as errors and only Init imported. The [output](logs/lean.log) lists propext, Classical.choice and Quot.sound. No sorry, native_decide, new axioms or external decision procedure was used. This successful check says nothing about the unfinished larger integral formalization in the preceding run. The new analytic and numerical estimates are not Lean hypotheses that have already been discharged.

## Reading the receipts

| Names in the replay | What to inspect |
|---|---|
| windows, near-windows, feasible, separate, near-separate | 54 disks, 243 parameter centers, 8 interpolation steps, positivity of 15 equations at the midpoint and exclusion of 16 throughout A, including a neighborhood. |
| feasibleB, separateB, near-B, C | Actual root containment, interval inverse and next-equation contradiction for B and C. C uses its full segment, with short-band redistribution bounded in the transform. |
| sides, free | Both moments, excess cost, all three averaged constraints, real-frequency bound, and a deliberately relaxed 27-point construction that misses every actual zero. |
| pair, row | Directed endpoint enclosures on both sides of the signed threshold and agreement with the two previous row constructions. |
| projection, aux, cross, weighted | Derivative and coefficient budgets, diameter and residual checks, strict grouping comparisons, simple and weighted 27-mode disjunctions. |
| bernstein, stability | Independent coverage of the continuous mark interval at fixed settings and scalar budgets for the conditional robust-witness argument. |

## Replay in the private directory

The archive includes its SHA-256 manifest. On macOS the supplied guard requires normal pressure, more than 30% on the free-percentage query and more than 16.5 GB of disk. It checks at one-second intervals, limits one job to 180 seconds and stops only its own process group. Use the existing local binaries only. The commands for replay are listed below.

```sh
shasum -a 256 -c SHA256SUMS
bash checks/replay.sh
bash inputs/guard.sh "$HOME/.elan/toolchains/leanprover--lean4---v4.31.0/bin/lean" -j1 -M512 -DwarningAsError=true lean/Case71.lean
```

To run only the direct row evaluation, the guarded command is `bash inputs/guard.sh node --max-old-space-size=80 checks/replay.cjs pair`. The copied lean.sh, old scripts and pin.py are evidence of provenance or setup, not additional dependencies of the standalone replay.

## Failures and limits

The first B comparison around the historical window center was inconclusive for index 26. Recentring the linear term at the new rational frequency fixed the comparison. The free-point inverse at 32 decimal places was too wide to prove positivity. The 64-place interval implementation proved it. The apparent all-27 example nonetheless fails all 27 transform equalities. The C pair passes opposite sides of a signed **majorant**, while the direct excess fails on both. The small signed-row tolerance is quantitatively demonstrated in [the transfer note](notes/TRANSFER.md).

Remaining work includes a complete subdivision or counterexample for the coupled law, applicability of the inherited sign and window reductions, physical factorization where required, other rectangles, and asymptotic lifting. Neither the public bound nor a new mathematical record was assessed in this run. Attribution and the source hash appear in [Scope](notes/SCOPE.md).
