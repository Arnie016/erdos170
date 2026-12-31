# Private verification ledger · 30 December 2026 UTC

**IMPROVED :)** A conditional joint exclusion for a continuum of laws, an extension to mixtures with 80 additional seeds and an explicit obstruction to two earlier proof shortcuts. The obligation still open is coverage of all remaining common lag laws or construction of a full witness. Human review is **NOT_TESTED**.

## Timing and safeguards

Planned 20–35 minutes, 18k–35k estimated tokens, external spend $0. Started at 18:00:04 UTC. The substantive checks and proof map were written by 18:33:12 UTC, about 33 minutes elapsed before final packaging. Actual token usage and provider cost were not surfaced. Actual external spend $0. No installs, external queries, sharing, private communications, credential use or paid computation. This directory is separate from the previous work.

Memory pressure repeatedly alternated between warning level 2 and normal level 1. Small single-threaded arithmetic batches ran one at a time in the session's JavaScript interpreter. Between these, lightweight file and resource checks ran locally. Guarded compiler invocations and the separate Python calculation ran at normal pressure. One Python request was held before launch at warning and completed later at normal. No heavy builds were started. Local writes required over 16.5 GB free, above the requested 15 GB reserve. The 18:33:08 check reported level 2, 42% on the free-percentage query and about 98.1 GB free on the data volume. Pressure level takes precedence over percentage. No owned background job remains.

## Evidence and independence

* [Input pinning](logs/pin.log) and [additional inputs](logs/edge.log) check the preceding case71 archive and source hashes. The copied MAP.md hash is 31b974e819e0cd91751ddbfdc49db636446e43009dbb9bf75ef9190c6ceb1a4a. The parent archive SHA-256 at entry and on recheck was a94c4a02f8285224ae26fdd4eb526306ea8292fd0ef4824c253979d5bca73d6d. Its manifest was 60202b9acb8ed32fdcb291955533bdf36568bd7253931508c8948560b64e7413. The intermediate 32-file [hash list](STAGE1-SHA256) remains valid. The pin scripts are optional provenance checks that require the neighboring prior directory.
* Numerical simplex searches, Newton iterations and screening chose settings. Only the exact tests count as evidence. Reproduction uses the saved settings, never a requirement to get the same floating-point pivots. The optional propose files use ordinary floating point. They were developed in the session, and the standalone versions are supplied for inspection. They were not used as verifiers.
* [The joint and band replays](logs/replay.log) matched 85 recorded outputs. They comprise four hull cells each checked both ways, two slabs times 19 row groups each checked both ways, and X. [Mixture checks](logs/bridge-readback.log) matched 20 further combined outputs. The code was executed serially in V8 with a read-only file-loading adapter and stored input texts. The included macOS shell loop was syntax checked. It was not run as one local Node batch. These are replays, not independent attestations. Across the three families there are 506 vertex occurrences, 13,662 complex anchor residual tests and 129,600 mark interval leaves. Shared vertices and repeated seeds are included in those counts.
* The joint inequalities, interpolation and added seed tests use a new argument independent of the old positivity trees. They share archived disks and the inherited outward integer library. The mark checks use a different arithmetic implementation adapted from earlier Bernstein code. [Extra checks](logs/extras.log) include exact disk nesting, disjoint real projections, four moment faces, ordered groups and the revised projection constants. [Negative tests](logs/negative.log) rejected a missing vertex, a zero borrowed from another law, an inflated slope and an inflated mark minimum on in-memory copies.
* [Independent chord tests](logs/chord.log) cover all real marks for the lowest final-margin row in each original band slab (133, 125) and hull cell 0 row 10. These recompute the wave inequality on 32,768 intervals each, with rational Taylor powers summed before rounding, independent of both JS arithmetic engines. The degree 60 initial and degree 10 step tails cost under one tick at scale 10^-24 by factorial checks. Complex truncation costs under two ticks. Inductively the computed norm stays below 1.1 and the error increases by at most seven ticks per step, keeping the total below 10^-17. With coefficient sum below 1000 the reserved 10^-11 dominates this error. Linear interpolation uses the second derivative sum divided by eight times the squared mesh count. The final positive remainder is compared to the mean allowance by squaring. The three rows are a targeted check, not a second replay of all mark inequalities.
* [Direct signed price verification](logs/charge.log) restricts the original rational polynomial instead of generating a new one. The independent [Python residual comparison](logs/independent.log) uses unreduced degree 760 rational trigonometric expansions. Both are described in [EDGE](notes/EDGE.md). The X feasibility and separation checks adapt the earlier B method. The first low-precision inverse test did not certify positivity. The saved X uses narrow uniform bands and the successful 10^-64 check. The failed test gave no proof of infeasibility.
* A numerical search for a feasible 18th prefix did not establish a witness. One exploratory pivot search hit its iteration limit. Such a search failure has no force as a contradiction. The 18th exclusion for X uses a separate strict inequality.

## Lean boundary and corrections

Both new files use only Init in the installed Lean 4.31.0 toolchain, with one thread and a 512 MB compiler limit. The final checks exited successfully with warnings treated as errors. The [first output](logs/Joint71.log) and [second output](logs/Projection71.log) list only propext, Classical.choice and Quot.sound. No sorry, custom axiom or native decision procedure occurs in the new files.

| Kernel-checked statements | External obligations |
|---|---|
| edge_cover and midpoint_form | The simplex split coordinates and exact polynomial change. Application to every matrix, numerical comparison and rounding are external. |
| cancel and covariance_budget | Algebra of averaged corrections and scalar Young inequality. The signed representation and analytic inequalities remain external. |
| circle and impossible | Strict scalar circle comparison and contradiction for a normalized monotone functional given the bounds. Taylor, Rouché, identification of actual zeros and construction of the mark inequalities are external. |
| projection, mass, mass_stronger | Bounds for all four moment faces and 27 errors, conditional on the padded-box exclusion and displacement hypotheses, then scalar implications for tail mass. Neither the displacement estimates nor the padded-box exclusion is kernel certified. |

In a first draft Lean could not cancel a positive factor by automation alone. A direct order argument fixed this. A separate initial projection draft failed for a mathematical reason. The upper faces have 250 units of padding per million and the lower faces 375. An error budget of 375 is invalid at the upper faces. The final estimate uses a factor 4.5, local slope allowance 38 and a separate bound above .16, giving 248.5 units. All four faces now pass in Lean and the independent size checks. The simpler band estimate uses only 11 units. Earlier Case71.lean and its original output in inputs are archival evidence, not new compiler runs.

## Reproduce locally when resources permit

From this directory on the Mac, with the existing interpreter and toolchain, the following commands read the pinned settings. The guard requires normal memory pressure, more than 30% in the percentage query and more than 16.5 GB free. It watches and reaps only its own job. The full loop stops at the first failure. There is no installation or project build.

```bash
shasum -a 256 -c SHA256SUMS
shasum -a 256 -c STAGE1-SHA256
bash checks/replay.sh
bash inputs/guard.sh "$HOME/.elan/toolchains/leanprover--lean4---v4.31.0/bin/lean" -j1 -M512 -DwarningAsError=true lean/Joint71.lean
bash inputs/guard.sh "$HOME/.elan/toolchains/leanprover--lean4---v4.31.0/bin/lean" -j1 -M512 -DwarningAsError=true lean/Projection71.lean
```

For a narrow replay choose one line at a time. Indices start at zero.

```bash
bash inputs/guard.sh node --max-old-space-size=64 checks/replay.cjs band 1 15
bash inputs/guard.sh node --max-old-space-size=64 checks/replay.cjs bandMark 1 15
bash inputs/guard.sh node --max-old-space-size=64 checks/bridge.cjs 0 0
bash inputs/guard.sh node --max-old-space-size=64 checks/replay.cjs joint 0
bash inputs/guard.sh node --max-old-space-size=64 checks/replay.cjs mark 0
bash inputs/guard.sh node --max-old-space-size=64 checks/replay.cjs X
bash inputs/guard.sh node --max-old-space-size=64 checks/extras.cjs
bash inputs/guard.sh node --max-old-space-size=64 checks/chord.cjs 1
bash inputs/guard.sh python3 -IBS checks/independent.py
```

The replay drivers compare their calculated outputs with the corresponding receipts. The independent Python, chord and negative controls print their own results. Historical excerpts can contain references to other directories. The active checks use only files supplied in this checkpoint.
