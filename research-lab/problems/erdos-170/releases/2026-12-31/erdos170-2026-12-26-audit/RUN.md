# Verification ledger · 26 December 2026 UTC

**Scope** — Independent local review of 177, 45 and both routes through 72. The frozen 177 comparison checks one branch. Earlier atlas entries received geometry and provenance checks. The work is in a new sibling folder and keeps the archived project intact.

| Measure | Planned | Executed |
|---|---|---|
| Elapsed | 25–45 minutes | About 31 minutes, approximately 20:26:45 to 20:57 UTC through the second full Python sweep and local bundle assembly |
| Model tokens | 20k–40k estimated | Total usage not surfaced in this runtime |
| External spend | $0 | $0. Local CPU, no paid services, no purchased computing time |
| Model cost | Not surfaced | Not surfaced in this runtime |
| Review | Independent AI and implementation checks | Three one-time reviewers plus independent arithmetic, archived reproduction and a bounded polling watcher. Human review NOT_TESTED. |

## Evidence trail

1. The three reviewers independently handled the analytic reduction, the geometry and the provenance. Each left source and receipts. The [integrity verifier](integrity/verify.py) rejected 30 deliberately malformed inputs. [Geometry](geometry/receipt.json) rejected five one-unit box contractions, a coverage gap and a negative multiplier. [Arithmetic](summary.json) rejected 12 altered planes. These counts are distinct.
2. I pinned the original project, archives, trial helpers and v2 sources in [source-lock.json](source-lock.json). SHA-256 for that lock is **002513fdf21d1d9805ec9c7f37c785c76d7e3982eb0e428d565e9eeab21e7670**. I separately compared the HTTPS source and PDF with the local archive using [publisher.py](publisher.py). [Comparison receipt](publisher.json). The public v2 source was used as REFERENCE_ONLY for provenance and the reduction.
3. I ran the archived verifier on the combined ZIP with no existing native library loaded. [Archive log](logs/reference.log). I then independently checked all saved joint slopes, minima and focus entries. [177 and 45](logs/old-columns-a.log) · [72 narrowed](logs/old-columns-b.log) · [72 original](logs/old-columns-c.log). The independent fresh build also computed new enclosures and planes. The [second scalar kernel](logs/literal.log) used the original source rebuilt with overflow traps, supplied with independently constructed rows.
4. The numerical proposal phase used the local SciPy/HiGHS installation to propose support indices for five extrema. [177, frozen comparison and 45](logs/lp-a.log) · [72 narrow](logs/lp-b.log) · [72 wide](logs/lp-c.log). The [full offline run](logs/local-full.log) rebuilt both grids and checked the rational proofs without a solver. [Additional binding checks](logs/witness.log) rebuilt all eight critical scores independently. The solver did not decide acceptance.
5. Both full-column Python sweeps use the standard library. [Fresh](logs/python-exact.log) · [Archived values](logs/python-recorded.log). Each test compares the exact minimum and first minimizing column from arbitrary-precision dot products with the transcript. The full program uses the same Python assembly and a different native evaluation loop.
6. The [bounded guard](logs/guard.log) logged 15 successful polls from 20:40:44 through 20:44:14 UTC. It checked 522 pinned originals plus its source lock. The self-test rejected a missing file, a modified file and a substituted symlink. [One-byte change test](logs/guard-live.log) caught an altered margin on a copied 177 certificate. The polling processes exited. No AI agent or service remains scheduled.
7. The clean-folder rehearsal uses only the packaged paths. [Default-interpreter quick run](logs/clean-quick.log) · [Isolated original import test](logs/original-imports.log). The optional generator path ran in full against the pinned ZIP during capture, then had its imports and shapes checked from the relocated kit. No claims of a second complete generator replay from the kit are intended. The count of audit files in earlier guard logs varies as the evidence set grew. Original-file pins stayed fixed.

## Reproduction details

The primary interpreter was CPython 3.14.3. The default interpreter for an additional clean quick run was CPython 3.15.3. New native code used Apple Clang 21.0.0 with C++17, optimization and signed-overflow traps. The optional archived replay used NumPy 2.4.3, SciPy 1.17.1 and highspy 1.15.1. The [build log](logs/build.log) identifies flags and source hashes. Rebuilding a dynamic library can change its binary digest. The arithmetic is compared by integer values.

The first attempt at the archived replay used Python isolation that hid the installed NumPy package. I reran that path with safe-path mode and bytecode writes disabled. Independent programs still run without site packages. A direct web preview failed to return the full primary source. HTTPS retrieval of the public versioned ZIP and PDF succeeded. No source edits or dependency installations were made. No public action or submission was attempted.

The offline replay commands are in the [report](README.md). To repeat the optional external source comparison inside the audit folder, save the linked public [v2 ZIP](https://hexagonmath.org/src/2612.03517v2) and [v2 PDF](https://hexagonmath.org/pdf/2612.03517v2) as **.work/hexagon-v2.src** and **.work/hexagon-v2.pdf** and run **python3 -I -B -S publisher.py**. For a relocated kit set ERDOS_RUNS to the bundled **math breakthroughs/runs** directory for that optional script. No web access is needed for the offline checks.

## Clean-folder replay

The [unpacked full check](logs/clean-full.log) passed in 295.39 seconds. This rehearsal included every verifier and transcript used by the arithmetic replay and all 522 original inputs. The distribution adds the final reports, remaining execution logs, and the separate drift test. The archive digest on line one of the rehearsal log identifies that intermediate build. The final ZIP has its own SHA-256 sidecar. Its entry point and the source and receipt bytes used in the full replay are checked for equality during release validation. The outer archive is a local research copy.

## Final sweep

Both arbitrary-precision passes completed all four routes, each with 112,305,065 expanded column comparisons plus 217,709 direct scalar checks. The last wide-72 pass took 329.94 seconds. All requested margins and exact archived joint minima matched. No original input changed in the final source check.

## Limits

The three local exclusions are conditional on the [listed hypotheses](logic/REVIEW.md). Their assurance combines source review, explicit enclosures and reproducible arithmetic. There is no proof-assistant certificate or independent human sign-off. The map retains 160 open rectangles and includes an externally recorded result for 53. The next targeted review would obtain the full original 53 subdivision before treating that entry as independently replayed. The separate 97-pair diagnostic was also outside this check. Neither is required to evaluate these three local trees.
