# An upper bound of 2.918 for Erdős #170

For every cutoff L there is an integer N > L and a finite set A contained in {0,...,N} that represents every positive distance through N and satisfies **500 |A|² ≤ 1459 N**. Thus the squared asymptotic upper bound is at most 1459/500 = 2.918. This does not determine the constant.

- [Top-level Lean theorem](formal/SparseRulers/Main.lean) and [literal ruler predicate](formal/SparseRulers/CarryFolding.lean). The [fresh rebuild receipt](formal/rebuild.log) from Lean 4.31.0 ends with exactly `[propext, Classical.choice, Quot.sound]` for the final theorem. No `sorry`, custom axioms or `native_decide` are needed.
- [Integer LP weights](lp/candidate.json), [kernel-checked constraint certificate](lp/Lp480.lean), and [independent exact Python audit](lp/lp_audit.py). The squared LP coefficient 2.917738219251... is **not** the theorem bound. The end-to-end proof pays for sampling, folding and patching with explicit slack.
- [Exact midpoint edit](midpoint/PROOF.md) is separate: one specified Wichmann edit leaves (3r+1) missing distances for each (r\ge2); the independent C++/libisl equality check is symbolic over unbounded (r). This is not a Lean theorem or a solution to the all-edits optimization problem.

## Attribution and scope

The Lean library is adapted from [Lluis Eriksson's MIT-licensed v1.0.0](https://github.com/lluiseriksson/erdos-170-sparse-rulers/tree/v1.0.0), commit `52f50fbbce0503d5d1af4abc076ee1d17593d467), which builds to the 73/25 = 2.920 theorem ([independent receipt](lp/lean-verified.log)). The parabolic baseline, weighted sampling, simultaneous finite-field hyperplane cover, carry folding and patching framework are prior work; see [Eriksson's paper](https://airr.science/papers/ARR-2026-2HF5FA61MH8CQVM7/) and its cited [earlier construction](https://doi.org/10.5281/zenodo.24646267). This work changes the integer certificate from 420 to 1,680 bins at the same geometry, adapts the concentration constants and proves the tighter final inequality. The [exact patch](formal/M480-port.patch) shows the changes to the upstream source. The upstream license accompanies the adapted library. AI tools assisted with the LP search, Lean development, and review; the kernel output is distinct from editorial or peer review. No global priority claim.

## Reproduce

- Full theorem: from `formal/`, run `lake exe cache get`, `lake build`, then `lake env lean CheckAxioms.lean`. The toolchain and Mathlib commit are pinned in this directory; no external paper or GitHub comment is a premise.
- Independent input check and symbolic midpoint: run `bash replay.sh` in this directory with Python 3.10+, C++17, pkg-config, libisl development headers and elan. The exact LP check requires no LP solver. The separate optional `lp_search.py` reproduces discovery using SciPy/HiGHS.
