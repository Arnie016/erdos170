# Erdős Problem #170 — research artifact release, 31 December 2026

Arnav Salkade · AI-assisted mathematics research · 2026-12-31

**Status: partial, computer-assisted research. The problem remains open. No new global lower bound at 2.4364 is claimed.** This is a timestamped reproducibility release, not a peer-reviewed paper or assertion of priority.

Start with [the research note](RESEARCH-NOTE.md), then [the latest joint case-71 checkpoint](erdos170-2026-12-30-joint71/README.md) and [its run ledger](erdos170-2026-12-30-joint71/RUN.md). The [reconciliation checkpoint](erdos170-2026-12-30-reconciliation/README.md) gives the exact workflow census and proof obligations.

## Public comparison

Write `rho = c^2`, where `c = lim F(N)/sqrt(N)` for complete restricted rulers. The public comparison is Castro Puertas's computer-assisted strict lower bound **2.43625** ([v2](https://hexagonmath.org/2612.03517v2)) and Martini's reported Lean upper bound **2.4367766382483355** ([repository](https://github.com/rolottr/erdos-170-sparse-rulers)). Our target is `6091/2500 = 2.4364`, not an established global lower bound. The original experimental scripts, bounds and logs are retained with their original status; earlier candidate estimates may be superseded.

## Contents and integrity

[CHECKPOINTS.json](CHECKPOINTS.json) enumerates 13 dated local checkpoints; 1,694 of their manifest entries were verified against the original SHA-256 before inclusion. Most bytes are unchanged, with a small number of historical path/private-reference redactions. [RELEASE-MANIFEST.json](RELEASE-MANIFEST.json) lists original and published digests, omissions and reasons. [Verify the release](verify_release.py) with the Python standard library. This verifies integrity only, not correctness of the mathematics. Do not execute unreviewed historical experiment or publisher scripts, or disable Python assertions.

- Dec 23: lower-bound audit, numerical failure analysis, exact local extra-moment cells and certificate trees.
- Dec 26: rectangle map and cross-checks, independent arithmetic/geometry audit.
- Dec 27–28: exact recovery and additional rectangle certificates.
- Dec 30–31: reconciliation, physical/common-law conditions, two-gap transfer diagnostics, Case 71 actual-root compatibility tests, and the newest joint coverage results.

## Reproduce

Most short independent checks use Python 3, some use Node and Lean 4.31.0. Consult each checkpoint's RESULT/README/RUN before choosing a test. The latest joint71 package contains its complete saved code, inputs and logs, and is the preferred review target. It records successful conditional Lean checks; the analytic premises are not kernel-certified. Historical machine-specific wrappers may need paths adjusted or the equivalent direct command from RUN. Old cross-checks can be computationally costly. This release does not promise a complete replay of every original job.

Third-party source from Castro Puertas v2 is deliberately **not vendored**. The public paper uses [HEX 1.0](https://hexagonmath.org/licenses/nonexclusive-distrib/1.0/), which grants distribution to Hexagon, not a general redistribution licence. Obtain the ancillary source independently from [the v2 record](https://hexagonmath.org/2612.03517v2) and extract it so that its root contains `anc/`. Run `python3 restore_upstream.py /path/to/extracted-source` to restore 67 exact dependency placements, including the recorded small local parameter edits, only if each pinned hash matches. This writes exclusively to previously absent dependency paths, never changes any included artifact, and uses no network. Verify the release first. The original manuscripts, external PDFs, opaque pickle data and archive bundles are not redistributed. The separately backed-up Dec 30 rectangle 30/70 partial artifact is not included in this initial release; the local reconciliation includes overlapping branch evidence. Raw email, contacts, credentials, screenshots, hidden work directories and publisher machinery are not included.

## Attribution and reuse

Research direction and oversight: Arnav Salkade. Mathematical exploration, written arguments, computational checks and Lean drafts were developed with AI assistance, including Claude and OpenAI Codex; human/external verification is not implied. Upstream framework: Adrián Castro Puertas. See [sources and attribution](erdos170-2026-12-30-reconciliation/review/SOURCES.md) and each checkpoint. Consult the cited publications for their own licences and credit. Original author-controlled code in this release is made available under MIT; original author-controlled text/data under CC BY 4.0. This grant does not extend to third-party source, materials, or pre-existing repository content. See [LICENSE-NOTICE.md](LICENSE-NOTICE.md).
