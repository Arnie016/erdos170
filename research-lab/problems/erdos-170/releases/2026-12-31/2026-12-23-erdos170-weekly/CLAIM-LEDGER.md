# Claim ledger — 23 Dec 2026

Evidence tiers:
- **E** = exact computation;
- **P** = ordinary proof (no Lean, no human review);
- **L** = Lean-checked with the stated premises;
- **C** = cited, not re-done here;
- **N** = numerics or heuristic.

## Frontier claims (scope and dependencies)

| # | Statement (quantifiers) | Source / version / hash | Value | Depends on | Tier | Status |
|---|---|---|---|---|---|---|
| F1 | ∀ finite μ ≥ 0 on [0,1] with μ∗μ̃ ≥ L: μ([0,1])² > 1949/800 | Castro Puertas, Hexagon 2612.03517v2 (17 Dec); `data.json` `6b306a95…7257`; source zip `da3fe236…2aad` as served 22 Dec | 2.43625 | Lemma 6 (integer certificate); Sections 2–6 | E (replay, authors' code) + P (my hand check of §§2–4, 6) + L (implications only; LocalChecks and convergence are premises) | replay: see `logs/replay-part*.log`; analytic chain: no gap found |
| F2 | ∀ restricted rulers of span N ≥ 1: 800·\|A\|² ≥ 1949N + 1 | same paper, Theorem 1.2 | — | F1's certificate with τ = sinc(z/2N) for N ≥ 501; short spans N ≤ 500 by the telescoping bound | same as F1 | same as F1 |
| F3 | c² ≥ inf_N F(N)²/N > 1949/800 | same paper, Theorem 1.3 | c > 1.56084912787879 | F1, F2 and weak compactness | P | holds given F1 and F2 |
| U1 | B\* ≤ 2.4367766378020918359347… | our 13 Dec run (Sag2026 port); replayed 21 Dec | exact fraction | Bernstein check on 16 lag cells | E + P | unchanged |
| U2 | ρ ≤ B\* (forward transfer) | ARR-2026-3Y19VD63TP8SHBP5; Eriksson ARR-2026-10K61V251K9NX9NG | — | — | C | **not audited** this run |
| B1 | 2.43625 < ρ < 2.4367766378021 | F3 + U1 + U2 | width 5.27·10⁻⁴ | U2 for the right-hand side | mixed | conditional bracket |

## This run's claims

| # | Claim | Tier |
|---|---|---|
| R1 | `quick.py` passes on the v2 source; all 25 corruption tests are rejected for the expected reason; hashes match the manifest and the paper | E |
| R2 | Rectangle 53, critical leaf 1¹⁴0: the exact integer slack of the published leaf is ≥ 5.66·10⁻⁴; the asserted score is 1.531·10⁻⁶ | E (bisection with the authors' `branch()`) |
| R3 | The re-optimized critical leaf passes the exact test at R = 1949/800 with slack 2.69·10⁻³ | E (the linear program only proposes; the exact test decides) |
| R4 | The float law oracle reproduces the stored caps (0.5–1.5% below them); linear-program caps ×1.02 pass the exact test for all 26 leaves of rectangle 53 | E for the pass; N for the oracle |
| R5 | Constraints C1 (atom of the excess at lag 0 is ≥ 0) and C2 (G ≥ 0 on ℝ) are valid for every genuine configuration, including the ruler smoothing | P (one line each: H({0}) = RΣp_i² ≥ 0, or 0 when smoothed; G(x) = Rτ(x)²\|φ(x)\|²) |
| R6 | C1 and C2 add 0 margin to the binding separators of rectangles 53 and 125; the worst law satisfies both | N |
| R7 | At R = 6091/2500, rectangle 53 with linear-program caps: windows 0–19 pass the exact checks, window 20 fails; 20/26 published leaves pass; re-optimized 1¹⁵0 passes (slack 2.06·10⁻³) | E (authors' code with the R line changed) |
| R8 | Window 20, re-centred, passes Lemma 3 up to R = 2.43628 and fails from 2.43631; under two-moment conditioning its cap is irreducible (halving the rectangle changes it by < 7%) | N |
| R9 | A third moment ω₃ ∈ {80, 110, 137} lets window 20 pass at 2.4364 on every slab of width 1/20; ω₃ ∈ {11, 17, 36} does not | N |
| R10 | The 21-window all-ones separator inside an ω₃ = 137 slab has optimal float margin 3.3·10⁻⁵ at 2.43630, 2.9·10⁻⁶ at 2.43634 and 0 at 2.4364 | N |
| R11 | No improvement of the lower bound is claimed | — |

## Discrepancies reconciled
1. **The paper's "least asserted µ₀ = 1531/10⁹" is an asserted floor, not the certificate's margin.** The true minimum integer slack is far larger on that leaf (R2). The paper itself says µ₀ "supplies no additional amount to add to R". It also says nothing about the actual slack: that is new information, and it does not change the theorem.
2. **The 21 Dec weekly headline slip.** The handoff noted it; it is reconciled here. In the N = 100 000 runs, 5.29984 is the minimum of the *quantile* sweep (λ = 0.9, α = 1.5). The saved literal ruler `best_correlated_N100000.json` is the *correlated* construction, at 5.31441. Both are far above Wichmann's 2.9946 and are negative controls only. Nothing beyond the two tested mark-level discretizations is refuted.
3. **The 13 Dec sentence "no atomless measure is B\*-feasible" is false.** This was already corrected on 16 Dec and in the handoff: f = 1/√(π x(1−x)) is a counterexample. That correction is unaffected by this run.

## Sources not re-fetched this run
The following were not re-fetched; I relied on the handoff's 23 Dec (SGT) frontier table:
- erdosproblems.com/170;
- the Formal Conjectures statement;
- Uyar's page and Patel's Zenodo record;
- the Eriksson repository and the ARR transfer paper;
- teorth 1c.md, Chen–Gu, Sag @ 308005a40a6d, and van Doorn–Gupta.

Hexagon v2 was fetched directly. Its abstract page, PDF and source zip were consistent, and its SHA-256 values are recorded in `data/hexagon-2612.03517v2/SOURCE-SHA256.txt`.
