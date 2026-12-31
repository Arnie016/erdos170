# Erdős #170 — 23 Dec 2026 (SGT): audit of the Castro Puertas v2 lower bound 2.43625 and where it breaks

**What ran.** This was a user-started session, not the scheduled run: Arnav asked for the master prompt in `../2026-12-23-erdos170-opus-max-handoff/`. Models: Claude Opus 5.6, then Opus 5.5 as the session switched. All roles below are passes by the same model, not independent agents. Spend was $0; no paid compute. Nothing was published, posted, pushed or sent, and the AIRR draft is untouched. No earlier folder was modified.

## 1. Strongest conclusions

1. **The published certificate for 2.43625 replays, and its exact test has far more slack than the paper states.** (Evidence: exact computation, using the authors' code.)
   - Source: Hexagon 2612.03517v2 (17 Dec 2026). `data.json` SHA-256 `6b306a95…7257` matches the paper. Every ancillary file matches its manifest. See `data/hexagon-2612.03517v2/`.
   - Full replay of `verify.py` over all 182 rectangles: **PASS**. The combined counts equal the authors' guide exactly (§2.1).
   - The paper's "least asserted µ₀ = 1531·10⁻⁹" (rectangle 53, prefix 1¹⁴0) is not the true margin. Bisecting the asserted score inside the authors' own exact `branch()` shows that leaf passes with integer slack **≥ 5.66·10⁻⁴**, about 370× the asserted value.
2. **Its separators are far from optimal.** (Exact computation for the final check; the proposal itself is float.)
   - I re-optimized the coefficients of that critical leaf with a linear program over separator coefficients (`programs/sepopt.py`).
   - The new leaf passes the authors' exact integer test at R = 1949/800 with slack **2.69·10⁻³**, 4.7× the published leaf.
3. **Two natural new constraints give nothing.** (Numerics, float linear programs.) I added two constraints that every genuine configuration satisfies:
   - (C1) the excess measure's atom at lag 0 is ≥ 0, which is equivalent to off-zero excess mass ≤ R − 2;
   - (C2) G(x) ≥ 0 on the real line, i.e. Bochner positivity.

   Neither moves the binding separators at all: the gain is exactly 0. The worst-case law already satisfies both: E[δ/d_θ] = 0.024 ≤ 0.436, and min G = 6.9·10⁻⁴ > 0. That law is realistic: excess concentrated at lag 0.068 and σ = 0.40. The relaxation is not loose where it binds.
4. **At R = 2.4364 (6091/2500), the paper's critical rectangle 53 certifies except for its all-ones branch.** (Exact computation with the authors' code; only the line defining R is changed.) Caps were re-derived by linear program (×1.02) and ρ was re-chosen. Then:
   - windows 0–19 pass the exact window checks (Lemma 3);
   - 20 of 26 published leaves pass with their published coefficients;
   - the failed leaf 1¹⁵0 passes after re-optimization (exact slack 2.06·10⁻³);
   - the all-ones chain fails.
5. **The ceiling of the published two-moment design sits near ρ ≈ 2.4363 on rectangle 53.** (Numerics, float linear programs plus the paper's sufficient conditions; not a theorem about all certificates.)
   - The all-ones word needs window 20 (|w| ≈ 137). Even re-centred, that window passes Lemma 3 only up to R = 2.43628 and fails from R = 2.43631.
   - Its zero-motion cap is **irreducible under two-moment conditioning**: halving the rectangle changes it by under 7% (0.494 → 0.459).
   - With only windows 0–19, the all-ones separator linear program has optimal margin exactly 0 at 2.4364.
6. **A third, adaptively chosen moment removes the window barrier but not the separator barrier.** (Numerics.)
   - Slicing the rectangle by ξ₃ = E h_ω₃ with ω₃ ≈ Re w₂₀ ≈ 137 cuts window 20's cap from 0.49 to 0.08–0.10. All 21 windows then pass at 2.4364. ω₃ = 80 or 110 also works; ω₃ = 11, 17 or 36 does not.
   - The all-ones separator still closes only up to about R ≈ 2.43634: float margin 3.3·10⁻⁵ at 2.43630, 2.9·10⁻⁶ at 2.43634, 0 at 2.4364.
   - A 23-window version, with deeper zeros that the third moment now controls, did not converge in the time available (§6).

**No new bound is claimed.** The audited bracket is unchanged:

`2.43625 < ρ < 2.4367766378020918359…`

- The lower bound is Castro Puertas v2, replayed here (§2.1). The Lean part is conditional, as the paper itself states.
- The upper bound is our exact 13 Dec B\* value. As a bound on ρ it depends on the unaudited forward transfer.

## 2. Lane A — audit

### 2.1 Replay
`python3 -IBS anc/verify.py --part j 2` for j = 0, 1 (CPython 3.13; the guide asks for 3.11). **Both shards print `PASS shard integer j 2 182`.** Every case index 0–181 appears exactly once. The combined SUM is `182 3737 4684 1755389 2062005 6887537 3285660672 1531`, equal to the guide's expected line (`logs/replay-combined.txt`). This is an exact replay of Lemma 6 with the authors' verifier. It is not an independent implementation.

`quick.py` passes in 18.6 s (`logs/hex-quick.log`). It checks:
- the manifest and 182 canonical records;
- coverage by closed slabs and by area;
- the counts: 3737 windows, 4684 prefixes, 3 285 660 672 words, 3241 shifted disks;
- all 25 deliberate corruptions in `challenge.py`, each rejected for the expected reason (a 10⁻⁹ crack, an omitted case, wrong orientation, understated caps, a zero separator, and others);
- the v1 calibration failure (`reuse.py`);
- the upper comparator, with squared cost 2.4367766378020918455 < 2.436776637802093.

Single-rectangle shards: rectangle 53 passes, with counts `21 26 10084 11807 41841 1531` in 25 s.

### 2.2 Proof and code review (hostile pass)
**The paper's analytic chain checks out.** I re-derived Sections 2–4 and 6 by hand:
- the identity (3) and the law ν;
- the bound |φ(θ)| ≤ D√σ;
- Lemma 2's case split;
- the B″ + iB′ identity and the bounds M_B and M_U;
- Lemma 3's fixed-point estimates, including ∫(1 − tρ)⁻² = 1/(1 − ρ);
- the shifted quadratic disk (12);
- Lemma 4's binomial tail ratio, |y − 2|/3 ≤ 193/200;
- Proposition 5's integration step;
- reflection;
- the smoothing factor τ = sinc(z/2N) with κ, valid for N ≥ 500;
- the N ≤ 500 telescoping bound;
- compactness.

I found no gap.

**The integer code implements that chain.** `rules.py`, `dual.py`, `control.py` and `balls.py` were checked against the formulas:
- caps by 40 Pythagorean directions at 199/200;
- the strip ±Re β and the slack cap E[2 − k1∗] > 0;
- the η, h₀ and b₂ rules;
- lag columns as ratios of shared Bernstein controls, dropping two exact null controls in the first cell;
- bit-0 reversal;
- the Box sign rule, with ℓ − ε for slopes ≥ 0 and u + ε for slopes < 0;
- the affine and direct tests.

**Independent cross-check of the window layer.** My float law oracle (`programs/lawlp.py`) is written from the paper's formulas, not the authors' code. Its linear-program suprema of |m|, |Eγ| and |Re m| sit 0.5–1.5% below the stored caps. With my caps (+2%) in place of the stored ones, the authors' exact test passes all 26 leaves of rectangle 53 at R = 1949/800 (`logs/recert-*`).

### 2.3 What the certificate does not cover
These are the paper's own limits, confirmed:
- Lean checks only the implications. `LocalChecks` and convergence are premises.
- The two numerical implementations share parser and reduction.
- The upper endpoint (1) uses the unaudited forward transfer.

## 3. Lane A — extension attack (the decisive experiment)

The question: can the v2 design reach R = 2.4364 if caps, windows and separators are re-solved rather than merely substituted? Results for rectangle 53, the paper's critical case:

| step at R = 2.4364 | result | evidence |
|---|---|---|
| caps re-derived by linear program ×1.02, smallest admissible ρ | windows 0–19 pass the exact `root()` checks; window 20 fails "rouche" | exact (authors' code) |
| published separator coefficients | 20/26 leaves pass; 1¹⁵0, 1¹⁷0, 1¹⁸0 and 1¹⁹0 have slack 0; 1²⁰0 and 1²¹ need window 20 | exact |
| re-optimized 1¹⁵0 | passes, slack 2.06·10⁻³ | exact |
| all-ones 1¹⁶ (features ∅ or {0}); all-ones 1²⁰ (feature {0}) | optimal margin 0 | float linear program |
| window 20 re-centred: largest R satisfying Lemma 3 | ok at 2.43628 (a = 0.452); fails at 2.43631 (a = 0.462) | float linear program + the paper's (10)–(11) |
| rectangle halved 2×2: window 20 cap | 0.459–0.494, all fail | float linear program |
| third moment ω₃ = 137, slab width 1/20 of range: window 20 cap | 0.081–0.096, all pass | float linear program |
| all-ones 1²¹, features (0, 6, 14), inside an ω₃-slab | margin 3.3·10⁻⁵ at 2.43630, 2.9·10⁻⁶ at 2.43634, 0 at 2.4364 | float linear program |
| all-ones with 23 windows (deeper zeros) inside an ω₃ = 150 slab | the linear program had not converged when the session ended (master bound 3.2·10⁻⁴ at iteration 2) | inconclusive |

**Reading.** The published certificate is not tight on most leaves. Its real limit is the all-ones branch: every tracked zero lies in the same factor φ(−z). That branch needs ever deeper zeros, and under the published moment pair (25, 57) their positions are not pinned. A window-adapted third moment pins them; I tested this directly. The separator for that branch then becomes the wall, between 2.43634 and 2.4364 with 21 windows. More windows, or a structural argument for the all-ones word, are the only routes left inside this architecture.

**What is not shown.** I have not proved that no certificate of the paper's type exists at 2.4364. Those failures are float linear program optima over a fixed window family and feature set. Nor have I shown that the 21-window branch at 2.4363 extends to all 182 rectangles.

## 4. Replay

```bash
# From data/hexagon-2612.03517v2 (CPython 3.11+, standard library only)
python3 -IBS anc/quick.py                          # 18 s
python3 -IBS anc/verify.py --part 0 2 & python3 -IBS anc/verify.py --part 1 2   # ~1 h CPU in total
python3 -IBS anc/verify.py --part 53 182           # critical rectangle, 25 s
# Experiments (need numpy and scipy; edit the source path at the top of lawlp.load/int_slack.load)
HEX_R=1949/800  python3 programs/recert.py 53 1.02   # LP caps -> exact test, all 26 leaves pass
HEX_R=6091/2500 python3 programs/recert.py 53 1.02   # R=2.4364: 20/26 pass; window 20 fails
python3 programs/ceiling.py R                        # window-20 Lemma-3 ceiling in R
python3 programs/ceiling.py third                    # third-moment caps
python3 programs/slab_allones.py 2.4363 137 1 21 0,6,14   # all-ones separator inside an omega3 slab
```

`programs/hexmod-R-parameterised/` holds the authors' integer modules. Only one line of `control.py` differs: R is read from `HEX_R`. Byte comparison confirms the other four files are identical. Nothing produced with it is presented as a certificate.

## 5. The one remaining lemma that would most change the answer

**An all-ones separator lemma.**
- Statement: for each rectangle, and each ξ₃-slab of a window-adapted third moment, the prefix 1ⁿ is separable at R = 2.4364 for some n ≤ 30. That is, there exist C, c_j, u_lj satisfying (17) for every law in the slab.
- Why it is hard: this branch is where the genuine near-extremal configurations live; the published tree already needed its deepest windows here. Each extra window adds only a weak, rotating constraint, so the margin grows slowly with n. The 23-window test was the next probe.
- If it holds: a 3-moment certificate at 2.4364 is a large but routine computation (`PROOF-OBLIGATIONS.md`).
- If it fails for every n: a dual witness, a correlated (mark, law) measure, would bound the architecture below 2.4364.

## 6. Failed or incomplete attempts (exact statements)
- **Window ρ rule.** Choosing ρ to maximize Lemma 3's slack (ρ ≈ 0.4–0.6) made every leaf fail through cost blow-up. The fix is the smallest admissible ρ (≈ 1.0005·(a + η)), which is what the paper uses.
- **C1/C2 augmentation.** Zero gain on the binding separators (§1.3).
- **Two-moment refinement for deep windows.** Fails (§3).
- **The 21-window all-ones separator at 2.4364 in an ω₃ = 137 slab.** Optimal float margin 0, in both slabs tested.
- **The 23- and 25-window all-ones linear programs.** Not converged; I stopped the 25-window run to free CPU. The 23-window state is in `logs/slab-allones-n23.log`.
- **Long background jobs on the Mac.** The device VM restarts kill them, so the full replay ran in the cloud workspace instead.

## 7. Claim table → `CLAIM-LEDGER.md`. Remaining obligations → `PROOF-OBLIGATIONS.md`.

## 8. Time and compute
- Wall time: 21:16 → 22:44 UTC (22 Dec) for the research, plus the replay finishing and the write-up.
- Compute: 2 cloud cores; the Mac VM was used only for short commands.
- A GPU would not help: the work is exact big-integer arithmetic and small linear programs. A complete 3-moment re-certification is roughly 182 rectangles × about 4 slabs × about 5 CPU-minutes, i.e. about 60 CPU-hours. On a 32-core CPU machine that is about 2 h, but it would cost money, so it is listed only as a proposal for Arnav.
