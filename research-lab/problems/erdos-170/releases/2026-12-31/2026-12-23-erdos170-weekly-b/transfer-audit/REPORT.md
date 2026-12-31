# Hostile-referee audit: the forward transfer ρ ≤ B\* for Erdős Problem #170

Audit date: 22 Dec 2026 (UTC). Read-only; nothing was posted, pushed, submitted or sent to anyone.
No Lean was built and no code from the papers or the repository was executed (rule of the task);
all programs in `programs/` are my own. Evidence levels are stated for every claim (Section 7).

Notation: P1 = AIRR ARR-2026-3Y19VD63TP8SHBP5 v1 (anonymous, "A transfer theorem and an effective
series …"); P2 = AIRR ARR-2026-10K61V251K9NX9NG v1 (L. Eriksson); R2 = Eriksson's GitHub repository at
commit `5c0be5b`; CG = Chen–Gu arXiv:2610.18888v1. `[n] = {0,…,n−1}`.

## 0. Result in one paragraph

**Verdict (i): the forward-transfer proof checks out.** I re-derived every lemma on the forward path of
P1 (Sections 2–4 and the "every span" part of Theorem 5.1) by hand and found no gap and no error; I
also machine-checked each finite mechanism exactly on small instances with my own code. The proof
covers *every* finite nonnegative Borel measure on [0,1] with μ∗μ̃ ≥ Leb on [−1,1] (atoms, endpoint
atoms, gaps and tight coverage included; no density approximation, no slack needed). It is **not** an
independent-sampling construction of the ruler: a base set is sampled independently at *multiplicity
q ≫ 1*, and the q-fold redundancy is then removed by an algebraic fibre structure (pencils of
hyperplanes over F_q), followed by carry-synchronised folding and an Erdős–Gál repair whose cost is
proved to be O(√(e·N)). A second, differently organised proof of a general transfer (P2, Ruzsa-split
tower) also survived my reading, and most of it I re-derived. Residual risk is in what I could not do:
neither paper is peer reviewed, **I did not compile either Lean development**, and the constructed
rulers are so large (log₁₀log₁₀ N ≥ 143 for cost < 3 with the proof's constants) that no numerical
experiment can exhibit the asymptotic cost.

---

## 1. Exact statements

### 1.1 P1, definitions and the two theorems used downstream (transcribed from pp. 1–2, 6–7)

*Restricted ruler.* "A complete restricted ruler of span N ≥ 1 is a finite set A ⊆ {0,…,N} such that
for every 1 ≤ d ≤ N there is an a ∈ A with a + d ∈ A." F(N) = min |A|; ρ = lim F(N)²/N.

*Feasibility.* For a finite nonnegative Borel measure μ on ℝ, μ̃(E) = μ(−E), μ∗μ̃ = image of μ⊗μ under
(x,y) ↦ x − y. μ is *feasible* if it is supported on [0,1] and μ∗μ̃ ≥ Leb|[−1,1] "on every Borel set.
This permits atoms, including endpoint atoms." ‖μ‖ = μ([0,1]).

> **Theorem 1.1 (Forward transfer).** For every feasible μ, every real ε > 0 and every natural number
> L, there exist N > L and a complete restricted ruler A of span N with |A|² ≤ (‖μ‖² + ε)N.

> **Theorem 5.1 (All spans and the least feasible mass).** The limit exists and ρ = min over feasible μ
> of ‖μ‖². In particular, for every ε > 0 and all sufficiently large N, every complete restricted ruler
> has squared cost at least ρ − ε and some such ruler has cost at most ρ + ε.

Note the quantifiers: Theorem 1.1 only gives *some* N beyond every threshold (a very sparse sequence).
"All large N" is supplied by the first part of the proof of Theorem 5.1, eq. (5.1):
for every complete seed of span s with k marks, limsup_{N→∞} F(N)²/N ≤ (k+2)²/(s+1).

### 1.2 P1, every lemma the forward direction depends on (statements transcribed; notation normalised)

* **Lemma 2.1 (Window masses).** ν finite nonnegative on [0,1] with ν∗ν̃ ≥ λ·Leb|[−1,1], λ ≥ 0.
  For integers k, t ≥ 1 and n = k + t there are weights 0 ≤ w_i ≤ ‖ν‖ on [n] with Σ_i w_i = t‖ν‖ and
  Σ_{i=0}^{n−1−d} w_i w_{i+d} ≥ λ t(t−1)/k for all 0 ≤ d with d + t ≤ k + 1.
* **Lemma 2.2 (Sampling the grid).** Choose each site i ∈ [n] independently with probability
  0 ≤ p_i ≤ P ≤ 1. Let H ⊆ {1,…,n−1} with m_d = Σ_{i=0}^{n−1−d} p_i p_{i+d} ≥ q + δ (δ > 0) for d ∈ H.
  For any S, K > 0 there are B ⊆ [n] and J ⊆ H such that each d ∈ J has q + 1 vertex-disjoint witness
  pairs in B, and |B|/S + K(|H| − |J|)/n ≤ Σ_i p_i/S + K(12nP²/δ² + 2nP³/δ).
* **Lemma 3.1 (Simultaneous projection).** q prime, B ⊆ [n], J ⊆ {1,…,n−1}; each d ∈ J has a matching
  of q + 1 pairs in B at distance d. Then there is a cylinder (a mark set in B × G, G a vector space over
  F_q, differences measured in ℤ × G) with normalised size s = |S|/√(n|G|) and missing fraction e of the
  targets in [n] × G satisfying (3.1): s ≤ |B|/√(nq), e ≤ 1 − |J|/n + (q+1)/(q(q−1)) + (q+1)/q³.
* **Lemma 4.1 (Cyclic digits).** For every prime u there is S ⊆ ℤ/b, b = u(u−1), with S − S = ℤ/b and
  |S| ≤ u + 4√u + 4.
* **Lemma 4.2 (A common carry).** Given η > 0 and a lower bound for the period there are a larger period
  v and P ⊆ [v] with |P| ≤ (1+η)√v such that for each r ∈ [v] and a ∈ {0,1} there is c ∈ {0,1} with
  r + a − vc ∈ P − P in ℤ; except for at most ηv residues r, one c works for both a.
* **Folding a coordinate (unnumbered, p. 5).** Labels G′ × ℤ/h₀; replace (i, g, t) by
  (h₀(vi + p) + t, g), p ∈ P. New site count n′ = n v h₀; normalised cost ≤ (1+η)s; missing fraction
  ≤ e + η + 1/n. Iterating over m cyclic coordinates with tolerances ≤ min{x/m, (1 + x/(1+s))^{1/m} − 1}:
  scalar seed in [n′], n′ ≥ n, with s′ ≤ s + x and e′ ≤ e + 2/n + x.
* **Completing exceptional bands (unnumbered, p. 5), eq. (4.1).** Digits at period v > n′, tolerance y:
  |A|/√(N+1) ≤ (1+y)s′ + 6√(2e′ + 1/n′), N = n′v − 1, all marks in [0,N], terminal distance covered.
* **(4.2).** Any strict upper bound C on (s + 6√(2e + 5/n))² gives rulers with |A|²/N ≤ C beyond any
  prescribed span.

Context only (not audited): Theorem 7.4 (every feasible measure has ‖μ‖² > K₀ + 1/20000, K₀ = 2 − 2cos θ,
tan θ = θ; no minimiser is reflection symmetric); Section 7.5 (the inference (4.3)→(4.4) of Yang–Liao,
*Sci. Sin. Math.* 52 (2022), fails for the Chen–Gu profile: a positive residual of an autocorrelation
need not have a positive convolution factor dominated by the measure; the factorisation would force
∫(1−cos y)dσ > 0.010 while the identity allows < 0.0024). Consequence drawn by P1: the transfer plus a
certified feasible profile gives d\* ≤ ρ < 2.436778, contradicting Yang–Liao's published d\* > 2.4421.
P1's own certified upper bound is U_lin = 2.4367766394155663… (Lemma 7.2).

### 1.3 P1, embedded Lean 4 development (Appendices B–D, pp. 27–164)

Recovered with my own extractor: 50 files, **all 50 match the SHA-256 digests printed in the PDF**;
39 `.lean` files, toolchain `leanprover/lean4:v4.24.0`, Mathlib `v4.24.0`.

Definitions (verbatim):

```lean
def IsRuler (N : ℕ) (A : Finset ℕ) : Prop :=
  (∀ a ∈ A, a ≤ N) ∧ (∀ d, 0 < d → d ≤ N → ∃ a ∈ A, a + d ∈ A)          -- SparseRulers/Basic.lean
def Feasible (μ : Measure ℝ) : Prop :=
  μ (Icc (0:ℝ) 1)ᶜ = 0 ∧ volume.restrict (Icc (-1:ℝ) 1) ≤ μ.conv (μ.map (fun x ↦ -x))  -- MeasureGrid.lean
```

Top-level statements (verbatim, `exact-constant/Transfer.lean`, `RulerMinimum.lean`, `AllSpans.lean`,
`Variational.lean`):

```lean
theorem feasible_to_rulers (μ : Measure ℝ) [IsFiniteMeasure μ] (hμ : Feasible μ)
    {ε : ℝ} (hε : 0 < ε) (L : ℕ) :
    ∃ N > L, ∃ A : Finset ℕ, IsRuler N A ∧
      (A.card : ℝ)^2 ≤ ((μ.real (Set.Icc 0 1))^2 + ε) * N
theorem hasSquaredCost_of_feasible (μ : Measure ℝ) [IsFiniteMeasure μ] (hμ : Feasible μ)
    {c : ℚ} (hc : (μ.real (Set.Icc 0 1))^2 ≤ c) {η : ℚ} (hη : 0 < η) : HasSquaredCost (c+η)
theorem Reference.tendsto_ruler_minimum :
    Tendsto (fun N : ℕ ↦ (F N : ℝ)/Real.sqrt N) atTop (𝓝 rulerConstant)
theorem Reference.rulerConstant_le_mass (μ : Measure ℝ) [IsFiniteMeasure μ]
    (hμ : Feasible μ) : rulerConstant ≤ μ.real (Set.Icc 0 1)
theorem Reference.rulerConstant_eq_inf : rulerConstant = sInf feasibleMasses
```

Here `F N` is the minimum cardinality over the Formal-Conjectures-style set `rulers N` (subsets of
`range (N+1)` measuring every k ≤ N, zero included; `Bridge.lean` proves it agrees with `IsRuler` for
N > 0), `rulerConstant := sInf {(F(n+1)+7)/√(n+1)}`, and
`feasibleMasses := {x | ∃ μ, IsFiniteMeasure μ ∧ Feasible μ ∧ μ.real (Icc 0 1) = x}`.

Assessment of the *statements*: they are the real Erdős-170 quantities, unconditional, with the general
measure class (Mathlib measures, setwise domination, complement-null support so endpoint atoms are
allowed). `feasible_to_rulers` is literally Theorem 1.1; `tendsto_ruler_minimum` + `rulerConstant_eq_inf`
is Theorem 5.1 without attainment (attainment is proved only in the text by weak compactness).
No hypothesis carries hidden content.

Escape-hatch audit (grep over the 39 files): **0** occurrences of `sorry`, `admit`, `axiom`,
`native_decide`, `unsafe`, `implemented_by`, `extern`, `opaque`. `decide` occurs 27 times, only on small
closed arithmetic facts (e.g. `2 ≤ 2^2`, `9^4 ≤ 2*8^4`, a 12-term weight sum). The paper states the axiom
report is `propext, Classical.choice, Quot.sound`. The proof bodies I read (`Transfer.lean` in full,
`ProjectedCylinder.project_matchings` in full, headers of all files on the forward path) are substantive
and mirror the paper lemma by lemma (`MeasureGrid.window_masses` = L2.1, `MatchingSample.select_rows` =
L2.2, `Projection.project_matchings` = L3.1, `CyclicBasis.ruzsa` = L4.1,
`CarryDigits.arbitrarily_large` = L4.2, `Fold.fold`/`Reduce.reduce_vector` = folding,
`Repair.repair_bound` = (4.1)). **I did not compile it**; the AIRR record lists "Lean 4: Not assessed"
and its model reviewers state they did not execute Lean either. So "Lean-verified" is, for P1, an
unconfirmed author claim.

### 1.4 P2 (Eriksson), Definition 1.1, Theorem 1.2, Corollary 1.3

*Profile.* b = (b₀,…,b_{ν−1}; b_L, b_R), all ≥ 0, |b| = Σ b_a + b_L + b_R, b_k := 0 for k ≥ ν, and
C₊(β,ω)(i,e) := ν(Σ_{a=0}^{ν−1} β_a ω_{a+i+e} + β_L ω_i + ω_R β_{ν−1−i}), C₋(β,ω) := C₊(ω,β).

> **Theorem 1.2.** Let ν ≥ 2 and let b be any discrete height profile with C₊(b,b)(i,e) ≥ 1 for all
> 0 ≤ i < ν and e ∈ {0,1}. Then for every ε > 0 and every L ∈ ℕ there exist N > L and a complete
> restricted sparse ruler A ⊆ {0,…,N} with |A|²/N ≤ |b|² + ε. (Consequently, with the Rédei–Rényi
> limit-existence theorem, c² ≤ |b|².)

> **Corollary 1.3 (Exact continuous autocorrelation characterisation).** With
> 𝒜 := inf{μ([0,1])² : μ ∈ M₊([0,1]), (μ∗μ̃)(U) ≥ λ(U) for all Borel U ⊆ [−1,1]}: c² = 𝒜, and the
> infimum is attained.

(The task brief calls Corollary 1.3 "the numerical bound"; in the v1 PDF the numerical results are
Theorem 1.4, c² ≤ 24374156320573504/10¹⁶, and Theorem 1.5, 16|A|² ≤ 39N for arbitrarily large N.)
P2 says explicitly that Corollary 1.3 "is not separately formalized in Lean".

### 1.5 R2, Lean 4.31.0 / Mathlib v4.31.0, top-level statements (`AutocorrRulers/Main.lean`, verbatim)

```lean
def IsCompleteRestrictedRuler (N : ℕ) (A : Finset ℕ) : Prop :=
  (∀ a ∈ A, a ≤ N) ∧ ∀ d : ℕ, 1 ≤ d → d ≤ N → ∃ a ∈ A, a + d ∈ A
theorem erdos_170_autocorrelation_bound {ν : ℕ} (hν : 2 ≤ ν) (b : HeightProfile ν)
    (hb : ∀ i : Fin ν, ∀ e : Fin 2, 1 ≤ CPlus b b i e) (ε : ℝ) (hε : 0 < ε) (L : ℕ) :
    ∃ N > L, ∃ A : Finset ℕ, IsCompleteRestrictedRuler N A ∧
      ((A.card : ℝ) ^ 2 / (N : ℝ) ≤ b.mass ^ 2 + ε)
theorem erdos_170_exact_bound (ε : ℝ) (hε : 0 < ε) (L : ℕ) :
    ∃ N > L, ∃ A : Finset ℕ, IsCompleteRestrictedRuler N A ∧
      ((A.card : ℝ) ^ 2 / (N : ℝ) ≤ (24374156320573504 : ℝ) / 10000000000000000 + ε)
theorem erdos_170_39_16 (L : ℕ) :
    ∃ N > L, ∃ A : Finset ℕ, IsCompleteRestrictedRuler N A ∧ 16 * A.card ^ 2 ≤ 39 * N
```

`HeightProfile ν` = real `bins : Fin ν → ℝ`, `atomL`, `atomR`, all ≥ 0; `CPlus` is exactly C₊ above.
The statements are about the real quantity ("arbitrarily large N", i.e. a liminf-type statement); the
limit c² itself and the measure-theoretic infimum 𝒜 do **not** appear in the Lean. No hypothesis carries
hidden content. Escape hatches: the only occurrences of `sorry`/`native_decide` in the `.lean` files are
inside doc comments (`AutocorrRulers/CertData.lean:4`, `AutocorrRulers/Main.lean:13`, both saying "zero");
no `axiom`, `admit`, `unsafe`. The ν = 2000 certificate is checked by kernel `decide` in 8 slices
(`AutocorrRulers/Check/Slice0..7.lean`), and I re-checked its 4000 inequalities with my own exact code. CI workflow builds and
greps the axiom report, but **I could not query the CI status** (GitHub API not enabled for this
session) and did not build.

---

## 2. The construction (P1), concretely

Input: feasible μ, M = ‖μ‖, ε > 0, threshold L.

**Parameters (proof of Theorem 1.1, p. 6).** s₀ > 0 with (M + s₀ + 6√(7s₀))² < M² + ε; integer
D > max(2, 2/s₀); K = (M+s₀)/s₀; R = 48D⁸M² + 4D⁷M³; a prime q > 2 + 2D² + DM + KR/s₀ + 5/s₀;
t = q³, k = (D²−1)t, n = D²t.

1. **Discretisation (Lemma 2.1, deterministic, no rounding of masses).** A point x ∈ [0,1] "occupies"
   the t consecutive sites ⌊kx⌋,…,⌊kx⌋+t−1 of [n]; w_i = μ-mass of the points occupying i. So an atom
   is spread evenly over a block of t sites and a density is smoothed by a width-t window. Exact
   identities: Σw_i = tM, Σ_i w_i w_{i+d} = ∬(t − |b_y − b_x − d|)₊ dμdμ ≥ t(t−1)/k for 0 ≤ d ≤ k+1−t.
   The slack that the later steps need is created *here* (k = (D²−1)t bins on n = D²t sites), not
   assumed of μ.
2. **Base sample at multiplicity q (Lemma 2.2, probabilistic method).** p_i = (D/q)w_i ≤ DM/q < 1,
   independent. Expected number of base pairs at distance d ∈ H = {1,…,k−t}:
   m_d ≥ (D²/(D²−1))(q − q⁻²) ≥ q + q/(2D²). Chebyshev + a triple-count give, per row, ≥ q+1
   *vertex-disjoint* pairs except with probability ≤ R/q; a first-moment argument on
   |B|/√(nq) + K·(failed rows)/n fixes one outcome with |B| ≤ (M+s₀)√(nq) and ≤ s₀n failed rows.
   Accounting: |B| ≈ M·Dq², i.e. the base is √q times denser than a ruler; each distance is hit ≈ q times.
3. **One algebraic fibre per base site (Lemma 3.1).** h = |J|+1, V = F_q^{2h+1}, G = V\*. Row d gets a
   private plane E_d; its q+1 disjoint pairs are put in bijection with the q+1 lines of E_d. Site b gets
   U_b = (its line in each row block, a private line where unmatched) ⊕ 2 private lines, dim h+1; a
   uniformly random linear T: W → V; fibre F_b = T(U_b)^⊥ ⊂ G, dimension h, |F_b| = q^h = √(|G|/q).
   Marks S = {(b,f): f ∈ F_b}: |S| ≤ |B|q^h, s = |S|/√(n|G|) ≤ |B|/√(nq) ≤ M + s₀.
   For a (regular) pair {b,b+d} with line L: F_{b+d} − F_b = T(L)^⊥, a hyperplane (1/q of G). The q+1
   hyperplanes of row d form a pencil whose union is all of G: **this is the near-tiling** – redundancy
   (q+1)/q, and atom×atom, atom×density, density×density pairs are all treated identically as base pairs.
   Averaging over T: e ≤ 1 − |J|/n + (q+1)/(q(q−1)) + (q+1)/q³ ≤ 3s₀.
4. **Folding the 2h+1 cyclic coordinates into the integer line (Lemmas 4.1–4.2, p. 5).** One
   coordinate ℤ/q at a time: (i,g,t) ↦ (q(vi+p)+t, g), p ∈ P, where P ⊆ [v] is a product of translated
   Ruzsa-type cyclic difference covers mod u(u−1) with the *common-carry* property. Cost ×(1+η); loss
   + η + 1/n. Result: a scalar seed S′ ⊆ [n′] with s′ ≤ s + x, e′ ≤ e + 2/n + x.
5. **Digit product and repair (p. 5).** A₀ = vS′ + P ⊆ [n′v] with v > n′. Band [jv,(j+1)v) is fully
   measured when j and j+1 are coarse differences. Bad bands (the last one and those adjacent to an
   exceptional coarse difference): H ≤ 2n′e′+1. Add the block [l], l = ⌊√(Hv)⌋+1, and the right
   endpoints of chunks of ≤ l consecutive integers of every bad band: ≤ 3l ≤ 6√(Hv) marks.
   N = n′v − 1; 0 ∈ [l] and N is the last right endpoint.
6. **Every span (Theorem 5.1).** Fixed seed (span s, k marks), any large N: largest prime u with
   (s+1)u(u−1) ≤ N+1, v = u(u−1), ruler vB + P plus a tail repair of J = N − sv distances with
   ≤ 2√J + 2 marks.

**Cardinality.** |A|/√(N+1) ≤ (1+y)(s+x) + 6√(2(e + 2/n + x) + 1/n′) → (as x,y ↓ 0)
s + 6√(2e + 5/n) ≤ M + s₀ + 6√(7s₀). So |A|² ≤ (M² + ε)N.

**Class of measures.** All finite nonnegative Borel measures supported in [0,1] with setwise
domination: atoms anywhere (endpoints included), singular parts, unbounded densities, gaps. Not only
piecewise-constant or finite profiles. **No density-approximation step is needed**; Lemma 2.1 acts on μ
itself. (P2 instead needs a ν-bin profile and gets general μ by a moving average in the proof of
Corollary 1.3, which is on paper only.)

**P2's construction in brief.** Parabola "double-fibre" seed in [n] × ℤ/P; then K "Ruzsa-split" steps,
each adjoining coordinates (ℤ/(p₀−1) × F_{p₀}) × F_q^{2h}: old marks get the part A of Ruzsa's set
{(j,g^j)} and h-dimensional subspaces P_s; a small fraction γ ≈ λ of *partner* marks (heights sampled
without replacement, ≈(1+ε)q forward and backward partners per target) get the part B and
(h−1)-dimensional subspaces R_y; differences in A−A inherit old coverage, B−A and A−B are covered by
q+1 edges through a deterministic hyperplane cover, B−B (fraction γ²) is discarded. The profile obeys
β′ = αβ + γω with α+γ < 1 < α+γ(1+ε_b), sizes σ′ ≤ ασ + γ(|ω| + 2/q), exceptions e′ ≤ α²e + E_step.
Then the same folding and patching as P1.

---

## 3. Step-by-step verification

Verdicts: VERIFIED = re-derived by me (and, where finite, also checked exactly by my code);
PLAUSIBLE = read, no error found, not fully re-derived.

| # | Step (P1 unless noted) | Verdict | What I did |
|---|---|---|---|
| 1 | Lemma 2.1 window masses | **VERIFIED** | Re-derived (count (t−\|b_y−b_x−d\|)₊ = #{0≤r<t: \|b_y−b_x−d\| ≤ r}, integrality step, lag intervals inside [−1,1] need d+t ≤ k+1). Exact rational check for 3 measures incl. the Chen–Gu atom+gap+polynomial profile (E1, E7). |
| 2 | Lemma 2.2 sampling | **VERIFIED** | Re-derived Var Z ≤ 3m_d, the deletion rule (leaves exactly Z − C disjoint pairs), Chebyshev/Markov, first-moment selection. Exact identity checked on 2000 random instances (E2). |
| 3 | Lemma 3.1 simultaneous projection | **VERIFIED** | Re-derived: block-wise U_b ∩ U_{b′} = L (distinct lines in other rows because a pair has one distance), dim count, T(U_b)^⊥ + T(U_{b′})^⊥ = T(L)^⊥ for regular edges, P(irregular) < 1/(q−1), charging argument. Exact brute force over F₃⁷ and F₅⁷ (E3). |
| 4 | Lemma 4.1 cyclic digits | **VERIFIED** | Re-derived; exact for all primes 3 ≤ u ≤ 61 (E4). |
| 5 | Lemma 4.2 common carry | **VERIFIED** | Re-derived (three translates, l = ⌊b/4⌋, one good digit synchronises the carries, telescoping sum). Exact for 8 (u,a₀) (E4). |
| 6 | Folding a coordinate | **VERIFIED** | Re-derived the identity h₀(v(j+c)+r+a−vc)+b−h₀a = h₀(vj+r)+b and the three loss terms; exact on 30 random cylinders (E5) and 5 chained folds (toy pipeline). |
| 7 | Completing exceptional bands, (4.1), (4.2) | **VERIFIED** | Re-derived H ≤ 2n′e′+1, l ≤ v, count ≤ 3l ≤ 6√(Hv), containment, endpoints. 8 genuine rulers verified by bitset (E6). |
| 8 | Proof of Thm 1.1 (parameter bookkeeping) | **VERIFIED** | Re-derived every inequality: (D²+1)q³ ≥ 2D⁴, failure bound = R/q, Σp_i/√(nq) = M, 2/D² ≤ s₀, 4/q ≤ s₀, e ≤ 3s₀, 5/n ≤ s₀, absorption of (N+1)/N. |
| 9 | Thm 5.1, extension to every span, eq. (5.1) | **VERIFIED** | Re-derived; exact rulers of prescribed spans 10007, 123456, 1000003 (E9). Prime gaps: cited (PNT); the Lean replaces PNT by an elementary argument (read only). |
| 10 | Thm 5.1, converse by weak compactness | PLAUSIBLE | Read; standard; "not in question". |
| 11 | P2 Cor. 1.3, measure → profile (moving average) | **VERIFIED** | Re-derived the identity ν Σ b_a b_{a+s} = ((M+w)/w²) Σ max(0, w−\|j−p−s\|) m_j m_p, the tent-kernel bound and the tail repair δ = √((2w−1)/ν). |
| 12 | P2 Lemma 2.1 (Ruzsa partition), 3.2 (forward mean), 3.3 (hypergeometric Chebyshev), 3.4 (hyperplane cover), Thm 3.5, Lemma 4.1 (seed) | **VERIFIED** | Re-derived by hand, incl. D_b ∩ D′_y ⊆ F·const_d(w,z₀) in L3.4 and the five exception classes of Thm 3.5. L3.4 also checked exactly on instances over F₂ (E = F₁₆) and F₃ (E = F₂₇) with matched and unmatched vertices (`check_p2_hyperplane_cover.py`). |
| 13 | P2 backward mean bound; final parameter schedule of Thm 1.2 | PLAUSIBLE | Read; recursions re-derived (σ_k ≤ α^kσ₁ + (1+ε_b)\|b\| + 2/q; e_k ≤ α^{2k} + E_step/(1−α²)); individual numeric inequalities of the schedule not all re-checked. |
| 14 | P2 ν = 2000 certificate (4000 integer inequalities, mass² = 24374156320573504/10¹⁶) | **VERIFIED** (exact computation) | Own exact code on the repo's JSON *data*; the list in `CertData.lean` equals that data. min C₊ = 1.0000012978 at (i,e) = (1676,1). |

No GAP and no ERROR found on the forward path of either paper.

### The seven attention points

**(a) A ⊆ {0..N}, 0 and N marks.** vS′ + P ⊆ [n′v] since S′ ⊆ [n′], P ⊆ [v]; l ≤ v because H ≤ n′ < v;
right endpoints lie in bands; N = n′v − 1 is the right endpoint of the last chunk of the last band (always
declared bad), 0 ∈ [l]. Same in the every-span step (N itself is added). Verified exactly in E6, E9 and the
toy pipeline.

**(b) Every distance 1..N.** Good band j (j and j+1 both coarse differences, j < n′−1): d = jv + r,
r − vc ∈ P − P for some c ∈ {0,1}, (j + c) ∈ S′ − S′. Bad bands, including the terminal one, are covered
chunk by chunk by (right endpoint) − [l]. Distances near 0 are in band 0, which is either good or patched.
Nothing is "almost all".

**(c) Cost of patching.** This is done correctly and is the right kind of argument: the holes are not an
arbitrary o(N) set. Missing targets are tracked as a *fraction e of coarse rows* through every stage
(each fold maps old exceptions injectively, row by row); after the final product each exceptional coarse
difference spoils at most two whole bands of length v, so the holes sit in H ≤ (2e′ + 1/n′)n′ intervals
of length v, and H·(v/l) + l ≤ 3l ≈ 6√(Hv) = 6√(2e′ + 1/n′)·√(N+1) marks repair them. The patch is
Θ(√e′)·√N with e′ ≤ 3s₀ + … as small as desired; it is not claimed (nor needed) to be o(√N) for a fixed
construction.

**(d) Rounding / carries / mass.** No rounding of masses anywhere (window masses are exact; base sites
are 0/1; fibres have exactly q^h points). Carries: Lemma 4.2 forces the *same* outgoing carry for both
incoming bits on all but ηv residues, which is exactly what the fold needs because the old target
(j + c, g, b) must be chosen before the tag wrap bit a is known. |A| ≤ (M + s₀ + 6√(7s₀) + o(1))√N.

**(e) Quantifiers.** s₀(ε,M) → D → K,R → q → t,k,n → (B,J) → T (dimension m = 2h+1 now fixed) →
x,y > 0 by continuity → per-fold tolerances and periods → n′ → final period v > n′, large enough that
N > max(L, C′/(C−C′)). Sequential, no circularity. Theorem 1.1 yields only special N; all N via (5.1).

**(f) Independent sampling?** Yes for the *base* B ⊆ [n] (Lemma 2.2), no for the ruler. CG Theorem A.2
concerns selecting ruler positions independently with p\* = o(1) and expected multiplicity O(1) per
distance, then completing; there a fraction β = exp(−(m̄²−ā²)/2) ≈ 0.36 of distances is missed. P1 samples
at multiplicity ≈ q(1 + 1/(2D²)) with q → ∞, so rows fail with probability O(1/q), and then places
q^h marks above each sampled site as a subspace determined by one shared linear map — a strongly
correlated structure. CG themselves write that correlated constructions are "not ruled out". No conflict.
(P2 does the same with hypergeometric partner samples at multiplicity (1+ε)q.)

**(g) Near-tiling with almost no slack.** Pairs of marks in the cylinder at a row d ∈ J: (q+1)·q^{2h}
for q^{2h+1} targets, redundancy 1 + 1/q. Base pairs beyond the q+1 designated ones are simply unused:
at a tight lag their expected number is ≈ q/(D²−1), and at lags where the autocorrelation density exceeds
1 the unused surplus is the measure's own redundancy (on average M²/2 − 1), which is already paid for in
M. All construction-side waste factors (1 + 1/q, D²/(D²−1), (1+η) per fold, the repair) tend to 1 or 0,
so the cost tends to M², whatever M² is.

### Minor defects (do not affect validity)

1. Lemma 2.2 does not say that q is a nonnegative integer (needed for "matching of size at most q").
2. Lemma 3.1's cylinder is stated "in B × G" but B is a set of heights in [n]; harmless.
3. P1's PDF stamp line reads "13 Dec 2026" while the AIRR record says v1 · 2026-12-03 (the PDF hash
   equals the canonical hash on the record).
4. Theorem 1.1 is, as stated, only a statement about infinitely many N; readers must combine it with (5.1).

Not a defect: in machine-extracted text the radicals of (4.1), (4.2) and "6√7s₀" look mis-scoped (an AIRR
screening note flags this). I rendered pp. 5–6 (`sources/p1_page_images/`): the PDF displays are correct,
6√(2e′ + 1/n′), (s + 6√(2e + 5/n))² and 6√(7s₀), and agree with the proof and with `Repair.repair_bound`.

---

## 4. Applicability to our measure

μ = δ₀ + h(x)dx on [t₁,1], t₁ ≈ 0.160197, h ≥ 0 piecewise polynomial, and
g(t) := h(t) + ∫h(x)h(x+t)dx ≥ T′ := T − 10⁻³⁰ for every lag t ∈ (0,1]. Put μ′ = μ/√T′.

**P1 Theorem 1.1 / 5.1 — hypotheses, one by one.**

| Hypothesis | Status for μ′ |
|---|---|
| finite, nonnegative Borel measure | satisfied given the certified h ≥ 0 |
| supported on [0,1] | satisfied (atom at the endpoint 0 is explicitly allowed; Lean: `μ (Icc 0 1)ᶜ = 0`) |
| μ′∗μ̃′ ≥ Leb on every Borel subset of [−1,1] | satisfied: μ∗μ̃ = δ₀ (atom×atom) + g(\|t\|)dt on (−1,1) with g ≥ T′; a.e. would suffice; the lag-0 atom is surplus |
| bounded/continuous density, no atoms, positive density on (0,t₁), slack on (t₁,1] | **not required** |

Nothing is violated. In the construction the atom becomes a block of t equal-weight base sites, the gap
(0,t₁) becomes never-sampled sites, lags in the plateau region are served by atom-block × plateau-window
pairs, and rows within 2t of the end are sacrificed and repaired (fraction 2/D² ≤ s₀). **No strictly
feasible perturbation is needed**: the "+ε" of the theorem absorbs tightness. Conclusion (conditional on
your certificate of h ≥ 0 and g ≥ T′): ρ ≤ (1 + ∫h)²/T′ = 2.4367766378020918359…, as a non-strict
inequality, and F(N)²/N ≤ that + o(1) for **all** N by (5.1). For comparison P1's own certified bound is
U_lin = 2.4367766394155663…, so the measure improves it by 1.6·10⁻⁹. (E7 confirms Lemma 2.1 exactly on a
measure of the same type, the Chen–Gu profile a·δ₀ + gap + polynomial ramp + plateau.)

**P2 Theorem 1.2.** Needs a discrete profile with C₊(b,b)(i,e) ≥ 1 for *both* e, i.e. the discrete
autocorrelation at shifts i and i+1. Binning a tight measure into ν bins (b_L = 1/√T′, b_R = 0,
b_a = ∫_bin h/√T′) will in general violate this by O(1/ν), so one must (a) rescale by 1 + O(1/ν) and
certify 2ν integer inequalities (a strictly feasible perturbation is then needed and is available by
scaling: (1+δ)μ′ has margin ≈ 2δ at cost factor (1+δ)²), or (b) use the moving-average construction of
Corollary 1.3 (verified by me, not in Lean), whose mass overhead 2√((6k−1)/(3k(k+1))) → 0. Eriksson's own
ν = 2000 certificate loses ≈ 6·10⁻⁴ (2.43742 vs ≈2.43678).

---

## 5. Falsification experiment

**The experiment as requested (run the construction at N ≈ 10⁴–10⁶ and compare |A|²/N with M²) is
impossible, and that is a finding.** The construction is explicit up to two probabilistic-method
selections (the sample B and the linear map T; both can be found by sampling and checking), but its
size is galactic: the group has 2h+1 ≈ 2n coordinates with n = D²q³, and each coordinate multiplies
the span by at least 2q.

* With the proof's own constants (program E8): cost < 3 for M² = 2.43678 forces s₀ ≤ 1.16·10⁻⁴,
  D = 17253, q > 1.07·10⁴⁴, n ≈ 10¹⁴¹, hence **log₁₀ log₁₀ N ≥ 143**; cost < M² + 10⁻³ forces
  log₁₀ log₁₀ N ≥ 317.
* Heuristic lower estimate for this construction with optimised constants (my estimate, *not* a
  proof): the repair term 6√(2e) < 0.17 needs e < 4·10⁻⁴, hence D ≥ 71 (rows beyond k−t are a fraction
  2/D²); concentration needs q/(2D²) ≫ √q, hence q ≳ 10⁹; p_i ≤ 1 on the atom block needs
  t ≳ 0.4·qD²; so n = D²t ≳ 10¹⁶ group coordinates and N > 10^(10¹⁷).
* A minimal instance in which every stage is non-empty (q = 2, six base sites, one matched row, five
  folds at period 2, final period 6162) already has N = 37 859 327.

So no finite computation can show a cost below 3, and equally none can refute the asymptotic claim.
What I did instead (all exact unless marked; logs in `programs/*.out`):

| Check | Result |
|---|---|
| Calibration of my bitset verifier on Wichmann W(r,2r+1) | N=10620: 2.9834; N=101016: 2.9946; N=1007460: 2.9983 (matches your calibration values) |
| E1 Lemma 2.1, δ₀+Leb and the Wichmann limit profile (exactly feasible, floor exactly 12 at mass 6 ⇒ M² = 3) | inequality holds for all rows, 5 grids; min LHS/RHS 1.082, 1.039 |
| E7 Lemma 2.1 on the Chen–Gu atom+gap+polynomial profile, λ = 0.9999999984699 | holds for all rows; (k,t) = (200,10), (600,30), (1500,50): min LHS/RHS = 1.100, 1.0333, 1.020; raw mass 1.561018228470523 reproduces CG's m |
| E2 Lemma 2.2 deletion rule | matching size = Z − C, 2000 instances; Monte Carlo (q=13): row failure rate 0.004 |
| E3 Lemma 3.1 over F₃⁷ and F₅⁷ (two rows) | fibres have exactly q^h points; regular edge ⇒ differences = the hyperplane T(L)^⊥; row fully covered when all q+1 edges regular; mean missing fraction from designated edges 0.407 (q=3, 200 maps) and 0.253 (q=5, 12 maps) vs Lemma bound 0.815 and 0.348; exact P(irregular) 0.4397 < 1/2 and 0.2397 < 1/4 |
| E4 Lemmas 4.1/4.2 | S−S = ℤ/u(u−1) for all primes ≤ 61; common carry for (u,a₀) ∈ {5,7}×{1,2}, (11,1),(13,1),(23,1),(47,1): unsynchronised residues 15–24 % at a₀=1 (bound 95.8 %), 2.2–2.8 % at a₀=2 (bound 91.8 %) |
| E5 fold | 30 random cylinders: every target promised by the lemma is measured; loss bound holds |
| E6 completion | 8 genuine complete rulers (N up to 65279), 0 and N marks, \|A\|/√(N+1) ≤ (4.1) bound |
| E9 every span | complete rulers of spans exactly 10007, 123456, 1000003 from seeds of span 6 and 123; costs 10.0→6.8 and 13.2→7.5, decreasing towards (k+2)²/(s+1) = 5.14, 3.56 |
| Toy end-to-end pipeline (measure δ₀+δ₁+Leb, M² = 9; q=2, n=6, 1 row, 5 folds, final period 6162) | cylinder: 24 marks, s = 1.732; scalar seed n′ = 6144, 768 marks, all 4077 promised heights measured; **final ruler N = 37 859 327, \|A\| = 87 130, complete (every distance 1..N, exact bitset, 120 s), 0 and N marks, \|A\|²/N = 200.5** (bound (4.1): 227.8) |
| P2 certificate | 4000 integer inequalities hold; mass² = 2.4374156320573504 < 39/16 |
| P2 Lemma 3.4 (hyperplane cover), q = 2 and 3, two rows | D_b + D_b′ = W; D_b ∩ D′_y is exactly the line F·const_d(w,z₀) for every edge; the q+1 normals of a row are the q+1 lines of a plane ⇒ cover |

Interpretation: the plumbing (containment, endpoints, every distance, carry bookkeeping, repair count)
is correct on real instances, and the two quantitative mechanisms where "almost no slack" could fail —
the hyperplane pencil and the common-carry digits — behave exactly as the lemmas say. The cost 200.5 of
the toy ruler is *not* evidence against the theorem: at q = 2 with one covered row the bound itself is
227.8. Why this differs from the failed "quantiles + greedy completion" (≈4.8–5.3): that is a
multiplicity-1 discretisation, in which every distance has only O(1) candidate representations and a
constant fraction is missed (CG's Theorem A.2 quantifies the analogous loss for independent sampling:
≈36 % of distances missed, hence ≥ 1.7766√L marks after any completion); here the measure is discretised
at multiplicity q and de-multiplied algebraically, so the missed fraction is O(1/q) + O(1/D²).

---

## 6. Bottom line

**(i) The forward-transfer proof checks out.** P1's Theorem 1.1 and the limsup half of Theorem 5.1 are
correct as far as a line-by-line re-derivation plus exact small-scale checks can establish. I could not
find a counterexample to any lemma and found no missing lemma.

Residual risk, in decreasing order of importance:

1. **Lean not compiled by me, and no third-party build on record for P1.** The embedded Lean (hashes
   verified) states exactly the right theorems with no `sorry`/`axiom`/`native_decide`, but whether it
   type-checks is unconfirmed. A sandboxed `lake build` of P1's project (Lean 4.24.0) and of R2
   (Lean 4.31.0) is the single most valuable remaining check; it needs no paid resource.
2. **No peer review**; P1 is anonymous and "not yet screened", P2 "screened" by AI models only.
3. **External inconsistency:** transfer + any certified feasible measure below 2.4421 contradicts the
   published Yang–Liao bound d\* > 2.4421 (and would also lower the classical Golay-type upper bounds for
   *unrestricted* difference bases, ≈2.65 from memory, not checked). P1 §7.5 locates a specific false
   step in Yang–Liao; I read §7.5 (PLAUSIBLE) but did not read Yang–Liao's paper. Two proofs of the
   transfer that I checked independently point the same way, but this is an extraordinary consequence.
4. **Non-effectivity:** no ruler of feasible size is produced; nothing can be confirmed numerically.
5. My own possible error in a hand derivation; mitigated by the exact checks and by P2.

**What Eriksson's Lean development proves (according to its source; not compiled by me).**
End-to-end and unconditional: (1) a *general* discrete transfer — every ν-bin profile with C₊ ≥ 1 gives
complete restricted rulers with |A|²/N ≤ |b|² + ε for arbitrarily large N; (2) the specific bound
2.4374156320573504 + ε; (3) 16|A|² ≤ 39N for arbitrarily large N. **Not in Lean:** the limit c² (existence
is cited from Rédei–Rényi), the measure-theoretic infimum, and Corollary 1.3 (measure → profile and the
compactness converse), which are paper proofs. So it is a general transfer, not just 39/16, but general
measures are reached only through a paper argument (which I verified). P1's Lean, by contrast, states the
measure-level theorem and the limit identity directly.

---

## 7. Claim table

| Claim | Evidence level |
|---|---|
| P1 Lemmas 2.1, 2.2, 3.1, 4.1, 4.2, fold, completion, (4.1), (4.2), proof of Thm 1.1 | ordinary proof re-derived by me; finite mechanisms also exact computation on small instances |
| P1 (5.1): limsup F(N)²/N ≤ (k+2)²/(s+1) for every complete seed | re-derived by me; exact computation at 3 spans; prime-gap input cited |
| ρ ≤ ‖μ‖² for every feasible μ (forward transfer, all N) | re-derived by me (Thm 1.1 + (5.1)); Lean statement read-only, not compiled |
| ρ ≥ B\* (compactness), attainment of the minimum | read-only (standard) |
| Existence of lim F(N)/√N | re-derived via (5.1) (also classical: cited) |
| The 50 listings embedded in P1 equal the printed SHA-256 digests | exact computation |
| P1 Lean: faithful top-level statements, no sorry/admit/axiom/native_decide | read-only (static inspection) |
| P1 Lean compiles with axioms propext, Classical.choice, Quot.sound | cited (author claim; unverified) |
| P2 Cor. 1.3 discretisation; Lemmas 2.1, 3.2 (forward), 3.3, 3.4, 4.1; Thm 3.5 | re-derived by me; L3.4 also exact computation on small instances |
| P2 Thm 1.2 final parameter schedule, backward mean bound | read-only |
| P2 ν=2000 certificate: 4000 inequalities, mass² = 24374156320573504/10¹⁶ < 39/16 | exact computation (own code; data = list in `CertData.lean`) |
| R2 Lean: faithful top-level statements, escape hatches only in comments | read-only |
| R2 Lean compiles / CI green | cited (README badge; status not retrievable here) |
| Wichmann costs 2.9834 / 2.9946 / 2.9983 at N = 10620 / 101016 / 1007460 | exact computation |
| Wichmann limit profile is exactly feasible with M² = 3 | exact computation (rational) |
| Toy pipeline ruler N = 37 859 327, \|A\| = 87 130 is complete | exact computation |
| log₁₀log₁₀ N ≥ 143 to get below 3 with the proof's constants | exact evaluation of the proof's parameter rules (floating arithmetic on exponents) |
| N > 10^(10¹⁷) for this construction even with optimised constants | heuristic estimate of mine, not proved |
| Our measure satisfies all hypotheses of P1 Thm 1.1; ρ ≤ 2.4367766378020918359… | re-derived, **conditional** on your certificate (h ≥ 0, g ≥ T − 10⁻³⁰), which I have not seen |
| CG Theorem A.2 (independent sampling ⇒ ≥ 1.7766√L) and its stated scope | read-only (text via alphaXiv reader; arXiv direct download blocked) |
| P1 Theorem 7.4, §7.5; Yang–Liao; Leech; Erdős–Gál; Rédei–Rényi; Kravitz | cited / read-only as noted; not audited |

### Not verified (explicit list)

* Compilation of either Lean project; GitHub CI status.
* P1 Sections 5.1, 6, 7 (variational conditions, factorial series, numerical enclosure, Theorem 7.4)
  and all Sage certificates — outside the forward path, not audited.
* Yang–Liao's paper and the correctness of P1's criticism beyond its internal logic.
* CG's certificate for their profile (E7 only reproduces their mass and uses the floor as given).
* Your own certificate of the measure with squared mass 2.43677663780209….

### Files

* `REPORT.md` (this file)
* `sources/SOURCES.txt`; `sources/airr_p1_v1.pdf`, `airr_p1_v1_page.html`, `airr_p1_v1.txt`,
  `airr_p1_v1_raw.txt`; `sources/p1_embedded/` (50 recovered listings); `sources/p1_page_images/`
  (rendered pp. 2–7 of P1, used to read the displays); `sources/airr_p2_v1.pdf`,
  `airr_p2_v1_page.html`, `airr_p2_v1.txt`; `sources/eriksson_repo/repo/` (git clone);
  `sources/chen_gu/` (reader text and the blocked-download response)
* `programs/extract_embedded.py` (recovers and hash-checks the listings)
* `programs/lemma_checks.py` + `lemma_checks.out` (E1–E9)
* `programs/toy_pipeline.py` + `toy_pipeline.out` (Wichmann calibration, end-to-end toy ruler)
* `programs/check_eriksson_cert.py` + `.out` (exact check of the ν=2000 certificate data)
* `programs/check_p2_hyperplane_cover.py` + `.out` (exact small-instance check of P2 Lemma 3.4)

### Provenance notes

* Could not be fetched: the arXiv PDF of CG (egress policy, HTTP 403; the alphaXiv reader text was used
  instead) and the GitHub Actions status of R2 (API not enabled for this session). Neither was retried.
* The task rules were followed: no posting, pushing, contacting, paid service, Lean build, or execution of
  code from the papers or repository; writes only under `/home/claude/transfer-audit/`.
* `programs/__pycache__/` is a by-product of importing my own module and can be ignored.
* One web search (no pages fetched beyond the result snippets) found no independent confirmation or
  refutation of the AIRR transfer claims. A third-party mirror of erdosproblems.com/170
  (primereboot.pages.dev/erdos/problem/170, "Last verified: January 13, 2026") still lists the limit as
  lying in [1.56, √3]; this predates both AIRR papers and is context only.
