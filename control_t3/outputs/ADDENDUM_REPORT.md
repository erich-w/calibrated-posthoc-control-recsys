# CONTROL-T3 (ADDENDUM-1) — per-stage report

Written from results JSONs + `outputs/DECISION7.md` only. All work is post-`phase2-freeze`,
pre-registered, and lands as thesis addenda (v1.2) labeled post-freeze. `phase2-freeze` and
`EACA_Onion` were never touched; no frozen gate was recomputed or reinterpreted. Three binding
protocol amendments were logged before Stage 0: A1 minimum effect-size margins, A2 user-level
bootstrap (B=10,000, Holm), A3 adaptation budget = 1.

Format per item: **(a) verdict · (b) decisive number · (c) thesis section/claim modified + direction.**

---

## Stage 0 — Appendix E computational P0 items (read frozen artifacts; new inference only)

### 0.1 Per-value non-isotonic ablation (`ablation_pv_results.json`)
- **(a)** `GRANULARITY` on BOTH datasets.
- **(b)** M4A: isotonic **2.038pp** = PV-LIN **2.038pp** (PV-NAP 5.450pp). Amazon: isotonic **4.000pp**,
  PV-LIN **4.000pp**, PV-NAP **3.658pp**. PV-LIN reproduces isotonic to full precision on both
  (monotonic VAL curves → isotonic ≡ linear interpolation); the isotonic monotonicity constraint
  does no work.
- **(c)** §6.1 (M4A) + §7.2 (Amazon), **NARROW C1**: the win over B-λ is per-value granularity + a
  dense grid, not the isotonic mechanism specifically ("per-value calibrated mapping"; isotonic is
  a safe default, not the contribution).

### 0.2 Repeat/novel decomposition (`replay_decomposition.json`, `fig_replay_decomposition`)
- **(a)** `ROBUSTNESS-CONFIRMATION` (no caveat triggered).
- **(b)** T2 65% matched point: **1.7%** of satisfied top-10 slots are seen items (≪50%); novel-target-
  slice calibration error **3.583pp = 1.76×** overall (< 2×). Repeat fraction 37.05% and overall
  error 2.038pp both reproduced exactly.
- **(c)** §6.3 / Ch. 9, **STRENGTHEN C1/C2**: calibrated satisfaction is achieved with unseen items,
  not replay; Amazon's structural 0% repeat bounds the confound on the second dataset.

### 0.3 W1b uncapped-frontier figure (`fig_w1b_uncapped_frontier`)
- **(a)** Descriptive (no verdict).
- **(b)** λ_full=27.49 forces genre satisfaction 100% but HR@10 collapses to **1.49%**; the conditioned
  model at α=1 holds HR@10 **16.96%** at 88.9% satisfaction.
- **(c)** Appendix B — fills the referenced TODO figure.

---

## Stage 1 — Gate X1: claim-28 deconfound (item-kNN on M4A)
(`x1_backbone_itemknn_m4a_results.json`, `x1_deconfound_results.json`, `x1_novelty_diagnosis.json`,
`fig_x1_grid_scaling`)
- **(a)** `CLAIM-C3-SCOPE-NARROWS` (mechanical; X1-P1 TRUE, X1-P2 near-miss = miss). Owner-directed
  diagnosis → **STRUCTURAL** → A3 adaptation budget **NOT spent**.
- **(b)** Coarse Phase-1 grid **5.484pp** (fails 5pp, as predicted) → dense 200-pt grid **2.805pp**
  (clears 5pp absolute; better than Amazon item-kNN's 4.000pp; genre 1.79/va 1.86pp). Relative vs
  fine-grid B-λ = **46.2%** (< 50%). Residual localized to novelty_tier (8.07pp): TAIL base-rate
  **floor 67.3% at λ=0** on a 90%-tail catalog → sub-base-rate targets unreachable by positive-only λ.
- **(c)** §7.2 + Ch. 9: **SUPPORT claim 28's densification core** (absolute calibration ports on the
  sparse-score class, deconfounded from Amazon); **NARROW** only the "≥50%-relative dominance over a
  fine-grid B-λ" cell, for the stated structural reason. Substrate descriptive: item-kNN HR@10
  30.97% (degeneracy 0%).

---

## Stage 2 — Steam (third dataset; strong learned backbone, dense small catalog)
(`sd0_preprocess_results.json`, `sd1_backbone_selection_results.json`, `sd2{a,b,c}_*`,
`fig_steam_calibration`, `fig_steam_frontier`)

| Gate | (a) verdict | (b) decisive number | (c) thesis / direction |
|---|---|---|---|
| SD0 | PASS | 281,210 users / 11,961 items / 3.48M inter; genres 98.5%, price 90.5% | §7.8 substrate; new dataset row in Appendix A |
| SD1 | SASRec selected | val HR@10 **12.90%** > item-kNN 10.18% > popularity 5.68% | §7.8; SASRec is the strong learned backbone |
| SD2a | **FAIL** | **6.62pp** (genres 4.63 + price 0.93 pass, rel 68.95%; pop_tier 17.62 — HEAD 97.9% base-rate floor) | §7.8, **NARROW C1**: positive-only calibration can't reach sub-base-rate tiers on a popularity-biased backbone (structural; A3 not spent) |
| SD2b | **PASS** | **0.515pp** (HEAD 98.1%→4.3/8.8/18.1% at {5,10,20}%) | §7.8, **STRENGTHEN C1b**: bidirectional (−λ) recovers the tier-suppression capability; best of 3 datasets |
| SD2c | **FAIL** | C2'−B-λ = **−0.48/−0.44/−0.39pp** (K=0.25, K-stable, user-level bootstrap+Holm); infeasibility recall 0/4 | §7.8, **NARROW C3**: composition-frontier retention edge is backbone-dependent and reverses on a strong dense backbone; dense catalog → all requests feasible |

---

## Stage 3 — Gate S6: external-signal diversity (owner GO granted)
(`s6_external_diversity.json`, `fig_s6_external_signal`)
- **(a)** `FAIL` (thesis-positive), pre-registered branch: "content signal is the problem, not the
  class; NO second design (budget = 1)."
- **(b)** Mechanism precondition **PASSES** (Pearson(logit, content-sim) = **0.158** < 0.5 — genuinely
  decorrelated from the backbone, unlike S4's 0.936). PRIMARY (genres-TFIDF profile) fails BOTH bars:
  coverage gap **+17.3pp**, retention **−3.13pp** [−3.32,−2.94]. CONTROL (random per-user rotation)
  PASSES both: coverage gap **+0.93pp**, retention **+5.56pp** [5.29,5.83].
- **(c)** §7.6 / §10, **4th characterized diversity negative** — SHARPENS the boundary ("tested and
  bounded" beats "speculated"): per-user DECORRELATION is what coverage needs (the random control
  proves it), and the semantic genre-TFIDF profile fails because users' genre profiles overlap too
  much to decorrelate recommendations. The external-signal CLASS is not refuted; the specific
  content signal is. Optional new §7.9 / C-numbering update **deferred to owner**.

---

## Cross-gate synthesis (the through-line of ADDENDUM-1)
1. **Per-attribute CALIBRATION is the portable, load-bearing contribution.** It ports across
   datasets and backbones (M4A SASRec, Amazon item-kNN, Steam SASRec genres/price), and the
   bidirectional variant is strongest on Steam (0.515pp). The isotonic mechanism per se is not
   load-bearing (0.1 GRANULARITY); per-value granularity is.
2. **The COMPOSITION-frontier retention edge over a fine global-s B-λ shrinks and reverses as the
   backbone strengthens / the catalog densifies:** M4A T2 +11.2/+6.5/+3.1pp → Amazon S2c +0.03pp →
   X1 rel 46.2% → Steam SD2c −0.4pp. A strong backbone's smooth satisfaction curves let a fine
   global-s table land near each value's operating point, so per-value composition buys little.
3. **Popularity-biased / tail-heavy backbones create base-rate FLOORS** (X1 TAIL 67.3%, Steam HEAD
   97.9%) that a positive-only calibrator cannot cross; the **bidirectional** mechanism supplies the
   missing downward capability.
4. **Diversity needs per-user decorrelation, not semantics** (S6): a decorrelated signal restores
   coverage+retention, but backbone-derived (S4) and semantic-genre (S6) signals both fail — one by
   collinearity (0.936), the other by inter-user overlap.

## Owner decisions outstanding
- X1 disposition — RESOLVED by owner (diagnose → structural → accept CLAIM-C3-SCOPE-NARROWS, A3 intact).
- S6 C-numbering / optional §7.9 heading — deferred to owner (does not affect any number).
