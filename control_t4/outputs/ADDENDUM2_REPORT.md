# CONTROL-T4 (ADDENDUM-2) — per-stage report

Written from results JSONs + `outputs/DECISION8.md` only. All work is post-`phase2-freeze` and
post-`addendum1-freeze`, pre-registered, and lands as thesis addenda (v1.3) labeled post-freeze.
No file under `control_t1/`, `control_t2/`, or `control_t3/` was modified, moved, or regenerated;
no frozen gate was recomputed or reinterpreted. Execution order per the work order: **B, then C,
then A.**

Format per item: **(a) verdict/outcome · (b) decisive number · (c) thesis section/claim modified
+ direction.**

---

## Stage B — user-level reanalysis of the frozen frontier intervals

(`t2_rederive_diffs.npz`, `s2c_rederive_diffs.npz`, `s3_rederive_diffs.npz`, `s5_rederive_diffs.npz`,
`userlevel_reanalysis_results.json`, `fig_userlevel_widths`)

**First finding:** none of the four frozen gates' result files retained per-example arrays; S3's
intended full-detail file never existed (a since-fixed numpy-serialization bug truncated the
original write). Per-example rows were re-derived by re-running the frozen evaluation path
(frozen checkpoints, frozen calibrator mechanism, frozen panels) through scripts that import the
frozen `control_t1`/`control_t2` modules directly. **All four fidelity anchors reproduced
bit-identically** (T2 +11.2319/+6.5293/+3.0578pp; S2c -0.0008/+0.0339/+0.0306pp; S3 seed-1997
calibrator 2.0384037808368074pp exact, n_dominant=3/3 all three seeds; S5
+2.7011/+1.7533/-0.1478pp).

| Prediction | (a) | (b) decisive number | (c) thesis / direction |
|---|---|---|---|
| B-P1 | **HOLDS** | T2 retains excl-zero at all 3 points; widths 1.42x-2.21x pooled | §6.5/§9.3/C2 **unchanged** — M4A composition result is NOT materially weaker under the corrected method |
| B-P2 | **DOES NOT HOLD** | S2c retains excl-zero at {65,80}% (widths 1.47x/1.42x); only {50}% (already a pooled TIE) is affected | §7.3 **STRENGTHENED**: significance survives the correction; margins (+0.034/+0.031pp) stay practically negligible under A1 regardless — the two arguments (statistical robustness, practical insignificance) are now independent and both hold |
| B-P3 | **HOLDS** | S5 retains excl-zero at {50,65}% (widths 1.56x/1.53x) | limitation 10.11 gains a measured statement in place of "uncorrected, unknown by how much" |
| B-P4 (sanity) | **HOLDS** | 0 violations across 18 gate×point cells; ratios 1.17x-2.21x | validates the block-resampling implementation |

**Disposition:** all four frozen verdicts (T2/S2c/S3/S5, all PASS) **stand unchanged** — Stage B
is a sensitivity table per decision D1, not a re-adjudication.

---

## Stage C — composer sensitivity sweeps (gain, tolerance, iteration cap)

(`stageC_m4a_t2_sweep.json`, `stageC_amazon_s2c_sweep.json`, `stageC_steam_sd2c_sweep.json`,
`composer_sensitivity_results.json`, `fig_composer_sensitivity`)

All three recorded-hyperparameter fidelity anchors reproduced bit-identically (T2 K=0.5, S2c
K=0.1, Steam SD2c K=0.25 — the latter already had a frozen ±50% sweep, cited not rerun per D2).

| Prediction | (a) | (b) decisive number | (c) thesis / direction |
|---|---|---|---|
| C-P1 | **HOLDS** | M4A T2 n_dominant=3/3 at BOTH K=0.25 and K=0.75 | §6.5/§9.3/C2 **unchanged** — composition retention claim is gain-robust, not gain-tuned |
| C-P2 | **HOLDS** | Amazon does NOT retain dominance at both gains: 3/3 at K=0.05, but 1/3 (FAIL) at K=0.15 | §7.3, one sentence: margins stay negligible regardless. **Unregistered but decisive finding**: the gain sensitivity is directional/asymmetric — lower K *improves* both convergence (0.618 vs recorded 0.229) and dominance; higher K degrades both. Recorded K=0.1 may not be convergence-optimal — mechanism note for limitation 10.14 |
| C-P3 | **HOLDS** | No dataset's verdict changes under tol=0.01 or cap=60 (T2 PASS→PASS, S2c PASS→PASS, Steam FAIL→FAIL) | limitation 10.14 **closes** on the stopping-rule question — the composer's operating point is not sensitive to where the loop is stopped |

**Disposition:** all three frozen verdicts (T2 PASS, S2c PASS, Steam SD2c FAIL) **stand
unchanged**.

---

## Stage A — measured serving cost

(`stageA_m4a_serving.json`, `stageA_amazon_serving.json`, `stageA_steam_serving.json`,
`serving_cost_results.json`, `fig_serving_cost`)

**Arm E branch: E-MEASURED**, independently re-verified (reload of
`outputs/pilotA_control_sasrec_state.pt` reproduces unconditioned HR@5 = 34.16 exactly). **Bar
SC2: PASS** on all three datasets (M4A 2.038404pp, Amazon 4.000244pp, Steam 6.623313pp,
bit-identical). **Bar SC1: FAIL** — 80.00% shortlist/full-sweep top-10 identity (2000 checked,
400 differing), below the 99% threshold.

| Prediction | (a) | (b) decisive number | (c) thesis / direction |
|---|---|---|---|
| P1 (linear scaling) | **FAILS** | log-log fitted exponent = **0.037** (target [0.85,1.15]); WARM Arm B sub-ms and non-monotonic in N across datasets | §8.6's O(N) characterization is correct in operation-count terms but **dominated by constant per-request overhead at batch=1** at these scales — restated at the measured (near-flat) scaling |
| P2 (composer costs its iterations) | **FAILS**, every dataset | ratio actual/predicted: Steam 14.2x, M4A 146.7x, Amazon 175.5x (target <=1.5x) | §9.6 mechanism corrected: each iteration rescores the FULL probe (thousands of examples), not one served user — cost is $O(I \cdot V)$, not approximable via Arm B's per-request latency |
| P3 (conditioning cheaper on largest catalog) | **FAILS — TIE** | ratio 1.160, inside [0.833,1.200] tie band (M4A Arm E 1.396ms vs Amazon Arm B 1.204ms) | **The prediction the thesis had the most invested in.** Per its own registered disposition: the serving-cost clause is **withdrawn** from §8.4, §8.6, and the conclusion; the §8.4 hybrid argument rests on the coverage evidence alone |
| P4 (shortlist mitigation) | **VOID** (per Bar SC1) | 80.00% identical (< 99%); also empirically SLOWER (0.12x, i.e. ~8x slower) in this implementation | §8.6's mitigation sentence **deleted, not qualified**. Two independent negative findings: (i) correctness — the shortlist misses attribute-matched-but-unreached items, which can surface via the boost term alone; (ii) speed — the CPU-sparse implementation's per-call overhead exceeds the GPU dense-topk time it targets, at batch=1 |
| P5 (control is free) | **HOLDS** | ratio 1.017, well inside tie band (conditioned 1.396ms vs unconditioned 1.373ms) | Only prediction in Stage A that reproduces the analytical account cleanly |

**Coherent mechanism tying P1/P2/P3/P4's failures together:** at batch=1 on catalogs up to
~200K items, constant per-request dispatch overhead (Python, CUDA kernel-launch, the isotonic
`.predict()` call — roughly 0.1-1.6ms) exceeds the actual O(N) catalog-scan cost (microseconds,
even at N=207,649) for every arm tested. This single mechanism explains why the O(N) sweep never
shows up as expensive (P1), why the conditioned pass's O(1) advantage never becomes visible
against it (P3), and is compounded by the composer's genuinely large per-iteration probe cost
(P2, a different mechanism, correctly diagnosed) and the shortlist's CPU-side overhead (P4, a
third, independent mechanism). **The batch=64 secondary measurement (declared in DECISION8's
owner checklist) was not completed in this run** — it would plausibly show the O(N) term
dominating once per-call overhead amortizes, which is closer to how a real deployment serves
traffic; this is flagged as an open follow-up, not claimed as measured.

**Disposition:** §8.6 is rewritten from an analytical account with a deferral note into a
**measured** account; Appendix E P1 item 3 is marked **closed**.

---

## Cross-stage synthesis

1. **Stages B and C both strengthen or leave unchanged every frozen verdict they touch.** No
   frozen PASS/FAIL flips; the corrections are entirely about interval width (B) and hyperparameter
   robustness (C), not about whether the composer/calibrator claims hold. Amazon's composer
   (S2c) is now known to be *directionally* gain-sensitive (C-P2's asymmetric finding) in a way
   the original ±nothing sweep never surfaced.
2. **Stage A is the one stage that meaningfully narrows the thesis's own claims.** The
   serving-cost placement statement ("conditioning wins on cost") does not survive contact with a
   real measurement at batch=1 — not because the analytical operation counts were wrong, but
   because they describe a regime (large-N-dominated cost) that single-request serving never
   reaches at these catalog sizes. This is the single most consequential correction across all of
   ADDENDUM-2.
3. **The addendum's own methodology held up under its own scrutiny.** Every fidelity anchor
   (Stage B: 4/4; Stage C: 3/3; Stage A: bar SC2 3/3) reproduced bit-identically before any new
   number was trusted — the re-derivation harnesses are provably exercising the frozen serving
   path, not a reimplementation of it.

## Owner decisions outstanding

- Whether to run the batch=64 secondary Stage A measurement as a follow-up (would clarify whether
  P1/P3's failure is scale-specific to batch=1 or a durable finding) — not required to close
  Appendix E P1 item 3, which is closed regardless per the pre-registration's own disposition
  rule (a failed prediction is itself a valid, reportable result).
- Whether Amazon S2c's gain (K=0.1) should be revisited toward the convergence-optimal region
  C-P2's asymmetric finding surfaced (K=0.05 dominates 3/3 vs the recorded value's 2/3) — flagged
  as a mechanism note, not a re-adjudication (frozen verdict unaffected either way).
