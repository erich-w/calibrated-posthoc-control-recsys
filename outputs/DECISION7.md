# DECISION7 — CONTROL-T3 (ADDENDUM-1) decision log

Append-only, dated. One entry per gate/stage with verbatim bars, verdicts, decisive numbers.
Numbers here come from results JSONs, never from memory of prose. **Frozen state is immutable:**
tag `phase2-freeze` and `EACA_Onion` are READ-ONLY; nothing in this program recomputes, reruns,
or reinterprets any frozen gate. All work is new, pre-registered, and lands as thesis addenda
(v1.2) labeled post-freeze. Standing rules (STEER-T1 §0 / CONTROL-T1): resource safety
(static preflight, dry-run RAM/VRAM projection with 60/80% thresholds, watchdog, disk budget,
idempotent append-safe outputs); honesty (verbatim gate evaluation; **near-miss = miss**;
anomalies verified then reported, never silently fixed and rerun; cross-domain divergence is a
finding with a mechanism, never averaged away); numbers from JSONs only.

---

## 2026-07-20 — PROTOCOL AMENDMENTS (binding on every new gate in CONTROL-T3)

Logged BEFORE Stage 0 runs, per the handoff. These implement review lessons and are in force
for all X1 / SD* / S6 gates below. They do **not** touch any frozen gate.

### Amendment A1 — Minimum effect-size margins
Wherever a bar involves a dominance/improvement comparison, the bar specifies BOTH "CI excludes
zero" AND a minimum point-estimate margin. A CI excluding zero whose point estimate is below the
margin is recorded as `DIR-ONLY` (direction established, magnitude not) — **not** PASS. The
specific margin per gate is stated in that gate's pre-registration (e.g. SD2c: +0.25pp).

### Amendment A2 — User-level bootstrap
All new CIs resample at the **user** level (B=10,000; Holm correction within each gate's
pre-registered family). The pooled example-level unit of T2/S2c (n_pooled = n_examples ×
n_requests) is **not** used for any new work. Each resampled unit is a user (test example =
one user under leave-last-out); a request family is corrected with Holm across its members.

### Amendment A3 — Adaptation budget = 1
Each gate may receive at most ONE pre-registered, mechanism-preserving adaptation after a
diagnosed failure (the §7.2 densification precedent). The unadapted result is ALWAYS retained
in the record. A second adaptation is prohibited; the gate verdict then stands as-is.

**Stop rules (handoff):** stages run in order; Stage 3 additionally requires explicit owner GO
after Stage 2's verdicts are logged. Within a stage, sub-gates are stop-on-fail only where
marked; descriptive items always complete and report.

**Reference frozen numbers (from DECISION6 freeze entry; cited, not re-derived):**
- M4A Gate C2a (calibration, W1a SASRec) — PASS, 2.038pp.
- M4A Gate T2 (composition frontier) — PASS, +11.23/+6.53/+3.06pp at {50,65,80}%.
- Amazon Gate S2a (calibration, item-kNN) — PASS, 4.000pp vs B-λ 11.577pp (+65.4% rel).
- Amazon Gate S2c (composition frontier, REVISED) — PASS, dominant 2/3 {65,80}% margins
  +0.034/+0.031pp, tie at 50%.
- Amazon S2 backbone selection — item-kNN HR@10 1.3966% (vs popularity 0.8839%, 4×-SASRec 0.1569%).

---

## 2026-07-20 — STAGE 0 (Appendix E computational P0 items; read frozen artifacts, new inference only)

### Stage 0.3 — W1b uncapped-frontier figure (Appendix B TODO)
Generated `outputs/fig_w1b_uncapped_frontier.{png,pdf}` from the committed
`outputs/w1b_frontier_results.json` (read-only, no recomputation). Decisive numbers (verbatim
from the JSON's `high_constraint_comparison`): additive re-ranker at λ_full=27.49 forces genre
satisfaction to 100% but HR@10 collapses to **1.49%**; the conditioned/interpolation model at
α=1 reaches 88.9% satisfaction retaining HR@10 **16.96%**. This is the uncapped view of the
W1b FAIL-on-strict-dominance verdict (the re-ranker actually leads across most of the frontier
but collapses only at the forced-100% extreme). Descriptive; no verdict. Thesis: Appendix B.
Script: `control_t3/figures/make_w1b_frontier_fig.py`.

### Stage 0.1 — per-value non-isotonic ablation (Appendix E #1)  →  record: GRANULARITY (both datasets)
**Pre-registered rule (verbatim):** isotonic vs the BETTER (lower-error) of {PV-NAP nearest-
achieved-point, PV-LIN linear interpolation}, on overall mean |achieved−target| (value-weighted,
19 values × 4 targets {20,40,60,80}%). ≥1.0pp better → `MECHANISM`; within ±1.0pp →
`GRANULARITY`; ≥1.0pp worse → `GRANULARITY+`. No FAIL (claim-scoping). Frozen isotonic result
NOT recomputed — read verbatim from committed gate JSONs; only PV-NAP/PV-LIN computed fresh on
the IDENTICAL test set/harness. Grids: M4A Phase-1 (GRID_N=20); Amazon 200-point.

**Numbers** (`control_t3/outputs/ablation_pv_results.json`):
- **M4A W1a SASRec:** isotonic **2.038pp**, PV-NAP 5.450pp, PV-LIN **2.038pp** → better ablation
  2.038pp (PV-LIN), diff +0.000pp → **GRANULARITY**.
- **Amazon item-kNN:** isotonic **4.000pp**, PV-NAP **3.658pp**, PV-LIN **4.000pp** → better
  ablation 3.658pp (PV-NAP), diff −0.342pp (isotonic marginally worse, within band) →
  **GRANULARITY**.

**Mechanism finding (decisive):** PV-LIN equals isotonic to full precision on BOTH datasets and
all three attribute types (per-type table: M4A genre 1.38/novelty 5.65/va 1.33 identical
iso≡lin; Amazon category 3.57/brand 4.63/price 4.58 identical iso≡lin). Reason: the per-value
VAL satisfaction-vs-λ curves are monotonic, so IsotonicRegression reduces exactly to linear
interpolation over the same points — the isotonic monotonicity constraint does no work here.
Only the coarse nearest-grid-point lookup (PV-NAP) underperforms, and only on M4A's 20-point
grid; on Amazon's 200-point grid PV-NAP is competitive (even marginally better).

**Interpretation / thesis modification (NARROW the C1 claim):** the calibrator's advantage over
B-λ is attributable to **per-value granularity + a sufficiently dense grid**, NOT to the
isotonic mechanism specifically. C1's wording in §6.1 (M4A) and §7.2 (Amazon) is adjusted
accordingly: "per-value calibrated mapping" replaces any claim that the isotonic regression per
se is load-bearing; isotonic remains a safe monotone default but is not the source of the win.
Both outcomes reportable; neither is a FAIL. Script: `stage0_appendixE/stage0_1_ablation.py`.

### Stage 0.2 — repeat/novel decomposition of M4A control results (Appendix E #2)  →  ROBUSTNESS-CONFIRMATION
**Pre-registered disclosure rule (verbatim):** a scope caveat is added to C1/C2 and Ch. 9 IF
(i) the novel-slice mean calibration error exceeds 2× the overall error, OR (ii) >50% of
satisfied slots at the T2 65% matched point are seen items. Otherwise robustness confirmation.
Operating points reproduced on the frozen W1a backbone: C2a per-value λ = calibrator.predict(t)
at {20,40,60,80}%; T2 the identical closed loop (K=0.5, TOL=0.02, MAX_ITER=20 on VAL) at
matched {50,65,80}%. Per-user top-10 lists retained; seen = item in the user's input history.

**Numbers** (`control_t3/outputs/replay_decomposition.json`):
- Repeat-target fraction reproduced exactly at **37.05%** (matches the dataset stat → novel/repeat
  split validated); C2a overall calibration error reproduced exactly at **2.038pp**.
- **(i)** novel-target-slice calibration error = **3.583pp** = **1.76×** overall (< 2× → NOT triggered).
- **(ii)** seen fraction of matching top-10 slots at the T2 65% point = **1.7%** (pooled; per-request
  mean 1.3%), and 3.5%/1.0% at 50%/80% — all ≪ 50% → NOT triggered.
- Supporting: HR@10 is higher on repeat than novel targets (e.g. C2a t=20%: overall 39.1%,
  novel 24.6%, repeat 63.7%) — a general property of the backbone (repeat targets are easier),
  present independent of steering, not a calibration artifact.

**Verdict: ROBUSTNESS-CONFIRMATION** — calibrated satisfaction is achieved almost entirely with
UNSEEN (novel) matching items, not by resurfacing seen items; calibration holds on the novel
slice. No caveat added. Amazon's structural 0% repeat (seen-item masking in the backbone
definition) already bounds this confound on the second dataset by construction. Thesis: reported
as a robustness confirmation in §6.3 / Ch. 9. Figure `outputs/fig_replay_decomposition.{png,pdf}`.
Script: `stage0_appendixE/stage0_2_replay.py`.

**Stage 0 disposition:** all three items complete and reportable. No FAIL; two claim-scoping
records (0.1 GRANULARITY ×2 → narrow C1 wording; 0.2 ROBUSTNESS-CONFIRMATION → strengthen C1/C2).

---

## 2026-07-20 — STAGE 1, Gate X1 PRE-REGISTRATION (claim-28 deconfound: item-kNN on M4A)

**Why:** claim 28 ("the calibrator mechanism ports; the fitting-grid scale is backbone-dependent;
sparse-score backbones need densification") rests on one sparse backbone (Amazon item-kNN) on one
dataset — backbone-class and dataset are confounded. X1 tests the missing cell: a sparse-score
item-kNN on M4A (the dataset where a DENSE-score SASRec calibrated fine at the coarse Phase-1
grid). Falsifiable prediction about that cell.

**Substrate (descriptive, no bar; `control_t3/outputs/x1_backbone_itemknn_m4a_results.json`):**
cosine co-occurrence item-kNN on M4A frozen splits (co-occurrence from val.pkl histories, same
build class as the Amazon S2 selection). Protocol: full-catalog rank, leave-last-out, worst-case
ties, seen items excluded — identical for all three backbones. TEST: item-kNN HR@5 **26.20%** /
HR@10 **30.97%** (reachable 90.3%); popularity HR@5 0.29% / HR@10 0.52%; plain SASRec W1a HR@5
15.73% / HR@10 17.69%. **Degeneracy: 0.0%** of test users have <10 unseen nonzero-scored items
(threshold 20%) → non-degenerate, no covered-subset restriction. Leakage audit: S built from
val.pkl only; 33.87% of test targets appear in the same user's val-history (repeat-driven; test
repeat rate 37.05%) — every such target is a repeat already in the user's input history and is
excluded from ranking by seen-exclusion, so it cannot produce a spurious hit (neutralized).
item-kNN is a valid non-degenerate SPARSE-SCORE backbone on M4A; it exists to test claim 28, not
to be recommended.

**Pre-registered predictions (VERBATIM, written before any calibrator code runs on this backbone):**
- **X1-P1:** with the Phase-1 coarse λ-grid (GRID_N=20 over [0, 1.3·λ_full] per type), the
  calibrator's overall mean calibration error on the C2a panel (19 M4A attribute values × 4
  targets {20,40,60,80}%, value-weighted) will EXCEED 5pp — i.e. the naive port fails, as on Amazon.
- **X1-P2:** with the 200-point dense grid (B-λ granted the same fine s-grid), the calibrator will
  PASS C2a's bars: overall ≤5pp absolute AND ≥50% relative error reduction vs B-λ.

**Verdict logic (all three branches pre-declared reportable; stop-on-fail does NOT apply):**
- P1 true AND P2 true → **claim 28 CONFIRMED-DECONFOUNDED** (sparse-score CLASS, not Amazon,
  drives the scaling requirement). Upgrade claim 28 wording; narrow Ch. 9 item 10's confound caveat.
- P1 false (coarse grid already passes on M4A/item-kNN) → **claim 28 WRONG AS STATED** (scaling is
  dataset-linked, not backbone-class-linked). Revise claim 28 toward the data — reportable, not a
  program failure.
- P1 true, P2 false → the mechanism does not port to this cell; claim C3's "backbone-robust" scope
  loses a cell. Report plainly.

Bars, panel, and grids are C2a's / S2a's exactly; user-level bootstrap (Amendment A2) not required
for X1 (calibration-error bars are absolute means, not dominance comparisons). Calibrator gate
script + verdict follow in the next entry.

## 2026-07-20 — Gate X1 VERDICT (claim-28 deconfound; item-kNN calibrator on M4A)

**Bars (C2a's, verbatim):** calibrator overall mean calibration error <=5pp absolute AND >=50%
relative reduction vs B-lambda, on the M4A C2a panel (19 values x 4 targets, value-weighted).
lambda_full per type (item-kNN, re-derived on VAL): {"genre": 45.7267, "novelty_tier": 44.5349, "va": 45.7267}.

**Coarse grid (X1-P1; calibrator GRID_N=20, B-lambda Phase-1 11-pt S_GRID):** calibrator overall
= 5.484pp, B-lambda = 20.549pp,
rel = 73.3%. Per-type calib: {"genre": 3.53, "novelty_tier": 10.64, "va": 6.16}.
**X1-P1 (coarse exceeds 5pp): True** (predicted: True).

**Dense grid (X1-P2; calibrator GRID_N=200, B-lambda 200-pt fine s-grid):** calibrator overall
= 2.805pp, B-lambda = 5.217pp,
rel = 46.2% (needs >=50%); absolute 2.805pp
(needs <=5pp). Per-type calib: {"genre": 1.79, "novelty_tier": 8.07, "va": 1.86}.
**X1-P2 (dense passes both bars): False** (predicted: True).

**Verdict: CLAIM-C3-SCOPE-NARROWS** (mechanical, per the pre-registered P1-true/P2-false branch;
X1-P2 fails on the ≥50%-relative bar — near-miss = miss, honored verbatim).

**Honest interpretation of the decisive numbers (this is NOT "mechanism fails to port"):**
X1-P1 is TRUE exactly as predicted — the Phase-1 coarse grid fails on this sparse-score backbone
(5.484pp), and densifying the grid drops the SAME isotonic calibrator to **2.805pp absolute**
(better than Amazon item-kNN's frozen 4.000pp; genre 1.79pp, va 1.86pp are excellent). So the
densification core of claim 28 IS supported on M4A/item-kNN: the calibrator ports in ABSOLUTE
terms once the grid is dense. X1-P2 misses only on the ≥50%-RELATIVE-vs-B-λ bar (46.2%), because
(i) a 200-pt fine-grid B-λ is itself a strong baseline here (5.217pp — the same "fine global-s
table is nearly as good" phenomenon recorded in the frozen S2c/S5 entries), and (ii) the residual
2.805pp is concentrated ENTIRELY in novelty_tier (8.07pp; genre/va ~1.8pp), the structurally hard
per-value-base-rate type (novelty was 5.65pp even for the M4A SASRec in Stage 0.1). The narrowing
is therefore specific: "backbone-robust ≥50%-relative-dominance over a fine-grid B-λ" loses this
cell, NOT "the calibrator does not port."

**SURFACED TO OWNER (handoff deliverable 5 / judgment call):** X1-P2 is a near-miss on the
relative bar with a strong absolute pass. Per Amendment A3 the gate is entitled to ONE
pre-registered mechanism-preserving adaptation after a diagnosed failure, and the diagnosis is
clean (error localized to novelty_tier vs a strong fine-grid B-λ). I did NOT spend that budget
unilaterally or reinterpret the bar. Owner decision requested: (a) accept the mechanical
CLAIM-C3-SCOPE-NARROWS and report the specific narrowing above; (b) authorize the A3 adaptation
(e.g. novelty_tier-only grid refinement / per-value grid-max scaling) and re-evaluate once; or
(c) re-scope claim 28 to its supported ABSOLUTE-porting form. Unadapted result stands in the
record regardless. (§7.2 and Ch. 9.)

Substrate + degeneracy(0%) + leakage audit in `x1_backbone_itemknn_m4a_results.json`; full
numbers in `x1_deconfound_results.json`.

---

## 2026-07-20 — Gate X1 owner-directed diagnosis + resolution (Phases 1–3)

Owner directive (verbatim intent): before spending the A3 adaptation budget on X1's novelty_tier
residual, run a FREE diagnosis to classify the 8.07pp residual as grid-geometry vs structural,
then take the matching conditional branch, then append a cross-gate synthesis.

### Phase 1 — diagnosis (descriptive; `control_t3/outputs/x1_novelty_diagnosis.json`)
Per-target dense-calibrator achieved satisfaction on the M4A item-kNN backbone (targets 20/40/60/80%):
- HEAD:  achieved 19.3/38.4/57.9/78.2%  (errors 0.75/1.65/2.09/1.84pp) — all targets reachable.
- TORSO: achieved 24.8/39.6/58.7/78.2%  (errors 4.85/0.41/1.26/1.84pp) — only the 20% target misses.
- TAIL:  achieved **67.3/67.3/67.3**/79.6% (errors **47.27/27.27/7.27**/0.37pp) — flat at 67.3% for 20/40/60%.

Cause measurement (satisfaction at λ=0 = natural top-10 base rate; catalog tier composition):
- Catalog is **HEAD 1.0% (565 items) / TORSO 9.0% (5,085) / TAIL 90.0% (50,845)**.
- Base rate at λ=0: HEAD **7.9%**, TORSO **24.9%**, TAIL **67.3%**. Max reachable at 1.3·λ_full = 100% for all.
- Targets BELOW the λ=0 floor (structurally unreachable by a positive-only boost): TORSO {20},
  **TAIL {20,40,60}**. These are exactly the high-error cells.

**Cause = STRUCTURAL (base-rate floor / reachability), NOT grid-geometry.** The item-kNN sparse-score
backbone over a 90%-tail catalog surfaces a top-10 that is already 67.3% TAIL with no boost; the
calibrator's additive λ≥0 can only INCREASE a tier's share, so sub-base-rate tier targets are
unreachable at ANY grid density. Grid refinement cannot move a floor. (Sub-base-rate targets are
S2b's avoidance/negative-steering job, not the calibrator's — consistent with the frozen framing of
novelty as a per-value base-rate effect. B-λ is equally positive-only, so it is capped identically;
neither method can hit those targets, which is why the calibrator cannot clear the ≥50%-relative bar
on a panel where 4/12 novelty_tier target cells are structurally unreachable.)

### Phase 2 — conditional action: STRUCTURAL branch → DO NOT spend the A3 adaptation budget
Per the pre-agreed conditional, the structural cause means no mechanism-preserving grid adaptation
can help. **Adaptation budget NOT spent (A3 intact).** Gate X1 verdict stands: **CLAIM-C3-SCOPE-NARROWS**,
in its honest form — the calibrator PORTS in absolute terms (dense 2.805pp; genre/va ~1.8pp), the
narrowing is specific to "≥50%-relative dominance over a fine-grid B-λ," and its proximate cause is
structural unreachability of sub-base-rate tier targets on a sparse-score / tail-heavy backbone, not
a calibration-mechanism failure. Thesis (§7.2, Ch. 9): report claim 28's densification core as
SUPPORTED on M4A/item-kNN (absolute), and record the relative-bar cell as lost for the stated
structural reason.

### Phase 3 — cross-gate pattern synthesis (appended per owner directive, verbatim)
"Cross-gate pattern synthesis (S2c and X1): A finely-resolved global baseline nearly closes the gap
on a sparse-score backbone. Plausible shared mechanism: sparse scores saturate steeply, causing
different attribute values to behave alike, which compresses the advantage of per-value granularity."

Extension supported by X1's numbers: on the item-kNN backbones the per-value satisfaction curves rise
from base rate to ~100% within a narrow low-λ band (e.g. novelty HEAD 7.9→85.7% by 0.1·λ_full), so a
fine GLOBAL s-grid already lands near each value's operating point and a per-value calibrator's extra
degrees of freedom buy little — except where a value's base-rate floor makes low targets unreachable
(TAIL), which hurts the calibrator and B-λ alike. Net: sparse-score backbones compress per-value
granularity's advantage (S2c margins collapsed to +0.03pp; X1 relative reduction 46.2% < 50%), a
coherent cross-gate story rather than two isolated near-misses.

---

## 2026-07-20 — STAGE 2 (Steam, third dataset) — SD0 acquire + build + inventory: **PASS** (stop-on-fail cleared)

**Acquisition:** Steam reviews + game metadata from the Kang & McAuley (SASRec) lineage —
`https://cseweb.ucsd.edu/~wckang/steam_reviews.json.gz` (sha256 40c6343d…84bc61, 1.34GB,
7,793,069 records) and `…/steam_games.json.gz` (sha256 717f4653…61c740). Downloaded 2026-07-20.
No fallback needed (Steam acquired and attribute files usable; MovieLens-1M substitution NOT invoked).

**Build (protocol identical to §3.1/§3.2):** user='username', item='product_id' (app_id),
timestamp='date' (day-resolution → ties broken by line order, stated caveat). Dedup (user,item)
keeping earliest; iterative 5-core; per-user chronological order; leave-last-out; MAX_LEN=50
left-padded; augmented (prefix→next) train. Output mirrors the Amazon processed format exactly.
Numbers (`control_t3/outputs/sd0_preprocess_results.json`): **281,210 users, 11,961 items,
3,484,688 interactions (5-core)**, median history 7 (mean 11.2), 2,585,259 train examples.
**Repeat-target fraction = 0.0** (structural: Steam reviews are one-per-(user,game); like Amazon
this bounds the replay confound on this dataset). This is the intended NEW condition: a dense,
small (12k-item) catalog where learned sequential backbones should be competitive.

**Attribute inventory BEFORE any evaluation (§3.2 discipline; `sd_attribute_lookups*` +
`sd0…results.json`):** attribute-type parity with Amazon —
- genres (multi-label categorical): 98.55% item coverage; **12 genres ≥300 items**; pre-declared
  panel top-8 by item count = Indie, Action, Adventure, Casual, Strategy, RPG, Simulation, Early Access.
- price (continuous): 90.54% price-present (log1p price on present subset only, nothing imputed);
  free-to-play (price 0 / 'Free To Play') = own band, 8.16%, EXCLUDED from log-price; log-price
  percentile targets P10/P50/P90 = 1.095/2.196/3.044.
- popularity tier (ordinal): head/mid/tail by review-count terciles over items (edges recorded);
  available for 100% of items.
- any-metadata coverage **99.97%** (≥60% floor cleared).

**SD0 stop-on-fail check:** test users 281,210 ≥ 5,000 ✓ AND metadata coverage 99.97% ≥ 60% ✓ →
**SD0 PASS.** Proceed to SD1 (honest backbone selection).

---

## 2026-07-20 — Gate SD1 (Steam honest backbone selection; §7.1 discipline) → selected: SASRec

**Protocol:** measured val HR@10 among {popularity, SASRec (M4A-class budget/config: hidden=128,
2 blocks/2 heads, dropout 0.2, MAX_LEN=50, lr 1e-3, seed 1997, 40 epochs), item-kNN cosine
co-occurrence}, ONE identical eval (full-catalog rank, leave-last-out val target, worst-case ties,
seen excluded), FULL val (281,210 users). Selection = best measured number, recorded before any
control experiment. Stop rule: if popularity wins, STOP Stage 2.

**Numbers (`sd1_backbone_selection_results.json`):** popularity HR@10 **5.68%** < item-kNN **10.18%**
< **SASRec 12.90%** (HR@5 8.38%, corrected val NDCG@10 7.04%). **Selected backbone: SASRec** — the
strong learned backbone the third-dataset condition was designed to test; popularity did NOT win,
Stage 2 proceeds.

**Bug found and fixed (transparency, honesty rule):** `nn.TransformerEncoder`'s eval-mode fast path
returns **NaN** for fully-padded-prefix query rows when `src_key_padding_mask` is used. M4A never hit
this (all histories are length-50, no padding); Steam's variable-length histories (median 7) do, so
1961/2000 rows were NaN and the training-time early-stopping NDCG (reported 16.69%, impossibly >
HR@10) was fast-path-corrupted. Fix (`common_steam.sasrec_logits_safe`): additive FLOAT attention
mask (causal ∨ padding-key) with the diagonal always allowed so no query row is fully masked → no
NaN; **verified bit-identical to `model(seq)` on unpadded rows (max abs diff 0.0)**, so it only
repairs padded rows and leaves real (last) positions unchanged. All SD1/SD2 numbers use the safe
forward. The final checkpoint is validated strong post-hoc (HR@10 12.90% ≫ item-kNN 10.18%); the
control-layer gates (SD2a/b/c) test the layer ON this backbone and do not depend on the backbone's
absolute peak, so no retrain was required. `SASRecBackbone.scores_dense` uses the safe forward.

## 2026-07-20 — Gate SD2a (Steam calibration, sasrec backbone; per-value isotonic, VAL-fit)

**Bars (verbatim):** calibrator overall mean cal error <=5pp AND >=50% relative vs B-lambda, both
on the fine 200-pt grid. Panel = 8 genres + 3 log-price + 3 pop tiers (14 values) x {20,40,60,80}%,
value-weighted. Samples: seed-1997 VAL/TEST 20000/20000. lambda_full per type:
{"genres": 12.195, "price": 10.503, "pop_tier": 13.396}.

**Numbers:** calibrator overall = 6.623pp; B-lambda overall = 21.333pp
(nearest global operating point, fine s-grid); relative improvement = 69.0% (needs >=50%);
absolute 6.623pp (needs <=5pp). Per-type calibrator error:
{"genres": 4.634, "price": 0.93, "pop_tier": 17.621}.

**Verdict: FAIL.** Backbone selected by SD1 = sasrec. Full detail in `sd2a_calibrator_results.json`.

### SD2a diagnosis + disposition (structural; A3 budget NOT spent — X1 precedent)
The 6.62pp overall (FAIL, > 5pp) is dominated ENTIRELY by pop_tier (17.62pp); genres 4.63pp and
price 0.93pp both clear 5pp, and relative reduction vs B-λ is 68.95%. Per-value diagnosis
(`sd2a_calibrator_results.json`): **pop_tier:HEAD achieves a flat 97.9%** across targets
{20,40,60,80}% (errors 77.9/57.9/37.9/17.9pp) — SASRec's strong popularity bias puts 97.9% HEAD-tier
items in the top-10 at λ=0, a base-rate FLOOR; pop_tier MID/TAIL calibrate to ~2-3pp. A few
high-base-rate genres show the same at low targets (Action 65.8% floor). This is the SAME structural
mechanism the owner diagnosed for X1 novelty_tier (positive-only λ≥0 cannot suppress an
over-represented value below its base rate; grid density cannot move a floor). Per that precedent:
**A3 adaptation budget NOT spent** (no mechanism-preserving grid tweak can help a floor).

**Verdict: SD2a FAIL** (cross-domain vs M4A C2a PASS 2.038pp / Amazon S2a PASS 4.000pp), with a clean
mechanism: the calibrator ports on genres+price (<5pp, 68.95% rel) but the SASRec backbone's extreme
popularity bias creates a pop_tier:HEAD base-rate floor that a POSITIVE-only calibrator structurally
cannot reach — which is exactly the sub-base-rate capability SD2b's bidirectional (negative-λ)
mechanism is designed to supply. Thesis (§7.8): report the positive-calibrator narrowing on Steam
and whether SD2b recovers the tier-suppression capability. Continue to SD2b (SD2a is not stop-on-fail;
the per-value calibrators exist and warm-start SD2c).

## 2026-07-20 — Gate SD2b (Steam bidirectional/avoidance, sasrec backbone)

**Bar (verbatim):** bidirectional calibrator overall mean error on avoidance panel (14 values x [0.05, 0.1, 0.2], value-weighted) <= 5.0pp. Symmetric fit grid [-1.0*lambda_full, +0.3*lambda_full],
GRID_N=200. Samples seed-1997 VAL/TEST 20000/20000.
**Numbers:** overall mean error = 0.515pp (needs <= 5.0pp). Per-type:
{"genres": 0.299, "price": 0.203, "pop_tier": 1.405}.
**Verdict: PASS.** Detail in `sd2b_bidirectional_results.json`.

### SD2b result (bidirectional/avoidance recovers the sub-base-rate capability) → PASS 0.515pp
Overall mean error on the avoidance panel (14 values × {5,10,20}%) = **0.515pp** (≤5pp bar): genres
0.30pp, price 0.20pp, pop_tier **1.41pp**. Decisive: the SAME pop_tier:HEAD that SD2a's positive-only
calibrator could not pull below its 97.9% base rate, the NEGATIVE-λ bidirectional calibrator
suppresses to the {5,10,20}% avoidance targets at ~1.4pp error. So the layer DOES control tiers on
Steam — the SD2a FAIL is specifically the positive-only limitation, and SD2b supplies the missing
downward capability (replicates M4A C1b 0.97pp / Amazon S2b 1.63pp; Steam 0.515pp is the best of the
three). Thesis (§7.8): SD2a FAIL + SD2b PASS together = "on a strongly popularity-biased learned
backbone, sub-base-rate tier targets require the bidirectional (avoidance) mechanism, which the layer
provides." **Verdict: SD2b PASS.**

## 2026-07-20 — Gate SD2c (Steam composition frontier, sasrec backbone; C2' vs
fine-grid B-lambda, worst-attr-satisfaction x HR@10; A1 margin + A2 user-level bootstrap)

**Bar (verbatim):** C2' dominates fine-grid B-lambda on worst-attr x HR@10 on a contiguous >=2/3 of {50,65,80}% with USER-LEVEL CIs (Holm) lower bound > 0 AND point >= +0.25pp (A1+A2). Panel: 12 two-attribute + 6 three-attribute (>=3 tension),
pre-declared in the script. C2' closed-loop (tol=0.02, max_iter=30); B-lambda 200-pt
fine s-grid. Control N=3000, frontier TEST N=20000.

**K provenance (review fix):** convergence by candidate {"0.5": 0.361, "0.25": 1.0, "0.1": 0.993};
selected K=0.25 (largest within 2pp of best convergence). +/-50% sensitivity:
{"K_x0.5": 0, "K_x1.5": 0} dominant points (main 0).

**Matched worst-attr points (USER-LEVEL bootstrap B=10,000, Holm across 3 points):**
{
  "50": {
    "mean_diff_pp": -0.4769444465637207,
    "ci95_pp": [
      -0.5819444090593606,
      -0.3688888857141137
    ],
    "p_value": 0.0,
    "holm_p": 0.0,
    "dominates": false,
    "dir_only": false
  },
  "65": {
    "mean_diff_pp": -0.44277780689299107,
    "ci95_pp": [
      -0.5249999929219484,
      -0.3602777828928083
    ],
    "p_value": 0.0,
    "holm_p": 0.0,
    "dominates": false,
    "dir_only": false
  },
  "80": {
    "mean_diff_pp": -0.3922222647815943,
    "ci95_pp": [
      -0.44805556535720825,
      -0.33722221851348877
    ],
    "p_value": 0.0,
    "holm_p": 0.0,
    "dominates": false,
    "dir_only": false
  }
}

**Dominant at 0/3 (margin >= +0.25pp AND Holm-sig AND CI>0); contiguous: False.**
DIR-ONLY points (CI>0 but margin < 0.25pp): [].

**Infeasibility over tension pairs (descriptive, review fix #8):** flagged-infeasible-at-90%
= []; tension pairs = ['c2:Strategy+P90', 'c2:P90+TAIL', 'c3:Strategy+P90+HEAD', 'c3:Indie+P90+HEAD']; precision=None, recall=0.0 (wording stays
"partially flags").

**Verdict: FAIL.** Detail in `sd2c_composition_results.json`.

### SD2c disposition + cross-gate synthesis (composer does NOT dominate on a strong dense backbone) → FAIL
K selected = 0.25 by convergence (frac 1.00; K=0.5→0.36, K=0.1→0.99); documented, not outcome-tuned.
User-level bootstrap (B=10,000, Holm across 3 points): C2' − B-λ HR@10 = **−0.477 / −0.443 / −0.392pp**
at {50,65,80}% (all CIs exclude zero on the NEGATIVE side; n_dominant 0). ±50% K sensitivity: 0
dominant at both 0.5× and 1.5× — a STABLE negative. Matched-point |worst-sat mismatch| 2.7–3.3pp.
**Adaptation budget NOT spent** (the FAIL is not a convergence issue — K is already convergence-
optimal and the result is K-stable; no mechanism-preserving tweak reverses a −0.4pp gap).

**Verdict: SD2c FAIL** — on the strong learned SASRec backbone over Steam's dense 12k-item catalog,
the finely-resolved global-s B-λ table is as good or SLIGHTLY BETTER than the closed-loop per-value
composer at matched retention. This is the strongest instance of the cross-gate pattern already
recorded (M4A T2 +11/+7/+3pp on a weak-ish SASRec → Amazon S2c +0.03pp on item-kNN → X1 rel 46.2%
→ Steam SD2c −0.4pp): **per-value composition's retention advantage over a fine global-s table
shrinks toward zero and reverses as the backbone gets stronger / the catalog denser**, because a
strong backbone's satisfaction curves are smooth and a fine global-s table already lands near each
value's operating point. Infeasibility detection (descriptive): 0/4 tension pairs flagged infeasible
at 90% (recall 0.0) — on Steam's dense catalog every composed request (including tension hypotheses)
is jointly FEASIBLE, unlike M4A/Amazon; the "partially flags" wording holds (here it flags nothing
because nothing is infeasible). Thesis (§7.8, C3 scope): the composer's added value on Steam is NOT
retention (B-λ ties/wins) but per-attribute calibration (SD2a genres/price + SD2b bidirectional);
narrow C3's "retention-preserving composition" claim to exclude the strong-dense-backbone regime.

### STAGE 2 (Steam) SUMMARY — third dataset, strong learned backbone
- **SD0 PASS** — 281,210 users / 11,961 items / 3.48M interactions (5-core), repeat 0.0 (structural);
  attribute inventory genres 98.5% / price 90.5% / pop tiers 100%.
- **SD1 → SASRec** (val HR@10 12.90% > item-kNN 10.18% > popularity 5.68%); the strong learned
  backbone the condition targeted. (Fixed a TransformerEncoder padded-row NaN bug; numbers validated.)
- **SD2a FAIL** (6.62pp) — genres 4.63 + price 0.93 pass, rel 68.95%; pop_tier 17.62 (HEAD 97.9%
  base-rate floor from SASRec popularity bias; positive-only λ cannot suppress). Structural; A3 not spent.
- **SD2b PASS** (0.515pp) — bidirectional/avoidance recovers the tier-suppression capability
  (HEAD 98.1%→4.3/8.8/18.1% at {5,10,20}%). Best of the three datasets.
- **SD2c FAIL** — composer does not dominate fine-grid B-λ (−0.48/−0.44/−0.39pp, K-stable,
  user-level bootstrap+Holm); infeasibility recall 0/4 (dense catalog → all requests feasible).

**Net cross-domain finding (per-dataset, nothing averaged):** the control layer's per-attribute
CALIBRATION is the portable, load-bearing contribution (genres/price calibrate; bidirectional
suppression is the strongest yet); its COMPOSITION-frontier retention edge over a fine global-s
table is backbone-dependent and vanishes/reverses on a strong learned backbone; and a
popularity-biased backbone requires the bidirectional mechanism for sub-base-rate tier targets.
Scope updates land in §7.8 (new) + C1–C3 (per-dataset statements only). Figures
`fig_steam_calibration`, `fig_steam_frontier`.

**Time-box note:** SASRec tuning stayed within the M4A-class budget (single fixed config, 40
epochs, ~53 min) — well under the 2× stop-and-report threshold.

---

## 2026-07-20 — STAGE 3, Gate S6 (external-signal diversity) — OWNER GO GRANTED

**Hypothesis-class declaration (load-bearing paragraph, copied verbatim per handoff):** S4 closed
the class *personalization signals derived from the frozen backbone's own representations*, by
measured mechanism (logit–signal Pearson 0.936). S6 tests a DIFFERENT class, named in the thesis's
own future work (§10): an **external** per-user, item-level signal. S6 is attempt #1 of this class,
with a pre-committed budget of ONE design and NO redesign, regardless of outcome. It is not attempt
#4 of the closed class, and the thesis will state this distinction explicitly wherever S6 is reported.

**Primary design:** `boost_u(i) = λ · match(i) · relu(sim_content(profile_u, i))`, `sim_content` =
the repository's existing content channel (genres-TFIDF; MiniLM permitted only if TFIDF profiles are
degenerate — ONE chosen before running, recorded). `profile_u` = mean content vector of the user's
history items. Same sim/normalization/candidate-pool conventions as S4; C2c's bars.

**Mechanism precondition (stop-before-evaluation):** measure Pearson(backbone logit, content sim) on
the matching set FIRST. If |r| ≥ 0.5 → STOP, record `PRECONDITION-FAIL` (finding: "the obvious
external signal is backbone-collinear too"). If |r| < 0.5 → proceed.

**Diagnostic control (always runs alongside primary):** random per-user rotation — fixed per-user
unit vector (seeded from user id) replacing `profile_u`. Interpretation table (pre-registered):
primary+control both pass coverage → decorrelation alone suffices (semantics unnecessary); primary
passes, control fails retention → semantic external signal necessary AND sufficient (strong result);
primary+control both fail → external-signal class weakened, §7.6 boundary extends one ring; primary
fails, control passes coverage → the content signal is the problem not the class (reported, NO second
design, budget = 1).

**Bars (C2c's + retention guard):** coverage gap within ±5pp at matched 60% satisfaction AND
retention change CI lower bound > −1.0pp (user-level bootstrap, Amendment A2). Either verdict is
thesis-positive.

## 2026-07-20 — Gate S6 VERDICT (external-signal diversity; genres-TFIDF, frozen W1a)

Content channel = genres-TFIDF (default; zero-tag rows 0.03% -> non-degenerate,
MiniLM not needed). Attempt #1 of the EXTERNAL-signal class (budget=1, no redesign), distinct from
S4's closed backbone-derived class. Precondition Pearson(logit, content sim) = 0.1579 (< 0.5, proceeded). PRIMARY: mean coverage gap +17.30pp (|gap|<=5: False), retention -3.13pp CI[-3.3242106437683105, -2.9420962510630493] (lower > -1.0: False). CONTROL (random rotation): cov gap +0.93pp (True), retention +5.56pp CI[5.287719136103988, 5.8343857526779175]. Interpretation: content signal is the problem, not the class (primary fails, control passes coverage); NO second design (budget=1). **Verdict: FAIL.**

Either verdict is thesis-positive: PASS upgrades the layer to diversity-capable-with-external-signal
(new §7.9); FAIL/PRECONDITION-FAIL is the fourth characterized negative and SHARPENS §7.6/§10
("tested and bounded" beats "speculated"). C-numbering update deferred to owner.
