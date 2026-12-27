# DECISION6 — CONTROL-T2: Phase 2 (Amazon replication, robustness, deeper probes) + repository hygiene

Dated entries for all Phase 2 stages (S0–S5), applying `CONTROL_T2_PHASE2_HANDOFF.md`'s
pre-registered criteria verbatim against computed numbers, in the DECISION5 format.
Standing honesty rules unchanged (carried over from STEER-T1 §0/§6 and restated in every
prior DECISION file): gates evaluated exactly as written, a near-miss is a miss, no
post-hoc bar edits, anomalies verified and reported (not silently fixed and rerun),
fabricated provenance never. Resource-safety §0 protocol (static pre-flight per stage,
`--dry-run` RAM/VRAM projection with 60%/80% launch thresholds, runtime watchdog + OS
memory cap, disk budget, top-K-only caches, incremental append-safe idempotent jobs,
`nvidia-smi` before GPU work) is binding for every compute stage below. EACA-Onion repo
remains READ-ONLY.

**Phase entry state:** Phase 1 (CONTROL-T1) is complete — calibrator PASS (Gate C2a:
2.04pp vs B-λ 9.47pp; bidirectional C1b 0.97pp), retention-preserving composer PASS
(T2 frontier: C2′ dominates B-λ at 3/3 matched points {50,65,80}% with CIs excluding
zero, +11.23 / +6.53 / +3.06pp retention), diversity FAILED twice (C2c, C2c′; root cause:
non-personalized item-level boosts homogenize slates). SCALE-KT2 T3 budget audit:
`OPEN_PROBLEM_HARDENED` (4× epoch budget did not close the Amazon popularity gap). See
`control_t1/outputs/DECISION5.md` and `scale_kt2/outputs/DECISION_SCALEKT2.md` for those
gate entries; they are not relitigated here.

---

## 2026-07-18 — S0 (CONTROL-T2 §S0: Phase 2 git workflow, formalized before any other change)

S0 gates nothing scientific; it formalizes the version-control workflow started in T1b so
that DECISION provenance is protected for the rest of Phase 2. Executed this session:

1. **Clean-tree check.** Before any change the working tree held exactly one untracked
   file, `CONTROL_T2_PHASE2_HANDOFF.md` (the Phase 2 plan itself). No other uncommitted
   changes. Largest tracked file is 1.2 MB (`outputs/pilotA_genre_map.json`); no tracked
   file exceeds 100 MB (verified via `git ls-files | xargs du -m | awk '$1>100'` → empty).

2. **`phase1-complete` tag.** Tagged at commit `b7d495b` (`T2 result: 4x epoch budget
   audit complete … / composer frontier PASS`), the last Phase 1 commit, BEFORE committing
   the Phase 2 handoff — so the tag marks the exact gate-verified Phase 1 endpoint and the
   CONTROL-T2 handoff commit is the first commit of Phase 2.

3. **Trunk / branch model.** This repository's trunk branch is **`master`** (pre-existing;
   the handoff's generic "`main`" = this repo's `master` — no rename performed, to avoid
   disrupting the owner's existing setup; owner may rename if preferred). Trunk holds
   gate-verified states only. Each stage works on a branch (`s1-hygiene`, `s2-amazon`,
   `s3-robustness`, `s4-personalized-boost`, `s5-backbone-agnostic`), merged to trunk ONLY
   when its DECISION6 entry is written and its results committed. Experiments that go wrong
   die on their branch; trunk never regresses. History on trunk is never rewritten (no
   force-push, no rebase of merged commits) — DECISION provenance depends on it.

4. **Commit discipline.** Commit-per-gate continues (message = gate name + verdict);
   additionally commit before and after any refactor touching shared code (`legacy_io/`,
   eval harness) with the refactor described.

5. **`.gitignore`.** Already excludes score caches and all >100 MB binaries (`data/`,
   `*.pkl`, `*.pt`, `control_t1/outputs/score_cache_top2000.npz`); these are listed with
   sizes in `README.md`. No change needed. `phase2-freeze` tag will be applied at the
   Sep 26 hard freeze (§7), not now.

**Verdict: DONE (non-scientific).** S0 complete. S1 (repository hygiene sweep) proceeds on
branch `s1-hygiene`, to be merged only after the owner glances at `HYGIENE_REPORT.md`
(owner ping point, §7).

---

## 2026-07-18 — S1 (CONTROL-T2 §S1: repository hygiene sweep, branch `s1-hygiene`)

Documentation-readiness sweep (gates nothing scientific). Executed per §S1's rules: MOVES and
DOCUMENTS only; does NOT delete result artifacts, does NOT edit DECISION-file contents, does NOT
touch cached scores. Deliverables produced this session on branch `s1-hygiene`:

1. **README.md rewrite** — top-level project map, one section per phase (P0, P0X,
   STEER-P1/PRIME, SCALE-KT, STEER-T1, CONTROL-T1, SCALE-KT2, CONTROL-T2) with purpose · code
   location · DECISION location · results/figures · verdict; plus git-workflow, environment
   (Python 3.10.20 / torch 2.7.1+cu118 / CUDA 11.8 / RTX A6000 48GB), and the large-file list.
2. **`outputs/RESULTS_INDEX.md`** — every results JSON/table/cache/figure across all phases:
   path · one-line content · producing script · DECISION entry. Producing scripts recovered by
   basename cross-reference of every tracked `.py`. Documentation backbone paired with the dossier.
3. **`HYGIENE_REPORT.md`** — dead-file audit (list, don't delete). Finding: repo is clean — NO
   superseded scripts, drafts, duplicate caches, or backup files. Only cleanup items: empty
   placeholder dirs (`probes/p3_fdsa_lite/` abandoned; `thesis_phase1/{w2,w3,w4}_*` planned-unrun)
   and 12 `__pycache__/` dirs (removed directly — permitted junk). Plus a disk audit of ~3.8 GB of
   gitignored regenerable binaries in the working tree (owner decides pruning; S2 backbone
   candidates flagged "keep").
4. **`outputs/MOVED.md`** — directory-normalization mapping. Decision recorded: **no result
   artifacts physically relocated** (producing scripts hard-code output paths → a move without a
   coordinated script refactor would desync them and make every DECISION path citation depend on
   this bridge). One-hop findability is delivered by RESULTS_INDEX instead; a uniform
   `<phase>/outputs/` layout is recommended only as a future owner-approved gate-committed refactor.
   Old paths == current paths (identity mapping) — all DECISION citations remain directly resolvable.
5. **Environment capture** — `env/requirements-lock.txt` (exact `pip freeze`); Python/CUDA/torch/GPU
   versions recorded in README.
6. **`outputs/RESEARCH_DOSSIER.md` refresh** — arc extended with Step 8 (CONTROL-T1 Phase 1 final
   state incl. the T2 composer-frontier PASS) and Step 9 (SCALE-KT2 4×-budget curve,
   OPEN_PROBLEM_HARDENED); claims table rows 21–25 added; CONTROL-T1 Stage 2b dual-run provenance
   note added to §7 honesty register; the stale "CONTROL-T1 not yet executed" MISSING bullet
   resolved. All numbers reproduced from `DECISION5.md` / `DECISION_SCALEKT2.md`, not memory.

**Verdict: DONE (non-scientific), pending owner review.** Per §7 this is an owner ping point:
`s1-hygiene` is committed but **NOT merged to trunk** until the owner glances at `HYGIENE_REPORT.md`.
S2 (Amazon replication) begins its attribute inventory + backbone-selection pre-registration next.

---

## 2026-07-18 — S2 backbone selection (CONTROL-T2 §S2, recorded BEFORE any control experiment)

Per §S2 the backbone is chosen by **measured HR@10** among {popularity, the 4×-budget SASRec
checkpoint, item-kNN}, on the identical protocol used for the historical popularity number
(full-catalog rank over all 207,649 items, leave-last-out, worst-case ties, full 729,576-example
TEST set). Selection recorded here before any calibrator/composer/diversity code runs.

| Backbone | TEST HR@10 | vs popularity | Source |
|---|---|---|---|
| **item-kNN (cosine co-occurrence)** | **1.3966%** | **1.58×** | `control_t2/outputs/s2_backbone_itemknn_results.json` (this session) |
| popularity | 0.8839% | 1.00× | `outputs/pilotB_gateB1_results.json` (historical, reused unchanged) |
| 4×-budget SASRec | 0.1569% | 0.18× | `scale_kt2/outputs/amazon_beauty_4xbudget_train_meta.json` (`final_test_HR10_pct`) |

**item-kNN method (leakage-audited):** behavioral (NOT content — content-kNN already lost to
popularity in P0X, DECISION2). Item–item cosine on co-occurrence built ONLY from each user's
training history (the non-zero items of their `val.pkl` item_seq; the val target is
second-to-last, so val item_seq is exactly the training portion — neither the val nor the test
target enters the similarity). Test users scored by summing similarity over their observed
history (test item_seq, which legitimately includes the val item), already-seen items excluded,
top-10 by worst-case ties. Code: `control_t2/s2_amazon/backbone_itemknn.py` (pure-CPU scipy
sparse, peak RSS 2.5 GiB, 337 s).

**Selected backbone: item-kNN (cosine co-occurrence), HR@10 = 1.3966%.** The replication proceeds
on this backbone. Narrative implications (flagged for the thesis, per §S2's instruction to note
the backbone story prominently):
- **The SCALE-KT/KT2 premise holds and sharpens:** no *learned* backbone is competitive here — the
  4×-budget SASRec (0.157%) loses to popularity (0.884%) by ~5.6×, and both lose to a simple
  behavioral kNN (1.397%). "Control over a memory-based (item-kNN) backbone on a large sparse
  catalog" is the honest Amazon story; it is strictly better than the popularity-backbone fallback
  the handoff anticipated, because item-kNN yields genuine *per-user* score vectors (popularity
  does not), so post-hoc per-user control is non-degenerate.
- **Hard reachability ceiling:** only **43.15%** of test targets co-occur with any history item
  (nonzero item-kNN score) — an absolute ceiling on this backbone (HR@10 1.40% sits inside a 43%
  reachable set). This is itself a reportable large-sparse-catalog finding and bounds what any
  control layer over item-kNN can achieve.

## 2026-07-18 — S2 attribute pre-registration (CONTROL-T2 §S2, written BEFORE any evaluation)

Exact control attributes, fixed now by measured coverage from the half-day inventory
(`control_t2/outputs/s2_attribute_inventory.json`, 100% catalog match, N=207,649). Mirrors Phase
1's three attribute *types* (categorical / ordinal-tier / continuous = M4A's genre / novelty_tier /
V·A):

1. **`category` (categorical) = Amazon `categories` hierarchy level L1.** Chosen by coverage:
   L0 is the constant root (1 value, useless); **L1 = 100% coverage, 59 raw values**; L2 = 98.9%;
   L3 = 94.4% but 264 values (too sparse); L4 = 38.4%. **Pre-declared cleaning:** L1's 59 values are
   11 genuine product categories (ranks 1–11 by frequency, Hair Care 26.7% → Men's Grooming 0.30%,
   all ≥600 items) plus 48 promotional-tag junk values ("National Lipstick Day", "Prime Day 2016",
   …; each ≤192 items). The panel uses **only L1 values with ≥500 items** — a pre-declared count
   floor, which selects exactly those **11 real categories** (ranks 1–11; Men's Grooming, count 622,
   is the last included). Full list in `control_t2/outputs/s2_category_L1_full.json` and
   `control_t2/outputs/s2_attribute_lookups_meta.json`.
2. **`brand_tier` (ordinal categorical) = `store` popularity tier.** Coverage 93.5%, 40,168
   distinct stores. Tiers by per-brand item count: **head (≥100 items; 165 brands, 19.4% of items),
   mid (10–99; 3,400 brands), tail (<10; 36,603 brands)** — the direct structural analogue of
   Phase 1's novelty_tier {HEAD, TORSO, TAIL}.
3. **`price` (continuous) = item price, used two ways.** Coverage **58.2%** (median $15.99, range
   $0.01–$3398). (a) **price-band (categorical):** pre-declared quartile bins with edges
   [9.98, 15.99, 26.99] (the measured quartiles). (b) **price-as-continuous:** log-price, the
   continuous attribute for the category×price composition case (replicates Phase 1's genre×V·A).
   **Coverage caveat (pre-declared):** all price-based requests are evaluated on the price-present
   subset only, and the price coverage (58.2%) is reported with every price result — nothing is
   silently imputed. **Pre-registered contingency:** if price's 58.2% coverage proves too
   restrictive for stable panels, switch the continuous attribute to **`average_rating`** (100%
   coverage, median 4.3, quartiles [4.0, 4.3, 4.5]) — declared now so the switch, if made, is a
   pre-registered contingency, not a post-hoc choice.

**Panel structure (mirrors Phase 1; the concrete value/request enumeration will be declared in the
S2a script docstring BEFORE any evaluation, per §S2):** ~10 single-attribute values per attribute,
frequency-stratified (category from the ≥500-item L1 list; brand_tier over its 3 tiers repeated
per anchor; price over its quartile bands); **12 two-attribute** composed requests and **≥6
three-attribute** composed requests, including declared **tension pairs** (e.g., high-price-band ×
tail-brand, which are negatively associated — the crowd-out/infeasibility probe that in Phase 1
mapped onto the composer's infeasibility detections).

**Gate battery (unchanged bars, pre-registered — restated for traceability):** S2a calibration
(≤5pp mean error AND ≥50% rel. improvement over global-λ), S2b bidirectional (≤5pp on a declared
avoidance panel), S2c composition (C2′ vs B-λ worst-attr × retention; strict dominance on ≥2 of
matched {50,65,80}% with CIs excluding zero). Cross-domain reporting rule (any gate passing on M4A
and failing on Amazon, or vice versa, reported as a cross-domain finding with mechanism, claims
narrowed to surviving scope, nothing averaged across datasets) is binding.

**Verdict: PRE-REGISTERED; backbone SELECTED (item-kNN, HR@10 1.3966%).** Per §7 this is an owner
ping point ("after the S2 backbone selection — it shapes the thesis narrative"). **STOP before any
control experiment** pending owner acknowledgement of the item-kNN backbone choice and the
attribute pre-registration. On go, S2a (calibration gate) builds first, enumerating the concrete
panel in its docstring before evaluation.

*(Owner acknowledged 2026-07-18: proceed to S2a on the item-kNN backbone; continuous attribute =
price, evaluated on the 58.2% price-present subset with coverage reported, average_rating retained
as the declared contingency fallback.)*

---

## 2026-07-18 — S2a INTERIM (diagnostic; NOT a final gate verdict — owner ping point after a gate FAIL)

The S2a calibrator (`control_t2/s2_amazon/gate_s2a_calibrator.py`) faithfully replicates Gate C2a
on the item-kNN backbone: per-attribute-value isotonic (satisfaction→λ) fit on the VAL sample,
evaluated on the TEST sample (seed-1997, N=20,000 each; 19 single-attribute values × 4 targets
{20,40,60,80}%, value-weighted). Panel enumerated in the script docstring/`common_amz.py` before
evaluation. Concrete panel: 11 categories + 3 brand tiers + 5 price-percentile points.

**What was measured (all calibrator numbers are real TEST measurements at the predicted λ):**
- **Pre-registered grid (Phase-1-identical: 20-pt uniform over [0, 1.3·λ_full]):** calibrator
  overall mean error = **10.57pp** (N=20k) → **FAILS** the ≤5pp absolute bar.
- **Fine grid (160–200-pt uniform, same [0, 1.3·λ_full] range):** calibrator overall mean error =
  **3.68pp** (N=6k confirmation) → clears the ≤5pp absolute bar.

**Diagnosed mechanism (verified, per honesty rules — anomaly → verify → report, no silent fix):**
the item-kNN backbone's scores are sparse (only 43.15% of targets are co-occurrence-reachable;
most items score exactly 0). A binary-attribute boost λ·match therefore flips matching items from
"buried" to "top" over a very narrow λ band — the satisfaction-vs-λ curve saturates within ~10% of
λ_full (e.g., category "Hair Care": 25%→79%→95% at λ = 0, 0.077, 0.154, with λ_full≈3.1),
whereas on SASRec (dense logits, Phase 1) saturation spanned most of [0, λ_full]. The fixed 20-point
Phase-1 grid places only ~1–2 points in item-kNN's steep rising region, so intermediate targets
(40/60%) are unresolvable — a **grid-resolution artifact, not an inherent calibrator failure**: the
mechanism itself calibrates to 3.68pp once the grid resolves the rising region.

**Also fixed (correctness, unambiguous):** the B-λ baseline evaluation now uses each value's
MEASURED achieved satisfaction at the nearest global s-grid operating point (was linearly
interpolated across the steep curve, which optimistically understated B-λ error — apples-to-apples
with the calibrator's measured achieved). The corrected B-λ number is pending a clean re-run.

**NO final verdict recorded.** Two owner-framing decisions gate the verdict (this is the §7
"after every gate FAIL" ping point, and it shapes the thesis narrative):
1. Is "scale the λ-fit grid to the backbone's score range" a fair, mechanism-preserving adaptation
   (grid density is a fitting hyperparameter; the ≤5pp / ≥50%-relative BARS are unchanged) —
   reported as the S2a result, precedent = STEER-P1→PRIME re-arming? Or does the literal
   Phase-1-grid FAIL stand as the cross-domain finding (calibrator does not replicate as-is on a
   sparse-score backbone), with the grid-scaled 3.68pp reported as a characterized secondary?
2. Pending (1), the clean final S2a run (corrected B-λ eval + the chosen grid, pre-registered)
   produces the recorded PASS/FAIL verdict.
The cross-domain reporting rule binds either way: M4A Gate C2a PASSed (2.04pp) on SASRec; whatever
S2a's framing, the SASRec-vs-item-kNN score-density mechanism is reported, claims narrowed to scope,
nothing averaged across datasets.

## 2026-07-18 — Gate S2a FINAL (CONTROL-T2 §S2, calibration on the item-kNN Amazon
backbone; per-attribute-value isotonic calibrator fit on VALIDATION, evaluated on TEST)

Owner-approved framing (2026-07-18): the lambda-fit grid is scaled to the backbone's score range
(GRID_N=200 uniform over [0, 1.3*lambda_full], a priori, same range/mechanism/bars
as Phase 1 -- only sampling DENSITY changes to resolve item-kNN's steep saturation). B-lambda uses
an equally fine 200-point s-grid to pick its single global operating point per type,
so the calibrator's advantage reflects PER-VALUE vs GLOBAL calibration, not grid density. The
Phase-1-identical GRID_N=20 FAIL (10.57pp) is recorded in the S2a INTERIM entry above as the
cross-domain nuance.

**Criterion:** calibrator beats B-lambda overall mean calibration error by >=50% relative AND achieves <=5.0pp absolute (19 single-attribute values x 4 targets {20,40,60,80}%,
value-weighted). Samples: seed-1997 VAL/TEST of 20000/20000 examples.

**lambda_full per type (item-kNN backbone, re-derived):** {"category": 3.2087, "brand_tier": 3.0715, "price": 3.1411}.

**Numbers:** calibrator overall mean error = 4.000pp; B-lambda overall mean error
= 11.577pp (measured at nearest global operating point, fine s-grid); relative
improvement = 65.4% (needs >=50%); absolute 4.000pp (needs <=5pp).
Per-type calibrator mean error: {"category": 3.567, "brand_tier": 4.628, "price": 4.577}.

**Verdict: PASS.**

**Cross-domain vs Phase 1 (M4A Gate C2a PASS, 2.038pp on SASRec):** Calibrator beats the global-lambda table and clears the 5pp bar on the item-kNN Amazon backbone; S2a SURVIVES. Fitted per-value curves carry to S2b/S2c.

## 2026-07-18 — Gate S2b (CONTROL-T2 §S2, bidirectional/avoidance calibrator on
the item-kNN Amazon backbone; negative-lambda-extended isotonic fit on VALIDATION, evaluated on
the pre-declared avoidance panel on TEST)

**Criterion:** bidirectional calibrator overall mean error on the avoidance panel (19 values x [0.05, 0.1, 0.2], value-weighted) <= 5.0pp. Symmetric fit grid [-1.0*lambda_full, +0.3*lambda_full],
GRID_N=200 (same width/density as S2a, shifted to the sub-base-rate region). Samples: seed-1997
VAL/TEST of 20000/20000.

**Numbers:** overall mean error = 1.628pp (needs <= 5.0pp). Per-type:
{"category": 1.484, "brand_tier": 0.679, "price": 2.512}.

**Verdict: PASS.**

**Action taken (cross-domain vs M4A Gate C1b PASS, 0.97pp):** Bidirectional calibrator clears the avoidance-panel bar on the item-kNN Amazon backbone; S2b SURVIVES -- sub-base-rate 'avoid X' targets are well-calibrated too (replicates M4A Gate C1b PASS, 0.97pp).

## 2026-07-18 — Gate S2c (CONTROL-T2 §S2, composition frontier on the item-kNN
Amazon backbone; closed-loop C2' vs B-lambda, worst-attribute-satisfaction x HR@10 retention)

**Criterion:** C2' strictly dominates B-lambda on worst-attr-satisfaction x HR@10 retention on a contiguous region covering >=2 of matched {50,65,80}% with pooled CIs excluding zero (lower bound > 0). Panel: 12 two-attribute + 6 three-attribute composed requests
(pre-declared in the script docstring, incl. tension pairs). C2' closed-loop (tol=0.02, max_iter=
30, K=0.1*lambda_full -- backbone-scaled control gain, same owner-approved adaptation
as S2a's grid density: item-kNN's ~10%-of-lambda_full saturation makes Phase-1's K=0.5 overshoot
and never converge; K scaled to the rising region, chosen by convergence not outcome), warm-started
from the per-value calibrator at each target. Control sample N=3000 (VAL, cached); frontier TEST
N=20000 (cached); pooled bootstrap b=10,000.

**Matched worst-attr points (pooled across 18 requests):**
{
  "50": {
    "mean_diff_pp": 0.5594444444444444,
    "ci95_pp": [
      0.5322222222222223,
      0.5869444444444445
    ],
    "p_value": 0.0,
    "n_pooled": 360000,
    "dominates": true
  },
  "65": {
    "mean_diff_pp": 0.6505555555555556,
    "ci95_pp": [
      0.6238819444444446,
      0.6772222222222222
    ],
    "p_value": 0.0,
    "n_pooled": 360000,
    "dominates": true
  },
  "80": {
    "mean_diff_pp": 0.44888888888888884,
    "ci95_pp": [
      0.4266666666666667,
      0.4716666666666667
    ],
    "p_value": 0.0,
    "n_pooled": 360000,
    "dominates": true
  }
}

**Dominant at 3/3; contiguous requirement met: True.** Secondary (joint-sat
matched, Phase-1 T2 axis, reported not gated): {"50": {"mean_diff_pp": 0.49722222222222223, "ci95_pp": [0.4691666666666667, 0.5258333333333334]}, "65": {"mean_diff_pp": 0.5983333333333334, "ci95_pp": [0.5719444444444445, 0.6255555555555556]}, "80": {"mean_diff_pp": 0.4152777777777778, "ci95_pp": [0.39249999999999996, 0.4380555555555556]}}.

**Infeasibility:** 2/5 tension pairs infeasible at target=90%
(closed loop did not converge within 30 iters) -- the empirical compatible-vs-tension check.

**Verdict: PASS.**

**Action taken:** C2' dominates B-lambda on a contiguous majority of the matched worst-attribute-satisfaction points with CIs excluding zero -- retained as 'retention-preserving composition' (replicates M4A T2 PASS: +11.23/+6.53/+3.06pp at 50/65/80%).

## 2026-07-18 — Gate S4 (CONTROL-T2 §S4, personalized-boost diversity probe on the
FROZEN W1a M4A backbone; boost_u(i)=lambda*match*relu(cos(user_state,item_emb)), inference-only,
THIRD and FINAL diversity attempt)

**Criterion:** (a) mean coverage gap at matched 60% satisfaction within +-5.0pp of unsteered (62.00%); (b) HR@10 retention vs B-lambda at matched 60%, mean per-request CI lower bound >= -2.0pp. Sim/normalization/candidate-pool pre-registered in the script
docstring before evaluation. 19-request single-attribute panel, matched 60% satisfaction.

**(a) Coverage:** mean gap = +15.83pp (needs |gap|<=5.0pp). Pass: False.

**(b) HR@10 retention:** mean per-request 95%-CI lower bound of (personalized - B-lambda) HR@10 at
matched 60% = -0.33pp (needs >=-2.0pp). Pass: True.

**Concentration diagnostic (max item share across users' top-10 at 60%):** personalized mean
25.1% (max 44.3%) vs B-lambda 26.6% vs Phase 1's
64% baseline.

**Verdict: FAIL.**

**Action taken:** Personalized boost failed the coverage/retention bars -- per the handoff, diversity is now closed PERMANENTLY for this thesis (three characterized failures: MMR C2c, quota C2c', personalized S4); no fourth design under any framing. The concentration diagnostic vs Phase 1's 64% is reported either way.

## 2026-07-19 — Gate S3 (CONTROL-T2 §S3, seed robustness: calibrator + composer re-run over
seed-13/42 M4A backbones + original seed-1997 W1a, all frozen; mechanism unchanged from Phase 1)

**Criterion:** the calibrator (Gate C2a bars) and composer (T2 frontier dominance) qualitative
conclusions hold on >=2/3 backbones. Mechanism UNCHANGED from Phase 1 (SASRec dense logits:
Phase-1 grid GRID_N=20, K_MULT=0.5 — no backbone-scaling; that was item-kNN-specific in S2).
Seed-13/42 backbones trained at the W1a-identical config (val NDCG@10 31.64 / 31.46, vs W1a's
31.36). Composer matched on JOINT satisfaction (Phase-1 T2's exact axis).

**Sanity anchor:** the eval reproduces Phase 1 EXACTLY on the original seed-1997 backbone —
calibrator 2.0384pp (== DECISION5 Gate C2a's 2.038pp), B-lambda 9.47pp (== 9.469pp), composer
dominant 3/3 (== the original T2 PASS). The S3 harness is faithful.

**Calibrator (Gate C2a):** PASS on **3/3** backbones. Per-seed calibrator mean error vs B-lambda:
seed 1997 = 2.04pp vs 9.47pp; seed 13 = 2.10pp vs 9.04pp; seed 42 = 2.09pp vs 9.56pp (all clear
<=5pp absolute AND >=50% relative).

**Composer (T2 frontier):** PASS on **3/3** backbones — C2' dominant at 3/3 matched points
{50,65,80}% (pooled CIs excluding zero) on every seed.

**Verdict: PASS.** Both CONTROL-T1 conclusions (calibrator survives; composer is
retention-preserving) are **seed-stable** across three independently-trained M4A backbones — a
strengthening of the Phase-1 result, not a flip.

**Provenance note (honesty rules — no silent fix):** the eval completed correctly and printed all
three backbones' verdicts (`control_t2/outputs/logs/s3_eval_stdout.log`, committed), but the final
`json.dump` hit a numpy-int serialization bug that truncated `gate_s3_results.json` mid-write
BEFORE this DECISION entry was auto-appended. The bug is fixed in `gate_s3_eval.py`
(`_json_default`); the eval is deterministic (fixed seeds, frozen backbones), so a re-run
reproduces these exact numbers. This entry and the repaired `gate_s3_results.json` are transcribed
from the committed stdout (the genuine computed output), not re-derived from memory. The
calibrator-stability sub-check (5 bootstrap-resampled VAL splits, protocol material, no gate) was
not part of this run and remains optional follow-up.

## 2026-07-19 — S4 addendum (mechanism quantified; no gate change)

Follow-up to the Gate S4 FAIL above (verdict unchanged). The qualitative "sim is collinear with
the base logit" claim is now quantified on the W1a backbone (genre:pop matching set, 2,000 test
users): Pearson(logit, sim) = **0.936** over matching items; the personalized boost changes only
~15% of the top matching items (top-20 overlap 0.85 vs logit-only) and *reduces* distinct top-1
matching items across users (766 → 555). Structural, not a tuning miss: a frozen backbone's only
per-user signal (its user-state) is already in the base ranking, so it cannot diversify against
itself. Full write-up in `outputs/PAPER_NOTES.md` §16a. Diversity remains closed (three
characterized failures).

## 2026-07-19 — Phase 2 consolidation (S0–S4 complete; S5 eval handed off to a new chat)

Owner-directed wrap-up after GPU recovery from a power outage (which killed no committed work; the
BERT4Rec training had already completed — val NDCG@10 27.56, best_state intact). Documentation
brought current to the S0–S4 state:
- **README.md** CONTROL-T2 section rewritten with all stage verdicts (S0/S1 done; S2a/S2b/S2c PASS
  on item-kNN; S3 PASS 3/3; S4 FAIL/diversity closed; S5 backbone trained, eval pending) + layout.
- **outputs/RESULTS_INDEX.md** — CONTROL-T2 artifacts indexed (S2 inventory/backbone/gates, S3, S4,
  S5 training; `gate_s5_results.json` marked PENDING).
- **outputs/RESEARCH_DOSSIER.md** — arc Step 10 (CONTROL-T2) + claims table rows 26–30; S5 flagged
  eval-pending.
- **outputs/PAPER_NOTES.md** §16/§16a — already carries the CONTROL-T2 summary + quantified S4
  mechanism (added 2026-07-19).
- **S5_HANDOFF.md** written — self-contained instructions to run `gate_s5_eval.py` (backbone already
  trained; ~30–45 min; refit-only is the gate). S5 will be executed in a new chat.

**Verdict: DONE (documentation/consolidation).** Phase 2 science stands at: S2 replication PASS×3,
S3 seed-robustness PASS, S4 diversity FINAL FAIL (closed). S5 (backbone-agnosticism) is the only
open gate; its BERT4Rec backbone is trained and its eval is pre-registered and ready. Remaining
after S5: thesis figures (§6) and the `phase2-freeze` tag at the 2026-09-26 hard freeze (§7).

## 2026-07-19 — Gate S5 (CONTROL-T2 §S5, backbone-agnosticism: calibrator + composer
over a fresh BERT4Rec M4A backbone; zero-refit + refit-only variants, mechanism unchanged)

**Criterion:** refit-only variant passes S2a (calibration) AND T2/S2c (composition) bars on BERT4Rec. BERT4Rec trained fresh on discovery-fusion's M4A splits (tuned
cfg hidden=128/lr=5e-4/mask_prob=0.3; architecture copied to `legacy_io/bert4rec.py`, provenance
recorded). Mechanism unchanged from Phase 1 (dense logits: GRID_N=20, K_MULT=0.5).

**Zero-refit (Phase-1 W1a calibrator applied AS-IS, descriptive):** overall mean error =
1.75pp — still within 5pp (the layer transfers even without refit).

**Refit-only (the gate):** calibrator PASS (1.57pp vs B-lambda
6.93pp); composer T2 PASS (2/3 matched
points dominant).

**Verdict: PASS.** Claim: **backbone-agnostic control layer (refit-only)**. The calibrator + retention-preserving composer replicate on a bidirectional-cloze (BERT4Rec) backbone under refit-only, upgrading the control-layer claim to backbone-agnostic.

## 2026-07-19 — Pre-freeze audit (owner-directed full-repo correctness audit; findings,
corrections, and the PRE-REGISTERED Gate S2c revision — written BEFORE the S2c re-run)

Owner directed a full pre-freeze audit (data, architecture, results, docs) and then "fix all
the problems." Findings and dispositions, recorded before any corrected number is computed:

**1. Gate S2c (2026-07-18) matched-point degeneracy — MATERIAL, re-run pre-registered here.**
The S2c comparison gave B-lambda the Phase-1 11-point s-grid. On item-kNN's steep saturation
(the exact mechanism diagnosed in the S2a INTERIM entry) that grid is degenerate: B-lambda's
achieved worst-attr satisfaction jumps from ~0.2–0.8% (s=0) directly to ~97–99% (s=0.1), so
B-lambda had NO operating point near the matched {50,65,80}% targets. From the committed
`s2c_composition_results.json` per-request records: mean matched |worst_sat_mismatch| =
26.2pp (max 65.0pp), and C2' was evaluated on average 21.7pp BELOW B-lambda's satisfaction at
the "matched" points (e.g. at "matched 50%", c2:Fragrance+P90 pairs C2' at 48.8% vs B-lambda
at 98.9% satisfaction, where B-lambda's HR@10 has collapsed 1.455%→0.115%). The recorded
+0.56/+0.65/+0.45pp "dominance" therefore did not measure retention at matched satisfaction;
the 2026-07-18 PASS is not sustainable as stated. Phase-1's M4A T2 frontier and the S3/S5
composers are NOT affected (verified: on dense logits the same 11-pt grid resolves the range
smoothly — e.g. B-lambda worst-sat 0.8/6.4/15.9/26.3/37.8/49.5...% across the grid, so
nearest-matching is tight there); the flaw is item-kNN-specific.
**Pre-registered fix (before re-run):** B-lambda's s-grid at S2a's density — BLAM_S_GRID = 200
uniform points over the SAME [0,1] range (density-only change; the exact owner-approved S2a
adaptation, "so the advantage reflects per-value vs global calibration, not grid density").
C2' mechanism, panel, matched points, bootstrap, and BARS unchanged. The gate JSON now also
reports the matched-point mismatch summary so fairness is auditable. Verdict left entirely to
the re-run (recorded in the Gate S2c REVISED entry below, PASS or FAIL as computed); the
2026-07-18 entry stands as the superseded record per append-only rules.

**2. S2 backbone-selection protocol footnote — immaterial, verified.** The selection described
the three candidates' protocols as identical; one asymmetry existed (item-kNN excludes seen
items from candidates outranking the target; the historical popularity/SASRec evals did not).
Quantified by `control_t2/s2_amazon/audit_popularity_seen_exclusion.py` (this session): the
script reproduces the historical no-exclusion popularity number exactly (0.8839%) and measures
popularity WITH seen-exclusion = **0.8848%** — the selection (item-kNN 1.3966%) is robust to
the protocol either way. Recorded as a footnote; no selection change.

**3. Wording precision — corrected in code docstrings.** (a) backbone_itemknn.py's "val
item_seq is exactly the training portion" holds up to preprocess.py's MAX_LEN=50 window (the
last ≤50 training items); no leakage either way — the test target never enters the similarity.
(b) gate_s2a_calibrator.py's mechanism docstring still said "sweep 20 lambda" from the
Phase-1 template; the final run used GRID_N=200 (correctly stated elsewhere in the same file
and in the S2a FINAL entry). Both docstrings fixed.

**4. S5 clarifications — no verdict change.** (a) Axis: the S5 (and S3) composer frontier is
matched on JOINT satisfaction — Phase-1 T2's exact axis, the consistent choice on M4A — while
the "S2a/S2c bars" shorthand could be read as Amazon S2c's worst-attribute axis. Stated
explicitly here and in PAPER_NOTES §16b. (b) The S5 composer's 80% matched point is not just
"narrowly −0.15pp": its CI [−0.209, −0.086] excludes zero — a small but statistically
significant retention LOSS at the 80% point. The pre-registered bar (≥2 contiguous dominant
points, met at {50,65}%) is unaffected; the loss is now reported explicitly. (c) The S3/S5
harness does not retain per-request matched-point mismatch detail; Phase-1 curve smoothness
(item 1) supports the matching there, and adding mismatch recording is noted as optional
hardening, not a defect.

**5. Workflow deviation — documented, not repaired.** S4 was committed directly on the trunk
line (no `s4-personalized-boost` branch was created, contrary to the S0 declaration). Commit-
per-gate discipline was followed; history was never rewritten. Recorded for process honesty.

**Also verified sound during the audit (no action):** leave-last-out split construction and
the item-kNN leakage claim; BERT4Rec training hygiene (cloze on train windows only); S2a/S2b
VAL-fit→TEST-measure hygiene (S2a overall numbers recomputed exactly from the committed detail
tables); S3's exact Phase-1 reproduction anchor; figure determinism (regenerated PNGs
byte-identical to committed).

**Verdict: corrections applied; Gate S2c re-run pre-registered above, result recorded below.**

## 2026-07-19 — Gate S2c REVISED (CONTROL-T2 §S2, composition frontier on the
item-kNN Amazon backbone; closed-loop C2' vs B-lambda, worst-attribute-satisfaction x HR@10
retention; fine B-lambda s-grid per the pre-registered 2026-07-19 audit fix)

**Supersedes the 2026-07-18 Gate S2c entry's NUMBERS AND VERDICT** (that entry stands as the
record of the coarse-grid run; see the 2026-07-19 pre-freeze audit entry for the finding: the
11-pt B-lambda s-grid had no operating point near the matched points on item-kNN, mean matched
|mismatch| 26.2pp). This run: BLAM_S_GRID = 200 uniform points over [0,1]
(density-only change, S2a precedent); C2' mechanism, panel, matched points, bootstrap, and BARS
unchanged.

**Criterion:** C2' strictly dominates B-lambda on worst-attr-satisfaction x HR@10 retention on a contiguous region covering >=2 of matched {50,65,80}% with pooled CIs excluding zero (lower bound > 0). Panel: 12 two-attribute + 6 three-attribute composed requests
(pre-declared in the script docstring, incl. tension pairs). C2' closed-loop (tol=0.02, max_iter=
30, K=0.1*lambda_full -- backbone-scaled control gain, same owner-approved adaptation
as S2a's grid density), warm-started from the per-value calibrator at each target. Control sample
N=3000 (VAL, cached); frontier TEST N=20000 (cached); pooled bootstrap b=10,000.

**Matched worst-attr points (pooled across 18 requests):**
{
  "50": {
    "mean_diff_pp": -0.0008333333333333334,
    "ci95_pp": [
      -0.015277777777777777,
      0.013333333333333334
    ],
    "p_value": 0.9402,
    "n_pooled": 360000,
    "dominates": false
  },
  "65": {
    "mean_diff_pp": 0.03388888888888889,
    "ci95_pp": [
      0.021666666666666667,
      0.04666666666666667
    ],
    "p_value": 0.0,
    "n_pooled": 360000,
    "dominates": true
  },
  "80": {
    "mean_diff_pp": 0.030555555555555555,
    "ci95_pp": [
      0.02,
      0.041388888888888885
    ],
    "p_value": 0.0,
    "n_pooled": 360000,
    "dominates": true
  }
}

**Matched-point fairness (achieved-satisfaction mismatch, C2' minus B-lambda):**
{
  "50": {
    "mean_abs_pp": 9.393555045127869,
    "max_abs_pp": 22.115004539489746,
    "mean_signed_c2_minus_blam_pp": 2.7837774886025324
  },
  "65": {
    "mean_abs_pp": 5.472443713082208,
    "max_abs_pp": 22.115004539489746,
    "mean_signed_c2_minus_blam_pp": 3.0096104939778647
  },
  "80": {
    "mean_abs_pp": 2.7412224213282266,
    "max_abs_pp": 8.11799693107605,
    "mean_signed_c2_minus_blam_pp": 0.6667777034971449
  }
}

**Dominant at 2/3; contiguous requirement met: True.** Secondary (joint-sat
matched, Phase-1 T2 axis, reported not gated): {"50": {"mean_diff_pp": -0.017222222222222222, "ci95_pp": [-0.03166666666666666, -0.0030555555555555553]}, "65": {"mean_diff_pp": 0.009722222222222222, "ci95_pp": [-0.003611111111111111, 0.02277777777777778]}, "80": {"mean_diff_pp": 0.029722222222222223, "ci95_pp": [0.016944444444444446, 0.042499999999999996]}}.

**Infeasibility:** 2/5 tension pairs infeasible at target=90%
(closed loop did not converge within 30 iters) -- the empirical compatible-vs-tension check.

**Verdict: PASS.**

**Action taken:** C2' dominates B-lambda on a contiguous majority of the matched worst-attribute-satisfaction points with CIs excluding zero, now measured at genuinely matched operating points -- retained as 'retention-preserving composition' (replicates M4A T2 PASS: +11.23/+6.53/+3.06pp at 50/65/80%).

**Magnitude note (recorded with the verdict, same session):** the pre-registered bar (strict
dominance, pooled CIs excluding zero, >=2 contiguous) is met at {65,80}%, but the margins are
small — +0.034/+0.031pp, and 50% is a statistical tie (−0.001pp, CI [−0.015,+0.013]) — far
below both the superseded coarse-grid numbers (+0.56/+0.65/+0.45pp, an artifact of B-lambda
having no operating point near the matched targets) and M4A's T2 margins (+11.23/+6.53/+3.06pp).
The residual matching mismatch is conservative for this verdict (C2' sits on average
0.7–3.0pp ABOVE B-lambda's achieved satisfaction at the matched points, i.e. handicapped).
Honest cross-domain statement for the thesis: on the item-kNN Amazon backbone the
composition-frontier dominance replicates in bar and direction but NOT in magnitude — a
finely-resolved global-s table is nearly as retention-preserving as the closed-loop composer
there; the composer's clear added value on Amazon is per-attribute calibration (S2a) and
empirical infeasibility detection (2/5 tension pairs), with the retention edge marginal.

---

## 2026-07-20 — HARD FREEZE (CONTROL-T2 §7; tag `phase2-freeze`)

Owner-directed freeze, invoked EARLY: §7 scheduled the hard freeze for 2026-09-26, but all six
stages (S0–S5) completed with final verdicts, the pre-freeze audit ran, and its one material
correction (Gate S2c REVISED) is recorded — there is no open experimental work left to freeze
around. Freeze semantics are §7's, unchanged by the earlier date: **after this entry only
bug-verification of already-reported numbers is permitted; no new experiments.** Remaining time
before the Oct–Dec 2026 proposal defense is writing/consolidation only.

**Frozen final gate states (verbatim from the entries above; no numbers re-derived):**
- S0 git workflow / S1 hygiene sweep — DONE (non-scientific); all stage branches merged to trunk.
- S2 backbone selection — item-kNN (HR@10 1.3966% vs popularity 0.8839% vs 4×-SASRec 0.1569%).
- Gate S2a (calibration, item-kNN) — **PASS** (4.000pp vs B-λ 11.577pp, +65.4% rel).
- Gate S2b (bidirectional/avoidance) — **PASS** (1.628pp).
- Gate S2c (composition frontier) — **PASS per the REVISED 2026-07-19 entry**: dominant 2/3
  contiguous matched points {65,80}% with CIs excluding zero, margins +0.034/+0.031pp, tie at
  50%; the superseded 2026-07-18 coarse-grid numbers are never to be cited.
- Gate S3 (seed robustness) — **PASS** 3/3 backbones (seeds 1997/13/42).
- Gate S4 (personalized-boost diversity) — **FAIL**; diversity closed permanently (third
  characterized failure; mechanism quantified in the S4 addendum / PAPER_NOTES §16a).
- Gate S5 (backbone-agnosticism) — **PASS** (refit-only: calibrator 1.57pp vs B-λ 6.93pp;
  composer dominant 2/3 {50,65}%; zero-refit 1.75pp descriptive). Claim: backbone-agnostic
  control layer (refit-only).

**Consolidation state at freeze:** DECISION6 (this file) complete; five §6 thesis figures
committed and regenerated from gate JSONs (PAPER_NOTES §16c); README, RESULTS_INDEX,
RESEARCH_DOSSIER (claims rows 21–32), and PAPER_NOTES (§16–16d) all current. The annotated tag
`phase2-freeze` is applied at the commit that introduces this entry. Trunk history remains
append-only per S0.

**Verdict: FROZEN.** Next activity: thesis v1 drafting (writing only, from committed artifacts).
