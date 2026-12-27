# RESULTS_INDEX — every result artifact, one hop from any claim

Complete index of result JSONs, tables, caches, and figures across all phases: **path ·
one-line content · producing script · DECISION entry it supports.** This is the
documentation-writing backbone (paired with `RESEARCH_DOSSIER.md`). Gitignored binaries
(`*.pkl`, `*.pt`, `score_cache_top2000.npz`) are listed where they are load-bearing inputs,
flagged `[gitignored]`; they are regenerable from tracked code + `data/`.

Producing-script attributions were recovered by scanning every `.py` for the artifact's
basename (S1, 2026-07-18). Where a figure `.pdf` shares a script with its `.png` sibling, both
are attributed to that script even if only the `.png` string literal appears.

---

## P0 — MODEGATE-P0 (content-fusion kill tests, M4A-Onion) → `outputs/DECISION2.md`

| Artifact | Content | Producing script |
|---|---|---|
| `outputs/table0_dataset_slate.{csv,md}` | Multi-dataset replay-spectrum slate: repeat fraction + scale per candidate dataset (Probe 0) | `probes/p0_datasets/build_table0.py`, `build_table0_md.py` |
| `outputs/table1_content_inventory.{csv,md}` | M4A-Onion content-channel inventory (coverage, cardinality per channel) | `probes/p1_content_inventory/inventory.py` |
| `outputs/table2_content_knn.{csv,md}` | Content-kNN novel-slice HR@k per channel vs popularity (Probe 2) | `probes/p2_content_knn/content_knn.py` |
| `outputs/probe2_results.json` | Probe 2 headline: best channel genres_tfidf novel HR@5 +0.37pp (p=0.0002), 13× below 5pp floor | `probes/p2_content_knn/content_knn.py` |
| `outputs/probe2_ranks_cache.npz` | Cached per-example target ranks for the content-kNN channels (reused by D1/D2) | `probes/p2_content_knn/build_rank_cache.py` |
| `outputs/tableD1_novel_by_stratum.{csv,md}` | Popularity-stratified novel HR@5, SASRec vs content, HEAD/TORSO/TAIL (D1) | `probes/d1_popularity_strata/stratify.py` |
| `outputs/figD1_stratum_hr5.png` | D1 figure: SASRec novel HR@5 rises toward tail; content stays flat/weak | `probes/d1_popularity_strata/stratify.py` |

## P0X — MODEGATE-P0X (region-retrieval + zero-repeat Amazon) → `outputs/DECISION2.md`

| Artifact | Content | Producing script |
|---|---|---|
| `outputs/probeD2_results.json` | D2 region-retrieval gate: genres_tfidf median rank 4,353 (need ≤1,130), HR@500 19.43% (need ≥20%) — FAIL | `probes/d2_region_retrieval/region_retrieval.py` |
| `outputs/tableD2_region_retrieval.{csv,md}` | D2 per-channel target-rank / HR@k table vs popularity | `probes/d2_region_retrieval/region_retrieval.py` |
| `outputs/figX_region_cdf_m4a.{png,pdf}` | D2 CDF of target rank, content channels vs popularity, M4A novel slice | `probes/d2_region_retrieval/region_retrieval.py` |
| `outputs/resultsX.json` | P0X M4A content-probe numbers (region-retrieval summary) | (M4A content probe; regen via `probes/d2_region_retrieval/region_retrieval.py`) |
| `outputs/resultsX_amazon.json` | P2-AMZ Amazon Beauty content-kNN vs popularity: HR@5 ratio 0.50× (p≈0) — FAIL | `probes/p2_amazon/amazon_probe.py` |
| `outputs/tableAMZ_content_probe.{csv,md}` | Amazon Beauty content-kNN vs ID/popularity per-cutoff table | `probes/p2_amazon/amazon_probe.py`, `probes/pilotB_scale/gate_b1.py` |
| `outputs/figX_amazon_content_vs_id.{png,pdf}` | Amazon Beauty content-kNN underperforms popularity at every cutoff | `probes/p2_amazon/amazon_probe.py` |

## STEER-P1 / STEER-P1-PRIME (CFG steering dial pilot) → `outputs/DECISION3.md`

| Artifact | Content | Producing script |
|---|---|---|
| `outputs/pilotA_gateA1_results.json` | Gate A1: conditioned-training accuracy anchor | `probes/pilotA_steering/gate_a1.py` |
| `outputs/pilotA_gateA2_results.json` | Gate A2: oracle-conditioned accuracy | `probes/pilotA_steering/gate_a2.py` |
| `outputs/pilotA_gateA3_results.json` | Gate A3: CFG-extrapolation sweep — FAIL (dynamic range 1.13×, need ≥3×) | `probes/pilotA_steering/eval_steering_sweep.py` |
| `outputs/pilotA_steering_sweep_results.json` | Per-genre control-satisfaction vs CFG weight w ∈ {0,0.5,1,2,4} | `probes/pilotA_steering/eval_steering_sweep.py` |
| `outputs/fig_steering_sweep.{png,pdf}` | Gate A3 figure: satisfaction already ~83–92% at w=0, barely rises | `probes/pilotA_steering/make_fig_steering_sweep.py` |
| `outputs/pilotA_genre_{map,vocab}.json`, `pilotA_genre_map_meta.json` | Genre map/vocab for control tokens | `probes/pilotA_steering/build_genre_map.py` |
| `outputs/pilotAprime_gateA1prime_results.json` | Gate A′1: checkpoint reload sanity | `probes/pilotA_prime/reload_sanity.py` |
| `outputs/pilotAprime_gateA2_results.json` | Gate A′2: interpolation dial — PASS (2.8%→88.9% over 11 pts, 83.4% retention @ midpoint) | `probes/pilotA_prime/eval_interp_sweep.py` |
| `outputs/pilotAprime_gateA3_results.json` | Gate A′3: re-armed frontier vs post-hoc re-ranker | `probes/pilotA_prime/eval_frontier.py` |
| `outputs/pilotAprime_frontier_results.json` | A′3 frontier curve: dominance region [35.7%, 77.9%] vs capped re-ranker | `probes/pilotA_prime/eval_frontier.py` |
| `outputs/pilotAprime_results.json` | Consolidated STEER-P1-PRIME interpolation + frontier numbers | `probes/pilotA_prime/eval_frontier.py`, `eval_interp_sweep.py` |
| `outputs/fig_dial_curve.{png,pdf}` | Gate A′2 figure: satisfaction + HR@10 retention vs α (Figure 1/2 candidate) | `probes/pilotA_prime/make_fig_dial_curve.py` |
| `outputs/fig_frontier.{png,pdf}` | Gate A′3 figure: α-model vs capped re-ranker accuracy-vs-satisfaction | `probes/pilotA_prime/make_fig_frontier.py` |

## SCALE-KT / Pilot B (Amazon SASRec-vs-popularity loss calibration) → `outputs/DECISION3.md`

| Artifact | Content | Producing script |
|---|---|---|
| `outputs/pilotB_gateB1_results.json` | Gate B1: gBCE-SASRec vs popularity at fixed 40-epoch budget; the canonical popularity number (2× = 1.7678%) | `probes/pilotB_scale/gate_b1.py` |
| `outputs/pilotB_gateB2_results.json` | Gate B2: sampled-softmax+logQ — FAIL, GENUINE_OPEN_PROBLEM_CONFIRMED | `probes/pilotB_scale/gate_b2.py` |
| `outputs/amazon_beauty_gbce_sasrec_meta.json` | gBCE SASRec training meta (HR@10 0.1527%) | `probes/pilotB_scale/train_gbce_sasrec.py` |
| `outputs/amazon_beauty_logq_sasrec_meta.json` | logQ SASRec training meta (HR@10 0.1545%) | `probes/pilotB_scale/train_logq_sasrec.py` |
| `outputs/amazon_beauty_sasrec_reference_meta.json` | Reference SASRec meta (HR@10 0.1571%, the undertrained baseline) | `probes/p2_amazon/train_sasrec_reference.py` |
| `outputs/amazon_beauty_{gbce,logq,sasrec_reference}_predictions.pkl` `[gitignored]` | Full test prediction dumps (563M each) | as above |

## STEER-T1 (thesis-scale full-catalog re-ranker kill) → `outputs/DECISION4.md`

| Artifact | Content | Producing script |
|---|---|---|
| `outputs/w1a_gateW1a_results.json` | Gate W1a: independently-trained plain SASRec anchor (overall HR@5 34.37 / novel 21.32) | `thesis_phase1/w1_baselines/gate_w1a.py` |
| `outputs/w1a_plain_sasrec_train_meta.json` | W1a SASRec training meta (frozen backbone for CONTROL-T1) | `thesis_phase1/w1_baselines/train_plain_sasrec.py` |
| `outputs/w1b_frontier_results.json` | Gate W1b frontier: uncapped λ re-ranker vs α-model, no dominance region | `thesis_phase1/w1_baselines/eval_w1b_frontier.py` |
| `outputs/w1b_gateW1b_results.json` | Gate W1b verdict: FAIL — re-ranker dominates everywhere, architectural claim killed | `thesis_phase1/w1_baselines/eval_w1b_frontier.py`, `w1b_adjudication.py` |
| `outputs/w1b_adjudication_results.json` | Owner-directed adjudication: filter-then-rank +1.43pp HR@5 over oracle-conditioned model | `thesis_phase1/w1_baselines/w1b_adjudication.py` |
| `outputs/w1*_*.pt`, `w1b_*_predictions.pkl` `[gitignored]` | W1a checkpoint (resume 117M / best 30M) + prediction dumps | `thesis_phase1/w1_baselines/*` |

## CONTROL-T1 (Phase 1 post-hoc control layer) → `control_t1/outputs/DECISION5.md`

| Artifact | Content | Producing script |
|---|---|---|
| `control_t1/outputs/gate_c0_results.json` | Gate C0: score cache reproduces frozen-backbone HR@5 34.37 within ±0.05pp — PASS | `control_t1/stage0_setup/gate_c0.py` |
| `control_t1/outputs/gate_c1_results.json` | Gate C1 (thesis-existence): ≥1 naive-baseline weakness fires — PROCEED | `control_t1/stage1_baselines/eval_stage1.py` |
| `control_t1/outputs/stage1_results.json` | Stage 1 naive-baseline characterization (B-λ table, B-filter; crowd-out flags) | `control_t1/stage1_baselines/eval_stage1.py` |
| `control_t1/outputs/gate_c2a_results.json` | Gate C2a: calibrator 2.04pp vs B-λ 9.47pp (78.5% rel. improvement) — PASS | `control_t1/stage2_components/stage2_c1_calibrator.py` |
| `control_t1/outputs/stage2_c1_calibrator_results.json` | C1 per-value isotonic calibrator fit results | `control_t1/stage2_components/stage2_c1_calibrator.py` |
| `control_t1/outputs/stage2_c1_calibrator_curves.npz` | Fitted per-value calibrated-λ curves (reused by composer + diversity) | `control_t1/stage2_components/stage2_c1_calibrator.py` |
| `control_t1/outputs/gate_c2b_results.json` | Gate C2b: additive composer +2.38pp worst-attr (need +15pp) — FAIL | `control_t1/stage2_components/stage2_c2_composer.py` |
| `control_t1/outputs/stage2_c2_composer_results.json` | C2 additive composer full panel results | `control_t1/stage2_components/stage2_c2_composer.py` |
| `control_t1/outputs/gate_c2c_results.json` | Gate C2c: MMR diversity coverage gap +16.27pp — FAIL | `control_t1/stage2_components/stage2_c3_diversity.py` |
| `control_t1/outputs/stage2_c3_diversity_results.json` | C3 MMR diversity full results | `control_t1/stage2_components/stage2_c3_diversity.py` |
| `control_t1/outputs/gate_c1b_results.json` | Gate C1b: bidirectional calibrator 0.97pp on avoidance panel — PASS | `control_t1/stage2b_redesign/stage2b_c1b_bidirectional.py` |
| `control_t1/outputs/stage2b_c1b_results.json` | C1b bidirectional (negative-λ) calibrator full results | `control_t1/stage2b_redesign/stage2b_c1b_bidirectional.py` |
| `control_t1/outputs/gate_c2bprime_results.json` | Gate C2b′: closed-loop composer −5.43pp worst-attr, 5/18 infeasible — FAIL | `control_t1/stage2b_redesign/stage2b_c2prime_composer.py` |
| `control_t1/outputs/stage2b_c2prime_results.json` | C2′ closed-loop composer full results | `control_t1/stage2b_redesign/stage2b_c2prime_composer.py` |
| `control_t1/outputs/gate_c2cprime_results.json` | Gate C2c′: quota diversity coverage gap +23.04pp — FAIL | `control_t1/stage2b_redesign/stage2b_c3prime_quota_diversity.py` |
| `control_t1/outputs/stage2b_c3prime_results.json` | C3′ quota-constrained diversity full results | `control_t1/stage2b_redesign/stage2b_c3prime_quota_diversity.py` |
| `control_t1/outputs/gate_t2_frontier_results.json` | Gate T2: C2′ frontier dominates B-λ 3/3 matched pts {50,65,80}%, CIs exclude 0 — PASS | `control_t1/stage2b_redesign/t2_composer_frontier.py` |
| `control_t1/outputs/t2_composer_frontier_results.json` | T2 full frontier + infeasibility-vs-crowdout table | `control_t1/stage2b_redesign/t2_composer_frontier.py` |
| `control_t1/outputs/attribute_panel.json`, `attribute_lookups.npz` | Pre-registered attribute panel (genre/novelty_tier/VA) + per-item attribute lookups | `control_t1/stage1_baselines/common.py`, `stage0_setup/build_score_cache.py` |
| `control_t1/outputs/score_cache_top2000.npz` `[gitignored]` | Top-2000 frozen-backbone scores per test example (172M) | `control_t1/stage0_setup/build_score_cache.py` |

## SCALE-KT2 (4× budget audit) → `scale_kt2/outputs/DECISION_SCALEKT2.md`

| Artifact | Content | Producing script |
|---|---|---|
| `scale_kt2/outputs/amazon_beauty_4xbudget_epoch_curve.jsonl` | Per-epoch val NDCG@10/HR@10 + 5-epoch TEST HR@10 over 160 epochs (the motivating curve) | `scale_kt2/budget_audit/train_sasrec_4x_budget.py` |
| `scale_kt2/outputs/amazon_beauty_4xbudget_train_meta.json` | 4×-budget SASRec training meta; never reached 2× popularity — OPEN_PROBLEM_HARDENED | `scale_kt2/budget_audit/train_sasrec_4x_budget.py` |
| `scale_kt2/outputs/logs/4xbudget_dryrun_projection.json`, `4xbudget_watchdog.jsonl` | §0 resource-safety dry-run projection + runtime watchdog trace | `scale_kt2/budget_audit/train_sasrec_4x_budget.py` |
| `scale_kt2/outputs/amazon_beauty_4xbudget_*.pt`, `*_test_predictions.pkl` `[gitignored]` | 4×-budget checkpoint(s) + test prediction dump | `scale_kt2/budget_audit/train_sasrec_4x_budget.py` |

## CONTROL-T2 (Phase 2: Amazon replication, robustness, deeper probes) → `outputs/DECISION6.md`

| Artifact | Content | Producing script |
|---|---|---|
| `control_t2/outputs/s2_attribute_inventory.json` | S2 half-day Amazon attribute-coverage inventory (category L1/L2/L3, price, brand, rating) | `control_t2/s2_amazon/attribute_inventory.py` |
| `control_t2/outputs/s2_category_L1_full.json` | Full category-L1 distribution (11 real categories + promo-junk tail) | `control_t2/s2_amazon/attribute_inventory.py` |
| `control_t2/outputs/s2_backbone_itemknn_results.json` | S2 backbone selection: item-kNN HR@10 1.3966% (beats popularity/SASRec), 43.15% reachability ceiling | `control_t2/s2_amazon/backbone_itemknn.py` |
| `control_t2/outputs/s2_attribute_lookups.npz`, `s2_attribute_lookups_meta.json` | Per-item category_l1_id / brand_tier / log_price + panel value list, band edges | `control_t2/s2_amazon/build_attribute_lookups.py` |
| `control_t2/outputs/gate_s2a_results.json`, `s2a_calibrator_results.json` | Gate S2a calibration on item-kNN: 4.00pp vs B-λ 11.58pp (+65.4% rel) — PASS | `control_t2/s2_amazon/gate_s2a_calibrator.py` |
| `control_t2/outputs/gate_s2b_results.json`, `s2b_bidirectional_results.json` | Gate S2b bidirectional/avoidance: 1.63pp — PASS | `control_t2/s2_amazon/gate_s2b_bidirectional.py` |
| `control_t2/outputs/gate_s2c_results.json`, `s2c_composition_results.json` | Gate S2c composition frontier — REVISED 2026-07-19 (fair 200-pt B-λ grid; audit): C2′ dominant 2/3 contiguous {65,80}% (CIs excl. 0, small +0.03pp margins; tie at 50%) — PASS; mismatch summary + infeasibility table. Coarse-grid originals superseded (git history) | `control_t2/s2_amazon/gate_s2c_composition.py` |
| `control_t2/outputs/audit_popularity_seen_exclusion.json` | Pre-freeze audit: popularity HR@10 0.8839% (no exclusion, reproduces historical) vs 0.8848% (seen-exclusion) — backbone selection robust to the protocol footnote | `control_t2/s2_amazon/audit_popularity_seen_exclusion.py` |
| `control_t2/outputs/s2_itemknn_S.npz` `[gitignored]` | Item-item cosine similarity cache (item-kNN backbone, regenerable) | `control_t2/s2_amazon/common_amz.py` |
| `control_t2/outputs/gate_s3_results.json` | Gate S3 seed robustness: calibrator + composer hold on 3/3 backbones (seeds 1997/13/42) — PASS | `control_t2/s3_robustness/gate_s3_eval.py` |
| `control_t2/outputs/w1a_seed{13,42}_train_meta.json` | Seed-13/42 SASRec training meta (val NDCG@10 31.64/31.46) (`*_best_state.pt` gitignored) | `control_t2/s3_robustness/train_seed_sasrec.py` |
| `control_t2/outputs/gate_s4_results.json`, `s4_personalized_boost_results.json` | Gate S4 personalized-boost diversity: coverage gap 15.83pp — FAIL (diversity closed) | `control_t2/s4_personalized/gate_s4_personalized_boost.py` |
| `control_t2/outputs/bert4rec_train_meta.json` | S5 BERT4Rec training meta (val NDCG@10 27.56 ≈ EACA ref 27.68) (`bert4rec_best_state.pt` gitignored) | `control_t2/s5_backbone/train_bert4rec.py` |
| `control_t2/outputs/gate_s5_results.json` | Gate S5 backbone-agnosticism (BERT4Rec): refit-only calibrator PASS (1.57pp vs B-λ 6.93pp, +77.3%) + composer T2 PASS (C2′ dominant 2/3 contiguous matched pts) → **PASS**, backbone-agnostic (refit-only); zero-refit 1.75pp descriptive | `control_t2/s5_backbone/gate_s5_eval.py` |
| `control_t2/outputs/s5_backbone_agnostic_results.json` | Gate S5 full detail (zero-refit + refit-only variants, per-value errors) | `control_t2/s5_backbone/gate_s5_eval.py` |
| `outputs/fig_amazon_calibration.{png,pdf}` | Fig. S2a: mean abs calibration error per target, calibrator (≤5pp bar) vs B-λ, Amazon item-kNN | `control_t2/figures/make_thesis_figures.py` |
| `outputs/fig_amazon_frontier.{png,pdf}` | Fig. S2c (revised): C2′−B-λ HR@10 retention gain at matched {50,65,80}% (95% CIs, 2/3 dominant, CI-colored; mismatch note in title) | `control_t2/figures/make_thesis_figures.py` |
| `outputs/fig_seed_robustness.{png,pdf}` | Fig. S3: calibrator (~2pp) vs B-λ (~9pp) across seeds 1997/13/42, composer 3/3 dominant each | `control_t2/figures/make_thesis_figures.py` |
| `outputs/fig_personalized_boost.{png,pdf}` | Fig. S4 (FAIL): coverage gap 15.83pp vs ±5pp bar; top-item concentration fine (mechanism = collinearity) | `control_t2/figures/make_thesis_figures.py` |
| `outputs/fig_backbone_agnostic.{png,pdf}` | Fig. S5: BERT4Rec calibrator (zero-refit/refit vs B-λ) + composer matched-point gains → backbone-agnostic | `control_t2/figures/make_thesis_figures.py` |
| `control_t2/outputs/logs/s{2,3,4,5}_*.log`, `*_watchdog.jsonl` | Per-run stdout + §0 watchdog traces | (respective stage scripts) |

## Cross-phase documents (not gate artifacts)

| Path | Content |
|---|---|
| `outputs/RESEARCH_DOSSIER.md` | Single source of truth for paper/thesis: arc summary, protocol specs, finding-by-finding, consolidated claims table, figure inventory, positioning, limitations |
| `outputs/PAPER_NOTES.md` | Running per-gate paper notes across all phases |
| `outputs/positioning_table.md` | Related-work positioning (CTRL-Rec / StyleCSR / DPR vs this project) |
| `outputs/PREFLIGHT.md`, `PREFLIGHT_W1.md`, `control_t1/outputs/PREFLIGHT_STAGE{0,1}.md` | §0 resource-safety pre-flight records per stage |
| `outputs/logs/*.{log,jsonl,json}` | Per-run stdout, watchdog traces, dry-run RAM/VRAM projections |

## CONTROL-T3 (ADDENDUM-1) — post-freeze addendum program (2026-07-20)

Decision log: `outputs/DECISION7.md`. Per-stage report: `control_t3/outputs/ADDENDUM_REPORT.md`.
All post-`phase2-freeze`; frozen gates untouched. Protocol amendments A1/A2/A3 in DECISION7 header.

| Path | Content | Producer |
|---|---|---|
| `outputs/DECISION7.md` | CONTROL-T3 decision log (amendments + every gate verdict/decisive number) | (this program) |
| `control_t3/outputs/ADDENDUM_REPORT.md` | Per-stage verdict / decisive number / thesis modification+direction | written from JSONs + DECISION7 |
| `control_t3/outputs/ablation_pv_results.json` | Stage 0.1 per-value non-isotonic ablation: PV-LIN≡isotonic (M4A 2.038 / Amazon 4.000) → GRANULARITY×2 | `control_t3/stage0_appendixE/stage0_1_ablation.py` |
| `control_t3/outputs/replay_decomposition.json` | Stage 0.2 M4A repeat/novel decomposition: 65% seen-frac 1.7%, novel err 1.76× → ROBUSTNESS-CONFIRMATION | `control_t3/stage0_appendixE/stage0_2_replay.py` |
| `outputs/fig_w1b_uncapped_frontier.{png,pdf}` | Stage 0.3 W1b uncapped frontier (Appendix B): λ_full HR@10 1.49% vs α=1 16.96% | `control_t3/figures/make_w1b_frontier_fig.py` |
| `outputs/fig_replay_decomposition.{png,pdf}` | Fig E2: seen-frac + novel-slice calibration error vs thresholds | `control_t3/figures/make_replay_fig.py` |
| `control_t3/outputs/x1_backbone_itemknn_m4a_results.json` | Gate X1 substrate: M4A item-kNN HR@10 30.97%, degeneracy 0%, leakage audit | `control_t3/stage1_x1/backbone_itemknn_m4a.py` |
| `control_t3/outputs/x1_deconfound_results.json` | Gate X1: coarse 5.484pp (P1 true) / dense 2.805pp, rel 46.2% → CLAIM-C3-SCOPE-NARROWS | `control_t3/stage1_x1/gate_x1_calibrator.py` |
| `control_t3/outputs/x1_novelty_diagnosis.json` | X1 owner-directed diagnosis: STRUCTURAL (TAIL base-rate floor 67.3%, 90%-tail catalog) → A3 not spent | `control_t3/stage1_x1/x1_diagnose_novelty.py` |
| `outputs/fig_x1_grid_scaling.{png,pdf}` | Fig X1: grid densification ports the calibrator; residual localized to novelty_tier | `control_t3/figures/make_x1_fig.py` |
| `control_t3/outputs/sd0_preprocess_results.json` | Steam SD0: 281,210 users / 11,961 items / 3.48M inter, repeat 0.0; attribute inventory | `control_t3/stage2_steam/sd0_preprocess.py` + `sd0_attribute_inventory.py` |
| `control_t3/outputs/sd1_backbone_selection_results.json` | Steam SD1: SASRec HR@10 12.90% > item-kNN 10.18% > pop 5.68% → SASRec (incl. TransformerEncoder NaN-fix note) | `control_t3/stage2_steam/sd1_backbone_select.py` |
| `control_t3/outputs/gate_sd2a_results.json`, `sd2a_calibrator_results.json` | Steam SD2a calibration: 6.62pp (pop_tier:HEAD 97.9% floor) — FAIL; genres 4.63/price 0.93 pass, rel 68.95% | `control_t3/stage2_steam/gate_sd2a_calibrator.py` |
| `control_t3/outputs/gate_sd2b_results.json`, `sd2b_bidirectional_results.json` | Steam SD2b bidirectional/avoidance: 0.515pp — PASS (HEAD 98.1%→4.3% at 5%) | `control_t3/stage2_steam/gate_sd2b_bidirectional.py` |
| `control_t3/outputs/gate_sd2c_results.json`, `sd2c_composition_results.json` | Steam SD2c composition: C2'−B-λ −0.48/−0.44/−0.39pp (user-level bootstrap, K-stable) — FAIL; infeas recall 0/4 | `control_t3/stage2_steam/gate_sd2c_composition.py` |
| `outputs/fig_steam_calibration.{png,pdf}`, `fig_steam_frontier.{png,pdf}` | Figs SD2a / SD2c on Steam SASRec | `control_t3/figures/make_steam_figures.py` |
| `control_t3/outputs/s6_external_diversity.json` | Gate S6: precondition Pearson 0.158<0.5; primary cov +17.3/ret −3.13 FAIL, control +0.9/+5.56 PASS → FAIL (content signal is the problem) | `control_t3/stage3_s6/gate_s6_external_diversity.py` |
| `outputs/fig_s6_external_signal.{png,pdf}` | Fig S6: primary vs random-rotation control, coverage + retention | `control_t3/figures/make_s6_fig.py` |
| `control_t3/stage2_steam/common_steam.py` | Steam harness (item-kNN + SASRec backbones, NaN-safe forward, shared sweep) | — |
| `control_t3/outputs/sd_attribute_lookups.npz`, `_meta.json` | Steam per-item genres/log-price/pop-tier + declared panel/floors | `control_t3/stage2_steam/sd0_attribute_inventory.py` |
| `control_t3/outputs/{x1_itemknn_S_m4a,sd_itemknn_S,s6_content_tfidf}.npz` `[gitignored]` | Regenerable caches (item-kNN similarity; genres-TFIDF content matrix) | respective scripts |
| `control_t3/outputs/steam_sasrec_{best_state,resume_ckpt}.pt` `[gitignored]`, `steam_sasrec_train_meta.json` | Steam SASRec (M4A-class config) checkpoint + meta | `control_t3/stage2_steam/sd1_train_sasrec.py` |

## CONTROL-T4 (ADDENDUM-2) — measured serving cost + post-freeze sensitivity program (2026-07-29)

Decision log: `control_t4/outputs/DECISION8.md`. Per-stage report: `control_t4/outputs/ADDENDUM2_REPORT.md`.
All post-`phase2-freeze`/post-`addendum1-freeze`; frozen gates untouched. Execution order B, then C, then A.

| Path | Content | Producer |
|---|---|---|
| `control_t4/outputs/DECISION8.md` | CONTROL-T4 decision log (D1/D2 + every stage pre-registration/verdict) | (this program) |
| `control_t4/outputs/ADDENDUM2_REPORT.md` | Per-stage verdict / decisive number / thesis modification+direction | written from JSONs + DECISION8 |
| `control_t4/outputs/{t2,s2c,s3,s5}_rederive_diffs.npz`, `*_rederive_fidelity.json` | Stage B re-derived per-example matched-point diff arrays, all 4 fidelity anchors bit-identical | `control_t4/stageB_userlevel/rederive_{t2,s2c,s3,s5}.py` |
| `control_t4/outputs/userlevel_reanalysis_results.json` | Stage B user-level block bootstrap: B-P1/B-P3 HOLD, B-P2 does not (S2c MORE robust than expected), B-P4 sanity holds (widths 1.17x-2.21x pooled) | `control_t4/stageB_userlevel/bootstrap_userlevel.py` |
| `control_t4/figures/fig_userlevel_widths.{png,pdf}` | Fig: pooled vs user-level CI width per gate/matched point | `control_t4/figures/make_userlevel_widths_fig.py` |
| `control_t4/outputs/stageC_{m4a_t2,amazon_s2c,steam_sd2c}_sweep.json` | Stage C per-dataset gain/tol/cap sweeps, all fidelity anchors bit-identical | `control_t4/stageC_sensitivity/sweep_{m4a_t2,amazon_s2c,steam_sd2c}.py` |
| `control_t4/outputs/composer_sensitivity_results.json` | Stage C aggregate: C-P1/C-P2/C-P3 all HOLD; Amazon gain-sensitivity is asymmetric (K=0.05 improves to 3/3, K=0.15 fails to 1/3) | `control_t4/stageC_sensitivity/aggregate_stageC.py` |
| `control_t4/figures/fig_composer_sensitivity.{png,pdf}` | Fig: margins vs swept gain (M4A/Amazon) + tol/cap spot-check (all 3 datasets) | `control_t4/figures/make_composer_sensitivity_fig.py` |
| `control_t4/outputs/stageA_{m4a,amazon,steam}_serving.json` | Stage A per-dataset batch=1 COLD/WARM timing, Arm E branch E-MEASURED, Bar SC2 PASS (all 3), Bar SC1 FAIL (80.00%) | `control_t4/stageA_serving_cost/harness_{m4a,amazon,steam}.py` |
| `control_t4/outputs/serving_cost_results.json` | Stage A aggregate: P1/P2/P3/P4 FAIL (coherent overhead-dominance mechanism at batch=1), P5 HOLDS | `control_t4/stageA_serving_cost/aggregate_stageA.py` |
| `control_t4/figures/fig_serving_cost.{png,pdf}` | Fig: median latency by arm/dataset/cache condition (log scale) | `control_t4/figures/make_serving_cost_fig.py` |
