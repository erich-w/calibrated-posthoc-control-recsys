# Thesis tables and figures, mapped to files

Numbering follows the December 2026 draft. Tables 1, 4, 8 and 9 are descriptive.

## Tables

| Table | Section | Result file | Script |
|---|---|---|---|
| 2 Preliminary negatives | 2.7 | `outputs/probe2_results.json`, `outputs/probeD2_results.json`, `outputs/resultsX_amazon.json`, `outputs/pilotB_gateB{1,2}_results.json`, `scale_kt2/outputs/amazon_beauty_4xbudget_train_meta.json` | `probes/`, `scale_kt2/budget_audit/`. Rows 1 and 2 come from the preliminary affect project |
| 3 Dataset statistics | 3.2 | `control_t3/outputs/sd0_preprocess_results.json`, `outputs/table0_dataset_slate.csv` | `probes/p0_datasets/`, `control_t3/stage2_steam/sd0_preprocess.py` |
| 5 Music4All-Onion references | 3.3 | `outputs/w1a_gateW1a_results.json`; reference rows from the preliminary project | `thesis_phase1/w1_baselines/gate_w1a.py` |
| 6 Amazon backbone selection | 3.3 | `control_t2/outputs/s2_backbone_itemknn_results.json` | `control_t2/s2_amazon/backbone_itemknn.py` |
| 7 Steam backbone selection | 3.3 | `control_t3/outputs/sd1_backbone_selection_results.json` | `control_t3/stage2_steam/sd1_backbone_select.py` |
| 10 Placement A, three seeds | 4.1.3 | `control_t5_review/outputs/placementA_seed{1997,13,42}_results.json` | `control_t5_review/placementA_multiseed.py` |
| 11, 12 Per-user error, quota, Steck | 4.2.1 | `control_t5_review/outputs/phase2_{m4a,amazon,steam}.json` | `control_t5_review/phase2_single_attr_eval.py` |
| 13 Frozen matching mismatch | 4.2.3 | `control_t1/outputs/t2_composer_frontier_results.json` | `control_t1/stage2b_redesign/t2_composer_frontier.py` |
| 14 Equal-satisfaction composer | 4.2.3 | `control_t5_review/outputs/phase3_{m4a,amazon,steam}.json` | `control_t5_review/phase3_composer_matched_frontier.py` |
| 15 Feasibility audit | 4.2.3 | `control_t5_review/outputs/item5_feasibility_analysis.json` | `control_t5_review/phase1_meta_and_feasibility.py` |
| 16 Diversity attempts | 4.4.6 | `control_t1/outputs/gate_c2c_results.json`, `control_t1/outputs/gate_c2cprime_results.json`, `control_t2/outputs/gate_s4_results.json`, `control_t3/outputs/s6_external_diversity.json` | the scripts named in `outputs/RESULTS_INDEX.md` |
| 17 Serving latency | 4.5 | `control_t4/outputs/serving_cost_results.json` | `control_t4/stageA_serving_cost/` |
| 18 Offline and online time | 4.5 | `control_t5_review/outputs/phase{2,3}_*.json` (`offline_timing`, `online_timing`) | `control_t5_review/phase2_single_attr_eval.py`, `phase3_composer_matched_frontier.py` |
| 19, A.1 to A.3 Gate verdicts | 4.7, App. A | `gate_*_results.json` files; `DECISION2` to `DECISION8`; `DECISION_SCALEKT2` | see `outputs/RESULTS_INDEX.md` |
| C.2, C.3 Hyperparameters, requests | App. C | `control_t5_review/outputs/item6_reproducibility_tables.json` | `control_t5_review/phase1_meta_and_feasibility.py` |

## Results reported in the text only

| Result | Section | Result file | Script |
|---|---|---|---|
| Global table on an equal grid | 4.2.1 | `control_t5_review/outputs/dense_global_table_m4a.json` | `control_t5_review/dense_global_table_m4a.py` |
| Composer margins per seed | 4.3.4 | `control_t4/outputs/s3_rederive_fidelity.json` | `control_t4/stageB_userlevel/rederive_s3.py` |
| Positive and negative maps together | 4.3.6 | `control_t5_review/outputs/two_sided_direction_rule.json` | `control_t5_review/two_sided_direction_rule.py` |
| Similarity of genre profiles across users | 4.4.5 | `control_t5_review/outputs/diversity_profile_overlap.json` | `control_t5_review/diversity_profile_overlap.py` |

## Figures

| Figure | File | Script |
|---|---|---|
| 1 | `outputs/figD1_stratum_hr5.png` | `probes/d1_popularity_strata/stratify.py` |
| 2 | drawn for the thesis | none |
| 3 | `outputs/fig_steering_sweep.png` | `probes/pilotA_steering/make_fig_steering_sweep.py` |
| 4 | `outputs/fig_dial_curve.png` | `probes/pilotA_prime/make_fig_dial_curve.py` |
| 5 | `outputs/fig_frontier.png` | `probes/pilotA_prime/make_fig_frontier.py` |
| 6 | `outputs/fig_w1b_uncapped_frontier.png` | `control_t3/figures/make_w1b_frontier_fig.py` |
| 7 | `outputs/fig_replay_decomposition.png` | `control_t3/figures/make_replay_fig.py` |
| 8, 10, 11, 12, 15 | `outputs/fig_amazon_calibration.png`, `fig_amazon_frontier.png`, `fig_seed_robustness.png`, `fig_backbone_agnostic.png`, `fig_personalized_boost.png` | `control_t2/figures/make_thesis_figures.py` |
| 9 | `outputs/fig_x1_grid_scaling.png` | `control_t3/figures/make_x1_fig.py` |
| 13, 14 | `outputs/fig_steam_calibration.png`, `outputs/fig_steam_frontier.png` | `control_t3/figures/make_steam_figures.py` |
| 16 | `outputs/fig_s6_external_signal.png` | `control_t3/figures/make_s6_fig.py` |
| 17 | `control_t4/figures/fig_serving_cost.png` | `control_t4/figures/make_serving_cost_fig.py` |
| 18 | `control_t4/figures/fig_userlevel_widths.png` | `control_t4/figures/make_userlevel_widths_fig.py` |
| 19 | `control_t4/figures/fig_composer_sensitivity.png` | `control_t4/figures/make_composer_sensitivity_fig.py` |

Figures 3 to 19 can be redrawn from the committed result files. Figure 1 needs the dataset.
