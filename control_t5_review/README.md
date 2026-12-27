# Post-review analyses (December 2026)

Follow-up work done after review of the November 2026 draft. **None of it was pre-registered.** The
questions came from the review, no pass/fail bar was fixed in advance, and no gate verdict in the
thesis depends on it. The frozen programs in `control_t1` to `control_t4` were read, not changed.

| Script | Produces | Thesis |
|---|---|---|
| `placementA_multiseed.py --seed {1997,13,42}` | `placementA_seed*_results.json` | Table 10 |
| `phase2_single_attr_eval.py` | `phase2_{m4a,amazon,steam}.json` | Tables 11, 12, 18 |
| `phase3_composer_matched_frontier.py` | `phase3_{m4a,amazon,steam}.json` | Tables 14, 18 |
| `phase1_meta_and_feasibility.py` | `item5_feasibility_analysis.json`, `item6_reproducibility_tables.json` | Tables 15, C.2, C.3 |
| `dense_global_table_m4a.py` | `dense_global_table_m4a.json` | Section 4.2.1, L33 |
| `two_sided_direction_rule.py` | `two_sided_direction_rule.json` | Section 4.3.6 |
| `diversity_profile_overlap.py` | `diversity_profile_overlap.json` | Section 4.4.5 |
| `summarize_phase1_2.py`, `summarize_phase3.py` | Printed summaries of the files above | |

## Reading the results

- Before any new number was used, each run reproduced the frozen calibration errors to four decimal
  places (2.0384, 4.0002, 6.6233pp).
- `phase2_*.json` compares the calibrator with exact quota allocation and Steck-style greedy
  re-ranking. On Amazon the two arms differ by 3 to 4pp in achieved satisfaction, so that contrast
  is not matched. The avoidance panels have no intervals, and at the 5% target quota rounds to zero
  slots.
- `phase3_*.json` holds four matching protocols on two satisfaction axes. `protocol_B1_*` places
  the baseline at the composer's achieved satisfaction. On the worst-attribute axis for
  Music4All-Onion the baseline cannot reach the composer on some requests, so only the
  `protocol_B2` subset is matched there.
- The composer re-evaluation on Music4All-Onion uses the seed 1997 backbone only.
- `dense_global_table_m4a.py` gives the global table a 200-point grid on Music4All-Onion. It runs on
  CPU and reproduces the frozen 11-point and calibrator errors to within 0.02pp on all four
  backbones before reporting the dense figure.
- `two_sided_direction_rule.py` needs only `phase2_*.json`. The rule was written after the Steam gate
  had failed and reads the unsteered share on test users, so it is an analysis and not a pass.
- `gate_A2_gain_pp` is measured against the same model's unconditioned pass. The frozen gate A2
  measured it against plain SASRec, which is why seed 1997 reads 21.14pp here and 20.93pp there.
