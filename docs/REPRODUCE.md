# Run order

Run everything from the repository root after preparing the data (`docs/DATA.md`). Training needs a
CUDA GPU; the original runs used 48 GB, and the post-review analyses fit in 16 GB. Each script's
docstring gives its options. Several scripts
check for other GPU processes first and stop if they find any.

| Step | Scripts |
|---|---|
| 1. Genre map, control-token model, dial (Placement A) | `probes/pilotA_steering/build_genre_map.py`, `train_control_sasrec.py`, `gate_a1.py`, `gate_a2.py`, `eval_steering_sweep.py`; then `probes/pilotA_prime/` |
| 2. Independent SASRec and uncapped frontier | `thesis_phase1/w1_baselines/train_plain_sasrec.py`, `gate_w1a.py`, `eval_w1b_frontier.py`, `w1b_adjudication.py` |
| 3. Amazon backbones | `probes/p2_amazon/`, `probes/pilotB_scale/`, `scale_kt2/budget_audit/` |
| 4. Calibrator, composer, diversity on Music4All-Onion | `control_t1/stage0_setup/build_score_cache.py`, then `stage1_baselines/`, `stage2_components/`, `stage2b_redesign/` |
| 5. Amazon replication | `control_t2/s2_amazon/`: `backbone_itemknn.py`, `attribute_inventory.py`, `build_attribute_lookups.py`, then `gate_s2a`, `gate_s2b`, `gate_s2c` |
| 6. Seeds, personalized boost, BERT4Rec | `control_t2/s3_robustness/`, `s4_personalized/`, `s5_backbone/` |
| 7. First addendum | `control_t3/stage0_appendixE/`, `stage1_x1/`, `stage2_steam/`, `stage3_s6/` |
| 8. Second addendum | `control_t4/stageB_userlevel/`, `stageC_sensitivity/`, `stageA_serving_cost/` |
| 9. Post-review analyses | `control_t5_review/` (see its README) |

The first three check values to compare against are the frozen calibration errors: 2.0384pp on
Music4All-Onion, 4.0002pp on Amazon, and 6.6233pp on Steam.
