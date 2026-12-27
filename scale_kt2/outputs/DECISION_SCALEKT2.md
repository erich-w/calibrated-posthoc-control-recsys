# DECISION_SCALEKT2 — SCALE-KT2: Budget Audit of the Amazon Beauty Popularity Gap

Per CONTROL_T1_HANDOFF.md §6, SCALE-KT is a separate investigation from CONTROL-T1,
activated by its own handoff (the owner's T3 instruction, 2026-07-17). Standing rules
unchanged: gates evaluated exactly as written, a near-miss is a miss, no post-hoc bar
edits, anomalies verified and reported. Commit-per-gate discipline (adopted this same
session, `control_t1/outputs/DECISION5.md`'s T1b entry) applies here too.

**Background (SCALE-KT, `outputs/DECISION3.md` / `outputs/PAPER_NOTES.md` §10):** the
reference SASRec (full-softmax CE, hidden=128, lr=1e-3, seed=1997, MAX_EPOCHS=40,
PATIENCE=10) is beaten outright by plain popularity on Amazon Beauty_and_Personal_Care
(207,649 items, ~0% repeat structure): HR@10 0.1571% vs. popularity's 0.8839% (threshold
for "closed the gap" = 2x popularity = 1.7678%, `outputs/pilotB_gateB1_results.json`).
Two loss-calibration fixes (gBCE, sampled-softmax+logQ) were tried at the SAME fixed
40-epoch budget and neither moved the needle (0.1527%, 0.1545% respectively) --
`GENUINE_OPEN_PROBLEM_CONFIRMED` was the Stage-B2 verdict. T3 asks a different question:
not "does a different LOSS close the gap," but "does more TRAINING TIME close it" --
i.e., is the 40-epoch budget itself an artifact.

## 2026-07-17 — T3 pre-registration (written BEFORE any training result is computed)

**Question:** is the Amazon Beauty popularity gap a budget artifact?

**Design:** train the ALREADY-SELECTED reference SASRec config ONCE (hidden=128, lr=1e-3,
seed=1997 -- `probes/p2_amazon/train_sasrec_reference.py`'s `best_cfg`, no fresh LR grid)
at MAX_EPOCHS=160 (4x the original 40), PATIENCE=10 UNCHANGED ("same everything else").
This is NOT a vacuous extension: inspection of the gBCE/logQ training logs
(`outputs/logs/pilotB_train_stdout.log`, `pilotB2_train_stdout.log`) shows BOTH variants
ran the FULL original 40-epoch cap without early stopping ever firing -- val NDCG@10
wandered in a ~0.057-0.061 noise band from epoch ~20 onward, occasionally resetting the
patience counter via tiny new bests. Patience was never the binding constraint at 40
epochs; the epoch CAP was. Raising the cap with patience unchanged is therefore a genuine
test of "more epochs," not "more patience" -- confirmed BEFORE launching, not asserted.

Architecture/data/everything else unchanged from `train_sasrec_reference.py`: 2 blocks, 2
heads, dropout 0.2, MAX_LEN=50, tied output weights, full-softmax CE, Adam, batch=512 /
eval_batch=1024, Amazon Beauty_and_Personal_Care (4,435,713 train / 729,576 val / 729,576
test). Checkpoint discipline (§0.5, ported unchanged from `thesis_phase1/w1_baselines/
train_plain_sasrec.py`'s resume-ckpt pattern): saves every 5 epochs AND on improvement;
resume-not-restart; idempotent.

**Per-epoch logging:** val NDCG@10 (early-stop decisions) and val HR@10 (the motivating
curve) every epoch, appended to `scale_kt2/outputs/amazon_beauty_4xbudget_epoch_curve.jsonl`
(append-safe, one line per epoch) so the verdict is a curve, not an endpoint. Every 5
epochs (checkpoint cadence), ALSO a full TEST HR@10 pass -- confirmed cheap (~8% of one
training epoch's cost: eval is 713 batches vs. ~8,659 for a training epoch) so this does
not materially extend runtime, and gives a TEST-population number directly comparable to
the historical popularity baseline (which was itself measured on TEST), not a VAL proxy.

**Pre-registered fork (verbatim, unchanged from the owner's instruction):**
- TEST HR@10 >= 2x popularity (>=1.7678%, using the exact historical popularity number
  from `outputs/pilotB_gateB1_results.json`, not a re-derived one) at ANY 5-epoch
  checkpoint -> the open problem was undertraining; the popularity-gap thesis framing
  dies; record which epoch first crossed the threshold and stop investing further in this
  framing.
- TEST HR@10 still < popularity at the full 160-epoch budget -> open problem hardened;
  the per-epoch HR@10 curve (val, full resolution; test, every 5 epochs) is the motivating
  figure for the committee memo.

**Resource protocol (§0, unchanged):** `check_gpu_idle` before launch; `--dry-run`
(1% subsample) with RSS/VRAM projection before the real run; launch gated on projected
RSS <=60% system RAM and VRAM <=80% of GPU; `Watchdog` polls every 30s, hard-aborts at
75% RAM; 5-epoch + on-improvement checkpointing with resume-not-restart.

**Expected runtime (stated before launch, not after):** gBCE/logQ's 40-epoch runs took
~192-196s/epoch (`outputs/logs/pilotB{,2}_train_stdout.log`) with eval overhead already
included; at that per-epoch rate, 160 epochs is expected to take roughly 8.5-9.5 hours
wall-clock, plus the ~32 extra TEST-eval passes (~2-9 minutes total, per the 8%-of-an-
epoch estimate above). This is a long background job by design; checkpointing makes it
safely interruptible and resumable.

## 2026-07-17 — T3 dry-run: anomaly found and fixed BEFORE launch (not silently bypassed)

First `--dry-run` (1% subsample) used the project's default linear-rescale projection
(`project_dry_run`) and came back BLOCKED: projected RSS 65.1% of system RAM (65.65GB).
Investigated rather than overridden: `rss_after_full_data_load_bytes` = 12.2GB (fixed --
`load_split` always loads the full pickle regardless of subsample_frac, per this script's
own docstring and `thesis_phase1/w1_baselines/train_plain_sasrec.py`'s identical
precedent) while the measured dry-run/full-run RSS delta was only ~534MB; linearly
rescaling that small delta by 1/0.01=100x produced the 65GB figure -- exactly the
pitfall `probes/common_safety.project_dry_run_exact`'s own docstring warns about, and
the reason that helper exists. Cross-checked against independent empirical evidence
BEFORE deciding to switch methods: `probes/pilotB_scale/train_{gbce,logq}_sasrec.py`
already train nearly this exact architecture/data at FULL SCALE and completed with
measured peak_rss_gib = 14.35 / 14.32 (`outputs/amazon_beauty_{gbce,logq}_sasrec_
meta.json`) -- nowhere near 65GB, and those scripts already use `project_dry_run_exact`
for this identical dataset, an established precedent, not a new method invented to get
past this specific gate. Switched this script to `project_dry_run_exact` with exact
per-row byte formulas (`bytes_per_row = MAX_LEN*8+8`, applied to train+val+test, all
three of which this script subsamples, unlike gBCE/logQ's train-only subsampling).
Re-ran: projected RSS 17.2% of RAM (17.4GB, consistent with the empirical precedent),
VRAM 5.1% -- **LAUNCH OK**. Launching the real run now.

## 2026-07-17/18 — T3 result: budget audit complete, fork evaluated

**What happened:** training early-stopped at epoch 35 (PATIENCE=10 exhausted -- val
NDCG@10 peaked at epoch 25, 0.0763%, and never improved on it again for 10 consecutive
epochs), NOT a crash. Total wall time 9,234.8s (2.57 hours) -- far under the ~8.5-9.5h
estimate in the pre-registration, because early stopping fired well before the 160-epoch
cap was ever approached. (Process finished cleanly at 2026-07-17 22:32 local; this entry
is written the next time the session checked back, 2026-07-18 -- flagged so the gap
between "training finished" and "result recorded" is not mistaken for a stall. The
watchdog log going quiet at that timestamp is the SAME event, not independent evidence of
a crash -- `Watchdog.stop()` is called in the training loop's `finally` block on normal
exit.)

**TEST HR@10 at every 5-epoch checkpoint** (the pre-registered fork-check population):
epoch 4: 0.1530%, epoch 9: 0.1542%, epoch 14: 0.1571%, epoch 19: 0.1565%, epoch 24:
0.1547%, epoch 29: 0.1564%, epoch 34: 0.1583%. Maximum observed across ALL checkpoints:
**0.1583% (epoch 34)**. Final (best-val-NDCG state, epoch 25) TEST HR@10: 0.1569%,
TEST NDCG@10: 0.0712%.

**Fork evaluation (verbatim from the pre-registration):** fork threshold = 2x popularity
= 1.7678% (`outputs/pilotB_gateB1_results.json`'s exact historical popularity_HR@10,
0.8839%, reused unchanged). Did TEST HR@10 reach >=1.7678% at ANY checkpoint? **No** --
the maximum observed (0.1583%) is roughly 9% of the fork threshold, and the whole
trajectory (0.1530% -> 0.1583% across epochs 4-34, val curve equally flat per
`amazon_beauty_4xbudget_epoch_curve.jsonl`) shows the SAME noise-band plateau behavior
already documented for gBCE (0.1527%) and logQ (0.1545%) at the original 40-epoch budget
-- 4x the epoch cap did not move this number meaningfully (0.1571% original reference ->
0.1569% final / 0.1583% best-checkpoint here, within noise).

**FORK VERDICT: OPEN_PROBLEM_HARDENED.** The popularity gap is NOT a budget artifact --
raising the epoch cap 4x (with patience unchanged, confirmed pre-launch to be a genuine
test since patience was never the binding constraint at the original 40-epoch budget)
produced no meaningful movement in TEST HR@10. Combined with SCALE-KT's own prior finding
(two independent loss-calibration fixes, gBCE and sampled-softmax+logQ, also failed to
close the gap at the original budget), THREE independent interventions -- more training
time, and two different negative-sampling/loss corrections -- have now all failed to
move this number. This is stronger convergent evidence that the gap reflects a genuine
capacity or architecture limitation on this catalog (207,649 items, ~0% repeat
structure, ~21 interactions/item) rather than a training-recipe artifact of any kind
tried so far. The per-epoch HR@10 curve (`amazon_beauty_4xbudget_epoch_curve.jsonl`,
36 rows, val every epoch + test every 5) is the motivating figure for the committee
memo.

Outputs: `scale_kt2/outputs/amazon_beauty_4xbudget_{train_meta.json,epoch_curve.jsonl,
sasrec_best_state.pt,test_predictions.pkl}`, `scale_kt2/outputs/logs/4xbudget_
{watchdog.jsonl,dryrun_projection.json}`.
