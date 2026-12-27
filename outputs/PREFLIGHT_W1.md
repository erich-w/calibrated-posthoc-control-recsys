# PREFLIGHT — W1 (STEER-T1 Thesis Phase 1)

Static review pass per `STEER_T1_THESIS_PHASE1_HANDOFF.md` §0.1, applied before the first
execution of any W1 script. Written before any full (non-dry-run) execution, per the
handoff's mandatory ordering. Per the launch instruction (§9), this covers **W1a only**;
W1b's (full-catalog λ re-ranker) preflight section will be appended before W1b's first
execution, which does not happen until the owner confirms after reviewing this document and
the Gate W1a number.

## Script reviewed: `thesis_phase1/w1_baselines/train_plain_sasrec.py`

Architecture and safety scaffolding are ported unchanged from two already-reviewed, already-
run scripts (`probes/p2_amazon/train_sasrec_reference.py`'s `SASRec` class;
`probes/pilotA_steering/train_control_sasrec.py`'s training/eval loop and
`probes/common_safety.py` usage) — this review focuses on what is new (no conditioning code
path at all; checkpoint/resume discipline per handoff §0.5) and re-confirms the inherited
safety properties still hold for this instantiation.

### Checklist (§0.1)

1. **Tensors scaling with catalog or test-set size.** `SASRec.forward` produces `logits`
   shape `(batch, n_items+1=56,496)` — scales with catalog x batch (512 train / 1024 eval),
   never with n_users x n_items. `evaluate()`: one eval batch's logits at a time
   (`1024 x 56,496` fp32 ≈ 231MB), reduced via `torch.topk(kmax=100)` immediately, `del`eted
   every iteration — no full user×item matrix is ever materialized. Full test set (15,000
   examples) top-100 predictions accumulated once via `torch.cat` at the end: `15,000 x 100`
   int64 ≈ 12MB — bounded, post-reduction, fine to hold in full.
2. **Chunked top-K scoring pattern confirmed.** Per-batch logits → `torch.topk` on GPU →
   indices moved to CPU (`topk.cpu()`) → logits tensor explicitly discarded (`del logits`)
   each iteration. No item-dimension chunking is needed at this catalog size (56,495 items;
   `1024 x 56,496` fp32 = 231MB is trivial against the A6000's 48GB) — same reasoning as
   `outputs/PREFLIGHT.md`'s §2 entry for the identical-shape Pilot-A script.
3. **No full user×item matrix anywhere.** Confirmed by (1)/(2) above; no such object is
   constructed at any point in training or eval.
4. **Sparse objects.** N/A — no TF-IDF/one-hot/sparse objects in this script (pure embedding-
   table lookups and dense transformer activations only).
5. **Dtype policy.** Model parameters/activations: fp32 throughout (matches the reference
   `SASRec` exactly; this is a reproduction of an already-selected config for Gate W1a
   comparability against 34.37 — introducing bf16 here would be an undisclosed architecture
   change and is explicitly not needed: peak VRAM measured on the byte-identical Pilot-A
   architecture was ~1GB against a 48GB budget). Indices (item-embedding lookups, `topk`
   outputs, saved predictions): int64, matching `legacy_io.eval_metrics`'s expected dtype
   for `ranks_from_pkl_predictions` and matching every prior prediction pkl in this repo
   (`outputs/pilotA_*_predictions.pkl`) — narrowing to int32 would save ~6MB on the final
   15,000x100 prediction dump, immaterial next to the 60%-of-RAM budget, and risks a dtype
   mismatch against the existing eval harness; not done.
6. **DataLoader.** `num_workers=2` (≤2 per §0.1), `persistent_workers=False` explicit,
   `pin_memory` gated on CUDA availability. Workers only index into the shared `TensorDataset`
   view held by the main process; no per-worker dataset copy.
7. **Checkpoint discipline (new requirement, handoff §0.5).** `save_resume_state()` writes
   `{epoch, model_state, optimizer_state, best_ndcg, best_state, bad}` to
   `outputs/w1a_plain_sasrec_resume_ckpt.pt` every 5 epochs (`CKPT_EVERY=5`) AND on every
   val-NDCG@10 improvement. On (re-)invocation, `run()` first checks whether the final
   outputs (`outputs/w1a_plain_sasrec_test_predictions.pkl` +
   `outputs/w1a_plain_sasrec_train_meta.json`) already exist and, if so, exits immediately
   without touching the GPU (idempotent no-op). Otherwise it loads the resume checkpoint (if
   present) and continues training from `epoch+1` with the optimizer state intact, rather
   than restarting from epoch 0 — an aborted run (watchdog trip, crash, manual interrupt)
   loses at most `CKPT_EVERY-1=4` epochs of work, not the whole run. A checkpoint recorded
   `done=True` but with missing final-output files (e.g. process died between "mark done" and
   "write pkl") re-runs only the final eval+save step, not training.
8. **No unbounded per-example Python lists.** `evaluate()`'s `all_top` accumulates one
   `(batch,100)` CPU tensor per batch, concatenated once at the end — bounded by test-set
   size (15,000), same pattern as the already-approved reference scripts.

### Disk budget (§0.4)

Outputs written by this script: one `SASRec` state dict (~29MB, `item_emb`
`56,496x128` fp32 dominates) saved twice (`w1a_plain_sasrec_best_state.pt` +
duplicated inside `w1a_plain_sasrec_resume_ckpt.pt`, the latter also carrying one Adam
optimizer state ≈ 2x model size ≈ 58MB) plus one top-100 prediction pkl (~12MB) — total
under 150MB. Trivial against 363GB free disk; no chunked-cache disk-budget check is needed
for W1a (that requirement is a W1b concern — the full-catalog λ re-ranker's top-K cache —
and will be addressed in W1b's own preflight section before W1b runs).

### Dry-run gate (§0.2) — result

`train_plain_sasrec.py --dry-run` (1% subsample: train=29,550, val=150, test=150; 1 epoch)
measured peak RSS 7.35GiB, peak VRAM 1,061MiB. `probes.common_safety.project_dry_run` linear
extrapolation (fixed overhead not separated out for this projection — the more conservative,
fully-linear-rescale mode, consistent with the module's documented default): projected RSS
54.3GiB (54.3% of 93.97GiB system RAM), projected VRAM 1,112MiB (2.2% of the A6000's 48GB).
**Launch OK** — RSS 54.3% ≤ 60% threshold, VRAM 2.2% ≤ 80% threshold. Full projection JSON:
`outputs/logs/w1a_dryrun_projection.json`. Consistent with the byte-identical-architecture
Pilot-A run's actual full-scale measurement (8.76GiB peak RSS, 9.3% of RAM) — this
projection is conservative (not an underestimate), as expected since it does not subtract
the fixed pickle-load overhead the way Pilot-A's corrected projection did.

### Runtime watchdog (§0.3)

`probes.common_safety.Watchdog` (imported unchanged) polls RSS every 30s during the real
training loop only, logs JSONL to `outputs/logs/w1a_watchdog.jsonl`, hard-aborts
(`os._exit(137)`) if RSS exceeds 75% of system RAM. Given the identical-architecture Pilot-A
run measured only 8.76GiB peak RSS out of 93.97GiB total (9.3%), no OS-level `systemd-run`
cap is expected to be load-bearing here, but will still be applied for the full launch as a
backstop, consistent with prior scripts in this repo.

### GPU etiquette (§0.6)

`check_gpu_idle()` called at the top of `run()`. Interactive pre-check at time of writing:
GPU idle (228MiB/49,140MiB used, 0% util; only Xorg/gnome-shell/hw-monitor/gnome-system-
monitor desktop processes present, no foreign compute jobs).

## Script reviewed: `thesis_phase1/w1_baselines/eval_w1b_frontier.py` (Gate W1b, added
after Gate W1a PASS confirmed the backbone reproduces 34.37 to +0.0033pp)

Inference-only (no training): loads W1a's plain-SASRec checkpoint
(`outputs/w1a_plain_sasrec_best_state.pt`) and the existing pilot control-SASRec checkpoint
(`outputs/pilotA_control_sasrec_state.pt`, unchanged from STEER-P1/P1-PRIME — only model
with a genre-conditioning pathway; W1a has none by design, so it cannot supply the
α-frontier's `logits_cond(g)` term).

**Methodology note (logged per the honesty rules, not hidden):** "the pilot's α-frontier
recomputed against W1a's independent backbone" is implemented as: (a) the λ-reranker's
`score_plainSASRec(i)` term is now literally W1a's freshly-trained independent logits (no
longer the control-model's own NULL pass used as a proxy in STEER-P1-PRIME, closing pilot
caveat (b) exactly where the handoff's formula names it); (b) the α-interpolation mechanism
itself (`score(alpha) = (1-alpha)*logits_NULL_control + alpha*logits_cond_control(g)`) is
unchanged and still necessarily uses the control-SASRec checkpoint for both its terms —
splicing W1a's independently-initialized logits into that blend would be scientifically
unsound (different random init / independently learned embedding table means the two
models' logit scales are not directly comparable, so `(1-alpha)*A + alpha*B` across two
different models would not behave as a meaningful interpolation). Instead, the α-frontier is
freshly recomputed in this same run/script (not reused from `pilotAprime_results.json`) on
the identical population and panel so both curves come from one consistent evaluation pass,
and the α=0 endpoint is cross-checked against W1a's true HR@5 as a consistency spot-check
(same spirit as Gate A1's role, reported not just assumed).

**New metric for the PASS-B compensating-dimension check ("reachability-adjusted accuracy at
high constraint"):** defined here as HR@10 restricted to the subset of test examples whose
TRUE target genre differs from the requested panel genre ("off-genre" examples) — at full
constraint (lambda_full), the re-ranker is provably filter-then-rank (see below), which can
*only ever* recommend genre-matching items and therefore has exactly 0 HR@10 on this subset
by construction; the conditioned alpha-model's soft/additive conditioning has no such hard
constraint and may recover a nonzero fraction. This reframes the W3-style "outside top-1000"
reachability idea (moot here since the reranker is no longer top-1000-capped) into the
uncapped setting's actual structural gap: hard filtering vs. soft conditioning.

### Checklist (§0.1)

1. **Tensors scaling with catalog/test-set size.** Per batch (EVAL_BATCH=1024): one
   `(bsz, 56496)` fp32 logits tensor from the control model's NULL pass, one from each of the
   10 genre-conditioned passes, and one from W1a's plain pass — each immediately reduced via
   `torch.topk` (KCAND=1000 for the alpha side's union-of-top-K blend, exactly the
   already-validated STEER-P1-PRIME mechanism; K=10 separately for W1a's match/non-match
   groups, see next point) and discarded (`del`) before the next genre/batch. No full
   catalog matrix is ever concatenated across batches or genres.
2. **Full-catalog (uncapped) top-K re-ranking without materializing (test x catalog).**
   Proven-sufficient reduction (stated and used, not just asserted): because
   `score'(i) = score(i) + lambda*1[match(i)]` shifts every genre-matching item by the SAME
   `lambda`, the relative order *within* the matching group and *within* the non-matching
   group is identical for every lambda >= 0 — therefore the final top-10 for ANY lambda can
   only ever be composed of items drawn from {top-10 matching items by raw score} union
   {top-10 non-matching items by raw score}, a <=20-item candidate set computed ONCE per
   (example, genre) via two `torch.topk(k=10)` calls on a genre-mask-adjusted view of the
   same per-batch logits tensor already in memory (no second forward pass, no
   catalog-sized object retained). This is what makes the re-ranker genuinely uncapped (no
   top-1000 recall ceiling, unlike the pilot's baseline) while remaining memory-safe —
   equivalent in spirit to the already-reviewed union-of-top-K blending trick used for the
   alpha side, applied to a match/non-match partition instead of a null/cond blend.
   Catalog-level genre counts for all 10 panel genres verified >=548 items (min: synthpop)
   before relying on this, i.e. top-10-per-group never degenerates to a phantom/-inf-padded
   set for any panel genre (a defensive `assert` is also present in the script).
3. **No full user×item matrix.** Confirmed by (1)/(2); coverage accumulators are
   `(n_items+1,)` boolean arrays per (genre, grid-point) — `10 genres x 13 lambda values x
   56,496 bools ~= 7.3MB` and `10 x 11 alpha values x 56,496 bools ~= 6.2MB` — bounded,
   independent of test-set size, same pattern as `eval_interp_sweep.py`/`eval_frontier.py`.
4. **DataLoader.** N/A — inference-only, no `DataLoader`; test tensors sliced directly in
   Python, same as every other eval script in this repo.
5. **No unbounded per-example lists.** Running-sum accumulators (`sat_sum`, `hr10_sum`,
   `hr10_offgenre_sum`, `n_offgenre`) keyed by (genre, grid-point), updated in place per
   batch — bounded by `10 genres x (13+11) grid points`, never by test-set size.
6. **Sparse.** N/A, no sparse objects.
7. **Dtype policy.** Unchanged from the already-reviewed alpha-side mechanism: fp32 logits,
   int64 indices (matches `genre_of_item1idx` lookup and `topk` output dtypes, avoids a cast
   for no memory benefit at this catalog size — same reasoning as W1a's own preflight entry).

### Disk budget (§0.4)

Output is a single results JSON (`outputs/w1b_frontier_results.json`) with per-genre,
per-grid-point summary statistics only (no per-example score dumps, no top-K index/value
caches written to disk) — estimated well under 5MB. No chunked cache job in this script, so
the §0.4 cache-size/`df -h` check is not applicable here (unlike a hypothetical cached-logits
version); confirmed via `df -h` regardless per standing practice (363GB free at W1a's
preflight, effectively unchanged by W1a's own <150MB footprint).

### Runtime watchdog / GPU etiquette

Same `check_gpu_idle()` + inference-only workload (no training loop, no `Watchdog` needed —
consistent with `eval_frontier.py`/`eval_interp_sweep.py`, which are also inference-only and
do not wrap themselves in the training-run watchdog). Peak RSS/VRAM expected well under
W1a's own training-time peaks (9.05GiB RSS / 1061MiB VRAM) since no optimizer state or
gradients are held; will be printed and logged in the results JSON regardless for the record.

## Script reviewed: `thesis_phase1/w1_baselines/w1b_adjudication.py` (owner-directed
adjudication of the Gate W1b FAIL, added 2026-07-16, inference-only, NO gate re-scoring)

Same two checkpoints, same catalog, same per-batch-logits-then-topk-then-discard pattern as
`eval_w1b_frontier.py` (already reviewed above), applied to three narrower computations
instead of the full grid sweep: (1) one full-population pass with a PER-EXAMPLE varying
genre mask (`(bsz, n_items+1)` bool tensor built from each row's own true target genre,
same size class as the already-reviewed per-batch logits tensor, discarded every iteration);
(2) pure post-processing of the already-saved `w1b_frontier_results.json` (no GPU); (3) one
narrowly-scoped pass at exactly two (not eleven/fourteen) operating points, this time
retaining per-example hit arrays instead of running sums (`(10 genres, 15,000)` bool arrays
per curve ≈150KB each — a deliberate, bounded exception to the "no unbounded per-example
list" rule's spirit, justified because this task specifically requires per-example pairs for
a bootstrap CI, unlike the gate's own aggregate sweep). Dtype/DataLoader/sparse points
unchanged from the already-reviewed script. No training, no watchdog needed.
