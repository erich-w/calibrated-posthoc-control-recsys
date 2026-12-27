# PREFLIGHT — STEER-P1 / SCALE-KT

Static review pass per `STEER_SCALE_DUAL_PILOT_HANDOFF.md` §2.1, applied to every script
executed for this dual pilot. Written BEFORE any full (non-dry-run) execution, per the
handoff's mandatory ordering. Updated as new scripts are added (Pilot B section pending).

## Scripts reviewed

- `probes/pilotA_steering/build_genre_map.py` — already executed (CPU, ~600MB transient
  parse of a 109,269x685 TSV, no GPU, no catalog-sized matrix retained; already run, see
  its own console output for actual measured behavior — 56,495/56,495 items matched, 0.02%
  NULL). Retroactively checked against the checklist below; no violations found.
- `probes/pilotA_steering/train_control_sasrec.py` — Stage A1 (train + unconditioned eval)
  and Stage A2 (oracle-conditioned eval), reviewed below, NOT YET RUN beyond `--dry-run`.
- `probes/common_safety.py` — shared watchdog/dry-run helper, reviewed below.

## Checklist

1. **Arrays/tensors scaling with (n_users x n_items), (n_items x n_items), or (catalog x K).**
   - `ControlSASRec.forward` produces `logits` of shape `(batch, n_items+1)` — scales with
     catalog (56,495) x batch (512 train / 1024 eval), NOT with n_users x n_items. This is
     the same shape class the reference `train_sasrec_reference.py` already uses safely.
   - `evaluate()`: per-batch `logits` `(EVAL_BATCH=1024, 56496)` fp32 = ~231MB per batch,
     immediately reduced via `torch.topk(..., kmax=100)` to `(1024,100)` indices, moved to
     CPU only after topk (`topk.cpu()`), and the full logits tensor is explicitly `del`eted
     each iteration. **No full user x item matrix is ever materialized** — worst case memory
     residency is one eval batch's logits at a time (~231MB), never concatenated.
   - Full test set (15,000 examples) topk outputs accumulated in `all_top` list: `(15000,100)`
     int64 = ~12MB total — this is fine to accumulate (it's already reduced to top-100 ids,
     not raw logits); matches the checklist's intent (accumulate only post-reduction results).
2. **Full-softmax evaluation via item-chunks + running top-K merge.** Not needed here: each
   *batch* is already <= EVAL_BATCH=1024 users, and the full catalog (56,495 items) fits in one
   `topk` call per batch (no need to further chunk the item dimension — 1024x56496 fp32 =
   231MB is well within the A6000's 48GB and within RAM if it ever had to spill, which it
   doesn't). Item-chunking would only be needed if n_items were orders of magnitude larger
   (as in Pilot B's Amazon catalog, 207,649 items — same per-batch-topk pattern still holds:
   1024x207650 fp32 = ~850MB per batch, still safe, still never concatenated across batches).
3. **Embedding tables sized to the correct catalog.** `item_emb = Embedding(n_items+1=56496,
   128)` = ~28.9MB fp32. `genre_emb = Embedding(686, 128)` = ~350KB. Both trivial relative to
   VRAM budget; no batch/dim tradeoff needed at this catalog size.
4. **DataLoader discipline.** `train_control_sasrec.py`'s train `DataLoader`: `num_workers=2`
   (<=2, per checklist), `persistent_workers=False` explicit, `pin_memory` only when
   `device=='cuda'`. No caching of the full dataset inside worker processes beyond the
   `TensorDataset` view already held by the main process (workers only index into shared
   tensors, no per-worker copy).
5. **No unbounded Python lists accumulating per-example results.** `evaluate()`'s `all_top`
   list accumulates one `(batch,100)` CPU tensor per batch, concatenated once at the end via
   `torch.cat` — bounded by test-set size (15,000x100 int64, ~12MB), not unbounded. `ndcgs`
   list accumulates `(sum, count)` scalar tuples per batch — negligible. Both are the same
   pattern already used (and implicitly pre-approved) by `train_sasrec_reference.py`.
6. **Sparse-stays-sparse / no `.toarray()` on catalog-sized matrices.** `build_genre_map.py`
   parses the genre TF-IDF file line-by-line (never loads it as one dense matrix); each row's
   685 floats are parsed to a small 1-D array, argmax'd, and discarded — peak memory is one
   row plus the accumulated `(56,495,)` `primary`/`max_val` output arrays (~450KB total), not
   a `(109269, 685)` dense object. No `.toarray()` anywhere in either script (no sparse types
   are even used here — the TF-IDF file is read as dense TSV rows by construction of the
   source file itself, but never held as a full matrix in memory, which is the operative
   safety property).
7. **Explicit dtype policy.** Model params/activations: fp32 (matches the reference SASRec
   exactly — no fp16/bf16 was pre-registered for Pilot A, and mixing precision would be an
   undisclosed architecture change relative to the "unchanged backbone" requirement for Gate
   A1 comparability). Indices (`item_emb`, `genre_emb` lookups, `topk` outputs): int64 (torch's
   native embedding-index / topk-index dtype; not narrowed to int32 since n_items=56,495 and
   n_genre_tokens=686 both fit comfortably and torch's embedding/topk ops expect int64 long
   tensors natively — narrowing would require extra cast overhead for no memory benefit at
   this scale, unlike Amazon's 207,649-item catalog in Pilot B where the same reasoning still
   holds, int64 indices there are ~1.7MB per 100k-row batch, immaterial next to the logits
   tensor itself).

## Dry-run gate (§2.2) — see `outputs/logs/pilotA_dryrun_projection.json` after running

**Methodological correction made during the dry-run itself** (documented for honesty, not
swept under the rug): `legacy_io.loaders.load_split` has no lazy/sampled read path -- it
always deserializes the FULL `train/val/test.pkl` before this script's `--dry-run` code
subsamples down to 1%. A first attempt naively rescaled the *entire* measured peak RSS
(7.94GiB) by `1/subsample_frac`, producing a nonsensical 787%-of-RAM projection and a
BLOCKED verdict -- because most of that 7.94GiB (7.48GiB) is the full-scale pickle-loading
cost that occurs identically whether the run is a dry-run or the real run, and should not be
rescaled at all. Fixed by measuring an explicit checkpoint (`rss_after_full_data_load_bytes`)
right after `load_split` returns and before any subsampling, and passing it to
`project_dry_run` as `fixed_overhead_bytes` -- only the increment above that checkpoint
(tensor construction + DataLoader/training-loop working set, which genuinely does scale with
the number of training rows actually used) is rescaled. Corrected projection: fixed
7.48GiB + variable 0.47GiB/0.01 = 54.27GiB total, 53.8% of 93.97GiB system RAM -- consistent
with the known exact numbers (full train tensor = 2,955,000 x 50 x 8B int64 = 1.13GiB matches
the ~100x-rescaled variable component). **Launch OK**, both RAM (53.8% <= 60%) and VRAM
(2.2% <= 80%) projections clear the §2.2 bar. Full projection JSON:
`outputs/logs/pilotA_dryrun_projection.json`.

`train_control_sasrec.py --dry-run` subsamples train/val/test to <=1% (`--dry-run-frac`,
default 0.01), runs exactly 1 epoch (`max_epochs=1` when `dry_run`), logs peak RSS
(`psutil`) and peak VRAM (`torch.cuda.max_memory_allocated()`), and writes a linear
extrapolation to full scale via `probes/common_safety.project_dry_run`. Per the helper's
docstring, VRAM is NOT rescaled by subsample_frac (it is dominated by batch size and
catalog size, both fixed between dry-run and full-run, not dataset row count) — only RSS is
rescaled linearly. Full run may launch only if the projection's `launch_ok` is `True`
(projected RSS <= 60% of system RAM AND projected VRAM <= 80% of the A6000's 48GB).

## Runtime watchdog (§2.3)

`probes.common_safety.Watchdog` polls `psutil` RSS every 30s during the real (non-dry-run)
training loop only (started/stopped around the `try/finally` covering the epoch loop),
logs JSONL to `outputs/logs/pilotA_watchdog.jsonl`, and calls `os._exit(137)` immediately if
RSS exceeds 75% of total system RAM. Belt-and-suspenders per §2.3's second clause: the full
(non-dry-run) launch is wrapped in a hard OS-level cap via `systemd-run --scope -p
MemoryMax=80%` (verified available: systemd 255), confirmed at
`outputs/logs/pilotA_systemd_scope.log`, so even a watchdog thread failure (e.g. GIL
starvation under heavy compute) cannot let RSS grow unbounded and take down the machine.
`MemoryMax=80%` (of 93.97GiB = ~75GiB) is set intentionally above the watchdog's 75% soft
threshold so the watchdog is expected to fire first in the ordinary case; the OS cgroup cap
is the last-resort backstop, not the primary control.

## Pilot B — `probes/pilotB_scale/train_gbce_sasrec.py` (Stage B1)

Checklist applied:

1. **Catalog-scaling arrays.** Training loop deliberately avoids computing full
   `(batch, n_items=207649)` logits at all (unlike the CE reference) -- only
   `(batch, 1+256)` positive+sampled-negative dot products are ever formed during
   training (`pos_logits` shape `(B,)`, `neg_logits` shape `(B,256)`). This is
   strictly safer than the reference script's training loop, which already safely
   handles its larger `(batch, n_items)` logits per the reasoning ported from
   `train_sasrec_reference.py` (unchanged `evaluate()`, reused verbatim, already
   reviewed/approved as safe when P2-AMZ ran it).
2. **Full-softmax eval.** `evaluate()` is imported unchanged from
   `train_sasrec_reference.py` -- same per-batch (`EVAL_BATCH=1024`) topk-then-discard
   pattern, at Amazon's larger catalog: `1024 x 207650` fp32 logits per batch =
   ~850MB, well within the A6000's 48GB, never concatenated across batches (only
   post-topk `(1024,100)` indices are).
3. **Embedding tables.** `item_emb = Embedding(207650, 128)` = ~106MB fp32 --
   already verified safe by the P2-AMZ reference run (identical architecture).
4. **DataLoader.** Same discipline as Pilot A: `num_workers=2`,
   `persistent_workers=False`, `pin_memory` gated on CUDA availability.
5. **No unbounded per-example lists.** Identical to the (already-safe) reference
   script's `evaluate()` -- test set here is 729,576 examples x 100 int64 =
   ~584MB accumulated once via a single final `torch.cat`, bounded by test-set
   size, not by any runaway per-step append.
6. **Sparse/dense.** No TF-IDF/sparse objects in this script at all (pure
   embedding-table lookups); N/A.
7. **Dtypes.** Model fp32 (matches reference, needed for direct comparability to
   the existing P2-AMZ reference SASRec numbers already in
   `outputs/tableAMZ_content_probe.csv`). `gbce_loss.py`'s positive-logit
   transform intentionally upcasts to float64 internally (`.to(torch.float64)`)
   for numerical stability, matching the public gSASRec repo's own choice
   verbatim (`train_gsasrec.py`: "use float64 to increase numerical stability")
   -- discarded immediately after the transform, not a footprint concern (scalar
   per-example, not catalog-sized). Negative-sample indices: int64 (`torch.randint`
   default), matching PyTorch's native embedding-index dtype; at 207,649 items a
   `(512, 256)` int64 negative-index tensor is ~1MB, immaterial.

**gBCE loss correctness (the specific risk the handoff flags in Stage B1's own
text).** `gbce_loss.py` was transcribed directly from the authors' reference
implementation (`github.com/asash/gSASRec-pytorch/train_gsasrec.py`, fetched
verbatim 2026-07-15 -- not reconstructed from memory of the paper's equations).
`verify_gbce_toy.py` (run before this script) checks: (a) the alpha=1 reduction
(beta=1 for any t when negs_per_pos=n_items-1) holds exactly; (b) beta(t) is
monotonic; (c) t=0 -> beta=1 (uncalibrated) and t=1 -> beta=alpha (fully
calibrated), matching the paper's qualitative description of both endpoints;
(d) at beta=1, `gbce_loss`'s output is numerically identical (<1e-5) to plain
`binary_cross_entropy_with_logits` on the same positive/negative logits --
ALL CHECKS PASSED (see terminal output, reproduced in DECISION3.md's B1 entry
once the real run completes). Real-run config (n_items=207649,
negs_per_pos=256, t=0.75) gives beta=0.2509, alpha=0.001233 -- printed and
logged for a human sanity-check against the paper's stated typical ranges.

**Dry-run methodology correction (Pilot B specifically).** A first dry-run
attempt subsampled train/val/test uniformly to 1% and linearly rescaled the
ENTIRE post-data-load RSS delta by 1/0.01, producing a projected 72.6%-of-RAM
(BLOCKED). This was unsound for the same reason flagged in Pilot A's section
above but worse here: Amazon's val/test (729,576 rows each) are NOT small
relative to a 1%-subsampled train (44,357 rows), so a noisy ~0.6GB delta
(dominated by CUDA context/DataLoader-worker startup, not by row count) got
rescaled 100x into a fictitious ~60GB. Fixed by redesigning the dry run
itself: subsample ONLY the train split (the part whose tensor/DataLoader
footprint genuinely scales with row count); keep val/test at their real full
size (729,576 each) so the eval code path -- already the dominant per-epoch
cost -- is exercised exactly as production would run it, with zero
extrapolation needed for that part. The one remaining genuinely-variable
quantity (train seq/tgt tensor bytes) is computed by an EXACT formula
(`n_rows * (MAX_LEN*8 + 8)` bytes, both dry-run and full-run values known
deterministically, not measured/extrapolated) via the new
`probes.common_safety.project_dry_run_exact` helper, with the untouched
remainder of measured peak RSS (data loading, CUDA/DataLoader fixed
overhead) carried through unchanged, plus a 15% safety margin on the total.
Corrected projection: 17.4% of RAM, 4.4% of VRAM -- **launch OK**. Full JSON:
`outputs/logs/pilotB_dryrun_projection.json`.

## Pilot B — `probes/pilotB_scale/train_logq_sasrec.py` (Stage B2, added 2026-07-16
after Gate B1 FAIL confirmed the direction still alive)

Checklist applied (delta from Stage B1's already-reviewed script, since architecture and
most of the training loop are unchanged):

1. **Catalog-scaling arrays.** Same as B1: only `(B, 1+256)` logits ever formed during
   training, never `(B, n_items)`. New element: `q_dist`/`log_q` are `(n_items+1,)` = 1D
   vectors (~1.6MB at float64, ~830KB at float32) -- catalog-sized but only 1D, not
   catalog x batch; negligible.
2. **Negative sampling via `torch.multinomial`.** Samples `B*256` indices from a
   `(n_items+1,)`-length categorical distribution per training step -- no intermediate
   `(B, n_items)` object is created by this call (torch's multinomial implementation does
   not materialize a batch x catalog matrix for 1D probability inputs shared across the
   batch). `q_dist_f32` requires `n_items+1=207,650 < 2^24`, so no category-count ceiling
   issue.
3. **Full-softmax eval, embeddings, DataLoader, dtypes.** Unchanged from B1's review above
   (same imported `evaluate()`, same `SASRec` class, same `num_workers=2` discipline).
   `log_q` computed once in float64 from training-target counts then cast to float32 for
   use in the loss (matches the numerical-care pattern already used for gBCE's positive-
   logit transform, though logQ's arithmetic is far less numerically delicate than gBCE's).

**logQ correction correctness.** Formula (`s_c = s - log(p_j)`) verified via WebSearch
against the description of Yi et al. 2019 ("Sampling-Bias-Corrected Neural Modeling for
Large Corpus Item Recommendations", RecSys 2019) -- not reconstructed purely from memory.
Distinguished explicitly from gBCE (Stage B1) in the script's docstring: gBCE corrects a
fixed uniform negative-sampling RATE; logQ corrects a non-uniform (here, training-target-
popularity-proportional, Laplace-smoothed with alpha=1.0) sampling DISTRIBUTION -- the two
are different corrections for different biases, which is why running both in sequence
(per the handoff's own B1-then-B2 structure) is a coherent research design, not redundant.

## GPU etiquette (§2.4)

`check_gpu_idle()` called at the top of `run()`, prints `nvidia-smi --query-compute-apps`
before any GPU work starts. At time of writing (pre-launch check performed interactively):
GPU is idle (only desktop compositor/X11 processes, no foreign compute jobs; 204MiB/49140MiB
used, 0% util).
