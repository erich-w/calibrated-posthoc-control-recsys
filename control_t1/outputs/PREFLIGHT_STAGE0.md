# PREFLIGHT — CONTROL-T1 Stage 0 (score cache + attribute setup)

**Scaling analysis (static, per §0 of CONTROL_T1_HANDOFF.md / inherited STEER_T1 §0.1):**
- Backbone forward pass: per-batch (batch<=1024, n_items+1=56496) logits tensor, GPU-resident
  transiently only; discarded (`del logits`) immediately after `torch.topk`. No full
  user x item matrix ever materialized (15000 x 56496 floats would be ~3.4GB in fp32,
  ~1.7GB fp16 -- avoided entirely; only top-2000 survives per example).
- Cached artifact: /home/arthur/erich/discovery-fusion/control_t1/outputs/score_cache_top2000.npz = int32 idx (15000, 2000) + fp16 score (15000, 2000)
  + int64 targets (15000,). Actual size: 171.8 MiB (measured after write).
- Attribute lookups (/home/arthur/erich/discovery-fusion/control_t1/outputs/attribute_lookups.npz): four (n_items+1,)-length arrays, ~1.1MB total --
  negligible, catalog-level not example-level.
- Stage 1 (not run by this script) will NOT persist a per-attribute x per-example score
  join; it re-derives exact per-attribute candidate sets from fresh per-batch logits via
  masked topk (see this script's docstring) -- same memory profile as this pass.

**Measured this run:** peak RSS=1.04GiB, peak VRAM=308MiB.
Both trivially within the 60%%RAM/80%%VRAM launch thresholds (this is inference over a
frozen small model, comparable cost to W1a's own eval pass which used <=9GiB RSS during
full training).

**Disk:** score cache = 171.8 MiB, attribute lookups ~1.1MB, panel JSON
negligible. Total < 0.01%% of free disk (363GB available at launch) -- no budget check
needed at this scale.

**Launch verdict:** OK (static analysis; no dry-run harness needed given the pass is
provably bounded by construction and orders of magnitude below any threshold).
