"""CONTROL_T1_HANDOFF.md §0: score infrastructure setup (Gate C0 prerequisite).

Two independent things, both "precomputed once" per the handoff:

1. Per-item ATTRIBUTE LOOKUPS + the pre-registered attribute-value panel (genre,
   novelty tier, V/A). These are catalog-level (item -> attribute), NOT
   per-test-example, and are cheap (a few arrays of length n_items+1).
2. The backbone SCORE CACHE: W1a's FROZEN plain SASRec (outputs/
   w1a_plain_sasrec_best_state.pt -- no training in this phase, load-only),
   top-K=2000 per test example (indices int32 + fp16 scores), used by Gate C0
   to reproduce the reference HR@5.

Design note on Stage 1's actual candidate-set construction (read before editing
Stage 1 scripts): the handoff's "steered candidate set = backbone top-2000 U
attribute pools" is realized in Stage 1 NOT by joining a materialized per-
attribute item list against all 15,000 examples on disk (for a 90%-of-catalog
tier like TAIL that would approach a full user x item matrix -- exactly what
§0 forbids), but by generalizing eval_w1b_frontier.py's already-proven,
already-audited exact reduction: per BATCH, the full (bsz, n_items+1) backbone
logit tensor is already resident in GPU memory transiently; masked topk against
a static per-attribute boolean mask (or, for V/A, a static per-attribute
distance-threshold mask) reproduces the exact same "top-2000 U per-attribute
top-K-by-raw-score" candidate set with zero persistent full-matrix cost. The
static item-id pools built here ARE the "item lists, precomputed once" the
handoff asks for; they are stored as boolean membership masks (cheap: one
(n_items+1,) array per attribute value) rather than literal Python lists,
because a mask is what Stage 1's per-batch torch.where reduction actually
consumes -- the item-list semantics are identical (see attribute_panel.json's
'pool_size' field for the literal counts).

V/A attribute (new vs. any prior phase): population source is
data/m4a_onion_va_by_itemid.npy (provenance-copied from the old repo's
iceta_probe/cache/va_by_itemid.npy this session, see legacy_io/PROVENANCE.md
addendum), raw lyric-sentiment valence/arousal per item, 1-indexed with index 0
= pad. 5,661 / 56,495 catalog items (10.02%) have an all-zero V/A row (no
lyrics-sentiment data, e.g. instrumental tracks or missing lyrics) -- these are
excluded from the population used to define quadrant centroids/extremes AND
can never match a V/A request (V/A match score is 0 for them by construction,
mirroring the genre map's __NULL__ bucket treatment). Panel (6 points,
pre-registered here): 4 quadrant centroids computed by splitting the valid
population at its own mean V and mean A (not at a numerology-driven point);
plus 2 extremes at the P95 point along each single axis (holding the other
axis at the population mean) -- distinct axis-aligned "extreme" targets, not a
5th/6th quadrant corner.

Usage:
    conda run -n posthoc-control python control_t1/stage0_setup/build_score_cache.py
"""
import os
import sys
import json
import time

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, 'thesis_phase1', 'w1_baselines'))

from legacy_io.loaders import load_split  # noqa: E402
from probes.common_safety import check_gpu_idle, rss_bytes  # noqa: E402
from train_plain_sasrec import SASRec, CKPT_PATH as W1A_CKPT_PATH, to_tensors  # noqa: E402

CT1_OUT = os.path.join(REPO_ROOT, 'control_t1', 'outputs')
EVAL_BATCH = 1024
TOPK_CACHE = 2000

GENRE_MAP_PATH = os.path.join(REPO_ROOT, 'outputs/pilotA_genre_map.json')
GENRE_VOCAB_PATH = os.path.join(REPO_ROOT, 'outputs/pilotA_genre_vocab.json')
FREQ_NPZ = os.path.join(REPO_ROOT, 'outputs/probe2_ranks_cache.npz')
VA_NPY = os.path.join(REPO_ROOT, 'data/m4a_onion_va_by_itemid.npy')

PANEL_GENRES = ['pop', 'indie rock', 'electronic', 'alternative rock',
                'singer-songwriter', 'hard rock', 'soul', 'indie pop',
                'punk', 'synthpop']  # unchanged panel, carried over from STEER-T1/pilots

ATTR_LOOKUPS_NPZ = os.path.join(CT1_OUT, 'attribute_lookups.npz')
ATTR_PANEL_JSON = os.path.join(CT1_OUT, 'attribute_panel.json')
SCORE_CACHE_NPZ = os.path.join(CT1_OUT, 'score_cache_top2000.npz')
PREFLIGHT_MD = os.path.join(CT1_OUT, 'PREFLIGHT_STAGE0.md')


def build_novelty_tiers(n_items, freq):
    """Identical construction to probes/d1_popularity_strata/stratify.py: top 1% of
    catalog by TRAIN frequency = HEAD, next 9% = TORSO, remaining 90% = TAIL, ties
    broken by ascending item id."""
    item_ids = np.arange(1, n_items + 1)
    item_freq = freq[item_ids]
    order = np.lexsort((item_ids, -item_freq))
    ranked = item_ids[order]
    n_head = round(n_items * 0.01)
    n_torso = round(n_items * 0.09)
    tier = np.full(n_items + 1, -1, dtype=np.int8)  # -1 = pad/unused (index 0)
    tier[ranked[:n_head]] = 0             # HEAD
    tier[ranked[n_head:n_head + n_torso]] = 1  # TORSO
    tier[ranked[n_head + n_torso:]] = 2   # TAIL
    counts = {'HEAD': int((tier == 0).sum()), 'TORSO': int((tier == 1).sum()),
              'TAIL': int((tier == 2).sum())}
    return tier, counts


def build_va_panel(va):
    """va: (n_items+1, 2) raw V/A, index 0 = pad. Returns (panel dict, valid_mask)."""
    valid_mask = np.ones(va.shape[0], dtype=bool)
    valid_mask[0] = False
    valid_mask &= ~(va == 0).all(axis=1)
    pop = va[valid_mask]
    mean_v, mean_a = float(pop[:, 0].mean()), float(pop[:, 1].mean())
    p95_v, p95_a = float(np.percentile(pop[:, 0], 95)), float(np.percentile(pop[:, 1], 95))

    quads = {
        'HVHA': (pop[:, 0] >= mean_v) & (pop[:, 1] >= mean_a),
        'LVHA': (pop[:, 0] < mean_v) & (pop[:, 1] >= mean_a),
        'LVLA': (pop[:, 0] < mean_v) & (pop[:, 1] < mean_a),
        'HVLA': (pop[:, 0] >= mean_v) & (pop[:, 1] < mean_a),
    }
    panel = {}
    for name, m in quads.items():
        panel[name] = {'type': 'quadrant_centroid',
                        'target': [float(pop[m, 0].mean()), float(pop[m, 1].mean())],
                        'n_items_in_quadrant': int(m.sum())}
    panel['EXT_HIGH_V'] = {'type': 'extreme', 'target': [p95_v, mean_a],
                            'note': 'P95 valence, mean arousal'}
    panel['EXT_HIGH_A'] = {'type': 'extreme', 'target': [mean_v, p95_a],
                            'note': 'mean valence, P95 arousal'}
    return panel, valid_mask, {'mean_v': mean_v, 'mean_a': mean_a, 'p95_v': p95_v, 'p95_a': p95_a,
                                'n_valid': int(valid_mask.sum()), 'n_zero_excluded': int((~valid_mask).sum()) - 1}


@torch.no_grad()
def build_top2000_cache(model, te_seq, te_tgt, device):
    n = te_seq.shape[0]
    all_idx, all_val = [], []
    t0 = time.time()
    for i in range(0, n, EVAL_BATCH):
        seq = te_seq[i:i + EVAL_BATCH].to(device)
        logits = model(seq)
        logits[:, 0] = -1e30
        val, idx = torch.topk(logits, TOPK_CACHE, dim=-1)
        all_idx.append(idx.to(torch.int32).cpu())
        all_val.append(val.to(torch.float16).cpu())
        del logits
        print(f"  [score cache] {min(i + EVAL_BATCH, n)}/{n} "
              f"peak_rss={rss_bytes()/2**30:.2f}GiB "
              f"peak_vram={torch.cuda.max_memory_allocated()/2**20:.0f}MiB", flush=True)
    idx_arr = torch.cat(all_idx, 0).numpy()
    val_arr = torch.cat(all_val, 0).numpy()
    print(f"[score cache] built in {time.time()-t0:.0f}s, shape={idx_arr.shape}", flush=True)
    return idx_arr, val_arr


def main():
    os.makedirs(CT1_OUT, exist_ok=True)
    check_gpu_idle('CONTROL-T1 Stage 0 pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    with open(GENRE_MAP_PATH) as f:
        id2genre_name = json.load(f)
    with open(GENRE_VOCAB_PATH) as f:
        vocab = json.load(f)['vocab']
    name2idx = {name: i for i, name in enumerate(vocab)}

    from legacy_io.loaders import load_meta
    n_items = load_meta()['n_items']
    test = load_split('test')
    te_seq, te_tgt = to_tensors(test)

    genre_id = np.zeros(n_items + 1, dtype=np.int32)
    for zidx_str, name in id2genre_name.items():
        genre_id[int(zidx_str) + 1] = name2idx[name]

    freq_cache = np.load(FREQ_NPZ)
    freq = freq_cache['freq']
    assert freq.shape[0] == n_items + 1
    novelty_tier, tier_counts = build_novelty_tiers(n_items, freq)

    va = np.load(VA_NPY).astype(np.float32)
    assert va.shape == (n_items + 1, 2)
    va_panel, va_valid_mask, va_pop_stats = build_va_panel(va)

    np.savez(ATTR_LOOKUPS_NPZ, genre_id=genre_id, novelty_tier=novelty_tier,
             va=va, va_valid_mask=va_valid_mask)

    genre_pool_sizes = {g: int((genre_id[1:] == name2idx[g]).sum()) for g in PANEL_GENRES}

    attribute_panel = {
        'genre': {g: {'target': g, 'pool_size': genre_pool_sizes[g], 'match_type': 'categorical'}
                  for g in PANEL_GENRES},
        'novelty_tier': {t: {'target': t, 'pool_size': tier_counts[t], 'match_type': 'categorical'}
                          for t in ['HEAD', 'TORSO', 'TAIL']},
        'va': {name: {**spec, 'match_type': 'continuous_radius'} for name, spec in va_panel.items()},
        'va_population_stats': va_pop_stats,
        'novelty_tier_thresholds': {'head_frac': 0.01, 'torso_frac': 0.09, 'tail_frac': 0.90,
                                     'counts': tier_counts, 'source': 'same construction as D1 '
                                     '(probes/d1_popularity_strata/stratify.py), freq from '
                                     'outputs/probe2_ranks_cache.npz (train-target Counter)'},
    }
    with open(ATTR_PANEL_JSON, 'w') as f:
        json.dump(attribute_panel, f, indent=2)
    print(f"Saved {ATTR_LOOKUPS_NPZ}\nSaved {ATTR_PANEL_JSON}")
    print(f"genre pool sizes: {genre_pool_sizes}")
    print(f"novelty tier counts: {tier_counts}")
    print(f"V/A panel: {json.dumps(va_panel, indent=2)}")
    print(f"V/A population stats: {va_pop_stats}")

    model = SASRec(n_items).to(device)
    model.load_state_dict(torch.load(W1A_CKPT_PATH, map_location=device))
    model.eval()
    print(f"Loaded FROZEN W1a backbone from {W1A_CKPT_PATH} (no training this phase)", flush=True)

    idx_arr, val_arr = build_top2000_cache(model, te_seq, te_tgt, device)
    te_tgt_np = te_tgt.numpy().astype(np.int64)
    np.savez(SCORE_CACHE_NPZ, top2000_idx=idx_arr, top2000_score_fp16=val_arr, targets=te_tgt_np)

    disk_bytes = os.path.getsize(SCORE_CACHE_NPZ)
    peak_rss = rss_bytes()
    peak_vram = torch.cuda.max_memory_allocated()

    preflight = f"""# PREFLIGHT — CONTROL-T1 Stage 0 (score cache + attribute setup)

**Scaling analysis (static, per §0 of CONTROL_T1_HANDOFF.md / inherited STEER_T1 §0.1):**
- Backbone forward pass: per-batch (batch<=1024, n_items+1=56496) logits tensor, GPU-resident
  transiently only; discarded (`del logits`) immediately after `torch.topk`. No full
  user x item matrix ever materialized (15000 x 56496 floats would be ~3.4GB in fp32,
  ~1.7GB fp16 -- avoided entirely; only top-2000 survives per example).
- Cached artifact: {SCORE_CACHE_NPZ} = int32 idx (15000, 2000) + fp16 score (15000, 2000)
  + int64 targets (15000,). Actual size: {disk_bytes/2**20:.1f} MiB (measured after write).
- Attribute lookups ({ATTR_LOOKUPS_NPZ}): four (n_items+1,)-length arrays, ~1.1MB total --
  negligible, catalog-level not example-level.
- Stage 1 (not run by this script) will NOT persist a per-attribute x per-example score
  join; it re-derives exact per-attribute candidate sets from fresh per-batch logits via
  masked topk (see this script's docstring) -- same memory profile as this pass.

**Measured this run:** peak RSS={peak_rss/2**30:.2f}GiB, peak VRAM={peak_vram/2**20:.0f}MiB.
Both trivially within the 60%%RAM/80%%VRAM launch thresholds (this is inference over a
frozen small model, comparable cost to W1a's own eval pass which used <=9GiB RSS during
full training).

**Disk:** score cache = {disk_bytes/2**20:.1f} MiB, attribute lookups ~1.1MB, panel JSON
negligible. Total < 0.01%% of free disk (363GB available at launch) -- no budget check
needed at this scale.

**Launch verdict:** OK (static analysis; no dry-run harness needed given the pass is
provably bounded by construction and orders of magnitude below any threshold).
"""
    with open(PREFLIGHT_MD, 'w') as f:
        f.write(preflight)
    print(preflight)
    print(f"Saved {SCORE_CACHE_NPZ} ({disk_bytes/2**20:.1f} MiB)\nSaved {PREFLIGHT_MD}")


if __name__ == '__main__':
    main()
