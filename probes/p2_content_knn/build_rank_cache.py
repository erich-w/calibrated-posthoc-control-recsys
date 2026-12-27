"""MODEGATE-P0X §Phase A0: cache per-example ranks from Probe 2's pipeline.

Probe 2 (content_knn.py) only ever persisted aggregate HR/NDCG, not the raw
per-example rank arrays D1 and D2 need to stratify/CDF over. This script
imports Probe 2's already-tested channel-scoring functions unchanged and
re-runs exactly the same scoring pass (proven ~4GB peak RSS, few minutes CPU),
this time saving every method's full (N=15000) rank array to one npz so D1
and D2 never need to recompute it themselves.

Run from repo root (same CPU-only + memory-ceiling discipline as Probe 2):
    bash -c 'ulimit -v $((15*1024*1024)); CUDA_VISIBLE_DEVICES="" \
        conda run -n posthoc-control python probes/p2_content_knn/build_rank_cache.py'
"""
import os
import sys
import json
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from legacy_io.loaders import load_meta, load_split, load_predictions
from legacy_io.eval_metrics import tag_repeat, ranks_from_pkl_predictions
from probes.p2_content_knn.content_knn import (
    CHANNEL_FILES, CONCAT_CHANNELS, RAW_DIR,
    load_channel_embedding, build_user_context, cosine_scores_batch,
    worst_case_rank_batched,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_NPZ = os.path.join(REPO_ROOT, 'outputs', 'probe2_ranks_cache.npz')
OUT_META_JSON = os.path.join(REPO_ROOT, 'outputs', 'probe2_ranks_cache_meta.json')


def main():
    meta = load_meta()
    n_items = meta['n_items']
    item2id = meta['item2id']

    test = load_split('test')
    test_audio = np.stack([s['audio_seq'] for s in test]).astype(np.int64)
    test_tgt = np.array([int(s['target'][0]) for s in test], dtype=np.int64)
    del test

    train = load_split('train')
    train_tgt = np.array([int(s['target'][0]) for s in train], dtype=np.int64)
    del train

    repeat_mask = tag_repeat(test_audio, test_tgt)
    print(f"N test = {len(test_tgt)}, repeat fraction = {repeat_mask.mean()*100:.2f}%", flush=True)

    freq = np.zeros(n_items + 1, dtype=np.float64)
    for i, v in Counter(train_tgt.tolist()).items():
        freq[i] = v
    pop_scores_vec = freq.astype(np.float32).copy()
    pop_scores_vec[0] = -1e30

    def pop_score_fn(lo, hi):
        return np.tile(pop_scores_vec, (hi - lo, 1))

    ranks_out = {}
    ranks_out['popularity'] = worst_case_rank_batched(pop_score_fn, len(test_tgt), n_items + 1, test_tgt)

    sas = load_predictions('sasrec')
    ranks_out['sasrec'] = ranks_from_pkl_predictions(sas['predictions'], test_tgt)

    channel_meta = {}
    item_emb_cache, channel_ctx = {}, {}
    for cname, fname in CHANNEL_FILES.items():
        path = os.path.join(RAW_DIR, fname)
        if not os.path.exists(path):
            print(f"SKIP {cname}: {fname} not downloaded yet", flush=True)
            continue
        print(f"[{cname}] loading + scoring ...", flush=True)
        emb, coverage = load_channel_embedding(fname, item2id, n_items)
        item_emb_cache[cname] = emb
        ctx = build_user_context(test_audio, emb)
        channel_ctx[cname] = ctx
        emb_norm = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)

        def score_fn(lo, hi, ctx=ctx, emb_norm=emb_norm):
            return cosine_scores_batch(ctx[lo:hi], emb_norm)

        ranks_out[cname] = worst_case_rank_batched(score_fn, len(test_tgt), n_items + 1, test_tgt)
        channel_meta[cname] = {'coverage_pct': round(coverage, 2), 'dim': int(emb.shape[1])}
        print(f"  dim={emb.shape[1]}, coverage={coverage:.2f}%", flush=True)

    have_concat = [c for c in CONCAT_CHANNELS if c in item_emb_cache]
    if len(have_concat) >= 2:
        cname = 'concat[' + '+'.join(have_concat) + ']'
        print(f"[{cname}] building + scoring ...", flush=True)
        concat_emb = np.concatenate([item_emb_cache[c] for c in have_concat], axis=1)
        concat_emb[0] = 0.0
        concat_ctx = np.concatenate([channel_ctx[c] for c in have_concat], axis=1)
        concat_norm = concat_emb / (np.linalg.norm(concat_emb, axis=1, keepdims=True) + 1e-8)

        def score_fn(lo, hi, ctx=concat_ctx, emb_norm=concat_norm):
            return cosine_scores_batch(ctx[lo:hi], emb_norm)

        ranks_out[cname] = worst_case_rank_batched(score_fn, len(test_tgt), n_items + 1, test_tgt)
        channel_meta[cname] = {'coverage_pct': None, 'dim': int(concat_emb.shape[1]), 'components': have_concat}

    os.makedirs(os.path.dirname(OUT_NPZ), exist_ok=True)
    np.savez_compressed(OUT_NPZ, test_tgt=test_tgt, repeat_mask=repeat_mask,
                         freq=freq, n_items=n_items, **ranks_out)
    with open(OUT_META_JSON, 'w') as f:
        json.dump({'channels': channel_meta, 'methods': sorted(ranks_out.keys()),
                    'n_test': len(test_tgt)}, f, indent=2)
    print(f"\nSaved {OUT_NPZ}\nSaved {OUT_META_JSON}", flush=True)
    print(f"Methods cached: {sorted(ranks_out.keys())}", flush=True)


if __name__ == '__main__':
    main()
