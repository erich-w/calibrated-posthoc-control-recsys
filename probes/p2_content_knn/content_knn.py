"""Probe 2 (handoff §5): content-kNN novel-slice probe.

Question: does item content carry ANY exploitable signal for the novel slice?
For each content channel (z-scored per dimension) and a concatenated variant:
represent the user context as the recency-weighted mean of history items'
content embeddings (same decay weights as the old repo's context_emotion,
lam=0.1), rank the full catalog by cosine similarity (full-catalog, worst-case
tie-break, matching the ported eval harness exactly), report HR@5/10/20 and
NDCG@10 overall/repeat/novel, vs a popularity baseline and the SASRec reference.
Also reports a popularity x content rank-sum blend.

Pre-registered pass criterion (handoff §5): best channel's NOVEL HR@5
significantly above the popularity baseline's novel HR@5 (paired bootstrap,
alpha=0.05) AND >= 5.0 absolute HR@5 on the novel slice.

Pure numpy, CPU-only per handoff §2.5 ("Probes 0-2 set CUDA_VISIBLE_DEVICES=''") —
this also sidesteps a real memory blowup from an earlier torch/GPU-tensor draft
(materializing several full (N x n_items) int64 rank tensors at once tried to
allocate ~40GB+ and had to be killed; the batched numpy version below caps peak
memory by chunking over the 15,000 test users).

Run from repo root:
    conda run -n posthoc-control python probes/p2_content_knn/content_knn.py
"""
import os
import sys
import json
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from legacy_io.loaders import load_meta, load_split, load_predictions
from legacy_io.eval_metrics import tag_repeat, per_example_metrics_from_ranks, ranks_from_pkl_predictions, KS
from legacy_io.significance import paired_bootstrap, boot_pvalue

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_DIR = os.path.join(REPO_ROOT, 'data', 'm4a_onion_content_raw')
OUT_CSV = os.path.join(REPO_ROOT, 'outputs', 'table2_content_knn.csv')
OUT_MD = OUT_CSV.replace('.csv', '.md')
OUT_JSON = os.path.join(REPO_ROOT, 'outputs', 'probe2_results.json')

LAM = 0.1
BATCH = 1000   # test users per batch; caps peak memory at BATCH x (n_items+1)

CHANNEL_FILES = {
    'ivec256': 'id_ivec256.tsv.bz2',
    'blf_spectral': 'id_blf_spectral.tsv.bz2',
    'lyrics_tfidf': 'id_lyrics_tf-idf.tsv.bz2',
    'lyrics_word2vec': 'id_lyrics_word2vec.tsv.bz2',
    'genres_tfidf': 'id_genres_tf-idf.tsv.bz2',
    'chroma_bow': 'id_chroma_bow.tsv.bz2',
    # id_tags_tf-idf.tsv.bz2 EXCLUDED — 178,109 columns, decompresses to ~29GB of text
    # (verified via `bzcat ... | wc -c` -> 31,449,956,545 bytes) despite being ~99.998%
    # sparse per-row. Both a dense load and a chunked/sparse-triples rewrite were tried;
    # the dense version OOM-killed the whole machine at ~89GB RSS (2026-07-13 19:26:45,
    # also took down systemd-oomd/resolved/journald via watchdog timeout, likely
    # contributing to a subsequent hard-reboot on 2026-07-14), and the chunked/sparse
    # version still peaked past 20-30GB and segfaulted (pandas' C parser must tokenize
    # the full decompressed text regardless of numeric sparsity). Excluded here for
    # infeasibility on this hardware, decided BEFORE running Probe 2 on any channel —
    # not a post-hoc drop based on results. Documented in PROVENANCE.md.
}
CONCAT_CHANNELS = ['ivec256', 'blf_spectral', 'lyrics_tfidf', 'genres_tfidf']


def recency_weights(n, lam=LAM):
    w = np.exp(-lam * np.arange(n - 1, -1, -1, dtype=np.float64))
    return (w / w.sum()).astype(np.float32)


def load_channel_embedding(fname, item2id, n_items):
    """Return (n_items+1, dim) float32 array, row 0 = pad (zeros), z-scored per dim.

    Every M4A-Onion content file ships a header row (e.g. "id\\tcB000\\tcB001...").
    Reading with header=0 lets pandas' C parser infer proper per-column float64
    dtype directly; reading with header=None (an earlier bug here) folds the
    string header into the data, which can force object dtype (a Python object
    per cell) across the whole file and balloon memory ~5-10x for wide channels.
    """
    path = os.path.join(RAW_DIR, fname)
    df = pd.read_csv(path, sep='\t', header=0, compression='bz2', on_bad_lines='skip', low_memory=False)
    id_col = df.columns[0]
    ids = df[id_col].astype(str)
    feat = df.drop(columns=[id_col]).to_numpy(dtype=np.float32, na_value=0.0)
    dim = feat.shape[1]
    del df

    emb = np.zeros((n_items + 1, dim), dtype=np.float32)
    id_to_row = {tid: i for i, tid in enumerate(ids.values)}
    n_matched = 0
    for track_id, zero_idx in item2id.items():
        row = id_to_row.get(track_id)
        if row is not None:
            emb[zero_idx + 1] = feat[row]
            n_matched += 1
    coverage = n_matched / n_items * 100
    del feat, id_to_row

    mean = emb[1:].mean(axis=0, keepdims=True)
    std = emb[1:].std(axis=0, keepdims=True) + 1e-8
    emb[1:] = (emb[1:] - mean) / std
    emb[0] = 0.0
    return emb, coverage


def build_user_context(audio_seq, item_emb):
    """audio_seq: (N, L) int64 (1-indexed, 0=pad, left-padded). item_emb: (n_items+1, dim) numpy.
    Returns (N, dim) recency-weighted mean of history item embeddings."""
    N, L = audio_seq.shape
    dim = item_emb.shape[1]
    ctx = np.zeros((N, dim), dtype=np.float32)
    for i in range(N):
        pos = np.nonzero(audio_seq[i] > 0)[0]
        if len(pos) == 0:
            continue
        items = audio_seq[i, pos]
        w = recency_weights(len(pos))
        ctx[i] = (w[:, None] * item_emb[items]).sum(0)
    return ctx


def worst_case_rank_batched(score_fn, n_users, n_items_plus1, target_ids, batch=BATCH):
    """score_fn(lo, hi) -> (hi-lo, n_items+1) float32 score matrix for that user batch.
    Returns 1-indexed worst-case rank per user (target rank(t) = #{items with score>=target's score})."""
    ranks = np.empty(n_users, dtype=np.int64)
    for lo in range(0, n_users, batch):
        hi = min(lo + batch, n_users)
        scores = score_fn(lo, hi)                          # (b, n_items+1)
        tgt = target_ids[lo:hi]
        tgt_scores = scores[np.arange(hi - lo), tgt]
        ranks[lo:hi] = (scores >= tgt_scores[:, None]).sum(axis=1)
    return ranks


def cosine_scores_batch(ctx_batch, item_emb_n):
    """ctx_batch: (b, dim); item_emb_n: (n_items+1, dim) already L2-normalized. Returns (b, n_items+1)."""
    norm = np.linalg.norm(ctx_batch, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    ctx_n = ctx_batch / norm
    scores = ctx_n @ item_emb_n.T
    scores[:, 0] = -1e30
    return scores.astype(np.float32)


def rank_batch(scores):
    """1-indexed ascending competition rank within each row (1=best), ties by ascending item id."""
    b, m = scores.shape
    order = np.argsort(-scores, axis=1, kind='stable')     # stable -> ties keep ascending id order
    rank = np.empty_like(order)
    rows = np.arange(b)[:, None]
    rank[rows, order] = np.arange(1, m + 1)[None, :]
    return rank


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

    pop_ranks = worst_case_rank_batched(pop_score_fn, len(test_tgt), n_items + 1, test_tgt)
    pop_metrics = per_example_metrics_from_ranks(pop_ranks)

    sas = load_predictions('sasrec')
    sas_ranks = ranks_from_pkl_predictions(sas['predictions'], test_tgt)
    sas_metrics = per_example_metrics_from_ranks(sas_ranks)

    rows = []

    def add_row(name, pem, extra=None):
        for sub_name, mask in [('OVERALL', np.ones(len(test_tgt), bool)), ('REPEAT', repeat_mask), ('NOVEL', ~repeat_mask)]:
            row = {'method': name, 'subset': sub_name, 'n': int(mask.sum())}
            for k in KS:
                row[f'HR@{k}'] = round(float(pem[f'HR@{k}'][mask].mean()) * 100, 4)
            row['NDCG@10'] = round(float(pem['NDCG@10'][mask].mean()) * 100, 4)
            if extra:
                row.update(extra)
            rows.append(row)

    add_row('popularity', pop_metrics)
    add_row('SASRec (reference)', sas_metrics)

    channel_metrics, channel_ctx, item_emb_cache = {}, {}, {}
    for cname, fname in CHANNEL_FILES.items():
        path = os.path.join(RAW_DIR, fname)
        if not os.path.exists(path):
            print(f"SKIP {cname}: {fname} not downloaded yet", flush=True)
            continue
        print(f"[{cname}] loading + z-scoring embedding from {fname} ...", flush=True)
        emb, coverage = load_channel_embedding(fname, item2id, n_items)
        item_emb_cache[cname] = emb
        print(f"  dim={emb.shape[1]}, coverage={coverage:.2f}%", flush=True)
        print(f"  building user context (recency-weighted mean of history embeddings) ...", flush=True)
        ctx = build_user_context(test_audio, emb)
        channel_ctx[cname] = ctx
        print(f"  scoring full catalog (cosine sim, batched) + worst-case rank ...", flush=True)
        emb_norm = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)

        def score_fn(lo, hi, ctx=ctx, emb_norm=emb_norm):
            return cosine_scores_batch(ctx[lo:hi], emb_norm)

        ranks = worst_case_rank_batched(score_fn, len(test_tgt), n_items + 1, test_tgt)
        pem = per_example_metrics_from_ranks(ranks)
        channel_metrics[cname] = pem
        add_row(f'content-kNN[{cname}]', pem, extra={'coverage_pct': round(coverage, 2), 'dim': emb.shape[1]})

    have_concat = [c for c in CONCAT_CHANNELS if c in item_emb_cache]
    concat_emb = concat_ctx = None
    if len(have_concat) >= 2:
        print(f"[concat:{'+'.join(have_concat)}] building concatenated embedding ...", flush=True)
        concat_emb = np.concatenate([item_emb_cache[c] for c in have_concat], axis=1)
        concat_emb[0] = 0.0
        concat_ctx = np.concatenate([channel_ctx[c] for c in have_concat], axis=1)
        concat_norm = concat_emb / (np.linalg.norm(concat_emb, axis=1, keepdims=True) + 1e-8)

        def score_fn(lo, hi, ctx=concat_ctx, emb_norm=concat_norm):
            return cosine_scores_batch(ctx[lo:hi], emb_norm)

        ranks = worst_case_rank_batched(score_fn, len(test_tgt), n_items + 1, test_tgt)
        pem = per_example_metrics_from_ranks(ranks)
        cname = 'concat[' + '+'.join(have_concat) + ']'
        channel_metrics[cname] = pem
        add_row(f'content-kNN[{cname}]', pem, extra={'dim': concat_emb.shape[1]})

    best_name = None
    if channel_metrics:
        best_name = max(channel_metrics, key=lambda c: channel_metrics[c]['HR@5'][~repeat_mask].mean())
        print(f"[blend] popularity x content rank-sum, best channel = {best_name} ...", flush=True)
        if best_name.startswith('concat['):
            emb_b, ctx_b = concat_emb, concat_ctx
        else:
            emb_b, ctx_b = item_emb_cache[best_name], channel_ctx[best_name]
        emb_b_norm = emb_b / (np.linalg.norm(emb_b, axis=1, keepdims=True) + 1e-8)
        pop_rank_vec = rank_batch(pop_scores_vec[None, :])[0]     # (n_items+1,), same for every user

        def blend_score_fn(lo, hi):
            content_scores = cosine_scores_batch(ctx_b[lo:hi], emb_b_norm)
            content_rank = rank_batch(content_scores)
            return -(content_rank.astype(np.float32) + pop_rank_vec[None, :].astype(np.float32))

        blend_ranks = worst_case_rank_batched(blend_score_fn, len(test_tgt), n_items + 1, test_tgt)
        blend_pem = per_example_metrics_from_ranks(blend_ranks)
        add_row(f'popXcontent_blend[{best_name}]', blend_pem)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    sig = {}
    if best_name is not None:
        novel_idx = np.nonzero(~repeat_mask)[0]
        a = channel_metrics[best_name]['HR@5'][novel_idx]
        b = pop_metrics['HR@5'][novel_idx]
        diff = (a - b)[None, :]
        boot = paired_bootstrap(diff, len(novel_idx), seed=1997, b=10000)
        delta_pp = float((a.mean() - b.mean()) * 100)
        lo, hi = np.percentile(boot[:, 0], [2.5, 97.5]) * 100
        p = boot_pvalue(boot[:, 0])
        sig = {
            'best_channel': best_name,
            'novel_HR5_best_channel': round(float(a.mean() * 100), 4),
            'novel_HR5_popularity': round(float(b.mean() * 100), 4),
            'delta_pp': round(delta_pp, 4),
            'ci95_lo_pp': round(float(lo), 4),
            'ci95_hi_pp': round(float(hi), 4),
            'ci_excludes_0': bool(not (lo <= 0 <= hi)),
            'bootstrap_p': round(p, 6),
            'pass_significance': bool(not (lo <= 0 <= hi) and p < 0.05),
            'pass_absolute_5pp': bool(a.mean() * 100 >= 5.0),
            'PASS': bool((not (lo <= 0 <= hi)) and p < 0.05 and a.mean() * 100 >= 5.0),
        }

    with open(OUT_JSON, 'w') as f:
        json.dump(sig, f, indent=2)

    with open(OUT_MD, 'w') as f:
        f.write("# Probe 2 — Content-kNN Novel-Slice Probe\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n\n## Pre-registered significance test (best channel vs popularity, NOVEL HR@5)\n\n")
        f.write(f"```json\n{json.dumps(sig, indent=2)}\n```\n")
        if sig:
            f.write(f"\n**PASS criterion (handoff §5): {'PASS' if sig['PASS'] else 'FAIL'}** "
                    f"(significant paired bootstrap AND >=5.0 absolute HR@5 on novel slice)\n")
    print(f"\nSaved {OUT_CSV}\nSaved {OUT_MD}\nSaved {OUT_JSON}", flush=True)
    print(json.dumps(sig, indent=2), flush=True)


if __name__ == '__main__':
    main()
