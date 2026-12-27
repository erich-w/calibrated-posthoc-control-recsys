"""MODEGATE-P0X §3: Amazon content probe evaluation.

Content-kNN (PRIMARY=MiniLM, SECONDARY=TF-IDF) vs popularity vs chance vs the
reference SASRec (probes/p2_amazon/train_sasrec_reference.py output), on
Beauty_and_Personal_Care. Query construction identical to Probe 2
(recency-weighted mean of history item embeddings, lam=0.1) but the context
builder here is a batched/vectorized rewrite of content_knn.py's
build_user_context: Amazon's test set (729,576) is ~48x Music4All-Onion's
(15,000), and that function's per-row Python loop would not scale -- this
avoids finding that out the hard way in a multi-hour run.

Pre-registered pass criteria (both required, exactly as specified in the
handoff, fixed before this script computes anything):
  (a) PRIMARY content-kNN HR@10 >= 30% of the reference SASRec's HR@10.
  (b) PRIMARY beats popularity on HR@5, paired bootstrap alpha=0.05 AND >=5x ratio.
Also runs the D2-style region analysis (HR@K, K in {50,100,500,1000}) for
PRIMARY.

Run from repo root:
    bash -c 'ulimit -v $((20*1024*1024)); CUDA_VISIBLE_DEVICES="" \
        conda run -n posthoc-control python probes/p2_amazon/amazon_probe.py'
"""
import os
import sys
import json
import pickle
import time
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from legacy_io.eval_metrics import tag_repeat, per_example_metrics_from_ranks, ranks_from_pkl_predictions, KS
from legacy_io.significance import paired_bootstrap, boot_pvalue

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(REPO_ROOT, 'data/amazon2023_processed/beauty_personal_care')
CONTENT_DIR = os.path.join(REPO_ROOT, 'data/amazon2023_content/beauty_personal_care')
SASREC_PKL = os.path.join(REPO_ROOT, 'outputs/amazon_beauty_sasrec_reference_predictions.pkl')
OUT_CSV = os.path.join(REPO_ROOT, 'outputs/tableAMZ_content_probe.csv')
OUT_MD = OUT_CSV.replace('.csv', '.md')
OUT_JSON = os.path.join(REPO_ROOT, 'outputs/resultsX_amazon.json')
OUT_FIG_REGION = os.path.join(REPO_ROOT, 'outputs/figX_amazon_content_vs_id.png')

LAM = 0.1
RANK_BATCH = 1000    # rows per full-catalog scoring chunk (also bounds the fused context gather)
KS_REGION = [50, 100, 500, 1000]


def load_split(name):
    with open(os.path.join(DATA_DIR, f'{name}.pkl'), 'rb') as f:
        return pickle.load(f)


def make_context_score_fn(item_seq, item_emb, emb_norm, lam=LAM):
    """Fuses context-building and scoring into one batched pass.

    An earlier version built the full (N, dim) context array up front, then
    scored it separately -- for TF-IDF (dim=5000) that's a 13.6GB array for
    Amazon's 729,576-example test set, which blew through this job's own
    20GB ulimit safety net (cleanly, with a catchable MemoryError -- exactly
    what that ceiling is for). Fusing the two means only a (batch, L, dim)
    gather ever exists at once (~1GB at RANK_BATCH=1000), never the full N.

    Left-padded sequences -> valid items are always right-aligned/contiguous,
    so the raw (unnormalized) recency weight at a fixed grid column depends
    only on that column's distance from the right edge, not on how many
    valid items a given row has -- only the per-row normalizer differs. This
    is what lets context-building vectorize per batch instead of needing a
    Python loop per row.
    """
    L = item_seq.shape[1]
    raw_w = np.exp(-lam * (L - 1 - np.arange(L))).astype(np.float32)   # (L,), fixed

    def score_fn(lo, hi):
        seq = item_seq[lo:hi]                        # (b, L)
        mask = (seq > 0).astype(np.float32)
        w = raw_w[None, :] * mask
        z = w.sum(axis=1, keepdims=True)
        z[z == 0] = 1.0
        w = w / z
        gathered = item_emb[seq]                     # (b, L, dim)
        ctx = np.einsum('bl,bld->bd', w, gathered)
        return cosine_scores_batch(ctx, emb_norm)

    return score_fn


def worst_case_rank_batched(score_fn, n_users, target_ids, batch=RANK_BATCH):
    ranks = np.empty(n_users, dtype=np.int64)
    for lo in range(0, n_users, batch):
        hi = min(lo + batch, n_users)
        scores = score_fn(lo, hi)
        tgt = target_ids[lo:hi]
        tgt_scores = scores[np.arange(hi - lo), tgt]
        ranks[lo:hi] = (scores >= tgt_scores[:, None]).sum(axis=1)
    return ranks


def cosine_scores_batch(ctx_batch, item_emb_n):
    norm = np.linalg.norm(ctx_batch, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    ctx_n = ctx_batch / norm
    scores = ctx_n @ item_emb_n.T
    scores[:, 0] = -1e30
    return scores.astype(np.float32)


def main():
    t0 = time.time()
    with open(os.path.join(DATA_DIR, 'meta.pkl'), 'rb') as f:
        meta = pickle.load(f)
    n_items = meta['n_items']

    test = load_split('test')
    test_seq = np.stack([s['item_seq'] for s in test]).astype(np.int64)
    test_tgt = np.array([int(s['target'][0]) for s in test], dtype=np.int64)
    del test
    train = load_split('train')
    train_tgt = np.array([int(s['target'][0]) for s in train], dtype=np.int64)
    del train
    print(f"N test = {len(test_tgt)}, N train = {len(train_tgt)} ({time.time()-t0:.0f}s)", flush=True)

    repeat_mask = tag_repeat(test_seq, test_tgt)
    print(f"repeat fraction = {repeat_mask.mean()*100:.4f}% (expected ~0 for Amazon)", flush=True)

    freq = np.zeros(n_items + 1, dtype=np.float64)
    for i, v in Counter(train_tgt.tolist()).items():
        freq[i] = v
    pop_scores_vec = freq.astype(np.float32).copy()
    pop_scores_vec[0] = -1e30

    def pop_score_fn(lo, hi):
        return np.tile(pop_scores_vec, (hi - lo, 1))

    print("Scoring popularity ...", flush=True)
    pop_ranks = worst_case_rank_batched(pop_score_fn, len(test_tgt), test_tgt)

    channel_ranks = {}
    for cname, fname, dim in [('minilm', 'minilm_emb.npy', 384), ('tfidf', 'tfidf_emb.npy', 5000)]:
        print(f"[{cname}] loading embedding ...", flush=True)
        emb = np.load(os.path.join(CONTENT_DIR, fname))
        emb_norm = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
        print(f"[{cname}] scoring full catalog (context+score fused per batch) ...", flush=True)
        score_fn = make_context_score_fn(test_seq, emb, emb_norm)
        channel_ranks[cname] = worst_case_rank_batched(score_fn, len(test_tgt), test_tgt)
        del emb, emb_norm
        print(f"[{cname}] done ({time.time()-t0:.0f}s elapsed)", flush=True)

    sasrec_available = os.path.exists(SASREC_PKL)
    if sasrec_available:
        with open(SASREC_PKL, 'rb') as f:
            sas = pickle.load(f)
        sas_ranks = ranks_from_pkl_predictions(sas['predictions'], test_tgt)
        sas_cfg = sas.get('best_cfg', {})
    else:
        print("WARNING: reference SASRec predictions not found yet -- pass criterion (a) cannot "
              "be computed. Reporting content/popularity/chance only.", flush=True)
        sas_ranks = None
        sas_cfg = None

    rows = []

    def add_row(name, ranks, extra=None):
        pem = per_example_metrics_from_ranks(ranks)
        for sub_name, mask in [('OVERALL', np.ones(len(test_tgt), bool)),
                                ('REPEAT', repeat_mask), ('NOVEL', ~repeat_mask)]:
            row = {'method': name, 'subset': sub_name, 'n': int(mask.sum())}
            if mask.sum() == 0:
                rows.append(row)
                continue
            for k in KS:
                row[f'HR@{k}'] = round(float(pem[f'HR@{k}'][mask].mean()) * 100, 4)
            row['NDCG@10'] = round(float(pem['NDCG@10'][mask].mean()) * 100, 4)
            if extra:
                row.update(extra)
            rows.append(row)

    chance_hr = {f'HR@{k}': round(k / n_items * 100, 6) for k in KS}
    rows.append({'method': 'chance', 'subset': 'OVERALL', 'n': len(test_tgt), **chance_hr, 'NDCG@10': None})
    add_row('popularity', pop_ranks)
    add_row('content-kNN[minilm_PRIMARY]', channel_ranks['minilm'])
    add_row('content-kNN[tfidf_SECONDARY]', channel_ranks['tfidf'])
    if sasrec_available:
        add_row('sasrec_reference_not_tuned', sas_ranks, extra={'best_cfg': json.dumps(sas_cfg)})

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    # --- Pre-registered pass criteria ---
    pem_primary = per_example_metrics_from_ranks(channel_ranks['minilm'])
    pem_pop = per_example_metrics_from_ranks(pop_ranks)
    overall_mask = np.ones(len(test_tgt), bool)

    verdict = {'sasrec_reference_available': sasrec_available}
    if sasrec_available:
        pem_sas = per_example_metrics_from_ranks(sas_ranks)
        primary_hr10 = float(pem_primary['HR@10'].mean()) * 100
        sas_hr10 = float(pem_sas['HR@10'].mean()) * 100
        ratio_to_sasrec = primary_hr10 / sas_hr10 if sas_hr10 > 0 else float('inf')
        verdict.update({
            'primary_HR10': round(primary_hr10, 4),
            'sasrec_reference_HR10': round(sas_hr10, 4),
            'ratio_primary_to_sasrec_HR10': round(ratio_to_sasrec, 4),
            'pass_criterion_a_ge_30pct_of_sasrec': bool(ratio_to_sasrec >= 0.30),
        })

    primary_hr5 = pem_primary['HR@5']
    pop_hr5 = pem_pop['HR@5']
    diff = (primary_hr5 - pop_hr5)[None, :]
    boot = paired_bootstrap(diff, len(test_tgt), seed=1997, b=10000)
    p = boot_pvalue(boot[:, 0])
    primary_hr5_mean = float(primary_hr5.mean()) * 100
    pop_hr5_mean = float(pop_hr5.mean()) * 100
    ratio_pop = primary_hr5_mean / pop_hr5_mean if pop_hr5_mean > 0 else float('inf')
    lo, hi = np.percentile(boot[:, 0], [2.5, 97.5]) * 100
    verdict.update({
        'primary_HR5': round(primary_hr5_mean, 4),
        'popularity_HR5': round(pop_hr5_mean, 4),
        'ratio_primary_to_popularity_HR5': round(ratio_pop, 4),
        'bootstrap_p': round(p, 6),
        'ci95_lo_pp': round(float(lo), 4),
        'ci95_hi_pp': round(float(hi), 4),
        'pass_criterion_b_significant_and_5x_popularity': bool(p < 0.05 and ratio_pop >= 5.0),
    })
    if sasrec_available:
        verdict['PASS'] = bool(verdict['pass_criterion_a_ge_30pct_of_sasrec'] and
                                verdict['pass_criterion_b_significant_and_5x_popularity'])
    else:
        verdict['PASS'] = None

    with open(OUT_JSON, 'w') as f:
        json.dump(verdict, f, indent=2)

    # --- D2-style region analysis for PRIMARY ---
    ranks_primary = channel_ranks['minilm'].astype(np.float64)
    ranks_pop = pop_ranks.astype(np.float64)
    region_rows = []
    for name, ranks in [('popularity', ranks_pop), ('minilm_PRIMARY', ranks_primary)]:
        row = {'method': name, 'median_rank': round(float(np.median(ranks)), 1)}
        for k in KS_REGION:
            row[f'HR@{k}'] = round(float((ranks <= k).mean()) * 100, 4)
        region_rows.append(row)
    region_df = pd.DataFrame(region_rows)

    fig, ax = plt.subplots(figsize=(8, 6))
    pct_grid = np.linspace(0, 10, 200)
    rank_grid = pct_grid / 100.0 * n_items
    for name, ranks in [('popularity', ranks_pop), ('minilm_PRIMARY', ranks_primary)]:
        frac = [(ranks <= r).mean() for r in rank_grid]
        style = '--' if name == 'popularity' else '-'
        ax.plot(pct_grid, np.array(frac) * 100, style, label=name)
    ax.set_xlabel('Target rank (percentile of catalog)')
    ax.set_ylabel('Fraction of test examples (%)')
    ax.set_title('Amazon Beauty: region-retrieval CDF (PRIMARY vs popularity)')
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_FIG_REGION, dpi=150)
    fig.savefig(OUT_FIG_REGION.replace('.png', '.pdf'))
    plt.close(fig)

    with open(OUT_MD, 'w') as f:
        f.write("# Amazon Beauty_and_Personal_Care — Content Probe\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n\n## Region analysis (PRIMARY vs popularity)\n\n")
        f.write(region_df.to_markdown(index=False))
        f.write(f"\n\nFigure: `{os.path.basename(OUT_FIG_REGION)}`\n\n")
        f.write("## Pre-registered pass criteria\n\n")
        f.write(f"```json\n{json.dumps(verdict, indent=2)}\n```\n\n")
        f.write(f"**P2-AMZ verdict: {'PASS' if verdict['PASS'] else ('PENDING (SASRec not yet available)' if verdict['PASS'] is None else 'FAIL')}**\n")
        f.write("\nNote: `sasrec_reference_not_tuned` is a reference config (single seed, coarse lr sweep), "
                "never a tuned baseline — see MODEGATE-P0X handoff §6.\n")
    print(f"\nSaved {OUT_CSV}\nSaved {OUT_MD}\nSaved {OUT_JSON}\nSaved {OUT_FIG_REGION}")
    print(json.dumps(verdict, indent=2))


if __name__ == '__main__':
    main()
