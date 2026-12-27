"""Per-example HR/NDCG metrics and repeat/novel labeling.

Copied (not imported) from the EACA_Onion repo per the isolation rules in
MODEGATE_P0_CLAUDE_CODE_HANDOFF.md §2.3. Original locations:
  - per_example_metrics            <- src/bootstrap_significance.py:105-124
  - per_example_metrics_from_ranks  <- src/baseline_gauntlet.py:106-116
  - worst_case_rank, topk_from_scores <- src/baseline_gauntlet.py:119-144
  - tag_repeat                     <- src/baseline_gauntlet.py:94-100
    (identical definition independently duplicated in gauntlet_seeded.py,
    diffurec_report.py, iceta_probe/probe_b_oracle.py in the old repo)
See legacy_io/PROVENANCE.md for source file hashes (old repo has no git history).
"""
import numpy as np

KS = [5, 10, 20]
METRICS = [f'HR@{k}' for k in KS] + [f'NDCG@{k}' for k in KS]
BIG_RANK = 10 ** 9   # sentinel: target unranked / below any cutoff


def per_example_metrics(pred, tgt):
    """pred: (N,100) ranked item ids; tgt: (N,1) or (N,) true target.

    rank = 0-indexed position of the target in the ranked list (or +inf if absent).
    Returns dict metric -> per-example float array (length N).
    """
    pred = np.asarray(pred)
    tgt = np.asarray(tgt).ravel()
    match = (pred == tgt[:, None])              # (N, 100)
    hit_any = match.any(axis=1)
    rank = np.where(hit_any, match.argmax(axis=1), pred.shape[1] + 10**6)  # 0-indexed

    out = {}
    for k in KS:
        hit = (rank < k).astype(float)
        ndcg = np.where(rank < k, 1.0 / np.log2(rank.astype(float) + 2.0), 0.0)
        out[f'HR@{k}'] = hit
        out[f'NDCG@{k}'] = ndcg
    return out


def per_example_metrics_from_ranks(ranks):
    """ranks: 1-indexed worst-case rank of target (BIG_RANK if below all).

    Used for score-vector baselines (worst_case_rank) and saved top-100 pkls
    (ranks_from_pkl_predictions). Returns dict metric -> per-example float array.
    """
    ranks = np.asarray(ranks, dtype=float)
    out = {}
    for k in KS:
        hit = (ranks <= k).astype(float)
        ndcg = np.where(ranks <= k, 1.0 / np.log2(ranks + 1.0), 0.0)
        out[f'HR@{k}'] = hit
        out[f'NDCG@{k}'] = ndcg
    return out


def worst_case_rank(scores, target_ids):
    """Vectorised worst-case rank for a SHARED score vector (e.g. popularity).

    scores: (n_items+1,) score per catalog id (index 0 = pad, ignored).
    rank(t) = #{ j in 1..n_items : scores_j >= scores_t } (ties -> worst position).
    """
    cand = scores[1:]
    asc = np.sort(cand)
    n = len(asc)
    tscore = scores[target_ids]
    ge = n - np.searchsorted(asc, tscore, side='left')
    return ge.astype(np.int64)


def topk_from_scores(scores, k=100):
    """Top-k catalog ids (1-indexed) from a SHARED score vector, ties by ascending id."""
    cand = scores[1:]
    ids = np.arange(1, len(scores))
    order = np.lexsort((ids, -cand))       # primary -score, secondary id asc
    return ids[order[:k]]


def ranks_from_pkl_predictions(pred, tgt):
    """Rank = 1-indexed position of target in a saved top-100 list; BIG_RANK if absent.

    Valid when scores are continuous (no tie ambiguity), e.g. saved neural/DiffuRec preds.
    """
    pred = np.asarray(pred)
    tgt = np.asarray(tgt).ravel()
    N = pred.shape[0]
    ranks = np.full(N, BIG_RANK, dtype=np.int64)
    match = (pred == tgt[:, None])
    hit = match.any(1)
    ranks[hit] = match.argmax(1)[hit] + 1
    return ranks


def tag_repeat(audio_seq, tgt):
    """repeat = target appears in that user's input history (non-pad, 0=pad)."""
    audio_seq = np.asarray(audio_seq)
    tgt = np.asarray(tgt).ravel()
    repeat = np.array([
        tgt[i] in set(audio_seq[i][audio_seq[i] > 0].tolist())
        for i in range(len(tgt))
    ], dtype=bool)
    return repeat
