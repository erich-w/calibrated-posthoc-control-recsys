"""CONTROL_T1_HANDOFF.md §2 Stage 2: shared infra for the three licensed/
owner-directed components (C1 calibrator, C2 composer, C3 diversity module).
Builds directly on control_t1/stage1_baselines/common.py -- same match
vectors, same frozen W1a backbone, same request panel and lambda_full-by-type
scalars (recomputed identically, not re-derived differently, so Stage 2's
B-lambda comparisons are apples-to-apples with Stage 1's).
"""
import os
import sys

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t1', 'stage1_baselines'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'thesis_phase1', 'w1_baselines'))

from legacy_io.loaders import load_split  # noqa: E402
from legacy_io.significance import paired_bootstrap, boot_pvalue, holm  # noqa: E402
from train_plain_sasrec import to_tensors  # noqa: E402
import common as C1  # noqa: E402  (Stage 1's common.py)

KTOP = 10
EVAL_BATCH = C1.EVAL_BATCH


@torch.no_grad()
def score_curve(model, seq_all, tgt_all, device, vec, lambda_grid, genre_id_np=None, va_np=None):
    """Sweeps ONE match vector over lambda_grid, batched. Returns dict of
    (len(lambda_grid),) arrays: satisfaction, HR10, coverage_pct, plus
    per-example hit indicators at EACH grid point (n_lambda, N) for bootstrap
    use, and per-example satisfaction indicators similarly."""
    n = seq_all.shape[0]
    n_items = vec.shape[0] - 1
    nL = len(lambda_grid)
    hit_all = np.zeros((nL, n), dtype=np.float32)
    sat_all = np.zeros((nL, n), dtype=np.float32)
    cov_mask = [np.zeros(n_items + 1, dtype=bool) for _ in range(nL)]
    off = 0
    for i in range(0, n, EVAL_BATCH):
        seq = seq_all[i:i + EVAL_BATCH].to(device)
        bsz = seq.shape[0]
        tgt = tgt_all[i:i + bsz].to(device)
        logits = model(seq)
        logits[:, 0] = -1e30
        for li, lam in enumerate(lambda_grid):
            boosted = logits + lam * vec
            tv, tp = torch.topk(boosted, KTOP, dim=1)
            hit = (tp == tgt.unsqueeze(1)).any(1)
            hit_all[li, off:off + bsz] = hit.cpu().numpy()
            match_of_top = (vec[tp] > 0).float().mean(1)
            sat_all[li, off:off + bsz] = match_of_top.cpu().numpy()
            tp_np = tp.cpu().numpy()
            for row in tp_np:
                cov_mask[li][row] = True
        off += bsz
        del logits
    coverage_pct = np.array([100.0 * m.sum() / n_items for m in cov_mask])
    return {
        'lambda_grid': list(lambda_grid),
        'satisfaction': sat_all.mean(axis=1),
        'HR10': hit_all.mean(axis=1),
        'coverage_pct': coverage_pct,
        'hit_per_example': hit_all,      # (nL, N)
        'sat_per_example': sat_all,      # (nL, N)
    }


def fetch_val_test_tensors(device):
    val = load_split('val')
    test = load_split('test')
    va_seq, va_tgt = to_tensors(val)
    te_seq, te_tgt = to_tensors(test)
    return (va_seq, va_tgt), (te_seq, te_tgt)


@torch.no_grad()
def composed_score_curve(model, seq_all, tgt_all, device, attrs, match_vectors, lambda_fn, s_grid):
    """attrs: list of (atype, aval). lambda_fn(atype, aval, s) -> float lambda.
    Sweeps s_grid, batched. Returns per-s per-example arrays (nS, N) for joint
    hit/satisfaction and, per attribute, its own per-example satisfaction --
    the shared machinery behind both the naive-B-lambda recompute (lambda_fn =
    s*lambda_full_type, matching Stage 1 exactly) and the composer
    (lambda_fn = per-value calibrator.predict(s)), so the two are always
    compared apples-to-apples from the SAME code path."""
    n = seq_all.shape[0]
    nS = len(s_grid)
    joint_hit = np.zeros((nS, n), dtype=np.float32)
    joint_sat = np.zeros((nS, n), dtype=np.float32)
    per_attr_sat = {f'{a}:{v}': np.zeros((nS, n), dtype=np.float32) for a, v in attrs}
    off = 0
    for i in range(0, n, EVAL_BATCH):
        seq = seq_all[i:i + EVAL_BATCH].to(device)
        bsz = seq.shape[0]
        tgt = tgt_all[i:i + bsz].to(device)
        logits = model(seq)
        logits[:, 0] = -1e30
        for si, s in enumerate(s_grid):
            boost = torch.zeros_like(logits)
            joint_mask = torch.ones(logits.shape[1], dtype=torch.bool, device=device)
            for atype, aval in attrs:
                vec = match_vectors[(atype, aval)]
                boost = boost + lambda_fn(atype, aval, s) * vec
                joint_mask = joint_mask & (vec > 0)
            boosted = logits + boost
            tv, tp = torch.topk(boosted, KTOP, dim=1)
            hit = (tp == tgt.unsqueeze(1)).any(1)
            joint_hit[si, off:off + bsz] = hit.cpu().numpy()
            jm = joint_mask[tp].float().mean(1)
            joint_sat[si, off:off + bsz] = jm.cpu().numpy()
            for atype, aval in attrs:
                vec = match_vectors[(atype, aval)]
                am = (vec[tp] > 0).float().mean(1)
                per_attr_sat[f'{atype}:{aval}'][si, off:off + bsz] = am.cpu().numpy()
        off += bsz
        del logits
    return {'s_grid': list(s_grid), 'joint_hit': joint_hit, 'joint_sat': joint_sat,
            'per_attr_sat': per_attr_sat}


@torch.no_grad()
def composed_fixed_lambda_means(model, seq_all, tgt_all, device, attrs, match_vectors, lambda_dict):
    """ONE fixed lambda vector (not a sweep) -- population MEANS only (no
    per-example arrays retained), cheap enough to call up to max_iter times
    per request inside Stage 2b's C2' closed-loop control on VALIDATION.
    lambda_dict: {(atype,aval): float}."""
    # Accumulate as GPU tensors across the whole pass; sync to CPU (.item()) exactly ONCE
    # at the end, not per-batch -- per-batch .item() calls force a CUDA sync each time,
    # which is what made the naive version too slow inside a <=20-iteration control loop
    # called for 18 requests (up to ~5400 forward passes; per-batch syncing multiplied
    # that by several more thousand blocking round-trips).
    n = seq_all.shape[0]
    joint_hit_sum = torch.zeros((), device=device)
    joint_sat_sum = torch.zeros((), device=device)
    per_attr_sum = {f'{a}:{v}': torch.zeros((), device=device) for a, v in attrs}
    for i in range(0, n, EVAL_BATCH):
        seq = seq_all[i:i + EVAL_BATCH].to(device)
        bsz = seq.shape[0]
        tgt = tgt_all[i:i + bsz].to(device)
        logits = model(seq)
        logits[:, 0] = -1e30
        boost = torch.zeros_like(logits)
        joint_mask = torch.ones(logits.shape[1], dtype=torch.bool, device=device)
        for atype, aval in attrs:
            vec = match_vectors[(atype, aval)]
            boost = boost + lambda_dict[(atype, aval)] * vec
            joint_mask = joint_mask & (vec > 0)
        boosted = logits + boost
        tv, tp = torch.topk(boosted, KTOP, dim=1)
        hit = (tp == tgt.unsqueeze(1)).any(1)
        joint_hit_sum += hit.float().sum()
        joint_sat_sum += joint_mask[tp].float().mean(1).sum()
        for atype, aval in attrs:
            vec = match_vectors[(atype, aval)]
            per_attr_sum[f'{atype}:{aval}'] += (vec[tp] > 0).float().mean(1).sum()
        del logits
    return {'joint_hit': (joint_hit_sum / n).item(), 'joint_sat': (joint_sat_sum / n).item(),
            'per_attr_sat': {k: (v / n).item() for k, v in per_attr_sum.items()}}


@torch.no_grad()
def composed_fixed_lambda_eval(model, seq_all, tgt_all, device, attrs, match_vectors, lambda_dict):
    """Same as composed_fixed_lambda_means but retains PER-EXAMPLE arrays
    (joint hit/sat, per-attribute sat) for the final TEST evaluation /
    bootstrap use -- called once per request, not inside a control loop."""
    n = seq_all.shape[0]
    joint_hit = np.zeros(n, dtype=np.float32)
    joint_sat = np.zeros(n, dtype=np.float32)
    per_attr_sat = {f'{a}:{v}': np.zeros(n, dtype=np.float32) for a, v in attrs}
    off = 0
    for i in range(0, n, EVAL_BATCH):
        seq = seq_all[i:i + EVAL_BATCH].to(device)
        bsz = seq.shape[0]
        tgt = tgt_all[i:i + bsz].to(device)
        logits = model(seq)
        logits[:, 0] = -1e30
        boost = torch.zeros_like(logits)
        joint_mask = torch.ones(logits.shape[1], dtype=torch.bool, device=device)
        for atype, aval in attrs:
            vec = match_vectors[(atype, aval)]
            boost = boost + lambda_dict[(atype, aval)] * vec
            joint_mask = joint_mask & (vec > 0)
        boosted = logits + boost
        tv, tp = torch.topk(boosted, KTOP, dim=1)
        hit = (tp == tgt.unsqueeze(1)).any(1)
        joint_hit[off:off + bsz] = hit.cpu().numpy()
        joint_sat[off:off + bsz] = joint_mask[tp].float().mean(1).cpu().numpy()
        for atype, aval in attrs:
            vec = match_vectors[(atype, aval)]
            per_attr_sat[f'{atype}:{aval}'][off:off + bsz] = (vec[tp] > 0).float().mean(1).cpu().numpy()
        off += bsz
        del logits
    return {'joint_hit': joint_hit, 'joint_sat': joint_sat, 'per_attr_sat': per_attr_sat}


def matched_operating_point_ci(hitA_at_point, hitB_at_point, seed=1997, b=10000):
    """Paired bootstrap CI + p-value for mean(hitA - hitB) at ALREADY-MATCHED
    per-example arrays (same length, same underlying examples)."""
    n = len(hitA_at_point)
    diff = (hitA_at_point - hitB_at_point).astype(float)
    boot = paired_bootstrap(diff[None, :], n, seed=seed, b=b)[:, 0]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = boot_pvalue(boot)
    return {'mean_diff': float(diff.mean()), 'ci95': [float(lo), float(hi)], 'p_value': p}


def estimate_va_scale(va_np, valid_mask, seed=1997, sample=4000):
    """Global, ONE-TIME (not per-batch, not per-mmr_lambda) 90th-percentile
    pairwise V/A distance among a random sample of valid catalog items --
    used as MMR's va_dist normalization scale. Computed once and reused for
    every request/batch/mmr_lambda to avoid an O(pool_k^2) percentile call in
    the hot per-batch loop (that redundant recomputation was the original
    cause of a >5min timeout)."""
    rng = np.random.default_rng(seed)
    valid_ids = np.where(valid_mask)[0]
    ids = rng.choice(valid_ids, size=min(sample, len(valid_ids)), replace=False)
    pts = va_np[ids]
    diff = pts[:, None, :] - pts[None, :, :]
    d = np.sqrt((diff ** 2).sum(-1))
    return float(np.percentile(d[d > 0], 90))


def compute_pool_similarity(cand_idx, genre_id_np, va_np, va_scale):
    """(bsz, P, P) similarity matrix for a candidate pool, computed ONCE per
    batch and reused across an entire mmr_lambda sweep (sim does not depend
    on mmr_lambda or on cand_score). sim(i,j) = 0.5*1[same genre] +
    0.5*(1 - va_dist/va_scale), clipped to [0,1] -- the SAME notion of
    similarity Stage 1's own coverage criterion measured (genre_dispersion,
    va_dispersion)."""
    g = genre_id_np[cand_idx]                       # (bsz, P)
    v = va_np[cand_idx]                              # (bsz, P, 2)
    same_genre = (g[:, :, None] == g[:, None, :]).astype(np.float32)   # (bsz,P,P)
    diff = v[:, :, None, :] - v[:, None, :, :]
    va_dist = np.sqrt((diff ** 2).sum(-1))
    va_sim = np.clip(1.0 - va_dist / max(va_scale, 1e-6), 0.0, 1.0)
    return 0.5 * same_genre + 0.5 * va_sim            # (bsz, P, P), sim(i,i)=1


def quota_select(cand_idx, cand_score, sim, match_mask, quota, k=KTOP):
    """Stage 2b C3' quota-constrained selection: fill EXACTLY `quota` slots
    greedily from the match_mask=True sub-pool (maximizing 0.5*score_norm +
    0.5*(1-max_sim_to_selected)) and the remaining k-quota slots from the
    match_mask=False sub-pool, diversity state carried across both phases.
    Unlike mmr_select, satisfaction is never traded against diversity -- the
    quota fixes match count BY CONSTRUCTION, so the cliff mechanism that
    broke C3's lambda-tradeoff MMR cannot recur. Defensive relaxation: if a
    sub-pool has fewer members than its quota (rare -- pool_k=200 at a
    calibrated lambda_60 should usually have plenty), fill the shortfall from
    the other sub-pool and flag it (returned per-example as a bool)."""
    bsz, P = cand_idx.shape
    score_norm = cand_score / (np.abs(cand_score).max(axis=1, keepdims=True) + 1e-9)
    selected = np.full((bsz, k), -1, dtype=np.int64)
    chosen_mask = np.zeros((bsz, P), dtype=bool)
    max_sim_to_selected = np.zeros((bsz, P), dtype=np.float32)
    relaxed = np.zeros(bsz, dtype=bool)

    def fill(slots, eligible_mask):
        nonlocal max_sim_to_selected
        avail = eligible_mask & ~chosen_mask
        for j, slot in enumerate(slots):
            n_avail = avail.sum(axis=1)
            use_mask = np.where(n_avail[:, None] > 0, avail, ~chosen_mask)  # relax if exhausted
            relaxed[(n_avail == 0)] = True
            obj = 0.5 * score_norm + 0.5 * (1 - max_sim_to_selected)
            obj = np.where(use_mask, obj, -1e30)
            pick = obj.argmax(axis=1)
            selected[:, slot] = pick
            chosen_mask[np.arange(bsz), pick] = True
            avail[np.arange(bsz), pick] = False
            pick_sim = sim[np.arange(bsz), pick, :]
            max_sim_to_selected = np.maximum(max_sim_to_selected, pick_sim)

    fill(list(range(quota)), match_mask)
    fill(list(range(quota, k)), ~match_mask)
    top_item_idx = np.take_along_axis(cand_idx, selected, axis=1)
    return top_item_idx, relaxed


def mmr_select(cand_idx, cand_score, sim, mmr_lambda, k=KTOP):
    """Greedy MMR selection given a PRECOMPUTED similarity matrix (see
    compute_pool_similarity) -- cheap (O(k*pool_k) per example), meant to be
    called once per mmr_lambda in a sweep that reuses the same sim matrix."""
    bsz, P = cand_idx.shape
    score_norm = cand_score / (np.abs(cand_score).max(axis=1, keepdims=True) + 1e-9)
    selected = np.zeros((bsz, k), dtype=np.int64)     # positions into P
    chosen_mask = np.zeros((bsz, P), dtype=bool)
    max_sim_to_selected = np.zeros((bsz, P), dtype=np.float32)
    for slot in range(k):
        mmr_score = mmr_lambda * score_norm - (1 - mmr_lambda) * max_sim_to_selected
        mmr_score = np.where(chosen_mask, -1e30, mmr_score)
        pick = mmr_score.argmax(axis=1)
        selected[:, slot] = pick
        chosen_mask[np.arange(bsz), pick] = True
        pick_sim = sim[np.arange(bsz), pick, :]       # (bsz, P)
        max_sim_to_selected = np.maximum(max_sim_to_selected, pick_sim)
    return np.take_along_axis(cand_idx, selected, axis=1)  # (bsz, k) 1-indexed item ids
