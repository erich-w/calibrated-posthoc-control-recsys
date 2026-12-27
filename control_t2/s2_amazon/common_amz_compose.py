"""CONTROL-T2 S2c — composed-request harness (item-kNN backbone), the Amazon analogue of
control_t1/stage2_components/common2.py's composed_score_curve / composed_fixed_lambda_*.

Key optimization vs Phase 1 (which re-ran the SASRec forward each pass): item-kNN dense scoring
(Hb @ S densified) is the bottleneck, and the closed-loop composer evaluates the SAME sample
many times with only lambda changing. So we CACHE the base scores for a fixed sample ONCE on the
GPU (bsz x n_items, pad+seen already masked to -inf) and every subsequent operating point is just
`base + boost; topk` -- no re-scoring. Memory: fp32 cache = N * 207650 * 4 bytes (10k -> 8.3GB,
2k -> 1.7GB), fine on the A6000.

Steering + metrics identical to Phase 1: boosted = base + sum_a lambda_a * match_a; top-10;
per-attribute satisfaction = fraction of top-10 with match_a>0; JOINT satisfaction = fraction of
top-10 matching ALL attributes; WORST-attribute satisfaction = min_a per_attr_sat_a; HR@10 =
target in top-10.
"""
import numpy as np
import torch

KTOP = 10


@torch.no_grad()
def cache_base(backbone, seqs, device, batch=512, dtype=torch.float32):
    """Precompute the (N, n_items+1) masked base-score matrix for a sample, once, on GPU."""
    n = len(seqs)
    out = torch.empty((n, backbone.N), dtype=dtype, device=device)
    for i in range(0, n, batch):
        out[i:i + len(seqs[i:i + batch])] = backbone.scores_dense(seqs[i:i + batch]).to(dtype)
    return out


@torch.no_grad()
def _stack_vecs(attrs, mv):
    return [mv[(a, v)] for a, v in attrs]


@torch.no_grad()
def per_attr_sat_means(base, attrs, mv, lam_dict, batch=4096):
    """Population MEAN per-attribute satisfaction at a fixed lambda vector (for the control loop).
    base: cached (N, n_items) GPU tensor. Returns {(a,v): mean_sat_float}."""
    n = base.shape[0]
    vecs = {(a, v): mv[(a, v)] for a, v in attrs}
    sums = {k: torch.zeros((), device=base.device) for k in vecs}
    for i in range(0, n, batch):
        b = base[i:i + batch]
        boost = torch.zeros_like(b)
        for k, vec in vecs.items():
            boost = boost + lam_dict[k] * vec
        tp = torch.topk(b + boost, KTOP, dim=1).indices
        for k, vec in vecs.items():
            sums[k] += (vec[tp] > 0).float().mean(1).sum()
    return {k: (sums[k] / n).item() for k in vecs}


@torch.no_grad()
def eval_fixed_lambda(base, targets, attrs, mv, lam_dict, batch=4096):
    """Per-example arrays at a fixed lambda vector: joint_hit, joint_sat, worst_attr_sat,
    per_attr_sat. base cached (N,n_items); targets np array of true item ids (len N)."""
    n = base.shape[0]
    vecs = {(a, v): mv[(a, v)] for a, v in attrs}
    joint_hit = np.zeros(n, dtype=np.float32)
    joint_sat = np.zeros(n, dtype=np.float32)
    worst_sat = np.zeros(n, dtype=np.float32)
    per_attr = {f"{a}:{v}": np.zeros(n, dtype=np.float32) for a, v in attrs}
    tgt_t = torch.as_tensor(targets, device=base.device)
    for i in range(0, n, batch):
        b = base[i:i + batch]
        bsz = b.shape[0]
        boost = torch.zeros_like(b)
        joint_mask = torch.ones(b.shape[1], dtype=torch.bool, device=base.device)
        for (a, v), vec in vecs.items():
            boost = boost + lam_dict[(a, v)] * vec
            joint_mask = joint_mask & (vec > 0)
        tp = torch.topk(b + boost, KTOP, dim=1).indices
        joint_hit[i:i + bsz] = (tp == tgt_t[i:i + bsz].unsqueeze(1)).any(1).cpu().numpy()
        joint_sat[i:i + bsz] = joint_mask[tp].float().mean(1).cpu().numpy()
        pa = {}
        for (a, v), vec in vecs.items():
            s = (vec[tp] > 0).float().mean(1)
            per_attr[f"{a}:{v}"][i:i + bsz] = s.cpu().numpy()
            pa[(a, v)] = s
        worst_sat[i:i + bsz] = torch.stack([pa[k] for k in vecs], 0).min(0).values.cpu().numpy()
    return {"joint_hit": joint_hit, "joint_sat": joint_sat, "worst_attr_sat": worst_sat,
            "per_attr_sat": per_attr}


@torch.no_grad()
def blambda_curve(base, targets, attrs, mv, lambda_full_type, s_grid, batch=4096):
    """B-lambda composed sweep: lambda_a = s * lambda_full_type[a] over s_grid. Returns per-s
    per-example joint_hit (nS,N) + population worst_attr_sat/joint_sat curves (nS,)."""
    nS = len(s_grid)
    n = base.shape[0]
    joint_hit = np.zeros((nS, n), dtype=np.float32)
    worst_curve = np.zeros(nS); joint_curve = np.zeros(nS)
    for si, s in enumerate(s_grid):
        lam = {(a, v): s * lambda_full_type[a] for a, v in attrs}
        r = eval_fixed_lambda(base, targets, attrs, mv, lam, batch=batch)
        joint_hit[si] = r["joint_hit"]
        worst_curve[si] = r["worst_attr_sat"].mean()
        joint_curve[si] = r["joint_sat"].mean()
    return {"joint_hit": joint_hit, "worst_curve": worst_curve, "joint_curve": joint_curve}


@torch.no_grad()
def closed_loop_lambda(base_ctrl, attrs, mv, lambda_full_type, target, warm_start,
                       tol=0.02, max_iter=20, k_mult=0.5):
    """Proportional-control coordinate update to drive EACH attribute's satisfaction to `target`
    on the control sample. Identical rule to Phase 1 C2': lam_a += k_mult*lambda_full[a]*(target-
    achieved_a). warm_start: {(a,v): lambda0}. Returns (lam_dict, converged, achieved_dict)."""
    lam = dict(warm_start)
    converged = False
    achieved = {}
    for _ in range(max_iter):
        means = per_attr_sat_means(base_ctrl, attrs, mv, lam)
        achieved = means
        errs = {k: target - means[k] for k in lam}
        if all(abs(e) <= tol for e in errs.values()):
            converged = True
            break
        for k in lam:
            lam[k] = lam[k] + k_mult * lambda_full_type[k[0]] * errs[k]
    return lam, converged, achieved
