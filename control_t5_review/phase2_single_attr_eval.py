"""Phase 2: Items 1, 2, 4, and 7 — Single-Attribute Evaluation Across All 3 Datasets.

Computes on Music4All-Onion (SASRec), Amazon Beauty (item-kNN), and Steam (SASRec):
  - Fidelity anchor verification against frozen calibration errors (2.0384 / 4.0002 / 6.6233 pp)
  - Item 1: Per-user |sat_u - tau| MAE, quantiles (P25/P50/P75/P90/P95), % within +/-10pp
            for both positive {20,40,60,80}% and avoidance {5,10,20}% panels
  - Item 2: Exact Quota Allocation (top round(tau*k) matching + top (k-round(tau*k)) non-matching)
            AND Exact Full-Catalog Steck-2018 Greedy KL Re-ranking (at gamma=0.50, gamma=0.95,
            and VAL-calibrated gamma* matching target satisfaction tau), with user-level bootstrap CIs
            comparing HR@10 at matched satisfaction
  - Item 4: HR@10 / consistency with unsteered behavior split separately by whether held-out target
            i_u* matches vs does not match the requested attribute
  - Item 7: Separate timing of OFFLINE fitting (VAL sweep + isotonic fit) vs ONLINE single-request
            serving latency (batch=1, 200 timed requests after 20 warmups, COLD & WARM)

Saves per-dataset outputs:
  outputs/phase2_m4a.json
  outputs/phase2_steam.json
  outputs/phase2_amazon.json
"""
import os
import sys
import json
import time
import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression

from local_bootstrap import (
    init_paths, json_default, user_level_block_bootstrap, ci95_and_p, holm_adjust,
    REPO_ROOT, OUT_DIR,
)

init_paths()

KTOP = 10
POS_TARGETS = [0.20, 0.40, 0.60, 0.80]
AVOID_TARGETS = [0.05, 0.10, 0.20]
STECK_ALPHA = 0.01
STECK_GAMMA_GRID = np.linspace(0.0, 0.99, 25)  # for VAL-calibrated Steck gamma*


# -------------------------------------------------------------------------
# Exact Full-Catalog Steck-2018 Greedy KL Re-ranking (GPU-vectorized)
# -------------------------------------------------------------------------
@torch.no_grad()
def steck_greedy_binary_gpu(pos_scores, pos_ids, neg_scores, neg_ids, target_p, gamma, alpha=STECK_ALPHA):
    """Exact full-catalog Steck (RecSys 2018) greedy re-ranking for a binary attribute.

    Theorem: Because all remaining matching items yield identical q(S U {i}) (hence identical KL),
    the highest-scoring remaining matching item strictly dominates all other remaining matching items;
    likewise for non-matching items. Thus the exact full-catalog greedy slate depends ONLY on the
    top-K matching items (pos_scores, pos_ids) and top-K non-matching items (neg_scores, neg_ids).

    Scores are min-max normalized per user over the 2K candidate pool to [0, 1] so gamma in [0, 1]
    is scale-invariant across SASRec logits and item-kNN cosine scores.

    Returns: chosen_ids (B, K), chosen_is_match (B, K) float32
    """
    B, K = pos_scores.shape
    device = pos_scores.device
    eps = 1e-12

    # Per-user min-max normalization over valid (finite) candidate scores in the 2K pool
    both = torch.cat([pos_scores, neg_scores], dim=1)
    finite = torch.isfinite(both)
    s_max = torch.where(finite, both, torch.full_like(both, -1e30)).max(dim=1, keepdim=True).values
    s_min = torch.where(finite, both, torch.full_like(both, 1e30)).min(dim=1, keepdim=True).values
    span = (s_max - s_min).clamp(min=1e-8)

    ps_norm = torch.where(torch.isfinite(pos_scores), (pos_scores - s_min) / span, torch.full_like(pos_scores, -1e9))
    ns_norm = torch.where(torch.isfinite(neg_scores), (neg_scores - s_min) / span, torch.full_like(neg_scores, -1e9))

    p1 = float(target_p)
    p0 = 1.0 - p1
    p1_t = torch.tensor(p1, device=device, dtype=torch.float32)
    p0_t = torch.tensor(p0, device=device, dtype=torch.float32)

    p_ptr = torch.zeros(B, dtype=torch.long, device=device)
    n_ptr = torch.zeros(B, dtype=torch.long, device=device)
    chosen_ids = torch.empty((B, K), dtype=torch.long, device=device)
    chosen_match = torch.empty((B, K), dtype=torch.float32, device=device)
    row_idx = torch.arange(B, device=device)

    def kl_binary(q1):
        # Steck smoothed q_tilde = (1 - alpha) * q + alpha * p
        qt1 = ((1.0 - alpha) * q1 + alpha * p1_t).clamp(min=eps)
        qt0 = ((1.0 - alpha) * (1.0 - q1) + alpha * p0_t).clamp(min=eps)
        kl = torch.zeros_like(q1)
        if p1 > 0.0:
            kl = kl + p1_t * torch.log(p1_t / qt1)
        if p0 > 0.0:
            kl = kl + p0_t * torch.log(p0_t / qt0)
        return kl

    for step in range(1, K + 1):
        # Current best remaining matching and non-matching normalized score
        p_idx = p_ptr.clamp(max=K - 1)
        n_idx = n_ptr.clamp(max=K - 1)
        s_pos = ps_norm[row_idx, p_idx]
        s_neg = ns_norm[row_idx, n_idx]

        # If adding a matching item: total matching count becomes p_ptr + 1 out of `step`
        q1_if_pos = (p_ptr.float() + 1.0) / float(step)
        q1_if_neg = p_ptr.float() / float(step)

        obj_pos = (1.0 - gamma) * s_pos - gamma * kl_binary(q1_if_pos)
        obj_neg = (1.0 - gamma) * s_neg - gamma * kl_binary(q1_if_neg)

        # Mask out exhausted side (should never happen for step <= K with K candidates each)
        obj_pos = torch.where(p_ptr < K, obj_pos, torch.full_like(obj_pos, -1e9))
        obj_neg = torch.where(n_ptr < K, obj_neg, torch.full_like(obj_neg, -1e9))

        pick_pos = obj_pos >= obj_neg
        ids_step = torch.where(pick_pos, pos_ids[row_idx, p_idx], neg_ids[row_idx, n_idx])
        chosen_ids[:, step - 1] = ids_step
        chosen_match[:, step - 1] = pick_pos.float()

        p_ptr = p_ptr + pick_pos.long()
        n_ptr = n_ptr + (~pick_pos).long()

    return chosen_ids, chosen_match


def summarize_per_user_and_splits(sat_u, hit_u, target, tgt_is_match):
    """Computes Item 1 (population & per-user calibration) + Item 4 (overall / target-match / target-miss HR@10)."""
    sat_u = np.asarray(sat_u, dtype=np.float64)
    hit_u = np.asarray(hit_u, dtype=np.float64)
    tgt_is_match = np.asarray(tgt_is_match, dtype=bool)

    pop_sat = float(sat_u.mean()) * 100.0
    pop_ce = abs(float(sat_u.mean()) - target) * 100.0
    abs_err_pp = np.abs(sat_u - target) * 100.0
    q25, q50, q75, q90, q95 = np.percentile(abs_err_pp, [25, 50, 75, 90, 95])
    within_10 = float(np.mean(abs_err_pp <= 10.0 + 1e-7)) * 100.0

    n_on = int(tgt_is_match.sum())
    n_off = int((~tgt_is_match).sum())
    hr_all = float(hit_u.mean()) * 100.0
    hr_on = float(hit_u[tgt_is_match].mean()) * 100.0 if n_on > 0 else None
    hr_off = float(hit_u[~tgt_is_match].mean()) * 100.0 if n_off > 0 else None

    return {
        "pop_achieved_pct": pop_sat,
        "pop_ce_pp": pop_ce,
        "per_user_mae_pp": float(abs_err_pp.mean()),
        "per_user_q25_pp": float(q25),
        "per_user_median_pp": float(q50),
        "per_user_q75_pp": float(q75),
        "per_user_q90_pp": float(q90),
        "per_user_q95_pp": float(q95),
        "per_user_within_10pp_pct": within_10,
        "hr10_overall_pct": hr_all,
        "hr10_target_matches_pct": hr_on,
        "hr10_target_misses_pct": hr_off,
        "n_target_matches": n_on,
        "n_target_misses": n_off,
    }


def aggregate_panel_metrics(per_val_dict, targets):
    """Averages metrics across all panel values for each target, and overall."""
    by_target = {}
    all_rows = []
    for t in targets:
        ts = str(t)
        rows = [per_val_dict[rid][ts] for rid in per_val_dict]
        all_rows.extend(rows)
        by_target[ts] = _mean_rows(rows)
    return {"overall": _mean_rows(all_rows), "by_target": by_target}


def _mean_rows(rows):
    keys = [
        "pop_achieved_pct", "pop_ce_pp", "per_user_mae_pp",
        "per_user_q25_pp", "per_user_median_pp", "per_user_q75_pp",
        "per_user_q90_pp", "per_user_q95_pp", "per_user_within_10pp_pct",
        "hr10_overall_pct",
    ]
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    # Weighted mean across requests for on-target / off-target (and also unweighted macro mean)
    on_vals = [r["hr10_target_matches_pct"] for r in rows if r["hr10_target_matches_pct"] is not None]
    off_vals = [r["hr10_target_misses_pct"] for r in rows if r["hr10_target_misses_pct"] is not None]
    out["hr10_target_matches_macro_pct"] = float(np.mean(on_vals)) if on_vals else None
    out["hr10_target_misses_macro_pct"] = float(np.mean(off_vals)) if off_vals else None
    tot_on = sum(r["n_target_matches"] for r in rows)
    tot_off = sum(r["n_target_misses"] for r in rows)
    out["hr10_target_matches_weighted_pct"] = (
        float(sum(r["hr10_target_matches_pct"] * r["n_target_matches"] for r in rows if r["hr10_target_matches_pct"] is not None) / tot_on)
        if tot_on > 0 else None
    )
    out["hr10_target_misses_weighted_pct"] = (
        float(sum(r["hr10_target_misses_pct"] * r["n_target_misses"] for r in rows if r["hr10_target_misses_pct"] is not None) / tot_off)
        if tot_off > 0 else None
    )
    return out


# -------------------------------------------------------------------------
# Generic Dataset Runner (works for M4A SASRec, Amazon item-kNN, Steam SASRec)
# -------------------------------------------------------------------------
@torch.no_grad()
def evaluate_dataset(
    name,
    score_batch_fn,      # (split_name, start, end) -> (base_scores (B, N+1) on GPU, tgt (B,) on GPU)
    n_val, n_test,
    eval_batch,
    reqs,                # list of {'id': str, 'atype': str, 'aval': str, 'vec': GPU tensor (N+1,)}
    lam_full_by_type,
    pos_grid_n,
    bidir_grid_n,
    bidir_pos_mult,
    frozen_pos_ce_anchor,
    frozen_avoid_ce_anchor,
    single_req_cold_fn,  # () -> base_scores (1, N+1) on GPU (runs backbone forward for 1 user)
    device,
):
    t_ds = time.time()
    print(f"\n================ PHASE 2: {name} (VAL={n_val}, TEST={n_test}) ================", flush=True)
    n_reqs = len(reqs)

    # ---------------------------------------------------------------------
    # STEP 1: OFFLINE FITTING (TIMED for Item 7!)
    # ---------------------------------------------------------------------
    # 1a. Positive calibrator VAL sweep + isotonic fit
    pos_grids = {
        r["id"]: np.linspace(0.0, lam_full_by_type[r["atype"]] * 1.3, pos_grid_n)
        for r in reqs
    }
    bidir_grids = {
        r["id"]: np.linspace(-1.0 * lam_full_by_type[r["atype"]], lam_full_by_type[r["atype"]] * bidir_pos_mult, bidir_grid_n)
        for r in reqs
    }

    # Pre-allocate accumulators on GPU for VAL sweep (positive, bidirectional, and Steck gamma*)
    pos_val_sat = {r["id"]: torch.zeros(pos_grid_n, device=device) for r in reqs}
    bidir_val_sat = {r["id"]: torch.zeros(bidir_grid_n, device=device) for r in reqs}
    steck_val_sat = {
        (r["id"], t): torch.zeros(len(STECK_GAMMA_GRID), device=device)
        for r in reqs for t in POS_TARGETS
    }

    # Time positive VAL sweep separately from bidirectional and Steck
    torch.cuda.synchronize()
    t_pos_sweep_start = time.perf_counter()
    for start in range(0, n_val, eval_batch):
        end = min(n_val, start + eval_batch)
        base, _ = score_batch_fn("val", start, end)
        for r in reqs:
            vec = r["vec"]
            rid = r["id"]
            grid = pos_grids[rid]
            for li, lam in enumerate(grid):
                tp = torch.topk(base + float(lam) * vec, KTOP, dim=1).indices
                pos_val_sat[rid][li] += (vec[tp] > 0).float().mean(1).sum()
        del base
    torch.cuda.synchronize()
    t_pos_sweep_sec = time.perf_counter() - t_pos_sweep_start

    # Fit positive isotonic calibrators (timed)
    t_iso_start = time.perf_counter()
    pos_calibrators = {}
    pos_chosen_lam = {}
    for r in reqs:
        rid = r["id"]
        sat = (pos_val_sat[rid] / n_val).cpu().numpy()
        grid = pos_grids[rid]
        order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds="clip", increasing=True)
        iso.fit(sat[order], grid[order])
        pos_calibrators[rid] = iso
        pos_chosen_lam[rid] = [float(iso.predict([t])[0]) for t in POS_TARGETS]
    t_pos_iso_fit_sec = time.perf_counter() - t_iso_start

    # Time bidirectional VAL sweep + isotonic fit AND Steck gamma* VAL sweep in separate cleanly timed blocks
    torch.cuda.synchronize()
    t_bidir_sweep_start = time.perf_counter()
    for start in range(0, n_val, eval_batch):
        end = min(n_val, start + eval_batch)
        base, _ = score_batch_fn("val", start, end)
        for r in reqs:
            vec = r["vec"]
            rid = r["id"]
            grid = bidir_grids[rid]
            for li, lam in enumerate(grid):
                tp = torch.topk(base + float(lam) * vec, KTOP, dim=1).indices
                bidir_val_sat[rid][li] += (vec[tp] > 0).float().mean(1).sum()
        del base
    torch.cuda.synchronize()
    t_bidir_sweep_sec = time.perf_counter() - t_bidir_sweep_start

    t_biso_start = time.perf_counter()
    bidir_calibrators = {}
    avoid_chosen_lam = {}
    bidir_pos_chosen_lam = {}
    for r in reqs:
        rid = r["id"]
        sat = (bidir_val_sat[rid] / n_val).cpu().numpy()
        grid = bidir_grids[rid]
        order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds="clip", increasing=True)
        iso.fit(sat[order], grid[order])
        bidir_calibrators[rid] = iso
        avoid_chosen_lam[rid] = [float(iso.predict([t])[0]) for t in AVOID_TARGETS]
        bidir_pos_chosen_lam[rid] = [float(iso.predict([t])[0]) for t in POS_TARGETS]
    t_bidir_iso_fit_sec = time.perf_counter() - t_biso_start

    # Steck gamma* VAL sweep (fit per-value gamma* on VAL so Steck matches target tau in population mean)
    torch.cuda.synchronize()
    t_steck_val_start = time.perf_counter()
    for start in range(0, n_val, eval_batch):
        end = min(n_val, start + eval_batch)
        base, _ = score_batch_fn("val", start, end)
        for r in reqs:
            vec = r["vec"]
            rid = r["id"]
            is_match = (vec > 0)
            pos_s, pos_i = torch.topk(base.masked_fill(~is_match, -1e30), KTOP, dim=1)
            neg_s, neg_i = torch.topk(base.masked_fill(is_match, -1e30), KTOP, dim=1)
            for t in POS_TARGETS:
                acc = steck_val_sat[(rid, t)]
                for gi, g in enumerate(STECK_GAMMA_GRID):
                    _, cm = steck_greedy_binary_gpu(pos_s, pos_i, neg_s, neg_i, t, float(g))
                    acc[gi] += cm.mean(1).sum()
        del base
    torch.cuda.synchronize()
    t_steck_val_sec = time.perf_counter() - t_steck_val_start

    steck_best_gamma = {}
    for r in reqs:
        rid = r["id"]
        steck_best_gamma[rid] = {}
        for t in POS_TARGETS:
            sat_curve = (steck_val_sat[(rid, t)] / n_val).cpu().numpy()
            bi = int(np.argmin(np.abs(sat_curve - t)))
            steck_best_gamma[rid][str(t)] = float(STECK_GAMMA_GRID[bi])

    print(
        f"[{name}] Offline fitting timed: pos_sweep={t_pos_sweep_sec:.2f}s + iso={t_pos_iso_fit_sec*1000:.2f}ms | "
        f"bidir_sweep={t_bidir_sweep_sec:.2f}s + iso={t_bidir_iso_fit_sec*1000:.2f}ms | "
        f"steck_val={t_steck_val_sec:.2f}s",
        flush=True,
    )

    # ---------------------------------------------------------------------
    # STEP 2: UNIFIED TEST PASS (Items 1, 2, 4)
    # ---------------------------------------------------------------------
    # Allocate per-user arrays on CPU for all methods to support exact quantiles + user-level bootstrap
    methods_pos = ["calibrator_pos", "calibrator_bidir", "quota", "steck_g050", "steck_g095", "steck_val_cal"]
    methods_avoid = ["calibrator_avoid", "quota_avoid", "steck_avoid_g095"]

    unsteered_hit = np.zeros(n_test, dtype=np.float32)
    unsteered_sat = {r["id"]: np.zeros(n_test, dtype=np.float32) for r in reqs}
    tgt_match_map = {r["id"]: np.zeros(n_test, dtype=bool) for r in reqs}

    pos_sat_u = {m: {r["id"]: np.zeros((len(POS_TARGETS), n_test), dtype=np.float32) for r in reqs} for m in methods_pos}
    pos_hit_u = {m: {r["id"]: np.zeros((len(POS_TARGETS), n_test), dtype=np.float32) for r in reqs} for m in methods_pos}

    avoid_sat_u = {m: {r["id"]: np.zeros((len(AVOID_TARGETS), n_test), dtype=np.float32) for r in reqs} for m in methods_avoid}
    avoid_hit_u = {m: {r["id"]: np.zeros((len(AVOID_TARGETS), n_test), dtype=np.float32) for r in reqs} for m in methods_avoid}

    t_test_start = time.perf_counter()
    for start in range(0, n_test, eval_batch):
        end = min(n_test, start + eval_batch)
        bsz = end - start
        base, tgt = score_batch_fn("test", start, end)
        tgt_u = tgt.unsqueeze(1)

        # Unsteered top-K
        tp0 = torch.topk(base, KTOP, dim=1).indices
        unsteered_hit[start:end] = (tp0 == tgt_u).any(1).float().cpu().numpy()

        for r in reqs:
            rid = r["id"]
            vec = r["vec"]
            is_match = (vec > 0)
            unsteered_sat[rid][start:end] = is_match[tp0].float().mean(1).cpu().numpy()
            tgt_match_map[rid][start:end] = is_match[tgt].cpu().numpy()

            # Pre-fetch top-K matching & top-K non-matching ONCE per (batch, value) -> serves Quota & Steck!
            pos_s, pos_i = torch.topk(base.masked_fill(~is_match, -1e30), KTOP, dim=1)
            neg_s, neg_i = torch.topk(base.masked_fill(is_match, -1e30), KTOP, dim=1)
            pos_hit_cum = (pos_i == tgt_u)  # (B, K)
            neg_hit_cum = (neg_i == tgt_u)  # (B, K)

            # --- Positive targets {0.20, 0.40, 0.60, 0.80} ---
            for ti, t in enumerate(POS_TARGETS):
                # 1. Calibrator (positive)
                lam_p = pos_chosen_lam[rid][ti]
                tp = torch.topk(base + lam_p * vec, KTOP, dim=1).indices
                pos_sat_u["calibrator_pos"][rid][ti, start:end] = is_match[tp].float().mean(1).cpu().numpy()
                pos_hit_u["calibrator_pos"][rid][ti, start:end] = (tp == tgt_u).any(1).float().cpu().numpy()

                # 2. Calibrator (bidirectional, so sub-base-rate targets can be reached!)
                lam_b = bidir_pos_chosen_lam[rid][ti]
                tp_b = torch.topk(base + lam_b * vec, KTOP, dim=1).indices
                pos_sat_u["calibrator_bidir"][rid][ti, start:end] = is_match[tp_b].float().mean(1).cpu().numpy()
                pos_hit_u["calibrator_bidir"][rid][ti, start:end] = (tp_b == tgt_u).any(1).float().cpu().numpy()

                # 3. Exact Quota Allocation: top q matching + top (K-q) non-matching
                q = int(round(t * KTOP))
                q_ids = torch.cat([pos_i[:, :q], neg_i[:, :KTOP - q]], dim=1)
                pos_sat_u["quota"][rid][ti, start:end] = is_match[q_ids].float().mean(1).cpu().numpy()
                pos_hit_u["quota"][rid][ti, start:end] = (q_ids == tgt_u).any(1).float().cpu().numpy()

                # 4. Steck-2018 Greedy (gamma=0.50, gamma=0.95, and VAL-calibrated gamma*)
                for mname, gam in [
                    ("steck_g050", 0.50),
                    ("steck_g095", 0.95),
                    ("steck_val_cal", steck_best_gamma[rid][str(t)]),
                ]:
                    s_ids, s_m = steck_greedy_binary_gpu(pos_s, pos_i, neg_s, neg_i, t, gam)
                    pos_sat_u[mname][rid][ti, start:end] = s_m.mean(1).cpu().numpy()
                    pos_hit_u[mname][rid][ti, start:end] = (s_ids == tgt_u).any(1).float().cpu().numpy()

            # --- Avoidance targets {0.05, 0.10, 0.20} ---
            for ti, t in enumerate(AVOID_TARGETS):
                # 1. Bidirectional calibrator
                lam_a = avoid_chosen_lam[rid][ti]
                tp_a = torch.topk(base + lam_a * vec, KTOP, dim=1).indices
                avoid_sat_u["calibrator_avoid"][rid][ti, start:end] = is_match[tp_a].float().mean(1).cpu().numpy()
                avoid_hit_u["calibrator_avoid"][rid][ti, start:end] = (tp_a == tgt_u).any(1).float().cpu().numpy()

                # 2. Quota allocation (for t=0.05, round(0.5)=0 slots; t=0.10 -> 1; t=0.20 -> 2)
                q = int(round(t * KTOP))
                q_ids = torch.cat([pos_i[:, :q], neg_i[:, :KTOP - q]], dim=1) if q > 0 else neg_i[:, :KTOP]
                avoid_sat_u["quota_avoid"][rid][ti, start:end] = is_match[q_ids].float().mean(1).cpu().numpy()
                avoid_hit_u["quota_avoid"][rid][ti, start:end] = (q_ids == tgt_u).any(1).float().cpu().numpy()

                # 3. Steck avoidance (gamma=0.95)
                s_ids, s_m = steck_greedy_binary_gpu(pos_s, pos_i, neg_s, neg_i, t, 0.95)
                avoid_sat_u["steck_avoid_g095"][rid][ti, start:end] = s_m.mean(1).cpu().numpy()
                avoid_hit_u["steck_avoid_g095"][rid][ti, start:end] = (s_ids == tgt_u).any(1).float().cpu().numpy()

        del base

    print(f"[{name}] Unified TEST pass done in {time.perf_counter() - t_test_start:.1f}s", flush=True)

    # ---------------------------------------------------------------------
    # STEP 3: SUMMARIZE METRICS + FIDELITY CHECK + USER-LEVEL BOOTSTRAP CIs
    # ---------------------------------------------------------------------
    pos_tables = {m: {} for m in methods_pos}
    for m in methods_pos:
        for r in reqs:
            rid = r["id"]
            pos_tables[m][rid] = {
                str(t): summarize_per_user_and_splits(
                    pos_sat_u[m][rid][ti], pos_hit_u[m][rid][ti], t, tgt_match_map[rid]
                )
                for ti, t in enumerate(POS_TARGETS)
            }

    avoid_tables = {m: {} for m in methods_avoid}
    for m in methods_avoid:
        for r in reqs:
            rid = r["id"]
            avoid_tables[m][rid] = {
                str(t): summarize_per_user_and_splits(
                    avoid_sat_u[m][rid][ti], avoid_hit_u[m][rid][ti], t, tgt_match_map[rid]
                )
                for ti, t in enumerate(AVOID_TARGETS)
            }

    # Unsteered split summary (baseline reference for Item 4)
    unsteered_by_val = {}
    for r in reqs:
        rid = r["id"]
        tm = tgt_match_map[rid]
        unsteered_by_val[rid] = {
            "base_rate_pct": float(unsteered_sat[rid].mean()) * 100.0,
            "hr10_overall_pct": float(unsteered_hit.mean()) * 100.0,
            "hr10_target_matches_pct": float(unsteered_hit[tm].mean()) * 100.0 if tm.sum() > 0 else None,
            "hr10_target_misses_pct": float(unsteered_hit[~tm].mean()) * 100.0 if (~tm).sum() > 0 else None,
            "n_target_matches": int(tm.sum()),
            "n_target_misses": int((~tm).sum()),
        }

    pos_summaries = {m: aggregate_panel_metrics(pos_tables[m], POS_TARGETS) for m in methods_pos}
    avoid_summaries = {m: aggregate_panel_metrics(avoid_tables[m], AVOID_TARGETS) for m in methods_avoid}

    # Check fidelity anchors!
    rep_pos_ce = pos_summaries["calibrator_pos"]["overall"]["pop_ce_pp"]
    rep_avoid_ce = avoid_summaries["calibrator_avoid"]["overall"]["pop_ce_pp"]
    fid_pos_ok = abs(rep_pos_ce - frozen_pos_ce_anchor) <= 0.05
    fid_avoid_ok = abs(rep_avoid_ce - frozen_avoid_ce_anchor) <= 0.05
    print(
        f"[{name}] FIDELITY CHECK: pos CE={rep_pos_ce:.4f}pp (frozen {frozen_pos_ce_anchor:.4f}pp, ok={fid_pos_ok}) | "
        f"avoid CE={rep_avoid_ce:.4f}pp (frozen {frozen_avoid_ce_anchor:.4f}pp, ok={fid_avoid_ok})",
        flush=True,
    )

    # User-level bootstrap CIs comparing Calibrator vs Quota and Calibrator vs Steck at each target
    # Also compute on the "reachable" subset (where natural base_rate <= target) so comparison isn't
    # distorted by positive-only floor cells!
    paired_comparisons = {}
    for comp_name, m_a, m_b in [
        ("calibrator_pos_minus_quota", "calibrator_pos", "quota"),
        ("calibrator_bidir_minus_quota", "calibrator_bidir", "quota"),
        ("calibrator_pos_minus_steck_val_cal", "calibrator_pos", "steck_val_cal"),
        ("calibrator_bidir_minus_steck_val_cal", "calibrator_bidir", "steck_val_cal"),
        ("calibrator_bidir_minus_steck_g095", "calibrator_bidir", "steck_g095"),
        ("steck_val_cal_minus_quota", "steck_val_cal", "quota"),
    ]:
        by_t = {}
        pvals = []
        t_order = []
        for ti, t in enumerate(POS_TARGETS):
            # All panel values
            D_all = np.stack([pos_hit_u[m_a][r["id"]][ti] - pos_hit_u[m_b][r["id"]][ti] for r in reqs], axis=0) * 100.0
            boot = user_level_block_bootstrap(D_all, seed=1997, b=10000)
            lo, hi, p = ci95_and_p(boot)
            # Also track mean achieved satisfaction diff
            sat_diff = float(np.mean([
                (pos_sat_u[m_a][r["id"]][ti].mean() - pos_sat_u[m_b][r["id"]][ti].mean()) * 100.0
                for r in reqs
            ]))
            # Reachable-only subset (base_rate <= target)
            reach_reqs = [r for r in reqs if unsteered_sat[r["id"]].mean() <= t]
            if reach_reqs:
                D_r = np.stack([pos_hit_u[m_a][r["id"]][ti] - pos_hit_u[m_b][r["id"]][ti] for r in reach_reqs], axis=0) * 100.0
                boot_r = user_level_block_bootstrap(D_r, seed=1997, b=10000)
                lo_r, hi_r, p_r = ci95_and_p(boot_r)
                sat_diff_r = float(np.mean([
                    (pos_sat_u[m_a][r["id"]][ti].mean() - pos_sat_u[m_b][r["id"]][ti].mean()) * 100.0
                    for r in reach_reqs
                ]))
                reach_entry = {
                    "n_values": len(reach_reqs),
                    "mean_hr10_diff_pp": float(D_r.mean()),
                    "ci95_pp": [lo_r, hi_r],
                    "p_value": p_r,
                    "mean_sat_diff_pp": sat_diff_r,
                }
            else:
                reach_entry = None

            by_t[str(t)] = {
                "n_values": len(reqs),
                "mean_hr10_diff_pp": float(D_all.mean()),
                "ci95_pp": [lo, hi],
                "p_value": p,
                "mean_sat_diff_pp": sat_diff,
                "reachable_subset": reach_entry,
            }
            pvals.append(p)
            t_order.append(str(t))
        adj = holm_adjust(pvals)
        for ts, ap in zip(t_order, adj):
            by_t[ts]["p_holm"] = ap
        paired_comparisons[comp_name] = by_t

    # ---------------------------------------------------------------------
    # STEP 4: ONLINE SINGLE-REQUEST TIMING (Item 7: batch=1, 200 timed after 20 warmups)
    # ---------------------------------------------------------------------
    rep_req = reqs[0]
    rep_vec = rep_req["vec"]
    rep_mask = (rep_vec > 0)
    rep_iso = pos_calibrators[rep_req["id"]]
    rep_lam = pos_chosen_lam[rep_req["id"]][2]  # 60% target
    cached_base_1 = single_req_cold_fn()

    def bench_fn(fn, n_warm=20, n_timed=200):
        for _ in range(n_warm):
            fn()
        torch.cuda.synchronize()
        times_ms = []
        for _ in range(n_timed):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(times_ms)
        return {
            "median_ms": float(np.median(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "mean_ms": float(np.mean(arr)),
        }

    online_timing = {
        "hardware": torch.cuda.get_device_name(0),
        "calibrator_cold": bench_fn(lambda: torch.topk(single_req_cold_fn() + float(rep_iso.predict([0.60])[0]) * rep_vec, KTOP, dim=1)),
        "calibrator_warm": bench_fn(lambda: torch.topk(cached_base_1 + float(rep_iso.predict([0.60])[0]) * rep_vec, KTOP, dim=1)),
        "quota_warm": bench_fn(lambda: (
            torch.topk(cached_base_1.masked_fill(~rep_mask, -1e30), 6, dim=1),
            torch.topk(cached_base_1.masked_fill(rep_mask, -1e30), 4, dim=1),
        )),
        "steck_warm": bench_fn(lambda: steck_greedy_binary_gpu(
            *torch.topk(cached_base_1.masked_fill(~rep_mask, -1e30), KTOP, dim=1),
            *torch.topk(cached_base_1.masked_fill(rep_mask, -1e30), KTOP, dim=1),
            0.60, 0.95,
        )),
    }

    offline_timing = {
        "hardware": torch.cuda.get_device_name(0),
        "n_val": n_val,
        "n_panel_values": n_reqs,
        "pos_grid_n": pos_grid_n,
        "bidir_grid_n": bidir_grid_n,
        "positive_val_sweep_sec": t_pos_sweep_sec,
        "positive_isotonic_fit_ms": t_pos_iso_fit_sec * 1000.0,
        "positive_total_offline_fit_sec": t_pos_sweep_sec + t_pos_iso_fit_sec,
        "bidirectional_val_sweep_sec": t_bidir_sweep_sec,
        "bidirectional_isotonic_fit_ms": t_bidir_iso_fit_sec * 1000.0,
        "bidirectional_total_offline_fit_sec": t_bidir_sweep_sec + t_bidir_iso_fit_sec,
        "steck_gamma_val_sweep_sec": t_steck_val_sec,
    }

    result = {
        "dataset": name,
        "n_val": n_val,
        "n_test": n_test,
        "n_panel_values": n_reqs,
        "unsteered_hr10_pct": float(unsteered_hit.mean()) * 100.0,
        "fidelity": {
            "pos_ce_pp": rep_pos_ce, "frozen_pos_ce_pp": frozen_pos_ce_anchor, "pos_ok": fid_pos_ok,
            "avoid_ce_pp": rep_avoid_ce, "frozen_avoid_ce_pp": frozen_avoid_ce_anchor, "avoid_ok": fid_avoid_ok,
        },
        "pos_summaries": pos_summaries,
        "avoid_summaries": avoid_summaries,
        "paired_comparisons_pos": paired_comparisons,
        "offline_timing": offline_timing,
        "online_timing": online_timing,
        "unsteered_by_val": unsteered_by_val,
        "pos_per_val": pos_tables,
        "avoid_per_val": avoid_tables,
        "elapsed_total_sec": time.time() - t_ds,
    }

    out_path = os.path.join(OUT_DIR, f"phase2_{name}.json")
    json.dump(result, open(out_path, "w"), indent=2, default=json_default)
    print(f"[{name}] SAVED {out_path} in {result['elapsed_total_sec']:.1f}s", flush=True)
    # Print compact headline summary
    for m in methods_pos:
        ov = pos_summaries[m]["overall"]
        print(
            f"  POS {m:18s}: popCE={ov['pop_ce_pp']:5.2f}pp | perUserMAE={ov['per_user_mae_pp']:5.2f}pp | "
            f"med={ov['per_user_median_pp']:4.1f}pp | <=10pp={ov['per_user_within_10pp_pct']:5.1f}% | "
            f"HR10={ov['hr10_overall_pct']:5.2f}% (on={ov['hr10_target_matches_weighted_pct']:5.2f}%, off={ov['hr10_target_misses_weighted_pct']:5.2f}%)",
            flush=True,
        )
    return result


# -------------------------------------------------------------------------
# Dataset-specific loaders
# -------------------------------------------------------------------------
def run_m4a(device):
    sys.path.insert(0, os.path.join(REPO_ROOT, "control_t1", "stage1_baselines"))
    sys.path.insert(0, os.path.join(REPO_ROOT, "thesis_phase1", "w1_baselines"))
    import common as C1
    from legacy_io.loaders import load_meta, load_split
    from train_plain_sasrec import to_tensors

    n_items = load_meta()["n_items"]
    stage1 = json.load(open(os.path.join(REPO_ROOT, "control_t1/outputs/stage1_results.json")))
    lam_full = stage1["lambda_full_by_type"]
    lookups, panel, name2idx = C1.load_attribute_data(device)
    mv, _ = C1.build_match_vectors(lookups, panel, name2idx, device)
    model = C1.load_frozen_backbone(device, n_items)

    va_seq, va_tgt = to_tensors(load_split("val"))
    te_seq, te_tgt = to_tensors(load_split("test"))

    @torch.no_grad()
    def score_batch(split_name, start, end):
        seq = (va_seq if split_name == "val" else te_seq)[start:end].to(device)
        tgt = (va_tgt if split_name == "val" else te_tgt)[start:end].to(device)
        logits = model(seq)
        logits[:, 0] = -1e30
        return logits, tgt

    @torch.no_grad()
    def single_cold():
        logits = model(te_seq[0:1].to(device))
        logits[:, 0] = -1e30
        return logits

    reqs = [
        {"id": r["id"], "atype": r["attrs"][0][0], "aval": r["attrs"][0][1], "vec": mv[r["attrs"][0]]}
        for r in C1.SINGLE_REQUESTS
    ]
    return evaluate_dataset(
        name="m4a",
        score_batch_fn=score_batch,
        n_val=len(va_seq), n_test=len(te_seq),
        eval_batch=1024,
        reqs=reqs,
        lam_full_by_type=lam_full,
        pos_grid_n=20,
        bidir_grid_n=30,
        bidir_pos_mult=1.3,
        frozen_pos_ce_anchor=2.0384,
        frozen_avoid_ce_anchor=0.973,
        single_req_cold_fn=single_cold,
        device=device,
    )


def run_steam(device):
    sys.path.insert(0, os.path.join(REPO_ROOT, "control_t3", "stage2_steam"))
    sys.path.insert(0, os.path.join(REPO_ROOT, "control_t2", "s2_amazon"))
    import common_steam as CS

    backbone, sel, n_items1 = CS.load_selected_backbone(device)
    lookups, lmeta = CS.load_lookups()
    mv, _ = CS.build_match_vectors(lookups, lmeta, device)
    sreqs = CS.single_requests(lmeta)
    sd2a_gate = json.load(open(os.path.join(REPO_ROOT, "control_t3/outputs/gate_sd2a_results.json")))
    lam_full = sd2a_gate["lambda_full_per_type"]

    va_seqs, va_tgt = CS.sample_split("val", CS.N_VAL)
    te_seqs, te_tgt = CS.sample_split("test", CS.N_TEST)

    @torch.no_grad()
    def score_batch(split_name, start, end):
        seqs = (va_seqs if split_name == "val" else te_seqs)[start:end]
        tgt = torch.as_tensor((va_tgt if split_name == "val" else te_tgt)[start:end], device=device)
        return backbone.scores_dense(seqs), tgt

    @torch.no_grad()
    def single_cold():
        return backbone.scores_dense(te_seqs[0:1])

    reqs = [
        {"id": r["id"], "atype": r["attrs"][0][0], "aval": r["attrs"][0][1], "vec": mv[r["attrs"][0]]}
        for r in sreqs
    ]
    return evaluate_dataset(
        name="steam",
        score_batch_fn=score_batch,
        n_val=len(va_seqs), n_test=len(te_seqs),
        eval_batch=512,
        reqs=reqs,
        lam_full_by_type=lam_full,
        pos_grid_n=200,
        bidir_grid_n=200,
        bidir_pos_mult=0.3,
        frozen_pos_ce_anchor=6.6233,
        frozen_avoid_ce_anchor=0.515,
        single_req_cold_fn=single_cold,
        device=device,
    )


def run_amazon(device):
    sys.path.insert(0, os.path.join(REPO_ROOT, "control_t2", "s2_amazon"))
    import common_amz as A

    meta = A.load_meta()
    n_items1 = int(meta["n_items"]) + 1
    lookups, _ = A.load_lookups()
    S = A.build_or_load_S(n_items1)
    backbone = A.ItemKNNBackbone(S, n_items1, device)
    mv, _ = A.build_match_vectors(lookups, device)
    areqs = A.single_requests()
    s2a_gate = json.load(open(os.path.join(REPO_ROOT, "control_t2/outputs/gate_s2a_results.json")))
    lam_full = s2a_gate["lambda_full_per_type"]

    va_seqs, va_tgt = A.sample_split("val", A.N_VAL)
    te_seqs, te_tgt = A.sample_split("test", A.N_TEST)

    @torch.no_grad()
    def score_batch(split_name, start, end):
        seqs = (va_seqs if split_name == "val" else te_seqs)[start:end]
        tgt = torch.as_tensor((va_tgt if split_name == "val" else te_tgt)[start:end], device=device)
        return backbone.scores_dense(seqs), tgt

    @torch.no_grad()
    def single_cold():
        return backbone.scores_dense(te_seqs[0:1])

    reqs = [
        {"id": r["id"], "atype": r["attrs"][0][0], "aval": r["attrs"][0][1], "vec": mv[r["attrs"][0]]}
        for r in areqs
    ]
    return evaluate_dataset(
        name="amazon",
        score_batch_fn=score_batch,
        n_val=len(va_seqs), n_test=len(te_seqs),
        eval_batch=512,
        reqs=reqs,
        lam_full_by_type=lam_full,
        pos_grid_n=200,
        bidir_grid_n=200,
        bidir_pos_mult=0.3,
        frozen_pos_ce_anchor=4.0002,
        frozen_avoid_ce_anchor=1.628,
        single_req_cold_fn=single_cold,
        device=device,
    )


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    which = sys.argv[1:] if len(sys.argv) > 1 else ["m4a", "steam", "amazon"]
    for ds in which:
        if ds == "m4a":
            run_m4a(device)
        elif ds == "steam":
            run_steam(device)
        elif ds == "amazon":
            run_amazon(device)
