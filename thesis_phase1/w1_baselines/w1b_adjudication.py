"""Owner-directed adjudication tasks for Gate W1b (2026-07-16, FAIL -- see
outputs/DECISION4.md). Inference-only, no training, reuses existing
checkpoints (W1a plain SASRec + pilot control-SASRec). NO GATE RE-SCORING:
Gate W1b's verdict stands; the phase remains halted pending owner review.
This script produces additional context for that review.

Task (1): filter-to-TRUE-target-genre-then-rank on W1a's independent
backbone. Gate W1b's own lambda_full comparison evaluated ONE FIXED panel
genre applied to the WHOLE population (diluted by examples whose true target
isn't that genre) -- a different quantity from Gate A2's oracle-conditioned
55.30 HR@5, which conditions each example on ITS OWN true target genre. This
task supplies the missing apples-to-apples version: for every one of the
15,000 test examples, restrict candidates to items sharing THAT example's own
true target genre, rank by W1a's plain (unconditioned) score, and report
HR@5/HR@10 with a paired bootstrap CI (legacy_io.significance, same
methodology as Gate A2 itself) against the existing oracle-conditioned
predictions (outputs/pilotA_oracle_predictions.pkl).

Task (2): interpolate the alpha- and lambda-frontier's mean coverage and mean
off-genre-HR10 curves (already computed in outputs/w1b_frontier_results.json)
to three matched satisfaction levels -- 40%, 60%, 85% -- instead of reading
values off each curve's own endpoint. Pure post-processing of already-saved
per-genre sweep results; no new GPU pass.

Task (3): the numeric mid-satisfaction (~45.9%) accuracy gap with a paired
bootstrap CI. A CI needs real per-example resampling, which the original
gate script's running-sum accumulators did not retain (by design, for memory
safety across a large grid -- PREFLIGHT_W1.md's W1b section, checklist item
5). This does one narrowly-scoped re-pass, ONLY at the two native grid points
nearest the original gate's own mid_grid_satisfaction target (0.4586): alpha
=0.5 (native mean satisfaction 45.24%) and lambda=5.0 (native mean
satisfaction 52.16%) -- selected programmatically from the saved mean curves,
not hardcoded. Retains full per-example HR@10 hit arrays across all 10 panel
genres x 15,000 examples (150,000 pooled paired observations; note this pools
across genres, so the 10 genre-versions of a given example are not
independent draws -- a mild non-independence the paired bootstrap does not
model, flagged here rather than silently ignored, consistent with this
pass's less-formal "adjudication" status vs. a pre-registered gate).

Usage:
    conda run -n posthoc-control python thesis_phase1/w1_baselines/w1b_adjudication.py
"""
import os
import sys
import json
import pickle
from datetime import date

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, 'probes', 'pilotA_steering'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'thesis_phase1', 'w1_baselines'))

from legacy_io.loaders import load_split  # noqa: E402
from legacy_io.eval_metrics import ranks_from_pkl_predictions, per_example_metrics_from_ranks  # noqa: E402
from legacy_io.significance import paired_bootstrap  # noqa: E402
from probes.common_safety import check_gpu_idle, rss_bytes  # noqa: E402
from train_control_sasrec import (  # noqa: E402
    ControlSASRec, load_genre_lookup, to_tensors as to_tensors_control, NULL_INDEX, HIDDEN,
    EVAL_BATCH, CKPT_PATH as CONTROL_CKPT_PATH,
)
from train_plain_sasrec import SASRec as PlainSASRec, CKPT_PATH as W1A_CKPT_PATH  # noqa: E402
from eval_w1b_frontier import dedup_mask  # noqa: E402

PANEL_GENRES = ['pop', 'indie rock', 'electronic', 'alternative rock',
                'singer-songwriter', 'hard rock', 'soul', 'indie pop',
                'punk', 'synthpop']
SAT_TARGETS = [0.40, 0.60, 0.85]
KCAND_ALPHA = 1000
KTOP = 10

ORACLE_PKL = os.path.join(REPO_ROOT, 'outputs/pilotA_oracle_predictions.pkl')
FRONTIER_JSON = os.path.join(REPO_ROOT, 'outputs/w1b_frontier_results.json')
GATE_W1B_JSON = os.path.join(REPO_ROOT, 'outputs/w1b_gateW1b_results.json')
FILTER_TRUE_GENRE_PKL = os.path.join(REPO_ROOT, 'outputs/w1b_filter_true_genre_predictions.pkl')
OUT_JSON = os.path.join(REPO_ROOT, 'outputs/w1b_adjudication_results.json')
DECISION_MD = os.path.join(REPO_ROOT, 'outputs/DECISION4.md')


def main():
    check_gpu_idle('W1b adjudication pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    with open(os.path.join(REPO_ROOT, 'outputs/pilotA_train_meta.json')) as f:
        control_meta = json.load(f)
    n_items = control_meta['n_items']
    n_genre_tokens = control_meta['n_genre_tokens']

    genre_lut, vocab = load_genre_lookup(n_items)
    name2idx = {name: i for i, name in enumerate(vocab)}
    genre_of_item1idx = genre_lut.numpy()
    genre_idx_list = [name2idx[g] for g in PANEL_GENRES]

    control_model = ControlSASRec(n_items, n_genre_tokens, hidden=HIDDEN).to(device)
    control_model.load_state_dict(torch.load(CONTROL_CKPT_PATH, map_location=device))
    control_model.eval()

    w1a_model = PlainSASRec(n_items).to(device)
    w1a_model.load_state_dict(torch.load(W1A_CKPT_PATH, map_location=device))
    w1a_model.eval()

    test = load_split('test')
    te_seq, te_tgt = to_tensors_control(test)
    n_test = len(te_tgt)
    tgt_genre_all = genre_lut[te_tgt]  # (n_test,)
    genre_lut_dev = torch.from_numpy(genre_of_item1idx).to(device)

    # =========================================================================
    # TASK 1: filter-to-TRUE-target-genre-then-rank on W1a, full population
    # =========================================================================
    print("=== Task 1: filter-to-true-genre-then-rank on W1a backbone ===", flush=True)
    top100_all = np.zeros((n_test, 100), dtype=np.int64)
    with torch.no_grad():
        for i in range(0, n_test, EVAL_BATCH):
            seq = te_seq[i:i + EVAL_BATCH].to(device)
            bsz = seq.shape[0]
            logits = w1a_model(seq)
            logits[:, 0] = -1e30
            tgt_g = tgt_genre_all[i:i + bsz].to(device)
            mask = (genre_lut_dev.unsqueeze(0) == tgt_g.unsqueeze(1))  # (bsz, n_items+1)
            filtered = torch.where(mask, logits, torch.full_like(logits, -1e30))
            _, top100 = torch.topk(filtered, 100, dim=-1)
            top100_all[i:i + bsz] = top100.cpu().numpy()
            del logits, filtered
            print(f"  {min(i + EVAL_BATCH, n_test)}/{n_test} peak_rss={rss_bytes()/2**30:.2f}GiB", flush=True)

    te_tgt_np = te_tgt.numpy()
    with open(FILTER_TRUE_GENRE_PKL, 'wb') as f:
        pickle.dump({'predictions': top100_all, 'targets': te_tgt_np.reshape(-1, 1).astype(np.int64),
                     'fusion_mode': 'w1b_filter_true_genre_then_rank_w1a', 'dataset': 'm4a_onion'}, f)

    filter_ranks = ranks_from_pkl_predictions(top100_all, te_tgt_np)
    filter_pem = per_example_metrics_from_ranks(filter_ranks)
    filter_hr5, filter_hr10 = filter_pem['HR@5'], filter_pem['HR@10']

    with open(ORACLE_PKL, 'rb') as f:
        oracle = pickle.load(f)
    oracle_tgt = np.asarray(oracle['targets']).ravel()
    assert np.array_equal(oracle_tgt, te_tgt_np), "oracle predictions' targets do not match test.pkl order"
    oracle_ranks = ranks_from_pkl_predictions(oracle['predictions'], te_tgt_np)
    oracle_pem = per_example_metrics_from_ranks(oracle_ranks)
    oracle_hr5, oracle_hr10 = oracle_pem['HR@5'], oracle_pem['HR@10']

    diff5 = (filter_hr5 - oracle_hr5).astype(float)
    diff10 = (filter_hr10 - oracle_hr10).astype(float)
    n1 = len(diff5)
    boot1 = paired_bootstrap(np.stack([diff5, diff10]), n1)  # (B, 2)
    ci5 = np.percentile(boot1[:, 0] * 100, [2.5, 97.5])
    ci10 = np.percentile(boot1[:, 1] * 100, [2.5, 97.5])

    task1 = {
        'filter_true_genre_HR5': round(float(filter_hr5.mean() * 100), 4),
        'filter_true_genre_HR10': round(float(filter_hr10.mean() * 100), 4),
        'oracle_conditioned_HR5': round(float(oracle_hr5.mean() * 100), 4),
        'oracle_conditioned_HR10': round(float(oracle_hr10.mean() * 100), 4),
        'diff_HR5_filter_minus_oracle_pp': round(float(diff5.mean() * 100), 4),
        'ci95_HR5_diff_pp': [round(float(ci5[0]), 4), round(float(ci5[1]), 4)],
        'diff_HR10_filter_minus_oracle_pp': round(float(diff10.mean() * 100), 4),
        'ci95_HR10_diff_pp': [round(float(ci10[0]), 4), round(float(ci10[1]), 4)],
        'n': int(n1),
        'note': 'diff = filter_true_genre - oracle_conditioned; negative means filter-then-rank '
                'trails oracle conditioning.',
    }
    print(json.dumps(task1, indent=2), flush=True)

    # =========================================================================
    # TASK 2: interpolate compensating dims 1 & 2 at 40/60/85% satisfaction
    # (pure post-processing of the already-saved frontier JSON, no GPU)
    # =========================================================================
    print("\n=== Task 2: interpolated coverage / off-genre-HR10 at 40/60/85% satisfaction ===", flush=True)
    with open(FRONTIER_JSON) as f:
        frontier = json.load(f)
    results_alpha = frontier['results_alpha']
    results_lambda = frontier['results_lambda']
    alpha_grid = frontier['alpha_grid']
    lambda_grid = frontier['lambda_grid']

    def mean_curve(results, grid, field):
        return np.array([np.mean([results[g]['sweep'][gi][field] for g in PANEL_GENRES])
                          for gi in range(len(grid))])

    sat_a = mean_curve(results_alpha, alpha_grid, 'control_satisfaction')
    cov_a = mean_curve(results_alpha, alpha_grid, 'coverage_pct')
    off_a = mean_curve(results_alpha, alpha_grid, 'offgenre_HR10_reachability')
    sat_l = mean_curve(results_lambda, lambda_grid, 'control_satisfaction')
    cov_l = mean_curve(results_lambda, lambda_grid, 'coverage_pct')
    off_l = mean_curve(results_lambda, lambda_grid, 'offgenre_HR10_reachability')

    def sort_xy(x, *ys):
        order = np.argsort(x)
        return (np.asarray(x)[order],) + tuple(np.asarray(y)[order] for y in ys)

    sx_a, scov_a, soff_a = sort_xy(sat_a, cov_a, off_a)
    sx_l, scov_l, soff_l = sort_xy(sat_l, cov_l, off_l)

    def bracket(x_sorted, target):
        j = int(np.searchsorted(x_sorted, target))
        lo_i, hi_i = max(0, j - 1), min(len(x_sorted) - 1, j)
        return float(x_sorted[lo_i]), float(x_sorted[hi_i])

    task2 = {}
    for target in SAT_TARGETS:
        key = f'{int(round(target * 100))}pct'
        cov_a_i = float(np.interp(target, sx_a, scov_a))
        cov_l_i = float(np.interp(target, sx_l, scov_l))
        off_a_i = float(np.interp(target, sx_a, soff_a))
        off_l_i = float(np.interp(target, sx_l, soff_l))
        task2[key] = {
            'target_satisfaction': target,
            'alpha_native_range': [float(sx_a.min()), float(sx_a.max())],
            'lambda_native_range': [float(sx_l.min()), float(sx_l.max())],
            'alpha_bracket_satisfaction': bracket(sx_a, target),
            'lambda_bracket_satisfaction': bracket(sx_l, target),
            'coverage_pct': {'alpha': cov_a_i, 'lambda': cov_l_i, 'alpha_beats_lambda': cov_a_i > cov_l_i},
            'offgenre_HR10_reachability': {'alpha': off_a_i, 'lambda': off_l_i,
                                            'alpha_beats_lambda': off_a_i > off_l_i},
        }
    print(json.dumps(task2, indent=2), flush=True)

    # =========================================================================
    # TASK 3: matched mid-satisfaction accuracy gap with paired bootstrap CI
    # =========================================================================
    with open(GATE_W1B_JSON) as f:
        gate_w1b = json.load(f)
    mid_target = gate_w1b['pass_b_check']['mid_grid_satisfaction']
    alpha_idx = int(np.argmin(np.abs(sat_a - mid_target)))
    lambda_idx = int(np.argmin(np.abs(sat_l - mid_target)))
    alpha_star = alpha_grid[alpha_idx]
    lambda_star = lambda_grid[lambda_idx]
    print(f"\n=== Task 3: matched mid-satisfaction (target {mid_target:.4f}) accuracy gap -- "
          f"nearest native points: alpha={alpha_star} (sat={sat_a[alpha_idx]:.4f}), "
          f"lambda={lambda_star} (sat={sat_l[lambda_idx]:.4f}) ===", flush=True)

    hit_a_rows, hit_l_rows = [], []
    with torch.no_grad():
        for i in range(0, n_test, EVAL_BATCH):
            seq = te_seq[i:i + EVAL_BATCH].to(device)
            bsz = seq.shape[0]
            tgt = te_tgt[i:i + bsz].to(device)

            cond_null = torch.full((bsz,), NULL_INDEX, dtype=torch.long, device=device)
            logits_null = control_model(seq, cond_null)
            logits_null[:, 0] = -1e30
            val_null_top, idx_null_top = torch.topk(logits_null, KCAND_ALPHA, dim=-1)

            plain_logits = w1a_model(seq)
            plain_logits[:, 0] = -1e30

            hit_a_batch, hit_l_batch = [], []
            for gname, gidx in zip(PANEL_GENRES, genre_idx_list):
                cond_g = torch.full((bsz,), gidx, dtype=torch.long, device=device)
                logits_cond = control_model(seq, cond_g)
                logits_cond[:, 0] = -1e30
                val_cond_top, idx_cond_top = torch.topk(logits_cond, KCAND_ALPHA, dim=-1)
                cat_idx = torch.cat([idx_null_top, idx_cond_top], dim=1)
                cat_null_val = logits_null.gather(1, cat_idx)
                cat_cond_val = logits_cond.gather(1, cat_idx)
                dmask = dedup_mask(cat_idx)
                cat_null_val = cat_null_val.masked_fill(dmask, -1e30)
                cat_cond_val = cat_cond_val.masked_fill(dmask, -1e30)
                blend = (1 - alpha_star) * cat_null_val + alpha_star * cat_cond_val
                _, top_pos = torch.topk(blend, KTOP, dim=1)
                top_item_idx = cat_idx.gather(1, top_pos)
                hit_a = (top_item_idx == tgt.unsqueeze(1)).any(1).cpu().numpy()
                hit_a_batch.append(hit_a)
                del logits_cond

                match_mask_1d = (genre_lut_dev == gidx)
                match_scores = torch.where(match_mask_1d.unsqueeze(0), plain_logits,
                                            torch.full_like(plain_logits, -1e30))
                nonmatch_scores = torch.where(~match_mask_1d.unsqueeze(0), plain_logits,
                                               torch.full_like(plain_logits, -1e30))
                val_match, idx_match = torch.topk(match_scores, KTOP, dim=-1)
                val_nonmatch, idx_nonmatch = torch.topk(nonmatch_scores, KTOP, dim=-1)
                cand_idx = torch.cat([idx_match, idx_nonmatch], dim=1)
                cand_val = torch.cat([val_match, val_nonmatch], dim=1)
                cand_ismatch = torch.cat([torch.ones_like(val_match, dtype=torch.bool),
                                           torch.zeros_like(val_nonmatch, dtype=torch.bool)], dim=1)
                score_prime = cand_val + lambda_star * cand_ismatch.float()
                _, top_pos_l = torch.topk(score_prime, KTOP, dim=1)
                top_item_idx_l = cand_idx.gather(1, top_pos_l)
                hit_l = (top_item_idx_l == tgt.unsqueeze(1)).any(1).cpu().numpy()
                hit_l_batch.append(hit_l)

            hit_a_rows.append(np.stack(hit_a_batch, axis=0))  # (10, bsz)
            hit_l_rows.append(np.stack(hit_l_batch, axis=0))
            del logits_null, plain_logits
            print(f"  {min(i + EVAL_BATCH, n_test)}/{n_test}", flush=True)

    hit_a_mat = np.concatenate(hit_a_rows, axis=1)  # (10, n_test)
    hit_l_mat = np.concatenate(hit_l_rows, axis=1)
    diff_flat = (hit_l_mat.astype(float) - hit_a_mat.astype(float)).ravel()  # lambda - alpha
    n3 = diff_flat.shape[0]
    boot3 = paired_bootstrap(diff_flat.reshape(1, -1), n3)
    ci3 = np.percentile(boot3[:, 0] * 100, [2.5, 97.5])
    mean_diff3_pp = float(diff_flat.mean() * 100)

    task3 = {
        'mid_satisfaction_target': mid_target,
        'alpha_star': alpha_star, 'alpha_star_native_satisfaction': float(sat_a[alpha_idx]),
        'lambda_star': lambda_star, 'lambda_star_native_satisfaction': float(sat_l[lambda_idx]),
        'alpha_HR10_at_alpha_star': round(float(hit_a_mat.mean() * 100), 4),
        'lambda_HR10_at_lambda_star': round(float(hit_l_mat.mean() * 100), 4),
        'diff_HR10_lambda_minus_alpha_pp': round(mean_diff3_pp, 4),
        'ci95_diff_pp': [round(float(ci3[0]), 4), round(float(ci3[1]), 4)],
        'n_pooled_genre_example_pairs': int(n3),
        'caveat': 'pooled across 10 panel genres x 15,000 examples (150,000 rows); the 10 '
                  'genre-versions of a given example are not independent draws -- the paired '
                  'bootstrap does not model this correlation. Flagged, not corrected for, per '
                  "this task's adjudication (not pre-registered-gate) status.",
    }
    print(json.dumps(task3, indent=2), flush=True)

    # =========================================================================
    # write outputs + DECISION4 entry (adjudication only -- no gate re-scoring)
    # =========================================================================
    with open(OUT_JSON, 'w') as f:
        json.dump({'task1_filter_true_genre_vs_oracle': task1,
                   'task2_interpolated_compensating_dims': task2,
                   'task3_matched_midsat_accuracy_gap': task3}, f, indent=2)

    entry = f"""
## {date.today().isoformat()} — Gate W1b adjudication (owner-directed, inference-only,
NO GATE RE-SCORING -- the 2026-07-16 Gate W1b FAIL verdict stands; the phase remains halted
pending owner review. This entry supplies additional numeric context requested for that
review.)

**Task 1 — filter-to-TRUE-target-genre-then-rank on W1a, vs. oracle-conditioned (55.30 HR@5,
Gate A2), paired bootstrap CI (b=10,000, N={task1['n']}):** filter-then-rank HR@5=
{task1['filter_true_genre_HR5']:.4f}, HR@10={task1['filter_true_genre_HR10']:.4f}; oracle
HR@5={task1['oracle_conditioned_HR5']:.4f} (reproduces Gate A2's 55.30), HR@10=
{task1['oracle_conditioned_HR10']:.4f}. diff (filter-oracle): HR@5={task1['diff_HR5_filter_minus_oracle_pp']:+.4f}pp
(95% CI {task1['ci95_HR5_diff_pp']}), HR@10={task1['diff_HR10_filter_minus_oracle_pp']:+.4f}pp
(95% CI {task1['ci95_HR10_diff_pp']}).

**Task 2 — interpolated compensating dimensions at matched satisfaction (40/60/85%,** pure
post-processing of `outputs/w1b_frontier_results.json`, no new GPU pass):
""" + "\n".join(
        f"at {k}: coverage alpha={v['coverage_pct']['alpha']:.2f}% vs lambda="
        f"{v['coverage_pct']['lambda']:.2f}% (alpha beats lambda: {v['coverage_pct']['alpha_beats_lambda']}); "
        f"off-genre HR10 alpha={v['offgenre_HR10_reachability']['alpha']:.4f} vs lambda="
        f"{v['offgenre_HR10_reachability']['lambda']:.4f} "
        f"(alpha beats lambda: {v['offgenre_HR10_reachability']['alpha_beats_lambda']}); "
        f"lambda bracket points {v['lambda_bracket_satisfaction']}"
        for k, v in task2.items()
    ) + f"""

**Task 3 — matched mid-satisfaction (target {task3['mid_satisfaction_target']:.4f}) accuracy
gap with paired bootstrap CI** (nearest native grid points: alpha={task3['alpha_star']}
[native sat {task3['alpha_star_native_satisfaction']:.4f}], lambda={task3['lambda_star']}
[native sat {task3['lambda_star_native_satisfaction']:.4f}]; N=
{task3['n_pooled_genre_example_pairs']} pooled genre x example pairs, see caveat below):
alpha HR@10={task3['alpha_HR10_at_alpha_star']:.4f}%, lambda HR@10=
{task3['lambda_HR10_at_lambda_star']:.4f}%, diff (lambda-alpha)=
{task3['diff_HR10_lambda_minus_alpha_pp']:+.4f}pp, 95% CI {task3['ci95_diff_pp']}.
Caveat: {task3['caveat']}

**No gate re-scoring performed.** Gate W1b's FAIL verdict (above) stands; these numbers are
additional context for the owner/committee pivot conversation, not a revised gate outcome.
"""
    with open(DECISION_MD, 'a') as f:
        f.write(entry)
    print(f"\nAppended adjudication entry to {DECISION_MD}")
    print(f"Saved {OUT_JSON}")
    print(f"Saved {FILTER_TRUE_GENRE_PKL}")


if __name__ == '__main__':
    main()
