"""STEER_P1_PRIME_HANDOFF.md §3 Stage A'2: the interpolation sweep.

Pre-registered mechanism (the ONLY one tested): blended scoring on cached
per-batch top-K candidate logits (memory-safe; never a full score matrix):

    score(alpha) = (1-alpha)*logits_NULL + alpha*logits_cond(g),
    alpha in {0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0}

logits_NULL = model(seq, cond=NULL_INDEX) -- the pure NULL-token pass (this is
the SAME tensor used as "logits_uncond_full" in
probes/pilotA_steering/eval_steering_sweep.py; per the handoff, alpha=0 here
IS Gate A3's post-hoc "pure NULL diagnostic" that gave 1-7% natural base
rates, since logits_NULL does not depend on the requested genre g at all).
logits_cond(g) = model(seq, cond=g) -- the genre-g-conditioned pass (this IS
Gate A3's old w=0, which gave 83-92% satisfaction once "conditioned at all").

Memory-safe union-of-top-K blending (handoff §3 "Implementation note"): per
batch, compute top-1000 candidates under logits_NULL and under logits_cond(g)
separately (each a single torch.topk on a transient (batch, n_items+1) logits
tensor -- the same per-batch-topk-then-discard pattern already reviewed safe
in PREFLIGHT.md), concatenate the two index sets (<=2000, with true
duplicates -- an item ranked in both top-1000s -- detected via a sort+adjacent-
diff pass and masked to -1e30 in BOTH cached value arrays before blending, so
duplicates cannot double-occupy or distort a top-10). Blend only on this
<=2000-item candidate set for every alpha in the grid, take top-10 from the
blend. Items excluded from both top-1000s cannot enter a blended top-10 for
alpha in [0,1] except in pathological ties (see audit below).

Audit (1% of test examples, all genres/alphas): for an excluded item (outside
both top-1000s), its true logits_NULL value is <= thresh_null (the batch row's
1000th-highest NULL value) and its true logits_cond value is <= thresh_cond;
hence its blended score is <= (1-alpha)*thresh_null + alpha*thresh_cond for any
alpha in [0,1]. Assert this bound never exceeds the union top-10's own minimum
blended value (the 10th-place score) -- if it did, an excluded item could in
principle have outscored the reported top-10 and the union-of-top-K
approximation would be unsound. Violation count is logged either way.

Panel and population: same 10 panel genres as Gate A3
(probes/pilotA_steering/eval_steering_sweep.py), full 15,000-example test
population for EVERY panel genre (the corrected Gate-A3 design, carried over
unchanged here).

GATE A'2 ("dial, not switch", all three pre-registered criteria required):
  1. Monotonicity: mean satisfaction curve non-decreasing in alpha AND
     per-genre Spearman >= 0.9 for >= 8/10 panel genres.
  2. Resolution: on the mean curve, >= 5 alpha grid points produce distinct
     operating points spanning [base rate (alpha=0), 95% of the alpha=1
     value], with no adjacent-point jump exceeding 25pp.
  3. Graceful retention: accuracy retention (mean HR@10) at the alpha whose
     mean satisfaction is closest to the mid-travel point (50% of total
     alpha=0->alpha=1 travel) is >= 50% of the alpha=0 HR@10.

Usage:
    conda run -n posthoc-control python probes/pilotA_prime/eval_interp_sweep.py
"""
import os
import sys
import json

import numpy as np
import torch
from scipy.stats import spearmanr

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, 'probes', 'pilotA_steering'))

from legacy_io.loaders import load_split  # noqa: E402
from probes.common_safety import check_gpu_idle  # noqa: E402
from train_control_sasrec import (  # noqa: E402
    ControlSASRec, load_genre_lookup, to_tensors, NULL_INDEX, HIDDEN,
    EVAL_BATCH, CKPT_PATH,
)

PANEL_GENRES = ['pop', 'indie rock', 'electronic', 'alternative rock',
                'singer-songwriter', 'hard rock', 'soul', 'indie pop',
                'punk', 'synthpop']
ALPHA_GRID = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0]
KCAND = 1000       # top-K per pass before union (handoff's memory-safe blending)
KTOP = 10
SEED = 1997
AUDIT_FRAC = 0.01
NATURAL_BASE_RATE_LO, NATURAL_BASE_RATE_HI = 0.0, 0.10  # honesty-rule sanity band (~1-7% observed prior)

OUT_JSON = os.path.join(REPO_ROOT, 'outputs/pilotAprime_results.json')
OUT_GATE_JSON = os.path.join(REPO_ROOT, 'outputs/pilotAprime_gateA2_results.json')


def dedup_mask(cat_idx):
    """cat_idx: (B, 2*KCAND) int64 catalog ids, first KCAND from one pass,
    next KCAND from the other. Returns (B, 2*KCAND) bool: True where this
    position is a repeat of an earlier-in-row occurrence of the same id
    (each id can appear at most twice -- once per pass). O(B*K log K) via
    sort + adjacent-diff, never O(B*K^2) or O(B*n_items)."""
    sorted_idx, order = torch.sort(cat_idx, dim=1)
    dup_sorted = torch.zeros_like(sorted_idx, dtype=torch.bool)
    dup_sorted[:, 1:] = sorted_idx[:, 1:] == sorted_idx[:, :-1]
    mask = torch.zeros_like(dup_sorted)
    mask.scatter_(1, order, dup_sorted)
    return mask


def main():
    check_gpu_idle('pilotA_prime interp sweep pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    with open(os.path.join(REPO_ROOT, 'outputs/pilotA_train_meta.json')) as f:
        train_meta = json.load(f)
    n_items = train_meta['n_items']
    n_genre_tokens = train_meta['n_genre_tokens']

    genre_lut, vocab = load_genre_lookup(n_items)
    name2idx = {name: i for i, name in enumerate(vocab)}
    genre_of_item1idx = genre_lut.numpy()

    model = ControlSASRec(n_items, n_genre_tokens, hidden=HIDDEN).to(device)
    model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
    model.eval()

    test = load_split('test')
    te_seq, te_tgt = to_tensors(test)
    n_test = len(te_tgt)

    rng = np.random.RandomState(SEED)
    n_audit = max(1, int(round(AUDIT_FRAC * n_test)))
    audit_global_idx = set(rng.choice(n_test, size=n_audit, replace=False).tolist())

    genre_idx_list = [name2idx[g] for g in PANEL_GENRES]

    # Accumulators: per genre -> per alpha -> running sums.
    sat_sum = {g: np.zeros(len(ALPHA_GRID)) for g in PANEL_GENRES}
    hr10_sum = {g: np.zeros(len(ALPHA_GRID)) for g in PANEL_GENRES}
    n_seen = {g: 0 for g in PANEL_GENRES}
    coverage_mask = {g: [np.zeros(n_items + 1, dtype=bool) for _ in ALPHA_GRID] for g in PANEL_GENRES}
    natural_freq = {g: float((genre_lut[te_tgt] == gi).float().mean()) for g, gi in zip(PANEL_GENRES, genre_idx_list)}

    audit_checked = 0
    audit_violations = 0
    audit_max_slack = -float('inf')  # bound - top10min; negative/zero = safe, positive = violation

    with torch.no_grad():
        for i in range(0, n_test, EVAL_BATCH):
            seq = te_seq[i:i + EVAL_BATCH].to(device)
            bsz = seq.shape[0]
            local_audit_rows = [r for r in range(bsz) if (i + r) in audit_global_idx]

            cond_null = torch.full((bsz,), NULL_INDEX, dtype=torch.long, device=device)
            logits_null = model(seq, cond_null)
            logits_null[:, 0] = -1e30
            val_null_top, idx_null_top = torch.topk(logits_null, KCAND, dim=-1)
            thresh_null = val_null_top[:, -1]  # (B,) min of top-KCAND under NULL

            for gname, gidx in zip(PANEL_GENRES, genre_idx_list):
                cond_g = torch.full((bsz,), gidx, dtype=torch.long, device=device)
                logits_cond = model(seq, cond_g)
                logits_cond[:, 0] = -1e30
                val_cond_top, idx_cond_top = torch.topk(logits_cond, KCAND, dim=-1)
                thresh_cond = val_cond_top[:, -1]

                cat_idx = torch.cat([idx_null_top, idx_cond_top], dim=1)          # (B, 2*KCAND)
                cat_null_val = logits_null.gather(1, cat_idx)
                cat_cond_val = logits_cond.gather(1, cat_idx)
                dmask = dedup_mask(cat_idx)
                cat_null_val = cat_null_val.masked_fill(dmask, -1e30)
                cat_cond_val = cat_cond_val.masked_fill(dmask, -1e30)

                tgt = te_tgt[i:i + bsz].to(device)

                for ai, alpha in enumerate(ALPHA_GRID):
                    blend = (1 - alpha) * cat_null_val + alpha * cat_cond_val
                    top_val, top_pos = torch.topk(blend, KTOP, dim=1)
                    top_item_idx = cat_idx.gather(1, top_pos)                     # (B, KTOP) global item ids

                    top_item_idx_np = top_item_idx.cpu().numpy()
                    item_genres = genre_of_item1idx[top_item_idx_np]
                    sat_sum[gname][ai] += (item_genres == gidx).sum()

                    hit = (top_item_idx == tgt.unsqueeze(1)).any(1)
                    hr10_sum[gname][ai] += hit.float().sum().item()

                    coverage_mask[gname][ai][top_item_idx_np.ravel()] = True

                    if local_audit_rows:
                        bound = (1 - alpha) * thresh_null[local_audit_rows] + alpha * thresh_cond[local_audit_rows]
                        top10min = top_val[local_audit_rows, -1]
                        slack = (bound - top10min).cpu().numpy()  # >0 => violation
                        audit_checked += len(local_audit_rows)
                        audit_violations += int((slack > 1e-4).sum())
                        if slack.size:
                            audit_max_slack = max(audit_max_slack, float(slack.max()))

                del logits_cond
                n_seen[gname] += bsz
            del logits_null
            print(f"  processed {min(i + EVAL_BATCH, n_test)}/{n_test}", flush=True)

    results = {}
    for gname in PANEL_GENRES:
        n = n_seen[gname]
        per_alpha = []
        for ai, alpha in enumerate(ALPHA_GRID):
            sat = sat_sum[gname][ai] / (n * KTOP)
            hr10 = hr10_sum[gname][ai] / n
            distinct = int(coverage_mask[gname][ai].sum())
            cov_pct = 100.0 * distinct / n_items
            per_alpha.append({'alpha': alpha, 'control_satisfaction': float(sat),
                               'accuracy_retention_HR10': float(hr10), 'coverage_pct': cov_pct})
        results[gname] = {'n_test_examples': n, 'frac_natural_target_genre': natural_freq[gname],
                           'sweep': per_alpha}
        print(f"{gname} (n={n}): " +
              " | ".join(f"a={p['alpha']}: sat={p['control_satisfaction']:.3f} "
                         f"HR10={p['accuracy_retention_HR10']:.3f} cov={p['coverage_pct']:.2f}%"
                         for p in per_alpha))

    audit_result = {
        'audit_frac': AUDIT_FRAC, 'n_audit_examples': n_audit,
        'n_checks': audit_checked, 'n_violations': audit_violations,
        'max_slack_bound_minus_top10min': audit_max_slack,
        'sound': bool(audit_violations == 0),
    }
    print(f"\nAudit: {audit_result}")

    honesty_check = {
        'criterion': 'alpha=0 satisfaction per genre should reproduce Gate A3 pure-NULL '
                     f'base rates (~{NATURAL_BASE_RATE_LO*100:.0f}-{NATURAL_BASE_RATE_HI*100:.0f}% range)',
        'per_genre_alpha0_satisfaction': {g: results[g]['sweep'][0]['control_satisfaction'] for g in PANEL_GENRES},
    }
    all_in_band = all(NATURAL_BASE_RATE_LO <= v <= NATURAL_BASE_RATE_HI
                       for v in honesty_check['per_genre_alpha0_satisfaction'].values())
    honesty_check['all_in_expected_band'] = bool(all_in_band)
    print(f"\nHonesty check (alpha=0 vs pure-NULL base rates): {honesty_check}")

    # ---- Gate A'2 ----
    n_alpha = len(ALPHA_GRID)
    mean_sat_curve = np.array([np.mean([results[g]['sweep'][ai]['control_satisfaction'] for g in PANEL_GENRES])
                                for ai in range(n_alpha)])
    mean_hr10_curve = np.array([np.mean([results[g]['sweep'][ai]['accuracy_retention_HR10'] for g in PANEL_GENRES])
                                 for ai in range(n_alpha)])

    # Criterion 1: monotonicity
    mean_curve_nondecreasing = bool(np.all(np.diff(mean_sat_curve) >= -1e-9))
    per_genre_gate = {}
    monotonic_count = 0
    for gname in PANEL_GENRES:
        sats = [p['control_satisfaction'] for p in results[gname]['sweep']]
        rho, _ = spearmanr(ALPHA_GRID, sats)
        passes = bool(rho >= 0.9)
        monotonic_count += int(passes)
        per_genre_gate[gname] = {'spearman_rho': None if rho is None else float(rho), 'monotonic_pass': passes}
    monotonicity_pass = mean_curve_nondecreasing and (monotonic_count >= 8)

    # Criterion 2: resolution
    base_rate = float(mean_sat_curve[0])
    alpha1_val = float(mean_sat_curve[-1])
    span_hi = 0.95 * alpha1_val
    n_points_in_span = int(np.sum((mean_sat_curve >= base_rate - 1e-9) & (mean_sat_curve <= span_hi + 1e-9)))
    adjacent_jumps = np.diff(mean_sat_curve)
    max_jump = float(np.max(adjacent_jumps)) if len(adjacent_jumps) else 0.0
    resolution_pass = bool((n_points_in_span >= 5) and (max_jump <= 0.25))

    # Criterion 3: graceful retention
    total_travel = alpha1_val - base_rate
    target_sat = base_rate + 0.5 * total_travel
    mid_idx = int(np.argmin(np.abs(mean_sat_curve - target_sat)))
    mid_alpha = ALPHA_GRID[mid_idx]
    retention_ratio = float(mean_hr10_curve[mid_idx] / mean_hr10_curve[0]) if mean_hr10_curve[0] > 0 else float('inf')
    graceful_retention_pass = bool(retention_ratio >= 0.5)

    overall_verdict = 'PASS' if (monotonicity_pass and resolution_pass and graceful_retention_pass) else 'FAIL'

    gate_result = {
        'gate': "A'2",
        'criterion': '(1) monotonicity: mean curve non-decreasing AND Spearman>=0.9 for >=8/10 genres; '
                     '(2) resolution: >=5 alpha points in [base_rate, 0.95*alpha1_value], max adjacent jump <=25pp; '
                     '(3) graceful retention: HR10 at mid-travel alpha >= 50% of alpha=0 HR10',
        'mean_satisfaction_curve': {str(a): float(v) for a, v in zip(ALPHA_GRID, mean_sat_curve)},
        'mean_hr10_curve': {str(a): float(v) for a, v in zip(ALPHA_GRID, mean_hr10_curve)},
        'criterion_1_monotonicity': {
            'mean_curve_nondecreasing': mean_curve_nondecreasing,
            'per_genre_spearman_pass_count': monotonic_count,
            'per_genre': per_genre_gate,
            'pass': monotonicity_pass,
        },
        'criterion_2_resolution': {
            'base_rate_alpha0': base_rate, 'alpha1_value': alpha1_val, 'span_hi_95pct_of_alpha1': span_hi,
            'n_points_in_span': n_points_in_span, 'max_adjacent_jump_pp': max_jump * 100,
            'pass': resolution_pass,
        },
        'criterion_3_graceful_retention': {
            'total_travel': float(total_travel), 'target_mid_satisfaction': float(target_sat),
            'mid_travel_alpha': mid_alpha, 'hr10_at_mid_alpha': float(mean_hr10_curve[mid_idx]),
            'hr10_at_alpha0': float(mean_hr10_curve[0]), 'retention_ratio': retention_ratio,
            'pass': graceful_retention_pass,
        },
        'audit': audit_result,
        'honesty_check_alpha0_base_rates': honesty_check,
        'verdict': overall_verdict,
    }
    with open(OUT_GATE_JSON, 'w') as f:
        json.dump(gate_result, f, indent=2)

    with open(OUT_JSON, 'w') as f:
        json.dump({'panel_genres': PANEL_GENRES, 'alpha_grid': ALPHA_GRID, 'results': results,
                   'audit': audit_result, 'honesty_check_alpha0_base_rates': honesty_check,
                   'gate_A2': gate_result}, f, indent=2)

    print(json.dumps(gate_result, indent=2))
    print(f"\nGate A'2: {overall_verdict}")
    return 0 if overall_verdict == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
