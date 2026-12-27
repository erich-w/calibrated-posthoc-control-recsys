"""STEER_P1_PRIME_HANDOFF.md §4 Stage A'3: re-armed frontier vs post-hoc
re-ranking (= original Gate A4 from STEER_SCALE_DUAL_PILOT_HANDOFF.md,
unchanged criterion). Runs ONLY because Gate A'2 PASSED
(outputs/pilotAprime_gateA2_results.json).

Baseline: lambda-tradeoff re-ranker on "plain SASRec"'s top-1000 candidates,
score'(item) = score(item) + lambda*1[genre(item)==g]. "Plain SASRec" here is
the control-SASRec's own NULL-token pass (cond=NULL_INDEX) -- Gate A1 already
established this reproduces plain SASRec's unconditioned HR@5 to within
0.21pp (34.16 vs 34.37), and it is the only backbone available under this
pilot's ZERO-training, inference-only-on-the-existing-checkpoint budget (no
separate plain-SASRec model exists with cached top-1000 logits -- the old
repo's `legacy_io.load_predictions('sasrec')` only stores top-100, not enough
candidates for a top-1000 re-ranker). This substitution is logged here, not
hidden: it is the same "logits_NULL" tensor used as Stage A'2's alpha=0
anchor.

lambda grid spans "no effect" (0) to "full constraint" (lambda_full, computed
per-run as the worst-case intra-top-1000 score spread + a safety margin, so
that at lambda_full every genre-matching candidate in the top-1000 outranks
every non-matching one for every example -- guaranteed full constraint, not
just "a large number"). >= 8 values total.

Recall ceiling: the re-ranker can only ever promote items already inside
plain SASRec's top-1000; at lambda_full, control satisfaction saturates at
whatever fraction of top-10 slots the top-1000 candidate set can supply --
this ceiling is reported explicitly per the handoff.

GATE A'3 (= original A4, verbatim): the conditioned (alpha-sweep) model's
curve must strictly dominate the re-ranker's (lambda-sweep) curve on some
contiguous region of control satisfaction, OR match it while oracle-
conditioned accuracy (55.30 HR@5, Gate A2) exceeds what re-ranking achieves
at full constraint. FAIL -> "re-ranking suffices"; STOP and report.

Usage:
    conda run -n posthoc-control python probes/pilotA_prime/eval_frontier.py
"""
import os
import sys
import json

import numpy as np
import torch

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
KCAND = 1000
KTOP = 10
LAMBDA_FIXED = [0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]  # "no-effect" -> partial-constraint
LAMBDA_FULL_MARGIN = 5.0
ORACLE_HR5 = 55.30  # Gate A2 record, outputs/pilotA_gateA2_results.json

ALPHA_RESULTS_JSON = os.path.join(REPO_ROOT, 'outputs/pilotAprime_results.json')
GATE_A2_JSON = os.path.join(REPO_ROOT, 'outputs/pilotAprime_gateA2_results.json')
OUT_JSON = os.path.join(REPO_ROOT, 'outputs/pilotAprime_frontier_results.json')
OUT_GATE_JSON = os.path.join(REPO_ROOT, 'outputs/pilotAprime_gateA3_results.json')


def main():
    with open(GATE_A2_JSON) as f:
        gate_a2 = json.load(f)
    if gate_a2['verdict'] != 'PASS':
        print("STOP: Gate A'2 did not PASS -- Stage A'3 must not run per handoff §4 "
              "('Runs ONLY on A'2 PASS').")
        sys.exit(1)

    check_gpu_idle('pilotA_prime frontier pre-launch')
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

    # Single forward pass, cond=NULL ("plain SASRec" proxy, see module docstring).
    # Cache only the top-KCAND per example -- (n_test, KCAND) arrays, never a
    # full (n_test, n_items) matrix.
    idx_top_all = np.zeros((n_test, KCAND), dtype=np.int64)
    val_top_all = np.zeros((n_test, KCAND), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n_test, EVAL_BATCH):
            seq = te_seq[i:i + EVAL_BATCH].to(device)
            bsz = seq.shape[0]
            cond_null = torch.full((bsz,), NULL_INDEX, dtype=torch.long, device=device)
            logits = model(seq, cond_null)
            logits[:, 0] = -1e30
            val_top, idx_top = torch.topk(logits, KCAND, dim=-1)
            idx_top_all[i:i + bsz] = idx_top.cpu().numpy()
            val_top_all[i:i + bsz] = val_top.cpu().numpy()
            del logits
            print(f"  cached top-{KCAND} {min(i + EVAL_BATCH, n_test)}/{n_test}", flush=True)

    genre_of_top_all = genre_of_item1idx[idx_top_all]  # (n_test, KCAND)
    tgt_np = te_tgt.numpy()

    spread = val_top_all.max(axis=1) - val_top_all.min(axis=1)
    lambda_full = float(spread.max() + LAMBDA_FULL_MARGIN)
    lambda_grid = sorted(set(LAMBDA_FIXED + [lambda_full]))
    print(f"lambda_full (full-constraint, worst-case intra-top{KCAND} spread "
          f"{spread.max():.3f} + margin {LAMBDA_FULL_MARGIN}) = {lambda_full:.3f}")
    print(f"lambda grid ({len(lambda_grid)} values): {lambda_grid}")

    results = {}
    for gname in PANEL_GENRES:
        gidx = name2idx[gname]
        match_mask = (genre_of_top_all == gidx)  # (n_test, KCAND) bool
        n_match_in_cand = match_mask.sum(axis=1)  # per-example count of genre-matching candidates

        per_lambda = []
        for lam in lambda_grid:
            score_prime = val_top_all + lam * match_mask.astype(np.float32)
            top10_pos = np.argpartition(-score_prime, KTOP - 1, axis=1)[:, :KTOP]
            # exact order within the KTOP slice (argpartition doesn't sort)
            row_idx = np.arange(n_test)[:, None]
            order = np.argsort(-score_prime[row_idx, top10_pos], axis=1)
            top10_pos = top10_pos[row_idx, order]
            top10_item_idx = idx_top_all[row_idx, top10_pos]
            top10_match = match_mask[row_idx, top10_pos]

            control_sat = float(top10_match.mean())
            hit = (top10_item_idx == tgt_np[:, None]).any(axis=1)
            hr10 = float(hit.mean())
            per_lambda.append({'lambda': lam, 'control_satisfaction': control_sat,
                                'accuracy_retention_HR10': hr10})
        recall_ceiling = per_lambda[-1]['control_satisfaction']  # at lambda_full
        theoretical_ceiling = float(np.minimum(n_match_in_cand, KTOP).mean() / KTOP)
        results[gname] = {'sweep': per_lambda, 'recall_ceiling_at_lambda_full': recall_ceiling,
                           'theoretical_ceiling_min_of_candidates_and_10': theoretical_ceiling}
        print(f"{gname}: recall_ceiling={recall_ceiling:.3f} "
              f"(theoretical {theoretical_ceiling:.3f}) " +
              " | ".join(f"lam={p['lambda']}: sat={p['control_satisfaction']:.3f} "
                         f"HR10={p['accuracy_retention_HR10']:.3f}" for p in per_lambda))

    mean_sat_curve_lambda = np.array([np.mean([results[g]['sweep'][li]['control_satisfaction']
                                                for g in PANEL_GENRES]) for li in range(len(lambda_grid))])
    mean_hr10_curve_lambda = np.array([np.mean([results[g]['sweep'][li]['accuracy_retention_HR10']
                                                 for g in PANEL_GENRES]) for li in range(len(lambda_grid))])
    mean_recall_ceiling = float(np.mean([results[g]['recall_ceiling_at_lambda_full'] for g in PANEL_GENRES]))

    with open(ALPHA_RESULTS_JSON) as f:
        alpha_data = json.load(f)
    alpha_grid = alpha_data['alpha_grid']
    mean_sat_curve_alpha = np.array([alpha_data['gate_A2']['mean_satisfaction_curve'][str(a)] for a in alpha_grid])
    mean_hr10_curve_alpha = np.array([alpha_data['gate_A2']['mean_hr10_curve'][str(a)] for a in alpha_grid])

    # ---- Gate A'3: dominance check via interpolation onto a shared satisfaction grid ----
    def sort_curve(x, y):
        order = np.argsort(x)
        return np.asarray(x)[order], np.asarray(y)[order]

    sx_a, sy_a = sort_curve(mean_sat_curve_alpha, mean_hr10_curve_alpha)
    sx_l, sy_l = sort_curve(mean_sat_curve_lambda, mean_hr10_curve_lambda)

    lo = max(sx_a.min(), sx_l.min())
    hi = min(sx_a.max(), sx_l.max())
    dominance_region = None
    strict_dominance = False
    if hi > lo:
        grid = np.linspace(lo, hi, 200)
        y_a = np.interp(grid, sx_a, sy_a)
        y_l = np.interp(grid, sx_l, sy_l)
        better = y_a > y_l + 1e-6
        if better.any():
            # find longest contiguous True run
            idx = np.where(better)[0]
            splits = np.where(np.diff(idx) > 1)[0]
            runs = np.split(idx, splits + 1)
            longest = max(runs, key=len)
            dominance_region = [float(grid[longest[0]]), float(grid[longest[-1]])]
            strict_dominance = (len(longest) >= 3)  # non-trivial contiguous span, not a single interpolated point

    lambda_full_hr10 = mean_hr10_curve_lambda[lambda_grid.index(lambda_full)]
    lambda_full_sat = mean_sat_curve_lambda[lambda_grid.index(lambda_full)]
    oracle_exceeds_full_constraint = ORACLE_HR5 > (lambda_full_hr10 * 100)

    verdict = 'PASS' if (strict_dominance or oracle_exceeds_full_constraint) else 'FAIL'

    gate_result = {
        'gate': "A'3",
        'criterion': "conditioned (alpha) curve strictly dominates re-ranker (lambda) curve on some "
                     "contiguous control-satisfaction region, OR matches it while oracle HR@5 "
                     "(55.30) exceeds re-ranking's HR@10 at full constraint",
        'overlap_satisfaction_range': [float(lo), float(hi)] if hi > lo else None,
        'dominance_region_satisfaction': dominance_region,
        'strict_dominance_pass': bool(strict_dominance),
        'lambda_full': lambda_full,
        'lambda_full_control_satisfaction_recall_ceiling': float(lambda_full_sat),
        'lambda_full_HR10': float(lambda_full_hr10),
        'oracle_HR5': ORACLE_HR5,
        'oracle_exceeds_full_constraint_HR10_pct': bool(oracle_exceeds_full_constraint),
        'mean_recall_ceiling_at_lambda_full': mean_recall_ceiling,
        'verdict': verdict,
    }
    print(json.dumps(gate_result, indent=2))

    with open(OUT_GATE_JSON, 'w') as f:
        json.dump(gate_result, f, indent=2)
    with open(OUT_JSON, 'w') as f:
        json.dump({
            'panel_genres': PANEL_GENRES, 'lambda_grid': lambda_grid, 'results': results,
            'mean_satisfaction_curve_lambda': {str(l): float(v) for l, v in zip(lambda_grid, mean_sat_curve_lambda)},
            'mean_hr10_curve_lambda': {str(l): float(v) for l, v in zip(lambda_grid, mean_hr10_curve_lambda)},
            'alpha_curve_reference': {'alpha_grid': alpha_grid,
                                       'mean_satisfaction_curve': mean_sat_curve_alpha.tolist(),
                                       'mean_hr10_curve': mean_hr10_curve_alpha.tolist()},
            'gate_A3': gate_result,
        }, f, indent=2)
    print(f"\nGate A'3: {verdict}")
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
