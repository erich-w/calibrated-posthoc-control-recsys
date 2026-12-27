"""CONTROL_T1_HANDOFF.md Stage 2b, T2: final composer analysis (pre-registered
in `control_t1/outputs/DECISION5.md`'s 2026-07-17 T2 pre-registration entry --
read that before editing this file. No mechanism changes vs. Stage 2/2b's
composed_score_curve (B-lambda) or the closed-loop control loop (C2') --
only new measurement passes at pre-declared operating-point grids.

Builds the joint frontier (worst-attribute satisfaction vs HR@10 retention)
for B-lambda (existing 11-point s-grid) and C2' (new 8-point target grid,
warm-started from C1's calibrator AT each target) across the full 18-request
composed panel, evaluates the pre-registered survival criterion at the three
matched satisfaction points {50,65,80}%, and produces the separate descriptive
infeasibility-vs-Stage-1-crowd-out table from EXISTING outputs only.

Usage:
    conda run -n posthoc-control python control_t1/stage2b_redesign/t2_composer_frontier.py
"""
import os
import sys
import json
import time
from datetime import date

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t1', 'stage1_baselines'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t1', 'stage2_components'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'thesis_phase1', 'w1_baselines'))

from legacy_io.loaders import load_meta, load_split  # noqa: E402
from legacy_io.significance import paired_bootstrap, boot_pvalue  # noqa: E402
from probes.common_safety import check_gpu_idle, rss_bytes  # noqa: E402
from train_plain_sasrec import to_tensors  # noqa: E402
import common as C1  # noqa: E402
import common2 as C2  # noqa: E402

CT1_OUT = C1.CT1_OUT
STAGE1_JSON = os.path.join(CT1_OUT, 'stage1_results.json')
CALIB_CURVES_NPZ = os.path.join(CT1_OUT, 'stage2_c1_calibrator_curves.npz')
GATE_C2BPRIME_JSON = os.path.join(CT1_OUT, 'gate_c2bprime_results.json')
OUT_RESULTS_JSON = os.path.join(CT1_OUT, 't2_composer_frontier_results.json')
OUT_GATE_JSON = os.path.join(CT1_OUT, 'gate_t2_frontier_results.json')
DECISION_MD = os.path.join(CT1_OUT, 'DECISION5.md')

TARGET_GRID = [0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.80, 0.90]
MATCHED_POINTS = [0.50, 0.65, 0.80]
TOL = 0.02
MAX_ITER = 20
K_MULT = 0.5


def _json_default(o):
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f'Object of type {o.__class__.__name__} is not JSON serializable')


def pooled_ci(diff_list_of_arrays, seed=1997, b=10000):
    pooled = np.concatenate(diff_list_of_arrays).astype(float)
    n = len(pooled)
    boot = paired_bootstrap(pooled[None, :], n, seed=seed, b=b)[:, 0]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = boot_pvalue(boot)
    return {'mean': float(pooled.mean()), 'ci95': [float(lo), float(hi)], 'p_value': p, 'n': n}


def main():
    os.makedirs(CT1_OUT, exist_ok=True)
    check_gpu_idle('CONTROL-T1 Stage 2b T2 pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    n_items = load_meta()['n_items']

    with open(STAGE1_JSON) as f:
        stage1 = json.load(f)
    lambda_full_type = stage1['lambda_full_by_type']

    lookups, panel, name2idx = C1.load_attribute_data(device)
    match_vectors, pool_sizes = C1.build_match_vectors(lookups, panel, name2idx, device)
    model = C1.load_frozen_backbone(device, n_items)
    print("Loaded FROZEN W1a backbone (no training this phase)", flush=True)

    calib_npz = np.load(CALIB_CURVES_NPZ)
    calibrators = {}
    for req in C1.SINGLE_REQUESTS:
        rid = req['id']
        sat = calib_npz[f'{rid}__val_sat']
        lam = calib_npz[f'{rid}__val_lam']
        order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds='clip', increasing=True)
        iso.fit(sat[order], lam[order])
        calibrators[rid] = iso

    def naive_lambda_fn(atype, aval, s):
        return s * lambda_full_type[atype]

    val = load_split('val')
    test = load_split('test')
    va_seq, va_tgt = to_tensors(val)
    te_seq, te_tgt = to_tensors(test)
    va_seq, va_tgt = va_seq.to(device), va_tgt.to(device)
    te_seq, te_tgt = te_seq.to(device), te_tgt.to(device)

    t0 = time.time()
    per_request = []
    # pooled per-example diff arrays at each matched point, across all 18 requests
    pooled_diffs = {mp: [] for mp in MATCHED_POINTS}
    mean_curve_blam_sat, mean_curve_blam_hr10 = [], []
    mean_curve_comp_sat, mean_curve_comp_hr10 = [], []

    for req in C1.COMPOSED_REQUESTS:
        rid = req['id']
        attrs = req['attrs']

        # ---- B-lambda: existing 11-point s-grid, existing mechanism, unchanged ----
        blam = C2.composed_score_curve(model, te_seq, te_tgt, device, attrs, match_vectors,
                                        naive_lambda_fn, C1.S_GRID)
        blam_sat_curve = blam['joint_sat'].mean(axis=1)   # (11,)
        blam_hit_curve = blam['joint_hit']                 # (11, N)

        # ---- C2': closed-loop at each of the 8 pre-declared targets, warm-started AT target ----
        comp_sat_pts, comp_hit_pts, comp_feasible = [], [], []
        for target in TARGET_GRID:
            lam = {(a, v): float(calibrators[f'{a}:{v}'].predict([target])[0]) for a, v in attrs}
            converged = False
            for it in range(MAX_ITER):
                means = C2.composed_fixed_lambda_means(model, va_seq, va_tgt, device, attrs, match_vectors, lam)
                errs = {k: target - means['per_attr_sat'][f'{k[0]}:{k[1]}'] for k in lam}
                if all(abs(e) <= TOL for e in errs.values()):
                    converged = True
                    break
                for k in lam:
                    lam[k] = lam[k] + K_MULT * lambda_full_type[k[0]] * errs[k]
            comp_test = C2.composed_fixed_lambda_eval(model, te_seq, te_tgt, device, attrs, match_vectors, lam)
            comp_sat_pts.append(float(comp_test['joint_sat'].mean()))
            comp_hit_pts.append(comp_test['joint_hit'])
            comp_feasible.append(converged)
        comp_sat_curve = np.array(comp_sat_pts)            # (8,)
        comp_hit_curve = np.stack(comp_hit_pts, axis=0)     # (8, N)

        # ---- matched points ----
        row_matched = {}
        for mp in MATCHED_POINTS:
            blam_idx = int(np.argmin(np.abs(blam_sat_curve - mp)))
            comp_idx = TARGET_GRID.index(mp)
            diff = comp_hit_curve[comp_idx] - blam_hit_curve[blam_idx]
            pooled_diffs[mp].append(diff)
            row_matched[mp] = {
                'blambda_nearest_s': C1.S_GRID[blam_idx], 'blambda_achieved_sat_pct': float(blam_sat_curve[blam_idx] * 100),
                'blambda_HR10_pct': float(blam_hit_curve[blam_idx].mean() * 100),
                'c2prime_target_achieved_sat_pct': float(comp_sat_curve[comp_idx] * 100),
                'c2prime_feasible': comp_feasible[comp_idx],
                'c2prime_HR10_pct': float(comp_hit_curve[comp_idx].mean() * 100),
                'diff_pp': float(diff.mean() * 100),
            }

        per_request.append({
            'id': rid, 'hypothesis': req['hypothesis'],
            'blambda_sat_curve_pct': (blam_sat_curve * 100).tolist(),
            'blambda_HR10_curve_pct': (blam_hit_curve.mean(axis=1) * 100).tolist(),
            'c2prime_sat_curve_pct': (comp_sat_curve * 100).tolist(),
            'c2prime_HR10_curve_pct': (comp_hit_curve.mean(axis=1) * 100).tolist(),
            'c2prime_feasible_per_target': comp_feasible,
            'matched_points': row_matched,
        })
        mean_curve_blam_sat.append(blam_sat_curve); mean_curve_blam_hr10.append(blam_hit_curve.mean(axis=1))
        mean_curve_comp_sat.append(comp_sat_curve); mean_curve_comp_hr10.append(comp_hit_curve.mean(axis=1))
        print(f"  [T2 frontier] {rid} done ({time.time()-t0:.0f}s elapsed) "
              f"feasible_per_target={comp_feasible}", flush=True)

    print(f"T2 frontier sweep done in {time.time()-t0:.0f}s", flush=True)

    # ---- mean curves across the 18-request panel (Stage-1/W1b convention: average
    # satisfaction and HR10 independently at each grid INDEX) ----
    mean_blam_sat = np.mean(mean_curve_blam_sat, axis=0)
    mean_blam_hr10 = np.mean(mean_curve_blam_hr10, axis=0)
    mean_comp_sat = np.mean(mean_curve_comp_sat, axis=0)
    mean_comp_hr10 = np.mean(mean_curve_comp_hr10, axis=0)

    # ---- pooled bootstrap CI at each matched point ----
    matched_results = {}
    dominates_at = {}
    for mp in MATCHED_POINTS:
        r = pooled_ci(pooled_diffs[mp])
        matched_results[mp] = r
        dominates_at[mp] = r['ci95'][0] > 0  # CI lower bound strictly > 0

    n_dominant = sum(dominates_at.values())
    contiguous_pairs = [(0.50, 0.65), (0.65, 0.80)]
    contiguous_ok = (n_dominant == 3) or any(dominates_at[a] and dominates_at[b] for a, b in contiguous_pairs)
    verdict = 'PASS' if (n_dominant >= 2 and contiguous_ok) else 'FAIL'

    gate_result = {
        'gate': 'T2_frontier', 'component': "C2'_final_disposition",
        'criterion': "C2' survives ('retention-preserving composition') iff its curve "
                     "strictly dominates B-lambda's on a contiguous region covering >=2 of "
                     "the 3 matched points {50,65,80}% with pooled CIs excluding zero "
                     "(lower bound > 0). Otherwise FAIL, final.",
        'matched_points_pp': {str(int(mp*100)): {'mean_diff_pp': matched_results[mp]['mean'] * 100,
                                                   'ci95_pp': [c * 100 for c in matched_results[mp]['ci95']],
                                                   'p_value': matched_results[mp]['p_value'],
                                                   'n_pooled': matched_results[mp]['n'],
                                                   'dominates': dominates_at[mp]}
                               for mp in MATCHED_POINTS},
        'n_matched_points_dominant': n_dominant, 'contiguous_ok': contiguous_ok,
        'verdict': verdict,
    }

    # ---- descriptive infeasibility-vs-crowd-out table (existing outputs only) ----
    with open(GATE_C2BPRIME_JSON) as f:
        gate_c2bprime = json.load(f)
    infeasible_canonical = set(gate_c2bprime['infeasible_requests'])
    stage1_broken = {r['id']: r['worst_lt_half_best'] for r in stage1['criterion_2_composition_table']}
    detection_table = []
    for rid in [r['id'] for r in C1.COMPOSED_REQUESTS]:
        detection_table.append({
            'id': rid, 'stage1_crowd_out_flag': bool(stage1_broken.get(rid, False)),
            'stage2b_c2prime_infeasible_at_target_90pct': rid in infeasible_canonical,
        })
    n_stage1_flagged = sum(r['stage1_crowd_out_flag'] for r in detection_table)
    n_both = sum(r['stage1_crowd_out_flag'] and r['stage2b_c2prime_infeasible_at_target_90pct'] for r in detection_table)
    n_c2prime_only = sum((not r['stage1_crowd_out_flag']) and r['stage2b_c2prime_infeasible_at_target_90pct'] for r in detection_table)
    n_stage1_only = sum(r['stage1_crowd_out_flag'] and (not r['stage2b_c2prime_infeasible_at_target_90pct']) for r in detection_table)

    results = {
        'target_grid': TARGET_GRID, 's_grid': C1.S_GRID, 'matched_points': MATCHED_POINTS,
        'per_request': per_request,
        'mean_curves': {
            'blambda_sat_pct': (mean_blam_sat * 100).tolist(), 'blambda_HR10_pct': (mean_blam_hr10 * 100).tolist(),
            'c2prime_sat_pct': (mean_comp_sat * 100).tolist(), 'c2prime_HR10_pct': (mean_comp_hr10 * 100).tolist(),
        },
        'gate_T2': gate_result,
        'infeasibility_vs_crowdout_table': detection_table,
        'infeasibility_vs_crowdout_summary': {
            'n_stage1_flagged_3attr_crowdout': n_stage1_flagged,
            'n_detected_by_both': n_both, 'n_c2prime_only': n_c2prime_only, 'n_stage1_only': n_stage1_only,
        },
    }
    with open(OUT_RESULTS_JSON, 'w') as f:
        json.dump(results, f, indent=2, default=_json_default)
    with open(OUT_GATE_JSON, 'w') as f:
        json.dump(gate_result, f, indent=2, default=_json_default)
    print(json.dumps(gate_result, indent=2, default=_json_default))
    print(json.dumps(results['infeasibility_vs_crowdout_summary'], indent=2, default=_json_default))

    action = ("C2' dominates B-lambda on a contiguous majority of the matched satisfaction "
              "points with CIs excluding zero -- C2' is retained as a surviving component "
              "('retention-preserving composition'), a narrower claim than full composition "
              "success." if verdict == 'PASS' else
              "C2' does not dominate B-lambda on a contiguous majority of the matched "
              "points -- per the pre-registered criterion, the composer is a characterized "
              "negative, FINAL. No further composer work occurs regardless of near-misses. "
              "Stage 3 proceeds scoped to the calibrator (C1+C1b) plus the composition/"
              "diversity failure characterizations (Stage 2, 2b, and this frontier).")
    entry = f"""
## {date.today().isoformat()} — T2 result: composer frontier + final disposition

**Criterion (verbatim from the T2 pre-registration above):** {gate_result['criterion']}

**Matched points (pooled bootstrap, b=10,000, N per point = 18 requests x 15,000 =
270,000, same non-independence caveat as before):**
{json.dumps(gate_result['matched_points_pp'], indent=2)}

**Dominant at {n_dominant}/3 matched points; contiguous requirement met: {contiguous_ok}.**

**Verdict: {verdict}.**

**Action taken:** {action}

**Descriptive: infeasibility detection vs. Stage 1 crowd-out flags (existing outputs
only, no gate).** Stage 1 flagged {n_stage1_flagged}/18 composed requests as crowd-out
broken (worst-attribute satisfaction <50% of best, at s=1.0, criterion (ii)'s underlying
per-request check). Stage 2b's C2' (at target=90%, the canonical run) declared
{len(infeasible_canonical)}/18 infeasible. Overlap: {n_both} detected by both,
{n_c2prime_only} detected by C2' only (not flagged by Stage 1's binary threshold),
{n_stage1_only} flagged by Stage 1 only (not infeasible for C2'). Full table in
`{os.path.basename(OUT_RESULTS_JSON)}`.
"""
    with open(DECISION_MD, 'a') as f:
        f.write(entry)
    print(f"\nT2 verdict: {verdict}")
    print(f"Appended dated entry to {DECISION_MD}")
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
