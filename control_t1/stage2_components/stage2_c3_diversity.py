"""CONTROL_T1_HANDOFF.md §2, C3 component (diversity module) + Gate C2c.

Licensed by Gate C1's criterion (iii) (coverage collapse fired: 16.51pp gap
at matched 60% satisfaction, >=15pp threshold).

Design: MMR-style re-rank inside the steered candidate set, per attribute
value. For each of the 19 single-attribute requests: (1) use C1's calibrated
lambda at target satisfaction 60% (Gate C2a, PASS) to build a POOL_K=50
candidate set (top-50 by boosted score' = logit + lambda_60*match_a -- this
IS "the steered candidate set" the handoff names); (2) MMR-rerank the top-10
out of that pool, sweeping mmr_lambda in [0,1] (1.0 = pure relevance, reduces
to plain B-lambda's own top-10 within the pool -- an internal consistency
check; 0.0 = pure diversity). Similarity(i,j) = 0.5*1[same genre] +
0.5*(1 - normalized V/A distance) -- the SAME notion of similarity Stage 1's
own coverage criterion measured (genre_dispersion, va_dispersion), so C3's
objective and Stage 1's diagnostic metric are one thing, not two.

Matched-operating-point discipline (cf. the W1b adjudication lesson, cited
per CONTROL_T1_HANDOFF.md §1.3's own docstring instruction): satisfaction can
only fall (relative to the pool's calibrated ~60% starting point) as
mmr_lambda decreases from 1.0, while coverage generally rises -- interpolate
the coverage-vs-satisfaction curve (over the mmr_lambda sweep) at EXACTLY 60%
satisfaction, mirroring Stage 1's own criterion-(iii) methodology exactly so
the comparison is apples-to-apples with the 16.51pp gap that licensed this
component.

GATE C2c (two independent sub-clauses, both required):
  (a) coverage at matched 60% satisfaction within 5pp of unsteered backbone
      coverage (62.00%, from Stage 1).
  (b) HR@10 retention within CI of B-lambda's OWN HR@10 at the same matched
      60% satisfaction operating point (paired bootstrap b=10,000, per
      request; gate's aggregate check = mean CI lower bound >= -2pp, same
      convention as Gate C2b).

Usage:
    conda run -n posthoc-control python control_t1/stage2_components/stage2_c3_diversity.py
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
from probes.common_safety import check_gpu_idle, rss_bytes  # noqa: E402
from train_plain_sasrec import to_tensors  # noqa: E402
import common as C1  # noqa: E402
import common2 as C2  # noqa: E402

CT1_OUT = C1.CT1_OUT
STAGE1_JSON = os.path.join(CT1_OUT, 'stage1_results.json')
CALIB_CURVES_NPZ = os.path.join(CT1_OUT, 'stage2_c1_calibrator_curves.npz')
GATE_C2A_JSON = os.path.join(CT1_OUT, 'gate_c2a_results.json')
OUT_RESULTS_JSON = os.path.join(CT1_OUT, 'stage2_c3_diversity_results.json')
OUT_GATE_JSON = os.path.join(CT1_OUT, 'gate_c2c_results.json')
DECISION_MD = os.path.join(CT1_OUT, 'DECISION5.md')

TARGET_SAT = 0.60
POOL_K = 50
MMR_GRID = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]
GATE_COV_GAP_PP = 5.0
GATE_HR10_CI_FLOOR_PP = -2.0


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


@torch.no_grad()
def mmr_sweep_for_value(model, seq_all, tgt_all, device, vec, lam60, genre_id_np, va_np,
                         va_scale, n_items):
    n = seq_all.shape[0]
    nM = len(MMR_GRID)
    hit = np.zeros((nM, n), dtype=np.float32)
    sat = np.zeros((nM, n), dtype=np.float32)
    cov_mask = [np.zeros(n_items + 1, dtype=bool) for _ in range(nM)]
    vec_np = vec.cpu().numpy()
    off = 0
    for i in range(0, n, C1.EVAL_BATCH):
        seq = seq_all[i:i + C1.EVAL_BATCH].to(device)
        bsz = seq.shape[0]
        tgt = tgt_all[i:i + bsz].to(device)
        logits = model(seq)
        logits[:, 0] = -1e30
        boosted = logits + lam60 * vec
        pool_val, pool_idx = torch.topk(boosted, POOL_K, dim=1)
        pool_val_np = pool_val.cpu().numpy()
        pool_idx_np = pool_idx.cpu().numpy()
        tgt_np = tgt.cpu().numpy()
        # similarity matrix computed ONCE per batch, reused across the whole mmr_lambda sweep
        sim = C2.compute_pool_similarity(pool_idx_np, genre_id_np, va_np, va_scale)
        for mi, mmr_lam in enumerate(MMR_GRID):
            top_item_idx = C2.mmr_select(pool_idx_np, pool_val_np, sim, mmr_lam, k=10)
            hit[mi, off:off + bsz] = (top_item_idx == tgt_np[:, None]).any(1)
            match_of_top = (vec_np[top_item_idx] > 0).mean(1)
            sat[mi, off:off + bsz] = match_of_top
            for row in top_item_idx:
                cov_mask[mi][row] = True
        off += bsz
        del logits
    coverage_pct = np.array([100.0 * m.sum() / n_items for m in cov_mask])
    return {'hit': hit, 'sat': sat, 'coverage_pct': coverage_pct}


def main():
    os.makedirs(CT1_OUT, exist_ok=True)
    check_gpu_idle('CONTROL-T1 Stage 2 C3 pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    n_items = load_meta()['n_items']

    with open(GATE_C2A_JSON) as f:
        gate_c2a = json.load(f)
    if gate_c2a['verdict'] != 'PASS':
        print("STOP: Gate C2a did not PASS -- diversity module has no calibrated lambda_60 "
              "to build its candidate pools from.")
        sys.exit(1)

    with open(STAGE1_JSON) as f:
        stage1 = json.load(f)
    unsteered_coverage_pct = stage1['unsteered']['coverage_pct']

    lookups, panel, name2idx = C1.load_attribute_data(device)
    match_vectors, pool_sizes = C1.build_match_vectors(lookups, panel, name2idx, device)
    genre_id_np = lookups['genre_id']
    va_np = lookups['va']
    va_valid_mask = lookups['va_valid_mask']
    model = C1.load_frozen_backbone(device, n_items)
    print("Loaded FROZEN W1a backbone (no training this phase)", flush=True)

    va_scale = C2.estimate_va_scale(va_np, va_valid_mask)
    print(f"MMR va_scale (90th pct pairwise V/A distance, 4000-item sample) = {va_scale:.3f}", flush=True)

    calib_npz = np.load(CALIB_CURVES_NPZ)
    lambda_60 = {}
    for req in C1.SINGLE_REQUESTS:
        rid = req['id']
        sat = calib_npz[f'{rid}__val_sat']
        lam = calib_npz[f'{rid}__val_lam']
        order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds='clip', increasing=True)
        iso.fit(sat[order], lam[order])
        lambda_60[rid] = float(iso.predict([TARGET_SAT])[0])

    test = load_split('test')
    te_seq, te_tgt = to_tensors(test)

    t0 = time.time()
    per_request = []
    for req in C1.SINGLE_REQUESTS:
        rid = req['id']
        atype, aval = req['attrs'][0]
        vec = match_vectors[(atype, aval)]
        lam60 = lambda_60[rid]
        sweep = mmr_sweep_for_value(model, te_seq, te_tgt, device, vec, lam60,
                                     genre_id_np, va_np, va_scale, n_items)
        sat_curve = sweep['sat'].mean(axis=1)
        hr10_curve = sweep['hit'].mean(axis=1)
        cov_curve = sweep['coverage_pct']

        # interpolate coverage at exactly 60% satisfaction (curve is sorted by mmr_lambda
        # descending in MMR_GRID; satisfaction is non-increasing as mmr_lambda decreases,
        # so sort by satisfaction ascending for np.interp)
        order = np.argsort(sat_curve)
        cov_at_60 = float(np.interp(TARGET_SAT, sat_curve[order], cov_curve[order]))
        nearest_mi = int(np.argmin(np.abs(sat_curve - TARGET_SAT)))

        # B-lambda's own per-example HR10 at its calibrated lambda_60 (mmr_lambda=1.0 point,
        # index 0 of MMR_GRID, IS B-lambda's own top-10 within the pool by construction)
        blam_hit_pe = sweep['hit'][0]
        mmr_hit_pe = sweep['hit'][nearest_mi]
        hr10_ci = C2.matched_operating_point_ci(mmr_hit_pe, blam_hit_pe)

        row = {
            'id': rid, 'lambda_60': lam60,
            'mmr_grid': MMR_GRID, 'satisfaction_curve_pct': (sat_curve * 100).tolist(),
            'HR10_curve_pct': (hr10_curve * 100).tolist(), 'coverage_curve_pct': cov_curve.tolist(),
            'coverage_pct_at_60pct_satisfaction': cov_at_60,
            'unsteered_coverage_pct': unsteered_coverage_pct,
            'coverage_gap_pp': unsteered_coverage_pct - cov_at_60,
            'nearest_mmr_lambda': MMR_GRID[nearest_mi],
            'achieved_satisfaction_pct_at_nearest': float(sat_curve[nearest_mi] * 100),
            'blambda_HR10_pct': float(blam_hit_pe.mean() * 100),
            'mmr_HR10_pct_at_matched_satisfaction': float(mmr_hit_pe.mean() * 100),
            'HR10_diff_pp': hr10_ci['mean_diff'] * 100,
            'HR10_diff_ci95_pp': [hr10_ci['ci95'][0] * 100, hr10_ci['ci95'][1] * 100],
            'HR10_diff_p': hr10_ci['p_value'],
        }
        per_request.append(row)
        print(f"  [C3 MMR] {rid}: cov_at_60={cov_at_60:.2f}% (unsteered={unsteered_coverage_pct:.2f}%, "
              f"gap={row['coverage_gap_pp']:.2f}pp) HR10_diff={row['HR10_diff_pp']:+.2f}pp "
              f"CI={row['HR10_diff_ci95_pp']}", flush=True)

    print(f"MMR sweep done in {time.time()-t0:.0f}s", flush=True)

    mean_cov_gap = float(np.mean([r['coverage_gap_pp'] for r in per_request]))
    n_cov_within_5pp = sum(1 for r in per_request if abs(r['coverage_gap_pp']) <= GATE_COV_GAP_PP)
    hr10_ci_lowers = [r['HR10_diff_ci95_pp'][0] for r in per_request]
    mean_hr10_ci_lower = float(np.mean(hr10_ci_lowers))
    n_hr10_within_ci = sum(1 for lo in hr10_ci_lowers if lo >= GATE_HR10_CI_FLOOR_PP)

    pass_a = abs(mean_cov_gap) <= GATE_COV_GAP_PP
    pass_b = mean_hr10_ci_lower >= GATE_HR10_CI_FLOOR_PP
    verdict = 'PASS' if (pass_a and pass_b) else 'FAIL'

    gate_result = {
        'gate': 'C2c', 'component': 'C3_diversity_module',
        'criterion': f'(a) mean coverage gap at matched 60% satisfaction within '
                     f'+-{GATE_COV_GAP_PP}pp of unsteered backbone coverage '
                     f'({unsteered_coverage_pct:.2f}%); (b) HR@10 retention within CI of '
                     f'B-lambda at the same matched satisfaction (mean CI lower bound >= '
                     f'{GATE_HR10_CI_FLOOR_PP}pp). Both required.',
        'mean_coverage_gap_pp': mean_cov_gap, 'n_requests_cov_within_5pp': n_cov_within_5pp,
        'n_requests_total': len(per_request),
        'mean_hr10_ci_lower_bound_pp': mean_hr10_ci_lower, 'n_requests_hr10_within_ci': n_hr10_within_ci,
        'pass_a_coverage': pass_a, 'pass_b_hr10_retention': pass_b,
        'verdict': verdict,
    }
    with open(OUT_GATE_JSON, 'w') as f:
        json.dump(gate_result, f, indent=2, default=_json_default)
    with open(OUT_RESULTS_JSON, 'w') as f:
        json.dump({'per_request': per_request, 'gate_C2c': gate_result}, f, indent=2, default=_json_default)
    print(json.dumps(gate_result, indent=2, default=_json_default))

    action = ("MMR diversity module clears both sub-clauses; C3 SURVIVES its gate -- "
              "restores coverage to within the tight band while retaining B-lambda's "
              "accuracy at the same operating point." if verdict == 'PASS' else
              "Diversity module failed its gate -- reported as failed and dropped, per the "
              "handoff's standing rule.")
    entry = f"""
## {date.today().isoformat()} — Gate C2c (CONTROL-T1 §2, C3 component: MMR-style
diversity module inside the steered candidate set, lambda_60 from C1's calibrator,
19-request single-attribute panel, matched 60% satisfaction)

**Criterion:** {gate_result['criterion']}

**(a) Coverage:** mean gap = {mean_cov_gap:+.2f}pp (needs |gap|<={GATE_COV_GAP_PP}pp);
{n_cov_within_5pp}/{len(per_request)} requests individually clear it. Pass: {pass_a}.

**(b) HR@10 retention:** mean 95%-CI lower bound of (MMR-B-lambda) HR@10 diff at matched
satisfaction = {mean_hr10_ci_lower:+.2f}pp (needs >={GATE_HR10_CI_FLOOR_PP}pp);
{n_hr10_within_ci}/{len(per_request)} requests individually clear that floor. Pass: {pass_b}.

**Verdict: {verdict}.**

**Action taken:** {action}
"""
    with open(DECISION_MD, 'a') as f:
        f.write(entry)
    print(f"\nGate C2c: {verdict}")
    print(f"Appended dated entry to {DECISION_MD}")
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
