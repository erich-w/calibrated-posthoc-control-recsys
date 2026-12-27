"""CONTROL_T1_HANDOFF.md Stage 2b (owner-authorized; see `control_t1/outputs/
DECISION5.md`'s 2026-07-17 pre-registration -- read that before editing this
file). C3' component: quota-constrained diversity selection.

Replaces C3's lambda-tradeoff MMR (Gate C2c FAIL -- satisfaction fell off a
cliff before diversity had room to act) with STRUCTURAL satisfaction: an
enlarged pool_k=200 candidate pool (4x C3's 50) at C1's calibrated lambda_60
(unchanged), split into match_pool/nonmatch_pool by construction; quota =
round(0.60*10) = 6 slots filled greedily from match_pool, 4 from
nonmatch_pool, each maximizing 0.5*normalized_backbone_score +
0.5*(1-max_similarity_to_selected) (same similarity as C3: 0.5*same genre +
0.5*(1-normalized V/A distance)), diversity state carried across both
sub-pool phases. Satisfaction is EXACTLY 60% by construction -- no sweep
needed, a single operating point per request.

Usage:
    conda run -n posthoc-control python control_t1/stage2b_redesign/stage2b_c3prime_quota_diversity.py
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
OUT_RESULTS_JSON = os.path.join(CT1_OUT, 'stage2b_c3prime_results.json')
OUT_GATE_JSON = os.path.join(CT1_OUT, 'gate_c2cprime_results.json')
DECISION_MD = os.path.join(CT1_OUT, 'DECISION5.md')

TARGET_SAT = 0.60
POOL_K = 200
QUOTA = round(TARGET_SAT * 10)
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
def quota_eval_for_value(model, seq_all, tgt_all, device, vec, lam60, genre_id_np, va_np,
                          va_scale, n_items):
    n = seq_all.shape[0]
    hit_quota = np.zeros(n, dtype=np.float32)
    hit_blam = np.zeros(n, dtype=np.float32)
    sat_quota = np.zeros(n, dtype=np.float32)
    cov_mask = np.zeros(n_items + 1, dtype=bool)
    n_relaxed = 0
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

        # B-lambda's own top-10 within the SAME pool (top-10 by boosted score, no re-rank)
        blam_top = pool_idx_np[:, :10]
        hit_blam[off:off + bsz] = (blam_top == tgt_np[:, None]).any(1)

        match_mask = (vec.cpu().numpy()[pool_idx_np] > 0)
        sim = C2.compute_pool_similarity(pool_idx_np, genre_id_np, va_np, va_scale)
        top_item_idx, relaxed = C2.quota_select(pool_idx_np, pool_val_np, sim, match_mask, QUOTA, k=10)
        n_relaxed += int(relaxed.sum())

        hit_quota[off:off + bsz] = (top_item_idx == tgt_np[:, None]).any(1)
        sat_quota[off:off + bsz] = (vec.cpu().numpy()[top_item_idx] > 0).mean(1)
        cov_mask[top_item_idx.ravel()] = True
        off += bsz
        del logits
    coverage_pct = 100.0 * cov_mask.sum() / n_items
    return {'hit_quota': hit_quota, 'hit_blam': hit_blam, 'sat_quota': sat_quota,
            'coverage_pct': coverage_pct, 'n_relaxed': n_relaxed}


def main():
    os.makedirs(CT1_OUT, exist_ok=True)
    check_gpu_idle('CONTROL-T1 Stage 2b C3prime pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    n_items = load_meta()['n_items']

    with open(GATE_C2A_JSON) as f:
        gate_c2a = json.load(f)
    if gate_c2a['verdict'] != 'PASS':
        print("STOP: Gate C2a did not PASS -- no calibrated lambda_60 available.")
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
    print(f"va_scale = {va_scale:.3f}, pool_k={POOL_K}, quota={QUOTA}/10", flush=True)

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
        res = quota_eval_for_value(model, te_seq, te_tgt, device, vec, lam60,
                                    genre_id_np, va_np, va_scale, n_items)
        hr10_ci = C2.matched_operating_point_ci(res['hit_quota'], res['hit_blam'])
        cov_gap = unsteered_coverage_pct - res['coverage_pct']
        row = {
            'id': rid, 'lambda_60': lam60,
            'achieved_satisfaction_pct': float(res['sat_quota'].mean() * 100),
            'coverage_pct': res['coverage_pct'], 'unsteered_coverage_pct': unsteered_coverage_pct,
            'coverage_gap_pp': cov_gap, 'n_quota_relaxed': res['n_relaxed'],
            'blambda_HR10_pct': float(res['hit_blam'].mean() * 100),
            'quota_HR10_pct': float(res['hit_quota'].mean() * 100),
            'HR10_diff_pp': hr10_ci['mean_diff'] * 100,
            'HR10_diff_ci95_pp': [hr10_ci['ci95'][0] * 100, hr10_ci['ci95'][1] * 100],
            'HR10_diff_p': hr10_ci['p_value'],
        }
        per_request.append(row)
        print(f"  [C3' quota] {rid}: sat={row['achieved_satisfaction_pct']:.2f}% "
              f"cov={row['coverage_pct']:.2f}% (gap={cov_gap:.2f}pp) "
              f"HR10_diff={row['HR10_diff_pp']:+.2f}pp CI={row['HR10_diff_ci95_pp']} "
              f"relaxed={res['n_relaxed']}", flush=True)

    print(f"C3' quota sweep done in {time.time()-t0:.0f}s", flush=True)

    mean_cov_gap = float(np.mean([r['coverage_gap_pp'] for r in per_request]))
    n_cov_within_5pp = sum(1 for r in per_request if abs(r['coverage_gap_pp']) <= GATE_COV_GAP_PP)
    hr10_ci_lowers = [r['HR10_diff_ci95_pp'][0] for r in per_request]
    mean_hr10_ci_lower = float(np.mean(hr10_ci_lowers))
    n_hr10_within_ci = sum(1 for lo in hr10_ci_lowers if lo >= GATE_HR10_CI_FLOOR_PP)

    pass_a = abs(mean_cov_gap) <= GATE_COV_GAP_PP
    pass_b = mean_hr10_ci_lower >= GATE_HR10_CI_FLOOR_PP
    verdict = 'PASS' if (pass_a and pass_b) else 'FAIL'

    gate_result = {
        'gate': "C2c'", 'component': "C3'_quota_diversity",
        'criterion': f'(a) mean coverage gap at the structural 60% satisfaction operating '
                     f'point within +-{GATE_COV_GAP_PP}pp of unsteered backbone coverage '
                     f'({unsteered_coverage_pct:.2f}%); (b) HR@10 retention within CI of '
                     f'B-lambda at the same point (mean CI lower bound >= '
                     f'{GATE_HR10_CI_FLOOR_PP}pp). Both required.',
        'pool_k': POOL_K, 'quota': QUOTA,
        'mean_coverage_gap_pp': mean_cov_gap, 'n_requests_cov_within_5pp': n_cov_within_5pp,
        'n_requests_total': len(per_request),
        'mean_hr10_ci_lower_bound_pp': mean_hr10_ci_lower, 'n_requests_hr10_within_ci': n_hr10_within_ci,
        'pass_a_coverage': pass_a, 'pass_b_hr10_retention': pass_b,
        'verdict': verdict,
    }
    with open(OUT_GATE_JSON, 'w') as f:
        json.dump(gate_result, f, indent=2, default=_json_default)
    with open(OUT_RESULTS_JSON, 'w') as f:
        json.dump({'per_request': per_request, 'gate_C2cprime': gate_result}, f, indent=2, default=_json_default)
    print(json.dumps(gate_result, indent=2, default=_json_default))

    action = ("Quota-constrained diversity selection clears both sub-clauses; C3' SURVIVES "
              "its gate -- structural satisfaction avoided the cliff mechanism that broke "
              "C3, and coverage recovers to within the tight band." if verdict == 'PASS' else
              "Quota-constrained diversity selection failed its gate -- reported as failed "
              "and dropped. Both diversity designs (C3, C3') have now failed.")
    entry = f"""
## {date.today().isoformat()} — Gate C2c' (CONTROL-T1 Stage 2b, C3' component:
quota-constrained diversity selection, pool_k={POOL_K}, quota={QUOTA}/10, lambda_60 from
C1's calibrator, 19-request single-attribute panel, structural 60% satisfaction)

**Criterion:** {gate_result['criterion']}

**(a) Coverage:** mean gap = {mean_cov_gap:+.2f}pp (needs |gap|<={GATE_COV_GAP_PP}pp);
{n_cov_within_5pp}/{len(per_request)} requests individually clear it. Pass: {pass_a}.

**(b) HR@10 retention:** mean 95%-CI lower bound of (quota-B-lambda) HR@10 diff =
{mean_hr10_ci_lower:+.2f}pp (needs >={GATE_HR10_CI_FLOOR_PP}pp); {n_hr10_within_ci}/
{len(per_request)} requests individually clear that floor. Pass: {pass_b}.

**Verdict: {verdict}.**

**Action taken:** {action}
"""
    with open(DECISION_MD, 'a') as f:
        f.write(entry)
    print(f"\nGate C2c': {verdict}")
    print(f"Appended dated entry to {DECISION_MD}")
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
