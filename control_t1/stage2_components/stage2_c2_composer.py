"""CONTROL_T1_HANDOFF.md §2, C2 component (composer) + Gate C2b.

Owner-directed component (see `control_t1/outputs/DECISION5.md`'s
2026-07-16 "Owner-directed scope decision" entry -- Gate C1's criterion (ii)
did not formally license this component; the owner asked for it anyway given
the out-of-criterion 3-attribute crowding-out finding).

Design (the handoff's pre-declared small space: "score-standardization per
attribute, then either weighted sum with calibrated weights or lexicographic
soft-constraints" -- weighted-sum branch chosen, building directly on C1):
composer score'(item) = raw_logit(item) + sum_a lambda_C1(s, a) * match_a(item),
where lambda_C1(s, a) is C1's PER-VALUE isotonic calibrator (Gate C2a, PASS)
evaluated at the SAME s for every attribute in the request (matched joint
strength -- identical convention to Stage 1's criterion (ii) and to B-lambda's
own s=1.0 reference point here). This is deliberately the smallest change
that could fix Stage 1's diagnosed mechanism (V/A's continuous match gets a
smaller EFFECTIVE boost than a categorical attribute's hard binary match at
the same naive lambda): C1's calibrator already learned, per value, exactly
how much lambda that value needs to reach a given satisfaction -- composing
with those calibrated lambdas (instead of a shared s*lambda_full_type) is the
natural "normalization" the handoff asks for, with no extra free parameters.

Both B-lambda (recomputed here, not reused from Stage 1's JSON, because Gate
C2b's bootstrap needs PER-EXAMPLE arrays which Stage 1 did not persist) and
the composer are evaluated via the SAME `composed_score_curve` code path
(common2.py) so the comparison is apples-to-apples.

GATE C2b (two independent sub-clauses, both required):
  (a) mean worst-attribute-satisfaction improvement over B-lambda, at matched
      joint strength s=1.0, across the FULL 18-request composed panel (2-attr
      + 3-attr; not restricted to the 12 two-attr requests C1's criterion (ii)
      used -- the composer's job is literally to fix what showed up on BOTH
      panels, especially the 3-attr crowding-out) >= 15pp. "Worst attribute"
      per request = whichever attribute has the LOWER mean satisfaction under
      B-lambda at s=1.0 (B-lambda's own reference point defines the identity
      being tracked; the composer is then judged on that SAME attribute, not
      whichever is worst for itself -- a stricter, fairer test).
  (b) HR@10 retention within CI of B-lambda at matched joint SATISFACTION
      (not matched s): for each request, find B-lambda's joint satisfaction at
      s=1.0, locate the composer's nearest s-grid point reaching that same
      satisfaction, and paired-bootstrap (b=10,000) the per-example HR@10 hit
      difference there. "Within CI" = the 95% CI of (composer-B-lambda)
      excludes a materially negative retention loss, operationalized as: CI
      lower bound >= -2pp (mirrors the 2pp coarse-parity threshold
      eval_w1b_frontier.py used for its own matched-satisfaction check).
      Holm correction (alpha=0.05) applied across the 18-request family for
      the per-request significance calls; the gate's own pass/fail uses the
      pre-registered aggregate rule above the per-request table.

Usage:
    conda run -n posthoc-control python control_t1/stage2_components/stage2_c2_composer.py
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

from legacy_io.loaders import load_meta  # noqa: E402
from legacy_io.significance import holm  # noqa: E402
from probes.common_safety import check_gpu_idle, rss_bytes  # noqa: E402
import common as C1  # noqa: E402
import common2 as C2  # noqa: E402

CT1_OUT = C1.CT1_OUT
STAGE1_JSON = os.path.join(CT1_OUT, 'stage1_results.json')
CALIB_CURVES_NPZ = os.path.join(CT1_OUT, 'stage2_c1_calibrator_curves.npz')
GATE_C2A_JSON = os.path.join(CT1_OUT, 'gate_c2a_results.json')
OUT_RESULTS_JSON = os.path.join(CT1_OUT, 'stage2_c2_composer_results.json')
OUT_GATE_JSON = os.path.join(CT1_OUT, 'gate_c2b_results.json')
DECISION_MD = os.path.join(CT1_OUT, 'DECISION5.md')

S_MATCHED = 1.0
GATE_SAT_IMPROVE_PP = 15.0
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


def main():
    os.makedirs(CT1_OUT, exist_ok=True)
    check_gpu_idle('CONTROL-T1 Stage 2 C2 pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    n_items = load_meta()['n_items']

    with open(GATE_C2A_JSON) as f:
        gate_c2a = json.load(f)
    if gate_c2a['verdict'] != 'PASS':
        print("STOP: Gate C2a (calibrator) did not PASS -- composer has no calibrated "
              "lambdas to build on. Per the handoff, a failed component is reported and "
              "dropped; composer cannot proceed without it.")
        sys.exit(1)

    with open(STAGE1_JSON) as f:
        stage1 = json.load(f)
    lambda_full_type = stage1['lambda_full_by_type']

    lookups, panel, name2idx = C1.load_attribute_data(device)
    match_vectors, pool_sizes = C1.build_match_vectors(lookups, panel, name2idx, device)
    model = C1.load_frozen_backbone(device, n_items)
    print("Loaded FROZEN W1a backbone (no training this phase)", flush=True)

    # refit C1's per-value isotonic calibrators from the persisted VAL curves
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

    def calibrated_lambda_fn(atype, aval, s):
        return float(calibrators[f'{atype}:{aval}'].predict([s])[0])

    def naive_lambda_fn(atype, aval, s):
        return s * lambda_full_type[atype]

    from legacy_io.loaders import load_split
    from train_plain_sasrec import to_tensors
    test = load_split('test')
    te_seq, te_tgt = to_tensors(test)

    t0 = time.time()
    per_request = []
    for req in C1.COMPOSED_REQUESTS:
        rid = req['id']
        attrs = req['attrs']
        blam = C2.composed_score_curve(model, te_seq, te_tgt, device, attrs, match_vectors,
                                        naive_lambda_fn, C1.S_GRID)
        comp = C2.composed_score_curve(model, te_seq, te_tgt, device, attrs, match_vectors,
                                        calibrated_lambda_fn, C1.S_GRID)
        s_idx1 = C1.S_GRID.index(S_MATCHED)

        # (a) worst-attribute (by B-lambda's own s=1.0 ranking) satisfaction improvement
        blam_attr_means = {k: float(v[s_idx1].mean()) for k, v in blam['per_attr_sat'].items()}
        worst_attr = min(blam_attr_means, key=blam_attr_means.get)
        blam_worst_pe = blam['per_attr_sat'][worst_attr][s_idx1]
        comp_worst_pe = comp['per_attr_sat'][worst_attr][s_idx1]
        improve_pp = float((comp_worst_pe.mean() - blam_worst_pe.mean()) * 100)
        sat_ci = C2.matched_operating_point_ci(comp_worst_pe, blam_worst_pe)

        # (b) HR@10 retention at matched joint SATISFACTION (not matched s)
        blam_sat_at_1 = float(blam['joint_sat'][s_idx1].mean())
        comp_joint_sat_curve = comp['joint_sat'].mean(axis=1)
        nearest_si = int(np.argmin(np.abs(comp_joint_sat_curve - blam_sat_at_1)))
        blam_hit_pe = blam['joint_hit'][s_idx1]
        comp_hit_pe = comp['joint_hit'][nearest_si]
        hr10_ci = C2.matched_operating_point_ci(comp_hit_pe, blam_hit_pe)

        row = {
            'id': rid, 'hypothesis': req['hypothesis'],
            'worst_attribute_by_blambda': worst_attr,
            'blambda_worst_attr_satisfaction_pct': float(blam_worst_pe.mean() * 100),
            'composer_worst_attr_satisfaction_pct': float(comp_worst_pe.mean() * 100),
            'worst_attr_improvement_pp': improve_pp,
            'worst_attr_improvement_ci95_pp': [sat_ci['ci95'][0] * 100, sat_ci['ci95'][1] * 100],
            'worst_attr_improvement_p': sat_ci['p_value'],
            'blambda_joint_satisfaction_pct_at_s1': blam_sat_at_1 * 100,
            'composer_matched_s': C1.S_GRID[nearest_si],
            'composer_joint_satisfaction_pct_at_matched_s': float(comp_joint_sat_curve[nearest_si] * 100),
            'blambda_HR10_pct_at_s1': float(blam_hit_pe.mean() * 100),
            'composer_HR10_pct_at_matched_s': float(comp_hit_pe.mean() * 100),
            'HR10_diff_pp': hr10_ci['mean_diff'] * 100,
            'HR10_diff_ci95_pp': [hr10_ci['ci95'][0] * 100, hr10_ci['ci95'][1] * 100],
            'HR10_diff_p': hr10_ci['p_value'],
        }
        per_request.append(row)
        print(f"  [C2 composer] {rid}: worst_attr={worst_attr} improve={improve_pp:+.2f}pp "
              f"(p={sat_ci['p_value']:.4f}) HR10_diff={row['HR10_diff_pp']:+.2f}pp "
              f"(CI={row['HR10_diff_ci95_pp']})", flush=True)

    print(f"Composer sweep done in {time.time()-t0:.0f}s", flush=True)

    # Holm correction over the 18-request family, per-request significance of the
    # worst-attribute-satisfaction improvement (two-sided, from the bootstrap p-values)
    pvals = [r['worst_attr_improvement_p'] for r in per_request]
    reject, adj_p = holm(pvals)
    for r, rj, ap in zip(per_request, reject, adj_p):
        r['holm_significant_improvement'] = bool(rj)
        r['holm_adjusted_p'] = float(ap)

    mean_improve_pp = float(np.mean([r['worst_attr_improvement_pp'] for r in per_request]))
    n_improved_ge15 = sum(1 for r in per_request if r['worst_attr_improvement_pp'] >= 15.0)
    hr10_ci_lowers = [r['HR10_diff_ci95_pp'][0] for r in per_request]
    n_hr10_within_ci = sum(1 for lo in hr10_ci_lowers if lo >= GATE_HR10_CI_FLOOR_PP)
    mean_hr10_ci_lower = float(np.mean(hr10_ci_lowers))

    pass_a = mean_improve_pp >= GATE_SAT_IMPROVE_PP
    pass_b = mean_hr10_ci_lower >= GATE_HR10_CI_FLOOR_PP
    verdict = 'PASS' if (pass_a and pass_b) else 'FAIL'

    gate_result = {
        'gate': 'C2b', 'component': 'C2_composer',
        'criterion': f'(a) mean worst-attribute satisfaction improvement over B-lambda at '
                     f'matched joint strength (s={S_MATCHED}) across the 18-request composed '
                     f'panel >= {GATE_SAT_IMPROVE_PP}pp; (b) HR@10 retention within CI of '
                     f'B-lambda at matched joint satisfaction (mean CI lower bound >= '
                     f'{GATE_HR10_CI_FLOOR_PP}pp). Both required.',
        'mean_worst_attr_improvement_pp': mean_improve_pp,
        'n_requests_individually_ge_15pp': n_improved_ge15, 'n_requests_total': len(per_request),
        'mean_hr10_ci_lower_bound_pp': mean_hr10_ci_lower,
        'n_requests_hr10_within_ci': n_hr10_within_ci,
        'pass_a_satisfaction_improvement': pass_a, 'pass_b_hr10_retention': pass_b,
        'verdict': verdict,
    }
    with open(OUT_GATE_JSON, 'w') as f:
        json.dump(gate_result, f, indent=2, default=_json_default)
    with open(OUT_RESULTS_JSON, 'w') as f:
        json.dump({'per_request': per_request, 'gate_C2b': gate_result}, f, indent=2, default=_json_default)
    print(json.dumps(gate_result, indent=2, default=_json_default))

    action = ("Composer clears both sub-clauses; C2 SURVIVES its gate -- built on C1's "
              "calibrated lambdas, weighted-sum composition materially fixes the V/A "
              "crowding-out mechanism Stage 1 diagnosed, without costing accuracy beyond "
              "B-lambda's own retention at matched satisfaction." if verdict == 'PASS' else
              "Composer failed its gate -- reported as failed and dropped, per the handoff's "
              "standing rule (owner-directed components are held to the SAME gate as "
              "licensed ones; an override of Gate C1's licensing is not an override of "
              "Gate C2b).")
    entry = f"""
## {date.today().isoformat()} — Gate C2b (CONTROL-T1 §2, C2 component: composer,
owner-directed per the 2026-07-16 scope decision above -- weighted sum of C1's
per-value calibrated lambdas, matched joint strength s={S_MATCHED}, full 18-request
composed panel)

**Criterion:** {gate_result['criterion']}

**(a) Satisfaction improvement:** mean worst-attribute-satisfaction improvement over
B-lambda = {mean_improve_pp:+.2f}pp (needs >={GATE_SAT_IMPROVE_PP}pp); {n_improved_ge15}/
{len(per_request)} requests individually clear +15pp. Pass: {pass_a}.

**(b) HR@10 retention:** mean 95%-CI lower bound of (composer-B-lambda) HR@10 diff at
matched joint satisfaction = {mean_hr10_ci_lower:+.2f}pp (needs >={GATE_HR10_CI_FLOOR_PP}pp);
{n_hr10_within_ci}/{len(per_request)} requests individually clear that floor. Pass: {pass_b}.

**Verdict: {verdict}.**

**Action taken:** {action}
"""
    with open(DECISION_MD, 'a') as f:
        f.write(entry)
    print(f"\nGate C2b: {verdict}")
    print(f"Appended dated entry to {DECISION_MD}")
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
