"""CONTROL_T1_HANDOFF.md Stage 2b (owner-authorized, see `control_t1/outputs/
DECISION5.md`'s 2026-07-17 pre-registration entry -- read that before editing
this file). C1b component (optional, small): bidirectional calibrator.

Identical machinery to C1's original calibrator (control_t1/stage2_components/
stage2_c1_calibrator.py) except the lambda grid is extended to
[-lambda_full_type, +1.3*lambda_full_type] (vs. C1's [0, 1.3*lambda_full_type]),
enabling "less of X" / sub-base-rate targets -- score' = logit + lambda*match_a
already supports negative lambda with zero code changes to the scoring path;
only the FIT grid needed to change. Fit on VAL only, evaluated on the
pre-declared avoidance panel {5%, 10%, 20%} on TEST (all 19 single-attribute
values -- deliberately includes novelty_tier:TAIL/:TORSO, whose natural
lambda=0 satisfaction, 49.5%/35.2%, sits ABOVE these targets, the exact case
C1's original PASS-ing calibrator could not reach, per the residual documented
in outputs/PAPER_NOTES.md SS13/14).

Gate: overall (19 values x 3 targets, value-weighted) mean calibration error
<=5pp on this avoidance panel. No relative-improvement clause -- there is no
B-lambda avoidance baseline to beat (plain B-lambda has no negative-lambda
concept), this is a new capability being validated on its own absolute merit.

Usage:
    conda run -n posthoc-control python control_t1/stage2b_redesign/stage2b_c1b_bidirectional.py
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
from probes.common_safety import check_gpu_idle, rss_bytes  # noqa: E402
import common as C1  # noqa: E402
import common2 as C2  # noqa: E402

CT1_OUT = C1.CT1_OUT
STAGE1_JSON = os.path.join(CT1_OUT, 'stage1_results.json')
OUT_RESULTS_JSON = os.path.join(CT1_OUT, 'stage2b_c1b_results.json')
OUT_GATE_JSON = os.path.join(CT1_OUT, 'gate_c1b_results.json')
DECISION_MD = os.path.join(CT1_OUT, 'DECISION5.md')

AVOIDANCE_TARGETS = [0.05, 0.10, 0.20]
GRID_N = 30
GRID_MAX_MULT = 1.3
GATE_ABS_PP = 5.0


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
    check_gpu_idle('CONTROL-T1 Stage 2b C1b pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    n_items = load_meta()['n_items']

    with open(STAGE1_JSON) as f:
        stage1 = json.load(f)
    lambda_full_type = stage1['lambda_full_by_type']

    lookups, panel, name2idx = C1.load_attribute_data(device)
    match_vectors, pool_sizes = C1.build_match_vectors(lookups, panel, name2idx, device)
    model = C1.load_frozen_backbone(device, n_items)
    print("Loaded FROZEN W1a backbone (no training this phase)", flush=True)

    (va_seq, va_tgt), (te_seq, te_tgt) = C2.fetch_val_test_tensors(device)

    t0 = time.time()
    calibrators = {}
    for req in C1.SINGLE_REQUESTS:
        atype, aval = req['attrs'][0]
        vec = match_vectors[(atype, aval)]
        lam_full = lambda_full_type[atype]
        grid = np.linspace(-lam_full, lam_full * GRID_MAX_MULT, GRID_N)
        curve = C2.score_curve(model, va_seq, va_tgt, device, vec, grid)
        sat = curve['satisfaction']
        order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds='clip', increasing=True)
        iso.fit(sat[order], grid[order])
        calibrators[req['id']] = iso
        print(f"  [C1b VAL fit] {req['id']}: sat range [{sat.min():.3f},{sat.max():.3f}] "
              f"over lambda [{-lam_full:.2f},{lam_full*GRID_MAX_MULT:.2f}]", flush=True)
    print(f"VAL fitting done in {time.time()-t0:.0f}s", flush=True)

    avoid_table = {}
    all_errors = []
    for req in C1.SINGLE_REQUESTS:
        atype, aval = req['attrs'][0]
        vec = match_vectors[(atype, aval)]
        iso = calibrators[req['id']]
        chosen_lambdas = [float(iso.predict([t])[0]) for t in AVOIDANCE_TARGETS]
        curve = C2.score_curve(model, te_seq, te_tgt, device, vec, chosen_lambdas)
        achieved = curve['satisfaction']
        errs = np.abs(achieved - np.array(AVOIDANCE_TARGETS)) * 100
        all_errors.extend(errs.tolist())
        avoid_table[req['id']] = {
            'chosen_lambda_per_target': dict(zip([str(t) for t in AVOIDANCE_TARGETS], chosen_lambdas)),
            'achieved_pct_per_target': dict(zip([str(t) for t in AVOIDANCE_TARGETS], (achieved * 100).tolist())),
            'abs_error_pp_per_target': dict(zip([str(t) for t in AVOIDANCE_TARGETS], errs.tolist())),
        }
        print(f"  [C1b TEST avoidance eval] {req['id']}: errors={np.round(errs,2)} "
              f"lambdas={np.round(chosen_lambdas,2)}", flush=True)

    overall_mean_error = float(np.mean(all_errors))
    per_type_errors = {'genre': [], 'novelty_tier': [], 'va': []}
    for req in C1.SINGLE_REQUESTS:
        atype = req['attrs'][0][0]
        per_type_errors[atype].extend(avoid_table[req['id']]['abs_error_pp_per_target'].values())
    per_type_summary = {t: float(np.mean(v)) for t, v in per_type_errors.items()}

    verdict = 'PASS' if overall_mean_error <= GATE_ABS_PP else 'FAIL'
    gate_result = {
        'gate': 'C1b', 'component': 'C1b_bidirectional_calibrator',
        'criterion': f'overall mean calibration error on the pre-declared avoidance panel '
                     f'(19 values x 3 targets {AVOIDANCE_TARGETS}, value-weighted) <= {GATE_ABS_PP}pp',
        'overall_mean_error_pp': overall_mean_error,
        'per_type_mean_error_pp': per_type_summary,
        'verdict': verdict,
    }
    with open(OUT_GATE_JSON, 'w') as f:
        json.dump(gate_result, f, indent=2, default=_json_default)
    with open(OUT_RESULTS_JSON, 'w') as f:
        json.dump({'avoidance_targets': AVOIDANCE_TARGETS, 'grid_n': GRID_N,
                   'grid_range_mult': [-1.0, GRID_MAX_MULT], 'avoidance_table': avoid_table,
                   'gate_C1b': gate_result}, f, indent=2, default=_json_default)
    print(json.dumps(gate_result, indent=2, default=_json_default))

    action = ("Bidirectional calibrator clears the avoidance-panel bar; C1b SURVIVES its "
              "gate -- sub-base-rate 'avoid X' targets (notably novelty_tier:TAIL/TORSO, "
              "unreachable by C1's original lambda>=0 calibrator) are now well-calibrated "
              "too." if verdict == 'PASS' else
              "Bidirectional calibrator failed its gate -- reported as failed and dropped, "
              "per the handoff's standing rule. C1's original (lambda>=0) calibrator PASS "
              "stands unaffected.")
    entry = f"""
## {date.today().isoformat()} — Gate C1b (CONTROL-T1 Stage 2b, optional: bidirectional
calibrator, negative-lambda-extended isotonic fit on VALIDATION, evaluated on the
pre-declared avoidance panel on TEST)

**Criterion:** {gate_result['criterion']}.

**Numbers:** overall mean error={overall_mean_error:.3f}pp. Per-type:
{json.dumps({k: round(v,3) for k,v in per_type_summary.items()})}.

**Verdict: {verdict}.**

**Action taken:** {action}
"""
    with open(DECISION_MD, 'a') as f:
        f.write(entry)
    print(f"\nGate C1b: {verdict}")
    print(f"Appended dated entry to {DECISION_MD}")
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
