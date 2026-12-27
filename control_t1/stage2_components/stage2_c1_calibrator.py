"""CONTROL_T1_HANDOFF.md §2, C1 component (calibrator) + Gate C2a.

Per-attribute-VALUE (not per-type) isotonic strength->lambda mapping, fit on
the VALIDATION split only (split hygiene: VAL never touched by Stage 1's
B-lambda/B-filter characterization or by Gate C0/C1 -- this is the first use
of val.pkl in CONTROL-T1). Design choice (simpler branch of the handoff's
"optionally query-conditioned" option, not pursued): ONE monotone curve per
attribute VALUE, not per-query -- directly targets Stage 1's own diagnosis
(novelty tier miscalibration is a per-VALUE base-rate effect: TAIL's ~49%
natural base rate vs. HEAD's ~15% cannot be fixed by a single global lambda,
but IS fixed by giving each tier its own calibrated s->lambda curve). A
query-conditioned calibrator (features: pool size, backbone-score dispersion)
would mainly help WITHIN a value across different queries, which Stage 1 did
not identify as the dominant error source (that shows up as the "dispersion
ACROSS panel values" sub-condition, which per-value calibration addresses
directly); left as a documented, not-pursued extension.

Procedure: for each of the 19 single-attribute values, sweep a 20-point
lambda grid (0 to 1.3x that value's TYPE lambda_full, i.e. beyond Stage 1's
own s<=1 range, in case VAL's curve needs slight extrapolation room) on VAL,
fit IsotonicRegression(satisfaction -> lambda, increasing=True), then on
TEST evaluate the calibrator's chosen lambda at each of Stage 1's own target
levels {20,40,60,80}% and measure achieved satisfaction.

GATE C2a: calibrator's overall (all 19 values x 4 targets, value-weighted --
NOT type-then-averaged, so novelty's 3 values do not get diluted by genre's
10) mean |achieved-target| beats B-lambda's own overall mean by >=50%
relative AND is <=5pp absolute.

Usage:
    conda run -n posthoc-control python control_t1/stage2_components/stage2_c1_calibrator.py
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
OUT_CALIB_JSON = os.path.join(CT1_OUT, 'stage2_c1_calibrator_results.json')
OUT_GATE_JSON = os.path.join(CT1_OUT, 'gate_c2a_results.json')
DECISION_MD = os.path.join(CT1_OUT, 'DECISION5.md')

TARGETS = [0.20, 0.40, 0.60, 0.80]
GRID_N = 20
GRID_MAX_MULT = 1.3
GATE_REL_IMPROVE = 0.50
GATE_ABS_PP = 5.0


def main():
    os.makedirs(CT1_OUT, exist_ok=True)
    check_gpu_idle('CONTROL-T1 Stage 2 C1 pre-launch')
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
    val_curves = {}
    for req in C1.SINGLE_REQUESTS:
        atype, aval = req['attrs'][0]
        vec = match_vectors[(atype, aval)]
        lam_full = lambda_full_type[atype]
        grid = np.linspace(0, lam_full * GRID_MAX_MULT, GRID_N)
        curve = C2.score_curve(model, va_seq, va_tgt, device, vec, grid)
        val_curves[req['id']] = {'lambda_grid': grid.tolist(), 'satisfaction': curve['satisfaction'].tolist()}
        sat = curve['satisfaction']
        # de-dup identical satisfaction values (isotonic needs strictly-defined x, ties are fine
        # for sklearn's IsotonicRegression but we sort by x=satisfaction to build the inverse map)
        order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds='clip', increasing=True)
        iso.fit(sat[order], grid[order])
        calibrators[req['id']] = iso
        print(f"  [C1 VAL fit] {req['id']}: sat range [{sat.min():.3f},{sat.max():.3f}] "
              f"over lambda [0,{lam_full*GRID_MAX_MULT:.2f}]", flush=True)
    print(f"VAL fitting done in {time.time()-t0:.0f}s", flush=True)

    # ---- TEST evaluation ----
    calib_table = {}
    all_errors = []
    for req in C1.SINGLE_REQUESTS:
        atype, aval = req['attrs'][0]
        vec = match_vectors[(atype, aval)]
        iso = calibrators[req['id']]
        chosen_lambdas = [float(iso.predict([t])[0]) for t in TARGETS]
        curve = C2.score_curve(model, te_seq, te_tgt, device, vec, chosen_lambdas)
        achieved = curve['satisfaction']
        errs = np.abs(achieved - np.array(TARGETS)) * 100
        all_errors.extend(errs.tolist())
        calib_table[req['id']] = {
            'chosen_lambda_per_target': dict(zip([str(t) for t in TARGETS], chosen_lambdas)),
            'achieved_pct_per_target': dict(zip([str(t) for t in TARGETS], (achieved * 100).tolist())),
            'abs_error_pp_per_target': dict(zip([str(t) for t in TARGETS], errs.tolist())),
            'HR10_per_target': dict(zip([str(t) for t in TARGETS], (curve['HR10'] * 100).tolist())),
        }
        print(f"  [C1 TEST eval] {req['id']}: errors={np.round(errs,2)}", flush=True)

    calibrator_overall_mean_error = float(np.mean(all_errors))

    # ---- B-lambda's own overall mean error (value-weighted, from Stage 1) ----
    blambda_errors = []
    for typ, entries in stage1['criterion_1_calibration'].items():
        if typ == 'va_population_stats':
            continue
        for e in entries:
            target = e['target_pct'] / 100.0
            for rid, pct in e['per_value_achieved_pct'].items():
                blambda_errors.append(abs(pct - target * 100))
    blambda_overall_mean_error = float(np.mean(blambda_errors))

    rel_improve = (blambda_overall_mean_error - calibrator_overall_mean_error) / blambda_overall_mean_error
    pass_rel = rel_improve >= GATE_REL_IMPROVE
    pass_abs = calibrator_overall_mean_error <= GATE_ABS_PP
    verdict = 'PASS' if (pass_rel and pass_abs) else 'FAIL'

    # per-type breakdown for the characterization table
    per_type_errors = {'genre': [], 'novelty_tier': [], 'va': []}
    for req in C1.SINGLE_REQUESTS:
        atype = req['attrs'][0][0]
        per_type_errors[atype].extend(calib_table[req['id']]['abs_error_pp_per_target'].values())
    per_type_summary = {t: float(np.mean(v)) for t, v in per_type_errors.items()}

    gate_result = {
        'gate': 'C2a', 'component': 'C1_calibrator',
        'criterion': f'calibrator beats B-lambda overall mean calibration error by >={GATE_REL_IMPROVE*100:.0f}% '
                     f'relative AND achieves <={GATE_ABS_PP}pp absolute (both required)',
        'calibrator_overall_mean_error_pp': calibrator_overall_mean_error,
        'blambda_overall_mean_error_pp': blambda_overall_mean_error,
        'relative_improvement': rel_improve,
        'pass_relative_condition': pass_rel, 'pass_absolute_condition': pass_abs,
        'per_type_calibrator_mean_error_pp': per_type_summary,
        'verdict': verdict,
    }
    with open(OUT_GATE_JSON, 'w') as f:
        json.dump(gate_result, f, indent=2)
    with open(OUT_CALIB_JSON, 'w') as f:
        json.dump({'targets': TARGETS, 'grid_n': GRID_N, 'grid_max_mult': GRID_MAX_MULT,
                   'val_curves': val_curves, 'test_calibration_table': calib_table,
                   'gate_C2a': gate_result}, f, indent=2)
    print(json.dumps(gate_result, indent=2))

    # persist VAL (lambda_grid, satisfaction) pairs -- sufficient for C2 to refit the
    # identical isotonic mapping without repeating the VAL forward passes
    np.savez(os.path.join(CT1_OUT, 'stage2_c1_calibrator_curves.npz'),
             **{f'{rid}__val_sat': np.array(val_curves[rid]['satisfaction']) for rid in val_curves},
             **{f'{rid}__val_lam': np.array(val_curves[rid]['lambda_grid']) for rid in val_curves})

    action = ("Calibrator beats the global-lambda table decisively and clears the 5pp "
              "absolute bar; C1 SURVIVES its gate. Its fitted per-value curves are reused "
              "by the composer (C2)." if verdict == 'PASS' else
              "Calibrator failed its gate (reported, not hidden) -- per the handoff, "
              "components that fail their gate are reported as failed and dropped. C2's "
              "composer, if attempted, must fall back to B-lambda's own global-lambda "
              "table rather than a failed calibrator.")
    entry = f"""
## {date.today().isoformat()} — Gate C2a (CONTROL-T1 §2, C1 component: per-attribute-value
isotonic calibrator, fit on VALIDATION only, evaluated on TEST)

**Criterion:** {gate_result['criterion']}.

**Numbers:** calibrator overall mean error={calibrator_overall_mean_error:.3f}pp (19 values x
4 targets, value-weighted); B-lambda overall mean error={blambda_overall_mean_error:.3f}pp
(same weighting, recomputed from `outputs/stage1_results.json`'s per-value table).
Relative improvement={rel_improve*100:.1f}% (needs >=50%). Per-type calibrator mean error:
{json.dumps({k: round(v,3) for k,v in per_type_summary.items()})}.

**Verdict: {verdict}.**

**Action taken:** {action}
"""
    with open(DECISION_MD, 'a') as f:
        f.write(entry)
    print(f"\nGate C2a: {verdict}")
    print(f"Appended dated entry to {DECISION_MD}")
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
