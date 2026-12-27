"""CONTROL_T1_HANDOFF.md Stage 2b (owner-authorized; see `control_t1/outputs/
DECISION5.md`'s 2026-07-17 pre-registration -- read that before editing this
file). C2' component: closed-loop composer.

Per composed request: warm-start lambda_a = C1's calibrated lambda at
target=0.90 for each attribute a (reuses Gate C2a's PASS-ing per-value
curves); iterate on VALIDATION up to max_iter=20: compute achieved mean
satisfaction per attribute at the current lambda vector (one batched forward
pass, population means only -- common2.composed_fixed_lambda_means); if every
attribute is within tol=0.02 of target=0.90, converged; else proportional-
control update lambda_a += 0.5*lambda_full_type[a]*(0.90-achieved_a).
Requests that do not converge within max_iter are INFEASIBLE -- their final
(non-converged) lambda vector is still scored on TEST and reported (the
achieved Pareto point), but excluded from Gate C2b''s primary denominator.

Usage:
    conda run -n posthoc-control python control_t1/stage2b_redesign/stage2b_c2prime_composer.py
"""
import os
import sys
import json
import time
from datetime import date

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t1', 'stage1_baselines'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t1', 'stage2_components'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'thesis_phase1', 'w1_baselines'))

from legacy_io.loaders import load_meta, load_split  # noqa: E402
from legacy_io.significance import holm  # noqa: E402
from probes.common_safety import check_gpu_idle, rss_bytes  # noqa: E402
from train_plain_sasrec import to_tensors  # noqa: E402
import common as C1  # noqa: E402
import common2 as C2  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402

CT1_OUT = C1.CT1_OUT
STAGE1_JSON = os.path.join(CT1_OUT, 'stage1_results.json')
CALIB_CURVES_NPZ = os.path.join(CT1_OUT, 'stage2_c1_calibrator_curves.npz')
GATE_C2A_JSON = os.path.join(CT1_OUT, 'gate_c2a_results.json')
OUT_RESULTS_JSON = os.path.join(CT1_OUT, 'stage2b_c2prime_results.json')
OUT_GATE_JSON = os.path.join(CT1_OUT, 'gate_c2bprime_results.json')
DECISION_MD = os.path.join(CT1_OUT, 'DECISION5.md')

TARGET = 0.90
TOL = 0.02
MAX_ITER = 20
K_MULT = 0.5
S_MATCHED = 1.0  # unchanged B-lambda reference point
GATE_SAT_IMPROVE_PP = 15.0
GATE_HR10_CI_FLOOR_PP = -2.0
GATE_NONINF_2ATTR_PP = -5.0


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
    check_gpu_idle('CONTROL-T1 Stage 2b C2prime pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    n_items = load_meta()['n_items']

    with open(GATE_C2A_JSON) as f:
        gate_c2a = json.load(f)
    if gate_c2a['verdict'] != 'PASS':
        print("STOP: Gate C2a did not PASS -- no calibrated warm-start lambdas available.")
        sys.exit(1)

    with open(STAGE1_JSON) as f:
        stage1 = json.load(f)
    lambda_full_type = stage1['lambda_full_by_type']

    lookups, panel, name2idx = C1.load_attribute_data(device)
    match_vectors, pool_sizes = C1.build_match_vectors(lookups, panel, name2idx, device)
    model = C1.load_frozen_backbone(device, n_items)
    print("Loaded FROZEN W1a backbone (no training this phase)", flush=True)

    calib_npz = np.load(CALIB_CURVES_NPZ)
    warm_start_lambda = {}
    for req in C1.SINGLE_REQUESTS:
        rid = req['id']
        sat = calib_npz[f'{rid}__val_sat']
        lam = calib_npz[f'{rid}__val_lam']
        order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds='clip', increasing=True)
        iso.fit(sat[order], lam[order])
        warm_start_lambda[rid] = float(iso.predict([TARGET])[0])
    print(f"Warm-start lambdas (target={TARGET}): "
          f"{ {k: round(v,2) for k,v in warm_start_lambda.items()} }", flush=True)

    val = load_split('val')
    test = load_split('test')
    va_seq, va_tgt = to_tensors(val)
    te_seq, te_tgt = to_tensors(test)
    # pre-move to device ONCE -- avoids repeated host-to-device transfer of the same
    # 15,000-example VAL split on every one of up to 20 control-loop iterations x 18 requests
    va_seq, va_tgt = va_seq.to(device), va_tgt.to(device)
    te_seq, te_tgt = te_seq.to(device), te_tgt.to(device)

    def naive_lambda_fn(atype, aval, s):
        return s * lambda_full_type[atype]

    t0 = time.time()
    per_request = []
    worst_attr_diff_pe = {}  # rid -> per-example (comp_worst - blam_worst) array, for pooled CIs
    for req in C1.COMPOSED_REQUESTS:
        rid = req['id']
        attrs = req['attrs']
        lam = {(a, v): warm_start_lambda[f'{a}:{v}'] for a, v in attrs}
        history = []
        converged = False
        for it in range(MAX_ITER):
            means = C2.composed_fixed_lambda_means(model, va_seq, va_tgt, device, attrs, match_vectors, lam)
            errs = {k: TARGET - means['per_attr_sat'][f'{k[0]}:{k[1]}'] for k in lam}
            history.append({'iter': it, 'lambda': {f'{k[0]}:{k[1]}': v for k, v in lam.items()},
                             'achieved': dict(means['per_attr_sat'])})
            if all(abs(e) <= TOL for e in errs.values()):
                converged = True
                break
            for k in lam:
                lam[k] = lam[k] + K_MULT * lambda_full_type[k[0]] * errs[k]
            print(f"    [{rid}] iter {it}: achieved={ {k2: round(v2,3) for k2,v2 in means['per_attr_sat'].items()} } "
                  f"errs={ {f'{k2[0]}:{k2[1]}': round(e,3) for k2,e in errs.items()} }", flush=True)

        # score the final (converged-or-not) lambda vector fresh on TEST
        comp_test = C2.composed_fixed_lambda_eval(model, te_seq, te_tgt, device, attrs, match_vectors, lam)
        blam_test = C2.composed_score_curve(model, te_seq, te_tgt, device, attrs, match_vectors,
                                             naive_lambda_fn, [S_MATCHED])

        blam_attr_means = {k: float(v[0].mean()) for k, v in blam_test['per_attr_sat'].items()}
        worst_attr = min(blam_attr_means, key=blam_attr_means.get)
        blam_worst_pe = blam_test['per_attr_sat'][worst_attr][0]
        comp_worst_pe = comp_test['per_attr_sat'][worst_attr]
        improve_pp = float((comp_worst_pe.mean() - blam_worst_pe.mean()) * 100)
        sat_ci = C2.matched_operating_point_ci(comp_worst_pe, blam_worst_pe)
        worst_attr_diff_pe[rid] = comp_worst_pe - blam_worst_pe

        blam_hit_pe = blam_test['joint_hit'][0]
        comp_hit_pe = comp_test['joint_hit']
        hr10_ci = C2.matched_operating_point_ci(comp_hit_pe, blam_hit_pe)

        row = {
            'id': rid, 'hypothesis': req['hypothesis'], 'n_attrs': len(attrs),
            'converged': converged, 'n_iterations': len(history),
            'final_lambda': {f'{k[0]}:{k[1]}': v for k, v in lam.items()},
            'final_achieved_per_attr_pct_VAL': {k2: v2 * 100 for k2, v2 in history[-1]['achieved'].items()},
            'worst_attribute_by_blambda': worst_attr,
            'blambda_worst_attr_satisfaction_pct_TEST': float(blam_worst_pe.mean() * 100),
            'composer_worst_attr_satisfaction_pct_TEST': float(comp_worst_pe.mean() * 100),
            'worst_attr_improvement_pp': improve_pp,
            'worst_attr_improvement_p': sat_ci['p_value'],
            'blambda_HR10_pct_TEST': float(blam_hit_pe.mean() * 100),
            'composer_HR10_pct_TEST': float(comp_hit_pe.mean() * 100),
            'HR10_diff_pp': hr10_ci['mean_diff'] * 100,
            'HR10_diff_ci95_pp': [hr10_ci['ci95'][0] * 100, hr10_ci['ci95'][1] * 100],
            'HR10_diff_p': hr10_ci['p_value'],
        }
        per_request.append(row)
        print(f"  [C2' composer] {rid}: converged={converged} (iters={len(history)}) "
              f"worst_attr={worst_attr} improve={improve_pp:+.2f}pp "
              f"HR10_diff={row['HR10_diff_pp']:+.2f}pp CI={row['HR10_diff_ci95_pp']}", flush=True)

    print(f"C2' closed-loop sweep done in {time.time()-t0:.0f}s", flush=True)

    feasible = [r for r in per_request if r['converged']]
    infeasible = [r for r in per_request if not r['converged']]
    print(f"Feasible: {len(feasible)}/{len(per_request)}; infeasible (Pareto-reported): "
          f"{[r['id'] for r in infeasible]}", flush=True)

    pvals = [r['worst_attr_improvement_p'] for r in feasible]
    if pvals:
        reject, adj_p = holm(pvals)
        for r, rj, ap in zip(feasible, reject, adj_p):
            r['holm_significant_improvement'] = bool(rj)
            r['holm_adjusted_p'] = float(ap)

    mean_improve_pp = float(np.mean([r['worst_attr_improvement_pp'] for r in feasible])) if feasible else None
    hr10_ci_lowers = [r['HR10_diff_ci95_pp'][0] for r in feasible]
    mean_hr10_ci_lower = float(np.mean(hr10_ci_lowers)) if hr10_ci_lowers else None

    # (c) 2-attribute non-inferiority: pool per-example (composer-B-lambda) worst-attribute
    # diffs across all feasible 2-attribute requests into ONE bootstrap (each request
    # contributes its own 15,000 test examples; pooling treats them as one big paired
    # sample -- a single aggregate CI, exactly as pre-registered, not a per-request one).
    feasible_2attr = [r for r in feasible if r['n_attrs'] == 2]
    if feasible_2attr:
        pooled_diff = np.concatenate([worst_attr_diff_pe[r['id']] for r in feasible_2attr])
        noninf_ci = C2.matched_operating_point_ci(
            pooled_diff + 0.0, np.zeros_like(pooled_diff))  # diff-vs-0 -> CI on the pooled mean diff itself
        mean_noninf_2attr_pp = float(pooled_diff.mean() * 100)
        noninf_ci_lower_pp = float(noninf_ci['ci95'][0] * 100)
    else:
        mean_noninf_2attr_pp, noninf_ci_lower_pp = None, None

    pass_a = (mean_improve_pp is not None) and (mean_improve_pp >= GATE_SAT_IMPROVE_PP)
    pass_b = (mean_hr10_ci_lower is not None) and (mean_hr10_ci_lower >= GATE_HR10_CI_FLOOR_PP)
    pass_c = (noninf_ci_lower_pp is not None) and (noninf_ci_lower_pp >= GATE_NONINF_2ATTR_PP)
    verdict = 'PASS' if (pass_a and pass_b and pass_c) else 'FAIL'

    gate_result = {
        'gate': "C2b'", 'component': "C2'_closed_loop_composer",
        'criterion': f'on the FEASIBLE subset of the 18-request panel: (a) mean '
                     f'worst-attribute-satisfaction improvement over B-lambda >= '
                     f'{GATE_SAT_IMPROVE_PP}pp; (b) HR@10 retention CI lower bound >= '
                     f'{GATE_HR10_CI_FLOOR_PP}pp; (c) non-inferiority on the feasible '
                     f'2-attribute subset, mean improvement >= {GATE_NONINF_2ATTR_PP}pp. '
                     f'All three required.',
        'n_feasible': len(feasible), 'n_infeasible': len(infeasible),
        'infeasible_requests': [r['id'] for r in infeasible],
        'mean_worst_attr_improvement_pp_feasible': mean_improve_pp,
        'mean_hr10_ci_lower_bound_pp_feasible': mean_hr10_ci_lower,
        'mean_2attr_noninferiority_pp_feasible': mean_noninf_2attr_pp,
        'mean_2attr_noninferiority_ci_lower_pp_feasible': noninf_ci_lower_pp,
        'noninferiority_pooling_caveat': 'pooled across feasible 2-attr requests x 15,000 '
            'test examples; per-request repeats of the same test population are not '
            'independent draws, the bootstrap does not model that correlation (same caveat '
            'as the STEER-T1 W1b adjudication Task 3 pooling) -- flagged, not corrected for.',
        'pass_a_satisfaction_improvement': pass_a, 'pass_b_hr10_retention': pass_b,
        'pass_c_2attr_noninferiority': pass_c,
        'verdict': verdict,
    }
    with open(OUT_GATE_JSON, 'w') as f:
        json.dump(gate_result, f, indent=2, default=_json_default)
    with open(OUT_RESULTS_JSON, 'w') as f:
        json.dump({'per_request': per_request, 'gate_C2bprime': gate_result,
                   'target': TARGET, 'tol': TOL, 'max_iter': MAX_ITER, 'k_mult': K_MULT},
                  f, indent=2, default=_json_default)
    print(json.dumps(gate_result, indent=2, default=_json_default))

    action = ("Closed-loop composer clears all three sub-clauses on the feasible subset; "
              "C2' SURVIVES its gate." if verdict == 'PASS' else
              "Closed-loop composer failed its gate -- reported as failed and dropped, per "
              "the handoff's standing rule. C2 (Stage 2, additive) also failed; both "
              "composer designs attempted so far have failed, a stronger negative result "
              "than either alone.")
    entry = f"""
## {date.today().isoformat()} — Gate C2b' (CONTROL-T1 Stage 2b, C2' component: closed-loop
composer, coordinate proportional-control iteration, target={TARGET}, tol={TOL},
max_iter={MAX_ITER}, warm-started from C1's Gate-C2a calibrator)

**Criterion:** {gate_result['criterion']}

**Feasibility:** {len(feasible)}/{len(per_request)} requests converged within {MAX_ITER}
iterations; infeasible (Pareto-point reported, excluded from the gate denominator):
{[r['id'] for r in infeasible]}.

**(a) Satisfaction improvement (feasible only):** mean = {mean_improve_pp}pp (needs
>={GATE_SAT_IMPROVE_PP}pp). Pass: {pass_a}.

**(b) HR@10 retention (feasible only):** mean CI lower bound = {mean_hr10_ci_lower}pp
(needs >={GATE_HR10_CI_FLOOR_PP}pp). Pass: {pass_b}.

**(c) 2-attribute non-inferiority (feasible only, pooled bootstrap, caveat: per-request
repeats of the same TEST population are not independent draws):** mean =
{mean_noninf_2attr_pp}pp, 95%-CI lower bound = {noninf_ci_lower_pp}pp (needs
>={GATE_NONINF_2ATTR_PP}pp). Pass: {pass_c}.

**Verdict: {verdict}.**

**Action taken:** {action}
"""
    with open(DECISION_MD, 'a') as f:
        f.write(entry)
    print(f"\nGate C2b': {verdict}")
    print(f"Appended dated entry to {DECISION_MD}")
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
