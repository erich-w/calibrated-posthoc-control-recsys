"""CONTROL-T4 Stage C -- M4A T2 gain sweep (K_MULT 0.25/0.75 vs recorded 0.5) + tol/cap
spot-check (tol=0.01, cap=60), all sharing ONE setup (backbone/match-vectors/calibrators/
B-lambda curves loaded once). Imports control_t1's C1/C2 primitives exactly as Stage B's
rederive_t2.py did; only the per-config loop is new orchestration.

Fidelity anchor (recorded K_MULT=0.5, tol=0.02, max_iter=20) must reproduce T2's frozen
+11.2319/+6.5293/+3.0578pp at {50,65,80}% to within 0.001pp before any swept config counts.

Usage: conda run -n posthoc-control python control_t4/stageC_sensitivity/sweep_m4a_t2.py
"""
import os
import sys
import json
import time

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t1', 'stage2b_redesign'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t4', 'stageC_sensitivity'))

from probes.common_safety import check_gpu_idle  # noqa: E402
import t2_composer_frontier as T2M  # noqa: E402
from legacy_io.loaders import load_meta, load_split  # noqa: E402
from train_plain_sasrec import to_tensors  # noqa: E402
from common_c import _json_default, t2_pooled_ci  # noqa: E402

OUT = os.path.join(REPO_ROOT, 'control_t4', 'outputs')
os.makedirs(OUT, exist_ok=True)

FROZEN_ANCHOR_PP = {0.50: 11.231851851851852, 0.65: 6.52925925925926, 0.80: 3.0577777777777775}
MATCHED_POINTS = T2M.MATCHED_POINTS
TARGET_GRID = T2M.TARGET_GRID
TOL_RECORDED, MAX_ITER_RECORDED, K_RECORDED = T2M.TOL, T2M.MAX_ITER, T2M.K_MULT

CONFIGS = [
    {'name': 'recorded', 'k_mult': K_RECORDED, 'tol': TOL_RECORDED, 'max_iter': MAX_ITER_RECORDED},
    {'name': 'gain_x0.5', 'k_mult': 0.25, 'tol': TOL_RECORDED, 'max_iter': MAX_ITER_RECORDED},
    {'name': 'gain_x1.5', 'k_mult': 0.75, 'tol': TOL_RECORDED, 'max_iter': MAX_ITER_RECORDED},
    {'name': 'tol_0.01', 'k_mult': K_RECORDED, 'tol': 0.01, 'max_iter': MAX_ITER_RECORDED},
    {'name': 'cap_60', 'k_mult': K_RECORDED, 'tol': TOL_RECORDED, 'max_iter': 60},
]


def run_config(cfg, C1, C2, model, match_vectors, va_seq, va_tgt, te_seq, te_tgt,
               lambda_full_type, calibrators, blam_by_req, device, t0):
    k_mult, tol, max_iter = cfg['k_mult'], cfg['tol'], cfg['max_iter']
    diff_by_mp = {mp: [] for mp in MATCHED_POINTS}
    n_conv, n_pts = 0, 0
    for req in C1.COMPOSED_REQUESTS:
        rid = req['id']; attrs = req['attrs']
        blam_sat_curve, blam_hit_curve = blam_by_req[rid]
        comp_hit_pts = []
        for target in TARGET_GRID:
            lam = {(a, v): float(calibrators[f'{a}:{v}'].predict([target])[0]) for a, v in attrs}
            converged = False
            for it in range(max_iter):
                means = C2.composed_fixed_lambda_means(model, va_seq, va_tgt, device, attrs, match_vectors, lam)
                errs = {k: target - means['per_attr_sat'][f'{k[0]}:{k[1]}'] for k in lam}
                if all(abs(e) <= tol for e in errs.values()):
                    converged = True
                    break
                for k in lam:
                    lam[k] = lam[k] + k_mult * lambda_full_type[k[0]] * errs[k]
            n_conv += int(converged); n_pts += 1
            comp_test = C2.composed_fixed_lambda_eval(model, te_seq, te_tgt, device, attrs, match_vectors, lam)
            comp_hit_pts.append(comp_test['joint_hit'])
        comp_hit_curve = np.stack(comp_hit_pts, axis=0)
        for mp in MATCHED_POINTS:
            blam_idx = int(np.argmin(np.abs(blam_sat_curve - mp)))
            comp_idx = TARGET_GRID.index(mp)
            diff_by_mp[mp].append(comp_hit_curve[comp_idx] - blam_hit_curve[blam_idx])
    stats, dominates = {}, {}
    for mp in MATCHED_POINTS:
        r = t2_pooled_ci(diff_by_mp[mp])
        stats[mp] = r
        dominates[mp] = r['ci95'][0] > 0
    n_dom = sum(dominates.values())
    contiguous_ok = (n_dom == 3) or any(dominates[a] and dominates[b] for a, b in [(0.50, 0.65), (0.65, 0.80)])
    verdict = 'PASS' if (n_dom >= 2 and contiguous_ok) else 'FAIL'
    print(f"  [T2 sweep] cfg={cfg['name']} margins_pp={[round(stats[mp]['mean']*100,3) for mp in MATCHED_POINTS]} "
          f"n_dom={n_dom} verdict={verdict} conv_frac={n_conv/max(1,n_pts):.3f} ({time.time()-t0:.0f}s)", flush=True)
    return {'config': cfg, 'margins_pp': [stats[mp]['mean'] * 100 for mp in MATCHED_POINTS],
            'ci95_pp': [[c * 100 for c in stats[mp]['ci95']] for mp in MATCHED_POINTS],
            'n_dominant': n_dom, 'verdict': verdict, 'convergence_frac': n_conv / max(1, n_pts)}


def main():
    t0 = time.time()
    check_gpu_idle('CONTROL-T4 Stage C M4A T2 sweep pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    C1, C2 = T2M.C1, T2M.C2
    n_items = load_meta()['n_items']

    with open(T2M.STAGE1_JSON) as f:
        stage1 = json.load(f)
    lambda_full_type = stage1['lambda_full_by_type']

    lookups, panel, name2idx = C1.load_attribute_data(device)
    match_vectors, _ = C1.build_match_vectors(lookups, panel, name2idx, device)
    model = C1.load_frozen_backbone(device, n_items)

    calib_npz = np.load(T2M.CALIB_CURVES_NPZ)
    calibrators = {}
    for req in C1.SINGLE_REQUESTS:
        rid = req['id']
        sat = calib_npz[f'{rid}__val_sat']; lam = calib_npz[f'{rid}__val_lam']
        order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds='clip', increasing=True)
        iso.fit(sat[order], lam[order])
        calibrators[rid] = iso

    def naive_lambda_fn(atype, aval, s):
        return s * lambda_full_type[atype]

    va_seq, va_tgt = to_tensors(load_split('val'))
    te_seq, te_tgt = to_tensors(load_split('test'))
    va_seq, va_tgt = va_seq.to(device), va_tgt.to(device)
    te_seq, te_tgt = te_seq.to(device), te_tgt.to(device)

    # K-independent B-lambda per request, computed ONCE
    blam_by_req = {}
    for req in C1.COMPOSED_REQUESTS:
        blam = C2.composed_score_curve(model, te_seq, te_tgt, device, req['attrs'], match_vectors,
                                        naive_lambda_fn, C1.S_GRID)
        blam_by_req[req['id']] = (blam['joint_sat'].mean(axis=1), blam['joint_hit'])
    print(f'[T2 sweep] B-lambda cached for all requests ({time.time()-t0:.0f}s)', flush=True)

    results = {}
    for cfg in CONFIGS:
        out = run_config(cfg, C1, C2, model, match_vectors, va_seq, va_tgt, te_seq, te_tgt,
                          lambda_full_type, calibrators, blam_by_req, device, t0)
        results[cfg['name']] = out

    rec = results['recorded']
    fidelity = {}
    ok_all = True
    for i, mp in enumerate(MATCHED_POINTS):
        rederived = rec['margins_pp'][i]
        frozen = FROZEN_ANCHOR_PP[mp]
        ok = abs(rederived - frozen) <= 0.001
        ok_all = ok_all and ok
        fidelity[str(mp)] = {'frozen_pp': frozen, 'rederived_pp': rederived, 'ok': ok}
    print(f'[T2 sweep] fidelity: {fidelity}', flush=True)

    payload = {'dataset': 'm4a_t2', 'fidelity': fidelity, 'fidelity_ok': ok_all,
               'configs': results, 'elapsed_s': time.time() - t0}
    json.dump(payload, open(os.path.join(OUT, 'stageC_m4a_t2_sweep.json'), 'w'), indent=2, default=_json_default)
    print(f'[T2 sweep] DONE in {time.time()-t0:.0f}s, fidelity_ok={ok_all}', flush=True)
    return 0 if ok_all else 1


if __name__ == '__main__':
    raise SystemExit(main())
