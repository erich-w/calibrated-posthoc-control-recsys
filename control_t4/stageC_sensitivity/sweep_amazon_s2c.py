"""CONTROL-T4 Stage C -- Amazon S2c REVISED gain sweep (K_MULT 0.05/0.15 vs recorded 0.1) +
tol/cap spot-check (tol=0.01, cap=60), all sharing ONE setup (item-kNN backbone / cached score
bases / calibrators built once). Imports control_t2's common_amz / common_amz_compose primitives
exactly as Stage B's rederive_s2c.py did; only the per-config loop is new orchestration.

Fidelity anchor (recorded K_MULT=0.1, tol=0.02, max_iter=30) must reproduce S2c's frozen
-0.0008/+0.0339/+0.0306pp at {50,65,80}% to within 0.001pp before any swept config counts.

VRAM note: same ~19GB score-cache footprint as Stage B's rederive_s2c.py. Run alone.

Usage: conda run -n posthoc-control python control_t4/stageC_sensitivity/sweep_amazon_s2c.py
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
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t2', 's2_amazon'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t4', 'stageC_sensitivity'))

from probes.common_safety import check_gpu_idle  # noqa: E402
import gate_s2c_composition as S2CM  # noqa: E402
from common_c import _json_default, s2c_pooled_ci  # noqa: E402

OUT = os.path.join(REPO_ROOT, 'control_t4', 'outputs')
os.makedirs(OUT, exist_ok=True)

FROZEN_ANCHOR_PP = {0.50: -0.0008333333333333334, 0.65: 0.03388888888888889, 0.80: 0.030555555555555555}
MATCHED_POINTS = S2CM.MATCHED_POINTS
TARGET_GRID = S2CM.TARGET_GRID
BLAM_S_GRID = S2CM.BLAM_S_GRID
TOL_RECORDED, MAX_ITER_RECORDED, K_RECORDED = S2CM.TOL, S2CM.MAX_ITER, S2CM.K_MULT

CONFIGS = [
    {'name': 'recorded', 'k_mult': K_RECORDED, 'tol': TOL_RECORDED, 'max_iter': MAX_ITER_RECORDED},
    {'name': 'gain_x0.5', 'k_mult': 0.05, 'tol': TOL_RECORDED, 'max_iter': MAX_ITER_RECORDED},
    {'name': 'gain_x1.5', 'k_mult': 0.15, 'tol': TOL_RECORDED, 'max_iter': MAX_ITER_RECORDED},
    {'name': 'tol_0.01', 'k_mult': K_RECORDED, 'tol': 0.01, 'max_iter': MAX_ITER_RECORDED},
    {'name': 'cap_60', 'k_mult': K_RECORDED, 'tol': TOL_RECORDED, 'max_iter': 60},
]


def run_config(cfg, CC, COMPOSED, base_ctrl, base_test, te_tgt, mv, lam_full, calibrators, blam_by_req, t0):
    k_mult, tol, max_iter = cfg['k_mult'], cfg['tol'], cfg['max_iter']
    diff_by_mp = {mp: [] for mp in MATCHED_POINTS}
    n_conv, n_pts = 0, 0
    for req in COMPOSED:
        attrs = req['attrs']
        blam = blam_by_req[req['id']]
        c2_hit, c2_worst = [], []
        for target in TARGET_GRID:
            warm = {av: float(calibrators[av].predict([target])[0]) for av in attrs}
            lam, conv, _ = CC.closed_loop_lambda(base_ctrl, attrs, mv, lam_full, target, warm,
                                                 tol=tol, max_iter=max_iter, k_mult=k_mult)
            n_conv += int(conv); n_pts += 1
            r = CC.eval_fixed_lambda(base_test, te_tgt, attrs, mv, lam)
            c2_hit.append(r['joint_hit']); c2_worst.append(r['worst_attr_sat'].mean())
        c2_hit = np.stack(c2_hit); c2_worst = np.array(c2_worst)
        for mp in MATCHED_POINTS:
            ci = int(np.argmin(np.abs(c2_worst - mp)))
            bi_w = int(np.argmin(np.abs(blam['worst_curve'] - mp)))
            diff_by_mp[mp].append(c2_hit[ci] - blam['joint_hit'][bi_w])
    stats, dominates = {}, {}
    for mp in MATCHED_POINTS:
        r = s2c_pooled_ci(diff_by_mp[mp])
        stats[mp] = r
        dominates[mp] = r['ci95'][0] > 0
    n_dom = sum(dominates.values())
    contiguous_ok = (n_dom == 3) or any(dominates[a] and dominates[b] for a, b in [(0.50, 0.65), (0.65, 0.80)])
    verdict = 'PASS' if (n_dom >= 2 and contiguous_ok) else 'FAIL'
    print(f"  [S2c sweep] cfg={cfg['name']} margins_pp={[round(stats[mp]['mean']*100,4) for mp in MATCHED_POINTS]} "
          f"n_dom={n_dom} verdict={verdict} conv_frac={n_conv/max(1,n_pts):.3f} ({time.time()-t0:.0f}s)", flush=True)
    return {'config': cfg, 'margins_pp': [stats[mp]['mean'] * 100 for mp in MATCHED_POINTS],
            'ci95_pp': [[c * 100 for c in stats[mp]['ci95']] for mp in MATCHED_POINTS],
            'n_dominant': n_dom, 'verdict': verdict, 'convergence_frac': n_conv / max(1, n_pts)}


def main():
    t0 = time.time()
    check_gpu_idle('CONTROL-T4 Stage C Amazon S2c sweep pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    A, CC = S2CM.A, S2CM.CC

    meta = A.load_meta(); n_items1 = int(meta['n_items']) + 1
    lookups, _ = A.load_lookups()
    S = A.build_or_load_S(n_items1)
    backbone = A.ItemKNNBackbone(S, n_items1, device)
    mv, _ = A.build_match_vectors(lookups, device)
    single = A.single_requests()
    attr_type_of = {r['attrs'][0]: r['attrs'][0][0] for r in single}
    lam_full, _ = A.compute_lambda_full(backbone, A.sample_split('val', A.N_VAL)[0], device, mv, attr_type_of)

    N_CTRL, N_TEST_FR = S2CM.N_CTRL, S2CM.N_TEST_FR
    ctrl_seqs, _ = A.sample_split('val', N_CTRL)
    te_seqs, te_tgt = A.sample_split('test', N_TEST_FR)
    base_ctrl = CC.cache_base(backbone, ctrl_seqs, device)
    base_test = CC.cache_base(backbone, te_seqs, device)
    print(f'[S2c sweep] cached bases ({time.time()-t0:.0f}s)', flush=True)

    COMPOSED = S2CM.COMPOSED
    used_vals = sorted({av for r in COMPOSED for av in r['attrs']})
    calibrators = {}
    for av in used_vals:
        grid = np.linspace(0, lam_full[av[0]] * 1.3, S2CM.GRID_N_CAL); vec = mv[av]
        sat = np.zeros(len(grid))
        for i in range(0, base_ctrl.shape[0], 4096):
            b = base_ctrl[i:i + 4096]
            for li, lam in enumerate(grid):
                tp = torch.topk(b + lam * vec, CC.KTOP, dim=1).indices
                sat[li] += (vec[tp] > 0).float().mean(1).sum().item()
        sat /= base_ctrl.shape[0]; o = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds='clip', increasing=True); iso.fit(sat[o], grid[o])
        calibrators[av] = iso
    print(f'[S2c sweep] calibrators built ({time.time()-t0:.0f}s)', flush=True)

    blam_by_req = {r['id']: CC.blambda_curve(base_test, te_tgt, r['attrs'], mv, lam_full, BLAM_S_GRID)
                   for r in COMPOSED}
    print(f'[S2c sweep] B-lambda cached for all requests ({time.time()-t0:.0f}s)', flush=True)

    results = {}
    for cfg in CONFIGS:
        out = run_config(cfg, CC, COMPOSED, base_ctrl, base_test, te_tgt, mv, lam_full, calibrators, blam_by_req, t0)
        results[cfg['name']] = out

    del base_ctrl, base_test
    torch.cuda.empty_cache()

    rec = results['recorded']
    fidelity = {}
    ok_all = True
    for i, mp in enumerate(MATCHED_POINTS):
        rederived = rec['margins_pp'][i]
        frozen = FROZEN_ANCHOR_PP[mp]
        ok = abs(rederived - frozen) <= 0.001
        ok_all = ok_all and ok
        fidelity[str(mp)] = {'frozen_pp': frozen, 'rederived_pp': rederived, 'ok': ok}
    print(f'[S2c sweep] fidelity: {fidelity}', flush=True)

    payload = {'dataset': 'amazon_s2c', 'fidelity': fidelity, 'fidelity_ok': ok_all,
               'configs': results, 'elapsed_s': time.time() - t0}
    json.dump(payload, open(os.path.join(OUT, 'stageC_amazon_s2c_sweep.json'), 'w'), indent=2, default=_json_default)
    print(f'[S2c sweep] DONE in {time.time()-t0:.0f}s, fidelity_ok={ok_all}', flush=True)
    return 0 if ok_all else 1


if __name__ == '__main__':
    raise SystemExit(main())
