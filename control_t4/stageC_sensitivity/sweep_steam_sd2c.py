"""CONTROL-T4 Stage C -- Steam SD2c tol/cap spot-check ONLY (tol=0.01, cap=60), at the RECORDED
K=0.25 (SD1-selected SASRec backbone). No gain sweep here: Steam already has a frozen +/-50% K
sensitivity check (gate_sd2c_results.json K_sensitivity_pm50pct) per D2 -- not rerun. Imports
control_t3/control_t2 primitives (common_steam, common_amz_compose) exactly as
gate_sd2c_composition.py does; only the per-config loop and bootstrap re-expression are new
orchestration (the bootstrap itself, sd2c_user_bootstrap/sd2c_holm, is a direct re-expression of
that gate script's own small top-level functions -- no frozen scoring math reimplemented).

Fidelity anchor (recorded K=0.25, tol=0.02, max_iter=30) must reproduce SD2c's frozen
-0.4769/-0.4428/-0.3922pp at {50,65,80}% to within 0.001pp before any swept config counts.

Usage: conda run -n posthoc-control python control_t4/stageC_sensitivity/sweep_steam_sd2c.py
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
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t3', 'stage2_steam'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t2', 's2_amazon'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t4', 'stageC_sensitivity'))

from probes.common_safety import check_gpu_idle  # noqa: E402
import common_steam as CS  # noqa: E402
import common_amz_compose as CC  # noqa: E402
from gate_sd2c_composition import COMPOSED  # noqa: E402  (panel definition, not logic)
from common_c import _json_default, sd2c_user_bootstrap, sd2c_holm  # noqa: E402

OUT = os.path.join(REPO_ROOT, 'control_t4', 'outputs')
os.makedirs(OUT, exist_ok=True)

FROZEN_ANCHOR_PP = {0.50: -0.4769444465637207, 0.65: -0.44277780689299107, 0.80: -0.3922222647815943}
MATCHED_POINTS = [0.50, 0.65, 0.80]
TARGET_GRID = [0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.80, 0.90]
BLAM_S_GRID = list(np.linspace(0.0, 1.0, 200))
TOL_RECORDED, MAX_ITER_RECORDED = 0.02, 30
K_RECORDED = 0.25   # SD1 K_selected, from gate_sd2c_results.json
MARGIN_PP = 0.25
N_CTRL, N_TEST_FR, GRID_N_CAL = 3000, 20000, 200

CONFIGS = [
    {'name': 'recorded', 'k_mult': K_RECORDED, 'tol': TOL_RECORDED, 'max_iter': MAX_ITER_RECORDED},
    {'name': 'tol_0.01', 'k_mult': K_RECORDED, 'tol': 0.01, 'max_iter': MAX_ITER_RECORDED},
    {'name': 'cap_60', 'k_mult': K_RECORDED, 'tol': TOL_RECORDED, 'max_iter': 60},
]


def run_config(cfg, base_ctrl, base_test, te_tgt, mv, lam_full, calibrators, blam_by_req, t0):
    k_mult, tol, max_iter = cfg['k_mult'], cfg['tol'], cfg['max_iter']
    D = {mp: [] for mp in MATCHED_POINTS}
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
            bi = int(np.argmin(np.abs(blam['worst_curve'] - mp)))
            D[mp].append(c2_hit[ci] - blam['joint_hit'][bi])
    Dmat = {mp: np.stack(D[mp], axis=1) for mp in MATCHED_POINTS}   # (n_users, n_req)

    stats, pvals = {}, []
    for mp in MATCHED_POINTS:
        mean, ci, p = sd2c_user_bootstrap(Dmat[mp])
        stats[mp] = {'mean_diff_pp': mean * 100, 'ci95_pp': [ci[0] * 100, ci[1] * 100], 'p_value': p}
        pvals.append(p)
    adj = sd2c_holm(pvals)
    dominates, dir_only = {}, {}
    for i, mp in enumerate(MATCHED_POINTS):
        stats[mp]['holm_p'] = float(adj[i])
        ci_lo = stats[mp]['ci95_pp'][0]; mean = stats[mp]['mean_diff_pp']
        sig = adj[i] < 0.05 and ci_lo > 0
        dominates[mp] = bool(sig and mean >= MARGIN_PP)
        dir_only[mp] = bool(sig and 0 < mean < MARGIN_PP)
    n_dom = sum(dominates.values())
    contiguous_ok = (n_dom == 3) or any(dominates[a] and dominates[b] for a, b in [(0.50, 0.65), (0.65, 0.80)])
    verdict = 'PASS' if (n_dom >= 2 and contiguous_ok) else 'FAIL'
    print(f"  [SD2c sweep] cfg={cfg['name']} margins_pp={[round(stats[mp]['mean_diff_pp'],4) for mp in MATCHED_POINTS]} "
          f"n_dom={n_dom} verdict={verdict} conv_frac={n_conv/max(1,n_pts):.3f} ({time.time()-t0:.0f}s)", flush=True)
    return {'config': cfg, 'margins_pp': [stats[mp]['mean_diff_pp'] for mp in MATCHED_POINTS],
            'ci95_pp': [stats[mp]['ci95_pp'] for mp in MATCHED_POINTS],
            'n_dominant': n_dom, 'verdict': verdict, 'convergence_frac': n_conv / max(1, n_pts)}


def main():
    t0 = time.time()
    check_gpu_idle('CONTROL-T4 Stage C Steam SD2c sweep pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    backbone, sel, n_items1 = CS.load_selected_backbone(device)
    print(f'[SD2c sweep] backbone={sel}', flush=True)
    lookups, lmeta = CS.load_lookups()
    mv, _ = CS.build_match_vectors(lookups, lmeta, device)
    single = CS.single_requests(lmeta)
    attr_type_of = {r['attrs'][0]: r['attrs'][0][0] for r in single}
    va_seqs_full, _ = CS.sample_split('val', CS.N_VAL)
    lam_full, _ = CS.compute_lambda_full(backbone, va_seqs_full, device, mv, attr_type_of)

    ctrl_seqs, _ = CS.sample_split('val', N_CTRL)
    te_seqs, te_tgt = CS.sample_split('test', N_TEST_FR)
    base_ctrl = CC.cache_base(backbone, ctrl_seqs, device)
    base_test = CC.cache_base(backbone, te_seqs, device)
    print(f'[SD2c sweep] cached bases ({time.time()-t0:.0f}s)', flush=True)

    used = sorted({av for r in COMPOSED for av in r['attrs']})
    calibrators = {}
    for av in used:
        grid = np.linspace(0, lam_full[av[0]] * 1.3, GRID_N_CAL); vec = mv[av]
        sat = np.zeros(len(grid))
        for i in range(0, base_ctrl.shape[0], 4096):
            b = base_ctrl[i:i + 4096]
            for li, lam in enumerate(grid):
                tp = torch.topk(b + lam * vec, CC.KTOP, dim=1).indices
                sat[li] += (vec[tp] > 0).float().mean(1).sum().item()
        sat /= base_ctrl.shape[0]; o = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds='clip', increasing=True); iso.fit(sat[o], grid[o])
        calibrators[av] = iso
    print(f'[SD2c sweep] calibrators built ({time.time()-t0:.0f}s)', flush=True)

    blam_by_req = {r['id']: CC.blambda_curve(base_test, te_tgt, r['attrs'], mv, lam_full, BLAM_S_GRID)
                   for r in COMPOSED}
    print(f'[SD2c sweep] B-lambda cached for all requests ({time.time()-t0:.0f}s)', flush=True)

    results = {}
    for cfg in CONFIGS:
        out = run_config(cfg, base_ctrl, base_test, te_tgt, mv, lam_full, calibrators, blam_by_req, t0)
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
    print(f'[SD2c sweep] fidelity: {fidelity}', flush=True)

    payload = {'dataset': 'steam_sd2c', 'backbone': sel, 'fidelity': fidelity, 'fidelity_ok': ok_all,
               'configs': results, 'elapsed_s': time.time() - t0}
    json.dump(payload, open(os.path.join(OUT, 'stageC_steam_sd2c_sweep.json'), 'w'), indent=2, default=_json_default)
    print(f'[SD2c sweep] DONE in {time.time()-t0:.0f}s, fidelity_ok={ok_all}', flush=True)
    return 0 if ok_all else 1


if __name__ == '__main__':
    raise SystemExit(main())
