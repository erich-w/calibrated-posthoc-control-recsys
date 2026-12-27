"""CONTROL-T4 Stage B -- re-derive Gate S2c REVISED's (Amazon, item-kNN) per-example
matched-point (worst-attr axis, the gated one) diff arrays, by re-running the frozen
gate_s2c_composition.py computation path. Imports that module for its constants and the
common_amz/common_amz_compose primitives (not copying their logic); only the per-request
orchestration loop is re-expressed to retain the (18, N) diff matrix.

Frozen fidelity target (DECISION8 B.4), matched_worst_pp mean_diff_pp:
  50: -0.0008333333333333334, 65: 0.03388888888888889, 80: 0.030555555555555555 (within 0.001pp)

VRAM note: base_test cache is N_TEST_FR(20000) x n_items1(~207650) float32 ~= 16.6GB, base_ctrl
~2.5GB. Freed explicitly at the end. Run this script ALONE (not concurrently with other GPU work).

Usage: conda run -n posthoc-control python control_t4/stageB_userlevel/rederive_s2c.py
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

from probes.common_safety import check_gpu_idle  # noqa: E402
import gate_s2c_composition as S2CM  # noqa: E402
from common_b import _json_default  # noqa: E402

OUT = os.path.join(REPO_ROOT, 'control_t4', 'outputs')
os.makedirs(OUT, exist_ok=True)

FROZEN_ANCHOR_PP = {0.50: -0.0008333333333333334, 0.65: 0.03388888888888889, 0.80: 0.030555555555555555}


def main():
    t0 = time.time()
    check_gpu_idle('CONTROL-T4 Stage B S2c re-derivation pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    A, CC = S2CM.A, S2CM.CC

    meta = A.load_meta(); n_items1 = int(meta['n_items']) + 1
    lookups, _ = A.load_lookups()
    S = A.build_or_load_S(n_items1)
    backbone = A.ItemKNNBackbone(S, n_items1, device)
    mv, pools = A.build_match_vectors(lookups, device)
    single = A.single_requests()
    attr_type_of = {r['attrs'][0]: r['attrs'][0][0] for r in single}
    lam_full, _ = A.compute_lambda_full(backbone, A.sample_split('val', A.N_VAL)[0], device, mv, attr_type_of)
    print(f'[S2c rederive] lambda_full: {lam_full} ({time.time()-t0:.0f}s)', flush=True)

    N_CTRL, N_TEST_FR = S2CM.N_CTRL, S2CM.N_TEST_FR
    ctrl_seqs, _ = A.sample_split('val', N_CTRL)
    te_seqs, te_tgt = A.sample_split('test', N_TEST_FR)
    n_users = len(te_seqs)
    base_ctrl = CC.cache_base(backbone, ctrl_seqs, device)
    base_test = CC.cache_base(backbone, te_seqs, device)
    print(f'[S2c rederive] cached bases: ctrl {tuple(base_ctrl.shape)}, test {tuple(base_test.shape)}, '
          f'n_users={n_users} ({time.time()-t0:.0f}s)', flush=True)
    print(check_gpu_idle('after caching bases'))

    COMPOSED = S2CM.COMPOSED
    used_vals = sorted({av for r in COMPOSED for av in r['attrs']})
    cal_grids = {av: np.linspace(0, lam_full[av[0]] * 1.3, S2CM.GRID_N_CAL) for av in used_vals}
    cal_curves = {}
    for av in used_vals:
        vec = mv[av]; grid = cal_grids[av]
        sat = np.zeros(len(grid))
        for i in range(0, base_ctrl.shape[0], 4096):
            b = base_ctrl[i:i + 4096]
            for li, lam in enumerate(grid):
                tp = torch.topk(b + lam * vec, CC.KTOP, dim=1).indices
                sat[li] += (vec[tp] > 0).float().mean(1).sum().item()
        cal_curves[av] = sat / base_ctrl.shape[0]
    calibrators = {}
    for av in used_vals:
        sat = cal_curves[av]; grid = cal_grids[av]; o = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds='clip', increasing=True); iso.fit(sat[o], grid[o])
        calibrators[av] = iso
    print(f'[S2c rederive] warm-start calibrators built ({time.time()-t0:.0f}s)', flush=True)

    MATCHED_POINTS = S2CM.MATCHED_POINTS
    TARGET_GRID = S2CM.TARGET_GRID
    BLAM_S_GRID = S2CM.BLAM_S_GRID
    TOL, MAX_ITER, K_MULT = S2CM.TOL, S2CM.MAX_ITER, S2CM.K_MULT

    diff_by_mp = {mp: [] for mp in MATCHED_POINTS}
    req_ids = []
    for req in COMPOSED:
        attrs = req['attrs']
        req_ids.append(req['id'])
        blam = CC.blambda_curve(base_test, te_tgt, attrs, mv, lam_full, BLAM_S_GRID)
        c2_hit, c2_worst = [], []
        for target in TARGET_GRID:
            warm = {av: float(calibrators[av].predict([target])[0]) for av in attrs}
            lam, conv, _ = CC.closed_loop_lambda(base_ctrl, attrs, mv, lam_full, target, warm,
                                                 tol=TOL, max_iter=MAX_ITER, k_mult=K_MULT)
            r = CC.eval_fixed_lambda(base_test, te_tgt, attrs, mv, lam)
            c2_hit.append(r['joint_hit']); c2_worst.append(r['worst_attr_sat'].mean())
        c2_hit = np.stack(c2_hit); c2_worst = np.array(c2_worst)

        for mp in MATCHED_POINTS:
            ci = int(np.argmin(np.abs(c2_worst - mp)))
            bi_w = int(np.argmin(np.abs(blam['worst_curve'] - mp)))
            diff = c2_hit[ci] - blam['joint_hit'][bi_w]
            diff_by_mp[mp].append(diff)
        print(f"  [S2c rederive] {req['id']} done ({time.time()-t0:.0f}s)", flush=True)

    fidelity = {}
    ok_all = True
    for mp in MATCHED_POINTS:
        D = np.stack(diff_by_mp[mp], axis=0)
        pooled_mean_pp = float(D.mean()) * 100.0
        frozen = FROZEN_ANCHOR_PP[mp]
        ok = abs(pooled_mean_pp - frozen) <= 0.001
        ok_all = ok_all and ok
        fidelity[str(mp)] = {'frozen_pp': frozen, 'rederived_pp': pooled_mean_pp, 'ok': ok}
        print(f'[S2c rederive] mp={mp}: frozen={frozen:.6f}pp rederived={pooled_mean_pp:.6f}pp ok={ok}', flush=True)

    del base_ctrl, base_test
    torch.cuda.empty_cache()

    if not ok_all:
        print('[S2c rederive] FIDELITY ANCHOR FAILED -- stopping.', flush=True)
        json.dump({'gate': 'S2c', 'fidelity': fidelity, 'stop': True}, open(os.path.join(OUT, 's2c_rederive_fidelity.json'), 'w'), indent=2, default=_json_default)
        return 1

    diffs_npz = {}
    for mp in MATCHED_POINTS:
        D = np.stack(diff_by_mp[mp], axis=0).astype(np.float32)
        diffs_npz[f'mp_{int(mp*100)}'] = D
    np.savez_compressed(os.path.join(OUT, 's2c_rederive_diffs.npz'), req_ids=np.array(req_ids), **diffs_npz)
    json.dump({'gate': 'S2c', 'fidelity': fidelity, 'stop': False, 'n_users': int(n_users),
               'n_requests': len(req_ids), 'elapsed_s': time.time() - t0},
              open(os.path.join(OUT, 's2c_rederive_fidelity.json'), 'w'), indent=2, default=_json_default)
    print(f'[S2c rederive] DONE in {time.time()-t0:.0f}s, fidelity OK, diffs saved.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
