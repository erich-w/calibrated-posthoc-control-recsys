"""CONTROL-T4 Stage B — re-derive T2's (M4A, SASRec seed 1997) per-example matched-point
diff arrays by re-running the frozen t2_composer_frontier.py computation path. Imports that
module (not copying its logic) so every scoring/composer call is the frozen function; only
the per-request loop's bookkeeping is re-expressed here (it lives inline in that module's
main(), not in an importable function) to retain the (18, N) diff matrix the original script
computes and then immediately collapses into a pooled scalar.

Frozen fidelity target (DECISION8 B.4): matched_points_pp mean_diff_pp
  50: 11.231851851851852, 65: 6.52925925925926, 80: 3.0577777777777775   (within 0.001pp)

Usage: conda run -n posthoc-control python control_t4/stageB_userlevel/rederive_t2.py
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
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t4', 'stageB_userlevel'))

from probes.common_safety import check_gpu_idle  # noqa: E402
import t2_composer_frontier as T2M  # noqa: E402  (imports control_t1's C1/C2 as a side effect)
from common_b import _json_default  # noqa: E402

OUT = os.path.join(REPO_ROOT, 'control_t4', 'outputs')
os.makedirs(OUT, exist_ok=True)

FROZEN_ANCHOR_PP = {0.50: 11.231851851851852, 0.65: 6.52925925925926, 0.80: 3.0577777777777775}


def main():
    t0 = time.time()
    check_gpu_idle('CONTROL-T4 Stage B T2 re-derivation pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    C1, C2 = T2M.C1, T2M.C2
    n_items = C1.load_meta()['n_items'] if hasattr(C1, 'load_meta') else None

    from legacy_io.loaders import load_meta, load_split
    from train_plain_sasrec import to_tensors
    n_items = load_meta()['n_items']

    with open(T2M.STAGE1_JSON) as f:
        stage1 = json.load(f)
    lambda_full_type = stage1['lambda_full_by_type']

    lookups, panel, name2idx = C1.load_attribute_data(device)
    match_vectors, pool_sizes = C1.build_match_vectors(lookups, panel, name2idx, device)
    model = C1.load_frozen_backbone(device, n_items)
    print('[T2 rederive] loaded frozen W1a backbone', flush=True)

    calib_npz = np.load(T2M.CALIB_CURVES_NPZ)
    calibrators = {}
    for req in C1.SINGLE_REQUESTS:
        rid = req['id']
        sat = calib_npz[f'{rid}__val_sat']
        lam = calib_npz[f'{rid}__val_lam']
        order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds='clip', increasing=True)
        iso.fit(sat[order], lam[order])
        calibrators[rid] = iso

    def naive_lambda_fn(atype, aval, s):
        return s * lambda_full_type[atype]

    val = load_split('val')
    test = load_split('test')
    va_seq, va_tgt = to_tensors(val)
    te_seq, te_tgt = to_tensors(test)
    va_seq, va_tgt = va_seq.to(device), va_tgt.to(device)
    te_seq, te_tgt = te_seq.to(device), te_tgt.to(device)
    n_users = te_seq.shape[0]
    print(f'[T2 rederive] n_users (test, one row per user, leave-last-out) = {n_users}', flush=True)

    MATCHED_POINTS = T2M.MATCHED_POINTS
    TARGET_GRID = T2M.TARGET_GRID
    TOL, MAX_ITER, K_MULT = T2M.TOL, T2M.MAX_ITER, T2M.K_MULT

    diff_by_mp = {mp: [] for mp in MATCHED_POINTS}
    req_ids = []
    for req in C1.COMPOSED_REQUESTS:
        rid = req['id']
        attrs = req['attrs']
        req_ids.append(rid)

        blam = C2.composed_score_curve(model, te_seq, te_tgt, device, attrs, match_vectors,
                                        naive_lambda_fn, C1.S_GRID)
        blam_sat_curve = blam['joint_sat'].mean(axis=1)
        blam_hit_curve = blam['joint_hit']

        comp_hit_pts = []
        for target in TARGET_GRID:
            lam = {(a, v): float(calibrators[f'{a}:{v}'].predict([target])[0]) for a, v in attrs}
            for it in range(MAX_ITER):
                means = C2.composed_fixed_lambda_means(model, va_seq, va_tgt, device, attrs, match_vectors, lam)
                errs = {k: target - means['per_attr_sat'][f'{k[0]}:{k[1]}'] for k in lam}
                if all(abs(e) <= TOL for e in errs.values()):
                    break
                for k in lam:
                    lam[k] = lam[k] + K_MULT * lambda_full_type[k[0]] * errs[k]
            comp_test = C2.composed_fixed_lambda_eval(model, te_seq, te_tgt, device, attrs, match_vectors, lam)
            comp_hit_pts.append(comp_test['joint_hit'])
        comp_hit_curve = np.stack(comp_hit_pts, axis=0)

        for mp in MATCHED_POINTS:
            blam_idx = int(np.argmin(np.abs(blam_sat_curve - mp)))
            comp_idx = TARGET_GRID.index(mp)
            diff = comp_hit_curve[comp_idx] - blam_hit_curve[blam_idx]
            diff_by_mp[mp].append(diff)
        print(f'  [T2 rederive] {rid} done ({time.time()-t0:.0f}s)', flush=True)

    # ---- fidelity check ----
    fidelity = {}
    ok_all = True
    for mp in MATCHED_POINTS:
        D = np.stack(diff_by_mp[mp], axis=0)   # (18, n_users)
        pooled_mean_pp = float(D.mean()) * 100.0
        frozen = FROZEN_ANCHOR_PP[mp]
        ok = abs(pooled_mean_pp - frozen) <= 0.001
        ok_all = ok_all and ok
        fidelity[str(mp)] = {'frozen_pp': frozen, 'rederived_pp': pooled_mean_pp, 'ok': ok}
        print(f'[T2 rederive] mp={mp}: frozen={frozen:.6f}pp rederived={pooled_mean_pp:.6f}pp ok={ok}', flush=True)

    if not ok_all:
        print('[T2 rederive] FIDELITY ANCHOR FAILED -- stopping, not saving diff arrays as valid.', flush=True)
        json.dump({'gate': 'T2', 'fidelity': fidelity, 'stop': True}, open(os.path.join(OUT, 't2_rederive_fidelity.json'), 'w'), indent=2, default=_json_default)
        return 1

    diffs_npz = {}
    for mp in MATCHED_POINTS:
        D = np.stack(diff_by_mp[mp], axis=0).astype(np.float32)
        diffs_npz[f'mp_{int(mp*100)}'] = D
    np.savez_compressed(os.path.join(OUT, 't2_rederive_diffs.npz'), req_ids=np.array(req_ids), **diffs_npz)
    json.dump({'gate': 'T2', 'fidelity': fidelity, 'stop': False, 'n_users': int(n_users),
               'n_requests': len(req_ids), 'elapsed_s': time.time() - t0},
              open(os.path.join(OUT, 't2_rederive_fidelity.json'), 'w'), indent=2, default=_json_default)
    print(f'[T2 rederive] DONE in {time.time()-t0:.0f}s, fidelity OK, diffs saved.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
