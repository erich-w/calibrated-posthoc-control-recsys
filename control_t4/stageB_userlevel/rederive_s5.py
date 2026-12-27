"""CONTROL-T4 Stage B -- re-derive Gate S5's (M4A, BERT4Rec) per-example matched-point diff
arrays. Imports gate_s5_eval.py (which itself imports calibrator_gate/composer_gate from
gate_s3_eval.py) for the calibrator fit, and reuses common_b.composer_frontier_with_arrays
(same re-expression of composer_gate's loop used for S3) to retain the (18, N) diff matrix.

Frozen fidelity target (DECISION8 B.4): matched mean_pp
  50: 2.701111111111111, 65: 1.7533333333333334, 80: -0.14777777777777779 (within 0.001pp)

Usage: conda run -n posthoc-control python control_t4/stageB_userlevel/rederive_s5.py
"""
import os
import sys
import json
import time

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, 'thesis_phase1', 'w1_baselines'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t2', 's3_robustness'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t2', 's5_backbone'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t4', 'stageB_userlevel'))

from probes.common_safety import check_gpu_idle  # noqa: E402
from legacy_io.loaders import load_meta, load_split  # noqa: E402
from legacy_io.bert4rec import BERT4Rec  # noqa: E402
from train_plain_sasrec import to_tensors  # noqa: E402
import gate_s5_eval as S5M  # noqa: E402
from common_b import _json_default, composer_frontier_with_arrays  # noqa: E402

OUT = os.path.join(REPO_ROOT, 'control_t4', 'outputs')
os.makedirs(OUT, exist_ok=True)

FROZEN_ANCHOR_PP = {0.50: 2.701111111111111, 0.65: 1.7533333333333334, 0.80: -0.14777777777777779}


def main():
    t0 = time.time()
    if not os.path.exists(S5M.CKPT):
        print(f'[S5 rederive] MISSING {S5M.CKPT}'); return 1
    check_gpu_idle('CONTROL-T4 Stage B S5 re-derivation pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    C1, C2 = S5M.C1, S5M.C2
    n_items = load_meta()['n_items']
    lookups, panel, name2idx = C1.load_attribute_data(device)
    mv, _ = C1.build_match_vectors(lookups, panel, name2idx, device)
    va = to_tensors(load_split('val')); te = to_tensors(load_split('test'))
    va = (va[0].to(device), va[1].to(device)); te = (te[0].to(device), te[1].to(device))
    n_users = te[0].shape[0]

    model = BERT4Rec(n_items, 128).to(device)
    model.load_state_dict(torch.load(S5M.CKPT, map_location=device)); model.eval()
    print(f'[S5 rederive] loaded BERT4Rec backbone ({time.time()-t0:.0f}s)', flush=True)

    lam_full, _ = S5M.compute_lambda_full(model, te[0], device, mv, n_items)
    cal, calibrators = S5M.calibrator_gate(model, mv, va, te, device, lam_full)
    print(f"[S5 rederive] refit calibrator {cal['verdict']} ({cal['calib_overall_pp']:.6f}pp) "
          f"({time.time()-t0:.0f}s)", flush=True)

    MATCHED = S5M.MATCHED if hasattr(S5M, 'MATCHED') else __import__('gate_s3_eval').MATCHED
    import gate_s3_eval as S3M
    MATCHED = S3M.MATCHED
    out = composer_frontier_with_arrays(C1, C2, model, mv, va, te, device, lam_full, calibrators,
                                         S3M.TARGET_GRID, MATCHED, S3M.TOL, S3M.MAX_ITER, S3M.K_MULT)
    print(f"[S5 rederive] composer n_dominant={out['n_dominant_iid']}/3, matched_pp={out['matched_pp']} "
          f"({time.time()-t0:.0f}s)", flush=True)

    fidelity = {}
    ok_all = True
    for mp in MATCHED:
        pooled_mean_pp = out['matched_pp'][mp]
        frozen = FROZEN_ANCHOR_PP[mp]
        ok = abs(pooled_mean_pp - frozen) <= 0.001
        ok_all = ok_all and ok
        fidelity[str(mp)] = {'frozen_pp': frozen, 'rederived_pp': pooled_mean_pp, 'ok': ok}
        print(f'[S5 rederive] mp={mp}: frozen={frozen:.6f}pp rederived={pooled_mean_pp:.6f}pp ok={ok}', flush=True)

    if not ok_all:
        print('[S5 rederive] FIDELITY ANCHOR FAILED -- stopping.', flush=True)
        json.dump({'gate': 'S5', 'fidelity': fidelity, 'stop': True}, open(os.path.join(OUT, 's5_rederive_fidelity.json'), 'w'), indent=2, default=_json_default)
        return 1

    req_ids = [r['id'] for r in out['per_request']]
    npz_payload = {'req_ids': np.array(req_ids)}
    for mp in MATCHED:
        D = np.stack([row['diffs'][mp] for row in out['per_request']], axis=0).astype(np.float32)
        npz_payload[f'mp_{int(mp*100)}'] = D
    np.savez_compressed(os.path.join(OUT, 's5_rederive_diffs.npz'), **npz_payload)
    json.dump({'gate': 'S5', 'fidelity': fidelity, 'stop': False, 'n_users': int(n_users),
               'n_requests': len(req_ids), 'elapsed_s': time.time() - t0},
              open(os.path.join(OUT, 's5_rederive_fidelity.json'), 'w'), indent=2, default=_json_default)
    print(f'[S5 rederive] DONE in {time.time()-t0:.0f}s, fidelity OK, diffs saved.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
