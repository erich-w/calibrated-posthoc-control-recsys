"""CONTROL-T4 Stage B -- re-derive Gate S3's (M4A, seeds 1997/13/42) per-example matched-point
diff arrays. Imports gate_s3_eval.py's calibrator_gate (used AS-IS, unmodified, for calibrator
fitting) and reuses common_b.composer_frontier_with_arrays, which re-expresses composer_gate's
loop (every actual computation call inside it goes through the imported C1/C2 primitives) to
retain the (18, N) diff matrix per seed instead of collapsing it into a pooled scalar.

Frozen fidelity target (DECISION8 B.4): seed-1997 calibrator anchor 2.0384037808368074pp
(exact); composer n_dominant == 3 for EACH of the three seeds (per-seed matched pp margins for
seeds 13/42 were never persisted upstream -- see B.2 finding -- so only n_dominant is checked
for those two).

Usage: conda run -n posthoc-control python control_t4/stageB_userlevel/rederive_s3.py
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
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t4', 'stageB_userlevel'))

from probes.common_safety import check_gpu_idle  # noqa: E402
from legacy_io.loaders import load_meta, load_split  # noqa: E402
from train_plain_sasrec import to_tensors  # noqa: E402
import gate_s3_eval as S3M  # noqa: E402
from common_b import _json_default, composer_frontier_with_arrays  # noqa: E402

OUT = os.path.join(REPO_ROOT, 'control_t4', 'outputs')
os.makedirs(OUT, exist_ok=True)

SEED1997_CALIB_ANCHOR_PP = 2.0384037808368074


def main():
    t0 = time.time()
    check_gpu_idle('CONTROL-T4 Stage B S3 re-derivation pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    C1, C2 = S3M.C1, S3M.C2
    n_items = load_meta()['n_items']
    lookups, panel, name2idx = C1.load_attribute_data(device)
    mv, _ = C1.build_match_vectors(lookups, panel, name2idx, device)
    va = to_tensors(load_split('val')); te = to_tensors(load_split('test'))
    va = (va[0].to(device), va[1].to(device)); te = (te[0].to(device), te[1].to(device))
    n_users = te[0].shape[0]
    print(f'[S3 rederive] n_users = {n_users}', flush=True)

    MATCHED = S3M.MATCHED
    results = {}
    fidelity = {}
    ok_all = True
    for bb in S3M.BACKBONES:
        seed = bb['seed']
        if not os.path.exists(bb['ckpt']):
            print(f"[S3 rederive] MISSING backbone {bb['ckpt']}"); return 1
        model = S3M.load_backbone(bb['ckpt'], device, n_items)
        lam_full, _ = S3M.compute_lambda_full(model, te[0], device, mv, n_items)
        cal, calibrators = S3M.calibrator_gate(model, mv, va, te, device, lam_full)
        print(f"[S3 rederive] seed {seed}: calib {cal['verdict']} ({cal['calib_overall_pp']:.6f}pp) "
              f"({time.time()-t0:.0f}s)", flush=True)

        out = composer_frontier_with_arrays(C1, C2, model, mv, va, te, device, lam_full, calibrators,
                                             S3M.TARGET_GRID, MATCHED, S3M.TOL, S3M.MAX_ITER, S3M.K_MULT)
        results[seed] = {'calib_pp': cal['calib_overall_pp'], 'n_dominant': out['n_dominant_iid'],
                          'matched_pp': out['matched_pp'], 'per_request': out['per_request']}
        print(f"[S3 rederive] seed {seed}: composer n_dominant={out['n_dominant_iid']}/3, "
              f"matched_pp={out['matched_pp']} ({time.time()-t0:.0f}s)", flush=True)

        seed_ok = out['n_dominant_iid'] == 3
        if seed == 1997:
            calib_ok = abs(cal['calib_overall_pp'] - SEED1997_CALIB_ANCHOR_PP) <= 0.001
            seed_ok = seed_ok and calib_ok
            fidelity[str(seed)] = {'calib_frozen_pp': SEED1997_CALIB_ANCHOR_PP,
                                    'calib_rederived_pp': cal['calib_overall_pp'], 'calib_ok': calib_ok,
                                    'n_dominant': out['n_dominant_iid'], 'n_dominant_ok': out['n_dominant_iid'] == 3,
                                    'ok': seed_ok}
        else:
            fidelity[str(seed)] = {'n_dominant': out['n_dominant_iid'],
                                    'n_dominant_ok': out['n_dominant_iid'] == 3, 'ok': seed_ok}
        ok_all = ok_all and seed_ok
        del model
        torch.cuda.empty_cache()

    print(json.dumps(fidelity, indent=2), flush=True)
    if not ok_all:
        print('[S3 rederive] FIDELITY ANCHOR FAILED -- stopping.', flush=True)
        json.dump({'gate': 'S3', 'fidelity': fidelity, 'stop': True}, open(os.path.join(OUT, 's3_rederive_fidelity.json'), 'w'), indent=2, default=_json_default)
        return 1

    npz_payload = {}
    req_ids = [r['id'] for r in results[1997]['per_request']]
    npz_payload['req_ids'] = np.array(req_ids)
    for seed, r in results.items():
        for mp in MATCHED:
            D = np.stack([row['diffs'][mp] for row in r['per_request']], axis=0).astype(np.float32)
            npz_payload[f'seed{seed}_mp_{int(mp*100)}'] = D
    np.savez_compressed(os.path.join(OUT, 's3_rederive_diffs.npz'), **npz_payload)
    json.dump({'gate': 'S3', 'fidelity': fidelity, 'stop': False, 'n_users': int(n_users),
               'n_requests': len(req_ids), 'elapsed_s': time.time() - t0,
               'matched_pp_per_seed': {str(s): r['matched_pp'] for s, r in results.items()}},
              open(os.path.join(OUT, 's3_rederive_fidelity.json'), 'w'), indent=2, default=_json_default)
    print(f'[S3 rederive] DONE in {time.time()-t0:.0f}s, fidelity OK, diffs saved.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
