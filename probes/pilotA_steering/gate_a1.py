"""STEER_SCALE_DUAL_PILOT_HANDOFF.md §3 Gate A1: unconditioned (NULL-token)
control-SASRec HR@5 must be within +-1.0pp of plain SASRec's reference 34.37.

Run after train_control_sasrec.py's full (non-dry-run) pass has produced
outputs/pilotA_unconditioned_predictions.pkl.
"""
import os
import sys
import json

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from legacy_io.loaders import load_split  # noqa: E402
from legacy_io.eval_metrics import ranks_from_pkl_predictions, per_example_metrics_from_ranks, tag_repeat  # noqa: E402

REFERENCE_HR5 = 34.37  # plain SASRec, per legacy_io/PROVENANCE.md / probes/sanity_gate.py
TOL_PP = 1.0

PRED_PKL = os.path.join(REPO_ROOT, 'outputs/pilotA_unconditioned_predictions.pkl')
OUT_JSON = os.path.join(REPO_ROOT, 'outputs/pilotA_gateA1_results.json')


def main():
    import pickle
    with open(PRED_PKL, 'rb') as f:
        d = pickle.load(f)

    test = load_split('test')
    audio = np.stack([s['audio_seq'] for s in test]).astype(np.int64)
    tgt = np.array([int(s['target'][0]) for s in test], dtype=np.int64)

    pkl_tgt = np.asarray(d['targets']).ravel()
    if not np.array_equal(pkl_tgt, tgt):
        print("STOP: unconditioned predictions' targets do not match test.pkl targets "
              "(N or order mismatch) -- cannot score gate.")
        sys.exit(1)

    ranks = ranks_from_pkl_predictions(d['predictions'], tgt)
    pem = per_example_metrics_from_ranks(ranks)
    repeat_mask = tag_repeat(audio, tgt)

    overall_hr5 = pem['HR@5'].mean() * 100
    repeat_hr5 = pem['HR@5'][repeat_mask].mean() * 100
    novel_hr5 = pem['HR@5'][~repeat_mask].mean() * 100
    diff = overall_hr5 - REFERENCE_HR5
    verdict = 'PASS' if abs(diff) <= TOL_PP else 'FAIL'

    result = {
        'gate': 'A1', 'criterion': f'unconditioned HR@5 within +-{TOL_PP}pp of {REFERENCE_HR5}',
        'overall_HR@5': round(overall_hr5, 4), 'repeat_HR@5': round(repeat_hr5, 4),
        'novel_HR@5': round(novel_hr5, 4), 'reference_HR@5': REFERENCE_HR5,
        'diff_pp': round(diff, 4), 'verdict': verdict,
    }
    print(json.dumps(result, indent=2))
    with open(OUT_JSON, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nGate A1: {verdict}")
    if verdict == 'FAIL':
        print("STOP Pilot A per handoff §3 Stage A1 -- conditioning integration damages "
              "the backbone. Do not proceed to A2/A3/A4.")
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
