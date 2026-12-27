"""STEER_SCALE_DUAL_PILOT_HANDOFF.md §4 Gate B1: does gBCE-SASRec beat popularity
on HR@10 by >= 2x? PASS (gap closed) -> direction DEAD for thesis purposes, STOP
Pilot B. FAIL (gap persists) -> proceed to B2.

Popularity reference (outputs/tableAMZ_content_probe.csv, P2-AMZ / MODEGATE-P0X):
HR@10 = 0.8839%. Reference (full-softmax CE) SASRec: HR@10 = 0.1571% (also beaten
by popularity -- the pathology B1 is testing whether gBCE fixes).
"""
import os
import sys
import json
import pickle

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from legacy_io.eval_metrics import ranks_from_pkl_predictions, per_example_metrics_from_ranks  # noqa: E402

DATA_DIR = os.path.join(REPO_ROOT, 'data/amazon2023_processed/beauty_personal_care')
GBCE_PKL = os.path.join(REPO_ROOT, 'outputs/amazon_beauty_gbce_sasrec_predictions.pkl')
OUT_JSON = os.path.join(REPO_ROOT, 'outputs/pilotB_gateB1_results.json')

POPULARITY_HR10 = 0.8839      # outputs/tableAMZ_content_probe.csv
REFERENCE_CE_SASREC_HR10 = 0.1571
GAP_CLOSE_MULTIPLE = 2.0


def main():
    with open(os.path.join(DATA_DIR, 'test.pkl'), 'rb') as f:
        test = pickle.load(f)
    tgt = np.array([int(s['target'][0]) for s in test], dtype=np.int64)

    with open(GBCE_PKL, 'rb') as f:
        d = pickle.load(f)
    pkl_tgt = np.asarray(d['targets']).ravel()
    if not np.array_equal(pkl_tgt, tgt):
        print("STOP: gBCE predictions' targets do not match test.pkl targets.")
        sys.exit(1)

    ranks = ranks_from_pkl_predictions(d['predictions'], tgt)
    pem = per_example_metrics_from_ranks(ranks)
    gbce_hr10 = pem['HR@10'].mean() * 100
    gbce_hr5 = pem['HR@5'].mean() * 100

    threshold = POPULARITY_HR10 * GAP_CLOSE_MULTIPLE
    gap_closed = gbce_hr10 >= threshold
    verdict_action = 'STOP_DIRECTION_DEAD' if gap_closed else 'PROCEED_TO_B2'

    result = {
        'gate': 'B1',
        'criterion': f'gBCE-SASRec HR@10 >= {GAP_CLOSE_MULTIPLE}x popularity ({threshold:.4f})',
        'gbce_sasrec_HR@10': round(gbce_hr10, 4),
        'gbce_sasrec_HR@5': round(gbce_hr5, 4),
        'popularity_HR@10': POPULARITY_HR10,
        'reference_ce_sasrec_HR@10': REFERENCE_CE_SASREC_HR10,
        'threshold_2x_popularity': round(threshold, 4),
        'gap_closed': bool(gap_closed),
        'action': verdict_action,
    }
    print(json.dumps(result, indent=2))
    with open(OUT_JSON, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nGate B1: gap_closed={gap_closed} -> {verdict_action}")
    if gap_closed:
        print("gBCE (the known 2023 fix) already solves the pathology -- direction DEAD "
              "for thesis purposes (no residual-headroom story). STOP Pilot B.")
    else:
        print("Gap persists after gBCE -- proceed to Stage B2 (sampled softmax + logQ).")


if __name__ == '__main__':
    main()
