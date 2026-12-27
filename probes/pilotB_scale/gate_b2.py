"""STEER_SCALE_DUAL_PILOT_HANDOFF.md §4 Stage B2 (final Pilot B gate, no further
stage after this): does sampled-softmax+logQ SASRec beat popularity on HR@10 by
>= 2x? If popularity still wins after BOTH known corrections (gBCE in B1, this
logQ correction in B2) -> genuine open problem confirmed; direction survives
its own funeral audition and DECISION3.md says so with the numbers.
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
LOGQ_PKL = os.path.join(REPO_ROOT, 'outputs/amazon_beauty_logq_sasrec_predictions.pkl')
OUT_JSON = os.path.join(REPO_ROOT, 'outputs/pilotB_gateB2_results.json')

POPULARITY_HR10 = 0.8839
REFERENCE_CE_SASREC_HR10 = 0.1571
GBCE_HR10 = 0.1527  # outputs/pilotB_gateB1_results.json
GAP_CLOSE_MULTIPLE = 2.0


def main():
    with open(os.path.join(DATA_DIR, 'test.pkl'), 'rb') as f:
        test = pickle.load(f)
    tgt = np.array([int(s['target'][0]) for s in test], dtype=np.int64)

    with open(LOGQ_PKL, 'rb') as f:
        d = pickle.load(f)
    pkl_tgt = np.asarray(d['targets']).ravel()
    if not np.array_equal(pkl_tgt, tgt):
        print("STOP: logQ predictions' targets do not match test.pkl targets.")
        sys.exit(1)

    ranks = ranks_from_pkl_predictions(d['predictions'], tgt)
    pem = per_example_metrics_from_ranks(ranks)
    logq_hr10 = pem['HR@10'].mean() * 100
    logq_hr5 = pem['HR@5'].mean() * 100

    threshold = POPULARITY_HR10 * GAP_CLOSE_MULTIPLE
    gap_closed = logq_hr10 >= threshold
    final_verdict = 'DIRECTION_DEAD_GAP_CLOSED' if gap_closed else 'GENUINE_OPEN_PROBLEM_CONFIRMED'

    result = {
        'gate': 'B2 (final)',
        'criterion': f'sampled-softmax+logQ SASRec HR@10 >= {GAP_CLOSE_MULTIPLE}x popularity ({threshold:.4f})',
        'logq_sasrec_HR@10': round(logq_hr10, 4),
        'logq_sasrec_HR@5': round(logq_hr5, 4),
        'popularity_HR@10': POPULARITY_HR10,
        'reference_ce_sasrec_HR@10': REFERENCE_CE_SASREC_HR10,
        'gbce_sasrec_HR@10_stageB1': GBCE_HR10,
        'threshold_2x_popularity': round(threshold, 4),
        'gap_closed': bool(gap_closed),
        'final_verdict': final_verdict,
    }
    print(json.dumps(result, indent=2))
    with open(OUT_JSON, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nGate B2 (final): gap_closed={gap_closed} -> {final_verdict}")
    if gap_closed:
        print("logQ correction closes the gap -- direction DEAD (a known fix solves it).")
    else:
        print("Popularity still wins after BOTH known corrections (gBCE, logQ) -- "
              "genuine open problem confirmed. Direction survives its own funeral audition.")


if __name__ == '__main__':
    main()
