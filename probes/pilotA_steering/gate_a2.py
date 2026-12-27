"""STEER_SCALE_DUAL_PILOT_HANDOFF.md §3 Gate A2: oracle-conditioned (true-target-
genre-token) HR@5 must be >= plain SASRec + 5.0pp, with a paired bootstrap 95% CI
on the (oracle - reference) difference that excludes +2.0pp (i.e. CI lower bound
> 2.0pp) -- a near-miss is a miss, per the handoff's honesty rules.

Only meaningful to run if Gate A1 PASSED. Run after train_control_sasrec.py's
full pass has produced outputs/pilotA_oracle_predictions.pkl.
"""
import os
import sys
import json
import pickle

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from legacy_io.loaders import load_split, load_predictions  # noqa: E402
from legacy_io.eval_metrics import ranks_from_pkl_predictions, per_example_metrics_from_ranks  # noqa: E402
from legacy_io.significance import paired_bootstrap  # noqa: E402

MIN_GAIN_PP = 5.0
EXCLUDE_BELOW_PP = 2.0

ORACLE_PKL = os.path.join(REPO_ROOT, 'outputs/pilotA_oracle_predictions.pkl')
OUT_JSON = os.path.join(REPO_ROOT, 'outputs/pilotA_gateA2_results.json')


def main():
    test = load_split('test')
    tgt = np.array([int(s['target'][0]) for s in test], dtype=np.int64)

    with open(ORACLE_PKL, 'rb') as f:
        oracle = pickle.load(f)
    oracle_tgt = np.asarray(oracle['targets']).ravel()
    if not np.array_equal(oracle_tgt, tgt):
        print("STOP: oracle predictions' targets do not match test.pkl targets.")
        sys.exit(1)

    ref = load_predictions('sasrec')
    ref_tgt = np.asarray(ref['targets']).ravel()
    if not np.array_equal(ref_tgt, tgt):
        print("STOP: reference sasrec predictions' targets do not match test.pkl targets.")
        sys.exit(1)

    oracle_ranks = ranks_from_pkl_predictions(oracle['predictions'], tgt)
    ref_ranks = ranks_from_pkl_predictions(ref['predictions'], tgt)
    oracle_hr5 = per_example_metrics_from_ranks(oracle_ranks)['HR@5']
    ref_hr5 = per_example_metrics_from_ranks(ref_ranks)['HR@5']

    diff = (oracle_hr5 - ref_hr5).astype(float)  # per-example {-1,0,1}
    n = len(diff)
    mean_diff_pp = diff.mean() * 100

    boot = paired_bootstrap(diff.reshape(1, -1), n)  # (B,1)
    boot_pp = boot[:, 0] * 100
    ci_lo, ci_hi = np.percentile(boot_pp, [2.5, 97.5])

    meets_min_gain = mean_diff_pp >= MIN_GAIN_PP
    ci_excludes_floor = ci_lo > EXCLUDE_BELOW_PP
    verdict = 'PASS' if (meets_min_gain and ci_excludes_floor) else 'FAIL'

    result = {
        'gate': 'A2',
        'criterion': f'oracle HR@5 >= reference + {MIN_GAIN_PP}pp, 95% CI lower bound > {EXCLUDE_BELOW_PP}pp',
        'oracle_HR@5': round(oracle_hr5.mean() * 100, 4),
        'reference_HR@5': round(ref_hr5.mean() * 100, 4),
        'mean_diff_pp': round(mean_diff_pp, 4),
        'ci95_lo_pp': round(ci_lo, 4), 'ci95_hi_pp': round(ci_hi, 4),
        'meets_min_gain_5pp': bool(meets_min_gain),
        'ci_excludes_2pp_floor': bool(ci_excludes_floor),
        'verdict': verdict,
    }
    print(json.dumps(result, indent=2))
    with open(OUT_JSON, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nGate A2: {verdict}")
    if verdict == 'FAIL':
        print("STOP Pilot A per handoff §3 Stage A2 -- model is not usefully exploiting "
              "the genre condition. Do not proceed to A3/A4.")
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
