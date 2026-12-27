"""Sanity gate (handoff §2.7): reproduce SASRec overall HR@5=34.37, novel=21.32
from the ported eval code + saved EACA_Onion predictions, before any probe proceeds.

Run from repo root:
    python probes/sanity_gate.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from legacy_io.loaders import load_split, load_predictions
from legacy_io.eval_metrics import ranks_from_pkl_predictions, per_example_metrics_from_ranks, tag_repeat

REFERENCE = {'overall_HR@5': 34.37, 'repeat_HR@5': 56.56, 'novel_HR@5': 21.32}
TOL = 0.05  # pp, matches old repo's own gate tolerance (probe_b_oracle.py uses 0.5; gauntlet scripts use 0.05)


def main():
    test = load_split('test')
    audio = np.stack([s['audio_seq'] for s in test]).astype(np.int64)
    tgt = np.array([int(s['target'][0]) for s in test], dtype=np.int64)

    d = load_predictions('sasrec')
    pkl_tgt = np.asarray(d['targets']).ravel()
    if not np.array_equal(pkl_tgt, tgt):
        print("STOP: sasrec predictions' targets do not match test.pkl targets (N or order mismatch).")
        sys.exit(1)

    ranks = ranks_from_pkl_predictions(d['predictions'], tgt)
    pem = per_example_metrics_from_ranks(ranks)
    repeat_mask = tag_repeat(audio, tgt)

    results = {
        'overall_HR@5': pem['HR@5'].mean() * 100,
        'repeat_HR@5': pem['HR@5'][repeat_mask].mean() * 100,
        'novel_HR@5': pem['HR@5'][~repeat_mask].mean() * 100,
    }

    print(f"N test = {len(tgt)}, repeat fraction = {repeat_mask.mean()*100:.2f}%")
    print(f"{'metric':<15}{'recomputed':>12}{'reference':>12}{'match':>8}")
    all_ok = True
    for k, ref in REFERENCE.items():
        got = results[k]
        ok = abs(got - ref) < TOL
        all_ok &= ok
        print(f"{k:<15}{got:>12.4f}{ref:>12.4f}{'OK' if ok else 'FAIL':>8}")

    if not all_ok:
        print("\nSTOP: sanity gate FAILED. Every subsequent probe number depends on this "
              "harness being faithfully ported — do not proceed. Report to the owner.")
        sys.exit(1)

    print("\nSanity gate PASSED. Ported eval harness reproduces the reference SASRec numbers.")


if __name__ == '__main__':
    main()
