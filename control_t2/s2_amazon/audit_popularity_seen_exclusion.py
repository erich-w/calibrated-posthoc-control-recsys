"""CONTROL-T2 pre-freeze audit (2026-07-19) — popularity HR@10 with seen-item exclusion.

The S2 backbone selection (DECISION6 2026-07-18) compared item-kNN (1.3966%) against the
historical popularity number (0.8839%, outputs/tableAMZ_content_probe.csv) describing the
protocols as identical. One asymmetry existed: backbone_itemknn.py excludes each user's
already-seen items from the candidates ranked above the target (standard next-item kNN);
the popularity eval (probes/p2_amazon/amazon_probe.py worst_case_rank_batched) did not.

This script quantifies that asymmetry on the identical protocol otherwise (full-catalog
worst-case-tie rank, leave-last-out, full 729,576-example TEST set, popularity = train-target
frequency exactly as amazon_probe.py builds it):
  1. reproduces the no-exclusion number (must equal 0.8839%), and
  2. re-scores popularity WITH seen-exclusion (item-kNN's rule: worst-case rank counts only
     non-history, non-target candidates with score >= target's).
Writes control_t2/outputs/audit_popularity_seen_exclusion.json. Selection verdict is robust
either way (0.8848% < 1.3966%); the DECISION6 audit entry records this as a protocol footnote.

Run from repo root:
    python control_t2/s2_amazon/audit_popularity_seen_exclusion.py
"""
import os
import json
import time
import pickle
from collections import Counter

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(REPO, "data/amazon2023_processed/beauty_personal_care")
OUT = os.path.join(REPO, "control_t2/outputs/audit_popularity_seen_exclusion.json")


def main():
    t0 = time.time()
    meta = pickle.load(open(os.path.join(DATA, "meta.pkl"), "rb"))
    n_items = int(meta["n_items"])
    train = pickle.load(open(os.path.join(DATA, "train.pkl"), "rb"))
    train_tgt = np.array([int(np.asarray(ex["target"]).ravel()[0]) for ex in train], dtype=np.int64)
    del train
    test = pickle.load(open(os.path.join(DATA, "test.pkl"), "rb"))
    test_seqs = [ex["item_seq"][ex["item_seq"] > 0].astype(np.int64) for ex in test]
    test_tgt = np.array([int(np.asarray(ex["target"]).ravel()[0]) for ex in test], dtype=np.int64)
    del test
    n_test = len(test_tgt)
    print(f"[audit] loaded n_test={n_test} ({time.time()-t0:.0f}s)", flush=True)

    freq = np.zeros(n_items + 1)
    for i, v in Counter(train_tgt.tolist()).items():
        freq[i] = v
    asc = np.sort(freq[1:])
    n = len(asc)
    tf = freq[test_tgt]
    # worst-case rank without exclusion = #{items with freq >= freq[tgt]} (incl. tgt itself),
    # exactly amazon_probe.py's worst_case_rank_batched on the popularity score vector
    total_ge = n - np.searchsorted(asc, tf, side="left")
    hr10_noexcl = float((total_ge <= 10).mean() * 100)

    hits = 0
    for gi in range(n_test):
        h = test_seqs[gi]
        # history items scoring >= target (excluding the target itself if repeated)
        n_hist_ge = int(((freq[h] >= tf[gi]) & (h != test_tgt[gi])).sum())
        n_ge = int(total_ge[gi]) - 1 - n_hist_ge   # -1 removes the target itself
        if n_ge + 1 <= 10:
            hits += 1
    hr10_excl = float(100.0 * hits / n_test)

    out = {
        "audit": "popularity HR@10 with vs without seen-item exclusion (protocol-asymmetry check)",
        "n_test": n_test,
        "popularity_HR@10_pct_no_exclusion": round(hr10_noexcl, 4),
        "historical_reference_pct": 0.8839,
        "reproduces_historical": abs(hr10_noexcl - 0.8839) < 0.005,
        "popularity_HR@10_pct_with_seen_exclusion": round(hr10_excl, 4),
        "itemknn_HR@10_pct": 1.3966,
        "backbone_selection_robust_to_protocol": hr10_excl < 1.3966,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    json.dump(out, open(OUT, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
