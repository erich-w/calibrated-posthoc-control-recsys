"""MODEGATE-P0X §P2-AMZ preprocessing: build model-ready splits for Amazon
Reviews 2023 Beauty_and_Personal_Care (Probe 0's recommended full-treatment
subset for follow-on probes).

Reuses `five_core()` from probes/p0_datasets/common.py unchanged, and follows
the exact same load/dedup steps as probes/p0_datasets/process_amazon.py so the
resulting post-5-core counts should match Probe 0's already-verified
amazon2023_stats.json (729,576 users / 207,649 items / 6,624,441 interactions,
repeat_fraction_test = 0.0%) as a correctness cross-check. Probe 0 only
computed stats; this script additionally MATERIALIZES {train,val,test}.pkl +
meta.pkl (schema mirrors Music4All-Onion's: 1-indexed item2id, 0=pad,
MAX_LEN=50 left-padded sequences, sliding-window expansion for train) so the
SASRec reference and content-kNN scoring code can consume it the same way.

Run from repo root (CPU, memory-ceiling wrapped like every other batch job
this session):
    bash -c 'ulimit -v $((20*1024*1024)); conda run -n posthoc-control \
        python probes/p2_amazon/preprocess.py'
"""
import os
import sys
import time
import json
import pickle
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'p0_datasets'))
from common import five_core

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_PREFIX = os.path.join(REPO_ROOT, 'data', 'amazon2023_raw', 'beauty_personal_care', 'Beauty_and_Personal_Care')
OUT_DIR = os.path.join(REPO_ROOT, 'data', 'amazon2023_processed', 'beauty_personal_care')
MAX_LEN = 50


def load_raw():
    parts = []
    for split in ('train', 'valid', 'test'):
        p = pd.read_csv(f'{RAW_PREFIX}.{split}.csv', dtype={'user_id': str, 'parent_asin': str})
        parts.append(p)
    df = pd.concat(parts, ignore_index=True)
    del parts
    before = len(df)
    df = df.drop_duplicates(subset=['user_id', 'parent_asin', 'timestamp'])
    print(f"Loaded {before:,} raw rows, {len(df):,} after exact-duplicate drop "
          f"({df['user_id'].nunique():,} users, {df['parent_asin'].nunique():,} items)")
    return df


def main():
    t0 = time.time()
    df = load_raw()
    print("Applying 5-core ...")
    df = five_core(df, user_col='user_id', item_col='parent_asin', min_count=5)
    n_users_5core = df['user_id'].nunique()
    n_items_5core = df['parent_asin'].nunique()
    n_inter_5core = len(df)
    print(f"Post-5-core: {n_users_5core:,} users, {n_items_5core:,} items, {n_inter_5core:,} interactions "
          f"({time.time()-t0:.1f}s elapsed)")
    # Cross-check against Probe 0's already-verified amazon2023_stats.json
    expect = {'n_users': 729576, 'n_items': 207649, 'n_interactions': 6624441}
    got = {'n_users': n_users_5core, 'n_items': n_items_5core, 'n_interactions': n_inter_5core}
    if got != expect:
        print(f"WARNING: post-5-core counts {got} do NOT match Probe 0's verified stats {expect} — "
              f"pipeline has diverged, investigate before trusting downstream numbers.")
    else:
        print("Post-5-core counts match Probe 0's amazon2023_stats.json exactly. Cross-check PASSED.")

    df = df.sort_values(['user_id', 'timestamp'], kind='mergesort').reset_index(drop=True)

    # item2id: 1-indexed, 0 = pad. Assign by first-appearance order for determinism.
    item_ids_sorted = pd.unique(df['parent_asin'])
    item2id = {iid: i + 1 for i, iid in enumerate(item_ids_sorted)}
    n_items = len(item2id)

    train_rows, val_rows, test_rows = [], [], []
    n_users_used = 0
    repeat_hits_test = 0
    train_tgt_counter = Counter()

    def make_seq(items):
        arr = np.zeros(MAX_LEN, dtype=np.int64)
        tail = items[-MAX_LEN:]
        arr[MAX_LEN - len(tail):] = tail
        return arr

    for uid, grp in df.groupby('user_id', sort=False):
        items = [item2id[x] for x in grp['parent_asin'].tolist()]
        if len(items) < 3:
            continue
        n_users_used += 1

        test_hist, test_target = items[:-1], items[-1]
        if test_target in set(test_hist):
            repeat_hits_test += 1
        test_rows.append({'item_seq': make_seq(test_hist), 'target': np.array([test_target], dtype=np.int64)})

        val_hist, val_target = items[:-2], items[-2]
        val_rows.append({'item_seq': make_seq(val_hist), 'target': np.array([val_target], dtype=np.int64)})

        train_items = items[:-2]
        for i in range(1, len(train_items)):
            hist = train_items[:i]
            tgt = train_items[i]
            train_rows.append({'item_seq': make_seq(hist), 'target': np.array([tgt], dtype=np.int64)})
            train_tgt_counter[tgt] += 1

    repeat_fraction_test = repeat_hits_test / len(test_rows) if test_rows else None
    print(f"Materialized: train={len(train_rows):,}, val={len(val_rows):,}, test={len(test_rows):,} "
          f"({time.time()-t0:.1f}s elapsed)")
    print(f"repeat_fraction_test = {repeat_fraction_test*100:.4f}% "
          f"(Probe 0 reported 0.00% for this subset — should match closely)")

    os.makedirs(OUT_DIR, exist_ok=True)
    for name, rows in [('train', train_rows), ('val', val_rows), ('test', test_rows)]:
        with open(os.path.join(OUT_DIR, f'{name}.pkl'), 'wb') as f:
            pickle.dump(rows, f, protocol=pickle.HIGHEST_PROTOCOL)

    meta = {
        'n_items': n_items,
        'item2id': item2id,
        'max_len': MAX_LEN,
        'n_users': n_users_used,
        'dataset': 'amazon2023_beauty_personal_care',
        'source': 'McAuley-Lab/Amazon-Reviews-2023, raw/0core benchmark CSVs, re-processed with '
                   'discovery-fusion\'s own 5-core + leave-last-out (probes/p2_amazon/preprocess.py)',
    }
    with open(os.path.join(OUT_DIR, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f, protocol=pickle.HIGHEST_PROTOCOL)

    stats = {
        'n_users': n_users_used, 'n_items': n_items,
        'n_train_examples': len(train_rows), 'n_val_examples': len(val_rows), 'n_test_examples': len(test_rows),
        'repeat_fraction_test': repeat_fraction_test,
        'crosscheck_vs_probe0_passed': bool(got == expect),
        'elapsed_sec': round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, 'preprocess_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"\nSaved {OUT_DIR}/{{train,val,test,meta}}.pkl + preprocess_stats.json")
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
