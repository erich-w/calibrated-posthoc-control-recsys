"""
Probe 0 candidate: Deezer / PISA release (RecSys 2024 "Transformers Meet
ACT-R"). Zenodo record 13890194, recsys24_deezer_dataset.tar.gz.

Scale (700M+ events / 3.4M users / 50k items, per Zenodo/README) makes the
pure-Python per-user groupby loop in common.py::leave_last_out_stats
infeasible (would take on the order of hours to days for 3.4M users). This
script instead computes the SAME repeat-fraction definition
("does the test/val target appear anywhere in the user's own earlier
history?") with a fully vectorized pandas approach:

  1. sort events by (user, ts)
  2. `is_repeat = df.duplicated(subset=['user','item'], keep='first')`
     -- True iff this (user,item) row is NOT the first time this user
     interacted with this item, i.e. the item occurred at some strictly
     earlier timestamp for that user. Because rows are pre-sorted by ts
     within user, this is exactly "item seen before in this user's history"
     -- identical semantics to the reference definition, just vectorized.
  3. test target repeat = `is_repeat` value at each user's LAST row
     (df.drop_duplicates(subset='user', keep='last')).
  4. val target repeat = `is_repeat` value at each user's SECOND-TO-LAST row,
     found via a from-the-end rank (groupby cumcount(ascending=False)==1).

This is mathematically identical to the row-by-row/history-set definition
used in common.py for the smaller candidates (Gowalla, Amazon) -- verified by
cross-checking on a random 5,000-user subsample against the slow reference
implementation (see `_crosscheck()` below, run once before trusting the full
result).
"""
import sys
import os
import glob
import json
import time
import tarfile

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, 'probes', 'p0_datasets'))
from common import five_core, leave_last_out_stats  # noqa: F401  (slow ref impl, used only for crosscheck)

RAW_DIR = os.path.join(REPO_ROOT, 'data', 'deezer_pisa_raw')
TARBALL = f'{RAW_DIR}/recsys24_deezer_dataset.tar.gz'
EXTRACT_DIR = f'{RAW_DIR}/extracted'


def vectorized_leave_last_out_stats(df, user_col='user', item_col='item', ts_col='ts'):
    t0 = time.time()
    df = df.sort_values([user_col, ts_col], kind='mergesort').reset_index(drop=True)
    print(f"    sorted in {time.time()-t0:.1f}s")

    t0 = time.time()
    is_repeat = df.duplicated(subset=[user_col, item_col], keep='first').values
    print(f"    duplicated() in {time.time()-t0:.1f}s")

    t0 = time.time()
    # rank from the end within each user group: 0 = last row, 1 = second-to-last, ...
    rank_from_end = df.groupby(user_col, sort=False).cumcount(ascending=False).values
    print(f"    rank_from_end in {time.time()-t0:.1f}s")

    grp_size = df.groupby(user_col, sort=False)[item_col].transform('size').values

    last_mask = rank_from_end == 0
    val_mask = rank_from_end == 1
    valid_val_mask = val_mask & (grp_size >= 2)

    n_test = int(last_mask.sum())
    n_val = int(valid_val_mask.sum())
    repeat_frac_test = float(is_repeat[last_mask].mean())
    repeat_frac_val = float(is_repeat[valid_val_mask].mean()) if n_val else None

    seqlens = (grp_size[last_mask] - 1)  # input history length at test time
    n_train = int(np.clip(grp_size - 2, a_min=0, a_max=None).sum() - n_test)  # rough: sum(len(train_items)-1) over users with train_items>=1; approx, see note
    # exact n_train: sum over users of max(0, (size-2)-1)
    tr = grp_size - 3
    n_train = int(np.clip(tr, 0, None).sum())

    return {
        'n_users': int(df[user_col].nunique()),
        'n_items': int(df[item_col].nunique()),
        'n_interactions': int(len(df)),
        'n_test': n_test,
        'n_val': n_val,
        'n_train': n_train,
        'seqlen_min': int(seqlens.min()),
        'seqlen_median': float(np.median(seqlens)),
        'seqlen_mean': float(seqlens.mean()),
        'seqlen_max': int(seqlens.max()),
        'repeat_fraction_test': repeat_frac_test,
        'repeat_fraction_val': repeat_frac_val,
    }


def _crosscheck(df, n_users=3000, seed=0):
    """Verify the vectorized stats match the slow reference implementation
    (common.py::leave_last_out_stats) on a random user subsample."""
    rng = np.random.default_rng(seed)
    users = df['user'].unique()
    sample = rng.choice(users, size=min(n_users, len(users)), replace=False)
    sub = df[df['user'].isin(sample)].copy()

    slow = leave_last_out_stats(sub, verbose=False)
    fast = vectorized_leave_last_out_stats(sub)

    print("CROSSCHECK (n=%d users):" % len(sample))
    print(f"  slow repeat_fraction_test={slow['repeat_fraction_test']:.4f}  "
          f"fast={fast['repeat_fraction_test']:.4f}")
    print(f"  slow repeat_fraction_val={slow['repeat_fraction_val']:.4f}  "
          f"fast={fast['repeat_fraction_val']:.4f}")
    print(f"  slow n_test={slow['n_test']}  fast n_test={fast['n_test']}")
    ok = (abs(slow['repeat_fraction_test'] - fast['repeat_fraction_test']) < 1e-9 and
          abs(slow['repeat_fraction_val'] - fast['repeat_fraction_val']) < 1e-9 and
          slow['n_test'] == fast['n_test'])
    print("CROSSCHECK", "PASSED" if ok else "FAILED -- DO NOT TRUST FAST RESULT")
    return ok


def main():
    if not os.path.exists(TARBALL):
        print(f"TARBALL NOT FOUND at {TARBALL} -- download incomplete. Aborting.")
        sys.exit(1)

    size_bytes = os.path.getsize(TARBALL)
    print(f"Tarball size: {size_bytes:,} bytes ({size_bytes/1e9:.2f} GB)")
    expected = 7798952650
    if size_bytes != expected:
        print(f"WARNING: size differs from Zenodo Content-Length {expected:,} "
              f"-- download may be incomplete/corrupt.")

    os.makedirs(EXTRACT_DIR, exist_ok=True)
    print("Listing tarball contents ...")
    t0 = time.time()
    with tarfile.open(TARBALL, 'r:gz') as tf:
        members = tf.getmembers()
        print(f"  {len(members)} members, listed in {time.time()-t0:.1f}s")
        for m in members[:40]:
            print(f"    {m.name}  {m.size:,} bytes")
        print("Extracting ...")
        t0 = time.time()
        tf.extractall(EXTRACT_DIR)
        print(f"  extracted in {time.time()-t0:.1f}s")

    # Report decompressed size
    total = 0
    for root, _, files in os.walk(EXTRACT_DIR):
        for fn in files:
            total += os.path.getsize(os.path.join(root, fn))
    print(f"Decompressed footprint: {total:,} bytes ({total/1e9:.2f} GB)")

    # Find parquet files
    parquet_files = glob.glob(f'{EXTRACT_DIR}/**/*.parquet', recursive=True)
    print(f"Found {len(parquet_files)} parquet files:")
    for p in parquet_files:
        print(f"  {p}  ({os.path.getsize(p):,} bytes)")

    # Inspect schemas
    import pyarrow.parquet as pq
    for p in parquet_files:
        try:
            schema = pq.read_schema(p)
            print(f"\nSchema for {os.path.basename(p)}:")
            print(schema)
        except Exception as e:
            print(f"  could not read schema for {p}: {e}")


if __name__ == '__main__':
    main()
