"""
Probe 0 candidate: Amazon Reviews 2023 (McAuley Lab; HuggingFace
`McAuley-Lab/Amazon-Reviews-2023`).

Loading-path note (per handoff): `datasets.load_dataset(..., trust_remote_code=True)`
was NOT attempted -- the dataset repo already ships pre-extracted, no-text
interaction CSVs at `benchmark/0core/timestamp/<Category>.{train,valid,test}.csv`
(columns: user_id, parent_asin, rating, timestamp), which is exactly the raw
(user,item,ts) event stream we need and is orders of magnitude smaller than the
full review-text JSONL (e.g. Beauty_and_Personal_Care.jsonl is 11.0 GB with
text vs. ~1.27 GB combined for the three "0core/timestamp" csvs with no text).
These were fetched directly via HF's resolve/main URLs (fast CDN). The
"0core" split is the McAuley-lab benchmark repo's OWN train/valid/test
partition of the RAW (unfiltered) interaction stream -- concatenating the
three files per category recovers each user's full chronological interaction
history, which we then re-process ourselves (our own 5-core + leave-last-out)
so the repeat-fraction definition is identical across all Probe 0 candidates.

Categories checked: All_Beauty (smallest), Beauty_and_Personal_Care, Sports_and_Outdoors.
"""
import os
import sys
import time
import json
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, 'probes', 'p0_datasets'))
from common import five_core, leave_last_out_stats, leakage_audit

RAW_DIR = os.path.join(REPO_ROOT, 'data', 'amazon2023_raw')

CATEGORIES = {
    'All_Beauty': f'{RAW_DIR}/all_beauty/All_Beauty',
    'Beauty_and_Personal_Care': f'{RAW_DIR}/beauty_personal_care/Beauty_and_Personal_Care',
    'Sports_and_Outdoors': f'{RAW_DIR}/sports_outdoors/Sports_and_Outdoors',
}

results = {}

for cat, prefix in CATEGORIES.items():
    print(f"\n{'='*70}\n{cat}\n{'='*70}")
    t0 = time.time()
    parts = []
    for split in ('train', 'valid', 'test'):
        p = pd.read_csv(f'{prefix}.{split}.csv', dtype={'user_id': str, 'parent_asin': str})
        parts.append(p)
    df = pd.concat(parts, ignore_index=True)
    del parts
    print(f"  loaded {len(df):,} raw rows in {time.time()-t0:.1f}s "
          f"({df['user_id'].nunique():,} users, {df['parent_asin'].nunique():,} items)")

    # some users/items may appear across split files with exact duplicate rows
    # (rating actions can legitimately repeat an item -- keep as-is, that's a
    # real repeat-consumption signal, not a data bug). Do drop exact duplicate
    # (user,item,timestamp) rows -- those WOULD indicate the same event
    # counted twice across the mcauley-lab train/valid/test partition files.
    before = len(df)
    df = df.drop_duplicates(subset=['user_id', 'parent_asin', 'timestamp'])
    print(f"  dropped {before-len(df):,} exact (user,item,timestamp) duplicate rows "
          f"(cross-split-file join artifact check)")

    df = df.rename(columns={'user_id': 'user', 'parent_asin': 'item', 'timestamp': 'ts'})

    print("  Applying iterative 5-core (users+items, threshold=5) ...")
    t1 = time.time()
    df5 = five_core(df, user_col='user', item_col='item', min_count=5)
    print(f"  5-core done in {time.time()-t1:.1f}s")

    print("  Computing leave-last-out stats + repeat fraction ...")
    stats = leave_last_out_stats(df5, user_col='user', item_col='item', ts_col='ts')

    print("  Leakage audit ...")
    audit = leakage_audit(df5, user_col='user', item_col='item', ts_col='ts')

    results[cat] = {'dataset': f'amazon2023_{cat}', **stats, **audit,
                     'raw_rows': int(before), 'raw_users': int(df['user'].nunique()),
                     'raw_items': int(df['item'].nunique())}

with open(os.path.join(REPO_ROOT, 'data', 'amazon2023_stats.json'), 'w') as f:
    json.dump(results, f, indent=2, default=str)
print("\n\nSaved -> data/amazon2023_stats.json")
print(json.dumps(results, indent=2, default=str))
