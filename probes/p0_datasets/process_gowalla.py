"""
Probe 0 candidate: Gowalla (SNAP loc-gowalla_totalCheckins.txt).
POI check-in dataset. No auth needed, flat file, no license file shipped by
SNAP (SNAP datasets are released for research use; no formal license text
found on the SNAP page as of this session -- noted, not asserted).

Columns (tab-separated, no header):
    user_id, timestamp (ISO8601 UTC), latitude, longitude, location_id

"Content" for this candidate = geo-coordinates only. The plain SNAP release
does NOT ship venue category or venue name -- confirmed by direct inspection
of the file (5 columns only, no category/text field). This is the expected
"thin content" extreme of the replay spectrum per the handoff.
"""
import os
import sys
import time
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, 'probes', 'p0_datasets'))
from common import five_core, leave_last_out_stats, leakage_audit

RAW = os.path.join(REPO_ROOT, 'data', 'gowalla_raw', 'loc-gowalla_totalCheckins.txt')

t0 = time.time()
print("Loading Gowalla raw checkins ...")
df = pd.read_csv(
    RAW, sep='\t', header=None,
    names=['user', 'ts_str', 'lat', 'lon', 'item'],
    dtype={'user': 'int64', 'item': 'int64', 'lat': 'float64', 'lon': 'float64'},
)
print(f"  raw rows={len(df):,}  users={df['user'].nunique():,}  items(locations)={df['item'].nunique():,}")
print(f"  loaded in {time.time()-t0:.1f}s")

# parse timestamps to sortable int64 (ns) -- ISO8601 'Z' UTC
df['ts'] = pd.to_datetime(df['ts_str'], utc=True).astype('int64')

# geo coverage check
geo_valid = ((df['lat'] != 0) | (df['lon'] != 0)).mean()
print(f"  rows with non-(0,0) coordinates: {geo_valid*100:.2f}%")
n_locations_with_multiple_coords = (
    df.groupby('item')[['lat', 'lon']].nunique().max(axis=1) > 1
).mean()
print(f"  fraction of location_ids with >1 distinct (lat,lon) pair recorded: "
      f"{n_locations_with_multiple_coords*100:.2f}% (GPS jitter, expected)")

print("\nApplying iterative 5-core (users+items, threshold=5) ...")
t1 = time.time()
df5 = five_core(df, user_col='user', item_col='item', min_count=5)
print(f"5-core done in {time.time()-t1:.1f}s")

print("\nComputing leave-last-out stats + repeat fraction ...")
stats = leave_last_out_stats(df5, user_col='user', item_col='item', ts_col='ts')

print("\nLeakage audit ...")
audit = leakage_audit(df5, user_col='user', item_col='item', ts_col='ts')

import json
out = {'dataset': 'gowalla', **stats, **audit, 'geo_coverage_nonzero': geo_valid}
with open(os.path.join(REPO_ROOT, 'data', 'gowalla_stats.json'), 'w') as f:
    json.dump(out, f, indent=2, default=str)
print("\nSaved stats -> data/gowalla_stats.json")
print(json.dumps(out, indent=2, default=str))
