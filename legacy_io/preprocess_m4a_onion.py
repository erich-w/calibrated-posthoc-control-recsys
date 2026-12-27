"""
Preprocessing script for Music4All-Onion dataset.

ORIGIN: src/preprocess_m4a_onion.py of the preliminary EACA_Onion project, copied unchanged
apart from this note. It produces the splits that legacy_io/loaders.py reads.

Download from: https://doi.org/10.5281/zenodo.6609036
Place the extracted directory at datasets/data/M4AOnion_raw/ (or pass --data_dir).

Required files (download from Zenodo, decompress .bz2 before running):
    <data_dir>/userid_trackid_timestamp.tsv      — from userid_trackid_timestamp.tsv.bz2
    <data_dir>/id_lyrics_sentiment_functionals.tsv — from id_lyrics_sentiment_functionals.tsv.bz2
        (per-track valence/arousal/dominance from ANEW lexicon)

Output layout (datasets/data/M4AOnion/):
    train.pkl, val.pkl, test.pkl  — list of {audio_seq, context_emotion, target}
    meta.pkl                       — {n_items, item2id, ctx_mean, ctx_std, lam}

Each example:
    audio_seq:       [max_len] int64  — 1-indexed item IDs, left-padded with 0
    context_emotion: [2]       float32 — z-scored recency-weighted mean [valence, arousal]
                                         computed from input history ONLY (target excluded)
    target:          [1]       int64  — 1-indexed target item ID

Construction follows §1-§2 of M4A-Onion_audit_and_experiment_spec.md:
    - 5-core filtering (iterate until stable; threshold=5)
    - Leave-last-out per user (last = test, second-to-last = val, rest = train sliding window)
    - Context-emotion = recency-weighted mean V/A (λ tunable; default 0.1)
    - max_len = 50
    - Z-score normalization of context_emotion from training set statistics

Usage:
    python src/preprocess_m4a_onion.py --data_dir datasets/data/M4AOnion_raw/
    python src/preprocess_m4a_onion.py --data_dir /path/to/data --lam 0.05

NOTE: If the script raises ValueError about missing valence/arousal columns, run with
    python -c "import pandas as pd; print(pd.read_csv('id_lyrics_sentiment_functionals.tsv', sep='\t', nrows=1).columns.tolist())"
    to inspect headers and update VALENCE_COL / AROUSAL_COL accordingly.
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


# ----------------------------------------------------------------
# Schema constants — update these to match the actual file headers
# ----------------------------------------------------------------
EVENTS_FILE   = 'userid_trackid_timestamp.tsv'       # from userid_trackid_timestamp.tsv.bz2
FEATURES_FILE = 'id_lyrics_sentiment_functionals.tsv' # from id_lyrics_sentiment_functionals.tsv.bz2

# Columns in userid_trackid_timestamp.tsv
USER_COL      = 'user_id'
ITEM_COL      = 'track_id'
TS_COL        = 'timestamp'

# Columns in id_lyrics_sentiment_functionals.tsv
TRACK_ID_COL  = 'id'        # track identifier; must match values in ITEM_COL
VALENCE_COL   = 'V_mean'   # mean valence across lyrics words (ANEW lexicon)
AROUSAL_COL   = 'A_mean'   # mean arousal across lyrics words (ANEW lexicon)
# ----------------------------------------------------------------


def five_core(df, user_col=USER_COL, item_col=ITEM_COL, min_count=5):
    """Iterative 5-core: drop users/items with < min_count interactions until stable."""
    prev = -1
    while len(df) != prev:
        prev = len(df)
        uc = df[user_col].value_counts()
        df = df[df[user_col].isin(uc[uc >= min_count].index)]
        ic = df[item_col].value_counts()
        df = df[df[item_col].isin(ic[ic >= min_count].index)]
    return df.reset_index(drop=True)


def recency_weighted_mean(va_list, lam):
    """Recency-weighted mean V/A; w_j ∝ exp(-λ*(n-1-j)), j=0 is oldest."""
    n = len(va_list)
    if n == 0:
        return np.zeros(2, dtype=np.float32)
    weights = np.exp(-lam * np.arange(n - 1, -1, -1, dtype=np.float64))
    weights = (weights / weights.sum()).astype(np.float32)
    va_arr = np.array(va_list, dtype=np.float32)   # [n, 2]
    return (weights[:, None] * va_arr).sum(axis=0)


def build_user_sequences(events_df, va_map, item2id, max_len, lam, max_hist=200):
    """
    Produce train/val/test splits using leave-last-out per user.

    events_df must be sorted by (user_id, timestamp).
    va_map: str(track_id) → [v, a]  (0.0 for missing tracks)
    item2id: str(track_id) → 0-indexed integer
    max_hist: keep only each user's most recent `max_hist` events before building
        sliding-window train sequences. Heavy users (10K+ plays) would otherwise emit
        ~one materialized dict per position and blow up the train set to >100 GB.
        Truncating to the most recent events preserves recency and keeps the true
        last interaction as the test target.

    Returns (train_seqs, val_seqs, test_seqs) where each seq is:
        {'audio_seq': np.array([...], int64, len<=max_len),
         'context_emotion': np.array([v,a], float32),
         'target': int}
    """
    train_seqs, val_seqs, test_seqs = [], [], []

    for uid, grp in events_df.groupby(USER_COL, sort=False):
        items = grp[ITEM_COL].tolist()
        if max_hist > 0:
            items = items[-max_hist:]
        if len(items) < 3:
            continue

        def make_seq(hist_items, tgt_item):
            hist = hist_items[-max_len:]
            va_hist = [va_map.get(str(t), [0.0, 0.0]) for t in hist]
            ctx = recency_weighted_mean(va_hist, lam)
            return {
                'audio_seq': np.array([item2id[str(t)] + 1 for t in hist], dtype=np.int64),
                'context_emotion': ctx,
                'target': item2id[str(tgt_item)] + 1,
            }

        # Test: history = all but last; target = last
        test_seqs.append(make_seq(items[:-1], items[-1]))

        # Val: history = all but last two; target = second-to-last
        if len(items) >= 2:
            val_seqs.append(make_seq(items[:-2], items[-2]))

        # Train: sliding window over items[:-2]
        train_items = items[:-2]
        for i in range(1, len(train_items)):
            train_seqs.append(make_seq(train_items[:i], train_items[i]))

    return train_seqs, val_seqs, test_seqs


def pad_sequences(seqs, max_len):
    """Left-pad audio_seq to max_len with zeros (0 = pad token)."""
    out = []
    for s in seqs:
        arr = s['audio_seq']
        padded = np.zeros(max_len, dtype=np.int64)
        padded[-len(arr):] = arr
        out.append({
            'audio_seq':       padded,
            'context_emotion': s['context_emotion'],
            'target':          np.array([s['target']], dtype=np.int64),
        })
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True,
                        help='Directory containing M4A-Onion raw files')
    parser.add_argument('--out_dir',  default='datasets/data/M4AOnion')
    parser.add_argument('--max_len',  type=int,   default=50)
    parser.add_argument('--lam',      type=float, default=0.1,
                        help='Recency decay rate λ for context-emotion weighting')
    parser.add_argument('--max_users', type=int, default=15000,
                        help='Max users to keep (by interaction count); 0 = all. '
                             'Full 119K users needs ~40 GB RAM; 15K needs ~5 GB.')
    parser.add_argument('--max_hist', type=int, default=200,
                        help='Keep only each user\'s most recent N events before building '
                             'sliding-window train sequences; 0 = all. Bounds the train-set '
                             'explosion from heavy users (10K+ plays each). 200 → ~3M train seqs.')
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir  = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------------
    # 1. Load listening events (two-pass chunked to avoid OOM)
    #    Pass 1: count interactions per user, pick top-N
    #    Pass 2: load only selected users' events
    # ----------------------------------------------------------------
    events_path = data_dir / EVENTS_FILE
    if not events_path.exists():
        events_path = data_dir / EVENTS_FILE.replace('.tsv', '.csv')
    sep = '\t' if str(events_path).endswith('.tsv') else ','
    CHUNK = 5_000_000

    print(f"Loading listening events from {events_path} ...")
    print(f"  Pass 1/2: counting interactions per user (chunks of {CHUNK:,}) ...")
    user_counts: dict = {}
    total_raw = 0
    for chunk in pd.read_csv(events_path, sep=sep, chunksize=CHUNK,
                              usecols=[USER_COL, ITEM_COL],
                              dtype={USER_COL: str, ITEM_COL: str}):
        total_raw += len(chunk)
        for uid, cnt in chunk[USER_COL].value_counts().items():
            user_counts[uid] = user_counts.get(uid, 0) + cnt
        print(f"    {total_raw:,} rows scanned ...", end='\r')

    print(f"  Raw: {total_raw:,} events | {len(user_counts):,} users")

    if args.max_users > 0 and len(user_counts) > args.max_users:
        top_users = set(
            sorted(user_counts, key=user_counts.__getitem__, reverse=True)[:args.max_users]
        )
        print(f"  Keeping top {args.max_users:,} users by interaction count "
              f"(min interactions: {user_counts[min(top_users, key=user_counts.__getitem__)]:,})")
    else:
        top_users = set(user_counts.keys())
        print(f"  Keeping all {len(top_users):,} users")

    print(f"  Pass 2/2: loading selected users' events ...")
    chunks = []
    for chunk in pd.read_csv(events_path, sep=sep, chunksize=CHUNK,
                              dtype={USER_COL: str, ITEM_COL: str}):
        chunks.append(chunk[chunk[USER_COL].isin(top_users)])
    events = pd.concat(chunks, ignore_index=True)
    del chunks
    print(f"  Loaded: {len(events):,} events | "
          f"{events[USER_COL].nunique():,} users | "
          f"{events[ITEM_COL].nunique():,} tracks")

    # ----------------------------------------------------------------
    # 2. Load track V/A features
    # ----------------------------------------------------------------
    feat_path = data_dir / FEATURES_FILE
    print(f"Loading track features from {feat_path} ...")
    sep_f = '\t' if str(feat_path).endswith('.tsv') else ','
    feat_df = pd.read_csv(feat_path, sep=sep_f)
    print(f"  Columns (first 15): {list(feat_df.columns)[:15]}")

    if VALENCE_COL not in feat_df.columns or AROUSAL_COL not in feat_df.columns:
        avail = [c for c in feat_df.columns
                 if any(k in c.lower() for k in ('val', 'arous', 'mood', 'emo'))]
        raise ValueError(
            f"Cannot find '{VALENCE_COL}' and/or '{AROUSAL_COL}' in features file.\n"
            f"Candidate columns: {avail}\n"
            f"Update VALENCE_COL / AROUSAL_COL at the top of this script."
        )

    feat_df[TRACK_ID_COL] = feat_df[TRACK_ID_COL].astype(str)
    valid = feat_df[[TRACK_ID_COL, VALENCE_COL, AROUSAL_COL]].dropna()
    va_map = {
        row[TRACK_ID_COL]: [float(row[VALENCE_COL]), float(row[AROUSAL_COL])]
        for _, row in valid.iterrows()
    }
    print(f"  V/A map: {len(va_map):,} tracks with emotion features")

    # ----------------------------------------------------------------
    # 3. 5-core filtering
    # ----------------------------------------------------------------
    print("Applying 5-core filtering ...")
    events = five_core(events)
    print(f"  After 5-core: {len(events):,} events | "
          f"{events[USER_COL].nunique():,} users | "
          f"{events[ITEM_COL].nunique():,} tracks")

    # ----------------------------------------------------------------
    # 4. Sort by timestamp, build item vocab
    # ----------------------------------------------------------------
    print("Sorting by (user, timestamp) and building item vocab ...")
    events = events.sort_values([USER_COL, TS_COL]).reset_index(drop=True)

    unique_items = sorted(events[ITEM_COL].unique())
    item2id = {tid: i for i, tid in enumerate(unique_items)}
    n_items = len(unique_items)
    print(f"  Catalog size: {n_items:,} tracks")

    # ----------------------------------------------------------------
    # 5. Build sequences (leave-last-out)
    # ----------------------------------------------------------------
    print("Building leave-last-out sequences ...")
    train_seqs, val_seqs, test_seqs = build_user_sequences(
        events, va_map, item2id, args.max_len, args.lam, args.max_hist)
    print(f"  Raw sequences: train={len(train_seqs):,}  val={len(val_seqs):,}  test={len(test_seqs):,}")

    # Structural check: median distinct items per history
    for name, ss in [('train (sample 2000)', train_seqs[:2000]), ('test', test_seqs)]:
        distinct = [len(set(s['audio_seq'].tolist())) for s in ss]
        med = np.median(distinct)
        print(f"  {name} — median distinct items per history: {med:.1f}")
        if med < 5:
            print(f"  *** WARNING: median distinct = {med:.1f} < 5 "
                  f"(identification contamination risk — investigate) ***")

    # ----------------------------------------------------------------
    # 6. Pad sequences
    # ----------------------------------------------------------------
    train_out = pad_sequences(train_seqs, args.max_len)
    val_out   = pad_sequences(val_seqs,   args.max_len)
    test_out  = pad_sequences(test_seqs,  args.max_len)

    # ----------------------------------------------------------------
    # 7. Z-score normalize context_emotion from training set statistics
    # ----------------------------------------------------------------
    print("Z-score normalizing context_emotion ...")
    all_ctx = np.stack([s['context_emotion'] for s in train_out])
    ctx_mean = all_ctx.mean(axis=0).astype(np.float32)
    ctx_std  = (all_ctx.std(axis=0) + 1e-8).astype(np.float32)
    print(f"  V/A train mean: {ctx_mean}  std: {ctx_std}")

    for split in (train_out, val_out, test_out):
        for s in split:
            s['context_emotion'] = ((s['context_emotion'] - ctx_mean) / ctx_std)

    # ----------------------------------------------------------------
    # 8. Save
    # ----------------------------------------------------------------
    for fname, data in [('train.pkl', train_out), ('val.pkl', val_out), ('test.pkl', test_out)]:
        path = out_dir / fname
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        print(f"  Saved {len(data):,} sequences → {path}")

    meta = {
        'n_items':  n_items,
        'item2id':  item2id,
        'ctx_mean': ctx_mean,
        'ctx_std':  ctx_std,
        'lam':      args.lam,
    }
    with open(out_dir / 'meta.pkl', 'wb') as f:
        pickle.dump(meta, f)
    print(f"  Saved metadata → {out_dir / 'meta.pkl'}")
    print(f"\nDone.  Set --item_num {n_items} when launching main.py.")


if __name__ == '__main__':
    main()
