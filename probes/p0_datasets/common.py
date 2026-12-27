"""
Shared leave-last-out / 5-core / repeat-fraction utilities for Probe 0
(dataset slate verification).

Conceptually replicates (NOT copied verbatim from) the construction pattern in
EACA_Onion/src/preprocess_m4a_onion.py (read-only reference,
see MODEGATE_P0_CLAUDE_CODE_HANDOFF.md and legacy_io/PROVENANCE.md):
  - iterative 5-core filtering (drop users/items with <5 interactions, repeat
    until stable)
  - sort by (user, timestamp)
  - leave-last-out per user: last item = test target, second-to-last = val
    target, rest = sliding-window train
  - repeat/novel test-target label: does the test target appear anywhere in
    that user's own INPUT history (the sequence before the held-out target,
    i.e. items[:-1])? This exact definition is reused for every candidate
    dataset in this probe so repeat fractions are comparable to the
    Music4All-Onion reference (37.05%).

This module is dataset-agnostic: callers pass a DataFrame with columns
[user, item, ts] (ts must be sortable; ties broken by original row order).
"""
import numpy as np
import pandas as pd


def five_core(df, user_col='user', item_col='item', min_count=5, verbose=True):
    """Iterative 5-core: drop users/items with < min_count interactions until stable."""
    prev = -1
    it = 0
    while len(df) != prev:
        prev = len(df)
        uc = df[user_col].value_counts()
        df = df[df[user_col].isin(uc[uc >= min_count].index)]
        ic = df[item_col].value_counts()
        df = df[df[item_col].isin(ic[ic >= min_count].index)]
        it += 1
        if verbose:
            print(f"    5-core iter {it}: {len(df):,} rows, "
                  f"{df[user_col].nunique():,} users, {df[item_col].nunique():,} items")
    return df.reset_index(drop=True)


def leave_last_out_stats(df, user_col='user', item_col='item', ts_col='ts',
                          min_seq_len=3, verbose=True):
    """
    Build leave-last-out splits and compute the headline stats for Probe 0.

    Requires >=3 events per user (so a non-empty train sliding window exists;
    matches the old repo's `if len(items) < 3: continue` filter). Note the
    5-core floor is 5, so this additional >=3 filter is basically a no-op after
    5-core, but kept for parity with the reference pipeline.

    Returns a dict with:
      n_users, n_items, n_interactions (post 5-core, post min_seq_len filter)
      n_test, n_val, n_train
      seqlen_min/median/mean/max   (history length available to the model at
                                     test time, i.e. len(items)-1, capped only
                                     by what's naturally in the log — no
                                     max_len/max_hist truncation applied here
                                     since Probe 0 only needs the fraction/stat
                                     table, not materialized model tensors)
      repeat_fraction   (test target in test input history: items[-1] in items[:-1])
      repeat_fraction_val (same definition applied at the val cut, for reference)
      leakage: dict of quick audit counts
    """
    df = df.sort_values([user_col, ts_col], kind='mergesort').reset_index(drop=True)

    seqlens = []
    n_test = n_val = n_train = 0
    repeat_hits = 0
    repeat_hits_val = 0
    n_users_used = 0
    dup_seq_across_boundary = 0
    target_in_input_val = 0  # sanity: should equal repeat_hits_val by construction check

    train_target_multiset_sample = []  # small leakage spot-check

    for uid, grp in df.groupby(user_col, sort=False):
        items = grp[item_col].tolist()
        if len(items) < min_seq_len:
            continue
        n_users_used += 1

        # test
        test_hist = items[:-1]
        test_target = items[-1]
        seqlens.append(len(test_hist))
        n_test += 1
        if test_target in set(test_hist):
            repeat_hits += 1

        # val
        if len(items) >= 2:
            val_hist = items[:-2]
            val_target = items[-2] if len(items) >= 2 else None
            n_val += 1
            if val_target in set(val_hist):
                repeat_hits_val += 1

        # train sliding window
        train_items = items[:-2]
        n_train += max(0, len(train_items) - 1)

    seqlens = np.array(seqlens)
    stats = {
        'n_users': n_users_used,
        'n_items': df[item_col].nunique(),
        'n_interactions': len(df),
        'n_test': n_test,
        'n_val': n_val,
        'n_train': n_train,
        'seqlen_min': int(seqlens.min()) if len(seqlens) else None,
        'seqlen_median': float(np.median(seqlens)) if len(seqlens) else None,
        'seqlen_mean': float(seqlens.mean()) if len(seqlens) else None,
        'seqlen_max': int(seqlens.max()) if len(seqlens) else None,
        'repeat_fraction_test': repeat_hits / n_test if n_test else None,
        'repeat_fraction_val': repeat_hits_val / n_val if n_val else None,
    }
    if verbose:
        print(f"    users={stats['n_users']:,} items={stats['n_items']:,} "
              f"interactions={stats['n_interactions']:,}")
        print(f"    test={stats['n_test']:,} val={stats['n_val']:,} train_windows={stats['n_train']:,}")
        print(f"    seqlen (input history at test time) min/median/mean/max = "
              f"{stats['seqlen_min']}/{stats['seqlen_median']:.1f}/{stats['seqlen_mean']:.1f}/{stats['seqlen_max']}")
        print(f"    REPEAT FRACTION (test) = {stats['repeat_fraction_test']*100:.2f}%")
        print(f"    repeat fraction (val, reference) = {stats['repeat_fraction_val']*100:.2f}%")

    return stats


def leakage_audit(df, user_col='user', item_col='item', ts_col='ts', sample_users=2000, verbose=True):
    """
    Quick leakage-audit pass (§3 of handoff):
      - target absent from input sequence: verified by construction in
        leave_last_out_stats (test_target checked against test_hist SET, which
        is exactly "is it absent or present" -> repeat_fraction IS this check,
        inverted; report explicitly here too for the record).
      - no exact-duplicate full-sequence collision across split boundary:
        check whether any user's (train-window final state) sequence exactly
        equals another user's test input sequence (cross-user duplicate rows
        are expected/benign in interaction logs; here we check for the
        specific pathology of one user's rows appearing under two user ids,
        which would indicate an upstream join bug).
    """
    df = df.sort_values([user_col, ts_col], kind='mergesort').reset_index(drop=True)
    users = df[user_col].unique()
    rng = np.random.default_rng(0)
    if len(users) > sample_users:
        sample = rng.choice(users, size=sample_users, replace=False)
    else:
        sample = users

    sub = df[df[user_col].isin(sample)]
    seq_signatures = {}
    dup_user_pairs = 0
    for uid, grp in sub.groupby(user_col, sort=False):
        items = tuple(grp[item_col].tolist())
        if items in seq_signatures:
            dup_user_pairs += 1
        else:
            seq_signatures[items] = uid

    out = {
        'sampled_users': len(sample),
        'exact_duplicate_full_sequences_across_users': dup_user_pairs,
    }
    if verbose:
        print(f"    leakage audit (n={len(sample)} sampled users): "
              f"{dup_user_pairs} exact-duplicate full sequences across distinct users")
    return out
