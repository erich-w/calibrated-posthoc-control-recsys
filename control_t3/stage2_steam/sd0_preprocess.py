"""CONTROL-T3 Stage 2 SD0 — acquire + preprocess Steam (Kang & McAuley / wckang SASRec lineage).

Reads data/steam_raw/steam_reviews.json.gz (7,793,069 review records, Python-dict-per-line).
Protocol identical to §3.1/§3.2 (and the Amazon build): dedup (user,item) keeping earliest,
iterative 5-core, per-user chronological order, leave-last-out split, MAX_LEN=50 left-padded,
augmented (prefix->next-item) train examples. Output format mirrors the Amazon processed splits
exactly ({'item_seq': int64[50], 'target': int64[1]}) so the existing harness/trainer reuse.

User key = 'username'; item key = 'product_id' (Steam app_id); timestamp = 'date' (day-resolution
-> ties broken by original line order; day-resolution is a known property of this dataset, stated).

SD0 stop-on-fail: <5,000 test users OR (checked in the inventory step) <60% items with a usable
attribute. Records source URL, download date, SHA-256. Writes data/steam_processed/* and
control_t3/outputs/sd0_preprocess_results.json.

Run:  python control_t3/stage2_steam/sd0_preprocess.py
"""
import os
import re
import ast
import gzip
import json
import time
import pickle

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(REPO, "data", "steam_raw", "steam_reviews.json.gz")
OUTDATA = os.path.join(REPO, "data", "steam_processed")
OUT_JSON = os.path.join(REPO, "control_t3", "outputs", "sd0_preprocess_results.json")
MAX_LEN = 50
CORE = 5
SEQ_CAP = 200  # cap very long users before augmentation (Steam avg length ~11; bounds compute)

SRC_URL = "https://cseweb.ucsd.edu/~wckang/steam_reviews.json.gz"
DL_DATE = "2026-07-20"
SHA256 = "40c6343deedf488689987749c5f8435233da48c163fbaa2a7766c215d584bc61"

RX_PID = re.compile(r"'product_id':\s*u?'(\d+)'")
RX_DATE = re.compile(r"'date':\s*u?'(\d{4}-\d{2}-\d{2})'")
RX_USER = re.compile(r"'username':\s*u?'(.*?)',\s*u?'(?:hours|products|page_order|date|found_funny|"
                     r"compensation|text|early_access|page|product_id)'")


def parse():
    users, items, dates = [], [], []
    n, miss = 0, 0
    t0 = time.time()
    with gzip.open(RAW, "rt", encoding="utf-8") as f:
        for line in f:
            n += 1
            p = RX_PID.search(line); d = RX_DATE.search(line); u = RX_USER.search(line)
            if p and d and u:
                users.append(u.group(1)); items.append(p.group(1)); dates.append(d.group(1))
            else:
                try:
                    r = ast.literal_eval(line.strip())
                    if "username" in r and "product_id" in r and "date" in r:
                        users.append(str(r["username"])); items.append(str(r["product_id"]))
                        dates.append(str(r["date"]))
                    else:
                        miss += 1
                except Exception:
                    miss += 1
            if n % 1000000 == 0:
                print(f"  parsed {n} ({time.time()-t0:.0f}s) miss={miss}", flush=True)
    print(f"parsed {n} records, kept {len(users)}, miss {miss} ({time.time()-t0:.0f}s)", flush=True)
    return users, items, dates


def main():
    t0 = time.time()
    os.makedirs(OUTDATA, exist_ok=True)
    import pandas as pd
    users, items, dates = parse()
    df = pd.DataFrame({"u": users, "i": items, "d": dates})
    df["idx"] = np.arange(len(df), dtype=np.int64)
    # dedup (user,item) keeping earliest (date, then line order)
    df = df.sort_values(["d", "idx"]).drop_duplicates(["u", "i"], keep="first")
    print(f"after dedup: {len(df)} interactions ({time.time()-t0:.0f}s)", flush=True)

    # iterative 5-core
    it = 0
    while True:
        it += 1
        uc = df["u"].value_counts(); ic = df["i"].value_counts()
        keep_u = set(uc[uc >= CORE].index); keep_i = set(ic[ic >= CORE].index)
        before = len(df)
        df = df[df["u"].isin(keep_u) & df["i"].isin(keep_i)]
        print(f"  5-core it{it}: {before}->{len(df)} users={df['u'].nunique()} items={df['i'].nunique()}", flush=True)
        if len(df) == before:
            break

    # remap items 1..n_items, users
    item_list = sorted(df["i"].unique())
    item2id = {a: k + 1 for k, a in enumerate(item_list)}   # 0 = pad
    n_items = len(item_list)
    df["iid"] = df["i"].map(item2id)

    # per-user ordered sequences
    df = df.sort_values(["u", "d", "idx"])
    seqs = df.groupby("u", sort=False)["iid"].apply(list)
    seqs = [s[-SEQ_CAP:] for s in seqs if len(s) >= 3]
    n_users = len(seqs)

    # repeat fraction (structural check): fraction of test targets already in that user's history
    repeats = sum(1 for s in seqs if s[-1] in set(s[:-1]))
    repeat_frac = repeats / n_users
    hist_lens = np.array([len(s) - 1 for s in seqs])

    def pad(seq):
        a = np.zeros(MAX_LEN, dtype=np.int64)
        seq = seq[-MAX_LEN:]
        a[-len(seq):] = seq
        return a

    train, val, test = [], [], []
    for s in seqs:
        s = list(s)
        test.append({"item_seq": pad(s[:-1]), "target": np.array([s[-1]], dtype=np.int64)})
        val.append({"item_seq": pad(s[:-2]), "target": np.array([s[-2]], dtype=np.int64)})
        tr = s[:-2]
        for k in range(1, len(tr)):
            train.append({"item_seq": pad(tr[:k]), "target": np.array([tr[k]], dtype=np.int64)})

    meta = {"n_items": n_items, "item2id": item2id, "max_len": MAX_LEN, "n_users": n_users,
            "dataset": "steam_wckang", "source": f"{SRC_URL} (sha256 {SHA256}, dl {DL_DATE}); "
            "5-core + leave-last-out (control_t3/stage2_steam/sd0_preprocess.py)"}
    for name, d in [("train", train), ("val", val), ("test", test)]:
        pickle.dump(d, open(os.path.join(OUTDATA, f"{name}.pkl"), "wb"))
    pickle.dump(meta, open(os.path.join(OUTDATA, "meta.pkl"), "wb"))

    stats = {
        "gate": "SD0_preprocess", "dataset": "steam_wckang",
        "acquisition": {"source_url": SRC_URL, "download_date": DL_DATE, "sha256": SHA256,
                        "n_raw_records": 7793069},
        "n_users": n_users, "n_items": n_items, "n_interactions_5core": int(len(df)),
        "n_train_examples": len(train), "n_val": len(val), "n_test": len(test),
        "median_history_len": int(np.median(hist_lens)),
        "mean_history_len": float(hist_lens.mean()),
        "repeat_target_fraction": repeat_frac,
        "repeat_structural_note": ("Steam reviews are one-per-(user,game); (user,item) deduped, so "
                                   "repeats are structurally ~0 by construction — like Amazon, this "
                                   "bounds the replay confound on this dataset."),
        "max_len": MAX_LEN, "core": CORE,
        "sd0_pass_test_users_ge_5000": n_users >= 5000,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    json.dump(stats, open(OUT_JSON, "w"), indent=2)
    print("\n" + json.dumps({k: v for k, v in stats.items() if k != "acquisition"}, indent=2))
    print(f"\nSD0 test users {n_users} >= 5000: {n_users >= 5000}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
