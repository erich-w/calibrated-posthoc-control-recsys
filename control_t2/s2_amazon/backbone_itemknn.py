"""CONTROL-T2 S2 — item-kNN backbone candidate on Amazon Beauty (HR@10, full test).

The third pre-registered backbone candidate (handoff §S2: "item-kNN, train once, cheap").
Measured on the SAME protocol as the popularity (0.8839%) and 4x-budget SASRec (0.1569%)
HR@10 numbers so the three are directly comparable for the backbone selection:
  - full-catalog ranking over all 207,649 items,
  - leave-last-out test target (the last item),
  - worst-case tie-breaking (target credited only if worst-case rank <= 10).

Protocol note (2026-07-19 pre-freeze audit): one asymmetry vs the popularity/SASRec comparator
numbers — this eval EXCLUDES already-seen items from the candidates ranked above the target
(standard next-item kNN); the historical popularity (0.8839%) and SASRec evals did not.
Verified immaterial to the selection: popularity re-scored WITH seen-exclusion = 0.8848%
(audit_popularity_seen_exclusion.py), so item-kNN (1.3966%) wins either way.

Method (collaborative, behavioral co-occurrence — NOT content; content-kNN already lost to
popularity in P0X, claim #11):
  - Training co-occurrence from each user's TRAINING history = the non-zero items of that
    user's val.pkl item_seq (val target is second-to-last -> val item_seq is the training
    portion, truncated to the last MAX_LEN=50 training items by preprocess.py's window;
    leakage-safe either way — the test target never enters the similarity).
  - Binary user-item matrix X (n_users x n_items); item-item co-occurrence C = X^T X.
  - Cosine item-item similarity S = D^{-1/2} C D^{-1/2}, diagonal zeroed (D = item freq).
  - Score a test user by summing S over the user's observed history (test item_seq non-zero
    items, which legitimately includes the val item); exclude already-seen items from the
    ranking (standard next-item kNN); top-10 by score with worst-case ties.

Resource safety (§0): pure-CPU scipy sparse. Static projection printed before the heavy
step; batched scoring with a periodic watchdog line. Idempotent: overwrites its JSON.
Run from repo root:
    python control_t2/s2_amazon/backbone_itemknn.py
"""
import os
import sys
import json
import time
import pickle
import numpy as np
import scipy.sparse as sp

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(REPO, "data/amazon2023_processed/beauty_personal_care")
OUT = os.path.join(REPO, "control_t2/outputs/s2_backbone_itemknn_results.json")
LOG = os.path.join(REPO, "control_t2/outputs/logs/s2_itemknn_watchdog.jsonl")
N_ITEMS = 207649  # incl. id 0 = pad; real items 1..207648? verify below
BATCH = 4000
RSS_CAP_GIB = 40.0


def rss_gib():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    except Exception:
        return -1.0


def seqs_from(pkl):
    """Return list of np.int arrays of non-zero (non-pad) items per example."""
    data = pickle.load(open(pkl, "rb"))
    out = []
    for ex in data:
        s = ex["item_seq"]
        out.append(s[s > 0].astype(np.int64))
    targets = np.array([int(ex["target"]) for ex in data], dtype=np.int64)
    return out, targets


def main():
    t0 = time.time()
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    meta = pickle.load(open(os.path.join(DATA, "meta.pkl"), "rb"))
    n_items = int(meta["n_items"]) + 1  # +1 so index range covers ids up to n_items (0=pad)
    print(f"[preflight] n_items(+pad)={n_items}  building training co-occurrence from val histories")

    # --- build X (users x items) from val histories (= training portion) ---
    train_seqs, _ = seqs_from(os.path.join(DATA, "val.pkl"))
    n_users = len(train_seqs)
    nnz = sum(len(s) for s in train_seqs)
    print(f"[preflight] n_users={n_users}  training interactions (X nnz)={nnz} "
          f"(~{nnz*12/1e6:.0f} MB COO); C=X^T X projected nnz ~ sum(seqlen^2)="
          f"{sum(len(s)**2 for s in train_seqs)/1e6:.0f}M")
    rows = np.empty(nnz, dtype=np.int64); cols = np.empty(nnz, dtype=np.int64)
    p = 0
    for u, s in enumerate(train_seqs):
        k = len(s)
        rows[p:p+k] = u; cols[p:p+k] = s; p += k
    X = sp.csr_matrix((np.ones(nnz, dtype=np.float32), (rows, cols)),
                      shape=(n_users, n_items))
    X.data[:] = 1.0  # binary (dedupe multiplicity via sum then clip)
    X.sum_duplicates(); X.data[:] = 1.0
    del rows, cols
    print(f"[watchdog] X built, rss={rss_gib():.1f} GiB, t={time.time()-t0:.0f}s")

    # --- co-occurrence + cosine ---
    C = (X.T @ X).tocsr().astype(np.float32)   # item x item counts
    freq = C.diagonal().copy()                 # item frequency = C[i,i]
    C.setdiag(0); C.eliminate_zeros()
    inv_sqrt = np.zeros(n_items, dtype=np.float32)
    nz = freq > 0
    inv_sqrt[nz] = 1.0 / np.sqrt(freq[nz])
    D = sp.diags(inv_sqrt)
    S = (D @ C @ D).tocsr()                     # cosine item-item, diagonal already 0
    del C
    if rss_gib() > RSS_CAP_GIB * 1024:
        print("[ABORT] RSS cap exceeded after S build"); sys.exit(1)
    print(f"[watchdog] S (cosine) built, nnz={S.nnz/1e6:.0f}M, rss={rss_gib():.1f} GiB, "
          f"t={time.time()-t0:.0f}s")

    # --- score test users ---
    test_seqs, targets = seqs_from(os.path.join(DATA, "test.pkl"))
    n_test = len(test_seqs)
    hits = 0
    reachable = 0  # target has nonzero score (co-occurs with some history item)
    for b0 in range(0, n_test, BATCH):
        b1 = min(n_test, b0 + BATCH)
        # history matrix for the batch
        r, c = [], []
        for i in range(b0, b1):
            s = test_seqs[i]
            r.extend([i - b0] * len(s)); c.extend(s.tolist())
        Hb = sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)),
                           shape=(b1 - b0, n_items))
        scores = (Hb @ S).tocsr()  # (batch x items) sparse candidate scores
        for i in range(b1 - b0):
            gi = b0 + i
            tgt = targets[gi]
            hist = set(test_seqs[gi].tolist())
            row = scores.getrow(i)
            idx, val = row.indices, row.data
            # target score
            tmask = idx == tgt
            tscore = val[tmask][0] if tmask.any() else 0.0
            if tscore <= 0:
                continue  # target unreachable -> miss (worst-case rank huge)
            reachable += 1
            # worst-case rank = # candidates (excluding own history, excluding target) with score >= tscore, +1
            ge = (val >= tscore)
            # remove history items and the target itself from the >= set
            keep = ge & (~np.isin(idx, list(hist))) & (idx != tgt)
            n_ge = int(keep.sum())
            if n_ge + 1 <= 10:  # worst-case rank of target <= 10
                hits += 1
        if (b0 // BATCH) % 20 == 0:
            hr = 100.0 * hits / max(1, b1)
            wl = {"processed": b1, "hits": hits, "running_hr10_pct": round(hr, 4),
                  "rss_gib": round(rss_gib(), 2), "t_sec": round(time.time() - t0, 1)}
            with open(LOG, "a") as f:
                f.write(json.dumps(wl) + "\n")
            print(f"[watchdog] {b1}/{n_test}  HR@10={hr:.4f}%  rss={rss_gib():.1f}  "
                  f"t={time.time()-t0:.0f}s")

    hr10 = 100.0 * hits / n_test
    out = {
        "backbone": "item_knn_cosine_cooccurrence",
        "protocol": "full-catalog rank, leave-last-out, worst-case ties, seen-items excluded",
        "n_test": n_test,
        "hits_at_10": hits,
        "HR@10_pct": round(hr10, 4),
        "reachable_targets_pct": round(100.0 * reachable / n_test, 4),
        "popularity_HR@10_pct": 0.8839,
        "sasrec_4xbudget_HR@10_pct": 0.1569,
        "beats_popularity": hr10 > 0.8839,
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_rss_gib": round(rss_gib(), 3),
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print("\n" + json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
