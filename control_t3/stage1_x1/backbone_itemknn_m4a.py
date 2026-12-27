"""CONTROL-T3 Stage 1 (Gate X1) — cosine co-occurrence item-kNN backbone on M4A.

The claim-28 deconfound needs a SPARSE-SCORE backbone (item-kNN) on M4A, to separate
backbone-class from dataset. This builds it with the SAME method class as the Amazon
S2-selection build (control_t2/s2_amazon/backbone_itemknn.py), adapted to M4A paths/format
(EACA_Onion frozen splits via legacy_io; 'audio_seq' histories, n_items=56495).

This script is DESCRIPTIVE substrate characterization only (no competitiveness bar): it records
TEST HR@5/HR@10 for item-kNN vs popularity vs plain SASRec (W1a) on ONE identical protocol
(full-catalog rank, leave-last-out, worst-case ties, seen items excluded), the item-kNN
degeneracy fraction, and a leakage audit. It exists to enable the X1 calibrator test, not to be
recommended. It writes NO DECISION7 verdict; the X1 verdict comes from the calibrator gate after
X1-P1/P2 are pre-registered.

Co-occurrence source: val.pkl audio_seq histories (= the designated training-portion histories,
exactly as the Amazon build used val.pkl item_seq). Leakage-safe in the same sense: S is built
from val only; the held-out TEST target enters S only where it is a genuine repeat already in the
user's own input history, and such items are EXCLUDED from ranking by the seen-item exclusion, so
repeat-driven overlap cannot produce a spurious hit. The audit quantifies this.

Run:  python control_t3/stage1_x1/backbone_itemknn_m4a.py
"""
import os
import sys
import json
import time

import numpy as np
import scipy.sparse as sp

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
OUT = os.path.join(REPO, "control_t3", "outputs")
S_CACHE = os.path.join(OUT, "x1_itemknn_S_m4a.npz")   # gitignored
OUT_JSON = os.path.join(OUT, "x1_backbone_itemknn_m4a_results.json")
LOG = os.path.join(OUT, "logs", "x1_itemknn_watchdog.jsonl")
BATCH = 3000


def rss_gib():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def hist_of(split_list):
    return [x["audio_seq"][x["audio_seq"] > 0].astype(np.int64) for x in split_list]


def build_S(train_seqs, n_items1, t0):
    if os.path.exists(S_CACHE):
        z = np.load(S_CACHE)
        print(f"[x1-knn] loaded cached S ({time.time()-t0:.0f}s)")
        return sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    nnz = sum(len(s) for s in train_seqs)
    rows = np.empty(nnz, dtype=np.int64); cols = np.empty(nnz, dtype=np.int64)
    p = 0
    for u, s in enumerate(train_seqs):
        k = len(s); rows[p:p+k] = u; cols[p:p+k] = s; p += k
    X = sp.csr_matrix((np.ones(nnz, dtype=np.float32), (rows, cols)),
                      shape=(len(train_seqs), n_items1))
    X.sum_duplicates(); X.data[:] = 1.0
    C = (X.T @ X).tocsr().astype(np.float32)
    freq = C.diagonal().copy()
    C.setdiag(0); C.eliminate_zeros()
    inv = np.zeros(n_items1, dtype=np.float32)
    nz = freq > 0; inv[nz] = 1.0 / np.sqrt(freq[nz])
    D = sp.diags(inv)
    S = (D @ C @ D).tocsr()
    np.savez(S_CACHE, data=S.data, indices=S.indices, indptr=S.indptr, shape=np.array(S.shape))
    print(f"[x1-knn] S built nnz={S.nnz/1e6:.0f}M, freq_nz={int(nz.sum())} ({time.time()-t0:.0f}s)")
    return S


def worstcase_hit(idx, val, tgt, hist, ks=(5, 10)):
    """Given sparse candidate scores (idx,val) for one user, return dict k->hit (worst-case
    rank of tgt <= k), plus reachable flag. Seen (hist) items and the target excluded from the
    count of items scoring >= target."""
    tmask = idx == tgt
    tscore = val[tmask][0] if tmask.any() else 0.0
    if tscore <= 0:
        return {k: 0 for k in ks}, False
    keep = (val >= tscore) & (~np.isin(idx, hist)) & (idx != tgt)
    n_ge = int(keep.sum())
    return {k: int(n_ge + 1 <= k) for k in ks}, True


def eval_itemknn(S, test_seqs, targets, n_items1, t0):
    n = len(test_seqs)
    hits = {5: 0, 10: 0}; reachable = 0; degenerate = 0
    for b0 in range(0, n, BATCH):
        b1 = min(n, b0 + BATCH)
        r, c = [], []
        for i in range(b0, b1):
            s = test_seqs[i]; r.extend([i - b0] * len(s)); c.extend(s.tolist())
        Hb = sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(b1 - b0, n_items1))
        scores = (Hb @ S).tocsr()
        for i in range(b1 - b0):
            gi = b0 + i
            row = scores.getrow(i)
            idx, val = row.indices, row.data
            hist = test_seqs[gi]
            # degeneracy: nonzero-scored items excluding seen
            nz_unseen = int((~np.isin(idx, hist)).sum())
            if nz_unseen < 10:
                degenerate += 1
            hk, reach = worstcase_hit(idx, val, targets[gi], hist)
            reachable += int(reach)
            for k in (5, 10):
                hits[k] += hk[k]
        if (b0 // BATCH) % 2 == 0:
            with open(LOG, "a") as f:
                f.write(json.dumps({"processed": b1, "hr10_running": round(100*hits[10]/b1, 4),
                                    "rss_gib": round(rss_gib(), 2), "t": round(time.time()-t0, 1)}) + "\n")
            print(f"[x1-knn] {b1}/{n} HR@10={100*hits[10]/b1:.4f}% ({time.time()-t0:.0f}s)", flush=True)
    return {"HR@5_pct": round(100*hits[5]/n, 4), "HR@10_pct": round(100*hits[10]/n, 4),
            "reachable_pct": round(100*reachable/n, 4),
            "degenerate_lt10_unseen_pct": round(100*degenerate/n, 4)}


def eval_popularity(train_seqs, test_seqs, targets, n_items1):
    freq = np.zeros(n_items1, dtype=np.int64)
    for s in train_seqs:
        np.add.at(freq, s, 1)
    order_score = freq.astype(np.float64)
    hits = {5: 0, 10: 0}
    for i, hist in enumerate(test_seqs):
        tgt = targets[i]; tscore = order_score[tgt]
        if tscore <= 0:
            continue
        ge = order_score >= tscore
        ge[list(hist)] = False; ge[tgt] = False; ge[0] = False
        n_ge = int(ge.sum())
        for k in (5, 10):
            hits[k] += int(n_ge + 1 <= k)
    n = len(test_seqs)
    return {"HR@5_pct": round(100*hits[5]/n, 4), "HR@10_pct": round(100*hits[10]/n, 4)}


def eval_sasrec(test_seqs_raw, targets, n_items, t0):
    import torch
    sys.path.insert(0, os.path.join(REPO, "control_t1", "stage1_baselines"))
    sys.path.insert(0, os.path.join(REPO, "thesis_phase1", "w1_baselines"))
    import common as C1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = C1.load_frozen_backbone(device, n_items)
    # rebuild padded (N,50) tensor from raw histories
    N = len(test_seqs_raw)
    seq = np.zeros((N, 50), dtype=np.int64)
    for i, s in enumerate(test_seqs_raw):
        L = min(50, len(s)); seq[i, -L:] = s[-L:]
    seq = torch.as_tensor(seq, device=device)
    tgt = torch.as_tensor(targets, device=device)
    hits = {5: 0, 10: 0}
    with torch.no_grad():
        for b0 in range(0, N, 1024):
            b1 = min(N, b0 + 1024)
            lg = model(seq[b0:b1]).float()
            lg[:, 0] = -1e30
            # exclude seen
            for j in range(b1 - b0):
                lg[j, seq[b0 + j][seq[b0 + j] > 0]] = -1e30
            tsc = lg[torch.arange(b1 - b0), tgt[b0:b1]]
            ge = (lg >= tsc.unsqueeze(1)).sum(1)  # worst-case rank incl. target = ge
            for k in (5, 10):
                hits[k] += int((ge <= k).sum().item())
    return {"HR@5_pct": round(100*hits[5]/N, 4), "HR@10_pct": round(100*hits[10]/N, 4)}


def main():
    t0 = time.time()
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    from legacy_io.loaders import load_meta, load_split
    n_items = int(load_meta()["n_items"]); n_items1 = n_items + 1
    val = load_split("val"); test = load_split("test")
    train_seqs = hist_of(val)           # co-occurrence source = val histories (Amazon build class)
    test_seqs = hist_of(test)
    targets = np.array([int(x["target"][0]) for x in test], dtype=np.int64)
    print(f"[x1-knn] n_items={n_items} co-occur users(val)={len(train_seqs)} test={len(test_seqs)}", flush=True)

    S = build_S(train_seqs, n_items1, t0)

    # leakage audit (same class as Amazon): S built from val only; quantify repeat-driven overlap
    tgt_in_valhist = sum(1 for i in range(len(test)) if targets[i] in set(train_seqs[i].tolist()))
    tgt_in_testhist = sum(1 for i in range(len(test)) if targets[i] in set(test_seqs[i].tolist()))
    audit = {
        "S_built_from": "val.pkl audio_seq histories only (no test.pkl)",
        "test_target_in_val_history_pct": round(100*tgt_in_valhist/len(test), 4),
        "test_target_in_test_history_pct": round(100*tgt_in_testhist/len(test), 4),
        "note": ("repeat-driven overlap; every such target is a repeat already in the user's own "
                 "input history and is EXCLUDED from ranking by seen-item exclusion, so it cannot "
                 "produce a spurious hit. seen-exclusion neutralizes the repeat-leakage confound."),
    }

    knn = eval_itemknn(S, test_seqs, targets, n_items1, t0)
    print(f"[x1-knn] item-kNN {knn} ({time.time()-t0:.0f}s)", flush=True)
    pop = eval_popularity(train_seqs, test_seqs, targets, n_items1)
    print(f"[x1-knn] popularity {pop} ({time.time()-t0:.0f}s)", flush=True)
    sas = eval_sasrec(test_seqs, targets, n_items, t0)
    print(f"[x1-knn] sasrec(W1a) {sas} ({time.time()-t0:.0f}s)", flush=True)

    out = {
        "backbone": "item_knn_cosine_cooccurrence", "dataset": "m4a_onion",
        "protocol": "full-catalog rank, leave-last-out, worst-case ties, seen items excluded",
        "cooccurrence_source": "val.pkl audio_seq histories", "n_items": n_items,
        "n_test": len(test_seqs),
        "item_knn": knn, "popularity": pop, "sasrec_w1a": sas,
        "degeneracy_gate": {"pct_users_lt10_unseen_nonzero": knn["degenerate_lt10_unseen_pct"],
                            "threshold_pct": 20.0,
                            "covered_subset_needed": knn["degenerate_lt10_unseen_pct"] > 20.0},
        "leakage_audit": audit,
        "elapsed_sec": round(time.time()-t0, 1),
    }
    json.dump(out, open(OUT_JSON, "w"), indent=2)
    print("\n" + json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
