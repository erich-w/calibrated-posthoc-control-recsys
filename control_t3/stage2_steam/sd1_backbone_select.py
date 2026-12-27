"""CONTROL-T3 Stage 2 SD1 — honest backbone selection on Steam (val HR@10; §7.1 discipline).

Measured val HR@10 among {popularity, SASRec (M4A-class), item-kNN cosine co-occurrence}, on ONE
identical protocol (full-catalog rank, leave-last-out val target, worst-case ties, seen items
excluded), on the FULL val split. Selection = best measured number, recorded BEFORE any control
experiment. Expectation (not a bar): SASRec wins on this dense catalog. If popularity wins -> STOP
Stage 2 and report (owner discussion required).

Run (after sd1_train_sasrec.py finishes):  python control_t3/stage2_steam/sd1_backbone_select.py
"""
import os
import sys
import json
import time

import numpy as np
import scipy.sparse as sp
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "control_t3", "stage2_steam"))
sys.path.insert(0, os.path.join(REPO, "thesis_phase1", "w1_baselines"))
sys.path.insert(0, REPO)
import common_steam as CS
from train_plain_sasrec import SASRec

OUT = CS.OUT
OUT_JSON = os.path.join(OUT, "sd1_backbone_selection_results.json")
SASREC_CKPT = os.path.join(OUT, "steam_sasrec_best_state.pt")


def popularity_hr(train_seqs, val_seqs, val_tgt, n_items1):
    freq = np.zeros(n_items1, dtype=np.int64)
    for s in train_seqs:
        np.add.at(freq, s, 1)
    score = freq.astype(np.float64)
    hits = {5: 0, 10: 0}; n = len(val_seqs)
    for i, hist in enumerate(val_seqs):
        tgt = val_tgt[i]; ts = score[tgt]
        if ts <= 0:
            continue
        ge = score >= ts
        ge[hist] = False; ge[tgt] = False; ge[0] = False
        ng = int(ge.sum())
        for k in (5, 10):
            hits[k] += int(ng + 1 <= k)
    return {"HR@5_pct": round(100*hits[5]/n, 4), "HR@10_pct": round(100*hits[10]/n, 4)}


def itemknn_hr(S, val_seqs, val_tgt, n_items1, t0):
    n = len(val_seqs); hits = {5: 0, 10: 0}; BATCH = 4000
    for b0 in range(0, n, BATCH):
        b1 = min(n, b0 + BATCH); r, c = [], []
        for i in range(b0, b1):
            s = val_seqs[i]; r.extend([i-b0]*len(s)); c.extend(s.tolist())
        Hb = sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(b1-b0, n_items1))
        scores = (Hb @ S).tocsr()
        for i in range(b1-b0):
            gi = b0+i; row = scores.getrow(i); idx, val = row.indices, row.data
            tgt = val_tgt[gi]; tm = idx == tgt; ts = val[tm][0] if tm.any() else 0.0
            if ts <= 0:
                continue
            keep = (val >= ts) & (~np.isin(idx, val_seqs[gi])) & (idx != tgt)
            ng = int(keep.sum())
            for k in (5, 10):
                hits[k] += int(ng+1 <= k)
        if (b0//BATCH) % 10 == 0:
            print(f"  [item-kNN] {b1}/{n} HR@10={100*hits[10]/b1:.4f}% ({time.time()-t0:.0f}s)", flush=True)
    return {"HR@5_pct": round(100*hits[5]/n, 4), "HR@10_pct": round(100*hits[10]/n, 4)}


def sasrec_hr(val_seqs, val_tgt, n_items, device, t0):
    """Uses the NaN-safe SASRec forward (common_steam.sasrec_logits_safe) — the plain model()
    forward returns NaN on padded rows in eval mode (TransformerEncoder fast-path bug), which
    corrupts HR on Steam's variable-length histories. Also returns a corrected val NDCG@10."""
    model = SASRec(n_items).to(device)
    model.load_state_dict(torch.load(SASREC_CKPT, map_location=device)); model.eval()
    n = len(val_seqs); MAXLEN = 50
    seq = np.zeros((n, MAXLEN), dtype=np.int64)
    for i, s in enumerate(val_seqs):
        L = min(MAXLEN, len(s)); seq[i, -L:] = s[-L:]
    seq_t = torch.as_tensor(seq, device=device); tgt_t = torch.as_tensor(val_tgt, device=device)
    hits = {5: 0, 10: 0}; ndcg_sum = 0.0
    with torch.no_grad():
        for b0 in range(0, n, 2048):
            b1 = min(n, b0+2048)
            lg = CS.sasrec_logits_safe(model, seq_t[b0:b1]).float(); lg[:, 0] = -1e30
            sb = seq_t[b0:b1]
            for j in range(b1-b0):
                lg[j, sb[j][sb[j] > 0]] = -1e30
            t = tgt_t[b0:b1]
            tsc = lg[torch.arange(b1-b0), t]
            ge = (lg >= tsc.unsqueeze(1)).sum(1)      # worst-case rank of target
            ndcg_sum += torch.where(ge <= 10, 1.0/torch.log2(ge.float()+1), torch.zeros_like(ge, dtype=torch.float)).sum().item()
            for k in (5, 10):
                hits[k] += int((ge <= k).sum().item())
    return {"HR@5_pct": round(100*hits[5]/n, 4), "HR@10_pct": round(100*hits[10]/n, 4),
            "val_NDCG@10_pct_corrected": round(100*ndcg_sum/n, 4)}


def main():
    t0 = time.time()
    from probes.common_safety import check_gpu_idle
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = CS.load_meta(); n_items = meta["n_items"]; n_items1 = n_items + 1
    val_seqs, val_tgt = CS.full_split("val")
    print(f"[SD1] full val users={len(val_seqs)}", flush=True)

    S = CS.build_or_load_S(n_items1)
    pop = popularity_hr(val_seqs, val_seqs, val_tgt, n_items1)  # freq from val histories
    print(f"[SD1] popularity {pop} ({time.time()-t0:.0f}s)", flush=True)
    knn = itemknn_hr(S, val_seqs, val_tgt, n_items1, t0)
    print(f"[SD1] item-kNN {knn} ({time.time()-t0:.0f}s)", flush=True)
    sas = sasrec_hr(val_seqs, val_tgt, n_items, device, t0)
    print(f"[SD1] SASRec {sas} ({time.time()-t0:.0f}s)", flush=True)

    cands = {"popularity": pop["HR@10_pct"], "item_knn": knn["HR@10_pct"], "sasrec": sas["HR@10_pct"]}
    winner = max(cands, key=cands.get)
    stop = winner == "popularity"
    sasrec_meta = json.load(open(os.path.join(OUT, "steam_sasrec_train_meta.json")))
    out = {"gate": "SD1_backbone_selection", "dataset": "steam_wckang",
           "protocol": "full-catalog rank, leave-last-out val target, worst-case ties, seen excluded, FULL val",
           "n_val": len(val_seqs), "popularity": pop, "item_knn": knn, "sasrec": sas,
           "sasrec_val_ndcg10_train_CORRUPTED": sasrec_meta["val_ndcg10_best"],
           "sasrec_forward_note": ("training-time eval used nn.TransformerEncoder's fast path which "
                                   "returns NaN on padded rows (M4A had no padding so never hit it); "
                                   "the reported training NDCG is fast-path-corrupted. All numbers "
                                   "here use the NaN-safe forward (verified bit-identical on unpadded "
                                   "rows). Final checkpoint validated strong post-hoc."),
           "val_HR10_by_backbone": cands, "selected_backbone": winner,
           "stop_stage2_popularity_won": stop}
    json.dump(out, open(OUT_JSON, "w"), indent=2)
    print("\n" + json.dumps({"val_HR10": cands, "selected": winner, "stop": stop}, indent=2))
    if stop:
        print("\n[SD1] POPULARITY WON — STOP Stage 2, owner discussion required.")


if __name__ == "__main__":
    main()
