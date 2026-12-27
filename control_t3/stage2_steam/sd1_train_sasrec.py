"""CONTROL-T3 Stage 2 SD1 — train SASRec on Steam with the M4A-class budget & tuning protocol.

Same SASRec architecture and config as the frozen M4A W1a (imported from train_plain_sasrec:
hidden=128, 2 blocks / 2 heads, dropout 0.2, MAX_LEN=50, tied-embedding full-softmax CE,
lr=1e-3, seed 1997, MAX_EPOCHS=40, PATIENCE=10, BATCH=512) — the §7.1 discipline: ONE fixed
config, no grid; the backbone selection (SD1) is decided by measured val HR@10, not tuned.

Reads data/steam_processed; checkpoints to control_t3/outputs/steam_sasrec_resume_ckpt.pt
(resume-safe, idempotent). Writes steam_sasrec_best_state.pt + steam_sasrec_train_meta.json.

Run:  python control_t3/stage2_steam/sd1_train_sasrec.py [--dry-run]
"""
import os
import sys
import json
import time
import pickle
import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "thesis_phase1", "w1_baselines"))
from train_plain_sasrec import SASRec, evaluate, set_seed  # exact M4A architecture + eval
from probes.common_safety import check_gpu_idle, rss_bytes

DATA = os.path.join(REPO, "data", "steam_processed")
OUT = os.path.join(REPO, "control_t3", "outputs")
CKPT = os.path.join(OUT, "steam_sasrec_best_state.pt")
RESUME = os.path.join(OUT, "steam_sasrec_resume_ckpt.pt")
META = os.path.join(OUT, "steam_sasrec_train_meta.json")
LOG = os.path.join(OUT, "logs", "steam_sasrec_watchdog.jsonl")

SEED = 1997; MAX_LEN = 50; MAX_EPOCHS = 40; PATIENCE = 10; BATCH = 512; LR = 1e-3


def to_tensors(split):
    seq = torch.tensor(np.stack([s["item_seq"] for s in split]), dtype=torch.long)
    tgt = torch.tensor(np.array([int(s["target"][0]) for s in split]), dtype=torch.long)
    return seq, tgt


def main(dry_run=False):
    if not dry_run and os.path.exists(META):
        print(f"[idempotent] {META} exists — SD1 SASRec already trained.")
        return
    check_gpu_idle("SD1 SASRec pre-launch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(SEED)
    meta = pickle.load(open(os.path.join(DATA, "meta.pkl"), "rb"))
    n_items = meta["n_items"]
    t0 = time.time()
    tr = pickle.load(open(os.path.join(DATA, "train.pkl"), "rb"))
    va = pickle.load(open(os.path.join(DATA, "val.pkl"), "rb"))
    if dry_run:
        tr = tr[:20000]; va = va[:2000]
    tr_seq, tr_tgt = to_tensors(tr)
    va_seq, va_tgt = to_tensors(va)
    print(f"n_items={n_items} train={len(tr_tgt)} val={len(va_tgt)} device={device} "
          f"({time.time()-t0:.0f}s)", flush=True)

    model = SASRec(n_items).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    ce = nn.CrossEntropyLoss(ignore_index=0)
    dl = DataLoader(TensorDataset(tr_seq, tr_tgt), batch_size=BATCH, shuffle=True,
                    num_workers=2, pin_memory=(device == "cuda"), drop_last=False)

    start_ep, best, best_state, bad = 0, -1.0, None, 0
    if not dry_run and os.path.exists(RESUME):
        r = torch.load(RESUME, map_location="cpu")
        if r.get("done"):
            print("[resume] done; nothing to do.");
        model.load_state_dict(r["model_state"]); opt.load_state_dict(r["opt_state"])
        start_ep = r["epoch"] + 1; best = r["best"]; best_state = r["best_state"]; bad = r["bad"]
        print(f"[resume] from epoch {start_ep} best={best*100:.4f}", flush=True)

    max_ep = 1 if dry_run else MAX_EPOCHS
    for ep in range(start_ep, max_ep):
        model.train(); te = time.time()
        for seq, tgt in dl:
            seq = seq.to(device, non_blocking=True); tgt = tgt.to(device, non_blocking=True)
            opt.zero_grad(); loss = ce(model(seq), tgt); loss.backward(); opt.step()
        nd, _ = evaluate(model, va_seq, va_tgt, device)
        print(f"  epoch {ep} val NDCG@10={nd*100:.4f} ({time.time()-te:.0f}s) "
              f"vram={torch.cuda.max_memory_allocated()/2**20:.0f}MiB", flush=True)
        with open(LOG, "a") as f:
            f.write(json.dumps({"epoch": ep, "val_ndcg10": nd*100, "t": round(time.time()-t0,1)}) + "\n")
        if nd > best:
            best, bad = nd, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if not dry_run:
            torch.save({"epoch": ep, "model_state": model.state_dict(), "opt_state": opt.state_dict(),
                        "best": best, "best_state": best_state, "bad": bad, "done": False}, RESUME)
        if bad >= PATIENCE:
            print(f"  early stop at epoch {ep}", flush=True); break

    if dry_run:
        print("[dry-run] ok"); return
    model.load_state_dict(best_state)
    torch.save(best_state, CKPT)
    torch.save({"epoch": ep, "model_state": model.state_dict(), "opt_state": opt.state_dict(),
                "best": best, "best_state": best_state, "bad": bad, "done": True}, RESUME)
    json.dump({"seed": SEED, "hidden": 128, "lr": LR, "n_items": n_items, "max_len": MAX_LEN,
               "val_ndcg10_best": round(best*100, 4), "n_train": len(tr_tgt), "n_val": len(va_tgt),
               "elapsed_sec": round(time.time()-t0, 1)}, open(META, "w"), indent=2)
    print(f"saved {CKPT}; best val NDCG@10={best*100:.4f} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args().dry_run)
