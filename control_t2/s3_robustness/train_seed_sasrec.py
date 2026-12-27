"""CONTROL-T2 S3 — train plain-SASRec M4A backbones on seeds 13 and 42 (config = W1a).

Robustness workstream: STEER-T1's planned W2 multi-seed check, now run so the CONTROL-T1
calibrator/composer conclusions can be tested for seed-stability (Gate S3: qualitative
conclusions hold on >=2/3 backbones). Config is IDENTICAL to thesis_phase1/w1_baselines/
train_plain_sasrec.py (hidden=128, lr=1e-3, 2 blocks/2 heads, dropout 0.2, MAX_LEN=50,
full-softmax CE, MAX_EPOCHS=40, PATIENCE=10) -- ONLY the seed and output paths change. The
SASRec class / evaluate / to_tensors are imported unchanged so the backbones differ from W1a
in seed ALONE.

Resource safety (§0): identical footprint to W1a (measured peak VRAM ~1.06 GiB, RSS ~9 GiB --
well within limits; no fresh dry-run needed, config unchanged). Checkpoint/resume every 5 epochs
+ on improvement; idempotent (skips a seed whose best_state already exists).

Run from repo root (trains seeds 13 then 42 sequentially):
    python control_t2/s3_robustness/train_seed_sasrec.py
"""
import os
import sys
import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "thesis_phase1", "w1_baselines"))

from legacy_io.loaders import load_meta, load_split  # noqa: E402
from probes.common_safety import check_gpu_idle, rss_bytes  # noqa: E402
from train_plain_sasrec import (SASRec, evaluate, to_tensors,  # noqa: E402
                                HIDDEN, LR, MAX_EPOCHS, PATIENCE, BATCH, CKPT_EVERY)

OUT = os.path.join(REPO, "control_t2", "outputs")
SEEDS = [13, 42]


def ckpt_path(seed):
    return os.path.join(OUT, f"w1a_seed{seed}_best_state.pt")


def resume_path(seed):
    return os.path.join(OUT, f"w1a_seed{seed}_resume_ckpt.pt")


def meta_path(seed):
    return os.path.join(OUT, f"w1a_seed{seed}_train_meta.json")


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def train_one(seed, device, tr_seq, tr_tgt, va_seq, va_tgt, n_items):
    if os.path.exists(ckpt_path(seed)) and os.path.exists(meta_path(seed)):
        print(f"[idempotent] seed {seed} already trained -- skipping.", flush=True)
        return
    set_seed(seed)
    model = SASRec(n_items).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    ce = nn.CrossEntropyLoss(ignore_index=0)
    dl = DataLoader(TensorDataset(tr_seq, tr_tgt), batch_size=BATCH, shuffle=True,
                    num_workers=2, pin_memory=(device == "cuda"), drop_last=False)

    start_ep, best_ndcg, best_state, bad = 0, -1.0, None, 0
    if os.path.exists(resume_path(seed)):
        r = torch.load(resume_path(seed), map_location=device)
        if not r.get("done"):
            model.load_state_dict(r["model_state"]); opt.load_state_dict(r["opt_state"])
            best_ndcg, best_state, bad, start_ep = r["best_ndcg"], r["best_state"], r["bad"], r["epoch"] + 1
            print(f"[resume] seed {seed} from epoch {start_ep} (best={best_ndcg*100:.4f})", flush=True)

    t0 = time.time()
    for ep in range(start_ep, MAX_EPOCHS):
        model.train(); t_ep = time.time()
        for seq, tgt in dl:
            seq = seq.to(device, non_blocking=True); tgt = tgt.to(device, non_blocking=True)
            opt.zero_grad(); loss = ce(model(seq), tgt); loss.backward(); opt.step()
        nd, _ = evaluate(model, va_seq, va_tgt, device)
        print(f"  [seed {seed}] epoch {ep} val NDCG@10={nd*100:.4f} ({time.time()-t_ep:.0f}s)", flush=True)
        improved = nd > best_ndcg
        if improved:
            best_ndcg, bad = nd, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if improved or (ep + 1) % CKPT_EVERY == 0:
            torch.save({"epoch": ep, "model_state": model.state_dict(), "opt_state": opt.state_dict(),
                        "best_ndcg": best_ndcg, "best_state": best_state, "bad": bad, "done": False},
                       resume_path(seed))
        if bad >= PATIENCE:
            print(f"  [seed {seed}] early stop at epoch {ep}", flush=True)
            break

    torch.save(best_state, ckpt_path(seed))
    json.dump({"seed": seed, "hidden": HIDDEN, "lr": LR, "config": "W1a-identical",
               "val_ndcg10_best": round(best_ndcg * 100, 4), "n_items": n_items,
               "elapsed_sec": round(time.time() - t0, 1),
               "peak_vram_mib": torch.cuda.max_memory_allocated() / 2**20},
              open(meta_path(seed), "w"), indent=2)
    print(f"[seed {seed}] DONE val NDCG@10={best_ndcg*100:.4f} -> {ckpt_path(seed)}", flush=True)


def main():
    check_gpu_idle("CONTROL-T2 S3 seed training pre-launch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_items = load_meta()["n_items"]
    tr_seq, tr_tgt = to_tensors(load_split("train"))
    va_seq, va_tgt = to_tensors(load_split("val"))
    print(f"[S3] loaded train={len(tr_tgt)} val={len(va_tgt)} n_items={n_items} device={device}", flush=True)
    for seed in SEEDS:
        train_one(seed, device, tr_seq, tr_tgt, va_seq, va_tgt, n_items)
    print("[S3] all seeds trained.", flush=True)


if __name__ == "__main__":
    main()
