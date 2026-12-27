"""CONTROL-T2 S5 — train a BERT4Rec M4A backbone (fresh, this repository's item space).

Backbone-agnosticism test: the cached EACA_Onion BERT4Rec artifacts are top-100 predictions only
(no scores, no checkpoint), so a training run is needed (handoff §S5 contingency). Trained on
this repository's OWN M4A splits (legacy_io.load_split / train_plain_sasrec.to_tensors -> item_seq)
so the logits align with the W1a attribute vectors / genre vocab the control layer uses. Architecture
copied into legacy_io/bert4rec.py (provenance there). Tuned config recovered from EACA's saved cfg:
hidden=128, lr=5e-4, mask_prob=0.3, blocks=2, heads=2, dropout=0.2. Training budget matches W1a
(MAX_EPOCHS=40, PATIENCE=10, batch=512) so BERT4Rec and SASRec are trained comparably.

Cloze training on the M4A training windows (train.pkl item_seq, same data as the W1a SASRec so the
two backbones are trained comparably), mask_prob=0.3. EFFICIENT loss: logits are computed ONLY at
the masked positions (gather the masked hidden states, then project) -- avoids the (B, L, n_items+1)
all-position tensor (5.8 GB/batch) that made the naive version slow, and gives the full per-epoch
gradient signal that a 15k-full-sequence pass lacked. Leave-one-out eval: append a [MASK] at a new
trailing position and predict the held-out next item -- val target for early stopping, test target
for the final number (full-catalog, index-0 excluded, NO seen-item masking; EACA / W1a protocol).

Resource safety (§0): same footprint class as W1a (small transformer, batch 512). Checkpoint/resume
every 5 epochs + on improvement; idempotent (skips if best_state exists). Run from repo root:
    python control_t2/s5_backbone/train_bert4rec.py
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
from legacy_io.bert4rec import BERT4Rec, cloze_mask, _append_mask  # noqa: E402
from probes.common_safety import check_gpu_idle, rss_bytes  # noqa: E402
from train_plain_sasrec import to_tensors  # noqa: E402

OUT = os.path.join(REPO, "control_t2", "outputs")
CKPT = os.path.join(OUT, "bert4rec_best_state.pt")
RESUME = os.path.join(OUT, "bert4rec_resume_ckpt.pt")
META = os.path.join(OUT, "bert4rec_train_meta.json")

SEED = 1997
HIDDEN, LR, MASK_PROB = 128, 5e-4, 0.30
MAX_EPOCHS, PATIENCE, BATCH, EVAL_BATCH = 40, 10, 1024, 1024
CKPT_EVERY = 5
KS = [5, 10, 20]


@torch.no_grad()
def evaluate(model, seq_all, tgt_all, device):
    model.eval(); n = seq_all.shape[0]; nd_sum = 0.0
    for i in range(0, n, EVAL_BATCH):
        seq = _append_mask(seq_all[i:i + EVAL_BATCH].to(device), model.mask_id)
        t = tgt_all[i:i + EVAL_BATCH].to(device)
        logits = model.logits_at(seq, -1); logits[:, 0] = -1e30
        _, tk = torch.topk(logits, max(KS), dim=-1)
        hit = (tk == t.unsqueeze(1)); has = hit.any(1)
        pos = torch.where(has, hit.float().argmax(1) + 1, torch.full_like(t, 10 ** 9))
        nd = torch.where(pos <= 10, 1.0 / torch.log2(pos.float() + 1), torch.zeros_like(pos, dtype=torch.float))
        nd_sum += nd.sum().item()
    return nd_sum / n


def main():
    if os.path.exists(CKPT) and os.path.exists(META):
        print(f"[idempotent] BERT4Rec already trained ({CKPT}) -- nothing to do."); return
    check_gpu_idle("CONTROL-T2 S5 BERT4Rec pre-launch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    n_items = load_meta()["n_items"]
    # Cloze on the M4A training data = train.pkl item_seq (2.95M windows, the SAME training set W1a
    # SASRec and EACA's BERT4Rec used; 15k full sequences alone gave ~200x too little per-epoch signal
    # and undertrained to ~3% NDCG). Efficient masked-position loss below; leave-one-out val early-stop.
    tr_seq, _ = to_tensors(load_split("train"))
    va_seq, va_tgt = to_tensors(load_split("val"))
    print(f"[S5] train={tr_seq.shape[0]} val={va_seq.shape[0]} n_items={n_items} device={device}", flush=True)

    model = BERT4Rec(n_items, HIDDEN).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    ce = nn.CrossEntropyLoss(ignore_index=0)
    dl = DataLoader(TensorDataset(tr_seq), batch_size=BATCH, shuffle=True, num_workers=0,
                    pin_memory=(device == "cuda"), drop_last=False)
    gen = torch.Generator(device=device); gen.manual_seed(SEED)

    start_ep, best_nd, best_state, bad = 0, -1.0, None, 0
    if os.path.exists(RESUME):
        r = torch.load(RESUME, map_location=device)
        if not r.get("done"):
            model.load_state_dict(r["model_state"]); opt.load_state_dict(r["opt_state"])
            best_nd, best_state, bad, start_ep = r["best_nd"], r["best_state"], r["bad"], r["epoch"] + 1
            print(f"[resume] from epoch {start_ep} (best={best_nd*100:.4f})", flush=True)

    t0 = time.time()
    for ep in range(start_ep, MAX_EPOCHS):
        model.train(); t_ep = time.time()
        for (seq,) in dl:
            seq = seq.to(device, non_blocking=True)
            masked, labels = cloze_mask(seq, model.mask_id, MASK_PROB, n_items, gen)
            h = model.encode(masked)                                # (B, L, hidden)
            pos = labels > 0                                        # masked positions
            if not pos.any():
                continue
            h_masked = h[pos]                                       # (n_masked, hidden)
            logits = h_masked @ model.item_emb.weight[:n_items + 1].t()   # (n_masked, n_items+1)
            loss = ce(logits, labels[pos])
            opt.zero_grad(); loss.backward(); opt.step()
        nd = evaluate(model, va_seq, va_tgt, device)
        print(f"  [BERT4Rec] epoch {ep} val NDCG@10={nd*100:.4f} ({time.time()-t_ep:.0f}s) "
              f"rss={rss_bytes()/2**30:.1f}GiB vram={torch.cuda.max_memory_allocated()/2**20:.0f}MiB", flush=True)
        improved = nd > best_nd
        if improved:
            best_nd, bad = nd, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if improved or (ep + 1) % CKPT_EVERY == 0:
            torch.save({"epoch": ep, "model_state": model.state_dict(), "opt_state": opt.state_dict(),
                        "best_nd": best_nd, "best_state": best_state, "bad": bad, "done": False}, RESUME)
        if bad >= PATIENCE:
            print(f"  early stop at epoch {ep}", flush=True); break

    torch.save(best_state, CKPT)
    json.dump({"seed": SEED, "hidden": HIDDEN, "lr": LR, "mask_prob": MASK_PROB,
               "config": "EACA-tuned BERT4Rec, W1a-matched budget", "val_ndcg10_best": round(best_nd * 100, 4),
               "n_items": n_items, "elapsed_sec": round(time.time() - t0, 1),
               "eaca_reference_val_ndcg10": 27.6832}, open(META, "w"), indent=2)
    print(f"[S5] BERT4Rec DONE val NDCG@10={best_nd*100:.4f} -> {CKPT}", flush=True)


if __name__ == "__main__":
    main()
