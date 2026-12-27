"""MODEGATE-P0X §3: Amazon reference SASRec (GPU, single seed).

Ported (not imported -- EACA_Onion stays read-only) from
EACA_Onion/src/train_neural_baselines.py's SASRec class + train_config/evaluate
loop, unchanged architecture (2 blocks, 2 heads, dropout 0.2, MAX_LEN=50, tied
output weights, full-softmax cross-entropy, Adam, batch 512 / eval batch 1024,
max 40 epochs / patience 10 on val NDCG@10). Per the handoff: "start from the
M4A-tuned config" -> hidden=128 fixed (the old repo's winning M4A config, per
log/m4a_onion_sasrec_predictions.pkl's best_cfg), only n_items/item2id swapped
for Amazon's larger catalog (207,649 vs 56,495). Coarse lr sweep exactly as
pre-registered: {1e-3, 3e-4} (note: differs from the old repo's own {1e-3,
5e-4} grid -- this probe's pre-registered values win), single seed 1997,
picked by val NDCG@10.

THIS IS A REFERENCE, NOT A TUNED BASELINE -- labeled as such in every saved
output per the handoff's binding restatement (§6).

Checks nvidia-smi before starting. Run from repo root:
    conda run -n posthoc-control python probes/p2_amazon/train_sasrec_reference.py
"""
import os
import sys
import json
import pickle
import time
import subprocess

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(REPO_ROOT, 'data/amazon2023_processed/beauty_personal_care')
OUT_PKL = os.path.join(REPO_ROOT, 'outputs/amazon_beauty_sasrec_reference_predictions.pkl')
OUT_JSON = os.path.join(REPO_ROOT, 'outputs/amazon_beauty_sasrec_reference_meta.json')

SEED = 1997
MAX_LEN = 50
KS = [5, 10, 20]
MAX_EPOCHS = 40
PATIENCE = 10
BATCH = 512
EVAL_BATCH = 1024
HIDDEN = 128           # M4A-tuned winning config (best_cfg in m4a_onion_sasrec_predictions.pkl)
LR_GRID = [1e-3, 3e-4]  # pre-registered exactly per MODEGATE_P0X_CLAUDE_CODE_HANDOFF.md §3


def set_seed(s=SEED):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def check_gpu():
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'],
                          capture_output=True, text=True)
    procs = [l for l in out.stdout.strip().splitlines() if l.strip()]
    print(f"nvidia-smi compute processes before starting: {procs if procs else 'none (idle)'}", flush=True)


def load_split(name):
    with open(os.path.join(DATA_DIR, f'{name}.pkl'), 'rb') as f:
        return pickle.load(f)


def to_tensors(split):
    seq = torch.tensor(np.stack([s['item_seq'] for s in split]), dtype=torch.long)
    tgt = torch.tensor(np.array([int(s['target'][0]) for s in split]), dtype=torch.long)
    return seq, tgt


class SASRec(nn.Module):
    """Ported unchanged from EACA_Onion/src/train_neural_baselines.py:SASRec."""
    def __init__(self, n_items, hidden=128, blocks=2, heads=2, dropout=0.2, max_len=MAX_LEN):
        super().__init__()
        self.n_items = n_items
        self.item_emb = nn.Embedding(n_items + 1, hidden, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, hidden)
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(hidden, eps=1e-12)
        layer = nn.TransformerEncoderLayer(hidden, heads, hidden * 4, dropout,
                                           batch_first=True, activation='gelu')
        self.encoder = nn.TransformerEncoder(layer, blocks)
        self.max_len = max_len

    def encode(self, seq):
        B, L = seq.shape
        pos = torch.arange(L, device=seq.device).unsqueeze(0).expand(B, L)
        x = self.item_emb(seq) + self.pos_emb(pos)
        x = self.ln(self.drop(x))
        pad_mask = (seq == 0)
        causal = torch.triu(torch.ones(L, L, device=seq.device, dtype=torch.bool), 1)
        h = self.encoder(x, mask=causal, src_key_padding_mask=pad_mask)
        return h

    def forward(self, seq):
        h = self.encode(seq)
        last = h[:, -1, :]
        logits = last @ self.item_emb.weight.t()
        return logits


def topk_and_ndcg10(logits, targets, kmax=100):
    logits = logits.clone()
    logits[:, 0] = -1e30
    _, topk = torch.topk(logits, kmax, dim=-1)
    hit = (topk == targets.unsqueeze(1))
    has = hit.any(1)
    pos = torch.where(has, hit.float().argmax(1) + 1, torch.full_like(targets, 10 ** 9))
    ndcg10 = torch.where(pos <= 10, 1.0 / torch.log2(pos.float() + 1), torch.zeros_like(pos, dtype=torch.float))
    return topk, ndcg10.mean().item(), pos


@torch.no_grad()
def evaluate(model, seq_all, tgt_all, device, kmax=100, want_preds=False):
    model.eval()
    n = seq_all.shape[0]
    ndcgs, all_top = [], []
    for i in range(0, n, EVAL_BATCH):
        seq = seq_all[i:i + EVAL_BATCH].to(device)
        t = tgt_all[i:i + EVAL_BATCH].to(device)
        logits = model(seq)
        topk, _, _ = topk_and_ndcg10(logits, t, kmax)
        logits[:, 0] = -1e30
        _, tk = torch.topk(logits, max(KS), dim=-1)
        hit = (tk == t.unsqueeze(1))
        has = hit.any(1)
        pos = torch.where(has, hit.float().argmax(1) + 1, torch.full_like(t, 10 ** 9))
        nd = torch.where(pos <= 10, 1.0 / torch.log2(pos.float() + 1), torch.zeros_like(pos, dtype=torch.float))
        ndcgs.append((nd.sum().item(), len(t)))
        if want_preds:
            all_top.append(topk.cpu())
    ndcg10 = sum(s for s, _ in ndcgs) / sum(c for _, c in ndcgs)
    preds = torch.cat(all_top, 0).numpy() if want_preds else None
    return ndcg10, preds


def train_config(lr, tr_seq, tr_tgt, va_seq, va_tgt, n_items, device, max_epochs=MAX_EPOCHS):
    set_seed(SEED)
    model = SASRec(n_items, HIDDEN, 2, 2, 0.2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ce = nn.CrossEntropyLoss(ignore_index=0)
    ds = TensorDataset(tr_seq, tr_tgt)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=4, pin_memory=True, drop_last=False)

    best_ndcg, best_state, bad = -1.0, None, 0
    for ep in range(max_epochs):
        model.train()
        t0 = time.time()
        for seq, t in dl:
            seq = seq.to(device, non_blocking=True); t = t.to(device, non_blocking=True)
            opt.zero_grad()
            logits = model(seq)
            loss = ce(logits, t)
            loss.backward()
            opt.step()
        nd, _ = evaluate(model, va_seq, va_tgt, device)
        print(f"    [lr={lr}] epoch {ep} val NDCG@10={nd*100:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if nd > best_ndcg:
            best_ndcg, bad = nd, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"    early stop at epoch {ep}", flush=True)
                break
    model.load_state_dict(best_state)
    return model, best_ndcg


def main():
    check_gpu()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    set_seed(SEED)

    with open(os.path.join(DATA_DIR, 'meta.pkl'), 'rb') as f:
        n_items = pickle.load(f)['n_items']

    t0 = time.time()
    print(f"Loading splits (n_items={n_items}, device={device}) ...", flush=True)
    tr_seq, tr_tgt = to_tensors(load_split('train'))
    va_seq, va_tgt = to_tensors(load_split('val'))
    te_seq, te_tgt = to_tensors(load_split('test'))
    print(f"  train={len(tr_tgt)} val={len(va_tgt)} test={len(te_tgt)} "
          f"({time.time()-t0:.0f}s to load)", flush=True)

    best = {'ndcg': -1, 'model': None, 'lr': None}
    for lr in LR_GRID:
        print(f"\n=== lr={lr} (hidden={HIDDEN}, seed={SEED}, reference config not tuned) ===", flush=True)
        model, nd = train_config(lr, tr_seq, tr_tgt, va_seq, va_tgt, n_items, device)
        print(f"  -> val NDCG@10 = {nd*100:.4f}", flush=True)
        if nd > best['ndcg']:
            best = {'ndcg': nd, 'model': model, 'lr': lr}

    print(f"\nBEST reference SASRec: lr={best['lr']} val NDCG@10={best['ndcg']*100:.4f}", flush=True)
    _, preds = evaluate(best['model'], te_seq, te_tgt, device, kmax=100, want_preds=True)

    os.makedirs(os.path.dirname(OUT_PKL), exist_ok=True)
    with open(OUT_PKL, 'wb') as f:
        pickle.dump({
            'predictions': preds.astype(np.int64),
            'targets': te_tgt.numpy().reshape(-1, 1).astype(np.int64),
            'fusion_mode': 'sasrec_reference_not_tuned',
            'dataset': 'amazon2023_beauty_personal_care',
            'best_cfg': {'hidden': HIDDEN, 'lr': best['lr'], 'seed': SEED},
        }, f)
    with open(OUT_JSON, 'w') as f:
        json.dump({
            'label': 'reference config, not a tuned baseline (per MODEGATE-P0X handoff §3/§6)',
            'best_cfg': {'hidden': HIDDEN, 'lr': best['lr'], 'seed': SEED},
            'lr_grid_tried': LR_GRID,
            'val_ndcg10_best': round(best['ndcg'] * 100, 4),
            'n_train': len(tr_tgt), 'n_val': len(va_tgt), 'n_test': len(te_tgt), 'n_items': n_items,
            'elapsed_sec': round(time.time() - t0, 1),
        }, f, indent=2)
    print(f"Saved {OUT_PKL}\nSaved {OUT_JSON}", flush=True)


if __name__ == '__main__':
    main()
