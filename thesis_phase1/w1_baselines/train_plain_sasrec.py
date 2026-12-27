"""STEER_T1_THESIS_PHASE1_HANDOFF.md §2 Stage W1a: independently trained plain
SASRec on Music4All-Onion -- NO conditioning pathway anywhere in this file (no
genre embedding, no cond_token, no NULL/dropout logic). This is the frontier's
reference backbone, closing pilot caveat (b): the pilot's "plain SASRec" curve
point was actually the control model's NULL pass, not an independently trained
unconditioned model.

Architecture ported unchanged from probes/p2_amazon/train_sasrec_reference.py's
SASRec class (itself ported from EACA_Onion/src/train_neural_baselines.py):
2 blocks, 2 heads, dropout 0.2, MAX_LEN=50, tied item-embedding output,
full-softmax cross-entropy. Config = the pilot config (legacy_io/PROVENANCE.md's
best_cfg): hidden=128, lr=1e-3, seed=1997. ONE fixed config, no grid -- W1a is a
reproduction of an already-selected config, not a re-tune.

Checkpoint discipline (STEER_T1 handoff §0.5, new in this phase vs. the P1/P1-
PRIME scripts this is ported from): saves {epoch, model, optimizer, best_ndcg,
best_state, bad} every 5 epochs AND whenever val NDCG@10 improves, to
outputs/w1a_plain_sasrec_resume_ckpt.pt. Re-invocation resumes from the last
saved epoch instead of restarting. If final outputs already exist and the
checkpoint recorded completion, the script exits immediately (idempotent).

Usage:
    conda run -n posthoc-control python thesis_phase1/w1_baselines/train_plain_sasrec.py --dry-run
    conda run -n posthoc-control python thesis_phase1/w1_baselines/train_plain_sasrec.py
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

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from legacy_io.loaders import load_split, load_meta  # noqa: E402
from probes.common_safety import (  # noqa: E402
    check_gpu_idle, rss_bytes, Watchdog, project_dry_run, TOTAL_RAM_BYTES, TOTAL_VRAM_BYTES,
)

SEED = 1997
MAX_LEN = 50
KS = [5, 10, 20]
MAX_EPOCHS = 40
PATIENCE = 10
BATCH = 512
EVAL_BATCH = 1024
HIDDEN = 128   # pilot config (legacy_io/PROVENANCE.md best_cfg)
LR = 1e-3      # pilot config; ONE fixed config, no grid (handoff §2 W1a)
BLOCKS, HEADS, DROPOUT = 2, 2, 0.2
CKPT_EVERY = 5  # epochs, per handoff §0.5

OUT_DIR = os.path.join(REPO_ROOT, 'outputs')
CKPT_PATH = os.path.join(OUT_DIR, 'w1a_plain_sasrec_best_state.pt')
RESUME_CKPT_PATH = os.path.join(OUT_DIR, 'w1a_plain_sasrec_resume_ckpt.pt')
TEST_PKL = os.path.join(OUT_DIR, 'w1a_plain_sasrec_test_predictions.pkl')
TRAIN_META_JSON = os.path.join(OUT_DIR, 'w1a_plain_sasrec_train_meta.json')
WATCHDOG_LOG = os.path.join(OUT_DIR, 'logs/w1a_watchdog.jsonl')
DRYRUN_LOG = os.path.join(OUT_DIR, 'logs/w1a_dryrun_projection.json')


def set_seed(s=SEED):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def to_tensors(split):
    seq = torch.tensor(np.stack([s['audio_seq'] for s in split]), dtype=torch.long)
    tgt = torch.tensor(np.array([int(s['target'][0]) for s in split]), dtype=torch.long)
    return seq, tgt


class SASRec(nn.Module):
    """Plain SASRec -- no conditioning input anywhere in forward()."""
    def __init__(self, n_items, hidden=HIDDEN, blocks=BLOCKS, heads=HEADS,
                 dropout=DROPOUT, max_len=MAX_LEN):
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


@torch.no_grad()
def evaluate(model, seq_all, tgt_all, device, kmax=100, want_preds=False):
    """Per-batch logits -> topk on GPU -> indices to CPU -> logits discarded.
    Never accumulates full-catalog logits across the eval set (handoff §0.1)."""
    model.eval()
    n = seq_all.shape[0]
    ndcgs, all_top = [], []
    for i in range(0, n, EVAL_BATCH):
        seq = seq_all[i:i + EVAL_BATCH].to(device)
        t = tgt_all[i:i + EVAL_BATCH].to(device)
        logits = model(seq)
        logits[:, 0] = -1e30
        _, topk = torch.topk(logits, kmax, dim=-1)
        hit = (topk == t.unsqueeze(1))
        has = hit.any(1)
        pos = torch.where(has, hit.float().argmax(1) + 1, torch.full_like(t, 10 ** 9))
        nd = torch.where(pos <= 10, 1.0 / torch.log2(pos.float() + 1), torch.zeros_like(pos, dtype=torch.float))
        ndcgs.append((nd.sum().item(), len(t)))
        if want_preds:
            all_top.append(topk.cpu())
        del logits  # per-batch discard
    ndcg10 = sum(s for s, _ in ndcgs) / sum(c for _, c in ndcgs)
    preds = torch.cat(all_top, 0).numpy() if want_preds else None
    return ndcg10, preds


def load_resume_state():
    if os.path.exists(RESUME_CKPT_PATH):
        return torch.load(RESUME_CKPT_PATH, map_location='cpu')
    return None


def save_resume_state(ep, model, opt, best_ndcg, best_state, bad, done):
    os.makedirs(os.path.dirname(RESUME_CKPT_PATH), exist_ok=True)
    torch.save({
        'epoch': ep, 'model_state': model.state_dict(), 'opt_state': opt.state_dict(),
        'best_ndcg': best_ndcg, 'best_state': best_state, 'bad': bad, 'done': done,
        'seed': SEED,
    }, RESUME_CKPT_PATH)


def run(dry_run: bool, subsample_frac: float = 0.01):
    if not dry_run and os.path.exists(TEST_PKL) and os.path.exists(TRAIN_META_JSON):
        print(f"[idempotent] {TEST_PKL} and {TRAIN_META_JSON} already exist -- "
              f"W1a already completed, nothing to do. Delete them to force a rerun.", flush=True)
        return

    check_gpu_idle('W1a pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    set_seed(SEED)

    meta = load_meta()
    n_items = meta['n_items']
    print(f"n_items={n_items} device={device}", flush=True)

    t0 = time.time()
    tr = load_split('train')
    va = load_split('val')
    te = load_split('test')
    rss_after_full_load = rss_bytes()  # legacy_io.loaders always loads full pickles

    if dry_run:
        rng = np.random.RandomState(SEED)
        def sub(split):
            k = max(1, int(len(split) * subsample_frac))
            idx = rng.choice(len(split), size=k, replace=False)
            return [split[i] for i in idx]
        tr, va, te = sub(tr), sub(va), sub(te)
        print(f"[dry-run] subsampled to train={len(tr)} val={len(va)} test={len(te)} "
              f"({subsample_frac:.1%})", flush=True)

    tr_seq, tr_tgt = to_tensors(tr)
    va_seq, va_tgt = to_tensors(va)
    te_seq, te_tgt = to_tensors(te)
    print(f"loaded: train={len(tr_tgt)} val={len(va_tgt)} test={len(te_tgt)} "
          f"({time.time()-t0:.0f}s)", flush=True)

    model = SASRec(n_items).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    ce = nn.CrossEntropyLoss(ignore_index=0)
    ds = TensorDataset(tr_seq, tr_tgt)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=2,
                     pin_memory=(device == 'cuda'), persistent_workers=False, drop_last=False)

    max_epochs = 1 if dry_run else MAX_EPOCHS
    patience = 1 if dry_run else PATIENCE

    start_ep, best_ndcg, best_state, bad = 0, -1.0, None, 0
    resumed = load_resume_state() if not dry_run else None
    if resumed is not None:
        if resumed.get('done'):
            print(f"[resume] checkpoint at {RESUME_CKPT_PATH} already marked done "
                  f"(best_ndcg={resumed['best_ndcg']*100:.4f}) but outputs missing -- "
                  f"re-running eval+save only, no further training.", flush=True)
            model.load_state_dict(resumed['best_state'])
            best_ndcg, best_state = resumed['best_ndcg'], resumed['best_state']
            start_ep = max_epochs  # skip training loop
        else:
            model.load_state_dict(resumed['model_state'])
            opt.load_state_dict(resumed['opt_state'])
            best_ndcg, best_state, bad = resumed['best_ndcg'], resumed['best_state'], resumed['bad']
            start_ep = resumed['epoch'] + 1
            print(f"[resume] resuming from epoch {start_ep} (best_ndcg so far="
                  f"{best_ndcg*100:.4f}, bad={bad})", flush=True)

    watchdog = None
    if not dry_run:
        watchdog = Watchdog(WATCHDOG_LOG).start()

    try:
        for ep in range(start_ep, max_epochs):
            model.train()
            t_ep = time.time()
            for seq, tgt in dl:
                seq = seq.to(device, non_blocking=True)
                tgt = tgt.to(device, non_blocking=True)
                opt.zero_grad()
                logits = model(seq)
                loss = ce(logits, tgt)
                loss.backward()
                opt.step()
            nd, _ = evaluate(model, va_seq, va_tgt, device)
            print(f"  epoch {ep} val NDCG@10={nd*100:.4f} ({time.time()-t_ep:.0f}s) "
                  f"peak_rss={rss_bytes()/2**30:.2f}GiB "
                  f"peak_vram={torch.cuda.max_memory_allocated()/2**20:.0f}MiB", flush=True)
            improved = nd > best_ndcg
            if improved:
                best_ndcg, bad = nd, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if not dry_run and (improved or (ep + 1) % CKPT_EVERY == 0):
                save_resume_state(ep, model, opt, best_ndcg, best_state, bad, done=False)
            if bad >= patience:
                print(f"  early stop at epoch {ep}", flush=True)
                break
    finally:
        if watchdog is not None:
            watchdog.stop()

    peak_rss = rss_bytes()
    peak_vram = torch.cuda.max_memory_allocated()

    if dry_run:
        proj = project_dry_run(peak_rss, peak_vram, subsample_frac,
                                fixed_overhead_bytes=rss_after_full_load)
        os.makedirs(os.path.dirname(DRYRUN_LOG), exist_ok=True)
        with open(DRYRUN_LOG, 'w') as f:
            json.dump({
                'subsample_frac': subsample_frac,
                'rss_after_full_data_load_bytes': rss_after_full_load,
                'measured_peak_rss_bytes': peak_rss,
                'measured_peak_vram_bytes': peak_vram,
                'total_ram_bytes': TOTAL_RAM_BYTES,
                'total_vram_bytes': TOTAL_VRAM_BYTES,
                **proj,
            }, f, indent=2)
        print(f"[dry-run] projection written to {DRYRUN_LOG}: {proj}", flush=True)
        print(f"[dry-run] LAUNCH {'OK' if proj['launch_ok'] else 'BLOCKED'} "
              f"(projected RSS {proj['projected_rss_frac_of_ram']:.1%} of RAM, "
              f"VRAM {proj['projected_vram_frac_of_gpu']:.1%} of GPU)", flush=True)
        return

    model.load_state_dict(best_state)
    torch.save(best_state, CKPT_PATH)
    save_resume_state(max_epochs - 1, model, opt, best_ndcg, best_state, bad, done=True)

    _, te_preds = evaluate(model, te_seq, te_tgt, device, kmax=100, want_preds=True)

    te_tgt_np = te_tgt.numpy().reshape(-1, 1).astype(np.int64)
    with open(TEST_PKL, 'wb') as f:
        pickle.dump({'predictions': te_preds.astype(np.int64), 'targets': te_tgt_np,
                     'fusion_mode': 'w1a_plain_sasrec_independent', 'dataset': 'm4a_onion'}, f)

    with open(TRAIN_META_JSON, 'w') as f:
        json.dump({
            'seed': SEED, 'hidden': HIDDEN, 'lr': LR, 'blocks': BLOCKS, 'heads': HEADS,
            'dropout': DROPOUT, 'max_len': MAX_LEN, 'n_items': n_items,
            'val_ndcg10_best': round(best_ndcg * 100, 4),
            'n_train': len(tr_tgt), 'n_val': len(va_tgt), 'n_test': len(te_tgt),
            'elapsed_sec': round(time.time() - t0, 1),
            'peak_rss_gib': peak_rss / 2**30, 'peak_vram_mib': peak_vram / 2**20,
        }, f, indent=2)
    print(f"Saved {CKPT_PATH}\nSaved {TEST_PKL}\nSaved {TRAIN_META_JSON}", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--dry-run-frac', type=float, default=0.01)
    args = ap.parse_args()
    run(args.dry_run, args.dry_run_frac)
