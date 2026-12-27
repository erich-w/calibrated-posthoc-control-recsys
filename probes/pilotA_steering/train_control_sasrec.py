"""STEER_SCALE_DUAL_PILOT_HANDOFF.md §3 Stages A1+A2: control-token SASRec on
Music4All-Onion, trained ONCE with genre conditioning-dropout p=0.5.

Backbone (unchanged from the proven M4A-tuned reference config, per
legacy_io/PROVENANCE.md's best_cfg={hidden:128, lr:0.001} and
probes/p2_amazon/train_sasrec_reference.py's ported architecture): 2 blocks,
2 heads, dropout 0.2, MAX_LEN=50, tied item-embedding output, full-softmax CE.

Conditioning design (logged here, not hidden in code): the genre control
signal is injected ADDITIVELY on the final pre-logit hidden state --
`last = h[:, -1, :] + genre_emb(cond_token)` -- rather than by prepending a
sequence token. This keeps MAX_LEN/positional embeddings byte-identical to
the reference backbone (needed for Gate A1's "unconditioned must match plain
SASRec within +-1.0pp" comparison) while still satisfying the handoff's
"embedded and prepended/added as a conditioning input" wording (the /added
option). genre_emb row 0 (the NULL/dropout token) is zero-initialized so the
model starts identical to the unconditioned backbone at step 0.

ONE training run total (no LR/config grid -- pre-committed per handoff §1).
Single inference-time evaluation pass produces BOTH Stage A1 (NULL-conditioned)
and Stage A2 (oracle true-target-genre-conditioned) top-100 prediction dumps,
scored through the exact same legacy_io eval pipeline used by
probes/sanity_gate.py so Gate A1/A2 numbers are directly comparable to the
34.37 reference.

Usage:
    conda run -n posthoc-control python probes/pilotA_steering/train_control_sasrec.py --dry-run
    conda run -n posthoc-control python probes/pilotA_steering/train_control_sasrec.py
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
HIDDEN = 128       # M4A-tuned winning config (best_cfg in m4a_onion_sasrec_predictions.pkl)
LR = 1e-3          # same source; ONE fixed config, no grid (handoff §1)
BLOCKS, HEADS, DROPOUT = 2, 2, 0.2
COND_DROPOUT_P = 0.5

GENRE_MAP_PATH = os.path.join(REPO_ROOT, 'outputs/pilotA_genre_map.json')
GENRE_VOCAB_PATH = os.path.join(REPO_ROOT, 'outputs/pilotA_genre_vocab.json')
NULL_INDEX = 0

OUT_DIR = os.path.join(REPO_ROOT, 'outputs')
CKPT_PATH = os.path.join(OUT_DIR, 'pilotA_control_sasrec_state.pt')
UNCOND_PKL = os.path.join(OUT_DIR, 'pilotA_unconditioned_predictions.pkl')
ORACLE_PKL = os.path.join(OUT_DIR, 'pilotA_oracle_predictions.pkl')
TRAIN_META_JSON = os.path.join(OUT_DIR, 'pilotA_train_meta.json')
WATCHDOG_LOG = os.path.join(OUT_DIR, 'logs/pilotA_watchdog.jsonl')
DRYRUN_LOG = os.path.join(OUT_DIR, 'logs/pilotA_dryrun_projection.json')


def set_seed(s=SEED):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load_genre_lookup(n_items):
    """Returns int64 tensor genre_id_of_item1idx[n_items+1] (index 0 = pad/unused)."""
    with open(GENRE_MAP_PATH) as f:
        id2genre_name = json.load(f)  # "0idx" (str) -> genre name or NULL
    with open(GENRE_VOCAB_PATH) as f:
        vocab = json.load(f)['vocab']  # [NULL_GENRE, genre_1, ..., genre_685]
    name2idx = {name: i for i, name in enumerate(vocab)}
    lut = np.zeros(n_items + 1, dtype=np.int64)  # index 0 (pad) -> NULL_INDEX=0
    for zidx_str, name in id2genre_name.items():
        item1idx = int(zidx_str) + 1
        lut[item1idx] = name2idx[name]
    return torch.tensor(lut, dtype=torch.long), vocab


def to_tensors(split):
    seq = torch.tensor(np.stack([s['audio_seq'] for s in split]), dtype=torch.long)
    tgt = torch.tensor(np.array([int(s['target'][0]) for s in split]), dtype=torch.long)
    return seq, tgt


class ControlSASRec(nn.Module):
    def __init__(self, n_items, n_genre_tokens, hidden=HIDDEN, blocks=BLOCKS,
                 heads=HEADS, dropout=DROPOUT, max_len=MAX_LEN):
        super().__init__()
        self.n_items = n_items
        self.item_emb = nn.Embedding(n_items + 1, hidden, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, hidden)
        self.genre_emb = nn.Embedding(n_genre_tokens, hidden)
        with torch.no_grad():
            self.genre_emb.weight[NULL_INDEX].zero_()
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

    def forward(self, seq, cond_token):
        h = self.encode(seq)
        last = h[:, -1, :] + self.genre_emb(cond_token)
        logits = last @ self.item_emb.weight.t()
        return logits


@torch.no_grad()
def evaluate(model, seq_all, tgt_all, cond_all, device, kmax=100, want_preds=False):
    model.eval()
    n = seq_all.shape[0]
    ndcgs, all_top = [], []
    for i in range(0, n, EVAL_BATCH):
        seq = seq_all[i:i + EVAL_BATCH].to(device)
        t = tgt_all[i:i + EVAL_BATCH].to(device)
        cond = cond_all[i:i + EVAL_BATCH].to(device)
        logits = model(seq, cond)
        logits[:, 0] = -1e30
        _, topk = torch.topk(logits, kmax, dim=-1)
        hit = (topk == t.unsqueeze(1))
        has = hit.any(1)
        pos = torch.where(has, hit.float().argmax(1) + 1, torch.full_like(t, 10 ** 9))
        nd = torch.where(pos <= 10, 1.0 / torch.log2(pos.float() + 1), torch.zeros_like(pos, dtype=torch.float))
        ndcgs.append((nd.sum().item(), len(t)))
        if want_preds:
            all_top.append(topk.cpu())
        del logits  # per-batch discard; never accumulate full-catalog logits (handoff §2.1)
    ndcg10 = sum(s for s, _ in ndcgs) / sum(c for _, c in ndcgs)
    preds = torch.cat(all_top, 0).numpy() if want_preds else None
    return ndcg10, preds


def run(dry_run: bool, subsample_frac: float = 0.01):
    check_gpu_idle('pilotA pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    set_seed(SEED)

    meta = load_meta()
    n_items = meta['n_items']
    genre_lut, vocab = load_genre_lookup(n_items)
    n_genre_tokens = len(vocab)
    print(f"n_items={n_items} n_genre_tokens={n_genre_tokens} device={device}", flush=True)

    t0 = time.time()
    tr = load_split('train')
    va = load_split('val')
    te = load_split('test')
    rss_after_full_load = rss_bytes()  # legacy_io.loaders always loads full pickles,
    # dry-run or not (no lazy/sampled read) -- this checkpoint is already FULL SCALE
    # and must not be rescaled by subsample_frac in the projection below.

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

    va_cond_null = torch.full_like(va_tgt, NULL_INDEX)
    te_cond_null = torch.full_like(te_tgt, NULL_INDEX)
    te_cond_oracle = genre_lut[te_tgt]

    model = ControlSASRec(n_items, n_genre_tokens).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    ce = nn.CrossEntropyLoss(ignore_index=0)
    ds = TensorDataset(tr_seq, tr_tgt)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=2,
                     pin_memory=(device == 'cuda'), persistent_workers=False, drop_last=False)

    max_epochs = 1 if dry_run else MAX_EPOCHS
    patience = 1 if dry_run else PATIENCE

    watchdog = None
    if not dry_run:
        watchdog = Watchdog(WATCHDOG_LOG).start()

    peak_rss_before = rss_bytes()
    best_ndcg, best_state, bad = -1.0, None, 0
    try:
        for ep in range(max_epochs):
            model.train()
            t_ep = time.time()
            for seq, tgt in dl:
                seq = seq.to(device, non_blocking=True)
                tgt = tgt.to(device, non_blocking=True)
                cond_true = genre_lut.to(device)[tgt]
                drop_mask = (torch.rand(tgt.shape[0], device=device) < COND_DROPOUT_P)
                cond = torch.where(drop_mask, torch.full_like(cond_true, NULL_INDEX), cond_true)
                opt.zero_grad()
                logits = model(seq, cond)
                loss = ce(logits, tgt)
                loss.backward()
                opt.step()
            nd, _ = evaluate(model, va_seq, va_tgt, va_cond_null, device)
            print(f"  epoch {ep} val NDCG@10 (unconditioned)={nd*100:.4f} "
                  f"({time.time()-t_ep:.0f}s) peak_rss={rss_bytes()/2**30:.2f}GiB "
                  f"peak_vram={torch.cuda.max_memory_allocated()/2**20:.0f}MiB", flush=True)
            if nd > best_ndcg:
                best_ndcg, bad = nd, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    print(f"  early stop at epoch {ep}", flush=True)
                    break
    finally:
        if watchdog is not None:
            watchdog.stop()

    peak_rss = rss_bytes()
    peak_vram = torch.cuda.max_memory_allocated()

    if dry_run:
        # rss_after_full_load is already full-scale (load_split has no lazy/sampled
        # path); only the increment above it (subsampled tensors + training-loop
        # working set) is genuinely variable-with-subsample_frac.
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

    _, unc_preds = evaluate(model, te_seq, te_tgt, te_cond_null, device, kmax=100, want_preds=True)
    _, ora_preds = evaluate(model, te_seq, te_tgt, te_cond_oracle, device, kmax=100, want_preds=True)

    te_tgt_np = te_tgt.numpy().reshape(-1, 1).astype(np.int64)
    with open(UNCOND_PKL, 'wb') as f:
        pickle.dump({'predictions': unc_preds.astype(np.int64), 'targets': te_tgt_np,
                     'fusion_mode': 'control_sasrec_unconditioned_NULL', 'dataset': 'm4a_onion'}, f)
    with open(ORACLE_PKL, 'wb') as f:
        pickle.dump({'predictions': ora_preds.astype(np.int64), 'targets': te_tgt_np,
                     'fusion_mode': 'control_sasrec_oracle_true_genre', 'dataset': 'm4a_onion'}, f)

    with open(TRAIN_META_JSON, 'w') as f:
        json.dump({
            'seed': SEED, 'hidden': HIDDEN, 'lr': LR, 'blocks': BLOCKS, 'heads': HEADS,
            'dropout': DROPOUT, 'cond_dropout_p': COND_DROPOUT_P, 'max_len': MAX_LEN,
            'n_genre_tokens': n_genre_tokens, 'n_items': n_items,
            'val_ndcg10_unconditioned_best': round(best_ndcg * 100, 4),
            'n_train': len(tr_tgt), 'n_val': len(va_tgt), 'n_test': len(te_tgt),
            'elapsed_sec': round(time.time() - t0, 1),
            'peak_rss_gib': peak_rss / 2**30, 'peak_vram_mib': peak_vram / 2**20,
        }, f, indent=2)
    print(f"Saved {CKPT_PATH}\nSaved {UNCOND_PKL}\nSaved {ORACLE_PKL}\nSaved {TRAIN_META_JSON}", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--dry-run-frac', type=float, default=0.01)
    args = ap.parse_args()
    run(args.dry_run, args.dry_run_frac)
