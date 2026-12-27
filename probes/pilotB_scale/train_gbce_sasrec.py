"""STEER_SCALE_DUAL_PILOT_HANDOFF.md §4 Stage B1: gBCE-SASRec on Amazon Beauty,
identical fixed budget/architecture to the P2-AMZ reference run
(probes/p2_amazon/train_sasrec_reference.py), loss swapped from full-softmax
CE to gSASRec's gBCE with sampled negatives (probes/pilotB_scale/gbce_loss.py,
verified against the public gSASRec repo's formula in verify_gbce_toy.py --
run that script and confirm ALL CHECKS PASSED before running this one).

ONE run (no LR grid): lr fixed at 0.001, the reference's own winning value,
per the handoff's "same budget/config discipline" (not a fresh search).
negs_per_pos=256, gbce_t=0.75 -- the paper's recommended defaults for large
catalogs (also the config used for the repo's best-performing shipped ml1m
checkpoint, t:0.75-negs:256).

Training-loop change from the reference: instead of full-catalog logits
`last @ item_emb.weight.t()` (the reference's CE approach), only the
positive + negs_per_pos sampled-negative item embeddings are gathered and
dot-producted with `last` -- this is what makes gBCE/negative-sampling
tractable on a 207,649-item catalog, and also means training never
materializes a (batch, n_items) logits tensor at all (stricter than even
the safety checklist requires, since eval's already-safe per-batch-topk
pattern is untouched and reused verbatim).

Usage:
    conda run -n posthoc-control python probes/pilotB_scale/train_gbce_sasrec.py --dry-run
    conda run -n posthoc-control python probes/pilotB_scale/train_gbce_sasrec.py
"""
import os
import sys
import json
import time
import pickle
import argparse

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from probes.p2_amazon.train_sasrec_reference import (  # noqa: E402
    SASRec, to_tensors, set_seed, check_gpu, evaluate, DATA_DIR,
    SEED, MAX_LEN, KS, MAX_EPOCHS, PATIENCE, BATCH, EVAL_BATCH, HIDDEN,
)
from probes.common_safety import rss_bytes, Watchdog, project_dry_run_exact  # noqa: E402
from gbce_loss import gbce_loss  # noqa: E402

LR = 1e-3          # reference's own winning value; ONE fixed config (handoff §4/§1)
NEGS_PER_POS = 256  # gSASRec paper's recommended default for large catalogs
GBCE_T = 0.75       # gSASRec paper's recommended default

OUT_DIR = os.path.join(REPO_ROOT, 'outputs')
OUT_PKL = os.path.join(OUT_DIR, 'amazon_beauty_gbce_sasrec_predictions.pkl')
OUT_JSON = os.path.join(OUT_DIR, 'amazon_beauty_gbce_sasrec_meta.json')
WATCHDOG_LOG = os.path.join(OUT_DIR, 'logs/pilotB_watchdog.jsonl')
DRYRUN_LOG = os.path.join(OUT_DIR, 'logs/pilotB_dryrun_projection.json')


def load_split(name):
    with open(os.path.join(DATA_DIR, f'{name}.pkl'), 'rb') as f:
        return pickle.load(f)


def run(dry_run: bool, subsample_frac: float = 0.01):
    check_gpu()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    set_seed(SEED)

    with open(os.path.join(DATA_DIR, 'meta.pkl'), 'rb') as f:
        n_items = pickle.load(f)['n_items']

    t0 = time.time()
    tr = load_split('train')
    va = load_split('val')
    te = load_split('test')
    rss_after_full_load = rss_bytes()  # same fixed/variable split reasoning as pilotA;
    # this loader also has no lazy/sampled path, so this checkpoint is full-scale
    # regardless of --dry-run.

    n_train_full, n_val_full, n_test_full = len(tr), len(va), len(te)
    if dry_run:
        # Subsample TRAIN only (the part whose tensor/DataLoader footprint actually
        # scales with row count); evaluate against the REAL full val/test so the
        # eval code path is exercised at its true production size -- eliminating
        # extrapolation uncertainty there entirely (see PREFLIGHT.md's note on why
        # a naive linear rescale of val/test was unsound).
        rng = np.random.RandomState(SEED)
        k = max(1, int(len(tr) * subsample_frac))
        idx = rng.choice(len(tr), size=k, replace=False)
        tr = [tr[i] for i in idx]
        print(f"[dry-run] subsampled train={len(tr)} ({subsample_frac:.1%}); "
              f"val={len(va)} test={len(te)} kept at FULL real size", flush=True)

    tr_seq, tr_tgt = to_tensors(tr)
    va_seq, va_tgt = to_tensors(va)
    te_seq, te_tgt = to_tensors(te)
    print(f"n_items={n_items} train={len(tr_tgt)} val={len(va_tgt)} test={len(te_tgt)} "
          f"device={device} negs_per_pos={NEGS_PER_POS} t={GBCE_T} "
          f"({time.time()-t0:.0f}s to load)", flush=True)

    model = SASRec(n_items, HIDDEN, 2, 2, 0.2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    ds = TensorDataset(tr_seq, tr_tgt)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=2,
                     pin_memory=(device == 'cuda'), persistent_workers=False, drop_last=False)

    max_epochs = 1 if dry_run else MAX_EPOCHS
    patience = 1 if dry_run else PATIENCE

    watchdog = None
    if not dry_run:
        watchdog = Watchdog(WATCHDOG_LOG).start()

    best_ndcg, best_state, bad = -1.0, None, 0
    try:
        for ep in range(max_epochs):
            model.train()
            t_ep = time.time()
            for seq, tgt in dl:
                seq = seq.to(device, non_blocking=True)
                tgt = tgt.to(device, non_blocking=True)
                B = seq.shape[0]
                last = model.encode(seq)[:, -1, :]
                pos_emb = model.item_emb(tgt)                                   # (B, hidden)
                neg_ids = torch.randint(1, n_items + 1, (B, NEGS_PER_POS), device=device)
                neg_emb = model.item_emb(neg_ids)                                # (B, negs, hidden)
                pos_logits = (last * pos_emb).sum(-1)                           # (B,)
                neg_logits = torch.einsum('bd,bnd->bn', last, neg_emb)          # (B, negs)
                loss, beta = gbce_loss(pos_logits, neg_logits, NEGS_PER_POS, n_items, GBCE_T)
                opt.zero_grad()
                loss.backward()
                opt.step()
            nd, _ = evaluate(model, va_seq, va_tgt, device)
            print(f"  epoch {ep} val NDCG@10={nd*100:.4f} beta={beta:.4f} "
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
        # Only the train seq/tgt tensors differ in size between this dry run and
        # the real run (val/test were already kept at full real size above).
        bytes_per_row = MAX_LEN * 8 + 8  # int64 seq[MAX_LEN] + int64 tgt scalar
        dry_variable = len(tr) * bytes_per_row
        full_variable = n_train_full * bytes_per_row
        proj = project_dry_run_exact(peak_rss, peak_vram, dry_variable, full_variable)
        os.makedirs(os.path.dirname(DRYRUN_LOG), exist_ok=True)
        with open(DRYRUN_LOG, 'w') as f:
            json.dump({
                'subsample_frac': subsample_frac,
                'n_train_dry': len(tr), 'n_train_full': n_train_full,
                'rss_after_full_data_load_bytes': rss_after_full_load,
                'measured_peak_rss_bytes': peak_rss,
                'measured_peak_vram_bytes': peak_vram,
                **proj,
            }, f, indent=2)
        print(f"[dry-run] projection written to {DRYRUN_LOG}: {proj}", flush=True)
        print(f"[dry-run] LAUNCH {'OK' if proj['launch_ok'] else 'BLOCKED'}", flush=True)
        return

    model.load_state_dict(best_state)
    _, preds = evaluate(model, te_seq, te_tgt, device, kmax=100, want_preds=True)

    with open(OUT_PKL, 'wb') as f:
        pickle.dump({
            'predictions': preds.astype(np.int64),
            'targets': te_tgt.numpy().reshape(-1, 1).astype(np.int64),
            'fusion_mode': 'gbce_sasrec_stage_b1',
            'dataset': 'amazon2023_beauty_personal_care',
            'best_cfg': {'hidden': HIDDEN, 'lr': LR, 'seed': SEED,
                         'negs_per_pos': NEGS_PER_POS, 'gbce_t': GBCE_T},
        }, f)
    with open(OUT_JSON, 'w') as f:
        json.dump({
            'label': 'Stage B1 gBCE-SASRec, same fixed budget/architecture as P2-AMZ reference',
            'best_cfg': {'hidden': HIDDEN, 'lr': LR, 'seed': SEED,
                         'negs_per_pos': NEGS_PER_POS, 'gbce_t': GBCE_T},
            'val_ndcg10_best': round(best_ndcg * 100, 4),
            'n_train': len(tr_tgt), 'n_val': len(va_tgt), 'n_test': len(te_tgt), 'n_items': n_items,
            'elapsed_sec': round(time.time() - t0, 1),
            'peak_rss_gib': peak_rss / 2**30, 'peak_vram_mib': peak_vram / 2**20,
        }, f, indent=2)
    print(f"Saved {OUT_PKL}\nSaved {OUT_JSON}", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--dry-run-frac', type=float, default=0.01)
    args = ap.parse_args()
    run(args.dry_run, args.dry_run_frac)
