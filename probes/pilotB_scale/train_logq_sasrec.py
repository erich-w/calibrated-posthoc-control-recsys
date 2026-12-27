"""STEER_SCALE_DUAL_PILOT_HANDOFF.md §4 Stage B2: sampled softmax + logQ
correction on Amazon Beauty, identical fixed budget/architecture to the P2-AMZ
reference and Stage B1's gBCE run. Only run if Gate B1 says the direction is
still alive (gap persists) -- confirmed: outputs/pilotB_gateB1_results.json,
gbce HR@10=0.1527% vs 2x-popularity bar 1.7678%.

logQ correction (Yi et al. 2019, "Sampling-Bias-Corrected Neural Modeling for
Large Corpus Item Recommendations", RecSys 2019 -- formula verified via
websearch against the paper's own description 2026-07-16, not reconstructed
purely from memory): s_c(i,j) = s(i,j) - log(p_j), where p_j is item j's
sampling probability. Distinct correction from gBCE: gBCE calibrates for a
FIXED, uniform negative-sampling RATE (alpha=k/(n-1)); logQ corrects for a
NON-UNIFORM (popularity-skewed) negative-sampling DISTRIBUTION. Here,
negatives are sampled proportional to training-target popularity (Q =
empirical training-target frequency, Laplace-smoothed) rather than uniformly
(the B1/gBCE choice) -- this is what makes the correction necessary and
meaningful; sampling uniformly and then "correcting" for a uniform
distribution would be a no-op (log(1/(n-1)) is a constant shift, cancels in
softmax). Loss: standard multi-class cross-entropy over
[corrected_positive_logit, corrected_negative_logits...], target class = 0.

Usage:
    conda run -n posthoc-control python probes/pilotB_scale/train_logq_sasrec.py --dry-run
    conda run -n posthoc-control python probes/pilotB_scale/train_logq_sasrec.py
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from probes.p2_amazon.train_sasrec_reference import (  # noqa: E402
    SASRec, to_tensors, set_seed, check_gpu, evaluate, DATA_DIR,
    SEED, MAX_LEN, KS, MAX_EPOCHS, PATIENCE, BATCH, EVAL_BATCH, HIDDEN,
)
from probes.common_safety import rss_bytes, Watchdog, project_dry_run_exact  # noqa: E402

LR = 1e-3
NEGS_PER_POS = 256   # same as B1, for a fair "same budget" comparison
LAPLACE_ALPHA = 1.0  # smoothing count added to every item before normalizing Q

OUT_DIR = os.path.join(REPO_ROOT, 'outputs')
OUT_PKL = os.path.join(OUT_DIR, 'amazon_beauty_logq_sasrec_predictions.pkl')
OUT_JSON = os.path.join(OUT_DIR, 'amazon_beauty_logq_sasrec_meta.json')
WATCHDOG_LOG = os.path.join(OUT_DIR, 'logs/pilotB2_watchdog.jsonl')
DRYRUN_LOG = os.path.join(OUT_DIR, 'logs/pilotB2_dryrun_projection.json')


def load_split(name):
    with open(os.path.join(DATA_DIR, f'{name}.pkl'), 'rb') as f:
        return pickle.load(f)


def build_sampling_dist(train_tgt, n_items):
    """Q over item ids 1..n_items, from training-target frequency, Laplace-smoothed."""
    counts = np.full(n_items + 1, LAPLACE_ALPHA, dtype=np.float64)  # index 0 unused (pad)
    idx, c = np.unique(train_tgt.numpy(), return_counts=True)
    counts[idx] += c
    counts[0] = 0.0  # never sample the pad index
    q = counts / counts.sum()
    return torch.tensor(q, dtype=torch.float64)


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
    rss_after_full_load = rss_bytes()

    n_train_full, n_val_full, n_test_full = len(tr), len(va), len(te)
    if dry_run:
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
          f"device={device} negs_per_pos={NEGS_PER_POS} ({time.time()-t0:.0f}s to load)", flush=True)

    q_dist = build_sampling_dist(tr_tgt, n_items).to(device)  # (n_items+1,) float64
    log_q = torch.log(q_dist).float()  # (n_items+1,)
    # torch.multinomial requires float32/64 probs on the sampling device; keep a
    # float32 copy for the multinomial call itself (numerical precision here is
    # not sensitive -- only used for sampling, not for the logQ correction values,
    # which use full-precision log_q above computed from the float64 q_dist).
    q_dist_f32 = q_dist.float()

    model = SASRec(n_items, HIDDEN, 2, 2, 0.2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    ce = nn.CrossEntropyLoss()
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
                pos_emb = model.item_emb(tgt)
                neg_ids = torch.multinomial(q_dist_f32, B * NEGS_PER_POS, replacement=True).view(B, NEGS_PER_POS)
                neg_emb = model.item_emb(neg_ids)
                pos_logits = (last * pos_emb).sum(-1)                          # (B,)
                neg_logits = torch.einsum('bd,bnd->bn', last, neg_emb)         # (B, negs)
                pos_logits_c = pos_logits - log_q[tgt]
                neg_logits_c = neg_logits - log_q[neg_ids]
                logits = torch.cat([pos_logits_c.unsqueeze(1), neg_logits_c], dim=1)  # (B, 1+negs)
                target = torch.zeros(B, dtype=torch.long, device=device)  # positive always class 0
                loss = ce(logits, target)
                opt.zero_grad()
                loss.backward()
                opt.step()
            nd, _ = evaluate(model, va_seq, va_tgt, device)
            print(f"  epoch {ep} val NDCG@10={nd*100:.4f} "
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
        bytes_per_row = MAX_LEN * 8 + 8
        dry_variable = len(tr) * bytes_per_row
        full_variable = n_train_full * bytes_per_row
        proj = project_dry_run_exact(peak_rss, peak_vram, dry_variable, full_variable)
        os.makedirs(os.path.dirname(DRYRUN_LOG), exist_ok=True)
        with open(DRYRUN_LOG, 'w') as f:
            json.dump({
                'subsample_frac': subsample_frac, 'n_train_dry': len(tr), 'n_train_full': n_train_full,
                'rss_after_full_data_load_bytes': rss_after_full_load,
                'measured_peak_rss_bytes': peak_rss, 'measured_peak_vram_bytes': peak_vram,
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
            'fusion_mode': 'logq_sampled_softmax_sasrec_stage_b2',
            'dataset': 'amazon2023_beauty_personal_care',
            'best_cfg': {'hidden': HIDDEN, 'lr': LR, 'seed': SEED, 'negs_per_pos': NEGS_PER_POS,
                         'laplace_alpha': LAPLACE_ALPHA},
        }, f)
    with open(OUT_JSON, 'w') as f:
        json.dump({
            'label': 'Stage B2 sampled-softmax+logQ SASRec, same fixed budget/architecture as reference',
            'best_cfg': {'hidden': HIDDEN, 'lr': LR, 'seed': SEED, 'negs_per_pos': NEGS_PER_POS,
                         'laplace_alpha': LAPLACE_ALPHA},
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
