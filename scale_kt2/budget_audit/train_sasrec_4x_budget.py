"""SCALE-KT2 budget audit (T3): is the Amazon Beauty popularity gap a budget
artifact? Trains the ALREADY-SELECTED reference SASRec config (hidden=128,
lr=1e-3, seed=1997 -- probes/p2_amazon/train_sasrec_reference.py's best_cfg,
NOT a fresh LR grid search: "the reference SASRec config once") at 4x the
SCALE-KT epoch CAP: MAX_EPOCHS=160 (vs. the original 40), PATIENCE=10
UNCHANGED ("same everything else"). This is a meaningful extension, not a
vacuous one: the gBCE/logQ training logs (outputs/logs/pilotB{,2}_train_
stdout.log) show BOTH variants ran the full original 40-epoch cap without
early stopping ever firing (val NDCG@10 wandered in a ~0.057-0.061 noise
band from epoch ~20 onward, occasionally resetting patience via tiny new
bests) -- patience was never the binding constraint, the epoch CAP was.
Raising the cap with patience unchanged genuinely tests more epochs, not
more patience.

Architecture/data/everything else UNCHANGED from probes/p2_amazon/
train_sasrec_reference.py: 2 blocks, 2 heads, dropout 0.2, MAX_LEN=50, tied
output weights, full-softmax CE, Adam, batch=512/eval_batch=1024, Amazon
Beauty_and_Personal_Care (207,649 items, 4,435,713 train / 729,576 val /
729,576 test).

Checkpoint discipline (CONTROL_T1_HANDOFF.md-inherited §0.5, ported from
thesis_phase1/w1_baselines/train_plain_sasrec.py's resume-ckpt pattern):
saves {epoch, model, optimizer, best_ndcg, best_state, bad} every 5 epochs
AND whenever val NDCG@10 improves. Re-invocation resumes from the last saved
epoch instead of restarting; idempotent (exits immediately if already done).

Per-epoch logging (val NDCG@10 for early-stop decisions, val HR@10 for the
motivating curve -- "log val metrics every epoch so the verdict is a curve,
not an endpoint"). Every 5 epochs (checkpoint cadence), ALSO runs a full TEST
HR@10 pass (cheap: eval-only forward pass is ~8% the cost of one training
epoch, ~713 batches vs. ~8,659) so the pre-registered fork ("HR@10 >= 2x
popularity at ANY checkpoint") can be checked against the TEST population --
the SAME population the historical popularity baseline (0.8839% HR@10,
threshold 1.7678%, outputs/pilotB_gateB1_results.json) was measured on, for a
directly comparable number, not a VAL proxy.

Usage:
    conda run -n posthoc-control python scale_kt2/budget_audit/train_sasrec_4x_budget.py --dry-run
    conda run -n posthoc-control python scale_kt2/budget_audit/train_sasrec_4x_budget.py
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

from probes.common_safety import (  # noqa: E402
    check_gpu_idle, rss_bytes, Watchdog, project_dry_run_exact, TOTAL_RAM_BYTES, TOTAL_VRAM_BYTES,
)

SEED = 1997
MAX_LEN = 50
KS = [5, 10, 20]
ORIGINAL_MAX_EPOCHS = 40
BUDGET_MULT = 4
MAX_EPOCHS = ORIGINAL_MAX_EPOCHS * BUDGET_MULT  # 160
PATIENCE = 10  # UNCHANGED per "same everything else"
BATCH = 512
EVAL_BATCH = 1024
HIDDEN = 128
LR = 1e-3          # the already-selected best_cfg; no grid this run ("once")
BLOCKS, HEADS, DROPOUT = 2, 2, 0.2
CKPT_EVERY = 5

POPULARITY_HR10_TEST = 0.8839  # outputs/pilotB_gateB1_results.json, TEST population
FORK_THRESHOLD_HR10 = 2.0 * POPULARITY_HR10_TEST  # 1.7678, matches the pre-registered SCALE-KT bar

DATA_DIR = os.path.join(REPO_ROOT, 'data/amazon2023_processed/beauty_personal_care')
OUT_DIR = os.path.join(REPO_ROOT, 'scale_kt2', 'outputs')
CKPT_PATH = os.path.join(OUT_DIR, 'amazon_beauty_4xbudget_sasrec_best_state.pt')
RESUME_CKPT_PATH = os.path.join(OUT_DIR, 'amazon_beauty_4xbudget_resume_ckpt.pt')
TEST_PKL = os.path.join(OUT_DIR, 'amazon_beauty_4xbudget_test_predictions.pkl')
TRAIN_META_JSON = os.path.join(OUT_DIR, 'amazon_beauty_4xbudget_train_meta.json')
CURVE_JSONL = os.path.join(OUT_DIR, 'amazon_beauty_4xbudget_epoch_curve.jsonl')
WATCHDOG_LOG = os.path.join(OUT_DIR, 'logs/4xbudget_watchdog.jsonl')
DRYRUN_LOG = os.path.join(OUT_DIR, 'logs/4xbudget_dryrun_projection.json')


def set_seed(s=SEED):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load_split(name):
    with open(os.path.join(DATA_DIR, f'{name}.pkl'), 'rb') as f:
        return pickle.load(f)


def to_tensors(split):
    seq = torch.tensor(np.stack([s['item_seq'] for s in split]), dtype=torch.long)
    tgt = torch.tensor(np.array([int(s['target'][0]) for s in split]), dtype=torch.long)
    return seq, tgt


class SASRec(nn.Module):
    """Ported unchanged from probes/p2_amazon/train_sasrec_reference.py:SASRec."""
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
    """Per-batch logits -> topk on GPU -> indices to CPU -> logits discarded."""
    model.eval()
    n = seq_all.shape[0]
    ndcg_sum, hr10_sum, all_top = 0.0, 0.0, []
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
        hr10 = (pos <= 10).float()
        ndcg_sum += nd.sum().item()
        hr10_sum += hr10.sum().item()
        if want_preds:
            all_top.append(topk.cpu())
        del logits
    ndcg10 = ndcg_sum / n
    hr10 = hr10_sum / n
    preds = torch.cat(all_top, 0).numpy() if want_preds else None
    return ndcg10, hr10, preds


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


def append_curve_row(row):
    os.makedirs(os.path.dirname(CURVE_JSONL), exist_ok=True)
    with open(CURVE_JSONL, 'a') as f:
        f.write(json.dumps(row) + '\n')


def run(dry_run: bool, subsample_frac: float = 0.01):
    if not dry_run and os.path.exists(TEST_PKL) and os.path.exists(TRAIN_META_JSON):
        print(f"[idempotent] {TEST_PKL} and {TRAIN_META_JSON} already exist -- "
              f"4x-budget run already completed, nothing to do. Delete them to force a rerun.", flush=True)
        return

    check_gpu_idle('SCALE-KT2 T3 4x-budget pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    set_seed(SEED)

    with open(os.path.join(DATA_DIR, 'meta.pkl'), 'rb') as f:
        n_items = pickle.load(f)['n_items']
    print(f"n_items={n_items} device={device} MAX_EPOCHS={MAX_EPOCHS} "
          f"(original={ORIGINAL_MAX_EPOCHS} x {BUDGET_MULT}) PATIENCE={PATIENCE}", flush=True)

    t0 = time.time()
    tr = load_split('train')
    va = load_split('val')
    te = load_split('test')
    rss_after_full_load = rss_bytes()
    n_train_full, n_val_full, n_test_full = len(tr), len(va), len(te)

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
            print(f"[resume] checkpoint already marked done (best_ndcg="
                  f"{resumed['best_ndcg']*100:.4f}) but outputs missing -- "
                  f"re-running eval+save only.", flush=True)
            model.load_state_dict(resumed['best_state'])
            best_ndcg, best_state = resumed['best_ndcg'], resumed['best_state']
            start_ep = max_epochs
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

    fork_crossed_epoch = None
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
            val_nd, val_hr10, _ = evaluate(model, va_seq, va_tgt, device)

            test_hr10 = None
            is_ckpt_epoch = ((ep + 1) % CKPT_EVERY == 0) or (ep == max_epochs - 1)
            if is_ckpt_epoch and not dry_run:
                _, test_hr10, _ = evaluate(model, te_seq, te_tgt, device)
                if test_hr10 * 100 >= FORK_THRESHOLD_HR10 and fork_crossed_epoch is None:
                    fork_crossed_epoch = ep

            row = {'epoch': ep, 'val_ndcg10_pct': round(val_nd * 100, 4),
                   'val_hr10_pct': round(val_hr10 * 100, 4),
                   'test_hr10_pct': (round(test_hr10 * 100, 4) if test_hr10 is not None else None),
                   'is_checkpoint_epoch': is_ckpt_epoch, 'elapsed_sec': round(time.time() - t_ep, 1),
                   'peak_rss_gib': round(rss_bytes() / 2**30, 2),
                   'peak_vram_mib': round(torch.cuda.max_memory_allocated() / 2**20, 0)}
            if not dry_run:
                append_curve_row(row)
            print(f"  epoch {ep} val NDCG@10={val_nd*100:.4f} val HR@10={val_hr10*100:.4f}"
                  + (f" TEST HR@10={test_hr10*100:.4f} (fork threshold={FORK_THRESHOLD_HR10:.4f})"
                     if test_hr10 is not None else "")
                  + f" ({time.time()-t_ep:.0f}s) peak_rss={row['peak_rss_gib']:.2f}GiB "
                    f"peak_vram={row['peak_vram_mib']:.0f}MiB", flush=True)

            improved = val_nd > best_ndcg
            if improved:
                best_ndcg, bad = val_nd, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if not dry_run and (improved or is_ckpt_epoch):
                save_resume_state(ep, model, opt, best_ndcg, best_state, bad, done=False)
            if bad >= patience:
                print(f"  early stop at epoch {ep} (patience={patience} exhausted)", flush=True)
                break
    finally:
        if watchdog is not None:
            watchdog.stop()

    peak_rss = rss_bytes()
    peak_vram = torch.cuda.max_memory_allocated()

    if dry_run:
        # EXACT-formula projection (probes/pilotB_scale/train_gbce_sasrec.py's own
        # precedent for this same dataset): load_split ALWAYS loads the full pickle
        # regardless of subsample_frac (rss_after_full_load already reflects true
        # full-scale data-loading cost, captured as fixed overhead), so the only
        # genuinely row-count-proportional tensors are tr/va/te_seq+tgt. A naive
        # linear rescale of the (small, noisy) measured dry-run/full-run RSS delta
        # by 1/subsample_frac produces a wild overestimate here (measured: 65.7GB
        # projected vs. the empirically-observed ~14.3GB peak_rss_gib that gBCE/logQ
        # actually used at full scale on this identical dataset/architecture,
        # outputs/amazon_beauty_{gbce,logq}_sasrec_meta.json) -- exactly the
        # documented pitfall in common_safety.project_dry_run_exact's own docstring.
        bytes_per_row = MAX_LEN * 8 + 8  # int64 seq[MAX_LEN] + int64 tgt scalar
        dry_variable = len(tr) * bytes_per_row + len(va) * bytes_per_row + len(te) * bytes_per_row
        full_variable = n_train_full * bytes_per_row + n_val_full * bytes_per_row + n_test_full * bytes_per_row
        proj = project_dry_run_exact(peak_rss, peak_vram, dry_variable, full_variable)
        os.makedirs(os.path.dirname(DRYRUN_LOG), exist_ok=True)
        with open(DRYRUN_LOG, 'w') as f:
            json.dump({
                'subsample_frac': subsample_frac,
                'n_train_dry': len(tr), 'n_train_full': n_train_full,
                'n_val_dry': len(va), 'n_val_full': n_val_full,
                'n_test_dry': len(te), 'n_test_full': n_test_full,
                'rss_after_full_data_load_bytes': rss_after_full_load,
                'measured_peak_rss_bytes': peak_rss,
                'measured_peak_vram_bytes': peak_vram,
                'total_ram_bytes': TOTAL_RAM_BYTES,
                'total_vram_bytes': TOTAL_VRAM_BYTES,
                'empirical_precedent_peak_rss_gib_gbce': 14.35, 'empirical_precedent_peak_rss_gib_logq': 14.32,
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

    final_ndcg, final_test_hr10, te_preds = evaluate(model, te_seq, te_tgt, device, kmax=100, want_preds=True)

    te_tgt_np = te_tgt.numpy().reshape(-1, 1).astype(np.int64)
    with open(TEST_PKL, 'wb') as f:
        pickle.dump({'predictions': te_preds.astype(np.int64), 'targets': te_tgt_np,
                     'fusion_mode': 'sasrec_reference_4x_budget', 'dataset': 'amazon2023_beauty_personal_care',
                     'best_cfg': {'hidden': HIDDEN, 'lr': LR, 'seed': SEED}}, f)

    fork_verdict = ('BUDGET_ARTIFACT' if fork_crossed_epoch is not None
                     else 'OPEN_PROBLEM_HARDENED')
    with open(TRAIN_META_JSON, 'w') as f:
        json.dump({
            'label': '4x-epoch-budget audit (SCALE-KT2 T3): same reference config as '
                     'probes/p2_amazon/train_sasrec_reference.py best_cfg, MAX_EPOCHS=160 '
                     '(4x the original 40), PATIENCE=10 unchanged',
            'best_cfg': {'hidden': HIDDEN, 'lr': LR, 'seed': SEED},
            'original_max_epochs': ORIGINAL_MAX_EPOCHS, 'budget_mult': BUDGET_MULT,
            'max_epochs_this_run': MAX_EPOCHS, 'patience': PATIENCE,
            'val_ndcg10_best': round(best_ndcg * 100, 4),
            'final_test_HR10_pct': round(final_test_hr10 * 100, 4),
            'final_test_NDCG10_pct': round(final_ndcg * 100, 4),
            'popularity_HR10_test_pct': POPULARITY_HR10_TEST,
            'fork_threshold_2x_popularity_pct': FORK_THRESHOLD_HR10,
            'fork_crossed_at_epoch': fork_crossed_epoch,
            'fork_verdict': fork_verdict,
            'n_train': len(tr_tgt), 'n_val': len(va_tgt), 'n_test': len(te_tgt), 'n_items': n_items,
            'elapsed_sec': round(time.time() - t0, 1),
            'peak_rss_gib': peak_rss / 2**30, 'peak_vram_mib': peak_vram / 2**20,
        }, f, indent=2)
    print(f"Saved {CKPT_PATH}\nSaved {TEST_PKL}\nSaved {TRAIN_META_JSON}\nSaved {CURVE_JSONL}", flush=True)
    print(f"FORK VERDICT: {fork_verdict} (crossed at epoch {fork_crossed_epoch})", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--dry-run-frac', type=float, default=0.01)
    args = ap.parse_args()
    run(args.dry_run, args.dry_run_frac)
