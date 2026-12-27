"""Item 8 (Optional Multi-Seed): Train & Evaluate Control-Token SASRec (Placement A)
for additional seeds (seed=13, seed=42) matching control_t2's w1a_seed13 / w1a_seed42 plain backbones.

Faithful to probes/pilotA_steering/train_control_sasrec.py (same architecture, Adam lr=1e-3,
batch=512, cond_dropout_p=0.5, max_epochs=40, patience=10) + Gates A1, A2, A'2 (interpolation dial),
and Gate W1b (uncapped full-catalog re-ranker frontier against the paired same-seed plain SASRec).

Memory-friendly: frees raw pickle list right after tensor conversion (~2.5 GB RAM, ~1.1 GB VRAM),
so two seeds can safely run in parallel on RTX 5080.

Usage:
    python placementA_multiseed.py --seed 13
    python placementA_multiseed.py --seed 42
"""
import os
import sys
import gc
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from local_bootstrap import init_paths, json_default, REPO_ROOT, OUT_DIR

init_paths()

sys.path.insert(0, os.path.join(REPO_ROOT, "probes", "pilotA_steering"))
sys.path.insert(0, os.path.join(REPO_ROOT, "thesis_phase1", "w1_baselines"))

from legacy_io.loaders import load_split, load_meta
from train_control_sasrec import (
    ControlSASRec, load_genre_lookup, to_tensors, evaluate,
    NULL_INDEX, HIDDEN, LR, BLOCKS, HEADS, DROPOUT, MAX_LEN,
    COND_DROPOUT_P, MAX_EPOCHS, PATIENCE, BATCH, EVAL_BATCH,
)
from train_plain_sasrec import SASRec as PlainSASRec

PANEL_GENRES = [
    "pop", "indie rock", "electronic", "alternative rock",
    "singer-songwriter", "hard rock", "soul", "indie pop",
    "punk", "synthpop",
]
ALPHA_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0]
LAMBDA_GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.6, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0]
KTOP = 10


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


@torch.no_grad()
def eval_hr5_hr10(model, seq_all, tgt_all, cond_all, device):
    model.eval()
    n = seq_all.shape[0]
    h5 = 0.0
    h10 = 0.0
    for i in range(0, n, EVAL_BATCH):
        seq = seq_all[i:i + EVAL_BATCH].to(device)
        tgt = tgt_all[i:i + EVAL_BATCH].to(device)
        cond = cond_all[i:i + EVAL_BATCH].to(device)
        logits = model(seq, cond)
        logits[:, 0] = -1e30
        top10 = torch.topk(logits, 10, dim=-1).indices
        h10 += float((top10 == tgt.unsqueeze(1)).any(1).float().sum().item())
        h5 += float((top10[:, :5] == tgt.unsqueeze(1)).any(1).float().sum().item())
    return (h5 / n) * 100.0, (h10 / n) * 100.0


@torch.no_grad()
def eval_uncapped_frontier(control_model, plain_model, te_seq, te_tgt, genre_lut, name2idx, device):
    """Exact full-catalog evaluation of alpha-interpolation frontier vs uncapped lambda re-ranker."""
    control_model.eval()
    plain_model.eval()
    n = te_seq.shape[0]
    genre_lut_gpu = genre_lut.to(device)

    alpha_sat = {g: np.zeros(len(ALPHA_GRID)) for g in PANEL_GENRES}
    alpha_hr10 = {g: np.zeros(len(ALPHA_GRID)) for g in PANEL_GENRES}
    lam_sat = {g: np.zeros(len(LAMBDA_GRID)) for g in PANEL_GENRES}
    lam_hr10 = {g: np.zeros(len(LAMBDA_GRID)) for g in PANEL_GENRES}

    for i in range(0, n, EVAL_BATCH):
        seq = te_seq[i:i + EVAL_BATCH].to(device)
        tgt = te_tgt[i:i + EVAL_BATCH].to(device)
        tgt_u = tgt.unsqueeze(1)
        bsz = seq.shape[0]

        # Encode once for control model (fast: reuse h[:, -1, :])
        h_ctrl = control_model.encode(seq)[:, -1, :]
        z_null = (h_ctrl + control_model.genre_emb.weight[NULL_INDEX]) @ control_model.item_emb.weight.t()
        z_null[:, 0] = -1e30

        # Plain SASRec logits
        z_plain = plain_model(seq)
        z_plain[:, 0] = -1e30

        for g in PANEL_GENRES:
            gi = name2idx[g]
            is_g = (genre_lut_gpu == gi)

            # Conditioned logits for genre g
            z_cond = (h_ctrl + control_model.genre_emb.weight[gi]) @ control_model.item_emb.weight.t()
            z_cond[:, 0] = -1e30

            # Alpha interpolation frontier (exact full-catalog!)
            for ai, a in enumerate(ALPHA_GRID):
                za = z_null if a == 0.0 else (z_cond if a == 1.0 else (1.0 - a) * z_null + a * z_cond)
                tp = torch.topk(za, KTOP, dim=1).indices
                alpha_sat[g][ai] += float(is_g[tp].float().mean(1).sum().item())
                alpha_hr10[g][ai] += float((tp == tgt_u).any(1).float().sum().item())

            # Uncapped lambda re-ranker over paired independent plain SASRec
            g_float = is_g.float()
            for li, lam in enumerate(LAMBDA_GRID):
                zl = z_plain if lam == 0.0 else z_plain + float(lam) * g_float
                tp = torch.topk(zl, KTOP, dim=1).indices
                lam_sat[g][li] += float(is_g[tp].float().mean(1).sum().item())
                lam_hr10[g][li] += float((tp == tgt_u).any(1).float().sum().item())

        del h_ctrl, z_null, z_plain

    mean_a_sat = np.mean([alpha_sat[g] / n * 100.0 for g in PANEL_GENRES], axis=0)
    mean_a_hr = np.mean([alpha_hr10[g] / n * 100.0 for g in PANEL_GENRES], axis=0)
    mean_l_sat = np.mean([lam_sat[g] / n * 100.0 for g in PANEL_GENRES], axis=0)
    mean_l_hr = np.mean([lam_hr10[g] / n * 100.0 for g in PANEL_GENRES], axis=0)

    # Check if alpha-frontier EVER beats linearly interpolated uncapped lambda-frontier over overlapping range
    # Sort lambda curve by satisfaction
    order = np.argsort(mean_l_sat)
    ls_sorted = mean_l_sat[order]
    lh_sorted = mean_l_hr[order]
    lo_ov = max(mean_a_sat.min(), ls_sorted.min())
    hi_ov = min(mean_a_sat.max(), ls_sorted.max())
    alpha_minus_lam = []
    for s_a, h_a in zip(mean_a_sat, mean_a_hr):
        if lo_ov <= s_a <= hi_ov:
            h_l = float(np.interp(s_a, ls_sorted, lh_sorted))
            alpha_minus_lam.append({"sat_pct": float(s_a), "alpha_hr10_pct": float(h_a),
                                    "reranker_interp_hr10_pct": h_l, "diff_pp": float(h_a - h_l)})

    # Spearman monotonicity across genres + max adjacent step
    from scipy.stats import spearmanr
    spearmans = {g: float(spearmanr(ALPHA_GRID, alpha_sat[g] / n).statistic) for g in PANEL_GENRES}
    max_step_pp = float(np.max(np.diff(mean_a_sat)))
    mid_idx = int(np.argmin(np.abs(mean_a_sat - 50.0)))
    mid_retention_pct = float(100.0 * mean_a_hr[mid_idx] / mean_a_hr[0])

    return {
        "alpha_grid": ALPHA_GRID,
        "alpha_mean_sat_pct": mean_a_sat.tolist(),
        "alpha_mean_hr10_pct": mean_a_hr.tolist(),
        "lambda_grid": LAMBDA_GRID,
        "reranker_mean_sat_pct": mean_l_sat.tolist(),
        "reranker_mean_hr10_pct": mean_l_hr.tolist(),
        "spearman_by_genre": spearmans,
        "all_10_genres_monotone": all(v >= 0.999 for v in spearmans.values()),
        "max_adjacent_step_pp": max_step_pp,
        "mid_travel_sat_pct": float(mean_a_sat[mid_idx]),
        "mid_travel_retention_pct": mid_retention_pct,
        "overlap_comparison": alpha_minus_lam,
        "n_alpha_wins_in_overlap": sum(1 for r in alpha_minus_lam if r["diff_pp"] > 0),
        "max_alpha_minus_reranker_pp": float(max(r["diff_pp"] for r in alpha_minus_lam)) if alpha_minus_lam else None,
        "w1b_dominance_verdict": "PASS" if any(r["diff_pp"] > 0 for r in alpha_minus_lam) else "FAIL",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    seed = args.seed
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(seed)
    t0 = time.time()

    meta = load_meta()
    n_items = meta["n_items"]
    genre_lut, vocab = load_genre_lookup(n_items)
    name2idx = {name: i for i, name in enumerate(vocab)}
    n_genre_tokens = len(vocab)

    print(f"[PlacementA seed={seed}] Loading splits ...", flush=True)
    tr = load_split("train")
    tr_seq, tr_tgt = to_tensors(tr)
    del tr
    gc.collect()
    va = load_split("val")
    va_seq, va_tgt = to_tensors(va)
    del va
    te = load_split("test")
    te_seq, te_tgt = to_tensors(te)
    del te
    gc.collect()
    print(f"[PlacementA seed={seed}] Loaded train={len(tr_tgt)} val={len(va_tgt)} test={len(te_tgt)} ({time.time()-t0:.1f}s)", flush=True)

    va_cond_null = torch.full_like(va_tgt, NULL_INDEX)
    te_cond_null = torch.full_like(te_tgt, NULL_INDEX)
    te_cond_oracle = genre_lut[te_tgt]

    ckpt_path = os.path.join(OUT_DIR, f"placementA_control_sasrec_seed{seed}.pt")
    model = ControlSASRec(n_items, n_genre_tokens).to(device)
    genre_lut_gpu = genre_lut.to(device)

    if os.path.exists(ckpt_path):
        print(f"[PlacementA seed={seed}] Loading existing checkpoint {ckpt_path}", flush=True)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        best_ndcg = evaluate(model, va_seq, va_tgt, va_cond_null, device)[0]
        epochs_run = -1
    else:
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        ce = nn.CrossEntropyLoss(ignore_index=0)
        ds = TensorDataset(tr_seq, tr_tgt)
        dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=0, pin_memory=True)

        best_ndcg, best_state, bad = -1.0, None, 0
        epochs_run = 0
        for ep in range(MAX_EPOCHS):
            model.train()
            t_ep = time.time()
            for seq, tgt in dl:
                seq = seq.to(device, non_blocking=True)
                tgt = tgt.to(device, non_blocking=True)
                cond_true = genre_lut_gpu[tgt]
                drop_mask = (torch.rand(tgt.shape[0], device=device) < COND_DROPOUT_P)
                cond = torch.where(drop_mask, torch.full_like(cond_true, NULL_INDEX), cond_true)
                opt.zero_grad()
                logits = model(seq, cond)
                loss = ce(logits, tgt)
                loss.backward()
                opt.step()
            nd, _ = evaluate(model, va_seq, va_tgt, va_cond_null, device)
            epochs_run = ep + 1
            print(
                f"  [seed={seed}] ep {ep:02d} val NDCG@10={nd*100:.4f}% ({time.time()-t_ep:.1f}s) "
                f"vram={torch.cuda.max_memory_allocated()/2**20:.0f}MiB",
                flush=True,
            )
            if nd > best_ndcg:
                best_ndcg, bad = nd, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    print(f"  [seed={seed}] early stop at epoch {ep}", flush=True)
                    break

        model.load_state_dict(best_state)
        torch.save(best_state, ckpt_path)

    # Evaluate Gates A1 (unconditioned), A2 (oracle), A'2 (dial), and W1b (vs paired plain SASRec)
    unc_hr5, unc_hr10 = eval_hr5_hr10(model, te_seq, te_tgt, te_cond_null, device)
    ora_hr5, ora_hr10 = eval_hr5_hr10(model, te_seq, te_tgt, te_cond_oracle, device)

    # Load paired plain SASRec for this seed!
    if seed == 1997:
        plain_ckpt = os.path.join(REPO_ROOT, "outputs/w1a_plain_sasrec_best_state.pt")
    else:
        plain_ckpt = os.path.join(REPO_ROOT, f"control_t2/outputs/w1a_seed{seed}_best_state.pt")
    plain_model = PlainSASRec(n_items).to(device)
    plain_model.load_state_dict(torch.load(plain_ckpt, map_location=device))
    plain_model.eval()
    # Plain unconditioned HR@5/HR@10
    p_h5, p_h10 = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(te_seq), EVAL_BATCH):
            lg = plain_model(te_seq[i:i + EVAL_BATCH].to(device))
            lg[:, 0] = -1e30
            tp = torch.topk(lg, 10, dim=-1).indices
            tu = te_tgt[i:i + EVAL_BATCH].to(device).unsqueeze(1)
            p_h10 += float((tp == tu).any(1).float().sum().item())
            p_h5 += float((tp[:, :5] == tu).any(1).float().sum().item())
    plain_hr5 = (p_h5 / len(te_seq)) * 100.0
    plain_hr10 = (p_h10 / len(te_seq)) * 100.0

    frontier = eval_uncapped_frontier(model, plain_model, te_seq, te_tgt, genre_lut, name2idx, device)

    res = {
        "seed": seed,
        "epochs_run": epochs_run,
        "val_ndcg10_unconditioned_best_pct": float(best_ndcg * 100.0),
        "plain_sasrec_hr5_pct": plain_hr5,
        "plain_sasrec_hr10_pct": plain_hr10,
        "gate_A1_unconditioned_hr5_pct": unc_hr5,
        "gate_A1_diff_vs_plain_pp": unc_hr5 - plain_hr5,
        "gate_A1_pass": abs(unc_hr5 - plain_hr5) <= 1.0,
        "gate_A2_oracle_hr5_pct": ora_hr5,
        "gate_A2_gain_pp": ora_hr5 - unc_hr5,
        "gate_A2_pass": (ora_hr5 - unc_hr5) >= 5.0,
        "frontier_w1b": frontier,
        "elapsed_sec": time.time() - t0,
        "peak_vram_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    out_path = os.path.join(OUT_DIR, f"placementA_seed{seed}_results.json")
    json.dump(res, open(out_path, "w"), indent=2, default=json_default)
    print(f"[PlacementA seed={seed}] DONE in {res['elapsed_sec']:.1f}s -> {out_path}", flush=True)
    print(
        f"  A1 unc_HR5={unc_hr5:.2f}% (plain {plain_hr5:.2f}%, diff={unc_hr5-plain_hr5:+.2f}pp) | "
        f"A2 oracle_HR5={ora_hr5:.2f}% (+{ora_hr5-unc_hr5:.2f}pp) | "
        f"W1b verdict={frontier['w1b_dominance_verdict']} (wins={frontier['n_alpha_wins_in_overlap']}, "
        f"max_diff={frontier['max_alpha_minus_reranker_pp']:+.2f}pp)",
        flush=True,
    )


if __name__ == "__main__":
    main()
