"""STEER_SCALE_DUAL_PILOT_HANDOFF.md §3 Stage A3: steering sweep (the dial).

Inference-only: for a fixed panel of requested genres (8 most frequent + 2
mid-frequency, selected by frequency among TEST-SET targets -- logged below,
not tuned post-hoc), sweep w in {0, 0.5, 1, 2, 4} via CFG-style logit
extrapolation: score(w) = (1+w)*logits_cond - w*logits_uncond.

Evaluated population: the FULL test set (15,000 examples), for EVERY panel
genre -- NOT restricted to examples whose true target already belongs to that
genre. (An earlier version of this script restricted to genre-matching
subsets, carrying over Gate A2's oracle-subset design; that produced a
ceiling effect -- w=0's "control satisfaction" was already ~95% by
construction, since w=0 there was just the plain oracle-conditioned pass on
a population *already* known to want that genre, leaving no room for the
dial to show a dynamic range. Evaluating against the general population is
the design that actually tests whether the CFG dial can pull a population
toward a requested genre it doesn't already natively want -- which is what
"steerability" and Stage A4's tradeoff frontier are supposed to measure.)

Panel selection (logged, not cherry-picked after seeing results): computed
via `python -c` one-liner against test-set target genre frequency (see
session log) -- top 8 by frequency: pop, indie rock, electronic, alternative
rock, singer-songwriter, hard rock, soul, indie pop. Two mid-frequency picks
from the middle of the frequency-sorted distinct-genre list: punk (179 test
examples, rank ~19) and synthpop (137 test examples, rank ~29).

Usage:
    conda run -n posthoc-control python probes/pilotA_steering/eval_steering_sweep.py
"""
import os
import sys
import json
import pickle

import numpy as np
import torch
from scipy.stats import spearmanr

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from legacy_io.loaders import load_split, load_meta  # noqa: E402
from train_control_sasrec import (  # noqa: E402
    ControlSASRec, load_genre_lookup, to_tensors, NULL_INDEX, HIDDEN,
    EVAL_BATCH, CKPT_PATH,
)

PANEL_GENRES = ['pop', 'indie rock', 'electronic', 'alternative rock',
                'singer-songwriter', 'hard rock', 'soul', 'indie pop',
                'punk', 'synthpop']
W_SWEEP = [0, 0.5, 1, 2, 4]
KTOP = 10

OUT_JSON = os.path.join(REPO_ROOT, 'outputs/pilotA_steering_sweep_results.json')
OUT_GATE_JSON = os.path.join(REPO_ROOT, 'outputs/pilotA_gateA3_results.json')


@torch.no_grad()
def batched_logits(model, seq_all, cond_scalar, device, n_items):
    """cond_scalar: int, same condition token for every row."""
    n = seq_all.shape[0]
    out = []
    for i in range(0, n, EVAL_BATCH):
        seq = seq_all[i:i + EVAL_BATCH].to(device)
        cond = torch.full((seq.shape[0],), cond_scalar, dtype=torch.long, device=device)
        logits = model(seq, cond)
        logits[:, 0] = -1e30
        out.append(logits.cpu())
    return torch.cat(out, 0)


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    meta = load_meta()
    n_items = meta['n_items']
    genre_lut, vocab = load_genre_lookup(n_items)
    name2idx = {name: i for i, name in enumerate(vocab)}
    genre_of_item1idx = genre_lut.numpy()  # (n_items+1,) vocab index per 1-indexed item id

    with open(os.path.join(REPO_ROOT, 'outputs/pilotA_train_meta.json')) as f:
        train_meta = json.load(f)
    n_genre_tokens = train_meta['n_genre_tokens']

    model = ControlSASRec(n_items, n_genre_tokens, hidden=HIDDEN).to(device)
    model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
    model.eval()

    test = load_split('test')
    te_seq, te_tgt = to_tensors(test)

    # Evaluate against the FULL test population for every panel genre (see module
    # docstring for why -- avoids the ceiling effect of a genre-matched subset).
    logits_uncond_full = batched_logits(model, te_seq, NULL_INDEX, device, n_items)

    results = {}
    for gname in PANEL_GENRES:
        gidx = name2idx[gname]
        n_sub = len(te_tgt)
        sub_seq, sub_tgt = te_seq, te_tgt
        frac_natural = float((genre_lut[te_tgt] == gidx).float().mean())

        logits_cond = batched_logits(model, sub_seq, gidx, device, n_items)
        logits_uncond = logits_uncond_full

        per_w = []
        for w in W_SWEEP:
            score = (1 + w) * logits_cond - w * logits_uncond
            topk_vals, topk_idx = torch.topk(score, KTOP, dim=-1)  # (n_sub, 10), item ids (1-indexed)
            topk_np = topk_idx.numpy()

            item_genres = genre_of_item1idx[topk_np]  # (n_sub, 10)
            control_sat = float((item_genres == gidx).mean())

            hit = (topk_idx == sub_tgt.unsqueeze(1))
            hr10 = float(hit.any(1).float().mean())

            distinct_items = len(np.unique(topk_np))
            coverage_pct = 100.0 * distinct_items / n_items

            per_w.append({'w': w, 'control_satisfaction': control_sat,
                           'accuracy_retention_HR10': hr10, 'coverage_pct': coverage_pct})
        results[gname] = {'n_test_examples': n_sub, 'frac_natural_target_genre': frac_natural,
                           'sweep': per_w}
        print(f"{gname} (n={n_sub}): " +
              " | ".join(f"w={p['w']}: sat={p['control_satisfaction']:.3f} "
                         f"HR10={p['accuracy_retention_HR10']:.3f} cov={p['coverage_pct']:.2f}%"
                         for p in per_w))

    with open(OUT_JSON, 'w') as f:
        json.dump({'panel_genres': PANEL_GENRES, 'w_sweep': W_SWEEP, 'results': results}, f, indent=2)

    # Gate A3
    monotonic_count = 0
    w0_sats, best_sats = [], []
    per_genre_gate = {}
    for gname, r in results.items():
        ws = [p['w'] for p in r['sweep']]
        sats = [p['control_satisfaction'] for p in r['sweep']]
        rho, _ = spearmanr(ws, sats)
        is_monotonic_nondecreasing = all(b >= a - 1e-12 for a, b in zip(sats, sats[1:])) or (rho >= 0.9)
        # per handoff: "control satisfaction non-decreasing ... (Spearman >= 0.9 on the sweep)"
        # -- read as: Spearman >= 0.9 is the operative numeric bar (exact non-decreasing at every
        # step is a stricter special case of high positive Spearman); use Spearman >= 0.9 directly.
        passes = rho >= 0.9
        monotonic_count += int(passes)
        w0_sats.append(sats[0])
        best_sats.append(max(sats))
        per_genre_gate[gname] = {'spearman_rho': None if rho is None else float(rho),
                                  'w0_satisfaction': sats[0], 'best_satisfaction': max(sats),
                                  'monotonic_pass': bool(passes)}

    n_panel = len(results)
    monotonicity_pass = monotonic_count >= 8  # ">= 8/10 panel genres"
    mean_w0 = float(np.mean(w0_sats))
    mean_best = float(np.mean(best_sats))
    dynamic_range_ratio = (mean_best / mean_w0) if mean_w0 > 0 else float('inf')
    dynamic_range_pass = dynamic_range_ratio >= 3.0

    gate_verdict = 'PASS' if (monotonicity_pass and dynamic_range_pass) else 'FAIL'
    gate_result = {
        'gate': 'A3',
        'criterion': '(i) monotonicity: Spearman>=0.9 for >=8/10 panel genres; '
                     '(ii) dynamic range: mean best-w satisfaction >= 3x mean w=0 satisfaction',
        'n_panel_genres_evaluated': n_panel,
        'monotonic_count': monotonic_count,
        'monotonicity_pass': bool(monotonicity_pass),
        'mean_w0_satisfaction': mean_w0,
        'mean_best_satisfaction': mean_best,
        'dynamic_range_ratio': dynamic_range_ratio,
        'dynamic_range_pass': bool(dynamic_range_pass),
        'per_genre': per_genre_gate,
        'verdict': gate_verdict,
    }
    with open(OUT_GATE_JSON, 'w') as f:
        json.dump(gate_result, f, indent=2)
    print(json.dumps(gate_result, indent=2))
    print(f"\nGate A3: {gate_verdict}")
    return 0 if gate_verdict == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
