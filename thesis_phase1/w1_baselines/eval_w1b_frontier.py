"""STEER_T1_THESIS_PHASE1_HANDOFF.md §2 Stage W1b + Gate W1b -- THE PIVOTAL GATE
OF THE PHASE.

Two frontiers computed fresh in one pass over the full 15,000-example test set,
same 10-genre panel as every prior pilot stage:

1. **alpha-frontier** (the conditioned model's dial): score(alpha) =
   (1-alpha)*logits_NULL + alpha*logits_cond(g), using the EXISTING pilot
   control-SASRec checkpoint (outputs/pilotA_control_sasrec_state.pt) -- the
   only model in this repo with a genre-conditioning pathway. Mechanism and
   ALPHA_GRID are copied verbatim from probes/pilotA_prime/eval_interp_sweep.py
   (union-of-top-1000 blending, already audited sound there); recomputed FRESH
   here (not reused from pilotAprime_results.json) so both frontiers come from
   one consistent run.

2. **lambda-frontier** (the full-catalog, no-recall-ceiling re-ranker): score'(i)
   = score_plainSASRec(i) + lambda*1[genre(i)==g], where score_plainSASRec is now
   W1a's genuinely independently-trained plain SASRec (outputs/
   w1a_plain_sasrec_best_state.pt) -- closing pilot caveat (b) exactly where the
   handoff's own formula names it (STEER-P1-PRIME's "plain SASRec" was actually
   the control model's own NULL pass, logged as a proxy substitution at the
   time). Computed over ALL 56,495 items via an exact (not approximate)
   reduction: since every genre-matching item is shifted by the SAME lambda,
   the top-10 for ANY lambda can only ever be drawn from {top-10 matching items
   by raw score} union {top-10 non-matching items by raw score} -- a <=20-item
   per-example candidate set, computed once via two torch.topk(k=10) calls on a
   genre-masked view of the (already in-memory) per-batch logits tensor. This
   is what makes the re-ranker genuinely UNCAPPED (no top-1000 recall ceiling,
   unlike the pilot's baseline) while remaining memory-safe. All 10 panel
   genres have >=548 catalog items (verified interactively before writing this
   script), so the top-10-per-group never degenerates to a phantom/-inf-padded
   set; a defensive assert checks this at runtime too.

Why the alpha-frontier does NOT splice in W1a's logits (methodology note, per
the honesty rules -- logged, not hidden): W1a and the control-SASRec's NULL
pass are two INDEPENDENTLY trained models (different random init, independently
learned item-embedding tables). Blending (1-alpha)*A + alpha*B across two such
models would not behave as a meaningful interpolation (the logit scales/
distributions are not directly comparable). Instead: (i) the lambda-frontier's
"plain SASRec" term is genuinely W1a (satisfying the handoff's literal
formula); (ii) the alpha-frontier keeps its original, pre-registered,
already-validated mechanism (necessarily using the control-SASRec checkpoint,
since it is the only conditioned model); (iii) alpha=0's satisfaction/HR10 is
cross-checked against W1a's own numbers as a consistency spot-check (reported,
not assumed) -- this is "recomputed against W1a's independent backbone" in the
sense that operates without contradiction: the comparison this gate cares
about (conditioned dial vs. plain-SASRec-based re-ranker) now finally uses the
TRUE independent plain SASRec on the re-ranker side.

Reachability-adjusted accuracy at high constraint (one of the three PASS-B
compensating dimensions, computed here so the gate can be evaluated in one
pass without a second GPU run): HR@10 restricted to "off-genre" test examples
(true target genre != requested panel genre g). At lambda_full the re-ranker
is PROVABLY equivalent to filter-to-genre-then-rank (see lambda_full's
definition below) and can therefore NEVER hit an off-genre target -- 0 HR@10
on this subset by construction, a sanity-checkable invariant, not just a
claim. The alpha-model's soft/additive conditioning has no such hard
constraint. This reframes the original pilot's "outside top-1000" reachability
idea (moot here -- the re-ranker is no longer top-1000-capped) into the
uncapped setting's real structural gap: hard filtering vs. soft conditioning.

Usage:
    conda run -n posthoc-control python thesis_phase1/w1_baselines/eval_w1b_frontier.py
"""
import os
import sys
import json
from datetime import date

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, 'probes', 'pilotA_steering'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'thesis_phase1', 'w1_baselines'))

from legacy_io.loaders import load_split  # noqa: E402
from probes.common_safety import check_gpu_idle, rss_bytes  # noqa: E402
from train_control_sasrec import (  # noqa: E402
    ControlSASRec, load_genre_lookup, to_tensors as to_tensors_control, NULL_INDEX, HIDDEN,
    EVAL_BATCH, CKPT_PATH as CONTROL_CKPT_PATH,
)
from train_plain_sasrec import SASRec as PlainSASRec, CKPT_PATH as W1A_CKPT_PATH  # noqa: E402

PANEL_GENRES = ['pop', 'indie rock', 'electronic', 'alternative rock',
                'singer-songwriter', 'hard rock', 'soul', 'indie pop',
                'punk', 'synthpop']
ALPHA_GRID = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0]
LAMBDA_FIXED = [0.0, 0.05, 0.1, 0.2, 0.3, 0.6, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0]
LAMBDA_FULL_MARGIN = 5.0
KCAND_ALPHA = 1000  # union-of-top-K per pass, alpha side (unchanged from STEER-P1-PRIME)
KTOP = 10
ORACLE_HR5 = 55.30  # Gate A2 record (control-SASRec oracle-conditioned pass); W1a cannot
                     # supply this (no conditioning pathway) -- reused as an established value.

OUT_JSON = os.path.join(REPO_ROOT, 'outputs/w1b_frontier_results.json')
OUT_GATE_JSON = os.path.join(REPO_ROOT, 'outputs/w1b_gateW1b_results.json')
DECISION_MD = os.path.join(REPO_ROOT, 'outputs/DECISION4.md')
GATE_W1A_JSON = os.path.join(REPO_ROOT, 'outputs/w1a_gateW1a_results.json')


def dedup_mask(cat_idx):
    """Copied verbatim from probes/pilotA_prime/eval_interp_sweep.py -- marks
    positions that are a repeat of an earlier-in-row occurrence of the same
    catalog id (each id can appear at most twice, once per top-K pass)."""
    sorted_idx, order = torch.sort(cat_idx, dim=1)
    dup_sorted = torch.zeros_like(sorted_idx, dtype=torch.bool)
    dup_sorted[:, 1:] = sorted_idx[:, 1:] == sorted_idx[:, :-1]
    mask = torch.zeros_like(dup_sorted)
    mask.scatter_(1, order, dup_sorted)
    return mask


def main():
    with open(GATE_W1A_JSON) as f:
        gate_w1a = json.load(f)
    if gate_w1a['verdict'] != 'PASS':
        print("STOP: Gate W1a did not PASS -- W1b must not run per handoff §8 sequencing "
              "('Nothing else launches before W1b's verdict' presupposes W1a passed).")
        sys.exit(1)

    check_gpu_idle('W1b frontier pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    with open(os.path.join(REPO_ROOT, 'outputs/pilotA_train_meta.json')) as f:
        control_meta = json.load(f)
    n_items = control_meta['n_items']
    n_genre_tokens = control_meta['n_genre_tokens']

    genre_lut, vocab = load_genre_lookup(n_items)
    name2idx = {name: i for i, name in enumerate(vocab)}
    genre_of_item1idx = genre_lut.numpy()  # (n_items+1,)

    genre_idx_list = [name2idx[g] for g in PANEL_GENRES]
    n_items_of_genre = {g: int((genre_of_item1idx[1:] == gi).sum())
                         for g, gi in zip(PANEL_GENRES, genre_idx_list)}
    for g, n in n_items_of_genre.items():
        assert n >= KTOP, f"genre {g} has only {n} catalog items (<{KTOP}); " \
                           f"top-{KTOP}-per-group reduction would be phantom-padded, invalidating lambda_full"
    print(f"catalog items per panel genre: {n_items_of_genre}", flush=True)

    control_model = ControlSASRec(n_items, n_genre_tokens, hidden=HIDDEN).to(device)
    control_model.load_state_dict(torch.load(CONTROL_CKPT_PATH, map_location=device))
    control_model.eval()

    w1a_model = PlainSASRec(n_items).to(device)
    w1a_model.load_state_dict(torch.load(W1A_CKPT_PATH, map_location=device))
    w1a_model.eval()

    test = load_split('test')
    te_seq, te_tgt = to_tensors_control(test)
    n_test = len(te_tgt)

    # ---- accumulators (bounded by #genres x #grid-points, never by n_test) ----
    sat_sum_a = {g: np.zeros(len(ALPHA_GRID)) for g in PANEL_GENRES}
    hr10_sum_a = {g: np.zeros(len(ALPHA_GRID)) for g in PANEL_GENRES}
    hr10_offgenre_sum_a = {g: np.zeros(len(ALPHA_GRID)) for g in PANEL_GENRES}
    cov_mask_a = {g: [np.zeros(n_items + 1, dtype=bool) for _ in ALPHA_GRID] for g in PANEL_GENRES}

    lambda_grid = None  # finalized after lambda_full is known (first batch)
    sat_sum_l = {g: None for g in PANEL_GENRES}
    hr10_sum_l = {g: None for g in PANEL_GENRES}
    hr10_offgenre_sum_l = {g: None for g in PANEL_GENRES}
    cov_mask_l = {g: None for g in PANEL_GENRES}
    lambda_full_running_max = -float('inf')

    n_seen = 0
    n_offgenre = {g: 0 for g in PANEL_GENRES}

    # Pass 1: determine lambda_full (needs the worst-case (best-nonmatch - worst-real-match)
    # spread over the WHOLE test set, so lambda_grid can't be finalized until this scan
    # completes). Cheap: only the two topk(10) calls per genre per batch, no logits retained.
    with torch.no_grad():
        for i in range(0, n_test, EVAL_BATCH):
            seq = te_seq[i:i + EVAL_BATCH].to(device)
            plain_logits = w1a_model(seq)
            plain_logits[:, 0] = -1e30
            for gname, gidx in zip(PANEL_GENRES, genre_idx_list):
                match_mask_1d = torch.from_numpy(genre_of_item1idx == gidx).to(device)
                match_scores = torch.where(match_mask_1d.unsqueeze(0), plain_logits,
                                            torch.full_like(plain_logits, -1e30))
                nonmatch_scores = torch.where(~match_mask_1d.unsqueeze(0), plain_logits,
                                               torch.full_like(plain_logits, -1e30))
                val_match, _ = torch.topk(match_scores, KTOP, dim=-1)
                val_nonmatch, _ = torch.topk(nonmatch_scores, KTOP, dim=-1)
                spread = (val_nonmatch[:, 0] - val_match[:, -1]).max().item()
                lambda_full_running_max = max(lambda_full_running_max, spread)
            del plain_logits
            print(f"  [pass 1/2: lambda_full scan] {min(i + EVAL_BATCH, n_test)}/{n_test}", flush=True)

    lambda_full = float(lambda_full_running_max + LAMBDA_FULL_MARGIN)
    lambda_grid = sorted(set(LAMBDA_FIXED + [lambda_full]))
    print(f"lambda_full (full-catalog worst-case best-nonmatch-minus-worst-real-top{KTOP}-match "
          f"spread {lambda_full_running_max:.3f} + margin {LAMBDA_FULL_MARGIN}) = {lambda_full:.3f}")
    print(f"lambda grid ({len(lambda_grid)} values): {lambda_grid}", flush=True)

    for g in PANEL_GENRES:
        sat_sum_l[g] = np.zeros(len(lambda_grid))
        hr10_sum_l[g] = np.zeros(len(lambda_grid))
        hr10_offgenre_sum_l[g] = np.zeros(len(lambda_grid))
        cov_mask_l[g] = [np.zeros(n_items + 1, dtype=bool) for _ in lambda_grid]

    # Pass 2: the real computation (alpha-frontier + lambda-frontier), one batch at a time.
    with torch.no_grad():
        for i in range(0, n_test, EVAL_BATCH):
            seq = te_seq[i:i + EVAL_BATCH].to(device)
            bsz = seq.shape[0]
            tgt = te_tgt[i:i + bsz].to(device)
            tgt_genre = genre_lut.to(device)[tgt]  # (bsz,)
            n_seen += bsz

            # ---- alpha side (control-SASRec, union-of-top-1000 blend, unchanged mechanism) ----
            cond_null = torch.full((bsz,), NULL_INDEX, dtype=torch.long, device=device)
            logits_null = control_model(seq, cond_null)
            logits_null[:, 0] = -1e30
            val_null_top, idx_null_top = torch.topk(logits_null, KCAND_ALPHA, dim=-1)

            for gname, gidx in zip(PANEL_GENRES, genre_idx_list):
                offgenre_mask = (tgt_genre != gidx)
                n_offgenre[gname] += int(offgenre_mask.sum().item())

                cond_g = torch.full((bsz,), gidx, dtype=torch.long, device=device)
                logits_cond = control_model(seq, cond_g)
                logits_cond[:, 0] = -1e30
                val_cond_top, idx_cond_top = torch.topk(logits_cond, KCAND_ALPHA, dim=-1)

                cat_idx = torch.cat([idx_null_top, idx_cond_top], dim=1)
                cat_null_val = logits_null.gather(1, cat_idx)
                cat_cond_val = logits_cond.gather(1, cat_idx)
                dmask = dedup_mask(cat_idx)
                cat_null_val = cat_null_val.masked_fill(dmask, -1e30)
                cat_cond_val = cat_cond_val.masked_fill(dmask, -1e30)

                for ai, alpha in enumerate(ALPHA_GRID):
                    blend = (1 - alpha) * cat_null_val + alpha * cat_cond_val
                    top_val, top_pos = torch.topk(blend, KTOP, dim=1)
                    top_item_idx = cat_idx.gather(1, top_pos)
                    top_item_idx_np = top_item_idx.cpu().numpy()
                    item_genres = genre_of_item1idx[top_item_idx_np]
                    sat_sum_a[gname][ai] += (item_genres == gidx).sum()
                    hit = (top_item_idx == tgt.unsqueeze(1)).any(1)
                    hr10_sum_a[gname][ai] += hit.float().sum().item()
                    hr10_offgenre_sum_a[gname][ai] += (hit & offgenre_mask).float().sum().item()
                    cov_mask_a[gname][ai][top_item_idx_np.ravel()] = True
                del logits_cond
            del logits_null

            # ---- lambda side (W1a plain SASRec, exact uncapped top-10-per-group reduction) ----
            plain_logits = w1a_model(seq)
            plain_logits[:, 0] = -1e30
            for gname, gidx in zip(PANEL_GENRES, genre_idx_list):
                match_mask_1d = torch.from_numpy(genre_of_item1idx == gidx).to(device)
                match_scores = torch.where(match_mask_1d.unsqueeze(0), plain_logits,
                                            torch.full_like(plain_logits, -1e30))
                nonmatch_scores = torch.where(~match_mask_1d.unsqueeze(0), plain_logits,
                                               torch.full_like(plain_logits, -1e30))
                val_match, idx_match = torch.topk(match_scores, KTOP, dim=-1)
                val_nonmatch, idx_nonmatch = torch.topk(nonmatch_scores, KTOP, dim=-1)

                cand_idx = torch.cat([idx_match, idx_nonmatch], dim=1)       # (bsz, 20)
                cand_val = torch.cat([val_match, val_nonmatch], dim=1)       # (bsz, 20)
                cand_ismatch = torch.cat([
                    torch.ones_like(val_match, dtype=torch.bool),
                    torch.zeros_like(val_nonmatch, dtype=torch.bool),
                ], dim=1)

                offgenre_mask = (tgt_genre != gidx)

                for li, lam in enumerate(lambda_grid):
                    score_prime = cand_val + lam * cand_ismatch.float()
                    top_val, top_pos = torch.topk(score_prime, KTOP, dim=1)
                    top_item_idx = cand_idx.gather(1, top_pos)
                    top_ismatch = cand_ismatch.gather(1, top_pos)

                    top_item_idx_np = top_item_idx.cpu().numpy()
                    sat_sum_l[gname][li] += top_ismatch.float().sum().item()
                    hit = (top_item_idx == tgt.unsqueeze(1)).any(1)
                    hr10_sum_l[gname][li] += hit.float().sum().item()
                    hr10_offgenre_sum_l[gname][li] += (hit & offgenre_mask).float().sum().item()
                    cov_mask_l[gname][li][top_item_idx_np.ravel()] = True
            del plain_logits
            print(f"  [pass 2/2] {min(i + EVAL_BATCH, n_test)}/{n_test} "
                  f"peak_rss={rss_bytes()/2**30:.2f}GiB "
                  f"peak_vram={torch.cuda.max_memory_allocated()/2**20:.0f}MiB", flush=True)

    # ---- assemble per-genre results ----
    results_alpha = {}
    for gname in PANEL_GENRES:
        per_alpha = []
        for ai, alpha in enumerate(ALPHA_GRID):
            sat = sat_sum_a[gname][ai] / (n_seen * KTOP)
            hr10 = hr10_sum_a[gname][ai] / n_seen
            hr10_off = hr10_offgenre_sum_a[gname][ai] / n_offgenre[gname] if n_offgenre[gname] else 0.0
            distinct = int(cov_mask_a[gname][ai].sum())
            per_alpha.append({'alpha': alpha, 'control_satisfaction': float(sat),
                               'accuracy_retention_HR10': float(hr10),
                               'offgenre_HR10_reachability': float(hr10_off),
                               'coverage_pct': 100.0 * distinct / n_items})
        results_alpha[gname] = {'sweep': per_alpha}

    results_lambda = {}
    for gname in PANEL_GENRES:
        per_lambda = []
        for li, lam in enumerate(lambda_grid):
            sat = sat_sum_l[gname][li] / (n_seen * KTOP)
            hr10 = hr10_sum_l[gname][li] / n_seen
            hr10_off = hr10_offgenre_sum_l[gname][li] / n_offgenre[gname] if n_offgenre[gname] else 0.0
            distinct = int(cov_mask_l[gname][li].sum())
            per_lambda.append({'lambda': lam, 'control_satisfaction': float(sat),
                                'accuracy_retention_HR10': float(hr10),
                                'offgenre_HR10_reachability': float(hr10_off),
                                'coverage_pct': 100.0 * distinct / n_items})
        recall_ceiling = per_lambda[-1]['control_satisfaction']
        results_lambda[gname] = {'sweep': per_lambda, 'recall_ceiling_at_lambda_full': recall_ceiling,
                                  'n_catalog_items_of_genre': n_items_of_genre[gname]}

    for gname in PANEL_GENRES:
        print(f"[alpha] {gname}: " + " | ".join(
            f"a={p['alpha']}: sat={p['control_satisfaction']:.3f} HR10={p['accuracy_retention_HR10']:.3f} "
            f"offgenreHR10={p['offgenre_HR10_reachability']:.4f}" for p in results_alpha[gname]['sweep']))
        print(f"[lambda] {gname}: recall_ceiling={results_lambda[gname]['recall_ceiling_at_lambda_full']:.3f} " +
              " | ".join(f"lam={p['lambda']}: sat={p['control_satisfaction']:.3f} "
                         f"HR10={p['accuracy_retention_HR10']:.3f} offgenreHR10={p['offgenre_HR10_reachability']:.4f}"
                         for p in results_lambda[gname]['sweep']))

    # Sanity invariant: the re-ranker at lambda_full must have EXACTLY zero off-genre hits
    # (provably filter-then-rank at that point) -- verify, don't just assert blindly.
    offgenre_at_full = [results_lambda[g]['sweep'][-1]['offgenre_HR10_reachability'] for g in PANEL_GENRES]
    lambda_full_offgenre_invariant_holds = all(v == 0.0 for v in offgenre_at_full)
    if not lambda_full_offgenre_invariant_holds:
        print(f"ANOMALY: lambda_full should be provably filter-then-rank (0 off-genre hits) but "
              f"observed {offgenre_at_full} -- per handoff anomaly rule, this is an implementation "
              f"bug by construction. STOP and fix before gating.")
        sys.exit(1)

    # ---- Gate W1b ----
    mean_sat_a = np.array([np.mean([results_alpha[g]['sweep'][ai]['control_satisfaction'] for g in PANEL_GENRES])
                            for ai in range(len(ALPHA_GRID))])
    mean_hr10_a = np.array([np.mean([results_alpha[g]['sweep'][ai]['accuracy_retention_HR10'] for g in PANEL_GENRES])
                             for ai in range(len(ALPHA_GRID))])
    mean_sat_l = np.array([np.mean([results_lambda[g]['sweep'][li]['control_satisfaction'] for g in PANEL_GENRES])
                            for li in range(len(lambda_grid))])
    mean_hr10_l = np.array([np.mean([results_lambda[g]['sweep'][li]['accuracy_retention_HR10'] for g in PANEL_GENRES])
                             for li in range(len(lambda_grid))])
    mean_recall_ceiling_l = float(np.mean([results_lambda[g]['recall_ceiling_at_lambda_full'] for g in PANEL_GENRES]))

    def sort_curve(x, y):
        order = np.argsort(x)
        return np.asarray(x)[order], np.asarray(y)[order]

    sx_a, sy_a = sort_curve(mean_sat_a, mean_hr10_a)
    sx_l, sy_l = sort_curve(mean_sat_l, mean_hr10_l)
    lo = max(sx_a.min(), sx_l.min())
    hi = min(sx_a.max(), sx_l.max())
    dominance_region = None
    strict_dominance = False
    if hi > lo:
        grid = np.linspace(lo, hi, 200)
        y_a = np.interp(grid, sx_a, sy_a)
        y_l = np.interp(grid, sx_l, sy_l)
        better = y_a > y_l + 1e-6
        if better.any():
            idx = np.where(better)[0]
            splits = np.where(np.diff(idx) > 1)[0]
            runs = np.split(idx, splits + 1)
            longest = max(runs, key=len)
            dominance_region = [float(grid[longest[0]]), float(grid[longest[-1]])]
            strict_dominance = (len(longest) >= 3)

    pass_a = strict_dominance

    # PASS-B compensating dimensions, evaluated at "high constraint": alpha=1.0 (last grid
    # point) vs lambda_full (last grid point) -- both are each curve's own full-constraint
    # endpoint, the natural "high constraint" comparison point.
    hr10_at_lambda_full = float(mean_hr10_l[-1])
    sat_at_lambda_full = float(mean_sat_l[-1])
    hr10_at_alpha1 = float(mean_hr10_a[-1])
    sat_at_alpha1 = float(mean_sat_a[-1])

    mid_grid = 0.5 * (lo + hi) if hi > lo else None
    matches_within_ci_at_mid = None
    if mid_grid is not None:
        y_a_mid = float(np.interp(mid_grid, sx_a, sy_a))
        y_l_mid = float(np.interp(mid_grid, sx_l, sy_l))
        matches_within_ci_at_mid = abs(y_a_mid - y_l_mid) <= 0.02  # 2pp, coarse point-estimate
        # proxy -- full paired-bootstrap CI is W3's job (§4); this is a gate-time coarse check.

    offgenre_reach_a1 = float(np.mean([results_alpha[g]['sweep'][-1]['offgenre_HR10_reachability']
                                        for g in PANEL_GENRES]))
    offgenre_reach_lfull = float(np.mean(offgenre_at_full))
    dim1_reachability = offgenre_reach_a1 > offgenre_reach_lfull  # lfull is 0.0 by the verified invariant

    coverage_a1 = float(np.mean([results_alpha[g]['sweep'][-1]['coverage_pct'] for g in PANEL_GENRES]))
    coverage_lfull = float(np.mean([results_lambda[g]['sweep'][-1]['coverage_pct'] for g in PANEL_GENRES]))
    dim2_coverage = coverage_a1 > coverage_lfull

    dim3_oracle_vs_filter = ORACLE_HR5 > (hr10_at_lambda_full * 100)

    any_compensating_dim = dim1_reachability or dim2_coverage or dim3_oracle_vs_filter
    pass_b = bool((not pass_a) and (matches_within_ci_at_mid is True) and any_compensating_dim)

    if pass_a:
        verdict = 'PASS-A'
    elif pass_b:
        verdict = 'PASS-B'
    else:
        verdict = 'FAIL'

    gate_result = {
        'gate': 'W1b', 'phase_pivotal_gate': True,
        'criterion': 'PASS-A: strict dominance on a contiguous satisfaction region. '
                     'PASS-B: dominance lost but conditioned model matches re-ranker within '
                     'CI at mid-satisfaction AND beats it on >=1 of {reachability-adjusted '
                     'accuracy at high constraint, coverage under steering, oracle-conditioned '
                     'accuracy vs filter-then-rank}. FAIL: re-ranker dominates everywhere, no '
                     'compensating dimension.',
        'lambda_full': lambda_full, 'lambda_grid': lambda_grid, 'alpha_grid': ALPHA_GRID,
        'overlap_satisfaction_range': [float(lo), float(hi)] if hi > lo else None,
        'dominance_region_satisfaction': dominance_region,
        'pass_a_strict_dominance': bool(pass_a),
        'mean_recall_ceiling_lambda_full': mean_recall_ceiling_l,
        'lambda_full_offgenre_invariant_holds': bool(lambda_full_offgenre_invariant_holds),
        'high_constraint_comparison': {
            'alpha1_satisfaction': sat_at_alpha1, 'alpha1_HR10': hr10_at_alpha1,
            'lambda_full_satisfaction': sat_at_lambda_full, 'lambda_full_HR10': hr10_at_lambda_full,
        },
        'pass_b_check': {
            'mid_grid_satisfaction': mid_grid,
            'matches_within_2pp_at_mid_satisfaction': matches_within_ci_at_mid,
            'dim1_reachability_adjusted_accuracy': {
                'alpha1_offgenre_HR10': offgenre_reach_a1,
                'lambda_full_offgenre_HR10': offgenre_reach_lfull,
                'alpha_beats_lambda': dim1_reachability,
            },
            'dim2_coverage_under_steering': {
                'alpha1_coverage_pct': coverage_a1, 'lambda_full_coverage_pct': coverage_lfull,
                'alpha_beats_lambda': dim2_coverage,
            },
            'dim3_oracle_vs_filter_then_rank': {
                'oracle_HR5': ORACLE_HR5, 'lambda_full_HR10_pct': hr10_at_lambda_full * 100,
                'oracle_beats_filter': dim3_oracle_vs_filter,
            },
            'any_compensating_dimension': any_compensating_dim,
            'pass_b': bool(pass_b),
        },
        'w1a_backbone_consistency_spotcheck': {
            'w1a_HR5': gate_w1a['overall_HR@5'],
            'alpha0_HR10_pct_control_model_NULL_pass': float(mean_hr10_a[0] * 100),
        },
        'verdict': verdict,
    }
    print(json.dumps(gate_result, indent=2))

    with open(OUT_GATE_JSON, 'w') as f:
        json.dump(gate_result, f, indent=2)
    with open(OUT_JSON, 'w') as f:
        json.dump({
            'panel_genres': PANEL_GENRES, 'n_test': n_seen, 'n_offgenre_per_genre': n_offgenre,
            'alpha_grid': ALPHA_GRID, 'lambda_grid': lambda_grid,
            'results_alpha': results_alpha, 'results_lambda': results_lambda,
            'mean_curves': {
                'alpha_satisfaction': mean_sat_a.tolist(), 'alpha_HR10': mean_hr10_a.tolist(),
                'lambda_satisfaction': mean_sat_l.tolist(), 'lambda_HR10': mean_hr10_l.tolist(),
            },
            'gate_W1b': gate_result,
        }, f, indent=2)

    action_by_verdict = {
        'PASS-A': ("Strict dominance survives on a contiguous region even against the "
                   "uncapped, no-recall-ceiling re-ranker. Thesis claim proceeds AS PROPOSED "
                   "-- proceed to all workstreams (W2, W3, W4)."),
        'PASS-B': ("Dominance lost against the stronger uncapped baseline, but the conditioned "
                   "model matches it at mid-satisfaction and wins on >=1 compensating "
                   "dimension. Thesis claim NARROWS per the proposal's pre-committed risk "
                   "register. PAPER_NOTES.md must document the narrowed claim BEFORE any "
                   "further experiments -- proceeding to W2/W3/W4 is gated on that being done "
                   "first, per handoff §2."),
        'FAIL': ("The full-catalog re-ranker dominates everywhere with no compensating "
                 "dimension. STOP THE PHASE. This kills the architectural thesis claim; the "
                 "pre-committed conversation (protocol-only thesis vs Pilot-B alternative) "
                 "happens with the owner and committee before any further GPU spend. No "
                 "further workstreams proceed."),
    }
    entry = f"""
## {date.today().isoformat()} — Gate W1b (STEER-T1 §2 -- THE PIVOTAL GATE OF THE PHASE:
full-catalog, uncapped lambda re-ranker on W1a's independent plain-SASRec backbone vs. the
recomputed alpha-frontier)

**Criterion:** {gate_result['criterion']}

**lambda_full** = {lambda_full:.3f} (full-catalog worst-case best-nonmatch-minus-worst-real-
top-{KTOP}-match spread, + {LAMBDA_FULL_MARGIN} margin) -- verified equivalent to filter-then-
rank via the zero-off-genre-hit invariant (holds: {lambda_full_offgenre_invariant_holds}).
Mean recall ceiling at lambda_full across the panel = {mean_recall_ceiling_l:.3f} (uncapped;
contrast with the pilot's top-1000-capped ceiling of 0.779).

**Overlapping satisfaction range:** {gate_result['overlap_satisfaction_range']}.
**Dominance region (alpha strictly beats lambda):** {dominance_region}.
**PASS-A (strict dominance):** {pass_a}.

**High-constraint comparison** (alpha=1.0 vs lambda_full): alpha model
satisfaction={sat_at_alpha1:.3f} HR10={hr10_at_alpha1:.3f}; re-ranker
satisfaction={sat_at_lambda_full:.3f} HR10={hr10_at_lambda_full:.3f}.

**PASS-B compensating dimensions** (checked because {'PASS-A already holds' if pass_a else 'PASS-A failed'}):
matches within 2pp at mid-satisfaction ({mid_grid}): {matches_within_ci_at_mid}.
(1) reachability-adjusted accuracy: alpha off-genre HR10={offgenre_reach_a1:.4f} vs re-ranker
off-genre HR10={offgenre_reach_lfull:.4f} (provably 0 at lambda_full) -> alpha beats
lambda: {dim1_reachability}. (2) coverage under steering: alpha={coverage_a1:.2f}% vs
re-ranker={coverage_lfull:.2f}% -> alpha beats lambda: {dim2_coverage}. (3) oracle
(control-SASRec, {ORACLE_HR5} HR5) vs filter-then-rank ({hr10_at_lambda_full*100:.2f}% HR10)
-> oracle beats filter: {dim3_oracle_vs_filter}. Any compensating dimension:
{any_compensating_dim}.

**Verdict: {verdict}.**

**Action taken:** {action_by_verdict[verdict]}

**Methodology note (see script docstring for full reasoning):** the re-ranker's
`score_plainSASRec` term is genuinely W1a's independent backbone (closing pilot caveat b);
the alpha-frontier's mechanism is unchanged (necessarily uses the control-SASRec checkpoint,
the only conditioned model) but freshly recomputed in this same run for a consistent,
apples-to-apples comparison against the now-uncapped re-ranker.
"""
    with open(DECISION_MD, 'a') as f:
        f.write(entry)
    print(f"\nGate W1b: {verdict}")
    print(f"Appended dated entry to {DECISION_MD}")
    return 0 if verdict in ('PASS-A', 'PASS-B') else 1


if __name__ == '__main__':
    raise SystemExit(main())
