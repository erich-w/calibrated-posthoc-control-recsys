"""CONTROL-T4 Stage A -- Amazon serving-cost timing harness. Arms A/B/C/D, no Arm E (no
control-token checkpoint for Amazon, per DECISION8 scope note). Checks Bar SC2 first
(4.000244175917224pp). Additionally times a candidate-SHORTLISTED variant of Arm B, restricted
to item-kNN's co-occurrence-reachable set (nonzero base-score columns, read directly off the
sparse S matrix -- no dense O(N) conversion), for prediction P4 and hard bar SC1 (shortlist
correctness: top-10 must match the full sweep on >=99% of requests).

Imports control_t2's common_amz / common_amz_compose primitives -- no scoring math reimplemented.
The shortlist itself is new (P4's deployment mitigation was never built before this addendum),
implemented directly against the sparse S matrix already owned by common_amz.ItemKNNBackbone.

Usage: conda run -n posthoc-control python control_t4/stageA_serving_cost/harness_amazon.py
"""
import os
import sys
import json
import time

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.isotonic import IsotonicRegression

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t2', 's2_amazon'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t1', 'stage1_baselines'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t4', 'stageA_serving_cost'))

from probes.common_safety import check_gpu_idle  # noqa: E402
import common_amz as A  # noqa: E402
import common_amz_compose as CC  # noqa: E402
import common as C1  # noqa: E402
from gate_s2c_composition import COMPOSED  # noqa: E402
from common_a import _json_default, time_reps, summarize_latencies, rss_gib  # noqa: E402

OUT = os.path.join(REPO_ROOT, 'control_t4', 'outputs')
os.makedirs(OUT, exist_ok=True)

AMAZON_CALIB_ANCHOR_PP = 4.000244175917224
N_REPS, N_WARMUP = 200, 20
N_REPS_C, N_WARMUP_C = 18, 2
K_RECORDED, TOL_RECORDED, MAX_ITER_RECORDED = 0.1, 0.02, 30
GRID_N_CAL, N_CTRL, N_TEST_FR = 200, 3000, 20000
TARGETS_SC2 = [0.20, 0.40, 0.60, 0.80]
SC1_N_CHECK = 2000   # requests checked for shortlist-vs-full top-10 identity


def shortlist_topk(S, hist_ids, seen_ids, vec_np, lam, k=10):
    """Restrict the topk search to the co-occurrence-reachable set (nonzero row of hist @ S),
    reading the sparse matmul result directly -- no O(n_items) dense conversion. Returns
    (top10_item_ids, n_reachable)."""
    n1 = S.shape[0]
    if len(hist_ids):
        row = sp.csr_matrix((np.ones(len(hist_ids), dtype=np.float32),
                             (np.zeros(len(hist_ids), dtype=np.int64), hist_ids)), shape=(1, n1))
        sparse_scores = (row @ S).tocsr()
        idx = sparse_scores.indices.copy()
        vals = sparse_scores.data.copy()
    else:
        idx = np.array([], dtype=np.int64); vals = np.array([], dtype=np.float32)
    if len(seen_ids):
        seen_set = set(seen_ids.tolist())
        keep = np.array([iid not in seen_set and iid != 0 for iid in idx])
        idx, vals = idx[keep], vals[keep]
    n_reachable = len(idx)
    if n_reachable == 0:
        return np.array([], dtype=np.int64), 0
    boosted = vals + lam * vec_np[idx]
    kk = min(k, n_reachable)
    top_local = np.argpartition(-boosted, kk - 1)[:kk]
    top_local = top_local[np.argsort(-boosted[top_local])]
    return idx[top_local], n_reachable


def main():
    t0 = time.time()
    check_gpu_idle('CONTROL-T4 Stage A Amazon harness pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    meta = A.load_meta(); n_items1 = int(meta['n_items']) + 1
    lookups, _ = A.load_lookups()
    S = A.build_or_load_S(n_items1)
    backbone = A.ItemKNNBackbone(S, n_items1, device)
    mv, _ = A.build_match_vectors(lookups, device)
    single = A.single_requests()
    attr_type_of = {r['attrs'][0]: r['attrs'][0][0] for r in single}
    key_of = {r['id']: r['attrs'][0] for r in single}

    va_seqs_sc2, va_tgt_sc2 = A.sample_split('val', A.N_VAL)
    te_seqs_sc2, te_tgt_sc2 = A.sample_split('test', A.N_TEST)
    lam_full, _ = A.compute_lambda_full(backbone, va_seqs_sc2, device, mv, attr_type_of)
    print(f'[Amazon] lambda_full: {lam_full} ({time.time()-t0:.0f}s)', flush=True)

    # ---- Bar SC2 fidelity anchor (reproducing gate_s2a_calibrator.py's own procedure) ----
    val_grids = {key_of[r['id']]: np.linspace(0, lam_full[r['attrs'][0][0]] * 1.3, 200) for r in single}
    from gate_s2a_calibrator import sweep_means as s2a_sweep_means
    val_curves = s2a_sweep_means(backbone, va_seqs_sc2, va_tgt_sc2, device, val_grids, mv)
    calibrators = {}
    for r in single:
        key = key_of[r['id']]
        sat = val_curves[key]['satisfaction']; grid = np.array(val_curves[key]['lambda_grid'])
        order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds='clip', increasing=True)
        iso.fit(sat[order], grid[order])
        calibrators[r['id']] = iso
    calib_test_grids = {key_of[r['id']]: [float(calibrators[r['id']].predict([t])[0]) for t in TARGETS_SC2] for r in single}
    calib_test = s2a_sweep_means(backbone, te_seqs_sc2, te_tgt_sc2, device, calib_test_grids, mv)
    calib_errors = []
    for r in single:
        achieved = calib_test[key_of[r['id']]]['satisfaction']
        calib_errors.extend((np.abs(achieved - np.array(TARGETS_SC2)) * 100).tolist())
    calib_overall = float(np.mean(calib_errors))
    sc2_ok = abs(calib_overall - AMAZON_CALIB_ANCHOR_PP) <= 0.001
    print(f'[Amazon] Bar SC2: frozen={AMAZON_CALIB_ANCHOR_PP:.6f}pp rederived={calib_overall:.6f}pp ok={sc2_ok}', flush=True)
    if not sc2_ok:
        print('[Amazon] Bar SC2 FAILED -- hard stop.', flush=True)
        json.dump({'dataset': 'amazon', 'stop': True, 'reason': 'SC2 fidelity failed'},
                   open(os.path.join(OUT, 'stageA_amazon_serving.json'), 'w'), indent=2)
        return 1

    calibrators_av = {key_of[r['id']]: calibrators[r['id']] for r in single}

    # ---- Setup for A/B/C/D timing ----
    ctrl_seqs, _ = A.sample_split('val', N_CTRL)
    te_seqs, te_tgt = A.sample_split('test', N_TEST_FR)
    n_test = len(te_seqs)
    base_ctrl = CC.cache_base(backbone, ctrl_seqs, device)
    print(f'[Amazon] base_ctrl cached ({time.time()-t0:.0f}s)', flush=True)

    rng = np.random.default_rng(1997)
    n_needed = N_REPS + N_WARMUP
    user_idx = rng.permutation(n_test)[:n_needed]
    panel_cycle = [single[i % len(single)] for i in range(n_needed)]

    distinct_users = sorted(set(int(u) for u in user_idx))
    cached_base = {}
    for u in distinct_users:
        cached_base[u] = backbone.scores_dense([te_seqs[u]])[0].clone()
    print(f'[Amazon] cached base scores for {len(distinct_users)} distinct users (WARM) ({time.time()-t0:.0f}s)', flush=True)

    cells = []

    def add_cell(arm, cache, lat_ms, peak_rss, peak_vram, extra=None):
        s = summarize_latencies(lat_ms)
        s.update({'arm': arm, 'dataset': 'amazon', 'cache': cache, 'peak_rss_gib': peak_rss, 'peak_vram_mib': peak_vram})
        if extra:
            s.update(extra)
        cells.append(s)
        print(f"  [Amazon] arm={arm} cache={cache} median_ms={s['median_ms']:.4f} p95_ms={s['p95_ms']:.4f} "
              f"n={s['n_timed']} ({time.time()-t0:.0f}s)", flush=True)

    # ==== Arm A ====
    for cache_mode in ('COLD', 'WARM'):
        idx = [0]

        def fn(cache_mode=cache_mode, idx=idx):
            i = idx[0]; idx[0] += 1
            u = int(user_idx[i]); req = panel_cycle[i]
            atype, aval = req['attrs'][0]
            lam = lam_full[atype]
            vec = mv[(atype, aval)]
            base = backbone.scores_dense([te_seqs[u]])[0] if cache_mode == 'COLD' else cached_base[u]
            boosted = base + lam * vec
            tp = torch.topk(boosted, 10).indices
            return tp.cpu().numpy()

        lat, rss, vram = time_reps(fn, N_REPS, N_WARMUP, device)
        add_cell('A', cache_mode, lat, rss, vram)

    # ==== Arm B (full sweep) ====
    for cache_mode in ('COLD', 'WARM'):
        idx = [0]

        def fn(cache_mode=cache_mode, idx=idx):
            i = idx[0]; idx[0] += 1
            u = int(user_idx[i]); req = panel_cycle[i]
            atype, aval = req['attrs'][0]
            lam = float(calibrators[req['id']].predict([0.6])[0])
            vec = mv[(atype, aval)]
            base = backbone.scores_dense([te_seqs[u]])[0] if cache_mode == 'COLD' else cached_base[u]
            boosted = base + lam * vec
            tp = torch.topk(boosted, 10).indices
            return tp.cpu().numpy()

        lat, rss, vram = time_reps(fn, N_REPS, N_WARMUP, device)
        add_cell('B', cache_mode, lat, rss, vram)

    # ==== Arm B_shortlist (P4 mitigation) ====
    vec_np = {k: v.cpu().numpy() for k, v in mv.items()}
    for cache_mode in ('COLD', 'WARM'):
        idx = [0]
        reach_counts = []

        def fn(cache_mode=cache_mode, idx=idx):
            i = idx[0]; idx[0] += 1
            u = int(user_idx[i]); req = panel_cycle[i]
            atype, aval = req['attrs'][0]
            lam = float(calibrators[req['id']].predict([0.6])[0])
            hist = te_seqs[u]
            top_items, n_reach = shortlist_topk(S, hist, hist, vec_np[(atype, aval)], lam, k=10)
            reach_counts.append(n_reach)
            return top_items

        lat, rss, vram = time_reps(fn, N_REPS, N_WARMUP, device='cpu')
        add_cell('B_shortlist', cache_mode, lat, rss, vram,
                  extra={'mean_reachable_items': float(np.mean(reach_counts[-N_REPS:])) if reach_counts else None})

    # ==== Bar SC1: shortlist correctness vs full sweep ====
    sc1_rng = np.random.default_rng(2026)
    sc1_users = sc1_rng.choice(n_test, size=min(SC1_N_CHECK, n_test), replace=False)
    sc1_panel = [single[i % len(single)] for i in range(len(sc1_users))]
    n_identical = 0
    diffs = []
    for i, u in enumerate(sc1_users):
        req = sc1_panel[i]
        atype, aval = req['attrs'][0]
        lam = float(calibrators[req['id']].predict([0.6])[0])
        hist = te_seqs[int(u)]
        base = backbone.scores_dense([hist])[0]
        boosted = base + lam * mv[(atype, aval)]
        full_top10 = torch.topk(boosted, 10).indices.cpu().numpy()
        short_top10, n_reach = shortlist_topk(S, hist, hist, vec_np[(atype, aval)], lam, k=10)
        full_set, short_set = set(full_top10.tolist()), set(short_top10.tolist())
        identical = full_set == short_set
        n_identical += int(identical)
        if not identical:
            diffs.append({'user_idx': int(u), 'request': req['id'],
                          'full_top10': full_top10.tolist(), 'shortlist_top10': short_top10.tolist(),
                          'n_reachable': int(n_reach)})
    sc1_pct = 100.0 * n_identical / len(sc1_users)
    print(f'[Amazon] Bar SC1: {sc1_pct:.2f}% identical top-10 over {len(sc1_users)} requests '
          f'({len(diffs)} differing) ({time.time()-t0:.0f}s)', flush=True)

    # ==== Arm D ====
    for cache_mode in ('COLD', 'WARM'):
        idx = [0]

        def fn(cache_mode=cache_mode, idx=idx):
            i = idx[0]; idx[0] += 1
            u = int(user_idx[i]); req = panel_cycle[i]
            mask, _, _ = C1.build_cascade_filter_mask(req['attrs'], mv, device)
            base = backbone.scores_dense([te_seqs[u]])[0] if cache_mode == 'COLD' else cached_base[u]
            masked = torch.where(mask, base, torch.full_like(base, -1e30))
            tp = torch.topk(masked, 10).indices
            return tp.cpu().numpy()

        lat, rss, vram = time_reps(fn, N_REPS, N_WARMUP, device)
        add_cell('D', cache_mode, lat, rss, vram)

    # ==== Arm C ====
    for cache_mode in ('COLD', 'WARM'):
        composed_cycle = list(COMPOSED)
        idx_c = [0]
        iters_record = []

        def fn_c(idx_c=idx_c, pool=None, cache_mode=cache_mode):
            i = idx_c[0]; idx_c[0] += 1
            req = pool[i]
            attrs = req['attrs']
            u = int(user_idx[i % len(user_idx)])
            target = 0.6
            warm_start = {av: float(calibrators_av[av].predict([target])[0]) for av in attrs}
            # Inlined re-expression of CC.closed_loop_lambda's own loop (calls the imported
            # per_attr_sat_means primitive exactly as that function does) so the TRUE iteration
            # count is captured for P2 -- closed_loop_lambda itself does not return it.
            lam = dict(warm_start)
            n_it = 0
            for _ in range(MAX_ITER_RECORDED):
                n_it += 1
                means = CC.per_attr_sat_means(base_ctrl, attrs, mv, lam)
                errs = {k: target - means[k] for k in lam}
                if all(abs(e) <= TOL_RECORDED for e in errs.values()):
                    break
                for k in lam:
                    lam[k] = lam[k] + K_RECORDED * lam_full[k[0]] * errs[k]
            iters_record.append(n_it)
            base = backbone.scores_dense([te_seqs[u]])[0] if cache_mode == 'COLD' else cached_base[u]
            boost = torch.zeros_like(base)
            for av, l in lam.items():
                boost = boost + l * mv[av]
            boosted = base + boost
            tp = torch.topk(boosted, 10).indices
            return tp.cpu().numpy()

        for _ in range(N_WARMUP_C):
            fn_c(idx_c=[0], pool=[composed_cycle[0]] * 2)
        idx_c[0] = 0; iters_record.clear()
        if device == 'cuda':
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        lat_c = np.empty(N_REPS_C)
        peak_rss_c = 0.0
        for i in range(N_REPS_C):
            if device == 'cuda':
                torch.cuda.synchronize()
            tt0 = time.perf_counter()
            fn_c(idx_c=idx_c, pool=composed_cycle)
            if device == 'cuda':
                torch.cuda.synchronize()
            tt1 = time.perf_counter()
            lat_c[i] = (tt1 - tt0) * 1000.0
            peak_rss_c = max(peak_rss_c, rss_gib())
        peak_vram_c = (torch.cuda.max_memory_allocated() / 2**20) if device == 'cuda' else 0.0
        add_cell('C', cache_mode, lat_c, peak_rss_c, peak_vram_c,
                 extra={'composer_mean_iters': float(np.mean(iters_record))})

    del base_ctrl
    torch.cuda.empty_cache()

    payload = {'dataset': 'amazon', 'stop': False,
               'bar_sc2': {'anchor_pp': AMAZON_CALIB_ANCHOR_PP, 'rederived_pp': calib_overall, 'ok': sc2_ok},
               'bar_sc1': {'pct_identical': sc1_pct, 'n_checked': int(len(sc1_users)),
                          'n_differing': len(diffs), 'differing_slates': diffs},
               'cells': cells, 'elapsed_s': time.time() - t0}
    json.dump(payload, open(os.path.join(OUT, 'stageA_amazon_serving.json'), 'w'), indent=2, default=_json_default)
    print(f'[Amazon] DONE in {time.time()-t0:.0f}s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
