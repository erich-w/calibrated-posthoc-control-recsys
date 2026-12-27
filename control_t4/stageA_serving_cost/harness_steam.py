"""CONTROL-T4 Stage A -- Steam serving-cost timing harness. Arms A/B/C/D only (no Arm E: no
control-token checkpoint exists for Steam, per DECISION8 Stage A pre-registration scope note).
Checks Bar SC2 (Steam calibration-error fidelity anchor 6.623312836246831pp) first.

Imports control_t3's common_steam + control_t2's common_amz_compose primitives (the SD2c gate's
own dependencies) -- no scoring math reimplemented.

Usage: conda run -n posthoc-control python control_t4/stageA_serving_cost/harness_steam.py
"""
import os
import sys
import json
import time

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t3', 'stage2_steam'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t2', 's2_amazon'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t4', 'stageA_serving_cost'))

from probes.common_safety import check_gpu_idle  # noqa: E402
import common_steam as CS  # noqa: E402
import common_amz_compose as CC  # noqa: E402
from gate_sd2a_calibrator import TARGETS as SD2A_TARGETS, GRID_N as SD2A_GRID_N, GRID_MAX_MULT as SD2A_GRID_MAX_MULT  # noqa: E402
from gate_sd2c_composition import COMPOSED  # noqa: E402
from common_a import _json_default, time_reps, summarize_latencies, rss_gib  # noqa: E402

OUT = os.path.join(REPO_ROOT, 'control_t4', 'outputs')
os.makedirs(OUT, exist_ok=True)

STEAM_CALIB_ANCHOR_PP = 6.623312836246831
N_REPS, N_WARMUP = 200, 20
N_REPS_C, N_WARMUP_C = 18, 2
K_RECORDED = 0.25
TOL_RECORDED, MAX_ITER_RECORDED = 0.02, 30
TARGET_GRID = [0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.80, 0.90]
N_CTRL, N_TEST_FR, GRID_N_CAL = 3000, 20000, 200


def main():
    t0 = time.time()
    check_gpu_idle('CONTROL-T4 Stage A Steam harness pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    backbone, sel, n_items1 = CS.load_selected_backbone(device)
    print(f'[Steam] backbone={sel}', flush=True)
    lookups, lmeta = CS.load_lookups()
    mv, _ = CS.build_match_vectors(lookups, lmeta, device)
    single = CS.single_requests(lmeta)
    attr_type_of = {r['attrs'][0]: r['attrs'][0][0] for r in single}
    va_seqs_full, _ = CS.sample_split('val', CS.N_VAL)
    lam_full, _ = CS.compute_lambda_full(backbone, va_seqs_full, device, mv, attr_type_of)

    # ---- Bar SC2 fidelity anchor ----
    va_seqs, va_tgt = CS.sample_split('val', CS.N_VAL)
    te_seqs_sc2, te_tgt_sc2 = CS.sample_split('test', CS.N_TEST)
    val_curves = CS.sweep_means(backbone, va_seqs, va_tgt, device,
                                 {r['id']: np.linspace(0, lam_full[r['attrs'][0][0]] * SD2A_GRID_MAX_MULT, SD2A_GRID_N) for r in single},
                                 mv, {r['id']: r['attrs'][0] for r in single})
    calibrators = {}
    for r in single:
        sat = val_curves[r['id']]['satisfaction']; grid = np.array(val_curves[r['id']]['lambda_grid'])
        order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds='clip', increasing=True)
        iso.fit(sat[order], grid[order])
        calibrators[r['id']] = iso
    calib_test_grids = {r['id']: [float(calibrators[r['id']].predict([t])[0]) for t in SD2A_TARGETS] for r in single}
    calib_test = CS.sweep_means(backbone, te_seqs_sc2, te_tgt_sc2, device, calib_test_grids, mv,
                                 {r['id']: r['attrs'][0] for r in single})
    calib_errors = []
    for r in single:
        achieved = calib_test[r['id']]['satisfaction']
        calib_errors.extend((np.abs(achieved - np.array(SD2A_TARGETS)) * 100).tolist())
    calib_overall = float(np.mean(calib_errors))
    sc2_ok = abs(calib_overall - STEAM_CALIB_ANCHOR_PP) <= 0.001
    print(f'[Steam] Bar SC2: frozen={STEAM_CALIB_ANCHOR_PP:.6f}pp rederived={calib_overall:.6f}pp ok={sc2_ok}', flush=True)
    if not sc2_ok:
        print('[Steam] Bar SC2 FAILED -- hard stop.', flush=True)
        json.dump({'dataset': 'steam', 'stop': True, 'reason': 'SC2 fidelity failed'},
                   open(os.path.join(OUT, 'stageA_steam_serving.json'), 'w'), indent=2)
        return 1

    # calibrators keyed by request id (e.g. 'genres:RPG'); Arm C needs them keyed by (atype,aval) string 'a:v'
    calibrators_av = {f"{r['attrs'][0][0]}:{r['attrs'][0][1]}": calibrators[r['id']] for r in single}

    # ---- Setup for A/B/C/D timing ----
    ctrl_seqs, _ = CS.sample_split('val', N_CTRL)
    te_seqs, te_tgt = CS.sample_split('test', N_TEST_FR)
    n_test = len(te_seqs)
    base_ctrl = CC.cache_base(backbone, ctrl_seqs, device)
    print(f'[Steam] base_ctrl cached ({time.time()-t0:.0f}s)', flush=True)

    rng = np.random.default_rng(1997)
    n_needed = N_REPS + N_WARMUP
    user_idx = rng.permutation(n_test)[:n_needed]
    panel_cycle = [single[i % len(single)] for i in range(n_needed)]

    distinct_users = sorted(set(int(u) for u in user_idx))
    cached_base = {}
    for u in distinct_users:
        cached_base[u] = backbone.scores_dense([te_seqs[u]])[0].clone()
    print(f'[Steam] cached base scores for {len(distinct_users)} distinct users (WARM) ({time.time()-t0:.0f}s)', flush=True)

    cells = []

    def add_cell(arm, cache, lat_ms, peak_rss, peak_vram, extra=None):
        s = summarize_latencies(lat_ms)
        s.update({'arm': arm, 'dataset': 'steam', 'cache': cache, 'peak_rss_gib': peak_rss, 'peak_vram_mib': peak_vram})
        if extra:
            s.update(extra)
        cells.append(s)
        print(f"  [Steam] arm={arm} cache={cache} median_ms={s['median_ms']:.4f} p95_ms={s['p95_ms']:.4f} "
              f"n={s['n_timed']} ({time.time()-t0:.0f}s)", flush=True)

    # ==== Arm A: B-lambda ====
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

    # ==== Arm B: calibrator ====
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

    # ==== Arm D: B-filter ====
    sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t1', 'stage1_baselines'))
    import common as C1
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

    # ==== Arm C: composer (COLD + WARM: base_ctrl always cached, per DECISION8; only the final
    # served-user score is COLD/fresh vs WARM/cached) ====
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
            warm_start = {av: float(calibrators_av[f'{av[0]}:{av[1]}'].predict([target])[0]) for av in attrs}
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

    payload = {'dataset': 'steam', 'backbone': sel, 'stop': False,
               'bar_sc2': {'anchor_pp': STEAM_CALIB_ANCHOR_PP, 'rederived_pp': calib_overall, 'ok': sc2_ok},
               'cells': cells, 'elapsed_s': time.time() - t0}
    json.dump(payload, open(os.path.join(OUT, 'stageA_steam_serving.json'), 'w'), indent=2, default=_json_default)
    print(f'[Steam] DONE in {time.time()-t0:.0f}s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
