"""CONTROL-T4 Stage A -- M4A serving-cost timing harness.

Determines the Arm E branch (Gate A'1 reload, re-executed independently rather than cited),
checks Bar SC2 (M4A calibration-error fidelity anchor), then times Arms A (B-lambda), B
(calibrator), C (composer), D (B-filter), E (conditioned, COLD only) at batch=1 under COLD and
WARM cache conditions (per DECISION8 Stage A pre-registration: Arm C is COLD-only for M4A, 18
timed reps not 200; all other arms use 200 reps + 20 warmup).

Imports control_t1's frozen primitives (common.py/common2.py) and pilotA_steering's
ControlSASRec/pilotA_prime's reload procedure -- no scoring math is reimplemented.

Usage: conda run -n posthoc-control python control_t4/stageA_serving_cost/harness_m4a.py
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
sys.path.insert(0, os.path.join(REPO_ROOT, 'thesis_phase1', 'w1_baselines'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t1', 'stage1_baselines'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t1', 'stage2_components'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t1', 'stage2b_redesign'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t2', 's3_robustness'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'probes', 'pilotA_steering'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t4', 'stageA_serving_cost'))

from probes.common_safety import check_gpu_idle  # noqa: E402
from legacy_io.loaders import load_meta, load_split  # noqa: E402
from legacy_io.eval_metrics import per_example_metrics  # noqa: E402
from train_plain_sasrec import to_tensors  # noqa: E402
import common as C1  # noqa: E402
import common2 as C2  # noqa: E402
import t2_composer_frontier as T2M  # noqa: E402
import gate_s3_eval as S3M  # noqa: E402
from train_control_sasrec import ControlSASRec, load_genre_lookup, NULL_INDEX, HIDDEN, EVAL_BATCH, CKPT_PATH  # noqa: E402
from common_a import _json_default, time_reps, summarize_latencies  # noqa: E402

OUT = os.path.join(REPO_ROOT, 'control_t4', 'outputs')
os.makedirs(OUT, exist_ok=True)

REF_UNCOND_HR5 = 34.16
TOL_PP_ARM_E = 0.05
M4A_CALIB_ANCHOR_PP = 2.0384037808368074

N_REPS, N_WARMUP = 200, 20
N_REPS_C, N_WARMUP_C = 18, 2   # per DECISION8 Stage A protocol clarification
TARGET_SAT_FOR_ARM_B = 0.6


@torch.no_grad()
def batched_top100(model, seq_all, cond_all, device, kmax=100):
    n = seq_all.shape[0]
    out = []
    for i in range(0, n, EVAL_BATCH):
        seq = seq_all[i:i + EVAL_BATCH].to(device)
        cond = cond_all[i:i + EVAL_BATCH].to(device)
        logits = model(seq, cond)
        logits[:, 0] = -1e30
        _, topk = torch.topk(logits, kmax, dim=-1)
        out.append(topk.cpu())
        del logits
    return torch.cat(out, 0).numpy()


def determine_arm_e_branch(device):
    """Independently re-executes Gate A'1's reload procedure (imported functions, not the
    frozen script's main(), so no frozen-adjacent output file is touched)."""
    if not os.path.exists(CKPT_PATH):
        return 'E-ANALYTIC', {'reason': 'checkpoint missing', 'ckpt_path': CKPT_PATH}
    with open(os.path.join(REPO_ROOT, 'outputs/pilotA_train_meta.json')) as f:
        train_meta = json.load(f)
    n_items = train_meta['n_items']; n_genre_tokens = train_meta['n_genre_tokens']
    genre_lut, vocab = load_genre_lookup(n_items)
    model = ControlSASRec(n_items, n_genre_tokens, hidden=HIDDEN).to(device)
    try:
        model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
    except Exception as e:
        return 'E-ANALYTIC', {'reason': f'load failed: {e}', 'ckpt_path': CKPT_PATH}
    model.eval()
    test = load_split('test')
    te_seq, te_tgt = to_tensors(test)
    te_cond_null = torch.full_like(te_tgt, NULL_INDEX)
    uncond_preds = batched_top100(model, te_seq, te_cond_null, device)
    uncond_hr5 = per_example_metrics(uncond_preds, te_tgt.numpy())['HR@5'].mean() * 100
    diff = uncond_hr5 - REF_UNCOND_HR5
    branch_ok = abs(diff) <= TOL_PP_ARM_E
    info = {'reload_unconditioned_HR@5': round(float(uncond_hr5), 4),
            'reference_unconditioned_HR@5': REF_UNCOND_HR5, 'diff_pp': round(float(diff), 4),
            'tol_pp': TOL_PP_ARM_E, 'reproduces': bool(branch_ok)}
    return ('E-MEASURED' if branch_ok else 'E-ANALYTIC'), info, model, genre_lut


def main():
    t0 = time.time()
    check_gpu_idle('CONTROL-T4 Stage A M4A harness pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # ---- Arm E branch (first action, before any timing) ----
    branch_result = determine_arm_e_branch(device)
    arm_e_branch = branch_result[0]
    arm_e_info = branch_result[1]
    print(f'[M4A] Arm E branch: {arm_e_branch} -- {arm_e_info}', flush=True)
    control_model = branch_result[2] if len(branch_result) > 2 else None
    genre_lut = branch_result[3].to(device) if len(branch_result) > 3 else None

    # ---- Bar SC2 fidelity anchor (M4A calibration error) ----
    n_items = load_meta()['n_items']
    lookups, panel, name2idx = C1.load_attribute_data(device)
    match_vectors, _ = C1.build_match_vectors(lookups, panel, name2idx, device)
    model = C1.load_frozen_backbone(device, n_items)

    va = to_tensors(load_split('val')); te = to_tensors(load_split('test'))
    va = (va[0].to(device), va[1].to(device)); te = (te[0].to(device), te[1].to(device))
    lam_full_sc2, _ = S3M.compute_lambda_full(model, te[0], device, match_vectors, n_items)
    cal_sc2, _ = S3M.calibrator_gate(model, match_vectors, va, te, device, lam_full_sc2)
    sc2_ok = abs(cal_sc2['calib_overall_pp'] - M4A_CALIB_ANCHOR_PP) <= 0.001
    print(f"[M4A] Bar SC2: frozen={M4A_CALIB_ANCHOR_PP:.6f}pp rederived={cal_sc2['calib_overall_pp']:.6f}pp "
          f"ok={sc2_ok}", flush=True)
    if not sc2_ok:
        print('[M4A] Bar SC2 FAILED -- hard stop, per PREREG §7.', flush=True)
        json.dump({'dataset': 'm4a', 'stop': True, 'reason': 'SC2 fidelity failed'},
                   open(os.path.join(OUT, 'stageA_m4a_serving.json'), 'w'), indent=2)
        return 1

    # ---- Setup for Arms A/B/C/D ----
    with open(T2M.STAGE1_JSON) as f:
        stage1 = json.load(f)
    lambda_full_type = stage1['lambda_full_by_type']

    calib_npz = np.load(T2M.CALIB_CURVES_NPZ)
    calibrators = {}
    for req in C1.SINGLE_REQUESTS:
        rid = req['id']
        sat = calib_npz[f'{rid}__val_sat']; lam = calib_npz[f'{rid}__val_lam']
        order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds='clip', increasing=True)
        iso.fit(sat[order], lam[order])
        calibrators[rid] = iso

    te_seq, te_tgt = te
    n_test = te_seq.shape[0]

    # ---- deterministic (user, single-request) cycling for A/B/D ----
    rng = np.random.default_rng(1997)
    n_needed = N_REPS + N_WARMUP
    user_perm = rng.permutation(n_test)[:n_needed]
    panel19 = C1.SINGLE_REQUESTS
    req_cycle = [panel19[i % len(panel19)] for i in range(n_needed)]

    # ---- COLD logits are computed fresh each rep; WARM logits are pre-cached per user ----
    distinct_users = sorted(set(int(u) for u in user_perm))
    cached_logits = {}
    with torch.no_grad():
        for u in distinct_users:
            lg = model(te_seq[u:u + 1])
            lg[:, 0] = -1e30
            cached_logits[u] = lg[0].clone()
    print(f'[M4A] cached logits for {len(distinct_users)} distinct users (WARM) ({time.time()-t0:.0f}s)', flush=True)

    cells = []

    def add_cell(arm, cache, lat_ms, peak_rss, peak_vram, extra=None):
        s = summarize_latencies(lat_ms)
        s.update({'arm': arm, 'dataset': 'm4a', 'cache': cache, 'peak_rss_gib': peak_rss,
                   'peak_vram_mib': peak_vram})
        if extra:
            s.update(extra)
        cells.append(s)
        print(f"  [M4A] arm={arm} cache={cache} median_ms={s['median_ms']:.4f} p95_ms={s['p95_ms']:.4f} "
              f"n={s['n_timed']} ({time.time()-t0:.0f}s)", flush=True)

    # ==== Arm A: B-lambda, global table ====
    for cache_mode in ('COLD', 'WARM'):
        idx = [0]

        def fn(cache_mode=cache_mode, idx=idx):
            i = idx[0]; idx[0] += 1
            u = int(user_perm[i]); req = req_cycle[i]
            atype, aval = req['attrs'][0]
            lam = lambda_full_type[atype]
            vec = match_vectors[(atype, aval)]
            if cache_mode == 'COLD':
                with torch.no_grad():
                    logits = model(te_seq[u:u + 1])
                    logits[:, 0] = -1e30
                    boosted = logits[0] + lam * vec
            else:
                boosted = cached_logits[u] + lam * vec
            tp = torch.topk(boosted, 10).indices
            return tp.cpu().numpy()

        lat, rss, vram = time_reps(fn, N_REPS, N_WARMUP, device)
        add_cell('A', cache_mode, lat, rss, vram)

    # ==== Arm B: calibrator, single attribute ====
    for cache_mode in ('COLD', 'WARM'):
        idx = [0]

        def fn(cache_mode=cache_mode, idx=idx):
            i = idx[0]; idx[0] += 1
            u = int(user_perm[i]); req = req_cycle[i]
            rid = req['id']
            atype, aval = req['attrs'][0]
            lam = float(calibrators[rid].predict([TARGET_SAT_FOR_ARM_B])[0])
            vec = match_vectors[(atype, aval)]
            if cache_mode == 'COLD':
                with torch.no_grad():
                    logits = model(te_seq[u:u + 1])
                    logits[:, 0] = -1e30
                    boosted = logits[0] + lam * vec
            else:
                boosted = cached_logits[u] + lam * vec
            tp = torch.topk(boosted, 10).indices
            return tp.cpu().numpy()

        lat, rss, vram = time_reps(fn, N_REPS, N_WARMUP, device)
        add_cell('B', cache_mode, lat, rss, vram)

    # ==== Arm D: B-filter, hard cascade ====
    for cache_mode in ('COLD', 'WARM'):
        idx = [0]

        def fn(cache_mode=cache_mode, idx=idx):
            i = idx[0]; idx[0] += 1
            u = int(user_perm[i]); req = req_cycle[i]
            mask, _, _ = C1.build_cascade_filter_mask(req['attrs'], match_vectors, device)
            if cache_mode == 'COLD':
                with torch.no_grad():
                    logits = model(te_seq[u:u + 1])
                    logits[:, 0] = -1e30
                    masked = torch.where(mask, logits[0], torch.full_like(logits[0], -1e30))
            else:
                masked = torch.where(mask, cached_logits[u], torch.full_like(cached_logits[u], -1e30))
            tp = torch.topk(masked, 10).indices
            return tp.cpu().numpy()

        lat, rss, vram = time_reps(fn, N_REPS, N_WARMUP, device)
        add_cell('D', cache_mode, lat, rss, vram)

    # ==== Arm C: composer, multi-attribute (COLD only, 18 timed reps per DECISION8) ====
    va_seq, va_tgt = va
    composed_cycle = list(C1.COMPOSED_REQUESTS)
    warmup_reqs = [composed_cycle[0], composed_cycle[0]]
    timed_reqs = composed_cycle
    idx_c = [0]
    iters_record = []

    def fn_c(idx_c=idx_c, pool=None):
        i = idx_c[0]; idx_c[0] += 1
        req = pool[i]
        attrs = req['attrs']
        u = int(user_perm[i % len(user_perm)])
        target = 0.6
        lam = {(a, v): float(calibrators[f'{a}:{v}'].predict([target])[0]) for a, v in attrs}
        n_it = 0
        for it in range(T2M.MAX_ITER):
            n_it += 1
            means = C2.composed_fixed_lambda_means(model, va_seq, va_tgt, device, attrs, match_vectors, lam)
            errs = {k: target - means['per_attr_sat'][f'{k[0]}:{k[1]}'] for k in lam}
            if all(abs(e) <= T2M.TOL for e in errs.values()):
                break
            for k in lam:
                lam[k] = lam[k] + T2M.K_MULT * lambda_full_type[k[0]] * errs[k]
        with torch.no_grad():
            logits = model(te_seq[u:u + 1])
            logits[:, 0] = -1e30
            boost = torch.zeros_like(logits[0])
            for (a, v), l in lam.items():
                boost = boost + l * match_vectors[(a, v)]
            boosted = logits[0] + boost
        tp = torch.topk(boosted, 10).indices
        iters_record.append(n_it)
        return tp.cpu().numpy()

    for _ in range(N_WARMUP_C):
        fn_c(idx_c=[0], pool=warmup_reqs)
    idx_c[0] = 0
    iters_record.clear()
    if device == 'cuda':
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    lat_c = np.empty(N_REPS_C)
    peak_rss_c = 0.0
    from common_a import rss_gib
    for i in range(N_REPS_C):
        if device == 'cuda':
            torch.cuda.synchronize()
        tt0 = time.perf_counter()
        fn_c(idx_c=idx_c, pool=timed_reqs)
        if device == 'cuda':
            torch.cuda.synchronize()
        tt1 = time.perf_counter()
        lat_c[i] = (tt1 - tt0) * 1000.0
        peak_rss_c = max(peak_rss_c, rss_gib())
    peak_vram_c = (torch.cuda.max_memory_allocated() / 2**20) if device == 'cuda' else 0.0
    add_cell('C', 'COLD', lat_c, peak_rss_c, peak_vram_c,
             extra={'composer_mean_iters': float(np.mean(iters_record)),
                    'composer_iters_per_request': iters_record})
    cells.append({'arm': 'C', 'dataset': 'm4a', 'cache': 'WARM', 'not_applicable': True,
                   'reason': 'no cached-probe code path in the committed M4A composer mechanism'})
    print(f"  [M4A] Arm C WARM: not_applicable (no probe cache in committed mechanism)", flush=True)

    # ==== Arm E: conditioned, single pass (COLD only, M4A only) ====
    if arm_e_branch == 'E-MEASURED' and control_model is not None:
        idx_e = [0]

        def fn_e(idx_e=idx_e):
            i = idx_e[0]; idx_e[0] += 1
            u = int(user_perm[i])
            with torch.no_grad():
                seq = te_seq[u:u + 1]
                tgt = te_tgt[u:u + 1]
                cond = genre_lut[tgt.to(device)]
                logits = control_model(seq, cond)
                logits[:, 0] = -1e30
            tp = torch.topk(logits[0], 10).indices
            return tp.cpu().numpy()

        lat_e, rss_e, vram_e = time_reps(fn_e, N_REPS, N_WARMUP, device)
        add_cell('E', 'COLD', lat_e, rss_e, vram_e, extra={'measured': True})

        # P5 support: unconditioned pass on the SAME model, for the tie-band comparison
        idx_e0 = [0]

        def fn_e0(idx_e0=idx_e0):
            i = idx_e0[0]; idx_e0[0] += 1
            u = int(user_perm[i])
            with torch.no_grad():
                seq = te_seq[u:u + 1]
                cond = torch.full((1,), NULL_INDEX, dtype=torch.long, device=device)
                logits = control_model(seq, cond)
                logits[:, 0] = -1e30
            tp = torch.topk(logits[0], 10).indices
            return tp.cpu().numpy()

        lat_e0, rss_e0, vram_e0 = time_reps(fn_e0, N_REPS, N_WARMUP, device)
        add_cell('E_unconditioned', 'COLD', lat_e0, rss_e0, vram_e0, extra={'measured': True})
    else:
        # E-ANALYTIC proxy: one forward pass of the frozen plain SASRec backbone
        idx_ep = [0]

        def fn_ep(idx_ep=idx_ep):
            i = idx_ep[0]; idx_ep[0] += 1
            u = int(user_perm[i])
            with torch.no_grad():
                logits = model(te_seq[u:u + 1])
                logits[:, 0] = -1e30
            tp = torch.topk(logits[0], 10).indices
            return tp.cpu().numpy()

        lat_ep, rss_ep, vram_ep = time_reps(fn_ep, N_REPS, N_WARMUP, device)
        add_cell('E', 'COLD', lat_ep, rss_ep, vram_ep, extra={'measured': False, 'proxy': True})

    payload = {'dataset': 'm4a', 'stop': False,
               'arm_e_branch': arm_e_branch, 'arm_e_branch_info': arm_e_info,
               'bar_sc2': {'anchor_pp': M4A_CALIB_ANCHOR_PP, 'rederived_pp': cal_sc2['calib_overall_pp'], 'ok': sc2_ok},
               'cells': cells, 'elapsed_s': time.time() - t0}
    json.dump(payload, open(os.path.join(OUT, 'stageA_m4a_serving.json'), 'w'), indent=2, default=_json_default)
    print(f'[M4A] DONE in {time.time()-t0:.0f}s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
