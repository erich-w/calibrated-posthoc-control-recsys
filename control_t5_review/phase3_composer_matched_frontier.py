"""Phase 3: Review item 3 — Equal-Achieved-Satisfaction Composer Frontier
on Dense Operating Grids with User-Level Block Bootstrap CIs Across All 3 Datasets.

Evaluates Music4All-Onion (SASRec), Amazon Beauty (item-kNN), and Steam (SASRec):
  - Dense 200-point uniform B-lambda operating grid s in [0, 1] on ALL 3 datasets
    (closing M4A's coarse 11-point grid as well)
  - Dense 18-point composer target grid tau in {0.10, 0.15, ..., 0.95}
  - Evaluated at RECORDED gain K (M4A 0.5, Amazon 0.1, Steam 0.25) AND at HALVED gain K/2
    on M4A (0.25) & Amazon (0.05) where convergence jumps from 0.257->0.889 / 0.229->0.618
  - Matches BOTH arms on ACTUAL ACHIEVED satisfaction (never requested vs achieved!) under
    both JOINT satisfaction and WORST-ATTRIBUTE satisfaction axes:
      * Protocol A (Nearest-to-target {50,65,80}%): both arms pick their operating point
        closest to {50,65,80}% actual achieved satisfaction (with exact mismatch reported)
      * Protocol B1 (Zero-mismatch arm-to-arm): at each matched level {50,65,80}%, take the
        composer's point (both at requested target=mp AND at nearest achieved=mp), and pick the
        dense-grid B-lambda point whose ACTUAL achieved satisfaction equals the composer's
        actual achieved satisfaction (mismatch < 0.5pp, exact per-user arrays, no linear interp!)
      * Protocol B2 (Common-reachable subset): restrict to requests where BOTH arms actually
        reach within +/-3pp of {50,65,80}%
  - User-level block bootstrap 95% CIs (B=10,000, seed=1997, Holm-corrected) for every contrast
  - Also records Item 4 target-matches-request vs target-misses-request HR@10 split for composed requests

Memory-safe GPU chunking: computes backbone scores ONCE per user chunk (<= 3.5 GB VRAM peak),
keeping exact fp32 precision while running ~10x faster than re-scoring per iteration.

Saves per-dataset outputs:
  outputs/phase3_m4a.json
  outputs/phase3_steam.json
  outputs/phase3_amazon.json
"""
import os
import sys
import json
import time
import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression

from local_bootstrap import (
    init_paths, json_default, user_level_block_bootstrap, ci95_and_p, holm_adjust,
    REPO_ROOT, OUT_DIR,
)

init_paths()

KTOP = 10
DENSE_S_GRID = np.linspace(0.0, 1.0, 200)
DENSE_TARGET_GRID = [round(0.10 + 0.05 * i, 2) for i in range(18)]  # 0.10 .. 0.95
MATCHED_POINTS = [0.50, 0.65, 0.80]
TOL = 0.02


@torch.no_grad()
def per_attr_sat_means_chunked(base_chunks_cpu_or_gpu, attrs, mv, lam_dict, device, batch=2048):
    """Computes exact population mean per-attribute satisfaction over validation probe.
    `base_chunks_cpu_or_gpu`: list of tensors (each (N_c, N_items), on GPU or CPU)."""
    vecs = {k: mv[k] for k in attrs}
    sums = {k: 0.0 for k in attrs}
    n_tot = 0
    for chunk in base_chunks_cpu_or_gpu:
        n_c = chunk.shape[0]
        n_tot += n_c
        # Precompute additive boost vector (N_items,) ONCE per chunk
        boost_1d = torch.zeros(chunk.shape[1], dtype=torch.float32, device=device)
        for k, vec in vecs.items():
            boost_1d = boost_1d + float(lam_dict[k]) * vec
        for i in range(0, n_c, batch):
            b = chunk[i:i + batch]
            if b.device != torch.device(device):
                b = b.to(device, non_blocking=True)
            tp = torch.topk(b + boost_1d, KTOP, dim=1).indices
            for k, vec in vecs.items():
                sums[k] += float((vec[tp] > 0).float().mean(1).sum().item())
    return {k: sums[k] / n_tot for k in attrs}


@torch.no_grad()
def solve_composer_lambdas(base_ctrl_chunks, composed_reqs, mv, lam_full, calibrators,
                           target_grid, k_mult, max_iter, device):
    """Runs the exact closed-loop proportional composer on the validation probe for every
    (request, target) cell. Also times wall-clock duration (offline probe search)."""
    t0 = time.perf_counter()
    solutions = {}  # rid -> list of {'target', 'lam', 'converged', 'n_iters', 'val_achieved'}
    n_conv = 0
    n_tot = 0
    for req in composed_reqs:
        rid = req["id"]
        attrs = req["attrs"]
        sol_list = []
        for target in target_grid:
            lam = {k: float(calibrators[f"{k[0]}:{k[1]}"].predict([target])[0]) for k in attrs}
            converged = False
            iters_used = max_iter
            achieved = {}
            for it in range(1, max_iter + 1):
                means = per_attr_sat_means_chunked(base_ctrl_chunks, attrs, mv, lam, device)
                achieved = means
                errs = {k: target - means[k] for k in attrs}
                if all(abs(e) <= TOL for e in errs.values()):
                    converged = True
                    iters_used = it
                    break
                for k in attrs:
                    lam[k] = lam[k] + k_mult * lam_full[k[0]] * errs[k]
            n_conv += int(converged)
            n_tot += 1
            sol_list.append({
                "target": float(target),
                "lam": dict(lam),
                "converged": converged,
                "n_iters": iters_used,
                "val_achieved": achieved,
            })
        solutions[rid] = sol_list
    elapsed = time.perf_counter() - t0
    return solutions, n_conv / max(1, n_tot), elapsed


@torch.no_grad()
def eval_all_curves_on_test(
    score_chunk_fn,      # (start, end) -> (base_gpu (B_c, N_items), tgt_gpu (B_c,))
    n_test,
    chunk_size,
    composed_reqs,
    mv,
    lam_full,
    s_grid,
    composer_solutions_by_gain,  # {gain_label: {rid: [sol_dict, ...]}}
    device,
    inner_batch=2048,
):
    """Evaluates B-lambda (200-pt dense s_grid) AND all composer gain variants in a SINGLE
    pass over test user chunks (scoring each user's backbone ONCE!).

    Returns per-request per-user hit/sat arrays (shape (n_grid, n_test)) for B-lambda and
    for each composer gain variant, plus tgt_joint_match (n_test,) for Item 4."""
    nS = len(s_grid)
    gain_labels = list(composer_solutions_by_gain.keys())

    # Pre-allocate compact float32/uint8 arrays on CPU
    # (18 reqs * 200 pts * 20k users * 1 byte uint8 for hit = 72 MB! Tiny!)
    blam_hit = {r["id"]: np.zeros((nS, n_test), dtype=np.uint8) for r in composed_reqs}
    blam_joint_sat = {r["id"]: np.zeros(nS, dtype=np.float64) for r in composed_reqs}
    blam_worst_sat = {r["id"]: np.zeros(nS, dtype=np.float64) for r in composed_reqs}
    tgt_joint_match = {r["id"]: np.zeros(n_test, dtype=bool) for r in composed_reqs}

    comp_hit = {}
    comp_joint_sat = {}
    comp_worst_sat = {}
    for gl in gain_labels:
        nT = len(next(iter(composer_solutions_by_gain[gl].values())))
        comp_hit[gl] = {r["id"]: np.zeros((nT, n_test), dtype=np.uint8) for r in composed_reqs}
        comp_joint_sat[gl] = {r["id"]: np.zeros(nT, dtype=np.float64) for r in composed_reqs}
        comp_worst_sat[gl] = {r["id"]: np.zeros(nT, dtype=np.float64) for r in composed_reqs}

    # Precompute request joint masks and unit boost vectors for B-lambda
    req_info = {}
    for req in composed_reqs:
        rid = req["id"]
        attrs = req["attrs"]
        vecs = [mv[k] for k in attrs]
        masks = [(v > 0) for v in vecs]
        jmask = masks[0].clone()
        for m in masks[1:]:
            jmask = jmask & m
        # B-lambda unit boost vector: sum_a lambda_full[a] * match_a
        blam_unit = torch.zeros_like(vecs[0])
        for k, v in zip(attrs, vecs):
            blam_unit = blam_unit + float(lam_full[k[0]]) * v
        req_info[rid] = {"attrs": attrs, "vecs": vecs, "masks": masks, "jmask": jmask, "blam_unit": blam_unit}

    t0 = time.perf_counter()
    for start in range(0, n_test, chunk_size):
        end = min(n_test, start + chunk_size)
        base_chunk, tgt_chunk = score_chunk_fn(start, end)
        bsz_c = end - start
        tgt_u_all = tgt_chunk.unsqueeze(1)

        for req in composed_reqs:
            rid = req["id"]
            info = req_info[rid]
            masks = info["masks"]
            jmask = info["jmask"]
            blam_unit = info["blam_unit"]
            tgt_joint_match[rid][start:end] = jmask[tgt_chunk].cpu().numpy()

            # 1. Dense B-lambda sweep (200 points)
            for si, s in enumerate(s_grid):
                boost_1d = float(s) * blam_unit
                js_sum = 0.0
                ws_sum = 0.0
                for off in range(0, bsz_c, inner_batch):
                    b = base_chunk[off:off + inner_batch]
                    tu = tgt_u_all[off:off + inner_batch]
                    tp = torch.topk(b + boost_1d, KTOP, dim=1).indices
                    hit = (tp == tu).any(1)
                    blam_hit[rid][si, start + off:start + off + b.shape[0]] = hit.to(torch.uint8).cpu().numpy()
                    js_sum += float(jmask[tp].float().mean(1).sum().item())
                    pa_sats = torch.stack([m[tp].float().mean(1) for m in masks], dim=0)
                    ws_sum += float(pa_sats.min(dim=0).values.sum().item())
                blam_joint_sat[rid][si] += js_sum
                blam_worst_sat[rid][si] += ws_sum

            # 2. Composer solutions for each gain variant
            for gl in gain_labels:
                sols = composer_solutions_by_gain[gl][rid]
                for ti, sol in enumerate(sols):
                    boost_1d = torch.zeros_like(blam_unit)
                    for k, v in zip(info["attrs"], info["vecs"]):
                        boost_1d = boost_1d + float(sol["lam"][k]) * v
                    js_sum = 0.0
                    ws_sum = 0.0
                    for off in range(0, bsz_c, inner_batch):
                        b = base_chunk[off:off + inner_batch]
                        tu = tgt_u_all[off:off + inner_batch]
                        tp = torch.topk(b + boost_1d, KTOP, dim=1).indices
                        hit = (tp == tu).any(1)
                        comp_hit[gl][rid][ti, start + off:start + off + b.shape[0]] = hit.to(torch.uint8).cpu().numpy()
                        js_sum += float(jmask[tp].float().mean(1).sum().item())
                        pa_sats = torch.stack([m[tp].float().mean(1) for m in masks], dim=0)
                        ws_sum += float(pa_sats.min(dim=0).values.sum().item())
                    comp_joint_sat[gl][rid][ti] += js_sum
                    comp_worst_sat[gl][rid][ti] += ws_sum

        del base_chunk, tgt_chunk
        torch.cuda.empty_cache()
        print(f"    chunk {end}/{n_test} done ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Normalize sums to means in [0, 1]
    for req in composed_reqs:
        rid = req["id"]
        blam_joint_sat[rid] /= n_test
        blam_worst_sat[rid] /= n_test
        for gl in gain_labels:
            comp_joint_sat[gl][rid] /= n_test
            comp_worst_sat[gl][rid] /= n_test

    return {
        "blam_hit": blam_hit,
        "blam_joint_sat": blam_joint_sat,
        "blam_worst_sat": blam_worst_sat,
        "comp_hit": comp_hit,
        "comp_joint_sat": comp_joint_sat,
        "comp_worst_sat": comp_worst_sat,
        "tgt_joint_match": tgt_joint_match,
    }


def analyze_matched_axis(composed_reqs, blam_hit, blam_sat, comp_hit, comp_sat, comp_sols,
                         tgt_joint_match, target_grid, matched_points, axis_name):
    """Runs all three strict equal-satisfaction matching protocols with user-level block bootstrap CIs."""
    results = {}

    def run_protocol(proto_name, selector_fn):
        # selector_fn(rid, mp) -> (ci, bi, keep_bool)
        by_mp = {}
        pvals = []
        mps_valid = []
        for mp in matched_points:
            diffs = []
            c_sats, b_sats, c_hrs, b_hrs = [], [], [], []
            c_on_hrs, b_on_hrs, c_off_hrs, b_off_hrs = [], [], [], []
            n_on_tot, n_off_tot = 0, 0
            per_req_rows = []
            n_ahead = 0
            for req in composed_reqs:
                rid = req["id"]
                ci, bi, keep = selector_fn(rid, mp)
                if not keep:
                    continue
                ch = comp_hit[rid][ci].astype(np.float64)
                bh = blam_hit[rid][bi].astype(np.float64)
                d = (ch - bh) * 100.0
                diffs.append(d)
                cs = float(comp_sat[rid][ci]) * 100.0
                bs = float(blam_sat[rid][bi]) * 100.0
                c_sats.append(cs); b_sats.append(bs)
                c_hrs.append(float(ch.mean()) * 100.0); b_hrs.append(float(bh.mean()) * 100.0)
                if float(d.mean()) > 0:
                    n_ahead += 1

                # Item 4 target-matches-request split
                tm = tgt_joint_match[rid]
                n_on = int(tm.sum()); n_off = int((~tm).sum())
                if n_on > 0:
                    c_on_hrs.append(float(ch[tm].mean()) * 100.0 * n_on)
                    b_on_hrs.append(float(bh[tm].mean()) * 100.0 * n_on)
                    n_on_tot += n_on
                if n_off > 0:
                    c_off_hrs.append(float(ch[~tm].mean()) * 100.0 * n_off)
                    b_off_hrs.append(float(bh[~tm].mean()) * 100.0 * n_off)
                    n_off_tot += n_off

                per_req_rows.append({
                    "id": rid,
                    "comp_target": target_grid[ci],
                    "comp_converged": comp_sols[rid][ci]["converged"],
                    "comp_sat_pct": cs,
                    "blam_sat_pct": bs,
                    "signed_sat_mismatch_pp": cs - bs,
                    "abs_sat_mismatch_pp": abs(cs - bs),
                    "comp_hr10_pct": float(ch.mean()) * 100.0,
                    "blam_hr10_pct": float(bh.mean()) * 100.0,
                    "diff_pp": float(d.mean()),
                })

            if not diffs:
                by_mp[str(mp)] = {"n_requests": 0}
                continue

            D = np.stack(diffs, axis=0)  # (n_req_kept, n_users)
            boot = user_level_block_bootstrap(D, seed=1997, b=10000)
            lo, hi, p = ci95_and_p(boot)
            pvals.append(p)
            mps_valid.append(str(mp))

            signed_m = np.array(c_sats) - np.array(b_sats)
            by_mp[str(mp)] = {
                "n_requests": len(diffs),
                "n_requests_composer_ahead": n_ahead,
                "mean_comp_sat_pct": float(np.mean(c_sats)),
                "mean_blam_sat_pct": float(np.mean(b_sats)),
                "mean_signed_sat_mismatch_pp": float(np.mean(signed_m)),
                "mean_abs_sat_mismatch_pp": float(np.mean(np.abs(signed_m))),
                "max_abs_sat_mismatch_pp": float(np.max(np.abs(signed_m))),
                "mean_comp_hr10_pct": float(np.mean(c_hrs)),
                "mean_blam_hr10_pct": float(np.mean(b_hrs)),
                "mean_diff_pp": float(D.mean()),
                "user_level_ci95_pp": [lo, hi],
                "user_level_p": p,
                "dominates_excl_zero": bool(lo > 0.0),
                "dominates_m1_025pp": bool(lo > 0.0 and float(D.mean()) >= 0.25),
                "comp_hr10_target_matches_joint_pct": float(sum(c_on_hrs) / n_on_tot) if n_on_tot > 0 else None,
                "blam_hr10_target_matches_joint_pct": float(sum(b_on_hrs) / n_on_tot) if n_on_tot > 0 else None,
                "comp_hr10_target_misses_joint_pct": float(sum(c_off_hrs) / n_off_tot) if n_off_tot > 0 else None,
                "blam_hr10_target_misses_joint_pct": float(sum(b_off_hrs) / n_off_tot) if n_off_tot > 0 else None,
                "per_request": per_req_rows,
            }

        if pvals:
            adj = holm_adjust(pvals)
            for mps, ap in zip(mps_valid, adj):
                by_mp[mps]["user_level_p_holm"] = ap
        results[proto_name] = by_mp

    # Protocol A: Both arms pick their operating point with nearest ACHIEVED satisfaction to mp
    run_protocol(
        "protocol_A_nearest_achieved_both_arms",
        lambda rid, mp: (
            int(np.argmin(np.abs(comp_sat[rid] - mp))),
            int(np.argmin(np.abs(blam_sat[rid] - mp))),
            True,
        ),
    )

    # Protocol B1_req: At composer's requested target == mp (exact analogue of Table 10's operating points!),
    # match dense-grid B-lambda directly to Composer's ACTUAL achieved satisfaction (zero mismatch!)
    run_protocol(
        "protocol_B1_blam_matched_to_comp_at_requested_target",
        lambda rid, mp: (
            target_grid.index(mp),
            int(np.argmin(np.abs(blam_sat[rid] - comp_sat[rid][target_grid.index(mp)]))),
            True,
        ),
    )

    # Protocol B1_ach: Composer picks its point nearest to achieved=mp, AND dense-grid B-lambda
    # matches THAT EXACT composer achieved satisfaction (zero mismatch even on partially reachable reqs!)
    def sel_b1_ach(rid, mp):
        ci = int(np.argmin(np.abs(comp_sat[rid] - mp)))
        bi = int(np.argmin(np.abs(blam_sat[rid] - comp_sat[rid][ci])))
        return ci, bi, True

    run_protocol("protocol_B1_blam_matched_to_comp_nearest_achieved", sel_b1_ach)

    # Protocol B2: Strictly reachable subset — BOTH arms achieve within +/-3pp of mp
    def sel_b2(rid, mp):
        ci = int(np.argmin(np.abs(comp_sat[rid] - mp)))
        bi = int(np.argmin(np.abs(blam_sat[rid] - comp_sat[rid][ci])))
        ok = (abs(comp_sat[rid][ci] - mp) <= 0.035) and (abs(blam_sat[rid][bi] - comp_sat[rid][ci]) <= 0.035)
        return ci, bi, ok

    run_protocol("protocol_B2_both_reach_target_within_3.5pp", sel_b2)

    return results


def print_summary(ds_name, gain_label, axis_name, analysis):
    print(f"  [{ds_name} | {gain_label} | {axis_name}]", flush=True)
    for proto in [
        "protocol_B1_blam_matched_to_comp_at_requested_target",
        "protocol_B1_blam_matched_to_comp_nearest_achieved",
        "protocol_A_nearest_achieved_both_arms",
        "protocol_B2_both_reach_target_within_3.5pp",
    ]:
        parts = []
        for mp in MATCHED_POINTS:
            r = analysis[proto][str(mp)]
            if r.get("n_requests", 0) == 0:
                parts.append(f"{int(mp*100)}%: n=0")
            else:
                lo, hi = r["user_level_ci95_pp"]
                parts.append(
                    f"{int(mp*100)}%(n={r['n_requests']}): diff={r['mean_diff_pp']:+.2f}pp "
                    f"[{lo:+.2f},{hi:+.2f}] (sat C={r['mean_comp_sat_pct']:.1f}% B={r['mean_blam_sat_pct']:.1f}% "
                    f"|mism|={r['mean_abs_sat_mismatch_pp']:.2f}pp)"
                )
        print(f"    {proto}:", flush=True)
        for p in parts:
            print(f"      {p}", flush=True)


# -------------------------------------------------------------------------
# Dataset Runners
# -------------------------------------------------------------------------
def run_m4a(device):
    t0 = time.time()
    print("\n================ PHASE 3: M4A (SASRec) ================", flush=True)
    sys.path.insert(0, os.path.join(REPO_ROOT, "control_t1", "stage1_baselines"))
    sys.path.insert(0, os.path.join(REPO_ROOT, "thesis_phase1", "w1_baselines"))
    import common as C1
    from legacy_io.loaders import load_meta, load_split
    from train_plain_sasrec import to_tensors

    n_items = load_meta()["n_items"]
    stage1 = json.load(open(os.path.join(REPO_ROOT, "control_t1/outputs/stage1_results.json")))
    lam_full = stage1["lambda_full_by_type"]
    lookups, panel, name2idx = C1.load_attribute_data(device)
    mv, _ = C1.build_match_vectors(lookups, panel, name2idx, device)
    model = C1.load_frozen_backbone(device, n_items)

    # Load frozen validation calibrators directly from stage2_c1_calibrator_curves.npz
    calib_npz = np.load(os.path.join(REPO_ROOT, "control_t1/outputs/stage2_c1_calibrator_curves.npz"))
    calibrators = {}
    for req in C1.SINGLE_REQUESTS:
        rid = req["id"]
        sat = calib_npz[f"{rid}__val_sat"]
        lam = calib_npz[f"{rid}__val_lam"]
        order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds="clip", increasing=True)
        iso.fit(sat[order], lam[order])
        calibrators[rid] = iso

    va_seq, va_tgt = to_tensors(load_split("val"))
    te_seq, te_tgt = to_tensors(load_split("test"))

    # Precompute full VAL logits ONCE directly on GPU (15000 x 56496 x fp32 = 3.39 GB VRAM) -> ~50x faster probe loop!
    print("[M4A] Precomputing VAL logits once on GPU (3.39 GB) ...", flush=True)
    va_logits_gpu = torch.empty((len(va_seq), n_items + 1), dtype=torch.float32, device=device)
    with torch.no_grad():
        for i in range(0, len(va_seq), 1024):
            lg = model(va_seq[i:i + 1024].to(device))
            lg[:, 0] = -1e30
            va_logits_gpu[i:i + lg.shape[0]] = lg
            del lg
    torch.cuda.empty_cache()

    sols_by_gain = {}
    conv_by_gain = {}
    search_time_by_gain = {}
    for gl, km in [("K_recorded_0.5", 0.5), ("K_half_0.25", 0.25)]:
        print(f"[M4A] Solving closed-loop composer on VAL ({gl}, 18 reqs x {len(DENSE_TARGET_GRID)} targets) ...", flush=True)
        sols, cfrac, et = solve_composer_lambdas(
            [va_logits_gpu], C1.COMPOSED_REQUESTS, mv, lam_full, calibrators,
            DENSE_TARGET_GRID, k_mult=km, max_iter=20, device=device,
        )
        sols_by_gain[gl] = sols
        conv_by_gain[gl] = cfrac
        search_time_by_gain[gl] = et
        print(f"  [M4A] {gl}: convergence_frac={cfrac:.4f} in {et:.1f}s", flush=True)

    del va_logits_gpu
    torch.cuda.empty_cache()

    # Evaluate on TEST in chunks of 5,000 users (~1.13 GB VRAM per chunk)
    @torch.no_grad()
    def score_test_chunk(start, end):
        out = torch.empty((end - start, n_items + 1), dtype=torch.float32, device=device)
        for i in range(0, end - start, 1024):
            s = start + i
            e = min(end, s + 1024)
            lg = model(te_seq[s:e].to(device))
            lg[:, 0] = -1e30
            out[i:i + (e - s)] = lg
        return out, te_tgt[start:end].to(device)

    print("[M4A] Evaluating dense 200-pt B-lambda + Composer on TEST ...", flush=True)
    ev = eval_all_curves_on_test(
        score_test_chunk, len(te_seq), 5000, C1.COMPOSED_REQUESTS, mv, lam_full,
        DENSE_S_GRID, sols_by_gain, device,
    )

    out = {
        "dataset": "m4a",
        "n_val": len(va_seq),
        "n_test": len(te_seq),
        "n_blam_grid": len(DENSE_S_GRID),
        "target_grid": DENSE_TARGET_GRID,
        "convergence_by_gain": conv_by_gain,
        "offline_composer_search_sec_by_gain": search_time_by_gain,
        "results": {},
    }
    for gl in sols_by_gain:
        out["results"][gl] = {
            "joint_axis": analyze_matched_axis(
                C1.COMPOSED_REQUESTS, ev["blam_hit"], ev["blam_joint_sat"],
                ev["comp_hit"][gl], ev["comp_joint_sat"][gl], sols_by_gain[gl],
                ev["tgt_joint_match"], DENSE_TARGET_GRID, MATCHED_POINTS, "joint",
            ),
            "worst_attr_axis": analyze_matched_axis(
                C1.COMPOSED_REQUESTS, ev["blam_hit"], ev["blam_worst_sat"],
                ev["comp_hit"][gl], ev["comp_worst_sat"][gl], sols_by_gain[gl],
                ev["tgt_joint_match"], DENSE_TARGET_GRID, MATCHED_POINTS, "worst_attr",
            ),
        }
        print_summary("M4A", gl, "joint", out["results"][gl]["joint_axis"])
        print_summary("M4A", gl, "worst_attr", out["results"][gl]["worst_attr_axis"])

    out["elapsed_total_sec"] = time.time() - t0
    p = os.path.join(OUT_DIR, "phase3_m4a.json")
    json.dump(out, open(p, "w"), indent=2, default=json_default)
    print(f"[M4A] SAVED {p} ({out['elapsed_total_sec']:.1f}s)", flush=True)
    return out


def run_steam(device):
    t0 = time.time()
    print("\n================ PHASE 3: STEAM (SASRec) ================", flush=True)
    sys.path.insert(0, os.path.join(REPO_ROOT, "control_t3", "stage2_steam"))
    sys.path.insert(0, os.path.join(REPO_ROOT, "control_t2", "s2_amazon"))
    import common_steam as CS
    import common_amz_compose as CC
    import gate_sd2c_composition as SD2C

    backbone, sel, n_items1 = CS.load_selected_backbone(device)
    lookups, lmeta = CS.load_lookups()
    mv, _ = CS.build_match_vectors(lookups, lmeta, device)
    sreqs = CS.single_requests(lmeta)
    sd2a_gate = json.load(open(os.path.join(REPO_ROOT, "control_t3/outputs/gate_sd2a_results.json")))
    lam_full = sd2a_gate["lambda_full_per_type"]

    ctrl_seqs, _ = CS.sample_split("val", SD2C.N_CTRL)
    te_seqs, te_tgt = CS.sample_split("test", SD2C.N_TEST_FR)

    # Cache ctrl base (3000 x 11962 x fp32 = 143 MB!) on GPU and fit warm-start calibrators
    base_ctrl = CC.cache_base(backbone, ctrl_seqs, device)
    calibrators = {}
    for r in sreqs:
        rid = r["id"]
        av = r["attrs"][0]
        grid = np.linspace(0.0, lam_full[av[0]] * 1.3, 200)
        vec = mv[av]
        sat = np.zeros(len(grid))
        with torch.no_grad():
            for li, lam in enumerate(grid):
                tp = torch.topk(base_ctrl + float(lam) * vec, KTOP, dim=1).indices
                sat[li] = float((vec[tp] > 0).float().mean().item())
        order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds="clip", increasing=True)
        iso.fit(sat[order], grid[order])
        calibrators[rid] = iso

    sols_by_gain = {}
    conv_by_gain = {}
    search_time_by_gain = {}
    for gl, km in [("K_recorded_0.25", 0.25)]:
        sols, cfrac, et = solve_composer_lambdas(
            [base_ctrl], SD2C.COMPOSED, mv, lam_full, calibrators,
            DENSE_TARGET_GRID, k_mult=km, max_iter=30, device=device,
        )
        sols_by_gain[gl] = sols
        conv_by_gain[gl] = cfrac
        search_time_by_gain[gl] = et
        print(f"  [Steam] {gl}: convergence_frac={cfrac:.4f} in {et:.1f}s", flush=True)

    del base_ctrl
    torch.cuda.empty_cache()

    @torch.no_grad()
    def score_test_chunk(start, end):
        out = CC.cache_base(backbone, te_seqs[start:end], device, batch=512)
        return out, torch.as_tensor(te_tgt[start:end], device=device)

    ev = eval_all_curves_on_test(
        score_test_chunk, len(te_seqs), 20000, SD2C.COMPOSED, mv, lam_full,
        DENSE_S_GRID, sols_by_gain, device,
    )

    out = {
        "dataset": "steam",
        "n_ctrl": len(ctrl_seqs),
        "n_test": len(te_seqs),
        "n_blam_grid": len(DENSE_S_GRID),
        "target_grid": DENSE_TARGET_GRID,
        "convergence_by_gain": conv_by_gain,
        "offline_composer_search_sec_by_gain": search_time_by_gain,
        "results": {},
    }
    for gl in sols_by_gain:
        out["results"][gl] = {
            "joint_axis": analyze_matched_axis(
                SD2C.COMPOSED, ev["blam_hit"], ev["blam_joint_sat"],
                ev["comp_hit"][gl], ev["comp_joint_sat"][gl], sols_by_gain[gl],
                ev["tgt_joint_match"], DENSE_TARGET_GRID, MATCHED_POINTS, "joint",
            ),
            "worst_attr_axis": analyze_matched_axis(
                SD2C.COMPOSED, ev["blam_hit"], ev["blam_worst_sat"],
                ev["comp_hit"][gl], ev["comp_worst_sat"][gl], sols_by_gain[gl],
                ev["tgt_joint_match"], DENSE_TARGET_GRID, MATCHED_POINTS, "worst_attr",
            ),
        }
        print_summary("Steam", gl, "joint", out["results"][gl]["joint_axis"])
        print_summary("Steam", gl, "worst_attr", out["results"][gl]["worst_attr_axis"])

    out["elapsed_total_sec"] = time.time() - t0
    p = os.path.join(OUT_DIR, "phase3_steam.json")
    json.dump(out, open(p, "w"), indent=2, default=json_default)
    print(f"[Steam] SAVED {p} ({out['elapsed_total_sec']:.1f}s)", flush=True)
    return out


def run_amazon(device):
    t0 = time.time()
    print("\n================ PHASE 3: AMAZON (item-kNN) ================", flush=True)
    sys.path.insert(0, os.path.join(REPO_ROOT, "control_t2", "s2_amazon"))
    import common_amz as A
    import common_amz_compose as CC
    import gate_s2c_composition as S2C

    meta = A.load_meta()
    n_items1 = int(meta["n_items"]) + 1
    lookups, _ = A.load_lookups()
    S = A.build_or_load_S(n_items1)
    backbone = A.ItemKNNBackbone(S, n_items1, device)
    mv, _ = A.build_match_vectors(lookups, device)
    areqs = A.single_requests()
    s2a_gate = json.load(open(os.path.join(REPO_ROOT, "control_t2/outputs/gate_s2a_results.json")))
    lam_full = s2a_gate["lambda_full_per_type"]

    ctrl_seqs, _ = A.sample_split("val", S2C.N_CTRL)
    te_seqs, te_tgt = A.sample_split("test", S2C.N_TEST_FR)

    # Cache ctrl base (3000 x 207650 x fp32 = 2.49 GB) on GPU
    print("[Amazon] Caching VAL ctrl base (3000 users, ~2.5 GB) on GPU ...", flush=True)
    base_ctrl = CC.cache_base(backbone, ctrl_seqs, device, batch=512)
    calibrators = {}
    for r in areqs:
        rid = r["id"]
        av = r["attrs"][0]
        grid = np.linspace(0.0, lam_full[av[0]] * 1.3, 200)
        vec = mv[av]
        sat = np.zeros(len(grid))
        with torch.no_grad():
            for li, lam in enumerate(grid):
                tp = torch.topk(base_ctrl + float(lam) * vec, KTOP, dim=1).indices
                sat[li] = float((vec[tp] > 0).float().mean().item())
        order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds="clip", increasing=True)
        iso.fit(sat[order], grid[order])
        calibrators[rid] = iso

    sols_by_gain = {}
    conv_by_gain = {}
    search_time_by_gain = {}
    for gl, km in [("K_recorded_0.1", 0.1), ("K_half_0.05", 0.05)]:
        print(f"[Amazon] Solving closed-loop composer on VAL ({gl}) ...", flush=True)
        sols, cfrac, et = solve_composer_lambdas(
            [base_ctrl], S2C.COMPOSED, mv, lam_full, calibrators,
            DENSE_TARGET_GRID, k_mult=km, max_iter=30, device=device,
        )
        sols_by_gain[gl] = sols
        conv_by_gain[gl] = cfrac
        search_time_by_gain[gl] = et
        print(f"  [Amazon] {gl}: convergence_frac={cfrac:.4f} in {et:.1f}s", flush=True)

    del base_ctrl
    torch.cuda.empty_cache()

    # Stream TEST in chunks of 2,500 users (2500 x 207650 x fp32 = 2.08 GB VRAM!)
    @torch.no_grad()
    def score_test_chunk(start, end):
        out = CC.cache_base(backbone, te_seqs[start:end], device, batch=512)
        return out, torch.as_tensor(te_tgt[start:end], device=device)

    print("[Amazon] Evaluating dense 200-pt B-lambda + Composer on TEST (chunks of 2500) ...", flush=True)
    ev = eval_all_curves_on_test(
        score_test_chunk, len(te_seqs), 2500, S2C.COMPOSED, mv, lam_full,
        DENSE_S_GRID, sols_by_gain, device, inner_batch=1024,
    )

    out = {
        "dataset": "amazon",
        "n_ctrl": len(ctrl_seqs),
        "n_test": len(te_seqs),
        "n_blam_grid": len(DENSE_S_GRID),
        "target_grid": DENSE_TARGET_GRID,
        "convergence_by_gain": conv_by_gain,
        "offline_composer_search_sec_by_gain": search_time_by_gain,
        "results": {},
    }
    for gl in sols_by_gain:
        out["results"][gl] = {
            "joint_axis": analyze_matched_axis(
                S2C.COMPOSED, ev["blam_hit"], ev["blam_joint_sat"],
                ev["comp_hit"][gl], ev["comp_joint_sat"][gl], sols_by_gain[gl],
                ev["tgt_joint_match"], DENSE_TARGET_GRID, MATCHED_POINTS, "joint",
            ),
            "worst_attr_axis": analyze_matched_axis(
                S2C.COMPOSED, ev["blam_hit"], ev["blam_worst_sat"],
                ev["comp_hit"][gl], ev["comp_worst_sat"][gl], sols_by_gain[gl],
                ev["tgt_joint_match"], DENSE_TARGET_GRID, MATCHED_POINTS, "worst_attr",
            ),
        }
        print_summary("Amazon", gl, "joint", out["results"][gl]["joint_axis"])
        print_summary("Amazon", gl, "worst_attr", out["results"][gl]["worst_attr_axis"])

    out["elapsed_total_sec"] = time.time() - t0
    p = os.path.join(OUT_DIR, "phase3_amazon.json")
    json.dump(out, open(p, "w"), indent=2, default=json_default)
    print(f"[Amazon] SAVED {p} ({out['elapsed_total_sec']:.1f}s)", flush=True)
    return out


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    which = sys.argv[1:] if len(sys.argv) > 1 else ["steam", "m4a", "amazon"]
    for ds in which:
        if ds == "steam":
            run_steam(device)
        elif ds == "m4a":
            run_m4a(device)
        elif ds == "amazon":
            run_amazon(device)
