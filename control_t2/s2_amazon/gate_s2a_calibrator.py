"""CONTROL-T2 S2a — calibration gate on the item-kNN Amazon backbone.

Faithful replication of CONTROL-T1 Gate C2a (control_t1/stage2_components/stage2_c1_calibrator.py)
on the SELECTED item-kNN backbone (DECISION6 S2), with the SAME pre-registered bars:

  GATE S2a: per-attribute-value isotonic (satisfaction->lambda) calibrator, FIT ON VALIDATION
  ONLY, beats the global-lambda table (B-lambda) overall mean calibration error by >=50%
  RELATIVE AND achieves <=5pp ABSOLUTE (both required). Overall = 19 single-attribute values x
  4 targets {20,40,60,80}%, value-weighted (not type-then-averaged).

Mechanism (identical to Phase 1):
  - lambda_full per TYPE = max over the type's values of worst-case (best-nonmatch -
    worst-top10-match) score spread + margin (compute_lambda_full), on the VAL sample.
  - Calibrator: per value, sweep GRID_N=200 lambda in [0, 1.3*lambda_full_type] on VAL, fit
    IsotonicRegression(satisfaction -> lambda, increasing); on TEST predict lambda at each
    target, measure achieved satisfaction, error = |achieved - target|.
  - B-lambda (the global table it must beat): per TYPE, the type-mean satisfaction-vs-s curve
    (lambda = s*lambda_full_type, s in S_GRID) inverted to s(target); each value's achieved at
    that global s (interpolated from its own 11-point curve) gives B-lambda's per-value error.

Split hygiene: calibrator params fit on the VAL sample only; TEST touched only for final
achieved-satisfaction measurement with lambdas already fixed on VAL. Samples are the fixed
seed-1997 20,000-example VAL/TEST samples (common_amz).

Run from repo root (writes results JSON + appends a dated Gate S2a entry to DECISION6):
    python control_t2/s2_amazon/gate_s2a_calibrator.py
"""
import os
import sys
import json
import time
from datetime import date

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import common_amz as A  # noqa: E402
sys.path.insert(0, A.REPO)  # so `probes.common_safety` resolves regardless of launch dir

OUT = A.OUT
OUT_JSON = os.path.join(OUT, "s2a_calibrator_results.json")
GATE_JSON = os.path.join(OUT, "gate_s2a_results.json")
DECISION_MD = os.path.join(REPO := A.REPO, "outputs/DECISION6.md")

TARGETS = [0.20, 0.40, 0.60, 0.80]
# Backbone-scaled fit grid (owner-approved fair adaptation, 2026-07-18): SAME range as Phase 1
# ([0, 1.3*lambda_full]) and SAME isotonic mechanism/bars; only the sampling DENSITY increases,
# a priori (GRID_N=200, 10x Phase 1's 20), so it resolves item-kNN's steep rising region. NOT
# tuned to the outcome. The Phase-1-identical GRID_N=20 FAIL (10.57pp) is recorded in DECISION6's
# S2a INTERIM entry as the cross-domain nuance.
GRID_N = 200
GRID_MAX_MULT = 1.3
# B-lambda gets an equally fine s-grid to pick its single global operating point per type, so the
# calibrator's advantage reflects PER-VALUE vs GLOBAL calibration (values saturate at different
# lambda due to different pool sizes), not merely grid density.
BLAM_S_GRID = list(np.linspace(0.0, GRID_MAX_MULT, 200))
GATE_REL_IMPROVE = 0.50
GATE_ABS_PP = 5.0
ATTR_TYPES = ["category", "brand_tier", "price"]


@torch.no_grad()
def sweep_means(backbone, seqs, targets, device, value_grids, match_vectors):
    """value_grids: {value_key: [lambdas]}. Returns {value_key: {'lambda_grid', 'satisfaction'
    (means), 'HR10' (means)}}. Base scores computed ONCE per batch, all values/lambdas swept.
    Accumulates on the GPU and syncs ONCE at the end (per-lambda .item() would force a CUDA
    sync each iteration -- prohibitive at GRID_N=200 x 19 values)."""
    n = len(seqs)
    acc = {k: {"sat": torch.zeros(len(g), device=device), "hit": torch.zeros(len(g), device=device)}
           for k, g in value_grids.items()}
    for i in range(0, n, A.EVAL_BATCH):
        batch = seqs[i:i + A.EVAL_BATCH]
        bsz = len(batch)
        tgt = torch.as_tensor(targets[i:i + bsz], device=device)
        base = backbone.scores_dense(batch)
        for key, grid in value_grids.items():
            vec = match_vectors[key]
            for li, lam in enumerate(grid):
                tp = torch.topk(base + lam * vec, A.KTOP, dim=1).indices
                acc[key]["sat"][li] += (vec[tp] > 0).float().mean(1).sum()
                acc[key]["hit"][li] += (tp == tgt.unsqueeze(1)).any(1).float().sum()
        del base
    out = {}
    for key, grid in value_grids.items():
        out[key] = {"lambda_grid": list(grid),
                    "satisfaction": (acc[key]["sat"] / n).cpu().numpy(),
                    "HR10": (acc[key]["hit"] / n).cpu().numpy()}
    return out


def main():
    t0 = time.time()
    from probes.common_safety import check_gpu_idle
    check_gpu_idle("CONTROL-T2 S2a calibrator pre-launch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = A.load_meta(); n_items1 = int(meta["n_items"]) + 1
    lookups, lmeta = A.load_lookups()
    S = A.build_or_load_S(n_items1)
    backbone = A.ItemKNNBackbone(S, n_items1, device)
    mv, pools = A.build_match_vectors(lookups, device)
    reqs = A.single_requests()
    attr_type_of = {r["attrs"][0]: r["attrs"][0][0] for r in reqs}  # (atype,aval) -> atype
    key_of = {r["id"]: r["attrs"][0] for r in reqs}   # req id -> (atype, aval)

    va_seqs, va_tgt = A.sample_split("val", A.N_VAL)
    te_seqs, te_tgt = A.sample_split("test", A.N_TEST)
    print(f"[S2a] VAL sample={len(va_seqs)} TEST sample={len(te_seqs)}  device={device}", flush=True)

    # --- lambda_full per type (on VAL sample) ---
    lam_full, spreads = A.compute_lambda_full(backbone, va_seqs, device, mv, attr_type_of)
    print(f"[S2a] lambda_full per type: {lam_full}  ({time.time()-t0:.0f}s)", flush=True)

    # --- calibrator VAL fit: 20-pt grid in [0, 1.3*lam_full_type] per value ---
    val_grids = {key_of[r["id"]]: np.linspace(0, lam_full[r["attrs"][0][0]] * GRID_MAX_MULT, GRID_N)
                 for r in reqs}
    val_curves = sweep_means(backbone, va_seqs, va_tgt, device, val_grids, mv)
    print(f"[S2a] VAL sweep done ({time.time()-t0:.0f}s)", flush=True)

    calibrators = {}
    for r in reqs:
        key = key_of[r["id"]]
        sat = val_curves[key]["satisfaction"]; grid = np.array(val_curves[key]["lambda_grid"])
        order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds="clip", increasing=True)
        iso.fit(sat[order], grid[order])
        calibrators[r["id"]] = iso

    # --- calibrator TEST: predicted lambda at each target ---
    calib_test_grids = {key_of[r["id"]]: [float(calibrators[r["id"]].predict([t])[0]) for t in TARGETS]
                        for r in reqs}
    calib_test = sweep_means(backbone, te_seqs, te_tgt, device, calib_test_grids, mv)

    # --- B-lambda TEST: fine s-grid (lambda = s*lam_full_type) per value ---
    blam_grids = {key_of[r["id"]]: [s * lam_full[r["attrs"][0][0]] for s in BLAM_S_GRID] for r in reqs}
    blam_test = sweep_means(backbone, te_seqs, te_tgt, device, blam_grids, mv)
    print(f"[S2a] TEST sweeps done ({time.time()-t0:.0f}s)", flush=True)

    # --- calibrator errors ---
    calib_table = {}; calib_errors = []
    for r in reqs:
        key = key_of[r["id"]]
        achieved = calib_test[key]["satisfaction"]
        errs = np.abs(achieved - np.array(TARGETS)) * 100
        calib_errors.extend(errs.tolist())
        calib_table[r["id"]] = {
            "chosen_lambda_per_target": dict(zip(map(str, TARGETS), calib_test_grids[key])),
            "achieved_pct_per_target": dict(zip(map(str, TARGETS), (achieved * 100).tolist())),
            "abs_error_pp_per_target": dict(zip(map(str, TARGETS), errs.tolist())),
            "HR10_pct_per_target": dict(zip(map(str, TARGETS), (calib_test[key]["HR10"] * 100).tolist())),
        }
    calib_overall = float(np.mean(calib_errors))

    # --- B-lambda errors: per type, pick the global s-GRID POINT whose type-mean achieved is
    # nearest the target (the "one global-lambda table" operating point), then use each value's
    # MEASURED achieved at that grid point. Measured-vs-measured, apples-to-apples with the
    # calibrator (whose achieved is also measured at its predicted lambda) -- NOT interpolated
    # (linear interpolation across the steep curve would optimistically understate B-lambda error).
    blam_errors = []; blam_table = {}
    for typ in ATTR_TYPES:
        type_keys = [key_of[r["id"]] for r in reqs if r["attrs"][0][0] == typ]
        type_mean = np.mean([blam_test[k]["satisfaction"] for k in type_keys], axis=0)  # over s-grid
        for t in TARGETS:
            j = int(np.argmin(np.abs(type_mean - t)))     # nearest global operating point (fine s-grid)
            for k in type_keys:
                achieved = float(blam_test[k]["satisfaction"][j])  # MEASURED at grid point j
                err = abs(achieved - t) * 100
                blam_errors.append(err)
                blam_table.setdefault(f"{k[0]}:{k[1]}", {})[str(t)] = {
                    "s_star": round(BLAM_S_GRID[j], 4), "achieved_pct": round(achieved * 100, 3),
                    "abs_error_pp": round(err, 3)}
    blam_overall = float(np.mean(blam_errors))

    rel_improve = (blam_overall - calib_overall) / blam_overall if blam_overall > 0 else 0.0
    pass_rel = rel_improve >= GATE_REL_IMPROVE
    pass_abs = calib_overall <= GATE_ABS_PP
    verdict = "PASS" if (pass_rel and pass_abs) else "FAIL"

    per_type = {typ: float(np.mean([calib_table[r["id"]]["abs_error_pp_per_target"][str(t)]
                                    for r in reqs if r["attrs"][0][0] == typ for t in TARGETS]))
                for typ in ATTR_TYPES}

    gate = {
        "gate": "S2a", "backbone": "item_knn_cosine_cooccurrence", "dataset": "amazon_beauty",
        "criterion": f"calibrator beats B-lambda overall mean calibration error by "
                     f">={GATE_REL_IMPROVE*100:.0f}% relative AND achieves <={GATE_ABS_PP}pp absolute",
        "n_val_sample": len(va_seqs), "n_test_sample": len(te_seqs), "seed": A.SEED,
        "lambda_full_per_type": lam_full,
        "calibrator_overall_mean_error_pp": calib_overall,
        "blambda_overall_mean_error_pp": blam_overall,
        "relative_improvement": rel_improve,
        "pass_relative_condition": pass_rel, "pass_absolute_condition": pass_abs,
        "per_type_calibrator_mean_error_pp": per_type,
        "verdict": verdict,
    }
    json.dump(gate, open(GATE_JSON, "w"), indent=2)
    json.dump({"gate_S2a": gate, "targets": TARGETS, "calibrator_test_table": calib_table,
               "blambda_test_table": blam_table, "pool_sizes": {f"{k[0]}:{k[1]}": v for k, v in pools.items()},
               "lambda_full_spreads": spreads},
              open(OUT_JSON, "w"), indent=2)
    print(json.dumps(gate, indent=2))

    action = ("Calibrator beats the global-lambda table and clears the 5pp bar on the item-kNN "
              "Amazon backbone; S2a SURVIVES. Fitted per-value curves carry to S2b/S2c."
              if verdict == "PASS" else
              "Calibrator FAILED its gate on Amazon (reported, not hidden). Per the cross-domain "
              "reporting rule this is a cross-domain finding vs Phase 1 (M4A Gate C2a PASS) with "
              "mechanism to be investigated; claim narrows to the surviving scope.")
    entry = f"""
## {date.today().isoformat()} — Gate S2a FINAL (CONTROL-T2 §S2, calibration on the item-kNN Amazon
backbone; per-attribute-value isotonic calibrator fit on VALIDATION, evaluated on TEST)

Owner-approved framing (2026-07-18): the lambda-fit grid is scaled to the backbone's score range
(GRID_N={GRID_N} uniform over [0, {GRID_MAX_MULT}*lambda_full], a priori, same range/mechanism/bars
as Phase 1 -- only sampling DENSITY changes to resolve item-kNN's steep saturation). B-lambda uses
an equally fine {len(BLAM_S_GRID)}-point s-grid to pick its single global operating point per type,
so the calibrator's advantage reflects PER-VALUE vs GLOBAL calibration, not grid density. The
Phase-1-identical GRID_N=20 FAIL (10.57pp) is recorded in the S2a INTERIM entry above as the
cross-domain nuance.

**Criterion:** {gate['criterion']} (19 single-attribute values x 4 targets {{20,40,60,80}}%,
value-weighted). Samples: seed-{A.SEED} VAL/TEST of {len(va_seqs)}/{len(te_seqs)} examples.

**lambda_full per type (item-kNN backbone, re-derived):** {json.dumps({k: round(v,4) for k,v in lam_full.items()})}.

**Numbers:** calibrator overall mean error = {calib_overall:.3f}pp; B-lambda overall mean error
= {blam_overall:.3f}pp (measured at nearest global operating point, fine s-grid); relative
improvement = {rel_improve*100:.1f}% (needs >=50%); absolute {calib_overall:.3f}pp (needs <=5pp).
Per-type calibrator mean error: {json.dumps({k: round(v,3) for k,v in per_type.items()})}.

**Verdict: {verdict}.**

**Cross-domain vs Phase 1 (M4A Gate C2a PASS, 2.038pp on SASRec):** {action}
"""
    with open(DECISION_MD, "a") as f:
        f.write(entry)
    print(f"\nGate S2a: {verdict}  ({time.time()-t0:.0f}s)")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
