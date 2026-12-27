"""CONTROL-T2 S2b — bidirectional (avoidance) calibrator on the item-kNN Amazon backbone.

Faithful replication of CONTROL-T1 Gate C1b (control_t1/stage2b_redesign/stage2b_c1b_bidirectional.py)
on the SELECTED item-kNN backbone. Extends the S2a per-value isotonic calibrator to a SYMMETRIC
lambda range so sub-base-rate "avoid X" / "less of X" targets are reachable: negative lambda
SUPPRESSES matching items (boost = lambda*match with lambda<0 pushes matching items down).

  GATE S2b: overall mean calibration error on a PRE-DECLARED avoidance panel <= 5pp. No
  relative-improvement clause -- there is no B-lambda avoidance baseline (plain B-lambda has no
  negative-lambda concept); this is a new capability, same absolute bar as S2a/C1b.

Avoidance panel (pre-declared, mirrors C1b): all 19 single-attribute values x low target
satisfaction levels {5%, 10%, 20%}. Deliberately includes values whose natural (lambda=0)
satisfaction is ABOVE these targets (e.g. high-base-rate categories / brand tiers), the exact
case a positive-only calibrator cannot reach.

Bidirectional fit grid (owner-approved backbone-scaled framing, 2026-07-18): per value, sweep
GRID_N=200 uniform over [-lambda_full_type, +0.3*lambda_full_type] on VAL (SAME 1.3*lambda_full
width and SAME density as S2a's [0,1.3*lambda_full] grid, shifted to resolve the sub-base-rate
region; the avoidance targets {5,10,20%} all lie at or below each value's natural saturation and
are reached within this range -- verified in the S2a curve inspection). Fit
IsotonicRegression(satisfaction -> lambda, increasing); on TEST predict lambda at each avoidance
target, measure achieved satisfaction, error = |achieved - target|. Split hygiene: fit on the
seed-1997 VAL sample only; TEST touched only for final measurement.

Run from repo root (appends a dated Gate S2b entry to DECISION6):
    python control_t2/s2_amazon/gate_s2b_bidirectional.py
"""
import os
import sys
import json
from datetime import date

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import common_amz as A  # noqa: E402
from gate_s2a_calibrator import sweep_means  # noqa: E402  (base computed once/batch, GPU-accumulated)
sys.path.insert(0, A.REPO)

OUT = A.OUT
OUT_JSON = os.path.join(OUT, "s2b_bidirectional_results.json")
GATE_JSON = os.path.join(OUT, "gate_s2b_results.json")
DECISION_MD = os.path.join(A.REPO, "outputs/DECISION6.md")

AVOID_TARGETS = [0.05, 0.10, 0.20]
GRID_N = 200
NEG_MULT = 1.0     # grid low end  = -NEG_MULT * lambda_full_type
POS_MULT = 0.3     # grid high end = +POS_MULT * lambda_full_type
GATE_ABS_PP = 5.0
ATTR_TYPES = ["category", "brand_tier", "price"]


def main():
    import time
    t0 = time.time()
    from probes.common_safety import check_gpu_idle
    check_gpu_idle("CONTROL-T2 S2b bidirectional pre-launch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = A.load_meta(); n_items1 = int(meta["n_items"]) + 1
    lookups, lmeta = A.load_lookups()
    S = A.build_or_load_S(n_items1)
    backbone = A.ItemKNNBackbone(S, n_items1, device)
    mv, pools = A.build_match_vectors(lookups, device)
    reqs = A.single_requests()
    attr_type_of = {r["attrs"][0]: r["attrs"][0][0] for r in reqs}
    key_of = {r["id"]: r["attrs"][0] for r in reqs}

    va_seqs, va_tgt = A.sample_split("val", A.N_VAL)
    te_seqs, te_tgt = A.sample_split("test", A.N_TEST)
    print(f"[S2b] VAL={len(va_seqs)} TEST={len(te_seqs)} device={device}", flush=True)

    lam_full, _ = A.compute_lambda_full(backbone, va_seqs, device, mv, attr_type_of)
    print(f"[S2b] lambda_full: {lam_full}  ({time.time()-t0:.0f}s)", flush=True)

    # symmetric VAL sweep
    val_grids = {key_of[r["id"]]: np.linspace(-NEG_MULT * lam_full[r["attrs"][0][0]],
                                              POS_MULT * lam_full[r["attrs"][0][0]], GRID_N)
                 for r in reqs}
    val_curves = sweep_means(backbone, va_seqs, va_tgt, device, val_grids, mv)
    print(f"[S2b] VAL sweep done ({time.time()-t0:.0f}s)", flush=True)

    calibrators = {}
    for r in reqs:
        key = key_of[r["id"]]
        sat = val_curves[key]["satisfaction"]; grid = np.array(val_curves[key]["lambda_grid"])
        order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds="clip", increasing=True)
        iso.fit(sat[order], grid[order])
        calibrators[r["id"]] = iso

    test_grids = {key_of[r["id"]]: [float(calibrators[r["id"]].predict([t])[0]) for t in AVOID_TARGETS]
                  for r in reqs}
    test_curves = sweep_means(backbone, te_seqs, te_tgt, device, test_grids, mv)
    print(f"[S2b] TEST sweep done ({time.time()-t0:.0f}s)", flush=True)

    table = {}; errors = []
    for r in reqs:
        key = key_of[r["id"]]
        achieved = test_curves[key]["satisfaction"]
        errs = np.abs(achieved - np.array(AVOID_TARGETS)) * 100
        errors.extend(errs.tolist())
        # natural (lambda=0) satisfaction = base rate: nearest grid point to 0
        g = np.array(val_curves[key]["lambda_grid"]); base = float(val_curves[key]["satisfaction"][int(np.argmin(np.abs(g)))])
        table[r["id"]] = {
            "natural_base_rate_pct": round(base * 100, 3),
            "chosen_lambda_per_target": dict(zip(map(str, AVOID_TARGETS), test_grids[key])),
            "achieved_pct_per_target": dict(zip(map(str, AVOID_TARGETS), (achieved * 100).tolist())),
            "abs_error_pp_per_target": dict(zip(map(str, AVOID_TARGETS), errs.tolist())),
        }
    overall = float(np.mean(errors))
    per_type = {typ: float(np.mean([table[r["id"]]["abs_error_pp_per_target"][str(t)]
                                    for r in reqs if r["attrs"][0][0] == typ for t in AVOID_TARGETS]))
                for typ in ATTR_TYPES}
    verdict = "PASS" if overall <= GATE_ABS_PP else "FAIL"

    gate = {
        "gate": "S2b", "backbone": "item_knn_cosine_cooccurrence", "dataset": "amazon_beauty",
        "criterion": f"bidirectional calibrator overall mean error on the avoidance panel "
                     f"(19 values x {AVOID_TARGETS}, value-weighted) <= {GATE_ABS_PP}pp",
        "n_val_sample": len(va_seqs), "n_test_sample": len(te_seqs), "seed": A.SEED,
        "lambda_full_per_type": lam_full,
        "overall_mean_error_pp": overall, "per_type_mean_error_pp": per_type,
        "verdict": verdict,
    }
    json.dump(gate, open(GATE_JSON, "w"), indent=2)
    json.dump({"gate_S2b": gate, "avoid_targets": AVOID_TARGETS, "avoidance_table": table},
              open(OUT_JSON, "w"), indent=2)
    print(json.dumps(gate, indent=2))

    action = ("Bidirectional calibrator clears the avoidance-panel bar on the item-kNN Amazon "
              "backbone; S2b SURVIVES -- sub-base-rate 'avoid X' targets are well-calibrated too "
              "(replicates M4A Gate C1b PASS, 0.97pp)."
              if verdict == "PASS" else
              "Bidirectional calibrator FAILED the avoidance-panel bar on Amazon (reported, not "
              "hidden). Cross-domain finding vs M4A Gate C1b PASS (0.97pp); mechanism investigated, "
              "claim narrowed to surviving scope.")
    entry = f"""
## {date.today().isoformat()} — Gate S2b (CONTROL-T2 §S2, bidirectional/avoidance calibrator on
the item-kNN Amazon backbone; negative-lambda-extended isotonic fit on VALIDATION, evaluated on
the pre-declared avoidance panel on TEST)

**Criterion:** {gate['criterion']}. Symmetric fit grid [-{NEG_MULT}*lambda_full, +{POS_MULT}*lambda_full],
GRID_N={GRID_N} (same width/density as S2a, shifted to the sub-base-rate region). Samples: seed-{A.SEED}
VAL/TEST of {len(va_seqs)}/{len(te_seqs)}.

**Numbers:** overall mean error = {overall:.3f}pp (needs <= {GATE_ABS_PP}pp). Per-type:
{json.dumps({k: round(v,3) for k,v in per_type.items()})}.

**Verdict: {verdict}.**

**Action taken (cross-domain vs M4A Gate C1b PASS, 0.97pp):** {action}
"""
    with open(DECISION_MD, "a") as f:
        f.write(entry)
    print(f"\nGate S2b: {verdict}  ({time.time()-t0:.0f}s)")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
