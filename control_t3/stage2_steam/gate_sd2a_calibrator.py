"""CONTROL-T3 Stage 2 SD2a — calibration gate on the selected Steam backbone.

Faithful replication of Gate C2a/S2a: per-attribute-value isotonic (satisfaction->lambda)
calibrator, FIT ON VALIDATION only, evaluated on TEST. Bars (verbatim): overall mean calibration
error <=5pp absolute AND >=50% relative reduction vs B-lambda, BOTH on the fine 200-point grid
from the start (density is standard now, not an adaptation — per claim 28). Panel = the
pre-declared Steam SD2a panel (8 genres + 3 log-price points + 3 pop tiers = 14 values) x targets
{20,40,60,80}%, value-weighted. Samples: seed-1997 N_VAL/N_TEST = 20,000.

Adaptation budget: 1 (Amendment A3) — not needed if the from-the-start fine grid passes.

Run:  python control_t3/stage2_steam/gate_sd2a_calibrator.py
"""
import os
import sys
import json
import time
from datetime import date

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "control_t3", "stage2_steam"))
sys.path.insert(0, REPO)
import common_steam as CS

OUT = CS.OUT
OUT_JSON = os.path.join(OUT, "sd2a_calibrator_results.json")
GATE_JSON = os.path.join(OUT, "gate_sd2a_results.json")
DECISION_MD = os.path.join(REPO, "outputs", "DECISION7.md")

TARGETS = [0.20, 0.40, 0.60, 0.80]
GRID_N = 200
GRID_MAX_MULT = 1.3
BLAM_S_GRID = list(np.linspace(0.0, GRID_MAX_MULT, 200))
GATE_REL, GATE_ABS = 0.50, 5.0


def main():
    t0 = time.time()
    from probes.common_safety import check_gpu_idle
    check_gpu_idle("SD2a calibrator pre-launch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone, sel, n_items1 = CS.load_selected_backbone(device)
    lookups, lmeta = CS.load_lookups()
    mv, pools = CS.build_match_vectors(lookups, lmeta, device)
    reqs = CS.single_requests(lmeta)
    keyid = {r["id"]: r["attrs"][0] for r in reqs}
    attr_type_of = {r["attrs"][0]: r["attrs"][0][0] for r in reqs}
    atypes = ["genres", "price", "pop_tier"]

    va_seqs, va_tgt = CS.sample_split("val", CS.N_VAL)
    te_seqs, te_tgt = CS.sample_split("test", CS.N_TEST)
    print(f"[SD2a] backbone={sel} val={len(va_seqs)} test={len(te_seqs)}", flush=True)

    lam_full, _ = CS.compute_lambda_full(backbone, va_seqs, device, mv, attr_type_of)
    print(f"[SD2a] lambda_full: { {k: round(v,3) for k,v in lam_full.items()} } ({time.time()-t0:.0f}s)", flush=True)

    val_grids = {r["id"]: np.linspace(0, lam_full[keyid[r["id"]][0]] * GRID_MAX_MULT, GRID_N) for r in reqs}
    val_curves = CS.sweep_means(backbone, va_seqs, va_tgt, device, val_grids, mv, keyid)
    calib_lam = {}
    for r in reqs:
        rid = r["id"]; sat = val_curves[rid]["satisfaction"]; grid = np.array(val_grids[rid])
        order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds="clip", increasing=True); iso.fit(sat[order], grid[order])
        calib_lam[rid] = [float(iso.predict([t])[0]) for t in TARGETS]
    calib_test = CS.sweep_means(backbone, te_seqs, te_tgt, device, calib_lam, mv, keyid)
    blam_grids = {r["id"]: [s * lam_full[keyid[r["id"]][0]] for s in BLAM_S_GRID] for r in reqs}
    blam_test = CS.sweep_means(backbone, te_seqs, te_tgt, device, blam_grids, mv, keyid)
    print(f"[SD2a] sweeps done ({time.time()-t0:.0f}s)", flush=True)

    calib_errors, calib_tbl = [], {}
    for r in reqs:
        rid = r["id"]; ach = calib_test[rid]["satisfaction"]
        errs = np.abs(ach - np.array(TARGETS)) * 100; calib_errors.extend(errs.tolist())
        calib_tbl[rid] = {"chosen_lambda": calib_lam[rid], "achieved_pct": (ach*100).round(3).tolist(),
                          "err_pp": errs.round(3).tolist(),
                          "HR10_pct": (calib_test[rid]["HR10"]*100).round(3).tolist()}
    calib_overall = float(np.mean(calib_errors))

    blam_errors, blam_tbl = [], {}
    for typ in atypes:
        tks = [r["id"] for r in reqs if keyid[r["id"]][0] == typ]
        type_mean = np.mean([blam_test[k]["satisfaction"] for k in tks], axis=0)
        for t in TARGETS:
            j = int(np.argmin(np.abs(type_mean - t)))
            for k in tks:
                ach = float(blam_test[k]["satisfaction"][j]); err = abs(ach - t)*100
                blam_errors.append(err)
                blam_tbl.setdefault(k, {})[str(t)] = {"s_star": round(BLAM_S_GRID[j], 4),
                                                       "achieved_pct": round(ach*100, 3), "err_pp": round(err, 3)}
    blam_overall = float(np.mean(blam_errors))
    rel = (blam_overall - calib_overall) / blam_overall if blam_overall > 0 else 0.0
    pass_abs, pass_rel = calib_overall <= GATE_ABS, rel >= GATE_REL
    verdict = "PASS" if (pass_abs and pass_rel) else "FAIL"
    per_type = {typ: float(np.mean([e for r in reqs if keyid[r["id"]][0] == typ
                                    for e in calib_tbl[r["id"]]["err_pp"]])) for typ in atypes}

    gate = {"gate": "SD2a", "backbone": sel, "dataset": "steam_wckang",
            "criterion": "calibrator overall mean cal error <=5pp AND >=50% relative vs B-lambda (both fine-grid)",
            "n_val": len(va_seqs), "n_test": len(te_seqs), "seed": CS.SEED,
            "lambda_full_per_type": {k: round(v, 4) for k, v in lam_full.items()},
            "calibrator_overall_pp": calib_overall, "blambda_overall_pp": blam_overall,
            "relative_improvement": rel, "pass_absolute": pass_abs, "pass_relative": pass_rel,
            "per_type_pp": per_type, "verdict": verdict}
    json.dump(gate, open(GATE_JSON, "w"), indent=2)
    json.dump({"gate_SD2a": gate, "targets": TARGETS, "calibrator_table": calib_tbl,
               "blambda_table": blam_tbl, "pool_sizes": {f"{k[0]}:{k[1]}": v for k, v in pools.items()}},
              open(OUT_JSON, "w"), indent=2)
    print("\n" + json.dumps({k: gate[k] for k in ("calibrator_overall_pp", "blambda_overall_pp",
          "relative_improvement", "per_type_pp", "verdict")}, indent=2))

    entry = f"""
## {date.today().isoformat()} — Gate SD2a (Steam calibration, {sel} backbone; per-value isotonic, VAL-fit)

**Bars (verbatim):** calibrator overall mean cal error <=5pp AND >=50% relative vs B-lambda, both
on the fine 200-pt grid. Panel = 8 genres + 3 log-price + 3 pop tiers (14 values) x {{20,40,60,80}}%,
value-weighted. Samples: seed-{CS.SEED} VAL/TEST {len(va_seqs)}/{len(te_seqs)}. lambda_full per type:
{json.dumps({k: round(v,3) for k,v in lam_full.items()})}.

**Numbers:** calibrator overall = {calib_overall:.3f}pp; B-lambda overall = {blam_overall:.3f}pp
(nearest global operating point, fine s-grid); relative improvement = {rel*100:.1f}% (needs >=50%);
absolute {calib_overall:.3f}pp (needs <=5pp). Per-type calibrator error:
{json.dumps({k: round(v,3) for k,v in per_type.items()})}.

**Verdict: {verdict}.** Backbone selected by SD1 = {sel}. Full detail in `sd2a_calibrator_results.json`.
"""
    with open(DECISION_MD, "a") as f:
        f.write(entry)
    print(f"\nGate SD2a: {verdict} ({time.time()-t0:.0f}s)")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
