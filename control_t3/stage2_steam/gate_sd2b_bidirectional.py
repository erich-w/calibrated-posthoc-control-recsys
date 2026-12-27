"""CONTROL-T3 Stage 2 SD2b — bidirectional/avoidance calibrator on the selected Steam backbone.

Faithful replication of Gate C1b/S2b: extend the per-value isotonic calibrator to a SYMMETRIC
lambda range [-lambda_full_type, +0.3*lambda_full_type] so sub-base-rate 'avoid X' targets are
reachable (negative lambda SUPPRESSES matching items). Pre-declared avoidance panel = all 14
single-attribute values x low targets {5,10,20}% (includes sub-base-rate targets per type, e.g.
high-base-rate genres / HEAD tier). Bar (verbatim): overall mean error <= 5pp (no relative clause
— plain B-lambda has no negative-lambda concept; this is a new capability, absolute bar only).

Run:  python control_t3/stage2_steam/gate_sd2b_bidirectional.py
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
OUT_JSON = os.path.join(OUT, "sd2b_bidirectional_results.json")
GATE_JSON = os.path.join(OUT, "gate_sd2b_results.json")
DECISION_MD = os.path.join(REPO, "outputs", "DECISION7.md")

AVOID_TARGETS = [0.05, 0.10, 0.20]
GRID_N = 200
NEG_MULT, POS_MULT = 1.0, 0.3
GATE_ABS = 5.0


def main():
    t0 = time.time()
    from probes.common_safety import check_gpu_idle
    check_gpu_idle("SD2b bidirectional pre-launch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone, sel, _ = CS.load_selected_backbone(device)
    lookups, lmeta = CS.load_lookups()
    mv, pools = CS.build_match_vectors(lookups, lmeta, device)
    reqs = CS.single_requests(lmeta)
    keyid = {r["id"]: r["attrs"][0] for r in reqs}
    attr_type_of = {r["attrs"][0]: r["attrs"][0][0] for r in reqs}
    atypes = ["genres", "price", "pop_tier"]

    va_seqs, va_tgt = CS.sample_split("val", CS.N_VAL)
    te_seqs, te_tgt = CS.sample_split("test", CS.N_TEST)
    lam_full, _ = CS.compute_lambda_full(backbone, va_seqs, device, mv, attr_type_of)
    print(f"[SD2b] backbone={sel} lambda_full={ {k: round(v,3) for k,v in lam_full.items()} }", flush=True)

    val_grids = {r["id"]: np.linspace(-NEG_MULT * lam_full[keyid[r["id"]][0]],
                                      POS_MULT * lam_full[keyid[r["id"]][0]], GRID_N) for r in reqs}
    val_curves = CS.sweep_means(backbone, va_seqs, va_tgt, device, val_grids, mv, keyid)
    calib_lam = {}
    for r in reqs:
        rid = r["id"]; sat = val_curves[rid]["satisfaction"]; grid = np.array(val_grids[rid])
        order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds="clip", increasing=True); iso.fit(sat[order], grid[order])
        calib_lam[rid] = [float(iso.predict([t])[0]) for t in AVOID_TARGETS]
    test_curves = CS.sweep_means(backbone, te_seqs, te_tgt, device, calib_lam, mv, keyid)

    errors, table = [], {}
    for r in reqs:
        rid = r["id"]; ach = test_curves[rid]["satisfaction"]
        errs = np.abs(ach - np.array(AVOID_TARGETS)) * 100; errors.extend(errs.tolist())
        g = np.array(val_grids[rid]); base = float(val_curves[rid]["satisfaction"][int(np.argmin(np.abs(g)))])
        table[rid] = {"natural_base_rate_pct": round(base*100, 3), "chosen_lambda": calib_lam[rid],
                      "achieved_pct": (ach*100).round(3).tolist(), "err_pp": errs.round(3).tolist()}
    overall = float(np.mean(errors))
    per_type = {typ: float(np.mean([e for r in reqs if keyid[r["id"]][0] == typ
                                    for e in table[r["id"]]["err_pp"]])) for typ in atypes}
    verdict = "PASS" if overall <= GATE_ABS else "FAIL"

    gate = {"gate": "SD2b", "backbone": sel, "dataset": "steam_wckang",
            "criterion": f"bidirectional calibrator overall mean error on avoidance panel "
                         f"(14 values x {AVOID_TARGETS}, value-weighted) <= {GATE_ABS}pp",
            "n_val": len(va_seqs), "n_test": len(te_seqs), "lambda_full_per_type": {k: round(v,4) for k,v in lam_full.items()},
            "overall_mean_error_pp": overall, "per_type_pp": per_type, "verdict": verdict}
    json.dump(gate, open(GATE_JSON, "w"), indent=2)
    json.dump({"gate_SD2b": gate, "avoid_targets": AVOID_TARGETS, "avoidance_table": table},
              open(OUT_JSON, "w"), indent=2)
    print("\n" + json.dumps({k: gate[k] for k in ("overall_mean_error_pp", "per_type_pp", "verdict")}, indent=2))

    entry = f"""
## {date.today().isoformat()} — Gate SD2b (Steam bidirectional/avoidance, {sel} backbone)

**Bar (verbatim):** {gate['criterion']}. Symmetric fit grid [-{NEG_MULT}*lambda_full, +{POS_MULT}*lambda_full],
GRID_N={GRID_N}. Samples seed-{CS.SEED} VAL/TEST {len(va_seqs)}/{len(te_seqs)}.
**Numbers:** overall mean error = {overall:.3f}pp (needs <= {GATE_ABS}pp). Per-type:
{json.dumps({k: round(v,3) for k,v in per_type.items()})}.
**Verdict: {verdict}.** Detail in `sd2b_bidirectional_results.json`.
"""
    with open(DECISION_MD, "a") as f:
        f.write(entry)
    print(f"\nGate SD2b: {verdict} ({time.time()-t0:.0f}s)")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
