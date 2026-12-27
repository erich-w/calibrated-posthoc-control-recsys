"""CONTROL-T3 Stage 1 — Gate X1 calibrator (claim-28 deconfound on the M4A item-kNN backbone).

Runs the frozen C2a calibrator MECHANISM (per-attribute-value isotonic satisfaction->lambda, fit
on VALIDATION, evaluated on TEST) unchanged, on the SPARSE-SCORE item-kNN backbone built on M4A
(control_t3/stage1_x1/backbone_itemknn_m4a.py), at TWO pre-registered grids:
  - COARSE (X1-P1): Phase-1 grid GRID_N=20 over [0,1.3*lambda_full]; B-lambda = Phase-1 11-pt
    S_GRID (lambda = s*lambda_full). This is the naive Phase-1 port.
  - DENSE  (X1-P2): GRID_N=200; B-lambda = 200-pt fine s-grid (the S2a densification).
Panel = the M4A C2a panel (19 values: 10 genre + 3 novelty_tier + 6 va) x targets {20,40,60,80}%,
value-weighted. Bars = C2a's: calibrator overall <=5pp absolute AND >=50% relative vs B-lambda.

Pre-registered predictions (see DECISION7 X1 pre-registration): X1-P1 = coarse calibrator overall
error EXCEEDS 5pp; X1-P2 = dense calibrator PASSES both bars. Verdict logic per DECISION7.

Read-only on all frozen artifacts (backbone S cache, W1a not used here, M4A splits). Run:
    python control_t3/stage1_x1/gate_x1_calibrator.py
"""
import os
import sys
import json
import time
from datetime import date

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.isotonic import IsotonicRegression

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "control_t1", "stage1_baselines"))
sys.path.insert(0, os.path.join(REPO, "control_t2", "s2_amazon"))
sys.path.insert(0, os.path.join(REPO, "thesis_phase1", "w1_baselines"))

import common as C1                       # M4A match vectors + panel
from common_amz import ItemKNNBackbone, score_curve, compute_lambda_full, KTOP  # generic item-kNN harness

OUT = os.path.join(REPO, "control_t3", "outputs")
S_CACHE = os.path.join(OUT, "x1_itemknn_S_m4a.npz")
OUT_JSON = os.path.join(OUT, "x1_deconfound_results.json")
DECISION_MD = os.path.join(REPO, "outputs", "DECISION7.md")

TARGETS = [0.20, 0.40, 0.60, 0.80]
GRID_MAX_MULT = 1.3
GATE_REL_IMPROVE = 0.50
GATE_ABS_PP = 5.0
ATTR_TYPES = ["genre", "novelty_tier", "va"]


def load_S():
    z = np.load(S_CACHE)
    return sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))


def hist_of(split_list):
    return [x["audio_seq"][x["audio_seq"] > 0].astype(np.int64) for x in split_list]


@torch.no_grad()
def sweep_means(backbone, seqs, targets, device, value_grids, mv, keyid):
    """Per value_key, sweep its lambda grid; base scores computed once per batch. Accumulate on
    GPU, sync once. value_grids/keyid map req-id -> (atype,aval). Returns {rid: {'satisfaction'}}."""
    n = len(seqs)
    acc = {rid: torch.zeros(len(g), device=device) for rid, g in value_grids.items()}
    EVAL_BATCH = 512
    for i in range(0, n, EVAL_BATCH):
        batch = seqs[i:i + EVAL_BATCH]
        base = backbone.scores_dense(batch)
        for rid, grid in value_grids.items():
            vec = mv[keyid[rid]]
            for li, lam in enumerate(grid):
                tp = torch.topk(base + lam * vec, KTOP, dim=1).indices
                acc[rid][li] += (vec[tp] > 0).float().mean(1).sum()
        del base
    return {rid: {"satisfaction": (acc[rid] / n).cpu().numpy(), "lambda_grid": list(g)}
            for rid, g in value_grids.items()}


def run_grid(tag, grid_n, blam_s_grid, backbone, va_seqs, va_tgt, te_seqs, te_tgt, device,
             mv, reqs, keyid, attr_type_of, lam_full, t0):
    # VAL fit
    val_grids = {r["id"]: np.linspace(0, lam_full[keyid[r["id"]][0]] * GRID_MAX_MULT, grid_n) for r in reqs}
    val_curves = sweep_means(backbone, va_seqs, va_tgt, device, val_grids, mv, keyid)
    calib_lambdas = {}
    for r in reqs:
        rid = r["id"]; sat = val_curves[rid]["satisfaction"]; grid = np.array(val_grids[rid])
        order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds="clip", increasing=True); iso.fit(sat[order], grid[order])
        calib_lambdas[rid] = [float(iso.predict([t])[0]) for t in TARGETS]
    calib_test = sweep_means(backbone, te_seqs, te_tgt, device, calib_lambdas, mv, keyid)
    # B-lambda test at the s-grid
    blam_grids = {r["id"]: [s * lam_full[keyid[r["id"]][0]] for s in blam_s_grid] for r in reqs}
    blam_test = sweep_means(backbone, te_seqs, te_tgt, device, blam_grids, mv, keyid)

    calib_errors, calib_tbl = [], {}
    for r in reqs:
        rid = r["id"]; ach = calib_test[rid]["satisfaction"]
        errs = np.abs(ach - np.array(TARGETS)) * 100
        calib_errors.extend(errs.tolist())
        calib_tbl[rid] = {"achieved_pct": (ach * 100).round(3).tolist(), "err_pp": errs.round(3).tolist()}
    calib_overall = float(np.mean(calib_errors))

    blam_errors = []
    for typ in ATTR_TYPES:
        tks = [r["id"] for r in reqs if keyid[r["id"]][0] == typ]
        type_mean = np.mean([blam_test[k]["satisfaction"] for k in tks], axis=0)
        for t in TARGETS:
            j = int(np.argmin(np.abs(type_mean - t)))
            for k in tks:
                blam_errors.append(abs(float(blam_test[k]["satisfaction"][j]) - t) * 100)
    blam_overall = float(np.mean(blam_errors))

    rel = (blam_overall - calib_overall) / blam_overall if blam_overall > 0 else 0.0
    per_type = {typ: float(np.mean([e for r in reqs if keyid[r["id"]][0] == typ
                                    for e in calib_tbl[r["id"]]["err_pp"]])) for typ in ATTR_TYPES}
    print(f"[X1:{tag}] calib={calib_overall:.3f}pp blam={blam_overall:.3f}pp rel={rel*100:.1f}% "
          f"({time.time()-t0:.0f}s)", flush=True)
    return {"grid_n": grid_n, "blam_s_grid_n": len(blam_s_grid),
            "calibrator_overall_pp": calib_overall, "blambda_overall_pp": blam_overall,
            "relative_improvement": rel, "pass_abs_5pp": calib_overall <= GATE_ABS_PP,
            "pass_rel_50pct": rel >= GATE_REL_IMPROVE, "per_type_pp": per_type,
            "calibrator_table": calib_tbl}


def main():
    t0 = time.time()
    from probes.common_safety import check_gpu_idle
    check_gpu_idle("CONTROL-T3 Gate X1 calibrator pre-launch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from legacy_io.loaders import load_meta, load_split
    n_items = int(load_meta()["n_items"]); n_items1 = n_items + 1

    lookups, panel, name2idx = C1.load_attribute_data(device)
    mv, pools = C1.build_match_vectors(lookups, panel, name2idx, device)
    reqs = C1.SINGLE_REQUESTS
    keyid = {r["id"]: r["attrs"][0] for r in reqs}
    attr_type_of = {r["attrs"][0]: r["attrs"][0][0] for r in reqs}

    S = load_S()
    backbone = ItemKNNBackbone(S, n_items1, device)
    va_seqs = hist_of(load_split("val")); te = load_split("test")
    te_seqs = hist_of(te)
    va_tgt = np.array([int(x["target"][0]) for x in load_split("val")], dtype=np.int64)
    te_tgt = np.array([int(x["target"][0]) for x in te], dtype=np.int64)
    print(f"[X1] val={len(va_seqs)} test={len(te_seqs)} device={device}", flush=True)

    lam_full, spreads = compute_lambda_full(backbone, va_seqs, device, mv, attr_type_of)
    print(f"[X1] lambda_full per type: { {k: round(v,4) for k,v in lam_full.items()} }", flush=True)

    coarse = run_grid("coarse20", 20, list(C1.S_GRID), backbone, va_seqs, va_tgt, te_seqs, te_tgt,
                      device, mv, reqs, keyid, attr_type_of, lam_full, t0)
    dense = run_grid("dense200", 200, list(np.linspace(0.0, GRID_MAX_MULT, 200)), backbone,
                     va_seqs, va_tgt, te_seqs, te_tgt, device, mv, reqs, keyid, attr_type_of, lam_full, t0)

    # ---- pre-registered predictions ----
    x1_p1 = coarse["calibrator_overall_pp"] > GATE_ABS_PP           # coarse fails (>5pp)?
    x1_p2 = dense["pass_abs_5pp"] and dense["pass_rel_50pct"]        # dense passes both bars?

    if x1_p1 and x1_p2:
        verdict = "CLAIM28-CONFIRMED-DECONFOUNDED"
        action = ("Coarse-grid naive port FAILS and the dense grid PASSES on the M4A item-kNN "
                  "(sparse-score) backbone, exactly as on Amazon item-kNN — the scaling requirement "
                  "tracks the SPARSE-SCORE CLASS, not the Amazon dataset. Upgrade claim 28 wording; "
                  "narrow Ch. 9 item 10's confound caveat.")
    elif not x1_p1:
        verdict = "CLAIM28-WRONG-AS-STATED"
        action = ("The Phase-1 coarse grid ALREADY passes on the M4A item-kNN backbone — the "
                  "densification requirement is dataset-linked (Amazon), not backbone-class-linked. "
                  "Revise claim 28 toward the data. Reportable finding, not a program failure.")
    else:  # x1_p1 and not x1_p2
        verdict = "CLAIM-C3-SCOPE-NARROWS"
        action = ("Coarse fails but the dense grid does NOT recover a PASS on this cell — the "
                  "calibrator mechanism does not fully port here; claim C3's 'backbone-robust' "
                  "scope loses this cell. Reported plainly.")

    out = {"gate": "X1", "backbone": "item_knn_cosine_cooccurrence", "dataset": "m4a_onion",
           "panel": "M4A C2a panel (19 values x 4 targets {20,40,60,80}%, value-weighted)",
           "lambda_full_per_type": {k: round(v, 4) for k, v in lam_full.items()},
           "coarse_grid_X1P1": coarse, "dense_grid_X1P2": dense,
           "X1_P1_coarse_exceeds_5pp": bool(x1_p1), "X1_P2_dense_passes_bars": bool(x1_p2),
           "verdict": verdict}
    json.dump(out, open(OUT_JSON, "w"), indent=2)
    print("\n" + json.dumps({k: out[k] for k in
          ("X1_P1_coarse_exceeds_5pp", "X1_P2_dense_passes_bars", "verdict")}, indent=2))

    entry = f"""
## {date.today().isoformat()} — Gate X1 VERDICT (claim-28 deconfound; item-kNN calibrator on M4A)

**Bars (C2a's, verbatim):** calibrator overall mean calibration error <=5pp absolute AND >=50%
relative reduction vs B-lambda, on the M4A C2a panel (19 values x 4 targets, value-weighted).
lambda_full per type (item-kNN, re-derived on VAL): {json.dumps({k: round(v,4) for k,v in lam_full.items()})}.

**Coarse grid (X1-P1; calibrator GRID_N=20, B-lambda Phase-1 11-pt S_GRID):** calibrator overall
= {coarse['calibrator_overall_pp']:.3f}pp, B-lambda = {coarse['blambda_overall_pp']:.3f}pp,
rel = {coarse['relative_improvement']*100:.1f}%. Per-type calib: {json.dumps({k: round(v,2) for k,v in coarse['per_type_pp'].items()})}.
**X1-P1 (coarse exceeds 5pp): {x1_p1}** (predicted: True).

**Dense grid (X1-P2; calibrator GRID_N=200, B-lambda 200-pt fine s-grid):** calibrator overall
= {dense['calibrator_overall_pp']:.3f}pp, B-lambda = {dense['blambda_overall_pp']:.3f}pp,
rel = {dense['relative_improvement']*100:.1f}% (needs >=50%); absolute {dense['calibrator_overall_pp']:.3f}pp
(needs <=5pp). Per-type calib: {json.dumps({k: round(v,2) for k,v in dense['per_type_pp'].items()})}.
**X1-P2 (dense passes both bars): {x1_p2}** (predicted: True).

**Verdict: {verdict}.**

**Action / thesis modification:** {action} (§7.2 and Ch. 9). Substrate + degeneracy(0%) + leakage
audit in `x1_backbone_itemknn_m4a_results.json`; full numbers in `x1_deconfound_results.json`.
"""
    with open(DECISION_MD, "a") as f:
        f.write(entry)
    print(f"\nGate X1: {verdict}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
