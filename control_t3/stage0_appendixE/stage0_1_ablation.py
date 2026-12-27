"""CONTROL-T3 Stage 0.1 — per-value non-isotonic ablation (Appendix E #1).

Question: does the calibrator's win over B-lambda come from per-value GRANULARITY (trivial) or
the ISOTONIC MECHANISM (contribution C1)? We hold the per-value data fixed (the SAME VAL
satisfaction-vs-lambda curves the frozen calibrator was fit on) and swap ONLY the sat->lambda
inversion:
  - PV-NAP: per-value nearest-achieved-point lookup (grid lambda whose VAL satisfaction is
            closest to the target).
  - PV-LIN: per-value linear interpolation of lambda between the two bracketing grid points
            (np.interp over grid points sorted by VAL satisfaction) -- non-isotonic.
The frozen ISOTONIC calibrator is NOT recomputed; its per-value TEST errors and overall are read
verbatim from the committed gate JSONs. We compute ONLY the two new ablations' TEST errors, on
the IDENTICAL test set and harness as the frozen gate, then compare.

Pre-registered interpretation rule (per attribute-value panel, per dataset), isotonic vs the
BETTER (lower-error) ablation, on overall mean |achieved - target| (value-weighted, 19 values x
4 targets {20,40,60,80}%):
  - isotonic beats better ablation by >=1.0pp  -> MECHANISM   (isotonic is a contribution here)
  - within +/-1.0pp                             -> GRANULARITY (win attributed to per-value granularity)
  - isotonic loses by >=1.0pp                   -> GRANULARITY+ (flag for owner review of C1 framing)
No FAIL here -- this is claim-scoping, not existence.

Backbones: frozen M4A W1a SASRec (Phase-1 grid: GRID_N=20, [0,1.3*lambda_full]) and frozen
Amazon item-kNN (200-point grid). Read-only on the frozen backbones; new inference only.

Run:  python control_t3/stage0_appendixE/stage0_1_ablation.py
"""
import os
import sys
import json
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_JSON = os.path.join(REPO, "control_t3", "outputs", "ablation_pv_results.json")
TARGETS = [0.20, 0.40, 0.60, 0.80]


def pv_nap_lambda(grid, val_sat, t):
    """Nearest-achieved-point: grid lambda whose VAL satisfaction is closest to target t."""
    j = int(np.argmin(np.abs(np.asarray(val_sat) - t)))
    return float(grid[j])


def pv_lin_lambda(grid, val_sat, t):
    """Linear interpolation of lambda vs VAL satisfaction (grid pts sorted by satisfaction).
    np.interp clips to the endpoint lambda outside the achieved satisfaction range."""
    grid = np.asarray(grid, dtype=float)
    val_sat = np.asarray(val_sat, dtype=float)
    order = np.argsort(val_sat)
    return float(np.interp(t, val_sat[order], grid[order]))


def summarize(errs_by_value):
    """errs_by_value: {value_id: [err_t20, err_t40, err_t60, err_t80]}. Returns overall mean
    (value-weighted) and flat list."""
    flat = [e for v in errs_by_value.values() for e in v]
    return float(np.mean(flat)), flat


def verdict_rule(iso_overall, nap_overall, lin_overall):
    better = min(nap_overall, lin_overall)
    diff = better - iso_overall            # >0 means isotonic is better (lower error)
    if diff >= 1.0:
        rec = "MECHANISM"
    elif diff <= -1.0:
        rec = "GRANULARITY+"
    else:
        rec = "GRANULARITY"
    return rec, better, diff


# ----------------------------------------------------------------------------- M4A (W1a SASRec)
def run_m4a():
    sys.path.insert(0, os.path.join(REPO, "control_t1", "stage1_baselines"))
    sys.path.insert(0, os.path.join(REPO, "control_t1", "stage2_components"))
    sys.path.insert(0, os.path.join(REPO, "thesis_phase1", "w1_baselines"))
    sys.path.insert(0, REPO)
    from legacy_io.loaders import load_meta
    import common as C1
    import common2 as C2

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_items = load_meta()["n_items"]
    lookups, panel, name2idx = C1.load_attribute_data(device)
    mv, _ = C1.build_match_vectors(lookups, panel, name2idx, device)
    model = C1.load_frozen_backbone(device, n_items)
    (_, _), (te_seq, te_tgt) = C2.fetch_val_test_tensors(device)

    # Frozen calibrator VAL curves + frozen isotonic TEST errors (committed, not recomputed)
    frz = json.load(open(os.path.join(REPO, "control_t1/outputs/stage2_c1_calibrator_results.json")))
    val_curves = frz["val_curves"]
    iso_tbl = frz["test_calibration_table"]
    iso_overall = json.load(open(os.path.join(
        REPO, "control_t1/outputs/gate_c2a_results.json")))["calibrator_overall_mean_error_pp"]

    iso_errs = {rid: [iso_tbl[rid]["abs_error_pp_per_target"][str(t)] for t in TARGETS]
                for rid in iso_tbl}

    nap_errs, lin_errs, detail = {}, {}, {}
    for req in C1.SINGLE_REQUESTS:
        rid = req["id"]; atype, aval = req["attrs"][0]; vec = mv[(atype, aval)]
        grid = np.array(val_curves[rid]["lambda_grid"])
        vsat = np.array(val_curves[rid]["satisfaction"])
        nap_l = [pv_nap_lambda(grid, vsat, t) for t in TARGETS]
        lin_l = [pv_lin_lambda(grid, vsat, t) for t in TARGETS]
        nap_ach = C2.score_curve(model, te_seq, te_tgt, device, vec, nap_l)["satisfaction"]
        lin_ach = C2.score_curve(model, te_seq, te_tgt, device, vec, lin_l)["satisfaction"]
        nap_errs[rid] = (np.abs(nap_ach - np.array(TARGETS)) * 100).tolist()
        lin_errs[rid] = (np.abs(lin_ach - np.array(TARGETS)) * 100).tolist()
        detail[rid] = {"nap_lambda": nap_l, "lin_lambda": lin_l,
                       "nap_err_pp": nap_errs[rid], "lin_err_pp": lin_errs[rid],
                       "iso_err_pp": iso_errs[rid]}
    return finalize("m4a_w1a_sasrec", iso_overall, iso_errs, nap_errs, lin_errs, detail)


# --------------------------------------------------------------------------- Amazon (item-kNN)
def run_amazon():
    sys.path.insert(0, os.path.join(REPO, "control_t2", "s2_amazon"))
    sys.path.insert(0, REPO)
    import common_amz as A

    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = A.load_meta(); n_items1 = int(meta["n_items"]) + 1
    lookups, _ = A.load_lookups()
    S = A.build_or_load_S(n_items1)
    backbone = A.ItemKNNBackbone(S, n_items1, device)
    mv, _ = A.build_match_vectors(lookups, device)
    reqs = A.single_requests()
    attr_type_of = {r["attrs"][0]: r["attrs"][0][0] for r in reqs}

    va_seqs, _ = A.sample_split("val", A.N_VAL)
    te_seqs, te_tgt = A.sample_split("test", A.N_TEST)

    # Reproduce the frozen VAL satisfaction-vs-lambda curves (200-pt grid) to fit the ablations.
    # This reproduces an INTERMEDIATE the frozen calibrator used; it does not touch the frozen
    # verdict. lambda_full per type recomputed identically (compute_lambda_full on VAL).
    GRID_N, GRID_MAX_MULT = 200, 1.3
    lam_full, _ = A.compute_lambda_full(backbone, va_seqs, device, mv, attr_type_of)
    va_tgt = A.sample_split("val", A.N_VAL)[1]

    frz = json.load(open(os.path.join(REPO, "control_t2/outputs/s2a_calibrator_results.json")))
    iso_tbl = frz["calibrator_test_table"]
    iso_overall = json.load(open(os.path.join(
        REPO, "control_t2/outputs/gate_s2a_results.json")))["calibrator_overall_mean_error_pp"]
    iso_errs = {r["id"]: [iso_tbl[r["id"]]["abs_error_pp_per_target"][str(t)] for t in TARGETS]
                for r in reqs}

    nap_errs, lin_errs, detail = {}, {}, {}
    for r in reqs:
        rid = r["id"]; key = r["attrs"][0]; vec = mv[key]
        grid = np.linspace(0, lam_full[key[0]] * GRID_MAX_MULT, GRID_N)
        vsat = A.score_curve(backbone, va_seqs, va_tgt, device, vec, grid)["satisfaction"]
        nap_l = [pv_nap_lambda(grid, vsat, t) for t in TARGETS]
        lin_l = [pv_lin_lambda(grid, vsat, t) for t in TARGETS]
        nap_ach = A.score_curve(backbone, te_seqs, te_tgt, device, vec, nap_l)["satisfaction"]
        lin_ach = A.score_curve(backbone, te_seqs, te_tgt, device, vec, lin_l)["satisfaction"]
        nap_errs[rid] = (np.abs(nap_ach - np.array(TARGETS)) * 100).tolist()
        lin_errs[rid] = (np.abs(lin_ach - np.array(TARGETS)) * 100).tolist()
        detail[rid] = {"nap_lambda": nap_l, "lin_lambda": lin_l,
                       "nap_err_pp": nap_errs[rid], "lin_err_pp": lin_errs[rid],
                       "iso_err_pp": iso_errs[rid]}
    return finalize("amazon_item_knn", iso_overall, iso_errs, nap_errs, lin_errs, detail)


def finalize(dataset, iso_overall, iso_errs, nap_errs, lin_errs, detail):
    nap_overall, _ = summarize(nap_errs)
    lin_overall, _ = summarize(lin_errs)
    rec, better, diff = verdict_rule(iso_overall, nap_overall, lin_overall)
    print(f"[{dataset}] isotonic={iso_overall:.3f}pp  PV-NAP={nap_overall:.3f}pp  "
          f"PV-LIN={lin_overall:.3f}pp  better_ablation={better:.3f}pp  "
          f"diff(better-iso)={diff:+.3f}pp  -> {rec}", flush=True)
    return {
        "dataset": dataset,
        "targets": TARGETS,
        "isotonic_overall_pp_FROZEN": iso_overall,
        "pv_nap_overall_pp": nap_overall,
        "pv_lin_overall_pp": lin_overall,
        "better_ablation_overall_pp": better,
        "diff_better_minus_isotonic_pp": diff,
        "record": rec,
        "interpretation": {"MECHANISM": "isotonic mechanism is a contribution on this dataset",
                           "GRANULARITY": "win attributed to per-value granularity; C1 wording adjusted",
                           "GRANULARITY+": "isotonic loses; flag for owner review of C1 framing"}[rec],
        "per_value": detail,
    }


def main():
    t0 = time.time()
    sys.path.insert(0, REPO)
    from probes.common_safety import check_gpu_idle
    check_gpu_idle("CONTROL-T3 Stage 0.1 ablation pre-launch")
    results = {"gate": "Stage0.1_pv_ablation", "rule_pp": 1.0}
    results["m4a"] = run_m4a()
    torch.cuda.empty_cache()
    results["amazon"] = run_amazon()
    json.dump(results, open(OUT_JSON, "w"), indent=2)
    print(f"\nwrote {OUT_JSON}  ({time.time()-t0:.0f}s)")
    print(json.dumps({k: {kk: results[k][kk] for kk in
          ("isotonic_overall_pp_FROZEN", "pv_nap_overall_pp", "pv_lin_overall_pp", "record")}
          for k in ("m4a", "amazon")}, indent=2))


if __name__ == "__main__":
    main()
