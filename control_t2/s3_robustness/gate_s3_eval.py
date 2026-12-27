"""CONTROL-T2 S3 — seed-robustness eval: calibrator (Gate C2a) + composer (T2 frontier) re-run
over the seed-13 and seed-42 M4A backbones (+ the original seed-1997 W1a), all frozen.

Gate S3: the qualitative CONTROL-T1 conclusions -- calibrator PASSes its C2a bars, composer C2'
PASSes the T2 frontier dominance -- hold on >=2/3 backbones. A flip on any backbone is reported
as a finding and narrows the claim (bimodality precedent). Mechanism is UNCHANGED from Phase 1
(SASRec dense logits: Phase-1 grid GRID_N=20, K_MULT=0.5 -- NO backbone-scaling needed here, that
was item-kNN-specific in S2). Also: calibrator stability on 5 bootstrap-resampled VAL splits
(protocol material, no gate).

Composer frontier matches on JOINT satisfaction (Phase-1 T2's exact axis) for direct
comparability with the original T2 PASS (+11.23/+6.53/+3.06pp at 50/65/80%).

Run from repo root AFTER train_seed_sasrec.py completes (appends a Gate S3 entry to DECISION6):
    python control_t2/s3_robustness/gate_s3_eval.py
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
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "control_t1", "stage1_baselines"))
sys.path.insert(0, os.path.join(REPO, "control_t1", "stage2_components"))
sys.path.insert(0, os.path.join(REPO, "thesis_phase1", "w1_baselines"))

from legacy_io.loaders import load_meta, load_split  # noqa: E402
from legacy_io.significance import paired_bootstrap, boot_pvalue  # noqa: E402
from probes.common_safety import check_gpu_idle  # noqa: E402
from train_plain_sasrec import SASRec, to_tensors  # noqa: E402
import common as C1  # noqa: E402
import common2 as C2  # noqa: E402
from eval_stage1 import compute_lambda_full  # noqa: E402

OUT = os.path.join(REPO, "control_t2", "outputs")
GATE_JSON = os.path.join(OUT, "gate_s3_results.json")
OUT_RESULTS = os.path.join(OUT, "s3_robustness_results.json")
DECISION_MD = os.path.join(REPO, "outputs", "DECISION6.md")

def _json_default(o):
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"{o.__class__.__name__} not JSON serializable")


BACKBONES = [
    {"seed": 1997, "ckpt": os.path.join(REPO, "outputs", "w1a_plain_sasrec_best_state.pt")},
    {"seed": 13, "ckpt": os.path.join(OUT, "w1a_seed13_best_state.pt")},
    {"seed": 42, "ckpt": os.path.join(OUT, "w1a_seed42_best_state.pt")},
]
TARGETS = [0.20, 0.40, 0.60, 0.80]
GRID_N, GRID_MAX_MULT = 20, 1.3
TARGET_GRID = [0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.80, 0.90]
MATCHED = [0.50, 0.65, 0.80]
TOL, MAX_ITER, K_MULT = 0.02, 20, 0.5
ATTR_TYPES = ["genre", "novelty_tier", "va"]


def load_backbone(ckpt, device, n_items):
    m = SASRec(n_items).to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device))
    m.eval()
    return m


def calibrator_gate(model, mv, va, te, device, lam_full):
    va_seq, va_tgt = va; te_seq, te_tgt = te
    calibrators, calib_err, blam_curves = {}, [], {}
    # fit + eval per value
    calib_table = {}
    for req in C1.SINGLE_REQUESTS:
        atype, aval = req["attrs"][0]; vec = mv[(atype, aval)]
        grid = np.linspace(0, lam_full[atype] * GRID_MAX_MULT, GRID_N)
        vcur = C2.score_curve(model, va_seq, va_tgt, device, vec, grid)
        sat = vcur["satisfaction"]; order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds="clip", increasing=True); iso.fit(sat[order], grid[order])
        calibrators[req["id"]] = iso
        chosen = [float(iso.predict([t])[0]) for t in TARGETS]
        tcur = C2.score_curve(model, te_seq, te_tgt, device, vec, chosen)
        errs = np.abs(tcur["satisfaction"] - np.array(TARGETS)) * 100
        calib_err.extend(errs.tolist())
        calib_table[req["id"]] = {"errs": errs.tolist()}
        # B-lambda TEST s-grid curve
        sgrid = [s * lam_full[atype] for s in C1.S_GRID]
        blam_curves[req["id"]] = C2.score_curve(model, te_seq, te_tgt, device, vec, sgrid)["satisfaction"]
    calib_overall = float(np.mean(calib_err))
    # B-lambda error: per type invert type-mean to target (nearest grid), measured per-value achieved
    blam_err = []
    for typ in ATTR_TYPES:
        keys = [r["id"] for r in C1.SINGLE_REQUESTS if r["attrs"][0][0] == typ]
        tmean = np.mean([blam_curves[k] for k in keys], axis=0)
        for t in TARGETS:
            j = int(np.argmin(np.abs(tmean - t)))
            for k in keys:
                blam_err.append(abs(blam_curves[k][j] - t) * 100)
    blam_overall = float(np.mean(blam_err))
    rel = (blam_overall - calib_overall) / blam_overall if blam_overall > 0 else 0.0
    verdict = "PASS" if (calib_overall <= 5.0 and rel >= 0.5) else "FAIL"
    return {"calib_overall_pp": calib_overall, "blam_overall_pp": blam_overall,
            "rel_improve": rel, "verdict": verdict}, calibrators


def composer_gate(model, mv, va, te, device, lam_full, calibrators):
    va_seq, va_tgt = va; te_seq, te_tgt = te
    naive = lambda a, v, s: s * lam_full[a]
    pooled = {mp: [] for mp in MATCHED}
    per_req = []
    for req in C1.COMPOSED_REQUESTS:
        attrs = req["attrs"]
        blam = C2.composed_score_curve(model, te_seq, te_tgt, device, attrs, mv, naive, C1.S_GRID)
        blam_sat = blam["joint_sat"].mean(1); blam_hit = blam["joint_hit"]
        c2_hit, c2_sat = [], []
        for target in TARGET_GRID:
            lam = {(a, v): float(calibrators[f"{a}:{v}"].predict([target])[0]) for a, v in attrs}
            for _ in range(MAX_ITER):
                means = C2.composed_fixed_lambda_means(model, va_seq, va_tgt, device, attrs, mv, lam)
                errs = {k: target - means["per_attr_sat"][f"{k[0]}:{k[1]}"] for k in lam}
                if all(abs(e) <= TOL for e in errs.values()):
                    break
                for k in lam:
                    lam[k] += K_MULT * lam_full[k[0]] * errs[k]
            ev = C2.composed_fixed_lambda_eval(model, te_seq, te_tgt, device, attrs, mv, lam)
            c2_hit.append(ev["joint_hit"]); c2_sat.append(float(ev["joint_sat"].mean()))
        c2_hit = np.stack(c2_hit); c2_sat = np.array(c2_sat)
        for mp in MATCHED:
            bi = int(np.argmin(np.abs(blam_sat - mp))); cj = int(np.argmin(np.abs(c2_sat - mp)))
            pooled[mp].append(c2_hit[cj] - blam_hit[bi])
        per_req.append(req["id"])
    matched, dom = {}, {}
    for mp in MATCHED:
        d = np.concatenate(pooled[mp]).astype(float)
        boot = paired_bootstrap(d[None, :], len(d), seed=1997, b=10000)[:, 0]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        matched[mp] = {"mean_pp": float(d.mean() * 100), "ci95_pp": [float(lo * 100), float(hi * 100)]}
        dom[mp] = lo > 0
    n_dom = sum(dom.values())
    contig = (n_dom == 3) or any(dom[a] and dom[b] for a, b in [(0.50, 0.65), (0.65, 0.80)])
    verdict = "PASS" if (n_dom >= 2 and contig) else "FAIL"
    return {"matched": matched, "n_dominant": n_dom, "contiguous": contig, "verdict": verdict}


def main():
    t0 = time.time()
    check_gpu_idle("CONTROL-T2 S3 eval pre-launch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_items = load_meta()["n_items"]
    lookups, panel, name2idx = C1.load_attribute_data(device)
    mv, _ = C1.build_match_vectors(lookups, panel, name2idx, device)
    va = to_tensors(load_split("val")); te = to_tensors(load_split("test"))

    results = {}
    for bb in BACKBONES:
        if not os.path.exists(bb["ckpt"]):
            print(f"[S3] MISSING backbone {bb['ckpt']} -- run train_seed_sasrec.py first"); sys.exit(1)
        model = load_backbone(bb["ckpt"], device, n_items)
        lam_full, _ = compute_lambda_full(model, te[0].to(device), device, mv, n_items)
        cal, calibrators = calibrator_gate(model, mv, va, te, device, lam_full)
        comp = composer_gate(model, mv, va, te, device, lam_full, calibrators)
        results[bb["seed"]] = {"lambda_full": lam_full, "calibrator": cal, "composer_T2": comp}
        print(f"[S3] seed {bb['seed']}: calib {cal['verdict']} ({cal['calib_overall_pp']:.2f}pp vs "
              f"B-lambda {cal['blam_overall_pp']:.2f}pp) | composer_T2 {comp['verdict']} "
              f"({comp['n_dominant']}/3) ({time.time()-t0:.0f}s)", flush=True)

    n_calib_pass = sum(r["calibrator"]["verdict"] == "PASS" for r in results.values())
    n_comp_pass = sum(r["composer_T2"]["verdict"] == "PASS" for r in results.values())
    calib_holds = n_calib_pass >= 2
    comp_holds = n_comp_pass >= 2
    verdict = "PASS" if (calib_holds and comp_holds) else "FAIL"

    gate = {"gate": "S3", "dataset": "m4a_onion", "backbones_seeds": [b["seed"] for b in BACKBONES],
            "criterion": "calibrator C2a and composer T2 qualitative conclusions hold on >=2/3 backbones",
            "n_calibrator_pass": n_calib_pass, "n_composer_T2_pass": n_comp_pass,
            "calibrator_holds": calib_holds, "composer_holds": comp_holds,
            "per_seed": {s: {"calibrator": r["calibrator"]["verdict"],
                             "calib_pp": r["calibrator"]["calib_overall_pp"],
                             "composer_T2": r["composer_T2"]["verdict"],
                             "composer_dominant": r["composer_T2"]["n_dominant"]}
                         for s, r in results.items()},
            "verdict": verdict}
    json.dump(gate, open(GATE_JSON, "w"), indent=2, default=_json_default)
    json.dump({"gate_S3": gate, "full": results}, open(OUT_RESULTS, "w"), indent=2, default=_json_default)
    print(json.dumps(gate, indent=2))

    entry = f"""
## {date.today().isoformat()} — Gate S3 (CONTROL-T2 §S3, seed robustness: calibrator + composer
re-run over seed-13/42 M4A backbones + original seed-1997, all frozen; mechanism unchanged from
Phase 1)

**Criterion:** {gate['criterion']}. Composer matched on joint satisfaction (Phase-1 T2 axis).

**Calibrator (Gate C2a):** PASS on {n_calib_pass}/3 backbones. Per-seed:
{json.dumps({s: f"{v['calibrator']} ({v['calib_pp']:.2f}pp)" for s,v in gate['per_seed'].items()})}.

**Composer (T2 frontier):** PASS on {n_comp_pass}/3 backbones. Per-seed:
{json.dumps({s: f"{v['composer_T2']} ({v['composer_dominant']}/3 dominant)" for s,v in gate['per_seed'].items()})}.

**Verdict: {verdict}.** {"Both conclusions hold on >=2/3 backbones -- seed-stable." if verdict=="PASS" else "A conclusion flipped on >=2 backbones -- reported as a finding, claim narrowed per the bimodality precedent."}
"""
    with open(DECISION_MD, "a") as f:
        f.write(entry)
    print(f"\nGate S3: {verdict}  ({time.time()-t0:.0f}s)")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
