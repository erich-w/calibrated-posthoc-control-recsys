"""CONTROL-T2 S5 — backbone-agnosticism: calibrator + composer over the BERT4Rec M4A backbone.

Two pre-registered variants (handoff §S5):
  - ZERO-REFIT (descriptive, no gate): the Phase-1 W1a calibrator (its fitted per-value
    satisfaction->lambda isotonic curves, `control_t1/outputs/stage2_c1_calibrator_curves.npz`)
    applied to BERT4Rec AS-IS. Reported either way -- expected to be miscalibrated because a
    frozen lambda maps to a different satisfaction on a backbone with a different logit scale.
  - REFIT-ONLY (the gate): the SAME calibrator mechanism refit on BERT4Rec's own VAL scores, then
    the composer run with those refit warm-starts. Mechanism unchanged; only the fit is new.

GATE S5: the REFIT-ONLY variant passes the S2a bars (calibrator overall mean error <=5pp AND
>=50% relative over B-lambda) AND the T2/S2c composition-frontier dominance (C2' dominant on >=2
contiguous matched {50,65,80}% with CIs excluding zero) on BERT4Rec. PASS -> the claim upgrades to
"backbone-agnostic control layer (refit-only)". FAIL -> layer claimed for SASRec-class backbones
only; mechanism reported. Zero-refit reported descriptively regardless.

Mechanism unchanged from Phase 1 (dense neural logits: GRID_N=20, K_MULT=0.5 -- no backbone-scaling).
Reuses the S3 eval's calibrator_gate / composer_gate (identical harness). Run AFTER
train_bert4rec.py completes:
    python control_t2/s5_backbone/gate_s5_eval.py
"""
import os
import sys
import json
from datetime import date

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "control_t1", "stage1_baselines"))
sys.path.insert(0, os.path.join(REPO, "control_t1", "stage2_components"))
sys.path.insert(0, os.path.join(REPO, "thesis_phase1", "w1_baselines"))
sys.path.insert(0, os.path.join(REPO, "control_t2", "s3_robustness"))

from legacy_io.loaders import load_meta, load_split  # noqa: E402
from legacy_io.bert4rec import BERT4Rec  # noqa: E402
from probes.common_safety import check_gpu_idle  # noqa: E402
from train_plain_sasrec import to_tensors  # noqa: E402
import common as C1  # noqa: E402
import common2 as C2  # noqa: E402
from eval_stage1 import compute_lambda_full  # noqa: E402
from gate_s3_eval import calibrator_gate, composer_gate, _json_default, TARGETS  # noqa: E402

OUT = os.path.join(REPO, "control_t2", "outputs")
CKPT = os.path.join(OUT, "bert4rec_best_state.pt")
W1A_CALIB_NPZ = os.path.join(REPO, "control_t1", "outputs", "stage2_c1_calibrator_curves.npz")
GATE_JSON = os.path.join(OUT, "gate_s5_results.json")
OUT_RESULTS = os.path.join(OUT, "s5_backbone_agnostic_results.json")
DECISION_MD = os.path.join(REPO, "outputs", "DECISION6.md")


def zero_refit_calibrator(model, mv, te, device, lam_full):
    """Apply the W1a-fitted calibrator curves AS-IS to BERT4Rec; measure achieved error (no gate)."""
    te_seq, te_tgt = te
    npz = np.load(W1A_CALIB_NPZ)
    errs = []
    per_val = {}
    for req in C1.SINGLE_REQUESTS:
        rid = req["id"]; atype, aval = req["attrs"][0]; vec = mv[(atype, aval)]
        sat = npz[f"{rid}__val_sat"]; lam = npz[f"{rid}__val_lam"]; order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds="clip", increasing=True); iso.fit(sat[order], lam[order])
        chosen = [float(iso.predict([t])[0]) for t in TARGETS]   # W1a's lambdas, applied to BERT4Rec
        cur = C2.score_curve(model, te_seq, te_tgt, device, vec, chosen)
        e = np.abs(cur["satisfaction"] - np.array(TARGETS)) * 100
        errs.extend(e.tolist()); per_val[rid] = e.tolist()
    return {"overall_mean_error_pp": float(np.mean(errs)), "per_value_errs": per_val}


def main():
    import time
    t0 = time.time()
    if not os.path.exists(CKPT):
        print(f"[S5] MISSING {CKPT} -- run train_bert4rec.py first"); sys.exit(1)
    check_gpu_idle("CONTROL-T2 S5 eval pre-launch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_items = load_meta()["n_items"]
    lookups, panel, name2idx = C1.load_attribute_data(device)
    mv, _ = C1.build_match_vectors(lookups, panel, name2idx, device)
    va = to_tensors(load_split("val")); te = to_tensors(load_split("test"))

    model = BERT4Rec(n_items, 128).to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device)); model.eval()
    print(f"[S5] loaded BERT4Rec backbone ({time.time()-t0:.0f}s)", flush=True)

    lam_full, _ = compute_lambda_full(model, te[0].to(device), device, mv, n_items)
    print(f"[S5] lambda_full (BERT4Rec): {lam_full} ({time.time()-t0:.0f}s)", flush=True)

    # ZERO-REFIT (descriptive)
    zr = zero_refit_calibrator(model, mv, te, device, lam_full)
    print(f"[S5] zero-refit calibrator overall error = {zr['overall_mean_error_pp']:.2f}pp "
          f"(descriptive) ({time.time()-t0:.0f}s)", flush=True)

    # REFIT-ONLY (the gate) -- reuse S3 harness
    cal, calibrators = calibrator_gate(model, mv, va, te, device, lam_full)
    print(f"[S5] refit calibrator {cal['verdict']} ({cal['calib_overall_pp']:.2f}pp vs B-lambda "
          f"{cal['blam_overall_pp']:.2f}pp) ({time.time()-t0:.0f}s)", flush=True)
    comp = composer_gate(model, mv, va, te, device, lam_full, calibrators)
    print(f"[S5] refit composer_T2 {comp['verdict']} ({comp['n_dominant']}/3) ({time.time()-t0:.0f}s)", flush=True)

    refit_pass = cal["verdict"] == "PASS" and comp["verdict"] == "PASS"
    verdict = "PASS" if refit_pass else "FAIL"

    gate = {"gate": "S5", "dataset": "m4a_onion", "backbone": "BERT4Rec (fresh, tuned cfg)",
            "criterion": "refit-only variant passes S2a (calibration) AND T2/S2c (composition) bars on BERT4Rec",
            "bert4rec_lambda_full": lam_full,
            "zero_refit_calibrator_overall_error_pp": zr["overall_mean_error_pp"],
            "refit_calibrator": cal, "refit_composer_T2": comp,
            "verdict": verdict,
            "claim": ("backbone-agnostic control layer (refit-only)" if refit_pass
                      else "control layer claimed for SASRec-class backbones only")}
    json.dump(gate, open(GATE_JSON, "w"), indent=2, default=_json_default)
    json.dump({"gate_S5": gate, "zero_refit_detail": zr}, open(OUT_RESULTS, "w"), indent=2, default=_json_default)
    print(json.dumps(gate, indent=2, default=_json_default))

    entry = f"""
## {date.today().isoformat()} — Gate S5 (CONTROL-T2 §S5, backbone-agnosticism: calibrator + composer
over a fresh BERT4Rec M4A backbone; zero-refit + refit-only variants, mechanism unchanged)

**Criterion:** {gate['criterion']}. BERT4Rec trained fresh on discovery-fusion's M4A splits (tuned
cfg hidden=128/lr=5e-4/mask_prob=0.3; architecture copied to `legacy_io/bert4rec.py`, provenance
recorded). Mechanism unchanged from Phase 1 (dense logits: GRID_N=20, K_MULT=0.5).

**Zero-refit (Phase-1 W1a calibrator applied AS-IS, descriptive):** overall mean error =
{zr['overall_mean_error_pp']:.2f}pp — {"still within 5pp (the layer transfers even without refit)" if zr['overall_mean_error_pp']<=5 else "miscalibrated, as expected for a frozen lambda on a different logit scale (motivates the refit)"}.

**Refit-only (the gate):** calibrator {cal['verdict']} ({cal['calib_overall_pp']:.2f}pp vs B-lambda
{cal['blam_overall_pp']:.2f}pp); composer T2 {comp['verdict']} ({comp['n_dominant']}/3 matched
points dominant).

**Verdict: {verdict}.** Claim: **{gate['claim']}**. {"The calibrator + retention-preserving composer replicate on a bidirectional-cloze (BERT4Rec) backbone under refit-only, upgrading the control-layer claim to backbone-agnostic." if refit_pass else "The refit-only variant did not clear both bars on BERT4Rec; the layer is claimed for SASRec-class backbones only and the mechanism is reported."}
"""
    with open(DECISION_MD, "a") as f:
        f.write(entry)
    print(f"\nGate S5: {verdict}  ({time.time()-t0:.0f}s)")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
