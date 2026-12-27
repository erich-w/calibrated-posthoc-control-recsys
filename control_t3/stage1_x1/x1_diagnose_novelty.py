"""CONTROL-T3 X1 Phase-1 diagnosis (owner-directed): why is novelty_tier the 8.07pp residual on
the M4A item-kNN calibrator? Grid-geometry vs structural. DESCRIPTIVE, read-only on frozen
artifacts.

Measures, per novelty value on TEST: satisfaction at lambda=0 (natural base rate in top-10) and
at lambda=1.3*lambda_full (max reachable), plus the catalog tier composition and per-user reachable
TAIL supply. If low targets sit BELOW the lambda=0 floor (a positive-only boost cannot suppress an
over-represented tier), the cause is STRUCTURAL (base-rate floor / reachability), not grid geometry.

Run:  python control_t3/stage1_x1/x1_diagnose_novelty.py
"""
import os
import sys
import json

import numpy as np
import scipy.sparse as sp
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "control_t1", "stage1_baselines"))
sys.path.insert(0, os.path.join(REPO, "control_t2", "s2_amazon"))
sys.path.insert(0, os.path.join(REPO, "thesis_phase1", "w1_baselines"))
import common as C1
from common_amz import ItemKNNBackbone, score_curve, compute_lambda_full

OUT = os.path.join(REPO, "control_t3", "outputs")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from legacy_io.loaders import load_meta, load_split
    n_items = int(load_meta()["n_items"]); n_items1 = n_items + 1
    lookups, panel, name2idx = C1.load_attribute_data(device)
    mv, pools = C1.build_match_vectors(lookups, panel, name2idx, device)
    reqs = C1.SINGLE_REQUESTS
    attr_type_of = {r["attrs"][0]: r["attrs"][0][0] for r in reqs}
    z = np.load(os.path.join(OUT, "x1_itemknn_S_m4a.npz"))
    S = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    backbone = ItemKNNBackbone(S, n_items1, device)
    te = load_split("test")
    te_seqs = [x["audio_seq"][x["audio_seq"] > 0].astype(np.int64) for x in te]
    te_tgt = np.array([int(x["target"][0]) for x in te], dtype=np.int64)
    va_seqs = [x["audio_seq"][x["audio_seq"] > 0].astype(np.int64) for x in load_split("val")]

    lam_full, _ = compute_lambda_full(backbone, va_seqs, device, mv, attr_type_of)
    lf = lam_full["novelty_tier"]

    # catalog tier composition
    tier = lookups["novelty_tier"]
    comp = {t: int((tier == i).sum()) for i, t in enumerate(["HEAD", "TORSO", "TAIL"])}
    total = sum(comp.values())

    print("catalog tier composition (items):",
          {t: f"{c} ({100*c/total:.1f}%)" for t, c in comp.items()})
    print(f"novelty_tier lambda_full={lf:.3f}\n")
    diag = {"catalog_tier_items": comp, "lambda_full_novelty": lf, "per_value": {}}
    for t in ["HEAD", "TORSO", "TAIL"]:
        vec = mv[("novelty_tier", t)]
        # satisfaction at lambda=0 (base rate), a small ladder, and max at 1.3*lam_full
        grid = [0.0, 0.05 * lf, 0.1 * lf, 0.3 * lf, 0.65 * lf, 1.3 * lf]
        cur = score_curve(backbone, te_seqs, te_tgt, device, vec, grid)
        sat = (cur["satisfaction"] * 100).round(2).tolist()
        base_rate = sat[0]; ceiling = sat[-1]
        diag["per_value"][t] = {"pool_items": pools[("novelty_tier", t)],
                                "lambda_grid_mult": [0, 0.05, 0.1, 0.3, 0.65, 1.3],
                                "satisfaction_pct_over_grid": sat,
                                "base_rate_at_lambda0_pct": base_rate,
                                "max_reachable_pct": ceiling,
                                "targets_below_floor": [q for q in (20, 40, 60, 80) if q < base_rate]}
        print(f"{t:6s} pool={pools[('novelty_tier',t)]:6d}  base@λ0={base_rate:5.1f}%  "
              f"max@1.3λ_full={ceiling:5.1f}%  sat_ladder={sat}  targets<floor={diag['per_value'][t]['targets_below_floor']}")

    # verdict
    tail = diag["per_value"]["TAIL"]
    structural = len(tail["targets_below_floor"]) > 0
    diag["diagnosis"] = ("STRUCTURAL: TAIL base-rate floor at lambda=0 exceeds low targets; a "
                         "positive-only boost cannot suppress an over-represented tier, so those "
                         "targets are unreachable by the calibrator regardless of grid density."
                         if structural else
                         "GRID-GEOMETRY: rising region under-resolved; densify/rescale grid.")
    diag["cause"] = "STRUCTURAL" if structural else "GRID_GEOMETRY"
    print("\nDIAGNOSIS:", diag["cause"], "-", diag["diagnosis"])
    json.dump(diag, open(os.path.join(OUT, "x1_novelty_diagnosis.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
