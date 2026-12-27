"""Post-review check (not pre-registered): does the calibrator's margin over the global table on
Music4All-Onion depend on the table's coarse grid?

Gates C2a, S3 and S5 fitted the calibrator on 20 points and interpolated between them, while the
global table B-lambda chose among 11 points. This script gives B-lambda the same dense 200-point
grid used on Amazon and Steam and recomputes the calibration error, for the three SASRec seeds and
BERT4Rec. The 11-point error and the calibrator error are recomputed as fidelity anchors.

A single boost only changes how a user's best matching items interleave with that user's best
non-matching items, so keeping the top 10 of each side is exact at every boost strength. For the
valence-arousal values, whose boost is graded by distance, the whole matching pool is re-ranked.

Runs on CPU in about ten minutes.   python control_t5_review/dense_global_table_m4a.py
"""
import json
import os
import sys

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression

from local_bootstrap import REPO_ROOT, OUT_DIR, init_paths

init_paths()
sys.path.insert(0, os.path.join(REPO_ROOT, "control_t1", "stage1_baselines"))
import common as C1  # noqa: E402
from train_plain_sasrec import SASRec, to_tensors  # noqa: E402
from legacy_io.loaders import load_meta, load_split  # noqa: E402
from legacy_io.bert4rec import BERT4Rec  # noqa: E402

TARGETS = [0.20, 0.40, 0.60, 0.80]
TYPES = ["genre", "novelty_tier", "va"]
K = 10
MARGIN = 5.0  # same head-room as control_t1/stage1_baselines/eval_stage1.py
BACKBONES = [
    ("sasrec_seed1997", SASRec, "outputs/w1a_plain_sasrec_best_state.pt", 2.0384, 9.4691),
    ("sasrec_seed13", SASRec, "control_t2/outputs/w1a_seed13_best_state.pt", 2.10, 9.04),
    ("sasrec_seed42", SASRec, "control_t2/outputs/w1a_seed42_best_state.pt", 2.09, 9.56),
    ("bert4rec_seed1997", BERT4Rec, "control_t2/outputs/bert4rec_best_state.pt", 1.5708, 6.9253),
]


def top_idx(logits, keep, k, order):
    """Top-k item ids among `keep`, read off a precomputed global ordering when that is enough."""
    m = keep[order]
    c = m.cumsum(1)
    if bool((c[:, -1] >= k).all()):
        pos = torch.where(m & (c <= k), torch.arange(m.shape[1]), m.shape[1]).sort(1).values[:, :k]
        return order.gather(1, pos)
    return torch.where(keep, logits, torch.tensor(-1e30)).topk(k, 1).indices


@torch.no_grad()
def collect(model, seq, mv):
    """Per attribute value: sorted top-10 non-matching scores and the matching side."""
    out = {key: {"non": [], "mat": []} for key in mv}
    pools = {key: torch.where(v > 0)[0] for key, v in mv.items()}
    for i in range(0, len(seq), 1000):
        lg = model(seq[i:i + 1000]).float()
        lg[:, 0] = -1e30
        order = lg.topk(400, 1).indices
        for key, v in mv.items():
            keep = v > 0
            out[key]["non"].append(lg.gather(1, top_idx(lg, ~keep, K, order)))
            if key[0] == "va":
                out[key]["mat"].append(lg[:, pools[key]])
            else:
                out[key]["mat"].append(lg.gather(1, top_idx(lg, keep, K, order)))
    return {k: {s: torch.cat(x) for s, x in d.items()} for k, d in out.items()}, pools


def satisfaction(d, w, lams):
    """Mean share of matching items in the boosted top 10, exactly, at each boost strength."""
    res = []
    for lam in lams:
        if w is None:
            m = d["mat"] + float(lam)
        else:
            m = torch.cat([(d["mat"][i:i + 1000] + float(lam) * w).topk(K, 1).values
                           for i in range(0, len(d["mat"]), 1000)])
        both = torch.cat([m, d["non"]], 1)
        res.append(float((both.topk(K, 1).indices < K).float().mean()))
    return np.array(res)


def global_table_error(curves, grid):
    """B-lambda: per type, the grid point whose type-mean satisfaction is nearest the target."""
    err, per_type = [], {}
    for t in TYPES:
        ks = [k for k in curves if k[0] == t]
        mean = np.mean([curves[k] for k in ks], axis=0)
        e = [abs(curves[k][int(np.argmin(np.abs(mean - tau)))] - tau) * 100 for tau in TARGETS for k in ks]
        per_type[t] = float(np.mean(e))
        err += e
    return float(np.mean(err)), per_type


def lambda_full(name, te):
    if name == "sasrec_seed1997":
        p = os.path.join(REPO_ROOT, "control_t1/outputs/stage1_results.json")
        return json.load(open(p))["lambda_full_by_type"]
    out = {}
    for t in TYPES:
        spread = []
        for k, d in te.items():
            if k[0] == t:
                worst = d["mat"].topk(K, 1).values[:, -1]
                spread.append(float((d["non"][:, 0] - worst).max()))
        out[t] = max(spread) + MARGIN
    return out


def main():
    n_items = load_meta()["n_items"]
    lookups, panel, name2idx = C1.load_attribute_data("cpu")
    mv, _ = C1.build_match_vectors(lookups, panel, name2idx, "cpu")
    va_seq, te_seq = to_tensors(load_split("val"))[0], to_tensors(load_split("test"))[0]
    results = {}
    for name, cls, ckpt, frozen_cal, frozen_blam in BACKBONES:
        model = cls(n_items) if cls is SASRec else cls(n_items, 128)
        model.load_state_dict(torch.load(os.path.join(REPO_ROOT, ckpt), map_location="cpu"))
        model.eval()
        te, pools = collect(model, te_seq, mv)
        lf = lambda_full(name, te)
        weights = {k: (mv[k][pools[k]] if k[0] == "va" else None) for k in mv}
        grid200 = np.linspace(0, 1, 200)
        c11 = {k: satisfaction(te[k], weights[k], np.array(C1.S_GRID) * lf[k[0]]) for k in mv}
        c200 = {k: satisfaction(te[k], weights[k], grid200 * lf[k[0]]) for k in mv}
        va, _ = collect(model, va_seq, mv)
        cal = []
        for k in mv:
            g = np.linspace(0, lf[k[0]] * 1.3, 20)
            s = satisfaction(va[k], weights[k], g)
            o = np.argsort(s, kind="stable")
            iso = IsotonicRegression(out_of_bounds="clip", increasing=True).fit(s[o], g[o])
            lam = [float(iso.predict([t])[0]) for t in TARGETS]
            cal += list(np.abs(satisfaction(te[k], weights[k], lam) - np.array(TARGETS)) * 100)
        cal = float(np.mean(cal))
        coarse, coarse_t = global_table_error(c11, C1.S_GRID)
        dense, dense_t = global_table_error(c200, grid200)
        results[name] = {
            "lambda_full": lf, "calibrator_pp": cal, "frozen_calibrator_pp": frozen_cal,
            "global_11pt_pp": coarse, "frozen_global_11pt_pp": frozen_blam,
            "global_200pt_pp": dense, "global_11pt_per_type": coarse_t, "global_200pt_per_type": dense_t,
            "relative_improvement_vs_11pt": 1 - cal / coarse, "relative_improvement_vs_200pt": 1 - cal / dense,
            "clears_5pp_and_50pct_vs_200pt": bool(cal <= 5 and 1 - cal / dense >= 0.5),
        }
        print(name, json.dumps({k: v for k, v in results[name].items() if not isinstance(v, dict)}), lf, flush=True)
        json.dump(results, open(os.path.join(OUT_DIR, "dense_global_table_m4a.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
