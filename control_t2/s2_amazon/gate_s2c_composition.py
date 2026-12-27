"""CONTROL-T2 S2c — composition frontier gate on the item-kNN Amazon backbone.

Faithful replication of CONTROL-T1's T2 composer frontier (control_t1/stage2b_redesign/
t2_composer_frontier.py) on the SELECTED item-kNN backbone. Compares the closed-loop composer
(C2') against the naive global-lambda table (B-lambda) on the composition frontier.

  GATE S2c (handoff §S2, bars unchanged): C2' vs B-lambda on WORST-ATTRIBUTE-SATISFACTION x
  HR@10 retention; survival = strict dominance on a CONTIGUOUS region covering >=2 of the matched
  points {50,65,80}% with pooled CIs excluding zero (lower bound > 0). Also tabulate infeasibility
  detections. (Secondary, reported not gated: the same frontier matched on JOINT satisfaction,
  Phase 1 T2's exact matching axis, for direct cross-domain comparability.)

Mechanism identical to Phase 1: B-lambda = lambda_a = s*lambda_full_type over the 11-pt s-grid;
C2' = per-request closed-loop proportional control driving EACH attribute's satisfaction to a
pre-declared target (TARGET_GRID incl. 50/65/80 exactly), warm-started from the per-value
calibrator at that target, tol=0.02, max_iter=20, K=0.5*lambda_full_type. Base scores are cached
on the GPU (control_amz_compose) so the loop/frontier don't re-score the catalog.

COMPOSED REQUEST PANEL (pre-registered here BEFORE any evaluation; hypotheses are Amazon-Beauty
stereotypes, NOT verified facts -- the data's achieved joint/worst satisfaction is the empirical
check, and a "tension" pair that turns out compatible, or vice versa, is a reportable finding):

Two-attribute (12), stratified across the three type-pairs:
  category x price (5):
    1. Fragrance + P90            compatible (fragrance skews premium)
    2. Fragrance + P10            tension    (fragrance rarely cheap)
    3. Tools & Accessories + P10  compatible (accessories skew cheap)
    4. Skin Care + P50           compatible (mid-price mainstream)
    5. Salon & Spa Equipment+P90  compatible (equipment is expensive)
  category x brand_tier (4):
    6. Makeup + HEAD             compatible (big makeup brands: Revlon/Covergirl)
    7. Makeup + TAIL             tension    (makeup vs no-name)
    8. Hair Care + HEAD          compatible
    9. Salon & Spa Equipment+TAIL compatible (niche equipment, small brands)
  price x brand_tier (3):
    10. P90 + HEAD               compatible (premium mainstream brands)
    11. P10 + TAIL               compatible (cheap off-brand)
    12. P90 + TAIL               tension    (expensive but no-name)

Three-attribute (6), category x price x brand_tier:
    1. Makeup + P50 + HEAD                compatible
    2. Fragrance + P90 + HEAD             compatible (premium branded fragrance)
    3. Tools & Accessories + P10 + TAIL   compatible (cheap off-brand tools)
    4. Hair Care + P50 + HEAD             compatible
    5. Salon & Spa Equipment + P10 + HEAD tension (equipment cheap + big brand)
    6. Fragrance + P10 + TAIL             tension (cheap no-name fragrance)

REVISED 2026-07-19 (pre-freeze audit, pre-registered in DECISION6 BEFORE this re-run): the
original 2026-07-18 run gave B-lambda the Phase-1 11-point s-grid, which is degenerate on
item-kNN's steep saturation -- B-lambda's achieved worst-attr satisfaction jumps from ~0.5%
(s=0) straight to ~98%+ (s=0.1), so it had NO operating point near the matched {50,65,80}%
targets (recorded worst_sat_mismatch_pp: mean 26.2pp, max 65pp; C2' evaluated on average
21.7pp BELOW B-lambda in satisfaction). That comparison did not measure retention at matched
satisfaction. Fix mirrors S2a's owner-approved adaptation exactly: B-lambda's s-grid becomes
BLAM_S_GRID = 200 uniform points over the SAME [0,1] range (density-only change; C2'
mechanism, panel, matched points, bootstrap, and BARS all unchanged), so B-lambda can
actually operate near the matched points and the comparison reflects per-value closed-loop
composition vs a global-s table, not grid resolution. Matched-point mismatch summary is now
reported in the gate JSON. The coarse-grid run remains in DECISION6/git history as the
superseded record.

Run from repo root (appends a dated Gate S2c entry to DECISION6):
    python control_t2/s2_amazon/gate_s2c_composition.py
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
import common_amz_compose as CC  # noqa: E402
from gate_s2a_calibrator import sweep_means  # noqa: E402
sys.path.insert(0, A.REPO)
from legacy_io.significance import paired_bootstrap, boot_pvalue  # noqa: E402

OUT = A.OUT
OUT_JSON = os.path.join(OUT, "s2c_composition_results.json")
GATE_JSON = os.path.join(OUT, "gate_s2c_results.json")
DECISION_MD = os.path.join(A.REPO, "outputs/DECISION6.md")

TARGET_GRID = [0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.80, 0.90]
MATCHED_POINTS = [0.50, 0.65, 0.80]
# REVISED 2026-07-19 (audit fix, pre-registered): B-lambda's s-grid at S2a's density -- 200
# uniform points over the SAME [0,1] range as Phase-1's S_GRID (density-only change; see
# docstring). The 11-point A.S_GRID had no operating point near {50,65,80}% on item-kNN.
BLAM_S_GRID = list(np.linspace(0.0, 1.0, 200))
# Backbone-scaled control gain (SAME owner-approved adaptation as S2a's grid density, 2026-07-18):
# item-kNN's satisfaction saturates within ~10% of lambda_full, so Phase-1's K=0.5*lambda_full
# takes steps ~5-10x the rising-region width -> overshoot, never converges (verified: at K_MULT=0.5
# nothing converges; at 0.1 all matched targets converge to within tol). K scaled to the backbone's
# rising region (~0.1*lambda_full): K_MULT=0.1, ~5x smaller than Phase 1. Chosen by CONVERGENCE (a
# mechanism requirement), NOT tuned to the frontier outcome. TOL/target grid/warm-start unchanged;
# MAX_ITER raised 20->30 for the smaller-gain settling margin.
TOL, MAX_ITER, K_MULT = 0.02, 30, 0.1
GRID_N_CAL = 200            # per-value calibrator grid (warm start), on cached VAL-control base
N_CTRL = 3000              # VAL control + calibrator-fit sample (cached on GPU)
N_TEST_FR = 20000          # TEST frontier sample (cached on GPU)

TWO = [
    ("c2:Fragrance+P90", "compatible", [("category", "Fragrance"), ("price", "P90")]),
    ("c2:Fragrance+P10", "tension", [("category", "Fragrance"), ("price", "P10")]),
    ("c2:Tools+P10", "compatible", [("category", "Tools & Accessories"), ("price", "P10")]),
    ("c2:SkinCare+P50", "compatible", [("category", "Skin Care"), ("price", "P50")]),
    ("c2:SalonEquip+P90", "compatible", [("category", "Salon & Spa Equipment"), ("price", "P90")]),
    ("c2:Makeup+HEAD", "compatible", [("category", "Makeup"), ("brand_tier", "HEAD")]),
    ("c2:Makeup+TAIL", "tension", [("category", "Makeup"), ("brand_tier", "TAIL")]),
    ("c2:HairCare+HEAD", "compatible", [("category", "Hair Care"), ("brand_tier", "HEAD")]),
    ("c2:SalonEquip+TAIL", "compatible", [("category", "Salon & Spa Equipment"), ("brand_tier", "TAIL")]),
    ("c2:P90+HEAD", "compatible", [("price", "P90"), ("brand_tier", "HEAD")]),
    ("c2:P10+TAIL", "compatible", [("price", "P10"), ("brand_tier", "TAIL")]),
    ("c2:P90+TAIL", "tension", [("price", "P90"), ("brand_tier", "TAIL")]),
]
THREE = [
    ("c3:Makeup+P50+HEAD", "compatible", [("category", "Makeup"), ("price", "P50"), ("brand_tier", "HEAD")]),
    ("c3:Fragrance+P90+HEAD", "compatible", [("category", "Fragrance"), ("price", "P90"), ("brand_tier", "HEAD")]),
    ("c3:Tools+P10+TAIL", "compatible", [("category", "Tools & Accessories"), ("price", "P10"), ("brand_tier", "TAIL")]),
    ("c3:HairCare+P50+HEAD", "compatible", [("category", "Hair Care"), ("price", "P50"), ("brand_tier", "HEAD")]),
    ("c3:SalonEquip+P10+HEAD", "tension", [("category", "Salon & Spa Equipment"), ("price", "P10"), ("brand_tier", "HEAD")]),
    ("c3:Fragrance+P10+TAIL", "tension", [("category", "Fragrance"), ("price", "P10"), ("brand_tier", "TAIL")]),
]
COMPOSED = [{"id": i, "hypothesis": h, "attrs": a} for (i, h, a) in TWO + THREE]


def pooled_ci(diff_list, seed=1997, b=10000):
    pooled = np.concatenate(diff_list).astype(float)
    boot = paired_bootstrap(pooled[None, :], len(pooled), seed=seed, b=b)[:, 0]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(pooled.mean()), "ci95": [float(lo), float(hi)],
            "p_value": boot_pvalue(boot), "n": len(pooled)}


def main():
    t0 = time.time()
    from probes.common_safety import check_gpu_idle
    check_gpu_idle("CONTROL-T2 S2c composition pre-launch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = A.load_meta(); n_items1 = int(meta["n_items"]) + 1
    lookups, _ = A.load_lookups()
    S = A.build_or_load_S(n_items1)
    backbone = A.ItemKNNBackbone(S, n_items1, device)
    mv, pools = A.build_match_vectors(lookups, device)
    single = A.single_requests()
    attr_type_of = {r["attrs"][0]: r["attrs"][0][0] for r in single}
    lam_full, _ = A.compute_lambda_full(backbone, A.sample_split("val", A.N_VAL)[0], device, mv, attr_type_of)
    print(f"[S2c] lambda_full: {lam_full} ({time.time()-t0:.0f}s)", flush=True)

    # cache bases
    ctrl_seqs, _ = A.sample_split("val", N_CTRL)
    te_seqs, te_tgt = A.sample_split("test", N_TEST_FR)
    base_ctrl = CC.cache_base(backbone, ctrl_seqs, device)
    base_test = CC.cache_base(backbone, te_seqs, device)
    print(f"[S2c] cached bases: ctrl {tuple(base_ctrl.shape)}, test {tuple(base_test.shape)} "
          f"({time.time()-t0:.0f}s)", flush=True)

    # per-value warm-start calibrators for the values used in the composed panel (fit on cached ctrl base)
    used_vals = sorted({av for r in COMPOSED for av in r["attrs"]})
    cal_grids = {av: np.linspace(0, lam_full[av[0]] * 1.3, GRID_N_CAL) for av in used_vals}
    # sweep on the control base: reuse sweep_means-style but on cached base
    cal_curves = {}
    for av in used_vals:
        vec = mv[av]; grid = cal_grids[av]
        sat = np.zeros(len(grid))
        for i in range(0, base_ctrl.shape[0], 4096):
            b = base_ctrl[i:i + 4096]
            for li, lam in enumerate(grid):
                tp = torch.topk(b + lam * vec, CC.KTOP, dim=1).indices
                sat[li] += (vec[tp] > 0).float().mean(1).sum().item()
        cal_curves[av] = sat / base_ctrl.shape[0]
    calibrators = {}
    for av in used_vals:
        sat = cal_curves[av]; grid = cal_grids[av]; o = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds="clip", increasing=True); iso.fit(sat[o], grid[o])
        calibrators[av] = iso
    print(f"[S2c] warm-start calibrators built ({time.time()-t0:.0f}s)", flush=True)

    per_request = []
    pooled_worst = {mp: [] for mp in MATCHED_POINTS}
    pooled_joint = {mp: [] for mp in MATCHED_POINTS}
    for req in COMPOSED:
        attrs = req["attrs"]
        blam = CC.blambda_curve(base_test, te_tgt, attrs, mv, lam_full, BLAM_S_GRID)
        c2_hit, c2_worst, c2_joint, feas = [], [], [], []
        for target in TARGET_GRID:
            warm = {av: float(calibrators[av].predict([target])[0]) for av in attrs}
            lam, conv, _ = CC.closed_loop_lambda(base_ctrl, attrs, mv, lam_full, target, warm,
                                                 tol=TOL, max_iter=MAX_ITER, k_mult=K_MULT)
            r = CC.eval_fixed_lambda(base_test, te_tgt, attrs, mv, lam)
            c2_hit.append(r["joint_hit"]); c2_worst.append(r["worst_attr_sat"].mean())
            c2_joint.append(r["joint_sat"].mean()); feas.append(conv)
        c2_hit = np.stack(c2_hit); c2_worst = np.array(c2_worst); c2_joint = np.array(c2_joint)

        row = {"id": req["id"], "hypothesis": req["hypothesis"], "feasible_per_target": feas,
               "c2prime_worst_sat_pct": (c2_worst * 100).tolist(),
               "c2prime_joint_sat_pct": (c2_joint * 100).tolist(),
               "c2prime_HR10_pct": (c2_hit.mean(1) * 100).tolist(),
               "blambda_worst_sat_pct": (blam["worst_curve"] * 100).tolist(),
               "blambda_joint_sat_pct": (blam["joint_curve"] * 100).tolist(),
               "blambda_HR10_pct": (blam["joint_hit"].mean(1) * 100).tolist(), "matched": {}}
        for mp in MATCHED_POINTS:
            # MATCHED OPERATING POINT by ACHIEVED worst-attr-satisfaction for BOTH methods (robust
            # to non-convergence -- do NOT assume C2' target==achieved; the project's nearest-
            # achieved-operating-point convention since Stage 1). Achieved worst-attr for both is
            # recorded so any residual mismatch is visible.
            ci = int(np.argmin(np.abs(c2_worst - mp)))   # C2' op-point nearest mp by achieved worst
            bi_w = int(np.argmin(np.abs(blam["worst_curve"] - mp)))  # B-lambda nearest by achieved worst
            pooled_worst[mp].append(c2_hit[ci] - blam["joint_hit"][bi_w])
            # SECONDARY: match both on joint-sat (Phase-1 T2 axis)
            bi_j = int(np.argmin(np.abs(blam["joint_curve"] - mp)))
            cj = int(np.argmin(np.abs(c2_joint - mp)))
            pooled_joint[mp].append(c2_hit[cj] - blam["joint_hit"][bi_j])
            row["matched"][str(mp)] = {
                "c2prime_target": TARGET_GRID[ci], "c2prime_worst_sat_pct": float(c2_worst[ci] * 100),
                "c2prime_feasible": feas[ci], "c2prime_HR10_pct": float(c2_hit[ci].mean() * 100),
                "blambda_worst_nearest_s": round(float(BLAM_S_GRID[bi_w]), 4),
                "blambda_worst_sat_pct": float(blam["worst_curve"][bi_w] * 100),
                "blambda_HR10_at_worst_pct": float(blam["joint_hit"][bi_w].mean() * 100),
                "worst_sat_mismatch_pp": float(abs(c2_worst[ci] - blam["worst_curve"][bi_w]) * 100),
                "diff_worst_pp": float((c2_hit[ci] - blam["joint_hit"][bi_w]).mean() * 100)}
        per_request.append(row)
        print(f"  [S2c] {req['id']} feasible={feas} ({time.time()-t0:.0f}s)", flush=True)

    # gate on worst-attr matched points
    matched, dominates = {}, {}
    for mp in MATCHED_POINTS:
        r = pooled_ci(pooled_worst[mp]); matched[mp] = r; dominates[mp] = r["ci95"][0] > 0
    n_dom = sum(dominates.values())
    # matched-point fairness summary (audit fix): how far apart the two methods' ACHIEVED
    # worst-attr satisfactions actually are at each "matched" point, across requests
    mismatch = {}
    for mp in MATCHED_POINTS:
        signed = np.array([r["matched"][str(mp)]["c2prime_worst_sat_pct"]
                           - r["matched"][str(mp)]["blambda_worst_sat_pct"] for r in per_request])
        mismatch[str(int(mp * 100))] = {
            "mean_abs_pp": float(np.abs(signed).mean()), "max_abs_pp": float(np.abs(signed).max()),
            "mean_signed_c2_minus_blam_pp": float(signed.mean())}
    contiguous_ok = (n_dom == 3) or any(dominates[a] and dominates[b] for a, b in [(0.50, 0.65), (0.65, 0.80)])
    verdict = "PASS" if (n_dom >= 2 and contiguous_ok) else "FAIL"
    joint_matched = {mp: pooled_ci(pooled_joint[mp]) for mp in MATCHED_POINTS}

    # infeasibility vs hypothesis
    infeas = {r["id"]: {"hypothesis": r["hypothesis"],
                        "infeasible_at_90": (not r["feasible_per_target"][TARGET_GRID.index(0.90)]),
                        "n_infeasible_targets": int(sum(not f for f in r["feasible_per_target"]))}
              for r in per_request}
    n_tension_infeasible = sum(1 for r in per_request if r["hypothesis"] == "tension"
                               and not r["feasible_per_target"][TARGET_GRID.index(0.90)])
    n_tension = sum(1 for r in per_request if r["hypothesis"] == "tension")

    gate = {
        "gate": "S2c", "backbone": "item_knn_cosine_cooccurrence", "dataset": "amazon_beauty",
        "criterion": "C2' strictly dominates B-lambda on worst-attr-satisfaction x HR@10 retention "
                     "on a contiguous region covering >=2 of matched {50,65,80}% with pooled CIs "
                     "excluding zero (lower bound > 0).",
        "n_ctrl": N_CTRL, "n_test_frontier": N_TEST_FR, "seed": A.SEED,
        "matched_worst_pp": {str(int(mp * 100)): {"mean_diff_pp": matched[mp]["mean"] * 100,
                                                  "ci95_pp": [c * 100 for c in matched[mp]["ci95"]],
                                                  "p_value": matched[mp]["p_value"], "n_pooled": matched[mp]["n"],
                                                  "dominates": dominates[mp]} for mp in MATCHED_POINTS},
        "matched_joint_pp_secondary": {str(int(mp * 100)): {"mean_diff_pp": joint_matched[mp]["mean"] * 100,
                                                            "ci95_pp": [c * 100 for c in joint_matched[mp]["ci95"]]}
                                       for mp in MATCHED_POINTS},
        "n_matched_points_dominant": n_dom, "contiguous_ok": contiguous_ok,
        "matched_mismatch_pp": mismatch,
        "blam_s_grid": {"n": len(BLAM_S_GRID), "range": [BLAM_S_GRID[0], BLAM_S_GRID[-1]],
                        "revision": "2026-07-19 audit fix: density-only change from Phase-1's "
                                    "11-pt grid (which had no operating point near the matched "
                                    "points on item-kNN); bars unchanged"},
        "n_tension_pairs": n_tension, "n_tension_infeasible_at_90": n_tension_infeasible,
        "verdict": verdict,
    }
    json.dump(gate, open(GATE_JSON, "w"), indent=2)
    json.dump({"gate_S2c": gate, "target_grid": TARGET_GRID, "matched_points": MATCHED_POINTS,
               "per_request": per_request, "infeasibility": infeas}, open(OUT_JSON, "w"), indent=2)
    print(json.dumps(gate, indent=2))

    action = ("C2' dominates B-lambda on a contiguous majority of the matched worst-attribute-"
              "satisfaction points with CIs excluding zero, now measured at genuinely matched "
              "operating points -- retained as 'retention-preserving composition' (replicates "
              "M4A T2 PASS: +11.23/+6.53/+3.06pp at 50/65/80%)."
              if verdict == "PASS" else
              "C2' does not dominate B-lambda on a contiguous majority of genuinely matched "
              "points -- characterized negative on Amazon. Cross-domain finding vs M4A T2 PASS; "
              "mechanism reported, claim narrowed to surviving scope. No further composer work.")
    entry = f"""
## {date.today().isoformat()} — Gate S2c REVISED (CONTROL-T2 §S2, composition frontier on the
item-kNN Amazon backbone; closed-loop C2' vs B-lambda, worst-attribute-satisfaction x HR@10
retention; fine B-lambda s-grid per the pre-registered 2026-07-19 audit fix)

**Supersedes the 2026-07-18 Gate S2c entry's NUMBERS AND VERDICT** (that entry stands as the
record of the coarse-grid run; see the 2026-07-19 pre-freeze audit entry for the finding: the
11-pt B-lambda s-grid had no operating point near the matched points on item-kNN, mean matched
|mismatch| 26.2pp). This run: BLAM_S_GRID = {len(BLAM_S_GRID)} uniform points over [0,1]
(density-only change, S2a precedent); C2' mechanism, panel, matched points, bootstrap, and BARS
unchanged.

**Criterion:** {gate['criterion']} Panel: 12 two-attribute + 6 three-attribute composed requests
(pre-declared in the script docstring, incl. tension pairs). C2' closed-loop (tol={TOL}, max_iter=
{MAX_ITER}, K={K_MULT}*lambda_full -- backbone-scaled control gain, same owner-approved adaptation
as S2a's grid density), warm-started from the per-value calibrator at each target. Control sample
N={N_CTRL} (VAL, cached); frontier TEST N={N_TEST_FR} (cached); pooled bootstrap b=10,000.

**Matched worst-attr points (pooled across 18 requests):**
{json.dumps(gate['matched_worst_pp'], indent=2)}

**Matched-point fairness (achieved-satisfaction mismatch, C2' minus B-lambda):**
{json.dumps(gate['matched_mismatch_pp'], indent=2)}

**Dominant at {n_dom}/3; contiguous requirement met: {contiguous_ok}.** Secondary (joint-sat
matched, Phase-1 T2 axis, reported not gated): {json.dumps(gate['matched_joint_pp_secondary'])}.

**Infeasibility:** {n_tension_infeasible}/{n_tension} tension pairs infeasible at target=90%
(closed loop did not converge within {MAX_ITER} iters) -- the empirical compatible-vs-tension check.

**Verdict: {verdict}.**

**Action taken:** {action}
"""
    with open(DECISION_MD, "a") as f:
        f.write(entry)
    print(f"\nGate S2c: {verdict}  ({time.time()-t0:.0f}s)")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
