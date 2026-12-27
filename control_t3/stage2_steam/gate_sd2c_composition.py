"""CONTROL-T3 Stage 2 SD2c — composition frontier gate on the selected Steam backbone.

Replicates the S2c/T2 closed-loop composer (C2') vs fine-grid B-lambda on worst-attribute-
satisfaction x HR@10 retention, with the CONTROL-T3 methodology upgrades:
  A1 (min margin):  dominance requires CI lower bound > 0 AND point estimate >= +0.25pp; a CI>0
                    with margin < 0.25pp is recorded DIR-ONLY (not PASS).
  A2 (user-level bootstrap): CIs resample at the USER level (B=10,000), Holm-corrected across the
                    3 matched points {50,65,80}% (the gate's pre-registered family). The pooled
                    example-level unit is NOT used.
  K provenance (review fix): control gain K selected by a documented CONVERGENCE procedure, with a
                    +/-50% K sensitivity check recorded.
  Infeasibility (review fix #8): reported as precision AND recall over the declared tension pairs
                    (descriptive, no bar; thesis wording stays "partially flags").

Bar: C2' strictly dominates fine-grid B-lambda on a contiguous region covering >=2 of {50,65,80}%
with user-level CIs (Holm) lower bound > 0 AND point estimate >= +0.25pp.

Composed panel (pre-registered here BEFORE evaluation; Steam stereotypes = hypotheses, the data's
achieved satisfaction is the empirical check): 12 two-attribute + 6 three-attribute, >=3 tension.

Run:  python control_t3/stage2_steam/gate_sd2c_composition.py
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
sys.path.insert(0, os.path.join(REPO, "control_t2", "s2_amazon"))
sys.path.insert(0, REPO)
import common_steam as CS
import common_amz_compose as CC

OUT = CS.OUT
OUT_JSON = os.path.join(OUT, "sd2c_composition_results.json")
GATE_JSON = os.path.join(OUT, "gate_sd2c_results.json")
DECISION_MD = os.path.join(REPO, "outputs", "DECISION7.md")

TARGET_GRID = [0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.80, 0.90]
MATCHED_POINTS = [0.50, 0.65, 0.80]
BLAM_S_GRID = list(np.linspace(0.0, 1.0, 200))
TOL, MAX_ITER = 0.02, 30
MARGIN_PP = 0.25
GRID_N_CAL = 200
N_CTRL = 3000
N_TEST_FR = 20000
K_CANDIDATES = [0.5, 0.25, 0.1]   # convergence-selected

TWO = [
    ("c2:RPG+P90", "compatible", [("genres", "RPG"), ("price", "P90")]),
    ("c2:Casual+P10", "compatible", [("genres", "Casual"), ("price", "P10")]),
    ("c2:Indie+P10", "compatible", [("genres", "Indie"), ("price", "P10")]),
    ("c2:Action+P50", "compatible", [("genres", "Action"), ("price", "P50")]),
    ("c2:Strategy+P90", "tension", [("genres", "Strategy"), ("price", "P90")]),
    ("c2:Action+HEAD", "compatible", [("genres", "Action"), ("pop_tier", "HEAD")]),
    ("c2:Indie+TAIL", "compatible", [("genres", "Indie"), ("pop_tier", "TAIL")]),
    ("c2:Casual+HEAD", "compatible", [("genres", "Casual"), ("pop_tier", "HEAD")]),
    ("c2:Strategy+TAIL", "compatible", [("genres", "Strategy"), ("pop_tier", "TAIL")]),
    ("c2:P90+HEAD", "compatible", [("price", "P90"), ("pop_tier", "HEAD")]),
    ("c2:P10+TAIL", "compatible", [("price", "P10"), ("pop_tier", "TAIL")]),
    ("c2:P90+TAIL", "tension", [("price", "P90"), ("pop_tier", "TAIL")]),
]
THREE = [
    ("c3:Action+P50+HEAD", "compatible", [("genres", "Action"), ("price", "P50"), ("pop_tier", "HEAD")]),
    ("c3:RPG+P90+HEAD", "compatible", [("genres", "RPG"), ("price", "P90"), ("pop_tier", "HEAD")]),
    ("c3:Indie+P10+TAIL", "compatible", [("genres", "Indie"), ("price", "P10"), ("pop_tier", "TAIL")]),
    ("c3:Casual+P10+HEAD", "compatible", [("genres", "Casual"), ("price", "P10"), ("pop_tier", "HEAD")]),
    ("c3:Strategy+P90+HEAD", "tension", [("genres", "Strategy"), ("price", "P90"), ("pop_tier", "HEAD")]),
    ("c3:Indie+P90+HEAD", "tension", [("genres", "Indie"), ("price", "P90"), ("pop_tier", "HEAD")]),
]
COMPOSED = [{"id": i, "hypothesis": h, "attrs": a} for (i, h, a) in TWO + THREE]


def user_bootstrap(D, b=10000, seed=1997):
    """D: (n_users, n_req) per-user per-request diff at a matched point. Resample USERS (rows),
    each replicate = mean over resampled users x all requests. Returns mean, ci95, p_value."""
    n = D.shape[0]
    rng = np.random.default_rng(seed)
    rowmean = D.mean(axis=1)               # per-user mean diff across requests
    boots = np.empty(b)
    for i in range(b):
        idx = rng.integers(0, n, n)
        boots[i] = rowmean[idx].mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 2.0 * min((boots > 0).mean(), (boots < 0).mean())
    return float(rowmean.mean()), [float(lo), float(hi)], float(min(p, 1.0))


def holm(pvals):
    """Holm-Bonferroni: return adjusted p-values in original order."""
    m = len(pvals); order = np.argsort(pvals); adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(running, 1.0)
    return adj


def convergence_frac(k_mult, base_ctrl, mv, lam_full, calibrators):
    """Cheap K-selection pass: fraction of (request x target) whose closed loop converges on the
    CONTROL sample. K-independent B-lambda is not needed here."""
    n_conv = n_pts = 0
    for req in COMPOSED:
        attrs = req["attrs"]
        for target in TARGET_GRID:
            warm = {av: float(calibrators[av].predict([target])[0]) for av in attrs}
            _, conv, _ = CC.closed_loop_lambda(base_ctrl, attrs, mv, lam_full, target, warm,
                                               tol=TOL, max_iter=MAX_ITER, k_mult=k_mult)
            n_conv += int(conv); n_pts += 1
    return n_conv / max(1, n_pts)


def run_frontier(k_mult, base_ctrl, base_test, te_tgt, mv, lam_full, calibrators, blam_by_req,
                 device, t0, verbose=False):
    """Full frontier at a given control gain. blam_by_req: precomputed K-independent B-lambda per
    request. Returns per_request rows + {mp: D (n_users,n_req)} diff matrices + convergence frac."""
    D = {mp: [] for mp in MATCHED_POINTS}
    per_request = []
    n_conv = 0; n_pts = 0
    for req in COMPOSED:
        attrs = req["attrs"]
        blam = blam_by_req[req["id"]]
        c2_hit, c2_worst, feas = [], [], []
        for target in TARGET_GRID:
            warm = {av: float(calibrators[av].predict([target])[0]) for av in attrs}
            lam, conv, _ = CC.closed_loop_lambda(base_ctrl, attrs, mv, lam_full, target, warm,
                                                 tol=TOL, max_iter=MAX_ITER, k_mult=k_mult)
            r = CC.eval_fixed_lambda(base_test, te_tgt, attrs, mv, lam)
            c2_hit.append(r["joint_hit"]); c2_worst.append(r["worst_attr_sat"].mean()); feas.append(conv)
            n_conv += int(conv); n_pts += 1
        c2_hit = np.stack(c2_hit); c2_worst = np.array(c2_worst)
        row = {"id": req["id"], "hypothesis": req["hypothesis"], "feasible_per_target": feas,
               "c2prime_worst_sat_pct": (c2_worst*100).tolist(),
               "c2prime_HR10_pct": (c2_hit.mean(1)*100).tolist(),
               "blambda_worst_sat_pct": (blam["worst_curve"]*100).tolist(),
               "blambda_HR10_pct": (blam["joint_hit"].mean(1)*100).tolist(), "matched": {}}
        for mp in MATCHED_POINTS:
            ci = int(np.argmin(np.abs(c2_worst - mp)))
            bi = int(np.argmin(np.abs(blam["worst_curve"] - mp)))
            D[mp].append(c2_hit[ci] - blam["joint_hit"][bi])
            row["matched"][str(mp)] = {
                "c2prime_target": TARGET_GRID[ci], "c2prime_worst_sat_pct": float(c2_worst[ci]*100),
                "c2prime_feasible": feas[ci], "c2prime_HR10_pct": float(c2_hit[ci].mean()*100),
                "blambda_worst_sat_pct": float(blam["worst_curve"][bi]*100),
                "blambda_HR10_pct": float(blam["joint_hit"][bi].mean()*100),
                "worst_sat_mismatch_pp": float(abs(c2_worst[ci]-blam["worst_curve"][bi])*100),
                "diff_pp": float((c2_hit[ci]-blam["joint_hit"][bi]).mean()*100)}
        per_request.append(row)
        if verbose:
            print(f"  [SD2c K={k_mult}] {req['id']} feas={feas} ({time.time()-t0:.0f}s)", flush=True)
    Dmat = {mp: np.stack(D[mp], axis=1) for mp in MATCHED_POINTS}   # (n_users, n_req)
    return per_request, Dmat, n_conv / max(1, n_pts)


def evaluate_matched(Dmat):
    pvals = []
    stats = {}
    for mp in MATCHED_POINTS:
        mean, ci, p = user_bootstrap(Dmat[mp])
        stats[mp] = {"mean_diff_pp": mean*100, "ci95_pp": [ci[0]*100, ci[1]*100], "p_value": p}
        pvals.append(p)
    adj = holm(pvals)
    dominates, dir_only = {}, {}
    for i, mp in enumerate(MATCHED_POINTS):
        stats[mp]["holm_p"] = float(adj[i])
        ci_lo = stats[mp]["ci95_pp"][0]; mean = stats[mp]["mean_diff_pp"]
        sig = adj[i] < 0.05 and ci_lo > 0
        dominates[mp] = bool(sig and mean >= MARGIN_PP)
        dir_only[mp] = bool(sig and 0 < mean < MARGIN_PP)
    return stats, dominates, dir_only


def main():
    t0 = time.time()
    from probes.common_safety import check_gpu_idle
    check_gpu_idle("SD2c composition pre-launch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone, sel, n_items1 = CS.load_selected_backbone(device)
    lookups, lmeta = CS.load_lookups()
    mv, pools = CS.build_match_vectors(lookups, lmeta, device)
    single = CS.single_requests(lmeta)
    attr_type_of = {r["attrs"][0]: r["attrs"][0][0] for r in single}
    va_seqs_full, _ = CS.sample_split("val", CS.N_VAL)
    lam_full, _ = CS.compute_lambda_full(backbone, va_seqs_full, device, mv, attr_type_of)
    print(f"[SD2c] backbone={sel} lambda_full={ {k: round(v,3) for k,v in lam_full.items()} }", flush=True)

    ctrl_seqs, _ = CS.sample_split("val", N_CTRL)
    te_seqs, te_tgt = CS.sample_split("test", N_TEST_FR)
    base_ctrl = CC.cache_base(backbone, ctrl_seqs, device)
    base_test = CC.cache_base(backbone, te_seqs, device)
    print(f"[SD2c] cached bases ctrl{tuple(base_ctrl.shape)} test{tuple(base_test.shape)} ({time.time()-t0:.0f}s)", flush=True)

    # warm-start calibrators for used values
    used = sorted({av for r in COMPOSED for av in r["attrs"]})
    calibrators = {}
    for av in used:
        grid = np.linspace(0, lam_full[av[0]]*1.3, GRID_N_CAL); vec = mv[av]
        sat = np.zeros(len(grid))
        for i in range(0, base_ctrl.shape[0], 4096):
            b = base_ctrl[i:i+4096]
            for li, lam in enumerate(grid):
                tp = torch.topk(b + lam*vec, CC.KTOP, dim=1).indices
                sat[li] += (vec[tp] > 0).float().mean(1).sum().item()
        sat /= base_ctrl.shape[0]; o = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds="clip", increasing=True); iso.fit(sat[o], grid[o]); calibrators[av] = iso
    print(f"[SD2c] warm-start calibrators built ({time.time()-t0:.0f}s)", flush=True)

    # precompute K-independent B-lambda per request ONCE (fine s-grid on the frontier test sample)
    blam_by_req = {r["id"]: CC.blambda_curve(base_test, te_tgt, r["attrs"], mv, lam_full, BLAM_S_GRID)
                   for r in COMPOSED}
    print(f"[SD2c] B-lambda frontiers cached ({time.time()-t0:.0f}s)", flush=True)

    # --- K selection by convergence (cheap, control-only) ---
    conv_by_k = {k: convergence_frac(k, base_ctrl, mv, lam_full, calibrators) for k in K_CANDIDATES}
    for k in K_CANDIDATES:
        print(f"[SD2c] K={k} convergence_frac={conv_by_k[k]:.3f} ({time.time()-t0:.0f}s)", flush=True)
    best_conv = max(conv_by_k.values())
    K = max([k for k in K_CANDIDATES if conv_by_k[k] >= best_conv - 0.02])
    print(f"[SD2c] selected K={K} (conv {conv_by_k[K]:.3f}; best {best_conv:.3f}) ({time.time()-t0:.0f}s)", flush=True)

    # --- main run at selected K ---
    per_request, Dmat, conv_main = run_frontier(K, base_ctrl, base_test, te_tgt, mv, lam_full,
                                                calibrators, blam_by_req, device, t0, verbose=True)
    stats, dominates, dir_only = evaluate_matched(Dmat)
    n_dom = sum(dominates.values())
    contiguous_ok = (n_dom == 3) or any(dominates[a] and dominates[b] for a, b in [(0.50, 0.65), (0.65, 0.80)])
    verdict = "PASS" if (n_dom >= 2 and contiguous_ok) else "FAIL"

    # --- +/-50% K sensitivity ---
    sens = {}
    for factor in (0.5, 1.5):
        _, Dk, _ = run_frontier(K*factor, base_ctrl, base_test, te_tgt, mv, lam_full, calibrators,
                                blam_by_req, device, t0)
        sstats, sdom, _ = evaluate_matched(Dk)
        sens[f"K_x{factor}"] = {"K": K*factor, "n_dominant": int(sum(sdom.values())),
                                "matched": {str(int(mp*100)): sstats[mp] for mp in MATCHED_POINTS}}
        print(f"[SD2c] sensitivity K={K*factor}: n_dom={sum(sdom.values())} ({time.time()-t0:.0f}s)", flush=True)

    # --- infeasibility precision/recall over tension pairs (at target=90%) ---
    idx90 = TARGET_GRID.index(0.90)
    flagged = [r["id"] for r in per_request if not r["feasible_per_target"][idx90]]
    tension = [r["id"] for r in per_request if r["hypothesis"] == "tension"]
    tp = len(set(flagged) & set(tension))
    precision = tp / len(flagged) if flagged else None
    recall = tp / len(tension) if tension else None

    gate = {"gate": "SD2c", "backbone": sel, "dataset": "steam_wckang",
            "criterion": "C2' dominates fine-grid B-lambda on worst-attr x HR@10 on a contiguous "
                         ">=2/3 of {50,65,80}% with USER-LEVEL CIs (Holm) lower bound > 0 AND point "
                         f">= +{MARGIN_PP}pp (A1+A2).",
            "n_ctrl": N_CTRL, "n_test_frontier": N_TEST_FR, "seed": CS.SEED,
            "K_selected": K, "K_convergence_by_candidate": conv_by_k, "K_convergence_main": conv_main,
            "matched_worst_pp": {str(int(mp*100)): {**stats[mp], "dominates": dominates[mp],
                                                    "dir_only": dir_only[mp]} for mp in MATCHED_POINTS},
            "n_matched_points_dominant": n_dom, "contiguous_ok": contiguous_ok,
            "margin_pp": MARGIN_PP, "bootstrap": "user-level B=10000 Holm-across-3-matched-points",
            "K_sensitivity_pm50pct": sens,
            "infeasibility_over_tension": {"flagged_infeasible_at_90": flagged, "tension_pairs": tension,
                                           "precision": precision, "recall": recall},
            "verdict": verdict}
    json.dump(gate, open(GATE_JSON, "w"), indent=2)
    json.dump({"gate_SD2c": gate, "target_grid": TARGET_GRID, "per_request": per_request},
              open(OUT_JSON, "w"), indent=2)
    print("\n" + json.dumps({"matched": gate["matched_worst_pp"], "verdict": verdict,
          "K": K, "infeas_prec_recall": [precision, recall]}, indent=2))

    entry = f"""
## {date.today().isoformat()} — Gate SD2c (Steam composition frontier, {sel} backbone; C2' vs
fine-grid B-lambda, worst-attr-satisfaction x HR@10; A1 margin + A2 user-level bootstrap)

**Bar (verbatim):** {gate['criterion']} Panel: 12 two-attribute + 6 three-attribute (>=3 tension),
pre-declared in the script. C2' closed-loop (tol={TOL}, max_iter={MAX_ITER}); B-lambda 200-pt
fine s-grid. Control N={N_CTRL}, frontier TEST N={N_TEST_FR}.

**K provenance (review fix):** convergence by candidate {json.dumps({str(k): round(v,3) for k,v in conv_by_k.items()})};
selected K={K} (largest within 2pp of best convergence). +/-50% sensitivity:
{json.dumps({k: v['n_dominant'] for k,v in sens.items()})} dominant points (main {n_dom}).

**Matched worst-attr points (USER-LEVEL bootstrap B=10,000, Holm across 3 points):**
{json.dumps(gate['matched_worst_pp'], indent=2)}

**Dominant at {n_dom}/3 (margin >= +{MARGIN_PP}pp AND Holm-sig AND CI>0); contiguous: {contiguous_ok}.**
DIR-ONLY points (CI>0 but margin < {MARGIN_PP}pp): {[int(float(mp)*100) for mp in MATCHED_POINTS if gate['matched_worst_pp'][str(int(mp*100))]['dir_only']]}.

**Infeasibility over tension pairs (descriptive, review fix #8):** flagged-infeasible-at-90%
= {flagged}; tension pairs = {tension}; precision={precision}, recall={recall} (wording stays
"partially flags").

**Verdict: {verdict}.** Detail in `sd2c_composition_results.json`.
"""
    with open(DECISION_MD, "a") as f:
        f.write(entry)
    print(f"\nGate SD2c: {verdict} ({time.time()-t0:.0f}s)")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
