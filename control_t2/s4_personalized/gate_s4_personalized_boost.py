"""CONTROL-T2 S4 — personalized-boost diversity probe (M4A, inference-only, FROZEN W1a backbone).

The "probe further" answer to Phase 1's diversity failure (Gate C2c FAIL, C2c' FAIL; diagnosed
root cause: the attribute boost is IDENTICAL for all users, so the same high-logit matching items
surface in everyone's top-10 -> one item in 64% of users' lists, coverage collapses). S4
PERSONALIZES the boost using the frozen backbone's OWN representations (no training):

  boost_u(i) = lambda * match_a(i) * sim(u, i),
  sim(u, i)  = cosine( user_state_u , item_emb_i )   [W1a SASRec's last hidden state & item emb;
               the base logit is their UN-normalized dot product, so sim is its normalized form]

PRE-REGISTERED (written BEFORE any evaluation, per honesty rules):
  - sim normalization: sim01(u,i) = relu(cosine) (negatives clipped to 0) -- keeps the boost
    non-negative so satisfaction is monotone in lambda (a control requirement), and only
    user-ALIGNED matching items are promoted (the personalization); pre-declared, not tuned.
  - candidate construction: FULL-catalog rerank by boosted = logits + boost_u; top-10 (no pool
    restriction; the boost itself is the mechanism, cf. the calibrator's direct steering).
  - operating point: sweep lambda over linspace(0, 2*lambda_full_type, 25); interpolate every
    metric at EXACTLY 60% mean satisfaction (mirrors Stage 1 criterion-(iii) / Gate C2c method).
  - B-lambda reference (non-personalized): boosted = logits + lambda*match_a (Phase-1 mechanism),
    same 60% operating point -- the retention baseline and the concentration/coverage contrast.

GATE S4 (= Gate C2c's bars, UNCHANGED, third and FINAL diversity attempt): (a) mean coverage gap
at matched 60% satisfaction within +-5pp of unsteered backbone coverage (62.00%); (b) HR@10
retention within CI of B-lambda at matched 60% (mean per-request CI lower bound >= -2pp). Both
required. ALSO report the concentration diagnostic (max item share across users' top-10; Phase 1's
64% is the number to beat). PASS -> diversity revives with personalization as the contribution.
FAIL -> diversity closed permanently for this thesis (three characterized failures), no fourth.

Run from repo root (appends a dated Gate S4 entry to DECISION6):
    python control_t2/s4_personalized/gate_s4_personalized_boost.py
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
from train_plain_sasrec import to_tensors  # noqa: E402
import common as C1  # noqa: E402

CT1_OUT = C1.CT1_OUT
OUT = os.path.join(REPO, "control_t2", "outputs")
STAGE1_JSON = os.path.join(CT1_OUT, "stage1_results.json")
OUT_RESULTS = os.path.join(OUT, "s4_personalized_boost_results.json")
GATE_JSON = os.path.join(OUT, "gate_s4_results.json")
DECISION_MD = os.path.join(REPO, "outputs", "DECISION6.md")

TARGET_SAT = 0.60
GRID_N = 25
GRID_MAX_MULT = 2.0
GATE_COV_GAP_PP = 5.0
GATE_HR10_CI_FLOOR_PP = -2.0
EVAL_BATCH = 1024
KTOP = 10


@torch.no_grad()
def sweep_value(model, seq_all, tgt_all, device, vec, lam_grid, item_emb_norm, n_items):
    """Sweep lambda for BOTH personalized (logits+lam*match*relu(cos)) and B-lambda
    (logits+lam*match). Returns per-method dicts of sat/HR10 curves, per-example hit at each
    lambda, coverage curve, and per-item appearance counts at each lambda (for concentration)."""
    n = seq_all.shape[0]; nL = len(lam_grid)
    out = {m: {"hit": np.zeros((nL, n), np.float32), "sat": np.zeros((nL, n), np.float32),
               "cov": [np.zeros(n_items + 1, bool) for _ in range(nL)],
               "itemcount": np.zeros((nL, n_items + 1), np.int32)} for m in ("pers", "blam")}
    off = 0
    for i in range(0, n, EVAL_BATCH):
        seq = seq_all[i:i + EVAL_BATCH].to(device); bsz = seq.shape[0]
        tgt = tgt_all[i:i + bsz].to(device)
        h = model.encode(seq); last = h[:, -1, :]                      # (bsz, hidden)
        logits = last @ model.item_emb.weight.t(); logits[:, 0] = -1e30
        last_norm = last / (last.norm(dim=1, keepdim=True) + 1e-8)
        cos = last_norm @ item_emb_norm.t()                            # (bsz, V+1) cosine
        relu_cos = torch.clamp(cos, min=0.0)
        for li, lam in enumerate(lam_grid):
            for m, boost in (("pers", lam * vec * relu_cos), ("blam", lam * vec)):
                tp = torch.topk(logits + boost, KTOP, dim=1).indices
                out[m]["hit"][li, off:off + bsz] = (tp == tgt.unsqueeze(1)).any(1).cpu().numpy()
                out[m]["sat"][li, off:off + bsz] = (vec[tp] > 0).float().mean(1).cpu().numpy()
                tp_np = tp.cpu().numpy()
                for row in tp_np:
                    out[m]["cov"][li][row] = True
                np.add.at(out[m]["itemcount"][li], tp_np.ravel(), 1)
        off += bsz
        del logits, cos, relu_cos
    res = {}
    for m in ("pers", "blam"):
        res[m] = {"sat_curve": out[m]["sat"].mean(1), "hr10_curve": out[m]["hit"].mean(1),
                  "cov_curve": np.array([100.0 * c[1:].sum() / n_items for c in out[m]["cov"]]),
                  "hit_pe": out[m]["hit"],
                  "concentration_curve": out[m]["itemcount"].max(1) / n,  # max item share per lambda
                  }
    return res


def matched_ci(a_pe, b_pe, seed=1997, b=10000):
    diff = (a_pe - b_pe).astype(float)
    boot = paired_bootstrap(diff[None, :], len(diff), seed=seed, b=b)[:, 0]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(diff.mean()), [float(lo), float(hi)], boot_pvalue(boot)


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    check_gpu_idle("CONTROL-T2 S4 personalized-boost pre-launch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_items = load_meta()["n_items"]
    stage1 = json.load(open(STAGE1_JSON))
    unsteered_cov = stage1["unsteered"]["coverage_pct"]
    lam_full_type = stage1["lambda_full_by_type"]

    lookups, panel, name2idx = C1.load_attribute_data(device)
    mv, pools = C1.build_match_vectors(lookups, panel, name2idx, device)
    model = C1.load_frozen_backbone(device, n_items)
    item_emb_norm = model.item_emb.weight / (model.item_emb.weight.norm(dim=1, keepdim=True) + 1e-8)
    test = load_split("test"); te_seq, te_tgt = to_tensors(test)
    print(f"[S4] loaded W1a backbone, {n_items} items, {te_seq.shape[0]} test; unsteered_cov="
          f"{unsteered_cov:.2f}% ({time.time()-t0:.0f}s)", flush=True)

    per_request = []
    for req in C1.SINGLE_REQUESTS:
        rid = req["id"]; atype, aval = req["attrs"][0]; vec = mv[(atype, aval)]
        grid = np.linspace(0, lam_full_type[atype] * GRID_MAX_MULT, GRID_N)
        sw = sweep_value(model, te_seq, te_tgt, device, vec, grid, item_emb_norm, n_items)
        row = {"id": rid}
        for m in ("pers", "blam"):
            s = sw[m]; order = np.argsort(s["sat_curve"])
            cov60 = float(np.interp(TARGET_SAT, s["sat_curve"][order], s["cov_curve"][order]))
            conc60 = float(np.interp(TARGET_SAT, s["sat_curve"][order], s["concentration_curve"][order]))
            ni = int(np.argmin(np.abs(s["sat_curve"] - TARGET_SAT)))
            row[m] = {"cov60": cov60, "conc60": conc60, "nearest_lambda": float(grid[ni]),
                      "achieved_sat_at_nearest_pct": float(s["sat_curve"][ni] * 100),
                      "hit_pe_at60": s["hit_pe"][ni], "hr10_at60_pct": float(s["hit_pe"][ni].mean() * 100),
                      "max_sat_pct": float(s["sat_curve"].max() * 100)}
        # retention: personalized vs B-lambda at matched 60%
        md, ci, p = matched_ci(row["pers"]["hit_pe_at60"], row["blam"]["hit_pe_at60"])
        row["cov_gap_pp"] = unsteered_cov - row["pers"]["cov60"]
        row["hr10_diff_pp"] = md * 100; row["hr10_diff_ci95_pp"] = [ci[0] * 100, ci[1] * 100]
        for m in ("pers", "blam"):
            row[m].pop("hit_pe_at60")
        per_request.append(row)
        print(f"  [S4] {rid}: pers cov60={row['pers']['cov60']:.1f}% (gap {row['cov_gap_pp']:+.1f}pp) "
              f"conc={row['pers']['conc60']*100:.1f}% | blam cov60={row['blam']['cov60']:.1f}% "
              f"conc={row['blam']['conc60']*100:.1f}% | HR10diff={row['hr10_diff_pp']:+.2f}pp "
              f"(sat_reached={row['pers']['max_sat_pct']:.0f}%) ({time.time()-t0:.0f}s)", flush=True)

    mean_cov_gap = float(np.mean([r["cov_gap_pp"] for r in per_request]))
    ci_lowers = [r["hr10_diff_ci95_pp"][0] for r in per_request]
    mean_ci_lower = float(np.mean(ci_lowers))
    mean_conc_pers = float(np.mean([r["pers"]["conc60"] for r in per_request])) * 100
    mean_conc_blam = float(np.mean([r["blam"]["conc60"] for r in per_request])) * 100
    max_conc_pers = float(np.max([r["pers"]["conc60"] for r in per_request])) * 100
    pass_a = abs(mean_cov_gap) <= GATE_COV_GAP_PP
    pass_b = mean_ci_lower >= GATE_HR10_CI_FLOOR_PP
    verdict = "PASS" if (pass_a and pass_b) else "FAIL"

    gate = {"gate": "S4", "component": "personalized_boost_diversity", "dataset": "m4a_onion",
            "backbone": "frozen_W1a_SASRec",
            "criterion": f"(a) mean coverage gap at matched 60% satisfaction within +-{GATE_COV_GAP_PP}pp "
                         f"of unsteered ({unsteered_cov:.2f}%); (b) HR@10 retention vs B-lambda at "
                         f"matched 60%, mean per-request CI lower bound >= {GATE_HR10_CI_FLOOR_PP}pp.",
            "unsteered_coverage_pct": unsteered_cov,
            "mean_coverage_gap_pp": mean_cov_gap, "pass_a_coverage": pass_a,
            "mean_hr10_ci_lower_pp": mean_ci_lower, "pass_b_retention": pass_b,
            "concentration_personalized_mean_pct": mean_conc_pers,
            "concentration_personalized_max_pct": max_conc_pers,
            "concentration_blambda_mean_pct": mean_conc_blam,
            "phase1_concentration_baseline_pct": 64.0, "verdict": verdict}
    json.dump(gate, open(GATE_JSON, "w"), indent=2)
    json.dump({"gate_S4": gate, "per_request": per_request}, open(OUT_RESULTS, "w"), indent=2)
    print(json.dumps(gate, indent=2))

    action = ("Personalized boost restores coverage to within the tight band while retaining "
              "B-lambda's accuracy -- diversity REVIVES with the personalization mechanism as the "
              "contribution." if verdict == "PASS" else
              "Personalized boost failed the coverage/retention bars -- per the handoff, diversity "
              "is now closed PERMANENTLY for this thesis (three characterized failures: MMR C2c, "
              "quota C2c', personalized S4); no fourth design under any framing. The concentration "
              "diagnostic vs Phase 1's 64% is reported either way.")
    entry = f"""
## {date.today().isoformat()} — Gate S4 (CONTROL-T2 §S4, personalized-boost diversity probe on the
FROZEN W1a M4A backbone; boost_u(i)=lambda*match*relu(cos(user_state,item_emb)), inference-only,
THIRD and FINAL diversity attempt)

**Criterion:** {gate['criterion']} Sim/normalization/candidate-pool pre-registered in the script
docstring before evaluation. 19-request single-attribute panel, matched 60% satisfaction.

**(a) Coverage:** mean gap = {mean_cov_gap:+.2f}pp (needs |gap|<={GATE_COV_GAP_PP}pp). Pass: {pass_a}.

**(b) HR@10 retention:** mean per-request 95%-CI lower bound of (personalized - B-lambda) HR@10 at
matched 60% = {mean_ci_lower:+.2f}pp (needs >={GATE_HR10_CI_FLOOR_PP}pp). Pass: {pass_b}.

**Concentration diagnostic (max item share across users' top-10 at 60%):** personalized mean
{mean_conc_pers:.1f}% (max {max_conc_pers:.1f}%) vs B-lambda {mean_conc_blam:.1f}% vs Phase 1's
64% baseline.

**Verdict: {verdict}.**

**Action taken:** {action}
"""
    with open(DECISION_MD, "a") as f:
        f.write(entry)
    print(f"\nGate S4: {verdict}  ({time.time()-t0:.0f}s)")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
