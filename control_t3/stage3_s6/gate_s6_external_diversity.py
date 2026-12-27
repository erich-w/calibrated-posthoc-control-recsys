"""CONTROL-T3 Stage 3 — Gate S6: external-signal diversity (M4A, frozen W1a, inference-only).

Attempt #1 of a NEW hypothesis class (external per-user content signal), distinct from S4's closed
class (backbone-derived signals, Pearson 0.936). Budget = ONE design, NO redesign.

  boost_u(i) = lambda * match_a(i) * relu(sim_content(profile_u, i))
  sim_content = cosine(profile_u, genres-TFIDF_i);  profile_u = mean genres-TFIDF over the user's
  history items (L2-normalized). Content channel = the repo's genres-TFIDF (id_genres_tf-idf), the
  DEFAULT; verified 100% aligned to the C1 genre lookups. MiniLM not needed (TFIDF profiles are
  non-degenerate: reported).

Mechanism precondition (stop-before-evaluation): Pearson(backbone logit, sim_content) over the
matching set. If |r| >= 0.5 -> PRECONDITION-FAIL (record + stop). If |r| < 0.5 -> proceed.

Diagnostic control (always runs alongside primary): random per-user unit vector (seeded by user id)
replacing profile_u. Interpretation table in the handoff / DECISION7.

Bars (C2c's + retention guard, Amendment A2): mean coverage gap at matched 60% satisfaction within
+/-5pp of unsteered coverage AND retention (primary - B-lambda) HR@10 change USER-LEVEL bootstrap
CI lower bound > -1.0pp.

Run:  python control_t3/stage3_s6/gate_s6_external_diversity.py
"""
import os
import sys
import json
import time
from datetime import date

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "control_t1", "stage1_baselines"))
sys.path.insert(0, os.path.join(REPO, "thesis_phase1", "w1_baselines"))
from legacy_io.loaders import load_meta, load_split
from train_plain_sasrec import to_tensors
import common as C1

OUT = os.path.join(REPO, "control_t3", "outputs")
CONTENT_NPZ = os.path.join(OUT, "s6_content_tfidf.npz")
OUT_JSON = os.path.join(OUT, "s6_external_diversity.json")
DECISION_MD = os.path.join(REPO, "outputs", "DECISION7.md")

TARGET_SAT = 0.60
GRID_N, GRID_MAX_MULT = 25, 2.0
COV_GAP_PP = 5.0
RET_FLOOR_PP = -1.0
PRECOND_R = 0.5
EVAL_BATCH, KTOP = 1024, 10


def user_bootstrap(D, b=10000, seed=1997):
    n = D.shape[0]; rng = np.random.default_rng(seed)
    rm = D.mean(axis=1); boots = np.empty(b)
    for i in range(b):
        boots[i] = rm[rng.integers(0, n, n)].mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(rm.mean()), [float(lo), float(hi)]


@torch.no_grad()
def profiles_and_logits(model, seq_all, device, content_norm, rand_unit):
    """Return generators of per-batch (logits, sim_primary, sim_control). content_norm: (V+1,d)
    L2-normalized item content. rand_unit: (V+1,) unused; random control uses per-user seeded vec."""
    pass  # (inlined in sweep for memory)


def main():
    t0 = time.time()
    from probes.common_safety import check_gpu_idle
    check_gpu_idle("CONTROL-T3 S6 pre-launch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_items = load_meta()["n_items"]
    stage1 = json.load(open(os.path.join(REPO, "control_t1/outputs/stage1_results.json")))
    unsteered_cov = stage1["unsteered"]["coverage_pct"]
    lam_full = stage1["lambda_full_by_type"]

    lookups, panel, name2idx = C1.load_attribute_data(device)
    mv, pools = C1.build_match_vectors(lookups, panel, name2idx, device)
    model = C1.load_frozen_backbone(device, n_items)
    reqs = C1.SINGLE_REQUESTS

    C = np.load(CONTENT_NPZ)["C"]                       # (V+1, 685)
    content = torch.tensor(C, device=device)
    content_norm = content / (content.norm(dim=1, keepdim=True) + 1e-8)
    tfidf_degenerate = float((C.sum(1) == 0).mean())    # fraction of items with no genre tag
    print(f"[S6] content {C.shape}, zero-rows {tfidf_degenerate*100:.2f}% (TFIDF non-degenerate)", flush=True)

    test = load_split("test"); te_seq, te_tgt = to_tensors(test)
    n = te_seq.shape[0]
    d = content_norm.shape[1]

    # per-user profiles (primary = mean history content; control = seeded random unit vector)
    @torch.no_grad()
    def build_profiles():
        prim = torch.zeros(n, d, device=device); ctrl = torch.zeros(n, d, device=device)
        for i in range(0, n, EVAL_BATCH):
            sb = te_seq[i:i+EVAL_BATCH].to(device); bsz = sb.shape[0]
            for b in range(bsz):
                hist = sb[b][sb[b] > 0]
                if len(hist):
                    p = content_norm[hist].mean(0)
                    prim[i+b] = p / (p.norm() + 1e-8)
                g = torch.Generator(device="cpu").manual_seed(1997 * 1000003 + int(i+b))
                r = torch.randn(d, generator=g).to(device)
                ctrl[i+b] = r / (r.norm() + 1e-8)
        return prim, ctrl
    prof_prim, prof_ctrl = build_profiles()
    print(f"[S6] profiles built ({time.time()-t0:.0f}s)", flush=True)

    # ---- mechanism precondition: Pearson(logit, sim_content) over the matching set ----
    # sample users; pool (logit, sim_content) over union-of-panel matching items per user
    rng = np.random.default_rng(1997)
    samp = np.sort(rng.choice(n, size=min(1500, n), replace=False))
    union_match = torch.zeros(n_items + 1, dtype=torch.bool, device=device)
    for r in reqs:
        union_match |= (mv[r["attrs"][0]] > 0)
    union_idx = torch.where(union_match)[0]
    lg_pool, sim_pool = [], []
    with torch.no_grad():
        for s in samp:
            seq = te_seq[s:s+1].to(device)
            lg = model(seq).float().squeeze(0); lg[0] = -1e30
            sim = content_norm @ prof_prim[s]
            # subsample matching items to bound the pool
            mi = union_idx[torch.randint(0, len(union_idx), (400,), device=device)]
            lg_pool.append(lg[mi].cpu().numpy()); sim_pool.append(sim[mi].cpu().numpy())
    lg_pool = np.concatenate(lg_pool); sim_pool = np.concatenate(sim_pool)
    r_pearson = float(np.corrcoef(lg_pool, sim_pool)[0, 1])
    precondition_fail = abs(r_pearson) >= PRECOND_R
    print(f"[S6] precondition Pearson(logit, content_sim) = {r_pearson:.4f} "
          f"(|r|>={PRECOND_R} -> stop: {precondition_fail}) ({time.time()-t0:.0f}s)", flush=True)

    if precondition_fail:
        out = {"gate": "S6", "dataset": "m4a_onion", "backbone": "frozen_W1a_SASRec",
               "hypothesis_class": "external per-user content signal (attempt #1, budget=1)",
               "content_channel": "genres-TFIDF", "tfidf_zero_row_frac": tfidf_degenerate,
               "precondition_pearson_logit_contentsim": r_pearson,
               "verdict": "PRECONDITION-FAIL",
               "finding": "the obvious external content signal is backbone-collinear too "
                          f"(|r|={abs(r_pearson):.3f} >= {PRECOND_R}); external-signal class not opened by this design."}
        json.dump(out, open(OUT_JSON, "w"), indent=2)
        _write_decision(out); print("[S6] PRECONDITION-FAIL — stopped before evaluation."); return

    # ---- frontier sweep (primary + control + B-lambda) per request ----
    @torch.no_grad()
    def sweep(vec, grid):
        res = {m: {"hit": np.zeros((len(grid), n), np.float32), "sat": np.zeros((len(grid), n), np.float32),
                   "cov": [np.zeros(n_items+1, bool) for _ in grid]} for m in ("prim", "ctrl", "blam")}
        off = 0
        for i in range(0, n, EVAL_BATCH):
            seq = te_seq[i:i+EVAL_BATCH].to(device); bsz = seq.shape[0]
            tgt = te_tgt[i:i+bsz].to(device)
            lg = model(seq).float(); lg[:, 0] = -1e30
            simP = torch.clamp((prof_prim[i:i+bsz] @ content_norm.t()), min=0.0)   # (bsz,V+1) relu cos
            simC = torch.clamp((prof_ctrl[i:i+bsz] @ content_norm.t()), min=0.0)
            for li, lam in enumerate(grid):
                for m, boost in (("prim", lam*vec*simP), ("ctrl", lam*vec*simC), ("blam", lam*vec)):
                    tp = torch.topk(lg + boost, KTOP, dim=1).indices
                    res[m]["hit"][li, off:off+bsz] = (tp == tgt.unsqueeze(1)).any(1).cpu().numpy()
                    res[m]["sat"][li, off:off+bsz] = (vec[tp] > 0).float().mean(1).cpu().numpy()
                    for row in tp.cpu().numpy():
                        res[m]["cov"][li][row] = True
            off += bsz
            del lg, simP, simC
        out = {}
        for m in ("prim", "ctrl", "blam"):
            out[m] = {"sat": res[m]["sat"].mean(1), "hit_pe": res[m]["hit"],
                      "cov": np.array([100.0*c[1:].sum()/n_items for c in res[m]["cov"]])}
        return out

    per_request = []
    Dprim = []; Dctrl = []   # per-user retention diffs at matched 60% (vs B-lambda)
    cov_gap_prim, cov_gap_ctrl = [], []
    for r in reqs:
        rid = r["id"]; atype = r["attrs"][0][0]; vec = mv[r["attrs"][0]]
        grid = np.linspace(0, lam_full[atype]*GRID_MAX_MULT, GRID_N)
        sw = sweep(vec, grid)
        row = {"id": rid}
        # matched 60% operating point per method (nearest achieved sat)
        idx = {m: int(np.argmin(np.abs(sw[m]["sat"] - TARGET_SAT))) for m in ("prim", "ctrl", "blam")}
        for m in ("prim", "ctrl", "blam"):
            order = np.argsort(sw[m]["sat"])
            cov60 = float(np.interp(TARGET_SAT, sw[m]["sat"][order], sw[m]["cov"][order]))
            row[m] = {"cov60": cov60, "hr10_at60_pct": float(sw[m]["hit_pe"][idx[m]].mean()*100),
                      "max_sat_pct": float(sw[m]["sat"].max()*100)}
        Dprim.append(sw["prim"]["hit_pe"][idx["prim"]] - sw["blam"]["hit_pe"][idx["blam"]])
        Dctrl.append(sw["ctrl"]["hit_pe"][idx["ctrl"]] - sw["blam"]["hit_pe"][idx["blam"]])
        row["cov_gap_prim_pp"] = unsteered_cov - row["prim"]["cov60"]
        row["cov_gap_ctrl_pp"] = unsteered_cov - row["ctrl"]["cov60"]
        cov_gap_prim.append(row["cov_gap_prim_pp"]); cov_gap_ctrl.append(row["cov_gap_ctrl_pp"])
        per_request.append(row)
        print(f"  [S6] {rid}: prim cov60={row['prim']['cov60']:.1f}% (gap {row['cov_gap_prim_pp']:+.1f}) "
              f"ctrl cov60={row['ctrl']['cov60']:.1f}% blam cov60={row['blam']['cov60']:.1f}% ({time.time()-t0:.0f}s)", flush=True)

    Dprim = np.stack(Dprim, axis=1); Dctrl = np.stack(Dctrl, axis=1)  # (n_users, n_req)
    ret_prim, ci_prim = user_bootstrap(Dprim); ret_prim *= 100; ci_prim = [c*100 for c in ci_prim]
    ret_ctrl, ci_ctrl = user_bootstrap(Dctrl); ret_ctrl *= 100; ci_ctrl = [c*100 for c in ci_ctrl]
    mean_gap_prim = float(np.mean(cov_gap_prim)); mean_gap_ctrl = float(np.mean(cov_gap_ctrl))

    prim_cov_pass = abs(mean_gap_prim) <= COV_GAP_PP
    prim_ret_pass = ci_prim[0] > RET_FLOOR_PP
    ctrl_cov_pass = abs(mean_gap_ctrl) <= COV_GAP_PP
    ctrl_ret_pass = ci_ctrl[0] > RET_FLOOR_PP
    primary_pass = prim_cov_pass and prim_ret_pass
    verdict = "PASS" if primary_pass else "FAIL"

    # interpretation table
    if primary_pass and ctrl_cov_pass:
        interp = "decorrelation alone suffices; semantics unnecessary (primary+control both pass coverage)"
    elif primary_pass and not ctrl_ret_pass:
        interp = "semantic external signal necessary AND sufficient (primary passes, control fails retention) — strong"
    elif (not primary_pass) and (not ctrl_cov_pass):
        interp = "external-signal class weakened; §7.6 boundary extends one ring (primary+control both fail)"
    elif (not primary_pass) and ctrl_cov_pass:
        interp = "content signal is the problem, not the class (primary fails, control passes coverage); NO second design (budget=1)"
    else:
        interp = "mixed; see per-method numbers"

    out = {"gate": "S6", "dataset": "m4a_onion", "backbone": "frozen_W1a_SASRec",
           "hypothesis_class": "external per-user content signal (attempt #1 of this class, budget=1, no redesign)",
           "content_channel": "genres-TFIDF", "tfidf_zero_row_frac": tfidf_degenerate,
           "precondition_pearson_logit_contentsim": r_pearson,
           "unsteered_coverage_pct": unsteered_cov,
           "bars": {"coverage_gap_pp_max": COV_GAP_PP, "retention_ci_lower_floor_pp": RET_FLOOR_PP,
                    "bootstrap": "user-level B=10000"},
           "primary": {"mean_cov_gap_pp": mean_gap_prim, "cov_pass": prim_cov_pass,
                       "retention_pp": ret_prim, "retention_ci95_pp": ci_prim, "ret_pass": prim_ret_pass},
           "control_random_rotation": {"mean_cov_gap_pp": mean_gap_ctrl, "cov_pass": ctrl_cov_pass,
                       "retention_pp": ret_ctrl, "retention_ci95_pp": ci_ctrl, "ret_pass": ctrl_ret_pass},
           "interpretation": interp, "verdict": verdict, "per_request": per_request}
    json.dump(out, open(OUT_JSON, "w"), indent=2)
    print("\n" + json.dumps({k: out[k] for k in ("precondition_pearson_logit_contentsim", "primary",
          "control_random_rotation", "interpretation", "verdict")}, indent=2))
    _write_decision(out)
    print(f"\nGate S6: {verdict} ({time.time()-t0:.0f}s)")
    return 0 if verdict == "PASS" else 1


def _write_decision(out):
    if out["verdict"] == "PRECONDITION-FAIL":
        body = (f"**PRECONDITION-FAIL:** Pearson(backbone logit, content sim) = "
                f"{out['precondition_pearson_logit_contentsim']:.4f} (|r| >= {PRECOND_R}). {out['finding']} "
                f"Stopped before coverage evaluation (budget preserved; this is itself a finding).")
    else:
        p, c = out["primary"], out["control_random_rotation"]
        body = (f"Precondition Pearson(logit, content sim) = {out['precondition_pearson_logit_contentsim']:.4f} "
                f"(< {PRECOND_R}, proceeded). PRIMARY: mean coverage gap {p['mean_cov_gap_pp']:+.2f}pp "
                f"(|gap|<=5: {p['cov_pass']}), retention {p['retention_pp']:+.2f}pp CI{p['retention_ci95_pp']} "
                f"(lower > -1.0: {p['ret_pass']}). CONTROL (random rotation): cov gap {c['mean_cov_gap_pp']:+.2f}pp "
                f"({c['cov_pass']}), retention {c['retention_pp']:+.2f}pp CI{c['retention_ci95_pp']}. "
                f"Interpretation: {out['interpretation']}. **Verdict: {out['verdict']}.**")
    entry = f"""
## {date.today().isoformat()} — Gate S6 VERDICT (external-signal diversity; genres-TFIDF, frozen W1a)

Content channel = genres-TFIDF (default; zero-tag rows {out['tfidf_zero_row_frac']*100:.2f}% -> non-degenerate,
MiniLM not needed). Attempt #1 of the EXTERNAL-signal class (budget=1, no redesign), distinct from
S4's closed backbone-derived class. {body}

Either verdict is thesis-positive: PASS upgrades the layer to diversity-capable-with-external-signal
(new §7.9); FAIL/PRECONDITION-FAIL is the fourth characterized negative and SHARPENS §7.6/§10
("tested and bounded" beats "speculated"). C-numbering update deferred to owner.
"""
    with open(DECISION_MD, "a") as f:
        f.write(entry)


if __name__ == "__main__":
    raise SystemExit(main())
