"""CONTROL-T3 Stage 0.2 — repeat/novel decomposition of the M4A control results (Appendix E #2).

Question: on M4A (37.05% repeat targets, NO seen-item masking), is calibrated satisfaction
achieved partly by resurfacing already-seen matching items ("replay")?

We reproduce, on the frozen W1a SASRec backbone (read-only; new inference only), the exact
operating points of the frozen gates and retain the per-user top-10 lists:
  - C2a calibrator single-attribute operating points: per value, lambda = calibrator.predict(t)
    for t in {20,40,60,80}% (calibrators refit from the committed VAL curves npz, identical to
    the frozen gate).
  - T2 composer matched operating points {50,65,80}%: the SAME closed-loop control as
    t2_composer_frontier.py (warm-start lambda = calibrator.predict(target), gain K=0.5,
    TOL=0.02, MAX_ITER=20 on VAL), evaluated on TEST.

Per operating-point list we decompose:
  (a) of the SATISFIED (attribute-matching) top-10 slots, the fraction that are SEEN items
      (in the user's input history) vs UNSEEN;
  (b) HR@10 on the NOVEL-target slice (target not in the user's history) vs OVERALL.

Pre-registered DISCLOSURE rule (write before running): a scope caveat is added to C1/C2 and
Ch. 9 IF
  - the novel-slice mean calibration error exceeds 2x the overall mean calibration error
    (measured on the C2a single-attribute panel, 19 values x 4 targets), OR
  - >50% of satisfied slots at the T2 65% matched point are seen items.
Otherwise the decomposition is reported as a robustness CONFIRMATION. Amazon's structural 0%
repeat already bounds this confound on the second dataset (noted, not re-measured here).

Run:  python control_t3/stage0_appendixE/stage0_2_replay.py
"""
import os
import sys
import json
import time

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "control_t1", "stage1_baselines"))
sys.path.insert(0, os.path.join(REPO, "control_t1", "stage2_components"))
sys.path.insert(0, os.path.join(REPO, "thesis_phase1", "w1_baselines"))

OUT_JSON = os.path.join(REPO, "control_t3", "outputs", "replay_decomposition.json")
C2A_TARGETS = [0.20, 0.40, 0.60, 0.80]
MATCHED_POINTS = [0.50, 0.65, 0.80]
TOL, MAX_ITER, K_MULT = 0.02, 20, 0.5
KTOP = 10


@torch.no_grad()
def eval_lists(model, seq_all, tgt_all, device, attrs, lam_dict, mv, hist_sets, novel_mask,
               batch=1024):
    """Evaluate a fixed lambda dict, retaining per-example: joint hit, joint satisfaction,
    and seen/unseen counts among attribute-matching top-10 slots. attrs: list of (atype,aval).
    Returns aggregates + per-example arrays."""
    n = seq_all.shape[0]
    joint_mask = torch.ones(mv[attrs[0]].shape[0], dtype=torch.bool, device=device)
    for key in attrs:
        joint_mask = joint_mask & (mv[key] > 0)
    jm_cpu = joint_mask.cpu().numpy()
    joint_hit = np.zeros(n, dtype=np.float32)
    joint_sat = np.zeros(n, dtype=np.float32)
    seen_match = np.zeros(n, dtype=np.int64)     # matching top-10 slots that are seen
    match_slots = np.zeros(n, dtype=np.int64)    # matching top-10 slots total
    off = 0
    for i in range(0, n, batch):
        seq = seq_all[i:i + batch].to(device)
        bsz = seq.shape[0]
        tgt = tgt_all[i:i + bsz].to(device)
        logits = model(seq)
        logits[:, 0] = -1e30
        boost = torch.zeros_like(logits)
        for key in attrs:
            boost = boost + lam_dict[key] * mv[key]
        top = torch.topk(logits + boost, KTOP, dim=1).indices
        hit = (top == tgt.unsqueeze(1)).any(1)
        joint_hit[off:off + bsz] = hit.cpu().numpy()
        joint_sat[off:off + bsz] = joint_mask[top].float().mean(1).cpu().numpy()
        top_np = top.cpu().numpy()
        for b in range(bsz):
            u = off + b
            row = top_np[b]
            matching = row[jm_cpu[row]]
            match_slots[u] = len(matching)
            if len(matching):
                hs = hist_sets[u]
                seen_match[u] = sum(1 for it in matching if it in hs)
        off += bsz
        del logits
    novel = novel_mask
    return {
        "joint_hit_mean": float(joint_hit.mean()),
        "joint_sat_mean": float(joint_sat.mean()),
        "HR10_overall_pct": float(joint_hit.mean() * 100),
        "HR10_novel_pct": float(joint_hit[novel].mean() * 100) if novel.any() else None,
        "HR10_repeat_pct": float(joint_hit[~novel].mean() * 100) if (~novel).any() else None,
        "joint_sat_novel": float(joint_sat[novel].mean()) if novel.any() else None,
        "n_match_slots": int(match_slots.sum()),
        "n_seen_match_slots": int(seen_match.sum()),
        "seen_frac_of_match_slots": (float(seen_match.sum() / match_slots.sum())
                                     if match_slots.sum() > 0 else 0.0),
        "_joint_sat_arr": joint_sat, "_novel": novel,
    }


def main():
    t0 = time.time()
    from legacy_io.loaders import load_meta, load_split
    from probes.common_safety import check_gpu_idle
    from train_plain_sasrec import to_tensors
    import common as C1
    import common2 as C2

    check_gpu_idle("CONTROL-T3 Stage 0.2 replay pre-launch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_items = load_meta()["n_items"]
    lookups, panel, name2idx = C1.load_attribute_data(device)
    mv, _ = C1.build_match_vectors(lookups, panel, name2idx, device)
    model = C1.load_frozen_backbone(device, n_items)
    lam_full = json.load(open(os.path.join(REPO, "control_t1/outputs/stage1_results.json")))["lambda_full_by_type"]

    # calibrators refit from committed VAL curves (identical to frozen gate)
    npz = np.load(os.path.join(REPO, "control_t1/outputs/stage2_c1_calibrator_curves.npz"))
    calib = {}
    for req in C1.SINGLE_REQUESTS:
        rid = req["id"]
        sat, lam = npz[f"{rid}__val_sat"], npz[f"{rid}__val_lam"]
        order = np.argsort(sat)
        iso = IsotonicRegression(out_of_bounds="clip", increasing=True)
        iso.fit(sat[order], lam[order])
        calib[rid] = iso

    va_seq, va_tgt = to_tensors(load_split("val"))
    te_seq, te_tgt = to_tensors(load_split("test"))
    va_seq, va_tgt = va_seq.to(device), va_tgt.to(device)
    te_tgt_np = te_tgt.numpy()

    # per-user history sets (model input) + novel-target mask
    te_seq_np = te_seq.numpy()
    hist_sets = [set(int(x) for x in row[row > 0]) for row in te_seq_np]
    novel_mask = np.array([te_tgt_np[u] not in hist_sets[u] for u in range(len(hist_sets))])
    repeat_frac = float((~novel_mask).mean())
    print(f"[0.2] test users={len(hist_sets)} repeat_frac={repeat_frac*100:.2f}% "
          f"(dataset stat ~37.05%)  ({time.time()-t0:.0f}s)", flush=True)

    # ---------- C2a single-attribute operating points ----------
    c2a = {}
    novel_err, overall_err = [], []
    for req in C1.SINGLE_REQUESTS:
        rid = req["id"]; key = req["attrs"][0]
        per_t = {}
        for t in C2A_TARGETS:
            lam = float(calib[rid].predict([t])[0])
            r = eval_lists(model, te_seq, te_tgt, device, [key], {key: lam}, mv,
                           hist_sets, novel_mask)
            overall_err.append(abs(r["joint_sat_mean"] - t) * 100)
            if r["joint_sat_novel"] is not None:
                novel_err.append(abs(r["joint_sat_novel"] - t) * 100)
            per_t[str(t)] = {k: v for k, v in r.items() if not k.startswith("_")}
            per_t[str(t)]["lambda"] = lam
        c2a[rid] = per_t
        print(f"  [C2a] {rid} done ({time.time()-t0:.0f}s)", flush=True)
    c2a_overall_err = float(np.mean(overall_err))
    c2a_novel_err = float(np.mean(novel_err))

    # ---------- T2 composer matched operating points {50,65,80}% ----------
    t2 = {}
    seen_frac_at_65 = {"n_match": 0, "n_seen": 0}
    for req in C1.COMPOSED_REQUESTS:
        rid = req["id"]; attrs = req["attrs"]
        per_mp = {}
        for mp in MATCHED_POINTS:
            lam = {(a, v): float(calib[f"{a}:{v}"].predict([mp])[0]) for a, v in attrs}
            converged = False
            for _ in range(MAX_ITER):
                means = C2.composed_fixed_lambda_means(model, va_seq, va_tgt, device, attrs, mv, lam)
                errs = {k: mp - means["per_attr_sat"][f"{k[0]}:{k[1]}"] for k in lam}
                if all(abs(e) <= TOL for e in errs.values()):
                    converged = True; break
                for k in lam:
                    lam[k] = lam[k] + K_MULT * lam_full[k[0]] * errs[k]
            r = eval_lists(model, te_seq, te_tgt, device, attrs, lam, mv, hist_sets, novel_mask)
            per_mp[str(mp)] = {k: v for k, v in r.items() if not k.startswith("_")}
            per_mp[str(mp)]["feasible"] = converged
            if mp == 0.65:
                seen_frac_at_65["n_match"] += r["n_match_slots"]
                seen_frac_at_65["n_seen"] += r["n_seen_match_slots"]
        t2[rid] = per_mp
        print(f"  [T2] {rid} done ({time.time()-t0:.0f}s)", flush=True)

    seen_frac_65 = (seen_frac_at_65["n_seen"] / seen_frac_at_65["n_match"]
                    if seen_frac_at_65["n_match"] > 0 else 0.0)

    # ---------- disclosure rule ----------
    trig_novel = c2a_novel_err > 2.0 * c2a_overall_err
    trig_seen65 = seen_frac_65 > 0.50
    caveat = bool(trig_novel or trig_seen65)
    record = "CAVEAT" if caveat else "ROBUSTNESS-CONFIRMATION"

    out = {
        "gate": "Stage0.2_replay_decomposition", "dataset": "m4a_w1a_sasrec",
        "repeat_target_fraction": repeat_frac,
        "c2a_overall_calibration_error_pp": c2a_overall_err,
        "c2a_novel_slice_calibration_error_pp": c2a_novel_err,
        "novel_err_over_overall_ratio": c2a_novel_err / c2a_overall_err if c2a_overall_err else None,
        "t2_65pct_seen_fraction_of_matching_slots": seen_frac_65,
        "disclosure": {
            "trigger_novel_err_gt_2x_overall": bool(trig_novel),
            "trigger_seen_gt_50pct_at_65": bool(trig_seen65),
            "record": record,
            "rule": "caveat iff novel-slice cal error > 2x overall OR >50% satisfied slots seen at 65%",
        },
        "amazon_note": "Amazon item-kNN has structural 0% repeat (seen-item masking in backbone "
                       "definition), which bounds this replay confound on the second dataset by construction.",
        "c2a_operating_points": c2a,
        "t2_matched_operating_points": t2,
    }
    json.dump(out, open(OUT_JSON, "w"), indent=2)
    print(f"\n[0.2] C2a overall err={c2a_overall_err:.3f}pp novel-slice err={c2a_novel_err:.3f}pp "
          f"(ratio {c2a_novel_err/c2a_overall_err:.2f}x); T2 65% seen-frac={seen_frac_65*100:.1f}%")
    print(f"[0.2] disclosure record: {record}  (triggers: novel2x={trig_novel}, seen65={trig_seen65})")
    print(f"wrote {OUT_JSON}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
