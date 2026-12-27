"""Phase 1: Items 5 & 6 — Exact Catalog Feasibility (Precision/Recall/FPR) & Reproducibility Extraction.

Zero GPU required; reads only frozen lookup matrices, result JSONs, and training metadata.
Saves:
  outputs/item5_feasibility_analysis.json
  outputs/item6_reproducibility_tables.json
"""
import os
import sys
import json
import itertools
import numpy as np

from local_bootstrap import init_paths, json_default, PROJECT_ROOT, REPO_ROOT, OUT_DIR

init_paths()


# -------------------------------------------------------------------------
# Exact k=10 catalog feasibility over Venn regions
# -------------------------------------------------------------------------
def exact_marginal_feasible_k(masks, target, k=10, tol=0.0):
    """Given list of m binary 1D arrays (each len N+1, index 0 unused) and target in [0,1],
    checks whether there exist k DISTINCT catalog items (in 1..N) such that for every
    attribute j in 0..m-1, at least ceil((target - tol) * k) items match attribute j.
    Since m <= 3, there are at most 8 Venn regions; exact integer feasibility via
    small recursive search / enumeration is instantaneous and 100% exact.
    """
    m = len(masks)
    # Count items in each of the 2^m Venn regions (excluding item 0)
    code = np.zeros(len(masks[0]) - 1, dtype=np.int32)
    for j, mask in enumerate(masks):
        code |= (mask[1:].astype(np.int32) << j)
    counts = np.bincount(code, minlength=(1 << m))

    # Minimum integer slots required per attribute to satisfy sat >= target - tol
    # Note: for k=10, sat is in {0.0, 0.1, ..., 1.0}.
    # Strict: need slots/k >= target - tol - 1e-12
    req = int(np.ceil((target - tol) * k - 1e-12))
    req = max(0, min(k, req))

    # Also compute exact max achievable worst-attribute marginal satisfaction (in slots out of k)
    # Using exact search over region allocations summing to k
    regions = list(range(1 << m))
    # Sort regions with more bits set first for fast pruning
    regions.sort(key=lambda r: bin(r).count("1"), reverse=True)
    caps = [int(min(k, counts[r])) for r in regions]
    bit_masks = [[(r >> j) & 1 for j in range(m)] for r in regions]

    # Exact DP over (region_idx, total_used) -> set of achievable (c_0, ..., c_{m-1}) tuples
    # Since k=10 and m<=3, state space <= 11^4 = 14,641 (tiny, takes <1ms)
    states = {(0,) * (m + 1)}  # (used, c0, ..., c_{m-1})
    for cap, bits in zip(caps, bit_masks):
        if cap == 0:
            continue
        new_states = set(states)
        for st in states:
            used = st[0]
            max_add = min(cap, k - used)
            if max_add <= 0:
                continue
            for add in range(1, max_add + 1):
                nxt = (used + add,) + tuple(st[j + 1] + add * bits[j] for j in range(m))
                new_states.add(nxt)
        states = new_states

    # Filter to exact k items selected
    k_states = [st[1:] for st in states if st[0] == k]
    if not k_states:
        max_worst_slots = 0
    else:
        max_worst_slots = max(min(c) for c in k_states)

    joint_count = int(counts[(1 << m) - 1])
    per_attr_counts = [int(mask[1:].sum()) for mask in masks]
    joint_req = int(np.ceil(target * k - 1e-12))

    return {
        "per_attr_counts": per_attr_counts,
        "joint_intersection_count": joint_count,
        "venn_counts": {format(r, f"0{m}b"): int(counts[r]) for r in range(1 << m)},
        "max_achievable_worst_marginal_pct": float(100.0 * max_worst_slots / k),
        "marginal_feasible_exact": bool(max_worst_slots >= req),
        "joint_feasible_exact": bool(joint_count >= joint_req),
        "joint_feasible_full_k10": bool(joint_count >= k),
    }


def prf_metrics(pred_infeasible, true_infeasible):
    """pred_infeasible, true_infeasible: 1D boolean lists (True = infeasible)."""
    pred = np.asarray(pred_infeasible, dtype=bool)
    true = np.asarray(true_infeasible, dtype=bool)
    tp = int(np.sum(pred & true))
    fp = int(np.sum(pred & ~true))
    tn = int(np.sum(~pred & ~true))
    fn = int(np.sum(~pred & true))
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else None
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else None
    fdr = float(fp / (tp + fp)) if (tp + fp) > 0 else None  # fraction of flagged-infeasible that are false alarms!
    return {
        "n_cells": int(len(pred)),
        "n_true_infeasible": int(true.sum()),
        "n_pred_infeasible": int(pred.sum()),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "precision": prec,
        "recall": rec,
        "false_positive_rate": fpr,
        "false_discovery_rate_among_flagged": fdr,
    }


def build_m4a_masks():
    import torch
    sys.path.insert(0, os.path.join(REPO_ROOT, "control_t1", "stage1_baselines"))
    sys.path.insert(0, os.path.join(REPO_ROOT, "thesis_phase1", "w1_baselines"))
    import common as C1
    lookups, panel, name2idx = C1.load_attribute_data("cpu")
    mv, pools = C1.build_match_vectors(lookups, panel, name2idx, "cpu")
    masks = {k: (v.numpy() > 0) for k, v in mv.items()}
    return masks, C1.COMPOSED_REQUESTS


def build_amazon_masks():
    sys.path.insert(0, os.path.join(REPO_ROOT, "control_t2", "s2_amazon"))
    import common_amz as A
    import gate_s2c_composition as S2C
    lookups, _ = A.load_lookups()
    mv, pools = A.build_match_vectors(lookups, "cpu")
    masks = {k: (v.numpy() > 0) for k, v in mv.items()}
    return masks, S2C.COMPOSED


def build_steam_masks():
    sys.path.insert(0, os.path.join(REPO_ROOT, "control_t3", "stage2_steam"))
    import common_steam as CS
    import gate_sd2c_composition as SD2C
    lookups, lmeta = CS.load_lookups()
    mv, pools = CS.build_match_vectors(lookups, lmeta, "cpu")
    masks = {k: (v.numpy() > 0) for k, v in mv.items()}
    return masks, SD2C.COMPOSED


def run_item5():
    print("=== ITEM 5: EXACT CATALOG FEASIBILITY + PRECISION / RECALL / FPR ===")
    out = {}

    # 1. Music4All-Onion
    m4a_masks, m4a_reqs = build_m4a_masks()
    t2 = json.load(open(os.path.join(REPO_ROOT, "control_t1/outputs/t2_composer_frontier_results.json")))
    t2_sweep = json.load(open(os.path.join(PROJECT_ROOT, "control_t4/outputs/stageC_m4a_t2_sweep.json")))
    targets_m4a = t2["target_grid"]
    by_id_m4a = {r["id"]: r for r in t2["per_request"]}

    m4a_cells = []
    for req in m4a_reqs:
        rid = req["id"]
        attrs = req["attrs"]
        rmasks = [m4a_masks[a] for a in attrs]
        feas_rec = by_id_m4a[rid]["c2prime_feasible_per_target"]
        for ti, tau in enumerate(targets_m4a):
            finfo = exact_marginal_feasible_k(rmasks, tau, k=10, tol=0.02)
            finfo_strict = exact_marginal_feasible_k(rmasks, tau, k=10, tol=0.0)
            m4a_cells.append({
                "id": rid, "hypothesis": req["hypothesis"], "target": tau,
                "composer_converged_recorded_K": bool(feas_rec[ti]),
                "composer_flagged_infeasible_recorded_K": not bool(feas_rec[ti]),
                "joint_intersection_count": finfo["joint_intersection_count"],
                "per_attr_counts": finfo["per_attr_counts"],
                "max_achievable_worst_marginal_pct": finfo["max_achievable_worst_marginal_pct"],
                "true_infeasible_marginal_tol002": not finfo["marginal_feasible_exact"],
                "true_infeasible_marginal_strict": not finfo_strict["marginal_feasible_exact"],
                "true_infeasible_joint": not finfo["joint_feasible_exact"],
            })

    # Extract gain-sweep convergence numbers from stageC
    m4a_conv_recorded = t2_sweep["configs"]["recorded"]["convergence_frac"]
    m4a_conv_half = t2_sweep["configs"]["gain_x0.5"]["convergence_frac"]
    m4a_lb_fp_among_flagged = (m4a_conv_half - m4a_conv_recorded) / (1.0 - m4a_conv_recorded)

    out["m4a"] = {
        "n_requests": len(m4a_reqs),
        "target_grid": targets_m4a,
        "convergence_recorded_K0.5": m4a_conv_recorded,
        "convergence_half_K0.25": m4a_conv_half,
        "gain_sweep_lower_bound_false_alarm_share": m4a_lb_fp_among_flagged,
        "eval_vs_marginal_tol002": prf_metrics(
            [c["composer_flagged_infeasible_recorded_K"] for c in m4a_cells],
            [c["true_infeasible_marginal_tol002"] for c in m4a_cells],
        ),
        "eval_vs_marginal_strict": prf_metrics(
            [c["composer_flagged_infeasible_recorded_K"] for c in m4a_cells],
            [c["true_infeasible_marginal_strict"] for c in m4a_cells],
        ),
        "eval_vs_joint": prf_metrics(
            [c["composer_flagged_infeasible_recorded_K"] for c in m4a_cells],
            [c["true_infeasible_joint"] for c in m4a_cells],
        ),
        "request_intersection_summary": [
            {
                "id": r["id"], "hypothesis": r["hypothesis"],
                "attrs": r["attrs"],
                "per_attr_counts": exact_marginal_feasible_k([m4a_masks[a] for a in r["attrs"]], 0.9, k=10)["per_attr_counts"],
                "joint_intersection_count": exact_marginal_feasible_k([m4a_masks[a] for a in r["attrs"]], 0.9, k=10)["joint_intersection_count"],
                "max_worst_marginal_pct": exact_marginal_feasible_k([m4a_masks[a] for a in r["attrs"]], 0.9, k=10)["max_achievable_worst_marginal_pct"],
                "composer_converged_count_of_8": int(sum(by_id_m4a[r["id"]]["c2prime_feasible_per_target"])),
            }
            for r in m4a_reqs
        ],
    }

    # 2. Amazon Beauty
    amz_masks, amz_reqs = build_amazon_masks()
    s2c = json.load(open(os.path.join(REPO_ROOT, "control_t2/outputs/s2c_composition_results.json")))
    s2c_sweep = json.load(open(os.path.join(PROJECT_ROOT, "control_t4/outputs/stageC_amazon_s2c_sweep.json")))
    targets_amz = s2c["target_grid"]
    by_id_amz = {r["id"]: r for r in s2c["per_request"]}

    amz_cells = []
    for req in amz_reqs:
        rid = req["id"]
        attrs = req["attrs"]
        rmasks = [amz_masks[a] for a in attrs]
        feas_rec = by_id_amz[rid]["feasible_per_target"]
        for ti, tau in enumerate(targets_amz):
            finfo = exact_marginal_feasible_k(rmasks, tau, k=10, tol=0.02)
            finfo_strict = exact_marginal_feasible_k(rmasks, tau, k=10, tol=0.0)
            amz_cells.append({
                "id": rid, "hypothesis": req["hypothesis"], "target": tau,
                "composer_converged_recorded_K": bool(feas_rec[ti]),
                "composer_flagged_infeasible_recorded_K": not bool(feas_rec[ti]),
                "joint_intersection_count": finfo["joint_intersection_count"],
                "per_attr_counts": finfo["per_attr_counts"],
                "max_achievable_worst_marginal_pct": finfo["max_achievable_worst_marginal_pct"],
                "true_infeasible_marginal_tol002": not finfo["marginal_feasible_exact"],
                "true_infeasible_marginal_strict": not finfo_strict["marginal_feasible_exact"],
                "true_infeasible_joint": not finfo["joint_feasible_exact"],
            })

    amz_conv_recorded = s2c_sweep["configs"]["recorded"]["convergence_frac"]
    amz_conv_half = s2c_sweep["configs"]["gain_x0.5"]["convergence_frac"]
    amz_lb_fp_among_flagged = (amz_conv_half - amz_conv_recorded) / (1.0 - amz_conv_recorded)

    out["amazon"] = {
        "n_requests": len(amz_reqs),
        "target_grid": targets_amz,
        "convergence_recorded_K0.1": amz_conv_recorded,
        "convergence_half_K0.05": amz_conv_half,
        "gain_sweep_lower_bound_false_alarm_share": amz_lb_fp_among_flagged,
        "eval_vs_marginal_tol002": prf_metrics(
            [c["composer_flagged_infeasible_recorded_K"] for c in amz_cells],
            [c["true_infeasible_marginal_tol002"] for c in amz_cells],
        ),
        "eval_vs_marginal_strict": prf_metrics(
            [c["composer_flagged_infeasible_recorded_K"] for c in amz_cells],
            [c["true_infeasible_marginal_strict"] for c in amz_cells],
        ),
        "eval_vs_joint": prf_metrics(
            [c["composer_flagged_infeasible_recorded_K"] for c in amz_cells],
            [c["true_infeasible_joint"] for c in amz_cells],
        ),
        "request_intersection_summary": [
            {
                "id": r["id"], "hypothesis": r["hypothesis"],
                "attrs": r["attrs"],
                "per_attr_counts": exact_marginal_feasible_k([amz_masks[a] for a in r["attrs"]], 0.9, k=10)["per_attr_counts"],
                "joint_intersection_count": exact_marginal_feasible_k([amz_masks[a] for a in r["attrs"]], 0.9, k=10)["joint_intersection_count"],
                "max_worst_marginal_pct": exact_marginal_feasible_k([amz_masks[a] for a in r["attrs"]], 0.9, k=10)["max_achievable_worst_marginal_pct"],
                "composer_converged_count_of_8": int(sum(by_id_amz[r["id"]]["feasible_per_target"])),
            }
            for r in amz_reqs
        ],
    }

    # 3. Steam
    stm_masks, stm_reqs = build_steam_masks()
    sd2c = json.load(open(os.path.join(REPO_ROOT, "control_t3/outputs/sd2c_composition_results.json")))
    targets_stm = sd2c["target_grid"]
    by_id_stm = {r["id"]: r for r in sd2c["per_request"]}

    stm_cells = []
    for req in stm_reqs:
        rid = req["id"]
        attrs = req["attrs"]
        rmasks = [stm_masks[a] for a in attrs]
        feas_rec = by_id_stm[rid]["feasible_per_target"]
        for ti, tau in enumerate(targets_stm):
            finfo = exact_marginal_feasible_k(rmasks, tau, k=10, tol=0.02)
            finfo_strict = exact_marginal_feasible_k(rmasks, tau, k=10, tol=0.0)
            stm_cells.append({
                "id": rid, "hypothesis": req["hypothesis"], "target": tau,
                "composer_converged_recorded_K": bool(feas_rec[ti]),
                "composer_flagged_infeasible_recorded_K": not bool(feas_rec[ti]),
                "joint_intersection_count": finfo["joint_intersection_count"],
                "per_attr_counts": finfo["per_attr_counts"],
                "max_achievable_worst_marginal_pct": finfo["max_achievable_worst_marginal_pct"],
                "true_infeasible_marginal_tol002": not finfo["marginal_feasible_exact"],
                "true_infeasible_marginal_strict": not finfo_strict["marginal_feasible_exact"],
                "true_infeasible_joint": not finfo["joint_feasible_exact"],
            })

    out["steam"] = {
        "n_requests": len(stm_reqs),
        "target_grid": targets_stm,
        "eval_vs_marginal_tol002": prf_metrics(
            [c["composer_flagged_infeasible_recorded_K"] for c in stm_cells],
            [c["true_infeasible_marginal_tol002"] for c in stm_cells],
        ),
        "eval_vs_marginal_strict": prf_metrics(
            [c["composer_flagged_infeasible_recorded_K"] for c in stm_cells],
            [c["true_infeasible_marginal_strict"] for c in stm_cells],
        ),
        "eval_vs_joint": prf_metrics(
            [c["composer_flagged_infeasible_recorded_K"] for c in stm_cells],
            [c["true_infeasible_joint"] for c in stm_cells],
        ),
        "request_intersection_summary": [
            {
                "id": r["id"], "hypothesis": r["hypothesis"],
                "attrs": r["attrs"],
                "per_attr_counts": exact_marginal_feasible_k([stm_masks[a] for a in r["attrs"]], 0.9, k=10)["per_attr_counts"],
                "joint_intersection_count": exact_marginal_feasible_k([stm_masks[a] for a in r["attrs"]], 0.9, k=10)["joint_intersection_count"],
                "max_worst_marginal_pct": exact_marginal_feasible_k([stm_masks[a] for a in r["attrs"]], 0.9, k=10)["max_achievable_worst_marginal_pct"],
                "composer_converged_count_of_8": int(sum(by_id_stm[r["id"]]["feasible_per_target"])),
            }
            for r in stm_reqs
        ],
    }

    p = os.path.join(OUT_DIR, "item5_feasibility_analysis.json")
    json.dump(out, open(p, "w"), indent=2, default=json_default)
    print(f"Saved {p}")
    for ds in ["m4a", "amazon", "steam"]:
        print(f"  [{ds}] vs marginal(tol=0.02): {out[ds]['eval_vs_marginal_tol002']}")
        print(f"  [{ds}] vs joint:              {out[ds]['eval_vs_joint']}")
    return out


def run_item6():
    print("\n=== ITEM 6: REPRODUCIBILITY METADATA EXTRACTION ===")
    meta_files = {
        "m4a_plain_sasrec_seed1997": "outputs/w1a_plain_sasrec_train_meta.json",
        "m4a_plain_sasrec_seed13": "control_t2/outputs/w1a_seed13_train_meta.json",
        "m4a_plain_sasrec_seed42": "control_t2/outputs/w1a_seed42_train_meta.json",
        "m4a_control_sasrec_seed1997": "outputs/pilotA_train_meta.json",
        "m4a_bert4rec_seed1997": "control_t2/outputs/bert4rec_train_meta.json",
        "amazon_sasrec_ref": "outputs/amazon_beauty_sasrec_reference_meta.json",
        "amazon_sasrec_gbce": "outputs/amazon_beauty_gbce_sasrec_meta.json",
        "amazon_sasrec_logq": "outputs/amazon_beauty_logq_sasrec_meta.json",
        "amazon_sasrec_4xbudget": "scale_kt2/outputs/amazon_beauty_4xbudget_train_meta.json",
        "steam_sasrec_seed1997": "control_t3/outputs/steam_sasrec_train_meta.json",
    }
    models = {}
    for k, rel in meta_files.items():
        fp = os.path.join(REPO_ROOT, rel)
        models[k] = json.load(open(fp, encoding="utf-8"))

    # Also grab script constants from training scripts where meta omits batch/epochs/patience/optimizer
    script_specs = {
        "m4a_plain_sasrec": {"optimizer": "Adam", "batch_size": 512, "max_epochs": 40, "patience": 10, "loss": "Full-catalog CrossEntropy (tied output)"},
        "m4a_control_sasrec": {"optimizer": "Adam", "batch_size": 512, "max_epochs": 40, "patience": 10, "loss": "Full-catalog CrossEntropy (tied output), cond_dropout_p=0.5, additive genre_emb on final state"},
        "m4a_bert4rec": {"optimizer": "Adam", "batch_size": 1024, "max_epochs": 40, "patience": 10, "mask_prob": 0.3, "loss": "Masked LM CrossEntropy"},
        "steam_sasrec": {"optimizer": "Adam", "batch_size": 512, "max_epochs": 40, "patience": 10, "blocks": 2, "heads": 2, "dropout": 0.2},
        "amazon_item_knn": {"similarity": "Cosine co-occurrence over val histories (binary user-item matrix)", "seen_item_masking": True},
    }

    # Grab exact composed requests from the three datasets
    _, m4a_reqs = build_m4a_masks()
    _, amz_reqs = build_amazon_masks()
    _, stm_reqs = build_steam_masks()

    out = {
        "models_meta": models,
        "script_specs": script_specs,
        "composed_requests": {
            "m4a": m4a_reqs,
            "amazon": amz_reqs,
            "steam": stm_reqs,
        },
    }
    p = os.path.join(OUT_DIR, "item6_reproducibility_tables.json")
    json.dump(out, open(p, "w"), indent=2, default=json_default)
    print(f"Saved {p}")
    return out


if __name__ == "__main__":
    run_item5()
    run_item6()
