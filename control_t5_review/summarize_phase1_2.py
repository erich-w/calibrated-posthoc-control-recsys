"""Zero-GPU inspection of Phase 1 & Phase 2 outputs for report verification."""
import os, json
from local_bootstrap import OUT_DIR

for ds in ["m4a", "amazon", "steam"]:
    d = json.load(open(os.path.join(OUT_DIR, f"phase2_{ds}.json")))
    print(f"\n================ {ds.upper()} ================")
    print("Fidelity:", d["fidelity"])
    print(f"Unsteered HR@10: {d['unsteered_hr10_pct']:.3f}%")
    print("Offline timing:", {k: round(v, 3) if isinstance(v, float) else v for k, v in d["offline_timing"].items()})
    print("Online timing:", {k: {kk: round(vv, 3) for kk, vv in v.items()} if isinstance(v, dict) else v for k, v in d["online_timing"].items()})
    print("-- Positive Overall --")
    for m, v in d["pos_summaries"].items():
        ov = v["overall"]
        print(f"  {m:18s}: sat={ov['pop_achieved_pct']:5.2f}% popCE={ov['pop_ce_pp']:5.2f}pp | "
              f"uMAE={ov['per_user_mae_pp']:5.2f}pp Q25/50/75/90={ov['per_user_q25_pp']:.1f}/{ov['per_user_median_pp']:.1f}/{ov['per_user_q75_pp']:.1f}/{ov['per_user_q90_pp']:.1f} "
              f"<=10pp={ov['per_user_within_10pp_pct']:5.1f}% | HR10={ov['hr10_overall_pct']:5.2f}% "
              f"(on_w={ov['hr10_target_matches_weighted_pct']:5.2f}%, off_w={ov['hr10_target_misses_weighted_pct']:5.2f}%)")
    print("-- Avoidance Overall --")
    for m, v in d["avoid_summaries"].items():
        ov = v["overall"]
        print(f"  {m:18s}: sat={ov['pop_achieved_pct']:5.2f}% popCE={ov['pop_ce_pp']:5.2f}pp | "
              f"uMAE={ov['per_user_mae_pp']:5.2f}pp med={ov['per_user_median_pp']:.1f} <=10pp={ov['per_user_within_10pp_pct']:5.1f}% | "
              f"HR10={ov['hr10_overall_pct']:5.2f}% (on_w={ov['hr10_target_matches_weighted_pct']:5.2f}%, off_w={ov['hr10_target_misses_weighted_pct']:5.2f}%)")
    print("-- Paired CIs: calibrator_pos_minus_quota (ALL vs REACHABLE) --")
    for t, r in d["paired_comparisons_pos"]["calibrator_pos_minus_quota"].items():
        rs = r["reachable_subset"]
        rstr = f"n={rs['n_values']} diff={rs['mean_hr10_diff_pp']:+.3f}pp [{rs['ci95_pp'][0]:+.3f},{rs['ci95_pp'][1]:+.3f}] sat_d={rs['mean_sat_diff_pp']:+.2f}pp" if rs else "None"
        print(f"  t={t}: ALL diff={r['mean_hr10_diff_pp']:+.3f}pp [{r['ci95_pp'][0]:+.3f},{r['ci95_pp'][1]:+.3f}] sat_d={r['mean_sat_diff_pp']:+.2f}pp | REACH: {rstr}")
    print("-- Paired CIs: calibrator_bidir_minus_quota (ALL) --")
    for t, r in d["paired_comparisons_pos"]["calibrator_bidir_minus_quota"].items():
        print(f"  t={t}: ALL diff={r['mean_hr10_diff_pp']:+.3f}pp [{r['ci95_pp'][0]:+.3f},{r['ci95_pp'][1]:+.3f}] sat_d={r['mean_sat_diff_pp']:+.2f}pp")
