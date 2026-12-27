"""Summarize Phase 3 matched-satisfaction composer results across available datasets."""
import os, json
from local_bootstrap import OUT_DIR

for ds in ["m4a", "amazon", "steam"]:
    p = os.path.join(OUT_DIR, f"phase3_{ds}.json")
    if not os.path.exists(p):
        print(f"=== {ds.upper()}: NOT READY YET ===")
        continue
    d = json.load(open(p))
    print(f"\n================ {ds.upper()} ================")
    print("convergence_by_gain:", d["convergence_by_gain"])
    print("offline_composer_search_sec_by_gain:", {k: round(v, 1) for k, v in d["offline_composer_search_sec_by_gain"].items()})
    for gl, axes in d["results"].items():
        for ax, protos in axes.items():
            print(f"\n  [{gl} | {ax}]")
            for pn, mps in protos.items():
                print(f"    {pn}:")
                for mp in ["0.5", "0.65", "0.8"]:
                    r = mps[mp]
                    if r.get("n_requests", 0) == 0:
                        print(f"      {mp}: n=0")
                    else:
                        lo, hi = r["user_level_ci95_pp"]
                        print(
                            f"      {mp} (n={r['n_requests']:2d}, ahead={r['n_requests_composer_ahead']:2d}): "
                            f"diff={r['mean_diff_pp']:+.3f}pp [{lo:+.3f}, {hi:+.3f}] p_holm={r.get('user_level_p_holm', 1.0):.4g} | "
                            f"sat C={r['mean_comp_sat_pct']:5.2f}% B={r['mean_blam_sat_pct']:5.2f}% "
                            f"signed={r['mean_signed_sat_mismatch_pp']:+.2f}pp |mism|={r['mean_abs_sat_mismatch_pp']:.2f}pp | "
                            f"HR10 C={r['mean_comp_hr10_pct']:.2f}% B={r['mean_blam_hr10_pct']:.2f}%"
                        )
