"""CONTROL-T2 Phase 2 thesis figures (handoff §6 final consolidation).

Regenerates the five proposal-meeting figures from the committed gate result JSONs
under control_t2/outputs/, writing outputs/fig_*.{pdf,png} (repo figure convention,
matching probes/*/make_fig_*.py). One function per figure; all sourced from
already-reported numbers (no re-computation, freeze-safe):

  fig_amazon_calibration  <- gate_s2a_results.json + s2a_calibrator_results.json  (S2a PASS)
  fig_amazon_frontier     <- gate_s2c_results.json                                (S2c PASS)
  fig_seed_robustness     <- gate_s3_results.json                                 (S3  PASS)
  fig_personalized_boost  <- gate_s4_results.json                                 (S4  FAIL)
  fig_backbone_agnostic   <- gate_s5_results.json                                 (S5  PASS)

Run:  python control_t2/figures/make_thesis_figures.py
"""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
T2_OUT = os.path.join(REPO, "control_t2", "outputs")
FIG_OUT = os.path.join(REPO, "outputs")

# House palette (matches existing thesis figures): method = blue, baseline B-lambda = red.
C_METHOD = "#1f77b4"   # calibrator / composer C2'
C_BASE = "#d62728"     # B-lambda naive baseline
C_ZERO = "#7f7f7f"     # zero-refit / neutral
C_BAR = "#2ca02c"      # positive retention gain
C_FAIL = "#d62728"


def _load(name):
    with open(os.path.join(T2_OUT, name)) as f:
        return json.load(f)


def _save(fig, base):
    path = os.path.join(FIG_OUT, base)
    fig.savefig(path + ".png", dpi=150, bbox_inches="tight")
    fig.savefig(path + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {base}.{{png,pdf}}")


def fig_amazon_calibration():
    """S2a: mean ABSOLUTE calibration error per target, calibrator vs B-lambda (Amazon item-kNN).

    Absolute (not signed) error per request -- signed achieved satisfaction cancels B-lambda's
    over/undershoots across requests and would understate its 11.58pp mean error.
    """
    gate = _load("gate_s2a_results.json")
    detail = _load("s2a_calibrator_results.json")
    targets = detail["targets"]                       # [0.2, 0.4, 0.6, 0.8]
    tkeys = [str(t) for t in targets]
    cal_tbl, blam_tbl = detail["calibrator_test_table"], detail["blambda_test_table"]

    cal = np.array([[cal_tbl[r]["abs_error_pp_per_target"][k] for r in cal_tbl] for k in tkeys])
    blam = np.array([[blam_tbl[r][k]["abs_error_pp"] for r in blam_tbl] for k in tkeys])
    cal_mean, blam_mean = cal.mean(axis=1), blam.mean(axis=1)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    x = np.arange(len(targets)); w = 0.38
    ax.bar(x - w/2, cal_mean, w, color=C_METHOD, edgecolor="black", lw=0.6,
           label=f"calibrator (overall {gate['calibrator_overall_mean_error_pp']:.2f}pp)")
    ax.bar(x + w/2, blam_mean, w, color=C_BASE, edgecolor="black", lw=0.6,
           label=f"B-$\\lambda$ naive (overall {gate['blambda_overall_mean_error_pp']:.2f}pp)")
    ax.axhline(5.0, color="0.4", ls="--", lw=1.2, label="5pp calibration bar")
    for i in range(len(targets)):
        ax.annotate(f"{cal_mean[i]:.1f}", (x[i]-w/2, cal_mean[i]), textcoords="offset points",
                    xytext=(0, 3), ha="center", fontsize=8)
        ax.annotate(f"{blam_mean[i]:.1f}", (x[i]+w/2, blam_mean[i]), textcoords="offset points",
                    xytext=(0, 3), ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{int(t*100)}%" for t in targets])
    ax.set_xlabel("requested worst-attribute satisfaction")
    ax.set_ylabel("mean absolute calibration error (pp)")
    ax.set_title("Fig. S2a — calibration transfers to Amazon Beauty (item-kNN backbone)\n"
                 f"Gate S2a: {gate['verdict']} — {gate['relative_improvement']*100:.0f}% relative "
                 f"error reduction over B-$\\lambda$", fontsize=10)
    ax.set_ylim(0, blam_mean.max() * 1.15)
    ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=9, loc="upper right")
    _save(fig, "fig_amazon_calibration")


def fig_amazon_frontier():
    """S2c: C2' retention gain over B-lambda at matched worst-attr satisfaction, with 95% CIs.

    Verdict-neutral: bars are green only where the CI excludes zero on the positive side, gray
    otherwise; handles negative means (audit fix 2026-07-19 — the revised gate can go either way).
    """
    gate = _load("gate_s2c_results.json")
    mp = gate["matched_worst_pp"]
    pts = ["50", "65", "80"]
    means = [mp[p]["mean_diff_pp"] for p in pts]
    lo = [mp[p]["mean_diff_pp"] - mp[p]["ci95_pp"][0] for p in pts]
    hi = [mp[p]["ci95_pp"][1] - mp[p]["mean_diff_pp"] for p in pts]
    colors = [C_BAR if mp[p]["ci95_pp"][0] > 0 else C_ZERO for p in pts]

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    xpos = np.arange(len(pts))
    ax.bar(xpos, means, width=0.55, color=colors, yerr=[lo, hi], capsize=6,
           edgecolor="black", lw=0.6, label="C2$'$ $-$ B-$\\lambda$ HR@10 retention")
    ax.axhline(0, color="black", lw=1)
    for i, m in enumerate(means):
        ytop = m + hi[i] if m >= 0 else m - lo[i]
        ax.annotate(f"{m:+.2f}pp", (xpos[i], ytop), textcoords="offset points",
                    xytext=(0, 5 if m >= 0 else -12), ha="center", fontsize=9)
    ax.set_xticks(xpos); ax.set_xticklabels([f"{p}%" for p in pts])
    ax.set_xlabel("matched worst-attribute satisfaction")
    ax.set_ylabel("HR@10 retention gain vs B-$\\lambda$ (pp, 95% CI)")
    mmp = gate.get("matched_mismatch_pp", {})
    mm_note = (f"; matched-pt |mismatch| mean {np.mean([v['mean_abs_pp'] for v in mmp.values()]):.1f}pp"
               if mmp else "")
    ax.set_title("Fig. S2c — composition frontier on Amazon (item-kNN backbone)\n"
                 f"Gate S2c: {gate['verdict']} — C2$'$ dominant {gate['n_matched_points_dominant']}/3 "
                 f"matched points{mm_note}", fontsize=10)
    ymax = float((np.array(means) + np.array(hi)).max())
    ymin = float((np.array(means) - np.array(lo)).min())
    ax.set_ylim(min(0, ymin) * 1.25 - 0.02, max(0.02, ymax * 1.15))
    ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=9, loc="upper right")
    _save(fig, "fig_amazon_frontier")


def fig_seed_robustness():
    """S3: calibrator vs B-lambda error across 3 M4A seeds; composer dominant 3/3 each."""
    gate = _load("gate_s3_results.json")
    seeds = [str(s) for s in gate["backbones_seeds"]]
    per = gate["per_seed"]
    calib = [per[s]["calib_pp"] for s in seeds]
    blam = [per[s]["blam_pp"] for s in seeds]

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    x = np.arange(len(seeds)); w = 0.38
    ax.bar(x - w/2, calib, w, color=C_METHOD, edgecolor="black", lw=0.6, label="calibrator")
    ax.bar(x + w/2, blam, w, color=C_BASE, edgecolor="black", lw=0.6, label="B-$\\lambda$ naive")
    ax.axhline(5.0, color="0.4", ls="--", lw=1.2, label="5pp calibration bar")
    for i, s in enumerate(seeds):
        ax.annotate(f"{calib[i]:.2f}", (x[i]-w/2, calib[i]), textcoords="offset points",
                    xytext=(0, 4), ha="center", fontsize=8)
        ax.annotate("composer\n3/3 dom.", (x[i]+w/2, blam[i]), textcoords="offset points",
                    xytext=(0, 4), ha="center", fontsize=7, color="0.3")
    ax.set_xticks(x); ax.set_xticklabels([f"seed {s}" for s in seeds])
    ax.set_ylabel("overall calibration error (pp)")
    ax.set_title("Fig. S3 — control layer is seed-stable (3 fresh M4A backbones)\n"
                 f"Gate S3: {gate['verdict']} — calibrator {gate['n_calibrator_pass']}/3, "
                 f"composer T2 {gate['n_composer_T2_pass']}/3", fontsize=10)
    ax.set_ylim(0, max(blam) * 1.25)
    ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=9, loc="upper center")
    _save(fig, "fig_seed_robustness")


def fig_personalized_boost():
    """S4 FAIL: coverage gap blows the +-5pp bar; concentration was never the problem (mechanism)."""
    gate = _load("gate_s4_results.json")
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10, 5))

    # Left: coverage gap vs the +-5pp pass band -> FAIL
    gap = gate["mean_coverage_gap_pp"]
    axL.axhspan(0, 5, color=C_BAR, alpha=0.15, label="pass band ($\\leq$5pp)")
    axL.bar([0], [gap], width=0.5, color=C_FAIL, edgecolor="black", lw=0.6,
            label=f"personalized boost ({gap:.2f}pp)")
    axL.axhline(16.27, color="0.4", ls="--", lw=1.2, label="Phase-1 MMR (16.27pp)")
    axL.annotate(f"{gap:.2f}pp", (0, gap), textcoords="offset points", xytext=(0, 6),
                 ha="center", fontsize=10, weight="bold")
    axL.set_xticks([]); axL.set_ylabel("coverage gap at matched 60% satisfaction (pp)")
    axL.set_title("(a) coverage still collapses", fontsize=10)
    axL.set_ylim(0, 20); axL.grid(alpha=0.3, axis="y"); axL.legend(fontsize=8, loc="upper right")

    # Right: top-item concentration -> personalization did NOT homogenize (unlike Phase-1's 64%)
    labels = ["personalized\n(S4)", "B-$\\lambda$", "Phase-1\nbaseline"]
    vals = [gate["concentration_personalized_mean_pct"], gate["concentration_blambda_mean_pct"],
            gate["phase1_concentration_baseline_pct"]]
    axR.bar(range(3), vals, color=[C_METHOD, C_ZERO, C_FAIL], edgecolor="black", lw=0.6)
    for i, v in enumerate(vals):
        axR.annotate(f"{v:.1f}%", (i, v), textcoords="offset points", xytext=(0, 4),
                     ha="center", fontsize=9)
    axR.set_xticks(range(3)); axR.set_xticklabels(labels, fontsize=8)
    axR.set_ylabel("mean top-item concentration (%)")
    axR.set_title("(b) concentration was fine — the signal is collinear", fontsize=10)
    axR.set_ylim(0, 70); axR.grid(alpha=0.3, axis="y")

    fig.suptitle("Fig. S4 — personalized boost cannot rescue diversity  "
                 f"(Gate S4: {gate['verdict']}, diversity closed)", fontsize=11, y=1.02)
    fig.tight_layout()
    _save(fig, "fig_personalized_boost")


def fig_backbone_agnostic():
    """S5 PASS: calibrator (zero-refit + refit vs B-lambda) and composer matched-point gains on BERT4Rec."""
    gate = _load("gate_s5_results.json")
    cal = gate["refit_calibrator"]
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(10, 5))

    # Left: calibration error -- zero-refit (descriptive), refit (gate), B-lambda; 5pp bar
    labels = ["zero-refit\n(descriptive)", "refit-only\n(gate)", "B-$\\lambda$\nnaive"]
    vals = [gate["zero_refit_calibrator_overall_error_pp"], cal["calib_overall_pp"], cal["blam_overall_pp"]]
    colors = [C_ZERO, C_METHOD, C_BASE]
    axL.bar(range(3), vals, color=colors, edgecolor="black", lw=0.6)
    axL.axhline(5.0, color="0.4", ls="--", lw=1.2, label="5pp calibration bar")
    for i, v in enumerate(vals):
        axL.annotate(f"{v:.2f}pp", (i, v), textcoords="offset points", xytext=(0, 4),
                     ha="center", fontsize=9)
    axL.set_xticks(range(3)); axL.set_xticklabels(labels, fontsize=8)
    axL.set_ylabel("overall calibration error (pp)")
    axL.set_title(f"(a) calibrator PASS ({cal['rel_improve']*100:.0f}% rel. over B-$\\lambda$)", fontsize=10)
    axL.set_ylim(0, cal["blam_overall_pp"] * 1.25)
    axL.grid(alpha=0.3, axis="y"); axL.legend(fontsize=8, loc="upper left")

    # Right: composer matched-point retention gain with CIs, zero line, 2/3 dominant
    comp = gate["refit_composer_T2"]["matched"]
    pts = ["0.5", "0.65", "0.8"]
    means = [comp[p]["mean_pp"] for p in pts]
    lo = [comp[p]["mean_pp"] - comp[p]["ci95_pp"][0] for p in pts]
    hi = [comp[p]["ci95_pp"][1] - comp[p]["mean_pp"] for p in pts]
    bar_colors = [C_BAR if m > 0 and comp[p]["ci95_pp"][0] > 0 else C_ZERO
                  for m, p in zip(means, pts)]
    x = np.arange(len(pts))
    axR.bar(x, means, width=0.55, color=bar_colors, yerr=[lo, hi], capsize=6,
            edgecolor="black", lw=0.6)
    axR.axhline(0, color="black", lw=1)
    for i, m in enumerate(means):
        ytop = m + hi[i] if m >= 0 else m - lo[i]
        axR.annotate(f"{m:+.2f}", (x[i], ytop), textcoords="offset points",
                     xytext=(0, 5 if m >= 0 else -12), ha="center", fontsize=9)
    axR.set_xticks(x); axR.set_xticklabels(["50%", "65%", "80%"])
    axR.set_xlabel("matched worst-attribute satisfaction")
    axR.set_ylabel("HR@10 retention gain vs B-$\\lambda$ (pp, 95% CI)")
    axR.set_title(f"(b) composer PASS ({gate['refit_composer_T2']['n_dominant']}/3 dominant)", fontsize=10)
    axR.grid(alpha=0.3, axis="y")

    fig.suptitle("Fig. S5 — control layer is backbone-agnostic (refit-only) on BERT4Rec  "
                 f"(Gate S5: {gate['verdict']})", fontsize=11, y=1.02)
    fig.tight_layout()
    _save(fig, "fig_backbone_agnostic")


def main():
    print("[figures] regenerating CONTROL-T2 thesis figures ->", FIG_OUT)
    fig_amazon_calibration()
    fig_amazon_frontier()
    fig_seed_robustness()
    fig_personalized_boost()
    fig_backbone_agnostic()
    print("[figures] done (5 figures, .pdf + .png each).")


if __name__ == "__main__":
    main()
