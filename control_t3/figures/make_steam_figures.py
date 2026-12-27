"""CONTROL-T3 Stage 2 figures — Steam calibration (SD2a) and composition frontier (SD2c).

Reads the committed gate JSONs (no recomputation). Mirrors the Amazon figure style.
Run:  python control_t3/figures/make_steam_figures.py
"""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
T3_OUT = os.path.join(REPO, "control_t3", "outputs")
FIG_OUT = os.path.join(REPO, "outputs")
C_METHOD = "#1f77b4"; C_BASE = "#d62728"; C_BAR = "#2ca02c"; C_ZERO = "#7f7f7f"; C_DIR = "#ff7f0e"


def _save(fig, base):
    fig.savefig(os.path.join(FIG_OUT, base + ".png"), dpi=150, bbox_inches="tight")
    fig.savefig(os.path.join(FIG_OUT, base + ".pdf"), bbox_inches="tight")
    plt.close(fig); print(f"  saved {base}.{{png,pdf}}")


def fig_steam_calibration():
    detail = json.load(open(os.path.join(T3_OUT, "sd2a_calibrator_results.json")))
    gate = detail["gate_SD2a"]; targets = detail["targets"]; tkeys = [str(t) for t in targets]
    ctbl, btbl = detail["calibrator_table"], detail["blambda_table"]
    cal = np.array([[ctbl[r]["err_pp"][i] for r in ctbl] for i in range(len(targets))])
    blam = np.array([[btbl[r][k]["err_pp"] for r in btbl] for k in tkeys])
    cal_m, blam_m = cal.mean(1), blam.mean(1)
    fig, ax = plt.subplots(figsize=(6.5, 5.5)); x = np.arange(len(targets)); w = 0.38
    ax.bar(x-w/2, cal_m, w, color=C_METHOD, edgecolor="black", lw=0.6,
           label=f"calibrator (overall {gate['calibrator_overall_pp']:.2f}pp)")
    ax.bar(x+w/2, blam_m, w, color=C_BASE, edgecolor="black", lw=0.6,
           label=f"B-$\\lambda$ (overall {gate['blambda_overall_pp']:.2f}pp)")
    ax.axhline(5.0, color="0.4", ls="--", lw=1.2, label="5pp bar")
    for i in range(len(targets)):
        ax.annotate(f"{cal_m[i]:.1f}", (x[i]-w/2, cal_m[i]), textcoords="offset points", xytext=(0,3), ha="center", fontsize=8)
        ax.annotate(f"{blam_m[i]:.1f}", (x[i]+w/2, blam_m[i]), textcoords="offset points", xytext=(0,3), ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{int(t*100)}%" for t in targets])
    ax.set_xlabel("requested satisfaction"); ax.set_ylabel("mean absolute calibration error (pp)")
    ax.set_title(f"Fig. SD2a — calibration on Steam ({gate['backbone']} backbone)\n"
                 f"Gate SD2a: {gate['verdict']} — {gate['relative_improvement']*100:.0f}% rel. reduction vs B-$\\lambda$",
                 fontsize=10)
    ax.set_ylim(0, max(blam_m.max(), 5)*1.15); ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=9)
    _save(fig, "fig_steam_calibration")


def fig_steam_frontier():
    gate = json.load(open(os.path.join(T3_OUT, "gate_sd2c_results.json")))
    mp = gate["matched_worst_pp"]; pts = ["50", "65", "80"]
    means = [mp[p]["mean_diff_pp"] for p in pts]
    lo = [mp[p]["mean_diff_pp"]-mp[p]["ci95_pp"][0] for p in pts]
    hi = [mp[p]["ci95_pp"][1]-mp[p]["mean_diff_pp"] for p in pts]
    colors = [C_BAR if mp[p]["dominates"] else (C_DIR if mp[p].get("dir_only") else C_ZERO) for p in pts]
    fig, ax = plt.subplots(figsize=(6.8, 5.5)); x = np.arange(len(pts))
    ax.bar(x, means, width=0.55, color=colors, yerr=[lo, hi], capsize=6, edgecolor="black", lw=0.6)
    ax.axhline(0, color="black", lw=1)
    ax.axhline(gate["margin_pp"], color="0.4", ls="--", lw=1.0, label=f"+{gate['margin_pp']}pp margin (A1)")
    for i, m in enumerate(means):
        ytop = m+hi[i] if m >= 0 else m-lo[i]
        ax.annotate(f"{m:+.2f}", (x[i], ytop), textcoords="offset points", xytext=(0, 5 if m>=0 else -12), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{p}%" for p in pts])
    ax.set_xlabel("matched worst-attribute satisfaction")
    ax.set_ylabel("HR@10 retention gain vs B-$\\lambda$ (pp, user-level 95% CI)")
    ax.set_title(f"Fig. SD2c — composition frontier on Steam ({gate['backbone']})\n"
                 f"Gate SD2c: {gate['verdict']} — dominant {gate['n_matched_points_dominant']}/3 "
                 f"(user-level bootstrap, Holm; K={gate['K_selected']})", fontsize=10)
    ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=8, loc="best")
    _save(fig, "fig_steam_frontier")


def main():
    print("[figures] Steam SD2a + SD2c ->", FIG_OUT)
    fig_steam_calibration()
    fig_steam_frontier()


if __name__ == "__main__":
    main()
