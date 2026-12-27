"""CONTROL-T3 Stage 1 figure — X1 grid scaling on the M4A item-kNN backbone.

Reads control_t3/outputs/x1_deconfound_results.json (no recomputation). Shows the claim-28
deconfound result: the SAME isotonic calibrator on the sparse-score M4A item-kNN backbone fails
the 5pp bar at the Phase-1 coarse grid (X1-P1 TRUE) and clears it decisively once the grid is
densified (2.805pp), while the ≥50%-relative-vs-fine-grid-B-λ bar is a near-miss (46.2%), with
the residual error localized to novelty_tier.

Run:  python control_t3/figures/make_x1_fig.py
"""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO, "control_t3", "outputs", "x1_deconfound_results.json")
FIG_OUT = os.path.join(REPO, "outputs")

C_METHOD = "#1f77b4"; C_BASE = "#d62728"; C_OK = "#2ca02c"; C_NEU = "#7f7f7f"


def main():
    d = json.load(open(SRC))
    co, de = d["coarse_grid_X1P1"], d["dense_grid_X1P2"]
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.5, 5))

    # (a) overall calibration error: calibrator vs B-lambda at coarse/dense grids
    x = np.arange(2); w = 0.38
    cal = [co["calibrator_overall_pp"], de["calibrator_overall_pp"]]
    blam = [co["blambda_overall_pp"], de["blambda_overall_pp"]]
    axL.bar(x - w/2, cal, w, color=C_METHOD, edgecolor="black", lw=0.6, label="calibrator (isotonic)")
    axL.bar(x + w/2, blam, w, color=C_BASE, edgecolor="black", lw=0.6, label="B-$\\lambda$")
    axL.axhline(5.0, color="0.35", ls="--", lw=1.3, label="5pp calibration bar")
    for i in range(2):
        axL.annotate(f"{cal[i]:.2f}", (x[i]-w/2, cal[i]), textcoords="offset points", xytext=(0, 3),
                     ha="center", fontsize=9, weight="bold")
        axL.annotate(f"{blam[i]:.1f}", (x[i]+w/2, blam[i]), textcoords="offset points", xytext=(0, 3),
                     ha="center", fontsize=8)
    axL.set_xticks(x); axL.set_xticklabels(["coarse grid\n(Phase-1, N=20)\nX1-P1", "dense grid\n(N=200)\nX1-P2"])
    axL.set_ylabel("overall mean calibration error (pp)")
    axL.set_title("(a) densifying the grid ports the calibrator\n"
                  f"coarse {cal[0]:.2f}pp (fails 5pp) → dense {cal[1]:.2f}pp (clears it); "
                  f"rel {de['relative_improvement']*100:.0f}% (<50%)", fontsize=9)
    axL.set_ylim(0, max(blam) * 1.15); axL.grid(alpha=0.3, axis="y"); axL.legend(fontsize=8)

    # (b) dense per-type calibrator error
    per = de["per_type_pp"]
    types = ["genre", "va", "novelty_tier"]
    vals = [per[t] for t in types]
    colors = [C_OK if v <= 5 else C_BASE for v in vals]
    axR.bar(range(3), vals, color=colors, edgecolor="black", lw=0.6, width=0.6)
    axR.axhline(5.0, color="0.35", ls="--", lw=1.3, label="5pp bar")
    for i, v in enumerate(vals):
        axR.annotate(f"{v:.2f}pp", (i, v), textcoords="offset points", xytext=(0, 3),
                     ha="center", fontsize=9, weight="bold")
    axR.set_xticks(range(3)); axR.set_xticklabels(types)
    axR.set_ylabel("dense calibrator error (pp)")
    axR.set_title("(b) residual is localized to novelty_tier\n(genre/va ~1.8pp; the hard base-rate type)",
                  fontsize=9)
    axR.set_ylim(0, max(vals) * 1.25); axR.grid(alpha=0.3, axis="y"); axR.legend(fontsize=8)

    fig.suptitle("Fig. X1 — claim-28 deconfound: sparse-score item-kNN on M4A "
                 f"(verdict: {d['verdict']})", fontsize=11, y=1.02)
    fig.tight_layout()
    base = os.path.join(FIG_OUT, "fig_x1_grid_scaling")
    fig.savefig(base + ".png", dpi=150, bbox_inches="tight")
    fig.savefig(base + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"saved fig_x1_grid_scaling.{{png,pdf}} -> {FIG_OUT}")


if __name__ == "__main__":
    main()
