"""CONTROL-T3 Stage 3 figure — S6 external-signal diversity (primary vs random-rotation control).

Reads control_t3/outputs/s6_external_diversity.json (no recomputation). Two panels: coverage gap
and retention, primary (semantic genres-TFIDF profile) vs control (random per-user rotation), against
the ±5pp coverage bar and the −1.0pp retention floor.

Run:  python control_t3/figures/make_s6_fig.py
"""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO, "control_t3", "outputs", "s6_external_diversity.json")
FIG_OUT = os.path.join(REPO, "outputs")
C_PRIM = "#1f77b4"; C_CTRL = "#ff7f0e"; C_BAR = "#2ca02c"; C_FAIL = "#d62728"


def main():
    d = json.load(open(SRC))
    p, c = d["primary"], d["control_random_rotation"]
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 5))

    # (a) coverage gap vs +/-5pp band
    axL.axhspan(-5, 5, color=C_BAR, alpha=0.15, label="pass band (|gap|$\\leq$5pp)")
    vals = [p["mean_cov_gap_pp"], c["mean_cov_gap_pp"]]
    cols = [C_FAIL if abs(v) > 5 else C_BAR for v in vals]
    axL.bar([0, 1], vals, width=0.5, color=cols, edgecolor="black", lw=0.6)
    for i, v in enumerate(vals):
        axL.annotate(f"{v:+.1f}pp", (i, v), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=10, weight="bold")
    axL.axhline(0, color="black", lw=1)
    axL.set_xticks([0, 1]); axL.set_xticklabels(["primary\n(genres-TFIDF)", "control\n(random rotation)"])
    axL.set_ylabel("coverage gap at matched 60% sat (pp)")
    axL.set_title("(a) coverage: semantic profile collapses it,\nrandom decorrelation preserves it", fontsize=10)
    axL.grid(alpha=0.3, axis="y"); axL.legend(fontsize=8)

    # (b) retention vs -1pp floor
    means = [p["retention_pp"], c["retention_pp"]]
    lo = [means[0]-p["retention_ci95_pp"][0], means[1]-c["retention_ci95_pp"][0]]
    hi = [p["retention_ci95_pp"][1]-means[0], c["retention_ci95_pp"][1]-means[1]]
    cols2 = [C_FAIL if p["retention_ci95_pp"][0] <= -1.0 else C_BAR,
             C_FAIL if c["retention_ci95_pp"][0] <= -1.0 else C_BAR]
    axR.bar([0, 1], means, width=0.5, color=cols2, yerr=[lo, hi], capsize=6, edgecolor="black", lw=0.6)
    axR.axhline(-1.0, color="0.35", ls="--", lw=1.3, label="retention floor (−1.0pp)")
    axR.axhline(0, color="black", lw=1)
    for i, v in enumerate(means):
        axR.annotate(f"{v:+.2f}pp", (i, v), textcoords="offset points", xytext=(0, 6 if v>=0 else -14), ha="center", fontsize=10, weight="bold")
    axR.set_xticks([0, 1]); axR.set_xticklabels(["primary\n(genres-TFIDF)", "control\n(random rotation)"])
    axR.set_ylabel("HR@10 retention vs B-$\\lambda$ (pp, user-level 95% CI)")
    axR.set_title("(b) retention (user-level bootstrap)", fontsize=10)
    axR.grid(alpha=0.3, axis="y"); axR.legend(fontsize=8)

    fig.suptitle(f"Fig. S6 — external-signal diversity (M4A; precondition Pearson "
                 f"{d['precondition_pearson_logit_contentsim']:.2f} < 0.5)  Gate S6: {d['verdict']} — "
                 "content signal is the problem, not the class", fontsize=10.5, y=1.02)
    fig.tight_layout()
    base = os.path.join(FIG_OUT, "fig_s6_external_signal")
    fig.savefig(base + ".png", dpi=150, bbox_inches="tight"); fig.savefig(base + ".pdf", bbox_inches="tight")
    plt.close(fig); print(f"saved fig_s6_external_signal.{{png,pdf}} -> {FIG_OUT}")


if __name__ == "__main__":
    main()
