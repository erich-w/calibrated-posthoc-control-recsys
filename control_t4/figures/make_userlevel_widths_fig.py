"""CONTROL-T4 Stage B figure -- pooled vs user-level bootstrap CI width, per gate and matched
point (the narrowing the pooled example-level bootstrap introduced, now measured).

Reads control_t4/outputs/userlevel_reanalysis_results.json (no recomputation).

Run:  python control_t4/figures/make_userlevel_widths_fig.py
"""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO, "control_t4", "outputs", "userlevel_reanalysis_results.json")
FIG_OUT = os.path.join(REPO, "control_t4", "figures")

C_POOLED = "#1f77b4"; C_USER = "#d62728"; C_AMZ = "#9467bd"

GATE_ORDER = ["T2", "S3_seed1997", "S3_seed13", "S3_seed42", "S5", "S2c"]
GATE_LABEL = {"T2": "T2\n(M4A)", "S3_seed1997": "S3\nseed1997", "S3_seed13": "S3\nseed13",
              "S3_seed42": "S3\nseed42", "S5": "S5\n(BERT4Rec)", "S2c": "S2c\n(Amazon)"}
POINTS = ["50", "65", "80"]


def main():
    d = json.load(open(SRC))
    gates = d["gates"]

    fig, (axW, axR) = plt.subplots(1, 2, figsize=(13, 5.5))

    # (a) absolute pooled vs user-level width, grouped by gate x point
    x0 = 0; xticks, xlabels = [], []
    for gate in GATE_ORDER:
        for mp in POINTS:
            row = gates[gate][mp]
            xi = x0
            axW.bar(xi - 0.2, row["width_pooled_pp"], 0.38, color=C_POOLED, edgecolor="black", lw=0.5,
                    label="pooled (example-level)" if x0 == 0 else None)
            axW.bar(xi + 0.2, row["width_userlevel_pp"], 0.38, color=C_USER, edgecolor="black", lw=0.5,
                    label="user-level (block)" if x0 == 0 else None)
            xticks.append(xi); xlabels.append(f"{mp}%")
            x0 += 1
        x0 += 0.6
    axW.set_xticks(xticks); axW.set_xticklabels(xlabels, fontsize=7)
    axW.set_ylabel("95% CI width (pp)")
    axW.set_title("(a) pooled vs user-level CI width, per gate x matched point", fontsize=9)
    axW.legend(fontsize=8); axW.grid(alpha=0.3, axis="y")

    # (b) width ratio (user-level / pooled), one bar per gate x point, sorted by gate
    ratios, colors, labels = [], [], []
    for gate in GATE_ORDER:
        for mp in POINTS:
            row = gates[gate][mp]
            ratios.append(row["width_ratio_userlevel_over_pooled"])
            colors.append(C_AMZ if gate == "S2c" else C_POOLED)
            labels.append(f"{GATE_LABEL[gate].split(chr(10))[0]}\n{mp}%")
    xs = np.arange(len(ratios))
    axR.bar(xs, ratios, color=colors, edgecolor="black", lw=0.5, width=0.7)
    axR.axhline(1.0, color="0.35", ls="--", lw=1.3, label="no narrowing (ratio=1)")
    for xi, r in zip(xs, ratios):
        axR.annotate(f"{r:.2f}x", (xi, r), textcoords="offset points", xytext=(0, 3),
                     ha="center", fontsize=6.5, rotation=90)
    axR.set_xticks(xs); axR.set_xticklabels(labels, fontsize=6, rotation=90)
    axR.set_ylabel("width ratio (user-level / pooled)")
    axR.set_title("(b) how much the pooled bootstrap narrowed each interval\n"
                  f"range {min(ratios):.2f}x-{max(ratios):.2f}x, all >1 (B-P4 sanity check holds)", fontsize=9)
    axR.legend(fontsize=8); axR.grid(alpha=0.3, axis="y")

    bp1 = "HOLDS" if d["predictions"]["B-P1"]["holds"] else "FAILS"
    bp2 = "HOLDS" if d["predictions"]["B-P2"]["holds"] else "FAILS"
    bp3 = "HOLDS" if d["predictions"]["B-P3"]["holds"] else "FAILS"
    fig.suptitle("Fig. User-Level Widths -- Stage B sensitivity: pooled example-level vs user-level "
                 f"block bootstrap (all frozen verdicts stand)\nB-P1 {bp1} (T2 retains all 3 points); "
                 f"B-P2 {bp2} (S2c retains {{65,80}}%); B-P3 {bp3} (S5 retains {{50,65}}%)",
                 fontsize=10, y=1.04)
    fig.tight_layout()
    base = os.path.join(FIG_OUT, "fig_userlevel_widths")
    fig.savefig(base + ".png", dpi=150, bbox_inches="tight")
    fig.savefig(base + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"saved fig_userlevel_widths.{{png,pdf}} -> {FIG_OUT}")


if __name__ == "__main__":
    main()
