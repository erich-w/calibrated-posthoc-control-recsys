"""CONTROL-T4 Stage A figure -- measured serving cost by arm/dataset/cache condition.

Reads control_t4/outputs/serving_cost_results.json (no recomputation).

Run:  python control_t4/figures/make_serving_cost_fig.py
"""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO, "control_t4", "outputs", "serving_cost_results.json")
FIG_OUT = os.path.join(REPO, "control_t4", "figures")

C_A = "#1f77b4"; C_B = "#ff7f0e"; C_C = "#9467bd"; C_D = "#2ca02c"; C_E = "#d62728"
ARM_COLORS = {"A": C_A, "B": C_B, "B_shortlist": "#e377c2", "C": C_C, "D": C_D, "E": C_E}
DATASETS = ["steam", "m4a", "amazon"]
DS_LABEL = {"steam": "Steam\n(N=11,961)", "m4a": "M4A\n(N=56,495)", "amazon": "Amazon\n(N=207,649)"}
ARMS = ["A", "B", "B_shortlist", "D", "C", "E"]


def main():
    d = json.load(open(SRC))
    cells = d["cells"]

    fig, (axC, axW) = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, cache in ((axC, "COLD"), (axW, "WARM")):
        x0 = 0
        xticks, xlabels = [], []
        for ds in DATASETS:
            ds_cells = {c["arm"]: c for c in cells if c["dataset"] == ds and c["cache"] == cache
                        and "median_ms" in c}
            arms_here = [a for a in ARMS if a in ds_cells]
            n = len(arms_here)
            xs = np.arange(x0, x0 + n)
            for xi, arm in zip(xs, arms_here):
                v = ds_cells[arm]["median_ms"]
                color = ARM_COLORS[arm]
                ax.bar(xi, v, color=color, edgecolor="black", lw=0.6, width=0.8)
                ax.annotate(f"{v:.2g}", (xi, v), textcoords="offset points", xytext=(0, 3),
                            ha="center", fontsize=7, rotation=90 if v < 1 else 0)
            xticks.extend(xs.tolist())
            xlabels.extend(arms_here)
            x0 += n + 1
            ax.axvline(x0 - 1.5, color="0.7", lw=0.6, ls=":")
        # M4A Arm E marked measured; annotate proxy status
        e_note = "measured" if d["arm_e_branch"] == "E-MEASURED" else "proxy"
        ax.set_yscale("log")
        ax.set_xticks(xticks); ax.set_xticklabels(xlabels, fontsize=7, rotation=0)
        ax.set_title(f"{cache}" + (f"  (Arm E: {e_note})" if cache == "COLD" else ""), fontsize=10)
        ax.grid(alpha=0.3, axis="y", which="both")
    axC.set_ylabel("median latency, ms (log scale, batch=1)")

    # dataset group labels centered under each cache panel
    for ax, cache in ((axC, "COLD"), (axW, "WARM")):
        x0 = 0
        for ds in DATASETS:
            ds_cells = {c["arm"]: c for c in cells if c["dataset"] == ds and c["cache"] == cache
                        and "median_ms" in c}
            n = len([a for a in ARMS if a in ds_cells])
            ax.annotate(DS_LABEL[ds], (x0 + n / 2 - 0.5, ax.get_ylim()[0]), xycoords="data",
                        textcoords="offset points", xytext=(0, -32), ha="center", fontsize=8, color="0.3")
            x0 += n + 1

    handles = [plt.Rectangle((0, 0), 1, 1, color=c, ec="black", lw=0.6) for c in
               [ARM_COLORS[a] for a in ARMS]]
    fig.legend(handles, ["A: B-lambda", "B: calibrator", "B_shortlist: Amazon shortlist (P4)",
                          "D: B-filter", "C: composer (n=18)", "E: conditioned (M4A only)"],
               loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.06))

    sc1 = d["bar_sc1_shortlist_identical_pct"]
    fig.suptitle("Fig. Serving Cost -- measured batch=1 latency by arm, dataset, cache condition\n"
                 f"P1 FAIL (exponent {d['predictions']['P1']['measured']['fitted_exponent']:.3f}, not ~1); "
                 f"P3 FAIL (TIE, ratio {d['predictions']['P3']['measured']['ratio_e_over_b']:.2f}); "
                 f"P4 VOID (Bar SC1 {sc1:.1f}% < 99%); P5 HOLDS", fontsize=10, y=1.10)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    base = os.path.join(FIG_OUT, "fig_serving_cost")
    fig.savefig(base + ".png", dpi=150, bbox_inches="tight")
    fig.savefig(base + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"saved fig_serving_cost.{{png,pdf}} -> {FIG_OUT}")


if __name__ == "__main__":
    main()
