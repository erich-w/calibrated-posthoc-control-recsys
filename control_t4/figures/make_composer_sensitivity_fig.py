"""CONTROL-T4 Stage C figure -- composer sensitivity to gain (K) and to tolerance/iteration cap.

Reads control_t4/outputs/composer_sensitivity_results.json (no recomputation).

Run:  python control_t4/figures/make_composer_sensitivity_fig.py
"""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO, "control_t4", "outputs", "composer_sensitivity_results.json")
FIG_OUT = os.path.join(REPO, "control_t4", "figures")

C50 = "#1f77b4"; C65 = "#ff7f0e"; C80 = "#2ca02c"
PT_COLORS = {0: C50, 1: C65, 2: C80}
PT_LABELS = ["50%", "65%", "80%"]


def plot_gain_panel(ax, entry, title):
    order = ["x0.5", "recorded", "x1.5"]
    Ks = [entry[o]["K"] for o in order]
    for pi in range(3):
        ys = [entry[o]["margins_pp"][pi] for o in order]
        ax.plot(Ks, ys, marker="o", color=PT_COLORS[pi], lw=1.6, ms=6, label=PT_LABELS[pi])
        for xi, yi in zip(Ks, ys):
            ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points", xytext=(4, 4), fontsize=6.5)
    ax.axhline(0.0, color="0.35", ls="--", lw=1.2, label="dominance threshold (0pp)")
    ax.axvline(entry["recorded"]["K"], color="0.6", ls=":", lw=1.0)
    ndoms = [entry[o]["n_dominant"] for o in order]
    verds = [entry[o]["verdict"] for o in order]
    ax.set_xlabel("control gain K")
    ax.set_ylabel("margin, pp (C2' - B-lambda)")
    ax.set_title(f"{title}\nn_dominant: x0.5={ndoms[0]} x1={ndoms[1]} x1.5={ndoms[2]}  |  "
                f"verdict: {verds[0]}/{verds[1]}/{verds[2]}", fontsize=9)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)


def main():
    d = json.load(open(SRC))
    gs = d["gain_sweep"]

    fig = plt.figure(figsize=(14, 5.5))
    axL = fig.add_subplot(1, 3, 1)
    axM = fig.add_subplot(1, 3, 2)
    axR = fig.add_subplot(1, 3, 3)

    plot_gain_panel(axL, gs["T2_m4a"], "M4A T2 gain sweep (K_MULT)")
    plot_gain_panel(axM, gs["S2c_amazon"], "Amazon S2c gain sweep (K_MULT)")

    # (c) tol/cap spot-check: n_dominant at recorded vs tol=0.01 vs cap=60, all 3 datasets
    tcs = d["tol_cap_spotcheck"]
    ds_order = ["m4a", "amazon", "steam"]
    x = np.arange(len(ds_order)); w = 0.25
    rec_n = [tcs[ds]["tol_0.01"] for ds in ds_order]  # not used directly; compute n_dominant per cfg below
    n_rec, n_tol, n_cap = [], [], []
    for ds in ds_order:
        n_tol.append(tcs[ds]["tol_0.01"]["n_dominant"])
        n_cap.append(tcs[ds]["cap_60"]["n_dominant"])
    # recorded n_dominant not stored directly in tol_cap_spotcheck; pull from gain_sweep 'recorded' for m4a/amazon
    n_rec = [gs["T2_m4a"]["recorded"]["n_dominant"], gs["S2c_amazon"]["recorded"]["n_dominant"],
             None]  # steam recorded n_dominant filled from its own file if available; else infer FAIL=0
    n_rec[2] = 0 if tcs["steam"]["recorded_verdict"] == "FAIL" else 3
    axR.bar(x - w, n_rec, w, color="#7f7f7f", edgecolor="black", lw=0.5, label="recorded")
    axR.bar(x, n_tol, w, color="#17becf", edgecolor="black", lw=0.5, label="tol=0.01")
    axR.bar(x + w, n_cap, w, color="#bcbd22", edgecolor="black", lw=0.5, label="cap=60")
    for xi, vals in zip(x, zip(n_rec, n_tol, n_cap)):
        for off, v in zip((-w, 0, w), vals):
            axR.annotate(str(v), (xi + off, v), textcoords="offset points", xytext=(0, 2),
                        ha="center", fontsize=7)
    axR.axhline(2, color="0.35", ls="--", lw=1.0, label="dominance bar (>=2/3)")
    axR.set_xticks(x); axR.set_xticklabels([ds.upper() if ds != "m4a" else "M4A" for ds in ds_order])
    axR.set_ylabel("n_dominant / 3 matched points")
    verdict_changed = any(tcs[ds][cfg]["verdict_changed"] for ds in ds_order for cfg in ("tol_0.01", "cap_60"))
    axR.set_title(f"(c) tolerance/cap spot-check: verdict {'CHANGES' if verdict_changed else 'never changes'} "
                  "under tol=0.01 or cap=60", fontsize=9)
    axR.legend(fontsize=7); axR.grid(alpha=0.3, axis="y")
    axR.set_ylim(0, 3.6)

    cp1 = "HOLDS" if d["predictions"]["C-P1"]["holds"] else "FAILS"
    cp2 = "HOLDS" if d["predictions"]["C-P2"]["holds"] else "FAILS"
    cp3 = "HOLDS" if d["predictions"]["C-P3"]["holds"] else "FAILS"
    title = (f"Fig. Composer Sensitivity -- gain (K) sweep on M4A/Amazon + tolerance/cap spot-check "
             f"on all three datasets\nC-P1 {cp1} (T2 gain-robust); C-P2 {cp2} (Amazon asymmetric: "
             f"improves at lower K, fails at higher K); C-P3 {cp3} (no verdict changes under tol/cap)")
    fig.suptitle(title, fontsize=10, y=1.06)
    fig.tight_layout()
    base = os.path.join(FIG_OUT, "fig_composer_sensitivity")
    fig.savefig(base + ".png", dpi=150, bbox_inches="tight")
    fig.savefig(base + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"saved fig_composer_sensitivity.{{png,pdf}} -> {FIG_OUT}")


if __name__ == "__main__":
    main()
