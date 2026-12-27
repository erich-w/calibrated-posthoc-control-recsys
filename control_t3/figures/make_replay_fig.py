"""CONTROL-T3 Stage 0.2 figure — repeat/novel replay decomposition (Appendix E #2).

Reads control_t3/outputs/replay_decomposition.json (no recomputation) and shows the two
pre-registered disclosure signals against their trigger thresholds:
  (a) seen-fraction of the attribute-MATCHING (satisfied) top-10 slots at the T2 matched
      operating points {50,65,80}% vs the 50% "replay-supported" threshold;
  (b) C2a calibration error on the NOVEL-target slice vs OVERALL, against the 2x-overall
      disclosure threshold.
Both signals fall far below their thresholds -> ROBUSTNESS-CONFIRMATION (satisfaction is not
replay-supported; calibration holds on novel targets).

Run:  python control_t3/figures/make_replay_fig.py
"""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO, "control_t3", "outputs", "replay_decomposition.json")
FIG_OUT = os.path.join(REPO, "outputs")

C_OK = "#2ca02c"
C_THRESH = "#d62728"
C_NEUTRAL = "#7f7f7f"
C_METHOD = "#1f77b4"


def main():
    d = json.load(open(SRC))
    t2 = d["t2_matched_operating_points"]
    pts = ["0.5", "0.65", "0.8"]
    seen_frac = [100 * np.mean([t2[r][p]["seen_frac_of_match_slots"] for r in t2]) for p in pts]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 5))

    # (a) seen-fraction of satisfied slots at T2 matched points
    x = np.arange(len(pts))
    axL.axhspan(50, 100, color=C_THRESH, alpha=0.10)
    axL.axhline(50, color=C_THRESH, ls="--", lw=1.3, label="replay-supported threshold (>50%)")
    axL.bar(x, seen_frac, width=0.55, color=C_OK, edgecolor="black", lw=0.6,
            label="seen fraction of matching slots")
    for i, v in enumerate(seen_frac):
        axL.annotate(f"{v:.1f}%", (x[i], v), textcoords="offset points", xytext=(0, 4),
                     ha="center", fontsize=10, weight="bold")
    axL.set_xticks(x); axL.set_xticklabels([f"{int(float(p)*100)}%" for p in pts])
    axL.set_xlabel("T2 matched worst-attribute satisfaction")
    axL.set_ylabel("seen (replayed) fraction of satisfied top-10 slots (%)")
    axL.set_title("(a) satisfaction is NOT replay-supported", fontsize=10)
    axL.set_ylim(0, 100); axL.grid(alpha=0.3, axis="y"); axL.legend(fontsize=8, loc="upper right")

    # (b) calibration error: overall vs novel-slice, vs 2x threshold
    overall = d["c2a_overall_calibration_error_pp"]
    novel = d["c2a_novel_slice_calibration_error_pp"]
    axR.axhline(2 * overall, color=C_THRESH, ls="--", lw=1.3,
                label=f"disclosure threshold (2x overall = {2*overall:.2f}pp)")
    axR.bar([0, 1], [overall, novel], width=0.5, color=[C_NEUTRAL, C_METHOD],
            edgecolor="black", lw=0.6)
    for i, v in enumerate([overall, novel]):
        axR.annotate(f"{v:.2f}pp", (i, v), textcoords="offset points", xytext=(0, 4),
                     ha="center", fontsize=10, weight="bold")
    axR.axhline(5.0, color="0.4", ls=":", lw=1.0, label="5pp calibration bar")
    axR.set_xticks([0, 1]); axR.set_xticklabels(["overall\n(all targets)", "novel-target\nslice"])
    axR.set_ylabel("C2a mean calibration error (pp)")
    ratio = novel / overall
    axR.set_title(f"(b) calibration holds on novel targets ({ratio:.2f}x overall)", fontsize=10)
    axR.set_ylim(0, max(2 * overall, novel, 5) * 1.2)
    axR.grid(alpha=0.3, axis="y"); axR.legend(fontsize=8, loc="upper left")

    fig.suptitle("Fig. E2 — M4A repeat/novel decomposition: calibrated satisfaction is not "
                 f"replay-supported\n(37.05% repeat data, no seen-item masking; "
                 f"record: {d['disclosure']['record']})", fontsize=11, y=1.02)
    fig.tight_layout()
    base = os.path.join(FIG_OUT, "fig_replay_decomposition")
    fig.savefig(base + ".png", dpi=150, bbox_inches="tight")
    fig.savefig(base + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"saved fig_replay_decomposition.{{png,pdf}} -> {FIG_OUT}")


if __name__ == "__main__":
    main()
