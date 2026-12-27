"""CONTROL-T3 Stage 0.3 — W1b uncapped-frontier figure (Appendix B TODO).

Read-only, freeze-safe: regenerates the satisfaction->HR@10 frontier for the two Phase-1 W1b
mechanisms directly from the COMMITTED outputs/w1b_frontier_results.json (no recomputation).
The "uncapped" frontier plots each mechanism over its FULL steering range, including the
lambda_full extreme where the additive re-ranker forces satisfaction -> 1.0 but HR@10 collapses,
next to the conditioned/interpolation model (alpha) which reaches ~0.89 satisfaction while
retaining much of HR@10. This is the figure Appendix B references as a TODO.

Run:  python control_t3/figures/make_w1b_frontier_fig.py
"""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(REPO, "outputs", "w1b_frontier_results.json")
FIG_OUT = os.path.join(REPO, "outputs")

C_ALPHA = "#1f77b4"   # conditioned / interpolation model (the frontier winner)
C_LAMBDA = "#d62728"  # additive re-ranker (collapses at high constraint)


def main():
    with open(SRC) as f:
        d = json.load(f)
    mc = d["mean_curves"]
    a_sat = np.array(mc["alpha_satisfaction"]) * 100
    a_hr = np.array(mc["alpha_HR10"]) * 100
    l_sat = np.array(mc["lambda_satisfaction"]) * 100
    l_hr = np.array(mc["lambda_HR10"]) * 100
    gate = d["gate_W1b"]
    lam_full = gate["lambda_full"]
    hc = gate["high_constraint_comparison"]

    fig, ax = plt.subplots(figsize=(7.0, 5.5))
    ax.plot(l_sat, l_hr, "-o", color=C_LAMBDA, lw=1.8, ms=5,
            label=r"additive re-ranker (B-$\lambda$), $\lambda\in[0,\lambda_{\mathrm{full}}]$")
    ax.plot(a_sat, a_hr, "-s", color=C_ALPHA, lw=1.8, ms=5,
            label=r"conditioned model (interpolation $\alpha\in[0,1]$)")

    # annotate the uncapped extremes: lambda_full (satisfaction 100%, HR@10 collapses) and alpha=1
    lf_sat = hc["lambda_full_satisfaction"] * 100
    lf_hr = hc["lambda_full_HR10"] * 100
    a1_sat = hc["alpha1_satisfaction"] * 100
    a1_hr = hc["alpha1_HR10"] * 100
    ax.annotate(rf"$\lambda_{{\mathrm{{full}}}}={lam_full:.1f}$: sat {lf_sat:.0f}%, HR@10 {lf_hr:.2f}%"
                "\n(re-ranker collapses)",
                (lf_sat, lf_hr), textcoords="offset points", xytext=(-6, 18), ha="right",
                fontsize=8, color=C_LAMBDA,
                arrowprops=dict(arrowstyle="->", color=C_LAMBDA, lw=1))
    ax.annotate(rf"$\alpha=1$: sat {a1_sat:.0f}%, HR@10 {a1_hr:.1f}%",
                (a1_sat, a1_hr), textcoords="offset points", xytext=(-10, -22), ha="right",
                fontsize=8, color=C_ALPHA,
                arrowprops=dict(arrowstyle="->", color=C_ALPHA, lw=1))

    ax.set_xlabel("mean genre satisfaction (% of top-10 in requested genre)")
    ax.set_ylabel("HR@10 (%)")
    ax.set_title("Fig. W1b — uncapped steering frontier (M4A, 10-genre panel)\n"
                 f"Gate W1b: {gate['verdict']} on strict dominance; re-ranker collapses at high "
                 "constraint\nwhile the conditioned model retains accuracy (Appendix B)",
                 fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")
    ax.set_xlim(0, 103)
    ax.set_ylim(0, max(a_hr.max(), l_hr.max()) * 1.15)

    base = os.path.join(FIG_OUT, "fig_w1b_uncapped_frontier")
    fig.savefig(base + ".png", dpi=150, bbox_inches="tight")
    fig.savefig(base + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"saved fig_w1b_uncapped_frontier.{{png,pdf}} -> {FIG_OUT}")
    print(f"  alpha=1: sat {a1_sat:.1f}% HR@10 {a1_hr:.2f}% | lambda_full: sat {lf_sat:.1f}% "
          f"HR@10 {lf_hr:.2f}%")


if __name__ == "__main__":
    main()
