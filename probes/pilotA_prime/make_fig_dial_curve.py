"""Produces outputs/fig_dial_curve.{pdf,png} from the Stage A'2 interpolation
sweep data, per STEER_P1_PRIME_HANDOFF.md §5 -- Figure-1 candidate for the
proposal (Gate A'2 PASSED: additive genre conditioning DOES behave as a
continuous dial once the interpolation segment between pure-NULL and full
conditioning is swept, unlike the w>=0 CFG-extrapolation segment tested by
the original, now-superseded Gate A3).
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IN_JSON = os.path.join(REPO_ROOT, 'outputs/pilotAprime_results.json')
OUT_BASE = os.path.join(REPO_ROOT, 'outputs/fig_dial_curve')


def main():
    with open(IN_JSON) as f:
        d = json.load(f)
    results = d['results']
    alpha_grid = d['alpha_grid']
    gate = d['gate_A2']

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    cmap = plt.get_cmap('tab10')
    for i, (gname, r) in enumerate(results.items()):
        color = cmap(i % 10)
        sats = [p['control_satisfaction'] for p in r['sweep']]
        hr10 = [p['accuracy_retention_HR10'] for p in r['sweep']]
        axes[0].plot(alpha_grid, sats, marker='o', color=color, label=gname, linewidth=1.2, alpha=0.6)
        axes[1].plot(alpha_grid, hr10, marker='o', color=color, label=gname, linewidth=1.2, alpha=0.6)

    mean_sat = [gate['mean_satisfaction_curve'][str(a)] for a in alpha_grid]
    mean_hr10 = [gate['mean_hr10_curve'][str(a)] for a in alpha_grid]
    axes[0].plot(alpha_grid, mean_sat, marker='o', color='black', label='mean', linewidth=2.5)
    axes[1].plot(alpha_grid, mean_hr10, marker='o', color='black', label='mean', linewidth=2.5)

    axes[0].set_xlabel(r'interpolation weight $\alpha$')
    axes[0].set_ylabel('control satisfaction (top-10 genre match)')
    axes[0].set_title(f"Control satisfaction vs. $\\alpha$\n(Gate A'2 PASS: dial confirmed)")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel(r'interpolation weight $\alpha$')
    axes[1].set_ylabel('accuracy retention (HR@10 vs. true target)')
    axes[1].set_title('Accuracy retention vs. $\\alpha$\n(general test population, not genre-filtered)')
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7, loc='upper right', ncol=2)

    fig.suptitle(r'Stage A$\prime$2 interpolation sweep -- score($\alpha$)=(1-$\alpha$)$\cdot$logits$_{NULL}$+'
                 r'$\alpha\cdot$logits$_{cond}$(g) (Gate A$\prime$2 PASS; see DECISION3.md)', fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_BASE + '.png', dpi=150)
    fig.savefig(OUT_BASE + '.pdf')
    print(f"Saved {OUT_BASE}.png and .pdf")


if __name__ == '__main__':
    main()
