"""Produces outputs/fig_steering_sweep.{pdf,png} from the Stage A3 sweep data,
per STEER_SCALE_DUAL_PILOT_HANDOFF.md §6's output list -- generated regardless
of Gate A3's FAIL verdict (the sweep was run and produced real data; a stopped
pilot still documents what it found, per §7's honesty rules).
"""
import os
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IN_JSON = os.path.join(REPO_ROOT, 'outputs/pilotA_steering_sweep_results.json')
OUT_BASE = os.path.join(REPO_ROOT, 'outputs/fig_steering_sweep')


def main():
    with open(IN_JSON) as f:
        d = json.load(f)
    results = d['results']
    w_sweep = d['w_sweep']

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    cmap = plt.get_cmap('tab10')
    for i, (gname, r) in enumerate(results.items()):
        color = cmap(i % 10)
        sats = [p['control_satisfaction'] for p in r['sweep']]
        hr10 = [p['accuracy_retention_HR10'] for p in r['sweep']]
        axes[0].plot(w_sweep, sats, marker='o', color=color, label=gname, linewidth=1.5)
        axes[1].plot(w_sweep, hr10, marker='o', color=color, label=gname, linewidth=1.5)

    axes[0].set_xlabel('CFG weight w')
    axes[0].set_ylabel('control satisfaction (top-10 genre match)')
    axes[0].set_title('Control satisfaction vs. w\n(Gate A3 FAIL: dynamic range 1.13x, need >=3x)')
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel('CFG weight w')
    axes[1].set_ylabel('accuracy retention (HR@10 vs. true target)')
    axes[1].set_title('Accuracy retention vs. w\n(general test population, not genre-filtered)')
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7, loc='upper right', ncol=2)

    fig.suptitle('Stage A3 steering sweep -- control-token SASRec, genre conditioning '
                  '(Pilot A STOPPED at this gate; see DECISION3.md)', fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_BASE + '.png', dpi=150)
    fig.savefig(OUT_BASE + '.pdf')
    print(f"Saved {OUT_BASE}.png and .pdf")


if __name__ == '__main__':
    main()
