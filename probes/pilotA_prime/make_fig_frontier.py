"""Produces outputs/fig_frontier.{pdf,png} from Stage A'3's frontier data
(alpha-sweep vs lambda-sweep, control satisfaction vs accuracy retention),
per STEER_P1_PRIME_HANDOFF.md §5. Gate A'3 PASSED (strict dominance found,
see DECISION3.md) -- this is the proposal-meeting centerpiece figure.
"""
import os
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IN_JSON = os.path.join(REPO_ROOT, 'outputs/pilotAprime_frontier_results.json')
OUT_BASE = os.path.join(REPO_ROOT, 'outputs/fig_frontier')


def main():
    with open(IN_JSON) as f:
        d = json.load(f)
    gate = d['gate_A3']
    alpha_ref = d['alpha_curve_reference']

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(alpha_ref['mean_satisfaction_curve'], alpha_ref['mean_hr10_curve'],
            marker='o', color='#1f77b4', linewidth=2.5, label=r'conditioned model ($\alpha$-sweep)')
    ax.plot(list(d['mean_satisfaction_curve_lambda'].values()), list(d['mean_hr10_curve_lambda'].values()),
            marker='s', color='#d62728', linewidth=2.5, label=r'post-hoc re-ranker ($\lambda$-sweep, top-1000)')

    ceiling = gate['mean_recall_ceiling_at_lambda_full']
    ax.axvline(ceiling, color='#d62728', linestyle=':', alpha=0.7,
               label=f're-ranker recall ceiling ({ceiling*100:.1f}%)')

    if gate['dominance_region_satisfaction']:
        lo, hi = gate['dominance_region_satisfaction']
        ax.axvspan(lo, hi, color='#1f77b4', alpha=0.08, label=f'dominance region [{lo:.2f}, {hi:.2f}]')

    ax.set_xlabel('control satisfaction (mean top-10 genre match)')
    ax.set_ylabel('accuracy retention (mean HR@10 vs. true target)')
    ax.set_title(f"Stage A$\\prime$3: control-satisfaction / accuracy-retention frontier\n"
                 f"Gate A$\\prime$3: {gate['verdict']} -- oracle HR@5={gate['oracle_HR5']} vs.\n"
                 f"re-ranker full-constraint HR@10={gate['lambda_full_HR10']*100:.1f}%", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='center right')
    fig.tight_layout()
    fig.savefig(OUT_BASE + '.png', dpi=150)
    fig.savefig(OUT_BASE + '.pdf')
    print(f"Saved {OUT_BASE}.png and .pdf")


if __name__ == '__main__':
    main()
