"""MODEGATE-P0X §2: D2 — region-level retrieval check (GATE for M4A FDSA-lite).

Question: even though content cannot pick the item (HR@5 ~ 0), does it
reliably localize the REGION containing the item -- i.e. is it a viable
candidate-narrowing / re-ranking ingredient for learned fusion?

Pre-registered pass criterion (fixed before computing, see plan/handoff):
best channel PASSes if (median rank <= 1,130 [top 2% of 56,495] AND strictly
better than popularity's median rank) OR (HR@500 >= 20% AND strictly better
than popularity's HR@500). This is the concrete reading of "content must beat
popularity's curve to count."

IMPORTANT: per explicit instruction, this script reports the PASS/FAIL verdict
but does NOT trigger or schedule any FDSA-lite / Probe 3 run. That action is
deferred regardless of outcome -- see DECISION2.md.

Run from repo root:
    conda run -n posthoc-control python probes/d2_region_retrieval/region_retrieval.py
"""
import os
import sys
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE_NPZ = os.path.join(REPO_ROOT, 'outputs', 'probe2_ranks_cache.npz')
OUT_CSV = os.path.join(REPO_ROOT, 'outputs', 'tableD2_region_retrieval.csv')
OUT_MD = OUT_CSV.replace('.csv', '.md')
OUT_JSON = os.path.join(REPO_ROOT, 'outputs', 'probeD2_results.json')
OUT_FIG = os.path.join(REPO_ROOT, 'outputs', 'figX_region_cdf_m4a.png')

KS_REGION = [50, 100, 500, 1000]


def main():
    if not os.path.exists(CACHE_NPZ):
        print(f"MISSING {CACHE_NPZ} — run probes/p2_content_knn/build_rank_cache.py first. Stopping.")
        sys.exit(1)

    cache = np.load(CACHE_NPZ)
    repeat_mask = cache['repeat_mask'].astype(bool)
    n_items = int(cache['n_items'])
    novel_mask = ~repeat_mask
    n_novel = int(novel_mask.sum())

    methods = [k for k in cache.files if k not in ('test_tgt', 'repeat_mask', 'freq', 'n_items')]
    content_methods = [m for m in methods if m not in ('sasrec', 'popularity')]
    print(f"Novel N = {n_novel}. Content channels: {content_methods}")

    rows = []
    stats = {}
    for m in ['popularity'] + content_methods:
        ranks = cache[m][novel_mask].astype(np.float64)
        median = float(np.median(ranks))
        q25, q75 = np.percentile(ranks, [25, 75])
        row = {'method': m, 'median_rank': round(median, 1),
               'iqr_lo': round(float(q25), 1), 'iqr_hi': round(float(q75), 1)}
        for k in KS_REGION:
            row[f'HR@{k}'] = round(float((ranks <= k).mean()) * 100, 4)
        rows.append(row)
        stats[m] = row

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    # --- Pre-registered pass check, best channel = lowest median rank among content channels ---
    best_channel = min(content_methods, key=lambda m: stats[m]['median_rank'])
    pop = stats['popularity']
    best = stats[best_channel]
    median_cutoff = round(n_items * 0.02)   # top 2% of catalog
    pass_median = (best['median_rank'] <= median_cutoff) and (best['median_rank'] < pop['median_rank'])
    pass_hr500 = (best['HR@500'] >= 20.0) and (best['HR@500'] > pop['HR@500'])
    verdict = {
        'best_channel': best_channel,
        'median_rank_cutoff_top2pct': median_cutoff,
        'best_median_rank': best['median_rank'],
        'popularity_median_rank': pop['median_rank'],
        'pass_median_criterion': bool(pass_median),
        'best_HR500': best['HR@500'],
        'popularity_HR500': pop['HR@500'],
        'pass_hr500_criterion': bool(pass_hr500),
        'PASS': bool(pass_median or pass_hr500),
        'note': ('D2 verdict computed and reported per pre-registered criteria. Per explicit '
                 'user instruction this session, NO FDSA-lite / Probe 3 run is triggered by '
                 'this result -- the "Consequence (binding)" action from the handoff is deferred, '
                 'not executed. See DECISION2.md.'),
    }
    with open(OUT_JSON, 'w') as f:
        json.dump(verdict, f, indent=2)

    # --- CDF figure: x = rank percentile of catalog, y = fraction of novel examples <= that rank ---
    fig, ax = plt.subplots(figsize=(8, 6))
    pct_grid = np.linspace(0, 10, 200)   # focus on the informative low-percentile region
    rank_grid = pct_grid / 100.0 * n_items
    for m in ['popularity'] + content_methods:
        ranks = cache[m][novel_mask].astype(np.float64)
        frac = [(ranks <= r).mean() for r in rank_grid]
        style = '--' if m == 'popularity' else '-'
        ax.plot(pct_grid, np.array(frac) * 100, style, label=m)
    ax.set_xlabel('Target rank (percentile of 56,495-item catalog)')
    ax.set_ylabel('Fraction of novel-slice examples (%)')
    ax.set_title('D2: Region-retrieval CDF, novel slice (Music4All-Onion)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=150)
    fig.savefig(OUT_FIG.replace('.png', '.pdf'))
    plt.close(fig)

    with open(OUT_MD, 'w') as f:
        f.write("# D2 — Region-Level Retrieval Check (Music4All-Onion, novel slice)\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n\n## Pre-registered pass verdict\n\n")
        f.write(f"```json\n{json.dumps(verdict, indent=2)}\n```\n\n")
        f.write(f"**D2 verdict: {'PASS' if verdict['PASS'] else 'FAIL'}**\n\n")
        f.write("**No action taken on this verdict in this session** — FDSA-lite (Probe 3) is "
                "explicitly deferred per direct user instruction, regardless of PASS/FAIL. "
                "See `DECISION2.md`.\n\n")
        f.write(f"Figure: `{os.path.basename(OUT_FIG)}`\n")
    print(f"\nSaved {OUT_CSV}\nSaved {OUT_MD}\nSaved {OUT_JSON}\nSaved {OUT_FIG}")
    print(json.dumps(verdict, indent=2))


if __name__ == '__main__':
    main()
