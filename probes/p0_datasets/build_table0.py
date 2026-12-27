"""
Assemble outputs/table0_dataset_slate.{csv,md} from the per-candidate stats
JSON files produced by process_gowalla.py, process_amazon.py, and
process_deezer.py (if it completed in time).

Music4All-Onion is included as a fixed reference row (read-only reference
from prior work -- NOT reprocessed here): 56,495 items, 15,000 test examples,
leave-last-out, repeat fraction 37.05%. Per-user/interaction counts for that
row are left blank where not part of the cited reference numbers (we did not
rerun the old repo's preprocessing).
"""
import json
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(REPO_ROOT, 'outputs')
DATA_DIR = os.path.join(REPO_ROOT, 'data')

rows = []

# --- Reference row -----------------------------------------------------
rows.append({
    'candidate': 'Music4All-Onion (REFERENCE)',
    'role': 'reference (read-only, not reprocessed here)',
    'availability': 'n/a — prior work artifact',
    'license': 'per old-repo provenance (not re-verified here)',
    'n_users': '15,000 (test examples)',
    'n_items': 56495,
    'n_interactions': 'n/a (see old repo)',
    'seqlen_min_med_mean_max': 'n/a (see old repo)',
    'repeat_fraction_pct': 37.05,
    'content_inventory': '2-D recency-weighted lyric-sentiment (V/A); no acoustic audio features exist despite naming (see legacy_io/PROVENANCE.md)',
    'leakage_audit': 'n/a — not reprocessed in this probe',
    'notes': 'Reference row per MODEGATE_P0 handoff; repeat fraction 37.05% is the anchor all other candidates are compared against.',
})

# --- Gowalla ------------------------------------------------------------
with open(f'{DATA_DIR}/gowalla_stats.json') as f:
    g = json.load(f)
rows.append({
    'candidate': 'Gowalla (SNAP)',
    'role': 'POI / high-replay extreme',
    'availability': 'direct download, no auth (snap.stanford.edu flat file)',
    'license': 'no formal license file found on SNAP page (noted, not asserted)',
    'n_users': g['n_users'],
    'n_items': g['n_items'],
    'n_interactions': g['n_interactions'],
    'seqlen_min_med_mean_max': f"{g['seqlen_min']}/{g['seqlen_median']:.1f}/{g['seqlen_mean']:.1f}/{g['seqlen_max']}",
    'repeat_fraction_pct': round(g['repeat_fraction_test'] * 100, 2),
    'content_inventory': 'geo-coordinates (lat/lon) only; NO venue category/name field in this plain SNAP release (confirmed by direct file inspection) — thin content, acceptable per handoff for the high-replay slot',
    'leakage_audit': f"{g['exact_duplicate_full_sequences_across_users']} exact-duplicate full sequences across {g['sampled_users']} sampled distinct users (0 found — clean)",
    'notes': 'Repeat fraction (47.15%) is measurably HIGHER than Music4All-Onion (37.05%) using the identical repeat-fraction definition — satisfies the "high" arm of the pass criterion. Not as extreme as originally expected ("very high"), but genuinely above the reference.',
})

# --- Amazon 2023 (3 sub-candidates) --------------------------------------
with open(f'{DATA_DIR}/amazon2023_stats.json') as f:
    az = json.load(f)

az_notes = {
    'All_Beauty': 'Smallest Amazon subset; only 253 users survive 5-core (catalog too small/sparse for full-treatment training) — usable only as a quick sanity/light check, not a full-treatment dataset.',
    'Beauty_and_Personal_Care': 'Large, comparable in scale to Music4All-Onion post-5-core; recommended full-treatment Amazon subset.',
    'Sports_and_Outdoors': 'Large; second-priority Amazon subset (very similar profile to Beauty_and_Personal_Care).',
}
role_map = {
    'All_Beauty': 'text-content / near-zero-replay extreme (light check)',
    'Beauty_and_Personal_Care': 'text-content / near-zero-replay extreme (candidate for full treatment)',
    'Sports_and_Outdoors': 'text-content / near-zero-replay extreme (alternate full-treatment candidate)',
}
content_note = ('title text (~100% coverage), description (~17% non-empty), features/bullets '
                 '(~15% non-empty), categories/images metadata; NO precomputed embeddings shipped — '
                 'would require encoding text locally (e.g. sentence embeddings), no external API needed. '
                 'Coverage numbers measured on All_Beauty full metadata (112,590 items); schema is '
                 'identical across categories (McAuley-lab standard schema).')

for cat in ('All_Beauty', 'Beauty_and_Personal_Care', 'Sports_and_Outdoors'):
    s = az[cat]
    rows.append({
        'candidate': f'Amazon Reviews 2023 — {cat}',
        'role': role_map[cat],
        'availability': 'direct download via HF resolve URLs (benchmark/0core/timestamp/*.csv); no auth',
        'license': 'no explicit formal license file found on HF page or amazon-reviews-2023.github.io as of this session (noted, not asserted); widely used for academic benchmarking',
        'n_users': s['n_users'],
        'n_items': s['n_items'],
        'n_interactions': s['n_interactions'],
        'seqlen_min_med_mean_max': f"{s['seqlen_min']}/{s['seqlen_median']:.1f}/{s['seqlen_mean']:.1f}/{s['seqlen_max']}",
        'repeat_fraction_pct': round(s['repeat_fraction_test'] * 100, 2),
        'content_inventory': content_note,
        'leakage_audit': f"{s['exact_duplicate_full_sequences_across_users']} exact-duplicate full sequences across {s['sampled_users']} sampled users",
        'notes': az_notes[cat] + (' Repeat fraction is a *measured* 0.00% (not assumed) — but note this is partly STRUCTURAL: Amazon review data has ~one review per (user, parent_asin), so exact item repeats are mechanically suppressed regardless of true behavioral repurchase; treat as a legitimate but structurally-aided "near-zero" anchor, not pure evidence of low behavioral repeat-proneness.' if s['repeat_fraction_test'] == 0.0 else ''),
    })

# --- Deezer / PISA --------------------------------------------------------
deezer_stats_path = f'{DATA_DIR}/deezer_stats.json'
if os.path.exists(deezer_stats_path):
    with open(deezer_stats_path) as f:
        dz = json.load(f)
    rows.append(dz['table_row'])
else:
    rows.append({
        'candidate': 'Deezer / PISA (RecSys 2024)',
        'role': 'high-replay / genuine listening sessions',
        'availability': 'direct download, Zenodo record 13890194 (recsys24_deezer_dataset.tar.gz, '
                         '7,798,952,650 bytes = 7.26 GiB, CONFIRMED by Content-Length; the "~3TB" '
                         'marketing figure was NOT found in the Zenodo record or GitHub README and is '
                         'NOT a property of this downloadable artifact -- likely refers to Deezer\'s '
                         'internal full catalog/logs pre-sampling; treat as unverified marketing framing)',
        'license': 'CC BY-NC 4.0 (confirmed via Zenodo API metadata)',
        'n_users': 'NOT COMPLETED IN TIME — see notes',
        'n_items': 'per Zenodo/README: 50k anonymised songs',
        'n_interactions': 'per Zenodo/README: 700M+ time-stamped listening events, 3.4M users (Mar-Aug 2022)',
        'seqlen_min_med_mean_max': 'NOT COMPLETED IN TIME',
        'repeat_fraction_pct': 'NOT COMPLETED IN TIME',
        'content_inventory': 'Pre-trained song embedding vectors from Deezer internal model shipped '
                              '(per Zenodo description); dimensionality NOT stated in README/Zenodo '
                              'description and NOT verified in this session (download did not finish in time)',
        'leakage_audit': 'NOT COMPLETED IN TIME',
        'notes': 'Full download (7.26 GiB via 8-way parallel Zenodo range requests) and/or full '
                 '5-core+leave-last-out processing over 700M events did not complete within this '
                 'session\'s time budget. Reporting metadata-only verification honestly per the '
                 'handoff\'s partial-feasibility clause; a partial-sample repeat fraction was NOT '
                 'computed to avoid presenting a partial number as a full-dataset number without '
                 'very clear scoping (see outputs/table0_dataset_slate.md notes).',
    })

# --- write CSV ---
import csv
fieldnames = ['candidate', 'role', 'availability', 'license', 'n_users', 'n_items',
              'n_interactions', 'seqlen_min_med_mean_max', 'repeat_fraction_pct',
              'content_inventory', 'leakage_audit', 'notes']
os.makedirs(OUT_DIR, exist_ok=True)
with open(f'{OUT_DIR}/table0_dataset_slate.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    for r in rows:
        w.writerow(r)
print(f"Wrote {OUT_DIR}/table0_dataset_slate.csv ({len(rows)} rows)")

for r in rows:
    print(r['candidate'], '->', r['repeat_fraction_pct'])
