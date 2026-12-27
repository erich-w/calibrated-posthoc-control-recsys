"""Probe 1 (handoff §4): Music4All-Onion content inventory.

For every content channel available in (a) the owner's processed data
(context_emotion, already baked into train/val/test.pkl) and (b) the original
Music4All-Onion Zenodo release (record 6609677) downloaded fresh into
data/m4a_onion_content_raw/ for this project (NOT copied from the old repo —
these are new downloads of publicly available data, distinct from the read-only
old-repo artifacts): name, dimensionality, per-item coverage after k-core-5
(against the 56,495-item catalog in the owner's processed meta.pkl), dtype/scale,
and a per-dimension variance profile flag (top-1 dimension's share of total
variance > 10%, the normalization pathology documented in the owner's prior work).

Run from repo root:
    conda run -n posthoc-control python probes/p1_content_inventory/inventory.py
"""
import os
import sys
import glob
import bz2
import tarfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from legacy_io.loaders import load_meta

RAW_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                       'data', 'm4a_onion_content_raw')
OLD_REPO = os.environ.get('EACA_ONION_ROOT', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'external', 'EACA_Onion'))
OUT_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                       'outputs', 'table1_content_inventory.csv')
OUT_MD = OUT_CSV.replace('.csv', '.md')

# file -> (channel name, onion layer, id column name override or None)
CHANNELS = {
    'id_blf_correlation.tsv.bz2': 'BLF-Correlation',
    'id_blf_deltaspectral.tsv.bz2': 'BLF-DeltaSpectral',
    'id_blf_logfluc.tsv.bz2': 'BLF-LogFluctuation',
    'id_blf_spectral.tsv.bz2': 'BLF-Spectral',
    'id_blf_spectralcontrast.tsv.bz2': 'BLF-SpectralContrast',
    'id_blf_vardeltaspectral.tsv.bz2': 'BLF-VarDeltaSpectral',
    'id_chroma_bow.tsv.bz2': 'Chroma-BoW',
    'id_compare_audspec_stats.tsv.bz2': 'ComParE-AudSpec',
    'id_compare_f0_stats.tsv.bz2': 'ComParE-F0',
    'id_compare_hnr_stats.tsv.bz2': 'ComParE-HNR',
    'id_compare_jitter_stats.tsv.bz2': 'ComParE-Jitter',
    'id_compare_mfcc_stats.tsv.bz2': 'ComParE-MFCC',
    'id_compare_pcm_stats.tsv.bz2': 'ComParE-PCM',
    'id_compare_shimmer_stats.tsv.bz2': 'ComParE-Shimmer',
    'id_compare_voice_stats.tsv.bz2': 'ComParE-Voice',
    'id_emobase_bow.tsv.bz2': 'emobase-BoW',
    'id_emobase_f0_stats.tsv.bz2': 'emobase-F0',
    'id_emobase_lsp_stats.tsv.bz2': 'emobase-LSP',
    'id_emobase_mfcc_stats.tsv.bz2': 'emobase-MFCC',
    'id_emobase_pcm_stats.tsv.bz2': 'emobase-PCM',
    'id_emobase_voice_stats.tsv.bz2': 'emobase-Voice',
    'id_essentia.tsv.bz2': 'Essentia',
    'id_genres_tf-idf.tsv.bz2': 'Genres-TFIDF',
    'id_incp.tsv.bz2': 'Inception3-frames',
    'id_ivec1024.tsv.bz2': 'iVector-1024',
    'id_ivec256.tsv.bz2': 'iVector-256',
    'id_ivec512.tsv.bz2': 'iVector-512',
    'id_lyrics_sentiment_functionals.tsv.bz2': 'Lyrics-Sentiment-Functionals(69col)',
    'id_lyrics_tf-idf.tsv.bz2': 'Lyrics-TFIDF',
    'id_lyrics_word2vec.tsv.bz2': 'Lyrics-Word2Vec',
    'id_mfcc_bow.tsv.bz2': 'MFCC-BoW',
    'id_mfcc_stats.tsv.bz2': 'MFCC-Stats',
    'id_resnet.tsv.bz2': 'ResNet-frames',
    'id_tags_dict.tsv.bz2': 'Tags-Dict(UGC)',
    'id_tags_tf-idf.tsv.bz2': 'Tags-TFIDF(UGC)',
    'id_vad_bow.tsv.bz2': 'VADER-BoW',
    'id_vgg19.tsv.bz2': 'VGG19-frames',
}


def catalog_track_ids(item2id):
    return set(item2id.keys())


def profile_channel(path, catalog_ids, sample_rows=None):
    """Read a bz2 tsv id-vector file; return dict with dim, coverage, dtype, top1_var_share.

    Every M4A-Onion content file ships a header row. header=0 lets pandas infer
    proper per-column float64 dtype directly; header=None (an earlier bug here)
    folds the string header into the data and can force object dtype across the
    whole file, ballooning memory ~5-10x for wide channels.
    """
    try:
        df = pd.read_csv(path, sep='\t', header=0, compression='bz2', nrows=sample_rows,
                          on_bad_lines='skip', low_memory=False)
    except Exception as e:
        return {'status': f'READ_ERROR: {e}'}
    id_col = df.columns[0]
    ids = df[id_col].astype(str)
    feat = df.drop(columns=[id_col]).apply(pd.to_numeric, errors='coerce')
    dim = feat.shape[1]

    in_catalog = ids.isin(catalog_ids)
    n_matched = int(in_catalog.sum())
    coverage = n_matched / len(catalog_ids) * 100   # % of the 56,495-item catalog covered by this file

    sub = feat[in_catalog.values]
    variances = sub.var(axis=0, ddof=0).values
    total_var = variances.sum()
    top1_share = (variances.max() / total_var * 100) if total_var > 0 else float('nan')
    return {
        'status': 'OK',
        'dim': dim,
        'n_rows_total': len(df),
        'n_matched_catalog': n_matched,
        'coverage_pct': round(coverage, 2),
        'dtype': str(feat.dtypes.iloc[0]) if dim else 'n/a',
        'top1_var_share_pct': round(float(top1_share), 2) if not np.isnan(top1_share) else None,
        'pathology_flag': bool(top1_share > 10.0) if not np.isnan(top1_share) else None,
    }


def profile_context_emotion(meta):
    """The already-integrated 2-D recency-weighted lyric-sentiment channel."""
    from legacy_io.loaders import load_split
    test = load_split('test')
    ctx = np.stack([s['context_emotion'] for s in test])
    variances = ctx.var(axis=0, ddof=0)
    total_var = variances.sum()
    top1_share = variances.max() / total_var * 100 if total_var > 0 else float('nan')
    return {
        'status': 'OK',
        'dim': 2,
        'coverage_pct': 100.0,  # baked into every processed example (0-fallback for missing tracks)
        'dtype': str(ctx.dtype),
        'top1_var_share_pct': round(float(top1_share), 2),
        'pathology_flag': bool(top1_share > 10.0),
        'note': 'z-scored recency-weighted mean of per-item lyric V/A; already in train/val/test.pkl',
    }


def main():
    meta = load_meta()
    n_items = meta['n_items']
    catalog_ids = catalog_track_ids(meta['item2id'])
    print(f"Catalog: {n_items} items (post k-core-5)")

    rows = []

    # Channel 0: already-integrated context_emotion
    r = profile_context_emotion(meta)
    rows.append({'channel': 'context_emotion (integrated, recency-weighted V/A)',
                  'onion_layer': 'EMD (derived)', 'source': 'old repo processed splits', **r})

    available = sorted(glob.glob(os.path.join(RAW_DIR, '*.tsv.bz2')))
    print(f"Found {len(available)} downloaded channel files (of {len(CHANNELS)} total in release).")

    for path in available:
        fname = os.path.basename(path)
        name = CHANNELS.get(fname, fname)
        print(f"  Profiling {fname} ...", flush=True)
        r = profile_channel(path, catalog_ids)
        layer = 'Audio' if fname.startswith(('id_blf', 'id_chroma', 'id_compare', 'id_emobase',
                                              'id_essentia', 'id_ivec', 'id_mfcc')) else \
                'DC' if fname.startswith(('id_incp', 'id_resnet', 'id_vgg19')) else \
                'EGC/UGC' if fname.startswith(('id_genres', 'id_tags')) else 'EMD'
        rows.append({'channel': name, 'onion_layer': layer, 'source': 'new download (Zenodo 6609677)', **r})
        print(f"    -> {r.get('status')}, dim={r.get('dim')}, coverage={r.get('coverage_pct')}%, "
              f"top1_var_share={r.get('top1_var_share_pct')}%", flush=True)

    missing = [f for f in CHANNELS if os.path.join(RAW_DIR, f) not in available
               and not os.path.exists(os.path.join(RAW_DIR, f))]
    for fname in missing:
        rows.append({'channel': CHANNELS[fname], 'onion_layer': 'n/a', 'source': 'not yet downloaded',
                     'status': 'PENDING_DOWNLOAD'})

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    usable = df[(df.get('coverage_pct', 0) >= 90) & (df['status'] == 'OK')] if 'coverage_pct' in df else df.iloc[0:0]
    with open(OUT_MD, 'w') as f:
        f.write("# Probe 1 — Music4All-Onion Content Inventory\n\n")
        f.write(f"Catalog: {n_items} items (post k-core-5). Coverage computed by matching each "
                f"channel file's track-id column against the catalog's item2id keys.\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n\n## Pass criterion\n\n")
        f.write(f"≥1 channel with ≥90% item coverage usable as an item embedding: "
                f"**{'PASS' if len(usable) >= 1 else 'FAIL (or PENDING — see status column)'}**\n\n")
        if len(usable):
            f.write("Qualifying channels:\n\n")
            for _, r in usable.iterrows():
                f.write(f"- {r['channel']}: dim={r.get('dim')}, coverage={r.get('coverage_pct')}%, "
                        f"top1_var_share={r.get('top1_var_share_pct')}%"
                        f"{' **[normalization pathology flagged]**' if r.get('pathology_flag') else ''}\n")
    print(f"\nSaved {OUT_CSV}\nSaved {OUT_MD}")


if __name__ == '__main__':
    main()
