"""STEER_SCALE_DUAL_PILOT_HANDOFF.md §3 Stage A1: primary-genre-per-item mapping.

No primary-genre label exists anywhere in the repo (confirmed by grep); this
derives ONE new mapping, once, and logs it, per the handoff's own instruction
("define the mapping once, log it"). Source: data/m4a_onion_content_raw/
id_genres_tf-idf.tsv.bz2 (685-column TF-IDF over Music4All genre tags,
109,269 raw rows, pre-k-core catalog) joined via item2id (0-indexed) from
EACA_Onion's M4AOnion/meta.pkl (read-only, 56,495-item post-k-core-5 catalog).

Rule: primary genre = argmax over the 685 TF-IDF columns for that item.
Items with an all-zero row (no genre tag at all) get bucket "__NULL__" and are
excluded from Stage A1/A2 conditioning targets (their target-conditioned token
is the NULL/dropout token, same as CFG dropout) but still appear in eval as
"no genre label" — reported separately, not silently folded into a real genre.

CPU-only, small data (109,269 x 685 floats ~= 600MB parsed transiently; never
persisted as one dense object beyond load, only the derived 56,495-length
argmax vector is cached). Output:
  outputs/pilotA_genre_map.json   -- item_id (0-indexed) -> genre name (or "__NULL__")
  outputs/pilotA_genre_map_meta.json -- genre vocab, per-genre item counts, coverage stats
"""
import os
import json
import bz2
import pickle
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OLD_REPO = os.environ.get('EACA_ONION_ROOT', os.path.join(REPO_ROOT, 'external', 'EACA_Onion'))
GENRE_TSV = os.path.join(REPO_ROOT, 'data/m4a_onion_content_raw/id_genres_tf-idf.tsv.bz2')
META_PKL = os.path.join(OLD_REPO, 'datasets/data/M4AOnion/meta.pkl')
OUT_MAP = os.path.join(REPO_ROOT, 'outputs/pilotA_genre_map.json')
OUT_META = os.path.join(REPO_ROOT, 'outputs/pilotA_genre_map_meta.json')
OUT_VOCAB = os.path.join(REPO_ROOT, 'outputs/pilotA_genre_vocab.json')

NULL_GENRE = '__NULL__'


def main():
    with open(META_PKL, 'rb') as f:
        meta = pickle.load(f)
    item2id = meta['item2id']  # zenodo track-id string -> 0-indexed int, len 56495
    n_items = meta['n_items']
    assert n_items == len(item2id)

    with bz2.open(GENRE_TSV, 'rt') as f:
        header = f.readline().rstrip('\n').split('\t')
        genre_names = header[1:]  # 685 genre column names
        assert len(genre_names) == 685, f"expected 685 genre cols, got {len(genre_names)}"

        # primary-genre id per catalog item, -1 = unseen/NULL until filled
        primary = np.full(n_items, -1, dtype=np.int32)
        max_val = np.zeros(n_items, dtype=np.float32)
        seen_raw_rows = 0
        matched_rows = 0

        for line in f:
            parts = line.rstrip('\n').split('\t')
            zid = parts[0]
            seen_raw_rows += 1
            iid = item2id.get(zid)
            if iid is None:
                continue  # item filtered out by k-core-5, not in our 56,495 catalog
            matched_rows += 1
            vals = np.asarray(parts[1:], dtype=np.float32)
            gi = int(np.argmax(vals))
            gv = float(vals[gi])
            if gv > 0.0:
                primary[iid] = gi
                max_val[iid] = gv
            # else: all-zero row for this item -> stays -1 (NULL)

    n_null = int((primary == -1).sum())
    n_labeled = n_items - n_null
    print(f"raw rows read: {seen_raw_rows}, matched to catalog: {matched_rows}, "
          f"catalog n_items: {n_items}, labeled: {n_labeled}, NULL: {n_null} "
          f"({100.0*n_null/n_items:.2f}%)")

    # id2item for output keys (0-indexed catalog id -> genre name)
    id2item_genre = {}
    for zid, iid in item2id.items():
        gi = int(primary[iid])
        id2item_genre[str(iid)] = genre_names[gi] if gi >= 0 else NULL_GENRE

    counts = {}
    for gi in primary:
        gi = int(gi)
        name = genre_names[gi] if gi >= 0 else NULL_GENRE
        counts[name] = counts.get(name, 0) + 1
    top20 = sorted(counts.items(), key=lambda kv: -kv[1])[:20]

    os.makedirs(os.path.dirname(OUT_MAP), exist_ok=True)
    with open(OUT_MAP, 'w') as f:
        json.dump(id2item_genre, f)
    # Stable conditioning-token vocab: index 0 = NULL/dropout token, 1..685 = genre
    # column order exactly as it appears in the source TSV header (deterministic,
    # independent of which genres happen to win an argmax).
    with open(OUT_VOCAB, 'w') as f:
        json.dump({'vocab': [NULL_GENRE] + genre_names, 'null_index': 0}, f, indent=2)
    with open(OUT_META, 'w') as f:
        json.dump({
            'source': GENRE_TSV,
            'rule': 'primary genre = argmax over 685 id_genres_tf-idf columns per item; '
                    'all-zero row -> NULL bucket (no genre tag)',
            'n_items_catalog': n_items,
            'n_raw_rows': seen_raw_rows,
            'n_matched_to_catalog': matched_rows,
            'n_labeled': n_labeled,
            'n_null': n_null,
            'null_frac': n_null / n_items,
            'n_distinct_genres_used': len(set(counts) - {NULL_GENRE}),
            'top20_genres_by_count': top20,
            'null_genre_token': NULL_GENRE,
        }, f, indent=2)
    print(f"Saved {OUT_MAP}\nSaved {OUT_META}")
    print("Top 20 genres by item count:")
    for name, c in top20:
        print(f"  {name!r}: {c}")


if __name__ == '__main__':
    main()
