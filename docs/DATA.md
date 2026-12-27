# Data

No dataset file is redistributed here. Per-item labels built from the datasets are left out as
well. Check each dataset's current terms before downloading or sharing anything derived from it.

## Music4All-Onion

1. Download from Zenodo, <https://doi.org/10.5281/zenodo.6609036>. The control experiments need
   `userid_trackid_timestamp.tsv.bz2`, `id_lyrics_sentiment_functionals.tsv.bz2` and
   `id_genres_tf-idf.tsv.bz2`. The preliminary content probes use further `id_*.tsv.bz2` files.
2. Put `id_genres_tf-idf.tsv.bz2` (still compressed) in `data/m4a_onion_content_raw/`.
3. Decompress the other two into `external/EACA_Onion/datasets/data/M4AOnion_raw/` and build the
   splits from inside `external/EACA_Onion`:

   ```bash
   python ../../legacy_io/preprocess_m4a_onion.py --data_dir datasets/data/M4AOnion_raw/
   ```

   This writes `train.pkl`, `val.pkl`, `test.pkl` and `meta.pkl` to
   `external/EACA_Onion/datasets/data/M4AOnion/`. To keep them elsewhere, set `EACA_ONION_ROOT`.
4. The valence-arousal lookup `data/m4a_onion_va_by_itemid.npy` is an array of shape
   `(n_items + 1, 2)`. Row 0 is padding; row `item2id[track] + 1` holds the track's `V_mean` and
   `A_mean`. SHA-256 hashes of the original files are in `legacy_io/PROVENANCE.md`.

Expected: 56,495 items, 15,000 validation and 15,000 test examples, 37.05% repeat fraction.

## Amazon Reviews 2023, Beauty and Personal Care

Source: <https://amazon-reviews-2023.github.io/>. Place the reviews and metadata under
`data/amazon2023_raw/`, then run `probes/p2_amazon/preprocess.py`.

Expected: 729,576 users, 207,649 items, 6,624,441 interactions.

## Steam

Source: <https://cseweb.ucsd.edu/~jmcauley/datasets.html>. Place `steam_reviews.json.gz` and
`steam_games.json.gz` in `data/steam_raw/`, then run `control_t3/stage2_steam/sd0_preprocess.py`
and `sd0_attribute_inventory.py`. The SHA-256 of the reviews file used is in
`control_t3/outputs/sd0_preprocess_results.json`.

Expected: 281,210 users, 11,961 items, 3,484,688 interactions.
