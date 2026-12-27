# Probe 0 scratch notes (not the deliverable — outputs/table0_dataset_slate.{csv,md} is)

## Amazon Reviews 2023
- HF repo `McAuley-Lab/Amazon-Reviews-2023` ships pre-extracted, no-text interaction
  csvs at `benchmark/0core/timestamp/<Category>.{train,valid,test}.csv`
  (user_id, parent_asin, rating, timestamp) — used these instead of the full
  review-text JSONL (11.0 GB for Beauty_and_Personal_Care vs ~1.27 GB combined
  csvs) or `datasets.load_dataset(..., trust_remote_code=True)` (not attempted;
  the raw parquet/csv route was simpler and faster given datasets==3.0.1).
- Concatenated the 0core train+valid+test files per category to recover each
  user's full raw chronological interaction stream, then re-ran OUR OWN 5-core
  + leave-last-out construction (see common.py) so repeat-fraction is directly
  comparable across candidates.
- License: no explicit formal license file found on HF page or
  amazon-reviews-2023.github.io as of this session. Widely used for academic
  benchmarking; treat as ambiguous, not asserted.
- Item content: title (~100% coverage), description (~17% non-empty),
  features (~15% non-empty, bullet list), categories field empty for
  All_Beauty (main_category used instead), images (urls), no precomputed
  embeddings shipped -- would need to encode text yourself (e.g. sentence
  embeddings) -- no external API required, feasible with local models.

## Deezer / PISA (RecSys 2024)
- Zenodo record 13890194, single file recsys24_deezer_dataset.tar.gz,
  Content-Length = 7,798,952,650 bytes = 7.26 GiB (confirms the "7.8GB
  compressed" figure; the "~3TB" figure from marketing was NOT found in the
  Zenodo record description or GitHub README -- likely refers to Deezer's full
  internal catalog/logs pre-anonymization/pre-sampling, not this release --
  treat the 3TB figure as unverified marketing framing, not a property of the
  downloadable artifact).
- License: CC BY-NC 4.0 (confirmed via Zenodo API metadata).
- Per Zenodo description + GitHub README: 700M+ time-stamped listening events,
  3.4M anonymised users, 50k anonymised songs (March-August 2022), pre-trained
  song embedding vectors from Deezer's internal model (dimensionality not
  stated in README/Zenodo description -- to be confirmed by inspecting the
  actual parquet schema once downloaded).
- Zenodo single-stream curl was slow/unstable (~200KB/s, died after ~30MB).
  Switched to an 8-way parallel byte-range curl downloader (Zenodo confirmed
  to support HTTP Range / 206 Partial Content) -- see
  data/deezer_pisa_raw/parallel_download.sh. Aggregate throughput ~7-8MB/s.

## Gowalla (SNAP)
- Direct flat-file download, no auth. File: loc-gowalla_totalCheckins.txt.gz
  (105MB compressed, 395MB decompressed, matches SNAP's stated file).
- Columns confirmed by inspection: user_id, timestamp (ISO8601 UTC), lat, lon,
  location_id. NO venue category/name file exists in the plain SNAP release
  (confirmed via direct file inspection + SNAP page check) -- content for this
  candidate really is geo-coordinates only, as flagged in the handoff.
- No license stated on the SNAP page (confirmed via WebFetch of the page).
- Foursquare NYC/Tokyo (TSMC2014) secondary check SKIPPED: Gowalla alone
  cleared a measurable, comparably-processed repeat fraction (47.15%) well
  above Music4All-Onion's 37.05%, satisfying the "one high, one low" pass
  criterion pairing with Amazon; the Google-Drive-only distribution for
  Foursquare (gdown/cookie handling) was not worth the time given one working
  POI candidate suffices per the handoff.
