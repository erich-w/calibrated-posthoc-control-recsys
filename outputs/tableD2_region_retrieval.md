# D2 — Region-Level Retrieval Check (Music4All-Onion, novel slice)

| method                                                 |   median_rank |   iqr_lo |   iqr_hi |   HR@50 |   HR@100 |   HR@500 |   HR@1000 |
|:-------------------------------------------------------|--------------:|---------:|---------:|--------:|---------:|---------:|----------:|
| popularity                                             |          7886 |   2052   |  20515   |  1.8215 |   3.2299 |  10.5369 |   16.4037 |
| ivec256                                                |         13653 |   3619.5 |  29221.5 |  2.6686 |   3.717  |   8.4507 |   12.5384 |
| blf_spectral                                           |         13862 |   4641.5 |  29052   |  1.2284 |   1.9274 |   5.6232 |    8.7155 |
| lyrics_tfidf                                           |         18370 |   6778.5 |  33788   |  0.5189 |   0.8578 |   3.0499 |    5.0725 |
| genres_tfidf                                           |          4353 |    804   |  14451   |  5.2314 |   8.3024 |  19.4324 |   27.7348 |
| chroma_bow                                             |         17617 |   6602.5 |  33231   |  0.7413 |   1.0696 |   3.6217 |    6.1527 |
| concat[ivec256+blf_spectral+lyrics_tfidf+genres_tfidf] |         11217 |   3094.5 |  26259   |  2.8593 |   4.1195 |   9.3614 |   13.4703 |

## Pre-registered pass verdict

```json
{
  "best_channel": "genres_tfidf",
  "median_rank_cutoff_top2pct": 1130,
  "best_median_rank": 4353.0,
  "popularity_median_rank": 7886.0,
  "pass_median_criterion": false,
  "best_HR500": 19.4324,
  "popularity_HR500": 10.5369,
  "pass_hr500_criterion": false,
  "PASS": false,
  "note": "D2 verdict computed and reported per pre-registered criteria. Per explicit user instruction this session, NO FDSA-lite / Probe 3 run is triggered by this result -- the \"Consequence (binding)\" action from the handoff is deferred, not executed. See DECISION2.md."
}
```

**D2 verdict: FAIL**

**No action taken on this verdict in this session** — FDSA-lite (Probe 3) is explicitly deferred per direct user instruction, regardless of PASS/FAIL. See `DECISION2.md`.

Figure: `figX_region_cdf_m4a.png`
