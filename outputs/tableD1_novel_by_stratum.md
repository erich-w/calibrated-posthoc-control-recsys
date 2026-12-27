# D1 — Popularity-Stratified Novel-Slice Breakdown (Music4All-Onion)

## Stratum definition (catalog-wide, by TRAIN frequency)

| stratum   |   n_catalog_items |   n_novel_targets |   pct_novel_targets |
|:----------|------------------:|------------------:|--------------------:|
| HEAD      |               565 |              1081 |              11.448 |
| TORSO     |              5085 |              2976 |              31.515 |
| TAIL      |             50845 |              5386 |              57.037 |

## Per-stratum HR@5/HR@10 (novel slice only)

| stratum   | method                                                              |    n |    HR@5 |   HR@10 |
|:----------|:--------------------------------------------------------------------|-----:|--------:|--------:|
| HEAD      | popularity                                                          | 1081 |  2.2202 |  3.7928 |
| HEAD      | sasrec                                                              | 1081 | 11.9334 | 16.1887 |
| HEAD      | content-kNN[ivec256]                                                | 1081 |  0      |  0.37   |
| HEAD      | content-kNN[genres_tfidf]                                           | 1081 |  0.0925 |  0.0925 |
| HEAD      | content-kNN[blf_spectral]                                           | 1081 |  0.0925 |  0.185  |
| HEAD      | content-kNN[lyrics_tfidf]                                           | 1081 |  0      |  0      |
| HEAD      | content-kNN[chroma_bow]                                             | 1081 |  0.185  |  0.185  |
| HEAD      | content-kNN[concat[ivec256+blf_spectral+lyrics_tfidf+genres_tfidf]] | 1081 |  0      |  0      |
| TORSO     | popularity                                                          | 2976 |  0      |  0      |
| TORSO     | sasrec                                                              | 2976 | 19.6237 | 24.832  |
| TORSO     | content-kNN[ivec256]                                                | 2976 |  0.3024 |  0.7728 |
| TORSO     | content-kNN[genres_tfidf]                                           | 2976 |  0.336  |  0.7392 |
| TORSO     | content-kNN[blf_spectral]                                           | 2976 |  0.2688 |  0.336  |
| TORSO     | content-kNN[lyrics_tfidf]                                           | 2976 |  0.3024 |  0.3696 |
| TORSO     | content-kNN[chroma_bow]                                             | 2976 |  0.168  |  0.2352 |
| TORSO     | content-kNN[concat[ivec256+blf_spectral+lyrics_tfidf+genres_tfidf]] | 2976 |  0.336  |  0.672  |
| TAIL      | popularity                                                          | 5386 |  0      |  0      |
| TAIL      | sasrec                                                              | 5386 | 24.1367 | 27.163  |
| TAIL      | content-kNN[ivec256]                                                | 5386 |  0.7055 |  1.3554 |
| TAIL      | content-kNN[genres_tfidf]                                           | 5386 |  0.8912 |  2.0423 |
| TAIL      | content-kNN[blf_spectral]                                           | 5386 |  0.3899 |  0.5013 |
| TAIL      | content-kNN[lyrics_tfidf]                                           | 5386 |  0.0371 |  0.0928 |
| TAIL      | content-kNN[chroma_bow]                                             | 5386 |  0.1485 |  0.2042 |
| TAIL      | content-kNN[concat[ivec256+blf_spectral+lyrics_tfidf+genres_tfidf]] | 5386 |  0.5384 |  1.2254 |

## Interpretation (descriptive, no pass bar)

Neither of the handoff's two anticipated branches fits cleanly: SASRec HR@5 does NOT collapse on the tail here -- it actually *increases* monotonically across strata within the novel slice (HEAD 11.9334% -> TORSO 19.6237% -> TAIL 24.1367%), so there is no CF cold-start gap in the sense the literature assumes. Content also stays uniformly weak in absolute terms (best channel: HEAD 0.1850% -> TORSO 0.3360% -> TAIL 0.8912%, never clearing ~1%). The SASRec/content ratio does narrow toward the tail (HEAD 64.5x -> TORSO 58.4x -> TAIL 27.1x) -- a mild version of the literature's relative-narrowing pattern survives -- but it is swamped by both sides moving in the 'wrong' direction for the content-for-tail story: SASRec is getting *better*, not worse, and content's absolute gain from 64x-worse to 27x-worse is still practically useless (0.89% HR@5 at best). This is a stronger negative result than the handoff's 'no cold-start structure' branch: CF is *strongest* on the tail in this novel-slice breakdown, not data-starved there, and content never becomes actionable at any stratum. Tail share of novel targets = 57.04% (57% of the novel slice is exactly where CF needs content least).

Figure: `figD1_stratum_hr5.png`
