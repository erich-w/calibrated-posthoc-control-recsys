# Probe 2 — Content-kNN Novel-Slice Probe

| method                                                              | subset   |     n |    HR@5 |   HR@10 |   HR@20 |   NDCG@10 |   coverage_pct |   dim |
|:--------------------------------------------------------------------|:---------|------:|--------:|--------:|--------:|----------:|---------------:|------:|
| popularity                                                          | OVERALL  | 15000 |  0.2867 |  0.52   |  0.9667 |    0.2546 |         nan    |   nan |
| popularity                                                          | REPEAT   |  5557 |  0.3419 |  0.6658 |  1.2777 |    0.318  |         nan    |   nan |
| popularity                                                          | NOVEL    |  9443 |  0.2542 |  0.4342 |  0.7836 |    0.2173 |         nan    |   nan |
| SASRec (reference)                                                  | OVERALL  | 15000 | 34.3733 | 39.9    | 44.98   |   29.8261 |         nan    |   nan |
| SASRec (reference)                                                  | REPEAT   |  5557 | 56.5593 | 64.9271 | 71.7114 |   47.3669 |         nan    |   nan |
| SASRec (reference)                                                  | NOVEL    |  9443 | 21.3174 | 25.1721 | 29.2492 |   19.5036 |         nan    |   nan |
| content-kNN[ivec256]                                                | OVERALL  | 15000 | 12.26   | 14.38   | 16.1667 |   10.1199 |         100    |   100 |
| content-kNN[ivec256]                                                | REPEAT   |  5557 | 32.2476 | 37.0164 | 40.7774 |   26.5748 |         100    |   100 |
| content-kNN[ivec256]                                                | NOVEL    |  9443 |  0.4977 |  1.059  |  1.6838 |    0.4365 |         100    |   100 |
| content-kNN[blf_spectral]                                           | OVERALL  | 15000 |  4.3333 |  4.94   |  5.6933 |    3.9499 |          99.99 |   980 |
| content-kNN[blf_spectral]                                           | REPEAT   |  5557 | 11.1571 | 12.6327 | 14.1803 |   10.2797 |          99.99 |   980 |
| content-kNN[blf_spectral]                                           | NOVEL    |  9443 |  0.3177 |  0.413  |  0.6989 |    0.2249 |          99.99 |   980 |
| content-kNN[lyrics_tfidf]                                           | OVERALL  | 15000 | 11.68   | 13.38   | 14.9867 |    9.6211 |         100    |  1000 |
| content-kNN[lyrics_tfidf]                                           | REPEAT   |  5557 | 31.3299 | 35.8287 | 39.9856 |   25.8547 |         100    |  1000 |
| content-kNN[lyrics_tfidf]                                           | NOVEL    |  9443 |  0.1165 |  0.1694 |  0.2753 |    0.068  |         100    |  1000 |
| content-kNN[genres_tfidf]                                           | OVERALL  | 15000 |  2.5067 |  4.0267 |  6.1333 |    2.1647 |         100    |   685 |
| content-kNN[genres_tfidf]                                           | REPEAT   |  5557 |  5.7045 |  8.4758 | 12.2008 |    4.7971 |         100    |   685 |
| content-kNN[genres_tfidf]                                           | NOVEL    |  9443 |  0.6248 |  1.4085 |  2.5627 |    0.6156 |         100    |   685 |
| content-kNN[chroma_bow]                                             | OVERALL  | 15000 |  4.46   |  4.9    |  5.4533 |    4.1179 |         100    |   500 |
| content-kNN[chroma_bow]                                             | REPEAT   |  5557 | 11.7689 | 12.8667 | 14.0723 |   10.9118 |         100    |   500 |
| content-kNN[chroma_bow]                                             | NOVEL    |  9443 |  0.1588 |  0.2118 |  0.3812 |    0.1198 |         100    |   500 |
| content-kNN[concat[ivec256+blf_spectral+lyrics_tfidf+genres_tfidf]] | OVERALL  | 15000 | 10.32   | 11.92   | 13.8667 |    8.6499 |         nan    |  2765 |
| content-kNN[concat[ivec256+blf_spectral+lyrics_tfidf+genres_tfidf]] | REPEAT   |  5557 | 27.1549 | 30.628  | 34.803  |   22.7209 |         nan    |  2765 |
| content-kNN[concat[ivec256+blf_spectral+lyrics_tfidf+genres_tfidf]] | NOVEL    |  9443 |  0.413  |  0.9107 |  1.5461 |    0.3694 |         nan    |  2765 |
| popXcontent_blend[genres_tfidf]                                     | OVERALL  | 15000 |  2.14   |  3.4933 |  5.12   |    1.8501 |         nan    |   nan |
| popXcontent_blend[genres_tfidf]                                     | REPEAT   |  5557 |  4.3369 |  6.6223 |  9.1416 |    3.663  |         nan    |   nan |
| popXcontent_blend[genres_tfidf]                                     | NOVEL    |  9443 |  0.8472 |  1.652  |  2.7534 |    0.7832 |         nan    |   nan |

## Pre-registered significance test (best channel vs popularity, NOVEL HR@5)

```json
{
  "best_channel": "genres_tfidf",
  "novel_HR5_best_channel": 0.6248,
  "novel_HR5_popularity": 0.2542,
  "delta_pp": 0.3706,
  "ci95_lo_pp": 0.18,
  "ci95_hi_pp": 0.5613,
  "ci_excludes_0": true,
  "bootstrap_p": 0.0002,
  "pass_significance": true,
  "pass_absolute_5pp": false,
  "PASS": false
}
```

**PASS criterion (handoff §5): FAIL** (significant paired bootstrap AND >=5.0 absolute HR@5 on novel slice)
