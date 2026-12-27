# Amazon Beauty_and_Personal_Care — Content Probe

| method                       | subset   |      n |       HR@5 |      HR@10 |      HR@20 |   NDCG@10 | best_cfg                                   |
|:-----------------------------|:---------|-------:|-----------:|-----------:|-----------:|----------:|:-------------------------------------------|
| chance                       | OVERALL  | 729576 |   0.002408 |   0.004816 |   0.009632 |  nan      | nan                                        |
| popularity                   | OVERALL  | 729576 |   0.6402   |   0.8839   |   1.4347   |    0.5072 | nan                                        |
| popularity                   | REPEAT   |      0 | nan        | nan        | nan        |  nan      | nan                                        |
| popularity                   | NOVEL    | 729576 |   0.6402   |   0.8839   |   1.4347   |    0.5072 | nan                                        |
| content-kNN[minilm_PRIMARY]  | OVERALL  | 729576 |   0.321    |   0.5875   |   0.944    |    0.259  | nan                                        |
| content-kNN[minilm_PRIMARY]  | REPEAT   |      0 | nan        | nan        | nan        |  nan      | nan                                        |
| content-kNN[minilm_PRIMARY]  | NOVEL    | 729576 |   0.321    |   0.5875   |   0.944    |    0.259  | nan                                        |
| content-kNN[tfidf_SECONDARY] | OVERALL  | 729576 |   0.3773   |   0.7643   |   1.241    |    0.3117 | nan                                        |
| content-kNN[tfidf_SECONDARY] | REPEAT   |      0 | nan        | nan        | nan        |  nan      | nan                                        |
| content-kNN[tfidf_SECONDARY] | NOVEL    | 729576 |   0.3773   |   0.7643   |   1.241    |    0.3117 | nan                                        |
| sasrec_reference_not_tuned   | OVERALL  | 729576 |   0.1464   |   0.1571   |   0.2327   |    0.0711 | {"hidden": 128, "lr": 0.001, "seed": 1997} |
| sasrec_reference_not_tuned   | REPEAT   |      0 | nan        | nan        | nan        |  nan      | nan                                        |
| sasrec_reference_not_tuned   | NOVEL    | 729576 |   0.1464   |   0.1571   |   0.2327   |    0.0711 | {"hidden": 128, "lr": 0.001, "seed": 1997} |

## Region analysis (PRIMARY vs popularity)

| method         |   median_rank |   HR@50 |   HR@100 |   HR@500 |   HR@1000 |
|:---------------|--------------:|--------:|---------:|---------:|----------:|
| popularity     |         12962 |  2.6495 |   4.1827 |  11.2964 |   16.4655 |
| minilm_PRIMARY |         50421 |  1.5713 |   2.2464 |   4.9175 |    6.9414 |

Figure: `figX_amazon_content_vs_id.png`

## Pre-registered pass criteria

```json
{
  "sasrec_reference_available": true,
  "primary_HR10": 0.5875,
  "sasrec_reference_HR10": 0.1571,
  "ratio_primary_to_sasrec_HR10": 3.74,
  "pass_criterion_a_ge_30pct_of_sasrec": true,
  "primary_HR5": 0.321,
  "popularity_HR5": 0.6402,
  "ratio_primary_to_popularity_HR5": 0.5014,
  "bootstrap_p": 0.0,
  "ci95_lo_pp": -0.3413,
  "ci95_hi_pp": -0.2976,
  "pass_criterion_b_significant_and_5x_popularity": false,
  "PASS": false
}
```

**P2-AMZ verdict: FAIL**

Note: `sasrec_reference_not_tuned` is a reference config (single seed, coarse lr sweep), never a tuned baseline — see MODEGATE-P0X handoff §6.
