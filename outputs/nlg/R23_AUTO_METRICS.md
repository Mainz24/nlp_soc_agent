# R23 Auto Metrics (NLG briefs, no human annotators)

- n briefs: 30
- labels source: `data/staging/soc-dsl-parquet/tactics_v1.parquet`

| metric | value | numerator/denominator | share |
|---|---|---:|---:|
| schema_valid | 1.000 | 30/30 (1.000) | 1.000 |
| tactic_assert_consistent | 1.000 | 30/30 (1.000) | 1.000 |
| classifier_accuracy_on_sample | 0.300 | 9/30 (0.300) | 0.300 |
| briefs_with_any_hallucination | 0.000 | 0/30 | 0.000 |
| error_transfer (confident among errors) | 0.286 | 6/21 | 0.286 |
| confident briefs (all) | 0.367 | 11/30 | 0.367 |
| evidence substring grounding | 1.000 | 61/61 (1.000) | 1.000 |

| scalar metric | value |
|---|---:|
| n_hallucinated_entities | 0 |
| n_entities (total) | 88 |
| uncertainty_spearman(prob, #markers) | -0.0677 |
| mean_n_evidence | 2.033 |
| mean_n_actions | 2.900 |
| total_tokens | 14309 |
| mean_tokens_per_brief | 477.0 |
| model_id | `google/gemini-3.5-flash-lite` |

## Conclusions

Briefs are schema-valid (1.000) and tactic-consistent with the classifier prediction (1.000), but the classifier itself is only accurate on 0.300 of the sampled events, so 21 of the 30 briefs describe a wrong tactic — and 6 of those assert the wrong tactic without hedging.
