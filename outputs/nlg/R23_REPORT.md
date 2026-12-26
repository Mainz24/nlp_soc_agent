# R23 Auto-Metrics Report (T39)

Automatic, human-free evaluation of the 30 R22 NLG incident briefs
(`outputs/nlg/incident_briefs.json`, schema `r22.v1`).

- Labels source: `data/staging/soc-dsl-parquet/tactics_v1.parquet` (`label_id` column,
  positional row index == `idx`).
- Full numbers: `outputs/nlg/r23_auto_metrics.json`; rendered table:
  `outputs/nlg/R23_AUTO_METRICS.md`.

## Key numbers

| metric | value |
|---|---:|
| n briefs | 30 |
| schema_valid | 30/30 (1.000) |
| tactic_assert_consistent (brief.tactic == predicted_tactic) | 30/30 (1.000) |
| classifier_accuracy_on_sample (predicted_label == y_true) | 9/30 (0.300) |
| briefs with any hallucinated entity | 0/30 (0.000) |
| n hallucinated entities (of 88 extracted) | 0 |
| evidence substring grounding | 61/61 (1.000) |
| mean_n_evidence / mean_n_actions | 2.03 / 2.90 |
| uncertainty_spearman(prob, #markers) | -0.068 (n=30) |
| error transfer: confident briefs among classifier errors | 6/21 (0.286) |
| confident briefs (all) | 11/30 (0.367) |
| total_tokens / mean per brief | 14309 / 477.0 |
| model | google/gemini-3.5-flash-lite |

## Conclusion for the article

Briefs are valid and faithful to the event text: the schema is valid (30/30), the
asserted tactic always matches the classifier prediction (30/30), evidence is fully
grounded (61/61 substrings), and no hallucinated entities were detected (0/88).
However, the underlying classifier is only correct on 30% of the sampled events, so
21 of the 30 briefs describe the *wrong* tactic, and 6 of those do so without hedging
(no uncertainty marker in the summary). The `prob`-to-hedging relationship is
essentially flat (Spearman -0.068), so the briefs do not currently soften their
claims on low-confidence predictions — the error of the classifier transfers into
confident-looking prose.
