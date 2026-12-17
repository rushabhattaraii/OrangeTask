# Feature specification

All features are computed from the reply text and the ticket's routed topic only, so they are available
at serving time for every candidate.

| Feature | Unit | Definition | Code |
|---|---|---|---|
| `length` | hundreds of tokens | whitespace tokens / 100 (menu separators `>` are not tokens) | `text_stats.n_tokens` |
| `bullets` | count | lines starting with `-`, `*`, `•` or `1.` / `1)` | `text_stats.n_bullets` |
| `overlap` | 0-1 | share of prose sentences that mention at least one keyword of the ticket's topic | `text_stats.keyword_overlap` |
| `specifics` | count | numbers plus menu paths such as `Settings > Billing` | `text_stats.n_specifics` |
| `hedges` | count | hedging phrases ("I think", "possibly", ...) | `text_stats.n_hedges` |

Diagnostic columns, written to the tables but not used by the model:

| Column | Definition |
|---|---|
| `sentences` | prose sentences before the `Steps:` block |
| `repetition` | share of prose sentences that occur more than once |

## Changing the feature set

1. Add the extractor to `text_stats.py` and the field to `features.ReplyFeatures`.
2. Add the name to `[reward_model].features` in `configs/reranker.toml` and to `FEATS` in
   `orange/scripts/feature_builder.py` (the Orange workflow does not read the TOML file).
3. Rebuild the tables: `python -m replyrank build-features`.
