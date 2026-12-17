# Architecture

```
ticket ──> assistant (policy v5) ──> n candidate replies ──> replyrank.serving.Reranker ──> reply sent
                                                           │
                                       features.extract ───┤  (text statistics, per candidate)
                                       RewardModel.reward ─┘  (w · x, linear)
```

## Offline loop

1. Support agents review pairs of replies to the same ticket and mark the better one
   (`data/raw/pref_pairs_*.jsonl.gz`).
2. `pipeline.build_features` turns every reply into the feature vector of `docs/feature_spec.md`
   and writes `data/processed/replies_pairs_v3.tab`.
3. The reward model is fitted on difference rows (`pairs.difference_rows`), either in Orange
   (`orange/reranker.ows`, Logistic Regression widget) or in batch (`python -m replyrank train`).
   Both use L2 regularisation with C = 1.
4. `selection.best_of_n` replays serving on sampled candidates to produce the best-of-n curve.
5. QA rates a random audit sample of candidates on the 1-7 rubric (`data/raw/qa_audit_*.csv`).

## Why a linear model on text statistics

Serving budget is tight (the reranker runs inside the reply path for every ticket) and the support
team wants to read the weights. A linear Bradley-Terry model on five features meets both: one dot product
per candidate, and each weight says how much one unit of a feature is worth.

## Modules

| Module | Purpose |
|---|---|
| `text_stats` | tokenisation and counting rules |
| `topics` | ticket topics and their keywords |
| `features` | `ReplyFeatures`, `extract`, `FEATURE_NAMES` |
| `pairs` | reply table, difference rows, pair-level split |
| `reward_model` | `RewardModel` fit / reward / save / load |
| `selection` | `best_of_n`, `selection_curve` |
| `metrics` | pair accuracy, win rate, length ratio, bootstrap CI |
| `pipeline` | batch steps used by the CLI |
| `serving` | `Reranker` used by the assistant |
