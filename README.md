# replyrank

Best-of-n reranking for a customer-support assistant. For every ticket the assistant samples **n**
candidate replies; a small, feature-based **reward model** scores them and the highest-scoring reply is sent.

The reward model is a linear Bradley-Terry model trained on **preference pairs** (two replies to the same
ticket, and which one the reviewing support agent preferred). It is deliberately cheap: five text
statistics per reply and one dot product, so scoring 16 candidates adds well under a millisecond.

```
data/raw/            prompts, preference pairs (policy v3), candidates (policy v5), QA audit scores
data/processed/      feature tables used by the Orange workflow and the batch job (.tab)
src/replyrank/       library: features, pairs, reward model, best-of-n selection, metrics, serving
orange/reranker.ows  the team's Orange workflow (training, cross-validation, weights, best-of-n)
orange/scripts/      code of the workflow's Python Script widgets, kept in sync with the .ows
configs/             reranker.toml (features, regularisation, serving n)
docs/                architecture, feature spec, evaluation protocol, decision log
reports/             output of the last evaluation run
tests/               pytest suite
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m replyrank all        # rebuild feature tables, train, evaluate -> reports/bon_eval_v5.md
pytest
```

## Orange workflow

Open `orange/reranker.ows` in Orange 3.41 or newer. The two File widgets load the tables in
`data/processed/` relative to the workflow, so the repository can live anywhere.

| Widget | Role |
|---|---|
| Preference pairs v3 (File) | one row per reply in a preference pair |
| Feature builder (Python Script) | turns pairs into difference rows `x_a - x_b`, class `a_better` |
| Reward model (Logistic Regression) | Bradley-Terry fit; its weights are the reward |
| Test and Score | 5-fold cross-validated pair accuracy (CA) and AUC |
| Reward weights (Data Table) | the model's coefficients |
| Candidates v5 (File) | 16 sampled replies per audit prompt, with features and QA score |
| Best-of-n (Python Script) | scores candidates, serves the best of the first n, prints the curve |

## Data

| File | Rows | Notes |
|---|---|---|
| `prompts.jsonl` | 3,400 | ticket text and routed topic |
| `pref_pairs_v3.jsonl.gz` | 3,000 pairs | replies from policy v3, agent preference |
| `candidates_v5.jsonl.gz` | 6,400 | 400 audit prompts x 16 samples from policy v5 |
| `qa_audit_v5.csv` | 6,400 | QA rubric score 1-7 for every audit candidate (mean of two raters) |

See `docs/feature_spec.md` for the features and `docs/eval_protocol.md` for how releases are evaluated.
