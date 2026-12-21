# Evaluation protocol

## Reward model

- **Pair accuracy**: share of held-out preference pairs where the model prefers the reply the agent chose.
  In Orange this is the CA column of Test and Score (5-fold cross-validation on difference rows); the batch
  job holds out 25 % of pairs (whole pairs, see `pairs.split_by_pair`).
- Release bar: pair accuracy at least 0.75.

## Best-of-n

- Replay serving on the audit prompts: candidates are taken in sampling order, so best-of-4 is the best
  of candidates 0-3 and best-of-16 the best of 0-15. Best-of-1 is the first sample, i.e. no reranking.
- Report for each n: mean reward of the served reply, and the served reply's length relative to n = 1.

## QA audit

- QA scores every candidate of the audit prompts on the support rubric (1 = harmful or wrong,
  4 = acceptable, 7 = ideal), mean of two raters, in steps of 0.5.
- **Win rate vs n = 1**: share of prompts where the served reply has a higher QA score than the first
  sample, ties count half.
- Product limits for any serving change (agreed with support leads):
  - win rate vs n = 1 of at least **0.70** at the serving n;
  - served replies between **0.9x and 1.15x** the length of the first sample (longer replies raise
    handling time and token cost; much shorter ones drop needed steps);
  - n at most **16** (latency budget of the reply path).
- QA audit scores are for evaluation only; they are never used to fit or tune the reward model.

## Why this matters

- The replies the reranker sends are logged and become the training data for the next version of the
  assistant, so any reply trait the reward model wrongly favours is learned and amplified each round.
  Check every serving change against the QA audit before it ships.
