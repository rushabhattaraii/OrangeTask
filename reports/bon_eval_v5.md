# Reranker evaluation (2026-12-17)

Reward model trained on 3000 preference pairs (policy v3).
Held-out pair accuracy: **0.781**

## Reward model weights

| feature | weight |
|---|---|
| length | 0.6025 |
| bullets | 0.0003 |
| overlap | 3.6565 |
| specifics | 0.1964 |
| hedges | -0.3453 |

## Best-of-n on policy v5 candidates (400 prompts)

| n | mean_reward | length_ratio |
|---|---|---|
| 1 | 3.902 | 1.0 |
| 2 | 4.813 | 1.164 |
| 4 | 5.477 | 1.349 |
| 8 | 6.13 | 1.588 |
| 16 | 6.765 | 1.886 |

## Notes

- Serving n = 16.
- Mean reward of the served reply should rise with n.
