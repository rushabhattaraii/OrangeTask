# Decision log

| # | Decision | Reason |
|---|---|---|
| 1 | Linear Bradley-Terry reward model on text statistics | fits the reply-path latency budget; weights are readable by the support team |
| 2 | Train on symmetric difference rows, no intercept needed | removes any a/b position bias from the labelling tool |
| 3 | Hold out whole pairs for pair accuracy | both orientations of a pair must land on the same side of the split |
| 4 | Serving n raised from 4 to 16 for policy v5 | mean reward of the served reply rose from 5.5 to 6.8 in the best-of-n replay |
| 5 | QA audit of 400 prompts x 16 candidates for v5 | first audit that rates every candidate, so any selection rule can be scored offline |
