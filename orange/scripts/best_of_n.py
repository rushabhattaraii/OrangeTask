# Best-of-n: score every candidate reply with the reward model, serve the best of the first n
import numpy as np
from Orange.data.pandas_compat import table_to_frame

feats = [v.name for v in in_classifier.domain.attributes]
w = dict(zip(feats, in_classifier.coefficients[0]))
df = table_to_frame(in_data, include_metas=True)
df["reward"] = sum(df[f] * w[f] for f in feats)
df["row"] = np.arange(len(df))

base = df[df.cand == 0].set_index("prompt_id")
for n in (1, 4, 16):
    picks = (df[df.cand < n].sort_values(["prompt_id", "reward", "cand"], ascending=[True, False, True])
             .groupby("prompt_id").head(1).set_index("prompt_id"))
    print(f"best-of-{n:<2}  mean reward {picks.reward.mean():5.2f}   "
          f"length x{picks.length.mean() / base.length.mean():.2f}")

out_data = in_data[picks.row.to_numpy()]   # the replies served at n = 16
