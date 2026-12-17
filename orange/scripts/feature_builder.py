# Feature builder: one row per reply -> one training row per preference pair
# (features of reply a minus features of reply b; class: was a preferred?)
import numpy as np
from Orange.data import Table, Domain, ContinuousVariable, DiscreteVariable, StringVariable
from Orange.data.pandas_compat import table_to_frame

FEATS = ["length", "bullets", "overlap", "specifics", "hedges"]

df = table_to_frame(in_data, include_metas=True)
a = df[df.side == "a"].set_index("pair_id")
b = df[df.side == "b"].set_index("pair_id").loc[a.index]
X = a[FEATS].to_numpy(float) - b[FEATS].to_numpy(float)
y = (a.chosen == "yes").to_numpy(int)

# add every pair the other way round too, so the model learns no side bias
X, y = np.vstack([X, -X]), np.concatenate([y, 1 - y])
ids = np.concatenate([a.index, a.index]).astype(object)[:, None]

domain = Domain([ContinuousVariable(f) for f in FEATS],
                DiscreteVariable("a_better", values=("no", "yes")),
                metas=[StringVariable("pair_id")])
out_data = Table.from_numpy(domain, X, y, metas=ids)
print(f"{len(a)} pairs -> {len(y)} training rows, features: {FEATS}")
