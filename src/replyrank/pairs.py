"""Preference pairs -> training rows for a Bradley-Terry reward model.

A pair (a, b) with "a preferred" becomes the row x_a - x_b with label 1. Every pair is also added the
other way round (x_b - x_a, label 0) so the model has no side bias and needs no intercept.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FEATURE_NAMES


def reply_table(pairs: pd.DataFrame, feats_a, feats_b, names=FEATURE_NAMES) -> pd.DataFrame:
    """One row per reply in a pair, the layout stored in data/processed/replies_pairs_v3.tab."""
    rows = []
    for (_, p), fa, fb in zip(pairs.iterrows(), feats_a, feats_b):
        for side, f in (("a", fa), ("b", fb)):
            rows.append({"pair_id": p["pair_id"], "side": side,
                         "chosen": "yes" if p["preferred"] == side else "no",
                         **dict(zip(names, f.vector(names)))})
    return pd.DataFrame(rows)


def difference_rows(replies: pd.DataFrame, names=FEATURE_NAMES, symmetric: bool = True):
    """From the one-row-per-reply table to (X, y) difference rows."""
    a = replies[replies["side"] == "a"].set_index("pair_id")
    b = replies[replies["side"] == "b"].set_index("pair_id").loc[a.index]
    xa, xb = a[list(names)].to_numpy(float), b[list(names)].to_numpy(float)
    y = (a["chosen"] == "yes").to_numpy(int)
    X = xa - xb
    if symmetric:
        X, y = np.vstack([X, -X]), np.concatenate([y, 1 - y])
    return X, y, a.index.to_numpy()


def split_by_pair(pair_ids, test_frac: float = 0.25, seed: int = 0):
    """Hold out whole pairs (never one orientation in train and the other in test)."""
    rng = np.random.default_rng(seed)
    ids = np.unique(pair_ids)
    test = set(rng.choice(ids, size=int(len(ids) * test_frac), replace=False))
    return np.array([p in test for p in pair_ids])
