import numpy as np
import pandas as pd

from replyrank import metrics


def test_win_rate_counts_ties_as_half():
    assert metrics.win_rate([2, 1, 3], [1, 1, 4]) == (1 + 0.5) / 3


def test_bootstrap_ci_contains_mean(rng):
    v = rng.normal(5, 1, 500)
    lo, hi = metrics.bootstrap_ci(v, n_boot=300)
    assert lo < v.mean() < hi


def test_length_ratio():
    base = pd.DataFrame({"length": [1.0, 1.0]})
    picks = pd.DataFrame({"length": [2.0, 1.0]})
    assert metrics.mean_length_ratio(picks, base) == 1.5


def test_summarize_curve_columns(small_candidates):
    from replyrank.selection import selection_curve
    curve = selection_curve(small_candidates, small_candidates["cand"].to_numpy(float), ns=(1, 4))
    out = metrics.summarize_curve(curve)
    assert out.columns.tolist() == ["n", "mean_reward", "length_ratio"]
    assert out.loc[out.n == 4, "length_ratio"].item() > 1
