"""Best-of-n selection: sample n replies, serve the one with the highest reward."""
from __future__ import annotations

import numpy as np
import pandas as pd


def best_of_n(cands: pd.DataFrame, reward: np.ndarray, n: int, *, group="prompt_id", order="cand") -> pd.DataFrame:
    """Pick, for every prompt, the highest-reward reply among its first ``n`` candidates.

    Candidates are taken in sampling order (``cand`` 0, 1, 2 ...), exactly as the serving path draws
    them, so best-of-4 is always a subset of best-of-16. Ties go to the earlier candidate.
    """
    df = cands.assign(_reward=np.asarray(reward, float))
    df = df[df[order] < n]
    counts = df.groupby(group)[order].count()
    short = counts[counts < n]
    if len(short):
        raise ValueError(f"{len(short)} prompts have fewer than {n} candidates (e.g. {short.index[0]})")
    df = df.sort_values([group, "_reward", order], ascending=[True, False, True])
    return df.groupby(group, sort=True).head(1).rename(columns={"_reward": "reward"}).reset_index(drop=True)


def selection_curve(cands: pd.DataFrame, reward: np.ndarray, ns=(1, 2, 4, 8, 16)) -> dict[int, pd.DataFrame]:
    return {n: best_of_n(cands, reward, n) for n in ns}
