import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def small_candidates():
    """3 prompts x 4 candidates with known features."""
    rows = []
    for p in range(3):
        for c in range(4):
            rows.append({"prompt_id": f"p{p}", "cand": c, "length": 1.0 + c, "bullets": c, "overlap": 0.5,
                         "specifics": 1, "hedges": 0})
    return pd.DataFrame(rows)
