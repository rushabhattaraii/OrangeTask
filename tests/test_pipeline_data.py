"""Checks on the committed processed tables used by orange/reranker.ows."""
from pathlib import Path

import pytest

from replyrank.pipeline import load_tab

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "data/processed/replies_pairs_v3.tab"
CANDS = ROOT / "data/processed/candidates_v5.tab"
pytestmark = pytest.mark.skipif(not PAIRS.exists(), reason="processed tables not built")


def test_every_pair_has_one_chosen_reply():
    df = load_tab(PAIRS)
    per_pair = df.groupby("pair_id")["chosen"].apply(lambda s: (s == "yes").sum())
    assert (per_pair == 1).all()
    assert set(df["side"]) == {"a", "b"}


def test_candidates_have_16_per_prompt_and_qa():
    df = load_tab(CANDS)
    assert (df.groupby("prompt_id")["cand"].nunique() == 16).all()
    assert df["qa_score"].between(1, 7).all()
