"""Batch pipeline steps: raw logs -> feature tables -> reward model -> best-of-n evaluation."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import io, metrics, pairs, report, selection
from .config import RerankerConfig
from .features import EXTRA_FEATURES, FEATURE_NAMES, extract_many
from .reward_model import RewardModel

log = logging.getLogger(__name__)
ALL_FEATURES = FEATURE_NAMES + EXTRA_FEATURES


def build_features(cfg: RerankerConfig) -> dict[str, Path]:
    """Write the two Orange tables used by orange/reranker.ows."""
    p = cfg.paths
    p.processed.mkdir(parents=True, exist_ok=True)
    prompts = io.read_prompts(p.prompts)

    pr = io.read_pairs(p.pairs)
    topics = prompts.loc[pr["prompt_id"], "topic"].to_numpy()
    fa, fb = extract_many(pr["reply_a"], topics), extract_many(pr["reply_b"], topics)
    replies = pairs.reply_table(pr, fa, fb, names=ALL_FEATURES)
    out_pairs = p.processed / "replies_pairs_v3.tab"
    io.write_tab(replies, out_pairs, meta=("pair_id",), discrete=("side", "chosen"))
    log.info("wrote %s (%d rows)", out_pairs, len(replies))

    cands = io.read_candidates(p.candidates)
    cands["topic"] = prompts.loc[cands["prompt_id"], "topic"].to_numpy()
    fc = extract_many(cands["reply"], cands["topic"])
    for name in ALL_FEATURES:
        cands[name] = [getattr(f, name) for f in fc]
    qa = io.read_qa_audit(p.qa_audit)
    cands = cands.merge(qa, on=["prompt_id", "cand"], how="left", validate="one_to_one")
    table = cands[["prompt_id", "topic", "cand", *ALL_FEATURES, "qa_score"]]
    out_cands = p.processed / "candidates_v5.tab"
    io.write_tab(table, out_cands, meta=("prompt_id", "qa_score"), discrete=("topic",))
    log.info("wrote %s (%d rows)", out_cands, len(table))
    return {"pairs": out_pairs, "candidates": out_cands}


def load_tab(path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", skiprows=[1, 2])
    return df


def train(cfg: RerankerConfig):
    replies = load_tab(cfg.paths.processed / "replies_pairs_v3.tab")
    X, y, ids = pairs.difference_rows(replies, names=cfg.features)
    test = pairs.split_by_pair(np.concatenate([ids, ids]), cfg.test_frac, cfg.seed)
    model = RewardModel(names=cfg.features, C=cfg.C).fit(X[~test], y[~test])
    acc = metrics.pair_accuracy(model, X[test], y[test])
    cfg.paths.models.mkdir(exist_ok=True)
    model.save(cfg.paths.models / "reward_model.json")
    log.info("pair accuracy %.3f, weights %s", acc, model.coefficients())
    return model, acc, len(ids)


def evaluate(cfg: RerankerConfig, model: RewardModel, pair_acc: float, n_pairs: int) -> Path:
    cands = load_tab(cfg.paths.processed / "candidates_v5.tab")
    reward = model.reward(cands[list(model.names)].to_numpy(float))
    curve = metrics.summarize_curve(selection.selection_curve(cands, reward, cfg.curve_ns))
    cfg.paths.reports.mkdir(exist_ok=True)
    return report.write_eval_report(
        cfg.paths.reports / "bon_eval_v5.md", coefficients=model.coefficients(), pair_acc=pair_acc,
        curve=curve, n_pairs=n_pairs, n_prompts=cands["prompt_id"].nunique(),
        notes=[f"Serving n = {cfg.n_serving}.", "Mean reward of the served reply should rise with n."])
