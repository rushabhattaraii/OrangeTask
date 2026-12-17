"""Project configuration (configs/*.toml)."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    prompts: Path = ROOT / "data/raw/prompts.jsonl"
    pairs: Path = ROOT / "data/raw/pref_pairs_v3.jsonl.gz"
    candidates: Path = ROOT / "data/raw/candidates_v5.jsonl.gz"
    qa_audit: Path = ROOT / "data/raw/qa_audit_v5.csv"
    processed: Path = ROOT / "data/processed"
    models: Path = ROOT / "models"
    reports: Path = ROOT / "reports"


@dataclass(frozen=True)
class RerankerConfig:
    features: tuple[str, ...] = ("length", "bullets", "overlap", "specifics", "hedges")
    C: float = 1.0
    n_serving: int = 16
    curve_ns: tuple[int, ...] = (1, 2, 4, 8, 16)
    test_frac: float = 0.25
    seed: int = 0
    paths: Paths = field(default_factory=Paths)


def load(path: str | Path = ROOT / "configs/reranker.toml") -> RerankerConfig:
    data = tomllib.loads(Path(path).read_text())
    rm, serving, ev = data.get("reward_model", {}), data.get("serving", {}), data.get("evaluation", {})
    return RerankerConfig(
        features=tuple(rm.get("features", RerankerConfig.features)),
        C=float(rm.get("C", 1.0)),
        n_serving=int(serving.get("n", 16)),
        curve_ns=tuple(ev.get("curve_ns", (1, 2, 4, 8, 16))),
        test_frac=float(ev.get("test_frac", 0.25)),
        seed=int(ev.get("seed", 0)),
    )
