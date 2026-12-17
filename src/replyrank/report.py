"""Markdown reports written by ``replyrank evaluate``."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd


def _table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def write_eval_report(path, *, coefficients: dict, pair_acc: float, curve: pd.DataFrame,
                      n_pairs: int, n_prompts: int, notes: list[str] | None = None) -> Path:
    path = Path(path)
    coef = pd.DataFrame({"feature": list(coefficients), "weight": list(coefficients.values())})
    body = [
        f"# Reranker evaluation ({date.today().isoformat()})",
        "",
        f"Reward model trained on {n_pairs} preference pairs (policy v3).",
        f"Held-out pair accuracy: **{pair_acc:.3f}**",
        "",
        "## Reward model weights",
        "",
        _table(coef),
        "",
        f"## Best-of-n on policy v5 candidates ({n_prompts} prompts)",
        "",
        _table(curve),
        "",
    ]
    if notes:
        body += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    path.write_text("\n".join(body))
    return path
