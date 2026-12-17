"""Readers and writers for the raw logs and the processed feature tables."""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from typing import Iterator

import pandas as pd


def _open(path: Path, mode: str = "rt"):
    path = Path(path)
    return gzip.open(path, mode) if path.suffix == ".gz" else open(path, mode.replace("t", "") or "r")


def read_jsonl(path) -> Iterator[dict]:
    with _open(path) as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: bad JSON ({exc})") from exc


def write_jsonl(path, rows) -> int:
    n = 0
    with _open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
            n += 1
    return n


def read_prompts(path) -> pd.DataFrame:
    return pd.DataFrame(read_jsonl(path)).set_index("prompt_id")


def read_pairs(path) -> pd.DataFrame:
    df = pd.DataFrame(read_jsonl(path))
    bad = ~df["preferred"].isin(["a", "b"])
    if bad.any():
        raise ValueError(f"{bad.sum()} pairs have a preferred value other than 'a'/'b'")
    return df


def read_candidates(path) -> pd.DataFrame:
    return pd.DataFrame(read_jsonl(path))


def read_qa_audit(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"prompt_id": str, "cand": int, "qa_score": float})
    if not df["qa_score"].between(1, 7).all():
        raise ValueError("qa_score must be on the 1..7 rubric scale")
    return df


def write_tab(df: pd.DataFrame, path, *, meta=(), target=None, discrete=()) -> None:
    """Write an Orange .tab file with the three-row header (names, types, flags).

    ``meta`` columns are kept but not used for modelling, ``target`` is the class column.
    """
    cols = list(df.columns)
    types, flags = [], []
    for c in cols:
        if c in discrete or not pd.api.types.is_numeric_dtype(df[c]):
            types.append("string" if (c in meta and c not in discrete) else "discrete")
        else:
            types.append("continuous")
        flags.append("meta" if c in meta else ("class" if c == target else ""))
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(cols)
        w.writerow(types)
        w.writerow(flags)
        for row in df.itertuples(index=False):
            w.writerow(row)
