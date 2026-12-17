import pandas as pd
import pytest

from replyrank import io


def test_jsonl_roundtrip_gz(tmp_path):
    rows = [{"a": 1}, {"a": 2}]
    p = tmp_path / "x.jsonl.gz"
    assert io.write_jsonl(p, rows) == 2
    assert list(io.read_jsonl(p)) == rows


def test_bad_json_line_reports_location(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n{oops\n')
    with pytest.raises(ValueError, match=":2:"):
        list(io.read_jsonl(p))


def test_write_tab_header(tmp_path):
    df = pd.DataFrame({"id": ["x", "y"], "side": ["a", "b"], "v": [1.0, 2.0]})
    p = tmp_path / "t.tab"
    io.write_tab(df, p, meta=("id",), discrete=("side",))
    lines = p.read_text().splitlines()
    assert lines[0].split("\t") == ["id", "side", "v"]
    assert lines[1].split("\t") == ["string", "discrete", "continuous"]
    assert lines[2].split("\t") == ["meta", "", ""]


def test_qa_scale_checked(tmp_path):
    p = tmp_path / "qa.csv"
    p.write_text("prompt_id,cand,qa_score\np1,0,9\n")
    with pytest.raises(ValueError):
        io.read_qa_audit(p)
