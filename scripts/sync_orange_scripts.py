"""Check that the Python Script widgets in orange/reranker.ows hold the same code as orange/scripts/*.py.

Orange stores each widget's code inside the .ows; this keeps the reviewed .py files and the workflow
from drifting apart. Exit code 1 if they differ.
Usage: python scripts/sync_orange_scripts.py
"""
import ast
import base64
import pickle
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {"Feature builder": "feature_builder.py", "Best-of-n": "best_of_n.py"}


def widget_scripts(ows: Path) -> dict[str, str]:
    tree = ET.parse(ows)
    titles = {n.get("id"): n.get("title") for n in tree.iter("node")}
    out = {}
    for props in tree.iter("properties"):
        title = titles.get(props.get("node_id"))
        if title not in FILES:
            continue
        try:
            if props.get("format") == "literal":
                settings = ast.literal_eval(props.text)
            else:
                settings = pickle.loads(base64.b64decode(props.text))
        except Exception as exc:  # Orange-specific classes may be pickled in other widgets
            print(f"cannot read settings of {title}: {exc}", file=sys.stderr)
            continue
        out[title] = settings.get("scriptText", "")
    return out


def main() -> int:
    scripts = widget_scripts(ROOT / "orange/reranker.ows")
    bad = 0
    for title, fname in FILES.items():
        on_disk = (ROOT / "orange/scripts" / fname).read_text()
        same = scripts.get(title, "").strip() == on_disk.strip()
        print(f"{title:16s} {'in sync' if same else 'DIFFERS'}  ({fname})")
        bad += not same
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
