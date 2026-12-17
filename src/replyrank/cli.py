"""Command line: ``python -m replyrank <command>``."""
from __future__ import annotations

import argparse
import logging
import sys

from . import config, pipeline


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="replyrank", description="Reward-model reranker for support replies")
    ap.add_argument("--config", default=str(config.ROOT / "configs/reranker.toml"))
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-features", help="raw logs -> data/processed/*.tab")
    sub.add_parser("train", help="fit the reward model on the v3 preference pairs")
    sub.add_parser("evaluate", help="train, then best-of-n curve on the v5 candidates")
    sub.add_parser("all", help="build-features + evaluate")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")

    cfg = config.load(args.config)
    if args.cmd in ("build-features", "all"):
        for name, path in pipeline.build_features(cfg).items():
            print(f"{name}: {path.relative_to(config.ROOT)}")
    if args.cmd in ("train", "evaluate", "all"):
        model, acc, n_pairs = pipeline.train(cfg)
        print(f"pair accuracy {acc:.3f}  weights {model.coefficients()}")
        if args.cmd != "train":
            out = pipeline.evaluate(cfg, model, acc, n_pairs)
            print(f"report: {out.relative_to(config.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
