#!/usr/bin/env bash
# Rebuild feature tables, retrain, re-evaluate and run the tests.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m replyrank all
pytest -q
