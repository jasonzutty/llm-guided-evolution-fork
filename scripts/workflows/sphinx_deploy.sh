#!/usr/bin/env bash
set -euo pipefail

uv sync --locked --only-group docs --inexact --python 3.12
uv run --locked --only-group docs python scripts/workflows/check_docs.py
uv run --locked --only-group docs python -m sphinx -E -W --keep-going -b html docs/source docs/build/html

echo "Built docs at docs/build/html"
