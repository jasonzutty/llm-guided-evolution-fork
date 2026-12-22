#!/usr/bin/env bash
set -euo pipefail

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv sync --locked
uv run --locked python scripts/workflows/check_docs.py
uv run --locked python -m sphinx -E -W --keep-going -b html docs/source docs/build/html

echo "Built docs at docs/build/html"
