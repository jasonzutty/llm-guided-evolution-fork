#!/usr/bin/env bash
# Run from the checkout root. Only dependency installation needs network access.
set -euo pipefail

uv sync --locked --only-group test --inexact --python 3.12
export UV_OFFLINE=1 HF_HUB_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
unset PYTEST_ADDOPTS LLMGE_AUTO_START_SERVER GEMINI_API_KEY HF_TOKEN HF_API_KEY

# Generated programs include deliberate syntax errors checked by the fixture tests.
uv run --locked --only-group test python -m flake8 src tests scripts sota \
    --exclude tests/fixtures --select E9,F63,F7,F82 --show-source --statistics
uv run --locked --only-group test python -m pytest -q
