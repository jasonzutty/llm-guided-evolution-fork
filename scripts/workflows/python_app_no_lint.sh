#!/usr/bin/env bash
# Compatibility entry point for older checkouts of the workflow.
set -euo pipefail
exec scripts/workflows/python_app.sh
