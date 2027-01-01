#!/bin/bash
# Never apply this legacy cleanup to a caller's working directory.
set -eu
cd "$(dirname "$0")/.."
if [ "${1:-}" != "--confirm" ]; then
    echo "Legacy cleanup deletes local model, weight and result files. Review scripts/cleanup.sh before using --confirm." >&2
    exit 1
fi
rm -rf slurm-*.out
rm -rf 0
rm -rf sota/ExquisiteNetV2/models/*
rm -rf sota/ExquisiteNetV2/weight/*
rm -rf sota/Point-Transformers/models/llmge_models/*
rm -rf sota/Point-Transformers/results/*
rm -rf sota/ExquisiteNetV2/results/*
