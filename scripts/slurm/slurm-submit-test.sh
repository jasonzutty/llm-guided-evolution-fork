#!/bin/bash
#SBATCH --job-name=llmge_ci
#SBATCH -t 8:00:00
#SBATCH -n 1
#SBATCH -N 1
#SBATCH --mem-per-gpu 16G
#SBATCH --gres=gpu:1
#SBATCH -C "H100|H200"
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err

set -euo pipefail

echo "==== SLURM JOB START ===="
hostname
date
echo "PWD: $(pwd)"

# Make sure the report directory exists in the repo checkout
mkdir -p tests/results

# CUDA / nvjitlink path
export LD_LIBRARY_PATH="$HOME/.conda/envs/llm_guided_env/lib/python3.12/site-packages/nvidia/nvjitlink/lib:${LD_LIBRARY_PATH:-}"

# Ensure uv is available
command -v uv >/dev/null 2>&1 || { echo "uv is not installed or not on PATH"; exit 1; }

# Sync dependencies from pyproject.toml / uv.lock
uv sync --locked

# Stream test output and write the JUnit report for the upload workflow.
LLMGE_AUTO_START_SERVER=0 uv run --locked python -m pytest tests/ --run-live --run-evaluation -v --capture=tee-sys --junitxml=tests/results/report.xml

echo "==== SLURM JOB END ===="
date