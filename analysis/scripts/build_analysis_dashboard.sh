#!/bin/bash
#SBATCH --job-name=analysis_dashboard
#SBATCH -N1 --ntasks-per-node=4
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=analysis_dashboard-%j.out
#SBATCH -C intel

set -euo pipefail

# The first three arguments preserve the existing Slurm submission interface.
output_dir=${1:-analysis/results/analysis}
input_log_dir=${2:-run_job_outputs}
input_target_dir=${3:-titanic_islands_run2}

if [ "$#" -lt 3 ]; then
    set -- --problem titanic
else
    shift 3
fi

uv run --locked python analysis/scripts/run_analysis.py \
    --output-dir "$output_dir" --logs "$input_log_dir" --input "$input_target_dir" "$@"
