# Render and inspect Slurm launchers

Start at the repository root after the [local checks](../../README.md). The generator reads the selected profile and the active problem configuration. These commands only render and inspect files.

```bash
uv run --locked python -m src.slurm
ls run_job_outputs/launchers
cat run_job_outputs/launchers/server.sh
cat run_job_outputs/launchers/island_controller.sbatch
```

Regenerate after moving the checkout or changing profiles. The default profile is [pace-ice.txt](pace-ice.txt). To select [ice-hammer.txt](ice-hammer.txt), run `LLMGE_CLUSTER=ice-hammer uv run --locked python -m src.slurm` instead. Generation overwrites `scripts/slurm/slurm_config.yaml` and four files in `run_job_outputs/launchers/`.

Both profiles write generation logs to `run_job_outputs/evolution/slurm-<job_id>.out` and evaluation logs to `run_job_outputs/evaluation/slurm-<job_id>.out`. The [job module](../../src/jobs.py) reads these files to check completion. Regenerate older Ice Hammer launchers before running with this layout.

| File | Purpose |
| --- | --- |
| `server.sh` | Start the separate inference server and optionally submit the controller |
| `island_controller.sbatch` | Coordinate islands and migration |
| `run.sh` | Launch the evolution runner |
| `mixt.sh` | Legacy crossover example. It needs parent files and passes `--bit`, which the current crossover parser rejects |

Check the account, constraints, wall time, paths and GPU memory against the allocation. The PACE-ICE server profile requests two H200 GPUs for eight hours. The Ice Hammer profile contains a node constraint. Check `MODEL_PATH` in the active configuration, access to the data and shared checkout, port availability, and the checkpoint directory. The [island guide](../../docs/source/island_migration.rst) explains how model and prompt lists are paired.

The generated server and worker scripts use `module load cuda` to select the site's default toolkit. On Linux x86-64, the locked PyTorch package separately installs the CUDA 12.6 runtime. The toolkit and runtime versions can differ. Before a long run, verify GPU detection and a generation request on an allocated node.

## Submit only after review

The following commands allocate resources. Choose one from the repository root.

- `sbatch run_job_outputs/launchers/server.sh` starts inference and normally submits the controller.
- `SUBMIT_ISLAND_CONTROLLER=0 sbatch run_job_outputs/launchers/server.sh` starts inference alone.

The server records its host in `run_job_outputs/hostname.log`. The default Llama client and server must agree on `LLMGE_PORT` (default 8137). The DeepSeek client separately defaults to 8000. Check the server log under `run_job_outputs/server/` and the island logs under `run_job_outputs/islands/`. A response from `GET /` confirms liveness. Check an actual `POST /generate` request before relying on model availability.

[pace_ice_run.sh](pace_ice_run.sh) and [icehammer_run.sh](icehammer_run.sh) are earlier experiment scripts. Review their problem and resource assumptions before reuse.
