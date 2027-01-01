# LLM Guided Evolution

![Guided Evolution](docs/assets/header.png)

LLM Guided Evolution (LLM-GE) is a research framework for using large language models to guide evolutionary search. **What would you like to evolve, and how will you tell if it improved?** A candidate might be a neural network architecture, a control policy, or a natural-language prompt.

The original work explored neural architecture search. Researchers have since used LLM-GE to study both the solutions that emerge and the search process itself.

## How guided evolution works

1. **Represent a solution.** Start with a seed or an initial population. Decide what can change and what every candidate must preserve.
2. **Generate variation.** An LLM can propose a change to one parent (mutation) or combine ideas from two parents (crossover).
3. **Evaluate candidates.** Measure each candidate on the same task. Multiple objectives let you study trade-offs, such as reducing one type of classification error at the expense of another.
4. **Select and repeat.** Use the scores to choose survivors and parents for the next generation. Unchanged copies keep their scores even when another copy of the same parent mutates or crosses over. Compare progress against the seed and track how much diversity remains.

In this repository, [Evolution of Thought](templates/EoT/EoT.txt) can also feed examples of earlier changes back into the LLM. The [runner](src/run_improved.py) pairs a segment from a high-ranking candidate with the corresponding seed segment to guide a later mutation.

## Research applications

| Research problem | What changes across generations? | How is it evaluated? | Where to look |
| --- | --- | --- | --- |
| Titanic classification | A classifier | Count false positives and false negatives separately | [First experiment on a CPU or PACE-ICE](sota/Titanic/readme.md) |
| CIFAR-10 image classification | The architecture of an ExquisiteNetV2 network | Measure validation accuracy and count model parameters | [Network](sota/ExquisiteNetV2/network.py) and [training instructions](sota/ExquisiteNetV2/README.md) |
| MuJoCo locomotion | A policy network and PPO training settings | Run the trained policy in simulation and measure episode rewards | [Experimental policy](sota/MujocoRL/network.py) and [evaluator](sota/MujocoRL/eval.py) |

Titanic is the default problem. The [CIFAR-10 trainer](sota/ExquisiteNetV2/train.py) can train individual network variants. A full CIFAR-10 evolution needs a problem configuration and an adapter that writes the selected scores in the CSV format the [runner](src/run_improved.py) reads.

## Getting started

### Choose a starting point

- **Learn the workflow.** Run the local checks below, then trace one score from the [Titanic evaluator](sota/Titanic/eval.py) to `check4results` in the [evolution loop](src/run_improved.py).
- **Study the search algorithm.** Follow [mutation](src/llm_mutation.py), [crossover](src/llm_crossover.py) and [selection](src/run_improved.py). To compare two methods, hold the initial population, evaluation cases and evaluation budget fixed.
- **Bring a new problem.** Sketch one candidate, one allowed change and a repeatable way to score it. Read the [integration guide](docs/source/seed_algorithms.rst) to see which parts you can reuse. This checkout's operators edit marked sections of Python files. Other representations may need different operators and evaluation logic.

### Check the local environment

From the repository root with [uv](https://docs.astral.sh/uv/) and Python 3.12, run the offline suite. The first command installs the small test group. The second checks the operators with fixed replies and runs the remaining offline tests without a dataset, GPU, API key or scheduler.

```bash
uv sync --locked --only-group test --inexact --python 3.12
uv run --locked --only-group test python -m pytest -q
```

Run `scripts/workflows/python_app.sh` to include CI linting. See [Testing](tests/Testing.md) for the separate evaluation, live inference, GPU training and Slurm options.

### Score the Titanic seed on a CPU

Install the full experiment dependencies with `uv sync --locked --python 3.12` before running this example. This can download large packages. The active [configuration](src/cfg/constants.py) selects Titanic. This example exercises the evaluation step without running evolution. Put the authorized Titanic competition training file at `sota/Titanic/data/train.csv`. See the [data instructions](sota/Titanic/readme.md) for the Kaggle helper. Run these commands from the repository root.

```bash
cd sota/Titanic
uv run --locked python preprocess.py
uv run --locked python eval.py
cat results/seed_results.csv
cd ../..
```

Expect a CSV headed `fp_count,fn_count` and one row of counts. Rerunning replaces the seed results. Both counts are minimized. If a variant makes fewer false positives but more false negatives, neither candidate wins on both objectives. That is the trade-off the search has to manage.

## Before running evolution

- Check [the seed and evaluator contract](docs/source/seed_algorithms.rst) and [prompt selection](templates/README.md). The runner executes generated Python. Use an isolated environment with limited permissions.
- `LOCAL` controls evaluation job launch. The Titanic default uses `sbatch`. Setting `LOCAL=true` selects Bash. `LOCAL_LLM` separately controls inference routing. By default the client reads `run_job_outputs/hostname.log` to contact a separate server on port 8137 (override with `LLMGE_PORT`).
- The [server](src/server.py) defaults to CUDA with a cluster model path. On Apple Silicon, follow the [experimental MLX instructions](docs/source/set_up_testing_env.rst) to run Qwen3-Coder over loopback and evolve Titanic classifiers locally. Check model access, hardware, hostname and port before running. Switching off `LOCAL_LLM` selects model-specific code paths. Hosted inference support varies by provider.
- At Georgia Tech, follow the [Slurm guide](scripts/slurm/SETUP.md) to render and review launchers before submitting. The default server launcher also submits an [island controller](docs/source/island_migration.rst).

## Find your next task

| Task | Start here |
| --- | --- |
| Investigate point cloud experiments | [Point cloud status](docs/source/point_cloud.rst) and [historical walkthrough](docs/archive/point_cloud.rst) |
| Inspect completed runs | [Analysis pipeline](analysis/PIPELINE.md) |
| Run tests or diagnose CI | [Tests](tests/Testing.md), [PACE runner setup](docs/source/github_actions_runner.rst) and [workflows](.github/workflows/) |
| Contribute a change | [Contributing guidance](AGENTS.md) and [documentation checks](docs/README.md) |

Workflow triggers and permissions live in `.github/workflows/`. Update the matching [shell scripts](scripts/workflows/) when changing workflow behavior.

Keep comments, docstrings and guides aligned with behavior in the same change. Report which examples you verified and any limitations.

## Publications using LLM-GE

- Clint Morris, Michael Jurado and Jason Zutty. [LLM Guided Evolution – The Automation of Models Advancing Models](https://doi.org/10.1145/3638529.3654178). GECCO 2024. Introduces LLM-GE and evolves image classifiers on CIFAR-10. [Read the paper (PDF)](docs/assets/paper/LLM_Guided_Evolution___The_Automation_of_Models_Advancing_Models.pdf).
- YiMing Yu and Jason Zutty. [LLM-Guided Evolution: An Autonomous Model Optimization for Object Detection](https://doi.org/10.1145/3712255.3734340). GECCO 2025 Companion. Extends LLM-GE to evolve YOLO object detectors on KITTI.
- YiMing Yu and Jason Zutty. [A Comparison and Analysis of LLM Agents within the Context of An LLM-Guided Evolution for Object Detection](https://doi.org/10.1145/3712255.3726669). GECCO 2025 Companion. Compares how different language models guide the search for detector architectures.

The animation shows an early LLM-GE run with [ExquisiteNetV2](https://github.com/shyhyawJou/ExquisiteNetV2) on CIFAR-10.

![Evolution of an ExquisiteNetV2 model](docs/assets/ge_run1.gif)

For related work on evolutionary search, see [DeepMind’s AlphaEvolve overview](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/).
