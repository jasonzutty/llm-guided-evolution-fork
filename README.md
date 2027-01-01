# LLM Guided Evolution

![Guided Evolution](docs/assets/header.png)

LLM Guided Evolution (LLM-GE) is a research framework for using large language models to guide evolutionary search. **What would you like to evolve, and how will you tell if it improved?** A candidate might be a neural network architecture, a control policy, or a natural-language prompt.

The original work explored neural architecture search. Researchers have since used LLM-GE to study both the solutions that emerge and the search process itself. For example, if two automated judges disagree about the same response, does the choice of judge change which prompts survive?

## How guided evolution works

1. **Represent a solution.** Start with a seed or an initial population. Decide what can change and what every candidate must preserve.
2. **Generate variation.** An LLM can propose a change to one parent (mutation) or combine ideas from two parents (crossover).
3. **Evaluate candidates.** Measure each candidate on the same task. Multiple objectives let you study trade-offs, such as reducing one type of classification error at the expense of another.
4. **Select and repeat.** The [evolutionary loop](src/run_improved.py) draws `population_size` parents from the valid candidates. Each tournament favors the better Pareto front, then the larger crowding distance within that front. A parent can win multiple times, so even a small pool can support a full round of variation. Unchanged copies keep their scores even when another copy of the same parent mutates or crosses over. Compare progress against the seed and track how much diversity remains.

In this repository, [Evolution of Thought](templates/EoT/EoT.txt) can also feed examples of earlier changes back into the LLM. It pairs a segment from a high-ranking candidate with the corresponding seed segment to guide a later mutation.

## Research applications

| Research problem | What changes across generations? | How is it evaluated? | Where to look |
| --- | --- | --- | --- |
| Titanic classification | A classifier | Count false positives and false negatives separately | [Default local example](sota/Titanic/readme.md) |
| MuJoCo locomotion | A policy network and PPO training settings | Run the trained policy in simulation and measure episode rewards | [Experimental policy](sota/MujocoRL/network.py) and [evaluator](sota/MujocoRL/eval.py) |
| Jailbreaking research | The text of a prompt | Give the prompt to a target model and have judges assess the resulting responses | [Jailbreaking team’s fork](https://github.com/25DanielG/llm-guided-evolution-jailbreak) |

Prompts play two different roles here. In Titanic, a [prompt template](templates/README.md) tells the LLM how to change a classifier. In the jailbreaking team's experiments, **the prompt itself is the candidate**. Its fitness depends on the responses it elicits. That experiment uses a separate fork.

## Getting started

### Choose a starting point

- **Learn the workflow.** Run the local checks below, then trace one score from the [Titanic evaluator](sota/Titanic/eval.py) to `check4results` in the [evolution loop](src/run_improved.py).
- **Study the search algorithm.** Follow [mutation](src/llm_mutation.py), [crossover](src/llm_crossover.py) and [parent selection with `true_nsga2`](src/selection.py). To compare two methods, hold the initial population, evaluation cases and evaluation budget fixed.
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

- The [experiment environment](pyproject.toml) uses the same locked versions of PyTorch, torchvision and Transformers 5 on Apple Silicon and Linux. The [MuJoCo evaluator](sota/MujocoRL/eval_env/pyproject.toml) shares the workspace lockfile and runs in isolation.
- Check [the seed and evaluator contract](docs/source/seed_algorithms.rst) and [prompt selection](templates/README.md). Evaluation executes generated Python. Use an isolated environment with limited permissions.
- `LOCAL` selects how [generation and evaluation jobs](src/jobs.py) run. Titanic defaults to Slurm. Set `LOCAL=true` to run the scripts directly with Bash. Each trainer chooses its device on the machine that runs it.
- `LOCAL_LLM` controls inference separately. By default the [client](src/llm_utils.py) reads `run_job_outputs/hostname.log` and checks the server on port 8137 (override with `LLMGE_PORT`). MLX uses loopback and requires both settings to be true.
- A failed submission or worker abort raises `src.jobs.JobError`. Keep the generated files and scores and check the [troubleshooting steps](docs/source/set_up_testing_env.rst) before restarting.
- The [server](src/server.py) defaults to CUDA with a cluster model path. On Apple Silicon with macOS 15 or later, follow the [experimental MLX instructions](docs/source/set_up_testing_env.rst) to run Qwen3-Coder over loopback and evolve Titanic classifiers locally. Check model access, hardware, hostname and port before running. Switching off `LOCAL_LLM` selects model-specific code paths. Hosted inference support varies by provider.
- At Georgia Tech, follow the [Slurm guide](scripts/slurm/SETUP.md) to render and review launchers before submitting. The default server launcher also submits an [island controller](docs/source/island_migration.rst).

## Find your next task

| Task | Start here |
| --- | --- |
| Explore the original CIFAR-10 work | [ExquisiteNetV2](sota/ExquisiteNetV2/README.md) |
| Investigate point cloud experiments | [Point cloud status](docs/source/point_cloud.rst) and [historical walkthrough](docs/archive/point_cloud.rst) |
| Inspect completed runs | [Analysis pipeline](analysis/PIPELINE.md) |
| Run tests or diagnose CI | [Tests](tests/Testing.md), [PACE runner setup](docs/source/github_actions_runner.rst) and [workflows](.github/workflows/) |
| Contribute a change | [Contributing guidance](AGENTS.md) and [documentation checks](docs/README.md) |

Workflow triggers and permissions live in `.github/workflows/`. Update the matching [shell scripts](scripts/workflows/) when changing workflow behavior.

Keep comments, docstrings and guides aligned with behavior in the same change. Report which examples you verified and any limitations.

## Research background

[LLM Guided Evolution – The Automation of Models Advancing Models](docs/assets/paper/LLM_Guided_Evolution___The_Automation_of_Models_Advancing_Models.pdf) describes the original research. The animation below shows an earlier [ExquisiteNetV2](https://github.com/shyhyawJou/ExquisiteNetV2) experiment. See also [DeepMind’s AlphaEvolve overview](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/).

![Evolution of an ExquisiteNetV2 model](docs/assets/ge_run1.gif)
