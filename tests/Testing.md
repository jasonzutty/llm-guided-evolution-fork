# Testing LLM-GE

Run commands from the repository root after `uv sync --locked --python 3.12`. **Plain pytest can start a model server or submit a Slurm job** through [conftest.py](conftest.py). `LLMGE_AUTO_START_SERVER=0` disables that startup hook. It leaves the tests themselves enabled.

## Offline syntax check

```bash
LLMGE_AUTO_START_SERVER=0 uv run --locked python -m pytest -q tests/test_individuals.py::test_individual_is_valid_python
```

This parses the nine expected-valid fixtures without executing them. It needs no data or inference. For a direct check of training and scoring, run the [Titanic seed](../sota/Titanic/readme.md).

## Evaluation and integration

- [test_individuals.py](test_individuals.py) also exercises frozen models, expected failures, mutation, crossover and creation. Prepare Titanic data first. Generated candidates execute as Python and some tests require live inference.
- [test_llm_inference.py](test_llm_inference.py) is a standalone example that loads a model directly when run as a script. It defines no pytest cases and can download large weights.
- [test_benchmarks.py](test_benchmarks.py) compares mutation and crossover results to saved baselines. Use `-s` to read the comparisons. A passing test alone does not establish that quality improved.
- For the cluster workflow, read the [Slurm test guide](../docs/source/cicd_slurm_testing_architecture.rst). Review resource requests before submitting anything.

**Known results-path mismatch.** The Titanic evaluator writes `sota/Titanic/results/`. Several fixture and benchmark checks look under `sota/Titanic/test_results/`. A missing result there can reflect a path mismatch even when the evaluator printed `job done`. Check the actual file and its timestamp before interpreting a result.

For README, guide or docstring changes, run the [documentation checks](../docs/README.md).
