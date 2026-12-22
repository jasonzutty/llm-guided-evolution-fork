# Titanic seed evaluation

From the repository root, install dependencies with `uv sync --locked --python 3.12`. The commands below run inside `sota/Titanic`.

## Prepare data

Place your authorized Titanic competition training file at `data/train.csv`. Alternatively, after accepting the competition rules and configuring Kaggle credentials outside the checkout, run `uv run --locked bash pull_data.sh`. The helper requests only the training file. Check that the CSV is present before preprocessing.

```bash
uv run --locked python preprocess.py
uv run --locked python eval.py
cat results/seed_results.csv
```

[preprocess.py](preprocess.py) writes `data/processed_train.csv`. [eval.py](eval.py) imports `Model` from [model.py](model.py), fits on 80% of the processed rows and predicts on the remaining 20%. The split uses `random_state=0`. The separate `--random_seed` argument defaults to 42 and seeds Python and NumPy.

The result contains `fp_count,fn_count` followed by the two error counts. Both objectives are minimized. With 891 input rows the validation partition contains 179 examples. Preprocessing happens before the split, so treat this as a pipeline smoke test. It does not estimate performance on the private competition test set.

## Evaluate an existing variant

Given `models/model_example.py`, run `uv run --locked python eval.py --variant_dir models --model model_example`. The evaluator changes to the Titanic directory, imports the module without the file extension and writes `results/example_results.csv`. It overwrites the file on a repeat run. The module must provide `Model()` with `fit(X, y)` and `predict(X)`. Only run trusted code.

Only the bare `model` module can write the seed score. Variant names must be Python identifiers of the form `model_<id>` with a nonempty ID other than `seed`. The evaluator keeps underscores within the ID. A name such as `mutated_probe` is rejected before evaluation.

Use `--results_dir` to redirect scores and `--save_dir` to redirect the per-ID working directories. No trained model is saved. Relative paths resolve under `sota/Titanic/`. The [test helper](../../tests/titanic_checks.py) uses fresh temporary directories for both and validates the score before removing them.

See the [seed integration guide](../../docs/source/seed_algorithms.rst) before changing the interface or fitness order.
