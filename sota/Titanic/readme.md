# Your first LLM-GE experiment on PACE-ICE

Can you predict which Titanic passengers survived? Start with a working classifier (the **seed**), change one line and measure what improved. Then follow the same steps through LLM-GE, where a language model proposes changes and the evaluator scores them.

Steps 1–5 need only a CPU. If you're working on your own computer, install [uv](https://docs.astral.sh/uv/getting-started/installation/) and start at step 2. Steps 6–7 cover evolution on PACE-ICE.

## 1. Get a shell on a PACE-ICE compute node

Follow the [PACE-ICE login guide](https://gatech.service-now.com/home?id=kb_article_view&sysparm_article=KB0042100) for access and VPN setup. You can also use [ICE Open OnDemand](https://ondemand-ice.pace.gatech.edu/).

Use the login node to ask Slurm (the cluster scheduler) for an interactive CPU session. Add any account or partition options your group requires. Skip this request if you're already on a compute node.

```bash
srun --time=01:00:00 --cpus-per-task=2 --mem=8G --pty bash
```

Wait for the new shell, then check your allocation. Load uv and put its package cache on scratch to conserve your home directory quota.

```bash
hostname
echo "$SLURM_JOB_ID"
module load uv
export UV_CACHE_DIR="$HOME/scratch/.uv"
```

## 2. Set up your checkout

Use your own working directory that the compute nodes can access. If you already have a checkout, open its root directory. Otherwise, replace `REPOSITORY_URL` and `BRANCH` with the repository and branch your group is using.

```bash
git clone --branch BRANCH REPOSITORY_URL llm-ge
cd llm-ge
```

From the repository root, install the experiment dependencies and check which problem is active. The first sync can download large packages.

```bash
uv sync --locked --python 3.12
readlink src/cfg/constants.py
```

Expect `constants_titanic.py`. If you see another problem, check your branch before launching evolution. Open the [Titanic configuration](../../src/cfg/constants_titanic.py) and find `SEED_NETWORK` and `TRAIN_FILE`. They point to the two scripts you'll use below.

## 3. Prepare the Titanic data

Accept the rules for the [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic/data). From the repository root, enter the problem directory.

```bash
cd sota/Titanic
mkdir -p data
```

Download `train.csv` and put it in `data/` on the machine running the experiment. If you've configured Kaggle credentials outside the checkout, you can instead run `uv run --locked bash pull_data.sh` here. Keep credentials and competition data out of Git.

```bash
test -s data/train.csv && uv run --locked python preprocess.py
head -n 1 data/processed_train.csv
```

Look for `Survived` in the header. That's the answer the classifier learns to predict. [preprocess.py](preprocess.py) adapts this [Titanic notebook](https://www.kaggle.com/code/soham1024/titanic-data-science-eda-with-meme-solution). If you're comparing with your own earlier work, use the same preprocessing for every candidate and keep the output filename and `Survived` column.

## 4. Score the seed and try one change

Open [model.py](model.py). The seed is a random forest. Still in `sota/Titanic`, train and score it.

```bash
uv run --locked python eval.py
cat results/seed_results.csv
```

[eval.py](eval.py) fits the model on 80% of the rows and scores the remaining 20% (179 of 891 passengers). It fixes the split with `random_state=0`. The separate `--random_seed` option defaults to 42 for Python and NumPy. Preprocessing happens before the split, so use the scores to check the workflow. They don't measure performance on Kaggle's private test set.

Now try a **mutation**, a change to one candidate. Make a copy so you can always rerun the seed.

```bash
mkdir -p models
cp -n model.py models/model_example.py
```

In `models/model_example.py`, change `RandomForestClassifier()` to `RandomForestClassifier(max_depth=4)`. This limits how many decisions each tree can make along a path. Predict which error count will change, then run the same evaluator.

```bash
uv run --locked python eval.py --variant_dir models --model model_example
cat results/example_results.csv
```

Here is one run with the competition training file. A false positive means predicting survival for someone who died. A false negative means missing a survivor. **Lower is better in both columns.**

| Candidate | False positives (`fp_count`) | False negatives (`fn_count`) |
| --- | ---: | ---: |
| Seed | 17 | 21 |
| Maximum depth of 4 | 16 | 21 |

The variant made one fewer false positive with no extra false negatives. It **dominates** the seed on this split. What if the variant scored 16 and 22 instead? Each model would win on one objective, so neither would dominate the other.

## 5. Follow a candidate through LLM-GE

Read [one mutation prompt](../../templates/titanic/focused/1.txt). It asks the LLM to reduce false positives. The `# --OPTION--` marker in the seed identifies code the LLM can edit. Even when the prompt focuses on one error, the evaluator measures both.

1. The LLM proposes a change. The runner saves the candidate under `models/llmge_models/model_<id>.py`.
2. The evaluator creates `model = Model()`, calls `model.fit(X_train, y_train)` and scores `model.predict(X_val)`. It writes `results/<id>_results.csv`, just as it did for your copy.
3. [`check4results`](../../src/run_improved.py) reads the counts. The search uses these scores to select survivors and parents for the next generation.

For your own variants, pass a valid Python module name like `model_my_tree` without `.py`. The evaluator keeps the full ID (`my_tree`) and reserves `seed` for the original `model`. Rerunning replaces that candidate's CSV. The evaluator saves no trained model.

The [test helper](../../tests/titanic_checks.py) shows how to redirect scores and working directories with `--results_dir` and `--save_dir`. Relative paths start at `sota/Titanic/`.

## 6. Prepare a PACE-ICE run

If you worked locally, repeat steps 1–4 on PACE-ICE through the seed evaluation. The controller records the absolute path to your checkout, so generate the launchers on the cluster. From `sota/Titanic`, return to the repository root and inspect the scripts.

```bash
cd ../..
LLMGE_CLUSTER=pace-ice uv run --locked python -m src.slurm
cat run_job_outputs/launchers/server.sh
cat run_job_outputs/launchers/island_controller.sbatch
```

This overwrites the four launchers and `scripts/slurm/slurm_config.yaml` without submitting jobs. The server runs the LLM. The controller manages an **island**, a population that evolves together. Review the [PACE-ICE profile](../../scripts/slurm/pace-ice.txt) and [Slurm guide](../../scripts/slurm/SETUP.md) before submitting.

- The default server requests two H200 GPUs and 160 GB of memory for eight hours. The profile also requests a GPU per evaluation, even though the Titanic classifier runs on a CPU. Check your allocation and regenerate the scripts if you change the profile.
- Verify that the nodes can read the weights at `MODEL_PATH` and your processed data. Check that `titanic_test/` is empty or absent for a fresh run. Existing checkpoints can resume an earlier experiment.
- Use an isolated environment with limited permissions. The runner executes generated Python. Leave `LOCAL=false` for Slurm jobs and `LOCAL_LLM=true` for the separate inference server.

**You can stop here.** If you started the interactive session with `srun`, type `exit` to release it.

## 7. Optional live run on PACE-ICE

Back on the login node, return to the same checkout's root directory. When you're ready to use the resources, submit the server once. It submits the controller automatically.

```bash
sbatch run_job_outputs/launchers/server.sh
squeue -u "$USER"
```

Use the job ID printed by `sbatch` to find `run_job_outputs/server/slurm-<job-id>.out`. The server writes `run_job_outputs/hostname.log` before the model finishes loading. Check the server log for successful generation, then follow the controller in `run_job_outputs/islands/` and individual evaluations in `run_job_outputs/evaluation/`.

To verify the full loop, match a generated file in `sota/Titanic/models/llmge_models/` to its score in `sota/Titanic/results/` by ID. Look for a generation checkpoint under `titanic_test/island_llama3_titanic-focused/` before increasing the run size or chaining jobs. If a job fails, inspect its log and use `scancel JOB_ID` for any of your related jobs still running. Each has its own ID.

To adapt this exercise to a new problem, start with the [seed integration guide](../../docs/source/seed_algorithms.rst).
