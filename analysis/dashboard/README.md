# View analysis results

From the repository root, run the [analysis pipeline](../PIPELINE.md) for one trusted experiment. Open `analysis/results/analysis/dashboard.html` alongside its generated plot directories for the static view.

Start the interactive view from the same checkout with the full environment installed.

```bash
uv run --locked python -m streamlit run analysis/dashboard/app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit. **Entity Fitness** shows the saved objectives, cumulative counts and leaderboard. **Reports** includes the generated Markdown and local plots. Slurm-specific panels can be empty for local runs. Rebuild older summaries to add objective labels and directions.

To try another run, select **Titanic**, **CIFAR-10** or **Custom**, upload the trusted global checkpoints and any matching logs, then choose **Analyze Uploaded Files**. Pickle files can execute code. Each analysis uses a temporary directory under `analysis/dashboard/uploads/`. Choose **Return to saved reports** to remove the temporary results and restore the saved view. Stop Streamlit with Ctrl-C.
