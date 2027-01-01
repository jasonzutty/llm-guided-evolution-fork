# View analysis results

Run the [analysis pipeline](../PIPELINE.md) from the repository root first. Open `analysis/results/analysis/dashboard.html` for the static report.

For the interactive dashboard, run `uv run --locked python -m streamlit run analysis/dashboard/app.py --server.address 127.0.0.1` and open the local URL that Streamlit prints. The app reads and writes `analysis/results/analysis/`. Uploads go under `analysis/dashboard/uploads/`. Only process trusted logs and pickle files.
