from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt


st.set_page_config(
    page_title="LLM-Guided Evolution Analysis Dashboard",
    layout="wide",
)

st.title("LLM-Guided Evolution Analysis Dashboard")
st.caption("Upload Slurm logs and/or pickle files, run the analysis pipeline, and view generated tables, reports, and visuals.")

APP_DIR = Path(__file__).resolve().parent
ANALYSIS_DIR = APP_DIR.parent

UPLOAD_DIR = APP_DIR / "uploads"
SAVED_RESULTS = ANALYSIS_DIR / "results" / "analysis"
SCRIPTS_DIR = ANALYSIS_DIR / "scripts"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, dtype={"entity_id": str}, keep_default_na=False)
    except Exception:
        return pd.DataFrame()


def read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(errors="ignore")


def display_image_if_exists(path: Path, caption: str) -> None:
    """Render a local chart or show a missing-chart notice.

    Parameters
    ----------
    path : Path
        Expected PNG in the current analysis results directory.
    caption : str
        Chart label used for both the image and its fallback notice.
    """
    if path.is_file() and path.resolve().is_relative_to(RESULTS_DIR.resolve()):
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"{caption} not generated yet.")


# Resolve only the plots emitted by the report writers. Browser-relative image
# URLs point to the Streamlit app instead of the report's directory.
_REPORT_PLOTS = {
    "pareto_kpi_graphs/pareto_kpi_bar.png",
    "generation_timeline_graphs/generation_completed_count_bar.png",
    "generation_timeline_graphs/generation_cumulative_timeline.png",
    "generation_timeline_graphs/generation_duration_proxy.png",
}


def _display_report(text: str) -> None:
    """Preserve report Markdown around the generated chart lines."""
    start = 0
    for match in re.finditer(r"^!\[([^\]\n]*)\]\(([^)\n]+)\)$", text, re.MULTILINE):
        if text[start:match.start()].strip():
            st.markdown(text[start:match.start()])
        caption, target = match.groups()
        if target in _REPORT_PLOTS:
            display_image_if_exists(RESULTS_DIR / target, caption.replace("_", " "))
        else:
            st.info("Unknown report image skipped.")
        start = match.end()
    if text[start:].strip():
        st.markdown(text[start:])


# -------------------------
# Sidebar upload
# -------------------------

st.sidebar.header("Upload Files")
uploaded_files = st.sidebar.file_uploader(
    "Upload trusted Slurm, log, or pickle files",
    type=["out", "log", "pkl"],
    accept_multiple_files=True,
)
problem = st.sidebar.selectbox("Problem for uploads", ("Titanic", "CIFAR-10", "Custom"))
if problem == "Custom":
    objective_args = ["--directions", st.sidebar.selectbox("fitness_1 direction", ("min", "max")),
                      st.sidebar.selectbox("fitness_2 direction", ("min", "max"))]
else:
    objective_args = ["--problem", "titanic" if problem == "Titanic" else "cifar10"]

if st.sidebar.button("Analyze Uploaded Files"):
    if not uploaded_files:
        st.sidebar.warning("Upload at least one file first.")
    else:
        # Session-owned outputs keep earlier reports and other users' uploads separate.
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        workspace = TemporaryDirectory(dir=UPLOAD_DIR)
        inputs = Path(workspace.name) / "inputs"
        results = Path(workspace.name) / "results"
        (inputs / "0").mkdir(parents=True)
        results.mkdir()
        for uploaded_file in uploaded_files:
            folder = inputs / "0" if uploaded_file.name.endswith(".log") else inputs
            file_path = folder / Path(uploaded_file.name).name
            if file_path.exists():
                st.error("Please upload files with distinct names.")
                st.stop()
            file_path.write_bytes(uploaded_file.getbuffer())
        with st.spinner("Analyzing uploaded files…"):
            result = subprocess.run(
                [sys.executable, SCRIPTS_DIR / "run_analysis.py", "--input", inputs,
                 "--output-dir", results, *objective_args],
                cwd=inputs.parent, capture_output=True, text=True,
            )
            if result.returncode:
                st.error("Analysis failed")
                st.code(result.stderr or result.stdout)
                st.stop()
        if "upload_workspace" in st.session_state:
            st.session_state.upload_workspace.cleanup()
        st.session_state.upload_workspace = workspace

if "upload_workspace" in st.session_state and st.sidebar.button("Return to saved reports"):
    st.session_state.pop("upload_workspace").cleanup()
RESULTS_DIR = (Path(st.session_state.upload_workspace.name) / "results"
               if "upload_workspace" in st.session_state else SAVED_RESULTS)


# -------------------------
# Load generated outputs
# -------------------------

slurm_summary = read_csv(RESULTS_DIR / "slurm_summary.csv")
failure_counts = read_csv(RESULTS_DIR / "failure_counts.csv")
entity_summary = read_csv(RESULTS_DIR / "entity_metrics_summary.csv")
run_comparison = read_csv(RESULTS_DIR / "run_comparison.csv")
run_inventory = read_csv(RESULTS_DIR / "run_inventory.csv")
leaderboard = read_csv(RESULTS_DIR / "top_10_leaderboard.csv")

st.caption(f"Reading outputs from: `{RESULTS_DIR}`")


# -------------------------
# Tabs
# -------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Run Health",
    "Entity Fitness",
    "Generated Visuals",
    "Reports",
    "Raw Tables",
])


# -------------------------
# Tab 1: Run Health
# -------------------------

with tab1:
    st.header("Run Health")

    if not slurm_summary.empty:
        col1, col2, col3 = st.columns(3)

        total_runs = len(slurm_summary)
        failed_runs = (
            (slurm_summary["status_guess"] == "failed").sum()
            if "status_guess" in slurm_summary.columns
            else 0
        )
        completed_runs = (
            slurm_summary["status_guess"].isin(["completed", "completed_or_unknown"]).sum()
            if "status_guess" in slurm_summary.columns
            else 0
        )

        col1.metric("Total Runs", int(total_runs))
        col2.metric("Failed Runs", int(failed_runs))
        col3.metric("Completed Runs", int(completed_runs))

        st.dataframe(slurm_summary, width="stretch")
    else:
        st.info("Upload a Slurm `.out` or `.log` file to populate run health.")

    st.subheader("Failure Breakdown")

    if not failure_counts.empty:
        st.dataframe(failure_counts, width="stretch")

        if {"group_type", "group_value", "count"}.issubset(failure_counts.columns):
            failure_df = failure_counts[failure_counts["group_type"] == "failure_reason"]

            if not failure_df.empty:
                st.bar_chart(failure_df.set_index("group_value")["count"])
            else:
                st.info("No failure reasons found.")
    else:
        st.info("No failure data available.")

    st.subheader("Controller / Child Job Activity")

    if not slurm_summary.empty:
        cols = ["job_id", "submitted_child_jobs", "completed_child_jobs", "wait_events"]
        available = [c for c in cols if c in slurm_summary.columns]

        if len(available) > 1:
            controller_df = slurm_summary[available].copy()

            for c in available:
                if c != "job_id":
                    controller_df[c] = pd.to_numeric(controller_df[c], errors="coerce").fillna(0)

            st.dataframe(controller_df, width="stretch")

            numeric_cols = [c for c in available if c != "job_id"]
            st.bar_chart(controller_df.set_index("job_id")[numeric_cols])
        else:
            st.info("No controller activity columns found.")


# -------------------------
# Tab 2: Entity Fitness
# -------------------------

with tab2:
    st.header("Entity Fitness")

    if entity_summary.empty:
        st.info("Upload a global checkpoint to populate entity fitness.")
    elif not {"fitness_state", "entity_source", "objective_1", "objective_2",
              "direction_1", "direction_2"}.issubset(entity_summary):
        st.info("Rebuild this summary with the current analysis pipeline to include objective directions.")
    else:
        summary = entity_summary.iloc[0]
        labels = {f"fitness_{i}": f"{summary[f'objective_{i}']} ({summary[f'direction_{i}']})"
                  for i in (1, 2)}
        ancestry = entity_summary["entity_source"] == "ancestry"
        entities = entity_summary.loc[~ancestry]
        counts = entities["fitness_state"].value_counts()
        st.caption("Cumulative unique candidates across checkpoints. The saved population is a subset.")
        cards = {
            "Candidate IDs": len(entities),
            "Finite Fitness": counts.get("finite", 0),
            "Infinite Fitness": counts.get("invalid", 0),
            "Unscored": counts.get("unscored", 0),
            "Malformed": counts.get("malformed", 0),
            "Ancestry Only": ancestry.sum(),
        }
        for col, (label, count) in zip(st.columns(len(cards)), cards.items()):
            col.metric(label, int(count))
        st.bar_chart(counts.rename("count"))
        st.caption("First objective — " + labels["fitness_1"] + ". Second objective — " + labels["fitness_2"] + ".")

        st.subheader("Top Individuals")
        finite_df = entities.loc[entities["fitness_state"] == "finite"].copy()
        for column in labels:
            finite_df[column] = pd.to_numeric(finite_df[column])
        if not leaderboard.empty:
            st.dataframe(leaderboard.rename(columns=labels), width="stretch")
        elif not finite_df.empty:
            ranked = finite_df.sort_values(
                ["fitness_1", "fitness_2", "entity_id"],
                ascending=[summary["direction_1"] == "min", summary["direction_2"] == "min", True],
            )
            st.dataframe(ranked[["entity_id", *labels]].head(10).rename(columns=labels), width="stretch")
        else:
            st.info("No finite fitness rows available.")

        st.subheader("Objective Scatter")
        if not finite_df.empty:
            fig, ax = plt.subplots(figsize=(9, 6))
            ax.scatter(finite_df["fitness_2"], finite_df["fitness_1"], alpha=0.7)
            ax.set_xlabel(labels["fitness_2"])
            ax.set_ylabel(labels["fitness_1"])
            st.pyplot(fig)
            plt.close(fig)
            st.caption("All finite candidates are shown. See Reports for the Pareto front.")


# -------------------------
# Tab 3: Generated Visuals
# -------------------------

with tab3:
    st.header("Generated Visuals From Visualization Scripts")

    col1, col2 = st.columns(2)

    with col1:
        display_image_if_exists(
            RESULTS_DIR / "controller_activity_summary.png",
            "Controller Activity Summary",
        )

        display_image_if_exists(
            RESULTS_DIR / "entity_status_summary.png",
            "Entity Status Summary",
        )

        display_image_if_exists(
            RESULTS_DIR / "pareto_kpi_graphs" / "pareto_kpi_bar.png",
            "Pareto KPI Summary",
        )

    with col2:
        display_image_if_exists(
            RESULTS_DIR / "fitness_quality_summary.png",
            "Fitness Quality Summary",
        )

        display_image_if_exists(
            RESULTS_DIR / "generation_timeline_graphs" / "generation_completed_count_bar.png",
            "Generation Completed Count",
        )

        display_image_if_exists(
            RESULTS_DIR / "generation_timeline_graphs" / "generation_cumulative_timeline.png",
            "Generation Cumulative Timeline",
        )

        display_image_if_exists(
            RESULTS_DIR / "generation_timeline_graphs" / "generation_duration_proxy.png",
            "Generation Duration Proxy",
        )


# -------------------------
# Tab 4: Reports
# -------------------------

with tab4:
    st.header("Generated Markdown Reports")

    report_files = [
        RESULTS_DIR / "failure_report.md",
        RESULTS_DIR / "entity_metrics_report.md",
        RESULTS_DIR / "global_data_pareto_report.md",
        RESULTS_DIR / "pareto_kpi_summary.md",
        RESULTS_DIR / "generation_timeline_report.md",
    ]

    for report_path in report_files:
        st.subheader(report_path.name)
        text = read_text(report_path)
        if text:
            _display_report(text)
        else:
            st.info(f"Report not found: `{report_path}`")


# -------------------------
# Tab 5: Raw Tables
# -------------------------

with tab5:
    st.header("Raw Pipeline Tables")

    st.subheader("Run Inventory")
    if not run_inventory.empty:
        st.dataframe(run_inventory, width="stretch")
    else:
        st.info("No run inventory available.")

    st.subheader("Run Comparison")
    if not run_comparison.empty:
        st.dataframe(run_comparison, width="stretch")
    else:
        st.info("No run comparison available.")

    st.subheader("Run Metrics")
    run_metrics = read_csv(RESULTS_DIR / "run_metrics.csv")
    if not run_metrics.empty:
        st.dataframe(run_metrics, width="stretch")
    else:
        st.info("No run metrics available.")

    st.subheader("Entity Metrics Summary")
    if not entity_summary.empty:
        st.dataframe(entity_summary, width="stretch")
    else:
        st.info("No entity metrics summary available.")

    st.subheader("Dashboard Exports")
    dashboard_runs = read_csv(RESULTS_DIR / "dashboard_runs.csv")
    dashboard_failures = read_csv(RESULTS_DIR / "dashboard_failures.csv")
    dashboard_metrics = read_csv(RESULTS_DIR / "dashboard_metrics.csv")

    if not dashboard_runs.empty:
        st.write("dashboard_runs.csv")
        st.dataframe(dashboard_runs, width="stretch")

    if not dashboard_failures.empty:
        st.write("dashboard_failures.csv")
        st.dataframe(dashboard_failures, width="stretch")

    if not dashboard_metrics.empty:
        st.write("dashboard_metrics.csv")
        st.dataframe(dashboard_metrics, width="stretch")