"""Check the offline dashboard against saved reports and real in-memory uploads."""

from io import BytesIO
from pathlib import Path
import pickle
import shutil

import pytest


@pytest.fixture
def dashboard(tmp_path, monkeypatch):
    """Build a disposable copy of the app with the real analysis scripts."""
    pytest.importorskip("streamlit", minversion="1.58")
    import streamlit.testing.v1.app_test as runner
    from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage

    analysis = Path(__file__).resolve().parents[1] / "analysis"
    (tmp_path / "dashboard").mkdir()
    path = tmp_path / "dashboard" / "app.py"
    shutil.copy2(analysis / "dashboard" / "app.py", path)
    shutil.copytree(analysis / "scripts", tmp_path / "scripts")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path.parent / "matplotlib"))
    # Retain AppTest's media store so that tests can check actual image bytes.
    media = MemoryMediaFileStorage("/mock/media")
    monkeypatch.setattr(runner, "MemoryMediaFileStorage", lambda endpoint: media)
    return runner.AppTest.from_file(str(path), default_timeout=180), media


def test_report_shows_missing_plot_and_preserves_text(dashboard, tmp_path):
    app, _ = dashboard
    saved = tmp_path / "results" / "analysis"
    saved.mkdir(parents=True)
    (saved / "pareto_kpi_summary.md").write_text(
        "Before\n\n![Pareto KPI](pareto_kpi_graphs/pareto_kpi_bar.png)\n\nAfter\n\n"
        "![Unrelated](../../private.png)\n"
    )
    app.run()
    assert not app.exception
    reports = app.tabs[3]
    assert [item.value for item in reports.markdown] == ["Before", "After"]
    assert any("Pareto KPI not generated" in item.value for item in reports.info)
    assert not reports.get("imgs")


def test_upload_ranks_latest_checkpoint_and_serves_charts(dashboard):
    from PIL import Image

    app, media = dashboard
    app.run()
    assert not app.exception
    app.sidebar.selectbox[0].select("CIFAR-10")
    rows = {
        "large": (0.8, 400), "small": (0.8, 200), "worse": (0.4, 350),
        "failed": (-float("inf"), float("inf")), "partial": (0.8,), "new": None,
    }
    checkpoint = {
        "GLOBAL_DATA": {key: {"fitness": value} for key, value in rows.items()},
        "GLOBAL_DATA_ANCESTRY": {"seed": {"GENES": ["seed"]}},
    }
    old = {"GLOBAL_DATA": {"small": {"fitness": (0.1, 100)}}}
    uploader = app.sidebar.file_uploader[0]
    uploader.upload("global_gen_2.pkl", pickle.dumps(old))
    uploader.upload("global_gen_10.pkl", pickle.dumps(checkpoint))
    uploader.upload("generations.log", b"Generation 2\nGeneration 10\n", "text/plain")
    app.sidebar.button[0].click().run()
    assert not app.exception and not app.error
    fitness = app.tabs[1]
    assert {item.label: item.value for item in fitness.metric} == {
        "Candidate IDs": "6", "Finite Fitness": "3", "Infinite Fitness": "1",
        "Unscored": "1", "Malformed": "1", "Ancestry Only": "1",
    }
    table = fitness.dataframe[0].value
    assert list(table["entity_id"]) == ["small", "large", "worse"]
    assert {"Validation accuracy (max)", "Parameters (min)"}.issubset(table)
    reports = app.tabs[3]
    text = "\n".join(item.value for item in reports.markdown)
    assert "global_gen_10.pkl" in text and "![" not in text
    charts = [item.proto.imgs[0].url for item in reports.get("imgs")]
    assert len(set(charts)) == 4
    for url in charts:
        content = media.get_file(Path(url).name).content
        with Image.open(BytesIO(content)) as image:
            image.verify()
    folder = Path(app.session_state.upload_workspace.name)
    app.sidebar.button[1].click().run()
    assert not folder.exists()
    assert not app.exception and not app.tabs[3].get("imgs")
