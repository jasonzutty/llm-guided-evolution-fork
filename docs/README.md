# Documentation

Start with the [quickstart](../README.md). The [Sphinx index](source/index.rst) links the current guides. API pages import the Python modules, so changes to public docstrings appear in the build.

## Check a change

From the repository root with Python 3.12 and uv installed, run the same checks as the [documentation workflow](../scripts/workflows/sphinx_deploy.sh).

```bash
uv sync --locked --only-group docs --inexact --python 3.12
uv run --locked --only-group docs python scripts/workflows/check_docs.py
uv run --locked --only-group docs python -m sphinx -E -W --keep-going -b html docs/source docs/build/html
```

Open `docs/build/html/index.html`. The first check verifies inline local Markdown links and image paths. Sphinx rebuilds the guide and API pages and fails on warnings. Neither check exercises the examples or verifies external sites. Run the relevant examples separately and compare flags, defaults and outputs with the implementation. See [Testing.md](../tests/Testing.md) before running tests.

## Historical material

The [earlier user guide](archive/LLM%20Guided%20Evolution%20User%20Guide.pdf) and [point cloud team notes](archive/point_cloud.rst) preserve past experiments. Paths, environments and screenshots reflect earlier versions. The Sphinx site includes the team notes under **Research archive** through [the historical walkthrough](source/point_cloud_history.rst). Edit the notes in the archive so the two views stay in sync. For setup, start with the [current point cloud guide](source/point_cloud.rst).
