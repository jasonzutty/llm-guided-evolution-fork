Build the documentation
=======================

From the repository root, use Python 3.12 and uv. The project declares
its dependencies in ``pyproject.toml``. Sphinx imports Python modules
from this checkout to render the API reference.

.. code-block:: bash

   uv sync --locked --only-group docs --inexact --python 3.12
   uv run --locked --only-group docs python scripts/workflows/check_docs.py
   uv run --locked --only-group docs python -m sphinx -E -W --keep-going -b html docs/source docs/build/html

Open ``docs/build/html/index.html``. Check the changed pages and navigation.
If an import fails, check the environment and the active configuration
symlink. If a reference fails, check the document name in ``index.rst``.
The build fails on warnings. Edit ``docs/source/`` and the Python
docstrings directly. Leave generated HTML out of commits.

See :doc:`github_page_cicd` for the deployment conditions.
