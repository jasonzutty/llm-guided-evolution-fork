"""Sphinx configuration for the repository checkout."""

import sys
import tomllib
from pathlib import Path

root = Path(__file__).resolve().parents[2]
# Some modules still use imports relative to src, cfg and utils.
for directory in (root / "src/utils", root / "src/cfg", root / "src", root):
    sys.path.insert(0, str(directory))

project = "LLM-GE"
copyright = "2025, Clint Morris, Jason Zutty, et al."
author = "Clint Morris, Jason Zutty, et al."
release = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]

extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.viewcode"]
html_theme = "furo"
