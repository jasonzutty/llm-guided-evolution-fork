# Working on LLM-GE

## Keep documentation correct in every change

- Write for a general research audience. Address readers directly or use roles such as researchers, contributors and maintainers. Avoid assuming a classroom setting.
- Distinguish the research method from the active example. When describing a problem, say what evolves, how it is evaluated and whether it runs in this checkout or a separate fork.
- Trace the behavior you are changing through its callers, active configuration and tests. Search for old flags, paths and examples before renaming or removing anything.
- In the same change, update affected comments and docstrings, the [README](README.md), [Sphinx guides](docs/source/index.rst) and any problem, test, analysis or cluster instructions. Explain why a constraint exists. Remove obsolete instructions and commented-out examples that contradict the code.
- Keep full NumPy-style docstrings for public APIs. Describe each parameter's purpose, type and default where applicable, including any unused arguments retained for compatibility. Document return values and types, relevant exceptions and side effects. Check the rendered Sphinx autodoc pages against the signatures to catch missing parameters.
- Show the working directory, prerequisites, expected output and side effects of runnable examples. Distinguish tested defaults, experimental integrations and historical results. Keep generated HTML and local run artifacts out of version control.
- Run the [documentation checks](docs/README.md) and exercise affected examples from a clean checkout when possible. In the change summary, state what you verified, what you skipped and why. If no documentation needs updating, briefly explain why.

## Verify safely

Start with the offline check in [Testing.md](tests/Testing.md). A full test run can start inference or submit Slurm jobs. Get explicit authorization for cluster submissions, paid API calls or large downloads. Never commit credentials, private data or run logs containing them.
