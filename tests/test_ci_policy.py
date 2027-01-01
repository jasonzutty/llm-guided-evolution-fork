"""Keep untrusted PR checks on hosted machines with read-only access."""

from pathlib import Path

import yaml


def test_pr_jobs_use_hosted_read_only_runners():
    workflows = Path(__file__).resolve().parents[1] / ".github" / "workflows"
    checked = set()
    for path in workflows.glob("*.yml"):
        # BaseLoader preserves YAML's "on" key instead of converting it to True.
        workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
        assert "pull_request_target" not in workflow["on"]
        if "pull_request" not in workflow["on"]:
            continue
        checked.add(path.name)
        if path.name == "python-app.yml":
            assert "new_main" in workflow["on"]["push"]["branches"]
            steps = workflow["jobs"]["build"]["steps"]
            assert any(step.get("with", {}).get("python-version") == "3.12" for step in steps)
            assert any(step.get("run") == "scripts/workflows/python_app.sh" for step in steps)
        for name, job in workflow["jobs"].items():
            if (path.name, name) == ("sphinx-deploy.yml", "deploy"):
                assert job["if"] == ("github.event_name == 'push' && "
                                     "github.repository == 'jasonzutty/llm-guided-evolution-fork'")
                continue
            assert job["runs-on"] == "ubuntu-latest"
            assert job.get("permissions", workflow["permissions"]) == {"contents": "read"}
            assert "secrets." not in str(job)
            for step in job["steps"]:
                if step.get("uses", "").startswith("actions/checkout@"):
                    assert step["with"]["persist-credentials"] == "false"
    assert {"python-app.yml", "sphinx-deploy.yml"} <= checked
