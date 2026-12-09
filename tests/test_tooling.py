import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_dev_group_has_hypothesis():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    dev = data["dependency-groups"]["dev"]
    assert any(str(d).startswith("hypothesis") for d in dev)
    assert "dev" not in data["project"].get("optional-dependencies", {})


def test_workflow_actions_pinned_to_sha():
    files = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
    assert files
    for f in files:
        text = f.read_text()
        refs = re.findall(r"^\s*-?\s*uses:\s*(\S+)", text, re.M)
        assert refs, f.name
        for ref in refs:
            assert re.fullmatch(r"[^@\s]+@[0-9a-f]{40}", ref), f"{f.name}: {ref}"
        assert re.search(r"^permissions:", text, re.M), f"{f.name}: no top-level permissions"
