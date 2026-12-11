"""scripts/release_notes.py: tag -> PEP 440 version, and the CHANGELOG section the GitHub Release uses."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("release_notes", ROOT / "scripts" / "release_notes.py")
rn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rn)


@pytest.mark.parametrize(
    "tag,version",
    [
        ("v0.3.0", "0.3.0"),
        ("v0.3.0-rc.1", "0.3.0rc1"),
        ("v1.10.2-beta.3", "1.10.2b3"),
        ("v2.0.0-alpha.12", "2.0.0a12"),
    ],
)
def test_tag_to_version(tag, version):
    assert rn.tag_to_version(tag) == version


@pytest.mark.parametrize("tag", ["0.3.0", "v0.3", "v0.3.0rc1", "v0.3.0-rc1", "v0.3.0-dev.1", "v0.3.0-rc.1\nx"])
def test_bad_tags(tag):
    with pytest.raises(ValueError):
        rn.tag_to_version(tag)


def test_prerelease():
    assert rn.is_prerelease("0.3.0rc1") and not rn.is_prerelease("0.3.0")


CL = """# Changelog

## [Unreleased]

- next

## [0.3.0rc1] - 2026-01-02

- one
- two

## [0.3.0] - 2026-01-01

- older
"""


def test_section():
    assert rn.changelog_section(CL, "0.3.0rc1") == "- one\n- two"
    assert rn.changelog_section(CL, "0.3.0") == "- older"


def test_section_missing_or_empty():
    with pytest.raises(ValueError):
        rn.changelog_section(CL, "0.4.0")
    with pytest.raises(ValueError):
        rn.changelog_section("## [1.0.0] - 2026-01-01\n\n## [0.9.0]\n- x\n", "1.0.0")


def test_real_changelog_has_current_version():
    import tomllib

    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    assert rn.changelog_section((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), version)
