"""scripts/licence_check.py: the serve extra's dependency closure is permissive."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("licence_check", ROOT / "scripts" / "licence_check.py")
lc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lc)


@pytest.mark.parametrize(
    "expr",
    [
        "MIT",
        "BSD-3-Clause",
        "Apache-2.0 OR MIT",
        "(Apache-2.0 OR BSD-3-Clause) AND MIT",
        "PSF-2.0",
        "Apache-2.0 WITH LLVM-exception",
    ],
)
def test_allowed(expr):
    assert lc.allowed(expr)


@pytest.mark.parametrize(
    "expr",
    [None, "", "GPL-3.0-only", "LGPL-2.1-or-later", "MIT AND GPL-2.0", "AGPL-3.0", "MPL-2.0", "Proprietary", "CC-BY-NC-4.0"],
)
def test_refused(expr):
    assert not lc.allowed(expr)


class _Meta(dict):
    def get_all(self, k):
        v = self.get(k)
        return v if isinstance(v, list) else None


class _Dist:
    def __init__(self, **md):
        self.metadata = _Meta(md)


def test_licence_of_sources():
    assert lc.licence_of(_Dist(**{"License-Expression": "MIT"})) == "MIT"
    assert lc.licence_of(_Dist(Classifier=["License :: OSI Approved :: BSD License", "Topic :: X"])) == "BSD"
    assert lc.licence_of(_Dist(License="MIT License")) == "MIT"
    assert (
        lc.licence_of(_Dist(Classifier=["License :: OSI Approved :: GNU General Public License v3 (GPLv3)"]))
        == "GNU General Public License v3 (GPLv3)"
    )
    assert lc.licence_of(_Dist()) is None


def test_serve_extra_passes(capsys):
    # The dev group pulls in starlette (via mcp), so skip unless the whole extra is installed.
    for mod in ("starlette", "uvicorn", "websockets", "segno"):
        pytest.importorskip(mod)
    assert lc.main(["serve"]) == 0
    assert "licence check passed" in capsys.readouterr().out


def test_unknown_extra_is_usage(capsys):
    assert lc.main(["nope"]) == 2
