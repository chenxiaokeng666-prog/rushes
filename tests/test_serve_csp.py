"""serve sends a strict Content-Security-Policy that the built UI satisfies: the same policy as the UI's own meta tag
(ui/index.html), plus frame-ancestors (header only). The mock server sends it too, so the Playwright suite runs the
built UI under it."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("starlette")
pytest.importorskip("httpx")

from rushes.serve.app import CSP  # noqa: E402

from .test_serve_api import AUTH, make_client  # noqa: E402

UI = Path(__file__).resolve().parents[1] / "ui"


def _meta_csp() -> str:
    html = (UI / "index.html").read_text()
    m = re.search(r'http-equiv="Content-Security-Policy" content="([^"]+)"', html)
    assert m, "ui/index.html has no CSP meta tag"
    return m.group(1)


def test_header_is_the_ui_policy_plus_frame_ancestors():
    assert CSP == _meta_csp() + "; frame-ancestors 'none'"
    assert "'unsafe-eval'" not in CSP and "script-src 'self'" in CSP


def test_every_authed_response_carries_it(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    ui = tmp_path / "ui"
    ui.mkdir()
    (ui / "index.html").write_text("<html>ui</html>")
    c = make_client(root, ui_dir=ui)
    for path in ("/", "/api/takes", "/api/contract"):
        r = c.get(path, headers=AUTH)
        assert r.headers["content-security-policy"] == CSP, path


def test_mock_sends_the_same_policy():
    assert CSP in (UI / "mock" / "server.mjs").read_text()
