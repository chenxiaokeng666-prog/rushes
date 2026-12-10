"""``rushes serve`` startup state: a private, stable token scoped to the served root."""

import stat

from rushes.cli import build_parser
from rushes.serve import main as serve_main


def test_same_root_reuses_token_across_server_starts(tmp_path, monkeypatch):
    monkeypatch.setenv("RUSHES_DATA", str(tmp_path / "user-data"))
    root = tmp_path / "takes"
    root.mkdir()

    first = serve_main.server_token(root)
    second = serve_main.server_token(root)

    assert second == first


def test_new_token_rotates_the_root_token(tmp_path, monkeypatch):
    monkeypatch.setenv("RUSHES_DATA", str(tmp_path / "user-data"))
    root = tmp_path / "takes"
    root.mkdir()

    first = serve_main.server_token(root)
    rotated = serve_main.server_token(root, new=True)

    assert rotated != first
    assert serve_main.server_token(root) == rotated
    assert build_parser().parse_args(["serve", "--new-token"]).new_token is True


def test_token_file_mode_is_private(tmp_path, monkeypatch):
    monkeypatch.setenv("RUSHES_DATA", str(tmp_path / "user-data"))
    root = tmp_path / "takes"
    root.mkdir()

    serve_main.server_token(root)

    assert stat.S_IMODE(serve_main.token_path(root).stat().st_mode) == 0o600


def test_different_roots_have_different_tokens(tmp_path, monkeypatch):
    monkeypatch.setenv("RUSHES_DATA", str(tmp_path / "user-data"))
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()

    assert serve_main.server_token(first) != serve_main.server_token(second)
