"""``rushes serve`` startup state: a private, stable token scoped to the served root."""

import multiprocessing
import os
import stat
import time

from rushes.cli import build_parser
from rushes.serve import main as serve_main


def _create_token(root, data, start, results, index):  # noqa: ANN001
    os.environ["RUSHES_DATA"] = data

    def generate(_n):
        time.sleep(0.1)
        return f"token-{index:02d}-" + "x" * 40

    serve_main.secrets.token_urlsafe = generate
    start.wait()
    results.put(serve_main.server_token(root))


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


def test_concurrent_first_start_uses_one_stored_token(tmp_path, monkeypatch):
    root = tmp_path / "takes"
    root.mkdir()
    data = str(tmp_path / "user-data")
    monkeypatch.setenv("RUSHES_DATA", data)
    ctx = multiprocessing.get_context("spawn")
    start = ctx.Event()
    results = ctx.Queue()
    processes = [ctx.Process(target=_create_token, args=(root, data, start, results, i)) for i in range(4)]
    for process in processes:
        process.start()
    start.set()
    tokens = [results.get(timeout=10) for _process in processes]
    for process in processes:
        process.join(timeout=10)
        assert process.exitcode == 0

    assert len(set(tokens)) == 1
    assert serve_main.token_path(root).read_text().strip() == tokens[0]
