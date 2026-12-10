"""Example manifests and hash-pinned downloads; every HTTP request is mocked."""

import argparse
import hashlib
import io
import json
import urllib.error
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock

import pytest

from rushes import examples
from rushes.cli import build_parser, main
from rushes.contract import RushesError

BLOB = b"synthetic example bytes\n" * 128


@pytest.fixture
def server(monkeypatch):
    class Reply(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    class Opener:
        def open(self, request, timeout=None):
            url = request.full_url
            if urllib.parse.urlparse(url).path == "/clip.bin":
                return Reply(BLOB)
            raise urllib.error.HTTPError(url, 404, "missing", {}, Reply())

    monkeypatch.setattr(examples.urllib.request, "build_opener", lambda *args: Opener())
    return "https://fixtures.invalid"


def _manifest(root: Path, url: str, *, mirror: str = "", sha256: str | None = None, size: int | None = None) -> Path:
    folder = root / "synthetic"
    folder.mkdir(parents=True)
    mirror_line = f'mirror = "{mirror}"\n' if mirror else ""
    (folder / "media.toml").write_text(
        'licence = "CC0-1.0"\n'
        'attribution = "Synthetic fixture; no attribution required."\n\n'
        "[[files]]\n"
        'name = "clip.bin"\n'
        f'url = "{url}"\n'
        f"{mirror_line}"
        f"size = {len(BLOB) if size is None else size}\n"
        f'sha256 = "{sha256 or hashlib.sha256(BLOB).hexdigest()}"\n'
    )
    return folder


@pytest.fixture
def registry(tmp_path, monkeypatch):
    root = tmp_path / "examples"
    monkeypatch.setattr(examples, "EXAMPLES_DIR", root)
    return root


def test_fetch_good_hash_goes_only_to_user_cache(server, registry):
    source = _manifest(registry, f"{server}/clip.bin")
    path = examples.fetch("synthetic")
    assert path == examples.cache_dir("synthetic") / "clip.bin"
    assert path.read_bytes() == BLOB
    assert not (source / "clip.bin").exists() and not list(registry.rglob("*.part"))


@pytest.mark.parametrize(
    ("change", "detail"),
    [({"sha256": "0" * 64}, "sha256"), ({"size": len(BLOB) + 1}, "bytes")],
)
def test_fetch_integrity_failure_removes_part_and_final(server, registry, change, detail):
    _manifest(registry, f"{server}/clip.bin", **change)
    with pytest.raises(RushesError) as exc:
        examples.fetch("synthetic")
    folder = examples.cache_dir("synthetic")
    assert exc.value.kind == "bad_input" and detail in exc.value.message
    assert not (folder / "clip.bin").exists() and not (folder / "clip.bin.part").exists()


def test_concurrent_downloads_use_independent_verified_partial_files(registry, monkeypatch):
    folder = registry / "cache"
    folder.mkdir(parents=True)
    dest = folder / "clip.bin"
    file = examples.File("clip.bin", "https://fixtures.invalid/clip.bin", "", len(BLOB), hashlib.sha256(BLOB).hexdigest())
    second_open = Event()
    first_open = Event()
    first_done = Event()
    assigned = 0
    guard = Lock()

    class Reply(io.BytesIO):
        def __init__(self, order):
            super().__init__(BLOB)
            self.order = order
            self.first_read = True

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def read(self, size=-1):
            if self.first_read:
                self.first_read = False
                if self.order == 0:
                    assert second_open.wait(2)
                else:
                    second_open.set()
                    assert first_done.wait(2)
            return super().read(size)

    class Opener:
        def open(self, request, timeout=None):
            nonlocal assigned
            with guard:
                order = assigned
                assigned += 1
            if order == 0:
                first_open.set()
            return Reply(order)

    monkeypatch.setattr(examples.urllib.request, "build_opener", lambda *args: Opener())

    def download(order):
        try:
            examples._download(file.url, file, dest, None)
        finally:
            if order == 0:
                first_done.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(download, 0)]
        assert first_open.wait(2)
        futures.append(pool.submit(download, 1))
        for future in futures:
            future.result()
    assert dest.read_bytes() == BLOB
    assert not list(folder.glob("*.part*"))


def test_official_404_falls_back_to_mirror(server, registry):
    _manifest(registry, f"{server}/missing.bin", mirror=f"{server}/clip.bin")
    assert examples.fetch("synthetic").read_bytes() == BLOB


def test_fetch_refuses_a_cache_destination_inside_the_repository(server, registry, monkeypatch):
    _manifest(registry, f"{server}/clip.bin")
    inside = Path(__file__).resolve().parents[1] / ".example-cache-test"
    monkeypatch.setattr(examples, "cache_dir", lambda slug=None: inside / slug if slug else inside)
    with pytest.raises(RushesError) as exc:
        examples.fetch("synthetic")
    assert exc.value.kind == "usage" and "repository" in exc.value.message
    assert not inside.exists()


def test_list_is_offline_and_cli_prints_licence(server, registry, monkeypatch, capsys):
    _manifest(registry, f"{server}/clip.bin")

    def no_network(*args, **kwargs):
        raise AssertionError("list must not open a URL")

    monkeypatch.setattr("urllib.request.OpenerDirector.open", no_network)
    rows = examples.listing()
    assert rows == [
        {
            "slug": "synthetic",
            "licence": "CC0-1.0",
            "attribution": "Synthetic fixture; no attribution required.",
            "files": 1,
            "fetched": False,
        }
    ]
    assert main(["examples", "list", "--json"]) == 0
    env = json.loads(capsys.readouterr().out)
    assert env["data"][0]["licence"] == "CC0-1.0"
    assert main(["examples", "list"]) == 0
    assert "CC0-1.0" in capsys.readouterr().out


def test_manifest_rejects_paths_and_urls_that_can_carry_credentials(server, registry):
    _manifest(registry, f"{server}/clip.bin")
    with pytest.raises(RushesError):
        examples.load_manifest("../synthetic")
    media = registry / "synthetic" / "media.toml"
    media.write_text(media.read_text().replace("://", "://credential@"))
    with pytest.raises(RushesError) as exc:
        examples.load_manifest("synthetic")
    assert "credentials" in exc.value.message


def test_manifest_rejects_signed_queries_and_noncanonical_hashes(server, registry):
    _manifest(registry, f"{server}/clip.bin?X-Amz-Credential=temporary")
    with pytest.raises(RushesError) as exc:
        examples.load_manifest("synthetic")
    assert "credentials" in exc.value.message
    media = registry / "synthetic" / "media.toml"
    media.write_text(media.read_text().replace(hashlib.sha256(BLOB).hexdigest(), hashlib.sha256(BLOB).hexdigest().upper()))
    with pytest.raises(RushesError) as exc:
        examples.load_manifest("synthetic")
    assert "lowercase" in exc.value.message


def test_examples_parser_has_required_nested_commands():
    parser = build_parser()
    top = next(action for action in parser._actions if action.dest == "cmd")  # noqa: SLF001
    examples_parser = top.choices["examples"]
    actions = next(action for action in examples_parser._actions if action.dest == "action")  # noqa: SLF001
    assert isinstance(actions, argparse._SubParsersAction)  # noqa: SLF001
    assert set(actions.choices) == {"list", "fetch", "check"}
    assert parser.parse_args(["examples", "fetch", "synthetic"]).slug == "synthetic"
