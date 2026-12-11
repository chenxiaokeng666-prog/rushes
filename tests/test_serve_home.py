# ruff: noqa: F811  (pytest fixtures imported from test_serve_api and taken by name)
"""rushes serve, the home page's "New project" flow: the profile list, a new take folder, its file list, uploads into
it and the bundled sample take. Every write stays under the root, never overwrites and never follows a link."""

import os
from pathlib import Path

import pytest

pytest.importorskip("starlette")
pytest.importorskip("httpx")

from rushes.serve import app as serve_app  # noqa: E402
from rushes.serve import home, spec  # noqa: E402

from .conftest import has_ffmpeg  # noqa: E402
from .test_serve_api import AUTH, PORT, make_client, root  # noqa: E402,F401

FOREIGN = {**AUTH, "Origin": "http://evil.example"}


def tree(base: Path) -> set[str]:
    return {str(p.relative_to(base)) for p in base.rglob("*")}


def no_temps(base: Path) -> None:
    assert not [p for p in base.rglob("*.part")], tree(base)


# ------------------------------------------------------------------------------------------------ profiles


def test_profiles_list(root):
    r = make_client(root).get("/api/profiles", headers=AUTH)
    assert r.status_code == 200, r.text
    env = r.json()
    assert env["command"] == "profile list" and env["ok"] is True
    names = [p["name"] for p in env["data"]]
    assert "talking-head" in names and "base" not in names
    for p in env["data"]:
        assert set(p) == {"name", "description"} and isinstance(p["description"], str)


def test_profiles_list_reads_root_profiles(root):
    (root / "profiles").mkdir()
    (root / "profiles" / "mine-xyz.toml").write_text('description = "a root profile"\n')
    data = make_client(root).get("/api/profiles", headers=AUTH).json()["data"]
    assert {"name": "mine-xyz", "description": "a root profile"} in data


# ------------------------------------------------------------------------------------------------ new take


def test_take_new_created_duplicate_and_exist_ok(root):
    c = make_client(root)
    r = c.post("/api/takes", json={"name": "My take 1"}, headers=AUTH)
    assert r.status_code == 201, r.text
    env = r.json()
    assert env["command"] == "serve take new"
    assert env["data"] == {"take": "My take 1", "path": str((root / "My take 1").resolve()), "created": True}
    assert (root / "My take 1").is_dir()
    r = c.post("/api/takes", json={"name": "My take 1"}, headers=AUTH)
    assert r.status_code == 409 and r.json()["error"]["kind"] == "locked"
    assert "exist_ok" in r.json()["error"]["fix"]
    r = c.post("/api/takes", json={"name": "My take 1", "exist_ok": True}, headers=AUTH)
    assert r.status_code == 200 and r.json()["data"]["created"] is False


def test_take_new_existing_file_is_409_even_with_exist_ok(root):
    (root / "afile").write_bytes(b"x")
    r = make_client(root).post("/api/takes", json={"name": "afile", "exist_ok": True}, headers=AUTH)
    assert r.status_code == 409


@pytest.mark.parametrize(
    "name",
    ["", "..", ".", ".hidden", "_rushes", "a/b", "../x", "a\\b", "/abs", "profiles", "PROFILES", "example", "Example",
     "x.", "x ", "a" * 129, 5, None, ["x"], "con", "NUL.txt", "a\x00b", "tab\there"],
)  # fmt: skip
def test_take_new_bad_names(root, tmp_path, name):
    before = tree(tmp_path)
    r = make_client(root).post("/api/takes", json={"name": name}, headers=AUTH)
    assert r.status_code == 400, (name, r.text)
    assert r.json()["error"]["kind"] == "usage" and r.json()["error"]["fix"]
    assert tree(tmp_path) == before


def test_take_new_unknown_keys_and_bad_exist_ok(root):
    c = make_client(root)
    assert c.post("/api/takes", json={"name": "a", "path": "/tmp"}, headers=AUTH).status_code == 400
    assert c.post("/api/takes", json={"name": "a", "exist_ok": "yes"}, headers=AUTH).status_code == 400
    assert not (root / "a").exists()


def test_take_new_symlink_refused(root, tmp_path):
    out = tmp_path / "outside"
    out.mkdir()
    (root / "linked").symlink_to(out)
    (root / "dangling").symlink_to(tmp_path / "nowhere")
    c = make_client(root)
    for name in ("linked", "dangling"):
        r = c.post("/api/takes", json={"name": name, "exist_ok": True}, headers=AUTH)
        assert r.status_code in (400, 409), r.text
    assert not (tmp_path / "nowhere").exists() and list(out.iterdir()) == []


def test_take_new_guard(root):
    c = make_client(root)
    assert c.post("/api/takes", json={"name": "a"}).status_code == 401
    assert c.post("/api/takes", json={"name": "a"}, headers=FOREIGN).status_code == 403
    assert c.post("/api/takes", content=b'{"name": "a"}', headers={**AUTH, "Content-Type": "text/plain"}).status_code == 415
    assert not (root / "a").exists()


# ------------------------------------------------------------------------------------------------ files


def test_files_lists_media_counts_other_hides_temps(root):
    t = root / "take1"
    (t / "voice.WAV").write_bytes(b"\x00" * 3)
    (t / "notes.txt").write_text("x")
    (t / ".take.mp4.abcd.part").write_bytes(b"\x00")
    (t / "sub").mkdir()
    (t / "link.mp4").symlink_to(t / "take.mp4")
    r = make_client(root).get("/api/takes/take1/files", headers=AUTH)
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert r.json()["command"] == "serve take files"
    assert d["take"] == "take1" and d["path"] == str(t.resolve()) and d["other"] == 1
    assert [(f["name"], f["kind"], f["size"]) for f in d["files"]] == [("take.mp4", "video", 10), ("voice.WAV", "audio", 3)]
    assert all(isinstance(f["mtime"], float) for f in d["files"])


def test_files_empty_folder_missing_and_symlinked(root, tmp_path):
    (root / "empty").mkdir()
    c = make_client(root)
    r = c.get("/api/takes/empty/files", headers=AUTH)
    assert r.status_code == 200 and r.json()["data"]["files"] == [] and r.json()["data"]["other"] == 0
    assert c.get("/api/takes/nope/files", headers=AUTH).status_code == 404
    out = tmp_path / "outside"
    out.mkdir()
    (out / "secret.mp4").write_bytes(b"s")
    (root / "out-link").symlink_to(out)
    (root / "in-link").symlink_to(root / "take1")
    assert c.get("/api/takes/out-link/files", headers=AUTH).status_code == 404
    assert c.get("/api/takes/in-link/files", headers=AUTH).status_code == 404
    assert c.get("/api/takes/take1/files").status_code == 401


# ------------------------------------------------------------------------------------------------ upload


def put(c, take, name, data, headers=None):
    return c.put(f"/api/takes/{take}/upload/{name}", content=data, headers={**AUTH, **(headers or {})})


def test_upload_happy_path_and_duplicate(root):
    c = make_client(root)
    data = os.urandom(3 * serve_app.UPLOAD_CHUNK // 2)
    r = put(c, "take1", "clip 2.mov", data, {"Content-Type": "video/quicktime"})
    assert r.status_code == 201, r.text
    assert r.json()["command"] == "serve upload"
    assert r.json()["data"] == {"take": "take1", "file": "clip 2.mov", "size": len(data)}
    p = root / "take1" / "clip 2.mov"
    assert p.read_bytes() == data and oct(p.stat().st_mode & 0o777) == oct(0o644 & ~_umask())
    r = put(c, "take1", "clip 2.mov", b"other")
    assert r.status_code == 409 and r.json()["error"]["kind"] == "locked"
    assert p.read_bytes() == data
    r = put(c, "take1", "take.mp4", b"other")
    assert r.status_code == 409 and (root / "take1" / "take.mp4").read_bytes() == b"\x00" * 10
    names = [f["name"] for f in c.get("/api/takes/take1/files", headers=AUTH).json()["data"]["files"]]
    assert names == ["clip 2.mov", "take.mp4"]
    no_temps(root)


def _umask() -> int:
    m = os.umask(0)
    os.umask(m)
    return m


def test_upload_empty_file(root):
    r = put(make_client(root), "take1", "silence.wav", b"")
    assert r.status_code == 201 and (root / "take1" / "silence.wav").read_bytes() == b""


@pytest.mark.parametrize("name", ["notes.txt", "x.html", "noext", ".hidden.mp4", "_x.mp4", "a.mp4.", "a.mp4 ", "con.mp4"])
def test_upload_bad_names_400(root, tmp_path, name):
    before = tree(tmp_path)
    r = put(make_client(root), "take1", name, b"abc")
    assert r.status_code == 400, (name, r.text)
    assert tree(tmp_path) == before


@pytest.mark.parametrize(
    "url",
    [
        "/api/takes/take1/upload/..%2Fx.mp4",
        "/api/takes/take1/upload/%2e%2e%2Fx.mp4",
        "/api/takes/take1/upload/%2e%2e",
        "/api/takes/take1/upload/..%5Cx.mp4",
        "/api/takes/take1/upload/%2Fetc%2Fx.mp4",
        "/api/takes/take1/upload/sub%2Fx.mp4",
        "/api/takes/..%2Ftake1/upload/x.mp4",
        "/api/takes/%2e%2e/upload/x.mp4",
        "/api/takes/take1%5C..%5C..%5Cx/upload/x.mp4",
        "/api/takes/%2Ftmp/upload/x.mp4",
    ],
)
def test_upload_traversal_writes_nothing(root, tmp_path, url):
    before = tree(tmp_path)
    r = make_client(root).put(url, content=b"abc", headers=AUTH)
    assert r.status_code in (400, 404, 405), (url, r.status_code, r.text)
    assert tree(tmp_path) == before


def test_upload_missing_take_404(root, tmp_path):
    before = tree(tmp_path)
    assert put(make_client(root), "nope", "x.mp4", b"abc").status_code == 404
    assert tree(tmp_path) == before


def test_upload_needs_content_length_411(root):
    def gen():
        yield b"abc"

    r = make_client(root).put("/api/takes/take1/upload/x.mp4", content=gen(), headers=AUTH)
    assert r.status_code == 411, r.text
    assert r.json()["error"]["kind"] == "usage"
    assert not (root / "take1" / "x.mp4").exists()
    no_temps(root)


def test_upload_body_longer_than_length_400(root):
    r = put(make_client(root), "take1", "x.mp4", b"abcdef", {"Content-Length": "3"})
    assert r.status_code == 400, r.text
    assert not (root / "take1" / "x.mp4").exists()
    no_temps(root)


def test_upload_short_body_400(root):
    r = put(make_client(root), "take1", "x.mp4", b"abc", {"Content-Length": "10"})
    assert r.status_code == 400, r.text
    assert not (root / "take1" / "x.mp4").exists()
    no_temps(root)


def test_upload_over_limit_413(root):
    r = put(make_client(root, upload_max=10), "take1", "x.mp4", b"x" * 11)
    assert r.status_code == 413 and r.json()["error"]["kind"] == "usage"
    assert put(make_client(root, upload_max=10), "take1", "y.mp4", b"x" * 10).status_code == 201
    assert not (root / "take1" / "x.mp4").exists()
    no_temps(root)


def test_upload_low_disk_507(root, monkeypatch):
    monkeypatch.setattr(serve_app, "UPLOAD_RESERVE", 1 << 62)
    r = put(make_client(root), "take1", "x.mp4", b"abc")
    assert r.status_code == 507 and r.json()["error"]["fix"]
    assert not (root / "take1" / "x.mp4").exists()
    no_temps(root)


def test_upload_concurrency_429(root, monkeypatch):
    monkeypatch.setattr(serve_app, "UPLOADS", 0)
    r = put(make_client(root), "take1", "x.mp4", b"abc")
    assert r.status_code == 429 and "another upload is running" in r.json()["error"]["message"]
    monkeypatch.setattr(serve_app, "UPLOADS", 2)
    assert put(make_client(root), "take1", "x.mp4", b"abc").status_code == 201  # the counter was released


def test_upload_guard(root):
    c = make_client(root)
    assert c.put("/api/takes/take1/upload/x.mp4", content=b"abc").status_code == 401
    assert c.put("/api/takes/take1/upload/x.mp4", content=b"abc", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert c.put("/api/takes/take1/upload/x.mp4", content=b"abc", headers=FOREIGN).status_code == 403
    bad_host = c.put("/api/takes/take1/upload/x.mp4", content=b"abc", headers={**AUTH, "Host": f"evil.example:{PORT}"})
    assert bad_host.status_code == 421
    assert not (root / "take1" / "x.mp4").exists()


def test_upload_into_symlinked_take_refused(root, tmp_path):
    out = tmp_path / "outside"
    out.mkdir()
    (root / "out-link").symlink_to(out)
    (root / "in-link").symlink_to(root / "take1")
    c = make_client(root)
    assert put(c, "out-link", "x.mp4", b"abc").status_code == 404
    assert put(c, "in-link", "x.mp4", b"abc").status_code == 404
    assert list(out.iterdir()) == [] and not (root / "take1" / "x.mp4").exists()


def test_upload_publish_race_keeps_existing(root, monkeypatch):
    """A file that appears between the check and the publish is never replaced (the hard link fails)."""
    real = home.Folder.publish

    def racing(self, temp, name):
        (root / "take1" / name).write_bytes(b"first")
        return real(self, temp, name)

    monkeypatch.setattr(home.Folder, "publish", racing)
    r = put(make_client(root), "take1", "x.mp4", b"second")
    assert r.status_code == 409, r.text
    assert (root / "take1" / "x.mp4").read_bytes() == b"first"
    no_temps(root)


# ------------------------------------------------------------------------------------------------ example


@pytest.fixture
def sample(tmp_path, monkeypatch):
    src = tmp_path / "bundled" / "sample-take"
    src.mkdir(parents=True)
    (src / "take.mp4").write_bytes(b"\x01" * 32)
    (src / "transcript.json").write_text("{}")
    monkeypatch.setattr(spec, "example_source", lambda: src)
    return src


def test_example_copies_then_reports_existing(root, sample):
    c = make_client(root)
    r = c.post("/api/takes/example", json={}, headers=AUTH)
    assert r.status_code == 201, r.text
    assert r.json()["command"] == "serve example"
    dst = root / "sample-take"
    assert r.json()["data"] == {"take": "sample-take", "path": str(dst.resolve()), "created": True}
    assert (dst / "take.mp4").read_bytes() == b"\x01" * 32 and (dst / "transcript.json").read_text() == "{}"
    (dst / "take.mp4").write_bytes(b"edited")
    r = c.post("/api/takes/example", json={}, headers=AUTH)
    assert r.status_code == 200 and r.json()["data"]["created"] is False
    assert (dst / "take.mp4").read_bytes() == b"edited"
    no_temps(root)
    assert any(t["take"] == "sample-take" for t in c.get("/api/takes", headers=AUTH).json()["data"])


def test_example_missing_source_501(root, tmp_path, monkeypatch):
    monkeypatch.setattr(spec, "example_source", lambda: tmp_path / "not-installed")
    r = make_client(root).post("/api/takes/example", json={}, headers=AUTH)
    assert r.status_code == 501 and "not in this install" in r.json()["error"]["message"]
    assert not (root / "sample-take").exists()
    caps = make_client(root).get("/api/contract", headers=AUTH).json()["data"]["serve"]["capabilities"]
    assert caps["example"] is False


def test_example_refuses_link_and_body(root, sample, tmp_path):
    c = make_client(root)
    assert c.post("/api/takes/example", json={"x": 1}, headers=AUTH).status_code == 400
    out = tmp_path / "outside"
    out.mkdir()
    (root / "sample-take").symlink_to(out)
    assert c.post("/api/takes/example", json={}, headers=AUTH).status_code == 409
    assert list(out.iterdir()) == []
    assert c.post("/api/takes/example", json={}).status_code == 401


def test_bundled_sample_exists_in_checkout():
    assert (spec.example_source() / "take.mp4").is_file()


# ------------------------------------------------------------------------------------------------ contract


def test_capabilities_and_endpoints(root, sample):
    sv = make_client(root).get("/api/contract", headers=AUTH).json()["data"]["serve"]
    caps = sv["capabilities"]
    assert caps["new_take"] is True and caps["upload"] is True and caps["example"] is True
    paths = {(e["method"], e["path"], e["command"]) for e in sv["endpoints"]}
    assert ("GET", "/api/profiles", "profile list") in paths
    for m, p in (("POST", "/api/takes"), ("POST", "/api/takes/example"), ("GET", "/api/takes/{take}/files")):
        assert (m, p, None) in paths
    assert ("PUT", "/api/takes/{take}/upload/{name}", None) in paths


# ------------------------------------------------------------------------------------------------ waveform before a run


def _lavfi(out: Path, *inputs: str, extra: tuple[str, ...] = ()) -> Path:
    import subprocess

    args = ["ffmpeg", "-v", "error", "-y"]
    for i in inputs:
        args += ["-f", "lavfi", "-i", i]
    subprocess.run([*args, "-t", "1", *extra, str(out)], check=True, capture_output=True)
    return out


needs_ffmpeg = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")


@pytest.fixture
def counted(monkeypatch):
    from rushes.serve import media

    calls = []
    real = media._base_peaks

    def count(*a, **k):
        calls.append(a[1])
        return real(*a, **k)

    monkeypatch.setattr(media, "_base_peaks", count)
    return calls


@needs_ffmpeg
def test_peaks_fall_back_to_source_and_cache(tmp_path, counted):
    root = tmp_path / "root"
    (root / "clip").mkdir(parents=True)
    _lavfi(root / "clip" / "take.mp4", "color=c=gray:s=64x36:r=10", "sine=frequency=440:sample_rate=8000", extra=("-shortest",))
    c = make_client(root)
    r = c.get("/api/takes/clip/data/peaks", params={"n": 200}, headers=AUTH)
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert d["from"] == "source" and d["source"] == "take.mp4" and d["schema"] == "rushes.peaks/1"
    assert len(d["peaks"]) == 200 and max(hi for _, hi in d["peaks"]) > 0.1 and 0.9 < d["duration"] < 1.2
    cache = list((root / "clip" / "_rushes" / "talking-head" / "work" / "peaks").glob("source-*.json"))
    assert len(cache) == 1 and len(cache[0].stem) == len("source-") + 12 + 1 + 12
    again = c.get("/api/takes/clip/data/peaks", params={"n": 200}, headers=AUTH).json()["data"]
    assert again == d and counted == ["take.mp4"]  # the second answer came from the cache
    no_temps(root)
    assert not [p for p in cache[0].parent.iterdir() if p.name.startswith(".")]


@needs_ffmpeg
def test_peaks_prefer_master(tmp_path, counted):
    root = tmp_path / "root"
    out = root / "clip" / "_rushes" / "talking-head" / "out"
    out.mkdir(parents=True)
    _lavfi(root / "clip" / "take.mp4", "color=c=gray:s=64x36:r=10", "sine=frequency=440:sample_rate=8000", extra=("-shortest",))
    _lavfi(out / "master.mp4", "color=c=gray:s=64x36:r=10", "sine=frequency=220:sample_rate=8000", extra=("-shortest",))
    d = make_client(root).get("/api/takes/clip/data/peaks", params={"n": 100}, headers=AUTH).json()["data"]
    assert d["from"] == "master" and d["source"] == "out/master.mp4"


@needs_ffmpeg
def test_peaks_audio_file_and_no_audio(tmp_path, counted):
    root = tmp_path / "root"
    (root / "silent").mkdir(parents=True)
    _lavfi(root / "silent" / "take.mp4", "color=c=gray:s=64x36:r=10")
    c = make_client(root)
    r = c.get("/api/takes/silent/data/peaks", headers=AUTH)
    assert r.status_code == 404 and r.json()["error"]["message"] == "no audio track", r.text
    assert r.json()["error"]["kind"] == "usage" and counted == []
    _lavfi(root / "silent" / "voice.wav", "sine=frequency=300:sample_rate=8000")
    d = c.get("/api/takes/silent/data/peaks", headers=AUTH).json()["data"]
    assert d["from"] == "source" and d["source"] == "voice.wav"


def test_peaks_unknown_or_traversal_take_404(root, tmp_path):
    out = tmp_path / "outside"
    out.mkdir()
    (root / "out-link").symlink_to(out)
    c = make_client(root)
    for take in ("nope", "out-link", "..", "%2e%2e", "..%2Fx"):
        assert c.get(f"/api/takes/{take}/data/peaks", headers=AUTH).status_code == 404, take
    assert list(out.iterdir()) == []


# ------------------------------------------------------------------------------------------------ source media


def test_source_range_head_and_types(root):
    data = bytes(range(256)) * 4
    (root / "take1" / "clip one.mov").write_bytes(data)
    c = make_client(root)
    r = c.get("/media/take1/source/clip one.mov", headers=AUTH)
    assert r.status_code == 200 and r.content == data and r.headers["content-type"] == "video/quicktime"
    assert "no-store" in r.headers["cache-control"] and r.headers["accept-ranges"] == "bytes"
    assert r.headers["x-content-type-options"] == "nosniff"
    r = c.get("/media/take1/source/clip one.mov", headers={**AUTH, "Range": "bytes=10-19"})
    assert r.status_code == 206 and r.content == data[10:20] and r.headers["content-range"] == f"bytes 10-19/{len(data)}"
    r = c.head("/media/take1/source/clip one.mov", headers=AUTH)
    assert r.status_code == 200 and r.content == b"" and r.headers["content-length"] == str(len(data))
    r = c.get("/media/take1/source/take.mp4", headers=AUTH)
    assert r.status_code == 200 and r.headers["content-type"] == "video/mp4" and r.content == b"\x00" * 10


def test_source_refusals(root, tmp_path):
    t = root / "take1"
    (t / "notes.txt").write_text("x")
    (t / "page.html").write_text("<script>")
    out = tmp_path / "outside"
    out.mkdir()
    (out / "secret.mp4").write_bytes(b"secret")
    (t / "away.mp4").symlink_to(out / "secret.mp4")
    (t / "inside.mp4").symlink_to(t / "take.mp4")
    (t / "_rushes" / "talking-head" / "out").mkdir(parents=True)
    (t / "_rushes" / "talking-head" / "out" / "master.mp4").write_bytes(b"m")
    (root / "linked").symlink_to(out)
    c = make_client(root)
    for path in (
        "/media/take1/source/notes.txt",
        "/media/take1/source/page.html",
        "/media/take1/source/away.mp4",
        "/media/take1/source/inside.mp4",
        "/media/take1/source/_rushes%2Ftalking-head%2Fout%2Fmaster.mp4",
        "/media/take1/source/..%2F..%2Foutside%2Fsecret.mp4",
        "/media/take1/source/%2e%2e",
        "/media/take1/source/..%5Ctake1%5Ctake.mp4",
        "/media/..%2Foutside/source/secret.mp4",
        "/media/linked/source/secret.mp4",
        "/media/nope/source/take.mp4",
        "/media/take1/source/missing.mp4",
        "/media/take1/source/.hidden.mp4",
    ):
        r = c.get(path, headers=AUTH)
        assert r.status_code == 404, (path, r.status_code)
        assert b"secret" not in r.content
    assert c.get("/media/take1/source/take.mp4").status_code == 401
    assert c.get("/media/take1/source/take.mp4", headers=FOREIGN).status_code == 403
    # the run's own media keep working beside the source routes
    assert c.get("/media/take1/talking-head/master", headers=AUTH).status_code == 200


@pytest.fixture
def poster_calls(monkeypatch):
    from rushes.serve import media

    calls = []
    real = media._poster_frame

    def count(src, at):
        calls.append((src.name, at))
        return real(src, at)

    monkeypatch.setattr(media, "_poster_frame", count)
    return calls


@needs_ffmpeg
def test_source_poster_cached(tmp_path, poster_calls):
    root = tmp_path / "root"
    (root / "clip").mkdir(parents=True)
    _lavfi(root / "clip" / "take.mp4", "testsrc=s=1600x900:r=10", extra=("-pix_fmt", "yuv420p"))
    c = make_client(root)
    r = c.get("/media/clip/source/take.mp4/poster.jpg", headers=AUTH)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "image/jpeg" and r.content[:2] == b"\xff\xd8"
    import io

    from PIL import Image

    assert Image.open(io.BytesIO(r.content)).size[0] == 1280
    again = c.get("/media/clip/source/take.mp4/poster.jpg", headers=AUTH)
    assert again.content == r.content and len(poster_calls) == 1  # from the cache
    assert len(poster_calls[0]) == 2 and abs(poster_calls[0][1] - 0.1) < 1e-6  # 10% of a 1 s clip
    assert c.get("/media/clip/source/take.mp4/poster.jpg", params={"at": "0.5"}, headers=AUTH).status_code == 200
    assert len(poster_calls) == 2
    assert c.get("/media/clip/source/take.mp4/poster.jpg", params={"at": "-1"}, headers=AUTH).status_code == 400
    cached = list((root / "clip" / "_rushes" / "_posters").glob("*.jpg"))
    assert len(cached) == 2 and all(len(p.stem) == 16 for p in cached)
    assert [t["take"] for t in c.get("/api/takes", headers=AUTH).json()["data"]] == ["clip"]
    assert c.get("/api/takes", headers=AUTH).json()["data"][0]["profiles"] == []  # _posters is no run folder


@needs_ffmpeg
def test_source_poster_audio_only_404(tmp_path, poster_calls):
    root = tmp_path / "root"
    (root / "clip").mkdir(parents=True)
    _lavfi(root / "clip" / "voice.wav", "sine=frequency=300:sample_rate=8000")
    r = make_client(root).get("/media/clip/source/voice.wav/poster.jpg", headers=AUTH)
    assert r.status_code == 404 and r.json()["error"]["message"] == "no video stream" and poster_calls == []


def test_source_poster_refusals(root, tmp_path):
    out = tmp_path / "outside"
    out.mkdir()
    (out / "secret.mp4").write_bytes(b"secret")
    (root / "take1" / "away.mp4").symlink_to(out / "secret.mp4")
    c = make_client(root)
    for path in ("/media/take1/source/away.mp4/poster.jpg", "/media/nope/source/x.mp4/poster.jpg",
                 "/media/take1/source/notes.txt/poster.jpg", "/media/take1/source/..%2Fx.mp4/poster.jpg"):  # fmt: skip
        assert c.get(path, headers=AUTH).status_code == 404, path
    assert c.get("/media/take1/source/take.mp4/poster.jpg").status_code == 401
    assert not (root / "take1" / "_rushes").exists()


def test_source_capability(root):
    caps = make_client(root).get("/api/contract", headers=AUTH).json()["data"]["serve"]["capabilities"]
    assert caps["source_media"] is True


# ------------------------------------------------------------------------------------------------ review fixes


def test_small_json_bodies_413(root):
    c = make_client(root)
    big = b'{"name": "' + b"x" * (serve_app.SMALL_BODY + 10) + b'"}'
    for url in ("/api/takes", "/api/takes/example"):
        r = c.post(url, content=big, headers={**AUTH, "Content-Type": "application/json"})
        assert r.status_code == 413 and r.json()["error"]["kind"] == "usage", (url, r.status_code)
        r = c.post(url, content=iter([big[:70000], big[70000:]]), headers={**AUTH, "Content-Type": "application/json"})
        assert r.status_code == 413, (url, "chunked", r.status_code)  # no Content-Length: refused while it streams
    assert c.post("/api/takes", json={"name": "ok"}, headers=AUTH).status_code == 201
    assert not (root / "xxxx").exists() and sorted(p.name for p in root.iterdir()) == ["ok", "take1"]


async def _asgi_put(app, take, name, chunks, length):
    """One PUT driven straight through the ASGI app, its body fed by the async iterator ``chunks``."""
    headers = {**AUTH, "Host": f"127.0.0.1:{PORT}", "Content-Length": str(length)}
    path = f"/api/takes/{take}/upload/{name}"
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "PUT", "path": path,
        "raw_path": path.encode(), "query_string": b"", "scheme": "http", "root_path": "", "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", PORT), "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
    }  # fmt: skip
    it, status, done = chunks.__aiter__(), [], [False]

    async def receive():
        if done[0]:
            return {"type": "http.disconnect"}
        try:
            return {"type": "http.request", "body": await it.__anext__(), "more_body": True}
        except StopAsyncIteration:
            done[0] = True
            return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg):
        if msg["type"] == "http.response.start":
            status.append(msg["status"])

    await app(scope, receive, send)
    return status[0]


def _free(monkeypatch, free_over_reserve):
    import shutil
    from collections import namedtuple

    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(serve_app, "UPLOAD_RESERVE", 1000)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(1 << 40, 0, 1000 + free_over_reserve))


async def _bytes(*parts):
    for p in parts:
        yield p


def test_uploads_reserve_free_space_together(root, monkeypatch):
    """Two uploads in flight each fit the free space alone, not together: the second is a 507."""
    import asyncio

    _free(monkeypatch, 15)
    app = make_client(root).app

    async def main():
        gate, started = asyncio.Event(), asyncio.Event()

        async def slow():
            yield b"a" * 5
            started.set()
            await gate.wait()
            yield b"a" * 5

        first = asyncio.create_task(_asgi_put(app, "take1", "a.mp4", slow(), 10))
        await asyncio.wait_for(started.wait(), 10)
        second = await _asgi_put(app, "take1", "b.mp4", _bytes(b"b" * 10), 10)
        gate.set()
        done = await first
        third = await _asgi_put(app, "take1", "c.mp4", _bytes(b"c" * 10), 10)  # the reservation went with the first
        return done, second, third

    assert asyncio.run(main()) == (201, 507, 201)
    assert not (root / "take1" / "b.mp4").exists()
    no_temps(root)


def test_upload_reservation_released_when_cancelled_or_failed(root, monkeypatch):
    import asyncio

    _free(monkeypatch, 15)
    app = make_client(root).app

    async def main():
        started = asyncio.Event()

        async def stuck():
            yield b"a" * 5
            started.set()
            await asyncio.sleep(60)
            yield b"a" * 5

        task = asyncio.create_task(_asgi_put(app, "take1", "a.mp4", stuck(), 10))
        await asyncio.wait_for(started.wait(), 10)
        task.cancel()  # the client went away
        with pytest.raises(asyncio.CancelledError):
            await task
        short = await _asgi_put(app, "take1", "b.mp4", _bytes(b"x" * 4), 10)  # ends short: 400
        return short, await _asgi_put(app, "take1", "c.mp4", _bytes(b"c" * 10), 10)

    assert asyncio.run(main()) == (400, 201)
    no_temps(root)


def _link_fails(monkeypatch, then=None):
    def boom(*a, **k):
        if then:
            then()
        raise OSError(1, "hard links not supported")

    monkeypatch.setattr(home.os, "link", boom)


def test_publish_without_hard_links_uses_noreplace_rename(root, monkeypatch):
    if home._renameat2() is None:
        pytest.skip("no renameat2")
    _link_fails(monkeypatch)
    r = put(make_client(root), "take1", "x.mp4", b"hello")
    assert r.status_code == 201, r.text
    assert (root / "take1" / "x.mp4").read_bytes() == b"hello"
    no_temps(root)


def test_publish_without_hard_links_race_keeps_existing(root, monkeypatch):
    """The name appears after the hard link failed and before the rename: the rename refuses, nothing is replaced."""
    if home._renameat2() is None:
        pytest.skip("no renameat2")
    _link_fails(monkeypatch, then=lambda: (root / "take1" / "x.mp4").write_bytes(b"first"))
    r = put(make_client(root), "take1", "x.mp4", b"second")
    assert r.status_code == 409 and r.json()["error"]["kind"] == "locked", r.text
    assert (root / "take1" / "x.mp4").read_bytes() == b"first"
    no_temps(root)


def test_publish_without_any_safe_primitive_fails_safely(root, monkeypatch):
    _link_fails(monkeypatch, then=lambda: (root / "take1" / "x.mp4").write_bytes(b"first"))
    monkeypatch.setattr(home, "_renameat2", lambda: None)
    r = put(make_client(root), "take1", "x.mp4", b"second")
    assert r.status_code == 500 and "cannot publish a file safely" in r.json()["error"]["message"], r.text
    assert r.json()["error"]["fix"]
    assert (root / "take1" / "x.mp4").read_bytes() == b"first"
    no_temps(root)


def test_peak_agg_matches_a_plain_reduction():
    import numpy as np

    from rushes.serve import media

    rng = np.random.default_rng(1)
    for n, base in ((10, 8), (1000, 8), (10007, 16), (100003, 64)):
        data = rng.integers(-32768, 32767, n, dtype=np.int16)
        agg = media.PeakAgg(base)
        i = 0
        while i < n:  # odd chunk sizes
            k = int(rng.integers(1, 700))
            agg.feed(data[i : i + k])
            i += k
            assert len(agg.lo) <= agg.cap  # bounded whatever has been fed
        assert agg.n == n
        full = n // agg.w
        ref = data[: full * agg.w].reshape(full, agg.w) if full else np.empty((0, agg.w), np.int16)
        got = len(agg.lo)
        assert got == full
        assert (agg.lo == ref.min(axis=1)).all() and (agg.hi == ref.max(axis=1)).all()
        out = agg.result()
        assert 0 < len(out) <= base or n < base
        assert min(a for a, _ in out) == round(int(data.min()) / 32768, 4)
        assert max(b for _, b in out) == round(int(data.max()) / 32768, 4)


def test_base_peaks_streams_in_bounded_memory(monkeypatch):
    import numpy as np

    from rushes.serve import media

    seen = {}

    def fake_run(cmd, *, timeout, sink=None, **k):
        assert sink is not None and "max_out" not in k  # streamed, not captured
        total = 0
        agg_lens = []
        for _i in range(400):  # 400 odd-sized chunks, ~52 MB of 16 bit samples at ~130 KB each, never held together
            chunk = (np.arange(65537, dtype=np.int64) % 20000 - 10000).astype("<i2").tobytes()[:131073]
            sink(chunk)
            total += len(chunk)
            agg_lens.append(1)
        seen["bytes"] = total
        return 0, b""

    monkeypatch.setattr(media, "_run", fake_run)
    monkeypatch.setattr(media, "_ffmpeg", lambda: "ffmpeg")
    doc = media._base_peaks(Path("x.mp4"), "x.mp4", {})
    assert seen["bytes"] > 50_000_000 and 0 < len(doc["peaks"]) <= media.PEAK_BASE
    assert doc["duration"] == round((seen["bytes"] // 2) / media.PEAK_RATE, 3)


def test_run_times_out_kills_and_caps_output():
    import time

    from rushes.contract import RushesError
    from rushes.serve import media

    t0 = time.monotonic()
    with pytest.raises(RushesError, match="took longer"):
        media._run(["sleep", "30"], timeout=0.3)
    assert time.monotonic() - t0 < 10
    with pytest.raises(RushesError, match="more than 1000 bytes"):
        media._run(["yes"], timeout=20, max_out=1000)
    rc, data = media._run(["echo", "hi"], timeout=10, max_out=100)
    assert rc == 0 and data == b"hi\n"


def test_source_jobs_are_bounded(monkeypatch):
    import threading

    from rushes.serve import media

    active, peak, lock = [0], [0], threading.Lock()
    real = media.subprocess.Popen

    def counting(*a, **k):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        return real(*a, **k)

    monkeypatch.setattr(media.subprocess, "Popen", counting)

    def one():
        try:
            media._run(["sleep", "0.3"], timeout=10)
        finally:
            with lock:
                active[0] -= 1

    ts = [threading.Thread(target=one) for _ in range(6)]
    [t.start() for t in ts]
    [t.join(30) for t in ts]
    assert 1 <= peak[0] <= media.SOURCE_JOBS, peak


def test_single_flight_runs_once():
    import threading

    from rushes.serve import media

    calls, gate = [], threading.Event()

    def work():
        calls.append(1)
        gate.wait(5)
        return "done"

    out = []
    ts = [threading.Thread(target=lambda: out.append(media.single_flight("k", work))) for _ in range(4)]
    ts[0].start()
    while not calls:
        pass
    [t.start() for t in ts[1:]]
    gate.set()
    [t.join(10) for t in ts]
    assert out == ["done"] * 4 and len(calls) == 1
    assert media.single_flight("k", lambda: "again") == "again"  # not remembered afterwards


def test_lru_is_bounded():
    from rushes.serve import media

    lru = media._LRU(2)
    for k in "abc":
        lru.put(k, k)
    assert lru.get("a") is None and lru.get("b") == "b" and lru.get("c") == "c"
    assert media._AUDIO_STREAMS.size <= 1024 and media._LRU(3).size == 3


def test_cache_prune_keeps_newest_and_same_source_only(tmp_path):
    from rushes.serve import media

    base = tmp_path / "take"
    base.mkdir()
    segs = ["_rushes", "p", "work", "peaks"]
    d = base.joinpath(*segs)
    media._cache_beneath(base, segs, "source-aa-1.json", "{}", prune=("source-aa-", ".json", 1))
    media._cache_beneath(base, segs, "source-bb-1.json", "{}", prune=("source-bb-", ".json", 1))
    media._cache_beneath(base, segs, "source-aa-2.json", "{}", prune=("source-aa-", ".json", 1))
    assert sorted(p.name for p in d.iterdir()) == ["source-aa-2.json", "source-bb-1.json"]
    for i in range(6):
        media._cache_beneath(base, segs, f"{i}.jpg", b"x", prune=("", ".jpg", 3))
        os.utime(d / f"{i}.jpg", (1000 + i, 1000 + i))
    assert sorted(p.name for p in d.glob("*.jpg")) == ["3.jpg", "4.jpg", "5.jpg"]  # the oldest went first
    assert (d / "source-bb-1.json").exists()


@needs_ffmpeg
def test_poster_at_is_whole_seconds_and_head_has_no_body(tmp_path, poster_calls):
    root = tmp_path / "root"
    (root / "clip").mkdir(parents=True)
    _lavfi(root / "clip" / "take.mp4", "testsrc=s=320x180:r=10", extra=("-pix_fmt", "yuv420p"))
    c = make_client(root)
    h = c.head("/media/clip/source/take.mp4/poster.jpg", params={"at": "0.2"}, headers=AUTH)
    assert h.status_code == 200 and h.content == b"" and h.headers["content-type"] == "image/jpeg"
    g = c.get("/media/clip/source/take.mp4/poster.jpg", params={"at": "0.9"}, headers=AUTH)  # same whole second
    assert g.status_code == 200 and g.content[:2] == b"\xff\xd8"
    assert int(h.headers["content-length"]) == len(g.content)
    assert len(poster_calls) == 1  # HEAD made it, GET (0.9 -> 0 s too) read the cache
    assert len(list((root / "clip" / "_rushes" / "_posters").glob("*.jpg"))) == 1


@needs_ffmpeg
def test_source_is_read_through_the_held_descriptor(tmp_path):
    """The file opened beneath the take folder is the file processed, even when its name is swapped afterwards."""
    from rushes.media import video_stream
    from rushes.serve import media

    take = tmp_path / "clip"
    take.mkdir()
    _lavfi(take / "a.mp4", "testsrc=s=320x180:r=10", extra=("-pix_fmt", "yuv420p"))
    _lavfi(tmp_path / "b.mp4", "testsrc=s=64x36:r=10", extra=("-pix_fmt", "yuv420p"))
    with media.open_src(take, "a.mp4") as src:
        assert src.pass_fds and src.arg != str(src.path)  # handed the descriptor, not the name
        os.replace(tmp_path / "b.mp4", take / "a.mp4")  # the name now names another file
        assert video_stream(media.probe_file(src))["width"] == 320
        assert media._poster_frame(src, 0)[:2] == b"\xff\xd8"
    with media.open_src(take, "a.mp4") as src:
        assert video_stream(media.probe_file(src))["width"] == 64
