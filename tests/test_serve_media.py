"""rushes serve: media with Range, the draft 404, live frames, before / after frames and waveform peaks."""

import io
import json
import os

import pytest

pytest.importorskip("starlette")

from PIL import Image  # noqa: E402

from .conftest import has_ffmpeg  # noqa: E402
from .test_serve_api import AUTH, make_client, serve_layout  # noqa: E402

M = "/media/take/talking-head"
pytestmark = pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")


@pytest.fixture
def served(sample_run):
    return serve_layout(sample_run)


def test_master_range(served):
    c = make_client(served)
    master = served / "take" / "_rushes" / "talking-head" / "out" / "master.mp4"
    size = master.stat().st_size
    r = c.get(f"{M}/master", headers=AUTH)
    assert r.status_code == 200 and r.headers["accept-ranges"] == "bytes" and len(r.content) == size
    r = c.get(f"{M}/master", headers={**AUTH, "Range": "bytes=100-199"})
    assert r.status_code == 206 and r.headers["content-range"] == f"bytes 100-199/{size}"
    assert r.content == master.read_bytes()[100:200]
    r = c.get(f"{M}/master", headers={**AUTH, "Range": f"bytes={size + 10}-"})
    assert r.status_code == 416


def test_draft_404_with_fix_then_served(served):
    c = make_client(served)
    r = c.get(f"{M}/draft", headers=AUTH)
    assert r.status_code == 404 and "draft" in r.json()["error"]["fix"]
    d = served / "take" / "_rushes" / "talking-head" / "work" / "draft"
    d.mkdir(parents=True)
    (d / "draft.mp4").write_bytes(b"draftbytes")
    assert c.get(f"{M}/draft", headers={**AUTH, "Range": "bytes=0-4"}).content == b"draft"


def test_preview_from_events(served):
    c = make_client(served)
    run = served / "take" / "_rushes" / "talking-head"
    previews = [json.loads(x) for x in (run / "work" / "events.ndjson").read_text().splitlines()]
    paths = [e["path"] for e in previews if e["type"] == "preview"]
    assert "out/contact.jpg" in paths
    for p in paths:
        r = c.get(f"{M}/preview/{p}", headers=AUTH)
        assert r.status_code == 200 and r.content == (run / p).read_bytes(), p


def test_live_frame(served):
    c = make_client(served)
    assert c.get(f"{M}/live/matte.jpg", headers=AUTH).status_code == 404
    live = served / "take" / "_rushes" / "talking-head" / "work" / "live"
    live.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (480, 270)).save(live / "matte.jpg")
    r = c.get(f"{M}/live/matte.jpg", headers=AUTH)
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store" and r.content[:2] == b"\xff\xd8"
    assert c.get(f"{M}/live/..%2Fedl.json", headers=AUTH).status_code == 404


def test_before_after_render(served):
    c = make_client(served)
    r = c.get(f"{M}/beforeafter/render", params={"at": 3.0, "h": 180}, headers=AUTH)
    assert r.status_code == 200 and r.headers["content-type"] == "image/png", r.text[:300]
    side = Image.open(io.BytesIO(r.content))
    before = Image.open(
        io.BytesIO(c.get(f"{M}/beforeafter/render", params={"at": 3.0, "h": 180, "view": "before"}, headers=AUTH).content)
    )
    after = Image.open(
        io.BytesIO(c.get(f"{M}/beforeafter/render", params={"at": 3.0, "h": 180, "view": "after"}, headers=AUTH).content)
    )
    assert side.height == before.height == after.height == 180
    assert side.width == before.width + after.width + 2


def test_before_after_errors(served):
    c = make_client(served)
    assert c.get(f"{M}/beforeafter/captions", params={"at": 1}, headers=AUTH).status_code == 404
    assert c.get(f"{M}/beforeafter/render", params={"at": 9999}, headers=AUTH).status_code == 400
    assert c.get(f"{M}/beforeafter/render", params={"at": "x"}, headers=AUTH).status_code == 400
    assert c.get(f"{M}/beforeafter/render", params={"at": 1, "view": "x"}, headers=AUTH).status_code == 400
    assert c.get(f"{M}/beforeafter/render", params={"at": 1, "h": 5000}, headers=AUTH).status_code == 400
    r = c.get(f"{M}/beforeafter/skin", params={"at": 1}, headers=AUTH)
    assert r.status_code == 404 and r.json()["error"]["fix"]


def test_before_after_refuses_source_outside_root(served, tmp_path):
    run = served / "take" / "_rushes" / "talking-head" / "work"
    edl = json.loads((run / "edl.json").read_text())
    edl["source"] = str(tmp_path.parent / "elsewhere.mp4")
    (run / "edl.json").write_text(json.dumps(edl))
    r = make_client(served).get(f"{M}/beforeafter/render", params={"at": 1, "view": "before"}, headers=AUTH)
    assert r.status_code == 404


def test_peaks_cached(served):
    c = make_client(served)
    r = c.get("/api/takes/take/data/peaks", params={"n": 500}, headers=AUTH)
    assert r.status_code == 200, r.text[:300]
    d = r.json()["data"]
    assert d["schema"] == "rushes.peaks/1" and d["source"] == "out/master.mp4" and len(d["peaks"]) == 500
    assert d["from"] == "master"
    assert all(-1 <= lo <= hi <= 1 for lo, hi in d["peaks"]) and max(hi for _, hi in d["peaks"]) > 0.01
    cache = served / "take" / "_rushes" / "talking-head" / "work" / "peaks.json"
    m = cache.stat().st_mtime_ns
    assert c.get("/api/takes/take/data/peaks", params={"n": 500}, headers=AUTH).json()["data"] == d
    assert cache.stat().st_mtime_ns == m  # served from the cache
    d100 = c.get("/api/takes/take/data/peaks", params={"n": 100}, headers=AUTH).json()["data"]
    assert len(d100["peaks"]) == 100 and cache.stat().st_mtime_ns == m  # another n folds the cached base, no ffmpeg
    assert min(lo for lo, _ in d100["peaks"]) == min(lo for lo, _ in d["peaks"])
    assert c.get("/api/takes/take/data/peaks", params={"n": 5}, headers=AUTH).status_code == 400


# ------------------------------------------------------------------------------------------------ OBS-style multi-file take


@pytest.fixture
def obs_root(tmp_path):
    """A synthetic take shaped like an OBS recording: cam.mkv, screen.mkv, program.mkv (tiny lavfi clips)."""
    import subprocess

    take = tmp_path / "root" / "obs-take"
    take.mkdir(parents=True)
    for name, size, rate in (("cam.mkv", "320x180", 30), ("screen.mkv", "640x360", 25), ("program.mkv", "480x270", 30)):
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={size}:r={rate}:d=2", "-f", "lavfi", "-i",
                        "sine=d=2", "-shortest", "-c:v", "libx264", "-preset", "ultrafast", str(take / name)], check=True)  # fmt: skip
    return tmp_path / "root"


def test_sources_payload_includes_picture_delay_without_http(tmp_path, monkeypatch):
    from rushes.serve import app

    cam = tmp_path / "cam.mkv"
    cam.write_bytes(b"video")
    ingest = tmp_path / "ingest.json"
    ingest.write_text(
        json.dumps(
            {
                "cam": str(cam),
                "offsets": {"cam": 0.12},
                "video_delays": {"cam": {"video_delay_ms": 300, "source": "measured"}},
            }
        )
    )
    monkeypatch.setattr(app, "_probe", lambda _path: {"duration": 2.0, "width": 320, "height": 180, "fps": 30.0, "audio": 1})
    row = app._sources([cam], ingest)[0]
    assert row["offset"] == 0.12 and row["video_delay_ms"] == 300 and row["video_delay_source"] == "measured"


def test_sources_roles_before_and_after_ingest(obs_root):
    c = make_client(obs_root)
    t = c.get("/api/takes", headers=AUTH).json()["data"][0]
    by = {s["file"]: s for s in t["sources"]}
    assert {f: s["role"] for f, s in by.items()} == {"cam.mkv": "cam", "screen.mkv": "screen", "program.mkv": "program"}
    assert by["screen.mkv"]["width"] == 640 and by["screen.mkv"]["fps"] == 25 and 1.9 < by["cam.mkv"]["duration"] < 2.2
    assert all(s["from"] == "name" and s["size"] > 0 for s in t["sources"])
    work = obs_root / "obs-take" / "_rushes" / "screen-tutorial" / "work"
    work.mkdir(parents=True)
    take = obs_root / "obs-take"
    (work / "ingest.json").write_text(
        json.dumps(
            {
                "main": str(take / "program.mkv"),
                "cam": str(take / "cam.mkv"),
                "audio_file": None,
                "offsets": {"cam": 0.12},
                "video_delays": {"cam": {"video_delay_ms": 300, "source": "measured"}},
            }
        )
    )
    t = c.get("/api/takes", headers=AUTH).json()["data"][0]
    by = {s["file"]: s for s in t["sources"]}
    assert by["program.mkv"]["role"] == "main" and by["program.mkv"]["from"] == "ingest"
    assert by["cam.mkv"]["role"] == "cam" and by["cam.mkv"]["offset"] == 0.12
    assert by["cam.mkv"]["video_delay_ms"] == 300 and by["cam.mkv"]["video_delay_source"] == "measured"
    assert by["screen.mkv"]["role"] == "screen" and t["profiles"] == ["screen-tutorial"]


def test_draft_range_seeks_etag_and_cookie(obs_root):
    """The draft (a proxy) streams with Range like the master: many seeks, If-Range, multi-range, HEAD, and the cookie
    a <video> element sends instead of a Bearer header."""
    from .test_serve_api import TOKEN

    d = obs_root / "obs-take" / "_rushes" / "screen-tutorial" / "work" / "draft"
    d.mkdir(parents=True)
    data = bytes(range(256)) * 4096  # 1 MiB
    (d / "draft.mp4").write_bytes(data)
    c = make_client(obs_root)
    url = "/media/obs-take/screen-tutorial/draft"
    assert c.get(url).status_code == 401
    assert c.get(f"/?t={TOKEN}").status_code == 200  # the page load sets the cookie; the <video> request carries it
    first = c.get(url, headers={"Range": "bytes=0-1"})
    assert first.status_code == 206 and first.headers["content-type"] == "video/mp4"
    etag = first.headers["etag"]
    for a, b in ((0, 99), (500_000, 500_999), (len(data) - 10, len(data) - 1), (12345, 12345)):
        r = c.get(url, headers={"Range": f"bytes={a}-{b}"})
        assert (
            r.status_code == 206 and r.headers["content-range"] == f"bytes {a}-{b}/{len(data)}" and r.content == data[a : b + 1]
        )
    r = c.get(url, headers={"Range": "bytes=-100"})
    assert r.status_code == 206 and r.content == data[-100:]
    assert c.get(url, headers={"Range": "bytes=0-9", "If-Range": etag}).status_code == 206
    stale = c.get(url, headers={"Range": "bytes=0-9", "If-Range": '"stale"'})
    assert stale.status_code == 200 and len(stale.content) == len(data)
    multi = c.get(url, headers={"Range": "bytes=0-9,100-109"})
    assert multi.status_code == 206 and multi.headers["content-type"].startswith("multipart/byteranges")
    head = c.head(url)
    assert head.status_code == 200 and int(head.headers["content-length"]) == len(data) and head.content == b""


def test_media_range_on_a_large_sparse_file(tmp_path):
    """A 4 GiB master (sparse: no disk used) is served by Range from disk: the body is streamed in chunks and memory
    stays flat, never the whole file."""
    import tracemalloc

    root = tmp_path / "root"
    out = root / "take" / "_rushes" / "talking-head" / "out"
    out.mkdir(parents=True)
    (root / "take" / "take.mp4").write_bytes(b"\x00")
    big = out / "master.mp4"
    size = 4 << 30
    with open(big, "wb") as f:
        f.truncate(size)
        f.seek(size - 4)
        f.write(b"TAIL")
    c = make_client(root)
    tracemalloc.start()
    r = c.get(f"{M}/master", headers={**AUTH, "Range": f"bytes={size - 4}-"})
    assert r.status_code == 206 and r.content == b"TAIL" and r.headers["content-range"] == f"bytes {size - 4}-{size - 1}/{size}"
    r = c.get(f"{M}/master", headers={**AUTH, "Range": "bytes=1000000000-1008388607"})  # 8 MiB from the middle
    assert r.status_code == 206 and len(r.content) == 8 << 20
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 64 << 20, peak  # the response holds about one range, never the 4 GiB file
    r = c.head(f"{M}/master", headers=AUTH)  # a full GET would stream the whole size; HEAD shows it is offered
    assert r.status_code == 200 and int(r.headers["content-length"]) == size and r.headers["accept-ranges"] == "bytes"


def test_peaks_cache_write_never_follows_a_planted_link(served, tmp_path):
    """A link at the temporary name (or the old fixed one) must not make a GET write outside the root."""
    run = served / "take" / "_rushes" / "talking-head"
    target = tmp_path / "victim.txt"
    target.write_text("untouched")
    work = run / "work"
    (work / "peaks.json").unlink(missing_ok=True)
    os.symlink(target, work / ".peaks.json.tmp")
    r = make_client(served).get("/api/takes/take/data/peaks", params={"n": 200}, headers=AUTH)
    assert r.status_code == 200, r.text[:200]
    assert target.read_text() == "untouched"
    assert (work / "peaks.json").is_file() and not (work / "peaks.json").is_symlink()
    assert not [p for p in work.iterdir() if p.name.startswith(".peaks") and p.name != ".peaks.json.tmp"]  # no tmp left
