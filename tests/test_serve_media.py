"""rushes serve: media with Range, the draft 404, live frames, before / after frames and waveform peaks."""

import io
import json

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
    live.mkdir(parents=True)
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
    assert all(-1 <= lo <= hi <= 1 for lo, hi in d["peaks"]) and max(hi for _, hi in d["peaks"]) > 0.01
    cache = served / "take" / "_rushes" / "talking-head" / "work" / "peaks.json"
    m = cache.stat().st_mtime_ns
    assert c.get("/api/takes/take/data/peaks", params={"n": 500}, headers=AUTH).json()["data"] == d
    assert cache.stat().st_mtime_ns == m  # served from the cache
    assert c.get("/api/takes/take/data/peaks", params={"n": 5}, headers=AUTH).status_code == 400
