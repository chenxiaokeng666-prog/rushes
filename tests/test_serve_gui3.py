# ruff: noqa: F811  (pytest fixtures imported from test_serve_api and taken by name)
"""rushes serve, GUI3 (#20): feedback show / save / apply, the outputs listing and out/ files, the kept live frames
(frame history), the capabilities the studio reads, and the guard on every new route."""

import json
import os

import pytest

pytest.importorskip("starlette")
pytest.importorskip("httpx")

from rushes.artifacts import read_artifact  # noqa: E402
from rushes.setkeys import is_safe_set_key  # noqa: E402

from .test_feedback import _fixed_edit  # noqa: E402
from .test_review_pack import _write_run  # noqa: E402
from .test_serve_api import AUTH, make_client, root  # noqa: E402,F401

RUN = "take1/_rushes/talking-head"


@pytest.fixture
def reviewed(root):
    """take1 with a synthetic run (edl, words, captions, a link card, the camera overlay) and its review pack."""
    from rushes.review_pack import build

    run = root / RUN
    _write_run(run, _fixed_edit(), [(0, 1, 30, "link-card", "docs", False)], [0])
    return root, build(run, take=root / "take1")


# ------------------------------------------------------------------------------------------------ feedback


def test_feedback_show_save_apply(reviewed):
    root, p = reviewed
    c = make_client(root)
    r = c.get("/api/takes/take1/feedback", headers=AUTH)
    assert r.status_code == 200 and r.json()["command"] == "feedback show"
    assert r.json()["data"] == {"schema": "rushes.feedback/1", "decisions": [], "notes": []}
    cap = p["captions"][0]
    doc = {
        "schema": "rushes.feedback/1",
        "decisions": [{"id": cap["id"], "rev": cap["rev"], "action": "change", "text": "Hello there"}],
        "notes": [{"t": 1.0, "text": "tighter"}],
        "profile": {"captions.position": 0.8},
    }
    r = c.post("/api/takes/take1/feedback?profile=talking-head", json=doc, headers=AUTH)
    assert r.status_code == 200, r.text
    assert r.json()["command"] == "feedback save" and r.json()["data"]["path"] == str((root / "take1" / "feedback.json"))
    assert read_artifact(root / "take1" / "feedback.json", "feedback") == doc
    assert c.get("/api/takes/take1/feedback", headers=AUTH).json()["data"] == doc
    r = c.post("/api/takes/take1/feedback/apply?profile=talking-head", json={}, headers=AUTH)
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert r.json()["command"] == "feedback apply" and d["edits_changed"]
    assert d["profile_changes"] == {"captions.position": 0.8}
    ed = read_artifact(root / "take1" / "edits.json", "edits")
    assert ed["profile"] == {"captions.position": 0.8}
    assert ed["captions"] == [{"t": cap["src"], "text": "Hello there"}]


def test_feedback_apply_409_while_a_run_holds_the_folder(reviewed):
    from rushes.cache import RunLock

    root, p = reviewed
    c = make_client(root)
    doc = {"schema": "rushes.feedback/1", "decisions": [{"id": p["cuts"][0]["id"], "action": "reject"}]}
    assert c.post("/api/takes/take1/feedback", json=doc, headers=AUTH).status_code == 200
    with RunLock(root / RUN):
        r = c.post("/api/takes/take1/feedback/apply", json={}, headers=AUTH)
    assert r.status_code == 409 and r.json()["error"]["kind"] == "locked"
    assert not (root / "take1" / "edits.json").exists()


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"decisions": [{"id": "caption:0123456789", "action": "reject"}]}, 400),  # not an id of the pack
        ({"profile": {"llm.provider": "openai"}}, 400),  # never over the API
        ({"profile": {"render.width": "huge"}}, 400),  # a reviewed key with a value the schema refuses
        ({"profile": {"captions.position": 2}}, 400),
        ({"decisions": [{"id": "OVERLAY", "action": "change", "params": {"plugin": "x"}}]}, 400),
        ({"decisions": [{"id": "move:0123456789", "action": "change", "params": {"centre": [0.5, 7]}}]}, 400),
        ({"notes": [{"t": -1, "text": "x"}]}, 400),
        ({"unknown": True}, 400),
        ([1, 2], 400),
    ],
)
def test_feedback_save_refuses_and_writes_nothing(reviewed, body, status):
    root, p = reviewed
    raw = json.dumps(body).replace("OVERLAY", p["overlays"][0]["id"])
    r = make_client(root).post(
        "/api/takes/take1/feedback", content=raw.encode(), headers={**AUTH, "Content-Type": "application/json"}
    )
    assert r.status_code == status, r.text
    assert r.json()["ok"] is False and r.json()["error"]["fix"]
    assert not (root / "take1" / "feedback.json").exists()


def test_camoverlay_corner_follows_the_reviewed_keys(reviewed, capsys):
    """The studio pins the camera with params.corner; serve takes it exactly when camoverlay.corner is a reviewed key
    (the v03-cam branch adds it), and says so in capabilities.cam_corner."""
    root, p = reviewed
    c = make_client(root)
    caps = c.get("/api/contract", headers=AUTH).json()["data"]["serve"]["capabilities"]
    live = is_safe_set_key("camoverlay.corner")
    assert caps["cam_corner"] is live and caps["feedback"] and caps["outputs"] and caps["frame_history"]
    doc = {
        "schema": "rushes.feedback/1",
        "decisions": [{"id": p["overlays"][0]["id"], "action": "change", "params": {"corner": "top-left"}}],
    }
    r = c.post("/api/takes/take1/feedback", json=doc, headers=AUTH)
    assert r.status_code == (200 if live else 400), r.text
    if not live:
        assert "camoverlay.corner" in r.json()["error"]["message"]


def test_feedback_routes_need_the_token_and_json(reviewed):
    root, _ = reviewed
    c = make_client(root)
    for m, path in (
        ("get", "/api/takes/take1/feedback"),
        ("post", "/api/takes/take1/feedback"),
        ("post", "/api/takes/take1/feedback/apply"),
    ):
        r = c.get(path) if m == "get" else c.post(path, json={})
        assert r.status_code == 401, path
    assert c.post("/api/takes/take1/feedback", content=b"{}", headers={**AUTH, "Content-Type": "text/plain"}).status_code == 415
    assert c.post("/api/takes/..%2Fetc/feedback", json={}, headers=AUTH).status_code == 404
    assert c.post("/api/takes/take1/feedback?profile=../x", json={}, headers=AUTH).status_code == 400
    big = {"schema": "rushes.feedback/1", "text": "x" * (1 << 21)}
    assert c.post("/api/takes/take1/feedback", json=big, headers=AUTH).status_code == 400


# ------------------------------------------------------------------------------------------------ outputs


def test_outputs_listing_and_files(root, tmp_path):
    out = root / RUN / "out"
    out.mkdir(parents=True)
    (out / "master.mp4").write_bytes(b"\x00" * 64)
    (out / "description.txt").write_text("Words <script>alert(1)</script>")
    (out / "meta.json").write_text('{"title": "t"}')
    (out / "thumbnail_1.jpg").write_bytes(b"\xff\xd8\xff")
    (out / "shorts").mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("SECRET")
    os.symlink(secret, out / "linked.txt")
    c = make_client(root)
    r = c.get("/api/takes/take1/outputs?profile=talking-head", headers=AUTH)
    assert r.status_code == 200 and r.json()["command"] == "serve outputs"
    d = r.json()["data"]
    assert d["take"] == "take1" and d["profile"] == "talking-head" and d["running"] is False
    assert [(f["path"], f["kind"]) for f in d["files"]] == [
        ("out/description.txt", "text"), ("out/master.mp4", "video"), ("out/meta.json", "json"), ("out/thumbnail_1.jpg", "image"),
    ]  # fmt: skip
    assert d["files"][1]["size"] == 64 and d["files"][1]["mtime"] > 0
    r = c.get("/media/take1/talking-head/file/description.txt", headers=AUTH)
    assert (
        r.status_code == 200
        and r.headers["content-type"].startswith("text/plain")
        and r.headers["x-content-type-options"] == "nosniff"
    )
    assert "content-disposition" not in r.headers
    r = c.get("/media/take1/talking-head/file/meta.json?download=1", headers=AUTH)
    assert r.headers["content-type"].startswith("application/json") and 'filename="meta.json"' in r.headers["content-disposition"]
    r = c.get("/media/take1/talking-head/file/master.mp4", headers={**AUTH, "Range": "bytes=0-9"})
    assert r.status_code == 206 and len(r.content) == 10
    for name in ("linked.txt", "shorts", "nope.txt", ".hidden", "..%2Fstate.json", "%2E%2E"):
        r = c.get(f"/media/take1/talking-head/file/{name}", headers=AUTH)
        assert r.status_code == 404, name
        assert b"SECRET" not in r.content
    assert c.get("/media/take1/talking-head/file/meta.json").status_code == 401
    assert c.get("/api/takes/take1/outputs").status_code == 401
    t = c.get("/api/takes", headers=AUTH).json()["data"][0]
    assert isinstance(t["runs"][0]["updated"], float)


def test_outputs_before_any_run(root):
    r = make_client(root).get("/api/takes/take1/outputs", headers=AUTH)
    assert r.status_code == 200 and r.json()["data"]["files"] == []


# ------------------------------------------------------------------------------------------------ frame history


def _frames_run(root):
    run = root / RUN
    live = run / "work" / "live" / "matte"
    live.mkdir(parents=True)
    for k in (0, 1):
        (live / f"{k}.jpg").write_bytes(b"\xff\xd8\xff" + bytes([k]))
    ev = [
        {"type": "run_start", "seq": 0, "stages": ["matte"]},
        {"type": "frame", "seq": 1, "stage": "matte", "kept": 0, "t_out": 1.5, "piece": 0, "kind": "frame"},
        {"type": "frame", "seq": 2, "stage": "render", "kept": 0},
        {"type": "frame", "seq": 3, "stage": "matte", "kept": 1, "kind": "matte"},
        {"type": "frame", "seq": 4, "stage": "matte"},  # not kept (past KEEP_MAX)
        {"type": "frame", "seq": 5, "stage": "matte", "kept": 2},  # its file is gone
    ]
    (run / "work" / "events.ndjson").write_text("\n".join(json.dumps(e) for e in ev) + "\nnot json\n")
    return run


def test_frames_list_and_serve_kept_frames(root):
    _frames_run(root)
    c = make_client(root)
    r = c.get("/api/takes/take1/frames?profile=talking-head&stage=matte", headers=AUTH)
    assert r.status_code == 200 and r.json()["command"] == "serve frames"
    assert r.json()["data"] == {
        "stage": "matte",
        "frames": [
            {"k": 0, "seq": 1, "t_out": 1.5, "piece": 0, "kind": "frame"},
            {"k": 1, "seq": 3, "t_out": None, "piece": None, "kind": "matte"},
        ],
    }
    r = c.get("/media/take1/talking-head/live/matte/1.jpg", headers=AUTH)
    assert r.status_code == 200 and r.content == b"\xff\xd8\xff\x01" and r.headers["cache-control"] == "no-store"
    assert c.get("/media/take1/talking-head/live/matte.jpg", headers=AUTH).status_code == 404  # the latest is separate
    for bad in ("matte/2.jpg", "matte/x.jpg", "matte/-1.jpg", "..%2Fmatte/0.jpg", "matte/1234567.jpg"):
        assert c.get(f"/media/take1/talking-head/live/{bad}", headers=AUTH).status_code == 404, bad
    assert c.get("/api/takes/take1/frames?stage=../x", headers=AUTH).status_code == 400
    assert c.get("/api/takes/take1/frames?stage=matte").status_code == 401
    r = c.get("/api/takes/take1/frames?stage=render", headers=AUTH)
    assert r.json()["data"]["frames"] == []  # render's frame 0 has no file


def test_frames_refuse_links_out_of_the_run(root, tmp_path):
    run = _frames_run(root)
    secret = tmp_path / "s"
    secret.mkdir()
    (secret / "0.jpg").write_bytes(b"SECRET")
    live = run / "work" / "live"
    (live / "matte" / "0.jpg").unlink()
    os.symlink(secret / "0.jpg", live / "matte" / "0.jpg")
    c = make_client(root)
    r = c.get("/media/take1/talking-head/live/matte/0.jpg", headers=AUTH)
    assert r.status_code == 404 and b"SECRET" not in r.content
    os.symlink(secret, live / "skin")
    (run / "work" / "events.ndjson").write_text(json.dumps({"type": "frame", "stage": "skin", "kept": 0}) + "\n")
    assert c.get("/api/takes/take1/frames?stage=skin", headers=AUTH).json()["data"]["frames"] == []
    assert c.get("/media/take1/talking-head/live/skin/0.jpg", headers=AUTH).status_code == 404


# ------------------------------------------------------------------------------------------------ review fixes


def test_out_files_refuse_every_link_even_inside_the_run(root):
    """A link under out/ is never listed or served, even one that stays in the run (out/x.txt -> ../work/...)."""
    run = root / RUN
    (run / "work").mkdir(parents=True)
    (run / "work" / "events.ndjson").write_text("PRIVATE")
    out = run / "out"
    out.mkdir()
    (out / "ok.txt").write_text("fine")
    os.symlink("../work/events.ndjson", out / "report.txt")
    os.symlink(out / "ok.txt", out / "abs.txt")
    c = make_client(root)
    names = [f["path"] for f in c.get("/api/takes/take1/outputs", headers=AUTH).json()["data"]["files"]]
    assert names == ["out/ok.txt"]
    for n in ("report.txt", "abs.txt"):
        r = c.get(f"/media/take1/talking-head/file/{n}", headers=AUTH)
        assert r.status_code == 404 and b"PRIVATE" not in r.content and b"fine" not in r.content, n
    assert c.get("/media/take1/talking-head/file/ok.txt", headers=AUTH).text == "fine"


def test_out_folder_or_live_folder_as_a_link_is_refused(root, tmp_path):
    run = root / RUN
    run.mkdir(parents=True)
    elsewhere = run / "elsewhere"  # inside the run, but reached through a link
    (elsewhere / "matte").mkdir(parents=True)
    (elsewhere / "a.txt").write_text("PRIVATE")
    (elsewhere / "matte" / "0.jpg").write_bytes(b"PRIVATE")
    os.symlink(elsewhere, run / "out")
    (run / "work").mkdir()
    os.symlink(elsewhere, run / "work" / "live")
    (run / "work" / "events.ndjson").write_text(json.dumps({"type": "frame", "stage": "matte", "kept": 0}) + "\n")
    c = make_client(root)
    assert c.get("/api/takes/take1/outputs", headers=AUTH).json()["data"]["files"] == []
    assert c.get("/media/take1/talking-head/file/a.txt", headers=AUTH).status_code == 404
    assert c.get("/api/takes/take1/frames?stage=matte", headers=AUTH).json()["data"]["frames"] == []
    r = c.get("/media/take1/talking-head/live/matte/0.jpg", headers=AUTH)
    assert r.status_code == 404 and b"PRIVATE" not in r.content


def test_a_file_swapped_for_a_link_after_the_check_is_not_followed(root, tmp_path, monkeypatch):
    """The file is opened once, without following links, and that descriptor is what is sent."""
    import rushes.serve.guard as G

    secret = tmp_path / "secret.txt"
    secret.write_text("SECRET")
    out = root / RUN / "out"
    out.mkdir(parents=True)
    (out / "n.txt").write_text("notes")
    real = G.open_beneath

    def swap_after(base, rel):
        fd = real(base, rel)
        (out / "n.txt").unlink()
        os.symlink(secret, out / "n.txt")
        return fd

    monkeypatch.setattr(G, "open_beneath", swap_after)
    r = make_client(root).get("/media/take1/talking-head/file/n.txt", headers=AUTH)
    assert r.status_code == 200 and r.text == "notes"


def test_open_beneath_refuses_links_and_non_files(tmp_path):
    from rushes.serve.guard import Refused, open_beneath

    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "f").write_text("x")
    os.symlink("f", tmp_path / "d" / "l")
    os.symlink("d", tmp_path / "dl")
    os.mkfifo(tmp_path / "d" / "fifo")
    fd = open_beneath(tmp_path, "d/f")
    assert os.read(fd, 5) == b"x"
    os.close(fd)
    for rel in ("d/l", "dl/f", "d", "d/fifo", "d/none", "../x", "d/../d/f", "/etc/passwd", ""):
        with pytest.raises(Refused):
            open_beneath(tmp_path, rel)


@pytest.mark.parametrize(
    ("name", "kind", "ctype"),
    [
        ("mix.wav", "audio", "audio/"),
        ("song.mp3", "audio", "audio/"),
        ("captions.srt", "text", "text/plain"),
        ("blob.bin", "other", "application/octet-stream"),
        ("page.html", "other", "application/octet-stream"),
        ("x.svg", "other", "application/octet-stream"),
    ],
)
def test_output_kinds_and_types(root, name, kind, ctype):
    out = root / RUN / "out"
    out.mkdir(parents=True)
    (out / name).write_bytes(b"<svg onload=alert(1)>")
    c = make_client(root)
    assert c.get("/api/takes/take1/outputs", headers=AUTH).json()["data"]["files"][0]["kind"] == kind
    r = c.get(f"/media/take1/talking-head/file/{name}", headers=AUTH)
    assert r.status_code == 200 and r.headers["content-type"].startswith(ctype), r.headers["content-type"]


def test_feedback_body_over_the_cap_is_refused_before_it_is_read(root):
    c = make_client(root)
    h = {**AUTH, "Content-Type": "application/json", "Content-Length": str(2 << 20)}
    r = c.post("/api/takes/take1/feedback", content=b"{}", headers=h)
    assert r.status_code == 400 and "too large" in r.json()["error"]["message"]

    def chunks():  # no Content-Length (chunked): stops reading past the cap
        yield b'{"text": "'
        for _ in range(64):
            yield b"x" * (1 << 15)
        yield b'"}'

    r = c.post("/api/takes/take1/feedback", content=chunks(), headers={**AUTH, "Content-Type": "application/json"})
    assert r.status_code == 400 and "too large" in r.json()["error"]["message"]
    assert not (root / "take1" / "feedback.json").exists()


def test_feedback_save_with_an_unknown_profile_is_profile_invalid(root):
    r = make_client(root).post("/api/takes/take1/feedback?profile=no-such-profile", json={}, headers=AUTH)
    assert r.status_code == 400 and r.json()["error"]["kind"] == "profile_invalid", r.text


def test_apply_waits_for_a_run_this_server_started(reviewed, monkeypatch):
    """A run accepted by this server holds its folder for apply from the moment it is registered, before its process
    takes the folder lock (no window where apply wins and the accepted run then fails locked)."""
    import rushes.serve.runs as R

    root, p = reviewed
    c = make_client(root)
    doc = {"schema": "rushes.feedback/1", "decisions": [{"id": p["cuts"][0]["id"], "action": "reject"}]}
    assert c.post("/api/takes/take1/feedback", json=doc, headers=AUTH).status_code == 200
    runs = c.app.state.runs if hasattr(c.app.state, "runs") else None
    assert runs is not None
    with runs.hold("take1"):  # what apply holds; a start in that window is refused
        r = c.post("/api/takes/take1/run", json={"profile": "talking-head"}, headers=AUTH)
        assert r.status_code == 409 and r.json()["error"]["kind"] == "locked"
    fake = R.Run("r1", "take1", "talking-head", (root / RUN).resolve(), [])
    fake.state = "running"
    runs._runs["r1"] = fake
    r = c.post("/api/takes/take1/feedback/apply", json={}, headers=AUTH)
    assert r.status_code == 409 and r.json()["error"]["kind"] == "locked"
    assert not (root / "take1" / "edits.json").exists()


def test_file_responses_close_their_descriptor_on_every_path(root):
    """Range errors, HEAD and full sends: no descriptor is left open (one per request would exhaust the server)."""
    out = root / RUN / "out"
    out.mkdir(parents=True)
    (out / "a.txt").write_text("0123456789")
    live = root / RUN / "work" / "live" / "matte"
    live.mkdir(parents=True)
    (live / "0.jpg").write_bytes(b"\xff\xd8\xff")
    (root / RUN / "work" / "events.ndjson").write_text(json.dumps({"type": "frame", "stage": "matte", "kept": 0}) + "\n")
    c = make_client(root)
    before = len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else None
    for _ in range(20):
        for rng in ("bytes=0-3", "bytes=50-60", "bytes=x", "bytes=5-2", "bytes=0-1,4-5"):
            r = c.get("/media/take1/talking-head/file/a.txt", headers={**AUTH, "Range": rng})
            assert r.status_code in (200, 206, 416), (rng, r.status_code)
        c.head("/media/take1/talking-head/file/a.txt", headers=AUTH)
        c.get("/media/take1/talking-head/live/matte/0.jpg", headers=AUTH)
    if before is not None:
        assert len(os.listdir("/proc/self/fd")) <= before + 2


def test_file_ranges(root):
    out = root / RUN / "out"
    out.mkdir(parents=True)
    (out / "a.txt").write_text("0123456789")
    c = make_client(root)
    u = "/media/take1/talking-head/file/a.txt"
    r = c.get(u, headers={**AUTH, "Range": "bytes=2-4"})
    assert r.status_code == 206 and r.content == b"234" and r.headers["content-range"] == "bytes 2-4/10"
    r = c.get(u, headers={**AUTH, "Range": "bytes=-3"})
    assert r.status_code == 206 and r.content == b"789"
    r = c.get(u, headers={**AUTH, "Range": "bytes=7-"})
    assert r.status_code == 206 and r.content == b"789"
    r = c.get(u, headers={**AUTH, "Range": "bytes=10-12"})
    assert r.status_code == 416 and r.headers["content-range"] == "bytes */10"
    r = c.get(u, headers=AUTH)
    assert r.status_code == 200 and r.content == b"0123456789" and r.headers["accept-ranges"] == "bytes" and r.headers["etag"]
    assert c.head(u, headers=AUTH).headers["content-length"] == "10"


def test_served_without_reopening_a_path(root, monkeypatch):
    """No /proc or /dev/fd (Windows): the checked descriptor itself is streamed; the path is never opened again."""
    import rushes.serve.guard as G

    monkeypatch.setattr(G, "fd_path", lambda fd: None, raising=False)
    out = root / RUN / "out"
    out.mkdir(parents=True)
    (out / "n.txt").write_text("notes")
    real = G.open_beneath

    def swap_after(base, rel):
        fd = real(base, rel)
        (out / "n.txt").unlink()
        (out / "n.txt").write_text("SWAPPED")
        return fd

    monkeypatch.setattr(G, "open_beneath", swap_after)
    r = make_client(root).get("/media/take1/talking-head/file/n.txt", headers=AUTH)
    assert r.status_code == 200 and r.text == "notes"


def test_apply_holds_the_whole_take(reviewed):
    """edits.json is the take's: while apply runs, no run of ANY profile of the take starts here, and apply waits
    for a run of any profile this server accepted."""
    import rushes.serve.runs as R

    root, p = reviewed
    c = make_client(root)
    runs = c.app.state.runs
    (root / "take1" / "_rushes" / "other").mkdir(parents=True)
    with runs.hold("take1"):
        r = c.post("/api/takes/take1/run", json={"profile": "other"}, headers=AUTH)
        assert r.status_code == 409 and r.json()["error"]["kind"] == "locked"
    fake = R.Run("r2", "take1", "other", (root / "take1" / "_rushes" / "other").resolve(), [])
    runs._runs["r2"] = fake
    doc = {"schema": "rushes.feedback/1", "decisions": [{"id": p["cuts"][0]["id"], "action": "reject"}]}
    assert c.post("/api/takes/take1/feedback", json=doc, headers=AUTH).status_code == 200
    r = c.post("/api/takes/take1/feedback/apply", json={}, headers=AUTH)
    assert r.status_code == 409 and r.json()["error"]["kind"] == "locked"


@pytest.mark.anyio
async def test_bounded_body_never_buffers_past_the_limit():
    from rushes.contract import RushesError
    from rushes.serve.app import _bounded_body

    class Req:
        headers: dict = {}

        async def stream(self):
            yield b"x" * 10
            yield b"y" * (1 << 20)  # one big chunk

    seen = []
    import rushes.serve.app as A

    real = bytearray

    class Spy(real):
        def __iadd__(self, other):
            r = real.__iadd__(self, other)
            seen.append(len(self))
            return r

    A.bytearray = Spy  # the buffer the function grows
    try:
        with pytest.raises(RushesError):
            await _bounded_body(Req(), 100, "the body")
    finally:
        del A.bytearray
    assert max(seen) <= 101


def test_open_beneath_without_openat_checks_after_opening(tmp_path, monkeypatch):
    import rushes.serve.guard as G

    monkeypatch.setattr(G, "_AT", False)
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "f").write_text("x")
    secret = tmp_path / "s"
    secret.write_text("SECRET")
    os.symlink(secret, tmp_path / "d" / "l")
    fd = G.open_beneath(tmp_path, "d/f")
    assert os.read(fd, 5) == b"x"
    os.close(fd)
    with pytest.raises(G.Refused):
        G.open_beneath(tmp_path, "d/l")
    real_open = os.open

    def swap_open(path, flags, *a, **k):  # the file becomes a link to the secret just before the open
        if str(path).endswith("/d/f"):
            os.unlink(path)
            os.symlink(secret, path)
        return real_open(path, flags, *a, **k)

    monkeypatch.setattr(G.os, "open", swap_open)
    with pytest.raises(G.Refused):
        G.open_beneath(tmp_path, "d/f")
