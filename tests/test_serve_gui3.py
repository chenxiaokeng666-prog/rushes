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
