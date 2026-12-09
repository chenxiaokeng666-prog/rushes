import pytest

from rushes.publish.youtube import PublishError, build_body, upload

META = {"video": "x.mp4", "snippet": {"title": "A title", "description": "d"}, "status": {}}


def test_privacy_always_explicit_default_private():
    body, part = build_body({"video": "x", "snippet": {"title": "t", "description": ""}})
    assert body["status"]["privacyStatus"] == "private"
    assert "status" in part.split(",")


def test_privacy_never_omitted_even_if_meta_has_none():
    body, _ = build_body(dict(META, status={"privacyStatus": None}))
    assert body["status"]["privacyStatus"] == "private"


def test_public_needs_confirmation():
    with pytest.raises(PublishError, match="confirm"):
        build_body(META, privacy="public")
    body, _ = build_body(META, privacy="public", confirm_public=True)
    assert body["status"]["privacyStatus"] == "public"


def test_invalid_privacy_and_schedule_rules():
    with pytest.raises(PublishError):
        build_body(META, privacy="friends")
    with pytest.raises(PublishError, match="publishAt"):
        build_body(dict(META, status={"publishAt": "2030-01-01T00:00:00Z"}), privacy="unlisted")


def test_paid_placement_explicit():
    body, part = build_body(META)
    assert body["paidProductPlacementDetails"] == {"hasPaidProductPlacement": False}
    assert "paidProductPlacementDetails" in part


class FakeReq:
    def __init__(self, resp):
        self.resp = resp

    def next_chunk(self):
        return None, self.resp

    def execute(self):
        return self.resp


class FakeYT:
    """Records the insert body; reports back `reported` as the stored privacy."""

    def __init__(self, reported):
        self.reported, self.body = reported, None

    def videos(self):
        return self

    def insert(self, part, body, media_body):
        self.body = body
        return FakeReq({"id": "vid123"})

    def list(self, part, id):
        return FakeReq({"items": [{"status": {"privacyStatus": self.reported}}]})


def _meta(tmp_path):
    v = tmp_path / "x.mp4"
    v.write_bytes(b"0" * 10)
    return dict(META, video=str(v))


def test_upload_reads_back_privacy(tmp_path):
    pytest.importorskip("googleapiclient")
    yt = FakeYT("private")
    res = upload(_meta(tmp_path), service=yt)
    assert yt.body["status"]["privacyStatus"] == "private" and res["read_back"] == "private"


def test_upload_mismatch_raises(tmp_path):
    pytest.importorskip("googleapiclient")
    with pytest.raises(PublishError, match="mismatch"):
        upload(_meta(tmp_path), service=FakeYT("public"))
