"""Finding 23 (ADR 0020): hardware.encode picks the delivery encoder apart from hardware.accel."""

import pytest

from rushes.hardware import delivery_encoder
from rushes.pipeline import load_stages, placement
from rushes.profiles import load
from rushes.render.fastpath import delivery_choices


def _caps(**working):
    return {"cpu_count": 8, "ffmpeg": {"working_encoders": working}}


VAAPI_ONLY = _caps(h264_vaapi=True, h264_nvenc=False)


@pytest.mark.parametrize("accel", ["auto", "cpu", "cuda", "rocm"])
def test_auto_takes_the_working_local_encoder_whatever_accel_says(accel):
    # accel = cuda sends models to a remote worker; it must not make this box encode on the CPU
    assert delivery_encoder("auto", accel, "h264", VAAPI_ONLY) == ("vaapi", "h264_vaapi")


def test_an_encoder_only_accel_is_tried_first():
    caps = _caps(h264_vaapi=True, h264_qsv=True)
    assert delivery_encoder("auto", "vaapi", "h264", caps) == ("vaapi", "h264_vaapi")
    assert delivery_encoder("auto", "auto", "h264", caps) == ("qsv", "h264_qsv")  # the plain preference order


def test_named_and_cpu_encoders():
    assert delivery_encoder("cpu", "cuda", "h264", VAAPI_ONLY) == ("cpu", "libx264")
    assert delivery_encoder("cuda", "auto", "h264", VAAPI_ONLY) == ("cpu", "libx264")  # NVENC is not working here
    assert delivery_encoder("vaapi", "cpu", "hevc", _caps(hevc_vaapi=True)) == ("vaapi", "hevc_vaapi")
    assert delivery_encoder("auto", "auto", "h264", _caps()) == ("cpu", "libx264")


def test_render_uses_hardware_encode_and_its_lane(ctx_factory):
    ctx = ctx_factory(**{"hardware.accel": "cuda", "hardware.encode": "auto", "hardware.codec": "h264"})
    ctx._caps = VAAPI_ONLY
    tries = delivery_choices(ctx)
    assert [c.encoder for c in tries] == ["h264_vaapi", "libx264"]
    st = load_stages()
    assert placement(ctx, st["render"]).lane == "gpu:vaapi"
    ctx2 = ctx_factory(**{"hardware.accel": "cuda", "hardware.encode": "cpu"})
    ctx2._caps = VAAPI_ONLY
    assert [c.encoder for c in delivery_choices(ctx2)] == ["libx264"]
    assert placement(ctx2, st["render"]).lane == "cpu"


def test_the_cpu_hardware_profile_keeps_the_encode_on_the_cpu():
    prof = load("talking-head", hardware="cpu")
    assert prof.get("hardware.accel") == "cpu" and prof.get("hardware.encode") == "cpu"
    assert load("talking-head").get("hardware.encode") == "auto"


def test_a_named_encoder_that_fails_its_probe_says_it_falls_back(capsys, monkeypatch):
    """Review: ADR 0020 promises the fallback is logged, not silent."""
    monkeypatch.setattr("rushes.util.QUIET", False)
    assert delivery_encoder("vaapi", "auto", "h264", _caps(h264_vaapi=False)) == ("cpu", "libx264")
    err = capsys.readouterr().err
    assert "hardware.encode = vaapi" in err and "libx264" in err


def test_doctor_reports_the_encoder_the_render_will_use(monkeypatch, capsys):
    """Review: doctor --accel cuda on a VAAPI box shows VAAPI encode (hardware.encode = auto), as the render does."""
    import json

    from rushes import hardware
    from rushes.cli import main

    real = hardware.detect(probe_encoders=False)
    fake = {**real, "ffmpeg": {**real.get("ffmpeg", {}), "working_encoders": VAAPI_ONLY["ffmpeg"]["working_encoders"]}}
    monkeypatch.setattr(hardware, "detect", lambda **k: fake)
    assert main(["doctor", "--accel", "cuda", "--json"]) == 0
    plan = json.loads(capsys.readouterr().out)["data"]["plan"]
    assert plan["render/shorts encode"] == "h264_vaapi (vaapi)"
