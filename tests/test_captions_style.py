"""#48: the default caption style reads over any background (bold, soft outline and shadow; an optional translucent
box), stays understated (white text, no karaoke colours) and the placement box accounts for the heavier weight."""

import tomllib

import pytest

from rushes import profiles as P
from rushes.stages.captions import build_subs

from .conftest import has_ffmpeg


def _base_captions() -> dict:
    return tomllib.loads((P.BUILTIN / "base.toml").read_text())["captions"]


def _subs(**kw):
    cap = _base_captions() | {"place": "off"} | kw
    ws = [[0.0, 0.4, "Readable"], [0.5, 0.9, "over"], [1.0, 1.6, "anything."]]
    return build_subs([ws], {"captions": cap, "brand": {}}, 1920, 1080)


def test_default_style_is_bold_with_soft_outline_and_shadow():
    cap = _base_captions()
    assert cap["bold"] is True and cap["box"] == 0.0
    assert cap["size"] >= 0.05 and cap["outline"] >= 0.05 and cap["shadow"] > 0
    subs = _subs()
    st = subs.styles["Cap"]
    assert st.bold and st.borderstyle == 1
    assert st.outline >= 2.5 and st.shadow >= 2.5  # px at 1080p: a real edge, not a hairline
    assert (st.primarycolor.r, st.primarycolor.g, st.primarycolor.b) == (255, 255, 255)
    assert all("\\blur" in ev.text for ev in subs)  # the outline and shadow are soft, never a hard sticker edge


def test_box_option_is_a_translucent_box():
    subs = _subs(box=0.45)
    st = subs.styles["Cap"]
    assert st.borderstyle == 3  # libass opaque box (filled with the outline colour)
    assert 0 < st.outlinecolor.a < 255  # translucent
    assert abs((255 - st.outlinecolor.a) / 255 - 0.45) < 0.01
    assert subs.styles["CapHalo"].borderstyle == 3  # a bright background keeps the box (no glow on top)


def test_bright_background_box_does_not_blur_outside_placement_bounds():
    cap = _base_captions() | {"place": "auto", "box": 0.45}
    ws = [[0.0, 0.4, "Readable"], [0.5, 0.9, "over"], [1.0, 1.6, "anything."]]
    placed = [{"baseline": cap["position"], "style": "halo"}]
    subs = build_subs([ws], {"captions": cap, "brand": {}}, 1920, 1080, placed=placed)

    assert subs.events[0].style == "CapHalo"
    assert "\\blur" not in subs.events[0].text


def test_older_configs_without_the_new_keys_still_build():
    cap = {"style": "clean", "max_chars": 32, "lines": 1, "size": 0.045, "position": 0.9, "outline": 0.035}
    st = build_subs([[[0.0, 0.5, "Hi."]]], {"captions": cap, "brand": {}}, 640, 360).styles["Cap"]
    assert not st.bold and st.borderstyle == 1


def test_bold_widens_the_placement_box():
    from rushes.captions_place import cue_box

    cue = {"lines": ["But it turns out that if you look"]}
    cfg = {"size": 0.05}
    assert cue_box(cue, 0.9, cfg | {"bold": True}, 1920, 1080)[2] > cue_box(cue, 0.9, cfg, 1920, 1080)[2]


@pytest.mark.skipif(not has_ffmpeg(), reason="needs ffmpeg")
def test_default_style_keeps_a_dark_edge_over_a_white_frame(tmp_path):
    """Rendered with libass over pure white: the glyphs' surroundings get dark enough to read (the old thin outline
    left the letters nearly invisible on a bright window), and the bold estimate still covers the real glyphs."""
    import subprocess

    import numpy as np

    from rushes.captions_place import cue_box

    cap = _base_captions() | {"place": "off"}
    ws = [[0.0, 0.5, "But"], [0.5, 0.9, "it"], [0.9, 1.3, "turns"], [1.3, 1.8, "out."]]
    subs = build_subs([ws], {"captions": cap, "brand": {}}, 1920, 1080)
    ass = tmp_path / "c.ass"
    subs.save(str(ass))
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=white:s=1920x1080:r=25:d=2", "-ss", "1.0"]
        + ["-vf", f"ass={ass}", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True,
        check=True,
    ).stdout
    img = np.frombuffer(raw, np.uint8).reshape(1080, 1920)
    dark = img < 110
    assert dark.sum() > 4000, "no dark edge around white text on a white frame"
    ys, xs = np.nonzero(img < 250)
    x, _y, w, _h = cue_box({"lines": ["But it turns out."]}, cap["position"], cap, 1920, 1080)
    assert xs.min() >= x * 1920 - 8 and xs.max() <= (x + w) * 1920 + 8  # the estimate covers the rendered text
