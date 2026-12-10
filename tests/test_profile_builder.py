"""First-run profile builder: deterministic drafts, reference proposals and CLI flows."""

import json
import tomllib

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rushes import profiles


def answers(**changes):
    base = {
        "name": "My Channel",
        "base_profile": "talking-head",
        "brand_font_family": "Inter",
        "brand_font_file": "",
        "accent_colour": "#ff8800",
        "caption_position": "bottom",
        "caption_style": "clean",
        "camoverlay_style": "rounded",
        "camoverlay_corner": "auto",
        "audio_track": "auto",
        "ambience": True,
        "pacing": "natural",
        "intro": "",
        "outro": "",
    }
    return base | changes


def test_builder_makes_a_valid_minimal_commented_profile():
    from rushes.profile_builder import build_profile

    text = build_profile(answers(camoverlay_corner="left", audio_track=1, intro="intro.mp4"))
    doc = tomllib.loads(text)
    assert doc["name"] == "My Channel" and doc["extends"] == "talking-head"
    assert doc["brand_values"] == {"font": "Inter", "accent_color": "#ff8800"}
    assert doc["camoverlay"]["corner"] == "left"
    assert doc["ingest"]["audio_track"] == 1 and doc["render"]["intro"] == "intro.mp4"
    assert "# Answer: Camera corner = left" in text
    assert "# Answer: Outro = (none)" in text

    merged = profiles.load("talking-head")
    merged.values.update(profiles.flatten(doc))
    assert profiles.validate(merged) == []


def test_builder_pins_its_named_built_in_base(tmp_path, monkeypatch):
    from rushes.profile_builder import build_profile

    local = tmp_path / "profiles"
    local.mkdir()
    (local / "talking-head.toml").write_text('[cut]\nmax_pause = "broken"\n')
    monkeypatch.chdir(tmp_path)
    assert tomllib.loads(build_profile(answers()))["extends"] == "talking-head"


@given(
    caption_position=st.sampled_from(["top", "middle", "bottom"]),
    caption_style=st.sampled_from(["clean", "highlight"]),
    corner=st.sampled_from(["auto", "left", "right"]),
    pacing=st.sampled_from(["calm", "natural", "tight"]),
    ambience=st.booleans(),
)
def test_builder_property_emits_only_values_different_from_its_base(caption_position, caption_style, corner, pacing, ambience):
    from rushes.profile_builder import build_profile

    text = build_profile(
        answers(
            caption_position=caption_position,
            caption_style=caption_style,
            camoverlay_corner=corner,
            pacing=pacing,
            ambience=ambience,
        )
    )
    doc = tomllib.loads(text)
    flat = profiles.flatten(doc)
    base = profiles.load(doc["extends"])
    metadata = {"name", "description", "extends"}
    assert all(key in metadata or base.values.get(key) != value for key, value in flat.items())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"surprise": True}, "Unknown answer 'surprise'"),
        ({"accent_colour": "orange"}, "Accent colour"),
        ({"pacing": "frantic"}, "Pacing"),
        ({"audio_track": -1}, "Audio track"),
    ],
)
def test_builder_rejects_unknown_and_invalid_answers(change, message):
    from rushes.profile_builder import ProfileBuilderError, build_profile

    with pytest.raises(ProfileBuilderError, match=message):
        build_profile(answers(**change))


def test_questions_have_the_ui_contract():
    from rushes.profile_builder import questions

    rows = questions()
    assert rows and all(set(row) == {"id", "label", "kind", "choices", "default", "help"} for row in rows)
    assert {row["id"] for row in rows} >= {
        "name",
        "base_profile",
        "brand_font_family",
        "camoverlay_corner",
        "audio_track",
        "pacing",
    }


def test_reference_video_proposes_probe_facts_and_face_corner(tmp_path, monkeypatch):
    from rushes import media
    from rushes.profile_builder import suggest_from_reference

    video = tmp_path / "reference.mp4"
    video.write_bytes(b"probe is mocked")
    monkeypatch.setattr(
        media,
        "probe",
        lambda _p: {
            "streams": [
                {"codec_type": "video", "width": 3840, "height": 2160, "avg_frame_rate": "30000/1001"},
                {"codec_type": "audio", "tags": {"title": "Desktop"}},
                {"codec_type": "audio", "tags": {"title": "Mic raw (edit)"}},
            ],
            "format": {},
        },
    )
    analysis = tmp_path / "analysis.json"
    analysis.write_text(
        json.dumps(
            {
                "rushes": {
                    "main": {
                        "rush": video.name,
                        "faces": [
                            {"t": 0.0, "box": [0.08, 0.2, 0.2, 0.3]},
                            {"t": 1.0, "box": [0.1, 0.2, 0.2, 0.3]},
                        ],
                    }
                }
            }
        )
    )
    got = suggest_from_reference(video, analysis)
    assert got["audio_track"]["value"] == "Mic raw (edit)"
    assert got["render_fps"]["value"] == pytest.approx(30000 / 1001)
    assert got["render_width"]["value"] == 3840 and got["render_height"]["value"] == 2160
    assert got["camoverlay_corner"]["value"] == "left"
    assert all(0 <= p["confidence"] <= 1 and p["reason"] for p in got.values())


def test_cli_profile_new_answers_and_suggest_json(tmp_path, capsys, monkeypatch):
    from rushes import media
    from rushes.cli import main

    answer_file = tmp_path / "answers.json"
    answer_file.write_text(json.dumps(answers()))
    dest = tmp_path / "profiles"
    assert main(["profile", "new", "--ask", "--answers", str(answer_file), "--dir", str(dest)]) == 0
    made = dest / "my-channel.toml"
    assert made.exists() and profiles.load("my-channel", [str(dest)]).get("brand_values.font") == "Inter"

    video = tmp_path / "reference.mp4"
    video.write_bytes(b"probe is mocked")
    monkeypatch.setattr(
        media,
        "probe",
        lambda _p: {
            "streams": [{"codec_type": "video", "width": 1920, "height": 1080, "avg_frame_rate": "30/1"}],
            "format": {},
        },
    )
    capsys.readouterr()
    assert main(["profile", "suggest", str(video)]) == 0
    assert json.loads(capsys.readouterr().out)["render_width"]["value"] == 1920


def test_existing_profile_new_is_unchanged(tmp_path):
    from rushes.cli import main

    assert main(["profile", "new", "mine", "--extends", "screen-tutorial", "--dir", str(tmp_path)]) == 0
    assert (tmp_path / "mine.toml").read_text().startswith("# mine: your profile.")


def test_camoverlay_corner_is_a_profile_key_and_safe_override():
    from rushes.setkeys import is_safe_set_key

    assert profiles.load("base").get("camoverlay.corner") == "auto"
    assert is_safe_set_key("camoverlay.corner")
