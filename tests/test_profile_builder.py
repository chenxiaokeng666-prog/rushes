"""First-run profile builder: deterministic drafts, reference proposals and CLI flows."""

import errno
import json
import os
import threading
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
    assert doc["name"] == "My Channel" and doc["extends"] == "builtin:talking-head"
    assert doc["brand_values"] == {"font": "Inter", "accent_color": "#ff8800"}
    assert doc["camoverlay"]["corner"] == "left"
    assert doc["ingest"]["audio_track"] == 1 and doc["render"]["intro"] == "intro.mp4"
    assert "# Answer: Camera corner = left" in text
    assert "# Answer: Outro = (none)" in text

    merged = profiles.load("builtin:talking-head")
    merged.values.update(profiles.flatten(doc))
    assert profiles.validate(merged) == []


def test_builder_pins_its_named_built_in_base(tmp_path, monkeypatch):
    from rushes.profile_builder import build_profile

    local = tmp_path / "profiles"
    local.mkdir()
    (local / "talking-head.toml").write_text('[cut]\nmax_pause = "broken"\n')
    monkeypatch.chdir(tmp_path)
    assert tomllib.loads(build_profile(answers()))["extends"] == "builtin:talking-head"


def test_saved_builder_profile_inherits_builtin_when_cwd_shadows_it(tmp_path, monkeypatch):
    from rushes.profile_builder import save_profile

    local = tmp_path / "profiles"
    local.mkdir()
    (local / "talking-head.toml").write_text("[cut]\nmax_pause = 9.0\n")
    saved = save_profile(answers(), directory=tmp_path / "saved")
    monkeypatch.chdir(tmp_path)

    profile = profiles.load(str(saved))
    assert profile.get("cut.max_pause") == 0.75


def test_builder_rejects_multiline_audio_title_without_toml_injection():
    from rushes.profile_builder import ProfileBuilderError, build_profile

    injected = 'Mic\nllm.provider = "openai"\nretakes.llm = true'
    with pytest.raises(ProfileBuilderError, match="Audio track must be one line"):
        build_profile(answers(audio_track=injected))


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


def test_save_profile_symlink_destination_never_touches_its_target(tmp_path):
    from rushes.profile_builder import ProfileExistsError, save_profile

    profiles_dir = tmp_path / "profiles"
    profiles_dir.mkdir()
    victim = tmp_path / "victim.toml"
    victim.write_text("keep me")
    destination = profiles_dir / "my-channel.toml"
    destination.symlink_to(victim)

    with pytest.raises(ProfileExistsError):
        save_profile(answers(), directory=profiles_dir)
    assert victim.read_text() == "keep me"

    save_profile(answers(description="replacement"), overwrite=True, directory=profiles_dir)
    assert victim.read_text() == "keep me"
    assert destination.is_file() and not destination.is_symlink()


def test_save_profile_windows_branch_uses_path_operations(tmp_path, monkeypatch):
    import rushes.profile_builder as builder

    profiles_dir = tmp_path / "profiles"
    monkeypatch.setattr(builder, "_supports_profile_dir_fd", lambda: False)

    saved = builder.save_profile(answers(), directory=profiles_dir)
    assert saved.is_file()
    with pytest.raises(builder.ProfileExistsError):
        builder.save_profile(answers(), directory=profiles_dir)

    def unsupported_link(*_args, **_kwargs):
        raise OSError(errno.ENOTSUP, "no links")

    real_link = os.link
    monkeypatch.setattr(os, "link", unsupported_link)
    monkeypatch.setattr(builder, "_is_windows", lambda: True)
    real_rename = os.rename
    rename_calls = []

    def windows_rename(src, dst, **kwargs):
        rename_calls.append((src, dst))
        assert src.read_text().endswith("\n")
        assert not dst.exists()
        return real_rename(src, dst, **kwargs)

    monkeypatch.setattr(os, "rename", windows_rename)
    fallback = builder.save_profile(answers(name="Fallback Profile"), directory=profiles_dir)
    assert fallback.is_file()
    assert len(rename_calls) == 1
    assert rename_calls[0][1] == fallback
    monkeypatch.setattr(os, "link", real_link)

    builder.save_profile(answers(description="replacement"), overwrite=True, directory=profiles_dir)
    assert 'description = "replacement"' in saved.read_text()
    assert sorted(path.suffix for path in profiles_dir.iterdir()) == [".toml", ".toml"]


def test_save_profile_path_fallback_uses_rename_noreplace(tmp_path, monkeypatch):
    import rushes.profile_builder as builder

    profiles_dir = tmp_path / "profiles"
    monkeypatch.setattr(builder, "_supports_profile_dir_fd", lambda: False)
    monkeypatch.setattr(builder, "_is_windows", lambda: False)
    monkeypatch.setattr(os, "link", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError(errno.ENOTSUP, "no links")))
    real_rename = os.rename
    calls = []

    def rename_noreplace(src, dst, **kwargs):
        calls.append((src, dst, kwargs))
        assert src.read_text().endswith("\n")
        assert not dst.exists()
        real_rename(src, dst)
        return True

    monkeypatch.setattr(builder, "_rename_noreplace", rename_noreplace)

    saved = builder.save_profile(answers(), directory=profiles_dir)

    assert saved.is_file()
    assert calls == [(calls[0][0], saved, {})]
    assert sorted(path.name for path in profiles_dir.iterdir()) == ["my-channel.toml"]


def test_save_profile_path_fallback_locks_then_renames(tmp_path, monkeypatch):
    import rushes.profile_builder as builder

    profiles_dir = tmp_path / "profiles"
    monkeypatch.setattr(builder, "_supports_profile_dir_fd", lambda: False)
    monkeypatch.setattr(builder, "_is_windows", lambda: False)
    monkeypatch.setattr(os, "link", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError(errno.ENOTSUP, "no links")))
    monkeypatch.setattr(builder, "_rename_noreplace", lambda *_args, **_kwargs: False)
    real_rename = os.rename

    def locked_rename(src, dst, **kwargs):
        assert (profiles_dir / ".my-channel.toml.lock").is_file()
        assert src.read_text().endswith("\n")
        assert not dst.exists()
        return real_rename(src, dst, **kwargs)

    monkeypatch.setattr(os, "rename", locked_rename)

    saved = builder.save_profile(answers(), directory=profiles_dir)

    assert saved.is_file()
    assert sorted(path.name for path in profiles_dir.iterdir()) == ["my-channel.toml"]


def test_save_profile_failed_locked_rename_leaves_no_destination(tmp_path, monkeypatch):
    import rushes.profile_builder as builder

    profiles_dir = tmp_path / "profiles"
    monkeypatch.setattr(builder, "_supports_profile_dir_fd", lambda: False)
    monkeypatch.setattr(builder, "_is_windows", lambda: False)
    monkeypatch.setattr(os, "link", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError(errno.ENOTSUP, "no links")))
    monkeypatch.setattr(builder, "_rename_noreplace", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(os, "rename", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError(errno.EIO, "write error")))

    with pytest.raises(builder.ProfileBuilderError, match="Could not save profile"):
        builder.save_profile(answers(), directory=profiles_dir)

    assert not (profiles_dir / "my-channel.toml").exists()
    assert list(profiles_dir.iterdir()) == []


def test_save_profile_refuses_when_fallback_lock_is_unavailable(tmp_path, monkeypatch):
    import rushes.profile_builder as builder

    profiles_dir = tmp_path / "profiles"
    profiles_dir.mkdir()
    lock = profiles_dir / ".my-channel.toml.lock"
    lock.write_text("held")
    monkeypatch.setattr(builder, "_supports_profile_dir_fd", lambda: False)
    monkeypatch.setattr(builder, "_is_windows", lambda: False)
    monkeypatch.setattr(os, "link", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError(errno.ENOTSUP, "no links")))
    monkeypatch.setattr(builder, "_rename_noreplace", lambda *_args, **_kwargs: False)

    with pytest.raises(builder.ProfileBuilderError, match="publication lock already exists"):
        builder.save_profile(answers(), directory=profiles_dir)

    assert not (profiles_dir / "my-channel.toml").exists()
    assert lock.read_text() == "held"
    assert sorted(path.name for path in profiles_dir.iterdir()) == [lock.name]


def test_save_profile_dir_fd_fallback_locks_then_renames(tmp_path, monkeypatch):
    import rushes.profile_builder as builder

    profiles_dir = tmp_path / "profiles"
    monkeypatch.setattr(os, "link", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError(errno.ENOTSUP, "no links")))
    monkeypatch.setattr(builder, "_rename_noreplace", lambda *_args, **_kwargs: False)
    real_rename = os.rename

    def locked_rename(src, dst, **kwargs):
        assert os.stat(".my-channel.toml.lock", dir_fd=kwargs["dst_dir_fd"])
        return real_rename(src, dst, **kwargs)

    monkeypatch.setattr(os, "rename", locked_rename)

    saved = builder.save_profile(answers(), directory=profiles_dir)

    assert saved.is_file()
    assert sorted(path.name for path in profiles_dir.iterdir()) == ["my-channel.toml"]


def test_save_profile_uses_open_directory_when_path_is_swapped(tmp_path, monkeypatch):
    from rushes.profile_builder import save_profile

    profiles_dir = tmp_path / "profiles"
    outside = tmp_path / "outside"
    moved = tmp_path / "profiles-moved"
    outside.mkdir()
    real_link = os.link

    def swap_then_link(src, dst, **kwargs):
        profiles_dir.rename(moved)
        profiles_dir.symlink_to(outside, target_is_directory=True)
        return real_link(src, dst, **kwargs)

    monkeypatch.setattr(os, "link", swap_then_link)
    save_profile(answers(), directory=profiles_dir)

    assert not (outside / "my-channel.toml").exists()
    assert (moved / "my-channel.toml").is_file()


def test_overwrite_replaces_hard_link_without_changing_other_name(tmp_path):
    from rushes.profile_builder import save_profile

    profiles_dir = tmp_path / "profiles"
    profiles_dir.mkdir()
    outside = tmp_path / "outside.toml"
    outside.write_text("keep me")
    os.link(outside, profiles_dir / "my-channel.toml")

    save_profile(answers(description="new profile"), overwrite=True, directory=profiles_dir)

    assert outside.read_text() == "keep me"
    assert 'description = "new profile"' in (profiles_dir / "my-channel.toml").read_text()
    assert (profiles_dir / "my-channel.toml").stat().st_ino != outside.stat().st_ino


def test_concurrent_overwrites_publish_only_complete_drafts(tmp_path, monkeypatch):
    from rushes.profile_builder import build_profile, save_profile

    profiles_dir = tmp_path / "profiles"
    save_profile(answers(description="old"), directory=profiles_dir)
    expected = {
        build_profile(answers(description="first")),
        build_profile(answers(description="second")),
    }
    barrier = threading.Barrier(2)
    real_replace = os.replace

    def together(src, dst, **kwargs):
        barrier.wait(timeout=5)
        return real_replace(src, dst, **kwargs)

    monkeypatch.setattr(os, "replace", together)
    errors = []

    def overwrite(description):
        try:
            save_profile(answers(description=description), overwrite=True, directory=profiles_dir)
        except Exception as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    threads = [threading.Thread(target=overwrite, args=(description,)) for description in ("first", "second")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert not errors
    assert (profiles_dir / "my-channel.toml").read_text() in expected
    assert sorted(path.name for path in profiles_dir.iterdir()) == ["my-channel.toml"]
