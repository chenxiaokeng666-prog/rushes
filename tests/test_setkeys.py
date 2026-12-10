"""The shared set-key allowlist (rushes.setkeys): every key is a reviewed, schema-backed creative or quality key."""

import re

import pytest

_FORBIDDEN_SECTIONS = {"llm", "hardware", "publish", "plugins", "cache", "ingest", "stages", "scan", "qa", "lint", "brand"}
# free text that only ends up in the video, its metadata or a word match (reviewed one by one)
# reviewed one by one: keys of a forbidden section that are safe (ingest.audio_track picks an audio stream of a file the
# take already holds, by auto / index / title substring: never a path, glob or file name)
_REVIEWED_EXCEPTIONS = {"ingest.audio_track"}
_TEXT_KEYS = {"package.title", "package.tags", "package.hashtags", "thumbnails.text", "retakes.filler_words"}
# ids, not free text: each is pattern-checked by the schema and only looked up (a track id in the sound library and the
# starter pack, never a path; SFX decision ids from the review pack)
_ID_KEYS = {"sound.music": "^[a-z0-9][a-z0-9._-]{0,63}$", "sound.sfx_mute": "^sfx:[0-9a-f]{10,64}(-[0-9]+)?$"}


def test_safe_set_keys_are_reviewed_creative_keys():
    from rushes.schema import SPEC
    from rushes.setkeys import SAFE_SET_KEYS

    assert len(SAFE_SET_KEYS) > 50
    for key in SAFE_SET_KEYS:
        sec, _, name = key.partition(".")
        assert sec in SPEC and name in SPEC[sec], f"{key} is not a profile key"
        typ, desc, extra = SPEC[sec][name]
        assert sec not in _FORBIDDEN_SECTIONS or key in _REVIEWED_EXCEPTIONS, key
        assert not name.endswith("_env") and "env" not in name.split("_"), key
        assert typ != "object", key  # objects can hide paths and URLs (graphics.links, lower_third)
        free = (typ == "string" and "enum" not in extra) or (
            typ == "array" and extra.get("items", {}).get("type") == "string" and "enum" not in extra.get("items", {})
        )
        if key in _ID_KEYS:
            pat = extra.get("pattern") or extra.get("items", {}).get("pattern")
            assert pat == _ID_KEYS[key], key
            assert "/" not in pat and "\\" not in pat, key  # an id pattern can never spell a path
            continue
        if free:
            assert key in _TEXT_KEYS, f"{key}: free text must be reviewed"
            for word in ("path", "url", "environment", "glob", "template", "ffmpeg", "file"):
                assert not re.search(r"\b" + word, desc.lower()), (key, word)
        elif typ == "array":
            assert extra.get("items", {}).get("type") in ("number", "array"), key


@pytest.mark.parametrize(
    "key", ["llm.provider", "llm.base_url", "llm.api_key_env", "hardware.accel", "hardware.remote", "publish.privacy",
            "plugins.allow", "picture.lut", "audio.music", "sound.library", "render.intro", "ingest.main", "scan.enabled", "qa.max_pause",
            "stages.skip", "graphics.links", "picture.eq", "transcribe.whisper_cpp_model", "retakes.editor_phrases"]
)  # fmt: skip
def test_dangerous_keys_are_not_safe(key):
    from rushes.setkeys import is_safe_set_key

    assert not is_safe_set_key(key)


def test_source_card_local_file_keys_are_not_safe_for_remote_callers():
    """The source-card section can carry local paths, so it stays off every untrusted set-key surface."""
    from rushes.schema import SPEC
    from rushes.setkeys import is_safe_set_key

    assert not any(is_safe_set_key(f"cards.{name}") for name in SPEC["cards"])


def test_sound_keys_are_safe_and_the_library_path_is_not():
    from rushes.schema import SPEC
    from rushes.setkeys import is_safe_set_key

    for name in SPEC["sound"]:
        assert is_safe_set_key(f"sound.{name}") == (name != "library"), name


def test_sound_track_id_pattern_refuses_paths():
    import re

    pat = _ID_KEYS["sound.music"]
    for bad in ("../x", "/etc/passwd", "a/b", "~/music", "C:\\x", ".hidden", "x" * 65):
        assert not re.fullmatch(pat, bad), bad
    for ok in ("auto", "none", "calm-pad", "my_song.v2"):
        assert re.fullmatch(pat, ok), ok


def test_ingest_audio_track_is_a_stream_selector_not_a_path():
    """The one reviewed ingest key: integer or text, matched only against the stream titles of a file already chosen by
    the profile (ingest.main / ingest.audio stay unsafe); its description names no path, glob or file to open."""
    from rushes.schema import SPEC
    from rushes.setkeys import is_safe_set_key

    typ, desc, _extra = SPEC["ingest"]["audio_track"]
    assert typ == ["integer", "string"]
    for word in ("path", "glob", "url", "environment", "folder"):
        assert word not in desc.lower(), word
    assert not any(is_safe_set_key(f"ingest.{k}") for k in SPEC["ingest"] if k != "audio_track")
