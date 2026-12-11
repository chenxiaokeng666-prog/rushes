import json
import tomllib

import pytest

from rushes import profiles as P
from rushes.schema import SPEC, json_schema, reference_markdown

from .conftest import ROOT

BUILTINS = [
    "talking-head",
    "screen-tutorial",
    "podcast-2cam",
    "vlog",
    "gameplay",
    "short-vertical",
    "news-explainer",
    "voiceover-essay",
]


@pytest.mark.parametrize("name", BUILTINS)
def test_builtin_profiles_valid(name):
    prof = P.load(name)
    assert not P.validate(prof)
    assert prof.get("publish.privacy") == "private"


def test_every_builtin_profile_has_no_unknown_keys():
    names = sorted(p.stem for p in P.BUILTIN.glob("*.toml"))
    for name in names:
        prof = P.load(name, validate_it=False)
        assert not [error for error in P.validate(prof) if "unknown" in error], name


@pytest.mark.parametrize("name", ["news-explainer", "voiceover-essay"])
def test_narrated_builtin_profiles_resolve_from_base(name, capsys):
    from rushes.cli import main

    prof = P.load(name)
    assert [path.stem for path in prof.chain] == [name, "base"]
    assert main(["profile", "show", name]) == 0
    assert "unknown key" not in capsys.readouterr().err


def test_narrated_profiles_use_available_graceful_features():
    news = P.load("news-explainer")
    essay = P.load("voiceover-essay")
    assert news.get("layout.enabled") is True
    assert essay.get("transcribe.align") == "auto"
    assert essay.get("chapters.strip") is True
    assert essay.get("graphics.subscribe") is True
    assert essay.get("package.category") == "22"
    assert "emphasis" not in essay.get("description").lower()


def test_camera_only_fallback_is_enabled_only_for_news_explainer():
    for name in BUILTINS:
        assert P.load(name).get("ingest.cam_as_main_when_alone") is (name == "news-explainer")


@pytest.mark.parametrize("name", BUILTINS)
def test_builtin_profiles_default_to_no_move_sfx(name):
    prof = P.load(name)
    assert "moves" not in prof.get("sound.sfx_on")
    if prof.get("sound.sfx") != "off":
        assert prof.get("sound.sfx_on") == ["graphics"]
        assert 0 < prof.get("sound.sfx_max_per_min") <= 1


def test_default_soundscape_keeps_beds_well_below_voice():
    talking = P.load("talking-head")
    tutorial = P.load("screen-tutorial")
    assert talking.get("sound.ambience_db") == tutorial.get("sound.ambience_db") == -58.0
    assert talking.get("sound.music_under_db") >= 24.0


def test_legacy_profile_with_only_subtle_sfx_uses_safe_defaults(tmp_path):
    (tmp_path / "legacy.toml").write_text('[sound]\nsfx = "subtle"\n')
    prof = P.load("legacy", [str(tmp_path)])
    assert not P.validate(prof)
    assert prof.get("sound.sfx") == "subtle"
    assert prof.get("sound.sfx_on") == ["graphics"]
    assert prof.get("sound.sfx_max_per_min") == 1


@pytest.mark.parametrize("name", ["example-tutorials", "nasa-interview"])
def test_shipped_example_profiles_inherit_silent_camera_moves(name):
    prof = P.load(name, [str(ROOT / "examples" / "profiles")])
    assert prof.get("sound.sfx_on") == ["graphics"]
    assert prof.get("sound.sfx_max_per_min") == 1


def test_intro_defaults_after_the_hook_but_remains_disabled_without_a_clip():
    prof = P.load("base")
    assert prof.get("intro.place") == "after_hook"
    assert prof.get("render.intro") == ""


def test_base_has_every_schema_key():
    base = tomllib.loads((P.BUILTIN / "base.toml").read_text())
    for sec, keys in SPEC.items():
        for k in keys:
            assert k in base.get(sec, {}), f"base.toml is missing [{sec}] {k}"


def test_schema_file_in_sync():
    committed = json.loads((P.DATA / "schema" / "profile.schema.json").read_text())
    assert committed == json_schema(), "run: rushes profile schema > src/rushes/data/schema/profile.schema.json"


def test_camoverlay_corner_schema_accepts_auto_corners_and_side_aliases():
    prop = json_schema()["properties"]["camoverlay"]["properties"]["corner"]
    assert prop["enum"] == ["auto", "bottom-left", "bottom-right", "top-left", "top-right", "left", "right"]


def test_reference_doc_in_sync():
    assert (ROOT / "docs" / "profile-reference.md").read_text() == reference_markdown(), (
        "run: rushes profile schema --markdown > docs/profile-reference.md"
    )


def test_extends_chain_and_provenance():
    prof = P.load("vlog")  # vlog -> talking-head -> base
    names = [p.stem for p in prof.chain]
    assert names == ["vlog", "talking-head", "base"]
    assert prof.get("cut.max_pause") == 1.1 and prof.source["cut.max_pause"].endswith("vlog.toml")
    assert prof.get("picture.fit") == "crop" and prof.source["picture.fit"].endswith("talking-head.toml")
    assert prof.source["audio.true_peak"].endswith("base.toml")


@pytest.mark.parametrize(
    ("keys", "unknown", "hint"),
    [
        (["cutt"], "cutt", "did you mean 'cut'?"),
        (["zzzqqq"], "zzzqqq", "see docs/profile-reference.md"),
        (["cut", "cut.max_paus", "zzzqqq"], "cut.max_paus", "did you mean 'cut.max_pause'?"),
    ],
)
def test_profile_explain_rejects_unknown_keys(keys, unknown, hint, capsys):
    from rushes.cli import main

    with pytest.raises(SystemExit) as exc:
        raise SystemExit(main(["profile", "explain", "talking-head", "--keys", *keys]))
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"'{unknown}'" in captured.err
    assert hint in captured.err


@pytest.mark.parametrize("key", ["cut", "cut.max_pause"])
def test_profile_explain_filters_valid_keys(key, capsys):
    from rushes.cli import main

    assert main(["profile", "explain", "talking-head", "--keys", key]) == 0
    rows = capsys.readouterr().out.splitlines()
    assert rows
    expected = [name for name, _, _ in P.explain(P.load("talking-head")) if name == key or name.startswith(key + ".")]
    assert [row.split()[0] for row in rows] == expected


def test_unknown_key_did_you_mean(tmp_path):
    (tmp_path / "typo.toml").write_text('extends = "talking-head"\n[cut]\nmax_paus = 0.5\n')
    with pytest.raises(P.ProfileError) as e:
        P.load("typo", [str(tmp_path)])
    assert "cut.max_paus" in str(e.value) and "max_pause" in str(e.value)


def test_bad_enum_and_type(tmp_path):
    (tmp_path / "bad.toml").write_text('[publish]\nprivacy = "everyone"\n[cut]\nmax_pause = "long"\n')
    errs = P.validate(P.load("bad", [str(tmp_path)], validate_it=False))
    assert any("publish.privacy" in e for e in errs) and any("cut.max_pause" in e for e in errs)


def test_set_override_and_hardware():
    prof = P.load("talking-head", hardware="nvidia", overrides=["cut.max_pause=0.5", 'captions.style="highlight"'])
    assert prof.get("cut.max_pause") == 0.5 and prof.source["cut.max_pause"] == "--set"
    assert prof.get("hardware.accel") == "cuda"
    assert prof.get("captions.style") == "highlight"


def test_user_profile_shadows_and_extends_builtin(tmp_path):
    (tmp_path / "talking-head.toml").write_text('extends = "talking-head"\n[cut]\nmax_pause = 0.6\n')
    prof = P.load("talking-head", [str(tmp_path)])
    assert prof.get("cut.max_pause") == 0.6
    assert prof.get("picture.fit") == "crop"  # still inherits the built-in talking-head


def test_builtin_qualified_profile_ignores_search_path_shadow(tmp_path):
    (tmp_path / "talking-head.toml").write_text("[cut]\nmax_pause = 9.0\n")
    prof = P.load("builtin:talking-head", [str(tmp_path)])
    assert prof.path == (P.BUILTIN / "talking-head.toml").resolve()
    builtin = tomllib.loads((P.BUILTIN / "talking-head.toml").read_text())
    assert prof.get("cut.max_pause") == builtin["cut"]["max_pause"] != 9.0


def test_brand_file(tmp_path):
    (tmp_path / "brand.toml").write_text(
        '[brand]\nname = "Example Show"\naccent_color = "#ff8800"\n[brand.links]\nSite = "https://example.org"\n'
    )
    (tmp_path / "show.toml").write_text('extends = "talking-head"\nbrand = "brand.toml"\n')
    prof = P.load("show", [str(tmp_path)])
    assert prof.get("brand_values.accent_color") == "#ff8800"
    assert prof.get("brand_values.links") == {"Site": "https://example.org"}


def test_diff_and_new(tmp_path):
    rows = P.diff(P.load("talking-head"), P.load("short-vertical"))
    assert any(k == "render.height" for k, _, _ in rows)
    p = P.new("mine", "screen-tutorial", tmp_path)
    prof = P.load("mine", [str(tmp_path)])
    assert prof.get("picture.layout") == "pip" and p.exists()


def test_extends_loop(tmp_path):
    (tmp_path / "a.toml").write_text('extends = "b"\n')
    (tmp_path / "b.toml").write_text('extends = "a"\n')
    with pytest.raises(P.ProfileError, match="loop"):
        P.load("a", [str(tmp_path)])


def test_cache_subset_only_read_keys():
    a = P.load("talking-head")
    b = P.load("talking-head", overrides=["captions.max_chars=20"])
    assert a.subset(["cut"]) == b.subset(["cut"])
    assert a.subset(["captions"]) != b.subset(["captions"])


def test_reference_doc_independent_of_port_registration_order():
    # A fixture that swaps a port re-inserts it at the end of PORTS; the generated reference must not change.
    from rushes.engines import PORTS, builtin_ports
    from rushes.schema import json_schema

    builtin_ports()
    before, schema_before = reference_markdown(), json_schema()
    real = PORTS.pop("matte")
    PORTS["matte"] = real
    assert reference_markdown() == before
    assert list(json_schema()["properties"]) == list(schema_before["properties"])


def test_bokeh_without_matte_is_a_profile_error():
    """bokeh blurs behind the subject matte: on without matte it would pass every piece through, so refuse it."""
    with pytest.raises(P.ProfileError) as e:
        P.load("talking-head", overrides=["bokeh.enabled=true", "matte.enabled=false"])
    assert "bokeh.enabled" in str(e.value) and "matte.enabled = true" in str(e.value)
    assert not P.validate(P.load("talking-head", overrides=["bokeh.enabled=true", "matte.enabled=true"]))


MEDIAPIPE_BOKEH = ["bokeh.enabled=true", "matte.enabled=true", 'matte.engine="matte/mediapipe"']


def test_bokeh_over_mediapipe_warns_not_errors():
    """Blur over the coarse CPU matte risks the bokeh_band_range gate: a warning that names the gate and the fix, never
    a profile error (the profile loads and validates)."""
    prof = P.load("talking-head", overrides=MEDIAPIPE_BOKEH)
    assert not P.validate(prof)
    ws = P.warnings(prof)
    assert len(ws) == 1
    w = ws[0]
    assert "bokeh_band_range" in w and "matte/mediapipe" in w
    assert "matte/birefnet" in w and "GPU" in w and "remote worker" in w


@pytest.mark.parametrize(
    "overrides",
    [
        ["bokeh.enabled=true", "matte.enabled=true"],  # birefnet (the default engine)
        ["bokeh.enabled=false", "matte.enabled=true", 'matte.engine="matte/mediapipe"'],  # no blur: the matte is fine
        [],
    ],
)
def test_no_bokeh_warning_over_birefnet_or_without_bokeh(overrides):
    assert P.warnings(P.load("talking-head", overrides=overrides)) == []


def test_profile_validate_json_carries_the_warning(capsys):
    from rushes.cli import main

    rc = main(["profile", "validate", "talking-head", *[x for o in MEDIAPIPE_BOKEH for x in ("--set", o)], "--json"])
    env = json.loads(capsys.readouterr().out)
    assert rc == 0 and env["ok"] is True and env["data"]["errors"] == []
    assert any("bokeh_band_range" in w for w in env["warnings"])
    assert env["data"]["warnings"] == env["warnings"]


# ---- PF7: long-form loudness comes from the platform file --------------------------------------------------------------


def test_loudness_target_from_the_platform_file():
    """base says "platform": YouTube long-form resolves to the platform file's -14 LUFS / -1.0 dBTP, and explain names
    the platform file as the source (no number duplicated in the profiles)."""
    for name in ("base", "talking-head", "vlog", "screen-tutorial", "podcast-2cam"):
        prof = P.load(name)
        assert prof.get("audio.target_lufs") == -14.0, name
        assert prof.get("qa.max_true_peak") == -1.0, name
        assert prof.source["audio.target_lufs"].endswith("platforms/youtube.toml"), prof.source["audio.target_lufs"]
    yt = tomllib.loads((P.BUILTIN / "platforms" / "youtube.toml").read_text())
    assert yt["loudness_reference_lufs"] == -14.0 and yt["true_peak_dbtp"] == -1.0
    assert tomllib.loads((P.BUILTIN / "base.toml").read_text())["audio"]["target_lufs"] == "platform"


def test_explicit_loudness_wins_over_the_platform(tmp_path):
    assert P.load("short-vertical").get("audio.target_lufs") == -14.0
    prof = P.load("base", overrides=["audio.target_lufs=-16"])
    assert prof.get("audio.target_lufs") == -16 and prof.source["audio.target_lufs"] == "--set"


@pytest.mark.parametrize("strict", [True, False])
def test_platform_loudness_without_a_platform_falls_back_with_a_warning(tmp_path, capsys, monkeypatch, strict):
    """No listed platform gives a loudness: -16 LUFS / -1.0 dBTP, a WARNING naming the fix, never a failure and never a
    "platform" string left for a stage's float() (the non-strict load too)."""
    import rushes.util

    monkeypatch.setattr(rushes.util, "QUIET", False)
    (tmp_path / "noplat.toml").write_text('platforms = ["vimeo"]\n')
    prof = P.load("noplat", [str(tmp_path)], validate_it=strict)
    assert prof.get("audio.target_lufs") == -16.0 and prof.get("qa.max_true_peak") == -1.0
    assert prof.source["audio.target_lufs"].startswith("default")
    err = capsys.readouterr().err
    assert "WARNING" in err and "audio.target_lufs" in err and "Set audio.target_lufs to a number" in err


def test_loudness_and_true_peak_come_from_the_same_platform(tmp_path):
    """The platform that sets the LUFS also sets the TP gate; a later platform's TP is never mixed in."""
    plats = tmp_path / "platforms"
    plats.mkdir()
    (plats / "loudonly.toml").write_text('name = "loudonly"\nloudness_reference_lufs = -15.0\n')
    (tmp_path / "mix.toml").write_text('platforms = ["loudonly", "youtube"]\n')
    prof = P.load("mix", [str(tmp_path)])
    assert prof.get("audio.target_lufs") == -15.0
    assert prof.get("qa.max_true_peak") == -1.0 and prof.source["qa.max_true_peak"].startswith("default")


def test_platform_word_is_the_only_string_allowed(tmp_path):
    (tmp_path / "bad.toml").write_text('[audio]\ntarget_lufs = "loud"\n')
    errs = P.validate(P.load("bad", [str(tmp_path)], validate_it=False))
    assert any("audio.target_lufs" in e for e in errs)


def test_turning_refine_on_warns():
    from rushes.profiles import load, warnings

    prof = load("talking-head", overrides=["matte.enabled=true", "matte.refine=colour"])
    assert any("matte.refine = colour" in w and "experimental" in w for w in warnings(prof))
    off = load("talking-head", overrides=["matte.enabled=true"])
    assert not any("matte.refine" in w for w in warnings(off))
