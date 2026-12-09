"""Profiles: one TOML file per video type.

A profile holds everything that makes one kind of video look and feel right. Profiles layer:

    built-in base.toml  <-  extends chain (e.g. talking-head)  <-  your profile  <-  --hardware preset  <-  --set overrides
    brand.toml (shared by all of a creator's profiles) fills [brand_values]

Search path, first match wins: --profile-path dirs, $RUSHES_PROFILE_PATH (os.pathsep-separated), ./profiles,
~/.config/rushes/profiles, then the built-in profiles shipped with Rushes.
"""

from __future__ import annotations

import copy
import difflib
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jsonschema

from .schema import BRAND, SPEC, TOP, json_schema

DATA = Path(__file__).resolve().parent / "data"
BUILTIN = DATA / "profiles"


class ProfileError(Exception):
    pass


def search_path(extra: list[str] | None = None) -> list[Path]:
    dirs: list[Path] = [Path(p) for p in (extra or [])]
    env = os.environ.get("RUSHES_PROFILE_PATH", "")
    dirs += [Path(p).expanduser() for p in env.split(os.pathsep) if p]
    dirs += [Path.cwd() / "profiles", Path.home() / ".config" / "rushes" / "profiles", BUILTIN]
    return [d for d in dirs if d.is_dir()]


def find(name: str, extra: list[str] | None = None, sub: str = "") -> Path:
    p = Path(name).expanduser()
    if p.suffix == ".toml" and p.exists():
        return p.resolve()
    for d in search_path(extra):
        c = (d / sub / f"{name}.toml") if sub else (d / f"{name}.toml")
        if c.exists():
            return c.resolve()
    avail = sorted({q.stem for d in search_path(extra) for q in ((d / sub) if sub else d).glob("*.toml")})
    hint = difflib.get_close_matches(name, avail, n=1)
    raise ProfileError(
        f"no {sub.rstrip('/') or 'profile'} named '{name}'"
        + (f" (did you mean '{hint[0]}'?)" if hint else "")
        + f". Available: {', '.join(avail)}"
    )


def list_profiles(extra: list[str] | None = None) -> list[tuple[str, Path, str]]:
    seen: dict[str, tuple[str, Path, str]] = {}
    for d in search_path(extra):
        for q in sorted(d.glob("*.toml")):
            if q.stem in seen or q.stem == "brand" or q.name.startswith("brand"):
                continue
            try:
                desc = tomllib.loads(q.read_text()).get("description", "")
            except tomllib.TOMLDecodeError as e:
                desc = f"(invalid TOML: {e})"
            seen[q.stem] = (q.stem, q, desc)
    return list(seen.values())


def _read(p: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(p.read_text())
    except tomllib.TOMLDecodeError as e:
        raise ProfileError(f"{p}: invalid TOML: {e}") from e


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and key not in _DICT_KEYS:
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


_DICT_KEYS = {"lint.proper", "brand_values.links", "graphics.links", "graphics.lower_third", "graphics.end_card"}


def unflatten(flat: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in flat.items():
        parts = k.split(".")
        cur = out
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = copy.deepcopy(v)
    return out


@dataclass
class Profile:
    name: str
    path: Path
    values: dict[str, Any]  # flat dotted keys -> value
    source: dict[str, str] = field(default_factory=dict)  # flat key -> file it came from
    chain: list[Path] = field(default_factory=list)
    platforms: dict[str, dict[str, Any]] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)

    def section(self, sec: str) -> dict[str, Any]:
        n = len(sec) + 1
        return {k[n:]: v for k, v in self.values.items() if k.startswith(sec + ".")}

    def subset(self, prefixes: list[str]) -> dict[str, Any]:
        """The values a stage reads: its cache key depends on exactly these."""
        return {k: v for k, v in sorted(self.values.items()) if any(k == p or k.startswith(p + ".") for p in prefixes)}

    def tree(self) -> dict[str, Any]:
        return unflatten(self.values)


def _layer(flat: dict[str, Any], source: dict[str, str], data: dict[str, Any], label: str) -> None:
    for k, v in flatten(data).items():
        if k in ("extends",):
            continue
        flat[k] = v
        source[k] = label


def load(
    name: str,
    extra: list[str] | None = None,
    hardware: str | None = None,
    overrides: list[str] | None = None,
    validate_it: bool = True,
) -> Profile:
    path = find(name, extra)
    chain: list[Path] = []
    p: Path | None = path
    while p is not None:
        if p in chain:
            raise ProfileError("extends loop: " + " -> ".join(str(x) for x in chain + [p]))
        chain.append(p)
        ext = _read(p).get("extends")
        if ext:
            # a profile may extend a same-named built-in (e.g. a private talking-head.toml extending the built-in one)
            if ext == p.stem:
                p = _find_in(ext, [d for d in search_path(extra) if d.resolve() != p.parent.resolve()])
            else:
                p = find(ext, extra)
        elif p.resolve() != (BUILTIN / "base.toml").resolve():
            p = (BUILTIN / "base.toml").resolve()
        else:
            p = None
    flat: dict[str, Any] = {}
    source: dict[str, str] = {}
    brand_file: Path | None = None
    for f in reversed(chain):
        data = _read(f)
        if "brand" in data:
            brand_file = (f.parent / data["brand"]).expanduser().resolve()
        _layer(flat, source, data, str(f))
    if brand_file is not None:
        if not brand_file.exists():
            raise ProfileError(f"brand file not found: {brand_file}")
        b = _read(brand_file).get("brand", {})
        for k, v in b.items():
            if k in ("font_dir", "logo") and v:
                v = str((brand_file.parent / v).expanduser().resolve())
            flat[f"brand_values.{k}"] = v
            source[f"brand_values.{k}"] = str(brand_file)
    if hardware:
        hp = find(hardware, extra, sub="hardware")
        _layer(flat, source, {k: v for k, v in _read(hp).items() if k not in ("name", "description")}, str(hp))
    for o in overrides or []:
        if "=" not in o:
            raise ProfileError(f"--set needs key=value, got '{o}'")
        k, v = o.split("=", 1)
        try:
            val = tomllib.loads(f"v = {v}")["v"]
        except tomllib.TOMLDecodeError:
            val = v
        flat[k.strip()] = val
        source[k.strip()] = "--set"
    if source.get("name") != str(path):
        flat["name"] = path.stem
        source["name"] = str(path)
    prof = Profile(name=path.stem, path=path, values=flat, source=source, chain=chain)
    if validate_it:
        errs = validate(prof)
        if errs:
            raise ProfileError(f"profile '{path.stem}' is invalid:\n  " + "\n  ".join(errs))
    for plat in flat.get("platforms", []) or []:
        try:
            prof.platforms[plat] = _read(find(plat, extra, sub="platforms"))
        except ProfileError as e:
            if validate_it:
                raise
            prof.platforms[plat] = {"error": str(e)}
    return prof


def _find_in(name: str, dirs: list[Path]) -> Path:
    for d in dirs:
        if (d / f"{name}.toml").exists():
            return (d / f"{name}.toml").resolve()
    raise ProfileError(f"extends '{name}': no other profile with that name on the search path")


def validate(prof: Profile) -> list[str]:
    """Clear, actionable errors: file, key, problem, and a did-you-mean for typos."""
    tree = prof.tree()
    errs = []
    schema = json_schema()
    sections = list(schema["properties"])
    v = jsonschema.Draft202012Validator(schema)
    for e in sorted(v.iter_errors(tree), key=lambda e: list(e.absolute_path)):
        path = ".".join(str(x) for x in e.absolute_path)
        top = str(e.absolute_path[0]) if e.absolute_path else ""
        if top and top not in sections:  # an unknown section is read as a plugin family; report it as a typo first
            hint = difflib.get_close_matches(top, sections, n=1)
            src = next((s for kk, s in prof.source.items() if kk == top or kk.startswith(top + ".")), "?")
            msg = f"{top}: unknown section (in {src})" + (f"; did you mean '{hint[0]}'?" if hint else "")
            msg += "; a plugin engine family section may hold only engine and params"
            if msg not in errs:
                errs.append(msg)
            continue
        if e.validator == "additionalProperties":
            parent = path
            bad = [k for k in (e.instance or {}) if k not in (e.schema.get("properties") or {})]
            for k in bad:
                full = f"{parent}.{k}" if parent else k
                known = list((e.schema.get("properties") or {}).keys())
                hint = difflib.get_close_matches(k, known, n=1)
                src = prof.source.get(full) or next((s for kk, s in prof.source.items() if kk.startswith(full + ".")), "?")
                errs.append(
                    f"{full}: unknown key (in {src})"
                    + (f"; did you mean '{hint[0]}'?" if hint else f"; known keys: {', '.join(known)}")
                )
            continue
        src = prof.source.get(path, "?")
        errs.append(f"{path}: {e.message} (in {src})")
    from .engines import PORTS  # noqa: PLC0415

    for top in tree:  # a plugin family section passes the schema; one spelled like a core section is a typo
        if top in sections or top in PORTS:  # a registered engine family is a real section
            continue
        hint = difflib.get_close_matches(top, sections, n=1, cutoff=0.8)
        if hint:
            src = next((s for kk, s in prof.source.items() if kk == top or kk.startswith(top + ".")), "?")
            msg = f"{top}: unknown section (in {src}); did you mean '{hint[0]}'?"
            if msg not in errs and not any(e.startswith(f"{top}: unknown section") for e in errs):
                errs.append(msg)
    run_skip = prof.get("stages.skip") or []
    from .pipeline import STAGE_NAMES  # noqa: PLC0415

    for s in run_skip:
        if s not in STAGE_NAMES:
            hint = difflib.get_close_matches(s, STAGE_NAMES, n=1)
            errs.append(f"stages.skip: unknown stage '{s}'" + (f"; did you mean '{hint[0]}'?" if hint else ""))
    if prof.get("bokeh.enabled") and not prof.get("matte.enabled"):
        src = prof.source.get("bokeh.enabled", "?")
        errs.append(
            f"bokeh.enabled = true needs matte.enabled = true (in {src}): bokeh blurs behind the subject matte, and "
            "without it every piece would pass through unchanged; set matte.enabled = true or bokeh.enabled = false"
        )
    if prof.get("shorts.min_s", 0) > prof.get("shorts.max_s", 1e9):
        errs.append("shorts.min_s is larger than shorts.max_s")
    return errs


def explain(prof: Profile) -> list[tuple[str, Any, str]]:
    base = str((BUILTIN / "base.toml").resolve())
    rows = []
    for k in sorted(prof.values):
        src = prof.source.get(k, "(derived)")
        label = (
            "base (built-in)"
            if src == base
            else (src.replace(str(BUILTIN.resolve()) + os.sep, "built-in:") if src.startswith(str(BUILTIN.resolve())) else src)
        )
        rows.append((k, prof.values[k], label))
    return rows


def diff(a: Profile, b: Profile) -> list[tuple[str, Any, Any]]:
    keys = sorted(set(a.values) | set(b.values))
    return [
        (k, a.values.get(k, "(unset)"), b.values.get(k, "(unset)"))
        for k in keys
        if a.values.get(k, "(unset)") != b.values.get(k, "(unset)") and k != "name"
    ]


def new(name: str, extends: str, dest_dir: Path, description: str = "") -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    p = dest_dir / f"{name}.toml"
    if p.exists():
        raise ProfileError(f"{p} already exists")
    find(extends)  # must exist
    p.write_text(f'''# {name}: your profile. Only write what differs from "{extends}"; `rushes profile explain {name}` shows every
# effective value and where it came from. Keys: docs/profile-reference.md.
description = "{description or f"My {extends} videos"}"
extends = "{extends}"
# brand = "brand.toml"
changelog = ["created from {extends}"]

# [cut]
# max_pause = 0.6

# [captions]
# max_chars = 28
''')
    return p


def known_keys() -> set[str]:
    ks = set(TOP)
    for sec, keys in SPEC.items():
        ks |= {f"{sec}.{k}" for k in keys}
    ks |= {f"brand_values.{k}" for k in BRAND}
    return ks


# The only profile keys a take's edits.json ``profile`` may set (per-take values, written by ``rushes feedback apply``
# or by hand). edits.json can come from an agent or a third party, so this is the reviewed allowlist of creative and
# quality keys from the agent tools (D1b ``AGENT_SET_KEYS``) minus ``package.*`` (title, tags and hashtags go into
# upload metadata). Never ``llm.*``, ``hardware.*``, ``publish.*``, ``plugins.*``, safety gates (``scan.*``, ``qa.*``,
# ``lint.*``, ``stages.skip``) or a key whose value is a path, URL, glob, template name, raw ffmpeg argument or
# environment variable name. Adding a key needs the same review.
TAKE_SET_KEYS: frozenset[str] = frozenset(
    {
        # transcript sentence building and retakes
        "transcribe.sentence_gap",
        "retakes.enabled",
        "retakes.min_shared_words",
        "retakes.filler_words",
        "retakes.cut_fragments",
        # chapters
        "plan.chapters",
        "plan.chapter_every",
        "plan.chapter_min_gap",
        "plan.min_chapters",
        # cut
        "cut.engine",
        "cut.max_pause",
        "cut.pre_roll",
        "cut.post_roll",
        "cut.min_piece",
        "cut.fade_ms",
        "cut.silence_db",
        "cut.max_cuts_per_min",
        # picture
        "picture.layout",
        "picture.pip_corner",
        "picture.pip_size",
        "picture.pip_margin",
        "picture.fit",
        "picture.denoise",
        # audio levels and the voice chain
        "audio.target_lufs",
        "audio.true_peak",
        "audio.highpass",
        "audio.denoise",
        "audio.compress",
        "audio.deess",
        "audio.music_duck_db",
        "audio.chain",
        "audio.eq",
        "audio.deplosive",
        "audio.expander",
        "audio.deesser",
        "audio.duck_db",
        "audio.duck_attack",
        "audio.duck_release",
        # matte, skin, bokeh
        "matte.enabled",
        "skin.enabled",
        "skin.strength",
        "skin.redness",
        "skin.protect_beard",
        "bokeh.enabled",
        "bokeh.strength",
        "bokeh.keep_sharp",
        "bokeh.grain",
        "bokeh.face_sharpen",
        # graphics options
        "graphics.enabled",
        "graphics.link_cards",
        "graphics.chapter_cards",
        "graphics.min_gap",
        "graphics.hold",
        # camera overlay
        "camoverlay.enabled",
        "camoverlay.style",
        "camoverlay.size",
        "camoverlay.margin",
        "camoverlay.face_share",
        "camoverlay.busy",
        "camoverlay.calm_ratio",
        "camoverlay.min_dwell",
        "camoverlay.hide_busy",
        "camoverlay.morph_s",
        "camoverlay.shadow",
        # captions
        "captions.burn",
        "captions.style",
        "captions.max_chars",
        "captions.lines",
        "captions.size",
        "captions.position",
        "captions.outline",
        "captions.srt",
        "captions.vtt",
        "captions.max_cps",
        "captions.place",
        "captions.candidates",
        "captions.busy",
        "captions.halo_above",
        # render size and the working files
        "render.width",
        "render.height",
        "render.fps",
        "render.export_timeline",
        "render.mezzanine",
        "render.keep_mezzanine",
        # thumbnails, shorts (the package keys are left out: upload metadata)
        "thumbnails.count",
        "thumbnails.text",
        "thumbnails.max_words",
        "shorts.count",
        "shorts.min_s",
        "shorts.max_s",
        "shorts.fit",
    }
)


def with_take_values(prof: Profile, values: dict[str, Any], where: str) -> Profile:
    """``prof`` with per-take values (edits.json ``profile``: ``{"<dotted key>": value}``) layered last, after
    ``--set``. Each key must be a known profile key, and a value must not add a validation error the profile did not
    already have. Returns a new Profile (``prof`` is unchanged). A bad key or value is a usage error naming ``where``."""
    from .contract import RushesError  # noqa: PLC0415

    if not values:
        return prof
    known = known_keys()
    for k in values:
        if k not in known:
            hint = difflib.get_close_matches(k, sorted(TAKE_SET_KEYS), n=1)
            raise RushesError(
                "usage",
                f"{where}: profile: unknown key '{k}'",
                fix=f"in {where} profile: " + (f"did you mean '{hint[0]}'?" if hint else "see docs/profile-reference.md"),
                file=where,
            )
        if k not in TAKE_SET_KEYS:
            raise RushesError(
                "usage",
                f"{where}: profile: '{k}' cannot be set per take",
                fix=f"remove '{k}' from {where} profile; set it in the profile or with --set (a take may set only "
                "creative and quality keys: rushes.profiles.TAKE_SET_KEYS)",
                file=where,
            )
    for k in values:
        if prof.source.get(k) == "--set":
            from .util import log  # noqa: PLC0415

            log(f"warning: {where} profile sets {k}, overriding --set {k}={prof.values.get(k)!r}")
    flat = {**prof.values, **copy.deepcopy(values)}
    source = {**prof.source, **dict.fromkeys(values, where)}
    out = Profile(name=prof.name, path=prof.path, values=flat, source=source, chain=list(prof.chain), platforms=prof.platforms)
    before = set(validate(prof))
    new = [e for e in validate(out) if e not in before]
    if new:
        raise RushesError(
            "usage",
            f"{where}: profile: " + "; ".join(new),
            fix=f"fix the value(s) in {where} profile (keys and types: docs/profile-reference.md)",
            file=where,
        )
    return out
