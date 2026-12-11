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
from .util import log

DATA = Path(__file__).resolve().parent / "data"
BUILTIN = DATA / "profiles"


class ProfileError(Exception):
    pass


SEARCH_KINDS = ("extra", "env", "cwd", "user", "builtin")


def _search_kinds() -> set[str]:
    """RUSHES_PROFILE_SEARCH (comma-separated kinds) narrows the search path; agent tool children set builtin,user."""
    v = os.environ.get("RUSHES_PROFILE_SEARCH", "")
    return {k.strip() for k in v.split(",") if k.strip()} if v else set(SEARCH_KINDS)


def search_path(extra: list[str] | None = None) -> list[Path]:
    kinds = _search_kinds()
    dirs: list[Path] = [Path(p) for p in (extra or [])] if "extra" in kinds else []
    if "env" in kinds:
        env = os.environ.get("RUSHES_PROFILE_PATH", "")
        dirs += [Path(p).expanduser() for p in env.split(os.pathsep) if p]
    if "cwd" in kinds:
        dirs.append(Path.cwd() / "profiles")
    if "user" in kinds:
        dirs.append(Path.home() / ".config" / "rushes" / "profiles")
    if "builtin" in kinds:
        dirs.append(BUILTIN)
    return [d for d in dirs if d.is_dir()]


# Keys a profile layer that is not built in may not set during an agent session (RUSHES_AGENT_GUARD=1): the ones that
# send data off the machine or name a credential. Other user keys (brand, ingest globs, intro, music ...) only read
# local files into the video and stay allowed, so the user's own profiles keep working.
# hardware.remote = "off" only keeps work on this machine, so it stays allowed. publish.* is not guarded: publishing
# needs its own command, which no agent tool offers.
AGENT_GUARDED_SECTIONS = ("llm", "cards")
AGENT_GUARDED_KEYS = ("hardware.remote", "hardware.remote_families")
AGENT_ALLOWED_VALUES = {"hardware.remote": "off"}


def _agent_guard(layers: list[Path]) -> None:
    if os.environ.get("RUSHES_AGENT_GUARD") != "1":
        return
    for f in layers:
        if f.resolve().is_relative_to(BUILTIN.resolve()):
            continue
        flat: dict[str, Any] = {}
        _layer(flat, {}, _read(f), str(f))
        bad = sorted(
            k
            for k in flat
            if (k.split(".", 1)[0] in AGENT_GUARDED_SECTIONS or k in AGENT_GUARDED_KEYS or k.rsplit(".", 1)[-1].endswith("_env"))
            and not (k in AGENT_ALLOWED_VALUES and flat[k] == AGENT_ALLOWED_VALUES[k])
        )
        if bad:
            raise ProfileError(
                f"agent session: profile layer {f} sets {', '.join(bad)}; agent sessions refuse network and credential "
                "keys from profiles that are not built in (run it yourself without the agent)"
            )


def find(name: str, extra: list[str] | None = None, sub: str = "") -> Path:
    if name.startswith("builtin:"):
        builtin_name = name.removeprefix("builtin:")
        if not builtin_name or Path(builtin_name).name != builtin_name or Path(builtin_name).suffix:
            raise ProfileError(f"invalid built-in profile name '{name}'")
        candidate = BUILTIN / sub / f"{builtin_name}.toml" if sub else BUILTIN / f"{builtin_name}.toml"
        if candidate.is_file():
            return candidate.resolve()
        raise ProfileError(f"no built-in {sub.rstrip('/') or 'profile'} named '{builtin_name}'")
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


_DICT_KEYS = {"lint.proper", "brand_values.links", "graphics.links", "broll.inserts", "graphics.lower_third", "graphics.end_card"}

# Resource and cache-capacity settings alter how work runs, never the bytes a stage produces. Keep this one central
# list so a stage that reads a whole section cannot accidentally put a worker count into its cache key.
NON_OUTPUT_KEYS = frozenset(
    {
        "hardware.max_memory_gb",
        "hardware.schedule",
        "hardware.parallel",
        "hardware.threads",
        "hardware.reserve_cores",
        "hardware.utilization",
        "analyze.workers",
        "cache.range_max_gb",
    }
)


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
        return {
            k: v
            for k, v in sorted(self.values.items())
            if k not in NON_OUTPUT_KEYS and any(k == p or k.startswith(p + ".") for p in prefixes)
        }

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
                p = _find_extends(ext, p, extra)
        elif p.resolve() != (BUILTIN / "base.toml").resolve():
            p = (BUILTIN / "base.toml").resolve()
        else:
            p = None
    _agent_guard(chain)
    flat: dict[str, Any] = {}
    source: dict[str, str] = {}
    brand_file: Path | None = None
    for f in reversed(chain):
        data = _read(f)
        if "brand" in data:
            if not isinstance(data["brand"], str):
                raise ProfileError(
                    f"{f.name} has a [brand] table, so it is a brand file, not a profile: point a profile at it with "
                    f'brand = "{f.name}" and validate that profile (rushes profile validate <profile>)'
                )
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
        _agent_guard([hp])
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
    _from_platform(prof, extra)
    return prof


def _find_extends(ext: str, profile: Path, extra: list[str] | None) -> Path:
    """The profile ``profile`` extends. With a narrowed search path (agent sessions), a path-like ``extends`` resolves
    against the extending profile's own folder and must stay inside a folder on that path; never against the cwd."""
    path_like = Path(ext).suffix == ".toml" or "/" in ext or os.sep in ext or ext.startswith("~")
    if set(SEARCH_KINDS) <= _search_kinds() or not path_like:
        return find(ext, extra)
    rel = ext if Path(ext).suffix == ".toml" else f"{ext}.toml"
    target = (profile.parent / Path(rel).expanduser()).resolve()
    roots = [d.resolve() for d in search_path(extra)]
    if not any(target.is_relative_to(r) for r in roots):
        raise ProfileError(
            f"{profile}: extends {ext!r} leaves the profile folders ({', '.join(map(str, roots))}); "
            "in an agent session a profile may only extend a profile inside them"
        )
    if not target.exists():
        raise ProfileError(f"{profile}: extends {ext!r}: no such profile ({target})")
    return target


# Profile keys that may say "platform": the value comes from the platform that sets the loudness (the first listed one
# that gives loudness_reference_lufs), so the LUFS target and the true-peak gate always come from the same file.
PLATFORM_KEYS = {"audio.target_lufs": "loudness_reference_lufs", "qa.max_true_peak": "true_peak_dbtp"}
# when no listed platform gives the field: speech-friendly long-form defaults, with a WARNING naming the fix
PLATFORM_FALLBACK = {"audio.target_lufs": -16.0, "qa.max_true_peak": -1.0}


def _from_platform(prof: Profile, extra: list[str] | None) -> None:
    """Resolve ``"platform"`` values at load (strict or not), so stages, qa and the cache keys only ever see numbers and
    ``explain`` names the source. Both keys come from the first listed platform that gives ``loudness_reference_lufs``;
    a field that platform lacks (or no such platform at all) falls back to ``PLATFORM_FALLBACK`` with a WARNING."""
    num = lambda v: isinstance(v, int | float) and not isinstance(v, bool)  # noqa: E731
    hit = next((n for n, d in prof.platforms.items() if num(d.get("loudness_reference_lufs"))), None)
    for key, field_ in PLATFORM_KEYS.items():
        if prof.values.get(key) != "platform":
            continue
        if hit is not None and num(prof.platforms[hit].get(field_)):
            prof.values[key] = float(prof.platforms[hit][field_])
            prof.source[key] = str(find(hit, extra, sub="platforms"))
            continue
        fb = PLATFORM_FALLBACK[key]
        where = f"platform {hit}" if hit else "no listed platform (" + (", ".join(prof.platforms) or "none") + ")"
        log(
            f'WARNING: profile {prof.name}: {key} = "platform", but {where} gives {field_}; using {fb:g}. '
            f"Set {key} to a number in the profile to choose it."
        )
        prof.values[key] = fb
        prof.source[key] = f"default ({field_} not given by any listed platform)"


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
    if prof.get("shorts.min_s", 0) > prof.get("shorts.max_s", 1e9):
        errs.append("shorts.min_s is larger than shorts.max_s")
    if prof.get("cards.min_s", 0) > prof.get("cards.max_s", 1e9):
        errs.append("cards.min_s is larger than cards.max_s")
    return errs


# matte engines whose alpha is made at low resolution (soft, wide edges): the bokeh warning, and what matte.refine = "auto" refines (experimental, off by default).
# Kept here, not in engines.matte, so the profile module (in every stage key) does not pull the matte code in.
COARSE_MATTES = ("matte/mediapipe",)


def warnings(prof: Profile) -> list[str]:
    """Settings that are valid but risky: shown by ``profile validate`` and ``run``, never an error.

    Background blur over a coarse matte (``matte/mediapipe``) risks the ``bokeh_band_range`` qa gate: its soft edge is
    wide and the blur composite leaves out-of-range pixels in it (docs/how-to/background-blur.md)."""
    out = []
    engine = str(prof.get("matte.engine") or "")
    if prof.get("bokeh.enabled") and prof.get("matte.enabled") and engine in COARSE_MATTES:
        src = prof.source.get("matte.engine", "?")
        out.append(
            f"bokeh.enabled over matte.engine = {engine} (in {src}) risks the bokeh_band_range qa gate: the coarse "
            "matte's soft edge can leave out-of-range pixels in the blur's band. For a blurred master that must pass qa on any footage, "
            "use matte/birefnet, on a GPU or a remote worker (docs/how-to/background-blur.md)"
        )
    refine = str(prof.get("matte.refine") or "off")
    if prof.get("matte.enabled") and refine != "off":
        src = prof.source.get("matte.refine", "?")
        out.append(
            f"matte.refine = {refine} (in {src}) is experimental: it costs 2-3x the matte on CPU, can leave seams and holes, "
            "and the matte_refine_area / matte_refine_blocks qa gates may fail the run (docs/stages/matte.md)"
        )
    return out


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
        for key, (typ, _desc, extra) in keys.items():
            # Most object-valued keys are intentional leaf dictionaries (graphics.lower_third,
            # broll.inserts, ...). A schema object with fixed properties and no dictionary-key
            # marker is instead a nested profile namespace, such as rushes.main.video_delay_ms.
            properties = extra.get("properties") if typ == "object" else None
            dotted = f"{sec}.{key}"
            if properties and dotted not in _DICT_KEYS:
                ks |= {f"{dotted}.{child}" for child in properties}
            else:
                ks.add(dotted)
    ks |= {f"brand_values.{k}" for k in BRAND}
    return ks


def with_take_values(prof: Profile, values: dict[str, Any], where: str) -> Profile:
    """``prof`` with per-take values (edits.json ``profile``: ``{"<dotted key>": value}``) layered last, after
    ``--set``. Each key must be a known profile key, and a value must not add a validation error the profile did not
    already have. Returns a new Profile (``prof`` is unchanged). A bad key or value is a usage error naming ``where``."""
    from .contract import RushesError  # noqa: PLC0415
    from .setkeys import is_safe_set_key  # noqa: PLC0415

    if not values:
        return prof
    known = known_keys()
    for k in values:
        if k not in known:
            hint = difflib.get_close_matches(k, sorted(known), n=1)
            raise RushesError(
                "usage",
                f"{where}: profile: unknown key '{k}'",
                fix=f"in {where} profile: " + (f"did you mean '{hint[0]}'?" if hint else "see docs/profile-reference.md"),
                file=where,
            )
        if not is_safe_set_key(k):
            raise RushesError(
                "usage",
                f"{where}: profile: '{k}' cannot be set per take",
                fix=f"remove '{k}' from {where} profile; set it in the profile or with --set (a take may set only "
                "creative and quality keys: rushes.setkeys.SAFE_SET_KEYS)",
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
