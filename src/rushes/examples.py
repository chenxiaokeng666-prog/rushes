"""Offline example discovery and explicit, hash-pinned downloads into the user cache."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .contract import RushesError
from .util import user_cache_dir

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"
CHUNK = 1 << 20
TIMEOUT_S = 60
Progress = Callable[[str, int, int], None]
_SLUG = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_CREDENTIAL_KEYS = {
    "access_token",
    "api_key",
    "auth",
    "authorization",
    "awsaccesskeyid",
    "credential",
    "googleaccessid",
    "key",
    "policy",
    "sig",
    "signature",
    "token",
    "x-amz-credential",
    "x-amz-security-token",
    "x-amz-signature",
    "x-goog-credential",
    "x-goog-signature",
}


@dataclass(frozen=True)
class File:
    name: str
    url: str
    mirror: str | None
    size: int
    sha256: str


@dataclass(frozen=True)
class Manifest:
    slug: str
    files: tuple[File, ...]
    licence: str
    attribution: str


def cache_dir(slug: str | None = None) -> Path:
    root = user_cache_dir() / "examples"
    return root / slug if slug else root


def _public_url(url: str, field: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.username is not None or parsed.password is not None:
        raise RushesError("bad_input", f"{field} must not contain credentials", fix="use a public download URL")
    keys = {key.lower() for key, _value in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)}
    compact = {re.sub(r"[^a-z0-9]", "", key) for key in keys}
    credential_suffixes = ("accesstoken", "apikey", "credential", "securitytoken", "signature")
    if keys & _CREDENTIAL_KEYS or any(key.endswith(credential_suffixes) for key in compact):
        raise RushesError("bad_input", f"{field} must not contain credentials", fix="use a public download URL")
    loopback = parsed.hostname in {"127.0.0.1", "localhost", "::1"}
    if parsed.scheme != "https" and not (parsed.scheme == "http" and loopback):
        raise RushesError("bad_input", f"{field} must use https", fix="use an https public URL")
    if not parsed.hostname:
        raise RushesError("bad_input", f"{field} is not an absolute URL", fix="use an https public URL")
    return url


def _file(raw: object, where: str) -> File:
    if not isinstance(raw, dict):
        raise RushesError("bad_input", f"{where} must be a TOML table", fix="see docs/templates/SOURCE.md")
    name = raw.get("name")
    if not isinstance(name, str) or not name or Path(name).name != name or name in {".", ".."}:
        raise RushesError("bad_input", f"{where}.name must be one plain file name", fix="remove folders and '..'")
    size = raw.get("size")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise RushesError("bad_input", f"{where}.size must be a positive byte count", fix="pin the source file size")
    sha = raw.get("sha256")
    if not isinstance(sha, str) or not _SHA256.fullmatch(sha) or sha != sha.lower():
        raise RushesError("bad_input", f"{where}.sha256 must be 64 lowercase hex characters", fix="pin the sha256")
    url = raw.get("url")
    if not isinstance(url, str):
        raise RushesError("bad_input", f"{where}.url is required", fix="add the official public download URL")
    mirror = raw.get("mirror")
    if mirror is not None and not isinstance(mirror, str):
        raise RushesError("bad_input", f"{where}.mirror must be a URL", fix="remove it or add a public URL")
    return File(name, _public_url(url, f"{where}.url"), _public_url(mirror, f"{where}.mirror") if mirror else None, size, sha)


def load_manifest(slug: str) -> Manifest:
    """Load and validate ``examples/<slug>/media.toml`` without touching the network or user cache."""
    if not _SLUG.fullmatch(slug):
        raise RushesError("usage", f"invalid example slug {slug!r}", fix="use a lowercase name from `rushes examples list`")
    path = EXAMPLES_DIR / slug / "media.toml"
    try:
        raw = tomllib.loads(path.read_text())
    except FileNotFoundError:
        raise RushesError("usage", f"unknown example {slug!r}", fix="rushes examples list") from None
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise RushesError("bad_input", f"{path}: invalid media manifest ({exc})", fix="fix media.toml") from None
    licence, attribution = raw.get("licence"), raw.get("attribution")
    if not isinstance(licence, str) or not licence.strip():
        raise RushesError("bad_input", f"{path}: licence is required", fix="record the source's SPDX licence")
    if not isinstance(attribution, str):
        raise RushesError("bad_input", f"{path}: attribution is required", fix="copy the SOURCE.md attribution line")
    files = tuple(_file(item, f"files[{i}]") for i, item in enumerate(raw.get("files") or []))
    if not files:
        raise RushesError("bad_input", f"{path}: at least one [[files]] entry is required", fix="pin each source file")
    names = [file.name for file in files]
    if len(names) != len(set(names)):
        raise RushesError("bad_input", f"{path}: file names must be unique", fix="give each source file a unique name")
    return Manifest(slug, files, licence.strip(), attribution.strip())


def _intact(path: Path, file: File) -> bool:
    if not path.is_file() or path.stat().st_size != file.size:
        return False
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest() == file.sha256


def listing() -> list[dict]:
    """Known examples and their licences. This is strictly offline and writes nothing."""
    rows = []
    if not EXAMPLES_DIR.is_dir():
        return rows
    for path in sorted(EXAMPLES_DIR.glob("*/media.toml")):
        manifest = load_manifest(path.parent.name)
        folder = cache_dir(manifest.slug)
        rows.append(
            {
                "slug": manifest.slug,
                "licence": manifest.licence,
                "attribution": manifest.attribution,
                "files": len(manifest.files),
                "fetched": all(_intact(folder / file.name, file) for file in manifest.files),
            }
        )
    return rows


def _repository_roots() -> list[Path]:
    roots: list[Path] = []
    for start in (Path(__file__).resolve(), Path.cwd().resolve()):
        for parent in (start, *start.parents):
            if (parent / ".git").exists():
                roots.append(parent)
                break
    return list(dict.fromkeys(roots))


def _safe_destination(path: Path) -> Path:
    resolved = path.resolve()
    roots = _repository_roots()
    roots += [
        parent for parent in (resolved, *resolved.parents) if (parent / ".git").is_file() or (parent / ".git" / "HEAD").is_file()
    ]
    for root in dict.fromkeys(roots):
        if resolved == root or resolved.is_relative_to(root):
            raise RushesError(
                "usage",
                f"refusing to store example media inside the repository: {resolved}",
                fix="unset RUSHES_CACHE or point it outside the work tree",
            )
    return resolved


class _PublicRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, ANN201
        _public_url(newurl, "redirect URL")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download(url: str, file: File, dest: Path, progress: Progress | None) -> None:
    fd, name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".part", dir=dest.parent)
    part = Path(name)
    request = urllib.request.Request(url, headers={"user-agent": "rushes-examples"})
    try:
        with (
            os.fdopen(fd, "wb") as out,
            urllib.request.build_opener(_PublicRedirects).open(request, timeout=TIMEOUT_S) as response,
        ):
            digest, count = hashlib.sha256(), 0
            while chunk := response.read(CHUNK):
                count += len(chunk)
                digest.update(chunk)
                out.write(chunk)
                if progress is not None:
                    progress(file.name, count, file.size)
                if count > file.size:
                    break
        if count != file.size:
            raise RushesError(
                "bad_input",
                f"{file.name} downloaded as {count} bytes; media.toml pins {file.size} bytes; nothing stored",
                fix="check the source and update the reviewed size and sha256 together",
            )
        got = digest.hexdigest()
        if got != file.sha256:
            raise RushesError(
                "bad_input",
                f"{file.name} sha256 {got} does not match media.toml {file.sha256}; nothing stored",
                fix="check the source; never update a hash without reviewing the file and its licence",
            )
        os.replace(part, dest)
    except RushesError:
        raise
    except urllib.error.HTTPError as exc:
        raise RushesError("stage_failed", f"{file.name}: download failed (HTTP {exc.code})", fix="retry later") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", None) or getattr(exc, "strerror", None) or type(exc).__name__
        raise RushesError("stage_failed", f"{file.name}: download failed ({reason})", fix="check the network and retry") from None
    finally:
        part.unlink(missing_ok=True)


def fetch(slug: str, progress: Progress | None = None) -> Path:
    """Explicitly download an example to the user cache, with mirror fallback and atomic verified files."""
    manifest = load_manifest(slug)
    folder = _safe_destination(cache_dir(slug))
    folder.mkdir(parents=True, exist_ok=True)
    for file in manifest.files:
        dest = folder / file.name
        if _intact(dest, file):
            continue
        dest.unlink(missing_ok=True)
        errors: list[RushesError] = []
        for url in (file.url, file.mirror):
            if not url:
                continue
            try:
                _download(url, file, dest, progress)
                break
            except RushesError as exc:
                errors.append(exc)
        if not _intact(dest, file):
            dest.unlink(missing_ok=True)
            raise errors[-1] if errors else RushesError("stage_failed", f"{file.name}: no download URL")
    paths = [folder / file.name for file in manifest.files]
    return paths[0] if len(paths) == 1 else folder


def known_slugs() -> list[str]:
    if not EXAMPLES_DIR.is_dir():
        return []
    return [path.parent.name for path in sorted(EXAMPLES_DIR.glob("*/media.toml"))]
