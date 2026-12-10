"""Deterministic, offline source-card capture and placement on the edited timeline."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import date
from html.parser import HTMLParser
from pathlib import Path, PurePath
from typing import Iterable
from urllib.parse import unquote, urlsplit
from urllib.request import url2pathname

from PIL import Image

from .broll import kept_words, norm, phrase_tokens
from .decision_id import decision_key, ms
from .timeline import Piece, to_output

CARD_BOX = (0.06, 0.22, 0.88, 0.70)
VETO_TOL = 0.0015
URL_RE = re.compile(r"https?://[^\s<>]+", re.IGNORECASE)
_URL_PARTS_RE = re.compile(r"^(https?)://([^/?#]+)([^?#]*)", re.IGNORECASE)
_MAX_BOX_WORDS = 12_000
_MAX_BOX_PHRASE_WORDS = 24
_MAX_BOX_TEXT_NODES = 20_000
LOCAL_PAGE_MAX_FILES = 200
LOCAL_PAGE_MAX_BYTES = 50 * 1024 * 1024
UNSUPPORTED_PLAYWRIGHT_ERROR = "unsupported Playwright version for offline isolation"
LOCAL_PAGE_EXTENSIONS = frozenset(
    {".html", ".htm", ".css", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".woff", ".woff2", ".ttf"}
)
_PLAYWRIGHT_DISABLED_BROWSER_FEATURES = (
    "AvoidUnnecessaryBeforeUnloadCheckSync",
    "DestroyProfileOnBrowserClose",
    "HttpsUpgrades",
    "HttpsFirstBalancedModeAutoEnable",
    "LensOverlay",
    "MediaRouter",
    "PaintHolding",
    "ThirdPartyStoragePartitioning",
    "AvoidCorsURLLoaderRestartOnRedirect",
    "TcpPortRandomizationWin",
    "OptimizationHints",
    "NetworkTimeServiceQuerying",
    "AimEnabled",
    "PreconnectToSearch",
    "msForceBrowserSignIn",
    "msEdgeUpdateLaunchServicesPreferredVersion",
)
_PLAYWRIGHT_DEFAULTS_MINOR = (1, 65)
_RUSHES_DISABLED_BROWSER_FEATURES = (
    "NetworkPrediction",
    "NoStatePrefetch",
    "PreconnectOnRedirect",
    "Prerender2",
    "SpeculationRules",
    "SpeculationRulesFetchFromHeader",
    "SpeculationRulesPrefetchProxy",
    "SpeculationRulesPrefetchWithSubresources",
)
_DISABLED_BROWSER_FEATURES = tuple(dict.fromkeys(_PLAYWRIGHT_DISABLED_BROWSER_FEATURES + _RUSHES_DISABLED_BROWSER_FEATURES))
_CSS_COMMENTS_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_CSS_URL_RE = re.compile(r"url\(\s*(?:\"([^\"]*)\"|'([^']*)'|([^)'\"]*?))\s*\)", re.IGNORECASE)
_CSS_IMPORT_RE = re.compile(r"@import\s+(?:url\(\s*)?(?:\"([^\"]*)\"|'([^']*)'|([^\s;)'\"]+))", re.IGNORECASE)


class BrowserUnavailableError(RuntimeError):
    """The isolated Playwright worker could not use its browser installation."""


def _url_parts(raw: object) -> tuple[str, str, str] | None:
    """Parse the small credential-free HTTP(S) subset used only as a source label."""
    text = str(raw).strip().rstrip(".,!?;:)]}\"'")
    match = _URL_PARTS_RE.fullmatch(text.split("#", 1)[0].split("?", 1)[0])
    if not match:
        return None
    scheme, authority, path = match.groups()
    if "@" in authority:
        return None
    if authority.startswith("["):
        end = authority.find("]")
        if end < 2 or authority[end + 1 :] and not re.fullmatch(r":[0-9]+", authority[end + 1 :]):
            return None
        host = authority[1:end]
        suffix = authority[end + 1 :]
        shown = f"[{host.casefold()}]{suffix}"
    else:
        if authority.count(":") > 1:
            return None
        host, sep, port = authority.partition(":")
        if not host or sep and not port.isdigit():
            return None
        try:
            host = host.rstrip(".").casefold().encode("idna").decode("ascii")
        except UnicodeError:
            return None
        shown = host + (f":{port}" if sep else "")
    return scheme.casefold(), shown, path


def clean_url(raw: object) -> str:
    """A credential-free HTTP(S) source label with its query and fragment removed."""
    parts = _url_parts(raw)
    return f"{parts[0]}://{parts[1]}{parts[2]}" if parts else ""


def safe_url(raw: object) -> str:
    """A URL label safe for artifacts and logs; it never contains credentials, a query or a fragment."""
    return clean_url(raw) or "invalid HTTP(S) URL"


def _sanitize_text_urls(raw: object) -> str:
    def replace(match: re.Match) -> str:
        return safe_url(match.group(0))

    return URL_RE.sub(replace, str(raw))


def safe_error(error: object) -> str:
    """Map local capture exceptions to a short artifact-safe vocabulary."""
    message = str(error).casefold()
    if message == UNSUPPORTED_PLAYWRIGHT_ERROR.casefold():
        return UNSUPPORTED_PLAYWRIGHT_ERROR
    if "deadline" in message or "timed out" in message:
        return "local HTML capture timed out"
    if "phrase" in message and "not found" in message:
        return "source phrase not found"
    if "outside" in message or "network" in message or "file://" in message:
        return "non-local page resource blocked"
    if "image" in message or "screenshot" in message:
        return "invalid screenshot image"
    if "html" in message:
        return "invalid local HTML file"
    if "no such file" in message or "not found" in message or "does not exist" in message:
        return "local source file not found"
    return "source card operation failed"


def safe_phrase(raw: object) -> str:
    """Text safe to persist: embedded HTTP(S) URLs never retain credentials, queries or fragments."""
    return _sanitize_text_urls(raw).strip()


def safe_card_data(value):  # noqa: ANN001, ANN201
    """Sanitize artifact strings and omit private, stage-only source paths."""
    if isinstance(value, str):
        return safe_phrase(value)
    if isinstance(value, dict):
        return {key: safe_card_data(item) for key, item in value.items() if not str(key).startswith("_")}
    if isinstance(value, list):
        return [safe_card_data(item) for item in value]
    if isinstance(value, tuple):
        return tuple(safe_card_data(item) for item in value)
    return value


def _phrase_matches(words: list[dict], phrase: str) -> list[tuple[int, int]]:
    want = phrase_tokens(phrase)
    got = [norm(w.get("w", "")) for w in words]
    n = len(want)
    return [(i, i + n - 1) for i in range(len(got) - n + 1) if n and got[i : i + n] == want]


def detect(words: list[dict], sources: list[dict] | None = None) -> list[dict]:
    """Find named source triggers and directly spoken HTTP(S) source labels in take-word order."""
    out: list[dict] = []
    for source in sources or []:
        raw_phrase = str(source.get("phrase") or source.get("trigger") or "").strip()
        phrase = safe_phrase(raw_phrase)
        url = clean_url(source.get("url", ""))
        if not raw_phrase or not phrase or not url:
            continue
        material = {key: str(source[key]) for key in ("html", "screenshot") if source.get(key)}
        for w0, w1 in _phrase_matches(words, raw_phrase):
            out.append(
                {"phrase": phrase, "url": url, "w0": w0, "w1": w1, "source": "explicit"}
                | {f"_{key}": value for key, value in material.items()}
            )
    for i, word in enumerate(words):
        text = str(word.get("w", ""))
        for hit in URL_RE.findall(text):
            if url := clean_url(hit):
                out.append({"phrase": safe_phrase(hit), "url": url, "w0": i, "w1": i, "source": "spoken-url"})
    unique: dict[tuple, dict] = {}
    for item in out:
        unique.setdefault((item["w0"], item["w1"], item["url"]), item)
    return sorted(unique.values(), key=lambda item: (item["w0"], item["w1"], item["url"]))


_BOXES_JS = (
    r"""
({phrase, scale}) => {
  const norm = s => (s.toLocaleLowerCase().match(/[\p{L}\p{N}']+/gu) || []);
  const want = norm(phrase);
  if (!want.length || want.length > __MAX_PHRASE_WORDS__) return [];
  const words = [];
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let node, nodes = 0;
  while (nodes++ < __MAX_TEXT_NODES__ && words.length < __MAX_WORDS__ && (node = walk.nextNode())) {
    const parent = node.parentElement;
    if (!parent || ['SCRIPT', 'STYLE', 'NOSCRIPT'].includes(parent.tagName)) continue;
    const text = node.nodeValue || '';
    const rx = /[\p{L}\p{N}']+/gu;
    let m;
    while (words.length < __MAX_WORDS__ && (m = rx.exec(text)))
      words.push({node, start: m.index, end: m.index + m[0].length, tok: m[0].toLocaleLowerCase()});
  }
  if (words.length < want.length) return [];
  const dist = (a, b) => {
    const d = Array.from({length: a.length + 1}, (_, i) => [i, ...Array(b.length).fill(0)]);
    for (let j = 0; j <= b.length; j++) d[0][j] = j;
    for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++)
      d[i][j] = Math.min(d[i-1][j] + 1, d[i][j-1] + 1, d[i-1][j-1] + (a[i-1] === b[j-1] ? 0 : 1));
    return d[a.length][b.length];
  };
  let best = null;
  for (let i = 0; i <= words.length - want.length; i++) {
    const have = words.slice(i, i + want.length).map(x => x.tok);
    const score = 1 - dist(want, have) / Math.max(want.length, have.length, 1);
    if (!best || score > best.score) best = {i, score};
  }
  if (!best || best.score < 0.6) return [];
  return words.slice(best.i, best.i + want.length).map(w => {
    const range = document.createRange();
    range.setStart(w.node, w.start); range.setEnd(w.node, w.end);
    const rect = range.getBoundingClientRect();
    return {x: rect.x * scale, y: (rect.y + scrollY) * scale, w: rect.width * scale, h: rect.height * scale};
  }).filter(r => r.w > 0 && r.h > 0);
}
""".replace("__MAX_WORDS__", str(_MAX_BOX_WORDS))
    .replace("__MAX_PHRASE_WORDS__", str(_MAX_BOX_PHRASE_WORDS))
    .replace("__MAX_TEXT_NODES__", str(_MAX_BOX_TEXT_NODES))
)


def _file_url_path(url: str, *, decoder=url2pathname, path_type=Path) -> PurePath | None:  # noqa: ANN001
    """Decode a hostless local Chromium request URL using the selected OS path semantics."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    if parts.scheme.casefold() != "file" or parts.netloc or not parts.path.startswith("/") or parts.path.startswith("//"):
        return None
    try:
        if re.search(r"%(?![0-9a-fA-F]{2})", parts.path):
            return None
        unquote(parts.path, errors="strict")
        decoded = decoder(parts.path)
    except (OSError, UnicodeError, ValueError):
        return None
    if decoded.startswith(("//", "\\\\")):
        return None
    return path_type(decoded)


class _LocalAssetParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.assets: list[str] = []
        self.stylesheets: list[str] = []
        self.css: list[str] = []
        self._in_style = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {name.casefold(): value or "" for name, value in attrs}
        tag = tag.casefold()
        if tag == "img":
            if values.get("src"):
                self.assets.append(values["src"])
        elif tag == "link" and "stylesheet" in values.get("rel", "").casefold().split() and values.get("href"):
            self.stylesheets.append(values["href"])
        if values.get("srcset"):
            self.assets.extend(_srcset_urls(values["srcset"]))
        if values.get("style"):
            self.css.append(values["style"])
        if tag == "style":
            self._in_style = True

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() == "style":
            self._in_style = False

    def handle_data(self, data: str) -> None:
        if self._in_style:
            self.css.append(data)


_BLOCKED_LINK_RELS = frozenset({"dns-prefetch", "modulepreload", "preconnect", "prefetch", "prerender"})


class _OfflineHTMLParser(HTMLParser):
    """Preserve page HTML while removing browser-initiated resource hints."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.output: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.casefold() == "link":
            rel = next((value or "" for name, value in attrs if name.casefold() == "rel"), "")
            if _BLOCKED_LINK_RELS.intersection(rel.casefold().split()):
                return
        self.output.append(self.get_starttag_text())

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        self.output.append(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        self.output.append(data)

    def handle_entityref(self, name: str) -> None:
        self.output.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self.output.append(f"&#{name};")

    def handle_comment(self, data: str) -> None:
        self.output.append(f"<!--{data}-->")

    def handle_decl(self, decl: str) -> None:
        self.output.append(f"<!{decl}>")

    def handle_pi(self, data: str) -> None:
        self.output.append(f"<?{data}>")


def _sanitize_local_html(html: Path) -> str:
    parser = _OfflineHTMLParser()
    parser.feed(html.read_text(encoding="utf-8", errors="replace"))
    parser.close()
    return "".join(parser.output)


def _srcset_urls(value: str) -> list[str]:
    return [part.strip().split(maxsplit=1)[0] for part in value.split(",") if part.strip()]


def _css_urls(value: str) -> list[str]:
    css = _CSS_COMMENTS_RE.sub("", value)
    matches = [next(item for item in match.groups() if item is not None).strip() for match in _CSS_URL_RE.finditer(css)]
    matches += [next(item for item in match.groups() if item is not None).strip() for match in _CSS_IMPORT_RE.finditer(css)]
    return [item for item in matches if item]


def _reference_path(base: Path, value: str) -> Path | None:
    try:
        parts = urlsplit(value.strip())
        if parts.scheme or parts.netloc:
            return None
        decoded = unquote(parts.path)
        if not decoded or "\x00" in decoded:
            return None
        path = Path(decoded)
        return path if path.is_absolute() else base / path
    except (UnicodeError, ValueError):
        return None


def local_page_files(html: Path, notice=None) -> list[Path]:  # noqa: ANN001
    """Return the bounded local files an HTML card may read, without walking its directory."""
    declared = Path(html).expanduser().absolute()
    ignored: dict[str, int] = {}
    files: list[Path] = []
    seen: set[Path] = set()
    candidates: set[str] = set()
    total = 0

    def ignore(reason: str) -> None:
        ignored[reason] = ignored.get(reason, 0) + 1

    try:
        root = declared.parent.resolve(strict=True)
    except (OSError, RuntimeError):
        ignore("missing HTML directory")
        root = declared.parent

    def accept(candidate: Path | None) -> Path | None:
        nonlocal total
        if candidate is None:
            ignore("non-local reference")
            return None
        key = os.path.abspath(os.fspath(candidate))
        if key not in candidates and len(candidates) >= LOCAL_PAGE_MAX_FILES:
            ignore("file-count cap")
            return None
        candidates.add(key)
        try:
            resolved = candidate.resolve(strict=True)
            relative = resolved.relative_to(root)
            stat = resolved.stat()
        except (OSError, RuntimeError, ValueError):
            ignore("missing or outside the HTML directory")
            return None
        if any(part.startswith(".") for part in relative.parts):
            ignore("dotfile")
            return None
        if resolved.suffix.casefold() not in LOCAL_PAGE_EXTENSIONS:
            ignore("disallowed extension")
            return None
        if not resolved.is_file():
            ignore("not a regular file")
            return None
        if resolved in seen:
            return resolved
        if stat.st_size > LOCAL_PAGE_MAX_BYTES - total:
            ignore("size cap")
            return None
        seen.add(resolved)
        files.append(resolved)
        total += stat.st_size
        return resolved

    source = accept(declared)
    if source is not None and source.suffix.casefold() not in {".html", ".htm"}:
        files.remove(source)
        seen.remove(source)
        total -= source.stat().st_size
        ignore("HTML source extension")
        source = None
    if source is not None:
        parser = _LocalAssetParser()
        try:
            parser.feed(source.read_text(encoding="utf-8", errors="replace"))
        except (OSError, UnicodeError):
            ignore("unreadable HTML")
        else:
            for value in parser.assets:
                accept(_reference_path(source.parent, value))
            stylesheets = []
            for value in parser.stylesheets:
                stylesheet = accept(_reference_path(source.parent, value))
                if stylesheet is not None and stylesheet.suffix.casefold() == ".css":
                    stylesheets.append(stylesheet)
                elif stylesheet is not None:
                    ignore("stylesheet is not CSS")
            for css in parser.css:
                for value in _css_urls(css):
                    accept(_reference_path(source.parent, value))
            for stylesheet in stylesheets:
                try:
                    css = stylesheet.read_text(encoding="utf-8", errors="replace")
                except (OSError, UnicodeError):
                    ignore("unreadable CSS")
                    continue
                for value in _css_urls(css):
                    accept(_reference_path(stylesheet.parent, value))
    if notice is not None:
        for reason, count in sorted(ignored.items()):
            notice(f"ignored {count} local HTML asset reference(s): {reason}")
    return files


def _local_route(html: Path, notice=None, *, html_body: str | None = None):  # noqa: ANN001
    """Build a route handler allowing exactly the bounded files referenced by one HTML card."""
    allowed = set(local_page_files(html, notice))

    def guard(route, request) -> None:  # noqa: ANN001
        requested = _file_url_path(str(request.url))
        try:
            resolved = requested.resolve(strict=True) if requested is not None else None
        except (OSError, RuntimeError):
            resolved = None
        if resolved == html.resolve() and html_body is not None:
            route.fulfill(status=200, content_type="text/html", body=html_body)
        elif resolved in allowed:
            route.continue_()
        else:
            route.abort("blockedbyclient")

    return guard


def browser_executable_info(executable: Path) -> dict:
    info = {
        "chromium_path": hashlib.sha256(str(executable).encode()).hexdigest()[:16],
        "chromium_exists": executable.is_file(),
    }
    if executable.is_file():
        stat = executable.stat()
        info["chromium_file"] = [stat.st_size, stat.st_mtime_ns]
    return info


def _process_children_from_proc(pid: int) -> set[int] | None:
    task_root = Path(f"/proc/{pid}/task")
    if not task_root.is_dir():
        return None
    children: set[int] = set()
    try:
        paths = tuple(task_root.glob("*/children"))
    except OSError:
        return children
    for path in paths:
        try:
            children.update(int(value) for value in path.read_text().split())
        except (OSError, ValueError):
            continue
    return children


def _process_parent_map() -> dict[int, set[int]]:
    if os.name == "nt":  # pragma: no cover - exercised on Windows
        return _windows_process_parent_map()
    try:
        result = subprocess.run(  # noqa: S603 - fixed system process-inspection command
            ["ps", "-axo", "pid=,ppid="],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    children: dict[int, set[int]] = {}
    for line in result.stdout.splitlines():
        try:
            pid, parent = (int(value) for value in line.split())
        except ValueError:
            continue
        children.setdefault(parent, set()).add(pid)
    return children


def _windows_process_parent_map() -> dict[int, set[int]]:
    import ctypes  # noqa: PLC0415
    from ctypes import wintypes  # noqa: PLC0415

    class ProcessEntry(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)]
    kernel32.Process32FirstW.restype = wintypes.BOOL
    kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)]
    kernel32.Process32NextW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    snapshot = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)
    if snapshot == ctypes.c_void_p(-1).value:
        return {}
    entry = ProcessEntry()
    entry.dwSize = ctypes.sizeof(entry)
    children: dict[int, set[int]] = {}
    try:
        found = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while found:
            children.setdefault(int(entry.th32ParentProcessID), set()).add(int(entry.th32ProcessID))
            found = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(snapshot)
    return children


def _descendant_pids(roots: Iterable[int]) -> set[int]:
    pending = {int(pid) for pid in roots}
    descendants: set[int] = set()
    parent_map: dict[int, set[int]] | None = None
    while pending:
        parent = pending.pop()
        children = _process_children_from_proc(parent)
        if children is None:
            if parent_map is None:
                parent_map = _process_parent_map()
            children = parent_map.get(parent, set())
        new = children - descendants
        descendants.update(new)
        pending.update(new)
    return descendants


def _process_groups(pids: Iterable[int]) -> set[int]:
    groups: set[int] = set()
    for pid in pids:
        try:
            groups.add(os.getpgid(pid))
        except OSError:
            continue
    return groups


def _kill_browser_tree(process: subprocess.Popen, tracked: set[int] | None = None) -> None:
    tracked = set() if tracked is None else tracked
    if os.name == "nt":  # pragma: no cover - CI exercises POSIX process groups
        for pid in {process.pid, *tracked}:
            try:
                subprocess.run(  # noqa: S603 - fixed Windows process-tree termination command
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError:
                pass
        try:
            process.kill()
        except OSError:
            pass
        process.communicate()
        return

    if sys.platform.startswith("linux"):
        if process.poll() is None:
            try:
                process.terminate()
                process.communicate(timeout=1)
                return
            except (OSError, subprocess.TimeoutExpired):
                pass
        else:
            process.communicate()
            return

    descendants = tracked | _descendant_pids({process.pid})
    descendant_groups = _process_groups(descendants)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except OSError:
        pass

    # Chromium can fork or create another process group while the worker group is
    # being killed. Walk every branch captured before the kill once more.
    descendants.update(_descendant_pids({process.pid, *descendants}))
    descendant_groups.update(_process_groups(descendants))
    try:
        own_group = os.getpgrp()
    except OSError:
        own_group = -1
    for group in descendant_groups - {own_group, process.pid}:
        try:
            os.killpg(group, signal.SIGKILL)
        except OSError:
            pass
    for pid in descendants:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    process.communicate()


def _run_browser(request: dict, timeout_ms: int) -> dict:
    deadline = time.monotonic() + timeout_ms / 1000
    with tempfile.TemporaryDirectory(prefix="rushes-card-browser-") as folder:
        root = Path(folder)
        request_path = root / "request.json"
        result_path = root / "result.json"
        request_path.write_text(json.dumps(request))
        process = subprocess.Popen(  # noqa: S603 - fixed interpreter and package-owned module
            [sys.executable, "-m", "rushes.cards_browser", str(request_path), str(result_path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=os.name == "posix",
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,  # type: ignore[attr-defined]
        )
        tracked: set[int] = set()
        try:
            while process.poll() is None:
                if not sys.platform.startswith("linux"):
                    tracked.update(_descendant_pids({process.pid}))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"local HTML card exceeded its {timeout_ms} ms deadline")
                time.sleep(min(0.02, remaining))
        finally:
            _kill_browser_tree(process, tracked)
        if process.returncode or not result_path.is_file():
            raise RuntimeError("local HTML browser worker failed")
        result = json.loads(result_path.read_text())
        if not result.get("ok"):
            if result.get("error") == UNSUPPORTED_PLAYWRIGHT_ERROR:
                raise BrowserUnavailableError(UNSUPPORTED_PLAYWRIGHT_ERROR)
            detail = result.get("error_type") or "browser error"
            if result.get("playwright_error"):
                raise BrowserUnavailableError(f"local HTML browser worker failed ({detail})")
            raise RuntimeError(f"local HTML browser worker failed ({detail})")
        return result["value"]


def browser_info(*, timeout_ms: int = 15_000) -> dict:
    """Inspect Playwright and Chromium in a disposable process with a wall-clock deadline."""
    try:
        installed = importlib.metadata.version("playwright")
    except importlib.metadata.PackageNotFoundError:
        installed = "missing"
    try:
        return _run_browser({"operation": "info"}, timeout_ms)
    except TimeoutError:
        return {"playwright": installed, "chromium_exists": False, "chromium_error": "browser inspection timed out"}


def capture_html(html: Path, phrase: str, image: Path, *, timeout_ms: int = 15_000) -> dict:
    """Render bounded local HTML in an isolated browser process with a wall-clock deadline."""
    allowed = local_page_files(html)
    if not allowed:
        raise FileNotFoundError("local HTML file does not exist or is not allowed")
    source = allowed[0]
    phrase = safe_phrase(phrase)
    image.parent.mkdir(parents=True, exist_ok=True)
    tmp = image.with_suffix(".part.png")
    try:
        result = _run_browser(
            {
                "operation": "capture",
                "html": str(source),
                "image": str(tmp),
                "phrase": phrase,
                "timeout_ms": timeout_ms,
            },
            timeout_ms,
        )
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(image)
    with Image.open(image) as opened:
        width, height = opened.size
    return {
        "image": str(image),
        "width": width,
        "height": height,
        "phrase": phrase,
        "boxes": result["boxes"],
        "metadata": result["metadata"],
        "network_warning": result.get("network_warning"),
        "kind": "html",
    }


def capture_screenshot(source: Path, image: Path, marker_words: int) -> dict:
    """Copy and validate a user-provided screenshot, adding deterministic sweep boxes along its lower edge."""
    source = Path(source).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"screenshot image does not exist: {source.name}")
    image.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as opened:
        opened.verify()
    shutil.copyfile(source, image)
    with Image.open(image) as opened:
        width, height = opened.size
    count = max(1, int(marker_words))
    gap = max(2, round(width * 0.006))
    available = round(width * 0.72)
    word_width = max(4, (available - gap * (count - 1)) // count)
    x0, y, h = round(width * 0.06), round(height * 0.88), max(4, round(height * 0.025))
    boxes = [{"x": x0 + i * (word_width + gap), "y": y, "w": word_width, "h": h} for i in range(count)]
    return {
        "image": str(image),
        "width": width,
        "height": height,
        "boxes": boxes,
        "metadata": {},
        "kind": "screenshot",
    }


def source_caption(url: str, metadata: dict | None, fallback_date: str) -> str:
    """``PUBLISHER - DOMAIN/PATH - DATE`` for the card's lower-left trust caption."""
    parts = _url_parts(clean_url(url))
    meta = metadata or {}
    authority, path = (parts[1], parts[2]) if parts else ("SOURCE", "")
    publisher = str(meta.get("publisher") or authority or "SOURCE").strip()
    address = (authority + path.rstrip("/")).lstrip("/")
    raw_date = str(meta.get("date") or fallback_date).strip()[:10]
    try:
        shown_date = date.fromisoformat(raw_date).strftime("%d %B %Y")
    except ValueError:
        shown_date = raw_date
    return f"{publisher} - {address} - {shown_date}".upper()


@dataclass
class Plan:
    cards: list[dict] = field(default_factory=list)
    dropped: list[dict] = field(default_factory=list)
    considered: list[dict] = field(default_factory=list)


def marker_timing(words: list[dict], w0: int, w1: int, card_out0: float, pieces: list[Piece]) -> list[dict]:
    """Per-word marker sweep timing, relative to the card's output start."""
    selected = words[int(w0) : int(w1) + 1]
    out = []
    for k, word in enumerate(selected, 1):
        a, b = to_output(pieces, float(word["t0"])), to_output(pieces, float(word["t1"]))
        if a is None or b is None:
            continue
        out.append(
            {
                "word": safe_phrase(word.get("w", "")),
                "t0": round(a - card_out0, 6),
                "t1": round(b - card_out0, 6),
                "progress": k / len(selected),
            }
        )
    return out


def _record(card: dict, chosen: bool) -> dict:
    pick = {"url": card["url"], "out0": card["out0"], "out1": card["out1"]} if chosen else None
    return {
        "subject": f"source card for {card['url']} at {card['out0']:.2f} s",
        "candidates": [{"url": card["url"]}, {"url": None}],
        "criteria": [
            "named source",
            "local HTML or screenshot supplied",
            "trigger phrase",
            "sentence boundary",
            "cards.min_s / cards.max_s",
            "review vetoes",
        ],
        "scores": [1.0 if chosen else 0.0, 0.0 if chosen else 1.0],
        "chosen": pick,
        "reason": card["reason"] if chosen else "no source card: " + card["reason"],
        "rejected": [] if chosen else [{"url": card["url"]}],
        "confidence": 1.0,
        "decision_id": card["id"] if chosen else None,
    }


def plan(
    words: list[dict],
    sentences: list[dict],
    pieces: list[Piece],
    runtime: float,
    fps: float,
    sources: list[dict] | None,
    *,
    min_s: float = 3.0,
    max_s: float = 6.0,
    vetoes: list[dict] | None = None,
) -> Plan:
    """Place one card at the sentence containing each source trigger, on the output frame grid."""
    lo, hi = max(0.0, float(min_s)), max(float(min_s), float(max_s))
    kept = kept_words(words, pieces)
    by_i = {word.i: word for word in kept}
    sent_of: dict[int, dict] = {}
    for sentence in sentences or []:
        for i in range(int(sentence["w0"]), int(sentence["w1"]) + 1):
            sent_of[i] = sentence
    out = Plan()
    for source in sources or []:
        raw_phrase = str(source.get("phrase") or source.get("trigger") or "").strip()
        phrase = safe_phrase(raw_phrase)
        if raw_phrase and not clean_url(source.get("url", "")):
            out.dropped.append(
                {
                    "phrase": phrase,
                    "url": safe_url(source.get("url", "")),
                    "source": "explicit",
                    "reason": "invalid source URL label; expected a credential-free HTTP(S) URL",
                }
            )
    total = round(float(runtime) * fps)
    for hit in detect(words, sources):
        first = by_i.get(int(words[hit["w0"]].get("i", hit["w0"])))
        last = by_i.get(int(words[hit["w1"]].get("i", hit["w1"])))
        if first is None or last is None:
            continue
        sentence = sent_of.get(first.i)
        members = [by_i[i] for i in range(int(sentence["w0"]), int(sentence["w1"]) + 1) if i in by_i] if sentence else [first]
        sentence_start = members[0].out0 if members else first.out0
        sentence_end = members[-1].out1 if members else last.out1
        duration = min(hi, sentence_end - sentence_start)
        latest = max(sentence_start, sentence_end - duration)
        start = max(sentence_start, min(first.out0 - 0.35, latest))
        end = min(start + duration, sentence_end, float(runtime))
        f0, f1 = round(start * fps), min(total, round(end * fps))
        card = {
            **hit,
            "src": round(first.src, 6),
            "f0": f0,
            "f1": f1,
            "out0": round(f0 / fps, 6),
            "out1": round(f1 / fps, 6),
            "fade": 0.35,
            "box": {"x": CARD_BOX[0], "y": CARD_BOX[1], "w": CARD_BOX[2], "h": CARD_BOX[3]},
        }
        card["key"] = [card["url"], ms(first.src)]
        card["id"] = decision_key("card", card["key"])
        card["reason"] = f"trigger phrase {card['phrase']!r} names {card['url']}"
        if f1 - f0 < round(lo * fps):
            card["reason"] = f"shorter than cards.min_s ({lo:g} s) inside its sentence"
            out.dropped.append(card)
            out.considered.append(_record(card, False))
            continue
        hidden = any(
            clean_url(veto.get("url", "")) == card["url"]
            and abs(float(veto.get("t", -999)) - card["src"]) < VETO_TOL
            and veto.get("hide", True)
            for veto in vetoes or []
        )
        if hidden:
            card["reason"] = f"vetoed in review ({card['id']})"
            out.dropped.append(card)
            out.considered.append(_record(card, False))
            continue
        conflict = next(
            (
                placed
                for placed in out.cards
                if placed["f0"] < card["f1"] and card["f0"] < placed["f1"] and placed.get("box") == card.get("box")
            ),
            None,
        )
        if conflict is not None:
            card["reason"] = f"overlaps source card {conflict['id']} at the same position"
            out.dropped.append(card)
            out.considered.append(_record(card, False))
            continue
        card["marker"] = marker_timing(words, hit["w0"], hit["w1"], card["out0"], pieces)
        out.cards.append(card)
        out.considered.append(_record(card, True))
    return out
