"""Deterministic, offline source-card capture and placement on the edited timeline."""

from __future__ import annotations

import importlib
import os
import re
import shutil
import signal
import threading
from dataclasses import dataclass, field
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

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
LOCAL_PAGE_EXTENSIONS = frozenset(
    {".html", ".htm", ".css", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".woff", ".woff2", ".ttf"}
)
_DISABLED_BROWSER_FEATURES = (
    "NetworkPrediction",
    "NoStatePrefetch",
    "OptimizationHints",
    "PreconnectOnRedirect",
    "PreconnectToSearch",
    "Prerender2",
    "SpeculationRules",
    "SpeculationRulesFetchFromHeader",
    "SpeculationRulesPrefetchProxy",
    "SpeculationRulesPrefetchWithSubresources",
)
_CSS_COMMENTS_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_CSS_URL_RE = re.compile(r"url\(\s*(?:\"([^\"]*)\"|'([^']*)'|([^)'\"]*?))\s*\)", re.IGNORECASE)
_CSS_IMPORT_RE = re.compile(r"@import\s+(?:url\(\s*)?(?:\"([^\"]*)\"|'([^']*)'|([^\s;)'\"]+))", re.IGNORECASE)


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


def _file_url_path(url: str) -> Path | None:
    """Decode a local Chromium request URL without importing a URL/network module."""
    if not url.startswith("file:///"):
        return None
    raw = url[7:].split("?", 1)[0].split("#", 1)[0]
    try:
        decoded = re.sub(
            rb"%([0-9a-fA-F]{2})",
            lambda match: bytes([int(match.group(1), 16)]),
            raw.encode("ascii"),
        ).decode("utf-8")
    except (UnicodeDecodeError, UnicodeEncodeError, ValueError):
        return None
    return Path("/" + decoded.lstrip("/"))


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


def _local_route(html: Path, notice=None):  # noqa: ANN001
    """Build a route handler allowing exactly the bounded files referenced by one HTML card."""
    allowed = set(local_page_files(html, notice))

    def guard(route, request) -> None:  # noqa: ANN001
        requested = _file_url_path(str(request.url))
        try:
            resolved = requested.resolve(strict=True) if requested is not None else None
        except (OSError, RuntimeError):
            resolved = None
        if resolved in allowed:
            route.continue_()
        else:
            route.abort("blockedbyclient")

    return guard


def _close_quietly(owner) -> None:  # noqa: ANN001
    close = getattr(owner, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # noqa: BLE001 - preserve the capture error that caused cleanup
            pass


def _driver_process(*owners):  # noqa: ANN001, ANN202
    for owner in owners:
        if owner is None:
            continue
        implementation = getattr(owner, "_impl_obj", owner)
        connection = getattr(implementation, "_connection", None) or getattr(owner, "_connection", None)
        transport = getattr(connection, "_transport", None)
        process = getattr(transport, "_proc", None)
        if process is not None:
            return process
    return None


def _descendant_pids(pid: int) -> list[int]:
    found: list[int] = []
    pending = [pid]
    while pending:
        parent = pending.pop()
        try:
            children = [int(value) for value in Path(f"/proc/{parent}/task/{parent}/children").read_text().split()]
        except (OSError, ValueError):
            children = []
        found.extend(children)
        pending.extend(children)
    return found


def _kill_playwright(*owners) -> None:  # noqa: ANN002
    """Kill the Playwright driver and its Chromium process tree after the card deadline."""
    process = _driver_process(*owners)
    if process is None:
        return
    pid = int(process.pid)
    if os.name == "posix":
        try:
            os.kill(pid, signal.SIGSTOP)
        except OSError:
            pass
        for child in reversed(_descendant_pids(pid)):
            try:
                os.kill(child, signal.SIGKILL)
            except OSError:
                pass
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    else:  # pragma: no cover - Playwright's process handle is the portable fallback
        try:
            process.kill()
        except OSError:
            pass


def _stop_quietly(*owners) -> None:  # noqa: ANN002
    for owner in owners:
        stop = getattr(owner, "stop", None)
        if callable(stop):
            try:
                stop()
            except Exception:  # noqa: BLE001 - a killed driver makes stop fail normally
                pass
            return


def capture_html(html: Path, phrase: str, image: Path, *, timeout_ms: int = 15_000) -> dict:
    """Render one bounded local HTML page in an offline browser with one wall-clock deadline."""
    allowed = local_page_files(html)
    if not allowed:
        raise FileNotFoundError("local HTML file does not exist or is not allowed")
    source = allowed[0]
    phrase = safe_phrase(phrase)
    sync_playwright = importlib.import_module("playwright.sync_api").sync_playwright
    image.parent.mkdir(parents=True, exist_ok=True)
    tmp = image.with_suffix(".part.png")
    manager = sync_playwright()
    pw = browser = context = None
    finished = threading.Event()
    expired = threading.Event()

    def expire() -> None:
        if not finished.wait(timeout_ms / 1000):
            expired.set()
            _kill_playwright(manager, pw, browser)

    watchdog = threading.Thread(target=expire, name="rushes-card-browser-deadline", daemon=True)
    watchdog.start()
    failure: Exception | None = None
    try:
        pw = manager.start()
        browser = pw.chromium.launch(
            headless=True,
            timeout=timeout_ms,
            args=[
                "--disable-background-networking",
                "--disable-preconnect",
                "--disable-webrtc",
                "--dns-prefetch-disable",
                f"--disable-features={','.join(_DISABLED_BROWSER_FEATURES)}",
                "--enforce-webrtc-ip-permission-check",
                "--host-resolver-rules=MAP * ~NOTFOUND",
                "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
                "--webrtc-ip-handling-policy=disable_non_proxied_udp",
            ],
        )
        context = browser.new_context(
            viewport={"width": 1920, "height": 1080},
            device_scale_factor=2,
            color_scheme="dark",
            locale="en-US",
            java_script_enabled=False,
            storage_state=None,
            service_workers="block",
        )
        context.clear_cookies()
        clear_permissions = getattr(context, "clear_permissions", None)
        if callable(clear_permissions):
            clear_permissions()
        page = context.new_page()
        page.set_default_timeout(timeout_ms)
        page.route("**/*", _local_route(source))
        page.route_web_socket("**/*", lambda websocket: websocket.close())
        page.goto(source.as_uri(), wait_until="domcontentloaded", timeout=timeout_ms)
        page.screenshot(path=str(tmp), full_page=True, animations="disabled", timeout=timeout_ms)
        boxes = page.evaluate(_BOXES_JS, {"phrase": phrase, "scale": 2})
        metadata = page.evaluate(
            """() => {
              const content = sels => { for (const s of sels) { const e = document.querySelector(s); if (e && e.content) return e.content; } return ''; };
              return {
                title: content(['meta[property="og:title"]', 'meta[name="title"]']) || document.title || '',
                publisher: content(['meta[property="og:site_name"]', 'meta[name="publisher"]', 'meta[name="application-name"]']),
                date: content(['meta[property="article:published_time"]', 'meta[name="date"]', 'meta[name="publication_date"]'])
              };
            }"""
        )
    except Exception as error:  # noqa: BLE001 - translate an expired browser session after cleanup
        failure = error
    finally:
        _close_quietly(context)
        _close_quietly(browser)
        _stop_quietly(pw, manager)
        finished.set()
        watchdog.join(timeout=0.1)
    if expired.is_set():
        tmp.unlink(missing_ok=True)
        raise TimeoutError(f"local HTML card exceeded its {timeout_ms} ms deadline")
    if failure is not None:
        tmp.unlink(missing_ok=True)
        raise failure
    tmp.replace(image)
    with Image.open(image) as opened:
        width, height = opened.size
    return {
        "image": str(image),
        "width": width,
        "height": height,
        "phrase": phrase,
        "boxes": boxes,
        "metadata": safe_card_data(metadata),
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
