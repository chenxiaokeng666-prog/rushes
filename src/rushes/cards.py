"""Deterministic source-card detection and placement on the edited timeline.

Browser capture and template rendering live in :mod:`rushes.stages.cards`; this module stays pure so trigger,
timing, marker and review decisions can be tested without a browser or network.
"""

from __future__ import annotations

import hashlib
import http.client
import importlib
import ipaddress
import json
import queue
import re
import socket
import threading
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, cast
from urllib.parse import urljoin, urlsplit, urlunsplit

from PIL import Image

from .broll import kept_words, norm, phrase_tokens
from .decision_id import decision_key, ms
from .timeline import Piece, to_output
from .util import user_cache_dir

CARD_BOX = (0.06, 0.22, 0.88, 0.70)
VETO_TOL = 0.0015
URL_RE = re.compile(r"https?://[^\s<>]+", re.IGNORECASE)
MAX_REDIRECTS = 5
MAX_RESPONSE_BYTES = 5 * 1024 * 1024
MAX_CARD_BYTES = 15 * 1024 * 1024
MAX_REQUEST_SECONDS = 10.0
MAX_CARD_SECONDS = 30.0
_READ_CHUNK_BYTES = 64 * 1024
_NON_PUBLIC_NAMES = ("localhost", ".localhost", ".local", ".internal", ".home", ".lan")
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


def clean_url(raw: str) -> str:
    """A credential-free HTTP(S) URL with punctuation, query and fragment removed."""
    url = str(raw).strip().rstrip(".,!?;:)]}\"'")
    try:
        p = urlsplit(url)
        host = (p.hostname or "").rstrip(".").casefold()
        port = p.port
    except ValueError:
        return ""
    if p.scheme.casefold() not in ("http", "https") or not host or p.username or p.password:
        return ""
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        return ""
    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        netloc += f":{port}"
    return urlunsplit((p.scheme.casefold(), netloc, p.path or "", "", ""))


def safe_url(raw: str) -> str:
    """A URL label safe for artifacts and logs; it never contains a query string or fragment."""
    return clean_url(raw) or "invalid HTTP(S) URL"


def safe_error(error: object) -> str:
    """Strip query strings and fragments from every HTTP(S) URL embedded in an exception message."""

    def replace(match: re.Match) -> str:
        return safe_url(match.group(0))

    return URL_RE.sub(replace, str(error))


def safe_phrase(raw: object) -> str:
    """Text safe to persist: embedded HTTP(S) URLs never retain credentials, queries or fragments."""
    return safe_error(str(raw)).strip()


def safe_card_data(value):  # noqa: ANN001, ANN201
    """Recursively sanitize source-card strings before they cross an artifact, event or review boundary."""
    if isinstance(value, str):
        return safe_phrase(value)
    if isinstance(value, dict):
        return {key: safe_card_data(item) for key, item in value.items()}
    if isinstance(value, list):
        return [safe_card_data(item) for item in value]
    if isinstance(value, tuple):
        return tuple(safe_card_data(item) for item in value)
    return value


@dataclass(frozen=True)
class _ResolvedTarget:
    url: str = field(repr=False)
    host: str
    port: int
    family: int
    address: str

    @property
    def request_target(self) -> str:
        parsed = urlsplit(self.url)
        return urlunsplit(("", "", parsed.path or "/", parsed.query, ""))


@dataclass(frozen=True)
class _FetchedResponse:
    status: int
    headers: dict[str, str]
    body: bytes


def _normalize_request_url(raw: str) -> tuple[str, str, int]:
    """Normalize an ephemeral request URL while retaining its query for the upstream request only."""
    text = str(raw).strip()
    try:
        parsed = urlsplit(text)
        host = (parsed.hostname or "").rstrip(".").casefold()
        port = parsed.port
    except ValueError:
        raise ValueError("invalid credential-free HTTP(S) URL") from None
    scheme = parsed.scheme.casefold()
    if scheme not in ("http", "https") or not host or parsed.username or parsed.password:
        raise ValueError("invalid credential-free HTTP(S) URL")
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        raise ValueError("invalid credential-free HTTP(S) URL") from None
    port = port or (443 if scheme == "https" else 80)
    if port not in (80, 443):
        raise ValueError("HTTP(S) URL uses a disallowed port")
    netloc = f"[{host}]" if ":" in host else host
    if port != (443 if scheme == "https" else 80):
        netloc += f":{port}"
    return urlunsplit((scheme, netloc, parsed.path or "/", parsed.query, "")), host, port


def _resolve_with_deadline(resolver, host: str, port: int, deadline: float | None, clock):  # noqa: ANN001
    if deadline is None or clock is not time.monotonic:
        answers = resolver(host, port, type=socket.SOCK_STREAM)
        if deadline is not None:
            _remaining_seconds(deadline, clock)
        return answers

    result = queue.Queue(maxsize=1)

    def resolve() -> None:
        try:
            result.put((True, resolver(host, port, type=socket.SOCK_STREAM)))
        except BaseException as error:  # DNS backends can surface platform-specific exception classes.
            result.put((False, error))

    worker = threading.Thread(target=resolve, name="rushes-card-dns", daemon=True)
    worker.start()
    try:
        succeeded, value = result.get(timeout=_remaining_seconds(deadline, clock))
    except queue.Empty:
        raise TimeoutError("request wall-clock deadline exceeded during host resolution") from None
    if not succeeded:
        raise value
    return value


def _resolve_public_target(
    raw: str,
    *,
    resolver=socket.getaddrinfo,
    deadline: float | None = None,
    clock=time.monotonic,
) -> _ResolvedTarget:  # noqa: ANN001
    target, host, port = _normalize_request_url(raw)
    folded = host.casefold()
    if folded == _NON_PUBLIC_NAMES[0] or any(folded.endswith(suffix) for suffix in _NON_PUBLIC_NAMES[1:]):
        raise ValueError(f"{safe_url(target)}: non-public host")
    addresses: list[tuple[int, ipaddress.IPv4Address | ipaddress.IPv6Address]] = []
    try:
        literal = ipaddress.ip_address(host)
        family = socket.AF_INET6 if literal.version == 6 else socket.AF_INET
        addresses.append((family, literal))
    except ValueError:
        try:
            answers = _resolve_with_deadline(resolver, host, port, deadline, clock)
        except TimeoutError:
            raise
        except OSError as e:
            raise ValueError(f"{safe_url(target)}: host resolution failed: {safe_error(e)}") from None
        for answer in answers:
            try:
                address = ipaddress.ip_address(answer[4][0].split("%", 1)[0])
                family = int(answer[0])
            except (IndexError, TypeError, ValueError):
                raise ValueError(f"{safe_url(target)}: resolver returned an invalid address") from None
            if family not in (socket.AF_INET, socket.AF_INET6) or (family == socket.AF_INET) != (address.version == 4):
                raise ValueError(f"{safe_url(target)}: resolver returned an invalid address family") from None
            addresses.append((family, address))
    if not addresses:
        raise ValueError(f"{safe_url(target)}: host resolved to no addresses")
    if any(not address.is_global for _family, address in addresses):
        raise ValueError(f"{safe_url(target)}: host resolves to a non-public address")
    family, address = addresses[0]
    return _ResolvedTarget(target, host, port, family, str(address))


def validate_public_url(raw: str, *, resolver=socket.getaddrinfo) -> str:  # noqa: ANN001
    """Return the clean URL after resolving its host and requiring every address to be globally routable."""
    _resolve_public_target(raw, resolver=resolver)
    return clean_url(raw)


def _connected_socket(target: _ResolvedTarget, timeout_s: float):
    sock = socket.socket(target.family, socket.SOCK_STREAM)
    sock.settimeout(timeout_s)
    endpoint = (target.address, target.port, 0, 0) if target.family == socket.AF_INET6 else (target.address, target.port)
    try:
        sock.connect(endpoint)
    except BaseException:
        sock.close()
        raise
    return sock


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, target: _ResolvedTarget, timeout_s: float):
        super().__init__(target.host, target.port, timeout=timeout_s)
        self._target = target

    def connect(self) -> None:
        if self.timeout is None:
            raise TimeoutError("HTTP connection has no timeout")
        self.sock = _connected_socket(self._target, self.timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, target: _ResolvedTarget, timeout_s: float):
        super().__init__(target.host, target.port, timeout=timeout_s)
        self._target = target

    def connect(self) -> None:
        if self.timeout is None:
            raise TimeoutError("HTTPS connection has no timeout")
        raw = _connected_socket(self._target, self.timeout)
        try:
            self.sock = cast(Any, self)._context.wrap_socket(raw, server_hostname=self._target.host)
        except BaseException:
            raw.close()
            raise


def _pinned_connection(target: _ResolvedTarget, timeout_s: float):
    cls = _PinnedHTTPSConnection if urlsplit(target.url).scheme == "https" else _PinnedHTTPConnection
    return cls(target, timeout_s)


def _remaining_seconds(deadline: float, clock) -> float:  # noqa: ANN001
    remaining = deadline - clock()
    if remaining <= 0:
        raise TimeoutError("request wall-clock deadline exceeded")
    return remaining


def _set_connection_timeout(connection, timeout_s: float) -> None:  # noqa: ANN001
    sock = getattr(connection, "sock", None)
    if sock is not None:
        sock.settimeout(timeout_s)


def _deadline_watchdog(connection, deadline: float, clock):  # noqa: ANN001
    """Interrupt a real socket when an upstream stalls while an HTTP parser is still reading."""
    if clock is not time.monotonic:
        return None

    def expire() -> None:
        sock = getattr(connection, "sock", None)
        if sock is None:
            return
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    timer = threading.Timer(max(0.0, deadline - clock()), expire)
    timer.daemon = True
    timer.start()
    return timer


def _fetch_once(
    url: str,
    *,
    method: str,
    headers: dict,
    body: bytes | None,
    timeout_s: float,
    resolver=socket.getaddrinfo,  # noqa: ANN001
    resolved: _ResolvedTarget | None = None,
    connection_factory=_pinned_connection,  # noqa: ANN001
    max_bytes: int = MAX_RESPONSE_BYTES,
    deadline: float | None = None,
    clock=time.monotonic,  # noqa: ANN001
) -> _FetchedResponse:
    """Fetch one IP-pinned HTTP hop within a body-size limit and an absolute wall-clock deadline."""
    deadline = min(deadline or float("inf"), clock() + max(float(timeout_s), 0.001))
    target = resolved or _resolve_public_target(url, resolver=resolver, deadline=deadline, clock=clock)
    _remaining_seconds(deadline, clock)
    request_url, _host, _port = _normalize_request_url(url)
    if request_url != target.url:
        target = _resolve_public_target(url, resolver=resolver, deadline=deadline, clock=clock)
    clean_headers = {
        str(name): str(value)
        for name, value in (headers or {}).items()
        if str(name).casefold() not in _HOP_HEADERS | {"host", "content-length", "accept-encoding"}
    }
    clean_headers["Accept-Encoding"] = "identity"
    connection = None
    watchdog = None
    try:
        connection = connection_factory(target, _remaining_seconds(deadline, clock))
        watchdog = _deadline_watchdog(connection, deadline, clock)
        connection.request(str(method or "GET").upper(), target.request_target, body=body, headers=clean_headers)
        _set_connection_timeout(connection, _remaining_seconds(deadline, clock))
        response = connection.getresponse()
        _remaining_seconds(deadline, clock)
        response_headers: dict[str, str] = {}
        for name, value in response.getheaders():
            key = str(name).casefold()
            if key not in _HOP_HEADERS:
                response_headers[key] = str(value)
        try:
            content_length = int(response_headers.get("content-length", ""))
        except ValueError:
            content_length = -1
        if content_length > max_bytes:
            raise ValueError(f"response exceeds the {max_bytes}-byte limit")
        chunks: list[bytes] = []
        size = 0
        while True:
            _set_connection_timeout(connection, _remaining_seconds(deadline, clock))
            chunk = response.read1(min(_READ_CHUNK_BYTES, max_bytes + 1 - size))
            _remaining_seconds(deadline, clock)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                raise ValueError(f"response exceeds the {max_bytes}-byte limit")
            chunks.append(chunk)
        return _FetchedResponse(int(response.status), response_headers, b"".join(chunks))
    except Exception as e:
        detail = safe_error(e)
        suffix = f": {detail}" if detail else ""
        raise RuntimeError(f"{safe_url(target.url)}: upstream request failed ({type(e).__name__}{suffix})") from None
    finally:
        if watchdog is not None:
            watchdog.cancel()
        if connection is not None:
            connection.close()


def _guarded_goto(
    page,
    target: str,
    timeout_ms: int,
    resolver,
    *,
    fetcher=None,
    clock=time.monotonic,
    card_deadline: float | None = None,
) -> None:  # noqa: ANN001
    """Fulfill browser requests from bounded Python fetches; Chromium receives no redirects or network path."""
    failure: dict[str, tuple[str, str]] = {}
    fetch = fetcher or _fetch_once
    card_deadline = min(card_deadline or float("inf"), clock() + MAX_CARD_SECONDS)
    card_bytes = 0
    budget_lock = threading.Lock()

    def fail(kind: str, error: object) -> None:
        failure.setdefault("error", (kind, safe_error(error)))

    def block_websocket(websocket) -> None:  # noqa: ANN001
        websocket.close()

    def fetch_terminal(request_url: str, *, method: str, headers: dict, body: bytes | None) -> _FetchedResponse:
        nonlocal card_bytes
        current_url = request_url
        current_method = method
        current_body = body
        for redirect_count in range(MAX_REDIRECTS + 1):
            request_deadline = min(card_deadline, clock() + MAX_REQUEST_SECONDS)
            _remaining_seconds(request_deadline, clock)
            resolved = _resolve_public_target(current_url, resolver=resolver, deadline=request_deadline, clock=clock)
            remaining_card_bytes = MAX_CARD_BYTES - card_bytes
            if remaining_card_bytes <= 0:
                raise ValueError(f"card responses exceed the {MAX_CARD_BYTES}-byte total limit")
            response = fetch(
                current_url,
                method=current_method,
                headers=headers,
                body=current_body,
                timeout_s=_remaining_seconds(request_deadline, clock),
                resolver=resolver,
                resolved=resolved,
                max_bytes=min(MAX_RESPONSE_BYTES, remaining_card_bytes),
                deadline=request_deadline,
                clock=clock,
            )
            _remaining_seconds(request_deadline, clock)
            if len(response.body) > MAX_RESPONSE_BYTES:
                raise ValueError(f"response exceeds the {MAX_RESPONSE_BYTES}-byte limit")
            with budget_lock:
                card_bytes += len(response.body)
                if card_bytes > MAX_CARD_BYTES:
                    raise ValueError(f"card responses exceed the {MAX_CARD_BYTES}-byte total limit")
            if not (300 <= response.status < 400):
                return response
            location = response.headers.get("location")
            if response.status not in _REDIRECT_STATUSES or not location:
                raise ValueError("upstream returned an unsupported redirect response")
            if redirect_count >= MAX_REDIRECTS:
                raise ValueError(f"too many redirects (maximum {MAX_REDIRECTS})")
            current_url = urljoin(current_url, location)
            _normalize_request_url(current_url)
            if response.status == 303 or (response.status in (301, 302) and current_method not in ("GET", "HEAD")):
                current_method = "GET"
                current_body = None
                headers = {
                    name: value
                    for name, value in headers.items()
                    if str(name).casefold() not in ("content-length", "content-type")
                }
        raise AssertionError("redirect loop did not terminate")

    def guard(route, request) -> None:  # noqa: ANN001
        try:
            request_url, _host, _port = _normalize_request_url(str(request.url))
            request_headers = getattr(request, "headers", {})
            if callable(request_headers):
                request_headers = request_headers()
            if not isinstance(request_headers, dict):
                raise TypeError("browser request headers are not a mapping")
            request_body = getattr(request, "post_data_buffer", None)
            if callable(request_body):
                request_body = request_body()
            response = fetch_terminal(
                request_url,
                method=str(getattr(request, "method", "GET")),
                headers=request_headers,
                body=request_body,
            )
            route.fulfill(status=response.status, headers=response.headers, body=response.body)
        except (TypeError, ValueError) as e:
            fail("value", e)
            route.abort("blockedbyclient")
        except Exception as e:  # noqa: BLE001 - HTTP, TLS and Playwright expose backend-specific failures
            fail("runtime", e)
            route.abort("failed")

    page.route("**/*", guard)
    page.route_web_socket("**/*", block_websocket)
    context = getattr(page, "context", None)
    if context is not None:
        context.route("**/*", guard)
        context.route_web_socket("**/*", block_websocket)
    try:
        navigation_timeout_ms = min(timeout_ms, max(1, int(_remaining_seconds(card_deadline, clock) * 1000)))
        page.goto(target, wait_until="domcontentloaded", timeout=navigation_timeout_ms)
        _remaining_seconds(card_deadline, clock)
    except Exception as e:  # noqa: BLE001 - Playwright wraps route aborts in its own error type
        if failure:
            kind, message = failure["error"]
            if kind == "value":
                raise ValueError(message) from None
            raise RuntimeError(message) from None
        raise RuntimeError(safe_error(e)) from None
    if failure:
        kind, message = failure["error"]
        if kind == "value":
            raise ValueError(message)
        raise RuntimeError(message)


def _phrase_matches(words: list[dict], phrase: str) -> list[tuple[int, int]]:
    want = phrase_tokens(phrase)
    got = [norm(w.get("w", "")) for w in words]
    n = len(want)
    return [(i, i + n - 1) for i in range(len(got) - n + 1) if n and got[i : i + n] == want]


def detect(words: list[dict], sources: list[dict] | None = None) -> list[dict]:
    """Find explicit source triggers and directly spoken HTTP(S) URLs, in take-word order.

    Explicit entries accept ``phrase`` (preferred) or ``trigger`` plus ``url``. A URL is never guessed for a vague
    mention: phrases such as a paper or article therefore need an explicit source entry.
    """
    out: list[dict] = []
    for source in sources or []:
        raw_phrase = str(source.get("phrase") or source.get("trigger") or "").strip()
        phrase = safe_phrase(raw_phrase)
        url = clean_url(source.get("url", ""))
        if not raw_phrase or not phrase or not url:
            continue
        for w0, w1 in _phrase_matches(words, raw_phrase):
            out.append({"phrase": phrase, "url": url, "w0": w0, "w1": w1, "source": "explicit"})
    for i, word in enumerate(words):
        text = str(word.get("w", ""))
        for hit in URL_RE.findall(text):
            if url := clean_url(hit):
                out.append({"phrase": safe_phrase(hit), "url": url, "w0": i, "w1": i, "source": "spoken-url"})
    unique: dict[tuple, dict] = {}
    for item in out:
        unique.setdefault((item["w0"], item["w1"], item["url"]), item)
    return sorted(unique.values(), key=lambda x: (x["w0"], x["w1"], x["url"]))


def cache_path(url: str, day: str | None = None, root: Path | None = None) -> Path:
    """Daily capture cache directory. The URL and ISO date are the whole key."""
    today = day or date.today().isoformat()
    key = hashlib.sha256(f"{clean_url(url)}\n{today}".encode()).hexdigest()[:24]
    return Path(root or user_cache_dir() / "cards") / f"{today}-{key}"


_BOXES_JS = r"""
({phrase, scale}) => {
  const norm = s => (s.toLocaleLowerCase().match(/[\p{L}\p{N}']+/gu) || []);
  const want = norm(phrase);
  const words = [];
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let node;
  while ((node = walk.nextNode())) {
    const parent = node.parentElement;
    if (!parent || ['SCRIPT', 'STYLE', 'NOSCRIPT'].includes(parent.tagName)) continue;
    const text = node.nodeValue || '';
    const rx = /[\p{L}\p{N}']+/gu;
    let m;
    while ((m = rx.exec(text))) words.push({node, start: m.index, end: m.index + m[0].length, tok: m[0].toLocaleLowerCase()});
  }
  if (!want.length || words.length < want.length) return [];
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
"""


def capture_page(
    url: str,
    phrase: str,
    *,
    day: str | None = None,
    root: Path | None = None,
    timeout_ms: int = 15000,
    resolver=socket.getaddrinfo,  # noqa: ANN001
) -> dict:
    """Capture a page with a fresh, credential-free Playwright context, or return today's cached capture."""
    target = clean_url(url)
    phrase = safe_phrase(phrase)
    if not target:
        raise ValueError("not a credential-free HTTP(S) URL")
    today = day or date.today().isoformat()
    folder = cache_path(target, today, root)
    image = folder / "page.png"
    record = folder / "capture.json"
    if image.is_file() and record.is_file():
        got = json.loads(record.read_text())
        if got.get("url") == target and got.get("date_key") == today and got.get("phrase") == phrase:
            return {**got, "image": str(image), "cached": True}

    # Delayed import is the optional-extra boundary. Nothing imports browser code while source cards are off.
    sync_playwright = importlib.import_module("playwright.sync_api").sync_playwright

    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "page.part.png"
    browser_timeout_ms = min(max(int(timeout_ms), 1), int(MAX_CARD_SECONDS * 1000))
    card_deadline = time.monotonic() + MAX_CARD_SECONDS
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            timeout=min(browser_timeout_ms, max(1, int((card_deadline - time.monotonic()) * 1000))),
            args=[
                "--disable-background-networking",
                "--host-resolver-rules=MAP * ~NOTFOUND",
                "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
                "--webrtc-ip-handling-policy=disable_non_proxied_udp",
            ],
        )
        try:
            context = browser.new_context(
                viewport={"width": 1920, "height": 1080},
                device_scale_factor=2,
                color_scheme="dark",
                locale="en-US",
                java_script_enabled=False,
                storage_state=None,
                service_workers="block",
            )
            try:
                context.clear_cookies()
                page = context.new_page()
                remaining_ms = min(browser_timeout_ms, max(1, int((card_deadline - time.monotonic()) * 1000)))
                page.set_default_timeout(remaining_ms)
                _guarded_goto(page, target, remaining_ms, resolver, card_deadline=card_deadline)
                remaining_ms = min(browser_timeout_ms, max(1, int((card_deadline - time.monotonic()) * 1000)))
                page.set_default_timeout(remaining_ms)
                page.screenshot(path=str(tmp), full_page=True, animations="disabled", timeout=remaining_ms)
                boxes = page.evaluate(_BOXES_JS, {"phrase": phrase, "scale": 2})
                meta = page.evaluate(
                    """() => {
                      const content = sels => { for (const s of sels) { const e = document.querySelector(s); if (e && e.content) return e.content; } return ''; };
                      return {
                        title: content(['meta[property="og:title"]', 'meta[name="title"]']) || document.title || '',
                        publisher: content(['meta[property="og:site_name"]', 'meta[name="publisher"]', 'meta[name="application-name"]']),
                        date: content(['meta[property="article:published_time"]', 'meta[name="date"]', 'meta[name="publication_date"]'])
                      };
                    }"""
                )
                meta = safe_card_data(meta)
            finally:
                context.close()
        finally:
            browser.close()
    tmp.replace(image)
    with Image.open(image) as im:
        width, height = im.size
    got = {
        "url": target,
        "date_key": today,
        "width": width,
        "height": height,
        "phrase": phrase,
        "boxes": boxes,
        "metadata": meta,
    }
    got = safe_card_data(got)
    record.write_text(json.dumps(got, indent=1, ensure_ascii=False))
    return {**got, "image": str(image), "cached": False}


def source_caption(url: str, metadata: dict | None, fallback_date: str) -> str:
    """``PUBLISHER - DOMAIN/PATH - DATE`` for the card's lower-left trust caption."""
    p = urlsplit(clean_url(url))
    meta = metadata or {}
    publisher = str(meta.get("publisher") or p.hostname or "SOURCE").strip()
    address = (p.netloc + (p.path.rstrip("/") or "")).lstrip("/")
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
            "external source named",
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
    by_i = {w.i: w for w in kept}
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
                    "reason": "invalid source URL; expected a credential-free HTTP(S) URL",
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
            clean_url(v.get("url", "")) == card["url"]
            and abs(float(v.get("t", -999)) - card["src"]) < VETO_TOL
            and v.get("hide", True)
            for v in vetoes or []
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
