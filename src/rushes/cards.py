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
import re
import socket
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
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
    netloc = f"[{host}]" if ":" in host else host
    if port != (443 if scheme == "https" else 80):
        netloc += f":{port}"
    return urlunsplit((scheme, netloc, parsed.path or "/", parsed.query, "")), host, port


def _resolve_public_target(raw: str, *, resolver=socket.getaddrinfo) -> _ResolvedTarget:  # noqa: ANN001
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
            answers = resolver(host, port, type=socket.SOCK_STREAM)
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
        self.sock = _connected_socket(self._target, float(self.timeout))


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, target: _ResolvedTarget, timeout_s: float):
        super().__init__(target.host, target.port, timeout=timeout_s)
        self._target = target

    def connect(self) -> None:
        raw = _connected_socket(self._target, float(self.timeout))
        try:
            self.sock = self._context.wrap_socket(raw, server_hostname=self._target.host)
        except BaseException:
            raw.close()
            raise


def _pinned_connection(target: _ResolvedTarget, timeout_s: float):
    cls = _PinnedHTTPSConnection if urlsplit(target.url).scheme == "https" else _PinnedHTTPConnection
    return cls(target, timeout_s)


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
) -> _FetchedResponse:
    """Fetch exactly one HTTP hop through a connection pinned to the address validated by Python."""
    target = resolved or _resolve_public_target(url, resolver=resolver)
    request_url, _host, _port = _normalize_request_url(url)
    if request_url != target.url:
        target = _resolve_public_target(url, resolver=resolver)
    clean_headers = {
        str(name): str(value)
        for name, value in (headers or {}).items()
        if str(name).casefold() not in _HOP_HEADERS | {"host", "content-length"}
    }
    connection = None
    try:
        connection = connection_factory(target, timeout_s)
        connection.request(str(method or "GET").upper(), target.request_target, body=body, headers=clean_headers)
        response = connection.getresponse()
        response_headers: dict[str, str] = {}
        for name, value in response.getheaders():
            key = str(name).casefold()
            if key not in _HOP_HEADERS:
                response_headers[key] = str(value)
        return _FetchedResponse(int(response.status), response_headers, response.read())
    except Exception as e:
        raise RuntimeError(f"{safe_url(target.url)}: upstream request failed ({type(e).__name__})") from None
    finally:
        if connection is not None:
            connection.close()


def _redirect_count(request) -> int:  # noqa: ANN001
    count, previous = 0, getattr(request, "redirected_from", None)
    while previous is not None:
        count += 1
        previous = getattr(previous, "redirected_from", None)
    return count


def _guarded_goto(page, target: str, timeout_ms: int, resolver, *, fetcher=None) -> None:  # noqa: ANN001
    """Fulfill every browser request from a Python fetch pinned to a validated public address."""
    failure: dict[str, tuple[str, str]] = {}
    pins: dict[str, list[_ResolvedTarget]] = {}
    fetch = fetcher or _fetch_once

    def fail(kind: str, error: object) -> None:
        failure.setdefault("error", (kind, safe_error(error)))

    def block_websocket(websocket) -> None:  # noqa: ANN001
        websocket.close()

    def guard(route, request) -> None:  # noqa: ANN001
        try:
            request_url, _host, _port = _normalize_request_url(str(request.url))
            navigation = (
                request.is_navigation_request() if callable(request.is_navigation_request) else request.is_navigation_request
            )
            if navigation and _redirect_count(request) > MAX_REDIRECTS:
                raise ValueError(f"too many redirects (maximum {MAX_REDIRECTS})")
            pending = pins.get(request_url) or []
            resolved = pending.pop(0) if pending else None
            if not pending:
                pins.pop(request_url, None)
            request_headers = getattr(request, "headers", {})
            if callable(request_headers):
                request_headers = request_headers()
            request_body = getattr(request, "post_data_buffer", None)
            if callable(request_body):
                request_body = request_body()
            response = fetch(
                request_url,
                method=str(getattr(request, "method", "GET")),
                headers=dict(request_headers or {}),
                body=request_body,
                timeout_s=max(timeout_ms / 1000, 0.001),
                resolver=resolver,
                resolved=resolved,
            )
            if response.status in _REDIRECT_STATUSES and response.headers.get("location"):
                if _redirect_count(request) >= MAX_REDIRECTS:
                    raise ValueError(f"too many redirects (maximum {MAX_REDIRECTS})")
                redirect = _resolve_public_target(urljoin(request_url, response.headers["location"]), resolver=resolver)
                pins.setdefault(redirect.url, []).append(redirect)
                response.headers["location"] = redirect.url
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
        page.goto(target, wait_until="domcontentloaded", timeout=timeout_ms)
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
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=["--disable-background-networking", "--host-resolver-rules=MAP * ~NOTFOUND"],
        )
        try:
            context = browser.new_context(
                viewport={"width": 1920, "height": 1080},
                device_scale_factor=2,
                color_scheme="dark",
                locale="en-US",
                java_script_enabled=True,
                storage_state=None,
                service_workers="block",
            )
            try:
                context.clear_cookies()
                page = context.new_page()
                page.set_default_timeout(timeout_ms)
                _guarded_goto(page, target, timeout_ms, resolver)
                page.screenshot(path=str(tmp), full_page=True, animations="disabled")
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
