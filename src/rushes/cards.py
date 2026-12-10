"""Deterministic source-card detection and placement on the edited timeline.

Browser capture and template rendering live in :mod:`rushes.stages.cards`; this module stays pure so trigger,
timing, marker and review decisions can be tested without a browser or network.
"""

from __future__ import annotations

import base64
import hashlib
import html
import importlib.metadata
import ipaddress
import json
import os
import re
import selectors
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import date
from html.parser import HTMLParser
from pathlib import Path, PurePath
from urllib.parse import quote, unquote, urljoin, urlsplit, urlunsplit
from urllib.request import url2pathname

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
NETWORK_CAPTURE_LINUX_ERROR = "network capture needs Linux in this release"
NETWORK_CAPTURE_NAMESPACE_ERROR = "network capture needs unprivileged user namespaces"
_READ_CHUNK_BYTES = 64 * 1024
_H11_MAX_INCOMPLETE_EVENT_SIZE = MAX_RESPONSE_BYTES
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
_RESPONSE_BLOCK_HEADERS = _HOP_HEADERS | {
    "alt-svc",
    "authentication-info",
    "content-length",
    "link",
    "nel",
    "proxy-authentication-info",
    "report-to",
    "reporting-endpoints",
    "set-cookie",
    "set-cookie2",
    "speculation-rules",
    "www-authenticate",
    "x-dns-prefetch-control",
}
_CREDENTIAL_HEADER_MARKERS = (
    "access-token",
    "api-key",
    "apikey",
    "auth-token",
    "authorization",
    "cookie",
    "credential",
    "csrf-token",
    "password",
    "passwd",
    "security-token",
    "secret",
    "session-token",
    "xsrf-token",
)
_MAX_BOX_WORDS = 12_000
_MAX_BOX_PHRASE_WORDS = 24
_MAX_BOX_TEXT_NODES = 20_000
UNSUPPORTED_PLAYWRIGHT_ERROR = "unsupported Playwright version for offline isolation"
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
_DISABLED_SPECULATIVE_FEATURES = _DISABLED_BROWSER_FEATURES
_RESOURCE_HINT_RELS = frozenset(("preconnect", "dns-prefetch", "prefetch", "prerender", "modulepreload"))
_LINK_TAG_RE = re.compile(rb"<link\b(?:[^\"'>]|\"[^\"]*\"|'[^']*')*>", re.IGNORECASE)
_REL_ATTRIBUTE_RE = re.compile(
    rb"(?:\s|<)rel\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s\"'=<>`]+))",
    re.IGNORECASE,
)
LOCAL_PAGE_MAX_FILES = 200
LOCAL_PAGE_MAX_BYTES = 50 * 1024 * 1024
LOCAL_PAGE_EXTENSIONS = frozenset(
    {".html", ".htm", ".css", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".woff", ".woff2", ".ttf"}
)
_CSS_COMMENTS_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_CSS_URL_RE = re.compile(r"url\(\s*(?:\"([^\"]*)\"|'([^']*)'|([^)'\"]*?))\s*\)", re.IGNORECASE)
_CSS_IMPORT_RE = re.compile(r"@import\s+(?:url\(\s*)?(?:\"([^\"]*)\"|'([^']*)'|([^\s;)'\"]+))", re.IGNORECASE)


class BrowserUnavailableError(RuntimeError):
    """The isolated browser worker could not use its Playwright installation."""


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


def _sanitize_text_urls(raw: object) -> str:
    """Remove URL credentials, queries and fragments from non-error text that may be persisted."""

    def replace(match: re.Match) -> str:
        return safe_url(match.group(0))

    return URL_RE.sub(replace, str(raw))


_SAFE_ERRORS = {
    m.casefold(): m
    for m in (
        "request wall-clock deadline exceeded",
        "non-public address blocked",
        "network port blocked",
        "card responses exceed the total limit",
        "response exceeds the byte limit",
        "redirect blocked",
        "response encoding blocked",
        "invalid request URL",
        "source phrase not found",
        "local HTML capture timed out",
        "local HTML capture deadline exceeded",
        "non-local page resource blocked",
        "invalid screenshot image",
        "invalid local HTML file",
        "local source file not found",
        UNSUPPORTED_PLAYWRIGHT_ERROR,
    )
}


def safe_error(error: object) -> str:
    """Map an exception to the fixed source-card error vocabulary used by artifacts and logs."""
    message = str(error).casefold()
    if message in _SAFE_ERRORS:  # already in the vocabulary (e.g. relayed from the browser worker)
        return _SAFE_ERRORS[message]
    if NETWORK_CAPTURE_NAMESPACE_ERROR.casefold() in message:
        return NETWORK_CAPTURE_NAMESPACE_ERROR
    if NETWORK_CAPTURE_LINUX_ERROR.casefold() in message:
        return NETWORK_CAPTURE_LINUX_ERROR
    if isinstance(error, TimeoutError) or "deadline" in message or "timed out" in message or "timeout" in message:
        return "request wall-clock deadline exceeded"
    if "non-public" in message:
        return "non-public address blocked"
    if "disallowed port" in message:
        return "network port blocked"
    if "card responses exceed" in message or "card byte" in message:
        return "card responses exceed the total limit"
    if "response exceeds" in message or "header limit" in message or "receive buffer too long" in message or "gzip" in message:
        return "response exceeds the byte limit"
    if "redirect" in message:
        return "redirect blocked"
    if "content encoding" in message or "encoded response" in message or "response encoding" in message:
        return "response encoding blocked"
    if "http(s)" in message or "request url" in message:
        return "invalid request URL"
    if "phrase" in message and "not found" in message:
        return "source phrase not found"
    if "outside" in message or "file://" in message:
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
    """Recursively sanitize source-card strings before they cross an artifact, event or review boundary."""
    if isinstance(value, str):
        return safe_phrase(value)
    if isinstance(value, dict):
        return {key: safe_card_data(item) for key, item in value.items() if not str(key).startswith("_")}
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


@dataclass(frozen=True)
class _FetchedResponse:
    status: int
    headers: dict[str, str]
    body: bytes
    accounted_bytes: int | None = None

    @property
    def size(self) -> int:
        """Bytes charged to the response/card budgets, including its response head."""
        if self.accounted_bytes is not None:
            return self.accounted_bytes
        return _mapping_response_head_bytes(self.status, self.headers) + len(self.body)


class _CardByteBudget:
    def __init__(self, limit: int):
        self.limit = limit
        self._total = 0
        self._lock = threading.Lock()

    @property
    def total(self) -> int:
        with self._lock:
            return self._total

    def remaining_bytes(self) -> int:
        return max(0, self.limit - self.total)

    def charge(self, amount: int) -> None:
        with self._lock:
            self._total += amount
            if self._total > self.limit:
                raise ValueError(f"card responses exceed the {self.limit}-byte total limit")


def _mapping_response_head_bytes(status: int, headers: dict[str, str]) -> int:
    head = len(f"HTTP/1.1 {int(status)}\r\n".encode("ascii")) + 2
    return head + sum(
        len(str(name).encode("latin-1", "replace")) + len(str(value).encode("latin-1", "replace")) + 4
        for name, value in headers.items()
    )


def _credential_header(name: object) -> bool:
    folded = re.sub(r"[^a-z0-9]+", "-", str(name).casefold()).strip("-")
    parts = folded.split("-")
    return (
        folded == "referer"
        or any(part in {"auth", "authentication", "token"} for part in parts)
        or folded == "key"
        or folded.endswith("-key")
        or any(marker in folded for marker in _CREDENTIAL_HEADER_MARKERS)
    )


def _sanitize_request_headers(headers: dict | None) -> dict[str, str]:
    return {
        str(name): str(value)
        for name, value in (headers or {}).items()
        if str(name).casefold() not in _HOP_HEADERS | {"host", "content-length", "accept-encoding"}
        and not _credential_header(name)
    }


def _sanitize_response_headers(headers: dict[str, str]) -> dict[str, str]:
    return {
        str(name).casefold(): str(value)
        for name, value in headers.items()
        if str(name).casefold() not in _RESPONSE_BLOCK_HEADERS | {"content-encoding"} and not _credential_header(name)
    }


def _strip_resource_hints(body: bytes, headers: dict[str, str]) -> bytes:
    """Remove HTML resource hints that can open sockets without a routable request."""
    content_type = next(
        (
            str(value).partition(";")[0].strip().casefold()
            for name, value in headers.items()
            if str(name).casefold() == "content-type"
        ),
        "",
    )
    if content_type not in ("text/html", "application/xhtml+xml"):
        return body

    def strip(tag: re.Match[bytes]) -> bytes:
        for attribute in _REL_ATTRIBUTE_RE.finditer(tag.group(0)):
            value = next(group for group in attribute.groups() if group is not None)
            rels = html.unescape(value.decode("ascii", "ignore")).casefold().split()
            if _RESOURCE_HINT_RELS.intersection(rels):
                return b""
        return tag.group(0)

    return _LINK_TAG_RE.sub(strip, body)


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


def _legacy_ipv4_literal(host: str) -> ipaddress.IPv4Address | None:
    """Parse the decimal/octal/hex and shortened IPv4 forms accepted by network stacks."""
    if not re.fullmatch(r"[0-9a-fA-FxX.]+", host):
        return None

    def component(raw: str) -> int:
        if raw.casefold().startswith("0x"):
            return int(raw[2:], 16)
        if len(raw) > 1 and raw.startswith("0"):
            return int(raw[1:] or "0", 8)
        return int(raw, 10)

    parts = host.split(".")
    if not 1 <= len(parts) <= 4 or any(not part for part in parts):
        return None
    try:
        values = [component(part) for part in parts]
    except ValueError:
        return None
    widths = {1: (32,), 2: (8, 24), 3: (8, 8, 16), 4: (8, 8, 8, 8)}[len(values)]
    if any(value < 0 or value >= 1 << width for value, width in zip(values, widths, strict=True)):
        return None
    packed = 0
    for value, width in zip(values, widths, strict=True):
        packed = (packed << width) | value
    return ipaddress.IPv4Address(packed)


def _literal_address(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return _legacy_ipv4_literal(host)


def _public_address(raw: object) -> bool:
    """Allow only globally routable addresses, including the effective address inside IPv6 transition formats."""
    try:
        address = ipaddress.ip_address(raw)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address):
        iid_prefix = (int(address) >> 32) & 0xFFFFFFFF
        if iid_prefix in (0x00005EFE, 0x02005EFE):
            return False
        if address in ipaddress.IPv6Network("64:ff9b:1::/48"):
            return False
        embedded = address.ipv4_mapped or address.sixtofour
        if embedded is None and address in ipaddress.IPv6Network("64:ff9b::/96"):
            embedded = ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)
        if embedded is not None:
            return _public_address(embedded)
        if address.teredo is not None:
            return all(_public_address(item) for item in address.teredo)
    return address.is_global and not any(
        (
            address.is_multicast,
            getattr(address, "is_site_local", False),
            address.is_reserved,
            address.is_unspecified,
            address.is_loopback,
            address.is_link_local,
        )
    )


def _resolve_with_deadline(resolver, host: str, port: int, deadline: float | None, clock):  # noqa: ANN001
    # None is the system resolver, looked up at call time (a default bound at import time would capture whatever
    # socket.getaddrinfo was then, e.g. a test's network blocker), run in a killable child.
    if resolver is not None or clock is not time.monotonic:
        answers = (resolver or socket.getaddrinfo)(host, port, type=socket.SOCK_STREAM)
        if deadline is not None:
            _remaining_seconds(deadline, clock)
        return answers

    effective_deadline = deadline if deadline is not None else clock() + MAX_REQUEST_SECONDS
    with tempfile.TemporaryDirectory(prefix="rushes-card-dns-") as folder:
        result_path = Path(folder) / "result.json"
        worker = subprocess.Popen(  # noqa: S603 - fixed interpreter and package-owned resolver module
            [sys.executable, "-m", "rushes.cards_resolver", host, str(port), str(result_path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=os.name == "posix",
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0,
        )
        try:
            try:
                worker.wait(timeout=_remaining_seconds(effective_deadline, clock))
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    try:
                        os.killpg(worker.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:  # pragma: no cover - network capture is Linux-only
                    worker.kill()
                worker.wait()
                raise TimeoutError("request wall-clock deadline exceeded during host resolution") from None
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
        _remaining_seconds(effective_deadline, clock)
        if worker.returncode or not result_path.is_file():
            raise OSError("host resolution failed")
        result = json.loads(result_path.read_text())
        if not isinstance(result, dict) or not result.get("ok"):
            detail = result.get("error", "host resolution failed") if isinstance(result, dict) else "host resolution failed"
            raise OSError(str(detail))
        answers = result.get("answers")
        if not isinstance(answers, list):
            raise OSError("host resolution returned an invalid result")
        return answers


def _resolve_public_target(
    raw: str,
    *,
    resolver=None,
    deadline: float | None = None,
    clock=time.monotonic,
) -> _ResolvedTarget:  # noqa: ANN001
    target, host, port = _normalize_request_url(raw)
    folded = host.casefold()
    if folded == _NON_PUBLIC_NAMES[0] or any(folded.endswith(suffix) for suffix in _NON_PUBLIC_NAMES[1:]):
        raise ValueError(f"{safe_url(target)}: non-public host")
    addresses: list[tuple[int, ipaddress.IPv4Address | ipaddress.IPv6Address]] = []
    try:
        literal = _literal_address(host)
        if literal is None:
            raise ValueError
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
    if any(not _public_address(address) for _family, address in addresses):
        raise ValueError(f"{safe_url(target)}: host resolves to a non-public address")
    family, address = addresses[0]
    return _ResolvedTarget(target, host, port, family, str(address))


def validate_public_url(raw: str, *, resolver=None) -> str:  # noqa: ANN001
    """Return the clean URL after resolving its host and requiring every address to be globally routable."""
    _resolve_public_target(raw, resolver=resolver)
    return clean_url(raw)


class _ResponseByteCounter:
    def __init__(self, max_bytes: int, charge_bytes=None):  # noqa: ANN001
        self.max_bytes = max_bytes
        self.charge_bytes = charge_bytes
        self.total = 0

    def read_size(self, requested: int) -> int:
        remaining = self.max_bytes - self.total
        owner = getattr(self.charge_bytes, "__self__", self.charge_bytes)
        shared_remaining = getattr(owner, "remaining_bytes", None)
        if callable(shared_remaining):
            remaining = min(remaining, shared_remaining())
        return min(requested, max(1, remaining + 1))

    def add(self, data: bytes) -> bytes:
        self.add_size(len(data))
        return data

    def add_size(self, amount: int) -> None:
        self.total += amount
        if self.charge_bytes is not None:
            self.charge_bytes(amount)
        if self.total > self.max_bytes:
            raise ValueError(f"response exceeds the {self.max_bytes}-byte limit")


def _host_header(target: _ResolvedTarget) -> str:
    host = f"[{target.host}]" if ":" in target.host else target.host
    default_port = 443 if urlsplit(target.url).scheme == "https" else 80
    return host if target.port == default_port else f"{host}:{target.port}"


class _SocketOwner:
    """Own the current raw/TLS socket so a deadline watchdog can interrupt any blocking operation."""

    def __init__(self):
        self._socket = None
        self._closed = False
        self._lock = threading.Lock()

    def replace(self, sock) -> None:  # noqa: ANN001
        with self._lock:
            if self._closed:
                try:
                    sock.close()
                finally:
                    raise TimeoutError("request wall-clock deadline exceeded") from None
            self._socket = sock

    def close(self) -> None:
        with self._lock:
            self._closed = True
            sock = self._socket
            self._socket = None
        if sock is None:
            return
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass


def _request_target(url: str) -> bytes:
    parsed = urlsplit(url)
    path = quote(parsed.path or "/", safe="/%:@!$&'()*+,;=-._~")
    query = quote(parsed.query, safe="/%?:@!$&'()*+,;=-._~")
    return (path + (f"?{query}" if query else "")).encode("ascii")


def _socket_timeout(sock, deadline: float, clock) -> float:  # noqa: ANN001
    remaining = _remaining_seconds(deadline, clock)
    sock.settimeout(remaining)
    return remaining


def _open_pinned_socket(
    target: _ResolvedTarget,
    *,
    deadline: float,
    clock,  # noqa: ANN001
    owner: _SocketOwner,
    socket_factory=None,  # noqa: ANN001
    ssl_context_factory=None,  # noqa: ANN001
):
    address = ipaddress.ip_address(target.address)
    if (
        not _public_address(address)
        or target.family not in (socket.AF_INET, socket.AF_INET6)
        or (target.family == socket.AF_INET) != (address.version == 4)
    ):
        raise ValueError("pinned transport refused an unvalidated connection target")
    make_socket = socket_factory or socket.socket
    sock = make_socket(target.family, socket.SOCK_STREAM)
    owner.replace(sock)
    endpoint = (target.address, target.port, 0, 0) if target.family == socket.AF_INET6 else (target.address, target.port)
    _socket_timeout(sock, deadline, clock)
    sock.connect(endpoint)
    if urlsplit(target.url).scheme != "https":
        return sock

    make_context = ssl_context_factory or ssl.create_default_context
    context = make_context()
    context.check_hostname = True
    context.verify_mode = ssl.CERT_REQUIRED
    _socket_timeout(sock, deadline, clock)
    tls_sock = context.wrap_socket(sock, server_hostname=target.host, do_handshake_on_connect=False)
    owner.replace(tls_sock)
    _socket_timeout(tls_sock, deadline, clock)
    tls_sock.do_handshake()
    return tls_sock


def _send_h11(sock, connection, event, deadline: float, clock) -> None:  # noqa: ANN001
    data = connection.send(event)
    if data:
        _socket_timeout(sock, deadline, clock)
        sock.sendall(data)


def _remaining_seconds(deadline: float, clock) -> float:  # noqa: ANN001
    remaining = deadline - clock()
    if remaining <= 0:
        raise TimeoutError("request wall-clock deadline exceeded")
    return remaining


def _fetch_once(
    url: str,
    *,
    method: str,
    headers: dict,
    body: bytes | None,
    timeout_s: float,
    resolver=None,  # noqa: ANN001
    resolved: _ResolvedTarget | None = None,
    socket_factory=None,  # noqa: ANN001
    ssl_context_factory=None,  # noqa: ANN001
    max_bytes: int = MAX_RESPONSE_BYTES,
    charge_bytes=None,  # noqa: ANN001
    deadline: float | None = None,
    clock=time.monotonic,  # noqa: ANN001
) -> _FetchedResponse:
    """Fetch one IP-pinned identity-coded HTTP hop within byte and wall-clock limits."""
    import h11

    deadline = min(deadline if deadline is not None else float("inf"), clock() + max(float(timeout_s), 0.001))
    owner = _SocketOwner()
    expired = threading.Event()
    watchdog = None
    caught: Exception | None = None
    result: _FetchedResponse | None = None

    def expire() -> None:
        expired.set()
        owner.close()

    if clock is time.monotonic:
        watchdog = threading.Timer(max(0.0, deadline - clock()), expire)
        watchdog.daemon = True
        watchdog.start()
    try:
        target = resolved or _resolve_public_target(url, resolver=resolver, deadline=deadline, clock=clock)
        request_url, _host, _port = _normalize_request_url(url)
        if request_url != target.url:
            target = _resolve_public_target(url, resolver=resolver, deadline=deadline, clock=clock)
        sock = _open_pinned_socket(
            target,
            deadline=deadline,
            clock=clock,
            owner=owner,
            socket_factory=socket_factory,
            ssl_context_factory=ssl_context_factory,
        )
        connection = h11.Connection(h11.CLIENT, max_incomplete_event_size=_H11_MAX_INCOMPLETE_EVENT_SIZE)
        clean_headers = _sanitize_request_headers(headers)
        clean_headers["Accept-Encoding"] = "identity"
        request_headers = [(str(name), str(value)) for name, value in clean_headers.items()]
        request_headers.extend((("Host", _host_header(target)), ("Connection", "close")))
        if body is not None:
            request_headers.append(("Content-Length", str(len(body))))
        _send_h11(
            sock,
            connection,
            h11.Request(
                method=str(method or "GET").upper(),
                target=_request_target(target.url),
                headers=request_headers,
            ),
            deadline,
            clock,
        )
        if body:
            _send_h11(sock, connection, h11.Data(data=body), deadline, clock)
        _send_h11(sock, connection, h11.EndOfMessage(), deadline, clock)

        counter = _ResponseByteCounter(max_bytes, charge_bytes)
        status = None
        response_headers: dict[str, str] = {}
        encoded_chunks: list[bytes] = []
        complete = False
        eof = False
        while not complete:
            event = connection.next_event()
            if event is h11.NEED_DATA:
                if eof:
                    raise ValueError("upstream closed before completing its response")
                _socket_timeout(sock, deadline, clock)
                data = sock.recv(counter.read_size(_READ_CHUNK_BYTES))
                counter.add(data)
                _remaining_seconds(deadline, clock)
                if not data:
                    eof = True
                connection.receive_data(data)
                continue
            if isinstance(event, h11.InformationalResponse):
                if event.status_code == 101:
                    raise ValueError("upstream returned an unsupported protocol switch")
                continue
            if isinstance(event, h11.Response):
                if status is not None:
                    raise ValueError("upstream returned multiple final responses")
                status = int(event.status_code)
                for raw_name, raw_value in event.headers:
                    name = raw_name.decode("ascii", "strict")
                    value = raw_value.decode("latin-1")
                    key = name.casefold()
                    if key not in _RESPONSE_BLOCK_HEADERS - {"content-length"} and not _credential_header(name):
                        if key == "content-encoding" and key in response_headers:
                            response_headers[key] += ", " + value
                        else:
                            response_headers[key] = value
                try:
                    content_length = int(response_headers.get("content-length", ""))
                except ValueError:
                    content_length = -1
                if content_length > max_bytes:
                    raise ValueError(f"response exceeds the {max_bytes}-byte limit")
                content_encoding = response_headers.get("content-encoding", "").strip().casefold()
                if content_encoding not in ("", "identity"):
                    raise ValueError("unsupported response content encoding")
                continue
            if isinstance(event, h11.Data):
                if status is None:
                    raise ValueError("upstream sent response data before response headers")
                encoded_chunks.append(bytes(event.data))
                continue
            if isinstance(event, h11.EndOfMessage):
                if status is None:
                    raise ValueError("upstream response has no final status")
                complete = True
                continue
            if isinstance(event, h11.ConnectionClosed):
                raise ValueError("upstream closed before completing its response")
            if event is h11.PAUSED:
                raise ValueError("upstream attempted an unsupported HTTP protocol transition")
            raise ValueError("upstream returned an unsupported HTTP event")

        _remaining_seconds(deadline, clock)
        body_bytes = b"".join(encoded_chunks)
        raw_total = counter.total
        fulfilled_headers = _sanitize_response_headers(response_headers)
        assert status is not None
        result = _FetchedResponse(status, fulfilled_headers, body_bytes, raw_total)
    except Exception as e:
        caught = e
    finally:
        if watchdog is not None:
            watchdog.cancel()
        owner.close()
        if watchdog is not None and watchdog is not threading.current_thread():
            watchdog.join()
    if expired.is_set() or clock() >= deadline:
        caught = TimeoutError("request wall-clock deadline exceeded")
    if caught is not None:
        raise RuntimeError(safe_error(caught)) from None
    if result is None:
        raise RuntimeError("source card operation failed")
    return result


def _fetch_browser_request(
    request_url: str,
    *,
    method: str,
    headers: dict,
    body: bytes | None,
    resolver,
    fetcher,
    clock,
    card_deadline: float,
    budget: _CardByteBudget,
) -> _FetchedResponse:  # noqa: ANN001
    """Resolve redirects and fetch one browser request entirely in the parent process."""
    current_url = request_url
    current_method = method
    current_body = body
    headers = _sanitize_request_headers(headers)
    for redirect_count in range(MAX_REDIRECTS + 1):
        request_deadline = min(card_deadline, clock() + MAX_REQUEST_SECONDS)
        _remaining_seconds(request_deadline, clock)
        resolved = _resolve_public_target(current_url, resolver=resolver, deadline=request_deadline, clock=clock)
        if budget.total >= MAX_CARD_BYTES:
            raise ValueError(f"card responses exceed the {MAX_CARD_BYTES}-byte total limit")
        attempt_start = budget.total
        response = fetcher(
            current_url,
            method=current_method,
            headers=headers,
            body=current_body,
            timeout_s=_remaining_seconds(request_deadline, clock),
            resolver=resolver,
            resolved=resolved,
            max_bytes=MAX_RESPONSE_BYTES,
            charge_bytes=budget.charge,
            deadline=request_deadline,
            clock=clock,
        )
        _remaining_seconds(request_deadline, clock)
        if response.size > MAX_RESPONSE_BYTES:
            raise ValueError(f"response exceeds the {MAX_RESPONSE_BYTES}-byte limit")
        budget.charge(max(0, response.size - (budget.total - attempt_start)))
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
                name: value for name, value in headers.items() if str(name).casefold() not in ("content-length", "content-type")
            }
    raise AssertionError("redirect loop did not terminate")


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
    card_deadline = min(card_deadline if card_deadline is not None else float("inf"), clock() + MAX_CARD_SECONDS)
    budget = _CardByteBudget(MAX_CARD_BYTES)
    fetch_lock = threading.Lock()

    def fail(kind: str, error: object) -> None:
        failure.setdefault("error", (kind, safe_error(error)))

    def block_websocket(websocket) -> None:  # noqa: ANN001
        websocket.close()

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
            with fetch_lock:
                response = _fetch_browser_request(
                    request_url,
                    method=str(getattr(request, "method", "GET")),
                    headers=request_headers,
                    body=request_body,
                    resolver=resolver,
                    fetcher=fetch,
                    clock=clock,
                    card_deadline=card_deadline,
                    budget=budget,
                )
            content_encoding = next(
                (value for name, value in response.headers.items() if str(name).casefold() == "content-encoding"), ""
            )
            if content_encoding and str(content_encoding).casefold() != "identity":
                raise ValueError("encoded response was not decoded")
            route.fulfill(
                status=response.status,
                headers=_sanitize_response_headers(response.headers),
                body=_strip_resource_hints(response.body, response.headers),
            )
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
    return sorted(unique.values(), key=lambda x: (x["w0"], x["w1"], x["url"]))


def cache_path(url: str, day: str | None = None, root: Path | None = None) -> Path:
    """Daily capture cache directory. The URL and ISO date are the whole key."""
    today = day or date.today().isoformat()
    key = hashlib.sha256(f"{clean_url(url)}\n{today}".encode()).hexdigest()[:24]
    return Path(root or user_cache_dir() / "cards") / f"{today}-{key}"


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
    """Return a cache-safe identity for a browser executable discovered by the worker."""
    info = {
        "chromium_path": hashlib.sha256(str(executable).encode()).hexdigest()[:16],
        "chromium_exists": executable.is_file(),
    }
    if executable.is_file():
        stat = executable.stat()
        info["chromium_file"] = [stat.st_size, stat.st_mtime_ns]
    return info


def _descendant_processes(roots: set[int]) -> set[int]:
    """Snapshot descendants of roots without trusting process-group membership."""
    roots = {pid for pid in roots if pid > 0}
    found: set[int] = set()
    pending = list(roots)
    if sys.platform.startswith("linux"):
        while pending:
            parent = pending.pop()
            try:
                child_files = (Path("/proc") / str(parent) / "task").glob("*/children")
                children = {int(pid) for child_file in child_files for pid in child_file.read_text().split() if pid.isdigit()}
            except OSError:
                continue
            new = children - roots - found
            found.update(new)
            pending.extend(new)
        return found

    if os.name == "nt":  # pragma: no cover - exercised on Windows CI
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
            return found
        children_by_parent: dict[int, set[int]] = {}
        entry = ProcessEntry()
        entry.dwSize = ctypes.sizeof(entry)
        try:
            more = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
            while more:
                children_by_parent.setdefault(int(entry.th32ParentProcessID), set()).add(int(entry.th32ProcessID))
                more = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
        finally:
            kernel32.CloseHandle(snapshot)
        while pending:
            new = children_by_parent.get(pending.pop(), set()) - roots - found
            found.update(new)
            pending.extend(new)
        return found

    try:
        result = subprocess.run(  # noqa: S603 - fixed system process-list command
            ["ps", "-Ao", "pid=,ppid="],
            check=False,
            capture_output=True,
            text=True,
            timeout=1,
        )
    except (OSError, subprocess.TimeoutExpired):
        return found
    children_by_parent: dict[int, set[int]] = {}
    for line in result.stdout.splitlines():
        try:
            pid, parent = map(int, line.split())
        except ValueError:
            continue
        children_by_parent.setdefault(parent, set()).add(pid)
    while pending:
        new = children_by_parent.get(pending.pop(), set()) - roots - found
        found.update(new)
        pending.extend(new)
    return found


def _kill_browser_tree(process: subprocess.Popen, tracked: set[int] | None = None) -> None:
    descendants = set(tracked or ())
    if os.name == "nt":  # pragma: no cover - exercised on Windows CI
        descendants.update(_descendant_processes({process.pid, *descendants}))
        for pid in (process.pid, *descendants):
            try:
                subprocess.run(  # noqa: S603 - fixed system process-tree termination command
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
            except (OSError, subprocess.TimeoutExpired):
                continue
        try:
            process.kill()
        except OSError:
            pass
    elif os.name == "posix":
        if sys.platform.startswith("linux") and process.poll() is None:
            try:
                process.terminate()
                process.wait(timeout=0.75)
                return
            except (OSError, subprocess.TimeoutExpired):
                pass
        descendants.update(_descendant_processes({process.pid, *descendants}))
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError:
            pass
        own_group = os.getpgrp()
        for _ in range(2):
            descendants.update(_descendant_processes({process.pid, *descendants}))
            groups: set[int] = set()
            for pid in descendants:
                try:
                    group = os.getpgid(pid)
                except OSError:
                    continue
                if group != own_group:
                    groups.add(group)
            for group in groups:
                try:
                    os.killpg(group, signal.SIGKILL)
                except OSError:
                    pass
        for pid in descendants:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    else:  # pragma: no cover - supported subprocess platforms are POSIX and Windows
        try:
            process.kill()
        except OSError:
            pass
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:  # pragma: no cover - SIGKILL is immediate on supported POSIX hosts
        pass


def _write_browser_message(process: subprocess.Popen, message: dict) -> None:
    if process.stdin is None:
        raise RuntimeError("browser worker control pipe is unavailable")
    process.stdin.write(json.dumps(message, separators=(",", ":")).encode() + b"\n")
    process.stdin.flush()


def _serve_browser_fetch(
    message: dict,
    *,
    root: Path,
    resolver,
    fetcher,
    deadline: float,
    budget: _CardByteBudget,
) -> dict:  # noqa: ANN001
    request_id = message.get("id")
    try:
        if not sys.platform.startswith("linux"):
            raise RuntimeError(NETWORK_CAPTURE_LINUX_ERROR)
        if not isinstance(request_id, int) or request_id < 0:
            raise TypeError("browser request id is invalid")
        headers = message.get("headers", {})
        if not isinstance(headers, dict):
            raise TypeError("browser request headers are not a mapping")
        encoded_body = message.get("body")
        body = None if encoded_body is None else base64.b64decode(str(encoded_body), validate=True)
        if body is not None and len(body) > MAX_RESPONSE_BYTES:
            raise ValueError("browser request body exceeds the byte limit")
        response = _fetch_browser_request(
            str(message.get("url", "")),
            method=str(message.get("method", "GET")),
            headers=headers,
            body=body,
            resolver=resolver,
            fetcher=fetcher,
            clock=time.monotonic,
            card_deadline=deadline,
            budget=budget,
        )
        content_encoding = next(
            (value for name, value in response.headers.items() if str(name).casefold() == "content-encoding"), ""
        )
        if content_encoding and str(content_encoding).strip().casefold() != "identity":
            raise ValueError("unsupported response content encoding")
        body_path = root / f"response-{request_id}.body"
        body_path.write_bytes(_strip_resource_hints(response.body, response.headers))
        _remaining_seconds(deadline, time.monotonic)
        return {
            "type": "fetch_response",
            "id": request_id,
            "ok": True,
            "status": response.status,
            "headers": _sanitize_response_headers(response.headers),
            "body": str(body_path),
        }
    except Exception as error:  # noqa: BLE001 - only fixed-vocabulary failures cross the process boundary
        return {
            "type": "fetch_response",
            "id": request_id,
            "ok": False,
            "error_kind": "value" if isinstance(error, (TypeError, ValueError)) else "runtime",
            "error": safe_error(error),
        }


def _run_browser(request: dict, timeout_ms: int, *, resolver=None, fetcher=None) -> dict:  # noqa: ANN001
    """Run one browser operation in a killable process group and serve its HTTP requests."""
    timeout_ms = min(max(int(timeout_ms), 1), int(MAX_CARD_SECONDS * 1000))
    deadline = time.monotonic() + timeout_ms / 1000
    fetch = fetcher or _fetch_once
    budget = _CardByteBudget(MAX_CARD_BYTES)
    with tempfile.TemporaryDirectory(prefix="rushes-card-browser-") as folder:
        root = Path(folder)
        request_path = root / "request.json"
        result_path = root / "result.json"
        request_path.write_text(json.dumps(request))
        module = "rushes.cards_supervisor" if sys.platform.startswith("linux") else "rushes.cards_browser"
        process = subprocess.Popen(  # noqa: S603 - fixed interpreter and package-owned worker module
            [sys.executable, "-m", module, str(request_path), str(result_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=os.name == "posix",
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0,
        )
        selector = None
        tracked: set[int] = set()
        try:
            selector = selectors.DefaultSelector()
            if process.stdout is None:
                raise RuntimeError("browser worker response pipe is unavailable")
            selector.register(process.stdout, selectors.EVENT_READ)
            while process.poll() is None:
                if not sys.platform.startswith("linux"):
                    tracked.update(_descendant_processes({process.pid, *tracked}))
                remaining = _remaining_seconds(deadline, time.monotonic)
                events = selector.select(remaining if sys.platform.startswith("linux") else min(remaining, 0.1))
                if not events:
                    if process.poll() is None and time.monotonic() >= deadline:
                        raise TimeoutError("source card browser deadline exceeded")
                    continue
                line = process.stdout.readline()
                if not line:
                    try:
                        process.wait(timeout=_remaining_seconds(deadline, time.monotonic))
                    except subprocess.TimeoutExpired:
                        raise TimeoutError("source card browser deadline exceeded") from None
                    break
                message = json.loads(line)
                if not isinstance(message, dict) or message.get("type") != "fetch":
                    raise RuntimeError("browser worker sent an invalid request")
                response = _serve_browser_fetch(
                    message,
                    root=root,
                    resolver=resolver,
                    fetcher=fetch,
                    deadline=deadline,
                    budget=budget,
                )
                _remaining_seconds(deadline, time.monotonic)
                _write_browser_message(process, response)
            _remaining_seconds(deadline, time.monotonic)
        finally:
            _kill_browser_tree(process, tracked)
            if selector is not None:
                selector.close()
            for pipe in (process.stdin, process.stdout):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
        if process.returncode or not result_path.is_file():
            raise RuntimeError("source card browser worker failed")
        result = json.loads(result_path.read_text())
        if not isinstance(result, dict) or not result.get("ok"):
            if isinstance(result, dict) and result.get("error") == UNSUPPORTED_PLAYWRIGHT_ERROR:
                raise BrowserUnavailableError(UNSUPPORTED_PLAYWRIGHT_ERROR)
            if isinstance(result, dict) and result.get("playwright_error"):
                raise BrowserUnavailableError("source card browser worker failed")
            detail = (
                result.get("error", "source card operation failed")
                if isinstance(result, dict)
                else "source card operation failed"
            )
            if isinstance(result, dict) and result.get("error_kind") == "value":
                raise ValueError(detail)
            raise RuntimeError(detail)
        value = result.get("value")
        if not isinstance(value, dict):
            raise RuntimeError("source card browser worker returned an invalid result")
        return value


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
                "operation": "capture_local",
                "html": str(source),
                "image": str(tmp),
                "phrase": phrase,
                "timeout_ms": timeout_ms,
            },
            timeout_ms,
        )
    except TimeoutError:
        tmp.unlink(missing_ok=True)
        raise TimeoutError("local HTML capture deadline exceeded") from None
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


def capture_page(
    url: str,
    phrase: str,
    *,
    day: str | None = None,
    root: Path | None = None,
    timeout_ms: int = 15000,
    resolver=None,  # noqa: ANN001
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
    if not sys.platform.startswith("linux"):
        raise RuntimeError(NETWORK_CAPTURE_LINUX_ERROR)

    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "page.part.png"
    browser_timeout_ms = min(max(int(timeout_ms), 1), int(MAX_CARD_SECONDS * 1000))
    tmp.unlink(missing_ok=True)
    try:
        result = _run_browser(
            {
                "operation": "capture",
                "url": target,
                "phrase": phrase,
                "image": str(tmp),
                "timeout_ms": browser_timeout_ms,
            },
            browser_timeout_ms,
            resolver=resolver,
        )
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    if not tmp.is_file():
        raise RuntimeError("source card browser worker did not create a capture")
    tmp.replace(image)
    with Image.open(image) as im:
        width, height = im.size
    got = {
        "url": target,
        "date_key": today,
        "width": width,
        "height": height,
        "phrase": phrase,
        "boxes": result.get("boxes", []),
        "metadata": result.get("metadata", {}),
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
