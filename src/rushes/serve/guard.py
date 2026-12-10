"""The guard of ``rushes serve``: which address it may bind, the session token, the Host / Origin check (DNS
rebinding) and path confinement under ``--root``. Standard library only, so it is tested without the extra."""

from __future__ import annotations

import hmac
import ipaddress
import os
import re
import stat
from pathlib import Path

from ..contract import RushesError

TOKEN_BYTES = 32  # secrets.token_urlsafe(TOKEN_BYTES)
COOKIE = "rushes_t"  # the cookie is named per port: cookie_name(port). Browsers ignore ports when they send cookies


def cookie_name(port: int) -> str:
    """``rushes_t_<port>``: a token cookie never reaches another service on the same host, and two servers on one
    machine do not overwrite each other's cookie."""
    return f"{COOKIE}_{port}"


# A take, profile, stage or file name: one segment, no leading dot or underscore (no `..`, no `_rushes`).
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_NAME_SPACES = re.compile(r"[A-Za-z0-9][A-Za-z0-9._ -]{0,127}")

# Bind targets besides loopback: private LAN ranges only (RFC 1918, IPv6 unique local). Link-local fe80::/10 is left
# out: a browser cannot use its zone id in a URL.
LAN_NETS = [ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")]


class Refused(Exception):
    """A path that is not a safe name or leaves its base. Routes answer 404: nothing about the outside is revealed."""


def check_bind(addr: str) -> str:
    """Return ``addr`` when ``rushes serve`` may bind it: loopback, or a private LAN address. 0.0.0.0 and :: are refused
    (they would also listen on any public interface the machine has or gets later); so are names and public addresses."""
    fix = "omit --host (127.0.0.1), or pass this machine's private LAN address (10.x, 172.16-31.x, 192.168.x, fc00::/7)"
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        raise RushesError("usage", f"--host {addr!r} is not an IP address; names are refused", fix=fix) from None
    if ip.is_unspecified:
        raise RushesError("usage", f"--host {addr} would listen on every interface; refused", fix=fix)
    if ip.is_loopback or any(ip.version == n.version and ip in n for n in LAN_NETS):
        return addr
    raise RushesError("usage", f"--host {addr} is not a loopback or private LAN address; refused", fix=fix)


def is_lan(addr: str) -> bool:
    return not ipaddress.ip_address(addr).is_loopback


def _hostport(host: str, port: int) -> str:
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def allowed_hosts(bind: str, port: int) -> frozenset[str]:
    """The Host header values the server answers: the bound address with its port, plus localhost on loopback."""
    hosts = {_hostport(bind.lower(), port)}
    if ipaddress.ip_address(bind).is_loopback:
        hosts.add(f"localhost:{port}")
    return frozenset(hosts)


def check_host(host: str | None, hosts: frozenset[str]) -> bool:
    return bool(host) and host.lower() in hosts


def check_origin(origin: str | None, hosts: frozenset[str]) -> bool:
    """No Origin (a non-browser client, a plain navigation) passes; else it must be the server's own origin."""
    if origin is None:
        return True
    return origin.lower() in {f"http://{h}" for h in hosts}


def token_ok(given: str | None, token: str) -> bool:
    return bool(given) and hmac.compare_digest(given.encode(), token.encode())


def safe_name(s: str, *, spaces: bool = False) -> bool:
    return isinstance(s, str) and (_NAME_SPACES if spaces else _NAME).fullmatch(s) is not None


def confine(base: Path, *parts: str) -> Path:
    """``base / parts`` resolved (symlinks followed), when every part is relative, has no empty, ``.`` or ``..``
    segment, no backslash or NUL, and the result stays inside the resolved base. Raises ``Refused`` otherwise. Parts
    may hold ``/`` (a relative path). The result need not exist."""
    root = Path(os.path.realpath(base))
    segs: list[str] = []
    for part in parts:
        if not isinstance(part, str) or not part or "\\" in part or "\x00" in part or part.startswith("/"):
            raise Refused(part)
        for seg in part.split("/"):
            if seg in ("", ".", ".."):
                raise Refused(part)
            segs.append(seg)
    p = Path(os.path.realpath(root.joinpath(*segs)))
    if p != root and not p.is_relative_to(root):
        raise Refused("/".join(segs))
    return p


_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_AT = bool(_NOFOLLOW and _DIRECTORY and os.open in os.supports_dir_fd)  # openat-style walks (POSIX)


def _segs(rel: str) -> list[str]:
    if not isinstance(rel, str) or not rel or "\\" in rel or "\x00" in rel or rel.startswith("/"):
        raise Refused(rel)
    segs = rel.split("/")
    if any(s in ("", ".", "..") for s in segs):
        raise Refused(rel)
    return segs


def _open_dir_beneath(base: Path, segs: list[str]) -> int:
    """A descriptor of the folder ``base/segs``, each part opened from its parent's descriptor without following a
    link. ``base`` itself is resolved (it is confined by the caller)."""
    fd = os.open(os.path.realpath(base), os.O_RDONLY | _DIRECTORY)
    try:
        for seg in segs:
            nfd = os.open(seg, os.O_RDONLY | _DIRECTORY | _NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = nfd
    except OSError:
        os.close(fd)
        raise
    return fd


def _no_links(base: Path, segs: list[str]) -> Path:
    """Without openat (Windows): ``base/segs`` when no part of it is a link (checked with lstat; racy, best effort)."""
    p = Path(os.path.realpath(base))
    for seg in segs:
        p = p / seg
        if os.path.islink(p):
            raise Refused("/".join(segs))
    return p


def _open_checked(base: Path, segs: list[str]) -> int:
    """Without openat (Windows): open by path, then check AFTER the open that no part is a link and that the path
    still names the very file opened (same device and file id), so a swap before or after the open is refused."""
    p = _no_links(base, segs)
    fd = os.open(p, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    try:
        _no_links(base, segs)
        a, b = os.fstat(fd), os.lstat(p)
        if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino) or not stat.S_ISREG(b.st_mode):
            raise OSError("changed while opened")
    except (OSError, Refused):
        os.close(fd)
        raise OSError("refused") from None
    return fd


def open_beneath(base: Path, rel: str) -> int:
    """Open the regular file ``base/rel`` for reading and return the descriptor. No part of ``rel`` may be a link
    (each is opened from its parent's descriptor with O_NOFOLLOW, so a part swapped for a link after any check is not
    followed either), and the file must be a regular file. Serve what this descriptor holds, never the path again.
    Raises ``Refused`` (answered 404) otherwise, or when it is missing."""
    segs = _segs(rel)
    try:
        if _AT:
            dfd = _open_dir_beneath(base, segs[:-1])
            try:
                fd = os.open(segs[-1], os.O_RDONLY | _NOFOLLOW | _NONBLOCK, dir_fd=dfd)
            finally:
                os.close(dfd)
        else:
            fd = _open_checked(base, segs)
    except OSError:
        raise Refused(rel) from None
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise Refused(rel)
    return fd


def files_beneath(base: Path, rel: str) -> list[tuple[str, os.stat_result]]:
    """The regular files directly in the folder ``base/rel`` (no part of ``rel`` a link), links and folders left
    out, sorted by name. Empty when the folder is missing or reached through a link."""
    segs = _segs(rel)
    try:
        if _AT and os.scandir in os.supports_fd:
            fd = _open_dir_beneath(base, segs)
            try:
                with os.scandir(fd) as it:
                    found = [(e.name, e.stat(follow_symlinks=False)) for e in it if e.is_file(follow_symlinks=False)]
            finally:
                os.close(fd)
        else:
            d = _no_links(base, segs)
            found = [(e.name, e.stat(follow_symlinks=False)) for e in os.scandir(d) if e.is_file(follow_symlinks=False)]
    except (OSError, Refused):
        return []
    return sorted(found)


def fd_path(fd: int) -> str | None:
    """A path that opens the same open file as ``fd`` (Linux /proc/self/fd, BSD and macOS /dev/fd), or None."""
    for p in (f"/proc/self/fd/{fd}", f"/dev/fd/{fd}"):
        if os.path.exists(p):
            return p
    return None
