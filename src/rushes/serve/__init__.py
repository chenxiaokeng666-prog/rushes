"""``rushes serve``: the local API and web UI (v0.3 D2). Needs the ``serve`` extra (``pip install 'rushes[serve]'``).

Binds 127.0.0.1 (or, opt-in, a private LAN address), requires a per-process session token on every request, checks
Host and Origin, confines every path under ``--root``, and makes no network call. See docs/reference/serve.md.
"""

from __future__ import annotations

import json
import os
import secrets
import socket
import sys
from pathlib import Path

from ..contract import RushesError
from .guard import TOKEN_BYTES, allowed_hosts, check_bind, is_lan

TAURI_ORIGINS = ("tauri://localhost", "http://tauri.localhost", "https://tauri.localhost")


def ui_dir(given: str | None) -> Path | None:
    """The built web UI: --ui, else $RUSHES_UI_DIR, else the packaged rushes/data/ui, else a source checkout's
    ui/dist. None means the placeholder page."""
    here = Path(__file__).resolve()
    for c in (given, os.environ.get("RUSHES_UI_DIR"), here.parents[1] / "data" / "ui", here.parents[3] / "ui" / "dist"):
        if c and (Path(c) / "index.html").is_file():
            return Path(c).resolve()
    if given:
        raise RushesError("usage", f"--ui {given}: no index.html there", fix="build the UI (ui/: npm run build) and pass ui/dist")
    return None


def _need_extra() -> None:
    try:
        import starlette  # noqa: F401, PLC0415
        import uvicorn  # noqa: F401, PLC0415
    except ImportError:
        raise RushesError(
            "missing_tool", "rushes serve needs the serve extra", fix="pip install 'rushes[serve]' (or uv sync --extra serve)"
        ) from None


def _qr(url: str) -> None:
    try:
        import segno  # noqa: PLC0415 (BSD-3-Clause; optional)
    except ImportError:
        return
    segno.make(url, error="l").terminal(out=sys.stderr, compact=True)


def serve(args) -> int:  # noqa: ANN001
    _need_extra()
    import uvicorn  # noqa: PLC0415

    from .app import Config, build_app  # noqa: PLC0415

    host = check_bind(args.host)
    root = Path(args.root).resolve()
    if not root.is_dir():
        raise RushesError("usage", f"--root {root} is not a folder", fix="pass the folder that holds your take folders")
    for o in args.allow_origin:
        if o not in TAURI_ORIGINS:
            raise RushesError(
                "usage", f"--allow-origin {o} refused", fix=f"only the desktop shell's origins: {', '.join(TAURI_ORIGINS)}"
            )
    if not 0 <= args.port <= 65535:
        raise RushesError("usage", f"--port {args.port}", fix="0 (a free port) or 1-65535")
    fam = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(fam, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((host, args.port))
    except OSError as e:
        raise RushesError("usage", f"cannot bind {host}:{args.port} ({e.strerror})", fix="pick another --port, or 0") from None
    sock.listen(64)
    port = sock.getsockname()[1]
    token = secrets.token_urlsafe(TOKEN_BYTES)
    hp = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    url = f"http://{hp}/?t={token}"
    cfg = Config(
        root=root,
        token=token,
        hosts=allowed_hosts(host, port),
        allow_origins=tuple(args.allow_origin),
        ui_dir=ui_dir(args.ui),
        profile_paths=tuple(str(Path(p).resolve()) for p in args.profile_path),
    )
    app = build_app(cfg)
    lan = is_lan(host)
    ready = {"url": url, "token": token, "port": port, "host": host, "root": str(root), "pid": os.getpid(), "lan": lan}
    sys.stdout.write(json.dumps(ready) + "\n")
    sys.stdout.flush()
    print(f"rushes serve: {url}", file=sys.stderr)
    if lan:
        print(
            "WARNING: rushes serve is listening on your local network. It is for a trusted LAN only: never forward this\n"
            "port or expose it to the internet. Anyone with the URL (it holds the token) can run and read your takes.",
            file=sys.stderr,
        )
        _qr(url)
    if args.open:
        import webbrowser  # noqa: PLC0415

        webbrowser.open(url)
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", ws="websockets-sansio", lifespan="on", proxy_headers=False))
    server.run(sockets=[sock])
    return 0
