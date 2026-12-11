"""The ``rushes serve`` application (Starlette): routes, the guard middleware and the events WebSocket.

Every endpoint that mirrors a CLI command builds that command's argv and answers with ``cli.call``: the envelope
``rushes <cmd> --json`` prints. docs/reference/serve-api.yaml is the spec; docs/reference/serve.md the guide.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import mimetypes
import os
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from http.cookies import SimpleCookie
from pathlib import Path
from urllib.parse import parse_qs, parse_qsl, urlencode

import anyio
from starlette.applications import Starlette
from starlette.requests import ClientDisconnect, Request
from starlette.responses import FileResponse, HTMLResponse, Response
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from ..contract import RushesError, envelope
from ..profiles import ProfileError
from ..setkeys import is_safe_set_key
from . import guard, home, spec
from . import media as media_mod
from .guard import Refused, check_host, check_origin, confine, cookie_name, safe_name, token_ok
from .runs import Runs
from .tokens import TokenReader

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi", ".mts"}
AUDIO_EXT = {".wav", ".flac", ".m4a", ".mp3", ".aac", ".ogg", ".opus"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
# out/ files served as text/plain (never as a page); anything else that is not media is application/octet-stream
TEXT_EXT = {
    ".txt",
    ".srt",
    ".vtt",
    ".ass",
    ".ssa",
    ".md",
    ".csv",
    ".tsv",
    ".edl",
    ".log",
    ".xml",
    ".fcpxml",
    ".otio",
    ".yaml",
    ".yml",
    ".toml",
}
MEDIA_EXT = VIDEO_EXT | {".jpg", ".jpeg", ".png", ".webp", ".gif", ".wav", ".m4a", ".mp3"}
# a take's own files as the source routes serve them (by extension; mimetypes has no or odd types for some)
SOURCE_TYPES = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".avi": "video/x-msvideo",
    ".mts": "video/mp2t",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
}
STATUS = {"usage": 400, "bad_input": 400, "profile_invalid": 400, "locked": 409, "gate_failed": 409, "missing_tool": 503}
DEFAULT_PROFILE = "talking-head"
FOLLOW_POLL_S = 0.15
HEAVY_JOBS = 2
WS_PER_TAKE = 8  # event sockets per take and profile
WS_TOTAL = 32  # event sockets in all
WS_MAX_LINE = 1 << 20  # a partial events line longer than this is dropped (a broken writer must not grow memory)
UPLOAD_RESERVE = 1 << 30  # an upload must leave this much free on the take's disk (507 otherwise)
UPLOADS = 2  # uploads at once per server (429 past that)
UPLOAD_CHUNK = 1 << 20
SAMPLE_TAKE = spec.SAMPLE_TAKE  # POST /api/takes/example copies the bundled sample take to <root>/sample-take
RESERVED_TAKES = {"profiles", "example"}  # <root>/profiles holds root profiles; "example" is the sample route
# The page URL carries ?t=<token>: never leak it in a Referer; no MIME sniffing; no framing by other sites.
# The UI's policy (ui/index.html carries the same one as a meta tag; tests/test_serve_csp.py keeps them equal), plus
# frame-ancestors, which only a header can set. Event sockets are same-origin, so connect-src 'self' covers ws:.
CSP = (
    "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; "
    "style-src 'self' 'unsafe-inline'; font-src 'self'; script-src 'self'; object-src 'none'; base-uri 'none'; "
    "form-action 'none'; frame-ancestors 'none'"
)
SECURITY_HEADERS = (
    (b"referrer-policy", b"no-referrer"),
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"content-security-policy", CSP.encode()),
)


def select_status_profile(take: str, take_dir: Path, runs: Runs, requested: str | None) -> str:
    """Requested profile, else the newest live run, newest safe run folder, or the default profile."""
    if requested:
        return requested
    if live := runs.live_for_take(take):
        return live.profile
    try:
        rr = confine(take_dir, "_rushes")
    except Refused:
        rr = None
    candidates: list[tuple[int, str]] = []
    if rr is not None and rr.is_dir():
        for entry in rr.iterdir():
            try:
                run = confine(rr, entry.name) if safe_name(entry.name) and "." not in entry.name else None
                if run is not None and run.is_dir():
                    candidates.append((run.stat().st_mtime_ns, entry.name))
            except (OSError, Refused):
                continue
    held = [candidate for candidate in candidates if runs.lock_held(candidate[1], take)]
    return max(held or candidates)[1] if candidates else DEFAULT_PROFILE


@dataclass
class Config:
    root: Path
    token: str
    hosts: frozenset[str]
    token_file: Path | None = None
    port: int = 0
    ui_dir: Path | None = None
    profile_paths: tuple[str, ...] = ()
    runs: Runs | None = field(default=None)
    upload_max: int = 64 * 1024**3  # bytes per uploaded file (413 past it)


def _json(env: dict, status: int | None = None) -> Response:
    if status is None:
        status = 200 if env["ok"] else STATUS.get((env.get("error") or {}).get("kind"), 500)
    body = json.dumps(env, default=str)
    return Response(body, status_code=status, media_type="application/json")


def _err(command: str, kind: str, message: str, fix: str, status: int | None = None) -> Response:
    # ``not_found`` is an HTTP API classification, not a CLI error kind/exit status.
    error = RushesError("usage" if kind == "not_found" else kind, message, fix=fix)
    error.envelope_kind = kind
    return _json(envelope(command, False, {}, error), status)


def _ok(command: str, data: object, status: int = 200) -> Response:
    return _json(envelope(command, True, data), status)  # type: ignore[arg-type]


class _Answer(Exception):
    """An error envelope with an HTTP status of its own (411, 413, 429, 507, a 400 / 409 from a write)."""

    def __init__(self, status: int, kind: str, message: str, fix: str):
        self.status, self.kind, self.message, self.fix = status, kind, message, fix


class _NotFound(Exception):
    """404. ``what`` names the missing thing (``not found: take x``); ``plain`` messages are whole sentences already
    (a media file's "no master yet") and go out as they are."""

    def __init__(self, what: str, fix: str = "list takes with GET /api/takes", plain: bool = False, kind: str = "usage"):
        self.what, self.fix, self.plain, self.kind = what, fix, plain, kind


# ------------------------------------------------------------------------------------------------ guard middleware


class Guard:
    """Host (DNS rebinding), Origin and token on every HTTP request and WebSocket handshake, before any route."""

    def __init__(self, app, cfg: Config):  # noqa: ANN001
        self.app, self.cfg = app, cfg
        self.token_reader = TokenReader(cfg.token, cfg.token_file)

    async def __call__(self, scope, receive, send):  # noqa: ANN001
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
        if not check_host(headers.get("host"), self.cfg.hosts):
            return await self._refuse(scope, receive, send, 421, "the Host header is not this server's address")
        origin = headers.get("origin")
        if not check_origin(origin, self.cfg.hosts):  # same origin only: no CORS for anyone
            return await self._refuse(scope, receive, send, 403, f"Origin {origin} is not allowed")
        given_q = (query.get("t") or [None])[0]
        auth = headers.get("authorization", "")
        given_h = auth[7:].strip() if auth.lower().startswith("bearer ") else None
        name = cookie_name(self.cfg.port)
        given_c = None
        if "cookie" in headers:
            c = SimpleCookie()
            try:
                c.load(headers["cookie"])
                given_c = c[name].value if name in c else None
            except Exception:  # noqa: BLE001 (a malformed cookie header is no token)
                given_c = None
        token = self.token_reader.current()
        if not any(token_ok(g, token) for g in (given_h, given_q, given_c)):
            return await self._refuse(scope, receive, send, 401, "missing or wrong session token")
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        method = scope["method"]
        empty = headers.get("content-length") in (None, "0") and "transfer-encoding" not in headers
        control = empty and "/api/runs/" in scope["path"] and scope["path"].rsplit("/", 1)[-1] in {"cancel", "pause", "resume"}
        if method == "POST" and not _is_json(headers.get("content-type")) and not control:
            return await self._refuse(scope, receive, send, 415, "a POST must have Content-Type: application/json")
        add = list(SECURITY_HEADERS)
        if token_ok(given_q, token) and not token_ok(given_c, token):
            add.append((b"set-cookie", f"{name}={token}; Path=/; HttpOnly; SameSite=Lax".encode()))
        if token_ok(given_q, token) and method == "GET" and _navigation(headers):
            # a page load with ?t=: set the cookie and send the browser to the same URL without the token, so it never
            # sits in the address bar, the history or a bookmark
            rest = urlencode(
                [
                    (k, v)
                    for k, v in parse_qsl(scope.get("query_string", b"").decode("latin-1"), keep_blank_values=True)
                    if k != "t"
                ]
            )
            loc = scope.get("root_path", "") + scope["path"] + (f"?{rest}" if rest else "")
            resp = Response(status_code=303, headers={"location": loc, "cache-control": "no-store"})
            resp.raw_headers.extend(add)
            return await resp(scope, receive, send)

        async def send_with(msg):  # noqa: ANN001
            if msg["type"] == "http.response.start":
                msg = dict(msg, headers=[*msg.get("headers", []), *add])
            await send(msg)

        return await self.app(scope, receive, send_with)

    async def _refuse(self, scope, receive, send, status: int, message: str):  # noqa: ANN001
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return None
        fix = {
            401: "open the URL the server printed (it carries ?t=<token>), or send Authorization: Bearer <token>",
            421: "use the address the server printed (127.0.0.1 or its LAN address, with the port)",
            403: "load the UI from the server's own address",
            415: "send a JSON body with Content-Type: application/json (an empty object {} is fine)",
        }[status]
        resp = _err("serve", "usage", message, fix, status)
        await resp(scope, receive, send)
        return None


# ------------------------------------------------------------------------------------------------ the app


def build_app(cfg: Config) -> Starlette:
    root = Path(os.path.realpath(cfg.root))
    runs = cfg.runs or Runs(root)
    cfg.runs = runs
    heavy = anyio.Semaphore(HEAVY_JOBS)  # ffmpeg work on GET (before / after, peaks): never more than this at once
    sockets: dict[Path, int] = {}  # open event sockets per run folder

    def take_dir(take: str) -> Path:
        if not safe_name(take, spaces=True):
            raise _NotFound(f"take {take!r}")
        try:
            p = confine(root, take)
        except Refused:
            raise _NotFound(f"take {take!r}") from None
        if not p.is_dir():
            raise _NotFound(f"take {take!r}")
        return p

    def profile_of(value: str | None) -> str:
        prof = value or DEFAULT_PROFILE
        if not safe_name(prof) or "." in prof:
            raise RushesError(
                "usage",
                f"profile {prof!r} is not a profile name",
                fix="pass a name: GET /api/contract lists none; see `rushes profile list`",
            )
        return prof

    def profile_flags() -> list[str]:
        dirs = [*cfg.profile_paths, *([str(root / "profiles")] if (root / "profiles").is_dir() else [])]
        return [x for d in dirs for x in ("--profile-path", d)]

    def run_dir(take: str, prof: str) -> tuple[Path, Path]:
        t = take_dir(take)
        try:
            return t, confine(t, "_rushes", prof)
        except Refused:
            raise _NotFound(f"run folder of {take}/{prof}") from None

    def in_run(run: Path, rel: str, fix: str = "") -> Path:
        """A file of the run folder, symlinks resolved: a link that leaves the run folder is 404, like a missing file."""
        try:
            return confine(run, rel)
        except Refused:
            raise _NotFound(rel, fix or "list takes with GET /api/takes") from None

    def rerun_cmd(take: str, prof: str) -> str:
        return f"rushes run {take} --profile {prof}"

    async def cli(argv: list[str]) -> Response:
        from ..cli import call  # noqa: PLC0415

        env, _rc = await anyio.to_thread.run_sync(call, argv)
        return _json(env)

    def handle(command: str):  # noqa: ANN202
        """Turn guard / usage exceptions of a handler into envelopes."""

        def deco(fn):  # noqa: ANN001, ANN202
            async def wrapped(request: Request) -> Response:
                try:
                    return await fn(request)
                except _NotFound as e:
                    return _err(command, e.kind, e.what if e.plain else f"not found: {e.what}", e.fix, 404)
                except _Answer as e:
                    return _err(command, e.kind, e.message, e.fix, e.status)
                except RushesError as e:
                    return _json(envelope(command, False, {}, e))
                except ProfileError as e:  # as `rushes` reports it (cli._as_error)
                    fix = "run `rushes profile validate <name>` or `rushes profile explain <name>`"
                    return _json(envelope(command, False, {}, RushesError("profile_invalid", str(e), fix=fix)))
                except NotImplementedError as e:
                    return _err(command, "usage", str(e), "not available on this platform", 501)

            return wrapped

        return deco

    # -------------------------------------------------------------------------------- mirrors of CLI commands

    @handle("contract")
    async def contract_ep(request: Request) -> Response:
        from ..cli import call  # noqa: PLC0415

        env, _rc = await anyio.to_thread.run_sync(call, ["contract"])
        if env["ok"]:  # the one per-request flag: the file manager opens on the serve host, so only for a local client
            env["data"]["serve"]["capabilities"]["open_folder"] = _loopback(request)
        return _json(env)

    @handle("profile questions")
    async def profile_questions_ep(request: Request) -> Response:
        from ..profile_builder import questions  # noqa: PLC0415

        return _ok("profile questions", questions())

    @handle("profile draft")
    async def profile_draft_ep(request: Request) -> Response:
        from ..profile_builder import ProfileBuilderError, build_profile  # noqa: PLC0415

        body = await _body(request)
        answers = body.get("answers", body)
        try:
            text = build_profile(answers)
        except ProfileBuilderError as e:
            return _ok("profile draft", {"toml": None, "errors": [str(e)]})
        return _ok("profile draft", {"toml": text, "errors": []})

    @handle("profile save")
    async def profile_save_ep(request: Request) -> Response:
        from ..profile_builder import ProfileBuilderError, ProfileExistsError, save_profile  # noqa: PLC0415

        body = await _body(request)
        if "answers" in body:
            unknown = sorted(set(body) - {"answers", "overwrite"})
            if unknown:
                raise RushesError("usage", f"unknown profile save field {unknown[0]!r}", fix="send answers and overwrite only")
        answers = body.get("answers", body)
        overwrite = body.get("overwrite", False)
        if not isinstance(overwrite, bool):
            raise RushesError("usage", "overwrite must be true or false", fix='send "overwrite": true or false')
        if answers is body and "overwrite" in answers:
            answers = {key: value for key, value in answers.items() if key != "overwrite"}
        try:
            path = save_profile(answers, overwrite=overwrite)
        except ProfileExistsError as e:
            raise RushesError("locked", str(e), fix='send "overwrite": true to replace it') from e
        except ProfileBuilderError as e:
            raise RushesError("usage", str(e), fix="fix the profile answers and preview them again") from e
        return _ok("profile save", {"path": str(path), "name": path.stem})

    @handle("serve open")
    async def open_ep(request: Request) -> Response:
        if not _loopback(request):  # nothing about the serve host's folders goes to another machine
            return _err("serve open", "usage", "folders open only for a client on the serve host", "open the folder there", 403)
        take = request.path_params["take"]
        body = await _body(request)
        prof = profile_of(body.get("profile"))
        what = body.get("what") or "out"
        if what not in ("take", "run", "out"):
            raise RushesError("usage", f"what {what!r}", fix='"what": "out", "run" or "take"')
        if what == "take":  # confine only the folder asked for
            target = take_dir(take)
        else:
            _, run = run_dir(take, prof)
            target = (
                run if what == "run" else in_run(run, "out", f"{rerun_cmd(take, prof)} (the folder is made by the first run)")
            )
        if not target.is_dir():
            raise _NotFound(str(target), f"{rerun_cmd(take, prof)} (the folder is made by the first run)")
        try:
            launch_folder(target)
        except FileNotFoundError as e:
            raise RushesError(
                "missing_tool",
                f"no file manager opener ({e.filename or 'xdg-open'})",
                fix="install xdg-utils, or open the path by hand",
            ) from None
        return _ok("serve open", {"path": str(target)})

    @handle("status")
    async def status_ep(request: Request) -> Response:
        take = request.path_params["take"]
        t = take_dir(take)
        prof = profile_of(select_status_profile(take, t, runs, request.query_params.get("profile")))
        return await cli(["status", str(t), "--profile", prof, *profile_flags()])

    @handle("review-pack")
    async def review_pack_ep(request: Request) -> Response:
        t = take_dir(request.path_params["take"])
        return await cli(["review-pack", str(t), "--profile", profile_of(request.query_params.get("profile")), *profile_flags()])

    @handle("signoff status")
    async def signoff_status_ep(request: Request) -> Response:
        t = take_dir(request.path_params["take"])
        return await cli(
            ["signoff", "status", str(t), "--profile", profile_of(request.query_params.get("profile")), *profile_flags()]
        )

    @handle("signoff")
    async def signoff_ep(request: Request) -> Response:
        group = request.path_params["group"]
        if group not in ("cut", "look", "package"):
            raise _NotFound(f"sign-off group {group!r}", "use cut, look or package")
        t = take_dir(request.path_params["take"])
        body = await _body(request)
        argv = [
            "signoff",
            group,
            str(t),
            "--profile",
            profile_of(body.get("profile") or request.query_params.get("profile")),
            *profile_flags(),
        ]
        for k in ("note", "sample"):
            if body.get(k) is not None:
                argv.append(f"--{k}={_text(body[k], k)}")  # one token: a value starting with - stays a value
        return await cli(argv)

    def profile_dirs() -> list[str]:
        return [*cfg.profile_paths, *([str(root / "profiles")] if (root / "profiles").is_dir() else [])]

    @handle("feedback show")
    async def feedback_get_ep(request: Request) -> Response:
        t = take_dir(request.path_params["take"])
        return await cli(
            ["feedback", "show", str(t), "--profile", profile_of(request.query_params.get("profile")), *profile_flags()]
        )

    @handle("feedback save")
    async def feedback_post_ep(request: Request) -> Response:
        """The studio's feedback, checked and written as <take>/feedback.json: the code of `rushes feedback save`
        (the body is the file; nothing is applied)."""
        from .. import feedback  # noqa: PLC0415
        from ..profiles import load  # noqa: PLC0415

        take = request.path_params["take"]
        t = take_dir(take)
        prof = profile_of(request.query_params.get("profile"))
        _, run = run_dir(take, prof)
        doc = _parse(await _bounded_body(request, feedback.MAX_BYTES, "the feedback body"))

        def save() -> dict:
            return feedback.save(t, run, doc, load(prof, profile_dirs(), None, None))

        return _ok("feedback save", await anyio.to_thread.run_sync(save))

    @handle("feedback apply")
    async def feedback_apply_ep(request: Request) -> Response:
        take = request.path_params["take"]
        t = take_dir(take)
        body = await _body(request)
        prof = profile_of(request.query_params.get("profile") or body.get("profile"))
        _, run = run_dir(take, prof)
        argv = ["feedback", "apply", str(t), "--profile", prof]
        if body.get("force") is True:
            argv.append("--force")
        if body.get("dry_run") is True:
            argv.append("--dry-run")
        # edits.json is the take's: a run of any profile this server accepted holds it from the moment it is
        # registered (before its process takes its locks), and no run of the take starts while apply holds it
        with runs.hold(take):
            return await cli([*argv, *profile_flags()])

    # -------------------------------------------------------------------------------- outputs and frame history

    @handle("serve outputs")
    async def outputs_ep(request: Request) -> Response:
        take = request.path_params["take"]
        prof = profile_of(request.query_params.get("profile"))
        _, run = run_dir(take, prof)
        files = [  # regular files only: a link (even one inside the run), a folder or an odd name is not listed
            {"path": f"out/{name}", "size": st.st_size, "mtime": round(st.st_mtime, 3), "kind": _kind(name)}
            for name, st in await anyio.to_thread.run_sync(guard.files_beneath, run, "out")
            if safe_name(name)
        ]
        return _ok("serve outputs", {"take": take, "profile": prof, "running": runs.live_for(run) is not None, "files": files})

    @handle("serve media")
    async def file_ep(request: Request) -> Response:
        take, prof, run = _media(request)
        name = request.path_params["name"]
        if not safe_name(name) or name.startswith("."):
            raise _NotFound(f"file {name!r}", "a file name directly under out/")
        headers = {"Cache-Control": "no-store"}
        if request.query_params.get("download"):
            headers["Content-Disposition"] = f'attachment; filename="{name}"'
        return _send_beneath(
            run, f"out/{name}", (f"out/{name} is not there yet", "wait for the stage that writes it"), headers, _media_type(name)
        )

    @handle("serve frames")
    async def frames_ep(request: Request) -> Response:
        take = request.path_params["take"]
        prof = profile_of(request.query_params.get("profile"))
        stage = request.query_params.get("stage") or ""
        if not safe_name(stage):
            raise RushesError("usage", f"stage {stage!r}", fix="?stage=<a stage name>, e.g. matte")
        _, run = run_dir(take, prof)
        ev = in_run(run, "work/events.ndjson", rerun_cmd(take, prof))
        frames = await anyio.to_thread.run_sync(_kept_frames, run, ev, stage)
        return _ok("serve frames", {"stage": stage, "frames": frames})

    @handle("serve media")
    async def kept_frame_ep(request: Request) -> Response:
        take, prof, run = _media(request)
        stage, k = request.path_params["stage"], request.path_params["k"]
        if not safe_name(stage) or not k.isdigit() or len(k) > 6:
            raise _NotFound(f"kept frame {stage}/{k}", "list them with GET /api/takes/{take}/frames?stage=")
        return _send_beneath(
            run,
            f"work/live/{stage}/{int(k)}.jpg",
            (f"kept frame {k} of {stage}", "list them with GET /api/takes/{take}/frames?stage="),
            {"Cache-Control": "no-store"},
            "image/jpeg",
        )

    # -------------------------------------------------------------------------------- runs

    def _run_argv(t: Path, body: dict) -> list[str]:
        from ..pipeline import STAGE_NAMES  # noqa: PLC0415
        from .spec import capabilities  # noqa: PLC0415

        prof = profile_of(body.get("profile"))
        argv = ["run", str(t), "--profile", prof, *profile_flags()]
        for k, flag in (("from", "--from"), ("to", "--to")):
            if body.get(k):
                argv += [flag, _stage(body[k], STAGE_NAMES)]
        if body.get("only"):
            argv += ["--only", *(_stage(s, STAGE_NAMES) for s in _list(body["only"], "only"))]
        for s in _list(body.get("set") or [], "set"):
            if "=" not in s or "\n" in s:
                raise RushesError("usage", f"set entry {s!r} is not KEY=VALUE", fix='"set": ["cut.max_pause=0.6"]')
            key = s.split("=", 1)[0].strip()
            if not is_safe_set_key(key):  # creative keys only: never network, credential, path or plugin keys
                raise RushesError(
                    "usage",
                    f"{key} cannot be set over the API",
                    fix="set it in the profile file, or run rushes run --set on the command line; the API takes the keys in rushes.setkeys.SAFE_SET_KEYS",
                )
            argv.append(f"--set={s}")
        if body.get("force"):
            argv.append("--force")
        if "signoff" in body:  # hands-on: the render waits for sign-off. Only on: off is no_signoff
            if body["signoff"] is not True:
                raise RushesError(
                    "usage", f"signoff {body['signoff']!r}", fix='"signoff": true, or "no_signoff": true to render without'
                )
            if body.get("no_signoff"):
                raise RushesError("usage", "signoff and no_signoff together", fix="send one of them")
            argv.append("--set=review.signoff=true")  # a fixed value, not through the set allowlist
        if body.get("no_signoff"):
            argv.append("--no-signoff")
        tier = body.get("tier") or "full"
        if tier not in ("full", "draft"):
            raise RushesError("usage", f"tier {tier!r}", fix='"tier": "full" or "draft"')
        if tier == "draft":
            from ..cli import build_parser  # noqa: PLC0415

            if not capabilities(build_parser())["draft"]:
                raise NotImplementedError("the draft tier (R1) is not in this build")
            if any(body.get(k) for k in ("from", "to", "only", "no_signoff", "signoff")):
                raise RushesError(
                    "usage",
                    "the draft tier runs its own stage set",
                    fix="drop from, to, only, signoff and no_signoff for a draft",
                )
            argv += ["--tier", "draft"]
            if body.get("height") is not None:
                if body["height"] not in (480, 720):
                    raise RushesError("usage", f"height {body['height']!r}", fix='"height": 480 or 720')
                argv += ["--height", str(body["height"])]
        return argv

    async def _start(request: Request, body: dict) -> Response:
        take = request.path_params["take"]
        t = take_dir(take)
        argv = _run_argv(t, body)
        prof = argv[argv.index("--profile") + 1]
        _, outdir = run_dir(take, prof)
        events = "--tier" not in argv  # the draft tier takes no --events (it runs its own stage set)
        run = await anyio.to_thread.run_sync(runs.start, take, prof, outdir, argv, events)
        return _ok("serve run", run.view(), 202)

    @handle("serve run")
    async def run_ep(request: Request) -> Response:
        return await _start(request, await _body(request))

    @handle("serve run")
    async def rerun_ep(request: Request) -> Response:
        body = await _body(request)
        if not body.get("stage"):
            raise RushesError("usage", "rerun needs a stage", fix='{"profile": "talking-head", "stage": "captions"}')
        return await _start(request, {**body, "only": [body["stage"]], "force": True, "from": None, "to": None, "tier": "full"})

    @handle("serve runs")
    async def runs_ep(request: Request) -> Response:
        return _ok("serve runs", [r.view() for r in runs.list()])

    def _run_of(request: Request):  # noqa: ANN202
        run = runs.get(request.path_params["run_id"])
        if run is None:
            raise _NotFound(f"run {request.path_params['run_id']!r}", "list runs with GET /api/runs", kind="not_found")
        return run

    @handle("serve runs")
    async def run_get_ep(request: Request) -> Response:
        return _ok("serve runs", _run_of(request).view())

    def _control(action: str):  # noqa: ANN202
        @handle(f"serve {action}")
        async def ep(request: Request) -> Response:
            run = _run_of(request)
            getattr(runs, action)(run)
            return _ok(f"serve {action}", run.view())

        return ep

    # -------------------------------------------------------------------------------- serve-only data

    @handle("serve takes")
    async def takes_ep(request: Request) -> Response:
        return _ok("serve takes", await anyio.to_thread.run_sync(_takes, root, runs))

    @handle("serve qa")
    async def qa_ep(request: Request) -> Response:
        take = request.path_params["take"]
        prof = profile_of(request.query_params.get("profile"))
        _, run = run_dir(take, prof)
        p = in_run(run, "out/qa.json", f"{rerun_cmd(take, prof)} --to qa")
        if not p.is_file():
            raise _NotFound("out/qa.json", f"{rerun_cmd(take, prof)} --to qa")
        return _ok("serve qa", json.loads(p.read_text()))

    def ingest_settings(prof: str) -> dict:
        """The profile's [ingest] main / audio globs and audio_track, as a run of this server would read them (the
        defaults when the profile does not load: the waveform is a preview, the run reports profile errors)."""
        from ..profiles import load  # noqa: PLC0415

        try:
            sec = load(prof, profile_dirs(), None, None).section("ingest")
        except Exception:  # noqa: BLE001
            sec = {}
        return {k: sec.get(k) for k in ("main", "audio", "audio_track")}

    @handle("serve data")
    async def data_ep(request: Request) -> Response:
        from . import media  # noqa: PLC0415

        take, name = request.path_params["take"], request.path_params["name"]
        prof = profile_of(request.query_params.get("profile"))
        _, run = run_dir(take, prof)
        if name == "peaks":
            n = _int(request.query_params.get("n"), 2000, 100, 20000, "n")

            def fallback(n: int) -> dict:  # before any master or draft: the take's own audio
                return media.source_peaks(root, take, prof, n, ingest_settings(prof))

            try:
                async with heavy:
                    doc = await anyio.to_thread.run_sync(media.peaks, run, n, rerun_cmd(take, prof), fallback)
                return _ok("serve data", doc)
            except media.NotThere as e:
                raise _NotFound(e.message, e.fix, plain=True) from None
        rel = {"words": "work/words_out.json", "edl": "work/edl.json"}.get(name)
        if rel is None:
            raise _NotFound(f"data {name!r}", "use words, edl or peaks")
        p = in_run(run, rel, f"{rerun_cmd(take, prof)} --to cut")
        if not p.is_file():
            raise _NotFound(rel, f"{rerun_cmd(take, prof)} --to cut")
        return _ok("serve data", json.loads(p.read_text()))

    # -------------------------------------------------------------------------------- media

    def _media(request: Request) -> tuple[str, str, Path]:
        take, prof = request.path_params["take"], request.path_params["profile"]
        profile_of(prof)
        return take, prof, run_dir(take, prof)[1]

    def _file(p: Path, what: str, fix: str, request: Request, no_store: bool = False) -> Response:
        if not p.is_file():
            raise _NotFound(what, fix)
        headers = {"Cache-Control": "no-store"} if no_store else None
        return FileResponse(p, headers=headers)

    @handle("serve media")
    async def master_ep(request: Request) -> Response:
        take, prof, run = _media(request)
        return _file(in_run(run, "out/master.mp4"), "out/master.mp4", rerun_cmd(take, prof), request)

    @handle("serve media")
    async def draft_ep(request: Request) -> Response:
        take, prof, run = _media(request)
        return _file(
            in_run(run, "work/draft/draft.mp4"),
            "work/draft/draft.mp4",
            f"{rerun_cmd(take, prof)} --tier draft (R1: the draft tier)",
            request,
        )

    @handle("serve media")
    async def preview_ep(request: Request) -> Response:
        take, prof, run = _media(request)
        rel = request.path_params["path"]
        try:
            p = confine(run, rel)
        except Refused:
            raise _NotFound(f"preview {rel!r}") from None
        top = p.relative_to(Path(os.path.realpath(run))).parts[:1] if p.is_relative_to(Path(os.path.realpath(run))) else ()
        if top not in (("out",), ("work",)) or p.suffix.lower() not in MEDIA_EXT:
            raise _NotFound(f"preview {rel!r}", "previews are images and videos under out/ or work/")
        return _file(p, f"preview {rel}", rerun_cmd(take, prof), request)

    @handle("serve media")
    async def live_ep(request: Request) -> Response:
        take, prof, run = _media(request)
        stage = request.path_params["stage"]
        if not safe_name(stage):
            raise _NotFound(f"live frame {stage!r}")
        return _file(
            in_run(run, f"work/live/{stage}.jpg"),
            f"live frame of {stage}",
            "start a run; the long stages write one every second or two",
            request,
            no_store=True,
        )

    @handle("serve media")
    async def beforeafter_ep(request: Request) -> Response:
        from . import media  # noqa: PLC0415

        take, prof, run = _media(request)
        stage = request.path_params["stage"]
        at = _float(request.query_params.get("at"), "at")
        view = request.query_params.get("view") or "side"
        if view not in ("side", "before", "after"):
            raise RushesError("usage", f"view {view!r}", fix="view=side, before or after")
        h = _int(request.query_params.get("h"), 360, 120, 1080, "h")
        try:
            async with heavy:
                png = await anyio.to_thread.run_sync(media.before_after, root, run, stage, at, view, h, rerun_cmd(take, prof))
        except media.NotThere as e:
            raise _NotFound(e.message, e.fix, plain=True) from None
        return Response(png, media_type="image/png", headers={"Cache-Control": "no-store"})

    def source_name(request: Request) -> tuple[str, str]:
        """The take and a source file name directly in it (a video or audio extension), else 404."""
        take, name = request.path_params["take"], request.path_params["name"]
        take_dir(take)
        if not safe_name(name, spaces=True) or Path(name).suffix.lower() not in SOURCE_TYPES:
            raise _NotFound(f"source {name!r}", "list the take's files with GET /api/takes/{take}/files")
        return take, name

    @handle("serve media")
    async def source_ep(request: Request) -> Response:
        take, name = source_name(request)
        # one descriptor opened beneath the root without following a link (the take folder or the file): never _rushes
        return _send_beneath(
            root,
            f"{take}/{name}",
            (f"not found: source {name!r}", "list the take's files with GET /api/takes/{take}/files"),
            {"Cache-Control": "private, no-store"},
            SOURCE_TYPES[Path(name).suffix.lower()],
        )

    @handle("serve media")
    async def source_poster_ep(request: Request) -> Response:
        from . import media  # noqa: PLC0415

        take, name = source_name(request)
        raw = request.query_params.get("at")
        at = None if raw in (None, "") else _float(raw, "at")
        if home.is_link(root, take):
            raise _NotFound(f"take {take!r}")
        try:
            async with heavy:
                jpg = await anyio.to_thread.run_sync(media.poster, root, take, name, at)
        except media.NotThere as e:
            raise _NotFound(e.message, e.fix, plain=True) from None
        headers = {"Cache-Control": "private, no-store"}
        if request.method == "HEAD":  # the headers of the GET, no body (the poster is cached for the GET that follows)
            return Response(None, media_type="image/jpeg", headers=headers | {"Content-Length": str(len(jpg))})
        return Response(jpg, media_type="image/jpeg", headers=headers)

    # -------------------------------------------------------------------------------- events

    async def events_ws(ws: WebSocket) -> None:
        try:
            take = ws.path_params["take"]
            prof = profile_of(ws.query_params.get("profile"))
            _, run = run_dir(take, prof)
        except (_NotFound, RushesError):
            await ws.close(code=1008)
            return
        if not run.is_dir():  # never run with this profile: nothing to follow (reconnect after starting a run)
            await ws.close(code=4404)
            return
        if sockets.get(run, 0) >= WS_PER_TAKE or sum(sockets.values()) >= WS_TOTAL:
            await ws.close(code=1013)  # try again later
            return
        sockets[run] = sockets.get(run, 0) + 1
        try:
            await _events_socket(ws, run)
        finally:
            sockets[run] -= 1

    async def _events_socket(ws: WebSocket, run: Path) -> None:
        await ws.accept()
        path = run / "work" / "events.ndjson"
        async with anyio.create_task_group() as tg:

            async def watch() -> None:
                try:
                    while (await ws.receive())["type"] != "websocket.disconnect":
                        pass
                finally:
                    tg.cancel_scope.cancel()

            tg.start_soon(watch)
            try:
                await _follow(ws, path)
            except (WebSocketDisconnect, RuntimeError, OSError):
                pass
            tg.cancel_scope.cancel()

    # -------------------------------------------------------------------------------- new project (home page)

    @handle("profile list")
    async def profiles_ep(request: Request) -> Response:
        from ..profiles import list_profiles  # noqa: PLC0415

        rows = await anyio.to_thread.run_sync(list_profiles, profile_dirs())  # the dirs a run of this server searches
        return _ok("profile list", [{"name": n, "description": str(d or "")} for n, _p, d in rows if n != "base"])

    def new_take_name(name: object) -> str:
        if not home.new_name_ok(name):
            raise RushesError(
                "usage",
                f"{name!r} is not a take folder name",
                fix="letters, digits, spaces, '.', '_' and '-', starting with a letter or digit, up to 128 characters, "
                "not ending in '.' or a space",
            )
        assert isinstance(name, str)
        if name.lower() in RESERVED_TAKES:
            raise RushesError("usage", f"{name!r} is a reserved name", fix="pick another name")
        return name

    @handle("serve take new")
    async def take_new_ep(request: Request) -> Response:
        body = await _small_body(request)
        unknown = sorted(set(body) - {"name", "exist_ok"})
        if unknown:
            raise RushesError("usage", f"unknown field {unknown[0]!r}", fix='send {"name": "...", "exist_ok": false}')
        name = new_take_name(body.get("name"))
        exist_ok = body.get("exist_ok", False)
        if not isinstance(exist_ok, bool):
            raise RushesError("usage", "exist_ok must be true or false", fix='send "exist_ok": true or false')
        try:
            path = confine(root, name)
        except Refused:
            raise RushesError("usage", f"{name!r} is not a take folder name", fix="pick another name") from None
        if home.is_link(root, name):
            raise RushesError("usage", f"{name!r} is a link", fix="pick another name")
        taken = RushesError(
            "locked", f"{name!r} already exists", fix='pick another name, or send "exist_ok": true to use the existing folder'
        )
        try:
            created = await anyio.to_thread.run_sync(home.mkdir_beneath, root, name)
        except home.Exists:
            raise taken from None
        if not created and not exist_ok:
            raise taken
        return _ok("serve take new", {"take": name, "path": str(path), "created": created}, 201 if created else 200)

    def open_take(take: str) -> home.Folder:
        """The take folder held open without following a link: 404 for a link (even one inside the root)."""
        take_dir(take)
        try:
            return home.Folder(root, take)
        except Refused:
            raise _NotFound(f"take {take!r}") from None

    @handle("serve take files")
    async def take_files_ep(request: Request) -> Response:
        take = request.path_params["take"]
        t = take_dir(take)
        with open_take(take):  # a link to a folder (inside the root or not) is not listed
            pass
        files, other = [], 0
        for name, st in await anyio.to_thread.run_sync(guard.files_beneath, root, take):
            if not safe_name(name, spaces=True):
                continue  # hidden (.x.part uploads), odd names: never listed or counted
            ext = Path(name).suffix.lower()
            if ext in VIDEO_EXT | AUDIO_EXT:
                kind = "video" if ext in VIDEO_EXT else "audio"
                files.append({"name": name, "size": st.st_size, "mtime": round(st.st_mtime, 3), "kind": kind})
            else:
                other += 1
        return _ok("serve take files", {"take": take, "path": str(t), "files": files, "other": other})

    uploading = [0]
    reserved: dict[int, int] = {}  # device -> bytes promised to the uploads running on it (their Content-Length)
    admit = threading.Lock()  # check and add happen with no await between: two uploads never see the same free space

    @handle("serve upload")
    async def upload_ep(request: Request) -> Response:
        take, name = request.path_params["take"], request.path_params["name"]
        if not home.new_name_ok(name) or Path(name).suffix.lower() not in VIDEO_EXT | AUDIO_EXT:
            raise RushesError(
                "usage",
                f"{name!r} is not a video or audio file name",
                fix=f"a plain file name ending in one of {' '.join(sorted(VIDEO_EXT | AUDIO_EXT))}",
            )
        n = request.headers.get("content-length")
        if n is None or not n.isascii() or not n.isdigit():
            raise _Answer(411, "usage", "an upload needs a Content-Length", "send the file as the body with its length")
        length = int(n)
        if length > cfg.upload_max:
            raise _Answer(
                413, "usage", f"{name} is too large (over {cfg.upload_max} bytes)", "copy it into the take folder instead"
            )
        if uploading[0] >= UPLOADS:
            raise _Answer(429, "usage", "another upload is running", "wait for it to finish, then send this file again")
        uploading[0] += 1
        try:
            with open_take(take) as folder:
                if folder.lexists(name):
                    raise RushesError(
                        "locked", f"{name} is already in {take}", fix="rename the file, or remove the one in the take folder"
                    )
                free = (await anyio.to_thread.run_sync(shutil.disk_usage, folder.path)).free
                dev = os.stat(folder.path).st_dev
                with admit:
                    if free - reserved.get(dev, 0) - length < UPLOAD_RESERVE:
                        raise _Answer(
                            507, "usage", f"not enough free disk space for {name}", "free some space on the take's disk"
                        )
                    reserved[dev] = reserved.get(dev, 0) + length
                try:
                    temp, fd = await anyio.to_thread.run_sync(folder.create_temp, name)
                    try:
                        got = 0
                        try:
                            try:
                                async for chunk in request.stream():
                                    got += len(chunk)
                                    if got > length:
                                        raise _Answer(
                                            400, "usage", "the body is longer than its Content-Length", "send the file as it is"
                                        )
                                    if chunk:
                                        await anyio.to_thread.run_sync(home.write_all, fd, chunk)
                            except ClientDisconnect:
                                pass  # ends short: answered below (the client is gone)
                            if got != length:
                                raise _Answer(
                                    400, "usage", f"the upload ended after {got} of {length} bytes", "send the file again"
                                )
                            await anyio.to_thread.run_sync(os.fsync, fd)
                        finally:
                            os.close(fd)
                    except BaseException:
                        folder.remove(temp)
                        raise
                    try:
                        await anyio.to_thread.run_sync(folder.publish, temp, name)  # removes the temp in every case
                    except home.Exists:
                        raise RushesError(
                            "locked", f"{name} is already in {take}", fix="rename the file, or remove the one in the take folder"
                        ) from None
                finally:
                    with admit:
                        reserved[dev] -= length
        finally:
            uploading[0] -= 1
        return _ok("serve upload", {"take": take, "file": name, "size": got}, 201)

    @handle("serve example")
    async def example_ep(request: Request) -> Response:
        body = await _small_body(request)
        if body:
            raise RushesError("usage", f"unknown field {sorted(body)[0]!r}", fix="send {}")
        src = spec.example_source()
        if not (src / "take.mp4").is_file():
            raise NotImplementedError("the bundled sample take is not in this install")
        if home.is_link(root, SAMPLE_TAKE):
            raise RushesError("locked", f"{SAMPLE_TAKE} is a link", fix=f"remove {root / SAMPLE_TAKE} and try again")

        def copy() -> bool:
            home.mkdir_beneath(root, SAMPLE_TAKE)
            with home.Folder(root, SAMPLE_TAKE) as folder:
                if folder.regular("take.mp4"):
                    return False  # already there: nothing copied
                for name in ("take.mp4", "transcript.json", "MANIFEST.md"):
                    if (src / name).is_file() and not folder.lexists(name):
                        home.copy_new(folder, src / name, name)
                return True

        try:
            created = await anyio.to_thread.run_sync(copy)
        except (home.Exists, Refused):
            raise RushesError(
                "locked", f"{SAMPLE_TAKE} exists and is not a folder", fix=f"remove {root / SAMPLE_TAKE} and try again"
            ) from None
        data = {"take": SAMPLE_TAKE, "path": str(root / SAMPLE_TAKE), "created": created}
        return _ok("serve example", data, 201 if created else 200)

    # -------------------------------------------------------------------------------- UI

    async def placeholder(request: Request) -> Response:
        return HTMLResponse(_PLACEHOLDER)

    routes = [
        Route("/api/contract", contract_ep),
        Route("/api/profile/questions", profile_questions_ep),
        Route("/api/profile/draft", profile_draft_ep, methods=["POST"]),
        Route("/api/profile/save", profile_save_ep, methods=["POST"]),
        Route("/api/takes", takes_ep, methods=["GET"]),
        Route("/api/takes", take_new_ep, methods=["POST"]),
        Route("/api/takes/example", example_ep, methods=["POST"]),
        Route("/api/profiles", profiles_ep),
        Route("/api/takes/{take}/files", take_files_ep),
        Route("/api/takes/{take}/upload/{name}", upload_ep, methods=["PUT"]),
        Route("/api/takes/{take}/status", status_ep),
        Route("/api/takes/{take}/run", run_ep, methods=["POST"]),
        Route("/api/takes/{take}/rerun", rerun_ep, methods=["POST"]),
        Route("/api/runs", runs_ep),
        Route("/api/runs/{run_id}", run_get_ep),
        Route("/api/runs/{run_id}/cancel", _control("cancel"), methods=["POST"]),
        Route("/api/runs/{run_id}/pause", _control("pause"), methods=["POST"]),
        Route("/api/runs/{run_id}/resume", _control("resume"), methods=["POST"]),
        WebSocketRoute("/api/events/{take}", events_ws),
        Route("/api/takes/{take}/review-pack", review_pack_ep),
        Route("/api/takes/{take}/feedback", feedback_get_ep, methods=["GET"]),
        Route("/api/takes/{take}/feedback", feedback_post_ep, methods=["POST"]),
        Route("/api/takes/{take}/feedback/apply", feedback_apply_ep, methods=["POST"]),
        Route("/api/takes/{take}/outputs", outputs_ep),
        Route("/api/takes/{take}/frames", frames_ep),
        Route("/api/takes/{take}/signoff", signoff_status_ep),
        Route("/api/takes/{take}/signoff/{group}", signoff_ep, methods=["POST"]),
        Route("/api/takes/{take}/qa", qa_ep),
        Route("/api/takes/{take}/open", open_ep, methods=["POST"]),
        Route("/api/takes/{take}/data/{name}", data_ep),
        # before /media/{take}/{profile}/...: "source" in the profile place is the take's own files
        Route("/media/{take}/source/{name}", source_ep, methods=["GET", "HEAD"]),
        Route("/media/{take}/source/{name}/poster.jpg", source_poster_ep, methods=["GET", "HEAD"]),
        Route("/media/{take}/{profile}/master", master_ep),
        Route("/media/{take}/{profile}/draft", draft_ep),
        Route("/media/{take}/{profile}/preview/{path:path}", preview_ep),
        Route("/media/{take}/{profile}/live/{stage}.jpg", live_ep),
        Route("/media/{take}/{profile}/live/{stage}/{k}.jpg", kept_frame_ep),
        Route("/media/{take}/{profile}/file/{name}", file_ep),
        Route("/media/{take}/{profile}/beforeafter/{stage}", beforeafter_ep),
    ]
    if cfg.ui_dir is not None and (cfg.ui_dir / "index.html").is_file():
        routes.append(Mount("/", StaticFiles(directory=cfg.ui_dir, html=True), name="ui"))
    else:
        routes.append(Route("/", placeholder))

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette):  # noqa: ANN202
        yield
        runs.shutdown()  # no orphan run keeps a folder locked after the server stops

    app = Starlette(routes=routes, lifespan=lifespan)
    app.state.runs = runs
    app.add_middleware(Guard, cfg=cfg)
    return app


async def _follow(ws: WebSocket, path: Path) -> None:
    """Send every complete line of ``path`` from the top, then follow it. A truncated or replaced file (a new run)
    is sent again from its top: the new run_start (seq 0) tells the client to reset."""
    pos, head, buf, skipping = 0, b"", b"", False
    while True:
        try:
            if os.path.realpath(path) != str(path):  # a symlink (anywhere): not followed
                raise FileNotFoundError(path)
            st = path.stat()
            with open(path, "rb") as f:
                first = f.readline(WS_MAX_LINE)
                if head and (st.st_size < pos or first != head):
                    pos, head, buf, skipping = 0, b"", b"", False  # truncated by a new run: its run_start has a new run id
                if not head and first.endswith(b"\n"):
                    head = first
                f.seek(pos)
                chunk = f.read(WS_MAX_LINE)  # bounded per read; a backlog drains over the next polls
        except FileNotFoundError:
            chunk = b""
        if chunk:
            pos += len(chunk)
            *lines, buf = (buf + chunk).split(b"\n")
            for line in lines:
                if skipping:  # the tail of a dropped runaway line
                    skipping = False
                    continue
                if line.strip():
                    await ws.send_text(line.decode("utf-8", errors="replace"))
            if len(buf) > WS_MAX_LINE:
                buf, skipping = b"", True  # a runaway partial line: dropped up to its newline
        if len(chunk) < WS_MAX_LINE:
            await anyio.sleep(FOLLOW_POLL_S)


def _kind(name: str) -> str:
    """video | image | audio | json | text | other, by extension."""
    ext = Path(name).suffix.lower()
    for kind, exts in (("video", VIDEO_EXT), ("image", IMAGE_EXT), ("audio", AUDIO_EXT), ("json", {".json"}), ("text", TEXT_EXT)):
        if ext in exts:
            return kind
    return "other"


def _media_type(name: str) -> str:
    """Text as text/plain and JSON as JSON (never rendered as a page; nosniff comes from the guard), media by type,
    anything else (HTML and SVG included) as application/octet-stream."""
    kind = _kind(name)
    if kind in ("text", "json"):
        return f"{'application/json' if kind == 'json' else 'text/plain'}; charset=utf-8"
    if kind == "other":
        return "application/octet-stream"
    return mimetypes.guess_type(name)[0] or "application/octet-stream"


def _send_beneath(run: Path, rel: str, missing: tuple[str, str], headers: dict, media_type: str) -> Response:
    """Send ``run/rel`` from one descriptor opened without following a link in any part of ``rel``: that descriptor
    is what is streamed (a part swapped for a link after the check is never followed, and the path is never opened
    again). A link, a folder or a missing file is 404."""
    try:
        fd = guard.open_beneath(run, rel)
    except Refused:
        raise _NotFound(*missing, plain=True) from None
    return FdResponse(fd, media_type, headers)


def _read_at(fd: int, n: int, pos: int) -> bytes:
    if hasattr(os, "pread"):
        return os.pread(fd, n, pos)
    os.lseek(fd, pos, os.SEEK_SET)  # Windows: one reader per descriptor, so seek + read is safe
    return os.read(fd, n)


class FdResponse(Response):
    """A file sent from an open descriptor, which it always closes (every path: a full send, a range, HEAD, a bad or
    unsatisfiable Range, a client gone). One ``bytes=a-b`` / ``a-`` / ``-n`` range answers 206; an unsatisfiable
    one 416; several ranges or an If-Range are answered with the whole file (RFC 9110 allows ignoring Range). ETag
    and Last-Modified as Starlette's FileResponse makes them."""

    chunk = 64 * 1024

    def __init__(self, fd: int, media_type: str, headers: dict | None = None):
        import hashlib  # noqa: PLC0415
        from email.utils import formatdate  # noqa: PLC0415

        self.fd = fd
        st = os.fstat(fd)
        self.size = st.st_size
        super().__init__(None, 200, headers, media_type)
        etag = hashlib.md5(f"{st.st_mtime}-{st.st_size}".encode(), usedforsecurity=False).hexdigest()
        self.headers.setdefault("etag", f'"{etag}"')
        self.headers.setdefault("last-modified", formatdate(st.st_mtime, usegmt=True))
        self.headers["accept-ranges"] = "bytes"

    def _range(self, header: str | None) -> tuple[int, int] | None | bool:
        """(start, end) inclusive; None for the whole file; False when unsatisfiable."""
        if not header or not header.startswith("bytes=") or "," in header:
            return None
        a, _, b = header[6:].strip().partition("-")
        try:
            if a == "":
                n = int(b)
                return (max(0, self.size - n), self.size - 1) if n > 0 and self.size else False
            start = int(a)
            end = int(b) if b else self.size - 1
        except ValueError:
            return None
        if start < 0 or start >= self.size or end < start:
            return False
        return start, min(end, self.size - 1)

    async def __call__(self, scope, receive, send) -> None:  # noqa: ANN001
        try:
            hdrs = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}
            rng = None if "if-range" in hdrs else self._range(hdrs.get("range"))
            if rng is False:
                self.status_code = 416
                self.headers["content-range"] = f"bytes */{self.size}"
                self.headers["content-length"] = "0"
                start, end = 0, -1
            elif rng is None:
                start, end = 0, self.size - 1
                self.headers["content-length"] = str(self.size)
            else:
                start, end = rng
                self.status_code = 206
                self.headers["content-range"] = f"bytes {start}-{end}/{self.size}"
                self.headers["content-length"] = str(end - start + 1)
            await send({"type": "http.response.start", "status": self.status_code, "headers": self.raw_headers})
            if scope.get("method") == "HEAD" or self.status_code == 416:
                await send({"type": "http.response.body", "body": b"", "more_body": False})
                return
            pos = start
            while pos <= end:
                n = min(self.chunk, end - pos + 1)
                data = await anyio.to_thread.run_sync(_read_at, self.fd, n, pos)
                if not data:
                    break
                pos += len(data)
                await send({"type": "http.response.body", "body": data, "more_body": pos <= end})
            if pos <= end or start > end:
                await send({"type": "http.response.body", "body": b"", "more_body": False})
        finally:
            os.close(self.fd)


def _kept_frames(run: Path, events: Path, stage: str) -> list[dict]:
    """The kept live frames of ``stage`` in the run's latest events (``frame`` events with ``kept``), oldest first,
    each only while its file is still there."""
    out: list[dict] = []
    if not events.is_file():
        return out
    with open(events, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if not isinstance(e, dict):
                continue
            if e.get("type") == "run_start":
                out = []  # one run per file, but a truncated-and-rewritten file starts over
            elif e.get("type") == "frame" and e.get("stage") == stage and isinstance(e.get("kept"), int):
                out.append(
                    {"k": e["kept"], "seq": e.get("seq"), "t_out": e.get("t_out"), "piece": e.get("piece"), "kind": e.get("kind")}
                )
    return [x for x in out if _regular_beneath(run, f"work/live/{stage}/{x['k']}.jpg")]


def _regular_beneath(base: Path, rel: str) -> bool:
    try:
        os.close(guard.open_beneath(base, rel))
    except Refused:
        return False
    return True


def _is_json(content_type: str | None) -> bool:
    """The media type is exactly application/json (parameters such as charset allowed)."""
    return (content_type or "").split(";", 1)[0].strip().lower() == "application/json"


def _navigation(headers: dict[str, str]) -> bool:
    """A browser page load (not a fetch, a <video> or an <img>)."""
    mode = headers.get("sec-fetch-mode")
    if mode is not None:
        return mode == "navigate"
    return "text/html" in headers.get("accept", "")


def _loopback(request: Request) -> bool:
    try:
        return request.client is not None and ipaddress.ip_address(request.client.host).is_loopback
    except ValueError:
        return False


def launch_folder(path: Path) -> None:
    """Open ``path`` in the OS file manager on this machine: an argument list, never a shell."""
    cmd = {"darwin": ["open"], "win32": ["explorer"]}.get(sys.platform, ["xdg-open"])
    subprocess.Popen(
        [*cmd, str(path)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
    )  # noqa: S603


def _inside(base: Path, *parts: str) -> Path | None:
    """``confine`` for listings: the resolved path, or None when it leaves ``base`` (then it is left out)."""
    try:
        return confine(base, *parts)
    except Refused:
        return None


def _takes(root: Path, runs: Runs) -> list[dict]:
    out = []
    for entry in sorted(root.iterdir()) if root.is_dir() else []:
        if not safe_name(entry.name, spaces=True):
            continue
        d = _inside(root, entry.name)  # a take folder that is a symlink out of the root is not listed
        if d is None or not d.is_dir():
            continue
        media = []
        for p in sorted(d.iterdir()):
            q = _inside(d, p.name) if p.suffix.lower() in VIDEO_EXT | AUDIO_EXT else None
            if q is not None and q.is_file():  # a linked file outside the take is not probed or listed
                media.append(p)
        videos = [p.name for p in media if p.suffix.lower() in VIDEO_EXT]
        rr = _inside(d, "_rushes")
        names = sorted(p.name for p in rr.iterdir() if safe_name(p.name)) if rr is not None and rr.is_dir() else []
        runs_dirs = {n: od for n in names if (od := _inside(rr, n)) is not None and od.is_dir()}
        profiles = list(runs_dirs)
        if not videos and not profiles:
            continue
        rows = []
        for prof, od in runs_dirs.items():
            live = runs.live_for(od)
            rows.append(
                {
                    "profile": prof,
                    "outdir": str(od),
                    "status": _state(od),
                    "master": bool((f := _inside(od, "out/master.mp4")) and f.is_file()),
                    "draft": bool((f := _inside(od, "work/draft/draft.mp4")) and f.is_file()),
                    "running": live.run_id if live else None,
                    "updated": _updated(od),
                }
            )
        ingest = next((f for od in runs_dirs.values() if (f := _inside(od, "work/ingest.json")) and f.is_file()), None)
        srcs = _sources(media, ingest)
        out.append({"take": entry.name, "path": str(d), "videos": videos, "sources": srcs, "profiles": profiles, "runs": rows})
    return out


_PROBES = media_mod._LRU(2048)  # (path, size, mtime) -> probe summary: listing many takes stays cheap, memory bounded


def _probe(p: Path) -> dict:
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns)
    if (hit := _PROBES.get(key)) is not None:
        return hit
    from ..media import audio_streams, fps_of, video_stream  # noqa: PLC0415

    try:
        pr = media_mod.probe_file(p)  # ffprobe with a timeout, capped output, at most a few at once
        vs = video_stream(pr)
        info = {
            "duration": round(float(pr.get("format", {}).get("duration") or 0), 3) or None,
            "audio": len(audio_streams(pr)),
        }
        info |= (
            {"width": vs.get("width"), "height": vs.get("height"), "fps": round(fps_of(vs), 3)}
            if vs
            else {"width": None, "height": None, "fps": None}
        )
    except RushesError:  # too slow: listed without its numbers this time, tried again next time
        return {"duration": None, "width": None, "height": None, "fps": None, "audio": None}
    except Exception:  # noqa: BLE001 (an unreadable file is listed without its numbers)
        info = {"duration": None, "width": None, "height": None, "fps": None, "audio": None}
    _PROBES.put(key, info)
    return info


def guess_role(name: str, is_video: bool) -> str | None:
    n = name.lower()
    for role in ("cam", "screen", "program"):
        if n.startswith(role):
            return role
    return None if is_video else "audio"


def _sources(media: list[Path], ingest: Path | None) -> list[dict]:
    """Every video and audio file of a take with its role: from the run's work/ingest.json when ingest ran (main, cam,
    audio, with the sync offset), else guessed from the file name (cam*, screen*, program*; the largest other video is
    main). Numbers from ffprobe, cached per file."""
    roles: dict[str, str] = {}
    offsets: dict = {}
    video_delays: dict = {}
    if ingest is not None:
        try:
            ing = json.loads(ingest.read_text())
            for role, key in (("main", "main"), ("cam", "cam"), ("audio", "audio_file")):
                if ing.get(key):
                    roles[Path(ing[key]).name] = role
            offsets = ing.get("offsets") or {}
            video_delays = ing.get("video_delays") or {}
        except ValueError:
            pass
    vids = [p for p in media if p.suffix.lower() in VIDEO_EXT]
    if not roles:
        rest = [p for p in vids if guess_role(p.name, True) is None]
        if rest:
            roles[max(rest, key=lambda p: p.stat().st_size).name] = "main"
    out = []
    for p in media:
        role = roles.get(p.name) or guess_role(p.name, p.suffix.lower() in VIDEO_EXT)
        row = {"file": p.name, "role": role, "size": p.stat().st_size, "from": "ingest" if p.name in roles and ingest else "name"}
        row |= _probe(p)
        if role in offsets:
            row["offset"] = offsets[role]
        if role in video_delays:
            delay = video_delays[role] or {}
            row["video_delay_ms"] = delay.get("video_delay_ms", 0)
            row["video_delay_source"] = delay.get("source", "none")
        out.append(row)
    return out


def _updated(od: Path) -> float | None:
    """When the run folder last changed (epoch seconds): its state.json, else the folder itself."""
    p = _inside(od, "state.json")
    try:
        return round((p if p is not None and p.is_file() else od).stat().st_mtime, 3)
    except OSError:
        return None


def _state(od: Path) -> str:
    p = _inside(od, "state.json")
    if p is None or not p.is_file():
        return "none"
    try:
        stages = json.loads(p.read_text()).get("stages", {})
    except ValueError:
        return "none"
    if any(v.get("status") == "failed" for v in stages.values()):
        return "failed"
    return "done" if (f := _inside(od, "out/master.mp4")) and f.is_file() else "partial"


async def _bounded_body(request: Request, limit: int, what: str, status: int = 400) -> bytes:
    """The request body, refused as soon as it is known to pass ``limit`` bytes (Content-Length, or while it streams):
    never buffered past ``limit + 1``. ``status`` 413 answers with that status instead of 400."""
    msg, fix = f"{what} is too large (over {limit} bytes)", "send ids, votes and short notes only"
    too_big: Exception = _Answer(413, "usage", msg, fix) if status == 413 else RushesError("usage", msg, fix=fix)
    n = request.headers.get("content-length")
    if n is not None and (not n.isdigit() or int(n) > limit):
        raise too_big
    buf = bytearray()
    async for chunk in request.stream():
        buf += chunk[: limit + 1 - len(buf)]  # never more than limit + 1 bytes held
        if len(buf) > limit:
            raise too_big
    return bytes(buf)


async def _body(request: Request) -> dict:
    return _parse(await request.body())


SMALL_BODY = 64 << 10  # a JSON body of the new-project endpoints: names and flags only


async def _small_body(request: Request) -> dict:
    """``_body`` for the endpoints that take a few short fields: 413 past SMALL_BODY bytes, never read whole."""
    return _parse(await _bounded_body(request, SMALL_BODY, "the request body", 413))


def _parse(raw: bytes) -> dict:
    if not raw.strip():
        return {}
    try:
        body = json.loads(raw)
    except ValueError:
        raise RushesError("usage", "the request body is not JSON", fix="send a JSON object") from None
    if not isinstance(body, dict):
        raise RushesError("usage", "the request body must be a JSON object", fix="send a JSON object")
    return body


def _text(v: object, name: str) -> str:
    if not isinstance(v, str):
        raise RushesError("usage", f"{name} must be a string", fix=f'"{name}": "..."')
    return v


def _list(v: object, name: str) -> list[str]:
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise RushesError("usage", f"{name} must be a list of strings", fix=f'"{name}": ["..."]')
    return v


def _stage(s: object, names: list[str]) -> str:
    if s not in names:
        raise RushesError("usage", f"unknown stage {s!r}", fix=f"use one of: {' '.join(names)}")
    return s  # type: ignore[return-value]


def _float(v: str | None, name: str) -> float:
    try:
        x = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise RushesError("usage", f"{name} must be a number of seconds", fix=f"?{name}=12.5") from None
    if not (x >= 0 and x < 1e7):
        raise RushesError("usage", f"{name} out of range", fix=f"?{name}=12.5")
    return x


def _int(v: str | None, default: int, lo: int, hi: int, name: str) -> int:
    if v is None:
        return default
    try:
        x = int(v)
    except ValueError:
        raise RushesError("usage", f"{name} must be an integer", fix=f"?{name}={default}") from None
    if not lo <= x <= hi:
        raise RushesError("usage", f"{name} must be {lo}-{hi}", fix=f"?{name}={default}")
    return x


_PLACEHOLDER = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Rushes</title>
<meta name="color-scheme" content="dark light">
<style>body{font:15px/1.5 system-ui,sans-serif;max-width:40rem;margin:3rem auto;padding:0 1rem}code{font-size:90%}</style>
</head><body>
<h1>Rushes</h1>
<p>The local API is running. The web UI is not built into this install.</p>
<p>API: <a href="/api/takes">/api/takes</a>, <a href="/api/contract">/api/contract</a>.
The spec is <code>docs/reference/serve-api.yaml</code>.</p>
</body></html>
"""
