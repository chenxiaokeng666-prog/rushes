"""Isolated Playwright worker for bounded local source-card captures."""

from __future__ import annotations

import importlib.metadata
import json
import os
import signal
import socket
import subprocess
import sys
import time
from ctypes import CDLL, c_int, get_errno
from pathlib import Path

NETWORK_NAMESPACE_WARNING = "network namespace unavailable; using the closed-loopback proxy fallback"


def _write_result(path: Path, result: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result))
    temporary.replace(path)


def _become_child_subreaper() -> bool:
    try:
        libc = CDLL(None, use_errno=True)
        prctl = libc.prctl
        prctl.argtypes = [c_int, c_int, c_int, c_int, c_int]
        prctl.restype = c_int
        return prctl(36, 1, 0, 0, 0) == 0  # PR_SET_CHILD_SUBREAPER
    except (AttributeError, OSError):
        return False


def _enter_network_namespace() -> None:
    """Give the worker its own user and network namespaces before exec."""
    uid, gid = os.getuid(), os.getgid()
    clone_newuser = getattr(os, "CLONE_NEWUSER", 0x10000000)
    clone_newnet = getattr(os, "CLONE_NEWNET", 0x40000000)
    unshare = getattr(os, "unshare", None)
    if callable(unshare):
        unshare(clone_newuser | clone_newnet)
    else:
        libc = CDLL(None, use_errno=True)
        libc.unshare.argtypes = [c_int]
        libc.unshare.restype = c_int
        if libc.unshare(clone_newuser | clone_newnet) != 0:
            errno = get_errno()
            raise OSError(errno, os.strerror(errno))

    # A combined user/network unshare starts with empty ID maps. Restore only
    # this caller's IDs so the worker can still read the supplied local files.
    Path("/proc/self/uid_map").write_text(f"{uid} {uid} 1")
    try:
        Path("/proc/self/setgroups").write_text("deny")
    except OSError:
        if Path("/proc/self/setgroups").read_text().strip() != "deny":
            raise
    Path("/proc/self/gid_map").write_text(f"{gid} {gid} 1")


def _linux_children(pid: int) -> set[int]:
    children: set[int] = set()
    try:
        paths = tuple(Path(f"/proc/{pid}/task").glob("*/children"))
    except OSError:
        return children
    for path in paths:
        try:
            children.update(int(value) for value in path.read_text().split())
        except (OSError, ValueError):
            continue
    return children


def _linux_descendants(root: int) -> set[int]:
    pending = {root}
    descendants: set[int] = set()
    while pending:
        children = _linux_children(pending.pop()) - descendants
        descendants.update(children)
        pending.update(children)
    return descendants


def _kill_and_reap_descendants() -> None:
    while True:
        for pid in _linux_descendants(os.getpid()):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            pid, _status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            time.sleep(0.005)


def _supervise(request_path: Path, result_path: Path) -> int:
    if not _become_child_subreaper():
        return 1

    terminating = False

    def terminate(_signum, _frame) -> None:  # noqa: ANN001
        nonlocal terminating
        terminating = True

    previous = signal.signal(signal.SIGTERM, terminate)
    command = [sys.executable, "-m", "rushes.cards_browser", "--worker", str(request_path), str(result_path)]
    isolated_env = os.environ.copy()
    isolated_env.pop("_RUSHES_CARDS_NETWORK_WARNING", None)
    isolated_env["_RUSHES_CARDS_NETWORK_NAMESPACE"] = "1"
    try:
        worker = subprocess.Popen(  # noqa: S603 - fixed interpreter and package-owned module
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=isolated_env,
            preexec_fn=_enter_network_namespace,  # noqa: PLW1509 - dedicated single-threaded supervisor
        )
    except (OSError, subprocess.SubprocessError):
        fallback_env = os.environ.copy()
        fallback_env.pop("_RUSHES_CARDS_NETWORK_NAMESPACE", None)
        fallback_env["_RUSHES_CARDS_NETWORK_WARNING"] = NETWORK_NAMESPACE_WARNING
        worker = subprocess.Popen(  # noqa: S603 - fixed interpreter and package-owned module
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=fallback_env,
        )
    returncode = 128 + signal.SIGTERM
    try:
        while not terminating:
            try:
                returncode = worker.wait(timeout=0.05)
                break
            except subprocess.TimeoutExpired:
                continue
    finally:
        _kill_and_reap_descendants()
        signal.signal(signal.SIGTERM, previous)
    return returncode


def _playwright_manager():  # noqa: ANN202
    wedge_file = os.environ.get("_RUSHES_TEST_CARDS_WEDGE_START")
    if wedge_file:

        class WedgedManager:
            def start(self) -> None:
                Path(wedge_file).write_text(str(os.getpgrp() if os.name == "posix" else os.getpid()))
                while True:
                    time.sleep(60)

            def stop(self) -> None:
                pass

        return WedgedManager()

    from playwright.sync_api import sync_playwright  # noqa: PLC0415

    return sync_playwright()


def _stop_quietly(*owners) -> None:  # noqa: ANN002
    for owner in owners:
        stop = getattr(owner, "stop", None)
        if callable(stop):
            try:
                stop()
            except Exception:  # noqa: BLE001 - cleanup follows browser failures
                pass
            return


def _close_quietly(owner) -> None:  # noqa: ANN001
    close = getattr(owner, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # noqa: BLE001 - cleanup follows browser failures
            pass


def _browser_info() -> dict:
    test_wedge = bool(os.environ.get("_RUSHES_TEST_CARDS_WEDGE_START"))
    try:
        installed = importlib.metadata.version("playwright")
    except importlib.metadata.PackageNotFoundError:
        if not test_wedge:
            return {"playwright": "missing", "chromium_exists": False}
        installed = "test"

    info = {"playwright": installed, "chromium_exists": False}
    manager = pw = None
    try:
        manager = _playwright_manager()
        pw = manager.start()
        executable = Path(pw.chromium.executable_path)
        from .cards import browser_executable_info  # noqa: PLC0415

        return info | browser_executable_info(executable)
    except Exception:  # noqa: BLE001 - an incomplete optional install is a cache input, not a crash
        return info | {"chromium_error": "browser inspection failed"}
    finally:
        _stop_quietly(pw, manager)


def _chromium_launch_options(timeout_ms: int, proxy_port: int) -> dict:
    from .cards import (  # noqa: PLC0415
        _DISABLED_BROWSER_FEATURES,
        _PLAYWRIGHT_DEFAULTS_MINOR,
        _PLAYWRIGHT_DISABLED_BROWSER_FEATURES,
        UNSUPPORTED_PLAYWRIGHT_ERROR,
    )

    installed = importlib.metadata.version("playwright")
    minor = tuple(int(part) for part in installed.split(".")[:2] if part.isdigit())
    inside_namespace = sys.platform.startswith("linux") and os.environ.get("_RUSHES_CARDS_NETWORK_NAMESPACE") == "1"
    if minor != _PLAYWRIGHT_DEFAULTS_MINOR and not inside_namespace:
        raise RuntimeError(UNSUPPORTED_PLAYWRIGHT_ERROR)

    default_disable_features = f"--disable-features={','.join(_PLAYWRIGHT_DISABLED_BROWSER_FEATURES)}"
    return {
        "headless": True,
        "timeout": timeout_ms,
        "ignore_default_args": [default_disable_features],
        "args": [
            "--disable-background-networking",
            "--disable-preconnect",
            "--disable-quic",
            "--disable-webrtc",
            "--dns-prefetch-disable",
            f"--disable-features={','.join(_DISABLED_BROWSER_FEATURES)}",
            "--enforce-webrtc-ip-permission-check",
            "--host-resolver-rules=MAP * ~NOTFOUND",
            "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
            f"--proxy-server=http://127.0.0.1:{proxy_port}",
            "--proxy-bypass-list=<-loopback>",
            "--webrtc-ip-handling-policy=disable_non_proxied_udp",
        ],
    }


def _capture(request: dict) -> dict:
    from .cards import (  # noqa: PLC0415
        _BOXES_JS,
        _local_route,
        _sanitize_local_html,
        safe_card_data,
    )

    source = Path(request["html"])
    image = Path(request["image"])
    phrase = str(request["phrase"])
    timeout_ms = int(request["timeout_ms"])
    manager = _playwright_manager()
    pw = browser = context = None
    proxy_guard = None
    try:
        proxy_guard = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        proxy_guard.bind(("127.0.0.1", 0))
        proxy_port = proxy_guard.getsockname()[1]
    except OSError:
        _close_quietly(proxy_guard)
        proxy_guard = None
        if not os.environ.get("_RUSHES_CARDS_NETWORK_NAMESPACE"):
            raise
        proxy_port = 9  # A fresh network namespace has no listeners.
    try:
        pw = manager.start()
        browser = pw.chromium.launch(**_chromium_launch_options(timeout_ms, proxy_port))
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
        page.route("**/*", _local_route(source, html_body=_sanitize_local_html(source)))
        page.route_web_socket("**/*", lambda websocket: websocket.close())
        wedge_file = os.environ.get("_RUSHES_TEST_CARDS_WEDGE_PAGE")
        if wedge_file:
            Path(wedge_file).write_text(str(os.getpid()))
            while True:
                time.sleep(60)
        page.goto(source.as_uri(), wait_until="domcontentloaded", timeout=timeout_ms)
        page.screenshot(path=str(image), full_page=True, animations="disabled", timeout=timeout_ms)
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
        return {
            "boxes": boxes,
            "metadata": safe_card_data(metadata),
            "network_warning": os.environ.get("_RUSHES_CARDS_NETWORK_WARNING"),
        }
    finally:
        _close_quietly(context)
        _close_quietly(browser)
        _stop_quietly(pw, manager)
        _close_quietly(proxy_guard)


def _spawn_test_detached_child(marker: str) -> None:
    code = "from pathlib import Path; import os,sys,time; Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(60)"
    subprocess.Popen(  # noqa: S603 - fixed interpreter and test-only child program
        [sys.executable, "-c", code, marker],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    deadline = time.monotonic() + 1
    while not Path(marker).is_file() and time.monotonic() < deadline:
        time.sleep(0.005)


def _work(request_path: Path, result_path: Path) -> int:
    try:
        request = json.loads(request_path.read_text())
        if marker := os.environ.get("_RUSHES_TEST_CARDS_DETACHED_CHILD"):
            _spawn_test_detached_child(marker)
            value = {}
        else:
            value = _browser_info() if request["operation"] == "info" else _capture(request)
        result = {"ok": True, "value": value}
    except Exception as error:  # noqa: BLE001 - errors cross the process boundary as inert data
        from .cards import UNSUPPORTED_PLAYWRIGHT_ERROR  # noqa: PLC0415

        result = {
            "ok": False,
            "error_type": type(error).__name__,
            "playwright_error": type(error).__module__.startswith("playwright."),
            "error": UNSUPPORTED_PLAYWRIGHT_ERROR if str(error) == UNSUPPORTED_PLAYWRIGHT_ERROR else None,
        }
    _write_result(result_path, result)
    return 0


def main() -> int:
    worker = len(sys.argv) > 1 and sys.argv[1] == "--worker"
    offset = 2 if worker else 1
    request_path, result_path = map(Path, sys.argv[offset : offset + 2])
    if sys.platform.startswith("linux") and not worker:
        return _supervise(request_path, result_path)
    return _work(request_path, result_path)


if __name__ == "__main__":
    raise SystemExit(main())
