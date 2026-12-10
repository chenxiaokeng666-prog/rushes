"""Isolated Playwright worker for bounded local source-card captures."""

from __future__ import annotations

import importlib.metadata
import json
import os
import sys
import time
from ctypes import CDLL, c_int
from pathlib import Path


def _write_result(path: Path, result: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result))
    temporary.replace(path)


def _become_child_subreaper() -> None:
    if not sys.platform.startswith("linux"):
        return
    try:
        libc = CDLL(None, use_errno=True)
        prctl = libc.prctl
        prctl.argtypes = [c_int, c_int, c_int, c_int, c_int]
        prctl.restype = c_int
        prctl(36, 1, 0, 0, 0)  # PR_SET_CHILD_SUBREAPER
    except (AttributeError, OSError):
        pass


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


def _capture(request: dict) -> dict:
    from .cards import _BOXES_JS, _DISABLED_BROWSER_FEATURES, _local_route, safe_card_data  # noqa: PLC0415

    source = Path(request["html"])
    image = Path(request["image"])
    phrase = str(request["phrase"])
    timeout_ms = int(request["timeout_ms"])
    manager = _playwright_manager()
    pw = browser = context = None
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
        return {"boxes": boxes, "metadata": safe_card_data(metadata)}
    finally:
        _close_quietly(context)
        _close_quietly(browser)
        _stop_quietly(pw, manager)


def main() -> int:
    _become_child_subreaper()
    request_path, result_path = map(Path, sys.argv[1:3])
    try:
        request = json.loads(request_path.read_text())
        value = _browser_info() if request["operation"] == "info" else _capture(request)
        result = {"ok": True, "value": value}
    except Exception as error:  # noqa: BLE001 - errors cross the process boundary as inert data
        result = {
            "ok": False,
            "error_type": type(error).__name__,
            "playwright_error": type(error).__module__.startswith("playwright."),
        }
    _write_result(result_path, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
