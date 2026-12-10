"""Isolated Playwright worker for bounded external source-card captures."""

from __future__ import annotations

import base64
import importlib.metadata
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

NETWORK_NAMESPACE_WARNING = "network namespace unavailable; using the closed-loopback proxy fallback"


def _write_result(path: Path, result: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result))
    temporary.replace(path)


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
    from .cards import browser_executable_info  # noqa: PLC0415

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
        return info | browser_executable_info(Path(pw.chromium.executable_path))
    except Exception:  # noqa: BLE001 - an incomplete optional install is a cache input, not a crash
        return info | {"chromium_error": "browser inspection failed"}
    finally:
        _stop_quietly(pw, manager)


def _send_fetch(request) -> dict:  # noqa: ANN001
    from .cards import MAX_RESPONSE_BYTES  # noqa: PLC0415

    headers = getattr(request, "headers", {})
    if callable(headers):
        headers = headers()
    if not isinstance(headers, dict):
        raise TypeError("browser request headers are not a mapping")
    body = getattr(request, "post_data_buffer", None)
    if callable(body):
        body = body()
    if body is not None and len(body) > MAX_RESPONSE_BYTES:
        raise ValueError("browser request body exceeds the byte limit")
    request_id = _send_fetch.next_id
    _send_fetch.next_id += 1
    message = {
        "type": "fetch",
        "id": request_id,
        "url": str(request.url),
        "method": str(getattr(request, "method", "GET")),
        "headers": headers,
        "body": None if body is None else base64.b64encode(body).decode("ascii"),
    }
    sys.stdout.write(json.dumps(message, separators=(",", ":")) + "\n")
    sys.stdout.flush()
    line = sys.stdin.buffer.readline()
    if not line:
        raise RuntimeError("browser fetch service disconnected")
    response = json.loads(line)
    if not isinstance(response, dict) or response.get("type") != "fetch_response" or response.get("id") != request_id:
        raise RuntimeError("browser fetch service returned an invalid response")
    return response


_send_fetch.next_id = 0


def _guarded_goto(page, target: str, timeout_ms: int) -> None:  # noqa: ANN001
    from .cards import _normalize_request_url, _sanitize_response_headers  # noqa: PLC0415

    failure: dict[str, tuple[str, str]] = {}

    def block_websocket(websocket) -> None:  # noqa: ANN001
        websocket.close()

    def guard(route, request) -> None:  # noqa: ANN001
        try:
            _normalize_request_url(str(request.url))
            response = _send_fetch(request)
            if not response.get("ok"):
                failure.setdefault(
                    "error",
                    (str(response.get("error_kind", "runtime")), str(response.get("error", "source card operation failed"))),
                )
                route.abort("blockedbyclient" if response.get("error_kind") == "value" else "failed")
                return
            body_path = Path(str(response.get("body", "")))
            route.fulfill(
                status=int(response["status"]),
                headers=_sanitize_response_headers(response.get("headers", {})),
                body=body_path.read_bytes(),
            )
        except (TypeError, ValueError) as error:
            failure.setdefault("error", ("value", str(error)))
            route.abort("blockedbyclient")
        except Exception as error:  # noqa: BLE001 - Playwright exposes backend-specific failures
            failure.setdefault("error", ("runtime", str(error)))
            route.abort("failed")

    page.route("**/*", guard)
    page.route_web_socket("**/*", block_websocket)
    context = getattr(page, "context", None)
    if context is not None:
        context.route("**/*", guard)
        context.route_web_socket("**/*", block_websocket)
    try:
        page.goto(target, wait_until="domcontentloaded", timeout=timeout_ms)
    except Exception as error:
        if failure:
            kind, message = failure["error"]
            if kind == "value":
                raise ValueError(message) from None
            raise RuntimeError(message) from None
        raise RuntimeError("source card operation failed") from error
    if failure:
        kind, message = failure["error"]
        if kind == "value":
            raise ValueError(message)
        raise RuntimeError(message)


def _capture(request: dict) -> dict:
    from .cards import _BOXES_JS, safe_card_data  # noqa: PLC0415

    target = str(request["url"])
    image = Path(request["image"])
    phrase = str(request["phrase"])
    timeout_ms = int(request["timeout_ms"])
    manager = _playwright_manager()
    pw = browser = context = None
    try:
        pw = manager.start()
        browser = pw.chromium.launch(**_chromium_launch_options(timeout_ms, 9))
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
        wedge_file = os.environ.get("_RUSHES_TEST_CARDS_WEDGE_PAGE")
        if wedge_file:
            from .cards import _descendant_processes  # noqa: PLC0415

            descendants = sorted(_descendant_processes({os.getpid()}))
            processes = []
            for pid in descendants:
                try:
                    name = (Path("/proc") / str(pid) / "comm").read_text().strip()
                except OSError:
                    result = subprocess.run(  # noqa: S603 - fixed process-inspection command used only by a test hook
                        ["ps", "-o", "comm=", "-p", str(pid)],
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=1,
                    )
                    name = Path(result.stdout.strip()).name
                processes.append({"pid": pid, "name": name})
            Path(wedge_file).write_text(json.dumps({"worker": os.getpid(), "descendants": processes}))
            while True:
                time.sleep(60)
        _guarded_goto(page, target, timeout_ms)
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

    return {
        "headless": True,
        "timeout": timeout_ms,
        "ignore_default_args": [f"--disable-features={','.join(_PLAYWRIGHT_DISABLED_BROWSER_FEATURES)}"],
        "args": [
            "--disable-background-networking",
            "--disable-preconnect",
            "--disable-quic",
            "--disable-webrtc",
            "--dns-prefetch-disable",
            f"--disable-features={','.join(_DISABLED_BROWSER_FEATURES)}",
            "--disable-blink-features=SpeculationRules,SpeculationRulesFetchFromHeader,SpeculationRulesPrefetchProxy,SpeculationRulesPrefetchWithSubresources",
            "--enforce-webrtc-ip-permission-check",
            "--host-resolver-rules=MAP * ~NOTFOUND",
            "--proxy-bypass-list=<-loopback>",
            f"--proxy-server=http://127.0.0.1:{proxy_port}",
            "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
            "--webrtc-ip-handling-policy=disable_non_proxied_udp",
        ],
    }


def _capture_local(request: dict) -> dict:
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
            "network_warning": os.environ.get("_RUSHES_CARDS_NETWORK_WARNING")
            or (None if sys.platform.startswith("linux") else NETWORK_NAMESPACE_WARNING),
        }
    finally:
        _close_quietly(context)
        _close_quietly(browser)
        _stop_quietly(pw, manager)
        _close_quietly(proxy_guard)


def main() -> int:
    from .cards import safe_error  # noqa: PLC0415

    request_path, result_path = map(Path, sys.argv[1:3])
    try:
        request = json.loads(request_path.read_text())
        detached_file = os.environ.get("_RUSHES_TEST_CARDS_DETACHED_CHILD")
        if detached_file:
            child = subprocess.Popen(  # noqa: S603 - fixed interpreter used only by the containment regression hook
                [sys.executable, "-c", "import time; time.sleep(60)"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            Path(detached_file).write_text(str(child.pid))
            value = {}
        else:
            if request["operation"] == "info":
                value = _browser_info()
            elif request["operation"] == "capture_local":
                value = _capture_local(request)
            else:
                value = _capture(request)
        result = {"ok": True, "value": value}
    except Exception as error:  # noqa: BLE001 - errors cross the process boundary as inert fixed-vocabulary data
        result = {
            "ok": False,
            "error_kind": "value" if isinstance(error, (TypeError, ValueError)) else "runtime",
            "error": safe_error(error),
            "playwright_error": isinstance(error, (ImportError, ModuleNotFoundError))
            or type(error).__module__.startswith("playwright."),
        }
    _write_result(result_path, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
