"""What ``rushes serve`` offers, for ``rushes contract --json`` (``data.serve``). Standard library only."""

from __future__ import annotations

# (method, path, the CLI command it mirrors or None for serve-only). docs/reference/serve-api.yaml is the full spec;
# a test keeps the two and the app's routes in step.
ENDPOINTS: list[tuple[str, str, str | None]] = [
    ("GET", "/api/contract", "contract"),
    ("GET", "/api/profile/questions", None),
    ("POST", "/api/profile/draft", None),
    ("POST", "/api/profile/save", None),
    ("GET", "/api/takes", None),
    ("GET", "/api/takes/{take}/status", "status"),
    ("POST", "/api/takes/{take}/run", "run"),
    ("POST", "/api/takes/{take}/rerun", "run"),
    ("GET", "/api/runs", None),
    ("GET", "/api/runs/{run_id}", None),
    ("POST", "/api/runs/{run_id}/cancel", None),
    ("POST", "/api/runs/{run_id}/pause", None),
    ("POST", "/api/runs/{run_id}/resume", None),
    ("WS", "/api/events/{take}", None),
    ("GET", "/api/takes/{take}/review-pack", "review-pack"),
    ("GET", "/api/takes/{take}/feedback", "feedback"),
    ("POST", "/api/takes/{take}/feedback", "feedback"),
    ("POST", "/api/takes/{take}/feedback/apply", "feedback apply"),
    ("GET", "/api/takes/{take}/signoff", "signoff status"),
    ("POST", "/api/takes/{take}/signoff/{group}", "signoff"),
    ("GET", "/api/takes/{take}/qa", None),
    ("GET", "/api/takes/{take}/data/{name}", None),
    ("POST", "/api/takes/{take}/open", None),
    ("GET", "/media/{take}/{profile}/master", None),
    ("GET", "/media/{take}/{profile}/draft", None),
    ("GET", "/media/{take}/{profile}/preview/{path}", None),
    ("GET", "/media/{take}/{profile}/live/{stage}.jpg", None),
    ("GET", "/media/{take}/{profile}/beforeafter/{stage}", None),
]

FEEDBACK_LIVE = False  # R3 (rushes feedback) is wired in once it merges; until then the endpoints answer 501


def capabilities(parser) -> dict:  # noqa: ANN001
    """Feature flags the UI reads: feedback (R3) and the draft tier (R1) are live only once they are merged and wired.
    ``parser`` is ``rushes.cli.build_parser()``, passed in: the CLI must stay out of every stage fingerprint."""
    sub = next(a for a in parser._actions if getattr(a, "choices", None) and hasattr(a, "_name_parser_map"))  # noqa: SLF001
    run_flags = {s for a in sub.choices["run"]._actions for s in a.option_strings}  # noqa: SLF001
    return {
        "feedback": FEEDBACK_LIVE and "feedback" in sub.choices,
        "draft": "--tier" in run_flags,
        "pause": hasattr(__import__("signal"), "SIGSTOP"),
        "lan": True,
        "open_folder": True,  # the API sets it per request: true only for a loopback client
    }


def describe(parser) -> dict:  # noqa: ANN001
    return {
        "api": 1,
        "openapi": "docs/reference/serve-api.yaml",
        "bind": "127.0.0.1 by default; --host takes loopback or a private LAN address only (0.0.0.0 and :: refused)",
        "auth": {"bearer": "Authorization: Bearer <token>", "query": "t", "cookie": "rushes_t"},
        "ready_line": ["url", "token", "port", "host", "root", "pid", "lan"],
        "endpoints": [{"method": m, "path": p, "command": c} for m, p, c in ENDPOINTS],
        "capabilities": capabilities(parser),
    }
