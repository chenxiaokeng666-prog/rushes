"""What ``rushes serve`` offers, for ``rushes contract --json`` (``data.serve``). Standard library only."""

from __future__ import annotations

from pathlib import Path

# (method, path, the CLI command it mirrors or None for serve-only). docs/reference/serve-api.yaml is the full spec;
# a test keeps the two and the app's routes in step.
ENDPOINTS: list[tuple[str, str, str | None]] = [
    ("GET", "/api/contract", "contract"),
    ("GET", "/api/profile/questions", None),
    ("POST", "/api/profile/draft", None),
    ("POST", "/api/profile/save", None),
    ("GET", "/api/takes", None),
    ("POST", "/api/takes", None),
    ("POST", "/api/takes/example", None),
    ("GET", "/api/profiles", "profile list"),
    ("GET", "/api/takes/{take}/files", None),
    ("PUT", "/api/takes/{take}/upload/{name}", None),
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
    ("GET", "/api/takes/{take}/feedback", "feedback show"),
    ("POST", "/api/takes/{take}/feedback", "feedback save"),
    ("POST", "/api/takes/{take}/feedback/apply", "feedback apply"),
    ("GET", "/api/takes/{take}/signoff", "signoff status"),
    ("POST", "/api/takes/{take}/signoff/{group}", "signoff"),
    ("GET", "/api/takes/{take}/qa", None),
    ("GET", "/api/takes/{take}/data/{name}", None),
    ("POST", "/api/takes/{take}/open", None),
    ("GET", "/api/takes/{take}/outputs", None),
    ("GET", "/api/takes/{take}/frames", None),
    ("GET", "/media/{take}/source/{name}", None),
    ("GET", "/media/{take}/source/{name}/poster.jpg", None),
    ("GET", "/media/{take}/{profile}/master", None),
    ("GET", "/media/{take}/{profile}/draft", None),
    ("GET", "/media/{take}/{profile}/preview/{path}", None),
    ("GET", "/media/{take}/{profile}/live/{stage}.jpg", None),
    ("GET", "/media/{take}/{profile}/live/{stage}/{k}.jpg", None),
    ("GET", "/media/{take}/{profile}/file/{name}", None),
    ("GET", "/media/{take}/{profile}/beforeafter/{stage}", None),
]

FEEDBACK_LIVE = True  # R3 (rushes feedback): show, save and apply are wired in


def capabilities(parser) -> dict:  # noqa: ANN001
    """Feature flags the UI reads: feedback (R3) and the draft tier (R1) are live only once they are merged and wired.
    ``parser`` is ``rushes.cli.build_parser()``, passed in: the CLI must stay out of every stage fingerprint."""
    sub = next(a for a in parser._actions if getattr(a, "choices", None) and hasattr(a, "_name_parser_map"))  # noqa: SLF001
    run_flags = {s for a in sub.choices["run"]._actions for s in a.option_strings}  # noqa: SLF001
    from ..setkeys import is_safe_set_key  # noqa: PLC0415

    return {
        "feedback": FEEDBACK_LIVE and "feedback" in sub.choices,
        "outputs": True,  # GET /outputs and /media/.../file/{name}
        "frame_history": True,  # GET /frames and /media/.../live/{stage}/{k}.jpg (kept live frames)
        # the camera's corner can be pinned from the studio once camoverlay.corner is a reviewed key (SAFE_SET_KEYS)
        "cam_corner": is_safe_set_key("camoverlay.corner"),
        "draft": "--tier" in run_flags,
        "pause": hasattr(__import__("signal"), "SIGSTOP"),
        "lan": True,
        "open_folder": True,  # the API sets it per request: true only for a loopback client
        "signoff": True,  # run / rerun bodies take "signoff": true (hands-on: the render waits for sign-off)
        "new_take": True,  # POST /api/takes and GET /api/takes/{take}/files
        "upload": True,  # PUT /api/takes/{take}/upload/{name}
        "source_media": True,  # GET /media/{take}/source/{name} (Range) and .../poster.jpg: the take before any run
        "example": _example_bundled(),  # POST /api/takes/example: false in an install without the sample take
    }


SAMPLE_TAKE = "sample-take"


def example_source() -> Path:
    """The bundled CC0 sample take: rushes.examples.EXAMPLES_DIR / "sample-take" (a source checkout; not in a wheel).
    Computed here, not imported, so the contract pulls in no more modules (stage fingerprints stay small)."""
    return Path(__file__).resolve().parents[3] / "examples" / SAMPLE_TAKE


def _example_bundled() -> bool:
    return (example_source() / "take.mp4").is_file()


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
