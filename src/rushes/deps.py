"""The component registry and its update tracker (`rushes deps check|bump|docs`).

components/registry.yaml lists every third-party tool, library, model and skill Rushes uses or recommends, with its
licence tier, hardware backends and the exact place to poll for a new release. `deps check` queries every source
without API keys (git ls-remote, PyPI JSON, npm registry, Debian sources, Docker Hub, Hugging Face) and reports the
pinned vs latest version; `deps bump <id>` rewrites the pin in place (comments preserved). The nightly workflow runs
both, then the test take through the QA gates, and opens a PR.
"""

from __future__ import annotations

import json
import re
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

PRE = re.compile(r"(rc|beta|alpha|dev|pre|nightly|canary|next)", re.I)


def registry_path(*, pkg_dir: Path | None = None) -> Path:
    """The component registry: the copy packaged in the wheel (``rushes/data/registry.yaml``), else the source
    checkout's ``components/registry.yaml`` (``pkg_dir`` is ``<checkout>/src/rushes``), else ``components/registry.yaml``
    in the working folder. ``pkg_dir`` (default: this package's folder) is for tests."""
    pkg = (pkg_dir or Path(__file__).resolve().parent).resolve()
    for p in [
        pkg / "data" / "registry.yaml",
        pkg.parents[1] / "components" / "registry.yaml",
        Path.cwd() / "components" / "registry.yaml",
    ]:
        if p.exists():
            return p
    raise FileNotFoundError(
        "registry.yaml not found: not packaged with rushes (reinstall the wheel) and no components/registry.yaml in a "
        "source checkout or the working folder"
    )


def load(path: Path | None = None) -> list[dict]:
    d = yaml.safe_load((path or registry_path()).read_text())
    return d["components"]


def vkey(v: str) -> tuple:
    return tuple(int(x) if x.isdigit() else 0 for x in re.findall(r"\d+", v)[:4])


def version_of(s: str) -> str:
    m = re.search(r"v?(\d+(?:\.\d+)+)", str(s))
    return m.group(1) if m else str(s).split()[0] if s else ""


def _get(url: str, timeout: int = 20) -> Any:
    req = urllib.request.Request(url, headers={"user-agent": "rushes-deps-check", "accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _git(args: list[str]) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, timeout=60).stdout


def latest(src: dict) -> str:
    t, i = src.get("type"), src.get("id")
    if t in ("github", "gitlab"):
        host = "github.com" if t == "github" else "gitlab.com"
        tags = [ln.split("refs/tags/")[-1] for ln in _git(["ls-remote", "--tags", "--refs", f"https://{host}/{i}"]).splitlines()]
        tags = [x for x in tags if re.search(r"\d+\.\d+", x) and not PRE.search(x)]
        return version_of(max(tags, key=vkey)) if tags else ""
    if t == "github-commits":
        o = _git(["ls-remote", f"https://github.com/{i}", "HEAD"]).split()
        return o[0][:7] if o else ""
    if t == "pypi":
        return _get(f"https://pypi.org/pypi/{i}/json")["info"]["version"]
    if t == "npm":
        return _get(f"https://registry.npmjs.org/{i.replace('/', '%2F')}/latest")["version"]
    if t == "debian":
        d = _get(f"https://sources.debian.org/api/src/{i}/")
        if "versions" not in d:
            raise LookupError(d.get("error", "package not found in Debian"))
        vs = d["versions"]
        stable = [v for v in vs if "trixie" in v.get("suites", [])] or vs
        return stable[0]["version"]
    if t == "docker":
        d = _get(f"https://hub.docker.com/v2/repositories/{i}/tags?page_size=100&ordering=last_updated")
        tags = [r["name"] for r in d.get("results", []) if re.fullmatch(r"v?\d+(\.\d+)+", r["name"])]
        return max(tags, key=vkey) if tags else ""
    if t == "hf":
        return _get(f"https://huggingface.co/api/models/{i}")["sha"][:7]
    return ""


def check_one(c: dict) -> dict:
    src = c.get("update_source") or {}
    row = {
        "id": c["id"],
        "name": c["name"],
        "tier": c.get("licence_fit_for_core"),
        "source": f"{src.get('type')}:{src.get('id')}",
        "pinned": str(c.get("pinned_version", "")),
        "latest": "",
        "status": "skip",
    }
    if src.get("type") in (None, "manual", "none"):
        return row
    try:
        row["latest"] = latest(src)
    except Exception as e:  # noqa: BLE001
        row["status"], row["error"] = "error", f"{type(e).__name__}: {e}"[:200]
        return row
    pv = version_of(row["pinned"]) if src["type"] not in ("github-commits", "hf") else row["pinned"][:7]
    lv = row["latest"]
    if not lv:
        row["status"] = "unknown"
    elif src["type"] in ("github-commits", "hf"):
        row["latest"] = lv[:7]
        row["status"] = "current" if pv == lv[:7] else "outdated"
    else:
        row["status"] = "current" if vkey(pv) >= vkey(version_of(lv)) else "outdated"
    # only pins that are a bare version or commit are bumped unattended; annotated pins need a person
    pin = row["pinned"].strip().lstrip("v")
    clean = bool(re.fullmatch(r"\d+(\.\d+)*", pin) or re.fullmatch(r"[0-9a-f]{7,40}", pin))
    row["auto_bump"] = row["status"] == "outdated" and clean and row["tier"] in ("core", "plugin")
    return row


def check(ids: list[str] | None = None, tiers: list[str] | None = None, workers: int | None = None) -> list[dict]:
    comps = [c for c in load() if (not ids or c["id"] in ids) and (not tiers or c.get("licence_fit_for_core") in tiers)]
    if workers is None:
        from .compute import thread_count  # noqa: PLC0415

        workers = thread_count()
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(check_one, comps))


def bump(cid: str, version: str, path: Path | None = None) -> tuple[str, str]:
    """Rewrite one component's pinned_version line in place; returns (old, new)."""
    p = path or registry_path()
    lines = p.read_text().splitlines(keepends=True)
    start = next((k for k, ln in enumerate(lines) if re.match(rf"^- id: ['\"]?{re.escape(cid)}['\"]?\s*$", ln)), None)
    if start is None:
        raise KeyError(f"no component with id {cid}")
    for k in range(start + 1, len(lines)):
        if lines[k].startswith("- id:"):
            break
        m = re.match(r"^(\s+pinned_version:\s*)(.*)$", lines[k])
        if m:
            old = m.group(2).strip().strip('"')
            lines[k] = f'{m.group(1)}"{version}"\n'
            p.write_text("".join(lines))
            return old, version
    raise KeyError(f"{cid} has no pinned_version line")


def docs_markdown(comps: list[dict] | None = None) -> dict[str, str]:
    """One markdown page per stage, generated from the registry (docs/components/<stage>.md)."""
    comps = comps or load()
    by: dict[str, list[dict]] = {}
    for c in comps:
        by.setdefault(c["stage"], []).append(c)
    pages = {}
    index = [
        "# Components",
        "",
        "Generated from `components/registry.yaml` by `rushes deps docs`. Do not edit by hand.",
        "",
        "| Stage | Components |",
        "|---|---|",
    ]
    for st, cs in by.items():
        slug = re.sub(r"[^a-z0-9]+", "-", st.lower()).strip("-")
        index.append(f"| [{st}]({slug}.md) | {', '.join(c['name'].split(' (')[0] for c in cs)} |")
        md = [
            f"# {st}",
            "",
            "Generated from `components/registry.yaml`. Licence tiers: **core** (may be a hard dependency or a called program), "
            "**plugin** (opt-in, user-installed, out of process), **reference** (ideas only), **exclude** (not used).",
            "",
        ]
        for c in cs:
            src = c.get("update_source") or {}
            md += [
                f"## {c['name']}",
                "",
                f"- **Tier:** {c.get('licence_fit_for_core')}"
                + (f" (flags: {', '.join(c.get('licence_flags') or [])})" if c.get("licence_flags") else ""),
                f"- **Licence:** {c.get('licence')}",
                f"- **Pinned:** `{c.get('pinned_version')}`  **Update source:** `{src.get('type')}:{src.get('id')}`",
                f"- **Repo:** {c.get('repo')}" + (f"  **Home:** {c['homepage']}" if c.get("homepage") else ""),
                f"- **Install:** `{c.get('install')}`" if c.get("install") else "",
                f"- **Used by:** {', '.join(c.get('used_by') or [])}  **Formats:** {', '.join(c.get('format_coverage') or [])}  "
                f"**Hardware:** {', '.join(c.get('hardware_profiles') or [])}",
                f"- **Fallback:** {c.get('fallback')}" if c.get("fallback") else "",
                "",
                (c.get("notes") or "").strip(),
                "",
            ]
        pages[f"{slug}.md"] = "\n".join(x for x in md if x is not None) + "\n"
    pages["README.md"] = "\n".join(index) + "\n"
    return pages
