#!/usr/bin/env python3
"""Release helpers for .github/workflows/release.yml (stdlib only, so the release job needs no install).

  release_notes.py version v0.3.0-rc.1        -> 0.3.0rc1   (git tag -> PEP 440 version)
  release_notes.py notes v0.3.0-rc.1 [FILE]   -> that version's CHANGELOG.md section body, for the GitHub Release

Tags are SemVer-style: vX.Y.Z, or vX.Y.Z-rc.N / -beta.N / -alpha.N for pre-releases, which map to the PEP 440
versions X.Y.ZrcN / bN / aN that pyproject.toml and the CHANGELOG headings (``## [X.Y.ZrcN] - YYYY-MM-DD``) use.
Exits 1 with a message when the tag does not parse or the section is missing or empty."""

from __future__ import annotations

import re
import sys
from pathlib import Path

_TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)(?:-(alpha|beta|rc)\.(\d+))?$")
_PRE = {"alpha": "a", "beta": "b", "rc": "rc"}


def tag_to_version(tag: str) -> str:
    """``v0.3.0-rc.1`` -> ``0.3.0rc1``; ``v1.2.3`` -> ``1.2.3``. ValueError for anything else."""
    m = _TAG.match(tag.strip())
    if not m:
        raise ValueError(f"tag {tag!r} is not vX.Y.Z or vX.Y.Z-(alpha|beta|rc).N")
    major, minor, patch, pre, n = m.groups()
    base = f"{int(major)}.{int(minor)}.{int(patch)}"
    return base + (f"{_PRE[pre]}{int(n)}" if pre else "")


def is_prerelease(version: str) -> bool:
    return bool(re.search(r"(a|b|rc)\d+$", version))


def changelog_section(text: str, version: str) -> str:
    """The body of the ``## [version]`` section (up to the next ``## `` heading), stripped. ValueError if absent/empty."""
    head = re.compile(rf"^## \[{re.escape(version)}\](?:\s|$)", re.M)
    m = head.search(text)
    if not m:
        raise ValueError(f"CHANGELOG has no '## [{version}]' section")
    start = text.find("\n", m.end() - 1)
    start = len(text) if start < 0 else start + 1
    nxt = re.compile(r"^## ", re.M).search(text, start)
    body = text[start : nxt.start() if nxt else len(text)].strip()
    if not body:
        raise ValueError(f"CHANGELOG section '## [{version}]' is empty")
    return body


def main(argv: list[str]) -> int:
    try:
        if len(argv) == 2 and argv[0] == "version":
            print(tag_to_version(argv[1]))
            return 0
        if len(argv) in (2, 3) and argv[0] == "notes":
            path = Path(argv[2] if len(argv) == 3 else "CHANGELOG.md")
            print(changelog_section(path.read_text(encoding="utf-8"), tag_to_version(argv[1])))
            return 0
    except (ValueError, OSError) as e:
        print(f"release_notes: {e}", file=sys.stderr)
        return 1
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
