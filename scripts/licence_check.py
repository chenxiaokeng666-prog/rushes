#!/usr/bin/env python3
"""Licence check for optional extras: every installed distribution an extra pulls in (its whole dependency closure)
must carry a permissive licence (the project's licence rules: MIT / BSD / Apache / ISC / PSF / Unlicense / CC0 / HPND /
Zlib). Run in the environment where the extra is installed:

    uv sync --extra serve && uv run python scripts/licence_check.py serve [--json]

Exit 0 when every package passes, 1 when one does not (or has no licence metadata), 2 on usage errors. The licence
is read from the package metadata: License-Expression (SPDX) first, then the classifiers, then the License field.
No network use.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from importlib import metadata
from pathlib import Path

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ALLOWED = {
    "MIT", "MIT-0", "MIT-CMU", "BSD", "BSD-2-Clause", "BSD-3-Clause", "0BSD", "Apache-2.0", "ISC", "PSF-2.0",
    "Python-2.0", "Unlicense", "CC0-1.0", "HPND", "Zlib",
}  # fmt: skip
CLASSIFIERS = {
    "MIT License": "MIT",
    "MIT No Attribution License (MIT-0)": "MIT-0",
    "BSD License": "BSD",
    "Apache Software License": "Apache-2.0",
    "ISC License (ISCL)": "ISC",
    "Python Software Foundation License": "PSF-2.0",
    "The Unlicense (Unlicense)": "Unlicense",
    "CC0 1.0 Universal (CC0 1.0) Public Domain Dedication": "CC0-1.0",
    "Historical Permission Notice and Disclaimer (HPND)": "HPND",
    "zlib/libpng License": "Zlib",
}
FREE_TEXT = [  # a License field with free text, first match wins
    (r"^\s*(the\s+)?mit(\s+license)?\s*$", "MIT"),
    (r"^\s*(new\s+|modified\s+|3-clause\s+)?bsd(\s+license)?\s*$", "BSD"),
    (r"^\s*apache(\s+software)?(\s+license)?,?\s*(version\s*)?2(\.0)?\s*$", "Apache-2.0"),
    (r"^\s*isc(\s+license)?\s*$", "ISC"),
]


def licence_of(dist: metadata.Distribution) -> str | None:
    md = dist.metadata
    if md.get("License-Expression"):
        return md["License-Expression"].strip()
    found = [CLASSIFIERS.get(c.split(" :: ")[-1]) or c.split(" :: ")[-1] for c in md.get_all("Classifier") or [] if c.startswith("License ::")]
    found = [f for f in found if f not in ("OSI Approved",)]
    if found:
        return " OR ".join(sorted(set(found)))
    text = (md.get("License") or "").strip()
    if text and "\n" not in text and len(text) < 80:
        for pat, spdx in FREE_TEXT:
            if re.match(pat, text, re.I):
                return spdx
        return text
    return None


def allowed(expr: str | None) -> bool:
    """An SPDX-like expression passes when one side of every OR passes and every part of an AND passes."""
    if not expr:
        return False
    e = expr.replace("(", " ").replace(")", " ")
    for alt in re.split(r"\s+OR\s+", e, flags=re.I):
        parts = [p.strip() for p in re.split(r"\s+AND\s+", alt, flags=re.I)]
        if all(re.sub(r"\s+WITH\s+.*$", "", p, flags=re.I) in ALLOWED for p in parts if p):
            return True
    return False


def closure(reqs: list[str]) -> dict[str, metadata.Distribution]:
    env = default_environment()
    seen: dict[str, metadata.Distribution] = {}
    todo: list[tuple[Requirement, set[str]]] = [(Requirement(r), set()) for r in reqs]
    while todo:
        req, _ = todo.pop()
        if req.marker and not req.marker.evaluate({**env, "extra": ""}):
            continue
        name = canonicalize_name(req.name)
        if name in seen:
            continue
        try:
            dist = metadata.distribution(req.name)
        except metadata.PackageNotFoundError:
            raise SystemExit(f"licence check: {req.name} is not installed; install the extra first (uv sync --extra ...)") from None
        seen[name] = dist
        for r in dist.requires or []:
            rr = Requirement(r)
            if rr.marker and not rr.marker.evaluate({**env, "extra": ""}):
                continue
            todo.append((rr, set()))
        for extra in req.extras:
            for r in dist.requires or []:
                rr = Requirement(r)
                if rr.marker and rr.marker.evaluate({**env, "extra": extra}):
                    todo.append((Requirement(f"{rr.name}{rr.specifier}"), set()))
    return seen


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("extras", nargs="*", default=["serve"], help="optional extras of pyproject.toml (default: serve)")
    ap.add_argument("--pyproject", default=str(Path(__file__).resolve().parents[1] / "pyproject.toml"))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    proj = tomllib.loads(Path(a.pyproject).read_text())["project"]
    opt = proj.get("optional-dependencies", {})
    reqs: list[str] = []
    for x in a.extras:
        if x not in opt:
            print(f"licence check: no extra {x!r} in {a.pyproject}", file=sys.stderr)
            return 2
        reqs += opt[x]
    rows = []
    for name, dist in sorted(closure(reqs).items()):
        lic = licence_of(dist)
        rows.append({"package": name, "version": dist.version, "licence": lic, "ok": allowed(lic)})
    bad = [r for r in rows if not r["ok"]]
    if a.json:
        print(json.dumps({"extras": a.extras, "packages": rows, "ok": not bad}, indent=1))
    else:
        for r in rows:
            print(f"{'ok ' if r['ok'] else 'BAD'} {r['package']:<24} {r['version']:<12} {r['licence'] or '(no licence metadata)'}")
        print(f"licence check {'passed' if not bad else 'FAILED'}: {len(rows)} packages for extras {', '.join(a.extras)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
