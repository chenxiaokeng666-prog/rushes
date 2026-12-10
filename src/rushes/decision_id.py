"""Decision ids (``rushes.decision-id/1``): the stable, content-derived ids the review pack gives every decision.

A leaf module (standard library only) so that a stage which writes ids (cut's word-level trims) shares the scheme
without importing the review pack, and so without its code in the stage's fingerprint.
"""

from __future__ import annotations

import hashlib
import json
import math

ID_SCHEME = "rushes.decision-id/1"
HASH_LEN = 10  # hex digits of an id hash (lengthened on a clash)
REV_LEN = 8


def ms(t: float) -> int:
    """Seconds -> integer milliseconds. The rounding edge sits at x.4863 ms, not x.5: frame instants of 29.97 and
    59.94 fps land on exact half milliseconds, where float noise would otherwise round either way."""
    return math.floor(t * 1000 + 0.4863)


def canon(x: object) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(x: object) -> str:
    return hashlib.sha256(canon(x).encode()).hexdigest()


def decision_key(kind: str, key: list | tuple, n: int | None = None) -> str:
    """``<kind>:<first n (default HASH_LEN) hex digits of sha256(canonical JSON of key)>``."""
    return f"{kind}:{digest(list(key))[: n or HASH_LEN]}"


def rev_of(props: object) -> str:
    return digest(props)[:REV_LEN]
