"""Engine ports and the plugin API (DESIGN 8.6, ADR 0003, 0004, 0011)."""

from __future__ import annotations

import importlib

from .ports import (
    ENGINE_ERROR_KINDS,
    PERMISSIVE,
    PORTS,
    BoundEngine,
    Engine,
    EngineCtx,
    EngineError,
    FnEngine,
    Manifest,
    Port,
    is_permissive,
    port,
)
from .select import Engines, select

# Modules that define the ports and engines Rushes ships; their params go into the committed profile schema.
CORE_MODULES: tuple[str, ...] = (
    "rushes.engines.face",
    "rushes.engines.matte",
    "rushes.engines.matte_birefnet",
    "rushes.engines.matte_mediapipe",
    "rushes.engines.graphics",
    "rushes.engines.thumbnail_render",
    "rushes.engines.depth",
    "rushes.engines.asr",
)


def builtin_ports() -> list[Port]:
    for mod in CORE_MODULES:
        importlib.import_module(mod)
    return [p for p in PORTS.values() if p.core]


__all__ = [
    "ENGINE_ERROR_KINDS",
    "PERMISSIVE",
    "PORTS",
    "BoundEngine",
    "Engine",
    "EngineCtx",
    "EngineError",
    "Engines",
    "FnEngine",
    "Manifest",
    "Port",
    "builtin_ports",
    "is_permissive",
    "port",
    "select",
]
