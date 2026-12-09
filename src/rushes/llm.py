"""Pluggable LLM providers. Optional: with provider = "none" every stage uses its deterministic fallback.

Every model output is parsed and validated by code before it is used (see validate_json and each caller). Providers:
  openai-compatible  any local server with /v1/chat/completions: llama.cpp server, Ollama, vLLM, LM Studio (default)
  openai             api.openai.com with the key in [llm] api_key_env
  anthropic          the official Anthropic SDK (pip install "rushes[llm-anthropic]"), key in api_key_env or the SDK's own auth
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any, Callable

import jsonschema

from .util import extract_json, log


class LLMError(Exception):
    pass


class Provider:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg

    @property
    def enabled(self) -> bool:
        return self.cfg.get("provider", "none") != "none"

    def complete(self, system: str, user: str) -> str:
        p = self.cfg.get("provider", "none")
        if p == "none":
            raise LLMError('no LLM provider configured ([llm] provider = "none")')
        if p in ("openai-compatible", "openai"):
            return self._openai(system, user, p)
        if p == "anthropic":
            return self._anthropic(system, user)
        raise LLMError(f"unknown provider {p}")

    def _key(self) -> str | None:
        env = self.cfg.get("api_key_env") or ""
        return os.environ.get(env) if env else None

    def _openai(self, system: str, user: str, p: str) -> str:
        base = (self.cfg.get("base_url") or "").rstrip("/") if p == "openai-compatible" else "https://api.openai.com/v1"
        if not self.cfg.get("model") and p == "openai":
            raise LLMError("[llm] model is required for provider openai")
        body = json.dumps(
            {
                "model": self.cfg.get("model") or "local",
                "temperature": 0.1,
                "max_tokens": int(self.cfg.get("max_tokens", 1500)),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            }
        ).encode()
        headers = {"content-type": "application/json"}
        key = self._key()
        if key:
            headers["authorization"] = f"Bearer {key}"
        req = urllib.request.Request(f"{base}/chat/completions", data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=int(self.cfg.get("timeout", 300))) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"]
        except Exception as e:  # noqa: BLE001
            raise LLMError(f"{p} request to {base} failed: {e}") from e

    def _anthropic(self, system: str, user: str) -> str:
        try:
            import anthropic  # noqa: PLC0415
        except ImportError as e:
            raise LLMError('provider anthropic needs: pip install "rushes[llm-anthropic]"') from e
        if not self.cfg.get("model"):
            raise LLMError("[llm] model is required for provider anthropic (e.g. claude-opus-5-5)")
        key = self._key()
        client = (
            anthropic.Anthropic(api_key=key, timeout=float(self.cfg.get("timeout", 300)))
            if key
            else anthropic.Anthropic(timeout=float(self.cfg.get("timeout", 300)))
        )
        try:
            msg = client.messages.create(
                model=self.cfg["model"],
                max_tokens=int(self.cfg.get("max_tokens", 1500)),
                system=system,
                messages=[{"role": "user", "content": user}],
            )
        except anthropic.APIError as e:
            raise LLMError(f"anthropic request failed: {e}") from e
        if msg.stop_reason == "refusal":
            raise LLMError("anthropic declined the request (stop_reason=refusal)")
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


def ask_json(
    provider: Provider, system: str, user: str, schema: dict, check: Callable[[Any], list[str]] | None = None, retries: int = 1
) -> Any:
    """Ask for JSON, validate it against a JSON Schema and an optional code check; one repair round with the reasons.
    Raises LLMError when the output never validates (callers then use their deterministic fallback)."""
    msg = user
    last: list[str] = []
    for attempt in range(retries + 1):
        txt = provider.complete(system, msg)
        try:
            data = extract_json(txt)
            jsonschema.validate(data, schema)
            problems = check(data) if check else []
        except (ValueError, jsonschema.ValidationError) as e:
            problems = [str(e).splitlines()[0]]
            data = None
        if not problems:
            return data
        last = problems
        log(f"llm: reply failed validation (attempt {attempt + 1}): {problems[:3]}")
        msg = (
            user
            + "\n\nYour previous reply was rejected by the validator. Fix these and reply with JSON only:\n- "
            + "\n- ".join(problems[:10])
        )
    raise LLMError(f"LLM output failed validation: {last[:5]}")
