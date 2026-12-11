"""Pluggable LLM providers. Optional: with provider = "none" every stage uses its deterministic fallback.

Every model output is parsed and validated by code before it is used (see ask_json and each caller). Providers:
  auto               (default) a local OpenAI-compatible server when one answers on the loopback interface, else none
  openai-compatible  any server with /v1/chat/completions: llama.cpp server, Ollama, vLLM, LM Studio
  openai             api.openai.com with the key in [llm] api_key_env
  anthropic          the official Anthropic SDK (pip install "rushes[llm-anthropic]"), key in api_key_env or the SDK's own auth

Text tiers (ADR 0002): rules run first and always give a result; then ``tiers`` lists who may propose, in order: a
**local** endpoint (``llm.base_url`` when the provider is openai-compatible, or one detected on loopback), then a
**hosted** provider when ``llm.provider`` names one. ``ask_tiers`` asks each in turn and returns the first proposal
that validates, with a record of every attempt. Detection is one ``GET <url>/models`` per loopback candidate with
``llm.detect_timeout``, cached per process and opt-out (``llm.detect = false`` or ``RUSHES_LLM_DETECT=0``). A local
tier is probed the same way before each request, so a down endpoint falls back at once. The detected local tier never
reads ``api_key_env`` and never sends an authorization header; attempt records and logs never hold headers or keys.
"""

from __future__ import annotations

import ipaddress
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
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
        p = self.cfg.get("provider", "none")
        if p == "auto":
            return detect_local(self.cfg)[0] is not None
        return p != "none"

    def complete(self, system: str, user: str) -> str:
        p = self.cfg.get("provider", "none")
        if p == "none":
            raise LLMError('no LLM provider configured ([llm] provider = "none")')
        if p == "auto":
            url, model, why = detect_local(self.cfg)
            if url is None:
                raise LLMError(f"no LLM provider: llm.provider = auto and {why}")
            return Provider(local_cfg(self.cfg, url, model)).complete(system, user)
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
        req_body: dict[str, Any] = {
            "model": self.cfg.get("model") or "local",
            "temperature": 0.1,
            "max_tokens": int(self.cfg.get("max_tokens", 1500)),
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if p == "openai-compatible":
            # reasoning models (Qwen3 and the like on llama.cpp / vLLM) otherwise spend max_tokens thinking and return an
            # empty answer; servers without chat templates ignore the field
            req_body["chat_template_kwargs"] = {"enable_thinking": bool(self.cfg.get("thinking", False))}
        body = json.dumps(req_body).encode()
        headers = {"content-type": "application/json"}
        key = self._key()
        if key:
            headers["authorization"] = f"Bearer {key}"
        req = urllib.request.Request(f"{base}/chat/completions", data=body, headers=headers)
        opener = _DIRECT if is_loopback(base) else urllib.request.build_opener()
        try:
            with opener.open(req, timeout=int(self.cfg.get("timeout", 300))) as r:
                choice = json.loads(r.read())["choices"][0]
        except Exception as e:  # noqa: BLE001
            raise LLMError(f"{p} request to {base} failed: {e}") from e
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        if not content.strip() and msg.get("reasoning_content"):
            raise LLMError(
                f"{p} model at {base} answered with reasoning only (finish_reason {choice.get('finish_reason')}): "
                "set llm.thinking = false or raise llm.max_tokens"
            )
        return content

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


# ------------------------------------------------------------------------------------------------------- text tiers
DETECT_ENV = "RUSHES_LLM_DETECT"  # "0" turns loopback detection off for the process (the test suite sets it)
DEFAULT_LOCAL_URLS = ("http://127.0.0.1:8080/v1", "http://127.0.0.1:11434/v1", "http://127.0.0.1:1234/v1")
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # loopback never goes through a proxy
PROBE_TTL_S = 300.0  # a cached answer is reused for this long: one run sees one answer, a long-lived server re-checks
_PROBES: dict[tuple[str, bool], tuple[float, bool, str | None]] = {}
_ANNOUNCED: set[tuple[str, str | None]] = set()
_PROBE_LOCK = threading.Lock()


def reset_probes() -> None:
    """Forget cached endpoint answers and announcements (tests; a server process after an endpoint comes up)."""
    with _PROBE_LOCK:
        _PROBES.clear()
        _ANNOUNCED.clear()


def is_loopback(url: str) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def probe(base_url: str, timeout: float, *, strict: bool) -> tuple[bool, str | None]:
    """(up, first model id) for an OpenAI-compatible base URL: one ``GET <base>/models``, cached for ``PROBE_TTL_S``.
    ``strict`` (detection): only a well-formed OpenAI-compatible model list counts (``{"data": [{"id": "<str>"},
    ...]}`` with at least one model), so an unrelated service on a well-known port is never taken for an LLM;
    otherwise any HTTP answer means the server is up."""
    base = base_url.rstrip("/")
    key = (base, strict)
    now = time.monotonic()
    with _PROBE_LOCK:
        hit = _PROBES.get(key)
        if hit and now - hit[0] < PROBE_TTL_S:
            return hit[1], hit[2]
    opener = _DIRECT if is_loopback(base) else urllib.request.build_opener()
    up, model = False, None
    try:
        req = urllib.request.Request(f"{base}/models", headers={"accept": "application/json"})
        with opener.open(req, timeout=timeout) as r:
            raw = r.read(1 << 16)
        try:
            doc = json.loads(raw)
            data = doc.get("data") if isinstance(doc, dict) else None
            items = data if isinstance(data, list) else []
            ids = [m["id"] for m in items if isinstance(m, dict) and isinstance(m.get("id"), str) and m["id"]]
            well_formed = bool(items) and len(ids) == len(items)
            up, model = (well_formed or not strict), (ids[0] if ids else None)
        except ValueError:
            up = not strict
    except urllib.error.HTTPError:
        up = not strict
    except Exception:  # noqa: BLE001 - refused, timed out, unreachable: down
        up = False
    with _PROBE_LOCK:
        _PROBES[key] = (now, up, model)
    return up, model


def detect_timeout(cfg: dict[str, Any]) -> float:
    return max(0.05, float(cfg.get("detect_timeout", 0.5)))


def detect_local(cfg: dict[str, Any]) -> tuple[str | None, str | None, str]:
    """(base_url, model id, why) of the first loopback OpenAI-compatible endpoint that answers; (None, None, why)
    when detection is off or nothing answers. Candidates: ``llm.base_url`` then ``llm.local_urls``; any that is not
    on the loopback interface is skipped (detection never reaches another machine)."""
    if os.environ.get(DETECT_ENV, "1").strip().lower() in ("0", "false", "no", "off"):
        return None, None, f"local detection off ({DETECT_ENV}=0)"
    if cfg.get("detect", True) is False:
        return None, None, "local detection off (llm.detect = false)"
    if os.environ.get("RUSHES_AGENT_GUARD") == "1":
        # agent sessions: transcripts go to a local model only when the profile names one (openai-compatible)
        return None, None, "local detection off in agent sessions (RUSHES_AGENT_GUARD=1)"
    urls = cfg.get("local_urls")
    cands = [cfg.get("base_url") or ""] + list(DEFAULT_LOCAL_URLS if urls is None else urls)
    seen: list[str] = []
    for u in cands:
        u = str(u).rstrip("/")
        if u and u not in seen and is_loopback(u):
            seen.append(u)
    t = detect_timeout(cfg)
    for u in seen:
        up, model = probe(u, t, strict=True)
        if up:
            with _PROBE_LOCK:
                first = (u, model) not in _ANNOUNCED
                _ANNOUNCED.add((u, model))
            if first:  # once per run: where transcripts will go
                log(f"llm: local model server detected at {u} (model {model}); text proposals are sent there")
            return u, model, f"local endpoint answered at {u}"
    return None, None, f"no local endpoint answered ({', '.join(seen) or 'no loopback candidates'})"


def local_cfg(cfg: dict[str, Any], url: str, model: str | None) -> dict[str, Any]:
    """The provider settings of a detected local tier: openai-compatible at ``url``, no key."""
    name = cfg.get("local_model") or (cfg.get("model") if cfg.get("provider") in ("auto", "openai-compatible") else "")
    return {**cfg, "provider": "openai-compatible", "base_url": url, "api_key_env": "", "model": name or model or "local"}


def local_endpoint(cfg: dict[str, Any]) -> str | None:
    """The local tier's base URL for a stage key: the configured openai-compatible URL, the detected one, or None."""
    p = cfg.get("provider", "auto")
    if p == "none":
        return None
    if p == "openai-compatible":
        return (cfg.get("base_url") or "").rstrip("/") or None
    return detect_local(cfg)[0]


@dataclass
class Tier:
    name: str  # "local" or "hosted"
    provider: Provider
    why: str  # how this tier was chosen (never a key)
    url: str | None = None  # probed before each request (local tiers)


def tiers(cfg: dict[str, Any]) -> tuple[list[Tier], str]:
    """(model tiers in the order they may propose, why there is no local tier or no tier at all)."""
    p = cfg.get("provider", "auto")
    if p == "none":
        return [], "llm.provider = none"
    out: list[Tier] = []
    note = ""
    if p == "openai-compatible":
        base = (cfg.get("base_url") or "").rstrip("/")
        out.append(Tier("local", Provider(cfg), f"llm.provider = openai-compatible at {base}", base or None))
    else:
        url, model, why = detect_local(cfg)
        if url:
            out.append(Tier("local", Provider(local_cfg(cfg, url, model)), why, url))
        else:
            note = why
        if p in ("openai", "anthropic"):
            out.append(Tier("hosted", Provider(cfg), f"llm.provider = {p}"))
    return out, note


@dataclass
class TierAnswer:
    data: Any  # the validated proposal, or None (callers keep their rules result)
    tier: str | None  # "local" / "hosted", or None
    why: str
    attempts: list[dict] = field(default_factory=list)  # {tier, why, ok, error, url, model}
    url: str | None = None  # the server that answered (None: hosted SDK or no answer)
    model: str | None = None  # the model name sent

    def record(self) -> dict:
        return {"tier": self.tier or "rules", "why": self.why, "attempts": self.attempts, "url": self.url, "model": self.model}

    def where(self) -> str:
        """Human text: "the local tier at <url> (model <m>)"."""
        at = f" at {self.url}" if self.url else ""
        return f"the {self.tier} tier{at} (model {self.model or 'default'})"


def ask_tiers(
    cfg: dict[str, Any],
    system: str,
    user: str,
    schema: dict,
    check: Callable[[Any], list[str]] | None = None,
    *,
    label: str = "llm",
    prefer_hosted: bool = False,
    retries: int = 1,
) -> TierAnswer:
    """Ask each tier in order for a proposal that passes ``schema`` and ``check`` (one repair round each); the first
    valid one wins. No tier, every tier down or every reply rejected: ``data`` is None and ``why`` says so."""
    ts, note = tiers(cfg)
    if prefer_hosted:
        ts.sort(key=lambda t: t.name != "hosted")
    attempts: list[dict] = []
    if not ts:
        return TierAnswer(None, None, f"no model tier ({note})", attempts)
    for t in ts:
        if t.url:
            up, model = probe(t.url, detect_timeout(cfg), strict=False)
            if not up:
                attempts.append({"tier": t.name, "why": t.why, "ok": False, "error": f"endpoint down at {t.url}"})
                log(f"{label}: {t.name} tier skipped (endpoint down at {t.url})")
                continue
            if model and not t.provider.cfg.get("model"):
                t.provider.cfg = {**t.provider.cfg, "model": model}
        model = t.provider.cfg.get("model") or None
        try:
            data = ask_json(t.provider, system, user, schema, check, retries=retries)
        except LLMError as e:
            msg = str(e)[:300]
            attempts.append({"tier": t.name, "why": t.why, "ok": False, "error": msg, "url": t.url, "model": model})
            log(f"{label}: {t.name} tier proposal rejected ({msg})")
            continue
        attempts.append({"tier": t.name, "why": t.why, "ok": True, "url": t.url, "model": model})
        why = f"{t.name} tier proposal passed validation ({t.why})"
        return TierAnswer(data, t.name, why, attempts, url=t.url, model=model)
    fails = "; ".join(f"{a['tier']}: {a['error']}" for a in attempts)
    return TierAnswer(None, None, f"no valid model proposal ({fails})" + (f"; {note}" if note else ""), attempts)
