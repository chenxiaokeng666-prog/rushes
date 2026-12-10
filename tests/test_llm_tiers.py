"""The text model tier (rushes.llm): loopback detection, tier order, validated proposals, fast fallback, no keys."""

import json
import time

import pytest

from rushes import llm
from tests.fake_llm import FakeLLM, closed_port_url

SCHEMA = {"type": "object", "required": ["topic"], "properties": {"topic": {"type": "string"}}}


def _check(d):
    return [] if len(d["topic"].split()) >= 3 else ["topic needs 3+ words"]


@pytest.fixture
def detect_on(monkeypatch):
    monkeypatch.setenv(llm.DETECT_ENV, "1")
    llm.reset_probes()
    yield
    llm.reset_probes()


@pytest.fixture
def fake():
    f = FakeLLM()
    yield f
    f.close()


def test_suite_runs_with_detection_off():
    """CI stays deterministic: the test session turns loopback detection off unless a test turns it on."""
    assert llm.detect_local({"provider": "auto"})[0] is None
    assert llm.tiers({"provider": "auto"}) == ([], f"local detection off ({llm.DETECT_ENV}=0)")


def test_detects_a_loopback_endpoint_and_is_opt_out(detect_on, fake, monkeypatch):
    cfg = {"provider": "auto", "base_url": closed_port_url(), "local_urls": [fake.url]}
    url, model, why = llm.detect_local(cfg)
    assert (url, model) == (fake.url, "fake-local") and "answered" in why
    assert llm.Provider(cfg).enabled
    assert llm.detect_local({**cfg, "detect": False})[0] is None
    assert llm.tiers({**cfg, "provider": "none"})[0] == []
    monkeypatch.setenv(llm.DETECT_ENV, "0")
    assert llm.detect_local(cfg)[0] is None


def test_detection_never_leaves_the_machine(detect_on, monkeypatch):
    seen = []
    monkeypatch.setattr(llm, "probe", lambda u, t, strict: seen.append(u) or (True, None))
    cfg = {"provider": "auto", "base_url": "http://192.0.2.10:8080/v1", "local_urls": ["http://example.invalid/v1"]}
    assert llm.detect_local(cfg)[0] is None and seen == []
    assert llm.is_loopback("http://localhost:8080/v1") and llm.is_loopback("http://127.0.0.2:1/v1")
    assert not llm.is_loopback("http://127.example.org/v1")


def test_detection_is_cheap_when_nothing_listens(detect_on):
    t0 = time.perf_counter()
    cfg = {"provider": "auto", "base_url": closed_port_url(), "local_urls": [closed_port_url(), closed_port_url()]}
    assert llm.detect_local(cfg)[0] is None
    assert llm.detect_local(cfg)[0] is None  # cached: no second round of probes
    assert time.perf_counter() - t0 < 1.0


def test_local_proposal_accepted_without_any_key(detect_on, fake, monkeypatch):
    monkeypatch.setenv("SOME_PROVIDER_KEY", "planted-secret-value")
    fake.replies = [json.dumps({"topic": "Tracking temperature anomalies"})]
    cfg = {"provider": "anthropic", "model": "claude-x", "api_key_env": "SOME_PROVIDER_KEY", "base_url": fake.url,
           "local_urls": [], "timeout": 300}  # fmt: skip
    ans = llm.ask_tiers(cfg, "sys", "user", SCHEMA, _check)
    assert ans.data == {"topic": "Tracking temperature anomalies"} and ans.tier == "local"
    assert [a["tier"] for a in ans.attempts] == ["local"] and ans.attempts[0]["ok"]
    (req,) = fake.completions
    assert req["body"]["model"] == "fake-local"  # the hosted model name is never sent to the local server
    assert not {k.lower() for k in req["headers"]} & {"authorization", "x-api-key"}
    assert "planted-secret-value" not in json.dumps(ans.record())


def test_bad_local_proposal_is_rejected_then_next_tier(detect_on, fake, monkeypatch):
    fake.replies = [json.dumps({"topic": "have what"})]
    hosted = []
    monkeypatch.setattr(llm.Provider, "_anthropic", lambda self, s, u: hosted.append(u) or '{"topic": "A real topic line"}')
    cfg = {"provider": "anthropic", "model": "claude-x", "base_url": fake.url, "local_urls": []}
    ans = llm.ask_tiers(cfg, "sys", "user", SCHEMA, _check)
    assert len(fake.completions) == 2  # one repair round with the validator's reasons
    assert "rejected by the validator" in fake.completions[1]["body"]["messages"][1]["content"]
    assert ans.tier == "hosted" and ans.data["topic"] == "A real topic line" and len(hosted) == 1
    assert [(a["tier"], a["ok"]) for a in ans.attempts] == [("local", False), ("hosted", True)]
    assert "failed validation" in ans.attempts[0]["error"]


def test_bad_proposal_with_no_other_tier_keeps_rules(detect_on, fake):
    fake.replies = [json.dumps({"topic": "nope"})]
    ans = llm.ask_tiers({"provider": "auto", "base_url": fake.url, "local_urls": []}, "s", "u", SCHEMA, _check)
    assert ans.data is None and ans.tier is None and "no valid model proposal" in ans.why
    assert ans.record()["tier"] == "rules"


def test_endpoint_down_falls_back_without_delay(detect_on):
    """An explicitly configured local endpoint that is down costs one short probe, not llm.timeout."""
    cfg = {"provider": "openai-compatible", "base_url": closed_port_url(), "timeout": 300, "detect_timeout": 0.5}
    t0 = time.perf_counter()
    ans = llm.ask_tiers(cfg, "s", "u", SCHEMA, _check)
    assert time.perf_counter() - t0 < 1.0
    assert ans.data is None and "endpoint down" in ans.attempts[0]["error"]


def test_hosted_only_when_configured(detect_on):
    assert [t.name for t in llm.tiers({"provider": "auto", "local_urls": [], "base_url": ""})[0]] == []
    ts, _ = llm.tiers({"provider": "anthropic", "model": "m", "local_urls": [], "base_url": ""})
    assert [t.name for t in ts] == ["hosted"]


def test_auto_provider_serves_other_callers(detect_on, fake):
    """retakes and feedback use Provider directly: provider = auto talks to the detected local endpoint."""
    fake.replies = ['{"ok": true}']
    p = llm.Provider({"provider": "auto", "base_url": fake.url, "local_urls": []})
    assert p.enabled and p.complete("s", "u") == '{"ok": true}'
    with pytest.raises(llm.LLMError, match="no LLM provider"):
        llm.Provider({"provider": "auto", "base_url": closed_port_url(), "local_urls": []}).complete("s", "u")


@pytest.mark.parametrize("doc", [{"status": "ok"}, {"data": []}, {"data": [{"name": "x"}]}, {"data": "models"}, []])
def test_detection_needs_a_well_formed_model_list(detect_on, doc):
    """Something else listening on 8080/11434/1234 is never taken for an LLM: only {"data": [{"id": ...}]} counts."""
    f = FakeLLM(models_doc=doc)
    try:
        assert llm.detect_local({"provider": "auto", "base_url": f.url, "local_urls": []})[0] is None
        assert f.completions == []
    finally:
        f.close()


def test_agent_sessions_never_detect(detect_on, fake, monkeypatch):
    """RUSHES_AGENT_GUARD=1: a transcript goes to a local model only when the profile names one explicitly."""
    monkeypatch.setenv("RUSHES_AGENT_GUARD", "1")
    cfg = {"provider": "auto", "base_url": fake.url, "local_urls": []}
    url, _, why = llm.detect_local(cfg)
    assert url is None and "agent sessions" in why and fake.requests == []
    assert llm.tiers(cfg)[0] == [] and not llm.Provider(cfg).enabled
    ts, _ = llm.tiers({**cfg, "provider": "openai-compatible"})
    assert [t.name for t in ts] == ["local"]  # named outright: used


def test_detected_server_is_logged_once_with_url_and_model(detect_on, fake, monkeypatch):
    lines = []
    monkeypatch.setattr(llm, "log", lambda *a: lines.append(" ".join(map(str, a))))
    cfg = {"provider": "auto", "base_url": fake.url, "local_urls": []}
    for _ in range(3):
        assert llm.detect_local(cfg)[0] == fake.url
    found = [x for x in lines if "detected" in x]
    assert len(found) == 1 and fake.url in found[0] and "fake-local" in found[0]


def test_probe_answers_expire(detect_on, fake, monkeypatch):
    """One run sees one answer; a long-lived process (rushes serve) re-checks after PROBE_TTL_S."""
    now = [1000.0]
    monkeypatch.setattr(llm.time, "monotonic", lambda: now[0])
    cfg = {"provider": "auto", "base_url": fake.url, "local_urls": []}
    llm.detect_local(cfg)
    llm.detect_local(cfg)
    assert len([r for r in fake.requests if r["path"] == "/v1/models"]) == 1
    now[0] += llm.PROBE_TTL_S + 1
    llm.detect_local(cfg)
    assert len([r for r in fake.requests if r["path"] == "/v1/models"]) == 2


def test_reasoning_models_answer_without_thinking(detect_on, fake):
    """A reasoning model on llama-server spends max_tokens thinking unless asked not to (the rc1 local model did)."""
    fake.thinks = True
    fake.replies = [json.dumps({"topic": "Tracking temperature anomalies"})]
    cfg = {"provider": "openai-compatible", "base_url": fake.url}
    ans = llm.ask_tiers(cfg, "s", "u", SCHEMA, _check)
    assert ans.tier == "local" and fake.completions[0]["body"]["chat_template_kwargs"] == {"enable_thinking": False}
    ans = llm.ask_tiers({**cfg, "thinking": True}, "s", "u", SCHEMA, _check)
    assert ans.data is None and "reasoning only" in ans.attempts[0]["error"] and "llm.thinking" in ans.attempts[0]["error"]
