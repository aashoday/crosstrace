import json

import httpx
import pytest

from crosstrace.autoannotate.provider import (
    OllamaProvider,
    PermanentProviderError,
    TransientProviderError,
    classify,
    parse_verdict,
)

GOOD = json.dumps(
    {
        "label": "related",
        "confidence": 0.8,
        "evidence": [],
        "explanation": "Same topic.",
    }
)


class FakeProvider:
    """Returns the scripted items in order. An exception item is raised."""

    name = "fake"

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def complete(self, system, user):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def run(script, **kwargs):
    provider = FakeProvider(script)
    delays = []
    verdict = classify(provider, "sys", "user", sleep=delays.append, **kwargs)
    return verdict, provider.calls, delays


def test_success_on_first_try():
    verdict, calls, delays = run([GOOD])
    assert verdict.label == "related"
    assert calls == 1
    assert delays == []


def test_transient_error_is_retried_with_growing_wait():
    error = TransientProviderError("rate limit")
    verdict, calls, delays = run([error, error, GOOD])
    assert verdict.label == "related"
    assert calls == 3
    assert delays == [2.0, 4.0]


def test_all_attempts_fail_returns_none_without_last_wait():
    error = TransientProviderError("server")
    verdict, calls, delays = run([error, error, error])
    assert verdict is None
    assert calls == 3
    assert delays == [2.0, 4.0]


def test_retry_after_is_used_and_capped():
    error = TransientProviderError("rate limit", retry_after=500)
    verdict, _, delays = run([error, GOOD], max_delay=30.0)
    assert verdict is not None
    assert delays == [30.0]


def test_invalid_output_is_retried():
    verdict, calls, delays = run(["not json", GOOD])
    assert verdict.label == "related"
    assert calls == 2
    assert delays == []


def test_invalid_output_every_time_returns_none():
    verdict, calls, _ = run(["bad", "{}", "[]"])
    assert verdict is None
    assert calls == 3


def test_permanent_error_stops_the_run():
    with pytest.raises(PermanentProviderError):
        run([PermanentProviderError("no model")])


def test_bad_max_attempts():
    with pytest.raises(ValueError):
        classify(FakeProvider([]), "s", "u", max_attempts=0)


def test_parse_verdict_accepts_code_fence():
    assert parse_verdict(f"```json\n{GOOD}\n```").label == "related"


def test_parse_verdict_rejects_bad_values():
    bad_label = GOOD.replace("related", "maybe")
    bad_confidence = GOOD.replace("0.8", "1.5")
    assert parse_verdict(bad_label) is None
    assert parse_verdict(bad_confidence) is None
    assert parse_verdict("") is None


def make_ollama(handler, **kwargs):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OllamaProvider("test-model", host="localhost:11434", client=client, **kwargs)


def test_ollama_success_and_request_body():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"content": GOOD}})

    provider = make_ollama(handler)
    assert provider.name == "ollama:test-model"
    assert provider.complete("sys", "user") == GOOD
    body = seen["body"]
    assert seen["url"] == "http://localhost:11434/api/chat"
    assert body["model"] == "test-model"
    assert body["stream"] is False
    assert body["options"]["temperature"] == 0
    assert body["options"]["seed"] == 42
    assert body["options"]["num_ctx"] == 8192
    assert body["format"]["type"] == "object"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


@pytest.mark.parametrize("status", [429, 500, 503])
def test_ollama_transient_status(status):
    provider = make_ollama(lambda request: httpx.Response(status))
    with pytest.raises(TransientProviderError):
        provider.complete("s", "u")


def test_ollama_permanent_status():
    provider = make_ollama(lambda request: httpx.Response(404, text="model not found"))
    with pytest.raises(PermanentProviderError):
        provider.complete("s", "u")


def test_ollama_not_running():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(PermanentProviderError):
        make_ollama(handler).complete("s", "u")


def test_ollama_timeout_is_transient():
    def handler(request):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(TransientProviderError):
        make_ollama(handler).complete("s", "u")


def test_ollama_odd_response_gives_empty_text():
    provider = make_ollama(lambda request: httpx.Response(200, json={"x": 1}))
    assert provider.complete("s", "u") == ""