"""Ollama backend tests against a local fake Ollama HTTP server (no real model needed)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from pydantic import BaseModel

from sherlock import config, llm, search


class Out(BaseModel):
    names: list[str]


class FakeOllama(BaseHTTPRequestHandler):
    requests: list = []
    replies: list = []

    def log_message(self, *a):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"models": [{"name": "llama3.2:3b"}, {"name": "bge-m3:latest"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.requests.append((self.path, body))
        if self.path == "/api/embed":
            self._send({"embeddings": [[float(len(t)), 1.0, 0.0] for t in body["input"]]})
        else:
            self._send({"message": {"content": FakeOllama.replies.pop(0)}, "done_reason": "stop"})


@pytest.fixture
def server():
    FakeOllama.requests, FakeOllama.replies = [], []
    srv = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_parse_sends_schema_policy_and_retries_invalid_json(server):
    o = llm.OllamaLLM(server, "llama3.2:3b")
    FakeOllama.replies = ["not json", json.dumps({"names": ["Anita Rao"]})]
    res = o.parse("Extract names.", [o.text_block(llm.wrap_untrusted("EV-1", "Anita Rao was there."))], Out)
    assert res.names == ["Anita Rao"]
    (_, first), (_, second) = FakeOllama.requests
    assert first["model"] == "llama3.2:3b" and first["format"]["properties"]["names"]["type"] == "array"
    assert first["options"]["temperature"] == 0 and "SECURITY POLICY" in first["messages"][0]["content"]
    assert "untrusted_evidence" in first["messages"][1]["content"]
    assert '"properties"' not in first["messages"][1]["content"]  # schema enforced via `format`, not prompt
    assert "invalid" in second["messages"][-1]["content"]  # retry feeds the error back


def test_images_require_a_vision_model(server):
    o = llm.OllamaLLM(server, "llama3.2:3b")
    assert not o.supports_vision
    with pytest.raises(llm.LLMUnavailable):
        o.parse("x", [o.image_block(b"\xff\xd8", "image/jpeg"), o.text_block("y")], Out)
    v = llm.OllamaLLM(server, "llama3.2:3b", vision_model="gemma3:4b")
    FakeOllama.replies = [json.dumps({"names": []})]
    v.parse("x", [v.image_block(b"\xff\xd8", "image/jpeg"), v.text_block("y")], Out)
    _, body = FakeOllama.requests[-1]
    assert body["model"] == "gemma3:4b" and body["messages"][1]["images"]


def test_get_llm_selects_ollama_and_degrades_gracefully(server, isolated):
    llm._llm_override = "unset"
    isolated.ollama_url, isolated.ollama_model = server, "llama3.2:3b"
    isolated.ollama_vision_model = "not-installed:1b"
    got = llm.get_llm()
    assert isinstance(got, llm.OllamaLLM) and not got.supports_vision  # missing vision model -> disabled
    isolated.ollama_model = "missing-model"
    assert llm.get_llm() is None                                       # missing text model -> rule-based
    isolated.ollama_url = "http://127.0.0.1:9"                          # unreachable -> rule-based
    assert llm.get_llm() is None
    llm.set_llm(None)


def test_ollama_embeddings(server):
    e = search.OllamaEmbedder(server, "bge-m3")
    v = e.embed(["a", "longer text"])
    assert v.shape == (2, 3) and abs(float((v[0] ** 2).sum()) - 1) < 1e-5


# ----------------------------------------------------------------- OpenAI-compatible backend
class FakeOpenAI(BaseHTTPRequestHandler):
    requests: list = []
    script: list = []   # list of (status, body)

    def log_message(self, *a):
        pass

    def _send(self, status, obj, headers=None):
        body = json.dumps(obj).encode()
        self.send_response(status)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        FakeOpenAI.requests.append(("GET", self.path, dict(self.headers), None))
        self._send(200, {"data": [{"id": "model-b"}, {"id": "model-a"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOpenAI.requests.append(("POST", self.path, dict(self.headers), body))
        status, obj = FakeOpenAI.script.pop(0)
        self._send(status, obj, {"retry-after": "0"} if status == 429 else None)


def _chat(content, finish="stop"):
    return (200, {"choices": [{"message": {"content": content}, "finish_reason": finish}]})


@pytest.fixture
def oai():
    FakeOpenAI.requests, FakeOpenAI.script = [], []
    srv = HTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_openai_compat_parse_retry_and_rate_limit(oai):
    o = llm.OpenAICompatLLM(oai, "sk-test", "model-a")
    FakeOpenAI.script = [(429, {"error": "slow down"}), _chat("```json\n{\"names\": [\"Rahul Verma\"]}\n```")]
    res = o.parse("Extract.", [o.text_block(llm.wrap_untrusted("EV-1", "Rahul Verma"))], Out)
    assert res.names == ["Rahul Verma"]
    _, path, headers, body = FakeOpenAI.requests[-1]
    assert path == "/v1/chat/completions" and headers["Authorization"] == "Bearer sk-test"
    assert body["model"] == "model-a" and body["response_format"]["type"] == "json_schema"
    assert "SECURITY POLICY" in body["messages"][0]["content"]
    assert o.list_models() == ["model-a", "model-b"]


def test_openai_compat_degrades_unsupported_response_format(oai):
    o = llm.OpenAICompatLLM(oai, "k", "model-a")
    FakeOpenAI.script = [(400, {"error": {"message": "response_format json_schema not supported"}}),
                         _chat("not json"), _chat(json.dumps({"names": []}))]
    assert o.parse("x", [o.text_block("y")], Out).names == []
    assert o.json_mode == "json_object"
    assert FakeOpenAI.requests[-1][3]["response_format"] == {"type": "json_object"}


def test_openai_compat_vision_and_settings(oai, isolated):
    o = llm.OpenAICompatLLM(oai, "k", "text-model", vision_model="vision-model")
    FakeOpenAI.script = [_chat(json.dumps({"names": []}))]
    o.parse("x", [o.image_block(b"\xff\xd8", "image/jpeg"), o.text_block("y")], Out)
    body = FakeOpenAI.requests[-1][3]
    assert body["model"] == "vision-model"
    assert body["messages"][1]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    llm._llm_override = "unset"
    isolated.llm_provider, isolated.openai_preset, isolated.openai_api_key = "openai_compat", "groq", "k"
    assert llm.get_llm() is None                       # model not chosen yet -> rule-based
    isolated.openai_model = "m"
    got = llm.get_llm()
    assert got.host == "api.groq.com" and not got.supports_vision
    llm.set_llm(None)


def test_daily_quota_fails_fast_and_trips_breaker(oai):
    o = llm.OpenAICompatLLM(oai, "k", "m")
    body = {"error": {"code": 429, "message": "You exceeded your current quota", "details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
         "violations": [{"quotaMetric": "generate_content_free_tier_requests",
                         "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "3600s"}]}}
    FakeOpenAI.script = [(429, body)]
    with pytest.raises(llm.QuotaExhausted, match="daily quota"):
        o.parse("x", [o.text_block("y")], Out)
    n = len(FakeOpenAI.requests)
    with pytest.raises(llm.QuotaExhausted):          # breaker: no further network calls
        o.parse("x", [o.text_block("y")], Out)
    assert len(FakeOpenAI.requests) == n


def test_per_minute_quota_waits_hinted_delay_then_succeeds(oai):
    o = llm.OpenAICompatLLM(oai, "k", "m")
    body = {"error": {"code": 429, "details": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"},
                                               {"retryDelay": "0.2s"}]}}
    FakeOpenAI.script = [(429, body), _chat(json.dumps({"names": ["A B"]}))]
    assert o.parse("x", [o.text_block("y")], Out).names == ["A B"]


def test_truncated_output_raises_without_pointless_retries(oai):
    o = llm.OpenAICompatLLM(oai, "k", "m")
    FakeOpenAI.script = [_chat('{"names": ["A', finish="length")]
    with pytest.raises(llm.TruncatedOutput):
        o.parse("x", [o.text_block("y")], Out)
    assert len([r for r in FakeOpenAI.requests if r[0] == "POST"]) == 1


def test_network_errors_are_retried(monkeypatch):
    import urllib.error
    import urllib.request
    calls = {"n": 0}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": '{"names": []}'}, "finish_reason": "stop"}]}).encode()

    def flaky(req, timeout=None):
        calls["n"] += 1
        if calls["n"] < 3:
            raise urllib.error.URLError("[Errno -2] Name or service not known")
        return Resp()
    monkeypatch.setattr(urllib.request, "urlopen", flaky)
    monkeypatch.setattr("time.sleep", lambda s: None)
    o = llm.OpenAICompatLLM("http://example.invalid/v1", "k", "m")
    assert o.parse("x", [o.text_block("y")], Out).names == [] and calls["n"] == 3
