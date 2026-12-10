import pytest

from src.pipeline import gemini


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    gemini.reset()
    monkeypatch.setattr(gemini.time, "sleep", lambda s: None)
    yield
    gemini.reset()


def _ok(text):
    return _Resp(200, {"candidates": [{"content": {"parts": [{"text": text}]}}]})


class _Resp:
    def __init__(self, code, data, headers=None):
        self.status_code, self._data = code, data
        self.text = str(data)
        self.headers = headers or {}

    def json(self):
        return self._data


def test_no_key_raises(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(gemini.GeminiError, match="GEMINI_API_KEY"):
        gemini.generate("hi")


def test_parses_text_and_sends_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    seen = {}

    def fake_post(url, json, timeout, headers):
        seen.update(url=url, headers=headers, body=json)
        return _Resp(200, {"candidates": [{"content": {"parts": [{"text": "Có 44 kcal [IMG-2965]."}]}}]})
    monkeypatch.setattr(gemini.requests, "post", fake_post)
    assert gemini.generate("q") == "Có 44 kcal [IMG-2965]."
    assert seen["headers"]["x-goog-api-key"] == "k" and "key=" not in seen["url"]
    assert seen["body"]["generationConfig"]["temperature"] == 0


def test_http_error_message(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(gemini.requests, "post",
                        lambda *a, **k: _Resp(429, {"error": {"message": "quota exceeded"}}))
    with pytest.raises(gemini.GeminiError, match="429.*quota"):
        gemini.generate("q")


def test_thinking_fallback(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    calls = []

    def fake_post(url, json, timeout, headers):
        calls.append(dict(json["generationConfig"]))
        if len(calls) == 1:
            return _Resp(400, {"error": {"message": "thinking budget not supported"}})
        return _ok("ok")
    monkeypatch.setattr(gemini.requests, "post", fake_post)
    assert gemini.generate("q") == "ok"
    assert "thinkingConfig" in calls[0] and "thinkingConfig" not in calls[1]


def test_cache_avoids_second_request(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    calls = []
    monkeypatch.setattr(gemini.requests, "post", lambda *a, **k: calls.append(1) or _ok("x"))
    assert gemini.generate("same") == gemini.generate("same") == "x"
    assert len(calls) == 1


def test_self_rate_limit(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("GEMINI_RPM", "2")
    monkeypatch.setenv("GEMINI_MAX_WAIT", "0")
    monkeypatch.setattr(gemini.requests, "post", lambda *a, **k: _ok("x"))
    gemini.generate("a"); gemini.generate("b")
    with pytest.raises(gemini.RateLimited, match="2 request/phút"):
        gemini.generate("c")


def test_429_short_delay_retries(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    rs = [_Resp(429, {"error": {"message": "rate", "details": [{"retryDelay": "3s"}]}}), _ok("ok")]
    monkeypatch.setattr(gemini.requests, "post", lambda *a, **k: rs.pop(0))
    assert gemini.generate("q") == "ok"


def test_daily_quota_blocks_without_more_requests(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    calls = []

    def fake_post(*a, **k):
        calls.append(1)
        return _Resp(429, {"error": {"message": "Quota exceeded for GenerateRequestsPerDay"}})
    monkeypatch.setattr(gemini.requests, "post", fake_post)
    with pytest.raises(gemini.RateLimited, match="theo ngày"):
        gemini.generate("q1")
    with pytest.raises(gemini.RateLimited, match="tạm ngừng"):
        gemini.generate("q2")
    assert len(calls) == 1  # lượt sau không gửi request


def test_pipeline_falls_back_to_local_llm(monkeypatch):
    from src.pipeline.rag import Pipeline
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    p = Pipeline.__new__(Pipeline)

    class _Reg:
        specs = {"qwen2.5-1.5b": {"kind": "x"}}

        def get(self, name):
            assert name == "qwen2.5-1.5b"
            raise RuntimeError("local-llm-called")
    p.reg = _Reg()
    with pytest.raises(RuntimeError, match="local-llm-called"):
        p.generate("gemini", "prompt")
    assert "GEMINI_API_KEY" in p.llm_fallback
