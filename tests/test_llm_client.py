# tests/test_llm_client.py
import pytest
from insightgraph.llm.client import OllamaClient, OllamaUnavailable

class FakeResp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status
    def json(self):
        return self._payload
    def raise_for_status(self):
        if self.status_code >= 400:
            raise Exception("http error")

def test_generate_returns_text(monkeypatch):
    client = OllamaClient()
    monkeypatch.setattr(client._session, "post",
        lambda url, json, timeout: FakeResp({"response": "hi there"}))
    assert client.generate("say hi") == "hi there"

def test_embed_returns_vector(monkeypatch):
    client = OllamaClient()
    monkeypatch.setattr(client._session, "post",
        lambda url, json, timeout: FakeResp({"embedding": [0.1, 0.2, 0.3]}))
    assert client.embed("hello") == [0.1, 0.2, 0.3]

def test_health_check_raises_when_server_down(monkeypatch):
    client = OllamaClient()
    def boom(url, timeout):
        raise ConnectionError("refused")
    monkeypatch.setattr(client._session, "get", boom)
    with pytest.raises(OllamaUnavailable) as exc:
        client.health_check()
    assert "ollama" in str(exc.value).lower()
