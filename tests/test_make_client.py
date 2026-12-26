"""Tests for make_client provider inference (llm.make_client)."""
from __future__ import annotations

import pytest

from promptquery.llm import LLMError, make_client


def test_bare_o4_model_infers_openai(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = make_client("o4-mini")
    assert client.name == "openai"
    assert client.model == "o4-mini"


def test_bare_gpt_model_infers_openai(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = make_client("gpt-4o")
    assert client.name == "openai"
    assert client.model == "gpt-4o"


def test_unknown_bare_model_still_raises():
    with pytest.raises(LLMError, match="Cannot infer provider"):
        make_client("mistral-large")


def test_temperature_defaults_to_zero(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert make_client("gpt-4o").temperature == 0


def test_temperature_is_passed_to_the_client(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert make_client("openai/gpt-4o", temperature=0.7).temperature == 0.7


class _FakeCompletions:
    def __init__(self):
        self.kwargs: dict = {}

    def create(self, **kwargs):
        self.kwargs = kwargs
        message = type("Message", (), {"content": "SELECT 1"})()
        choice = type("Choice", (), {"message": message})()
        return type("Response", (), {"choices": [choice]})()


def _openai_client_with_fake_api(monkeypatch, model: str, temperature: float):
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = make_client(model, temperature=temperature)
    completions = _FakeCompletions()
    client._client = type("Api", (), {"chat": type("Chat", (), {"completions": completions})()})()
    return client, completions


def test_openai_chat_model_sends_temperature(monkeypatch):
    client, completions = _openai_client_with_fake_api(monkeypatch, "gpt-4o", 0.7)
    client.generate("system", "user")
    assert completions.kwargs["temperature"] == 0.7
    assert completions.kwargs["seed"] == 0


def test_openai_reasoning_model_never_sends_temperature(monkeypatch):
    client, completions = _openai_client_with_fake_api(monkeypatch, "o4-mini", 0.7)
    client.generate("system", "user")
    assert "temperature" not in completions.kwargs
    assert "seed" not in completions.kwargs
