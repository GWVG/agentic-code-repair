"""Tests for `student.llm_client`.

These tests focus on deterministic behavior by mocking HTTP calls rather than
using real provider requests.
"""

from __future__ import annotations

from typing import Callable

import httpx
import pytest

from student import llm_client as llm_mod
from student.llm_client import LLMClient, LLMError, PromptTooLargeError


def _mk_response(status_code: int, payload: dict) -> httpx.Response:
    """Build an httpx response object suitable for raise_for_status()."""
    request = httpx.Request(
        "POST", "https://openrouter.ai/api/v1/chat/completions"
    )
    return httpx.Response(status_code, json=payload, request=request)


class _FakeClient:
    """Reusable fake replacement for `httpx.Client` in tests."""

    responder: Callable[[str, dict, dict], httpx.Response]

    def __init__(self, timeout: float) -> None:
        self.timeout = timeout

    def __enter__(self) -> "_FakeClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False

    def post(
        self, endpoint: str, json: dict, headers: dict
    ) -> httpx.Response:
        return type(self).responder(endpoint, json, headers)


def test_load_keys_from_provider_specific_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEYS", "or_key_1,or_key_2")
    monkeypatch.setenv("GROQ_API_KEYS", "groq_key")

    client = LLMClient("https://openrouter.ai/api/v1")

    assert client._provider_state.keys == ["or_key_1", "or_key_2"]


def test_missing_provider_env_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEYS", raising=False)

    with pytest.raises(LLMError, match="GROQ_API_KEYS"):
        LLMClient("https://api.groq.com/openai/v1")


def test_groq_default_max_completion_tokens_is_smaller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEYS", "groq_key")

    client = LLMClient("https://api.groq.com/openai/v1")

    assert client.default_max_completion_tokens() == 512


def test_complete_success_parses_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEYS", "or_key_1")
    response = _mk_response(
        200,
        {
            "choices": [{"message": {"content": "  ok  "}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3},
        },
    )

    _FakeClient.responder = staticmethod(
        lambda endpoint, json, headers: response
    )
    monkeypatch.setattr(llm_mod.httpx, "Client", _FakeClient)

    client = LLMClient("https://openrouter.ai/api/v1")
    text, tin, tout, ms, retries = client.complete(
        messages=[{"role": "user", "content": "hi"}],
        model="demo",
        stop_sequences=["<end_code>"],
        max_tokens=32,
    )

    assert text == "ok"
    assert tin == 12
    assert tout == 3
    assert retries == 0
    assert ms >= 0


def test_complete_handles_null_message_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEYS", "or_key_1")
    response = _mk_response(
        200,
        {
            "choices": [{"message": {"content": None}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 0},
        },
    )

    _FakeClient.responder = staticmethod(
        lambda endpoint, json, headers: response
    )
    monkeypatch.setattr(llm_mod.httpx, "Client", _FakeClient)

    client = LLMClient("https://openrouter.ai/api/v1")
    text, tin, tout, ms, retries = client.complete(
        messages=[{"role": "user", "content": "hi"}],
        model="demo",
        stop_sequences=["<end_code>"],
        max_tokens=32,
    )

    assert text == ""
    assert tin == 7
    assert tout == 0
    assert retries == 0
    assert ms >= 0


def test_complete_retries_on_429_and_rotates_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEYS", "key_a,key_b")

    responses = [
        _mk_response(429, {"error": {"message": "rate limit"}}),
        _mk_response(
            200,
            {
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        ),
    ]
    auth_headers: list[str] = []

    def responder(endpoint: str, json: dict, headers: dict) -> httpx.Response:
        auth_headers.append(headers["Authorization"])
        return responses.pop(0)

    _FakeClient.responder = staticmethod(responder)
    monkeypatch.setattr(llm_mod.httpx, "Client", _FakeClient)

    client = LLMClient("https://openrouter.ai/api/v1")
    text, _, _, _, retries = client.complete(
        messages=[{"role": "user", "content": "hi"}],
        model="demo",
        stop_sequences=["<end_code>"],
        max_tokens=16,
    )

    assert text == "ok"
    assert retries == 1
    assert len(auth_headers) == 2
    assert auth_headers[0] != auth_headers[1]


def test_complete_raises_after_retries_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEYS", "key_a,key_b")

    _FakeClient.responder = staticmethod(
        lambda endpoint, json, headers: _mk_response(
            500,
            {"error": "server"},
        )
    )
    monkeypatch.setattr(llm_mod.httpx, "Client", _FakeClient)

    client = LLMClient("https://openrouter.ai/api/v1")

    with pytest.raises(LLMError, match="failed after 4 retries"):
        client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="demo",
            stop_sequences=["<end_code>"],
            max_tokens=16,
        )


def test_complete_raises_prompt_too_large_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEYS", "groq_key")

    calls = {"count": 0}

    def responder(endpoint: str, json: dict, headers: dict) -> httpx.Response:
        calls["count"] += 1
        return _mk_response(
            413,
            {"error": {"message": "Limit 6000, Requested 6646"}},
        )

    _FakeClient.responder = staticmethod(responder)
    monkeypatch.setattr(llm_mod.httpx, "Client", _FakeClient)

    client = LLMClient("https://api.groq.com/openai/v1")

    with pytest.raises(PromptTooLargeError, match="Request too large"):
        client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="demo",
            stop_sequences=["<end_code>"],
            max_tokens=512,
        )

    assert calls["count"] == 1
