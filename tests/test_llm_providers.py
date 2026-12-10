"""Offline unit tests for configurable Ollama and NVIDIA NIM LLM clients."""

from __future__ import annotations

import json
from unittest.mock import Mock

import httpx
import pytest

from book_analyzer import llm
from book_analyzer.llm import (
    MODEL,
    NVIDIA_ENDPOINT,
    NVIDIA_MODEL,
    ChatResult,
    LLMError,
    LLMTimeout,
    NvidiaNimClient,
    OllamaClient,
    OllamaError,
    OllamaTimeout,
    create_llm_client,
)


def _mock_http_response(status_code: int, body: dict | str) -> Mock:
    response = Mock()
    response.status_code = status_code
    if isinstance(body, dict):
        response.json.return_value = body
    else:
        response.json.side_effect = ValueError("invalid json")
        response.text = body
    return response


def test_exception_hierarchy_preserves_ollama_compatibility():
    assert issubclass(LLMError, OllamaError)
    assert issubclass(LLMTimeout, OllamaTimeout)
    assert issubclass(LLMTimeout, LLMError)
    assert issubclass(LLMTimeout, OllamaError)


def test_ollama_client_supports_custom_model_and_think_flag(monkeypatch):
    socket = Mock()
    socket.getresponse.return_value = Mock(
        status=200,
        read=Mock(return_value=b'{"done":true,"message":{"content":"{\\"destek\\":true}"}}'),
    )
    factory = Mock(return_value=socket)
    monkeypatch.setattr(llm, "HTTPConnection", factory)

    client = OllamaClient(30, context_limit=4096, model="custom-turkish:4b", think=True)
    assert client.model == "custom-turkish:4b"
    assert client.think is True
    assert client.chat("sistem", "soru", schema={"type": "object"}) == '{"destek":true}'

    payload = json.loads(socket.request.call_args.args[2])
    assert payload["model"] == "custom-turkish:4b"
    assert payload["think"] is True
    assert payload["keep_alive"] == llm.DEFAULT_KEEP_ALIVE
    assert payload["options"]["num_ctx"] == 4096
    factory.assert_called_once_with("127.0.0.1", 11434, timeout=30)
    socket.close.assert_called_once()


def test_ollama_client_404_reports_configured_model_and_rejects_blank_model(monkeypatch):
    socket = Mock()
    socket.getresponse.return_value = Mock(status=404, read=Mock(return_value=b"{}"))
    monkeypatch.setattr(llm, "HTTPConnection", Mock(return_value=socket))

    with pytest.raises(OllamaError, match="missing-model:4b"):
        OllamaClient(model="missing-model:4b").chat("s", "p", schema={})

    with pytest.raises(ValueError, match="model adı"):
        OllamaClient(model="   ")


def test_nvidia_nim_client_success_and_usage(monkeypatch):
    schema = {
        "type": "object",
        "properties": {"destek": {"type": "boolean"}},
        "required": ["destek"],
        "additionalProperties": False,
    }
    captured: dict[str, object] = {}

    def fake_post(url, *, headers, json, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        return _mock_http_response(
            200,
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": '{"destek":true}',
                            "reasoning_content": "kısa akıl yürütme",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 92, "completion_tokens": 140, "total_tokens": 232},
            },
        )

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    client = NvidiaNimClient(timeout=45.0, api_key="test-nim-key", temperature=0.1, max_tokens=512)
    result = client.chat_with_usage("Türkçe sistem", "Arılar ne taşır?", schema=schema)

    assert result == ChatResult('{"destek":true}', 92, 140)
    assert client.chat("Türkçe sistem", "Arılar ne taşır?", schema=schema) == '{"destek":true}'
    assert captured["url"] == NVIDIA_ENDPOINT
    assert captured["timeout"] == 45.0
    assert captured["headers"]["Authorization"] == "Bearer test-nim-key"
    payload = captured["json"]
    assert payload["model"] == NVIDIA_MODEL
    assert payload["temperature"] == 0.1
    assert payload["max_tokens"] == 512
    assert payload["stream"] is False
    assert payload["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "response", "strict": True, "schema": schema},
    }


def test_nvidia_nim_client_omits_response_format_when_schema_empty(monkeypatch):
    captured: dict[str, object] = {}

    def fake_post(url, *, headers, json, timeout):
        captured["json"] = json
        return _mock_http_response(
            200,
            {"choices": [{"finish_reason": "stop", "message": {"content": "Merhaba"}}]},
        )

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    client = NvidiaNimClient(api_key="test-nim-key")
    assert client.chat("sistem", "merhaba", schema=None) == "Merhaba"
    assert "response_format" not in captured["json"]


@pytest.mark.parametrize(
    ("raw_content", "expected"),
    [
        ('```json\n{"kanitlar": [{"kaynak_id": 1, "alinti": "Arılar polen taşır."}]}\n```',
         '{"kanitlar": [{"kaynak_id": 1, "alinti": "Arılar polen taşır."}]}'),
        ('```\n{"destek": false}\n```', '{"destek": false}'),
        ('<think>Önce soruyu inceleyeyim.</think>\n{"destek": true}', '{"destek": true}'),
        ('<THINK>Adım 1\nAdım 2</THINK>\n```json\n{"soru": "Arılar ne taşır?"}\n```',
         '{"soru": "Arılar ne taşır?"}'),
        ('Sonuç aşağıdadır:\n{"destek": true}\nTeşekkürler.', '{"destek": true}'),
    ],
)
def test_nvidia_nim_client_extracts_json_from_think_and_fences(monkeypatch, raw_content, expected):
    monkeypatch.setattr(
        llm.httpx,
        "post",
        lambda *args, **kwargs: _mock_http_response(
            200,
            {"choices": [{"finish_reason": "stop", "message": {"content": raw_content}}]},
        ),
    )
    client = NvidiaNimClient(api_key="test-nim-key")
    content = client.chat("sistem", "prompt", schema={"type": "object"})
    assert content == expected
    assert isinstance(json.loads(content), dict)


@pytest.mark.parametrize(
    ("status_code", "pattern"),
    [
        (401, "kimlik doğrulaması"),
        (403, "kimlik doğrulaması"),
        (404, "HTTP 404"),
        (429, "hız sınırına"),
        (500, "HTTP 500"),
    ],
)
def test_nvidia_nim_client_maps_http_errors(monkeypatch, status_code, pattern):
    monkeypatch.setattr(
        llm.httpx,
        "post",
        lambda *args, **kwargs: _mock_http_response(status_code, {"error": "fail"}),
    )
    client = NvidiaNimClient(api_key="test-nim-key")
    with pytest.raises(LLMError, match=pattern) as exc_info:
        client.chat("s", "p", schema={"type": "object"})
    assert isinstance(exc_info.value, OllamaError)


def test_nvidia_nim_client_maps_timeout_and_connection_errors(monkeypatch):
    def raise_timeout(*args, **kwargs):
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(llm.httpx, "post", raise_timeout)
    client = NvidiaNimClient(timeout=12.0, api_key="test-nim-key")
    with pytest.raises(LLMTimeout, match="12 saniyede zaman aşımına") as exc_info:
        client.chat("s", "p", schema={"type": "object"})
    assert isinstance(exc_info.value, OllamaTimeout)

    def raise_connect(*args, **kwargs):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(llm.httpx, "post", raise_connect)
    with pytest.raises(LLMError, match="bağlanılamadı"):
        client.chat("s", "p", schema={"type": "object"})


@pytest.mark.parametrize(
    "body",
    [
        "not-json",
        {},
        {"choices": []},
        {"choices": [{"finish_reason": "length", "message": {"content": '{"destek":'}}]},
        {"choices": [{"finish_reason": "stop", "message": {"content": ""}}]},
        {"choices": [{"finish_reason": "stop", "message": {"content": "<think>sadece düşünce</think>"}}]},
    ],
)
def test_nvidia_nim_client_rejects_malformed_or_truncated_responses(monkeypatch, body):
    monkeypatch.setattr(
        llm.httpx,
        "post",
        lambda *args, **kwargs: _mock_http_response(200, body),
    )
    client = NvidiaNimClient(api_key="test-nim-key")
    with pytest.raises(LLMError, match="geçerli bir sohbet yanıtı"):
        client.chat("s", "p", schema={"type": "object"})


def test_nvidia_nim_client_reads_key_from_env_and_dotenv_and_rejects_missing(monkeypatch, tmp_path):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    missing_env = tmp_path / ".env"
    with pytest.raises(LLMError, match="NVIDIA_API_KEY"):
        NvidiaNimClient(env_path=missing_env)

    missing_env.write_text('# comment\nexport NVIDIA_API_KEY="dotenv-test-key"\n', encoding="utf-8")
    from_dotenv = NvidiaNimClient(env_path=missing_env)
    assert from_dotenv._api_key == "dotenv-test-key"

    monkeypatch.setenv("NVIDIA_API_KEY", "env-test-key")
    from_env = NvidiaNimClient(env_path=missing_env)
    assert from_env._api_key == "env-test-key"


def test_nvidia_nim_client_validates_init_arguments():
    with pytest.raises(ValueError, match="zaman aşımı"):
        NvidiaNimClient(timeout=0, api_key="test-nim-key")
    with pytest.raises(ValueError, match="temperature"):
        NvidiaNimClient(temperature=-0.5, api_key="test-nim-key")
    with pytest.raises(ValueError, match="max_tokens"):
        NvidiaNimClient(max_tokens=0, api_key="test-nim-key")
    with pytest.raises(ValueError, match="max_tokens"):
        NvidiaNimClient(max_tokens=True, api_key="test-nim-key")
    with pytest.raises(ValueError, match="model adı"):
        NvidiaNimClient(model=" ", api_key="test-nim-key")


def test_create_llm_client_defaults_and_env_overrides(monkeypatch, tmp_path):
    monkeypatch.delenv("BOOK_ANALYZER_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("BOOK_ANALYZER_LLM_MODEL", raising=False)
    monkeypatch.delenv("BOOK_ANALYZER_OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)

    default_client = create_llm_client(context_limit=4096)
    assert isinstance(default_client, OllamaClient)
    assert default_client.model == MODEL
    assert default_client.context_limit == 4096

    monkeypatch.setenv("BOOK_ANALYZER_OLLAMA_MODEL", "alt-ollama:4b")
    ollama_env = create_llm_client()
    assert isinstance(ollama_env, OllamaClient)
    assert ollama_env.model == "alt-ollama:4b"

    monkeypatch.setenv("BOOK_ANALYZER_LLM_PROVIDER", "nvidia")
    monkeypatch.setenv("BOOK_ANALYZER_LLM_MODEL", "custom/nim-model")
    monkeypatch.setenv("NVIDIA_API_KEY", "env-key")
    nvidia_env = create_llm_client(max_tokens=768, timeout=60.0)
    assert isinstance(nvidia_env, NvidiaNimClient)
    assert nvidia_env.model == "custom/nim-model"
    assert nvidia_env.max_tokens == 768
    assert nvidia_env.timeout == 60.0

    explicit_ollama = create_llm_client(provider="ollama", model="qwen3:4b")
    assert isinstance(explicit_ollama, OllamaClient)
    assert explicit_ollama.model == "qwen3:4b"

    explicit_nvidia = create_llm_client(
        provider="nvidia", model=NVIDIA_MODEL, api_key="explicit-key", env_path=tmp_path / ".env",
    )
    assert isinstance(explicit_nvidia, NvidiaNimClient)
    assert explicit_nvidia.model == NVIDIA_MODEL

    with pytest.raises(ValueError, match="Desteklenmeyen LLM sağlayıcısı"):
        create_llm_client(provider="unknown")
