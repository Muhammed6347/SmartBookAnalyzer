"""Call local Ollama or hosted NVIDIA NIM chat APIs with a shared interface."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from math import isfinite
from pathlib import Path

import httpx

MODEL = "qwen3:4b"
OLLAMA_HOST = "127.0.0.1"
OLLAMA_PORT = 11434
ENDPOINT = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/chat"
DEFAULT_KEEP_ALIVE = "15m"
NVIDIA_MODEL = "thinkingmachines/inkling-2-small"
NVIDIA_ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_CODE_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)


class OllamaError(RuntimeError):
    """An unsuccessful or malformed response from an LLM API."""


class LLMError(OllamaError):
    """An unsuccessful or malformed response from a configured LLM provider."""


class OllamaTimeout(OllamaError):
    """The local Ollama request exceeded its socket timeout."""


class LLMTimeout(OllamaTimeout, LLMError):
    """A configured LLM provider request exceeded its timeout."""


@dataclass(frozen=True)
class ChatResult:
    """Completed assistant message and the provider's optional token counters."""

    content: str
    prompt_tokens: int | None
    output_tokens: int | None


def _read_dotenv_value(path: Path, key: str) -> str | None:
    """Read one key from a simple .env file without external dependencies."""
    if not path.is_file():
        return None
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() != key:
            continue
        cleaned = value.strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
            cleaned = cleaned[1:-1]
        return cleaned.strip() or None
    return None


def _load_env_value(key: str, *, env_path: Path | None = None) -> str | None:
    """Load a configuration value from os.environ or a local .env fallback."""
    direct = os.environ.get(key)
    if direct is not None and direct.strip():
        return direct.strip()
    if env_path is not None:
        return _read_dotenv_value(env_path, key)
    candidates = [Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"]
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        value = _read_dotenv_value(resolved, key)
        if value is not None:
            return value
    return None


def _is_valid_json(text: str) -> bool:
    try:
        json.loads(text)
    except ValueError:
        return False
    return True


def _extract_json_content(text: str) -> str:
    """Strip <think> blocks and markdown fences, preferring valid JSON content."""
    cleaned = _THINK_BLOCK.sub("", text).strip()
    if not cleaned:
        return ""
    if _is_valid_json(cleaned):
        return cleaned

    for match in _CODE_FENCE.finditer(cleaned):
        candidate = match.group(1).strip()
        if candidate and _is_valid_json(candidate):
            return candidate

    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char not in "{[":
            continue
        try:
            _, end = decoder.raw_decode(cleaned, index)
        except ValueError:
            continue
        return cleaned[index:end].strip()

    return cleaned


def _optional_int(value: object) -> int | None:
    return value if type(value) is int else None


class OllamaClient:
    """Request a structured, non-streaming response from a local Ollama model."""

    def __init__(
        self,
        timeout: float = 120,
        *,
        context_limit: int | None = None,
        model: str = MODEL,
        think: bool = False,
        keep_alive: str | int | None = DEFAULT_KEEP_ALIVE,
    ) -> None:
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("Ollama zaman aşımı pozitif ve sonlu olmalıdır.")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Ollama model adı boş olamaz.")
        self.timeout = timeout
        self.context_limit = context_limit
        self.model = model.strip()
        self.think = bool(think)
        env_keep_alive = os.environ.get("BOOK_ANALYZER_OLLAMA_KEEP_ALIVE", "").strip()
        self.keep_alive = env_keep_alive if (keep_alive == DEFAULT_KEEP_ALIVE and env_keep_alive) else keep_alive

    def chat(self, system: str, prompt: str, *, schema: dict) -> str:
        """Send UTF-8 messages to localhost and return assistant content."""
        return self.chat_with_usage(system, prompt, schema=schema).content

    def chat_with_usage(self, system: str, prompt: str, *, schema: dict) -> ChatResult:
        """Return the message and server-reported token usage for one chat."""
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "format": schema,
            "stream": False,
            "think": self.think,
            "options": {"temperature": 0, "num_predict": 512},
        }
        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive
        if self.context_limit is not None:
            payload["options"]["num_ctx"] = self.context_limit
        connection = HTTPConnection(OLLAMA_HOST, OLLAMA_PORT, timeout=self.timeout)
        try:
            connection.request(
                "POST", "/api/chat", json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                {"Content-Type": "application/json; charset=utf-8"},
            )
            response = connection.getresponse()
            body = response.read()
        except TimeoutError as error:
            raise OllamaTimeout(f"Ollama isteği {self.timeout:g} saniyede zaman aşımına uğradı.") from error
        except (OSError, HTTPException) as error:
            raise OllamaError(f"Yerel Ollama API'ye bağlanılamadı ({ENDPOINT}): {error}") from error
        finally:
            connection.close()

        if response.status == 404:
            raise OllamaError(f"Ollama HTTP 404 döndürdü. {self.model} modelinin kurulu olduğunu kontrol edin.")
        if response.status != 200:
            raise OllamaError(f"Ollama isteği başarısız oldu (HTTP {response.status}).")
        try:
            result = json.loads(body)
            content = result["message"]["content"]
            if result.get("done") is not True or result.get("done_reason") == "length":
                raise ValueError("Yanıt tamamlanmadı.")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Yanıt metni boş.")
        except (KeyError, TypeError, ValueError) as error:
            raise OllamaError("Ollama tamamlanmış, geçerli bir sohbet yanıtı döndürmedi.") from error
        return ChatResult(content, result.get("prompt_eval_count"), result.get("eval_count"))


class NvidiaNimClient:
    """Request structured chat completions from the hosted NVIDIA NIM API."""

    def __init__(
        self,
        timeout: float = 120.0,
        *,
        api_key: str | None = None,
        model: str = NVIDIA_MODEL,
        endpoint: str = NVIDIA_ENDPOINT,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        context_limit: int | None = None,
        env_path: Path | None = None,
    ) -> None:
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("NVIDIA NIM zaman aşımı pozitif ve sonlu olmalıdır.")
        if not isfinite(temperature) or temperature < 0:
            raise ValueError("NVIDIA NIM temperature değeri negatif olamaz ve sonlu olmalıdır.")
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("NVIDIA NIM max_tokens pozitif bir tam sayı olmalıdır.")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("NVIDIA NIM model adı boş olamaz.")
        if not isinstance(endpoint, str) or not endpoint.strip():
            raise ValueError("NVIDIA NIM uç nokta adresi boş olamaz.")

        resolved_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        if resolved_key is None:
            resolved_key = _load_env_value("NVIDIA_API_KEY", env_path=env_path)
        if not resolved_key:
            raise LLMError(
                "NVIDIA_API_KEY bulunamadı. Ortam değişkenini veya .env dosyasını ayarlayın."
            )

        self.timeout = timeout
        self.model = model.strip()
        self.endpoint = endpoint.strip()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.context_limit = context_limit
        self._api_key = resolved_key

    def chat(self, system: str, prompt: str, *, schema: dict | None = None) -> str:
        """Send UTF-8 messages to NVIDIA NIM and return cleaned assistant content."""
        return self.chat_with_usage(system, prompt, schema=schema).content

    def chat_with_usage(self, system: str, prompt: str, *, schema: dict | None = None) -> ChatResult:
        """Return assistant content and server-reported token usage for one chat."""
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "response",
                    "strict": True,
                    "schema": schema,
                },
            }

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json; charset=utf-8",
        }
        try:
            response = httpx.post(self.endpoint, headers=headers, json=payload, timeout=self.timeout)
        except httpx.TimeoutException as error:
            raise LLMTimeout(
                f"NVIDIA NIM isteği {self.timeout:g} saniyede zaman aşımına uğradı."
            ) from error
        except httpx.HTTPError as error:
            raise LLMError(
                f"NVIDIA NIM API'ye bağlanılamadı ({self.endpoint}): {error}"
            ) from error

        if response.status_code in (401, 403):
            raise LLMError(
                f"NVIDIA NIM kimlik doğrulaması başarısız oldu (HTTP {response.status_code}). "
                "NVIDIA_API_KEY değerini kontrol edin."
            )
        if response.status_code == 404:
            raise LLMError(
                f"NVIDIA NIM HTTP 404 döndürdü. {self.model} model adını kontrol edin."
            )
        if response.status_code == 429:
            raise LLMError("NVIDIA NIM hız sınırına ulaşıldı (HTTP 429). Daha sonra tekrar deneyin.")
        if response.status_code != 200:
            raise LLMError(f"NVIDIA NIM isteği başarısız oldu (HTTP {response.status_code}).")

        try:
            result = response.json()
            choice = result["choices"][0]
            if choice.get("finish_reason") == "length":
                raise ValueError("Yanıt token sınırında kesildi.")
            raw_content = choice["message"]["content"]
            if not isinstance(raw_content, str) or not raw_content.strip():
                raise ValueError("Yanıt metni boş.")
            cleaned = _extract_json_content(raw_content) if schema is not None else _THINK_BLOCK.sub("", raw_content).strip()
            if not cleaned:
                raise ValueError("Temizlenmiş yanıt metni boş.")
        except (IndexError, KeyError, TypeError, ValueError) as error:
            raise LLMError("NVIDIA NIM tamamlanmış, geçerli bir sohbet yanıtı döndürmedi.") from error

        usage = result.get("usage")
        prompt_tokens = _optional_int(usage.get("prompt_tokens")) if isinstance(usage, dict) else None
        output_tokens = _optional_int(usage.get("completion_tokens")) if isinstance(usage, dict) else None
        return ChatResult(cleaned, prompt_tokens, output_tokens)


LLMClient = OllamaClient | NvidiaNimClient


def create_llm_client(
    provider: str | None = None,
    model: str | None = None,
    *,
    timeout: float = 120.0,
    context_limit: int | None = None,
    think: bool = False,
    api_key: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    endpoint: str | None = None,
    env_path: Path | None = None,
) -> LLMClient:
    """Create a configured Ollama or NVIDIA NIM client, defaulting to local Ollama."""
    raw_provider = provider if provider is not None else os.environ.get("BOOK_ANALYZER_LLM_PROVIDER", "ollama")
    resolved_provider = raw_provider.strip().lower() if isinstance(raw_provider, str) else ""
    if not resolved_provider:
        resolved_provider = "ollama"

    resolved_model = model.strip() if isinstance(model, str) and model.strip() else None
    if resolved_model is None:
        env_model = os.environ.get("BOOK_ANALYZER_LLM_MODEL", "").strip()
        if env_model:
            resolved_model = env_model
        elif resolved_provider == "ollama":
            ollama_model = os.environ.get("BOOK_ANALYZER_OLLAMA_MODEL", "").strip()
            if ollama_model:
                resolved_model = ollama_model

    if resolved_provider == "ollama":
        return OllamaClient(
            timeout=timeout,
            context_limit=context_limit,
            model=resolved_model or MODEL,
            think=think,
        )
    if resolved_provider == "nvidia":
        return NvidiaNimClient(
            timeout=timeout,
            api_key=api_key,
            model=resolved_model or NVIDIA_MODEL,
            endpoint=endpoint or NVIDIA_ENDPOINT,
            temperature=temperature,
            max_tokens=max_tokens,
            context_limit=context_limit,
            env_path=env_path,
        )
    raise ValueError(
        f"Desteklenmeyen LLM sağlayıcısı: {resolved_provider!r}. 'ollama' veya 'nvidia' kullanın."
    )
