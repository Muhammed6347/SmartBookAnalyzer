"""EVREN API client for Turkish embeddings and document reranking."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, sqrt
import os
from pathlib import Path
from typing import Any, Literal

import httpx

DEFAULT_BASE_URL = "https://evren-llmapi.ssyz.org.tr/v1"
DEFAULT_EMBEDDING_MODEL = "qwen3-embedding-8b"
DEFAULT_RERANK_MODEL = "qwen3-reranker-8b"
DEFAULT_OCR_MODEL = "deepseek-ocr-2"
DEFAULT_BATCH_SIZE = 32
DEFAULT_TIMEOUT = 60.0
MIN_DIMENSIONS = 32
MAX_DIMENSIONS = 4096


class EvrenError(RuntimeError):
    """An unsuccessful or malformed response from the EVREN API."""


@dataclass(frozen=True)
class RerankResult:
    """One document ranked by EVREN's /v1/rerank endpoint."""

    index: int
    score: float
    document: str


def load_dotenv(path: Path = Path(".env")) -> None:
    """Load key=value pairs from a local .env file without overriding os.environ."""
    env_path = Path(path)
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ.setdefault(key, value)


def _resolve_api_key(api_key: str | None, env_path: Path = Path(".env")) -> str:
    """Return an explicit API key or load EVREN_API_KEY from environment/.env."""
    if api_key is not None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("EVREN API anahtarı boş olamaz.")
        return api_key.strip()
    if not os.environ.get("EVREN_API_KEY"):
        load_dotenv(env_path)
    resolved = os.environ.get("EVREN_API_KEY", "").strip()
    if not resolved:
        raise EvrenError(
            "EVREN_API_KEY ortam değişkeni tanımlı değil. "
            "Anahtarı ortam değişkeni olarak ayarlayın veya proje kökünde .env dosyasına ekleyin."
        )
    return resolved


def _validate_base_url(base_url: str) -> str:
    """Ensure the base URL is a non-empty HTTP(S) URL without a trailing slash."""
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("EVREN temel adresi (base_url) boş olamaz.")
    cleaned = base_url.strip().rstrip("/")
    if not cleaned.startswith(("http://", "https://")):
        raise ValueError("EVREN temel adresi http:// veya https:// ile başlamalıdır.")
    return cleaned


def _validate_timeout(timeout: float) -> float:
    """Ensure request timeout is finite and positive."""
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not isfinite(timeout) or timeout <= 0:
        raise ValueError("EVREN zaman aşımı pozitif ve sonlu olmalıdır.")
    return float(timeout)


def _extract_error_info(response: httpx.Response) -> tuple[str | None, str]:
    """Parse EVREN's structured error body when available."""
    try:
        payload = response.json()
    except ValueError:
        text = response.text.strip()
        return None, text[:240] if text else "Ayrıntı yok"

    if isinstance(payload, dict):
        error_obj = payload.get("error")
        if isinstance(error_obj, dict):
            code = error_obj.get("code")
            message = error_obj.get("message")
            code_str = code if isinstance(code, str) and code else None
            msg_str = message if isinstance(message, str) and message else str(error_obj)
            return code_str, msg_str
        detail = payload.get("detail")
        if isinstance(detail, str) and detail:
            return None, detail
    return None, str(payload)[:240]


def _raise_for_evren_status(response: httpx.Response, action: str) -> None:
    """Raise EvrenError with a clear Turkish diagnostic for non-2xx responses."""
    if 200 <= response.status_code < 300:
        return
    code, detail = _extract_error_info(response)
    if response.status_code == 401:
        raise EvrenError(f"EVREN API anahtarı geçersiz veya yetkisiz (HTTP 401): {detail}")
    if response.status_code == 403 and code == "terms_not_accepted":
        raise EvrenError(
            "EVREN kullanım şartları onaylanmamış (HTTP 403, terms_not_accepted). "
            "Önce ensure_evren_terms_accepted() fonksiyonunu çağırın."
        )
    if response.status_code == 429:
        retry_after = response.headers.get("Retry-After")
        retry_note = f" Retry-After: {retry_after} sn." if retry_after else ""
        code_note = f", {code}" if code else ""
        raise EvrenError(
            f"EVREN istek veya eşzamanlılık sınırı aşıldı (HTTP 429{code_note}): {detail}{retry_note}"
        )
    code_note = f", {code}" if code else ""
    raise EvrenError(f"EVREN {action} isteği başarısız oldu (HTTP {response.status_code}{code_note}): {detail}")


def _parse_json_object(response: httpx.Response, action: str) -> dict[str, Any]:
    """Decode a JSON object response or raise EvrenError."""
    try:
        data = response.json()
    except ValueError as error:
        raise EvrenError(f"EVREN {action} yanıtı geçerli JSON değil.") from error
    if not isinstance(data, dict):
        raise EvrenError(f"EVREN {action} yanıtı beklenmeyen biçimde (JSON nesnesi bekleniyordu).")
    return data


def _build_client(
    api_key: str,
    base_url: str,
    timeout: float,
    transport: httpx.BaseTransport | None = None,
) -> httpx.Client:
    """Construct a configured httpx.Client for EVREN endpoints."""
    return httpx.Client(
        base_url=base_url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        timeout=timeout,
        transport=transport,
    )


def _request_json(
    client: httpx.Client,
    method: str,
    path: str,
    action: str,
    *,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Send an HTTP request to EVREN and return its validated JSON object."""
    try:
        if payload is None:
            response = client.request(method, path)
        else:
            response = client.request(method, path, json=payload)
    except httpx.TimeoutException as error:
        raise EvrenError(f"EVREN {action} isteği zaman aşımına uğradı: {error}") from error
    except httpx.HTTPError as error:
        raise EvrenError(f"EVREN {action} isteğinde bağlantı hatası oluştu: {error}") from error

    _raise_for_evren_status(response, action)
    return _parse_json_object(response, action)


def _normalize_vector(values: Sequence[Any], index: int) -> list[float]:
    """Validate numeric embedding values and ensure unit L2 length."""
    if not isinstance(values, list) or not values:
        raise EvrenError(f"EVREN gömme vektörü boş veya geçersiz (sıra {index}).")
    vector: list[float] = []
    sum_sq = 0.0
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not isfinite(item):
            raise EvrenError(f"EVREN gömme vektöründe geçersiz sayısal değer var (sıra {index}).")
        val = float(item)
        vector.append(val)
        sum_sq += val * val
    norm = sqrt(sum_sq)
    if norm == 0.0:
        raise EvrenError(f"EVREN gömme vektörü sıfır normlu döndü (sıra {index}).")
    if abs(norm - 1.0) > 1e-4:
        vector = [val / norm for val in vector]
    return vector


def ensure_evren_terms_accepted(
    api_key: str | None = None,
    base_url: str = DEFAULT_BASE_URL,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Check /v1/terms/status and accept the current version when not yet accepted."""
    resolved_key = _resolve_api_key(api_key)
    resolved_url = _validate_base_url(base_url)
    resolved_timeout = _validate_timeout(timeout)

    with _build_client(resolved_key, resolved_url, resolved_timeout, transport=transport) as client:
        status = _request_json(client, "GET", "/terms/status", "kullanım şartları durumu")
        accepted = status.get("accepted")
        current_version = status.get("current_version")
        if type(accepted) is not bool:
            raise EvrenError("EVREN kullanım şartları yanıtında geçerli 'accepted' alanı yok.")
        if accepted:
            return status
        if type(current_version) is not int or current_version < 1:
            raise EvrenError("EVREN kullanım şartları yanıtında geçerli 'current_version' alanı yok.")
        acceptance = _request_json(
            client,
            "POST",
            "/terms/accept",
            "kullanım şartları onayı",
            payload={"version": current_version},
        )
        return {**status, **acceptance, "accepted": True}


class EvrenEmbedder:
    """Encode Turkish queries and passages using EVREN's /v1/embeddings endpoint."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = DEFAULT_EMBEDDING_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        dimensions: int | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        timeout: float = DEFAULT_TIMEOUT,
        query_instruction: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("EVREN gömme modeli adı boş olamaz.")
        if dimensions is not None:
            if type(dimensions) is not int or not (MIN_DIMENSIONS <= dimensions <= MAX_DIMENSIONS):
                raise ValueError(
                    f"EVREN vektör boyutu (dimensions) {MIN_DIMENSIONS} ile {MAX_DIMENSIONS} arasında tam sayı olmalıdır."
                )
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("EVREN toplu istek boyutu (batch_size) pozitif bir tam sayı olmalıdır.")
        if query_instruction is not None and not isinstance(query_instruction, str):
            raise ValueError("Sorgu yönergesi (query_instruction) metin olmalıdır.")

        self.model = model.strip()
        self.base_url = _validate_base_url(base_url)
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.timeout = _validate_timeout(timeout)
        self.query_instruction = query_instruction
        self._api_key = _resolve_api_key(api_key)
        self._client = _build_client(self._api_key, self.base_url, self.timeout, transport=transport)

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()

    def __enter__(self) -> "EvrenEmbedder":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def encode(self, texts: Sequence[str], *, role: Literal["query", "passage"]) -> list[list[float]]:
        """Encode non-empty texts in batches and return unit-length embedding vectors."""
        if role not in ("query", "passage"):
            raise ValueError("EVREN gömme rolü query veya passage olmalıdır.")
        if not texts:
            return []

        prepared: list[str] = []
        for index, text in enumerate(texts, start=1):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"EVREN gömme metni boş ({role}, sıra {index}).")
            cleaned = text.strip()
            if role == "query" and self.query_instruction:
                prepared.append(f"{self.query_instruction}{cleaned}")
            else:
                prepared.append(cleaned)

        vectors: list[list[float]] = []
        for start in range(0, len(prepared), self.batch_size):
            batch = prepared[start : start + self.batch_size]
            payload: dict[str, Any] = {"model": self.model, "input": batch}
            if self.dimensions is not None:
                payload["dimensions"] = self.dimensions

            body = _request_json(self._client, "POST", "/embeddings", "gömme", payload=payload)
            items = body.get("data")
            if not isinstance(items, list) or len(items) != len(batch):
                raise EvrenError(
                    f"EVREN gömme yanıtındaki vektör sayısı beklenenle uyuşmuyor "
                    f"(beklenen: {len(batch)}, gelen: {len(items) if isinstance(items, list) else 'geçersiz'})."
                )

            ordered: list[list[float] | None] = [None] * len(batch)
            for item in items:
                if not isinstance(item, dict):
                    raise EvrenError("EVREN gömme yanıt öğesi geçersiz biçimde.")
                idx = item.get("index")
                if type(idx) is not int or not (0 <= idx < len(batch)) or ordered[idx] is not None:
                    raise EvrenError("EVREN gömme yanıtında geçersiz veya yinelenen dizin (index) var.")
                vector = _normalize_vector(item.get("embedding"), start + idx + 1)
                if self.dimensions is not None and len(vector) != self.dimensions:
                    raise EvrenError(
                        f"EVREN gömme vektör boyutu beklenenle uyuşmuyor "
                        f"(beklenen: {self.dimensions}, gelen: {len(vector)})."
                    )
                ordered[idx] = vector

            vectors.extend(vec for vec in ordered if vec is not None)
        return vectors


class EvrenReranker:
    """Rerank candidate passages for a query via EVREN's /v1/rerank endpoint."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = DEFAULT_RERANK_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("EVREN yeniden sıralama modeli adı boş olamaz.")

        self.model = model.strip()
        self.base_url = _validate_base_url(base_url)
        self.timeout = _validate_timeout(timeout)
        self._api_key = _resolve_api_key(api_key)
        self._client = _build_client(self._api_key, self.base_url, self.timeout, transport=transport)

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()

    def __enter__(self) -> "EvrenReranker":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int | None = None,
    ) -> list[RerankResult]:
        """Score and rank candidate documents against the query."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Yeniden sıralama sorgusu boş olamaz.")
        if top_n is not None and (type(top_n) is not int or top_n < 1):
            raise ValueError("top_n pozitif bir tam sayı olmalıdır.")
        if not documents:
            return []

        cleaned_query = query.strip()
        cleaned_docs: list[str] = []
        for index, doc in enumerate(documents, start=1):
            if not isinstance(doc, str) or not doc.strip():
                raise ValueError(f"Yeniden sıralama belgesi boş (sıra {index}).")
            cleaned_docs.append(doc.strip())

        payload: dict[str, Any] = {
            "model": self.model,
            "query": cleaned_query,
            "documents": cleaned_docs,
        }
        if top_n is not None:
            payload["top_n"] = min(top_n, len(cleaned_docs))

        body = _request_json(self._client, "POST", "/rerank", "yeniden sıralama", payload=payload)
        raw_results = body.get("results")
        if not isinstance(raw_results, list):
            raise EvrenError("EVREN yeniden sıralama yanıtında geçerli 'results' listesi yok.")

        parsed: list[RerankResult] = []
        seen_indices: set[int] = set()
        for item in raw_results:
            if not isinstance(item, dict):
                raise EvrenError("EVREN yeniden sıralama sonuç öğesi geçersiz biçimde.")
            idx = item.get("index")
            if type(idx) is not int or not (0 <= idx < len(cleaned_docs)) or idx in seen_indices:
                raise EvrenError("EVREN yeniden sıralama yanıtında geçersiz veya yinelenen dizin (index) var.")
            seen_indices.add(idx)

            raw_score = item.get("relevance_score", item.get("score"))
            if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)) or not isfinite(raw_score):
                raise EvrenError("EVREN yeniden sıralama yanıtında geçersiz alaka puanı var.")

            raw_doc = item.get("document")
            if isinstance(raw_doc, dict) and isinstance(raw_doc.get("text"), str):
                doc_text = raw_doc["text"]
            elif isinstance(raw_doc, str):
                doc_text = raw_doc
            else:
                doc_text = cleaned_docs[idx]

            parsed.append(RerankResult(index=idx, score=float(raw_score), document=doc_text))

        parsed.sort(key=lambda result: result.score, reverse=True)
        if top_n is not None:
            parsed = parsed[:top_n]
        return parsed


import base64
from dataclasses import dataclass

_SUPPORTED_OCR_SUFFIXES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
_ALLOWED_OCR_MIME_TYPES: frozenset[str] = frozenset(_SUPPORTED_OCR_SUFFIXES.values())


@dataclass(frozen=True, slots=True)
class OcrResult:
    """Extracted text and optional page layout returned by EVREN /v1/ocr."""

    model: str
    text: str
    pages: tuple[dict[str, Any], ...] = ()


def _infer_image_mime_type(raw_bytes: bytes) -> str | None:
    """Detect PNG, JPEG, or WEBP MIME type from magic bytes."""
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    return None


class EvrenOcrClient:
    """EVREN REST API OCR client targeting ``POST /v1/ocr``."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = DEFAULT_OCR_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("EVREN OCR modeli adı boş olamaz.")

        self.model = model.strip()
        self.base_url = _validate_base_url(base_url)
        self.timeout = _validate_timeout(timeout)
        self._api_key = _resolve_api_key(api_key)
        self._client = _build_client(self._api_key, self.base_url, self.timeout, transport=transport)

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()

    def __enter__(self) -> "EvrenOcrClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def recognize(
        self,
        image: Path | str | bytes,
        *,
        layout: bool = False,
        mime_type: str | None = None,
    ) -> OcrResult:
        """Extract text from a page image via EVREN ``POST /v1/ocr``."""
        if not isinstance(layout, bool):
            raise ValueError("layout parametresi bool olmalıdır.")

        if isinstance(image, (Path, str)):
            path = Path(image)
            if not path.exists():
                raise FileNotFoundError(f"OCR görseli bulunamadı: {path}")
            if not path.is_file():
                raise ValueError(f"OCR yolu bir dosya olmalıdır: {path}")
            raw_bytes = path.read_bytes()
            inferred_mime = _SUPPORTED_OCR_SUFFIXES.get(path.suffix.lower()) or _infer_image_mime_type(raw_bytes)
        elif isinstance(image, (bytes, bytearray)):
            raw_bytes = bytes(image)
            inferred_mime = _infer_image_mime_type(raw_bytes)
        else:
            raise TypeError("OCR girdisi dosya yolu (Path/str) veya bytes olmalıdır.")

        if not raw_bytes:
            raise ValueError("OCR görsel içeriği boş olamaz.")

        resolved_mime = (mime_type or inferred_mime or "").strip().lower()
        if resolved_mime not in _ALLOWED_OCR_MIME_TYPES:
            raise ValueError(
                "Desteklenmeyen görsel MIME türü. PNG, JPEG veya WEBP kullanın."
            )

        encoded = base64.b64encode(raw_bytes).decode("ascii")
        payload: dict[str, Any] = {
            "model": self.model,
            "image": f"data:{resolved_mime};base64,{encoded}",
            "layout": layout,
        }
        body = _request_json(self._client, "POST", "/ocr", "OCR", payload=payload)

        raw_pages = body.get("pages")
        if raw_pages is None:
            pages: tuple[dict[str, Any], ...] = ()
        elif isinstance(raw_pages, list) and all(isinstance(page, dict) for page in raw_pages):
            pages = tuple(raw_pages)
        else:
            raise EvrenError("EVREN OCR yanıtında geçerli 'pages' listesi yok.")

        raw_text = body.get("text")
        if isinstance(raw_text, str):
            text = raw_text
        elif pages and all(isinstance(page.get("text"), str) for page in pages):
            text = "\n".join(str(page["text"]) for page in pages)
        else:
            raise EvrenError("EVREN OCR yanıtında geçerli 'text' alanı yok.")

        return OcrResult(model=self.model, text=text, pages=pages)
