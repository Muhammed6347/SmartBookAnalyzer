"""Offline unit tests for the EVREN API client (terms, embeddings, rerank)."""

import json
import math
import os

import httpx
import pytest

from book_analyzer.evren import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_OCR_MODEL,
    DEFAULT_RERANK_MODEL,
    EvrenEmbedder,
    EvrenError,
    EvrenOcrClient,
    EvrenReranker,
    OcrResult,
    RerankResult,
    ensure_evren_terms_accepted,
    load_dotenv,
)


def test_load_dotenv_reads_pairs_without_overwriting_existing(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# yorum satırı\n"
        "EMPTY_LINE_ABOVE=1\n"
        "export EVREN_TEST_A=alpha\n"
        'EVREN_TEST_B="beta value"\n'
        "EVREN_TEST_C='gamma'\n"
        "EVREN_TEST_EXISTING=from_file\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("EVREN_TEST_A", raising=False)
    monkeypatch.delenv("EVREN_TEST_B", raising=False)
    monkeypatch.delenv("EVREN_TEST_C", raising=False)
    monkeypatch.setenv("EVREN_TEST_EXISTING", "from_env")

    load_dotenv(env_file)
    load_dotenv(tmp_path / "missing.env")

    assert os.environ["EVREN_TEST_A"] == "alpha"
    assert os.environ["EVREN_TEST_B"] == "beta value"
    assert os.environ["EVREN_TEST_C"] == "gamma"
    assert os.environ["EVREN_TEST_EXISTING"] == "from_env"


def test_missing_api_key_raises_evren_error(monkeypatch, tmp_path):
    monkeypatch.delenv("EVREN_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(EvrenError, match="EVREN_API_KEY"):
        EvrenEmbedder()


def test_ensure_terms_already_accepted_skips_accept_post():
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        assert request.headers["Authorization"] == "Bearer test-evren-key"
        return httpx.Response(200, json={"current_version": 2, "accepted": True})

    result = ensure_evren_terms_accepted(
        "test-evren-key", transport=httpx.MockTransport(handler)
    )
    assert result == {"current_version": 2, "accepted": True}
    assert seen == [("GET", "/v1/terms/status")]


def test_ensure_terms_accepts_current_version_when_unaccepted():
    requests_log: list[tuple[str, str, dict | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        requests_log.append((request.method, request.url.path, body))
        if request.method == "GET" and request.url.path == "/v1/terms/status":
            return httpx.Response(200, json={"current_version": 3, "accepted": False})
        if request.method == "POST" and request.url.path == "/v1/terms/accept":
            return httpx.Response(200, json={"accepted_version": 3, "accepted_at": "2026-01-01T00:00:00Z"})
        return httpx.Response(404)

    result = ensure_evren_terms_accepted(
        "test-evren-key", transport=httpx.MockTransport(handler)
    )
    assert result["accepted"] is True
    assert result["accepted_version"] == 3
    assert requests_log == [
        ("GET", "/v1/terms/status", None),
        ("POST", "/v1/terms/accept", {"version": 3}),
    ]


def test_ensure_terms_rejects_malformed_status():
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"accepted": "evet"}))
    with pytest.raises(EvrenError, match="accepted"):
        ensure_evren_terms_accepted("test-evren-key", transport=transport)


def test_embedder_batches_reorders_normalizes_and_supports_dimensions():
    payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/v1/embeddings"
        assert request.headers["Authorization"] == "Bearer test-evren-key"
        body = json.loads(request.content)
        payloads.append(body)
        batch = body["input"]
        # Return items in reverse order with non-unit lengths to verify sorting & normalization.
        data = [
            {"index": idx, "object": "embedding", "embedding": [float(idx + 3), 4.0] + [0.0] * 30}
            for idx in reversed(range(len(batch)))
        ]
        return httpx.Response(200, json={"object": "list", "model": DEFAULT_EMBEDDING_MODEL, "data": data})

    with EvrenEmbedder(
        "test-evren-key",
        dimensions=32,
        batch_size=2,
        query_instruction="Instruct: ara\nQuery: ",
        transport=httpx.MockTransport(handler),
    ) as embedder:
        passages = embedder.encode([" ilk ", "ikinci", "üçüncü"], role="passage")
        queries = embedder.encode([" soru "], role="query")

    assert len(payloads) == 3
    assert payloads[0] == {"model": DEFAULT_EMBEDDING_MODEL, "input": ["ilk", "ikinci"], "dimensions": 32}
    assert payloads[1] == {"model": DEFAULT_EMBEDDING_MODEL, "input": ["üçüncü"], "dimensions": 32}
    assert payloads[2] == {
        "model": DEFAULT_EMBEDDING_MODEL,
        "input": ["Instruct: ara\nQuery: soru"],
        "dimensions": 32,
    }
    assert len(passages) == 3
    assert len(queries) == 1
    assert all(len(vec) == 32 for vec in passages + queries)
    assert all(math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0, abs_tol=1e-6) for vec in passages)
    # First item had [3, 4, 0, ...] -> [0.6, 0.8, 0, ...]
    assert math.isclose(passages[0][0], 0.6, abs_tol=1e-6)
    assert math.isclose(passages[0][1], 0.8, abs_tol=1e-6)


def test_embedder_empty_input_and_validation_errors():
    called = False

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"data": []})

    with EvrenEmbedder("test-evren-key", transport=httpx.MockTransport(handler)) as embedder:
        assert embedder.encode([], role="passage") == []
        assert not called
        with pytest.raises(ValueError, match="query veya passage"):
            embedder.encode(["metin"], role="other")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="boş"):
            embedder.encode(["geçerli", "   "], role="passage")

    with pytest.raises(ValueError, match="dimensions"):
        EvrenEmbedder("test-evren-key", dimensions=16)
    with pytest.raises(ValueError, match="batch_size"):
        EvrenEmbedder("test-evren-key", batch_size=0)
    with pytest.raises(ValueError, match="zaman aşımı"):
        EvrenEmbedder("test-evren-key", timeout=-1)
    with pytest.raises(ValueError, match="base_url|http"):
        EvrenEmbedder("test-evren-key", base_url="ftp://invalid")


@pytest.mark.parametrize(
    ("status_code", "body", "headers", "match"),
    [
        (401, {"error": {"code": "unauthorized", "message": "Geçersiz anahtar"}}, {}, "401"),
        (
            403,
            {"error": {"code": "terms_not_accepted", "message": "Şartlar onaylanmadı"}},
            {},
            "terms_not_accepted",
        ),
        (
            429,
            {"error": {"code": "concurrency_limit_exceeded", "message": "Sınır aşıldı"}},
            {"Retry-After": "5"},
            "Retry-After: 5",
        ),
        (500, {"error": {"code": "internal_error", "message": "Sunucu hatası"}}, {}, "500"),
    ],
)
def test_embedder_http_errors_raise_evren_error(status_code, body, headers, match):
    transport = httpx.MockTransport(
        lambda _: httpx.Response(status_code, json=body, headers=headers)
    )
    with EvrenEmbedder("test-evren-key", transport=transport) as embedder:
        with pytest.raises(EvrenError, match=match):
            embedder.encode(["örnek metin"], role="query")


def test_embedder_handles_timeout_and_malformed_responses():
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=request)

    with EvrenEmbedder("test-evren-key", transport=httpx.MockTransport(timeout_handler)) as embedder:
        with pytest.raises(EvrenError, match="zaman aşımı"):
            embedder.encode(["metin"], role="query")

    bad_count = httpx.MockTransport(lambda _: httpx.Response(200, json={"data": []}))
    with EvrenEmbedder("test-evren-key", transport=bad_count) as embedder:
        with pytest.raises(EvrenError, match="uyuşmuyor"):
            embedder.encode(["metin"], role="query")

    zero_vec = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.0, 0.0]}]})
    )
    with EvrenEmbedder("test-evren-key", transport=zero_vec) as embedder:
        with pytest.raises(EvrenError, match="sıfır normlu"):
            embedder.encode(["metin"], role="query")


def test_reranker_parses_evren_schema_and_sorts_results():
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/v1/rerank"
        assert request.headers["Authorization"] == "Bearer test-evren-key"
        body = json.loads(request.content)
        seen_payloads.append(body)
        return httpx.Response(
            200,
            json={
                "id": "req-1",
                "model": "qwen/qwen3-vl-reranker-8b",
                "results": [
                    {"index": 2, "document": {"text": "İzmir liman kentidir.", "multi_modal": None}, "relevance_score": 0.12},
                    {"index": 1, "document": {"text": "Ankara başkenttir.", "multi_modal": None}, "relevance_score": 0.91},
                ],
            },
        )

    docs = ["Yapay zeka metin işler.", "Ankara başkenttir.", "İzmir liman kentidir."]
    with EvrenReranker("test-evren-key", transport=httpx.MockTransport(handler)) as reranker:
        results = reranker.rerank(" Başkent neresidir? ", docs, top_n=2)

    assert seen_payloads == [
        {
            "model": DEFAULT_RERANK_MODEL,
            "query": "Başkent neresidir?",
            "documents": docs,
            "top_n": 2,
        }
    ]
    assert results == [
        RerankResult(index=1, score=0.91, document="Ankara başkenttir."),
        RerankResult(index=2, score=0.12, document="İzmir liman kentidir."),
    ]


def test_reranker_fallbacks_clamps_top_n_and_validates_inputs():
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content))
        # Omit document field and use `score` fallback.
        return httpx.Response(200, json={"results": [{"index": 0, "score": 0.75}]})

    with EvrenReranker("test-evren-key", transport=httpx.MockTransport(handler)) as reranker:
        assert reranker.rerank("sorgu", []) == []
        assert seen_payloads == []

        results = reranker.rerank("sorgu", ["tek belge"], top_n=5)
        assert seen_payloads[0]["top_n"] == 1
        assert results == [RerankResult(index=0, score=0.75, document="tek belge")]

        with pytest.raises(ValueError, match="sorgusu boş"):
            reranker.rerank("   ", ["belge"])
        with pytest.raises(ValueError, match="belgesi boş"):
            reranker.rerank("sorgu", ["belge", "  "])
        with pytest.raises(ValueError, match="top_n"):
            reranker.rerank("sorgu", ["belge"], top_n=0)
        with pytest.raises(ValueError, match="top_n"):
            reranker.rerank("sorgu", ["belge"], top_n=True)


def test_reranker_http_and_malformed_errors():
    err_transport = httpx.MockTransport(
        lambda _: httpx.Response(503, json={"error": {"code": "service_busy", "message": "Yoğun"}})
    )
    with EvrenReranker("test-evren-key", transport=err_transport) as reranker:
        with pytest.raises(EvrenError, match="503"):
            reranker.rerank("sorgu", ["belge"])

    bad_idx = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"results": [{"index": 9, "relevance_score": 0.5}]})
    )
    with EvrenReranker("test-evren-key", transport=bad_idx) as reranker:
        with pytest.raises(EvrenError, match="dizin"):
            reranker.rerank("sorgu", ["belge"])

    dup_idx = httpx.MockTransport(
        lambda _: httpx.Response(
            200,
            json={"results": [{"index": 0, "relevance_score": 0.5}, {"index": 0, "relevance_score": 0.4}]},
        )
    )
    with EvrenReranker("test-evren-key", transport=dup_idx) as reranker:
        with pytest.raises(EvrenError, match="dizin"):
            reranker.rerank("sorgu", ["belge"])


def test_ocr_client_encodes_file_and_parses_response(tmp_path):
    png_bytes = b"\x89PNG\r\n\x1a\nfake-png-content"
    image_path = tmp_path / "page.png"
    image_path.write_bytes(png_bytes)

    seen_payloads: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append((request.url.path, json.loads(request.content)))
        return httpx.Response(
            200,
            json={
                "text": "Bölüm 1\nÖrnek metin.",
                "pages": [{"page": 1, "width": 800, "height": 1100, "text": "Bölüm 1\nÖrnek metin."}],
            },
        )

    with EvrenOcrClient("test-evren-key", transport=httpx.MockTransport(handler)) as client:
        result = client.recognize(image_path)

    assert len(seen_payloads) == 1
    path, payload = seen_payloads[0]
    assert path == "/v1/ocr"
    assert payload["model"] == DEFAULT_OCR_MODEL
    assert payload["layout"] is False
    assert payload["image"].startswith("data:image/png;base64,")
    assert result == OcrResult(
        model=DEFAULT_OCR_MODEL,
        text="Bölüm 1\nÖrnek metin.",
        pages=({"page": 1, "width": 800, "height": 1100, "text": "Bölüm 1\nÖrnek metin."},),
    )


def test_ocr_client_accepts_bytes_and_falls_back_to_pages():
    jpeg_bytes = b"\xff\xd8\xff\xe0dummy-jpeg"
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"pages": [{"page": 1, "text": "İlk parça"}, {"page": 2, "text": "İkinci parça"}]},
        )

    with EvrenOcrClient("test-evren-key", model="dots-ocr", transport=httpx.MockTransport(handler)) as client:
        result = client.recognize(jpeg_bytes, layout=True)

    assert seen_payloads[0]["model"] == "dots-ocr"
    assert seen_payloads[0]["layout"] is True
    assert seen_payloads[0]["image"].startswith("data:image/jpeg;base64,")
    assert result.text == "İlk parça\nİkinci parça"
    assert len(result.pages) == 2


def test_ocr_client_validates_inputs(tmp_path):
    with pytest.raises(ValueError, match="modeli adı boş"):
        EvrenOcrClient("test-evren-key", model="   ")

    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("merhaba", encoding="utf-8")

    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"text": "ok"}))
    with EvrenOcrClient("test-evren-key", transport=transport) as client:
        with pytest.raises(FileNotFoundError, match="bulunamadı"):
            client.recognize(tmp_path / "yok.png")
        with pytest.raises(ValueError, match="dosya olmalıdır"):
            client.recognize(tmp_path)
        with pytest.raises(ValueError, match="boş olamaz"):
            client.recognize(empty_file)
        with pytest.raises(ValueError, match="MIME"):
            client.recognize(bad_ext)
        with pytest.raises(ValueError, match="MIME"):
            client.recognize(b"not-an-image")
        with pytest.raises(ValueError, match="layout"):
            client.recognize(b"\x89PNG\r\n\x1a\nx", layout="yes")  # type: ignore[arg-type]


def test_ocr_client_http_timeout_and_malformed_errors():
    http_err = httpx.MockTransport(
        lambda _: httpx.Response(429, json={"error": {"code": "rate_limit", "message": "Çok fazla istek"}})
    )
    with EvrenOcrClient("test-evren-key", transport=http_err) as client:
        with pytest.raises(EvrenError, match="429"):
            client.recognize(b"\x89PNG\r\n\x1a\nx")

    bad_pages = httpx.MockTransport(lambda _: httpx.Response(200, json={"text": "ok", "pages": "geçersiz"}))
    with EvrenOcrClient("test-evren-key", transport=bad_pages) as client:
        with pytest.raises(EvrenError, match="pages"):
            client.recognize(b"\x89PNG\r\n\x1a\nx")

    missing_text = httpx.MockTransport(lambda _: httpx.Response(200, json={"pages": []}))
    with EvrenOcrClient("test-evren-key", transport=missing_text) as client:
        with pytest.raises(EvrenError, match="text"):
            client.recognize(b"\x89PNG\r\n\x1a\nx")

    def raise_timeout(_: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout")

    with EvrenOcrClient("test-evren-key", transport=httpx.MockTransport(raise_timeout)) as client:
        with pytest.raises(EvrenError, match="zaman aşımına"):
            client.recognize(b"\x89PNG\r\n\x1a\nx")
