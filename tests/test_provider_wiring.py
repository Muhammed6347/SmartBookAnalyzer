"""Verify opt-in provider selection in api.py and second-stage reranked retrieval."""

import json
from io import BytesIO
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from book_analyzer import api
from book_analyzer.evren import EvrenError, RerankResult
from book_analyzer.hierarchical_rag import HierarchicalRetriever, build_hierarchy
from book_analyzer.llm import LLMError, LLMTimeout
from book_analyzer.rerank_retrieval import RerankedHierarchicalRetriever


def _png_bytes() -> bytes:
    output = BytesIO()
    Image.new("RGB", (64, 64), "white").save(output, format="PNG")
    return output.getvalue()


def _write_layout(path, paragraphs):
    payload = {
        "blocks": [
            {
                "paragraphs": [
                    {"lines": [{"text": text, "heading_candidate": heading} for text, heading in lines]}
                    for lines in paragraphs
                ]
            }
        ]
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_reranked_retriever_reorders_candidates_and_preserves_heading_and_budget(tmp_path):
    p1 = _write_layout(
        tmp_path / "p1.json",
        [[("1. Bölüm: Doğa", True), ("Su", True), ("Yağmur suyu kapalı depoda saklanır.", False)]],
    )
    p2 = _write_layout(
        tmp_path / "p2.json",
        [[("Kıyıdaki kuş sayımı gün doğumunda yapılır.", False)]],
    )
    p3 = _write_layout(
        tmp_path / "p3.json",
        [[("2. Bölüm: Atölye", True), ("Kil", True), ("Kil kaplar gölgeli rafta kurutulur.", False)]],
    )
    nodes = build_hierarchy("Deneme Kitabı", {1: p1, 2: p2, 3: p3})

    embedder = Mock()
    vectors = {
        "kil kaplar": [1.0, 0.0, 0.0],
        "Yağmur suyu kapalı depoda saklanır.": [0.99, 0.1, 0.0],
        "Kıyıdaki kuş sayımı gün doğumunda yapılır.": [0.95, 0.2, 0.0],
        "Kil kaplar gölgeli rafta kurutulur.": [0.7, 0.7, 0.0],
    }
    embedder.encode.side_effect = lambda texts, *, role: [vectors.get(t, [0.0, 0.0, 1.0]) for t in texts]

    base = HierarchicalRetriever(tmp_path / "index", embedder)
    reranker = Mock()
    # Base order is [p1, p2, p3]; reranker promotes p3 first and p2 second (plus duplicate/out-of-range noise).
    reranker.rerank.side_effect = lambda query, docs, *, top_n=None: [
        RerankResult(index=2, score=0.94, document=docs[2]),
        RerankResult(index=1, score=0.42, document=docs[1]),
        RerankResult(index=1, score=0.40, document=docs[1]),
        RerankResult(index=99, score=0.10, document="invalid"),
    ]

    retriever = RerankedHierarchicalRetriever(base, reranker, candidate_k=10)
    retriever.index(nodes)
    results = retriever.search("kil kaplar", top_k=2, context_words=10)

    assert [(r.passage.page, r.heading.text) for r in results] == [(3, "Kil"), (2, "Su")]
    assert results[0].similarity == pytest.approx(0.94)
    assert results[1].similarity == pytest.approx(0.42)
    # p2 was originally behind p1 under the same heading "Su"; after reranking without p1, p2 keeps heading "Su".
    assert results[0].context.startswith("Kil Kil kaplar")
    assert results[1].context.startswith("Su Kıyıdaki")
    assert sum(len(r.context.split()) for r in results) <= 10
    assert retriever.last_base_retrieval_ms >= 0.0
    assert retriever.last_rerank_ms >= 0.0
    reranker.rerank.assert_called_once()


def test_reranked_retriever_single_candidate_skips_reranker_and_validates_inputs(tmp_path):
    p1 = _write_layout(tmp_path / "p1.json", [[("Tek sayfa metni burada.", False)]])
    nodes = build_hierarchy("Tek", {1: p1})
    embedder = Mock()
    embedder.encode.side_effect = lambda texts, *, role: [[1.0, 0.0] for _ in texts]
    base = HierarchicalRetriever(tmp_path / "index", embedder)
    reranker = Mock()
    retriever = RerankedHierarchicalRetriever(base, reranker, candidate_k=5)

    assert retriever.search("sorgu") == []
    reranker.rerank.assert_not_called()

    retriever.index(nodes)
    hits = retriever.search("sorgu", top_k=3, context_words=20)
    assert len(hits) == 1
    assert hits[0].passage.page == 1
    reranker.rerank.assert_not_called()

    with pytest.raises(ValueError, match="candidate_k"):
        RerankedHierarchicalRetriever(base, reranker, candidate_k=0)
    with pytest.raises(ValueError, match="boş"):
        retriever.search("   ")
    with pytest.raises(ValueError, match="pozitif"):
        retriever.search("sorgu", top_k=0)
    with pytest.raises(ValueError, match="pozitif"):
        retriever.search("sorgu", context_words=0)


def _patch_ocr_pipeline(monkeypatch):
    monkeypatch.setattr(
        api, "rectify_page", lambda raw, directory: {"rectified": directory / f"{raw.stem}_rectified.png"}
    )
    monkeypatch.setattr(api, "preprocess_image", lambda image, directory: {"binary": image})
    monkeypatch.setattr(api, "extract_page_texts", lambda raw, binary, directory: None)

    def fake_layout(image, directory):
        directory.mkdir(exist_ok=True)
        path = directory / f"{image.stem}_layout.json"
        _write_layout(
            path,
            [
                [
                    ("Bölüm 1: Doğa", True),
                    ("Bitkiler", True),
                    ("Arılar çiçekler arasında polen taşır.", False),
                ],
            ],
        )
        return {"json": path}

    monkeypatch.setattr(api, "analyze_page", fake_layout)


def test_api_opt_in_evren_and_nvidia_providers(tmp_path, monkeypatch):
    _patch_ocr_pipeline(monkeypatch)
    created = {"evren_embed": 0, "evren_rerank": 0, "nvidia": []}

    class FakeEvrenEmbedder:
        def __init__(self):
            created["evren_embed"] += 1

        def encode(self, texts, *, role):
            return [[1.0, 0.0, 0.0] for _ in texts]

    class FakeEvrenReranker:
        def __init__(self):
            created["evren_rerank"] += 1

        def rerank(self, query, docs, *, top_n=None):
            return [RerankResult(index=i, score=1.0 - i * 0.1, document=d) for i, d in enumerate(docs)][:top_n]

    class FakeNvidia:
        def __init__(self, **kwargs):
            created["nvidia"].append(kwargs)

        def chat(self, system, prompt, *, schema):
            data = json.loads(prompt)
            if "kaynaklar" in data:
                return json.dumps({
                    "kanitlar": [{"kaynak_id": 1, "alinti": "Arılar çiçekler arasında polen taşır."}]
                })
            return '{"destek": true}'

    monkeypatch.setattr(api, "EvrenEmbedder", FakeEvrenEmbedder)
    monkeypatch.setattr(api, "EvrenReranker", FakeEvrenReranker)
    monkeypatch.setattr(api, "NvidiaNimClient", FakeNvidia)
    monkeypatch.setenv("BOOK_ANALYZER_EMBEDDER", "evren")
    monkeypatch.setenv("BOOK_ANALYZER_RERANKER", "evren")
    monkeypatch.setenv("BOOK_ANALYZER_LLM_PROVIDER", "nvidia")
    monkeypatch.setenv("BOOK_ANALYZER_LLM_MODEL", "thinkingmachines/inkling-2-small")

    client = TestClient(api.create_app(tmp_path))
    upload = client.post(
        "/documents/upload",
        data={"title": "Fen"},
        files=[("files", ("p1.png", _png_bytes(), "image/png"))],
    )
    assert upload.status_code == 201
    doc_id = upload.json()["document_id"]

    ask = client.post(f"/documents/{doc_id}/ask", json={"question": "Arılar ne taşır?"})
    assert ask.status_code == 200
    assert "polen taşır" in ask.json()["answer"]
    assert created["evren_embed"] == 1
    assert created["evren_rerank"] == 1
    assert created["nvidia"] == [{"model": "thinkingmachines/inkling-2-small", "context_limit": None}]


def test_api_provider_errors_and_ollama_model_override(tmp_path, monkeypatch):
    _patch_ocr_pipeline(monkeypatch)
    seen_models = []

    class FakeE5:
        def encode(self, texts, *, role):
            return [[1.0, 0.0] for _ in texts]

    class FakeOllamaModel:
        def __init__(self, *, model=None, context_limit=None):
            seen_models.append((model, context_limit))

        def chat(self, system, prompt, *, schema):
            data = json.loads(prompt)
            if "kaynaklar" in data:
                return json.dumps({
                    "kanitlar": [{"kaynak_id": 1, "alinti": "Arılar çiçekler arasında polen taşır."}]
                })
            return '{"destek": true}'

    monkeypatch.setattr(api, "E5Embedder", FakeE5)
    monkeypatch.setattr(api, "OllamaClient", FakeOllamaModel)
    monkeypatch.delenv("BOOK_ANALYZER_EMBEDDER", raising=False)
    monkeypatch.delenv("BOOK_ANALYZER_RERANKER", raising=False)
    monkeypatch.delenv("BOOK_ANALYZER_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("BOOK_ANALYZER_LLM_MODEL", raising=False)
    monkeypatch.setenv("BOOK_ANALYZER_OLLAMA_MODEL", "qwen3:4b")

    client = TestClient(api.create_app(tmp_path))
    doc_id = client.post(
        "/documents/upload",
        data={"title": "Fen"},
        files=[("files", ("p1.png", _png_bytes(), "image/png"))],
    ).json()["document_id"]
    ask = client.post(f"/documents/{doc_id}/ask", json={"question": "Arılar ne taşır?"})
    assert ask.status_code == 200
    assert seen_models == [("qwen3:4b", None)]

    # Verify NVIDIA timeout -> 504, LLMError -> 502, EvrenError -> 502, invalid provider -> 422
    monkeypatch.setenv("BOOK_ANALYZER_LLM_PROVIDER", "nvidia")

    class TimeoutNvidia:
        def __init__(self, **kwargs):
            pass

        def chat(self, *args, **kwargs):
            raise LLMTimeout("Zaman aşımı")

    monkeypatch.setattr(api, "NvidiaNimClient", TimeoutNvidia)
    assert client.post(f"/documents/{doc_id}/ask", json={"question": "Arılar ne taşır?"}).status_code == 504

    class ErrorNvidia:
        def __init__(self, **kwargs):
            pass

        def chat(self, *args, **kwargs):
            raise LLMError("Hata")

    monkeypatch.setattr(api, "NvidiaNimClient", ErrorNvidia)
    assert client.post(f"/documents/{doc_id}/ask", json={"question": "Arılar ne taşır?"}).status_code == 502

    monkeypatch.setenv("BOOK_ANALYZER_LLM_PROVIDER", "unknown_provider")
    assert client.post(f"/documents/{doc_id}/ask", json={"question": "Arılar ne taşır?"}).status_code == 422

    # Verify invalid embedder -> 503
    monkeypatch.setenv("BOOK_ANALYZER_EMBEDDER", "invalid_embedder")
    bad_client = TestClient(api.create_app(tmp_path / "bad"))
    resp = bad_client.post(
        "/documents/upload",
        data={"title": "Fen"},
        files=[("files", ("p1.png", _png_bytes(), "image/png"))],
    )
    assert resp.status_code == 503

    # Verify EvrenError inside _ollama -> 502
    with pytest.raises(api.HTTPException) as exc:
        api._ollama(lambda: (_ for _ in ()).throw(EvrenError("EVREN 429")))
    assert exc.value.status_code == 502


def test_per_document_embedder_prevents_dimension_mismatch(tmp_path, monkeypatch):
    _patch_ocr_pipeline(monkeypatch)

    class LocalE5:
        def encode(self, texts, *, role):
            return [[1.0, 0.0, 0.0] for _ in texts]

    class EvrenEmb:
        def encode(self, texts, *, role):
            return [[0.5, 0.5, 0.5, 0.5] for _ in texts]

    class FakeOllama:
        def chat(self, system, prompt, *, schema):
            data = json.loads(prompt)
            if "kaynaklar" in data:
                return json.dumps({
                    "kanitlar": [{"kaynak_id": 1, "alinti": "Arılar çiçekler arasında polen taşır."}]
                })
            return '{"destek": true}'

    monkeypatch.setattr(api, "E5Embedder", LocalE5)
    monkeypatch.setattr(api, "EvrenEmbedder", EvrenEmb)
    monkeypatch.setattr(api, "OllamaClient", FakeOllama)
    monkeypatch.delenv("BOOK_ANALYZER_RERANKER", raising=False)
    monkeypatch.delenv("BOOK_ANALYZER_LLM_PROVIDER", raising=False)

    client = TestClient(api.create_app(tmp_path))

    # 1) Upload under default local embedder (3-dim)
    monkeypatch.delenv("BOOK_ANALYZER_EMBEDDER", raising=False)
    local_doc = client.post(
        "/documents/upload",
        data={"title": "Yerel Kitap"},
        files=[("files", ("p1.png", _png_bytes(), "image/png"))],
    ).json()
    assert local_doc["embedder"] == "local"

    # Also simulate a legacy manifest without an embedder field
    legacy_doc = client.post(
        "/documents/upload",
        data={"title": "Eski Kitap"},
        files=[("files", ("p1.png", _png_bytes(), "image/png"))],
    ).json()
    manifest_path = tmp_path / legacy_doc["document_id"] / "document.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("embedder", None)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # 2) Switch env to EVREN (4-dim) and upload a new document
    monkeypatch.setenv("BOOK_ANALYZER_EMBEDDER", "evren")
    evren_doc = client.post(
        "/documents/upload",
        data={"title": "Evren Kitabı"},
        files=[("files", ("p1.png", _png_bytes(), "image/png"))],
    ).json()
    assert evren_doc["embedder"] == "evren"

    # Querying local & legacy docs while EVREN is active must still use LocalE5 (no 3 vs 4 dim error).
    for doc in (local_doc, legacy_doc, evren_doc):
        resp = client.post(f"/documents/{doc['document_id']}/ask", json={"question": "Arılar ne taşır?"})
        assert resp.status_code == 200
        assert resp.json()["citations"][0]["quote"] == "Arılar çiçekler arasında polen taşır."

    # Querying the EVREN doc after env switches back to local must still use EvrenEmb.
    monkeypatch.delenv("BOOK_ANALYZER_EMBEDDER", raising=False)
    restarted = TestClient(api.create_app(tmp_path))
    resp = restarted.post(f"/documents/{evren_doc['document_id']}/ask", json={"question": "Arılar ne taşır?"})
    assert resp.status_code == 200
    assert resp.json()["citations"][0]["quote"] == "Arılar çiçekler arasında polen taşır."

