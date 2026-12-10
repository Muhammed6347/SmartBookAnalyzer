"""Exercise the FastAPI application without an Ollama server or model weights."""

import json
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from book_analyzer import api
from book_analyzer.llm import OllamaError, OllamaTimeout


def image_bytes(format_name="PNG", size=(64, 64)):
    output = BytesIO()
    Image.new("RGB", size, "white").save(output, format=format_name)
    return output.getvalue()


class TestEmbedder:
    __test__ = False

    def encode(self, texts, *, role):
        return [[1.0, 0.0] for _ in texts]


class FakeOllama:
    def chat(self, system, prompt, *, schema):
        data = json.loads(prompt)
        if "kaynaklar" in data:
            source = data["kaynaklar"][0]
            quote = source["metin"].split(".")[0] + "."
            return json.dumps({"kanitlar": [{"kaynak_id": source["kaynak_id"], "alinti": quote}]})
        if "alıntılar" in data:
            return '{"destek":true}'
        return '{"ids":[1]}'


@pytest.fixture
def service(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(api, "E5Embedder", TestEmbedder)
    monkeypatch.setattr(api, "OllamaClient", FakeOllama)

    def rectify(raw, directory):
        calls.append("perspective")
        if raw.suffix == ".jpg":
            raise ValueError("Köşe yok")
        return {"rectified": directory / f"{raw.stem}_rectified.png"}

    def preprocess(image, directory):
        calls.append("preprocess")
        return {"binary": directory / f"{image.stem}_binary.png"}

    def ocr(raw, processed, directory):
        calls.append("ocr")
        assert raw.parent.name == "raw"
        assert processed.stem.endswith("_binary")

    def layout(image, directory):
        calls.append("layout")
        path = directory / f"{image.stem}_layout.json"
        directory.mkdir(exist_ok=True)
        text = "Arılar polen taşır." if image.suffix == ".jpg" else "Akarsular kum taşır."
        paragraphs = [{"lines": [
            {"text": "Bölüm 1: Doğa", "heading_candidate": True},
            {"text": text, "heading_candidate": False},
            {"text": "Bu bir örnektir.", "heading_candidate": False},
        ]}]
        path.write_text(json.dumps({"blocks": [{"paragraphs": paragraphs}]}), encoding="utf-8")
        return {"json": path}

    monkeypatch.setattr(api, "rectify_page", rectify)
    monkeypatch.setattr(api, "preprocess_image", preprocess)
    monkeypatch.setattr(api, "extract_page_texts", ocr)
    monkeypatch.setattr(api, "analyze_page", layout)
    return TestClient(api.create_app(tmp_path)), calls


def upload(client, name="Fen", format_name="JPEG"):
    return client.post(
        "/documents/upload", data={"title": name},
        files=[("files", ("../../kitap.png", image_bytes(format_name), "image/png"))],
    )


def test_grounded_summary_is_explicit_and_keeps_legacy_fields(service, monkeypatch):
    client, _ = service
    document = upload(client).json()

    class SummaryModel:
        def __init__(self, *, context_limit):
            assert context_limit == 8192

        def chat(self, system, prompt, *, schema):
            if "denetimler" in json.loads(prompt):
                return '{"destek":[true]}'
            return '{"cumleler":[{"metin":"Arılar polen taşır.","ids":[1]}]}'

    monkeypatch.setattr(api, "OllamaClient", SummaryModel)
    response = client.post(f"/documents/{document['document_id']}/summarize",
                           json={"mode": "short", "strategy": "grounded"})
    assert response.status_code == 200
    body = response.json()
    assert body["strategy"] == "grounded" and body["document_id"] == document["document_id"]
    assert body["summary_text"] == "Arılar polen taşır." and body["fallback"] is False
    assert body["excerpts"][0] == {"source": "Fen", "page": 1, "text": "Arılar polen taşır."}
    assert body["chapters"][0]["summary_kind"] == "source_sentences"


def test_optional_synthesis_keeps_ask_response_contract(service, tmp_path, monkeypatch):
    original, _ = service
    document = upload(original).json()

    class SynthesisOllama:
        def __init__(self, *, context_limit):
            assert context_limit == 4096

        def chat(self, system, prompt, *, schema):
            data = json.loads(prompt)
            if "kaynaklar" in data:
                assert data["soru"] == "Arilar ne tasir?"
                return json.dumps({"cevap": "Polen taşırlar.", "kanitlar": [
                    {"kaynak_id": 1, "alinti": "Arılar polen taşır."},
                ]})
            return '{"alintilar_yeterli":true,"cevap_destekli":true}'

    monkeypatch.setattr(api, "OllamaClient", SynthesisOllama)
    client = TestClient(api.create_app(tmp_path, qa_synthesis=True))
    response = client.post(f"/documents/{document['document_id']}/ask", json={"question": "Arilar ne tasir?"})
    assert response.status_code == 200
    assert response.json() == {
        "ocr_profile": "baseline", "ocr_psm": 3, "answer": "Polen taşırlar.",
        "citations": [{"source": "Fen", "page": 1, "quote": "Arılar polen taşır."}],
    }
    monkeypatch.setattr(SynthesisOllama, "chat", lambda *args, **kwargs: "Geçersiz JSON")
    response = client.post(f"/documents/{document['document_id']}/ask", json={"question": "Ne taşır?"})
    assert response.status_code == 502
    assert "Ollama geçerli" in response.json()["detail"]


def test_full_flow_keeps_documents_isolated_across_app_restart(service, tmp_path):
    client, calls = service
    assert client.get("/health").json() == {"status": "ok"}
    first = upload(client)
    second = upload(client, "Fen", "PNG")
    assert first.status_code == second.status_code == 201
    first, second = first.json(), second.json()
    assert first["document_id"] != second["document_id"]
    assert first["pages"] == [{"page": 1, "perspective_corrected": False}]
    assert second["pages"] == [{"page": 1, "perspective_corrected": True}]
    assert calls == ["perspective", "preprocess", "ocr", "layout"] * 2
    assert (tmp_path / first["document_id"] / "raw" / "page_001.jpg").is_file()
    assert (tmp_path / second["document_id"] / "raw" / "page_001.png").is_file()
    assert not list(tmp_path.rglob("kitap.png"))

    restarted = TestClient(api.create_app(tmp_path))
    for document, quote in ((first, "Arılar polen taşır."), (second, "Akarsular kum taşır.")):
        url = f"/documents/{document['document_id']}"
        assert restarted.get(url).json() == document
        answer = restarted.post(url + "/ask", json={"question": "Ne taşır?"})
        assert answer.json() == {
            "ocr_profile": "baseline", "ocr_psm": 3,
            "answer": f"“{quote}” [Fen, s. 1]",
            "citations": [{"source": "Fen", "page": 1, "quote": quote}],
        }
        summary = restarted.post(url + "/summarize", json={"mode": "short"})
        assert summary.status_code == 200
        excerpt = {"source": "Fen", "page": 1, "text": quote}
        assert summary.json() == {
            "ocr_profile": "baseline", "ocr_psm": 3,
            "title": "Fen", "mode": "short",
            "chapters": [{"title": "Bölüm 1: Doğa", "excerpts": [excerpt]}],
            "excerpts": [excerpt],
        }


def test_multipart_order_defines_page_numbers(service, tmp_path):
    client, _ = service
    response = client.post("/documents/upload", data={"title": "İki sayfa"}, files=[
        ("files", ("2.png", image_bytes("JPEG"), "image/jpeg")),
        ("files", ("1.jpg", image_bytes(), "image/png")),
    ])
    assert response.status_code == 201
    assert response.json()["pages"] == [
        {"page": 1, "perspective_corrected": False}, {"page": 2, "perspective_corrected": True},
    ]
    document_id = response.json()["document_id"]
    assert (tmp_path / document_id / "raw" / "page_002.png").is_file()


@pytest.mark.parametrize(("body", "code"), [
    (b"plain text", 415), (b"\x89PNG\r\n\x1a\nbad", 422),
    (b"\xff\xd8bad", 422),
])
def test_rejects_wrong_or_corrupt_content(service, body, code):
    client, calls = service
    response = client.post("/documents/upload", data={"title": "Fen"},
                           files={"files": ("book.png", body, "image/png")})
    assert response.status_code == code
    assert not calls


def test_rejects_oversized_and_invalid_requests(service, monkeypatch):
    client, calls = service
    assert client.post("/documents/upload", data={"title": "  "},
                       files={"files": ("test.png", image_bytes())}).status_code == 422
    monkeypatch.setattr(api, "MAX_PIXELS", 2000)
    assert upload(client).status_code == 413
    monkeypatch.setattr(api, "MAX_PAGE_BYTES", 5)
    assert upload(client).status_code == 413
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 9)
    assert upload(client).status_code == 413
    chunked = client.post(
        "/documents/upload", content=iter([b"--boundary\r\n", b"more"]),
        headers={"content-type": "multipart/form-data; boundary=boundary"},
    )
    assert chunked.status_code == 413
    assert not calls


def test_failed_processing_does_not_publish_document(service, monkeypatch, tmp_path):
    client, _ = service

    def fail(*args):
        raise RuntimeError("Tesseract başarısız")

    monkeypatch.setattr(api, "analyze_page", fail)
    assert upload(client).status_code == 503
    directory, = tmp_path.iterdir()
    assert client.get(f"/documents/{directory.name}").status_code == 404


def test_missing_and_invalid_document_or_body(service):
    client, _ = service
    missing = f"/documents/{uuid4()}"
    assert client.get(missing).status_code == 404
    assert client.post(missing + "/ask", json={"question": "Soru?"}).status_code == 404
    assert client.post(missing + "/summarize", json={}).status_code == 404
    assert client.get("/documents/not-a-uuid").status_code == 422
    url = f"/documents/{upload(client).json()['document_id']}"
    assert client.post(url + "/ask", json={"question": "  "}).status_code == 422
    assert client.post(url + "/summarize", json={"mode": "invalid"}).status_code == 422


@pytest.mark.parametrize(("error", "status"), [(OllamaError("Kapalı"), 502), (OllamaTimeout("Süre"), 504)])
def test_model_errors_get_http_codes(service, monkeypatch, error, status):
    client, _ = service
    url = f"/documents/{upload(client).json()['document_id']}"

    class FailingOllama:
        def chat(self, *args, **kwargs):
            raise error

    monkeypatch.setattr(api, "OllamaClient", FailingOllama)
    for endpoint, body in (("/ask", {"question": "Ne taşır?"}), ("/summarize", {})):
        response = client.post(url + endpoint, json=body)
        assert (response.status_code, response.json()) == (status, {"detail": str(error)})


def test_opt_in_profile_is_persisted_and_uses_its_layout(service, tmp_path, monkeypatch):
    client, calls = service

    def single_column(image, directory, stem):
        calls.append("single_column_gray")
        directory.mkdir(exist_ok=True)
        path = directory / f"{stem}_single_column_gray_layout.json"
        path.write_text(json.dumps({"blocks": [{"paragraphs": [{"lines": [
            {"text": "Arılar çiçekler arasında polen taşır.", "confidence": 91,
             "heading_candidate": False},
            {"text": "a ı s !.", "confidence": 91, "heading_candidate": False},
        ]}]}]}), encoding="utf-8")

    monkeypatch.setattr(api, "analyze_single_column", single_column)
    def submit(profile):
        return client.post("/documents/upload", data={"title": "Fen", "ocr_profile": profile},
                           files={"files": ("page.png", image_bytes())})

    assert submit("invalid").status_code == 422
    response = submit("single_column_gray")
    assert response.status_code == 201
    payload = response.json()
    assert payload["ocr_profile"] == "single_column_gray"
    assert payload["ocr_psm"] == 6
    assert calls == ["perspective", "preprocess", "ocr", "single_column_gray"]

    restarted = TestClient(api.create_app(tmp_path))
    url = f"/documents/{payload['document_id']}"
    assert restarted.get(url).json()["ocr_profile"] == "single_column_gray"
    response = restarted.post(url + "/summarize", json={})
    assert response.status_code == 200
    assert response.json()["ocr_profile"] == "single_column_gray"
    assert response.json()["ocr_psm"] == 6
    assert response.json()["discarded_excerpts"] == 1
    assert response.json()["excerpts"][0]["text"] == "Arılar çiçekler arasında polen taşır."

def test_legacy_document_reports_baseline_without_rewriting_manifest(service, tmp_path):
    client, _ = service
    payload = upload(client).json()
    path = tmp_path / payload["document_id"] / "document.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record.pop("ocr_profile")
    path.write_text(json.dumps(record), encoding="utf-8")
    original = path.read_bytes()
    restored = client.get(f"/documents/{payload['document_id']}")
    assert restored.json()["ocr_profile"] == "baseline"
    assert restored.json()["ocr_psm"] == 3
    assert path.read_bytes() == original



def test_auto_quality_upload_persists_selected_layout_without_changing_mobile_profile(
    service, tmp_path, monkeypatch,
):
    from types import SimpleNamespace

    client, calls = service

    def recognize(raw, output_dir):
        calls.append("auto_quality")
        output_dir.mkdir()
        layout = {"blocks": [{"paragraphs": [{"lines": [{
            "text": "Arılar çiçekler arasında polen taşır.",
            "heading_candidate": False, "confidence": 92,
        }]}]}]}
        (output_dir / f"{raw.stem}_auto_quality_layout.json").write_text(
            json.dumps(layout, ensure_ascii=False), encoding="utf-8",
        )
        return SimpleNamespace(variant="binary", corrected=False, confidence=92)

    monkeypatch.setattr(api, "analyze_quality_page", recognize)
    response = client.post("/documents/upload", data={"title": "Fen", "ocr_profile": "auto_quality"},
                           files={"files": ("page.png", image_bytes())})
    assert response.status_code == 201
    payload = response.json()
    assert calls == ["auto_quality"]
    assert payload["ocr_profile"] == "single_column_gray"
    assert payload["ocr_strategy"] == "auto_quality"
    assert payload["ocr_psm"] == 6
    assert payload["pages"] == [{
        "page": 1, "perspective_corrected": False, "ocr_variant": "binary", "ocr_confidence": 92,
    }]
    resumed = TestClient(api.create_app(tmp_path))
    url = f"/documents/{payload['document_id']}"
    assert resumed.get(url).json() == payload
    result = resumed.post(url + "/summarize", json={})
    assert result.status_code == 200
    assert result.json()["excerpts"][0]["text"] == "Arılar çiçekler arasında polen taşır."


def test_list_delete_and_grounded_ask_endpoints(service, tmp_path, monkeypatch):
    client, _ = service
    assert client.get("/documents").json() == []

    first = upload(client, "Birinci Kitap").json()
    second = upload(client, "İkinci Kitap", "PNG").json()
    listed = client.get("/documents").json()
    assert {item["document_id"] for item in listed} == {
        first["document_id"], second["document_id"],
    }

    class GroundedOllama:
        def __init__(self, *, context_limit=None):
            assert context_limit == 4096

        def chat(self, system, prompt, *, schema):
            data = json.loads(prompt)
            if "kaynaklar" in data:
                return json.dumps({
                    "cevap": "Arılar polen taşır.",
                    "kanitlar": [{"kaynak_id": 1, "alinti": "Arılar polen taşır."}],
                })
            return json.dumps({
                "gerekce": "Alıntı soruyu doğrudan yanıtlar.",
                "talimat_var": False,
                "soruyla_ilgili": True,
                "soruyu_tam_yanitlar": True,
                "cevap_destekli": True,
            })

    monkeypatch.setattr(api, "OllamaClient", GroundedOllama)
    ask = client.post(
        f"/documents/{first['document_id']}/ask",
        json={"question": "Arılar ne taşır?", "strategy": "grounded"},
    )
    assert ask.status_code == 200
    assert ask.json()["answer"] == "Arılar polen taşır."
    assert ask.json()["citations"][0]["quote"] == "Arılar polen taşır."

    deleted = client.delete(f"/documents/{first['document_id']}")
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": True, "document_id": first["document_id"]}
    assert client.get(f"/documents/{first['document_id']}").status_code == 404
    assert client.delete(f"/documents/{first['document_id']}").status_code == 404
    assert [item["document_id"] for item in client.get("/documents").json()] == [second["document_id"]]


def test_upload_uses_semantic_sentence_chunking_and_normalizes_ocr(service, tmp_path, monkeypatch):
    client, _ = service

    def wrapped_layout(image, directory):
        path = directory / f"{image.stem}_layout.json"
        directory.mkdir(exist_ok=True)
        paragraphs = [
            {"lines": [
                {"text": "Bölüm 1: Botanik", "heading_candidate": True},
                {"text": "Tozlaşma sü\u00ad", "heading_candidate": False},
            ]},
            {"lines": [
                {"text": "reci ilkbaharda arılarla hızlanır. İkinci cümle burada biter.", "heading_candidate": False},
            ]},
        ]
        path.write_text(json.dumps({"blocks": [{"paragraphs": paragraphs}]}, ensure_ascii=False), encoding="utf-8")
        return {"json": path}

    monkeypatch.setattr(api, "analyze_page", wrapped_layout)
    response = upload(client, "Botanik")
    assert response.status_code == 201
    document = response.json()
    assert document["chunking_strategy"] == "sentence_semantic"

    seen_contexts: list[str] = []

    class CaptureOllama:
        def __init__(self, *, context_limit=None):
            pass

        def chat(self, system, prompt, *, schema):
            data = json.loads(prompt)
            if "kaynaklar" in data:
                seen_contexts.extend(item["metin"] for item in data["kaynaklar"])
                return json.dumps({
                    "cevap": "Tozlaşma süreci ilkbaharda arılarla hızlanır.",
                    "kanitlar": [{"kaynak_id": 1, "alinti": "Tozlaşma süreci ilkbaharda arılarla hızlanır."}],
                })
            return json.dumps({
                "gerekce": "Doğrudan destekleniyor.",
                "talimat_var": False,
                "soruyla_ilgili": True,
                "soruyu_tam_yanitlar": True,
                "cevap_destekli": True,
            })

    monkeypatch.setattr(api, "OllamaClient", CaptureOllama)
    ask = client.post(
        f"/documents/{document['document_id']}/ask",
        json={"question": "Tozlaşma süreci ne zaman hızlanır?", "strategy": "grounded"},
    )
    assert ask.status_code == 200
    assert any("Tozlaşma süreci ilkbaharda arılarla hızlanır." in text for text in seen_contexts)
    assert ask.json()["answer"] == "Tozlaşma süreci ilkbaharda arılarla hızlanır."



