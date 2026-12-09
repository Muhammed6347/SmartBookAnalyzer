"""Independent Turkish OCR normalization, provenance and token-boundary regressions."""

import json
from uuid import uuid4
from unittest.mock import Mock

import pytest

from book_analyzer.chunking import chunk_sentences
from book_analyzer.text_processing import normalize_ocr
from book_analyzer.semantic_hierarchy import build_semantic_hierarchy
from book_analyzer.semantic_retrieval import SemanticIndex


def test_nfc_whitespace_and_original_ranges():
    original = "  O\u0308lçüm\t 3,14 cm\nartmadı. 12.05.2026. "
    result = normalize_ocr(original)
    assert result.text == "Ölçüm 3,14 cm artmadı. 12.05.2026."
    start, end = result.original_span(0, 1)
    assert original[start:end] == "O\u0308"
    assert result.original == original
    assert len(result.origins) == len(result.text)
    with pytest.raises(ValueError):
        result.original_span(0, 0)


def test_soft_hyphen_and_reviewed_hard_breaks_without_guessing():
    assert normalize_ocr("gölge\u00ad\nlik").text == "gölgelik"
    assert normalize_ocr("Gölge\u00ad\nlik").text == "Gölgelik"
    assert normalize_ocr("gölge-\nlik").text == "gölge- lik"
    approved = normalize_ocr("gölge-\nlik", approved_joins={"gölgelik"})
    assert approved.text == "gölgelik"
    assert approved.original[approved.original_span(0, 8)[0]:approved.original_span(0, 8)[1]] == "gölge-\nlik"


@pytest.mark.parametrize("text", [
    "Türk-\nAlman", "1919-\n1923", "Ankara-\nİzmir", "e-\nposta", "Ali-\nveli",
])
def test_ambiguous_hyphens_and_names_are_preserved(text):
    assert "-" in normalize_ocr(text).text


def test_repetition_negation_numbers_and_units_are_not_deleted():
    result = normalize_ocr("hayır hayır\nölçüm 3,14 mm artmadı; 3-5 mm.")
    assert result.text == "hayır hayır ölçüm 3,14 mm artmadı; 3-5 mm."
    assert normalize_ocr(" \n\t").text == ""


def test_sentences_abbreviations_overlap_and_complete_evidence():
    text = "Dr. Şen ölçtü. Değer 3,14 cm artmadı. Sonuç deftere yazıldı."
    chunks = chunk_sentences(text, lambda value: len(value.split()), max_tokens=9)
    assert all(len(chunk.text.split()) <= 9 and chunk.complete for chunk in chunks)
    assert any("Değer 3,14 cm artmadı." in chunk.text for chunk in chunks)
    covered = set(index for chunk in chunks for index in range(chunk.start, chunk.end))
    assert all(index in covered for index, char in enumerate(text) if not char.isspace())


def test_long_sentence_and_huge_word_keep_all_text_under_limit():
    for text in ("ışık " * 100 + "artmadı.", "ğ" * 100):
        chunks = chunk_sentences(text, lambda value: len(value.encode("utf-8")), max_tokens=18)
        assert all(len(chunk.text.encode("utf-8")) <= 18 for chunk in chunks)
        assert "".join(chunk.text for chunk in chunks) == text
        assert all(not chunk.complete for chunk in chunks)
    assert chunk_sentences("", len) == []
    with pytest.raises(ValueError):
        chunk_sentences("test", len, max_tokens=0)
    with pytest.raises(ValueError):
        chunk_sentences("ğ", lambda value: len(value.encode("utf-8")), max_tokens=1)


def layout(path, paragraphs):
    path.write_text(json.dumps({"blocks": [{"paragraphs": [
        {"lines": [{"text": text, "heading_candidate": heading, "confidence": confidence}
                   for text, heading, confidence in lines]}
        for lines in paragraphs]}]}, ensure_ascii=False), encoding="utf-8")


def test_hierarchy_merges_only_continuations_and_retains_pages_chapters_and_lines(tmp_path):
    first, second = tmp_path / "one.json", tmp_path / "two.json"
    layout(first, [
        [("Bölüm 1", True, 90), ("Şişe gölgede", False, 95)],
        [("kaldı ve sıcaklık artmadı.", False, 20)],
        [("Bölüm 2", True, 90), ("ikinci ölçüm yapıldı.", False, 90)],
    ])
    layout(second, [[("üçüncü ölçüm yapıldı.", False, 90)]])
    before = first.read_bytes(), second.read_bytes()
    result = build_semantic_hierarchy("Test", {1: first, 2: second}, str(uuid4()), len, max_tokens=128)
    passages = [node for node in result.nodes if node.kind == "passage"]
    assert passages[0].text == "Şişe gölgede kaldı ve sıcaklık artmadı."
    assert len(result.origins[passages[0].id].paragraph_ids) == 2
    assert passages[-1].page == 2
    assert result.origins[passages[0].id].original_text == "Şişe gölgede\nkaldı ve sıcaklık artmadı."
    assert len(result.origins[passages[0].id].line_ids) == 2
    assert result.origins[passages[0].id].low_confidence
    assert len({node.id for node in result.nodes if node.kind == "chapter"}) == 2
    assert (first.read_bytes(), second.read_bytes()) == before
    assert any(node.ocr_confidence == 20 for node in result.nodes if node.kind == "paragraph")


def test_empty_layout_and_experimental_index_roundtrip(tmp_path):
    path = tmp_path / "layout.json"
    layout(path, [[("Ölçüm artmadı.", False, 95)]])
    result = build_semantic_hierarchy("Test", {1: path}, str(uuid4()), len)
    embedder = Mock()
    embedder.encode.side_effect = lambda texts, role: [[1.0, 0.0] for _ in texts]
    index = SemanticIndex(tmp_path / "experiment", embedder)
    index.index(result)
    index.index(result)
    reopened = SemanticIndex(tmp_path / "experiment", embedder)
    hit = reopened.search("Ölçüm?")[0]
    assert hit.original_quote(0, len(hit.text)) == "Ölçüm artmadı."
    assert hit.metadata["page"] == 1
    assert json.loads(hit.metadata["line_ids"]) == ["1:b0:p0:l0"]
    assert reopened.collection.count() == 1
    with pytest.raises(ValueError, match="mevcut kitap"):
        SemanticIndex(tmp_path / "api_documents" / "index", embedder)
    with pytest.raises(ValueError, match="mevcut kitap"):
        SemanticIndex(tmp_path / "API_DOCUMENTS" / "index", embedder)
    layout(path, [])
    assert build_semantic_hierarchy("Test", {1: path}, str(uuid4()), len).origins == {}


def test_retrieved_normalized_text_is_never_an_unchanged_quote(tmp_path):
    path = tmp_path / "source.json"
    layout(path, [[("go\u0308lge\u00ad", False, 95), ("lik kaldı.", False, 95)]])
    hierarchy = build_semantic_hierarchy("Test", {1: path}, str(uuid4()), len)
    embedder = Mock()
    embedder.encode.side_effect = lambda texts, role: [[1.0, 0.0] for _ in texts]
    index = SemanticIndex(tmp_path / "candidate", embedder)
    index.index(hierarchy)
    hit = index.search("Gölgelik?")[0]
    assert hit.text == "gölgelik kaldı."
    assert hit.original_quote(0, 8) == "go\u0308lge\u00ad\nlik"
    assert hit.original_text != hit.text


def test_original_layout_line_id_and_document_uuid_are_retained(tmp_path):
    path = tmp_path / "ids.json"
    layout(path, [[("Ölçüm değişmedi.", False, 95)]])
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["blocks"][0]["paragraphs"][0]["lines"][0]["id"] = "original-line-7"
    path.write_text(json.dumps(payload), encoding="utf-8")
    identifier = str(uuid4())
    hierarchy = build_semantic_hierarchy("Test", {2: path}, identifier, len)
    origin = next(iter(hierarchy.origins.values()))
    assert origin.document_id == identifier
    assert origin.line_ids == ("2:b0:p0:l0|original-line-7",)
    assert next(node for node in hierarchy.nodes if node.kind == "passage").page == 2
