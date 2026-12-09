"""Check hierarchical summary limits, grounding, and source metadata."""

import json
from unittest.mock import Mock

import pytest

from book_analyzer.hierarchical_rag import build_hierarchy
from book_analyzer.summarization import (
    BATCH_SIZE, EXCERPT_BYTES, SummarySelectionError, summarize_book,
)


def make_book(directory, pages):
    layouts = {}
    for number, paragraphs in enumerate(pages, 1):
        path = directory / f"{number}.json"
        lines = [{"text": f"Bölüm {number}: Türkçe", "heading_candidate": True}]
        lines.extend({"text": text, "heading_candidate": False} for text in paragraphs)
        path.write_text(json.dumps({"blocks": [{"paragraphs": [{"lines": lines}]}]}), encoding="utf-8")
        layouts[number] = path
    return build_hierarchy("Doğa Kitabı", layouts)


@pytest.fixture
def selecting_client():
    client = Mock()

    def select(system, prompt, *, schema):
        data = json.loads(prompt)
        assert len(data["parçalar"]) <= BATCH_SIZE
        assert all(len(item["metin"].encode("utf-8")) <= EXCERPT_BYTES for item in data["parçalar"])
        count = data["seçilecek_adet"]
        return json.dumps({"ids": list(range(count, 0, -1))})

    client.chat.side_effect = select
    return client


@pytest.mark.parametrize(("mode", "per_chapter", "overall"), [("short", 1, 2), ("detailed", 2, 4)])
def test_modes_and_book_reduction_preserve_provenance(tmp_path, selecting_client, mode, per_chapter, overall):
    nodes = make_book(tmp_path, [[f"Işık {n}. Gölge {n}. Gökyüzü {n}."] for n in range(1, 5)])
    result = summarize_book(nodes, selecting_client, mode=mode)
    assert len(result.chapters) == 4
    assert len(result.excerpts) == overall
    for page, chapter in enumerate(result.chapters, 1):
        assert chapter.chapter.page == page
        assert len(chapter.excerpts) == per_chapter
        assert all(item.source == "Doğa Kitabı" and item.page == page for item in chapter.excerpts)
        assert chapter.excerpts[0].text == f"Işık {page}."
    assert set(result.excerpts) <= {item for chapter in result.chapters for item in chapter.excerpts}
    assert selecting_client.chat.call_count > len(result.chapters)


def test_long_unicode_text_is_batched_without_inventing_text(tmp_path, selecting_client):
    text = ("ışığın " * 950).strip() + " " + "ğ" * 500
    nodes = make_book(tmp_path, [[text]])
    result = summarize_book(nodes, selecting_client, mode="detailed")
    assert selecting_client.chat.call_count > 6
    assert all(item.text in text and item.page == 1 for item in result.excerpts)
    inputs = [item["metin"] for call in selecting_client.chat.call_args_list
              for item in json.loads(call.args[1])["parçalar"]]
    assert any("ğ" * 50 in item for item in inputs)
    assert all("\ufffd" not in item for item in inputs)


@pytest.mark.parametrize("response", [
    '{"ids":[99]}', '{"ids":[true]}', '{"ids":[]}', '{"ids":["uydurma"]}',
    '{"özet":"kaynak dışı"}', "hatalı JSON",
])
def test_rejects_invalid_model_output(tmp_path, response):
    nodes = make_book(tmp_path, [["Bir cümle. İkinci cümle."]])
    client = Mock()
    client.chat.return_value = response
    with pytest.raises(SummarySelectionError, match="numaraları"):
        summarize_book(nodes, client)


def test_empty_book_and_invalid_mode(tmp_path):
    nodes = make_book(tmp_path, [[]])
    client = Mock()
    with pytest.raises(ValueError, match="paragrafı yok"):
        summarize_book(nodes, client)
    with pytest.raises(ValueError, match="modu"):
        summarize_book(nodes, client, mode="other")
    client.chat.assert_not_called()
