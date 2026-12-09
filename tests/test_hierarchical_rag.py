"""Test building and searching a hierarchy from layout JSON."""

import json
from unittest.mock import Mock

import pytest

from book_analyzer.chunking import chunk_page
from book_analyzer.hierarchical_rag import (
    DEFAULT_CHAPTER,
    DEFAULT_HEADING,
    HierarchicalRetriever,
    build_hierarchy,
)
from book_analyzer.retrieval import LocalRetriever


def write_layout(path, *paragraphs):
    payload = {"blocks": [{"paragraphs": [
        {"lines": [{"text": text, "heading_candidate": heading} for text, heading in lines]}
        for lines in paragraphs
    ]}]}
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture
def layouts(tmp_path):
    first = write_layout(
        tmp_path / "one.json",
        [("Ön söz.", False), ("1. Bölüm: Bitkiler", True), ("Tozlaşma", True),
         ("Arılar polen taşır.", False)],
        [("Çiçekler tohum üretir.", False)],
    )
    second = write_layout(
        tmp_path / "two.json",
        [("Polen çiçeğe ulaşır.", False)],
        [("2. Bölüm: Yeryüzü", True), ("Akarsular kum taşır.", False)],
    )
    return {2: second, 1: first}


def test_layout_builds_stable_tree_with_defaults_and_cross_page_heading(layouts):
    nodes = build_hierarchy("Türkçe Kitap", layouts, size=2, overlap=1)
    assert nodes == build_hierarchy("Türkçe Kitap", {1: layouts[1], 2: layouts[2]}, size=2, overlap=1)
    by_id = {node.id: node for node in nodes}
    assert len(nodes) == len(by_id)
    assert nodes[0].kind == "book" and nodes[0].parent_id is None
    for node in nodes[1:]:
        assert by_id[node.parent_id].source == "Türkçe Kitap"
    assert [n.text for n in nodes if n.kind == "chapter"] == [
        DEFAULT_CHAPTER, "1. Bölüm: Bitkiler", "2. Bölüm: Yeryüzü",
    ]
    assert [n.text for n in nodes if n.kind == "heading"] == [
        DEFAULT_HEADING, "Tozlaşma", DEFAULT_HEADING,
    ]

    passage = next(n for n in nodes if n.kind == "passage" and n.text == "Polen çiçeğe")
    paragraph = by_id[passage.parent_id]
    heading = by_id[paragraph.parent_id]
    assert paragraph.text == "Polen çiçeğe ulaşır."
    assert passage.page == 2 and heading.page == 1
    assert heading.text == "Tozlaşma"
    assert by_id[heading.parent_id].text == "1. Bölüm: Bitkiler"


def test_no_headings_keeps_body_under_default_labels(tmp_path):
    page = write_layout(tmp_path / "page.json", [("Bir satır.", False)])
    nodes = build_hierarchy("Kitap", {1: page})
    assert [node.kind for node in nodes] == ["book", "chapter", "heading", "paragraph", "passage"]
    assert [node.text for node in nodes] == [
        "Kitap", DEFAULT_CHAPTER, DEFAULT_HEADING, "Bir satır.", "Bir satır.",
    ]


def test_invalid_layout_fails_with_path(tmp_path):
    page = tmp_path / "broken.json"
    page.write_text('{"blocks":', encoding="utf-8")
    with pytest.raises(ValueError, match="broken.json"):
        build_hierarchy("Kitap", {1: page})


def test_index_only_children_and_search_with_source_and_global_budget(layouts, tmp_path):
    nodes = build_hierarchy("Türkçe Kitap", layouts)
    embedder = Mock()
    vectors = {"polen": [1.0, 0.0], "Arılar polen taşır.": [1.0, 0.0],
               "Çiçekler tohum üretir.": [0.99, 0.10], "Polen çiçeğe ulaşır.": [0.9, 0.44]}
    embedder.encode.side_effect = lambda texts, *, role: [
        vectors.get(text, [0.0, 1.0]) for text in texts
    ]
    index_dir = tmp_path / "chroma"
    flat = LocalRetriever(index_dir, embedder)
    flat.index(chunk_page("Düz indeks metni.", "Düz", 9))
    hierarchy = HierarchicalRetriever(index_dir, embedder)
    hierarchy.index(nodes)
    hierarchy.index(nodes)
    embedder.encode.assert_called_with(
        [node.text for node in nodes if node.kind == "passage"], role="passage",
    )
    reopened = HierarchicalRetriever(index_dir, embedder)
    matches = reopened.search("polen", top_k=3, context_words=7)
    assert [(match.passage.source, match.passage.page) for match in matches] == [
        ("Türkçe Kitap", 1), ("Türkçe Kitap", 2),
    ]
    assert matches[0].heading.text == "Tozlaşma"
    assert matches[1].heading == matches[0].heading
    assert [match.context for match in matches] == [
        "Tozlaşma Arılar polen taşır.", "Polen çiçeğe ulaşır.",
    ]
    assert sum(len(match.context.split()) for match in matches) == 7
    assert matches[0].passage.parent_id is not None
    assert matches[0].similarity == pytest.approx(1)
    assert reopened.search("polen", top_k=1, context_words=6)[0].context == (
        "Tozlaşma Arılar polen taşır. Çiçekler tohum"
    )
    assert reopened.search("polen", context_words=1) == []
    assert flat.search("polen")[0].chunk.source == "Düz"


def test_empty_index_and_invalid_search(tmp_path):
    embedder = Mock()
    retriever = HierarchicalRetriever(tmp_path / "index", embedder)
    assert retriever.search("polen") == []
    for query, options, message in (
        (" ", {}, "boş"),
        ("polen", {"top_k": 0}, "pozitif"),
        ("polen", {"context_words": 0}, "pozitif"),
    ):
        with pytest.raises(ValueError, match=message):
            retriever.search(query, **options)
    embedder.encode.assert_not_called()
