"""Verify fixed windows, E5 input preparation, and persistent Chroma retrieval."""

from unittest.mock import Mock

import numpy as np
import pytest

from book_analyzer import embeddings
from book_analyzer.chunking import chunk_page
from book_analyzer.retrieval import LocalRetriever


def test_chunk_page_overlaps_and_retains_metadata():
    chunks = chunk_page("bir  iki\nüç dört beş altı", "Fen", 2, size=3, overlap=1)
    assert [chunk.text for chunk in chunks] == ["bir iki üç", "üç dört beş", "beş altı"]
    assert [(chunk.source, chunk.page, chunk.index) for chunk in chunks] == [
        ("Fen", 2, 0), ("Fen", 2, 1), ("Fen", 2, 2),
    ]
    assert len(chunk_page("bir iki üç", "Fen", 2, size=3, overlap=1)) == 1
    assert chunk_page(" \n", "Fen", 2) == []


@pytest.mark.parametrize("size, overlap", [(0, 0), (3, 3), (3, -1)])
def test_invalid_chunk_window(size, overlap):
    with pytest.raises(ValueError, match="örtüşme"):
        chunk_page("metin", "Fen", 1, size=size, overlap=overlap)


def test_cpu_embedding_prefixes_and_checks_full_token_budget(monkeypatch, tmp_path):
    model = Mock(max_seq_length=512)
    model.tokenizer.side_effect = lambda text, **kwargs: {"input_ids": list(range(len(text.split()) + 2))}
    model.encode.return_value = np.array([[1.0, 0.0]])
    factory = Mock(return_value=model)
    monkeypatch.setattr(embeddings, "SentenceTransformer", factory)
    embedder = embeddings.E5Embedder(tmp_path)

    factory.assert_called_once_with(
        embeddings.MODEL_NAME, device="cpu", cache_folder=str(tmp_path), local_files_only=True,
    )
    for role in ("query", "passage"):
        assert embedder.encode([" ışık "], role=role) == [[1.0, 0.0]]
        model.tokenizer.assert_called_with(
            f"{role}: ışık", add_special_tokens=True, truncation=False, verbose=False,
        )
        assert model.encode.call_args.args[0] == [f"{role}: ışık"]
        assert model.encode.call_args.kwargs["normalize_embeddings"]

    embedder.encode(["ışık " * 509], role="passage")
    calls = model.encode.call_count
    with pytest.raises(ValueError, match="512 token"):
        embedder.encode(["ışık " * 510], role="passage")
    with pytest.raises(ValueError, match="boş"):
        embedder.encode([" "], role="query")
    assert model.encode.call_count == calls


def test_chroma_persistence_order_and_metadata(tmp_path):
    embedder = Mock()
    embedder.encode.side_effect = lambda texts, *, role: [
        [1.0, 0.0] if "arı" in text else [0.0, 1.0] for text in texts
    ]
    database = tmp_path / "chroma"
    retriever = LocalRetriever(database, embedder)
    assert retriever.search("arı") == []
    first, = chunk_page("arı polen taşır", "Türkçe Fen", 4)
    second, = chunk_page("Ay ışığı yansıtır", "Gökyüzü", 9)
    retriever.index([first, first, second])
    retriever.index([first, second])
    embedder.encode.assert_called_with([first.text, second.text], role="passage")

    reopened = LocalRetriever(database, embedder)
    results = reopened.search("arı", top_k=10)
    embedder.encode.assert_called_with(["arı"], role="query")
    assert [result.chunk for result in results] == [first, second]
    assert [result.similarity for result in results] == pytest.approx([1, 0])
    with pytest.raises(ValueError, match="boş"):
        reopened.search(" ")
    with pytest.raises(ValueError, match="en az 1"):
        reopened.search("arı", top_k=0)
