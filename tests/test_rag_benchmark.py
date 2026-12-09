"""Verify retrieval metrics, token budgeting and source labels."""

import pytest

from experiments.rag_benchmark import dataset, fit_context, ranked_metrics


def test_metrics_count_unique_pages_and_missing_slots():
    gold = {("Fen", 1), ("Fen", 3)}
    scores = ranked_metrics([("Başka", 1), ("Fen", 3), ("Fen", 3)], gold, 3)
    assert scores == {"recall": .5, "precision": 1 / 3, "mrr": .5, "hit_rate": 1}
    assert ranked_metrics([], gold, 3) == {
        "recall": 0, "precision": 0, "mrr": 0, "hit_rate": 0,
    }
    with pytest.raises(ValueError):
        ranked_metrics([], set(), 1)


def test_shared_budget_counts_citations_and_preserves_text():
    def tokenizer(text, **kwargs):
        return {"input_ids": list(text)}
    items = [("Fen", 2, "Çığ ışık gölge"), ("Fen", 3, "Arılar polen taşır.")]
    entries, used = fit_context(items, tokenizer, 22)
    assert used <= 22
    assert entries[0] == {"source": "Fen", "page": 2, "text": "Çığ ışık"}
    assert len(entries) == 1
    assert fit_context(items, tokenizer, 2) == ([], 0)


def test_ground_truth_is_an_exact_source_quote():
    pages, questions = dataset()
    lookup = {(p["source"], p["page"]): p for p in pages}
    assert len(pages) == 12 and len(questions) == 21
    assert {p["length"] for p in pages} == {"short", "long", "multi_section"}
    assert len({q["id"] for q in questions}) == len(questions)
    for question in questions:
        assert question["answers"]
        for answer in question["answers"]:
            assert answer["quote"] in lookup[answer["source"], answer["page"]]["paragraphs"]

