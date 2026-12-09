"""Unit tests for Turkish ROUGE metrics, 12-page pilot dataset, and A/B/C/D adapters."""

from unittest.mock import Mock

import pytest

from book_analyzer.chunking import Chunk
from book_analyzer.metrics import rouge_l, rouge_n, rouge_scores
from book_analyzer.retrieval import SearchResult
from experiments.abcd_experiment import FlatToQAAdapter
from experiments.pilot_dataset import (
    PILOT_PAGES,
    PILOT_QUESTIONS,
    REFERENCE_SUMMARIES,
    build_pilot_images,
    fold_turkish,
    validate_pilot_dataset,
)


def test_rouge_exact_and_turkish_case_nfc():
    ref = "I\u0307ğde ağaçları ve ışık."
    hyp = "iğde ağaçları ve IŞIK"
    scores = rouge_scores(ref, hyp)
    assert scores["rouge1"].f1 == pytest.approx(1.0)
    assert scores["rouge2"].f1 == pytest.approx(1.0)
    assert scores["rougeL"].f1 == pytest.approx(1.0)


def test_rouge_partial_and_empty_hypothesis():
    r1 = rouge_n("Güneş doğdu kuşlar öttü", "Güneş doğdu rüzgâr esti", 1)
    assert r1.precision == pytest.approx(0.5)
    assert r1.recall == pytest.approx(0.5)
    assert r1.f1 == pytest.approx(0.5)

    r2 = rouge_n("Güneş doğdu kuşlar öttü", "Güneş doğdu rüzgâr esti", 2)
    assert r2.f1 == pytest.approx(1 / 3)

    rl = rouge_l("bir iki üç dört", "bir üç iki dört")
    assert rl.recall == pytest.approx(0.75)
    assert rl.f1 == pytest.approx(0.75)

    assert rouge_n("bir iki üç", "", 2).f1 == 0.0
    assert rouge_l("bir iki üç", "   ").f1 == 0.0


def test_rouge_invalid_inputs():
    with pytest.raises(ValueError, match="en az 1"):
        rouge_n("bir iki", "bir", 0)
    with pytest.raises(ValueError, match="en az n sözcük"):
        rouge_n("yalnızca", "yalnızca", 2)
    with pytest.raises(ValueError, match="boş olamaz"):
        rouge_l("   ", "metin")


def test_pilot_dataset_structure_and_rendering(tmp_path):
    validate_pilot_dataset()
    assert len(PILOT_PAGES) == 12
    assert len(PILOT_QUESTIONS) == 24
    assert sum(1 for q in PILOT_QUESTIONS if q.answerable) == 18
    assert sum(1 for q in PILOT_QUESTIONS if not q.answerable) == 6
    assert set(REFERENCE_SUMMARIES) == {"short", "detailed"}
    assert all(len(text.split()) >= 25 for text in REFERENCE_SUMMARIES.values())

    counts = {}
    for page in PILOT_PAGES:
        counts[page.condition] = counts.get(page.condition, 0) + 1
    assert counts == {"normal": 3, "golgeli": 3, "egik": 3, "perspektif": 3}

    rendered = build_pilot_images(tmp_path / "pages")
    assert len(rendered) == 12
    assert (tmp_path / "pages" / "page_01.png").stat().st_size > 10_000
    assert "toros sediri" in fold_turkish((tmp_path / "pages" / "page_01_reference.txt").read_text(encoding="utf-8"))


def test_flat_to_qa_adapter_respects_page_dedup_and_word_budget():
    local = Mock()
    local.search.return_value = [
        SearchResult(Chunk("bir iki üç dört beş altı", "Kitap", 1, 0), 0.91),
        SearchResult(Chunk("aynı sayfadan ikinci parça", "Kitap", 1, 1), 0.89),
        SearchResult(Chunk("yedi sekiz dokuz on onbir oniki", "Kitap", 2, 0), 0.85),
    ]
    adapter = FlatToQAAdapter(local)
    hits = adapter.search("soru", top_k=3, context_words=8)
    assert [h.passage.page for h in hits] == [1, 2]
    assert sum(len(h.context.split()) for h in hits) == 8
    assert hits[1].context == "yedi sekiz"
