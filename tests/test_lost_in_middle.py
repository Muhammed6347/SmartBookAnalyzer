"""Verify controlled position data, provenance and context safety."""

from collections import Counter

import pytest

from experiments.lost_in_middle import (
    FACT, OPTIONS, SYSTEM, bounded, context, evaluate, pages, prompt, safe_input,
)


@pytest.mark.parametrize("length", [6, 14])
def test_position_changes_only_evidence_location(length):
    variants = [pages(length, position) for position in ("beginning", "middle", "end")]
    baseline = Counter((p["page"], p["text"]) for p in variants[0])
    for variant in variants:
        assert Counter((p["page"], p["text"]) for p in variant) == baseline
        assert sum(p["text"] == FACT for p in variant) == 1
    assert [next(i for i, p in enumerate(v) if p["page"] == 777) for v in variants] == [0, length // 2, length]
    assert len({len(context(v).encode("utf-8")) for v in variants}) == 1
    safe_input(SYSTEM, prompt("Soru?", context(variants[0])))


def test_answer_and_source_scores_reject_invention_and_wrong_page():
    entries = [{"page": 777, "text": FACT}]
    good = {"cevap": "kehribar", "sayfa": 777, "alinti": FACT}
    assert evaluate(good, entries, True)["source_correct"] == 1
    assert evaluate(dict(good, cevap="kehribardır"), entries, True)["answer_correct"] == 1
    assert evaluate(dict(good, sayfa=1), entries, True)["source_correct"] == 0
    assert evaluate(dict(good, alinti="Kutunun rengi mavidir."), entries, True)["source_correct"] == 0
    assert evaluate(dict(good, cevap="mavi"), entries, True)["answer_correct"] == 0
    abstained = {"cevap": "", "sayfa": None, "alinti": ""}
    assert evaluate(abstained, entries, False)["answer_correct"] == 1
    assert evaluate(good, entries, False)["answer_correct"] == 0


def test_budget_preserves_original_text_and_rejects_oversized_input():
    entries = [{"page": 7, "text": "Çığ ışık gölge"}]
    kept = bounded(entries, "Soru?", 45)
    assert len(context(kept).encode("utf-8")) <= 45
    assert all(item["text"] in entries[0]["text"] for item in kept)
    with pytest.raises(ValueError, match="bağlam"):
        safe_input(SYSTEM, "x" * OPTIONS["num_ctx"])

