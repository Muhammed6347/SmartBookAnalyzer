"""Check held-out dataset labels and QA metric denominators without model calls."""

from experiments.qa_benchmark import BOOKS, dataset, score, summarize


def test_held_out_labels_point_to_known_sources():
    cases = dataset()
    assert len({case["id"] for case in cases}) == 12
    assert {case["category"] for case in cases} >= {"ascii", "uppercase", "multi_section", "injection"}
    for case in cases:
        assert all(1 <= int(page) <= len(BOOKS[case["source"]]) for page in case["facts"])


def test_score_requires_relevant_page_and_exact_quote_and_separates_rejections():
    positive, negative = dataset()[0], dataset()[-1]
    quote = "Sis kolektörünün örgüsü keten lifinden dokundu."
    source = positive["source"]
    row = {
        "method": "baseline", "text": "Keten lifinden dokundu.", "seconds": 1, "error": "",
        "citations": [{"source": source, "page": 2, "quote": quote}],
        "calls": [{"input": {"kaynaklar": [{"belge": source, "sayfa": 1, "metin": quote}]},
                   "prompt_tokens": 80, "output_tokens": 12}],
    }
    review = {"correct": True, "grounded": True, "note": ""}
    assert not score(positive, row, review)["correct_sources"]
    row["citations"][0]["page"] = 1
    answer = score(positive, row, review)
    assert answer["correct_sources"]
    assert answer["prompt_tokens"] == 80
    rejected = {**row, "text": "", "citations": []}
    false_rejection = score(positive, rejected, review)
    correct_rejection = score(negative, rejected, review)
    hallucination = score(negative, row, {"correct": False, "grounded": False, "note": ""})
    summary = summarize([answer, false_rejection, correct_rejection, hallucination])
    assert summary["source_accuracy"] == 0.5
    assert summary["correct_rejection_rate"] == 0.5
    assert summary["false_rejection_rate"] == 0.5
    assert summary["unsupported_answer_rate"] == 0.5
