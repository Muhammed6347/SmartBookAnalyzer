"""Check OCR error rates, normalization, and CSV output."""

import csv

import pytest

from book_analyzer.metrics import (
    character_error_rate,
    evaluate_ocr,
    levenshtein_distance,
    normalize_text,
    word_error_rate,
)


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [("", "", 0), ("abc", "", 3), ("", "abc", 3), ("abc", "abd", 1),
     ("kitten", "sitting", 3), (["bir", "iki"], ["iki"], 1)],
)
def test_levenshtein(reference, hypothesis, expected):
    assert levenshtein_distance(reference, hypothesis) == expected


def test_normalization_preserves_case_and_punctuation():
    assert normalize_text("  I\u0307ğde,\t ışık!\r\n") == "İğde, ışık!"
    assert character_error_rate("İğde,\nışık!", "I\u0307ğde,  ışık!") == 0
    assert word_error_rate("İğde,\nışık!", "I\u0307ğde,  ışık!") == 0
    assert character_error_rate("İğde!", "iğde") == pytest.approx(2 / 5)
    assert word_error_rate("İğde!", "iğde") == 1


def test_rates_include_spaces_and_allow_extra_ocr_tokens():
    assert character_error_rate("a b", "ab") == pytest.approx(1 / 3)
    assert word_error_rate("a b", "ab") == 1
    assert character_error_rate("a", "abcd") == 3
    assert word_error_rate("a", "a b c") == 2


@pytest.mark.parametrize("metric", [character_error_rate, word_error_rate])
def test_empty_reference_and_hypothesis(metric):
    with pytest.raises(ValueError, match="Referans metni boş"):
        metric(" \t\n", "a")
    assert metric("İğde", "") == 1


def test_csv_uses_one_reference_for_both_variants(tmp_path):
    reference = tmp_path / "sayfa.txt"
    raw = tmp_path / "ham.txt"
    processed = tmp_path / "işlenmiş.txt"
    reference.write_text("Çığ,\n ışık!", encoding="utf-8-sig")
    raw.write_text("Çağ,  ışık!", encoding="utf-8")
    processed.write_text("Çığ, ışık!", encoding="utf-8")
    output = tmp_path / "results" / "ocr_evaluation.csv"

    assert evaluate_ocr(reference, raw, processed, output) == output
    with output.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["variant"] for row in rows] == ["raw", "processed"]
    assert [row["reference_file"] for row in rows] == ["sayfa.txt"] * 2
    assert [row["ocr_file"] for row in rows] == ["ham.txt", "işlenmiş.txt"]
    assert [int(row["reference_characters"]) for row in rows] == [10, 10]
    assert [int(row["reference_words"]) for row in rows] == [2, 2]
    assert [int(row["character_edits"]) for row in rows] == [1, 0]
    assert [int(row["word_edits"]) for row in rows] == [1, 0]
    assert [float(row["cer"]) for row in rows] == [0.1, 0]
    assert [float(row["wer"]) for row in rows] == [0.5, 0]

    before = output.read_bytes()
    with pytest.raises(FileExistsError):
        evaluate_ocr(reference, raw, processed, output)
    assert output.read_bytes() == before


@pytest.mark.parametrize(
    ("content", "error", "message"),
    [(None, FileNotFoundError, "reference.txt"),
     (b" \r\n", ValueError, "Referans metni boş"),
     (b"\xff", ValueError, "UTF-8")],
)
def test_invalid_reference_creates_no_csv(tmp_path, content, error, message):
    reference = tmp_path / "reference.txt"
    if content is not None:
        reference.write_bytes(content)
    ocr = tmp_path / "ocr.txt"
    ocr.write_text("metin", encoding="utf-8")
    output = tmp_path / "ocr_evaluation.csv"
    with pytest.raises(error, match=message):
        evaluate_ocr(reference, ocr, ocr, output)
    assert not output.exists()
