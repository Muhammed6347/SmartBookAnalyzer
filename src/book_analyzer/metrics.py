"""Evaluate raw and processed OCR transcripts and ROUGE summary metrics."""

import argparse
import csv
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

Token = TypeVar("Token")


def normalize_text(text: str) -> str:
    """Apply NFC and collapse whitespace without changing case or punctuation."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def levenshtein_distance(reference: Sequence[Token], hypothesis: Sequence[Token]) -> int:
    """Count the minimum unit-cost insertions, deletions, and substitutions."""
    if len(hypothesis) > len(reference):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for row, reference_token in enumerate(reference, start=1):
        current = [row]
        for column, hypothesis_token in enumerate(hypothesis, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (reference_token != hypothesis_token),
                )
            )
        previous = current
    return previous[-1]


def _normalize_reference(reference: str) -> str:
    normalized = normalize_text(reference)
    if not normalized:
        raise ValueError("Referans metni boş. Boşluklar dışında en az bir karakter gerekir.")
    return normalized


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Return character edit distance divided by normalized reference length."""
    normalized = _normalize_reference(reference)
    return levenshtein_distance(normalized, normalize_text(hypothesis)) / len(normalized)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Return word edit distance divided by normalized reference word count."""
    words = _normalize_reference(reference).split()
    return levenshtein_distance(words, normalize_text(hypothesis).split()) / len(words)


def _read_transcript(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"Metin dosyası UTF-8 olarak okunamadı: {path}") from error


def evaluate_ocr(
    reference_path: Path,
    raw_path: Path,
    processed_path: Path,
    output_path: Path = Path("results/ocr_evaluation.csv"),
) -> Path:
    """Write one row per OCR variant using the same normalized reference."""
    reference = _normalize_reference(_read_transcript(reference_path))
    reference_words = reference.split()
    fieldnames = (
        "variant", "reference_file", "ocr_file", "reference_characters",
        "character_edits", "cer", "reference_words", "word_edits", "wer",
    )
    rows = []
    for variant, path in (("raw", raw_path), ("processed", processed_path)):
        hypothesis = normalize_text(_read_transcript(path))
        character_edits = levenshtein_distance(reference, hypothesis)
        word_edits = levenshtein_distance(reference_words, hypothesis.split())
        rows.append(
            {
                "variant": variant,
                "reference_file": reference_path.name,
                "ocr_file": path.name,
                "reference_characters": len(reference),
                "character_edits": character_edits,
                "cer": character_edits / len(reference),
                "reference_words": len(reference_words),
                "word_edits": word_edits,
                "wer": word_edits / len(reference_words),
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


@dataclass(frozen=True)
class RougeScore:
    """Precision, recall, and F1 score for one ROUGE metric."""

    precision: float
    recall: float
    f1: float


def _rouge_tokens(text: str) -> list[str]:
    """Tokenize NFC-normalized Turkish text into lowercase word/number tokens."""
    normalized = unicodedata.normalize("NFC", text)
    lowered = normalized.replace("I", "ı").replace("İ", "i").lower()
    return re.findall(r"[0-9a-zçğıöşüâîû]+", lowered)


def _rouge_f1(precision: float, recall: float) -> float:
    return (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0


def rouge_n(reference: str, hypothesis: str, n: int = 1) -> RougeScore:
    """Compute Turkish-aware ROUGE-N precision, recall, and F1."""
    if n < 1:
        raise ValueError("n değeri en az 1 olmalıdır.")
    ref_tokens = _rouge_tokens(reference)
    if len(ref_tokens) < n:
        raise ValueError("Referans özeti en az n sözcük içermelidir.")
    hyp_tokens = _rouge_tokens(hypothesis)
    if len(hyp_tokens) < n:
        return RougeScore(0.0, 0.0, 0.0)

    ref_grams = Counter(tuple(ref_tokens[i : i + n]) for i in range(len(ref_tokens) - n + 1))
    hyp_grams = Counter(tuple(hyp_tokens[i : i + n]) for i in range(len(hyp_tokens) - n + 1))
    overlap = sum(min(count, hyp_grams[gram]) for gram, count in ref_grams.items())
    precision = overlap / sum(hyp_grams.values())
    recall = overlap / sum(ref_grams.values())
    return RougeScore(precision, recall, _rouge_f1(precision, recall))


def rouge_l(reference: str, hypothesis: str) -> RougeScore:
    """Compute ROUGE-L precision, recall, and F1 via longest common subsequence."""
    ref_tokens = _rouge_tokens(reference)
    if not ref_tokens:
        raise ValueError("Referans özeti boş olamaz.")
    hyp_tokens = _rouge_tokens(hypothesis)
    if not hyp_tokens:
        return RougeScore(0.0, 0.0, 0.0)

    if len(hyp_tokens) > len(ref_tokens):
        row_tokens, col_tokens = hyp_tokens, ref_tokens
    else:
        row_tokens, col_tokens = ref_tokens, hyp_tokens

    previous = [0] * (len(col_tokens) + 1)
    for r_token in row_tokens:
        current = [0]
        for index, c_token in enumerate(col_tokens, start=1):
            if r_token == c_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current

    lcs = previous[-1]
    precision = lcs / len(hyp_tokens)
    recall = lcs / len(ref_tokens)
    return RougeScore(precision, recall, _rouge_f1(precision, recall))


def rouge_scores(reference: str, hypothesis: str) -> dict[str, RougeScore]:
    """Return ROUGE-1, ROUGE-2, and ROUGE-L scores for one summary pair."""
    return {
        "rouge1": rouge_n(reference, hypothesis, 1),
        "rouge2": rouge_n(reference, hypothesis, 2),
        "rougeL": rouge_l(reference, hypothesis),
    }


def main() -> None:
    """Evaluate one page from the command line."""
    parser = argparse.ArgumentParser(description="Ham ve işlenmiş OCR metinleri için CER ve WER hesapla.")
    parser.add_argument("reference", type=Path, help="Doğrulanmış UTF-8 referans metni")
    parser.add_argument("raw", type=Path, help="Ham görüntünün UTF-8 OCR çıktısı")
    parser.add_argument("processed", type=Path, help="İşlenmiş görüntünün UTF-8 OCR çıktısı")
    parser.add_argument("--output", type=Path, default=Path("results/ocr_evaluation.csv"))
    args = parser.parse_args()
    try:
        print(evaluate_ocr(args.reference, args.raw, args.processed, args.output))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Hata: {error}\n")


if __name__ == "__main__":
    main()
