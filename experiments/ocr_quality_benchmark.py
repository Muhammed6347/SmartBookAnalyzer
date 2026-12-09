"""Compare OCR profiles on independent, locally rendered Turkish pages."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import cv2
import numpy as np
from PIL import Image as PillowImage, ImageDraw, ImageFont

from experiments.ocr_benchmark import make_variant, plot_report, write_csv
from book_analyzer.layout import _ocr_data, build_layout, select_single_column
from book_analyzer.metrics import levenshtein_distance, normalize_text
from book_analyzer.ocr import OCR_CONFIG
from book_analyzer.preprocessing import adaptive_threshold, gaussian_blur, to_grayscale
from book_analyzer.quality_ocr import select_quality_ocr

PAGES = (
    ("Kıyıdaki Çizgiler", (
        "İnce dalgalar kumsalda birbirine yakın çizgiler bıraktı.",
        "Güneş yükselince kıyıdaki çakılların renkleri belirginleşti.",
        "Öğleye doğru gölgeler kısaldı ve rüzgâr serinledi.",
        "",
        "Küçük yengeçler ıslak kumda birbirinden ayrı yollar açtı.",
        "Akşamın ışığı çekilirken suyun yüzeyi yeniden duruldu.",
        "Ertesi sabah kıyının görünüşü büsbütün değişmişti.",
    )),
    ("Üç Küçük Çömlek", (
        "Çömlekçi yumuşak kili üç eşit parçaya ayırdı.",
        "İlk kabın ağzını geniş, ikincinin ağzını dar bıraktı.",
        "Üçüncü çömleğin çevresine ince bir çizgi çekti.",
        "",
        "Kurumaları için kapları güneş görmeyen rafa dizdi.",
        "Öğleden sonra çömleklerin yüzeyindeki nem azalmıştı.",
        "Çatlayan parçayı yıkayıp yeniden yoğurmayı seçti.",
    )),
    ("Şehrin Kuşları", (
        "Sabah ilk ışıkla birlikte serçeler çatıya kondu.",
        "Bir güvercin gölgeli avluda yavaşça yürüdü.",
        "Yağmur başlayınca kuşların çoğu saçak altına sığındı.",
        "",
        "Üç kırlangıç, yağışın dinmesini yüksekçe bir dalda bekledi.",
        "Gökyüzü açıldığında kuşlar yeniden bahçeye dağıldı.",
        "Islak yaprakların üzerinden küçük su damlaları düştü.",
    )),
)
CONDITIONS = ("normal", "egik", "bulanik", "golgeli", "perspektif", "dusuk_kontrast")
METHODS = ("baseline", "binary_psm3", "single_column_gray", "auto_quality")
TURKISH = frozenset("çğıöşüÇĞİÖŞÜ")


def render(heading: str, lines: tuple[str, ...], font_root: Path) -> np.ndarray:
    """Render a larger heading and two spaced paragraphs."""
    page = PillowImage.new("RGB", (1100, 820), "#fcf9f0")
    title_font = ImageFont.truetype(str(font_root / "arialbd.ttf"), 51)
    body_font = ImageFont.truetype(str(font_root / "arial.ttf"), 31)
    draw = ImageDraw.Draw(page)
    draw.text((550, 83), heading, anchor="mt", font=title_font, fill="#262626")
    for number, line in enumerate(lines):
        if draw.textlength(line, font=body_font) > 950:
            raise ValueError("Referans satırı sayfa genişliğine sığmıyor.")
        draw.text((74, 181 + 63 * number), line, font=body_font, fill="#262626")
    return cv2.cvtColor(np.asarray(page), cv2.COLOR_RGB2BGR)


def _read(image: np.ndarray, method: str):
    if method == "auto_quality":
        candidate, quality = select_quality_ocr(image)
        return candidate.image, candidate.data, candidate.variant, candidate.corrected, asdict(quality)
    if method == "single_column_gray":
        frame, data, _ = select_single_column(image)
        return frame, data, "gray", False, {}
    if method == "binary_psm3":
        image = adaptive_threshold(gaussian_blur(to_grayscale(image)))
    return image, _ocr_data(image, OCR_CONFIG), method, False, {}


def score(reference: list[str], lines: list[str]) -> dict:
    """Measure text edits and order only for uniquely matched exact lines."""
    expected = normalize_text(" ".join(reference))
    actual = normalize_text(" ".join(lines))
    turkish = [ch for ch in expected if ch in TURKISH]
    recognized = [ch for ch in actual if ch in TURKISH]
    keys = [normalize_text(line) for line in lines]
    order = [keys.index(line) for line in reference if keys.count(line) == 1]
    return {
        "cer": levenshtein_distance(expected, actual) / len(expected),
        "wer": levenshtein_distance(expected.split(), actual.split()) / len(expected.split()),
        "turkish_letter_error": levenshtein_distance(turkish, recognized) / len(turkish),
        "matched_lines": len(order), "reference_lines": len(reference),
        "order_pairs": len(order) * (len(order) - 1) // 2,
        "order_inversions": sum(a > b for a, b in combinations(order, 2)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Bağımsız Türkçe OCR kalite karşılaştırması")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font-dir", type=Path, default=Path("C:/Windows/Fonts"))
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Tekrar sayısı pozitif olmalı.")
    samples = args.output / "samples"
    args.output.mkdir(parents=True, exist_ok=False)
    samples.mkdir()
    results = []
    for number, (heading, body) in enumerate(PAGES, 1):
        page = render(heading, body, args.font_dir)
        reference = [heading, *(line for line in body if line)]
        (samples / f"page_{number}_reference.txt").write_text(
            heading + "\n\n" + "\n".join(body) + "\n", encoding="utf-8",
        )
        for condition in CONDITIONS:
            image = make_variant(page, "normal" if condition == "dusuk_kontrast" else condition)
            if condition == "dusuk_kontrast":
                image = np.rint(112 + 0.21 * image).astype(np.uint8)
            cv2.imwrite(str(samples / f"page_{number}_{condition}.png"), image)
            for repeat in range(1, args.repeats + 1):
                offset = (len(results) // len(METHODS)) % len(METHODS)
                for method in METHODS[offset:] + METHODS[:offset]:
                    start = perf_counter()
                    frame, data, variant, corrected, quality = _read(image, method)
                    blocks = build_layout(data, frame.shape[1], single_column_order=method == "auto_quality")
                    elapsed = (perf_counter() - start) * 1000
                    lines = [line for block in blocks for paragraph in block.paragraphs for line in paragraph.lines]
                    headings = [line.text for line in lines if line.heading_candidate]
                    results.append({
                        "page": number, "condition": condition, "repeat": repeat, "method": method,
                        "variant": variant, "perspective_corrected": corrected, "elapsed_ms": elapsed,
                        **score(reference, [line.text for line in lines]),
                        "heading_exact": heading in headings,
                        "wrong_headings": sum(item != heading for item in headings),
                        "median_word_confidence": median([word.confidence for line in lines for word in line.words] or [0]),
                        "recognized_words": sum(len(line.words) for line in lines),
                        "contrast": quality.get("contrast"), "shadow": quality.get("shadow"),
                        "sharpness": quality.get("sharpness"),
                    })
            print(number, condition, flush=True)
    groups = defaultdict(list)
    for row in results:
        groups[row["condition"], row["method"]].append(row)
    comparison = [
        {"condition": condition, "method": method, **{
            key: mean(row[key] for row in rows)
            for key in ("cer", "wer", "turkish_letter_error", "heading_exact", "wrong_headings",
                        "median_word_confidence", "recognized_words", "matched_lines", "order_inversions")
        }, "median_ms": median(row["elapsed_ms"] for row in rows)}
        for (condition, method), rows in groups.items()
    ]
    write_csv(args.output / "measurements.csv", results)
    write_csv(args.output / "comparison.csv", comparison)
    for key, label in (("cer", "CER"), ("wer", "WER"), ("median_ms", "Medyan işlem süresi"),
                       ("turkish_letter_error", "Türkçe harf dizisi hata oranı")):
        plot_report(args.output / f"{key}.png", comparison, key,
                    f"Bağımsız sentetik sayfalar | {label}", methods=METHODS)


if __name__ == "__main__":
    main()
