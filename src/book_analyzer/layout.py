"""Analyze and visualize the layout of a single-column Turkish page."""

import argparse
import json
from dataclasses import asdict, dataclass, field
from itertools import groupby
from pathlib import Path
from statistics import median

import cv2
import pytesseract

from .ocr import LANGUAGE, OCR_CONFIG, SINGLE_COLUMN_CONFIG, _command_lock, find_tesseract
from .preprocessing import Image, read_image, to_grayscale


@dataclass
class Box:
    """Pixel bounds measured from the input image's top-left corner."""

    x: int
    y: int
    width: int
    height: int


@dataclass
class Word:
    """A recognized word and its Tesseract confidence on a 0–100 scale."""

    text: str
    box: Box
    confidence: float


@dataclass
class Region:
    """An ordered text region with bounds and mean word confidence."""

    id: int
    box: Box
    confidence: float
    paragraphs: list["Region"] = field(default_factory=list)
    lines: list["Region"] = field(default_factory=list)
    words: list[Word] = field(default_factory=list)
    text: str = ""
    heading_candidate: bool = False


def _bounds(boxes: list[Box]) -> Box:
    x = min(box.x for box in boxes)
    y = min(box.y for box in boxes)
    right = max(box.x + box.width for box in boxes)
    bottom = max(box.y + box.height for box in boxes)
    return Box(x, y, right - x, bottom - y)


def _region(region_id: int, words: list[Word]) -> Region:
    return Region(
        id=region_id,
        box=_bounds([word.box for word in words]),
        confidence=sum(word.confidence for word in words) / len(words),
    )


def _reading_order(region: Region) -> tuple[int, int]:
    return region.box.y, region.box.x


def build_layout(
    data: dict[str, list], page_width: int, *, single_column_order: bool = False,
) -> list[Region]:
    """Group Tesseract word rows into blocks, paragraphs, and lines in page order."""
    blocks: dict[int, dict[int, dict[int, list[Word]]]] = {}
    for index, level in enumerate(data["level"]):
        if int(level) != 5:
            continue
        text = data["text"][index].strip()
        confidence = float(data["conf"][index])
        if not text or not 0 <= confidence <= 100:
            continue
        box = Box(*(int(data[key][index]) for key in ("left", "top", "width", "height")))
        if box.width <= 0 or box.height <= 0:
            continue
        block, paragraph, line = (
            int(data[key][index]) for key in ("block_num", "par_num", "line_num")
        )
        blocks.setdefault(block, {}).setdefault(paragraph, {}).setdefault(line, []).append(
            Word(text, box, confidence)
        )

    regions = []
    for block_id, paragraphs in blocks.items():
        paragraph_regions = []
        for paragraph_id, lines in paragraphs.items():
            line_regions = []
            for line_id, words in lines.items():
                words.sort(key=lambda word: word.box.x)
                line = _region(line_id, words)
                line.words = words
                line.text = " ".join(word.text for word in words)
                line_regions.append(line)
            line_regions.sort(key=_reading_order)
            paragraph = _region(paragraph_id, [word for line in line_regions for word in line.words])
            paragraph.lines = line_regions
            paragraph_regions.append(paragraph)
        paragraph_regions.sort(key=_reading_order)
        block = _region(
            block_id,
            [word for paragraph in paragraph_regions for line in paragraph.lines for word in line.words],
        )
        block.paragraphs = paragraph_regions
        regions.append(block)
    regions.sort(key=_reading_order)
    if single_column_order and regions:
        ordered = sorted(
            ((line, (block.id, paragraph.id)) for block in regions
             for paragraph in block.paragraphs for line in paragraph.lines),
            key=lambda item: _reading_order(item[0]),
        )
        paragraphs = []
        for _, group in groupby(ordered, key=lambda item: item[1]):
            lines = [line for line, _ in group]
            paragraph = _region(len(paragraphs) + 1, [word for line in lines for word in line.words])
            paragraph.lines = lines
            paragraphs.append(paragraph)
        column = _region(1, [word for paragraph in paragraphs for line in paragraph.lines
                             for word in line.words])
        column.paragraphs = paragraphs
        regions = [column]
    _mark_headings(regions, page_width)
    return regions


def _mark_headings(blocks: list[Region], page_width: int) -> None:
    lines = [line for block in blocks for paragraph in block.paragraphs for line in paragraph.lines]
    if len(lines) < 3:
        return
    heights = [median(word.box.height for word in line.words) for line in lines]
    body_height = median(heights)
    left_margin = median(line.box.x for line in lines)
    for index, (line, height) in enumerate(zip(lines, heights)):
        if index == len(lines) - 1 or len(line.words) > 8 or line.text.endswith((".", "!", "?")):
            continue
        box = line.box
        centered = abs(box.x + box.width / 2 - page_width / 2) <= 0.10 * page_width
        left_aligned = abs(box.x - left_margin) <= body_height
        gap = box.y - (lines[index - 1].box.y + lines[index - 1].box.height) if index else 0
        line.heading_candidate = height >= 1.35 * body_height and (
            (centered or left_aligned) and (index == 0 or gap >= body_height)
        )


def _ocr_data(image: Image, config: str = OCR_CONFIG) -> dict[str, list]:
    command = find_tesseract()
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.ndim == 3 else image
    with _command_lock:
        previous = pytesseract.pytesseract.tesseract_cmd
        pytesseract.pytesseract.tesseract_cmd = command
        try:
            if LANGUAGE not in pytesseract.get_languages():
                raise RuntimeError("Tesseract Türkçe dil paketini (tur) göremiyor.")
            return pytesseract.image_to_data(
                rgb, lang=LANGUAGE, config=config, output_type=pytesseract.Output.DICT
            )
        except pytesseract.TesseractNotFoundError as error:
            raise RuntimeError(f"Tesseract çalıştırılamadı: {command}") from error
        except pytesseract.TesseractError as error:
            raise RuntimeError(f"Sayfa düzeni OCR işlemi başarısız: {error}") from error
        finally:
            pytesseract.pytesseract.tesseract_cmd = previous


def _draw_box(image: Image, box: Box, color: tuple[int, int, int], thickness: int) -> None:
    cv2.rectangle(
        image, (box.x, box.y), (box.x + box.width - 1, box.y + box.height - 1),
        color, thickness,
    )


def analyze_page(
    input_path: Path, output_dir: Path, *, ocr_data: dict[str, list] | None = None,
    crop_box: Box | None = None, single_column_order: bool = False,
    quality_metadata: dict | None = None,
) -> dict[str, Path]:
    """Save UTF-8 layout JSON and an annotated PNG without changing the input."""
    paths = {
        "json": output_dir / f"{input_path.stem}_layout.json",
        "image": output_dir / f"{input_path.stem}_layout.png",
    }
    for path in paths.values():
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Çıktı zaten var: {path}")

    image = read_image(input_path)
    height, width = image.shape[:2]
    blocks = build_layout(_ocr_data(image) if ocr_data is None else ocr_data, width,
                          single_column_order=single_column_order)
    page = {
        "image": input_path.name, "width": width, "height": height,
        "language": LANGUAGE, "blocks": [asdict(block) for block in blocks],
    }

    if ocr_data is not None:
        page["ocr_config"] = SINGLE_COLUMN_CONFIG
        page["crop_box"] = asdict(crop_box) if crop_box else None
        paths["text"] = output_dir / f"{input_path.stem}.txt"
        if paths["text"].exists() or paths["text"].is_symlink():
            raise FileExistsError(f"Çıktı zaten var: {paths['text']}")

    if quality_metadata is not None:
        page["quality"] = quality_metadata

    annotated = image.copy()
    for block in blocks:
        _draw_box(annotated, block.box, (255, 0, 0), 7)
        for paragraph in block.paragraphs:
            _draw_box(annotated, paragraph.box, (0, 150, 0), 4)
            for line in paragraph.lines:
                color = (0, 0, 255) if line.heading_candidate else (0, 165, 255)
                _draw_box(annotated, line.box, color, 2)
    success, encoded = cv2.imencode(".png", annotated)
    if not success:
        raise OSError(f"PNG oluşturulamadı: {paths['image']}")

    output_dir.mkdir(parents=True, exist_ok=True)
    with paths["json"].open("x", encoding="utf-8", newline="\n") as output:
        json.dump(page, output, ensure_ascii=False, indent=2)
        output.write("\n")
    with paths["image"].open("xb") as output:
        output.write(encoded.tobytes())
    if ocr_data is not None:
        with paths["text"].open("x", encoding="utf-8", newline="\n") as output:
            for block in blocks:
                for paragraph in block.paragraphs:
                    for line in paragraph.lines:
                        output.write(line.text + "\n")
                    output.write("\n")
    return paths


def _word_rows(data: dict[str, list]) -> list[tuple[str, Box]]:
    return [
        (text.strip(), Box(x, y, width, height))
        for level, text, conf, x, y, width, height in zip(
            data["level"], data["text"], data["conf"], data["left"],
            data["top"], data["width"], data["height"], strict=True,
        )
        if int(level) == 5 and text.strip() and 0 <= float(conf) <= 100
        and width > 0 and height > 0
    ]


def select_single_column(image: Image) -> tuple[Image, dict[str, list], Box | None]:
    """Try a padded crop and retain it only if OCR preserves the complete token sequence."""
    gray = to_grayscale(image)
    full = _ocr_data(gray, SINGLE_COLUMN_CONFIG)
    rows = _word_rows(full)
    if not rows:
        return gray, full, None

    boxes = [box for _, box in rows]
    bounds = _bounds(boxes)
    padding = max(24, round(3 * median(box.height for box in boxes)))
    height, width = gray.shape
    left = max(0, bounds.x - padding)
    top = max(0, bounds.y - padding)
    right = min(width, bounds.x + bounds.width + padding)
    bottom = min(height, bounds.y + bounds.height + padding)
    if (right - left) * (bottom - top) >= 0.9 * width * height:
        return gray, full, None

    cropped = gray[top:bottom, left:right]
    trial = _ocr_data(cropped, SINGLE_COLUMN_CONFIG)
    if [text for text, _ in _word_rows(trial)] != [text for text, _ in rows]:
        return gray, full, None
    return cropped, trial, Box(left, top, right - left, bottom - top)


def analyze_single_column(input_path: Path, output_dir: Path, stem: str) -> dict[str, Path]:
    """Persist the selected gray image and derive layout and text from the same OCR."""
    image, data, crop_box = select_single_column(read_image(input_path))
    selected = output_dir / f"{stem}_single_column_gray.png"
    success, buffer = cv2.imencode(".png", image)
    if not success:
        raise OSError(f"PNG oluşturulamadı: {selected}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with selected.open("xb") as output:
        output.write(buffer.tobytes())
    return analyze_page(selected, output_dir, ocr_data=data, crop_box=crop_box)


def main() -> None:
    """Run layout analysis for one page from the command line."""
    parser = argparse.ArgumentParser(description="Türkçe bir sayfanın metin düzenini çıkar.")
    parser.add_argument("input", type=Path, help="Sayfa görüntüsü")
    parser.add_argument("output_dir", type=Path, help="JSON ve PNG çıktı klasörü")
    args = parser.parse_args()
    try:
        paths = analyze_page(args.input, args.output_dir)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"Hata: {error}\n")
    for path in paths.values():
        print(path)


if __name__ == "__main__":
    main()
