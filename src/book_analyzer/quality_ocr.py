"""Opt-in quality-based OCR for single-column Turkish book pages."""

from dataclasses import dataclass, asdict
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from .layout import _ocr_data, analyze_page, build_layout
from .ocr import SINGLE_COLUMN_CONFIG
from .perspective import detect_page_corners, warp_page
from .preprocessing import Image, adaptive_threshold, gaussian_blur, read_image, to_grayscale


@dataclass(frozen=True)
class Quality:
    contrast: float
    shadow: float
    sharpness: float


@dataclass
class Candidate:
    image: Image
    data: dict[str, list]
    variant: str
    corrected: bool
    confidence: float
    word_count: int
    score: float


def image_quality(gray: Image) -> Quality:
    """Measure contrast, local background variation and edge sharpness."""
    h, w = gray.shape
    center = gray[h // 5 : h - h // 5, w // 5 : w - w // 5]
    contrast = float(np.percentile(center, 99) - np.percentile(center, 1))
    background = [float(np.percentile(tile, 85)) for band in np.array_split(center, 3)
                  for tile in np.array_split(band, 3, axis=1)]
    return Quality(contrast, max(background) - min(background),
                   float(cv2.Laplacian(center, cv2.CV_64F).var()))


def reliable_corners(image: Image) -> np.ndarray | None:
    """Allow correction only for a large, inset and visibly distorted quadrilateral."""
    try:
        corners = detect_page_corners(image)
    except ValueError:
        return None
    h, w = image.shape[:2]
    xs, ys = corners[:, 0], corners[:, 1]
    if (xs.min() < .025 * w or xs.max() > .975 * w
            or ys.min() < .025 * h or ys.max() > .975 * h):
        return None
    if not .33 <= cv2.contourArea(corners) / (w * h) <= .91:
        return None
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edges, axis=1)
    if lengths.min() < .32 * min(h, w):
        return None
    slope = max(abs(edges[0, 1] / max(abs(edges[0, 0]), 1)),
                abs(edges[2, 1] / max(abs(edges[2, 0]), 1)))
    taper = max(abs(lengths[0] - lengths[2]) / max(lengths[0], lengths[2]),
                abs(lengths[1] - lengths[3]) / max(lengths[1], lengths[3]))
    if slope < .055 and taper < .09:
        return None
    return corners


def _read_candidate(gray: Image, variant: str, corrected: bool) -> Candidate:
    data = _ocr_data(gray, SINGLE_COLUMN_CONFIG)
    words = [
        (sum(char.isalpha() for char in text), float(conf))
        for level, text, conf in zip(data["level"], data["text"], data["conf"], strict=True)
        if int(level) == 5 and text.strip() and 0 <= float(conf) <= 100
    ]
    confidence = median(conf for _, conf in words) if words else 0.0
    # A few highly confident words cannot beat a substantial readable transcript.
    score = sum(length * (conf / 100) ** 2 for length, conf in words)
    return Candidate(gray, data, variant, corrected, confidence, len(words), score)


def select_quality_ocr(image: Image) -> tuple[Candidate, Quality]:
    """Select an OCR pass without altering any recognized word."""
    gray = to_grayscale(image)
    quality = image_quality(gray)
    base = _read_candidate(gray, "gray", False)
    candidates = [base]
    images = [(gray, base)]
    corners = reliable_corners(image)
    if corners is not None:
        corrected = to_grayscale(warp_page(image, corners))
        corrected_gray = _read_candidate(corrected, "gray", True)
        images.append((corrected, corrected_gray))
        candidates.append(corrected_gray)
    for frame, candidate in images:
        if (quality.shadow >= 40 or quality.sharpness < 45 or quality.contrast < 75
                or candidate.confidence < 88 or candidate.word_count < 12):
            binary = adaptive_threshold(gaussian_blur(frame))
            candidates.append(_read_candidate(binary, "binary", candidate.corrected))

    unwarped = max((item for item in candidates if not item.corrected), key=lambda item: item.score)
    warped = [item for item in candidates if item.corrected
              and item.word_count >= .9 * unwarped.word_count
              and item.score > 1.03 * unwarped.score]
    return max(warped, key=lambda item: item.score) if warped else unwarped, quality


def analyze_quality_page(path: Path, output_dir: Path) -> Candidate:
    """Write matching OCR/layout evidence for the selected image."""
    selected, quality = select_quality_ocr(read_image(path))
    image_path = output_dir / f"{path.stem}_auto_quality.png"
    output_dir.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".png", selected.image)
    if not success:
        raise OSError(f"PNG oluşturulamadı: {image_path}")
    with image_path.open("xb") as output:
        output.write(encoded.tobytes())
    analyze_page(image_path, output_dir, ocr_data=selected.data, single_column_order=True,
                 quality_metadata={**asdict(quality), "variant": selected.variant,
                                   "median_confidence": selected.confidence,
                                   "word_count": selected.word_count,
                                   "perspective_corrected": selected.corrected})
    return selected


def quality_text(selected: Candidate) -> tuple[str, list[str]]:
    """Provide benchmark text and detected headings from the selected pass."""
    blocks = build_layout(selected.data, selected.image.shape[1], single_column_order=True)
    lines = [line for block in blocks for paragraph in block.paragraphs for line in paragraph.lines]
    return " ".join(line.text for line in lines), [line.text for line in lines if line.heading_candidate]
