"""Exercise OCR quality selection and single-column reading order."""

import numpy as np
import pytest

from book_analyzer import layout, quality_ocr as quality


@pytest.mark.parametrize(("points", "accepted"), [
    ([[12, 24], [180, 40], [172, 176], [18, 159]], True),
    ([[0, 24], [180, 40], [172, 176], [18, 159]], False),
    ([[20, 20], [180, 20], [180, 180], [20, 180]], False),
])
def test_geometric_gate_rejects_clipped_or_already_straight_outline(monkeypatch, points, accepted):
    monkeypatch.setattr(quality, "detect_page_corners", lambda _: np.float32(points))
    image = np.zeros((200, 200, 3), np.uint8)
    assert (quality.reliable_corners(image) is not None) == accepted


def test_warp_must_preserve_word_coverage_and_improve_score(monkeypatch):
    image = np.full((100, 100, 3), 120, np.uint8)
    monkeypatch.setattr(quality, "image_quality", lambda _: quality.Quality(80, 0, 100))
    monkeypatch.setattr(quality, "reliable_corners", lambda _: np.zeros((4, 2)))
    monkeypatch.setattr(quality, "warp_page", lambda frame, _: frame)
    results = iter([(100, 50), (85, 70)])
    def recognize(frame, variant, corrected):
        count, score = next(results)
        return quality.Candidate(frame, {}, variant, corrected, 95, count, score)
    monkeypatch.setattr(quality, "_read_candidate", recognize)
    result, _ = quality.select_quality_ocr(image)
    assert not result.corrected

    results = iter([(100, 50), (96, 62)])
    result, _ = quality.select_quality_ocr(image)
    assert result.corrected


def test_shadow_candidate_reaches_selection_without_editing_words(monkeypatch):
    image = np.full((100, 100, 3), 120, np.uint8)
    recognized = {"text": ["Işık", "çığ"]}
    monkeypatch.setattr(quality, "reliable_corners", lambda _: None)
    monkeypatch.setattr(quality, "image_quality", lambda _: quality.Quality(100, 50, 120))
    monkeypatch.setattr(quality, "_read_candidate", lambda frame, name, corrected:
                        quality.Candidate(frame, recognized, name, corrected, 96, 30,
                                          30 if name == "binary" else 20))
    result, _ = quality.select_quality_ocr(image)
    assert result.variant == "binary"
    assert result.data is recognized


def test_column_order_interleaves_blocks_and_keeps_every_line():
    text = ["Başlık", "Son satır.", "Orta satır.", "İkinci satır."]
    data = {
        "level": [5] * 4, "text": text, "conf": [95] * 4, "left": [70, 15, 15, 15],
        "top": [10, 140, 100, 60], "width": [60] * 4, "height": [24, 12, 12, 12],
        "block_num": [1, 1, 2, 2], "par_num": [1, 2, 1, 1], "line_num": [1, 1, 2, 1],
    }
    blocks = layout.build_layout(data, 200, single_column_order=True)
    lines = [line for b in blocks for p in b.paragraphs for line in p.lines]
    assert [line.text for line in lines] == [text[i] for i in (0, 3, 2, 1)]
    assert [line.text for line in lines if line.heading_candidate] == ["Başlık"]
