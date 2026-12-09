"""Regression tests for opt-in OCR and conservative summary filtering."""

import json
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from book_analyzer import layout
from book_analyzer.hierarchical_rag import build_hierarchy
from book_analyzer.summarization import SummaryQualityError, summarize_book


def words(text, x=100, y=100):
    return {
        "level": [5], "text": [text], "conf": [96.0], "left": [x], "top": [y],
        "width": [20], "height": [10], "block_num": [1], "par_num": [1], "line_num": [1],
    }


@pytest.mark.parametrize("crop_token, expected_crop", [("ışık", True), ("", False), ("işık", False)])
def test_crop_preserves_full_token_sequence(monkeypatch, crop_token, expected_crop):
    recognize = Mock(side_effect=[words("ışık"), words(crop_token, 30, 30)])
    monkeypatch.setattr(layout, "_ocr_data", recognize)
    image, data, crop = layout.select_single_column(np.zeros((250, 250, 3), np.uint8))
    assert all(call.args[0].ndim == 2 and call.args[1] == "--psm 6"
               for call in recognize.call_args_list)
    assert (crop is not None) == expected_crop
    assert image.shape == ((70, 80) if expected_crop else (250, 250))
    assert data["text"] == ["ışık"]


def test_single_column_artifacts_share_same_ocr_result(tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    ok, buffer = layout.cv2.imencode(".png", np.zeros((250, 250, 3), np.uint8))
    assert ok
    source.write_bytes(buffer.tobytes())
    recognize = Mock(side_effect=[words("ışık"), words("ışık", 30, 30)])
    monkeypatch.setattr(layout, "_ocr_data", recognize)
    outputs = layout.analyze_single_column(source, tmp_path / "out", "page_001")
    page = json.loads(outputs["json"].read_text(encoding="utf-8"))
    row = page["blocks"][0]["paragraphs"][0]["lines"][0]
    assert " ".join(outputs["text"].read_text(encoding="utf-8").split()) == row["text"] == "ışık"
    assert page["ocr_config"] == "--psm 6"
    assert page["crop_box"] == {"x": 70, "y": 70, "width": 80, "height": 70}
    assert row["box"]["x"] == 30
    assert recognize.call_count == 2


def test_tall_final_body_line_is_not_heading():
    rows = [words("Başlık", 90, 5), words("içerik", 20, 50), words("metin", 20, 75),
            words("son", 90, 100)]
    for number, row in enumerate(rows, start=1):
        row["line_num"] = [number]
    rows[0]["height"] = rows[-1]["height"] = [22]
    rows.insert(-1, dict(words("paragraf", 20, 90), line_num=[5]))
    data = {key: sum((row[key] for row in rows), []) for key in rows[0]}
    lines = layout.build_layout(data, 200)[0].paragraphs[0].lines
    assert [line.text for line in lines if line.heading_candidate] == ["Başlık"]


def test_summary_filters_noise_keeps_original_text_and_reports_count(tmp_path):
    path = tmp_path / "layout.json"
    rows = [
        ("a ı k s $$$.", 93),
        ("Güven düşük olduğu için çıkarılır.", 30),
        ("Arılar çiçekler arasında polen taşır.", 92),
    ]
    paragraphs = [
        {"lines": [{"text": text, "confidence": score, "heading_candidate": False}]}
        for text, score in rows
    ]
    path.write_text(json.dumps({"blocks": [{"paragraphs": paragraphs}]}), encoding="utf-8")
    nodes = build_hierarchy("Fen", {1: path})
    client = Mock()
    result = summarize_book(nodes, client)
    assert result.discarded_excerpts == 2
    assert [(x.text, x.page) for x in result.excerpts] == [(rows[-1][0], 1)]
    assert any(n.text == rows[0][0] for n in nodes)
    client.chat.assert_not_called()
    low_quality = [replace(node, ocr_confidence=25) if node.kind == "paragraph" else node
                   for node in nodes]
    with pytest.raises(SummaryQualityError, match="Kullanılabilir parça kalmadı"):
        summarize_book(low_quality, client)

def test_low_confidence_line_is_not_hidden_by_paragraph_average(tmp_path):
    path = tmp_path / "mixed.json"
    lines = [
        {"text": "serim Hikâyem", "confidence": 53, "heading_candidate": False},
        {"text": "Bu satır önceki hatayla aynı alıntıda.", "confidence": 96,
         "heading_candidate": False},
        {"text": "Arılar çiçekler arasında polen taşır.", "confidence": 96,
         "heading_candidate": False},
    ]
    path.write_text(json.dumps({"blocks": [{"paragraphs": [{"lines": lines}]}]}), encoding="utf-8")
    nodes = build_hierarchy("Fen", {1: path})
    result = summarize_book(nodes, Mock())
    assert result.discarded_excerpts == 1
    assert result.excerpts[0].text == lines[-1]["text"]

