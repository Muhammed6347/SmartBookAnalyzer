"""Check layout hierarchy, heading rules, and output files."""

import json

import cv2
import numpy as np
import pytest

from book_analyzer import layout


@pytest.fixture
def ocr_rows():
    columns = ("level", "block_num", "par_num", "line_num", "left", "top",
               "width", "height", "conf", "text")
    rows = [
        (5, 2, 2, 1, 10, 90, 35, 10, 88, "Son"),
        (5, 2, 1, 2, 10, 65, 30, 10, 90, "Satır"),
        (5, 2, 1, 1, 50, 45, 30, 10, 90, "ışık"),
        (5, 2, 1, 1, 10, 45, 35, 10, 70, "İnce"),
        (5, 1, 1, 1, 70, 10, 60, 20, 95, "Gökyüzü"),
        (4, 2, 1, 1, 0, 0, 200, 40, -1, ""),
        (5, 3, 1, 1, 10, 90, 40, 50, -1, "atla"),
        (5, 3, 1, 1, 10, 90, 40, 50, 90, " "),
    ]
    return dict(zip(columns, map(list, zip(*rows))))


def test_layout_groups_and_orders_regions(ocr_rows):
    heading, body = layout.build_layout(ocr_rows, page_width=200)
    assert (heading.id, body.id) == (1, 2)
    assert [para.id for para in body.paragraphs] == [1, 2]
    first = body.paragraphs[0]
    assert [line.text for line in first.lines] == ["İnce ışık", "Satır"]
    assert first.lines[0].box == layout.Box(10, 45, 70, 10)
    assert first.lines[0].confidence == 80
    assert first.confidence == pytest.approx(250 / 3)
    assert body.confidence == pytest.approx(338 / 4)
    assert heading.paragraphs[0].lines[0].heading_candidate
    assert not any(line.heading_candidate for para in body.paragraphs for line in para.lines)


def test_heading_requires_position_and_enough_lines(ocr_rows):
    ocr_rows["left"][4] = 145
    heading = layout.build_layout(ocr_rows, page_width=200)[0]
    assert not heading.paragraphs[0].lines[0].heading_candidate

    one_row = {key: values[4:5] for key, values in ocr_rows.items()}
    heading = layout.build_layout(one_row, page_width=200)[0]
    assert not heading.paragraphs[0].lines[0].heading_candidate
    assert layout.build_layout({"level": []}, page_width=200) == []


def test_analyze_page_writes_utf8_and_visualization(tmp_path, monkeypatch, ocr_rows):
    input_path = tmp_path / "sayfa.png"
    image = np.full((130, 200, 3), 255, dtype=np.uint8)
    image[0, 0] = (10, 20, 30)
    _, encoded = cv2.imencode(".png", image)
    input_path.write_bytes(encoded.tobytes())
    original = input_path.read_bytes()
    previous_command = layout.pytesseract.pytesseract.tesseract_cmd
    monkeypatch.setattr(layout, "find_tesseract", lambda: "test-tesseract")
    monkeypatch.setattr(layout.pytesseract, "get_languages", lambda: ["tur"])

    def image_to_data(rgb, **kwargs):
        assert tuple(rgb[0, 0]) == (30, 20, 10)
        assert layout.pytesseract.pytesseract.tesseract_cmd == "test-tesseract"
        assert kwargs == {"lang": "tur", "config": "--psm 3", "output_type": "dict"}
        return ocr_rows

    monkeypatch.setattr(layout.pytesseract, "image_to_data", image_to_data)
    output_dir = tmp_path / "out"
    outputs = layout.analyze_page(input_path, output_dir)
    assert layout.pytesseract.pytesseract.tesseract_cmd == previous_command
    assert input_path.read_bytes() == original
    content = outputs["json"].read_text(encoding="utf-8")
    assert "Gökyüzü" in content
    page = json.loads(content)
    assert (page["width"], page["height"]) == (200, 130)
    assert page["blocks"][0]["paragraphs"][0]["lines"][0]["heading_candidate"]
    annotated = layout.read_image(outputs["image"])
    assert tuple(annotated[10, 70]) == (0, 0, 255)
    with pytest.raises(FileExistsError):
        layout.analyze_page(input_path, output_dir)
    assert outputs["json"].read_text(encoding="utf-8") == content


def test_missing_image_creates_no_output(tmp_path):
    output_dir = tmp_path / "out"
    with pytest.raises(FileNotFoundError, match="missing.png"):
        layout.analyze_page(tmp_path / "missing.png", output_dir)
    assert not output_dir.exists()


def test_missing_language_restores_engine_command(monkeypatch):
    previous = layout.pytesseract.pytesseract.tesseract_cmd
    monkeypatch.setattr(layout, "find_tesseract", lambda: "test-tesseract")
    monkeypatch.setattr(layout.pytesseract, "get_languages", lambda: ["eng"])
    with pytest.raises(RuntimeError, match="Türkçe dil paketi"):
        layout._ocr_data(np.zeros((10, 10, 3), dtype=np.uint8))
    assert layout.pytesseract.pytesseract.tesseract_cmd == previous
