"""Test paired OCR without depending on a system Tesseract installation."""

from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from book_analyzer import ocr


@pytest.fixture
def page_images(tmp_path: Path) -> tuple[Path, Path]:
    paths = tmp_path / "ham" / "sayfa.png", tmp_path / "düzeltilmiş" / "sayfa.png"
    for path, color in zip(paths, [(10, 20, 30), (40, 50, 60)]):
        path.parent.mkdir()
        image = np.full((5, 5, 3), color, dtype=np.uint8)
        _, encoded = cv2.imencode(".png", image)
        path.write_bytes(encoded.tobytes())
    return paths


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> Mock:
    monkeypatch.setattr(ocr, "find_tesseract", lambda: "test-tesseract")
    monkeypatch.setattr(ocr.pytesseract, "get_languages", lambda: ["tur"])
    recognize = Mock(side_effect=["Çığ\n", "İğde\n"])
    monkeypatch.setattr(ocr.pytesseract, "image_to_string", recognize)
    return recognize


def test_pair_uses_same_settings_and_saves_utf8(page_images, engine, tmp_path):
    before = [path.read_bytes() for path in page_images]
    original_command = ocr.pytesseract.pytesseract.tesseract_cmd
    outputs = ocr.extract_page_texts(*page_images, tmp_path / "text")

    assert outputs["raw"].name == "sayfa_raw.txt"
    assert outputs["rectified"].name == "sayfa_rectified.txt"
    assert outputs["raw"].read_bytes() == "Çığ\n".encode("utf-8")
    assert outputs["rectified"].read_bytes() == "İğde\n".encode("utf-8")
    assert [path.read_bytes() for path in page_images] == before
    assert engine.call_count == 2
    for call, rgb in zip(engine.call_args_list, [(30, 20, 10), (60, 50, 40)]):
        assert call.kwargs == {"lang": "tur", "config": "--psm 3"}
        assert tuple(call.args[0][0, 0]) == rgb
    assert ocr.pytesseract.pytesseract.tesseract_cmd == original_command


@pytest.mark.parametrize("contents", [None, b"", b"invalid image"])
def test_invalid_image_creates_no_output(page_images, engine, tmp_path, contents):
    invalid = tmp_path / "invalid.png"
    if contents is not None:
        invalid.write_bytes(contents)
    output_dir = tmp_path / "text"
    expected = FileNotFoundError if contents is None else ValueError
    with pytest.raises(expected, match="invalid.png"):
        ocr.extract_page_texts(page_images[0], invalid, output_dir)
    assert not output_dir.exists()
    engine.assert_not_called()


def test_missing_turkish_language(page_images, engine, tmp_path, monkeypatch):
    monkeypatch.setattr(ocr.pytesseract, "get_languages", lambda: ["eng"])
    output_dir = tmp_path / "text"
    with pytest.raises(RuntimeError, match="Türkçe dil paketi"):
        ocr.extract_page_texts(*page_images, output_dir)
    assert not output_dir.exists()
    engine.assert_not_called()


def test_second_ocr_failure_creates_no_output(page_images, engine, tmp_path):
    original_command = ocr.pytesseract.pytesseract.tesseract_cmd
    engine.side_effect = ["Çığ\n", ocr.pytesseract.TesseractError(1, "engine error")]
    output_dir = tmp_path / "text"
    with pytest.raises(RuntimeError, match="düzeltilmiş"):
        ocr.extract_page_texts(*page_images, output_dir)
    assert not output_dir.exists()
    assert ocr.pytesseract.pytesseract.tesseract_cmd == original_command


def test_existing_output_is_preserved(page_images, engine, tmp_path):
    existing = tmp_path / "sayfa_rectified.txt"
    existing.write_bytes(b"existing")
    with pytest.raises(FileExistsError, match="sayfa_rectified.txt"):
        ocr.extract_page_texts(*page_images, tmp_path)
    assert existing.read_bytes() == b"existing"
    assert not (tmp_path / "sayfa_raw.txt").exists()
    engine.assert_not_called()


def test_tesseract_discovery(tmp_path, monkeypatch):
    fallback = tmp_path / "tesseract.exe"
    monkeypatch.setattr(ocr, "WINDOWS_TESSERACT", fallback)
    monkeypatch.setattr(ocr, "which", lambda executable: "path-tesseract")
    assert ocr.find_tesseract() == "path-tesseract"

    monkeypatch.setattr(ocr, "which", lambda executable: None)
    with pytest.raises(FileNotFoundError, match="Tesseract bulunamadı"):
        ocr.find_tesseract()
    fallback.touch()
    assert ocr.find_tesseract() == str(fallback)


def test_use_tesseract_allows_parallel_same_command_and_restores_previous():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    original = ocr.pytesseract.pytesseract.tesseract_cmd
    barrier = Barrier(2, timeout=2.0)

    def worker(_: int) -> str:
        with ocr.use_tesseract("parallel-tesseract"):
            barrier.wait()
            return ocr.pytesseract.pytesseract.tesseract_cmd

    with ThreadPoolExecutor(max_workers=2) as pool:
        seen = list(pool.map(worker, range(2)))

    assert seen == ["parallel-tesseract", "parallel-tesseract"]
    assert ocr.pytesseract.pytesseract.tesseract_cmd == original

