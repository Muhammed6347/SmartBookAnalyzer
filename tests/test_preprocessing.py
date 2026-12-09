from pathlib import Path

import cv2
import numpy as np
import pytest

from book_analyzer.preprocessing import (
    adaptive_threshold,
    gaussian_blur,
    preprocess_image,
    read_image,
    to_grayscale,
)


@pytest.fixture
def synthetic_page(tmp_path: Path) -> Path:
    image = np.full((80, 120, 3), 230, dtype=np.uint8)
    cv2.rectangle(image, (20, 15), (90, 40), (30, 60, 120), -1)
    path = tmp_path / "sayfa_ışık.png"
    success, encoded = cv2.imencode(".png", image)
    assert success
    path.write_bytes(encoded.tobytes())
    return path


def test_preprocessing_stages(synthetic_page: Path) -> None:
    color = read_image(synthetic_page)
    assert color.shape == (80, 120, 3)
    gray = to_grayscale(color)
    assert gray.shape == (80, 120)
    assert gray[20, 30] == 75
    blurred = gaussian_blur(gray)
    assert gray[20, 19] > blurred[20, 19] > gray[20, 20]
    binary = adaptive_threshold(blurred)
    assert binary.shape == gray.shape
    assert binary.dtype == np.uint8
    assert set(np.unique(binary)) == {0, 255}


def test_pipeline_preserves_input_and_saves_outputs(
    synthetic_page: Path, tmp_path: Path
) -> None:
    original = synthetic_page.read_bytes()
    output_dir = tmp_path / "işlenmiş"
    paths = preprocess_image(synthetic_page, output_dir)

    assert set(paths) == {"gray", "blurred", "binary"}
    for stage, path in paths.items():
        assert path == output_dir / f"{synthetic_page.stem}_{stage}.png"
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
        assert image.shape == (80, 120)
        if stage == "binary":
            assert set(np.unique(image)) == {0, 255}
    with pytest.raises(FileExistsError, match="Çıktı zaten var"):
        preprocess_image(synthetic_page, output_dir)
    assert synthetic_page.read_bytes() == original


@pytest.mark.parametrize("contents", [b"", b"not an image"])
def test_invalid_image(tmp_path: Path, contents: bytes) -> None:
    path = tmp_path / "invalid.png"
    path.write_bytes(contents)
    output_dir = tmp_path / "processed"
    with pytest.raises(ValueError, match="Görüntü"):
        preprocess_image(path, output_dir)
    assert not output_dir.exists()


def test_missing_image(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing.png"):
        read_image(tmp_path / "missing.png")
