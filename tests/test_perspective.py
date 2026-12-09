from pathlib import Path

import cv2
import numpy as np
import pytest

from book_analyzer.perspective import (
    detect_page_corners,
    order_corners,
    rectify_page,
    warp_page,
)
from book_analyzer.preprocessing import Image, read_image


@pytest.fixture
def tilted_page() -> tuple[Image, np.ndarray]:
    corners = np.array([[75, 60], [345, 92], [300, 315], [52, 273]], np.float32)
    page = np.full((200, 260, 3), 235, dtype=np.uint8)
    cv2.line(page, (25, 70), (235, 70), (0, 0, 0), 5)
    rectangle = np.array([[0, 0], [259, 0], [259, 199], [0, 199]], np.float32)
    transform = cv2.getPerspectiveTransform(rectangle, corners)
    image = cv2.warpPerspective(page, transform, (420, 360), borderValue=(35, 35, 35))
    return image, corners


def test_order_corners(tilted_page: tuple[Image, np.ndarray]) -> None:
    _, expected = tilted_page
    np.testing.assert_array_equal(order_corners(expected[[2, 0, 3, 1]]), expected)


def test_detect_and_rectify(tilted_page: tuple[Image, np.ndarray]) -> None:
    image, expected = tilted_page
    detected = detect_page_corners(image)
    np.testing.assert_allclose(detected, expected, atol=3)

    rectified = warp_page(image, detected)
    height, width = rectified.shape[:2]
    assert 225 <= height <= 235
    assert 268 <= width <= 278
    # A line drawn at 70/199 of the original page height becomes horizontal again.
    columns = (width // 4, width // 2, 3 * width // 4)
    for column in columns:
        dark_rows = np.flatnonzero(rectified[10:-10, column, 0] < 60) + 10
        assert len(dark_rows) >= 3
        assert np.median(dark_rows) == pytest.approx(70 / 199 * (height - 1), abs=2)


def test_save_outputs_preserves_source(
    tilted_page: tuple[Image, np.ndarray], tmp_path: Path
) -> None:
    image, _ = tilted_page
    source = tmp_path / "eğik_sayfa.png"
    success, png = cv2.imencode(".png", image)
    assert success
    source.write_bytes(png.tobytes())
    paths = rectify_page(source, tmp_path / "processed")

    assert paths["corners"].name == "eğik_sayfa_corners.png"
    assert paths["rectified"].name == "eğik_sayfa_rectified.png"
    annotated = read_image(paths["corners"])
    assert annotated.shape == image.shape
    for x, y in detect_page_corners(image).astype(int):
        np.testing.assert_array_equal(annotated[y, x], [0, 0, 255])
    assert read_image(paths["rectified"]).shape[0] < image.shape[0]
    with pytest.raises(FileExistsError, match="Çıktı zaten var"):
        rectify_page(source, tmp_path / "processed")
    assert source.read_bytes() == png.tobytes()


def test_no_page_boundary() -> None:
    blank = np.full((200, 300, 3), 127, dtype=np.uint8)
    with pytest.raises(ValueError, match="Uygun sayfa sınırı bulunamadı"):
        detect_page_corners(blank)
