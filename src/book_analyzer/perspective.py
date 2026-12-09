"""Detect a page outline and rectify its perspective."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from .preprocessing import Image, gaussian_blur, read_image, to_grayscale

Corners = NDArray[np.float32]


def order_corners(points: NDArray[np.number]) -> Corners:
    """Order a convex quadrilateral clockwise from its upper-left corner."""
    corners = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(corners) != 4 or not np.isfinite(corners).all():
        raise ValueError("Dört geçerli köşe koordinatı gerekli.")
    hull = cv2.convexHull(corners, clockwise=False).reshape(-1, 2)
    if len(hull) != 4:
        raise ValueError("Köşeler dışbükey bir dörtgen oluşturmalı.")
    # Image y coordinates increase downwards, so this hull runs clockwise on screen.
    top_left = np.lexsort((hull[:, 1], hull.sum(axis=1)))[0]
    return np.roll(hull, -top_left, axis=0)


def detect_page_corners(image: Image) -> Corners:
    """Find the largest plausible convex page outline in a BGR image."""
    gray = gaussian_blur(to_grayscale(image))
    edges = cv2.Canny(gray, 50, 150)
    # Join short gaps in the detected border before finding closed outlines.
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    height, width = gray.shape
    image_area = height * width
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(contour)
        if area < 0.10 * image_area:
            break
        if area > 0.98 * image_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(polygon) == 4 and cv2.isContourConvex(polygon):
            return order_corners(polygon)
    raise ValueError("Uygun sayfa sınırı bulunamadı. Dört köşenin görünür olduğu bir fotoğraf kullanın.")


def warp_page(image: Image, corners: Corners) -> Image:
    """Map page corners to a rectangular image using a homography."""
    top_left, top_right, bottom_right, bottom_left = corners
    width = int(round(max(
        np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left)
    ))) + 1
    height = int(round(max(
        np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right)
    ))) + 1
    if min(width, height) < 2:
        raise ValueError("Dönüşüm için sayfa boyutları çok küçük.")
    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(corners, destination)
    return cv2.warpPerspective(image, matrix, (width, height))


def draw_page_corners(image: Image, corners: Corners) -> Image:
    """Draw the outline and number its corners on a copy of the input."""
    annotated = image.copy()
    points = np.rint(corners).astype(np.int32)
    radius = max(4, round(min(image.shape[:2]) * 0.006))
    cv2.polylines(annotated, [points], True, (0, 255, 0), max(2, radius // 3))
    for index, (x, y) in enumerate(points, start=1):
        cv2.circle(annotated, (x, y), radius, (0, 0, 255), -1)
        label_x = min(x + radius, max(0, image.shape[1] - 3 * radius))
        label_y = int(np.clip(y - radius, radius, image.shape[0] - 1))
        cv2.putText(
            annotated, str(index), (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX, radius / 10, (0, 0, 255), max(1, radius // 4),
        )
    return annotated


def rectify_page(input_path: Path, output_dir: Path) -> dict[str, Path]:
    """Write diagnostic and rectified PNGs without overwriting files."""
    image = read_image(input_path)
    corners = detect_page_corners(image)
    paths = {
        "corners": output_dir / f"{input_path.stem}_corners.png",
        "rectified": output_dir / f"{input_path.stem}_rectified.png",
    }
    for path in paths.values():
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Çıktı zaten var: {path}")

    images = {"corners": draw_page_corners(image, corners), "rectified": warp_page(image, corners)}
    encoded_images = {}
    for stage, path in paths.items():
        success, encoded = cv2.imencode(".png", images[stage])
        if not success:
            raise OSError(f"PNG oluşturulamadı: {path}")
        encoded_images[path] = encoded
    output_dir.mkdir(parents=True, exist_ok=True)
    for path, encoded in encoded_images.items():
        with path.open("xb") as output:
            output.write(encoded.tobytes())
    return paths


def main() -> None:
    """Run page detection and perspective correction from the command line."""
    parser = argparse.ArgumentParser(description="Sayfa sınırını bul ve perspektifi düzelt.")
    parser.add_argument("input", type=Path, help="Giriş görüntüsünün yolu")
    parser.add_argument("output_dir", type=Path, help="PNG çıktılarının klasörü")
    args = parser.parse_args()
    try:
        paths = rectify_page(args.input, args.output_dir)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"Hata: {error}\n")
    for path in paths.values():
        print(path)


if __name__ == "__main__":
    main()
