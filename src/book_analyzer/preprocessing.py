"""Generate grayscale, blurred, and binary versions of a page image."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]


def read_image(path: Path) -> Image:
    """Decode a local image as an 8-bit BGR array."""
    data = path.read_bytes()
    if not data:
        raise ValueError(f"Görüntü dosyası boş: {path}")
    try:
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as error:
        raise ValueError(f"Görüntü çözülemedi: {path}") from error
    if image is None:
        raise ValueError(f"Görüntü çözülemedi: {path}")
    return image


def to_grayscale(image: Image) -> Image:
    """Convert an 8-bit BGR image to a single channel."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def gaussian_blur(image: Image) -> Image:
    """Smooth a grayscale image using a 5-by-5 Gaussian kernel."""
    return cv2.GaussianBlur(image, (5, 5), sigmaX=0)


def adaptive_threshold(image: Image) -> Image:
    """Binarize a grayscale image using a local Gaussian-weighted threshold."""
    return cv2.adaptiveThreshold(
        image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )


def preprocess_image(input_path: Path, output_dir: Path) -> dict[str, Path]:
    """Save the three stages as PNG files without overwriting existing files."""
    gray = to_grayscale(read_image(input_path))
    blurred = gaussian_blur(gray)
    binary = adaptive_threshold(blurred)
    stages = {"gray": gray, "blurred": blurred, "binary": binary}
    paths = {stage: output_dir / f"{input_path.stem}_{stage}.png" for stage in stages}
    for path in paths.values():
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Çıktı zaten var: {path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for stage, image in stages.items():
        path = paths[stage]
        success, encoded = cv2.imencode(".png", image)
        if not success:
            raise OSError(f"PNG oluşturulamadı: {path}")
        with path.open("xb") as output:
            output.write(encoded.tobytes())
    return paths


def main() -> None:
    """Run the preprocessing pipeline from the command line."""
    parser = argparse.ArgumentParser(description="Bir kitap sayfası görüntüsünü işle.")
    parser.add_argument("input", type=Path, help="Giriş görüntüsünün yolu")
    parser.add_argument("output_dir", type=Path, help="PNG çıktılarının klasörü")
    args = parser.parse_args()
    try:
        paths = preprocess_image(args.input, args.output_dir)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"Hata: {error}\n")
    for path in paths.values():
        print(path)


if __name__ == "__main__":
    main()
