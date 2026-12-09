"""Extract Turkish text from raw and rectified page images."""

import argparse
from pathlib import Path
from shutil import which
from threading import Lock

import cv2
import pytesseract

from .preprocessing import read_image

WINDOWS_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
LANGUAGE = "tur"
BASELINE_PSM = 3
SINGLE_COLUMN_PSM = 6
OCR_CONFIG = f"--psm {BASELINE_PSM}"
SINGLE_COLUMN_CONFIG = f"--psm {SINGLE_COLUMN_PSM}"
_command_lock = Lock()


def find_tesseract() -> str:
    """Find Tesseract on PATH or at the default Windows installation path."""
    command = which("tesseract")
    if command:
        return command
    if WINDOWS_TESSERACT.is_file():
        return str(WINDOWS_TESSERACT)
    raise FileNotFoundError(
        f"Tesseract bulunamadı. PATH veya kurulum konumunu kontrol edin: {WINDOWS_TESSERACT}"
    )


def extract_page_texts(raw_path: Path, rectified_path: Path, output_dir: Path) -> dict[str, Path]:
    """Run identical Turkish OCR settings on both images and save separate UTF-8 files."""
    inputs = {"raw": raw_path, "rectified": rectified_path}
    outputs = {
        variant: output_dir / f"{raw_path.stem}_{variant}.txt" for variant in inputs
    }
    for path in outputs.values():
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Çıktı zaten var: {path}")

    images = {
        variant: cv2.cvtColor(read_image(path), cv2.COLOR_BGR2RGB)
        for variant, path in inputs.items()
    }
    command = find_tesseract()
    texts: dict[str, str] = {}
    with _command_lock:
        previous_command = pytesseract.pytesseract.tesseract_cmd
        pytesseract.pytesseract.tesseract_cmd = command
        try:
            if LANGUAGE not in pytesseract.get_languages():
                raise RuntimeError("Tesseract Türkçe dil paketini (tur) göremiyor.")
            for variant, image in images.items():
                try:
                    texts[variant] = pytesseract.image_to_string(
                        image, lang=LANGUAGE, config=OCR_CONFIG
                    )
                except pytesseract.TesseractError as error:
                    raise RuntimeError(f"OCR başarısız ({inputs[variant]}): {error}") from error
        except pytesseract.TesseractNotFoundError as error:
            raise RuntimeError(f"Tesseract çalıştırılamadı: {command}") from error
        finally:
            pytesseract.pytesseract.tesseract_cmd = previous_command

    output_dir.mkdir(parents=True, exist_ok=True)
    for variant, path in outputs.items():
        with path.open("x", encoding="utf-8", newline="\n") as output:
            output.write(texts[variant])
    return outputs


def main() -> None:
    """Run paired OCR from the command line."""
    parser = argparse.ArgumentParser(description="Ham ve düzeltilmiş sayfadan Türkçe metin çıkar.")
    parser.add_argument("raw", type=Path, help="Ham sayfa görüntüsü")
    parser.add_argument("rectified", type=Path, help="Perspektifi düzeltilmiş sayfa görüntüsü")
    parser.add_argument("output_dir", type=Path, help="TXT çıktı klasörü")
    args = parser.parse_args()
    try:
        outputs = extract_page_texts(args.raw, args.rectified, args.output_dir)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"Hata: {error}\n")
    for path in outputs.values():
        print(path)


if __name__ == "__main__":
    main()
