"""Extract Turkish text from raw and rectified page images."""

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from shutil import which
from threading import Condition, Lock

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
_command_cond = Condition(_command_lock)
_active_command: str | None = None
_active_count = 0
_saved_command: str | None = None
_DEFAULT_GET_LANGUAGES = pytesseract.get_languages
_verified_languages: set[tuple[str, str]] = set()


@contextmanager
def use_tesseract(command: str) -> Iterator[None]:
    """Bind pytesseract to ``command`` while allowing concurrent OCR with the same binary."""
    global _active_command, _active_count, _saved_command
    with _command_cond:
        while _active_count > 0 and _active_command != command:
            _command_cond.wait()
        if _active_count == 0:
            _saved_command = pytesseract.pytesseract.tesseract_cmd
            pytesseract.pytesseract.tesseract_cmd = command
            _active_command = command
        _active_count += 1
    try:
        yield
    finally:
        with _command_cond:
            _active_count -= 1
            if _active_count == 0:
                pytesseract.pytesseract.tesseract_cmd = _saved_command
                _active_command = None
                _saved_command = None
                _command_cond.notify_all()


def ensure_tesseract_language(command: str, language: str = LANGUAGE) -> None:
    """Verify the Tesseract language pack once per real binary; always invoke mocked callables."""
    is_default = pytesseract.get_languages is _DEFAULT_GET_LANGUAGES
    key = (command, language)
    if is_default:
        with _command_lock:
            if key in _verified_languages:
                return
    if language not in pytesseract.get_languages():
        raise RuntimeError(f"Tesseract Türkçe dil paketini ({language}) göremiyor.")
    if is_default:
        with _command_lock:
            _verified_languages.add(key)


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
    with use_tesseract(command):
        try:
            ensure_tesseract_language(command, LANGUAGE)
            for variant, image in images.items():
                try:
                    texts[variant] = pytesseract.image_to_string(
                        image, lang=LANGUAGE, config=OCR_CONFIG
                    )
                except pytesseract.TesseractError as error:
                    raise RuntimeError(f"OCR başarısız ({inputs[variant]}): {error}") from error
        except pytesseract.TesseractNotFoundError as error:
            raise RuntimeError(f"Tesseract çalıştırılamadı: {command}") from error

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
