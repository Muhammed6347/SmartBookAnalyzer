"""Run paired OCR experiments on reproducible Turkish pages or verified photos."""

import argparse
import csv
from hashlib import sha256
import json
import platform
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import cv2
import numpy as np
import pytesseract
from PIL import Image as PillowImage
from PIL import ImageDraw, ImageFont

from book_analyzer.layout import _ocr_data, build_layout, select_single_column
from book_analyzer.metrics import levenshtein_distance, normalize_text
from book_analyzer.ocr import BASELINE_PSM, OCR_CONFIG, SINGLE_COLUMN_CONFIG, SINGLE_COLUMN_PSM, find_tesseract
from book_analyzer.perspective import detect_page_corners, warp_page
from book_analyzer.preprocessing import Image, adaptive_threshold, gaussian_blur, read_image, to_grayscale

PASSAGES = (
    """Gölün kıyısında ince bir sis vardı.
Güneş yükselince suyun üzerinde küçük ışık halkaları belirdi.
Kıyıda büyüyen çınarın gölgesi taşların arasına uzandı.
Bir ördek suya girince kıyıya doğru sığ dalgalar yayıldı.

Öğleye doğru rüzgâr yavaşladı ve göl yeniden duruldu.
Kuşlar çalılıkların arasından çıkıp alçak dallara kondu.
Yaprakların arasından süzülen ışık toprağı ısıttı.
Gölün yüzeyi akşama kadar gökyüzünün rengini taşıdı.""",
    """Atölyede üç küçük kâğıt uçak hazırlandı.
İlk uçağın kanatları geniş, ikinci uçağın kanatları dardı.
Üçüncü uçağın uçları yukarı doğru hafifçe kıvrılmıştı.
Her uçak aynı çizginin gerisinden sırayla havaya bırakıldı.

Geniş kanatlı uçak daha uzun süre havada süzüldü.
Dar kanatlı uçak ise başlangıçta daha hızlı ilerledi.
Ölçüm tekrarlanırken başlangıç çizgisi ve yükseklik sabit kaldı.
Sonuçlar çizelgeye işlendi ve her uçuş ayrı değerlendirildi.""",
    """Bahçenin köşesinde küçük bir yağmur ölçeri duruyordu.
Gece yağan yağmur, ölçerin saydam kabında birikmişti.
Sabah su düzeyi işaretli çizginin biraz üstüne çıkmıştı.
Ölçüm tamamlanınca kap boşaltıldı ve yerine kondu.

Bir sonraki gün gökyüzü açıktı ve yeni yağış görülmedi.
Öğleden sonra gölgede duran toprak hâlâ nemliydi.
Güneş alan bölümün yüzeyi daha çabuk kurudu.
İki ölçüm gününün gözlemleri deftere ayrı ayrı yazıldı.""",
)
CONDITIONS = ("normal", "egik", "bulanik", "golgeli", "perspektif")
METHODS = (
    ("raw_psm3", BASELINE_PSM, False),
    ("gray_psm3", BASELINE_PSM, False),
    ("binary_psm3", BASELINE_PSM, False),
    ("gray_psm6", SINGLE_COLUMN_PSM, False),
    ("single_column_gray", SINGLE_COLUMN_PSM, False),
    ("rectified_raw_psm3", BASELINE_PSM, True),
    ("rectified_single_column_gray", SINGLE_COLUMN_PSM, True),
)
COLORS = ("#334155", "#0284c7", "#f59e0b", "#0d9488", "#7c3aed", "#be123c", "#4d7c0f")


@dataclass(frozen=True)
class Sample:
    name: str
    condition: str
    image: Path
    reference: str


@dataclass(frozen=True)
class Measurement:
    sample: str
    condition: str
    method: str
    psm: int
    repeat: int
    status: str
    crop_used: bool | None
    reference_characters: int
    reference_words: int
    character_edits: int | None
    word_edits: int | None
    cer: float | None
    wer: float | None
    elapsed_ms: float
    error: str = ""


def render_page(text: str, font_path: Path) -> Image:
    """Render every reference line inside a visible page border."""
    page = PillowImage.new("RGB", (1100, 820), "#faf8ef")
    font = ImageFont.truetype(str(font_path), 30)
    draw = ImageDraw.Draw(page)
    for number, line in enumerate(text.splitlines()):
        if draw.textlength(line, font=font) > 950:
            raise ValueError("Referans satırı sayfa genişliğine sığmıyor.")
        draw.text((65, 118 + number * 61), line, font=font, fill="#202024")
    return cv2.cvtColor(np.asarray(page), cv2.COLOR_RGB2BGR)


def make_variant(page: Image, condition: str) -> Image:
    """Apply one controlled perturbation to the original rendered page."""
    h, w = page.shape[:2]
    canvas = cv2.copyMakeBorder(page, 115, 115, 150, 150, cv2.BORDER_CONSTANT, value=(44, 44, 44))
    height, width = canvas.shape[:2]
    if condition == "normal":
        return canvas
    if condition == "egik":
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), 8, 1)
        return cv2.warpAffine(canvas, matrix, (width, height), borderValue=(44, 44, 44))
    if condition == "bulanik":
        return cv2.GaussianBlur(canvas, (13, 13), 3.2)
    if condition == "golgeli":
        x = np.arange(width)
        factor = 1 - 0.62 * np.exp(-((x - width * 0.60) / (width * 0.18)) ** 2)
        return np.rint(canvas * factor[None, :, None]).astype(np.uint8)
    if condition == "perspektif":
        start = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        end = np.float32([[260, 100], [1210, 195], [1130, 930], [125, 825]])
        matrix = cv2.getPerspectiveTransform(start, end)
        return cv2.warpPerspective(page, matrix, (width, height), borderValue=(44, 44, 44))
    raise ValueError(f"Bilinmeyen görüntü koşulu: {condition}")


def synthetic_samples(output: Path, font_path: Path) -> list[Sample]:
    """Save generated images and exact UTF-8 rendering references."""
    output.mkdir()
    samples = []
    for index, text in enumerate(PASSAGES, start=1):
        name = f"page_{index:02}"
        (output / f"{name}_reference.txt").write_text(text + "\n", encoding="utf-8")
        original = render_page(text, font_path)
        for condition in CONDITIONS:
            path = output / f"{name}_{condition}.png"
            success, buffer = cv2.imencode(".png", make_variant(original, condition))
            if not success:
                raise OSError(f"PNG üretilemedi: {path}")
            path.write_bytes(buffer.tobytes())
            samples.append(Sample(name, condition, path, text))
    return samples


def real_samples(manifest: Path) -> list[Sample]:
    """Load explicitly verified photo references without copying source material."""
    data = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(data, list) or not data:
        raise ValueError("Gerçek fotoğraf bildirimi en az bir örnek içermelidir.")
    samples = []
    seen = set()
    for item in data:
        if not isinstance(item, dict) or item.get("verified") is not True:
            raise ValueError("Her gerçek fotoğraf için doğrulanmış referans gereklidir.")
        key = (item["id"], item["condition"])
        if key in seen:
            raise ValueError(f"Yinelenen fotoğraf kimliği ve koşul: {key}")
        seen.add(key)
        text = (manifest.parent / item["reference"]).read_text(encoding="utf-8-sig")
        if not normalize_text(text):
            raise ValueError(f"Referans metni boş: {item['id']}")
        samples.append(Sample(*key, manifest.parent / item["image"], text))
    return samples


def _recognize(image: Image, method: str, psm: int) -> tuple[str, bool | None]:
    crop = None
    if method.endswith("single_column_gray"):
        image, data, crop_box = select_single_column(image)
        crop = crop_box is not None
    else:
        if method.startswith("gray_"):
            image = to_grayscale(image)
        elif method == "binary_psm3":
            image = adaptive_threshold(gaussian_blur(to_grayscale(image)))
        data = _ocr_data(image, OCR_CONFIG if psm == BASELINE_PSM else SINGLE_COLUMN_CONFIG)
    blocks = build_layout(data, image.shape[1])
    return " ".join(
        line.text
        for block in blocks for paragraph in block.paragraphs for line in paragraph.lines
    ), crop


def measure(sample: Sample, image: Image, method: tuple[str, int, bool], repeat: int) -> Measurement:
    """Time one independent run and score its normalized OCR output."""
    name, psm, rectify = method
    reference = normalize_text(sample.reference)
    words = reference.split()
    start = perf_counter()
    if rectify:
        try:
            image = warp_page(image, detect_page_corners(image))
        except ValueError as error:
            return Measurement(sample.name, sample.condition, name, psm, repeat, "no_corners",
                               None, len(reference), len(words), None, None, None, None,
                               (perf_counter() - start) * 1000, str(error))
    text, crop = _recognize(image, name, psm)
    elapsed = (perf_counter() - start) * 1000
    text = normalize_text(text)
    char_edits = levenshtein_distance(reference, text)
    word_edits = levenshtein_distance(words, text.split())
    return Measurement(sample.name, sample.condition, name, psm, repeat, "ok", crop,
                       len(reference), len(words), char_edits, word_edits,
                       char_edits / len(reference), word_edits / len(words), elapsed)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows: list[Measurement]) -> list[dict]:
    """Give each page equal weight and use median timing across repetitions."""
    groups = defaultdict(list)
    for row in rows:
        groups[row.condition, row.method].append(row)
    report = []
    for (condition, method), group in groups.items():
        valid = [row for row in group if row.status == "ok"]
        pages = defaultdict(list)
        for row in valid:
            pages[row.sample].append(row)
        report.append({
            "condition": condition,
            "method": method,
            "pages": len(pages),
            "attempts": len(group),
            "no_corners": len(group) - len(valid),
            "cer": mean(mean(row.cer for row in runs) for runs in pages.values()) if pages else None,
            "wer": mean(mean(row.wer for row in runs) for runs in pages.values()) if pages else None,
            "median_ms": median(row.elapsed_ms for row in valid) if valid else None,
        })
    return report


def perspective_pairs(rows: list[Measurement]) -> list[dict]:
    """Compare correction with uncorrected OCR on identical samples and repeats."""
    by_key = {(r.sample, r.condition, r.repeat, r.method): r for r in rows}
    pairs = []
    for row in rows:
        if not row.method.startswith("rectified_"):
            continue
        base = by_key[row.sample, row.condition, row.repeat, row.method.removeprefix("rectified_")]
        pairs.append({
            "sample": row.sample, "condition": row.condition, "repeat": row.repeat,
            "method": base.method, "status": row.status,
            "cer_delta": row.cer - base.cer if row.status == "ok" else None,
            "wer_delta": row.wer - base.wer if row.status == "ok" else None,
            "elapsed_delta_ms": row.elapsed_ms - base.elapsed_ms if row.status == "ok" else None,
        })
    return pairs


def plot_report(path: Path, rows: list[dict], key: str, label: str, *, methods: tuple[str, ...] | None = None) -> None:
    """Plot the condition-wise comparisons on a shared numeric scale."""
    from matplotlib import use

    use("Agg")
    import matplotlib.pyplot as plt

    conditions = list(dict.fromkeys(row["condition"] for row in rows))
    factor = 1 if key == "median_ms" else 100
    unit = "ms" if key == "median_ms" else "%"
    maximum = max((float(row[key]) * factor for row in rows if row[key] not in (None, "")),
                  default=0) or 1
    figure, axes = plt.subplots(len(conditions), 1, figsize=(11, 2.8 * len(conditions) + 0.6),
                                sharex=True, squeeze=False, layout="constrained")
    figure.suptitle(label, fontsize=16)
    names = methods or tuple(method for method, _, _ in METHODS)
    for condition, axis in zip(conditions, axes[:, 0], strict=True):
        by_method = {row["method"]: row for row in rows if row["condition"] == condition}
        for i, (name, color) in enumerate(zip(names, COLORS[:len(names)], strict=True)):
            value = by_method[name][key]
            if value in (None, ""):
                axis.text(maximum * 0.012, i, "Ölçülemedi", va="center", color="#64748b")
            else:
                number = float(value) * factor
                axis.barh(i, number, color=color, height=0.64)
                axis.text(number + maximum * 0.012, i, f"{number:.2f}", va="center", fontsize=8)
        display_names = {
            "normal": "Normal", "egik": "Eğik", "bulanik": "Bulanık",
            "golgeli": "Gölgeli", "perspektif": "Perspektifi bozulmuş",
            "fotograf": "Kitap fotoğrafı",
        }
        axis.set_title(display_names.get(condition, condition), loc="left")
        axis.set_yticks(range(len(names)), labels=names)
        axis.invert_yaxis()
        axis.set_xlim(0, maximum * 1.16)
        axis.grid(axis="x", alpha=0.22)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set_xlabel(unit)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def main() -> None:
    """Run one dataset in a new output directory and write its CSVs and plots."""
    parser = argparse.ArgumentParser(description="Türkçe OCR deneyini çalıştır.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/arial.ttf"))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--real-manifest", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Tekrar sayısı pozitif olmalıdır.")
    try:
        real = real_samples(args.real_manifest) if args.real_manifest else None
        args.output.mkdir(parents=True, exist_ok=False)
        samples = real if real is not None else synthetic_samples(args.output / "samples", args.font)
        pytesseract.pytesseract.tesseract_cmd = find_tesseract()
        version = str(pytesseract.get_tesseract_version()).splitlines()[0]
        image = read_image(samples[0].image)
        _recognize(image, "raw_psm3", BASELINE_PSM)  # One unrecorded warm-up.
        rows = []
        for sample in samples:
            image = read_image(sample.image)
            for repeat in range(1, args.repeats + 1):
                offset = (len(rows) // len(METHODS)) % len(METHODS)
                for method in METHODS[offset:] + METHODS[:offset]:
                    rows.append(measure(sample, image, method, repeat))
            print(f"{sample.name} {sample.condition} tamamlandı.", flush=True)
        aggregate_rows = aggregate(rows)
        write_csv(args.output / "measurements.csv", [asdict(row) for row in rows])
        write_csv(args.output / "comparison.csv", aggregate_rows)
        write_csv(args.output / "perspective_pairs.csv", perspective_pairs(rows))
        dataset = "Gerçek kitap fotoğrafı" if real is not None else "Sentetik sayfalar"
        for key, title in (("cer", "Makro CER"), ("wer", "Makro WER"), ("median_ms", "Medyan işlem süresi")):
            plot_report(args.output / f"{key}.png", aggregate_rows, key, f"{dataset} | {title}")
        (args.output / "run.json").write_text(json.dumps({
            "dataset": "real" if real is not None else "synthetic",
            "images": len(samples), "repeats": args.repeats, "rows": len(rows),
            "python": platform.python_version(), "opencv": cv2.__version__,
            "tesseract": version, "language": "tur", "font": args.font.name,
            "font_sha256": sha256(args.font.read_bytes()).hexdigest(),
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Hata: {error}\n")


if __name__ == "__main__":
    main()
