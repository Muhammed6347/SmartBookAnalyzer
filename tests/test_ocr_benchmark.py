"""Verify experimental pairing, metric arithmetic and reference safety."""

import json

import numpy as np
import pytest

from experiments import ocr_benchmark as bench
from experiments import ocr_provider_benchmark as prov_bench
from experiments.pilot_dataset import PilotPage


def test_five_variants_preserve_canvas_shape_and_leave_source_intact():
    page = np.full((820, 1100, 3), 250, dtype=np.uint8)
    page[200:230, 300:700] = 12
    before = page.copy()
    variants = [bench.make_variant(page, condition) for condition in bench.CONDITIONS]
    assert all(image.shape == (1050, 1400, 3) for image in variants)
    assert all(not np.array_equal(variants[0], image) for image in variants[1:])
    assert np.array_equal(page, before)


def test_paired_comparison_excludes_failed_perspective(monkeypatch, tmp_path):
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    sample = bench.Sample("one", "perspektif", tmp_path / "unused.png", "Çığ ışık.")
    monkeypatch.setattr(bench, "_recognize", lambda *args: ("Çağ ışık.", None))
    baseline = bench.measure(sample, image, bench.METHODS[0], 1)
    assert baseline.reference_characters == 9
    assert baseline.character_edits == 1
    assert baseline.cer == pytest.approx(1 / 9)
    assert baseline.wer == pytest.approx(1 / 2)
    assert baseline.elapsed_ms >= 0

    def fail(_image):
        raise ValueError("Köşe bulunamadı")

    monkeypatch.setattr(bench, "detect_page_corners", fail)
    corrected = bench.measure(sample, image, bench.METHODS[5], 1)
    assert corrected.status == "no_corners"
    assert corrected.cer is None
    groups = bench.aggregate([baseline, corrected])
    assert groups[1]["pages"] == 0 and groups[1]["no_corners"] == 1
    assert groups[1]["median_ms"] is None
    assert bench.perspective_pairs([baseline, corrected])[0]["cer_delta"] is None


def test_successful_pair_reports_signed_change(monkeypatch, tmp_path):
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    corrected_image = image.copy()
    sample = bench.Sample("one", "perspektif", tmp_path / "unused.png", "Çığ ışık.")
    monkeypatch.setattr(bench, "_recognize", lambda img, *_: (
        "Çığ ışık." if img is corrected_image else "Çağ ışık.", None
    ))
    monkeypatch.setattr(bench, "detect_page_corners", lambda _: None)
    monkeypatch.setattr(bench, "warp_page", lambda *_: corrected_image)
    baseline = bench.measure(sample, image, bench.METHODS[0], 1)
    rectified = bench.measure(sample, image, bench.METHODS[5], 1)
    pair, = bench.perspective_pairs([baseline, rectified])
    assert pair["cer_delta"] == pytest.approx(-1 / 9)
    assert pair["wer_delta"] == pytest.approx(-1 / 2)


def test_real_manifest_requires_verified_nonempty_utf8_reference(tmp_path):
    path = tmp_path / "manifest.json"
    entry = {"id": "one", "condition": "photo", "reference": "ref.txt", "image": "foto.png"}
    path.write_text(json.dumps([entry]), encoding="utf-8")
    with pytest.raises(ValueError, match="doğrulanmış"):
        bench.real_samples(path)
    entry["verified"] = True
    path.write_text(json.dumps([entry]), encoding="utf-8")
    reference = tmp_path / "ref.txt"
    reference.write_text(" \n", encoding="utf-8")
    with pytest.raises(ValueError, match="boş"):
        bench.real_samples(path)
    reference.write_text("Çığ, gölge ve ışık.", encoding="utf-8")
    sample, = bench.real_samples(path)
    assert sample.reference == "Çığ, gölge ve ışık."
    assert sample.image == tmp_path / "foto.png"


def test_synthetic_utf8_references_match_rendered_input(tmp_path, monkeypatch):
    rendered = []
    monkeypatch.setattr(bench, "render_page", lambda text, _: rendered.append(text))
    monkeypatch.setattr(bench, "make_variant", lambda *_: np.zeros((10, 10, 3), dtype=np.uint8))
    samples = bench.synthetic_samples(tmp_path / "samples", tmp_path / "font.ttf")
    assert len(samples) == 15
    assert len(rendered) == 3
    for sample in samples:
        assert sample.image.is_file()
        reference = sample.image.parent / f"{sample.name}_reference.txt"
        assert reference.read_text(encoding="utf-8").rstrip() == sample.reference
        assert sample.reference in rendered


def test_provider_benchmark_markdown_strip_and_scoring_keeps_raw_vs_diagnostic_separate():
    page = PilotPage(
        page=1,
        chapter="Bölüm 1: Test",
        heading="Alt Başlık",
        paragraphs=("Merhaba dünya.",),
        condition="normal",
    )
    row = prov_bench._score_ocr_output(
        page,
        "# Bölüm 1: Test\n## Alt Başlık\nMerhaba dünya.",
        elapsed_ms=123.456,
        method="evren_dots_ocr",
    )
    assert row["cer"] > 0.0
    assert row["wer"] > 0.0
    assert row["cer_markdown_stripped"] == pytest.approx(0.0)
    assert row["wer_markdown_stripped"] == pytest.approx(0.0)
    assert row["elapsed_ms"] == 123.46


def test_provider_benchmark_summary_tracks_errors_without_faking_metrics():
    page = PilotPage(
        page=1,
        chapter="Bölüm 1",
        heading="Başlık",
        paragraphs=("Deneme.",),
        condition="normal",
    )
    ok_row = prov_bench._score_ocr_output(page, "Bölüm 1\nBaşlık\nDeneme.", 250.0, "evren_dots_ocr")
    err_row = {
        "method": "evren_dots_ocr",
        "page": 2,
        "condition": "golgeli",
        "reference_chars": 20,
        "reference_words": 3,
        "char_edits": "",
        "word_edits": "",
        "cer": "",
        "wer": "",
        "cer_markdown_stripped": "",
        "wer_markdown_stripped": "",
        "elapsed_ms": 5000.0,
        "error": "timeout",
    }
    summary = {row["method"]: row for row in prov_bench._summarize_overall([ok_row, err_row])}
    dots = summary["evren_dots_ocr"]
    assert dots["pages_evaluated"] == 1
    assert dots["error_count"] == 1
    assert dots["mean_cer"] == pytest.approx(0.0)
    assert dots["median_ms"] == 250.0

    raw = summary["tesseract_raw_psm3"]
    assert raw["pages_evaluated"] == 0
    assert raw["error_count"] == 0
    assert raw["mean_cer"] == ""
