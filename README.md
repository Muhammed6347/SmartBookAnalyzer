# Akıllı Kitap Analiz ve Özetleme Sistemi

Türkçe fiziksel kitap sayfalarını görüntüden metne dönüştüren, dokümanın **bölüm → başlık → paragraf** hiyerarşisini kullanarak kaynak temelli soru-cevap ve özetleme yapan, bileşenlerin etkisini deneysel olarak ölçen araştırma prototipi ve Flutter mobil uygulaması.

---

## Temel Yetenekler
- **Görüntü İşleme & Perspektif:** Gri tonlama, Gauss bulanıklaştırma, adaptif eşikleme, dörtgen sayfa sınırı tespiti ve perspektif düzeltme (`preprocessing.py`, `perspective.py`).
- **Türkçe OCR & Düzen Analizi:** Tesseract 5.5.3 (`tur`) ile ham/işlenmiş metin çıkarma, `auto_quality` görüntü kalitesi seçimi ve blok-paragraf-satır-başlık hiyerarşisi (`ocr.py`, `layout.py`, `quality_ocr.py`).
- **Hiyerarşik RAG & Sağlayıcılar:** Düz ve üst-alt (parent-child) ChromaDB indeksleme; varsayılan yerel CPU `intfloat/multilingual-e5-small` + Ollama `qwen3:4b`, isteğe bağlı EVREN (`qwen3-embedding-8b`, `qwen3-reranker-8b`) ve NVIDIA NIM (`thinkingmachines/inkling-2-small`) desteği (`hierarchical_rag.py`, `evren.py`, `rerank_retrieval.py`, `llm.py`).
- **Kaynaklı Soru-Cevap & Özetleme:** Birebir alıntı ve bağımsız kanıt denetimli QA (`qa.py`, `strict_grounding`), çok sayfalı kitaplar için aşamalı indirgemeli (*map-reduce*) kaynaklı özetleme (`summarization.py`, `grounded_summary.py`).
- **Ölçüm & Deneyler:** CER, WER, ROUGE-1/2/L (`metrics.py`), Tesseract vs. EVREN OCR (`ocr_provider_benchmark.py`), sağlayıcı karşılaştırması ve birleşik A/B/C/D pilot deneyi (`experiments/`).
- **Mobil Arayüz & API:** FastAPI (`src/book_analyzer/api.py`) ve Flutter Android uygulaması (`mobile_app/`).

---

## Hızlı Başlangıç

1. **Kurulum:**
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. **Backend'i Başlatma:**
   ```powershell
   $env:PYTHONPATH = 'src'
   .\.venv\Scripts\python.exe -m uvicorn book_analyzer.api:app --host 127.0.0.1 --port 8000
   ```
3. **Testleri Çalıştırma:**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest
   Set-Location mobile_app; flutter analyze; flutter test
   ```

---

## Dokümantasyon ve Klasör Haritası
- **[Bilimsel Proje Raporu](docs/scientific_report.md)** — Özet/Abstract, mimari, A/B/C/D, EVREN/NVIDIA, 15.5 gerçek sayfa ve 15.6 performans bulgularını içeren final akademik rapor.
- **[Sunum Taslağı](docs/presentation_outline.md)** — 12 slaytlık savunma sunumu, konuşmacı notları ve jüri soru-cevap hazırlığı.
- **[Mimari ve Tasarım Kararları](docs/architecture.md)** — Modül yapısı, sağlayıcı seçimi, belge bazlı embedder koruması ve map-reduce tasarımı.
- **[Kurulum ve Kullanım Kılavuzu](docs/setup_and_usage.md)** — Windows PowerShell kurulumu, CLI komutları, API uçları, `.env` ve Flutter çalıştırma adımları.
- **[Deney Protokolleri ve Sonuçlar](docs/experiments.md)** — OCR, RAG, QA, Özetleme, EVREN/NVIDIA NIM ve A/B/C/D pilot deney tabloları.
- `src/book_analyzer/` — Ana Python paketi.
- `mobile_app/` — Flutter Android uygulaması.
- `experiments/` & `results/` — Tekrarlanabilir deney betikleri ve CSV/JSON/PNG kayıtları.
- `tests/` — Python birim ve entegrasyon testleri (`267` test).
- `data/` — Ham, işlenmiş ve referans veriler (Git dışında tutulur).
