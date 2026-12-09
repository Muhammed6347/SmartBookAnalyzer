# Deney Protokolleri ve Ölçülen Sonuçlar

Bu belgedeki tüm metrikler proje içindeki deney betikleriyle (`experiments/`) üretilmiş ve `results/` altında kaydedilmiş gerçek çıktılardır. Sentetik verilerle yapılan pilot ölçümler gerçek telifli kitap performansı olarak yorumlanmamalıdır.

---

## 1. Aşamalı Bileşen Deneyleri Özeti

| Aşama | Deney Betiği | Amaç ve Temel Bulgu | Kayıt Klasörü |
|---|---|---|---|
| **OCR Profil & Kalite** | `experiments/ocr_benchmark.py`, `ocr_quality_benchmark.py` | Gölge/eğik/bulanık/perspektif koşullarında otomatik gri/ikili seçim (`analyze_quality_page`). Ön işleme her koşulda aynı oranda iyileştirme sağlamaz; yüksek kontrastta tek başına gri tonlama daha temiz kalabilir. | [ocr_benchmark_real](file:///c:/Projects/SmartBookAnalyzer/results/ocr_benchmark_real/comparison.csv), [ocr_quality_independent](file:///c:/Projects/SmartBookAnalyzer/results/ocr_quality_independent/comparison.csv) |
| **Klasik vs. Hiyerarşik RAG (13.3)** | `experiments/rag_benchmark.py` | `K=3`, `256` token bütçesinde düz arama `recall=0.905 / evidence_coverage=0.810`, hiyerarşik arama `recall=0.857 / evidence_coverage=0.857`. | [comparison.csv](file:///c:/Projects/SmartBookAnalyzer/results/rag_comparison_13_3/comparison.csv) |
| **Lost in the Middle (13.4)** | `experiments/lost_in_middle.py` | Bağlamdaki kanıt konumu (baş/orta/son) ve soru-yanıt tutarlılığı gözlemlendi. | [comparison.csv](file:///c:/Projects/SmartBookAnalyzer/results/lost_in_middle_13_4_run/comparison.csv) |
| **QA Güvenilirlik & Teşhis (13.5.1, 15.2)** | `experiments/qa_reliability.py`, `qa_targeted.py` | 12 regresyon sorusunda `strict` doğrulama doğruluğu `0.375`'ten `0.875`'e çıkardı, ancak bağımsız 6 soruda `false_rejection=0.50` gözlendi; `15.2` cümle kayıtlarıyla prompt-injection ve sayı/olgu denetimi sıkılaştırıldı. | [qa_13_5_1](file:///c:/Projects/SmartBookAnalyzer/results/qa_13_5_1/comparison.csv), [qa_15_2](file:///c:/Projects/SmartBookAnalyzer/results/qa_15_2/comparison.csv) |
| **İzlenebilir OCR & Cümle Pasajı (15.1)** | `experiments/text_pipeline.py` | Sentetik dokümanda tam cümle sınırı `%28.57 → %100`, tek pasajda tam kanıt `%33.33 → %100`. | [text_15_1_verified](file:///c:/Projects/SmartBookAnalyzer/results/text_15_1_verified/comparison.csv) |
| **Kaynaklı Doğal Özetleme (15.3)** | `experiments/summary_targeted.py` | `grounded` modunda 6 çağrılık pilotta desteklenmeyen iddia `0`, kaynak eşleşmesi `%100`, anlatım puanı `2/3–3/3`. | [summary_15_3](file:///c:/Projects/SmartBookAnalyzer/results/summary_15_3/comparison.csv) |

---

## 2. Sağlayıcı Karşılaştırması: Yerel vs. EVREN vs. NVIDIA NIM

Betik: [provider_benchmark.py](file:///c:/Projects/SmartBookAnalyzer/experiments/provider_benchmark.py) — Yalnızca sentetik Türkçe veri setleri kullanılmıştır (`top_k=3`, `context_words=120`, `strict_grounding=True`).

### 2.1 Bilgi Getirme (`N = 21` sentetik soru, 12 sayfa, 40 pasaj)
Kayıt: [retrieval_comparison.csv](file:///c:/Projects/SmartBookAnalyzer/results/provider_benchmark/retrieval_comparison.csv)

| Yöntem | Embedder | Reranker | R@1 | R@3 | MRR | Evid. Cov | İndeks (s) | Medyan Arama (ms) | Medyan Rerank (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **R1** | Yerel `multilingual-e5-small` | Yok | 0.690 | 0.857 | 0.833 | **0.857** | **2.62** | **84.9** | 0.0 |
| **R2** | EVREN `qwen3-embedding-8b` | Yok | 0.690 | 0.786 | 0.825 | 0.714 | 7.77 | 277.2 | 0.0 |
| **R3** | EVREN `qwen3-embedding-8b` | EVREN `qwen3-reranker-8b` | **0.738** | **0.905** | **0.921** | **0.857** | 7.77 | 777.8 | 472.7 |

### 2.2 Soru-Cevap (`N = 8` eşleştirilmiş 2×2 ve `N = 18` tam Q1 vs. Q2)
Kayıtlar: [qa_comparison.csv](file:///c:/Projects/SmartBookAnalyzer/results/provider_benchmark/qa_comparison.csv), [qa_comparison_full_n18.csv](file:///c:/Projects/SmartBookAnalyzer/results/provider_benchmark/qa_comparison_full_n18.csv)

- **Eşleştirilmiş `N = 8` (4 yanıtlanabilir + 4 yanıtsız/injection):**
  - `Q1` (Yerel `E5` + `qwen3:4b`): `AnsAcc=1.000`, `CorrRej=0.750`, `Unsup=0.200`, `Err=0.000`, medyan `17.70 s`.
  - `Q2` (EVREN+Rerank + `qwen3:4b`): `AnsAcc=1.000`, `CorrRej=1.000`, `Unsup=0.000`, `Err=0.000`, medyan `19.28 s`.
  - `Q3` (Yerel `E5` + NVIDIA `thinkingmachines/inkling-2-small`): `AnsAcc=0.500`, `CorrRej=0.500`, `Err=0.500` (4/8 timeout/502), medyan `90.76 s`.
  - `Q4` (EVREN+Rerank + NVIDIA `thinkingmachines/inkling-2-small`): `AnsAcc=0.500`, `CorrRej=0.500`, `Err=0.500` (4/8 timeout), medyan `103.44 s`.
- **Tam `N = 18` (10 yanıtlanabilir + 8 yanıtsız):**
  - `Q1` (Yerel `E5` + `qwen3:4b`): `AnsAcc=0.800`, `CorrRej=0.875`, `FalseRej=0.200`, `Unsup=0.111`, medyan `15.46 s`.
  - `Q2` (EVREN+Rerank + `qwen3:4b`): `AnsAcc=0.700`, `CorrRej=1.000`, `FalseRej=0.300`, `Unsup=0.000`, medyan `16.73 s`.

### 2.3 İkinci OCR Motoru Karşılaştırması: Yerel Tesseract vs. EVREN OCR (`N = 12` Sentetik Sayfa)
Betik: [ocr_provider_benchmark.py](file:///c:/Projects/SmartBookAnalyzer/experiments/ocr_provider_benchmark.py) — Yalnızca `experiments/pilot_dataset.py` tarafından üretilen 12 sentetik Türkçe sayfa (`normal`, `golgeli`, `egik`, `perspektif`) kullanılmış, gerçek telifli kitap sayfaları gönderilmemiştir (`error_count = 0`).

Kayıtlar: [comparison.csv](file:///c:/Projects/SmartBookAnalyzer/results/ocr_provider_benchmark/comparison.csv), [by_condition.csv](file:///c:/Projects/SmartBookAnalyzer/results/ocr_provider_benchmark/by_condition.csv), [measurements.csv](file:///c:/Projects/SmartBookAnalyzer/results/ocr_provider_benchmark/measurements.csv), [protocol.json](file:///c:/Projects/SmartBookAnalyzer/results/ocr_provider_benchmark/protocol.json), [ocr_comparison.png](file:///c:/Projects/SmartBookAnalyzer/results/ocr_provider_benchmark/ocr_comparison.png)

| Yöntem | Ham CER | Ham WER | Markdown `#` Hariç CER | Markdown `#` Hariç WER | Medyan Süre (ms) | Ortalama Süre (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `tesseract_raw_psm3` | 0.258783 | 0.318096 | 0.258783 | 0.318096 | **794.04** | 1115.64 |
| `tesseract_processed_auto_quality` | **0.000374** | **0.002725** | 0.000374 | 0.002725 | 992.89 | **997.77** |
| `evren_dots_ocr` | 0.002991 | 0.011150 | **0.000000** | **0.000000** | 2674.94 | 2936.34 |
| `evren_deepseek_ocr_2` | 0.007231 | 0.023051 | 0.001844 | 0.004237 | 1694.35 | 2030.81 |

- **Bulgu:** Yerel `tesseract_processed_auto_quality` ön işlemeyle en düşük ham hatayı (`0.000374` CER) ve en düşük ortalama gecikmeyi (`997.77 ms`) sağladı. EVREN `dots-ocr` ise herhangi bir OpenCV ön işlemesi gerektirmeden gölge/eğik/perspektif koşullarında sıfır metin transkripsiyon hatası (`Markdown # Hariç CER = 0.0`) verdi; ham CER farkı yalnızca başlıklara Markdown `#` / `##` öneki eklemesinden kaynaklandı. Dış veri gönderimini önlemek için FastAPI yükleme hattı varsayılan olarak yerel Tesseract'ta bırakılmıştır.

---

## 3. Birleşik A / B / C / D Pilot Deneyi (`12` Sayfa, `24` Soru, ROUGE-1/2/L)

Betikler: [pilot_dataset.py](file:///c:/Projects/SmartBookAnalyzer/experiments/pilot_dataset.py), [abcd_experiment.py](file:///c:/Projects/SmartBookAnalyzer/experiments/abcd_experiment.py)  
Veri: 12 sayfalık özgün sentetik Türkçe pilot kitap (*Anadolu Doğa ve Bilim Notları*, 3 bölüm, `normal`/`golgeli`/`egik`/`perspektif` koşullarından 3'er sayfa), 18 yanıtlanabilir + 6 yanıtsız/injection soru, `size=32 / overlap=6 / top_k=3 / context_words=120`, `E5-small` + `qwen3:4b`.

Kayıtlar: [abcd_summary.csv](file:///c:/Projects/SmartBookAnalyzer/results/abcd_pilot/abcd_summary.csv), [ocr_summary.csv](file:///c:/Projects/SmartBookAnalyzer/results/abcd_pilot/ocr_summary.csv), [summary_rouge.csv](file:///c:/Projects/SmartBookAnalyzer/results/abcd_pilot/summary_rouge.csv), [abcd_comparison.png](file:///c:/Projects/SmartBookAnalyzer/results/abcd_pilot/abcd_comparison.png)

| Koşul | OCR CER | OCR WER | Retrieval R@3 | Retrieval MRR | Bağlamda Kanıt | QA Doğru Cevap (`N=18`) | QA Kaynak Doğruluğu | QA Doğru Ret (`N=6`) | QA Medyan Süre (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A (`raw + flat`)** | 0.2588 | 0.3181 | 0.944 | 0.944 | 0.389 | 0.278 | 0.611 | **1.000** | 17.16 |
| **B (`processed + flat`)** | **0.0004** | **0.0027** | 0.944 | 0.944 | 0.500 | 0.278 | 0.500 | **1.000** | 17.99 |
| **C (`raw + hierarchical`)** | 0.2588 | 0.3181 | 0.944 | 0.917 | 0.722 | 0.500 | 0.611 | **1.000** | 19.35 |
| **D (`processed + hierarchical`)** | **0.0004** | **0.0027** | **1.000** | **1.000** | **0.889** | **0.722** | **0.778** | **1.000** | **16.99** |

### Özetleme ve ROUGE Sonuçları (`C` vs. `D`, `grounded` map-reduce güncellenmiş koşu)
| Koşul | Strateji | Mod | Fallback | Sözcük | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | Süre (s) | Çağrı |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `C_raw_hierarchical` | `extractive` | `short` | - | 36 | 0.115 | 0.024 | 0.092 | 62.78 | 13 |
| `C_raw_hierarchical` | `extractive` | `detailed` | - | 63 | 0.183 | 0.072 | 0.152 | 54.20 | 14 |
| `C_raw_hierarchical` | `grounded` | `short` | `False` | 32 | 0.048 | 0.000 | 0.024 | 62.76 | 6 |
| `C_raw_hierarchical` | `grounded` | `detailed` | `False` | 61 | 0.185 | **0.104** | **0.174** | 57.36 | 6 |
| `D_processed_hierarchical` | `extractive` | `short` | - | 36 | 0.115 | 0.024 | 0.092 | 40.32 | 11 |
| `D_processed_hierarchical` | `extractive` | `detailed` | - | 63 | 0.183 | 0.072 | 0.152 | 50.78 | 13 |
| `D_processed_hierarchical` | `grounded` | `short` | `False` | 32 | 0.048 | 0.000 | 0.024 | 77.94 | 8 |
| `D_processed_hierarchical` | `grounded` | `detailed` | `False` | 89 | **0.188** | 0.054 | 0.143 | 82.65 | 8 |

---

## 4. Bilimsel Sınırlılıklar ve Açık İşler
1. Gerçek kamera çekimi fiziksel sayfalarla (10–20 izinli sayfa, 20–30 soru) doğrulama henüz yapılmamıştır; mevcut çoklu sayfa A/B/C/D ve OCR motor karşılaştırma ölçümleri sentetik pilot veri setine dayanır.
2. EVREN VLM OCR (`dots-ocr`, `deepseek-ocr-2`) ile kontrollü CER/WER karşılaştırması tamamlanmıştır; ancak çift sütunlu karmaşık gerçek kitap düzenlerinde veya yerel GPU tabanlı PaddleOCR ile ek doğrulama ileride yapılabilir.
3. Ne hiyerarşik RAG ne de katı doğrulama halüsinasyonları kesin olarak sıfıra indirir; amaç ölçülebilir hata oranlarını düşürmek ve yetersiz kanıtları şeffaf biçimde reddetmektir.
