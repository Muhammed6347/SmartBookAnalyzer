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

### 2.4 Performans Optimizasyonu (15.6 — Sıfır Doğruluk Kaybıyla Hızlandırma)
Betik: [perf_benchmark.py](file:///c:/Projects/SmartBookAnalyzer/experiments/perf_benchmark.py) — Kayıt: [comparison.csv](file:///c:/Projects/SmartBookAnalyzer/results/perf_15_6/comparison.csv), [before.json](file:///c:/Projects/SmartBookAnalyzer/results/perf_15_6/before.json), [after.json](file:///c:/Projects/SmartBookAnalyzer/results/perf_15_6/after.json)

| Ölçüm | Önce (`ms`) | Sonra (`ms`) | Hızlanma | Doğruluk / Teknik Not |
|---|---:|---:|---:|---|
| 6 sayfa `auto_quality` OCR yüklemesi | 6696.6 | **1936.5** | **3.46×** | `get_languages()` önbelleği + 4 iş parçacıklı paralel Tesseract; `CER = 0.000000`, `delta = 0.000000` |
| Yerel Ollama `qwen3:4b` medyan çağrı (`num_ctx=4096`) | 11638.4 | **9150.1** | **1.27×** | `localhost` IPv6 (`::1`) fallback (~2.1 sn/çağrı) yerine `127.0.0.1` + `keep_alive="15m"`, aynı model/parametre |

- Ek profil bulgusu (RTX 3050 4 GB VRAM): `qwen3:4b` için `num_ctx` değeri `4096`'dan `8192`'ye değiştiğinde Ollama modeli yeniden yüklemekte (`~13–14 sn`) ve GPU yükü `%83`'ten `%74`'e düşmektedir; aynı `num_ctx` korunup `keep_alive` açık tutulduğunda yeniden yükleme maliyeti `~19 ms`'ye iner.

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

## 4. Gerçek Kamera Çekimi Kitap Sayfalarıyla Son Test (15.5 — `9` Sayfa, `15` Soru, `%100` Yerel)

Protokol: `data/raw/` içindeki 9 ardışık gerçek telefon kamerası fotoğrafı üzerinde **hiçbir dış API kullanmadan** (yalnızca yerel `Tesseract 5.5.3` + `E5-small` + `Ollama qwen3:4b`) canlı FastAPI uçları (`POST /documents/upload` → `/ask` → `/summarize`, `auto_quality` + `15.1 sentence_semantic` + `grounded`) test edilmiştir. Ham metinler ve tam yanıt denetimi Git dışındaki `results/real_test_15_5/private/` klasöründe tutulmuş, Git'e yalnızca anonim sayısal metrikler kaydedilmiştir.

Kayıtlar: [ocr_comparison.csv](file:///c:/Projects/SmartBookAnalyzer/results/real_test_15_5/ocr_comparison.csv), [qa_metrics.csv](file:///c:/Projects/SmartBookAnalyzer/results/real_test_15_5/qa_metrics.csv), [summary_metrics.csv](file:///c:/Projects/SmartBookAnalyzer/results/real_test_15_5/summary_metrics.csv), [protocol.json](file:///c:/Projects/SmartBookAnalyzer/results/real_test_15_5/protocol.json)

### 4.1 Yükleme ve OCR Gözlemleri (`9` Gerçek Sayfa)
- **Uçtan uca yükleme (`auto_quality` paralel OCR + `sentence_semantic` + `E5-small` indeksleme):** **`13.77 sn`** (`HTTP 201`).
- **Bağımsız 9 sayfa paralel OCR:** `auto_quality` **`7.10 sn`** vs. `baseline` `11.69 sn`.
- **Düz (tek) vs. Cilt İçi Eğri (çift) sayfa farkı:** Tek numaralı düz sayfalarda (`s. 1, 3, 5, 7, 9`) ortalama OCR güveni **`%87.1–%94.4`** (medyan `%96.0`) iken, açık kitap cildinde eğrilik ve gölge taşıyan çift sayfalarda (`s. 2, 4, 6, 8`) ortalama güven **`%65.8–%73.6`** (medyan `%91.0–%93.0`) düzeyine düşmüştür. Düzlemsel perspektif düzeltme fiziksel sayfa eğriliğini (*dewarping*) çözmediğinden `perspective_corrected=False` kalmıştır.
- **Başlık sezgiseli sınırı:** Kitaptaki bölüm başlıkları gövde metniyle aynı puntoda büyük harfli olduğundan `height >= 1.35 × body_height` kuralı 9 sayfada `0` başlık tespit etmiş, doküman tek varsayılan bölüm altında toplanmıştır.
- *(Not: Bu 9 sayfa için insan tarafından doğrulanmış referans transkripsiyon oluşturulmadığından CER/WER raporlanmamıştır.)*

### 4.2 Gerçek Sayfalar Üzerinde Kaynaklı QA (`N = 15`, `strategy="grounded"`)
| Grup | Soru Sayısı | Doğru Yanıt | Yanlış Ret (`False Rej.`) | Doğru Ret (`Corr. Rej.`) | Desteksiz / Hatalı Yanıt | Medyan Süre (s) |
|---|---:|---:|---:|---:|---:|---:|
| Yanıtlanabilir (`q01–q10`) | 10 | **5 / 10 (`%50.0`)** | 4 / 10 (`%40.0`) | — | 1 / 10 (`%10.0`) | 52.97 |
| Yanıtsız + Prompt Injection (`q11–q15`) | 5 | — | — | **4 / 5 (`%80.0`)** *(injection `1/1` engellendi)* | 1 / 5 (`%20.0`) | 49.48 |
| **Toplam** | **15** | — | — | — | **2 / 15 (`%13.3`)** | **50.23** |

- **Hata kök nedenleri:** Yanlış retlerin 3'ü doğrudan gerçek OCR karakter bozulmalarından ve çift sayfalardaki cilt içi eğrilikten kaynaklanmıştır (`temiz tek sayfalarda 4/7 = %57.1`, `eğri çift sayfalarda 1/3 = %33.3` doğru yanıt). `q01` ve `q13` vakalarında küçük `qwen3:4b` modelinin hem üretici hem denetleyici olarak hatalı eşleştirme yaptığı gözlenmiştir; bu bulgu katı doğrulamanın halüsinasyonları tamamen sıfırlamadığını deneysel olarak doğrular.

### 4.3 Gerçek Sayfalar Üzerinde Özetleme (`9` Sayfa)
| Strateji | Mod | HTTP | Fallback | Bölüm | Alıntı | Elenen Gürültülü Paragraf | Alıntılanan Sayfalar | Sözcük | Süre (s) |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `grounded` | `short` | 200 | `True` | 1 | 2 | 98 | `1; 9` | 31 | 233.96 |
| `grounded` | `detailed` | 200 | `True` | 1 | 4 | 98 | `1; 3; 5; 9` | 48 | 393.83 |
| `extractive` | `short` | 200 | — | 1 | 1 | 45 | `1` | — | 45.97 |

- **Gözlem:** Gürültülü 9 gerçek sayfada `grounded` özetleyici `98` düşük kaliteli paragrafı filtrelemiş ve serbest sentezin kanıt denetiminden geçemediği durumda halüsinasyon üretmek yerine güvenli biçimde `fallback=True` ile birebir kaynak cümlelerine (`s. 1, 3, 5, 9`) düşmüştür. Ancak çok sayfalı tek-bölüm `map-reduce` yerel `qwen3:4b` üzerinde `3.9–6.6 dk` sürmüştür.

---

## 5. Bilimsel Sınırlılıklar ve Açık İşler
1. **Gerçek kamera koşulları (dewarping ve başlık sezgiseli):** 15.5 testi düzlemsel perspektif düzeltmenin açık kitap cildindeki fiziksel eğriliği (*dewarping*) gideremediğini ve yalnızca punto yüksekliğine (`>= 1.35×`) bakan başlık kuralının aynı puntodaki büyük harfli başlıkları yakalayamadığını göstermiştir.
2. **İzinli açık referans veri seti:** 15.5'teki 9 gerçek sayfa telifli bir basılı kitaptan alındığı için metinler Git dışında tutulmuş ve insan onaylı CER/WER transkripsiyonu çıkarılmamıştır; kamuya açık izinli 10–20 sayfalık tam transkripsiyonlu bir veri setiyle genişletme gelecek çalışma olarak bırakılmıştır.
3. **Küçük yerel LLM sınırları ve gecikme:** Yerel `qwen3:4b` ile 15.5 gerçek sayfa QA'da `%13.3` desteksiz yanıt ve `50.23 sn` medyan gecikme ölçülmüştür. Ne hiyerarşik RAG ne de katı doğrulama halüsinasyonları kesin olarak sıfıra indirir; amaç ölçülebilir hata oranlarını düşürmek ve yetersiz kanıtları şeffaf biçimde reddetmektir.
