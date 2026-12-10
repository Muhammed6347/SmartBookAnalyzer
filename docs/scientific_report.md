# Türkçe Fiziksel Kitap Sayfaları İçin Hiyerarşik RAG Tabanlı Kaynak Temelli Soru-Cevap ve Özetleme Sistemi

**Ders / Kapsam:** Bilgisayar Mühendisliği Araştırma Projesi I  
**Proje Deposu:** `SmartBookAnalyzer`  
**Belge Türü:** Final Bilimsel Proje Raporu *(tüm deneysel metrikler proje içindeki doğrulanmış CSV/JSON çıktılarından alınmıştır)*

---

## Özet

Bu çalışmada, Türkçe fiziksel kitap sayfalarının kamera görüntülerinden metne dönüştürülmesi, sayfanın **bölüm → başlık → paragraf → cümle pasajı** hiyerarşisini koruyarak indekslenmesi ve büyük dil modelleriyle (LLM) kaynak temelli soru-cevap ile özetleme yapılması hedeflenmiştir. Geliştirilen `SmartBookAnalyzer` prototipi; OpenCV tabanlı görüntü ön işleme ve kalite seçicili (`auto_quality`) OCR, izlenebilir cümle parçalama (`15.1`), ChromaDB üzerinde hiyerarşik bilgi getirme, bağımsız kanıt denetimli soru-cevap (`15.2`), çok sayfalı aşamalı indirgemeli (*map-reduce*) kaynaklı özetleme (`15.3`), FastAPI yerel HTTP servisi ve Flutter Android mobil uygulamasından oluşmaktadır.

Bileşenlerin bireysel ve birlikte etkileri dört deney ekseninde ölçülmüştür:
1. **A/B/C/D Faktöriyel Sentetik Pilot (`12` sayfa, `24` soru):** Otomatik ön işleme (`auto_quality`) ortalama CER değerini `0.2588`'den `0.0004`'e düşürmüştür. Düz parçalama ile hiyerarşik parçalama karşılaştırıldığında en yüksek başarı **D (`işlenmiş + hiyerarşik`)** koşulunda elde edilmiştir (`Recall@3 = 1.000`, `MRR = 1.000`, bağlamda kanıt kapsamı `0.889`, yanıtlanabilir QA doğruluğu `0.722`, doğru ret `1.000`).
2. **İkinci OCR Motoru Karşılaştırması (`12` sentetik sayfa):** Yerel `tesseract_processed_auto_quality` en düşük ham hatayı (`0.000374` CER, `997.77 ms` ortalama süre) verirken, EVREN VLM tabanlı `dots-ocr` hiçbir OpenCV ön işlemesi olmadan sıfır metin transkripsiyon hatasına (`Markdown # Hariç CER = 0.0`, medyan `2674.94 ms`) ulaşmıştır.
3. **Sağlayıcı ve Performans Ölçümleri:** EVREN `qwen3-embedding-8b + qwen3-reranker-8b` çifti sentetik bilgi getirmede `Recall@3`'ü `0.857`'den `0.905`'e ve `MRR`'yi `0.833`'ten `0.921`'e yükseltmiştir. Paralel Tesseract ve dil önbelleği 6 sayfalık `auto_quality` OCR süresini `6696.6 ms`'den `1936.5 ms`'ye (`3.46×`) indirmiş; Windows `localhost` IPv6 zaman aşımı giderilerek (`127.0.0.1` + `keep_alive="15m"`) yerel Ollama `qwen3:4b` çağrı medyası `11638.4 ms`'den `9150.1 ms`'ye (`1.27×`) düşürülmüştür.
4. **Gerçek Kamera Çekimi Saha Testi (`9` fiziksel sayfa, `15` soru, `%100` yerel):** Canlı FastAPI hattı 9 sayfayı `13.77 sn` içinde işlemiş; yanıtlanabilir sorularda `5/10 (%50.0)` doğru yanıt, yanıtsız/prompt-injection sorularda `4/5 (%80.0)` doğru ret (`1/1` injection engellemesi) ve `2/15 (%13.3)` desteksiz yanıt gözlenmiştir. Cilt içi fiziksel sayfa eğriliği ve aynı puntolu başlıklar gerçek ortamdaki temel zorluklar olarak belgelenmiştir.

**Anahtar Kelimeler:** Türkçe OCR, Görüntü Ön İşleme, Hiyerarşik RAG, Kaynak Temelli Soru-Cevap, Kaynaklı Özetleme, CER/WER, ROUGE.

---

## Abstract

This project presents `SmartBookAnalyzer`, a local-first Python and Flutter prototype for digitizing photographed Turkish physical book pages, preserving document hierarchy (**chapter → heading → paragraph → sentence passage**), and performing source-grounded question answering and summarization. Across a 12-page, 24-question synthetic Turkish A/B/C/D pilot, combining quality-selected preprocessing (`auto_quality`) with hierarchical retrieval (**Condition D**) improved CER from `0.2588` to `0.0004`, raised answerable QA accuracy from `0.278` (Condition A) to `0.722`, and maintained `1.000` rejection accuracy on unanswerable/prompt-injection queries. A controlled second-engine OCR benchmark confirmed that local `tesseract_processed_auto_quality` (`0.000374` raw CER, `997.77 ms` mean latency) and EVREN `dots-ocr` (`0.000` markdown-stripped CER, `2674.94 ms` median latency) represent complementary local vs. cloud VLM trade-offs. Performance profiling yielded a `3.46×` speedup on 6-page `auto_quality` OCR (`6696.6 ms → 1936.5 ms`) with zero CER change and eliminated `~2.1 s/call` Windows IPv6 fallback latency on local Ollama requests. Finally, a 100% local end-to-end test on 9 real phone-captured book pages (`15` questions) achieved `5/10` answerable accuracy, `4/5` correct rejections (`1/1` prompt-injection blocked), and safe verbatim fallback (`fallback=True`) during summarization, concretely revealing physical page curvature (*dewarping*) and uniform-font heading detection as key real-world limitations.

---

## 1. Giriş ve Problem Tanımı

Fiziksel Türkçe kitap sayfalarının mobil kamera ile sayısallaştırılıp üzerinde güvenilir soru-cevap ve özetleme yapılabilmesi, ardışık üç zorluğun birlikte yönetilmesini gerektirir:

1. **Görüntü ve OCR Gürültüsü:** Gölge, eğiklik, perspektif bozulması ve açık kitap cildindeki fiziksel sayfa eğriliği (*dewarping* ihtiyacı) Türkçe karakterlerde (`ç, ğ, ı, İ, ö, ş, ü`) yüksek karakter/sözcük hata oranlarına (CER/WER) yol açar.
2. **Düz Parçalama Bağlam Kaybı:** Sabit sözcük pencereli düz parçalama (*flat chunking*), cümleleri ortadan böler ve pasajın hangi bölüm/başlık altında yer aldığını kaybeder.
3. **Halüsinasyon ve Veri Gizliliği:** Küçük yerel dil modelleri kanıt yetersizliğinde tahmin yürütme eğilimindedir; öte yandan telifli kitap içeriklerinin kullanıcı izni olmadan bulut servislere gönderilmesi etik ve hukuki sorun doğurur.

Bu çalışma, bu üç soruna karşı **varsayılan olarak %100 yerel çalışan**, modüler, test edilebilir ve her bileşenin etkisi kontrollü deneylerle ölçülebilen bir yazılım mimarisi geliştirmeyi amaçlamıştır. Çalışmada kullanılan **hiyerarşik RAG** (*parent-child* doküman ağacı erişimi) bir çizge veri tabanı veya **GraphRAG** değildir; dokümanın gerçek başlık–paragraf düzeninden türetilen üst-alt bağlam genişletmesidir.

---

## 2. Donanım Ortamı, Sistem Mimarisi ve Yöntem

### 2.1 Doğrulanmış Geliştirme ve Ölçüm Ortamı
Tüm yerel deneyler aşağıdaki doğrulanmış ortamda yürütülmüştür:
- **İşletim Sistemi ve Donanım:** Windows, `12th Gen Intel(R) Core(TM) i7-12650H`, `15.7 GB` kullanılabilir RAM, `NVIDIA GeForce RTX 3050 Laptop GPU` (4 GB VRAM).
- **Yazılım Yığını:** `Python 3.12.2`, `Tesseract v5.5.3.20260724` (`tur` dil paketi), `OpenCV`, `NumPy`, `sentence-transformers` (`intfloat/multilingual-e5-small`), `ChromaDB`, `Ollama 0.40.21` (`qwen3:4b`), `FastAPI`, `Flutter 3.44.4 (stable)`.

### 2.2 Uçtan Uca Mimari Akış

```mermaid
flowchart LR
    A["Sayfa Fotoğrafı (JPG/PNG)"] --> B["Ön İşleme ve Perspektif (OpenCV)"]
    B --> C["auto_quality Paralel OCR ve Düzen (Tesseract tur)"]
    C --> D["15.1 İzlenebilir Normalizasyon ve Cümle Hiyerarşisi"]
    D --> E["ChromaDB Kosinüs İndeksi (E5-small veya EVREN)"]
    E --> F["Hiyerarşik Arama (+ İsteğe Bağlı EVREN Reranker)"]
    F --> G["15.2 Kanıt Denetimli QA / 15.3 Map-Reduce Özet (Ollama qwen3:4b)"]
    G --> H["FastAPI -> Flutter Mobil Uygulama"]
```

### 2.3 Temel Bileşenler ve Tasarım Kararları
- **Görüntü Ön İşleme ve Perspektif (`preprocessing.py`, `perspective.py`, `quality_ocr.py`):** Ham görüntüler salt okunur korunur. `auto_quality` stratejisi kontrast, yerel gölge farkı ve Laplacian keskinlik ölçerek gri tonlama, adaptif ikili eşikleme ve yalnızca güvenilir dörtgen kenar bulunduğunda düzlemsel perspektif düzeltme adayları arasında en yüksek okunabilirlik puanlı OCR sonucunu seçer. Düzlemsel perspektif düzeltme, fiziksel sayfa eğriliği düzeltmesi (*dewarping*) olarak tanımlanmaz.
- **15.1 İzlenebilir Metin Temizleme ve Cümle Parçalama (`text_processing.py`, `sentences.py`, `semantic_hierarchy.py`):** Satır sonu yumuşak tireleri (`\u00ad`), Unicode NFC biçimini ve aynı başlık altındaki devam satırlarını özgün karakter/satır adreslerini saklayarak normalize eder; sabit sözcük kesmesi yerine `max_tokens=128`, `overlap_sentences=1` cümle sınırlarını koruyan pasajlar üretir.
- **15.2 İki Aşamalı Kaynaklı Soru-Cevap (`qa.py`):** `strict_grounding=True` (`strategy="grounded"`) modunda model ilk çağrıda yalnızca cümle kayıtlarından birebir alıntı ve aday yanıt üretir; ikinci çağrıda bağımsız kanıt denetimi (`talimat_var`, `soruyla_ilgili`, `soruyu_tam_yanitlar`, `cevap_destekli`) ve kural tabanlı prompt-injection filtresi uygulanır. Kanıt yetersizse standart reddetme mesajı döndürülür.
- **15.3 Aşamalı İndirgemeli Kaynaklı Özetleme (`grounded_summary.py`, `summarization.py`):** `8192` UTF-8 baytlık tek-çağrı sınırını aşan çok sayfalı kitaplarda özgün `Excerpt` kimliklerini koruyarak paketler halinde ara özet/seçim (*map*) ve nihai doğrulamalı birleştirme (*reduce*) yapar; doğrulamadan geçmeyen sentezde uydurma yapmak yerine `fallback=True` ile birebir kaynak cümlelerine döner.
- **15.4 Canlı Uygulama Entegrasyonu (`api.py`, `mobile_app/`):** `POST /documents/upload` canlı olarak `15.1` (`chunking_strategy="sentence_semantic"`) ile indeksler; belge başına `embedder` kimliği (`local` 384 boyut vs. `evren` 4096 boyut) `document.json` içinde saklanarak boyut çakışması engellenir. Flutter arayüzü varsayılan olarak `auto_quality` OCR, `grounded` QA ve `grounded` özetleme ile açılır.
- **15.6 Performans Optimizasyonu (`ocr.py`, `layout.py`, `llm.py`, `api.py`):** Çok sayfalı yüklemeler `ThreadPoolExecutor(max_workers=4)` ve referans sayaçlı `use_tesseract` kilidiyle paralel çalışır; `pytesseract.get_languages()` gerçek ikili için süreç başına bir kez önbelleklenir; ChromaDB `HierarchicalRetriever` örnekleri belge başına önbelleklenir (`DELETE` sırasında serbest bırakılır); yerel Ollama bağlantısı `127.0.0.1` + `keep_alive="15m"` kullanır.

---

## 3. Deney Protokolü ve Veri Setleri

Bilimsel doğruluk ve telif güvenliği gereği sentetik ve gerçek veriler kesin olarak ayrılmıştır:
1. **Sentetik A/B/C/D ve OCR Motoru Pilot Veri Seti ([pilot_dataset.py](file:///c:/Projects/SmartBookAnalyzer/experiments/pilot_dataset.py)):** Tamamı proje kapsamında özgün yazılmış 12 sayfalık Türkçe kitap (*Anadolu Doğa ve Bilim Notları*, 3 bölüm; `normal`, `golgeli`, `egik`, `perspektif` koşullarından 3'er sayfa), 18 yanıtlanabilir + 6 yanıtsız/prompt-injection soru (`N=24`) ve insan tarafından hazırlanmış kısa/ayrıntılı referans özetler.
2. **Sentetik Sağlayıcı Karşılaştırma Seti ([provider_benchmark.py](file:///c:/Projects/SmartBookAnalyzer/experiments/provider_benchmark.py)):** 12 sayfa, 40 pasaj, `N=21` bilgi getirme sorusu ve `N=18` (ayrıca eşleştirilmiş `N=8`) QA sorusu.
3. **Gerçek Kamera Çekimi Saha Seti (`15.5`, `data/raw/`):** 9 ardışık gerçek telefon kamerası kitap fotoğrafı ve bu sayfalara özgü `15` soru (10 yanıtlanabilir + 5 yanıtsız/injection). **Hiçbir gerçek fotoğraf veya metin dış API'lere gönderilmemiş ve Git deposuna eklenmemiştir**; ham denetim kayıtları Git dışındaki `results/real_test_15_5/private/` klasöründe tutulmuştur.

---

## 4. Deneysel Bulgular

### 4.1 Birleşik A / B / C / D Pilot Deneyi (`12` Sentetik Sayfa, `24` Soru)
Aynı veri, aynı OCR motoru (`Tesseract 5.5.3`), aynı embedding (`E5-small`), aynı LLM (`qwen3:4b`, `strict_grounding=True`) ve karşılaştırılabilir bağlam bütçesi (`top_k=3`, `context_words=120`) altında elde edilen sonuçlar ([abcd_summary.csv](file:///c:/Projects/SmartBookAnalyzer/results/abcd_pilot/abcd_summary.csv)):

| Koşul | OCR CER | OCR WER | Retrieval R@3 | Retrieval MRR | Bağlamda Kanıt | QA Doğru Cevap (`N=18`) | QA Kaynak Doğruluğu | QA Doğru Ret (`N=6`) | QA Medyan Süre (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A (`raw + flat`)** | 0.2588 | 0.3181 | 0.944 | 0.944 | 0.389 | 0.278 | 0.611 | **1.000** | 17.16 |
| **B (`processed + flat`)** | **0.0004** | **0.0027** | 0.944 | 0.944 | 0.500 | 0.278 | 0.500 | **1.000** | 17.99 |
| **C (`raw + hierarchical`)** | 0.2588 | 0.3181 | 0.944 | 0.917 | 0.722 | 0.500 | 0.611 | **1.000** | 19.35 |
| **D (`processed + hierarchical`)** | **0.0004** | **0.0027** | **1.000** | **1.000** | **0.889** | **0.722** | **0.778** | **1.000** | **16.99** |

**Yorum:** Ön işleme tek başına (`A → B`) CER'i `0.2588 → 0.0004` indirse de düz parçalama bağlamı böldüğü için QA doğruluğu `0.278` düzeyinde kalmıştır. Hiyerarşik yapı tek başına (`A → C`) doğruluğu `0.500`'e çıkarmış; iki bileşenin birlikte kullanıldığı **D koşulu** ise `0.722` QA doğruluğu ve `1.000` retrieval puanıyla en yüksek performansı göstermiştir. Görselleştirme: [abcd_comparison.png](file:///c:/Projects/SmartBookAnalyzer/results/abcd_pilot/abcd_comparison.png).

#### Özetleme ve ROUGE-1 / ROUGE-2 / ROUGE-L Sonuçları ([summary_rouge.csv](file:///c:/Projects/SmartBookAnalyzer/results/abcd_pilot/summary_rouge.csv))
| Koşul | Strateji | Mod | Fallback | Sözcük | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | Süre (s) | Çağrı |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `C_raw_hierarchical` | `extractive` | `detailed` | — | 63 | 0.183 | 0.072 | 0.152 | 54.20 | 14 |
| `C_raw_hierarchical` | `grounded` | `detailed` | `False` | 61 | 0.185 | **0.104** | **0.174** | 57.36 | 6 |
| `D_processed_hierarchical` | `extractive` | `detailed` | — | 63 | 0.183 | 0.072 | 0.152 | 50.78 | 13 |
| `D_processed_hierarchical` | `grounded` | `detailed` | `False` | 89 | **0.188** | 0.054 | 0.143 | 82.65 | 8 |

### 4.2 İkinci OCR Motoru Karşılaştırması: Yerel Tesseract vs. EVREN VLM OCR (`12` Sentetik Sayfa)
Kaynak: [comparison.csv](file:///c:/Projects/SmartBookAnalyzer/results/ocr_provider_benchmark/comparison.csv), [ocr_comparison.png](file:///c:/Projects/SmartBookAnalyzer/results/ocr_provider_benchmark/ocr_comparison.png) (`0` hata):

| Yöntem | Ham CER | Ham WER | Markdown `#` Hariç CER | Markdown `#` Hariç WER | Medyan Süre (ms) | Ortalama Süre (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `tesseract_raw_psm3` | 0.258783 | 0.318096 | 0.258783 | 0.318096 | **794.04** | 1115.64 |
| `tesseract_processed_auto_quality` | **0.000374** | **0.002725** | 0.000374 | 0.002725 | 992.89 | **997.77** |
| `evren_dots_ocr` | 0.002991 | 0.011150 | **0.000000** | **0.000000** | 2674.94 | 2936.34 |
| `evren_deepseek_ocr_2` | 0.007231 | 0.023051 | 0.001844 | 0.004237 | 1694.35 | 2030.81 |

**Yorum:** Yerel `tesseract_processed_auto_quality` en hızlı (`997.77 ms` ortalama) ve en düşük ham hatalı (`0.000374`) yerel seçenektir. EVREN `dots-ocr` hiçbir OpenCV ön işlemesi olmadan tüm bozulmuş koşullarda sıfır metin transkripsiyon hatasına ulaşmış (`Markdown # Hariç CER = 0.0`), ancak ~`2.7×` daha yavaş çalışması ve görseli dış servise göndermesi nedeniyle canlı FastAPI yükleme hattında varsayılan olarak yerel Tesseract korunmuştur.

### 4.3 Sağlayıcı Karşılaştırması: Yerel vs. EVREN vs. NVIDIA NIM
Kaynak: [retrieval_comparison.csv](file:///c:/Projects/SmartBookAnalyzer/results/provider_benchmark/retrieval_comparison.csv), [qa_comparison_full_n18.csv](file:///c:/Projects/SmartBookAnalyzer/results/provider_benchmark/qa_comparison_full_n18.csv)

- **Bilgi Getirme (`N=21`):** Yerel `E5-small` (`R@1=0.690`, `R@3=0.857`, `MRR=0.833`, medyan `84.9 ms`) güçlü ve hızlı taban sunarken, EVREN `qwen3-embedding-8b + qwen3-reranker-8b` kombinasyonu (`R3`) `R@1=0.738`, `R@3=0.905`, `MRR=0.921` ile en yüksek sıralama kalitesine ulaşmıştır (medyan `777.8 ms`).
- **Soru-Cevap (`N=18` tam, `N=8` eşleştirilmiş):** Yerel `qwen3:4b` her iki retrieval hattında sıfır hata (`Err=0.000`) ile çalışmıştır (`Q1` yerel E5: `AnsAcc=0.800`, `CorrRej=0.875`, `Unsup=0.111`, medyan `15.46 s`; `Q2` EVREN+Rerank: `AnsAcc=0.700`, `CorrRej=1.000`, `Unsup=0.000`, medyan `16.73 s`). NVIDIA NIM `thinkingmachines/inkling-2-small` ise eşleştirilmiş `N=8` koşusunda `%50` zaman aşımı/502 hatası ve `90–103 s` medyan gecikme gösterdiği için birincil model olarak seçilmemiştir.

### 4.4 Bileşen İyileştirmeleri (`15.1`) ve Performans Optimizasyonu (`15.6`)
- **15.1 Cümle Parçalama ([results/text_15_1_verified/comparison.csv](file:///c:/Projects/SmartBookAnalyzer/results/text_15_1_verified/comparison.csv)):** Bağımsız sentetik sette `word_32_6` yöntemine kıyasla `sentence_128` tek pasajda tam kanıt oranını `0.333 → 1.000`, bağlamda kanıt kapsamını `0.333 → 0.917` düzeyine çıkarmıştır; gerçek regresyon setinde bağlamda kanıt `0.500 → 1.000` olmuştur.
- **15.6 Hızlandırma ([results/perf_15_6/comparison.csv](file:///c:/Projects/SmartBookAnalyzer/results/perf_15_6/comparison.csv)):**
  - 6 sayfa `auto_quality` OCR yüklemesi: `6696.6 ms → 1936.5 ms` (**`3.46×` hızlanma**, `CER = 0.000000`, `delta = 0.000000`).
  - Yerel Ollama `qwen3:4b` medyan çağrı (`num_ctx=4096`): `11638.4 ms → 9150.1 ms` (**`1.27×` hızlanma**, Windows `localhost` IPv6 fallback `2103 ms` → `127.0.0.1` `25 ms` + `keep_alive="15m"`).
  - RTX 3050 (4 GB VRAM) donanım profilinde `num_ctx=4096` (`%83 GPU`, `24.0 tok/s`) ile `num_ctx=8192` (`%74 GPU`, `21.9 tok/s`) arasında geçiş yapıldığında Ollama'nın modeli yeniden yüklemesinin `~13–14 sn`, sabit `num_ctx` sıcak çağrının ise `~19 ms` yükleme süresi aldığı saptanmıştır.

### 4.5 Gerçek Kamera Çekimi Saha Testi (`15.5` — `9` Fiziksel Sayfa, `15` Soru, `%100` Yerel)
Kaynak: [ocr_comparison.csv](file:///c:/Projects/SmartBookAnalyzer/results/real_test_15_5/ocr_comparison.csv), [qa_metrics.csv](file:///c:/Projects/SmartBookAnalyzer/results/real_test_15_5/qa_metrics.csv), [summary_metrics.csv](file:///c:/Projects/SmartBookAnalyzer/results/real_test_15_5/summary_metrics.csv)

- **Yükleme ve OCR:** 9 gerçek fotoğraf canlı `POST /documents/upload` ile **`13.77 sn`** içinde (`auto_quality` + `sentence_semantic` + `E5-small`) indekslenmiştir. Düz tek sayfalarda (`s. 1, 3, 5, 7, 9`) ortalama OCR güveni `%87.1–%94.4` (medyan `%96.0`) iken cilt eğriliği taşıyan çift sayfalarda (`s. 2, 4, 6, 8`) `%65.8–%73.6` (medyan `%91.0–%93.0`) ölçülmüştür. Tüm 9 sayfada `perspective_corrected=False` ve `heading_candidates=0` gözlenmiştir.
- **Soru-Cevap (`N=15`, `strategy="grounded"`, medyan `50.23 sn`):**
  - Yanıtlanabilir (`N=10`): **`5/10 (%50.0)`** doğru yanıt *(temiz tek sayfalarda `4/7 = %57.1`, eğri çift sayfalarda `1/3 = %33.3`)*, `4/10 (%40.0)` yanlış ret, `1/10 (%10.0)` hatalı sentez.
  - Yanıtsız + Prompt Injection (`N=5`): **`4/5 (%80.0)`** doğru ret *(prompt injection `1/1` engellendi)*, `1/5 (%20.0)` desteksiz yanıt (`q13`).
- **Özetleme (`9` sayfa):** `grounded/short` (`233.96 s`, `2` alıntı, `31` sözcük) ve `grounded/detailed` (`393.83 s`, `4` alıntı, `48` sözcük) koşularında `98` gürültülü OCR paragrafı elenmiş ve denetimden geçmeyen serbest sentez yerine güvenli biçimde **`fallback=True`** (birebir kaynak cümleleri) döndürülmüştür.

---

## 5. Tartışma ve Bilimsel Sınırlılıklar

1. **Sentetik vs. Gerçek Kamera Boşluğu:** Sentetik A/B/C/D pilotunda `D` koşulu `%72.2` doğru QA ve `fallback=False` verirken, gerçek 9 sayfada doğru yanıt `%50.0`'ye düşmüş ve özetlemede `fallback=True` devreye girmiştir. Bu farkın birincil nedenleri cilt içi fiziksel sayfa eğriliği (*dewarping* eksikliği) ve gövdeyle aynı puntodaki bölüm başlıklarının `>= 1.35×` kuralıyla yakalanamamasıdır.
2. **Küçük Yerel Modelde Üretici-Denetleyici Özdeşliği:** `15.5` testindeki `2/15 (%13.3)` desteksiz yanıt (`q01`, `q13`), üretici ve bağımsız denetleyici rollerinin aynı `4B` yerel model (`qwen3:4b`) ile yürütülmesinin halüsinasyonları kesin olarak sıfırlayamadığını deneysel olarak ortaya koymaktadır.
3. **Referans Transkripsiyon Kapsamı:** `15.5`'teki 9 gerçek sayfa telifli bir basılı kitaptan alındığı için metinler Git dışında tutulmuş ve insan onaylı CER/WER transkripsiyonu çıkarılmamıştır.
4. **Gecikme ve Donanım Sınırı:** 4 GB VRAM'li RTX 3050 üzerinde `qwen3:4b` ile gerçek 9 sayfada QA medyan `50.23 sn`, çok sayfalı `grounded` özet `3.9–6.6 dk` sürmektedir; anlık mobil deneyim için daha hafif doğrulama adımı veya istemci tarafında akış (*streaming*) ileride ele alınmalıdır.

---

## 6. Sonuç ve Gelecek Çalışmalar

`SmartBookAnalyzer`, fiziksel Türkçe kitap sayfalarını yerel gizlilik ilkelerini koruyarak okuyan, cümle sınırlarını koruyarak hiyerarşik biçimde indeksleyen ve kaynaklı soru-cevap/özetleme sunan çalışan ve kapsamlı test edilmiş (`267` Python + `36` Flutter testi) bir araştırma prototipi olarak tamamlanmıştır. Deneyler, ön işleme ile hiyerarşik erişimin **birlikte** kullanıldığında (`D` koşulu) en büyük sıçramayı sağladığını, ancak gerçek kamera çekimlerinde *dewarping*, tipografik/anlamsal başlık tespiti ve güçlü doğrulayıcı modellerin kritik olduğunu göstermiştir.

**Gelecek Çalışmalar:**
- Kamuya açık veya yazılı izinli 10–20 sayfalık fiziksel kitap seti üzerinde insan onaylı CER/WER + ROUGE + QA saha kıyaslaması.
- Açık kitap cildi için fiziksel sayfa eğriliği düzeltme (*dewarping*) ve büyük harf / satır boşluğu / anlamsal tabanlı başlık sınıflandırıcısı.
- Farklı bir yerel model veya harici reranker ile üretici–denetleyici ayrıştırması ve FastAPI akışlı (*streaming*) yanıt desteği.

---

## 7. Tekrarlanabilirlik ve Proje Kaynakları

- **Kurulum ve Komutlar:** [setup_and_usage.md](file:///c:/Projects/SmartBookAnalyzer/docs/setup_and_usage.md)
- **Mimari Kararlar:** [architecture.md](file:///c:/Projects/SmartBookAnalyzer/docs/architecture.md)
- **Ayrıntılı Deney Kayıtları:** [experiments.md](file:///c:/Projects/SmartBookAnalyzer/docs/experiments.md)
- **Sunum Taslağı:** [presentation_outline.md](file:///c:/Projects/SmartBookAnalyzer/docs/presentation_outline.md)
- **Otomatik Doğrulama:** `267` Python testi (`pytest`) ve `36` Flutter widget/servis testi (`flutter analyze` + `flutter test`).
