# Mimari ve Tasarım Kararları

Bu belge `SmartBookAnalyzer` sisteminin Python çekirdeği, FastAPI servisi, model sağlayıcıları ve Flutter mobil uygulaması arasındaki mimari kararları özetler.

---

## 1. Uçtan Uca Veri Akışı

```mermaid
flowchart LR
    A["Sayfa Fotoğrafı (JPG/PNG)"] --> B["Ön İşleme & Perspektif (OpenCV)"]
    B --> C["OCR & Düzen Analizi (Tesseract 5.5.3 tur)"]
    C --> D["Hiyerarşi / Cümle Parçalama"]
    D --> E["Vektör İndeksleme (E5-small veya EVREN)"]
    E --> F["Arama (+ İsteğe Bağlı EVREN Reranker)"]
    F --> G["Kaynaklı QA / Özetleme (Ollama veya NVIDIA NIM)"]
    G --> H["FastAPI -> Flutter Mobil Uygulama"]
```

---

## 2. Python Paket Modülleri (`src/book_analyzer/`)

| Modül | Sorumluluk |
|---|---|
| `preprocessing.py` | Gri tonlama, 5×5 Gauss bulanıklaştırma, 11×11 adaptif eşikleme. Ham görseller salt okunurdur. |
| `perspective.py` | Canny kenarları üzerinden dışbükey dörtgen tespiti ve dikdörtgene perspektif düzeltme (fiziksel sayfa eğriliği dewarping değildir). |
| `ocr.py` | Tesseract 5.5.3 (`tur`) ile ham ve işlenmiş sayfalardan metin çıkarma (`--psm 3` / `--psm 6`). |
| `layout.py` | `blocks → paragraphs → lines → words` hiyerarşisi, güven skoru ve yükseklik oranına (`>= 1.35x`) dayalı `heading_candidate` tahmini. |
| `quality_ocr.py` | `auto_quality` stratejisi: görüntü kontrast/gölge/keskinlik ölçümüyle gri/ikili ve kontrollü perspektif adayları arasından en tutarlı OCR çıktısını seçer. |
| `chunking.py` | Sabit sözcük pencereli parçalama (`size=32`, `overlap=6` veya özel) ve E5 token bütçesine göre cümle paketleme (`chunk_sentences`). |
| `text_processing.py` & `sentences.py` | 15.1 izlenebilir NFC/boşluk/yumuşak-tire normalizasyonu (`NormalizedText`) ve Türkçe cümle ayırıcı. |
| `retrieval.py` & `hierarchical_rag.py` | Düz (`LocalRetriever`) ve bölüm–başlık–paragraf–pasaj ağaçlı (`HierarchicalRetriever`) ChromaDB kosinüs indeksi. |
| `semantic_hierarchy.py` & `semantic_retrieval.py` | Özgün satır/paragraf adreslerini koruyan cümle pasajı hiyerarşisi (`SemanticHierarchy`) ve izlenebilir indeks (`SemanticIndex`). |
| `embeddings.py` & `evren.py` & `rerank_retrieval.py` | Varsayılan yerel CPU `intfloat/multilingual-e5-small` (384 boyut) ile isteğe bağlı EVREN `qwen3-embedding-8b` (4096 boyut), `qwen3-reranker-8b` (`RerankedHierarchicalRetriever`) ve deneysel `EvrenOcrClient` (`POST /v1/ocr`: `dots-ocr`, `deepseek-ocr-2`). |
| `llm.py` | Varsayılan yerel Ollama `qwen3:4b` (`OllamaClient`, çoklu model destekli) ve isteğe bağlı NVIDIA NIM (`NvidiaNimClient`, `thinkingmachines/inkling-2-small`). |
| `qa.py` | İki aşamalı kaynaklı soru-cevap: birebir kanıt alıntısı / sentez + bağımsız kanıt denetimi (`strict_grounding=True` ile cümle kayıtları ve prompt-injection koruması). |
| `summarization.py` & `grounded_summary.py` | Alıntı seçimi (`extractive`) ve kaynaklı doğal özetleme (`grounded`); 8192 baytı aşan kitaplarda özgün `Excerpt` kimliklerini koruyan aşamalı indirgeme (*map-reduce*). |
| `metrics.py` | CER, WER, Levenshtein uzaklığı ve Türkçe NFC + şapkalı ünlü (`âîû`) uyumlu ROUGE-1 / ROUGE-2 / ROUGE-L. |
| `api.py` | FastAPI yerel HTTP servisi (`UploadLimit`, belge bazlı kalıcı klasörler ve indeksler). |

---

## 3. Kritik Mimari Kararlar

### 3.1 Varsayılan Yerel Gizlilik ve Seçilebilir Sağlayıcılar
- Varsayılan yapılandırmada hiçbir veri dış servislere gönderilmez: tüm OCR (`Tesseract`), embedding (`E5-small`), vektör arama (`ChromaDB`) ve LLM (`Ollama qwen3:4b`) yerel makinede çalışır. FastAPI yükleme akışı sayfa görsellerinin dışa çıkmaması için OCR'da yalnızca yerel Tesseract kullanır; `EvrenOcrClient` yalnızca kontrollü deneylerde izinli/sentetik veriler için kullanılır.
- Dış sağlayıcılar yalnızca ortam değişkenleriyle (`BOOK_ANALYZER_EMBEDDER=evren`, `BOOK_ANALYZER_RERANKER=evren`, `BOOK_ANALYZER_LLM_PROVIDER=nvidia`) etkinleştirilir. API anahtarları yalnızca `.gitignore` içindeki `.env` dosyasından okunur.

### 3.2 Belge Bazlı Embedder Saklama (384 vs. 4096 Boyut Koruması)
- `E5-small` `384`, `EVREN qwen3-embedding-8b` `4096` boyutlu vektör üretir.
- `api.py` yükleme anında aktif `embedder` adını (`local` veya `evren`) `document.json` içine yazar ve bellek içi `embedders` önbelleğinde her sağlayıcıyı ayrı tutar.
- Sorgulama sırasında `document.embedder or "local"` okunduğu için eski yerel kitaplar ile yeni EVREN kitapları aynı sunucuda boyut çakışması olmadan sorgulanabilir.

### 3.3 `DELETE /documents/{document_id}` ve Windows Dosya Kilidi
- ChromaDB `PersistentClient`, `SharedSystemClient` içinde açık SQLite/HNSW bağlantıları tutar.
- Windows'ta klasör silme (`shutil.rmtree`) öncesi `_release_index()` yalnızca ilgili belgenin Chroma sistemini durdurup önbellekten çıkarır; diğer belgelerin indeksleri açık kalır.

### 3.4 Çok Sayfalı Kitaplarda `grounded` Özetleme (Map-Reduce)
- `summarization.py` tek LLM özet isteğini `8192` UTF-8 bayt ile sınırlar (`+1536` bayt şablon/yanıt payı).
- `grounded_summary.py` büyük kitaplarda kanıtları okuma sırasıyla bu bütçeye sığan paketlere böler, her paketten doğrulanmış özgün `Excerpt`'leri toplar ve son genel özeti yine özgün sayfa/paragraf kanıtlarıyla doğrular.

### 3.5 Mobil Arayüz (`mobile_app/`) ve 15.4 Uygulama Entegrasyonu
- `POST /documents/upload` artık 15.1 (`build_semantic_hierarchy`) ile OCR normalizasyonu ve cümle sınırını koruyan pasajlama (`chunking_strategy="sentence_semantic"`) yaparak indekse yazar; eski `document.json` kayıtları geriye dönük uyumlu kalır.
- Flutter uygulaması yalnızca debug yapılandırmasında yerel HTTP bağlantısına (`http://10.0.2.2:8000`) izin verir.
- Kitap ekleme (varsayılan `auto_quality`), kütüphane (`GET /documents` eşitleme + arama + silme), soru-cevap (varsayılan `grounded=true`, kapatılabilir) ve özetleme (varsayılan `grounded=true`, kapatılabilir) ekranlarını içerir.
