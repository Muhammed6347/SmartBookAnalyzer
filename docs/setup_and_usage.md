# Kurulum ve Kullanım Kılavuzu

Komutlar **Windows PowerShell** üzerinde proje kökünden (`c:\Projects\SmartBookAnalyzer`) çalıştırılacak şekilde düzenlenmiştir.

---

## 1. Python Sanal Ortamı ve Bağımlılıklar

Python 3.11 (veya 3.12) önerilir:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Harici Yerel Araçlar
1. **Tesseract OCR (Türkçe `tur` paketi ile):**
   ```powershell
   & 'C:\Program Files\Tesseract-OCR\tesseract.exe' --version
   & 'C:\Program Files\Tesseract-OCR\tesseract.exe' --list-langs
   ```
   Listede `tur` bulunmalıdır. (Bu projede `5.5.3` doğrulandı.)
2. **Ollama (`qwen3:4b`):**
   ```powershell
   ollama list
   ```
   `qwen3:4b` yüklü değilse: `ollama pull qwen3:4b`.

---

## 2. Temel CLI Modülleri

Her komut öncesi paket yolunu ayarlayın:

```powershell
$env:PYTHONPATH = 'src'
```

- **Ön işleme (gri, bulanık, ikili PNG):**
  ```powershell
  .\.venv\Scripts\python.exe src/book_analyzer/preprocessing.py data/raw/page_01.jpg data/processed
  ```
- **Perspektif düzeltme:**
  ```powershell
  .\.venv\Scripts\python.exe -m book_analyzer.perspective data/raw/page_01.jpg data/processed
  ```
- **Türkçe OCR:**
  ```powershell
  .\.venv\Scripts\python.exe -m book_analyzer.ocr data/raw/page_01.jpg data/processed/page_01_rectified.png data/processed/ocr
  ```
- **CER / WER ölçümü:**
  ```powershell
  .\.venv\Scripts\python.exe -m book_analyzer.metrics data/reference/page_01.txt data/processed/ocr/page_01_raw.txt data/processed/ocr/page_01_rectified.txt
  ```
- **Sayfa düzeni analizi:**
  ```powershell
  .\.venv\Scripts\python.exe -m book_analyzer.layout data/raw/page_01.jpg data/processed/layout
  ```

---

## 3. FastAPI Sunucusunu Başlatma

### Varsayılan Tam Yerel Mod (`E5-small` + `qwen3:4b`)
```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m uvicorn book_analyzer.api:app --host 127.0.0.1 --port 8000
```
- Sağlık kontrolü: `GET http://127.0.0.1:8000/health` → `{"status":"ok"}`
- Swagger UI: `http://127.0.0.1:8000/docs`

### İsteğe Bağlı Harici Sağlayıcılar (`.env` ile)
Kök dizindeki `.env` (Git dışı) dosyasına anahtarlarınızı tanımlayın:
```env
EVREN_API_KEY=...
NVIDIA_API_KEY=...
```
> Telifli kitap metinlerini dış API'lere göndermeyin; harici sağlayıcıları yalnızca kullanım izni olan veya sentetik metinlerde etkinleştirin.

Örnek (EVREN embedding + reranker ve yerel Ollama LLM):
```powershell
$env:PYTHONPATH = 'src'
$env:BOOK_ANALYZER_EMBEDDER = 'evren'
$env:BOOK_ANALYZER_RERANKER = 'evren'
$env:BOOK_ANALYZER_LLM_PROVIDER = 'ollama'
.\.venv\Scripts\python.exe -m uvicorn book_analyzer.api:app --host 127.0.0.1 --port 8000
```

### API Uç Noktaları
- `GET /health`
- `GET /documents` — Sunucuda kayıtlı kitapları listeler.
- `POST /documents/upload` — `title`, `files` (1–10 JPG/PNG), `ocr_profile` (`baseline` | `single_column_gray` | `auto_quality`).
- `GET /documents/{document_id}`
- `DELETE /documents/{document_id}` — Kitabı ve vektör indeksini siler.
- `POST /documents/{document_id}/ask` — `{"question": "...", "strategy": "grounded" | "extractive"}` (`strategy` isteğe bağlıdır).
- `POST /documents/{document_id}/summarize` — `{"mode": "short" | "detailed", "strategy": "extractive" | "grounded"}`.

---

## 4. Flutter Mobil Uygulaması (`mobile_app/`)

Android emülatörü ile çalıştırmak için:

```powershell
& 'C:\AndroidSDK\emulator\emulator.exe' -avd flutter_emulator
```

Emülatör açıldıktan sonra ayrı bir PowerShell penceresinde:

```powershell
Set-Location mobile_app
flutter analyze
flutter test
flutter run -d emulator-5554
```

Android emülatörü ana bilgisayardaki FastAPI sunucusuna varsayılan olarak `http://10.0.2.2:8000` adresinden bağlanır.

---

## 5. Testler

- **Python:** `.\.venv\Scripts\python.exe -m pytest` (265 test)
- **Flutter:** `Set-Location mobile_app; flutter analyze; flutter test` (36 test + 1 canlı doküman testi isteğe bağlı)
