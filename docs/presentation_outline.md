# Proje Sunumu Taslağı — SmartBookAnalyzer (12 Slayt, ~8–10 Dakika)

Bu taslak, Bilgisayar Mühendisliği Araştırma Projesi I savunma/değerlendirme sunumu için hazırlanmıştır. Tüm sayısal veriler [scientific_report.md](file:///c:/Projects/SmartBookAnalyzer/docs/scientific_report.md) ve `results/` altındaki doğrulanmış CSV dosyalarından alınmıştır.

---

## Slayt 1 — Kapak
- **Başlık:** Türkçe Fiziksel Kitap Sayfaları İçin Hiyerarşik RAG Tabanlı Kaynak Temelli Soru-Cevap ve Özetleme Sistemi (`SmartBookAnalyzer`)
- **Alt Başlık:** Bilgisayar Mühendisliği Araştırma Projesi I — Final Sunumu
- **Görsel:** Flutter mobil uygulama ekranı + mimari özet ikonu.
- **Konuşmacı Notu (25 sn):** Çalışmanın temel amacını tanıtın: telefon kamerasıyla çekilen Türkçe kitap sayfalarını yalnızca yerel araçlarla okuyup kaynak göstererek soru-cevap ve özetleme yapan, her bileşenin etkisini deneysel olarak ölçen bir prototip geliştirdik.

---

## Slayt 2 — Problem Tanımı ve Motivasyon
- **Maddeler:**
  - Fiziksel kitap fotoğraflarında gölge, eğiklik, perspektif ve cilt eğriliği Türkçe OCR hatasını yükseltir.
  - Sabit boyutlu düz parçalama (*flat chunking*) cümleleri ve bölüm–başlık bağlamını koparır.
  - Küçük yerel LLM'lerde halüsinasyon riski vardır; telifli kitapların buluta gönderilmesi gizlilik/telif sorunudur.
- **Hedef:** Varsayılanı **%100 yerel**, izlenebilir kaynaklı ve bileşen etkisi ölçülebilir uçtan uca prototip.
- **Konuşmacı Notu (40 sn):** Yalnızca "çalışan demo" değil, her tasarım kararının deneysel karşılığını ölçen bir araştırma prototipi kurduğumuzu vurgulayın.

---

## Slayt 3 — Sistem Mimarisi (Uçtan Uca Akış)
- **Görsel:** [architecture.md](file:///c:/Projects/SmartBookAnalyzer/docs/architecture.md) içindeki Mermaid akış diyagramı (`OpenCV → Tesseract auto_quality → 15.1 Cümle Hiyerarşisi → ChromaDB (E5-small) → 15.2 QA / 15.3 Map-Reduce Özet → FastAPI → Flutter`).
- **Donanım & Teknoloji:** Windows, Intel i7-12650H, 16 GB RAM, RTX 3050 (4 GB VRAM); Python 3.12, Tesseract 5.5.3 `tur`, Ollama `qwen3:4b`, Flutter 3.44.
- **Not:** Hiyerarşik RAG (*parent-child* doküman ağacı) kullanılmıştır; GraphRAG değildir.
- **Konuşmacı Notu (45 sn):** Varsayılan yerel gizlilik politikasını ve belge başına `embedder` (`384` vs. `4096` boyut) koruması gibi kritik mühendislik kararlarını kısaca aktarın.

---

## Slayt 4 — Görüntü İşleme, `auto_quality` ve 15.1 Cümle Hiyerarşisi
- **Maddeler:**
  - `auto_quality`: kontrast, gölge ve keskinliğe göre gri/ikili ve kontrollü düzlemsel perspektif adayları arasında seçim yapar (dewarping değildir).
  - `15.1` (`build_semantic_hierarchy`): yumuşak tire/devam satırı normalizasyonu + `max_tokens=128` cümle sınırını koruyan pasajlama.
  - **Ölçülen kazanım (`15.1`):** Bağımsız sette tek pasajda tam kanıt `%33.3 → %100`, bağlamda kanıt `%33.3 → %91.7`.
- **Görsel:** Ham vs. ön işlenmiş sayfa ve cümle pasajı şeması.
- **Konuşmacı Notu (45 sn):** Ön işlemenin her sayfada körü körüne ikili eşikleme uygulamadığını, kaliteli sayfalarda gri tonlamayı koruyarak bozulmayı önlediğini vurgulayın.

---

## Slayt 5 — Kaynaklı Soru-Cevap (15.2) ve Map-Reduce Özetleme (15.3)
- **Maddeler:**
  - **15.2 QA (`strict_grounding=True`):** 1. çağrıda birebir cümle alıntısı + aday yanıt; 2. çağrıda bağımsız kanıt denetimi + prompt-injection filtresi.
  - **15.3 Özetleme (`grounded`):** `8192` bayt bütçesini aşan çok sayfalı kitaplarda özgün `Excerpt` kimliklerini koruyan *map-reduce* indirgeme.
  - Kanıt yetersizliğinde standart reddetme veya `fallback=True` ile güvenli birebir kaynak cümlesi dönüşü.
- **Konuşmacı Notu (45 sn):** Sistemin önceliğinin "akıcı ama uydurma cevap" değil, "doğrulanabilir kanıt veya şeffaf ret" olduğunu belirtin.

---

## Slayt 6 — A / B / C / D Faktöriyel Pilot Deneyi (`12` Sentetik Sayfa, `24` Soru)
- **Görsel:** [abcd_comparison.png](file:///c:/Projects/SmartBookAnalyzer/results/abcd_pilot/abcd_comparison.png)
- **Özet Tablo:**
  - **A (`raw+flat`):** CER `0.2588` | Bağlamda Kanıt `0.389` | QA Doğru `0.278`
  - **B (`processed+flat`):** CER `0.0004` | Bağlamda Kanıt `0.500` | QA Doğru `0.278`
  - **C (`raw+hierarchical`):** CER `0.2588` | Bağlamda Kanıt `0.722` | QA Doğru `0.500`
  - **D (`processed+hierarchical`):** CER **`0.0004`** | R@3 **`1.000`** | Bağlamda Kanıt **`0.889`** | QA Doğru **`0.722`** | Doğru Ret **`1.000`**
- **Konuşmacı Notu (60 sn):** En güçlü bilimsel mesaj: ön işleme ve hiyerarşi tek başlarına sınırlı katkı verirken, **birlikte (`D`)** QA doğruluğunu `2.6×` (`0.278 → 0.722`) artırmıştır.

---

## Slayt 7 — İkinci OCR Motoru Karşılaştırması (`Tesseract` vs. `EVREN VLM OCR`)
- **Görsel:** [ocr_comparison.png](file:///c:/Projects/SmartBookAnalyzer/results/ocr_provider_benchmark/ocr_comparison.png)
- **Özet Tablo (`12` sentetik sayfa, `0` hata):**
  - `tesseract_raw_psm3`: Ham CER `0.2588` | Medyan `794 ms`
  - `tesseract_processed_auto_quality`: Ham CER **`0.00037`** | Ortalama **`998 ms`** *(yerel, gizli)*
  - `evren_dots_ocr`: Ham CER `0.00299` | Markdown `#` hariç CER **`0.00000`** | Medyan `2675 ms`
  - `evren_deepseek_ocr_2`: Ham CER `0.00723` | Markdown `#` hariç CER `0.00184` | Medyan `1694 ms`
- **Konuşmacı Notu (45 sn):** `dots-ocr`'ın ön işlemesiz sıfır karakter hatasına ulaştığını, ancak ham CER farkının Markdown `#` başlık biçiminden geldiğini ve gizlilik+hız nedeniyle canlı uygulamada yerel `auto_quality`'nin seçildiğini açıklayın.

---

## Slayt 8 — Embedding, Reranker ve LLM Sağlayıcı Karşılaştırması
- **Maddeler:**
  - **Retrieval (`N=21`):** Yerel `E5-small` (`R@3=0.857`, `MRR=0.833`, `84.9 ms`) vs. EVREN `qwen3-embedding-8b + qwen3-reranker-8b` (**`R@3=0.905`**, **`MRR=0.921`**, `777.8 ms`).
  - **QA (`N=18`):** Yerel `qwen3:4b` sıfır hatayla çalışır (`Q1` yerel: `AnsAcc=0.800`, `Unsup=0.111`; `Q2` EVREN+Rerank: `CorrRej=1.000`, `Unsup=0.000`).
  - **NVIDIA NIM (`inkling-2-small`, `N=8`):** `%50` timeout/502 ve `90–103 sn` medyan gecikme nedeniyle elendi.
- **Konuşmacı Notu (45 sn):** Bulut reranker'ın sıralama kalitesini artırdığını, ancak güvenilirlik ve gizlilik açısından yerel `qwen3:4b` + `E5-small` tabanının kritik olduğunu vurgulayın.

---

## Slayt 9 — Performans Optimizasyonu (`15.6` — Sıfır Doğruluk Kaybı)
- **Maddeler:**
  - **6 Sayfa `auto_quality` OCR:** `6696.6 ms → 1936.5 ms` (**`3.46×` hızlanma**, `CER delta = 0.000000`) — `get_languages()` önbelleği + 4 iş parçacıklı paralel Tesseract.
  - **Yerel Ollama `qwen3:4b`:** `11638.4 ms → 9150.1 ms` (**`1.27×`**, `-2.49 sn/çağrı`) — Windows `localhost` IPv6 fallback (`2103 ms → 25 ms`) düzeltmesi + `keep_alive="15m"`.
  - **ChromaDB Önbelleği & VRAM Profili:** Belge başına `HierarchicalRetriever` önbelleği; RTX 3050 4 GB VRAM'de `num_ctx=4096` (`%83 GPU`) sabit tutulduğunda sıcak yükleme `~19 ms`.
- **Konuşmacı Notu (45 sn):** Tahmin yerine profilleme yaparak sıfır doğruluk kaybıyla nasıl somut hız kazanımı elde ettiğimizi anlatın.

---

## Slayt 10 — Gerçek Kamera Çekimi Saha Testi (`15.5` — `9` Sayfa, `15` Soru, `%100` Yerel)
- **Maddeler:**
  - **Canlı yükleme:** 9 gerçek fotoğraf `13.77 sn` (`auto_quality` + `sentence_semantic`, sıfır hata).
  - **Fiziksel gerçeklik:** Düz tek sayfalarda ortalama OCR güveni `%87.1–%94.4`; cilt eğrili çift sayfalarda `%65.8–%73.6`; gövdeyle aynı puntolu başlıklarda `0` başlık tespiti.
  - **QA (`N=15`, medyan `50.23 sn`):** Yanıtlanabilir `5/10 (%50.0)` doğru *(temiz sayfa `%57.1`, eğri sayfa `%33.3`)*; yanıtsız/injection `4/5 (%80.0)` doğru ret (`1/1` injection engellendi); `2/15 (%13.3)` desteksiz yanıt.
  - **Özetleme:** `98` gürültülü paragraf elendi; güvenli `fallback=True` ile birebir kaynak cümleleri döndü.
- **Konuşmacı Notu (55 sn):** Sentetik `%72.2` ile gerçek `%50.0` arasındaki boşluğu şeffafça paylaşın; akademik dürüstlüğün en güçlü kanıtı bu slayttır.

---

## Slayt 11 — Mobil Uygulama, Test Kapsamı ve Sınırlılıklar
- **Mobil Uygulama (Flutter):** Kitap ekleme (varsayılan `auto_quality`), kütüphane (`GET /documents` eşitleme + silme), soru-cevap ve özetleme (varsayılan `grounded`, tek dokunuşla `extractive`'e geçiş).
- **Doğrulama:** `267` Python testi (`pytest`) + `36` Flutter testi (`flutter analyze` sıfır uyarı).
- **Açık Sınırlılıklar:** Fiziksel sayfa eğriliği (*dewarping*), punto dışı başlık tespiti, aynı küçük `4B` modelin hem üretici hem denetleyici olması ve gerçek sayfada gecikme (`~50 sn`).
- **Konuşmacı Notu (40 sn):** Çalışan mobil arayüzü ve test disiplinini özetleyin; sistemin halüsinasyonu kesin olarak sıfırlamadığını açıkça ifade edin.

---

## Slayt 12 — Sonuç ve Gelecek Çalışmalar
- **Özet Katkılar:**
  1. Tamamen yerel, telif dostu ve uçtan uca çalışan Türkçe kitap analiz prototipi + Flutter uygulaması.
  2. A/B/C/D, ikinci OCR motoru, sağlayıcı, hızlandırma ve gerçek 9 sayfa saha testleriyle ölçülmüş bilimsel kanıtlar.
- **Gelecek Adımlar:** Fiziksel *dewarping*, anlamsal başlık sınıflandırıcısı, izinli açık erişim 10–20 sayfalık tam transkripsiyonlu kıyaslama seti ve akışlı (*streaming*) yanıt.
- **Kapanış:** Teşekkür ve soru-cevap.

---

## Olası Jüri / Danışman Soruları ve Kısa Hazır Yanıtlar
1. **"Hiyerarşik RAG ile GraphRAG arasındaki fark nedir?"**  
   Hiyerarşik RAG dokümanın ağaç yapısını (`bölüm → başlık → paragraf → pasaj`) kullanarak üst-alt bağlam genişletir; GraphRAG ise varlık ve ilişkilerden bir bilgi çizgesi çıkarır. Bizim çalışmamızda küçük yerel donanım ve açıklanabilirlik hedefiyle ağaç tabanlı hiyerarşik RAG kullanılmıştır.
2. **"Neden sentetik A/B/C/D'de `%72.2`, gerçek kitapta `%50.0` doğruluk çıktı?"**  
   Gerçek açık kitap fotoğraflarında çift sayfalardaki cilt eğriliği (*dewarping* eksikliği) OCR güvenini `%94`'ten `%66`'ya düşürmüş, ayrıca aynı puntolu başlıklar `1.35×` kuralıyla yakalanamadığı için bölüm hiyerarşisi devreye girememiştir.
3. **"Katı doğrulama (`strict_grounding`) halüsinasyonu tamamen bitiriyor mu?"**  
   Hayır. Prompt-injection ve yanıtsız sorularda ret oranını yüksek tutsa da (`%80`–`%100`), gerçek testte `2/15` soruda aynı `4B` modelin hem üretici hem denetleyici olması nedeniyle hatalı eşleştirme geçmiştir.
4. **"Tesseract yerine neden canlı uygulamada EVREN `dots-ocr` kullanmadınız?"**  
   Sentetik testte `dots-ocr` ön işlemesiz çok başarılı (`0.0` Markdown hariç CER) olsa da ~`2.7×` daha yavaştır ve kitap fotoğrafını dış sunucuya gönderir; `AGENTS.md` gizlilik ve telif kuralı gereği canlı yükleme hattı yerel `auto_quality` Tesseract'ta tutulmuştur.
