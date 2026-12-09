Proje amacı ve kapsamı

Bu, Bilgisayar Mühendisliği Araştırma Projesi I çalışmasıdır. Amaç; Türkçe fiziksel kitap sayfalarını görüntüden metne dönüştürmek, dokümanın bölüm–başlık–paragraf hiyerarşisini kullanarak kaynak temelli soru-cevap ve özetleme yapmak ve bileşenlerin etkisini deneysel olarak ölçmektir.

Öğrencinin yaklaşık dört hafta, haftada 10 saat çalışma süresi vardır. Çalışan ve ölçülebilir bir Python prototipine öncelik ver. Başlangıçta hazır modeller, küçük veri seti ve CPU uyumlu yöntemler kullan. Donanım: Windows, Intel i7-12650H, 16 GB RAM, RTX 3050 (4 GB VRAM). Bu bilgiler hedef geliştirme ortamını belirtir; gerçek sürümleri ve cihazı komutlarla doğrula.

Birlikte öğrenme ve geliştirme kuralları

Türkçe açıklamalar yap; kodda tutarlı İngilizce modül, fonksiyon ve değişken isimleri kullan.

Her görev başında amacını, değiştireceğin dosyaları ve kabul testini kısaca açıkla. Yalnızca verilen görevin kapsamını uygula; sonraki aşamalara kendiliğinden geçme.

Gereksiz soyutlama, gereksiz bağımlılık ve büyük tek seferlik değişikliklerden kaçın.

Kritik algoritmaların mantığını, girdi/çıktısını, hata durumlarını ve alternatiflerini öğrenciye öğret. Kodun önemli bölümlerini açıklayabil.

Önemli işlevlerde type hint, kısa açıklama (docstring), uygun hata mesajı ve test kullan.

Uygulamadan sonra gerçek çalıştırma ve test sonuçlarını, kullanılan komutları, değiştirilen dosyaları ve öğrenme için 2 kısa kontrol sorusunu bildir. Başarısız veya yürütülemeyen testi başarılı gibi gösterme.

Öğrencinin sonuçları inceleyip yeni görev vermesini bekle. Görevleri topluca üretme; kullanıcının mevcut kodunu gereksiz yere değiştirme.

Proje dışında sistem ayarlarını değiştirme. Bağımlılıkları sanal ortama kur. Kullanıcı izni olmadan verileri dış servislere gönderme, uzaktaki repoya push etme veya dosyaları silme. Özel anahtarları ve kitap metinlerini kaynak kontrolüne ekleme.

Hedef teknoloji yığını

Python 3.11 tercih edilir; kurulu sürüm ile bağımlılık uyumluluğunu doğrula.

Görüntü işleme: OpenCV ve NumPy.

OCR: önce Tesseract Türkçe dil paketi ile referans ölçümü; gerekirse PaddleOCR ile kontrollü karşılaştırma.

RAG: aynı embedding modeli ve LLM ile sabit boyutlu parçalama ve üst-alt parça hiyerarşisi. ChromaDB gibi bir vektör deposunu ihtiyaç doğduğunda ekle. İlk sürümde GraphRAG zorunlu değildir.

Arayüz: önce komut satırı prototipi; zaman kalırsa Streamlit veya FastAPI + Flutter. Kapsam değişiklikleri danışman onayına bağlıdır.

Test: pytest; Git ile küçük, açıklayıcı değişiklikler.

Hedef klasör yapısı

Modülleri ilgili geliştirme aşamasında oluştur; ilk günden işlevsiz dosyalarla tüm mimariyi doldurma.

src/book_analyzer/: Python paketi.

preprocessing.py: görüntü okuma, gri tonlama, gürültü azaltma, eşikleme; sonraki görevde perspektif düzeltme.

ocr.py: OCR motoru ve metin çıkarma.

chunking.py: sabit boyutlu ve hiyerarşik parçalama.

retrieval.py: indeksleme ve bilgi getirme.

qa.py: kaynak temelli soru-cevap ve özetleme.

metrics.py: CER, WER ve araştırma ölçümleri.

data/raw/: orijinal, kullanım izni olan görüntüler; asla üzerine yazma.

data/processed/: çıktı görüntüleri.

data/reference/: insan tarafından doğrulanmış referans metin ve sorular.

experiments/: karşılaştırmalı deney betikleri.

results/: ölçüm tabloları ve deney kayıtları.

tests/: küçük, tekrarlanabilir testler.

docs/: proje kararları, çalışma notları ve araştırma protokolü.

README.md, requirements.txt, .gitignore, AGENTS.md: depo kökünde.

Geliştirme sırası ve kabul ölçütleri

Ortam: proje klasörü, Git, sanal ortam, minimal gereksinimler ve çalıştırma belgesi.

Görüntü işleme: tek görselden gri, bulanıklaştırılmış ve adaptif eşiklenmiş sonuç dosyalarını üret. Geçersiz dosya için anlaşılır hata ver; ham dosyayı değiştirme. Perspektif düzeltmeyi sonraki alt görevde test et. Perspektif düzeltmeyi fiziksel sayfa eğriliği düzeltmesi (dewarping) olarak tanımlama.

OCR: aynı sayfanın ham ve işlenmiş sürümlerinden Türkçe metin çıkar. Referans metinle CER/WER hesapla; bir ön işleme yönteminin her sayfada mutlaka iyileştirme sağladığını varsayma.

RAG: önce düz parçalama, sonra gerçek doküman başlıklarına bağlı üst-alt parça (parent-child) erişimi. Sayfa kaynağını sakla, yanıtlarla kaynak göster, yetersiz kanıtta bunu belirt.

Deneyler: A=ham+düz, B=işlenmiş+düz, C=ham+hiyerarşik, D=işlenmiş+hiyerarşik. Aynı veri, OCR motoru, embedding/üretim modeli, sorular ve karşılaştırılabilir bağlam bütçesi kullan. Ön işleme ve hiyerarşinin etkilerini ayrı ve birlikte ölç.

Demo ve rapor: süre kalırsa arayüz; gerçek sonuçlar, sınırlılıklar ve kurulum adımları.

İlk aşamada yalnızca 1 ve 2'nin temel görüntü işleme kısmına odaklan. Diğer bileşenlere açık yeni görev verilince geç.

Bilimsel doğruluk ve veri güvenliği

Deney sonuçları, referanslar, performans yüzdeleri veya veri seti uydurma. Yapılmamış deneyleri planlanan deney olarak etiketle.

CER/WER için doğrulanmış transkripsiyon, Recall@K için etiketlenmiş ilgili kaynak bölgeleri, ROUGE için insan tarafından hazırlanmış referans özet kullan. Yanıt doğruluğu, kaynakla tutarlılık ve gecikmeyi ayrı değerlendir.

Pilot veri seti için 10–20 izinli sayfa ve 20–30 soru hedeflenebilir; gerçek örnek sayısını raporla.

Test için sentetik görseller veya kullanım izni olan içerik kullan; kişisel bilgiler, telifli kitap dosyaları ve API anahtarları Git deposuna dahil edilmemeli.

Başlangıçta .venv/, __pycache__/, .pytest_cache/, .env, ham/işlenmiş gerçek veri ve yerel model dosyaları için uygun .gitignore kuralları oluştur.

Bir yöntem yalnızca ölçüm destekliyorsa daha başarılı olarak nitelendir. RAG'in halüsinasyonları kesin olarak ortadan kaldırdığını veya hiyerarşik RAG'in GraphRAG ile aynı olduğunu iddia etme.