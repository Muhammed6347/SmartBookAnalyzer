# Akıllı Kitap Analiz

Material 3 kullanılan Android arayüzü. Ana sayfa, Kitaplarım, Kitap Ekle, Soru-Cevap ve Özetleme ekranlarına alt menüden ulaşılır. Tema başlangıçta sistem ayarını izler ve üst çubuktaki düğmeyle değiştirilebilir. Kitap ekleme ve kitap ayrıntıları yerel FastAPI’ye bağlanır.

FastAPI’yi proje kökünden başlatın. Sunucu zaten çalışıyorsa bu adımı atlayın.

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m uvicorn book_analyzer.api:app --host 127.0.0.1 --port 8000
```

İlk komut Python paket yolunu ayarlar. İkinci komut API’yi yerel adreste başlatır. Android emülatöründen bu adrese `10.0.2.2` üzerinden erişilir.

Ayrı PowerShell oturumunda proje kökünden mobil klasöre geçin.

```powershell
Set-Location mobile_app
flutter pub get
flutter devices
flutter run -d emulator-5554
flutter analyze
flutter test
```

- `Set-Location mobile_app` oturumu Flutter proje dizinine taşır.
- `flutter pub get` proje bağımlılıklarını hazırlar.
- `flutter devices` cihaz kimliklerini listeler. Gerekirse `emulator-5554` yerine listelenen Android emülatör kimliğini kullanın.
- `flutter run -d emulator-5554` debug uygulamasını yükler. Ana sayfa `GET http://10.0.2.2:8000/health` gönderir. HTTP 200 ve `{"status":"ok"}` gelirse “Sunucuya bağlanıldı.” görünür. Hata ve zaman aşımı durumları Türkçe gösterilir. Yenile düğmesi isteği tekrarlar. Analiz ve testleri ayrı terminalde çalıştırabilirsiniz.
- `flutter analyze` statik analiz sonucunu, `flutter test` widget ve HTTP servis testlerinin sonucunu gösterir. Testler çalışan FastAPI gerektirmez.

Android ağ güvenliği ayarı debug yapılandırmasında yalnızca `10.0.2.2` için şifresiz HTTP’ye izin verir. Uygulama profile ve release sürümlerinde yerel sağlık isteği göndermez.


FastAPI çalışırken Windows üzerinden servis koduyla gerçek isteği ayrıca doğrulamak için mobil klasörde çalıştırın.

```powershell
flutter test --dart-define=VERIFY_LIVE_API=true test/health_service_test.dart
```

Komut, servis testlerine ek olarak `http://127.0.0.1:8000/health` adresindeki gerçek FastAPI yanıtını doğrular. Android emülatörü ağ rotası yoksa uygulama ana sayfada bağlantı hatasını gösterir.

## Kitap ekleme ve ayrıntılar

1. Alt menüden **Kitap Ekle** ekranını açın ve kitap adını yazın.
2. **Galeri** ile birden çok JPG veya PNG seçin. **Kamera** ile her çekimde bir sayfa ekleyin. Bir kitap en çok 10 sayfa içerebilir.
3. Önizlemelerde oklarla okuma sırasını düzenleyin. Kaldırma düğmesi fotoğrafı seçim listesinden çıkarır.
4. **Varsayılan** (`baseline`) veya **Tek sütun, gri tonlama** (`single_column_gray`) profilini seçin. **Kitabı yükle** düğmesine dokunun. Sayfa başına 8 MiB, multipart istek başına 32 MiB sınırı vardır.
5. API `POST /documents/upload` isteğinde `title`, tekrarlanan `files` ve `ocr_profile` alanlarını alır. Sunucu sayfaları işlerken ilerleme göstergesi görünür. HTTP 201 cevabından alınan kitap adı ve UUID cihazda saklanır.
6. **Kitaplarım** ekranında yeni kayıt görünür. Kayda dokunulduğunda `GET /documents/{document_id}` çağrısı yapılır. Başlık, OCR profili, PSM, sayfa sırası ve perspektif durumu sunucudan okunur. Yerel liste uygulama yeniden açıldığında da görünür.

Mobil uygulamanın yerel API çağrıları Android debug sürümünde kullanılır.

Gerçek FastAPI ile yükleme ve ayrıntı çağrısını Windows üzerinden doğrulamak için, sentetik hiyerarşi demo sayfası hazırken `mobile_app` klasöründe çalıştırın.

```powershell
flutter test --dart-define=VERIFY_LIVE_API=true test/document_service_test.dart
```

Komut otomatik kitap testlerine ek olarak yerel API’ye bir sentetik sayfa yükler ve yeni UUID ile ayrıntıları kontrol eder. Sunucuda yeni bir test dokümanı oluşur.

## Soru-cevap

Alt menüden **Soru-Cevap** ekranını açın. Kitaplarım'a kayıtlı bir kitap seçin ve Türkçe sorunuzu yazın. **Soruyu gönder** düğmesi boş sorularda ve istek sürerken kapalıdır. Yanıtta alıntılarla birlikte belge adı ve sayfa numarası görünür. Kaynak yetersizse “Kaynaklarda bu soruyu yanıtlamak için yeterli bilgi yok.” mesajı gösterilir. Bağlantı ve zaman aşımı hatalarından sonra soru yeniden gönderilebilir.

Uygulama `POST /documents/{document_id}/ask` adresine `{"question":"Arılar ne taşır?"}` biçiminde UTF-8 JSON gönderir. FastAPI'nin yerel Ollama ve `qwen3:4b` modeline erişebilmesi gerekir. Uygulama yanıt için en çok beş dakika bekler. Sunucu kendi zaman aşımını daha erken bildirebilir.

PowerShell'de proje kökünden `ollama list` çalıştırıldığında listede `qwen3:4b` görünmelidir. FastAPI çalışırken ve sentetik demo sayfası hazırken aşağıdaki komutu `mobile_app` klasöründen çalıştırın.

```powershell
flutter test --dart-define=VERIFY_LIVE_API=true test/document_service_test.dart
```

Bu komut bir sentetik sayfa yükler, UUID'siyle ayrıntıları okur ve iki soru sorar. Arılarla ilgili soruda 1. sayfaya atıf, konu dışı nüfus sorusunda kaynak yetersizliği mesajı beklenir.

## Önceden yüklenmiş kitabı yeniden bağlama

Kitaplarım, bu Android kurulumundaki `uploaded_books_v1` kaydını okur. Uygulama kimliği `com.example.smart_book_analyzer` olarak kalır. Yeni bir emülatör veya temiz kurulum, önceki cihazın yerel listesini içermez. FastAPI, dokümanı UUID ile getirir.

**Kitaplarım → Mevcut kitabı bağla** seçeneğini açın ve önceki yüklemenin `document_id` değerini girin. Uygulama `GET /documents/{document_id}` ile başlığı doğrular, UUID’yi yerel listeye ekler ve var olan kayıtları korur. Aynı UUID tekrar bağlanırsa tek kayıt görünür. Kitabın fotoğraflarını tekrar yüklemeye gerek yoktur.

## Mobil kitap özeti

1. Alt menüden **Özetleme** ekranını açın ve **Kitaplarım** listesinden bir kitap seçin.
2. **Kısa** veya **Ayrıntılı** modu seçip **Özet oluştur** düğmesine dokunun. İstek sürerken seçimler ve düğme kapanır.
3. Genel kitap özeti ve bölüm özetleri ayrı görünür. Her alıntı belge adı ve sayfa numarasıyla gösterilir. Sunucu OCR kalite kontrolünde elenen alıntı sayısı bildirirse bu sayı da görünür.

Uygulama `POST /documents/{document_id}/summarize` adresine `{"mode":"short"}` veya `{"mode":"detailed"}` gönderir. Yerel FastAPI, Ollama ve `qwen3:4b` çalışıyor olmalıdır. İstemci en çok beş dakika bekler. Sunucu kendi zaman aşımını daha erken bildirebilir.

PowerShell’de `mobile_app` klasöründen çalıştırın.

```powershell
flutter run -d emulator-5554
flutter analyze
flutter test
flutter test --dart-define=SUMMARY_DOCUMENT_ID=e5991f9b-7c81-47fa-9c93-9c0827c1fa97 test/summary_service_test.dart
```

- `flutter run -d emulator-5554` debug uygulamasını açar. Özetleme ekranında kayıtlı kitaplar ve iki mod görünür.
- `flutter analyze` statik analiz sonucunu gösterir.
- `flutter test` ekran ve HTTP servis testlerini çalıştırır. Varsayılan testler Ollama gerektirmez.
- Son komut önceden yüklenmiş iki sayfalı sentetik demo belgesini okur ve gerçek API’de her iki özet modunu dener. Her iki modda bölüm alıntıları ve 1–2. sayfa kaynakları beklenir. Belge bu kurulumda yoksa o sentetik belgenin UUID’sini kullanın.
