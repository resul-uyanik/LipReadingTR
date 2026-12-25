# LipReading TR — Çevrimdışı Türkçe Dudak Okuma & Hasta İletişim Uygulaması

Mikrofon ve internet kullanmadan, yalnızca gerçek zamanlı dudak hareketlerinden ve 52 yüz ifadesinden (MediaPipe Face Blendshapes) Türkçe dudak okuyan **%100 çevrimdışı Android uygulaması** ve **duruştan bağımsız saf-hareket SE-TCN** eğitim hattı.

## Öne Çıkan Özellikler

### Mobil Uygulama (Android · Kotlin · CameraX · MediaPipe · LiteRT)
- **Eller Serbest Canlı Mod (`Canlı`):** FPS-bağımsız görsel konuşma algılayıcı (`LipActivityDetector`) ve gülümseme filtresiyle dudak hareketini otomatik yakalar (`<1 ms`), İlk-3 olasılık çubuğuyla gösterir, cümle kurar ve **Türkçe seslendirir (TTS)**.
- **Cihaz İçi 3-Tekrar Yeni Kelime Öğretme (`Öğret` · `PersonalCalibrator`):** 64 boyutlu kosinüs gömme vektörleriyle herhangi bir Türkçe kelimeyi 3 tekrarla telefonda anında öğretir. Hasta ve sağlık senaryoları için tek dokunuşlu hazır kelime çipleri (`yardım, ağrı, doktor, ilaç, nefes, üşüdüm`) içerir.
- **Büyük Yazılı Hasta / Erişilebilirlik Modu (`Hasta`):** Tek dokunuşla tahmin yazısını `40sp` yüksek kontrastlı görünüme büyütür, teknik kalabalığı gizler ve sesli okuma + acil SOS komutlarını etkinleştirir.
- **Göz Kırpma ile Sessiz İletişim (`BlinkCommandDetector`):** Dudak oynatamayan hastalar için normal göz kırpmaları eleyerek **2 uzun göz kırpmayla `EVET`**, **3 uzun göz kırpmayla `ACİL YARDIM`** tetikler.
- **Sallama, Düşme & Ani Titreme SOS (`EmergencyMotionDetector`):** İvmeölçerle 3 sert sallama veya düşme-çarpma, kameradan sürekli hızlı yüz/baş titremesi algılandığında **5 saniyelik iptal edilebilir geri sayım** başlatır; iptal edilmezse tam acil alarm devreye girer.
- **Acil Durum Alarmı & Refakatçi Kısayolu (`SilentCommandExecutor`, `EmergencyContactStore`):** `yardım` / `nefes` ile arka kamera **SOS Mors feneri + yüksek sesli acil alarm + yanıp sönen kırmızı ekran + titreşim**; kayıtlı refakatçi numarası için kırmızı bantta tek dokunuşla GSM arama ve uzun basışla hazır acil SMS (`Komut` düğmesine uzun basarak anında alarm testi yapılabilir).
- **Otomatik Ağrı Bölgesi & Şiddeti Kartı:** Dudaktan `ağrı` okunduğunda **Baş · Göğüs · Karın · Sırt · Bacak** ve **Hafif · Orta · Şiddetli** seçimi otomatik açılır, seslendirilir, günlüğe işlenir ve `Şiddetli` seçiminde acil alarm başlatır.
- **Karanlık Oda Dolgu Işığı (`Işık`):** Gece hastane odalarında ekran çevresinde yumuşak beyaz ring-light çerçevesi açar ve ekran parlaklığını otomatik artırır.
- **Saatli Refakatçi Talep Günlüğü & Vardiya Raporu (`CaregiverLog` · `Günlük`):** Tanınan her kelime ve acil olay saat damgasıyla ve önem simgesiyle (`🚨`, `⚠️`, `•`) saklanır; özet vardiya raporu tek dokunuşla paylaşılabilir veya sesli dinlenebilir.
- **Canlı Türkçe Vizemler & 52 Blendshape (`TurkishVisemeEngine`):** Dudak şekillerini anlık olarak Türkçe ses gruplarına (`P/B/M`, `F/V`, `O/Ö/U/Ü`, `A/E`, `I/İ/S`) ayırır.
- **1×–8× Zoom & Hedef Ağız Kalite Telemetrisi:** Çift parmakla yakınlaştırma, zoom kaydırıcı, yüze dokunarak odaklama ve gerçek zamanlı `Ağız XXpx (İYİ / ORTA / YAKLAŞTIR)` ölçümü.
- **Veri Toplama (`Topla`):** Telefondan yeni örnek kaydetme (`Seri x5`, `Son Kaydı Sil`, `CSV Paylaş`).

### Yapay Zekâ Modeli (`train.py`)
- **Duruştan Bağımsız Saf-Hareket Çift-Başlıklı SE-TCN:** Sabit oturuş/kamera açısı koordinatlarını tamamen atarak yalnızca göreceli dudak hareketi, hız ($\Delta x$), ivme ($\Delta^2 x$) ve 15 fonetik geometri dinamiğiyle öğrenir.
- **Otomatik `sessiz` Sınıfı & Sınıf Dengeleme:** Durgun, nefes alan veya hafifçe aralıklı dudakları `sessiz` olarak eler; ters-frekans ağırlıklandırmayla yeni eklenen hasta kelimelerini büyük sınıflarla dengeli eğitir.
- **Çift Başlıklı Mimari:** Tek TFLite dosyasında (`1,23 MB`) hem 10 sınıf olasılık çıkışı hem de cihaz içi 3-örnek öğretme için 64 boyutlu kosinüs gömme vektörü üretir.

## Benchmark Sonuçları (10 Sınıf: 9 Kelime + `sessiz`)

| Model | 5-Katlı CV Doğruluğu | 3-Örnek Few-Shot | Boyut | Hız |
|---|---:|---:|---:|---:|
| Eski 2-Katmanlı Conv1D (5 kelime) | %89,8 (±%2,1) | — | ~260 KB | — |
| Saf-Hareket Cosine SE-TCN (6 sınıf) | %98,54 (±%0,92) | %98,64 (±%0,96) | 1,25 MB | 0,87 ms |
| **Saf-Hareket Cosine SE-TCN (10 sınıf · Aktif)** | **%96,55 (±%1,44)** | **%97,09 (±%1,36)** | **1,23 MB** | **1,05 ms** |

Kelime bazlı F1 sonuçları (406 örnek): `su` **%99,1** · `ilaç` **%97,6** · `sessiz` **%97,6** · `ağrı` **%97,4** · `hayır` **%96,6** · `merhaba` **%96,4** · `evet` **%95,7** · `tamam` **%95,7** · `doktor` **%95,2** · `yardım` **%91,9** (`%100` kesinlik / sıfır yanlış alarm).

![Eğitim ve Duruştan Bağımsız Model Raporu](training_report.png)

## Hızlı Komutlar

```bash
# 1. Android APK derleme ve tüm birim testleri
.\gradlew.bat assembleDebug testDebugUnitTest

# 2. Bilgisayar kamerasıyla aynı 10 sınıflı TFLite modelini canlı test etme
py test_live.py

# 3. Rehberli hasta kelimeleri toplama (mikrofonsuz, %100 görsel)
py collect_data.py --hasta

# 4. Saf-hareket + sessiz sınıflı modeli yeniden eğitip Android'e dağıtma
py train.py --deploy
```
