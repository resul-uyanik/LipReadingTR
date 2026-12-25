# LipReading TR — Çevrimdışı Türkçe Dudak Okuma & Hasta İletişim Uygulaması

Mikrofon ve internet kullanmadan, yalnızca gerçek zamanlı dudak hareketlerinden ve 52 yüz ifadesinden (MediaPipe Face Blendshapes) Türkçe dudak okuyan **%100 çevrimdışı Android uygulaması** ve **duruştan bağımsız saf-hareket SE-TCN** eğitim hattı.

## Öne Çıkan Özellikler

### Mobil Uygulama (Android · Kotlin · CameraX · MediaPipe · LiteRT)
- **Eller Serbest Canlı Mod (`Canlı`):** FPS-bağımsız görsel konuşma algılayıcı (`LipActivityDetector`) ve gülümseme filtresiyle dudak hareketini otomatik yakalar (`<1 ms`), İlk-3 olasılık çubuğuyla gösterir, cümle kurar ve **Türkçe seslendirir (TTS)**.
- **Cihaz İçi 3-Tekrar Yeni Kelime Öğretme (`Öğret` · `PersonalCalibrator`):** 64 boyutlu kosinüs gömme vektörleriyle herhangi bir Türkçe kelimeyi 3 tekrarla telefonda anında öğretir. Hasta ve sağlık senaryoları için tek dokunuşlu hazır kelime çipleri (`yardım, ağrı, doktor, ilaç, nefes, üşüdüm`) içerir.
- **Büyük Yazılı Hasta / Erişilebilirlik Modu (`Hasta`):** Tek dokunuşla tahmin yazısını `40sp` yüksek kontrastlı görünüme büyütür, teknik kalabalığı gizler ve sesli okuma + acil SOS komutunu etkinleştirir.
- **Sessiz Acil Komutlar (`SilentCommandExecutor`):** `yardım` kelimesiyle arka kamera flaşında **SOS Mors sinyali** + sesli acil uyarı; `dur` / `kapat` ile anında durdurma.
- **Canlı Türkçe Vizemler & 52 Blendshape (`TurkishVisemeEngine`):** Dudak şekillerini anlık olarak Türkçe ses gruplarına (`P/B/M`, `F/V`, `O/Ö/U/Ü`, `A/E`, `I/İ/S`) ayırır.
- **1×–8× Zoom & Hedef Ağız Kalite Telemetrisi:** Çift parmakla yakınlaştırma, zoom kaydırıcı, yüze dokunarak odaklama ve gerçek zamanlı `Ağız XXpx (İYİ / ORTA / YAKLAŞTIR)` ölçümü.
- **Veri Toplama (`Topla`):** Telefondan yeni örnek kaydetme (`Seri x5`, `Son Kaydı Sil`, `CSV Paylaş`).

### Yapay Zekâ Modeli (`train.py`)
- **Duruştan Bağımsız Saf-Hareket Çift-Başlıklı SE-TCN:** Sabit oturuş/kamera açısı koordinatlarını tamamen atarak yalnızca göreceli dudak hareketi, hız ($\Delta x$), ivme ($\Delta^2 x$) ve 15 fonetik geometri dinamiğiyle öğrenir.
- **Otomatik `sessiz` Sınıfı:** Durgun, nefes alan veya hafifçe aralıklı dudakları konuşma sanmak yerine açıkça `sessiz` olarak eler.
- **Çift Başlıklı Mimari:** Tek TFLite dosyasında (`1,25 MB`) hem 6 sınıf olasılık çıkışı hem de cihaz içi 3-örnek öğretme için 64 boyutlu kosinüs gömme vektörü üretir.

## Benchmark Sonuçları (6 Sınıf: 5 Kelime + `sessiz`)

| Model | 5-Katlı CV Doğruluğu | 3-Örnek Few-Shot | Boyut | Hız |
|---|---:|---:|---:|---:|
| Eski 2-Katmanlı Conv1D | %89,8 (±%2,1) | — | ~260 KB | — |
| **Saf-Hareket Cosine SE-TCN + `sessiz` (Aktif)** | **%98,54 (±%0,92)** | **%98,64 (±%0,96)** | **1,25 MB** | **0,87 ms** |

Kelime bazlı sonuçlar: `sessiz` **%100,0** · `su` **%100,0** · `tamam` **%98,3** · `evet` **%98,2** · `hayır` **%98,2** · `merhaba` **%96,4**.

![Eğitim ve Duruştan Bağımsız Model Raporu](training_report.png)

## Hızlı Komutlar

```bash
# 1. Android APK derleme ve tüm birim testleri
.\gradlew.bat assembleDebug testDebugUnitTest

# 2. Bilgisayar kamerasıyla aynı TFLite modelini canlı test etme
py test_live.py

# 3. Bilgisayardan yeni kelime örnekleri toplama
py collect_data.py

# 4. Saf-hareket + sessiz sınıflı modeli yeniden eğitip Android'e dağıtma
py train.py --deploy
```
