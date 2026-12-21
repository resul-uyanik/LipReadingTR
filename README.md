# Dudak Okuma (TR): Ağız Hareketinden Kısa Kelime Tahmini

Telefonun ön kamerasıyla, **ses olmadan sadece dudak hareketinden** beş kısa Türkçe kelimeyi (`evet`, `hayır`, `merhaba`, `su`, `tamam`) tahmin eden bir Android uygulaması. Görüntü işleme ve makine öğrenmesi ödevi olarak geliştirildi.

## Nasıl çalışır?

1. **CameraX** ön kameradan görüntü alır.
2. **MediaPipe Face Landmarker** yüzdeki dudak noktalarını (dış ve iç dudaktan toplam 40 nokta) bulur.
3. Noktalar ağız merkezine göre kaydırılıp ağız genişliğine göre ölçeklenir (kameraya uzaklık ve konumdan bağımsız hale gelir).
4. Kelime söylenirken **30 karelik** bir dudak hareketi dizisi toplanır.
5. **LiteRT (TensorFlow Lite)** ile çalışan küçük bir 1D evrişimli sinir ağı bu diziyi sınıflandırır ve en olası 3 kelimeyi yüzdeleriyle gösterir.

Uygulama görüntü kaydetmez. Yalnızca dudak noktalarının koordinatları saklanır.

## Uygulamanın iki modu

- **Kaydet:** Bir kelime seçilir, 3 saniye geri sayımdan sonra kelime sessizce söylenir ve 30 karelik örnek `lip_data.csv` dosyasına eklenir (veri toplama).
- **Tahmin Et:** Aynı geri sayım ve 30 kare toplama yapılır, ardından model tahmini gösterir.

Tahmin, modelin eğitildiği koşulla (geri sayım sonrası 30 karelik pencere) aynı şekilde yapılır. Sürekli kayan pencereyle tahmin yapılsaydı ağız kapalıyken de rastgele bir kelime çıkardı.

## Veri seti ve model

| | |
|---|---|
| Veri | Kendi topladığımız 152 örnek (`data/lip_data.csv`) |
| Kelimeler | evet 30, hayır 31, merhaba 29, su 32, tamam 30 |
| Örnek biçimi | 30 kare x 40 nokta x 2 koordinat |
| Model | 2 katmanlı Conv1D, ardından yoğun katman (`train.py`) |
| Veri artırma | Döndürme (±10°), esneme, gürültü, zaman kaydırma (her örnek için 8 kopya) |
| Eğitim | Google Colab |

Hazır Türkçe veri setleri araştırıldı, ancak kelime listesi ve çekim koşulları (dizi ve film kareleri) telefon kamerasına uymadığı için kendi veri setimiz toplandı.

## Sonuçlar

**5 katlı çapraz doğrulama doğruluğu: %82,2 (±%3,5)**, rastgele tahmin %20.

| Kelime | Doğru / toplam | Oran |
|---|---|---|
| su | 31 / 32 | %97 |
| tamam | 27 / 30 | %90 |
| hayır | 25 / 31 | %81 |
| evet | 22 / 30 | %73 |
| merhaba | 20 / 29 | %69 |

En çok karışan çift: `merhaba` ile `evet` (ikisi de ağzın açılmasıyla başlayan hareketler).

### Telefonda gerçek kullanım testi

<!-- TELEFONDA TEST EDİNCE DOLDUR: her kelimeyi 5'er kez dene -->

| Kelime | Doğru / 5 |
|---|---|
| evet | |
| hayır | |
| merhaba | |
| su | |
| tamam | |

## Sınırlılıklar

- Veri tek kişiden ve tek ortamdan toplandı. Çapraz doğrulamada örnekler rastgele bölündüğü için aynı oturumdan örnekler hem eğitimde hem testte yer alır. Bu yüzden başka bir kişi, ışık veya mesafede doğruluk daha düşük olabilir.
- Sadece 5 kelime tanınır ve kelimeler birbirinden belirgin dudak hareketlerine sahip seçilmelidir.
- MediaPipe'ın native kütüphanesi yalnızca ARM işlemcileri desteklediği için uygulama **emülatörde dudak tespiti yapamaz**, gerçek telefon gerekir.

## Kurulum ve çalıştırma

1. Repoyu klonla:
   ```bash
   git clone https://github.com/resul-uyanik/LipReadingTR.git
   ```
2. Android Studio ile aç ve Gradle sync'in bitmesini bekle.
3. Gerçek bir Android telefonu (Android 8.0 / API 26 veya üstü) USB ya da kablosuz hata ayıklama ile bağla ve **Run**'a bas.
4. Kamera iznini ver.

`app/src/main/assets/` altında şu dosyalar bulunur: `face_landmarker.task` (MediaPipe yüz modeli), `lip_model.tflite` (eğittiğimiz model) ve `labels.txt` (kelime sırası).

### Modeli yeniden eğitmek

1. Uygulamada **Kaydet** ile veri topla. CSV telefonda `Android/data/com.example.lipreadingtr/files/lip_data.csv` yolunda oluşur.
2. `adb pull` ile bilgisayara al ve `data/lip_data.csv` olarak kaydet.
3. Google Colab'a `train.py` ve CSV'yi yükleyip `!python train.py lip_data.csv` çalıştır.
4. Çıkan `lip_model.tflite` ve `labels.txt` dosyalarını `app/src/main/assets/` içine kopyala.

## Proje yapısı

```
app/src/main/java/com/example/lipreadingtr/
  MainActivity.kt          Kamera, arayüz, kayıt ve tahmin akışı
  LipLandmarkerHelper.kt   MediaPipe ile dudak noktası çıkarma
  LipOverlayView.kt        Dudak noktalarını ekrana çizme
  DataRecorder.kt          Veri toplama ve normalleştirme
  LipClassifier.kt         TFLite modeliyle sınıflandırma
app/src/main/assets/       Model dosyaları
data/lip_data.csv          Toplanan veri seti
train.py                   Model eğitimi (Colab)
```

## Kullanılan teknolojiler

Kotlin, Android Studio, CameraX, MediaPipe Face Landmarker, LiteRT (TensorFlow Lite), TensorFlow/Keras, Google Colab.