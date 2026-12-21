# Dudak Okuma (TR)

Ses kullanmadan, yalnızca dudak hareketinden beş kısa Türkçe kelimeyi (`evet`, `hayır`, `merhaba`, `su`, `tamam`) tahmin eden Android uygulaması.

## Nasıl çalışır?

1. CameraX ön kameradan görüntü alır.
2. MediaPipe Face Landmarker 40 dudak noktasını bulur.
3. Noktalar ağız merkezine ve genişliğine göre normalleştirilir.
4. 3 saniyelik geri sayımdan sonra 30 karelik hareket toplanır.
5. LiteRT üzerinde çalışan 1D evrişimli ağ kelimeyi tahmin eder.

## Veri ve eğitim

- 285 örnek: 152 telefon (`data/lip_data.csv`), 133 bilgisayar kamerası (`data/lip_data_laptop.csv`).
- Veri artırma: döndürme, esneme, gürültü, zaman kaydırma.

## Sonuçlar

5 katlı çapraz doğrulama: **%89,8 (±%2,1)**. Rastgele tahmin %20'dir.

| Kelime | Doğru / toplam |
|---|---|
| su | 55 / 57 |
| tamam | 54 / 58 |
| hayır | 52 / 57 |
| evet | 48 / 57 |
| merhaba | 47 / 56 |

## Sınırlılıklar

- Örnekler rastgele bölündüğü için aynı oturumun kayıtları hem eğitimde hem testte yer alır. Gerçek kullanımda doğruluk daha düşük olabilir.
- Son model henüz telefonda test edilmedi.
- Dudak tespiti emülatörde çalışmaz, gerçek telefon gerekir.

## Çalıştırma

Android Studio ile aç, Gradle sync sonrası Android 8.0+ bir telefonda çalıştır ve kamera iznini ver.

## Modeli yeniden eğitme

Bilgisayardan veri toplamak için: `py collect_data.py`

```bash
cat data/lip_data.csv data/lip_data_laptop.csv > data/lip_data_tum.csv
```

Colab'da: `!python train.py lip_data_tum.csv`. Çıkan `lip_model.tflite` ve `labels.txt` dosyalarını `app/src/main/assets/` içine kopyala.