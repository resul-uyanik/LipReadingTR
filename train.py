import os
import sys

import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold

FRAMES = 30
POINTS = 40
FEATURES = POINTS * 2
SEED = 42
AUG_COPIES = 8   
EPOCHS = 60
BATCH = 32
FOLDS = 5

np.random.seed(SEED)
tf.random.set_seed(SEED)
rng = np.random.default_rng(SEED)


def find_csv():
    if len(sys.argv) > 1:
        return sys.argv[1]
    for path in ("lip_data.csv", "data/lip_data.csv"):
        if os.path.exists(path):
            return path
    raise FileNotFoundError("lip_data.csv bulunamadı. Yolu argüman olarak ver.")


def load_data(path):
    labels, rows = [], []
    skipped = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) != 1 + FRAMES * FEATURES:
                skipped += 1
                continue
            labels.append(parts[0])
            rows.append(np.array(parts[1:], dtype=np.float32))
    if skipped:
        print(f"Uyarı: {skipped} satır beklenen uzunlukta olmadığı için atlandı.")
    x = np.stack(rows).reshape(-1, FRAMES, FEATURES)
    return x, np.array(labels)


def augment(x):
    """Her diziye rastgele döndürme, esneme, gürültü ve zaman kaydırma uygular."""
    n = len(x)
    pts = x.reshape(n, FRAMES, POINTS, 2).copy()

    ang = np.deg2rad(rng.uniform(-10, 10, size=(n, 1, 1)))
    cos, sin = np.cos(ang), np.sin(ang)
    px = pts[..., 0].copy()
    py = pts[..., 1].copy()
    pts[..., 0] = px * cos - py * sin
    pts[..., 1] = px * sin + py * cos
    pts[..., 0] *= rng.uniform(0.92, 1.08, size=(n, 1, 1))
    pts[..., 1] *= rng.uniform(0.92, 1.08, size=(n, 1, 1))
    pts += rng.normal(0, 0.01, size=pts.shape)

    out = pts.reshape(n, FRAMES, FEATURES)

    shifted = np.empty_like(out)
    for i in range(n):
        s = int(rng.integers(-3, 4))
        if s == 0:
            shifted[i] = out[i]
        elif s > 0:
            shifted[i] = np.concatenate([np.repeat(out[i][:1], s, axis=0), out[i][:-s]])
        else:
            s = -s
            shifted[i] = np.concatenate([out[i][s:], np.repeat(out[i][-1:], s, axis=0)])
    return shifted.astype(np.float32)


def build_augmented(x, y):
    xs, ys = [x], [y]
    for _ in range(AUG_COPIES):
        xs.append(augment(x))
        ys.append(y)
    return np.concatenate(xs), np.concatenate(ys)


def build_model(num_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(FRAMES, FEATURES)),
        tf.keras.layers.Conv1D(64, 3, padding="same", activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Conv1D(64, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    csv_path = find_csv()
    print("Veri dosyası:", csv_path)

    x, y_text = load_data(csv_path)
    class_names = [str(c) for c in sorted(set(y_text))]
    y = np.array([class_names.index(t) for t in y_text])

    print("Örnek sayısı:", len(x))
    for i, name in enumerate(class_names):
        print(f"  {name}: {(y == i).sum()}")

    print(f"\n{FOLDS} katlı çapraz doğrulama başlıyor...")
    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    accs, y_true_all, y_pred_all = [], [], []

    for fold, (tr, va) in enumerate(skf.split(x, y), start=1):
        tf.keras.backend.clear_session()
        xa, ya = build_augmented(x[tr], y[tr])
        model = build_model(len(class_names))
        model.fit(xa, ya, epochs=EPOCHS, batch_size=BATCH, verbose=0)

        pred = np.argmax(model.predict(x[va], verbose=0), axis=1)
        acc = float((pred == y[va]).mean())
        accs.append(acc)
        y_true_all.extend(y[va])
        y_pred_all.extend(pred)
        print(f"  Kat {fold}: doğruluk {acc:.2%}")

    print(f"\nÇapraz doğrulama doğruluğu: {np.mean(accs):.2%} (+-{np.std(accs):.2%})")
    print("\nKarışıklık matrisi (satır: gerçek, sütun: tahmin)")
    print("Sıra:", class_names)
    print(confusion_matrix(y_true_all, y_pred_all))
    print("\nSon model tüm veriyle eğitiliyor...")
    tf.keras.backend.clear_session()
    xa, ya = build_augmented(x, y)
    final_model = build_model(len(class_names))
    final_model.fit(xa, ya, epochs=EPOCHS, batch_size=BATCH, verbose=0)

    converter = tf.lite.TFLiteConverter.from_keras_model(final_model)
    tflite_model = converter.convert()
    with open("lip_model.tflite", "wb") as f:
        f.write(tflite_model)
    with open("labels.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(class_names))

    print("Kaydedildi: lip_model.tflite, labels.txt")


if __name__ == "__main__":
    main()