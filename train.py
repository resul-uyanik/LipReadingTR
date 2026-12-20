import os
import sys
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

FRAMES = 30
POINTS = 40
FEATURES = POINTS * 2
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)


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


def build_model(num_classes):
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(FRAMES, FEATURES)),
        tf.keras.layers.GaussianNoise(0.02),
        tf.keras.layers.Conv1D(64, 3, padding="same", activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Conv1D(64, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling1D(2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])


def main():
    csv_path = find_csv()
    print("Veri dosyası:", csv_path)

    x, y_text = load_data(csv_path)
    class_names = sorted(set(y_text))
    y = np.array([class_names.index(t) for t in y_text])

    print("Örnek sayısı:", len(x))
    for i, name in enumerate(class_names):
        print(f"  {name}: {(y == i).sum()}")

    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=SEED
    )

    model = build_model(len(class_names))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=25, restore_best_weights=True
        )
    ]
    model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=200,
        batch_size=16,
        callbacks=callbacks,
        verbose=2,
    )

    val_loss, val_acc = model.evaluate(x_val, y_val, verbose=0)
    print(f"\nDoğrulama doğruluğu: {val_acc:.2%}")

    pred = np.argmax(model.predict(x_val, verbose=0), axis=1)
    print("\nKarışıklık matrisi (satır: gerçek, sütun: tahmin)")
    print("Sıra:", class_names)
    print(confusion_matrix(y_val, pred))

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    with open("lip_model.tflite", "wb") as f:
        f.write(tflite_model)
    with open("labels.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(class_names))

    print("\nKaydedildi: lip_model.tflite, labels.txt")


if __name__ == "__main__":
    main()