import math
import os
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = "app/src/main/assets/face_landmarker.task"
OUT_PATH = "data/lip_data_laptop.csv"
CAMERA_INDEX = int(sys.argv[1]) if len(sys.argv) > 1 else 0

FRAMES = 30
COUNTDOWN_SECONDS = 3

WORDS = {
    ord("1"): ("evet", "evet"),
    ord("2"): ("hay\u0131r", "hayir"),
    ord("3"): ("tamam", "tamam"),
    ord("4"): ("su", "su"),
    ord("5"): ("merhaba", "merhaba"),
}

OUTER_LIP = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
             291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
INNER_LIP = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324,
             308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
LIP_INDICES = OUTER_LIP + INNER_LIP

IDLE, COUNTDOWN, RECORDING = 0, 1, 2


def normalize(points_xy, width, height):
    """DataRecorder.normalize ile ayni: merkeze kaydir, agiz genisligine gore olcekle."""
    pts = np.array([(x * width, y * height) for x, y in points_xy], dtype=np.float64)
    center = pts.mean(axis=0)
    scale = max(math.hypot(pts[0][0] - pts[10][0], pts[0][1] - pts[10][1]), 1.0)
    return ((pts - center) / scale).astype(np.float32).reshape(-1)  # 80 sayi


def count_samples(label):
    if not os.path.exists(OUT_PATH):
        return 0
    with open(OUT_PATH, encoding="utf-8") as f:
        return sum(1 for line in f if line.startswith(label + ","))


def save_sample(label, frames):
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    values = ",".join(f"{v:.4f}" for frame in frames for v in frame)
    with open(OUT_PATH, "a", encoding="utf-8", newline="\n") as f:
        f.write(f"{label},{values}\n")


def put_text(img, text, y, color=(255, 255, 255)):
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def main():
    if not os.path.exists(MODEL_PATH):
        sys.exit("Model dosyasi bulunamadi: " + MODEL_PATH + "\n"
                 "Betigi proje kok klasorunden calistirdigindan emin ol.")

    with open(MODEL_PATH, "rb") as f:
        model_bytes = f.read()

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        sys.exit("Kamera acilamadi. Baska bir uygulama kamerayi kullaniyor olabilir.")

    label, shown = WORDS[ord("1")]
    state = IDLE
    countdown_start = 0.0
    frames = []
    message = "Kelime sec (1-5), BOSLUK ile kaydi baslat"
    message_until = 0.0
    start = time.time()

    print("Hazir. Pencereye tikla; tuslar: 1-5 kelime, BOSLUK kayit, q cikis.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Kameradan goruntu alinamadi.")
            break

        # Uygulamadaki on kamera gibi aynali goruntu kullan
        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(mp_image, int((time.time() - start) * 1000))

        points = None
        if result.face_landmarks:
            lm = result.face_landmarks[0]
            points = [(lm[i].x, lm[i].y) for i in LIP_INDICES]
            for x, y in points:
                cv2.circle(frame, (int(x * width), int(y * height)), 2, (0, 255, 0), -1)

        now = time.time()

        if state == COUNTDOWN:
            remaining = COUNTDOWN_SECONDS - int(now - countdown_start)
            if remaining > 0:
                message = f"Hazirlan: {remaining}"
            else:
                state = RECORDING
                frames = []
        elif state == RECORDING:
            if points is None:
                state = IDLE
                frames = []
                message = "Yuz kayboldu, kayit iptal. Tekrar dene."
                message_until = now + 2.5
            else:
                frames.append(normalize(points, width, height))
                message = f"Soyle: {shown}  {len(frames)}/{FRAMES}"
                if len(frames) >= FRAMES:
                    save_sample(label, frames)
                    state = IDLE
                    frames = []
                    total = count_samples(label)
                    message = f"Kaydedildi: {shown} (toplam {total} ornek)"
                    message_until = now + 2.5
                    print(f"Kaydedildi: {shown} (toplam {total})")
        elif now > message_until:
            if points is None:
                message = "Yuz bulunamadi"
            else:
                message = "Hazir. BOSLUK ile kaydi baslat"

        put_text(frame, f"Kelime: {shown}  (ornek: {count_samples(label)})", 28, (0, 255, 255))
        put_text(frame, message, 60)
        cv2.imshow("Dudak verisi toplama (q: cikis)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if state == IDLE and key in WORDS:
            label, shown = WORDS[key]
        if state == IDLE and key == 32:  # BOSLUK
            if points is None:
                message = "Once yuzunu kameraya goster"
                message_until = now + 2.0
            else:
                state = COUNTDOWN
                countdown_start = time.time()

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    main()