"""
Bilgisayar kamerasiyla canli LipReadingTR testi.
Android uygulamasindaki AYNI lip_model.tflite + MediaPipe Blendshapes + Turkce Vizem +
FPS-bagimsiz 1.40s pencere + Canli VVAD modunu dogrudan webcam uzerinde calistirir.

Kullanim:
  py test_live.py

Tuslar:
  BOSLUK : 1.40 sn tekli dudak okuma (aninda tahmin)
  L      : Eller serbest Canli Mod (VVAD) ac/kapat
  Q      : Cikis
"""

import math
import os
import sys
import threading
import time
from datetime import datetime

try:
    import winsound
except ImportError:
    winsound = None

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from collect_data import (
    CAPTURE_WINDOW_SEC,
    FRAMES,
    LIP_INDICES,
    classify_viseme,
    draw_lip_contours,
    normalize_v1,
    put_text,
    resample_by_timestamps,
)

FACE_MODEL_PATH = "app/src/main/assets/face_landmarker.task"
TFLITE_PATH = "app/src/main/assets/lip_model.tflite"
LABELS_PATH = "app/src/main/assets/labels.txt"


def ascii_tr(text):
    """OpenCV Hershey font does not render Turkish UTF-8 diacritics; convert cleanly for HUD."""
    table = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    return text.translate(table)


class PcAlarmController:
    """Non-blocking Windows emergency siren + urgent chime matching Android SilentCommandExecutor."""

    def __init__(self):
        self._stop_evt = threading.Event()
        self._thread = None
        self.level = "NONE"   # NONE, URGENT, CRITICAL
        self.banner = ""
        self.banner_until = 0.0

    def trigger_word(self, word):
        w = word.strip().lower()
        now = time.time()
        if w in ("yardım", "yardim", "nefes"):
            self.start_critical(
                "ACIL YARDIM — ALARM AKTIF! (S: Sustur)" if w != "nefes"
                else "ACIL NEFES UYARISI — ALARM AKTIF! (S: Sustur)"
            )
            return "CRITICAL"
        if w in ("ağrı", "agri", "doktor", "ilaç", "ilac"):
            self.stop_siren()
            self.level = "URGENT"
            self.banner = f"HASTA TALEBI: {ascii_tr(w).upper()} BILDIRILDI"
            self.banner_until = now + 6.0
            self._play_urgent_async()
            return "URGENT"
        if w in ("dur", "kapat"):
            self.stop_all()
            return "INFO"
        return "NORMAL"

    def start_critical(self, msg):
        self.level = "CRITICAL"
        self.banner = msg
        self.banner_until = float("inf")
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._siren_loop, daemon=True)
        self._thread.start()

    def _siren_loop(self):
        while not self._stop_evt.is_set():
            if winsound is not None:
                try:
                    winsound.Beep(1250, 260)
                    if self._stop_evt.is_set():
                        break
                    winsound.Beep(920, 260)
                except RuntimeError:
                    pass
            self._stop_evt.wait(0.45)

    def _play_urgent_async(self):
        def _chime():
            if winsound is not None:
                try:
                    winsound.Beep(880, 160)
                    time.sleep(0.08)
                    winsound.Beep(1100, 180)
                except RuntimeError:
                    pass
        threading.Thread(target=_chime, daemon=True).start()

    def stop_siren(self):
        self._stop_evt.set()

    def stop_all(self):
        self._stop_evt.set()
        self.level = "NONE"
        self.banner = ""
        self.banner_until = 0.0

    def is_banner_visible(self, now):
        return self.level != "NONE" and now < self.banner_until


class LiveTFLitePredictor:
    def __init__(self, model_path=TFLITE_PATH, labels_path=LABELS_PATH):
        with open(labels_path, encoding="utf-8") as f:
            self.labels = [ln.strip() for ln in f if ln.strip()]
        self.interp = tf.lite.Interpreter(model_path=model_path)
        self.interp.allocate_tensors()
        self.in_idx = self.interp.get_input_details()[0]["index"]
        outs = self.interp.get_output_details()
        self.probs_idx = next(d["index"] for d in outs if d["shape"][-1] == len(self.labels))

    def predict(self, seq_30x80):
        t0 = time.perf_counter()
        self.interp.set_tensor(self.in_idx, seq_30x80[None, :, :].astype(np.float32))
        self.interp.invoke()
        probs = self.interp.get_tensor(self.probs_idx)[0]
        ms = (time.perf_counter() - t0) * 1000.0
        ranking = sorted(zip(self.labels, probs.tolist()), key=lambda x: -x[1])
        return ranking, ms


def _frame_looks_corrupt(frame):
    """Detect TV-static / locked-camera garbage frames (neighbor pixel diff > 35)."""
    if frame is None or frame.size == 0:
        return True
    g = frame.astype(np.float32)
    dx = float(np.abs(g[:, 1:] - g[:, :-1]).mean())
    return dx > 35.0


def open_camera(cam_idx):
    for api in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        cap = cv2.VideoCapture(cam_idx, api)
        if not cap.isOpened():
            cap.release()
            continue
        ok, frame = False, None
        for _ in range(5):
            ok, frame = cap.read()
        if ok and not _frame_looks_corrupt(frame):
            return cap
        cap.release()
    sys.exit(
        "Kamera goruntusu bozuk veya baska bir uygulama tarafindan kullaniliyor.\n"
        "Android Emulator veya kamerayi kullanan diger uygulamalari kapatip tekrar dene."
    )


def main():
    cam_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for p in (FACE_MODEL_PATH, TFLITE_PATH, LABELS_PATH):
        if not os.path.exists(p):
            sys.exit(f"Dosya bulunamadi: {p}")

    predictor = LiveTFLitePredictor()
    with open(FACE_MODEL_PATH, "rb") as f:
        face_bytes = f.read()

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=face_bytes),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)

    cap = open_camera(cam_idx)

    live_mode = True
    capturing = False
    cap_start = 0.0
    timed_frames = []

    # VVAD state for Live Mode (calibrated on real phone + laptop data)
    prev_vec = None
    prev_open = 0.0
    smooth_energy = 0.0
    baseline = 0.002
    active_streak = 0
    speaking = False
    speech_start = 0.0
    silence_start = 0.0
    cooldown_until = 0.0
    pre_buf = []
    utt_buf = []
    energy_vis = 0.0

    last_ranking = None
    last_ms = 0.0
    last_time = 0.0
    alarm = PcAlarmController()
    caregiver_log = []  # list of (HH:MM, word, pct, level)
    start = time.time()

    def handle_confirmed_word(word, prob):
        lvl = alarm.trigger_word(word)
        ts = datetime.now().strftime("%H:%M")
        caregiver_log.insert(0, (ts, word, int(prob * 100), lvl))
        del caregiver_log[6:]

    print("Hazir! CANLI MOD ACIK — sessizce kelime soyle (yardim/agri/doktor/ilac -> ALARM & GUNLUK).")
    print("Tuslar: BOSLUK: 1.4s tekli | L: Canli ac/kapat | T: Alarm Test | S: Alarm Sustur | Q: Cikis")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        now = time.time()
        res = landmarker.detect_for_video(mp_img, int((now - start) * 1000))

        points_xy = None
        bs_map = {}
        openness = 0.0
        viseme_txt = "Notr"

        if res.face_landmarks:
            lm = res.face_landmarks[0]
            points_xy = [(lm[i].x, lm[i].y) for i in LIP_INDICES]
            h_in = math.hypot(lm[13].x - lm[14].x, lm[13].y - lm[14].y)
            w_in = math.hypot(lm[78].x - lm[308].x, lm[78].y - lm[308].y)
            openness = h_in / max(w_in, 1e-5)
            if res.face_blendshapes:
                bs_map = {c.category_name: c.score for c in res.face_blendshapes[0]}
            viseme_txt = classify_viseme(openness, bs_map)

            col = (0, 230, 118) if (capturing or speaking) else (255, 229, 0)
            draw_lip_contours(frame, points_xy, w, h, col)

        # Single-shot 1.40s capture
        progress = 0.0
        if capturing:
            if points_xy is None:
                capturing = False
                timed_frames = []
            else:
                timed_frames.append((now, normalize_v1(points_xy, w, h)))
                elapsed = now - cap_start
                progress = min(1.0, elapsed / CAPTURE_WINDOW_SEC)
                if elapsed >= CAPTURE_WINDOW_SEC and len(timed_frames) >= 10:
                    seq = resample_by_timestamps(timed_frames, FRAMES)
                    last_ranking, last_ms = predictor.predict(seq)
                    last_time = now
                    capturing = False
                    timed_frames = []
                    top_lbl, top_p = last_ranking[0]
                    print(f"[TEKLI] {top_lbl.upper()} (%{top_p*100:.1f} | {last_ms:.2f} ms)")
                    if top_lbl != "sessiz" and top_p >= 0.45:
                        handle_confirmed_word(top_lbl, top_p)

        # Hands-Free Live Mode (VVAD)
        elif live_mode and points_xy is not None:
            vec = normalize_v1(points_xy, w, h)
            smile_avg = 0.5 * (bs_map.get("mouthSmileLeft", 0.0) + bs_map.get("mouthSmileRight", 0.0))
            is_smile = smile_avg > 0.45 and bs_map.get("jawOpen", 0.0) < 0.14 and bs_map.get("mouthPucker", 0.0) < 0.15

            if prev_vec is not None:
                rms = float(np.sqrt(np.mean((vec - prev_vec) ** 2)))
                raw_motion = rms * 1.35 + abs(openness - prev_open) * 0.30
            else:
                raw_motion = 0.0
            prev_vec = vec
            prev_open = openness
            smooth_energy = smooth_energy * 0.45 + raw_motion * 0.55

            start_thr = max(0.009, baseline * 3.2)
            end_thr = max(0.0045, baseline * 1.8)
            energy_vis = min(1.0, max(0.0, (smooth_energy - baseline * 0.8) / (start_thr * 1.8)))

            if not speaking:
                pre_buf.append((now, vec))
                pre_buf = [(t, v) for t, v in pre_buf if now - t <= 0.20]
                if smooth_energy < start_thr:
                    baseline = min(0.008, max(0.0008, baseline * 0.94 + smooth_energy * 0.06))
                if now >= cooldown_until and not is_smile:
                    trigger = (
                        smooth_energy >= start_thr
                        or bs_map.get("jawOpen", 0.0) > 0.14
                        or bs_map.get("mouthPucker", 0.0) > 0.24
                        or bs_map.get("mouthFunnel", 0.0) > 0.22
                        or openness > 0.085
                    )
                    if trigger:
                        active_streak += 1
                        if active_streak >= 2:
                            speaking = True
                            speech_start = now
                            silence_start = 0.0
                            utt_buf = list(pre_buf) + [(now, vec)]
                    else:
                        active_streak = 0
            else:
                utt_buf.append((now, vec))
                # Motion-only quiet detection: never hangs on slightly-parted relaxed lips!
                is_quiet = smooth_energy < end_thr
                if is_quiet:
                    if silence_start == 0.0:
                        silence_start = now
                else:
                    silence_start = 0.0

                elapsed = now - speech_start
                sil_dur = (now - silence_start) if silence_start > 0 else 0.0
                if (sil_dur >= 0.22 and (elapsed < 0.25 or len(utt_buf) < 8)) or (elapsed >= 1.45 and len(utt_buf) < 8):
                    speaking = False
                    utt_buf = []
                elif (sil_dur >= 0.22 and len(utt_buf) >= 8) or elapsed >= 1.45:
                    seq = resample_by_timestamps(utt_buf, FRAMES)
                    ranking, ms = predictor.predict(seq)
                    top_lbl, top_p = ranking[0]
                    second_p = ranking[1][1] if len(ranking) > 1 else 0.0
                    if top_lbl != "sessiz" and top_p >= 0.50 and (top_p - second_p) >= 0.12:
                        last_ranking, last_ms = ranking, ms
                        last_time = now
                        handle_confirmed_word(top_lbl, top_p)
                        print(f"[CANLI] {top_lbl.upper()} (%{top_p*100:.1f} | {ms:.2f} ms | {len(utt_buf)} kare)")
                    else:
                        print(f"[FILTRELENDI] {top_lbl} (%{top_p*100:.1f} | {len(utt_buf)} kare)")
                    speaking = False
                    utt_buf = []
                    pre_buf = []
                    cooldown_until = now + 0.55

        # Flashing red screen border & alert tint during CRITICAL alarm
        if alarm.level == "CRITICAL":
            pulse_on = int(now * 2.5) % 2 == 0
            if pulse_on:
                red_tint = np.zeros_like(frame)
                red_tint[:, :] = (30, 30, 210)
                cv2.addWeighted(red_tint, 0.28, frame, 0.72, 0, frame)
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (40, 40, 255), 10)

        # Draw sleek dark HUD (compact 2-row word header so 10+ classes never clip at 640px)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 86), (10, 14, 23), -1)
        if last_ranking and (now - last_time) < 5.0:
            cv2.rectangle(overlay, (12, 126), (310, 252), (14, 20, 34), -1)
        if caregiver_log:
            log_h = 34 + 22 * len(caregiver_log)
            cv2.rectangle(overlay, (w - 235, 126), (w - 12, 126 + log_h), (14, 20, 34), -1)
        cv2.addWeighted(overlay, 0.74, frame, 0.26, 0, frame)

        if alarm.is_banner_visible(now):
            b_col = (28, 28, 200) if alarm.level == "CRITICAL" else (10, 130, 220)
            cv2.rectangle(frame, (12, 90), (w - 12, 120), b_col, -1)
            put_text(frame, alarm.banner, 20, 111, 0.50, (255, 255, 255))

        mode_str = "CANLI MOD (VVAD)" if live_mode else "TEKLI MOD"
        status_str = "DINLIYOR..." if (capturing or speaking) else ("Yuz bulunamadi" if points_xy is None else "Hazir - kelime soyle")
        spoken_labels = [ascii_tr(l) for l in predictor.labels if l.lower() != "sessiz"]
        put_text(frame, f"LipReadingTR | {mode_str} | {status_str}", 12, 24, 0.54, (0, 229, 255))
        put_text(frame, f"Vizem: {viseme_txt} | Kelimeler ({len(spoken_labels)}): {', '.join(spoken_labels)}", 12, 48, 0.40, (200, 215, 235))

        if capturing:
            cv2.rectangle(frame, (12, 68), (w - 12, 76), (50, 60, 75), -1)
            cv2.rectangle(frame, (12, 68), (12 + int((w - 24) * progress), 76), (0, 230, 118), -1)
        elif live_mode:
            bar_col = (0, 230, 118) if speaking else (0, 229, 255)
            cv2.rectangle(frame, (12, 68), (w - 12, 76), (50, 60, 75), -1)
            cv2.rectangle(frame, (12, 68), (12 + int((w - 24) * energy_vis), 76), bar_col, -1)

        if last_ranking and (now - last_time) < 5.0:
            top_lbl, top_p = last_ranking[0]
            put_text(frame, f"{ascii_tr(top_lbl).upper()}  %{int(top_p*100)}  ({last_ms:.1f}ms)", 22, 156, 0.72, (0, 230, 118))
            y = 184
            for lbl, p in last_ranking[:3]:
                put_text(frame, f"{ascii_tr(lbl):<9} %{int(p*100):>2}", 22, y, 0.48, (235, 240, 245))
                bw = int(155 * p)
                cv2.rectangle(frame, (135, y - 10), (290, y - 2), (45, 55, 70), -1)
                cv2.rectangle(frame, (135, y - 10), (135 + bw, y - 2), (0, 229, 255), -1)
                y += 24

        if caregiver_log:
            put_text(frame, "REFAKATCI GUNLUGU", w - 224, 148, 0.44, (0, 229, 255))
            ly = 172
            for ts, wd, pct, lvl in caregiver_log:
                tag = "[!]" if lvl == "CRITICAL" else "[*]" if lvl == "URGENT" else " - "
                col = (80, 90, 255) if lvl == "CRITICAL" else (60, 190, 255) if lvl == "URGENT" else (215, 225, 235)
                put_text(frame, f"{tag} {ts} {ascii_tr(wd).upper():<7} %{pct}", w - 224, ly, 0.40, col)
                ly += 22

        put_text(frame, "BOSLUK: Tahmin | L: Canli | T: Alarm Test | S: Sustur | Q: Cikis", 12, h - 12, 0.44, (180, 195, 215))
        cv2.imshow("LipReadingTR - Canli Webcam Testi", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            alarm.stop_all()
            print("[ALARM] Susturuldu.")
        elif key == ord("t"):
            if alarm.level == "CRITICAL":
                alarm.stop_all()
                print("[ALARM TEST] Durduruldu.")
            else:
                handle_confirmed_word("yardım", 0.99)
                print("[ALARM TEST] Acil yardim alarmi baslatildi (susturmak icin S).")
        elif key == ord("l"):
            live_mode = not live_mode
            speaking = False
            utt_buf = []
            pre_buf = []
        elif key == 32 and not capturing and points_xy is not None:
            capturing = True
            cap_start = now
            timed_frames = []

    alarm.stop_all()
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    main()
