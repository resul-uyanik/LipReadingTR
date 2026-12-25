import argparse
import collections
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
OUT_V1_PATH = "data/lip_data_laptop.csv"
OUT_V2_PATH = "data/lip_data_v2_laptop.csv"
CROPS_DIR = "data/lip_crops"

FRAMES = 30
CAPTURE_WINDOW_SEC = 1.40
COUNTDOWN_SECONDS = 3
BURST_COUNT = 5
CROP_SIZE = 48

WORDS = {
    ord("1"): ("evet", "evet"),
    ord("2"): ("hay\u0131r", "hayir"),
    ord("3"): ("tamam", "tamam"),
    ord("4"): ("su", "su"),
    ord("5"): ("merhaba", "merhaba"),
    ord("6"): ("yard\u0131m", "yardim"),
    ord("7"): ("a\u011fr\u0131", "agri"),
    ord("8"): ("doktor", "doktor"),
    ord("9"): ("ila\u00e7", "ilac"),
    ord("0"): ("nefes", "nefes"),
    ord("a"): ("\u00fc\u015f\u00fcd\u00fcm", "usudum"),
    ord("b"): ("dur", "dur"),
    ord("c"): ("sessiz", "sessiz"),
}

HASTA_TARGET_WORDS = [
    ("yard\u0131m", "yardim"),
    ("a\u011fr\u0131", "agri"),
    ("doktor", "doktor"),
    ("ila\u00e7", "ilac"),
]
HASTA_TARGET_SAMPLES = 20

OUTER_LIP = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
             291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
INNER_LIP = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324,
             308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
LIP_INDICES = OUTER_LIP + INNER_LIP

MOUTH_BLENDSHAPE_NAMES = [
    "jawOpen", "mouthClose", "mouthFunnel", "mouthPucker",
    "mouthLeft", "mouthRight", "mouthSmileLeft", "mouthSmileRight",
    "mouthFrownLeft", "mouthFrownRight", "mouthPressLeft", "mouthPressRight",
    "mouthLowerDownLeft", "mouthLowerDownRight", "mouthUpperUpLeft", "mouthUpperUpRight",
    "mouthRollLower", "mouthRollUpper",
]

IDLE, COUNTDOWN, RECORDING = 0, 1, 2


def normalize_v1(points_xy, width, height):
    """V1 (80 floats): 2D normalized lip coordinates, identical to DataRecorder.normalize."""
    pts = np.array([(x * width, y * height) for x, y in points_xy], dtype=np.float64)
    center = pts.mean(axis=0)
    scale = max(math.hypot(pts[0][0] - pts[10][0], pts[0][1] - pts[10][1]), 1.0)
    return ((pts - center) / scale).astype(np.float32).reshape(-1)


def normalize_v2(points_xyz, blendshapes, width, height):
    """V2 (138 floats): 3D (x,y,z) normalized lip coordinates + 18 MediaPipe mouth blendshapes."""
    pts = np.array([(x * width, y * height, z * width) for x, y, z in points_xyz], dtype=np.float64)
    center = pts.mean(axis=0)
    scale = max(math.hypot(pts[0][0] - pts[10][0], pts[0][1] - pts[10][1]), 1.0)
    norm3d = ((pts - center) / scale).astype(np.float32).reshape(-1)
    bs = np.array(blendshapes, dtype=np.float32)
    return np.concatenate([norm3d, bs], axis=0)


def extract_lip_crop(gray_img, points_xy, width, height, size=CROP_SIZE):
    """Extracts a roll-aligned 48x48 grayscale lip ROI crop for hybrid visual-geometric fusion."""
    pts = np.array([(x * width, y * height) for x, y in points_xy], dtype=np.float32)
    cx, cy = pts.mean(axis=0)
    dx = pts[10, 0] - pts[0, 0]
    dy = pts[10, 1] - pts[0, 1]
    mouth_w = max(math.hypot(dx, dy), 10.0)
    angle = math.degrees(math.atan2(dy, dx))

    mat = cv2.getRotationMatrix2D((float(cx), float(cy)), angle, 1.0)
    half = mouth_w * 0.90
    mat[0, 2] += (size * 0.5) - cx
    mat[1, 2] += (size * 0.5) - cy
    scale = size / (2.0 * half)
    mat_scaled = cv2.getRotationMatrix2D((float(cx), float(cy)), angle, scale)
    mat_scaled[0, 2] += (size * 0.5) - cx
    mat_scaled[1, 2] += (size * 0.5) - cy
    crop = cv2.warpAffine(gray_img, mat_scaled, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return crop


def resample_by_timestamps(timed_items, target_len=FRAMES):
    """FPS-independent wall-clock linear resampling onto [target_len] uniform time steps."""
    ts = np.array([t for t, _ in timed_items], dtype=np.float64)
    arr = np.stack([v.astype(np.float32) for _, v in timed_items], axis=0)
    if len(arr) == 1 or ts[-1] <= ts[0]:
        return np.repeat(arr[:1], target_len, axis=0)
    target_t = np.linspace(ts[0], ts[-1], target_len)
    out = np.empty((target_len,) + arr.shape[1:], dtype=np.float32)
    for k, tt in enumerate(target_t):
        idx = int(np.searchsorted(ts, tt, side="right")) - 1
        idx = max(0, min(idx, len(ts) - 2))
        dt = ts[idx + 1] - ts[idx]
        alpha = float((tt - ts[idx]) / dt) if dt > 0 else 0.0
        out[k] = arr[idx] * (1.0 - alpha) + arr[idx + 1] * alpha
    return out


def classify_viseme(openness, bs_map):
    if bs_map.get("mouthPucker", 0) > 0.32 or bs_map.get("mouthFunnel", 0) > 0.28:
        return "O/O/U/U (Yuvarlak)"
    if bs_map.get("mouthRollLower", 0) > 0.25 and bs_map.get("jawOpen", 0) < 0.25:
        return "F/V (Dis-Dudak)"
    if bs_map.get("jawOpen", 0) > 0.22 or openness > 0.19:
        return "A/E (Genis)"
    if (bs_map.get("mouthPressLeft", 0) + bs_map.get("mouthPressRight", 0)) * 0.5 > 0.28:
        return "P/B/M (Kapali)"
    if (bs_map.get("mouthSmileLeft", 0) + bs_map.get("mouthSmileRight", 0)) * 0.5 > 0.26 and openness > 0.03:
        return "I/I/S (Yayvan)"
    return "Notr"


def load_all_counts():
    counts = collections.Counter()
    if not os.path.exists(OUT_V1_PATH):
        return counts
    with open(OUT_V1_PATH, encoding="utf-8") as f:
        for line in f:
            comma = line.find(",")
            if comma > 0:
                counts[line[:comma]] += 1
    return counts


def append_csv_row(path, label, seq):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    values = ",".join(f"{v:.4f}" for frame in seq for v in frame)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(f"{label},{values}\n")


def delete_last_sample():
    removed_label = None
    for p in (OUT_V1_PATH, OUT_V2_PATH):
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            lines = [ln for ln in f.readlines() if ln.strip()]
        if not lines:
            continue
        removed = lines.pop()
        if removed_label is None:
            removed_label = removed.split(",", 1)[0]
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(lines)
    return removed_label


def draw_lip_contours(img, points, width, height, color):
    outer = np.array([(int(x * width), int(y * height)) for x, y in points[:20]], dtype=np.int32)
    inner = np.array([(int(x * width), int(y * height)) for x, y in points[20:]], dtype=np.int32)
    cv2.polylines(img, [outer], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
    cv2.polylines(img, [inner], isClosed=True, color=(255, 255, 255), thickness=1, lineType=cv2.LINE_AA)


def put_text(img, text, x, y, scale=0.58, color=(255, 255, 255)):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_dashboard(frame, counts, current_label, state, msg, progress, burst_left, viseme_txt, bs_map, save_crops):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 96), (14, 18, 28), -1)
    cv2.rectangle(overlay, (w - 196, 100), (w - 8, h - 12), (14, 18, 28), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    shown = next((s for _, (l, s) in WORDS.items() if l == current_label), current_label)
    burst_tag = f"  [SERI: {burst_left + 1}]" if burst_left > 0 else ""
    crop_tag = " [CROP+V2]" if save_crops else " [V1+V2]"
    put_text(frame, f"Kelime: {shown.upper()} ({counts[current_label]}){burst_tag}{crop_tag}",
             12, 26, 0.65, (0, 230, 255))
    msg_col = (0, 255, 140) if state == RECORDING else (0, 200, 255) if state == COUNTDOWN else (235, 240, 245)
    put_text(frame, msg, 12, 54, 0.58, msg_col)

    jaw = int(bs_map.get("jawOpen", 0) * 100)
    puck = int(max(bs_map.get("mouthPucker", 0), bs_map.get("mouthFunnel", 0)) * 100)
    put_text(frame, f"Vizem: {viseme_txt}  |  Cene:{jaw}%  Buzme:{puck}%", 12, 80, 0.48, (180, 235, 255))

    if state == RECORDING:
        bar_w = int((w - 220) * min(1.0, progress))
        cv2.rectangle(frame, (12, 87), (w - 208, 93), (60, 70, 85), -1)
        cv2.rectangle(frame, (12, 87), (12 + bar_w, 93), (0, 230, 120), -1)

    put_text(frame, "KELIMELER (1.4s)", w - 186, 120, 0.48, (0, 229, 255))
    y = 142
    for key_code, (lbl, ascii_name) in WORDS.items():
        kchar = chr(key_code)
        cnt = counts[lbl]
        is_sel = (lbl == current_label)
        col = (0, 255, 150) if is_sel else (200, 210, 225) if cnt >= 20 else (140, 155, 175)
        prefix = ">" if is_sel else " "
        put_text(frame, f"{prefix}[{kchar}] {ascii_name:<11} {cnt:>3}", w - 190, y, 0.44, col)
        y += 21

    put_text(frame, "BOSLUK: Kayit (1.4s) | R: Seri x5 | Z: Sonu Sil | Q: Cikis",
             12, h - 12, 0.46, (180, 195, 215))


def _open_clean_camera(cam_idx):
    for api in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        cap = cv2.VideoCapture(cam_idx, api)
        if not cap.isOpened():
            cap.release()
            continue
        ok, frame = False, None
        for _ in range(5):
            ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            g = frame.astype(np.float32)
            dx = float(np.abs(g[:, 1:] - g[:, :-1]).mean())
            if dx <= 35.0:
                return cap
        cap.release()
    sys.exit(
        "Kamera goruntusu bozuk veya baska bir uygulama tarafindan kullaniliyor.\n"
        "Android Emulator veya kamerayi kullanan diger uygulamalari kapatip tekrar dene."
    )


def _next_hasta_word(counts):
    for lbl, shown in HASTA_TARGET_WORDS:
        if counts[lbl] < HASTA_TARGET_SAMPLES:
            return lbl, shown
    return None, None


def main():
    parser = argparse.ArgumentParser(description="LipReadingTR FPS-Bagimsiz Veri Toplayici")
    parser.add_argument("camera_index", nargs="?", type=int, default=0)
    parser.add_argument("--hasta", action="store_true", help="Rehberli Hasta Modu (yardim, agri, doktor, ilac - her biri 20 ornek)")
    parser.add_argument("--save-crops", action="store_true", help="48x48 dudak kirpimlarini data/lip_crops/ altina kaydet")
    args = parser.parse_args()

    if not os.path.exists(MODEL_PATH):
        sys.exit("Model dosyasi bulunamadi: " + MODEL_PATH)

    with open(MODEL_PATH, "rb") as f:
        model_bytes = f.read()

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=model_bytes),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)

    cap = _open_clean_camera(args.camera_index)

    counts = load_all_counts()
    if args.hasta:
        nxt_l, nxt_s = _next_hasta_word(counts)
        if nxt_l is not None:
            label, shown = nxt_l, nxt_s
            message = f"HASTA REHBERI: '{shown.upper()}' ({counts[label]}/{HASTA_TARGET_SAMPLES}) -> R ile 5'li seri kaydet!"
        else:
            label, shown = WORDS[ord("6")]
            message = "Tum hasta kelimeleri hazir (20+)! 'py train.py' ile egit."
    else:
        label, shown = WORDS[ord("1")]
        message = "Kelime sec (1-9,0,a,b,c) -> BOSLUK (tek) veya R (seri x5)"
    state = IDLE
    countdown_start = 0.0
    countdown_len = COUNTDOWN_SECONDS
    record_start = 0.0
    timed_v1, timed_v2, timed_crops = [], [], []
    burst_left = 0
    next_burst_at = 0.0
    message_until = 0.0
    start = time.time()

    print("Hazir. FPS-bagimsiz 1.40s kayit aktif." + (" [HASTA REHBER MODU]" if args.hasta else ""))

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(mp_image, int((time.time() - start) * 1000))

        points_xy, points_xyz = None, None
        bs_map = {}
        openness = 0.0
        viseme_txt = "Notr"
        if result.face_landmarks:
            lm = result.face_landmarks[0]
            points_xy = [(lm[i].x, lm[i].y) for i in LIP_INDICES]
            points_xyz = [(lm[i].x, lm[i].y, lm[i].z) for i in LIP_INDICES]
            h_in = math.hypot(lm[13].x - lm[14].x, lm[13].y - lm[14].y)
            w_in = math.hypot(lm[78].x - lm[308].x, lm[78].y - lm[308].y)
            openness = h_in / max(w_in, 1e-5)

            if result.face_blendshapes:
                bs_map = {c.category_name: c.score for c in result.face_blendshapes[0]}
            viseme_txt = classify_viseme(openness, bs_map)

            contour_col = (80, 64, 255) if state == RECORDING else (0, 180, 255) if state == COUNTDOWN else (255, 229, 0)
            draw_lip_contours(frame, points_xy, width, height, contour_col)

        now = time.time()
        progress = 0.0

        if state == IDLE and burst_left > 0 and now >= next_burst_at:
            if points_xy is not None:
                state = COUNTDOWN
                countdown_len = 2
                countdown_start = now
            else:
                burst_left = 0
                message = "Yuz kayboldu, seri durduruldu."
                message_until = now + 2.5

        if state == COUNTDOWN:
            remaining = countdown_len - int(now - countdown_start)
            if remaining > 0:
                message = f"Hazirlan: {remaining}"
                cv2.circle(frame, (width // 2, height // 2), 48, (14, 18, 28), -1)
                cv2.circle(frame, (width // 2, height // 2), 48, (0, 180, 255), 3, cv2.LINE_AA)
                put_text(frame, str(remaining), width // 2 - 14, height // 2 + 16, 1.5, (255, 255, 255))
            else:
                state = RECORDING
                record_start = now
                timed_v1, timed_v2, timed_crops = [], [], []
        elif state == RECORDING:
            if points_xy is None:
                state = IDLE
                burst_left = 0
                message = "Yuz kayboldu, kayit iptal."
                message_until = now + 2.5
            else:
                bs_vec = [bs_map.get(k, 0.0) for k in MOUTH_BLENDSHAPE_NAMES]
                timed_v1.append((now, normalize_v1(points_xy, width, height)))
                timed_v2.append((now, normalize_v2(points_xyz, bs_vec, width, height)))
                if args.save_crops:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    timed_crops.append((now, extract_lip_crop(gray, points_xy, width, height)))

                elapsed = now - record_start
                progress = elapsed / CAPTURE_WINDOW_SEC
                message = f"Soyle: {shown.upper()}  ({int(min(100, progress * 100))}% | {len(timed_v1)} kare)"
                if elapsed >= CAPTURE_WINDOW_SEC and len(timed_v1) >= 10:
                    seq_v1 = resample_by_timestamps(timed_v1, FRAMES)
                    seq_v2 = resample_by_timestamps(timed_v2, FRAMES)
                    append_csv_row(OUT_V1_PATH, label, seq_v1)
                    append_csv_row(OUT_V2_PATH, label, seq_v2)

                    if args.save_crops and timed_crops:
                        os.makedirs(CROPS_DIR, exist_ok=True)
                        seq_crops = resample_by_timestamps(timed_crops, FRAMES).astype(np.uint8)
                        fname = os.path.join(CROPS_DIR, f"{shown}_{int(now * 1000)}.npz")
                        np.savez_compressed(fname, label=label, landmarks_v2=seq_v2, crops=seq_crops)

                    counts[label] += 1
                    state = IDLE
                    total = counts[label]
                    saved_shown = shown
                    if args.hasta and total >= HASTA_TARGET_SAMPLES:
                        burst_left = 0
                        nxt_l, nxt_s = _next_hasta_word(counts)
                        if nxt_l is not None:
                            label, shown = nxt_l, nxt_s
                            message = f"HARIKA! Siradaki kelime: {shown.upper()} ({counts[label]}/{HASTA_TARGET_SAMPLES}) -> R'ye bas"
                        else:
                            message = "TUM 4 HASTA KELIMESI TAMAM! Q ile cik ve 'py train.py' calistir!"
                    elif burst_left > 0:
                        burst_left -= 1
                        next_burst_at = now + 0.9
                        message = f"Kaydedildi ({total}) - seri devam..."
                    else:
                        message = f"Kaydedildi: {saved_shown} (toplam {total})"
                    message_until = now + 2.5
                    print(f"Kaydedildi: {saved_shown} (toplam {total})")
        elif now > message_until:
            message = "Yuz bulunamadi" if points_xy is None else "Hazir. BOSLUK (tek) veya R (seri x5)"

        draw_dashboard(frame, counts, label, state, message, progress, burst_left, viseme_txt, bs_map, args.save_crops)
        cv2.imshow("LipReadingTR Studio - V2 3D+Blendshapes (q: cikis)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if state == IDLE and key in WORDS:
            burst_left = 0
            label, shown = WORDS[key]
        if state == IDLE and key == ord("z"):
            burst_left = 0
            removed = delete_last_sample()
            if removed:
                counts[removed] = max(0, counts[removed] - 1)
                message = f"Son kayit silindi: {removed}"
            else:
                message = "Silinecek kayit yok"
            message_until = now + 2.5
        if state == IDLE and key in (32, ord("r")):
            if points_xy is None:
                message = "Once yuzunu kameraya goster"
                message_until = now + 2.0
            else:
                burst_left = (BURST_COUNT - 1) if key == ord("r") else 0
                countdown_len = 2 if key == ord("r") else COUNTDOWN_SECONDS
                state = COUNTDOWN
                countdown_start = time.time()

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    main()
