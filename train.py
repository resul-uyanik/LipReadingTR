import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from keras import ops
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold

FRAMES = 30
POINTS = 40
FEATURES_V1 = POINTS * 2          # 80: normalized 2D outer+inner lips
FEATURES_V2 = POINTS * 3 + 18     # 138: 3D (x,y,z) lips + 18 mouth blendshapes
EMBEDDING_DIM = 64
SILENT_LABEL = "sessiz"
SEED = 42
AUG_COPIES = 12
MIXUP_COPIES = 2
EPOCHS = 55
BATCH = 32
FOLDS = 5

# Anatomically exact left-right mirror permutation for OUTER_LIP (0..19) + INNER_LIP (20..39)
MIRROR_PERM = np.array(
    [10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 19, 18, 17, 16, 15, 14, 13, 12, 11,
     30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 39, 38, 37, 36, 35, 34, 33, 32, 31],
    dtype=np.int32,
)

np.random.seed(SEED)
tf.random.set_seed(SEED)
rng = np.random.default_rng(SEED)


def load_csv(path, source_tag=None):
    labels, rows, sources = [], [], []
    skipped = 0
    expected_feat = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 2:
                continue
            val_len = len(parts) - 1
            if expected_feat is None:
                if val_len == FRAMES * FEATURES_V1:
                    expected_feat = FEATURES_V1
                elif val_len == FRAMES * FEATURES_V2:
                    expected_feat = FEATURES_V2
                else:
                    skipped += 1
                    continue
            if val_len != FRAMES * expected_feat:
                skipped += 1
                continue
            labels.append(parts[0].strip())
            rows.append(np.array(parts[1:], dtype=np.float32))
            sources.append(source_tag or os.path.basename(path))
    if skipped:
        print(f"Uyarı ({path}): {skipped} satır beklenen uzunlukta olmadığı için atlandı.")
    if not rows:
        raise ValueError(f"{path} içinde geçerli örnek bulunamadı.")
    x = np.stack(rows).reshape(-1, FRAMES, expected_feat)
    return x, np.array(labels), np.array(sources), expected_feat


def load_dataset(csv_args):
    if csv_args:
        xs, ys, srcs = [], [], []
        feat_dim = None
        for p in csv_args:
            xi, yi, si, fd = load_csv(p)
            if feat_dim is None:
                feat_dim = fd
            elif fd != feat_dim:
                raise ValueError(f"Karışık özellik boyutu: {feat_dim} vs {fd} ({p})")
            xs.append(xi)
            ys.append(yi)
            srcs.append(si)
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(srcs), feat_dim

    phone_path = "data/lip_data.csv"
    laptop_path = "data/lip_data_laptop.csv"
    if os.path.exists(phone_path) and os.path.exists(laptop_path):
        xp, yp, sp, fp = load_csv(phone_path, "phone")
        xl, yl, sl, fl = load_csv(laptop_path, "laptop")
        if fp == fl:
            return np.concatenate([xp, xl]), np.concatenate([yp, yl]), np.concatenate([sp, sl]), fp

    for path in ("data/lip_data_v2.csv", "data/lip_data_tum.csv", "lip_data.csv", "data/lip_data.csv"):
        if os.path.exists(path):
            return load_csv(path)
    raise FileNotFoundError("CSV veri dosyası bulunamadı. Yolu argüman olarak ver.")


def synthesize_silent_samples(x_real, count):
    """
    Generates realistic non-speech ('sessiz') samples from real resting frames so the model
    explicitly rejects static/resting/breathing/slight-twitch poses instead of hallucinating a word.
    """
    n, _, feat_dim = x_real.shape
    out = np.empty((count, FRAMES, feat_dim), dtype=np.float32)
    t_axis = np.linspace(0.0, 2.0 * np.pi, FRAMES, dtype=np.float32)[:, None]

    for i in range(count):
        src = x_real[int(rng.integers(0, n))]
        # Pick either first quiet frame or last quiet frame as resting pose
        base_frame = src[0] if rng.random() < 0.6 else src[-1]
        seq = np.repeat(base_frame[None, :], FRAMES, axis=0).copy()

        mode = int(rng.integers(0, 4))
        if mode == 0:
            # Pure resting mouth + subtle MediaPipe landmark jitter
            seq += rng.normal(0.0, 0.0025, size=seq.shape)
        elif mode == 1:
            # Slow breathing / head drift (low-frequency smooth drift)
            drift_vec = rng.normal(0.0, 0.004, size=(1, feat_dim))
            seq += np.sin(t_axis * rng.uniform(0.3, 1.0)) * drift_vec
            seq += rng.normal(0.0, 0.002, size=seq.shape)
        elif mode == 2:
            # Sustained static open/slightly-parted mouth hold (non-speaking!)
            open_frame = src[int(rng.integers(5, 22))]
            seq = np.repeat(open_frame[None, :], FRAMES, axis=0).copy()
            seq += rng.normal(0.0, 0.003, size=seq.shape)
        else:
            # Very tiny single micro-twitch / swallow
            seq += rng.normal(0.0, 0.0035, size=seq.shape)
            peak_t = int(rng.integers(4, FRAMES - 4))
            pulse = np.exp(-0.5 * ((np.arange(FRAMES) - peak_t) / 2.0) ** 2)[:, None]
            seq += pulse * rng.normal(0.0, 0.006, size=(1, feat_dim))

        out[i] = seq
    return out


def time_warp_batch(seq_batch, min_rate=0.68, max_rate=1.45):
    """Smoothly stretches/compresses speaking speed & timing to handle natural & VVAD variations."""
    n, t_len, _ = seq_batch.shape
    out = np.empty_like(seq_batch)
    base_t = np.linspace(0.0, t_len - 1.0, t_len)
    center = (t_len - 1.0) / 2.0
    for i in range(n):
        rate = rng.uniform(min_rate, max_rate)
        shift = rng.uniform(-5.0, 5.0)
        src_t = np.clip((base_t - center) * rate + center + shift, 0.0, t_len - 1.0)
        lo = np.floor(src_t).astype(np.int32)
        hi = np.minimum(lo + 1, t_len - 1)
        alpha = (src_t - lo)[:, None]
        out[i] = seq_batch[i, lo] * (1.0 - alpha) + seq_batch[i, hi] * alpha
    return out


def augment(x):
    """
    Posture-invariant physics-aware lip augmentation:
    adds strong resting-pose offsets, Y-aspect/pitch changes, amplitude scaling,
    mirroring, head roll, speed-warping, and frame-freeze so the model NEVER memorizes
    a single sitting posture or camera angle.
    """
    n, _, feat_dim = x.shape
    is_v2 = feat_dim == FEATURES_V2
    coords_per_pt = 3 if is_v2 else 2
    coord_end = POINTS * coords_per_pt

    pts = x[:, :, :coord_end].reshape(n, FRAMES, POINTS, coords_per_pt).copy()
    extras = x[:, :, coord_end:].copy() if is_v2 else None

    # 1. Anatomical horizontal lip mirroring (50% prob)
    flip_mask = rng.random(n) < 0.5
    if np.any(flip_mask):
        flipped = pts[flip_mask][:, :, MIRROR_PERM, :]
        flipped[..., 0] = -flipped[..., 0]
        pts[flip_mask] = flipped

    # 2. Random head roll (-15..+15 deg)
    ang = np.deg2rad(rng.uniform(-15.0, 15.0, size=(n, 1, 1)))
    cos, sin = np.cos(ang), np.sin(ang)
    px = pts[..., 0].copy()
    py = pts[..., 1].copy()
    pts[..., 0] = px * cos - py * sin
    pts[..., 1] = px * sin + py * cos

    # 3. Strong camera-pitch / aspect-ratio variation (simulates different sitting angles & distances!)
    pts[..., 0] *= rng.uniform(0.85, 1.15, size=(n, 1, 1))
    pts[..., 1] *= rng.uniform(0.75, 1.30, size=(n, 1, 1))
    if is_v2:
        pts[..., 2] *= rng.uniform(0.85, 1.15, size=(n, 1, 1))

    # 4. Random motion amplitude scaling around per-sequence mean (handles soft vs expressive speakers!)
    mean_pose = pts.mean(axis=1, keepdims=True)
    amp_scale = rng.uniform(0.65, 1.35, size=(n, 1, 1, 1))
    pts = mean_pose + (pts - mean_pose) * amp_scale

    # 5. Strong static resting-pose perturbation (destroys static posture memorization!)
    pts += rng.normal(0.0, 0.035, size=(n, 1, POINTS, coords_per_pt))

    # 6. Per-frame landmark jitter
    pts += rng.normal(0.0, 0.007, size=pts.shape)

    out_coords = pts.reshape(n, FRAMES, coord_end)
    if is_v2:
        extras = np.clip(extras + rng.normal(0.0, 0.015, size=extras.shape), 0.0, 1.0)
        out = np.concatenate([out_coords, extras], axis=-1)
    else:
        out = out_coords

    # 7. Continuous temporal speed warping & wide shift (-5..+5 frames)
    out = time_warp_batch(out, min_rate=0.68, max_rate=1.45)

    # 8. Occasional single-frame freeze
    for i in range(n):
        if rng.random() < 0.35:
            drop_t = int(rng.integers(1, FRAMES))
            out[i, drop_t] = out[i, drop_t - 1]

    return out.astype(np.float32)


def build_augmented_dataset(x, y_onehot, copies=AUG_COPIES, mixup_copies=MIXUP_COPIES):
    xs, ys = [x.astype(np.float32)], [y_onehot.astype(np.float32)]
    for _ in range(copies):
        xs.append(augment(x))
        ys.append(y_onehot.astype(np.float32))

    for _ in range(mixup_copies):
        xa = augment(x)
        perm = rng.permutation(len(x))
        lam = rng.beta(0.3, 0.3, size=(len(x), 1, 1)).astype(np.float32)
        lam = np.maximum(lam, 1.0 - lam)
        xm = lam * xa + (1.0 - lam) * xa[perm]
        ym = lam[:, 0, :] * y_onehot + (1.0 - lam[:, 0, :]) * y_onehot[perm]
        xs.append(xm.astype(np.float32))
        ys.append(ym.astype(np.float32))

    x_all = np.concatenate(xs, axis=0)
    y_all = np.concatenate(ys, axis=0)
    idx = rng.permutation(len(x_all))
    return x_all[idx], y_all[idx]


class LipFeatureLayer(tf.keras.layers.Layer):
    """
    POSTURE-INVARIANT, MOTION-ONLY pure-TFLite geometric & kinematic feature extractor.
    Drops raw static resting coordinates completely so the model CANNOT memorize a fixed
    sitting angle, chin pitch, or camera session — it MUST learn true lip motion dynamics!
    """

    def __init__(self, feat_dim=FEATURES_V1, **kwargs):
        super().__init__(**kwargs)
        self.feat_dim = feat_dim
        self.is_v2 = feat_dim == FEATURES_V2

    def call(self, inputs):
        if self.is_v2:
            pts3 = ops.reshape(inputs[:, :, :POINTS * 3], (-1, FRAMES, POINTS, 3))
            x = pts3[:, :, :, 0]
            y = pts3[:, :, :, 1]
            z = pts3[:, :, :, 2]
            blend = inputs[:, :, POINTS * 3:]
        else:
            pts2 = ops.reshape(inputs, (-1, FRAMES, POINTS, 2))
            x = pts2[:, :, :, 0]
            y = pts2[:, :, :, 1]

        # 1. Pure-arithmetic head-roll alignment using outer mouth corners (0 -> 10)
        dx = x[:, :, 10:11] - x[:, :, 0:1]
        dy = y[:, :, 10:11] - y[:, :, 0:1]
        dist = ops.sqrt(dx * dx + dy * dy + 1e-6)
        cos_a = dx / dist
        sin_a = dy / dist

        rx = x * cos_a + y * sin_a
        ry = -x * sin_a + y * cos_a

        rx = rx - ops.mean(rx, axis=2, keepdims=True)
        ry = ry - ops.mean(ry, axis=2, keepdims=True)

        aligned_pts = ops.stack([rx, ry], axis=-1)
        aligned_flat = ops.reshape(aligned_pts, (-1, FRAMES, POINTS * 2))

        # 2. Dynamic-ONLY relative displacement (completely removes static resting lip posture!)
        mean_pose = ops.mean(aligned_flat, axis=1, keepdims=True)
        centered_flat = aligned_flat - mean_pose

        # 3. 1st-order velocity and 2nd-order acceleration
        zero_pad = ops.zeros_like(aligned_flat[:, :1, :])
        vel = ops.concatenate([zero_pad, aligned_flat[:, 1:, :] - aligned_flat[:, :-1, :]], axis=1)
        acc = ops.concatenate([zero_pad, vel[:, 1:, :] - vel[:, :-1, :]], axis=1)

        # 4. 15 Explicit phonetic lip geometry features (DYNAMIC ONLY: centered + velocity + energy!)
        inner_h_c = ry[:, :, 25] - ry[:, :, 35]
        inner_h_l = ry[:, :, 23] - ry[:, :, 37]
        inner_h_r = ry[:, :, 27] - ry[:, :, 33]
        inner_h_ml = ry[:, :, 24] - ry[:, :, 36]
        inner_h_mr = ry[:, :, 26] - ry[:, :, 34]
        outer_h_c = ry[:, :, 5] - ry[:, :, 15]
        outer_h_l = ry[:, :, 3] - ry[:, :, 17]
        outer_h_r = ry[:, :, 7] - ry[:, :, 13]
        inner_w = rx[:, :, 30] - rx[:, :, 20]
        outer_w = rx[:, :, 10] - rx[:, :, 0]
        inner_aspect = inner_h_c / (ops.abs(inner_w) + 0.08)
        upper_thick = ry[:, :, 35] - ry[:, :, 15]
        lower_thick = ry[:, :, 5] - ry[:, :, 25]
        corner_lift = 0.5 * (ry[:, :, 0] + ry[:, :, 10]) - 0.5 * (ry[:, :, 15] + ry[:, :, 5])
        area_proxy = ((inner_h_l + inner_h_c + inner_h_r) / 3.0) * inner_w

        geom = ops.stack(
            [
                inner_h_c, inner_h_l, inner_h_r, inner_h_ml, inner_h_mr,
                outer_h_c, outer_h_l, outer_h_r, inner_w, outer_w,
                inner_aspect, upper_thick, lower_thick, corner_lift, area_proxy,
            ],
            axis=-1,
        )
        geom_centered = geom - ops.mean(geom, axis=1, keepdims=True)
        geom_zero = ops.zeros_like(geom[:, :1, :])
        geom_vel = ops.concatenate([geom_zero, geom[:, 1:, :] - geom[:, :-1, :]], axis=1)

        # Instantaneous frame motion energy (helps separate active words vs 'sessiz' immediately)
        frame_energy = ops.sqrt(ops.mean(ops.square(vel), axis=-1, keepdims=True) + 1e-6)
        disp_energy = ops.sqrt(ops.mean(ops.square(centered_flat), axis=-1, keepdims=True) + 1e-6)

        parts = [
            centered_flat * 2.0,
            vel * 4.0,
            acc * 4.0,
            geom_centered * 2.0,
            geom_vel * 4.0,
            frame_energy * 5.0,
            disp_energy * 5.0,
        ]
        if self.is_v2:
            z_centered = z - ops.mean(z, axis=1, keepdims=True)
            b_centered = blend - ops.mean(blend, axis=1, keepdims=True)
            b_zero = ops.zeros_like(blend[:, :1, :])
            b_vel = ops.concatenate([b_zero, blend[:, 1:, :] - blend[:, :-1, :]], axis=1)
            parts.extend([z_centered * 2.0, b_centered * 2.0, b_vel * 4.0])

        return ops.concatenate(parts, axis=-1)


class UnitNormLayer(tf.keras.layers.Layer):
    def call(self, inputs):
        norm = ops.sqrt(ops.sum(ops.square(inputs), axis=-1, keepdims=True) + 1e-6)
        return inputs / norm


class CosineClassifier(tf.keras.layers.Layer):
    def __init__(self, num_classes, scale=14.0, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.scale = scale

    def build(self, input_shape):
        self.prototypes = self.add_weight(
            name="class_prototypes",
            shape=(int(input_shape[-1]), self.num_classes),
            initializer="glorot_uniform",
            trainable=True,
        )

    def call(self, unit_emb):
        w_norm = ops.sqrt(ops.sum(ops.square(self.prototypes), axis=0, keepdims=True) + 1e-6)
        w_unit = self.prototypes / w_norm
        logits = ops.matmul(unit_emb, w_unit) * self.scale
        return ops.softmax(logits, axis=-1)


def se_tcn_block(x, filters, kernel_size, dilation_rate, dropout_rate=0.25):
    shortcut = x
    h = tf.keras.layers.Conv1D(
        filters, kernel_size, padding="same", dilation_rate=dilation_rate, use_bias=False
    )(x)
    h = tf.keras.layers.BatchNormalization()(h)
    h = tf.keras.layers.Activation("relu")(h)
    h = tf.keras.layers.SpatialDropout1D(dropout_rate)(h)

    h = tf.keras.layers.Conv1D(
        filters, kernel_size, padding="same", dilation_rate=1, use_bias=False
    )(h)
    h = tf.keras.layers.BatchNormalization()(h)

    se = tf.keras.layers.GlobalAveragePooling1D()(h)
    se = tf.keras.layers.Dense(max(filters // 4, 16), activation="relu")(se)
    se = tf.keras.layers.Dense(filters, activation="sigmoid")(se)
    se = tf.keras.layers.Reshape((1, filters))(se)
    h = tf.keras.layers.Multiply()([h, se])

    if shortcut.shape[-1] != filters:
        shortcut = tf.keras.layers.Conv1D(filters, 1, padding="same", use_bias=False)(shortcut)
        shortcut = tf.keras.layers.BatchNormalization()(shortcut)

    out = tf.keras.layers.Add()([shortcut, h])
    return tf.keras.layers.Activation("relu")(out)


class AttentiveStatsPooling(tf.keras.layers.Layer):
    def __init__(self, hidden_dim=48, **kwargs):
        super().__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.proj = tf.keras.layers.Dense(hidden_dim, activation="tanh")
        self.score = tf.keras.layers.Dense(1)

    def call(self, inputs):
        logits = self.score(self.proj(inputs))
        weights = ops.softmax(logits, axis=1)
        mean = ops.sum(inputs * weights, axis=1)
        diff_sq = ops.square(inputs - ops.expand_dims(mean, axis=1))
        var = ops.sum(diff_sq * weights, axis=1)
        std = ops.sqrt(var + 1e-5)
        return ops.concatenate([mean, std], axis=-1)


def build_dual_head_model(num_classes, feat_dim=FEATURES_V1, lr=1.5e-3, name="lip_se_tcn"):
    inp = tf.keras.layers.Input(shape=(FRAMES, feat_dim), name="lip_sequence")
    feats = LipFeatureLayer(feat_dim=feat_dim, name="lip_features")(inp)
    feats = tf.keras.layers.BatchNormalization()(feats)

    b3 = tf.keras.layers.Conv1D(24, 3, padding="same", use_bias=False)(feats)
    b5 = tf.keras.layers.Conv1D(24, 5, padding="same", use_bias=False)(feats)
    b7 = tf.keras.layers.Conv1D(24, 7, padding="same", use_bias=False)(feats)
    x = tf.keras.layers.Concatenate()([b3, b5, b7])
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.SpatialDropout1D(0.20)(x)

    x = se_tcn_block(x, filters=72, kernel_size=3, dilation_rate=1, dropout_rate=0.25)
    x = se_tcn_block(x, filters=96, kernel_size=3, dilation_rate=2, dropout_rate=0.30)

    pooled = AttentiveStatsPooling(hidden_dim=48, name="attentive_pool")(x)
    pooled = tf.keras.layers.LayerNormalization()(pooled)
    pooled = tf.keras.layers.Dropout(0.35)(pooled)
    emb_raw = tf.keras.layers.Dense(EMBEDDING_DIM, activation=None, name="emb_proj")(pooled)
    embedding = UnitNormLayer(name="embedding")(emb_raw)

    probs = CosineClassifier(num_classes, scale=14.0, name="probs")(embedding)

    train_model = tf.keras.Model(inputs=inp, outputs=probs, name=f"{name}_train")
    optimizer = tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=2.5e-4)
    loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.06)
    train_model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])

    dual_model = tf.keras.Model(inputs=inp, outputs=[probs, embedding], name=name)
    return train_model, dual_model


def train_single_model(x_tr, y_tr_idx, num_classes, feat_dim=FEATURES_V1, epochs=EPOCHS, name="lip_se_tcn"):
    y_tr_oh = tf.keras.utils.to_categorical(y_tr_idx, num_classes)
    xa, ya = build_augmented_dataset(x_tr, y_tr_oh)

    # Inverse-frequency class weighting so newly added patient words (e.g. 15-20 samples)
    # receive equal optimization weight alongside larger existing classes (~57 samples).
    class_counts = np.bincount(y_tr_idx, minlength=num_classes).astype(np.float32)
    class_weights = np.where(class_counts > 0, len(y_tr_idx) / (num_classes * np.maximum(class_counts, 1.0)), 1.0)
    class_weights /= np.mean(class_weights)
    sample_weights = (ya @ class_weights).astype(np.float32)

    steps_per_epoch = max(1, int(np.ceil(len(xa) / BATCH)))
    lr_sched = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1.8e-3,
        decay_steps=epochs * steps_per_epoch,
        alpha=0.02,
    )
    train_model, dual_model = build_dual_head_model(num_classes, feat_dim=feat_dim, lr=lr_sched, name=name)
    train_model.fit(xa, ya, sample_weight=sample_weights, epochs=epochs, batch_size=BATCH, verbose=0)
    return dual_model


def build_dual_ensemble(dual_models, feat_dim=FEATURES_V1):
    inp = tf.keras.layers.Input(shape=(FRAMES, feat_dim), name="lip_sequence")
    probs_list, emb_list = [], []
    for m in dual_models:
        p, e = m(inp, training=False)
        probs_list.append(p)
        emb_list.append(e)
    avg_probs = tf.keras.layers.Average(name="probs")(probs_list)
    avg_emb = UnitNormLayer(name="embedding")(tf.keras.layers.Average()(emb_list))
    return tf.keras.Model(inputs=inp, outputs=[avg_probs, avg_emb], name="lip_reading_dual_ensemble")


def evaluate_few_shot_prototypes(dual_model, x_tr, y_tr, x_va, y_va, num_classes, k_shots=3, trials=20):
    _, emb_tr = dual_model.predict(x_tr, verbose=0)
    _, emb_va = dual_model.predict(x_va, verbose=0)
    trial_accs = []
    for _ in range(trials):
        protos = np.zeros((num_classes, EMBEDDING_DIM), dtype=np.float32)
        for c in range(num_classes):
            idxs = np.where(y_tr == c)[0]
            chosen = rng.choice(idxs, size=min(k_shots, len(idxs)), replace=False)
            proto = emb_tr[chosen].mean(axis=0)
            protos[c] = proto / (np.linalg.norm(proto) + 1e-6)
        sims = emb_va @ protos.T
        pred = np.argmax(sims, axis=1)
        trial_accs.append(float((pred == y_va).mean()))
    return float(np.mean(trial_accs))


def export_and_verify_tflite(model, sample_x, num_classes, out_tflite_path):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_bytes = converter.convert()

    with open(out_tflite_path, "wb") as f:
        f.write(tflite_bytes)

    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_dets = interp.get_output_details()

    probs_idx = next(d["index"] for d in out_dets if d["shape"][-1] == num_classes)
    emb_idx = next(d["index"] for d in out_dets if d["shape"][-1] == EMBEDDING_DIM)

    keras_probs, keras_emb = model.predict(sample_x[:10], verbose=0)
    max_p_diff, max_e_diff = 0.0, 0.0
    t0 = time.perf_counter()
    n_test = min(10, len(sample_x))
    for i in range(n_test):
        interp.set_tensor(in_det["index"], sample_x[i:i + 1].astype(np.float32))
        interp.invoke()
        tp = interp.get_tensor(probs_idx)[0]
        te = interp.get_tensor(emb_idx)[0]
        max_p_diff = max(max_p_diff, float(np.max(np.abs(keras_probs[i] - tp))))
        max_e_diff = max(max_e_diff, float(np.max(np.abs(keras_emb[i] - te))))
    avg_ms = (time.perf_counter() - t0) * 1000.0 / n_test
    size_kb = len(tflite_bytes) / 1024.0
    print(
        f"Dual-Head TFLite doğrulandı -> {out_tflite_path} "
        f"({size_kb:.1f} KB | ort. {avg_ms:.2f} ms | probs fark: {max_p_diff:.5f} | emb fark: {max_e_diff:.5f})"
    )
    return size_kb, avg_ms


def save_report_chart(class_names, cm, fold_accs, few_shot_acc, out_path="training_report.png"):
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), facecolor="#0A0E17")
    for ax in axes:
        ax.set_facecolor("#111827")

    axes[0].imshow(cm, cmap="YlGnBu")
    axes[0].set_xticks(range(len(class_names)))
    axes[0].set_yticks(range(len(class_names)))
    axes[0].set_xticklabels(class_names, rotation=25, ha="right", color="#F8FAFC")
    axes[0].set_yticklabels(class_names, color="#F8FAFC")
    axes[0].set_xlabel("Tahmin", color="#94A3B8")
    axes[0].set_ylabel("Gerçek", color="#94A3B8")
    axes[0].set_title(f"5-Katlı Karışıklık Matrisi (Ort: {np.mean(fold_accs):.1%})", color="#00E5FF", pad=10)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            axes[0].text(
                j, i, str(cm[i, j]), ha="center", va="center",
                color="#F8FAFC" if cm[i, j] > thresh else "#0F172A",
                fontweight="bold", fontsize=11,
            )

    labels = ["Eski Conv1D\n(Sabit Duruşlu)", "Saf Hareket\nSE-TCN + Sessiz", "3-Örnek Kişisel\n(Few-Shot Emb)"]
    vals = [89.8, np.mean(fold_accs) * 100.0, few_shot_acc * 100.0]
    cols = ["#64748B", "#00E676", "#00E5FF"]
    bars = axes[1].bar(labels, vals, color=cols, width=0.52)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Doğruluk (%)", color="#94A3B8")
    axes[1].set_title("Duruştan Bağımsız Saf Hareket Modeli", color="#00E5FF", pad=10)
    axes[1].grid(axis="y", alpha=0.2)
    for bar, v in zip(bars, vals):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0, v + 1.8, f"%{v:.1f}",
            ha="center", va="bottom", color="#F8FAFC", fontweight="bold", fontsize=10.5,
        )

    plt.tight_layout()
    plt.savefig(out_path, dpi=160, facecolor="#0A0E17")
    plt.close(fig)
    print(f"Performans grafiği kaydedildi: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="LipReadingTR Duruştan Bağımsız Saf-Hareket SE-TCN Eğitimi")
    parser.add_argument("csv_paths", nargs="*", help="CSV dosya yolları")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--deploy", action="store_true", help="Modeli app/src/main/assets/ içine kopyala")
    parser.add_argument("--no-silent", action="store_true", help="Sentetik 'sessiz' sınıfını ekleme")
    args = parser.parse_args()

    x, y_text, _, feat_dim = load_dataset(args.csv_paths)

    # Add realistic 'sessiz' (non-speech) class automatically if not already in CSV
    if not args.no_silent and SILENT_LABEL not in set(y_text):
        avg_per_class = max(40, len(x) // max(1, len(set(y_text))))
        x_sil = synthesize_silent_samples(x, avg_per_class)
        y_sil = np.array([SILENT_LABEL] * avg_per_class)
        x = np.concatenate([x, x_sil], axis=0)
        y_text = np.concatenate([y_text, y_sil], axis=0)
        print(f"Otomatik '{SILENT_LABEL}' (konuşma yok) sınıfı eklendi: {avg_per_class} örnek")

    class_names = [str(c) for c in sorted(set(y_text))]
    num_classes = len(class_names)
    y = np.array([class_names.index(t) for t in y_text], dtype=np.int32)

    fmt_name = "V2 (3D + 18 Blendshape)" if feat_dim == FEATURES_V2 else "V1 (2D 40 Nokta)"
    print(f"Format: {fmt_name} (SAF HAREKET MODU) | Toplam örnek: {len(x)} | Sınıf: {num_classes}")
    for i, name in enumerate(class_names):
        print(f"  {name:<12}: {(y == i).sum()} örnek")

    print(f"\n=== {FOLDS} Katlı Çapraz Doğrulama (Duruştan Bağımsız Saf Hareket SE-TCN) ===")
    tf.keras.backend.clear_session()
    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    accs, few_shot_accs, y_true_all, y_pred_all = [], [], [], []
    fold_models = []

    for fold, (tr, va) in enumerate(skf.split(x, y), start=1):
        dual_m = train_single_model(
            x[tr], y[tr], num_classes, feat_dim=feat_dim, epochs=args.epochs, name=f"fold_{fold}"
        )
        probs, _ = dual_m.predict(x[va], verbose=0)
        pred = np.argmax(probs, axis=1)
        acc = float((pred == y[va]).mean())
        fs_acc = evaluate_few_shot_prototypes(dual_m, x[tr], y[tr], x[va], y[va], num_classes, k_shots=3)
        accs.append(acc)
        few_shot_accs.append(fs_acc)
        y_true_all.extend(y[va])
        y_pred_all.extend(pred)
        fold_models.append(dual_m)
        print(f"  Kat {fold}: sınıflandırıcı {acc:.2%} | 3-örnek kosinüs prototip {fs_acc:.2%}")

    cm = confusion_matrix(y_true_all, y_pred_all)
    print(f"\n5-Katlı Sınıflandırıcı Doğruluğu : {np.mean(accs):.2%} (+-{np.std(accs):.2%})")
    print(f"5-Katlı 3-Örnek Few-Shot Doğruluk: {np.mean(few_shot_accs):.2%} (+-{np.std(few_shot_accs):.2%})")
    print("\nSınıflandırma Raporu:")
    print(classification_report(y_true_all, y_pred_all, target_names=class_names, digits=3))
    print("Karışıklık Matrisi:")
    print(cm)

    save_report_chart(class_names, cm, accs, float(np.mean(few_shot_accs)))

    print("\n=== Dual-Head 5-Katlı Ensemble TFLite Oluşturuluyor ===")
    ensemble = build_dual_ensemble(fold_models, feat_dim=feat_dim)
    export_and_verify_tflite(ensemble, x, num_classes, "lip_model.tflite")

    with open("labels.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(class_names))

    if args.deploy:
        assets_dir = os.path.join("app", "src", "main", "assets")
        os.makedirs(assets_dir, exist_ok=True)
        with open("lip_model.tflite", "rb") as src, open(os.path.join(assets_dir, "lip_model.tflite"), "wb") as dst:
            dst.write(src.read())
        with open(os.path.join(assets_dir, "labels.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(class_names))
        print(f"Android assets güncellendi -> {assets_dir}")


if __name__ == "__main__":
    main()
