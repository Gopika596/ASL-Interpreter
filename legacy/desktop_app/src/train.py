"""Train an MLP gesture classifier on collected landmark features.

Usage:
    py main.py train

Reads data/raw/<LABEL>.npy files, augments them (jitter + horizontal mirror),
trains a Keras MLP, evaluates it, and saves:
    models/asl_model.keras
    models/labels.json
"""
import json
import os

import numpy as np

import config
from src.gestures import FEATURE_DIM


def load_dataset():
    """Load all .npy sample files. Returns (X, y) or (None, None)."""
    X, y = [], []
    if not os.path.isdir(config.RAW_DIR):
        return None, None
    for fname in sorted(os.listdir(config.RAW_DIR)):
        if not fname.endswith(".npy"):
            continue
        label = os.path.splitext(fname)[0].upper()
        arr = np.load(os.path.join(config.RAW_DIR, fname))
        if arr.ndim != 2 or arr.shape[1] != FEATURE_DIM or len(arr) == 0:
            continue
        X.append(arr)
        y.extend([label] * len(arr))
    if not X:
        return None, None
    return np.vstack(X).astype(np.float32), np.array(y)


def augment(X, rng):
    """Return original + jittered + mirrored(+jitter) copies (3x data).

    Mirroring flips the x axis; because features are wrist-centered and
    scale-normalized this stays valid and lets either hand be used.
    """
    n = X.shape[0]
    jitter = X + rng.normal(0.0, 0.02, X.shape).astype(np.float32)

    mirrored = X.copy().reshape(n, 21, 3)
    mirrored[..., 0] *= -1.0
    mirrored = mirrored.reshape(n, FEATURE_DIM)
    mirrored = mirrored + rng.normal(0.0, 0.02, (n, FEATURE_DIM)).astype(np.float32)

    return np.vstack([X, jitter.astype(np.float32), mirrored.astype(np.float32)])


def load_seq_dataset():
    """Load dynamic-word sequences from data/raw_seq/*.npy -> (X, y) or None."""
    X, y = [], []
    if not os.path.isdir(config.RAW_SEQ_DIR):
        return None
    for fname in sorted(os.listdir(config.RAW_SEQ_DIR)):
        if not fname.endswith(".npy"):
            continue
        label = os.path.splitext(fname)[0].upper()
        arr = np.load(os.path.join(config.RAW_SEQ_DIR, fname))
        if arr.ndim != 3 or arr.shape[1:] != (config.SEQ_LEN, FEATURE_DIM):
            continue
        X.extend(arr)
        y.extend([label] * len(arr))
    if not X:
        return None
    return np.asarray(X, dtype=np.float32), np.array(y)


def augment_seq(X, rng):
    """Original + jittered + mirrored copies of sequence data."""
    jitter = X + rng.normal(0.0, 0.02, X.shape).astype(np.float32)
    mirrored = X.copy()
    mirrored[..., 0] *= -1.0
    mirrored = mirrored + rng.normal(0.0, 0.02, mirrored.shape).astype(np.float32)
    return np.vstack([X, jitter.astype(np.float32), mirrored.astype(np.float32)])


def train_word_model():
    """Train a GRU sequence classifier for dynamic words/phrases."""
    from tensorflow import keras
    from tensorflow.keras import layers

    data = load_seq_dataset()
    if data is None:
        return
    X_raw, y_raw = data

    classes = sorted(set(y_raw))
    counts = {c: int((y_raw == c).sum()) for c in classes}
    print("Word samples per class:", counts)
    thin = [c for c, k in counts.items() if k < 8]
    if thin:
        print(f"Warning: few sequences for {thin}; record more reps.")

    rng = np.random.default_rng(42)
    X = augment_seq(X_raw, rng)
    y = np.concatenate([y_raw] * 3)

    idx = rng.permutation(len(y))
    X, y = X[idx], y[idx]

    label_to_id = {c: i for i, c in enumerate(classes)}
    y_ids = np.array([label_to_id[v] for v in y])

    split = int(0.85 * len(y))
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y_ids[:split], y_ids[split:]

    model = keras.Sequential(
        [
            layers.Input(shape=(config.SEQ_LEN, FEATURE_DIM)),
            layers.GRU(96, return_sequences=True),
            layers.Dropout(0.25),
            layers.GRU(64),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu"),
            layers.Dense(len(classes), activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=12, restore_best_weights=True
        )
    ]
    model.fit(
        X_tr,
        y_tr,
        validation_split=0.12,
        epochs=80,
        batch_size=16,
        callbacks=callbacks,
        verbose=2,
    )

    if len(X_te):
        loss, acc = model.evaluate(X_te, y_te, verbose=0)
        print("")
        print(f"Word-model test accuracy: {acc * 100:.1f}%")

    os.makedirs(config.MODELS_DIR, exist_ok=True)
    model.save(config.WORD_MODEL_PATH)
    with open(config.WORD_LABELS_PATH, "w") as f:
        json.dump(classes, f)
    print(f"Saved word model -> {config.WORD_MODEL_PATH}")
    print(f"Saved word labels -> {config.WORD_LABELS_PATH}")


def run_train():
    try:
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError:
        print("TensorFlow is not installed. Run:  py -m pip install tensorflow")
        return

    X_raw, y_raw = load_dataset()
    has_static = X_raw is not None
    has_words = load_seq_dataset() is not None
    if not has_static and not has_words:
        print("No samples found in data/raw or data/raw_seq.")
        print("Collect data first:  py main.py collect")
        return

    if has_static:
        _train_static_model(keras, layers)
    else:
        print("No static-letter data - skipping letter model.")

    if has_words:
        print("")
        print("Training the dynamic-WORD sequence model...")
        train_word_model()
    else:
        print("No word sequences found (data/raw_seq) - skipping word model.")
    print("Start translating:  py main.py run  |  web: py web_server.py")


def _train_static_model(keras, layers):
    X_raw, y_raw = load_dataset()

    classes = sorted(set(y_raw))
    counts = {c: int((y_raw == c).sum()) for c in classes}
    print("Samples per class:", counts)
    if len(classes) < 2:
        print("Need at least 2 different labels to train.")
        return
    thin = [c for c, k in counts.items() if k < 30]
    if thin:
        print(f"Warning: few samples for {thin} - collect more for better accuracy.")

    rng = np.random.default_rng(42)
    X = augment(X_raw, rng)
    y = np.concatenate([y_raw] * 3)

    idx = rng.permutation(len(y))
    X, y = X[idx], y[idx]

    label_to_id = {c: i for i, c in enumerate(classes)}
    y_ids = np.array([label_to_id[v] for v in y])

    split = int(0.85 * len(y))
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y_ids[:split], y_ids[split:]

    model = keras.Sequential(
        [
            layers.Input(shape=(FEATURE_DIM,)),
            layers.Dense(256, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu"),
            layers.Dense(len(classes), activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=12, restore_best_weights=True
        )
    ]
    model.fit(
        X_tr,
        y_tr,
        validation_split=0.12,
        epochs=80,
        batch_size=64,
        callbacks=callbacks,
        verbose=2,
    )

    loss, acc = model.evaluate(X_te, y_te, verbose=0)
    print("")
    print(f"Test accuracy: {acc * 100:.1f}%")

    os.makedirs(config.MODELS_DIR, exist_ok=True)
    model.save(config.MODEL_PATH)
    with open(config.LABELS_PATH, "w") as f:
        json.dump(classes, f)
    print(f"Saved model -> {config.MODEL_PATH}")
    print(f"Saved labels -> {config.LABELS_PATH}")