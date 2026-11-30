"""Generate synthetic dynamic-word sequences to validate the word pipeline.

Creates two fake 'words' in data/raw_seq:
  WAVE  - hand oscillates left-right
  RAISE - hand drifts upward
Then `py main.py train` can learn them and /api/predict_word can classify.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config  # noqa: E402
from src.gestures import normalize_landmarks  # noqa: E402


def base_hand():
    """A simple static open-palm landmark set (MediaPipe order)."""
    lm = [[0.0, 0.0, 0.0]]
    lm += [[-0.25, 0.75, 0], [-0.45, 1.10, 0], [-0.62, 1.45, 0], [-0.78, 1.72, 0]]
    for x, y in [(0.50, 1.05), (0.15, 1.15), (-0.20, 1.05), (-0.52, 0.92)]:
        lm += [[x, y, 0], [x + 0.02, y + 0.65, 0], [x + 0.03, y + 1.10, 0],
               [x + 0.05, y + 1.55, 0]]
    return np.array(lm, dtype=np.float32)


def make_wave(rng):
    seq = []
    for t in range(config.SEQ_LEN):
        off = 0.35 * np.sin(2 * np.pi * t / config.SEQ_LEN * 2)
        frame = base_hand() + np.array([off, 0, 0], dtype=np.float32)
        seq.append(normalize_landmarks(frame))
    return np.stack(seq)


def make_raise(rng):
    """Fingers progressively extend 25% -> 100% (an 'open hand' sign).

    Relative shape change survives wrist-centering, unlike whole-hand
    translation, so this stays learnable after normalize_landmarks.
    """
    seq = []
    for t in range(config.SEQ_LEN):
        s = 0.25 + 0.75 * (t / config.SEQ_LEN)
        lm = [[0.0, 0.0, 0.0]]
        lm += [[-0.25, 0.75, 0], [-0.45, 1.10, 0], [-0.62, 1.45, 0],
               [-0.78, 1.72, 0]]
        for x, y in [(0.50, 1.05), (0.15, 1.15), (-0.20, 1.05), (-0.52, 0.92)]:
            dx, dy = x + 0.02, y
            lm += [[x, y, 0],
                   [x + 0.02 * s, dy + 0.65 * s, 0],
                   [x + 0.03 * s, dy + 1.10 * s, 0],
                   [x + 0.05 * s, dy + 1.55 * s, 0]]
        frame = np.array(lm, dtype=np.float32)
        seq.append(normalize_landmarks(frame))
    return np.stack(seq)


if __name__ == "__main__":
    os.makedirs(config.RAW_SEQ_DIR, exist_ok=True)
    rng = np.random.default_rng(7)
    np.save(os.path.join(config.RAW_SEQ_DIR, "WAVE.npy"),
            np.stack([make_wave(rng) for _ in range(40)]))
    np.save(os.path.join(config.RAW_SEQ_DIR, "RAISE.npy"),
            np.stack([make_raise(rng) for _ in range(40)]))
    print("synthetic word data written:", config.RAW_SEQ_DIR)