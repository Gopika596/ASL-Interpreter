"""Experiment 4 feature blocks: wrist trajectory (A1) and a matched placebo (A2).

Why this module exists
----------------------
The experiment-1 baseline feeds the model ``(30, 63)`` arrays built by
``app.ml.preprocessing.normalize_sequence``, which subtracts the wrist on every
frame and divides by the palm scale. Two consequences are structural, not
incidental:

1. The wrist trajectory is **identically unrecoverable** from those 63 features.
   Because the wrist is the per-frame subtraction origin it is pinned to
   ``(0, 0, 0)`` in every frame, so no function of the 63 features can recover
   where the hand travelled.
2. The 3 wrist channels (indices 0, 21 and 42 of the flattened ``(21, 3)``
   layout) are constant zeros in every frame of every sample.

The 6-dimensional block defined here is derived from the **raw** ``(30, 21, 3)``
landmarks that the processed ``.npy`` files actually store, so no new
preprocessing, no re-extraction and no video download is required. It is
clip-relative, not camera-relative: the wrist path is centred on its own mean
before any component is taken, so the block adds no absolute camera-position or
signer-position bias.

Arms
----
``A0``  63 features exactly as the baseline builds them.
``A1``  63 features + the 6-dim wrist-trajectory block.  Treatment.
``A2``  63 features + a 6-dim placebo block.  Parameter-matched control.

The block is a single clip-level descriptor, so it is broadcast to all 30
frames. That keeps the ``(30, F)`` sequence contract, keeps the baseline's
``Masking(mask_value=0.0)`` behaviour unchanged (a frame is masked only when
*every* feature is zero, and the 63 base features are never all zero), and
means the only difference between A0, A1 and A2 is the width of the input and
the content of the last six channels.

Placebo design
--------------
The placebo exists to separate "the wrist trajectory carries information" from
"the first LSTM layer grew by six input channels". To be a fair control it must
match the treatment's marginal scale, so that scale is not itself the reason a
model ignores the channel, and it must be deterministic and label-blind.

* Calibration: per-dimension mean and standard deviation of the real trajectory
  block over the **training split only**. No label is read to compute it, and no
  validation or test array is touched.
* Seed: a SHA-256 digest of the sample's own float32 landmark bytes, used as a
  64-bit seed for ``numpy.random.default_rng``. Treating SHA-256 as a PRF, the
  draw is independent of the content it digests.
* The sample **filename is deliberately not used as a seed source.** MS-ASL
  record ids are built as ``{split}_{index:06d}_c{label:03d}``
  (``ml_pipeline/preprocessing/prepare_dataset.py:120``), so a
  filename-derived seed would encode the class index and leak the label into a
  control that is supposed to be label-free. This is asserted by a test.
"""
from __future__ import annotations

import hashlib

import numpy as np

BASE_DIM = 63
BLOCK_DIM = 6
A0_DIM = BASE_DIM
A1_DIM = BASE_DIM + BLOCK_DIM
A2_DIM = BASE_DIM + BLOCK_DIM

ARMS = ("A0", "A1", "A2")
ARM_FEATURE_DIM = {"A0": A0_DIM, "A1": A1_DIM, "A2": A2_DIM}
ARM_DESCRIPTION = {
    "A0": "63 baseline features, 24 pre-normalized NURSE train files excluded",
    "A1": "63 baseline features + 6-dim clip-relative wrist-trajectory block",
    "A2": "63 baseline features + 6-dim deterministic label-blind placebo block",
}

#: Names of the six trajectory components, in order. Recorded in every
#: artifact so a reader never has to guess what a column means.
BLOCK_NAMES = (
    "start_offset_x",       # d[0, 0]
    "start_offset_y",       # d[0, 1]
    "net_displacement_x",   # d[-1, 0] - d[0, 0]
    "net_displacement_y",   # d[-1, 1] - d[0, 1]
    "path_length",          # sum of consecutive wrist steps
    "bbox_diagonal",        # diagonal of the wrist path bounding box
)

MIN_SIGMA = 1e-8


def as_landmark_frames(seq: np.ndarray) -> np.ndarray:
    """Return *seq* as a ``(T, 21, 3)`` float32 array.

    Accepts the two layouts the processed dataset actually contains, raw
    ``(T, 21, 3)`` and already-normalized ``(T, 63)``, so a caller does not
    have to branch. A pre-normalized input is accepted here only so that the
    shape can be reported; experiment 4 excludes those files by policy.
    """
    arr = np.asarray(seq, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1, 3)
    elif arr.ndim == 2:
        if arr.shape[1] != BASE_DIM:
            raise ValueError(
                f"2-D input must have {BASE_DIM} columns, got {arr.shape[1]}")
        arr = arr.reshape(arr.shape[0], -1, 3)
    elif arr.ndim != 3 or arr.shape[1] != 21 or arr.shape[2] != 3:
        raise ValueError(f"expected (T, 21, 3) or (T, {BASE_DIM}), got {arr.shape}")
    return arr


def is_prenormalized(seq: np.ndarray) -> bool:
    """True when *seq* is a stored ``(T, 63)`` array, i.e. already normalized.

    A stored ``(T, 63)`` file has had the wrist subtracted and the palm scale
    divided out already (measured implied scale 0.99999, re-normalization moves
    it by <= 5.1e-05). Its absolute wrist position and true palm scale are
    therefore unrecoverable, which is why experiment 4 excludes it from every
    arm instead of zero-filling.
    """
    arr = np.asarray(seq)
    return arr.ndim == 2 and arr.shape[-1] == BASE_DIM


def wrist_trajectory_block(seq: np.ndarray) -> np.ndarray:
    """Return the 6-dim clip-relative wrist-trajectory descriptor.

    Parameters
    ----------
    seq : np.ndarray
        Raw landmark array, ``(T, 21, 3)`` or ``(T, 63)``.

    Returns
    -------
    np.ndarray
        Shape ``(6,)`` float32, ordered as :data:`BLOCK_NAMES`.

    Notes
    -----
    The wrist path is ``pts[:, 0, :2]`` — landmark 0 in the image-normalized
    ``x, y`` plane. It is centred on its own mean before any component is taken,
    so a clip recorded with the signer anywhere in frame and a clip recorded
    with the signer elsewhere in frame produce comparable values. Components are
    in image-normalized units, where 1.0 is one full frame width or height.
    """
    pts = as_landmark_frames(seq)
    wrist = pts[:, 0, :2].astype(np.float64)
    if wrist.shape[0] == 0:
        return np.zeros(BLOCK_DIM, dtype=np.float32)

    centred = wrist - wrist.mean(axis=0, keepdims=True)
    start = centred[0]
    end = centred[-1]
    if wrist.shape[0] > 1:
        path_length = float(np.linalg.norm(np.diff(wrist, axis=0), axis=1).sum())
    else:
        path_length = 0.0
    extent = wrist.max(axis=0) - wrist.min(axis=0)
    bbox_diagonal = float(np.linalg.norm(extent))

    block = np.array([
        start[0], start[1],
        end[0] - start[0], end[1] - start[1],
        path_length, bbox_diagonal,
    ], dtype=np.float64)
    return block.astype(np.float32)


def content_digest(seq: np.ndarray) -> bytes:
    """SHA-256 of the sample's own landmark bytes.

    Deliberately independent of the filename, which in this dataset embeds the
    class index.
    """
    arr = np.ascontiguousarray(np.asarray(seq, dtype=np.float32))
    return hashlib.sha256(arr.tobytes()).digest()


def compute_placebo_calibration(blocks) -> dict:
    """Per-dimension mean/std of the real trajectory block over train only.

    ``blocks`` must be the trajectory blocks of the **training** split, in the
    canonical file order. No label is an argument, so this cannot leak one.

    Dimensions with (near-)zero spread fall back to a unit standard deviation so
    the placebo is never a constant column.
    """
    arr = np.asarray(blocks, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != BLOCK_DIM:
        raise ValueError(f"expected (N, {BLOCK_DIM}) blocks, got {arr.shape}")
    if arr.shape[0] < 1:
        raise ValueError("cannot calibrate a placebo from zero blocks")
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    std = np.where(std < MIN_SIGMA, 1.0, std)
    return {
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "n_train_blocks": int(arr.shape[0]),
        "fitted_on": "train split only, official-only, label-free",
        "seed_source": "sha256 of the sample's float32 landmark bytes",
        "filename_used_as_seed": False,
        "filename_rejected_because": (
            "MS-ASL record ids embed the class index as c{label:03d}, so a "
            "filename-derived seed would leak the label"),
        "block_names": list(BLOCK_NAMES),
    }


def placebo_block(seq: np.ndarray, calibration: dict) -> np.ndarray:
    """Return the deterministic, label-blind 6-dim placebo block.

    Deterministic per sample: the same array always yields the same block, in
    this process and any other. Independent per sample: two arrays with
    different bytes get independent draws, and two byte-identical arrays get the
    same draw.
    """
    mean = np.asarray(calibration["mean"], dtype=np.float64)
    std = np.asarray(calibration["std"], dtype=np.float64)
    if mean.shape != (BLOCK_DIM,) or std.shape != (BLOCK_DIM,):
        raise ValueError("placebo calibration must hold 6 mean and 6 std values")
    seed = int.from_bytes(content_digest(seq)[:8], "little")
    rng = np.random.default_rng(seed)
    draw = rng.standard_normal(BLOCK_DIM)
    return (mean + std * draw).astype(np.float32)


def build_frame_block(seq: np.ndarray, arm: str, calibration: dict | None) -> np.ndarray:
    """Return the ``(T, BLOCK_DIM)`` per-frame block for *arm*, or ``None`` for A0."""
    if arm == "A0":
        return None
    if arm == "A1":
        block = wrist_trajectory_block(seq)
    elif arm == "A2":
        if calibration is None:
            raise ValueError("arm A2 requires a placebo calibration")
        block = placebo_block(seq, calibration)
    else:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    return np.repeat(block[None, :], seq.shape[0] if seq.ndim else 1, axis=0)
