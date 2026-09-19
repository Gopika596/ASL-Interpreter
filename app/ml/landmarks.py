"""Hand landmark detection using MediaPipe Tasks (HandLandmarker).

MediaPipe 1.x replaced the legacy ``mp.solutions.hands`` API with the
Tasks API, which needs the ``hand_landmarker.task`` model file.

The model file ships inside ``app/ml/`` so the package is self-contained.
If it is missing, :class:`HandTracker` prints a helpful download URL.
"""
from __future__ import annotations

import os

import cv2
import mediapipe as mp
import numpy as np

from app.core.config import HAND_LANDMARKER_TASK
from app.utils.constants import HAND_CONNECTIONS

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


class HandTracker:
    """Detects one hand and returns its 21 (x,y,z) normalized landmarks."""

    def __init__(self, max_hands=1, det_conf=0.6, track_conf=0.5):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        if not os.path.exists(HAND_LANDMARKER_TASK):
            raise RuntimeError(
                f"Hand landmark model not found: {HAND_LANDMARKER_TASK}\n"
                "Download it once with:\n"
                f'  curl.exe -L -o app/ml/hand_landmarker.task "{_MODEL_URL}"'
            )

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=HAND_LANDMARKER_TASK
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=det_conf,
            min_hand_presence_confidence=track_conf,
            min_tracking_confidence=track_conf,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self._ts_ms = 0

    def _next_timestamp(self):
        """VIDEO mode requires strictly increasing timestamps (ms)."""
        self._ts_ms += 33  # ~30 fps spacing
        return self._ts_ms

    def process(self, frame_bgr):
        """Run detection on a BGR frame.

        Returns:
            lms: np.ndarray shape (21, 3) normalized x,y,z, or None.
            result: raw HandLandmarkerResult (used for drawing).
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect_for_video(
            image, self._next_timestamp()
        )

        lms = None
        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            lms = np.array([[p.x, p.y, p.z] for p in hand], dtype=np.float32)
        return lms, result

    def process_two_hands(self, frame_bgr):
        """Run detection and return landmarks keyed by handedness."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect_for_video(
            image, self._next_timestamp()
        )

        hands = {"left": None, "right": None}
        for index, hand_landmarks in enumerate(result.hand_landmarks or []):
            handedness = result.handedness[index][0].category_name
            key = handedness.lower()
            if key in hands:
                hands[key] = np.array(
                    [[p.x, p.y, p.z] for p in hand_landmarks],
                    dtype=np.float32,
                )
        return hands

    def draw(self, frame_bgr, result):
        """Draw the hand skeleton (connections + joints) on the frame."""
        if not getattr(result, "hand_landmarks", None):
            return
        h, w = frame_bgr.shape[:2]
        pts = [
            (int(p.x * w), int(p.y * h)) for p in result.hand_landmarks[0]
        ]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame_bgr, pts[a], pts[b], (102, 178, 255), 2)
        for x, y in pts:
            cv2.circle(frame_bgr, (x, y), 4, (242, 205, 88), -1)

    def close(self):
        self.detector.close()
