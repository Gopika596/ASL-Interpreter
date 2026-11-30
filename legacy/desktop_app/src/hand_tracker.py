"""Hand landmark detection using MediaPipe Tasks (HandLandmarker).

MediaPipe 1.x replaced the legacy `mp.solutions.hands` API with the
Tasks API, which needs the `hand_landmarker.task` model file in `models/`.
"""
import os

import cv2
import mediapipe as mp
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(_ROOT, "models", "hand_landmarker.task")

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# Standard 21-point hand skeleton edges (same as legacy HAND_CONNECTIONS)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                  # palm base
]


class HandTracker:
    """Detects one hand and returns its 21 (x,y,z) normalized landmarks."""

    def __init__(self, max_hands=1, det_conf=0.6, track_conf=0.5):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        if not os.path.exists(MODEL_PATH):
            raise RuntimeError(
                f"Hand landmark model not found: {MODEL_PATH}\n"
                "Download it once with:\n"
                f'  curl.exe -L -o models\\hand_landmarker.task "{_MODEL_URL}"'
            )

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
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
        result = self.detector.detect_for_video(image, self._next_timestamp())

        lms = None
        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            lms = np.array([[p.x, p.y, p.z] for p in hand], dtype=np.float32)
        return lms, result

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