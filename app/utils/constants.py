"""Shared constants: MediaPipe landmark indices and feature dimensions."""

# MediaPipe Hands landmark indices (21 points per hand)
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

NUM_LANDMARKS = 21
FEATURE_DIM = NUM_LANDMARKS * 3  # 63 features per hand (x, y, z)

# --------------------------------------------------------------------------- #
# V4 two-hand feature representation                                           #
# [left_norm(63), right_norm(63), left_delta(63), right_delta(63)] = 252      #
# --------------------------------------------------------------------------- #
FEATURE_DIM_V4 = 252
NUM_HANDS_V4 = 2
HAND_FEATURES = 63          # 21 landmarks × 3 (x, y, z)

# Standard 21-point hand skeleton edges (same as legacy HAND_CONNECTIONS)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                  # palm base
]

# Rule engine supported signs (letters / digits / gestures)
RULE_LETTERS = [
    "A", "B", "D", "F", "G", "H", "I", "K", "L",
    "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W",
    "X", "Y",
]
RULE_NUMBERS = [str(d) for d in range(10)]
RULE_EXTRA = ["THUMBS UP", "I LOVE YOU"]
RULE_ALL = RULE_LETTERS + RULE_NUMBERS + RULE_EXTRA

# Mode identifiers
MODE_LETTERS = "LETTERS"
MODE_NUMBERS = "NUMBERS"

# Handedness
HAND_RIGHT = "Right"
HAND_LEFT = "Left"
