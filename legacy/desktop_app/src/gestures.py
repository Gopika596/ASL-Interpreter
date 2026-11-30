"""Gesture logic: landmark normalization, rule-based classifier, prediction smoothing.

The classifier supports two recognition modes because several ASL handshapes
are shared between letters and digits (V/2, F/9, ...):
    mode="LETTERS" -> full alphabet A-Z (J and Z are motion signs)
    mode="NUMBERS" -> digits 0-9
plus common gestures (THUMBS UP, I LOVE YOU) in both.
"""
from collections import Counter, deque

import numpy as np

# MediaPipe Hands landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

NUM_LANDMARKS = 21
FEATURE_DIM = NUM_LANDMARKS * 3  # 63 features per hand


def normalize_landmarks(pts):
    """Translation- and scale-invariant features (wrist origin, palm scale)."""
    pts = pts.astype(np.float32)
    scale = np.linalg.norm(pts[MIDDLE_MCP] - pts[WRIST]) + 1e-6
    norm = (pts - pts[WRIST]) / scale
    return norm.flatten()


class HandGeometry:
    """Convenience view over one normalized (21,3) hand."""

    def __init__(self, pts21):
        self.p = pts21
        # +1 when this hand's fingers point toward +y (fixtures),
        # -1 for real camera frames (fingers point toward -y).
        self.up = float(np.sign(self.p[MIDDLE_MCP][1] - self.p[WRIST][1])) or 1.0

    def higher(self, a, b):
        """How much point `a` is closer to the fingertip direction than `b`
        (orientation-independent, in palm units)."""
        return self.up * (a[1] - b[1])

    @staticmethod
    def d(a, b):
        return float(np.linalg.norm(a - b))

    def finger_extended(self, mcp, pip, dip, tip):
        """Chain-length based extension test.

        Straight/open fingers have long joint chains (>1.0 palm units) and
        the tip recedes away from the wrist relative to the pip. Curled,
        hooked, or pinched fingers have short chains.
        """
        wr = self.p[WRIST]
        chain = (self.d(self.p[mcp], self.p[pip])
                 + self.d(self.p[pip], self.p[dip])
                 + self.d(self.p[dip], self.p[tip]))
        if chain < 1.0:
            return False
        return self.d(self.p[tip], wr) > self.d(self.p[pip], wr) * 0.9

    @property
    def thumb_straight(self):
        u = self.p[THUMB_IP] - self.p[THUMB_CMC]
        v = self.p[THUMB_TIP] - self.p[THUMB_IP]
        denom = (np.linalg.norm(u) * np.linalg.norm(v)) + 1e-6
        return float(np.dot(u, v) / denom) > 0.75

    def thumb_extended(self, finger_count, middle_ext):
        """Thumb out = straight AND clear of the palm/fingers."""
        if not self.thumb_straight:
            return False
        tt = self.p[THUMB_TIP]
        m_pip = self.p[MIDDLE_PIP]
        i_tip = self.p[INDEX_TIP]
        if middle_ext and self.d(tt, m_pip) > 0.55:       # away from knuckles
            return True
        if finger_count <= 2:                             # L/G/Y/Q shapes
            if (tt[0] < float(self.p[PINKY_PIP][0]) - 0.05 or
                    tt[0] > float(self.p[INDEX_PIP][0]) + 0.05):
                return True
        # riding between index/middle tips (K shape), index fully up
        span_lo = min(float(i_tip[0]), float(m_pip[0]))
        span_hi = max(float(i_tip[0]), float(m_pip[0]))
        idx_chain = (self.d(self.p[INDEX_MCP], self.p[INDEX_PIP])
                     + self.d(self.p[INDEX_PIP], self.p[INDEX_DIP])
                     + self.d(self.p[INDEX_DIP], self.p[INDEX_TIP]))
        if (span_lo <= tt[0] <= span_hi and self.higher(tt, m_pip) > 0.05
                and idx_chain >= 1.2):
            return True
        return False

    def states(self):
        """((i, m, r, p) finger booleans, thumb_extended)"""
        fingers = (
            self.finger_extended(INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
            self.finger_extended(MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP,
                                 MIDDLE_TIP),
            self.finger_extended(RING_MCP, RING_PIP, RING_DIP, RING_TIP),
            self.finger_extended(PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
        )
        return fingers, self.thumb_extended(int(sum(fingers)),
                                            fingers[1])

    # ---- reusable measurements -------------------------------------------
    def pinch(self, tip_a=INDEX_TIP, tip_b=THUMB_TIP):
        return self.d(self.p[tip_a], self.p[tip_b])

    def im_spread(self):
        return self.d(self.p[INDEX_TIP], self.p[MIDDLE_TIP])

    def im_crossed(self):
        """R: middle tip crosses to the index side of the index tip."""
        return (self.p[MIDDLE_TIP][0] - self.p[INDEX_TIP][0]) * \
               (self.p[MIDDLE_MCP][0] - self.p[INDEX_MCP][0]) < 0

    def index_raised(self):
        """Positive when the index tip is well above its MCP (image y-down)."""
        return self.p[INDEX_MCP][1] - self.p[INDEX_TIP][1]

    def thumb_zone(self):
        """Where is the folded/neutral thumb? One of:
        'beside'   sticking out beside the fist (A / raw 4)
        'up'       raised clearly above the knuckle row (THUMBS UP)
        'across'   laid flat over the fingers, position ambiguous (S/B)
        'T'/'N'/'M' tucked into the gap between those fingers
        'low'      folded low against the palm heel (E)
        """
        tt = self.p[THUMB_TIP]
        i_pip, m_pip = self.p[INDEX_PIP], self.p[MIDDLE_PIP]
        r_pip, p_pip = self.p[RING_PIP], self.p[PINKY_PIP]

        span_hi = max(float(i_pip[0]), float(m_pip[0]))
        span_lo = min(float(r_pip[0]), float(p_pip[0]))
        min_pip_y = min(float(i_pip[1]), float(m_pip[1]),
                        float(r_pip[1]), float(p_pip[1]))

        if self.higher(tt, i_pip) > 0.45:           # well above knuckles
            return "up"
        if tt[0] > span_hi + 0.05 or tt[0] < span_lo - 0.05:
            return "beside"                          # outside the hand

        in_T = min(i_pip[0], m_pip[0]) <= tt[0] <= max(i_pip[0], m_pip[0])
        in_N = min(m_pip[0], r_pip[0]) <= tt[0] <= max(m_pip[0], r_pip[0])
        in_M = min(r_pip[0], p_pip[0]) <= tt[0] <= max(r_pip[0], p_pip[0])
        above_row = self.higher(tt, [0, min_pip_y, 0]) > 0

        if in_T:
            return "T" if not above_row else "S"
        if in_N:
            return "N"
        if in_M:
            return "M"
        return "across"


def _thumb_extended(pts):
    u = pts[THUMB_IP] - pts[THUMB_CMC]
    v = pts[THUMB_TIP] - pts[THUMB_IP]
    denom = (np.linalg.norm(u) * np.linalg.norm(v)) + 1e-6
    return float(np.dot(u, v) / denom) > 0.75


def _finger_extended(pts, tip, pip):
    return np.linalg.norm(pts[tip] - pts[WRIST]) > np.linalg.norm(
        pts[pip] - pts[WRIST]
    ) * 1.15


def classify_rule(features, mode="LETTERS"):
    """Complete ASL classifier covering all static letters and digits.

    LETTERS: A-Z (J and Z are motion signs). NUMBERS: 0-9.
    Gestures: THUMBS UP, I LOVE YOU.
    """
    pts = np.asarray(features, dtype=np.float32)
    if pts.ndim == 1:
        pts = pts.reshape(NUM_LANDMARKS, 3)
    g = HandGeometry(pts)
    def d(a, b):
        return float(np.linalg.norm(a - b))
    (i, m, r, p), t = g.states()
    pin_i = d(pts[INDEX_TIP], pts[THUMB_TIP])
    pin_m = d(pts[MIDDLE_TIP], pts[THUMB_TIP])
    pin_r = d(pts[RING_TIP], pts[THUMB_TIP])
    pin_p = d(pts[PINKY_TIP], pts[THUMB_TIP])
    far = max(pin_m, pin_r, pin_p)
    im_gap = d(pts[INDEX_TIP], pts[MIDDLE_TIP])
    raised = g.higher(pts[INDEX_TIP], pts[INDEX_MCP])
    chain_i = (d(pts[5], pts[6]) + d(pts[6], pts[7]) + d(pts[7], pts[8]))

    # F/9
    if pin_i < 0.35 and m and r and p:
        return "F" if mode == "LETTERS" else "9"
    # 6/7/8
    if pin_p < 0.35 and i and m and r:
        return "6"
    if pin_r < 0.35 and i and m and p:
        return "7"
    if pin_m < 0.35 and i and r and p:
        return "8"
    # I LOVE YOU
    if t and i and p and not m and not r:
        return "I LOVE YOU"
    # W
    if i and m and r and not p:
        return "W"
    # two-finger
    if i and m and not r and not p:
        if mode == "NUMBERS":
            if t: return "3"
            return "2" if im_gap >= 0.45 else None
        if g.im_crossed(): return "R"
        if abs(raised) < 0.35: return "H"
        if im_gap < 0.45: return "U"
        return "V"
    # four fingers
    if i and m and r and p:
        if mode == "NUMBERS": return "5" if t else "4"
        if not t: return "B"
        return "5"
    # index only
    if i and not m and not r and not p:
        if mode == "NUMBERS": return "1"
        if 0.72 < chain_i < 1.05: return "X"
        if t:
            span_x = abs(float(pts[8][0] - pts[0][0]))
            if raised < -0.30: return "Q"
            if span_x >= abs(raised) * 0.8 and pin_i > 0.30: return "G"
            return "L"
        return "D"
    # pinky only
    if p and not i and not m and not r:
        return "Y" if t else "I"
    # thumb only
    if t and not i and not m and not r and not p:
        if g.higher(pts[THUMB_TIP], pts[INDEX_MCP]) > 0.35:
            return "THUMBS UP"
        return "A"
    # no fingers extended
    tt_x = float(pts[4][0])
    i_px = float(pts[5][0])
    m_px = float(pts[9][0])
    r_px = float(pts[13][0])
    p_px = float(pts[17][0])
    lo_span = min(r_px, p_px) - 0.10
    hi_span = max(i_px, m_px) + 0.10
    if mode == "NUMBERS":
        if pin_i < 0.40 and far < 1.20: return "0"
        return None
    if pin_i < 0.40 and far < 1.20: return "O"
    if 0.60 < pin_i < 1.30 and far > 0.50: return "C"
    if pin_i < 0.70 and far < 1.00 and g.higher(pts[THUMB_TIP], pts[INDEX_MCP]) < -0.15: return "E"
    if tt_x > hi_span or tt_x < lo_span: return "A"
    if m_px <= tt_x <= i_px: return "T"
    if r_px <= tt_x <= m_px: return "N"
    if p_px <= tt_x <= r_px: return "M"
    return "S"


class GestureStabilizer:
    """Commits a prediction only after it stays stable across several frames.

    This removes jitter so holding a pose types exactly one letter/word.
    """

    def __init__(self, window=8, votes=6, cooldown=12):
        self.window = window
        self.votes = votes
        self.cooldown_max = cooldown
        self.buf = deque(maxlen=window)
        self.cooldown = 0

    def update(self, label):
        """Feed the current frame's label; returns a committed label or None."""
        if self.cooldown > 0:
            self.cooldown -= 1
            return None
        self.buf.append(label)
        if len(self.buf) == self.window:
            common, count = Counter(self.buf).most_common(1)[0]
            if count >= self.votes:
                self.buf.clear()
                self.cooldown = self.cooldown_max
                return common
        return None

    def clear(self):
        self.buf.clear()


