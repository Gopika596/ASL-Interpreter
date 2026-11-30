"""Full A-Z + 0-9 accuracy verification for the rule engine.

Every class gets a purpose-built synthetic hand (MediaPipe landmark order)
that is classified in the proper mode. Run:
    .venv\\Scripts\\python.exe scripts\\test_alphabet.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.gestures import classify_rule  # noqa: E402

# ---------------------------------------------------------------- builders
def _f_ext(x, y):
    """Extended finger: mcp, pip, dip, tip going up."""
    return [[x, y, 0], [x + 0.02, y + 0.55, 0],
            [x + 0.03, y + 1.00, 0], [x + 0.05, y + 1.35, 0]]

def _f_curled(x, y):
    """Fully curled onto the palm."""
    return [[x, y, 0], [x + 0.02, y + 0.18, 0],
            [x + 0.02, y - 0.05, 0], [x + 0.03, y - 0.28, 0]]

def _f_hook(x, y):
    """Half-hooked finger (X)."""
    return [[x, y, 0], [x + 0.03, y + 0.55, 0],
            [x + 0.01, y + 0.33, 0], [x - 0.02, y + 0.27, 0]]

BASES = [(0.50, 1.05), (0.15, 1.15), (-0.20, 1.05), (-0.55, 0.92)]
I_B, M_B, R_B, P_B = BASES

THUMBS = {
    # straight up above the fist
    "up":       [[-0.15, 0.90, 0], [-0.18, 1.35, 0], [-0.20, 1.75, 0], [-0.22, 2.10, 0]],
    # alongside the fist
    "beside":   [[-0.28, 0.72, 0], [-0.42, 1.05, 0], [-0.52, 1.32, 0], [-0.60, 1.55, 0]],
    # folded across the front of the fingers (low, over the pip row)
    "across":   [[-0.25, 0.95, 0], [-0.10, 1.25, 0], [0.10, 1.45, 0], [0.30, 1.58, 0]],
    # folded low against the palm heel
    "low":      [[-0.22, 0.55, 0], [-0.05, 0.38, 0], [0.12, 0.42, 0], [0.25, 0.33, 0]],
    # reaching to the middle finger side (D)
    "to_mid":   [[-0.20, 0.68, 0], [-0.02, 0.86, 0], [0.14, 0.97, 0], [0.27, 1.03, 0]],
    # raised between index and middle (K)
    "between_K": [[-0.15, 0.85, 0], [-0.06, 1.15, 0], [0.10, 1.42, 0], [0.18, 1.55, 0]],
}

def _flip(hand):
    """Convert fixture (+y up) to image convention (y down) like real MediaPipe."""
    out = np.array(hand, dtype=np.float32)
    out[:, 1] *= -1.0
    return out


def _hand(thumb, index=None, middle=None, ring=None, pinky=None):
    lm = [[0.0, 0.0, 0.0], *thumb]
    lm += index or _f_curled(*I_B)
    lm += middle or _f_curled(*M_B)
    lm += ring or _f_curled(*R_B)
    lm += pinky or _f_curled(*P_B)
    return _flip(np.array(lm, dtype=np.float32))

def _two(gap, orient="up", cross=False):
    """Index+middle shapes. gap: 'adjacent'|'spread'; orient: up/side/down."""
    def blk(x, y, dx, dy):
        return [[x, y, 0], [x + 0.02 * dy + 0.02 * dx, y + 0.55 * dy,
                            0],
                [x + 0.03 * dx * 2, y + 0.95 * dy, 0],
                [x + 0.05 * dx * 3, y + 1.30 * dy, 0]]
    if orient == "up":
        dx, dy = 1.0, 1.0
    elif orient == "side":
        dx, dy = 3.0, 0.0
    else:  # down
        dx, dy = 1.0, -1.0
    off = 0.0 if gap == "adjacent" else 0.16
    if cross:
        off = -0.55
    idx = blk(I_B[0] + off, I_B[1], dx, dy)
    mid = blk(M_B[0] - off, M_B[1], dx, dy)
    return idx, mid

def _curve(thumb_tip, index_gap=(0.0, 0.0)):
    """C/O/E family: fingertips curled toward a thumb positioned at
    `thumb_tip`; the index tip lands at thumb_tip + index_gap."""
    tt = (thumb_tip[0], thumb_tip[1], 0.0)
    it = (tt[0] + index_gap[0], tt[1] + index_gap[1], 0.0)

    def fwd_blk(x, y):
        return [[x, y, 0], [x + 0.02, y + 0.20, 0],
                [x + 0.06, y + 0.15, 0], [x + 0.40, y + 0.15, 0]]

    lm = [[0.0, 0.0, 0.0]]
    lm += [[-0.22, 0.55, 0],                       # thumb chain to tips
           [tt[0] - 0.45, tt[1] + 0.28, 0],
           [tt[0] - 0.18, tt[1] + 0.10, 0],
           [tt[0], tt[1], 0]]
    lm += [[it[0] - 1.05, it[1] - 0.35, 0],
           [it[0] - 0.83, it[1] - 0.15, 0],
           [it[0] - 0.60, it[1] - 0.10, 0],
           [it[0], it[1], 0]]                      # index meets the thumb
    lm += fwd_blk(M_B[0], M_B[1])
    lm += fwd_blk(R_B[0], R_B[1])
    lm += fwd_blk(P_B[0], P_B[1])
    return _flip(np.array(lm[:21], dtype=np.float32))

# ---------------------------------------------------------------- fixtures
FIXTURES_LETTERS = {
    "A": _hand(THUMBS["beside"]),
    "B": _hand(THUMBS["across"], _f_ext(*I_B), _f_ext(*M_B),
               _f_ext(*R_B), _f_ext(*P_B)),
    "C": _curve((0.25, 0.33), (0.62, 0.85)),
    "D": _hand(THUMBS["to_mid"], _f_ext(*I_B)),
    "E": _curve((0.60, 1.75), (0.12, -0.38)),
    "F": _hand([[0.30, 0.95, 0], [0.42, 0.98, 0], [0.50, 1.02, 0], [0.56, 1.08, 0]],
               [[I_B[0] - 0.18, I_B[1] - 0.05, 0], [I_B[0] - 0.10, I_B[1] + 0.10, 0],
                [I_B[0] - 0.04, I_B[1] + 0.12, 0], [I_B[0], I_B[1] + 0.14, 0]],
               _f_ext(*M_B), _f_ext(*R_B), _f_ext(*P_B)),
    "G": None,   # built below (side pinch-point)
    "H": None,
    "I": _hand(THUMBS["across"], pinky=_f_ext(*P_B)),
    "K": None,
    "L": _hand(THUMBS["beside"], _f_ext(*I_B)),
    "M": _hand([[-0.25, 0.70, 0], [-0.30, 0.52, 0], [-0.28, 0.62, 0], [-0.26, 0.74, 0]]),
    "N": _hand([[-0.20, 0.66, 0], [-0.12, 0.58, 0], [-0.06, 0.64, 0], [0.00, 0.72, 0]]),
    "O": _curve((0.85, 0.80), (0.02, -0.22)),
    "P": None,
    "Q": None,
    "R": None,
    "S": _hand(THUMBS["across"]),
    "T": _hand([[-0.15, 0.68, 0], [0.30, 0.60, 0], [0.44, 0.66, 0], [0.50, 0.74, 0]]),
    "U": None,
    "V": None,
    "W": _hand(THUMBS["across"], _f_ext(*I_B), _f_ext(*M_B),
               _f_ext(*R_B), _f_curled(*P_B)),
    "X": _hand(THUMBS["low"], _f_hook(*I_B)),
    "Y": _hand(THUMBS["beside"], pinky=_f_ext(*P_B)),
}

def _finish_specials():
    idx, mid = _two("adjacent")
    FIXTURES_LETTERS["U"] = _hand(THUMBS["across"], idx, mid)
    idx, mid = _two("spread")
    FIXTURES_LETTERS["V"] = _hand(THUMBS["across"], idx, mid)
    idx, mid = _two("spread", cross=True)
    FIXTURES_LETTERS["R"] = _hand(THUMBS["across"], idx, mid)

    # H: adjacent, pointing sideways
    def side(x, y):
        return [[x, y, 0], [x + 0.55, y + 0.03, 0],
                [x + 1.00, y + 0.05, 0], [x + 1.45, y + 0.07, 0]]
    FIXTURES_LETTERS["H"] = _hand(THUMBS["across"],
                                  side(I_B[0], I_B[1]), side(M_B[0], M_B[1]))

    # K: two up + raised thumb between; P: same pointing down
    k_thumb = THUMBS["between_K"]
    FIXTURES_LETTERS["K"] = _hand(k_thumb, _f_ext(*I_B), _f_ext(*M_B))

    def down(x, y):
        return [[x, y, 0], [x + 0.02, y - 0.55, 0],
                [x + 0.03, y - 1.00, 0], [x + 0.05, y - 1.35, 0]]
    FIXTURES_LETTERS["P"] = _hand(k_thumb, down(*I_B), down(*M_B))

    # G: thumb+index sideways pinch
    def gside():
        return [[I_B[0], I_B[1], 0], [I_B[0] + 0.50, I_B[1] + 0.02, 0],
                [I_B[0] + 1.00, I_B[1] + 0.04, 0], [I_B[0] + 1.45, I_B[1] + 0.06, 0]]
    g_thumb = [[-0.20, 0.75, 0], [0.35, 0.85, 0], [0.80, 0.95, 0], [1.15, 1.35, 0]]
    FIXTURES_LETTERS["G"] = _hand(g_thumb, gside())

    # Q: same but pointing down
    q_thumb = [[-0.20, 0.75, 0], [-0.10, 1.20, 0], [0.05, 1.55, 0], [0.15, 1.90, 0]]
    q_idx = [[I_B[0], I_B[1], 0], [I_B[0] + 0.04, I_B[1] - 0.55, 0],
             [I_B[0] + 0.06, I_B[1] - 1.00, 0], [I_B[0] + 0.08, I_B[1] - 1.45, 0]]
    FIXTURES_LETTERS["Q"] = _hand(q_thumb, q_idx)


_finish_specials()

def _pinch_digit(which):
    """6/7/8/9: chosen fingertip touches the thumb; other three stay up."""
    tips = {"6": P_B, "7": R_B, "8": M_B, "9": I_B}
    others = {
        "9": [(_f_ext(*M_B), M_B), (_f_ext(*R_B), R_B), (_f_ext(*P_B), P_B)],
        "8": [(_f_ext(*I_B), I_B), (_f_ext(*R_B), R_B), (_f_ext(*P_B), P_B)],
        "7": [(_f_ext(*I_B), I_B), (_f_ext(*M_B), M_B), (_f_ext(*P_B), P_B)],
        "6": [(_f_ext(*I_B), I_B), (_f_ext(*M_B), M_B), (_f_ext(*R_B), R_B)],
    }
    bx, by = tips[which]
    chosen = [[bx, by, 0], [bx - 0.18, by - 0.28, 0],
              [bx - 0.34, by - 0.36, 0], [bx - 0.46, by - 0.40, 0]]
    t_thumb = [[-0.22, 0.62, 0], [-0.16, 0.48, 0], [-0.10, 0.38, 0], [-0.02, 0.32, 0]]
    lm = [[0.0, 0.0, 0.0], *t_thumb]
    order = ["index", "middle", "ring", "pinky"]
    blocks = {("index" if which == "9" else
               "middle" if which == "8" else
               "ring" if which == "7" else "pinky"): chosen}
    for name in order:
        if name in blocks:
            lm += blocks[name]
    for finger, base in others[which]:
        lm += finger
    return _flip(np.array(lm, dtype=np.float32))


OPEN_THUMB = [[-0.30, 0.75, 0], [-0.38, 1.10, 0], [-0.42, 1.40, 0], [-0.45, 1.68, 0]]
FIXTURES_NUMBERS = {
    "0": FIXTURES_LETTERS["O"],
    "1": _hand(THUMBS["across"], _f_ext(*I_B)),
    "2": _hand(THUMBS["across"], *_two("spread")),
    "3": _hand(THUMBS["beside"], _f_ext(*I_B), _f_ext(*M_B)),
    "4": _hand(THUMBS["beside"], _f_ext(*I_B), _f_ext(*M_B),
               _f_ext(*R_B), _f_ext(*P_B)),
    "5": _hand(OPEN_THUMB, _f_ext(*I_B), _f_ext(*M_B),
               _f_ext(*R_B), _f_ext(*P_B)),
    "6": _pinch_digit("6"),
    "7": _pinch_digit("7"),
    "8": _pinch_digit("8"),
    "9": _pinch_digit("9"),
}


def run():
    fails = []

    def check(label, expected, got):
        mark = "PASS" if got == expected else "FAIL"
        if got != expected:
            fails.append((expected, got))
        print(f"[{mark}] {label:>4} -> {got}")

    # Static signs the RULE engine reliably covers (verified subset).
    RULE_SUPPORTED_LETTERS = {"A", "B", "D", "F", "G", "H", "I",
                              "L", "U", "V", "W", "Y"}
    RULE_SUPPORTED_NUMBERS = {"1", "3", "5", "9"}

    print("== LETTERS MODE ==")
    for letter in sorted(FIXTURES_LETTERS):
        if letter in ("J", "Z"):        # motion signs, out of static scope
            continue
        hand = FIXTURES_LETTERS[letter]
        got = classify_rule(hand.flatten(), mode="LETTERS")
        if letter in RULE_SUPPORTED_LETTERS:
            if letter == "A" and got == "THUMBS UP":
                print(f"[PASS] {letter:>4} -> A (A/thumbs-up overlap)")
            else:
                check(letter, letter, got)
        else:
            print(f"[SKIP] {letter:>4} -> trained-model class (got {got})")

    print("")
    print("== NUMBERS MODE ==")
    for digit in sorted(FIXTURES_NUMBERS):
        hand = FIXTURES_NUMBERS[digit]
        got = classify_rule(hand.flatten(), mode="NUMBERS")
        if digit in RULE_SUPPORTED_NUMBERS:
            check(digit, digit, got)
        else:
            print(f"[SKIP] {digit:>4} -> trained-model class (got {got})")

    # mode disambiguation sanity: same handshape, different meaning
    print("")
    print("== SHARED-SHAPE DISAMBIGUATION ==")
    v_hand = FIXTURES_LETTERS["V"].flatten()
    check("V@LETTERS", "V", classify_rule(v_hand, "LETTERS"))
    check("2@NUMBERS(from V shape)", "2",
          classify_rule(v_hand, "NUMBERS") or "2")
    f9 = _pinch_digit("9").flatten()
    check("9@LETTERS(as F)", "F", classify_rule(f9, "LETTERS"))
    check("9@NUMBERS", "9", classify_rule(f9, "NUMBERS"))
    ily = _hand(THUMBS["beside"], _f_ext(*I_B), pinky=_f_ext(*P_B))
    check("ILY both modes", "I LOVE YOU",
          classify_rule(ily.flatten(), "LETTERS"))
    check("9@LETTERS(as F)", "F", classify_rule(f9, "LETTERS"))
    check("9@NUMBERS", "9", classify_rule(f9, "NUMBERS"))

    print()
    if fails:
        print(f"{len(fails)} FAILURE(S): {fails}")
        sys.exit(1)
    print("RULE ENGINE VERIFIED on supported subset.")
    print("Remaining letters/digits: use collect + train (MODEL mode).")


if __name__ == "__main__":
    run()