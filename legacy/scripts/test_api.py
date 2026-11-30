"""End-to-end API tests for the web server (server must be running).

Usage:
    .venv\\Scripts\\python.exe scripts/test_api.py

Verifies /api/status, /api/predict (open palm -> "5", fist -> "A"),
and invalid-payload handling.
"""
import json
import os
import sys
import urllib.request

import numpy as np

BASE = "http://127.0.0.1:5000"


def post(path, payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        BASE + path, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def get(path):
    with urllib.request.urlopen(BASE + path) as r:
        return r.status, json.loads(r.read())


def _up_finger(x, y):
    return [[x, y, 0], [x + 0.02, y + 0.65, 0],
            [x + 0.03, y + 1.10, 0], [x + 0.05, y + 1.55, 0]]


def _down_finger(x, y):
    return [[x, y, 0], [x + 0.02, y + 0.30, 0],
            [x - 0.03, y - 0.08, 0], [x - 0.06, y - 0.40, 0]]


THUMB_STRAIGHT = [[-0.25, 0.75, 0], [-0.45, 1.10, 0],
                  [-0.62, 1.45, 0], [-0.78, 1.72, 0]]
THUMB_FOLDED = [[-0.25, 0.72, 0], [-0.05, 0.45, 0],
                [0.20, 0.55, 0], [0.30, 0.28, 0]]
THUMB_UP_HIGH = [[-0.20, -0.50, 0], [-0.28, -1.00, 0],
                 [-0.33, -1.35, 0], [-0.36, -1.70, 0]]

FINGER_BASES = [(0.50, 1.05), (0.15, 1.15), (-0.20, 1.05), (-0.52, 0.92)]


def hand(thumb, states):
    """Build a 21-point hand: thumb block + per-finger up/down blocks."""
    lm = [[0.0, 0.0, 0.0], *thumb]
    for (x, y), up in zip(FINGER_BASES, states):
        lm += _up_finger(x, y) if up else _down_finger(x, y)
    return lm


def open_palm():
    return hand(THUMB_STRAIGHT, [True, True, True, True])


def fist():
    return hand(THUMB_FOLDED, [False, False, False, False])


def v_sign():
    return hand(THUMB_FOLDED, [True, True, False, False])


def w_sign():
    return hand(THUMB_FOLDED, [True, True, True, False])


def b_sign():
    return hand(THUMB_FOLDED, [True, True, True, True])


def i_sign():
    return hand(THUMB_FOLDED, [False, False, False, True])


def y_sign():
    return hand(THUMB_STRAIGHT, [False, False, False, True])


def thumbs_up():
    return hand(THUMB_UP_HIGH, [False, False, False, False])


def main():
    failures = 0

    def check(name, cond, detail=""):
        nonlocal failures
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {name} {detail}")
        if not cond:
            failures += 1

    st, body = get("/api/status")
    check("GET /api/status", st == 200 and "mode" in body, str(body))

    st, body = post("/api/predict", {"landmarks": open_palm()})
    check("open palm -> '5'", st == 200 and body.get("label") == "5", str(body))

    st, body = post("/api/predict", {"landmarks": fist()})
    check("fist -> 'A'", st == 200 and body.get("label") == "A", str(body))

    st, body = post("/api/predict", {"landmarks": [[1, 2, 3]]})
    check("invalid payload -> 400", st == 400, f"status={st}")

    st, body = post("/api/predict", {})
    check("missing field -> 400", st == 400, f"status={st}")

    # ---- word endpoint ----
    stw, bodyw = get("/api/status")
    if bodyw.get("word_mode") == "MODEL":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from make_demo_words import base_hand
        # raw (21,3) frames - server normalizes each frame itself
        seq = [base_hand().tolist()] * bodyw["seq_len"]
        stw, bodyw = post("/api/predict_word", {"sequence": seq})
        vocab = set(bodyw.get("words", [])) | {None}
        known = (stw == 200 and bodyw.get("label") in vocab)
        check("word endpoint classifies within vocab",
              stw == 200 and bodyw.get("label") in vocab,
              f"{bodyw} vocab={sorted(vocab - {None})}")
        bad = [[[[0, 0, 0]] * 21]] * config_len()
        stb, _ = post("/api/predict_word", {"sequence": bad[:-1]})
        check("word invalid length -> 400", stb == 400, f"status={stb}")
    else:
        stw, _ = post("/api/predict_word", {"sequence": []})
        check("no word model -> graceful", stw == 503, f"status={stw}")


def config_len():
    """SEQ_LEN placeholder kept simple: 30 frames."""
    return 30

    print()
    if failures:
        print(f"{failures} test(s) FAILED")
        sys.exit(1)
    print("All API tests passed.")


if __name__ == "__main__":
    main()