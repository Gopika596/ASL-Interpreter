"""Print full classifier internals for failing fixtures."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.gestures import HandGeometry, classify_rule  # noqa: E402
import test_alphabet as ta  # noqa: E402

"""Authoritative runtime inspection of the classifier."""
import inspect
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import src.gestures as gz  # noqa: E402
import test_alphabet as ta  # noqa: E402

src = inspect.getsource(gz.classify_rule)
print("=== runtime source: four-finger + THUMBS sections ===")
keep = False
for line in src.splitlines():
    if "four-finger" in line:
        keep = True
    if "THUMBS UP" in line or "nearest" in line or 'return "B"' in line:
        print(line)
    if "thumb + index" in line:
        keep = False
    if keep:
        print(line)

print("")
print("=== live values ===")
for key in ("A", "B"):
    fix = ta.FIXTURES_LETTERS[key]
    g = gz.HandGeometry(fix)
    (i, m, r, p), t = g.states()
    d_m_pip = g.d(g.p[12], g.p[4])
    pip_dists = [round(g.d(g.p[4], g.p[x]), 3) for x in (5, 9, 13, 17)]
    got = gz.classify_rule(fix.flatten(), mode="LETTERS")
    print(f"{key}: t={t} fingers={(i, m, r, p)} d_tt_m_pip={d_m_pip:.3f} "
          f"pip_dists={pip_dists} -> {got}")


for key in CASES:
    fix = (ta.FIXTURES_LETTERS.get(key) if key in ta.FIXTURES_LETTERS
           else ta.FIXTURES_NUMBERS[key])
    mode = ("LETTERS" if key in ta.FIXTURES_LETTERS else "NUMBERS")
    g = HandGeometry(fix)
    (i, m, r, p), t = g.states()
    zone = g.thumb_zone()
    raised = g.higher(g.p[8], g.p[5])
    above = g.higher(g.p[8], g.p[4])
    chains = []
    for base in (5, 9, 13, 17):
        c = (g.d(g.p[base], g.p[base + 1]) + g.d(g.p[base + 1], g.p[base + 2])
             + g.d(g.p[base + 2], g.p[base + 3]))
        chains.append(round(c, 2))
    got = classify_rule(fix.flatten(), mode=mode)
    print(f"{key:>2} mode={mode:<7} t={t} i={i} m={m} r={r} p={p} "
          f"zone={zone:<7} raised={raised:+.2f} thumb_vs_itip={above:+.2f} "
          f"chains={chains} pinches="
          f"{tuple(round(g.pinch(x), 2) for x in (8, 12, 16, 20))} -> {got}")
