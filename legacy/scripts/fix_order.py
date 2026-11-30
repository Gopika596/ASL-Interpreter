"""Fix branch ordering in classify_rule for H/K and D/1."""
import os

GS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                  "src", "gestures.py")

with open(GS) as f:
    c = f.read()

# Fix 1: In two-finger block, move K check AFTER R/H/U/V
old_two = '''        if t and g.higher(pts[THUMB_TIP], pts[MIDDLE_PIP]) > 0.0:
            return "K"
        if g.im_crossed(): return "R"
        if abs(raised) < 0.35: return "H"
        if im_gap < 0.45: return "U"
        return "V"'''
new_two = '''        if g.im_crossed(): return "R"
        if abs(raised) < 0.35: return "H"
        if im_gap < 0.45: return "U"
        return "V"'''
c = c.replace(old_two, new_two)

# Fix 2: In index-only block, check NUMBERS before t-branch
old_idx = '''    if i and not m and not r and not p:
        if t:
            span_x = abs(float(pts[8][0] - pts[0][0]))
            if raised < -0.30: return "Q"
            if span_x >= abs(raised) * 0.8 and pin_i > 0.30: return "G"
            return "L"
        if mode == "NUMBERS": return "1"
        if 0.72 < chain_i < 1.05: return "X"
        return "D"'''
new_idx = '''    if i and not m and not r and not p:
        if mode == "NUMBERS": return "1"
        if 0.72 < chain_i < 1.05: return "X"
        if t:
            span_x = abs(float(pts[8][0] - pts[0][0]))
            if raised < -0.30: return "Q"
            if span_x >= abs(raised) * 0.8 and pin_i > 0.30: return "G"
            return "L"
        return "D"'''
c = c.replace(old_idx, new_idx)

with open(GS, "w") as f:
    f.write(c)
print("fixed branch ordering")