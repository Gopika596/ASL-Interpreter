"""Splice new_classify.txt into src/gestures.py replacing old classify_rule."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GS = os.path.join(ROOT, "src", "gestures.py")
NEW = os.path.join(ROOT, "scripts", "new_classify.txt")

with open(GS) as f:
    content = f.read()
with open(NEW) as f:
    new_func = f.read()

start = content.index("def classify_rule")
end = content.index("class GestureStabilizer")
# keep everything before classify_rule and from GestureStabilizer onward
result = content[:start] + new_func.rstrip() + "\n\n\n" + content[end:]
with open(GS, "w") as f:
    f.write(result)
print(f"spliced: replaced {end-start} chars with {len(new_func)} chars")