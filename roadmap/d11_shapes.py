"""Day 11. Compare the box around each polygon with the box you drew by hand.
python roadmap/d11_shapes.py exports/shapes.zip
"""
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import iou, read_coco

total = 0
for name, items in sorted(read_coco(sys.argv[1]).items()):
    polygons, boxes = [b for b in items if b["polygon"]], [b for b in items if not b["polygon"]]
    for p in polygons:
        best = max((iou(p["box"], b["box"]) for b in boxes), default=0)
        total += 1
        print(f"{name}: polygon box vs hand box, IoU = {best:.2f}" + ("" if best >= 0.5 else "   <- no matching box"))
print(total, "polygons compared")
