"""Day 9. COCO [x, y, w, h] in pixels  <->  YOLO [cx, cy, w, h] as ratios."""
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def check_box(box, width, height, tolerance=1.0):
    x, y, w, h = box
    if w <= 0 or h <= 0:
        raise ValueError(f"empty box {box}")
    if x < -tolerance or y < -tolerance or x + w > width + tolerance or y + h > height + tolerance:
        raise ValueError(f"box outside image {box}")


def coco_to_yolo(box, width, height):
    check_box(box, width, height)
    x, y, w, h = box
    return [(x + w / 2) / width, (y + h / 2) / height, w / width, h / height]


def yolo_to_coco(box, width, height):
    cx, cy, w, h = box
    return [(cx - w / 2) * width, (cy - h / 2) * height, w * width, h * height]


def to_lines(boxes: Sequence[Mapping[str, Any]], classes: Sequence[str], width: float, height: float) -> list[str]:
    lines = []
    for b in boxes:
        if b["label"] not in classes:
            raise ValueError(f"unknown class {b['label']!r}")
        nums = coco_to_yolo(b["box"], width, height)
        lines.append(" ".join([str(classes.index(b["label"]))] + [f"{v:.6f}" for v in nums]))
    return lines


def from_lines(lines, classes, width, height):
    out = []
    for line in lines:
        c, *nums = line.split()
        out.append({"label": classes[int(c)], "box": yolo_to_coco([float(v) for v in nums], width, height)})
    return out


if __name__ == "__main__":
    from PIL import Image

    from pipeline.lib import IMAGES, draw, persons, read_json
    gt, worst = read_json("data/gt.json"), 0
    for n in read_json("batches.json")["golden"]:
        with Image.open(IMAGES / n) as im:
            W, H = im.size
        boxes = persons(gt[n])
        back = from_lines(to_lines(boxes, ["person"], W, H), ["person"], W, H)
        assert len(back) == len(boxes)
        for a, b in zip(boxes, back):
            worst = max(worst, *(abs(p - q) for p, q in zip(a["box"], b["box"])))
        draw(n, [(boxes, "lime"), (back, "orange")], f"lab/formats/{n}")
    print(f"10 images, biggest difference {worst:.4f} px. Look at lab/formats/")
    sys.exit(worst > 1)
