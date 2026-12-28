"""Shared helpers. Boxes are always [x, y, w, h] in pixels."""
import csv
import json
import random
import zipfile
from pathlib import Path
from typing import Any

IMAGES = Path("data/images")
LAB = Path("lab")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, obj: object) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, sort_keys=True), encoding="utf-8")


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def iou(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h)


def match(ref, test, threshold=0.5):
    """One-to-one matching per label. Returns (pairs, missed_ref, extra_test)."""
    order = sorted(range(len(test)), key=lambda j: -test[j].get("score", 1.0))
    free, pairs, extra = set(range(len(ref))), [], []
    for j in order:
        best = max(
            (i for i in free if ref[i]["label"] == test[j]["label"]),
            key=lambda i: iou(ref[i]["box"], test[j]["box"]),
            default=None,
        )
        if best is not None and iou(ref[best]["box"], test[j]["box"]) >= threshold:
            free.remove(best)
            pairs.append((best, j))
        else:
            extra.append(j)
    return pairs, sorted(free), extra


def persons(boxes, min_score=0.0):
    return [b for b in boxes if b["label"] == "person" and b.get("score", 1.0) >= min_score]


def read_coco(path):
    """Read a COCO json, or a CVAT 'COCO 1.0' zip. Returns {image_name: [boxes]}."""
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.startswith("annotations/") and n.endswith(".json")]
            if len(names) != 1:
                raise SystemExit(f"{path}: expected one annotations/*.json, found {names}")
            data = json.loads(z.read(names[0]))
    else:
        data = read_json(path)
    labels = {c["id"]: c["name"] for c in data["categories"]}
    files = {i["id"]: Path(i["file_name"]).name for i in data["images"]}
    out = {name: [] for name in files.values()}
    for a in data["annotations"]:
        out[files[a["image_id"]]].append(
            {"label": labels[a["category_id"]], "box": [float(v) for v in a["bbox"]],
             "crowd": int(a.get("iscrowd", 0)), "polygon": bool(a.get("segmentation"))})
    return out


def write_coco(path, boxes_by_image, labels=("person",)):
    from PIL import Image
    images, anns = [], []
    ids = {name: i + 1 for i, name in enumerate(labels)}
    for n, (name, boxes) in enumerate(sorted(boxes_by_image.items()), 1):
        with Image.open(IMAGES / name) as im:
            w, h = im.size
        images.append({"id": n, "file_name": name, "width": w, "height": h})
        for b in boxes:
            anns.append({"id": len(anns) + 1, "image_id": n, "category_id": ids[b["label"]],
                         "bbox": b["box"], "area": b["box"][2] * b["box"][3],
                         "iscrowd": 0, "segmentation": []})
    write_json(path, {"images": images, "annotations": anns,
                      "categories": [{"id": i, "name": n} for n, i in ids.items()]})


def draw(name, layers, out):
    """layers = [(boxes, color), ...]"""
    from PIL import Image, ImageDraw
    with Image.open(IMAGES / name) as im:
        im = im.convert("RGB")
    d = ImageDraw.Draw(im)
    for boxes, color in layers:
        for b in boxes:
            x, y, w, h = b["box"]
            d.rectangle([x, y, x + w, y + h], outline=color, width=3)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    im.save(out)


def rng(seed=7):
    return random.Random(seed)
