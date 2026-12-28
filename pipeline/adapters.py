"""One neutral shape for every platform, so no other script cares where a dataset came from.

{"classes": [...], "images": {original_name: {"width", "height", "split", "path", "boxes": [{"label", "box"}]}}}
Boxes are always [x, y, w, h] in pixels of that export. load() reads:
  Roboflow COCO folder or zip   (train/_annotations.coco.json)
  CVAT 'COCO 1.0' zip           (annotations/*.json)
  YOLO folder or zip            (data.yaml), from Roboflow, CVAT 'Ultralytics YOLO Detection 1.0' or Ultralytics
  one COCO .json file, and this project's release/labels.json
"""
import json
import re
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

RENAMED = re.compile(r"^(?P<stem>.+)_(?P<ext>jpe?g|png|bmp|webp)\.rf\.[^.]+\.\w+$", re.IGNORECASE)
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def original_name(file_name, extra=None):
    """Roboflow exports 000002.jpg as 000002_jpg.rf.<hash>.jpg. Give back 000002.jpg."""
    if extra and extra.get("name"):
        return PurePosixPath(extra["name"]).name
    name = PurePosixPath(str(file_name).replace("\\", "/")).name
    m = RENAMED.match(name)
    return f"{m['stem']}.{m['ext']}" if m else name


def root_categories(data):
    """Ids of the empty parent category Roboflow may add. A real class that happens to have id 0 is kept."""
    used = {a["category_id"] for a in data["annotations"]}
    parents = {c.get("supercategory") for c in data["categories"]}
    return {c["id"] for c in data["categories"]
            if c["id"] not in used and c.get("supercategory") == "none" and c["name"] in parents}


def add(ds, name, record):
    if name in ds["images"] and not ds.get("copies"):
        raise ValueError(f"{name}: appears twice (augmented copies, or the same file name in two batches)")
    while name in ds["images"]:
        name += "#copy"
    ds["images"][name] = record


def add_coco(ds, data, split="", folder=None):
    skip = root_categories(data)
    labels = {c["id"]: c["name"] for c in data["categories"] if c["id"] not in skip}
    ds["classes"] += [n for _, n in sorted(labels.items()) if n not in ds["classes"]]
    by_id = {}
    for i in data["images"]:
        path = folder / i["file_name"] if folder else None
        by_id[i["id"]] = {"width": i["width"], "height": i["height"], "split": split,
                          "path": str(path) if path and path.exists() else None, "boxes": []}
        add(ds, original_name(i["file_name"], i.get("extra")), by_id[i["id"]])
    for a in data["annotations"]:
        by_id[a["image_id"]]["boxes"].append({"label": labels[a["category_id"]], "box": [float(v) for v in a["bbox"]]})


def image_size(name, path, sizes):
    if path:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    if sizes and name in sizes:
        return sizes[name]
    raise ValueError(f"{name}: YOLO labels are ratios, and there is no image or manifest size to scale them")


def add_yolo(ds, root, sizes):
    import yaml

    from pipeline.formats import yolo_to_coco
    names = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))["names"]
    classes = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    ds["classes"] = classes
    labels = [p for p in sorted(root.rglob("*.txt")) if "labels" in p.relative_to(root).parts]
    images = {p.stem: p for p in root.rglob("*") if p.suffix.lower() in IMAGE_TYPES}
    listed = {PurePosixPath(line).stem: PurePosixPath(line).name
              for t in root.glob("*.txt") for line in t.read_text(encoding="utf-8").split()}
    for p in labels:
        path = images.get(p.stem)
        name = original_name(path.name if path else listed.get(p.stem, p.stem + ".jpg"))
        w, h = image_size(name, path, sizes)
        split = next((s for s in ("train", "valid", "val", "test") if s in p.relative_to(root).parts), "")
        boxes = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                c, *nums = line.split()
                boxes.append({"label": classes[int(c)], "box": yolo_to_coco([float(v) for v in nums[:4]], w, h)})
        add(ds, name, {"width": w, "height": h, "split": "valid" if split == "val" else split,
                       "path": str(path) if path else None, "boxes": boxes})


def add_release(ds, data, sizes):
    ds["classes"] = data["classes"]
    for r in data["records"]:
        w, h = sizes[r["image"]] if sizes else (0, 0)
        add(ds, r["image"], {"width": w, "height": h, "split": r["split"], "path": None, "boxes": r["boxes"]})


def manifest_sizes(path="records/manifest.csv"):
    from pipeline.lib import read_csv
    if not Path(path).exists():
        return None
    return {Path(r["path"]).name: (int(r["width"]), int(r["height"])) for r in read_csv(path) if r["width"]}


def load(path, sizes=None, copies=False):
    """copies=True keeps augmented copies as name#copy. Leave it off whenever you compare or join labels."""
    path, sizes = Path(path), sizes or manifest_sizes()
    ds = {"classes": [], "images": {}, "copies": copies}
    if path.suffix == ".zip":
        with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(path) as z:
            z.extractall(tmp)
            ds = load(tmp, sizes, copies)
        for r in ds["images"].values():
            r["path"] = None  # the unpacked files are gone
        return ds
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        add_release(ds, data, sizes) if "records" in data else add_coco(ds, data)
        return ds
    roboflow = sorted(path.glob("*/_annotations.coco.json")) + sorted(path.glob("_annotations.coco.json"))
    cvat = sorted(path.glob("annotations/*.json"))
    if (path / "data.yaml").exists():
        add_yolo(ds, path, sizes)
    elif roboflow or cvat:
        for f in roboflow or cvat:
            add_coco(ds, json.loads(f.read_text(encoding="utf-8")), f.parent.name if roboflow else "", f.parent)
    elif not Path(path).exists():
        raise SystemExit(f"{path}: not there yet. Make that export first")
    else:
        raise SystemExit(f"{path}: not a COCO or YOLO export this script knows")
    return ds


def coco_dict(ds, only=None):
    """Plain COCO. 'info' and 'licenses' are there because Roboflow folder uploads expect them."""
    ids = {n: i + 1 for i, n in enumerate(ds["classes"])}
    images, anns = [], []
    for k, (name, r) in enumerate(sorted(ds["images"].items()), 1):
        if only and name not in only:
            continue
        images.append({"id": k, "file_name": name, "width": r["width"], "height": r["height"]})
        for b in r["boxes"]:
            anns.append({"id": len(anns) + 1, "image_id": k, "category_id": ids[b["label"]], "bbox": b["box"],
                         "area": b["box"][2] * b["box"][3], "iscrowd": 0, "segmentation": []})
    return {"info": {}, "licenses": [], "images": images, "annotations": anns,
            "categories": [{"id": i, "name": n, "supercategory": ""} for n, i in ids.items()]}


def write_cvat_yolo(ds, target):
    """A labels-only zip that CVAT imports as 'Ultralytics YOLO Detection 1.0'.
    CVAT reads every extra key in data.yaml (like nc) as a split, so only path, train and names go in."""
    from pipeline.formats import to_lines
    names = "".join(f"  {i}: {json.dumps(n)}\n" for i, n in enumerate(ds["classes"]))
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("data.yaml", f"path: ./\ntrain: train.txt\nnames:\n{names}")
        z.writestr("train.txt", "\n".join(f"images/train/{n}" for n in sorted(ds["images"])) + "\n")
        for n, r in sorted(ds["images"].items()):
            z.writestr(f"labels/train/{Path(n).stem}.txt",
                       "\n".join(to_lines(r["boxes"], ds["classes"], r["width"], r["height"])))
