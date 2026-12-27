"""A local stand-in for the parts of the Roboflow SDK this project uses. It is not Roboflow.
It copies the behaviours that break pipelines: exact-duplicate replies, 'already annotated', renamed files,
the empty root category, and data.yaml paths that start with ../
Files live in lab/rf_offline/. Delete that folder to start again.
"""
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from pipeline.lib import LAB, read_json, write_json


class Error(Exception):
    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


class OfflineProject:
    id, type, public = "offline/cv-project", "object-detection", False

    def __init__(self, root=LAB / "rf_offline"):
        self.root = Path(root)
        self.db = self.root / "db.json"
        self.state = read_json(self.db) if self.db.exists() else {"images": {}, "versions": {}}

    @property
    def images(self):
        return len(self.state["images"])

    @property
    def classes(self):
        out = {}
        for r in self.state["images"].values():
            for b in r["boxes"] or []:
                out[b["label"]] = out.get(b["label"], 0) + 1
        return out

    def save(self):
        write_json(self.db, self.state)

    def single_upload(self, image_path=None, annotation_path=None, image_id=None, split="train", batch_name=None,
                      tag_names=None, is_prediction=False, annotation_overwrite=False, metadata=None, **_):
        images, reply = self.state["images"], {"image": None, "annotation": None}
        if image_path:
            data = Path(image_path).read_bytes()
            image_id = hashlib.sha256(data).hexdigest()[:20]
            if image_id in images:
                reply["image"] = {"id": image_id, "duplicate": True}
            else:
                self.root.joinpath("images").mkdir(parents=True, exist_ok=True)
                shutil.copy(image_path, self.root / "images" / f"{image_id}{Path(image_path).suffix}")
                images[image_id] = {"name": Path(image_path).name, "split": split, "batch": batch_name, "boxes": None,
                                    "tags": tag_names or [], "metadata": metadata or {}, "prediction": False}
                reply["image"] = {"id": image_id, "success": True}
        if annotation_path:
            row = images.get(image_id)
            if row is None:
                raise Error("image not found", 404)
            if row["boxes"] is not None and not annotation_overwrite:
                reply["annotation"] = {"warn": "already annotated"}
            else:
                row["boxes"], row["prediction"] = read_voc(annotation_path["rawText"]), is_prediction
                reply["annotation"] = {"success": True}
        self.save()
        return reply

    def generate_version(self, settings):
        if not {"augmentation", "preprocessing"} <= settings.keys():
            raise RuntimeError("augmentation and preprocessing keys are required to generate.")
        number = len(self.state["versions"]) + 1
        ready = {k: v for k, v in self.state["images"].items() if v["boxes"] is not None and not v["prediction"]}
        if not ready:
            raise RuntimeError("no annotated images in the dataset")
        self.state["versions"][str(number)] = {"settings": settings, "images": json.loads(json.dumps(ready))}
        self.save()
        return number

    def version(self, number):
        if str(number) not in self.state["versions"]:
            raise RuntimeError(f"Version number {number} is not found.")
        return OfflineVersion(self.root, number, self.state["versions"][str(number)])

    def health(self):
        rows = self.state["images"].values()
        return {"images": len(rows), "unannotated": sum(r["boxes"] is None for r in rows),
                "null": sum(r["boxes"] == [] for r in rows), "classes": self.classes,
                "splits": {s: sum(r["split"] == s for r in rows) for s in ("train", "valid", "test")}}


class OfflineVersion:
    def __init__(self, root, number, data):
        self.root, self.version, self.data, self.images = root, str(number), data, len(data["images"])

    def download(self, model_format=None, location=None, overwrite=False):
        out = Path(location)
        if out.exists() and not overwrite:  # the real SDK also returns quietly here
            return self
        resize = self.data["settings"]["preprocessing"].get("resize")
        rows = {}
        for k, r in self.data["images"].items():
            stem, ext = r["name"].rsplit(".", 1)
            source = next((self.root / "images").glob(f"{k}.*"))
            rows.setdefault(r["split"], []).append((f"{stem}_{ext}.rf.{k[:12]}.jpg", source, r))
        copies = self.data["settings"]["augmentation"].get("image", {}).get("versions", 1)
        for split, items in rows.items():
            extra = copies if split == "train" else 1  # augmentation never touches valid or test
            write_split(out / split, items, resize, model_format, extra)
        if model_format != "coco":
            names = sorted({b["label"] for r in self.data["images"].values() for b in r["boxes"]})
            (out / "data.yaml").write_text("train: ../train/images\nval: ../valid/images\ntest: ../test/images\n\n"
                                           f"nc: {len(names)}\nnames: {json.dumps(names)}\n", encoding="utf-8")
        return self


def write_split(folder, items, resize, model_format, copies=1):
    from PIL import Image, ImageOps

    from pipeline.formats import to_lines
    names = sorted({b["label"] for _, _, r in items for b in r["boxes"]})
    cats = [{"id": 0, "name": "objects", "supercategory": "none"}]
    cats += [{"id": i, "name": n, "supercategory": "objects"} for i, n in enumerate(names, 1)]
    coco = {"info": {}, "licenses": [], "categories": cats, "images": [], "annotations": []}
    sub = folder if model_format == "coco" else folder / "images"
    sub.mkdir(parents=True, exist_ok=True)
    for n, (file, source, r, k) in enumerate((*i, k) for i in items for k in range(copies)):
        with Image.open(source) as im:
            image, boxes = fit(im.convert("RGB"), r["boxes"], resize)
        if k:  # a flipped copy with a new hash, like a real augmented version
            image, file = ImageOps.mirror(image), file.replace(".jpg", f"{k}.jpg")
            boxes = [{**b, "box": [image.width - b["box"][0] - b["box"][2], *b["box"][1:]]} for b in boxes]
        image.save(sub / file, quality=90)
        if model_format == "coco":
            coco["images"].append({"id": n, "file_name": file, "width": image.width, "height": image.height,
                                   "extra": {"name": r["name"]}})
            coco["annotations"] += [{"id": len(coco["annotations"]) + i, "image_id": n, "iscrowd": 0, "segmentation": [],
                                     "category_id": names.index(b["label"]) + 1, "bbox": b["box"],
                                     "area": b["box"][2] * b["box"][3]} for i, b in enumerate(boxes)]
        else:
            (folder / "labels").mkdir(exist_ok=True)
            lines = to_lines(boxes, names, image.width, image.height)
            (folder / "labels" / (file[:-4] + ".txt")).write_text("\n".join(lines))
    if model_format == "coco":
        write_json(folder / "_annotations.coco.json", coco)


def fit(im, boxes, resize):
    if not resize:
        return im, [dict(b) for b in boxes]
    from PIL import Image
    w, h = resize["width"], resize["height"]
    if resize["format"] == "Stretch to":
        sx, sy, px, py, out = w / im.width, h / im.height, 0, 0, im.resize((w, h))
    else:  # 'Fit (black edges) in'
        sx = sy = min(w / im.width, h / im.height)
        px, py = (w - im.width * sx) / 2, (h - im.height * sy) / 2
        out = Image.new("RGB", (w, h))
        out.paste(im.resize((round(im.width * sx), round(im.height * sy))), (round(px), round(py)))
    return out, [{"label": b["label"], "box": [b["box"][0] * sx + px, b["box"][1] * sy + py, b["box"][2] * sx, b["box"][3] * sy]}
                 for b in boxes]


def read_voc(text):
    out = []
    for o in ET.fromstring(text).iter("object"):
        x1, y1, x2, y2 = (float(o.find("bndbox").find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        out.append({"label": o.find("name").text, "box": [x1, y1, x2 - x1, y2 - y1]})
    return out
