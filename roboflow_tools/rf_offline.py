"""A local stand-in for the parts of the Roboflow SDK this project uses. It is not Roboflow.
It copies the behaviours that break pipelines: exact-duplicate replies, 'already annotated', renamed files,
the empty root category, and data.yaml paths that start with ../
Files live in lab/rf_offline/. Delete that folder to start again.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast

from pipeline.lib import LAB, read_json, write_json

if TYPE_CHECKING:
    from PIL.Image import Image as Picture


class Box(TypedDict):
    label: str
    box: list[float]  # [x, y, w, h] in pixels


class Row(TypedDict):
    """One uploaded image. boxes is None until somebody annotates it; an empty list means nobody is there."""
    name: str
    split: str
    batch: str | None
    boxes: list[Box] | None
    tags: list[str]
    metadata: dict[str, str]
    prediction: bool


class Resize(TypedDict):
    width: int
    height: int
    format: str


class Preprocessing(TypedDict, total=False):
    resize: Resize


class Copies(TypedDict, total=False):
    versions: int


class Augmentation(TypedDict, total=False):
    image: Copies


class Settings(TypedDict):
    preprocessing: Preprocessing
    augmentation: Augmentation


class VersionData(TypedDict):
    settings: Settings
    images: dict[str, Row]


class State(TypedDict):
    images: dict[str, Row]
    versions: dict[str, VersionData]


class Reply(TypedDict):
    image: dict[str, str | bool] | None
    annotation: dict[str, str | bool] | None


class Health(TypedDict):
    images: int
    unannotated: int
    null: int
    classes: dict[str, int]
    splits: dict[str, int]


class Error(Exception):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code: int | None = status_code


class OfflineProject:
    id: str = "offline/cv-project"
    type: str = "object-detection"
    public: bool = False

    def __init__(self, root: str | Path = LAB / "rf_offline"):
        self.root: Path = Path(root)
        self.db: Path = self.root / "db.json"
        self.state: State = {"images": {}, "versions": {}}
        if self.db.exists():
            self.state = cast(State, read_json(self.db))

    @property
    def images(self) -> int:
        return len(self.state["images"])

    @property
    def classes(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self.state["images"].values():
            for b in r["boxes"] or []:
                out[b["label"]] = out.get(b["label"], 0) + 1
        return out

    def save(self) -> None:
        write_json(self.db, self.state)

    def single_upload(self, image_path: str | Path | None = None, annotation_path: dict[str, str] | None = None,
                      image_id: str | None = None, split: str = "train", batch_name: str | None = None,
                      tag_names: list[str] | None = None, is_prediction: bool = False, annotation_overwrite: bool = False,
                      metadata: dict[str, str] | None = None, **_unused: object) -> Reply:
        images = self.state["images"]
        reply: Reply = {"image": None, "annotation": None}
        if image_path:
            data = Path(image_path).read_bytes()
            image_id = hashlib.sha256(data).hexdigest()[:20]
            if image_id in images:
                reply["image"] = {"id": image_id, "duplicate": True}
            else:
                self.root.joinpath("images").mkdir(parents=True, exist_ok=True)
                _ = shutil.copy(image_path, self.root / "images" / f"{image_id}{Path(image_path).suffix}")
                images[image_id] = {"name": Path(image_path).name, "split": split, "batch": batch_name, "boxes": None,
                                    "tags": tag_names or [], "metadata": metadata or {}, "prediction": False}
                reply["image"] = {"id": image_id, "success": True}
        if annotation_path:
            row = images.get(image_id) if image_id else None
            if row is None:
                raise Error("image not found", 404)
            if row["boxes"] is not None and not annotation_overwrite:
                reply["annotation"] = {"warn": "already annotated"}
            else:
                row["boxes"], row["prediction"] = read_voc(annotation_path["rawText"]), is_prediction
                reply["annotation"] = {"success": True}
        self.save()
        return reply

    def generate_version(self, settings: Mapping[str, object]) -> int:
        if not {"augmentation", "preprocessing"} <= settings.keys():
            raise RuntimeError("augmentation and preprocessing keys are required to generate.")
        number = len(self.state["versions"]) + 1
        ready = {k: v for k, v in self.state["images"].items() if v["boxes"] is not None and not v["prediction"]}
        if not ready:
            raise RuntimeError("no annotated images in the dataset")
        self.state["versions"][str(number)] = {"settings": cast(Settings, settings), "images": copy.deepcopy(ready)}
        self.save()
        return number

    def version(self, number: int | str) -> OfflineVersion:
        if str(number) not in self.state["versions"]:
            raise RuntimeError(f"Version number {number} is not found.")
        return OfflineVersion(self.root, number, self.state["versions"][str(number)])

    def health(self) -> Health:
        rows = self.state["images"].values()
        return {"images": len(rows), "unannotated": sum(r["boxes"] is None for r in rows),
                "null": sum(r["boxes"] == [] for r in rows), "classes": self.classes,
                "splits": {s: sum(r["split"] == s for r in rows) for s in ("train", "valid", "test")}}


class OfflineVersion:
    def __init__(self, root: Path, number: int | str, data: VersionData):
        self.root: Path = root
        self.version: str = str(number)
        self.data: VersionData = data
        self.images: int = len(data["images"])

    def download(self, model_format: str | None = None, location: str | Path | None = None,
                 overwrite: bool = False) -> OfflineVersion:
        if location is None:
            raise ValueError("say where to put the download: location=...")
        out = Path(location)
        if out.exists() and not overwrite:  # the real SDK also returns quietly here
            return self
        resize = self.data["settings"]["preprocessing"].get("resize")
        rows: dict[str, list[tuple[str, Path, Row]]] = {}
        for k, r in self.data["images"].items():
            stem, ext = r["name"].rsplit(".", 1)
            source = next((self.root / "images").glob(f"{k}.*"))
            rows.setdefault(r["split"], []).append((f"{stem}_{ext}.rf.{k[:12]}.jpg", source, r))
        copies = self.data["settings"]["augmentation"].get("image", {}).get("versions", 1)
        for split, items in rows.items():
            extra = copies if split == "train" else 1  # augmentation never touches valid or test
            write_split(out / split, items, resize, model_format, extra)
        if model_format != "coco":
            names = sorted({b["label"] for r in self.data["images"].values() for b in r["boxes"] or []})
            text = f"train: ../train/images\nval: ../valid/images\ntest: ../test/images\n\nnc: {len(names)}\nnames: {json.dumps(names)}\n"
            _ = (out / "data.yaml").write_text(text, encoding="utf-8")
        return self


def write_split(folder: Path, items: list[tuple[str, Path, Row]], resize: Resize | None, model_format: str | None,
                copies: int = 1) -> None:
    from PIL import Image, ImageOps

    from pipeline.formats import to_lines
    names = sorted({b["label"] for _, _, r in items for b in r["boxes"] or []})
    cats = [{"id": 0, "name": "objects", "supercategory": "none"}]
    cats += [{"id": i, "name": n, "supercategory": "objects"} for i, n in enumerate(names, 1)]
    images: list[dict[str, object]] = []
    annotations: list[dict[str, object]] = []
    sub = folder if model_format == "coco" else folder / "images"
    sub.mkdir(parents=True, exist_ok=True)
    for n, (file, source, r, k) in enumerate((*i, k) for i in items for k in range(copies)):
        with Image.open(source) as im:
            image, boxes = fit(im.convert("RGB"), r["boxes"] or [], resize)
        if k:  # a flipped copy with a new hash, like a real augmented version
            image, file = ImageOps.mirror(image), file.replace(".jpg", f"{k}.jpg")
            boxes = [Box(label=b["label"], box=[image.width - b["box"][0] - b["box"][2], *b["box"][1:]]) for b in boxes]
        image.save(sub / file, quality=90)
        if model_format == "coco":
            images.append({"id": n, "file_name": file, "width": image.width, "height": image.height,
                           "extra": {"name": r["name"]}})
            annotations.extend([{"id": len(annotations) + i, "image_id": n, "iscrowd": 0, "segmentation": [],
                                 "category_id": names.index(b["label"]) + 1, "bbox": b["box"],
                                 "area": b["box"][2] * b["box"][3]} for i, b in enumerate(boxes)])
        else:
            (folder / "labels").mkdir(exist_ok=True)
            lines = to_lines(boxes, names, image.width, image.height)
            _ = (folder / "labels" / (file[:-4] + ".txt")).write_text("\n".join(lines))
    if model_format == "coco":
        write_json(folder / "_annotations.coco.json", {"info": {}, "licenses": [], "categories": cats, "images": images,
                                                       "annotations": annotations})


def fit(im: Picture, boxes: list[Box], resize: Resize | None) -> tuple[Picture, list[Box]]:
    if not resize:
        return im, [b.copy() for b in boxes]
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


def tag(node: ET.Element, path: str) -> str:
    text = node.findtext(path)
    if not text:
        raise ValueError(f"the annotation has an object without <{path}>")
    return text


def read_voc(text: str) -> list[Box]:
    out: list[Box] = []
    for o in ET.fromstring(text).iter("object"):
        x1, y1, x2, y2 = (float(tag(o, f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax"))
        out.append({"label": tag(o, "name"), "box": [x1, y1, x2 - x1, y2 - y1]})
    return out
