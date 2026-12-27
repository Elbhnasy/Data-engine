"""Day 14. python pipeline/release.py v1 | v2 | verify"""
import hashlib
import sys
from collections import Counter
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import IMAGES, persons, read_csv, read_json, write_json

LABELS, INFO = Path("release/labels.json"), Path("release/release-manifest.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(version):
    batch, splits = read_json("batches.json")["work_b"], read_json("splits.json")
    pred = read_json("data/pred.json")
    ids = {Path(r["path"]).name: r["source_id"] for r in read_csv("records/manifest.csv")}
    done = read_json("reviewed.json") if version == "v2" else {}
    records = []
    for n in sorted(batch):
        sid = ids[n]
        boxes = done[sid]["reviewed"] if version == "v2" else persons(pred[n], 0.5)
        records.append({"source_id": sid, "image": n, "sha256": sha(IMAGES / n),
                        "group_id": splits["group_id"][n], "split": "dev" if n in splits["dev"] else "holdout",
                        "boxes": [{"label": b["label"], "box": b["box"]} for b in boxes]})
    write_json(LABELS, {"classes": ["person"], "records": records})
    write_json(INFO, {"version": version, "annotation_version": version, "guideline_version": "v1",
                      "model_id": "quickstart Faster R-CNN predictions",
                      "reason": "before human review" if version == "v1" else "after human review in CVAT",
                      "images": len(records), "boxes": dict(Counter(b["label"] for r in records for b in r["boxes"])),
                      "labels_sha256": sha(LABELS)})
    print("release/ is now", version, read_json(INFO)["boxes"])


def verify():
    info, data = read_json(INFO), read_json(LABELS)
    boxes = dict(Counter(b["label"] for r in data["records"] for b in r["boxes"]))
    ok = info["labels_sha256"] == sha(LABELS) and info["images"] == len(data["records"]) and info["boxes"] == boxes
    print(("OK " if ok else "BROKEN ") + info["version"], info["images"], "images", boxes)
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        sys.exit(not verify())
    build(sys.argv[1])
