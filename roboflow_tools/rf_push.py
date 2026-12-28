"""Send one batch to Roboflow. Running it again sends only what is missing or changed.
python roboflow_tools/rf_push.py audit                                    the 10 images of day 1, with the reference labels
python roboflow_tools/rf_push.py work_a --no-labels                       images only, to label in the browser
python roboflow_tools/rf_push.py auto --labels lab/auto_yolo.json --prediction     model suggestions
python roboflow_tools/rf_push.py work_a --labels exports/work_a.zip --overwrite    corrected labels
Add --dry-run to see the plan without sending. --fail-after 5 cuts the connection on purpose (day 18).
"""
import argparse
import hashlib
import json
import sys
from functools import partial
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.adapters import load
from pipeline.lib import IMAGES, persons, read_csv, read_json, write_json
from roboflow_tools.rf_common import connect, redact, sdk_errors, with_retry

LEDGER = Path("rf-ledger.json")


def voc(name, size, boxes):
    """Pascal VOC carries class names, so no class order can go wrong. Pixels are whole numbers here."""
    rows = "".join(
        f"<object><name>{escape(b['label'])}</name><bndbox><xmin>{round(b['box'][0])}</xmin><ymin>{round(b['box'][1])}</ymin>"
        f"<xmax>{round(b['box'][0] + b['box'][2])}</xmax><ymax>{round(b['box'][1] + b['box'][3])}</ymax></bndbox></object>"
        for b in boxes)
    return {"name": Path(name).stem + ".xml",
            "rawText": f"<annotation><filename>{escape(name)}</filename><size><width>{size[0]}</width><height>{size[1]}</height>"
                       f"<depth>3</depth></size>{rows}</annotation>"}


def batch_files(batch):
    if batch == "audit":
        return [r["image"] for r in read_csv("records/audit.csv")]
    found = {}
    for f in ("batches.json", "batches-extra.json"):
        if Path(f).exists():
            found.update(read_json(f))
    if batch not in found:
        raise SystemExit(f"no batch called {batch}. Known: audit, {', '.join(found)}")
    return found[batch]


def plan(batch, labels):
    """Everything about each image is decided here, before anything is sent."""
    held = set(read_json("data/split.json")["holdout"])
    files = batch_files(batch)
    leaked = sorted(held & set(files))
    if leaked:
        raise SystemExit(f"STOPPED: holdout images in this batch: {leaked}. Nothing was sent.")
    info = {Path(r["path"]).name: r for r in read_csv("records/manifest.csv") if r["status"] == "accepted"}
    split = read_json("rf-splits.json") if Path("rf-splits.json").exists() else {"split": {}, "group_id": {}}
    rows = []
    for n in files:
        m = info[n]
        size = (int(m["width"]), int(m["height"]))
        ann = None if labels is None else voc(n, size, labels.get(n, []))
        rows.append({"image": n, "sha256": m["sha256"], "split": split["split"].get(n, "train"), "annotation": ann,
                     "labels_sha256": hashlib.sha256(ann["rawText"].encode()).hexdigest() if ann else None,
                     "metadata": {"source_id": m["source_id"], "group_id": Path(split["group_id"].get(n, n)).stem,
                                  "sha256": m["sha256"], "batch_id": batch}})
    return rows


def send(project, rows, batch, ledger, prediction=False, overwrite=False, fail_after=None):
    count = {"sent": 0, "already there": 0, "labels updated": 0, "labels ignored": 0, "failed": 0}
    for i, r in enumerate(rows):
        if i == fail_after:
            raise SystemExit(f"CONNECTION LOST after {i} images. Run the same command again.")
        old = ledger.get(r["image"], {})
        same_file = old.get("sha256") == r["sha256"] and old.get("rf_id")
        want = r["annotation"] is not None and old.get("labels_sha256") != r["labels_sha256"]
        if same_file and not want:
            count["already there"] += 1
            continue
        args: dict[str, Any] = {}
        if want:
            args = {"annotation_path": r["annotation"], "annotation_overwrite": overwrite, "is_prediction": prediction}
        fields: dict[str, Any] = {"image_id": old["rf_id"]} if same_file else {
            "image_path": str(IMAGES / r["image"]), "split": r["split"], "tag_names": [batch], "metadata": r["metadata"]}
        try:
            reply = with_retry(partial(project.single_upload, batch_name=batch, **fields, **args))
        except sdk_errors() as e:  # one bad image must not hide the others; it stays out of the ledger
            count["failed"] += 1
            print(f"  FAILED {r['image']}: {redact(e)}")
            continue
        sent = reply["image"] or {}
        ignored = want and "warn" in (reply["annotation"] or {})
        if ignored:
            print(f"  {r['image']}: labels IGNORED (already annotated). Use --overwrite if yours are newer.")
        ledger[r["image"]] = {"rf_id": old.get("rf_id") if same_file else sent["id"], "sha256": r["sha256"],
                              "batch": old.get("batch", batch), "split": old.get("split", r["split"]),
                              "labels_sha256": r["labels_sha256"] if want and not ignored else old.get("labels_sha256")}
        write_json(LEDGER, ledger)  # after every image, so a crash loses nothing
        count["labels ignored" if ignored else "labels updated" if same_file else "sent"] += 1
    return count


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("batch")
    p.add_argument("--labels")
    p.add_argument("--fail-after", type=int)
    for flag in ("--no-labels", "--prediction", "--overwrite", "--dry-run"):
        p.add_argument(flag, action="store_true")
    o = p.parse_args()
    if o.no_labels:
        labels = None
    elif o.labels:
        labels = {n: r["boxes"] for n, r in load(o.labels)["images"].items()}
    else:
        gt = read_json("data/gt.json")
        labels = {n: [b for b in persons(v) if not b.get("crowd")] for n, v in gt.items()}
    rows = plan(o.batch, labels)
    if o.dry_run:
        print(json.dumps([{k: r[k] for k in ("image", "split", "metadata")} for r in rows[:2]], indent=1))
        print(f"dry run: {len(rows)} images, nothing was sent")
        raise SystemExit(0)
    ledger = read_json(LEDGER) if LEDGER.exists() else {}
    result = send(connect(), rows, o.batch, ledger, o.prediction, o.overwrite, o.fail_after)
    print(f"{o.batch}: {result}")
    sys.exit(result["failed"] > 0)
