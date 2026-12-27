"""Day 4 and day 15. Turn the dev images into a dataset Ultralytics can train on. The 40 holdout images never enter.
python training/u_dataset.py                 -> exports/yolo_gt         labels from data/gt.json
python training/u_dataset.py reviewed        -> exports/yolo_reviewed   same images, your reviewed labels replace the old ones
python training/u_dataset.py reviewed-train  -> exports/yolo_reviewed-train   reviewed labels in train only: use it to compare with yolo_gt
python training/u_dataset.py draft           -> exports/yolo_draft      model suggestions nobody reviewed, for the train split only
python training/u_dataset.py gt --without next_small   -> exports/yolo_gt_without_next_small   the same data before that batch arrived
Every dataset except yolo_reviewed keeps the same labels in valid, so they are all judged by the same exam.
"""
import shutil
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.formats import to_lines
from pipeline.leak_check import problems
from pipeline.lib import IMAGES, persons, read_csv, read_json, write_csv


def labels(kind, split):
    gt = {n: [b for b in persons(v) if not b.get("crowd")] for n, v in read_json("data/gt.json").items()}
    used = 0
    if kind == "draft":
        pred = read_json("data/pred.json")
        gt.update({n: persons(pred[n], 0.5) for n, s in split.items() if s == "train"})
    for f in ("reviewed.json", "reviewed-rf.json") if kind.startswith("reviewed") else ():
        if Path(f).exists():
            for r in read_json(f).values():
                if kind == "reviewed" or split.get(r["image"]) == "train":
                    gt[r["image"]] = persons(r["reviewed"])
                    used += 1
    if kind.startswith("reviewed") and not used:
        raise SystemExit("no reviewed labels yet: finish day 8 first")
    return gt, used


def clip(box, w, h):
    x1, y1, x2, y2 = max(box[0], 0), max(box[1], 0), min(box[0] + box[2], w), min(box[1] + box[3], h)
    return [x1, y1, x2 - x1, y2 - y1]


def build(kind="gt", without=None):
    s, held = read_json("rf-splits.json"), set(read_json("splits.json")["holdout"])
    found = problems(s["split"], held, s["group_id"])
    if found:
        raise SystemExit("STOPPED\n  " + "\n  ".join(found))
    info = {Path(r["path"]).name: r for r in read_csv("records/manifest.csv")}
    from roboflow_tools.rf_push import batch_files
    drop = {n for n in batch_files(without) if s["split"].get(n) == "train"} if without else set()
    (boxes, used), expected = labels(kind, s["split"]), []
    out = Path(f"exports/yolo_{kind}" + (f"_without_{without}" if without else ""))
    shutil.rmtree(out, ignore_errors=True)
    for n, split in sorted(s["split"].items()):
        if n in drop:
            continue
        w, h = int(info[n]["width"]), int(info[n]["height"])
        for sub in ("images", "labels"):
            (out / split / sub).mkdir(parents=True, exist_ok=True)
        shutil.copy(IMAGES / n, out / split / "images" / n)
        rows = to_lines([{"label": "person", "box": clip(b["box"], w, h)} for b in boxes[n]], ["person"], w, h)
        (out / split / "labels" / (Path(n).stem + ".txt")).write_text("\n".join(dict.fromkeys(rows)))
        expected.append({"image": n, "split": split, "sha256": info[n]["sha256"], "group_id": s["group_id"][n]})
    # no 'path' key: Ultralytics then reads the folders next to this file, on any machine
    (out / "data.yaml").write_text("train: train/images\nval: valid/images\nnames:\n  0: person\n")
    write_csv(out / "expected.csv", expected, ["image", "split", "sha256", "group_id"])
    print(f"{out}: {len(expected)} images, {used} with reviewed labels. Now run: python pipeline/validate_ds.py {out}")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "gt", sys.argv[3] if "--without" in sys.argv else None)
