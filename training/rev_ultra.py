"""Ultralytics revision. Each command answers one question about a model or a dataset.
python training/rev_ultra.py check                  what does Ultralytics itself think of the dataset?
python training/rev_ultra.py val  [weights]         metrics per class, per size of error, per image
python training/rev_ultra.py rare 3                 custom trainer: images with small people appear 3 times per epoch
python training/rev_ultra.py track [clip]           video to track ids, and how long each id lived
python training/rev_ultra.py tasks                  segmentation, pose and OBB: the shape of each output
python training/rev_ultra.py export                 ONNX, and proof that it still finds the same boxes
"""
import sys
from collections import Counter
from pathlib import Path
from typing import Any

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import IMAGES, iou, read_json, write_csv
from training.u_train import WEIGHTS

DATA, CPU = "exports/yolo_gt/data.yaml", {"device": "cpu", "verbose": False}


def check():
    from ultralytics.data.utils import check_det_dataset
    d = check_det_dataset(DATA, autodownload=False)
    print({k: d[k] for k in ("nc", "names", "train", "val")})


def val(weights=WEIGHTS):
    from ultralytics import YOLO
    m = YOLO(weights).val(data=str(Path(DATA).resolve()), imgsz=640, plots=False, classes=[0], project=str(Path("lab/runs").resolve()),
                          name="val", exist_ok=True, **CPU)
    print("mAP50-95", round(m.box.map, 3), "| mAP50", round(m.box.map50, 3), "| mAP75", round(m.box.map75, 3))
    rows = [{"image": n, **{k: round(float(v), 3) for k, v in r.items()}} for n, r in m.box.image_metrics.items()]
    rows.sort(key=lambda r: (r.get("f1", 0), r["image"]))
    write_csv("lab/rev_val_images.csv", rows, list(rows[0]))
    print("worst:", rows[:3])


def rare(times):
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    small = {n for n, b in read_json("data/gt.json").items() if any(x["label"] == "person" and x["box"][2] * x["box"][3] < 32 * 32 for x in b)}

    class RareTrainer(DetectionTrainer):
        def build_dataset(self, img_path, mode="train", batch=None):
            ds: Any = super().build_dataset(img_path, mode, batch)
            if mode == "train":  # never the valid split: the exam must not change
                extra = [i for i, f in enumerate(ds.im_files) if Path(f).name in small for _ in range(times - 1)]
                order = list(range(len(ds))) + extra
                for field in ("im_files", "labels", "ims", "im_hw0", "im_hw", "npy_files"):
                    setattr(ds, field, [getattr(ds, field)[i] for i in order])
                ds.ni = len(order)
                print(f"train items: {len(order) - len(extra)} -> {len(order)}")
            return ds

    YOLO(WEIGHTS).train(trainer=RareTrainer, data=str(Path(DATA).resolve()), epochs=3, imgsz=320, batch=8, workers=0, seed=0, plots=False,
                        optimizer="AdamW", lr0=0.002, momentum=0.9, warmup_bias_lr=0.0, project=str(Path("lab/runs").resolve()),
                        name="rare", exist_ok=True, **CPU)


def track(clip=None):
    from ultralytics import YOLO
    clip = clip or str(min(Path("data/clips").glob("clip*")))
    seen = Counter()
    # name the tracker: the default changed in a patch release
    frames: Any = YOLO(WEIGHTS).track(clip, tracker="bytetrack.yaml", stream=True, imgsz=640, conf=0.25, **CPU)
    for r in frames:
        if r.boxes.is_track:
            seen.update(r.boxes.id.int().tolist())
    write_csv("lab/rev_tracks.csv", [{"track_id": i, "frames": n} for i, n in seen.most_common()], ["track_id", "frames"])
    print(clip, "| tracks:", len(seen), "| shorter than 5 frames:", sum(n < 5 for n in seen.values()))


def tasks():
    from ultralytics import YOLO

    def first(weights) -> Any:
        results: Any = YOLO(weights).predict(image, **CPU)
        return results[0]
    people = [n for n, b in read_json("data/gt.json").items() if sum(x["label"] == "person" for x in b) >= 2]
    image = str(IMAGES / min(people))
    r = first("yolo26n-seg.pt")
    print("segment: boxes", tuple(r.boxes.xyxy.shape), "| polygons", len(r.masks.xy) if r.masks else 0, "| first polygon points",
          len(r.masks.xy[0]) if r.masks else 0)
    r = first("yolo26n-pose.pt")
    print("pose:    keypoints", tuple(r.keypoints.data.shape), "= people, points, (x, y, confidence)")
    r = first("yolo26n-obb.pt")
    print("obb:     boxes", tuple(r.obb.xywhr.shape), "= objects, (x, y, w, h, angle)")


def export():
    from ultralytics import YOLO
    images = [str(p) for p in sorted(Path("exports/yolo_gt/valid/images").glob("*"))[:10]]
    out = YOLO(WEIGHTS).export(format="onnx", imgsz=640, device="cpu", verbose=False)

    def find(weights, image) -> Any:
        return YOLO(weights, task="detect").predict(image, imgsz=640, rect=False, conf=0.4, **CPU)
    run = lambda w: [r.boxes.xywh.tolist() for p in images for r in find(w, p)]
    a, b = run(WEIGHTS), run(out)
    corner = lambda x: [x[0] - x[2] / 2, x[1] - x[3] / 2, x[2], x[3]]
    same = sum(any(iou(corner(x), corner(y)) > 0.95 for y in q) for p, q in zip(a, b) for x in p)
    print(out, "| boxes", sum(map(len, a)), "->", sum(map(len, b)), "| same place:", same)


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    rare(int(rest[0]) if rest else 3) if cmd == "rare" else {"check": check, "val": val, "track": track, "tasks": tasks, "export": export}[cmd](*rest)
