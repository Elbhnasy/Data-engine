"""Day 4 and day 17. A small fine-tune on CPU, and the images it gets wrong. The goal is the error list, not the score.
python training/u_train.py baseline                                    the pretrained model on our valid split
python training/u_train.py train exports/yolo_gt/data.yaml --epochs 3 --imgsz 320
-> u-results.json (one row per run), lab/u_errors.csv (worst images first)
"""
import argparse
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import read_json, write_csv, write_json
from roadmap.d04_baseline import evaluate

WEIGHTS = "yolo26n.pt"


def fit(data, epochs, imgsz, seed=0, name="qss"):
    """The optimizer is fixed on purpose: 'auto' picks one from the dataset size, and then two things change at once."""
    from ultralytics import YOLO
    YOLO(WEIGHTS).train(data=str(Path(data).resolve()), epochs=epochs, imgsz=imgsz, batch=8, workers=2, device="cpu", seed=seed,
                        optimizer="AdamW", lr0=0.002, momentum=0.9, warmup_bias_lr=0.0,
                        project=str(Path("lab/runs").resolve()), name=name, exist_ok=True, plots=False, verbose=False)
    return YOLO(f"lab/runs/{name}/weights/best.pt")


def errors(model, data, imgsz):
    """Our own one-to-one matching at a fixed confidence, so runs stay comparable when library defaults change."""
    root = Path(data).parent
    images = sorted((root / "valid" / "images").glob("*"))
    gt, pred = {}, {}
    from pipeline.adapters import load
    truth = load(root)["images"]
    for r in model.predict([str(p) for p in images], imgsz=imgsz, conf=0.25, iou=0.7, max_det=300, device="cpu", verbose=False, stream=True):
        n = Path(r.path).name
        gt[n] = truth[n]["boxes"]
        pred[n] = [{"label": "person", "score": float(c), "box": [x1, y1, x2 - x1, y2 - y1]}
                   for (x1, y1, x2, y2), c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())
                   if model.names[int(k)] == "person"]
    t, size, fails = evaluate(sorted(gt), gt, pred)
    write_csv("lab/u_errors.csv", [{"image": f["image"], "missed": len(f["missed"]), "extra": len(f["extra"])}
                                   for f in sorted(fails, key=lambda f: -len(f["missed"]) - len(f["extra"]))], ["image", "missed", "extra"])
    write_json("lab/u_pred.json", pred)
    ratio = lambda a, b: round(a / b, 3) if b else None
    return {"images": len(gt), **t, "precision": ratio(t["tp"], t["tp"] + t["fp"]), "recall": ratio(t["tp"], t["tp"] + t["fn"]),
            "small_recall": ratio(*size["small"]), "small_total": size["small"][1]}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["baseline", "train"])
    p.add_argument("data", nargs="?", default="exports/yolo_gt/data.yaml")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--imgsz", type=int, default=640)
    o = p.parse_args()
    import ultralytics
    from ultralytics import YOLO
    model = fit(o.data, o.epochs, o.imgsz) if o.command == "train" else YOLO(WEIGHTS)
    row = {"run": o.command, "data": o.data, "epochs": o.epochs if o.command == "train" else 0, "imgsz": o.imgsz,
           "ultralytics": ultralytics.__version__, **errors(model, o.data, o.imgsz)}
    log = read_json("u-results.json") if Path("u-results.json").exists() else []
    write_json("u-results.json", log + [row])
    print(row)
