"""Day 12. Suggestions from an Ultralytics model, as normal COCO. They are a draft, never Ground Truth.
python training/u_autolabel.py auto                 -> lab/auto_yolo.json
python annotations/cvat_push.py auto lab/auto_yolo.json      python roboflow_tools/rf_push.py auto --labels lab/auto_yolo.json --prediction
"""
import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import IMAGES, write_coco
from roboflow_tools.rf_push import batch_files

if __name__ == "__main__":
    from ultralytics import YOLO
    files = batch_files(sys.argv[1])
    model = YOLO(sys.argv[2] if len(sys.argv) > 2 else "yolo26n.pt")
    keep = [k for k, v in model.names.items() if v == "person"]
    out = {}
    for n in files:
        found: Any = model.predict(str(IMAGES / n), conf=0.25, iou=0.7, max_det=300, classes=keep, device="cpu", verbose=False)
        out[n] = [{"label": "person", "box": [x1, y1, x2 - x1, y2 - y1]} for x1, y1, x2, y2 in found[0].boxes.xyxy.tolist()]
    write_coco("lab/auto_yolo.json", out)
    print(f"lab/auto_yolo.json: {sum(map(len, out.values()))} boxes in {len(out)} images")
