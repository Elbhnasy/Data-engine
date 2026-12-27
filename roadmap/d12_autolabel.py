"""Day 12. Text prompt -> boxes, on CPU, no training.
python roadmap/d12_autolabel.py person
python roadmap/d12_autolabel.py pedestrian 5
"""
import sys
from pathlib import Path

import fiftyone as fo
import fiftyone.zoo as foz

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import read_json, write_coco

word = sys.argv[1] if len(sys.argv) > 1 else "person"
names = read_json("batches.json")["auto"][: int(sys.argv[2]) if len(sys.argv) > 2 else None]
ds = fo.load_dataset("quickstart")
ids = [s.id for s in ds if Path(s.filepath).name in names]
view = ds.select(ids)
assert len(view) == len(names)
model = foz.load_zoo_model("zero-shot-detection-transformer-torch",
                           name_or_path="IDEA-Research/grounding-dino-tiny", classes=[word])
field = f"auto_{word}"
view.apply_model(model, label_field=field, confidence_thresh=0.2)
view.compute_metadata()
out = {}
for s in view:
    W, H = s.metadata.width, s.metadata.height
    found = s[field].detections if s[field] else []
    out[Path(s.filepath).name] = [
        {"label": "person", "box": [x * W, y * H, w * W, h * H]}
        for x, y, w, h in (d.bounding_box for d in found)]
write_coco(f"lab/{field}.json", out)
print(f"lab/{field}.json: {sum(map(len, out.values()))} boxes in {len(out)} images")
