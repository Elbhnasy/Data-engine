"""Day 1. Download 200 images, save plain files for the next days, open the app."""
import shutil
import sys
from pathlib import Path

import fiftyone as fo
import fiftyone.zoo as foz

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import IMAGES, persons, write_csv, write_json

if "quickstart" in fo.list_datasets():
    ds = fo.load_dataset("quickstart")
else:
    ds = foz.load_zoo_dataset("quickstart")
ds.persistent = True  # keeps your tags and edits after closing
ds.compute_metadata()
items = sorted(ds, key=lambda s: Path(s.filepath).name)
assert len(items) == 200, f"expected 200 images, got {len(items)}"


def boxes(sample, field):
    out, (W, H) = [], (sample.metadata.width, sample.metadata.height)
    found = sample[field].detections if sample[field] else []
    for d in found:
        x, y, w, h = d.bounding_box
        b = {"label": d.label, "box": [x * W, y * H, w * W, h * H]}
        if d.confidence is not None:
            b["score"] = d.confidence
        if d.has_field("iscrowd") and d["iscrowd"]:
            b["crowd"] = 1
        out.append(b)
    return out


names = [Path(s.filepath).name for s in items]
gt = {n: boxes(s, "ground_truth") for n, s in zip(names, items)}
pred = {n: boxes(s, "predictions") for n, s in zip(names, items)}
dev, holdout = names[:-40], names[-40:]
first = [n for n in dev if persons(gt[n]) or persons(pred[n], 0.5)][:10]

if not Path("data/gt.json").exists():
    IMAGES.mkdir(parents=True, exist_ok=True)
    for s, n in zip(items, names):
        shutil.copy(s.filepath, IMAGES / n)
    write_json("data/split.json", {"dev": dev, "holdout": holdout})
    write_json("data/pred.json", pred)
    write_json("data/gt.json", gt)
if not Path("records/audit.csv").exists():
    write_csv("records/audit.csv", [{"image": n} for n in first], ["image", "decision", "reason"])
print("ready: data/images, data/gt.json, data/pred.json, records/audit.csv")

if "--no-app" not in sys.argv:
    by_name = dict(zip(names, items))
    rest = [n for n in dev if n not in first]
    view = ds.select([by_name[n].id for n in first + rest], ordered=True)
    session = fo.launch_app(view)
    print("open http://localhost:5151  (stop with Ctrl+C)")
    session.wait(-1)
