"""Day 9. Send labels to a fresh CVAT task and export them again, without touching your day 6-8 files.
python annotations/cvat_trip.py work_a lab/rf_to_cvat.json                                 COCO in, COCO out
python annotations/cvat_trip.py work_a lab/rf_to_cvat.zip --format "Ultralytics YOLO Detection 1.0"
-> exports/rt_work_a_coco.zip   or   exports/rt_work_a_yolo.zip
"""
import argparse
import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from annotations.cvat_push import HOST, connect
from pipeline.lib import IMAGES
from roboflow_tools.rf_push import batch_files

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("batch")
    p.add_argument("labels")
    p.add_argument("--format", default="COCO 1.0")
    o = p.parse_args()
    from cvat_sdk import models
    target = Path("exports") / f"rt_{o.batch}_{'coco' if o.format.startswith('COCO') else 'yolo'}.zip"
    target.parent.mkdir(exist_ok=True)
    target.unlink(missing_ok=True)
    spec: Any = models.TaskWriteRequest(name=f"rt_{o.batch}", labels=[models.PatchedLabelRequest(name="person", type="any")])
    with connect() as client:
        task = client.tasks.create_from_data(
            spec=spec, resources=[IMAGES / n for n in batch_files(o.batch)], annotation_path=o.labels, annotation_format=o.format)
        task.export_dataset(o.format, target, include_images=False)
    print(f"task {task.id} -> {HOST}/tasks/{task.id}\n{target}")
