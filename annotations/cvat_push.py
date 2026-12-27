"""Send one batch to your local CVAT. Running it twice never makes a second task.
export CVAT_USER=...  CVAT_PASS=...
python annotations/cvat_push.py work_b                          # with the model's boxes as a start
python annotations/cvat_push.py auto lab/auto_person.json       # with your own COCO file
python annotations/cvat_push.py manual empty                    # no boxes, draw from zero
"""
import os
import sys
from pathlib import Path

from cvat_sdk.api_client.exceptions import NotFoundException

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.lib import LAB, persons, read_json, write_coco, write_json

HOST, LOG = os.environ.get("CVAT_HOST_URL", "http://localhost:8080"), Path("roundtrip.json")


def connect():
    from cvat_sdk import make_client
    try:
        return make_client(HOST, credentials=(os.environ["CVAT_USER"], os.environ["CVAT_PASS"]))
    except KeyError:
        raise SystemExit("set CVAT_USER and CVAT_PASS first (see the docstring)")


def push(client, batch, start_file=None):
    from cvat_sdk import models
    log = read_json(LOG) if LOG.exists() else {}
    if batch in log:
        try:
            task = client.tasks.retrieve(log[batch]["task_id"])
            print(f"{batch}: already sent as task {task.id}, nothing created")
            return task.id
        except NotFoundException:
            print(f"{batch}: old task was deleted, sending again")
    files = read_json("batches.json")[batch]
    empty = start_file == "empty"
    if start_file is None or empty:
        pred = read_json("data/pred.json")
        start_file = LAB / f"{batch}_start.json"
        write_coco(start_file, {n: [] if empty else persons(pred[n], 0.5) for n in files})
    task = client.tasks.create_from_data(
        spec=models.TaskWriteRequest(name=batch, labels=[models.PatchedLabelRequest(name="person", type="any")]),
        resources=[Path("batches") / batch / n for n in files],
        annotation_path="" if empty else str(start_file), annotation_format="COCO 1.0")
    log[batch] = {"batch_id": batch, "task_id": task.id, "files": files, "start_file": str(start_file)}
    write_json(LOG, log)
    print(f"{batch}: task {task.id} -> {HOST}/tasks/{task.id}")
    return task.id


if __name__ == "__main__":
    with connect() as client:
        push(client, *sys.argv[1:3])
