"""Bring a reviewed batch back and join it by file name, never by order.
python annotations/cvat_pull.py work_b
"""
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from annotations.cvat_push import LOG, connect
from pipeline.lib import match, read_coco, read_csv, read_json, write_json


def join(batch, exported, manifest, log):
    ids = {Path(r["path"]).name: r["source_id"] for r in manifest}
    want = set(log[batch]["files"])
    if set(exported) != want:
        raise SystemExit(f"files do not match: {sorted(set(exported) ^ want)}")
    before = read_coco(log[batch]["start_file"])
    out, change = {}, {"kept": 0, "added": 0, "removed_or_moved": 0}
    for n in sorted(want):
        pairs, gone, new = match(before[n], exported[n], 0.95)
        change["kept"] += len(pairs); change["added"] += len(new); change["removed_or_moved"] += len(gone)
        out[ids[n]] = {"image": n, "batch": batch, "reviewed": exported[n]}
    return out, change


if __name__ == "__main__":
    batch = sys.argv[1]
    log = read_json(LOG)
    Path("exports").mkdir(exist_ok=True)
    target = Path(f"exports/{batch}.zip")
    target.unlink(missing_ok=True)
    with connect() as client:
        client.tasks.retrieve(log[batch]["task_id"]).export_dataset("COCO 1.0", target, include_images=False)
    got, change = join(batch, read_coco(target), read_csv("records/manifest.csv"), log)
    old = read_json("reviewed.json") if Path("reviewed.json").exists() else {}
    write_json("reviewed.json", {**old, **got})
    log[batch]["change"] = change
    write_json(LOG, log)
    print(f"{batch}: {len(got)} images joined by name. {change}")
