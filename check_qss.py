"""python check_qss.py 9   -> are the new day 9 tasks finished?     python check_qss.py   -> all of them
The original checks stay in check.py. This file only looks at the Roboflow and QSS tasks."""
import os
import sys
from pathlib import Path

from check import filled, full_rows, need, pytest
from pipeline.lib import read_csv, read_json

DAYS = {}


def day(n):
    return lambda f: DAYS.setdefault(n, f)


def ledger(batch, count):
    rows = [r for r in read_json("rf-ledger.json").values() if r["batch"] == batch]
    need(len(rows) == count, f"rf-ledger.json: {len(rows)} images in {batch}, need {count}")
    return rows


@day(0)
def _():
    if os.environ.get("RF_OFFLINE") != "1":
        need(os.environ.get("ROBOFLOW_API_KEY"), "set ROBOFLOW_API_KEY, or: export RF_OFFLINE=1")
    ignored = Path(".gitignore").read_text().splitlines()
    need({".env", "runs/", "*.pt"} <= set(ignored), ".gitignore needs .env, runs/ and *.pt")


@day(1)
def _():
    ledger("audit", 10)


@day(2)
def _():
    from pipeline.validate_ds import FIX
    found = {r["check"] for r in read_csv("validation-report.csv")}
    need(found == set(FIX), f"run pipeline/validate_ds.py on lab/bad_dataset. Not found yet: {sorted(set(FIX) - found)}")


@day(3)
def _():
    from pipeline.leak_check import problems
    s, held = read_json("rf-splits.json"), set(read_json("splits.json")["holdout"])
    need(not problems(s["split"], held, s["group_id"]), "rf-splits.json leaks")
    need(set(s["split"]) == set(read_json("splits.json")["dev"]), "rf-splits.json is older than splits.json")


@day(4)
def _():
    from pipeline.validate_ds import validate
    need(not validate("exports/yolo_gt", ["person"]), "exports/yolo_gt has problems: python pipeline/validate_ds.py exports/yolo_gt")
    need(any(r["run"] == "baseline" for r in read_json("u-results.json")), "run: python training/u_train.py baseline")
    need(Path("lab/mlflow.db").exists(), "run: python training/ml_track.py baseline exports/yolo_gt")


@day(5)
def _():
    ledger("work_a", 10)


@day(6)
def _():
    rows = full_rows("records/issues.csv", ["platform", "image", "annotator", "error_type", "severity", "rule", "seconds", "status"], 10)
    need(any(r["error_type"] != "ok" and r["status"] == "closed" for r in rows), "close at least one issue")


@day(7)
def _():
    need(read_csv("object-qa.csv"), "run: python pipeline/qa_objects.py exports/golden.zip lab/golden_broken.json")


@day(8)
def _():
    need(read_json("rf-versions.json"), "run: python roboflow_tools/rf_version.py create raw")
    need(Path("exports/rf_v1/download.json").exists(), "run: python roboflow_tools/rf_pull.py 1 --batch work_a")
    need(sum(r["batch"] == "work_a" for r in read_json("reviewed-rf.json").values()) == 10, "work_a did not come back complete")
    need(Path("lab/local_as_coco.json").exists(), "run the annotations/local_platform.py steps")


@day(9)
def _():
    r = read_json("roundtrip-report.json")
    need(r["ok"] and r["images_before"], "the last round trip is broken: see roundtrip-report.json")
    pytest("tests/test_qss.py")


@day(10)
def _():
    rows = read_csv("frames.csv")
    need(len({r["group_id"] for r in rows}) >= 2, "frames.csv must have frames from 2 clips")


@day(11)
def _():
    shapes = {r["shape"].strip() for r in read_csv("records/label-types.csv")}
    need(shapes >= {"box", "polygon", "smart_polygon"}, "records/label-types.csv: time smart_polygon too")


@day(12)
def _():
    need(len(read_json("lab/auto_yolo.json")["images"]) == 10, "run: python training/u_autolabel.py auto")


@day(13)
def _():
    full_rows("rare-selection.csv", ["useful"], 15)


@day(14)
def _():
    d = read_json("version-diff.json")
    need(d["old"] != d["new"], "compare two different versions")
    line = read_json("dataset-lineage.json").get("yolo_gt", {})
    need(line.get("digest") and line.get("parent_digest") and line["digest"] != line["parent_digest"],
         "run: python training/ml_track.py dataset exports/yolo_gt --parent exports/yolo_draft --files version-diff.json")


@day(15)
def _():
    from pipeline.validate_ds import validate
    need(not validate("exports/yolo_reviewed", ["person"]), "exports/yolo_reviewed has problems")


@day(16)
def _():
    from roadmap.d16_report import tables
    text = Path("reports/platform-report.md").read_text(encoding="utf-8")
    for t in tables(Path("reports/report_qss.sql").read_text(encoding="utf-8")):
        need(t in text, "numbers changed. Run: python reports/qss_report.py")
    filled("reports/platform-report.md")


@day(17)
def _():
    extra = read_json("batches-extra.json")
    held = set(read_json("splits.json")["holdout"])
    need(any(k.startswith("next_") for k in extra), "run: python pipeline/collect.py from-failures small 15")
    need(not held & {n for v in extra.values() for n in v}, "a holdout image is in a new batch")
    need(any(r["metric"] == "recall" and r["verdict"] != "need 2+ seeds" for r in read_csv("mlflow-compare.csv")),
         "compare two datasets with 2 seeds each: python training/ml_track.py compare OLD NEW")
    need(any(r["cause"].strip() for r in read_csv("mlflow-failures.csv")), "write a cause in mlflow-failures.csv")


@day(18)
def _():
    from roboflow_tools.rf_pull import DONE, fingerprint
    for f in Path("exports").glob("rf_v*/" + DONE):
        need(fingerprint(f.parent) == read_json(f)["labels_sha256"], f"{f.parent} changed after the download")
    need(not list(Path("exports").glob("*.part")), "a half download is still in exports/")


@day(19)
def _():
    from pipeline.delivery import verify
    need(not verify(Path("exports/delivery")), "exports/delivery does not match SHA256SUMS")


if __name__ == "__main__":
    for n in [int(a) for a in sys.argv[1:]] or sorted(DAYS):
        try:
            DAYS[n]()
            print(f"qss {n:2}: DONE")
        except FileNotFoundError as e:
            print(f"qss {n:2}: missing file {e.filename}")
        except (AssertionError, SystemExit, KeyError, ValueError) as e:
            print(f"qss {n:2}: not yet. {e}")
